# 건물 메시의 오목 면을 ear-clipping 으로 다시 삼각분할해 over 층으로 쓴다 (Kit 없음). 부채꼴 삼각분할이 메우는 출입구 홈 (E1) 등을 연다
"""실행: CUDA_VISIBLE_DEVICES="" ~/Jazzy/Isaac/IsaacSim_6.1.0/python.sh sitegen/site_retri.py \\
        --building <hospital.usda> --out <site/building_over.usdc> [--only <메시 경로> ...] [--deactivate <부지 경로> ...]

- 오목 면. 면 평면에 투영한 꼭짓점 각의 sin 이 −1e-4 보다 작은 꼭짓점이 있으면 오목이다 (거의 일직선인 점은 볼록으로 본다).
- 오목 면만 삼각형으로 바꾸고 볼록 면은 그대로 둔다. 면 순서는 유지한다 (바뀐 면 자리에 삼각형들이 들어간다).
- faceVarying 값 (normals, primvars:st:indices) 은 면-꼭짓점 칸을 따라 옮기고, GeomSubset 면 색인은 새 면 번호로 바꾼다.
- 출력 층에는 over 만 둔다. 건물 감싸개의 /World/hospital 은 부지에서 /World/Building/hospital 이다. --deactivate 경로는 active=false.
- E1 검사. 다시 나눈 Mesh473 의 삼각형 (부지 좌표) 이 E1 사각형을 가리는 표본 수 (0 이어야 열림) 와, 비교용 부채꼴 결과를 낸다.
- 문 (run 의 doors, make_site 설정 building_over.doors). 부지 좌표 점 at 을 지나는 벽 면의 바닥 변에서 위로 width × height 홈을 판
  다각형으로 바꾼 뒤 위 규칙으로 다시 나눈다. 새 꼭짓점 4개를 points 에 붙이고 (그 메시만 points·primvar 값도 over 에 쓴다),
  faceVarying normals 는 그 면 법선, st 는 면 꼭짓점에서 맞춘 affine 값으로 채운다. 문 사각형을 가리는 표본 수 (전·후) 를 낸다.
"""
import argparse
import json
import os
import time

import numpy as np

SITE_PREFIX = ("/World/hospital", "/World/Building/hospital")
MESH473 = "/World/hospital/model/Model/Group4/Group505/Mesh473/Mesh473"
E1 = (184.92, 199.45, 61.24, 0.0, 4.32)  # x0 x1 y z0 z1 (부지 좌표)


def newell(V):
    Vn = np.roll(V, -1, axis=0)
    return np.array([np.sum((V[:, 1] - Vn[:, 1]) * (V[:, 2] + Vn[:, 2])),
                     np.sum((V[:, 2] - Vn[:, 2]) * (V[:, 0] + Vn[:, 0])),
                     np.sum((V[:, 0] - Vn[:, 0]) * (V[:, 1] + Vn[:, 1]))])


def project2d(V):
    """면을 법선의 가장 큰 축을 빼고 2D 로 투영한다. 꼭짓점 순서는 그대로 두고, 그 순서가 반시계로 보이게 두 축 순서를 고른다."""
    n = newell(V)
    ax = int(np.argmax(np.abs(n)))
    Q = V[:, [a for a in range(3) if a != ax]]
    Qn = np.roll(Q, -1, axis=0)
    if np.sum(Q[:, 0] * Qn[:, 1] - Qn[:, 0] * Q[:, 1]) < 0:  # 부호 있는 넓이가 음이면 축을 바꿔 반시계로
        Q = Q[:, ::-1]
    return Q


def is_concave(V, tol=1e-4):
    Q = project2d(V)
    e = np.roll(Q, -1, axis=0) - Q
    e0, e1 = np.roll(e, 1, axis=0), e  # 꼭짓점 i 로 들어오는 변, 나가는 변
    cr = e0[:, 0] * e1[:, 1] - e0[:, 1] * e1[:, 0]
    ln = np.linalg.norm(e0, axis=1) * np.linalg.norm(e1, axis=1)
    s = cr / np.maximum(ln, 1e-300)
    return bool((s < -tol).any())


def _inside(P, a, b, c, eps=1e-12):
    """점들 P (m×2) 가 삼각형 abc (반시계) 안 (경계 제외) 인지."""
    def side(p, q):
        return (q[0] - p[0]) * (P[:, 1] - p[1]) - (q[1] - p[1]) * (P[:, 0] - p[0])
    return (side(a, b) > eps) & (side(b, c) > eps) & (side(c, a) > eps)


def ear_clip(Q):
    """반시계 단순 다각형 Q (n×2) 의 삼각형 목록 [(i, j, k)]. 일직선 점은 건너뛴다. 실패하면 남은 것은 부채꼴."""
    idx = list(range(len(Q)))
    scale = float(np.ptp(Q, axis=0).max()) ** 2 or 1.0
    tris, fails = [], 0
    while len(idx) > 3:
        m, found = len(idx), False
        for k in range(m):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % m]
            a, b, c = Q[i0], Q[i1], Q[i2]
            if (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) <= 1e-12 * scale:
                continue
            others = [j for j in idx if j not in (i0, i1, i2)]
            if others and _inside(Q[others], a, b, c, 1e-12 * scale).any():
                continue
            tris.append((i0, i1, i2))
            idx.pop(k)
            found = True
            break
        if not found:  # 귀가 없다: 넓이 0 (일직선) 꼭짓점을 빼거나, 안 되면 부채꼴
            for k in range(m):
                a, b, c = Q[idx[k - 1]], Q[idx[k]], Q[idx[(k + 1) % m]]
                if abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) <= 1e-12 * scale:
                    idx.pop(k)
                    found = True
                    break
            if not found:
                fails += 1
                tris += [(idx[0], idx[j], idx[j + 1]) for j in range(1, len(idx) - 1)]
                idx = []
    if len(idx) == 3:
        tris.append(tuple(idx))
    return tris, fails


def retri_mesh(P, C, I):
    """(새 faceVertexCounts, 새 faceVertexIndices, 면-꼭짓점 칸 지도, 옛 면 → 새 면 시작·개수, 바꾼 면 수, 실패 수)."""
    starts = np.concatenate([[0], np.cumsum(C)[:-1]])
    new_c, fv_map, first, num = [], [], np.zeros(len(C), int), np.zeros(len(C), int)
    changed = fails = 0
    for f in range(len(C)):
        a, n = int(starts[f]), int(C[f])
        first[f] = len(new_c)
        if n > 3 and is_concave(P[I[a:a + n]]):
            tris, fl = ear_clip(project2d(P[I[a:a + n]]))
            fails += fl
            changed += 1
            for t in tris:
                new_c.append(3)
                fv_map += [a + t[0], a + t[1], a + t[2]]
            num[f] = len(tris)
        else:
            new_c.append(n)
            fv_map += list(range(a, a + n))
            num[f] = 1
    fv_map = np.asarray(fv_map, int)
    return np.asarray(new_c, int), I[fv_map], fv_map, first, num, changed, fails


def site_path(p):
    return p.replace(SITE_PREFIX[0], SITE_PREFIX[1], 1)


def wrapper_path(p):
    return p.replace(SITE_PREFIX[1], SITE_PREFIX[0], 1)


def _in_polygon(q, Q):
    """점 q 가 다각형 Q (n×2) 안인지 (짝수-홀수 규칙)."""
    inside = False
    for (x0, y0), (x1, y1) in zip(Q, np.roll(Q, -1, axis=0)):
        if (y0 > q[1]) != (y1 > q[1]) and q[0] < x0 + (q[1] - y0) * (x1 - x0) / (y1 - y0):
            inside = not inside
    return inside


def wall_frame(P, C, I, at, up, tol):
    """at 을 지나는 (평면 거리 ≤ tol, 면 투영 안) 수평이 아닌 면 하나 → (면 번호, 기준점 r, 가로 U, 면 안 위 W, 법선 n)."""
    starts = np.concatenate([[0], np.cumsum(C)[:-1]])
    hits = []
    for f in range(len(C)):
        V = P[I[starts[f]:starts[f] + C[f]]]
        n = newell(V)
        if np.linalg.norm(n) < 1e-12:
            continue
        n = n / np.linalg.norm(n)
        U = np.cross(up, n)
        if np.linalg.norm(U) < 1e-6 or abs((at - V[0]) @ n) > tol:  # 수평면에는 문을 내지 않는다
            continue
        U /= np.linalg.norm(U)
        W = np.cross(n, U)
        if _in_polygon(np.array([(at - V[0]) @ U, (at - V[0]) @ W]), np.column_stack([(V - V[0]) @ U, (V - V[0]) @ W])):
            hits.append((f, V[0], U, W, n))
    if len(hits) != 1:
        raise ValueError(f"문 위치 {at} 를 지나는 벽 면이 {len(hits)} 개다 (1개여야 한다)")
    return hits[0]


def cut_door(P, C, I, at, width, height, up, tol):
    """at 을 지나는 벽 면의 바닥 변에서 위로 width × height 홈을 판다 (길이 단위는 P 와 같다).
    반환 (P, C, I, info). info 의 pos 는 새 꼭짓점 4개를 끼운 I 자리, slots 는 끼우기 전 그 면의 (시작, 개수),
    face_uw·uw 는 면 꼭짓점과 새 꼭짓점의 면 좌표 (가로 u, 위 w) 다."""
    f, r, U, W, n = wall_frame(P, C, I, at, up, tol)
    a, k_n = int(np.concatenate([[0], np.cumsum(C)[:-1]])[f]), int(C[f])
    V = P[I[a:a + k_n]]
    u, w = (V - r) @ U, (V - r) @ W
    wb, ua = w.min(), (at - r) @ U
    u0, u1 = ua - width / 2.0, ua + width / 2.0
    k = next((j for j in range(k_n) if abs(w[j] - wb) <= tol and abs(w[(j + 1) % k_n] - wb) <= tol
              and min(u[j], u[(j + 1) % k_n]) <= u0 - tol and max(u[j], u[(j + 1) % k_n]) >= u1 + tol), None)
    if k is None:
        raise ValueError("문 폭이 면 바닥 변 한 칸 안에 들지 않는다")
    if ((u > u0 + tol) & (u < u1 - tol) & (w < wb + height - tol)).any() or w.max() <= wb + height + tol:
        raise ValueError("문 사각형 안에 면 꼭짓점이 있거나 문이 면보다 높다")
    seq = [(u0, wb), (u0, wb + height), (u1, wb + height), (u1, wb)]
    if u[(k + 1) % k_n] < u[k]:  # 변 진행 방향을 따라 끼운다
        seq = [(u1, wb), (u1, wb + height), (u0, wb + height), (u0, wb)]
    base, pos = len(P), a + k + 1
    P2 = np.vstack([P, [r + su * U + sw * W for su, sw in seq]])
    I2 = np.concatenate([I[:pos], np.arange(base, base + 4), I[pos:]])
    C2 = C.copy()
    C2[f] += 4
    return P2, C2, I2, {"face": int(f), "pos": int(pos), "slots": (a, k_n), "new": list(range(base, base + 4)),
                        "face_uw": np.column_stack([u, w]), "uw": np.array(seq), "frame": (r, U, W, n),
                        "rect_uw": (u0, u1, wb, wb + height)}


def plane_cover(P, C, I, frame, rect_uw, step, inset, tol):
    """frame 평면 위 (모든 꼭짓점이 tol 안) 면을 부채꼴 (0, i, i+1, 렌더러·PhysX 규칙) 로 나눈 삼각형이 rect_uw 사각형
    (가장자리 inset 안쪽, step 간격 표본) 을 가리는 표본 수와 전체 표본 수."""
    r, U, W, n = frame
    u0, u1, w0, w1 = rect_uw
    us, ws = np.meshgrid(np.arange(u0 + inset, u1 - inset + 1e-9, step), np.arange(w0 + inset, w1 - inset + 1e-9, step))
    S = np.column_stack([us.ravel(), ws.ravel()])
    covered = np.zeros(len(S), bool)
    starts = np.concatenate([[0], np.cumsum(C)[:-1]])
    for f in range(len(C)):
        V = P[I[starts[f]:starts[f] + C[f]]]
        if np.abs((V - r) @ n).max() > tol:
            continue
        Q = np.column_stack([(V - r) @ U, (V - r) @ W])
        for j in range(1, len(Q) - 1):
            a, b, c = Q[0], Q[j], Q[j + 1]
            if (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) < 0:
                b, c = c, b
            covered |= _inside(S, a, b, c, 0.0)
    return int(covered.sum()), len(S)


def e1_cover(P_site, C, I, step=0.1):
    """부지 좌표 메시 삼각형 (부채꼴로 나눈 것과 같은 규칙: 면 0,i,i+1) 중 E1 문 면에 놓인 것이 덮는 E1 표본 수."""
    x0, x1, y, z0, z1 = E1
    xs, zs = np.meshgrid(np.arange(x0 + 0.05, x1 - 0.05, step), np.arange(z0 + 0.05, z1 - 0.05, step))
    S = np.column_stack([xs.ravel(), zs.ravel()])
    covered = np.zeros(len(S), bool)
    starts = np.concatenate([[0], np.cumsum(C)[:-1]])
    for f in range(len(C)):
        V = P_site[I[starts[f]:starts[f] + C[f]]]
        if np.abs(V[:, 1] - y).max() > 0.02:
            continue
        Q = V[:, [0, 2]]
        for j in range(1, len(Q) - 1):  # 부채꼴 (렌더러·PhysX 가 하는 것) 로 본다
            a, b, c = Q[0], Q[j], Q[j + 1]
            if (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) < 0:
                b, c = c, b
            covered |= _inside(S, a, b, c, 0.0)
    return int(covered.sum()), len(S)


def run(building, out, only=None, deactivate=(), floor_z=0.152, doors=()):
    """over 층을 쓰고 보고 dict 를 돌려준다. doors 는 [{name, mesh (부지 또는 감싸개 경로), at [x, y, z] (부지 좌표),
    width, height}] 다 (m)."""
    from pxr import Sdf, Usd, UsdGeom, Vt

    t0 = time.time()
    stage = Usd.Stage.Open(os.path.expanduser(building))
    cache = UsdGeom.XformCache()
    out = os.path.expanduser(out)
    tmp = out + ".tmp" + os.path.splitext(out)[1]
    if os.path.exists(tmp):
        os.remove(tmp)
    layer = Sdf.Layer.CreateNew(tmp)
    rep = {"meshes": 0, "meshes_changed": 0, "faces_changed": 0, "ear_fails": 0, "subsets": 0}
    door_by_mesh = {}
    for d in doors:
        door_by_mesh.setdefault(wrapper_path(d["mesh"]), []).append(d)
    if doors:
        rep["doors"] = []
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if not prim.IsA(UsdGeom.Mesh) or (only and path not in only and path not in door_by_mesh):
            continue
        rep["meshes"] += 1
        m = UsdGeom.Mesh(prim)
        P = np.asarray(m.GetPointsAttr().Get(), float)
        C = np.asarray(m.GetFaceVertexCountsAttr().Get(), int)
        I = np.asarray(m.GetFaceVertexIndicesAttr().Get(), int)
        door_info = []
        if path in door_by_mesh:
            M = np.array(cache.GetLocalToWorldTransform(prim))
            Minv = np.linalg.inv(M[:3, :3])
            scale = float(np.cbrt(abs(np.linalg.det(M[:3, :3]))))  # 국소 단위 → m (감싸개는 균일 배율)
            up = np.array([0.0, 0.0, 1.0]) @ Minv
            up /= np.linalg.norm(up)
            for d in door_by_mesh[path]:
                at = (np.array(d["at"], float) + [0.0, 0.0, floor_z] - M[3, :3]) @ Minv
                P0, C0, I0 = P, C, I
                P, C, I, info = cut_door(P, C, I, at, d["width"] / scale, d["height"] / scale, up, 0.01 / scale)
                info.update(spec=d, cover_before=plane_cover(P0, C0, I0, info["frame"], info["rect_uw"], 0.1 / scale,
                                                             0.05 / scale, 0.01 / scale))
                door_info.append(info)
        nC, nI, fv_map, first, num, changed, fails = retri_mesh(P, C, I)
        for info in door_info:
            rep["doors"].append({"name": info["spec"].get("name"), "mesh": site_path(path), "face": info["face"],
                                 "new_points": info["new"], "cover_fan_before": info["cover_before"],
                                 "cover_after": plane_cover(P, nC, nI, info["frame"], info["rect_uw"], 0.1 / scale,
                                                            0.05 / scale, 0.01 / scale)})
        if path == MESH473:
            M = np.array(cache.GetLocalToWorldTransform(prim))
            Ps = P @ M[:3, :3] + M[3, :3]
            Ps[:, 2] -= floor_z
            rep["e1_fan_before"] = e1_cover(Ps, C, I)
            rep["e1_after"] = e1_cover(Ps, nC, nI)
        if not changed and not door_info:
            continue
        rep["meshes_changed"] += 1
        rep["faces_changed"] += changed
        rep["ear_fails"] += fails
        spec = Sdf.CreatePrimInLayer(layer, site_path(path))

        def put(name, tname, value, spec=spec):
            a = spec.attributes.get(name) or Sdf.AttributeSpec(spec, name, tname)
            a.default = value

        put("faceVertexCounts", Sdf.ValueTypeNames.IntArray, Vt.IntArray.FromNumpy(nC.astype(np.int32)))
        put("faceVertexIndices", Sdf.ValueTypeNames.IntArray, Vt.IntArray.FromNumpy(nI.astype(np.int32)))
        if door_info:  # 새 꼭짓점이 생긴 메시만 points 를 쓴다
            put("points", Sdf.ValueTypeNames.Point3fArray, Vt.Vec3fArray.FromNumpy(P.astype(np.float32)))
        nrm = m.GetNormalsAttr().Get()
        if nrm is not None and m.GetNormalsInterpolation() == UsdGeom.Tokens.faceVarying:
            nrm = np.asarray(nrm, np.float32)
            for info in door_info:  # 문 꼭짓점 칸에는 그 면 첫 꼭짓점의 법선 (평면이라 같다)
                nrm = np.insert(nrm, info["pos"], np.repeat(nrm[info["slots"][0]][None], 4, axis=0), axis=0)
            put("normals", Sdf.ValueTypeNames.Normal3fArray, Vt.Vec3fArray.FromNumpy(nrm[fv_map]))
        for pv in UsdGeom.PrimvarsAPI(prim).GetPrimvars():
            if pv.GetInterpolation() != UsdGeom.Tokens.faceVarying:
                continue
            if pv.IsIndexed():
                idx = np.asarray(pv.GetIndices(), np.int32)
                if door_info:
                    vals = np.asarray(pv.Get(), np.float64)
                    if vals.ndim != 2 or vals.shape[1] != 2:
                        raise SystemExit(f"문 메시의 faceVarying primvar 는 float2 만 옮긴다: {path} {pv.GetName()}")
                    for info in door_info:  # 면 꼭짓점 (u, w) → 값 affine 맞춤으로 새 꼭짓점 값
                        a, n = info["slots"]
                        A = np.linalg.lstsq(np.column_stack([info["face_uw"], np.ones(n)]), vals[idx[a:a + n]], rcond=None)[0]
                        vals = np.vstack([vals, np.column_stack([info["uw"], np.ones(4)]) @ A])
                        idx = np.insert(idx, info["pos"], np.arange(len(vals) - 4, len(vals), dtype=np.int32))
                    put(pv.GetName(), pv.GetTypeName(), Vt.Vec2fArray.FromNumpy(vals.astype(np.float32)))
                put(pv.GetName() + ":indices", Sdf.ValueTypeNames.IntArray, Vt.IntArray.FromNumpy(idx[fv_map]))
            else:
                raise SystemExit(f"색인 없는 faceVarying primvar 는 아직 옮기지 못한다: {prim.GetPath()} {pv.GetName()}")
        for sub in UsdGeom.Subset.GetAllGeomSubsets(m):
            old = np.asarray(sub.GetIndicesAttr().Get(), int)
            new = np.concatenate([np.arange(first[f], first[f] + num[f]) for f in old]) if len(old) else old
            sspec = Sdf.CreatePrimInLayer(layer, site_path(str(sub.GetPath())))
            a = sspec.attributes.get("indices") or Sdf.AttributeSpec(sspec, "indices", Sdf.ValueTypeNames.IntArray)
            a.default = Vt.IntArray.FromNumpy(new.astype(np.int32))
            rep["subsets"] += 1
    for p in deactivate:
        Sdf.CreatePrimInLayer(layer, p).active = False
    layer.Save()
    os.replace(tmp, out)
    rep["deactivated"] = list(deactivate)
    rep["seconds"] = round(time.time() - t0, 1)
    rep["out_mb"] = round(os.path.getsize(out) / 1e6, 1)
    with open(os.path.splitext(out)[0] + "_report.json", "w") as f:
        json.dump(rep, f, indent=1)
    return rep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--building", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="*", default=None, help="이 메시들만 (감싸개 경로). 없으면 전부")
    ap.add_argument("--deactivate", nargs="*", default=[], help="active=false 로 끌 부지 경로")
    ap.add_argument("--floor-z", type=float, default=0.152)
    args = ap.parse_args()
    print(json.dumps(run(args.building, args.out, args.only, args.deactivate, args.floor_z), ensure_ascii=False))


if __name__ == "__main__":
    main()
