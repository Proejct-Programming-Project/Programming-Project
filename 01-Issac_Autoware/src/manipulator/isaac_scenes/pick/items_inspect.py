# SimReady 물건 자산 (약병·약상자·주사기) 을 pxr 로 재서 config/items/items_meta.json 을 쓴다 (상자·부품·병/펜 가르기·배율·주사기 바늘 쪽·볼록 껍질 점, Kit 없음)
"""실행 (Isaac python, GPU 안 씀):
    CUDA_VISIBLE_DEVICES="" ~/Jazzy/Isaac/IsaacSim_6.1.0/python.sh pick/items_inspect.py \
        --root ~/Jazzy/Isaac/assets/site_lib_items --out config/items/items_meta.json

자산 좌표는 뿌리 prim (/RootNode, 미터, Z 위) 이다. 메시 점은 인스턴스 프록시까지 따라가 뿌리 좌표로 옮긴다.
- kind. Medicine B·C 계열은 지름 (가로 두 변 중 작은 것) ≥ BOTTLE_MIN_D 이고 높이/지름 ≤ BOTTLE_MAX_HD 면 bottle, 아니면 pen (쓰지 않음).
  A03 은 box, Syringe 는 syringe. 11-30 재 보니 C02–C06 은 모두 같은 13.4 cm 주사 펜이라 C02 하나만 기록으로 남긴다.
- scale. 목표 크기 (계획 2026-11-30) 를 넘으면 한 배율로 줄인다. bottle 높이 ≤ 0.10·지름 ≤ 0.065, box 긴 변 ≤ 0.11·가운데 변 ≤ 0.065,
  syringe 길이 ≤ 0.12.
- 주사기 바늘 쪽 (needle_sign). 긴 축 방향으로 이름에 needle 이 든 부품의 가운데가 있는 쪽 (+1/−1). 없으면 끝 5% 단면이 더 가는 쪽.
- hull. 모든 메시 점의 볼록 껍질 꼭짓점 (자산 좌표, 배율 전). 쉬는 자세 계산에 쓴다 (pick/items.py).
"""
import argparse
import json
import os

import numpy as np

BOTTLE_MIN_D, BOTTLE_MAX_HD = 0.035, 2.5  # 약병 = 지름 ≥ 3.5 cm 이고 높이/지름 ≤ 2.5 (아니면 펜)
TARGET = {"bottle": {"h": 0.10, "d": 0.065}, "box": {"l": 0.11, "w": 0.065}, "syringe": {"l": 0.12}}
HOSP = "Isaac/SimReady/Hospital"
ASSETS = {f"medicine_{m.lower()}": f"{HOSP}/Medicine/Medicine_{m}/sm_medicine_{m.lower()}_01.usd" for m in ("A03", "B01", "B02", "B03", "B04", "C02")}
ASSETS.update({f"syringe_{s.lower()}": f"{HOSP}/Medical_Devices/Syringe_{s}/sm_syringe_{s.lower()}_01.usd" for s in ("A01", "A02", "A03", "A04", "A05")})


def mesh_points(path):
    """(뿌리 좌표 점 (N, 3), 부품 [(이름, 점 (n, 3))], 단위 m/unit)."""
    from pxr import Usd, UsdGeom

    st = Usd.Stage.Open(path)
    mpu = UsdGeom.GetStageMetersPerUnit(st)
    root = st.GetDefaultPrim()
    cache = UsdGeom.XformCache()
    allp, parts = [], []
    for q in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if not q.IsA(UsdGeom.Mesh):
            continue
        pts = UsdGeom.Mesh(q).GetPointsAttr().Get()
        if not pts:
            continue
        M, _ = cache.ComputeRelativeTransform(q, root)
        P = np.asarray(pts, dtype=float)
        A = np.asarray(M, dtype=float)  # 행 벡터 규약 (p' = [p 1] @ M)
        P = P @ A[:3, :3] + A[3, :3]
        name = q.GetParent().GetName() if q.GetParent() else q.GetName()
        allp.append(P)
        parts.append((name, P))
    return np.concatenate(allp) * mpu, [(n, p * mpu) for n, p in parts], mpu


def hull_points(P):
    from scipy.spatial import ConvexHull

    return P[ConvexHull(P).vertices]


def needle_sign(P, parts, axis):
    """주사기 바늘 쪽 (+1/−1, 긴 축 axis 방향) 과 근거."""
    c = 0.5 * (P[:, axis].min() + P[:, axis].max())
    nd = [p for n, p in parts if "needle" in n.lower()]
    if nd:
        return (1 if float(np.concatenate(nd)[:, axis].mean()) > c else -1), "needle part"
    lo, hi = P[:, axis].min(), P[:, axis].max()
    span, other = hi - lo, [i for i in range(3) if i != axis]

    def width(sel):
        Q = P[sel][:, other]
        return float(np.max(Q.max(axis=0) - Q.min(axis=0))) if len(Q) else 1e9

    w_hi, w_lo = width(P[:, axis] > hi - 0.05 * span), width(P[:, axis] < lo + 0.05 * span)
    return (1 if w_hi < w_lo else -1), f"end width {w_lo:.4f}/{w_hi:.4f}"


def measure(name, path):
    P, parts, mpu = mesh_points(path)
    lo, hi = P.min(axis=0), P.max(axis=0)
    ext = hi - lo
    out = {"name": name, "usd": path, "meters_per_unit": mpu, "bbox_min": lo.round(5).tolist(), "bbox_max": hi.round(5).tolist(),
           "extent": ext.round(5).tolist(), "parts": [{"name": n, "min": p.min(axis=0).round(5).tolist(), "max": p.max(axis=0).round(5).tolist()}
                                                     for n, p in parts], "n_points": int(len(P))}
    if name.startswith("syringe"):
        axis = int(np.argmax(ext))
        sign, why = needle_sign(P, parts, axis)
        L = float(ext[axis])
        out.update(kind="syringe", long_axis=axis, needle_sign=sign, needle_why=why, scale=round(min(1.0, TARGET["syringe"]["l"] / L), 4))
    elif name == "medicine_a03":
        l, w, t = sorted(ext.tolist(), reverse=True)
        out.update(kind="box", thin_axis=int(np.argmin(ext)), scale=round(min(1.0, TARGET["box"]["l"] / l, TARGET["box"]["w"] / w), 4))
    else:
        h, d = float(ext[2]), float(max(ext[0], ext[1]))
        kind = "bottle" if min(ext[0], ext[1]) >= BOTTLE_MIN_D and h / d <= BOTTLE_MAX_HD else "pen"
        out.update(kind=kind, scale=round(min(1.0, TARGET["bottle"]["h"] / h, TARGET["bottle"]["d"] / d), 4) if kind == "bottle" else None)
    out["hull"] = hull_points(P).round(5).tolist()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.expanduser("~/Jazzy/Isaac/assets/site_lib_items"))
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config", "items", "items_meta.json"))
    args = ap.parse_args()
    root = os.path.expanduser(args.root)
    rows = {}
    for name, rel in ASSETS.items():
        path = os.path.join(root, rel)
        if not os.path.exists(path):
            print(f"[items_inspect] 없음 {rel}", flush=True)
            continue
        m = measure(name, path)
        m["usd"] = rel  # 뿌리 (site_lib_items) 상대
        rows[name] = m
        e = np.array(m["extent"]) * 1000
        print(f"[items_inspect] {name:13s} {m['kind']:7s} 크기 {e[0]:6.1f} × {e[1]:6.1f} × {e[2]:6.1f} mm, 배율 {m.get('scale')}, "
              f"부품 {[p['name'] for p in m['parts']]}" + (f", 바늘 {m['needle_sign']:+d} 축 {m['long_axis']} ({m['needle_why']})" if m["kind"] == "syringe" else ""),
              flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"source": "NVIDIA Isaac SimReady Hospital (CC BY 4.0), Assets/Isaac/6.1", "root": "~/Jazzy/Isaac/assets/site_lib_items",
                   "target": TARGET, "bottle_rule": {"min_d": BOTTLE_MIN_D, "max_h_over_d": BOTTLE_MAX_HD}, "assets": rows}, f, indent=1)
    print(f"[items_inspect] 끝 {len(rows)}개 → {os.path.abspath(args.out)}", flush=True)


if __name__ == "__main__":
    main()
