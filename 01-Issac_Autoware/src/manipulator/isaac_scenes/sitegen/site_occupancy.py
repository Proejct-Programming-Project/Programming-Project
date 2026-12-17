# 합성 부지의 충돌 형상을 0.1 m 점유 격자 (Isaac omap 규칙)·포장면 칸·LiDAR 스캔 위치로 바꾸는 도구 (Kit 없음)
"""실행: CUDA_VISIBLE_DEVICES="" ~/Jazzy/Isaac/IsaacSim_6.1.0/python.sh sitegen/site_occupancy.py \\
        --site <hospital_site.usda> --out <maps/hospital_site_occ> [--crop X0 X1 Y0 Y1] [--spacing 3.0] [--clearance 0.6]

- 형상. CollisionAPI 가 붙은 Mesh (건물은 building_collision 층, 차도·인도·광장·지형) 와 Cylinder (나무·가로등 콜라이더).
  차선 페인트 (충돌 없음) 와 인스턴스 (나무 잎·덤불·벤치) 는 넣지 않는다. 면은 부채꼴 삼각형이다 (오목 면은 building_over 가 나눴다).
- 점유 (occupancy.pcd). 높이 ZRANGE 안으로 자른 삼각형에서 면적 비례 표본 (seed 0) 을 뜨고 0.1 m voxel 중심으로 묶는다.
  높이 칸은 floor((z − Z_EPS)/0.1) 이라 z ≤ 0.01 면 (1층 바닥·차도·광장·평평한 잔디) 은 중심 −0.05 칸이다. Isaac 점유 확장 (omap) 과
  같은 규칙이라 drive_test.Clearance·make_freespace_map 의 장애물 z (0, 1.8) 을 그대로 쓴다. 0.01 m 아래로 평평한 지형 삼각형은
  장애물도 포장면도 아니라 넣지 않는다.
- 포장면 (surface.pcd). 지형이 아닌 형상 중 |n_z| > 0.9 이고 세 꼭짓점 z 가 SURF_Z 안인 삼각형이 덮는 0.1 m 칸 중심 (z 0).
  차도·승하차장·광장·건물 1층 바닥이 들어가고, 잔디 (지형 전체)·인도 (0.15) 는 빠진다. make_freespace_map 의 surface 키가
  '갈 수 있는 곳' 으로 읽는다.
- 스캔 위치 (capture_positions.json). 포장면 칸 중 장애물 칸 (중심 z 0–1.8) 에서 clearance 이상 떨어진 0.5 m 격자점을 서로 spacing
  이상 떨어지게 고른다 (capture_pcd.plan_waypoints 와 같은 방식: 넓게 빈 곳 (2 × clearance) 먼저, seed 0 섞기, 지그재그 순서).
  방향은 차례로 0°·180° 를 번갈아 준다. capture_pcd --waypoints 가 읽는다.
- 출력. occupancy.pcd, surface.pcd, capture_positions.json, occupancy_report.json (탐침점 판정 포함), occupancy_preview.png.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "autoware_isaac_interface"))
from autoware_isaac_interface.pcd_io import write_pcd  # noqa: E402

RES = 0.1  # [m] 점유·포장면 칸
Z_EPS = 0.01  # [m] 이 높이까지의 면은 바닥 칸 (중심 −0.05)
ZRANGE = (-0.15, 2.0)  # [m] 점유 격자에 넣는 높이 (장애물 z 0–1.8 과 바닥 칸)
OBST_Z = (0.0, 1.8)  # [m] 장애물 칸 중심 높이 (drive_test OCC_OBSTACLE_Z 와 같다)
SURF_Z = (-0.01, 0.02)  # [m] 포장면 높이
DENSITY = {"high": 400.0, "floor": 50.0, "terrain": 100.0}  # [1/m²] 장애물 쪽 면, 바닥 면, 언덕
OFF = 1 << 20  # 칸 번호를 양수로 만들어 21비트씩 묶는다

# 탐침점 (부지 좌표). 포장면이면서 장애물이 아니어야 하는 곳, 포장면이 아니어야 하는 곳
PROBE_FREE = {"road_south": (192.0, -46.25), "road_east": (249.5, -10.0), "road_north": (160.0, 24.75), "road_west": (135.0, -10.0),
              "dropoff": (197.0, 26.5), "plaza": (192.2, 45.0), "e1_threshold": (192.2, 61.7), "lobby": (192.2, 70.0),
              "door": (192.2, 78.23), "hall": (192.2, 95.0), "hall_west": (100.0, 75.0)}
PROBE_NOT_SURFACE = {"sidewalk_north": (160.0, 29.4), "grass_island": (192.0, 0.0), "grass_e2_outside": (192.0, 120.0)}
DOOR_BOX = (189.45, 194.95, 78.15, 78.35)  # 문 칸 (x0, x1, y0, y1). 장애물 칸이 없어야 한다
AREAS = {"lobby": (176.65, 205.81, 61.24, 78.23), "south_annex": (101.0, 152.5, 33.8, 56.8), "se_box": (205.8, 234.2, 49.0, 60.5)}


# ---------------------------------------------------------------- 형상
def fan(P, C, I):
    """면 (faceVertexCounts C, Indices I) 을 부채꼴 삼각형 (k×3×3) 으로."""
    starts = np.concatenate([[0], np.cumsum(C)[:-1]])
    out = []
    for n in np.unique(C[C >= 3]):
        f = starts[C == n]
        for j in range(1, n - 1):
            out.append(np.stack([P[I[f]], P[I[f + j]], P[I[f + j + 1]]], axis=1))
    return np.vstack(out) if out else np.zeros((0, 3, 3))


def cylinder_tris(radius, height, axis, M, sides=24):
    """USD Cylinder (가운데 원점, axis 방향 높이) 의 옆면·뚜껑 삼각형 (world)."""
    th = np.linspace(0.0, 2 * math.pi, sides + 1)
    ring = np.column_stack([radius * np.cos(th), radius * np.sin(th)])
    lo, hi = -height / 2.0, height / 2.0
    tris = []
    for k in range(sides):
        (x0, y0), (x1, y1) = ring[k], ring[k + 1]
        a, b, c, d = (x0, y0, lo), (x1, y1, lo), (x1, y1, hi), (x0, y0, hi)
        tris += [(a, b, c), (a, c, d), ((0, 0, lo), b, a), ((0, 0, hi), d, c)]
    T = np.array(tris, float)
    perm = {"X": [2, 0, 1], "Y": [1, 2, 0], "Z": [0, 1, 2]}[axis]  # 국소 z 를 axis 로
    T = T[..., perm]
    return T @ M[:3, :3] + M[3, :3]


def clip_z(T, z0, z1):
    """삼각형을 z0 ≤ z ≤ z1 판으로 자른다 (걸친 것만 Sutherland–Hodgman, 나머지는 통째로 남기거나 버린다)."""
    zmin, zmax = T[..., 2].min(axis=1), T[..., 2].max(axis=1)
    inside = (zmin >= z0) & (zmax <= z1)
    cross = ~inside & (zmax >= z0) & (zmin <= z1)
    out = [T[inside]]
    for tri in T[cross]:
        poly = list(tri)
        for plane, ge in ((z0, True), (z1, False)):
            nxt = []
            for i in range(len(poly)):
                p, q = poly[i], poly[(i + 1) % len(poly)]
                pin, qin = (p[2] >= plane, q[2] >= plane) if ge else (p[2] <= plane, q[2] <= plane)
                if pin:
                    nxt.append(p)
                if pin != qin:
                    nxt.append(p + (plane - p[2]) / (q[2] - p[2]) * (q - p))
            poly = nxt
            if len(poly) < 3:
                break
        if len(poly) >= 3:
            out.append(np.array([[poly[0], poly[i], poly[i + 1]] for i in range(1, len(poly) - 1)]))
    return np.vstack(out) if out else np.zeros((0, 3, 3))


def sample(T, density, rng):
    """삼각형 표면에서 면적 × density 개 (기댓값) 점."""
    if not len(T):
        return np.zeros((0, 3))
    a, b, c = T[:, 0], T[:, 1], T[:, 2]
    n = rng.poisson(0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1) * density)
    k = np.repeat(np.arange(len(T)), n)
    u, v = rng.random(len(k)), rng.random(len(k))
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    return a[k] + u[:, None] * (b[k] - a[k]) + v[:, None] * (c[k] - a[k])


def voxel_keys(p):
    """(x, y, z) → 칸 키. 높이 칸은 Z_EPS 아래 면이 바닥 칸 (−1) 에 들게 내린다."""
    ix = np.floor(p[:, 0] / RES).astype(np.int64) + OFF
    iy = np.floor(p[:, 1] / RES).astype(np.int64) + OFF
    iz = np.floor((p[:, 2] - Z_EPS) / RES).astype(np.int64) + OFF
    return ix | (iy << 21) | (iz << 42)


def key_centers(keys):
    m = (1 << 21) - 1
    ijk = np.column_stack([keys & m, (keys >> 21) & m, (keys >> 42) & m]).astype(np.int64) - OFF
    return (ijk + 0.5) * RES


def raster_surface(T, origin, shape):
    """수평이고 낮은 삼각형 (포장면) 이 덮는 칸 (칸 중심이 삼각형 안, 경계 포함)."""
    x0, y0 = origin
    H, W = shape
    mask = np.zeros(shape, bool)
    for a, b, c in T[:, :, :2]:
        lo, hi = np.minimum(np.minimum(a, b), c), np.maximum(np.maximum(a, b), c)
        j0, j1 = max(int(math.floor((lo[0] - x0) / RES - 0.5)), 0), min(int(math.ceil((hi[0] - x0) / RES - 0.5)), W - 1)
        i0, i1 = max(int(math.floor((lo[1] - y0) / RES - 0.5)), 0), min(int(math.ceil((hi[1] - y0) / RES - 0.5)), H - 1)
        if j1 < j0 or i1 < i0:
            continue
        X, Y = np.meshgrid(x0 + (np.arange(j0, j1 + 1) + 0.5) * RES, y0 + (np.arange(i0, i1 + 1) + 0.5) * RES)
        d = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if abs(d) < 1e-12:
            continue
        s = ((b[0] - a[0]) * (Y - a[1]) - (b[1] - a[1]) * (X - a[0])) / d  # c 쪽 무게
        t = ((X - a[0]) * (c[1] - a[1]) - (Y - a[1]) * (c[0] - a[0])) / d  # b 쪽 무게
        eps = 1e-9
        mask[i0:i1 + 1, j0:j1 + 1] |= (s >= -eps) & (t >= -eps) & (s + t <= 1 + eps)
    return mask


def capture_positions(surface, obst, origin, spacing, clearance, lattice=0.5, seed=0):
    """포장면 ∧ 장애물에서 clearance 이상인 lattice 격자점을 서로 spacing 이상 떨어지게 고른다 → [(x, y)] (지그재그)."""
    from scipy import ndimage

    x0, y0 = origin
    dist = ndimage.distance_transform_edt(~obst) * RES
    step = max(int(round(lattice / RES)), 1)
    rng = np.random.default_rng(seed)
    picked, bins = [], {}
    for r in (2.0 * clearance, clearance):  # 넓게 빈 곳 (홀·도로 가운데) 먼저
        cand = np.argwhere(surface & (dist >= r))
        cand = cand[(cand[:, 0] % step == 0) & (cand[:, 1] % step == 0)]
        for i, j in cand[rng.permutation(len(cand))]:
            px, py = x0 + (j + 0.5) * RES, y0 + (i + 0.5) * RES
            bx, by = int(px // spacing), int(py // spacing)
            if any(math.hypot(px - qx, py - qy) < spacing
                   for a in (-1, 0, 1) for b in (-1, 0, 1) for qx, qy in bins.get((bx + a, by + b), ())):
                continue
            picked.append((round(px, 3), round(py, 3)))
            bins.setdefault((bx, by), []).append((px, py))
    picked.sort(key=lambda p: (round(p[1] / spacing), p[0] if round(p[1] / spacing) % 2 == 0 else -p[0]))
    return picked


# ---------------------------------------------------------------- main
def collect(site, crop, rng):
    """충돌 형상 → (점유 표본 점, 포장면 삼각형, 통계)."""
    from pxr import Usd, UsdGeom, UsdPhysics

    x0, x1, y0, y1 = crop
    stage = Usd.Stage.Open(os.path.expanduser(site))
    cache = UsdGeom.XformCache()
    pts, surf, st = [], [], {"meshes": 0, "cylinders": 0, "triangles": 0, "clipped_triangles": 0, "samples": 0}
    for prim in stage.Traverse():  # instance proxy (나무 잎·덤불·벤치) 는 기본 Traverse 에 들어오지 않는다
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        M = np.array(cache.GetLocalToWorldTransform(prim))
        if prim.IsA(UsdGeom.Mesh):
            m = UsdGeom.Mesh(prim)
            P = np.asarray(m.GetPointsAttr().Get(), float)
            if not len(P):
                continue
            T = fan(P @ M[:3, :3] + M[3, :3], np.asarray(m.GetFaceVertexCountsAttr().Get(), int),
                    np.asarray(m.GetFaceVertexIndicesAttr().Get(), int))
            st["meshes"] += 1
        elif prim.IsA(UsdGeom.Cylinder):
            c = UsdGeom.Cylinder(prim)
            T = cylinder_tris(c.GetRadiusAttr().Get(), c.GetHeightAttr().Get(), c.GetAxisAttr().Get(), M)
            st["cylinders"] += 1
        else:
            continue
        lo, hi = T.min(axis=1), T.max(axis=1)
        T = T[(hi[:, 0] >= x0) & (lo[:, 0] <= x1) & (hi[:, 1] >= y0) & (lo[:, 1] <= y1)]
        st["triangles"] += len(T)
        if not len(T):
            continue
        cr = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        nz = np.abs(cr[:, 2]) / np.maximum(np.linalg.norm(cr, axis=1), 1e-300)
        zmin, zmax = T[..., 2].min(axis=1), T[..., 2].max(axis=1)
        terrain = "/World/Site/Terrain" in str(prim.GetPath())
        if not terrain:  # 지형은 잔디라 z 0 을 지나는 언덕 기슭도 포장면이 아니다
            surf.append(T[(nz > 0.9) & (zmin >= SURF_Z[0]) & (zmax <= SURF_Z[1])])
        keep = ~(terrain & (zmax <= Z_EPS))  # 평평한 잔디는 장애물도 포장면도 아니다
        T = clip_z(T[keep], *ZRANGE)
        st["clipped_triangles"] += len(T)
        if not len(T):
            continue
        flat = T[..., 2].max(axis=1) <= Z_EPS
        dens = DENSITY["terrain"] if terrain else DENSITY["high"]
        p = np.vstack([sample(T[~flat], dens, rng), sample(T[flat], DENSITY["floor"], rng)])
        p = p[(p[:, 0] >= x0) & (p[:, 0] <= x1) & (p[:, 1] >= y0) & (p[:, 1] <= y1)]
        st["samples"] += len(p)
        pts.append(np.unique(voxel_keys(p)))
    return np.unique(np.concatenate(pts)), np.vstack(surf), st


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--crop", nargs=4, type=float, default=[-20.0, 265.0, -60.0, 130.0], metavar=("X0", "X1", "Y0", "Y1"))
    ap.add_argument("--spacing", type=float, default=3.0, help="스캔 위치 사이 최소 거리 [m]")
    ap.add_argument("--clearance", type=float, default=0.6, help="스캔 위치와 장애물 칸 사이 최소 거리 [m]")
    ap.add_argument("--footprint", default=os.path.expanduser("~/Jazzy/Isaac/assets/cgtrader_hospital/usd/site/footprint.npz"),
                    help="건물 mask (스캔 위치를 실내·바깥으로 나눠 세는 데만 쓴다)")
    args = ap.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(0)
    out = os.path.expanduser(args.out)
    os.makedirs(out, exist_ok=True)
    keys, surf_T, st = collect(args.site, args.crop, rng)
    C = key_centers(keys)
    write_pcd(os.path.join(out, "occupancy.pcd"), C.astype(np.float32), np.zeros(len(C), np.float32))

    # 2D 칸 (make_freespace_map 과 같은 0.1 m 칸 경계)
    x0, x1, y0, y1 = args.crop
    gx0, gy0 = math.floor(x0 / RES) * RES, math.floor(y0 / RES) * RES
    W, H = int(math.ceil((x1 - gx0) / RES)), int(math.ceil((y1 - gy0) / RES))
    surface = raster_surface(surf_T, (gx0, gy0), (H, W))
    obst = np.zeros((H, W), bool)
    o = C[(C[:, 2] > OBST_Z[0]) & (C[:, 2] < OBST_Z[1])]
    oj, oi = np.floor((o[:, 0] - gx0) / RES + 1e-6).astype(int), np.floor((o[:, 1] - gy0) / RES + 1e-6).astype(int)
    ok = (oi >= 0) & (oi < H) & (oj >= 0) & (oj < W)
    obst[oi[ok], oj[ok]] = True
    si, sj = np.nonzero(surface)
    S = np.column_stack([gx0 + (sj + 0.5) * RES, gy0 + (si + 0.5) * RES, np.zeros(len(si))])
    write_pcd(os.path.join(out, "surface.pcd"), S.astype(np.float32), np.zeros(len(S), np.float32))

    pos = capture_positions(surface, obst, (gx0, gy0), args.spacing, args.clearance)
    fp = np.load(os.path.expanduser(args.footprint))
    fox, foy = fp["origin"]
    fres, fmask = float(fp["res"]), fp["mask"]

    def area_of(x, y):
        for name, (ax0, ax1, ay0, ay1) in AREAS.items():
            if ax0 <= x <= ax1 and ay0 <= y <= ay1:
                return name
        i, j = int((y - foy) // fres), int((x - fox) // fres)
        inb = 0 <= i < fmask.shape[0] and 0 <= j < fmask.shape[1] and fmask[i, j]
        return "hall" if inb else "outdoor"

    counts = {}
    for x, y in pos:
        counts[area_of(x, y)] = counts.get(area_of(x, y), 0) + 1
    positions = [[x, y, 0.0 if k % 2 == 0 else 180.0] for k, (x, y) in enumerate(pos)]
    with open(os.path.join(out, "capture_positions.json"), "w") as f:
        json.dump({"spacing_m": args.spacing, "clearance_m": args.clearance, "count": len(positions), "by_area": counts,
                   "positions": positions}, f)

    def cell(x, y):
        return int(math.floor((y - gy0) / RES)), int(math.floor((x - gx0) / RES))

    probes = {}
    for name, (x, y) in PROBE_FREE.items():
        i, j = cell(x, y)
        probes[name] = {"surface": bool(surface[i, j]), "obstacle": bool(obst[i, j]), "ok": bool(surface[i, j] and not obst[i, j])}
    for name, (x, y) in PROBE_NOT_SURFACE.items():
        i, j = cell(x, y)
        probes[name] = {"surface": bool(surface[i, j]), "ok": not bool(surface[i, j])}
    (dx0, dx1, dy0, dy1), (i0, j0), (i1, j1) = DOOR_BOX, cell(DOOR_BOX[0], DOOR_BOX[2]), cell(DOOR_BOX[1], DOOR_BOX[3])
    door_obst = int(obst[i0:i1 + 1, j0:j1 + 1].sum())
    from scipy import ndimage

    dist = ndimage.distance_transform_edt(~obst) * RES
    pmin = min(float(dist[cell(x, y)]) for x, y in pos) if pos else None
    checks = {"probes": all(p["ok"] for p in probes.values()), "door_obstacle_cells_zero": door_obst == 0,
              "positions_clearance": pmin is not None and pmin >= args.clearance - 1e-9,
              "positions_every_area": all(counts.get(a, 0) >= 1 for a in ("hall", "outdoor", *AREAS))}
    rep = {"site": args.site, "crop": args.crop, "res": RES, "z_eps": Z_EPS, "zrange": ZRANGE, "obstacle_z": OBST_Z, "surface_z": SURF_Z,
           "density": DENSITY, **st, "voxels": int(len(C)), "obstacle_cells_2d": int(obst.sum()),
           "surface_cells": int(surface.sum()), "surface_area_m2": round(float(surface.sum()) * RES * RES, 1),
           "positions": len(pos), "positions_by_area": counts, "positions_min_clearance_m": pmin,
           "door_obstacle_cells": door_obst, "probes": probes, "checks": checks, "ok": all(checks.values()),
           "seconds": round(time.time() - t0, 1)}
    with open(os.path.join(out, "occupancy_report.json"), "w") as f:
        json.dump(rep, f, indent=1, ensure_ascii=False)
    try:  # 위에서 본 그림: 회색 포장면, 검은 장애물, 빨간 스캔 위치
        from PIL import Image, ImageDraw

        img = np.full((H, W, 3), 255, np.uint8)
        img[surface] = (200, 200, 200)
        img[obst] = (40, 40, 40)
        im = Image.fromarray(img[::-1])
        d = ImageDraw.Draw(im)
        for x, y in pos:
            u, v = (x - gx0) / RES, H - (y - gy0) / RES
            d.ellipse([u - 3, v - 3, u + 3, v + 3], fill=(220, 0, 0))
        im.save(os.path.join(out, "occupancy_preview.png"))
    except Exception as e:  # noqa: BLE001 그림은 없어도 된다
        print(f"[occupancy] 미리보기 생략: {e}", flush=True)
    print(json.dumps({k: rep[k] for k in ("voxels", "surface_area_m2", "positions", "positions_by_area", "checks", "ok", "seconds")},
                     ensure_ascii=False), flush=True)
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
