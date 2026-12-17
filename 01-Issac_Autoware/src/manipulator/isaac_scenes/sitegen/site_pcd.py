# 합성한 부지 USD (건물·도로·지형·콜라이더) 의 표면을 면적 비례로 표본화해 Autoware 점군 지도 (PCD, map = Isaac world) 를 만든다 (Kit 없음)
"""실행: CUDA_VISIBLE_DEVICES="" ~/Jazzy/Isaac/IsaacSim_6.1.0/python.sh sitegen/site_pcd.py \\
        --site <hospital_site.usda> --out <maps/hospital_site> [--crop X0 X1 Y0 Y1] [--zmax 12] [--density 25] [--voxel 0.1]

- 메시 (건물·차도·인도·광장·지형) 의 삼각형 (면은 부채꼴. 오목 면은 building_over 가 이미 나눴다) 을 면적 × density 개 점으로 고르게 뽑는다.
- 원기둥 콜라이더 (나무 줄기·가로등 기둥) 의 옆면도 뽑는다. 나무 잎·덤불·벤치 (instance) 는 넣지 않는다.
- crop 범위·zmax 아래만 남기고 voxel 격자로 하나씩 고른다. 출력은 pointcloud_map.pcd (x y z intensity) 와 map_projector_info.yaml (Local).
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


def sample_triangles(P, rng, density):
    """삼각형 (k×3×3) 표면에서 면적 × density 개 (기댓값) 점."""
    a, b, c = P[:, 0], P[:, 1], P[:, 2]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    n = rng.poisson(area * density)
    k = np.repeat(np.arange(len(P)), n)
    u, v = rng.random(len(k)), rng.random(len(k))
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    return a[k] + u[:, None] * (b[k] - a[k]) + v[:, None] * (c[k] - a[k])


def mesh_triangles(mesh, M):
    P = np.asarray(mesh.GetPointsAttr().Get(), float)
    C = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), int)
    I = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), int)
    if not len(P) or not len(C):
        return np.zeros((0, 3, 3))
    W = P @ M[:3, :3] + M[3, :3]
    starts = np.concatenate([[0], np.cumsum(C)[:-1]])
    tris = []
    for n in np.unique(C[C >= 3]):
        f = starts[C == n]
        for j in range(1, n - 1):  # 부채꼴 (볼록 면 전제)
            tris.append(np.stack([W[I[f]], W[I[f + j]], W[I[f + j + 1]]], axis=1))
    return np.vstack(tris) if tris else np.zeros((0, 3, 3))


def main():
    from pxr import Usd, UsdGeom

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--crop", nargs=4, type=float, default=[70.0, 320.0, -110.0, 95.0], metavar=("X0", "X1", "Y0", "Y1"))
    ap.add_argument("--zmax", type=float, default=12.0)
    ap.add_argument("--density", type=float, default=25.0, help="면적당 점 수 [1/m²] (voxel 전)")
    ap.add_argument("--voxel", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    stage = Usd.Stage.Open(os.path.expanduser(args.site))
    cache = UsdGeom.XformCache()
    x0, x1, y0, y1 = args.crop
    pts, stats = [], {"meshes": 0, "cylinders": 0}
    for prim in stage.Traverse():  # instance proxy (나무·덤불·벤치) 는 기본 Traverse 에 들어오지 않는다
        if prim.IsA(UsdGeom.Mesh):
            M = np.array(cache.GetLocalToWorldTransform(prim))
            T = mesh_triangles(UsdGeom.Mesh(prim), M)
            if not len(T):
                continue
            lo, hi = T.min(axis=1), T.max(axis=1)
            keep = (hi[:, 0] >= x0) & (lo[:, 0] <= x1) & (hi[:, 1] >= y0) & (lo[:, 1] <= y1) & (lo[:, 2] <= args.zmax)
            if keep.any():
                pts.append(sample_triangles(T[keep], rng, args.density))
                stats["meshes"] += 1
        elif prim.IsA(UsdGeom.Cylinder):
            cyl = UsdGeom.Cylinder(prim)
            r, h = cyl.GetRadiusAttr().Get(), cyl.GetHeightAttr().Get()
            M = np.array(cache.GetLocalToWorldTransform(prim))
            n = rng.poisson(2 * math.pi * r * h * args.density)
            th, z = rng.uniform(0, 2 * math.pi, n), rng.uniform(-h / 2, h / 2, n)
            local = np.column_stack([r * np.cos(th), r * np.sin(th), z])
            pts.append(local @ M[:3, :3] + M[3, :3])
            stats["cylinders"] += 1
    P = np.vstack(pts)
    P = P[(P[:, 0] >= x0) & (P[:, 0] <= x1) & (P[:, 1] >= y0) & (P[:, 1] <= y1) & (P[:, 2] <= args.zmax)]
    raw = len(P)
    key = np.floor(P / args.voxel).astype(np.int64)
    _, first = np.unique(key, axis=0, return_index=True)
    P = P[np.sort(first)]
    os.makedirs(os.path.expanduser(args.out), exist_ok=True)
    out = os.path.expanduser(args.out)
    write_pcd(os.path.join(out, "pointcloud_map.pcd"), P.astype(np.float32), np.zeros(len(P), np.float32))
    with open(os.path.join(out, "map_projector_info.yaml"), "w") as f:
        f.write("projector_type: Local\n")
    rep = {**stats, "points_raw": raw, "points": len(P), "voxel": args.voxel, "crop": args.crop, "zmax": args.zmax,
           "density": args.density, "seconds": round(time.time() - t0, 1),
           "z_range": [float(P[:, 2].min()), float(P[:, 2].max())]}
    with open(os.path.join(out, "site_pcd_report.json"), "w") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep, ensure_ascii=False))


if __name__ == "__main__":
    main()
