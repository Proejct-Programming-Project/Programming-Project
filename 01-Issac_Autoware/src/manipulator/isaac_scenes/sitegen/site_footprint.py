# 건물 USD 에서 부지 좌표 (1층 바닥 z=0) 의 접면 격자를 만든다: 벽 칸 (수평 단면), 바닥 윗면 높이, 건물 mask (Kit 없음, pxr+numpy)
"""실행: CUDA_VISIBLE_DEVICES="" ~/Jazzy/Isaac/IsaacSim_6.1.0/python.sh sitegen/site_footprint.py \\
        --building <hospital.usda> --floor-z 0.152 --out <폴더> [--exclude <prim 경로 앞부분> ...]

- 벽 칸. 높이 0.5·1.0·1.5·2.0 m 수평 단면이다. 면 다각형과 평면의 교점을 면 안 수평 방향으로 정렬해 짝수-홀수로 구간을 만든다.
  오목 면도 맞다 (부채꼴 삼각분할을 쓰지 않는다. 그 방식은 E1 같은 홈을 메운다).
- 바닥 윗면. |법선 z| > 0.9, 평균 높이 −0.25..3.0 m 인 면의 내부 칸 (짝수-홀수 점-다각형) 과 칸별 최고 높이다.
- mask. 벽 ∪ 바닥 칸에 구멍을 채우고 0.5 m 넓힌다. 지형은 이 안에 만들지 않는다.
출력. footprint.npz (origin, res, wall, floor_top (없으면 NaN), mask), footprint.png, footprint.json (요약, E1 단면 검사, 남쪽 경계).
"""
import argparse
import json
import math
import os
import time

import numpy as np

SLICE_Z = (0.5, 1.0, 1.5, 2.0)
E1 = (184.92, 199.45, 61.24)  # 주 출입구 x 범위와 문 면 y (출입구 분석, 부지 좌표)


def meshes(path, floor_z, exclude):
    """(경로, 부지 좌표 점 N×3, faceVertexCounts, faceVertexIndices) 를 낸다."""
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(path)
    cache = UsdGeom.XformCache()
    for prim in stage.Traverse():
        sp = str(prim.GetPath())
        if not prim.IsA(UsdGeom.Mesh) or any(sp.startswith(e) for e in exclude):
            continue
        m = UsdGeom.Mesh(prim)
        pts = m.GetPointsAttr().Get()
        counts = m.GetFaceVertexCountsAttr().Get()
        if pts is None or counts is None or len(pts) == 0:
            continue
        M = np.array(cache.GetLocalToWorldTransform(prim))  # 행 벡터 규약: p' = p·M
        P = np.asarray(pts, float) @ M[:3, :3] + M[3, :3]
        P[:, 2] -= floor_z
        yield sp, P, np.asarray(counts, int), np.asarray(m.GetFaceVertexIndicesAttr().Get(), int)


class Grid:
    def __init__(self, x0, x1, y0, y1, res):
        self.x0, self.y0, self.res = x0, y0, res
        self.nx, self.ny = int(math.ceil((x1 - x0) / res)), int(math.ceil((y1 - y0) / res))
        self.wall = np.zeros((self.ny, self.nx), bool)
        self.floor_top = np.full((self.ny, self.nx), np.nan)

    def ij(self, x, y):
        i = np.floor((np.asarray(y) - self.y0) / self.res).astype(int)
        j = np.floor((np.asarray(x) - self.x0) / self.res).astype(int)
        ok = (i >= 0) & (i < self.ny) & (j >= 0) & (j < self.nx)
        return i[ok], j[ok]

    def mark_segments(self, seg, step=0.1):
        """seg (K×4: x0 y0 x1 y1) 를 따라 step 간격으로 벽 칸을 칠한다."""
        if not len(seg):
            return
        seg = np.asarray(seg)
        L = np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1])
        n = np.maximum(np.ceil(L / step).astype(int), 1) + 1
        k = np.repeat(np.arange(len(seg)), n)
        t = np.concatenate([np.linspace(0.0, 1.0, m) for m in n])
        x = seg[k, 0] + t * (seg[k, 2] - seg[k, 0])
        y = seg[k, 1] + t * (seg[k, 3] - seg[k, 1])
        self.wall[self.ij(x, y)] = True

    def mark_polygon(self, xy, z):
        """다각형 (부지 xy) 내부 칸 중심 (짝수-홀수) 의 바닥 윗면 높이를 최대값으로 갱신한다."""
        r = self.res
        j0 = max(int(math.floor((xy[:, 0].min() - self.x0) / r)), 0)
        j1 = min(int(math.floor((xy[:, 0].max() - self.x0) / r)), self.nx - 1)
        i0 = max(int(math.floor((xy[:, 1].min() - self.y0) / r)), 0)
        i1 = min(int(math.floor((xy[:, 1].max() - self.y0) / r)), self.ny - 1)
        if j1 < j0 or i1 < i0:
            return
        cx = self.x0 + (np.arange(j0, j1 + 1) + 0.5) * r
        cy = self.y0 + (np.arange(i0, i1 + 1) + 0.5) * r
        X, Y = np.meshgrid(cx, cy)
        inside = point_in_polygon(X.ravel(), Y.ravel(), xy).reshape(X.shape)
        if not inside.any():  # 칸보다 작은 면은 무게중심 칸 하나
            i, j = self.ij([xy[:, 0].mean()], [xy[:, 1].mean()])
            if len(i):
                self.floor_top[i, j] = np.fmax(self.floor_top[i, j], z)
            return
        sub = self.floor_top[i0:i1 + 1, j0:j1 + 1]
        sub[inside] = np.fmax(sub[inside], z)


def point_in_polygon(px, py, poly):
    """짝수-홀수 규칙 (오목 다각형 가능)."""
    inside = np.zeros(px.shape, bool)
    x0, y0 = poly[:, 0], poly[:, 1]
    x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
    for a, b, c, d in zip(x0, y0, x1, y1):
        cross = (b > py) != (d > py)
        if not cross.any():
            continue
        xi = a + (py - b) * (c - a) / np.where(d != b, d - b, 1e-12)
        inside ^= cross & (px < xi)
    return inside


def slice_face(V, h):
    """면 다각형 V (k×3) 와 평면 z=h 의 교선 구간 목록 (짝수-홀수)."""
    z = V[:, 2] - h
    zn = np.roll(z, -1)
    cross = (z < 0) != (zn < 0)
    if cross.sum() < 2:
        return []
    Vn = np.roll(V, -1, axis=0)
    t = z[cross] / (z[cross] - zn[cross])
    P = V[cross, :2] + t[:, None] * (Vn[cross, :2] - V[cross, :2])
    n = newell(V)
    d = np.array([-n[1], n[0]])  # 면 안의 수평 방향 = n × z 의 xy
    if np.linalg.norm(d) < 1e-9:
        return []
    order = np.argsort(P @ d)
    P = P[order]
    return [np.concatenate([P[2 * k], P[2 * k + 1]]) for k in range(len(P) // 2)]


def newell(V):
    Vn = np.roll(V, -1, axis=0)
    return np.array([np.sum((V[:, 1] - Vn[:, 1]) * (V[:, 2] + Vn[:, 2])),
                     np.sum((V[:, 2] - Vn[:, 2]) * (V[:, 0] + Vn[:, 0])),
                     np.sum((V[:, 0] - Vn[:, 0]) * (V[:, 1] + Vn[:, 1]))])


def build(path, floor_z, exclude, extent, res):
    g = Grid(*extent, res)
    n_mesh = n_slice = n_floor = 0
    for _, P, counts, idx in meshes(path, floor_z, exclude):
        n_mesh += 1
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        zf = P[idx, 2]
        zmin, zmax = np.minimum.reduceat(zf, starts), np.maximum.reduceat(zf, starts)
        xy = P[idx, :2]
        xmin, xmax = np.minimum.reduceat(xy[:, 0], starts), np.maximum.reduceat(xy[:, 0], starts)
        ymin, ymax = np.minimum.reduceat(xy[:, 1], starts), np.maximum.reduceat(xy[:, 1], starts)
        near = (xmax >= extent[0]) & (xmin <= extent[1]) & (ymax >= extent[2]) & (ymin <= extent[3])
        segs = []
        for h in SLICE_Z:
            for f in np.nonzero(near & (zmin < h) & (zmax > h))[0]:
                a, b = starts[f], starts[f] + counts[f]
                segs += slice_face(P[idx[a:b]], h)
                n_slice += 1
        g.mark_segments(segs)
        for f in np.nonzero(near & (zmax > -0.25) & (zmin < 3.0))[0]:
            a, b = starts[f], starts[f] + counts[f]
            V = P[idx[a:b]]
            nrm = newell(V)
            ln = np.linalg.norm(nrm)
            if ln < 1e-12 or abs(nrm[2]) / ln < 0.9:
                continue
            zc = float(V[:, 2].mean())
            if -0.25 <= zc <= 3.0:
                g.mark_polygon(V[:, :2], zc)
                n_floor += 1
    return g, {"meshes": n_mesh, "slice_faces": n_slice, "floor_faces": n_floor}


EXTENT = (-20.0, 270.0, 20.0, 130.0)


def compute(building, floor_z, exclude, extent=EXTENT, res=0.25):
    """(npz 로 쓸 배열 dict, 보고 dict, Grid). 배열: origin, res, wall, floor_top, mask."""
    from scipy import ndimage

    t0 = time.time()
    g, stats = build(os.path.expanduser(building), floor_z, exclude, extent, res)
    floor = ~np.isnan(g.floor_top)
    mask = ndimage.binary_fill_holes(g.wall | floor)
    mask = ndimage.binary_dilation(mask, iterations=int(round(0.5 / res)))

    # E1 단면 검사: 문 면 y±0.75 m, x 안쪽 0.5 m 띠의 벽 칸 수 (0 이면 열려 있다)
    i, j = g.ij(np.arange(E1[0] + 0.5, E1[1] - 0.5, 0.05), np.full(int((E1[1] - E1[0] - 1.0) / 0.05) + 1, E1[2]))
    e1_band = g.wall[max(i.min() - 3, 0):i.max() + 4, j.min():j.max() + 1] if len(i) else np.zeros((0, 0), bool)
    # 남쪽 경계: x 1 m 칸마다 mask 의 최소 y (고리 북쪽 인도선을 이보다 2 m 남쪽에 둔다)
    south = {}
    for x in range(int(extent[0]), int(extent[1])):
        jj = slice(int((x - g.x0) / g.res), int((x + 1 - g.x0) / g.res))
        col = mask[:, jj].any(axis=1)
        if col.any():
            south[x] = round(g.y0 + np.argmax(col) * g.res, 2)
    rep = {**stats, "seconds": round(time.time() - t0, 1), "grid": [g.nx, g.ny], "res": g.res,
           "wall_cells": int(g.wall.sum()), "floor_cells": int(floor.sum()), "mask_cells": int(mask.sum()),
           "e1_band_wall_cells": int(e1_band.sum()), "exclude": list(exclude), "south_edge_y": south}
    arrays = {"origin": np.array([g.x0, g.y0]), "res": g.res, "wall": g.wall, "floor_top": g.floor_top, "mask": mask}
    return arrays, rep, g


def save(out_dir, arrays, rep, g):
    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(os.path.join(out_dir, "footprint.npz"), **arrays)
    with open(os.path.join(out_dir, "footprint.json"), "w") as f:
        json.dump(rep, f, indent=1)
    floor, mask = ~np.isnan(g.floor_top), arrays["mask"]
    try:
        import cv2

        img = np.full((g.ny, g.nx, 3), 255, np.uint8)
        ft = np.nan_to_num(g.floor_top, nan=0.0)
        shade = (200 - np.clip(ft, 0, 3) / 3 * 150).astype(np.uint8)
        img[floor] = np.stack([shade[floor]] * 3, axis=1)
        img[mask & ~floor & ~g.wall] = (230, 230, 180)
        img[g.wall] = (0, 0, 220)
        cv2.imwrite(os.path.join(out_dir, "footprint.png"), img[::-1])  # 위쪽 = 북
    except ImportError:
        pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--building", required=True)
    ap.add_argument("--floor-z", type=float, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude", nargs="*", default=[], help="빼고 볼 prim 경로 앞부분 (예: 끌 포장면 Mesh472)")
    ap.add_argument("--extent", nargs=4, type=float, default=list(EXTENT), metavar=("X0", "X1", "Y0", "Y1"))
    ap.add_argument("--res", type=float, default=0.25)
    args = ap.parse_args()
    arrays, rep, g = compute(args.building, args.floor_z, args.exclude, args.extent, args.res)
    save(args.out, arrays, rep, g)
    print(json.dumps({k: v for k, v in rep.items() if k != "south_edge_y"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
