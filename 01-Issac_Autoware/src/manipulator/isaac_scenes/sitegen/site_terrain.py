# 부지 지형 높이장: 보호 구역 (도로·인도·광장·건물) 에서 일정 거리 안은 평평 (−0.03), 그 밖은 완만한 잔디 언덕과 가장자리 둔덕 (Kit 없음)
"""높이 h(x, y) = base + ramp(d) · max(hill(x, y), berm(e)), 상한 max_height.

- d: 보호 구역까지 거리 (0.5 m 래스터의 거리 변환). 보호 구역 = 도로 중심선에서 인도 바깥선까지 띠 ∪ 광장 다각형 ∪ 건물 mask.
- ramp(d) = smoothstep((d − flat) / ramp): d ≤ flat 이면 정확히 0 → z = base.
- hill = min + (max − min) · 값 잡음 (spacing 간격 무작위 격자를 3차 보간, 0..1 로 자름).
- berm(e) = height · smoothstep(1 − e / width), e = 범위 가장자리까지 거리 (지평선을 닫는다).
격자 메시 (cell 간격 사각형, 꼭짓점 UV = xy 미터). seed 가 같으면 같은 높이장이 나온다.
"""
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree


def smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _poly_mask(X, Y, poly):
    inside = np.zeros(X.shape, bool)
    for (a, b), (c, d) in zip(poly, np.roll(poly, -1, axis=0)):
        cross = (b > Y) != (d > Y)
        xi = a + (Y - b) * (c - a) / np.where(d != b, d - b, 1e-12)
        inside ^= cross & (X < xi)
    return inside


def protected(cfg, paths, footprint, res=0.5):
    """보호 구역 bool 래스터와 (원점, 해상도). paths 는 site_road.build 의 경로 dict."""
    x0, x1, y0, y1 = cfg["terrain"]["extent"]
    nx, ny = int(round((x1 - x0) / res)), int(round((y1 - y0) / res))
    X, Y = np.meshgrid(x0 + (np.arange(nx) + 0.5) * res, y0 + (np.arange(ny) + 0.5) * res)
    rd = cfg["road"]
    half = rd["lane_width"] + rd["curb"]["width"] + rd["sidewalk"]["width"]
    d_road, _ = cKDTree(paths["center"]).query(np.column_stack([X.ravel(), Y.ravel()]))
    prot = (d_road <= half + 0.05).reshape(X.shape)
    prot |= _poly_mask(X, Y, paths["plaza_polygon"])
    if footprint is not None:
        fo, fr, m = footprint["origin"], float(footprint["res"]), footprint["mask"]
        i = np.floor((Y - fo[1]) / fr).astype(int)
        j = np.floor((X - fo[0]) / fr).astype(int)
        ok = (i >= 0) & (i < m.shape[0]) & (j >= 0) & (j < m.shape[1])
        b = np.zeros(X.shape, bool)
        b[ok] = m[i[ok], j[ok]]
        # 0.25 m mask 를 0.5 m 칸 중심으로만 보면 가는 벽을 놓칠 수 있어 한 칸 넓힌다
        prot |= ndimage.binary_dilation(b, iterations=1)
    return prot, np.array([x0, y0]), res


def value_noise(rng, shape_xy, spacing, cell):
    """spacing [m] 간격 무작위 격자를 cell [m] 격자로 3차 보간한 0..1 잡음 (ny×nx)."""
    nx, ny = shape_xy
    gx, gy = int(np.ceil(nx * cell / spacing)) + 3, int(np.ceil(ny * cell / spacing)) + 3
    coarse = rng.random((gy, gx))
    zoom = spacing / cell
    fine = ndimage.zoom(coarse, zoom, order=3, mode="reflect")
    return np.clip(fine[:ny, :nx], 0.0, 1.0)


def heightfield(cfg, paths, footprint):
    """꼭짓점 높이 (ny+1 × nx+1), 꼭짓점 좌표 축, 보호 거리 d, 보고 dict."""
    tc = cfg["terrain"]
    x0, x1, y0, y1 = tc["extent"]
    c = tc["cell"]
    xs = np.arange(x0, x1 + 1e-9, c)
    ys = np.arange(y0, y1 + 1e-9, c)
    X, Y = np.meshgrid(xs, ys)
    prot, po, pr = protected(cfg, paths, footprint)
    dist = ndimage.distance_transform_edt(~prot) * pr  # 보호 칸 중심까지 거리 [m]
    i = np.clip(np.round((Y - po[1]) / pr - 0.5).astype(int), 0, prot.shape[0] - 1)
    j = np.clip(np.round((X - po[0]) / pr - 0.5).astype(int), 0, prot.shape[1] - 1)
    d = dist[i, j]
    rng = np.random.default_rng(cfg["seed"])
    hc = tc["hill"]
    hill = hc["min"] + (hc["max"] - hc["min"]) * value_noise(rng, (len(xs), len(ys)), hc["spacing"], c)
    e = np.minimum.reduce([X - x0, x1 - X, Y - y0, y1 - Y])
    berm = tc["berm"]["height"] * smoothstep(1.0 - e / tc["berm"]["width"])
    ramp = smoothstep((d - tc["flat"]) / tc["ramp"])
    h = ramp * np.maximum(hill, berm)
    Z = tc["base"] + np.minimum(h, tc["max_height"] - tc["base"])
    Z[ramp == 0.0] = tc["base"]  # 평평한 구역은 정확히 base
    return Z, xs, ys, d


def slope_deg(Z, cell):
    """사각형마다 두 삼각형 법선의 기울기 [deg] (ny × nx × 2)."""
    a, b, cc, dd = Z[:-1, :-1], Z[:-1, 1:], Z[1:, 1:], Z[1:, :-1]
    # 삼각형 (a, b, c): 기울기 (b−a)/cell, (c−b)/cell / (a, c, d): (c−d)/cell, (d−a)/cell
    g1 = np.hypot((b - a) / cell, (cc - b) / cell)
    g2 = np.hypot((cc - dd) / cell, (dd - a) / cell)
    return np.degrees(np.arctan(np.stack([g1, g2], axis=-1)))


def mesh(Z, xs, ys):
    """격자 메시 dict (사각형, 위에서 반시계, UV = xy)."""
    ny, nx = Z.shape
    X, Y = np.meshgrid(xs, ys)
    P = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    ii, jj = np.meshgrid(np.arange(ny - 1), np.arange(nx - 1), indexing="ij")
    k = (ii * nx + jj).ravel()
    idx = np.column_stack([k, k + 1, k + nx + 1, k + nx])
    return {"points": P, "counts": np.full(len(idx), 4), "indices": idx.ravel(), "st": P[:, :2].copy(),
            "material": "grass", "double_sided": False}


def height_at(Z, xs, ys, x, y):
    """격자 높이장의 양선형 보간."""
    c = xs[1] - xs[0]
    fx = np.clip((np.asarray(x) - xs[0]) / c, 0, len(xs) - 1 - 1e-9)
    fy = np.clip((np.asarray(y) - ys[0]) / c, 0, len(ys) - 1 - 1e-9)
    j, i = np.floor(fx).astype(int), np.floor(fy).astype(int)
    tx, ty = fx - j, fy - i
    return (Z[i, j] * (1 - tx) * (1 - ty) + Z[i, j + 1] * tx * (1 - ty) + Z[i + 1, j + 1] * tx * ty + Z[i + 1, j] * (1 - tx) * ty)
