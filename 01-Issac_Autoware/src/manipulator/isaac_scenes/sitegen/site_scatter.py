# 나무·덤불 (Poisson 원판), 가로등 (바깥 인도), 벤치 (광장) 배치 (Kit 없음). 밑면 높이는 지형 높이장에서, 제외 구역·경사·근접 범위를 지킨다
"""scatter 설정: trees/shrubs {count, spacing, near, species: {이름: 비율}, scale}, exclude {road_edge, building, plaza,
max_slope_deg}, lights {spacing, height, arm, offset}, benches {count}.

- 허용 칸 (0.5 m): 차도 가장자리에서 road_edge 이상, 건물 mask 에서 building 이상, 광장에서 plaza 이상, 경사 ≤ max_slope_deg,
  범위 가장자리에서 5 m 이상. 그리고 '근접': 도로 띠 또는 건물에서 near 이내 (보이는 곳에 모은다).
- 다트 던지기 Poisson 원판 (격자 해시로 최소 간격 확인). 종은 비율대로, yaw·크기는 고르게.
- 밑면 z = 줄기 둘레 8점 (반경 0.5 m) 지형 높이의 최소 − 0.05 (떠 보이지 않게 살짝 묻는다).
- 가로등: 바깥 인도에서 차도 가장자리 + offset, spacing 간격 (승하차 구간 ±3 m 빼고), 팔은 차도 쪽.
- 벤치: 광장 북쪽 양옆 (시험 경로와 떨어진 곳).
"""
import math

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

import site_terrain as stt


def allowed_cells(cfg, paths, footprint, Z, xs, ys, near, res=0.5):
    """허용 칸 중심 좌표 (m×2)."""
    tc, ex = cfg["terrain"], cfg["scatter"]["exclude"]
    x0, x1, y0, y1 = tc["extent"]
    gx = np.arange(x0 + 5.0, x1 - 5.0, res) + res / 2
    gy = np.arange(y0 + 5.0, y1 - 5.0, res) + res / 2
    X, Y = np.meshgrid(gx, gy)
    pts = np.column_stack([X.ravel(), Y.ravel()])
    edge = cfg["road"]["lane_width"]
    d_center, _ = cKDTree(paths["center"]).query(pts)
    ok = d_center >= edge + ex["road_edge"]
    road_band = d_center <= edge + cfg["road"]["curb"]["width"] + cfg["road"]["sidewalk"]["width"]
    # 건물·광장 거리 (0.5 m 래스터 거리 변환)
    prot_b = np.zeros(X.shape, bool)
    if footprint is not None:
        fo, fr, m = footprint["origin"], float(footprint["res"]), footprint["mask"]
        i = np.floor((Y - fo[1]) / fr).astype(int)
        j = np.floor((X - fo[0]) / fr).astype(int)
        inb = (i >= 0) & (i < m.shape[0]) & (j >= 0) & (j < m.shape[1])
        prot_b[inb] = m[i[inb], j[inb]]
    d_b = (ndimage.distance_transform_edt(~prot_b) * res).ravel()
    plaza = stt._poly_mask(X, Y, paths["plaza_polygon"])
    d_p = (ndimage.distance_transform_edt(~plaza) * res).ravel()
    ok &= (d_b >= ex["building"]) & (d_p >= ex["plaza"])
    sl = stt.slope_deg(Z, xs[1] - xs[0]).max(axis=-1)  # 칸마다 큰 쪽
    ci = np.clip(((pts[:, 1] - ys[0]) / (xs[1] - xs[0])).astype(int), 0, sl.shape[0] - 1)
    cj = np.clip(((pts[:, 0] - xs[0]) / (xs[1] - xs[0])).astype(int), 0, sl.shape[1] - 1)
    ok &= sl[ci, cj] <= ex["max_slope_deg"]
    d_band = np.where(road_band, 0.0, d_center - (edge + cfg["road"]["curb"]["width"] + cfg["road"]["sidewalk"]["width"]))
    ok &= (d_band <= near) | (d_b <= near)
    return pts[ok]


def poisson(rng, cand, count, spacing, tries=30):
    """후보 칸 중심 (0.5 m) 에서 다트 던지기. 최소 간격 spacing, 최대 count 개."""
    cell = spacing / math.sqrt(2.0)
    grid, out = {}, []
    order = rng.permutation(len(cand))
    for k in order[: count * tries]:
        p = cand[k] + rng.uniform(-0.25, 0.25, 2)
        gi, gj = int(p[0] // cell), int(p[1] // cell)
        near = [grid[(gi + a, gj + b)] for a in range(-2, 3) for b in range(-2, 3) if (gi + a, gj + b) in grid]
        if any(np.hypot(*(p - q)) < spacing for q in near):
            continue
        grid[(gi, gj)] = p
        out.append(p)
        if len(out) >= count:
            break
    return np.array(out).reshape(-1, 2)


def base_z(Z, xs, ys, xy, r=0.5):
    a = np.linspace(0.0, 2 * math.pi, 8, endpoint=False)
    ring = np.stack([stt.height_at(Z, xs, ys, xy[:, 0] + r * math.cos(t), xy[:, 1] + r * math.sin(t)) for t in a])
    return ring.min(axis=0) - 0.05, ring


def place(rng, xy, Z, xs, ys, spec):
    names = list(spec["species"])
    p = np.array([spec["species"][n] for n in names], float)
    kind = rng.choice(len(names), size=len(xy), p=p / p.sum())
    z, _ = base_z(Z, xs, ys, xy)
    size = spec.get("size", {})
    return [{"species": names[k], "x": float(q[0]), "y": float(q[1]), "z": float(zz),
             "yaw": float(rng.uniform(0, 360)), "scale": float(rng.uniform(*spec["scale"]) * size.get(names[k], 1.0))}
            for k, q, zz in zip(kind, xy, z)]


def lights(cfg, loop, paths):
    lc, rd = cfg["scatter"]["lights"], cfg["road"]
    d = -(rd["lane_width"] + lc["offset"])  # 바깥 (오른쪽) 인도
    s_a, s_b = paths["dropoff_s"]
    out = []
    for s in np.arange(lc["spacing"] / 2, loop.length, lc["spacing"]):
        if s_a - 3.0 <= s <= s_b + 3.0:
            continue
        x, y, h, _ = loop.at(s)
        nx, ny = -math.sin(h), math.cos(h)
        out.append({"x": x + nx * d, "y": y + ny * d, "z": rd["curb"]["height"],
                    "yaw": math.degrees(math.atan2(ny, nx)), "height": lc["height"], "arm": lc["arm"]})  # 팔은 차도 쪽 (+d)
    return out


def benches(cfg):
    n = cfg["scatter"]["benches"]["count"]
    spots = [(188.8, 50.0, 0.0), (188.8, 56.0, 0.0), (203.8, 50.0, 180.0), (203.8, 56.0, 180.0)]
    return [{"x": x, "y": y, "z": 0.0, "yaw": yaw} for x, y, yaw in spots[:n]]


def build(cfg, paths, footprint, Z, xs, ys, loop):
    sc = cfg["scatter"]
    rng = np.random.default_rng(cfg["seed"] + 1)
    trees_xy = poisson(rng, allowed_cells(cfg, paths, footprint, Z, xs, ys, sc["trees"]["near"]),
                       sc["trees"]["count"], sc["trees"]["spacing"])
    shrub_c = allowed_cells(cfg, paths, footprint, Z, xs, ys, sc["shrubs"]["near"])
    if len(trees_xy):  # 덤불은 나무 줄기에서 2 m 떨어진다
        dt, _ = cKDTree(trees_xy).query(shrub_c)
        shrub_c = shrub_c[dt >= 2.0]
    shrubs_xy = poisson(rng, shrub_c, sc["shrubs"]["count"], sc["shrubs"]["spacing"])
    return {"trees": place(rng, trees_xy, Z, xs, ys, sc["trees"]), "shrubs": place(rng, shrubs_xy, Z, xs, ys, sc["shrubs"]),
            "lights": lights(cfg, loop, paths), "benches": benches(cfg)}
