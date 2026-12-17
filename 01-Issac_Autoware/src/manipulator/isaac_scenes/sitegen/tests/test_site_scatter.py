# site_terrain (높이장) 과 site_scatter (나무·덤불·가로등·벤치) 가 판정 기준 (context-notes 11-06) 을 맞추는지 보는 시험 (Kit 없음, 직접 실행)
# 실행: CUDA_VISIBLE_DEVICES="" ~/Jazzy/Isaac/IsaacSim_6.1.0/python.sh sitegen/tests/test_site_scatter.py
import hashlib
import os
import sys

import numpy as np
import yaml
from scipy import ndimage
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import site_road as sr  # noqa: E402
import site_scatter as ss  # noqa: E402
import site_terrain as stt  # noqa: E402

CFG = yaml.safe_load(open(os.path.join(HERE, "..", "..", "config", "site", "hospital_site.yaml")))
FP = os.path.expanduser(CFG["terrain"]["footprint"])
FOOT = np.load(FP) if os.path.exists(FP) else None
_, PATHS, _, LOOP = sr.build(CFG, FOOT)
Z, XS, YS, D = stt.heightfield(CFG, PATHS, FOOT)
SC = ss.build(CFG, PATHS, FOOT, Z, XS, YS, LOOP)
HALF = CFG["road"]["lane_width"] + CFG["road"]["curb"]["width"] + CFG["road"]["sidewalk"]["width"]


def mask_distance(xy):
    """건물 mask 까지 거리 (0.25 m 칸 거리 변환)."""
    fo, fr, m = FOOT["origin"], float(FOOT["res"]), FOOT["mask"]
    dist = ndimage.distance_transform_edt(~m) * fr
    i = np.clip(((xy[:, 1] - fo[1]) / fr).astype(int), 0, m.shape[0] - 1)
    j = np.clip(((xy[:, 0] - fo[0]) / fr).astype(int), 0, m.shape[1] - 1)
    inside = ((xy[:, 1] - fo[1]) / fr >= 0) & ((xy[:, 1] - fo[1]) / fr < m.shape[0]) & \
             ((xy[:, 0] - fo[0]) / fr >= 0) & ((xy[:, 0] - fo[0]) / fr < m.shape[1])
    return np.where(inside, dist[i, j], 1e9)


def test_terrain():
    tc = CFG["terrain"]
    X, Y = np.meshgrid(XS, YS)
    P = np.column_stack([X.ravel(), Y.ravel()])
    d_road, _ = cKDTree(PATHS["center"]).query(P)
    near_road = d_road <= HALF + tc["flat"] - 0.5  # 0.5 m 래스터 오차를 뺀 '10 m 안'
    in_plaza = stt._poly_mask(X, Y, PATHS["plaza_polygon"]).ravel()
    z = Z.ravel()
    assert np.all(np.abs(z[near_road | in_plaza] - tc["base"]) < 1e-6), np.abs(z[near_road] - tc["base"]).max()
    if FOOT is not None:
        near_b = mask_distance(P) <= tc["flat"] - 0.5
        assert np.all(np.abs(z[near_b] - tc["base"]) < 1e-6)
    sl = stt.slope_deg(Z, tc["cell"])
    print(f"  지형 최대 경사 {sl.max():.1f}°, 최대 높이 {Z.max():.2f} m, 평평한 꼭짓점 {np.mean(np.abs(z - tc['base']) < 1e-6) * 100:.0f}%")
    assert sl.max() <= tc["max_slope_deg"] and Z.max() <= 5.0, (sl.max(), Z.max())


def test_trees_and_props():
    ex = CFG["scatter"]["exclude"]
    print(f"  나무 {len(SC['trees'])}, 덤불 {len(SC['shrubs'])}, 가로등 {len(SC['lights'])}, 벤치 {len(SC['benches'])}")
    assert len(SC["trees"]) >= 120 and len(SC["shrubs"]) >= 100
    xy = np.array([[t["x"], t["y"]] for t in SC["trees"]])
    d_road, _ = cKDTree(PATHS["center"]).query(xy)
    assert d_road.min() >= CFG["road"]["lane_width"] + ex["road_edge"] - 0.3, d_road.min()  # 칸 중심 ±0.25 흔들림
    if FOOT is not None:
        assert mask_distance(xy).min() >= ex["building"] - 0.6, mask_distance(xy).min()
    assert not stt._poly_mask(xy[:, 0], xy[:, 1], PATHS["plaza_polygon"]).any()
    for t in SC["trees"] + SC["shrubs"]:
        _, ring = ss.base_z(Z, XS, YS, np.array([[t["x"], t["y"]]]))
        assert ring.min() - 0.3 <= t["z"] <= ring.min(), (t, ring.min())
    for p in SC["lights"] + SC["benches"]:
        d, _ = cKDTree(PATHS["center"]).query([p["x"], p["y"]])
        assert d - CFG["road"]["lane_width"] >= 1.5 - 1e-6, (p, d)


def test_deterministic():
    _, p2, _, l2 = sr.build(CFG, FOOT)
    Z2, *_ = stt.heightfield(CFG, p2, FOOT)
    s2 = ss.build(CFG, p2, FOOT, Z2, XS, YS, l2)
    h = lambda a: hashlib.sha1(np.ascontiguousarray(a).tobytes()).hexdigest()  # noqa: E731
    assert h(Z) == h(Z2)
    assert h(np.array([[t["x"], t["y"], t["z"]] for t in SC["trees"]])) == h(np.array([[t["x"], t["y"], t["z"]] for t in s2["trees"]]))


if __name__ == "__main__":
    test_terrain()
    test_trees_and_props()
    test_deterministic()
    print("test_site_scatter: 3개 통과")
