# site_road 가 만든 순환로·광장·시험 경로가 판정 기준 (context-notes 11-06) 을 맞추는지 보는 시험 (Kit 없음, 직접 실행)
# 실행: CUDA_VISIBLE_DEVICES="" ~/Jazzy/Isaac/IsaacSim_6.1.0/python.sh sitegen/tests/test_site_road.py
# 겹침 시험은 건물 USD (git 밖) 가 있을 때만 돈다
import os
import sys

import numpy as np
import yaml
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import site_footprint as sf  # noqa: E402
import site_road as sr  # noqa: E402

CFG = yaml.safe_load(open(os.path.join(HERE, "..", "..", "config", "site", "hospital_site.yaml")))
FP = os.path.expanduser(CFG["terrain"]["footprint"])
FOOT = np.load(FP) if os.path.exists(FP) else None
MESHES, PATHS, REP, LOOP = sr.build(CFG, FOOT)


def self_intersections(poly):
    """닫힌 꺾은선의 이웃 아닌 선분끼리 교차 수."""
    a, b = poly, np.roll(poly, -1, axis=0)
    n, cnt = len(a), 0
    for i in range(n):
        j = np.arange(i + 2, n)
        if i == 0:
            j = j[j != n - 1]
        p, r = a[i], b[i] - a[i]
        q, s = a[j], b[j] - a[j]
        den = r[0] * s[:, 1] - r[1] * s[:, 0]
        ok = np.abs(den) > 1e-12
        t = ((q[:, 0] - p[0]) * s[:, 1] - (q[:, 1] - p[1]) * s[:, 0]) / np.where(ok, den, 1)
        u = ((q[:, 0] - p[0]) * r[1] - (q[:, 1] - p[1]) * r[0]) / np.where(ok, den, 1)
        cnt += int(np.sum(ok & (t > 0) & (t < 1) & (u > 0) & (u < 1)))
    return cnt


def test_loop_and_width():
    assert 300.0 <= REP["loop_length"] <= 420.0, REP["loop_length"]
    assert np.abs(MESHES["road"]["points"][:, 2]).max() <= 1e-3
    d, _ = cKDTree(PATHS["edge_inner"]).query(PATHS["edge_outer"])
    assert abs(d.min() - 7.0) <= 0.01 and abs(d.max() - 7.0) <= 0.01, (d.min(), d.max())
    assert REP["min_inner_walk_radius"] >= 3.0, REP["min_inner_walk_radius"]
    for dd in (-5.65, -3.65, -3.5, 3.5, 3.65, 5.65):
        assert self_intersections(sr.offset_line(LOOP, dd, step=0.5)) == 0, dd


def test_dropoff_and_plaza():
    assert REP["dropoff_length"] >= 15.0, REP["dropoff_length"]
    curb = PATHS["curb_xy"]
    gap = (curb[:, 1] > 27.0) & (curb[:, 1] < 29.5) & (curb[:, 0] > 185.0) & (curb[:, 0] < 209.0)
    assert not gap.any(), "승하차 구간에 연석 점이 있다"
    P = MESHES["plaza"]["points"]
    assert np.abs(P[:, 2]).max() == 0.0
    top = P[np.abs(P[:, 1] - 61.25) < 1e-6]  # E1 문 면 (61.24) 에 닿는 칸 위쪽 꼭짓점 줄
    xs = np.unique(np.round(top[:, 0], 3))
    assert xs.min() <= 187.75 and xs.max() >= 199.25 and np.all(np.diff(xs) <= 0.25 + 1e-6), (xs.min(), xs.max())
    bottom = P[np.abs(P[:, 1] - 28.25) < 1e-6]  # 차도 가장자리에 닿는 줄
    assert bottom[:, 0].min() <= 184.0 + 1e-6 and bottom[:, 0].max() >= 210.0 - 1e-6


def test_route():
    r = PATHS["route"]
    seg = np.linalg.norm(np.diff(r, axis=0), axis=1)
    assert seg.max() <= 0.051 and np.allclose(r[0], r[-1], atol=1e-6), (seg.max(), r[0], r[-1])
    d, _ = cKDTree(sr.offset_line(LOOP, -CFG["road"]["lane_width"] / 2, step=0.005)).query(r)  # 점 간격 오차 < 3 mm
    on_lane = (r[:, 1] < 20.0)  # 승하차 연결부를 뺀 고리 구간
    assert d[on_lane].max() <= 0.01, d[on_lane].max()
    assert 380.0 <= REP["route_length"] <= 440.0, REP["route_length"]
    assert abs(PATHS["start"][2] + 90.0) < 1e-6


def test_overlap_with_building_floor():
    if FOOT is None:
        print("  (건물 탐침이 없어 겹침 시험을 건너뜀)")
        return
    g, _ = sf.build(os.path.expanduser(CFG["building"]), CFG["floor_z"], [CFG["building_over"]["deactivate"][0].replace(
        "/World/Building/hospital", "/World/hospital")], (183.0, 212.0, 27.0, 62.5), 0.05)
    floor0 = np.abs(g.floor_top) < 0.003
    pz = sr.plaza(CFG, FOOT)[1]
    yc = g.y0 + (np.arange(g.ny) + 0.5) * g.res
    xc = g.x0 + (np.arange(g.nx) + 0.5) * g.res
    X, Y = np.meshgrid(xc, yc)
    i = np.floor((Y - pz["origin"][1]) / pz["cell"]).astype(int)
    j = np.floor((X - pz["origin"][0]) / pz["cell"]).astype(int)
    ok = (i >= 0) & (i < pz["cells"].shape[0]) & (j >= 0) & (j < pz["cells"].shape[1])
    plaza5 = np.zeros(X.shape, bool)
    plaza5[ok] = pz["cells"][i[ok], j[ok]]
    both = int((plaza5 & floor0).sum())
    print(f"  광장·건물 바닥 겹침 5 cm 칸 {both}")
    assert both == 0, both


if __name__ == "__main__":
    print({k: round(v, 3) if isinstance(v, float) else v for k, v in REP.items()})
    test_loop_and_width()
    test_dropoff_and_plaza()
    test_route()
    test_overlap_with_building_floor()
    print("test_site_road: 4개 통과")
