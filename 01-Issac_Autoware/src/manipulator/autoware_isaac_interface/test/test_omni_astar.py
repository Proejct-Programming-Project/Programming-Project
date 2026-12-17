# omni 계획 순수 모듈 (omni_astar) 시험: 빈 방 직선, ㄱ자 복도 최단·여유·곡률, 원호 기하, 꼭짓점 합치기, 여유 띠 안 출발, OSM 읽기, 차로 모드 (우측통행)
import math
import os
import tempfile

import numpy as np

from autoware_isaac_interface import make_freespace_map as M
from autoware_isaac_interface import omni_astar as O
from autoware_isaac_interface import road_lanes as R

ROOM = [[0.0, 20.0, 0.0, 10.0]]
ELL = [[0.0, 20.0, 0.0, 4.0], [16.0, 20.0, 0.0, 20.0]]  # 동서 복도 + 남북 복도 (폭 4 m, 안쪽 모서리 (16, 4))


def test_empty_room_is_straight():
    om = O.OmniMap(ROOM)
    r = om.plan((3.0, 5.0, 2.0), (17.0, 5.0, -1.0))
    assert r["ok"], r["error"]
    assert abs(r["length_m"] - 14.0) < 1e-6 and r["corners"] == 0
    assert np.allclose(r["arr"][:, 2], 0.0) and np.allclose(r["arr"][-1, :2], [17.0, 5.0])


def test_ell_corridor_short_clear_and_smooth():
    om = O.OmniMap(ELL)
    s, g = (2.0, 2.0), (18.0, 18.0)
    r = om.plan(s, g)
    assert r["ok"], r["error"]
    ref = O.shortest_2d(om, s, g)
    assert ref is not None and ref <= r["length_m"] <= 1.05 * ref
    assert r["clear_min_m"] >= O.CLEARANCE_M
    assert O.max_curvature(r["arr"]) <= 1.0 / O.R_MIN_M + 1e-3
    yaw = r["arr"][:, 2]
    jump = np.abs((np.diff(yaw) + math.pi) % (2 * math.pi) - math.pi)
    assert jump.max() <= O.STEP_M / O.R_MIN_M + 1e-3  # 접선 yaw 가 끊기지 않는다


def test_fillet_geometry():
    v = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0)]
    f = O.fillet(v, 1.2, O.R_MIN_M, 0.6, 0.5)
    assert not f["error"] and f["radii"][1] == 1.2
    arr = O.sample_path(f["verts"], f["radii"], 0.05)
    s = O.arc_len(arr[:, :2])
    assert abs(s - (20.0 - 2 * 1.2 + 1.2 * math.pi / 2)) < 1e-3
    assert abs(O.max_curvature(arr) - 1 / 1.2) < 0.01
    assert np.allclose(arr[0], [0, 0, 0]) and np.allclose(arr[-1], [10, 10, math.pi / 2])


def test_close_same_side_corners_merge():
    v = [(0.0, 0.0), (10.0, 0.0), (10.5, 0.5), (10.5, 10.0)]
    f = O.fillet(v, 1.2, O.R_MIN_M, 0.6, 0.5)
    assert not f["error"] and f["merged"] == 1 and len(f["verts"]) == 3
    assert np.allclose(f["verts"][1], [10.5, 0.0])


def test_short_s_bend_fails():
    v = [(0.0, 0.0), (10.0, 0.0), (10.5, 0.5), (20.0, 0.5)]  # 왼쪽 45° 뒤 바로 오른쪽 45° (합칠 수 없다)
    f = O.fillet(v, 1.2, O.R_MIN_M, 0.6, 0.5)
    assert f["error"]


def test_start_inside_band():
    om = O.OmniMap(ROOM)
    r = om.plan((3.0, 0.75), (17.0, 5.0))  # 벽에서 0.75 m: 띠 안이지만 외접원 + 0.02 보다 멀다
    assert r["ok"], r["error"]
    assert r["start_link"] and np.allclose(r["arr"][0, :2], [3.0, 0.75])
    bad = om.plan((3.0, 0.5), (17.0, 5.0))
    assert not bad["ok"] and bad["error"].startswith("출발")


def test_read_parking_lots_roundtrip():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "m.osm")
        M.write_osm(p, np.array(ELL), {"x": (30.0, 40.0), "y": 30.0, "width": 3.0, "id": 9100000})
        assert np.allclose(O.read_parking_lots(p), ELL)


def test_clearance_exact():
    om = O.OmniMap(ROOM)
    d = om.clearance_exact(np.array([[3.0, 0.75], [10.0, 5.0], [-1.0, 5.0]]))
    assert abs(d[0] - 0.75) < 1e-6 and abs(d[1] - 5.0) < 1e-6 and d[2] == 0.0


# ---------------------------------------------------------------- 차로 모드 (2026-12-06 우측통행)
RING = [[0.0, 0.0, 8.0], [60.0, 0.0, 8.0], [60.0, 40.0, 8.0], [0.0, 40.0, 8.0]]  # 중심선 반시계, 모서리 R 8, 차로 2 × 3.5 m
PLAZA = [22.0, 38.0, 43.5, 55.0]  # 북쪽 변 가운데에 붙은 광장 (섬·바깥은 막힘)


def ring_rects(lanes):
    """도로 띠 (|d| ≤ 3.5, 부동소수 오차로 가장자리 줄이 빠지지 않게 + 0.05) 를 0.2 m 가로 띠 직사각형으로 칠하고 (칸 중심 ± 0.1) 광장을 더한다."""
    xs = np.arange(-6.0, 66.0, 0.2) + 0.1
    rects = []
    for y in np.arange(-6.0, 46.0, 0.2) + 0.1:
        _, d, _ = lanes.frame(np.column_stack([xs, np.full(len(xs), y)]))
        e = np.flatnonzero(np.diff(np.r_[0, (np.abs(d) <= 3.55).astype(int), 0]))
        rects += [[xs[a] - 0.1, xs[b - 1] + 0.1, y - 0.1, y + 0.1] for a, b in zip(e[::2], e[1::2])]
    return rects + [PLAZA]


RING_LANES = R.RoadLanes(RING, 3.5)
RING_RECTS = ring_rects(RING_LANES)
RING_MAP = O.OmniMap(RING_RECTS, lanes=RING_LANES)


def check_lane_plan(r):
    assert r["ok"], r["error"]
    lc = r["lane_check"]
    assert lc["wrong_way"] == 0 and lc["off_band"] == 0, lc
    assert r["clear_min_m"] >= O.CLEARANCE_M
    assert O.max_curvature(r["arr"]) <= 1.0 / O.R_MIN_M + 1e-3
    yaw = r["arr"][:, 2]
    assert (np.abs((np.diff(yaw) + math.pi) % (2 * math.pi) - math.pi) <= O.STEP_M / O.R_MIN_M + 1e-3).all()


def test_ring_map_lane_links():
    om = RING_MAP
    assert om.lane_clear_min >= 1.6 and all(om.link_counts[k] >= 20 for k in ("merge", "exit", "cross_in", "cross_out"))
    assert om.road[om.cell(30.0, 41.75)] and not om.road[om.cell(30.0, 44.0)]


def test_plaza_to_west_road_southbound_merges_right():
    r = RING_MAP.plan((30.0, 50.0), (-1.75, 20.0))  # 서쪽 변 바깥 차로 (남행)
    check_lane_plan(r)
    assert r["crossings"] == 0 and r["start_kind"] == "grid" and r["goal_kind"] == "lane"
    arr = r["arr"]
    _, d, _ = RING_LANES.frame(arr[:, :2])
    on = np.abs(d) <= 3.6
    assert on.sum() > 100 and (d[on] < -0.3).all()  # 도로 위는 모두 바깥 차로 쪽 (북서 모서리도 가운데선을 넘지 않는다)
    assert abs(math.degrees(O.wrap(arr[-1, 2] + math.pi / 2))) < 1.0  # 남쪽을 보고 도착


def test_plaza_to_west_road_northbound_one_uturn():
    r = RING_MAP.plan((30.0, 50.0), (1.75, 20.0))  # 서쪽 변 안쪽 차로 (북행)
    check_lane_plan(r)
    assert r["crossings"] == 1  # 바깥 차로로 내려가 유턴 한 번 (안쪽 차로로 들어가 한 바퀴 도는 것보다 짧다)
    assert abs(math.degrees(O.wrap(r["arr"][-1, 2] - math.pi / 2))) < 1.0


def test_road_start_to_plaza_behind_uturn_and_left_turn():
    r = RING_MAP.plan((15.0, 41.75), (30.0, 50.0))  # 북쪽 변 바깥 차로 (서행) 에서 뒤쪽 광장으로
    check_lane_plan(r)
    assert r["crossings"] == 2 and r["start_kind"] == "uturn"
    assert r["length_m"] < 40.0  # 한 바퀴 (약 170 m) 돌지 않는다


def test_same_lane_ahead_goes_direct_and_off_road_pair_unchanged():
    r = RING_MAP.plan((50.0, 41.75), (35.0, 41.75))
    check_lane_plan(r)
    assert r["start_kind"] == "direct" and abs(r["length_m"] - 15.0) < 1e-6 and r["crossings"] == 0
    a, b = RING_MAP.plan((25.0, 50.0), (35.0, 52.0)), O.OmniMap(RING_RECTS).plan((25.0, 50.0), (35.0, 52.0))
    assert a["ok"] and b["ok"] and a["arr"].shape == b["arr"].shape and np.abs(a["arr"] - b["arr"]).max() < 1e-9


def test_lanes_not_matching_map_are_detected():
    """차로 파일이 지도와 어긋나면 (고리를 2.5 m 옮김) 차로 마디가 벽에 붙는다. omni_planner 는 이것으로 오류를 내고 끝낸다."""
    shifted = R.RoadLanes([[x + 2.5, y, r] for x, y, r in RING], 3.5)
    om = O.OmniMap(RING_RECTS, lanes=shifted)
    assert om.lane_clear_min < O.CLEARANCE_M
