# 순환로 차로 모듈 (road_lanes) 시험: 부호 있는 d·지점 차로 자리, 마디 짝·곧은 마디, 유턴·광장 연결·출발 도착 잇기, 차로 검사·건넘, 파일 읽기 쓰기
import math
import os
import tempfile

import numpy as np

from autoware_isaac_interface import road_lanes as R

LOOP = [[135.0, -46.25, 12.0], [249.5, -46.25, 12.0], [249.5, 24.75, 12.0], [135.0, 24.75, 12.0]]  # 부지 순환로 (반시계)
RL = R.RoadLanes(LOOP, 3.5)


def lane_path(lane, k0, m):
    """차로 lane 의 마디 k0 부터 진행 방향 m 마디 점열 (x, y, yaw)."""
    ks = [RL.ahead(k0, lane, i) for i in range(m)]
    yaw = np.arctan2(RL.lane_dir[lane, ks, 1], RL.lane_dir[lane, ks, 0])
    return np.column_stack([RL.lane_xy[lane, ks], yaw])


def poly_path(verts, step=0.1):
    """꺾은선 → 점 (x, y, 조각 방향 yaw) (원호 없음)."""
    out = []
    for a, b in zip(verts[:-1], verts[1:]):
        a, b = np.asarray(a, float), np.asarray(b, float)
        n = max(1, int(math.ceil(np.hypot(*(b - a)) / step)))
        yaw = math.atan2(b[1] - a[1], b[0] - a[0])
        out += [(*(a + (b - a) * t), yaw) for t in np.linspace(0.0, 1.0, n + 1)[:-1]]
    out.append((*np.asarray(verts[-1], float), out[-1][2]))
    return np.array(out)


def node_x(lane, x, y):
    """(x, y) 에 가장 가까운 차로 lane 마디 번호."""
    return int(np.argmin(np.hypot(RL.lane_xy[lane, :, 0] - x, RL.lane_xy[lane, :, 1] - y)))


def test_signed_offset_and_lane_target():
    for (x, y), want in (((170.0, 26.5), -1.75), ((170.0, 23.0), 1.75), ((133.25, 0.0), -1.75), ((192.0, -48.0), -1.75)):
        assert abs(float(RL.frame([[x, y]])[1][0]) - want) < 0.01, (x, y)
    assert np.allclose(RL.lane_target(170.0, 26.5, 180.0), (170.0, 26.5), atol=0.01)  # 북쪽 도로 서행 = 바깥 차로 (지금 자리)
    assert np.allclose(RL.lane_target(170.0, 26.5, 0.0), (170.0, 23.0), atol=0.01)  # 동행 = 안쪽 차로
    assert np.allclose(RL.lane_target(170.0, 26.5, 150.0), (170.0, 26.5), atol=0.01)
    assert np.allclose(RL.lane_target(170.0, 26.5, 45.0), (170.0, 23.0), atol=0.01)
    assert RL.lane_target(170.0, 26.5, 90.0) is None  # 수직 도착은 옮기지 않는다
    assert RL.lane_target(170.0, 35.0, 0.0) is None  # 도로 밖
    assert np.allclose(RL.lane_target(133.25, 0.0, 90.0), (136.75, 0.0), atol=0.01)  # 서쪽 도로 북행 = 안쪽 차로
    assert np.allclose(RL.lane_target(133.25, 0.0, -90.0), (133.25, 0.0), atol=0.01)
    assert list(RL.on_road([[170.0, 26.5], [170.0, 28.3], [170.0, 29.0], [192.0, 0.0]])) == [True, True, False, False]


def test_nodes_pairs_and_straight():
    assert RL.n == 701 and abs(RL.step - RL.length / 701) < 1e-12
    assert np.allclose(np.hypot(*(RL.lane_xy[0] - RL.lane_xy[1]).T), 3.5)
    assert np.allclose((RL.lane_dir[0] * RL.lane_dir[1]).sum(axis=1), -1.0)
    assert np.allclose(RL.frame(RL.lane_xy[0])[1], -1.75, atol=0.01) and np.allclose(RL.frame(RL.lane_xy[1])[1], 1.75, atol=0.01)
    s = RL.s
    # s = 0 은 북서 호 출구 (135, 12.75), 서쪽 직선 0..47, 남서 호 47..65.85
    assert RL.straight[np.argmin(np.abs(s - 23.0))] and RL.straight[np.argmin(np.abs(s - 44.0))]
    assert not RL.straight[np.argmin(np.abs(s - 46.0))] and not RL.straight[np.argmin(np.abs(s - 56.0))]
    assert not RL.straight[np.argmin(np.abs(s - 1.0))] and not RL.straight[np.argmin(np.abs(s - 349.5))]
    straight_m = 2 * (114.5 - 24.0) + 2 * (71.0 - 24.0) - 8 * R.STRAIGHT_M  # 직선 넷에서 양끝 창을 뺀 길이
    assert abs(RL.straight.sum() * RL.step - straight_m) <= 4 * RL.step
    assert RL.land == 5


def test_ahead_and_node_near():
    assert RL.ahead(10, 0, 3) == 13 and RL.ahead(10, 1, 3) == 7 and RL.ahead(0, 1, 1) == RL.n - 1
    for lane, ahead, lo, hi in ((0, True, 101.2, 101.7), (1, True, 98.3, 98.8), (0, False, 98.3, 98.8), (1, False, 101.2, 101.7)):
        k = RL.node_near(100.0, lane, 1.2, ahead)
        assert lo - 1e-6 <= RL.s[k] <= hi + 1e-6, (lane, ahead, RL.s[k])
    assert RL.s[RL.node_near(RL.length - 0.3, 0, 1.2, True)] < 1.5  # 고리 끝을 넘어간다


def test_uturns():
    ut = RL.uturns()
    assert len(ut) == 2 * int(RL.straight.sum())
    for a, k, b, land, pts, cost in ut[:: max(1, len(ut) // 40)]:
        assert b == 1 - a and land == RL.ahead(k, b, RL.land) and RL.straight[k]
        assert np.allclose(pts[0], RL.lane_xy[a, k]) and np.allclose(pts[1], RL.lane_xy[b, k]) and np.allclose(pts[2], RL.lane_xy[b, land])
        assert abs(cost - (3.5 + RL.land * RL.step + R.CROSS_PENALTY_M)) < 1e-6


def test_start_goal_and_direct_links_on_north_road():
    links = {kind: (lane, k, pts, cost) for lane, k, pts, cost, kind in RL.start_links(170.0, 26.5)}
    lane, k, pts, cost = links["lane"]
    assert lane == 0 and 168.3 <= RL.lane_xy[0, k, 0] <= 168.8 and abs(RL.lane_xy[0, k, 1] - 26.5) < 1e-6  # 바깥 차로 서쪽 1.2 m 앞
    lane, k, pts, cost = links["uturn"]
    assert lane == 1 and abs(pts[1][0] - 170.0) <= 0.26 and abs(pts[1][1] - 23.0) < 1e-6  # 그 자리에서 안쪽 차로로 수직 유턴
    assert abs(RL.lane_xy[1, k, 0] - pts[1][0] - RL.land * RL.step) < 1e-6  # 안쪽 차로 동쪽 2.5 m 에 내린다
    assert abs(cost - (np.hypot(*(pts[1] - pts[0])) + RL.land * RL.step + R.CROSS_PENALTY_M)) < 1e-6
    (lane, k, pts, cost, kind), = RL.goal_links(170.0, 23.0)
    assert lane == 1 and 168.3 <= RL.lane_xy[1, k, 0] <= 168.8 and np.allclose(pts[-1], (170.0, 23.0))  # 안쪽 차로 동행이라 뒤 = 서쪽
    assert RL.direct_ok((170.0, 26.5), (165.0, 26.5))  # 바깥 차로 서행
    assert not RL.direct_ok((170.0, 26.5), (175.0, 26.5))  # 바깥 차로 동행 = 역주행
    assert not RL.direct_ok((170.0, 26.5), (160.0, 23.0))  # 가운데선을 넘는다
    # 굽은 곳 (북동 호 가운데) 출발은 유턴 후보가 없다
    k_arc = int(np.argmin(np.abs(RL.s - 231.6)))
    assert not RL.straight[k_arc] and [kind for *_, kind in RL.start_links(*RL.lane_xy[0, k_arc])] == ["lane"]


def fake_plaza():
    """북쪽 도로 승하차 구간 (x 184–210) 바깥 (y > 28.3) 만 광장인 가짜 지도."""
    def attach(p):
        return ((round(p[0], 1), round(p[1], 1)), (float(p[0]), float(p[1]))) if p[1] > 28.3 and 184.0 < p[0] < 210.0 else None
    return attach


def test_plaza_links_fake_plaza():
    links = RL.plaza_links(fake_plaza(), lambda pts: np.full(len(pts), 9.0), 0.82)
    kinds = {k: [lk for lk in links if lk["kind"] == k] for k in ("merge", "exit", "cross_in", "cross_out")}
    assert all(len(v) >= 30 for v in kinds.values()), {k: len(v) for k, v in kinds.items()}
    assert all(lk["side"] == -1 for lk in links)
    for lk in kinds["merge"]:  # 바깥 차로 (서행) 로 우회전 합류: 광장 끝은 2.05 m 북·동 (뒤)
        L = RL.lane_xy[0, lk["k"]]
        assert lk["lane"] == 0 and np.allclose(lk["pts"][-1], L) and np.allclose(lk["p"], L + (2.05, 2.05), atol=1e-6)
        assert abs(lk["cost"] - 2.05 * math.sqrt(2)) < 1e-6
    for lk in kinds["exit"]:
        L = RL.lane_xy[0, lk["k"]]
        assert np.allclose(lk["pts"][0], L) and np.allclose(lk["p"], L + (-2.05, 2.05), atol=1e-6)
    for lk in kinds["cross_in"]:  # 광장 → 안쪽 차로 (동행) 좌회전: 수직으로 건너 동쪽 2.5 m 에 내린다
        p, F, land = lk["pts"]
        assert lk["lane"] == 1 and abs(F[1] - 23.0) < 1e-6 and abs(F[0] - p[0]) < 1e-6 and abs(land[0] - F[0] - RL.land * RL.step) < 1e-6
        assert abs(lk["cost"] - (6.75 + RL.land * RL.step + R.CROSS_PENALTY_M)) < 1e-6  # 광장 끝 |d| 5.0 → 안쪽 차로 1.75
    for lk in kinds["cross_out"]:
        F, p = lk["pts"]
        assert lk["lane"] == 1 and abs(F[1] - 23.0) < 1e-6 and abs(p[1] - 29.75) < 1e-6 and abs(lk["cost"] - (6.75 + R.CROSS_PENALTY_M)) < 1e-6
    assert RL.plaza_links(fake_plaza(), lambda pts: np.full(len(pts), 0.5), 0.82) == []  # 벽에 가까우면 없다


def test_lane_check_and_crossings():
    outer = lane_path(0, 0, 400)  # 서쪽 도로 → 남서 호 → 남쪽 도로 → … (호 둘 포함)
    r = RL.lane_check(outer)
    assert r["road_pts"] == 400 and r["wrong_way"] == 0 and r["off_band"] == 0 and r["worst"] is None
    rev = outer.copy()
    rev[:, 2] += math.pi
    assert RL.lane_check(rev)["wrong_way"] == 400
    inner = lane_path(1, 300, 400)
    assert RL.lane_check(inner)["wrong_way"] == 0 and RL.lane_check(inner)["off_band"] == 0
    center = np.column_stack([RL.center, np.arctan2(RL.tangent[:, 1], RL.tangent[:, 0])])
    assert RL.lane_check(center)["off_band"] == RL.n  # 가운데선 위를 따라 달림
    assert RL.crossings(outer[:, :2]) == 0
    # 북쪽 도로 바깥 차로 서행 → 수직 유턴 → 안쪽 차로 동행
    ut = poly_path([(190.0, 26.5), (180.0, 26.5), (180.0, 23.0), (195.0, 23.0)])
    r = RL.lane_check(ut)
    assert r["wrong_way"] == 0 and r["off_band"] == 0 and RL.crossings(ut[:, :2]) == 1
    # 광장에서 도로를 수직으로 가로질러 섬 쪽으로: 건넘 1, 위반 없음
    across = poly_path([(170.0, 30.0), (170.0, 20.0)])
    assert RL.crossings(across[:, :2]) == 1 and RL.lane_check(across)["wrong_way"] == 0
    # 안쪽 차로를 서행 (역주행) 하는 첫 3 m 는 skip 으로 뺄 수 있다
    bad_start = poly_path([(190.0, 23.0), (187.0, 23.0), (187.0, 26.5), (170.0, 26.5)])
    assert RL.lane_check(bad_start)["wrong_way"] > 0
    assert RL.lane_check(bad_start, skip=(3.3, 0.0))["wrong_way"] == 0
    assert abs(RL.road_length(lane_path(0, 360, 50)[:, :2]) - 49 * RL.step) < 0.01  # 동쪽 직선 (s 180–205)


def test_dump_load_roundtrip():
    with tempfile.TemporaryDirectory() as d:
        assert R.RoadLanes.load(d) is None
        RL.dump(os.path.join(d, R.LANES_FILE), {"osm_sha256": "x"})
        r2 = R.RoadLanes.load(d)
        assert r2.n == RL.n and np.allclose(r2.lane_xy, RL.lane_xy) and np.array_equal(r2.straight, RL.straight)
