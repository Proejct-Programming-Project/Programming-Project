# 목적지 지점 그래프 규칙 (place_graph) 의 단위 시험: 도착 yaw, 후보 링크, 강연결, Dijkstra, 구간 목표
import math

from autoware_isaac_interface import place_graph as pg

# 병원 부지 1층 지도의 목적지 10곳 (config/freespace/hospital_site_freespace.yaml places 와 같은 순서·좌표)
NAMES = ["출발점", "승하차장", "광장", "로비", "홀 입구", "홀 서쪽", "도로 북쪽", "도로 북서", "도로 서쪽", "홀 동쪽"]
XY = [(228.0, 26.5), (200.0, 26.5), (192.2, 45.0), (192.2, 70.0), (192.2, 92.0), (165.0, 100.0),
      (170.0, 26.5), (150.0, 26.5), (133.25, 5.0), (220.0, 100.0)]
LIMIT = pg.axis_limit(70.0, 0.2, 0.905, 1.0)  # costmap 70 m·0.2 m, 외형 0.905 m, window_spare_min 1.0 → 32.895 m


def idx(name):
    return NAMES.index(name)


def euclid_weights(links):
    return {(a, b): math.hypot(XY[b][0] - XY[a][0], XY[b][1] - XY[a][1]) for a, b in links}


def test_snap_and_wrap():
    assert pg.snap_yaw(0.0) == 0.0 and pg.snap_yaw(44.9) == 0.0 and pg.snap_yaw(45.1) == 90.0
    assert pg.snap_yaw(179.0) == 180.0 and pg.snap_yaw(-179.0) == 180.0 and pg.snap_yaw(-100.0) == -90.0
    assert pg.wrap_deg(190.0) == -170.0 and pg.wrap_deg(-180.0) == -180.0


def test_route_yaws_of_the_11_leg_test_are_reproduced():
    """11구간 시험 경로 (S, G1..G11) 의 yaw 가 '들어오는 방위각을 동서남북에 맞춤' 으로 그대로 나온다."""
    route = [(228.0, 26.5, 180.0), (200.0, 26.5, 180.0), (192.2, 45.0, 90.0), (192.2, 70.0, 90.0), (192.2, 92.0, 90.0),
             (165.0, 100.0, 180.0), (195.0, 100.0, 0.0), (192.2, 70.0, -90.0), (192.2, 40.0, -90.0),
             (170.0, 26.5, 180.0), (150.0, 26.5, 180.0), (133.25, 5.0, -90.0)]
    for a, b in zip(route[:-1], route[1:]):
        assert pg.arrival_yaw(a, b) == b[2], (a, b)


def test_axis_limit_matches_check_window():
    assert abs(LIMIT - 32.895) < 1e-9


def test_candidate_links_are_the_12_expected_pairs():
    links = pg.candidate_links(XY, LIMIT)
    pairs = {frozenset((NAMES[a], NAMES[b])) for a, b in links}
    want = {frozenset(p) for p in [("출발점", "승하차장"), ("승하차장", "광장"), ("승하차장", "도로 북쪽"), ("광장", "로비"),
                                   ("광장", "도로 북쪽"), ("로비", "홀 입구"), ("로비", "홀 서쪽"), ("로비", "홀 동쪽"),
                                   ("홀 입구", "홀 서쪽"), ("홀 입구", "홀 동쪽"), ("도로 북쪽", "도로 북서"), ("도로 북서", "도로 서쪽")]}
    assert pairs == want
    assert len(links) == 24 and all((b, a) in links for a, b in links)


def test_start_yaws_include_incoming_arrivals_and_spawn():
    links = pg.candidate_links(XY, LIMIT)
    sy = pg.start_yaws(XY, links, spawn=(idx("출발점"), 180.0))
    assert sy[idx("출발점")] == [0.0, 180.0]  # 승하차장에서 들어오면 동쪽 (0), spawn 은 서쪽 (180)
    assert sy[idx("로비")] == [-90.0, 90.0]  # 광장에서 북쪽, 홀 쪽 세 곳에서 남쪽
    assert sy[idx("도로 서쪽")] == [-90.0]


def test_place_headings_restrict_arrival_yaw():
    """모서리를 비스듬히 건너는 도로 서쪽 → 도로 북서 (방위각 52.1°) 는 동서남북이면 북쪽 (연석을 봄), 차도 방향 후보면 동쪽이다."""
    a, b = XY[idx("도로 서쪽")], XY[idx("도로 북서")]
    assert pg.arrival_yaw(a, b) == 90.0
    assert pg.arrival_yaw(a, b, (0, 180)) == 0.0 and isinstance(pg.arrival_yaw(a, b, (0, 180)), float)
    hd = [pg.CARDINALS] * len(XY)
    for n in ("출발점", "도로 북쪽", "도로 북서"):
        hd[idx(n)] = (0.0, 180.0)
    hd[idx("도로 서쪽")] = (90.0, -90.0)
    links = pg.candidate_links(XY, LIMIT)
    assert pg.start_yaws(XY, links, headings=hd)[idx("도로 북서")] == [0.0, 180.0]
    plain = pg.start_yaws(XY, links)
    for n in NAMES:  # 도로 북서 말고는 차도 방향 후보를 줘도 출발 yaw 후보가 같다
        if n != "도로 북서":
            assert pg.start_yaws(XY, links, headings=hd)[idx(n)] == plain[idx(n)], n
    w = euclid_weights(links)
    _, path = pg.plan_route(w, {idx("홀 서쪽"): 0.0}, idx("도로 서쪽"))
    legs = pg.legs_for(XY, path, headings=hd)
    assert legs[-1][0] == idx("도로 서쪽") and legs[-1][3] == -90.0


def test_approach_yaw_faces_the_planned_approach():
    """끝 회전이 15° 를 넘으면 접선에서 15° 안인 후보, 없으면 접선이다 (12-05 S0c 약국 → 입원실 A 는 0° → 134.1°)."""
    ward = (0.0, 180.0)
    assert pg.approach_yaw(0.0, 134.1, ward) == 134.1 and pg.approach_yaw(180.0, 134.1, ward) == 134.1
    assert pg.approach_yaw(0.0, 45.9, ward) == 45.9 and pg.approach_yaw(0.0, -134.06, ward) == -134.1  # 0.1° 반올림
    assert pg.approach_yaw(0.0, 10.0, ward) is None and pg.approach_yaw(0.0, -15.0, ward) is None  # 15° 까지는 그대로
    assert pg.approach_yaw(90.0, 178.0, ward) == 180.0 and pg.approach_yaw(90.0, -170.0, ward) == 180.0  # 접선 15° 안 후보
    assert pg.approach_yaw(0.0, 95.0) == 90.0 and isinstance(pg.approach_yaw(0.0, 95.0), float)
    assert pg.approach_yaw(179.0, -179.0) is None and pg.approach_yaw(0.0, None, ward) is None  # ±180° 둘레, 접선 모름
    assert pg.approach_yaw(-90.0, 45.0) == 45.0  # 동서남북 동률 (0°·90°) 은 앞 값 0° 인데 45° 떨어져 접선을 쓴다
    assert pg.approach_yaw(0.0, 20.0, ward, max_turn=25.0) is None and pg.approach_yaw(0.0, 30.0, ward, max_turn=25.0) == 30.0


def test_strongly_connected():
    links = pg.candidate_links(XY, LIMIT)
    assert pg.strongly_connected(len(XY), links)
    cut = [(a, b) for a, b in links if {a, b} != {idx("도로 북서"), idx("도로 서쪽")}]
    assert not pg.strongly_connected(len(XY), cut)
    one_way = [(a, b) for a, b in links if (a, b) != (idx("도로 서쪽"), idx("도로 북서"))]
    assert not pg.strongly_connected(len(XY), one_way)  # 들어갈 수는 있어도 나올 수 없다


def test_plan_route_from_a_place():
    w = euclid_weights(pg.candidate_links(XY, LIMIT))
    cost, path = pg.plan_route(w, {idx("출발점"): 0.0}, idx("홀 서쪽"))
    assert [NAMES[i] for i in path] == ["출발점", "승하차장", "광장", "로비", "홀 서쪽"]
    legs = pg.legs_for(XY, path)
    assert [(NAMES[i], yaw) for i, _, _, yaw in legs] == [("승하차장", 180.0), ("광장", 90.0), ("로비", 90.0), ("홀 서쪽", 90.0)]
    assert abs(cost - sum(w[(a, b)] for a, b in zip(path[:-1], path[1:]))) < 1e-9
    assert pg.plan_route(w, {idx("로비"): 0.0}, idx("로비")) == (0.0, [idx("로비")])
    assert pg.legs_for(XY, [idx("로비")]) == []


def test_plan_route_from_outside_places():
    w = euclid_weights(pg.candidate_links(XY, LIMIT))
    robot = (185.0, 30.0)
    assert pg.at_place(XY, robot, 1.0) is None
    starts = pg.virtual_starts(XY, robot, LIMIT)
    assert set(starts) == {idx("승하차장"), idx("광장"), idx("도로 북쪽")}
    cost, path = pg.plan_route(w, starts, idx("로비"))
    assert [NAMES[i] for i in path] == ["광장", "로비"]
    legs = pg.legs_for(XY, path, start_xy=robot)
    assert [(NAMES[i], yaw) for i, _, _, yaw in legs] == [("광장", 90.0), ("로비", 90.0)]
    assert abs(cost - (math.hypot(7.2, 15.0) + 25.0)) < 1e-9


def test_at_place_and_unreachable():
    assert pg.at_place(XY, (200.5, 26.8), 1.0) == idx("승하차장")
    assert pg.at_place(XY, (205.0, 26.5), 1.0) is None
    links = [(a, b) for a, b in pg.candidate_links(XY, LIMIT) if b != idx("도로 서쪽")]
    assert pg.plan_route(euclid_weights(links), {idx("출발점"): 0.0}, idx("도로 서쪽")) is None
    assert pg.virtual_starts(XY, (100.0, -40.0), LIMIT) == {}


def test_allowed_links():
    cand = pg.candidate_links(XY, LIMIT)
    links = pg.allowed_links(cand, NAMES, [["출발점", "승하차장"], ["로비", "광장"]])
    assert sorted(links) == sorted([(idx("출발점"), idx("승하차장")), (idx("승하차장"), idx("출발점")),
                                    (idx("광장"), idx("로비")), (idx("로비"), idx("광장"))])
    for bad in ([["출발점", "홀 서쪽"]], [["출발점", "없는 곳"]]):  # 축 창 밖, 없는 이름
        try:
            pg.allowed_links(cand, NAMES, bad)
            raise AssertionError(f"{bad} 를 받으면 안 된다")
        except ValueError:
            pass
