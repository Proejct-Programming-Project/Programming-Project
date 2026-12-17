# path_metrics 차로 판정 부분 시험: 판정 점 (지점 + 다른 차로 자리), drive_test 구간, 끝 잇기 벽 거리 규칙, L1–L4 판정 논리
import numpy as np

from autoware_isaac_interface import omni_astar as O
from autoware_isaac_interface import path_metrics as PM
from autoware_isaac_interface import road_lanes as R

RING = [[0.0, 0.0, 8.0], [60.0, 0.0, 8.0], [60.0, 40.0, 8.0], [0.0, 40.0, 8.0]]  # test_omni_astar 와 같은 고리 (북쪽 변 y 40)


def test_lane_points_add_other_lane_spot():
    lanes = R.RoadLanes(RING, 3.5)
    pts = dict(PM.lane_points(["A", "B", "C"], [(30.0, 41.75), (30.0, 20.0), (30.0, 40.0)], lanes))
    # A 는 바깥 차로 가운데 (북쪽 변 반시계 = 서행) 라 안쪽 차로 자리만 더한다. B 는 도로 밖, C 는 가운데선 위라 두 자리 다
    assert np.allclose(pts["A"], (30.0, 41.75)) and np.allclose(pts["A (안쪽 차로)"], (30.0, 38.25))
    assert "A (바깥 차로)" not in pts and not any(n.startswith("B (") for n in pts)
    assert np.allclose(pts["C (바깥 차로)"], (30.0, 41.75)) and np.allclose(pts["C (안쪽 차로)"], (30.0, 38.25))
    assert PM.en("도로 서쪽 (안쪽 차로)") == "road W (inner lane)" and PM.en("약국") == "pharmacy" and PM.en("X") == "X"


def test_g_legs_from_drive_goals():
    plan = {"spawn": [228.0, 26.5, 180.0], "names": ["G1", "G2"], "goals": [[200.0, 26.5, 180.0], [192.2, 45.0, 90.0]]}
    legs = PM.g_legs(plan)
    assert [(a[0], b[0]) for a, b in legs] == [("S", "G1"), ("G1", "G2")]
    assert legs[0][0][1] == (228.0, 26.5) and legs[1][1][1] == (192.2, 45.0)
    assert PM.g_legs({"places": []}) == []


def test_clear_margin_end_link_uses_end_m():
    om = O.OmniMap([[0.0, 20.0, 0.0, 10.0]])
    r = om.plan((3.0, 0.75), (17.0, 5.0))  # 벽에서 0.75 m 출발 (여유 띠 안이라 잇기 구간)
    assert r["ok"] and r["start_link"]
    raw = float((om.clearance_exact(r["arr"][:, :2]) - O.CLEARANCE_M).min())
    assert raw < 0.0 <= PM.clear_margin(om, r)  # 잇기 구간은 END_M 만 지키면 된다
    r2 = om.plan((3.0, 5.0), (17.0, 5.0))
    assert abs(PM.clear_margin(om, r2) - (r2["clear_min_m"] - O.CLEARANCE_M)) < 1e-3


def good_row(**kw):
    row = {"kind": "place", "from": "a", "to": "b", "new_ok": True, "new_error": "", "plan_s": 0.1, "wrong_way": 0, "off_band": 0,
           "worst": None, "wrong_way_all": 0, "off_band_all": 0, "clear_margin_m": 0.5, "end_link": False,
           "validator_curvature_max": 0.8, "new_on_road": True, "old_on_road": True, "ratio_new_old": 1.2, "crossings": 0,
           "old_crossings": 1, "old_wrong_way": 30, "old_off_band": 2}
    row.update(kw)
    return row


def test_judge_lanes_each_criterion():
    indoor = good_row(new_on_road=False, old_on_road=False, l4=True, l4_gap_m=0.0, ratio_new_old=1.0)
    j = PM.judge_lanes([good_row(), indoor])
    assert all(j[k] for k in ("L1", "L2", "L3", "L4"))
    assert j["road_pairs"] == 1 and j["road_ratio_median"] == 1.2 and j["crossings_hist"] == {"0": 1}
    assert j["old_crossings_hist"] == {"1": 1} and j["old_road_pairs_violating"] == 1

    def judged(**kw):
        return PM.judge_lanes([good_row(**kw), indoor])
    assert not judged(new_ok=False, new_error="이어진 길이 없다")["L1"]
    assert not judged(plan_s=1.2)["L1"] and judged(plan_s=1.2)["L2"]
    assert not judged(wrong_way=1, worst=[1.0, 2.0, "역주행"])["L2"] and not judged(off_band=2)["L2"]
    assert judged(wrong_way_all=3)["L2"]  # 잇기 구간 위반은 보고만 (L2 는 잇기 제외)
    assert not judged(clear_margin_m=-0.01)["L3"] and not judged(validator_curvature_max=1.1)["L3"]
    assert not PM.judge_lanes([good_row(), {**indoor, "l4_gap_m": 0.002}])["L4"]
    far = PM.judge_lanes([good_row(), {**indoor, "l4_gap_m": float("inf")}])
    assert not far["L4"] and far["l4_diff"] == [("a", "b", "점 개수 다름")]
    assert not PM.judge_lanes([good_row()])["L4"]  # L4 대상이 없으면 판정할 수 없다
