# 주행 시험 영상 (drive_video.py) 의 순수 함수 시험: 계획 묶기, 구간 시각, 자막, 지금 계획, 자르는 구간, 자취 솎기 (Kit 없음, 직접 실행)
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import drive_video as dr  # noqa: E402

PLAN = [{"leg": "0", "t": "17.38", "x": "228.0", "y": "26.5"}, {"leg": "0", "t": "17.38", "x": "227.8", "y": "26.5"},
        {"leg": "0", "t": "30.0", "x": "220.0", "y": "26.5"}, {"leg": "0", "t": "30.0", "x": "210.0", "y": "26.5"},
        {"leg": "1", "t": "58.48", "x": "200.0", "y": "26.5"}, {"leg": "1", "t": "58.48", "x": "195.0", "y": "40.0"}]
LEGS = [{"name": "G1", "goal": "200 26.5 180", "arrived": "True", "final_distance_m": "0.0792", "final_heading_error_deg": "1.3755"},
        {"name": "G2", "goal": "192.2 45 90", "arrived": "False", "final_distance_m": "", "final_heading_error_deg": ""}]
EVENTS = [{"t_sim": "", "leg": "-1", "source": "route", "detail": "UNSET"}, {"t_sim": "17.11", "leg": "0", "source": "route", "detail": "SET"},
          {"t_sim": "17.18", "leg": "0", "source": "scenario", "detail": "Parking"}, {"t_sim": "56.75", "leg": "0", "source": "route", "detail": "ARRIVED"},
          {"t_sim": "58.35", "leg": "1", "source": "route", "detail": "SET"}, {"t_sim": "58.36", "leg": "1", "source": "route", "detail": "SET"}]


def test_plans_and_legs():
    plans = dr.plans_of(PLAN)
    assert [(k, t, len(p)) for k, t, p in plans] == [(0, 17.38, 2), (0, 30.0, 2), (1, 58.48, 2)]
    legs = dr.legs_of(LEGS, EVENTS)
    assert legs[0]["goal"] == (200.0, 26.5, 180.0) and legs[0]["t_set"] == 17.11 and legs[0]["t_arrive"] == 56.75 and legs[0]["arrived"]
    assert legs[1]["t_set"] == 58.35 and legs[1]["t_arrive"] is None and legs[1]["dist_m"] is None and not legs[1]["arrived"]
    assert dr.leg_at(legs, 10.0) is None and dr.leg_at(legs, 20.0)["k"] == 0 and dr.leg_at(legs, 60.0)["k"] == 1
    assert dr.plan_at(plans, legs[0], 20.0) == [(228.0, 26.5), (227.8, 26.5)] and dr.plan_at(plans, legs[0], 31.0)[0] == (220.0, 26.5)
    assert dr.plan_at(plans, legs[1], 58.4) is None and dr.plan_at(plans, legs[1], 60.0)[1] == (195.0, 40.0) and dr.plan_at(plans, None, 60) is None
    assert dr.span(legs) == (15.11, float("inf"))  # 마지막 구간이 도착하지 못했으면 끝을 열어 둔다 (실패 장면)
    legs[1]["t_arrive"] = 90.0
    assert dr.span(legs) == (15.11, 93.0) and dr.span([]) is None


def test_caption():
    legs = dr.legs_of(LEGS, EVENTS)
    assert dr.caption(legs, 1.0) == "출발 준비"
    assert dr.caption(legs, 20.0) == "구간 1/2: G1로 가는 중 (목표 200.0, 26.5, 180°)"
    assert dr.caption(legs, 57.0) == "구간 1/2: G1 도착 (오차 7.9 cm, +1.4°)"
    assert dr.caption(legs, 59.0) == "구간 2/2: G2로 가는 중 (목표 192.2, 45.0, 90°)"
    legs[1]["t_arrive"] = 90.0
    assert dr.caption(legs, 91.0) == "구간 2/2: G2 도착"


def test_trail():
    rows = [{"t": f"{0.05 * i:.2f}", "x": str(i), "y": "0"} for i in range(41)]  # 0..2 s 를 0.05 s 마다
    tr = dr.Trail(rows, every=0.2)
    assert tr.t[:3] == [0.0, 0.2, 0.4] and len(tr.t) == 11
    assert tr.upto(0.45) == [(0.0, 0.0), (4.0, 0.0), (8.0, 0.0)] and tr.upto(1.0, t0=0.55) == [(12.0, 0.0), (16.0, 0.0), (20.0, 0.0)]


def test_find_run(tmp_path=None):
    import tempfile

    root = tempfile.mkdtemp(prefix="drive_run_")
    for name in ("20261203_041115", "20261205_100000"):
        os.makedirs(os.path.join(root, name))
        open(os.path.join(root, name, "plan.csv"), "w").close()
    assert dr.find_run(root).endswith("20261205_100000") and dr.find_run(os.path.join(root, "20261203_041115")).endswith("041115")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
