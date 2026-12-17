# delivery_tour 의 순수 함수 (도착 오차, 순회 요약) 시험 (ROS 없음)
from autoware_isaac_interface import delivery_tour as dt


def test_err_to_wraps_heading():
    e = dt.err_to((10.03, 5.04, 179.0), {"x": 10.0, "y": 5.0, "yaw": -179.0})
    assert e == {"dist_m": 0.05, "heading_deg": -2.0}


def test_note_plan_keeps_changes_only():
    plans = []
    dt.note_plan(plans, None, 1.0)  # 계획 전·도착 뒤 (plan 없음) 는 남기지 않는다
    dt.note_plan(plans, [[1.0, 2.0], [3.0, 4.0]], 2.004)
    dt.note_plan(plans, [[1.0, 2.0], [3.0, 4.0]], 2.2)  # 같은 선은 한 번만
    dt.note_plan(plans, [[1.5, 2.0], [3.0, 4.0]], 5.0)
    assert plans == [{"t_sim": 2.0, "pts": [[1.0, 2.0], [3.0, 4.0]]}, {"t_sim": 5.0, "pts": [[1.5, 2.0], [3.0, 4.0]]}]


def test_refresh_legs_takes_new_yaw_and_detects_fallback():
    legs = [{"name": "입원실 A", "x": 1.0, "y": 2.0, "yaw": 0.0}]
    m = {"k": 0, "legs": [{"name": "입원실 A", "x": 1.0, "y": 2.0, "yaw": 134.1}]}  # goal_web 이 도착 yaw 를 들어온 방향으로 바꿈
    assert dt.refresh_legs(legs, m) == (m["legs"], False)
    g = {"k": 0, "legs": [{"name": "외래 동쪽", "x": 5.0, "y": 2.0, "yaw": 90.0}, {"name": "입원실 A", "x": 1.0, "y": 2.0, "yaw": 0.0}]}
    assert dt.refresh_legs(legs, g) == (g["legs"], True)  # 한 구간이 실패해 지점 그래프로 되돌림
    assert dt.refresh_legs(legs, None) == (legs, False)  # 임무 끝
    e = dt.err_to((1.0, 2.0, 133.0), dt.refresh_legs(legs, m)[0][0])
    assert e == {"dist_m": 0.0, "heading_deg": -1.1}  # 바뀐 yaw 로 잰다 (옛 yaw 면 133°)


def test_summarize():
    stops = [{"dest": "약국", "result": "done", "route": ["로비", "접수", "외래 동쪽", "약국"], "sim_s": 80.0, "wall_s": 120.0, "mrm": 0,
              "legs": [{"to": "접수", "dist_m": 0.04, "heading_deg": 1.2}, {"to": "외래 동쪽", "dist_m": 0.03, "heading_deg": -0.4},
                       {"to": "약국", "dist_m": 0.05, "heading_deg": 0.8}]},
             {"dest": "입원실 A", "result": "failed", "route": ["약국", "외래 동쪽"], "sim_s": 20.0, "mrm": 1,
              "legs": [{"to": "외래 동쪽", "dist_m": 0.06, "heading_deg": -2.5}]}]
    s = dt.summarize(stops)
    assert s["all_done"] is False and s["legs"] == 4 and s["mrm"] == 1 and s["sim_s"] == 100.0
    assert s["leg_dist_max_m"] == 0.06 and s["leg_heading_max_deg"] == 2.5
    assert s["rows"][0] == {"dest": "약국", "result": "done", "route": ["로비", "접수", "외래 동쪽", "약국"], "legs": 3,
                            "arrive_dist_m": 0.05, "arrive_heading_deg": 0.8, "sim_s": 80.0, "wall_s": 120.0, "mrm": 0}
    assert dt.summarize([])["all_done"] is False
