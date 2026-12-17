# 데크 바구니 (pick/basket.py) 시험: 상자 배치·칸 안 판정·꺼내기/싣기 목표·곧게 내리기·설정 칸 경로·길 위 큐브 거절·장부·상태 JSON·시나리오 키
# 실행: python3 tests/test_basket.py (pick 폴더에서)
import json
import math
import os
import sys

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import basket as bk  # noqa: E402
import franka_kin as fk  # noqa: E402

CFG_DIR = os.path.join(HERE, "..", "..", "config")
CFG = yaml.safe_load(open(os.path.join(CFG_DIR, "deliver_basket.yaml")))
B = CFG["basket"]
STOW = np.array([0.0, -1.65, 0.0, -2.75, 0.0, 0.10, 0.785])  # scene_base.ARM_STOW
CARRY = np.array(CFG["carry_q"])


def _rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def test_layout_matches_design():
    L = bk.Layout(B)
    expect = {  # 설계 (context-notes 11-09). 높이는 u4_z 뒤 +8 mm, 왼쪽 통은 U3 규칙 (1 cm 격자) 으로 y 0.30·x +0.02. 가운데·크기 [m]
        "left_floor": ((0.074, 0.300, 0.291), (0.264, 0.136, 0.006)), "left_side_lo": ((0.074, 0.236, 0.309), (0.264, 0.008, 0.030)),
        "left_side_hi": ((0.074, 0.364, 0.309), (0.264, 0.008, 0.030)), "left_end_back": ((-0.054, 0.300, 0.309), (0.008, 0.120, 0.030)),
        "left_end_front": ((0.202, 0.300, 0.309), (0.008, 0.120, 0.030)), "left_div0": ((0.074, 0.300, 0.309), (0.008, 0.120, 0.030)),
        "right_floor": ((0.060, -0.280, 0.291), (0.136, 0.136, 0.006)), "right_side_lo": ((0.060, -0.344, 0.309), (0.136, 0.008, 0.030)),
        "right_side_hi": ((0.060, -0.216, 0.309), (0.136, 0.008, 0.030)), "right_end_back": ((-0.004, -0.280, 0.309), (0.008, 0.120, 0.030)),
        "right_end_front": ((0.124, -0.280, 0.309), (0.008, 0.120, 0.030))}
    got = {bx["name"]: bx["box"] for bx in L.boxes}
    assert set(got) == set(expect), sorted(got)
    for n, (c, size) in expect.items():
        assert np.allclose(got[n][0], c, atol=1e-9) and np.allclose(2 * got[n][2], size, atol=1e-9), (n, got[n])
    assert {k: v["xy"].round(4).tolist() for k, v in L.slots.items()} == {"L1": [0.01, 0.3], "L2": [0.138, 0.3], "R": [0.06, -0.28]}
    assert math.isclose(L.wall_top, 0.324, abs_tol=1e-12) and math.isclose(L.cube_z, 0.318, abs_tol=1e-12)
    assert L.floor_top > 0.2903 + 0.002  # 바닥판 윗면이 데크 윗판 충돌체의 실제 받침면 (탐침 u4_z deck_rest) 보다 위 → 큐브가 바구니 바닥에 선다


def test_layout_inside_deck():
    L = bk.Layout(B)
    for bx in L.boxes:
        c, _, h = bx["box"]
        lo, hi = c - h, c + h
        assert lo[0] >= -0.10 - 1e-12 and hi[0] <= 0.40 + 1e-12, bx["name"]  # 데크 빈자리 B (x −0.10..0.40, |y| 0.17..0.39)
        assert min(abs(lo[1]), abs(hi[1])) >= 0.17 - 1e-12 and max(abs(lo[1]), abs(hi[1])) <= 0.39 + 1e-12, bx["name"]
        assert max(abs(lo[1]), abs(hi[1])) <= 0.3965 and max(abs(lo[0]), abs(hi[0])) <= 0.48  # 외형 (LiDAR 자기 자르기 상자) 안
        assert hi[2] < 0.396 and lo[2] >= 0.28 - 1e-12  # 벽 윗면 < LiDAR 광학 중심, 데크 위
        link0 = (np.array([0.146, -0.095]), np.array([0.372, 0.095]))  # 팔 받침 (USD)
        gap = np.maximum(np.maximum(link0[0] - hi[:2], lo[:2] - link0[1]), 0.0)
        assert np.linalg.norm(gap) >= 0.10, bx["name"]
        for s in (1, -1):  # 마스트 기둥 (−0.20, ±0.30), 반지름 0.02
            d = np.linalg.norm(np.maximum(np.maximum(lo[:2] - [-0.20, 0.30 * s], [-0.20, 0.30 * s] - hi[:2]), 0.0)) - 0.02
            assert d >= 0.10, (bx["name"], d)


def test_in_slot_cases():
    L = bk.Layout(B)
    xy, z, I = L.slots["L1"]["xy"], L.cube_z, np.eye(3)
    c = L.in_slot("L1", [*xy, z], I)
    assert c["inside"] and c["off_mm"] == 0.0 and c["tilt_deg"] == 0.0
    r = L.reach(0.0)
    assert math.isclose(r, 0.036, abs_tol=1e-12)
    assert L.in_slot("L1", [xy[0] + r, xy[1], z], I)["inside"]  # 앞벽에 붙음
    assert not L.in_slot("L1", [xy[0] + r + 0.004, xy[1], z], I)["inside"]
    assert not L.in_slot("L1", [*xy, z], _rx(math.radians(12)))["inside"]  # 기울기 10° 넘음
    assert not L.in_slot("L1", [*xy, z + 0.006], I)["inside"]  # 높이 5 mm 넘음
    y30 = L.in_slot("L1", [xy[0] + 0.02, xy[1], z], bk.rot_z(math.radians(30)))
    assert y30["inside"] and math.isclose(y30["yaw_deg"], 30.0, abs_tol=1e-6)
    assert math.isclose(L.in_slot("L1", [*xy, z], bk.rot_z(math.radians(100)))["yaw_deg"], 10.0, abs_tol=1e-6)  # 90° 주기


def test_unload_goal():
    L, g = bk.Layout(B), B["grasp"]
    p = np.array([*(L.slots["R"]["xy"] + [0.02, -0.01]), L.cube_z])
    goal = L.unload_goal("R", p, bk.rot_z(math.radians(15)), g)
    assert goal["ok"] and np.allclose(goal["tcp"][:2], p[:2]) and math.isclose(goal["psi"], math.pi / 2 + math.radians(15))
    assert math.isclose(goal["tcp"][2] - bk.TIP, L.wall_top + g["finger_clear"], abs_tol=1e-12)  # 손가락 끝 = 벽 윗면 + 5 mm
    assert math.isclose(goal["pre"][2] - goal["tcp"][2], g["up"])
    assert not L.unload_goal("R", p, bk.rot_z(math.radians(25)), g)["ok"]  # 손 yaw 편차 20° 넘음
    assert not L.unload_goal("R", p + [0.04, 0.0, 0.0], np.eye(3), g)["ok"]  # 명목에서 39 mm 넘게
    assert not L.unload_goal("R", p, _rx(math.radians(12)), g)["ok"]
    assert not L.unload_goal("R", p + [0.0, 0.0, 0.006], np.eye(3), g)["ok"]


def test_load_goal_places_cube():
    L, l = bk.Layout(B), B["load"]
    rng = np.random.default_rng(0)
    for _ in range(25):
        off = rng.uniform([-0.02, -0.02, -0.01], [0.02, 0.02, 0.025])
        R_off = bk.rot_z(rng.uniform(-0.3, 0.3)) @ _rx(rng.uniform(-0.1, 0.1))
        goals = L.load_goals("L2", off, R_off, rng.uniform(-math.pi, math.pi), l)
        assert 4 <= len(goals) <= 8 and [(abs(g["dpsi"]), g["rank"]) for g in goals] == sorted((abs(g["dpsi"]), g["rank"]) for g in goals)
        for gl in goals:
            Rt = bk.tcp_R(gl["psi"])
            c = gl["tcp"] + Rt @ off
            assert np.allclose(c[:2], L.slots["L2"]["xy"], atol=1e-12) and np.allclose(c, gl["cube"])
            assert abs(bk.cube_tilt_yaw(Rt @ R_off)[1]) < 1e-9  # 면이 벽과 나란
            low = fk.box_corners(c, Rt @ R_off, np.full(3, fk.CUBE_HALF))[:, 2].min()
            assert low >= L.floor_top + l["drop_min"] - 1e-12 and math.isclose(low - L.floor_top, gl["drop"], abs_tol=1e-12)
            if gl["rank"] == 0:  # 낮은 판: 큐브 가장 낮은 꼭짓점이 바닥 + drop_min (또는 높은 판과 같음)
                assert math.isclose(gl["drop"], l["drop_min"], abs_tol=1e-12) or gl["tcp"][2] - bk.TIP >= L.wall_top + l["finger_clear"] - 1e-12
            else:  # 높은 판: 손가락 끝이 벽 윗면 + finger_clear 위
                assert gl["tcp"][2] - bk.TIP >= L.wall_top + l["finger_clear"] - 1e-12


def test_tcp_R_matches_fk():
    P = bk.Planner(B)
    s = P.L.slots["R"]
    q = P.solve(np.array([*s["xy"], 0.45]), -1.0, P.seed("R", CARRY))
    assert q is not None
    R = fk.tcp(q)[:3, :3]
    assert np.allclose(R, bk.tcp_R(fk.closing_yaw(q)), atol=2e-3) and math.isclose(fk.closing_yaw(q), -1.0, abs_tol=1e-9)


def test_config_slots_plan_ok():
    P = bk.Planner(B)
    for slot, s in P.L.slots.items():
        assert slot in P.slot_cfg, f"{slot}: 설정에 seed·경유점이 없다 (logs/deliver/basket/choose_slots.py)"
        p = np.array([*s["xy"], P.L.cube_z])
        r = P.plan_unload(slot, p, np.eye(3), [], STOW, CARRY)
        assert r["ok"], (slot, r["why"])
        assert r["straight"]["lateral_mm"] <= 1.0 and r["straight"]["yaw_deg"] <= 0.5, r["straight"]
        r = P.plan_load(slot, np.array([0.0, 0.0, 0.01]), np.eye(3), [], CARRY, STOW, CARRY)
        assert r["ok"], (slot, r["why"])


def test_plan_rejects_cube_in_path():
    P = bk.Planner(B)
    s = P.L.slots["R"]
    p = np.array([*s["xy"], P.L.cube_z])
    block = bk.cube_box(p + np.array([0.0, 0.0, 0.07]), np.eye(3))  # 꺼낼 큐브 바로 위 (내리는 길) 에 다른 큐브
    r = P.plan_unload("R", p, np.eye(3), [block], STOW, CARRY)
    assert not r["ok"] and "cubes" in r["why"], r["why"]


def _plain(x):
    if isinstance(x, dict):
        return all(isinstance(k, str) and _plain(v) for k, v in x.items())
    if isinstance(x, list):
        return all(_plain(v) for v in x)
    return x is None or type(x) in (str, int, float, bool)


def test_ledger_and_status_json():
    led = bk.Ledger(["L1", "L2", "R"])
    led.put("L1", 0)
    led.put("R", 2)
    try:
        led.put("L1", 1)
        raise AssertionError("찬 칸에 넣음")
    except ValueError:
        pass
    assert led.slot_of(2) == "R" and led.loaded() == {"L1": 0, "R": 2}
    assert led.take("L1") == 0 and led.slots["L1"] is None
    led.lose(2)
    assert led.slots["R"] is None and led.lost == [2]
    L = bk.Layout(B)
    led.put("L2", 1)
    checks = {"L2": L.in_slot("L2", np.array([*L.slots["L2"]["xy"], L.cube_z]) + np.array([0.01, 0.0, 0.0]), np.eye(3))}
    st = bk.status(led, checks)
    assert _plain(st), st  # numpy 타입이 남으면 ArmRos.publish 가 직렬화 실패를 삼켜 상태가 끊긴다
    assert json.loads(json.dumps(st)) == st and st["in"] and st["worst_mm"] == 10.0 and st["slots"]["L2"] == 1
    led.reset()
    assert led.as_dict() == {"slots": {"L1": None, "L2": None, "R": None}, "lost": []}


def test_basket_yaml_matches_pharmacy():
    old = yaml.safe_load(open(os.path.join(CFG_DIR, "deliver_pharmacy.yaml")))
    for k, v in old.items():
        if k == "deliveries":
            assert [{kk: vv for kk, vv in d.items() if kk != "slot"} for d in CFG[k]] == v
        else:
            assert CFG[k] == v, k
    assert set(CFG) - set(old) == {"basket", "tour"}
    assert sorted(d["slot"] for d in CFG["deliveries"]) == sorted(bk.Layout(B).slots)
    assert CFG["tour"][0] == CFG["root"] == CFG["tour"][-1] and set(CFG["tour"][1:-1]) == {d["to"] for d in CFG["deliveries"]}


def test_travel_time():
    qs = [np.zeros(7), np.array([0.6, 0, 0, 0, 0, 0, 0]), np.array([0.6, 0, 0, 0, 0, 0, 1.2])]
    assert math.isclose(bk.travel_time(qs, v_max=0.6), 2.0) and math.isclose(bk.travel_time(qs, v_max=0.6, t_min=3.0), 3.0)
    assert bk.travel_time([np.zeros(7)], t_min=1.5) == 1.5


def test_held_path_tilt_check():
    P = bk.Planner(B)
    s = P.L.slots["R"]
    q_up = P.solve(np.array([*s["xy"], 0.60]), -math.pi / 2, P.seed("R", CARRY))
    assert q_up is not None
    held = (np.array([0.0, 0.0, 0.01]), np.eye(3))
    m, bad = P.margins([q_up, q_up], "R", [], held=held)
    assert m["hand_tilt_deg"] < 1.0 and "hand_tilt_deg" not in bad
    q_tilt = q_up.copy()
    q_tilt[5] += math.radians(30)  # j6 로 손을 30° 가까이 기울임
    m, bad = P.margins([q_up, q_tilt], "R", [], held=held)
    assert m["hand_tilt_deg"] > P.tilt_max and "hand_tilt_deg" in bad, (m.get("hand_tilt_deg"), bad)
    m, bad = P.margins([q_up, q_tilt], "R", [])  # 빈손이면 기울기를 보지 않는다
    assert "hand_tilt_deg" not in m


if __name__ == "__main__":
    test_layout_matches_design()
    test_layout_inside_deck()
    test_in_slot_cases()
    test_unload_goal()
    test_load_goal_places_cube()
    test_tcp_R_matches_fk()
    test_config_slots_plan_ok()
    test_plan_rejects_cube_in_path()
    test_ledger_and_status_json()
    test_basket_yaml_matches_pharmacy()
    test_travel_time()
    test_held_path_tilt_check()
    print("test_basket: 12개 통과")
