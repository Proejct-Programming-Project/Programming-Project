# Kit·GPU 없이 떨림 지표 (scripts/jitter_metrics.py) 의 그리퍼 뒤집힘·포화·저크·속도 반전 셈과 J 판정이 손계산과 같은지 보는 시험 (직접 실행)
# 실행: python3 tests/test_jitter_metrics.py (numpy 만 쓴다)
import csv
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import jitter_metrics as jm  # noqa: E402

COLS = ["env", "spawn_x", "spawn_y", "goal_x", "goal_y", "goal_z", "success", "lifted", "ended_early", "min_ee_cube_dist", "lift_t"]
T = 40


def test_gripper_toggles():
    assert jm.gripper_toggles([1, 1, -1, 1, -1, -1]) == 2  # 처음 닫은 뒤 열림·닫힘 두 번
    assert jm.gripper_toggles([1, 1, 1]) == 0  # 닫은 적 없음
    assert jm.gripper_toggles([-1] * 5) == 0
    assert jm.gripper_toggles(np.tile([-1.0, 1.0], 10)) == 19  # 매 step 뒤집힘
    assert jm.gripper_toggles([1, 0, -1, 0]) == 1  # 0 은 열림 (부호 그리퍼는 a < 0 일 때만 닫는다)


def test_gripper_hysteresis_rule():
    a = [-0.8, 0.8, -1.2, 0.5, -0.3, 1.5, -0.9, 0.9, -1.1]
    assert jm.gripper_closed(a, 1.0).tolist() == [False, False, True, True, True, False, False, False, True]
    assert jm.gripper_toggles(a, 1.0) == 2  # 처음 닫은 뒤 열림 한 번, 다시 닫힘 한 번
    assert jm.gripper_toggles(a) == 8  # 같은 행동을 부호 규칙으로 세면 매 step
    assert jm.gripper_toggles(np.tile([-0.8, 0.8], 20), 1.0) == 0  # ±0.8 흔들림은 히스테리시스에서 닫지도 않는다


def test_latch_rule():
    a = [0.5, -1.5, 5.0, -0.2, 3.0]
    assert jm.gripper_closed(a, (1.0, float("inf"))).tolist() == [False, True, True, True, True]
    assert jm.gripper_toggles(np.tile([-1.3, 1.3], 20), (1.0, float("inf"))) == 0  # 래치는 처음 닫은 뒤 안 엶
    with tempfile.TemporaryDirectory() as d:
        open(os.path.join(d, "gripper_rule.txt"), "w").write("latch 1.0\n")
        assert jm.grip_rule(d) == (1.0, float("inf"))


def test_grip_rule_file():
    with tempfile.TemporaryDirectory() as d:
        assert jm.grip_rule(d) is None
        open(os.path.join(d, "gripper_rule.txt"), "w").write("hyst 1.0\n")
        assert jm.grip_rule(d) == 1.0
        open(os.path.join(d, "gripper_rule.txt"), "w").write("sign\n")
        assert jm.grip_rule(d) is None
        open(os.path.join(d, "gripper_rule.txt"), "w").write("liftlock 1.0\n")  # v6 은 기록된 grip 으로 센다 (규칙 값은 grip 없을 때만)
        assert jm.grip_rule(d) == 1.0


def test_closed_toggles_before_lift():
    c = [False, True, False, True, True, False, True]
    assert jm.closed_toggles(c) == 4 and jm.closed_toggles(c, 4) == 2 and jm.closed_toggles(c, 1) == 0
    assert jm.closed_toggles([False] * 5) == 0 and jm.closed_toggles([False] * 5, 3) == 0


def test_saturation():
    a = np.array([[10.0, 9.99, -9.98, 0.0], [-97.0, 1.0, 2.0, 3.0]])
    assert jm.saturation_counts(a) == (3, 8)


def test_jerk_rms():
    dt, c = 0.02, 3.0
    t = np.arange(20)[:, None] * dt
    q = np.hstack([c * t**3, 2 * c * t**3, t**2])  # 3차 다항식의 3차 차분 / dt³ = 6c, 2차식은 0
    np.testing.assert_allclose(jm.jerk_rms(q, dt), [6 * c, 12 * c, 0.0], atol=1e-6)
    assert np.isnan(jm.jerk_rms(q[:3], dt)).all()


def test_reversal_counts():
    v = np.array([[0.5, 0.05], [-0.5, -0.05], [-0.4, 0.5], [0.3, -0.5], [0.0, 0.5]])
    flips, pairs = jm.reversal_counts(v)
    # 관절 0. 쌍 (0.5,−0.5) 뒤집힘, (−0.5,−0.4) 아님, (−0.4,0.3) 뒤집힘, (0.3,0.0) 느려서 빼기 → 2/3
    # 관절 1. (0.05,−0.05)·(−0.05,0.5) 느려서 빼기, (0.5,−0.5) 뒤집힘, (−0.5,0.5) 뒤집힘 → 2/2
    np.testing.assert_array_equal(flips, [2, 2])
    np.testing.assert_array_equal(pairs, [3, 2])


def test_summarize_window():
    # 포화·그리퍼는 전체, 저크·반전은 든 step 부터. 든 step 전은 큰 진동, 뒤는 고요
    q = np.zeros((T, 7))
    q[:10, 0] = np.tile([0.0, 0.1], 5)
    v = np.zeros((T, 7))
    v[:10, 0] = np.tile([1.0, -1.0], 5)
    a = np.zeros((T, 8))
    a[:, 7] = 1.0
    a[5:, 7] = -1.0
    a[:4, 0] = 10.0
    s = jm.summarize([(q, v, a, 12)], 0.02)
    assert s["episodes"] == 1 and s["lifted_episodes"] == 1
    assert s["toggles_median"] == 0 and abs(s["sat_frac"] - 4 / (T * 7)) < 1e-12
    assert s["jerk_median"][0] == 0.0 and s["reversal_pairs"][0] == 0
    s = jm.summarize([(q, v, a, 0)], 0.02)
    assert s["jerk_median"][0] > 0 and s["reversal"][0] == 1.0
    s = jm.summarize([(q, v, a, None)], 0.02)
    assert s["lifted_episodes"] == 0 and np.isnan(s["jerk_median"]).all()


def write_eval(d, cond, success, ended, lift_t, act, key_shift=0.0):
    n = len(success)
    with open(os.path.join(d, f"eval_{cond}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        for i in range(n):
            w.writerow([i, 0.1 * i + key_shift, 0.2, 0.3, 0.4, 0.9, int(success[i]), int(success[i]), int(ended[i]), 0.01, lift_t[i]])
    obs = np.zeros((n, T + 1, 34), dtype=np.float32)
    obs[:, :, 0] = np.arange(T + 1) * 0.01  # 관절 0 이 일정 속도로 움직인다 (저크 0)
    obs[:, :, 9] = 0.5
    np.savez(os.path.join(d, f"eval_{cond}_traj.npz"), obs=obs, act=act.astype(np.float32))


def make_dirs(tmp, new_rate, new_chatter, new_drop=0):
    n = 100
    base, new = os.path.join(tmp, "base"), os.path.join(tmp, "new")
    os.makedirs(base)
    os.makedirs(new)
    chatter = np.zeros((n, T, 8))
    chatter[:, :, 7] = np.tile([-1.0, 1.0], T // 2)
    chatter[:, :, 0] = np.tile([10.0, -10.0], T // 2)
    calm = np.zeros((n, T, 8))
    calm[:, 3:, 7] = -1.0
    for cond in ("GT", "Mn_hand", "Mn_hold"):
        ok = np.ones(n)
        write_eval(base, cond, ok, np.zeros(n), np.full(n, 10), chatter)
        ok = np.ones(n)
        ok[: int(round((1 - new_rate) * n))] = 0
        ended = np.zeros(n)
        ended[n - new_drop:] = 1
        write_eval(new, cond, ok, ended, np.full(n, 10), chatter if new_chatter else calm)
    return base, new


def test_lab_alignment():
    with tempfile.TemporaryDirectory() as tmp:
        base, _ = make_dirs(tmp, 1.0, False)
        eps = jm.lab_episodes(os.path.join(base, "eval_GT_traj.npz"), os.path.join(base, "eval_GT.csv"))
        q, v, a, lift, g = eps[0]
        assert len(eps) == 100 and q.shape == (T, 7) and a.shape == (T, 8) and lift == 11 and g is None  # 옛 traj 는 grip 이 없다


def test_judge():
    with tempfile.TemporaryDirectory() as tmp:
        base, new = make_dirs(tmp, 0.99, False)  # 정확히 −1.0 %p 는 통과 (경계)
        r = jm.judge(base, new, "v2")
        assert r["pass"] and r["criteria"]["J1"]["new"] == [0.0, 0.0] and r["criteria"]["J1"]["base"][0] == 39
        assert not r["criteria"]["J3"]["judged"]
        assert abs(r["criteria"]["C1/GT"]["diff"] + 0.01) < 1e-12
    with tempfile.TemporaryDirectory() as tmp:
        base, new = make_dirs(tmp, 0.98, False)  # −2 %p → C1 실패
        r = jm.judge(base, new, "v2")
        assert not r["pass"] and not r["criteria"]["C1/Mn_hand"]["pass"]
    with tempfile.TemporaryDirectory() as tmp:
        base, new = make_dirs(tmp, 1.0, True)  # 성공은 같지만 그리퍼가 그대로 떨림 → J1 실패
        r = jm.judge(base, new, "v2")
        assert not r["pass"] and not r["criteria"]["J1"]["pass"] and r["criteria"]["C1/GT"]["pass"]
    with tempfile.TemporaryDirectory() as tmp:
        base, new = make_dirs(tmp, 1.0, False, new_drop=3)  # 성공 뒤 떨어뜨림 +3 %p → C2 실패
        r = jm.judge(base, new, "v2")
        assert not r["criteria"]["C2/Mn_hold"]["pass"] and not r["pass"]
    with tempfile.TemporaryDirectory() as tmp:
        base, new = make_dirs(tmp, 1.0, False)
        r = jm.judge(base, new, "v3")  # 저크 0/0 은 nan → J3 실패로 본다 (기준 저크가 0 인 일은 실제로 없다)
        assert r["criteria"]["J3"]["judged"] and r["criteria"]["J2"]["pass"] and r["criteria"]["J4"]["pass"]


def test_label():
    with tempfile.TemporaryDirectory() as tmp:
        base, new = make_dirs(tmp, 0.99, False)
        s = jm.label(base, "base")
        assert s.startswith("base | success 100.0% | gripper flips/ep 39 | saturated 14% |")  # 관절 0 이 모든 step ±10 = 7차원 중 1 and s.isascii()
        assert "gripper flips/ep 0 | saturated 0%" in jm.label(new, "new") and "success 99.0%" in jm.label(new, "new")


def test_judge_uses_each_dir_rule():
    with tempfile.TemporaryDirectory() as tmp:
        base, new = make_dirs(tmp, 1.0, True)  # 새 판도 부호 규칙이면 매 step 뒤집힘 → J1 실패
        assert not jm.judge(base, new, "v4b")["criteria"]["J1"]["pass"]
        open(os.path.join(new, "gripper_rule.txt"), "w").write("hyst 1.0\n")  # ±1 흔들림은 히스테리시스 문턱 (1.0) 을 넘지 않는다
        r = jm.judge(base, new, "v4b")
        assert r["criteria"]["J1"]["new"] == [0.0, 0.0] and r["criteria"]["J1"]["base"][0] == 39 and r["criteria"]["J1"]["pass"]
        assert not r["criteria"]["J3"]["judged"] and jm.judge(base, new, "v4c")["criteria"]["J3"]["judged"]


def test_unpaired():
    with tempfile.TemporaryDirectory() as tmp:
        base, new = make_dirs(tmp, 1.0, False)
        c = jm.read_csv(os.path.join(new, "eval_GT.csv"))
        write_eval(new, "GT", c["success"], c["ended_early"], c["lift_t"].astype(int), np.zeros((100, T, 8)), key_shift=0.5)
        r = jm.judge(base, new, "v2")
        assert not r["criteria"]["C1/GT"]["paired"] and not r["criteria"]["C1/GT"]["pass"]


METRIC_COLS = ["grip_depth", "grip_tilt_med", "grip_tilt_max", "held_end", "held_frac", "success_t", "qd_ratio_start", "qd_ratio_max", "tcp_vmax"]


def test_report():
    nan = float("nan")
    rows = [  # success, ended, 그리고 METRIC_COLS 순서 값
        (1, 0, 0.010, 10.0, 30.0, 1, 1.0, 49, 1.0, 1.0, 2.0),
        (1, 0, 0.020, 20.0, 40.0, 0, 0.5, 99, 0.5, 1.0, 1.0),
        (1, 1, nan, nan, nan, 0, nan, 10, 0.2, 0.5, 0.5),
        (0, 0, nan, nan, nan, 0, nan, -1, 0.2, 0.3, 0.1),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        d = os.path.join(tmp, "v5")
        os.makedirs(d)
        with open(os.path.join(d, "eval_Mn_hand.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(COLS + METRIC_COLS)
            for i, (s, e, *m) in enumerate(rows):
                w.writerow([i, 0, 0, 0, 0, 0, s, s, e, 0.01, 10] + m)
        r = jm.report([d], ["Mn_hand"])[0]
        assert r["run"] == "v5" and r["n"] == 4 and r["success"] == 0.75 and abs(r["drop_after_success"] - 1 / 3) < 1e-12
        assert r["held_end"] == 0.25 and r["success_and_held"] == 0.25 and r["held_frac_median"] == 0.75
        assert np.allclose(r["depth_mm_p5_50_95"], [10.5, 15.0, 19.5]) and r["tilt_med_median"] == 15.0
        assert abs(r["tilt_max_p95"] - 39.5) < 1e-9 and abs(r["qd_start_median"] - 0.35) < 1e-9 and r["qd_max_median"] == 0.75
        assert np.allclose(r["tcp_vmax_p50_95"], [0.75, 1.85]) and abs(r["success_time_s_median"] - 1.0) < 1e-9  # (49+1)·0.02 s
        assert "held_end 25.00% success&held 25.00%" in jm.fmt_report(r)
        base, _ = make_dirs(tmp, 1.0, False)  # 지표 열이 없는 옛 eval 폴더
        old = jm.report([base], ["GT"])[0]
        assert "held_end" not in old and jm.fmt_report(old).endswith("(no grasp metric columns)")


def test_judge_v5_stages():
    with tempfile.TemporaryDirectory() as tmp:
        base, new = make_dirs(tmp, 1.0, False)
        r = jm.judge(base, new, "v5")
        assert [k for k, v in r["criteria"].items() if v["judged"]] == ["C1/GT", "C2/GT", "C1/Mn_hand", "C2/Mn_hand", "C1/Mn_hold",
                                                                         "C2/Mn_hold", "J1", "J2"]
        assert r["pass"] and not r["criteria"]["J3"]["pass"]  # J3 (저크 0/0 = nan) 은 보고만이라 통과에 안 든다
        r = jm.judge(base, new, "v5a")  # 중간 판은 보고만
        assert r["pass"] and not any(v["judged"] for v in r["criteria"].values())
        assert jm.judge(base, new, "v4d")["criteria"]["J3"]["judged"] and not jm.judge(base, new, "v4b")["criteria"]["J2"]["judged"]


def write_metric_eval(d, cond, success, ended, held_end, depth):
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, f"eval_{cond}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLS + METRIC_COLS)
        for i in range(len(success)):
            w.writerow([i, 0.1 * i, 0.2, 0.3, 0.4, 0.9, int(success[i]), int(success[i]), int(ended[i]), 0.01, 10,
                        depth[i], 5.0, 10.0, int(held_end[i]), 1.0, 50, 0.5, 0.8, 1.0])


def test_judge_latch():
    n, nan = 100, float("nan")
    with tempfile.TemporaryDirectory() as tmp:
        v5, v5l = os.path.join(tmp, "v5"), os.path.join(tmp, "v5L")
        ok, held = np.ones(n), np.ones(n)
        held[:2] = 0  # v5 (히스테리시스): 성공 100, 끝까지 쥠 98
        ok2, held2, depth2 = np.ones(n), np.ones(n), np.full(n, 0.005)
        ok2[:1], held2[:3], depth2[:1] = 0, 0, nan  # 래치: 성공 99, 끝까지 쥠 97 (둘 다 −1 %p 경계), env 0 은 한 번도 안 들림
        for cond in ("GT", "Mn_hand", "Mn_hold"):
            write_metric_eval(v5, cond, ok, np.zeros(n), held, np.full(n, 0.005))
            write_metric_eval(v5l, cond, ok2, np.zeros(n), held2, depth2)
        r = jm.judge(v5, v5l, "v5L")
        assert r["pass"] and r["stage"] == "v5L" and all(v["judged"] for v in r["criteria"].values())
        h = r["criteria"]["H/Mn_hand"]
        assert abs(h["diff"] + 0.01) < 1e-12 and abs(h["fail_before_lift"] - 0.01) < 1e-12 and abs(h["fail_after_lift"] - 0.02) < 1e-12
        held3 = np.ones(n)
        held3[:4] = 0  # 끝까지 쥠 96 (−2 %p) → H 실패
        write_metric_eval(v5l, "Mn_hold", ok2, np.zeros(n), held3, depth2)
        r = jm.judge(v5, v5l, "v5L")
        assert not r["pass"] and not r["criteria"]["H/Mn_hold"]["pass"] and r["criteria"]["H/GT"]["pass"]
        assert r["criteria"]["C1/Mn_hold"]["pass"]


def write_traj(d, cond, n, jump, act=None, grip=None):
    """관절 0 속도가 첫 행동 뒤 jump·dt 로 뛰고 그 뒤 일정하다 (출발 가속도 최대 = jump rad/s²). grip 은 기록된 그리퍼 명령."""
    os.makedirs(d, exist_ok=True)
    obs = np.zeros((n, T + 1, 34), dtype=np.float32)
    obs[:, 1:, 9] = jump * jm.LAB_DT
    act = np.zeros((n, T, 8)) if act is None else act
    np.savez(os.path.join(d, f"eval_{cond}_traj.npz"), obs=obs, act=act.astype(np.float32), **({} if grip is None else {"grip": grip}))


def test_recorded_grip_overrides_rule():
    n = 10
    chatter = np.zeros((n, T, 8))
    chatter[:, :, 7] = np.tile([-1.5, 1.5], T // 2)  # 규칙으로 세면 히스테리시스도 매 step 뒤집힘
    grip = np.zeros((n, T), dtype=bool)
    grip[:, 3:] = True  # 실제로 보낸 명령은 3 step 부터 닫힘 (잠금)
    with tempfile.TemporaryDirectory() as d:
        write_metric_eval(d, "Mn_hand", np.ones(n), np.zeros(n), np.ones(n), np.full(n, 0.005))
        write_traj(d, "Mn_hand", n, 0.0, chatter)
        eps = jm.lab_episodes(os.path.join(d, "eval_Mn_hand_traj.npz"), os.path.join(d, "eval_Mn_hand.csv"))
        assert jm.summarize(eps, jm.LAB_DT, 1.0)["toggles_median"] == T - 1 and not jm.has_recorded_grip(d)
        write_traj(d, "Mn_hand", n, 0.0, chatter, grip)
        eps = jm.lab_episodes(os.path.join(d, "eval_Mn_hand_traj.npz"), os.path.join(d, "eval_Mn_hand.csv"))
        s = jm.summarize(eps, jm.LAB_DT, 1.0)
        assert jm.has_recorded_grip(d) and s["toggles_median"] == 0 and s["toggles_p95"] == 0


def test_start_acc_peak():
    with tempfile.TemporaryDirectory() as d:
        write_traj(d, "Mn_hand", 3, 100.0)
        p = os.path.join(d, "eval_Mn_hand_traj.npz")
        z = dict(np.load(p))
        z["obs"][1, 10:, 12] = 5.0  # 출발 구간 (0.1 s) 밖의 큰 가속은 S1 에 안 든다
        np.savez(p, **z)
        np.testing.assert_allclose(jm.start_acc_peak(p), [100.0, 100.0, 100.0], rtol=1e-6)


def test_acc_report():
    n = 4
    with tempfile.TemporaryDirectory() as d:
        write_metric_eval(d, "Mn_hand", np.ones(n), np.zeros(n), np.ones(n), np.full(n, 0.005))  # lift_t 10 → 든 첫 관측 11
        obs = np.zeros((n, T + 1, 34), dtype=np.float32)
        obs[:, 1:, 9] = 2.0  # 관절 0: 첫 행동에 100 rad/s²
        obs[:, 10:, 10] = np.tile([0.0, 0.2], (T + 1 - 10 + 1) // 2)[: T + 1 - 10]  # 관절 1: step 10 부터 ±10 rad/s² 로 떤다
        np.savez(os.path.join(d, "eval_Mn_hand_traj.npz"), obs=obs, act=np.zeros((n, T, 8), dtype=np.float32))
        r = jm.report([d], ["Mn_hand"])[0]
        assert np.isclose(r["acc_start_peak_median"], 100.0, rtol=1e-5)
        assert np.isclose(r["acc_sq_start_integral_median"], (100.0**2 + 10 * 100.0) * jm.LAB_DT, rtol=1e-5)  # step 0 + step 10–19
        assert np.isclose(r["acc_sq_after_lift_median"], 100.0, rtol=1e-5)
        assert "arm acc start peak 100.0 rad/s2" in jm.fmt_report(r)


def make_v6_dirs(tmp, new_jump, new_grip=True, held_new=None):
    n = 100
    base, ref, new = (os.path.join(tmp, x) for x in ("base", "ref", "new"))
    chatter = np.zeros((n, T, 8))
    chatter[:, :, 7] = np.tile([-1.5, 1.5], T // 2)
    grip = np.zeros((n, T), dtype=bool)
    grip[:, 3:] = True
    for cond in ("GT", "Mn_hand", "Mn_hold"):
        write_metric_eval(base, cond, np.ones(n), np.zeros(n), np.ones(n), np.full(n, 0.005))
        write_traj(base, cond, n, 100.0)
        write_metric_eval(new, cond, np.ones(n), np.zeros(n), np.ones(n) if held_new is None else held_new, np.full(n, 0.005))
        write_traj(new, cond, n, new_jump, chatter, grip if new_grip else None)
    write_traj(ref, "Mn_hand", n, 100.0)
    return base, ref, new


def test_judge_v6():
    with tempfile.TemporaryDirectory() as tmp:
        base, ref, new = make_v6_dirs(tmp, 40.0)
        r = jm.judge(base, new, "v6", ref_dir=ref)
        judged = [k for k, v in r["criteria"].items() if v["judged"]]
        assert judged == [f"{c}/{cond}" for cond in ("GT", "Mn_hand", "Mn_hold") for c in ("C1", "C2", "H")] + ["J1", "J2", "S1"]
        assert r["pass"] and r["ref"] == ref and r["criteria"]["J1"]["new"] == [0.0, 0.0]  # 그리퍼 행동은 떨어도 보낸 명령은 잠김
        s1 = r["criteria"]["S1"]
        assert abs(s1["ref"] - 100.0) < 1e-3 and abs(s1["new"] - 40.0) < 1e-3 and abs(s1["limit"] - 50.0) < 1e-3
        assert jm.judge(base, new, "v6r", ref_dir=ref)["pass"]
        r7 = jm.judge(base, new, "v7", ref_dir=ref)  # v7 은 v6 과 같은 기준·숫자
        assert r7["pass"] and [k for k, v in r7["criteria"].items() if v["judged"]] == judged
        try:
            jm.judge(base, new, "v6")
            raise AssertionError("S1 기준 폴더 없이는 멈춰야 한다")
        except ValueError:
            pass
    with tempfile.TemporaryDirectory() as tmp:
        base, ref, new = make_v6_dirs(tmp, 60.0)  # 출발 가속이 기준의 60% → S1 만 실패
        r = jm.judge(base, new, "v6", ref_dir=ref)
        assert not r["pass"] and not r["criteria"]["S1"]["pass"] and all(v["pass"] for k, v in r["criteria"].items() if k != "S1" and v["judged"])
    with tempfile.TemporaryDirectory() as tmp:
        held = np.ones(100)
        held[:2] = 0  # 끝까지 쥠 −2 %p → H 실패
        base, ref, new = make_v6_dirs(tmp, 40.0, held_new=held)
        r = jm.judge(base, new, "v6", ref_dir=ref)
        assert not r["pass"] and not r["criteria"]["H/GT"]["pass"] and abs(r["criteria"]["H/GT"]["fail_after_lift"] - 0.02) < 1e-12
    with tempfile.TemporaryDirectory() as tmp:
        base, ref, new = make_v6_dirs(tmp, 40.0, new_grip=False)  # 잠금 그리퍼를 규칙으로 다시 세지 않는다
        for stage in ("v6", "v7"):
            try:
                jm.judge(base, new, stage, ref_dir=ref)
                raise AssertionError("기록된 grip 없이는 멈춰야 한다")
            except ValueError:
                pass


def add_handoff(d, cond, raw, phase):
    """eval traj npz 에 넘겨받기 정책 출력·단계를 더한다 (v8 eval_rb 형식, 정책 단계 = APPROACH·POLICY_CARRY·FALLBACK)."""
    p = os.path.join(d, f"eval_{cond}_traj.npz")
    with np.load(p) as z:
        arrays = {k: z[k] for k in z.files}
    arrays.update(raw=raw.astype(np.float32), phase=phase.astype(np.int8), policy_phases=np.array([0, 7, 9], dtype=np.int8))
    np.savez(p, **arrays)


def test_judge_v8_counts_saturation_on_policy_steps():
    # v8 J2 (12-09 사용자 결정) 는 정책 출력이 팔에 간 step 의 정책 출력만 센다. 정해진 동작 중 포화는 보고만 (new_all_steps)
    n = 100
    with tempfile.TemporaryDirectory() as tmp:
        base, ref, new = make_v6_dirs(tmp, 40.0)
        try:
            jm.judge(base, new, "v8", ref_dir=ref)
            raise AssertionError("v8 은 traj 에 raw·phase 가 없으면 멈춰야 한다")
        except ValueError:
            pass
        phase = np.full((n, T), 2)
        phase[:, :10] = 0  # 처음 10 step 은 APPROACH (정책), 나머지는 정해진 동작 (DESCEND)
        raw = np.zeros((n, T, 8))
        raw[:, 10:, :7] = 12.0  # 정해진 동작 중 정책 출력은 포화돼도 팔에 안 간다
        for cond in ("GT", "Mn_hand", "Mn_hold"):
            add_handoff(new, cond, raw, phase)
        r = jm.judge(base, new, "v8", ref_dir=ref)
        j2 = r["criteria"]["J2"]
        assert r["pass"] and j2["new"] == 0.0 and abs(j2["new_all_steps"] - 30 / T) < 1e-12 and abs(j2["new_policy_step_frac"] - 10 / T) < 1e-12
        assert [k for k, v in r["criteria"].items() if v["judged"]] == [f"{c}/{cond}" for cond in ("GT", "Mn_hand", "Mn_hold")
                                                                       for c in ("C1", "C2", "H")] + ["J1", "J2", "S1"]
        raw[:, 0, :7] = 12.0  # 정책 step 10 개 중 1 개 포화 → 10% > 2%
        for cond in ("GT", "Mn_hand", "Mn_hold"):
            add_handoff(new, cond, raw, phase)
        r = jm.judge(base, new, "v8", ref_dir=ref)
        assert not r["pass"] and not r["criteria"]["J2"]["pass"] and abs(r["criteria"]["J2"]["new"] - 0.1) < 1e-12


def test_handoff_report():
    # 넘겨받기 진단 보고 (판정에 안 씀). 팔이 멈춰 있으면 넘겨받은 뒤 손끝 가속은 0
    nan = float("nan")
    c = {"handoff_t": np.array([0.10, -1.0, 0.0, 0.5]), "handoff_d": np.array([0.15, nan, 0.30, 0.10]),
         "handoff_v": np.array([2.0, nan, 0.0, 1.0]), "close_t": np.array([0.9, -1.0, 1.2, -1.0]), "attempts": np.array([1, 0, 2, 3]),
         "blocked_n": np.array([0, 0, 1, 2]), "ik_fail": np.array([0, 0, 0, 0]), "failed": np.array([0, 0, 0, 1])}
    with tempfile.TemporaryDirectory() as d:
        tp = os.path.join(d, "eval_Mn_hand_traj.npz")
        np.savez(tp, obs=np.zeros((4, T + 1, 34), dtype=np.float32))
        r = jm.handoff_report(c, tp)
    assert abs(r["handoff_frac"] - 0.75) < 1e-12 and r["attempts_frac"] == [1 / 3, 1 / 3, 1 / 3]
    assert abs(r["blocked_frac"] - 0.5) < 1e-12 and r["exhausted_frac"] == 0.25 and r["ik_fail_frac"] == 0.0
    assert abs(r["handoff_d_p50_95"][0] - 0.15) < 1e-12 and abs(r["close_t_median"] - 1.05) < 1e-12
    assert r["handoff_decel_p50_95"] == [0.0, 0.0]


def test_scene_applied():
    rows = []
    for t in range(12):
        r = np.zeros(31)
        r[0], r[1] = t, 4  # POLICY
        r[4] = 0.80 if t >= 6 else 0.744  # 큐브 z, 6 step 부터 들림
        r[5:12] = 0.01 * t
        r[jm.SCENE_FINGER_COL] = 0.0 if t >= 2 else 0.04  # 보낸 손가락 목표: 2 step 부터 닫힘
        r[30] = -1.0 if t % 2 else 1.0  # 정책 그리퍼 행동은 매 step 뒤집힘
        rows.append(r)
    with tempfile.TemporaryDirectory() as d:
        np.save(os.path.join(d, "trace_000.npy"), np.array(rows))
        raw = jm.summarize(jm.scene_episodes(d), jm.SCENE_DT)
        app = jm.summarize(jm.scene_episodes(d, applied=True), jm.SCENE_DT)
    assert raw["toggles_median"] == 10 and raw["toggles_pre_median"] == 5
    assert app["toggles_median"] == 0 and app["toggles_pre_median"] == 0


def test_scene_v8_counts_saturation_on_policy_phases():
    """v8 장면 trace (40 열). 포화는 정책 출력이 팔에 간 단계 (APPROACH 등) 의 정책 출력으로만 세고, 정해진 단계의 포화는 빼고 보고만 한다."""
    rows = []
    for t in range(12):
        r = np.zeros(40)
        r[0], r[1] = t, 4  # POLICY
        r[4] = 0.744
        r[5:12] = 0.01 * t
        r[jm.SCENE_FINGER_COL] = 0.04
        r[jm.SCENE_PHASE_COL] = jm.ho.APPROACH if t < 4 else jm.ho.DESCEND  # 4 step 부터 정해진 동작
        r[31] = 10.0 if t in (2, 8, 9, 10) else 0.5  # 정책 출력 팔 0번 포화: 정책 단계 1번 (t 2), 정해진 단계 3번
        rows.append(r)
    with tempfile.TemporaryDirectory() as d:
        np.save(os.path.join(d, "trace_000.npy"), np.array(rows))
        eps = jm.scene_episodes(d, applied=True)
        s = jm.summarize(eps, jm.SCENE_DT)
    assert len(eps[0]) == 7 and eps[0][6].sum() == 3  # 한 step 당긴 뒤 정책 단계 = t 1–3
    assert abs(s["sat_frac"] - 1 / (3 * 7)) < 1e-12, s["sat_frac"]  # t 2 의 팔 0번만 (정책 step 3 × 7 관절)
    assert abs(s["sat_frac_all"] - 4 / (11 * 7)) < 1e-12, s["sat_frac_all"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
