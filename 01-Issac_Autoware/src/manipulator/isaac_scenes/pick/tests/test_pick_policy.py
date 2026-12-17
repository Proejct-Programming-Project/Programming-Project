# Kit 없이 pick_policy 의 관측·행동·MLP 가 Isaac Lab 기록 (franka_mm_lab export_golden.py) 과 같은지 보는 K0 시험 (직접 실행)
# 실행: python3 tests/test_pick_policy.py [golden.npz] [policy.npz]  (기본은 ~/Jazzy/Isaac/logs/pick 아래)
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import pick_policy as pp  # noqa: E402

LOGS = os.path.expanduser("~/Jazzy/Isaac/logs/pick")
GOLDEN = sys.argv[1] if len(sys.argv) > 1 else os.path.join(LOGS, "k0/golden_cpu_s7.npz")
POLICY = sys.argv[2] if len(sys.argv) > 2 else os.path.join(LOGS, "policy/marker3_s1_model5997.npz")
G = np.load(GOLDEN)
ARM_HAND = slice(3, 12)  # 가상 base 관절 3개 다음 팔 7 + 손가락 2


def test_joint_order_obs_layout_and_defaults():
    names = list(G["joint_names"])
    assert names[ARM_HAND] == list(pp.ARM_JOINTS + pp.FINGER_JOINTS), names
    assert list(G["obs_terms"]) == ["joint_pos", "joint_vel", "object", "target", "actions"]
    assert list(G["obs_dims"]) == [9, 9, 5, 3, 8] and sum(G["obs_dims"]) == pp.OBS_DIM
    assert np.abs(G["state_default_joint_pos"][0][ARM_HAND] - pp.DEFAULT_POS).max() < 1e-6
    assert float(G["clip_actions"]) == pp.CLIP_ACTIONS


def rebuild(t):
    obj = pp.object_obs(G["state_link0_pos"][t], G["state_link0_quat_xyzw"][t], G["state_obj_pos"][t], G["state_obj_quat_xyzw"][t])
    goal = pp.to_frame(G["state_link0_pos"][t], G["state_link0_quat_xyzw"][t], G["state_goal_w"][t])
    return pp.build_obs(G["state_joint_pos"][t][ARM_HAND], G["state_joint_vel"][t][ARM_HAND], obj, goal, G["state_last_action"][t])


def test_obs_rebuilt_from_raw_state_matches():
    # 매 step 원래 상태 (관절, link0·큐브 자세, 목표, 직전 행동) 로 다시 만든 관측이 Isaac Lab 관측과 1e-5 안
    diff = np.stack([np.abs(rebuild(t) - G["obs"][t]) for t in range(len(G["obs"]))])
    print(f"  obs 최대 차 {diff.max():.2e} (항별 {[f'{d.max():.1e}' for d in np.split(diff.max(0), np.cumsum(G['obs_dims'])[:-1])]})")
    assert diff.max() <= 1e-5


def test_mlp_matches_rsl_rl():
    # 구현 동일성은 같은 가중치의 float64 추론과 비교한다 (≤ 1e-9). rsl_rl float32 기준값과는 반올림 한계 안이어야 한다.
    # K0 원래 기준 (float32 기준값 대비 1e-5·1e-6) 은 원시 행동이 ±119 까지 커져 float32 반올림 (eps·|a| ≈ 1.4e-5) 만으로 넘는다 (context-notes K0)
    pol = pp.MLPPolicy(POLICY)
    for name, O, A32, A64 in (("rollout", G["obs"], G["action_raw"], G["action_raw_f64"]),
                              ("random", G["random_obs"], G["random_action"], G["random_action_f64"])):
        n = np.stack([pol(o) for o in O])
        d64, d32 = np.abs(n - A64).max(), np.abs(n - A32).max()
        bound = 4 * np.finfo(np.float32).eps * np.abs(A64).max()  # 은닉층 누적 크기는 출력 최대값 규모다
        print(f"  {name}: float64 기준 차 {d64:.1e}, float32 기준 차 {d32:.1e} (반올림 한계 {bound:.1e}), "
              f"자른 행동 차 {np.abs(np.clip(n, -10, 10) - np.clip(A32, -10, 10)).max():.1e}")
        assert d64 <= 1e-9
        assert np.all(np.abs(n - A32) <= bound)
        assert np.array_equal(n[:, 7] < 0, A32[:, 7] < 0)  # 그리퍼 열고 닫기는 같다


def golden_threshold():
    """golden 의 그리퍼 문턱 (v4b 이후 export 가 적음, NaN·없음은 부호 규칙)."""
    if "gripper_hysteresis" not in G.files:
        return None
    v = float(G["gripper_hysteresis"])
    return None if np.isnan(v) else v


def golden_lift_lock():
    """golden 의 들린 뒤 잠금 여유 [m] (v6 이후 export 가 적음, NaN·없음은 잠금 없음)."""
    if "gripper_lift_lock" not in G.files:
        return None
    v = float(G["gripper_lift_lock"])
    return None if np.isnan(v) else v


def golden_float(key):
    """golden 스칼라 (없거나 NaN 이면 None)."""
    if key not in G.files:
        return None
    v = float(G[key])
    return None if np.isnan(v) else v


def golden_grasp(t):
    """golden 상태 t (행동 t 를 처리할 때) 의 쥐기 깊이·곧음 cos (손·큐브 정답 자세, 장면 앱 policy_step 과 같은 셈)."""
    return pp.grasp_depth_cos(G["state_hand_pos"][t], pp.quat_matrix(G["state_hand_quat_xyzw"][t]), G["state_obj_pos"][t],
                              pp.quat_matrix(G["state_obj_quat_xyzw"][t]), golden_float("tcp_offset") or pp.TCP_OFFSET)


def near_lock_threshold(t, tol=1e-5):
    """깊이·곧음이 잠금 문턱 ±tol 안이면 float32 (Isaac Lab) 와 float64 (여기) 가 다르게 판단할 수 있어 K0 (d) 에서 뺀다."""
    d, c = golden_grasp(t)
    dmin, tilt = golden_float("gripper_lock_depth"), golden_float("gripper_lock_tilt")
    return ((dmin is not None and abs(d - dmin) < tol) or (tilt is not None and abs(c - np.cos(np.radians(tilt))) < tol))


def test_action_processing_matches():
    lock = golden_lift_lock()
    grip = pp.Gripper(golden_threshold(), lock, golden_float("gripper_lock_depth"), golden_float("gripper_lock_tilt"))  # 시작 = 열림
    limited = "arm_target" in G.files and golden_float("arm_acc_limit") is not None
    if limited:  # K0 (c) 열린 고리 재현. 학습 리셋처럼 첫 관절 위치·속도 0 에서 golden 주기로 (float32 누적 허용 1e-4)
        lim = pp.ArmAccelLimiter(float(G["arm_acc_limit"]), G["arm_vel_limit"], G["arm_pos_limits"], float(G["step_dt"]))
        lim.reset(G["state_joint_pos"][0][ARM_HAND][:7])
    skipped = 0
    sent = G["handoff_act"] if "handoff_act" in G.files else G["action_raw"]  # v8 은 정책 출력을 넘겨받기 core 에 거친 행동을 보낸다
    for t, (raw, clipped) in enumerate(zip(sent, G["action_clipped"])):
        # 잠금 그리퍼는 행동 t 를 처리할 때의 큐브 높이 (golden 상태 t, env 원점 = 월드) 로 들림을 정한다 (장면 앱 policy_step 과 같은 문턱)
        lifted = lock is not None and bool(G["state_obj_pos"][t][2] > pp.TABLE_TOP + pp.CUBE_HALF + lock)
        depth, cos = golden_grasp(t) if grip.needs_grasp else (None, None)
        if grip.needs_grasp and near_lock_threshold(t):
            skipped += 1
        a, arm, finger = pp.process_action(raw, grip, lifted, depth, cos)
        assert np.abs(a - clipped).max() < 1e-6
        assert np.allclose(arm, np.asarray(pp.READY_ARM) + 0.5 * clipped[:7])
        if limited:
            assert np.abs(lim(arm) - G["arm_target"][t]).max() < 1e-4, (t, np.abs(lim.p - G["arm_target"][t]).max())
        elif "arm_target" in G.files:  # 가속 한계 없는 판은 보낸 목표 = 준비 자세 + 0.5·자른 행동
            assert np.abs(arm - G["arm_target"][t]).max() < 1e-5
        if "finger_target" in G.files:  # Isaac Lab 그리퍼 항이 실제로 낸 손가락 목표 (상태가 있는 규칙도 맞춰 봄)
            assert np.allclose(finger, G["finger_target"][t], atol=1e-6), (t, finger, G["finger_target"][t])
        elif golden_threshold() is None:
            assert finger[0] == (0.0 if clipped[7] < 0 else 0.04)
    # 다음 step 관측의 직전 행동이 자른 행동이다
    assert np.abs(G["state_last_action"][1:] - G["action_clipped"][:-1]).max() < 1e-6
    assert skipped == 0, f"잠금 문턱 ±1e-5 안의 step {skipped} 개 (이 golden 으로는 잠금 판단을 비교할 수 없다)"


def test_gripper_rules():
    sign = pp.Gripper()
    assert [sign(a) for a in (0.5, -0.5, -1.5, 0.0, 2.0)] == [0.04, 0.0, 0.0, 0.04, 0.04]
    hyst = pp.Gripper(1.0)
    seq = [0.5, -0.5, -1.5, -0.5, 0.5, 1.5, 0.9, -1.01]
    assert [hyst(a) for a in seq] == [0.04, 0.04, 0.0, 0.0, 0.0, 0.04, 0.04, 0.0]
    hyst.reset()
    assert not hyst.closed and hyst(-0.9) == 0.04  # 리셋 = 열림, 문턱 안은 그대로
    # process_action 에 같은 규칙: 자른 행동에 써도 (문턱 1 < 10) 같다
    g = pp.Gripper(1.0)
    assert pp.process_action(np.r_[np.zeros(7), -50.0], g)[2][0] == 0.0 and pp.process_action(np.r_[np.zeros(7), 0.5], g)[2][0] == 0.0
    assert pp.process_action(np.r_[np.zeros(7), 0.5])[2][0] == 0.04  # grip 없으면 부호 규칙


def test_lift_lock_rule():
    # v6 들린 뒤 잠금. 행동을 처리하기 전에 직전 명령이 닫힘이고 큐브가 들렸으면 잠그고, reset 까지 닫힘
    g = pp.Gripper(1.0, 0.02)
    seq = [(-1.5, False), (1.5, False), (-1.5, False), (-0.5, True), (1.5, True), (5.0, False), (-5.0, False)]
    assert [g(a, up) for a, up in seq] == [0.0, 0.04, 0.0, 0.0, 0.0, 0.0, 0.0]  # 들기 전 다시 쥐기는 되고, 든 뒤에는 안 연다
    assert g.locked
    g.reset()
    assert not g.closed and not g.locked and g(1.5, True) == 0.04  # 리셋 = 풀림, 열린 채 들림은 안 잠근다
    g.reset()
    assert [g(a, up) for a, up in ((-1.5, True), (1.5, True))] == [0.0, 0.0]  # 들린 채 닫으면 다음 step 부터 잠김 (직전 명령으로 봄)
    g.reset()
    assert [g(a, up) for a, up in ((1.5, True), (-1.5, False), (1.5, False))] == [0.04, 0.0, 0.04]  # 안 들렸으면 잠그지 않는다
    nolock = pp.Gripper(1.0)  # 잠금 없는 정책은 들림을 무시한다 (v4b–v5)
    assert [nolock(a, True) for a in (-1.5, 1.5)] == [0.0, 0.04] and not nolock.locked
    g = pp.Gripper(1.0, 0.02)
    assert pp.process_action(np.r_[np.zeros(7), -5.0], g, True)[2][0] == 0.0 and pp.process_action(np.r_[np.zeros(7), 5.0], g, True)[2][0] == 0.0


def test_policy_lift_lock():
    # 정책 npz 의 잠금 여유는 golden (같은 export) 과 같다. 없으면 잠그지 않는다 (옛 npz)
    pol = pp.MLPPolicy(POLICY)
    assert pol.gripper_lift_lock == golden_lift_lock() and pol.new_gripper().lift_lock == pol.gripper_lift_lock
    w = dict(np.load(POLICY))
    w.pop("gripper_lift_lock", None)
    with tempfile.TemporaryDirectory() as d:
        old, new = os.path.join(d, "old.npz"), os.path.join(d, "new.npz")
        np.savez(old, **w)
        np.savez(new, **w, gripper_lift_lock=np.array(0.02))
        assert pp.MLPPolicy(old).gripper_lift_lock is None and pp.MLPPolicy(old).new_gripper().lift_lock is None
        assert pp.MLPPolicy(new).gripper_lift_lock == 0.02 and pp.MLPPolicy(new).new_gripper().lift_lock == 0.02


def test_policy_threshold_from_npz_and_config():
    w = dict(np.load(POLICY))
    assert pp.MLPPolicy(POLICY).gripper_hysteresis == (float(w["gripper_hysteresis"]) if "gripper_hysteresis" in w else None)
    w.pop("gripper_hysteresis", None)
    with tempfile.TemporaryDirectory() as d:
        old, new = os.path.join(d, "old.npz"), os.path.join(d, "new.npz")
        np.savez(old, **w)
        np.savez(new, **w, gripper_hysteresis=np.array(1.0))
        assert pp.MLPPolicy(old).gripper_hysteresis is None and pp.MLPPolicy(old, 1.0).gripper_hysteresis == 1.0
        assert pp.MLPPolicy(new).gripper_hysteresis == 1.0 and pp.MLPPolicy(new, 1.0).gripper_hysteresis == 1.0
        assert pp.MLPPolicy(new).new_gripper().threshold == 1.0 and pp.MLPPolicy(old).new_gripper().threshold is None
        try:
            pp.MLPPolicy(new, 2.0)
            raise AssertionError("설정과 가중치의 문턱이 다르면 멈춰야 한다")
        except ValueError:
            pass


def test_policy_finger_gains():
    # 정책 npz 의 손가락 게인 (강성, 감쇠, effort) 은 그 정책을 기록한 Isaac Lab 의 실제 값 (golden sim_gains, 12-08 이후 export) 과
    # 같아야 한다 (v5 는 70 N). 옛 golden·npz 에는 없고, 그때 학습 값은 LEGACY_FINGER_GAINS (1e5, 1e3, 200 N) 다
    pol = pp.MLPPolicy(POLICY)
    if "sim_gains" in G.files:
        sim = G["sim_gains"]  # [3, 9] 강성·감쇠·effort × 팔 7 + 손가락 2
        print(f"  정책 손가락 게인 {pol.finger_gains}, golden 실제 값 {sim[:, 7].tolist()}")
        assert np.allclose(pol.finger_gains, sim[:, 7]) and np.allclose(sim[:, 7], sim[:, 8]), (pol.finger_gains, sim)
    else:
        assert pol.finger_gains == pp.LEGACY_FINGER_GAINS, pol.finger_gains
    w = dict(np.load(POLICY))
    w.pop("finger_gains", None)
    with tempfile.TemporaryDirectory() as d:
        old, new = os.path.join(d, "old.npz"), os.path.join(d, "new.npz")
        np.savez(old, **w)
        np.savez(new, **w, finger_gains=np.array([1.0e5, 1.0e3, 70.0]))
        assert pp.MLPPolicy(old).finger_gains == pp.LEGACY_FINGER_GAINS == (1.0e5, 1.0e3, 200.0)
        assert pp.MLPPolicy(new).finger_gains == (1.0e5, 1.0e3, 70.0)


def test_v7_golden_limiter_one_step_and_constants():
    # K0 (a)·(b). v7 golden 이면 정책 npz 와 golden 의 규칙 상수가 같고, 기록된 (보낸 목표 t−1, 속도 t−1, 자른 행동 t) 로
    # 한 step 을 재현하면 보낸 목표 t 와 1e-6 안이다 (규칙 동일성, 누적 없음). 옛 golden 은 건너뛴다
    if golden_float("arm_acc_limit") is None:
        print("  (가속 한계 없는 golden, 건너뜀)")
        return
    pol = pp.MLPPolicy(POLICY)
    assert pol.arm_acc_limit == float(G["arm_acc_limit"]) and np.array_equal(pol.arm_vel_limit, G["arm_vel_limit"])
    assert np.array_equal(pol.arm_pos_limits, G["arm_pos_limits"]) and G["arm_pos_limits"].shape == (7, 2)
    assert pol.gripper_lock_depth == golden_float("gripper_lock_depth") and pol.gripper_lock_tilt == golden_float("gripper_lock_tilt")
    assert abs(float(G["tcp_offset"]) - pp.TCP_OFFSET) < 1e-9
    dt = float(G["step_dt"])
    lim = pol.new_arm_limiter(dt)
    worst = 0.0
    for t in range(1, len(G["arm_target"])):
        lim.p, lim.v = G["arm_target"][t - 1].astype(np.float64), G["limiter_v"][t - 1].astype(np.float64)
        q_cmd = np.asarray(pp.READY_ARM) + 0.5 * G["action_clipped"][t][:7]
        worst = max(worst, float(np.abs(lim(q_cmd) - G["arm_target"][t]).max()))
    print(f"  한 step 재현 최대 차 {worst:.1e}")
    assert worst < 1e-6


def test_v7_golden_lock_matches():
    # K0 (d). golden 손·큐브 자세로 잰 깊이·곧음 → 잠금 → 손가락 목표가 Isaac Lab 그리퍼 항과 같다 (test_action_processing_matches 가 셈).
    # 여기서는 잠금이 실제로 일어났는지 (또는 들렸지만 아직 안 잠긴 step 이 있는지) 를 보고하고, 잠긴 step 이 golden 기록과 같은지 본다
    if golden_float("gripper_lock_depth") is None or "grip_lock_t" not in G.files:
        print("  (깊이 조건 잠금 없는 golden, 건너뜀)")
        return
    grip = pp.MLPPolicy(POLICY).new_gripper()
    lock = golden_lift_lock()
    first_lock, lifted_unlocked = None, 0
    for t, raw in enumerate(G["action_raw"]):
        lifted = bool(G["state_obj_pos"][t][2] > pp.TABLE_TOP + pp.CUBE_HALF + lock)
        was = grip.locked
        pp.process_action(raw, grip, lifted, *golden_grasp(t))
        if grip.locked and not was:
            first_lock = t
        lifted_unlocked += int(lifted and grip.closed and not grip.locked)
    rec = [int(x) for x in G["grip_lock_t"] if x >= 0]
    print(f"  잠근 step {first_lock} (golden {rec[0] if rec else None}), 들렸고 닫혔지만 안 잠긴 step {lifted_unlocked}")
    assert (first_lock is None and not rec) or first_lock == rec[0]


def test_v7_rules_synthetic():
    # K0 (e). 합성 시험. 가속 한계는 dt 0.02 (학습)·1/60 (장면 앱) 에서 멈춘 채 출발하면 지나치지 않고 |Δv| ≤ a, |v| ≤ v_lim, 고정점,
    # 방향 반전, 관절 한계 windup, 리셋을 본다. 깊이 조건 잠금은 얕거나 비뚤면 잠그지 않는다
    v_lim = np.array([2.175] * 4 + [2.61] * 3)
    lim_pos = np.stack([[-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973],
                        [2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973]], 1)
    rng = np.random.default_rng(0)
    for dt in (0.02, 1.0 / 60.0):
        for acc in (30.0, 50.0, 100.0):
            a = acc * dt
            lim = pp.ArmAccelLimiter(acc, v_lim, lim_pos, dt)
            for _ in range(20):
                p0 = lim_pos[:, 0] + (lim_pos[:, 1] - lim_pos[:, 0]) * rng.random(7)
                cmd = lim_pos[:, 0] + (lim_pos[:, 1] - lim_pos[:, 0]) * rng.random(7)
                lim.reset(p0)
                side, v = np.sign(cmd - p0), np.zeros(7)
                for _ in range(int(4.0 / dt)):
                    p = lim(cmd)
                    assert np.all(np.abs(lim.v - v) <= a + 1e-9) and np.all(np.abs(lim.v) <= v_lim + 1e-12)
                    assert np.all((cmd - p) * side >= -1e-9)
                    v = lim.v.copy()
                assert np.allclose(p, cmd, atol=1e-9) and np.allclose(lim.v, 0.0, atol=1e-6)
                assert np.array_equal(lim(cmd), p)  # 고정점
            lim.reset(np.zeros(7))  # 반전. 최고 속도로 가다가 뒤로
            lim.v = v_lim.copy()
            flips, prev = np.zeros(7), lim.v.copy()
            target = np.clip(np.full(7, -1.0), lim_pos[:, 0], lim_pos[:, 1])
            for _ in range(int(6.0 / dt)):
                lim(np.full(7, -1.0))
                assert np.all(np.abs(lim.v - prev) <= a + 1e-9)
                flips += (np.sign(lim.v) * np.sign(prev) < 0) & (np.abs(lim.v) > 1e-9) & (np.abs(prev) > 1e-9)  # 서는 순간 2e-16 잔차는 빼고
                prev = lim.v.copy()
            assert np.all(flips <= 1) and np.allclose(lim.p, target, atol=1e-9)
            lim.reset(lim_pos.mean(1))  # windup. 한계 밖 명령이 오래 있어도 한계에 서 있다가 바로 돌아선다
            for _ in range(int(8.0 / dt)):
                assert np.all(lim(lim_pos[:, 1] + 5.0) <= lim_pos[:, 1] + 1e-12)
            assert np.allclose(lim.p, lim_pos[:, 1], atol=1e-9)
            p1 = lim(lim_pos[:, 1] - 0.5)
            assert np.all(p1 < lim_pos[:, 1]) and np.allclose(lim.v, -a)
    g = pp.Gripper(1.0, 0.02, -0.025, 30.0)  # 깊이 조건 잠금 (−25 mm, 30°)
    assert g.needs_grasp and not pp.Gripper(1.0, 0.02).needs_grasp
    c30 = np.cos(np.radians(30.0))
    seq = [((-1.5, True, -0.01, 1.0), 0.0, False),  # 0 닫음
           ((1.5, True, -0.03, 1.0), 0.04, False),  # 1 얕아 (−30 mm < −25) 안 잠금 → 다시 열림
           ((-1.5, True, -0.03, 1.0), 0.0, False),  # 2 다시 닫음
           ((1.5, True, 0.0, c30 - 1e-3), 0.04, False),  # 3 비뚤어 (30° 넘음) 안 잠금 → 다시 열림
           ((-1.5, True, 0.0, c30 + 1e-3), 0.0, False),  # 4 다시 닫음 (직전 명령이 열림이라 아직 안 잠금)
           ((1.5, True, 0.0, c30 + 1e-3), 0.0, True),  # 5 직전 닫힘 ∧ 들림 ∧ 깊고 곧음 → 잠김, 열기 무시
           ((5.0, True, -0.2, 0.5), 0.0, True)]  # 6 잠긴 뒤 얕고 비뚤어져도 그대로
    for (a7, up, d, c), want, locked in seq:
        assert g(a7, up, d, c) == want and g.locked == locked, (a7, up, d, c)
    h = pp.Gripper(1.0, 0.02, -0.025, 30.0)
    assert [h(-1.5, True, None, None), h(1.5, True, None, None)] == [0.0, 0.04]  # 깊이를 모르면 잠그지 않는다
    # 쥐기 깊이·곧음 셈. 손이 아래를 볼 때 큐브 중심이 손끝에서 손 쪽으로 1 cm 면 깊이 +0.01, 손 y 둘레 20° 면 곧음 cos 20°
    R_hand = np.diag([1.0, -1.0, -1.0])
    c, s_ = np.cos(np.radians(20.0)), np.sin(np.radians(20.0))
    R_cube = R_hand @ np.array([[c, 0.0, s_], [0.0, 1.0, 0.0], [-s_, 0.0, c]])
    d, cs = pp.grasp_depth_cos([0.2, 0.1, 1.0], R_hand, [0.2, 0.1, 1.0 - pp.TCP_OFFSET + 0.01], R_cube)
    assert abs(d - 0.01) < 1e-12 and abs(cs - c) < 1e-12
    q = np.array([1.0, 0.0, 0.0, 0.0])  # xyzw, x 둘레 180°
    assert np.allclose(pp.quat_matrix(q), R_hand)


def test_policy_v7_fields():
    # 정책 npz 의 깊이 잠금·가속 한계 상수. 없으면 (옛 npz) 잠금은 v6 그대로·한계 없음. 설정의 가속 한계가 가중치와 다르면 멈춘다
    w = dict(np.load(POLICY))
    for k in ("gripper_lift_lock", "gripper_lock_depth", "gripper_lock_tilt", "arm_acc_limit", "arm_vel_limit", "arm_pos_limits"):
        w.pop(k, None)  # v7 정책 npz 에는 모두 있다 (아래에서 새로 넣는다)
    lims = np.stack([[-2.9] * 7, [2.9] * 7], 1)
    with tempfile.TemporaryDirectory() as d:
        old, new = os.path.join(d, "old.npz"), os.path.join(d, "new.npz")
        np.savez(old, **w)
        np.savez(new, **w, gripper_lift_lock=np.array(0.02), gripper_lock_depth=np.array(-0.025), gripper_lock_tilt=np.array(30.0),
                 arm_acc_limit=np.array(50.0), arm_vel_limit=np.full(7, 2.0), arm_pos_limits=lims)
        po, pn = pp.MLPPolicy(old), pp.MLPPolicy(new)
        assert po.new_arm_limiter(1.0 / 60.0) is None and po.new_gripper().lock_depth is None and po.new_gripper().lock_cos is None
        g, lim = pn.new_gripper(), pn.new_arm_limiter(1.0 / 60.0)
        assert g.lock_depth == -0.025 and abs(g.lock_cos - np.cos(np.radians(30.0))) < 1e-15 and g.lift_lock == 0.02
        assert lim.acc_limit == 50.0 and lim.dt == 1.0 / 60.0 and np.array_equal(lim.q_hi, lims[:, 1]) and np.array_equal(lim.v_lim, np.full(7, 2.0))
        assert pp.MLPPolicy(new, arm_acc_limit=50.0).arm_acc_limit == 50.0
        for bad in ((new, 30.0), (old, 50.0)):
            try:
                pp.MLPPolicy(bad[0], arm_acc_limit=bad[1])
                raise AssertionError("설정과 가중치의 가속 한계가 다르면 멈춰야 한다")
            except ValueError:
                pass

def test_goal_rule():
    g = np.random.default_rng(0)
    goals = np.stack([pp.sample_goal(g, np.array([1.0, 2.0, 0.744])) for _ in range(2000)])
    assert np.all(np.abs(goals[:, :2] - [1.0, 2.0]) <= 0.04) and goals[:, 2].min() >= 0.794 and goals[:, 2].max() <= 0.864
    rec = G["state_goal_w"][0] - G["state_obj_pos"][0]  # 기록된 목표도 같은 범위 (큐브가 탁자에 놓인 직후 기준, 낙하 5 mm 허용)
    assert np.all(np.abs(rec[:2]) <= 0.04 + 1e-3) and 0.794 - 0.006 <= G["state_goal_w"][0][2] <= 0.864 + 1e-6


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
