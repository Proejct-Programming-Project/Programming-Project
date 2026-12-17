# Kit 없이 CPU 에서 v2 (그리퍼 뒤집기 벌점)·v2b (그리퍼 연속값 변화 벌점)·v2c (v2b + 뒤집기 횟수)·v4 (처음부터, env 안 자르기 + 잘리기 전 행동 벌점 + 떨어뜨림 벌점)·v3 (v2c + env 안 자르기 + 잘리기 전 팔 행동 변화 벌점)·v5 (손가락 70 N + 히스테리시스 + 첫 step 포함 action_rate + 두 램프)·v6 (v4d + 70 N + 들린 뒤 잠금 + 팔 가속 벌점)·v6r (v6 + 손가락 합 닫힘 판정)·v7 (깊이 조건 잠금 + 팔 가속 한계) 의 보상 셈과 설정이 계획대로인지 보는 시험 (직접 실행)
# 실행 (IsaacLab 폴더에서): CUDA_VISIBLE_DEVICES="" ./_isaac_sim/python.sh ../franka_mm_lab/tests/test_ridgeback_v2.py
import math
from types import SimpleNamespace

import torch

from isaaclab.managers import CurriculumTermCfg, RewardTermCfg
from isaaclab.utils.math import matrix_from_quat, quat_from_euler_xyz, quat_from_matrix

from franka_mm.tasks.lift_ridgeback import env_cfg as ec
from franka_mm.tasks.lift_ridgeback import mdp
from franka_mm.tasks.lift_ridgeback.agents import rsl_rl_ppo_cfg as ac


def fake_env(action, prev, ep_len):
    am = SimpleNamespace(action=torch.tensor(action, dtype=torch.float32), prev_action=torch.tensor(prev, dtype=torch.float32))
    return SimpleNamespace(action_manager=am, episode_length_buf=torch.tensor(ep_len))


def test_gripper_toggle():
    z = [0.0] * 7
    env = fake_env([z + [-3.0], z + [2.0], z + [-1.0], z + [5.0], z + [0.0]],
                   [z + [4.0], z + [-2.0], z + [-9.0], z + [0.0], z + [-1.0]], [5] * 5)
    # 열림→닫힘, 닫힘→열림, 닫힘 유지, 열림(0)→열림, 닫힘→열림(0)
    assert mdp.gripper_toggle(env).tolist() == [1.0, 1.0, 0.0, 0.0, 1.0]
    env = fake_env([z + [-1.0]], [z + [0.0]], [1])  # 리셋 직후 직전 행동 0 = 열림 → 처음 닫기는 한 번 센다
    assert mdp.gripper_toggle(env).tolist() == [1.0]


def test_gripper_action_rate_is_continuous_and_masks_first_step():
    z = [0.0] * 7
    env = fake_env([z + [-6.0], z + [6.0], z + [-5.5]], [z + [0.0], z + [-6.0], z + [-6.0]], [1, 4, 9])
    assert mdp.gripper_action_rate_l2(env).tolist() == [0.0, 144.0, 0.25]  # 첫 step 0, 뒤집기 144, 같은 쪽 작은 변화 0.25


def test_v2b_cfg_adds_gripper_rate_only():
    m0, m2b = ec.RidgebackLiftMarkerEnvCfg(), ec.RidgebackLiftMarkerV2bEnvCfg()
    assert m2b.rewards.gripper_rate.func is mdp.gripper_action_rate_l2 and m2b.rewards.gripper_rate.weight == -1e-4
    p = m2b.curriculum.gripper.params
    assert p["term_names"] == ["gripper_rate"] and p["start_weight"] == -1e-4 and p["end_weight"] == -1e-1
    assert p["lift_threshold"] == 10.0 and p["ramp_steps"] == 500 * 24
    assert not hasattr(m2b.rewards, "gripper_toggle")
    for name in ("reaching_object", "grasp_alignment", "lifting_object", "object_goal_tracking",
                 "object_goal_tracking_fine_grained", "action_rate", "joint_vel"):
        assert getattr(m2b.rewards, name).weight == getattr(m0.rewards, name).weight
        assert getattr(m2b.rewards, name).func is getattr(m0.rewards, name).func
    assert m2b.actions.arm_action.clip is None and m2b.observations.policy.actions.clip is None
    assert m2b.observations.policy.object.params == m0.observations.policy.object.params
    assert ac.RidgebackLiftV2bPPORunnerCfg().clip_actions == ec.WRAPPER_CLIP


def test_v2c_cfg_fixes_rate_and_ramps_toggle():
    m2b, m2c = ec.RidgebackLiftMarkerV2bEnvCfg(), ec.RidgebackLiftMarkerV2cEnvCfg()
    assert m2c.rewards.gripper_rate.weight == m2b.curriculum.gripper.params["end_weight"] == -1e-1
    assert m2c.rewards.gripper_toggle.func is mdp.gripper_toggle and m2c.rewards.gripper_toggle.weight == 0.0
    p = m2c.curriculum.toggle.params
    assert p["term_names"] == ["gripper_toggle"] and p["start_weight"] == 0.0 and p["end_weight"] == -5.0
    assert not hasattr(m2c.curriculum, "gripper")
    for name in ("reaching_object", "lifting_object", "object_goal_tracking", "action_rate", "joint_vel"):
        assert getattr(m2c.rewards, name).weight == getattr(m2b.rewards, name).weight
    assert m2c.actions.arm_action.clip is None and ac.RidgebackLiftV2cPPORunnerCfg().clip_actions == ec.WRAPPER_CLIP


def test_arm_action_rate_masks_first_step_and_ignores_gripper():
    a = [[97.0, 0, 0, 0, 0, 0, 1.0, 50.0], [97.0, 0, 0, 0, 0, 0, 1.0, 50.0], [-97.0, 0, 0, 0, 0, 0, 0.0, -50.0]]
    p = [[0.0] * 8, [96.0, 0, 0, 0, 0, 0, 0.0, -50.0], [97.0, 0, 0, 0, 0, 0, 1.0, 50.0]]
    r = mdp.arm_action_rate_l2(fake_env(a, p, [1, 2, 7])).tolist()
    assert r == [0.0, 2.0, 194.0**2 + 1.0]  # 첫 step 은 0, 그리퍼 차원은 세지 않는다, 잘리기 전 값 그대로


def test_v3_clip_is_same_physical_target():
    # v0–v2: 래퍼가 ±10 으로 자른 뒤 목표 = READY + 0.5 × 행동. v3: 목표 = clamp(READY + 0.5 × 행동, READY ± 5)
    ready = torch.tensor([ec.READY_STATE.joint_pos[f"panda_joint{i}"] for i in range(1, 8)])
    lo = torch.tensor([ec.ARM_TARGET_CLIP[f"panda_joint{i}"][0] for i in range(1, 8)])
    hi = torch.tensor([ec.ARM_TARGET_CLIP[f"panda_joint{i}"][1] for i in range(1, 8)])
    g = torch.Generator().manual_seed(0)
    raw = (torch.rand(5000, 7, generator=g) - 0.5) * 240.0  # ±120 (배포 정책 최대 97 보다 넓게)
    old = ready + ec.ARM_SCALE * raw.clamp(-ec.WRAPPER_CLIP, ec.WRAPPER_CLIP)
    new = torch.clamp(ready + ec.ARM_SCALE * raw, lo, hi)
    assert torch.allclose(old, new, atol=1e-6)
    assert ec.ActionsCfg().arm_action.scale == ec.ARM_SCALE and ac.RidgebackLiftPPORunnerCfg().clip_actions == ec.WRAPPER_CLIP


def test_v2_cfg_adds_gripper_penalty_only():
    m0, m2 = ec.RidgebackLiftMarkerEnvCfg(), ec.RidgebackLiftMarkerV2EnvCfg()
    assert m2.rewards.gripper_toggle.weight == 0.0 and m2.rewards.gripper_toggle.func is mdp.gripper_toggle
    p = m2.curriculum.gripper.params
    assert p["term_names"] == ["gripper_toggle"] and p["start_weight"] == 0.0 and p["end_weight"] == -5.0
    assert p["lift_threshold"] == 10.0 and p["ramp_steps"] == 500 * 24
    for name in ("reaching_object", "grasp_alignment", "lifting_object", "object_goal_tracking",
                 "object_goal_tracking_fine_grained", "action_rate", "joint_vel"):
        assert getattr(m2.rewards, name).weight == getattr(m0.rewards, name).weight
        assert getattr(m2.rewards, name).func is getattr(m0.rewards, name).func
    assert m2.actions.arm_action.clip is None and m2.observations.policy.actions.clip is None
    assert m2.observations.policy.object.params == m0.observations.policy.object.params
    assert ac.RidgebackLiftV2PPORunnerCfg().clip_actions == ec.WRAPPER_CLIP


def test_v3_cfg_moves_clip_into_env_and_swaps_action_rate():
    m0, m3 = ec.RidgebackLiftMarkerEnvCfg(), ec.RidgebackLiftMarkerV3EnvCfg()
    assert m3.actions.arm_action.clip == ec.ARM_TARGET_CLIP and m3.actions.arm_action.scale == ec.ARM_SCALE
    assert m3.actions.arm_action.use_default_offset and m3.actions.gripper_action == m0.actions.gripper_action
    assert m3.observations.policy.actions.clip == (-10.0, 10.0)
    assert m3.observations.policy.actions.func is m0.observations.policy.actions.func
    assert m0.actions.arm_action.clip is None and m0.observations.policy.actions.clip is None  # v0 은 그대로
    assert m3.rewards.action_rate.func is mdp.arm_action_rate_l2 and m3.rewards.action_rate.weight == -1e-4
    # v3 는 v2c (v2b 고정 무게 −1e-1 + 뒤집기 횟수 램프) 위에 쌓는다
    assert m3.rewards.joint_vel.weight == -1e-4 and m3.rewards.gripper_rate.func is mdp.gripper_action_rate_l2
    # 그리퍼 두 벌점은 v2c 끝값에 고정 (이어 학습에서 다시 0 부터 램프하지 않는다), 팔 램프만 남는다
    assert m3.rewards.gripper_rate.weight == -1e-1
    assert m3.rewards.gripper_toggle.weight == ec.RidgebackLiftMarkerV2cEnvCfg().curriculum.toggle.params["end_weight"] == -5.0
    a = m3.curriculum.arm.params
    assert a["term_names"] == ["action_rate"] and a["start_weight"] == -1e-4 and a["end_weight"] == -1e-1
    assert not hasattr(m3.curriculum, "gripper") and not hasattr(m3.curriculum, "toggle")
    assert m3.observations.policy.object.params == m0.observations.policy.object.params
    assert ac.RidgebackLiftV3PPORunnerCfg().clip_actions is None
    assert ac.RidgebackLiftV3PPORunnerCfg().algorithm.entropy_coef == ac.RidgebackLiftPPORunnerCfg().algorithm.entropy_coef


def test_two_ramps_are_independent():
    # v2c 의 그리퍼 뒤집기 (gripper_toggle 0 → −5) 와 v3 의 팔 (action_rate −1e-4 → −1e-1) 램프가 각자 자기 항만 바꾼다
    sums = {"lifting_object": torch.full((8,), 12.0 * 6.0)}
    cfgs = {"gripper_toggle": RewardTermCfg(func=lambda env: None, weight=0.0), "action_rate": RewardTermCfg(func=lambda env: None, weight=-1e-4)}
    rm = SimpleNamespace(_episode_sums=sums, get_term_cfg=lambda n: cfgs[n], set_term_cfg=lambda n, c: cfgs.__setitem__(n, c))
    env = SimpleNamespace(num_envs=8, device="cpu", reward_manager=rm, max_episode_length_s=6.0, common_step_counter=0)
    m3 = ec.RidgebackLiftMarkerV3EnvCfg()
    m2c = ec.RidgebackLiftMarkerV2cEnvCfg()
    pg, pa = dict(m2c.curriculum.toggle.params, ramp_steps=100), dict(m3.curriculum.arm.params, ramp_steps=100)
    tg = mdp.ramp_penalties_after_lift(CurriculumTermCfg(func=mdp.ramp_penalties_after_lift, params=pg), env)
    ta = mdp.ramp_penalties_after_lift(CurriculumTermCfg(func=mdp.ramp_penalties_after_lift, params=pa), env)
    for _ in range(1000):
        env.common_step_counter += 1
        og, oa = tg(env, slice(None), **pg), ta(env, slice(None), **pa)
    assert og["weight"] == -5.0 and oa["weight"] == -1e-1
    assert cfgs["gripper_toggle"].weight == -5.0 and cfgs["action_rate"].weight == -1e-1
    assert pg["term_names"] == ["gripper_toggle"] and pa["term_names"] == ["action_rate"]


def test_action_rate_masked_includes_gripper():
    a = [[1.0, 0, 0, 0, 0, 0, 0, 6.0], [1.0, 0, 0, 0, 0, 0, 0, 6.0]]
    p = [[0.0, 0, 0, 0, 0, 0, 0, -6.0], [0.0, 0, 0, 0, 0, 0, 0, -6.0]]
    assert mdp.action_rate_l2_masked(fake_env(a, p, [1, 3])).tolist() == [0.0, 1.0 + 144.0]


def test_v4_cfg():
    gt, mk, v0 = ec.RidgebackLiftV4EnvCfg(), ec.RidgebackLiftMarkerV4EnvCfg(), ec.RidgebackLiftEnvCfg()
    for cfg in (gt, mk):  # env 안 자르기 (v3 와 같은 물리 목표·관측)
        assert cfg.actions.arm_action.clip == ec.ARM_TARGET_CLIP and cfg.observations.policy.actions.clip == (-10.0, 10.0)
        assert cfg.rewards.action_rate.func is mdp.action_rate_l2_masked
        assert cfg.rewards.object_drop_penalty.weight == -200.0
        for name in ("reaching_object", "grasp_alignment", "lifting_object", "object_goal_tracking", "object_goal_tracking_fine_grained"):
            assert getattr(cfg.rewards, name).weight == getattr(v0.rewards, name).weight
        assert not hasattr(cfg.rewards, "gripper_toggle") and not hasattr(cfg.rewards, "gripper_rate")
    assert gt.rewards.action_rate.weight == -1e-4 and gt.rewards.joint_vel.weight == -1e-4
    p = gt.curriculum.penalties.params
    assert p["term_names"] == ["action_rate", "joint_vel"] and p["start_weight"] == -1e-4 and p["end_weight"] == -1e-1
    assert p["lift_threshold"] == 10.0 and p["ramp_steps"] == 500 * 24
    assert mk.rewards.action_rate.weight == -1e-1 and mk.rewards.joint_vel.weight == -1e-1 and mk.curriculum is None
    assert mk.observations.policy.object.params["source"] == "model" and gt.observations.policy.object.params["source"] == "gt"
    assert ec.RidgebackLiftV4EnvCfg().rewards.action_rate.weight == -1e-4  # 마커 설정을 만들어도 정답 설정 기본값은 그대로
    assert ac.RidgebackLiftV4PPORunnerCfg().clip_actions is None
    assert ac.RidgebackLiftV4PPORunnerCfg().experiment_name == "lift_ridgeback_v4"


def _hyst_term(n, threshold=1.0):
    # 시뮬레이션 없이 실제 process_actions·reset 을 부르려고 __init__ 를 건너뛰고 필요한 상태만 채운다
    t = mdp.HysteresisBinaryJointPositionAction.__new__(mdp.HysteresisBinaryJointPositionAction)
    t.cfg = SimpleNamespace(threshold=threshold, open_threshold=None, clip=None, lock_lift_height=None, object_name="object",
                            lock_min_depth=None, lock_max_tilt_deg=None, tcp_offset=0.1034)
    t._raw_actions = torch.zeros(n, 1)
    t._open_command, t._close_command = torch.tensor([0.04, 0.04]), torch.tensor([0.0, 0.0])
    t._closed = torch.zeros(n, dtype=torch.bool)
    t._locked = torch.zeros(n, dtype=torch.bool)
    t._hand_id = 1  # 가짜 로봇의 body 1 이 손 (body 0 은 엉뚱한 자세라 번호를 잘못 읽으면 깊이가 틀린다)
    t.lock_t = torch.full((n,), -1, dtype=torch.long)
    t.lock_depth = torch.full((n,), float("nan"))
    t.lock_cos = torch.full((n,), float("nan"))
    return t


HAND_DOWN = quat_from_euler_xyz(torch.tensor([math.pi]), torch.tensor([0.0]), torch.tensor([0.0]))[0]  # 손 z 가 월드 −z (x 축 둘레 180°)
TCP = 0.1034


def _cube_quat(tilt_deg):
    """손과 같은 자세에서 손 y (닫는 축) 둘레로 ``tilt_deg`` 돈 큐브의 월드 쿼터니언 (손 안 기울기 = tilt_deg)."""
    c, s = math.cos(math.radians(tilt_deg)), math.sin(math.radians(tilt_deg))
    return quat_from_matrix((matrix_from_quat(HAND_DOWN[None])[0] @ torch.tensor([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]))[None])[0]


def _grip_world(t, org):
    """잠금 그리퍼 항에 가짜 장면·로봇을 붙인다. 손 (body 1) 은 아래를 보고, ``pose(hand_z, depth, tilt)`` 로 env 마다 손 높이 (env 원점 기준)·
    쥐기 깊이·손 안 기울기를 놓는다 (큐브 중심 = 손 + 손 z 방향 tcp − depth)."""
    n = len(org)
    obj = SimpleNamespace(data=SimpleNamespace(root_pos_w=SimpleNamespace(torch=None), root_quat_w=SimpleNamespace(torch=None)))
    body_pos, body_quat = torch.full((n, 2, 3), 9.0), torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(n, 2, 1)
    t._asset = SimpleNamespace(data=SimpleNamespace(body_pos_w=SimpleNamespace(torch=body_pos), body_quat_w=SimpleNamespace(torch=body_quat)))
    scene = type("Scene", (), {"env_origins": org, "__getitem__": lambda self, k: {"object": obj}[k]})()
    t._env = SimpleNamespace(scene=scene, episode_length_buf=torch.zeros(n, dtype=torch.long))

    def pose(hand_z, depth, tilt):
        hand = org + torch.stack([torch.full((n,), 0.5), torch.zeros(n), torch.tensor(hand_z, dtype=torch.float32)], 1)
        body_pos[:, 1], body_quat[:, 1] = hand, HAND_DOWN
        obj.data.root_pos_w.torch = hand - torch.stack([torch.zeros(n), torch.zeros(n), TCP - torch.tensor(depth, dtype=torch.float32)], 1)
        obj.data.root_quat_w.torch = torch.stack([_cube_quat(d) for d in tilt])

    return pose


def test_hysteresis_gripper_rule():
    t = _hyst_term(1)
    seq = [-0.8, 0.8, -1.2, 0.5, -0.3, 1.5, -0.9, -1.01]
    want = [False, False, True, True, True, False, False, True]  # 열림 시작, −1 보다 작아야 닫고 +1 보다 커야 연다
    for a, w in zip(seq, want):
        t.process_actions(torch.tensor([[a]]))
        assert bool(t._closed[0]) == w
        assert torch.equal(t._processed_actions[0], t._close_command if w else t._open_command)
    t2 = _hyst_term(3)
    t2.process_actions(torch.tensor([[-2.0], [-2.0], [2.0]]))
    t2.reset(torch.tensor([1]))  # 리셋된 env 만 열림
    assert t2._closed.tolist() == [True, False, False]
    t2.reset(None)
    assert t2._closed.tolist() == [False, False, False]


def test_latch_rule_and_cfg():
    t = _hyst_term(1)
    t.cfg = SimpleNamespace(threshold=1.0, open_threshold=1.0e9, clip=None, lock_lift_height=None, object_name="object")
    want = [False, True, True, True, True]  # 닫은 뒤에는 +5 가 와도 열지 않는다
    for a, w in zip([0.5, -1.5, 5.0, 2.0, -0.2], want):
        t.process_actions(torch.tensor([[a]]))
        assert bool(t._closed[0]) == w
    t.reset(None)
    assert not bool(t._closed[0])
    m = ec.RidgebackLiftMarkerV4LatchEnvCfg()
    assert m.actions.gripper_action.open_threshold == 1.0e9 and m.actions.gripper_action.threshold == 1.0
    assert ec.RidgebackLiftMarkerV4bEnvCfg().actions.gripper_action.open_threshold is None


def test_v4b_v4c_cfg():
    m4, m4b, m4c = ec.RidgebackLiftMarkerV4EnvCfg(), ec.RidgebackLiftMarkerV4bEnvCfg(), ec.RidgebackLiftMarkerV4cEnvCfg()
    for cfg in (m4b, m4c):
        g, g0 = cfg.actions.gripper_action, m4.actions.gripper_action
        assert g.class_type is mdp.HysteresisBinaryJointPositionAction and g.threshold == ec.GRIP_HYST == 1.0
        assert g.joint_names == g0.joint_names and g.open_command_expr == g0.open_command_expr
        assert g.close_command_expr == g0.close_command_expr
        assert cfg.actions.arm_action.clip == ec.ARM_TARGET_CLIP and cfg.observations.policy.actions.clip == (-10.0, 10.0)
        assert cfg.rewards.action_rate.weight == -1e-1 and cfg.rewards.joint_vel.weight == -1e-1
    assert m4.actions.gripper_action.class_type is not mdp.HysteresisBinaryJointPositionAction  # v4 는 그대로
    assert m4b.curriculum is None
    p = m4c.curriculum.penalties.params
    assert p["term_names"] == ["action_rate"] and p["start_weight"] == -1e-1 and p["end_weight"] == -0.5
    assert ac.RidgebackLiftV4bPPORunnerCfg().clip_actions is None and ac.RidgebackLiftV4cPPORunnerCfg().clip_actions is None
    m4d = ec.RidgebackLiftMarkerV4dEnvCfg()
    assert m4d.actions.gripper_action.class_type is mdp.HysteresisBinaryJointPositionAction
    p = m4d.curriculum.penalties.params
    assert p["term_names"] == ["action_rate"] and p["start_weight"] == -0.5 and p["end_weight"] == -1.0
    assert m4d.rewards.joint_vel.weight == -1e-1 and ac.RidgebackLiftV4dPPORunnerCfg().clip_actions is None


def test_v5_cfg():
    from isaaclab.envs import mdp as base_mdp
    from isaaclab_assets.robots.ridgeback_franka import RIDGEBACK_FRANKA_PANDA_CFG

    gt, m5a = ec.RidgebackLiftV5EnvCfg(), ec.RidgebackLiftMarkerV5aEnvCfg()
    m5, m5l, v0 = ec.RidgebackLiftMarkerV5EnvCfg(), ec.RidgebackLiftMarkerV5LatchEnvCfg(), ec.RidgebackLiftEnvCfg()
    for cfg in (gt, m5a, m5, m5l):
        acts, acts0 = cfg.scene.robot.actuators, v0.scene.robot.actuators
        h = acts["panda_hand"]  # 손가락은 effort 한계만 F* (강성·감쇠·관절 그대로), 팔·차체 액추에이터는 그대로
        assert h.joint_effort_limit == ec.FINGER_EFFORT_V5 == 70.0 and h.stiffness == 1e5 and h.damping == 1e3
        assert h.joint_names_expr == acts0["panda_hand"].joint_names_expr == ["panda_finger_joint.*"]
        assert acts.keys() == acts0.keys() and all(acts[k] == acts0[k] for k in acts0 if k != "panda_hand")
        g, g0 = cfg.actions.gripper_action, v0.actions.gripper_action  # 히스테리시스 ±1 처음부터
        assert g.class_type is mdp.HysteresisBinaryJointPositionAction and g.threshold == ec.GRIP_HYST == 1.0
        assert g.joint_names == g0.joint_names and g.open_command_expr == g0.open_command_expr
        assert g.close_command_expr == g0.close_command_expr
        assert cfg.actions.arm_action.clip == ec.ARM_TARGET_CLIP and cfg.observations.policy.actions.clip == (-10.0, 10.0)
        assert cfg.rewards.action_rate.func is base_mdp.action_rate_l2  # 리셋 첫 step 포함
        assert cfg.rewards.object_drop_penalty.weight == -200.0
        for name in ("reaching_object", "grasp_alignment", "lifting_object", "object_goal_tracking", "object_goal_tracking_fine_grained"):
            assert getattr(cfg.rewards, name).weight == getattr(v0.rewards, name).weight
        assert not hasattr(cfg.rewards, "gripper_toggle") and not hasattr(cfg.rewards, "gripper_rate")
    assert gt.actions.gripper_action.open_threshold is None and m5.actions.gripper_action.open_threshold is None
    assert m5l.actions.gripper_action.open_threshold == 1.0e9
    assert gt.rewards.action_rate.weight == -1e-4 and gt.rewards.joint_vel.weight == -1e-4
    ra, rj = gt.curriculum.action_rate_ramp.params, gt.curriculum.joint_vel_ramp.params
    assert ra["term_names"] == ["action_rate"] and ra["start_weight"] == -1e-4 and ra["end_weight"] == -1e-1
    assert rj["term_names"] == ["joint_vel"] and rj["start_weight"] == -1e-4 and rj["end_weight"] == ec.PENALTY_END_V5_JV == -2.0
    assert all(r["lift_threshold"] == 10.0 and r["ramp_steps"] == 500 * 24 for r in (ra, rj))
    assert not hasattr(gt.curriculum, "penalties")
    assert m5a.rewards.action_rate.weight == -1e-1 and m5a.rewards.joint_vel.weight == -2.0 and m5a.curriculum is None
    p = m5.curriculum.penalties.params
    assert p["term_names"] == ["action_rate"] and p["start_weight"] == -1e-1 and p["end_weight"] == -1.0
    assert p["lift_threshold"] == 10.0 and p["ramp_steps"] == 500 * 24 and m5l.curriculum.penalties.params == p
    assert all(c.rewards.action_rate.weight == -1e-1 and c.rewards.joint_vel.weight == -2.0 for c in (m5, m5l))
    assert all(c.observations.policy.object.params["source"] == "model" for c in (m5a, m5, m5l))
    assert gt.observations.policy.object.params["source"] == "gt"
    # v5 를 만든 뒤에도 원본 로봇 설정과 앞 판들은 200 N 그대로
    assert RIDGEBACK_FRANKA_PANDA_CFG.actuators["panda_hand"].joint_effort_limit == 200.0
    for cfg in (ec.RidgebackLiftEnvCfg(), ec.RidgebackLiftV4EnvCfg(), ec.RidgebackLiftMarkerV4dEnvCfg(), ec.RidgebackLiftMarkerV4LatchEnvCfg()):
        assert cfg.scene.robot.actuators["panda_hand"].joint_effort_limit == 200.0
    r5a, r5 = ac.RidgebackLiftV5aPPORunnerCfg(), ac.RidgebackLiftV5PPORunnerCfg()
    assert r5a.experiment_name == "lift_ridgeback_v5a" and r5.experiment_name == "lift_ridgeback_v5"
    assert r5a.clip_actions is None and r5.clip_actions is None


def test_v5_action_rate_counts_first_step():
    # 리셋 직후 (ep_len 1) 직전 행동은 0 이라 v5 는 첫 목표 점프 ‖a₀‖² 를 센다. v4 masked 는 첫 step 을 0 으로 뺐다
    from isaaclab.envs import mdp as base_mdp

    a = [[1.0, 0, 0, 0, 0, 0, 0, 6.0], [1.0, 0, 0, 0, 0, 0, 0, 6.0]]
    p = [[0.0] * 8, [0.0, 0, 0, 0, 0, 0, 0, -6.0]]
    env = fake_env(a, p, [1, 3])
    assert base_mdp.action_rate_l2(env).tolist() == [1.0 + 36.0, 1.0 + 144.0]
    assert mdp.action_rate_l2_masked(env).tolist() == [0.0, 1.0 + 144.0]


def test_v5_ramps_start_together_and_reach_own_end():
    # v5 정답 단계 두 램프 (action_rate −1e-4 → −0.1, joint_vel −1e-4 → −2.0) 는 같은 들기 기준으로 같은 step 에 시작해
    # 같은 비율로 올라 각자 끝값에 닿고, 서로의 항을 건드리지 않는다
    import math

    sums = {"lifting_object": torch.full((8,), 12.0 * 6.0)}
    cfgs = {n: RewardTermCfg(func=lambda env: None, weight=-1e-4) for n in ("action_rate", "joint_vel")}
    rm = SimpleNamespace(_episode_sums=sums, get_term_cfg=lambda n: cfgs[n], set_term_cfg=lambda n, c: cfgs.__setitem__(n, c))
    env = SimpleNamespace(num_envs=8, device="cpu", reward_manager=rm, max_episode_length_s=6.0, common_step_counter=0)
    c = ec.RidgebackLiftV5EnvCfg().curriculum
    pa, pj = dict(c.action_rate_ramp.params, ramp_steps=100), dict(c.joint_vel_ramp.params, ramp_steps=100)
    ta = mdp.ramp_penalties_after_lift(CurriculumTermCfg(func=mdp.ramp_penalties_after_lift, params=pa), env)
    tj = mdp.ramp_penalties_after_lift(CurriculumTermCfg(func=mdp.ramp_penalties_after_lift, params=pj), env)
    fa, fj = [], []
    for _ in range(1000):
        env.common_step_counter += 1
        oa, oj = ta(env, slice(None), **pa), tj(env, slice(None), **pj)
        fa.append((oa["weight"] - pa["start_weight"]) / (pa["end_weight"] - pa["start_weight"]))
        fj.append((oj["weight"] - pj["start_weight"]) / (pj["end_weight"] - pj["start_weight"]))
    assert ta._start_step is not None and ta._start_step == tj._start_step
    assert max(abs(x - y) for x, y in zip(fa, fj)) < 1e-9 and any(0.0 < x < 1.0 for x in fa)
    assert math.isclose(oa["weight"], -1e-1) and math.isclose(oj["weight"], -2.0)
    assert math.isclose(cfgs["action_rate"].weight, -1e-1) and math.isclose(cfgs["joint_vel"].weight, -2.0)


def test_v6_lift_lock_rule():
    # 들린 뒤 잠금. 행동을 처리하기 전에 '직전 명령 닫힘 ∧ 물체 z (env 원점 기준) > 잠금 높이' 면 잠그고, 잠긴 env 는 리셋까지 닫힘.
    # 들기 전에는 히스테리시스 그대로 (다시 쥐기 가능). 열린 채 들린 물체는 잠그지 않는다
    t = _hyst_term(2)
    t.cfg.lock_lift_height = 0.764
    z = torch.zeros(2)
    org = torch.tensor([[0.0, 0.0, 0.0], [5.0, 3.0, 1.0]])  # env 1 은 원점이 z 1.0 위
    pose = _grip_world(t, org)

    def step(a, up):  # 큐브 중심 z (env 원점 기준) 0.80 이면 들림, 0.744 면 탁자 위. 얕고 (−50 mm) 비뚤어도 (40°) v6 규칙은 보지 않는다
        d = [-0.05, 0.0]
        pose([(0.80 if u else 0.744) + TCP - di for u, di in zip(up, d)], d, [0.0, 40.0])
        t.process_actions(torch.tensor([[a[0]], [a[1]]]))
        return t._closed.tolist(), t._locked.tolist()

    assert step((-2.0, 2.0), (False, True)) == ([True, False], [False, False])   # 0 닫음 / 1 열린 채 들림 → 안 잠금
    assert step((2.0, -2.0), (False, True)) == ([False, True], [False, False])   # 0 들기 전 다시 열기 가능 / 1 이제 닫음 (직전은 열림)
    assert step((-2.0, 5.0), (False, True)) == ([True, True], [False, True])     # 1 직전 닫힘 ∧ 들림 → 잠금, +5 에도 닫힘
    assert step((-2.0, 5.0), (True, False)) == ([True, True], [True, True])      # 0 잠금, 1 은 내려와도 잠긴 채
    assert step((5.0, 5.0), (False, False)) == ([True, True], [True, True])      # 잠긴 뒤 열기 행동은 무시
    assert torch.equal(t._processed_actions, torch.zeros(2, 2))
    t.reset(torch.tensor([1]))
    assert t._closed.tolist() == [True, False] and t._locked.tolist() == [True, False]
    t.reset(None)
    assert t._closed.tolist() == [False, False] and t._locked.tolist() == [False, False]


def test_v6_arm_joint_acc_counts_start_from_rest():
    # 정책 step 사이 속도 차 / step_dt 의 제곱합. 리셋 뒤 첫 step 은 속도 0 에서 잰다 (출발 점프), 고른 관절만 본다
    qd = SimpleNamespace(torch=torch.zeros(2, 3))
    robot = SimpleNamespace(data=SimpleNamespace(joint_vel=qd))
    env = SimpleNamespace(scene={"robot": robot}, step_dt=0.02)
    cfg = SimpleNamespace(name="robot", joint_ids=[0, 1])  # 해석된 SceneEntityCfg 처럼 이름·관절 번호만
    term = mdp.arm_joint_acc_l2(RewardTermCfg(func=mdp.arm_joint_acc_l2, params={"asset_cfg": cfg}), env)
    qd.torch = torch.tensor([[1.0, 0.0, 9.0], [0.0, 0.0, 9.0]])  # 3번째 관절 (손가락 자리) 은 보지 않는다
    assert torch.allclose(term(env, cfg), torch.tensor([2500.0, 0.0]))  # (1/0.02)²
    qd.torch = torch.tensor([[1.0, 0.5, 0.0], [0.2, 0.0, 0.0]])
    assert torch.allclose(term(env, cfg), torch.tensor([625.0, 100.0]))
    term.reset(torch.tensor([0]))  # 리셋된 env 는 다시 정지에서
    assert torch.allclose(term(env, cfg), torch.tensor([50.0**2 + 25.0**2, 0.0]))


def test_v6_cfg():
    from isaaclab_assets.robots.ridgeback_franka import RIDGEBACK_FRANKA_PANDA_CFG

    m6, m4d = ec.RidgebackLiftMarkerV6EnvCfg(), ec.RidgebackLiftMarkerV4dEnvCfg()
    acts, acts0 = m6.scene.robot.actuators, m4d.scene.robot.actuators
    h = acts["panda_hand"]  # 손가락은 effort 한계만 70 N, 팔·차체 액추에이터는 v4d 그대로
    assert h.joint_effort_limit == ec.FINGER_EFFORT_V5 == 70.0 and h.stiffness == 1e5 and h.damping == 1e3
    assert acts.keys() == acts0.keys() and all(acts[k] == acts0[k] for k in acts0 if k != "panda_hand")
    g, g0 = m6.actions.gripper_action, m4d.actions.gripper_action
    assert g.class_type is mdp.HysteresisBinaryJointPositionAction and g.threshold == ec.GRIP_HYST == 1.0 and g.open_threshold is None
    assert g.lock_lift_height == ec.LIFT_MIN and abs(ec.LIFT_MIN - 0.764) < 1e-9 and g.object_name == "object"
    assert g.joint_names == g0.joint_names and g.open_command_expr == g0.open_command_expr and g.close_command_expr == g0.close_command_expr
    assert g0.lock_lift_height is None and ec.RidgebackLiftMarkerV5EnvCfg().actions.gripper_action.lock_lift_height is None
    assert m6.actions.arm_action.clip == ec.ARM_TARGET_CLIP and m6.observations.policy.actions.clip == (-10.0, 10.0)
    r, r0 = m6.rewards, m4d.rewards  # v4d 보상 그대로 + 팔 가속
    assert r.action_rate.func is mdp.action_rate_l2_masked and r.action_rate.weight == ec.PENALTY_END_V4D == -1.0
    assert r.joint_vel.weight == -1e-1 and r.joint_vel.params == r0.joint_vel.params
    for name in ("reaching_object", "grasp_alignment", "lifting_object", "object_goal_tracking",
                 "object_goal_tracking_fine_grained", "object_drop_penalty", "joint_vel"):
        assert getattr(r, name).weight == getattr(r0, name).weight and getattr(r, name).func is getattr(r0, name).func
    assert r.object_drop_penalty.weight == -200.0
    assert r.arm_acc.func is mdp.arm_joint_acc_l2 and r.arm_acc.weight == ec.ACC_START_V6 == -1e-6
    assert r.arm_acc.params["asset_cfg"].joint_names == ["panda_joint.*"]
    assert not hasattr(r0, "arm_acc") and not hasattr(r, "gripper_toggle")
    p = m6.curriculum.arm_acc_ramp.params
    assert p["term_names"] == ["arm_acc"] and p["start_weight"] == -1e-6 and p["end_weight"] == ec.ACC_END_V6 == -1e-3
    assert p["lift_threshold"] == 10.0 and p["ramp_steps"] == 500 * 24 and not hasattr(m6.curriculum, "penalties")
    assert m6.observations.policy.object.params == m4d.observations.policy.object.params
    assert m6.observations.policy.object.params["source"] == "model"
    # 원본 로봇과 앞 판은 그대로 (200 N, 잠금 없음)
    assert RIDGEBACK_FRANKA_PANDA_CFG.actuators["panda_hand"].joint_effort_limit == 200.0
    assert m4d.scene.robot.actuators["panda_hand"].joint_effort_limit == 200.0
    r6 = ac.RidgebackLiftV6PPORunnerCfg()
    assert r6.experiment_name == "lift_ridgeback_v6" and r6.clip_actions is None


def test_v6_ramp_reaches_end_after_lift():
    # 들기가 10 미만이면 램프는 시작 무게 그대로, 넘은 뒤에만 끝값 −1e-3 까지 오른다
    import math

    sums = {"lifting_object": torch.full((8,), 8.0 * 6.0)}
    cfgs = {"arm_acc": RewardTermCfg(func=lambda env: None, weight=-1e-6)}
    rm = SimpleNamespace(_episode_sums=sums, get_term_cfg=lambda n: cfgs[n], set_term_cfg=lambda n, c: cfgs.__setitem__(n, c))
    env = SimpleNamespace(num_envs=8, device="cpu", reward_manager=rm, max_episode_length_s=6.0, common_step_counter=0)
    p = dict(ec.RidgebackLiftMarkerV6EnvCfg().curriculum.arm_acc_ramp.params, ramp_steps=100)
    term = mdp.ramp_penalties_after_lift(CurriculumTermCfg(func=mdp.ramp_penalties_after_lift, params=p), env)
    for _ in range(500):
        env.common_step_counter += 1
        out = term(env, slice(None), **p)
    assert term._start_step is None and out["weight"] == -1e-6 and cfgs["arm_acc"].weight == -1e-6
    sums["lifting_object"] = torch.full((8,), 13.0 * 6.0)
    for _ in range(1000):
        env.common_step_counter += 1
        out = term(env, slice(None), **p)
    assert term._start_step is not None and math.isclose(out["weight"], -1e-3) and math.isclose(cfgs["arm_acc"].weight, -1e-3)


def test_v6r_grasp_closed_by_finger_sum():
    # 잠긴 손가락 쌍이 한쪽 끝으로 쏠려도 (0.040 / 0.005 m) 합 < 0.07 m 면 닫힘. 열린 손 (합 0.08) 은 여전히 열림
    q = torch.tensor([[0.040, 0.005], [0.040, 0.040], [0.024, 0.024], [0.038, 0.034], [0.036, 0.030]])
    n = len(q)
    robot = SimpleNamespace(data=SimpleNamespace(joint_pos=SimpleNamespace(torch=q)))
    obj = SimpleNamespace(data=SimpleNamespace(root_pos_w=SimpleNamespace(torch=torch.tensor([[0.0, 0.0, 0.80]] * n))))
    scene = type("Scene", (), {"env_origins": torch.zeros(n, 3), "__getitem__": lambda self, k: {"robot": robot, "object": obj}[k]})()
    env = SimpleNamespace(scene=scene)
    fingers = SimpleNamespace(name="robot", joint_ids=[0, 1])
    assert mdp.fingers_closed(env, 0.035, fingers).tolist() == [False, False, True, False, False]  # v6 까지 (두 손가락 모두)
    assert mdp.fingers_closed(env, 0.035, fingers, by_sum=True).tolist() == [True, False, True, False, True]  # 합 0.045·0.08·0.048·0.072·0.066
    obj_cfg = SimpleNamespace(name="object")
    assert mdp.object_lifted_closed(env, 0.764, 0.035, fingers, obj_cfg).tolist() == [0.0, 0.0, 1.0, 0.0, 0.0]
    assert mdp.object_lifted_closed(env, 0.764, 0.035, fingers, obj_cfg, closed_by_sum=True).tolist() == [1.0, 0.0, 1.0, 0.0, 1.0]
    obj.data.root_pos_w.torch[:, 2] = 0.75  # 안 들렸으면 합으로도 0
    assert mdp.object_lifted_closed(env, 0.764, 0.035, fingers, obj_cfg, closed_by_sum=True).tolist() == [0.0] * n


def test_v6r_cfg():
    m6r, m6 = ec.RidgebackLiftMarkerV6rEnvCfg(), ec.RidgebackLiftMarkerV6EnvCfg()
    for name in ec.GRASP_SUM_TERMS:  # 들기·목표·목표 정밀 보상만 합으로, 나머지 값은 v6 그대로
        t6r, t6 = getattr(m6r.rewards, name), getattr(m6.rewards, name)
        assert t6r.params["closed_by_sum"] is True and "closed_by_sum" not in t6.params
        assert {k: v for k, v in t6r.params.items() if k != "closed_by_sum"} == t6.params and t6r.weight == t6.weight and t6r.func is t6.func
    assert "closed_by_sum" not in ec.RidgebackLiftMarkerV6EnvCfg().rewards.lifting_object.params  # v6r 을 만든 뒤에도 v6 은 그대로
    g6r, g6 = m6r.actions.gripper_action, m6.actions.gripper_action
    assert g6r.lock_lift_height == g6.lock_lift_height == ec.LIFT_MIN and g6r.threshold == g6.threshold == ec.GRIP_HYST
    assert m6r.scene.robot.actuators["panda_hand"].joint_effort_limit == 70.0
    assert m6r.curriculum.arm_acc_ramp.params == m6.curriculum.arm_acc_ramp.params
    assert m6r.rewards.arm_acc.weight == m6.rewards.arm_acc.weight and m6r.rewards.action_rate.weight == m6.rewards.action_rate.weight == -1.0
    assert m6r.rewards.joint_vel.weight == m6.rewards.joint_vel.weight == -1e-1


def test_v7_cfg():
    # v7 = v6r + 깊이 조건 잠금 (D −25 mm, T 30°) + 팔 목표 가속 한계 (A 100). 보상·램프·손가락 힘은 v6r 그대로, v6r 은 바뀌지 않는다
    from dataclasses import fields

    m7, m6r = ec.RidgebackLiftMarkerV7EnvCfg(), ec.RidgebackLiftMarkerV6rEnvCfg()
    g7, g6r = m7.actions.gripper_action, m6r.actions.gripper_action
    assert (ec.LOCK_DEPTH_V7, ec.LOCK_TILT_V7, ec.ARM_ACC_V7) == (-0.025, 30.0, 100.0)
    assert g7.lock_min_depth == ec.LOCK_DEPTH_V7 and g7.lock_max_tilt_deg == ec.LOCK_TILT_V7
    assert g7.lock_lift_height == g6r.lock_lift_height == ec.LIFT_MIN and g7.threshold == g6r.threshold == ec.GRIP_HYST
    assert g6r.lock_min_depth is None and g6r.lock_max_tilt_deg is None
    a7, a6r = m7.actions.arm_action, m6r.actions.arm_action
    assert a7.class_type is mdp.AccelLimitedJointPositionAction and a7.acc_limit == ec.ARM_ACC_V7
    assert all(getattr(a7, f.name) == getattr(a6r, f.name) for f in fields(a6r) if f.name != "class_type")
    assert a6r.class_type is not mdp.AccelLimitedJointPositionAction
    for name in ec.GRASP_SUM_TERMS:
        assert getattr(m7.rewards, name).params == getattr(m6r.rewards, name).params
    assert m7.curriculum.arm_acc_ramp.params == m6r.curriculum.arm_acc_ramp.params
    assert m7.rewards.arm_acc.weight == m6r.rewards.arm_acc.weight and m7.rewards.action_rate.weight == m6r.rewards.action_rate.weight
    assert m7.rewards.joint_vel.weight == m6r.rewards.joint_vel.weight
    assert m7.scene.robot.actuators["panda_hand"].joint_effort_limit == 70.0


def test_v7_deep_lock_rule():
    # 깊이 조건 잠금. '직전 닫힘 ∧ 들림 ∧ 깊이 ≥ D ∧ 곧음 cos ≥ cos T' 일 때만 잠근다. 얕거나 비뚤면 잠그지 않아 다시 열 수 있고,
    # 잠긴 step (episode_length_buf)·그때 깊이·cos 를 남긴다 (리셋 때 −1·NaN). env 0 깊고 곧음, 1 얕음, 2 비뚤음, 3 안 들림, 4 늦게 닫음
    org = torch.tensor([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [6.0, 0.0, 1.0], [0.0, 3.0, 0.0], [3.0, 3.0, 0.0]])
    t = _hyst_term(5)
    t.cfg.lock_lift_height, t.cfg.lock_min_depth, t.cfg.lock_max_tilt_deg = 0.764, -0.015, 20.0
    pose = _grip_world(t, org)
    hand_z, depth, tilt = [0.95, 0.95, 0.95, 0.85, 0.95], [0.0, -0.030, 0.0, 0.0, 0.0], [0.0, 0.0, 30.0, 0.0, 0.0]

    def step(buf, a):
        t._env.episode_length_buf[:] = buf
        pose(hand_z, depth, tilt)
        t.process_actions(torch.tensor(a)[:, None])
        return t._closed.tolist(), t._locked.tolist()

    T, F = True, False
    assert step(0, [-2.0, -2.0, -2.0, -2.0, 2.0]) == ([T, T, T, T, F], [F] * 5)
    assert step(1, [5.0, 2.0, -2.0, -2.0, -2.0]) == ([T, F, T, T, T], [T, F, F, F, F])  # 0 만 잠겨 +5 무시, 1 은 얕아 다시 열림
    depth[1], tilt[2] = -0.010, 19.0  # 1 은 더 깊이 (−10 mm ≥ −15), 2 는 덜 비뚤게 (19° ≤ 20)
    assert step(2, [-2.0, -2.0, -2.0, 2.0, -2.0]) == ([T, T, T, F, T], [T, F, T, F, T])  # 1 은 직전 열림이라 아직, 3 은 안 들려 다시 열림
    assert step(3, [-2.0, -2.0, -2.0, -2.0, -2.0]) == ([T] * 5, [T, T, T, F, T])
    depth[0] = -0.05  # 잠긴 뒤 미끄러져도 진단은 잠근 순간 값 그대로
    step(4, [5.0, 5.0, 5.0, 5.0, 5.0])
    assert t._closed.tolist() == [T, T, T, F, T] and t._locked.tolist() == [T, T, T, F, T]
    assert t.lock_t.tolist() == [1, 3, 2, -1, 2]
    assert torch.allclose(t.lock_depth[[0, 1, 2, 4]], torch.tensor([0.0, -0.010, 0.0, 0.0]), atol=1e-5) and t.lock_depth[3].isnan()
    cos = t.lock_cos[[0, 1, 2, 4]]
    assert torch.allclose(cos, torch.tensor([1.0, 1.0, math.cos(math.radians(19.0)), 1.0]), atol=1e-5) and t.lock_cos[3].isnan()
    _, R_rel = mdp.hand_frame_cube(torch.zeros(2, 3), HAND_DOWN.repeat(2, 1), torch.zeros(2, 3), torch.stack([_cube_quat(0.0), _cube_quat(19.0)]))
    tilt_deg = mdp.in_hand_tilt_deg(R_rel)  # 보고용 각도와 잠금이 비교하는 cos 는 같은 양 (0° 근처는 acos 가 민감해 문턱은 cos 로 비교)
    assert torch.allclose(tilt_deg, torch.tensor([0.0, 19.0]), atol=0.05)
    assert torch.allclose(torch.cos(torch.deg2rad(tilt_deg)), mdp.in_hand_upright_cos(R_rel), atol=1e-6)
    t.reset(torch.tensor([2]))
    assert t._locked.tolist() == [T, T, F, F, T] and t.lock_t.tolist() == [1, 3, -1, -1, 2] and t.lock_depth[2].isnan() and t.lock_cos[2].isnan()
    t.reset(None)
    assert t.lock_t.tolist() == [-1] * 5 and t.lock_depth.isnan().all() and t.lock_cos.isnan().all() and not t._locked.any()

    # 같은 순서에서 깊이·기울기 조건이 없으면 (v6·v6r) 얕은 1·비뚠 2 도 step 1 에 잠긴다
    t0 = _hyst_term(5)
    t0.cfg.lock_lift_height = 0.764
    pose0 = _grip_world(t0, org)
    for buf, a in ((0, [-2.0, -2.0, -2.0, -2.0, 2.0]), (1, [5.0, 2.0, -2.0, -2.0, -2.0])):
        t0._env.episode_length_buf[:] = buf
        pose0(hand_z, [0.0, -0.030, 0.0, 0.0, 0.0], [0.0, 0.0, 30.0, 0.0, 0.0])
        t0.process_actions(torch.tensor(a)[:, None])
    assert t0._locked.tolist() == [T, T, T, F, F] and t0._closed.tolist() == [T, T, T, T, T] and t0.lock_t.tolist() == [1, 1, 1, -1, -1]


def test_v7_lock_reads_same_tcp_as_ee_frame():
    # 잠금이 재는 깊이의 손끝 (tcp_offset) 은 env ee_frame offset·rollout grip_depth 와 같은 값이고, 손 링크도 같다
    ee = ec.RidgebackLiftSceneCfg(num_envs=1, env_spacing=3.0).ee_frame.target_frames[0]
    g = ec.RidgebackLiftMarkerV6rEnvCfg().actions.gripper_action
    assert g.tcp_offset == ee.offset.pos[2] == TCP and ee.prim_path.endswith("/" + g.hand_body) and g.hand_body == "panda_hand"
    assert g.lock_min_depth is None and g.lock_max_tilt_deg is None  # v6r 까지는 깊이·기울기를 보지 않는다

V_LIM = torch.tensor([2.175] * 4 + [2.61] * 3)  # [rad/s] Franka 팔 관절 속도 한계
Q_LO = torch.tensor([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])  # [rad] Franka 팔 관절 한계
Q_HI = torch.tensor([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])


def _stop_distance(v0, a, dt):
    """독립 기준. 이번 step 에 속도 v0 로 가고 다음부터 a 씩 줄여 멈출 때까지 가는 거리 (단순 반복)."""
    d, v = 0.0, v0
    while v > 1e-12:
        d += v * dt
        v -= a
    return d


def test_v7_accel_limit_step_rule():
    # 가속 한계 목표 한 step. 학습 (dt 0.02)·장면 앱 (1/60) 정책 주기에서 멈춘 채 출발하면 명령을 지나치지 않고, 속도 변화 ≤ a·속도 ≤ v_lim,
    # 명령에 v = 0 으로 서고 그 뒤 그대로다. 감속 곡선은 '그 속도에서 a 씩 줄여 정확히 그 거리에 선다' (독립 기준과 비교)
    gen = torch.Generator().manual_seed(0)
    n = 256
    for dt in (0.02, 1.0 / 60.0):
        for A in (30.0, 50.0, 100.0):
            a = A * dt
            p = Q_LO + (Q_HI - Q_LO) * torch.rand(n, 7, generator=gen)
            cmd = Q_LO + (Q_HI - Q_LO) * torch.rand(n, 7, generator=gen)
            v, side = torch.zeros(n, 7), torch.sign(cmd - p)
            for _ in range(int(4.0 / dt)):
                p2, v2 = mdp.accel_limited_step(p, v, cmd, A, V_LIM, Q_LO, Q_HI, dt)
                assert ((v2 - v).abs() <= a + 1e-5).all() and (v2.abs() <= V_LIM + 1e-6).all()
                assert ((cmd - p2) * side >= -1e-6).all()  # 지나치지 않음
                p, v = p2, v2
            assert torch.allclose(p, cmd, atol=1e-5) and torch.allclose(v, torch.zeros_like(v), atol=1e-4), (dt, A)
            p2, v2 = mdp.accel_limited_step(cmd, torch.zeros(n, 7), cmd, A, V_LIM, Q_LO, Q_HI, dt)
            assert torch.equal(p2, cmd) and torch.equal(v2, torch.zeros(n, 7))  # 고정점
            for d in (0.0, 0.0003, 0.004, 0.02, 0.0371, 0.1, 0.25, 1.3):  # 감속 곡선 = 정확히 d 에 서는 최대 속도
                vb = float(mdp.stop_speed(torch.tensor([d]), a, dt)[0])
                assert abs(_stop_distance(vb, a, dt) - d) < 1e-6 * max(1.0, d), (dt, A, d)
                assert d == 0.0 or _stop_distance(vb + 0.01 * a, a, dt) > d + 1e-7  # 조금만 더 빨라도 지나친다


def test_v7_accel_limit_reverse_windup_inf():
    dt, A = 0.02, 50.0
    a = A * dt
    one = lambda x: torch.full((1, 7), float(x))  # noqa: E731
    # 반전. 앞으로 최고 속도로 가다가 명령이 뒤로 바뀌면 a 씩만 줄여 돌아서고, 돌아선 뒤 다시 지나치지 않는다 (속도 부호 바뀜 1번)
    p, v, cmd = one(0.0), V_LIM[None].clone(), one(-1.0)
    flips = torch.zeros(1, 7)
    for _ in range(300):
        p2, v2 = mdp.accel_limited_step(p, v, cmd, A, V_LIM, Q_LO, Q_HI, dt)
        assert ((v2 - v).abs() <= a + 1e-5).all()
        flips += (torch.sign(v2) * torch.sign(v) < 0).float()
        p, v = p2, v2
    assert (flips <= 1).all() and torch.allclose(p, torch.minimum(torch.maximum(cmd, Q_LO), Q_HI), atol=1e-5)
    # windup. 명령이 관절 한계 밖 (READY ± 5 rad 자르기 범위) 에 오래 있어도 내부 목표는 한계에 서 있고, 명령이 돌아오면 바로 돌아선다
    p, v = (Q_LO + Q_HI)[None] / 2, torch.zeros(1, 7)
    for _ in range(400):
        p, v = mdp.accel_limited_step(p, v, Q_HI[None] + 5.0, A, V_LIM, Q_LO, Q_HI, dt)
        assert (p <= Q_HI + 1e-6).all()
    assert torch.allclose(p, Q_HI[None], atol=1e-5)
    p2, v2 = mdp.accel_limited_step(p, v, Q_HI[None] - 0.5, A, V_LIM, Q_LO, Q_HI, dt)
    assert (p2 < p).all() and torch.allclose(v2, torch.full((1, 7), -a), atol=1e-5)
    # inf (진단). 속도 한계·관절 한계만. 가까우면 한 step 에 닿고, 멀면 v_lim·dt 씩 (한계 밖 명령은 한계 쪽으로)
    mid = (Q_LO + Q_HI)[None] / 2
    p2, v2 = mdp.accel_limited_step(mid, one(0.0), mid + 0.01, math.inf, V_LIM, Q_LO, Q_HI, dt)
    assert torch.allclose(p2, mid + 0.01) and torch.allclose(v2, one(0.5))
    p2, v2 = mdp.accel_limited_step(mid, one(0.0), Q_HI[None] + 5.0, math.inf, V_LIM, Q_LO, Q_HI, dt)
    assert torch.allclose(v2, V_LIM[None]) and torch.allclose(p2, mid + V_LIM[None] * dt)


def test_v7_accel_limited_action_term():
    # 실제 process_actions·reset. 행동 → READY + 0.5·행동 까지는 JointPositionAction 그대로, 보내는 목표는 제한값.
    # 리셋된 env 만 다음 step 에 그때 관절 위치·속도 0 에서 다시 출발한다
    n = 2
    ready = torch.tensor([0.0, -0.569, 0.0, -2.81, 0.0, 3.037, 0.741])
    t = mdp.AccelLimitedJointPositionAction.__new__(mdp.AccelLimitedJointPositionAction)
    t.cfg = SimpleNamespace(clip=None, acc_limit=50.0)
    t._raw_actions, t._scale, t._offset = torch.zeros(n, 7), 0.5, ready.repeat(n, 1)
    t._joint_ids = torch.arange(3, 10)  # 앞 3 개는 차체 가상 관절 자리, 뒤 2 개는 손가락 자리
    q = torch.zeros(n, 12)
    q[:, 3:10] = ready
    t._asset = SimpleNamespace(data=SimpleNamespace(joint_pos=SimpleNamespace(torch=q)))
    t.dt, t.v_lim, t.q_lo, t.q_hi = 0.02, V_LIM.repeat(n, 1), Q_LO.repeat(n, 1), Q_HI.repeat(n, 1)
    t.p, t.v, t._fresh = torch.zeros(n, 7), torch.zeros(n, 7), torch.ones(n, dtype=torch.bool)
    act = torch.full((n, 7), 4.0)  # 목표 READY + 2 rad (관절 6 은 한계 3.7525 로 잘림, 모두 0.7 rad 이상 앞)
    t.process_actions(act)
    assert torch.allclose(t.processed_actions, ready + 1.0 * 0.02) and torch.allclose(t.v, torch.ones(n, 7))  # a = 50·0.02 = 1 rad/s
    assert t.processed_actions.data_ptr() != t.p.data_ptr()  # 보낸 목표는 다음 step 의 제자리 갱신에 안 바뀐다
    sent = t.processed_actions.clone()
    t.process_actions(act)
    assert torch.allclose(t.processed_actions, ready + 0.06) and torch.allclose(t.v, torch.full((n, 7), 2.0))
    q[1, 3:10] = ready - 0.3  # env 1 리셋 (새 자세)
    t.reset(torch.tensor([1]))
    assert t._raw_actions[1].abs().sum() == 0 and t._fresh.tolist() == [False, True] and torch.equal(sent, ready.repeat(n, 1) + 0.02)
    t.process_actions(act)
    assert torch.allclose(t.v[0], torch.minimum(torch.full((7,), 3.0), V_LIM)) and torch.allclose(t.v[1], torch.ones(7))
    assert torch.allclose(t.processed_actions[0], ready + 0.06 + 0.02 * t.v[0]) and torch.allclose(t.processed_actions[1], ready - 0.3 + 0.02)
    t.reset(None)
    assert t._fresh.all() and t._raw_actions.abs().sum() == 0


def test_v7_accel_limited_arm_cfg_keeps_targets():
    # eval 덮어쓰기·v7 과제가 쓰는 변환은 관절·scale·offset·자르기를 그대로 두고 가속 한계만 더한다
    from dataclasses import fields

    old = ec.RidgebackLiftMarkerV6rEnvCfg().actions.arm_action
    new = mdp.accel_limited_arm_cfg(old, 50.0)
    assert new.class_type is mdp.AccelLimitedJointPositionAction and new.acc_limit == 50.0
    assert all(getattr(new, f.name) == getattr(old, f.name) for f in fields(old) if f.name != "class_type")
    assert new.clip == ec.ARM_TARGET_CLIP and new.scale == ec.ARM_SCALE and new.use_default_offset
    assert old.class_type is not mdp.AccelLimitedJointPositionAction and not hasattr(old, "acc_limit")
    inf = mdp.accel_limited_arm_cfg(new, math.inf)
    assert inf.acc_limit == math.inf and inf.clip == new.clip and new.acc_limit == 50.0


def test_v8_cfg():
    # v8 = v4b 마커 과제 + v5 손 (70 N, 히스테리시스 ±1) + 넘겨받기 상수. 팔은 일반 관절 위치 (가속 한계는 core 안), 그리퍼는 안 잠근다.
    # 관측·보상은 v4b 그대로고, v4b 는 바뀌지 않는다 (넘겨받기 상수도 없다)
    from dataclasses import fields

    m8, m4b = ec.RidgebackLiftMarkerV8EnvCfg(), ec.RidgebackLiftMarkerV4bEnvCfg()
    assert (ec.HANDOFF_RADIUS_V8, ec.HANDOFF_VARIANT_V8) == (0.20, "a")  # 탐침 P1 r* 20 cm, P2·v8.1 문 규칙 V-a (context-notes 12-09)
    assert m8.handoff_radius == ec.HANDOFF_RADIUS_V8 and m8.handoff_variant == ec.HANDOFF_VARIANT_V8
    assert not hasattr(m4b, "handoff_radius") and not hasattr(m4b, "handoff_variant")
    g8, g4b = m8.actions.gripper_action, m4b.actions.gripper_action
    assert type(g8) is type(g4b) is mdp.HysteresisBinaryJointPositionActionCfg and g8.threshold == g4b.threshold == ec.GRIP_HYST
    assert g8.lock_lift_height is None and g8.lock_min_depth is None and g8.lock_max_tilt_deg is None and g8.open_threshold is None
    assert g8.open_command_expr == g4b.open_command_expr and g8.close_command_expr == g4b.close_command_expr
    a8, a4b = m8.actions.arm_action, m4b.actions.arm_action
    assert a8.class_type == a4b.class_type and a8.class_type is not mdp.AccelLimitedJointPositionAction  # class_type 은 지연 import 라 is 로 못 비교한다
    assert all(getattr(a8, f.name) == getattr(a4b, f.name) for f in fields(a4b))
    assert m8.scene.robot.actuators["panda_hand"].joint_effort_limit == 70.0
    assert m4b.scene.robot.actuators["panda_hand"].joint_effort_limit != 70.0  # use_v5_hand 는 새 dict 로 바꾼다
    for name in ("joint_pos", "joint_vel", "object", "target", "actions"):
        t8, t4b = getattr(m8.observations.policy, name), getattr(m4b.observations.policy, name)
        assert t8.func is t4b.func and t8.params == t4b.params and t8.clip == t4b.clip
    for f in fields(m4b.rewards):
        r8, r4b = getattr(m8.rewards, f.name), getattr(m4b.rewards, f.name)
        assert (r8 is None) == (r4b is None) and (r8 is None or (r8.func is r4b.func and r8.weight == r4b.weight and r8.params == r4b.params))


def test_v8_core_constants_match_env():
    # numpy core (handoff.py, Isaac 없이 장면 앱과 같이 쓴다) 가 손에 적은 상수가 v8 과제 값과 같다
    import numpy as np

    from franka_mm.tasks.lift_ridgeback import handoff as ho

    m8 = ec.RidgebackLiftMarkerV8EnvCfg()
    jp = ec.READY_STATE.joint_pos
    assert np.array_equal(ho.DEFAULT_ARM, np.array([jp[f"panda_joint{i}"] for i in range(1, 8)]))
    assert ho.FINGER_OPEN == jp["panda_finger_joint.*"] == m8.actions.gripper_action.open_command_expr["panda_finger_.*"]
    assert math.isclose(ho.Z_REST, ec.REST_Z_LINK0, abs_tol=1e-12)
    ee = m8.scene.ee_frame.target_frames[0]
    assert ho.TCP_D == ee.offset.pos[2] == m8.actions.gripper_action.tcp_offset and ee.prim_path.endswith("/panda_hand")
    assert ho.ACTION_SCALE == ec.ARM_SCALE == m8.actions.arm_action.scale and m8.actions.arm_action.use_default_offset
    assert ho.CLIP_ACTIONS == ec.WRAPPER_CLIP and m8.observations.policy.actions.clip == (-ec.WRAPPER_CLIP, ec.WRAPPER_CLIP)
    assert m8.actions.arm_action.clip == ec.ARM_TARGET_CLIP  # 팔 목표 READY ± CLIP·SCALE (core 출력 ±10 과 같은 물리 범위)
    assert math.isclose(m8.sim.dt * m8.decimation, ho.HandoffCfg().dt) and ho.HandoffCfg().dt == 0.02
    assert np.allclose(ho.V_LIM, V_LIM.numpy(), atol=1e-6)
    from isaaclab.managers import ObservationTermCfg

    order = [k for k, v in m8.observations.policy.__dict__.items() if isinstance(v, ObservationTermCfg)]  # 관측 관리자가 잇는 순서
    assert order == ["joint_pos", "joint_vel", "object", "target", "actions"]  # core 의 OBS_* 슬라이스 (q 9, qd 9, 큐브 5, 목표 3, 행동 8)
    assert (ho.OBS_Q, ho.OBS_F, ho.OBS_CUBE, ho.OBS_YAW, ho.OBS_GOAL) == (slice(0, 7), slice(7, 9), slice(18, 21), slice(21, 23), slice(23, 26))


def test_v8_handoff_policy_adapter():
    # torch 어댑터 (scripts/handoff_policy.py). 과제 상수·덮어쓰기 규칙, 출력 = numpy core 출력, reset(dones) 는 그 env 만, 진단 열
    import os
    import sys

    import numpy as np

    from franka_mm.tasks.lift_ridgeback import handoff as ho

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
    import handoff_policy as hpol

    m8, m4b = ec.RidgebackLiftMarkerV8EnvCfg(), ec.RidgebackLiftMarkerV4bEnvCfg()
    c = hpol.handoff_cfg(m8, 0.02)
    assert (c.radius, c.variant, c.dt) == (ec.HANDOFF_RADIUS_V8, ec.HANDOFF_VARIANT_V8, 0.02) and hpol.handoff_cfg(m4b, 0.02) is None
    c = hpol.handoff_cfg(m8, 1.0 / 60.0, radius=9.9, variant="b")
    assert (c.radius, c.variant, c.dt) == (9.9, "b", 1.0 / 60.0)
    assert hpol.handoff_cfg(m4b, 0.02, radius=0.12, variant="a").radius == 0.12
    for kw in ({"radius": 0.12}, {"variant": "b"}):
        try:
            hpol.handoff_cfg(m4b, 0.02, **kw)
            raise AssertionError(kw)
        except ValueError:
            pass

    n = 3
    raw = torch.zeros(n, 8)
    raw[:, :7] = 1.5
    raw[:, 7] = -3.0  # 정책은 닫으려 한다 (APPROACH 는 +2 로 열어 둔다)
    pol = lambda obs: raw.clone()  # noqa: E731
    assert hpol.wrap(pol, m4b, n, "cpu", 0.02) is pol
    hp = hpol.wrap(pol, m8, n, "cpu", 0.02)
    assert isinstance(hp, hpol.HandoffPolicy)
    ref = ho.Handoff(n, hp.cfg)
    obs = torch.zeros(n, 34)
    obs[:, 18:21] = torch.tensor([[0.55, 0.12, ho.Z_REST], [1.6, 0.0, ho.Z_REST], [0.5, -0.1, ho.Z_REST]])  # env 1 은 IK 로 못 닿는다
    obs[:, 22] = 1.0  # sin 4ψ = 0, cos 4ψ = 1
    obs[:, 23:26] = torch.tensor([0.5, 0.0, 0.70])
    hp.reset()
    a = hp(obs)
    want = ref(obs.double().numpy(), raw.double().numpy())
    assert a.dtype == raw.dtype and np.allclose(a.numpy(), want, atol=1e-6) and torch.equal(hp.raw, raw)
    assert isinstance(hp.act, np.ndarray) and hp.act.dtype == np.float64 and np.array_equal(hp.act, want)  # golden 이 기록하는 core 출력
    assert (a[:, 7] == 2.0).all() and (hp.phase == ho.APPROACH).all()
    for _ in range(59):  # 1.0 s 뒤 넘겨받는다 (관측이 그대로라 손끝이 안 닿는다). env 1 은 IK 가 안 풀려 정책 그대로
        a = hp(obs)
        want = ref(obs.double().numpy(), raw.double().numpy())
        assert np.allclose(a.numpy(), want, atol=1e-6)
    ph = hp.phase.tolist()
    assert ph[1] == ho.FALLBACK and ph[0] not in ho.POLICY_PHASES and ph[2] not in ho.POLICY_PHASES
    assert a[1, 7] == -3.0 and a[0, 7] == 2.0
    d = hp.diag()
    assert tuple(d) == hpol.DIAG_COLS and all(v.dtype == torch.float32 and v.shape == (n,) for v in d.values())
    assert d["ik_fail"].tolist() == [0.0, 1.0, 0.0] and d["attempts"][0] == 1.0 and abs(float(d["handoff_t"][0]) - 1.0) < 0.03
    hp.reset(torch.tensor([False, True, False]))  # env 1 만 다음 호출에서 처음부터
    hp(obs)
    ph2 = hp.phase.tolist()
    assert ph2[1] == ho.APPROACH and ph2[0] not in ho.POLICY_PHASES and ph2[2] not in ho.POLICY_PHASES
    d2 = hp.diag()
    assert d2["ik_fail"].tolist() == [0.0, 0.0, 0.0] and d2["handoff_t"][1] == -1.0 and d2["handoff_t"][0] == d["handoff_t"][0]


def test_registered():
    import gymnasium as gym

    import franka_mm.tasks  # noqa: F401

    for v, cfg, runner in (("v2", "RidgebackLiftMarkerV2EnvCfg", "RidgebackLiftV2PPORunnerCfg"),
                           ("v2b", "RidgebackLiftMarkerV2bEnvCfg", "RidgebackLiftV2bPPORunnerCfg"),
                           ("v2c", "RidgebackLiftMarkerV2cEnvCfg", "RidgebackLiftV2cPPORunnerCfg"),
                           ("v3", "RidgebackLiftMarkerV3EnvCfg", "RidgebackLiftV3PPORunnerCfg"),
                           ("v4", "RidgebackLiftMarkerV4EnvCfg", "RidgebackLiftV4PPORunnerCfg"),
                           ("v4b", "RidgebackLiftMarkerV4bEnvCfg", "RidgebackLiftV4bPPORunnerCfg"),
                           ("v4c", "RidgebackLiftMarkerV4cEnvCfg", "RidgebackLiftV4cPPORunnerCfg"),
                           ("v4d", "RidgebackLiftMarkerV4dEnvCfg", "RidgebackLiftV4dPPORunnerCfg"),
                           ("v5a", "RidgebackLiftMarkerV5aEnvCfg", "RidgebackLiftV5aPPORunnerCfg"),
                           ("v5", "RidgebackLiftMarkerV5EnvCfg", "RidgebackLiftV5PPORunnerCfg"),
                           ("v5L", "RidgebackLiftMarkerV5LatchEnvCfg", "RidgebackLiftV5PPORunnerCfg"),
                           ("v6", "RidgebackLiftMarkerV6EnvCfg", "RidgebackLiftV6PPORunnerCfg"),
                           ("v6r", "RidgebackLiftMarkerV6rEnvCfg", "RidgebackLiftV6PPORunnerCfg"),
                           ("v7", "RidgebackLiftMarkerV7EnvCfg", "RidgebackLiftV6PPORunnerCfg"),
                           ("v8", "RidgebackLiftMarkerV8EnvCfg", "RidgebackLiftV4bPPORunnerCfg")):
        spec = gym.spec(f"FrankaMM-Lift-Ridgeback-Marker-{v}")
        assert spec.kwargs["env_cfg_entry_point"].endswith(f"env_cfg:{cfg}")
        assert spec.kwargs["rsl_rl_cfg_entry_point"].endswith(f":{runner}")
    assert gym.spec("FrankaMM-Lift-Ridgeback-Marker-v4L").kwargs["env_cfg_entry_point"].endswith("RidgebackLiftMarkerV4LatchEnvCfg")
    spec = gym.spec("FrankaMM-Lift-Ridgeback-GT-v4")
    assert spec.kwargs["env_cfg_entry_point"].endswith("env_cfg:RidgebackLiftV4EnvCfg")
    spec = gym.spec("FrankaMM-Lift-Ridgeback-GT-v5")
    assert spec.kwargs["env_cfg_entry_point"].endswith("env_cfg:RidgebackLiftV5EnvCfg")
    assert spec.kwargs["rsl_rl_cfg_entry_point"].endswith(":RidgebackLiftV5aPPORunnerCfg")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
