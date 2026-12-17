# Isaac Lab 밖 (Isaac 장면 앱) 에서 들기 정책을 돌리기 위한 기준값을 남기는 스크립트. 정책 가중치 (numpy), 1 env rollout 의 원래 상태·관측·행동, 무작위 관측의 rsl_rl 추론값
# 실행 (IsaacLab 폴더에서): ./isaaclab.sh -p ../franka_mm_lab/scripts/export_golden.py --checkpoint <model.pt> --out <golden.npz> --policy_out <policy.npz> [--device cpu]
import argparse
import dataclasses
import importlib.metadata as metadata
import json
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="FrankaMM-Lift-Ridgeback-Marker-v0")
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--seed", type=int, default=7)
parser.add_argument("--out", required=True, help="rollout 기준값 npz")
parser.add_argument("--policy_out", required=True, help="정책 가중치 npz (mlp.* 만)")
parser.add_argument("--random_obs", type=int, default=1000)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
for p in (args.out, args.policy_out):
    os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import franka_mm  # noqa: E402, F401
import handoff_policy as hpol  # noqa: E402
import rb_rollout as rb  # noqa: E402
from franka_mm.mdp import object_position_perceived  # noqa: E402
from franka_mm.tasks.lift_ridgeback.env_cfg import CUBE_HALF, TABLE_TOP  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa: E402
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg  # noqa: E402

device = args.device if args.device else "cuda:0"
env_cfg = parse_env_cfg(args.task, device=device, num_envs=1)
env_cfg.seed = args.seed
agent_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))
agent_cfg.device = device
env = RslRlVecEnvWrapper(gym.make(args.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
uw = env.unwrapped
runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=device)
runner.load(args.checkpoint)
policy = runner.get_inference_policy(device=device)
# 넘겨받기 (v8). 과제에 handoff 상수가 있으면 정책을 core 로 감싸 env 에 core 출력을 보낸다 (eval·영상과 같음). core 상수 전체를 JSON 으로
# 정책 npz·golden 에 적는다 (장면 앱 MLPPolicy 가 같은 상수로 core 를 만들고, K0 가 golden 의 core 출력·단계를 다시 돈다)
hp = hpol.wrap(policy, env_cfg, 1, device, uw.step_dt)
HANDOFF = json.dumps(dataclasses.asdict(hp.cfg), sort_keys=True) if isinstance(hp, hpol.HandoffPolicy) else None

# 자르기. v3 이후 러너는 clip_actions=None 이고 env 안에서 같은 ±10 물리 목표로 자른다 (env_cfg.use_env_clip) → 장면 앱 규칙은 ±10
CLIP = float(agent_cfg.clip_actions) if agent_cfg.clip_actions is not None else 10.0
# 그리퍼 규칙. 히스테리시스 항 (v4b 이후) 이면 문턱을 정책 npz 와 golden 에 적는다 (장면 앱 MLPPolicy 가 설정과 맞춰 본다)
grip_term = uw.action_manager.get_term("gripper_action")
GRIP_TH = getattr(grip_term.cfg, "threshold", None)
# 들린 뒤 잠금 (v6). 학습 문턱 (env 원점 z) 을 쉬는 큐브 중심 위 여유 [m] 로 적는다 (장면 앱은 지금 탁자 높이 + 반변 + 이 값과 비교)
LOCK_H = getattr(grip_term.cfg, "lock_lift_height", None)
LIFT_LOCK = None if LOCK_H is None else round(float(LOCK_H) - (TABLE_TOP + CUBE_HALF), 6)
# 게인. 장면 앱은 정책 npz 의 손가락 게인 (강성, 감쇠, effort) 으로 쥔다 (v5 부터 과제마다 손가락 effort 가 다르다). sim 에 실제로 들어간 값을 적는다
_robot = uw.scene["robot"]
_ids = _robot.find_joints(["panda_joint.*", "panda_finger_joint.*"])[0]  # 팔 7 + 손가락 2 (golden joint_names 순서)
SIM_GAINS = np.stack([g.torch[0, _ids].cpu().numpy().astype(np.float64)
                      for g in (_robot.data.joint_stiffness, _robot.data.joint_damping, _robot.data.joint_effort_limits)])  # [3, 9]
assert len(_ids) == 9 and np.allclose(SIM_GAINS[:, 7], SIM_GAINS[:, 8]), SIM_GAINS
# 깊이 조건 잠금·팔 가속 한계 (v7). 장면 앱은 정책 npz 의 같은 상수로 잠그고 팔 목표를 제한한다 (K0 가 golden 과 맞춰 본다)
LOCK_D = getattr(grip_term.cfg, "lock_min_depth", None)  # [m]
LOCK_T = getattr(grip_term.cfg, "lock_max_tilt_deg", None)  # [deg]
TCP = getattr(grip_term.cfg, "tcp_offset", None)  # [m]
arm_term = uw.action_manager.get_term("arm_action")
ACC = getattr(arm_term.cfg, "acc_limit", None)  # [rad/s²]
LIMITS = {} if ACC is None else {"arm_acc_limit": np.array(float(ACC)), "arm_vel_limit": arm_term.v_lim[0].cpu().numpy().astype(np.float64),
                                 "arm_pos_limits": torch.stack([arm_term.q_lo[0], arm_term.q_hi[0]], 1).cpu().numpy().astype(np.float64)}
LOCKS = {k: np.array(float(v)) for k, v in (("gripper_lock_depth", LOCK_D), ("gripper_lock_tilt", LOCK_T)) if v is not None}

# 정책 가중치. 결정적 행동은 actor MLP 의 평균 출력이다 (분포 std 는 쓰지 않는다)
ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
weights = {k.replace(".", "_"): v.numpy() for k, v in ck["actor_state_dict"].items() if k.startswith("mlp.")}
np.savez(args.policy_out, **weights, **({"gripper_hysteresis": np.array(float(GRIP_TH))} if GRIP_TH is not None else {}),
         **({"gripper_lift_lock": np.array(LIFT_LOCK)} if LIFT_LOCK is not None else {}), finger_gains=SIM_GAINS[:, 7], **LOCKS, **LIMITS,
         **({"handoff_cfg": np.array(HANDOFF)} if HANDOFF else {}))
print("GOLDEN policy", {k: v.shape for k, v in weights.items()}, "finger_gains (k, d, effort)", SIM_GAINS[:, 7].tolist(),
      "gripper_lift_lock", LIFT_LOCK, "lock depth/tilt", LOCK_D, LOCK_T, "arm_acc_limit", ACC, "handoff", HANDOFF)

# 물체 관측을 정답 TF 로 바꾼다 (장면 앱의 정답 모드와 같은 정의)
tc = rb.term_cfg_of(uw)
tc.params = {"yaw": tc.params["yaw"], "robot_cfg": tc.params["robot_cfg"], "source": "gt", "error": None}
tc.func = object_position_perceived(tc, uw)
with torch.inference_mode():
    uw.reset(seed=args.seed)
robot, cube = uw.scene["robot"], uw.scene["object"]
goal_term = uw.command_manager.get_term("object_goal")
link0 = robot.find_bodies("panda_link0")[0][0]
base = robot.find_bodies("base_link")[0][0]
hand = robot.find_bodies("panda_hand")[0][0]


def _np(x, *idx):
    """ProxyArray 든 텐서든 numpy 사본으로."""
    x = x.torch if hasattr(x, "torch") else x
    return x[(0, *idx)].detach().cpu().numpy().copy()


def snapshot():
    d = robot.data
    return {
        "joint_pos": _np(d.joint_pos), "joint_vel": _np(d.joint_vel), "default_joint_pos": _np(d.default_joint_pos),
        "link0_pos": _np(d.body_pos_w, link0), "link0_quat_xyzw": _np(d.body_quat_w, link0),
        "base_pos": _np(d.body_pos_w, base), "base_quat_xyzw": _np(d.body_quat_w, base),
        "obj_pos": _np(cube.data.root_pos_w), "obj_quat_xyzw": _np(cube.data.root_quat_w),
        "hand_pos": _np(d.body_pos_w, hand), "hand_quat_xyzw": _np(d.body_quat_w, hand),  # 깊이 조건 잠금의 쥐기 깊이·곧음
        "goal_w": _np(goal_term.goal_w), "last_action": np.clip(_np(uw.action_manager.action), -CLIP, CLIP),  # 관측 last_action 과 같게
    }


rec = {k: [] for k in ("obs", "action_raw", "action_clipped", "finger_target", "arm_target")}
if ACC is not None:
    rec["limiter_v"] = []
if hasattr(grip_term, "lock_t"):
    rec["grip_locked"], rec["grip_lock_t"] = [], []
if HANDOFF:  # action_raw = 정책 출력, action_clipped = env 에 보낸 core 출력 (자름), handoff_act = core 출력 float64, handoff_phase = 단계
    rec["handoff_act"], rec["handoff_phase"] = [], []
    hp.reset()  # 첫 호출의 관측 (리셋 자세) 에서 시작
states = []
obs = env.get_observations()
with torch.inference_mode():
    for t in range(int(uw.max_episode_length) - 1):
        states.append(snapshot())
        a = hp(obs) if HANDOFF else policy(obs)
        raw = hp.raw if HANDOFF else a
        rec["obs"].append(obs["policy"][0].cpu().numpy().copy())
        rec["action_raw"].append(raw[0].cpu().numpy().copy())
        rec["action_clipped"].append(a[0].clamp(-CLIP, CLIP).cpu().numpy().copy())
        if HANDOFF:
            rec["handoff_act"].append(hp.act[0].copy())
            rec["handoff_phase"].append(int(hp.core.phase[0]))
        obs, _, dones, _ = env.step(a)
        rec["finger_target"].append(_np(grip_term.processed_actions))  # 이 행동으로 그리퍼 항이 낸 손가락 목표
        rec["arm_target"].append(_np(arm_term.processed_actions))  # 이 행동으로 팔 항이 보낸 관절 목표 (v7 은 가속 한계 뒤)
        if "limiter_v" in rec:
            rec["limiter_v"].append(_np(arm_term.v))  # 제한기 목표 속도 (리셋해도 그대로, 다음 step 에 fresh 로 다시 채움)
        if "grip_locked" in rec:  # 끝난 step 은 자동 리셋으로 풀린 값이다 (K0 는 손가락 목표로 본다)
            rec["grip_locked"].append(_np(grip_term._locked))
            rec["grip_lock_t"].append(_np(grip_term.lock_t))
        if bool(dones[0]):
            break
    # 무작위 관측 (실제 관측의 평균·표준편차 규모로 뽑음) 의 rsl_rl 추론
    real = np.stack(rec["obs"])
    g = np.random.default_rng(0)
    rand = (real.mean(0) + real.std(0).clip(min=1e-3) * g.standard_normal((args.random_obs, real.shape[1]))).astype(np.float32)
    o = obs.clone()
    rand_out = []
    for i in range(args.random_obs):
        o["policy"] = torch.from_numpy(rand[i : i + 1]).to(device)
        rand_out.append(policy(o)[0].cpu().numpy().copy())
out = {k: np.stack(v) for k, v in rec.items()}
# 같은 가중치의 float64 추론 (원시 행동이 ±100 넘게 커져 float32 기준값은 1e-5 대 반올림을 품는다)
net = torch.nn.Sequential(*[m for i in range(4) for m in ([torch.nn.Linear(*weights[f"mlp_{2 * i}_weight"].shape[::-1])]
                                                          + ([torch.nn.ELU()] if i < 3 else []))]).double()
net.load_state_dict({k.replace("mlp.", ""): v.double() for k, v in ck["actor_state_dict"].items() if k.startswith("mlp.")})
with torch.no_grad():
    out["action_raw_f64"] = net(torch.from_numpy(out["obs"].astype(np.float64))).numpy()
    out["random_action_f64"] = net(torch.from_numpy(rand.astype(np.float64))).numpy()
for key in states[0]:
    out["state_" + key] = np.stack([s[key] for s in states])
out["random_obs"], out["random_action"] = rand, np.stack(rand_out)
out["joint_names"] = np.array(robot.joint_names)
out["body_names"] = np.array(robot.body_names)
out["obs_terms"] = np.array(uw.observation_manager.active_terms["policy"])
out["obs_dims"] = np.array([d[-1] for d in uw.observation_manager.group_obs_term_dim["policy"]])
out["clip_actions"] = np.array(CLIP)
out["gripper_hysteresis"] = np.array(float(GRIP_TH) if GRIP_TH is not None else np.nan)
out["gripper_lift_lock"] = np.array(LIFT_LOCK if LIFT_LOCK is not None else np.nan)  # 장면 앱 K0 가 finger_target 을 큐브 높이로 재현
out["sim_gains"] = SIM_GAINS  # [3, 9] 강성·감쇠·effort × 팔 7 + 손가락 2 (장면 앱 K0 가 정책 npz 손가락 게인과 맞춰 본다)
out["step_dt"] = np.array(uw.step_dt)
nan = np.array(np.nan)
out.update(gripper_lock_depth=LOCKS.get("gripper_lock_depth", nan), gripper_lock_tilt=LOCKS.get("gripper_lock_tilt", nan),
           tcp_offset=np.array(float(TCP)) if TCP is not None else nan, arm_acc_limit=LIMITS.get("arm_acc_limit", nan))
if ACC is not None:
    out.update(arm_vel_limit=LIMITS["arm_vel_limit"], arm_pos_limits=LIMITS["arm_pos_limits"])
if HANDOFF:
    out["handoff_cfg"] = np.array(HANDOFF)
np.savez(args.out, **out)
print("GOLDEN steps", len(states), "obs", out["obs"].shape, "terms", list(out["obs_terms"]), list(out["obs_dims"]))
print("GOLDEN joints", list(robot.joint_names))
print("GOLDEN out", args.out)
env.close()
app.close()
