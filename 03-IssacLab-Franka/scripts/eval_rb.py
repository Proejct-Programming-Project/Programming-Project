# Ridgeback 들기 정책을 인식 조건별로 env 마다 첫 에피소드씩 평가하는 스크립트. 조건마다 관측 항을 바꾸고 같은 seed 로 리셋해 짝 비교한다
# 실행 (IsaacLab 폴더에서): ./isaaclab.sh -p ../franka_mm_lab/scripts/eval_rb.py --checkpoint <model.pt> --seed 101 --csv '<dir>/x_s101_{cond}.csv'
import argparse
import importlib.metadata as metadata
import math
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="FrankaMM-Lift-Ridgeback-Marker-v0")
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--csv", required=True, help="env 별 결과 경로 ({cond} 를 넣는다)")
parser.add_argument("--conditions", choices=("main", "harsh", "p0"), default="main")
parser.add_argument("--heading_deg", type=float, default=None, help="정차 방향 범위 ±값 [deg] (기본은 학습과 같은 ±30)")
parser.add_argument("--sim_dt", type=float, default=None, help="물리 dt [s] (기본은 학습 0.01)")
parser.add_argument("--decimation", type=int, default=None, help="정책 한 번에 물리 step 수 (기본은 학습 2). 에피소드는 6 s 그대로")
parser.add_argument("--dist", choices=("train", "mission", "gap_low", "gap_high"), default="train",
                    help="배치 분포. mission 은 G2 시나리오 (방향 ±2°, 옆 ±0.03 m, 반경 0.45–0.55, 방위 ±15°), gap_* 는 틈 0–0.03 / 0.10–0.15 m")
parser.add_argument("--dump_traj", type=int, default=0,
                    help="0 보다 크면 처음 이만큼 step 의 정책 관측·출력을 CSV 옆 *_traj.npz 로 남긴다 (장면 앱 재생 비교, P1a)")
parser.add_argument("--finger_effort", type=float, default=None,
                    help="손가락 effort 한계 [N] (기본은 과제 설정, 원본 200). 강성·감쇠는 그대로 둔다 (v5 힘 탐침)")
parser.add_argument("--lift_lock", type=float, default=None,
                    help="들린 뒤 잠금 높이 [m] (물체 중심 z, env 원점 기준, 예 0.764). 잠금 그리퍼 (히스테리시스 항) 과제만 (v7 탐침)")
parser.add_argument("--lock_depth", type=float, default=None, help="깊이 조건 잠금의 최소 쥐기 깊이 [m] (v7 탐침)")
parser.add_argument("--lock_tilt", type=float, default=None, help="깊이 조건 잠금의 최대 손 안 기울기 [deg] (v7 탐침)")
parser.add_argument("--arm_acc_limit", type=float, default=None,
                    help="팔 관절 목표 가속 한계 [rad/s²] (inf 면 속도·관절 한계만, 진단). 팔 행동을 가속 한계 항으로 바꾼다 (v7 탐침)")
parser.add_argument("--handoff_r", type=float, default=None,
                    help="넘겨받기 반경 [m] (과제 값 덮어쓰기, v8 탐침). 9 처럼 크게 주면 첫 step 부터 정해진 동작 (정책 없음, P-ref)")
parser.add_argument("--handoff_variant", choices=("a", "b"), default=None, help="넘겨받기 변형 (과제 값 덮어쓰기, v8 탐침)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if "{cond}" not in args.csv:
    parser.error("--csv 에 {cond} 가 있어야 한다")
import os  # noqa: E402

os.makedirs(os.path.dirname(os.path.abspath(args.csv)), exist_ok=True)
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import franka_mm  # noqa: E402, F401
from franka_mm.tasks.lift_ridgeback import mdp as rb_mdp  # noqa: E402
import handoff_policy as hpol  # noqa: E402  (scripts 폴더가 sys.path[0])
import rb_conditions  # noqa: E402
import rb_rollout as rb  # noqa: E402
from franka_mm.tasks.lift_ridgeback.env_cfg import LIFT_MIN  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa: E402
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg  # noqa: E402

env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
env_cfg.seed = args.seed
if args.heading_deg is not None:
    h = math.radians(args.heading_deg)
    env_cfg.events.reset_stop_and_object.params["heading_range"] = (-h, h)
if args.sim_dt is not None:
    env_cfg.sim.dt = args.sim_dt
if args.decimation is not None:
    env_cfg.decimation = env_cfg.sim.render_interval = args.decimation
reset_p = env_cfg.events.reset_stop_and_object.params
if args.dist == "mission":
    reset_p.update(heading_range=(-math.radians(2.0), math.radians(2.0)), lateral_range=(-0.03, 0.03), radius_range=(0.45, 0.55),
                   bearing_range=(-math.radians(15.0), math.radians(15.0)))
elif args.dist == "gap_low":
    reset_p["gap_range"] = (0.0, 0.03)
elif args.dist == "gap_high":
    reset_p["gap_range"] = (0.10, 0.15)
if args.finger_effort is not None:  # 새 dict 로 바꿔 원본 RIDGEBACK_FRANKA_PANDA_CFG 는 건드리지 않는다
    acts = env_cfg.scene.robot.actuators
    env_cfg.scene.robot.actuators = {**acts, "panda_hand": acts["panda_hand"].replace(joint_effort_limit=args.finger_effort)}
lock_over = {k: v for k, v in (("lock_lift_height", args.lift_lock), ("lock_min_depth", args.lock_depth),
                                ("lock_max_tilt_deg", args.lock_tilt)) if v is not None}
if lock_over:
    if not hasattr(env_cfg.actions.gripper_action, "lock_lift_height"):
        parser.error(f"{args.task} 의 그리퍼는 잠금 그리퍼 (히스테리시스 항) 가 아니다")
    env_cfg.actions.gripper_action = env_cfg.actions.gripper_action.replace(**lock_over)
    if env_cfg.actions.gripper_action.lock_lift_height is None:
        parser.error("--lock_depth·--lock_tilt 는 잠금 높이 (과제 또는 --lift_lock) 가 있어야 한다")
if args.arm_acc_limit is not None:
    env_cfg.actions.arm_action = rb_mdp.accel_limited_arm_cfg(env_cfg.actions.arm_action, args.arm_acc_limit)
agent_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))
agent_cfg.device = args.device
env = RslRlVecEnvWrapper(gym.make(args.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
runner.load(args.checkpoint)
policy = runner.get_inference_policy(device=env.unwrapped.device)
policy = hpol.wrap(policy, env_cfg, env.unwrapped.num_envs, env.unwrapped.device, env.unwrapped.step_dt, args.handoff_r, args.handoff_variant)
if isinstance(policy, hpol.HandoffPolicy):  # video_jitter.sh 가 이 줄로 영상 띠를 쓴다
    print(f"HANDOFF r={policy.cfg.radius} variant={policy.cfg.variant} dt={policy.cfg.dt}")

tc = rb.term_cfg_of(env.unwrapped)
robot = env.unwrapped.scene["robot"]
fid = robot.find_joints("panda_finger_joint.*")[0]
print("FINGER sim effort=" + str(robot.data.joint_effort_limits.torch[0, fid].tolist()) + " stiffness="
      + str(robot.data.joint_stiffness.torch[0, fid].tolist()) + " damping=" + str(robot.data.joint_damping.torch[0, fid].tolist()))
g = env_cfg.actions.gripper_action
print(f"GRIP class={type(g).__name__} threshold={getattr(g, 'threshold', None)} lift_lock={getattr(g, 'lock_lift_height', None)}"
      f" lock_depth={getattr(g, 'lock_min_depth', None)} lock_tilt={getattr(g, 'lock_max_tilt_deg', None)}")
arm = env.unwrapped.action_manager.get_term("arm_action")
print(f"ARM class={type(arm).__name__} acc_limit={getattr(arm.cfg, 'acc_limit', None)}"
      + (f" dt={arm.dt} v_lim={arm.v_lim[0].tolist()} q_lo={arm.q_lo[0].tolist()} q_hi={arm.q_hi[0].tolist()}" if hasattr(arm, "v_lim") else ""))
lift = (LIFT_MIN, rb_conditions.LIFT_Z_FRAME)
rb.run_condition(env, policy, tc, {"source": "gt", "error": None}, args.seed, *lift)  # 예열 (버림)
first = None
print(f"EVAL checkpoint={args.checkpoint} seed={args.seed} heading_deg={args.heading_deg or 30.0} envs={args.num_envs} "
      f"device={args.device} dt={env_cfg.sim.dt} decimation={env_cfg.decimation} steps={int(env.unwrapped.max_episode_length)} dist={args.dist}")
for name, params in rb_conditions.conditions(args.conditions):
    t0 = time.time()
    res = rb.run_condition(env, policy, tc, params, args.seed, *lift, traj_steps=args.dump_traj)
    first = first or res
    print(rb.summary_line(name, res, first, time.time() - t0))
    rb.write_csv(args.csv.format(cond=name), res)
    if args.dump_traj:
        import numpy as np

        hand = ({"raw": res["traj_raw"].cpu().numpy(), "phase": res["traj_phase"].cpu().numpy().astype(np.int8),
                 "policy_phases": np.array(hpol.POLICY_PHASES, dtype=np.int8)} if "traj_raw" in res else {})
        np.savez(args.csv.format(cond=name).removesuffix(".csv") + "_traj.npz",
                 obs=res["traj_obs"].cpu().numpy(), act=res["traj_act"].cpu().numpy(), grip=res["traj_grip"].cpu().numpy(), **hand)

env.close()
app.close()
