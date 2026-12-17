# Ridgeback 들기 정책의 실패를 종류별로 나누는 진단 스크립트 (밀어 떨어뜨림, 들었다 떨어뜨림, 들었지만 목표 못 감, 못 잡음). 체크포인트 여러 개를 같은 seed 로 비교한다
# 실행 (IsaacLab 폴더에서): ./isaaclab.sh -p ../franka_mm_lab/scripts/diagnose_rb.py --ckpt s3_300=<model.pt> --ckpt s1_300=<model.pt> --out <json>
import argparse
import importlib.metadata as metadata
import json
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="FrankaMM-Lift-Ridgeback-GT-v0")
parser.add_argument("--ckpt", action="append", required=True, help="이름=체크포인트 경로 (여러 번)")
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--seed", type=int, default=101)
parser.add_argument("--out", required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import franka_mm  # noqa: E402, F401
import rb_rollout as rb  # noqa: E402
from franka_mm.tasks.lift_ridgeback.env_cfg import GRIPPER_CLOSED, LIFT_MIN, TABLE_TOP  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa: E402
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg  # noqa: E402

FAR = 0.05  # [m] 목표 못 감을 높이·옆으로 나누는 문턱 (성공 문턱 GOAL_TOL 과 같음)
RADIUS_BINS = ((0.38, 0.45), (0.45, 0.52), (0.52, 0.60))

env_cfg = parse_env_cfg(args.task, device="cuda:0", num_envs=args.num_envs)
env_cfg.seed = args.seed
agent_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))
env = RslRlVecEnvWrapper(gym.make(args.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
uw = env.unwrapped
dev, n = uw.device, uw.num_envs
robot, cube, ee = uw.scene["robot"], uw.scene["object"], uw.scene["ee_frame"]
goal_term = uw.command_manager.get_term("object_goal")
fingers = robot.find_joints("panda_finger_joint.*")[0]
org = uw.scene.env_origins
runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)


def diagnose(policy) -> dict:
    """막 리셋된 env 마다 첫 에피소드를 돌리며 큐브·손·목표를 따라가 실패 종류를 정한다."""
    alive = torch.ones(n, dtype=torch.bool, device=dev)
    success, up_ever, dropped_after_up = (torch.zeros_like(alive) for _ in range(3))
    push_max = torch.zeros(n, device=dev)  # 처음 들기 전 큐브가 옆으로 밀린 최대 거리
    z_max = torch.zeros(n, device=dev)
    goal_min = torch.full((n,), 9.9, device=dev)
    goal_dz, goal_dxy = torch.zeros(n, device=dev), torch.zeros(n, device=dev)  # 들린 채 목표에 가장 가까울 때
    reach_min = torch.full((n,), 9.9, device=dev)
    spawn = None
    obs = env.get_observations()
    with torch.inference_mode():
        for _ in range(int(uw.max_episode_length) - 1):
            obs, _, dones, _ = env.step(policy(obs))
            was_alive = alive.clone()
            alive &= ~dones.bool()  # 첫 에피소드 안의 종료는 모두 탁자 밖 떨어짐이다 (시간 초과 전까지만 돈다)
            dropped_after_up |= was_alive & ~alive & up_ever
            pos = cube.data.root_pos_w.torch - org
            if spawn is None:
                spawn = pos[:, :2].clone()
            closed = (robot.data.joint_pos.torch[:, fingers] < GRIPPER_CLOSED).all(dim=1)
            up = alive & (pos[:, 2] > LIFT_MIN) & closed
            push_max = torch.where(alive & ~up_ever, torch.maximum(push_max, (pos[:, :2] - spawn).norm(dim=1)), push_max)
            up_ever |= up
            z_max = torch.where(alive, torch.maximum(z_max, pos[:, 2] - TABLE_TOP), z_max)
            diff = cube.data.root_pos_w.torch - goal_term.goal_w
            d = diff.norm(dim=1)
            better = up & (d < goal_min)
            goal_min = torch.where(better, d, goal_min)
            goal_dz = torch.where(better, diff[:, 2], goal_dz)
            goal_dxy = torch.where(better, diff[:, :2].norm(dim=1), goal_dxy)
            success |= alive & (pos[:, 2] > LIFT_MIN) & (d < rb.GOAL_TOL)
            reach_min = torch.where(alive, torch.minimum(reach_min, (cube.data.root_pos_w.torch - ee.data.target_pos_w.torch[:, 0]).norm(dim=1)),
                                    reach_min)
    dropped = ~alive
    fail = ~success
    kinds = {
        "pushed_off": fail & dropped & ~dropped_after_up,
        "dropped_after_lift": fail & dropped_after_up,
        "lifted_goal_high": fail & ~dropped & up_ever & (goal_dz > FAR),
        "lifted_goal_low": fail & ~dropped & up_ever & (goal_dz < -FAR),
        "lifted_goal_side": fail & ~dropped & up_ever & (goal_dz.abs() <= FAR) & (goal_dxy > FAR),
        "lifted_goal_near": fail & ~dropped & up_ever & (goal_dz.abs() <= FAR) & (goal_dxy <= FAR),
        "no_lift_reached": fail & ~dropped & ~up_ever & (reach_min < 0.03),
        "no_lift_not_reached": fail & ~dropped & ~up_ever & (reach_min >= 0.03),
    }
    info = uw.event_manager.get_term_cfg("reset_stop_and_object").func.info
    radius = info[:, 2]
    out = {"success": float(success.float().mean()), "fail_n": int(fail.sum()),
           "kinds": {k: int(v.sum()) for k, v in kinds.items()},
           "push_max_median_failed_m": float(push_max[kinds["pushed_off"]].median()) if kinds["pushed_off"].any() else None,
           "z_max_median_dropped_after_lift_m": float(z_max[kinds["dropped_after_lift"]].median()) if kinds["dropped_after_lift"].any() else None,
           "goal_dz_median_lifted_fail_m": float(goal_dz[fail & ~dropped & up_ever].median()) if (fail & ~dropped & up_ever).any() else None,
           "goal_dxy_median_lifted_fail_m": float(goal_dxy[fail & ~dropped & up_ever].median()) if (fail & ~dropped & up_ever).any() else None,
           "success_by_radius": {f"[{lo},{hi})": float(success[(radius >= lo) & (radius < hi)].float().mean()) for lo, hi in RADIUS_BINS}}
    lifted_fail = fail & ~dropped & up_ever
    out["lifted_fail_by_radius"] = {f"[{lo},{hi})": int((lifted_fail & (radius >= lo) & (radius < hi)).sum()) for lo, hi in RADIUS_BINS}
    return out


report = {"task": args.task, "seed": args.seed, "num_envs": n, "checkpoints": {}}
for spec in args.ckpt:
    name, path = spec.split("=", 1)
    runner.load(path)
    policy = runner.get_inference_policy(device=dev)
    with torch.inference_mode():
        uw.reset(seed=args.seed)  # 체크포인트끼리 정차·물체·목표가 같다
    r = diagnose(policy)
    r["checkpoint"] = path
    report["checkpoints"][name] = r
    print(f"DIAG {name} success={100 * r['success']:.2f}% fail={r['fail_n']} " + " ".join(f"{k}={v}" for k, v in r["kinds"].items()), flush=True)
    print(f"DIAG {name} push_med={r['push_max_median_failed_m']} zmax_drop_med={r['z_max_median_dropped_after_lift_m']} "
          f"goal_dz_med={r['goal_dz_median_lifted_fail_m']} goal_dxy_med={r['goal_dxy_median_lifted_fail_m']} "
          f"by_radius={r['success_by_radius']} lifted_fail_by_radius={r['lifted_fail_by_radius']}", flush=True)
with open(args.out, "w") as f:
    json.dump(report, f, indent=1)
env.close()
app.close()
