# OMY Lift 환경에서 RL 없이 스크립트(상대 IK)로 위에서 집어 들기가 물리적으로 가능한지 확인하는 진단 스크립트
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Cyclo-Lift-Cube-OMY-IK-Rel-v0")
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--cube_x", type=float, default=None, help="큐브 고정 x (베이스 기준 m). 주면 무작위 배치를 y ±0.05 로 좁힌다")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import math  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import cyclo_lab  # noqa: E402, F401
import isaaclab.utils.math as mu  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

cfg = parse_env_cfg(args.task, device="cuda:0", num_envs=args.num_envs)
cfg.episode_length_s = 30.0  # 단계별 동작이 끝나기 전에 time_out 리셋되지 않도록
if args.cube_x is not None:
    cfg.scene.object.init_state.pos = (args.cube_x, 0.0, 0.055)
    cfg.events.reset_object_position.params["pose_range"] = {"x": (0.0, 0.0), "y": (-0.05, 0.05), "z": (0.0, 0.0)}
env = gym.make(args.task, cfg=cfg)
env.reset()
u = env.unwrapped
dev = u.device
robot, cube = u.scene["robot"], u.scene["object"]
link6 = robot.data.body_names.index("link6")
N = u.num_envs
offset = torch.tensor([0.0, -0.243, 0.0], device=dev).repeat(N, 1)  # ee_frame 과 같은 link6 기준 오프셋
ik_scale = 0.5  # ik_rel_env_cfg 의 scale

root_p, root_q = robot.data.root_pos_w.torch, robot.data.root_quat_w.torch
p6_0 = robot.data.body_pos_w.torch[:, link6]
q6_0 = robot.data.body_quat_w.torch[:, link6]
# 그리퍼(link6 의 -y 축)가 아래를 보도록 world y 축으로 +90° 회전한 목표 자세
rot_y = mu.quat_from_angle_axis(torch.full((N,), math.pi / 2, device=dev), torch.tensor([0.0, 1.0, 0.0], device=dev).repeat(N, 1))
q_des_w = mu.quat_mul(rot_y, q6_0)


def ee_and_link6():
    p6 = robot.data.body_pos_w.torch[:, link6]
    q6 = robot.data.body_quat_w.torch[:, link6]
    return p6 + mu.quat_apply(q6, offset), p6, q6


def step_towards(ee_target_w, grip, n):
    """link6 를 목표 자세로 돌리면서 ee 점을 ee_target_w 로 옮긴다 (base 프레임 상대 IK 명령)."""
    log = []
    for _ in range(n):
        ee, p6, q6 = ee_and_link6()
        p6_des = ee_target_w - mu.quat_apply(q_des_w, offset)
        dp_w = torch.clamp(2.0 * (p6_des - p6), -0.02, 0.02)
        dq_w = mu.quat_mul(q_des_w, mu.quat_conjugate(q6))
        drot_w = torch.clamp(mu.axis_angle_from_quat(dq_w), -0.1, 0.1)
        # world → robot base 프레임 (상대 IK 명령은 base 프레임)
        dp_b = mu.quat_apply(mu.quat_conjugate(root_q), dp_w)
        drot_b = mu.quat_apply(mu.quat_conjugate(root_q), drot_w)
        act = torch.cat([dp_b / ik_scale, drot_b / ik_scale, torch.full((N, 1), grip, device=dev)], dim=1)
        u.step(act)
        log.append((torch.norm(ee - cube.data.root_pos_w.torch, dim=1), ee[:, 2].clone()))
    return log


cube0 = cube.data.root_pos_w.torch.clone()
print("PICK cube_start_z:", [round(float(z), 3) for z in cube0[:, 2]])
# 배치 확인: env 원점, 로봇 베이스, 큐브, 각 링크의 env 원점 기준 위치 (env 0)
org = u.scene.env_origins[0]
print("PICK env0 origin:", [round(float(x), 3) for x in org])
print("PICK env0 robot_root(rel):", [round(float(x), 3) for x in (root_p[0] - org)])
print("PICK env0 cube(rel):", [round(float(x), 3) for x in (cube0[0] - org)])
for i, n in enumerate(robot.data.body_names):
    print(f"PICK env0 body {n}(rel):", [round(float(x), 3) for x in (robot.data.body_pos_w.torch[0, i] - org)])
print("PICK init_state robot pos cfg:", tuple(u.cfg.scene.robot.init_state.pos), "table pos cfg:", tuple(u.cfg.scene.table.init_state.pos))
above = cube0 + torch.tensor([0.0, 0.0, 0.12], device=dev)
at = cube0 + torch.tensor([0.0, 0.0, 0.0], device=dev)
lift = cube0 + torch.tensor([0.0, 0.0, 0.20], device=dev)

phases = [("approach_above", above, 1.0, 150), ("descend", at, 1.0, 100), ("close", at, -1.0, 50), ("lift", lift, -1.0, 100)]
for name, tgt, grip, n in phases:
    log = step_towards(tgt, grip, n)
    d = torch.stack([x[0] for x in log])
    ee, _, q6 = ee_and_link6()
    tilt = torch.rad2deg(mu.quat_error_magnitude(q6, q_des_w))
    grip_pos = robot.data.joint_pos.torch[:, -2:]
    print(f"PICK {name}: min_dist_ee_cube={[round(float(x), 3) for x in d.min(0).values]} "
          f"end_dist={[round(float(x), 3) for x in d[-1]]} ee_z={[round(float(x), 3) for x in ee[:, 2]]} "
          f"rot_err_deg={[round(float(x), 1) for x in tilt]} grip={[round(float(x), 2) for x in grip_pos[:, 0]]} "
          f"cube_z={[round(float(x), 3) for x in cube.data.root_pos_w.torch[:, 2]]}")

lifted = cube.data.root_pos_w.torch[:, 2] - cube0[:, 2]
print("PICK RESULT cube_dz:", [round(float(x), 3) for x in lifted], "success(>0.1m):", int((lifted > 0.1).sum()), "/", N)
env.close()
app.close()
