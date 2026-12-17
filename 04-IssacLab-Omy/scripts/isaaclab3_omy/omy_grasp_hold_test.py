# OMY 그리퍼가 손가락 사이에 놓인 큐브를 잡고 들어 올릴 수 있는지(접촉·마찰 물리)만 따로 확인하는 진단 스크립트
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Cyclo-Lift-Cube-OMY-IK-Rel-v0")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import cyclo_lab  # noqa: E402, F401
import isaaclab.utils.math as mu  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

depths = [0.19, 0.21, 0.23, 0.243]  # link6 에서 그리퍼 축 방향으로 큐브 중심을 놓을 거리 (m)
N = len(depths)
cfg = parse_env_cfg(args.task, device="cuda:0", num_envs=N)
cfg.episode_length_s = 30.0
env = gym.make(args.task, cfg=cfg)
env.reset()
u = env.unwrapped
dev = u.device
robot, cube = u.scene["robot"], u.scene["object"]
link6 = robot.data.body_names.index("link6")
offset = torch.tensor([0.0, -0.243, 0.0], device=dev).repeat(N, 1)
d = torch.tensor(depths, device=dev).unsqueeze(1)
ids = torch.arange(N, device=dev)


def act(dz, grip):
    a = torch.zeros(N, 7, device=dev)
    a[:, 2] = dz / 0.5  # ik_rel scale 0.5
    a[:, 6] = grip
    return a


for _ in range(30):  # 그리퍼 열고 기본 자세 유지
    u.step(act(0.0, 1.0))


def place_cube():
    p6 = robot.data.body_pos_w.torch[:, link6]
    q6 = robot.data.body_quat_w.torch[:, link6]
    axis = mu.quat_apply(q6, offset) / 0.243
    pos = p6 + axis * d
    quat = torch.tensor([0.0, 0.0, 0.0, 1.0], device=dev).repeat(N, 1)  # XYZW identity
    cube.write_root_pose_to_sim(torch.cat([pos, quat], dim=1), env_ids=ids)
    cube.write_root_velocity_to_sim(torch.zeros(N, 6, device=dev), env_ids=ids)
    return pos


for _ in range(40):  # 큐브를 손가락 사이에 붙잡아 두고 닫기
    place_cube()
    u.step(act(0.0, -1.0))
z0 = cube.data.root_pos_w.torch[:, 2].clone()
for _ in range(60):  # 고정 해제 후 유지
    u.step(act(0.0, -1.0))
z_hold = cube.data.root_pos_w.torch[:, 2].clone()
for _ in range(80):  # 팔을 위로
    u.step(act(0.01, -1.0))
z_up = cube.data.root_pos_w.torch[:, 2].clone()
p6 = robot.data.body_pos_w.torch[:, link6]
grip = robot.data.joint_pos.torch[:, -2:]
print("HOLD depths:", depths)
print("HOLD gripper_joint:", [round(float(x), 3) for x in grip[:, 0]])
print("HOLD cube_z released->held(1s):", [f"{float(a):.3f}->{float(b):.3f}" for a, b in zip(z0, z_hold)])
print("HOLD cube_z after arm up:", [round(float(x), 3) for x in z_up], "link6_z:", [round(float(x), 3) for x in p6[:, 2]])
print("HOLD held_and_lifted:", [bool(x) for x in ((z_hold > z0 - 0.02) & (z_up > z_hold + 0.05))])
env.close()
app.close()
