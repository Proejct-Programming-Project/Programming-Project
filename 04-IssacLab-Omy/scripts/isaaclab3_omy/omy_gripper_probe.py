# OMY Lift 환경에서 그리퍼 닫기 명령 시 4개 손가락 관절이 실제로 움직이는지 측정하는 진단 스크립트
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Cyclo-Lift-Cube-OMY-v0")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import cyclo_lab  # noqa: E402, F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

cfg = parse_env_cfg(args.task, device="cuda:0", num_envs=2)
env = gym.make(args.task, cfg=cfg)
env.reset()
robot = env.unwrapped.scene["robot"]
names = list(robot.data.joint_names)
grip = [i for i, n in enumerate(names) if n.startswith("rh_")]
print("PROBE joint_names:", names)
print("PROBE gripper idx:", grip, "last-two names:", names[-2:])
print("PROBE stiffness:", [round(float(robot.data.joint_stiffness.torch[0, i]), 3) for i in grip])
print("PROBE limits:", [[round(float(x), 3) for x in robot.data.joint_pos_limits.torch[0, i]] for i in grip])

act = torch.zeros(env.action_space.shape, device=env.unwrapped.device)
for phase, val in (("open", 1.0), ("close", -1.0)):
    act[:, -1] = val
    for _ in range(60):
        env.step(act)
    jp = robot.data.joint_pos.torch[0]
    jt = robot.data.joint_pos_target.torch[0]
    print(f"PROBE {phase}: pos=", [round(float(jp[i]), 3) for i in grip], "target=", [round(float(jt[i]), 3) for i in grip])

# ee_frame 기준점이 손가락 끝 사이에 있는지 확인 (손가락 링크 위치와 비교)
ee = env.unwrapped.scene["ee_frame"].data.target_pos_w.torch[0, 0]
bodies = list(robot.data.body_names)
print("PROBE body_names:", bodies)
bp = robot.data.body_pos_w.torch[0]
for i, n in enumerate(bodies):
    if n.startswith("rh_") or n in ("link6", "end_effector_link", "end_effector_flange_link"):
        d = float(torch.norm(bp[i] - ee))
        print(f"PROBE body {n}: pos={[round(float(x), 3) for x in bp[i]]} dist_to_ee={d:.3f}")
print("PROBE ee_point:", [round(float(x), 3) for x in ee])
obj = env.unwrapped.scene["object"].data.root_pos_w.torch[0]
print("PROBE cube:", [round(float(x), 3) for x in obj], "dist_ee_cube=", round(float(torch.norm(obj - ee)), 3))

env.close()
app.close()
