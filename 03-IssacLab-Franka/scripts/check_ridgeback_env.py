# Ridgeback 들기 환경을 몇 개 env 로 띄워 관측 차원, 정차 자세·차체 밀림, 팔 링크 위치, 큐브·목표 배치를 확인하고 장면 그림을 남기는 점검 스크립트
# 실행 (IsaacLab 폴더에서): ./isaaclab.sh -p ../franka_mm_lab/scripts/check_ridgeback_env.py --out <폴더>
import argparse
import math
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="FrankaMM-Lift-Ridgeback-Marker-v0")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--steps", type=int, default=150)
parser.add_argument("--out", required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import imageio  # noqa: E402
import torch  # noqa: E402

import franka_mm  # noqa: E402, F401
import isaaclab.sim as sim_utils  # noqa: E402
from franka_mm.tasks.lift_ridgeback import env_cfg as rb  # noqa: E402
from franka_mm.tasks.lift_ridgeback import mdp as rb_mdp  # noqa: E402
from isaaclab.sensors import CameraCfg  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

os.makedirs(args.out, exist_ok=True)
cfg = parse_env_cfg(args.task, device="cuda:0", num_envs=args.num_envs)
cfg.seed = 1
cfg.scene.view_cam = CameraCfg(
    prim_path="{ENV_REGEX_NS}/ViewCam", update_period=0.0, height=480, width=640, data_types=["rgb"],
    spawn=sim_utils.PinholeCameraCfg(focal_length=14.0, clipping_range=(0.05, 20.0)),
)
env = gym.make(args.task, cfg=cfg)
uw = env.unwrapped
dev, n = uw.device, uw.num_envs
obs, _ = env.reset()
print("CHECK obs groups", {k: tuple(v.shape) for k, v in obs.items()})
print("CHECK policy terms", uw.observation_manager.active_terms["policy"], uw.observation_manager.group_obs_term_dim["policy"])
robot, cube, cam = uw.scene["robot"], uw.scene["object"], uw.scene["view_cam"]
org = uw.scene.env_origins
cam.set_world_poses_from_view(org + torch.tensor([-0.9, -1.5, 1.7], device=dev), org + torch.tensor([0.7, 0.0, 0.7], device=dev))
info = uw.event_manager.get_term_cfg("reset_stop_and_object").func.info.clone()
jids = robot.find_joints(list(rb_mdp.BASE_JOINTS), preserve_order=True)[0]
link0 = robot.find_bodies("panda_link0")[0][0]
hand_ee = uw.scene["ee_frame"]
zero = torch.zeros(n, uw.action_manager.total_action_dim, device=dev)
with torch.inference_mode():
    for t in range(args.steps):
        obs, *_ = env.step(zero)
        if t == 2:
            q0 = robot.data.joint_pos.torch[:, jids].clone()
            ee0 = (hand_ee.data.target_pos_w.torch[:, 0] - org).clone()
    q1 = robot.data.joint_pos.torch[:, jids]
    psi = q1[:, 2]
    c, s = torch.cos(psi), torch.sin(psi)
    ox, oy, oz = rb_mdp.LINK0_OFFSET
    analytic = torch.stack([q1[:, 0] + c * ox - s * oy, q1[:, 1] + s * ox + c * oy, torch.full_like(psi, oz)], 1)
    l0 = robot.data.body_pos_w.torch[:, link0] - org
    cpos = cube.data.root_pos_w.torch - org
    goal = uw.command_manager.get_term("object_goal").goal_w - org
    rel = cpos[:, :2] - l0[:, :2]
    print("CHECK base joint (x, y, psi) vs reset info psi:",
          f"max |psi - info| {float((q0[:, 2] - info[:, 0]).abs().max()):.2e} rad")
    print(f"CHECK base drift over {args.steps - 3} steps: max |dx| {float((q1 - q0)[:, 0].abs().max()):.2e} m, |dy| {float((q1 - q0)[:, 1].abs().max()):.2e} m, |dpsi| {float((q1 - q0)[:, 2].abs().max()):.2e} rad")
    print(f"CHECK panda_link0 vs base pose + offset: max |err| {float((l0 - analytic).norm(dim=1).max()):.2e} m")
    print(f"CHECK cube z after settle: min {float(cpos[:, 2].min()):.4f} max {float(cpos[:, 2].max()):.4f} (expect {rb.TABLE_TOP + rb.CUBE_HALF:.3f})")
    print(f"CHECK cube on table: min x {float(cpos[:, 0].min()):.3f} (edge {rb.TABLE_EDGE}), max |y| {float(cpos[:, 1].abs().max()):.3f}")
    print(f"CHECK cube horizontal radius from link0: {float(rel.norm(dim=1).min()):.3f}–{float(rel.norm(dim=1).max()):.3f} m")
    print(f"CHECK goal z above table: {float((goal[:, 2] - rb.TABLE_TOP).min()):.3f}–{float((goal[:, 2] - rb.TABLE_TOP).max()):.3f} m")
    print(f"CHECK start ee (env frame) at t=2: {ee0.mean(0).tolist()}, height above table {float(ee0[:, 2].mean()) - rb.TABLE_TOP:.3f} m")
    print("CHECK heading deg:", [round(math.degrees(float(v)), 1) for v in info[:8, 0]])
    print("CHECK bearing deg:", [round(math.degrees(float(v)), 1) for v in info[:8, 1]])
    print("CHECK policy obs finite:", bool(torch.isfinite(obs["policy"]).all()), "privileged finite:", bool(torch.isfinite(obs["privileged"]).all()))
    rgb = cam.data.output["rgb"]
    rgb = (rgb.torch if hasattr(rgb, "torch") else rgb)[..., :3].to(torch.uint8).cpu().numpy()
for i in range(min(4, n)):
    imageio.imwrite(os.path.join(args.out, f"env{i}.png"), rgb[i])
print("CHECK images", args.out)
env.close()
app.close()
