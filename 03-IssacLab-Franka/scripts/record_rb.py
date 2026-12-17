# Ridgeback 들기 정책이 실제 AprilTag 검출 TF (또는 오차 모형·정답 TF) 로 여러 방향에서 큐브를 집는 모습을 2×3 화면 영상 (mp4) 으로 남기는 스크립트
# 실행 (IsaacLab 폴더에서): ./isaaclab.sh -p ../franka_mm_lab/scripts/record_rb.py --checkpoint <model.pt> --seed 301 --out <파일.mp4> --label "<영어 제목>"
import argparse
import importlib.metadata as metadata
import math
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="FrankaMM-Lift-Ridgeback-Marker-v0")
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--num_envs", type=int, default=6, help="1920×1200 두 대면 6 이하 (카메라 하나의 env 전체 화소가 약 2^24 를 넘으면 빈 영상)")
parser.add_argument("--seed", type=int, default=301)
parser.add_argument("--scan_seeds", type=int, default=20, help="seed 부터 이만큼 리셋만 해 보고 정차 방향·방위·yaw 가 가장 넓게 퍼진 seed 를 찍는다")
parser.add_argument("--out", required=True)
parser.add_argument("--label", required=True, help="영상 위 띠 제목 (영어, 시스템에 한글 글꼴 없음)")
parser.add_argument("--source", choices=("render", "model", "gt"), default="render")
parser.add_argument("--post_grasp", choices=("gt", "hold"), default="gt")
parser.add_argument("--cameras", choices=("left", "both"), default="both", help="마스트 카메라 (both 는 왼쪽 + 오른쪽 거울 자리)")
parser.add_argument("--width", type=int, default=1920)
parser.add_argument("--height", type=int, default=1200)
parser.add_argument("--fx", type=float, default=960.0)
parser.add_argument("--handoff_r", type=float, default=None, help="넘겨받기 반경 [m] (과제 값 덮어쓰기, v8 탐침)")
parser.add_argument("--handoff_variant", choices=("a", "b"), default=None, help="넘겨받기 변형 (과제 값 덮어쓰기, v8 탐침)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
app = AppLauncher(args).app

import cv2  # noqa: E402
import gymnasium as gym  # noqa: E402
import imageio  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import franka_mm  # noqa: E402, F401
import isaaclab.sim as sim_utils  # noqa: E402
import handoff_policy as hpol  # noqa: E402
import rb_conditions  # noqa: E402
import rb_rollout as rb  # noqa: E402
from franka_mm.mdp import object_position_perceived  # noqa: E402
from franka_mm.mdp.rendered import object_position_rendered  # noqa: E402
from franka_mm.perception_core import marker_detect as md  # noqa: E402
from franka_mm.tasks.lift_ridgeback.env_cfg import CUBE_HALF, LIFT_MIN  # noqa: E402
from isaaclab.sensors import CameraCfg  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa: E402
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg  # noqa: E402
from r2_scene import TAG_SIZE, attach_tags, camera_mount, mast_camera_cfg  # noqa: E402

W, H, BANNER = 640, 480, 64
FONT, FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
env_cfg = parse_env_cfg(args.task, device="cuda:0", num_envs=args.num_envs)
env_cfg.seed = args.seed
env_cfg.scene.mast_cam = mast_camera_cfg(args.width, args.height, args.fx)
cams = ["mast_cam"]
if args.cameras == "both":
    env_cfg.scene.mast_cam_r = mast_camera_cfg(args.width, args.height, args.fx, "right")
    cams.append("mast_cam_r")
env_cfg.scene.view_cam = CameraCfg(
    prim_path="{ENV_REGEX_NS}/ViewCam", update_period=0.0, height=H, width=W, data_types=["rgb"],
    spawn=sim_utils.PinholeCameraCfg(focal_length=16.0, clipping_range=(0.05, 20.0)),
)
agent_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))
env = RslRlVecEnvWrapper(gym.make(args.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
png = os.path.join(os.path.dirname(os.path.abspath(args.out)), "tag36h11_0.png")
cv2.imwrite(png, md.tag_image(0, 40))
attach_tags(args.num_envs, png)
runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
runner.load(args.checkpoint)
policy = runner.get_inference_policy(device=env.unwrapped.device)
uw = env.unwrapped
dev = uw.device
policy = hpol.wrap(policy, env_cfg, args.num_envs, dev, uw.step_dt, args.handoff_r, args.handoff_variant)
hand = policy if isinstance(policy, hpol.HandoffPolicy) else None  # v8 넘겨받기 (칸마다 지금 단계를 적는다)
if hand is not None:
    print(f"RECORD handoff r={hand.cfg.radius} variant={hand.cfg.variant}")
tc = rb.term_cfg_of(uw)
common = {"yaw": tc.params["yaw"], "robot_cfg": tc.params["robot_cfg"]}
if args.source == "render":
    tc.params = {**common, "camera_name": "mast_cam", "tag_size": TAG_SIZE, "tag_offset": CUBE_HALF, "settle_steps": 10,
                 "lift_z": rb_conditions.LIFT_Z_FRAME, "post_grasp": args.post_grasp, "camera_mount": camera_mount()}
    if args.cameras == "both":
        tc.params.update(camera_name=tuple(cams), camera_mount=(camera_mount("left"), camera_mount("right")))
    tc.func = object_position_rendered(tc, uw)
else:
    main = dict(rb_conditions.conditions("main"))
    tc.params = {**common, **(main["GT"] if args.source == "gt" else main["Mn_hand" if args.post_grasp == "gt" else "Mn_hold"])}
    tc.func = object_position_perceived(tc, uw)
cube, goal_term, view = uw.scene["object"], uw.command_manager.get_term("object_goal"), uw.scene["view_cam"]
org = uw.scene.env_origins
reset_term = uw.event_manager.get_term_cfg("reset_stop_and_object").func


def spread(seed):
    """그 seed 의 env 들이 정차 방향·방위·|yaw| 를 얼마나 넓게 덮는지 (각 범위를 학습 범위로 나눈 합)."""
    with torch.inference_mode():
        uw.reset(seed=seed)
    d = torch.rad2deg(reset_term.info).cpu().numpy()
    return np.ptp(d[:, 0]) / 60 + np.ptp(d[:, 1]) / 110 + np.abs(d[:, 3]).max() / 45


best = max(range(args.seed, args.seed + args.scan_seeds), key=spread)
print("RECORD seed", best)
with torch.inference_mode():
    uw.reset(seed=best)
info = reset_term.info.clone()
deg = torch.rad2deg(info).cpu().numpy()
# 서로 가장 다른 6 개. 정차 방향 최소·최대, 방위 최소·최대, |yaw| 최대, 가운데
picks = []
for idx in (deg[:, 0].argmin(), deg[:, 0].argmax(), deg[:, 1].argmin(), deg[:, 1].argmax(), np.abs(deg[:, 3]).argmax(), np.abs(deg[:, :2]).sum(1).argmin()):
    i = int(idx)
    if i in picks:
        i = next(j for j in range(args.num_envs) if j not in picks)
    picks.append(i)
picks.sort(key=lambda i: deg[i, 1])  # 화면은 방위 오른쪽 → 왼쪽 순서
eye = org + torch.tensor([0.45, -0.95, 1.30], device=dev)
view.set_world_poses_from_view(eye, org + torch.tensor([0.80, 0.0, 0.80], device=dev))
f_big, f_small, f_tag = ImageFont.truetype(FONT_B, 26), ImageFont.truetype(FONT, 17), ImageFont.truetype(FONT_B, 20)
success = torch.zeros(args.num_envs, dtype=torch.bool, device=dev)
writer = imageio.get_writer(args.out, fps=int(round(1.0 / uw.step_dt)), codec="libx264", quality=7)
obs = env.get_observations()
if hand is not None:
    hand.reset()
with torch.inference_mode():
    for t in range(int(uw.max_episode_length) - 1):
        obs, _, dones, _ = env.step(policy(obs))
        phase = None
        if hand is not None:
            phase = hand.core.phase.copy()  # 이번 행동의 단계
            hand.reset(dones)
        pos = cube.data.root_pos_w.torch
        up = pos[:, 2] - org[:, 2] > LIFT_MIN
        success |= up & (torch.linalg.vector_norm(goal_term.goal_w - pos, dim=1) < rb.GOAL_TOL)
        if t == 5:
            for name in cams:
                m = uw.scene[name].data.output["rgb"]
                m = (m.torch if hasattr(m, "torch") else m)[..., :3].float()
                if float(m.std()) < 2.0:
                    raise SystemExit(f"{name} 영상이 비었다 (std {float(m.std()):.2f}). env 수를 줄인다")
        rgb = view.data.output["rgb"]
        rgb = (rgb.torch if hasattr(rgb, "torch") else rgb)[..., :3].to(torch.uint8).cpu().numpy()
        seen = getattr(tc.func, "valid", None)
        canvas = Image.new("RGB", (3 * W, 2 * H + BANNER), (16, 22, 29))
        d = ImageDraw.Draw(canvas)
        d.text((20, 18), args.label, font=f_big, fill=(237, 241, 245))
        if args.source == "render":
            d.ellipse([3 * W - 330, 26, 3 * W - 314, 42], fill=(12, 163, 12))
            d.text((3 * W - 306, 22), "tag detected this frame", font=f_small, fill=(237, 241, 245))
        for k, i in enumerate(picks):
            ox, oy = (k % 3) * W, BANNER + (k // 3) * H
            canvas.paste(Image.fromarray(rgb[i]), (ox, oy))
            h_, b_, _, y_ = deg[i]
            d.rectangle([ox + 8, oy + 8, ox + 470, oy + 36], fill=(16, 22, 29))
            d.text((ox + 14, oy + 12), f"stop {h_:+.0f} deg | bearing {b_:+.0f} deg | cube yaw {y_:+.0f} deg", font=f_small, fill=(237, 241, 245))
            if phase is not None:
                scripted = int(phase[i]) not in hpol.POLICY_PHASES
                d.rectangle([ox + 8, oy + H - 38, ox + 260, oy + H - 10], fill=(16, 22, 29))
                d.text((ox + 14, oy + H - 34), ("scripted: " if scripted else "policy: ") + hpol.ho.PHASE_NAMES[int(phase[i])], font=f_small,
                       fill=(255, 170, 60) if scripted else (120, 190, 255))
            if seen is not None and args.source == "render":
                d.ellipse([ox + W - 40, oy + H - 40, ox + W - 16, oy + H - 16], fill=(12, 163, 12) if bool(seen[i]) else (90, 90, 90))
            if bool(success[i]):
                d.rectangle([ox + W - 150, oy + 8, ox + W - 8, oy + 38], fill=(12, 163, 12))
                d.text((ox + W - 138, oy + 12), "SUCCESS", font=f_tag, fill=(255, 255, 255))
        writer.append_data(np.asarray(canvas))
writer.close()
print("RECORD picks", picks, "success", [bool(success[i]) for i in picks], "all envs", f"{float(success.float().mean()):.3f}")
print("RECORD video", args.out)
env.close()
app.close()
