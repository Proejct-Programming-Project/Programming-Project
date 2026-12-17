# 팔을 준비 자세에 멈춘 채 마스트 카메라가 큐브 윗면 태그를 얼마나 검출하는지 (검출 범위) 재는 스크립트. 해상도·초점·팔 숨기기를 바꿔 원인을 가른다
# 실행 (IsaacLab 폴더에서): ./isaaclab.sh -p ../franka_mm_lab/scripts/probe_detect.py --out <json> [--width 1920 --height 1200 --fx 960] [--hide_arm]
import argparse
import json
import math
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="FrankaMM-Lift-Ridgeback-Marker-v0")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--seeds", default="401,402,403,404")
parser.add_argument("--frames", type=int, default=30)
parser.add_argument("--width", type=int, default=1280)
parser.add_argument("--height", type=int, default=800)
parser.add_argument("--fx", type=float, default=640.0)
parser.add_argument("--side", choices=("left", "right"), default="left", help="마스트 카메라 쪽 (right 는 거울 자리)")
parser.add_argument("--hide_arm", action="store_true", help="팔 링크를 렌더링에서만 숨긴다 (물리는 그대로)")
parser.add_argument("--out", required=True)
parser.add_argument("--save", action="store_true", help="env 0 의 마지막 영상과 K 를 남긴다")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
app = AppLauncher(args).app

import cv2  # noqa: E402
import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from pxr import UsdGeom  # noqa: E402

import franka_mm  # noqa: E402, F401
from franka_mm.perception_core import marker_detect as md  # noqa: E402
from franka_mm.tasks.lift_ridgeback.env_cfg import CUBE_HALF  # noqa: E402
from isaaclab.sim.utils.stage import get_current_stage  # noqa: E402
from isaaclab.utils.math import matrix_from_quat  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from r2_scene import TAG_SIZE, attach_tags, mast_camera_cfg, mast_pos, mast_rot  # noqa: E402

os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
seeds = [int(s) for s in args.seeds.split(",")]
cfg = parse_env_cfg(args.task, device="cuda:0", num_envs=args.num_envs)
cfg.seed = seeds[0]
cfg.scene.mast_cam = mast_camera_cfg(args.width, args.height, args.fx, args.side)
env = gym.make(args.task, cfg=cfg)
uw = env.unwrapped
n, dev = uw.num_envs, uw.device
png = os.path.join(os.path.dirname(os.path.abspath(args.out)), "tag36h11_0.png")
cv2.imwrite(png, md.tag_image(0, 40))
attach_tags(n, png)
if args.hide_arm:
    stage = get_current_stage()
    for i in range(n):
        for link in [f"panda_link{j}" for j in range(1, 8)] + ["panda_hand", "panda_leftfinger", "panda_rightfinger"]:
            p = stage.GetPrimAtPath(f"/World/envs/env_{i}/Robot/{link}")
            if p.IsValid():
                UsdGeom.Imageable(p).MakeInvisible()
robot, cube, cam = uw.scene["robot"], uw.scene["object"], uw.scene["mast_cam"]
bid = robot.find_bodies("base_link")[0][0]
mR = matrix_from_quat(torch.tensor([mast_rot(args.side)], device=dev))[0] @ torch.tensor([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], device=dev)
det = md.make_detector()
zero = torch.zeros(n, uw.action_manager.total_action_dim, device=dev)
rows = []
for seed in seeds:
    with torch.inference_mode():
        uw.reset(seed=seed)
        info = uw.event_manager.get_term_cfg("reset_stop_and_object").func.info.clone()
        hits = np.zeros((n, args.frames), bool)
        errs = [[] for _ in range(n)]
        for f in range(args.frames):
            uw.step(zero)
            if f < 2:
                continue
            rgb = cam.data.output["rgb"]
            rgb = (rgb.torch if hasattr(rgb, "torch") else rgb)[..., :3].to(torch.uint8).cpu().numpy()
            K = cam.data.intrinsic_matrices
            K = (K.torch if hasattr(K, "torch") else K).cpu().numpy()
            bp, bR = robot.data.body_pos_w.torch[:, bid], matrix_from_quat(robot.data.body_quat_w.torch[:, bid])
            pc = (bp + (bR @ torch.tensor(mast_pos(args.side), device=dev)[:, None])[:, :, 0]).cpu().numpy()
            Rw = (bR @ mR).cpu().numpy()
            tag_gt = (cube.data.root_pos_w.torch + torch.tensor([0.0, 0.0, CUBE_HALF], device=dev)).cpu().numpy()
            for i in range(n):
                out = md.detect(cv2.cvtColor(rgb[i], cv2.COLOR_RGB2GRAY), K[i], TAG_SIZE, det, 0, Rw[i].T @ np.array([0.0, 0.0, 1.0]))
                if out is not None:
                    hits[i, f] = True
                    errs[i].append(float(np.linalg.norm(pc[i] + Rw[i] @ out[1] - tag_gt[i])))
        if args.save:
            cv2.imwrite(args.out.replace('.json', f'_s{seed}_env0.png'), cv2.cvtColor(rgb[0], cv2.COLOR_RGB2BGR))
            print('PROBE K', K[0].tolist(), 'rgb shape', rgb.shape, 'mean', float(rgb.mean()))
        dist = np.linalg.norm(tag_gt - pc, axis=1)
        for i in range(n):
            rows.append({"seed": seed, "env": i, "heading": float(info[i, 0]), "bearing": float(info[i, 1]), "radius": float(info[i, 2]),
                         "dist": float(dist[i]), "rate": float(hits[i, 2:].mean()), "ever": bool(hits[i].any()),
                         "err_med": float(np.median(errs[i])) if errs[i] else None})
rates = np.array([r["rate"] for r in rows])
ever = np.array([r["ever"] for r in rows])
bear = np.degrees([r["bearing"] for r in rows])
dist = np.array([r["dist"] for r in rows])
summary = {"camera": [args.width, args.height, args.fx], "side": args.side, "hide_arm": args.hide_arm, "envs": len(rows),
           "seen_any": float(ever.mean()), "frame_rate": float(rates.mean()),
           "by_bearing": {f"[{lo},{hi})": float(ever[(bear >= lo) & (bear < hi)].mean()) for lo, hi in ((-55, -18), (-18, 18), (18, 56))},
           "by_dist": {f"[{lo},{hi})": float(ever[(dist >= lo) & (dist < hi)].mean()) if ((dist >= lo) & (dist < hi)).any() else None
                       for lo, hi in ((0.5, 0.75), (0.75, 0.9), (0.9, 1.3))},
           "err_med_m": float(np.median([r["err_med"] for r in rows if r["err_med"] is not None])) if ever.any() else None}
json.dump({"summary": summary, "rows": rows}, open(args.out, "w"), indent=1)
print("PROBE", json.dumps(summary))
env.close()
app.close()
