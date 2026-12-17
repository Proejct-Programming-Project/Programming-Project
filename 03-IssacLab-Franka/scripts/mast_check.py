# 마스트 카메라 기둥 두 개를 차체에 세웠을 때 팔이 기둥·카메라에 닿는지 (정책 rollout 간격) 재고, 설계도용 배치 렌더를 찍는 스크립트
# 간격: ./isaaclab.sh -p ../franka_mm_lab/scripts/mast_check.py --checkpoint <model.pt> [--checkpoint ...] --out <json>
# 렌더: ./isaaclab.sh -p ../franka_mm_lab/scripts/mast_check.py --render --pole_x -0.20 --checkpoint <model.pt> --out <폴더/render.json>
import argparse
import importlib.metadata as metadata
import json
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="FrankaMM-Lift-Ridgeback-Marker-v0")
parser.add_argument("--checkpoint", action="append", required=True)
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--seed", type=int, default=101)
parser.add_argument("--render", action="store_true", help="명목 정차 4 env 를 네 시점에서 찍는다 (간격 검사 대신)")
parser.add_argument("--out", required=True)
parser.add_argument("--pole_x", type=float, default=-0.20, help="렌더할 기둥 x [m, base_link] (카메라보다 뒤면 L자 가로대)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.render:
    args.enable_cameras = True
    args.num_envs = 4
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
app = AppLauncher(args).app

import cv2  # noqa: E402
import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from pxr import Gf, UsdGeom  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import franka_mm  # noqa: E402, F401
import isaaclab.sim as sim_utils  # noqa: E402
from franka_mm.perception_core import marker_detect as md  # noqa: E402
from franka_mm.tasks.lift_ridgeback.mdp import LINK0_OFFSET  # noqa: E402
from isaaclab.sensors import CameraCfg  # noqa: E402
from isaaclab.sim.utils.stage import get_current_stage  # noqa: E402
from isaaclab.utils.math import quat_apply_inverse  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa: E402
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg  # noqa: E402
from r2_scene import MAST_POS, attach_tags  # noqa: E402

POLE_R, CAM_R = 0.02, 0.07  # [m] 기둥·가로대 관 반지름, 카메라 몸체를 감싸는 구 반지름
POLE_Z = (LINK0_OFFSET[2], MAST_POS[2] + 0.02)  # [m, base_link] 차체 윗판 → 카메라 높이 (가로대는 이 높이)
ARM_R, HAND_R = 0.08, 0.11  # [m] 링크를 감싸는 원기둥 반지름 (Franka 링크 지름 약 0.12–0.13 m, 손 폭 0.2 m 를 넉넉히)
CHAIN = ["panda_link1", "panda_link2", "panda_link3", "panda_link4", "panda_link5", "panda_link6", "panda_link7", "panda_hand"]
SEGS = [(CHAIN[i], CHAIN[i + 1], ARM_R) for i in range(len(CHAIN) - 1)] + [
    ("panda_hand", "panda_leftfinger", HAND_R), ("panda_hand", "panda_rightfinger", HAND_R)]
# 구조 후보 = 기둥 x (y 는 카메라와 같은 ±0.30). 카메라는 모두 R2 에서 검증한 자리 MAST_POS 에 두고, 기둥이 카메라보다 뒤면
# 꼭대기에서 카메라까지 가로대를 앞으로 낸다 (L자). 첫째는 카메라 바로 밑 기둥
POLE_XS = (MAST_POS[0], 0.0, -0.20, -0.30)
SAMPLES = 33  # 선분마다 점 수 (간격 1 cm 이하라 최소 거리를 0.5 cm 안으로 과대평가)

env_cfg = parse_env_cfg(args.task, device="cuda:0", num_envs=args.num_envs)
env_cfg.seed = args.seed
if args.render:
    # 명목 정차 (정면, 틈 0.05 m) 와 정면 방위 0.5 m 큐브. 네 env 를 같은 배치로 두고 시점만 바꾼다
    p = env_cfg.events.reset_stop_and_object.params
    p.update(heading_range=(0.0, 0.0), gap_range=(0.05, 0.05), lateral_range=(0.0, 0.0), radius_range=(0.5, 0.5),
             bearing_range=(0.0, 0.0), yaw_range=(0.0, 0.0))
    env_cfg.scene.view_cam = CameraCfg(
        prim_path="{ENV_REGEX_NS}/ViewCam", update_period=0.0, height=900, width=1200, data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=14.0, clipping_range=(0.05, 20.0)),
    )
agent_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))
env = RslRlVecEnvWrapper(gym.make(args.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
uw = env.unwrapped
dev, n = uw.device, uw.num_envs
robot = uw.scene["robot"]
base_id = robot.find_bodies("base_link")[0][0]
names = sorted({b for s in SEGS for b in s[:2]})
ids = {b: robot.find_bodies(b)[0][0] for b in names}
runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)


def arm_points() -> tuple[torch.Tensor, torch.Tensor]:
    """링크 선분 위 점들 (base_link 기준, [N, S·K, 3]) 과 점마다 링크 반지름 ([S·K])."""
    pos = robot.data.body_pos_w.torch
    bp, bq = pos[:, base_id], robot.data.body_quat_w.torch[:, base_id]
    t = torch.linspace(0.0, 1.0, SAMPLES, device=dev)
    pts, rad = [], []
    for a, b, r in SEGS:
        pa, pb = pos[:, ids[a]], pos[:, ids[b]]
        pts.append(pa[:, None] + t[None, :, None] * (pb - pa)[:, None])
        rad.append(torch.full((SAMPLES,), r, device=dev))
    pts = torch.cat(pts, 1) - bp[:, None]
    local = quat_apply_inverse(bq[:, None].expand(-1, pts.shape[1], -1).reshape(-1, 4), pts.reshape(-1, 3)).reshape(pts.shape)
    return local, torch.cat(rad)


def seg_dist(pts: torch.Tensor, a: tuple, b: tuple) -> torch.Tensor:
    """점들과 선분 ab 사이 거리 [m]."""
    a, b = torch.tensor(a, device=dev), torch.tensor(b, device=dev)
    ab = b - a
    t = (((pts - a) * ab).sum(-1) / (ab * ab).sum()).clamp(0.0, 1.0)
    return (pts - (a + t[..., None] * ab)).norm(dim=-1)


def structure(pole_x: float, y: float) -> list:
    """한쪽 마스트의 선분들 (기둥, 있으면 가로대)."""
    top = (pole_x, y, POLE_Z[1])
    segs = [((pole_x, y, POLE_Z[0]), top)]
    if pole_x < MAST_POS[0] - 1e-6:
        segs.append((top, (MAST_POS[0], y, POLE_Z[1])))
    return segs


def clearance(pts: torch.Tensor, rad: torch.Tensor, pole_x: float) -> dict[str, torch.Tensor]:
    """점들 (링크 반지름 포함) 과 양쪽 마스트 사이 최소 간격 [m], 부분별 [N]. 0 미만이면 닿는다."""
    out = {"pole": [], "boom": [], "camera": []}
    for y in (MAST_POS[1], -MAST_POS[1]):
        for k, (a, b) in enumerate(structure(pole_x, y)):
            out["pole" if k == 0 else "boom"].append((seg_dist(pts, a, b) - POLE_R - rad).amin(dim=1))
        cam = torch.tensor((MAST_POS[0], y, MAST_POS[2]), device=dev)
        out["camera"].append(((pts - cam).norm(dim=-1) - CAM_R - rad).amin(dim=1))
    return {k: torch.stack(v).amin(0) for k, v in out.items() if v}


if args.render:
    stage = get_current_stage()
    png = os.path.join(os.path.dirname(os.path.abspath(args.out)), "tag36h11_0.png")
    cv2.imwrite(png, md.tag_image(0, 40))
    attach_tags(n, png)
    for i in range(n):
        for side, y in (("l", MAST_POS[1]), ("r", -MAST_POS[1])):
            # 보이기만 하는 기둥·가로대·카메라 몸체 (충돌 없음). base_link 자식이라 차체와 같이 움직인다
            root = f"/World/envs/env_{i}/Robot/base_link/mast_{side}"
            for k, (a_, b_) in enumerate(structure(args.pole_x, y)):
                bar = UsdGeom.Cylinder.Define(stage, f"{root}_bar{k}")
                bar.CreateRadiusAttr(POLE_R)
                bar.CreateHeightAttr(max(abs(b_[0] - a_[0]), abs(b_[2] - a_[2])))
                bar.CreateAxisAttr("Z" if k == 0 else "X")
                UsdGeom.XformCommonAPI(bar).SetTranslate(Gf.Vec3d(*((u + v) / 2 for u, v in zip(a_, b_))))
                bar.CreateDisplayColorAttr([(0.85, 0.45, 0.10)])
            box = UsdGeom.Cube.Define(stage, f"{root}_cam")
            box.CreateSizeAttr(1.0)
            UsdGeom.XformCommonAPI(box).SetTranslate(Gf.Vec3d(MAST_POS[0], y, MAST_POS[2]))
            UsdGeom.XformCommonAPI(box).SetScale(Gf.Vec3f(0.06, 0.12, 0.04))
            box.CreateDisplayColorAttr([(0.15, 0.35, 0.80)])
    runner.load(args.checkpoint[0])
    policy = runner.get_inference_policy(device=dev)
    view = uw.scene["view_cam"]
    org = uw.scene.env_origins
    views = {"oblique": ((-0.9, 1.4, 2.0), (0.55, 0.0, 0.7)), "top": ((0.45, 0.0, 3.2), (0.46, 0.0, 0.0)),
             "side": ((0.45, -2.4, 1.0), (0.45, 0.0, 0.8)), "rear": ((-1.6, -0.4, 1.9), (0.6, 0.0, 0.8))}
    eye = torch.stack([org[i] + torch.tensor(v[0], device=dev) for i, v in enumerate(views.values())])
    tgt = torch.stack([org[i] + torch.tensor(v[1], device=dev) for i, v in enumerate(views.values())])
    with torch.inference_mode():
        uw.reset(seed=args.seed)
    view.set_world_poses_from_view(eye, tgt)
    obs = env.get_observations()
    saved = []
    with torch.inference_mode():
        for t in range(120):
            obs, *_ = env.step(policy(obs))
            if t in (3, 60, 119):
                rgb = view.data.output["rgb"]
                rgb = (rgb.torch if hasattr(rgb, "torch") else rgb)[..., :3].to(torch.uint8).cpu().numpy()
                for i, name in enumerate(views):
                    f = os.path.join(os.path.dirname(os.path.abspath(args.out)), f"layout_{name}_t{t:03d}.png")
                    cv2.imwrite(f, cv2.cvtColor(rgb[i], cv2.COLOR_RGB2BGR))
                    saved.append(f)
    json.dump({"saved": saved}, open(args.out, "w"), indent=1)
    print("RENDER", len(saved), "images")
else:
    report = {"pole_r": POLE_R, "cam_r": CAM_R, "arm_r": ARM_R, "hand_r": HAND_R, "pole_z": POLE_Z, "camera": MAST_POS, "candidates": {}}
    per = {(c, part): [] for c in POLE_XS for part in ("pole", "boom", "camera", "all")}
    for ck in args.checkpoint:
        runner.load(ck)
        policy = runner.get_inference_policy(device=dev)
        with torch.inference_mode():
            uw.reset(seed=args.seed)
        best = {k: torch.full((n,), 9.9, device=dev) for k in per}
        alive = torch.ones(n, dtype=torch.bool, device=dev)
        obs = env.get_observations()
        with torch.inference_mode():
            for t in range(int(uw.max_episode_length) - 1):
                obs, _, dones, _ = env.step(policy(obs))
                alive &= ~dones.bool()
                pts, rad = arm_points()
                for c in POLE_XS:
                    parts = clearance(pts, rad, c)
                    parts["all"] = torch.stack(list(parts.values())).amin(0)
                    for part, m in parts.items():
                        best[(c, part)] = torch.where(alive, torch.minimum(best[(c, part)], m), best[(c, part)])
        for k in per:
            per[k].append(best[k].cpu())
        print(f"MAST {os.path.basename(os.path.dirname(ck))} " + " ".join(
            f"pole_x={c:+.2f} min={float(best[(c, 'all')].min()):.3f}" for c in POLE_XS), flush=True)
    for (c, part), vs in per.items():
        if part == "boom" and c >= MAST_POS[0] - 1e-6:
            continue
        v = torch.cat(vs)
        q = torch.quantile(v, torch.tensor([0.001, 0.01, 0.5]))
        report["candidates"][f"pole_x={c:+.2f}/{part}"] = {
            "episodes": v.numel(), "min_m": float(v.min()), "q001_m": float(q[0]), "q01_m": float(q[1]), "median_m": float(q[2]),
            "touch_frac": float((v < 0).float().mean()), "under_3cm_frac": float((v < 0.03).float().mean())}
    json.dump(report, open(args.out, "w"), indent=1)
    print("MAST", json.dumps(report["candidates"]))
env.close()
app.close()
