# 마스트 카메라 렌더링 영상에서 AprilTag 를 실제로 검출한 TF 로 정책을 돌려, 같은 env 의 오차 모형 TF 결과와 비교하는 R2 검증 스크립트
# 검출률·검출 오차 (시선 방향·수직) 도 잰다. 실행 (IsaacLab 폴더에서): ./isaaclab.sh -p ../franka_mm_lab/scripts/verify_r2.py --checkpoint <model.pt> --out <폴더>
import argparse
import importlib.metadata as metadata
import json
import math
import os
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="FrankaMM-Lift-Ridgeback-Marker-v0")
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--seeds", default="201,202,203,204,205,206,207,208")
parser.add_argument("--out", required=True)
parser.add_argument("--cameras", choices=("left", "both"), default="left", help="마스트 카메라 (both 는 왼쪽 + 오른쪽 거울 자리)")
parser.add_argument("--width", type=int, default=1280)
parser.add_argument("--height", type=int, default=800)
parser.add_argument("--fx", type=float, default=640.0)
parser.add_argument("--debug_outliers", action="store_true", help="실제 검출의 큰 오차만 찍고 끝낸다")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
app = AppLauncher(args).app

import cv2  # noqa: E402
import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from pxr import UsdGeom  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import franka_mm  # noqa: E402, F401
import rb_conditions  # noqa: E402
import rb_rollout as rb  # noqa: E402
from r2_scene import MAST_POS, TAG_SIZE, attach_tags, camera_mount, mast_camera_cfg  # noqa: E402
from franka_mm.mdp import object_position_perceived  # noqa: E402
from franka_mm.mdp.rendered import object_position_rendered  # noqa: E402
from franka_mm.perception_core import marker_detect as md  # noqa: E402
from franka_mm.tasks.lift_ridgeback.env_cfg import CUBE_HALF, LIFT_MIN  # noqa: E402
from isaaclab.sim.utils.stage import get_current_stage  # noqa: E402
from isaaclab.utils.math import matrix_from_quat  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa: E402
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg  # noqa: E402

seeds = [int(s) for s in args.seeds.split(",")]
os.makedirs(args.out, exist_ok=True)


env_cfg = parse_env_cfg(args.task, device="cuda:0", num_envs=args.num_envs)
env_cfg.seed = seeds[0]
env_cfg.scene.mast_cam = mast_camera_cfg(args.width, args.height, args.fx)
cams = ["mast_cam"]
if args.cameras == "both":
    env_cfg.scene.mast_cam_r = mast_camera_cfg(args.width, args.height, args.fx, "right")
    cams.append("mast_cam_r")
agent_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))
env = RslRlVecEnvWrapper(gym.make(args.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
png = os.path.join(os.path.abspath(args.out), "tag36h11_0.png")
cv2.imwrite(png, md.tag_image(0, 40))
attach_tags(args.num_envs, png)
runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
runner.load(args.checkpoint)
policy = runner.get_inference_policy(device=env.unwrapped.device)
uw = env.unwrapped
tc = rb.term_cfg_of(uw)
lift = (LIFT_MIN, rb_conditions.LIFT_Z_FRAME)
main = dict(rb_conditions.conditions("main"))
common = dict(camera_name="mast_cam", tag_size=TAG_SIZE, tag_offset=CUBE_HALF, settle_steps=10, lift_z=rb_conditions.LIFT_Z_FRAME,
              camera_mount=camera_mount())
if args.cameras == "both":
    common.update(camera_name=tuple(cams), camera_mount=(camera_mount("left"), camera_mount("right")))
conds = [
    ("GT", main["GT"], object_position_perceived),
    ("Mn_hand", main["Mn_hand"], object_position_perceived),
    ("Mn_hold", main["Mn_hold"], object_position_perceived),
    ("Render_hand", {**common, "post_grasp": "gt"}, object_position_rendered),
    ("Render_hold", {**common, "post_grasp": "hold"}, object_position_rendered),
]

# 렌더링 확인용 영상 몇 장 (정착 직후 마스트 카메라)
rb.run_condition(env, policy, tc, main["GT"], seeds[0], *lift)  # 예열
with torch.inference_mode():
    uw.reset(seed=seeds[0])
    for _ in range(12):
        env.step(policy(env.get_observations()))
for cam_name in cams:
    rgb = uw.scene[cam_name].data.output["rgb"]
    rgb = (rgb.torch if hasattr(rgb, "torch") else rgb)[..., :3].to(torch.uint8).cpu().numpy()
    for i in range(min(4, args.num_envs)):
        cv2.imwrite(os.path.join(args.out, f"{cam_name.replace('mast_cam', 'mast')}_env{i}.png"), cv2.cvtColor(rgb[i], cv2.COLOR_RGB2BGR))
    # 카메라 하나의 env 전체 화소가 약 2^24 를 넘으면 균일한 빈 영상이 나온다 (1920×1200 × 8 env 에서 확인, × 4 env·1280×800 × 16 env 는 정상).
    # 빈 영상이면 검출이 0 이어도 정착 전 정답 채움 때문에 성공률은 그대로라 여기서 멈춘다
    if float(rgb.astype(np.float32).std()) < 2.0:
        raise SystemExit(f"{cam_name} 영상이 비었다 (std {float(rgb.astype(np.float32).std()):.2f}). env 수를 줄인다")

if args.debug_outliers:
    # 실제 검출 조건만 한 seed 돌리며 5 cm 넘게 틀린 검출의 상황 (리셋 뒤 step, 카메라 거리, 큐브 높이·기울기) 을 찍는다
    tc.params = {"yaw": tc.params["yaw"], "robot_cfg": tc.params["robot_cfg"], **common, "post_grasp": "gt"}
    tc.func = object_position_rendered(tc, uw)
    cube, cam = uw.scene["object"], uw.scene["mast_cam"]
    with torch.inference_mode():
        uw.reset(seed=seeds[0])
        obs, n_det, n_bad, ratios = env.get_observations(), 0, 0, []
        for t in range(int(uw.max_episode_length) - 1):
            obs, *_ = env.step(policy(obs))
            m, g = tc.func.last_meas_w, cube.data.root_pos_w.torch
            err = (m - g).norm(dim=1)
            ok = ~torch.isnan(err)
            n_det += int(ok.sum())
            cpos_all = cam.data.pos_w.torch if hasattr(cam.data.pos_w, 'torch') else cam.data.pos_w
            tag_off = torch.tensor([0.0, 0.0, CUBE_HALF], device=g.device)
            ratios.extend(((m + tag_off - cpos_all).norm(dim=1) / (g + tag_off - cpos_all).norm(dim=1))[ok].tolist())
            bad_envs = torch.nonzero(ok & (err > 0.05)).flatten().tolist()
            if bad_envs:
                img = cam.data.output["rgb"]
                img = (img.torch if hasattr(img, "torch") else img)[..., :3].to(torch.uint8).cpu().numpy()
                Kc = cam.data.intrinsic_matrices
                Kc = (Kc.torch if hasattr(Kc, "torch") else Kc).cpu().numpy()
                qr = cam.data.quat_w_ros
                Rw = matrix_from_quat(qr.torch if hasattr(qr, "torch") else qr).cpu().numpy()
            for i in bad_envs:
                n_bad += 1
                if n_bad <= 3:
                    gray = cv2.cvtColor(img[i], cv2.COLOR_RGB2GRAY)
                    corners, ids, _ = md.make_detector().detectMarkers(gray)
                    vis = cv2.cvtColor(img[i], cv2.COLOR_RGB2BGR)
                    cv2.aruco.drawDetectedMarkers(vis, corners, ids)
                    cv2.imwrite(os.path.join(args.out, f"outlier_{n_bad}_env{i}_t{t}.png"), vis)
                    h = TAG_SIZE / 2
                    obj = np.array([[-h, h, 0.0], [h, h, 0.0], [h, -h, 0.0], [-h, -h, 0.0]])
                    for c in corners:
                        _, rv, tv, e = cv2.solvePnPGeneric(obj, c.reshape(4, 1, 2).astype(np.float64), Kc[i].astype(np.float64), None,
                                                          flags=cv2.SOLVEPNP_IPPE_SQUARE)
                        for r_, t_, e_ in zip(rv, tv, np.ravel(e)):
                            Rm = cv2.Rodrigues(r_)[0]
                            print(f"  IPPE corners={c.reshape(4, 2).round(1).tolist()} t={t_.ravel().round(4).tolist()} "
                                  f"normal_w={(Rw[i] @ Rm[:, 2]).round(3).tolist()} reproj={e_:.3f}", flush=True)
                up = float(matrix_from_quat(cube.data.root_quat_w.torch[i : i + 1])[0, 2, 2])
                cpos = cam.data.pos_w.torch if hasattr(cam.data.pos_w, "torch") else cam.data.pos_w
                print(f"OUTLIER t={t} env={i} err={float(err[i]):.3f} meas={[round(v, 3) for v in m[i].tolist()]} "
                      f"gt={[round(v, 3) for v in g[i].tolist()]} cam_dist={float((g[i] - cpos[i]).norm()):.3f} "
                      f"cube_up_z={up:.3f} k={int(tc.func._k[i])}", flush=True)
    print(f"DEBUG detections {n_det}, outliers {n_bad}")
    robot = uw.scene["robot"]
    bid = robot.find_bodies("base_link")[0][0]
    bp, bq = robot.data.body_pos_w.torch[:, bid], robot.data.body_quat_w.torch[:, bid]
    exp = bp + (matrix_from_quat(bq) @ torch.tensor(MAST_POS, device=bp.device)[:, None])[:, :, 0]
    cp = cam.data.pos_w.torch if hasattr(cam.data.pos_w, "torch") else cam.data.pos_w
    org = uw.scene.env_origins
    for i in range(4):
        print(f"DEBUG env{i} cam pos_w - origin {(cp[i] - org[i]).round(decimals=3).tolist()} expected from base {(exp[i] - org[i]).round(decimals=3).tolist()} base {(bp[i] - org[i]).round(decimals=3).tolist()}")
    if ratios:
        rr = np.array(ratios)
        print("DEBUG distance ratio (detected / true) quantiles 5/25/50/75/95:", np.percentile(rr, [5, 25, 50, 75, 95]).round(4).tolist())
    Kc = cam.data.intrinsic_matrices
    print("DEBUG K env0", (Kc.torch if hasattr(Kc, "torch") else Kc)[0].tolist())
    from pxr import Usd  # noqa: E402

    bb = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    for i in range(2):
        r = bb.ComputeWorldBound(get_current_stage().GetPrimAtPath(f"/World/envs/env_{i}/Object/TagQuad")).ComputeAlignedRange()
        c = bb.ComputeWorldBound(get_current_stage().GetPrimAtPath(f"/World/envs/env_{i}/Object")).ComputeAlignedRange()
        print(f"DEBUG env{i} TagQuad world size {[round(v, 4) for v in (r.GetMax() - r.GetMin())]} cube size {[round(v, 4) for v in (c.GetMax() - c.GetMin())]}")
    env.close()
    app.close()
    raise SystemExit(0)

res = {name: [] for name, _, _ in conds}
stats = {name: [] for name, _, cls in conds if cls is object_position_rendered}
for seed in seeds:
    first = None
    for name, params, cls in conds:
        t0 = time.time()
        r = rb.run_condition(env, policy, tc, params, seed, *lift, term_class=cls)
        first = first or r
        print(rb.summary_line(f"{name} seed={seed}", r, first, time.time() - t0), flush=True)
        rb.write_csv(os.path.join(args.out, f"r2_s{seed}_{name}.csv"), r)
        res[name].append({k: r[k].cpu() for k in ("success", "lifted", "stale_pre_frac", "ended_early")})
        if name in stats:
            t = tc.func
            stats[name].append({"seen": t.seen_at_settle.cpu(), "det_sq": t.det_sq.cpu(), "det_n": t.det_n.cpu(), "los_sq": t.los_sq.cpu()})


def cat(name, key):
    return torch.cat([x[key] for x in res[name]]).float()


summary = {"checkpoint": args.checkpoint, "num_envs": args.num_envs, "seeds": seeds, "cameras": {"mounts": args.cameras, "size": [args.width, args.height], "fx": args.fx},
           "success": {}, "paired": {}, "detection": {}}
for name, _, _ in conds:
    y = cat(name, "success")
    k, n = int(y.sum()), y.numel()
    lo, hi = rb.wilson(k, n)
    summary["success"][name] = {"rate": k / n, "ci95": [lo, hi], "n": n, "lifted_over_success": float(cat(name, "lifted")[y > 0].mean()) if k else None}
for a, b in (("Render_hand", "Mn_hand"), ("Render_hold", "Mn_hold"), ("Render_hand", "GT")):
    d = cat(a, "success") - cat(b, "success")
    m, se = float(d.mean()), float(d.std(unbiased=True) / math.sqrt(d.numel()))
    summary["paired"][f"{a} - {b}"] = {"diff": m, "ci95": [m - 1.96 * se, m + 1.96 * se]}
for name, rows in stats.items():
    seen = torch.cat([r["seen"] for r in rows]).float()
    det_sq = torch.stack([r["det_sq"] for r in rows]).sum((0, 1))
    det_n = float(sum(r["det_n"].sum() for r in rows))
    los = torch.stack([r["los_sq"] for r in rows]).sum((0, 1))
    stale = cat(name, "stale_pre_frac")
    stale = stale[~torch.isnan(stale)]
    strict = cat(name, "success") * seen
    summary["detection"][name] = {
        "seen_before_settle": float(seen.mean()),
        "strict_success": float(strict.mean()),
        "pre_grasp_detect_rate": float(1 - stale.mean()) if stale.numel() else None,
        "det_rms_xyz_m": (det_sq / max(det_n, 1)).sqrt().tolist(),
        "det_rms_3d_m": math.sqrt(float(det_sq.sum()) / max(det_n, 1)),
        "det_rms_along_perp_m": (los / max(det_n, 1)).sqrt().tolist(),
        "n_detections": det_n,
    }
with open(os.path.join(args.out, "r2_summary.json"), "w") as f:
    json.dump(summary, f, ensure_ascii=False, indent=1)
print("R2", json.dumps(summary, ensure_ascii=False))
env.close()
app.close()
