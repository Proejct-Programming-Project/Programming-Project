# P1·P2 판정. 장면 앱 재생 결과 (episodes.csv·traj.npz) 를 Isaac Lab 같은 에피소드 (CSV·_traj.npz) 와 짝으로 비교해 미리 정한 기준으로 가른다 (numpy 만)
"""실행:
    P1a  python3 p1_compare.py --scene ~/Jazzy/Isaac/logs/pick/p1/p1a --lab-traj ~/Jazzy/Isaac/logs/pick/p1/lab_cpuB_mission_s101_GT_traj.npz
    P1b  python3 p1_compare.py --scene ~/Jazzy/Isaac/logs/pick/p1/p1b --p1a ~/Jazzy/Isaac/logs/pick/p1/p1a
    P2   python3 p1_compare.py --scene ~/Jazzy/Isaac/logs/pick/p2/fsm_detect --p1b ~/Jazzy/Isaac/logs/pick/p1/p1b_v2 \
             --probe ~/Jazzy/Isaac/logs/pick/p2/probe_stow
기준 (context-notes 2026-10-25 '판정 기준', 'P1 측정 정의 보충').
"""
import argparse
import csv
import json
import math
import os

import numpy as np

PP = 0.01


def load_eps(d):
    with open(os.path.join(d, "episodes.csv")) as f:
        rows = list(csv.DictReader(f))
    num = lambda v: float(v) if v not in ("True", "False") else float(v == "True")  # noqa: E731
    return {k: np.array([num(r[k]) for r in rows]) for k in rows[0] if k != "reason"}


def paired(a, b):
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    se = d.std(ddof=1) / math.sqrt(len(d)) if len(d) > 1 else 0.0
    return {"diff": float(d.mean()), "ci95": [float(d.mean() - 1.96 * se), float(d.mean() + 1.96 * se)], "n": len(d)}


def p1a(args):
    e = load_eps(args.scene)
    rep = {"success": float(e["success"].mean()), "lab_success": float(e["lab_success"].mean()),
           "paired": paired(e["success"], e["lab_success"]), "lifted": float(e["lifted"].mean()),
           "ended_early": int(e["ended_early"].sum()), "drift_mm_max": float(e["drift_mm"].max())}
    t = np.load(os.path.join(args.scene, "traj.npz"))
    lab = np.load(os.path.expanduser(args.lab_traj))
    env = t["env"].astype(int)
    n_t = min(t["obs"].shape[1], lab["obs"].shape[1])
    d = t["obs"][:, :n_t, :7] - lab["obs"][env, :n_t, :7]  # 팔 7 관절 (기본 자세 대비 위치) [rad]
    per_ep = np.sqrt((d**2).mean(axis=(1, 2)))
    rep.update(traj_rms=float(np.sqrt((d**2).mean())), traj_rms_ep_max=float(per_ep.max()), traj_rms_ep_argmax=int(env[per_ep.argmax()]),
               traj_rms_by_t=np.sqrt((d**2).mean(axis=(0, 2))).round(5).tolist(),
               obj_rms=float(np.sqrt(((t["obs"][:, :n_t, 18:21] - lab["obs"][env, :n_t, 18:21]) ** 2).mean())),
               act_rms_t0=float(np.sqrt(((t["act"][:, 0] - lab["act"][env, 0]) ** 2).mean())))
    p = rep["paired"]
    rep["checks"] = {
        "success >= lab - 5%p": rep["success"] >= rep["lab_success"] - 5 * PP,
        "paired ci low > -8%p": p["ci95"][0] > -8 * PP,
        "traj rms <= 0.02 rad": rep["traj_rms"] <= 0.02,
        "base drift <= 2 mm": rep["drift_mm_max"] <= 2.0,
    }
    return rep


def p1b(args):
    e, a = load_eps(args.scene), load_eps(args.p1a)
    rep = {"success": float(e["success"].mean()), "p1a_success": float(a["success"].mean()), "held": float(e["held"].mean()),
           "clr_aabb_unfold_min": float(e["clr_aabb_unfold"].min()), "clr_aabb_fold_min": float(e["clr_aabb_fold"].min()),
           "clr_pts_unfold_min": float(e["clr_pts_unfold"].min()), "clr_pts_fold_min": float(e["clr_pts_fold"].min()),
           "cube_move_mm_max": float(np.nanmax(e["cube_move_mm"])), "stow_err_max": float(e["stow_err"].max()),
           "t_done_max": float(e["t_done"].max()), "t_done_mean": float(e["t_done"].mean()), "t_stowed_max": float(e["t_stowed"].max())}
    if len(e["ep"]) == len(a["ep"]) and np.array_equal(e["env"], a["env"]):
        rep["paired_vs_p1a"] = paired(e["success"], a["success"])
    rep["checks"] = {
        "success >= p1a - 2%p": rep["success"] >= rep["p1a_success"] - 2 * PP,
        "unfold/fold aabb clearance >= 5 cm": min(rep["clr_aabb_unfold_min"], rep["clr_aabb_fold_min"]) >= 0.05,
        "cube move before policy <= 1 mm": rep["cube_move_mm_max"] <= 1.0,
        "stow error <= 1e-3 rad": rep["stow_err_max"] <= 1e-3,
        "attempt (start -> DONE) <= 12 s": rep["t_done_max"] <= 12.0,
    }
    return rep


def p2(args):
    e, b = load_eps(args.scene), load_eps(args.p1b)
    probe = json.load(open(os.path.join(args.probe, "probe_summary.json")))
    rep = {"probe": {k: probe[k] for k in ("positions", "seen_frac", "frame_det_rate", "err_rms_mm", "reproj_p95_px", "reproj_max_px", "arm")},
           "success": float(e["success"].mean()), "p1b_success": float(b["success"].mean()), "held": float(e["held"].mean()),
           "started_blind": int(e["started_blind"].sum()), "t_first_det_max": float(np.nanmax(e["t_first_det"])),
           "det_err_rms_mm_median": float(np.nanmedian(e["det_err_rms_mm"])),
           "rtf": float(np.nansum(e["t_stowed"]) / e["wall_s"].sum()),
           "failures": [int(v) for v in e["env"][e["success"] == 0]]}
    if np.array_equal(e["env"], b["env"]):
        rep["paired_vs_p1b"] = paired(e["success"], b["success"])
    pr = rep["probe"]
    rep["checks"] = {
        "probe seen >= 97%": pr["seen_frac"] >= 0.97,
        "probe 3D RMS <= 30 mm": pr["err_rms_mm"] <= 30.0,
        "probe reprojection p95 <= 1 px": pr["reproj_p95_px"] <= 1.0,
        "success >= p1b - 3%p": rep["success"] >= rep["p1b_success"] - 3 * PP,
        "no policy start before first detection": rep["started_blind"] == 0,
    }
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True, help="장면 앱 --out 폴더")
    ap.add_argument("--lab-traj", help="P1a. Isaac Lab --dump_traj npz")
    ap.add_argument("--p1a", help="P1b. P1a 장면 앱 폴더")
    ap.add_argument("--p1b", help="P2. P1b (정답 TF, 같은 탁자·순서) 장면 앱 폴더")
    ap.add_argument("--probe", help="P2. 탐침 폴더 (probe_summary.json)")
    args = ap.parse_args()
    args.scene = os.path.expanduser(args.scene)
    for k in ("p1a", "p1b", "probe"):
        if getattr(args, k):
            setattr(args, k, os.path.expanduser(getattr(args, k)))
    rep = p2(args) if args.p1b else (p1b(args) if args.p1a else p1a(args))
    for k, v in rep.items():
        if k not in ("checks", "traj_rms_by_t"):
            print(f"  {k}: {v}")
    for k, ok in rep["checks"].items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {k}")
    rep["pass"] = all(rep["checks"].values())
    print("판정:", "통과" if rep["pass"] else "실패")
    with open(os.path.join(args.scene, "p1_compare.json"), "w") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))


if __name__ == "__main__":
    main()
