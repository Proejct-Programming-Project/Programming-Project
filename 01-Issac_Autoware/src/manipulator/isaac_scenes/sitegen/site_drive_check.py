# site_drive 결과 (drive.csv·summary.json·run.log) 를 미리 정한 주행 기준으로 판정한다 (Kit 없음)
"""실행: python3 site_drive_check.py <결과 폴더> [--paths <site/paths.npz>] [--run-log <run.log>]

기준 (context-notes 2026-11-06 절, 결과 전에 고정).
- 경로 진행 ≥ 99%, 끝점 ≤ 1.0 m.
- 횡오차 (t ≥ 2 s 이고 정지 명령 전) p95 ≤ 0.10 m, 최대 ≤ 0.25 m.
- 로봇 외곽 (±0.48, ±0.3965) 과 연석 선 (paths.npz 의 curb_xy) 의 최소 간격 ≥ 1.0 m (paths 가 있을 때만).
- 1 s 창 (60 step) 마다 |Σ 명령 world 속도·dt − 실제 이동| 최대 ≤ 0.05 m. 한 바퀴 누적 비 (실제/명령 이동) 는 기록만.
- 팔 관절 오차 최대 ≤ 0.01 rad, run.log 의 PhysX [Error] 0, ready ≤ 600 s, 주행 wall ≤ 2700 s. RTF 는 기록만.
결과는 <폴더>/drive_check.json 이고, 모두 통과면 종료 코드 0 이다.
"""
import argparse
import json
import os
import re
import sys

import numpy as np
from scipy.spatial import cKDTree

DT = 1.0 / 60.0
FOOT = (0.48, 0.3965)  # Autoware 차량 외형 반길이·반폭 [m]


def rect_points(step=0.05):
    """몸체 좌표 외곽 둘레 점."""
    hx, hy = FOOT
    xs = np.arange(-hx, hx + 1e-9, step)
    ys = np.arange(-hy, hy + 1e-9, step)
    return np.vstack([np.column_stack([xs, np.full_like(xs, -hy)]), np.column_stack([xs, np.full_like(xs, hy)]),
                      np.column_stack([np.full_like(ys, -hx), ys]), np.column_stack([np.full_like(ys, hx), ys])])


def curb_clearance(d, curb_xy, every=3):
    """로봇 외곽 둘레 점과 연석 점열 (0.05 m 간격) 의 최소 거리와 그때의 행."""
    tree = cKDTree(curb_xy)
    body = rect_points()
    best, at = np.inf, -1
    for i in range(0, len(d["t"]), every):
        c, s = np.cos(d["th"][i]), np.sin(d["th"][i])
        pts = np.column_stack([d["x"][i] + c * body[:, 0] - s * body[:, 1], d["y"][i] + s * body[:, 0] + c * body[:, 1]])
        m = float(tree.query(pts)[0].min())
        if m < best:
            best, at = m, i
    return best, at


def window_slip(d, n=60):
    """1 s 창마다 명령 적분과 실제 이동의 차 최대 [m], 누적 비 (실제 경로 길이 / 명령 경로 길이)."""
    cw = np.column_stack([d["cmd_wx"], d["cmd_wy"]]) * DT
    p = np.column_stack([d["x"], d["y"]])
    if len(p) <= n:
        return float("nan"), float("nan")
    cs = np.vstack([[0.0, 0.0], np.cumsum(cw, axis=0)])
    pred = cs[n:len(p)] - cs[:len(p) - n]
    act = p[n:] - p[:-n]
    slip = float(np.max(np.linalg.norm(pred - act, axis=1)))
    ratio = float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)) / max(np.sum(np.linalg.norm(cw[:-1], axis=1)), 1e-9))
    return slip, ratio


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--paths", default=None)
    ap.add_argument("--run-log", default=None)
    args = ap.parse_args()
    raw = np.genfromtxt(os.path.join(args.out, "drive.csv"), delimiter=",", names=True)
    d = {k: np.asarray(raw[k], float) for k in raw.dtype.names}
    sm = json.load(open(os.path.join(args.out, "summary.json")))

    moving = (d["t"] >= 2.0) & (d["vx"] > 1e-6)
    e = np.abs(d["e"][moving])
    slip, ratio = window_slip(d)
    rep = {
        "progress_ratio": sm["progress"] / sm["path_length"], "end_dist": sm["end_dist"],
        "e_p95": float(np.percentile(e, 95)) if e.size else float("nan"), "e_max": float(e.max()) if e.size else float("nan"),
        "slip_1s_max": slip, "travel_ratio": ratio, "arm_err_max": float(np.max(d["arm_err"])),
        "ready_s": sm["ready_s"], "wall_s": sm["wall_s"], "rtf": sm["rtf"], "sim_s": sm["sim_s"],
        "path_length": sm["path_length"],
    }
    checks = {
        "진행 ≥ 99%": rep["progress_ratio"] >= 0.99,
        "끝점 ≤ 1.0 m": rep["end_dist"] <= 1.0,
        "횡오차 p95 ≤ 0.10 m": rep["e_p95"] <= 0.10,
        "횡오차 최대 ≤ 0.25 m": rep["e_max"] <= 0.25,
        "1 s 창 이동 차 ≤ 0.05 m": slip <= 0.05,
        "팔 관절 오차 ≤ 0.01 rad": rep["arm_err_max"] <= 0.01,
        "ready ≤ 600 s": rep["ready_s"] <= 600.0,
        "주행 wall ≤ 2700 s": rep["wall_s"] <= 2700.0,
    }
    if args.paths:
        pz = np.load(os.path.expanduser(args.paths))
        clr, at = curb_clearance(d, pz["curb_xy"])
        rep["curb_clearance_min"], rep["curb_clearance_at"] = clr, [float(d["x"][at]), float(d["y"][at])]
        checks["연석 간격 ≥ 1.0 m"] = clr >= 1.0
    if args.run_log:
        txt = open(args.run_log, errors="replace").read().splitlines()
        errs = [ln for ln in txt if "[Error]" in ln and re.search(r"physx|PhysX|omni\.physics", ln)]
        rep["physx_errors"], rep["physx_error_sample"] = len(errs), errs[:5]
        checks["PhysX [Error] 0"] = len(errs) == 0
    rep["checks"] = checks
    rep["pass"] = all(checks.values())
    with open(os.path.join(args.out, "drive_check.json"), "w") as f:
        json.dump(rep, f, indent=1, ensure_ascii=False, default=str)
    for k, ok in checks.items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {k}")
    print(json.dumps({k: v for k, v in rep.items() if k not in ("checks", "physx_error_sample")}, ensure_ascii=False, default=str))
    print("판정:", "통과" if rep["pass"] else "실패")
    sys.exit(0 if rep["pass"] else 1)


if __name__ == "__main__":
    main()
