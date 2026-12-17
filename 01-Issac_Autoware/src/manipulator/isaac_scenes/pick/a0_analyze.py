# A0 판정. run_a0.sh 의 drive_test 결과 (정답 궤적·계획 경로·정차 창·구간 키) 로 탁자 앞 정차 틈, 접근 중 최소 틈, 경로·탁자 교차, 끝 회전, NDT e_loc 를 낸다 (numpy 만)
"""실행: python3 a0_analyze.py ~/Jazzy/Isaac/logs/pick/a0   (아래에 truth_table, ndt_table, ndt_notable 폴더)
기준 (context-notes 2026-10-25 '판정 기준' A0, 'A0 측정 정의').
"""
import csv
import glob
import json
import math
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pick_geometry as pg  # noqa: E402

SCENARIO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config", "pick_g2.yaml")


def _num(v):
    try:
        return float(v) if v not in ("", "None") else np.nan
    except ValueError:  # 구간 이름 같은 글자 열
        return np.nan


def read_csv(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([_num(r[k]) for r in rows]) for k in (rows[0] if rows else {})}


def run_metrics(d, table):
    """drive_test 결과 폴더 하나 (G2 구간 하나)."""
    s = json.load(open(os.path.join(d, "summary.json")))
    leg = s["legs"][0] if s.get("legs") else {}
    out = {"dir": d, "arrived": bool(leg.get("arrived")), "failed": leg.get("failed"), "mrm": int(leg.get("mrm_count") or 0),
           "final_rotation_deg": leg.get("final_rotation_deg"), "aborted": s.get("aborted")}
    T = read_csv(os.path.join(d, "trajectory.csv"))
    if len(T.get("t", [])):
        gaps = [pg.footprint_table_distance(table, x, y, yaw) for x, y, yaw in zip(T["x"], T["y"], T["yaw"])]
        out["approach_min_gap"] = float(min(gaps))
    stops = read_csv(os.path.join(d, "stops.csv")) if os.path.exists(os.path.join(d, "stops.csv")) else {}
    if len(stops.get("t0", [])) and len(T.get("t", [])):
        w = (T["t"] >= stops["t0"][0]) & (T["t"] <= stops["t1"][0])
        x, y = T["x"][w].mean(), T["y"][w].mean()
        yaw = math.atan2(np.sin(T["yaw"][w]).mean(), np.cos(T["yaw"][w]).mean())
        rel = pg.stop_relation(table, x, y, yaw)
        out.update(stop_pose=[float(x), float(y), math.degrees(yaw)], stop_gap=rel["gap"], stop_heading_deg=math.degrees(rel["heading"]),
                   stop_lateral=rel["lateral"], e_loc_lon=float(stops["e_loc_lon_m"][0]), e_loc_lat=float(stops["e_loc_lat_m"][0]),
                   e_loc_yaw_deg=float(stops["e_loc_yaw_deg"][0]))
    plan_path = os.path.join(d, "plan.csv")
    if os.path.exists(plan_path):
        P = read_csv(plan_path)
        poses = np.column_stack([P["x"], P["y"], P["yaw"]]) if len(P.get("x", [])) else np.zeros((0, 3))
        out["plan_hits_table"] = pg.path_hits_table(table, poses) is not None
        out["plan_min_gap"] = float(min(pg.footprint_table_distance(table, *p) for p in poses)) if len(poses) else None
    return out


def condition(root, name, table):
    runs = sorted(glob.glob(os.path.join(root, name, "runs", "*", "*", "summary.json")))
    return [run_metrics(os.path.dirname(p), table) for p in runs]


def p95_abs(v):
    v = np.abs(np.asarray([x for x in v if x is not None and np.isfinite(x)], dtype=float))
    return float(np.percentile(v, 95)) if len(v) else float("nan")


def main():
    root = os.path.expanduser(sys.argv[1])
    sc = yaml.safe_load(open(SCENARIO))
    t = sc["table"]
    table = pg.Table(t["center"], t["yaw_deg"], *t["size"])
    rep = {}
    for name in ("truth_table", "ndt_table", "ndt_notable"):
        rs = condition(root, name, table)
        if not rs:
            continue
        g = [r.get("stop_gap") for r in rs]
        rep[name] = {
            "runs": len(rs), "arrived": sum(r["arrived"] for r in rs), "mrm": sum(r["mrm"] for r in rs),
            "stop_gap": [None if v is None else round(v, 4) for v in g],
            "stop_gap_in_range": sum(v is not None and 0.03 <= v <= 0.10 for v in g),
            "approach_min_gap": min((r.get("approach_min_gap", np.inf) for r in rs), default=None),
            "plan_hits_table": sum(bool(r.get("plan_hits_table")) for r in rs),
            "plan_min_gap": min((r["plan_min_gap"] for r in rs if r.get("plan_min_gap") is not None), default=None),
            "final_rotation_deg_max": max((r["final_rotation_deg"] or 0.0 for r in rs), default=None),
            "e_loc_lon_p95": p95_abs(r.get("e_loc_lon") for r in rs),
            "stop_heading_deg": [round(r.get("stop_heading_deg", float("nan")), 2) for r in rs],
            "stop_lateral": [round(r.get("stop_lateral", float("nan")), 4) for r in rs],
            "runs_detail": rs,
        }
    checks = {}
    if "truth_table" in rep and "ndt_table" in rep:
        a, b = rep["truth_table"], rep["ndt_table"]
        checks.update({
            "arrived 18/18": a["arrived"] + b["arrived"] == 18 and a["runs"] + b["runs"] == 18,
            "stop gap in [0.03, 0.10] truth 9/9": a["stop_gap_in_range"] == 9,
            "stop gap in [0.03, 0.10] ndt >= 8/9": b["stop_gap_in_range"] >= 8,
            "approach min gap > 0.01 m": min(a["approach_min_gap"], b["approach_min_gap"]) > 0.01,
            "plan/table intersections 0": a["plan_hits_table"] + b["plan_hits_table"] == 0,
            "final rotation <= 2 deg": max(a["final_rotation_deg_max"], b["final_rotation_deg_max"]) <= 2.0,
            "ndt e_loc lon p95 <= 2.0 cm": b["e_loc_lon_p95"] <= 0.02,
            "mrm 0": a["mrm"] + b["mrm"] == 0,
        })
    if "ndt_table" in rep and "ndt_notable" in rep:
        checks["ndt e_loc lon p95 table - notable <= 0.5 cm"] = abs(rep["ndt_table"]["e_loc_lon_p95"] - rep["ndt_notable"]["e_loc_lon_p95"]) <= 0.005
    for name, r in rep.items():
        print(f"[{name}] " + ", ".join(f"{k}={v}" for k, v in r.items() if k != "runs_detail"))
    for k, ok in checks.items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {k}")
    rep["checks"] = checks
    rep["pass"] = bool(checks) and all(checks.values())
    print("판정:", "통과" if rep["pass"] else "실패 또는 미완")
    with open(os.path.join(root, "a0_summary.json"), "w") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))


if __name__ == "__main__":
    main()
