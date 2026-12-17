# P3·P4 판정. pick_mission 결과 (trials.csv·summary.json) 를 미리 정한 기준으로 가른다 (표준 라이브러리만)
"""실행:
    P3  python3 mission_judge.py p3 ~/Jazzy/Isaac/logs/pick/p3/run/<시각>
    P4  python3 mission_judge.py p4 <정답 결과 폴더> <NDT 결과 폴더> [--p2 0.98]
기준 (context-notes 2026-10-25 '판정 기준' P3·P4). 집기 = 학습 정의 성공, held (2 s 유지) 는 함께 적는다.
"""
import argparse
import csv
import json
import os

INTERLOCK = ("auto_disp_m", "cmd_vel_disp_m", "teleport_disp_m", "key_disp_m")


def load(d):
    with open(os.path.join(d, "trials.csv")) as f:
        rows = list(csv.DictReader(f))
    b = lambda v: str(v).lower() == "true"  # noqa: E731
    num = lambda v: float(v) if v not in ("", "None", None) else None  # noqa: E731
    for r in rows:
        for k in ("arrived", "in_dist", "success", "held", "stowed", "auto_rejected"):
            r[k] = b(r.get(k))
        for k in ("arrived_to_arm_s", "arm_base_disp_m", "approach_min_gap", "mrm", *INTERLOCK):
            r[k] = num(r.get(k))
    return rows


def counts(rows):
    n = len(rows)
    c = {k: sum(bool(r[k]) for r in rows) for k in ("arrived", "in_dist", "success", "held", "stowed")}
    in_d = [r for r in rows if r["in_dist"]]
    c.update(n=n, mrm=int(sum(r["mrm"] or 0 for r in rows)), success_in_dist=sum(r["success"] for r in in_d), n_in_dist=len(in_d),
             mission=sum(r["arrived"] and r["in_dist"] and r["success"] for r in rows),
             arrived_to_arm_max=max((r["arrived_to_arm_s"] for r in rows if r["arrived_to_arm_s"] is not None), default=None),
             approach_min_gap=min((r["approach_min_gap"] for r in rows if r["approach_min_gap"] is not None), default=None),
             failed=[r.get("failed") for r in rows if r.get("failed")])
    return c


def p3(args):
    rows = load(args.dirs[0])
    c = counts(rows)
    il = next((r for r in rows if r.get("auto_disp_m") is not None), None)
    c["interlock"] = {k: il[k] for k in ("auto_rejected", *INTERLOCK)} if il else None
    checks = {
        "arrived 10/10": c["arrived"] == 10 and c["n"] == 10,
        "in distribution 10/10": c["in_dist"] == 10,
        "pick >= 9/10": c["success"] >= 9,
        "interlock 4 tests base motion <= 1 mm (AUTO rejected)": bool(il) and il["auto_rejected"] and all(il[k] <= 0.001 for k in INTERLOCK),
        "arrived -> arm start <= 3 s (sim)": c["arrived_to_arm_max"] is not None and c["arrived_to_arm_max"] <= 3.0,
        "MRM 0": c["mrm"] == 0,
    }
    return c, checks


def p4(args):
    out, checks = {}, {}
    for mode, d in zip(("truth", "ndt"), args.dirs):
        c = counts(load(d))
        out[mode] = c
        rate_in = c["success_in_dist"] / c["n_in_dist"] if c["n_in_dist"] else 0.0
        c["success_in_dist_rate"] = rate_in
        checks[f"{mode} arrived 100%"] = c["arrived"] == c["n"] == 30
        checks[f"{mode} in distribution >= {95 if mode == 'truth' else 90}%"] = c["in_dist"] / c["n"] >= (0.95 if mode == "truth" else 0.90)
        checks[f"{mode} pick in distribution >= P2 - 5%p ({args.p2 - 0.05:.3f})"] = rate_in >= args.p2 - 0.05
        checks[f"{mode} mission >= 85%"] = c["mission"] / c["n"] >= 0.85
        checks[f"{mode} no table contact (approach gap > 0)"] = c["approach_min_gap"] is not None and c["approach_min_gap"] > 0.0
    return out, checks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("p3", "p4"))
    ap.add_argument("dirs", nargs="+", help="pick_mission 결과 폴더 (p4 는 정답, NDT 순서)")
    ap.add_argument("--p2", type=float, default=0.98, help="P4. P2 200회 성공률")
    args = ap.parse_args()
    args.dirs = [os.path.expanduser(d) for d in args.dirs]
    rep, checks = p3(args) if args.stage == "p3" else p4(args)
    print(json.dumps(rep, ensure_ascii=False, indent=1, default=str))
    for k, ok in checks.items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {k}")
    ok = all(checks.values())
    print("판정:", "통과" if ok else "실패")
    with open(os.path.join(args.dirs[0], f"{args.stage}_judge.json"), "w") as f:
        json.dump({"report": rep, "checks": checks, "pass": ok}, f, ensure_ascii=False, indent=1, default=str)


if __name__ == "__main__":
    main()
