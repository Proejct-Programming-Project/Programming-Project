# R3 평가 CSV·학습 로그·R2 요약으로 실행 전에 고정한 판정 C0–C6 (context-notes 2026-10-24 'R3 평가 규칙') 을 내는 분석 (CPU, numpy 만)
# 실행: python r3_analyze.py --eval_dir ~/Jazzy/Isaac/logs/r3 --train_logs ~/Jazzy/Isaac/logs/train --r2 <r2_summary.json> --out r3_summary.json
import argparse
import glob
import json
import math
import os
import re

import numpy as np

PP = 0.01
HEADING_BINS = (-30.0, -10.0, 10.0, 30.0)
BEARING_BINS = (-55.0, -18.0, 18.0, 55.0)
YAW_BINS = (-45.0, -15.0, 15.0, 45.0)


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def load(eval_dir):
    """'{kind}_t{학습 seed}[_h]_s{평가 seed}_{조건}.csv' → {(kind, t, set, s, cond): {열: 배열}}."""
    data = {}
    for path in sorted(glob.glob(os.path.join(eval_dir, "*_t*_s*_*.csv"))):
        m = re.match(r"(gt|marker)_t(\d+)(_h)?_s(\d+)_(.+)\.csv$", os.path.basename(path))
        if not m:
            continue
        rows = np.genfromtxt(path, delimiter=",", names=True)
        key = (m.group(1), int(m.group(2)), "harsh" if m.group(3) else "main", int(m.group(4)), m.group(5))
        data[key] = {k: np.asarray(rows[k], dtype=float) for k in rows.dtype.names}
    return data


def pooled(data, kind, set_, cond, col="success", mask_fn=None):
    parts = []
    for (k, t, st, s, c), d in sorted(data.items()):
        if k == kind and st == set_ and c == cond:
            v = d[col]
            parts.append(v[mask_fn(d)] if mask_fn else v)
    return np.concatenate(parts) if parts else np.array([])


def rate(v):
    k, n = int(v.sum()), len(v)
    lo, hi = wilson(k, n) if n else (math.nan, math.nan)
    return {"rate": k / n if n else math.nan, "ci95": [lo, hi], "n": n}


def paired(data, set_, cond_a, kind_a, cond_b, kind_b):
    """같은 학습 seed·평가 seed 의 env 끼리 짝지은 차 (a − b) 의 평균·구간·학습 seed 별 평균."""
    ds, per_t = [], {}
    for (k, t, st, s, c), d in sorted(data.items()):
        if k == kind_a and st == set_ and c == cond_a:
            other = data.get((kind_b, t, st, s, cond_b))
            if other is None:
                continue
            diff = d["success"] - other["success"]
            ds.append(diff)
            per_t.setdefault(t, []).append(diff)
    v = np.concatenate(ds)
    se = v.std(ddof=1) / math.sqrt(len(v))
    return {"diff": float(v.mean()), "ci95": [float(v.mean() - 1.96 * se), float(v.mean() + 1.96 * se)],
            "per_train_seed": {t: float(np.concatenate(x).mean()) for t, x in sorted(per_t.items())}, "n": len(v)}


def bins(v_deg, edges):
    return np.clip(np.digitize(v_deg, edges[1:-1]), 0, len(edges) - 2)


def train_checks(train_logs):
    """학습 로그마다 value loss 의 inf/nan 줄 수와 마지막 행동 잡음 std."""
    out = {}
    for path in sorted(glob.glob(os.path.join(train_logs, "rb_*_s*.log"))):
        txt = open(path, errors="ignore").read()
        bad = len(re.findall(r"Mean value loss:\s*(inf|nan)", txt))
        std = re.findall(r"Mean action std:\s*([0-9.]+)", txt)  # rsl_rl 5.4.1 로그 형식
        its = re.findall(r"Learning iteration (\d+)/(\d+)", txt)
        out[os.path.basename(path)] = {"value_loss_inf_nan": bad, "last_noise_std": float(std[-1]) if std else None,
                                       "last_iteration": f"{its[-1][0]}/{its[-1][1]}" if its else None}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_dir", required=True)
    ap.add_argument("--train_logs", required=True)
    ap.add_argument("--r2", default=None, help="verify_r2.py 의 r2_summary.json (C6)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    data = load(a.eval_dir)
    rep = {"files": len(data), "rates": {}, "criteria": {}}
    for kind in ("gt", "marker"):
        for set_, conds in (("main", ("GT", "Mn_hand", "Mn_hold", "Mp_hand", "Mp_hold", "Robot_hand")), ("harsh", ("GT", "Mn_hand", "X_hold"))):
            for cond in conds:
                v = pooled(data, kind, set_, cond)
                if len(v):
                    rep["rates"][f"{kind}/{set_}/{cond}"] = rate(v)
                    early = pooled(data, kind, set_, cond, "ended_early") if "ended_early" in next(iter(data.values())) else None
                    if early is not None and v.sum():
                        # 서술용 (판정 아님). 성공한 에피소드 중 시간 전에 끝난 (큐브를 떨어뜨린) 비율
                        rep["rates"][f"{kind}/{set_}/{cond}"]["drop_after_success"] = float(early[v > 0].mean())
    print(f"R3 분석 | 파일 {rep['files']}개")
    for k, v in rep["rates"].items():
        extra = f"  성공 뒤 떨어뜨림 {100 * v['drop_after_success']:.1f}%" if "drop_after_success" in v else ""
        print(f"  {k:26s} {100 * v['rate']:6.2f}%  [{100 * v['ci95'][0]:.2f}, {100 * v['ci95'][1]:.2f}]  n={v['n']}{extra}")
    try:
        r = rep["rates"]
        c0 = r["marker/main/Mn_hand"]["rate"] >= 0.90 and r["marker/main/Mn_hold"]["rate"] >= 0.85
        rep["criteria"]["C0 목표 (Marker Mn_hand ≥ 90%, Mn_hold ≥ 85%)"] = {"pass": bool(c0), "Mn_hand": r["marker/main/Mn_hand"], "Mn_hold": r["marker/main/Mn_hold"]}
        c1v = r["marker/main/Mn_hand"]["rate"] - r["gt/main/GT"]["rate"]
        rep["criteria"]["C1 (Marker Mn_hand ≥ GT 정책 GT − 5%p)"] = {"pass": bool(c1v >= -5 * PP), "diff": c1v}
        succ = pooled(data, "marker", "main", "Mn_hand")
        lifted = pooled(data, "marker", "main", "Mn_hand", "lifted")
        c2v = float(lifted[succ > 0].mean()) if succ.sum() else math.nan
        rep["criteria"]["C2 (성공 중 닫힌 그리퍼로 든 비율 ≥ 95%)"] = {"pass": bool(c2v >= 0.95), "value": c2v}
        p3 = paired(data, "harsh", "X_hold", "marker", "X_hold", "gt")
        signs = [np.sign(v) for v in p3["per_train_seed"].values()]
        c3 = p3["diff"] >= 5 * PP and p3["ci95"][0] > 0 and len(set(signs)) == 1 and signs[0] > 0
        rep["criteria"]["C3 (harsh X_hold 에서 Marker − GT 정책 ≥ 5%p, 확실)"] = {"pass": bool(c3), **p3}
        tc = train_checks(a.train_logs)
        # std 줄을 못 찾거나 정책 6개 로그가 다 없으면 통과로 치지 않는다
        runs = {k: v for k, v in tc.items() if re.match(r"rb_(gt|marker_ft)_s\d", k)}
        ok4 = len(runs) == 6 and all(v["value_loss_inf_nan"] == 0 and v["last_noise_std"] is not None and v["last_noise_std"] < 1.0
                                     for v in runs.values())
        rep["criteria"]["C4 (value loss inf/nan 없음, 마지막 잡음 std < 1)"] = {"pass": bool(ok4), "logs": tc}
        d5, overall = {}, r["marker/main/Mn_hand"]["rate"]
        worst = 1.0
        for col, edges in (("heading", HEADING_BINS), ("bearing", BEARING_BINS), ("yaw", YAW_BINS)):
            deg = np.degrees(pooled(data, "marker", "main", "Mn_hand", col))
            b = bins(deg, edges)
            rates = [float(succ[b == i].mean()) for i in range(len(edges) - 1)]
            d5[col] = {"edges_deg": list(edges), "rates": rates, "n": [int((b == i).sum()) for i in range(len(edges) - 1)]}
            worst = min(worst, *rates)
        rep["criteria"]["C5 (방향·방위·yaw 칸 모두 ≥ 전체 − 10%p)"] = {"pass": bool(worst >= overall - 10 * PP), "overall": overall, "worst_bin": worst, "bins": d5}
        if a.r2 and os.path.exists(a.r2):
            r2 = json.load(open(a.r2))
            s = r2["success"]
            diff = s["Render_hand"]["rate"] - s["Mn_hand"]["rate"]
            rep["criteria"]["C6 (실제 검출 Render_hand ≥ 모형 Mn_hand − 5%p)"] = {
                "pass": bool(diff >= -5 * PP), "diff": diff, "paired": r2["paired"], "detection": r2["detection"], "success": s}
    except (KeyError, ValueError) as e:
        rep["criteria"]["판정"] = {"pass": False, "자료 없음": str(e)}
    for k, v in rep["criteria"].items():
        brief = {kk: vv for kk, vv in v.items() if kk in ("diff", "value", "ci95", "per_train_seed", "overall", "worst_bin")}
        print(f"  {'통과' if v['pass'] else '실패'} {k} {json.dumps(brief, ensure_ascii=False)}")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(rep, f, ensure_ascii=False, indent=1, default=float)


if __name__ == "__main__":
    main()
