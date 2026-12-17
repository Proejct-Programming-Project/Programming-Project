# P0 장면 앱 등가 평가 CSV 로 구성별 성공률, 기준 (cpuA) 과의 짝 차, 미리 정한 규칙의 장면 앱 dt 결정을 내는 분석 (numpy 만)
# 실행: python3 p0_analyze.py ~/Jazzy/Isaac/logs/pick/p0
import glob
import json
import math
import os
import sys

import numpy as np

PP = 0.01


def load(d, cfg, cond):
    """평가 seed 순서로 이어 붙인 env 별 성공 (같은 seed 는 같은 env 배치라 구성끼리 짝이 된다)."""
    parts = []
    for path in sorted(glob.glob(os.path.join(d, f"{cfg}_s*_{cond}.csv"))):
        rows = np.genfromtxt(path, delimiter=",", names=True)
        parts.append(np.asarray(rows["success"], dtype=float))
    return np.concatenate(parts) if parts else np.array([])


def paired(a, b):
    d = a - b
    se = d.std(ddof=1) / math.sqrt(len(d))
    return {"diff": float(d.mean()), "ci95": [float(d.mean() - 1.96 * se), float(d.mean() + 1.96 * se)], "n": len(d)}


def main():
    d = sys.argv[1]
    rep = {"rates": {}, "paired_vs_cpuA": {}, "decision": None}
    for cond in ("GT", "Mn_hand"):
        base = load(d, "cpuA", cond)
        for cfg in ("gpuA", "cpuA", "cpuB", "cpuC"):
            v = load(d, cfg, cond)
            if len(v):
                rep["rates"][f"{cfg}/{cond}"] = float(v.mean())
                if cfg != "cpuA" and len(base) == len(v):
                    rep["paired_vs_cpuA"][f"{cfg}/{cond}"] = paired(v, base)
    r, p = rep["rates"], rep["paired_vs_cpuA"]
    # 규칙 (context-notes 'P0', 판정은 GT 조건)
    if r["cpuA/GT"] < r["gpuA/GT"] - 3 * PP:
        rep["decision"] = "STOP: CPU 물리 기준이 GPU 보다 3%p 넘게 낮다"
    elif p["cpuB/GT"]["diff"] >= -3 * PP and p["cpuB/GT"]["ci95"][0] > -4 * PP:
        rep["decision"] = "B: 장면 앱 물리 1/60 유지, 정책 매 물리 step (60 Hz, 360 step)"
    elif p["cpuC/GT"]["diff"] >= -3 * PP and p["cpuC/GT"]["ci95"][0] > -4 * PP:
        rep["decision"] = "C: 장면 앱 물리 1/120, 정책 2 step 마다 (60 Hz)"
    else:
        rep["decision"] = "A: 장면 앱 물리 0.01, 정책 2 step 마다 (50 Hz, 학습과 같음)"
    for k, v in r.items():
        extra = p.get(k)
        print(f"  {k:14s} {100 * v:6.2f}%" + (f"  cpuA 대비 {100 * extra['diff']:+.2f}%p [{100 * extra['ci95'][0]:+.2f}, {100 * extra['ci95'][1]:+.2f}]" if extra else ""))
    print("P0 결정:", rep["decision"])
    with open(os.path.join(d, "p0_summary.json"), "w") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
