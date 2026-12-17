# Kit·GPU 없이 합성 평가 CSV·학습 로그로 R3 판정 분석 (scripts/r3_analyze.py) 이 기준 C0–C5 를 규칙대로 내는지 확인하는 시험 (직접 실행)
# 실행: python3 tests/test_r3_analyze.py (numpy 만 쓴다)
import contextlib
import io
import json
import math
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import r3_analyze as ra  # noqa: E402

N = 4096
MAIN = ("GT", "Mn_hand", "Mn_hold", "Mp_hand", "Mp_hold", "Robot_hand")
HARSH = ("GT", "Mn_hand", "X_hold")
COLS = ["env", "success", "lifted", "heading", "bearing", "radius", "yaw"]


def write(path, success, lifted, info):
    with open(path, "w") as f:
        f.write(",".join(COLS) + "\n")
        for i in range(len(success)):
            f.write(f"{i},{int(success[i])},{int(lifted[i])},{info[i, 0]:.5f},{info[i, 1]:.5f},{info[i, 2]:.5f},{info[i, 3]:.5f}\n")


def make(tmp, rates, bin_drop=None):
    """rates[(kind, set, cond)] = 성공 확률. 같은 학습·평가 seed 면 env 공통 난수 u 로 짝을 맞춘다. bin_drop 은 marker 의 한 정차 방향 칸 하락."""
    rng = np.random.default_rng(0)
    for t in (1, 2, 3):
        for s in (101, 102):
            info = np.stack([rng.uniform(-math.radians(30), math.radians(30), N), rng.uniform(-math.radians(55), math.radians(55), N),
                             rng.uniform(0.38, 0.6, N), rng.uniform(-math.pi / 4, math.pi / 4, N)], 1)
            u = rng.random(N)
            for kind in ("gt", "marker"):
                for set_, conds in (("main", MAIN), ("harsh", HARSH)):
                    for c in conds:
                        p = np.full(N, rates.get((kind, set_, c), 0.95))
                        if bin_drop is not None and kind == "marker" and set_ == "main" and c == "Mn_hand":
                            p = np.where(info[:, 0] > math.radians(10), p - bin_drop, p)
                        succ = u < p
                        name = f"{kind}_t{t}{'_h' if set_ == 'harsh' else ''}_s{s}_{c}.csv"
                        write(os.path.join(tmp, name), succ, succ, info)
    logs = os.path.join(tmp, "logs")
    os.makedirs(logs, exist_ok=True)
    for name in [f"rb_{k}_s{t}" for k in ("gt", "marker_ft") for t in (1, 2, 3)]:
        with open(os.path.join(logs, f"{name}.log"), "w") as f:
            f.write("Learning iteration 2999/3000\n                       Mean value loss: 0.5\n                        Mean action std: 0.30\n")
    return logs


def run(tmp, logs):
    out = os.path.join(tmp, "r3.json")
    sys.argv = ["r3_analyze.py", "--eval_dir", tmp, "--train_logs", logs, "--out", out]
    with contextlib.redirect_stdout(io.StringIO()):
        ra.main()
    return json.load(open(out))["criteria"]


def crit(c, prefix):
    return next(v for k, v in c.items() if k.startswith(prefix))


def test_good_policy_passes_c0_to_c5():
    # 마커 정책 Mn_hand 95%, Mn_hold 90%, harsh X_hold 에서 정답 정책보다 15%p 높으면 C0–C5 가 모두 통과다
    with tempfile.TemporaryDirectory() as tmp:
        rates = {("marker", "main", "Mn_hand"): 0.95, ("marker", "main", "Mn_hold"): 0.90, ("gt", "main", "GT"): 0.97,
                 ("marker", "harsh", "X_hold"): 0.80, ("gt", "harsh", "X_hold"): 0.65}
        c = run(tmp, make(tmp, rates))
        for p in ("C0", "C1", "C2", "C3", "C4", "C5"):
            assert crit(c, p)["pass"], (p, crit(c, p))
        assert abs(crit(c, "C3")["diff"] - 0.15) < 0.02


def test_c4_reads_rsl_rl_std_and_fails_when_missing_or_large():
    # rsl_rl 5.4.1 의 'Mean action std:' 줄을 읽는다. 마지막 std 가 1 이상이거나 std 줄이 없으면 C4 실패다
    with tempfile.TemporaryDirectory() as tmp:
        rates = {("marker", "main", "Mn_hand"): 0.95, ("marker", "main", "Mn_hold"): 0.90, ("gt", "main", "GT"): 0.97}
        logs = make(tmp, rates)
        assert crit(run(tmp, logs), "C4")["pass"]
        with open(os.path.join(logs, "rb_gt_s1.log"), "a") as f:
            f.write("                        Mean action std: 3.07\n")
        c = crit(run(tmp, logs), "C4")
        assert not c["pass"] and c["logs"]["rb_gt_s1.log"]["last_noise_std"] == 3.07
        with open(os.path.join(logs, "rb_gt_s1.log"), "w") as f:
            f.write("Learning iteration 2999/3000\nMean value loss: 0.5\n")
        assert not crit(run(tmp, logs), "C4")["pass"]
        # 로그가 빠져도 (다섯 개뿐) 실패다
        os.remove(os.path.join(logs, "rb_gt_s1.log"))
        assert not crit(run(tmp, logs), "C4")["pass"]


def test_thresholds_fail_where_they_should():
    # Mn_hold 82% 면 C0 실패, Mn_hand 가 정답 정책 GT 보다 7%p 낮으면 C1 실패, harsh 차 2%p 면 C3 실패,
    # 한 정차 방향 칸이 15%p 떨어지면 C5 실패, value loss inf 줄이 있으면 C4 실패
    with tempfile.TemporaryDirectory() as tmp:
        rates = {("marker", "main", "Mn_hand"): 0.91, ("marker", "main", "Mn_hold"): 0.82, ("gt", "main", "GT"): 0.98,
                 ("marker", "harsh", "X_hold"): 0.70, ("gt", "harsh", "X_hold"): 0.68}
        logs = make(tmp, rates, bin_drop=0.15)
        with open(os.path.join(logs, "rb_marker_ft_s1.log"), "a") as f:
            f.write("Mean value loss: inf\n")
        c = run(tmp, logs)
        assert not crit(c, "C0")["pass"] and not crit(c, "C1")["pass"] and not crit(c, "C3")["pass"]
        assert not crit(c, "C4")["pass"] and not crit(c, "C5")["pass"]
        assert crit(c, "C2")["pass"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
