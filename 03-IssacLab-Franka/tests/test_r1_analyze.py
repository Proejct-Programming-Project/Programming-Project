# Kit·GPU 없이 CPU 에서 R1 분석 (scripts/r1_analyze.py) 의 판정 규칙을 합성 스윕 자료로 확인하는 시험 (직접 실행)
# 실행 (IsaacLab 폴더에서): CUDA_VISIBLE_DEVICES="" ./_isaac_sim/python.sh ../franka_mm_lab/tests/test_r1_analyze.py
import contextlib
import csv
import io
import json
import math
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "scripts")]
import r1_analyze as ra  # noqa: E402
import r1_conditions as rc  # noqa: E402

TAB = rc.table()
NAMES = ["G0", "G1", "G2", *TAB]
SEEDS = (1, 2, 3)
PP = 0.01
BASE = 0.985  # 정답 성공 확률. R0 천장 (0.998) 보다 낮춰 귀무 문턱이 0 이 되지 않게 한다.
# 현실적인 효과 조합 (조건 → 하락). 판정에 쓰는 비교마다 문턱에서 표준오차 3배 이상 떨어지게 골랐다.
REAL = {
    "I1": 0.004, "I2": 0.02, "I4": 0.07, "I8": 0.20,
    "B1": 0.005, "B2": 0.025, "B4": 0.08, "B8": 0.25,
    "L1": 0.012, "L2": 0.07, "L4": 0.15, "L8": 0.35, "BL2": 0.03,
    "F": 0.30, "D50": 0.005, "D90": 0.02,
    "Mn_gt": 0.01, "Mn_hold": 0.28, "Mn_model": 0.012, "Mn_noext": 0.005, "Mn_nopx": 0.008, "Mn_robot": 0.02,
    "Mp_gt": 0.035, "Mp_hold": 0.30, "Mp_noext": 0.01, "Mp_nopx": 0.045,
    "Pn": 0.25, "Po": 0.012,
}


def synth(effects=None, n=4096, seeds=SEEDS, names=NAMES, base=BASE, disc=0.01, rng_seed=0):
    """합성 스윕 자료 {(조건, seed): {열: 배열}}.

    seed 마다 생성 위치·목표를 모든 조건이 같이 쓰고 (짝), env 공통 난수 u 가 작은 env 부터 실패시켜 하락을 넣는다
    (하락이 큰 조건의 실패 env 가 작은 조건의 실패 env 를 품는다). effects 값은 하락 비율 또는 f(x, y, seed) → env 별 하락이다.
    조건마다 따로 disc/2 씩 성공·실패를 뒤집는 바닥 잡음이 같은 조건끼리 env 불일치 약 disc 를 만든다.
    스냅숏 오차는 목표 RMS (BL2 는 축별 bias_std) 로, 놓친 비율은 조건의 drop_prob 로 만들고 일부 env 는 nan 이다.
    """
    effects = effects or {}
    rng = np.random.default_rng(rng_seed)
    data = {}
    for s in seeds:
        x, y = np.round(rng.uniform(0.4, 0.6, n), 4), np.round(rng.uniform(-0.25, 0.25, n), 4)
        goal = np.round(rng.uniform((0.4, -0.25, 0.25), (0.6, 0.25, 0.5), (n, 3)), 4)
        ok_gt, u = rng.random(n) < base, rng.random(n)
        for c in names:
            eff = effects.get(c, 0.0)
            p = eff(x, y, s) if callable(eff) else np.full(n, float(eff))
            ok = (ok_gt & (u >= p / base)) ^ (rng.random(n) < disc / 2)
            err, target = TAB.get(c, (None, 0.0))
            e = rng.normal(size=(n, 3)) * (np.array(err.bias_std) if c == "BL2" else target / math.sqrt(3))
            gone = rng.random(n) < 0.005  # 정착 창 전에 끝난 env 는 스냅숏이 nan 이다.
            e[gone] = np.nan
            snap = np.linalg.norm(e, axis=1)
            steps = rng.integers(20, 60, n)
            stale = rng.binomial(steps, err.drop_prob if err else 0.0) / steps
            stale[rng.random(n) < 0.01] = np.nan  # 집기 전 구간이 없는 env
            lifted = ok | (rng.random(n) < 0.3)
            data[(c, s)] = {
                "env": np.arange(n, dtype=float), "spawn_x": x.copy(), "spawn_y": y.copy(),
                "goal_x": goal[:, 0].copy(), "goal_y": goal[:, 1].copy(), "goal_z": goal[:, 2].copy(),
                "success": ok.astype(float), "lifted": lifted.astype(float), "ended_early": (rng.random(n) < 0.002).astype(float),
                "min_ee_cube_dist": np.round(rng.uniform(0.002, 0.03, n), 4),
                "err_max": np.where(gone, np.nan, 0.0 if c in ra.G else 1.5 * snap + 1e-3),
                "err_snap": snap, "err_snap_x": e[:, 0], "err_snap_y": e[:, 1], "err_snap_z": e[:, 2],
                "err_pre_rms": snap, "err_post_rms": np.where(lifted, 0.5 * snap, np.nan), "stale_pre_frac": stale,
                "lift_t": np.where(lifted, rng.integers(25, 80, n), -1).astype(float),
            }
    return data


def changed(data, key, col, f):
    # data 를 얕게 복사하고 key 조건의 col 열만 f(사본) 으로 바꾼다.
    out = dict(data)
    out[key] = {**data[key], col: f(data[key][col].copy())}
    return out


def drift(a):
    # 성공 env 61개 (4096 의 1.5%p) 를 실패로 바꾼다. 1%p 문턱은 넘고 2%p 로 잘못 쓴 문턱은 못 넘는 크기다.
    a[np.flatnonzero(a == 1)[:61]] = 0
    return a


def r0_of(data):
    # 합성 자료의 G0 성공률을 R0 값으로 쓴다 (V5 통과).
    return {s: float(data[("G0", s)]["success"].mean()) for s in (1, 2)}


def items(d3):
    # D3 항목에서 '이름 (등급' 만 남긴다.
    return [s.split(",")[0] for s in d3["항목"]]


def write_csv(path, d):
    # 평가 스크립트와 같은 형식이다 (생성·목표·거리 소수 4자리, 0/1, 오차·놓친 비율 %.6g 와 nan, lift_t 정수).
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(ra.COLS)
        for i in range(len(d["env"])):
            w.writerow([int(d["env"][i]), *(f"{d[k][i]:.4f}" for k in ra.COLS[1:6]), *(int(d[k][i]) for k in ra.COLS[6:9]),
                        f"{d['min_ee_cube_dist'][i]:.4f}", *(f"{d[k][i]:.6g}" for k in ra.COLS[10:18]), int(d["lift_t"][i])])


def run_cli(args):
    with contextlib.redirect_stdout(io.StringIO()):
        return ra.main(args)


def test_log_cross_interpolates_in_log_size():
    # 하락 5%p 크기·R_eq 의 로그 크기 선형 보간 값과 범위 밖 표시 (R 선형 보간, 첫 교차가 아닌 구간을 쓰면 잡힌다)
    lv = rc.LEVELS_CM
    assert abs(ra.log_cross(lv, (0.01, 0.03, 0.08, 0.25), 0.05) - 2**1.4) < 1e-12
    assert abs(ra.log_cross(lv, (0.01, 0.06, 0.04, 0.30), 0.05) - 2**0.8) < 1e-12
    assert ra.log_cross(lv, (0.05, 0.1, 0.2, 0.3), 0.05) == "<1" and ra.log_cross(lv, (0.0, 0.01, 0.02, 0.049), 0.05) == ">8"


def test_paired_difference_numbers():
    # 기준 ḡ (G0·G1·G2 평균), 짝 차의 평균·SE (seed 를 이어 붙인 env 별 차, ddof=1)·seed 별 평균을 손 계산과 맞춘다.
    # 기준을 G0 하나로 두거나, ddof=0, seed 별 SE, 부호 관례가 바뀌면 잡힌다.
    data = synth(n=4, disc=0.0)
    succ = {1: {"G0": [1, 1, 1, 1], "G1": [1, 1, 0, 0], "G2": [1, 0, 1, 1], "B1": [1, 0, 0, 0]},
            2: {"G0": [1] * 4, "G1": [1] * 4, "G2": [1] * 4, "B1": [1] * 4},
            3: {"G0": [1] * 4, "G1": [1] * 4, "G2": [1] * 4, "B1": [0, 1, 1, 1]}}
    for s, conds in succ.items():
        for c, v in conds.items():
            data[(c, s)]["success"] = np.array(v, dtype=float)
    for d in data.values():  # 모두 한 칸에 둬 귀무 나눔에서 칸 반쪽이 비지 않게 한다.
        d["spawn_x"], d["spawn_y"] = np.full(4, 0.45), np.full(4, -0.2)
    an = ra.Analysis(data, SEEDS)
    m, se, ps = an.diff("B1")  # ḡ − y 는 seed 1 [0, 2/3, 2/3, 2/3], seed 2 [0] × 4, seed 3 [1, 0, 0, 0]
    assert abs(m - 0.25) < 1e-12 and np.allclose(ps, [0.5, 0.0, 0.25], atol=1e-12, rtol=0), (m, ps)
    assert abs(se - math.sqrt((8 * 0.25**2 + 3 * (2 / 3 - 0.25) ** 2 + 0.75**2) / 11 / 12)) < 1e-12, se
    m, _, ps = an.diff("B1", "G0")  # y_B1 − y_G0
    assert abs(m + 1 / 3) < 1e-12 and np.allclose(ps, [-0.75, 0.0, -0.25], atol=1e-12, rtol=0), (m, ps)


def test_cell_interval_uses_bonferroni_z():
    # 칸 경계 값은 위 칸, 범위 끝은 끝 칸이다 (−0.15·0.05 가 부동소수로 아래 칸에 가거나 x 경계가 틀리면 잡힌다).
    # 칸 하락 구간은 z 2.807 (10칸 Bonferroni) 이다. 칸마다 seed 당 12 env 를 고정 배치하고 정답은 모두 성공이라 τ 가 0 이다.
    # 칸 5 는 36 env 중 5 실패 (하락 13.9%p, 하락/SE 2.38) 라 z 1.96 이면 표시되고 2.807 이면 안 된다. 칸 9 는 8 실패 (3.16) 라 표시된다.
    edge = {"spawn_x": np.array([0.4, 0.4999, 0.5, 0.6, 0.45, 0.45, 0.45, 0.45, 0.45]),
            "spawn_y": np.array([-0.25, -0.25, -0.25, -0.25, -0.1501, -0.15, 0.05, 0.15, 0.25])}
    assert ra.cells(edge).tolist() == [0, 0, 5, 5, 0, 1, 3, 4, 4], ra.cells(edge)
    n = 120
    data = synth(n=n, disc=0.0, base=1.0)
    k = np.arange(n) // 12  # env → 칸 번호
    for d in data.values():
        d["spawn_x"], d["spawn_y"] = np.where(k >= 5, 0.55, 0.45), np.round(-0.2 + 0.1 * (k % 5), 4)
        d["success"] = np.ones(n)
    for s, (f5, f9) in {1: (2, 3), 2: (2, 3), 3: (1, 2)}.items():
        y = data[("Mn_gt", s)]["success"]
        y[60:60 + f5] = 0  # 칸 5 = env 60–71
        y[108:108 + f9] = 0  # 칸 9 = env 108–119
    an = ra.Analysis(data, SEEDS)
    assert an.tau_all == 0.0 and an.tau_cell == 0.0 and an.cell_flags("Mn_gt") == [9], (an.tau_cell, an.cell_flags("Mn_gt"))


def test_a1_realistic_effects_give_expected_decisions():
    # 현실적인 효과 조합에서 D1–D4 문자열이 기대대로다 (부호 관례, 기록과 다른 규칙 구현, 수준 선택, 원인 분해, 하락 5%p 크기·R_eq 를 잡는다).
    data = synth(REAL)
    an = ra.Analysis(data, SEEDS)
    assert an.validity(r0_of(data)) == [], an.validity(r0_of(data))
    d = an.decisions()
    d1, d2, d3, d4, t5 = d["D1"], d["D2"], d["D3"], d["D4"], d["서술"]["T5_cm"]
    assert d1["판정"] == "불필요" and d1["여유 부족"].startswith("예"), d1  # L 의 5%p 크기 1.58 cm < 2.2 cm
    assert abs(t5["B"] - 2 ** (1 + 0.025 / 0.055)) < 0.35 and abs(t5["L"] - 2 ** (0.038 / 0.058)) < 0.2 and t5["I"] > 2, t5
    assert d2["판정"] == "유지 (마커 기하, 멈춤)" and d2["시간 구조"] == d2["놓침"] == "유지 안 함" and "참고" not in d2, d2
    part = d2["원인 분해"].split(", ")  # L2 대 BL2 는 4%p (확실), BL2 대 B2 는 0.5%p
    assert part[0].startswith("L2 대 BL2 (거리 의존)") and part[0].endswith("확실한 차 3%p") and "3%p 아님" in part[1], part
    assert d3["판정"] == "넘김 → 외부 보정 → 검출기·카메라" and d3["수준"].startswith("Mp") and d3["행동"] == ra.D3_ACTION, d3
    assert items(d3) == ["넘김 (높음", "외부 보정 (중간", "검출기·카메라 (낮음"], d3
    assert d4["판정"] == "검출 가정 조건부 잠정 판정: 마커 (확실)", d4
    assert d4["민감도 Po"].startswith("검출 가정 조건부 잠정 판정: 마커 (R1 로는 구분 안 됨, 사용자 결정 유지) (성공(Po)"), d4
    assert 1.0 < d4["R_eq_cm"] < 1.45 and d4["지도가 마커와 같아지는 수평 오차"].startswith(f"{0.816 * d4['R_eq_cm']:.2f} cm"), d4
    # 지도가 확실히 3%p 이상 나으면 지도 좌표 + 측위이고 D2 는 기록만 한다 (참고 문구).
    d = ra.Analysis(synth({**REAL, "Mn_gt": 0.10, "Pn": 0.05}, rng_seed=80), SEEDS).decisions()
    assert d["D4"]["판정"] == "검출 가정 조건부 잠정 판정: 지도 좌표 + 측위" and "참고" in d["D2"], (d["D4"], d["D2"])


def test_a2_cell_and_one_robot_decide_retraining():
    # D1. ① Mn_gt 가 먼 칸 (칸 5, x 0.5–0.6·y −0.25–−0.15) 에서만 15%p 떨어지면 그 칸만 표시되고 필요다 (칸 번호·τ_cell).
    # 같은 자료의 7%p 칸 (칸 4) 은 10%p 문턱 아래라 표시되지 않는다. ② Mn_robot 칸 하나·③ Mn_robot 전체 6.5%p·④ Mn_gt 전체 6.5%p 가
    # 각각 혼자서 필요를 만든다 (한 대 조건이나 확실한 하락을 빠뜨리면 잡힌다). ⑤ Mn_gt 3%p·⑥ Mp_gt 6%p·⑦ Mn_robot 이 seed 3 에서만
    # 좋아져 확실하지 않으나 95% 상한이 5%p 를 넘으면 경계 (필요로 처리) 다 (불필요 조건 셋 중 하나를 빼면 잡힌다).
    # ⑧ Mn_gt 가 seed 마다 정확히 78개 (1.90%p) 더 실패하면 점 추정은 2%p 아래지만 95% 상한 2.15%p 라 경계다 (상한 대신 점 추정을 쓰면 잡힌다).
    # 균등 하락은 10%p 에서 칸 표준오차 4배 이상 떨어지게 골랐다 (8%p 면 칸 하나가 우연히 10%p 를 넘는 일이 약 5% 다).
    far = lambda x, y, s: 0.15 * ((x >= 0.5) & (y < -0.15)) + 0.07 * ((x < 0.5) & (y >= 0.15))  # noqa: E731
    an = ra.Analysis(synth({**REAL, "Mn_gt": far}, rng_seed=1), SEEDS)
    d1 = an.decisions()["D1"]
    assert an.cell_flags("Mn_gt") == [5] and d1["판정"] == "필요" and d1["근거"] == "Mn_gt (평균 로봇) 표시 칸 [5]", d1

    def d1_of(eff, seed, fix=None, disc=0.01):
        data = synth({**REAL, **eff}, disc=disc, rng_seed=seed)
        return ra.Analysis(fix(data) if fix else data, SEEDS).decisions()["D1"]

    d1 = d1_of({"Mn_robot": lambda x, y, s: 0.02 + 0.15 * ((x >= 0.5) & (y < -0.15))}, 2)
    assert d1["판정"] == "필요" and d1["근거"] == "Mn_robot (로봇 한 대) 표시 칸 [5]", d1
    d1 = d1_of({"Mn_robot": 0.065}, 3)
    assert d1["판정"] == "필요" and d1["근거"].startswith("Mn_robot (로봇 한 대) 확실한 하락 5%p") and "," not in d1["근거"], d1
    d1 = d1_of({"Mn_gt": 0.065}, 4)
    assert d1["판정"] == "필요" and d1["근거"].startswith("Mn_gt (평균 로봇) 확실한 하락 5%p") and "," not in d1["근거"], d1
    d1 = d1_of({"Mn_gt": 0.03}, 5)
    assert d1["판정"] == "경계 (필요로 처리)" and d1["근거"].count("상한") == 1 and "Mn_gt (평균 로봇) 95% 상한" in d1["근거"], d1
    d1 = d1_of({"Mp_gt": 0.06}, 6)
    assert d1["판정"] == "경계 (필요로 처리)" and d1["근거"].count("상한") == 1 and "Mp_gt 95% 상한" in d1["근거"], d1

    def better_s3(data):  # Mn_robot 이 seed 3 에서 실패 60개를 성공으로 바꿔 정답보다 낫게 한다.
        return changed(data, ("Mn_robot", 3), "success", lambda a: np.where(np.isin(np.arange(len(a)), np.flatnonzero(a == 0)[:60]), 1.0, a))

    d1 = d1_of({"Mn_robot": lambda x, y, s: np.full(len(x), 0.10 if s < 3 else 0.0)}, 7, better_s3)
    assert d1["판정"] == "경계 (필요로 처리)" and d1["근거"].count("상한") == 1 and "Mn_robot (로봇 한 대) 95% 상한" in d1["근거"], d1

    def exact_mn(data):  # 잡음 없는 자료에서 Mn_gt 를 정답 성공 env 중 seed 마다 정확히 78개 더 실패시킨다.
        out = dict(data)
        for s in SEEDS:
            y = data[("G0", s)]["success"].copy()
            y[np.flatnonzero(y == 1)[:78]] = 0
            out[("Mn_gt", s)] = {**data[("Mn_gt", s)], "success": y}
        return out

    d1 = d1_of({"Mn_gt": 0.0}, 8, exact_mn, disc=0.0)
    assert d1["판정"] == "경계 (필요로 처리)" and d1["근거"].count("상한") == 1 and "Mn_gt (평균 로봇) 95% 상한 2.1" in d1["근거"], d1


def test_a3_null_gives_no_sure_effects():
    # 효과 0 합성 30개에서 '확실' 판정 (하락·차·칸 표시) 이 하나도 없고, D1 불필요, D2 합침, D3 높음 없음, D4 가 '확실' 이 아니다.
    pairs = [(f"{f}{r}", f"B{r}") for f in "IL" for r in ra.R_D2] + [("L2", "BL2"), ("BL2", "B2"), ("Pn", "Mn_gt"), ("Po", "Mn_gt")]
    pairs += [(f"{x}_{a}", f"{x}_{b}") for x in ("Mn", "Mp") for a, b in (("gt", "hold"), ("noext", "gt"), ("nopx", "gt"))]
    sure = 0
    for k in range(30):
        data = synth(rng_seed=100 + k)
        an = ra.Analysis(data, SEEDS, rng_seed=k)
        assert an.validity(r0_of(data)) == [], an.validity(r0_of(data))
        d = an.decisions()
        sure += sum(an.sure_drop(c, 3 * PP) for c in TAB) + sum(an.sure_diff(a, b, 3 * PP) for a, b in pairs)
        sure += sum(bool(an.cell_flags(c)) for c in ra.MAP_CELLS) + sum(bool(an.cell_flags(f"L{r}", f"B{r}")) for r in ra.R_D2)
        assert d["D1"]["판정"] == "불필요" and d["D2"]["판정"].startswith("합침") and "확실" not in d["D4"]["판정"], d
        assert "높음" not in " ".join(d["D3"]["항목"]), d["D3"]
    assert sure == 0, sure
    print(f"  귀무 30회 마지막 τ_all {100 * an.tau_all:.2f}%p, τ_cell {100 * an.tau_cell:.2f}%p")


def test_a4_invalid_runs_are_caught():
    # V1 (G1 err_max 1e-5), V2 (Pn 생성 x 한 env 1 mm), V3 (G1 성공률 1.5%p 표류), V4 (B4 스냅숏 절반, L4 0.93배, BL2 x·y 축 뒤바뀜,
    # D50 놓친 비율 0.47), V5 (R0 와 3%p 차) 가 각각 그 항목으로만 잡힌다. r0 가 없으면 V5 미확인이다.
    # 주입 크기는 문턱과 그 문턱을 잘못 쓴 값 (1e-4, 2%p, 10%, 0.05, 4%p) 사이에 둔다.
    # A/A env 불일치 3% 는 기록만 하므로 성공률 차가 1%p 안이면 V3 를 통과한다 (옛 불일치 2% 기준이 돌아오면 잡힌다).
    data = synth(REAL, rng_seed=60)
    r0 = r0_of(data)
    assert ra.Analysis(data, SEEDS).validity(r0) == []
    bl2 = dict(data)
    bl2[("BL2", 1)] = {**data[("BL2", 1)], "err_snap_x": data[("BL2", 1)]["err_snap_y"], "err_snap_y": data[("BL2", 1)]["err_snap_x"]}
    one = lambda a, v: np.where(np.arange(len(a)) == 7, v, a)  # noqa: E731
    cases = [
        (("V1 G1 s2",), changed(data, ("G1", 2), "err_max", lambda a: one(a, 1e-5)), r0),
        (("V2 Pn s1",), changed(data, ("Pn", 1), "spawn_x", lambda a: one(a, a[7] + 1e-3)), r0),
        (("V3 G0-G1 s3", "V3 G1-G2 s3"), changed(data, ("G1", 3), "success", drift), r0),
        (("V4 B4 s3 스냅숏",), changed(data, ("B4", 3), "err_snap", lambda a: 0.5 * a), r0),
        (("V4 L4 s1 스냅숏",), changed(data, ("L4", 1), "err_snap", lambda a: 0.93 * a), r0),
        (("V4 BL2 s1 x 축", "V4 BL2 s1 y 축"), bl2, r0),
        (("V4 D50 s2 집기 전",), changed(data, ("D50", 2), "stale_pre_frac", lambda a: 0.94 * a), r0),
        (("V5 s1",), data, {**r0, 1: r0[1] + 0.03}),
    ]
    for want, d, r in cases:
        bad = ra.Analysis(d, SEEDS).validity(r)
        assert bad and all(b.startswith(want) for b in bad), (want, bad)
    bad = ra.Analysis(data, SEEDS).validity()
    assert len(bad) == 1 and bad[0].startswith("V5 미확인"), bad
    data = synth(disc=0.03, rng_seed=61)
    an = ra.Analysis(data, SEEDS)
    assert (data[("G0", 1)]["success"] != data[("G1", 1)]["success"]).mean() > 0.025 and an.validity(r0_of(data)) == []


def test_a5_v4_failure_blocks_only_dependent_decisions():
    # B2 만 V4 실패면 D2 의 시간 구조·마커 기하 (와 원인 분해) 만 '판정 불가 (V4: B2…)' 이고 멈춤·놓침은 그대로 판정하며 합침은 나오지 않는다.
    # D1·D3·D4 판정은 같고 B 곡선을 쓰는 문구 (여유 부족, 같아지는 수평 오차) 만 판정 불가다 (V4 의존성을 무시하면 잡힌다).
    for eff, seed in ((REAL, 50), ({}, 51)):
        clean = synth(eff, rng_seed=seed)
        an_c, an_b = ra.Analysis(clean, SEEDS), ra.Analysis(changed(clean, ("B2", 2), "err_snap", lambda a: 0.5 * a), SEEDS)
        assert not an_c.v4 and list(an_b.v4) == ["B2"], (an_c.v4, an_b.v4)
        dc, db = an_c.decisions(), an_b.decisions()
        for k in ("시간 구조", "마커 기하", "원인 분해"):
            assert db["D2"][k].startswith("판정 불가 (V4: B2"), (k, db["D2"][k])
        assert db["D2"]["멈춤"] == dc["D2"]["멈춤"] and db["D2"]["놓침"] == dc["D2"]["놓침"] and not db["D2"]["판정"].startswith("합침")
        assert db["D1"]["판정"] == dc["D1"]["판정"] and db["D4"]["판정"] == dc["D4"]["판정"] and db["D3"] == dc["D3"]
        assert db["D1"]["여유 부족"].startswith("판정 불가 (V4: B2") and not dc["D1"]["여유 부족"].startswith("판정 불가")
        assert db["D4"]["지도가 마커와 같아지는 수평 오차"].startswith("판정 불가 (V4: B2")
    assert dc["D2"]["멈춤"] == "유지 안 함" and dc["D2"]["판정"].startswith("합침") and db["D2"]["판정"].startswith("판정 불가"), dc["D2"]


def test_a6_d3_order_rule():
    # D3 순서 한 규칙. 정확한 값으로 ① 셋이 서로 2%p 안이면 비용 순이 될 때까지 되풀이해 바꾸고 (한 번만 돌면 잡힌다),
    # ② 이웃끼리만 바꾼다 (검출기 9.5·넘김 8.0·외부 보정 6.5 → 넘김·검출기·외부 보정). 합성 자료로 ③ 넘김 높음 7%p·외부 보정 높음 10%p 면
    # 외부 보정 1순위·넘김 2순위이고 행동 문구가 있다 (넘김 덮어쓰기가 돌아오면 잡힌다). ④ 세 항목 높음이 2%p 안이면 비용 순이다.
    # ⑤ Mn_gt 하락 < 2%p 면 Mp 수준에서 넘김까지 재고 (넘김을 Mn 으로 고정하면 잡힌다), 회복이 음수면 확실한 차라도 높음이 아니다.
    # ⑥ Mn_gt 하락 2.5%p 는 Mn 수준이고 넘김이 높음이 아니면 행동 문구가 없다.
    names = lambda o: [t[3] for t in o]  # noqa: E731
    o = ra.d3_order([(0, 0.080, 0, "외부 보정"), (0, 0.085, 1, "넘김"), (0, 0.090, 2, "검출기·카메라")])
    assert names(o) == ["외부 보정", "넘김", "검출기·카메라"], o
    o = ra.d3_order([(0, 0.095, 2, "검출기·카메라"), (0, 0.080, 1, "넘김"), (0, 0.065, 0, "외부 보정")])
    assert names(o) == ["넘김", "검출기·카메라", "외부 보정"], o
    o = ra.d3_order([(1, 0.03, 0, "외부 보정"), (0, 0.06, 2, "검출기·카메라"), (2, 0.0, 1, "넘김")])
    assert names(o) == ["검출기·카메라", "외부 보정", "넘김"], o  # 등급이 다르면 비용과 상관없다.

    def run(eff, seed):
        return ra.Analysis(synth(eff, rng_seed=seed), SEEDS).decisions()["D3"]

    d = run({"Mn_gt": 0.10, "Mn_noext": 0.0, "Mn_hold": 0.17, "Mn_nopx": 0.11}, 10)
    assert d["수준"].startswith("Mn") and d["판정"] == "외부 보정 → 넘김 → 검출기·카메라" and d["행동"] == ra.D3_ACTION, d
    assert items(d) == ["외부 보정 (높음", "넘김 (높음", "검출기·카메라 (낮음"], d
    d = run({"Mn_gt": 0.10, "Mn_noext": 0.02, "Mn_hold": 0.185, "Mn_nopx": 0.01}, 11)  # 회복 8.0·8.5·9.0%p
    assert d["판정"] == "외부 보정 → 넘김 → 검출기·카메라" and all("(높음" in s for s in d["항목"]), d
    d = run({"Mn_gt": 0.015, "Mn_hold": 0.015, "Mp_gt": 0.10, "Mp_hold": 0.18, "Mp_noext": 0.07, "Mp_nopx": 0.18}, 12)
    assert d["수준"].startswith("Mp") and d["판정"] == "넘김 → 외부 보정 → 검출기·카메라" and d["행동"] == ra.D3_ACTION, d
    assert items(d) == ["넘김 (높음", "외부 보정 (중간", "검출기·카메라 (낮음"], d
    d = run({"Mn_gt": 0.025, "Mn_hold": 0.025, "Mn_noext": 0.0, "Mn_nopx": 0.025}, 13)
    assert d["수준"].startswith("Mn") and d["행동"].startswith("없음"), d


def test_a7_null_thresholds_match_binomial_and_sure_drop_edges():
    # τ_all 이 반반 나눔 차의 해석값 1.96·2√(p(1−p)/n) 의 ±20% 안이고, τ_cell 이 10칸 최대의 해석값 2.80·2√(p(1−p)/(n/10)) 의
    # ±25% 안이다 (τ 를 0 으로 망가뜨리거나 칸 최대 대신 평균을 쓰면 잡힌다). 하락 3.5%p 는 sure_drop(3%p) 참, 2.5%p 는 거짓이다.
    # seed 하나의 Δ 가 음수면 평균이 문턱을 넘어도 확실하지 않다 (sure_drop·sure_diff 의 seed 부호 조건을 빼면 잡힌다).
    # 작은 자료 (seed 당 120 env, 정답 0.95) 에서는 95% 하한이 0 보다 커도 τ_all 아래면 확실한 하락이 아니다.
    eff = {"I8": lambda x, y, s: np.full(len(x), 0.06 if s < 3 else 0.0), "L8": lambda x, y, s: np.full(len(x), 0.01 if s == 3 else 0.0),
           "B8": lambda x, y, s: np.full(len(x), 0.06 if s < 3 else 0.0), "L4": 0.08, "B4": 0.04}
    data = synth(eff, disc=0.0, rng_seed=70)
    for s in SEEDS:
        for c, k in (("B1", 143), ("B2", 102)):  # 정답 성공 env 를 정확히 143·102개 더 실패시킨다 (3.49%p·2.49%p).
            y = data[(c, s)]["success"]
            y[np.flatnonzero(y == 1)[:k]] = 0
    data = changed(data, ("I8", 3), "success", lambda a: np.where(np.isin(np.arange(len(a)), np.flatnonzero(a == 0)[:40]), 1.0, a))
    an = ra.Analysis(data, SEEDS)
    g = np.concatenate([data[("G0", s)]["success"] for s in SEEDS])
    p, n = g.mean(), len(g)
    assert 0.8 < an.tau_all / (1.96 * 2 * math.sqrt(p * (1 - p) / n)) < 1.2, (an.tau_all, p)
    assert 0.8 < an.tau_cell / (2.80 * 2 * math.sqrt(p * (1 - p) / (n / 10))) < 1.2, (an.tau_cell, p)
    assert an.sure_drop("B1", 3 * PP) and not an.sure_drop("B2", 3 * PP)
    m, se, ps = an.diff("I8")
    assert m >= 3 * PP and m - 1.96 * se > an.tau_all and ps[2] < 0 and not an.sure_drop("I8", 3 * PP), (m, se, ps)
    m, se, ps = an.diff("L8", "B8")
    assert m >= 3 * PP and m - 1.96 * se > 0 and ps[2] < 0 and not an.sure_diff("L8", "B8", 3 * PP), (m, se, ps)
    assert an.sure_diff("L4", "B4", 3 * PP) and an.sure_diff("B4", "L4", 3 * PP)
    n = 120
    data = synth(n=n, disc=0.0, base=1.0, rng_seed=71)
    for d in data.values():
        d["success"] = np.ones(n)
        d["success"][:6] = 0  # 정답 실패 6개 (0.95) 를 모든 조건이 같이 가진다.
    for s in SEEDS:
        data[("B1", s)]["success"][6:13] = 0  # 7개 더 → 하락 5.8%p, 95% 하한 3.4%p < τ_all ≈ 4.4%p
        data[("B2", s)]["success"][6:26] = 0  # 20개 더 → 하락 16.7%p, 95% 하한 12.8%p
        data[("I1", s)]["success"][40:46] = 0  # I1 − I2 는 seed 마다 +1 열 개·−1 여섯 개 → +3.3%p 지만 95% 구간이 0 을 품는다.
        data[("I2", s)]["success"][30:40] = 0
    an = ra.Analysis(data, SEEDS)
    m, se, _ = an.diff("B1")
    assert 0 < m - 1.96 * se < an.tau_all and not an.sure_drop("B1", 3 * PP) and an.sure_drop("B2", 3 * PP), (m, se, an.tau_all)
    m, se, ps = an.diff("I1", "I2")
    assert m >= 3 * PP and (ps > 0).all() and m - 1.96 * se < 0 and not an.sure_diff("I1", "I2", 3 * PP), (m, se, ps)


def test_a8_d2_windows_include_4cm():
    # I 대 B 차이가 4 cm 에서만 있으면 시간 구조가 유지다 (D2 창을 1·2 cm 로 줄이면 잡힌다). L 대 B 도 4 cm 에서만 다르면 마커 기하가 유지다.
    # L2 가 B2 보다 한 칸에서만 15%p 더 떨어지면 (전체 차 1.5%p) 칸 표시로 마커 기하가 유지다 (칸 조항을 빼면 잡힌다).
    # 놓침은 D90 으로 본다 (D50 은 서술용). 하락 5%p 크기가 모두 2.2 cm 보다 크면 여유 부족이 아니다.
    same = {f"{f}{r}": v for f in "IBL" for r, v in ((1, 0.01), (2, 0.02), (4, 0.05), (8, 0.15))}
    d = ra.Analysis(synth({**same, "I4": 0.01, "D90": 0.08}, rng_seed=20), SEEDS).decisions()
    d2 = d["D2"]
    assert d2["시간 구조"].startswith("유지 —") and d2["마커 기하"] == "유지 안 함" and d2["판정"] == "유지 (시간 구조, 놓침)", d2
    assert d["D1"]["여유 부족"].startswith("아니오"), d["D1"]
    d2 = ra.Analysis(synth({**same, "L4": 0.09}, rng_seed=21), SEEDS).decisions()["D2"]
    assert d2["마커 기하"].startswith("유지 —") and d2["시간 구조"] == "유지 안 함", d2
    an = ra.Analysis(synth({**same, "L2": lambda x, y, s: 0.02 + 0.15 * ((x >= 0.5) & (y < -0.15))}, rng_seed=22), SEEDS)
    d2 = an.decisions()["D2"]
    assert an.cell_flags("L2", "B2") == [5] and not an.sure_diff("L2", "B2", 3 * PP) and d2["마커 기하"].startswith("유지 —"), d2


def test_a9_pilot_gates():
    # 정상 파일럿 합성은 관문 9개를 모두 통과하고, D90 놓친 비율 0.8·Mn_robot 스냅숏 0.9배·G1 생성 x 한 env 1 mm·G1 성공률 1.5%p 표류·
    # G0 err_max 1e-5 는 각각 그 관문만 실패한다. 조건 파일이 빠져도 실패다.
    data = synth(seeds=(0,), names=rc.PILOT, rng_seed=30)
    gates = ra.pilot_gates(data)
    assert len(gates) == 9 and all(ok for _, ok, _ in gates), gates

    def failed(d):
        return [name for name, ok, _ in ra.pilot_gates(d) if not ok]

    assert failed(changed(data, ("D90", 0), "stale_pre_frac", lambda a: a * 0.8 / 0.9)) == ["D90 집기 전 놓친 비율 0.90 ± 0.02"]
    assert failed(changed(data, ("Mn_robot", 0), "err_snap", lambda a: 0.9 * a)) == ["Mn_robot 스냅숏 RMS 가 목표 ±5% 안"]
    assert failed(changed(data, ("G1", 0), "spawn_x", lambda a: a + (np.arange(len(a)) == 3) * 1e-3)) == ["모든 조건의 생성·목표가 G0 와 같다"]
    assert failed(changed(data, ("G1", 0), "success", drift)) == ["G0–G1 성공률 차 ≤ 1%p"]
    assert failed(changed(data, ("G0", 0), "err_max", lambda a: a + 1e-5)) == ["G0 max|err| ≤ 1e-6 m"]
    assert failed({k: v for k, v in data.items() if k[0] != "Pn"}) == ["파일럿 조건 파일이 다 있다"]


def test_csv_roundtrip_and_cli():
    # 평가 스크립트 형식 (4자리·%.6g·nan·정수) 으로 쓴 CSV 를 load 가 같은 값으로 읽고 (밑줄 조건 이름 포함), CLI 가 규칙대로
    # 종료 코드와 JSON 을 낸다. V4 만 깨지면 판정하고 그 판정만 판정 불가다. --r0 가 없거나 V3 가 깨지면 판정하지 않고 1 이다.
    # 파일럿은 --pilot 으로 보고 관문이 깨지면 1 이다.
    data = synth(REAL, rng_seed=40)
    pilot = synth(seeds=(0,), names=rc.PILOT, rng_seed=41)
    with tempfile.TemporaryDirectory() as tmp:
        for (c, s), d in data.items():
            write_csv(os.path.join(tmp, f"r1_s{s}_{c}.csv"), d)
        pattern = os.path.join(tmp, "r1_s*_*.csv")
        got = ra.load(pattern)
        assert sorted(got) == sorted(data) and ("Mn_robot", 3) in got
        for k, d in data.items():
            for col in ra.COLS:
                assert np.allclose(got[k][col], d[col], rtol=1e-5, atol=5e-5, equal_nan=True), (k, col)
        out = os.path.join(tmp, "summary.json")
        r0 = r0_of(got)
        args = [pattern, "--r0", f"s1={r0[1]}", f"s2={r0[2]}", "--out", out]
        assert run_cli(args) == 0
        with open(out) as f:
            js = json.load(f)
        assert js["유효성"] == [] and js["D1"]["판정"] == "불필요" and js["D4"]["판정"] == "검출 가정 조건부 잠정 판정: 마커 (확실)", js["D1"]
        assert run_cli([pattern]) == 1  # V5 미확인
        write_csv(os.path.join(tmp, "r1_s2_B2.csv"), changed(data, ("B2", 2), "err_snap", lambda a: 0.5 * a)[("B2", 2)])
        assert run_cli(args) == 0
        with open(out) as f:
            js = json.load(f)
        assert js["유효성"][0].startswith("V4 B2 s2") and js["D2"]["시간 구조"].startswith("판정 불가 (V4: B2"), js["D2"]
        write_csv(os.path.join(tmp, "r1_s2_G1.csv"), changed(data, ("G1", 2), "success", drift)[("G1", 2)])
        assert run_cli(args) == 1
        with open(out) as f:
            assert json.load(f)["판정"] == "판정하지 않음"
        for (c, s), d in pilot.items():
            write_csv(os.path.join(tmp, f"pilot_s{s}_{c}.csv"), d)
        assert run_cli([os.path.join(tmp, "pilot_s0_*.csv"), "--pilot"]) == 0
        write_csv(os.path.join(tmp, "pilot_s0_D90.csv"), changed(pilot, ("D90", 0), "stale_pre_frac", lambda a: a * 0.8 / 0.9)[("D90", 0)])
        assert run_cli([os.path.join(tmp, "pilot_s0_*.csv"), "--pilot"]) == 1


def test_rule_thresholds_flip_decisions_at_their_values():
    # 판정마다 문턱 바로 아래와 바로 위 효과를 바닥 잡음 없이 넣어 판정이 문턱에서 뒤집히는지 본다. 문턱 숫자 오타
    # (예 멈춤 5%p → 3%p, D4 3%p → 5%p) 를 잡는다. 효과의 표준오차는 env 12,288 개에서 약 0.2%p 라 경계와 충분히 떨어져 있다
    unsure = "마커 (R1 로는 구분 안 됨, 사용자 결정 유지)"
    cases = [
        ({"F": 0.04}, lambda d: d["D2"]["멈춤"] == "유지 안 함"),
        ({"F": 0.06}, lambda d: d["D2"]["멈춤"].startswith("유지 —")),
        ({"D90": 0.04}, lambda d: d["D2"]["놓침"] == "유지 안 함"),
        ({"D90": 0.06}, lambda d: d["D2"]["놓침"].startswith("유지 —")),
        ({"I2": 0.02}, lambda d: d["D2"]["시간 구조"] == "유지 안 함"),
        ({"I2": 0.04}, lambda d: d["D2"]["시간 구조"].startswith("유지 —")),
        ({"L2": 0.02}, lambda d: d["D2"]["마커 기하"] == "유지 안 함"),
        ({"L2": 0.04}, lambda d: d["D2"]["마커 기하"].startswith("유지 —")),
        ({"Mn_gt": 0.05, "Pn": 0.01}, lambda d: d["D4"]["판정"].endswith("지도 좌표 + 측위")),
        ({"Mn_gt": 0.03, "Pn": 0.01}, lambda d: d["D4"]["판정"].endswith(unsure)),
        ({"Pn": 0.04}, lambda d: d["D4"]["판정"].endswith("마커 (확실)")),
        ({"Pn": 0.02}, lambda d: d["D4"]["판정"].endswith(unsure)),
        ({"Mn_gt": 0.06}, lambda d: d["D1"]["판정"] == "필요"),
        ({"Mn_gt": 0.04}, lambda d: d["D1"]["판정"] == "경계 (필요로 처리)"),
        ({"Mn_robot": 0.06}, lambda d: d["D1"]["판정"] == "필요"),
        ({"Mn_robot": 0.038}, lambda d: d["D1"]["판정"] == "불필요"),
        ({"Mn_gt": 0.013}, lambda d: d["D1"]["판정"] == "불필요"),
        ({"Mn_gt": 0.027}, lambda d: d["D1"]["판정"] == "경계 (필요로 처리)"),
        ({"Mp_gt": 0.038}, lambda d: d["D1"]["판정"] == "불필요"),
        ({"Mp_gt": 0.06}, lambda d: d["D1"]["판정"] == "경계 (필요로 처리)"),
        ({"Mn_gt": 0.01}, lambda d: d["D3"]["수준"].startswith("Mp")),
        ({"Mn_gt": 0.03}, lambda d: d["D3"]["수준"].startswith("Mn")),
    ]
    for k, (eff, ok) in enumerate(cases):
        d = ra.Analysis(synth(eff, disc=0.0, rng_seed=100 + k), SEEDS).decisions()
        assert ok(d), (eff, {key: d[key] for key in ("D1", "D2", "D3", "D4")})


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
