# 집기 rollout 의 떨림 지표 (그리퍼 명령 뒤집힘·팔 행동 포화·관절 저크·관절 속도 반전) 와 J·v6 계획 판정 (C1·C2·H·J1–J4·S1) 을 내는 Kit 없는 numpy 모듈
# 실행: python3 jitter_metrics.py golden <golden.npz>
#       python3 jitter_metrics.py lab --eval_dir <폴더> [--cond Mn_hand]
#       python3 jitter_metrics.py scene <trace 폴더> [--grip-th 1.0] [--applied]   (--applied 는 실제로 보낸 손가락 목표로 센다, 잠금 그리퍼)
#       python3 jitter_metrics.py judge --base <기준 eval 폴더> --new <새 eval 폴더> --stage v2|v2b|v2c|v3|v4|v4b|v4c|v4d|v5a|v5|v5L|v6|v6r|v7|v8
#               [--ref <S1 기준 eval 폴더>] [--out <json>]
#       (v5L 은 G1 래치 판정, 기준 = 같은 정책 v5 의 히스테리시스 평가. v6·v6r·v7·v8 은 기준 = 배포 정책 m5/base, S1 기준 = m5/v4d.
#        v8 (넘겨받기) 의 J2 는 정책 출력이 팔에 간 step (traj phase 가 policy_phases) 의 정책 출력 (traj raw) 으로 센다)
#       python3 jitter_metrics.py label --eval_dir <폴더> --name <판 설명>   (영상 띠 한 줄)
#       python3 jitter_metrics.py report <eval 폴더...> [--cond GT Mn_hand Mn_hold] [--out <json>]   (쥐기·버팀·속도 보고 지표)
# eval 폴더는 eval_rb.py --csv '<폴더>/eval_{cond}.csv' --dump_traj 299 의 결과 (eval_{cond}.csv, eval_{cond}_traj.npz) 다.
# 12-08 이후 traj npz 의 grip (실제로 보낸 그리퍼 명령, 닫힘 True) 이 있으면 그리퍼 뒤집힘은 그것으로 센다 (잠금 그리퍼는 규칙을 다시 돌려 셀 수 없다).
import argparse
import csv
import glob
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "source", "franka_mm", "franka_mm", "tasks",
                                "lift_ridgeback"))
import handoff as ho  # noqa: E402  (numpy 만 쓰는 v8 core. 넘겨받은 뒤 손끝 감속 보고에 순기구학을 쓴다)

N_ARM = 7
SAT = 9.99  # 래퍼 자르기 ±10 에 붙은 행동
VMIN = 0.1  # [rad/s] 속도 반전은 앞뒤 step 이 모두 이보다 빠를 때만 센다
LAB_DT = 0.02  # [s] 학습 정책 주기 (0.01 × 2)
SCENE_DT = 1.0 / 60.0  # [s] 장면 앱 정책 주기 (물리 1 step)
LIFT_MIN = 0.72 + 0.024 + 0.02  # [m] 큐브 중심 월드 z 가 이보다 높으면 들림 (학습 LIFT_MIN)
SCENE_STATES = (4, 5)  # 장면 앱 trace 의 POLICY·HOLD (pick_scene.STATE_CODE)
SCENE_FINGER_COL = 2 + 3 + 9 + 7  # 장면 앱 trace 행의 보낸 손가락 목표 (목표 9 중 7번)
SCENE_RAW_COLS = slice(31, 38)  # v8 장면 trace 의 정책 출력 팔 7 (행 = 옛 31 열 + 정책 출력 8 + 넘겨받기 단계 1)
SCENE_PHASE_COL = 39  # v8 장면 trace 의 넘겨받기 단계 (정책 밖이면 −1)
FINGER_HALF_OPEN = 0.02  # [m] 손가락 목표가 이보다 작으면 닫힘 명령 (열림 0.04, 닫힘 0)
START_STEPS = 5  # S1 출발 구간 (행동 0–4 = 0.1 s)
S1_RATIO = 0.5  # S1 통과 = 출발 가속도 최대값 중앙값이 기준 (v4d) 의 이 비율 이하 (12-08 v6 계획)
START_WINDOW = 20  # 보고용 출발 구간 (0.4 s) Σacc² 적분
PP = 0.01
EPS = 1e-9  # 경계값 (−1.0 %p 정확히) 은 통과로 본다 (부동소수 오차)


def gripper_closed(a_grip, threshold=None) -> np.ndarray:
    """step 마다 그리퍼 명령이 닫힘인지. threshold None 은 부호 규칙 (a < 0), 숫자면 히스테리시스 (열림 시작, a < −th 면 닫고 a > th 면 연다).

    (닫는 문턱, 여는 문턱) 짝이면 여는 문턱을 따로 쓴다 (래치는 여는 문턱 inf).
    """
    a = np.asarray(a_grip, dtype=float)
    if threshold is None:
        return a < 0
    th, open_th = (threshold, threshold) if np.isscalar(threshold) else threshold
    out, c = np.zeros(len(a), dtype=bool), False
    for i, x in enumerate(a):
        c = True if x < -th else (False if x > open_th else c)
        out[i] = c
    return out


def closed_toggles(closed, until=None) -> int:
    """step 별 닫힘 명령에서 처음 닫은 뒤 바뀐 횟수 (닫은 적이 없으면 0). until 이 있으면 그 step 전 바뀜만 센다."""
    closed = np.asarray(closed, dtype=bool)
    idx = np.flatnonzero(closed)
    if idx.size == 0:
        return 0
    ch = np.flatnonzero(closed[idx[0] + 1:] != closed[idx[0]:-1]) + idx[0] + 1  # 바뀐 step
    return int(ch.size if until is None else (ch < until).sum())


def gripper_toggles(a_grip, threshold=None) -> int:
    """처음 닫은 뒤 명령 (닫힘·열림) 이 바뀐 횟수. 닫은 적이 없으면 0. threshold 는 gripper_closed 와 같다."""
    return closed_toggles(gripper_closed(a_grip, threshold))


def saturation_counts(a_arm) -> tuple[int, int]:
    """(|행동| ≥ 9.99 인 팔 차원·step 수, 전체 수). 잘리기 전이든 잘린 값이든 같다."""
    a = np.asarray(a_arm)
    return int((np.abs(a) >= SAT).sum()), int(a.size)


def jerk_rms(q, dt: float) -> np.ndarray:
    """관절마다 저크 RMS [rad/s³] (관절 위치 3차 차분 / dt³). step 이 4개 미만이면 nan."""
    q = np.asarray(q, dtype=float)
    if len(q) < 4:
        return np.full(q.shape[1], np.nan)
    j = np.diff(q, n=3, axis=0) / dt**3
    return np.sqrt((j**2).mean(axis=0))


def reversal_counts(v, vmin: float = VMIN) -> tuple[np.ndarray, np.ndarray]:
    """관절마다 (부호가 뒤집힌 이웃 step 쌍 수, 앞뒤 모두 |v| > vmin 인 쌍 수)."""
    v = np.asarray(v, dtype=float)
    a, b = v[:-1], v[1:]
    ok = (np.abs(a) > vmin) & (np.abs(b) > vmin)
    return (ok & (np.sign(a) != np.sign(b))).sum(axis=0), ok.sum(axis=0)


def summarize(episodes, dt: float, grip_th=None) -> dict:
    """episodes = [(q [T, 7], v [T, 7], a [T, 8], lift[, g[, raw [T, 7], pol [T]]])] (q·v 는 a 와 같은 step 의 정책 입력 쪽, lift 는 든 첫 step
    또는 None, g 는 기록된 실제 그리퍼 명령 [T] 닫힘 True, 있으면 grip_th 규칙 대신 쓴다. raw·pol 은 넘겨받기 (v8) 의 정책 출력 팔 부분과
    정책 출력이 팔에 간 step 이다. 있으면 포화 (J2) 는 raw[pol] 로, 없으면 a 로 센다).

    그리퍼·포화는 에피소드 전체, 저크·속도 반전은 든 step 부터 끝까지로 센다. 그리퍼는 든 step 전 바뀜 (toggles_pre) 도 따로 센다.
    sat_frac_all 은 넘겨받기면 모든 step 의 정책 출력 포화 (보고만), policy_step_frac 은 정책 출력이 팔에 간 step 비율이다.
    """
    tog, pre, sat_k, sat_n, jerks = [], [], 0, 0, []
    all_k, all_n = 0, 0
    flips, pairs = np.zeros(N_ARM), np.zeros(N_ARM)
    for ep in episodes:
        q, v, a, lift = ep[:4]
        closed = ep[4] if len(ep) > 4 and ep[4] is not None else gripper_closed(a[:, N_ARM], grip_th)
        tog.append(closed_toggles(closed))
        pre.append(closed_toggles(closed, lift if lift is not None else len(closed)))
        raw = ep[5] if len(ep) > 6 else None
        k, n = saturation_counts(a[:, :N_ARM] if raw is None else raw[ep[6]])
        ka, na = (k, n) if raw is None else saturation_counts(raw)
        sat_k, sat_n, all_k, all_n = sat_k + k, sat_n + n, all_k + ka, all_n + na
        if lift is not None and 0 <= lift < len(q) - 4:
            jerks.append(jerk_rms(q[lift:, :N_ARM], dt))
            f, p = reversal_counts(v[lift:, :N_ARM])
            flips, pairs = flips + f, pairs + p
    tog, pre = np.array(tog), np.array(pre)
    jm = np.nanmedian(np.array(jerks), axis=0) if jerks else np.full(N_ARM, np.nan)
    return {
        "episodes": len(tog), "lifted_episodes": len(jerks), "dt": dt,
        "toggles_median": float(np.median(tog)) if tog.size else float("nan"),
        "toggles_p95": float(np.percentile(tog, 95)) if tog.size else float("nan"),
        "toggles_pre_median": float(np.median(pre)) if pre.size else float("nan"),
        "toggles_pre_p95": float(np.percentile(pre, 95)) if pre.size else float("nan"),
        "sat_frac": sat_k / sat_n if sat_n else float("nan"),
        "sat_frac_all": all_k / all_n if all_n else float("nan"), "policy_step_frac": sat_n / all_n if all_n else float("nan"),
        "jerk_median": jm.tolist(),
        "reversal": (flips / np.maximum(pairs, 1)).tolist(), "reversal_pairs": pairs.astype(int).tolist(),
    }


def golden_episodes(path: str):
    """export_golden.py npz (env 1개) → 에피소드 1개. 관절 3–9 가 팔이다 (앞 3개는 베이스 더미 관절)."""
    d = np.load(path)
    z = d["state_obj_pos"][:, 2]
    up = np.flatnonzero(z > LIFT_MIN)
    lift = int(up[0]) if up.size else None
    return [(d["state_joint_pos"][:, 3:10], d["state_joint_vel"][:, 3:10], d["action_raw"], lift)], float(d["step_dt"])


def read_csv(path: str) -> dict:
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def lab_episodes(traj_path: str, csv_path: str):
    """eval_rb --dump_traj npz + 같은 조건 CSV → 성공하고 끝까지 산 env 의 에피소드.

    obs[:, t] 는 행동 t 직전 관측이고 (관절 위치 0:9, 속도 9:18, READY 기준), CSV lift_t 는 행동 t 뒤 큐브가 든 t 라
    든 첫 관측은 lift_t + 1 이다. 끝까지 산 env 만 쓴다 (일찍 끝난 env 는 자동 리셋 뒤 다른 에피소드가 이어 붙는다).
    """
    d, c = np.load(traj_path), read_csv(csv_path)
    obs, act = d["obs"], d["act"]
    grip = d["grip"] if "grip" in d.files else None  # 12-08 이후 eval_rb 가 기록하는 실제 그리퍼 명령 (닫힘 True)
    hand = "raw" in d.files and "phase" in d.files  # v8 넘겨받기. 정책 출력·단계 (policy_phases 는 정책 출력이 팔에 가는 단계)
    if hand:
        raw, pol = d["raw"], np.isin(d["phase"], d["policy_phases"])
    use = (c["success"] > 0) & (c["ended_early"] < 1)
    eps = []
    for i in np.flatnonzero(use):
        lt = int(c["lift_t"][i])
        ep = (obs[i, :-1, 0:N_ARM], obs[i, :-1, 9:9 + N_ARM], act[i], lt + 1 if lt >= 0 else None, None if grip is None else grip[i])
        eps.append(ep + ((raw[i, :, :N_ARM], pol[i]) if hand else ()))
    return eps


def has_recorded_grip(eval_dir: str, cond: str = "Mn_hand") -> bool:
    return "grip" in np.load(os.path.join(eval_dir, f"eval_{cond}_traj.npz")).files


def has_handoff_traj(eval_dir: str, cond: str = "Mn_hand") -> bool:
    """traj npz 에 넘겨받기 정책 출력·단계 (raw, phase, policy_phases) 가 있는지 (v8 J2 범위)."""
    return {"raw", "phase", "policy_phases"} <= set(np.load(os.path.join(eval_dir, f"eval_{cond}_traj.npz")).files)


def arm_acc(traj_path: str) -> np.ndarray:
    """eval traj 관측의 팔 관절 속도 (9:16) 차분 / 정책 주기 → 가속도 [env, step, 7] [rad/s²]. 0 번은 리셋 정지에서 첫 행동 뒤까지다."""
    qd = np.load(traj_path)["obs"][:, :, 9:9 + N_ARM].astype(np.float64)
    return np.diff(qd, axis=1) / LAB_DT


def start_acc_peak(traj_path: str, steps: int = START_STEPS) -> np.ndarray:
    """env 별 출발 구간 (행동 0 – steps−1) 팔 관절 |가속도| 최대 [rad/s²] (S1, 모든 env)."""
    return np.abs(arm_acc(traj_path)[:, :steps]).max(axis=(1, 2))


def scene_episodes(trace_dir: str, applied: bool = False):
    """pick_scene batch --fsm --trace 의 trace_*.npy → POLICY·HOLD 구간 에피소드.

    행 = [t, 상태, 큐브 xyz (월드), q 9, 목표 9, 직전 잘린 행동 8]. 직전 행동을 한 step 당겨 그 step 의 행동으로 쓰고,
    속도는 관절 위치 차분이다. applied 면 그리퍼는 같은 행의 보낸 손가락 목표 (같이 당김) 로 센다 (잠금 그리퍼).
    v8 trace (40 열) 는 정책 출력 8·넘겨받기 단계 1 이 더 붙고, 포화 (J2) 는 정책 출력이 팔에 간 단계의 정책 출력으로 센다 (같이 당김).
    """
    eps = []
    for path in sorted(glob.glob(os.path.join(trace_dir, "trace_*.npy"))):
        tr = np.load(path)
        rows = tr[np.isin(tr[:, 1].astype(int), SCENE_STATES)]
        if len(rows) < 6:
            continue
        q, a = rows[:, 5:5 + N_ARM], rows[1:, 23:31]
        v = np.diff(q, axis=0) / SCENE_DT
        up = np.flatnonzero(rows[:-1, 4] > LIFT_MIN)
        g = rows[1:, SCENE_FINGER_COL] < FINGER_HALF_OPEN if applied else None
        ep = (q[:-1], v, a, int(up[0]) if up.size else None, g)
        if tr.shape[1] > SCENE_PHASE_COL:
            ep += (rows[1:, SCENE_RAW_COLS], np.isin(rows[1:, SCENE_PHASE_COL].astype(int), ho.POLICY_PHASES))
        eps.append(ep)
    return eps


def grip_rule(eval_dir: str):
    """eval 폴더의 gripper_rule.txt ('hyst 1.0' / 'latch 1.0') → 히스테리시스 문턱 (래치는 (문턱, inf)), 없거나 'sign' 이면 None."""
    p = os.path.join(eval_dir, "gripper_rule.txt")
    if not os.path.exists(p):
        return None
    w = open(p).read().split()
    if w and w[0] == "latch":  # 'latch 1.0' = 닫는 문턱 1.0, 다시 안 엶 (진단)
        return (float(w[1]), float("inf"))
    return float(w[1]) if w and w[0] in ("hyst", "liftlock") else None  # liftlock 은 기록된 grip 으로 세고, 이 값은 쓰지 않는다


def success_stats(csv_path: str) -> dict:
    c = read_csv(csv_path)
    s, e = c["success"] > 0, c["ended_early"] > 0
    n, ns = len(s), int(s.sum())
    return {"n": n, "success": ns, "rate": ns / n, "wilson": wilson(ns, n),
            "drop_after_success": float(e[s].mean()) if ns else float("nan"),
            "pair_key": np.stack([c["spawn_x"], c["spawn_y"], c["goal_x"], c["goal_y"], c["goal_z"]], 1)}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    m = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return m - h, m + h


JUDGED = {  # 단계 → 판정하는 기준 (접두어). 나머지는 계산해서 보고만 한다
    **dict.fromkeys(("v2", "v2b", "v2c", "v4b"), ("C1", "C2", "J1")),
    **dict.fromkeys(("v3", "v4", "v4c", "v4d"), ("C1", "C2", "J1", "J2", "J3", "J4")),
    "v5a": (),  # v5 중간 판 (보고만)
    "v5": ("C1", "C2", "J1", "J2"),  # 2026-12-08 결정: J3·J4 는 보고만
    **dict.fromkeys(("v6", "v6r", "v7"), ("C1", "C2", "H", "J1", "J2", "S1")),  # 2026-12-08 v6 계획 (v6r = 다시 하기 한 판), v7 계획 (같은 숫자)
    "v8": ("C1", "C2", "H", "J1", "J2", "S1"),  # 2026-12-09 v8 계획 (같은 숫자, J2 는 정책 출력이 팔에 간 step 만, 사용자 결정)
}
STAGES = (*JUDGED, "v5L")


def held_crit(cb: dict, cw: dict, paired: bool) -> dict:
    """H. 끝까지 쥠 (held_end) 비율이 기준 −1 %p 이상. 실패 (성공 ∧ 끝까지 쥠 이 아닌 env) 는 들기 전 (한 번도 안 들림,
    grip_depth nan) 과 든 뒤로 나눠 보고한다. cb·cw 는 기준·새 판의 같은 조건 eval CSV (read_csv)."""
    hb, hw = float((cb["held_end"] > 0).mean()), float((cw["held_end"] > 0).mean())
    fail = ~((cw["success"] > 0) & (cw["held_end"] > 0))
    never = np.isnan(cw["grip_depth"])
    return {"pass": paired and hw - hb >= -1.0 * PP - EPS, "base": hb, "new": hw, "diff": hw - hb,
            "fail_before_lift": float((fail & never).mean()), "fail_after_lift": float((fail & ~never).mean())}


def judge(base_dir: str, new_dir: str, stage: str, conds=("GT", "Mn_hand", "Mn_hold"), jcond: str = "Mn_hand",
          ref_dir: str | None = None) -> dict:
    """context-notes 2026-11-28·12-08 판정. C1·C2·H 는 세 조건 각각, J1–J4·S1 은 Mn_hand. 단계마다 판정하는 기준은 JUDGED 표다
    (v5L 은 judge_latch). 그리퍼 명령은 eval 이 기록한 실제 명령 (traj grip) 이 있으면 그것, 없으면 eval 폴더 규칙 (grip_rule) 으로 센다.

    H 는 두 CSV 에 쥐기 지표 열이 있으면, S1 (출발 0.1 s 팔 관절 가속도 최대값의 env 중앙값 ≤ ref 의 S1_RATIO) 은 ref_dir 가 있으면
    계산한다. 그 기준을 판정하는 단계에서 계산할 수 없으면 멈춘다 (빠진 기준이 통과로 보이지 않게).
    """
    if stage == "v5L":
        return judge_latch(base_dir, new_dir, conds)
    need = JUDGED[stage]
    if "S1" in need and ref_dir is None:
        raise ValueError(f"{stage} 의 S1 은 출발 가속도 기준 eval 폴더 (--ref) 가 필요하다")
    if stage in ("v6", "v6r", "v7", "v8") and not has_recorded_grip(new_dir, jcond):
        raise ValueError(f"{stage} 의 J1 은 eval 이 기록한 실제 그리퍼 명령 (traj grip) 으로 센다 (잠금은 규칙을 다시 돌려 셀 수 없다)")
    if stage == "v8" and not has_handoff_traj(new_dir, jcond):
        raise ValueError("v8 의 J2 는 정책 출력이 팔에 간 step 만 센다. traj 에 raw·phase·policy_phases 가 있어야 한다 (넘겨받기 eval)")
    crit = {}
    for cond in conds:
        b, w = (success_stats(os.path.join(d, f"eval_{cond}.csv")) for d in (base_dir, new_dir))
        paired = b["pair_key"].shape == w["pair_key"].shape and np.allclose(b["pair_key"], w["pair_key"], atol=1e-4)
        diff = w["rate"] - b["rate"]
        crit[f"C1/{cond}"] = {"pass": paired and diff >= -1.0 * PP - EPS, "base": b["rate"], "new": w["rate"], "diff": diff,
                              "new_wilson": w["wilson"], "paired": bool(paired)}
        dd = w["drop_after_success"] - b["drop_after_success"]
        crit[f"C2/{cond}"] = {"pass": dd <= 2.0 * PP + EPS,"base": b["drop_after_success"], "new": w["drop_after_success"], "diff": dd}
        cb, cw = (read_csv(os.path.join(d, f"eval_{cond}.csv")) for d in (base_dir, new_dir))
        if "held_end" in cb and "held_end" in cw:
            crit[f"H/{cond}"] = held_crit(cb, cw, paired)
        elif "H" in need:
            raise ValueError(f"{stage} 의 H 는 쥐기 지표 열 (held_end) 이 있는 eval CSV 가 필요하다 ({cond})")
    m = {}
    for tag, d in (("base", base_dir), ("new", new_dir)):
        m[tag] = summarize(lab_episodes(os.path.join(d, f"eval_{jcond}_traj.npz"), os.path.join(d, f"eval_{jcond}.csv")), LAB_DT,
                           grip_rule(d))
    nb, nw = m["base"], m["new"]
    crit["J1"] = {"pass": nw["toggles_median"] <= 2 and nw["toggles_p95"] <= 6, "base": [nb["toggles_median"], nb["toggles_p95"]],
                  "new": [nw["toggles_median"], nw["toggles_p95"]], "new_before_lift": [nw["toggles_pre_median"], nw["toggles_pre_p95"]]}
    crit["J2"] = {"pass": nw["sat_frac"] <= 0.02, "base": nb["sat_frac"], "new": nw["sat_frac"], "new_all_steps": nw["sat_frac_all"],
                  "new_policy_step_frac": nw["policy_step_frac"]}
    ratio = (np.array(nw["jerk_median"]) / np.array(nb["jerk_median"])).tolist()
    crit["J3"] = {"pass": bool(np.all(np.array(ratio) <= 0.10)), "ratio": ratio, "base": nb["jerk_median"], "new": nw["jerk_median"]}
    crit["J4"] = {"pass": bool(np.all(np.array(nw["reversal"]) <= 0.05)), "base": nb["reversal"], "new": nw["reversal"]}
    if ref_dir is not None:
        med = {tag: float(np.median(start_acc_peak(os.path.join(d, f"eval_{jcond}_traj.npz"))))
               for tag, d in (("base", base_dir), ("ref", ref_dir), ("new", new_dir))}
        crit["S1"] = {"pass": med["new"] <= S1_RATIO * med["ref"] + EPS, "limit": S1_RATIO * med["ref"], **med,
                      "ratio_to_ref": med["new"] / med["ref"]}
    judged = [k for k in crit if k.startswith(need)] if need else []
    for k in crit:
        crit[k]["judged"] = k in judged
        crit[k]["pass"] = bool(crit[k]["pass"])
    return {"stage": stage, "base": base_dir, "new": new_dir, "ref": ref_dir, "pass": all(crit[k]["pass"] for k in judged),
            "criteria": crit, "metrics": m}


def judge_latch(base_dir: str, latch_dir: str, conds=("GT", "Mn_hand", "Mn_hold")) -> dict:
    """G1 (2026-12-08). 래치 (한 번 닫으면 안 엶) 로 평가해도 버티는지, 기준 = 같은 정책의 히스테리시스 평가 (v5).

    세 조건 각각 성공 −1 %p 이상 (C1), 성공 뒤 떨어뜨림 +2 %p 이하 (C2), held_end −1 %p 이상 (H). 실패는 들기 전 (한 번도 안
    들림, grip_depth nan) 과 든 뒤로 나눠 보고한다.
    """
    crit = {}
    for cond in conds:
        b, w = (read_csv(os.path.join(d, f"eval_{cond}.csv")) for d in (base_dir, latch_dir))
        sb, sw = success_stats(os.path.join(base_dir, f"eval_{cond}.csv")), success_stats(os.path.join(latch_dir, f"eval_{cond}.csv"))
        paired = sb["pair_key"].shape == sw["pair_key"].shape and np.allclose(sb["pair_key"], sw["pair_key"], atol=1e-4)
        diff = sw["rate"] - sb["rate"]
        crit[f"C1/{cond}"] = {"pass": paired and diff >= -1.0 * PP - EPS, "base": sb["rate"], "new": sw["rate"], "diff": diff,
                              "new_wilson": sw["wilson"], "paired": bool(paired)}
        dd = sw["drop_after_success"] - sb["drop_after_success"]
        crit[f"C2/{cond}"] = {"pass": dd <= 2.0 * PP + EPS, "base": sb["drop_after_success"], "new": sw["drop_after_success"], "diff": dd}
        crit[f"H/{cond}"] = held_crit(b, w, paired)
    for k in crit:
        crit[k]["judged"] = True
        crit[k]["pass"] = bool(crit[k]["pass"])
    return {"stage": "v5L", "base": base_dir, "new": latch_dir, "pass": all(c["pass"] for c in crit.values()), "criteria": crit}


def fmt(s: dict) -> str:
    j = " ".join(f"{x:.0f}" for x in s["jerk_median"])
    r = " ".join(f"{x:.2f}" for x in s["reversal"])
    return (f"episodes {s['episodes']} (lifted {s['lifted_episodes']}) toggles median {s['toggles_median']:.1f} p95 {s['toggles_p95']:.1f} "
            f"(before lift median {s['toggles_pre_median']:.1f} p95 {s['toggles_pre_p95']:.1f}) "
            f"sat {100 * s['sat_frac']:.1f}% jerk_median [{j}] rad/s^3 reversal [{r}]")


def label(eval_dir: str, name: str, cond: str = "Mn_hand") -> str:
    """영상 위 띠 한 줄 (영어, 장면 시스템에 한글 글꼴이 없다). 그 판 eval 의 성공률과 떨림 지표."""
    s = success_stats(os.path.join(eval_dir, f"eval_{cond}.csv"))
    m = summarize(lab_episodes(os.path.join(eval_dir, f"eval_{cond}_traj.npz"), os.path.join(eval_dir, f"eval_{cond}.csv")), LAB_DT,
                  grip_rule(eval_dir))
    return (f"{name} | success {100 * s['rate']:.1f}% | gripper flips/ep {m['toggles_median']:.0f} | saturated {100 * m['sat_frac']:.0f}% "
            f"| jerk {np.mean(m['jerk_median']) / 1000:.1f}k rad/s3 | vel reversals {max(m['reversal']):.2f}")


REPORT_CONDS = ("GT", "Mn_hand", "Mn_hold")


def pct(x, q) -> float:
    """nan 을 뺀 백분위수 (모두 nan 이면 nan)."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    return float(np.percentile(x, q)) if x.size else float("nan")


def acc_report(traj_path: str, c: dict) -> dict:
    """보고만 (12-08 v6 계획). 팔 관절 가속도 [rad/s²] — 출발 0.1 s 최대 (S1 값) 의 env 중앙값, 출발 0.4 s Σacc² 적분 [(rad/s²)²·s]
    의 env 중앙값, 든 뒤 step 당 Σacc² 의 env 중앙값 (성공하고 끝까지 산 env, 든 첫 관측 lift_t + 1 부터). c 는 같은 조건 CSV."""
    acc = arm_acc(traj_path)
    sq = (acc**2).sum(axis=2)
    use = (c["success"] > 0) & (c["ended_early"] < 1) & (c["lift_t"] >= 0)
    post = [sq[i, int(c["lift_t"][i]) + 1:].mean() for i in np.flatnonzero(use) if int(c["lift_t"][i]) + 1 < sq.shape[1]]
    return {"acc_start_peak_median": float(np.median(np.abs(acc[:, :START_STEPS]).max(axis=(1, 2)))),
            "acc_sq_start_integral_median": float(np.median(sq[:, :START_WINDOW].sum(axis=1) * LAB_DT)),
            "acc_sq_after_lift_median": pct(post, 50)}


HANDOFF_WINDOW = 15  # [step] 넘겨받은 뒤 손끝 감속을 보는 창 (0.3 s)


def handoff_decel(traj_path: str, c: dict, window: int = HANDOFF_WINDOW) -> np.ndarray:
    """넘겨받은 env 별, 넘겨받은 step k 부터 window step 동안 손끝 가속도 크기의 최대 [m/s²] (보고만, v8).

    손끝은 관측 관절 (obs[:, t] = 행동 t 직전) 의 순기구학 (handoff.tcp) 이고, 위치 k−1 … k+window+1 의 2차 차분 / 정책 주기² 다.
    k = 0 (첫 step 넘겨받기) 이면 앞 위치를 k 로 채운다."""
    obs = np.load(traj_path)["obs"]
    idx = np.flatnonzero(c["handoff_t"] >= 0)
    if idx.size == 0:
        return np.zeros(0)
    k = np.rint(c["handoff_t"][idx] / LAB_DT).astype(int)
    t = np.clip(k[:, None] - 1 + np.arange(window + 3)[None], 0, obs.shape[1] - 1)
    q = ho.DEFAULT_ARM + obs[idx[:, None], t, :N_ARM].astype(np.float64)
    p = ho.tcp(q.reshape(-1, N_ARM))[:, :3, 3].reshape(len(idx), -1, 3)
    return np.linalg.norm(np.diff(p, n=2, axis=1) / LAB_DT**2, axis=2).max(axis=1)


def handoff_report(c: dict, traj_path: str | None) -> dict:
    """넘겨받기 진단 열 (rb_rollout HANDOFF_COLS) 보고 (v8 계획 4절, 판정에 안 씀). 시점·거리·손끝 속도는 넘겨받은 env 분포,
    시도 수 비율은 넘겨받은 env 기준, 막힘·IK 실패·시도 소진은 전체 env 기준이다."""
    h = c["handoff_t"] >= 0
    att, closed = c["attempts"][h], c["close_t"] >= 0
    out = {"handoff_frac": float(h.mean()), "handoff_t_p50_95": [pct(c["handoff_t"][h], q) for q in (50, 95)],
           "handoff_d_p50_95": [pct(c["handoff_d"][h], q) for q in (50, 95)],
           "handoff_v_p50_95": [pct(c["handoff_v"][h], q) for q in (50, 95)],
           "attempts_frac": [float((att == k).mean()) if att.size else float("nan") for k in (1, 2, 3)],
           "blocked_frac": float((c["blocked_n"] > 0).mean()), "ik_fail_frac": float((c["ik_fail"] > 0).mean()),
           "exhausted_frac": float((c["failed"] > 0).mean()), "close_t_median": pct(c["close_t"][closed], 50)}
    if traj_path is not None and os.path.exists(traj_path):
        dec = handoff_decel(traj_path, c)
        out["handoff_decel_p50_95"] = [pct(dec, 50), pct(dec, 95)]
    return out


def report(eval_dirs, conds=REPORT_CONDS) -> list[dict]:
    """판·조건별 쥐기·버팀·속도 보고 지표 (rb_rollout METRIC_COLS 가 든 eval CSV). 판정에는 쓰지 않는다 (v5 계획, 보고만).

    held_end·success_and_held 는 전체 env 기준 비율, 깊이·기울기는 들린 적 있는 env 의 env 별 값 분포, 속도는 전체 env 분포다.
    궤적 (eval_{cond}_traj.npz) 이 있으면 팔 관절 가속도 보고 (acc_report) 도 붙인다.
    """
    rows = []
    for d in eval_dirs:
        for cond in conds:
            c = read_csv(os.path.join(d, f"eval_{cond}.csv"))
            s, e = c["success"] > 0, c["ended_early"] > 0
            row = {"run": os.path.basename(os.path.normpath(d)), "dir": d, "cond": cond, "n": len(s), "success": float(s.mean()),
                   "drop_after_success": float(e[s].mean()) if s.any() else float("nan")}
            if "held_end" in c:
                h = c["held_end"] > 0
                row.update(held_end=float(h.mean()), success_and_held=float((s & h).mean()), held_frac_median=pct(c["held_frac"], 50),
                           depth_mm_p5_50_95=[1000 * pct(c["grip_depth"], q) for q in (5, 50, 95)],
                           tilt_med_median=pct(c["grip_tilt_med"], 50), tilt_max_p95=pct(c["grip_tilt_max"], 95),
                           qd_start_median=pct(c["qd_ratio_start"], 50), qd_max_median=pct(c["qd_ratio_max"], 50),
                           tcp_vmax_p50_95=[pct(c["tcp_vmax"], q) for q in (50, 95)],
                           success_time_s_median=pct((c["success_t"][s] + 1) * LAB_DT, 50))
            tp = os.path.join(d, f"eval_{cond}_traj.npz")
            if os.path.exists(tp):
                row.update(acc_report(tp, c))
            if "handoff_t" in c:
                row.update(handoff_report(c, tp))
            rows.append(row)
    return rows


def fmt_report(r: dict) -> str:
    head = f"REPORT {r['run']} {r['cond']} success {100 * r['success']:.2f}% drop_after_success {100 * r['drop_after_success']:.2f}%"
    acc = (f" | arm acc start peak {r['acc_start_peak_median']:.1f} rad/s2, sum acc^2 0-0.4 s {r['acc_sq_start_integral_median']:.0f},"
           f" after lift {r['acc_sq_after_lift_median']:.0f}/step") if "acc_start_peak_median" in r else ""
    hand = ""
    if "handoff_frac" in r:
        t, dd, v = r["handoff_t_p50_95"], r["handoff_d_p50_95"], r["handoff_v_p50_95"]
        hand = (f" | handoff {100 * r['handoff_frac']:.1f}% t p50/95 {t[0]:.2f}/{t[1]:.2f} s d p50/95 {100 * dd[0]:.1f}/{100 * dd[1]:.1f} cm"
                f" v p50/95 {v[0]:.2f}/{v[1]:.2f} m/s attempts 1/2/3 {'/'.join(f'{100 * x:.1f}' for x in r['attempts_frac'])}%"
                f" blocked {100 * r['blocked_frac']:.1f}% ik_fail {100 * r['ik_fail_frac']:.2f}% exhausted {100 * r['exhausted_frac']:.1f}%"
                f" close_t {r['close_t_median']:.2f} s"
                + (" decel p50/95 {:.0f}/{:.0f} m/s2".format(*r["handoff_decel_p50_95"]) if "handoff_decel_p50_95" in r else ""))
    if "held_end" not in r:
        return head + acc + hand + " (no grasp metric columns)"
    d = "/".join(f"{x:.1f}" for x in r["depth_mm_p5_50_95"])
    v = "/".join(f"{x:.2f}" for x in r["tcp_vmax_p50_95"])
    return (f"{head} held_end {100 * r['held_end']:.2f}% success&held {100 * r['success_and_held']:.2f}% held_frac {r['held_frac_median']:.2f}"
            f" | depth p5/50/95 {d} mm tilt median {r['tilt_med_median']:.1f} max_p95 {r['tilt_max_p95']:.1f} deg"
            f" | qd/limit start {r['qd_start_median']:.2f} max {r['qd_max_median']:.2f} tcp_vmax p50/95 {v} m/s"
            f" success_time {r['success_time_s_median']:.2f} s{acc}{hand}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    lb = sub.add_parser("label")
    lb.add_argument("--eval_dir", required=True)
    lb.add_argument("--name", required=True)
    g = sub.add_parser("golden")
    g.add_argument("path")
    lab = sub.add_parser("lab")
    lab.add_argument("--eval_dir", required=True)
    lab.add_argument("--cond", default="Mn_hand")
    sc = sub.add_parser("scene")
    sc.add_argument("trace_dir")
    sc.add_argument("--grip-th", type=float, default=None, help="그리퍼 히스테리시스 문턱 (없으면 부호 규칙)")
    sc.add_argument("--applied", action="store_true", help="그리퍼를 trace 의 실제로 보낸 손가락 목표로 센다 (잠금 그리퍼, --grip-th 무시)")
    jd = sub.add_parser("judge")
    jd.add_argument("--base", required=True)
    jd.add_argument("--new", required=True)
    jd.add_argument("--stage", choices=STAGES, required=True)
    jd.add_argument("--ref", help="S1 출발 가속도 기준 eval 폴더 (v6: m5/v4d)")
    jd.add_argument("--out")
    rp = sub.add_parser("report")
    rp.add_argument("eval_dirs", nargs="+")
    rp.add_argument("--cond", nargs="+", default=list(REPORT_CONDS))
    rp.add_argument("--out")
    a = ap.parse_args()
    if a.cmd == "label":
        print(label(a.eval_dir, a.name))
    elif a.cmd == "report":
        rows = report(a.eval_dirs, a.cond)
        for r in rows:
            print(fmt_report(r))
        if a.out:
            with open(a.out, "w") as f:
                json.dump(rows, f, indent=1)
    elif a.cmd == "golden":
        eps, dt = golden_episodes(a.path)
        print("GOLDEN", fmt(summarize(eps, dt)))
    elif a.cmd == "lab":
        eps = lab_episodes(os.path.join(a.eval_dir, f"eval_{a.cond}_traj.npz"), os.path.join(a.eval_dir, f"eval_{a.cond}.csv"))
        print("LAB", a.cond, fmt(summarize(eps, LAB_DT, grip_rule(a.eval_dir))))
    elif a.cmd == "scene":
        print("SCENE", fmt(summarize(scene_episodes(a.trace_dir, a.applied), SCENE_DT, a.grip_th)))
    else:
        r = judge(a.base, a.new, a.stage, ref_dir=a.ref)
        for k, v in r["criteria"].items():
            mark = ("PASS" if v["pass"] else "FAIL") if v["judged"] else "REPORT"
            print(f"{mark} {k} " + json.dumps({x: v[x] for x in v if x not in ("pass", "judged")}, default=float))
        print("JUDGE", r["stage"], "PASS" if r["pass"] else "FAIL")
        if a.out:
            with open(a.out, "w") as f:
                json.dump(r, f, indent=1, default=float)


if __name__ == "__main__":
    main()
