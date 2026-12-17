# R1 스윕 env 별 CSV 로 유효성 (V1–V5), 짝 하락·구간·칸 지도·귀무 문턱을 계산해 실행 전 고정한 판정 D1–D4 를 내는 분석 (CPU, numpy 만)
# 실행 (IsaacLab 폴더에서): CUDA_VISIBLE_DEVICES="" ./_isaac_sim/python.sh ../franka_mm_lab/scripts/r1_analyze.py '../logs/r1/r1_s*_*.csv' --r0 s1=<R0 성공률> s2=<R0 성공률> --out ../logs/r1/summary.json
# 파일럿 (IsaacLab 폴더에서): CUDA_VISIBLE_DEVICES="" ./_isaac_sim/python.sh ../franka_mm_lab/scripts/r1_analyze.py '../logs/r1/pilot_s0_*.csv' --pilot
# 판정 규칙 원문은 context-notes 2026-10-23 'R1 판정 규칙 (실행 전 고정)' 이다. 문턱·조건을 바꾸는 옵션은 두지 않는다 (사후 조정 금지).
import argparse
import csv
import glob
import json
import math
import os
import re
import sys

import numpy as np

import r1_conditions as rc

COLS = (
    "env", "spawn_x", "spawn_y", "goal_x", "goal_y", "goal_z", "success", "lifted", "ended_early", "min_ee_cube_dist",
    "err_max", "err_snap", "err_snap_x", "err_snap_y", "err_snap_z", "err_pre_rms", "err_post_rms", "stale_pre_frac", "lift_t",
)  # 평가 스크립트가 쓰는 열
PAIR_COLS = ("env", "spawn_x", "spawn_y", "goal_x", "goal_y", "goal_z")  # 짝 (V2) 을 보는 열 (CSV 4자리 그대로 비교)
G = ("G0", "G1", "G2")
G_PAIRS = (("G0", "G1"), ("G0", "G2"), ("G1", "G2"))
PP = 0.01  # 1%p
Z95, ZCELL = 1.96, 2.807  # 95% 구간, 칸 10개 Bonferroni
NCELL, N_SPLIT = 10, 2000  # 칸 수, 귀무 반반 나눔 횟수
R_D2 = (1, 2, 4)  # D2 를 보는 크기 [cm]
H_RMS = 0.816  # 등방 3D RMS 의 수평 몫 √(2/3)
TOL = 1e-9  # '≤ 문턱' 비교의 부동소수 여유
GRADE = ("높음", "중간", "낮음")
D3_COST = {"외부 보정": 0, "넘김": 1, "검출기·카메라": 2}  # 고치는 비용 순
D3_ACTION = "R3 전에 들린 동안의 TF 출처 (손 FK + 잡은 순간 오프셋, 또는 옆면 태그) 를 정한다"
MAP_CELLS = ("Mn_gt", "Mn_robot", "Mp_gt", "Pn", "L2", "B2")  # 서술용 칸 지도


def load(pattern):
    """'<접두>_s<seed>_<조건>.csv' 들을 {(조건, seed): {열: float 배열}} 로 읽는다. seed 뒤 전체가 조건 이름이다 (밑줄 허용)."""
    data = {}
    for path in sorted(glob.glob(pattern)):
        m = re.search(r"_s(\d+)_(.+)\.csv$", os.path.basename(path))
        if not m:
            continue
        key = (m.group(2), int(m.group(1)))
        if key in data:
            raise ValueError(f"조건·seed 가 같은 파일이 둘이다 {key} ({path})")
        with open(path, newline="") as f:
            rows = list(csv.reader(f))
        missing = sorted(set(COLS) - set(rows[0]))
        if missing:
            raise ValueError(f"{path} 에 없는 열 {missing}")
        vals = np.array(rows[1:], dtype=float).reshape(-1, len(rows[0]))  # 문자열 nan 은 nan 이 된다.
        data[key] = {k: vals[:, i] for i, k in enumerate(rows[0])}
    return data


def cells(d):
    """칸 번호 = x칸·5 + y칸. x 는 0.5 이상이면 1, y 는 −0.25 부터 0.1 m 칸 (경계 값은 위 칸, 범위 끝은 끝 칸)."""
    yc = np.clip(np.floor((d["spawn_y"] + 0.25) / 0.1 + TOL), 0, 4)  # TOL 은 −0.15 같은 경계 값이 부동소수로 아래 칸에 가는 것을 막는다.
    return (d["spawn_x"] >= 0.5).astype(int) * 5 + yc.astype(int)


def log_cross(levels, values, thr):
    """values 가 처음 thr 에 닿는 크기를 로그 크기에서 선형 보간한다. 첫 크기에서 이미 닿으면 '<첫', 끝까지 안 닿으면 '>끝'."""
    if values[0] >= thr:
        return f"<{levels[0]}"
    for r0, r1, v0, v1 in zip(levels, levels[1:], values, values[1:]):
        if v1 >= thr:
            f = (thr - v0) / (v1 - v0)
            return math.exp(math.log(r0) + f * (math.log(r1) - math.log(r0)))
    return f">{levels[-1]}"


def d3_order(items):
    """D3 순서 한 규칙. items 는 (등급, 회복량, 비용, 이름). 등급 순·회복량 큰 순으로 놓고, 이웃한 같은 등급 두 항목이
    회복량 차 2%p 미만인데 비용 순서가 뒤집혀 있으면 바꾼다. 바뀌는 것이 없을 때까지 되풀이한다."""
    out = sorted(items, key=lambda t: (t[0], -t[1]))
    changed = True
    while changed:
        changed = False
        for i in range(len(out) - 1):
            a, b = out[i], out[i + 1]
            if a[0] == b[0] and abs(a[1] - b[1]) < 2 * PP and a[2] > b[2]:
                out[i], out[i + 1] = b, a
                changed = True
    return out


def _agg(f, a):
    """nan 을 뺀 값에 f 를 쓴다. 값이 없으면 nan 이라 '≤ 문턱' 비교가 실패한다 (보수적으로 막힌다)."""
    a = np.asarray(a, dtype=float)
    a = a[~np.isnan(a)]
    return float(f(a)) if a.size else math.nan


def _rms(a):
    return math.sqrt(_agg(np.mean, np.square(a)))


def _within(v, target, tol):
    return bool(abs(v - target) <= tol + TOL)


def _cm(v):
    return f"{v:.2f} cm" if isinstance(v, float) else f"{v} cm"


class Analysis:
    """seed 들의 조건별 env 성공을 같은 env 끼리 짝지어 하락·차·칸 지도·귀무 문턱을 내고 판정 규칙을 돌린다.

    data 는 :func:`load` 결과다. seeds 의 모든 조건 파일이 있고 seed 안에서 행 수가 같아야 한다 (:func:`main` 이 먼저 본다).
    """

    def __init__(self, data, seeds, rng_seed=0):
        self.d, self.seeds = data, tuple(seeds)
        self.y = {k: np.asarray(v["success"], dtype=float) for k, v in data.items()}
        self.ref = {s: sum(self.y[(g, s)] for g in G) / 3 for s in self.seeds}  # 기준 ḡ_i
        self.cell = {s: cells(data[("G0", s)]) for s in self.seeds}
        self.tau_all, self.tau_cell = self._nulls(np.random.default_rng(rng_seed))
        self.v4 = self._v4()  # V4 실패 조건 → 문구

    def diff(self, a, b=None, cell=None):
        """짝 차의 (평균, SE, seed 별 평균). b 가 None 이면 하락 ḡ − y_a, 아니면 y_a − y_b (a 가 더 성공하면 +).
        SE 는 seed 를 이어 붙인 env 별 차의 표본표준편차 (ddof=1) / √n 이다."""
        parts = []
        for s in self.seeds:
            d = self.ref[s] - self.y[(a, s)] if b is None else self.y[(a, s)] - self.y[(b, s)]
            parts.append(d if cell is None else d[self.cell[s] == cell])
        v = np.concatenate(parts)
        return float(v.mean()), float(v.std(ddof=1) / math.sqrt(len(v))), np.array([p.mean() for p in parts])

    def _nulls(self, rng):
        # τ_all·τ_cell. G0 성공 (seed 합) 을 반씩 나눈 전체 차 |·| 와 10칸 최대 |차| 의 95 백분위다 (κ 보정 없음).
        g = np.concatenate([self.y[("G0", s)] for s in self.seeds])
        c = np.concatenate([self.cell[s] for s in self.seeds])
        n, h = len(g), len(g) // 2
        s_all, n_all = np.bincount(c, weights=g, minlength=NCELL), np.bincount(c, minlength=NCELL)
        tot, mx = np.empty(N_SPLIT), np.empty(N_SPLIT)
        with np.errstate(invalid="ignore", divide="ignore"):  # 반쪽이 빈 칸 (작은 자료) 은 그 나눔에서 뺀다.
            for i in range(N_SPLIT):
                a = rng.permutation(n)[:h]
                sa, na = np.bincount(c[a], weights=g[a], minlength=NCELL), np.bincount(c[a], minlength=NCELL)
                tot[i] = abs(sa.sum() / h - (s_all.sum() - sa.sum()) / (n - h))
                mx[i] = np.nanmax(np.abs(sa / na - (s_all - sa) / (n_all - na)))
        return float(np.quantile(tot, 0.95)), float(np.quantile(mx, 0.95))

    # 판정 술어 (규칙 원문 '정의')
    def sure_drop(self, c, delta):
        """확실한 하락 δ. Δ ≥ δ, 95% 하한 > τ_all, seed 별 Δ 가 모두 양수."""
        m, se, ps = self.diff(c)
        return bool(m >= delta and m - Z95 * se > self.tau_all and (ps > 0).all())

    def sure_diff(self, a, b, delta):
        """확실한 차 δ. |Δ(a−b)| ≥ δ, 95% 구간이 0 을 품지 않음, seed 별 부호가 같음."""
        m, se, ps = self.diff(a, b)
        return bool(abs(m) >= delta and abs(m) - Z95 * se > 0 and (np.sign(ps) == np.sign(m)).all())

    def negligible(self, c, eps):
        """무시할 하락 ε. 95% 상한 < ε."""
        m, se, _ = self.diff(c)
        return bool(m + Z95 * se < eps)

    def cell_flags(self, a, b=None):
        """표시 칸 번호. 칸 하락 (b 가 있으면 |차|) ≥ 10%p, > τ_cell, Bonferroni (z 2.807) 하한 > 0."""
        out = []
        for k in range(NCELL):
            m, se, _ = self.diff(a, b, cell=k)
            m = abs(m) if b is not None else m
            if m >= 10 * PP and m > self.tau_cell and m - ZCELL * se > 0:
                out.append(k)
        return out

    def t5(self, fam):
        """구조 fam (I·B·L) 의 하락 5%p 크기 [cm]. 로그 크기 선형 보간, 범위 밖이면 '<1' 또는 '>8'."""
        return log_cross(rc.LEVELS_CM, [self.diff(f"{fam}{cm}")[0] for cm in rc.LEVELS_CM], 5 * PP)

    # 유효성
    def _v4(self):
        tab, out = rc.table(), {}
        for s in self.seeds:
            for c, (err, target) in tab.items():
                d, bad = self.d[(c, s)], []
                if target > 0 and not _within(_rms(d["err_snap"]), target, 0.05 * target):
                    bad.append(f"스냅숏 RMS {1e3 * _rms(d['err_snap']):.2f} mm, 목표 {1e3 * target:.2f} mm ±5% 밖")
                if c == "BL2":  # 축별 RMS 도 bias_std 축별 값 ±5% 안인지 본다.
                    for ax, sd in zip("xyz", err.bias_std):
                        r = _rms(d[f"err_snap_{ax}"])
                        if not _within(r, sd, 0.05 * sd):
                            bad.append(f"{ax} 축 RMS {1e3 * r:.2f} mm, 목표 {1e3 * sd:.2f} mm ±5% 밖")
                if c in ("D50", "D90"):
                    f = _agg(np.mean, d["stale_pre_frac"])
                    if not _within(f, err.drop_prob, 0.02):
                        bad.append(f"집기 전 놓친 비율 {f:.3f}, 목표 {err.drop_prob:.2f} ± 0.02 밖")
                if bad:
                    out.setdefault(c, []).extend(f"V4 {c} s{s} {b}" for b in bad)
        return out

    def validity(self, r0=None):
        """V1–V5 실패 문구 목록 (빈 목록이면 통과). r0 은 {seed: R0 우리 태스크 성공률}. 없으면 V5 를 확인할 수 없어 실패로 적는다."""
        bad = []
        for s in self.seeds:
            for g in G:
                e = _agg(np.max, self.d[(g, s)]["err_max"])
                if not e <= 1e-6:
                    bad.append(f"V1 {g} s{s} max|err| {e:.3g} m > 1e-6 m")
            ref = self.d[("G0", s)]
            for c, ss in sorted(self.d):
                if ss == s and c != "G0" and not all(np.array_equal(self.d[(c, s)][k], ref[k]) for k in PAIR_COLS):
                    bad.append(f"V2 {c} s{s} 생성·목표가 G0 와 다르다")
            for a, b in G_PAIRS:
                gap = abs(self.y[(a, s)].mean() - self.y[(b, s)].mean())
                if not gap <= PP + TOL:
                    bad.append(f"V3 {a}-{b} s{s} 성공률 차 {100 * gap:.2f}%p > 1%p")
        bad += [m for c in sorted(self.v4) for m in self.v4[c]]
        if r0 is None:
            bad.append("V5 미확인 (R0 우리 태스크 성공률이 없다, --r0 s1=… s2=…)")
        else:
            for s in (1, 2):
                if s not in r0 or s not in self.seeds:
                    bad.append(f"V5 s{s} R0 성공률 또는 자료가 없다")
                elif not abs(self.y[("G0", s)].mean() - r0[s]) <= 2 * PP + TOL:
                    bad.append(f"V5 s{s} G0 {100 * self.y[('G0', s)].mean():.2f}% 대 R0 {100 * r0[s]:.2f}%, ±2%p 밖")
        return bad

    # 판정
    def _blocked(self, names):
        bad = [c for c in names if c in self.v4]
        return f"판정 불가 (V4: {', '.join(bad)})" if bad else None

    def decisions(self):
        """판정 D1–D4 와 서술용 값. V4 가 깨진 조건을 쓰는 판정 (또는 그 문구) 은 '판정 불가 (V4: 이름)' 이다."""
        d4 = self._d4()
        return {
            "D1": self._d1(),
            "D2": self._d2(d4["판정"].endswith("지도 좌표 + 측위")),
            "D3": self._d3(),
            "D4": d4,
            "서술": self._narrative(),
        }

    def _d1(self):
        up = {c: 100 * (self.diff(c)[0] + Z95 * self.diff(c)[1]) for c in ("Mn_gt", "Mp_gt", "Mn_robot")}
        rot, tr = rc.ROBOT_FIXED["extr_rot_fixed"][2], rc.ROBOT_FIXED["extr_trans_fixed"][1]
        out = {
            "판정": self._blocked(("Mn_gt", "Mn_robot", "Mp_gt")),
            "근거": "",
            "여유 부족": "",
            "구분": "Mn_gt 는 외부 보정을 에피소드마다 다시 뽑는 평균 로봇이고, Mn_robot 은 로봇 한 대의 고정 장착 오차"
            f" (회전 z {math.degrees(rot):.1f}°, 이동 y {1e3 * tr:.0f} mm, 모든 env·에피소드 공통) 다",
        }
        if out["판정"] is None:
            fg, fr = self.cell_flags("Mn_gt"), self.cell_flags("Mn_robot")
            need = [t for t, hit in (
                (f"Mn_gt (평균 로봇) 확실한 하락 5%p (하락 {100 * self.diff('Mn_gt')[0]:.1f}%p)", self.sure_drop("Mn_gt", 5 * PP)),
                (f"Mn_gt (평균 로봇) 표시 칸 {fg}", bool(fg)),
                (f"Mn_robot (로봇 한 대) 확실한 하락 5%p (하락 {100 * self.diff('Mn_robot')[0]:.1f}%p)", self.sure_drop("Mn_robot", 5 * PP)),
                (f"Mn_robot (로봇 한 대) 표시 칸 {fr}", bool(fr)),
            ) if hit]
            # 여기서 need 가 비면 두 조건 모두 표시 칸이 없으므로 불필요의 나머지 셋만 보면 된다.
            miss = [t for t, ok in (
                (f"Mn_gt (평균 로봇) 95% 상한 {up['Mn_gt']:.2f}%p, 2%p 미만이 아님", self.negligible("Mn_gt", 2 * PP)),
                (f"Mp_gt 95% 상한 {up['Mp_gt']:.2f}%p, 5%p 미만이 아님", self.negligible("Mp_gt", 5 * PP)),
                (f"Mn_robot (로봇 한 대) 95% 상한 {up['Mn_robot']:.2f}%p, 5%p 미만이 아님", self.negligible("Mn_robot", 5 * PP)),
            ) if not ok]
            if need:
                out["판정"], out["근거"] = "필요", ", ".join(need)
            elif miss:
                out["판정"], out["근거"] = "경계 (필요로 처리)", "필요 조건은 없고 불필요 조건 중 안 맞은 것 " + ", ".join(miss)
            else:
                out["판정"] = "불필요"
                out["근거"] = (f"Mn_gt (평균 로봇) 95% 상한 {up['Mn_gt']:.2f}%p < 2%p·표시 칸 없음, Mp_gt 95% 상한 {up['Mp_gt']:.2f}%p < 5%p,"
                               f" Mn_robot (로봇 한 대) 95% 상한 {up['Mn_robot']:.2f}%p < 5%p·표시 칸 없음")
        else:
            del out["근거"]
        b = self._blocked([f"{f}{cm}" for f in "BL" for cm in rc.LEVELS_CM])
        if b:
            out["여유 부족"] = b
        else:
            tb, tl = self.t5("B"), self.t5("L")
            small = min(0.0 if v == f"<{rc.LEVELS_CM[0]}" else math.inf if isinstance(v, str) else v for v in (tb, tl))
            out["여유 부족"] = ("예" if small < 2.2 else "아니오") + f" (하락 5%p 크기 B {_cm(tb)}, L {_cm(tl)}, 작은 값을 Mn 의 2배 2.2 cm 와 비교)"
        return out

    def _d2(self, map_main):
        def sub(names, keep, action):
            return self._blocked(names) or (f"유지 — {action}" if keep() else "유지 안 함")

        subs = {
            "시간 구조": sub(
                [f"{f}{r}" for f in "IB" for r in R_D2],
                lambda: any(self.sure_diff(f"I{r}", f"B{r}", 3 * PP) for r in R_D2),
                "R2 는 고정 성분과 흔들림을 나눠 재고, R3 모사기는 두 성분을 따로 둔다",
            ),
            "마커 기하": sub(
                [f"{f}{r}" for f in "LB" for r in R_D2],
                lambda: any(self.sure_diff(f"L{r}", f"B{r}", 3 * PP) or self.cell_flags(f"L{r}", f"B{r}") for r in R_D2),
                "R2 는 (거리, 시선각) 칸별로 시선·수직 성분을 나눠 재고, R3 는 시선 비등방 모형을 쓴다",
            ),
            "멈춤": sub(["F"], lambda: self.sure_drop("F", 5 * PP), "R3 학습 환경에 들린 동안의 처리를 넣는다"),
            "놓침": sub(["D90"], lambda: self.sure_drop("D90", 5 * PP), "계속 보이는 마커를 쓸 때 R2 가 주기·지연을 재고 R3 가 묵은 값을 모사한다"),
        }
        kept = [k for k, v in subs.items() if v.startswith("유지 —")]
        blocked = [k for k, v in subs.items() if v.startswith("판정 불가")]
        if kept:
            verdict = f"유지 ({', '.join(kept)})" + (f", 판정 불가 ({', '.join(blocked)})" if blocked else "")
        elif blocked:  # 합침은 넷 모두 판정할 수 있고 하나도 유지가 아닐 때만이다.
            verdict = f"판정 불가 ({', '.join(blocked)} 를 V4 때문에 판정할 수 없어 합칠지 정하지 않는다)"
        else:
            verdict = ("합침 — R3 는 등방 고정 치우침 하나 (크기는 R2 가 잰 전체 RMS) 를 쓰고 R2 는 거리 칸별 전체 RMS 만 낸다."
                       " R2 가 잰 RMS 가 4 cm 를 넘으면 합침을 다시 본다")
        out = {"판정": verdict, **subs}
        b = self._blocked(("L2", "BL2", "B2"))
        if b:
            out["원인 분해"] = b
        else:
            parts = []
            for a, c, why in (("L2", "BL2", "거리 의존"), ("BL2", "B2", "방향·비등방")):
                sure = "확실한 차 3%p" if self.sure_diff(a, c, 3 * PP) else "확실한 차 3%p 아님"
                parts.append(f"{a} 대 {c} ({why}) {100 * self.diff(a, c)[0]:+.1f}%p {sure}")
            out["원인 분해"] = ", ".join(parts) + " (판정은 바꾸지 않는다)"
        if map_main:
            out["참고"] = "D4 가 지도 좌표 + 측위라 위 결과는 기록만 하고 R3 는 지도 오차 하나를 쓴다"
        return out

    def _d3(self):
        b = self._blocked(["Mn_gt"])  # 수준 선택에 쓴다.
        if b:
            return {"판정": b}
        drop = self.diff("Mn_gt")[0]
        x = "Mn" if drop >= 2 * PP else "Mp"
        out = {"판정": self._blocked([f"{x}_{k}" for k in ("gt", "hold", "noext", "nopx")]),
               "수준": f"{x} (Mn_gt 하락 {100 * drop:.2f}%p {'≥' if x == 'Mn' else '<'} 2%p)"}
        if out["판정"]:
            return out
        items = []
        for name, a, c in (("넘김", f"{x}_gt", f"{x}_hold"), ("외부 보정", f"{x}_noext", f"{x}_gt"),
                           ("검출기·카메라", f"{x}_nopx", f"{x}_gt")):
            m, se, _ = self.diff(a, c)  # 회복량 = 성공(a) − 성공(c)
            grade = 0 if m > 0 and self.sure_diff(a, c, 5 * PP) else 1 if m - Z95 * se > 0 else 2
            items.append((grade, m, D3_COST[name], name))
        order = d3_order(items)
        out["판정"] = " → ".join(t[3] for t in order)
        out["항목"] = [f"{n} ({GRADE[g]}, 회복 {100 * m:+.1f}%p)" for g, m, _, n in order]
        out["행동"] = D3_ACTION if items[0][0] == 0 else "없음 (넘김이 높음이 아니다)"  # 순서와 상관없이 따로 적는다.
        return out

    def _d4_rule(self, alt):
        m = self.diff(alt, "Mn_gt")[0]
        if self.sure_diff(alt, "Mn_gt", 3 * PP):
            v = "지도 좌표 + 측위" if m > 0 else "마커 (확실)"
        else:
            v = "마커 (R1 로는 구분 안 됨, 사용자 결정 유지)"
        return f"검출 가정 조건부 잠정 판정: {v}", f"성공({alt}) − 성공(Mn_gt) {100 * m:+.1f}%p"

    def _d4(self):
        out = {}
        b = self._blocked(("Mn_gt", "Pn"))
        out["판정"], out["근거"] = (b, "") if b else self._d4_rule("Pn")
        b = self._blocked(("Mn_gt", "Po"))
        out["민감도 Po"] = b or "{} ({})".format(*self._d4_rule("Po"))
        b = self._blocked(["Mn_gt", *[f"B{cm}" for cm in rc.LEVELS_CM]])
        if b:
            out["지도가 마커와 같아지는 수평 오차"] = b
        else:
            r = log_cross(rc.LEVELS_CM, [self.diff(f"B{cm}")[0] for cm in rc.LEVELS_CM], self.diff("Mn_gt")[0])
            h = f"{H_RMS * r:.2f}" if isinstance(r, float) else f"{r[0]}{H_RMS * float(r[1:]):.2f}"
            out["지도가 마커와 같아지는 수평 오차"] = f"{h} cm (B 곡선에서 성공(B_R) = 성공(Mn_gt) 인 R_eq {_cm(r)} × {H_RMS})"
            out["R_eq_cm"] = r
        if not out["근거"]:
            del out["근거"]
        return out

    def _narrative(self):
        tab = rc.table()
        fam = [f"{f}{cm}" for f in "IBL" for cm in rc.LEVELS_CM]
        rows = {}
        for c in fam + [c for c in tab if c not in fam]:
            m, se, ps = self.diff(c)
            rows[c] = {"목표_mm": 1e3 * tab[c][1], "하락_%p": 100 * m, "구간_%p": [100 * (m - Z95 * se), 100 * (m + Z95 * se)],
                       "seed_%p": [100 * float(p) for p in ps], "V4": "실패" if c in self.v4 else "통과"}

        def pair(a, b):
            m, se, ps = self.diff(a, b)
            return {"차_%p": 100 * m, "구간_%p": [100 * (m - Z95 * se), 100 * (m + Z95 * se)],
                    "seed_%p": [100 * float(p) for p in ps], "확실한 차 3%p": self.sure_diff(a, b, 3 * PP),
                    "V4": self._blocked((a, b)) or "통과"}

        aa = {}
        for s in self.seeds:
            for a, b in G_PAIRS:
                fa, fb = self.y[(a, s)] == 0, self.y[(b, s)] == 0
                both = int((fa & fb).sum())
                aa[f"s{s} {a}-{b}"] = {"불일치_%": 100 * float((fa != fb).mean()),
                                       f"{a} 실패 중 {b} 도 실패": both / int(fa.sum()) if fa.any() else None,
                                       f"{b} 실패 중 {a} 도 실패": both / int(fb.sum()) if fb.any() else None}
        return {
            "τ_all_%p": 100 * self.tau_all,
            "τ_cell_%p": 100 * self.tau_cell,
            "조건별 하락": rows,
            "D50 하락": rows["D50"],
            "T5_cm": {f: self.t5(f) for f in "IBL"},
            "Mn_gt − Mn_model (attach 근사의 비용)": pair("Mn_gt", "Mn_model"),
            "BL2 분해": {"L2 − BL2 (거리 의존)": pair("L2", "BL2"), "BL2 − B2 (방향·비등방)": pair("BL2", "B2")},
            "G 쌍 (기록만)": aa,
            "칸 지도": {c: {"하락_%p": [[100 * self.diff(c, cell=k)[0] for k in range(r, r + 5)] for r in (0, 5)],
                          "표시 칸": self.cell_flags(c)} for c in MAP_CELLS},
        }


def pilot_gates(data, seed=0):
    """파일럿 관문 (규칙 원문 '파일럿 관문') 을 [(이름, 통과, 값)] 으로 낸다. 조건당 시간은 평가 스크립트 출력에서 본다."""
    tab = rc.table()
    miss = [c for c in rc.PILOT if (c, seed) not in data]
    if miss:
        return [("파일럿 조건 파일이 다 있다", False, f"없음 {', '.join(miss)}")]
    d = {c: data[(c, seed)] for c in rc.PILOT}
    off = [c for c in rc.PILOT if not all(np.array_equal(d[c][k], d["G0"][k]) for k in PAIR_COLS)]
    gap = abs(float(d["G0"]["success"].mean()) - float(d["G1"]["success"].mean()))
    emax = _agg(np.max, d["G0"]["err_max"])
    out = [
        ("모든 조건의 생성·목표가 G0 와 같다", not off, f"다름 {', '.join(off)}" if off else "모두 같음"),
        ("G0–G1 성공률 차 ≤ 1%p", bool(gap <= PP + TOL), f"{100 * gap:.2f}%p"),
        ("G0 max|err| ≤ 1e-6 m", bool(emax <= 1e-6), f"{emax:.3g} m"),
    ]
    for c in ("B4", "L4", "Mn_hold", "Mn_robot", "Pn"):
        rms, target = _rms(d[c]["err_snap"]), tab[c][1]
        out.append((f"{c} 스냅숏 RMS 가 목표 ±5% 안", _within(rms, target, 0.05 * target), f"{1e3 * rms:.2f} mm (목표 {1e3 * target:.2f} mm)"))
    p, f = tab["D90"][0].drop_prob, _agg(np.mean, d["D90"]["stale_pre_frac"])
    out.append((f"D90 집기 전 놓친 비율 {p:.2f} ± 0.02", _within(f, p, 0.02), f"{f:.3f}"))
    return out


def print_report(an, dec):
    """판정과 서술용 값을 사람이 읽는 표로 찍는다."""
    n = dec["서술"]
    print(f"\n[판정] 규칙 원문 그대로 (귀무 문턱 τ_all {n['τ_all_%p']:.2f}%p, τ_cell {n['τ_cell_%p']:.2f}%p)")
    for key, title in (("D1", "D1 재학습 필요"), ("D2", "D2 오차 구조 축 유지"), ("D3", "D3 우선순위"), ("D4", "D4 주 TF 출처")):
        print(title)
        for k, v in dec[key].items():
            if not k.endswith("_cm"):
                print(f"  {k} | {' / '.join(v) if isinstance(v, list) else v}")
    seeds = " | ".join(f"{f's{s}':>6}" for s in an.seeds)
    print("\n[서술용] 조건별 하락 (기준 ḡ − 조건, %p). V4 가 실패한 조건은 판정에 쓰지 않는다.")
    print(f"  조건      | 목표 mm | 하락   | 95% 구간         | {seeds} | V4")
    for c, r in n["조건별 하락"].items():
        lo, hi = r["구간_%p"]
        per = " | ".join(f"{v:+6.2f}" for v in r["seed_%p"])
        print(f"  {c:<9} | {r['목표_mm']:7.2f} | {r['하락_%p']:+6.2f} | [{lo:+6.2f}, {hi:+6.2f}] | {per} | {r['V4']}")
    print("  하락 5%p 크기 (로그 보간) " + ", ".join(f"{f} {_cm(v)}" for f, v in n["T5_cm"].items()))
    r = n["D50 하락"]
    print(f"  D50 하락 (서술용) {r['하락_%p']:+.2f}%p [{r['구간_%p'][0]:+.2f}, {r['구간_%p'][1]:+.2f}]")
    pairs = {"Mn_gt − Mn_model (attach 근사의 비용)": n["Mn_gt − Mn_model (attach 근사의 비용)"], **n["BL2 분해"]}
    for k, r in pairs.items():
        sure = "확실한 차 3%p" if r["확실한 차 3%p"] else "확실한 차 3%p 아님"
        print(f"  {k} {r['차_%p']:+.2f}%p [{r['구간_%p'][0]:+.2f}, {r['구간_%p'][1]:+.2f}] {sure}, V4 {r['V4']}")
    print("\n[서술용] G 쌍 A/A (기록만, 판정에 쓰지 않는다)")
    for k, r in n["G 쌍 (기록만)"].items():
        (_, dis), *over = r.items()
        print(f"  {k} | 불일치 {dis:.2f}%, " + ", ".join(f"{m} {'—' if v is None else f'{100 * v:.1f}%'}" for m, v in over))
    print("\n[서술용] 칸별 하락 (%p, * 는 표시 칸). 행은 x 0.4–0.5 / 0.5–0.6, 열은 y −0.25 부터 0.1 m 칸")
    for c, r in n["칸 지도"].items():
        for i, row in enumerate(r["하락_%p"]):
            vals = "  ".join(f"{v:+6.1f}{'*' if 5 * i + j in r['표시 칸'] else ' '}" for j, v in enumerate(row))
            print(f"  {c if i == 0 else '':<9} x{i} | {vals}")


def _write(path, obj):
    if path:
        with open(path, "w") as f:
            json.dump(obj, f, ensure_ascii=False, indent=1)
        print(f"JSON {path}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="R1 스윕 CSV 분석과 사전 고정 판정 (규칙 원문은 context-notes 2026-10-23)")
    ap.add_argument("pattern", help="CSV glob (따옴표로 감싼다), 예 '../logs/r1/r1_s*_*.csv'")
    ap.add_argument("--r0", nargs="+", metavar="sN=P", help="R0 우리 태스크 성공률 (0–1), 예 s1=0.987 s2=0.985")
    ap.add_argument("--out", help="판정 JSON 을 쓸 경로")
    ap.add_argument("--pilot", action="store_true", help="파일럿 관문만 본다 (seed 0)")
    a = ap.parse_args(argv)
    r0 = None
    if a.r0 is not None:
        r0 = {}
        for item in a.r0:
            m = re.fullmatch(r"s(\d+)=(\d*\.?\d+)", item)
            if not m or float(m.group(2)) > 1.0:
                ap.error(f"--r0 는 s<seed>=<0–1 성공률> 꼴이다 ({item})")
            r0[int(m.group(1))] = float(m.group(2))
    data = load(a.pattern)
    if not data:
        print(f"CSV 가 없다 ({a.pattern})")
        return 1
    if a.pilot:
        gates = pilot_gates(data)
        for name, ok, val in gates:
            print(f"{'PASS' if ok else 'FAIL'} {name} | {val}")
        ok = all(g[1] for g in gates)
        print("파일럿 관문 통과. 조건당 시간은 평가 스크립트 출력에서 본다." if ok else "파일럿 관문 실패. 본 실행을 하지 않고 사용자에게 알린다.")
        return 0 if ok else 1
    seeds = sorted({s for _, s in data})
    gaps = [] if seeds == [1, 2, 3] else [f"seed 가 1·2·3 이 아니다 ({seeds})"]
    gaps += [f"V2 {c} s{s} 파일 없음" for s in seeds for c in (*G, *rc.table()) if (c, s) not in data]
    gaps += [f"V2 {c} s{s} 행 수 {len(v['env'])}, G0 {len(data[('G0', s)]['env'])}" for (c, s), v in sorted(data.items())
             if ("G0", s) in data and len(v["env"]) != len(data[("G0", s)]["env"])]
    if gaps:
        print("판정하지 않음 (입력이 규칙과 맞지 않는다)")
        print("\n".join(f"  {g}" for g in gaps))
        _write(a.out, {"판정": "판정하지 않음", "유효성": gaps})
        return 1
    an = Analysis(data, seeds)
    bad = an.validity(r0)
    print(f"R1 분석 | 파일 {len(data)}개, seed {seeds}, env {len(an.y[('G0', 1)])} × {len(seeds)}")
    print("[유효성] " + ("V1–V5 모두 통과" if not bad else f"실패 {len(bad)}건"))
    for b in bad:
        print(f"  {b}")
    if any(b.startswith(("V1", "V2", "V3", "V5")) for b in bad):
        print("판정하지 않음 (V1·V2·V3·V5 실패). 사용자에게 알린다.")
        _write(a.out, {"판정": "판정하지 않음", "유효성": bad})
        return 1
    if bad:
        print("V4 만 실패했다. 판정은 내고 그 조건을 쓰는 판정만 '판정 불가 (V4: 이름)' 로 적는다.")
    dec = an.decisions()
    print_report(an, dec)
    _write(a.out, {"seeds": seeds, "τ_all": an.tau_all, "τ_cell": an.tau_cell, "유효성": bad, **dec})
    return 0


if __name__ == "__main__":
    sys.exit(main())
