# 정책 접근 + 정해진 쥐기 넘겨받기 (v8) numpy core — 관측 34·정책 출력 8 → env 행동 8 (franka_mm_lab 평가와 장면 앱이 같은 파일을 쓴다)
"""v8 넘겨받기 (2026-12-09 계획, Isaac/context-notes.md '12-09 v8' 절).

정책 (v4d) 은 큐브 근처까지 접근만 하고, 손끝–큐브 거리가 r 이하가 되면 (또는 1.0 s 가 지나면) 정해진 동작이 쥐고 든다.
Isaac·torch 를 import 하지 않는다 (numpy 만). 난수를 쓰지 않는다. 시간 상수는 모두 초 단위이고 dt 는 인자다 (학습 0.02, 장면 앱 1/60).

단계 (env 마다):
  APPROACH      정책 목표 → 가속 한계 (A 100 rad/s², 관절 속도 한계, USD 한계). 그리퍼 +2 (열림 강제).
  PRE           (관측 q, 관측 qd) 에서 가속 한계 (A 100, 1.0 rad/s) 로 IK 목표까지. 목표는 손끝이 큐브 위 6 cm, 손 아래,
                닫힘 yaw = 큐브 yaw + k·90° 중 지금에 가장 가까운 것. 도착 뒤 손끝 오차 ≤ 3 mm 또는 0.4 s 면 끝.
  DESCEND       수직 최소 저크 (평균 0.1 m/s) 로 쥐기 높이 (손끝 = 큐브 중심 5 mm 아래). 끝 + 오차 ≤ 2 mm 또는 0.3 s.
                손끝이 기준보다 12 mm 넘게 위인 채 0.1 s (0.02 s × 5 step) 이어지면 막힘 → RETRY.
  CLOSE         팔은 그대로, 그리퍼 −2. 0.3 s 뒤 손가락 합 ≥ 30 mm 면 LIFT, 아니면 놓침 → RETRY.
  LIFT          수직 (평균 0.15 m/s) 으로 목표 높이. V-a 는 CARRY, V-b 는 POLICY_CARRY.
  CARRY → HOLD  (V-a) 수평 직선 (평균 0.15 m/s) 으로 목표 xy, 그 뒤 그대로 버틴다.
  POLICY_CARRY  (V-b) 정책 목표 → 가속 한계, 그리퍼 min(정책 값, +0.99) (히스테리시스라 열리지 않는다).
  RETRY         열고 큐브 위 6 cm 로 수직 상승 (0.15 m/s) 뒤 PRE. 최대 3번 시도. 막힘 뒤에는 닫힘 축으로 +20 mm (두 번째),
                −20 mm (세 번째) 옮긴다. 놓침·떨어뜨림 뒤에는 옮기지 않고 새 관측으로 한다. 다 쓰면 HOLD (실패, 그리퍼 열림).
  FALLBACK      PRE 목표 IK 가 yaw 후보 넷 모두 안 풀린 env 는 v4d 그대로 (가속 한계 + 정책 그리퍼).
LIFT 부터 (LIFT·CARRY·HOLD·POLICY_CARRY) 손가락 합 < 30 mm 면 떨어뜨린 것으로 보고 RETRY 한다 (시도 수에 넣는다).

세부:
- 손끝은 관측 q 의 순기구학 (수정 DH, franka_kin.py 와 같음) + TCP 0.1034 (panda_link0 기준) 다.
- 큐브 xy 는 PRE 에 들어온 뒤 관측의 평균 (DESCEND 시작 때 고정), z 는 탁자 위 정지 높이 0.464 (link0) 로 고정,
  yaw 는 관측 sin 4ψ·cos 4ψ 다.
- 처짐·지연 보정. 정해진 단계 (도착한 PRE, DESCEND, CLOSE, LIFT, CARRY, HOLD, RETRY) 에서 직전 기준 위치 − 지금 손끝을
  시정수 0.2 s 로 적분해 IK 목표에 더한다 (축마다 ±3 cm). 막힘 의심 (DESCEND 에서 12 mm 넘게 위) 동안은 멈춘다.
- 직선 구간 (DESCEND, LIFT, CARRY, RETRY) 은 직교 공간 최소 저크이고 매 step 6 차원 감쇠 최소제곱 IK 를 푼다
  (직전 해에서 10 반복). 구간 목표 IK 는 100 반복. 관절 한계는 USD soft − 0.05 rad.
"""
import math
from dataclasses import dataclass

import numpy as np

# --- 로봇·장면 상수 (franka_mm_lab env_cfg, 장면 앱 pick_policy·franka_kin 과 같은 값) ---
DH = ((0.0, 0.333, 0.0), (0.0, 0.0, -math.pi / 2), (0.0, 0.316, math.pi / 2), (0.0825, 0.0, math.pi / 2),
      (-0.0825, 0.384, -math.pi / 2), (0.0, 0.0, math.pi / 2), (0.088, 0.0, math.pi / 2))  # (a, d, α), T = Rx(α)·Tx(a)·Rz(q)·Tz(d)
FLANGE_D = 0.107  # [m] link7 → flange
HAND_YAW = -math.pi / 4  # panda_hand = flange 를 z 로 −45°
TCP_D = 0.1034  # [m] panda_hand → 손끝 가운데 (ee_frame offset)
DEFAULT_ARM = np.array([0.0, -0.658, 0.0, -1.915, 0.0, 1.257, 0.741])  # 준비 자세 (joint_pos_rel 기준)
FINGER_OPEN = 0.04  # [m] 손가락 기본값 (한쪽, joint_pos_rel 기준)
ACTION_SCALE = 0.5  # 팔 목표 = 기본 자세 + 0.5·행동
CLIP_ACTIONS = 10.0  # 행동 자르기 (래퍼·env 안 자르기와 같음)
Q_LO = np.radians([-170.0023, -105.0002, -170.0023, -171.8873, -170.0023, -5.0019, -170.0023])  # USD soft 한계 (Isaac 6.1 에셋)
Q_HI = np.radians([170.0023, 105.0002, 170.0023, 4.9847, 170.0023, 171.8873, 170.0023])
V_LIM = np.array([2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61])  # [rad/s] 관절 속도 한계 (USD)
Z_REST = 0.72 + 0.024 - 0.28  # [m] 탁자 위 정지 큐브 중심 (link0) = 탁자 0.72 + 반변 0.024 − link0 높이 0.28

# 관측 34 = joint_pos_rel 9 (팔 7 + 손가락 2), joint_vel 9, object 5 (link0 xyz, sin 4ψ, cos 4ψ), target 3 (link0), actions 8
OBS_Q, OBS_F, OBS_QD, OBS_CUBE, OBS_YAW, OBS_GOAL = slice(0, 7), slice(7, 9), slice(9, 16), slice(18, 21), slice(21, 23), slice(23, 26)

# 단계
APPROACH, PRE, DESCEND, CLOSE, LIFT, CARRY, HOLD, POLICY_CARRY, RETRY, FALLBACK = range(10)
PHASE_NAMES = ("approach", "pre", "descend", "close", "lift", "carry", "hold", "policy_carry", "retry", "fallback")
POLICY_PHASES = (APPROACH, POLICY_CARRY, FALLBACK)  # 정책 출력이 팔에 가는 단계 (J2 범위)
TRACK_PHASES = (DESCEND, CLOSE, LIFT, CARRY, HOLD, RETRY)  # 매 step IK 로 직교 기준을 따르는 단계
SEG_PHASES = (DESCEND, LIFT, CARRY, RETRY)  # 그중 최소 저크 직선 구간
NO_RETRY, BLOCK, MISS, DROP = 0, 1, 2, 3  # 다시 하기 까닭
EPS_T = 1e-9


@dataclass(frozen=True)
class HandoffCfg:
    """넘겨받기 상수 (계획에 결과 전에 고정, S0 실측이 전제를 깨면 그 상수만 고친다). radius·variant 는 탐침이 고른다."""

    radius: float = 0.16  # [m] 넘겨받는 손끝–큐브 거리 (관측 큐브 기준)
    variant: str = "a"  # "a" 끝까지 정해진 동작, "b" 든 뒤 정책에 돌려주기
    dt: float = 0.02  # [s] 제어 주기
    t_handoff: float = 1.0  # [s] 이때까지 r 안에 못 오면 그 자리에서 넘겨받는다
    acc: float = 100.0  # [rad/s²] 관절 목표 가속 한계 (APPROACH, PRE, POLICY_CARRY, FALLBACK)
    v_pre: float = 1.0  # [rad/s] PRE 관절 속도 한계
    h_pre: float = 0.12  # [m] PRE 높이 (쥐기 높이 위). S0 (12-09) 에서 0.06 → 0.12. PRE 동안 손끝이 z_pre 아래로 16–70 mm (처짐 중앙값
    # 21 mm + 감속 관성) 내려가 손가락 끝이 큐브 윗면 아래로 지나갔다 (GT 27% 가 큐브를 밂). 손가락 끝을 윗면 위 10 mm 로 두려면 0.0478 + 0.0697
    depth: float = 0.005  # [m] 쥐기 깊이 (손끝을 큐브 중심 아래로)
    z_rest: float = Z_REST  # [m] 탁자 위 정지 큐브 중심 (link0)
    v_desc: float = 0.10  # [m/s] 평균 속도
    v_lift: float = 0.15
    v_carry: float = 0.15
    v_retry: float = 0.15
    pre_tol: float = 0.003  # [m] PRE 끝 손끝 오차
    pre_wait: float = 0.4  # [s] PRE 도착 뒤 최대 기다림
    desc_tol: float = 0.002  # [m] DESCEND 끝 손끝 오차
    desc_wait: float = 0.3  # [s] DESCEND 기준이 끝난 뒤 최대 기다림
    t_close: float = 0.3  # [s] 닫는 시간
    grip_min: float = 0.030  # [m] 손가락 합 (쥠 판정, 48 mm 큐브를 쥐면 약 48 mm)
    tau_corr: float = 0.2  # [s] 손끝 오차 적분 시정수
    corr_max: float = 0.05  # [m] 보정 한계 (축마다). S0 에서 0.03 → 0.05. PRE 끝·HOLD 보정 z 가 env 11–14% 에서 30 mm 에 닿았다 (처짐 최대 약 36 mm)
    block_dz: float = 0.018  # [m] 막힘 문턱 (손끝이 기준보다 위). S0 에서 0.012 → 0.018. 안 막힌 env 의 DESCEND 지연 최대 11.95–12.74 mm,
    # 진짜 얹힘은 25–28 mm 였다
    block_t: float = 0.1  # [s] 막힘 지속 (0.02 s × 5 step)
    block_h: float = 0.06  # [m] 막힘은 손끝이 쥐기 높이 위 이 안일 때만 센다 (v8.1, 12-09 P1). 윗면에 얹힌 손끝은 쥐기 높이 위 37.5 mm,
    # 거짓 경보는 120 mm 넘게 위 (쌓인 보정에 손끝이 경로 위로 넘친 것) 였다. 큐브 위에 뜬 손끝은 얹힐 수 없다
    corr_err: float = 0.04  # [m] PRE 반 와인드업 (v8.1). 축 |오차| 가 이보다 크면 쌓는 쪽으로 적분하지 않는다 (푸는 쪽은 허용).
    # 관절 경로가 도착했을 때 손끝이 아직 64 mm 아래인 env 가 따라잡는 동안의 오차를 쌓아 보정이 50 mm 에 닿았다. PRE 끝 처짐 p99 37 mm
    shift: float = 0.020  # [m] 막힘 뒤 닫힘 축 옮김
    max_attempts: int = 3
    ik_margin: float = 0.05  # [rad] IK 관절 한계 여유 (USD soft 안쪽)
    ik_goal_iters: int = 100
    ik_track_iters: int = 10
    ik_tol_p: float = 1e-3  # [m] 구간 목표 IK 성공 문턱
    ik_tol_a: float = math.radians(0.5)  # [rad]
    arrive_tol: float = 2e-3  # [rad] PRE 도착 (가속 한계 목표가 IK 목표에 닿음, 관절마다)

    @property
    def z_grasp(self) -> float:
        return self.z_rest - self.depth

    @property
    def z_pre(self) -> float:
        return self.z_rest - self.depth + self.h_pre


# --- 순기구학·IK (N env 묶음, float64) ---
def _dh(a: float, d: float, alpha: float, q: np.ndarray) -> np.ndarray:
    ca, sa = math.cos(alpha), math.sin(alpha)
    cq, sq = np.cos(q), np.sin(q)
    T = np.zeros(q.shape + (4, 4))
    T[..., 0, 0], T[..., 0, 1], T[..., 0, 3] = cq, -sq, a
    T[..., 1, 0], T[..., 1, 1], T[..., 1, 2], T[..., 1, 3] = sq * ca, cq * ca, -sa, -d * sa
    T[..., 2, 0], T[..., 2, 1], T[..., 2, 2], T[..., 2, 3] = sq * sa, cq * sa, ca, d * ca
    T[..., 3, 3] = 1.0
    return T


_FLANGE = _dh(0.0, FLANGE_D, 0.0, np.zeros(()))
_HAND = _dh(0.0, 0.0, 0.0, np.full((), HAND_YAW))
_TCP = _dh(0.0, TCP_D, 0.0, np.zeros(()))


def chain(q) -> list:
    """관절 프레임 1..7, flange, panda_hand, TCP 의 (N, 4, 4) 목록 (link0 기준). q 는 (N, 7)."""
    q = np.atleast_2d(np.asarray(q, dtype=np.float64))
    out, M = [], None
    for i, (a, d, al) in enumerate(DH):
        T = _dh(a, d, al, q[:, i])
        M = T if M is None else M @ T
        out.append(M)
    F = M @ _FLANGE
    H = F @ _HAND
    out += [F, H, H @ _TCP]
    return out


def tcp(q) -> np.ndarray:
    """손끝 (N, 4, 4) (link0 기준)."""
    return chain(q)[-1]


def jacobian(fr) -> np.ndarray:
    """chain 결과로 손끝 기하 야코비안 (N, 6, 7) (위 3 선속도, 아래 3 각속도, link0 기준)."""
    p = fr[-1][:, :3, 3]
    J = np.empty((p.shape[0], 6, 7))
    for i in range(7):
        z, o = fr[i][:, :3, 2], fr[i][:, :3, 3]
        J[:, :3, i] = np.cross(z, p - o)
        J[:, 3:, i] = z
    return J


def rotvec(R) -> np.ndarray:
    """회전 행렬 (N, 3, 3) → 회전 벡터 (N, 3) (축 × 각, 0 ≤ 각 ≤ π)."""
    R = np.asarray(R, dtype=np.float64)
    v = 0.5 * np.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], 1)  # sin θ · n
    s = np.linalg.norm(v, axis=1)
    c = np.clip((R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2] - 1.0) / 2.0, -1.0, 1.0)
    th = np.arctan2(s, c)
    out = v * (th / np.maximum(s, 1e-12))[:, None]
    big = c < -0.9  # 각이 π 가까우면 sin θ 가 작아 축을 대칭 부분 (1 − cos θ)·n nᵀ 에서 얻는다
    if big.any():
        B = 0.5 * (R[big] + R[big].transpose(0, 2, 1)) - c[big, None, None] * np.eye(3)
        k = np.argmax(np.diagonal(B, axis1=1, axis2=2), axis=1)
        n = B[np.arange(len(k)), :, k]
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        n *= np.where((n * v[big]).sum(1) < 0.0, -1.0, 1.0)[:, None]
        out[big] = n * th[big, None]
    return out


def down_rotation(phi) -> np.ndarray:
    """손 z 가 아래, 닫힘 축 (손 y) 이 수평 yaw phi 인 손 자세 (N, 3, 3). 열은 손 x·y·z (link0 기준)."""
    phi = np.atleast_1d(np.asarray(phi, dtype=np.float64))
    c, s = np.cos(phi), np.sin(phi)
    R = np.zeros(phi.shape + (3, 3))
    R[:, 0, 0], R[:, 1, 0] = -s, c
    R[:, 0, 1], R[:, 1, 1] = c, s
    R[:, 2, 2] = -1.0
    return R


def closing_yaw(R) -> np.ndarray:
    """손 y 축 (닫힘 축) 의 수평 방향 [rad] (franka_kin.closing_yaw 와 같음). R 은 (N, 3, 3)."""
    return np.arctan2(R[:, 1, 1], R[:, 0, 1])


def wrap(a):
    return (np.asarray(a) + math.pi) % (2.0 * math.pi) - math.pi


def ik(P, R, q0, iters: int, lo, hi, damping: float = 0.05, step_max: float = 0.2, null_gain: float = 0.1):
    """손끝 위치 P (N, 3)·손 자세 R (N, 3, 3) 로 → (관절 (N, 7), 위치 오차 [m], 각 오차 [rad]).

    franka_kin.ik 와 같은 방식 (6 차원). 감쇠 최소제곱에 시작 자세 쪽 영공간 당김을 더하고, 한 반복의 관절 변화를 step_max 로
    자르며, 관절 한계 (lo, hi) 안으로 자른다. 마지막 1/3 반복은 감쇠 1e-3·당김 없이 다듬는다. 반복 수는 고정이다 (결정적)."""
    q = np.clip(np.array(q0, dtype=np.float64), lo, hi)
    P = np.asarray(P, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    seed = q.copy()
    fine = iters - iters // 3
    eye6 = np.eye(6)
    for it in range(iters):
        fr = chain(q)
        T = fr[-1]
        e = np.concatenate([P - T[:, :3, 3], rotvec(R @ T[:, :3, :3].transpose(0, 2, 1))], 1)
        J = jacobian(fr)
        Jt = J.transpose(0, 2, 1)
        lam, gain = (1e-3, 0.0) if it >= fine else (damping, null_gain)
        JJ = J @ Jt + lam ** 2 * eye6
        if gain > 0.0:
            z = gain * (seed - q)
            X = np.linalg.solve(JJ, np.stack([e, (J @ z[..., None])[..., 0]], -1))
            dq = (Jt @ X[..., :1])[..., 0] + z - (Jt @ X[..., 1:])[..., 0]
        else:
            dq = (Jt @ np.linalg.solve(JJ, e[..., None]))[..., 0]
        n = np.abs(dq).max(1)
        dq *= np.minimum(1.0, step_max / np.maximum(n, 1e-12))[:, None]
        q = np.clip(q + dq, lo, hi)
    T = tcp(q)
    pe = np.linalg.norm(P - T[:, :3, 3], axis=1)
    ae = np.linalg.norm(rotvec(R @ T[:, :3, :3].transpose(0, 2, 1)), axis=1)
    return q, pe, ae


# --- 가속 한계 (학습 mdp.accel_limited_step·장면 앱 pick_policy 와 같은 식) ---
def stop_speed(dist, a: float, dt: float):
    """거리 dist 에 정확히 서는 이번 step 최대 속도 (이산 감속 곡선)."""
    n = np.floor((np.sqrt(1.0 + 8.0 * dist / (a * dt)) - 1.0) / 2.0)
    return a * n + np.clip((dist - a * dt * n * (n + 1.0) / 2.0) / (dt * (n + 1.0)), 0.0, a)


def accel_limited_step(p, v, q_cmd, acc_limit: float, v_lim, q_lo, q_hi, dt: float):
    """내부 목표 p·목표 속도 v 를 명령 q_cmd 쪽으로 한 step. 속도 변화 ≤ acc_limit·dt, 속도 ≤ v_lim, 관절 한계 안, 지나치지 않음."""
    g = np.minimum(np.maximum(q_cmd, q_lo), q_hi)
    e = g - p
    if math.isinf(acc_limit):
        v = np.minimum(np.maximum(e / dt, -v_lim), v_lim)
        return p + v * dt, v
    a = acc_limit * dt
    v = v + np.clip(np.sign(e) * np.minimum(stop_speed(np.abs(e), a, dt), v_lim) - v, -a, a)
    return p + v * dt, v


def min_jerk(s):
    """최소 저크 진행률 (0 → 1, 양 끝 속도·가속 0)."""
    s = np.clip(s, 0.0, 1.0)
    return s ** 3 * (10.0 - 15.0 * s + 6.0 * s ** 2)


class Handoff:
    """N env 넘겨받기 상태기계. ``act = core(obs, raw)`` 로 매 step 부르고, 에피소드가 끝난 env 는 ``reset(mask)`` 한다.

    obs 는 정책이 본 관측 (N, 34), raw 는 정책 출력 (N, 8, 자르기 전) 이다. 돌려주는 행동 (N, 8) 을 env 에 보낸다.
    리셋된 env 는 다음 호출의 관측에서 다시 시작한다 (내부 목표 = 관측 관절, 목표 속도 0, APPROACH).
    진단 (env 마다): phase (이번 행동의 단계), handoff_t·handoff_d·handoff_v (넘겨받은 시각 [s]·손끝–큐브 거리 [m]·손끝 속도 [m/s],
    안 넘겨받았으면 −1·NaN·NaN), close_t (처음 닫기 시작한 시각, 없으면 −1), attempts (시작한 쥐기 수), blocked_n (막힘 수),
    ik_fail (FALLBACK), failed (시도를 다 써서 HOLD)."""

    def __init__(self, n: int, cfg: HandoffCfg = HandoffCfg()):
        if cfg.variant not in ("a", "b"):
            raise ValueError(f"variant 는 'a' 또는 'b' 다: {cfg.variant!r}")
        self.n, self.cfg = int(n), cfg
        self.lo, self.hi = Q_LO + cfg.ik_margin, Q_HI - cfg.ik_margin
        n = self.n
        self.fresh = np.ones(n, dtype=bool)
        self.phase = np.full(n, APPROACH, dtype=np.int64)
        self.t = np.zeros(n)  # [s] 리셋 뒤 시각 (이번 호출)
        self.k = np.zeros(n, dtype=np.int64)  # 이번 단계에서 보낸 명령 수
        self.p, self.v = np.zeros((n, 7)), np.zeros((n, 7))  # 가속 한계 내부 목표·목표 속도 (IK 단계에서도 이어 둔다)
        self.cmd = np.zeros((n, 7))  # 보낸 팔 관절 목표
        self.q_goal = np.zeros((n, 7))  # PRE IK 목표
        self.ref = np.zeros((n, 3))  # 직전 명령의 손끝 기준 위치 (보정 없는 값)
        self.corr = np.zeros((n, 3))  # 처짐·지연 보정
        self.P0, self.P1, self.T = np.zeros((n, 3)), np.zeros((n, 3)), np.ones(n)  # 구간 시작·끝, 시간 (CLOSE·HOLD 는 P1 = 버틸 점)
        self.R_des = np.tile(np.eye(3), (n, 1, 1))
        self.phi, self.axis, self.off = np.zeros(n), np.zeros((n, 2)), np.zeros(n)  # 닫힘 yaw, 닫힘 축 (수평), 옮김 [m]
        self.xy_sum, self.xy_cnt = np.zeros((n, 2)), np.zeros(n)
        self.arrived, self.wait, self.block_run = np.zeros(n, dtype=bool), np.zeros(n), np.zeros(n)
        self.reason = np.zeros(n, dtype=np.int64)
        self.failed = np.zeros(n, dtype=bool)
        self.attempts, self.blocked_n = np.zeros(n, dtype=np.int64), np.zeros(n, dtype=np.int64)
        self.ik_fail = np.zeros(n, dtype=bool)
        self.handoff_t, self.handoff_d, self.handoff_v = np.full(n, -1.0), np.full(n, np.nan), np.full(n, np.nan)
        self.close_t = np.full(n, -1.0)

    def reset(self, mask=None) -> None:
        """mask (N,) 인 env 를 다음 호출에서 처음부터 (None 이면 모두)."""
        if mask is None:
            self.fresh[:] = True
        else:
            self.fresh |= np.asarray(mask, dtype=bool)

    def _init(self, m, q) -> None:
        self.phase[m], self.t[m], self.k[m] = APPROACH, 0.0, 0
        self.p[m], self.v[m], self.cmd[m], self.q_goal[m] = q[m], 0.0, q[m], q[m]
        self.ref[m], self.corr[m], self.P0[m], self.P1[m], self.T[m] = 0.0, 0.0, 0.0, 0.0, 1.0
        self.R_des[m] = np.eye(3)
        self.phi[m], self.axis[m], self.off[m], self.xy_sum[m], self.xy_cnt[m] = 0.0, 0.0, 0.0, 0.0, 0.0
        self.arrived[m], self.wait[m], self.block_run[m], self.reason[m], self.failed[m] = False, 0.0, 0.0, NO_RETRY, False
        self.attempts[m], self.blocked_n[m], self.ik_fail[m] = 0, 0, False
        self.handoff_t[m], self.handoff_d[m], self.handoff_v[m], self.close_t[m] = -1.0, np.nan, np.nan, -1.0
        self.fresh[m] = False

    # --- 단계 들어가기 ---
    def _enter_seg(self, m, phase: int, P0, P1, speed: float) -> None:
        self.P0[m], self.P1[m] = P0, P1
        self.T[m] = np.maximum(np.linalg.norm(self.P1[m] - self.P0[m], axis=1) / speed, self.cfg.dt)
        self.phase[m], self.k[m] = phase, 0

    def _enter_hold(self, m, P, failed: bool) -> None:
        self.P1[m] = P
        self.phase[m], self.k[m], self.failed[m] = HOLD, 0, failed

    def _enter_retry(self, m, reason: int, tcp_p) -> None:
        c = self.cfg
        self.attempts[m] += 1
        over = m & (self.attempts > c.max_attempts)
        if over.any():
            self.attempts[over] = c.max_attempts
            self._enter_hold(over, tcp_p[over], failed=True)
        ok = m & ~over
        if ok.any():
            self.reason[ok] = reason
            up = np.column_stack([tcp_p[ok, :2], np.maximum(tcp_p[ok, 2], c.z_pre)])
            self._enter_seg(ok, RETRY, tcp_p[ok], up, c.v_retry)

    def _enter_pre(self, m, q, qd, R_cur, cube, psi, first: bool) -> None:
        """PRE 목표 IK (yaw 후보를 지금 닫힘 yaw 에 가까운 순서로) → PRE, 넷 모두 안 풀리면 FALLBACK."""
        c = self.cfg
        idx = np.flatnonzero(m)
        Rm = R_cur[idx]
        phi0 = closing_yaw(Rm)
        s = np.where(Rm[:, 2, 2] < 0.0, -1.0, 1.0)  # 손 z 가 아래면 q7 + δ 는 수평면에서 −δ 돈다 (franka_kin.set_closing_yaw)
        seed0 = (q if first else self.cmd)[idx]
        if first:
            off = np.zeros(len(idx))
        else:
            blk = self.reason[idx] == BLOCK
            off = np.where(blk, np.where(self.blocked_n[idx] <= 1, c.shift, -c.shift), 0.0)
        d_all = wrap(psi[idx, None] + np.arange(4) * (math.pi / 2) - phi0[:, None])
        order = np.argsort(np.abs(d_all), axis=1, kind="stable")
        solved = np.zeros(len(idx), dtype=bool)
        for j in range(4):
            u = np.flatnonzero(~solved)
            if len(u) == 0:
                break
            d = d_all[u, order[u, j]]
            phi = phi0[u] + d
            axis = np.column_stack([np.cos(phi), np.sin(phi)])
            P = np.column_stack([cube[idx[u], :2] + off[u, None] * axis, np.full(len(u), c.z_pre)])
            R = down_rotation(phi)
            seed = seed0[u].copy()
            seed[:, 6] += s[u] * d
            qg, pe, ae = ik(P + self.corr[idx[u]], R, seed, c.ik_goal_iters, self.lo, self.hi)
            ok = (pe <= c.ik_tol_p) & (ae <= c.ik_tol_a)
            g = idx[u[ok]]
            self.q_goal[g], self.phi[g], self.axis[g], self.R_des[g] = qg[ok], phi[ok], axis[ok], R[ok]
            self.off[g], self.ref[g] = off[u[ok]], P[ok]
            solved[u[ok]] = True
        good, bad = idx[solved], idx[~solved]
        self.phase[good], self.k[good], self.arrived[good], self.wait[good] = PRE, 0, False, 0.0
        self.xy_sum[good], self.xy_cnt[good] = 0.0, 0.0
        if first:
            self.p[good], self.v[good] = q[good], qd[good]
        self.phase[bad], self.k[bad], self.ik_fail[bad] = FALLBACK, 0, True

    def __call__(self, obs, raw) -> np.ndarray:
        c, dt = self.cfg, self.cfg.dt
        obs = np.asarray(obs, dtype=np.float64)
        raw = np.asarray(raw, dtype=np.float64)
        q = DEFAULT_ARM + obs[:, OBS_Q]
        fsum = 2.0 * FINGER_OPEN + obs[:, OBS_F].sum(1)
        qd = obs[:, OBS_QD]
        cube = obs[:, OBS_CUBE]
        psi = np.arctan2(obs[:, OBS_YAW.start], obs[:, OBS_YAW.start + 1]) / 4.0
        goal = obs[:, OBS_GOAL]
        a_pol = np.clip(raw, -CLIP_ACTIONS, CLIP_ACTIONS)
        q_pol = DEFAULT_ARM + ACTION_SCALE * a_pol[:, :7]
        if self.fresh.any():
            self._init(self.fresh.copy(), q)
        fr = chain(q)
        tcp_p, R_cur = fr[-1][:, :3, 3], fr[-1][:, :3, :3]
        ph = self.phase.copy()

        # 1. 처짐·지연 보정 적분 (직전 명령의 기준 위치 − 지금 손끝)
        e = self.ref - tcp_p
        near = tcp_p[:, 2] <= c.z_grasp + c.block_h  # 손가락이 큐브 윗면에 얹힐 수 있는 높이 (막힘은 여기서만)
        integ = np.isin(ph, TRACK_PHASES) | ((ph == PRE) & self.arrived)
        integ &= ~((ph == DESCEND) & near & (-e[:, 2] > c.block_dz))
        w = integ[:, None] & ~((ph == PRE)[:, None] & (np.abs(e) > c.corr_err) & (e * self.corr >= 0.0))  # PRE 반 와인드업 (축마다)
        self.corr = np.where(w, np.clip(self.corr + (dt / c.tau_corr) * e, -c.corr_max, c.corr_max), self.corr)

        # 2. 단계 끝 검사 (env 마다 한 번, 지난 step 까지의 상태와 지금 관측으로)
        m = ph == APPROACH
        if m.any():
            dist = np.linalg.norm(tcp_p - cube, axis=1)
            go = m & ((dist <= c.radius) | (self.t >= c.t_handoff - EPS_T))
            if go.any():
                g = np.flatnonzero(go)
                Jv = jacobian([f[g] for f in fr])[:, :3]
                self.handoff_t[g], self.handoff_d[g] = self.t[g], dist[g]
                self.handoff_v[g] = np.linalg.norm((Jv @ qd[g][..., None])[..., 0], axis=1)
                self.attempts[g] = 1
                self._enter_pre(go, q, qd, R_cur, cube, psi, first=True)
        m = (ph == PRE) & self.arrived & ((np.linalg.norm(self.ref - tcp_p, axis=1) <= c.pre_tol) | (self.wait >= c.pre_wait - EPS_T))
        if m.any():
            grasp = np.column_stack([self.ref[m, :2], np.full(int(m.sum()), c.z_grasp)])
            self._enter_seg(m, DESCEND, self.ref[m], grasp, c.v_desc)
            self.block_run[m] = 0.0
        m = ph == DESCEND
        self.block_run = np.where(m & near & ((tcp_p[:, 2] - self.ref[:, 2]) > c.block_dz), self.block_run + dt, 0.0)
        blk = m & (self.block_run >= c.block_t - EPS_T)
        if blk.any():
            self.blocked_n[blk] += 1
            self._enter_retry(blk, BLOCK, tcp_p)
        tau = self.k * dt
        end = m & ~blk & (tau >= self.T - EPS_T) & (
            (np.linalg.norm(self.P1 - tcp_p, axis=1) <= c.desc_tol) | (tau >= self.T + c.desc_wait - EPS_T))
        if end.any():
            self.phase[end], self.k[end] = CLOSE, 0
            self.close_t[end & (self.close_t < 0.0)] = self.t[end & (self.close_t < 0.0)]
        m = (ph == CLOSE) & (self.k * dt >= c.t_close - EPS_T)
        if m.any():
            ok, bad = m & (fsum >= c.grip_min), m & (fsum < c.grip_min)
            if ok.any():
                top = np.column_stack([self.P1[ok, :2], goal[ok, 2] - c.depth])
                self._enter_seg(ok, LIFT, self.P1[ok], top, c.v_lift)
            if bad.any():
                self._enter_retry(bad, MISS, tcp_p)
        held = np.isin(ph, (LIFT, CARRY, POLICY_CARRY)) | ((ph == HOLD) & ~self.failed)
        drop = held & (fsum < c.grip_min)
        if drop.any():
            self._enter_retry(drop, DROP, tcp_p)
        m = (ph == LIFT) & ~drop & (self.k * dt >= self.T - EPS_T)
        if m.any():
            if c.variant == "a":
                self._enter_seg(m, CARRY, self.P1[m], np.column_stack([goal[m, :2], self.P1[m, 2]]), c.v_carry)
            else:
                self.phase[m], self.k[m] = POLICY_CARRY, 0
        m = (ph == CARRY) & ~drop & (self.k * dt >= self.T - EPS_T)
        if m.any():
            self._enter_hold(m, self.P1[m], failed=False)
        m = (ph == RETRY) & (self.k * dt >= self.T - EPS_T)
        if m.any():
            self._enter_pre(m, q, qd, R_cur, cube, psi, first=False)

        # 3. 이번 명령
        self.k += 1
        ph = self.phase
        m = np.isin(ph, POLICY_PHASES)
        if m.any():
            self.p[m], self.v[m] = accel_limited_step(self.p[m], self.v[m], q_pol[m], c.acc, V_LIM, Q_LO, Q_HI, dt)
            self.cmd[m] = self.p[m]
        m = ph == PRE
        if m.any():
            self.xy_sum[m] += cube[m, :2]
            self.xy_cnt[m] += 1.0
            xy = self.xy_sum[m] / self.xy_cnt[m, None] + self.off[m, None] * self.axis[m]
            self.ref[m] = np.column_stack([xy, np.full(len(xy), c.z_pre)])
            qg, _, _ = ik(self.ref[m] + self.corr[m], self.R_des[m], self.q_goal[m], c.ik_track_iters, self.lo, self.hi)
            self.q_goal[m] = qg
            self.p[m], self.v[m] = accel_limited_step(self.p[m], self.v[m], qg, c.acc, c.v_pre, Q_LO, Q_HI, dt)
            self.cmd[m] = self.p[m]
            self.wait[m] = np.where(self.arrived[m], self.wait[m] + dt, 0.0)
            self.arrived[m] |= np.abs(qg - self.p[m]).max(1) <= c.arrive_tol
        m = np.isin(ph, TRACK_PHASES)
        if m.any():
            seg = np.isin(ph, SEG_PHASES)
            if seg.any():
                s = min_jerk(self.k[seg] * dt / self.T[seg])
                self.ref[seg] = self.P0[seg] + s[:, None] * (self.P1[seg] - self.P0[seg])
            still = m & ~seg
            self.ref[still] = self.P1[still]
            qn, _, _ = ik(self.ref[m] + self.corr[m], self.R_des[m], self.cmd[m], c.ik_track_iters, self.lo, self.hi)
            self.v[m] = (qn - self.cmd[m]) / dt
            self.p[m], self.cmd[m] = qn, qn

        grip = np.full(self.n, 2.0)
        grip[np.isin(ph, (CLOSE, LIFT, CARRY)) | ((ph == HOLD) & ~self.failed)] = -2.0
        m = ph == POLICY_CARRY
        grip[m] = np.minimum(a_pol[m, 7], 0.99)
        m = ph == FALLBACK
        grip[m] = a_pol[m, 7]
        self.t += dt
        arm = np.clip((self.cmd - DEFAULT_ARM) / ACTION_SCALE, -CLIP_ACTIONS, CLIP_ACTIONS)
        return np.column_stack([arm, grip])
