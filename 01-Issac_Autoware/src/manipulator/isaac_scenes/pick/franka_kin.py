# Franka Panda 순·역운동학 (수정 DH, 손끝 TCP = panda_hand + 0.1034) 과 운반·놓기 관절 경로 검사 (numpy 만, Kit 없음)
"""놓기 동작 (정해진 동작) 과 운반 자세 고르기에 쓴다.

- 좌표는 panda_link0 기준이다 (z 위). base_link 기준이 필요하면 LINK0 를 더한다 (link0 은 회전 없이 base_link 위 (0.30, 0, 0.28)).
- IK 는 5차원이다. 손끝 위치 3 + 손 z 축 (접근 방향) 2 를 맞추고, 손 z 축 둘레 회전 (yaw) 은 시작 자세 가까이 둔다.
- 경로 검사는 관절 원점·손끝을 반경 있는 점으로 보고, 쥔 큐브는 손끝 기준 상대 위치로 옮긴 정육면체로 본다.
- 바구니 싣기·꺼내기는 더 촘촘한 모형을 쓴다. 링크 선분 캡슐 (mast_check 와 같음), 손 몸체·손가락 상자 (USD 충돌 메시 범위),
  쥔 큐브 상자, 상자–상자 정확 거리. 관절 한계는 Franka 사양 ∩ USD (Isaac 6.1 에셋) 를 넘겨 쓴다 (기본 한계는 그대로).
"""
import math

import numpy as np

DH = ((0.0, 0.333, 0.0), (0.0, 0.0, -math.pi / 2), (0.0, 0.316, math.pi / 2), (0.0825, 0.0, math.pi / 2),
      (-0.0825, 0.384, -math.pi / 2), (0.0, 0.0, math.pi / 2), (0.088, 0.0, math.pi / 2))  # (a, d, alpha), T = Rx(α)·Tx(a)·Rz(q)·Tz(d)
FLANGE_D = 0.107  # [m] link7 → flange
HAND_YAW = -math.pi / 4  # panda_hand = flange 를 z 로 −45°
TCP_D = 0.1034  # [m] panda_hand → 손끝 가운데 (franka_mm_lab ee_frame)
Q_LO = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
Q_HI = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])
LINK0 = np.array([0.30, 0.0, 0.28])  # base_link → panda_link0 [m] (pick_geometry.LINK0_OFFSET)
LINK_R = 0.08  # [m] 링크를 감싸는 반경 (franka_mm_lab mast_check ARM_R)
HAND_R = 0.11  # [m] 손 (폭 0.2 m) 을 감싸는 반경 (mast_check HAND_R)
FINGER_R = 0.03  # [m] 손끝 (손가락 끝 둘레, 쥔 큐브는 꼭짓점으로 따로 센다)
CUBE_HALF = 0.024  # [m]
DOWN = np.array([0.0, 0.0, -1.0])
# Isaac 6.1 ridgeback_franka.usd 관절 한계 (도 → rad). j4 아래·j6 위가 사양보다 좁고 나머지는 넓다
Q_LO_USD = np.radians([-170.0023, -105.0002, -170.0023, -171.8873, -170.0023, -5.0019, -170.0023])
Q_HI_USD = np.radians([170.0023, 105.0002, 170.0023, 4.9847, 170.0023, 171.8873, 170.0023])
# panda_hand 프레임 충돌 메시 범위 [m] (USD, x·y·z 각 (아래, 위)). 손가락은 왼쪽 기준이고 y 는 손가락 관절 값 w 에 더한다
# (오른쪽은 y 거울). 손가락 관절 원점은 손 z 0.0584, USD 기본 자세 w 0.035 에서 메시를 쟀다. 뿌리 안쪽 2.6 mm 오목은 채운다
HAND_BOX = ((-0.0316, 0.0316), (-0.1040, 0.1004), (-0.0259, 0.0660))
FINGER_Z0 = 0.0584
FINGER_ROOT = ((-0.0105, 0.0105), (-0.0001, 0.0264), (0.0585, 0.0944))
FINGER_TIP = ((-0.0088, 0.0088), (-0.0001, 0.0144), (0.0944, 0.1122))
FINGER_MAX = 0.04  # [m] 손가락 관절 열림 한계 (한쪽)
CAPSULE_N = 33  # 선분마다 점 수 (mast_check SAMPLES)


def _dh(a, d, alpha, q):
    ca, sa, cq, sq = math.cos(alpha), math.sin(alpha), math.cos(q), math.sin(q)
    return np.array([[cq, -sq, 0.0, a], [sq * ca, cq * ca, -sa, -d * sa], [sq * sa, cq * sa, ca, d * ca], [0.0, 0.0, 0.0, 1.0]])


def chain(q):
    """관절 프레임 1..7, flange, panda_hand, TCP 의 4×4 (link0 기준) 목록."""
    M, out = np.eye(4), []
    for (a, d, al), qi in zip(DH, q):
        M = M @ _dh(a, d, al, float(qi))
        out.append(M.copy())
    M = M @ _dh(0.0, FLANGE_D, 0.0, 0.0)
    out.append(M.copy())
    H = M @ _dh(0.0, 0.0, 0.0, HAND_YAW)
    out.append(H)
    out.append(H @ _dh(0.0, TCP_D, 0.0, 0.0))
    return out


def tcp(q):
    """손끝 4×4 (link0 기준)."""
    return chain(q)[-1]


def jacobian(q):
    """손끝의 기하 야코비안 [6, 7] (위 3 = 선속도, 아래 3 = 각속도, link0 기준)."""
    fr = chain(q)
    p = fr[-1][:3, 3]
    J = np.zeros((6, 7))
    for i in range(7):
        z, o = fr[i][:3, 2], fr[i][:3, 3]
        J[:3, i] = np.cross(z, p - o)
        J[3:, i] = z
    return J


def axis_error(z_cur, z_des):
    """z_cur 을 z_des 로 돌리는 회전 벡터 (축 × 각)."""
    c = np.cross(z_cur, z_des)
    s, cth = np.linalg.norm(c), float(np.dot(z_cur, z_des))
    if s < 1e-12:
        return np.zeros(3) if cth > 0 else np.array([math.pi, 0.0, 0.0])
    return c / s * math.atan2(s, cth)


def ik(p_des, q_seed, z_des=DOWN, iters=300, damping=0.05, step_max=0.2, null_gain=0.1, tol_p=1e-4, tol_a=1e-3, lo=Q_LO, hi=Q_HI):
    """손끝을 p_des (link0 기준), 손 z 축을 z_des 로 → (관절 7, 성공, 위치 오차 [m], 각 오차 [rad]).

    감쇠 최소제곱에 시작 자세 쪽 영공간 당김을 더한다 (yaw 와 팔꿈치가 시작 자세 가까이 남는다). 관절 한계 (lo, hi) 안으로 자른다.
    감쇠가 있으면 당김이 정확한 영공간이 아니라 위치 오차가 조금 남으므로, 마지막 1/3 은 감쇠 1e-3·당김 없이 다듬는다."""
    q = np.clip(np.asarray(q_seed, float).copy(), lo, hi)
    seed = q.copy()
    z_des = np.asarray(z_des, float) / np.linalg.norm(z_des)
    P = np.eye(3) - np.outer(z_des, z_des)  # z_des 둘레 회전은 묻지 않는다
    for it in range(iters):
        T = tcp(q)
        ep = np.asarray(p_des, float) - T[:3, 3]
        ea = axis_error(T[:3, 2], z_des)
        if np.linalg.norm(ep) < tol_p and np.linalg.norm(ea) < tol_a:
            break
        refine = it >= 2 * iters // 3
        lam, gain = (1e-3, 0.0) if refine else (damping, null_gain)
        J6 = jacobian(q)
        J = np.vstack([J6[:3], P @ J6[3:]])
        e = np.concatenate([ep, P @ ea])
        JJ = J @ J.T + lam ** 2 * np.eye(6)
        pinv = J.T @ np.linalg.solve(JJ, np.eye(6))
        dq = pinv @ e + (np.eye(7) - pinv @ J) @ (gain * (seed - q))
        n = np.abs(dq).max()
        if n > step_max:
            dq *= step_max / n
        q = np.clip(q + dq, lo, hi)
    T = tcp(q)
    pe, ae = float(np.linalg.norm(np.asarray(p_des) - T[:3, 3])), float(np.linalg.norm(axis_error(T[:3, 2], z_des)))
    return q, bool(pe < 10 * tol_p and ae < 10 * tol_a), pe, ae


def interp(q0, q1, n=31):
    """관절 공간 직선 보간 n 점 (양 끝 포함)."""
    s = np.linspace(0.0, 1.0, n)[:, None]
    return (1.0 - s) * np.asarray(q0, float) + s * np.asarray(q1, float)


def body_points(q, cube_off=None):
    """base_link 기준 (점 [N, 3], 반경 [N]) — 관절 원점 1..7·flange (LINK_R), 손 (HAND_R), 손끝 (FINGER_R), 쥔 큐브 꼭짓점 8개 (0).

    cube_off 는 손끝 프레임 기준 큐브 가운데 (None 이면 큐브 없음)."""
    fr = chain(q)
    pts = [f[:3, 3] for f in fr[:8]] + [fr[8][:3, 3], fr[9][:3, 3]]
    rad = [LINK_R] * 8 + [HAND_R, FINGER_R]
    if cube_off is not None:
        c = fr[9][:3, :3] @ np.asarray(cube_off, float) + fr[9][:3, 3]
        corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * CUBE_HALF
        pts += list(c + corners @ fr[9][:3, :3].T)
        rad += [0.0] * 8
    return np.asarray(pts) + LINK0, np.asarray(rad)


def footprint_margin(q, cube_off=None, half=(0.48, 0.3965), z_max=1.30):
    """외형 상자 (±half, z ≤ z_max, base_link) 안으로 남는 최소 여유 [m] (음수면 밖)."""
    p, r = body_points(q, cube_off)
    return float(min((half[0] - np.abs(p[:, 0]) - r).min(), (half[1] - np.abs(p[:, 1]) - r).min(), (z_max - p[:, 2] - r).min()))


def cube_bottom(q, cube_off=(0.0, 0.0, 0.0)):
    """쥔 큐브 꼭짓점의 가장 낮은 z (base_link) [m]."""
    p, r = body_points(q, cube_off)
    return float(p[-8:, 2].min())


def path_check(qs, cube_off=None, table=None, base_top=0.28, base_half=(0.48, 0.3965), tcp_r=FINGER_R):
    """관절 경로 (N, 7) 검사 → {cube_table, links_table, cube_base} 최소 여유 [m] (해당 없으면 inf).

    table 은 base_link 기준 (x0, x1, y0, y1, 윗면 높이). cube_table = 탁자 위에 든 큐브 밑면 − 윗면,
    links_table = 탁자 위에 든 링크 점 (z − r) − 윗면, cube_base = 베이스 윗판 위에 든 큐브 밑면 − base_top.
    tcp_r 은 손끝 점 반경이다. 쥔 큐브를 내려놓을 때는 손가락 패드 끝 (손끝 아래 약 1 cm) 만 보면 되어 작게 준다."""
    out = {"cube_table": math.inf, "links_table": math.inf, "cube_base": math.inf}
    for q in qs:
        p, r = body_points(q, cube_off)
        r = r.copy()
        r[9] = tcp_r
        n_body = len(p) - (8 if cube_off is not None else 0)
        if table is not None:
            x0, x1, y0, y1, top = table
            over = (p[:, 0] > x0) & (p[:, 0] < x1) & (p[:, 1] > y0) & (p[:, 1] < y1)
            if over[:n_body].any():
                out["links_table"] = min(out["links_table"], float((p[:n_body, 2] - r[:n_body])[over[:n_body]].min() - top))
            if cube_off is not None and over[n_body:].any():
                out["cube_table"] = min(out["cube_table"], float(p[n_body:, 2][over[n_body:]].min() - top))
        if cube_off is not None:
            c = p[n_body:]
            on = (np.abs(c[:, 0]) < base_half[0]) & (np.abs(c[:, 1]) < base_half[1])
            if on.any():
                out["cube_base"] = min(out["cube_base"], float(c[on, 2].min() - base_top))
    return out


# --- 바구니 싣기·꺼내기용 모형 ---
def joint_limits(margin=0.0):
    """Franka 사양 ∩ USD 관절 한계에 margin [rad] 여유를 둔 (lo, hi)."""
    return np.maximum(Q_LO, Q_LO_USD) + margin, np.minimum(Q_HI, Q_HI_USD) - margin


def closing_yaw(q):
    """손가락 닫는 축 (손 y 축) 의 수평 방향 [rad, link0 = base_link 방향]. 손이 아래를 볼 때 쓴다."""
    R = tcp(q)[:3, :3]
    return math.atan2(R[1, 1], R[0, 1])


def set_closing_yaw(q, yaw, lo=Q_LO, hi=Q_HI, period=math.pi):
    """q7 만 돌려 닫는 축을 yaw (period 주기) 로 맞춘 관절, 없으면 None.

    손끝·flange·손은 모두 j7 축 위라 손끝 위치와 손 z 축은 그대로다. 한계 안 해 중 지금 q7 에 가장 가까운 것을 고른다."""
    q = np.asarray(q, float)
    s = -1.0 if tcp(q)[2, 2] < 0 else 1.0  # 손 z 가 아래면 q7 + δ 는 수평면에서 −δ 돈다
    d = (yaw - closing_yaw(q) + period / 2) % period - period / 2
    ok = [c for c in (q[6] + s * (d + k * period) for k in range(-4, 5)) if lo[6] <= c <= hi[6]]
    if not ok:
        return None
    out = q.copy()
    out[6] = min(ok, key=lambda c: abs(c - q[6]))
    return out


def capsule_points(q, n=CAPSULE_N, w=FINGER_MAX):
    """mast_check 와 같은 캡슐 모형 (base_link) → (점 [N, 3], 반지름 [N], 선분 번호 [N]).

    선분 0–6 은 링크1 → … → 링크7 → 손 (반지름 LINK_R), 7·8 은 손 → 손가락 관절 원점 (HAND_R, 손을 넉넉히 감쌈)."""
    fr = chain(q)
    nodes = [f[:3, 3] for f in fr[:7]] + [fr[8][:3, 3]]
    segs = [(nodes[i], nodes[i + 1], LINK_R) for i in range(7)]
    H = fr[8]
    for s in (1.0, -1.0):
        segs.append((H[:3, 3], H[:3, :3] @ np.array([0.0, s * w, FINGER_Z0]) + H[:3, 3], HAND_R))
    t = np.linspace(0.0, 1.0, n)[:, None]
    pts = np.vstack([a + t * (b - a) for a, b, _ in segs]) + LINK0
    return pts, np.concatenate([np.full(n, r) for *_, r in segs]), np.repeat(np.arange(len(segs)), n)


def _box(T, rng):
    """프레임 T (link0 기준 4×4) 안 축 정렬 범위 → base_link 기준 상자 (가운데, 회전, 반길이)."""
    lo, hi = np.array([r[0] for r in rng]), np.array([r[1] for r in rng])
    return T[:3, :3] @ ((lo + hi) / 2) + T[:3, 3] + LINK0, T[:3, :3].copy(), (hi - lo) / 2


def hand_boxes(q, w=FINGER_MAX):
    """손 몸체와 손가락 (뿌리·끝, 왼·오른) 상자 [(이름, 가운데, 회전, 반길이)] (base_link). w 는 손가락 관절 값 (한쪽)."""
    H = chain(q)[8]
    out = [("hand", *_box(H, HAND_BOX))]
    for side, sgn in (("left", 1.0), ("right", -1.0)):
        for part, rng in (("root", FINGER_ROOT), ("tip", FINGER_TIP)):
            y0, y1 = w + rng[1][0], w + rng[1][1]
            out.append((f"{side}_{part}", *_box(H, (rng[0], (y0, y1) if sgn > 0 else (-y1, -y0), rng[2]))))
    return out


def cube_box(q, off, R_off=None):
    """쥔 큐브 상자 (base_link). off·R_off 는 손끝 (TCP) 프레임 기준 큐브 가운데·회전."""
    T = tcp(q)
    R = T[:3, :3] if R_off is None else T[:3, :3] @ np.asarray(R_off, float)
    return T[:3, :3] @ np.asarray(off, float) + T[:3, 3] + LINK0, R, np.full(3, CUBE_HALF)


_SIGNS = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
_EDGES = np.array([(i, j) for i in range(8) for j in range(i + 1, 8) if bin(i ^ j).count("1") == 1])  # 꼭짓점 쌍 12개


def box_corners(c, R, h):
    return np.asarray(c, float) + (_SIGNS * np.asarray(h, float)) @ np.asarray(R, float).T


def point_box_dist(P, c, R, h):
    """점들 [N, 3] 과 상자 (가운데 c, 회전 R (열 = 축), 반길이 h) 사이 부호 거리 [N]. 안이면 음수 (가장 얕은 면까지)."""
    d = np.abs((np.atleast_2d(P) - c) @ R) - h
    return np.where(np.all(d <= 0.0, axis=1), d.max(axis=1), np.linalg.norm(np.maximum(d, 0.0), axis=1))


def _seg_seg(p1, q1, p2, q2):
    """선분 쌍들 [M, 3] 사이 최근접 거리 [M] (Ericson, Real-Time Collision Detection 5.1.9, 길이 0 이 아닌 선분)."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = (d1 * d1).sum(1), (d2 * d2).sum(1), (d2 * r).sum(1)
    c, b = (d1 * r).sum(1), (d1 * d2).sum(1)
    den = a * e - b * b
    s = np.where(den > 1e-14, np.clip((b * f - c * e) / np.where(den > 1e-14, den, 1.0), 0.0, 1.0), 0.0)
    t = (b * s + f) / e
    s = np.where(t < 0.0, np.clip(-c / a, 0.0, 1.0), np.where(t > 1.0, np.clip((b - c) / a, 0.0, 1.0), s))
    t = np.clip(t, 0.0, 1.0)
    return np.linalg.norm((p1 + d1 * s[:, None]) - (p2 + d2 * t[:, None]), axis=1)


def _sat_overlap(A, B):
    """분리축 15개로 본 최소 겹침 [m] (떨어져 있거나 닿기만 하면 None)."""
    (ca, Ra, ha), (cb, Rb, hb) = A, B
    ax = [Ra[:, i] for i in range(3)] + [Rb[:, i] for i in range(3)]
    for i in range(3):
        for j in range(3):
            v = np.cross(Ra[:, i], Rb[:, j])
            n = np.linalg.norm(v)
            if n > 1e-9:
                ax.append(v / n)
    ax = np.asarray(ax)
    o = (np.abs(ax @ Ra) @ ha) + (np.abs(ax @ Rb) @ hb) - np.abs(ax @ (np.asarray(cb) - np.asarray(ca)))
    return None if (o <= 0.0).any() else float(o.min())


def box_box_dist(A, B, cap=None):
    """두 상자 (가운데, 회전, 반길이) 사이 거리 [m]. 떨어져 있으면 정확 (꼭짓점–상자, 모서리–모서리), 겹치면 음수 (최소 겹침).

    cap 을 주면 외접구로 본 하한이 cap 이상일 때 그 하한을 돌려준다 (먼 쌍은 계산하지 않음)."""
    A = tuple(np.asarray(x, float) for x in A)
    B = tuple(np.asarray(x, float) for x in B)
    if cap is not None:
        lb = float(np.linalg.norm(B[0] - A[0]) - np.linalg.norm(A[2]) - np.linalg.norm(B[2]))
        if lb >= cap:
            return lb
    pen = _sat_overlap(A, B)
    if pen is not None:
        return -pen
    Ca, Cb = box_corners(*A), box_corners(*B)
    d = min(point_box_dist(Ca, *B).min(), point_box_dist(Cb, *A).min())
    ia, ib = np.repeat(_EDGES, len(_EDGES), axis=0), np.tile(_EDGES, (len(_EDGES), 1))
    return float(min(d, _seg_seg(Ca[ia[:, 0]], Ca[ia[:, 1]], Cb[ib[:, 0]], Cb[ib[:, 1]]).min()))
