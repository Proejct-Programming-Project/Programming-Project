# v8 넘겨받기 core (handoff.py) 의 순기구학·IK·가속 한계·단계 전이 (막힘·놓침·떨어뜨림·시도 소진·IK 실패·V-b) 를 Kit·GPU 없이 보는 시험 (직접 실행)
# 실행: python3 tests/test_handoff.py (numpy 만 쓴다)
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "source", "franka_mm", "franka_mm", "tasks",
                                "lift_ridgeback"))
import handoff as ho  # noqa: E402

A, PRE, DES, CLO, LIF, CAR, HOL, PC, RET, FB = (ho.APPROACH, ho.PRE, ho.DESCEND, ho.CLOSE, ho.LIFT, ho.CARRY, ho.HOLD,
                                                ho.POLICY_CARRY, ho.RETRY, ho.FALLBACK)

# Isaac 이 잰 panda_hand 자세 (link0 기준, float32). logs/pick/k0/m8/golden_cpu_s7_v7task_v6r_model9494.npz 의 step 0·12·40·120
GOLDEN_HAND = (
    ((0.0, -0.6579999924, 0.0, -1.9149999619, 0.0, 1.2569999695, 0.7409999967),
     (0.2998134976, 0.000000065, 0.7234778404),
     (0.9990145607, 0.0443836434, 0.0000002192, 0.0443836523, -0.9990148034, 0.0000000985, 0.0000002234, -0.0000000887,
      -1.0000002429)),
    ((0.3684509397, -0.2582245171, 0.3599930704, -1.6209080219, 0.445651859, 1.5064833164, 1.2437787056),
     (0.2946031902, 0.3685028409, 0.7238142474),
     (0.9459826922, 0.2891874935, -0.1465855897, 0.3224972771, -0.8858063474, 0.3336801061, -0.0333503429, -0.3629290604,
      -0.9312196517)),
    ((0.6466711164, -0.0849858969, 0.085195981, -1.6080046892, -0.0801109672, 1.4210013151, 1.4563840628),
     (0.3856638295, 0.3364171658, 0.6404872224),
     (0.9983970661, 0.0534964851, -0.018477677, 0.0505872742, -0.9898848951, -0.1325478092, -0.0253816142, 0.1314006085,
      -0.9910044163)),
    ((0.6951918602, -0.0350855589, 0.0159656052, -1.4049816132, 0.1950740665, 1.1595882177, 1.4026443958),
     (0.3575740085, 0.3424162825, 0.6886146053),
     (0.9497026979, 0.1471752174, -0.2764131648, 0.1519122213, -0.9883844636, -0.0043205657, -0.2738383801, -0.0378872871,
      -0.9610291023)),
)
CUBE_XYZ = (0.55, 0.12, ho.Z_REST)
CUBE = 0.024  # [m] 큐브 반변
TIP_HALF_X, TIP_PAD, TIP_BELOW = 0.0088, 0.0144, 0.0088  # 손가락 끝 반폭 (손 x)·두께 (손 y)·손끝 아래 길이 (franka_kin.FINGER_TIP)


class Plant:
    """시험용 단순 물리 (env 1). 팔은 (목표 − 처짐) 쪽으로 1차 지연 (τ 0.03 s), 손가락은 0.2 m/s 로 움직인다.
    열린 손가락이 큐브 윗면에 얹히면 더 못 내려가고 (막힘), 닫을 때 큐브가 손가락 사이면 48 mm 에서 서고 큐브가 손끝을 따라간다.
    큐브 면은 손 축과 나란하다고 본다 (core 가 닫힘 yaw 를 큐브 yaw + k·90° 로 맞춘다). bias 는 관측 큐브 위치 오차다."""

    TAU, V_F = 0.03, 0.2
    SAG = np.array([0.0, 0.02, 0.0, 0.015, 0.0, -0.01, 0.0])  # [rad] 중력 처짐 흉내 (실제 관절 = 목표 − SAG)

    def __init__(self, dt, cube, yaw, goal):
        self.dt, self.yaw = dt, yaw
        self.q, self.qd = ho.DEFAULT_ARM[None].copy(), np.zeros((1, 7))
        self.f = 0.04  # 손가락 한쪽 값 (두 손가락 같다)
        self.closed, self.held, self.off = False, False, np.zeros(3)
        self.cube, self.goal = np.array([cube], float), np.array([goal], float)
        self.bias, self.last = np.zeros(3), np.zeros((1, 8))

    def obs(self):
        o = np.zeros((1, 34))
        o[:, 0:7] = self.q - ho.DEFAULT_ARM
        o[:, 7:9] = self.f - 0.04
        o[:, 9:16] = self.qd
        o[:, 18:21] = self.cube + self.bias
        o[:, 21], o[:, 22] = math.sin(4 * self.yaw), math.cos(4 * self.yaw)
        o[:, 23:26] = self.goal
        o[:, 26:34] = self.last
        return o

    def _rel(self, T):
        """손끝 프레임의 큐브 중심 (x 손가락 폭, y 닫힘 축, z 손 아래)."""
        return T[0, :3, :3].T @ (self.cube[0] - T[0, :3, 3])

    def _on_top(self, T):
        d, w = self._rel(T), self.f
        if abs(d[0]) >= CUBE + TIP_HALF_X:
            return False
        lo, hi = d[1] - CUBE, d[1] + CUBE
        over = (w < hi and w + TIP_PAD > lo) or (-w - TIP_PAD < hi and -w > lo)
        return over and T[0, 2, 3] - TIP_BELOW < self.cube[0, 2] + CUBE

    def _between(self, T):
        d = self._rel(T)
        return abs(d[0]) <= 0.02 and abs(d[1]) <= 0.016 and abs(d[2]) <= 0.02

    def drop(self):
        self.held = False
        self.cube[0, 2] = ho.Z_REST

    def step(self, act):
        a = np.clip(act, -10.0, 10.0)
        self.last = a.copy()
        target = ho.DEFAULT_ARM + 0.5 * a[0, :7] - self.SAG
        qn = self.q + (1.0 - math.exp(-self.dt / self.TAU)) * (target - self.q)
        if not self.held and self._on_top(ho.tcp(qn)):
            qn = self.q.copy()
        self.qd, self.q = (qn - self.q) / self.dt, qn
        self.closed = a[0, 7] < -1.0 or (self.closed and not a[0, 7] > 1.0)
        T = ho.tcp(self.q)
        if self.closed:
            stop = CUBE if (self.held or self._between(T)) else 0.0
            self.f = max(self.f - self.V_F * self.dt, stop)
            if not self.held and stop > 0.0 and self.f <= stop:
                self.held, self.off = True, self._rel(T)
        else:
            self.f = min(self.f + self.V_F * self.dt, 0.04)
            if self.held:
                self.drop()
        if self.held:
            self.cube[0] = T[0, :3, 3] + T[0, :3, :3] @ self.off


def approach_raw(cube, yaw_off=0.4, raw7=1.5):
    """시험용 정책 출력 (자르기 안). 손끝이 큐브 위 4 cm, 손 아래, 닫힘 yaw = 준비 자세 + yaw_off 인 관절 목표."""
    phi = ho.closing_yaw(ho.tcp(ho.DEFAULT_ARM[None])[:, :3, :3]) + yaw_off
    seed = ho.DEFAULT_ARM[None].copy()
    seed[0, 6] -= yaw_off
    q, pe, ae = ho.ik(np.array([[cube[0], cube[1], cube[2] + 0.04]]), ho.down_rotation(phi), seed, 200, ho.Q_LO + 0.05,
                      ho.Q_HI - 0.05)
    assert pe[0] < 1e-3 and ae[0] < 1e-2
    return np.concatenate([(q[0] - ho.DEFAULT_ARM) / ho.ACTION_SCALE, [raw7]])[None]


def run(dt=0.02, seconds=6.0, variant="a", cube=CUBE_XYZ, yaw=0.3, goal=None, raw=None, hook=None, radius=0.16, cfg_kw=None):
    goal = (cube[0] + 0.03, cube[1] - 0.02, ho.Z_REST + 0.08) if goal is None else goal
    plant = Plant(dt, cube, yaw, goal)
    core = ho.Handoff(1, ho.HandoffCfg(radius=radius, variant=variant, dt=dt, **(cfg_kw or {})))
    raw = approach_raw(cube) if raw is None else raw
    log = {"phase": [], "act": [], "tcp": []}
    for _ in range(int(round(seconds / dt))):
        if hook is not None:
            hook(core, plant)
        a = core(plant.obs(), raw)
        log["phase"].append(int(core.phase[0]))
        log["act"].append(a[0].copy())
        plant.step(a)
        log["tcp"].append(ho.tcp(plant.q)[0, :3, 3])
    return core, plant, {k: np.array(v) for k, v in log.items()}


def order(ph):
    """연속 중복을 뺀 단계 순서."""
    return [int(p) for i, p in enumerate(ph) if i == 0 or p != ph[i - 1]]


def first_t(ph, phase, dt):
    return float(np.flatnonzero(ph == phase)[0]) * dt


def axis_bias(core, mm, across=False):
    """core 가 고른 닫힘 축 (across 면 손가락 폭 방향) 으로 mm [m] 만큼의 관측 오차."""
    ax = core.axis[0]
    return mm * (np.array([-ax[1], ax[0], 0.0]) if across else np.array([ax[0], ax[1], 0.0]))


def rodrigues(axis, th):
    n = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0.0, -n[2], n[1]], [n[2], 0.0, -n[0]], [-n[1], n[0], 0.0]])
    return np.eye(3) + math.sin(th) * K + (1.0 - math.cos(th)) * K @ K


def test_fk_matches_isaac_hand():
    for q, p, R in GOLDEN_HAND:
        fr = ho.chain(np.array([q]))
        H = fr[8][0]
        assert np.abs(H[:3, 3] - p).max() < 1e-5, (H[:3, 3], p)
        assert np.abs(H[:3, :3].ravel() - R).max() < 1e-5
        T = fr[-1][0]  # 손끝 = 손 + 0.1034 (손 z 축)
        assert np.allclose(T[:3, 3], H[:3, 3] + 0.1034 * H[:3, 2], atol=1e-12) and np.allclose(T[:3, :3], H[:3, :3])
    q = np.array([g[0] for g in GOLDEN_HAND])  # 묶음 = 하나씩
    assert np.allclose(ho.tcp(q), np.stack([ho.tcp(q[i:i + 1])[0] for i in range(len(q))]), atol=1e-15)


def test_rotvec_round_trip():
    rng = np.random.default_rng(1)
    for th in (0.0, 1e-8, 0.5, 2.0, 3.0, 3.13, math.pi - 1e-6):
        for _ in range(5):
            n = rng.normal(size=3)
            n /= np.linalg.norm(n)
            r = ho.rotvec(rodrigues(n, th)[None])[0]
            assert np.allclose(r, n * th, atol=1e-6), (th, r, n * th)


def test_jacobian_matches_finite_difference():
    rng = np.random.default_rng(2)
    q = ho.DEFAULT_ARM + rng.uniform(-0.5, 0.5, (4, 7))
    J = ho.jacobian(ho.chain(q))
    h = 1e-6
    for i in range(7):
        dq = np.zeros(7)
        dq[i] = h
        Tp, Tm = ho.tcp(q + dq), ho.tcp(q - dq)
        assert np.allclose((Tp[:, :3, 3] - Tm[:, :3, 3]) / (2 * h), J[:, :3, i], atol=1e-6)
        w = ho.rotvec(Tp[:, :3, :3] @ Tm[:, :3, :3].transpose(0, 2, 1)) / (2 * h)
        assert np.allclose(w, J[:, 3:, i], atol=1e-6)


def test_ik_random_poses():
    rng = np.random.default_rng(0)
    lo, hi = ho.Q_LO + 0.05, ho.Q_HI - 0.05
    q_true = np.clip(ho.DEFAULT_ARM + rng.uniform(-0.6, 0.6, (64, 7)), lo, hi)
    T = ho.tcp(q_true)
    seed = np.clip(q_true + rng.uniform(-0.25, 0.25, (64, 7)), lo, hi)
    q, pe, ae = ho.ik(T[:, :3, 3], T[:, :3, :3], seed, 100, lo, hi)
    assert pe.max() <= 1e-3 and ae.max() <= math.radians(0.5), (pe.max(), np.degrees(ae.max()))
    assert np.all(q >= lo) and np.all(q <= hi)


def test_ik_top_grasp_workspace():
    """큐브 놓는 범위 (link0 반경 0.38–0.60 m, 방위 ±55°) 의 쥐기·PRE·가장 높은 들기 높이에서 손 아래, yaw ±45° 자세."""
    lo, hi = ho.Q_LO + 0.05, ho.Q_HI - 0.05
    phi0 = ho.closing_yaw(ho.tcp(ho.DEFAULT_ARM[None])[:, :3, :3])[0]
    P, phi, seed = [], [], []
    for rad in (0.38, 0.49, 0.60):
        for b in np.radians([-55.0, 0.0, 55.0]):
            for z in (0.459, 0.519, 0.579):
                for dy in (-math.pi / 4, 0.0, math.pi / 4):
                    P.append((rad * math.cos(b), rad * math.sin(b), z))
                    phi.append(phi0 + b + dy)
                    s = ho.DEFAULT_ARM.copy()
                    s[0], s[6] = b, s[6] - dy
                    seed.append(s)
    q, pe, ae = ho.ik(np.array(P), ho.down_rotation(np.array(phi)), np.array(seed), 100, lo, hi)
    assert pe.max() <= 1e-3 and ae.max() <= math.radians(0.5), (pe.max(), np.degrees(ae.max()))


def test_accel_limited_step_bounds():
    dt, acc = 0.02, 100.0
    p, v = np.zeros(7), np.zeros(7)
    goal = np.array([1.0, -0.5, 0.3, -2.0, -1.0, 0.05, 2.5])
    for _ in range(200):
        p2, v2 = ho.accel_limited_step(p, v, goal, acc, ho.V_LIM, ho.Q_LO, ho.Q_HI, dt)
        assert np.all(np.abs(v2 - v) <= acc * dt + 1e-9) and np.all(np.abs(v2) <= ho.V_LIM + 1e-9)
        assert np.all((goal - p2) * np.sign(goal) >= -1e-12)  # 지나치지 않는다
        p, v = p2, v2
    assert np.allclose(p, goal, atol=1e-12) and np.allclose(v, 0.0, atol=1e-12)
    assert ho.min_jerk(0.0) == 0.0 and ho.min_jerk(1.0) == 1.0 and abs(ho.min_jerk(0.5) - 0.5) < 1e-15


def test_cfg_heights():
    c = ho.HandoffCfg()
    assert abs(c.z_rest - 0.464) < 1e-12 and abs(c.z_grasp - 0.459) < 1e-12 and abs(c.z_pre - 0.579) < 1e-12  # h_pre 0.12 (S0)
    assert (c.h_pre, c.corr_max, c.block_dz) == (0.12, 0.05, 0.018)  # S0 실측으로 고친 셋 (context-notes 12-09)
    assert (c.block_h, c.corr_err) == (0.06, 0.04)  # v8.1 거짓 경보 고침 (context-notes 12-09 v8.1)
    assert c.z_grasp + c.block_h > 0.4969 + 0.02  # 얹힌 손끝 높이 (P1 GT 0.4961–0.4969 m) 위로 20 mm 넘는 여유


def test_nominal_va_both_rates():
    t_hold = {}
    for dt in (0.02, 1.0 / 60.0):
        core, plant, log = run(dt=dt)
        ph, g = log["phase"], log["act"][:, 7]
        assert order(ph) == [A, PRE, DES, CLO, LIF, CAR, HOL], order(ph)
        assert core.attempts[0] == 1 and core.blocked_n[0] == 0 and not core.ik_fail[0] and not core.failed[0]
        assert 0.0 < core.handoff_t[0] < 0.5 and core.handoff_d[0] <= 0.16 and core.handoff_v[0] > 0.0
        assert plant.held and np.linalg.norm(plant.cube[0] - plant.goal[0]) < 0.006, plant.cube[0] - plant.goal[0]
        assert np.all(g[np.isin(ph, (A, PRE, DES))] == 2.0) and np.all(g[np.isin(ph, (CLO, LIF, CAR, HOL))] == -2.0)
        assert abs(core.close_t[0] - first_t(ph, CLO, dt)) < 1e-9
        assert np.linalg.norm(log["tcp"][-1] - core.P1[0]) < 0.002  # 보정이 처짐을 지웠다
        assert np.abs(core.corr[0]).max() > 0.005  # 처짐이 있어 보정이 실제로 일했다
        assert log["tcp"][:, 2].min() > ho.Z_REST - 0.005 - 0.003  # 쥐기 높이 아래로 3 mm 넘게 가지 않는다
        t_hold[dt] = first_t(ph, HOL, dt)
        assert t_hold[dt] <= 3.5, t_hold[dt]
        arm = ho.DEFAULT_ARM + ho.ACTION_SCALE * log["act"][:, :7]  # APPROACH 는 가속 한계
        vel = np.diff(arm[ph == A], axis=0) / dt
        assert np.all(np.abs(np.diff(vel, axis=0)) <= 100.0 * dt + 1e-6)
    assert abs(t_hold[0.02] - t_hold[1.0 / 60.0]) < 0.15, t_hold


def test_deterministic_and_no_random():
    _, _, a = run()
    _, _, b = run()
    assert np.array_equal(a["act"], b["act"]) and np.array_equal(a["phase"], b["phase"])
    with open(ho.__file__, encoding="utf-8") as f:
        assert "random" not in f.read()


def test_block_retry_shifts_along_closing_axis():
    def hook(core, plant):  # 닫힘 축으로 25 mm 치우친 관측 (여유 16 mm 넘음 → 손가락이 윗면에 얹힌다)
        if core.phase[0] != A:
            plant.bias = axis_bias(core, 0.025)

    core, plant, log = run(seconds=9.0, hook=hook)
    assert order(log["phase"]) == [A, PRE, DES, RET, PRE, DES, RET, PRE, DES, CLO, LIF, CAR, HOL], order(log["phase"])
    assert core.blocked_n[0] == 2 and core.attempts[0] == 3 and not core.failed[0]
    assert abs(core.off[0] + 0.020) < 1e-12  # 세 번째 시도는 −20 mm (두 번째 +20 mm 는 45 mm 라 다시 막힘)
    assert plant.held and np.linalg.norm(plant.cube[0] - plant.goal[0]) < 0.006


def test_far_above_lag_is_not_block():
    """쌓인 보정에 손끝이 경로 위로 넘친 것 (큐브 위 높은 곳) 은 막힘이 아니다 (v8.1). 옛 규칙 (높이 조건 없음) 은 같은 장면에서 막힌다."""
    def run_wound(block_h):
        state = {"done": False, "above": []}

        def hook(core, plant):  # DESCEND 첫 step 에 PRE 와인드업 흉내 (보정 z +45 mm, P1 GT 거짓 경보 env 중앙값 46 mm)
            if core.phase[0] == DES:
                if not state["done"]:
                    core.corr[0, 2] += 0.045
                    state["done"] = True
                tz = ho.tcp(plant.q)[0, 2, 3]
                state["above"].append((tz - core.ref[0, 2], tz))
        core, plant, log = run(hook=hook, cfg_kw={"block_h": block_h})
        return core, plant, log, np.array(state["above"])

    core, plant, log, above = run_wound(1.0)  # 옛 규칙과 같다 (어느 높이든 막힘을 센다)
    assert core.blocked_n[0] >= 1 and RET in order(log["phase"]), order(log["phase"])
    core, plant, log, above = run_wound(ho.HandoffCfg().block_h)
    assert order(log["phase"]) == [A, PRE, DES, CLO, LIF, CAR, HOL], order(log["phase"])
    assert core.blocked_n[0] == 0 and core.attempts[0] == 1
    hi = above[:, 0] > ho.HandoffCfg().block_dz  # 손끝이 기준보다 문턱 넘게 위였던 step 은 모두 큐브에서 먼 높이였다
    assert hi.sum() >= 3 and np.all(above[hi, 1] > ho.HandoffCfg().z_grasp + ho.HandoffCfg().block_h)
    assert plant.held and np.linalg.norm(plant.cube[0] - plant.goal[0]) < 0.006


def test_pre_correction_does_not_wind_up():
    """PRE 에서 큰 오차 (손끝이 아직 따라오는 중) 는 쌓지 않고, 문턱 안은 그대로 쌓고, 쌓인 보정을 푸는 쪽은 오차가 커도 허용한다 (v8.1)."""
    dt = 0.02
    plant = Plant(dt, CUBE_XYZ, 0.3, (CUBE_XYZ[0] + 0.03, CUBE_XYZ[1] - 0.02, ho.Z_REST + 0.08))
    core = ho.Handoff(1, ho.HandoffCfg(dt=dt))
    raw = approach_raw(CUBE_XYZ)
    for _ in range(200):
        if core.phase[0] == PRE and core.arrived[0]:
            break
        plant.step(core(plant.obs(), raw))
    assert core.phase[0] == PRE and core.arrived[0]
    p = ho.tcp(plant.q)[0, :3, 3]
    k = dt / core.cfg.tau_corr

    def d_corr(ez, corr_z):  # 관측은 그대로 두고 직전 기준·보정만 바꿔 한 번 부른 뒤 보정 z 변화
        core.ref[0], core.corr[0], core.wait[0] = p + (0.0, 0.0, ez), (0.0, 0.0, corr_z), 0.0
        core(plant.obs(), raw)
        assert core.phase[0] == PRE
        return core.corr[0, 2] - corr_z

    assert d_corr(0.06, 0.0) == 0.0  # 손끝이 60 mm 아래 → 쌓지 않는다
    assert d_corr(-0.06, -0.01) == 0.0  # 위로 60 mm 넘침인데 보정도 음 (같은 부호 → 쌓는 쪽) → 쌓지 않는다
    assert abs(d_corr(0.03, 0.0) - k * 0.03) < 1e-12  # 문턱 안은 그대로 쌓는다
    assert abs(d_corr(-0.06, 0.045) - k * -0.06) < 1e-12  # 쌓인 +45 mm 를 푸는 쪽은 60 mm 오차도 허용한다
    assert abs(d_corr(0.06, -0.03) - k * 0.06) < 1e-12  # 음의 보정을 푸는 쪽도 같다


def test_miss_retry_with_new_observation():
    def hook(core, plant):  # 첫 시도만 손가락 폭 방향 40 mm 오차 → 손가락이 큐브 옆을 지나 빈손으로 닫힌다
        plant.bias = axis_bias(core, 0.04, across=True) if core.phase[0] != A and core.attempts[0] == 1 else np.zeros(3)

    core, plant, log = run(seconds=8.0, hook=hook)
    assert order(log["phase"]) == [A, PRE, DES, CLO, RET, PRE, DES, CLO, LIF, CAR, HOL], order(log["phase"])
    assert core.attempts[0] == 2 and core.blocked_n[0] == 0 and core.reason[0] == ho.MISS and core.off[0] == 0.0
    assert plant.held and np.linalg.norm(plant.cube[0] - plant.goal[0]) < 0.006


def test_drop_retry():
    state = {"done": False}

    def hook(core, plant):  # 손끝이 7 cm 쯤 오른 뒤 (8 cm 들기 0.53 s 중 0.4 s) 놓친다. 더 낮으면 모형이 탁자 위 큐브를 다시 쥔다
        if not state["done"] and core.phase[0] == LIF and core.k[0] * core.cfg.dt >= 0.4:
            plant.drop()
            state["done"] = True

    core, plant, log = run(seconds=8.0, hook=hook)
    assert state["done"]
    assert order(log["phase"]) == [A, PRE, DES, CLO, LIF, RET, PRE, DES, CLO, LIF, CAR, HOL], order(log["phase"])
    assert core.attempts[0] == 2 and core.reason[0] == ho.DROP
    assert plant.held and np.linalg.norm(plant.cube[0] - plant.goal[0]) < 0.006


def test_attempts_exhausted_hold_open():
    def hook(core, plant):
        if core.phase[0] != A:
            plant.bias = axis_bias(core, 0.04, across=True)

    core, plant, log = run(seconds=9.0, hook=hook)
    assert order(log["phase"]) == [A] + [PRE, DES, CLO, RET] * 2 + [PRE, DES, CLO, HOL], order(log["phase"])
    assert core.failed[0] and core.attempts[0] == 3 and core.phase[0] == HOL
    assert log["act"][-1, 7] == 2.0 and not plant.held


def test_vb_returns_to_policy_with_closed_gripper():
    for raw7, sent in ((-3.0, -3.0), (2.0, 0.99)):
        core, plant, log = run(variant="b", raw=approach_raw(CUBE_XYZ, raw7=raw7))
        ph, g = log["phase"], log["act"][:, 7]
        assert order(ph) == [A, PRE, DES, CLO, LIF, PC], order(ph)
        assert np.all(g[ph == A] == 2.0) and np.all(g[ph == PC] == sent)  # 접근 중엔 정책이 닫으려 해도 연다
        assert plant.held  # 히스테리시스 (> +1 이어야 열림) 라 끝까지 쥔다
        arm = ho.DEFAULT_ARM + ho.ACTION_SCALE * log["act"][:, :7]
        k = np.flatnonzero(ph == PC)
        vel = np.diff(arm[k[0] - 1:], axis=0) / core.cfg.dt  # 넘겨줄 때도 가속 한계 (LIFT 마지막 속도에서 이어감)
        assert np.all(np.abs(np.diff(vel, axis=0)) <= 100.0 * core.cfg.dt + 1e-6)


def test_unreachable_falls_back_to_policy():
    raw = np.zeros((1, 8))
    raw[0, 7] = -1.5
    core, plant, log = run(cube=(1.6, 0.0, ho.Z_REST), raw=raw, seconds=1.6)
    ph, g = log["phase"], log["act"][:, 7]
    assert order(ph) == [A, FB] and core.ik_fail[0] and abs(core.handoff_t[0] - 1.0) < 1e-9
    assert np.all(g[ph == A] == 2.0) and np.all(g[ph == FB] == -1.5)
    assert np.allclose(log["act"][ph == FB, :7], 0.0, atol=1e-12)  # 정책 목표 (준비 자세) 그대로


def test_reset_only_masked_env():
    plant = Plant(0.02, CUBE_XYZ, 0.3, (0.58, 0.10, ho.Z_REST + 0.08))
    core = ho.Handoff(2, ho.HandoffCfg(dt=0.02))
    raw = np.repeat(approach_raw(CUBE_XYZ), 2, 0)
    for _ in range(60):
        a = core(np.repeat(plant.obs(), 2, 0), raw)
        plant.step(a[:1])
    assert np.all(core.phase != A) and np.all(core.attempts == 1)
    core.reset(np.array([True, False]))
    ph1 = int(core.phase[1])
    o = np.repeat(plant.obs(), 2, 0)
    o[0, 18:21] = (1.6, 0.0, ho.Z_REST)  # 새 에피소드 env 0 은 먼 큐브 (가까우면 첫 호출에 바로 넘겨받는다)
    a = core(o, raw)
    assert core.phase[0] == A and core.attempts[0] == 0 and core.handoff_t[0] == -1.0 and abs(core.t[0] - 0.02) < 1e-12
    assert core.attempts[1] == 1 and core.handoff_t[1] > 0.0 and core.phase[1] in (ph1, ph1 + 1)
    assert a[0, 7] == 2.0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
