# Ridgeback+Franka 들기 정책을 Isaac Lab 밖 (Isaac 장면 앱) 에서 돌리는 관측·행동 규칙과 numpy MLP. franka_mm_lab lift_ridgeback v0 정의를 그대로 옮긴다 (numpy 만 씀)
import json
import math

import numpy as np

import handoff as ho  # v8 넘겨받기 core (franka_mm_lab lift_ridgeback/handoff.py 와 같은 파일)

ARM_JOINTS = tuple(f"panda_joint{i}" for i in range(1, 8))
FINGER_JOINTS = ("panda_finger_joint1", "panda_finger_joint2")
READY_ARM = (0.0, -0.658, 0.0, -1.915, 0.0, 1.257, 0.741)
"""학습 준비 자세 = default_joint_pos [rad] (franka_mm_lab env_cfg READY_STATE)."""
FINGER_OPEN, FINGER_CLOSED = 0.04, 0.0  # [m] BinaryJointPositionAction 열림·닫힘
LEGACY_FINGER_GAINS = (1.0e5, 1.0e3, 200.0)  # [N/m, N·s/m, N] v4d 까지 학습 손가락 (Isaac Lab ridgeback_franka.py). finger_gains 가 없는 옛 npz
DEFAULT_POS = np.array(READY_ARM + (FINGER_OPEN, FINGER_OPEN))
ACTION_SCALE = 0.5  # 팔 목표 = 기본 자세 + 0.5·행동
CLIP_ACTIONS = 10.0  # RslRlVecEnvWrapper 가 env.step 전에 자른다
OBS_DIM, ACT_DIM = 34, 8
LINK0_OFFSET = (0.30, 0.0, 0.28)  # base_link → panda_link0 [m]
TABLE_TOP, CUBE_HALF = 0.72, 0.024  # [m]
TCP_OFFSET = 0.1034  # [m] panda_hand → 손끝 (franka_mm_lab ee_frame, 깊이 조건 잠금의 쥐기 깊이 기준)
GOAL_XY, GOAL_DZ = 0.04, (0.05, 0.12)  # 목표 = 큐브 xy + U(±0.04), z = 탁자 + 반변 + U(0.05, 0.12)


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """쿼터니언 곱 a⊗b (xyzw)."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz])


def quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([-q[0], -q[1], -q[2], q[3]])


def rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """벡터 v 를 쿼터니언 q (xyzw, 단위) 로 돌린다."""
    u, w = np.asarray(q[:3], dtype=float), float(q[3])
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def quat_matrix(q: np.ndarray) -> np.ndarray:
    """xyzw 쿼터니언 → 회전 행렬 (열 = 돌린 기저)."""
    return np.stack([rotate(q, e) for e in np.eye(3)], axis=1)


def to_frame(f_pos: np.ndarray, f_quat: np.ndarray, p: np.ndarray) -> np.ndarray:
    """월드 점 p 를 프레임 (위치, xyzw) 기준으로 (Isaac Lab subtract_frame_transforms 와 같음)."""
    return rotate(quat_conj(f_quat), np.asarray(p, dtype=float) - np.asarray(f_pos, dtype=float))


def yaw(q: np.ndarray) -> float:
    """xyzw 쿼터니언의 yaw (Isaac Lab euler_xyz_from_quat 의 z, 외재 XYZ)."""
    x, y, z, w = q
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def object_obs(link0_pos, link0_quat, obj_pos, obj_quat) -> np.ndarray:
    """물체 관측 [x, y, z (panda_link0 기준), sin 4ψ, cos 4ψ]. ψ 는 link0 기준 상대 yaw (큐브 90° 대칭)."""
    p = to_frame(link0_pos, link0_quat, obj_pos)
    psi = yaw(quat_mul(quat_conj(np.asarray(link0_quat, dtype=float)), np.asarray(obj_quat, dtype=float)))
    return np.concatenate([p, [np.sin(4 * psi), np.cos(4 * psi)]])


def object_obs_from_yaw(link0_pos, link0_quat, obj_pos, obj_yaw_w: float) -> np.ndarray:
    """검출처럼 물체 위치와 월드 yaw 만 알 때의 물체 관측 (link0 기준 yaw = 월드 yaw − link0 yaw)."""
    p = to_frame(link0_pos, link0_quat, obj_pos)
    psi = obj_yaw_w - yaw(np.asarray(link0_quat, dtype=float))
    return np.concatenate([p, [np.sin(4 * psi), np.cos(4 * psi)]])


def build_obs(q9: np.ndarray, qd9: np.ndarray, obj5: np.ndarray, goal_link0: np.ndarray, last_action: np.ndarray) -> np.ndarray:
    """정책 관측 34 = 관절 위치 (기본 자세 대비) 9, 관절 속도 9, 물체 5, 목표 위치 3, 직전 행동 (자른 값) 8."""
    obs = np.concatenate([np.asarray(q9) - DEFAULT_POS, qd9, obj5, goal_link0, last_action]).astype(np.float32)
    assert obs.shape == (OBS_DIM,)
    return obs


def grasp_depth_cos(hand_pos, hand_R, cube_pos, cube_R, tcp_offset: float = TCP_OFFSET) -> tuple[float, float]:
    """쥐기 깊이 [m] 와 손 안 곧음 cos (franka_mm_lab mdp.grasp_depth_cos 와 같은 정의). 깊이 = tcp_offset − 손 좌표 큐브 중심 z
    (큐브 중심이 손끝보다 손 쪽이면 양수), 곧음 cos = 손 z 와 가장 곧은 큐브 축 사이 각의 cos (90° 대칭, 1 이면 곧음). R 은 월드 회전."""
    hand_R = np.asarray(hand_R, dtype=float)
    hp = hand_R.T @ (np.asarray(cube_pos, dtype=float) - np.asarray(hand_pos, dtype=float))
    return float(tcp_offset - hp[2]), float(np.abs((hand_R.T @ np.asarray(cube_R, dtype=float))[2, :]).max())


class Gripper:
    """그리퍼 행동 → 손가락 목표. threshold None 은 부호 규칙 (행동 < 0 이면 닫힘, 상태 없음, v0 정책).

    숫자면 히스테리시스 (franka_mm_lab v4b 이후 HysteresisBinaryJointPositionAction 과 같음). 열린 상태면 행동 < −threshold 일 때만
    닫고, 닫힌 상태면 행동 > +threshold 일 때만 연다. 집기 에피소드를 시작할 때 reset() 으로 연다 (학습 리셋과 같음).
    자른 행동 (±10) 에 써도 문턱이 10 보다 작으면 잘리기 전과 같다.

    lift_lock 이 있으면 들린 뒤 잠금 (v6, 학습 lock_lift_height 와 같은 순서). 행동을 처리하기 전에 직전 명령이 닫힘이고 큐브가
    들렸으면 (lifted, 부르는 쪽이 큐브 중심 z > 탁자 + 반변 + lift_lock 으로 정한다) 잠그고, 잠긴 뒤에는 reset() 까지 닫힘이다.
    lock_depth [m]·lock_tilt [deg] 가 있으면 깊이 조건 잠금 (v7). 그때 쥐기 깊이 ≥ lock_depth 이고 곧음 cos ≥ cos(lock_tilt) 일 때만
    잠근다 (depth·cos 는 부르는 쪽이 grasp_depth_cos 로 잰다, 얕거나 비뚤게 집으면 잠그지 않아 다시 쥘 수 있다).
    """

    def __init__(self, threshold=None, lift_lock=None, lock_depth=None, lock_tilt=None):
        self.threshold = None if threshold is None else float(threshold)
        self.lift_lock = None if lift_lock is None else float(lift_lock)
        self.lock_depth = None if lock_depth is None else float(lock_depth)
        self.lock_cos = None if lock_tilt is None else math.cos(math.radians(float(lock_tilt)))
        self.closed = False
        self.locked = False

    @property
    def needs_grasp(self) -> bool:
        """잠글지 정하려고 쥐기 깊이·곧음 cos 가 필요한지 (깊이 조건 잠금)."""
        return self.lift_lock is not None and (self.lock_depth is not None or self.lock_cos is not None)

    def reset(self):
        self.closed = False
        self.locked = False

    def __call__(self, a7, lifted: bool = False, depth=None, cos=None) -> float:
        a7 = float(a7)
        if self.lift_lock is not None:
            can = self.closed and bool(lifted)
            if self.lock_depth is not None:
                can = can and depth is not None and depth >= self.lock_depth
            if self.lock_cos is not None:
                can = can and cos is not None and cos >= self.lock_cos
            self.locked = self.locked or can
        if self.threshold is None:
            self.closed = a7 < 0
        elif a7 < -self.threshold:
            self.closed = True
        elif a7 > self.threshold:
            self.closed = False
        self.closed = self.closed or self.locked
        return FINGER_CLOSED if self.closed else FINGER_OPEN


def stop_speed(dist, a: float, dt: float):
    """거리 dist [rad] 에 정확히 서는 이번 step 최대 속도 [rad/s] (이산 감속 곡선, franka_mm_lab mdp.stop_speed 와 같은 식)."""
    n = np.floor((np.sqrt(1.0 + 8.0 * dist / (a * dt)) - 1.0) / 2.0)
    return a * n + np.clip((dist - a * dt * n * (n + 1.0) / 2.0) / (dt * (n + 1.0)), 0.0, a)


def accel_limited_step(p, v, q_cmd, acc_limit: float, v_lim, q_lo, q_hi, dt: float):
    """가속 한계 목표 한 step (franka_mm_lab mdp.accel_limited_step 과 같은 식). (새 내부 목표 [rad], 목표 속도 [rad/s])."""
    g = np.minimum(np.maximum(q_cmd, q_lo), q_hi)
    e = g - p
    if math.isinf(acc_limit):
        v = np.minimum(np.maximum(e / dt, -v_lim), v_lim)
        return p + v * dt, v
    a = acc_limit * dt
    v = v + np.clip(np.sign(e) * np.minimum(stop_speed(np.abs(e), a, dt), v_lim) - v, -a, a)
    return p + v * dt, v


class ArmAccelLimiter:
    """팔 관절 목표 가속 한계 (v7, 학습 AccelLimitedJointPositionAction 과 같은 규칙). 정책 목표 (준비 자세 + 0.5·행동) 를 바로 보내지
    않고 속도 변화 ≤ acc_limit·dt, 속도 ≤ v_lim, 관절 한계 안으로 옮긴 내부 목표를 보낸다. dt 는 정책 주기 [s] (장면 앱 1/60).
    reset(q7) 으로 내부 목표 = q7 [rad], 목표 속도 = 0 에서 다시 시작한다 (팔 명령이 정책으로 바뀔 때, 학습 리셋)."""

    def __init__(self, acc_limit: float, v_lim, pos_limits, dt: float):
        self.acc_limit, self.dt = float(acc_limit), float(dt)
        self.v_lim = np.asarray(v_lim, dtype=np.float64)
        lim = np.asarray(pos_limits, dtype=np.float64)
        self.q_lo, self.q_hi = lim[:, 0].copy(), lim[:, 1].copy()
        self.p, self.v = None, np.zeros(7)

    def reset(self, q7):
        self.p, self.v = np.array(q7, dtype=np.float64), np.zeros(7)

    def __call__(self, q_cmd7) -> np.ndarray:
        self.p, self.v = accel_limited_step(self.p, self.v, np.asarray(q_cmd7, dtype=np.float64), self.acc_limit, self.v_lim,
                                            self.q_lo, self.q_hi, self.dt)
        return self.p.copy()


class MLPPolicy:
    """rsl_rl actor 의 평균 출력 (34 → 256 → 128 → 64 → 8, 은닉층 ELU). 가중치는 export_golden.py 의 npz.

    gripper_hysteresis 는 그리퍼 규칙 문턱이다 (시나리오 policy.gripper_hysteresis, 없으면 부호 규칙). npz 에 gripper_hysteresis 가
    적혀 있으면 (v4b 이후 export) 그 값을 쓰고, 설정과 다르면 멈춘다 (가중치와 규칙이 어긋나면 떨거나 안 닫힌다).
    finger_gains 는 이 정책을 학습한 손가락 (강성, 감쇠, effort) 이다 (12-08 이후 export, 없으면 LEGACY_FINGER_GAINS).
    장면 앱은 PickWorld.use_policy 로 이 값을 학습 게인에 넣는다.
    gripper_lift_lock 은 들린 뒤 잠금의 쉬는 큐브 중심 위 여유 [m] 다 (v6 export 0.02, 없으면 잠그지 않음).
    gripper_lock_depth [m]·gripper_lock_tilt [deg] 는 깊이 조건 잠금 문턱이다 (v7 export, 없으면 v6 잠금 그대로).
    arm_acc_limit [rad/s²]·arm_vel_limit [rad/s]·arm_pos_limits [rad] 는 팔 목표 가속 한계다 (v7 export, 없으면 한계 없음).
    시나리오 policy.arm_acc_limit 이 있으면 가중치 값과 같아야 한다 (어긋나면 멈춘다).
    handoff_cfg 는 v8 넘겨받기 core 상수 전체 (JSON, 12-09 이후 export) 다. 있으면 new_handoff 가 같은 상수 (dt 만 장면 주기) 로
    core 를 만들고, 장면 앱은 정책 출력을 core 에 거친 행동을 보낸다 (정책은 접근만, 쥐기·들기는 정해진 동작). 없으면 지금과 같다.
    """

    def __init__(self, path: str, gripper_hysteresis=None, arm_acc_limit=None):
        w = np.load(path)
        self.layers = [(w[f"mlp_{i}_weight"].astype(np.float64), w[f"mlp_{i}_bias"].astype(np.float64)) for i in (0, 2, 4, 6)]
        stored = float(w["gripper_hysteresis"]) if "gripper_hysteresis" in w.files else None
        if gripper_hysteresis is not None and stored is not None and abs(stored - float(gripper_hysteresis)) > 1e-9:
            raise ValueError(f"그리퍼 문턱이 설정 {gripper_hysteresis} 와 가중치 {stored} 에서 다르다: {path}")
        self.gripper_hysteresis = stored if gripper_hysteresis is None else float(gripper_hysteresis)
        self.finger_gains = tuple(float(x) for x in w["finger_gains"]) if "finger_gains" in w.files else LEGACY_FINGER_GAINS
        self.gripper_lift_lock = float(w["gripper_lift_lock"]) if "gripper_lift_lock" in w.files else None
        self.gripper_lock_depth = float(w["gripper_lock_depth"]) if "gripper_lock_depth" in w.files else None
        self.gripper_lock_tilt = float(w["gripper_lock_tilt"]) if "gripper_lock_tilt" in w.files else None
        self.arm_acc_limit = float(w["arm_acc_limit"]) if "arm_acc_limit" in w.files else None
        if arm_acc_limit is not None and (self.arm_acc_limit is None or abs(self.arm_acc_limit - float(arm_acc_limit)) > 1e-9):
            raise ValueError(f"팔 가속 한계가 설정 {arm_acc_limit} 와 가중치 {self.arm_acc_limit} 에서 다르다: {path}")
        self.arm_vel_limit = w["arm_vel_limit"].astype(np.float64) if self.arm_acc_limit is not None else None
        self.arm_pos_limits = w["arm_pos_limits"].astype(np.float64) if self.arm_acc_limit is not None else None
        self.handoff_cfg = json.loads(str(w["handoff_cfg"])) if "handoff_cfg" in w.files else None

    def new_handoff(self, dt: float) -> ho.Handoff | None:
        """정책 주기 dt [s] 의 넘겨받기 core (env 1개, 상수는 npz 그대로이고 dt 만 바꾼다. 시간 상수는 초 단위라 주기와 무관하다).
        넘겨받기가 없는 옛 정책은 None. 상수 이름이 이 core 와 다르면 (다른 판의 export) HandoffCfg 가 멈춘다."""
        if self.handoff_cfg is None:
            return None
        return ho.Handoff(1, ho.HandoffCfg(**{**self.handoff_cfg, "dt": float(dt)}))

    def new_gripper(self) -> Gripper:
        return Gripper(self.gripper_hysteresis, self.gripper_lift_lock, self.gripper_lock_depth, self.gripper_lock_tilt)

    def new_arm_limiter(self, dt: float) -> ArmAccelLimiter | None:
        """정책 주기 dt [s] 의 팔 목표 가속 한계 (가속 한계가 없는 옛 정책은 None)."""
        if self.arm_acc_limit is None:
            return None
        return ArmAccelLimiter(self.arm_acc_limit, self.arm_vel_limit, self.arm_pos_limits, dt)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        h = np.asarray(obs, dtype=np.float64)
        for k, (W, b) in enumerate(self.layers):
            h = W @ h + b
            if k < len(self.layers) - 1:
                h = np.where(h > 0, h, np.expm1(h))  # ELU (alpha 1)
        return h


def process_action(raw: np.ndarray, grip: Gripper | None = None, lifted: bool = False, depth=None,
                   cos=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """정책 출력 → (자른 행동 8, 팔 관절 목표 7 [rad], 손가락 목표 2 [m]). grip 이 없으면 부호 규칙 (행동 0 미만일 때만 닫음).
    lifted·depth·cos 는 잠금 그리퍼에 넘기는 큐브 들림·쥐기 깊이·곧음 cos (Gripper 참고). 팔 목표는 가속 한계 전 값이다 (ArmAccelLimiter)."""
    a = np.clip(np.asarray(raw, dtype=np.float64), -CLIP_ACTIONS, CLIP_ACTIONS)
    arm = np.asarray(READY_ARM) + ACTION_SCALE * a[:7]
    finger = grip(a[7], lifted, depth, cos) if grip is not None else (FINGER_CLOSED if a[7] < 0 else FINGER_OPEN)
    return a, arm, np.array([finger, finger])


def sample_goal(rng: np.random.Generator, cube_pos_w: np.ndarray, table_top: float = TABLE_TOP) -> np.ndarray:
    """들기 목표 (월드). 학습 LiftGoalCommand 와 같은 규칙."""
    return np.array([cube_pos_w[0] + rng.uniform(-GOAL_XY, GOAL_XY), cube_pos_w[1] + rng.uniform(-GOAL_XY, GOAL_XY),
                     table_top + CUBE_HALF + rng.uniform(*GOAL_DZ)])
