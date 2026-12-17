# Nav2 제어기 명령을 Autoware 안전 상태로 허가·제한하고, 불허면 곡률을 지키며 감속 정지하는 중재 계산 (ROS 없음)
"""isaac_interface command_mode nav2 가 sim 30 Hz 마다 부른다 (계획 2026-10-23 잠근 결정 9).

허가 (모두 참이면 출처 nav2).
    차량 제어 모드 AUTONOMOUS, gate emergency 아님, MRM NORMAL, 운행 모드 AUTONOMOUS·Autoware 제어 켬, pause 아님,
    gate control_cmd 나이 ≤ 0.2 s (Autoware 생존 신호), Nav2 명령 나이 ≤ 0.2 s (모두 sim 시각, 앞섬 0.05 s 까지 허용).
    기어는 보지 않는다. 아직 받지 못한 상태 (None) 는 모두 불허로 본다.
허가일 때.
    vx ∈ [0, min(0.85, v_cap)], vy 0. v_cap 이 vx 를 깎으면 ωz 도 같은 비율로 깎아 경로 곡률을 지킨다.
    |vx| < 0.03 (제자리) 이면 |ωz| ≤ 0.5, 주행 중 |ωz| > 0.7 이면 v 와 ωz 를 같은 비율로 줄인다.
    선가속 1.0 m/s², 각가속 제자리 1.0·주행 2.0 rad/s². 주행 중 ωz 는 제한한 v 에 목표 곡률을 곱한 값을 따르고 ±0.7 에서 자른다.
불허일 때. 곡률을 지키며 감속 정지한다 (gate emergency·MRM 비상정지 2.5, MRM 편안한 정지 1.0, 그 밖 1.5 m/s²,
    v ≤ 0.05 m/s 부터는 ωz 만 2.0 rad/s² 로 줄인다). 그림자 MPC 명령으로 대신 몰지 않는다.
    출처 이름. manual (보내지 않음), emergency, mrm, stop_mode, pause, aw_dead (gate 명령 끊김), fault (경로를 따르는 중
    Nav2 명령 끊김, 목표를 보낸 뒤 0.3 s 는 첫 명령을 기다리는 hold), hold (Nav2 쉼).
틱 간격. 처음·sim 시간 되감김이면 실제 속도에서 dt 0 으로 다시 시작하고, 0.2 s 넘게 끊기면 실제 속도에서 dt 0.2 s 로 이어 간다
    (끊김이 되풀이돼도 불허 감속이 멈추지 않게).
상한 (12-09 실험 인자). Arbiter(v_max, wz_inplace_max, wz_drive_max) 로 직진·제자리·주행 ωz 상한을 바꿀 수 있다.
    기본은 V_MAX·WZ_INPLACE_MAX·WZ_DRIVE_MAX (위 0.85·0.5·0.7) 이고 가감속·불허 감속은 바꾸지 않는다.
v_cap (/planning/trajectory). 로봇 투영점 0.5 m 앞 속도 (끝 1 m 안에서는 남은 거리의 절반 앞). 투영은 최근접 거리 + 0.5 m
    안에서 방향이 로봇 헤딩과 45° 안인 선분을 먼저 본다 (제자리 회전 출발 경로의 먼 같은 헤딩 구간에 투영하지 않게). 움직이는 궤적이면 하한 0.06 m/s 를 둔다. 끝에 붙은 정지 구간 (그 뒤가 모두 0) 이 끝에서 0.5 m
    넘게 앞에서 시작하면 중간 정지점이라 그 0.15 m 앞까지만 두고 지난 뒤에는 두지 않는다. 0.5 m 안에서 시작하면 goal 정지라
    (velocity_smoother 가 정지점 0.5 m 안에서 느리면 로봇 자리부터 0 을 낸다) 끝을 지날 때까지 (끝 점에서 0.05 m 넘게 떨어져
    있고 끝 앞이면 투영이 끝에 닿아도) 둬서 Nav2 goal checker (xy 0.05 m) 가 닿게 한다. 정지 궤적 (모두 0) 이면 0 이다.
"""
import math

V_MAX = 0.85
INPLACE_V = 0.03
WZ_INPLACE_MAX = 0.5
WZ_DRIVE_MAX = 0.7
ACC_LIN = 1.0
ACC_ANG_INPLACE = 1.0
ACC_ANG_DRIVE = 2.0
DEC_EMERGENCY = 2.5
DEC_COMFORT = 1.0
DEC_DEFAULT = 1.5
DEC_ANG = 2.0
CURV_KEEP_V = 0.05
AGE_MAX = 0.2
AGE_SKEW = 0.05  # 두 노드가 /clock 을 받는 때가 달라 stamp 가 지금보다 조금 앞설 수 있다
GAP_S = 0.2  # 틱 간격이 이보다 길면 실제 속도에서 다시 잇는다
FOLLOW_GRACE_S = 0.3  # 다리가 목표를 보낸 뒤 첫 Nav2 명령까지 fault 대신 hold 로 본다
CAP_AHEAD_M = 0.5
CAP_FLOOR = 0.06
CAP_FLOOR_STOP_M = 0.15
CAP_END_TOL_M = 0.05  # goal checker xy
END_STOP_ZONE_M = 0.5  # 끝에 붙은 정지 구간이 끝에서 이 안에서 시작하면 goal 정지로 본다 (velocity_smoother stop_dist_to_prohibit_engage)
YAW_GATE = math.radians(45.0)
YAW_SLACK_M = 0.5  # 헤딩 우선 투영은 최근접 거리 + 이 안의 선분에서만 (nav2_path.HEADING_SLACK_M 과 같은 한계)
STOP_V = 0.01
V_MARGIN = 0.02  # 실험 직진 상한 = 계획·추종기 속도 + 이 여유 (지금 0.83 + 0.02 = V_MAX)

# autoware_adapi_v1_msgs 상수 (메시지를 가져오지 않고 시험할 수 있게 값만 둔다)
OP_AUTONOMOUS = 2
MRM_NORMAL = 1
MRM_EMERGENCY_STOP = 2
MRM_COMFORTABLE_STOP = 3


def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def fresh(now, t):
    return t is not None and -AGE_SKEW <= now - t <= AGE_MAX + 1e-9


def decide(s):
    """s: dict(vehicle_auto, emergency, mrm_state, mrm_behavior, op_mode, aw_control, paused, now, t_gate, t_nav2, follow_active,
    t_follow). 시각은 sim 초 (t_follow 는 follow_active 가 참이 된 때), 아직 받지 못한 값은 None (불허). 반환 (출처, 감속 m/s²).
    출처 nav2 이면 허가다 (감속 None)."""
    if not s["vehicle_auto"]:
        return "manual", DEC_DEFAULT
    if s["emergency"] is None or s["emergency"]:
        return "emergency", DEC_EMERGENCY
    if s["mrm_state"] != MRM_NORMAL:
        dec = {MRM_EMERGENCY_STOP: DEC_EMERGENCY, MRM_COMFORTABLE_STOP: DEC_COMFORT}.get(s["mrm_behavior"], DEC_DEFAULT)
        return "mrm", dec
    if s["op_mode"] != OP_AUTONOMOUS or not s["aw_control"]:
        return "stop_mode", DEC_DEFAULT
    if s["paused"] is None or s["paused"]:
        return "pause", DEC_DEFAULT
    if not fresh(s["now"], s["t_gate"]):
        return "aw_dead", DEC_DEFAULT
    if not fresh(s["now"], s["t_nav2"]):
        tf = s.get("t_follow")
        started = tf is None or s["now"] - tf > FOLLOW_GRACE_S
        return ("fault" if s["follow_active"] and started else "hold"), DEC_DEFAULT
    return "nav2", None


def v_cap_of(points, x, y, yaw=None):
    """points: [(x, y, v)] (/planning/trajectory). 로봇 (x, y, yaw) 기준 v_cap [m/s] (모듈 설명 참고). 궤적이 없으면 0."""
    if len(points) < 2 or not all(math.isfinite(c) for p in points for c in p) or not (math.isfinite(x) and math.isfinite(y)):
        return 0.0
    if not any(p[2] > STOP_V for p in points):
        return 0.0
    s = [0.0]
    for a, b in zip(points[:-1], points[1:]):
        s.append(s[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
    segs = []  # (거리², 선분, t, 방향 어긋남)
    for i, (a, b) in enumerate(zip(points[:-1], points[1:])):
        dx, dy = b[0] - a[0], b[1] - a[1]
        seg = dx * dx + dy * dy
        t = 0.0 if seg < 1e-12 else min(max(((x - a[0]) * dx + (y - a[1]) * dy) / seg, 0.0), 1.0)
        off = yaw is not None and math.isfinite(yaw) and seg >= 1e-12 and abs(wrap(math.atan2(dy, dx) - yaw)) > YAW_GATE
        segs.append(((x - a[0] - t * dx) ** 2 + (y - a[1] - t * dy) ** 2, i, t, off))
    best = min(segs)
    lim = (math.sqrt(best[0]) + YAW_SLACK_M) ** 2
    best = min((g for g in segs if g[0] <= lim and not g[3]), default=best)
    _, i, t, _ = best
    sp, send = s[i] + t * (s[i + 1] - s[i]), s[-1]

    def v_at(q):
        q = min(max(q, 0.0), send)
        for k in range(len(points) - 1):
            if s[k + 1] >= q:
                L = s[k + 1] - s[k]
                u = 0.0 if L < 1e-12 else (q - s[k]) / L
                return max(points[k][2] + u * (points[k + 1][2] - points[k][2]), 0.0)
        return max(points[-1][2], 0.0)

    # 끝 1 m 안에서는 남은 거리의 절반만 앞을 본다 (0.5 m 앞이 늘 끝 속도 0 이면 마지막 0.5 m 를 하한으로 기어간다)
    v = v_at(sp + min(CAP_AHEAD_M, 0.5 * (send - sp)))
    z0 = send  # 끝에 붙은 정지 구간 (뒤가 모두 0) 의 시작
    for k in range(len(points) - 1, -1, -1):
        if points[k][2] > STOP_V:
            break
        z0 = s[k]
    if send - z0 > END_STOP_ZONE_M:  # 중간 정지점 (그 뒤가 모두 0)
        if sp >= z0 - 1e-9 or points[i][2] <= STOP_V:  # 이미 지났다
            return v
        return max(v, CAP_FLOOR) if z0 - sp > CAP_FLOOR_STOP_M else v
    # goal 정지. velocity_smoother 는 정지점 0.5 m 안에서 느리면 출발을 막으려 로봇 자리부터 0 을 낸다 (그래도 goal 정지다)
    ex, ey = points[-1][0], points[-1][1]
    ux, uy = ex - points[-2][0], ey - points[-2][1]
    n = math.hypot(ux, uy)
    behind = n < 1e-12 or ((x - ex) * ux + (y - ey) * uy) / n <= 0.0
    floor_on = sp < send - 1e-6 or (behind and math.hypot(x - ex, y - ey) > CAP_END_TOL_M)
    return max(v, CAP_FLOOR) if floor_on else v


def caps_from(drive_speed=-1.0, wz_inplace=-1.0, wz_drive=-1.0):
    """런치 실험 인자 (0 이하면 지금 값) → Arbiter 상한 (v_max, wz_inplace_max, wz_drive_max)."""
    return (drive_speed + V_MARGIN if drive_speed > 0 else V_MAX,
            wz_inplace if wz_inplace > 0 else WZ_INPLACE_MAX,
            wz_drive if wz_drive > 0 else WZ_DRIVE_MAX)


class Arbiter:
    """마지막으로 낸 (vx, ωz) 와 틱 시각을 들고 다음 명령을 만든다. 상한은 생성할 때 정한다 (기본 = 모듈 상수)."""

    def __init__(self, v_max=V_MAX, wz_inplace_max=WZ_INPLACE_MAX, wz_drive_max=WZ_DRIVE_MAX):
        self.v_max, self.wz_inplace_max, self.wz_drive_max = v_max, wz_inplace_max, wz_drive_max
        self.vx = self.wz = 0.0
        self.t = None

    def reset(self, vx, wz):
        """실제 속도에서 다시 시작한다 (vx 는 0 아래로 두지 않고, 값이 없으면 0)."""
        self.vx = max(vx, 0.0) if math.isfinite(vx) else 0.0
        self.wz = wz if math.isfinite(wz) else 0.0

    def update(self, now, source, dec, nav2_cmd, v_cap, actual):
        """한 틱. now sim 초, decide 의 (출처, 감속), nav2_cmd (vx, ωz) 또는 None, v_cap, actual 실제 (vx, ωz).
        반환 (vx, ωz), 수동이면 None (보내지 않는다)."""
        dt = None if self.t is None else now - self.t
        self.t = now
        if source == "manual":
            self.reset(*actual)
            return None
        if dt is None or dt < 0.0:
            self.reset(*actual)
            dt = 0.0
        elif dt > GAP_S:
            self.reset(*actual)
            dt = GAP_S
        return self.step(dt, source, dec, nav2_cmd, v_cap)

    def step(self, dt, source, dec, nav2_cmd, v_cap):
        """dt [s], decide 의 (출처, 감속), nav2_cmd (vx, ωz) 또는 None, v_cap. 반환 (vx, ωz)."""
        dt = max(dt, 0.0)
        if source == "nav2" and (nav2_cmd is None or not all(math.isfinite(c) for c in nav2_cmd)):
            source, dec = "fault", DEC_DEFAULT  # 값이 없는 명령은 끊김으로 본다
        if source == "nav2":
            tvx, twz = nav2_cmd
            tvx = max(tvx, 0.0)
            cap = min(self.v_max, max(v_cap, 0.0)) if math.isfinite(v_cap) else 0.0
            if tvx > cap:
                if tvx >= INPLACE_V:
                    twz *= cap / tvx
                tvx = cap
            if tvx < INPLACE_V:
                twz = min(max(twz, -self.wz_inplace_max), self.wz_inplace_max)
                vx = self.vx + min(max(tvx - self.vx, -ACC_LIN * dt), ACC_LIN * dt)
                wz = self.wz + min(max(twz - self.wz, -ACC_ANG_INPLACE * dt), ACC_ANG_INPLACE * dt)
            else:
                if abs(twz) > self.wz_drive_max:
                    k = self.wz_drive_max / abs(twz)
                    tvx, twz = tvx * k, twz * k
                kappa = twz / tvx
                vx = self.vx + min(max(tvx - self.vx, -ACC_LIN * dt), ACC_LIN * dt)
                wz = self.wz + min(max(kappa * vx - self.wz, -ACC_ANG_DRIVE * dt), ACC_ANG_DRIVE * dt)
                wz = min(max(wz, -self.wz_drive_max), self.wz_drive_max)
        else:
            vx = max(self.vx - dec * dt, 0.0)
            if self.vx > CURV_KEEP_V:
                wz = self.wz * vx / self.vx
            else:
                wz = self.wz - min(max(self.wz, -DEC_ANG * dt), DEC_ANG * dt)
        self.vx, self.wz = vx, wz
        return vx, wz
