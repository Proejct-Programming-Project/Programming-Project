# 데크 바구니 (칸 나눈 통) 의 상자·장애물, 싣기·꺼내기 손끝 목표, 팔 경로 (경유점 + 곧게 내리기) 와 여유 검사, 칸 장부 (numpy 만, Kit 없음)
"""바구니 싣기 (load)·꺼내기 (unload) 를 정해진 동작으로 푼다. 좌표는 모두 base_link 기준이다.

- 통 (tub) 은 x 방향 한 줄 칸이다. 설정 basket.tubs 의 칸 가운데로 바닥판·옆벽·끝벽·칸막이 상자를 만든다 (Layout).
- 꺼내기 목표는 칸 안 큐브의 정답 자세 (xy, 90° 주기 yaw) 다. 손가락 끝을 벽 윗면 + finger_clear 에 두어 큐브 윗부분을 쥔다.
  그래서 큐브가 벽·구석에 붙어 있어도 손가락이 벽과 겹치지 않는다. 닫는 축은 큐브 면 법선 중 base y 에 가까운 것이다.
- 싣기 목표는 칸 가운데다. 손 안 큐브 (손끝 기준 off·R_off, 정답) 의 면을 칸 벽과 나란히 하고 (q7 만 돌림), 손가락 끝은
  벽 윗면 + finger_clear 위, 큐브 밑면은 바닥 + drop_min 위에서 놓는다.
- 경로. 시작 자세 (접은·운반) → 칸별 경유점 (설정) → 칸 위 (목표 + up) 는 관절 보간, 칸 위 ↔ 목표는 곧게 (IK 경유점).
- 여유 검사 (Planner.margins). 링크 캡슐·손 캡슐 (franka_kin.capsule_points), 손·손가락 상자, 쥔 큐브 상자를
  장애물 상자 (바구니, 다른 큐브, 마스트, LiDAR 받침, 팔 받침, 데크) 와 잰다. 갈래마다 문턱이 다르다 (basket.margins).
"""
import math

import numpy as np

import franka_kin as fk

I3 = np.eye(3)
CUBE_HALF = fk.CUBE_HALF
TIP = fk.FINGER_TIP[2][1] - fk.TCP_D  # [m] 손가락 끝이 손끝 (TCP) 아래로 내려간 길이 (0.0088)
W_OPEN = fk.FINGER_MAX  # 검사는 손가락을 늘 가장 벌린 상자로 본다 (soft 쥐기는 한 손가락이 열림 한계에 닿는다)
Q_STEP = 0.02  # [rad] 경로 검사 보간 간격 (관절 최대 변화)
DESCENT_N = 6  # 곧게 내리기 구간 수 (IK 경유점 = 6 + 1)
# 고정 장애물 (base_link, (가운데, 반길이)). 마스트는 실차 L자 설계 (context-notes 10-25 G6, 시뮬레이터에는 몸체 없음)
MAST = [((-0.20, s * 0.30, 0.775), (0.02, 0.02, 0.495)) for s in (1, -1)]  # 기둥 지름 4 cm, 윗판 0.28 → 1.27
MAST += [((0.0, s * 0.30, 1.27), (0.22, 0.02, 0.02)) for s in (1, -1)]  # 가로대 x −0.20 → 0.20
MAST += [((0.20, s * 0.30, 1.25), (0.07, 0.07, 0.07)) for s in (1, -1)]  # 카메라 몸체 (구 반지름 0.07 을 감싼 상자)
LIDAR = [((0.42, 0.0, 0.36), (0.045, 0.045, 0.08))]  # 받침 원기둥 (반지름 0.045, z 0.28–0.44) 을 감싼 상자
ARM_BASE = [((0.259, 0.0, 0.35), (0.113, 0.095, 0.07))]  # panda_link0 충돌 메시 (USD, x 0.146–0.372, |y| ≤ 0.095, z 0.28–0.42)
LINK1 = ((-0.055, 0.0552), (-0.1294, 0.0552), (-0.192, 0.055))  # panda_link1 충돌 메시 범위 (link1 프레임 = j1 프레임, USD 영 자세에서 잼)
DECK = [((0.0, 0.0, 0.14), (0.48, 0.3965, 0.14))]  # 차체 (윗판 z 0.28)


def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def wrap_q(a):
    """90° 주기로 [−45°, 45°) 에 접는다."""
    return (a + math.pi / 4) % (math.pi / 2) - math.pi / 4


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def tcp_R(psi):
    """손이 아래를 보고 닫는 축 (손 y) 의 수평 방향이 psi 인 손끝 회전 (열 = 손 x·y·z)."""
    c, s = math.cos(psi), math.sin(psi)
    return np.array([[-s, c, 0.0], [c, s, 0.0], [0.0, 0.0, -1.0]])


def cube_tilt_yaw(R):
    """큐브 회전 → (기울기 [rad] = 가장 곧은 축과 z 사이, yaw [rad, 90° 주기 −45°..45°] = 다른 축 하나의 수평 방향)."""
    R = np.asarray(R, float)
    i = int(np.argmax(np.abs(R[2, :])))
    v = R[:, (i + 1) % 3]
    return math.acos(min(1.0, abs(R[2, i]))), wrap_q(math.atan2(v[1], v[0]))


def cube_box(p, R):
    return np.asarray(p, float), np.asarray(R, float), np.full(3, CUBE_HALF)


def _box(c, h):
    return np.asarray(c, float), I3, np.asarray(h, float)


class Layout:
    """설정 basket 으로 칸·상자를 만든다. slots[이름] = {name, tub, xy}, boxes = [{name, box, owners}] (owners = 이 상자가 두르는 칸)."""

    def __init__(self, b):
        self.floor_z, self.floor_t = float(b["floor"][0]), float(b["floor"][1])
        self.floor_top = self.floor_z + self.floor_t
        self.wall_h, self.wall_t = float(b["wall"]["height"]), float(b["wall"]["thick"])
        self.wall_top = self.floor_top + self.wall_h
        self.inner = float(b["inner"])
        self.cube_z = self.floor_top + CUBE_HALF  # 칸 바닥에 놓인 큐브 가운데 높이
        self.slots, self.boxes = {}, []
        hi, t = self.inner / 2, self.wall_t
        for tub, tb in b["tubs"].items():
            y, xs, names = float(tb["y"]), [float(x) for x in tb["x"]], list(tb["slots"])
            if len(xs) != len(names):
                raise ValueError(f"통 {tub}: 칸 가운데 {len(xs)}개와 이름 {len(names)}개가 다르다")
            for a, c in zip(xs, xs[1:]):
                if abs(c - a - (self.inner + t)) > 1e-6:
                    raise ValueError(f"통 {tub}: 이웃 칸 간격 {c - a:.4f} 가 안쪽 + 칸막이 {self.inner + t:.4f} 와 다르다")
            for n, x in zip(names, xs):
                self.slots[n] = {"name": n, "tub": tub, "xy": np.array([x, y])}
            x0, x1, y0, y1 = xs[0] - hi - t, xs[-1] + hi + t, y - hi - t, y + hi + t
            zf, zw = (self.floor_z, self.floor_top), (self.floor_top, self.wall_top)
            self._add(f"{tub}_floor", (x0, x1), (y0, y1), zf, names)
            self._add(f"{tub}_side_lo", (x0, x1), (y0, y0 + t), zw, names)  # y 가 작은 쪽 옆벽
            self._add(f"{tub}_side_hi", (x0, x1), (y1 - t, y1), zw, names)
            self._add(f"{tub}_end_back", (x0, x0 + t), (y0 + t, y1 - t), zw, names[:1])
            self._add(f"{tub}_end_front", (x1 - t, x1), (y0 + t, y1 - t), zw, names[-1:])
            for k, (a, c) in enumerate(zip(xs, xs[1:])):
                m = (a + c) / 2
                self._add(f"{tub}_div{k}", (m - t / 2, m + t / 2), (y0 + t, y1 - t), zw, names[k:k + 2])

    def _add(self, name, xr, yr, zr, owners):
        lo, hi = np.array([xr[0], yr[0], zr[0]]), np.array([xr[1], yr[1], zr[1]])
        self.boxes.append({"name": name, "box": _box((lo + hi) / 2, (hi - lo) / 2), "owners": tuple(owners)})

    def reach(self, yaw=0.0):
        """그 yaw 의 큐브가 벽에 닿을 때 칸 가운데에서 벗어나는 최대 거리 (축마다) [m]."""
        return self.inner / 2 - CUBE_HALF * (abs(math.cos(yaw)) + abs(math.sin(yaw)))

    def in_slot(self, slot, p, R, tilt_max_deg=10.0, z_tol=0.005, tol=0.001):
        """칸 안 큐브 판정 {dx, dy, dz, off_mm, tilt_deg, yaw_deg, inside} (일반 float·bool)."""
        s = self.slots[slot]
        d = np.asarray(p, float)[:2] - s["xy"]
        tilt, yaw = cube_tilt_yaw(R)
        dz = float(p[2] - self.cube_z)
        r = self.reach(yaw)
        inside = abs(d[0]) <= r + tol and abs(d[1]) <= r + tol and abs(dz) <= z_tol and math.degrees(tilt) <= tilt_max_deg
        return {"dx": round(float(d[0]), 5), "dy": round(float(d[1]), 5), "dz": round(dz, 5), "off_mm": round(1000.0 * float(np.hypot(*d)), 2),
                "tilt_deg": round(math.degrees(tilt), 3), "yaw_deg": round(math.degrees(yaw), 2), "inside": bool(inside)}

    def unload_goal(self, slot, p, R, g):
        """칸 안 큐브 정답 자세 → 꺼내기 목표 {ok, why, tcp, pre, psi, dev_deg, nominal_mm}. 거절 조건은 basket.grasp."""
        s = self.slots[slot]
        tilt, yaw = cube_tilt_yaw(R)
        d = float(np.hypot(*(np.asarray(p, float)[:2] - s["xy"])))
        dz = float(p[2] - self.cube_z)
        why = []
        da = float(np.abs(np.asarray(p, float)[:2] - s["xy"]).max())  # 축마다 벗어남 (칸 여유 ±36 mm 와 같은 뜻)
        if da > g["nominal_max"]:
            why.append(f"명목에서 축마다 {1000 * da:.1f} mm 벗어남")
        if math.degrees(tilt) > g["tilt_max_deg"]:
            why.append(f"기울기 {math.degrees(tilt):.1f}°")
        if abs(dz) > g["z_tol"]:
            why.append(f"높이 {1000 * dz:+.1f} mm")
        if math.degrees(abs(yaw)) > g["yaw_max_deg"] + 1e-6:  # 닫는 축 = π/2 + yaw (큐브 면 법선 중 base y 에 가까운 것)
            why.append(f"손 yaw 편차 {math.degrees(abs(yaw)):.1f}°")
        tcp = np.array([p[0], p[1], self.wall_top + g["finger_clear"] + TIP])
        return {"ok": not why, "why": ", ".join(why), "tcp": tcp, "pre": tcp + np.array([0.0, 0.0, g["up"]]), "psi": math.pi / 2 + yaw,
                "dev_deg": round(math.degrees(abs(yaw)), 3), "nominal_mm": round(1000.0 * da, 2), "nominal_dist_mm": round(1000.0 * d, 2),
                "cube": np.asarray(p, float)}

    def load_goals(self, slot, off, R_off, psi_now, l):
        """손 안 큐브 (손끝 기준 off·R_off) 를 칸 가운데에 면을 벽과 나란히 놓을 목표 후보 (닫는 축 회전이 작은 차례, 같으면 낮은 것부터).

        후보 {psi, dpsi, tcp, pre, drop, cube, rank}. 낮은 판은 큐브 가장 낮은 꼭짓점이 바닥 + drop_min, 높은 판은 손가락 끝도
        벽 윗면 + finger_clear 위다."""
        s = self.slots[slot]
        off = np.asarray(off, float)
        R_off = np.asarray(R_off, float)
        _, yaw0 = cube_tilt_yaw(tcp_R(psi_now) @ R_off)
        out = []
        for k in (-2, -1, 0, 1):
            dpsi = -yaw0 + k * math.pi / 2
            psi = psi_now + dpsi
            Rt = tcp_R(psi)
            c_off = Rt @ off  # 손끝 → 큐브 가운데
            low = float((fk.box_corners(np.zeros(3), Rt @ R_off, np.full(3, CUBE_HALF)))[:, 2].min())  # 가운데 → 가장 낮은 꼭짓점
            z_low = self.floor_top + l["drop_min"] - (c_off[2] + low)  # 큐브 가장 낮은 꼭짓점이 바닥 + drop_min
            z_high = max(self.wall_top + l["finger_clear"] + TIP, z_low)  # 손가락 끝이 벽 윗면 + finger_clear 위 (손가락 위치와 무관하게 안전)
            # 낮게 놓기를 먼저 둔다 (칸 가운데로 가져가 손가락이 벽에서 떨어져 있으면 떨어뜨림 4 mm). 경로 검사 (손가락–벽 상자) 가
            # 실패하면 Planner 가 다음 후보 (같은 psi 의 높은 판) 로 간다
            for rank, z_tcp in enumerate([z_low, z_high] if z_low < z_high - 1e-9 else [z_high]):
                tcp = np.array([s["xy"][0] - c_off[0], s["xy"][1] - c_off[1], z_tcp])
                out.append({"psi": psi, "dpsi": dpsi, "tcp": tcp, "pre": tcp + np.array([0.0, 0.0, l["up"]]), "rank": rank,
                            "drop": float(z_tcp + c_off[2] + low - self.floor_top), "cube": tcp + c_off})
        return sorted(out, key=lambda c: (abs(c["dpsi"]), c["rank"]))


class Ledger:
    """칸 장부. slots[칸] = 큐브 번호 또는 None, lost = 칸 밖으로 나간 큐브."""

    def __init__(self, names):
        self.names = list(names)
        self.reset()

    def reset(self):
        self.slots = {n: None for n in self.names}
        self.lost = []

    def put(self, slot, k):
        if self.slots[slot] is not None:
            raise ValueError(f"칸 {slot} 에 이미 큐브 {self.slots[slot]}")
        self.slots[slot] = int(k)

    def take(self, slot):
        k, self.slots[slot] = self.slots[slot], None
        return k

    def lose(self, k):
        s = self.slot_of(k)
        if s is not None:
            self.slots[s] = None
        if int(k) not in self.lost:
            self.lost.append(int(k))

    def slot_of(self, k):
        return next((s for s, v in self.slots.items() if v == int(k)), None)

    def loaded(self):
        return {s: v for s, v in self.slots.items() if v is not None}

    def as_dict(self):
        return {"slots": {s: (None if v is None else int(v)) for s, v in self.slots.items()}, "lost": [int(k) for k in self.lost]}


def status(ledger, checks):
    """상태 JSON 의 basket (일반 dict·list·float·bool 만). checks[칸] = Layout.in_slot 결과 (실린 칸만)."""
    det = {s: {k: c[k] for k in ("inside", "off_mm", "tilt_deg", "yaw_deg")} for s, c in checks.items()}
    return {**ledger.as_dict(), "in": bool(all(c["inside"] for c in det.values())),
            "worst_mm": max((c["off_mm"] for c in det.values()), default=0.0),
            "tilt_max_deg": max((c["tilt_deg"] for c in det.values()), default=0.0), "detail": det}


def densify(qs, step=Q_STEP):
    """관절 경유점 [N, 7] 사이를 관절 최대 변화 step 이하로 나눈 점들 (양 끝 포함)."""
    qs = [np.asarray(q, float) for q in qs]
    out = [qs[0]]
    for a, b in zip(qs, qs[1:]):
        n = max(1, int(math.ceil(float(np.abs(b - a).max()) / step)))
        out += [a + (b - a) * (i / n) for i in range(1, n + 1)]
    return out


def travel(qs):
    return float(sum(np.abs(np.asarray(b) - np.asarray(a)).sum() for a, b in zip(qs, qs[1:])))


def travel_time(qs, v_max=0.6, t_min=0.0):
    """경로를 관절마다 평균 v_max [rad/s] 이하로 지날 시간 (관절마다 누적 이동 최대 / v_max, 아래로 t_min)."""
    q = np.asarray(qs, float)
    return max(float(t_min), float(np.abs(np.diff(q, axis=0)).sum(axis=0).max()) / v_max) if len(q) > 1 else float(t_min)


class Planner:
    """싣기·꺼내기 경로 짜기와 여유 검사. b = 설정 basket, lo·hi = 관절 한계 (여유 포함), slot_cfg[칸] = {seed, via_stow, via_carry}."""

    def __init__(self, b, lo=None, hi=None):
        self.b, self.L = b, Layout(b)
        self.m, self.g, self.l = b["margins"], b["grasp"], b["load"]
        self.tilt_max = float(b.get("carry_tilt_max_deg", 15.0))  # 큐브를 쥔 경로의 손 기울기 상한 (20 N 부드러운 쥐기, 윗모서리만 잡음)
        lo0, hi0 = fk.joint_limits(float(self.m["joint"]))
        self.lo = lo0 if lo is None else np.asarray(lo, float)
        self.hi = hi0 if hi is None else np.asarray(hi, float)
        self.slot_cfg = {k: v for k, v in (b.get("slots") or {}).items()}
        self.fixed = ([("mast", _box(c, h)) for c, h in MAST] + [("lidar", _box(c, h)) for c, h in LIDAR]
                      + [("arm_base", _box(c, h)) for c, h in ARM_BASE] + [("deck", _box(c, h)) for c, h in DECK])

    # --- 자세 풀기 ---
    def solve(self, tcp, psi, seed, period=2.0 * math.pi):
        """손끝 (base_link) 을 tcp 로, 손은 아래, 닫는 축 psi (period 주기) → 관절 또는 None (IK 1 mm·0.5° 밖, 한계 밖)."""
        q, ok, pe, ae = fk.ik(np.asarray(tcp, float) - fk.LINK0, seed, lo=self.lo, hi=self.hi)
        if not ok or pe > 1e-3 or ae > math.radians(0.5):
            return None
        return fk.set_closing_yaw(q, psi, self.lo, self.hi, period=period)

    def descent(self, q_pre, pre, goal, psi):
        """칸 위 (pre) → 목표 (goal) 곧게 내리는 관절 경유점 (DESCENT_N + 1 개) 과 벗어남 {lateral_mm, yaw_deg}, 못 풀면 None."""
        qs, q = [np.asarray(q_pre, float)], np.asarray(q_pre, float)
        for i in range(1, DESCENT_N + 1):
            q = self.solve(pre + (goal - pre) * (i / DESCENT_N), psi, q)
            if q is None:
                return None, None
            qs.append(q)
        lat = yw = 0.0
        d = (goal - pre) / max(float(np.linalg.norm(goal - pre)), 1e-9)
        for q in densify(qs, 0.005):
            T = fk.tcp(q)
            v = T[:3, 3] + fk.LINK0 - pre
            lat = max(lat, float(np.linalg.norm(v - (v @ d) * d)))
            yw = max(yw, abs((fk.closing_yaw(q) - psi + math.pi / 2) % math.pi - math.pi / 2))
        return qs, {"lateral_mm": round(1000.0 * lat, 3), "yaw_deg": round(math.degrees(yw), 4)}

    def via(self, slot, kind):
        return [np.asarray(v, float) for v in (self.slot_cfg.get(slot) or {}).get(kind, [])]

    def seed(self, slot, fallback):
        s = (self.slot_cfg.get(slot) or {}).get("seed")
        return np.asarray(s if s is not None else fallback, float)

    # --- 여유 ---
    def margins(self, qs, slot, others, held=None, target=None, lift_from_slot=False):
        """관절 경유점 qs (사이를 보간) 의 갈래별 최소 여유 [m] 와 문턱 통과 여부.

        others = 다른 큐브 상자 목록, held = 쥔 큐브 (off, R_off) 또는 None, target = 목표 칸 큐브 상자 (손에 없을 때, 손가락 문턱).
        lift_from_slot 이면 칸에서 곧게 들 때 쥔 큐브–칸 상자, 손가락–목표 큐브가 맞닿은 채 미끄러지는 것을 허용한다 (−1 mm)."""
        own = [bx["box"] for bx in self.L.boxes if slot in bx["owners"]]
        rest = [bx["box"] for bx in self.L.boxes if slot not in bx["owners"]]
        groups = [(cat, [b for c, b in self.fixed if c == cat]) for cat in ("mast", "lidar", "arm_base", "deck")]
        arm_base = list(groups[2][1])
        groups += [("walls", rest), ("target", own), ("cubes", list(others))]
        if target is not None:
            groups.append(("target_cube", [target]))
        out = {}

        def low(key, v):
            out[key] = min(out.get(key, math.inf), float(v))

        for q in densify(qs):
            pts, rad, seg = fk.capsule_points(q, w=W_OPEN)
            arm, hand = seg <= 6, seg >= 7
            groups[2] = ("arm_base", arm_base + [fk._box(fk.chain(q)[0], LINK1)])  # link1 은 j1 과 같이 돈다
            for cat, boxes in groups:
                for bx in boxes:
                    d = fk.point_box_dist(pts, *bx) - rad
                    if cat in ("mast", "lidar"):
                        low(cat, d.min())  # 손 캡슐 (0.11) 도 먼 장애물에는 센다 (mast_check 와 같음)
                    elif cat in ("deck", "walls", "target", "cubes", "target_cube"):
                        low(f"arm_{cat}", d[arm].min())
            boxes_r = [b[1:] for b in fk.hand_boxes(q, W_OPEN)]
            cube = fk.cube_box(q, *held) if held is not None else None
            if held is not None:
                out["hand_tilt_deg"] = max(out.get("hand_tilt_deg", 0.0), math.degrees(math.acos(max(-1.0, min(1.0, -fk.tcp(q)[2, 2])))))
            for cat, boxes in groups:
                for bx in boxes:
                    for hb in boxes_r:
                        low(f"hand_{cat}", fk.box_box_dist(hb, bx, cap=0.1))
                    if cube is not None and cat != "target_cube":
                        low(f"cube_{cat}", fk.box_box_dist(cube, bx, cap=0.1))
        th = {"mast": self.m["mast"], "lidar": self.m["lidar"], "arm_deck": self.m["deck"], "arm_walls": self.m["walls"],
              "arm_target": self.m["walls"], "arm_cubes": self.m["cubes"], "arm_target_cube": self.m["walls"],
              "hand_mast": self.m["mast"], "hand_lidar": self.m["lidar"], "hand_arm_base": self.m["arm_base"], "hand_deck": self.m["deck"],
              "hand_walls": self.m["walls"], "hand_target": self.m["finger_wall"], "hand_cubes": self.m["cubes"],
              "hand_target_cube": (-0.001 if lift_from_slot else self.m["finger_wall"]),
              "cube_mast": self.m["mast"], "cube_lidar": self.m["lidar"], "cube_arm_base": self.m["arm_base"],
              "cube_deck": self.m["cube_wall"],  # 칸 바닥판 (0.006) 이 데크를 덮는다
              "cube_walls": self.m["walls"], "cube_target": (-0.001 if lift_from_slot else self.m["cube_wall"]), "cube_cubes": self.m["cubes"]}
        bad = {k: round(v, 4) for k, v in out.items() if k in th and v < th[k]}
        if out.get("hand_tilt_deg", 0.0) > self.tilt_max:  # 손 기울기는 위쪽 문턱
            bad["hand_tilt_deg"] = round(out["hand_tilt_deg"], 2)
        return {k: round(v, 4) for k, v in out.items()}, bad

    def _check(self, paths, spec, slot, others):
        """paths[이름] 마다 spec[이름] = (held, target, lift_from_slot) 로 여유를 재고 모은다."""
        res, bad = {}, {}
        for name, qs in paths.items():
            held, target, lift = spec[name]
            m, b = self.margins(qs, slot, others, held=held, target=target, lift_from_slot=lift)
            res[name] = m
            if b:
                bad[name] = b
        return res, bad

    def _mins(self, res):
        allm = {}
        for m in res.values():
            for k, v in m.items():
                allm[k] = min(allm.get(k, math.inf), v)
        return {"mast_lidar": round(min(allm.get(k, math.inf) for k in ("mast", "lidar")), 4), **allm}

    # --- 꺼내기 ---
    def plan_unload(self, slot, p, R, others, q_stow, q_carry, q_now=None):
        """칸 안 큐브 (정답 p·R) 꺼내기 경로. {ok, why, goal, paths (to_slot·down·lift·away·home), margins, bad, straight}."""
        goal = self.L.unload_goal(slot, p, R, self.g)
        res = {"ok": False, "why": goal["why"], "goal": goal}
        if not goal["ok"]:
            return res
        seed = self.seed(slot, q_stow)
        q_pre = self.solve(goal["pre"], goal["psi"], seed, period=math.pi)
        if q_pre is None:
            res["why"] = "칸 위 IK 실패"
            return res
        down, straight = self.descent(q_pre, goal["pre"], goal["tcp"], fk.closing_yaw(q_pre))
        if down is None:
            res["why"] = "내리기 IK 실패"
            return res
        q_grasp = down[-1]
        T = fk.tcp(q_grasp)
        off = T[:3, :3].T @ (np.asarray(p, float) - (T[:3, 3] + fk.LINK0))
        held = (off, T[:3, :3].T @ np.asarray(R, float))
        start = np.asarray(q_stow if q_now is None else q_now, float)
        paths = {"to_slot": [start] + self.via(slot, "via_stow") + [q_pre], "down": down, "lift": down[::-1],
                 "away": [q_pre] + self.via(slot, "via_carry")[::-1] + [np.asarray(q_carry, float)],
                 "home": [q_pre] + self.via(slot, "via_stow")[::-1] + [np.asarray(q_stow, float)]}
        tgt = cube_box(p, R)
        spec = {"to_slot": (None, tgt, False), "down": (None, tgt, False), "lift": (held, None, True), "away": (held, None, False),
                "home": (None, tgt, False)}
        m, bad = self._check(paths, spec, slot, others)
        res.update(paths=paths, margins=m, mins=self._mins(m), bad=bad, straight=straight, held=held,
                   travel=round(travel(paths["to_slot"]) + travel(paths["away"]), 3))
        lim = straight["lateral_mm"] <= 1.0 and straight["yaw_deg"] <= 0.5
        res["ok"] = not bad and lim
        res["why"] = "" if res["ok"] else ("여유 부족 " + str(bad) if bad else f"곧게 내리기 벗어남 {straight}")
        return res

    # --- 싣기 ---
    def plan_load(self, slot, off, R_off, others, q_now, q_stow, q_carry, psi_now=None, direct=False):
        """쥔 큐브 (손끝 기준 off·R_off) 싣기 경로. {ok, why, goal, paths (to_slot·down·lift·away·back), margins, bad, straight}.

        direct 면 to_slot 을 지금 자세 → 칸 위로 곧장 잇는다 (칸 위에서 손 안 오프셋을 다시 재고 내리는 경로를 다시 풀 때)."""
        tilt, _ = cube_tilt_yaw(np.asarray(R_off, float))  # 손 안 기울기 (손이 아래면 손 z 와 큐브 축 사이)
        res = {"ok": False, "why": ""}
        if math.degrees(tilt) > self.l["tilt_max_deg"]:
            res["why"] = f"손 안 기울기 {math.degrees(tilt):.1f}°"
            return res
        q_now = np.asarray(q_now, float)
        psi_now = fk.closing_yaw(q_now) if psi_now is None else psi_now
        seed = self.seed(slot, q_carry)
        tried = []
        for goal in self.L.load_goals(slot, off, R_off, psi_now, self.l):
            if goal["drop"] > self.l["drop_max"]:
                tried.append(f"떨어뜨림 {1000 * goal['drop']:.1f} mm")
                continue
            q_pre = self.solve(goal["pre"], goal["psi"], seed)
            if q_pre is None:
                tried.append(f"psi {math.degrees(goal['psi']):.0f}° 칸 위 IK 실패")
                continue
            down, straight = self.descent(q_pre, goal["pre"], goal["tcp"], goal["psi"])
            if down is None:
                tried.append(f"psi {math.degrees(goal['psi']):.0f}° 내리기 IK 실패")
                continue
            held = (np.asarray(off, float), np.asarray(R_off, float))
            paths = {"to_slot": [q_now] + ([] if direct else self.via(slot, "via_carry")) + [q_pre], "down": down, "lift": down[::-1],
                     "away": [q_pre] + self.via(slot, "via_stow")[::-1] + [np.asarray(q_stow, float)],
                     "back": [q_pre] + self.via(slot, "via_carry")[::-1] + [np.asarray(q_carry, float)]}
            put = cube_box(goal["cube"] - np.array([0.0, 0.0, goal["drop"]]), tcp_R(goal["psi"]) @ np.asarray(R_off, float))  # 놓은 뒤 칸 바닥의 큐브
            # 들기 (놓은 직후 곧게 올라감) 는 놓은 큐브를 손가락 장애물로 보지 않는다. 모형 손가락 (양쪽 열림 0.04) 과 손 안 오프셋
            # 모서리 (닫는 방향 ±2 cm) 는 물리적으로 함께 될 수 없어 겹침이 생긴다 (실제 손가락은 큐브 면에 닿아 있다). 실제는 탐침 E 착지로 본다
            spec = {"to_slot": (held, None, False), "down": (held, None, False), "lift": (None, None, False), "away": (None, put, False),
                    "back": (held, None, False)}
            m, bad = self._check(paths, spec, slot, others)
            lim = straight["lateral_mm"] <= 1.0 and straight["yaw_deg"] <= 0.5
            res.update(goal=goal, paths=paths, margins=m, mins=self._mins(m), bad=bad, straight=straight,
                       travel=round(travel(paths["to_slot"]) + travel(paths["away"]), 3), ok=not bad and lim)
            res["why"] = "" if res["ok"] else ("여유 부족 " + str(bad) if bad else f"곧게 내리기 벗어남 {straight}")
            if res["ok"]:
                res["candidates"] = len(tried) + 1  # 이 후보까지 본 수 (12-03 계획 시간 진단)
                return res
            tried.append(f"psi {math.degrees(goal['psi']):.0f}° {res['why']}")
        res["ok"] = False
        res["why"] = "; ".join(tried)
        return res
