# 부지 순환로 양방향 두 차로 (우측통행) 의 마디·유턴·광장 연결·지점 차로 자리·경로 차로 검사를 다루는 ROS 없는 모듈 (omni_astar·goal_web·path_metrics 가 쓴다)
"""바깥 순환로 우측통행 (2026-12-06 사용자 결정: omni 에 차로 규칙, 유턴은 어디서든 벌점 10 m).

- 도로는 닫힌 중심선 고리 하나다 (make_lanelet_map.Loop, 꼭짓점 + 필렛 반경, 반시계). 차로 둘, 폭 lane_width.
- d 는 반시계 진행의 왼쪽 (고리 안쪽) 이 + 다 (isaac_scenes/sitegen/site_road.py 와 같다). 바깥 차로 (lane 0, d = −w/2) 는
  반시계 (s 증가), 안쪽 차로 (lane 1, d = +w/2) 는 시계 (s 감소) 로 달린다.
- 차로 마디는 중심선 s 를 NODE_STEP 근처 간격으로 나눈 자리에 두 차로가 하나씩 둔다 (같은 번호 = 같은 s).
- 가운데선을 건너는 연결 (유턴, 광장 ↔ 먼 차로) 은 직선이고 CROSS_PENALTY_M 을 더한다. 건넌 뒤 새 차로를 LAND_M 따라간 마디에
  내린다. 그래서 건넘 모서리 원호 (반지름 1.2 m) 뒤 직선이 늘 남는다. 곧은 길 (중심선 ±STRAIGHT_M 이 직선) 마디에서만 건너고
  45° 합류·분기한다 (곡선 마디는 0.5 m 현이라 원호가 들어가지 않는다).
- 입력은 지도 폴더의 road_lanes.yaml 이다 (make_freespace_map 이 spec road_lanes 로 쓴다).
"""
import math
import os

import numpy as np
import yaml

from autoware_isaac_interface.make_lanelet_map import Loop

LANES_FILE = "road_lanes.yaml"
NODE_STEP = 0.5  # [m] 차로 마디 간격 (고리 길이를 나눠 떨어지게 조금 바뀐다)
EDGE_MARGIN = 0.1  # [m] 도로 판정 여유 (|d| ≤ 차로 폭 (= 도로 반폭) + 이 값)
CROSS_PENALTY_M = 10.0  # [m] 가운데선을 건널 때마다 (유턴·광장 좌회전) 더하는 길이 (사용자 결정 2026-12-06)
STRAIGHT_M = 2.5  # [m] 이 마디 둘레 중심선 ±이 값이 직선이어야 건너거나 합류·분기한다
LAND_M = 2.5  # [m] 건넌 뒤 새 차로를 따라가 내리는 거리 (두 90° 원호 접선 1.2 + 1.2 m 보다 길다)
MERGE_M = 2.05  # [m] 45° 합류·분기 연결의 광장 쪽 끝 = 붙은 차로 마디에서 옆으로·앞뒤로 이만큼 (|d| 3.8 m, 길이 2.9 m)
CROSS_OUT_M = 1.5  # [m] 먼 차로 ↔ 광장 수직 연결의 광장 쪽 끝 = 도로 가장자리 밖 이만큼 (|d| 5.0 m). 그 끝 모서리 원호
# (반지름 1.2 m, 90° 꺾음이면 접선 1.2 m) 가 도로 띠 (|d| 3.6) 밖에서 끝나야 가까운 차로를 비스듬히 거슬러 지나지 않는다
# (|d| 3.8 m 였을 때 G8 → 출발점 좌회전 원호 한 점이 띠 안 역주행, 12-06)
LINK_GAP_M = 1.2  # [m] 도로 위 출발은 자기 차로 이만큼 (+ 차로 중심에서 떨어진 만큼) 앞 마디로, 도착은 뒤 마디에서 잇는다
TARGET_COS = 0.5  # 지점 도착 yaw 가 차로와 60° 안이어야 그 방향 차로 자리로 옮긴다
WRONG_COS = -0.2  # lane_check: 그 자리 차로 방향과 cos 이 이보다 작으면 역주행
ALONG_COS = 0.87  # lane_check: 이 이상 (30° 안) 이면 차로를 따라 달리는 것
BAND_M = 0.6  # lane_check: 따라 달릴 때 차로 중심에서 이 안
CENTER_CLEAR_M = 0.82  # lane_check: 따라 달릴 때 가운데선에서 이 밖 (외접원 0.62 + 0.2, omni CLEARANCE_M 과 같다)
CROSS_HYST_M = 0.3  # crossings: d 가 −이 값 아래 ↔ +이 값 위로 바뀌면 한 번 건넌 것
DENSE_M = 0.05  # 연결 직선 벽 거리 검사 표본 간격


def arc_len(pts):
    p = np.asarray(pts, float)
    return float(np.hypot(*np.diff(p, axis=0).T).sum()) if len(p) > 1 else 0.0


def densify(pts, step=DENSE_M):
    """꺾은선 꼭짓점 → step 이하 간격 점 (꼭짓점 포함)."""
    p = np.asarray(pts, float)
    out = [p[:1]]
    for a, b in zip(p[:-1], p[1:]):
        n = max(1, int(math.ceil(float(np.hypot(*(b - a))) / step)))
        t = np.linspace(0.0, 1.0, n + 1)[1:, None]
        out.append(a + (b - a) * t)
    return np.concatenate(out)


class RoadLanes:
    """닫힌 중심선 고리 하나의 두 차로. lane 0 = 바깥 (반시계), 1 = 안쪽 (시계)."""

    def __init__(self, loop, lane_width, min_radius=1.0):
        self.loop_spec = [[float(v) for v in p] for p in loop]
        self.loop = Loop(self.loop_spec, min_radius)
        self.w = float(lane_width)
        self.length = self.loop.length
        self.n = max(8, int(round(self.length / NODE_STEP)))
        self.step = self.length / self.n
        self.s = np.arange(self.n) * self.step
        P = np.array([self.loop.at(s) for s in self.s])
        th = P[:, 2]
        self.center = P[:, :2]
        self.tangent = np.column_stack([np.cos(th), np.sin(th)])  # 반시계 접선
        self.normal = np.column_stack([-np.sin(th), np.cos(th)])  # 왼쪽 법선 (고리 안쪽, d +)
        self.lane_xy = np.stack([self.center - self.normal * (self.w / 2), self.center + self.normal * (self.w / 2)])
        self.lane_dir = np.stack([self.tangent, -self.tangent])
        # 곧은 마디: 중심선 s ± STRAIGHT_M 표본이 모두 직선 조각 위
        line = np.array([p[0] == "line" for p in self.loop.prims])
        ss = (self.s[:, None] + np.linspace(-STRAIGHT_M, STRAIGHT_M, 51)[None, :]) % self.length
        self.straight = line[np.searchsorted(self.loop.starts, ss, side="right") - 1].all(axis=1)
        self.land = max(1, int(round(LAND_M / self.step)))
        # 점 → 중심선 최근접은 Loop 의 0.01 m 표본·KD 트리를 쓴다. 접선은 표본 앞뒤 차 (닫힌 고리)
        xy = self.loop._xy
        t = np.roll(xy, -1, axis=0) - np.roll(xy, 1, axis=0)
        self._tan = t / np.linalg.norm(t, axis=1, keepdims=True)

    # ------------------------------------------------------------ 읽기·쓰기
    @classmethod
    def from_spec(cls, spec):
        return cls(spec["loop"], spec["lane_width"])

    @classmethod
    def load(cls, map_dir):
        """지도 폴더의 road_lanes.yaml → RoadLanes. 파일이 없으면 None."""
        path = os.path.join(os.path.expanduser(map_dir), LANES_FILE)
        if not os.path.isfile(path):
            return None
        with open(path) as f:
            return cls.from_spec(yaml.safe_load(f))

    def dump(self, path, extra=None):
        out = {"loop": self.loop_spec, "lane_width": self.w, "traffic": "right", "length_m": round(self.length, 3),
               "nodes_per_lane": self.n, "node_step_m": round(self.step, 4), "straight_nodes": int(self.straight.sum()),
               "cross_penalty_m": CROSS_PENALTY_M}
        out.update(extra or {})
        with open(path, "w") as f:
            f.write("# make_freespace_map 이 spec road_lanes 로 쓴 순환로 차로 (우측통행: 바깥 차로 반시계, 안쪽 차로 시계). "
                    "omni_planner·goal_web·path_metrics 가 읽는다\n")
            yaml.safe_dump(out, f, allow_unicode=True, sort_keys=False)

    # ------------------------------------------------------------ 점
    def frame(self, xy):
        """점 (N, 2) → (중심선 s, 부호 있는 거리 d, 반시계 접선 (N, 2))."""
        xy = np.atleast_2d(np.asarray(xy, float))
        _, i = self.loop._tree.query(xy)
        r = xy - self.loop._xy[i]
        t = self._tan[i]
        return self.loop._s[i], t[:, 0] * r[:, 1] - t[:, 1] * r[:, 0], t

    def on_road(self, xy):
        """점 (N, 2) 이 도로 위인지 (중심선에서 차로 폭 + EDGE_MARGIN 안). 먼 점은 KD 트리가 일찍 끊는다."""
        xy = np.atleast_2d(np.asarray(xy, float))
        dist, _ = self.loop._tree.query(xy, distance_upper_bound=self.w + EDGE_MARGIN, workers=-1)
        return np.isfinite(dist)

    def ahead(self, k, lane, m):
        """차로 lane 의 마디 k 에서 진행 방향으로 m 마디 앞 번호."""
        return int((k + m) % self.n if lane == 0 else (k - m) % self.n)

    def node_near(self, s, lane, gap, ahead):
        """차로 lane 에서 s 보다 진행 방향으로 gap 이상 앞 (ahead) 또는 뒤의 가장 가까운 마디 번호."""
        fwd = (lane == 0) == ahead  # 바깥 차로 앞 = s 증가, 안쪽 차로 앞 = s 감소
        k = math.ceil((s + gap) / self.step - 1e-9) if fwd else math.floor((s - gap) / self.step + 1e-9)
        return int(k % self.n)

    def node_at(self, s):
        return int(round(s / self.step)) % self.n

    def lane_target(self, x, y, yaw_deg):
        """도로 위 (x, y) 에 yaw 로 설 때의 오른쪽 차로 가운데 점 (x', y'). 도로 밖이거나 yaw 가 차로와 60° 밖이면 None."""
        _, d, t = self.frame([[x, y]])
        if abs(d[0]) > self.w + EDGE_MARGIN:
            return None
        c = math.cos(math.radians(yaw_deg)) * t[0, 0] + math.sin(math.radians(yaw_deg)) * t[0, 1]  # 반시계 접선과 cos
        if abs(c) < TARGET_COS:
            return None
        nl = np.array([-t[0, 1], t[0, 0]])
        p = np.array([x, y], float) + nl * ((-self.w / 2 if c > 0 else self.w / 2) - d[0])
        return float(p[0]), float(p[1])

    # ------------------------------------------------------------ 연결 (모두 직선 꺾은선, 비용 = 길이 + 건넘 벌점)
    def uturns(self):
        """유턴 [(from_lane, k, to_lane, land_k, 꼭짓점 (3, 2), 비용)]. 곧은 마디에서 같은 s 로 수직 건너 새 차로 LAND_M 에 내린다."""
        out = []
        for k in np.nonzero(self.straight)[0]:
            for a in (0, 1):
                b = 1 - a
                land = self.ahead(k, b, self.land)
                pts = np.array([self.lane_xy[a, k], self.lane_xy[b, k], self.lane_xy[b, land]])
                out.append((a, int(k), b, land, pts, arc_len(pts) + CROSS_PENALTY_M))
        return out

    def plaza_links(self, attach, clear_fn, need):
        """곧은 마디마다 도로 양옆 광장 연결 후보를 만들어 쓸 수 있는 것만 돌려준다.

        붙은 차로 (바깥쪽이면 바깥 차로) 와는 진행 방향 45° 합류 (merge, 광장 → 차로) · 분기 (exit, 차로 → 광장),
        먼 차로와는 붙은 차로를 수직으로 가로지르는 cross_in (광장 → 먼 차로, LAND_M 에 내림) · cross_out (먼 차로 → 광장).
        attach(p) → (칸 키, 칸 중심) 또는 None (광장 쪽 끝이 도로 밖 갈 수 있는 칸인가), clear_fn(점 (N, 2)) → 벽 거리.
        연결 직선이 need 이상 벽에서 떨어져야 한다. 반환 [{kind, side, lane, k, cell, p, pts, cost}] (lane·k = 차로 쪽 끝 마디)."""
        out = []
        a = MERGE_M
        for k in np.nonzero(self.straight)[0]:
            for side in (-1.0, 1.0):  # −1 바깥쪽 (d −), +1 안쪽
                near = 0 if side < 0 else 1
                far = 1 - near
                o = self.normal[k] * side
                L, f = self.lane_xy[near, k], self.lane_dir[near, k]
                F, land = self.lane_xy[far, k], self.ahead(k, far, self.land)
                pc = self.center[k] + o * (self.w + CROSS_OUT_M)
                for kind, p in (("merge", L - f * a + o * a), ("exit", L + f * a + o * a), ("cross_in", pc), ("cross_out", pc)):
                    at = attach(p)
                    if at is None:
                        continue
                    cell, c = at
                    c = np.asarray(c, float)
                    if kind == "merge":
                        pts, lane, kk = np.array([c, L]), near, int(k)
                    elif kind == "exit":
                        pts, lane, kk = np.array([L, c]), near, int(k)
                    elif kind == "cross_in":
                        pts, lane, kk = np.array([c, F, self.lane_xy[far, land]]), far, land
                    else:
                        pts, lane, kk = np.array([F, c]), far, int(k)
                    if float(np.min(clear_fn(densify(pts)))) < need:
                        continue
                    cost = arc_len(pts) + (CROSS_PENALTY_M if kind.startswith("cross") else 0.0)
                    out.append({"kind": kind, "side": int(side), "lane": lane, "k": kk, "cell": cell,
                                "p": (float(c[0]), float(c[1])), "pts": pts, "cost": cost})
        return out

    def grid_attach(self, field, origin, res, go):
        """plaza_links 의 attach: 점 → 그 점이 든 칸 (i, j) 과 칸 중심. 칸이 격자 안이고 field ≥ go 이고 칸 중심이 도로 밖이어야 한다."""
        H, W = field.shape

        def attach(p):
            i, j = int(math.floor((p[1] - origin[1]) / res)), int(math.floor((p[0] - origin[0]) / res))
            if not (0 <= i < H and 0 <= j < W) or field[i, j] < go:
                return None
            c = (origin[0] + (j + 0.5) * res, origin[1] + (i + 0.5) * res)
            return None if self.on_road([c])[0] else ((i, j), c)
        return attach

    def _lane_off(self, x, y):
        s, d, _ = self.frame([[x, y]])
        d = float(d[0])
        lane = 0 if d < 0 else 1
        return float(s[0]), lane, abs(abs(d) - self.w / 2)

    def start_links(self, x, y):
        """도로 위 출발 → [(lane, k, 꼭짓점, 비용, kind)]. 자기 차로 앞 마디 ('lane'), 곧은 길이면 그 자리 수직 유턴 ('uturn')."""
        s, lane, off = self._lane_off(x, y)
        p = np.array([x, y], float)
        k = self.node_near(s, lane, LINK_GAP_M + off, ahead=True)
        out = [(lane, k, np.array([p, self.lane_xy[lane, k]]), float(np.hypot(*(self.lane_xy[lane, k] - p))), "lane")]
        k0 = self.node_at(s)
        if self.straight[k0]:
            far = 1 - lane
            land = self.ahead(k0, far, self.land)
            pts = np.array([p, self.lane_xy[far, k0], self.lane_xy[far, land]])
            out.append((far, land, pts, arc_len(pts) + CROSS_PENALTY_M, "uturn"))
        return out

    def goal_links(self, x, y):
        """도로 위 도착 → [(lane, k, 꼭짓점, 비용, 'lane')]. 자기 차로 뒤 마디에서 잇는다."""
        s, lane, off = self._lane_off(x, y)
        p = np.array([x, y], float)
        k = self.node_near(s, lane, LINK_GAP_M + off, ahead=False)
        return [(lane, k, np.array([self.lane_xy[lane, k], p]), float(np.hypot(*(p - self.lane_xy[lane, k]))), "lane")]

    def direct_ok(self, a, b):
        """도로 위 a 에서 같은 차로 앞쪽 b 로 바로 가도 되나: 직선 표본이 모두 도로 위·a 쪽 차로 (가운데선에서 CROSS_HYST_M 밖)이고
        진행 방향이 그 차로 방향과 ALONG_COS 안."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        L = float(np.hypot(*(b - a)))
        if L < 1e-6:
            return False
        _, d, t = self.frame(densify([a, b], 0.1))
        sg = -1.0 if d[0] < 0 else 1.0  # 바깥 차로 (d −) 는 반시계 접선 방향, 안쪽 차로는 반대
        u = (b - a) / L
        cos = (t @ u) * -sg
        return bool((np.abs(d) <= self.w + EDGE_MARGIN).all() and (d * sg > CROSS_HYST_M).all() and (cos >= ALONG_COS).all())

    # ------------------------------------------------------------ 경로 검사
    def lane_check(self, arr, skip=(0.0, 0.0)):
        """경로 점 (x, y, yaw rad) 의 차로 규칙 검사. 출발에서 skip[0] m, 도착에서 skip[1] m 안 점은 뺀다.

        역주행 = 그 자리 차로 방향과 cos < WRONG_COS (가운데선 CROSS_HYST_M 안은 어느 차로인지 모호해 세지 않는다).
        띠 밖 = cos ≥ ALONG_COS (따라 달림, 가운데선 근처는 어느 방향이든) 인데 차로 중심에서 BAND_M 넘게 떨어지거나 가운데선에서
        CENTER_CLEAR_M 안. 반환 {road_pts, wrong_way, off_band, worst: [x, y, 까닭] 또는 None}."""
        a = np.asarray(arr, float)
        if len(a) == 0:
            return {"road_pts": 0, "wrong_way": 0, "off_band": 0, "worst": None}
        s_arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(a[:, :2], axis=0).T))])
        a = a[(s_arc >= skip[0] - 1e-9) & (s_arc <= s_arc[-1] - skip[1] + 1e-9)]
        if len(a) == 0:
            return {"road_pts": 0, "wrong_way": 0, "off_band": 0, "worst": None}
        _, d, t = self.frame(a[:, :2])
        road = np.abs(d) <= self.w + EDGE_MARGIN
        ccw = np.cos(a[:, 2]) * t[:, 0] + np.sin(a[:, 2]) * t[:, 1]  # 반시계 접선과 cos
        cos = np.where(np.abs(d) < CROSS_HYST_M, np.abs(ccw), np.where(d < 0, ccw, -ccw))
        wrong = road & (cos < WRONG_COS)
        along = road & (cos >= ALONG_COS)
        off = along & ((np.abs(np.abs(d) - self.w / 2) > BAND_M) | (np.abs(d) < CENTER_CLEAR_M))
        worst = None
        for m, why in ((wrong, "역주행"), (off, "띠 밖")):
            if m.any():
                k = int(np.argmax(m))
                worst = [round(float(a[k, 0]), 2), round(float(a[k, 1]), 2), why]
                break
        return {"road_pts": int(road.sum()), "wrong_way": int(wrong.sum()), "off_band": int(off.sum()), "worst": worst}

    def crossings(self, xy):
        """점열이 도로 위에서 가운데선을 건넌 수 (d 가 −CROSS_HYST_M 아래 ↔ +CROSS_HYST_M 위로 바뀐 수, 도로를 벗어나면 다시 센다)."""
        xy = np.atleast_2d(np.asarray(xy, float))
        if len(xy) == 0:
            return 0
        _, d, _ = self.frame(xy)
        road = np.abs(d) <= self.w + EDGE_MARGIN
        n, side = 0, 0
        for di, on in zip(d, road):
            if not on:
                side = 0
                continue
            now = -1 if di < -CROSS_HYST_M else (1 if di > CROSS_HYST_M else 0)
            if now and side and now != side:
                n += 1
            side = now or side
        return n

    def road_length(self, xy):
        """점열에서 도로 위 구간 길이 [m] (두 끝점이 모두 도로 위인 조각)."""
        xy = np.atleast_2d(np.asarray(xy, float))
        if len(xy) < 2:
            return 0.0
        road = self.on_road(xy)
        seg = np.hypot(*np.diff(xy, axis=0).T)
        return float(seg[road[:-1] & road[1:]].sum())
