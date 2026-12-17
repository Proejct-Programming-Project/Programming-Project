# 로봇 출발 헤딩 후보마다 설치된 freespace A* 로 계획해 '제자리 회전 + 주행' 비용이 가장 싼 경로를 고르는 도우미와 오프라인 연구 CLI
"""nav2 모드의 제자리 유턴용 (설계 2-R). 지금은 오프라인 연구 CLI plan_headings (T0) 만 쓴다. 2-R 이 승인되면 다리 노드의
A* worker 가 HeadingAstar 를 그대로 쓴다 (~/Jazzy/Isaac/.claude/work-orders/blocked-S1-inplace-uturn-planner.md).

고르는 법 (HeadingAstar.plan).
1. P0 = A*(로봇 자세 → goal), J0 = 길이 (실패면 무한). 기준선 freespace_planner 와 같은 설치 값·같은 좁은 출발 창이다.
   2D 최단 경로가 로봇 뒤로 떠나면 (3 의 |θ_dir − θ_r| ≥ 90°) 후보를 먼저 보고, 2D 로 본 값에 가까운 후보 (J* ≤ d + λ|Δθ*|
   + 3 m) 가 있으면 P0 를 계산하지 않는다 (그런 출발의 P0 는 긴 고리라 계획만 수 초 걸린다).
2. 회전 금지 (allow_rotation false, 또는 출발이 goal 의 도착 판정 상자 안) 면 P0.
3. costmap 에서 goal 까지 2D 거리장 (A* 2D 휴리스틱과 같은 반폭 규칙) 을 구해, 로봇에서 최단 경로가 떠나는 방향 θ_dir (2 m 앞)
   과 2D 거리 d 를 얻는다. 경로는 goal 헤딩으로 끝나므로 거리장은 goal 뒤 1 m 접근점에서 시작하고, 접근점에는 goal 뒤
   진입 통로 (길이 3.2 m = 최소 회전 지름) 끝으로만 닿게 둘레를 막는다 (도착 방향 때문에 끝에서 고리를 도는 쪽을 2D 에서도
   멀게 본다). 후보 θ_k = θ_r + 30°·k 중 θ_dir 에서 ±45° 안인 것만 θ_dir 에 가까운 순으로 본다 (틀린 방향 후보는 73~91 m
   고리를 4 s 넘게 찾거나 6~7 s 뒤 실패해서, 다 보면 구간당 13~46 s 가 걸렸다).
4. 하한 (d / 1.0824 − 1.0 + λ|Δθ|, 8-이웃 격자 거리 과대분·출발 창·접근점 빗나감을 뺀 값) 이 min(J0 − H, 지금 최선) 이상이면
   건너뛴다.
5. 출발 자리에서 θ_r → θ_k 를 3° 마다 A* 외형 (여유 포함) 으로 검사한다. |Δθ| ≥ 170° 면 회전 방향을 모르므로 양쪽 다 본다.
   θ_k 에서 A* 조향 호를 이어 3 m 멀어질 수 없으면 건너뛴다 (벽을 보고 서면 A* 가 전부 뒤지고 5~7 s 뒤 실패한다).
6. P_k = A*((x_r, y_r, θ_k) → goal), J_k = 길이 + λ|Δθ_k| (λ = 0.833 m/s ÷ 0.5 rad/s, 회전 시간을 주행 거리로 환산).
7. 후보는 사슬 곡률 (velocity_smoother 재표본 → validator, sparse 설치 값) ≤ 0.9 와 첫 점 횡 ≤ 0.10 m 를 통과해야 한다.
   회전은 경로를 먼저 내고 Nav2 Rotation Shim 이 제자리에서 하므로 rotation_checks 도 통과해야 한다 (계획 2026-10-24).
   Shim 이 실제로 도는 각·첫 헤딩 ≤ 165° 이고 ±180° 를 사이에 두지 않음, 그 쓸기 + 10° 충돌 없음, 로봇→첫 점 연결과 회전 뒤
   Shim 표본점까지의 접근 충돌 없음, 경로 ≥ 1 m 다. 또 회전하는 동안 (1° 표본, 위치 ±0.05 m) Autoware nearest
   (velocity_smoother·MPC·PID) 가 경로 앞 4 m 안을 고르고 끝까지 1 m 넘게 남겨야 하고 (아니면 출발 요청이 안 나와 pause 가 안
   풀리거나 앞부분이 잘린다), 다리 crop 이 0.6 m 안에서 시작하고, 그때 다시 보내도 Shim 이 쓸기 범위 안을 돌아야 한다.
8. 최선 후보 둘레 ±10° 도 본다.
9. J0 − J* ≥ H (1.0 m) 이고 |Δθ*| ≥ 10° 이면 회전, 아니면 P0.
도착 헤딩은 goal 그대로다 (backward A* 가 goal 자세에서 시작). 그래서 goal 방향 때문에 끝에서 돌아야 하는 길은 회전해도 짧아지지 않는다.

사용 (연구 CLI, 지도 도구와 같은 지도·간격으로 B5 구간·유턴·옆 출발을 계획해 보고서를 쓴다)
    ros2 run autoware_isaac_interface plan_headings [--spec 설계.yaml] [--out 보고서.json] [--time-limit-ms N]
"""
import argparse
import copy
import heapq
import json
import math
import os
import resource
import sys
import time

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from autoware_isaac_interface import make_freespace_map as M
from autoware_isaac_interface import nav2_path as NP

LAMBDA_M_PER_RAD = 0.833 / 0.5
HYSTERESIS_M = 1.0
MIN_ROTATION_DEG = 10.0
CANDIDATE_STEP_DEG = 30.0
WINDOW_DEG = 45.0
REFINE_DEG = 10.0
SWEEP_STEP_DEG = 3.0
BOTH_WAYS_DEG = 170.0
ESCAPE_M = 3.0
ESCAPE_NODES = 400
LEAVE_LOOKAHEAD_M = 2.0
BEHIND_LEAD_DEG = 90.0  # 2D 최단 경로가 로봇 옆축 뒤로 떠나면 후보를 먼저 본다
GOOD_SLACK_M = 3.0  # 후보 J* 가 2D 로 본 값 (d + λ|Δθ|) 보다 이만큼 안이면 P0 를 계산하지 않는다
APPROACH_M = 1.0  # 경로는 goal 헤딩으로 끝나므로 goal 뒤 이 거리의 접근점을 지난다 (반경 1.6 m 면 횡 0.31 m 안)
TUBE = (3.2, 0.3)  # 거리장에서 접근점은 goal 뒤 진입 통로 (길이 3.2 m = 최소 회전 지름, 반폭 0.3 m) 로만 닿게 둘레를 막는다.
#                    goal 헤딩으로 끝나는 경로는 끝 몇 m 를 축 뒤에서 들어오고, 앞이나 옆에서 와서 맞추려면 옆으로 2R 이 든다
GRID_RATIO = 1.0824  # 8-이웃 격자 거리 / 유클리드 거리의 최대 (22.5° 방향)
LB_SLACK_M = 1.0  # 계획 첫 점은 로봇 둘레 출발 창 (종 ±0.5 m) 안, 접근점은 횡 0.31 m 와 칸 0.2 m 만큼 빗나갈 수 있다
CHAIN_CURVATURE_MAX = 0.9
FIRST_POINT_LAT_MAX_M = 0.10
# 회전 후보 검사 (rotation_checks, 계획 2026-10-24 결정 5). 회전은 Nav2 Rotation Shim 이 경로를 받은 뒤 제자리에서 한다
SHIM_SAMPLE_M = 0.5  # Shim forward_sampling_distance: 다리가 자른 경로 front 에서 이 거리 넘는 첫 점의 방위로 돈다
ROTATE_MAX_DEG = 165.0  # Shim 회전·경로 첫 헤딩 상한. ±180° 근처는 Shim 방향과 그림자 MPC yaw 정규화가 흔들린다
SWEEP_MARGIN_DEG = 10.0  # 회전 쓸기는 Shim 회전과 첫 헤딩 가운데 큰 쪽 + 이만큼 (끝 넘침·RPP 넘김)
NEAREST_JITTER_M = 0.05  # Autoware nearest·다리 crop 검사의 로봇 위치 흔들기
NEAREST_MAX_ARC_M = 4.0  # Autoware nearest 가 고른 점까지 호 (velocity_smoother 는 그 점 뒤 5 m 만 남긴다)
NEAREST_MIN_LEFT_M = 1.0  # 그 점에서 끝까지 남은 호 (smoother 출발 처리·그림자 PID 출발은 정지점 > 0.5 m 여야 한다)
CROP_MAX_ARC_M = 0.6  # 다리 crop 시작 호
ROTATED_MIN_LENGTH_M = 1.0
CONNECT_STEP_M = 0.1
SHIM_ROTATE_DEG = math.degrees(0.175)  # Shim angular_dist_threshold: 이보다 작으면 돌지 않고 RPP 에 넘긴다
SHIM_SAMPLE_MIN_M = 0.3  # 다시 보낼 때 Shim 표본점이 로봇에서 이보다 가까우면 방위가 위치 오차에 크게 흔들린다
APPROACH_STEP_M = 0.05


def wrap_deg(a):
    return (a + 180.0) % 360.0 - 180.0


def distance_field(occ, res, half_width, goal_ij, block=None):
    """goal 칸에서의 8-이웃 2D 거리 [m] (벽 거리 ≥ 반폭 인 칸만, A* setCollisionFreeDistanceMap 과 같은 규칙). block 칸은 막는다."""
    H, W = occ.shape
    ok = ndimage.distance_transform_edt(~occ) * res >= half_width
    if block is not None:
        ok &= ~block
    idx = np.arange(H * W).reshape(H, W)
    rows, cols, ws = [], [], []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        sa = (slice(0, H - dy), slice(max(0, -dx), W - max(0, dx)))
        sb = (slice(dy, H), slice(max(0, dx), W + min(0, dx)))
        m = ok[sa] & ok[sb]
        rows.append(idx[sa][m])
        cols.append(idx[sb][m])
        ws.append(np.full(int(m.sum()), res * math.hypot(dy, dx)))
    g = coo_matrix((np.concatenate(ws), (np.concatenate(rows), np.concatenate(cols))), shape=(H * W, H * W)).tocsr()
    if not ok[goal_ij]:
        return np.full((H, W), np.inf)
    return dijkstra(g, directed=False, indices=int(idx[goal_ij])).reshape(H, W)


def leave_direction(dist, res, ij, lookahead):
    """거리장을 가장 가파르게 내려가며 lookahead 만큼 간 칸 (i, j). 못 내려가면 None."""
    H, W = dist.shape
    i, j = ij
    if not np.isfinite(dist[i, j]):
        return None
    walked = 0.0
    while walked < lookahead:
        nb = [(dist[i + a, j + b], i + a, j + b) for a in (-1, 0, 1) for b in (-1, 0, 1)
              if (a or b) and 0 <= i + a < H and 0 <= j + b < W]
        d, ni, nj = min(nb)
        if d >= dist[i, j]:
            break
        walked += res * math.hypot(ni - i, nj - j)
        i, j = ni, nj
    return (i, j) if (i, j) != tuple(ij) else None


def grid_of(msg):
    """OccupancyGrid → (장애물 [iy, ix], 원점 (x, y), 해상도). A* 와 같은 규칙 (값 < 0 또는 ≥ obstacle_threshold 100 이 장애물,
    U abstract_algorithm.cpp setMap)."""
    d = np.asarray(msg.data, dtype=np.int16).reshape(msg.info.height, msg.info.width)
    return (d < 0) | (d >= 100), (msg.info.origin.position.x, msg.info.origin.position.y), msg.info.resolution


def arrival_box_of(params):
    """mission_planner 도착 판정 상자 (universe 판, arrival_checker): goal 좌표계 종 [−undershoot, overshoot], 횡 ±lateral."""
    return {"lat": params["arrival_check_lateral_distance"], "lon_min": -params["arrival_check_longitudinal_undershoot_distance"],
            "lon_max": params["arrival_check_longitudinal_overshoot_distance"]}


def installed_arrival_box():
    path = os.path.join(M.share("autoware_launch"), "config/planning/mission_planning/mission_planner/mission_planner.param.yaml")
    return arrival_box_of(M.ros_params(path))


def installed_sparse_min():
    path = os.path.join(M.share("autoware_launch"), "config/planning/scenario_planning/common/autoware_velocity_smoother/"
                        "velocity_smoother.param.yaml")
    return float(M.ros_params(path)["sparse_min_interval_distance"])


def installed_nearest():
    """planning 의 ego nearest 문턱 (거리 m, yaw rad). velocity_smoother 가 쓴다 (control 쪽 값도 같다)."""
    p = M.ros_params(os.path.join(M.share("autoware_launch"), "config/planning/scenario_planning/common/nearest_search.param.yaml"))
    return float(p["ego_nearest_dist_threshold"]), float(p["ego_nearest_yaw_threshold"])


def inputs_from(freespace, vehicle_info, mission_planner, velocity_smoother, nearest_search):
    """설정 파일 경로 → HeadingAstar 입력 (fp, veh, 도착 상자, sparse_min, nearest). yaw_first_planner 는 런치가 주는 경로를 쓴다."""
    ns = M.ros_params(nearest_search)
    return (M.ros_params(freespace), M.vehicle_of(M.ros_params(vehicle_info)), arrival_box_of(M.ros_params(mission_planner)),
            float(M.ros_params(velocity_smoother)["sparse_min_interval_distance"]),
            (float(ns["ego_nearest_dist_threshold"]), float(ns["ego_nearest_yaw_threshold"])))


def arc_s(xy):
    """점열 (N, 2) 의 누적 호 길이 (N,)."""
    return np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])


def first_nearest_soft(xy, yaw, x, y, h, dist_th, yaw_th):
    """autoware motion_utils findFirstNearestIndexWithSoftConstraints 와 같은 답 (numpy). 거리·yaw, 거리, yaw 조건 순으로
    경로 순서상 첫 연속 구간 안의 최근접점 (같으면 앞 점) 을 찾고, 셋 다 없으면 전역 최근접점."""
    d2 = (xy[:, 0] - x) ** 2 + (xy[:, 1] - y) ** 2
    dy = np.abs((h - yaw + math.pi) % (2.0 * math.pi) - math.pi)
    for m in ((d2 <= dist_th ** 2) & (dy <= yaw_th), d2 <= dist_th ** 2, dy <= yaw_th):
        if m.any():
            f = int(np.argmax(m))
            g = f + (int(np.argmin(m[f:])) if not m[f:].all() else len(m) - f)
            return f + int(np.argmin(d2[f:g]))
    return int(np.argmin(d2))


def crop_start(xy, yaw, s, x, y, h):
    """고친 nav2_path.crop_behind 와 같은 자르기 시작 index (numpy): 최근접 + 0.5 m 안 헤딩 45° 우선, 그 점 0.05 m 뒤."""
    d2 = (xy[:, 0] - x) ** 2 + (xy[:, 1] - y) ** 2
    i0 = int(np.argmin(d2))
    near = d2 <= (math.sqrt(d2[i0]) + NP.HEADING_SLACK_M) ** 2
    ok = near & (np.abs((yaw - h + math.pi) % (2.0 * math.pi) - math.pi) <= NP.HEADING_GATE)
    i = int(np.argmin(np.where(ok, d2, np.inf))) if ok.any() else i0
    return int(np.searchsorted(s, s[i] - NP.KEEP_BEHIND_M - 1e-6, side="left")) if i > 0 else 0


class HeadingAstar:
    """A* 인스턴스 하나 (그래프 약 1.21 GiB) 와 회전 검사용 CollisionReplica. fp 는 설치된 freespace_planner 값 (dict),
    nearest 는 Autoware ego nearest 문턱 (거리 m, yaw rad)."""

    def __init__(self, fp, veh, arrival_box, sparse_min, time_limit_ms=None, nearest=(3.0, 1.046)):
        fp = copy.deepcopy(fp)
        if time_limit_ms is not None:
            fp["time_limit"] = float(time_limit_ms)
        self.fp, self.veh, self.box, self.sparse_min, self.nearest = fp, veh, arrival_box, sparse_min, nearest
        self.astar = M.make_astar(fp, veh)
        self.half_width = 0.5 * (veh["width"] + fp["vehicle_shape_margin_m"])
        self.steers = [veh["max_steer"] * fp["max_turning_ratio"] * k / fp["turning_steps"]
                       for k in range(-fp["turning_steps"], fp["turning_steps"] + 1)]
        self.rep = self.grid = None

    def set_map(self, msg):
        self.astar.setMap(msg)
        occ, origin, res = grid_of(msg)
        self.grid = (occ, origin, res)
        self.rep = M.CollisionReplica(occ, origin, res, self.veh, self.fp["vehicle_shape_margin_m"], self.fp["theta_size"])

    def cell(self, x, y):
        _, (ox, oy), res = self.grid
        return int(math.floor((y - oy) / res)), int(math.floor((x - ox) / res))

    def arc(self, x, y, yaw, st, d):
        """kinematic_bicycle_model::getPose (A* 와 같은 축거·조향)."""
        if abs(st) < 1e-9:
            return x + d * math.cos(yaw), y + d * math.sin(yaw), yaw
        r = self.veh["wheel_base"] / math.tan(st)
        b = d / r
        return x + r * (math.sin(yaw + b) - math.sin(yaw)), y + r * (math.cos(yaw) - math.cos(yaw + b)), yaw + b

    def escapes(self, x, y, yaw, reach=ESCAPE_M, step=0.5, nodes=ESCAPE_NODES):
        """A* 조향 호 (0.5 m, 0.25 m 마다 A* 외형 검사) 를 이어 출발에서 reach 만큼 멀어질 수 있는지. 멀어진 순 best-first,
        0.2 m·5° 칸으로 중복을 없앤다. 벽을 보고 서서 돌아 나올 수 없으면 거짓 (A* 는 그 자세에서 전부 뒤지고 실패한다).
        nodes 개를 넘게 펼쳐도 결론이 안 나면 참 (A* 에 맡긴다). A* 경로 첫 점은 출발 창 (종 ±0.5 m) 안이라 로봇 조금 뒤에서
        시작하는 경로를 A* 는 찾을 수 있어, 이 검사가 그런 출발을 거짓으로 거를 수 있다 (오프라인 연구에서 옆 출발 1건)."""
        heap, seen = [(0.0, x, y, yaw)], set()
        for _ in range(nodes):
            if not heap:
                return False
            _, cx, cy, cyaw = heapq.heappop(heap)
            for st in self.steers:
                if any(self.rep.collides(*self.arc(cx, cy, cyaw, st, step * k / 2))[0] for k in (1, 2)):
                    continue
                px, py, pyaw = self.arc(cx, cy, cyaw, st, step)
                far = math.hypot(px - x, py - y)
                if far >= reach:
                    return True
                key = (round(px / 0.2), round(py / 0.2), round(math.degrees(pyaw) / 5.0) % 72)
                if key not in seen:
                    seen.add(key)
                    heapq.heappush(heap, (-far, px, py, pyaw))
        return True

    def astar_plan(self, s, g):
        """s, g = (x, y, yaw rad). 반환 {ok, error, plan_s, arr [[x, y, yaw rad, is_back]], length_m}."""
        t0 = time.perf_counter()
        err = ""
        try:
            ok = bool(self.astar.makePlan(M.make_pose(*s), M.make_pose(*g)))
        except RuntimeError as e:
            ok, err = False, str(e)
        out = {"ok": ok, "error": err, "plan_s": round(time.perf_counter() - t0, 3)}
        if ok:
            arr = np.array([[w.pose.position.x, w.pose.position.y, 2 * math.atan2(w.pose.orientation.z, w.pose.orientation.w),
                             float(w.is_back)] for w in self.astar.getWaypoints().waypoints])
            out["arr"], out["length_m"] = arr, float(M.arclen(arr[:, :2])[-1])
        return out

    def rotation_clear(self, x, y, yaw, dtheta_deg):
        """출발 자리에서 yaw → yaw + Δθ 를 3° 마다 (끝 포함) A* 외형으로 검사. |Δθ| ≥ 170° 면 반대 방향도 본다."""
        ways = [dtheta_deg] + ([dtheta_deg - math.copysign(360.0, dtheta_deg)] if abs(dtheta_deg) >= BOTH_WAYS_DEG else [])
        for d in ways:
            n = max(1, int(math.ceil(abs(d) / SWEEP_STEP_DEG)))
            if any(self.rep.collides(x, y, yaw + math.radians(d * i / n))[0] for i in range(n + 1)):
                return False
        return True

    def sweep_clear(self, x, y, yaw, dtheta_deg):
        """출발 자리에서 yaw → yaw + Δθ 를 그 방향으로만 3° 마다 (끝 포함) A* 외형으로 검사."""
        n = max(1, int(math.ceil(abs(dtheta_deg) / SWEEP_STEP_DEG)))
        return not any(self.rep.collides(x, y, yaw + math.radians(dtheta_deg * i / n))[0] for i in range(n + 1))

    @staticmethod
    def shim_target(dense, sd, x, y, h):
        """로봇 (x, y, 헤딩 h rad) 에서 다리가 경로를 보낼 때 (crop_behind) 의 Shim 각 [deg] 과 표본점 거리 [m], crop 시작 index.
        Shim 은 경로 front 에서 Euclid 0.5 m 넘는 첫 점 (없으면 끝점) 의 로봇 기준 방위로 돈다 (Nav2 1.3.13 getSampledPathPt)."""
        j = crop_start(dense[:, :2], dense[:, 2], sd, x, y, h)
        far = np.nonzero(np.hypot(dense[j:, 0] - dense[j, 0], dense[j:, 1] - dense[j, 1]) >= SHIM_SAMPLE_M)[0]
        sx, sy = dense[j + int(far[0]), :2] if len(far) else dense[-1, :2]
        return wrap_deg(math.degrees(math.atan2(sy - y, sx - x) - h)), math.hypot(sx - x, sy - y), j

    def rotation_checks(self, arr, s):
        """회전 후보 경로가 '경로를 먼저 내고 Shim 이 제자리에서 돈다' 와 맞는지 (계획 2026-10-24 결정 5 a~f, 리뷰 뒤 g·h·입력).
        s 는 회전 전 로봇 자세. 반환 {ok, check, why, shim_deg}. check 는 걸린 검사 이름이다.
        shim_deg (e) 는 Shim 이 실제로 도는 각이다. 경로 첫 헤딩과는 첫 점 위치 (출발 창 때문에 로봇 뒤 ≤ 0.5 m, 횡 ≤ 0.1 m) 와
        최대 곡률만큼 (실측 최대 약 35°) 다르다. 비용 J 는 계획 회전 |Δθ*| 로 매긴다 (commit 58a291a 규칙 그대로).
        a 경로 첫 헤딩·e ≤ 165° 이고 둘이 ±180° 를 사이에 두지 않음 (Shim 이 계획과 반대로 돌지 않게).
        b θ_r 에서 sign(e) 방향으로 max(|e|, |첫 헤딩|) + 10° 를 쓸어 충돌 없음.
        c·d 쓸기 1° 표본 (다리 crop 헤딩 게이트 경계의 양옆과 경로 첫 헤딩 포함) × 위치 ±0.05 m 마다 Autoware nearest
          (호 ≤ 4 m, 끝까지 ≥ 1 m), 다리 crop 시작 호 ≤ 0.6 m.
        e 경로 ≥ 1 m. f 로봇 xy (첫 헤딩) → 첫 점 직선 외형.
        g θ_r + e 로 돈 뒤 Shim 표본점까지 (헤딩은 표본점 경로 헤딩으로 보간) 0.05 m 마다 외형.
        h 같은 표본 가운데 로봇이 제자리에서 실제로 서는 헤딩 (0 ~ |e|) 마다 그때 다시 보내면 (STOP→AUTO, FollowPath 재전송)
          Shim 이 돌 목표가 쓸기 범위 [0, b 범위] 안이고, 돌 때는 표본점이 로봇에서 0.3 m 넘게 떨어져 있음."""
        out = {"ok": False, "check": None, "why": "", "shim_deg": None}

        def fail(check, why):
            out["check"], out["why"] = check, why
            return out

        x, y, yr = s
        a = np.asarray(arr, dtype=float)
        if not (np.isfinite(a[:, :3]).all() and all(math.isfinite(v) for v in s)):
            return fail("input", "자세나 경로에 유한하지 않은 값")
        if (a[:, 3] > 0.5).any():
            return fail("input", "후진 점 (다리는 전진 경로만 보낸다)")
        pts = [(float(p[0]), float(p[1]), float(p[2])) for p in a]
        dense = np.array(NP.densify(pts))  # 다리와 같은 0.05 m 원호
        sd = arc_s(dense[:, :2])
        if sd[-1] < ROTATED_MIN_LENGTH_M:
            return fail("e", f"경로 {sd[-1]:.2f} m < {ROTATED_MIN_LENGTH_M} m")
        e, e_dist, _ = self.shim_target(dense, sd, x, y, yr)
        first = wrap_deg(math.degrees(pts[0][2] - yr))
        first_u = e + wrap_deg(first - e)  # 첫 헤딩을 e 쪽으로 편 값 (±180° 를 사이에 두면 |값| > 180)
        out["shim_deg"] = round(e, 1)
        if max(abs(e), abs(first), abs(first_u)) > ROTATE_MAX_DEG:
            return fail("a", f"Shim 회전 {e:.1f}°·첫 헤딩 {first:.1f}° (편 값 {first_u:.1f}°) 가운데 |값| > {ROTATE_MAX_DEG:.0f}°")
        sgn = 1.0 if e >= 0.0 else -1.0
        ext = max(abs(e), abs(first)) + SWEEP_MARGIN_DEG
        if not self.sweep_clear(x, y, yr, sgn * ext):
            return fail("b", f"회전 쓸기 충돌 ({sgn * ext:+.0f}°)")
        n = max(1, int(math.ceil(math.hypot(pts[0][0] - x, pts[0][1] - y) / CONNECT_STEP_M)))
        if any(self.rep.collides(x + (pts[0][0] - x) * i / n, y + (pts[0][1] - y) * i / n, pts[0][2])[0] for i in range(n + 1)):
            return fail("f", "출발 연결 충돌")
        j0 = crop_start(dense[:, :2], dense[:, 2], sd, x, y, yr)
        far = np.nonzero(np.hypot(dense[j0:, 0] - dense[j0, 0], dense[j0:, 1] - dense[j0, 1]) >= SHIM_SAMPLE_M)[0]
        k_s = j0 + int(far[0]) if len(far) else len(dense) - 1
        sx, sy, sh = dense[k_s]
        h0 = yr + math.radians(e)
        n = max(1, int(math.ceil(e_dist / APPROACH_STEP_M)))
        if any(self.rep.collides(x + (sx - x) * i / n, y + (sy - y) * i / n, h0 + NP.wrap(sh - h0) * i / n)[0]
               for i in range(n + 1)):
            return fail("g", "출발 접근 (회전 뒤 Shim 표본점까지) 충돌")
        raw = np.array(pts)  # c: 낸 점열 (velocity_smoother 입력) 과 0.1 m (재표본 뒤 MPC·PID)
        d01 = np.array(NP.densify(pts, 0.1))
        sets = [(raw[:, :2], raw[:, 2], arc_s(raw[:, :2])), (d01[:, :2], d01[:, 2], arc_s(d01[:, :2]))]
        ks = {float(k) for k in range(int(abs(e)) + 1)} | {abs(e)}
        # 다리 crop 의 45° 헤딩 게이트가 바뀌는 헤딩 (로봇 근처 경로 점 헤딩 ±45°) 의 양옆. crop 은 헤딩에 대해 불연속이라
        # 1° 표본 사이의 좁은 띠에서만 앞부분을 건너뛰거나 표본점이 붙을 수 있다 (재검증 2026-10-24)
        d_near = np.hypot(dense[:, 0] - x, dense[:, 1] - y)
        for psi in np.degrees(dense[d_near <= d_near.min() + NP.HEADING_SLACK_M + 2 * NEAREST_JITTER_M, 2]):
            for gate in (NP.HEADING_GATE, -NP.HEADING_GATE):
                kg = sgn * wrap_deg(psi + math.degrees(gate) - math.degrees(yr))
                ks |= {kk for kk in (kg - 0.05, kg + 0.05) if 0.0 <= kk <= abs(e)}
        heads = [(k, yr + math.radians(sgn * k), True) for k in sorted(ks)]  # True: 로봇이 제자리에서 실제로 서는 헤딩 (h 도 본다)
        heads.append((sgn * first_u, yr + math.radians(first_u), False))  # 경로 첫 헤딩 (c·d 만)
        J = NEAREST_JITTER_M
        for k, h, rotating in heads:
            for px, py in ((x, y), (x + J, y), (x - J, y), (x, y + J), (x, y - J)):
                for xy, yaw, sa in sets:
                    i = first_nearest_soft(xy, yaw, px, py, h, *self.nearest)
                    if sa[i] > NEAREST_MAX_ARC_M or sa[-1] - sa[i] < NEAREST_MIN_LEFT_M:
                        return fail("c", f"Autoware nearest 가 호 {sa[i]:.2f} m (끝까지 {sa[-1] - sa[i]:.2f} m) 를 고름, "
                                         f"로봇 헤딩 {math.degrees(h):.0f}°")
                b, dist, j = self.shim_target(dense, sd, px, py, h)
                if sd[j] > CROP_MAX_ARC_M:
                    return fail("d", f"다리 crop 이 호 {sd[j]:.2f} m 부터, 로봇 헤딩 {math.degrees(h):.0f}°")
                if rotating and abs(b) > SHIM_ROTATE_DEG:  # h 는 로봇이 제자리에서 실제로 서는 헤딩 (0 ~ |e|) 에서만
                    if dist < SHIM_SAMPLE_MIN_M:
                        return fail("h", f"다시 보내면 Shim 표본점이 로봇에서 {dist:.2f} m (방위 불안정), 로봇 헤딩 {math.degrees(h):.0f}°")
                    r_f = k + sgn * b
                    if not 0.0 <= r_f <= ext:
                        return fail("h", f"다시 보내면 Shim 이 쓸기 밖 ({r_f:.0f}°, 범위 0~{ext:.0f}°) 까지 돈다, 로봇 헤딩 "
                                         f"{math.degrees(h):.0f}°")
        out["ok"] = True
        return out

    def checks(self, arr, s):
        """후보 경로 검사: 부분 궤적마다 사슬 곡률 부호 최대, 첫 점의 출발 좌표계 횡."""
        back = arr[:, 3] > 0.5
        cut = [0] + [i for i in range(len(back) - 1) if back[i] != back[i + 1]] + [len(back) - 1]
        ch = -1e9
        for k in range(len(cut) - 1):
            p = arr[cut[k]:cut[k + 1] + 1, :2]
            if len(p) >= 3:
                ch = max(ch, M.chain_curvature(p, list(np.arange(0.0, M.arclen(p)[-1], 0.5)), sparse_min=self.sparse_min)[0])
        lat = M.goal_frame(arr[0, :3], (s[0], s[1], math.degrees(s[2])))[1]
        ok = ch <= CHAIN_CURVATURE_MAX and abs(lat) <= FIRST_POINT_LAT_MAX_M
        return {"ok": ok, "chain_signed_max": round(ch, 3), "first_point_lat_m": round(float(lat), 3)}

    def in_arrival_box(self, s, g):
        lon, lat, _ = M.goal_frame(s, (g[0], g[1], math.degrees(g[2])))
        return self.box["lon_min"] <= lon <= self.box["lon_max"] and abs(lat) <= self.box["lat"]

    def lead_of(self, s, g):
        """접근점 거리장에서 로봇 칸의 2D 거리 d [m] 와 떠나는 방향 θ_dir − θ_r [deg]. 못 구하면 (inf, None)."""
        occ, (ox, oy), res = self.grid
        ax, ay = g[0] - APPROACH_M * math.cos(g[2]), g[1] - APPROACH_M * math.sin(g[2])
        gi, si = self.cell(ax, ay), self.cell(s[0], s[1])
        H, W = occ.shape
        if not all(0 <= a < n for a, n in zip(gi + si, (H, W, H, W))):
            return math.inf, None
        cx, cy = ox + (np.arange(W) + 0.5) * res - g[0], oy + (np.arange(H) + 0.5) * res - g[1]
        c, sn = math.cos(g[2]), math.sin(g[2])
        lon, lat = c * cx[None, :] + sn * cy[:, None], np.abs(-sn * cx[None, :] + c * cy[:, None])
        block = (lon >= -TUBE[0]) & (lon <= TUBE[1]) & (lat <= TUBE[0]) & ((lat > TUBE[1]) | (lon > -TUBE[1]))
        dist = distance_field(occ, res, self.half_width, gi, block) + APPROACH_M
        to = leave_direction(dist, res, si, LEAVE_LOOKAHEAD_M)
        if to is None:
            return float(dist[si]), None
        return float(dist[si]), wrap_deg(math.degrees(math.atan2(oy + (to[0] + 0.5) * res - s[1], ox + (to[1] + 0.5) * res - s[0]))
                                         - math.degrees(s[2]))

    def plan(self, s, g, allow_rotation=True):
        """s, g = (x, y, yaw rad). 반환 {ok, rotate_deg, arr, length_m, J0, J, plan_s, base, candidates, forbid, d2d_m, lead_deg}.
        P0 (회전 없음) 은 보통 먼저 계획한다. 2D 최단 경로가 로봇 뒤로 떠나면 (|θ_dir − θ_r| ≥ 90°) 후보를 먼저 보고, 2D 로
        본 값에 가까운 후보 (J* ≤ d + λ|Δθ*| + 3 m) 가 있으면 P0 를 계산하지 않는다 (P0 는 그런 출발에서 긴 고리라 수 초 걸린다)."""
        t0 = time.perf_counter()
        out = {"candidates": [], "forbid": None, "J0": None, "d2d_m": None, "lead_deg": None}
        if not allow_rotation:
            out["forbid"] = "start_rotation false"
        elif self.in_arrival_box(s, g):
            out["forbid"] = "출발이 goal 도착 판정 상자 안"
        d2d, lead = math.inf, None
        if out["forbid"] is None:
            d2d, lead = self.lead_of(s, g)
            out.update({"d2d_m": round(d2d, 3) if math.isfinite(d2d) else None,
                        "lead_deg": round(lead, 1) if lead is not None else None})
            if lead is None:
                out["forbid"] = "2D 거리장에서 떠나는 방향 없음"
        lb0 = d2d / GRID_RATIO - LB_SLACK_M if math.isfinite(d2d) else 0.0
        st = {"base": None, "j0": math.inf}
        best = {"J": math.inf}
        tried = set()

        def run_base():
            if out["forbid"] is None and not self.escapes(*s):  # 회전이 되면 벽을 보고 선 P0 는 A* 없이 실패로 둔다 (A* 는 5 s 뒤 실패)
                b = {"ok": False, "error": "앞으로 나갈 호 없음", "plan_s": 0.0}
            else:
                b = self.astar_plan(s, g)
            st.update(base=b, j0=b["length_m"] if b["ok"] else math.inf)
            out["base"] = {k: b[k] for k in ("ok", "error", "plan_s")} | ({"length_m": round(b["length_m"], 3)} if b["ok"] else {})
            out["J0"] = round(b["length_m"], 3) if b["ok"] else None

        def consider(dth):
            dth = wrap_deg(dth)
            key = round(dth, 6)
            if abs(dth) < MIN_ROTATION_DEG or key in tried:
                return
            tried.add(key)
            rec = {"dtheta_deg": round(dth, 1)}
            out["candidates"].append(rec)
            bound = min(st["j0"] - HYSTERESIS_M, best["J"])
            lb = lb0 + LAMBDA_M_PER_RAD * math.radians(abs(dth))
            if lb >= bound:
                rec["skip"] = f"하한 {lb:.2f} ≥ {bound:.2f}"
                return
            if not self.rotation_clear(s[0], s[1], s[2], dth):
                rec["skip"] = "회전 충돌"
                return
            sk = (s[0], s[1], s[2] + math.radians(dth))
            if not self.escapes(*sk):
                rec["skip"] = "앞으로 나갈 호 없음"
                return
            r = self.astar_plan(sk, g)
            rec["plan_s"] = r["plan_s"]
            if not r["ok"]:
                rec["skip"] = f"계획 실패 ({r['error']})"
                return
            j = r["length_m"] + LAMBDA_M_PER_RAD * math.radians(abs(dth))
            rec.update({"length_m": round(r["length_m"], 3), "J": round(j, 3)})
            if j >= bound:
                rec["skip"] = "더 싸지 않음"
                return
            c = self.checks(r["arr"], sk)
            rec.update({k: c[k] for k in ("chain_signed_max", "first_point_lat_m")})
            if not c["ok"]:
                rec["skip"] = "검사 실패"
                return
            rc = self.rotation_checks(r["arr"], s)
            rec["shim_deg"] = rc["shim_deg"]
            if not rc["ok"]:
                rec["skip"] = f"회전 검사 실패 ({rc['why']})"
                return
            best.update({"J": j, "dth": dth, "r": r})

        behind = out["forbid"] is None and abs(lead) >= BEHIND_LEAD_DEG
        if not behind:
            run_base()
        if out["forbid"] is None:
            grid = [wrap_deg(k * CANDIDATE_STEP_DEG) for k in range(1, int(round(360.0 / CANDIDATE_STEP_DEG)))]
            for d in sorted((d for d in grid if abs(wrap_deg(d - lead)) <= WINDOW_DEG), key=lambda d: (abs(wrap_deg(d - lead)), d)):
                consider(d)
            if "dth" in best:
                b = best["dth"]
                for d in (REFINE_DEG, -REFINE_DEG):
                    consider(b + d)
        if behind and not ("dth" in best and best["J"] <= d2d + LAMBDA_M_PER_RAD * math.radians(abs(best["dth"])) + GOOD_SLACK_M):
            run_base()
        out["base_skipped"] = st["base"] is None
        rotate = "dth" in best and st["j0"] - best["J"] >= HYSTERESIS_M and abs(best["dth"]) >= MIN_ROTATION_DEG
        pick = best["r"] if rotate else st["base"]
        out.update({"ok": bool(pick["ok"]), "rotate_deg": round(best["dth"], 1) if rotate else 0.0,
                    "J": round(best["J"], 3) if rotate else out["J0"], "plan_s": round(time.perf_counter() - t0, 3)})
        if pick["ok"]:
            out["arr"], out["length_m"] = pick["arr"], round(pick["length_m"], 3)
        else:
            out["error"] = pick["error"]
        return out


# ---------------------------------------------------------------- 오프라인 연구 CLI
FLIP_UTURN = ("S-G2", "G2-G3", "G3-G4", "G5-G6", "G6-G1")


def study_cases(spec):
    """B5 구간 (명목 + 흔든 출발), 서쪽 홀 왕복 (G4→S, S→G4), 출발 yaw 를 뒤집은 구간, 옆 출발 ±90°."""
    start = tuple(spec["start"])
    goals = {n: tuple(spec["goals"][n]["pose"]) for n in spec["route"]}
    poses = {"S": start, **goals}
    route = [("S", start)] + [(n, goals[n]) for n in spec["route"]]
    legs = list(zip(route[:-1], route[1:]))
    out = []
    for (na, s), (nb, g) in legs:
        out.append({"kind": "route", "name": f"{na}-{nb}", "start": s, "goal": g, "perturb": [0.0, 0.0, 0.0]})
        if na != "S":
            out += [{"kind": "route", "name": f"{na}-{nb}", "start": M.perturbed(s, *p), "goal": g, "perturb": list(p)}
                    for p in spec["perturbed_starts"]]
    out += [{"kind": "uturn", "name": f"{a}-{b}", "start": poses[a], "goal": poses[b]} for a, b in (("G4", "S"), ("S", "G4"))]
    for (na, s), (nb, g) in legs:
        name = f"{na}-{nb}"
        out.append({"kind": "uturn" if name in FLIP_UTURN else "flip_ctrl", "name": f"{name} 뒤집음",
                    "start": (s[0], s[1], s[2] + 180.0), "goal": g})
    for (na, s), (nb, g) in legs:
        out += [{"kind": "side", "name": f"{na}-{nb} {d:+.0f}", "start": (s[0], s[1], s[2] + d), "goal": g} for d in (90.0, -90.0)]
    return out


def main():
    ap = argparse.ArgumentParser(description="출발 헤딩 후보 A* (nav2 제자리 유턴) 오프라인 연구")
    ap.add_argument("--spec", default=None, help="지도 설계 YAML (기본: 패키지 share 의 config/freespace/hospital_freespace.yaml)")
    ap.add_argument("--out", default=None, help="보고서 JSON (기본: 쓰지 않음)")
    ap.add_argument("--time-limit-ms", type=float, default=None, help="A* time_limit 덮어쓰기 (기본: 설치 값)")
    from rclpy.utilities import remove_ros_args

    args = ap.parse_args(remove_ros_args(sys.argv)[1:])
    from autoware_isaac_interface.drive_test import CELL_HALF_DIAG, Clearance

    spec_path = args.spec or os.path.join(M.share(M.PKG), "config/freespace/hospital_freespace.yaml")
    spec = M.load_spec(spec_path)
    inst = M.installed()
    res, length = spec["costmap"]["resolution"], spec["costmap"]["length"]
    reg = spec["region"]
    src = M.source_masks(spec)
    _, region = M.region_open(src, reg["seed"], reg["reach"], reg.get("exclude_boxes") or ())
    n_cells = int(round(length / res))
    cm = M.coarse_mask(src, region, res, M.lattice_offset(res, n_cells))
    rm = M.rects_metric(cm, M.rectangles(cm["mask"]), spec["inflate"])
    clear = Clearance(spec["occupancy_pcd"])

    def low(x, y, yaw):
        return clear(x, y, 0.0, yaw) - CELL_HALF_DIAG

    sparse = installed_sparse_min()
    ha = HeadingAstar(inst["freespace"], inst["vehicle"], installed_arrival_box(), sparse, args.time_limit_ms, installed_nearest())
    pl = M.Planner(inst, rm, res, n_cells)  # analyze_plan 의 창·간격 검사용 (A* 는 쓰지 않는다)
    recs = []
    for c in study_cases(spec):
        s, g = c["start"], c["goal"]
        sr, gr = (s[0], s[1], math.radians(s[2])), (g[0], g[1], math.radians(g[2]))
        occ, org = M.costmap_grid(rm, s[:2], res, n_cells)
        ha.set_map(M.occupancy_msg(occ, org, res))
        r = ha.plan(sr, gr)
        if r["base_skipped"]:  # 보고용 기준선 (계획 시간에는 넣지 않는다)
            b = ha.astar_plan(sr, gr)
            r["base"] = {k: b[k] for k in ("ok", "error", "plan_s")} | ({"length_m": round(b["length_m"], 3)} if b["ok"] else {})
            r["J0"] = r["base"].get("length_m")
        keys = ("ok", "rotate_deg", "length_m", "J0", "J", "plan_s", "forbid", "error", "d2d_m", "lead_deg", "base", "base_skipped",
                "candidates")
        rec = {**c, "start": [round(v, 4) for v in s], "goal": list(g), **{k: r.get(k) for k in keys}}
        if r["ok"]:
            a, _, _ = M.analyze_plan(pl, r["arr"], s, g, low)
            th = s[2] + r["rotate_deg"]
            n = max(1, int(math.ceil(abs(r["rotate_deg"]) / SWEEP_STEP_DEG)))
            rot = min(low(s[0], s[1], math.radians(s[2] + r["rotate_deg"] * i / n)) for i in range(n + 1))
            chk = ha.checks(r["arr"], (s[0], s[1], math.radians(th)))
            rec.update({"clearance_path_m": a["clearance_lower_bound_m"], "clearance_rotation_m": round(rot, 3),
                        "chain_signed_max": chk["chain_signed_max"], "first_point_lat_m": chk["first_point_lat_m"],
                        "e_plan_lon_m": a["e_plan_lon_m"], "e_plan_lat_m": a["e_plan_lat_m"], "e_plan_yaw_deg": a["e_plan_yaw_deg"],
                        "window_collision_hits": a["window_collision_hits"], "cum_dyaw_deg": round(float(np.degrees(
                            np.abs(np.diff(np.unwrap(r["arr"][:, 2]))).sum())), 1), "path": np.round(r["arr"], 3).tolist()})
        recs.append(rec)
        tried = [x for x in r["candidates"] if "plan_s" in x]
        print(f"[plan_headings] {c['kind']} {c['name']} {c.get('perturb', '')}: 회전 {rec['rotate_deg']}°, 길이 {rec['length_m']} "
              f"(기준 {r['J0']}), {r['plan_s']} s (후보 계획 {len(tried)}개), 간격 {rec.get('clearance_path_m')}/"
              f"{rec.get('clearance_rotation_m')}, 곡률 {rec.get('chain_signed_max')}, 첫 점 횡 {rec.get('first_point_lat_m')}"
              + (f", 금지 {r['forbid']}" if r["forbid"] else "") + ("" if r["ok"] else f", 실패 {r.get('error')}"), flush=True)
    rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2
    rep = {"spec": spec_path, "installed_param_sha256": inst["sha256"], "time_limit_ms": ha.fp["time_limit"],
           "sparse_min_interval_distance": sparse, "arrival_box": ha.box, "max_rss_gb": round(rss_gb, 3), "cases": recs}
    if args.out:
        json.dump(rep, open(args.out, "w"), ensure_ascii=False)
    print(f"[plan_headings] {len(recs)} 경우, 최대 RSS {rss_gb:.2f} GB" + (f" → {args.out}" if args.out else ""), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
