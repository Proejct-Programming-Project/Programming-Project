# Autoware 에 목표를 주고 engage 한 뒤 Isaac 정답 위치로 도착·횡·헤딩 오차를 재는 폐루프 주행 측정 도구
"""Isaac + Autoware 폐루프 주행 측정 (M1 drive_test 의 ROS 2 브리지판).

    ros2 run autoware_isaac_interface drive_test --goal 18.0 -0.75 0
    ros2 run autoware_isaac_interface drive_test --goal 10 -0.75 0 --goal 18 -0.75 0
    ros2 run autoware_isaac_interface drive_test --goals-file ~/Jazzy/Autoware/maps/hospital_lidar/drive_goals.yaml

순서: 측위 초기화를 기다린다 → 구간(goal) 마다 [정지 확인 (STOP, 속도 0 이 1 s) → route 를 지우고 goal 로 다시 정한다 →
autonomous 가능해지면 engage → /api/routing/state 가 ARRIVED 가 될 때까지 /isaac/odom(정답) 을 기록한다].
ARRIVED 면 AD API 가 스스로 STOP 으로 바꾼다 (autoware_default_adapi routing.cpp on_state). 구간이 실패하면 거기서 멈춘다.
- 현 기준 횡 오차 (lateral_error_*): 구간 출발점→goal 직선에서 떨어진 거리, 직선 양 끝 1 m 제외 (M1 과 같은 정의).
  직선 복도 전용이다. 굽은 구간에서는 의미가 없으니 지도 횡 오차 (map_*) 를 본다.
- 지도 횡·헤딩 오차 (--lanelet-map): 차선 지도 중심선 (role=centerline, 없으면 좌우 경계 평균) 기준, 움직이는 동안.
  중심선은 0.5 m 점열이라 기준 자체가 곡선에서 횡 1.5 cm 틀릴 수 있다. 직선·호 접점에 점이 없는 지도 (make_lanelet_map
  이 아닌 지도) 에서는 헤딩 기준이 접점 근처에서 현각의 1/4 (R 2 m·현 0.5 m 에서 3.6°) 까지 틀릴 수 있다.
- 장애물 간격 (--clearance-pcd): 점유 격자 칸 (0<z<1.8) 중심과 로봇 (베이스 상자 + 접은 팔 상자) 사이 최소 거리.
  하한은 칸 반대각선 0.087 m 를 뺀 값이다.
- 사건: route·운전 모드·비상정지(MRM) 상태 변화, planning_validator 무효 항목, route 거절 이유, planning·AD API·측위 경고 (/rosout).
  비상정지·경고·validator 무효 수는 engage 부터 도착 1 s 뒤까지 (주행 중) 만 센다.
- 측위 오차 (loc_metrics): /localization/kinematic_state (제어가 보는 추정) 와 NDT 원 출력 (수렴했을 때만 나온다) 을
  같은 시각 정답과 비교해 정답 몸체 좌표의 종·횡·yaw 오차 (추정 − 정답) 를 낸다 (loc_*, ndt_pose_*). 주행 구간 중
  loc_metrics 정지 기준 (0.005 m/s·0.005 rad/s) 밖일 때만 잰다 (제자리 회전 포함, 지도 오차의 MOVING_SPEED 와 다르다).
  측위 모드는 NDT pose 발행자 유무로 정한다. 초기 정합 오차는 INITIALIZED 1 s 뒤에 잰다. NDT 모드에서는 kinematic_state
  발행자가 EKF 쪽 하나가 아니거나 초기 정합이 INIT_LIMIT 를 넘으면 주행하지 않는다 (정답 중계 섞임, yaw 뒤집힘 등).
  정답 모드에서는 측위 오차가 0 이어야 한다 (점검용). 측위 노드 경고는 rosout_warnings_localization 로 따로 센다.
- 정차 분해: 도착 뒤 STOP_SEARCH_S 안에 정답이 1 s 정지한 창의 평균으로 e_total = 정답 − goal, e_ctrl = 추정 − goal,
  e_loc = 정답 − 추정 (goal 좌표계 종·횡·yaw) 을 낸다 (e_loc 는 측위 오차와 부호가 반대다).
- 좁은 통로 (drive_goals.yaml 에 narrow_passages 가 있을 때만): 정답 위치가 그 상자 안이고 움직일 때 (loc_* 와 같은 표본) 의
  kinematic_state 횡 오차 p95·p99·최대·표본 수를 구간·합계 loc_narrow_* 로 낸다 (loc_metrics.narrow_keys). 없으면 키가 없다.
- freespace 모드 (drive_goals.yaml 의 planner: freespace, make_freespace_map 이 만든다): route 를 /api/routing/set_route 로
  준다 (segments = 더미 lanelet 하나, allow_goal_modification false). set_route 전에 costmap 창 조건과 출발 자세의
  parking_lot 엄격 포함을 보고, SET 뒤 시나리오 Parking (5 s) 과 계획 경로 (30 s, 'Can't find goal' 이면 바로 실패) 를
  기다려 engage 한다. 계획 경로는 SET 뒤에 계획한 것 (header.stamp) 만 받는다. is_completed 는 ARRIVED 뒤 2 s (sim) 안에
  받아야 참이고, is_completed 뒤 3 s (sim) 안에 ARRIVED 가 없으면 '도착 판정 밖 정지' 로 실패한다.
  횡·헤딩 오차 기준은 그때 유효한 계획 경로 (A* 점열, plan_*) 이고 map_* 는 None 이다. 정차 e_ctrl 을 e_plan (계획 끝점
  − goal) + e_track (추정 정차 − 계획 끝점) 으로 나누고, 계획 바뀜 (재계획)·궤적 공백·is_completed·시나리오를 기록해
  plan.csv 를 더 낸다. planner 키가 없으면 (차선 모드) 이 구독·키·파일을 만들지 않는다.
- nav2 모드 (런치 controller:=nav2, isaac_interface 가 /isaac/cmd_source 를 낼 때만): engage 뒤 AUTONOMOUS 로 기록하는 동안
  (route ARRIVED 전) 의 명령 출처 (/isaac/cmd_source), Nav2 명령 (/nav2/cmd_vel 수·간격, 목표가 도는 동안), FollowPath 사건
  (/nav2/bridge_event), 몸체 명령 (/isaac/cmd_vel) 의 ωz·선가속 최대, 정답 궤적의 출발·끝 제자리 회전 (위치 0.05 m 안 yaw 변화),
  ARRIVED 때 회전 중인지를 구간·합계 키로 더한다 (controller = nav2). 아니면 이 키를 만들지 않는다.
  nav2 모드면 기록 중 /isaac/cmd_vel 을 받을 때마다 cmd.csv 에 한 줄을 쓴다. t (최근 odom sim 시각), source (명령 출처),
  nav2_vx·nav2_wz (최근 /nav2/cmd_vel), cmd_vx·cmd_wz (몸체 명령), ref_v (최근 /planning/trajectory 에서 정답 위치에 가장
  가까운 점의 속도) 다. 아직 받지 못한 값은 빈칸이다.
결과는 trajectory.csv, legs.csv, events.csv, localization.csv, ndt.csv, stops.csv, summary.json, preview.png (nav2 모드면 cmd.csv)
로 남긴다.
summary 의 기존 키는 구간이 하나면 그 구간 값이고, 여럿이면 전체 집계다. 도착은 모두, 최대 키 (*_max, final_distance_m,
final_heading_error_deg) 는 구간 최대, 평균·RMS 키는 모든 구간 표본 합산, 시간은 합이다. 구간마다 판정할 때는 legs 를 쓴다.
"""
import argparse
import csv
import json
import math
import os
import time

import numpy as np
import rclpy
import yaml
from autoware_adapi_v1_msgs.msg import (LocalizationInitializationState, MrmState, OperationModeState, RoutePrimitive,
                                        RouteSegment, RouteState)
from autoware_adapi_v1_msgs.srv import ChangeOperationMode, ClearRoute, SetRoute, SetRoutePoints
from autoware_control_msgs.msg import Control
from autoware_internal_debug_msgs.msg import Float32Stamped, Int32Stamped
from autoware_internal_planning_msgs.msg import Scenario
from autoware_planning_msgs.msg import Trajectory
from autoware_planning_validator.msg import PlanningValidatorStatus
from geometry_msgs.msg import PoseArray, PoseWithCovarianceStamped, Twist, TwistStamped
from nav_msgs.msg import Odometry
from rcl_interfaces.msg import Log
from rclpy.executors import ExternalShutdownException
from rclpy.qos import DurabilityPolicy, QoSProfile
from scipy.spatial import cKDTree
from std_msgs.msg import Bool, String

from autoware_isaac_interface import loc_metrics as lm
from autoware_isaac_interface.make_lanelet_map import OCC_OBSTACLE_Z, polylen, read_osm, resample
from autoware_isaac_interface.pcd_io import read_pcd

# 로봇 상자 (base_link 기준 x0, x1, y0, y1, z0, z1 [m]). 베이스는 vehicle_info 외형과 베이스 높이 0.28,
# 팔은 manual_control --arm-pose stow 의 [arm] 실측 (x -0.077~0.405, |y| 0.13, z 0.280~0.969)
ROBOT_BOXES = ((-0.48, 0.48, -0.3965, 0.3965, 0.0, 0.28), (-0.08, 0.41, -0.13, 0.13, 0.28, 0.97))
CELL_HALF_DIAG = 0.05 * math.sqrt(3.0)  # 점유 격자 0.1 m 칸 중심에서 꼭짓점까지
MOVING_SPEED = 0.02  # [m/s] 지도 오차는 이보다 빠를 때만 잰다 (정지 중 같은 점이 평균을 끌지 않게)
STRAIGHT_CURVATURE = 0.05  # [1/m] 이보다 덜 휘는 중심선 선분을 직선으로 본다
STRAIGHT_TOL = math.radians(0.1)  # 이웃 두 선분 방향 차가 이보다 작으면 직선 (지도 좌표 0.1 mm 반올림 오차의 10 배)
WATCH_LOGGERS = ("mission_planning", "planning_validator", "ad_api", "adapi", "operation_mode", "mrm", "emergency")
LOC_LOGGERS = ("ndt_scan_matcher", "ekf_localizer", "pose_initializer", "localization_error_monitor", "gyro_odometer")  # 따로 센다
NDT = "/localization/pose_estimator"
NDT_DEBUG = (("nvtl", Float32Stamped, "nearest_voxel_transformation_likelihood"), ("tp", Float32Stamped, "transform_probability"),
             ("exe_ms", Float32Stamped, "exe_time_ms"), ("itr_dist", Float32Stamped, "initial_to_result_distance"),
             ("iter", Int32Stamped, "iteration_num"))
INIT_LIMIT = (0.1, 2.0)  # NDT 모드 초기 정합 오차 한도 [m, deg]. 넘으면 주행하지 않는다
APPROACH_M = 2.0  # 정차 전 접근 구간 [m] (goal 까지 정답 거리)
STOP_SEARCH_S = 5.0  # 도착 뒤 정차 분해의 정지 창을 찾는 시간 [sim s]
VALIDATOR_FIELDS = [f for f in PlanningValidatorStatus.get_fields_and_field_types() if f.startswith("is_valid_")]
MODE = {0: "UNKNOWN", 1: "STOP", 2: "AUTONOMOUS", 3: "LOCAL", 4: "REMOTE"}
ROUTE = {0: "UNKNOWN", 1: "UNSET", 2: "SET", 3: "ARRIVED", 4: "CHANGING"}
MRM = {0: "UNKNOWN", 1: "NORMAL", 2: "MRM_OPERATING", 3: "MRM_SUCCEEDED", 4: "MRM_FAILED"}
MRM_BEHAVIOR = {0: "UNKNOWN", 1: "NONE", 2: "EMERGENCY_STOP", 3: "COMFORTABLE_STOP", 4: "PULL_OVER"}
LEG_COLUMNS = ["name", "goal", "arrived", "failed", "final_distance_m", "final_heading_error_deg",
               "map_lateral_error_max_m", "map_lateral_error_rms_m", "map_lateral_error_rms_straight_m",
               "map_heading_error_max_deg", "clearance_min_m", "clearance_lower_bound_m", "mrm_count",
               "validator_invalid_count", "validator_max_curvature", "rosout_warnings", "path_length_m",
               "sim_time_motion_to_end_s", "wall_time_s", "loc_lateral_error_max_m", "loc_longitudinal_error_max_m",
               "loc_yaw_error_max_deg", "stop_e_total_lon_m", "stop_e_total_lat_m", "stop_e_loc_lon_m", "stop_e_loc_lat_m"]
# freespace 모드 (planner: freespace) 전용
FS = "/planning/scenario_planning/parking"
FS_EXTENT = math.hypot(ROBOT_BOXES[0][1] + 0.2, ROBOT_BOXES[0][3] + 0.2)  # 외형 + 여유 0.4 의 꼭짓점 반경 0.905 m (drive_goals 에 값이 없을 때)
FS_GOAL_TOL = 0.6  # [m] 끝점이 goal 에서 이 안인 경로만 그 구간 계획으로 본다 (A* goal 범위 종 ±0.5·횡 ±0.25 의 대각선 0.56)
FS_PLAN_EXTEND = 1.0  # [m] 횡 오차 기준선으로 쓸 때 계획 경로 양 끝을 늘리는 길이 (차선 정차 지나침 약 0.12 m)
FS_START_SKIP = 3.0  # [m] B5′ 직선 RMS 는 출발 뒤 이 주행 거리부터 잰다 (backward A* 는 출발 쪽 goal 창 때문에 첫 2~3 m 에 과도가 있다)
FS_PLAN_STAMP_SLACK = 0.05  # [sim s] 계획 시각 (header.stamp) 이 SET 직전 odom 시각보다 이만큼 넘게 이르면 앞 route 경로로 본다
FS_SCENARIO_WAIT, FS_PLAN_WAIT = 5.0, 30.0  # [wall s] SET 뒤 Parking, 계획 수신
FS_COMPLETED_WAIT = 2.0  # [sim s] ARRIVED 뒤 이 안에 받은 is_completed 만 완료로 본다
FS_SCENARIO_SETTLE = 0.3  # [sim s] SET 을 보고 이만큼 뒤에 받은 시나리오만 본다 (새 route 를 반영하기 전 10 Hz 값 배제)
FS_STOPPED_OUTSIDE = 3.0  # [sim s] is_completed 뒤 이만큼 ARRIVED 가 없으면 도착 판정 밖 정지
FS_GAP = 0.5  # [s] 이보다 긴 /planning/trajectory 공백을 센다
FS_NOTES = ("Can't find goal", "Course out", "Waiting for the vehicle to stop")  # freespace_planner INFO 가운데 세는 것
FS_PLANNERS = ("freespace_planner", "yaw_first_planner", "omni_planner")  # 계획 노드 로거 이름 (런치 yaw_first:=true 면 yaw_first_planner, planner:=omni 면 omni_planner, 같은 문구)
FS_WARN_LOGGERS = ("costmap_generator", "scenario_selector")  # WARN 이상만 센다
# nav2 모드 (controller:=nav2) 전용
NAV2_INPLACE_V = 0.03  # [m/s] 이보다 느린 몸체 명령을 제자리로 본다 (중재기와 같다)
NAV2_ROT_MOVE_M = 0.05  # [m] 출발·끝 제자리 회전: 정답 위치가 출발·끝 자리에서 이 안일 때의 yaw 변화
NAV2_ROTATING_WZ = 0.05  # [rad/s] ARRIVED 때 정답 |ωz| 가 이보다 크면 회전 중
NAV2_ACC_WINDOW_S = 0.1  # [sim s] 선가속은 이 이상 떨어진 명령 둘로 잰다 (odom 시각 양자화)
NAV2_LEG_COLUMNS = ["cmd_sources", "cmd_source_sequence", "cmd_source_switches", "nav2_cmd_count", "nav2_cmd_rate_hz", "nav2_gap_max_s",
                    "followpath_sent", "followpath_succeeded", "followpath_failed", "followpath_canceled", "wz_inplace_max",
                    "wz_drive_max", "lin_acc_max", "start_rotation_deg", "start_rotation_s", "final_rotation_deg",
                    "arrived_while_rotating", "engage_pause_s", "pauses_after_nav2", "start_rotation_signed_deg"]
CMD_COLUMNS = ["t", "source", "nav2_vx", "nav2_wz", "cmd_vx", "cmd_wz", "ref_v"]  # cmd.csv (nav2 모드)
MAP_KEYS = ("map_lateral_error_max_m", "map_lateral_error_rms_m", "map_lateral_error_rms_straight_m", "map_heading_error_max_deg")
FS_LEG_COLUMNS = ["scenario_at_engage", "plan_wait_s", "plan_failures", "plans_count", "replans_after_engage", "is_completed",
                  "completed_minus_arrived_s", "trajectory_gap_max_s", "trajectory_gaps_over_0p5s", "plan_lateral_error_max_m",
                  "plan_lateral_error_rms_m", "plan_lateral_error_p95_m", "plan_lateral_error_rms_straight_m",
                  "plan_lateral_error_max_after_start_m", "plan_lateral_error_rms_straight_after_start_m",
                  "plan_heading_error_max_deg", "planned_length_m", "direction_switches", "partials", "partial_len_min_m",
                  "e_plan_lon_m", "e_plan_lat_m", "e_plan_yaw_deg", "e_track_lon_m", "e_track_lat_m", "e_track_yaw_deg",
                  "decomposition_residual_m", "rosout_warnings_freespace", "auto_available_s", "plan_rotation_deg"]


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def sec_of(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class Centerline:
    """차선 지도 중심선. 위치를 진행 방향이 맞는 가장 가까운 중심선 선분에 투영해 횡·헤딩 오차를 낸다."""

    def __init__(self, osm_path, step=0.25):
        _, nodes, ways, rels, _ = read_osm(osm_path)
        xy = {k: (float(t["local_x"]), float(t["local_y"])) for k, t in nodes.items() if "local_x" in t}

        def line(wid):
            return np.array([xy[n] for n in ways[wid]["nd"]])

        lines, self.polys = [], []
        for r in rels:
            m = r["members"]
            if r["tags"].get("type") != "lanelet":
                continue
            left, right = line(m["left"]), line(m["right"])
            if "centerline" in m:
                c = line(m["centerline"])
            else:
                n = max(1, math.ceil(max(polylen(left), polylen(right)) / step))
                c = (resample(left, n) + resample(right, n)) / 2.0
            lines.append(c)
            self.polys.append(np.vstack([left, right[::-1]]))
        # 점의 접선은 앞뒤 선분 방향의 평균이다. 다만 한쪽 두 선분이 같은 방향(직선)이면 그 방향을 쓴다
        # (직선과 호가 만나는 점에서 평균은 호 현각의 1/4 만큼 틀린다, R 2 m·현 0.5 m 에서 3.6°).
        # lanelet 이음매에서는 이웃 lanelet 의 선분 두 개를 이어 붙여 본다
        key = lambda p: (round(float(p[0]), 3), round(float(p[1]), 3))
        heads = {key(c[0]): np.diff(c[:3], axis=0) for c in lines}
        tails = {key(c[-1]): np.diff(c[-3:], axis=0) for c in lines}
        a, b, ta, tb = [], [], [], []
        for c in lines:
            before = tails.get(key(c[0]), np.zeros((0, 2)))
            v = np.vstack([before, np.diff(c, axis=0), heads.get(key(c[-1]), np.zeros((0, 2)))])
            ang = np.arctan2(v[:, 1], v[:, 0])
            tan = []
            for j in range(len(c)):  # 점 j 의 앞 선분 p, 뒤 선분 n (ang 인덱스)
                p, n = len(before) + j - 1, len(before) + j
                if p >= 1 and abs(wrap(ang[p] - ang[p - 1])) < STRAIGHT_TOL:
                    tan.append(ang[p])
                elif n + 1 < len(ang) and abs(wrap(ang[n + 1] - ang[n])) < STRAIGHT_TOL:
                    tan.append(ang[n])
                elif 0 <= p and n < len(ang):
                    tan.append(ang[p] + wrap(ang[n] - ang[p]) / 2.0)
                else:
                    tan.append(ang[p] if p >= 0 else ang[n])
            a.append(c[:-1])
            b.append(c[1:])
            ta.append(np.array(tan[:-1]))
            tb.append(np.array(tan[1:]))
        self.lines = lines
        self.a, self.b = np.vstack(a), np.vstack(b)
        self.ta, self.tb = np.concatenate(ta), np.concatenate(tb)
        self.dir = np.arctan2(self.b[:, 1] - self.a[:, 1], self.b[:, 0] - self.a[:, 0])
        self.straight = np.abs(wrap(self.tb - self.ta)) / np.linalg.norm(self.b - self.a, axis=1) < STRAIGHT_CURVATURE

    def errors(self, x, y, yaw):
        """위치·방향 배열 → 부호 있는 횡 오차 [m, 왼쪽 +], 헤딩 오차 [rad], 직선 선분 위 여부."""
        ab = self.b - self.a
        l2 = (ab * ab).sum(1)
        lat, head, straight = [], [], []
        for s in range(0, len(x), 1000):
            q = np.column_stack([x[s:s + 1000], y[s:s + 1000]])
            th = yaw[s:s + 1000]
            w = q[:, None, :] - self.a[None]
            t = np.clip((w * ab[None]).sum(-1) / l2[None], 0.0, 1.0)
            d = np.linalg.norm(w - t[..., None] * ab[None], axis=-1)
            d[np.cos(th[:, None] - self.dir[None]) < 0.0] = np.inf  # 반대 방향 차선은 빼기
            k = d.argmin(1)
            r = np.arange(len(q))
            cross = ab[k, 0] * w[r, k, 1] - ab[k, 1] * w[r, k, 0]
            lat.append(np.where(cross >= 0.0, 1.0, -1.0) * d[r, k])
            head.append(wrap(th - (self.ta[k] + t[r, k] * wrap(self.tb[k] - self.ta[k]))))
            straight.append(self.straight[k])
        return np.concatenate(lat), np.concatenate(head), np.concatenate(straight)


class Clearance:
    """점유 격자 장애물 칸 중심과 로봇 상자들 사이 최소 3차원 거리 (reach 보다 멀면 reach)."""

    def __init__(self, pcd_path, reach=1.0):
        o = read_pcd(pcd_path)
        sel = (o["z"] > OCC_OBSTACLE_Z[0]) & (o["z"] < OCC_OBSTACLE_Z[1])
        self.pts = np.column_stack([o["x"][sel], o["y"][sel], o["z"][sel]]).astype(float)
        self.tree = cKDTree(self.pts[:, :2])
        self.reach = reach
        self.radius = max(math.hypot(max(-b[0], b[1]), max(-b[2], b[3])) for b in ROBOT_BOXES) + reach

    def __call__(self, x, y, z, yaw):
        idx = self.tree.query_ball_point((x, y), self.radius)
        if not idx:
            return self.reach
        q = self.pts[idx]
        c, s = math.cos(yaw), math.sin(yaw)
        dx, dy = q[:, 0] - x, q[:, 1] - y
        local = (c * dx + s * dy, -s * dx + c * dy, q[:, 2] - z)
        best = self.reach
        for box in ROBOT_BOXES:
            e = [np.maximum(np.maximum(lo - v, v - hi), 0.0) for v, lo, hi in zip(local, box[0::2], box[1::2])]
            best = min(best, float(np.sqrt(e[0] ** 2 + e[1] ** 2 + e[2] ** 2).min()))
        return best


class PlanPath(Centerline):
    """freespace 계획 경로 (A* 점열 x, y, yaw) 를 Centerline.errors 의 기준선으로 쓴다.
    접선은 계획 자세 yaw 를 선분 위에서 보간한 것이다. 후진 선분은 끝점을 바꿔 차량 앞 방향으로 두어 '방향 맞는 선분' 과
    횡 오차 부호 (차량 왼쪽 +) 를 맞춘다. 양 끝은 그 자세의 진행 방향으로 FS_PLAN_EXTEND 만큼 늘린다 (정차 때 끝점을
    지나친 거리를 횡 오차로 세지 않게). A* 점은 호 0.5 m 간격이라 최소 회전 반경 (1.1 m) 호에서는 현 기준 자체가 횡
    2.8 cm 까지 틀릴 수 있다."""

    def __init__(self, poses):
        p = np.asarray(poses, float)
        back = plan_back(p)
        move = lambda q, ahead: q + [ahead * FS_PLAN_EXTEND * math.cos(q[2]), ahead * FS_PLAN_EXTEND * math.sin(q[2]), 0.0]
        p = np.vstack([move(p[0], 1.0 if back[0] else -1.0), p, move(p[-1], -1.0 if back[-1] else 1.0)])
        a, b, ta, tb = p[:-1, :2], p[1:, :2], p[:-1, 2], p[1:, 2]
        back = plan_back(p)[1:]  # 선분마다
        keep = np.linalg.norm(b - a, axis=1) > 1e-9
        self.a, self.b = np.where(back[:, None], b, a)[keep], np.where(back[:, None], a, b)[keep]
        self.ta, self.tb = np.where(back, tb, ta)[keep], np.where(back, ta, tb)[keep]
        self.dir = np.arctan2(self.b[:, 1] - self.a[:, 1], self.b[:, 0] - self.a[:, 0])
        self.straight = np.abs(wrap(self.tb - self.ta)) / np.linalg.norm(self.b - self.a, axis=1) < STRAIGHT_CURVATURE


def plan_back(poses):
    """점마다 그 점으로 들어오는 이동이 후진인지 (첫 점은 첫 이동). PoseArray 에 is_back 이 없어 자세 yaw 와 이동 방향으로 정한다.
    길이 0 선분 (같은 점 반복) 은 방향이 없어 앞 선분 (첫 선분이면 뒤 선분) 의 판정을 잇는다."""
    if len(poses) < 2:
        return np.zeros(len(poses), bool)
    d = np.diff(poses[:, :2], axis=0)
    seg = np.cos(np.arctan2(d[:, 1], d[:, 0]) - poses[:-1, 2]) < 0.0
    moved = np.flatnonzero(np.hypot(d[:, 0], d[:, 1]) > 1e-6)
    if len(moved):
        seg = seg[moved[np.maximum(np.searchsorted(moved, np.arange(len(seg)), side="right") - 1, 0)]]
    return np.concatenate([seg[:1], seg])


def plan_shape(poses):
    """계획 경로 길이, 방향 전환 수, 부분 궤적 (전진·후진이 바뀌는 곳에서 나눈 조각) 수와 가장 짧은 조각 길이."""
    back = plan_back(poses)
    cut = [0] + [i for i in range(len(back) - 1) if back[i] != back[i + 1]] + [len(back) - 1]
    lengths = [polylen(poses[a:b + 1, :2]) for a, b in zip(cut[:-1], cut[1:])]
    return {"planned_length_m": polylen(poses[:, :2]), "direction_switches": len(cut) - 2, "partials": len(lengths),
            "partial_len_min_m": min(lengths)}


def parking_lots(osm_path):
    """lanelet2 OSM 의 parking_lot (make_freespace_map 이 쓰는 축 정렬 직사각형) → [[x0, x1, y0, y1], ...]."""
    _, nodes, ways, _, _ = read_osm(osm_path)
    xy = {k: (float(t["local_x"]), float(t["local_y"])) for k, t in nodes.items() if "local_x" in t}
    rects = []
    for wid, w in ways.items():
        if w["tags"].get("type") != "parking_lot":
            continue
        p = np.array([xy[n] for n in w["nd"]])
        if len(p) != 4 or len(set(p[:, 0])) != 2 or len(set(p[:, 1])) != 2:
            raise SystemExit(f"parking_lot way {wid} 가 축 정렬 직사각형이 아니다 ({osm_path})")
        rects.append([p[:, 0].min(), p[:, 0].max(), p[:, 1].min(), p[:, 1].max()])
    return np.array(rects).reshape(-1, 4)


class DriveTest:
    def __init__(self, node):
        self.node = node
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.st = {"init": None, "op": None, "route": None, "mrm": None}
        self.traj, self.zs, self.legs_of = [], [], []  # (t, x, y, yaw, vx, vy, wz), base_link z, 구간 번호
        self.recording = False
        self.leg = -1
        self.cur_leg = None
        self.n_ctrl = 0
        self.wall0 = time.monotonic()
        self.events = []  # (t_sim, wall_s, 구간, 출처, 내용)
        self.avail = []  # (t_sim, is_autonomous_mode_available) 바뀔 때마다
        self.mrm_count, self.warn_count, self.loc_warn_count, self.validator = {}, {}, {}, {}  # 구간별
        self.warn_seen = set()
        self.last_bad = []
        self.last_odom = None
        self.last_z = None
        self.gt_all, self.gt_z = [], []  # 세션 전체 정답 (traj 와 같은 열) 과 z. 측위 오차·정차 창은 기록 범위 밖도 본다
        self.est, self.ndt = [], []  # kinematic_state·NDT pose (t, x, y, yaw, z)
        self.ndt_dbg = {}  # NDT 스캔 stamp [ns] → {nvtl, tp, exe_ms, itr_dist, iter, pose}
        self.t_arrived = None
        self.fs = None  # freespace 모드면 main 이 Freespace 를 붙인다
        self.nav2 = None  # nav2 모드면 main 이 Nav2Watch 를 붙인다
        node.create_subscription(LocalizationInitializationState, "/api/localization/initialization_state",
                                 lambda m: self.st.__setitem__("init", m.state), latched)
        node.create_subscription(OperationModeState, "/api/operation_mode/state", self.on_op, latched)
        node.create_subscription(RouteState, "/api/routing/state", self.on_route, latched)
        node.create_subscription(MrmState, "/api/fail_safe/mrm_state", self.on_mrm, latched)
        node.create_subscription(PlanningValidatorStatus, "/planning/planning_validator/validation_status",
                                 self.on_validator, 10)
        node.create_subscription(Log, "/rosout", self.on_log, QoSProfile(depth=200))
        node.create_subscription(Odometry, "/isaac/odom", self.on_odom, 10)
        node.create_subscription(Control, "/control/command/control_cmd", self.on_ctrl, 10)
        node.create_subscription(Odometry, "/localization/kinematic_state", self.on_kin, 10)
        node.create_subscription(PoseWithCovarianceStamped, f"{NDT}/pose_with_covariance", self.on_ndt_pose, 10)
        for key, typ, topic in NDT_DEBUG:
            node.create_subscription(typ, f"{NDT}/{topic}", lambda m, k=key: self.on_ndt_debug(k, m), 10)

    def event(self, source, detail, echo=True):
        t = self.last_odom[0] if self.last_odom else None
        self.events.append((t, round(time.monotonic() - self.wall0, 3), self.leg, source, detail))
        if echo:
            print(f"[drive_test] 사건 {source}: {detail}", flush=True)

    def on_odom(self, m):
        p, tw = m.pose.pose, m.twist.twist
        row = (sec_of(m.header.stamp), p.position.x, p.position.y, yaw_of(p.orientation), tw.linear.x, tw.linear.y, tw.angular.z)
        self.last_odom = row
        self.gt_all.append(row)
        self.gt_z.append(p.position.z)
        if self.recording:
            self.traj.append(row)
            self.zs.append(p.position.z)
            self.legs_of.append(self.leg)

    def on_ctrl(self, _):
        if self.recording:
            self.n_ctrl += 1

    def on_kin(self, m):
        p = m.pose.pose
        self.est.append((sec_of(m.header.stamp), p.position.x, p.position.y, yaw_of(p.orientation), p.position.z))

    def on_ndt_pose(self, m):
        p = m.pose.pose
        self.ndt.append((sec_of(m.header.stamp), p.position.x, p.position.y, yaw_of(p.orientation), p.position.z))
        self.ndt_dbg.setdefault(m.header.stamp.sec * 10 ** 9 + m.header.stamp.nanosec, {})["pose"] = True

    def on_ndt_debug(self, key, m):
        self.ndt_dbg.setdefault(m.stamp.sec * 10 ** 9 + m.stamp.nanosec, {})[key] = float(m.data)

    def init_error(self):
        """INITIALIZED 직후 추정 (kinematic_state) 과 같은 시각 정답의 차. 비교할 표본이 없으면 None."""
        recent = self.est[-50:]
        c = lm.compare(lm.Truth(self.gt_all), recent)  # 마지막 추정은 정답 기록보다 늦을 수 있다
        if not len(c["t"]):
            return None
        t = c["t"][-1]
        z = next(e[4] for e in reversed(recent) if e[0] == t)  # xy·yaw 와 같은 표본의 z
        gt = self.gt_all[-600:]
        z_truth = float(np.interp(t, [r[0] for r in gt], self.gt_z[-600:]))
        return {"xy_m": float(c["dist"][-1]), "lon_m": float(c["lon"][-1]), "lat_m": float(c["lat"][-1]),
                "yaw_deg": float(np.degrees(c["dyaw"][-1])), "z_m": float(z - z_truth)}

    def on_op(self, m):
        prev, self.st["op"] = self.st["op"], m
        if prev is None or prev.is_autonomous_mode_available != m.is_autonomous_mode_available:
            self.avail.append((self.last_odom[0] if self.last_odom else None, m.is_autonomous_mode_available))
        if prev is None or (prev.mode, prev.is_autoware_control_enabled, prev.is_in_transition) != (
                m.mode, m.is_autoware_control_enabled, m.is_in_transition):
            self.event("operation_mode", f"{MODE.get(m.mode, m.mode)} autoware_control={m.is_autoware_control_enabled}"
                       f" transition={m.is_in_transition}")

    def on_route(self, m):
        prev, self.st["route"] = self.st["route"], m.state
        if prev != m.state:
            self.event("route", ROUTE.get(m.state, m.state))
            if m.state == RouteState.ARRIVED and self.last_odom:
                self.t_arrived = self.last_odom[0]

    def on_mrm(self, m):
        prev, self.st["mrm"] = self.st["mrm"], m
        if prev is None or (prev.state, prev.behavior) != (m.state, m.behavior):
            self.event("mrm", f"{MRM.get(m.state, m.state)} behavior={MRM_BEHAVIOR.get(m.behavior, m.behavior)}")
            # Autoware 가 켜질 때 mrm_handler 가 잠깐 내는 EMERGENCY_STOP 은 사건으로만 남기고 주행 중만 센다
            if self.recording and prev is not None and prev.state == MrmState.NORMAL and m.state != MrmState.NORMAL:
                self.mrm_count[self.leg] = self.mrm_count.get(self.leg, 0) + 1

    def on_validator(self, m):
        # validator 는 자율 주행이 아닐 때 상태를 모두 정상으로 덮으므로 engage 뒤 AUTONOMOUS 동안만 본다
        op = self.st["op"]
        if not self.recording or op is None or op.mode != OperationModeState.AUTONOMOUS:
            return
        v = self.validator.setdefault(self.leg, {"invalid": 0, "fields": set(), "max_curvature": 0.0})
        v["max_curvature"] = max(v["max_curvature"], m.max_curvature)
        bad = [f[len("is_valid_"):] for f in VALIDATOR_FIELDS if not getattr(m, f)]
        if bad:
            v["invalid"] += 1
            v["fields"].update(bad)
        if bad != self.last_bad:
            self.event("validator", ("무효 " + ",".join(bad) if bad else "모두 정상") + f" max_curvature={m.max_curvature:.3f}",
                       echo=False)
            self.last_bad = bad

    def on_log(self, m):
        if self.fs:
            self.fs.on_log(m)
        localization = any(w in m.name for w in LOC_LOGGERS)
        if m.level < Log.WARN or not (localization or any(w in m.name for w in WATCH_LOGGERS)):
            return
        if self.recording:  # 측위 경고는 rosout_warnings (기존 키) 와 따로 센다 (NDT 점수 WARN 이 섞이면 예전 값과 못 비교한다)
            count = self.loc_warn_count if localization else self.warn_count
            count[self.leg] = count.get(self.leg, 0) + 1
        if (m.name, m.msg) not in self.warn_seen:  # 같은 경고는 처음 한 번만 사건으로 남긴다
            self.warn_seen.add((m.name, m.msg))
            self.event("rosout", f"{'WARN' if m.level < Log.ERROR else 'ERROR'} {m.name}: {m.msg}", echo=False)

    def spin_until(self, cond, timeout):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            rclpy.spin_once(self.node, timeout_sec=0.05)
            if cond():
                return True
        return False

    def call(self, srv_type, name, req, timeout=20.0, check=True):
        cli = self.node.create_client(srv_type, name)
        if not cli.wait_for_service(timeout_sec=timeout):
            raise RuntimeError(f"service {name} 없음")
        fut = cli.call_async(req)
        self.spin_until(fut.done, timeout)
        res = fut.result()
        if check and (res is None or not res.status.success):
            raise RuntimeError(f"{name} 실패: {res.status.message if res else 'timeout'}")
        return res

    def wait_still(self, hold, timeout):
        """속도·각속도 0.01 미만이 hold 초 이어질 때까지 기다린다."""
        since = [None]

        def still():
            r = self.last_odom
            if r is None or math.hypot(r[4], r[5]) > 0.01 or abs(r[6]) > 0.01:
                since[0] = None
                return False
            since[0] = since[0] or time.monotonic()
            return time.monotonic() - since[0] >= hold

        return self.spin_until(still, timeout)

    def run_leg(self, index, name, goal, timeout):
        """한 구간을 달린다. failed 가 None 이 아니면 다음 구간으로 가지 않는다.
        진행 중 구간은 cur_leg 에 둔다 (예외로 끊겨도 main 이 그때까지 기록으로 결과를 남기게)."""
        self.leg = index
        leg = self.cur_leg = {"index": index, "name": name, "goal": goal, "arrived": False, "failed": None}
        self.t_arrived = None
        auto = OperationModeState.AUTONOMOUS
        if self.fs:
            self.fs.cur = None  # 구간 사이에 받은 것은 어느 구간에도 담지 않는다
        if not self.spin_until(lambda: self.st["op"] is not None and self.st["op"].mode != auto, 15):
            leg["failed"] = "앞 구간 뒤 15 s 안에 STOP 으로 안 바뀜"
            return leg
        if not self.wait_still(1.0, 30):
            leg["failed"] = "30 s 안에 정지하지 않음"
            return leg
        leg["start"] = s = self.last_odom
        gx, gy, gyaw = goal[0], goal[1], math.radians(goal[2])
        print(f"[drive_test] {name}: start ({s[1]:.3f}, {s[2]:.3f}, {math.degrees(s[3]):.1f}deg) → "
              f"goal ({gx:.3f}, {gy:.3f}, {goal[2]:.1f}deg)", flush=True)
        if self.fs:
            leg["failed"] = self.fs.preflight(s, goal)
            if leg["failed"]:
                self.event("freespace", leg["failed"])
                return leg
        if self.st["route"] != RouteState.UNSET:
            self.call(ClearRoute, "/api/routing/clear_route", ClearRoute.Request(), check=False)
            if not self.spin_until(lambda: self.st["route"] == RouteState.UNSET, 10):
                leg["failed"] = "clear_route 뒤 10 s 안에 UNSET 안 됨"
                return leg
        if self.fs:  # 더미 lanelet 하나를 segments 로 준다 (set_route_points 는 goal 근처 lanelet 을 찾는 20 m 규칙에 걸린다)
            self.fs.start_leg(index, goal)
            res = self.call(SetRoute, "/api/routing/set_route", self.fs.route_request(goal), check=False)
        else:
            req = SetRoutePoints.Request()
            req.header.frame_id = "map"
            req.goal.position.x, req.goal.position.y = gx, gy
            req.goal.orientation.z, req.goal.orientation.w = math.sin(gyaw / 2), math.cos(gyaw / 2)
            res = self.call(SetRoutePoints, "/api/routing/set_route_points", req, check=False)
        if res is None or not res.status.success:
            self.spin_until(lambda: False, 1.0)  # 거절 이유 경고 (/rosout) 를 받을 시간
            leg["failed"] = f"route 거절: {res.status.message if res else 'timeout'}"
            self.event("route", leg["failed"])
            return leg
        # route 를 바꾸면 autonomous 가능 여부가 잠깐 바뀔 수 있어, SET 을 보고 1 s 뒤에 다시 확인한다
        self.spin_until(lambda: self.st["route"] == RouteState.SET, 10)
        if self.fs:
            leg["failed"] = self.fs.wait_plan()
            if leg["failed"]:
                self.event("freespace", leg["failed"])
                return leg
        self.spin_until(lambda: False, 1.0)
        if not self.spin_until(lambda: self.st["op"] is not None and self.st["op"].is_autonomous_mode_available, 60):
            leg["failed"] = "60 s 안에 autonomous 가능 상태가 안 됨 (진단 확인)"
            return leg
        leg["k0"], leg["n0"], leg["wall0"] = len(self.traj), self.n_ctrl, time.monotonic()
        self.recording = True
        for _ in range(10):  # 거절되면 0.5 s 간격으로 5 s 까지 다시 부른다
            res = self.call(ChangeOperationMode, "/api/operation_mode/change_to_autonomous",
                            ChangeOperationMode.Request(), check=False)
            if res is not None and res.status.success:
                break
            self.spin_until(lambda: False, 0.5)
        if res is None or not res.status.success:
            leg["failed"] = f"engage 거절: {res.status.message if res else 'timeout'}"
        elif not self.spin_until(lambda: self.st["op"].mode == auto, 5.0):
            leg["failed"] = "engage 뒤 5 s 안에 AUTONOMOUS 안 됨"
        else:
            print(f"[drive_test] {name}: engage", flush=True)
            if self.fs:
                self.fs.engaged()
            left = [None]

            def done():
                if self.st["route"] == RouteState.ARRIVED:
                    return True
                if self.fs and self.fs.stopped_outside():
                    return True
                if self.st["op"].mode != auto:  # ARRIVED 보다 STOP 이 먼저 올 수 있어 1 s 기다린다
                    left[0] = left[0] or time.monotonic()
                    return time.monotonic() - left[0] > 1.0
                left[0] = None
                return False

            self.spin_until(done, timeout)
            leg["arrived"] = self.st["route"] == RouteState.ARRIVED
            if leg["arrived"]:
                leg["t_arrived"] = t_arr = self.t_arrived
                if self.fs:  # is_completed 확인 (leg_keys 와 같은 창, ARRIVED 뒤 FS_COMPLETED_WAIT sim s)
                    self.spin_until(lambda: self.fs.cur["completed_at"] is not None or self.last_odom[0] > t_arr + FS_COMPLETED_WAIT,
                                    FS_COMPLETED_WAIT + 5.0)
            elif self.fs and self.fs.stopped_outside():
                leg["failed"] = f"도착 판정 밖 정지 (is_completed 뒤 {FS_STOPPED_OUTSIDE:.0f} s 안에 ARRIVED 없음)"
            else:
                leg["failed"] = "도착 전에 AUTONOMOUS 에서 벗어남" if self.st["op"].mode != auto else f"{timeout:.0f} s 안에 도착 못 함"
                if self.fs and self.fs.cur["completed_at"] is not None:
                    leg["failed"] += " (is_completed 뒤)"
        if leg["failed"]:
            self.event("leg", leg["failed"])
            # 실패한 채 자율 주행으로 남지 않게 세운다 (ARRIVED 면 AD API 가 스스로 STOP 으로 바꾼다)
            self.call(ChangeOperationMode, "/api/operation_mode/change_to_stop", ChangeOperationMode.Request(), check=False)
        self.spin_until(lambda: False, 1.0)  # 도착 (또는 실패) 뒤 1 s 더 기록
        self.close_leg(leg)
        t_arr = leg.get("t_arrived")
        if t_arr is not None:  # 정차 분해의 정지 창 (loc_metrics 기준·sim 시간) 이 생기거나 찾는 시간이 지날 때까지
            k = max(0, len(self.gt_all) - 600)  # 기록 범위는 그대로이고, 정답·추정은 계속 쌓인다

            def window_or_late():
                return (self.last_odom[0] > t_arr + STOP_SEARCH_S
                        or lm.stop_window(lm.Truth(self.gt_all[k:]), t_arr, t_arr + STOP_SEARCH_S) is not None)

            self.spin_until(window_or_late, STOP_SEARCH_S + 5.0)
        return leg

    def close_leg(self, leg):
        """기록을 끝내고 구간의 기록 범위를 채운다 (예외로 끊겼을 때 main 도 부른다)."""
        self.recording = False
        if "k0" in leg and "k1" not in leg:
            leg["k1"], leg["n_ctrl"], leg["wall"] = len(self.traj), self.n_ctrl - leg["n0"], time.monotonic() - leg["wall0"]


class Freespace:
    """planner: freespace 모드의 route (set_route segments), 시나리오, 계획 경로, is_completed, 궤적 공백, freespace 로그 기록.
    구간 기록 (legs[구간]) 에는 그 구간 set_route 직전부터 run_leg 이 끝날 때까지 받은 것만 담는다 (cur)."""

    def __init__(self, node, dt, plan, lanelet_map):
        self.dt = dt
        self.route_id = int(plan["route_lanelet_id"])
        self.window = plan["costmap"]["length"] / 2.0 - plan["costmap"]["resolution"]  # 차량 중심 costmap 창 반폭 (칸 하나 뺌)
        self.extent = plan["costmap"].get("footprint_extent_m", FS_EXTENT)  # 지도 도구가 설치된 차량 치수·여유로 잰 외형
        self.lots = parking_lots(os.path.expanduser(lanelet_map))
        self.narrow = plan.get("narrow_passages")
        self.legs, self.cur = {}, None
        self.scenario = self.after_set = self.set_t = None  # 마지막 시나리오, SET 뒤 FS_SCENARIO_SETTLE 지나 받은 마지막 시나리오
        self.last_poses = self.last_traj = self.completed = None
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        node.create_subscription(Scenario, "/planning/scenario_planning/scenario", self.on_scenario, 10)
        node.create_subscription(PoseArray, f"{FS}/freespace_planner/debug/pose_array", self.on_plan, latched)
        node.create_subscription(Bool, f"{FS}/is_completed", self.on_completed, latched)
        node.create_subscription(Trajectory, "/planning/trajectory", self.on_trajectory, 10)

    def on_scenario(self, m):
        if m.current_scenario != self.scenario:
            self.dt.event("scenario", m.current_scenario)
        self.scenario = m.current_scenario
        if self.set_t is not None and self.dt.last_odom[0] >= self.set_t + FS_SCENARIO_SETTLE:
            self.after_set = m.current_scenario

    def on_plan(self, m):
        """전체 계획 경로. 이 구간 SET 전에 계획한 경로 (앞 실행·앞 구간 route 의 것) 는 버린다.
        header.stamp 가 A* 가 계획을 마친 sim 시각이다 (astar_search.cpp setPath). freespace_planner 는 같은 경로를 매 주기
        다시 내므로 내용이 바뀔 때만 새 계획으로 담는다."""
        c = self.cur
        if c is None or sec_of(m.header.stamp) < c["t_set"] - FS_PLAN_STAMP_SLACK:  # 구간 사이, 시작 전에 남아 있던 경로
            return
        poses = np.array([(p.position.x, p.position.y, yaw_of(p.orientation)) for p in m.poses]).reshape(-1, 3)
        if self.last_poses is not None and np.array_equal(poses, self.last_poses):
            return
        self.last_poses = poses
        t = self.dt.last_odom[0]
        c["versions"].append((t, poses))
        to_goal = math.hypot(poses[-1, 0] - c["goal"][0], poses[-1, 1] - c["goal"][1]) if len(poses) else math.inf
        if c["plan_t"] is None and len(poses) >= 2 and to_goal <= FS_GOAL_TOL:
            c["plan_t"] = t
        self.dt.event("plan", f"점 {len(poses)} 길이 {polylen(poses[:, :2]):.2f} m, 끝점 goal 까지 {to_goal:.3f} m"
                      + (" (engage 뒤 바뀜)" if c["t_engage"] is not None else ""))

    def on_completed(self, m):
        if m.data != self.completed:
            self.dt.event("is_completed", str(m.data))
        self.completed = m.data
        c = self.cur
        if m.data and c is not None and c["t_engage"] is not None and c["completed_at"] is None:  # 앞 구간에 남은 True 는 거른다
            c["completed_at"] = self.dt.last_odom[0]

    def on_trajectory(self, m):
        """AUTONOMOUS 로 기록하는 동안 이어 받은 /planning/trajectory stamp 의 간격 (궤적 공백)."""
        op = self.dt.st["op"]
        if self.cur is None or not self.dt.recording or op is None or op.mode != OperationModeState.AUTONOMOUS:
            self.last_traj = None
            return
        t = sec_of(m.header.stamp)
        if self.last_traj is not None:
            self.cur["gaps"].append(t - self.last_traj)
        self.last_traj = t

    def on_log(self, m):
        """계획 노드 (freespace_planner·yaw_first_planner) 의 FS_NOTES (INFO 이상) 와 WARN 이상, costmap_generator·scenario_selector
        의 WARN 이상을 센다."""
        planner = any(p in m.name for p in FS_PLANNERS) and m.level >= Log.INFO
        if not ((planner and (m.level >= Log.WARN or m.msg.startswith(FS_NOTES)))
                or (m.level >= Log.WARN and any(w in m.name for w in FS_WARN_LOGGERS))):
            return
        if self.cur is not None:
            self.cur["warnings"] += 1
            if planner and m.msg.startswith("Can't find goal"):
                self.cur["failures"] += 1
                self.cur["failure"] = self.cur["failure"] or m.msg
        if (m.name, m.msg) not in self.dt.warn_seen:
            self.dt.warn_seen.add((m.name, m.msg))
            level = "INFO" if m.level < Log.WARN else "WARN" if m.level < Log.ERROR else "ERROR"
            self.dt.event("rosout", f"{level} {m.name}: {m.msg}", echo=False)

    def preflight(self, s, goal):
        """set_route 전 점검. 어기면 실패 이유를 돌려준다.
        goal 외형이 출발 중심 costmap 창 안이고 (make_freespace_map 창 검사와 같은 외형), 출발 자세가 parking_lot 안
        (담는 모든 직사각형에서 경계 위가 아님, 시나리오 Parking 조건) 이어야 한다."""
        from autoware_isaac_interface.make_freespace_map import strictly_inside_any

        span = max(abs(goal[0] - s[1]), abs(goal[1] - s[2])) + self.extent
        if span > self.window:
            return f"창 조건 위반: 출발→goal 축 거리 + 외형 {span:.2f} m > costmap 창 {self.window:.2f} m"
        inside, n_in, n_edge = strictly_inside_any(self.lots, s[1], s[2])
        if not inside:
            return f"출발 자세 ({s[1]:.3f}, {s[2]:.3f}) 가 parking_lot 안이 아님 (담는 직사각형 {n_in}, 경계 위 {n_edge})"
        return None

    def start_leg(self, index, goal):
        """set_route 직전에 부른다. 이때부터 받은 계획 경로 (t_set 뒤에 계획한 것)·로그·완료·궤적 공백을 이 구간에 담는다.
        내용 비교도 새로 시작한다 (같은 출발·goal 로 다시 계획해 내용이 앞 경로와 같아도 이 구간 계획으로 받게)."""
        self.last_poses = None
        self.cur = self.legs[index] = {
            "goal": goal, "t_set": self.dt.last_odom[0], "versions": [], "plan_t": None, "failures": 0, "failure": None,
            "warnings": 0, "gaps": [], "t_engage": None, "scenario_at_engage": None, "completed_at": None}

    def route_request(self, goal):
        req = SetRoute.Request()
        req.header.frame_id = "map"
        req.option.allow_goal_modification = False
        gyaw = math.radians(goal[2])
        req.goal.position.x, req.goal.position.y = goal[0], goal[1]
        req.goal.orientation.z, req.goal.orientation.w = math.sin(gyaw / 2), math.cos(gyaw / 2)
        req.segments = [RouteSegment(preferred=RoutePrimitive(id=self.route_id, type="lane"), alternatives=[])]
        return req

    def wait_plan(self):
        """SET 뒤 시나리오 Parking 과 첫 계획 경로 ('Can't find goal' 이면 바로 실패) 를 기다린다. 실패면 이유를 돌려준다."""
        c = self.cur
        self.after_set, self.set_t = None, self.dt.last_odom[0]
        if not self.dt.spin_until(lambda: self.after_set == Scenario.PARKING, FS_SCENARIO_WAIT):
            return f"시나리오 {self.after_set or '수신 없음'} (SET 뒤 {FS_SCENARIO_WAIT:.0f} s 안에 Parking 아님)"
        if not self.dt.spin_until(lambda: c["plan_t"] is not None or c["failures"] > 0, FS_PLAN_WAIT):
            return f"{FS_PLAN_WAIT:.0f} s 안에 계획 경로를 못 받음"
        return None if c["plan_t"] is not None else f"계획 실패: {c['failure']}"

    def engaged(self):
        self.cur["t_engage"] = self.dt.last_odom[0]
        self.cur["scenario_at_engage"] = self.scenario

    def stopped_outside(self):
        """is_completed 를 받고 FS_STOPPED_OUTSIDE 가 지나도록 ARRIVED 가 없다 (도착 판정 밖 정지)."""
        t = self.cur["completed_at"]
        return t is not None and self.dt.last_odom[0] - t > FS_STOPPED_OUTSIDE

    def columns(self, T, legs_of):
        """기록 표본마다 그때 유효한 계획 경로 (그 구간에서 그 시각 전에 받은 마지막 내용) 기준 횡·헤딩 오차와 직선 여부.
        기준이 없거나 (점 1개 정지 궤적) 방향 맞는 선분이 없으면 NaN 이다."""
        lat, head, straight = np.full(len(T), np.nan), np.full(len(T), np.nan), np.zeros(len(T), bool)
        legs_of = np.asarray(legs_of)
        for i, c in self.legs.items():
            vs = c["versions"]
            for k, (t, poses) in enumerate(vs):
                sel = np.where((legs_of == i) & (T[:, 0] >= t) & (T[:, 0] < (vs[k + 1][0] if k + 1 < len(vs) else np.inf)))[0]
                path = PlanPath(poses) if len(poses) >= 2 else None
                if not len(sel) or path is None or not len(path.a):
                    continue
                la, he, st = path.errors(T[sel, 1], T[sel, 2], T[sel, 3])
                ok = np.isfinite(la)
                lat[sel[ok]], head[sel[ok]], straight[sel[ok]] = la[ok], he[ok], st[ok]
        return lat, head, straight

    def finish(self, results, legs, T, cols, summary):
        """구간 결과와 summary 에 freespace 키를 더한다 (summary 는 구간 집계: 최대·합·전체 표본, 구간마다 판정은 legs).
        T 는 기록 궤적 배열이고, 계획 경로 기준 오차 열 (plan_*) 을 cols 에 넣는다."""
        if len(T):
            cols["plan_lat"], cols["plan_head"], cols["plan_straight"] = self.columns(T, self.dt.legs_of)
        for r, leg in zip(results, legs):
            r.update(dict.fromkeys(MAP_KEYS))  # 차선 중심선이 없다 (더미 lanelet 은 기준선이 아니다)
            r.update(self.leg_keys(r, leg, cols, T))
        done = [r for r in results if "_plan_lat" in r]
        cat = lambda k, typ: np.concatenate([r[k] for r in done] + [np.zeros(0, typ)])
        vals = lambda k: [r[k] for r in results if r.get(k) is not None]
        dist = lambda e: max((math.hypot(r[f"{e}_lon_m"], r[f"{e}_lat_m"]) for r in results if r.get(f"{e}_lon_m") is not None),
                             default=None)
        s = {"planner": "freespace", **dict.fromkeys(MAP_KEYS),
             **plan_errors(cat("_plan_lat", float), cat("_plan_head", float), cat("_plan_straight", bool)),
             "scenario_at_engage": [r.get("scenario_at_engage") for r in results],
             "plan_wait_s": max(vals("plan_wait_s"), default=None), "plan_failures": sum(vals("plan_failures")),
             "plans_count": sum(vals("plans_count")), "replans_after_engage": sum(vals("replans_after_engage")),
             "is_completed": len(results) == summary["legs_planned"] and all(r.get("is_completed") for r in results),
             "completed_minus_arrived_s": max(vals("completed_minus_arrived_s"), key=abs, default=None),
             "trajectory_gap_max_s": max(vals("trajectory_gap_max_s"), default=None),
             "trajectory_gaps_over_0p5s": sum(vals("trajectory_gaps_over_0p5s")),
             "planned_length_m": sum(vals("planned_length_m")), "direction_switches": sum(vals("direction_switches")),
             "partials": sum(vals("partials")), "partial_len_min_m": min(vals("partial_len_min_m"), default=None),
             "e_plan_dist_max_m": dist("e_plan"), "e_track_dist_max_m": dist("e_track"),
             "decomposition_residual_max_m": max(vals("decomposition_residual_m"), default=None),
             "rosout_warnings_freespace": sum(vals("rosout_warnings_freespace")),
             "auto_available_s": max(vals("auto_available_s"), default=None),
             "plan_rotation_deg": max(vals("plan_rotation_deg"), key=abs, default=None)}
        if self.narrow:  # 좁은 통로 측위 지표 (L3) 가 쓸 입력을 그대로 옮겨 둔다
            s["narrow_passages"] = self.narrow
        summary.update(s)

    def leg_keys(self, r, leg, cols, T):
        c = self.legs.get(leg["index"])
        out = dict.fromkeys(FS_LEG_COLUMNS + ["plan_start_pose"])
        out.update({"plan_failures": 0, "plans_count": 0, "replans_after_engage": 0, "is_completed": False,
                    "trajectory_gaps_over_0p5s": 0, "rosout_warnings_freespace": 0})
        if c is None:  # set_route 전에 끝난 구간
            return out
        t_arr, done = leg.get("t_arrived"), c["completed_at"]
        out.update({"scenario_at_engage": c["scenario_at_engage"], "plan_failures": c["failures"],
                    "plans_count": len(c["versions"]),
                    "is_completed": done is not None and (t_arr is None or done - t_arr <= FS_COMPLETED_WAIT),
                    "replans_after_engage": sum(1 for t, _ in c["versions"] if c["t_engage"] is not None and t > c["t_engage"]),
                    "plan_wait_s": None if c["plan_t"] is None else c["plan_t"] - c["t_set"],
                    "completed_minus_arrived_s": None if done is None or t_arr is None else done - t_arr,
                    "rosout_warnings_freespace": c["warnings"]})
        pt = c["plan_t"]
        if pt is not None:  # 새 계획을 받은 뒤 처음 AUTO 가능 (앞 구간 정지 궤적으로 이미 가능해도 새 계획 전은 세지 않는다)
            av = [(t, a) for t, a in self.dt.avail if t is not None]
            now_ok = next((a for t, a in reversed(av) if t <= pt), False)
            t_av = pt if now_ok else next((t for t, a in av if t > pt and a), None)
            out["auto_available_s"] = None if t_av is None else t_av - c["t_set"]
            poses = next(p for t, p in c["versions"] if t == pt)
            g = self.dt.gt_all
            if g and len(poses):  # 계획 첫 헤딩 − 계획을 받은 때 정답 헤딩 (yaw 먼저 회전 출발이면 회전량)
                i = min(range(len(g)), key=lambda k: abs(g[k][0] - pt))
                out["plan_rotation_deg"] = math.degrees(wrap(poses[0, 2] - g[i][3]))
        if c["gaps"]:
            out["trajectory_gap_max_s"] = max(c["gaps"])
            out["trajectory_gaps_over_0p5s"] = sum(1 for g in c["gaps"] if g > FS_GAP)
        if "plan_lat" in cols and leg.get("k1", 0) > leg.get("k0", 0):  # engage ~ ARRIVED 동안 움직일 때
            k0, k1 = leg["k0"], leg["k1"]
            sel = cols["moving"][k0:k1] & ~np.isnan(cols["plan_lat"][k0:k1])
            if t_arr is not None:
                sel &= T[k0:k1, 0] <= t_arr
            la, he, st = cols["plan_lat"][k0:k1][sel], cols["plan_head"][k0:k1][sel], cols["plan_straight"][k0:k1][sel]
            out.update(plan_errors(la, he, st))
            out.update({"_plan_lat": la, "_plan_head": he, "_plan_straight": st})
            xy = T[k0:k1, 1:3][sel]  # 출발 뒤 주행 거리 (움직인 표본을 잇는 길이)
            run = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]) if len(xy) else np.zeros(0)
            late = run > FS_START_SKIP
            out["plan_lateral_error_max_after_start_m"] = float(np.abs(la[late]).max()) if late.any() else None
            out["plan_lateral_error_rms_straight_after_start_m"] = (float(np.sqrt(np.mean(la[late & st] ** 2)))
                                                                    if (late & st).any() else None)
        goal = leg["goal"]
        gx, gy, gyaw = goal[0], goal[1], math.radians(goal[2])
        valid = [p for _, p in c["versions"] if len(p) >= 2 and math.hypot(p[-1, 0] - gx, p[-1, 1] - gy) <= FS_GOAL_TOL]
        if not valid:
            return out
        p = valid[-1]  # 마지막에 따른 계획 (재계획 0 이면 첫 계획)
        out.update(plan_shape(p))
        out["plan_start_pose"] = [float(p[0, 0]), float(p[0, 1]), math.degrees(p[0, 2])]  # A* 출발 자세 (그때 추정 위치)
        e_plan = [float(v) for v in lm.body_errors(gx, gy, gyaw, p[-1, 0], p[-1, 1], p[-1, 2])]
        e_plan[2] = math.degrees(e_plan[2])
        out["e_plan_lon_m"], out["e_plan_lat_m"], out["e_plan_yaw_deg"] = e_plan
        stop = r.get("stop")
        if stop:  # e_ctrl (추정 − goal) = e_plan + e_track, 모두 goal 좌표계
            bx, by, byaw = stop["belief"]
            lon, lat, _ = lm.body_errors(p[-1, 0], p[-1, 1], gyaw, bx, by, byaw)
            e_track = [float(lon), float(lat), math.degrees(wrap(byaw - p[-1, 2]))]
            out["e_track_lon_m"], out["e_track_lat_m"], out["e_track_yaw_deg"] = e_track
            res = [stop["e_total"][j] - (e_plan[j] + e_track[j] + stop["e_loc"][j]) for j in (0, 1)]
            out["decomposition_residual_m"] = math.hypot(*res)
            if out["decomposition_residual_m"] > 1e-4:
                self.dt.event("stop", f"{leg['name']} 정차 분해 잔차 {out['decomposition_residual_m'] * 1e3:.3f} mm > 0.1 mm")
            stop["e_plan"], stop["e_track"] = e_plan, e_track
        return out


class Nav2Watch:
    """controller:=nav2 (isaac_interface command_mode nav2) 의 명령 출처·Nav2 명령·FollowPath 사건·몸체 명령 기록.
    engage 뒤 AUTONOMOUS 로 기록하는 동안만 담는다 (on_validator 와 같은 창). ARRIVED 뒤 STOP 으로 바뀌는 출처는 finish 가 뺀다."""

    def __init__(self, node, dt):
        self.dt = dt
        self.legs = {}
        self.source = None
        self.active = False
        self.last_nav2 = None
        self.nav2_cmd = (math.nan, math.nan)  # 마지막 /nav2/cmd_vel (vx, ωz)
        self.traj_xy, self.traj_v = np.zeros((0, 2)), np.zeros(0)  # 마지막 /planning/trajectory 점·속도
        self.rows = []  # cmd.csv 줄 (CMD_COLUMNS)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        node.create_subscription(String, "/isaac/cmd_source", self.on_source, latched)
        node.create_subscription(Bool, "/nav2/follow_active", self.on_active, latched)
        node.create_subscription(TwistStamped, "/nav2/cmd_vel", self.on_nav2, 10)
        node.create_subscription(Twist, "/isaac/cmd_vel", self.on_cmd, 10)
        node.create_subscription(String, "/nav2/bridge_event", self.on_event, 10)
        node.create_subscription(Trajectory, "/planning/trajectory", self.on_traj, 10)

    def window(self):
        op = self.dt.st["op"]
        return self.dt.recording and op is not None and op.mode == OperationModeState.AUTONOMOUS and self.dt.last_odom

    def cur(self):
        return self.legs.setdefault(self.dt.leg, {"sources": [], "nav2_n": 0, "gaps": [], "cmd": [], "events": {}})

    def on_source(self, m):
        if m.data != self.source:
            self.dt.event("cmd_source", m.data, echo=False)
        self.source = m.data
        if self.window():
            self.cur()["sources"].append((self.dt.last_odom[0], m.data))

    def on_active(self, m):
        self.active = m.data
        self.last_nav2 = None  # 목표 사이 공백은 세지 않는다

    def on_traj(self, m):
        self.traj_xy = np.array([(p.pose.position.x, p.pose.position.y) for p in m.points]).reshape(-1, 2)
        self.traj_v = np.array([p.longitudinal_velocity_mps for p in m.points])

    def on_nav2(self, m):
        self.nav2_cmd = (m.twist.linear.x, m.twist.angular.z)
        if not self.window():
            self.last_nav2 = None
            return
        t = sec_of(m.header.stamp)
        c = self.cur()
        c["nav2_n"] += 1
        if self.active and self.last_nav2 is not None and t >= self.last_nav2:
            c["gaps"].append(t - self.last_nav2)
        self.last_nav2 = t if self.active else None

    def on_cmd(self, m):
        o = self.dt.last_odom
        if self.dt.recording and o:
            self.rows.append((o[0], self.source, *self.nav2_cmd, m.linear.x, m.angular.z,
                              nearest_speed(self.traj_xy, self.traj_v, o[1], o[2])))
        if self.window():
            self.cur()["cmd"].append((self.dt.last_odom[0], m.linear.x, m.angular.z))

    def on_event(self, m):
        try:
            e = json.loads(m.data)
        except ValueError:
            return
        if self.dt.recording:  # 보냄은 engage 바로 뒤라 AUTONOMOUS 창보다 조금 이를 수 있다
            ev = self.cur()["events"]
            ev[e.get("event")] = ev.get(e.get("event"), 0) + 1
        if e.get("event") == "failed":
            self.dt.event("followpath", f"실패 {e.get('what')}")

    def leg_keys(self, leg):
        c = self.legs.get(leg["index"], {})
        t_arr = leg.get("t_arrived")
        src = [(t, x) for t, x in c.get("sources", []) if t_arr is None or t < t_arr]
        cmd = c.get("cmd", [])
        ev = c.get("events", {})
        gaps = c.get("gaps", [])
        inplace = [abs(w) for _, v, w in cmd if abs(v) < NAV2_INPLACE_V]
        drive = [abs(w) for _, v, w in cmd if abs(v) >= NAV2_INPLACE_V]
        acc, j = [], 0
        for i in range(len(cmd)):
            while j < i and cmd[i][0] - cmd[j + 1][0] >= NAV2_ACC_WINDOW_S:
                j += 1
            if cmd[i][0] - cmd[j][0] >= NAV2_ACC_WINDOW_S:
                acc.append(abs(cmd[i][1] - cmd[j][1]) / (cmd[i][0] - cmd[j][0]))
        out = {"cmd_sources": sorted({x for _, x in src}), "cmd_source_sequence": [x for _, x in src], "cmd_source_switches": len(src),
               "nav2_cmd_count": c.get("nav2_n", 0), "nav2_cmd_rate_hz": len(gaps) / sum(gaps) if gaps and sum(gaps) > 0 else None,
               "nav2_gap_max_s": max(gaps) if gaps else None,
               "followpath_sent": ev.get("sent", 0), "followpath_succeeded": ev.get("succeeded", 0),
               "followpath_failed": ev.get("failed", 0), "followpath_canceled": ev.get("cancel", 0),
               "wz_inplace_max": max(inplace) if inplace else None, "wz_drive_max": max(drive) if drive else None,
               "lin_acc_max": max(acc) if acc else None}
        out.update(dict.fromkeys(("start_rotation_deg", "start_rotation_s", "final_rotation_deg", "arrived_while_rotating")))
        if leg.get("k1", 0) > leg.get("k0", 0):
            seg = np.array(self.dt.traj[leg["k0"]:leg["k1"]])
            yaw = np.unwrap(seg[:, 3])
            far0 = np.hypot(seg[:, 1] - seg[0, 1], seg[:, 2] - seg[0, 2]) > NAV2_ROT_MOVE_M
            k = int(np.argmax(far0)) if far0.any() else len(seg) - 1
            out["start_rotation_deg"] = float(np.degrees(np.abs(np.diff(yaw[:k + 1])).sum())) if k else 0.0
            out["start_rotation_s"] = float(seg[k, 0] - seg[0, 0])
            far1 = np.hypot(seg[:, 1] - seg[-1, 1], seg[:, 2] - seg[-1, 2]) > NAV2_ROT_MOVE_M
            k = len(seg) - 1 - int(np.argmax(far1[::-1])) if far1.any() else 0
            out["final_rotation_deg"] = float(np.degrees(np.abs(np.diff(yaw[k:])).sum())) if k < len(seg) - 1 else 0.0
            if t_arr is not None:
                i = int(np.argmin(np.abs(seg[:, 0] - t_arr)))
                out["arrived_while_rotating"] = bool(abs(seg[i, 6]) > NAV2_ROTATING_WZ)
        # engage pause (AUTONOMOUS → 첫 nav2), 첫 nav2 뒤 pause 횟수, 첫 nav2 부터 선속도가 0.03 m/s 넘기 전까지의 부호 있는 회전
        t_auto = next((t for t, _, lg, s, d in self.dt.events if lg == leg.get("index") and s == "operation_mode" and t is not None
                       and d.startswith("AUTONOMOUS")), None)
        t_nav2 = next((t for t, x in src if x == "nav2"), None)
        out["engage_pause_s"] = None if t_auto is None or t_nav2 is None else t_nav2 - t_auto
        out["pauses_after_nav2"] = None if t_nav2 is None else sum(1 for t, x in src if x == "pause" and t > t_nav2)
        out["start_rotation_signed_deg"] = None
        if t_nav2 is not None and leg.get("k1", 0) > leg.get("k0", 0):
            seg = np.array(self.dt.traj[leg["k0"]:leg["k1"]])
            i0 = int(np.searchsorted(seg[:, 0], t_nav2))
            if i0 < len(seg):
                yaw = np.unwrap(seg[i0:, 3])
                mv = np.hypot(seg[i0:, 4], seg[i0:, 5]) > NAV2_INPLACE_V
                i1 = int(np.argmax(mv)) if mv.any() else len(yaw) - 1
                out["start_rotation_signed_deg"] = float(np.degrees(yaw[i1] - yaw[0]))
        return out

    def finish(self, results, legs, summary):
        for r, leg in zip(results, legs):
            r.update(self.leg_keys(leg))
        vals = lambda k: [r[k] for r in results if r.get(k) is not None]
        gaps = [g for c in self.legs.values() for g in c["gaps"]]
        summary.update({
            "controller": "nav2", "cmd_sources": sorted({x for r in results for x in r["cmd_sources"]}),
            "cmd_source_switches": sum(vals("cmd_source_switches")), "nav2_cmd_count": sum(vals("nav2_cmd_count")),
            "nav2_cmd_rate_hz": len(gaps) / sum(gaps) if gaps and sum(gaps) > 0 else None,
            "nav2_gap_max_s": max(vals("nav2_gap_max_s"), default=None),
            **{k: sum(vals(k)) for k in ("followpath_sent", "followpath_succeeded", "followpath_failed", "followpath_canceled")},
            **{k: max(vals(k), default=None) for k in ("wz_inplace_max", "wz_drive_max", "lin_acc_max", "start_rotation_s")},
            **{k: max(vals(k), key=abs, default=None) for k in ("start_rotation_deg", "final_rotation_deg")},
            "arrived_while_rotating": any(vals("arrived_while_rotating")),
            "engage_pause_s": max(vals("engage_pause_s"), default=None), "pauses_after_nav2": sum(vals("pauses_after_nav2")),
            "start_rotation_signed_deg": max(vals("start_rotation_signed_deg"), key=abs, default=None)})


def nearest_speed(xy, v, x, y):
    """궤적 점 xy (N×2) 가운데 (x, y) 에 가장 가까운 점의 속도 v. 점이 없으면 NaN."""
    if not len(xy):
        return math.nan
    return float(v[int(np.argmin((xy[:, 0] - x) ** 2 + (xy[:, 1] - y) ** 2))])


def write_cmd(path, rows):
    """cmd.csv (CMD_COLUMNS). NaN·None 은 빈칸이다."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(CMD_COLUMNS)
        w.writerows(["" if x is None or (isinstance(x, float) and math.isnan(x)) else x for x in r] for r in rows)


def straight_line_errors(seg, start, goal):
    """출발점 → goal 직선 기준 횡 오차·헤딩 오차 (직선 양 끝 1 m 제외, M1 과 같은 정의)."""
    lx, ly = goal[0] - start[1], goal[1] - start[2]
    length = math.hypot(lx, ly)
    ux, uy = lx / length, ly / length
    line_yaw = math.atan2(uy, ux)
    lat, head = [], []
    for r in seg:
        s = (r[1] - start[1]) * ux + (r[2] - start[2]) * uy
        if 1.0 <= s <= length - 1.0:
            lat.append(-(r[1] - start[1]) * uy + (r[2] - start[2]) * ux)
            head.append(wrap(r[3] - line_yaw))
    return lat, head


def leg_result(leg, dt, cols, loc=None):
    """구간 하나의 지표. 밑줄로 시작하는 키는 전체 집계용 원자료다. loc (main 이 만든 측위 비교) 가 있으면 측위·정차 키를 더한다."""
    i = leg["index"]
    v = dt.validator.get(i, {})
    out = {"name": leg["name"], "goal": leg["goal"], "arrived": leg["arrived"], "failed": leg["failed"],
           "mrm_count": dt.mrm_count.get(i, 0), "validator_invalid_count": v.get("invalid", 0),
           "validator_invalid_fields": sorted(v.get("fields", ())), "validator_max_curvature": v.get("max_curvature"),
           "rosout_warnings": dt.warn_count.get(i, 0)}
    if leg.get("k1", 0) <= leg.get("k0", 0):
        return out
    k0, k1 = leg["k0"], leg["k1"]
    seg = dt.traj[k0:k1]
    start, end = leg["start"], seg[-1]
    gx, gy, gyaw = leg["goal"][0], leg["goal"][1], math.radians(leg["goal"][2])
    t0 = seg[0][0]
    moving = next((r[0] for r in seg if math.hypot(r[4], r[5]) > 0.01), t0)
    lat, head = straight_line_errors(seg, start, leg["goal"])
    out.update({
        "start_pose": [start[1], start[2], math.degrees(start[3])],
        "final_pose": [end[1], end[2], math.degrees(end[3])],
        "final_distance_m": math.hypot(end[1] - gx, end[2] - gy),
        "final_heading_error_deg": math.degrees(wrap(end[3] - gyaw)),
        "lateral_error_mean_m": sum(abs(x) for x in lat) / len(lat) if lat else None,
        "lateral_error_rms_m": math.sqrt(sum(x * x for x in lat) / len(lat)) if lat else None,
        "lateral_error_max_m": max(abs(x) for x in lat) if lat else None,
        "heading_error_max_deg": math.degrees(max(abs(x) for x in head)) if head else None,
        "max_speed_mps": max(math.hypot(r[4], r[5]) for r in seg),
        "max_abs_vy_mps": max(abs(r[5]) for r in seg),
        "sim_time_engage_to_end_s": end[0] - t0,
        "sim_time_motion_to_end_s": end[0] - moving,
        "wall_time_s": leg["wall"],
        "control_cmd_rate_hz": leg["n_ctrl"] / leg["wall"],
        "path_length_m": sum(math.hypot(q[1] - p[1], q[2] - p[2]) for p, q in zip(seg, seg[1:])),
        "_lat": lat, "_head": head, "_n_ctrl": leg["n_ctrl"]})
    mv = cols["moving"][k0:k1]
    if "lat" in cols:
        la, he, st = cols["lat"][k0:k1][mv], cols["head"][k0:k1][mv], cols["straight"][k0:k1][mv]
        out.update(map_errors(la, he, st))
        out.update({"_map_lat": la, "_map_head": he, "_map_straight": st})
    if "clearance" in cols:
        c = cols["clearance"][k0:k1]
        k = int(c.argmin())
        out.update({"clearance_min_m": float(c[k]), "clearance_lower_bound_m": float(c[k]) - CELL_HALF_DIAG,
                    "clearance_min_at": [seg[k][1], seg[k][2]]})
    if loc is not None:
        out.update(leg_localization(leg, dt, loc, seg[0][0], end[0], (gx, gy, gyaw)))
    return out


def leg_localization(leg, dt, loc, t0, t1, goal):
    """구간 [t0, t1] 동안 움직일 때의 측위 오차 (추정·NDT 원 출력) 와 도착 뒤 정차 분해."""
    out = {"_t0": t0, "_t1": t1}
    for key, prefix in (("est", "loc"), ("ndt", "ndt_pose")):
        c = loc[key]
        sel = lm.select(c, (c["t"] >= t0) & (c["t"] <= t1) & (c["phase"] != lm.STILL))
        out.update(lm.error_keys(sel, prefix))
        out[f"_{prefix}"] = sel
    t_arr = leg.get("t_arrived")
    w = lm.stop_window(loc["truth"], t_arr, t_arr + STOP_SEARCH_S) if t_arr is not None else None
    stop = lm.stop_decomposition(loc["truth"], dt.est, goal, w) if w else None
    if stop:
        # 접근 구간은 도착 전에 마지막으로 goal APPROACH_M 안에 들어온 뒤의 표본이다 (출발·통과 표본을 섞지 않게)
        c = out["_loc"]
        near = np.hypot(c["truth_x"] - goal[0], c["truth_y"] - goal[1]) < APPROACH_M
        before = c["t"] <= t_arr
        far = c["t"][before & ~near]
        app = near & before & (c["t"] > (far.max() if len(far) else -np.inf))
        rms = lambda v: float(np.sqrt(np.mean(np.square(v)))) if len(v) else None
        stop["approach_loc_lon_rms_m"], stop["approach_loc_lat_rms_m"] = rms(c["lon"][app]), rms(c["lat"][app])
        for name in ("e_total", "e_ctrl", "e_loc"):
            out[f"stop_{name}_lon_m"], out[f"stop_{name}_lat_m"], out[f"stop_{name}_yaw_deg"] = stop[name]
    out["stop"] = stop
    out["rosout_warnings_localization"] = dt.loc_warn_count.get(leg["index"], 0)
    if loc.get("narrow"):  # drive_goals 에 narrow_passages 가 있을 때만 (이 구간의 움직인 표본 중 상자 안)
        out.update(lm.narrow_keys(out["_loc"], loc["narrow"]))
    return out


def map_errors(lat, head, straight):
    return {"map_lateral_error_max_m": float(np.abs(lat).max()) if len(lat) else None,
            "map_lateral_error_rms_m": float(np.sqrt(np.mean(lat ** 2))) if len(lat) else None,
            "map_lateral_error_rms_straight_m": float(np.sqrt(np.mean(lat[straight] ** 2))) if straight.any() else None,
            "map_heading_error_max_deg": float(np.degrees(np.abs(head).max())) if len(head) else None}


def plan_errors(lat, head, straight):
    """map_errors 와 같은 정의의 계획 경로 기준 키 (plan_*) 와 횡 오차 p95."""
    out = {k.replace("map_", "plan_", 1): v for k, v in map_errors(lat, head, straight).items()}
    out["plan_lateral_error_p95_m"] = float(np.percentile(np.abs(lat), 95)) if len(lat) else None
    return out


def summarize(results, planned, dt, loc=None):
    """기존 키 (구간 하나면 그 값, 여럿이면 집계) + 다구간·지도·간격·사건 키 (+ loc 이 있으면 측위·NDT·정차 키)."""
    done = [r for r in results if "final_pose" in r]
    lat = [x for r in done for x in r["_lat"]]
    head = [x for r in done for x in r["_head"]]
    wall = sum(r["wall_time_s"] for r in done)
    s = {
        "arrived": len(results) == planned and all(r["arrived"] for r in results),
        "goal": results[-1]["goal"] if results else None,
        "final_pose": done[-1]["final_pose"] if done else None,
        "final_distance_m": max((r["final_distance_m"] for r in done), default=None),
        "final_heading_error_deg": max((r["final_heading_error_deg"] for r in done), key=abs, default=None),
        "lateral_error_mean_m": sum(abs(x) for x in lat) / len(lat) if lat else None,
        "lateral_error_rms_m": math.sqrt(sum(x * x for x in lat) / len(lat)) if lat else None,
        "lateral_error_max_m": max(abs(x) for x in lat) if lat else None,
        "heading_error_max_deg": math.degrees(max(abs(x) for x in head)) if head else None,
        "max_speed_mps": max((r["max_speed_mps"] for r in done), default=None),
        "max_abs_vy_mps": max((r["max_abs_vy_mps"] for r in done), default=None),
        "sim_time_engage_to_end_s": sum(r["sim_time_engage_to_end_s"] for r in done),
        "sim_time_motion_to_end_s": sum(r["sim_time_motion_to_end_s"] for r in done),
        "wall_time_s": wall,
        "control_cmd_rate_hz": sum(r["_n_ctrl"] for r in done) / wall if wall else None,
        "legs_planned": planned,
        "legs_arrived": sum(r["arrived"] for r in results),
        "aborted": next((f"{r['name']}: {r['failed']}" for r in results if r["failed"]), None),
        "route_rejections": sum(1 for r in results if (r["failed"] or "").startswith("route 거절")),
        "path_length_m": sum(r["path_length_m"] for r in done),
        "mrm_count": sum(dt.mrm_count.values()),
        "validator_invalid_count": sum(r["validator_invalid_count"] for r in results),
        "validator_invalid_fields": sorted({f for r in results for f in r["validator_invalid_fields"]}),
        "validator_max_curvature": max((r["validator_max_curvature"] for r in results
                                        if r["validator_max_curvature"] is not None), default=None),
        "rosout_warnings": sum(dt.warn_count.values()),
    }
    if any("_map_lat" in r for r in done):
        cat = lambda k: np.concatenate([r[k] for r in done if k in r])
        s.update(map_errors(cat("_map_lat"), cat("_map_head"), cat("_map_straight")))
    best = min((r for r in done if "clearance_min_m" in r), key=lambda r: r["clearance_min_m"], default=None)
    if best:
        s.update({k: best[k] for k in ("clearance_min_m", "clearance_lower_bound_m", "clearance_min_at")})
        s["clearance_min_leg"] = best["name"]
    if loc is not None:
        s["localization_mode"] = loc["mode"]
        s["kinematic_state_publishers"] = loc["kin_pubs"]
        s["rosout_warnings_localization"] = sum(dt.loc_warn_count.values())
        s.update({f"init_error_{k}": v for k, v in (loc["init"] or {}).items()})
        for prefix in ("loc", "ndt_pose"):
            parts = [r[f"_{prefix}"] for r in done if f"_{prefix}" in r]
            if parts:
                s.update(lm.error_keys({k: np.concatenate([p[k] for p in parts]) for k in parts[0]}, prefix))
        if loc["mode"] == "ndt":  # 정답 모드에는 NDT 스캔이 없다 (빠진 스캔으로 세지 않게)
            s.update(lm.ndt_stats(dt.ndt_dbg, [(r["_t0"], r["_t1"]) for r in done if "_t0" in r]))
        stops = [r["stop"] for r in done if r.get("stop")]
        s["stop_count"] = len(stops)
        for name in ("e_total", "e_ctrl", "e_loc"):
            s[f"stop_{name}_dist_max_m"] = max((math.hypot(st[name][0], st[name][1]) for st in stops), default=None)
        parts = [r["_loc"] for r in done if "_loc" in r]
        if loc.get("narrow") and parts:  # 좁은 통로 (모든 구간 표본 합계, narrow_passages 가 있을 때만)
            s.update(lm.narrow_keys({k: np.concatenate([p[k] for p in parts]) for k in parts[0]}, loc["narrow"]))
    return s


def draw_preview(path, dt, results, center, clear, summary):
    """장애물·차선 위에 구간별 궤적 (정답, 색), 측위 추정 궤적 (검정), goal, 간격 최소 지점을 그린다.
    freespace 모드는 차선 대신 parking_lot 직사각형을 깔고 계획 경로 (자주) 를 더 그린다."""
    from PIL import Image, ImageDraw

    fs = getattr(dt, "fs", None)
    T = np.array([r[1:3] for r in dt.traj]).reshape(-1, 2)
    parts = [T, np.array([r["goal"][:2] for r in results])] + ([np.vstack(center.polys)] if center else [])
    if fs:
        parts.append(np.column_stack([fs.lots[:, :2].ravel(), fs.lots[:, 2:].ravel()]))
    parts = [p for p in parts if len(p)]
    if not parts:  # 한 구간도 달리지 않았고 지도도 없다
        return
    allp = np.vstack(parts)
    lo, hi = allp.min(0) - 2.0, allp.max(0) + 2.0
    res = max(0.02, float((hi - lo).max()) / 3000.0)
    w, h = int((hi[0] - lo[0]) / res) + 1, int((hi[1] - lo[1]) / res) + 1

    def px(p):
        p = np.atleast_2d(p)
        return np.column_stack([(p[:, 0] - lo[0]) / res, (hi[1] - p[:, 1]) / res])

    img = np.full((h, w, 3), 255, np.uint8)
    if clear:
        u0, v0 = px(clear.pts[:, :2] + (-0.05, 0.05)).astype(int).T  # 0.1 m 칸의 왼쪽 위 모서리
        n = max(1, round(0.1 / res))
        for du in range(n):
            for dv in range(n):
                u, v = u0 + du, v0 + dv
                ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
                img[v[ok], u[ok]] = (110, 110, 110)
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    if center:
        for poly, line in zip(center.polys, center.lines):
            d.polygon([tuple(q) for q in px(poly)], fill=(215, 230, 250), outline=(120, 150, 210))
            d.line([tuple(q) for q in px(line)], fill=(90, 120, 200), width=1)
    if fs:
        for x0, x1, y0, y1 in fs.lots:
            (u0, v0), (u1, v1) = px([x0, y1])[0], px([x1, y0])[0]  # 왼쪽 위, 오른쪽 아래
            d.rectangle([u0, v0, u1, v1], fill=(225, 240, 225), outline=(160, 200, 160))
    palette = [(220, 0, 0), (0, 150, 0), (210, 120, 0), (150, 0, 200), (0, 130, 200), (130, 80, 0)]
    for i in range(len(results)):
        q = px(np.array([r[1:3] for r, k in zip(dt.traj, dt.legs_of) if k == i]).reshape(-1, 2))
        if len(q) > 1:
            d.line([tuple(p) for p in q], fill=palette[i % len(palette)], width=2)
    if fs:  # 계획 경로 (바뀐 내용 모두)
        for c in fs.legs.values():
            for _, poses in c["versions"]:
                if len(poses) > 1:
                    d.line([tuple(p) for p in px(poses[:, :2])], fill=(200, 0, 200), width=1)
    for r in results:  # 측위 추정 (정답 모드에서는 정답 궤적과 겹친다)
        if "_t0" in r:
            q = px(np.array([e[1:3] for e in dt.est if r["_t0"] <= e[0] <= r["_t1"]]).reshape(-1, 2))
            if len(q) > 1:
                d.line([tuple(p) for p in q], fill=(0, 0, 0), width=1)
    marks = ([("S", results[0]["start_pose"])] if results and "start_pose" in results[0] else []) + \
            [(r["name"], r["goal"]) for r in results]
    for name, (x, y, yaw) in marks:
        u, v = px([x, y])[0]
        col = (0, 0, 200) if name == "S" else (200, 0, 0)
        d.ellipse([u - 6, v - 6, u + 6, v + 6], outline=col, width=2)
        d.line([u, v, u + 18 * math.cos(math.radians(yaw)), v - 18 * math.sin(math.radians(yaw))], fill=col, width=2)
        d.text((u + 8, v + 4), name, fill=col)
    if summary.get("clearance_min_at"):
        u, v = px(summary["clearance_min_at"])[0]
        d.line([u - 7, v - 7, u + 7, v + 7], fill=(255, 0, 0), width=3)
        d.line([u - 7, v + 7, u + 7, v - 7], fill=(255, 0, 0), width=3)
        d.text((u + 9, v - 14), f"min {summary['clearance_min_m']:.2f} m", fill=(255, 0, 0))
    im.save(path)


def write_outputs(out, dt, cols, results, summary, center, clear):
    os.makedirs(out, exist_ok=True)
    cell = lambda k, j: f"{cols[k][j]:.5f}" if k in cols else ""
    fs = getattr(dt, "fs", None)

    def plan_cells(j):  # freespace 모드에서 뒤에 더하는 계획 경로 기준 횡·헤딩 오차 (기준이 없는 표본은 빈칸)
        if "plan_lat" not in cols or np.isnan(cols["plan_lat"][j]):
            return ["", ""]
        return [f"{cols['plan_lat'][j]:.5f}", f"{math.degrees(cols['plan_head'][j]):.4f}"]

    with open(os.path.join(out, "trajectory.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "x", "y", "yaw", "vx", "vy", "wz", "leg", "z", "map_lat_m", "map_head_deg", "clearance_m"]
                   + (["plan_lat_m", "plan_head_deg"] if fs else []))
        for j, r in enumerate(dt.traj):
            head = f"{math.degrees(cols['head'][j]):.4f}" if "head" in cols else ""
            w.writerow(list(r) + [dt.legs_of[j], dt.zs[j], cell("lat", j), head, cell("clearance", j)] + (plan_cells(j) if fs else []))
    columns = LEG_COLUMNS + (FS_LEG_COLUMNS if fs else [])
    with open(os.path.join(out, "legs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, columns)
        w.writeheader()
        for r in summary["legs"]:
            w.writerow({k: " ".join(f"{x:g}" for x in r[k]) if k == "goal" else r.get(k) for k in columns})
    if fs:  # 구간마다 받은 계획 경로 (내용이 바뀐 것 모두, t 는 받은 sim 시각)
        with open(os.path.join(out, "plan.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["leg", "name", "t", "x", "y", "yaw", "is_back"])
            for i, r in enumerate(results):
                for t, poses in fs.legs.get(i, {}).get("versions", ()):
                    w.writerows([i, r["name"], t, *map(float, p), int(b)] for p, b in zip(poses, plan_back(poses)))
    if getattr(dt, "nav2", None) is not None:
        write_cmd(os.path.join(out, "cmd.csv"), dt.nav2.rows)
    with open(os.path.join(out, "events.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_sim", "wall_s", "leg", "source", "detail"])
        w.writerows(dt.events)
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    draw_preview(os.path.join(out, "preview.png"), dt, results, center, clear, summary)


def write_localization(out, dt, results, loc):
    """localization.csv (추정 대 정답, 세션 전체), ndt.csv (NDT 스캔마다), stops.csv (구간마다 정차 분해).
    lon·lat·yaw_err 는 추정 − 정답 (정답 몸체 좌표) 이고 stops.csv 의 e_loc 는 정답 − 추정 (goal 좌표) 이다."""
    spans = [(r["_t0"], r["_t1"], i) for i, r in enumerate(results) if "_t0" in r]
    leg_at = lambda t: next((i for a, b, i in spans if a <= t <= b), -1)
    c = loc["est"]
    with open(os.path.join(out, "localization.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "x", "y", "yaw", "truth_x", "truth_y", "truth_yaw", "lon_m", "lat_m", "yaw_err_deg", "phase", "leg"])
        for j in range(len(c["t"])):
            w.writerow([f"{c[k][j]:.6f}" for k in ("t", "x", "y", "yaw", "truth_x", "truth_y", "truth_yaw", "lon", "lat")]
                       + [f"{math.degrees(c['dyaw'][j]):.4f}", int(c["phase"][j]), leg_at(c["t"][j])])
    n = loc["ndt"]
    keys = sorted(dt.ndt_dbg)
    with open(os.path.join(out, "ndt.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "converged", "nvtl", "tp", "iteration", "exe_ms", "initial_to_result_m", "lon_m", "lat_m",
                    "yaw_err_deg", "leg"])
        for k, j in zip(keys, lm.match_times(n["t"], keys)):
            r = dt.ndt_dbg[k]
            e = ["", "", ""] if j < 0 else [f"{n['lon'][j]:.5f}", f"{n['lat'][j]:.5f}", f"{math.degrees(n['dyaw'][j]):.4f}"]
            w.writerow([f"{k * 1e-9:.6f}", int(bool(r.get("pose")))] + [r.get(q, "") for q in ("nvtl", "tp", "iter", "exe_ms", "itr_dist")]
                       + e + [leg_at(k * 1e-9)])
    fs = getattr(dt, "fs", None)  # freespace 모드는 e_ctrl = e_plan + e_track 열을 뒤에 더한다
    with open(os.path.join(out, "stops.csv"), "w", newline="") as f:
        w = csv.writer(f)
        names = [f"{e}_{a}" for e in ("e_total", "e_ctrl", "e_loc") for a in ("lon_m", "lat_m", "yaw_deg")]
        w.writerow(["leg", "name", "goal_x", "goal_y", "goal_yaw_deg", "t0", "t1"] + names
                   + ["approach_loc_lon_rms_m", "approach_loc_lat_rms_m"]
                   + ([f"{e}_{a}" for e in ("e_plan", "e_track") for a in ("lon_m", "lat_m", "yaw_deg")] if fs else []))
        for i, r in enumerate(results):
            st = r.get("stop")
            if st:
                w.writerow([i, r["name"], *r["goal"], *st["window"], *st["e_total"], *st["e_ctrl"], *st["e_loc"],
                            st["approach_loc_lon_rms_m"], st["approach_loc_lat_rms_m"]]
                           + ([*st.get("e_plan", ("",) * 3), *st.get("e_track", ("",) * 3)] if fs else []))


def main():
    ap = argparse.ArgumentParser(description="Isaac + Autoware 폐루프 주행 측정")
    ap.add_argument("--goal", nargs=3, type=float, action="append", metavar=("X", "Y", "YAW_DEG"),
                    help="목표 (여러 번 주면 차례로 달린다). 기본 18 -0.75 0 (테스트 복도)")
    ap.add_argument("--goals-file", help="make_lanelet_map·make_freespace_map 이 만든 drive_goals.yaml (goals, names, lanelet_map, "
                                         "clearance_pcd, planner: freespace 면 freespace 모드)")
    ap.add_argument("--lanelet-map", help="지도 횡·헤딩 오차의 기준 lanelet2_map.osm (기본: goals-file 의 값)")
    ap.add_argument("--clearance-pcd", help="장애물 간격을 잴 점유 격자 PCD (기본: goals-file 의 값)")
    ap.add_argument("--timeout", type=float, default=180.0, help="구간마다 engage 뒤 도착까지 기다릴 시간 [wall s]")
    ap.add_argument("--out-dir", default=os.path.expanduser("~/Jazzy/Isaac/logs/isaac_autoware"))
    args, _ = ap.parse_known_args()  # --ros-args 뒤 인자는 rclpy 가 sys.argv 에서 읽는다
    if args.goal and args.goals_file:
        ap.error("--goal 과 --goals-file 은 같이 쓰지 않는다")
    plan = yaml.safe_load(open(os.path.expanduser(args.goals_file))) if args.goals_file else {}
    if plan.get("planner") not in (None, "freespace"):
        ap.error(f"drive_goals 의 planner {plan['planner']} 를 모른다 (freespace 만 있다)")
    freespace = plan.get("planner") == "freespace"
    narrow = lm.passage_boxes(plan.get("narrow_passages"))  # 좁은 통로 상자 (없으면 빈 목록, 형식이 틀리면 주행 전에 멈춘다)
    goals = [[float(v) for v in g] for g in plan.get("goals") or args.goal or [[18.0, -0.75, 0.0]]]
    names = plan.get("names") or (["goal"] if len(goals) == 1 else [f"goal{i + 1}" for i in range(len(goals))])
    lanelet_map = args.lanelet_map or plan.get("lanelet_map")
    clearance_pcd = args.clearance_pcd or plan.get("clearance_pcd")
    # freespace 지도의 lanelet 은 건물 밖 더미 하나라 중심선 기준으로 쓰지 않는다 (OSM 은 parking_lot 을 읽는 데만 쓴다)
    center = Centerline(os.path.expanduser(lanelet_map)) if lanelet_map and not freespace else None
    clear = Clearance(os.path.expanduser(clearance_pcd)) if clearance_pcd else None

    rclpy.init()
    node = rclpy.create_node("isaac_drive_test")
    dt = DriveTest(node)
    if freespace:
        dt.fs = Freespace(node, dt, plan, lanelet_map)
    if not dt.spin_until(lambda: dt.st["init"] == LocalizationInitializationState.INITIALIZED and dt.last_odom, 90):
        raise SystemExit("측위 초기화(INITIALIZED) 를 90 s 안에 못 봤다")
    # routing 이 준비되기 전(UNKNOWN)에 route 를 정하면 AD API 가 "already set" 으로 거절한다
    if not dt.spin_until(lambda: dt.st["route"] not in (None, RouteState.UNKNOWN), 60):
        raise SystemExit("60 s 안에 routing 상태가 준비되지 않았다")
    if plan.get("spawn"):
        sx, sy, syaw = plan["spawn"]
        r = dt.last_odom
        if math.hypot(r[1] - sx, r[2] - sy) > 0.3 or abs(math.degrees(wrap(r[3] - math.radians(syaw)))) > 10.0:
            dt.event("start", f"출발 자세 ({r[1]:.2f}, {r[2]:.2f}, {math.degrees(r[3]):.1f}deg) 가 계획 spawn {plan['spawn']} 과 다르다")
    dt.spin_until(lambda: False, 1.0)  # 초기화 직후 EKF 가 NDT 결과를 받아 자리 잡을 시간
    if node.count_publishers("/isaac/cmd_source"):  # controller:=nav2 (isaac_interface command_mode nav2)
        dt.nav2 = Nav2Watch(node, dt)
    mode = "ndt" if node.count_publishers(f"{NDT}/pose_with_covariance") else "truth"
    kin_pubs = sorted({i.node_name for i in node.get_publishers_info_by_topic("/localization/kinematic_state")})
    init = dt.init_error()
    print(f"[drive_test] 측위 모드 {mode} (kinematic_state 발행 {kin_pubs}), 초기 정합 오차 "
          + (f"{init['xy_m']:.4f} m (종 {init['lon_m']:+.4f} 횡 {init['lat_m']:+.4f}) yaw {init['yaw_deg']:+.3f}deg "
             f"z {init['z_m']:+.4f} m" if init else "없음 (추정 표본 없음)"), flush=True)
    blocked = None
    if mode == "ndt" and (len(kin_pubs) != 1 or "autoware_isaac_interface" in kin_pubs):
        # 정답 중계가 섞이면 오차 0 표본이 EKF 출력과 섞여 초기 정합 차단·오차 통계가 무력해진다
        blocked = f"NDT 모드인데 kinematic_state 발행자가 {kin_pubs} 다 (EKF 쪽 하나여야 한다) → 주행하지 않음"
    elif mode == "ndt" and init is None:
        blocked = "초기 정합 오차를 잴 추정 표본이 없어 주행하지 않음"
    elif mode == "ndt" and (init["xy_m"] > INIT_LIMIT[0] or abs(init["yaw_deg"]) > INIT_LIMIT[1]):
        blocked = f"초기 정합 오차가 한도 {INIT_LIMIT[0]} m·{INIT_LIMIT[1]}° 를 넘어 주행하지 않음"
    if blocked:
        dt.event("start", blocked)
    legs, interrupted = [], None
    try:
        for i, (name, goal) in enumerate(zip(names, goals) if not blocked else ()):
            legs.append(dt.run_leg(i, name, goal, args.timeout))
            if legs[-1]["failed"]:
                break
    except (KeyboardInterrupt, ExternalShutdownException, RuntimeError) as e:  # 끊겨도 그때까지 기록은 남긴다
        interrupted = f"중단: {type(e).__name__} {e}".strip()
        leg = dt.cur_leg
        if leg is not None and (not legs or legs[-1] is not leg):
            if not (leg["arrived"] and "k1" in leg):  # 도착을 마치고 정지 창을 기다리던 구간은 실패로 덮지 않는다
                leg["failed"] = interrupted
            dt.close_leg(leg)
            legs.append(leg)
    dt.leg = len(goals)

    T = np.array(dt.traj).reshape(-1, 7)
    cols = {"moving": np.hypot(T[:, 4], T[:, 5]) > MOVING_SPEED}
    if center and len(T):
        cols["lat"], cols["head"], cols["straight"] = center.errors(T[:, 1], T[:, 2], T[:, 3])
    if clear and len(T):
        cols["clearance"] = np.array([clear(r[1], r[2], z, r[3]) for r, z in zip(dt.traj, dt.zs)])
    try:
        truth = lm.Truth(dt.gt_all)
        loc = {"mode": mode, "kin_pubs": kin_pubs, "init": init, "truth": truth,
               "est": lm.compare(truth, dt.est), "ndt": lm.compare(truth, dt.ndt), "narrow": narrow}
        results = [leg_result(leg, dt, cols, loc) for leg in legs]
        summary = summarize(results, len(goals), dt, loc)
    except Exception as e:  # 새 측위 계산이 틀어져도 기존 지표와 결과 파일은 남긴다 (한 번 돌리는 데 몇 분 걸린다)
        dt.event("localization", f"측위 계산 실패 → 측위 키 없이 기록: {type(e).__name__} {e}")
        loc = None
        results = [leg_result(leg, dt, cols) for leg in legs]
        summary = summarize(results, len(goals), dt)
    if dt.fs:
        try:
            dt.fs.finish(results, legs, T, cols, summary)
        except Exception as e:  # freespace 계산이 틀어져도 기존 지표와 결과 파일은 남긴다
            dt.event("freespace", f"freespace 계산 실패 → freespace 키 일부 없이 기록: {type(e).__name__} {e}")
    if dt.nav2:
        try:
            dt.nav2.finish(results, legs, summary)
        except Exception as e:  # nav2 계산이 틀어져도 기존 지표와 결과 파일은 남긴다
            dt.event("nav2", f"nav2 계산 실패 → nav2 키 일부 없이 기록: {type(e).__name__} {e}")
    summary["aborted"] = blocked or summary["aborted"] or interrupted
    summary.update({"lanelet_map": lanelet_map, "clearance_pcd": clearance_pcd,
                    "legs": [{k: v for k, v in r.items() if not k.startswith("_")} for r in results]})

    out = os.path.join(args.out_dir, time.strftime("%Y%m%d_%H%M%S"))
    write_outputs(out, dt, cols, results, summary, center, clear)
    if loc is not None:
        try:
            write_localization(out, dt, results, loc)
        except Exception as e:  # 기존 결과 파일은 이미 썼다
            print(f"[drive_test] 측위 파일 쓰기 실패: {type(e).__name__} {e}", flush=True)
    for k, v in summary.items():
        if k == "legs":
            continue
        print(f"[drive_test] {k} = {v:.4f}" if isinstance(v, float) else f"[drive_test] {k} = {v}", flush=True)
    num = lambda r, k: float("nan") if r.get(k) is None else r[k]
    for r in summary["legs"]:
        print(f"[drive_test] 구간 {r['name']}: 도착 {r['arrived']} 거리 {num(r, 'final_distance_m'):.3f} m "
              f"헤딩 {num(r, 'final_heading_error_deg'):.2f}deg 지도 횡 최대 {num(r, 'map_lateral_error_max_m'):.3f} m "
              f"직선 RMS {num(r, 'map_lateral_error_rms_straight_m'):.3f} m 간격 {num(r, 'clearance_min_m'):.3f} m "
              f"MRM {r['mrm_count']} validator 무효 {r['validator_invalid_count']}"
              + (f" 측위 횡 {num(r, 'loc_lateral_error_max_m'):.3f} 종 {num(r, 'loc_longitudinal_error_max_m'):.3f} m "
                 f"yaw {num(r, 'loc_yaw_error_max_deg'):.2f}deg" if "loc_samples" in r else "")
              + (f" 정차 e_total ({r['stop']['e_total'][0]:+.3f}, {r['stop']['e_total'][1]:+.3f}) "
                 f"e_loc ({r['stop']['e_loc'][0]:+.3f}, {r['stop']['e_loc'][1]:+.3f}) m" if r.get("stop") else "")
              + (f" 계획 횡 최대 {num(r, 'plan_lateral_error_max_m'):.3f} 직선 RMS {num(r, 'plan_lateral_error_rms_straight_m'):.3f}"
                 f" (출발 3 m 뒤 {num(r, 'plan_lateral_error_rms_straight_after_start_m'):.3f}) m"
                 f" 재계획 {r.get('replans_after_engage')} 궤적 공백 {num(r, 'trajectory_gap_max_s'):.2f} s"
                 f" is_completed {r.get('is_completed')}" if dt.fs else "")
              + (f" 실패 {r['failed']}" if r["failed"] else ""), flush=True)
    print(f"[drive_test] saved {out}", flush=True)
    node.destroy_node()
    rclpy.try_shutdown()  # Ctrl-C 뒤에는 rclpy 가 이미 닫혀 있다


if __name__ == "__main__":
    main()
