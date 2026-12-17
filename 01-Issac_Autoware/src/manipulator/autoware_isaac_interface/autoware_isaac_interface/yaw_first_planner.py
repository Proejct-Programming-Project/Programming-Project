# freespace_planner 노드 자리에서 출발 헤딩 후보 A* (yaw 먼저) 로 parking 궤적을 내는 노드 (런치 controller:=nav2 yaw_first:=true)
"""막다른 곳에서도 제자리 회전 뒤 그 yaw 에 맞는 경로로 빠져나오게 한다 (계획 2026-10-24). Autoware freespace_planner 를 끄고
(isaac.patch 의 parking.launch.xml launch_freespace_planner) 같은 토픽을 낸다. 회전은 Nav2 Rotation Shim 이 경로를 받은 뒤
제자리에서 한다. 그래서 이 노드는 회전 출발 경로를 처음부터 낸다 (정지 토막을 내면 그림자 PID 가 출발을 요청하지 않아 AD API 가
pause 를 풀지 않는다).

freespace_planner_node.cpp 와 같은 것.
- 입력·출력 토픽 (런치 remap), 출력 QoS (transient_local depth 1), update_rate 주기 (sim).
- 새 route 면 다시 계획한다. course-out (전체 경로 최근접점까지 > th_course_out_distance_m) 이면 정지 궤적을 내고, 정지 (버퍼
  th_stopped_time_sec 동안 선속도 ≤ th_stopped_velocity_mps) 뒤 다시 계획한다.
- 완료 (정지 + 끝점 기준 종·횡 < th_arrived_distance_m, yaw 차 < 90°) 면 is_completed 와 같은 점의 정지 궤적을 낸다.
- 부분 궤적은 첫 점 속도 = 둘째 점, 끝 0, stamp 는 발행 때 now 다.
- 실패하면 로봇 자리 1점 정지 궤적을 낸다 (velocity_smoother 가 버려 AUTO 불가). 계획 예외도 실패로 본다 (노드는 산다).
- 로그 문구 (Can't find goal·Course out·Waiting for the vehicle to stop·Freespace planning completed) 도 같다.
다른 것.
- 계획은 heading_astar.HeadingAstar.plan 이다. P0 는 같은 설정의 A* 이고 (다만 벽을 보고 서서 앞으로 나갈 호가 없으면 A* 없이
  실패로 둔다), 회전 후보는 rotation_checks 를 통과한 것만 쓴다. A* time_limit 은 astar_time_limit_ms (기본 5000) 로 묶는다.
  설치 값 30 s 면 후보 최대 6번으로 수 분 걸릴 수 있다.
- 계획한 주기에는 내지 않고 다음 주기에 낸다. 계획 동안 /clock 처리가 멈춰 그 주기의 now 가 계획 시간만큼 낡기 때문이다
  (scenario_selector 는 1 s, nav2_path_bridge 는 0.5 s 넘게 늦은 궤적을 버린다). debug/pose_array stamp 는 그 첫 발행 때 now 다.
  계획 (보통 1~1.5 s) 동안은 아무것도 내지 않는다. 그래서 새 목표 직후 앞 구간 정지 궤적으로 AUTO 가 잠깐 가능해 보일 때
  누르면, AUTONOMOUS 에서 궤적이 1 s 넘게 끊겨 MRM 이 날 수 있다 (freespace 도 같은 구조, 계획이 1 s 넘을 때). 경로가 보인 뒤 AUTO.
- 같은 입력 (goal, 출발 1 cm·0.5°, 격자 내용) 으로 실패했으면 다시 계획하지 않고 1점 정지 궤적만 낸다 (freespace 는 매 주기 다시
  계획한다). 새 route 를 받으면 (같은 목표를 다시 줘도) 다시 계획한다. A* 시간 한도 (벽시계) 에 닿은 실패와 계획 예외는 부하에
  따라 결과가 달라질 수 있어 담지 않는다 (다음 주기에 다시). drive_test 의 plan_failures 는 그래서 freespace 는 실패 주기 수,
  이 노드는 실패한 시도 수다.
- 매 주기 trajectory 토픽에 다른 발행자가 있으면 내지 않고 ERROR 를 낸다 (isaac.patch 없이 freespace_planner 와 같이 뜬 경우).
- 경로·격자·goal 은 같은 frame (map) 이어야 한다 (TF 변환을 하지 않는다). processing_time 토픽은 내지 않는다.
- 궤적 속도는 freespace 설정 waypoints_velocity 다. 실험 파라미터 speed_override_mps (런치 drive_speed, 0 이하면 끔) 가 양수면
  그 값이다 (12-09). omni_planner 도 이 클래스를 이어 써서 같다.
"""
import hashlib
import math
import os
import signal
from collections import deque

import rclpy
from autoware_internal_planning_msgs.msg import Scenario
from autoware_planning_msgs.msg import LaneletRoute, Trajectory, TrajectoryPoint
from geometry_msgs.msg import Pose, PoseArray
from nav_msgs.msg import OccupancyGrid, Odometry
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import Bool

from autoware_isaac_interface import heading_astar as HA
from autoware_isaac_interface import make_freespace_map as M

FAIL_POS_M = 0.01
FAIL_YAW_DEG = 0.5


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def sec_of(stamp):
    return stamp.sec + stamp.nanosec * 1.0e-9


def pose_of(x, y, z, yaw):
    p = Pose()
    p.position.x, p.position.y, p.position.z = float(x), float(y), float(z)
    p.orientation.z, p.orientation.w = math.sin(yaw / 2.0), math.cos(yaw / 2.0)
    return p


def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class YawFirstPlanner(Node):
    """planner 를 주면 (시험·omni_planner) HeadingAstar 를 만들지 않는다."""

    def __init__(self, planner=None, name="yaw_first_planner"):
        super().__init__(name)
        cfg = "config/planning"
        defaults = {  # 런치가 경로를 주지 않았을 때만 찾는 설치 경로 (패키지, 패키지 안 경로)
            "freespace_param_path": ("autoware_launch", f"{cfg}/scenario_planning/parking/freespace_planner/freespace_planner.param.yaml"),
            "vehicle_info_path": ("ridgeback_franka_description", "config/vehicle_info.param.yaml"),
            "mission_planner_param_path": ("autoware_launch", f"{cfg}/mission_planning/mission_planner/mission_planner.param.yaml"),
            "velocity_smoother_param_path": ("autoware_launch",
                                             f"{cfg}/scenario_planning/common/autoware_velocity_smoother/velocity_smoother.param.yaml"),
            "nearest_search_param_path": ("autoware_launch", f"{cfg}/scenario_planning/common/nearest_search.param.yaml"),
        }
        paths = {k: self.declare_parameter(k, "").value or os.path.join(M.share(pkg), rel) for k, (pkg, rel) in defaults.items()}
        time_limit_ms = float(self.declare_parameter("astar_time_limit_ms", 5000.0,
                                                     ParameterDescriptor(dynamic_typing=True)).value)  # 정수도 받는다
        self.time_limit_s = time_limit_ms / 1000.0
        fp, veh, box, sparse, nearest = HA.inputs_from(*paths.values())
        self.p = {k: fp[k] for k in ("update_rate", "waypoints_velocity", "th_arrived_distance_m", "th_stopped_time_sec",
                                     "th_stopped_velocity_mps", "th_course_out_distance_m", "replan_when_course_out")}
        speed = float(self.declare_parameter("speed_override_mps", -1.0, ParameterDescriptor(dynamic_typing=True)).value)
        if speed > 0:  # 실험 인자 (12-09)
            self.p["waypoints_velocity"] = speed * 3.6
        if fp.get("replan_when_obstacle_found"):
            self.get_logger().warn("replan_when_obstacle_found 는 지원하지 않는다 (인식이 꺼진 정적 지도). 끈 것으로 본다")
        self.planner = planner or HA.HeadingAstar(fp, veh, box, sparse, time_limit_ms, nearest)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.route = self.goal = self.scenario = self.grid = self.odom = None
        self.odom_buf = deque()
        self.traj = []  # 전체 경로 [(x, y, z, yaw, v)]
        self.traj_stamp = None  # debug/pose_array stamp (계획 뒤 첫 발행 때 now)
        self.partial = []
        self.partial_stamp = None
        self.prev_target = self.target = 0
        self.reversing = []
        self.is_completed = False
        self.reset_in_progress = False
        self.new_cycle = False
        self.failed_key = None
        self.traj_pub = self.create_publisher(Trajectory, "~/output/trajectory", latched)
        self.pose_pub = self.create_publisher(PoseArray, "~/debug/pose_array", latched)
        self.partial_pub = self.create_publisher(PoseArray, "~/debug/partial_pose_array", latched)
        self.done_pub = self.create_publisher(Bool, "is_completed", latched)
        self.create_subscription(LaneletRoute, "~/input/route", self.on_route, latched)
        self.create_subscription(Scenario, "~/input/scenario", lambda m: setattr(self, "scenario", m), 1)
        self.create_subscription(OccupancyGrid, "~/input/occupancy_grid", lambda m: setattr(self, "grid", m), 1)
        self.create_subscription(Odometry, "~/input/odometry", self.on_odometry, 100)
        self.create_timer(1.0 / self.p["update_rate"], self.on_timer)
        self.get_logger().info(f"yaw 먼저 계획기: A* time_limit {time_limit_ms:.0f} ms, nearest {nearest}, "
                               f"궤적 속도 {self.p['waypoints_velocity'] / 3.6:.4g} m/s{' (실험 인자)' if speed > 0 else ''}, 설정 {paths}")

    # ------------------------------------------------------------ 입력
    def _now(self):
        return self.get_clock().now().to_msg()

    def on_route(self, msg):
        self.route = msg
        q = msg.goal_pose
        self.goal = (q.position.x, q.position.y, yaw_of(q.orientation), msg.header.frame_id)
        self.new_cycle = True
        self.failed_key = None  # 새 route (같은 목표를 다시 줘도) 는 다시 계획한다
        self.reset()

    def on_odometry(self, msg):
        self.odom = msg
        self.odom_buf.append(msg)
        t = sec_of(msg.header.stamp)
        while t - sec_of(self.odom_buf[0].header.stamp) >= self.p["th_stopped_time_sec"]:
            self.odom_buf.popleft()

    def is_active(self):
        return self.scenario is not None and Scenario.PARKING in self.scenario.activating_scenarios

    def data_ready(self):
        lg = self.get_logger()
        if self.route is None:
            lg.info("Waiting for route data.", throttle_duration_sec=5.0)
        if self.grid is None:
            lg.info("Waiting for occupancy grid.", throttle_duration_sec=5.0)
        if self.odom is None:
            lg.info("Waiting for odometry.", throttle_duration_sec=5.0)
        return self.route is not None and self.grid is not None and self.odom is not None

    def other_publishers(self):
        return self.count_publishers(self.traj_pub.topic_name) > 1

    def stopped(self):
        th2 = self.p["th_stopped_velocity_mps"] ** 2
        return all(m.twist.twist.linear.x ** 2 + m.twist.twist.linear.y ** 2 + m.twist.twist.linear.z ** 2 <= th2
                   for m in self.odom_buf)

    def current(self):
        q = self.odom.pose.pose
        return q.position.x, q.position.y, q.position.z, yaw_of(q.orientation)

    # ------------------------------------------------------------ 출력
    def publish_traj(self, pts, stamp):
        m = Trajectory()
        m.header.frame_id, m.header.stamp = self.odom.header.frame_id, stamp
        m.points = [TrajectoryPoint(pose=pose_of(*p[:4]), longitudinal_velocity_mps=float(p[4])) for p in pts]
        self.traj_pub.publish(m)

    def pose_array(self, pub, pts, stamp):
        m = PoseArray()
        m.header.frame_id, m.header.stamp = self.odom.header.frame_id, stamp
        m.poses = [pose_of(*p[:4]) for p in pts]
        pub.publish(m)

    def reset(self):
        self.traj, self.partial, self.traj_stamp = [], [], None
        self.is_completed = False
        self.done_pub.publish(Bool(data=False))

    # ------------------------------------------------------------ 주기
    def on_timer(self):
        if not self.is_active():
            self.reset()
            return
        if not self.data_ready():
            return
        if self.other_publishers():
            self.get_logger().error(f"{self.traj_pub.topic_name} 에 다른 발행자가 있다 (freespace_planner 가 같이 떴다). "
                                    "isaac.patch 의 launch_freespace_planner 를 확인하라. 내지 않는다", throttle_duration_sec=5.0)
            return
        now = self._now()
        if self.is_completed:
            self.publish_traj([p[:4] + (0.0,) for p in self.partial], self.odom.header.stamp)
            return
        if not self.odom.header.frame_id:
            return
        if not self.reset_in_progress and self.plan_required():
            if not self.new_cycle:  # 새 주기가 아니면 다시 계획하기 전에 선다
                x, y, z, yaw = self.current()
                stop = [p[:4] + (0.0,) for p in self.partial] if self.partial else [(x, y, z, yaw, 0.0)]
                st = self.partial_stamp if self.partial else now
                self.publish_traj(stop, st)
                self.pose_array(self.pose_pub, stop, st)
                self.pose_array(self.partial_pub, stop, st)
            self.reset()
            self.reset_in_progress = True
        if self.reset_in_progress:
            if self.stopped():
                self.plan()
                self.reset_in_progress = False
                if len(self.traj) > 1:
                    self.new_cycle = False  # freespace 는 계획한 주기에 내고 지운다
                    return  # 다음 주기에 낸다 (계획 동안 시계가 멈춰 지금 now 는 낡았다)
            else:
                self.get_logger().warn("Waiting for the vehicle to stop before generating a new trajectory.",
                                       throttle_duration_sec=1.0)
        if len(self.traj) <= 1:
            self.new_cycle = False
            return
        self.update_target_index()
        part = self.traj[self.prev_target:self.target + 1]
        if len(part) >= 2:
            part[0] = part[0][:4] + (part[1][4],)
        if part:
            part[-1] = part[-1][:4] + (0.0,)
        self.partial, self.partial_stamp = part, now
        if self.traj_stamp is None:
            self.traj_stamp = now
        self.publish_traj(part, now)
        self.pose_array(self.pose_pub, self.traj, self.traj_stamp)
        self.pose_array(self.partial_pub, part, now)
        self.new_cycle = False

    def plan_required(self):
        if not self.traj:
            return True
        if self.p["replan_when_course_out"]:
            x, y, _, _ = self.current()
            if min(math.hypot(p[0] - x, p[1] - y) for p in self.traj) > self.p["th_course_out_distance_m"]:
                self.get_logger().info("Course out")
                return True
        return False

    def next_target(self, cur):
        return next((i for i in self.reversing if i > cur), len(self.traj) - 1)

    def update_target_index(self):
        if not self.stopped():
            return
        x, y, _, yaw = self.current()
        tx, ty, _, tyaw, _ = self.traj[self.target]
        dx, dy = x - tx, y - ty
        lon, lat = dx * math.cos(tyaw) + dy * math.sin(tyaw), -dx * math.sin(tyaw) + dy * math.cos(tyaw)
        th = self.p["th_arrived_distance_m"]
        if not (self.heading_ok(yaw, tyaw) and abs(lon) < th and abs(lat) < th):
            return
        nxt = self.next_target(self.target)
        if nxt == self.target:
            self.is_completed = True
            self.get_logger().info("Freespace planning completed", throttle_duration_sec=1.0)
            self.done_pub.publish(Bool(data=True))
        else:
            self.prev_target, self.target = self.target, nxt

    def heading_ok(self, yaw, tyaw):
        """완료 판정의 yaw 조건 (freespace 와 같은 90°). omni_planner 는 goal yaw 도 받는다."""
        return abs(wrap(yaw - tyaw)) < math.pi / 2

    def plan(self):
        x, y, z, yaw = self.current()
        gx, gy, gyaw, gframe = self.goal
        frame = self.grid.header.frame_id
        if frame != self.odom.header.frame_id or gframe != frame:
            self.get_logger().error(f"frame 이 다르다 (격자 {frame}, odom {self.odom.header.frame_id}, goal {gframe}). 계획하지 않는다",
                                    throttle_duration_sec=5.0)
            self.reset()
            return
        if not all(math.isfinite(v) for v in (x, y, yaw, gx, gy, gyaw)):  # 실패 키 계산 (round) 도 죽지 않게 먼저 거른다
            self.get_logger().info("Can't find goal: 로봇 자세나 goal 이 유한하지 않다", throttle_duration_sec=1.0)
            self.reset()
            return
        info = self.grid.info
        meta = (info.origin.position.x, info.origin.position.y, info.width, info.height, info.resolution)
        grid_id = hashlib.blake2b(bytes(self.grid.data) + repr(meta).encode()).hexdigest()
        key = (round(gx, 3), round(gy, 3), round(gyaw, 4), round(x / FAIL_POS_M), round(y / FAIL_POS_M),
               round(math.degrees(yaw) / FAIL_YAW_DEG), grid_id)
        if key == self.failed_key:  # 같은 입력으로 이미 실패했다 ('Can't find goal' 과 다른 문구: drive_test 가 실패로 다시 세지 않게)
            self.get_logger().info("같은 입력 (goal·로봇 자세·지도) 으로 이미 실패해 다시 계획하지 않는다. 목표를 다시 주거나 "
                                   "로봇을 옮기면 다시 계획한다", throttle_duration_sec=5.0)
            self.reset()
            return
        try:
            self.planner.set_map(self.grid)
            r = self.planner.plan((x, y, yaw), (gx, gy, gyaw))
        except Exception as e:  # freespace 처럼 계획 예외도 실패로 끝내고 노드는 산다 (담지 않는다)
            self.get_logger().info(f"Can't find goal: {e!r}")
            self.reset()
            return
        if not r["ok"]:
            calls = [r["base"]] if r.get("base") else []
            calls += [c for c in r["candidates"] if "plan_s" in c]
            timed_out = any(c["plan_s"] >= 0.95 * self.time_limit_s for c in calls)
            self.get_logger().info(f"Can't find goal: {r.get('error', '')}"
                                   + (" (A* 시간 한도에 닿아 다음 주기에 다시 계획한다)" if timed_out else ""))
            self.failed_key = None if timed_out else key
            self.reset()
            return
        self.failed_key = None
        v = self.p["waypoints_velocity"] / 3.6
        self.traj = [(float(p[0]), float(p[1]), z, float(p[2]), -v if p[3] > 0.5 else v) for p in r["arr"]]
        self.reversing = [i for i in range(len(self.traj) - 1) if self.traj[i][4] * self.traj[i + 1][4] < 0]
        self.prev_target = 0
        self.target = self.next_target(0)
        self.get_logger().info(f"yaw 먼저 계획: 회전 {r['rotate_deg']:+.0f}°, 길이 {r['length_m']:.2f} m (회전 없는 계획 {r['J0']}), "
                               f"{r['plan_s']:.2f} s, 후보 {len(r['candidates'])}개")


def main():
    signal.signal(signal.SIGINT, signal.default_int_handler)
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = YawFirstPlanner()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
