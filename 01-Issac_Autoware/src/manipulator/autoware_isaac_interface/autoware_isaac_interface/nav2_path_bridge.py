# Autoware freespace_planner 의 parking 궤적을 Nav2 FollowPath (controller_server) 로 넘기는 다리 노드 (런치 controller:=nav2)
"""제어기만 바꾼 팔. 계획은 Autoware 그대로 (backward hybrid A*), 따라가기만 Nav2 Rotation Shim + RPP 가 하고, 몸체 명령은
isaac_interface (command_mode nav2) 가 Autoware 안전 상태로 중재한다.

입력. /planning/scenario_planning/parking/trajectory (freespace_planner 부분 궤적, 10 Hz, transient_local),
    /api/operation_mode/state, /api/fail_safe/mrm_state, /api/routing/state (transient_local),
    /planning/scenario_planning/scenario, /localization/kinematic_state.
출력. FollowPath 액션 (/nav2/follow_path), /nav2/follow_active (Bool, latched, 목표가 도는 동안 참, 중재기가 Nav2 끊김을 fault 로
    가른다), /nav2/bridge_path (nav_msgs/Path, 보낸 경로, latched), /nav2/bridge_event (String JSON, 보냄·성공·실패·취소).
규칙.
- 보내기. AUTONOMOUS·Autoware 제어 켬, MRM NORMAL, route SET, 시나리오 Parking, 움직이는 전진 궤적 (후진 점이 있으면 보내지 않고
  경고), 그리고 궤적이 살아 있음 (stamp 가 route SET 뒤이고 sim 0.5 s 안, 새 route 직후 남은 앞 route 궤적을 보내지 않게).
  궤적 점 사이를 원호로 0.05 m 마다 채우고 로봇보다 0.05 m 넘게 뒤인 점은 뺀다 (Rotation Shim 은 경로 첫 점에서 0.5 m 앞 점의
  방위를 보므로 뒤를 많이 남기면 작은 횡 오차에도 제자리 회전을 한다). 같은 판 (점열 같음) 은 다시 보내지 않고, 새 판이면 목표를 바꾼다.
- 취소. 보내기 조건이 깨지면 취소한다. 다만 같은 판의 정지 궤적 (freespace 완료 뒤) 이고 로봇이 경로 끝 0.15 m (goal checker
  xy 0.05 + 0.1) 안이면 Nav2 가 끝 정렬을 마치게 둔다. 취소된 판은 조건이 돌아오면 지금 자리부터 다시 보낸다.
- 실패 (ABORTED·수락 2 s 넘게 없음·도는 중 서버 사라짐). sim 1 s 뒤 지금 자리부터 다시 보낸다 (같은 판 3번까지, 그 뒤 포기).
  서버가 inactive 라 거절하면 포기 횟수에 넣지 않고 1 s 뒤 다시 묻는다. 포기 기록은 새 route SET 이나 새 AUTONOMOUS 진입 때 지운다.
- goal_yaw_from_route (런치 planner:=omni). 경로 끝점이 route goal 에서 GOAL_MATCH_M 안이면 끝 자세 yaw 를 goal yaw 로 바꿔 보낸다
  (omni 궤적 yaw 는 접선이라, 도착 방향은 RPP use_rotate_to_heading 이 끝에서 제자리 회전으로 맞춘다).
"""
import json
import math
import signal
import time

import rclpy
from action_msgs.msg import GoalStatus
from autoware_adapi_v1_msgs.msg import MrmState, OperationModeState, RouteState
from autoware_internal_planning_msgs.msg import Scenario
from autoware_planning_msgs.msg import LaneletRoute, Trajectory
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import FollowPath
from nav_msgs.msg import Odometry, Path
from rclpy.action import ActionClient
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import Bool, String

from autoware_isaac_interface import nav2_path as NP

NEAR_END_M = 0.15
RETRY_S = 1.0
RETRIES = 3
ACCEPT_TIMEOUT_S = 2.0  # [wall s] 수락 응답 한도 (rclpy ActionClient future 에는 시간 제한이 없다)
FRESH_S = 0.5  # [sim s] 궤적 stamp 나이 한도
GOAL_MATCH_M = 0.05  # [m] 경로 끝점과 route goal 이 이 안이면 같은 점으로 본다 (goal_yaw_from_route)


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def sec_of(stamp):
    return stamp.sec + stamp.nanosec * 1.0e-9


class Nav2PathBridge(Node):
    def __init__(self):
        super().__init__("nav2_path_bridge")
        self.controller_id = self.declare_parameter("controller_id", "FollowPath").value
        self.goal_checker_id = self.declare_parameter("goal_checker_id", "goal_checker").value
        self.progress_checker_id = self.declare_parameter("progress_checker_id", "progress_checker").value
        self.goal_yaw_from_route = bool(self.declare_parameter("goal_yaw_from_route", False).value)
        self.route_goal = None  # (x, y, yaw) route goal (goal_yaw_from_route)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.op = self.mrm = self.route = self.scenario = self.odom = None
        self.route_set_t = None  # 마지막으로 SET 이 된 route 상태 stamp [sim s]
        self.traj = None  # {"key", "pts", "moving", "reverse", "t"}
        self.goal = None  # {"key", "handle", "seq", "path", "sent_wall"}
        self.seq = 0
        self.done = {}  # 판 식별값 → "succeeded" | "abandoned"
        self.fails = {}  # 판 식별값 → 실패 횟수
        self.retry_at = None  # sim 초
        self.resend = set()  # 취소·실패 뒤 다시 보낼 판 (로그 표기)
        self.active = None
        self.warned_reverse = None
        self.create_subscription(Trajectory, "/planning/scenario_planning/parking/trajectory", self.on_traj, latched)
        self.create_subscription(OperationModeState, "/api/operation_mode/state", self.on_op, latched)
        self.create_subscription(MrmState, "/api/fail_safe/mrm_state", lambda m: setattr(self, "mrm", m), latched)
        self.create_subscription(RouteState, "/api/routing/state", self.on_route, latched)
        self.create_subscription(Scenario, "/planning/scenario_planning/scenario", lambda m: setattr(self, "scenario", m), 1)
        self.create_subscription(Odometry, "/localization/kinematic_state", lambda m: setattr(self, "odom", m), 1)
        if self.goal_yaw_from_route:
            self.create_subscription(LaneletRoute, "/planning/mission_planning/route", self.on_lanelet_route, latched)
        self.client = ActionClient(self, FollowPath, "/nav2/follow_path")
        self.pub_active = self.create_publisher(Bool, "/nav2/follow_active", latched)
        self.pub_path = self.create_publisher(Path, "/nav2/bridge_path", latched)
        self.pub_event = self.create_publisher(String, "/nav2/bridge_event", 10)
        self.set_active(False)
        self.create_timer(0.1, self.on_timer)
        self.get_logger().info(f"Autoware parking 궤적 → /nav2/follow_path (controller {self.controller_id}, "
                               f"goal checker {self.goal_checker_id}, progress checker {self.progress_checker_id}, "
                               f"끝 yaw = route goal {self.goal_yaw_from_route})")

    def now(self):
        return self.get_clock().now().nanoseconds * 1.0e-9

    def event(self, kind, **kw):
        self.pub_event.publish(String(data=json.dumps({"event": kind, "t": round(self.now(), 3), **kw}, ensure_ascii=False)))

    def set_active(self, on):
        if on != self.active:
            self.active = on
            self.pub_active.publish(Bool(data=on))

    def forget(self, why):
        """포기·실패 기록을 지운다 (새 route SET, 새 AUTONOMOUS 진입)."""
        if self.done or self.fails:
            self.get_logger().info(f"{why}: 지난 판 기록을 지운다")
        self.done, self.fails, self.retry_at = {}, {}, None

    def on_op(self, m):
        was = self.op is not None and self.op.mode == OperationModeState.AUTONOMOUS
        self.op = m
        if m.mode == OperationModeState.AUTONOMOUS and not was:
            self.forget("AUTONOMOUS 진입")

    def on_route(self, m):
        if m.state == RouteState.SET and (self.route is None or self.route.state != RouteState.SET):
            self.route_set_t = sec_of(m.stamp)
            self.forget("새 route SET")
        self.route = m

    def on_lanelet_route(self, m):
        q = m.goal_pose
        self.route_goal = (q.position.x, q.position.y, yaw_of(q.orientation))

    def end_pose(self, path):
        """goal_yaw_from_route 면 끝점이 route goal 과 같을 때 끝 자세 yaw 를 goal yaw 로 바꾼다."""
        g = self.route_goal
        if self.goal_yaw_from_route and g is not None and math.hypot(path[-1][0] - g[0], path[-1][1] - g[1]) <= GOAL_MATCH_M:
            return path[:-1] + [(path[-1][0], path[-1][1], g[2])]
        return path

    def on_traj(self, msg):
        pts = [(p.pose.position.x, p.pose.position.y, yaw_of(p.pose.orientation)) for p in msg.points]
        vel = [p.longitudinal_velocity_mps for p in msg.points]
        if not all(math.isfinite(c) for q in pts for c in q) or not all(math.isfinite(v) for v in vel):
            self.get_logger().warn("parking 궤적에 유한하지 않은 값이 있어 버린다", throttle_duration_sec=5.0)
            return
        self.traj = {"key": NP.plan_key(pts), "pts": pts, "moving": NP.is_moving(vel), "reverse": NP.has_reverse(vel),
                     "t": sec_of(msg.header.stamp)}

    def allowed(self):
        """보내기·유지 조건 (궤적 말고). 깨진 까닭 문자열, 다 맞으면 None."""
        if self.op is None or self.op.mode != OperationModeState.AUTONOMOUS or not self.op.is_autoware_control_enabled:
            return "운행 모드 AUTONOMOUS 아님"
        if self.mrm is None or self.mrm.state != MrmState.NORMAL:
            return "MRM"
        if self.route is None or self.route.state != RouteState.SET:
            return "route SET 아님"
        if self.scenario is None or self.scenario.current_scenario != Scenario.PARKING:
            return "시나리오 Parking 아님"
        return None

    def fresh(self):
        tr, now = self.traj, self.now()
        return (self.route_set_t is not None and tr["t"] >= self.route_set_t - 1e-3 and -FRESH_S <= now - tr["t"] <= FRESH_S)

    def robot(self):
        p = self.odom.pose.pose
        return p.position.x, p.position.y, yaw_of(p.orientation)

    def on_timer(self):
        if self.traj is None or self.odom is None:
            return
        now = self.now()
        if self.retry_at is not None and now < self.retry_at - 2.0 * RETRY_S:  # sim 시간이 되감겼다
            self.retry_at = None
        tr, why = self.traj, self.allowed()
        x, y, _ = self.robot()
        g = self.goal
        if g is not None:  # 도는 목표를 둘지 정한다
            if why is not None:
                self.cancel(why)
            elif not tr["moving"] and not (tr["key"] == g["key"] and NP.near_end(g["path"], x, y, NEAR_END_M)):
                self.cancel("정지 궤적 (끝에서 먼 곳)")
            elif not self.client.server_is_ready():
                self.failed(g["key"], "FollowPath 서버가 사라졌다", 0)
            elif g["handle"] is None and time.monotonic() - g["sent_wall"] > ACCEPT_TIMEOUT_S:
                self.failed(g["key"], f"FollowPath 수락 응답이 {ACCEPT_TIMEOUT_S:.0f} s 안에 없다", 0)
            elif tr["moving"] and tr["key"] != g["key"] and not tr["reverse"] and self.fresh():
                self.send("새 판")
            return
        if why is not None or not tr["moving"] or self.done.get(tr["key"]) or len(tr["pts"]) < 2 or not self.fresh():
            return
        if tr["reverse"]:
            if self.warned_reverse != tr["key"]:
                self.warned_reverse = tr["key"]
                self.get_logger().warn("후진이 있는 경로라 Nav2 로 넘기지 않는다 (RPP allow_reversing false)")
            return
        if self.retry_at is not None and now < self.retry_at:
            return
        if not self.client.server_is_ready():
            self.get_logger().warn("Nav2 /nav2/follow_path 서버가 아직 없다", throttle_duration_sec=5.0)
            return
        self.send("다시" if tr["key"] in self.resend else "처음")

    def send(self, why):
        tr = self.traj
        key = tr["key"]
        x, y, yaw = self.robot()
        path = NP.crop_behind(NP.densify(tr["pts"]), x, y, yaw=yaw)
        if len(path) < 2:
            return
        path = self.end_pose(list(path))
        msg = Path()
        msg.header.frame_id = "map"
        msg.header.stamp = self.get_clock().now().to_msg()
        for px, py, pt in path:
            ps = PoseStamped()
            ps.header = msg.header
            ps.pose.position.x, ps.pose.position.y = px, py
            ps.pose.orientation.z, ps.pose.orientation.w = math.sin(pt / 2.0), math.cos(pt / 2.0)
            msg.poses.append(ps)
        goal = FollowPath.Goal(path=msg, controller_id=self.controller_id, goal_checker_id=self.goal_checker_id,
                               progress_checker_id=self.progress_checker_id)
        self.seq += 1
        seq = self.seq
        self.goal = {"key": key, "handle": None, "seq": seq, "path": path, "sent_wall": time.monotonic()}
        self.retry_at = None
        self.resend.discard(key)
        self.pub_path.publish(msg)
        length = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(path[:-1], path[1:]))
        self.get_logger().info(f"FollowPath 보냄 ({why}): 점 {len(path)}, 길이 {length:.2f} m")
        self.event("sent", why=why, points=len(path), length_m=round(length, 3), seq=seq)
        self.set_active(True)
        self.client.send_goal_async(goal).add_done_callback(lambda f, seq=seq: self.on_accepted(f, seq))

    def on_accepted(self, future, seq):
        g = self.goal
        try:
            handle = future.result()
        except Exception as e:  # 수락 요청 자체가 깨졌다 (실패로 다시 보낸다)
            if g is not None and g["seq"] == seq:
                self.failed(g["key"], f"FollowPath 수락 요청 오류 {e}", 0)
            return
        if g is None or g["seq"] != seq:  # 그 사이 새 목표를 보냈거나 취소·실패 처리했다. 받아들여졌으면 취소한다
            if handle is not None and handle.accepted:
                handle.cancel_goal_async()
            return
        if handle is None or not handle.accepted:  # controller_server 가 inactive 면 거절한다 (포기 횟수에 넣지 않는다)
            self.goal = None
            self.set_active(False)
            self.retry_at = self.now() + RETRY_S
            self.resend.add(g["key"])
            self.event("rejected", seq=seq)
            self.get_logger().warn(f"FollowPath 거절 (controller_server 가 active 아님). sim {RETRY_S:.0f} s 뒤 다시 묻는다",
                                   throttle_duration_sec=5.0)
            return
        g["handle"] = handle
        handle.get_result_async().add_done_callback(lambda f, seq=seq: self.on_result(f, seq))

    def on_result(self, future, seq):
        g = self.goal
        if g is None or g["seq"] != seq:
            return
        res = future.result()
        if res.status == GoalStatus.STATUS_SUCCEEDED:
            self.goal = None
            self.done[g["key"]] = "succeeded"
            self.set_active(False)
            self.get_logger().info("FollowPath 성공")
            self.event("succeeded", seq=seq)
        elif res.status == GoalStatus.STATUS_CANCELED:
            self.goal = None
            self.set_active(False)
            self.resend.add(g["key"])
            self.event("canceled", seq=seq)
        else:
            self.failed(g["key"], f"FollowPath 실패 (상태 {res.status}, code {res.result.error_code}: {res.result.error_msg})",
                        res.result.error_code)

    def failed(self, key, what, code):
        g, self.goal = self.goal, None
        if g is not None and g["handle"] is not None:
            g["handle"].cancel_goal_async()
        self.set_active(False)
        n = self.fails.get(key, 0) + 1
        self.fails[key] = n
        self.resend.add(key)
        self.event("failed", code=code, tries=n, what=what)
        if n > RETRIES:
            self.done[key] = "abandoned"
            self.get_logger().error(f"{what}. {RETRIES}번 다시 보내도 실패해 이 경로를 포기한다 "
                                    "(새 route 를 정하거나 STOP 뒤 다시 AUTO 하면 다시 보낸다)")
        else:
            self.retry_at = self.now() + RETRY_S
            self.get_logger().warn(f"{what}. sim {RETRY_S:.0f} s 뒤 지금 자리부터 다시 보낸다 ({n}/{RETRIES})")

    def cancel(self, why):
        g, self.goal = self.goal, None
        self.set_active(False)
        if g["handle"] is not None:
            g["handle"].cancel_goal_async()
        self.resend.add(g["key"])
        self.get_logger().info(f"FollowPath 취소 ({why})")
        self.event("cancel", why=why, seq=g["seq"])

    def shutdown(self):
        """다리만 내려가도 controller_server 가 마지막 경로를 따르지 않게 목표를 취소하고 follow_active 를 끈다."""
        if self.goal is not None and self.goal["handle"] is not None:
            self.goal["handle"].cancel_goal_async()
        self.goal = None
        self.set_active(False)


def main():
    signal.signal(signal.SIGINT, signal.default_int_handler)
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = Nav2PathBridge()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:
            node.shutdown()
            for _ in range(5):
                rclpy.spin_once(node, timeout_sec=0.02)
        except Exception:  # rclpy 가 이미 닫혔으면 할 일이 없다
            pass
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
