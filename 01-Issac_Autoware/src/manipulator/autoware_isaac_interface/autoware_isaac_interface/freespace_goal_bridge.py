# freespace 지도에서 RViz 목표 (2D Goal Pose·2D Rough Goal Pose) 가 차선 route 로 거절되면 더미 차선 set_route 로 대신 정하는 노드
"""RViz 목표 → freespace route 다리.

공간 제약 지도 (make_freespace_map, drive_goals.yaml 의 planner: freespace) 는 병원 안을 parking_lot 으로 덮고 차선은 건물 밖
더미 road lanelet 하나 (route_lanelet_id) 만 둔다. RViz 2D Goal Pose (/planning/mission_planning/goal) 와 2D Rough Goal Pose
(/rviz/routing/rough_goal) 는 routing_adaptor (autoware_adapi_adaptors) 가 /api/routing/set_route_points 로 넘기는데, 미션 플래너는
출발·목표에서 20 m 안의 차선만 찾아 (route_handler.cpp getStartRoadLaneletsForCheckpoint·getGoalRoadLaneletForCheckpoint) 더미
차선에서 먼 곳 (서쪽 홀 등) 은 거절되고 /api/routing/state 가 UNSET 으로 남는다. 그때 drive_test freespace 모드와 같은
/api/routing/set_route (segments = 더미 차선 하나, allow_goal_modification false, frame map) 를 받은 목표 자세로 한 번 부른다.
두 도구 모두 이 요청이다 (goal 수정 허용은 차선 주행의 behavior_path_planner 만 읽고 parking 의 freespace_planner 는 읽지 않는다).

판단: 목표를 받고 decide_after 뒤 (routing_adaptor 의 clear → set_route_points 가 끝날 시간) 부터 아래 순서로 정한다.
    SET    목표 뒤에 UNSET 을 거친 SET (목표 때 이미 UNSET 이었거나 그 뒤 UNSET 을 받았을 때) 이면 차선 route 가 받아들여졌으니
           부르지 않는다. 그 뒤 AUTO 를 눌렀어도 차는 그 route 로 맞게 달리므로 그대로 둔다.
    AUTONOMOUS  넘기지 않고 STOP 뒤 다시 찍으라고 경고하고 버린다 (아래).
    UNSET  SETTLE 동안 이어진 UNSET 이면 set_route 를 한 번 부르고 결과를 로그로 낸다. 실패해도 다시 부르지 않는다 (같은 요청은
           같은 이유로 다시 실패한다). 방금 UNSET 이 됐으면 (미션 플래너 초기화·clear 거절로 판단 시각 뒤에 늦게 온 UNSET)
           routing_adaptor 가 아직 목표를 쥐고 다음 틱에 set_route_points 를 부르므로 그 호출이 끝나기를 기다린다
           (UNSET 이 decide_timeout 안에 왔으면 이 기다림은 decide_timeout 을 넘겨도 이어간다).
    그 밖  ARRIVED·CHANGING·UNKNOWN·수신 없음·UNSET 을 거치지 않은 SET (routing_adaptor 가 앞 route 를 아직 안 지웠다) 은 바뀌는
           중으로 보고 decide_timeout 까지 기다린 뒤 경고하고 버린다.
    새 목표가 오면 앞 목표는 버린다 (routing_adaptor 도 마지막 목표만 보낸다). sim 시간이 되감기면 (Isaac 재시작) 대기 목표를 경고하고
    버린다 (시간이 따라온 뒤 지금 찍지 않은 목표로 부르지 않게).
AUTONOMOUS 중에 온 목표는 넘기지 않고 STOP 뒤 다시 찍으라고 경고한다 (받을 때와 판단할 때 둘 다 본다). AD API 는 AUTONOMOUS
(Autoware 제어) 이고 차가 1 s 넘게 서 있지 않으면 clear_route 를 거절해 (default_adapi routing.cpp on_clear_route,
stop_check_duration 1.0) route 가 SET 으로 남고, set_route 는 UNSET 이 아니면 'The route is already set.' 으로 거절된다.
차가 서 있어 clear 가 받아들여졌을 때 set_route 는 운전 모드를 보지 않으므로 AUTONOMOUS 그대로 새 A* 경로로 바로 출발한다.
계획을 보고 AUTO 를 누르는 순서 (drive_test 와 같다) 를 지키도록 넘기지 않는다.
drive_goals 가 없거나 planner 가 freespace 가 아니거나 route_lanelet_id 가 없으면 (차선 지도) 구독·서비스 없이 아무것도 하지 않는다.
"""
import math
import os
import signal

import rclpy
import yaml
from autoware_adapi_v1_msgs.msg import OperationModeState, RoutePrimitive, RouteSegment, RouteState
from autoware_adapi_v1_msgs.srv import SetRoute
from geometry_msgs.msg import PoseStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.signals import SignalHandlerOptions

ROUTE = {0: "UNKNOWN", 1: "UNSET", 2: "SET", 3: "ARRIVED", 4: "CHANGING"}
CHECK_PERIOD = 0.1  # [s] 판단 시각이 됐는지 보는 주기 (노드 시계)
# [s] UNSET 이 이만큼 이어져야 부른다 (routing_adaptor 3 틱). adaptor 는 목표를 쥔 채 UNSET 을 보면 다음 5 Hz 틱 (0.2 s 안) 에
# set_route_points 를 부르고, 실패하면 AD API 가 UNSET 을 다시 낸다 (미션 플래너 ROUTING → UNSET). 판단 시각 뒤에 늦게 UNSET 이 되면
# 그 호출이 끝나기를 기다린다. 먼저 부르면 adaptor 가 다음 틱에 브리지 route 를 SET 으로 보고 지운 뒤 set_route_points 가 실패해
# route 가 UNSET 으로 남는다
SETTLE = 0.6
GOAL_TOPICS = ("/planning/mission_planning/goal", "/rviz/routing/rough_goal")  # RViz 2D Goal Pose, 2D Rough Goal Pose


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class FreespaceGoalBridge(Node):
    def __init__(self):
        super().__init__("freespace_goal_bridge")
        path = os.path.expanduser(self.declare_parameter("drive_goals", "").value)
        # routing_adaptor 는 5 Hz 타이머 (노드 시계) 에서 목표 뒤 대기 수가 3 (request_state_machine.hpp
        # g_waiting_count_from_last_request) 이 되는 둘째 틱 (목표 뒤 0.2~0.4 s) 에 route 가 있으면 clear, 없으면 set_route_points 를
        # 부르고, clear 응답과 UNSET 을 받은 다음 틱 (~0.6 s, 응답이 한 틱 늦으면 ~0.8 s) 에 set_route_points 를 부른다.
        # 미션 플래너 응답과 상태 발행 여유로 틱 3개 넘게 더해 1.5 s 로 둔다 (use_sim_time 이면 둘 다 sim 시간이다)
        self.decide_after = self.declare_parameter("decide_after", 1.5).value
        # 바뀌는 중 (ARRIVED·CHANGING·수신 없음 등) 이거나 UNSET 이 늦을 때 (미션 플래너 초기화, clear 거절) 기다리는 상한 (adaptor 25 틱)
        self.decide_timeout = self.declare_parameter("decide_timeout", 5.0).value
        plan = None
        if os.path.isfile(path):
            with open(path) as f:
                plan = yaml.safe_load(f) or {}
        if plan is None or plan.get("planner") != "freespace" or plan.get("route_lanelet_id") is None:
            why = "파일 없음" if plan is None else f"planner {plan.get('planner')}, route_lanelet_id {plan.get('route_lanelet_id')}"
            self.get_logger().info(f"freespace 지도가 아니라 아무것도 하지 않는다 (drive_goals {path}: {why})")
            return
        self.route_id = int(plan["route_lanelet_id"])
        self.route = self.mode = None  # 마지막 /api/routing/state, /api/operation_mode/state
        self.route_t = None  # 마지막 /api/routing/state 를 받은 노드 시각
        self.pending = None  # 판단을 기다리는 목표 {pose, where, t, unset (목표 때나 그 뒤 UNSET 을 봤나)}
        latched = QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL)  # depth 10: 빨리 바뀌어도 UNSET 을 놓치지 않게
        for topic in GOAL_TOPICS:  # RViz SetGoal·RouteTool 과 같은 QoS (Reliable·Volatile·depth 5)
            self.create_subscription(PoseStamped, topic, self.on_goal, 5)
        self.create_subscription(RouteState, "/api/routing/state", self.on_route, latched)
        self.create_subscription(OperationModeState, "/api/operation_mode/state", self.on_mode, latched)
        self.client = self.create_client(SetRoute, "/api/routing/set_route")
        self.create_timer(CHECK_PERIOD, self.on_timer)
        self.get_logger().info(f"freespace 지도: RViz 목표 (2D Goal Pose·2D Rough Goal Pose) 를 {self.decide_after:.1f} s 뒤 route "
                               f"상태로 보고 UNSET 이면 더미 차선 {self.route_id} 로 set_route 한다 (바뀌는 중이면 "
                               f"{self.decide_timeout:.1f} s 까지 기다린다)")

    def on_mode(self, msg):
        self.mode = msg.mode

    def on_route(self, msg):
        self.route, self.route_t = msg.state, self.get_clock().now()
        if self.pending is not None and msg.state == RouteState.UNSET:
            self.pending["unset"] = True

    def on_goal(self, msg):
        p = msg.pose.position
        where = f"({p.x:.2f}, {p.y:.2f}, {math.degrees(yaw_of(msg.pose.orientation)):.1f}deg)"
        if self.pending is not None:
            self.get_logger().info(f"판단 전에 새 목표 {where} 가 와서 앞 목표 {self.pending['where']} 를 버린다")
        self.pending = None
        if msg.header.frame_id != "map":
            self.get_logger().warn(f"목표 {where} 의 frame 이 '{msg.header.frame_id}' 라 넘기지 않는다 (map 만 받는다)")
            return
        if self.mode == OperationModeState.AUTONOMOUS:
            self.warn_autonomous(where)
            return
        self.pending = {"pose": msg.pose, "where": where, "t": self.get_clock().now(), "unset": self.route == RouteState.UNSET}
        self.get_logger().info(f"목표 {where}: {self.decide_after:.1f} s 뒤 route 상태를 본다")

    def warn_autonomous(self, where):
        self.get_logger().warn(f"AUTONOMOUS 중이라 목표 {where} 를 set_route 로 넘기지 않는다 (주행 중에는 route 를 바꾸지 않는다). "
                               "STOP 을 누른 뒤 목표를 다시 찍어라")

    def on_timer(self):
        c = self.pending
        if c is None:
            return
        now = self.get_clock().now()
        waited = (now - c["t"]).nanoseconds * 1.0e-9
        if waited < 0.0:  # sim 시간이 되감겼다 (Isaac 재시작)
            self.pending = None
            self.get_logger().warn(f"목표 {c['where']}: sim 시간이 되감겨 버린다. 목표를 다시 찍어라")
            return
        if waited < self.decide_after:
            return
        if self.route == RouteState.SET and c["unset"]:
            self.pending = None
            self.get_logger().info(f"목표 {c['where']}: 차선 route 가 받아들여져 (SET) set_route 를 부르지 않는다")
        elif self.mode == OperationModeState.AUTONOMOUS:
            self.pending = None
            self.warn_autonomous(c["where"])
        elif self.route == RouteState.UNSET:
            # 방금 UNSET 이 됐으면 routing_adaptor 의 set_route_points 가 끝나기를 기다린다 (음수는 되감기 전에 받은 오래된 UNSET)
            if 0.0 <= (now - self.route_t).nanoseconds * 1.0e-9 < SETTLE:
                return
            self.pending = None
            self.set_route(c)
        elif waited >= self.decide_timeout:
            self.pending = None
            state = "수신 없음" if self.route is None else ROUTE.get(self.route, str(self.route))
            self.get_logger().warn(f"목표 {c['where']}: {self.decide_timeout:.1f} s 안에 route 상태가 정해지지 않아 버린다 (상태 {state}"
                                   f"{'' if c['unset'] else ', 목표 뒤 UNSET 없음'}). 상태를 확인하고 다시 찍어라")

    def set_route(self, c):
        if not self.client.service_is_ready():
            self.get_logger().warn(f"목표 {c['where']}: /api/routing/set_route 서비스가 없어 넘기지 못했다. AD API 가 뜬 뒤 목표를 다시 찍어라")
            return
        req = SetRoute.Request()  # drive_test Freespace.route_request 와 같은 요청 (header 는 frame map, stamp 0)
        req.header.frame_id = "map"
        req.option.allow_goal_modification = False
        req.goal = c["pose"]
        req.segments = [RouteSegment(preferred=RoutePrimitive(id=self.route_id, type="lane"), alternatives=[])]
        self.get_logger().info(f"목표 {c['where']}: 차선 route 가 없어 (UNSET) 더미 차선 {self.route_id} 로 set_route 를 부른다")
        self.client.call_async(req).add_done_callback(lambda future: self.on_set_route(future, c["where"]))

    def on_set_route(self, future, where):
        status = future.result().status
        if status.success:
            self.get_logger().info(f"목표 {where}: set_route 성공. Parking 경로가 보이면 OperationMode 패널의 AUTO 를 눌러라. 몇 초 안에 "
                                   "경로가 없으면 freespace_planner 로그 (Can't find goal) 를 보고 다른 목표를 찍어라")
        else:
            self.get_logger().warn(f"목표 {where}: set_route 실패 (code {status.code}, '{status.message}'). 다시 시도하지 않는다. "
                                   "목표를 다시 찍어라")


def main():
    # lidar_converter 와 같다. rclpy 가 SIGINT 를 가로채면 context 가 먼저 닫히므로 직접 받고, 메시지가 없어도 (sim 시계가 멈춰
    # 타이머가 서도) 벽시계 0.5 s 마다 깨어나 KeyboardInterrupt 를 받게 한다
    signal.signal(signal.SIGINT, signal.default_int_handler)
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = FreespaceGoalBridge()
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.5)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        # 터미널 Ctrl-C 는 launch 와 노드에 함께 가고 launch 가 SIGINT 를 한 번 더 보낸다. 정리 중 두 번째 SIGINT 로 끊기지 않게 한다
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
