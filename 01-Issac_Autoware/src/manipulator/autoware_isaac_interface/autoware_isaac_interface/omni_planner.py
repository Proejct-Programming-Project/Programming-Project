# freespace_planner 자리에서 지도 전체 격자의 방향 없는 최단 경로 (omni_astar) 로 parking 궤적을 내는 노드 (런치 controller:=nav2 planner:=omni)
"""제자리 회전 로봇용 계획 (계획 2026-12-02 C). yaw_first_planner 와 같은 입력·출력·주기·완료 규칙이고 (그 클래스를 이어 쓴다),
계획만 omni_astar.OmniMap.plan 이다.

- 격자는 costmap_generator 창 (70 m) 이 아니라 lanelet2 지도 (lanelet2_map_path) 의 parking_lot 직사각형 전체다 (같은 0.2 m 격자 규칙).
  그래서 먼 목적지도 한 구간으로 계획한다. 인식이 꺼진 정적 지도라 창 격자는 받기만 하고 (data_ready) 계획에 쓰지 않는다.
- 궤적 yaw 는 경로 접선이다. 출발 방향은 Nav2 Rotation Shim 이 제자리에서 맞추고, 도착 방향 (goal yaw) 은 nav2_path_bridge
  (goal_yaw_from_route) 가 끝 자세를 바꿔 RPP 가 끝에서 제자리 회전으로 맞춘다. 그래서 완료 판정 yaw 는 끝 접선이나 goal yaw
  가운데 하나와 90° 안이면 된다.
- 같은 입력 (goal xy, 출발 1 cm) 으로 실패했으면 다시 계획하지 않는다 (격자가 고정이라 같은 답이다). 새 route 면 다시 한다.
- 로그 문구 'Can't find goal' 은 freespace·yaw_first 와 같다 (drive_test·goal_web 이 노드 이름 omni_planner 로 거른다).
- 지도 폴더에 road_lanes.yaml (make_freespace_map spec road_lanes) 이 있으면 바깥 순환로 우측통행 차로 모드로 계획한다 (12-06).
  차로 마디 벽 거리나 광장 연결이 이 지도와 맞지 않으면 오류로 끝낸다 (make_freespace_map --lanes-only 로 다시 쓴다).
"""
import math
import os
import signal

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.signals import SignalHandlerOptions

from autoware_isaac_interface import omni_astar as O
from autoware_isaac_interface.road_lanes import LANES_FILE, RoadLanes
from autoware_isaac_interface.yaw_first_planner import FAIL_POS_M, YawFirstPlanner, wrap


class OmniPlanner(YawFirstPlanner):
    def __init__(self, omni_map=None):
        super().__init__(planner=True, name="omni_planner")  # HeadingAstar 를 만들지 않는다
        osm = self.declare_parameter("lanelet2_map_path", "").value
        if omni_map is None:
            if not osm:
                raise SystemExit("omni_planner: lanelet2_map_path 가 비었다")
            lanes = RoadLanes.load(os.path.dirname(osm))  # 지도 폴더에 차로 파일이 있으면 우측통행 (12-06)
            try:
                omni_map = O.OmniMap.from_osm(osm, lanes=lanes)
            except ValueError as e:  # parking_lot 이 없거나 기운 지도 (차선 지도·holonomic_test). 기본이 omni 라 흔하다 (12-02)
                self.get_logger().error(f"이 지도는 omni 로 계획할 수 없다 ({e}). parking 계획이 필요하면 planner:=freespace 로 다시 띄운다")
                raise SystemExit(1)
            if lanes is not None and (omni_map.lane_clear_min < O.CLEARANCE_M
                                      or not (omni_map.link_counts["merge"] and omni_map.link_counts["exit"])):
                self.get_logger().error(f"차로 파일 {os.path.join(os.path.dirname(osm), LANES_FILE)} 이 이 지도와 맞지 않는다 (차로 마디 "
                                        f"벽 거리 최소 {omni_map.lane_clear_min:.2f} m < {O.CLEARANCE_M} 또는 광장 연결 "
                                        f"{omni_map.link_counts}). make_freespace_map --spec <설계> --lanes-only 로 다시 쓴다")
                raise SystemExit(1)
        self.planner = omni_map
        self.planner.graph(O.GO_M, O.PENALTY)  # 첫 계획이 그래프 만들기 시간을 쓰지 않게
        self.goal_yaw = None
        L = omni_map.lanes
        lanes_txt = (f", 바깥 도로 우측통행 (차로 마디 {L.n} × 2, 곧은 {int(L.straight.sum())}, 광장 연결 {omni_map.link_counts}, "
                     f"마디 벽 최소 {omni_map.lane_clear_min:.2f} m)" if L is not None else ", 차로 없음")
        self.get_logger().info(f"omni 계획기: 지도 {osm or '(주어짐)'}, 격자 {omni_map.shape}, 여유 {O.CLEARANCE_M} m, "
                               f"원호 {O.RADIUS_M} m{lanes_txt}")

    def heading_ok(self, yaw, tyaw):
        return any(abs(wrap(yaw - h)) < math.pi / 2 for h in (tyaw, self.goal_yaw) if h is not None)

    def plan(self):
        x, y, z, yaw = self.current()
        gx, gy, gyaw, gframe = self.goal
        if gframe != self.odom.header.frame_id:
            self.get_logger().error(f"frame 이 다르다 (odom {self.odom.header.frame_id}, goal {gframe}). 계획하지 않는다",
                                    throttle_duration_sec=5.0)
            self.reset()
            return
        if not all(math.isfinite(v) for v in (x, y, yaw, gx, gy, gyaw)):
            self.get_logger().info("Can't find goal: 로봇 자세나 goal 이 유한하지 않다", throttle_duration_sec=1.0)
            self.reset()
            return
        key = (round(gx, 3), round(gy, 3), round(x / FAIL_POS_M), round(y / FAIL_POS_M))
        if key == self.failed_key:
            self.get_logger().info("같은 입력 (goal·로봇 자리) 으로 이미 실패해 다시 계획하지 않는다. 목표를 다시 주거나 "
                                   "로봇을 옮기면 다시 계획한다", throttle_duration_sec=5.0)
            self.reset()
            return
        try:
            r = self.planner.plan((x, y), (gx, gy))
        except Exception as e:  # 계획 예외도 실패로 끝내고 노드는 산다 (담지 않는다)
            self.get_logger().info(f"Can't find goal: {e!r}")
            self.reset()
            return
        if not r["ok"]:
            self.get_logger().info(f"Can't find goal: {r['error']}")
            self.failed_key = key
            self.reset()
            return
        self.failed_key = None
        self.goal_yaw = gyaw
        v = self.p["waypoints_velocity"] / 3.6
        arr = r["arr"]
        self.traj = [(float(p[0]), float(p[1]), z, float(p[2]), v) for p in arr]
        self.reversing = []
        self.prev_target = 0
        self.target = self.next_target(0)
        lane_txt = ""
        if "crossings" in r:  # 차로 모드
            lc = r["lane_check"]
            lane_txt = f", 가운데선 건넘 {r['crossings']}, 차로 위반 {lc['wrong_way']}+{lc['off_band']}"
            if lc["wrong_way"] or lc["off_band"]:
                self.get_logger().warn(f"omni 계획이 차로 규칙을 어긴다 (역주행 {lc['wrong_way']}, 띠 밖 {lc['off_band']}, 처음 {lc['worst']})")
        self.get_logger().info(f"omni 계획: 길이 {r['length_m']:.2f} m, 원호 {r['corners']} (최소 반지름 {r['r_min']}), "
                               f"벽 최소 {r['clear_min_m']:.2f} m, 출발 회전 {math.degrees(wrap(arr[0][2] - yaw)):+.0f}°, "
                               f"끝 회전 {math.degrees(wrap(gyaw - arr[-1][2])):+.0f}°, {r['plan_s']:.2f} s{lane_txt}")


def main():
    signal.signal(signal.SIGINT, signal.default_int_handler)
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = OmniPlanner()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
