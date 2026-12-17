# 측위 모드에 맞는 길로 로봇을 한 자세에 두고 (Isaac 순간 이동 + 측위 다시 맞춤) 멈춤·측위 일치까지 기다리는 도구 (반복 주행 시험의 출발점 되돌리기)
"""사용: ros2 run autoware_isaac_interface set_pose X Y YAW_DEG   (ROS_DOMAIN_ID 는 Autoware 와 같게, STOP 상태에서)

truth  /api/localization/initialize 에 자세를 준다 → pose_initializer 의 /initialpose3d 로 isaac_interface 가 Isaac 로봇을 옮긴다.
ndt    /initialpose (frame map) 를 낸다 → isaac_interface 가 Isaac 로봇을 옮기고, 옮긴 자리 새 스캔으로 측위를 다시 초기화한다
       (pose_estimate_teleport 기본 true, AUTONOMOUS 중에는 옮기지 않는다).
측위 모드는 drive_test 와 같이 NDT pose 발행자 유무로 정한다.
정답 (/isaac/odom) 이 목표 0.05 m·1° 안에서 1 s (sim) 멈추고, 측위 상태가 INITIALIZED 이며 추정 (/localization/kinematic_state) 이
정답과 0.05 m·1° 안이면 종료 코드 0. 시간 초과는 1, 서비스·토픽 없음은 2.
"""
import argparse
import math
import sys
import time

import rclpy
from autoware_adapi_v1_msgs.msg import LocalizationInitializationState
from autoware_adapi_v1_msgs.srv import InitializeLocalization
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from rclpy.qos import DurabilityPolicy, QoSProfile

NDT_POSE = "/localization/pose_estimator/pose_with_covariance"  # drive_test NDT 와 같은 판별
NEAR_M, NEAR_DEG, HOLD_S = 0.05, 1.0, 1.0


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def near(p, x, y, yaw):
    dyaw = (yaw_of(p.orientation) - yaw + math.pi) % (2.0 * math.pi) - math.pi
    return math.hypot(p.position.x - x, p.position.y - y) < NEAR_M and abs(math.degrees(dyaw)) < NEAR_DEG


def place(node, x, y, yaw_deg, timeout=60.0):
    """로봇을 (x, y, yaw) 에 두고 멈춤·측위 일치까지 기다린다. (종료 코드 0·1·2, 설명). 이 node 를 그 자리에서 spin 한다
    (pick_mission 이 자기 node 로 부른다)."""
    yaw = math.radians(yaw_deg)
    st = {"odom": None, "kin": None, "init": None, "since": None}
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    subs = [node.create_subscription(Odometry, "/isaac/odom", lambda m: st.__setitem__("odom", m), 10),
            node.create_subscription(Odometry, "/localization/kinematic_state", lambda m: st.__setitem__("kin", m), 10),
            node.create_subscription(LocalizationInitializationState, "/api/localization/initialization_state",
                                     lambda m: st.__setitem__("init", m.state), latched)]
    cli = node.create_client(InitializeLocalization, "/api/localization/initialize")
    pub = node.create_publisher(PoseWithCovarianceStamped, "/initialpose", 1)
    try:
        end = time.monotonic() + 20.0
        while (st["odom"] is None or not cli.service_is_ready()) and time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.1)
        if st["odom"] is None or not cli.service_is_ready():
            return 2, "/isaac/odom 이나 /api/localization/initialize 가 없다"
        mode = "ndt" if node.count_publishers(NDT_POSE) else "truth"
        p = PoseWithCovarianceStamped()
        p.header.stamp, p.header.frame_id = st["odom"].header.stamp, "map"
        p.pose.pose.position.x, p.pose.pose.position.y = x, y
        p.pose.pose.orientation.z, p.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        for i in (0, 7, 35):
            p.pose.covariance[i] = 0.01
        for i in (14, 21, 28):
            p.pose.covariance[i] = 1.0e-4
        if mode == "truth":
            fut = cli.call_async(InitializeLocalization.Request(pose=[p]))
            end = time.monotonic() + 30.0
            while not fut.done() and time.monotonic() < end:
                rclpy.spin_once(node, timeout_sec=0.05)
            res = fut.result() if fut.done() else None
            print(f"[set_pose] truth 초기화 응답 {'시간 초과' if res is None else res.status.success}", flush=True)
        else:
            for _ in range(int(1.0 / 0.05)):  # 구독이 이어질 시간을 주고 한 번 낸다
                rclpy.spin_once(node, timeout_sec=0.05)
            pub.publish(p)
            print("[set_pose] ndt /initialpose 를 냈다 (isaac_interface 가 옮기고 측위를 다시 맞춘다)", flush=True)

        def done():
            m, k = st["odom"], st["kin"]
            t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            still = math.hypot(m.twist.twist.linear.x, m.twist.twist.linear.y) < 0.01 and abs(m.twist.twist.angular.z) < 0.01
            ok = near(m.pose.pose, x, y, yaw) and still and st["init"] == LocalizationInitializationState.INITIALIZED and k is not None
            if ok:
                gp = m.pose.pose
                ok = near(k.pose.pose, gp.position.x, gp.position.y, yaw_of(gp.orientation))
            st["since"] = (st["since"] if st["since"] is not None else t) if ok else None
            return st["since"] is not None and t - st["since"] >= HOLD_S

        end = time.monotonic() + timeout
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.05)
            if done():
                gp, kp = st["odom"].pose.pose, st["kin"].pose.pose
                return 0, (f"{mode} 자세 ({gp.position.x:.3f}, {gp.position.y:.3f}, {math.degrees(yaw_of(gp.orientation)):.1f}°) 1 s 정지, "
                           f"추정과 차 {math.hypot(kp.position.x - gp.position.x, kp.position.y - gp.position.y):.4f} m")
        return 1, f"{timeout:.0f} s 안에 목표 자세·정지·측위 일치를 못 봤다 (init={st['init']})"
    finally:
        for sub in subs:
            node.destroy_subscription(sub)
        node.destroy_client(cli)
        node.destroy_publisher(pub)


def main():
    ap = argparse.ArgumentParser(description="로봇을 한 자세에 두고 멈춤·측위 일치까지 기다린다")
    ap.add_argument("x", type=float)
    ap.add_argument("y", type=float)
    ap.add_argument("yaw_deg", type=float)
    ap.add_argument("--timeout", type=float, default=60.0, help="[wall s]")
    args, _ = ap.parse_known_args()
    rclpy.init()
    node = rclpy.create_node("set_pose")
    code, msg = place(node, args.x, args.y, args.yaw_deg, args.timeout)
    print(f"[set_pose] {msg}", flush=True)
    sys.exit(code)


if __name__ == "__main__":
    main()
