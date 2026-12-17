# Isaac Sim 정답 odom 을 Autoware 입력으로, Autoware 제어 명령을 Isaac 몸체 속도로 바꾸는 노드 (simple_planning_simulator 대체)
"""Isaac Sim ↔ Autoware 변환 노드.

Isaac (manual_control.py --ros2 --no-tf) 쪽:
    /isaac/odom (nav_msgs/Odometry, 정답 pose·몸체 속도) 를 받고
    /isaac/cmd_vel (geometry_msgs/Twist, 몸체 속도) 와 /isaac/teleport (geometry_msgs/Pose) 를 보낸다.
Autoware 쪽 (simple_planning_simulator 와 같은 토픽):
    /localization/kinematic_state, /localization/acceleration, /tf map→base_link, /sensing/imu/imu_data,
    /vehicle/status/* 를 내고, /control/command/* 와 /initialpose3d 를 받고, /control/control_mode_request 를 제공한다.
localization_mode
    truth  위 측위 출력을 Isaac 정답으로 내고, /initialpose3d 를 받으면 Isaac 로봇을 옮긴다 (기본).
    ndt    측위 출력 (kinematic_state·acceleration·TF) 은 ekf_localizer·stop_filter·twist2accel 이 낸다. /initialpose3d 는 NDT 가
           맞춘 추정이라 정답 로봇을 옮기면 안 되므로 구독하지 않는다. IMU·차량 상태·명령 변환·자동 초기화는 같다.
           pose_estimate_teleport (기본 true) 면 RViz 2D Pose Estimate 가 낸 원래 자세 (/initialpose) 로 Isaac 로봇을 옮기고,
           옮긴 자리의 새 스캔이 들어온 뒤 (멈춘 채 sim REINIT_SETTLE_S) 정답 자세로 측위를 다시 초기화한다. 클릭과 함께 Autoware
           initial_pose_adaptor 가 옛 스캔으로 맞춘 결과를 덮는다. AUTONOMOUS 중에는 옮기지 않는다 (drive_test 는 /initialpose 를
           내지 않아 측정과 무관하다).
명령 변환 (command_mode=ackermann, M1 가상 Ackermann): vx = v, ωz = v·tan(δ)/wheel_base.
    v 는 control_cmd 의 가속도를 적분한 속도다 (실차·planning simulator 기본 모델처럼 가속도를 따른다).
    목표 속도 칸만 따르면 PID 가 정지점 0.49 m 앞에서 STOPPING(가속도만 내는 부드러운 정지)으로 바뀔 때
    그 자리에 바로 서서 goal 을 0.40 m 남기고 멈췄다 (2026-10-18 측정).
명령 변환 (command_mode=nav2, 런치 controller:=nav2). Nav2 controller_server (/nav2/cmd_vel, TwistStamped) 를 sim 30 Hz 로
    중재해 /isaac/cmd_vel 로 낸다 (nav2_arbiter). Autoware gate 의 control_cmd 는 조향 보고와 생존 신호로만 쓴다 (그림자 MPC+PID).
    허가 조건·제한·감속은 nav2_arbiter 설명에 있고, 지금 출처를 /isaac/cmd_source (String, 바뀔 때만, latched) 로 낸다.
    실험 파라미터 nav2_drive_speed·nav2_wz_inplace·nav2_wz_drive (런치 drive_speed·wz_inplace·wz_drive, -1 이면 지금 상한) 로
    중재기의 직진·제자리·주행 ωz 상한을 바꾼다 (12-09, nav2_arbiter.caps_from).
"""
import json
import math
import signal

import rclpy
from autoware_adapi_v1_msgs.msg import LocalizationInitializationState, MrmState, OperationModeState
from autoware_adapi_v1_msgs.srv import InitializeLocalization
from autoware_control_msgs.msg import Control
from autoware_planning_msgs.msg import Trajectory
from autoware_vehicle_msgs.msg import (
    ControlModeReport,
    GearCommand,
    GearReport,
    HazardLightsCommand,
    HazardLightsReport,
    SteeringReport,
    TurnIndicatorsCommand,
    TurnIndicatorsReport,
    VelocityReport,
)
from autoware_vehicle_msgs.srv import ControlModeCommand
from geometry_msgs.msg import AccelWithCovarianceStamped, Pose, PoseWithCovarianceStamped, TransformStamped, Twist, TwistStamped
from nav_msgs.msg import Odometry
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import Imu
from std_msgs.msg import Bool, String
from tf2_ros import TransformBroadcaster
from tier4_control_msgs.msg import IsPaused
from tier4_vehicle_msgs.msg import VehicleEmergencyStamped

from autoware_isaac_interface import arm_state, nav2_arbiter

COV_XYZ = (0, 7, 14)  # 6x6 공분산의 x·y·z 대각 위치
COV_YAW = 35
REINIT_SETTLE_S = 0.5  # [sim s] teleport 가 끝난 뒤 측위를 다시 맞추기 전에 기다릴 시간 (LiDAR 10 Hz 새 스캔 약 5장)
REINIT_ARRIVE_S = 3.0  # [sim s] teleport 요청 뒤 이 안에 찍은 자리 (5 cm·1°) 로 오지 않으면 다시 맞추지 않는다
REINIT_TRIES = 3
NAV2_RATE_HZ = 30.0  # [sim Hz] nav2 중재 주기 (gate control_cmd 33 Hz, Nav2 controller 20 Hz)


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def sec_of(stamp):
    return stamp.sec + stamp.nanosec * 1.0e-9


class IsaacInterface(Node):
    def __init__(self):
        super().__init__("autoware_isaac_interface")
        self.wheel_base = self.declare_parameter("wheel_base", 0.40).value  # vehicle_info.param.yaml 에서 받는다
        self.max_steer = self.declare_parameter("max_steer_angle", 0.70).value
        self.command_mode = self.declare_parameter("command_mode", "ackermann").value
        self.auto_initialize = self.declare_parameter("auto_initialize", True).value
        self.lowpass = self.declare_parameter("accel_lowpass_gain", 0.5).value
        self.pose_cov = self.declare_parameter("pose_covariance", 1.0e-4).value
        self.max_speed_gap = self.declare_parameter("max_speed_gap", 0.3).value
        self.localization_mode = self.declare_parameter("localization_mode", "truth").value
        pose_estimate_teleport = self.declare_parameter("pose_estimate_teleport", True).value
        if self.command_mode not in ("ackermann", "nav2"):
            raise ValueError(f"command_mode '{self.command_mode}' 는 ackermann 또는 nav2 다")
        self.nav2 = self.command_mode == "nav2"
        if self.localization_mode not in ("truth", "ndt"):
            raise ValueError(f"localization_mode '{self.localization_mode}' 는 truth 또는 ndt 다")
        self.truth = self.localization_mode == "truth"
        self.estimate_teleport = not self.truth and pose_estimate_teleport  # truth 는 늘 /initialpose3d 로 옮긴다

        self.mode = ControlModeReport.AUTONOMOUS  # simple_planning_simulator 와 같은 시작값
        self.steer = 0.0  # 가상 조향각. 지연 없이 명령값을 그대로 보고한다 (M1)
        self.gear = GearReport.DRIVE
        self.turn = TurnIndicatorsReport.DISABLE
        self.hazard = HazardLightsReport.DISABLE
        self.odom = None
        self.v_cmd = None  # 가속도를 적분한 몸체 전진 속도 명령. None 이면 다음 명령 때 실제 속도에서 다시 시작
        self.t_ctrl = None  # 마지막 control_cmd stamp [s]
        self.prev = None  # (t, vx, vy, wz) 가속도 유한차분용
        self.acc = [0.0, 0.0, 0.0]
        self.init_state = LocalizationInitializationState.UNKNOWN
        self.init_pending = False
        self.op_mode = None  # /api/operation_mode/state 의 mode (ndt teleport 거절 판단)
        self.aw_control = False  # /api/operation_mode/state 의 is_autoware_control_enabled (nav2 허가)
        self.reinit = None  # ndt 2D Pose Estimate 뒤 다시 초기화 대기 {x, y, yaw, t0, arrived, tries}
        self.arm_state = None  # /isaac/arm/status 의 팔 상태 (pick_scene). 받은 적이 없으면 None (manual_control, 인터록 없음)
        self.mode_before_arm = None  # 팔이 STOWED 를 벗어날 때의 차량 제어 모드 (STOWED 로 돌아오면 되돌린다)

        if self.truth:  # ndt 모드에서는 stop_filter·twist2accel·ekf_localizer 가 낸다
            self.pub_kin = self.create_publisher(Odometry, "/localization/kinematic_state", 1)
            self.pub_acc = self.create_publisher(AccelWithCovarianceStamped, "/localization/acceleration", 1)
            self.tf = TransformBroadcaster(self)
        if self.truth or self.estimate_teleport:
            self.pub_teleport = self.create_publisher(Pose, "/isaac/teleport", 1)
        self.pub_imu = self.create_publisher(Imu, "/sensing/imu/imu_data", 1)
        self.pub_vel = self.create_publisher(VelocityReport, "/vehicle/status/velocity_status", 1)
        self.pub_steer = self.create_publisher(SteeringReport, "/vehicle/status/steering_status", 1)
        self.pub_gear = self.create_publisher(GearReport, "/vehicle/status/gear_status", 1)
        self.pub_turn = self.create_publisher(TurnIndicatorsReport, "/vehicle/status/turn_indicators_status", 1)
        self.pub_hazard = self.create_publisher(HazardLightsReport, "/vehicle/status/hazard_lights_status", 1)
        self.pub_mode = self.create_publisher(ControlModeReport, "/vehicle/status/control_mode", 1)
        self.pub_cmd = self.create_publisher(Twist, "/isaac/cmd_vel", 1)

        self.create_subscription(Odometry, "/isaac/odom", self.on_odom, 10)
        self.create_subscription(Control, "/control/command/control_cmd", self.on_control, 1)
        self.create_subscription(GearCommand, "/control/command/gear_cmd", self.on_gear, 1)
        self.create_subscription(TurnIndicatorsCommand, "/control/command/turn_indicators_cmd", self.on_turn, 1)
        self.create_subscription(HazardLightsCommand, "/control/command/hazard_lights_cmd", self.on_hazard, 1)
        self.create_subscription(String, "/isaac/arm/status", self.on_arm_status, 1)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        if self.truth:
            self.create_subscription(PoseWithCovarianceStamped, "/initialpose3d", self.on_initialpose, 1)
        elif self.estimate_teleport:  # RViz 2D Pose Estimate 의 원래 자세 (NDT 가 맞춘 /initialpose3d 가 아니다)
            self.create_subscription(PoseWithCovarianceStamped, "/initialpose", self.on_pose_estimate, 1)
        if self.estimate_teleport or self.nav2:
            self.create_subscription(OperationModeState, "/api/operation_mode/state", self.on_op_state, latched)
        if self.nav2:
            self.init_nav2(latched)
        self.create_service(ControlModeCommand, "/control/control_mode_request", self.on_mode_request)
        if self.auto_initialize or self.estimate_teleport:
            self.create_subscription(LocalizationInitializationState, "/api/localization/initialization_state",
                                     self.on_init_state, latched)
            self.init_client = self.create_client(InitializeLocalization, "/api/localization/initialize")
        if self.auto_initialize:
            self.create_timer(1.0, self.try_initialize)
        if self.estimate_teleport:
            self.create_timer(0.1, self.check_reinit)
        self.get_logger().info(f"localization_mode={self.localization_mode} command_mode={self.command_mode} "
                               f"wheel_base={self.wheel_base} max_steer={self.max_steer} auto_initialize={self.auto_initialize}"
                               + ("" if self.truth else f" pose_estimate_teleport={self.estimate_teleport}"))  # truth 는 늘 옮긴다

    # --- Isaac → Autoware ---
    def on_odom(self, msg):
        self.odom = msg
        stamp = msg.header.stamp
        t = stamp.sec + stamp.nanosec * 1.0e-9
        tw = msg.twist.twist
        vx, vy, wz = tw.linear.x, tw.linear.y, tw.angular.z
        if self.prev is not None and t > self.prev[0]:
            dt = t - self.prev[0]
            raw = ((vx - self.prev[1]) / dt, (vy - self.prev[2]) / dt, (wz - self.prev[3]) / dt)
            self.acc = [self.lowpass * a + (1.0 - self.lowpass) * r for a, r in zip(self.acc, raw)]
        elif self.prev is not None and t < self.prev[0]:  # Isaac 재시작으로 시간이 되감겼다
            self.acc = [0.0, 0.0, 0.0]
        self.prev = (t, vx, vy, wz)
        pose = msg.pose.pose
        if self.truth:
            self.publish_truth_localization(stamp, pose, tw)
        self.publish_vehicle(stamp, pose, vx, vy, wz)

    def publish_truth_localization(self, stamp, pose, tw):
        """정답 모드의 측위 출력 (simple_planning_simulator 와 같다)."""
        kin = Odometry()
        kin.header.stamp, kin.header.frame_id, kin.child_frame_id = stamp, "map", "base_link"  # odom 원점 = map 원점
        kin.pose.pose, kin.twist.twist = pose, tw
        for i in (0, 7, COV_YAW):
            kin.pose.covariance[i] = self.pose_cov
            kin.twist.covariance[i] = self.pose_cov
        self.pub_kin.publish(kin)

        tf = TransformStamped()
        tf.header.stamp, tf.header.frame_id, tf.child_frame_id = stamp, "map", "base_link"
        tf.transform.translation.x, tf.transform.translation.y = pose.position.x, pose.position.y
        tf.transform.translation.z = pose.position.z
        tf.transform.rotation = pose.orientation
        self.tf.sendTransform(tf)

        acc = AccelWithCovarianceStamped()
        acc.header.stamp, acc.header.frame_id = stamp, "base_link"
        acc.accel.accel.linear.x, acc.accel.accel.linear.y, acc.accel.accel.angular.z = self.acc
        for i in (0, 7, 14, 21, 28, COV_YAW):
            acc.accel.covariance[i] = 1.0e-3
        self.pub_acc.publish(acc)

    def publish_vehicle(self, stamp, pose, vx, vy, wz):
        """두 모드 공통의 IMU 와 차량 상태."""
        imu = Imu()  # simple_planning_simulator 와 같은 구성 (중력 성분 없음)
        imu.header.stamp, imu.header.frame_id = stamp, "base_link"
        imu.orientation = pose.orientation
        imu.angular_velocity.z = wz
        imu.linear_acceleration.x, imu.linear_acceleration.y = self.acc[0], wz * vx
        for cov in (imu.orientation_covariance, imu.angular_velocity_covariance, imu.linear_acceleration_covariance):
            for i in (0, 4, 8):
                cov[i] = 1.0e-3
        self.pub_imu.publish(imu)

        vel = VelocityReport()
        vel.header.stamp, vel.header.frame_id = stamp, "base_link"
        vel.longitudinal_velocity, vel.lateral_velocity, vel.heading_rate = vx, vy, wz
        self.pub_vel.publish(vel)
        self.pub_steer.publish(SteeringReport(stamp=stamp, steering_tire_angle=self.steer))
        self.pub_gear.publish(GearReport(stamp=stamp, report=self.gear))
        self.pub_turn.publish(TurnIndicatorsReport(stamp=stamp, report=self.turn))
        self.pub_hazard.publish(HazardLightsReport(stamp=stamp, report=self.hazard))
        self.pub_mode.publish(ControlModeReport(stamp=stamp, mode=self.mode))

    # --- Autoware → Isaac ---
    def on_control(self, msg):
        self.steer = max(-self.max_steer, min(self.max_steer, msg.lateral.steering_tire_angle))
        if self.nav2:  # 그림자 MPC+PID 명령은 조향 보고와 Autoware 생존 시각으로만 쓴다 (몸체 명령은 nav2_tick 이 낸다)
            self.t_gate = sec_of(msg.stamp) if (msg.stamp.sec or msg.stamp.nanosec) else self.get_clock().now().nanoseconds * 1.0e-9
            return
        if self.mode != ControlModeReport.AUTONOMOUS:
            self.v_cmd = None
            return  # 수동 모드면 보내지 않는다. Isaac 은 0.5 s 뒤 멈추고 키보드로 몬다
        if msg.stamp.sec == 0 and msg.stamp.nanosec == 0:
            t = self.get_clock().now().nanoseconds * 1.0e-9
        else:
            t = msg.stamp.sec + msg.stamp.nanosec * 1.0e-9
        dt = None if self.t_ctrl is None else t - self.t_ctrl
        if self.v_cmd is None or dt is None or not 0.0 <= dt < 0.2:
            # 처음·끊김·시간 되감김이면 실제 속도에서 다시 적분한다
            self.v_cmd = self.odom.twist.twist.linear.x if self.odom is not None else 0.0
        else:
            self.v_cmd += msg.longitudinal.acceleration * dt  # dt = 0 은 같은 sim tick 의 두 번째 명령 → 그대로
        self.t_ctrl = t
        # 실제 속도에서 max_speed_gap 넘게 벌어지지 않게 묶는다. 막히거나 미끄러져 실제 속도가 못 따라오면 PID 가 계속
        # 가속해 명령이 끝없이 커진다 (2026-10-20 병원 시험에서 0.84 → 5 m/s, ωz 15 rad/s 로 폭주)
        if self.odom is not None:
            v = self.odom.twist.twist.linear.x
            self.v_cmd = min(max(self.v_cmd, v - self.max_speed_gap), v + self.max_speed_gap)
        # 기어 방향으로만 움직인다 (정지 중 음의 가속도 명령이 차를 뒤로 밀지 않게)
        if self.gear in (GearReport.REVERSE, GearReport.REVERSE_2):
            self.v_cmd = min(self.v_cmd, 0.0)
        elif self.gear in (GearReport.PARK, GearReport.NEUTRAL):
            self.v_cmd = 0.0
        else:
            self.v_cmd = max(self.v_cmd, 0.0)
        cmd = Twist()
        cmd.linear.x = self.v_cmd
        # 가상 Ackermann (M1). yaw 율은 실제 차처럼 실측 전진 속도로 정한다 (명령 속도로 하면 미끄러지거나 막힐 때 더 돌아
        # 몸체 전진 속도가 더 떨어지는 양의 되먹임이 된다, 2026-10-20 병원 시험)
        v = self.odom.twist.twist.linear.x if self.odom is not None else self.v_cmd
        cmd.angular.z = v * math.tan(self.steer) / self.wheel_base
        self.pub_cmd.publish(cmd)

    # --- nav2: Nav2 제어기 명령 중재 (nav2_arbiter) ---
    def init_nav2(self, latched):
        dyn = ParameterDescriptor(dynamic_typing=True)  # 런치 값 -1 (정수) 도 받는다
        caps = nav2_arbiter.caps_from(*(float(self.declare_parameter(k, -1.0, dyn).value)
                                        for k in ("nav2_drive_speed", "nav2_wz_inplace", "nav2_wz_drive")))
        self.arb = nav2_arbiter.Arbiter(*caps)
        self.get_logger().info(f"nav2 중재 상한: 직진 {caps[0]:g} m/s, 제자리 ωz {caps[1]:g}, 주행 ωz {caps[2]:g} rad/s"
                               + ("" if caps == nav2_arbiter.caps_from() else " (실험 인자)"))
        self.mrm = (MrmState.UNKNOWN, MrmState.NONE)
        self.emergency = self.paused = None  # 받기 전에는 불허 (토픽이 어긋나면 조용히 꺼지지 않게)
        self.follow_active = False
        self.t_gate = self.t_nav2 = self.t_follow = None
        self.nav2_cmd = None
        self.traj = []
        self.kin = None  # Autoware 가 보는 자세 (/localization/kinematic_state). 궤적이 이 자세로 만들어진다
        self.source = None
        self.create_subscription(TwistStamped, "/nav2/cmd_vel", self.on_nav2_cmd, 1)
        self.create_subscription(MrmState, "/api/fail_safe/mrm_state", self.on_mrm, latched)
        self.create_subscription(VehicleEmergencyStamped, "/control/command/emergency_cmd", self.on_emergency, latched)
        self.create_subscription(IsPaused, "/control/vehicle_cmd_gate/is_paused", self.on_paused, latched)
        self.create_subscription(Trajectory, "/planning/trajectory", self.on_trajectory, 1)
        self.create_subscription(Odometry, "/localization/kinematic_state", self.on_kin, 1)
        self.create_subscription(Bool, "/nav2/follow_active", self.on_follow_active, latched)  # nav2_path_bridge
        self.pub_source = self.create_publisher(String, "/isaac/cmd_source", latched)
        self.create_timer(1.0 / NAV2_RATE_HZ, self.nav2_tick)

    def on_nav2_cmd(self, msg):
        cmd = (msg.twist.linear.x, msg.twist.angular.z)
        if all(math.isfinite(c) for c in cmd):  # 값이 없는 명령은 받지 않은 것으로 본다 (0.2 s 뒤 끊김)
            self.nav2_cmd, self.t_nav2 = cmd, sec_of(msg.header.stamp)

    def on_kin(self, msg):
        self.kin = msg.pose.pose

    def on_mrm(self, msg):
        self.mrm = (msg.state, msg.behavior)

    def on_emergency(self, msg):
        self.emergency = msg.emergency

    def on_paused(self, msg):
        self.paused = msg.data

    def on_follow_active(self, msg):
        if msg.data and not self.follow_active:
            self.t_follow = self.get_clock().now().nanoseconds * 1.0e-9
        self.follow_active = msg.data

    def on_trajectory(self, msg):
        self.traj = [(p.pose.position.x, p.pose.position.y, p.longitudinal_velocity_mps) for p in msg.points]

    def nav2_tick(self):
        """sim 30 Hz. 허가면 Nav2 명령을 제한해서, 불허면 곡률을 지키며 감속해서 /isaac/cmd_vel 로 낸다. 수동이면 보내지 않는다."""
        if self.odom is None:
            return
        now = self.get_clock().now().nanoseconds * 1.0e-9
        source, dec = nav2_arbiter.decide({
            "vehicle_auto": self.mode == ControlModeReport.AUTONOMOUS, "emergency": self.emergency, "mrm_state": self.mrm[0],
            "mrm_behavior": self.mrm[1], "op_mode": self.op_mode, "aw_control": self.aw_control, "paused": self.paused,
            "now": now, "t_gate": self.t_gate, "t_nav2": self.t_nav2, "follow_active": self.follow_active,
            "t_follow": self.t_follow})
        if source != self.source:
            self.pub_source.publish(String(data=source))
            if source in ("fault", "aw_dead", "emergency", "mrm"):  # rclpy 는 한 호출 자리에서 심각도를 바꾸면 예외를 낸다
                self.get_logger().warn(f"명령 출처 {self.source} → {source}")
            else:
                self.get_logger().info(f"명령 출처 {self.source} → {source}")
            self.source = source
        pose = self.kin if self.kin is not None else self.odom.pose.pose
        v_cap = (nav2_arbiter.v_cap_of(self.traj, pose.position.x, pose.position.y, yaw_of(pose.orientation))
                 if source == "nav2" else 0.0)
        tw = self.odom.twist.twist
        out = self.arb.update(now, source, dec, self.nav2_cmd, v_cap, (tw.linear.x, tw.angular.z))
        if out is None:  # 수동이면 보내지 않는다 (Isaac 은 0.5 s 뒤 멈추고 키보드로 몬다)
            return
        cmd = Twist()
        cmd.linear.x, cmd.angular.z = out
        self.pub_cmd.publish(cmd)

    def on_gear(self, msg):
        if msg.command != GearCommand.NONE:
            self.gear = msg.command  # GearCommand 와 GearReport 는 같은 번호를 쓴다

    def on_turn(self, msg):
        if msg.command != TurnIndicatorsCommand.NO_COMMAND:
            self.turn = msg.command

    def on_hazard(self, msg):
        if msg.command != HazardLightsCommand.NO_COMMAND:
            self.hazard = msg.command

    def on_initialpose(self, msg):
        """pose_initializer 가 낸 초기 위치(map) 로 Isaac 로봇을 옮긴다 (simple_planning_simulator 의 teleport)."""
        pose = Pose()
        pose.position, pose.orientation = msg.pose.pose.position, msg.pose.pose.orientation
        self.pub_teleport.publish(pose)
        self.v_cmd = None  # teleport 하면 Isaac 이 속도를 0 으로 만든다
        q = pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        self.get_logger().info(f"teleport → ({pose.position.x:.2f}, {pose.position.y:.2f}, {math.degrees(yaw):.1f}deg)")

    def on_op_state(self, msg):
        self.op_mode = msg.mode
        self.aw_control = msg.is_autoware_control_enabled

    def on_pose_estimate(self, msg):
        """ndt: RViz 2D Pose Estimate (/initialpose, 사용자가 찍은 자세) 로 Isaac 로봇을 옮기고 측위 다시 초기화를 예약한다.
        Autoware initial_pose_adaptor 도 같은 클릭으로 측위를 맞추지만 옮기기 전 스캔을 써서, 옮긴 뒤 check_reinit 이 덮는다."""
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        yaw = yaw_of(q)
        where = f"({p.x:.2f}, {p.y:.2f}, {math.degrees(yaw):.1f}deg)"
        if msg.header.frame_id != "map":
            self.get_logger().warn(f"2D Pose Estimate {where} 의 frame 이 '{msg.header.frame_id}' 라 Isaac 로봇을 옮기지 않는다 (map 만)")
            return
        if self.op_mode == OperationModeState.AUTONOMOUS:
            self.get_logger().warn(f"AUTONOMOUS 중이라 2D Pose Estimate {where} 로 Isaac 로봇을 옮기지 않는다. Autoware 는 찍은 "
                                   "자세로 측위를 다시 초기화해 비상정지가 걸릴 수 있다. STOP 을 누르고 멈춘 뒤 다시 찍어라")
            return
        if self.odom is None:
            self.get_logger().warn(f"Isaac odom 을 아직 못 받아 2D Pose Estimate {where} 로 옮기지 않는다")
            return
        pose = Pose()
        pose.position.x, pose.position.y = p.x, p.y  # z 는 0 (바닥). RViz 2D 도구도 0 을 낸다
        pose.orientation = q
        self.pub_teleport.publish(pose)
        self.v_cmd = None  # teleport 하면 Isaac 이 속도를 0 으로 만든다
        self.reinit = {"x": p.x, "y": p.y, "yaw": yaw, "t0": sec_of(self.odom.header.stamp), "arrived": None, "tries": 0}
        self.get_logger().info(f"2D Pose Estimate → Isaac 로봇을 {where} 로 옮긴다. 옮긴 자리 스캔이 들어오면 측위를 다시 맞춘다")

    def check_reinit(self):
        """teleport 가 끝나고 (5 cm·1° 안, 또는 REINIT_ARRIVE_S 지남) 멈춘 채 REINIT_SETTLE_S 지나 측위가 INITIALIZING 이
        아니면 지금 정답 자세로 다시 초기화한다. 움직이면 멈출 때까지 미루고, AUTONOMOUS 가 되면 그만둔다."""
        r = self.reinit
        if r is None or self.odom is None or self.init_pending:
            return
        t = sec_of(self.odom.header.stamp)
        if t < r["t0"]:  # Isaac 재시작으로 sim 시간이 되감겼다
            self.get_logger().warn("sim 시간이 되감겨 2D Pose Estimate 뒤 측위 다시 맞추기를 버린다")
            self.reinit = None
            return
        if r["arrived"] is None:
            o = self.odom.pose.pose
            dyaw = (yaw_of(o.orientation) - r["yaw"] + math.pi) % (2.0 * math.pi) - math.pi
            if math.hypot(o.position.x - r["x"], o.position.y - r["y"]) < 0.05 and abs(dyaw) < math.radians(1.0):
                r["arrived"] = t
            elif t - r["t0"] > REINIT_ARRIVE_S:  # 벽에 밀렸거나 teleport 를 못 받았다. 어느 쪽이든 지금 정답 자세로 맞추면 된다
                self.get_logger().warn(f"Isaac 로봇이 {REINIT_ARRIVE_S:.0f} s 안에 찍은 자세 (5 cm·1°) 로 오지 않았다 "
                                       "(벽에 밀렸거나 teleport 를 못 받음). 지금 Isaac 자세로 측위를 다시 맞춘다")
                r["arrived"] = t
            return
        if self.op_mode == OperationModeState.AUTONOMOUS:
            self.get_logger().warn("AUTONOMOUS 가 되어 2D Pose Estimate 뒤 측위 다시 맞추기를 그만둔다")
            self.reinit = None
            return
        tw = self.odom.twist.twist
        if max(abs(tw.linear.x), abs(tw.linear.y), abs(tw.angular.z)) > 0.01:  # 맞추는 동안 움직이면 측위가 뒤처진다
            if not r.get("moving"):
                self.get_logger().warn("로봇이 움직여 2D Pose Estimate 뒤 측위 다시 맞추기를 멈출 때까지 미룬다")
            r["moving"], r["arrived"] = True, t
            return
        if t - r["arrived"] < REINIT_SETTLE_S or self.init_state == LocalizationInitializationState.INITIALIZING:
            return
        if not self.init_client.service_is_ready():
            return
        # 응답을 이 클릭 (r) 에 묶는다. 응답을 기다리는 사이 새 클릭이 오면 새 클릭은 자기 차례에 다시 맞춘다
        self.request_init("2D Pose Estimate 뒤 측위 다시 초기화 요청", lambda f, r=r: self.on_reinit_done(f, r))

    def on_reinit_done(self, future, r):
        self.init_pending = False
        try:
            status = future.result().status
        except Exception as e:  # 서비스 호출이 끊긴 경우도 다시 시도한다
            status = None
            self.get_logger().warn(f"2D Pose Estimate 뒤 측위 다시 초기화 호출 실패: {e}")
        if self.reinit is not r:  # 응답을 기다리는 사이 새 클릭이 왔다 (새 클릭의 대기는 건드리지 않는다)
            return
        if status is not None and status.success:
            self.get_logger().info("2D Pose Estimate 뒤 측위 다시 초기화 성공")
            self.reinit = None
        else:
            r["tries"] += 1
            if r["tries"] >= REINIT_TRIES:
                self.get_logger().warn(f"2D Pose Estimate 뒤 측위 다시 초기화를 {REINIT_TRIES} 번 실패해 그만둔다. "
                                       "로봇 자리를 다시 찍어라")
                self.reinit = None
            else:
                r["arrived"] = sec_of(self.odom.header.stamp) + 1.0 - REINIT_SETTLE_S  # sim 1 s 뒤 다시
                msg = f" (code {status.code}): {status.message}" if status is not None else ""
                self.get_logger().warn(f"2D Pose Estimate 뒤 측위 다시 초기화 실패{msg}. 1 s 뒤 다시 시도")

    def on_arm_status(self, msg):
        try:
            state = json.loads(msg.data).get("state")
        except ValueError:
            return
        if state != self.arm_state:
            self.get_logger().info(f"팔 상태 {self.arm_state} → {state}")
        busy, was_busy = arm_state.busy(state), arm_state.busy(self.arm_state)  # STOWED·CARRY (쥐고 운반) 는 주행 가능
        # 인터록 2층. 도착 뒤 STOP 에서도 차량 제어 모드는 AUTONOMOUS 로 남아 전환 관리자가 STOP → AUTO 를 control_mode_request 없이
        # 바꾼다. 그래서 팔이 움직이는 동안은 MANUAL 로 보고해 Autoware 제어권을 놓게 하고, 그동안 오는 AUTONOMOUS 요청은 거절한다
        if busy and not was_busy:
            self.mode_before_arm = self.mode
            if self.mode != ControlModeReport.MANUAL:
                self.mode = ControlModeReport.MANUAL
                self.get_logger().warn(f"팔이 {state} 라 차량 제어 모드를 MANUAL 로 보고한다 (STOWED·CARRY 로 돌아오면 되돌림)")
        elif was_busy and not busy and self.mode_before_arm is not None:
            self.mode, self.mode_before_arm = self.mode_before_arm, None
            self.get_logger().info(f"팔이 {state} 라 차량 제어 모드를 {'AUTONOMOUS' if self.mode == ControlModeReport.AUTONOMOUS else self.mode} 로 되돌린다")
        self.arm_state = state

    def on_mode_request(self, req, res):
        if req.mode == ControlModeCommand.Request.AUTONOMOUS and arm_state.busy(self.arm_state):
            # 인터록 2층. 팔이 주행 가능 자세 (접음·운반) 가 아니면 Autoware 가 AUTONOMOUS 로 가지 못하게 한다 (장면 앱은 그동안 베이스 명령을 무시한다)
            self.get_logger().warn(f"팔이 {self.arm_state} 라 AUTONOMOUS 제어 모드 요청을 거절한다 ({'·'.join(arm_state.DRIVE_OK)} 일 때만)")
            res.success = False
            return res
        res.success = req.mode in (ControlModeCommand.Request.AUTONOMOUS, ControlModeCommand.Request.MANUAL)
        if res.success:
            self.mode = req.mode
            self.get_logger().info(f"control mode → {'AUTONOMOUS' if req.mode == ControlModeReport.AUTONOMOUS else 'MANUAL'}")
        return res

    # --- 시작 때 자동 초기화 (정답 위치) ---
    def on_init_state(self, msg):
        self.init_state = msg.state

    def try_initialize(self):
        if (self.init_pending or self.odom is None
                or self.init_state != LocalizationInitializationState.UNINITIALIZED
                or not self.init_client.service_is_ready()):
            return
        self.request_init("자동 초기화 요청", self.on_init_done)

    def request_init(self, what, done):
        """지금 Isaac 정답 자세로 /api/localization/initialize 를 부른다 (기동 자동 초기화와 2D Pose Estimate 뒤 다시 맞추기)."""
        pose = PoseWithCovarianceStamped()
        pose.header.stamp, pose.header.frame_id = self.odom.header.stamp, "map"
        pose.pose.pose = self.odom.pose.pose
        for i in (0, 7, COV_YAW):
            pose.pose.covariance[i] = 0.01
        for i in (14, 21, 28):  # z·roll·pitch. NDT align 이 이 σ 로 정규분포 표본을 뽑는데 σ=0 은 std::normal_distribution 사전조건 위반이다
            pose.pose.covariance[i] = 1.0e-4
        req = InitializeLocalization.Request()
        req.pose = [pose]
        self.init_pending = True
        self.init_client.call_async(req).add_done_callback(done)
        p = pose.pose.pose.position
        self.get_logger().info(f"{what} (정답 위치 {p.x:.2f}, {p.y:.2f})")

    def on_init_done(self, future):
        self.init_pending = False
        status = future.result().status
        if status.success:
            self.get_logger().info("자동 초기화 성공")
        else:
            self.get_logger().warn(f"자동 초기화 실패 (code {status.code}): {status.message}. 1 s 뒤 다시 시도")


def main():
    # SIGINT 를 rclpy 가 가로채면 context 가 먼저 닫혀 콜백의 publish 가 예외를 낸다. 직접 받아 순서대로 끝낸다.
    # 부모가 SIGINT 를 무시한 채 띄워도(셸의 & 등) KeyboardInterrupt 가 나도록 처리기를 명시한다
    signal.signal(signal.SIGINT, signal.default_int_handler)
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = IsaacInterface()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):  # launch 종료(SIGINT) 때 정상 종료
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
