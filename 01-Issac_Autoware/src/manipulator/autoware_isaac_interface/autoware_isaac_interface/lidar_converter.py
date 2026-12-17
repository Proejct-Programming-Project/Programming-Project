# Isaac RTX LiDAR 점군 (/isaac/points) 을 Autoware 전처리가 받는 PointXYZIRC 또는 PointXYZIRCAEDT 로 바꿔 sensor kit 입력 자리에 내는 노드
"""Isaac (manual_control.py --lidar) 점군은 x y z intensity (FLOAT32) + timestamp (UINT32 × 2 = 점마다 uint64 ns) 이고,
header.stamp 는 스캔 끝 시각, frame 은 lidar_link 다. 점들은 header 앞 100 ms 동안 각자 찍힌 자세에 있다 (2026-10-20 a0 실측).
점 배열은 시각 순이고 첫 점이 가장 이른 점이다 (r1_gt1 1,501 스캔 모두, 2026-10-21 deskew 조사).
Autoware 0.52 전처리 (crop_box·voxel·concatenate) 는 PointXYZIRC·PointXYZIRCAEDT 가 아니면 "Aborting" 하고 버린다.

per_point_time false (기본): 출력 PointXYZIRC (16 B). x y z FLOAT32, intensity UINT8, return_type UINT8 (1 = 단일 최강),
    channel UINT16 (0. CARLA형 체인은 ring 을 쓰지 않는다). stamp 는 stamp_policy 를 따른다.
per_point_time true: 출력 PointXYZIRCAEDT (32 B). 위에 azimuth (x 0°, y 90°, [0, 2π)) elevation distance FLOAT32 와
    time_stamp UINT32 (header 기준 상대 ns) 를 더한다. sensor kit 의 distortion_corrector 입력 규약에 맞춰 header 는 첫 점
    시각이다 (보정기는 배열 첫 점 시각 자세로 모든 점을 옮기고 header 는 그대로 둔다, distortion_corrector.cpp:334-337).
    이때 stamp_policy 는 쓰지 않는다 (보정 뒤 점군은 첫 점 시각의 한 자세이므로 그 시각이 맞는 stamp 다).
NaN·inf 점은 뺀다. frame 은 sensor kit 의 LiDAR 프레임이다 (Isaac 의 lidar_link 와 같은 자리, 다른 이름).
stamp_policy (per_point_time false 일 때만)
    mid    첫·마지막 점 시각의 가운데 (기본). NDT 는 스캔 전체를 한 자세로 맞추고 EKF 는 그 stamp 로 지연을 보상하므로
           스캔 가운데 시각이 맞다 (a0: 회전 중 한 자세 잔차가 header 기준 τ 0 에서 10.0 mm, τ 20~100 ms 에서 4.5~5.9 mm)
    first  첫 점 시각
    isaac  Isaac header 그대로 (스캔 끝)
intensity 는 Isaac 값이 0~2.55 연속값 (최대 정확히 2.55) 이라 intensity_scale (100) 을 곱해 0~255 로 자른다.
"""
import signal

import numpy as np
import rclpy
from builtin_interfaces.msg import Time
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Header

POLICIES = ("mid", "first", "isaac")
OUT_DTYPE = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("intensity", "u1"), ("return_type", "u1"), ("channel", "<u2")])
OUT_FIELDS = [PointField(name=n, offset=OUT_DTYPE.fields[n][1], datatype=t, count=1) for n, t in (
    ("x", PointField.FLOAT32), ("y", PointField.FLOAT32), ("z", PointField.FLOAT32), ("intensity", PointField.UINT8),
    ("return_type", PointField.UINT8), ("channel", PointField.UINT16))]
# autoware_point_types PointXYZIRCAEDT 와 같은 배치. 필드는 정확히 이 10개, 이 순서·offset 이어야 한다
# (autoware_pointcloud_preprocessor utility/memory.cpp is_data_layout_compatible_with_point_xyzircaedt)
AEDT_DTYPE = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("intensity", "u1"), ("return_type", "u1"), ("channel", "<u2"),
                       ("azimuth", "<f4"), ("elevation", "<f4"), ("distance", "<f4"), ("time_stamp", "<u4")])
AEDT_FIELDS = OUT_FIELDS + [PointField(name=n, offset=AEDT_DTYPE.fields[n][1], datatype=t, count=1) for n, t in (
    ("azimuth", PointField.FLOAT32), ("elevation", PointField.FLOAT32), ("distance", PointField.FLOAT32),
    ("time_stamp", PointField.UINT32))]
RETURN_SINGLE_STRONGEST = 1
U32_MAX = 2 ** 32 - 1


def input_dtype(msg, with_time):
    """입력 점 형식을 검사하고 numpy 구조 dtype 을 만든다. 맞지 않으면 (None, 이유)."""
    f = {x.name: x for x in msg.fields}
    need = [(n, PointField.FLOAT32, 1) for n in ("x", "y", "z", "intensity")] + ([("timestamp", PointField.UINT32, 2)] if with_time else [])
    for name, datatype, count in need:
        if name not in f or f[name].datatype != datatype or f[name].count != count:
            return None, f"필드 {name} (datatype {datatype}, count {count}) 가 없거나 다르다: {[(x.name, x.datatype, x.count) for x in msg.fields]}"
    if msg.is_bigendian:
        return None, "big-endian 점군은 받지 않는다"
    names = [n for n, _, _ in need]
    formats = ["<f4"] * 4 + ([("<u4", (2,))] if with_time else [])
    return np.dtype({"names": names, "formats": formats, "offsets": [f[n].offset for n in names], "itemsize": msg.point_step}), None


def ns_to_time(ns):
    return Time(sec=ns // 10 ** 9, nanosec=ns % 10 ** 9)


def convert(msg, frame_id, policy="mid", intensity_scale=100.0, per_point_time=False):
    """Isaac PointCloud2 → PointXYZIRC (per_point_time false) 또는 PointXYZIRCAEDT (true). 형식이 맞지 않으면 ValueError."""
    dt, why = input_dtype(msg, per_point_time or policy != "isaac")
    if dt is None:
        raise ValueError(why)
    a = np.frombuffer(msg.data, dtype=dt, count=msg.width * msg.height)
    a = a[np.isfinite(a["x"]) & np.isfinite(a["y"]) & np.isfinite(a["z"])]
    stamp = msg.header.stamp
    t = None
    if per_point_time or policy != "isaac":
        ts = a["timestamp"].astype(np.uint64)
        t = (ts[:, 1] << np.uint64(32)) | ts[:, 0]
    if per_point_time and len(a) and np.any(t[1:] < t[:-1]):
        # 보정기는 배열 첫 점을 기준으로 앞으로만 twist 를 찾는다. Isaac 은 시각 순이지만 아니면 시각 순으로 정렬한다
        k = np.argsort(t, kind="stable")
        a, t = a[k], t[k]
    out = np.empty(len(a), AEDT_DTYPE if per_point_time else OUT_DTYPE)
    for k in ("x", "y", "z"):
        out[k] = a[k]
    out["intensity"] = np.clip(np.rint(a["intensity"] * intensity_scale), 0, 255)
    out["return_type"] = RETURN_SINGLE_STRONGEST
    out["channel"] = 0
    if per_point_time:
        x, y, z = a["x"], a["y"], a["z"]
        out["distance"] = np.sqrt(x * x + y * y + z * z)
        az = np.mod(np.arctan2(y, x), np.float32(2.0 * np.pi))
        out["azimuth"] = np.where(az < np.float32(2.0 * np.pi), az, np.float32(0.0))  # 아주 작은 음의 각은 mod 뒤 float32(2π) 로 반올림된다
        out["elevation"] = np.arctan2(z, np.hypot(x, y))
        if len(a):
            t0 = int(t[0])
            rel = t - np.uint64(t0)
            if int(rel[-1]) > U32_MAX:
                raise ValueError(f"스캔 길이 {int(rel[-1]) * 1e-9:.3f} s 가 time_stamp (uint32 ns) 범위를 넘는다")
            out["time_stamp"] = rel.astype(np.uint32)
            stamp = ns_to_time(t0)
    elif policy != "isaac" and len(a):
        lo, hi = int(t.min()), int(t.max())
        stamp = ns_to_time(lo if policy == "first" else lo + (hi - lo) // 2)
    return PointCloud2(header=Header(stamp=stamp, frame_id=frame_id), height=1, width=len(out),
                       fields=AEDT_FIELDS if per_point_time else OUT_FIELDS, is_bigendian=False,
                       point_step=out.dtype.itemsize, row_step=out.dtype.itemsize * len(out), data=out.tobytes(), is_dense=True)


class LidarConverter(Node):
    def __init__(self):
        super().__init__("isaac_lidar_converter")
        self.frame_id = self.declare_parameter("frame_id", "lidar_top").value
        self.policy = self.declare_parameter("stamp_policy", "mid").value
        self.scale = self.declare_parameter("intensity_scale", 100.0).value
        self.per_point_time = self.declare_parameter("per_point_time", False).value
        if self.policy not in POLICIES:
            raise ValueError(f"stamp_policy '{self.policy}' 는 {POLICIES} 중 하나여야 한다")
        self.pub = self.create_publisher(PointCloud2, "output", qos_profile_sensor_data)
        self.create_subscription(PointCloud2, "input", self.on_cloud, qos_profile_sensor_data)
        self.warned = False
        out = "PointXYZIRCAEDT stamp=첫 점 시각 (distortion_corrector 입력)" if self.per_point_time else f"PointXYZIRC stamp_policy={self.policy}"
        self.get_logger().info(f"frame_id={self.frame_id} {out} intensity_scale={self.scale}")

    def on_cloud(self, msg):
        try:
            self.pub.publish(convert(msg, self.frame_id, self.policy, self.scale, self.per_point_time))
        except ValueError as e:
            if not self.warned:  # 형식이 틀리면 매 스캔 같으므로 한 번만 알린다
                self.get_logger().error(f"점군을 바꾸지 못해 버린다: {e}")
                self.warned = True


def main():
    # isaac_interface 와 같다. rclpy 가 SIGINT 를 가로채면 context 가 먼저 닫혀 콜백의 publish 가 예외를 내므로 직접 받는다
    signal.signal(signal.SIGINT, signal.default_int_handler)
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = LidarConverter()
    try:
        # rclpy.spin 은 메시지가 없으면 C 쪽에서 깨지 않아, Isaac 이 먼저 끝난 뒤의 SIGINT 를 처리하지 못한다 (launch 가 5 s 뒤
        # SIGTERM 으로 끝낸다). 벽시계 0.5 s 마다 깨어나 KeyboardInterrupt 를 받게 한다
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.5)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
