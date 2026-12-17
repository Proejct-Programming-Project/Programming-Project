# Isaac sensor kit LiDAR 전처리: 로봇 자기 몸 점을 자르고 (선택) 스캔 왜곡을 보정해 /sensing/lidar/concatenated/pointcloud 로 relay 한다
# (carla_sensor_kit_launch 의 같은 파일을 줄여 옮김, Apache-2.0 Tier IV. 미러 crop 은 Ridgeback 에 미러가 없어 뺐다.
#  왜곡 보정 배치 (crop → distortion_corrector) 는 sample_sensor_kit_launch common_sensor_launch/nebula_node_container.launch.py 와 같다)
"""자기 몸 상자는 vehicle_info (global_params) 의 외형이다: x −rear_overhang ~ front_overhang + wheel_base,
y ±(wheel_tread/2 + overhang), z 0 ~ vehicle_height. ridgeback_franka 는 x ±0.48, y ±0.3965, z 0~1.30 이고
접은 팔 (x −0.08~0.41, |y| 0.13, z 0.28~0.97) 과 LiDAR (0.42, 0, 0.40) 가 모두 그 안에 든다.

use_distortion_corrector true 면 crop 출력 (base_link) 을 distortion_corrector 가 twist (vehicle_velocity_converter) 와 IMU
(isaac_interface) 로 첫 점 시각 자세에 맞춰 옮긴 뒤 relay 한다. 입력은 PointXYZIRCAEDT (time_stamp = header 기준 상대 ns,
header = 첫 점 시각) 여야 한다 (lidar_converter per_point_time true). 자기 몸 점은 보정 전에 잘라야 한다 (보정이 몸에 붙은 점을
최대 v·0.1 s 만큼 옮겨 상자 밖으로 내보낼 수 있다).
"""
import launch
from launch.actions import DeclareLaunchArgument
from launch.actions import OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import LoadComposableNodes
from launch_ros.descriptions import ComposableNode
from launch_ros.substitutions import FindPackageShare


def launch_setup(context, *args, **kwargs):
    gp = context.launch_configurations.get("ros_params", {}) or dict(context.launch_configurations.get("global_params", {}))
    crop = {
        "input_frame": "base_link",
        "output_frame": "base_link",
        "negative": True,
        "processing_time_threshold_sec": 0.01,
        "min_x": -gp["rear_overhang"],
        "max_x": gp["front_overhang"] + gp["wheel_base"],
        "min_y": -(gp["wheel_tread"] / 2.0 + gp["right_overhang"]),
        "max_y": gp["wheel_tread"] / 2.0 + gp["left_overhang"],
        "min_z": 0.0,
        "max_z": gp["vehicle_height"],
    }
    intra = [{"use_intra_process_comms": LaunchConfiguration("use_intra_process")}]
    nodes = [
        ComposableNode(
            package="autoware_pointcloud_preprocessor",
            plugin="autoware::pointcloud_preprocessor::CropBoxFilterComponent",
            name="crop_box_filter_self",
            remappings=[("input", "/sensing/lidar/top/pointcloud_before_sync"), ("output", "self_cropped/pointcloud")],
            parameters=[crop],
            extra_arguments=intra,
        ),
    ]
    relay_input = "self_cropped/pointcloud"
    if LaunchConfiguration("use_distortion_corrector").perform(context).lower() == "true":
        param_file = LaunchConfiguration("distortion_corrector_param_path").perform(context)
        nodes.append(
            ComposableNode(
                package="autoware_pointcloud_preprocessor",
                plugin="autoware::pointcloud_preprocessor::DistortionCorrectorComponent",
                name="distortion_corrector_node",
                remappings=[
                    ("~/input/twist", "/sensing/vehicle_velocity_converter/twist_with_covariance"),
                    ("~/input/imu", "/sensing/imu/imu_data"),
                    ("~/input/pointcloud", "self_cropped/pointcloud"),
                    ("~/output/pointcloud", "rectified/pointcloud"),
                ],
                parameters=[param_file],
                extra_arguments=intra,
            )
        )
        relay_input = "rectified/pointcloud"
    nodes.append(
        ComposableNode(
            package="topic_tools",
            plugin="topic_tools::RelayNode",
            name="pointcloud_relay",
            parameters=[{"input_topic": relay_input, "output_topic": "/sensing/lidar/concatenated/pointcloud",
                         "type": "sensor_msgs/msg/PointCloud2"}],
            extra_arguments=intra,
        )
    )
    return [LoadComposableNodes(composable_node_descriptions=nodes, target_container=LaunchConfiguration("pointcloud_container_name"))]


def generate_launch_description():
    return launch.LaunchDescription([
        DeclareLaunchArgument("use_intra_process", default_value="False"),
        DeclareLaunchArgument("pointcloud_container_name", default_value="pointcloud_container"),
        DeclareLaunchArgument("use_distortion_corrector", default_value="False",
                              description="스캔 왜곡 보정. 입력이 PointXYZIRCAEDT (lidar_converter per_point_time true) 여야 한다"),
        DeclareLaunchArgument("distortion_corrector_param_path",
                              default_value=[FindPackageShare("isaac_sensor_kit_launch"), "/config/distortion_corrector_node.param.yaml"]),
        OpaqueFunction(function=launch_setup),
    ])
