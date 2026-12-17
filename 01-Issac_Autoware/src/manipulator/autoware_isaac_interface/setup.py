# autoware_isaac_interface 파이썬 패키지 설치 설정 (노드 실행 파일, 설정·진단·런치 파일)
from glob import glob

from setuptools import setup

package_name = "autoware_isaac_interface"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    package_data={package_name: ["vis.c"]},  # make_loc_map 이 첫 실행 때 사용자 캐시에 빌드하는 광선 계산 C 도우미
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
        ("share/" + package_name + "/config/diagnostics", glob("config/diagnostics/*.yaml")),
        ("share/" + package_name + "/config/freespace", glob("config/freespace/*.yaml")),
        ("share/" + package_name + "/config/nav2", glob("config/nav2/*.yaml")),
        ("share/" + package_name + "/config/kpi", glob("config/kpi/*.yaml")),
        ("share/" + package_name + "/config/lanelet", glob("config/lanelet/*.yaml")),
        ("share/" + package_name + "/config/locmap", glob("config/locmap/*.yaml")),
        ("share/" + package_name + "/config/localization", glob("config/localization/*.yaml")),
        ("share/" + package_name + "/config/localization/ndt_scan_matcher", glob("config/localization/ndt_scan_matcher/*.yaml")),
        ("share/" + package_name + "/config/localization/ndt_scan_matcher/pointcloud_preprocessor",
         glob("config/localization/ndt_scan_matcher/pointcloud_preprocessor/*.yaml")),
        ("share/" + package_name + "/launch", glob("launch/*.launch.xml")),
        ("share/" + package_name + "/web", glob("web/*.html")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Project Team",
    maintainer_email="team@example.com",
    description="Isaac Sim interface for Autoware (replaces simple_planning_simulator)",
    license="Apache License 2.0",
    entry_points={
        "console_scripts": [
            "isaac_interface = autoware_isaac_interface.isaac_interface:main",
            "drive_test = autoware_isaac_interface.drive_test:main",
            "capture_pcd = autoware_isaac_interface.capture_pcd:main",
            "make_lanelet_map = autoware_isaac_interface.make_lanelet_map:main",
            "lidar_converter = autoware_isaac_interface.lidar_converter:main",
            "loc_eval = autoware_isaac_interface.loc_eval:main",
            "make_freespace_map = autoware_isaac_interface.make_freespace_map:main",
            "make_loc_map = autoware_isaac_interface.make_loc_map:main",
            "freespace_goal_bridge = autoware_isaac_interface.freespace_goal_bridge:main",
            "plan_headings = autoware_isaac_interface.heading_astar:main",
            "nav2_path_bridge = autoware_isaac_interface.nav2_path_bridge:main",
            "yaw_first_planner = autoware_isaac_interface.yaw_first_planner:main",
            "omni_planner = autoware_isaac_interface.omni_planner:main",
            "path_metrics = autoware_isaac_interface.path_metrics:main",
            "set_pose = autoware_isaac_interface.set_pose:main",
            "pick_mission = autoware_isaac_interface.pick_mission:main",
            "goal_web = autoware_isaac_interface.goal_web:main",
            "delivery_tour = autoware_isaac_interface.delivery_tour:main",
            "deliver_mission = autoware_isaac_interface.deliver_mission:main",
            "kpi_judge = autoware_isaac_interface.kpi_judge:main",
        ],
    },
)
