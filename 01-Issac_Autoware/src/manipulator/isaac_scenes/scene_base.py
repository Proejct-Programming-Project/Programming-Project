# Isaac 장면 앱 공용 부분. 맵·로봇 소환, 가상 관절 베이스, 접은 팔, LiDAR, ROS 2 브리지 (노드 추가 가능), 순간 이동, step (manual_control·pick_scene 이 같이 쓴다)
"""manual_control.py 에 있던 장면 구성을 그대로 옮긴 모듈이다. 동작·값·순서는 바꾸지 않았다.

Isaac 모듈은 SimulationApp 을 만든 뒤에만 import 할 수 있어서, :func:`create_app` 로 앱을 띄운 다음 :class:`Scene` 을 만든다.
"""
import math
import os
import sys
import time

MAPS = {
    "empty": None,  # 바닥만 (M1 테스트 복도 좌표)
    "grid": "Isaac/Environments/Grid/default_environment.usd",
    "simple_room": "Isaac/Environments/Simple_Room/simple_room.usd",
    "office": "Isaac/Environments/Office/office.usd",
    "hospital": "Isaac/Environments/Hospital/hospital.usd",
    "warehouse": "Isaac/Environments/Simple_Warehouse/warehouse.usd",
    # CGTrader 병원 부지 (make_site.py --config 가 만든 로컬 USD, git 밖). 1층 바닥 z=0, 하늘·해를 스스로 가진다
    "hospital_site": os.path.expanduser("~/Jazzy/Isaac/assets/cgtrader_hospital/usd/hospital_site.usda"),
}
VEHICLES = {  # 가상 관절(x·y·yaw) 전방향 베이스를 가진 Isaac 기본 모델
    "ridgeback_franka": "Isaac/Robots/Clearpath/RidgebackFranka/ridgeback_franka.usd",
    "ridgeback_ur5": "Isaac/Robots/Clearpath/RidgebackUr/ridgeback_ur5.usd",
}
DT = 1.0 / 60.0
BASE_JOINTS = ["dummy_base_prismatic_x_joint", "dummy_base_prismatic_y_joint", "dummy_base_revolute_z_joint"]
BASE_MAX_FORCE = 1.0e5  # [N] x·y 가상 관절 구동 힘 한계 (USD 기본 1000 N 은 damping 1e5 에서 0.01 m/s 오차로 포화돼 축이 섞인다)
# 주행할 때 팔을 베이스 위로 뒤로 접는 자세 (rad). USD 기본 자세는 앞으로 1.08 m 뻗어 Autoware 외형(앞끝 base_link +0.48 m)을
# 넘는다. 이 자세는 외형(앞뒤 ±0.48, 좌우 ±0.3965, 높이 1.30 m) 안에 든다 (시작 때 [arm] 줄로 실측)
ARM_STOW = {"ridgeback_franka": [(f"panda_joint{i}", q) for i, q in
                                 enumerate([0.0, -1.65, 0.0, -2.75, 0.0, 0.10, 0.785], start=1)]}
FOOTPRINT = (0.48, 0.3965, 1.30)  # Autoware 차량 외형 (앞뒤 반길이, 좌우 반폭, 높이) [m], vehicle_info 와 같은 값
# 키 → 몸체 명령 방향 (vx, vy, wz) 단위 벡터
KEY_MAP = {
    "W": (1, 0, 0), "UP": (1, 0, 0),
    "S": (-1, 0, 0), "DOWN": (-1, 0, 0),
    "A": (0, 1, 0), "LEFT": (0, 1, 0),
    "D": (0, -1, 0), "RIGHT": (0, -1, 0),
    "Q": (0, 0, 1), "Z": (0, 0, 1),
    "E": (0, 0, -1), "X": (0, 0, -1),
}
# 자유 카메라에서 운전에 쓰는 키 (W·A·S·D·Q·E 는 뷰포트 카메라 비행 키와 겹친다)
FREE_CAMERA_DRIVE_KEYS = {"UP", "DOWN", "LEFT", "RIGHT", "Z", "X"}
# LiDAR (선택): Ouster OS1-32, 베이스 윗판(z 0.28) 앞쪽. 팔 받침(x 0.146..0.372)과 윗판 앞끝(x 0.466) 사이
LIDAR_VARIANT = "OS1_REV6_32ch10hz1024res"  # 32채널, 10 Hz, 수평 1024
LIDAR_MOUNT = (0.42, 0.0, 0.36)  # base_link 기준 [m]
LIDAR_PATH = "/World/Robot/base_link/os1_lidar"  # base_link 아래에 두어 로봇과 같이 움직인다
LIDAR_FRAME = "lidar_link"
MAIN_VIEWPORT = "Viewport"  # 메인 화면 창 이름. 지도 창을 만들면 '활성 화면'이 바뀔 수 있어 이름으로 고정한다
MARKER_Z = 2.3  # 지도 창용 로봇 표시(빨간 원판) 높이 [m]. --overview-cut 보다 낮아야 지도에 보이고,
# 따라가는 카메라(높이 2.5 m, 아래로 약 28°)의 화면 위쪽 경계보다 높아 운전 화면은 가리지 않는다


def map_spec(name):
    """맵별 적재 방식 (Kit 없이 시험할 수 있게 순수 함수로 둔다).

    path 는 None (맵 없음), 에셋 루트 상대 경로, 또는 로컬 절대 경로·URL 이다 (local=True 면 에셋 루트에 붙이지 않는다).
    부지 USD 는 하늘·해를 스스로 가지고 1층 바닥이 z=0 이라, 바닥 평면 (얼룩) 과 추가 DistantLight 를 넣지 않는다.
    overview_prim 은 지도 창 범위를 잡을 prim 이다 (부지는 건물·지형이 200 m 를 넘어 도로 묶음으로 잡는다).
    """
    path = MAPS[name]
    site = name == "hospital_site"
    return {
        "path": path,
        "local": path is not None and (os.path.isabs(path) or "://" in path),
        "ground_plane": name in ("empty", "hospital"),
        "distant_light": not site,
        "overview_prim": "/World/Map/Site/Road" if site else "/World/Map",
    }


def add_scene_args(parser):
    """장면 공용 인자 (manual_control 과 같은 이름·기본값)."""
    parser.add_argument("--map", choices=MAPS, default="hospital")
    parser.add_argument("--vehicle", choices=VEHICLES, default="ridgeback_franka")
    parser.add_argument("--spawn", nargs=3, type=float, default=[0.0, 0.0, 0.0], metavar=("X", "Y", "YAW_DEG"))
    parser.add_argument("--max-speed", type=float, default=0.6, help="최대 직진·옆 이동 속도 [m/s]")
    parser.add_argument("--max-yaw-rate", type=float, default=0.8, help="최대 회전 속도 [rad/s]")
    parser.add_argument("--lin-damping", type=float, default=1.0e5, help="x/y 가상 관절 damping (2026-10-10 측정값)")
    parser.add_argument("--overview-cut", type=float, default=2.4, help="지도 창에서 이 높이 [m] 위(지붕·천장)는 잘라낸다")
    parser.add_argument("--ros2", action="store_true", help="ROS 2 브리지 켜기 (/clock, /isaac/odom, /tf 발행 + /isaac/cmd_vel 수신)")
    parser.add_argument("--cmd-timeout", type=float, default=0.5, help="/isaac/cmd_vel 이 이 시간 [s] 넘게 안 오면 정지")
    parser.add_argument("--no-tf", action="store_true", help="/tf (odom→base_link) 를 내지 않는다. Autoware 연동 때 쓴다")
    parser.add_argument("--lidar", action="store_true", help="Ouster OS1-32 LiDAR 를 달고 /isaac/points 발행 (--ros2 필요)")
    parser.add_argument("--arm-pose", choices=("stow", "usd"), default="stow",
                        help="stow = 팔을 뒤로 접어 Autoware 외형 안에 둔다 (주행용 기본값), usd = USD 기본 자세 (앞으로 뻗음)")
    parser.add_argument("--no-lidar-draw", action="store_true",
                        help="창 모드에서 LiDAR 점을 Isaac 화면에 그리지 않는다 (/isaac/points 는 그대로 낸다. 창 모드 렉 줄이기)")
    parser.add_argument("--headless", action="store_true")


def create_app(args):
    """SimulationApp 을 띄운다. Isaac 모듈은 이 뒤에만 import 할 수 있다."""
    if args.lidar:
        # RTX LiDAR 가 스캔 (0.1 s) 중 움직임을 점마다 반영하게 MotionBVH 를 켠다. 끄면 Isaac 이 "incorrect point cloud without
        # motion effects" 경고를 내고, 회전 중 점이 제 시각보다 10 ms 늦은 자세로 찍힌다 (2026-10-20 a0. 켜면 0 ms, 실행 속도 같음).
        # SimulationApp 은 sys.argv 를 kit 에 넘긴다
        sys.argv += ["--/renderer/raytracingMotion/enabled=true", "--/renderer/raytracingMotion/enabledForHydraEngines=0,1,2,3",
                     "--/renderer/raytracingMotion/enableHydraEngineMasking=true"]
    from isaacsim import SimulationApp

    return SimulationApp({"headless": args.headless})


def to_np(a):
    import numpy as np

    return a.numpy() if hasattr(a, "numpy") else np.asarray(a)


class KeyboardTeleop:
    """눌린 키 집합을 몸체 속도 명령으로 바꾼다."""

    def __init__(self, args, help_text=""):
        import carb
        import omni.appwindow

        self._carb, self.args, self.help_text = carb, args, help_text
        self.pressed = set()
        self.scale = 1.0
        self.follow = True
        self.reset_requested = False
        self.overview_window = None  # 지도 창 (GUI 에서만 만든다)
        self._sub = None
        window = omni.appwindow.get_default_app_window()
        keyboard = window.get_keyboard() if window else None
        if keyboard is not None:
            self._input = carb.input.acquire_input_interface()
            self._sub = self._input.subscribe_to_keyboard_events(keyboard, self._on_event)

    def _on_event(self, event, *args, **kwargs):
        kbd = self._carb.input.KeyboardEventType
        # 문자 입력(CHAR)·반복(KEY_REPEAT) 이벤트는 건너뛴다. CHAR 는 event.input 이 키가 아니라 str 이다.
        if event.type not in (kbd.KEY_PRESS, kbd.KEY_RELEASE):
            return True
        name = event.input.name
        if event.type == kbd.KEY_PRESS:
            self.pressed.add(name)
            if name == "R":
                self.reset_requested = True
            elif name in ("EQUAL", "NUMPAD_ADD"):
                self.scale = min(self.scale + 0.25, 2.0)
                print(f"[teleop] speed scale {self.scale:.2f}", flush=True)
            elif name in ("MINUS", "NUMPAD_SUBTRACT"):
                self.scale = max(self.scale - 0.25, 0.25)
                print(f"[teleop] speed scale {self.scale:.2f}", flush=True)
            elif name == "C":
                self.follow = not self.follow
                if self.follow:
                    print("[teleop] 따라가는 카메라. W/A/S/D/Q/E 와 방향키·Z/X 로 운전", flush=True)
                else:
                    print("[teleop] 자유 카메라. 마우스로 둘러보기 (오른쪽 버튼 + WASD 비행, Alt + 왼쪽 드래그 회전). "
                          "운전은 방향키·Z/X 만", flush=True)
            elif name == "M" and self.overview_window is not None:
                self.overview_window.visible = not self.overview_window.visible
                print(f"[teleop] 지도 창 {'보이기' if self.overview_window.visible else '숨기기'}", flush=True)
            elif name == "H":
                print(self.help_text, flush=True)
        elif event.type == kbd.KEY_RELEASE:
            self.pressed.discard(name)
        return True

    def command(self):
        import numpy as np

        if "SPACE" in self.pressed:
            return 0.0, 0.0, 0.0
        d = np.zeros(3)
        for k in self.pressed:
            if self.follow or k in FREE_CAMERA_DRIVE_KEYS:
                d += KEY_MAP.get(k, (0, 0, 0))
        d = np.clip(d, -1.0, 1.0) * self.scale
        return d[0] * self.args.max_speed, d[1] * self.args.max_speed, d[2] * self.args.max_yaw_rate


class Ros2Bridge:
    """Isaac 내장 ROS 2 브리지 (C++ OmniGraph 노드) 로 정답 odom·TF·/clock 을 내보내고 /isaac/cmd_vel 을 받는다.

    Kit Python 에서 rclpy 를 쓰지 않으므로 M1 의 numpy ABI 충돌이 없다. Python 은 노드 입력에 값을 넣고 출력을 읽기만 한다.
    ``extra`` 로 노드를 더할 수 있다 ({"create": [(이름, 형식)], "tick": [Tick·Context 에 이을 이름], "connect": [...], "values": [...]}).
    """

    GRAPH = "/World/ROS2Graph"

    def __init__(self, scene, extra=None):
        import omni.graph.core as og

        self.og, self.scene, args = og, scene, scene.args
        scene.app_utils.enable_extension("isaacsim.ros2.bridge")
        scene.app.update()
        extra = extra or {}
        keys = og.Controller.Keys
        ros_nodes = (["Clock", "Odom", "CmdVel", "Teleport"] + ([] if args.no_tf else ["TF"])
                     + (["LidarTF"] if args.lidar else []) + list(extra.get("tick", [])))
        create = [
            ("Tick", "omni.graph.action.OnPlaybackTick"),
            ("Context", "isaacsim.ros2.bridge.ROS2Context"),  # ROS_DOMAIN_ID 환경 변수를 따른다
            ("SimTime", "isaacsim.core.nodes.IsaacReadSimulationTime"),
            ("Clock", "isaacsim.ros2.bridge.ROS2PublishClock"),
            ("Odom", "isaacsim.ros2.bridge.ROS2PublishOdometry"),
            ("CmdVel", "isaacsim.ros2.bridge.ROS2SubscribeTwist"),
            ("CmdCount", "omni.graph.action.Counter"),  # 메시지를 받을 때만 실행된다 → 수신 횟수
            ("Teleport", "isaacsim.ros2.bridge.ROS2Subscriber"),  # 범용 구독 (C++). 필드는 outputs:position:x 형식
            ("TeleportCount", "omni.graph.action.Counter"),
        ]
        if not args.no_tf:
            create.append(("TF", "isaacsim.ros2.bridge.ROS2PublishRawTransformTree"))
        connect = [("SimTime.outputs:simulationTime", "Clock.inputs:timeStamp"),
                   ("CmdVel.outputs:execOut", "CmdCount.inputs:execIn"),
                   ("Teleport.outputs:execOut", "TeleportCount.inputs:execIn")]
        values = [
            ("Odom.inputs:topicName", "isaac/odom"),
            ("Odom.inputs:publishRawVelocities", True),  # 몸체 프레임 속도는 Python 이 계산해 넣는다
            ("CmdVel.inputs:topicName", "isaac/cmd_vel"),
            ("Teleport.inputs:topicName", "isaac/teleport"),
            ("Teleport.inputs:messagePackage", "geometry_msgs"),
            ("Teleport.inputs:messageName", "Pose"),
        ]
        if args.lidar:  # base_link → LiDAR 장착 위치. 한 번만 /tf_static 에 낸다 (Autoware 의 map→base_link 와 겹치지 않는다)
            t, q = scene.lidar_mount_tf()
            create.append(("LidarTF", "isaacsim.ros2.bridge.ROS2PublishRawTransformTree"))
            connect.append(("SimTime.outputs:simulationTime", "LidarTF.inputs:timeStamp"))
            values += [("LidarTF.inputs:topicName", "tf_static"), ("LidarTF.inputs:staticPublisher", True),
                       ("LidarTF.inputs:parentFrameId", "base_link"), ("LidarTF.inputs:childFrameId", LIDAR_FRAME),
                       ("LidarTF.inputs:translation", t), ("LidarTF.inputs:rotation", q)]
        create += list(extra.get("create", []))
        connect += list(extra.get("connect", []))
        values += list(extra.get("values", []))
        og.Controller.edit(
            {"graph_path": self.GRAPH, "evaluator_name": "execution"},
            {
                keys.CREATE_NODES: create,
                keys.CONNECT: [("Tick.outputs:tick", f"{n}.inputs:execIn") for n in ros_nodes]
                + [("Context.outputs:context", f"{n}.inputs:context") for n in ros_nodes] + connect,
                keys.SET_VALUES: values,
            },
        )
        attr = lambda name: og.Controller.attribute(f"{self.GRAPH}/{name}")  # noqa: E731
        self.attr = attr
        self._odom = {k: attr(f"Odom.inputs:{k}")
                      for k in ("timeStamp", "position", "orientation", "linearVelocity", "angularVelocity")}
        self._tf = None if args.no_tf else {k: attr(f"TF.inputs:{k}") for k in ("timeStamp", "translation", "rotation")}
        self._lin, self._ang = attr("CmdVel.outputs:linearVelocity"), attr("CmdVel.outputs:angularVelocity")
        self._count = attr("CmdCount.outputs:count")
        self._last_count, self._last_rx = 0, -1.0e9
        self._tp_count, self._tp_last = attr("TeleportCount.outputs:count"), 0
        print(f"[ros2] 발행 /clock /isaac/odom {'(TF 끔)' if args.no_tf else '/tf(odom→base_link)'}"
              f"{' /isaac/points /tf_static(base_link→' + LIDAR_FRAME + ')' if args.lidar else ''}, "
              f"수신 /isaac/cmd_vel /isaac/teleport "
              f"(ROS_DOMAIN_ID={os.environ.get('ROS_DOMAIN_ID', '미설정=0')}, "
              f"RMW={os.environ.get('RMW_IMPLEMENTATION', '미설정')})", flush=True)

    def publish(self):
        """지금 정답 pose 와 몸체 속도를 odom·TF 노드 입력에 넣는다 (다음 tick 에 발행, stamp 는 지금 시각)."""
        og, scene = self.og, self.scene
        x, y, th = scene.base_pose()
        v = to_np(scene.robot.get_dof_velocities(dof_indices=scene.base_idx))[0]  # world 축 vx, vy, ωz
        c, s = math.cos(th), math.sin(th)
        t = scene.SimulationManager.get_simulation_time()
        pos = [float(x), float(y), 0.0]
        quat = [0.0, 0.0, math.sin(th / 2), math.cos(th / 2)]  # IJKR = (x, y, z, w)
        values = [(self._odom["timeStamp"], t), (self._odom["position"], pos), (self._odom["orientation"], quat),
                  (self._odom["linearVelocity"], [float(c * v[0] + s * v[1]), float(-s * v[0] + c * v[1]), 0.0]),
                  (self._odom["angularVelocity"], [0.0, 0.0, float(v[2])])]
        if self._tf is not None:
            values += [(self._tf["timeStamp"], t), (self._tf["translation"], pos), (self._tf["rotation"], quat)]
        for a, value in values:
            og.Controller.set(a, value)

    def command(self):
        """마지막 /isaac/cmd_vel 의 (vx, vy, ωz). --cmd-timeout 넘게 안 왔으면 None."""
        og = self.og
        n = og.Controller.get(self._count)
        if n != self._last_count:
            self._last_count, self._last_rx = n, time.monotonic()
        if time.monotonic() - self._last_rx > self.scene.args.cmd_timeout:
            return None
        lin, ang = og.Controller.get(self._lin), og.Controller.get(self._ang)
        return float(lin[0]), float(lin[1]), float(ang[2])

    def teleport_request(self):
        """새 /isaac/teleport 가 왔으면 (x, y, yaw), 아니면 None. 출력 속성은 첫 메시지 뒤에 생기므로 횟수부터 본다."""
        og = self.og
        n = og.Controller.get(self._tp_count)
        if n == self._tp_last:
            return None
        self._tp_last = n
        f = {k: float(og.Controller.get(self.attr(f"Teleport.outputs:{k}")))
             for k in ("position:x", "position:y", "orientation:x", "orientation:y", "orientation:z", "orientation:w")}
        qx, qy, qz, qw = f["orientation:x"], f["orientation:y"], f["orientation:z"], f["orientation:w"]
        yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        return f["position:x"], f["position:y"], yaw


class Scene:
    """맵·로봇·(LiDAR)·(ROS 2 브리지) 를 만들고 play 까지 한다. 팔은 접은 자세로 순간 이동해 둔다.

    ``extra_ros`` 는 :class:`Ros2Bridge` 에 더할 노드, ``before_play(scene)`` 는 물리 장면 prim 을 만든 뒤 play 전에 부를 함수
    (소품 배치, PhysX 장면 설정 등) 다.
    """

    def __init__(self, app, args, dt=DT, extra_ros=None, before_play=None):
        import isaacsim.core.experimental.utils.app as app_utils
        import isaacsim.core.experimental.utils.stage as stage_utils
        import numpy as np
        import omni.usd
        from isaacsim.core.experimental.objects import DistantLight, GroundPlane
        from isaacsim.core.experimental.prims import Articulation
        from isaacsim.core.simulation_manager import SimulationManager
        from isaacsim.storage.native import get_assets_root_path, path_join
        from pxr import Sdf, Usd

        self.app, self.args, self.dt = app, args, dt
        self.app_utils, self.SimulationManager = app_utils, SimulationManager
        self.marker_op = None
        # --- 맵 불러오기 ---
        root = get_assets_root_path()
        stage_utils.create_new_stage()
        stage_utils.set_stage_up_axis("Z")
        stage_utils.set_stage_units(meters_per_unit=1.0)
        spec = map_spec(args.map)
        if spec["ground_plane"]:
            GroundPlane("/World/GroundPlane", positions=[0, 0, 0])
        if spec["path"]:
            if spec["local"] and "://" not in spec["path"] and not os.path.isfile(spec["path"]):
                raise SystemExit(f"맵 USD 가 없다: {spec['path']} (make_site.py --config 로 만든다)")
            usd = spec["path"] if spec["local"] else path_join(root, spec["path"])
            stage_utils.add_reference_to_stage(usd_path=usd, path="/World/Map")
        if spec["distant_light"]:
            DistantLight("/World/DistantLight").set_intensities(1000)

        # --- 차량 소환 ---
        stage_utils.add_reference_to_stage(usd_path=path_join(root, VEHICLES[args.vehicle]), path="/World/Robot")
        self.sx, self.sy, self.syaw_deg = args.spawn
        self.robot = Articulation("/World/Robot", positions=[[self.sx, self.sy, 0.0]], reset_xform_op_properties=True)
        # x·y 가상 관절의 옛 PhysX 관절 마찰 (jointFriction 0.1) 을 없앤다 (play 전에 써야 물리에 들어간다). 마찰 한도가
        # 0.1·M·g·(1 + |y 관절 변위|) 라 소환 자리에서 y 로 4.5 m 넘게 가면 x 구동 힘 한계 1000 N 을 넘어 x 관절이 0 에
        # 붙었다 (2026-10-20 병원 시험). 가상 관절은 바퀴 대신이라 이 마찰은 물리적 의미가 없다
        for prim in Usd.PrimRange(omni.usd.get_context().get_stage().GetPrimAtPath("/World/Robot")):
            if prim.GetName() in BASE_JOINTS[:2]:
                prim.CreateAttribute("physxJoint:jointFriction", Sdf.ValueTypeNames.Float).Set(0.0)

        # --- LiDAR (선택) ---
        self.lidar = None
        if args.lidar:
            from isaacsim.sensors.experimental.rtx import Lidar

            self.lidar = Lidar.create(LIDAR_PATH, config="OS1", variant=LIDAR_VARIANT, tick_rate=10.0,
                                      translations=[list(LIDAR_MOUNT)])

        self.ros = Ros2Bridge(self, extra_ros) if args.ros2 else None  # 그래프는 play 전에 만든다

        SimulationManager.setup_simulation(dt=dt, device="cpu")
        if before_play is not None:
            before_play(self)
        if self.lidar is not None:
            from isaacsim.sensors.experimental.rtx import LidarSensor

            app.update()
            lidar_sensor = LidarSensor(self.lidar, annotators=[])
            # 반사 세기와 점마다 찍힌 시각도 낸다 (지도 품질, 움직이며 찍을 때 흐림 보정용)
            lidar_sensor.attach_writer("RtxLidarROS2PublishPointCloud", topicName="isaac/points", frameId=LIDAR_FRAME,
                                       outputIntensity=True, outputTimestamp=True)
            if not args.headless and not args.no_lidar_draw:
                lidar_sensor.attach_writer("draw-point-cloud", color=[0.0, 1.0, 0.5, 1.0], size=0.03)  # Isaac 화면에 초록 점
        app_utils.play()
        app.update()

        robot = self.robot
        self.base_idx = robot.get_dof_indices(BASE_JOINTS)
        robot.switch_dof_control_mode("velocity", dof_indices=self.base_idx)
        damp = to_np(robot.get_dof_gains(dof_indices=self.base_idx)[1]).copy()
        damp[0, :2] = args.lin_damping
        robot.set_dof_gains(stiffnesses=np.zeros((1, 3)), dampings=damp, dof_indices=self.base_idx)
        # USD 의 x·y 가상 관절은 구동 힘 한계가 1000 N 이라 damping 1e5 에서 속도 오차 0.01 m/s 만으로 포화되고, 포화되면
        # 축끼리 섞인다 (키보드 자체 시험 A 2 s 에 x 로 0.028 m). 1e5 N 이면 명령을 99.6% 따르고 섞임이 0.001 m 다.
        # 대신 벽에 막히면 damping × 속도 오차 만큼 세게 미니, 충돌을 보는 장면에서는 낮춘다
        max_eff = to_np(robot.get_dof_max_efforts(dof_indices=self.base_idx)).copy()
        eff0 = max_eff[0].tolist()
        max_eff[0, :2] = BASE_MAX_FORCE
        robot.set_dof_max_efforts(max_eff, dof_indices=self.base_idx)
        print(f"[base] x·y·yaw 관절 구동 힘 한계 {eff0} → {max_eff[0].tolist()}", flush=True)

        # --- 팔 자세 ---
        self.arm_idx = self.arm_q = None
        if args.arm_pose == "stow" and args.vehicle in ARM_STOW:
            self.arm_idx = robot.get_dof_indices([name for name, _ in ARM_STOW[args.vehicle]])
            self.arm_q = np.array([[q for _, q in ARM_STOW[args.vehicle]]])
            lim_lo, lim_hi = (to_np(a) for a in robot.get_dof_limits(dof_indices=self.arm_idx))
            if np.any(self.arm_q < lim_lo + 0.01) or np.any(self.arm_q > lim_hi - 0.01):
                raise SystemExit(f"접는 자세가 관절 한계 안쪽 0.01 rad 를 벗어난다: {self.arm_q} / [{lim_lo}, {lim_hi}]")
        elif args.arm_pose == "stow":
            print(f"[arm] {args.vehicle} 는 접는 자세가 없어 USD 기본 자세를 쓴다", flush=True)
        self.hold_arm(snap=True)

    def lidar_mount_tf(self):
        """base_link → LiDAR 광학 중심 (vendor USD 의 장착 오프셋 포함). (translation, IJKR quaternion)."""
        import omni.usd
        from pxr import UsdGeom

        stage = omni.usd.get_context().get_stage()
        cache = UsdGeom.XformCache()
        base = cache.GetLocalToWorldTransform(stage.GetPrimAtPath("/World/Robot/base_link"))
        sensor = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(self.lidar.paths[0]))
        rel = (sensor * base.GetInverse()).RemoveScaleShear()  # USD 는 행벡터 규약: p_world = p_local · M
        t, q = rel.ExtractTranslation(), rel.ExtractRotationQuat()
        im = q.GetImaginary()
        print(f"[lidar] Ouster {LIDAR_VARIANT} 광학 중심 = base_link ({t[0]:+.3f}, {t[1]:+.3f}, {t[2]:+.3f}) m", flush=True)
        return [t[0], t[1], t[2]], [im[0], im[1], im[2], q.GetReal()]

    def hold_arm(self, snap=False):
        """접은 팔 자세를 유지한다. snap 이면 그 자세로 순간 이동한다 (시작 때 한 번, 팔이 공간을 휘젓지 않게).

        set_dof_positions·set_dof_velocities 는 지정하지 않은 DOF 의 목표까지 그 순간 값으로 덮어쓰므로
        (articulation.py set_dof_positions 1616-1624) 베이스를 옮긴 뒤에도 팔 목표를 다시 넣는다.
        """
        import numpy as np

        if self.arm_idx is None:
            return
        if snap:
            self.robot.set_dof_positions(self.arm_q, dof_indices=self.arm_idx)
            self.robot.set_dof_velocities(np.zeros_like(self.arm_q), dof_indices=self.arm_idx)
        self.robot.set_dof_position_targets(self.arm_q, dof_indices=self.arm_idx)
        self.robot.set_dof_velocity_targets(np.zeros_like(self.arm_q), dof_indices=self.arm_idx)

    def arm_error(self):
        """접은 자세와 실제 팔 관절 각도의 최대 차이 [rad] (접지 않으면 0)."""
        import numpy as np

        if self.arm_idx is None:
            return 0.0
        return float(np.max(np.abs(to_np(self.robot.get_dof_positions(dof_indices=self.arm_idx)) - self.arm_q)))

    def body_ranges(self):
        """링크 실제 위치(물리)와 메시 정점으로 base_link 기준 범위를 잰다. {링크 이름: (lo, hi)}.

        USD 의 xform 은 물리 결과로 갱신되지 않을 수 있어 링크 자세는 RigidPrim(물리 뷰)에서 읽는다.
        메시 → 링크 상대 변환은 USD 에서 고정이므로 USD 값을 쓴다 (둘 다 같은 만큼 낡아도 상대값은 맞다).
        """
        import numpy as np
        import omni.usd
        from isaacsim.core.experimental.prims import RigidPrim
        from pxr import Usd, UsdGeom

        def R_of(q):  # wxyz
            w, x, y, z = q
            return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                             [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                             [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])

        stage = omni.usd.get_context().get_stage()
        paths = [p for p in self.robot.link_paths[0] if p.rsplit("/", 1)[-1].startswith(("panda_", "base_link"))]
        pos, quat = (to_np(a) for a in RigidPrim(paths).get_world_poses())
        k_base = next(k for k, p in enumerate(paths) if p.endswith("/base_link"))
        R_b, t_b = R_of(quat[k_base]), pos[k_base]
        xf = UsdGeom.XformCache(Usd.TimeCode.Default())
        ranges = {}
        for k, p in enumerate(paths):
            link = stage.GetPrimAtPath(p)
            link_inv = xf.GetLocalToWorldTransform(link).GetInverse()
            pts = []
            for prim in Usd.PrimRange(link, Usd.TraverseInstanceProxies()):
                if not prim.IsA(UsdGeom.Mesh):
                    continue
                v = prim.GetAttribute("points").Get()
                if not v:
                    continue
                rel = xf.GetLocalToWorldTransform(prim) * link_inv  # 메시 → 링크 (USD 행벡터 규약)
                m = np.array(rel)
                pts.append(np.asarray(v, dtype=np.float64) @ m[:3, :3] + m[3, :3])
            if not pts:
                continue
            local = ((np.vstack(pts) @ R_of(quat[k]).T + pos[k]) - t_b) @ R_b  # base_link 기준 = R_bᵀ (world - t_b)
            ranges[p.rsplit("/", 1)[-1]] = (local.min(0), local.max(0))
        return ranges

    def arm_report(self):
        import numpy as np

        ranges = self.body_ranges()
        arm = {n: r for n, r in ranges.items() if n.startswith("panda_")}
        alo = np.min([r[0] for r in arm.values()], axis=0)
        ahi = np.max([r[1] for r in arm.values()], axis=0)
        blo, bhi = ranges["base_link"]
        front = sorted(arm.items(), key=lambda kv: -kv[1][1][0])[:3]
        fx, fy, fz = FOOTPRINT
        inside = ahi[0] <= fx and alo[0] >= -fx and max(abs(alo[1]), abs(ahi[1])) <= fy and ahi[2] <= fz
        print(f"[arm] pose={'stow' if self.arm_idx is not None else 'usd'} 관절 오차 {self.arm_error():.5f} rad, "
              f"팔 base_link x[{alo[0]:+.3f},{ahi[0]:+.3f}] y[{alo[1]:+.3f},{ahi[1]:+.3f}] z[{alo[2]:+.3f},{ahi[2]:+.3f}] → "
              f"{'외형 안' if inside else '외형 밖'} (외형 ±{fx}, ±{fy}, z≤{fz}). "
              f"앞쪽 링크 {', '.join(f'{n} {r[1][0]:+.3f}' for n, r in front)}. "
              f"베이스 x[{blo[0]:+.3f},{bhi[0]:+.3f}] y[{blo[1]:+.3f},{bhi[1]:+.3f}] z[{blo[2]:+.3f},{bhi[2]:+.3f}]",
              flush=True)

    def teleport(self, x, y, yaw, hold=True):
        """가상 관절로 베이스를 world (x, y, yaw) 로 옮기고 속도·명령을 0 으로 한다 (관절 원점 = 소환 위치).

        ``hold`` 면 팔 목표를 접은 자세로 다시 넣는다 (set_dof_positions 가 모든 DOF 목표를 덮어쓰므로).
        """
        import numpy as np

        self.robot.set_dof_positions(np.array([[x - self.sx, y - self.sy, yaw]]), dof_indices=self.base_idx)
        self.robot.set_dof_velocities(np.zeros((1, 3)), dof_indices=self.base_idx)
        self.robot.set_dof_velocity_targets(np.zeros((1, 3)), dof_indices=self.base_idx)
        if hold:
            self.hold_arm()

    def reset_to_spawn(self):
        """소환 위치와 소환 방향으로 되돌린다."""
        self.teleport(self.sx, self.sy, math.radians(self.syaw_deg))

    def base_pose(self):
        q = to_np(self.robot.get_dof_positions(dof_indices=self.base_idx))[0]
        return self.sx + q[0], self.sy + q[1], q[2]

    def step(self, vx, vy, wz):
        """몸체 프레임 명령을 world 프레임 관절 속도로 바꿔 한 스텝 진행한다 (x·y 관절이 world 축)."""
        import numpy as np
        from pxr import Gf

        th = self.base_pose()[2]
        c, s = math.cos(th), math.sin(th)
        self.robot.set_dof_velocity_targets(np.array([[c * vx - s * vy, s * vx + c * vy, wz]]), dof_indices=self.base_idx)
        self.app.update()
        if self.ros is not None:
            self.ros.publish()
        if self.marker_op is not None:
            x, y, _ = self.base_pose()
            self.marker_op.Set(Gf.Vec3d(float(x), float(y), MARKER_Z))  # numpy float 은 Gf 가 받지 않는다

    def follow_camera(self):
        """로봇 뒤 3.5 m, 높이 2.5 m 에서 로봇을 바라본다 (CARLA 3인칭 시점)."""
        from isaacsim.core.rendering_manager import ViewportManager

        x, y, th = self.base_pose()
        ViewportManager.set_camera_view(
            ViewportManager.get_camera(MAIN_VIEWPORT),
            eye=[x - 3.5 * math.cos(th), y - 3.5 * math.sin(th), 2.5],
            target=[x, y, 0.6],
        )

    def setup_overview(self, width=640, height=480):
        """맵 전체를 위에서 내려다보는 카메라, 로봇 표시, 두 번째 화면(지도 창)을 만든다."""
        import omni.usd
        from omni.kit.viewport.utility import create_viewport_window
        from pxr import Gf, Sdf, Usd, UsdGeom

        sx, sy = self.sx, self.sy
        stage = omni.usd.get_context().get_stage()
        # 지도 범위는 맵 USD 의 바운딩 박스. 맵이 없거나 200 m 넘게 크면(바닥 평면 등) 소환 위치 주변 30 m
        lo, hi = Gf.Vec3d(sx - 15, sy - 15, 0), Gf.Vec3d(sx + 15, sy + 15, 0)
        map_prim = stage.GetPrimAtPath(map_spec(self.args.map)["overview_prim"])
        if map_prim.IsValid():
            rng = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_]).ComputeWorldBound(map_prim)
            rng = rng.ComputeAlignedRange()
            if not rng.IsEmpty() and max(rng.GetSize()[0], rng.GetSize()[1]) < 200.0:
                lo, hi = rng.GetMin(), rng.GetMax()
        cx, cy = (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2
        focal, h_ap = 18.0, 20.955
        v_ap = h_ap * height / width
        # 화각 안에 지도 전체(10% 여유)가 들어오는 높이. tan(fov/2) = aperture / (2 * focal)
        cam_z = max((hi[0] - lo[0]) * 1.1 * focal / h_ap, (hi[1] - lo[1]) * 1.1 * focal / v_ap, 5.0)
        cam = UsdGeom.Camera.Define(stage, "/World/OverviewCamera")
        cam.CreateFocalLengthAttr(focal)
        cam.CreateHorizontalApertureAttr(h_ap)
        cam.CreateVerticalApertureAttr(v_ap)
        # 가까운 쪽 잘라내기: 카메라에서 (cam_z - cut) 보다 가까운 것, 즉 바닥에서 cut 보다 높은 지붕·천장은 안 보인다
        cam.CreateClippingRangeAttr(Gf.Vec2f(max(0.1, cam_z - self.args.overview_cut), cam_z + 50.0))
        UsdGeom.XformCommonAPI(cam).SetTranslate(Gf.Vec3d(cx, cy, cam_z))  # 회전 없음 = 아래를 본다, 화면 위쪽 = +Y
        marker = UsdGeom.Cylinder.Define(stage, "/World/RobotMarker")  # 납작한 원판, 물리 없음 (보이기만)
        marker.CreateAxisAttr(UsdGeom.Tokens.z)
        marker.CreateRadiusAttr(0.5)
        marker.CreateHeightAttr(0.05)
        marker.CreateDisplayColorAttr([Gf.Vec3f(1.0, 0.1, 0.1)])
        self.marker_op = marker.AddTranslateOp()
        self.marker_op.Set(Gf.Vec3d(sx, sy, MARKER_Z))
        window = create_viewport_window(
            name="Map Overview", width=width, height=height, position_x=40, position_y=60,
            camera_path=Sdf.Path("/World/OverviewCamera"),
        )
        print(f"[overview] map bounds x[{lo[0]:.1f}, {hi[0]:.1f}] y[{lo[1]:.1f}, {hi[1]:.1f}] "
              f"camera z={cam_z:.1f} m, cut above {self.args.overview_cut:.1f} m, window={'ok' if window else 'FAILED'}", flush=True)
        return window

    def close(self):
        self.app_utils.stop()
        self.app.close()


class TourRecorder:
    """배달 영상 녹화 (manual_control --record). 카메라 둘을 every 스텝마다 나란히 붙여 JPEG 로 남긴다.

    왼쪽은 위에서 따라가는 카메라다 (로봇 위 top_h, 회전 없이 아래를 보고 화면 위 = +Y, 바닥에서 cut 위는 잘라 천장·지붕을 뺀다).
    오른쪽은 뒤 3인칭 카메라다 (뒤 5 m·높이 3.6 m 라 3 m 방 벽 너머가 보인다). frames.csv 에 (프레임, sim 시각, 로봇 x·y·yaw) 를 남겨
    tour_video.py 가 방 이름표·배달 자막을 얹는다. 첫 warmup 스텝은 렌더 예열로 건너뛴다.
    step(near=True) 면 3인칭을 가까이 둔다 (뒤 1.6 m·왼쪽 1.2 m·높이 1.5 m 에서 앞 0.8 m 를 봄, 팔 동작용). every 를 주면 그 간격으로 찍는다.
    live=True 면 (웹 실시간 화면, goal_web /live.mjpg) 번호 붙은 JPEG·frames.csv 대신 out/live.jpg 한 장을 덮어쓴다.
    """

    TOP, CHASE = "/World/TourTopCam", "/World/TourChaseCam"
    FOCAL, APERTURE = 18.0, 20.955  # 위 카메라 [mm]. 수평 화각 60.4° → 높이 26 m 에서 바닥 폭 30.3 m
    LIVE = "live.jpg"

    def __init__(self, scene, out, every=6, size=(960, 720), top_h=26.0, cut=3.2, warmup=60, live=False):
        import omni.replicator.core as rep
        import omni.usd
        from pxr import Gf, UsdGeom

        os.makedirs(out, exist_ok=True)
        stage = omni.usd.get_context().get_stage()
        self.scene, self.out, self.every, self.top_h, self.warmup, self.live = scene, out, every, top_h, warmup, live
        self.ops, self.anns = {}, []
        for path, focal, clip in ((self.TOP, self.FOCAL, (top_h - cut, top_h + 2.0)), (self.CHASE, 14.0, (0.05, 300.0))):
            cam = UsdGeom.Camera.Define(stage, path)
            cam.CreateFocalLengthAttr(focal)
            cam.CreateHorizontalApertureAttr(self.APERTURE)
            cam.CreateVerticalApertureAttr(self.APERTURE * size[1] / size[0])
            cam.CreateClippingRangeAttr(Gf.Vec2f(*clip))  # 뷰포트 기본 카메라와 달리 render product 는 이 잘라내기를 따른다
            self.ops[path] = UsdGeom.Xformable(cam).AddTransformOp()
            rp = rep.create.render_product(path, size)
            ann = rep.AnnotatorRegistry.get_annotator("rgb")
            ann.attach([rp])
            self.anns.append(ann)
        self.k = self.n = 0
        self.k_last = warmup - warmup % every  # 마지막으로 찍은 스텝 (기본 간격이면 every 의 배수마다 찍던 옛 동작과 같다)
        self.csv = None if live else open(os.path.join(out, "frames.csv"), "w")
        if self.csv:
            self.csv.write(f"# top_h={top_h} focal={self.FOCAL} aperture={self.APERTURE} size={size[0]}x{size[1]} cut={cut} every={every}\n")
            self.csv.write("frame,sim_t,x,y,yaw_deg\n")

    def step(self, near=False, every=None):
        import cv2
        import numpy as np
        from pxr import Gf

        self.k += 1
        x, y, th = self.scene.base_pose()
        c, s = math.cos(th), math.sin(th)
        self.ops[self.TOP].Set(Gf.Matrix4d(1.0).SetTranslateOnly(Gf.Vec3d(float(x), float(y), self.top_h)))
        if near:
            eye = Gf.Vec3d(float(x - 1.6 * c - 1.2 * s), float(y - 1.6 * s + 1.2 * c), 1.5)
            target = Gf.Vec3d(float(x + 0.8 * c), float(y + 0.8 * s), 0.6)
        else:
            eye = Gf.Vec3d(float(x - 5.0 * c), float(y - 5.0 * s), 3.6)
            target = Gf.Vec3d(float(x + 2.0 * c), float(y + 2.0 * s), 0.5)
        self.ops[self.CHASE].Set(Gf.Matrix4d(1.0).SetLookAt(eye, target, Gf.Vec3d(0.0, 0.0, 1.0)).GetInverse())
        if self.k <= self.warmup or self.k - self.k_last < (self.every if every is None or self.live else every):  # live 는 간격 고정 (인코딩 부담)
            return
        self.k_last = self.k
        imgs = [np.asarray(a.get_data()) for a in self.anns]
        if any(d.ndim != 3 or not d.size for d in imgs):
            return
        frame = np.ascontiguousarray(np.concatenate([d[..., :3] for d in imgs], axis=1))
        if self.live:  # 읽는 쪽 (goal_web) 이 반쪽 파일을 보지 않게 tmp 에 쓰고 이름만 바꾼다
            ok, buf = cv2.imencode(".jpg", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                path = os.path.join(self.out, self.LIVE)
                with open(path + ".tmp", "wb") as f:
                    f.write(buf.tobytes())
                os.replace(path + ".tmp", path)
            self.n += 1
            return
        cv2.imwrite(os.path.join(self.out, f"{self.n:06d}.jpg"), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
        t = self.scene.SimulationManager.get_simulation_time()
        self.csv.write(f"{self.n},{t:.4f},{float(x):.4f},{float(y):.4f},{math.degrees(th):.3f}\n")
        self.n += 1
        if self.n % 50 == 0:
            self.csv.flush()

    def close(self):
        if self.csv:
            self.csv.close()
