# 목적지 웹 페이지 노드: 지도 위 정해 둔 지점을 누르면 검사된 지점 링크를 거쳐 그 지점까지 자동으로 달리게 한다 (표준 라이브러리 HTTP 서버 + AD API)
"""목적지 웹 페이지 (goal_web).

실행. Autoware 런치 (e2e_simulator simulator_type:=isaac) 가 freespace 지도에서 함께 띄운다. 브라우저로 http://localhost:8088/ 을 연다.
    ros2 run autoware_isaac_interface goal_web --ros-args -p drive_goals:=<지도>/drive_goals.yaml [-p host:=0.0.0.0] [-p port:=8088]

- 입력. drive_goals.yaml 의 places·place_links·place_window_m (make_freespace_map check_places 가 A* 로 검사한 것) 과 같은 폴더의
  freespace_masks.npz (obst·region, 웹 지도 배경). places 가 없으면 서버를 띄우지 않고 아무것도 하지 않는다.
- 페이지에서 지점을 누르면 (POST /api/go) 로봇 자세 (/localization/kinematic_state) 에서 그 지점까지 Dijkstra 로 지점을 고르고
  (place_graph, 비용 = 검사 때 잰 A* 경로 길이), 구간마다 drive_test.run_leg 와 같은 순서로 달린다.
    STOP·정지 → clear_route → 더미 차선 set_route (segments) → 시나리오 Parking·계획 경로 → autonomous 가능
    → change_to_autonomous → ARRIVED
  로봇이 지점 AT_PLACE 안이면 그 지점에서 출발하고, 아니면 창 (place_window_m) 안 지점으로 가는 첫 구간 (미리 검사 안 됨) 을 더한다.
- single_leg (런치 planner:=omni, 계획기가 지도 전체를 본다). 고른 지점 경로의 마지막 구간 목표 (같은 도착 yaw) 하나로 바로 간다.
  그 한 구간이 route 거절·계획 실패·계획 시간 초과로 끝나면 지점 그래프 구간으로 한 번 되돌려 다시 간다.
- 도착 방향 (12-05). 계획을 받으면 끝 접선에서 구간 도착 yaw 까지의 끝 제자리 회전을 잰다. END_TURN_MAX_DEG 를 넘으면 도착 yaw 를
  들어온 방향 (접선에서 그 안인 지점 후보, 없으면 접선) 으로 바꾸고 그 자리에서 route 를 한 번 다시 정한다. 끝 회전은 선속도만
  보는 Autoware 멈춤 판정 (1 s) 에 잘리기 때문이다. 배달 도킹 방향은 장면 앱이 따로 맞춘다.
- 바깥 도로 우측통행 (12-06). single_leg 이고 drive_goals 폴더에 road_lanes.yaml 이 있으면 도로 위 지점의 구간 목표를 도착
  yaw 방향 오른쪽 차로 가운데로 옮긴다 (차로와 60° 밖이면 그대로, 되돌림 그래프 구간도 같다). 도착 방향을 바꾸면 자리도 다시
  정한다. 로봇이 도로 위 지점의 두 차로 자리 가운데 어디에 있어도 그 지점에 있는 것으로 본다.
- 거절과 끝내기. 측위 전, 주행 중 (AUTONOMOUS 또는 임무 중), 창 안 지점 없음이면 거절한다. 멈추기 (POST /api/stop) 는
  change_to_stop 을 부르고 임무를 끝낸다. ARRIVED 전에 AUTONOMOUS 를 OUT_OF_AUTO 넘게 벗어나면 (RViz STOP·MRM), 구간이
  실패하면 (STOP 으로 세움), sim 시간이 되감기면 (Isaac 재시작) 임무를 끝낸다. 다시 시도하지 않는다.
- 웹 실시간 화면·배달 (12-13, 서버 웹 데모). live_jpg 를 주면 Isaac TourRecorder live.jpg 를 /live.mjpg (MJPEG) 로 낸다.
  deliver_scenario (바구니 시나리오) 를 주면 POST /api/deliver {cube, room}·/api/refill 로 deliver_mission 한 건·다시 채우기를
  띄운다 (web_jobs). 일이 도는 동안 일의 토큰 (X-Job-Token) 이 없는 이동은 거절하고, 멈추기는 일의 프로세스 그룹을 끝낸다.
  둘 다 비면 예전과 같다.
- HTTP 스레드는 rclpy 를 부르지 않는다. 명령은 큐로 넘겨 벽시계 타이머 (TICK) 가 처리하고, 상태는 타이머가 만든 사본을 읽는다.
  다른 사이트가 브라우저로 명령을 보내지 못하게 POST 는 Origin 이 같은 호스트일 때만 받는다 (인증은 없다).
"""
import io
import json
import math
import os
import queue
import signal
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from autoware_adapi_v1_msgs.msg import (LocalizationInitializationState, OperationModeState, RoutePrimitive, RouteSegment,
                                        RouteState)
from autoware_adapi_v1_msgs.srv import ChangeOperationMode, ClearRoute, SetRoute
from autoware_internal_planning_msgs.msg import Scenario
from geometry_msgs.msg import PoseArray
from nav_msgs.msg import Odometry
from rcl_interfaces.msg import Log
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import Bool, String

from autoware_isaac_interface import arm_state
from autoware_isaac_interface import place_graph as pg
from autoware_isaac_interface.drive_test import (FS, FS_GOAL_TOL, FS_PLAN_STAMP_SLACK, FS_PLAN_WAIT, FS_PLANNERS,
                                                 FS_SCENARIO_SETTLE, FS_SCENARIO_WAIT, FS_STOPPED_OUTSIDE)
from autoware_isaac_interface.road_lanes import RoadLanes
from autoware_isaac_interface.web_jobs import Jobs

PKG = "autoware_isaac_interface"
TICK = 0.1  # [wall s] 상태기계·상태 사본 주기
AT_PLACE = 1.0  # [m] 로봇이 지점에서 이 안이면 그 지점에서 출발한다 (검사된 링크만 쓴다)
STILL = 0.01  # [m/s, rad/s] 정지 판정 (drive_test.wait_still 과 같다)
OUT_OF_AUTO = 1.0  # [wall s] ARRIVED 보다 STOP 이 먼저 올 수 있어 이만큼 기다린 뒤 '도착 전에 벗어남' 으로 본다
LEG_TIMEOUT = 600.0  # [wall s] 구간 하나의 주행 상한
REWIND = 1.0  # [sim s] sim 시간이 이만큼 넘게 뒤로 가면 Isaac 재시작으로 본다
ARM_STALE = 2.0  # [wall s] 받던 팔 상태가 이만큼 끊기면 '알 수 없음' 으로 보고 출발을 거절한다
PLAN_POINTS = 300  # 페이지로 보내는 계획 경로 점 수 상한
END_TURN_MAX_DEG = 15.0  # [deg] 계획 끝 접선에서 도착 yaw 까지 끝 제자리 회전 상한. 넘으면 도착 yaw 를 들어온 방향으로 바꾼다 (12-05)
# 끝 회전은 선속도만 보는 Autoware 멈춤 판정 (1 s) 에 잘려 약 25° 까지만 돈다 (C1·C2 21.6–25.0° 는 끝까지, D5·S0c 는 약 25° 에서 잘림)
LOC = {0: "UNKNOWN", 1: "UNINITIALIZED", 2: "INITIALIZING", 3: "INITIALIZED"}
MODE = {0: "UNKNOWN", 1: "STOP", 2: "AUTONOMOUS", 3: "LOCAL", 4: "REMOTE"}
ROUTE = {0: "UNKNOWN", 1: "UNSET", 2: "SET", 3: "ARRIVED", 4: "CHANGING"}
PHASE = {"wait_stop": "정지 기다림", "clear": "경로 지움", "set": "경로 정함", "plan": "계획 기다림", "engage": "출발 준비",
         "drive": "주행 중"}
AUTO = OperationModeState.AUTONOMOUS
LIVE_FPS = 10.0  # [Hz] /live.mjpg 최대 프레임 (장면은 sim 10 fps 로 쓴다)
LIVE_FRESH = 5.0  # [wall s] live.jpg 가 이 안에 바뀌었으면 화면이 살아 있다고 본다


def ro(word):
    """이름 뒤 조사 '로' / '으로' (받침이 없거나 ㄹ 이면 '로'). 영문·숫자는 읽는 소리로 (3 삼, 6 육, 0 영 만 '으로')."""
    c = word.strip()[-1:]
    if "가" <= c <= "힣":
        return "로" if (ord(c) - 0xAC00) % 28 in (0, 8) else "으로"
    return "으로" if c and c in "360" else "로"


def map_png(path):
    """freespace_masks.npz 로 웹 배경 PNG 를 그린다 (행 0 = y 최대). (png, origin [x, y], 칸 [m], [가로, 세로]) 를 돌려준다."""
    from PIL import Image

    z = np.load(path)
    obst, region = z["obst"].astype(bool), z["region"].astype(bool)
    img = np.empty(obst.shape + (3,), np.uint8)
    img[:] = (236, 238, 241)  # 갈 수 없는 빈 곳 (잔디·인도·건물 안 다른 곳)
    img[region] = (211, 232, 217)  # 갈 수 있는 곳 (freespace 영역)
    img[obst] = (84, 92, 104)  # 장애물 (벽·나무·연석, z 0–1.8 m)
    buf = io.BytesIO()
    Image.fromarray(img[::-1]).save(buf, "PNG", optimize=True)
    return buf.getvalue(), [float(v) for v in z["origin"]], float(z["src_res"]), [int(obst.shape[1]), int(obst.shape[0])]


class Handler(BaseHTTPRequestHandler):
    server_version = "goal_web"

    def log_message(self, fmt, *args):  # 요청마다 찍지 않는다 (5 Hz 상태 조회)
        pass

    def reply(self, code, ctype, body):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def reply_json(self, code, obj):
        self.reply(code, "application/json; charset=utf-8", json.dumps(obj, ensure_ascii=False).encode())

    def stream(self, app):
        """live.jpg 가 바뀔 때마다 한 장씩 보낸다 (multipart/x-mixed-replace). 브라우저가 끊으면 끝난다."""
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=" + MJPEG_BOUNDARY)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        last = None
        try:
            while not app.closing:
                data, key = read_live(app.live_jpg, last)
                if data is not None:
                    last = key
                    self.wfile.write(mjpeg_part(data))
                    self.wfile.flush()
                time.sleep(1.0 / LIVE_FPS)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        app, path = self.server.app, self.path.split("?")[0]
        if path in ("/", "/index.html"):
            self.reply(200, "text/html; charset=utf-8", app.page())
        elif path == "/map.png" and app.png is not None:
            self.reply(200, "image/png", app.png)
        elif path == "/api/map":
            self.reply(200, "application/json; charset=utf-8", app.map_info)
        elif path == "/api/state":
            self.reply(200, "application/json; charset=utf-8", app.snapshot())
        elif path == "/live.mjpg" and app.live_jpg:
            self.stream(app)
        elif path == "/live.jpg" and app.live_jpg:
            data, _ = read_live(app.live_jpg, None)
            if data is None:
                return self.reply_json(404, {"ok": False, "message": "Isaac 실시간 화면이 아직 없다"})
            self.reply(200, "image/jpeg", data)
        else:
            self.reply_json(404, {"ok": False, "message": f"없는 주소 {path}"})

    def do_POST(self):
        app, path = self.server.app, self.path.split("?")[0]
        if path not in ("/api/go", "/api/stop", "/api/deliver", "/api/refill"):
            return self.reply_json(404, {"ok": False, "message": f"없는 주소 {path}"})
        origin = self.headers.get("Origin")
        if origin and origin.split("://", 1)[-1] != self.headers.get("Host"):
            return self.reply_json(403, {"ok": False, "message": "다른 사이트에서 온 요청은 받지 않는다"})
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n).decode() or "{}") if n > 0 else {}
        except (ValueError, UnicodeDecodeError):
            return self.reply_json(400, {"ok": False, "message": "본문이 JSON 이 아니다"})
        body = body if isinstance(body, dict) else {}
        cmd = {"kind": path.rsplit("/", 1)[-1], "place": body.get("place"), "cube": body.get("cube"), "room": body.get("room"),
               "token": self.headers.get("X-Job-Token"), "done": threading.Event(), "reply": None}
        app.cmds.put(cmd)
        if not cmd["done"].wait(3.0):
            return self.reply_json(503, {"ok": False, "message": "노드가 3 s 안에 답하지 않았다"})
        self.reply_json(200, cmd["reply"])


MJPEG_BOUNDARY = "goalwebframe"


def mjpeg_part(data):
    """MJPEG 한 장 (경계·머리·JPEG·줄바꿈)."""
    return (f"--{MJPEG_BOUNDARY}\r\nContent-Type: image/jpeg\r\nContent-Length: {len(data)}\r\n\r\n").encode() + data + b"\r\n"


def read_live(path, last):
    """live.jpg 가 last (mtime_ns, 크기) 와 다르면 (내용, 새 열쇠), 같거나 없으면 (None, last). 장면은 tmp 에 쓰고 이름만 바꾼다."""
    try:
        st = os.stat(path)
        key = (st.st_mtime_ns, st.st_size)
        if key == last:
            return None, last
        with open(path, "rb") as f:
            return f.read(), key
    except OSError:
        return None, last


class GoalWeb(Node):
    def __init__(self):
        super().__init__("goal_web")
        path = os.path.expanduser(self.declare_parameter("drive_goals", "").value)
        host = self.declare_parameter("host", "127.0.0.1").value
        port = int(self.declare_parameter("port", 8088).value)
        self.single_leg = bool(self.declare_parameter("single_leg", False).value)
        self.live_jpg = os.path.expanduser(self.declare_parameter("live_jpg", "").value)
        scn = os.path.expanduser(self.declare_parameter("deliver_scenario", "").value)
        job_dir = self.declare_parameter("job_dir", "").value or os.path.join("~/.ros/goal_web_jobs", time.strftime("%m%d_%H%M%S"))
        self.server, self.jobs, self.closing = None, None, False
        plan = None
        if os.path.isfile(path):
            with open(path) as f:
                plan = yaml.safe_load(f) or {}
        if not plan or plan.get("planner") != "freespace" or not plan.get("places") or plan.get("route_lanelet_id") is None:
            self.get_logger().info(f"목적지 지점이 없어 웹 페이지를 띄우지 않는다 (drive_goals {path})")
            return
        self.route_id = int(plan["route_lanelet_id"])
        self.names = [p["name"] for p in plan["places"]]
        self.xy = [(float(p["xy"][0]), float(p["xy"][1])) for p in plan["places"]]
        self.hd = [tuple(float(h) for h in p.get("headings", pg.CARDINALS)) for p in plan["places"]]  # 도착 방향 후보
        self.lanes = RoadLanes.load(os.path.dirname(path)) if self.single_leg else None  # 바깥 도로 우측통행 (12-06)
        self.spots = [[q] + (self.lane_twins(q) if self.lanes is not None else []) for q in self.xy]  # 지점에 있다고 볼 자리
        self.window = float(plan["place_window_m"])
        at = {n: i for i, n in enumerate(self.names)}
        self.weights = {(at[k["from"]], at[k["to"]]): float(k["length_m"]) for k in plan.get("place_links") or []}
        masks = os.path.join(os.path.dirname(path), "freespace_masks.npz")
        self.png, origin, res, size = map_png(masks) if os.path.isfile(masks) else (None, None, None, None)
        pairs = sorted({tuple(sorted(k)) for k in self.weights})
        if scn:
            try:
                self.jobs = Jobs(scn, port, job_dir)
                self.get_logger().info(f"웹 배달: 시나리오 {scn}, 방 {[self.jobs.place[r] for r in self.jobs.rooms]}, 일 기록 {self.jobs.out_dir}")
            except (OSError, ValueError, KeyError) as e:
                self.get_logger().error(f"웹 배달을 켜지 못했다 ({type(e).__name__} {e}). 이동만 받는다")
        self.map_info = json.dumps({"origin": origin, "res": res, "size": size, "window_m": self.window,
                                    "places": [{"name": n, "x": x, "y": y} for n, (x, y) in zip(self.names, self.xy)],
                                    "links": [list(p) for p in pairs], "live": bool(self.live_jpg),
                                    "deliver": self.jobs.info() if self.jobs else None}, ensure_ascii=False).encode()
        self.html = os.path.join(get_package_share_directory(PKG), "web", "goal_web.html")

        self.loc = self.mode = self.route = self.pose = self.still_since = None
        self.avail = False
        self.scenario = self.scenario_t = self.plan_pts = self.plan_stamp = self.plan_end_yaw = None
        self.completed = self.completed_rise = self.cant_find = self.last_sim = None
        self.mission = self.last = None
        self.cmds = queue.Queue()
        self.lock = threading.Lock()
        self.snap = b"{}"
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)  # drive_test 와 같은 QoS
        self.create_subscription(LocalizationInitializationState, "/api/localization/initialization_state",
                                 lambda m: setattr(self, "loc", m.state), latched)
        self.create_subscription(OperationModeState, "/api/operation_mode/state", self.on_mode, latched)
        self.create_subscription(RouteState, "/api/routing/state", lambda m: setattr(self, "route", m.state), latched)
        self.create_subscription(Odometry, "/localization/kinematic_state", self.on_kin, 10)
        self.create_subscription(Scenario, "/planning/scenario_planning/scenario", self.on_scenario, 10)
        self.create_subscription(PoseArray, f"{FS}/freespace_planner/debug/pose_array", self.on_plan, latched)
        self.create_subscription(Bool, f"{FS}/is_completed", self.on_completed, latched)
        self.create_subscription(Log, "/rosout", self.on_log, QoSProfile(depth=200))
        self.arm, self.arm_t = None, None  # 팔 상태 (장면 앱 /isaac/arm/status). 받은 적이 없으면 팔 없는 장면
        self.create_subscription(String, "/isaac/arm/status", self.on_arm, 10)
        self.cli = {k: self.create_client(t, n) for k, (t, n) in {
            "clear": (ClearRoute, "/api/routing/clear_route"), "set": (SetRoute, "/api/routing/set_route"),
            "auto": (ChangeOperationMode, "/api/operation_mode/change_to_autonomous"),
            "stop": (ChangeOperationMode, "/api/operation_mode/change_to_stop")}.items()}
        # sim 시간이 멈춰도 (Isaac 정지) 명령·상태를 다루게 벽시계로 돈다
        self.create_timer(TICK, self.on_tick, clock=Clock(clock_type=ClockType.STEADY_TIME))
        try:
            server = ThreadingHTTPServer((host, port), Handler)
        except OSError as e:
            self.get_logger().error(f"웹 서버를 {host}:{port} 에 띄우지 못했다 ({e}). 다른 프로그램이 그 포트를 쓰는지 본다")
            return
        server.daemon_threads = True
        server.app = self
        self.server = server
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.2}, daemon=True).start()
        shown = "localhost" if host in ("127.0.0.1", "0.0.0.0") else host
        self.get_logger().info(f"목적지 웹 페이지: http://{shown}:{port}/ (지점 {len(self.names)}, 링크 {len(self.weights)}, "
                               f"주소 {host})")
        if self.lanes is not None:
            road = [n for n, q in zip(self.names, self.spots) if len(q) > 1]
            self.get_logger().info(f"바깥 도로 우측통행: 도로 위 지점 {len(road)}곳 ({', '.join(road)}) 은 도착 방향 오른쪽 차로 가운데에 선다")

    # ---------------------------------------------------------------- 도로 위 지점 차로 자리 (12-06 우측통행)
    def lane_twins(self, q):
        """도로 위 지점 q 의 두 차로 자리 (바깥·안쪽 차로 가운데). 도로 밖이면 빈 목록."""
        _, _, t = self.lanes.frame([q])
        h = math.degrees(math.atan2(t[0, 1], t[0, 0]))
        return [p for p in (self.lanes.lane_target(q[0], q[1], h), self.lanes.lane_target(q[0], q[1], h + 180.0)) if p is not None]

    def leg_xy(self, i, yaw):
        """지점 i 에 yaw 로 설 자리. 차로 모드에서 도로 위 지점은 그 방향 오른쪽 차로 가운데 (차로와 60° 밖이면 지점 그대로)."""
        x, y = self.xy[i]
        p = self.lanes.lane_target(x, y, yaw) if self.lanes is not None else None
        return (x, y) if p is None else (round(p[0], 3), round(p[1], 3))

    def lane_legs(self, legs):
        return [(i, *self.leg_xy(i, yaw), yaw) for i, _, _, yaw in legs]

    def place_at(self, here):
        """로봇이 서 있는 지점 번호 (AT_PLACE 안, 없으면 None). 차로 모드에서 도로 위 지점은 두 차로 자리도 그 지점이다."""
        pts = [(i, q) for i, qs in enumerate(self.spots) for q in qs]
        k = pg.at_place([q for _, q in pts], here, AT_PLACE)
        return None if k is None else pts[k][0]

    # ---------------------------------------------------------------- HTTP 스레드가 부르는 것 (rclpy 를 부르지 않는다)
    def page(self):
        with open(self.html, "rb") as f:  # 매번 읽는다 (symlink-install 이면 고친 페이지가 바로 보인다)
            return f.read()

    def snapshot(self):
        with self.lock:
            return self.snap

    def close(self):
        self.closing = True  # /live.mjpg 스트림을 끝낸다
        if self.jobs is not None and self.jobs.kill("goal_web 종료"):
            self.get_logger().warn("goal_web 종료로 도는 배달 일을 끝냈다")
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()

    # ---------------------------------------------------------------- 구독
    def on_arm(self, m):
        try:
            self.arm = json.loads(m.data).get("state")
        except ValueError:
            return
        self.arm_t = time.monotonic()

    def arm_check(self):
        """팔이 바쁘거나 받던 팔 상태가 끊겼으면 거절 이유. 받은 적이 없으면 (팔 없는 장면) None."""
        if self.arm_t is None:
            return None
        if time.monotonic() - self.arm_t > ARM_STALE:
            return "팔 상태 (/isaac/arm/status) 가 끊겼다. 장면 앱을 본다"
        if arm_state.busy(self.arm):
            return f"팔이 일하는 중이다 ({self.arm}). 끝난 뒤 다시 누른다"
        return None

    def on_mode(self, m):
        self.mode, self.avail = m.mode, m.is_autonomous_mode_available

    def on_kin(self, m):
        p, q, t = m.pose.pose.position, m.pose.pose.orientation, m.twist.twist
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        v = math.hypot(t.linear.x, t.linear.y)
        self.pose = (p.x, p.y, yaw, v)
        if v < STILL and abs(t.angular.z) < STILL:
            self.still_since = self.still_since or time.monotonic()
        else:
            self.still_since = None

    def on_scenario(self, m):
        self.scenario, self.scenario_t = m.current_scenario, self.sim_now()

    def on_plan(self, m):
        self.plan_stamp = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        self.plan_pts = [(p.position.x, p.position.y) for p in m.poses]
        q = m.poses[-1].orientation if m.poses else None  # 끝 자세 yaw [deg]. omni 는 경로 접선, freespace·yaw_first 는 goal yaw
        self.plan_end_yaw = None if q is None else math.degrees(
            math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z)))

    def on_completed(self, m):
        if m.data and self.completed is False:  # 올라가는 순간만 (앞 구간에 남은 True 는 거른다)
            self.completed_rise = time.monotonic()
        self.completed = m.data

    def on_log(self, m):
        if m.msg.startswith("Can't find goal") and any(p in m.name for p in FS_PLANNERS):
            self.cant_find = (time.monotonic(), m.msg)

    # ---------------------------------------------------------------- 벽시계 타이머
    def sim_now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_tick(self):
        t = self.sim_now()
        if self.mission is not None and self.last_sim is not None and t < self.last_sim - REWIND:
            self.finish("failed", "sim 시간이 되감겼다 (Isaac 재시작). Autoware 도 다시 켠다")
        self.last_sim = t
        while True:
            try:
                cmd = self.cmds.get_nowait()
            except queue.Empty:
                break
            try:
                cmd["reply"] = self.on_command(cmd)
            except Exception as e:  # 노드가 죽으면 페이지가 멈추므로, 알리고 임무를 끝낸 뒤 계속 받는다
                cmd["reply"] = {"ok": False, "message": f"goal_web 내부 오류: {type(e).__name__} {e}"}
                self.internal_error(e)
            cmd["done"].set()
        if self.mission is not None:
            try:
                self.step()
            except Exception as e:
                self.internal_error(e)
        if self.jobs is not None and self.jobs.poll():
            last = self.jobs.last
            msg = f"웹 배달 일 {last['n']} 끝: {last['label']} {last['message']}"
            if last["ok"]:  # rclpy 로거는 한 호출 자리에서 심각도를 바꾸면 ValueError (finish 와 같은 까닭)
                self.get_logger().info(msg)
            else:
                self.get_logger().warn(msg)
        self.make_snapshot()

    def internal_error(self, e):
        """예상 못 한 예외. traceback 을 남기고, 임무 중이면 로봇을 세우고 임무를 끝낸다."""
        self.get_logger().error(f"goal_web 내부 오류 (임무를 끝낸다):\n{traceback.format_exc()}")
        if self.mission is not None:
            self.cli["stop"].call_async(ChangeOperationMode.Request())
            m, self.mission = self.mission, None
            self.last = {"result": "failed", "message": f"goal_web 내부 오류: {type(e).__name__} {e}",
                         "dest": self.names[m["dest"]], "from": m["from"], "legs_done": m["k"], "legs": len(m["legs"])}

    def not_ready(self):
        if self.loc != LocalizationInitializationState.INITIALIZED:
            return "측위가 아직 초기화되지 않았다 (Autoware 준비 중)"
        if self.pose is None:
            return "로봇 자세 (/localization/kinematic_state) 를 아직 못 받았다"
        if self.mode is None or self.route is None:
            return "AD API 상태를 아직 못 받았다"
        if not all(c.service_is_ready() for c in self.cli.values()):
            return "AD API 서비스가 아직 없다"
        return None

    def job_running(self, cmd):
        """사람이 보낸 요청인데 배달 일이 돌고 있으면 그 일 (일 자신의 요청은 X-Job-Token 이 맞다)."""
        j = self.jobs.job if self.jobs is not None else None
        return j if j is not None and cmd.get("token") != self.jobs.token else None

    def deliver_block(self):
        """배달·다시 채우기를 지금 받을 수 없는 이유 (주행·팔·준비). 받을 수 있으면 None."""
        if self.mission is not None or self.mode == AUTO:
            return "이동 중이다. 도착하거나 멈춘 뒤 누른다"
        why = self.not_ready()
        if why:
            return why
        if self.arm_t is None:
            return "팔 상태 (/isaac/arm/status) 가 없다. 배달 장면 앱 (deliver_scene) 인지 본다"
        if time.monotonic() - self.arm_t > ARM_STALE:
            return "팔 상태 (/isaac/arm/status) 가 끊겼다. 장면 앱을 본다"
        if self.arm == "FAULT":
            return "팔이 FAULT 다. 장면을 다시 띄워야 한다 (stop_web.sh 뒤 run_web.sh)"
        if self.arm != "STOWED":
            return f"팔이 {self.arm} 이다. 접힌 (STOWED) 뒤 누른다"
        return None

    def on_job(self, cmd):
        if self.jobs is None:
            return {"ok": False, "message": "배달 시나리오 없이 띄웠다 (런치 인자 goal_web_deliver_scenario)"}
        kind = "refill" if cmd["kind"] == "refill" else "deliver"
        cube = cmd.get("cube")
        cube = int(cube) if isinstance(cube, (int, float)) or (isinstance(cube, str) and cube.isdigit()) else None
        why = self.jobs.why_not(kind, cube, cmd.get("room")) or self.deliver_block()
        if why:
            return {"ok": False, "message": why}
        msg = self.jobs.start(kind, cube, cmd.get("room"))
        self.get_logger().info(f"웹 배달 일: {msg}")
        return {"ok": True, "message": msg}

    def on_command(self, cmd):  # 이름 handle 은 rclpy Node 의 노드 핸들 속성이라 쓰지 않는다
        if cmd["kind"] == "stop":
            msg = "멈추기를 보냈다"
            j = self.job_running(cmd)
            if j is not None:
                self.jobs.kill("멈춤 (멈추기 버튼)")
                msg += f". 배달 일 ({self.jobs.label(j)}) 을 끝냈다 (팔 동작은 끝까지 간다)"
                self.get_logger().warn(f"멈추기로 배달 일 {j['n']} 을 끝냈다")
            if self.mission is not None:
                self.finish("stopped", "멈춤 (멈추기 버튼)")
            self.cli["stop"].call_async(ChangeOperationMode.Request())
            return {"ok": True, "message": msg}
        if cmd["kind"] in ("deliver", "refill"):
            return self.on_job(cmd)
        j = self.job_running(cmd)
        if j is not None:
            return {"ok": False, "message": f"배달 일 ({self.jobs.label(j)}) 이 도는 중이다. 멈추기를 누르면 일을 끝낸다"}
        name = cmd["place"]
        if name not in self.names:
            return {"ok": False, "message": f"모르는 지점 '{name}'"}
        why = self.not_ready() or self.arm_check()
        if why:
            return {"ok": False, "message": why}
        if self.mission is not None or self.mode == AUTO:
            return {"ok": False, "message": "주행 중이다. 멈추기를 누른 뒤 다시 누른다"}
        dst, here = self.names.index(name), (self.pose[0], self.pose[1])
        k = self.place_at(here)
        if k == dst:
            return {"ok": False, "message": f"이미 {name} 에 있다"}
        if k is not None:
            starts, start_xy = {k: 0.0}, None
        else:
            starts, start_xy = pg.virtual_starts(self.xy, here, self.window), here
            if not starts:
                return {"ok": False, "message": f"로봇에서 {self.window:.1f} m 창 안에 지점이 없다. "
                                                "RViz 2D Goal Pose 로 지점 가까이 옮긴 뒤 다시 누른다"}
        r = pg.plan_route(self.weights, starts, dst)
        if r is None:
            return {"ok": False, "message": f"{name} 까지 이어진 링크가 없다"}
        cost, path = r
        legs = self.lane_legs(pg.legs_for(self.xy, path, start_xy, self.hd))
        src = "지금 자리" if k is None else self.names[k]
        graph = " → ".join([src] + [self.names[i] for i, _, _, _ in legs])
        _, gx, gy, gyaw = legs[-1]
        if (gx, gy) != self.xy[dst]:
            self.get_logger().info(f"{name} 은 도로 위라 도착 방향 {gyaw:.0f}° 오른쪽 차로 자리 ({gx:.2f}, {gy:.2f}) 에 선다")
        fallback = None
        if self.single_leg and len(legs) > 1:  # 같은 도착 yaw 로 바로 간다
            legs, fallback = [legs[-1]], legs
        self.mission = {"dest": dst, "from": src, "legs": legs, "k": 0, "t_set_sim": None, "fallback": fallback}
        self.enter("wait_stop")
        if fallback:
            self.get_logger().info(f"임무 {src} → {name} (한 구간, 실패하면 지점 그래프 {len(fallback)}구간 약 {cost:.0f} m: {graph})")
        else:
            self.get_logger().info(f"임무 {src} → {name} ({len(legs)}구간, 약 {cost:.0f} m): {graph}")
        return {"ok": True, "message": f"{name}{ro(name)} 출발한다 ({len(legs)}구간)"}

    # ---------------------------------------------------------------- 임무 상태기계 (drive_test.run_leg 와 같은 순서)
    def enter(self, phase):
        m = self.mission
        m.update(phase=phase, t0=time.monotonic(), fut=None)
        if phase == "engage":
            m.update(tries=0, next_try=0.0, sent_ok_at=None, last_err=None)

    def step(self):
        m, now = self.mission, time.monotonic()
        el, ph = now - m["t0"], m["phase"]
        if ph == "wait_stop":
            if self.mode == AUTO:
                return self.fail("앞 구간 뒤 15 s 안에 STOP 으로 안 바뀜") if el > 15.0 else None
            if self.still_since is None or now - self.still_since < 1.0:
                return self.fail("30 s 안에 정지하지 않음") if el > 30.0 else None
            if self.route != RouteState.UNSET:
                self.enter("clear")
                m["fut"] = self.cli["clear"].call_async(ClearRoute.Request())
                return None
            return self.send_set()
        if ph == "clear":
            if self.route == RouteState.UNSET:
                return self.send_set()
            return self.fail("clear_route 뒤 10 s 안에 UNSET 안 됨") if el > 10.0 else None
        if ph == "set":
            f = m["fut"]
            if f is not None and f.done():
                res, m["fut"] = f.result(), None
                if res is None or not res.status.success:
                    return self.fail(f"route 거절: {res.status.message if res else '응답 없음'}")
                m["set_ok"] = True
            if m["set_ok"] and self.route == RouteState.SET:
                return self.enter("plan")
            return self.fail("set_route 뒤 20 s 안에 SET 안 됨") if el > 20.0 else None
        if ph == "plan":
            if self.cant_find is not None and self.cant_find[0] >= m["t_set_wall"]:
                return self.fail(f"계획 실패: {self.cant_find[1]}")
            if not (self.scenario == "Parking" and self.scenario_t is not None
                    and self.scenario_t >= m["t_set_sim"] + FS_SCENARIO_SETTLE):
                return self.fail(f"시나리오 {self.scenario} (SET 뒤 {FS_SCENARIO_WAIT:.0f} s 안에 Parking 아님)") \
                    if el > FS_SCENARIO_WAIT else None
            if self.plan_reaches_goal():
                return self.enter("wait_stop" if self.face_approach() else "engage")
            return self.fail(f"{FS_PLAN_WAIT:.0f} s 안에 계획 경로를 못 받음") if el > FS_PLAN_WAIT else None
        if ph == "engage":
            return self.step_engage(m, now, el)
        if ph == "drive":
            if self.route == RouteState.ARRIVED:
                return self.arrived()
            if self.mode != AUTO:
                m["out_since"] = m["out_since"] or now
                if now - m["out_since"] > OUT_OF_AUTO:
                    return self.finish("stopped", "멈춤 (도착 전에 AUTONOMOUS 를 벗어남: RViz STOP 또는 MRM)")
            else:
                m["out_since"] = None
            cr = self.completed_rise
            if cr is not None and cr > m["t_engage"] and now - cr > FS_STOPPED_OUTSIDE:
                return self.fail(f"도착 판정 밖 정지 (is_completed 뒤 {FS_STOPPED_OUTSIDE:.0f} s 안에 ARRIVED 없음)")
            return self.fail(f"{LEG_TIMEOUT:.0f} s 안에 도착 못 함") if el > LEG_TIMEOUT else None
        return None

    def step_engage(self, m, now, el):
        if self.mode == AUTO:
            m.update(t_engage=now, out_since=None)
            return self.enter("drive")
        if el < 1.0:  # route 를 바꾸면 autonomous 가능 여부가 잠깐 바뀔 수 있다 (drive_test 와 같다)
            return None
        f = m["fut"]
        if f is not None:
            if not f.done():
                return None
            res, m["fut"] = f.result(), None
            if res is not None and res.status.success:
                m["sent_ok_at"] = now
                return None
            m["tries"] += 1
            m["last_err"] = res.status.message if res else "응답 없음"
            if m["tries"] >= 10:  # 0.5 s 간격으로 5 s 까지 (drive_test 와 같다)
                return self.fail(f"engage 거절: {m['last_err']}")
            m["next_try"] = now + 0.5
            return None
        if m["sent_ok_at"] is not None:
            return self.fail("engage 뒤 5 s 안에 AUTONOMOUS 안 됨") if now - m["sent_ok_at"] > 5.0 else None
        if not self.avail:
            return self.fail("60 s 안에 autonomous 가능 상태가 안 됨 (진단 확인)") if el > 61.0 else None
        if now >= m["next_try"]:
            m["fut"] = self.cli["auto"].call_async(ChangeOperationMode.Request())
        return None

    def send_set(self):
        m = self.mission
        _, x, y, yaw = m["legs"][m["k"]]
        req = SetRoute.Request()  # drive_test Freespace.route_request·freespace_goal_bridge 와 같은 요청
        req.header.frame_id = "map"
        req.option.allow_goal_modification = False
        req.goal.position.x, req.goal.position.y = float(x), float(y)
        req.goal.orientation.z, req.goal.orientation.w = math.sin(math.radians(yaw) / 2.0), math.cos(math.radians(yaw) / 2.0)
        req.segments = [RouteSegment(preferred=RoutePrimitive(id=self.route_id, type="lane"), alternatives=[])]
        self.enter("set")
        m.update(t_set_sim=self.sim_now(), t_set_wall=time.monotonic(), set_ok=False)
        m["fut"] = self.cli["set"].call_async(req)

    def plan_reaches_goal(self):
        """SET 뒤에 계획한 경로 (stamp) 의 끝점이 이 구간 goal 에서 FS_GOAL_TOL 안인가 (drive_test Freespace.on_plan 과 같다)."""
        m = self.mission
        if not self.plan_pts or self.plan_stamp is None or self.plan_stamp < m["t_set_sim"] - FS_PLAN_STAMP_SLACK:
            return False
        _, gx, gy, _ = m["legs"][m["k"]]
        return math.hypot(self.plan_pts[-1][0] - gx, self.plan_pts[-1][1] - gy) <= FS_GOAL_TOL

    def face_approach(self):
        """계획 끝 접선에서 이 구간 도착 yaw 까지 끝 회전이 END_TURN_MAX_DEG 를 넘으면 도착 yaw 를 들어온 방향으로 바꾼다
        (구간마다 한 번). 바꿨으면 True 다 (route 를 다시 정한다)."""
        m = self.mission
        i, x, y, yaw = m["legs"][m["k"]]
        new = pg.approach_yaw(yaw, self.plan_end_yaw, self.hd[i], END_TURN_MAX_DEG)
        if new is None:
            return False
        turn = pg.wrap_deg(yaw - self.plan_end_yaw)
        if m.get("yaw_reset_k") == m["k"]:  # 한 구간에 한 번만 바꾼다 (다시 짠 계획 끝 방향이 또 달라도 되풀이하지 않는다)
            self.get_logger().warn(f"구간 {m['k'] + 1}/{len(m['legs'])} 도착 방향을 바꾼 뒤에도 끝 회전 {turn:+.1f}° 가 "
                                   f"{END_TURN_MAX_DEG:.0f}° 를 넘는다 (계획 끝 접선 {self.plan_end_yaw:.1f}°). 그대로 간다")
            return False
        nx, ny = (x, y) if self.lanes is None else self.leg_xy(i, new)  # 도로 위 지점은 새 방향의 차로 자리로 (12-06)
        m["legs"][m["k"]], m["yaw_reset_k"] = (i, nx, ny, new), m["k"]
        moved = f", 차로 자리 ({x:.2f}, {y:.2f}) → ({nx:.2f}, {ny:.2f})" if (nx, ny) != (x, y) else ""
        self.get_logger().info(f"구간 {m['k'] + 1}/{len(m['legs'])} 도착 방향 {yaw:.1f}° → {new:.1f}° (계획 끝 접선 "
                               f"{self.plan_end_yaw:.1f}°, 끝 회전 {turn:+.1f}° 가 {END_TURN_MAX_DEG:.0f}° 를 넘음{moved}). "
                               "경로를 다시 정한다")
        return True

    def arrived(self):
        m = self.mission
        i = m["legs"][m["k"]][0]
        self.get_logger().info(f"구간 {m['k'] + 1}/{len(m['legs'])} 도착: {self.names[i]}")
        m["k"] += 1
        if m["k"] >= len(m["legs"]):
            return self.finish("done", f"도착: {self.names[m['dest']]}")
        return self.enter("wait_stop")

    def fail(self, why):
        m = self.mission
        if m.get("fallback") and m["phase"] in ("set", "plan") and m["k"] == 0:  # 한 구간이 안 되면 지점 그래프로 한 번
            self.get_logger().warn(f"한 구간 실패 ({why}). 지점 그래프 {len(m['fallback'])}구간으로 다시 간다")
            m.update(legs=m["fallback"], fallback=None, single_failed=why, yaw_reset_k=None)  # 첫 그래프 구간도 도착 방향을 본다
            return self.enter("wait_stop")
        if self.mode == AUTO:  # 실패한 채 자율 주행으로 남지 않게 세운다
            self.cli["stop"].call_async(ChangeOperationMode.Request())
        k = self.mission["k"]
        return self.finish("failed", f"구간 {k + 1}/{len(self.mission['legs'])} 실패: {why}")

    def finish(self, result, msg):
        m = self.mission
        self.last = {"result": result, "message": msg, "dest": self.names[m["dest"]], "from": m["from"],
                     "legs_done": m["k"], "legs": len(m["legs"])}
        # rclpy 로거는 한 호출 자리에서 심각도를 바꾸면 ValueError 를 낸다 (11-06 W4 에서 멈추기 때 노드가 죽음). 자리를 나눈다
        if result == "done":
            self.get_logger().info(f"임무 끝 ({result}): {msg}")
        else:
            self.get_logger().warn(f"임무 끝 ({result}): {msg}")
        self.mission = None

    def make_snapshot(self):
        why, m = self.not_ready(), self.mission
        s = {"ready": why is None, "why": why, "loc": LOC.get(self.loc), "mode": MODE.get(self.mode), "route": ROUTE.get(self.route),
             "robot": None, "mission": None, "last": self.last, "plan": None, "arm": self.arm,
             "t_sim": round(self.sim_now(), 3)}  # 앱 화면 녹화 (app_rec) 를 sim 시각으로 맞춘다 (12-05 검증 영상). 페이지는 쓰지 않음
        if self.pose is not None:
            x, y, yaw, v = self.pose
            s["robot"] = {"x": round(x, 3), "y": round(y, 3), "yaw": round(math.degrees(yaw), 1), "v": round(v, 2)}
        if m is not None:
            s["mission"] = {"dest": self.names[m["dest"]], "from": m["from"], "k": m["k"], "phase": PHASE[m["phase"]],
                            "legs": [{"name": self.names[i], "x": x, "y": y, "yaw": yaw} for i, x, y, yaw in m["legs"]]}
            if (self.plan_pts and self.plan_stamp is not None and m["t_set_sim"] is not None
                    and self.plan_stamp >= m["t_set_sim"] - FS_PLAN_STAMP_SLACK):
                step = max(1, len(self.plan_pts) // PLAN_POINTS)
                s["plan"] = [[round(x, 2), round(y, 2)] for x, y in self.plan_pts[::step] + [self.plan_pts[-1]]]
        if self.live_jpg:
            try:
                s["live"] = time.time() - os.stat(self.live_jpg).st_mtime < LIVE_FRESH
            except OSError:
                s["live"] = False
        if self.jobs is not None:
            s["deliver"] = dict(self.jobs.state(), block=(self.jobs.why_not("refill") or self.deliver_block()))
        data = json.dumps(s, ensure_ascii=False).encode()
        with self.lock:
            self.snap = data


def main():
    # freespace_goal_bridge 와 같다. rclpy 가 SIGINT 를 가로채면 context 가 먼저 닫히므로 직접 받는다
    signal.signal(signal.SIGINT, signal.default_int_handler)
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = GoalWeb()
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.05)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        # 터미널 Ctrl-C 는 launch 와 노드에 함께 가고 launch 가 SIGINT 를 한 번 더 보낸다. 정리 중 두 번째 SIGINT 로 끊기지 않게 한다
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        node.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
