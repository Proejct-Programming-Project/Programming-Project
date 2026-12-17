# CARLA manual_control 처럼 Isaac Sim 에서 맵을 불러오고 로봇(차량)을 소환해 키보드로 직접 운전하는 스크립트
"""Isaac Sim 수동 조종 (CARLA manual_control.py 대응).

실행 (Isaac Sim 설치 폴더의 python.sh 사용, ROS 불필요):
    ~/Jazzy/Isaac/IsaacSim_6.1.0/python.sh manual_control.py --map hospital --vehicle ridgeback_franka

키 (Isaac 창을 클릭해 포커스를 준 뒤):
    W / S, ↑ / ↓      전진 / 후진
    A / D, ← / →      왼쪽 / 오른쪽 옆 이동 (전방향)
    Q / E, Z / X      왼쪽 / 오른쪽 제자리 회전
    SPACE             누르는 동안 정지
    R                 소환 위치로 되돌리기
    + / -             속도 배율 올리기 / 내리기
    C                 메인 화면: 따라가는 카메라 ↔ 자유 카메라 (마우스로 맵 둘러보기)
                      자유 카메라에서는 W·A·S·D·Q·E 를 카메라 이동에 양보하고 방향키·Z/X 로만 운전한다
                      (마우스 오른쪽 버튼 + WASD 비행, Alt + 왼쪽 드래그 회전, 휠 확대)
    M                 맵 전체 지도 창 (위에서 내려다보기, 빨간 점 = 로봇) 보이기 / 숨기기
    H                 도움말 출력

녹화 (--record DIR): 위에서 따라가는 카메라 (천장 잘라냄) 와 뒤 3인칭 카메라를 나란히 JPEG 로, frames.csv 에 sim 시각·자세.
    headless 에서도 된다. tour_video.py 가 방 이름표·배달 자막을 얹어 mp4 로 만든다.

팔 (--arm-pose): 기본 stow 는 팔을 베이스 위로 뒤로 접어 Autoware 차량 외형 안에 둔다. usd 는 USD 기본 자세(앞으로 1.08 m).

ROS 2 연동 (--ros2, Jazzy 를 source 한 터미널에서 실행. Isaac 내장 ROS 2 브리지 사용):
    발행  /clock, /isaac/odom (정답 pose·몸체 속도, frame odom → base_link), /tf (odom → base_link, --no-tf 면 끔)
    수신  /isaac/cmd_vel (geometry_msgs/Twist, 몸체 vx·vy·ωz). --cmd-timeout 동안 안 오면 정지, 키보드 운전 키가 우선
          /isaac/teleport (geometry_msgs/Pose, world 좌표) 받으면 그 위치로 옮긴다
    Autoware 와 함께 쓸 때는 --no-tf 를 붙인다 (map → base_link TF 는 autoware_isaac_interface 가 낸다)
    --lidar 면 Ouster OS1-32 (RTX LiDAR) 를 베이스 앞쪽 위에 달아 /isaac/points (PointCloud2 x y z intensity timestamp,
          frame lidar_link) 와
          /tf_static (base_link → lidar_link) 를 낸다. GUI 에서는 Isaac 화면에 초록 점으로 그린다
"""
import argparse
import math
import os
import time

import scene_base as sb

parser = argparse.ArgumentParser(description="Isaac Sim 수동 조종 (CARLA manual_control 대응)")
sb.add_scene_args(parser)
parser.add_argument("--selftest", action="store_true", help="키 입력을 흉내 내 이동량을 출력하고 종료")
parser.add_argument("--capture-dir", default=None, help="selftest 끝에 메인 화면·지도 창을 PNG 로 저장할 폴더")
parser.add_argument("--record", default=None, metavar="DIR",
                    help="배달 영상 프레임을 남길 폴더 (위에서 따라가는 카메라 + 뒤 3인칭, frames.csv). tour_video.py 로 mp4 를 만든다")
parser.add_argument("--record-every", type=int, default=6, help="--record 프레임 간격 [스텝] (6 = sim 10 fps)")
args, _ = parser.parse_known_args()
if args.lidar and not args.ros2:
    parser.error("--lidar 는 --ros2 와 함께 쓴다 (점군을 ROS 2 로 낸다)")

simulation_app = sb.create_app(args)

import carb  # noqa: E402

DT = sb.DT
scene = sb.Scene(simulation_app, args, dt=DT)
ros = scene.ros

scene.reset_to_spawn()
for _ in range(30):
    scene.step(0.0, 0.0, 0.0)
scene.arm_report()

teleop = sb.KeyboardTeleop(args, help_text=__doc__)
rec = sb.TourRecorder(scene, args.record, args.record_every) if args.record else None
if not args.headless:
    teleop.overview_window = scene.setup_overview()
x0, y0, th0 = scene.base_pose()
print(f"[manual_control] map={args.map} vehicle={args.vehicle} spawn=({x0:.2f}, {y0:.2f}, {math.degrees(th0):.0f}deg)", flush=True)

if args.selftest:
    # 이벤트 처리 확인: 누름 → 문자 입력(str) → 뗌 순서로 넣어도 예외 없이 눌린 키가 비어야 한다
    from types import SimpleNamespace

    kbd = carb.input.KeyboardEventType
    for ev_type, ev_input in ((kbd.KEY_PRESS, SimpleNamespace(name="W")), (kbd.CHAR, "w"),
                              (kbd.KEY_RELEASE, SimpleNamespace(name="W"))):
        teleop._on_event(SimpleNamespace(type=ev_type, input=ev_input))
    print(f"SELFTEST events press/char/release ok, pressed_after={sorted(teleop.pressed)}", flush=True)
    # 자유 카메라 모드: W 는 무시(카메라용), ↑ 는 운전
    teleop.follow = False
    teleop.pressed = {"W"}
    free_w = teleop.command()
    teleop.pressed = {"UP"}
    free_up = teleop.command()
    teleop.follow, teleop.pressed = True, set()
    print(f"SELFTEST free camera: W -> {free_w[0]:+.2f} m/s, UP -> {free_up[0]:+.2f} m/s", flush=True)
    # 키 입력 흉내: (키, 누르는 시간 [s]) 순서대로 누르고 매번 이동량을 출력한다
    for key, dur in (("W", 2.0), ("A", 2.0), ("Q", 2.0), ("SPACE", 1.0), ("R", 0.5)):
        teleop.pressed = {key}
        if key == "R":
            teleop.reset_requested = True
        before = scene.base_pose()
        for _ in range(int(dur / DT)):
            if teleop.reset_requested:
                scene.reset_to_spawn()
                teleop.reset_requested = False
            scene.step(*teleop.command())
            if teleop.follow and not args.headless:
                scene.follow_camera()
        after = scene.base_pose()
        teleop.pressed = set()
        print(f"SELFTEST key={key:5s} {dur:.1f}s  dx={after[0] - before[0]:+.3f} dy={after[1] - before[1]:+.3f} "
              f"dyaw={math.degrees(after[2] - before[2]):+.1f}deg  pose=({after[0]:.3f}, {after[1]:.3f}, "
              f"{math.degrees(after[2]):.1f}deg)", flush=True)
    print(f"SELFTEST keyboard_subscribed={teleop._sub is not None}", flush=True)
    print(f"SELFTEST arm 관절 오차 (운전·R 뒤) = {scene.arm_error():.5f} rad", flush=True)
    if scene.marker_op is not None:
        m, p = scene.marker_op.Get(), scene.base_pose()
        print(f"SELFTEST marker=({m[0]:.3f}, {m[1]:.3f}) robot=({p[0]:.3f}, {p[1]:.3f})", flush=True)
    if args.capture_dir and teleop.overview_window is not None:
        from omni.kit.viewport.utility import capture_viewport_to_file, get_viewport_from_window_name

        os.makedirs(args.capture_dir, exist_ok=True)
        for _ in range(60):  # 렌더가 따라오도록 몇 프레임 진행
            scene.step(0.0, 0.0, 0.0)
            scene.follow_camera()
        for win_name, fname in ((sb.MAIN_VIEWPORT, "main_view.png"), ("Map Overview", "map_overview.png")):
            capture_viewport_to_file(get_viewport_from_window_name(win_name), os.path.join(args.capture_dir, fname))
        for _ in range(30):  # 캡처가 디스크에 쓰일 시간
            simulation_app.update()
        print(f"SELFTEST captured to {args.capture_dir}", flush=True)
else:
    print(__doc__, flush=True)
    hud_t = 0.0
    next_wall = time.perf_counter()
    while simulation_app.is_running():
        if teleop.reset_requested:
            scene.reset_to_spawn()
            teleop.reset_requested = False
        tp = ros.teleport_request() if ros is not None else None
        if tp is not None:
            scene.teleport(*tp)
            print(f"[ros2] teleport → ({tp[0]:+.2f}, {tp[1]:+.2f}, {math.degrees(tp[2]):+.1f}deg)", flush=True)
        cmd, src = teleop.command(), "key"
        if not any(cmd) and "SPACE" not in teleop.pressed:  # 키보드로 운전하지 않을 때만 ROS 명령을 쓴다
            ros_cmd = ros.command() if ros is not None else None
            cmd, src = (ros_cmd, "ros") if ros_cmd is not None else ((0.0, 0.0, 0.0), "-")
        scene.step(*cmd)
        if rec is not None:
            rec.step()
        if teleop.follow:
            scene.follow_camera()
        x, y, th = scene.base_pose()
        hud_t += DT
        if hud_t >= 0.5:
            hud_t = 0.0
            arm = f" arm_err={scene.arm_error():.5f}" if scene.arm_idx is not None else ""  # 주행 중 팔이 접힌 채인지
            print(f"[hud] pose=({x:+.2f}, {y:+.2f}, {math.degrees(th):+6.1f}deg) "
                  f"cmd=({cmd[0]:+.2f}, {cmd[1]:+.2f}, {cmd[2]:+.2f}) src={src} scale={teleop.scale:.2f}{arm}", flush=True)
        # 실시간 맞추기: 한 스텝(DT) 에 벽시계 DT 를 쓴다. 느릴 때는 밀린 만큼 몰아서 돌지 않는다
        next_wall += DT
        delay = next_wall - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        else:
            next_wall = time.perf_counter()

if rec is not None:
    rec.close()
scene.close()
