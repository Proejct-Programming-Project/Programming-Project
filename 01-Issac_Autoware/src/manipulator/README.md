# src/manipulator — Isaac Sim 모바일 매니퓰레이터 코드

Issac_Autoware 저장소가 추적하는 우리 코드다. 공식 Autoware 소스(`src/core`, `src/universe`, `src/launcher` …)는 `repositories/autoware.repos` 로 받는다.

| 폴더 | 내용 |
|---|---|
| `isaac_scenes/manual_control.py` | Isaac 장면 앱. 맵·로봇 소환, 키보드 운전, 지도 창, ROS 2 브리지 (`--ros2`) |
| `isaac_scenes/pick_scene.py` | '가서 집기' 장면 앱. 탁자·큐브·마스트 카메라, 팔 상태기계·정책 (`scene_base.py` 공용, `pick/` 은 Kit 없이 시험하는 모듈) |
| `autoware_isaac_interface/` | Isaac ↔ Autoware 변환 노드와 런치 (simple_planning_simulator 대체) |
| `ridgeback_franka_launch/` | Autoware 차량 모델 `ridgeback_franka` (vehicle_info, footprint) |
| `scripts/run_web.sh`·`stop_web.sh` | 서버 웹 데모. 화면 없는 서버에서 Isaac 배달 장면 + Autoware 를 띄우고, 노트북 브라우저 (SSH 터널) 로 Isaac 화면을 보며 이동·배달을 시킨다. 설치·사용법은 [docs/server_web_demo.md](docs/server_web_demo.md) |
| `patches/` | 공식 autoware_launch 수정분 (e2e_simulator 의 `simulator_type:=isaac` 선택지, freespace_planner 를 끄는 parking.launch.xml 인자 `launch_freespace_planner` — `yaw_first:=true` 가 쓴다, goal 앞 경로 다시 잇기 반경 `refine_goal_search_radius_range` 7.5 → 2.0 m, MPC 조향 지연 모델 `input_delay`·`vehicle_model_steer_tau` 0.24·0.27 → 0.03·0.05 s, 경로 평활 허용 폭 `clearance_for_smooth` 0.1 → 0.05 m, PID 정지 상태 복귀 거리 `drive_state_offset_stop_dist` 1.0 → 0.3 m — goal 앞 순간 정지점에 STOPPING 이 고착되지 않게, 속도 평활 재표본의 먼 구간 점 간격 `sparse_min_interval_distance` 4.0 → 1.0 m — A* 좌회전 시작에 걸린 4 m 간격 점이 validator 곡률 문턱 1.0 을 넘는 봉우리를 만들지 않게, 공간 제약 지도용 freespace A* `turning_steps` 1 → 6·`use_back` 끔·`replan_when_obstacle_found` 끔·`waypoints_velocity` 5 → 3 km/h·goal 앞 지그재그와 최대 조향 원호를 줄이는 `smoothness_weight` 0.5 → 8·`curve_weight` 0.5 → 1.0·`max_turning_ratio` 0.5 → 0.35·goal 에 반듯이 서도록 goal 에서 거꾸로 찾는 `search_method` backward·`near_goal_distance` 3 → 5 m 와 그에 맞춰 로봇 출발 쪽 창을 좁힌 `angle_goal_range` 6 → 3°·`lateral_goal_range` 0.5 → 0.2 m, costmap `grid_resolution` 0.3 → 0.2 m·`use_wayarea` 끔 — parking_lot 이 없는 차선 지도에서는 쓰이지 않는다) |

## 처음 한 번 (Autoware 소스를 새로 받은 뒤에도)

```bash
cd ~/Jazzy/Autoware/autoware
src/manipulator/patches/apply_patches.sh
colcon build --symlink-install --packages-select autoware_launch autoware_isaac_interface ridgeback_franka_description ridgeback_franka_launch
```

`apply_patches.sh` 가 적용에 실패하면 옛 패치만 적용된 트리다 (패치가 늘면 통째로 되돌리기 검사가 안 맞는다).
`git -C src/launcher/autoware_launch stash push --include-untracked` 로 옛 수정분을 치운 뒤 다시 돌린다.

## Isaac + Autoware 실행 (터미널 2개, Isaac 을 먼저)

```bash
# 터미널 1: Isaac (테스트 복도 좌표, Autoware 와 쓸 때는 --no-tf)
cd ~/Jazzy/Autoware/autoware/src/manipulator/isaac_scenes
~/Jazzy/Isaac/IsaacSim_6.1.0/python.sh manual_control.py --map empty --spawn 2 -0.75 0 --ros2 --no-tf

# 터미널 2: Autoware
ros2 launch autoware_launch e2e_simulator.launch.xml simulator_type:=isaac map_path:=$HOME/Jazzy/Autoware/maps/holonomic_test
```

RViz 에서 `2D Goal Pose` 로 목표를 찍고 `AUTO` 를 누르면 Isaac 로봇이 간다. Isaac 창에서 SPACE 를 누르면 그 자리에서 멈춘다.
자동 측정은 `ros2 run autoware_isaac_interface drive_test --goal 18 -0.75 0` 이다 (도착·횡·헤딩 오차, 결과는 `~/Jazzy/Isaac/logs/isaac_autoware/`).
Isaac 을 다시 켜면 시뮬레이션 시간이 0 으로 돌아가므로 Autoware 도 다시 켠다.

## 병원 고리 주행

병원 가운데를 도는 한 방향 차선 (반시계, 88 m, 폭 1.3 m, 3 km/h) 을 Autoware 로 달린다. 지도는 `~/Jazzy/Autoware/maps/hospital_lidar/` 다.
PCD 는 Isaac LiDAR 로 딴 것 (`capture_pcd`) 이고, 차선 (`lanelet2_map.osm`) 은 설계 YAML (`autoware_isaac_interface/config/lanelet/hospital_center_loop.yaml`) 로
`ros2 run autoware_isaac_interface make_lanelet_map` 이 만든 것이다 (자체 검증 25 항목, 미리보기 `lanelet2_preview.png`).

```bash
# 터미널 1: Isaac (병원, 출발점 (0, 0, 0°), 팔은 기본으로 접힘)
cd ~/Jazzy/Autoware/autoware/src/manipulator/isaac_scenes
~/Jazzy/Isaac/IsaacSim_6.1.0/python.sh manual_control.py --map hospital --spawn 0 0 0 --ros2 --no-tf

# 터미널 2: Autoware
ros2 launch autoware_launch e2e_simulator.launch.xml simulator_type:=isaac map_path:=$HOME/Jazzy/Autoware/maps/hospital_lidar
```

- RViz `2D Goal Pose` 로 차선 위에서 차선 방향으로 목표를 찍고 `AUTO` 를 누른다. 목표는 직선 차선 가운데가 좋다 (로봇 몸 전체가 차선 안이어야 받는다).
  한 방향 차선이라 같은 차선 안 뒤쪽 목표는 받지 않는다.
- 주행 중에는 새 목표를 찍지 않는다. 도착 (ARRIVED) 하면 Autoware 가 스스로 멈추고, 그다음 목표를 받는다.
- 인식이 꺼져 있어 Autoware 는 벽·사람을 보지 않는다. 차선이 곧 안전 여유다 (차선 안에서 로봇–장애물 최소 0.58 m).
- 팔을 예전처럼 앞으로 뻗으려면 `--arm-pose usd` 를 붙인다. Autoware 외형을 넘으니 주행에는 쓰지 않는다.
- 자동 한 바퀴 측정은 `ros2 run autoware_isaac_interface drive_test --goals-file ~/Jazzy/Autoware/maps/hospital_lidar/drive_goals.yaml` 이다
  (출발 → G2 → G3 → G4 → G5 → G6 → G1). 결과는 `~/Jazzy/Isaac/logs/isaac_autoware/<시각>/` 의 trajectory·legs·events csv, summary.json, preview.png 다.
  2026-10-20 결과 (매번 새로 띄워 3회): 6 구간 모두 도착, 도착 거리 최대 0.136 m, 헤딩 최대 2.65°, 지도 횡 오차 최대 0.115 m,
  직선 횡 RMS 구간 최대 0.042 m, 장애물 간격 하한 0.475 m, 비상정지·validator 곡률 무효·경로 거절 0, 팔 관절 오차 1e-5 rad (한 바퀴 91.8 m, 134.5 s).
  2026-10-23 (속도 평활 재표본 간격 1.0 m 뒤, 매번 새로 띄워 3회): 모두 10/10, 도착 거리 최대 0.140 m, 헤딩 최대 2.57°, 지도 횡 오차 최대 0.115 m,
  직선 횡 RMS 0.042 m, 간격 하한 0.475 m, 비상정지 0.

## 공간 제약 지도 직접 주행 (NDT 측위, RViz 목표)

병원 복도·홀 안 아무 데나 RViz 로 목표를 찍으면 Autoware freespace 계획기 (hybrid A*) 가 경로를 만들고, 측위는 Isaac LiDAR 와 NDT 가 맡는다.
지도는 `~/Jazzy/Autoware/maps/hospital_freespace/` 다. 복도·홀을 덮는 parking_lot 직사각형 295개와 건물 밖 더미 차선 하나로 되어 있고, 측위 지도는 `hospital_lidar_vis_x4` 를 가리킨다.
설계 YAML `autoware_isaac_interface/config/freespace/hospital_freespace.yaml` 로 `ros2 run autoware_isaac_interface make_freespace_map` 이 만든다.

```bash
# 터미널 1: Isaac (병원, 출발점 (0, 0, 0°), LiDAR 켬)
cd ~/Jazzy/Autoware/autoware/src/manipulator/isaac_scenes
~/Jazzy/Isaac/IsaacSim_6.1.0/python.sh manual_control.py --map hospital --spawn 0 0 0 --ros2 --no-tf --lidar

# 터미널 2: Autoware (NDT 측위)
ros2 launch autoware_launch e2e_simulator.launch.xml simulator_type:=isaac localization_mode:=ndt map_path:=$HOME/Jazzy/Autoware/maps/hospital_freespace
```

1. 측위는 스스로 초기화된다 (출발 자세로 NDT 정합, 몇 초). RViz 에서 로봇이 지도 점군 위 제자리에 보이면 된다.
2. `2D Goal Pose` 로 복도·홀 안에 목표를 찍는다. 로봇 몸 (0.96 × 0.79 m) 이 벽에 닿지 않는 자리여야 한다.
   Autoware 의 기본 경로 (routing_adaptor → 차선 route) 는 이 지도에서 대개 거절된다 (목표 검사, 더미 차선 20 m 검색).
   그러면 `freespace_goal_bridge` 가 1.5 s 뒤 같은 목표로 route 를 대신 정한다 (터미널 2 로그 `set_route 성공`).
3. Parking 경로가 보이면 OperationMode 패널의 `AUTO` 를 누른다. 도착 (ARRIVED) 하면 스스로 멈추고 STOP 으로 돌아간다. 그다음 목표를 찍으면 된다.

- 주행 중에는 새 목표를 찍지 않는다 (다리가 경고하고 버린다). 바꾸려면 `STOP` 을 누르고 멈춘 뒤 찍는다.
- 목표 바로 앞 (3 m 안) 에 큰 회전이 있으면 도착 헤딩이 몇 도 틀어질 수 있다. 목표 앞에 곧은 길이 있는 자리가 좋다.
- `2D Pose Estimate` 를 찍으면 Isaac 로봇이 그 자리·방향으로 옮겨지고, 옮긴 자리의 새 스캔으로 측위가 다시 맞춰진다 (STOP 으로 멈춘 상태에서만, 7 s 안팎).
  주행 (AUTONOMOUS) 중에 찍으면 Isaac 로봇은 그대로이고, Autoware 가 찍은 자세로 측위를 다시 초기화해 비상정지가 걸린다.
  측위가 크게 어긋났을 때 (RViz 로봇이 벽과 겹침) 도 Isaac 창에서 본 로봇 자리를 찍으면 된다. 끄려면 Autoware 런치에 `pose_estimate_teleport:=false` 를 붙인다.
- Isaac 창 키보드 조종, 특히 옆 이동과 빠른 제자리 회전은 NDT 측위를 잃게 한다 (EKF 가 옆 이동을 모른다). 키보드로 움직였으면 `2D Pose Estimate` 로 로봇 자리를 다시 찍는다.
- 인식이 꺼져 있어 사람·새 장애물을 보지 않는다. Isaac 창에서 SPACE 를 누르면 그 자리에서 멈춘다.
- Isaac 을 다시 켜면 Autoware 도 다시 켠다 (시뮬레이션 시간이 0 으로 돌아간다).
- 2026-10-23 확인 (RViz 와 같은 목표 토픽·AUTO 서비스, Isaac headless, 출발점에서 차례로 3곳). G2 (8.05, 5.13, 90°) 0.052 m·0.33°, 서쪽 홀 (−24.69, 10.4, 180°) 0.052 m·0.03°,
  출발점 복귀 0.055 m·4.96° (목표 앞 S자 회전) 에 도착했고, 세 목표 모두 다리가 route 를 정했으며 주행 중 비상정지는 0 이었다.

## NDT 측위 모드 (`localization_mode:=ndt`)

측위를 Isaac 정답 대신 Autoware 표준 NDT + gyro_odometer + EKF 가 맡는다. 기본 `truth` (정답 측위) 는 그대로다.
점군은 Isaac `/isaac/points` → `lidar_converter` (점마다 시각을 단 PointXYZIRCAEDT) → `isaac_sensor_kit` (자기 몸 crop → 왜곡 보정 `distortion_corrector`) → NDT 로 간다.
측위 진단 (NDT·EKF·error_monitor) 은 dummy 가 아니라 실제 노드가 내고 autonomous 조건에 들어간다.

- Isaac 은 `--lidar` 를 붙여 띄운다. 초기화는 isaac_interface 가 출발 자세로 스스로 한다 (정합 오차 1~2 mm).
- 측위 지도는 `hospital_lidar_vis_x4` 다. `ros2 run autoware_isaac_interface make_loc_map --recipe final` (설계 `config/locmap/hospital_locmap.yaml`) 이
  원 LiDAR 지도에서 주행 영역이 실제로 보는 면만 남기고 4배로 복제한 것이다 (끝벽 뒷면 같은 정지 편향을 줄인다). `hospital_freespace` 의 `pointcloud_map.pcd` 가 이 지도를 가리킨다.
- 실내 값은 `autoware_isaac_interface/config/localization` 에 있고 값마다 `{OVERRIDE: 근거}` 를 달았다.
  resolution 1.0, step_size 0.02 (×4 지도에서 생기는 2주기 진동 처방), required_distance 6.0 m, NVTL 임계 1.265, voxel 0.5 m, random 3000 점, EKF pose_smoothing_steps 7 이다.
  왜곡 보정 `lidar_deskew` 는 기본으로 켠다.
- 한계. NVTL 1.265 는 횡·yaw 큰 오류는 거르지만 복도 방향 미끄러짐은 거르지 못한다. 먼 벽을 보는 정차점 (G5) 에는 종 편향이 0.7~2.5 cm 남는다 (재생 0.7~1.5 cm, 폐루프 1.8~2.5 cm, 거리 배율로 의심).
  잡음 0 인 sim 이라 결과는 하한값이다.

## 공간 제약 지도 자동 측정과 결과

`ros2 run autoware_isaac_interface drive_test --goals-file ~/Jazzy/Autoware/maps/hospital_freespace/drive_goals.yaml` 이 출발 → G2 → G3 → G4 → G5 → G6 → G1 을
더미 차선 route 로 차례로 주고 B5′ 키 (계획 경로 기준 횡 오차, 정차 분해) 를 낸다. NDT 모드면 측위 오차, 정차 순간 e_loc (정답 − 추정), 좁은 통로 횡 오차도 낸다.

- B5′ (2026-10-22 확정). 구간마다 도착 ≤ 0.30 m·5°, 계획 경로 횡 최대 ≤ 0.15 m, 출발 3 m 뒤 계획 직선 RMS ≤ 0.05 m, 간격 하한 ≥ 0.10 m,
  MRM·validator 무효·route 거절·재계획 0, 궤적 공백 ≤ 0.5 s, 팔 관절 오차 ≤ 1e-3 rad 다.
- NDT 측위 기준 (2026-10-23 승인). 회마다 정차 e_loc p95 가 G5 포함 종 2.0·횡 0.5 cm·yaw 0.10°, G5 제외 종 1.5·횡 1.0 cm·yaw 0.10° 안이고,
  좁은 통로 (G6→G1) EKF 횡 p99 ≤ 1.0 cm 다. 근거는 재생 4회의 최댓값 + 회차 간 변동이다.

| 2026-10-23, 매번 새로 띄운 한 바퀴 | 도착 최대 | 계획 횡 최대 (출발 3 m 뒤) | 3 m 뒤 직선 RMS | 간격 하한 | 정차 e_loc p95 G5 포함 종·횡 | 통로 횡 p99 |
|---|---|---|---|---|---|---|
| 정답 측위 3회 (B5′ 3/3) | 0.137 m·0.53° | 0.111 (0.058) m | 0.017 m | 0.363 m | — | — |
| NDT 측위 3회 (B5′·측위 기준 3/3) | 0.069 m·0.37° | 0.102 (0.059) m | 0.019 m | 0.365 m | 19.6·3.7 mm | 3.0 mm |

- NDT 3회의 측위 상태. 초기 정합 1.4~2.1 mm, NDT 수렴 100%, 반복 최대 6, 처리 p99 3.4 ms, 측위 진단 사건 0, 이동 중 횡 오차 p95 5.3~5.9 mm 다.
- 주행 중 NDT 끄기 시험. 직선 0.82 m/s 에서 NDT 를 끄면 0.1 s 뒤 비상정지가 걸리고 1.3 s 뒤 선다 (기준 1.5 s·3 s).
- 같은 날 NDT 한 바퀴 1회 (기준 판정 전 점검) 는 G5 종 편향이 +24.8 mm 라 G5 포함 종 p95 가 2.10 cm 로 기준을 넘었다. G5 포함 종 기준은 여유가 얇다 (위 3회 16.4~19.6 mm).

## Nav2 제어기 (`controller:=nav2`)

공간 제약 지도 (parking) 에서 따라가기를 Nav2 Rotation Shim + Regulated Pure Pursuit (RPP) 로 바꾸는 선택지다.
기본은 지금처럼 MPC+PID (`controller:=mpc_pid`) 다. nav2 에서는 계획도 기본이 방향 없는 최단 경로 (`planner:=omni`, 아래 절, 2026-12-02 부터) 다.
아래 2026-10-23 표는 그 전 기본 (`planner:=freespace`, Autoware freespace_planner) 의 결과다.

```bash
# 처음 한 번: Nav2 최소 묶음 (Jazzy apt, 쓰는 것은 controller·lifecycle_manager·Shim·RPP)
sudo apt install ros-jazzy-nav2-controller ros-jazzy-nav2-lifecycle-manager ros-jazzy-nav2-regulated-pure-pursuit-controller \
  ros-jazzy-nav2-rotation-shim-controller ros-jazzy-nav2-mppi-controller ros-jazzy-nav2-graceful-controller \
  ros-jazzy-nav2-dwb-controller ros-jazzy-nav2-velocity-smoother ros-jazzy-nav2-collision-monitor

# 터미널 2: Autoware ('공간 제약 지도 직접 주행' 명령에 controller:=nav2 를 붙인다. 정답 측위면 localization_mode 를 뺀다)
ros2 launch autoware_launch e2e_simulator.launch.xml simulator_type:=isaac localization_mode:=ndt controller:=nav2 map_path:=$HOME/Jazzy/Autoware/maps/hospital_freespace
```

- 흐름. parking 궤적 (`planner:=freespace` 면 freespace_planner hybrid A*, 기본 omni 면 omni_planner) → `nav2_path_bridge` (원호 0.05 m 보간, FollowPath) → `/nav2/controller_server`
  (설정 `autoware_isaac_interface/config/nav2/controller.param.yaml`) → `/nav2/cmd_vel` → `isaac_interface` (command_mode nav2) → Isaac.
  MPC+PID 는 그림자로 돌며 Autoware 운행 모드·진단에 쓰인다 (그 명령으로 몰지 않는다). RViz 목표·AUTO 는 지금과 같다.
- 안전. isaac_interface 가 Autoware 상태를 보고 Nav2 명령을 통과시킬지 정한다. AUTONOMOUS·MRM 정상·pause 아님·gate 비상 아님이고
  Autoware 와 Nav2 명령이 모두 0.2 s 안에 와 있을 때만 통과하고, 아니면 곡률을 지키며 선다 (비상 2.5, MRM 편안한 정지 1.0, 그 밖 1.5 m/s²).
  속도는 Autoware 궤적 속도 (로봇 0.5 m 앞, 끝 근처는 남은 거리의 절반 앞) 와 0.85 m/s 를 넘지 않는다. 지금 출처는 `/isaac/cmd_source` 다.
- 끝에서는 Nav2 가 goal 0.05 m·2° 까지 들어가 맞춘다 (goal checker). engage 하면 Autoware 출발 절차로 1 s 남짓 서 있다가
  (gate pause, 출처 `pause`) 출발한다.
- 한계. 계획이 Autoware A* 그대로라 유턴은 크게 돌고, 막다른 곳에서는 길을 못 찾는다 (아래 'yaw 먼저' 로 푼다). 차선 지도에서는 쓰지 않는다.
  기동 때 Nav2 costmap 이 'inflation radius 0.3 < inscribed 0.406' ERROR 를 한 번 낸다 (RPP 충돌 검사는 치명 칸만 봐서 영향 없음).
- 측정. `drive_test` 는 nav2 실행이면 명령 출처 (순서 포함)·Nav2 명령 수와 공백·FollowPath 결과·|ωz|·선가속·출발과 끝 제자리 회전을 더 낸다
  (summary `controller = nav2`).

| 2026-10-23, 매번 새로 띄운 한 바퀴 | 도착 최대 | 계획 횡 최대 (출발 3 m 뒤) | 3 m 뒤 직선 RMS | 간격 하한 | 정차 e_loc p95 G5 포함 종·횡 | 통로 횡 p99 | 한 바퀴 |
|---|---|---|---|---|---|---|---|
| Nav2 정답 측위 3회 | 0.044 m·0.49° | 0.050 (0.020) m | 0.004 m | 0.345 m | — | — | 136.6~137.8 s |
| Nav2 NDT 측위 3회 (측위 기준 3/3) | 0.063 m·0.80° | 0.069 (0.016) m | 0.008 m | 0.286 m | 16.7·3.2 mm | 3.7 mm | 136.3~136.9 s |

- 위 MPC+PID 표와 견주면 도착이 0.137 → 0.044 m (정답), 직선 RMS 가 0.017 → 0.004 m 로 줄었다. 18구간 모두 FollowPath 가 성공했고 비상정지는 0 이다.
  같은 날 MPC+PID 회귀 한 바퀴는 140.7 s 였다. NDT 의 G5 제외 종 p95 는 1.46~1.49 cm 로 기준 1.5 cm 에 여유가 얇다.
- 직접 주행 (RViz 와 같은 목표·AUTO, NDT). G2 0.053 m·0.52°, 서쪽 홀 0.049 m·0.64°, 출발점 복귀 0.052 m·1.47° (MPC+PID 4.96°), 주행 중 비상정지 0.
- 안전 시험 (정답, 48 m 구간). STOP 0.70 s 안 정지, controller_server 를 멈추면 (SIGSTOP) 마지막 명령 0.23 s 뒤 감속해 1 s 안 정지,
  비활성화 0.77 s 안 정지, 주행 중 NDT 끄기는 0.22 s 뒤 비상정지·0.6 s 뒤 정지 (MPC+PID 1.3 s).

### 최고속도·제어기 실험 인자 (`drive_speed`·`wz_inplace`·`wz_drive`·`nav2_controller`, 2026-12-09)

`controller:=nav2` 에서 직진·회전 상한과 Nav2 주 제어기를 바꾸는 실험 인자다. 기본 (-1, rpp) 은 지금 값 그대로다 (0.83 m/s, 제자리 0.5·주행 0.7 rad/s, Shim + RPP).

```bash
# 터미널 2: Autoware ('Nav2 제어기' 명령 끝에 붙인다. 아래는 12-09 에 확인한 L2. MPPI 비교 팔은 nav2_controller:=mppi 를 더 붙인다)
ros2 launch autoware_launch e2e_simulator.launch.xml simulator_type:=isaac controller:=nav2 map_path:=$HOME/Jazzy/Autoware/maps/hospital_site_deliver \
  drive_speed:=1.4 wz_inplace:=0.84 wz_drive:=1.18
```

| 인자 | 기본 | 바뀌는 곳 |
|---|---|---|
| `drive_speed` [m/s] | -1 (0.83) | omni·yaw_first 궤적 속도, RPP `desired_linear_vel`·MPPI `vx_max`, 중재기 직진 상한 (+0.02) |
| `wz_inplace` [rad/s] | -1 (0.5) | Shim·RPP `rotate_to_heading_angular_vel`, 중재기 제자리 상한 |
| `wz_drive` [rad/s] | -1 (0.7) | 중재기 주행 ωz 상한, MPPI `wz_max` |
| `nav2_controller` | rpp | `mppi` 면 `config/nav2/controller_mppi.param.yaml` (Shim + Nav2 MPPI, local costmap 10×10 m) |

- 가감속 (직진 1.0, 감속 1.5·비상 2.5 m/s², 회전 1.0/2.0 rad/s²) 과 goal checker (0.05 m·2°) 는 바꾸지 않는다.
- 측정. drive_test 는 `cmd.csv` (명령 출처, Nav2 명령, 중재기 명령, 궤적 목표 속도) 를 더 남긴다. 그림은
  `autoware_isaac_interface/tools/drive_plots.py --run 이름 <drive 폴더> … --out <폴더>` 로 그린다 (위에서 본 경로, 속도·ωz, 횡오차, 도착 오차, 시간 몫,
  속도 대 곡률. ROS 환경이면 지도 배경). 바구니 주행 탐침은 `deliver_scene.py --mode probe --probe basket_drive --drive-v 1.4 --drive-wz 1.18` 처럼 단계 속도를 준다.

12-09 sweep (배달 지도 G1–G11, 정답 측위, 한 판씩). L0 = 기본, L1 = 1.1 m/s·0.66·0.93 rad/s, L2 = 1.4 m/s·0.84·1.18 rad/s (회전 상한은 속도에 비례).

| 판 | 11구간 시간 | 도착 최대 | 계획 대비 횡 p95·max | 판정 (도착 0.05 m·2.5°, 횡 max 0.10·p95 0.05 m, 안전·벽 여유) |
|---|---|---|---|---|
| RPP L0 | 406.3 s | 4.4 cm·2.11° | 0.45·2.41 cm | ✅ |
| RPP L1 | 319.3 s | 4.3 cm·1.93° | 0.36·2.38 cm | ✅ |
| RPP L2 | 263.6 s | 4.3 cm·1.82° | 0.29·2.37 cm | ✅ |
| MPPI L0 | 414.8 s | 25.5 cm | 5.99·25.51 cm | ❌ |
| MPPI L1 | 333.5 s | 45.0 cm | 9.31·44.95 cm | ❌ |
| MPPI L2 | 288.9 s | 66.9 cm·21.6° | 13.57·66.87 cm | ❌ |

- MPPI (Nav2 1.3.13 기본 비평 가중치) 는 주행 중 남는 횡 편차를 다 줄이지 못하고, 경로 끝이 지평 (2.8 s) 안에 들어오면 경로 비평 항목이 꺼지거나
  끝점으로 몰려 옆으로 비낀 채 선다. 단계가 오를수록 나빠져서 쓰지 않는다.
- 고른 RPP L2 의 확인 (모두 통과).
  - NDT G1–G11. 11/11, 최대 6.49 cm·2.01°, MRM 0, 271.6 s (12-06 L0 NDT 413.7 s).
  - 배달 전체 seed 1. 3/3, 놓기 최대 2.27 cm, 안전 사건 0, sim 521.9 s (기준선 648.2 s). 줄어든 것은 주행 구간뿐이다 (−36.6%).
  - 바구니 3개 실은 채 1.4 m/s 즉시 정지·1.18 rad/s 회전 10회. 30/30 칸 안.
- 벽 여유 판정은 RPP L0 실측 (G8→G9 모퉁이 0.576 m) − 5 cm = 0.526 m 다 (사용자 결정). 12-06 우측통행 뒤 이 모퉁이는 경로가 벽에 가깝게 붙는다.
- 기본값은 아직 L0 다. 올릴지는 사용자 결정이다. 기록은 `~/Jazzy/Isaac/logs/ctrl1209/` 와 context-notes 2026-12-09 절이다.

## 방향 없는 최단 경로 (`controller:=nav2`, 기본 `planner:=omni`)

Ridgeback 은 제자리에서 돈다. 그래서 차처럼 방향을 지키며 길을 찾지 않고, 지도 전체에서 방향 없이 가장 짧은 길을 짠 뒤
출발 때 그 길 방향으로 제자리 회전하고, 도착해서 목표 방향으로 제자리 회전한다 (사용자 설계, 2026-12-02).
목적지 웹 페이지·배달 임무는 끝 회전이 15° 를 넘으면 들어온 방향으로 선다 (사용자 결정, 2026-12-05, 아래 도착 방향).
바깥 순환로에서는 우측통행 차로를 따라간다 (사용자 결정, 2026-12-06, 아래 바깥 도로 우측통행).
`controller:=nav2` 면 기본으로 켜진다. 옛 계획 (Autoware freespace_planner, 지점 그래프) 은 `planner:=freespace` 다.

```bash
# 터미널 2: Autoware (nav2 면 planner 를 안 적어도 omni. 옛 계획은 planner:=freespace)
ros2 launch autoware_launch e2e_simulator.launch.xml simulator_type:=isaac controller:=nav2 map_path:=$HOME/Jazzy/Autoware/maps/hospital_site_deliver
```

- 흐름. `omni_planner` 가 freespace_planner 자리 (같은 토픽) 에서 계획한다. lanelet2 지도의 parking_lot 직사각형 전체를 0.2 m 격자로 한 번
  그리고 (70 m costmap 창 제한 없음), 벽에서 0.82 m (외형 외접원 0.62 m + 0.2 m) 떨어진 8-이웃 최단 경로를 줄 당기기로 곧게 편 뒤
  꺾이는 곳을 반지름 1.2 m 원호로 둥글린다 (좁으면 1.12 m 까지 줄임, 곡률 ≤ 0.89, planning_validator 1.0 안). 계획은 0.05–0.24 s 다.
- 방향. 궤적 yaw 는 길의 접선이다. 출발은 Rotation Shim 이 제자리에서 맞추고, 끝은 `nav2_path_bridge` 가 마지막 자세 yaw 를 route goal yaw 로
  바꿔 RPP 가 제자리에서 돈다.
- 목적지 웹 페이지 (`goal_web`) 와 배달 임무는 목적지까지 한 구간으로 간다 (지점마다 서지 않는다). 한 구간 route·계획이 안 되면
  지점 그래프 구간으로 한 번 되돌린다.
- 도착 방향 = 들어온 방향 (2026-12-05). 구간 도착 yaw 는 먼저 지점 그래프 마지막 구간의 방향이다. goal_web 은 계획을 받으면 계획 끝 접선에서
  그 yaw 까지의 끝 회전을 재고, 15° (`goal_web.END_TURN_MAX_DEG`) 를 넘으면 도착 yaw 를 접선 (접선에서 15° 안인 지점 방향 후보가 있으면
  그 값) 으로 바꿔 그 자리에서 route 를 한 번 다시 정한다 (로그 `구간 1/1 도착 방향 0.0° → 134.1° ...`). omni 계획은 goal yaw 를 쓰지 않아
  같은 길이 나온다. 배달 도킹 방향은 장면 앱이 따로 맞춘다. 12-02 지점 462쌍 가운데 273쌍 (59%) 이 들어온 방향으로 선다
  (예. 약국 → 입원실 A 는 0° 대신 134.1°, 입원실 C → B 는 45.9°).
  12-05 확인 판 (배달 1곳 약국 → 입원실 A, 판정 기준은 결과 전에 고정) 에서 도착 방향이 0.0° → 134.1° 로 한 번 바뀌었고, 다시 짠 계획은 처음과
  같았다 (89.92 m). 끝 회전 0.0°, 도착 0.0437 m · −0.24°, 놓기 1/1 (1.34 cm), MRM 0 이고, 재설정 비용은 sim 약 0.6 s 다. 고치기 전 같은 판은
  134.2° 회전 중 109.2° 를 남기고 도착하지 못했다.
- 오프라인 지표. `ros2 run autoware_isaac_interface path_metrics --map <지도 폴더> --out <폴더>` 가 지점 모든 쌍의 길이·2D 최단 대비·벽 거리·곡률·
  계획 시간과 대표 4쌍 그림 (옛·새 경로) 을 낸다.
- 바깥 도로 우측통행 (2026-12-06). 지도 폴더에 `road_lanes.yaml` 이 있으면 `omni_planner` 가 바깥 순환로를 차로대로 달린다. 지금은 부지 지도
  셋 (`hospital_site_freespace`·`hospital_site_rooms`·`hospital_site_deliver`) 에 있다. 사용자 결정은 "omni 에 차로 규칙" (Autoware lanelet
  차선 주행 대신) 과 "유턴은 어디서든, 벌점 10 m" 다.
  - 차로. 바깥 차로 (가운데선에서 1.75 m 바깥) 는 반시계, 안쪽 차로는 시계 방향이다 (북쪽 변이면 북쪽 차로가 서행, 남쪽 차로가 동행).
    도로 위에서는 차로 가운데 (0.5 m 마디) 를 따라간다.
  - 광장 출입은 승하차 구간 (x 184–210) 에서만 된다 (다른 둘레는 연석·인도가 막는다). 바깥 차로와는 45° 로 합류·분기하고 (우회전),
    안쪽 차로와는 바깥 차로를 수직으로 가로지른다 (좌회전).
  - 유턴은 곧은 구간 어디서든 (차로 마디 701 개 가운데 510 개) 같은 자리의 두 차로를 수직으로 잇는다. 가운데선을 건널 때마다 (유턴·좌회전)
    10 m 를 더해, 고리를 도는 길이 그보다 길 때만 건넌다.
  - 목적지 웹 페이지·배달 임무는 도로 위 지점 다섯 곳 (출발점·승하차장·도로 북쪽·북서·서쪽) 의 구간 목표를 도착 방향의 오른쪽 차로 가운데로
    옮긴다 (예. 도로 북쪽에 동쪽으로 오면 (170, 26.5) 대신 (170, 23.0)). 도착 yaw 가 차로와 60° 넘게 다르면 (승하차장에 남쪽으로) 옮기지 않는다.
    두 차로 자리 모두 그 지점으로 본다.
  - RViz 2D Goal Pose 로 도로 위를 찍을 때는 그 자리 차로의 진행 방향으로 찍는다. 계획은 목표 점이 있는 차로 (가운데선 바깥쪽이면 바깥 차로)
    의 방향으로 들어오고 goal yaw 를 쓰지 않아서, 반대로 찍으면 끝 회전이 커져 아래 한계 (약 25°) 에 걸린다.
  - 차로 파일은 설계 YAML 의 `road_lanes` (make_site 도로와 같은 고리) 로 `make_freespace_map --spec <설계> --lanes-only` 가 쓴다 (지도는 다시
    만들지 않고 `road_lanes_preview.png` 도 같이 쓴다). 차로 마디가 벽에 0.82 m 보다 가깝거나 광장 연결이 없으면 (지도와 어긋난 파일)
    omni_planner 가 오류를 내고 끝난다. 파일을 빼면 예전처럼 방향 없는 omni 로 돈다.
  - `path_metrics` 는 차로 파일이 있으면 지점 쌍 차로 판정 L1–L4 (`lane_pairs.csv`) 와 대표 도로 4쌍 그림 (`lanes.png`, 옛 빨강 점선·새 파랑)
    도 낸다.
- 한계.
  - 지도에 축 나란한 parking_lot 직사각형이 있어야 한다. 차선 지도·기운 parking_lot 지도 (holonomic_test) 에서는 omni_planner 가 한 줄 오류를
    내고 끝난다 (그때는 `planner:=freespace`).
  - 끝 제자리 회전은 약 25° 까지만 돈다. Autoware 멈춤 판정 (`VehicleStopChecker`) 은 선속도만 봐서, 회전을 시작하고 1 s 뒤 AD API
    일시정지 (`stop_check_duration` 1.0), 도착 판정 (`arrival_check_angle_deg` 45°·멈춤 1 s, ARRIVED 뒤 다리가 FollowPath 를 취소), omni
    완료가 회전을 끊는다. 실측으로 21.6–25.0° 회전은 끝까지 돌았고 (12-02 drive_test C1·C2, 헤딩 ≤ 2.05°), 45.9° 회전은 19.7–21.2° 를
    남겼다 (12-03 D5 배달). 앞 판 이 README 의 "로봇은 끝까지 돈다" 는 25° 이하에서만 맞았다. goal_web 임무는 위 도착 방향 규칙으로 끝 회전을
    15° 안에 둔다.
  - goal_web 을 거치지 않는 목표 (RViz 2D Goal Pose 등) 에는 이 규칙이 없다. 끝 회전이 약 25° 를 넘으면 남은 만큼 방향 오차가 남고, 남은 각이
    45° 를 넘으면 (끝 회전 약 70° 이상) 도착 판정 밖에 서서 ARRIVED 가 나지 않는다 (12-05 S0c 약국 → 입원실 A, 134.2° 회전 중 109.2° 남음).
    끝까지 돌게 하려면 중재기 pause·다리·완료 판정을 같이 고쳐야 해서 이번에는 하지 않았다.
  - `yaw_first:=true` 를 주면 planner 와 상관없이 yaw 먼저 계획이 된다.

| 2026-12-02 (판정 기준은 결과 전에 고정) | 옛 (freespace) | 새 (omni) |
|---|---|---|
| 지점 462쌍 오프라인 (hospital_site_deliver) | 옛/새 길이 중앙값 1.46 배·최대 8.35 배, 평균 3.73 구간 | 2D 최단 대비 중앙값 1.007·최대 1.033, 벽 ≥ 1.08 m, 곡률 ≤ 0.77, 계획 ≤ 0.24 s |
| 약국 → 입원실 A | 5구간 177.8 m | 1구간 89.9 m (2D 최단 89.2 m) |
| drive_test G1–G11 (정답 측위) | 11/11, 0.0452 m·2.05°, 313.5 m, sim 426.9 s | 11/11, 0.0451 m·1.78°, 291.4 m (= 2D 최단), sim 415.0 s, MRM 0 |
| drive_test G1–G11 (NDT 측위, 12-03) | 11/11, 0.0777 m·1.78°, 313.5 m, sim 425.4 s, 횡 p95 2.0 cm | 11/11, 0.0898 m·2.05°, 291.3 m, sim 411.4 s, MRM 0, 횡 p95 3.8 cm |
| 바구니 배달 3곳 (deliver_basket_v4) | 11-29 3/3, 12구간, 주행 374 m, sim 839 s | 3/3, 4구간, 주행 253 m, sim 652 s (−22%), 놓기 ≤ 2.3 cm, MRM 0 |

- 배달 입원실 C → B 는 36.2 m 고리가 21.1 m 가 됐고, 약국 → 입원실 C 는 6구간 263 s 가 1구간 159 s 가 됐다.
- NDT 측위에서는 제자리 회전이 많아 측위 횡 오차가 freespace 보다 크고, 끝 회전을 한 구간의 도착 거리가 0.5–1.6 cm 늘었다.
- 12-02 배달 판 6번 가운데 4번이 싣기 시작에서 실패한 것은 경로 계획과 무관했다. 장면 앱이 바구니 경로 계획 (순수 파이썬, 후보마다 약 2.5–3 s)
  을 주 스레드에서 도는 동안 sim·상태 발행이 멈추고, 임무가 명령 확인을 10 s 만 기다렸기 때문이다. 확인 대기를 60 s 로 늘렸고
  (`deliver_mission.ARM_ACK_TIMEOUT`), 고친 뒤 배달 3/3·놓기 ≤ 2.0 cm·MRM 0 이었다. 계획 시간은 장면 로그 `[arm] 계획` 줄에 찍힌다
  (`~/Jazzy/Isaac/context-notes.md` 2026-12-03 D 절).

| 2026-12-06 우측통행 (판정 기준은 결과 전에 고정) | 옛 (차로 없는 omni) | 새 (차로 모드) |
|---|---|---|
| 지점 쌍 오프라인 (배달 지도 27 점 713 쌍, 부지 지도 15 점 221 쌍) | 도로 쌍 가운데 역주행·띠 밖이 배달 289/435, 부지 133/195 | 모두 성공·계획 ≤ 0.21 s (L1), 차로 위반 0 (L2), L3·L4 미달 (아래) |
| 도로 쌍 길이 (새/옛) | | 중앙값 1.04 배 (배달)·1.07 배 (부지), 최대 14.9 배 (아래) |
| 가운데선 건넘 0/1/2 번인 도로 쌍 (배달) | 172/220/43 | 127/220/88 |
| drive_test G10 → G11 | 북서 모서리에서 가운데선을 넘음 (12-05, d −1.75..+2.08, 오른쪽 차로 22%) | 건넘 0, d −1.78..−1.74 |
| 폐루프 R3 (NDT, drive_test + 앱 4구간) | | drive_test 11/11 · 최대 0.0845 m · 1.86° · MRM 0, 앱 4/4 ≤ 0.0634 m · 1.25° · MRM 0 |
| R3 에서 차로를 따라 움직인 도로 표본 | | 10,972 개 모두 오른쪽 차로, 모두 몸이 가운데선 안 넘음 (\|d\| ≥ 0.62 m) |

- 앱 네 구간 (G11 도로 서쪽 남향에서 시작) 은 계획대로 움직였다. 약국은 그 자리 유턴 뒤 안쪽 차로로 북행하다 승하차 구간에서 좌회전했고,
  도로 서쪽은 우회전 합류 뒤 바깥 차로로 갔다. 출발점은 유턴 뒤 안쪽 차로 자리 (228, 23.0) 에 동쪽을 보고 섰고, 도로 북서는 유턴 뒤 바깥 차로
  자리에 섰다.
- 오프라인 L3 (validator 곡률 ≤ 1.0) 과 L4 (도로를 안 지나는 쌍은 그대로) 는 미달이다. 사용자는 차로 모드를 기본으로 켜 두기로 했다 (2026-12-06).
  - L3. velocity_smoother 모사 곡률이 1.0 을 넘는 쌍 (배달 113·부지 65, 최대 1.266) 은 모두 가운데선을 건넌다. 모사의 성긴 재표본 (4 m) 이
    3.5 m 폭 유턴을 뭉갠 값이다. R3 에서 실제 planning_validator 를 기록하니 유턴이 든 구간도 최대 0.877, 곡률 무효 0 이었다 (원호 곡률 0.83–0.89 근처).
  - L4. 배달 지도 278 쌍 가운데 1 쌍 (진료실 2 → 응급실) 이 4.2 m 떨어진 다른 길로 갔다. 두 길의 격자 거리가 똑같은 (97.8225 m) 동률이라
    방향 있는 그래프가 다른 쪽을 골랐다 (새 길이 0.014 m 짧다). 부지 지도는 26/26 같다.
  - 길이 최대 14.9 배는 도로 북서 → 같은 자리 안쪽 차로 (3.5 m) 다. 바로 서쪽이 모서리라 그 자리 유턴으로는 도착 뒤에 내려서, 모서리를 돌아
    서쪽 변에서 유턴하고 돌아온다 (52 m).
- 기록은 `~/Jazzy/Isaac/logs/lanes1206/` (오프라인, `lanes.png`) 와 `~/Jazzy/Isaac/logs/verify1206/` (R3 판정 `R3_judge.md`, 영상 `V1_drive.mp4`·
  `V2_app.mp4`·`compare_R1_R3.mp4`) 에 있다 (`~/Jazzy/Isaac/context-notes.md` 2026-12-06 절).

## yaw 먼저 (`controller:=nav2 yaw_first:=true`)

막다른 곳처럼 전진 A* 로는 빠져나올 길이 없는 자세에서, 먼저 제자리에서 돌고 그 yaw 에 맞는 경로로 간다.
지금 Autoware freespace_planner 는 그런 자세에서 'Can't find goal' 만 내고, 궤적이 끊겨 AUTO 가 회색이 된다.
기본은 꺼짐 (`yaw_first:=false`) 이다.

```bash
# 터미널 2: Autoware ('Nav2 제어기' 명령에 yaw_first:=true 를 붙인다)
ros2 launch autoware_launch e2e_simulator.launch.xml simulator_type:=isaac localization_mode:=ndt controller:=nav2 yaw_first:=true map_path:=$HOME/Jazzy/Autoware/maps/hospital_freespace
```

- 쓰는 법. RViz 목표를 찍고 경로가 보이면 AUTO 를 누른다. 계획에 1~1.5 s 가 걸린다. 그 전에 앞 구간 정지 궤적으로 AUTO 가
  눌리면, 계획하는 동안 궤적이 1 s 넘게 끊겨 비상정지가 날 수 있다. AUTO 뒤 1.1 s 남짓 서 있다가 (Autoware 출발 절차)
  제자리에서 0.5 rad/s 로 돈 뒤 출발한다.
- 흐름. `yaw_first_planner` 가 freespace_planner 자리 (같은 토픽) 에서 계획한다. 로봇 헤딩을 30° 후보로 바꿔 설치된 A* 를 돌리고,
  '회전 시간 (1.67 m/rad) + 주행 거리' 가 가장 싼 것을 고른다. 고른 경로를 처음부터 내면 Rotation Shim 이 제자리에서 돈다.
  회전하지 않는 경로는 freespace_planner 와 같은 A* 결과다.
- 회전 후보 검사 (`heading_astar.rotation_checks`). 회전 후보는 다음을 모두 통과해야 쓴다.
  - Shim 이 실제로 도는 각 ≤ 165° 이고 계획과 같은 방향이다.
  - 회전 쓸기와 출발 접근에 충돌이 없다.
  - 회전하는 동안 Autoware 그림자 사슬 (velocity_smoother·MPC·PID nearest) 이 출발을 막지 않는다.
  - 그때 다리가 경로를 다시 보내도 (STOP 뒤 AUTO) Shim 이 검사한 범위 안을 돈다.
- 한계.
  - 목표가 로봇 바로 옆 (도착 판정 상자 안) 이면 돌지 않는다.
  - 회전하지 않는 경로에서도 A* 출발 창 때문에 경로 앞부분이 바로 굽으면 Shim 이 10° 넘게 제자리에서 돌 수 있다
    (아래 B5′ 회귀의 G5 13.6°, 제어기만 바꾼 팔도 같은 구조).
  - 주행 중 재계획 (course-out) 은 계획 동안 궤적이 끊긴다 (freespace 와 같은 구조).
  - drive_test `plan_failures` 는 freespace 는 실패 주기 수, yaw 먼저는 실패한 시도 수다 (같은 입력의 실패는 다시 계획하지 않는다).
- 오프라인 연구. `ros2 run autoware_isaac_interface plan_headings` 가 B5 구간·뒤집은 출발·옆 출발의 후보 계획을 보고서로 낸다.

| 2026-10-24 폐루프 (판정 기준은 결과 전에 고정) | 결과 |
|---|---|
| 구석 탈출 (정답, 사용자 실행 자리 (−39.98, 30.26, 91.3°) → (−32.14, 11.75, 3.8°)) | 새 계획 2.6 s 뒤 AUTO 가능, engage pause 1.13 s, +150° 제자리 회전 뒤 25.5 m, 도착 0.043 m·0.08°, 회전 중 pause·MRM 0 |
| 구석 탈출 (NDT) | −158° 회전, 도착 0.048 m·0.26°, MRM 0, 측위 판정 17/17 |
| 뒤집은 출발 3구간 (정답) | 회전·길이가 오프라인과 같음 (S-G2 −119°·13.98 m, G2-G3 −140°·18.33 m, G6-G1 회전 없음), 도착 ≤ 0.043 m |
| 회전 중 안전 (정답, 구석) | STOP 0.33 s 안 정지, 다시 AUTO 하면 경로 처음부터 이어 회전·도착 0.042 m, controller_server 멈춤 0.23 s 뒤 fault·0.22 s 안 정지 |
| B5′ 한 바퀴 회귀 (정답) | 6구간 모두 회전 없는 계획 (기준선 A* 와 같음), 도착 ≤ 0.044 m. G5 출발에서 Shim 이 13.6° 돌아 '출발 회전 ≤ 10°' 기준 하나를 못 맞췄다 |

## 병원 '가서 집기' (`isaac_scenes/pick_scene.py` + `pick_mission`)

G2 홀 (8.05, 5.13, 90°) 앞 탁자 (윗면 0.72 m, 다리 탁자) 위 큐브 (AprilTag 36h11 판) 까지 Autoware 로 가서, 장면 앱 안의 들기 정책 (Isaac Lab 3안 마커 정책 s1, numpy MLP) 으로 집어 들고 끝난다.
시나리오는 `isaac_scenes/config/pick_g2.yaml` 하나를 장면 앱과 임무 노드가 같이 읽는다.

```bash
# 한 번에 (도메인 77, 세 프로세스를 띄우고 끝나면 PGID 로 정리, 로그 ~/Jazzy/Isaac/logs/pick/demo/<시각>/)
cd ~/Jazzy/Autoware/autoware/src/manipulator/isaac_scenes
./run_pick_demo.sh --truth --trials 3            # 정답 측위, 원점 출발 3회
./run_pick_demo.sh --ndt --detect --view          # NDT 측위, 마스트 카메라 실제 태그 검출, Isaac 창·RViz
./run_pick_demo.sh --truth --view --watch         # 목표·AUTO 는 RViz 로 직접, 도착하면 팔만 자동
```

터미널 3개로 띄우려면 (모두 `ROS_DOMAIN_ID` 를 같게, Isaac 을 먼저).

```bash
# ① Isaac 장면 (원점 출발, 탁자·큐브·LiDAR, --detect 면 마스트 카메라 두 대로 실제 검출)
~/Jazzy/Isaac/IsaacSim_6.1.0/python.sh pick_scene.py --mode ros --scenario config/pick_g2.yaml --ros2 --no-tf --lidar --spawn 0 0 0 [--detect] [--headless]
# ② Autoware (정답 측위면 localization_mode 를 뺀다)
ros2 launch autoware_launch e2e_simulator.launch.xml simulator_type:=isaac controller:=nav2 [localization_mode:=ndt] map_path:=$HOME/Jazzy/Autoware/maps/hospital_freespace
# ③ 임무 노드 (자동: 출발점 → 정차 → 팔. --watch: RViz 목표·AUTO 뒤 팔만 자동)
ros2 run autoware_isaac_interface pick_mission --scenario ~/Jazzy/Autoware/autoware/src/manipulator/isaac_scenes/config/pick_g2.yaml [--trials N --starts S0 G3 G5] [--watch]
```

- 팔 상태기계. STOWED → DETECT (접은 자세에서 첫 유효 검출, 2 s. 준비 자세에서는 손이 정면 큐브를 가린다) → UNFOLD (준비 자세로 보간, USD 게인) →
  SETTLE (학습 게인, 관절 속도 < 0.01 rad/s) → POLICY (360 step 안, 1/60 s 마다) → HOLD (정책을 계속 돌리며 2 s 들고 있는지) → DONE →
  (stow 명령) RELEASE → RETRACT → FOLD → STOWED.
- 팔을 학습 게인으로 쓰는 동안 베이스 가상 관절도 학습 값 (감쇠 1e5·힘 1000·x·y 관절 마찰 0.1) 이다. 관절 뿌리는 정차 자세에 두고 시작 자세로 순간 이동한다.
- 인터록 2층. 팔이 STOWED 가 아니면 장면 앱이 cmd_vel·키보드·teleport·R 키를 무시하고 (1층), isaac_interface 가 차량 제어 모드를 MANUAL 로 보고해
  Autoware 제어권을 놓게 하며 그동안 오는 AUTONOMOUS 요청을 거절한다 (2층). 도착 뒤 STOP 에서도 제어 모드는 AUTONOMOUS 라 STOP → AUTO 는
  control_mode_request 없이 바뀌기 때문이다. STOWED 로 돌아오면 되돌린다.
- 팔 명령·상태. `/isaac/arm/command` (std_msgs/String `"<seq> pick|stow|cube <seed>"`), `/isaac/arm/status` (JSON, seq 를 되돌려 준다).
- 검출. 마스트 카메라 두 대 (base_link (0.20, ±0.30, 1.25), 1920×1200·수평 90°) 에서 AprilTag 를 찾아 가까운 카메라 값을 쓴다. render product 를
  다시 켜면 처음 몇 프레임이 끄기 직전 영상이라 카메라마다 영상이 바뀔 때까지 쓰지 않는다. 들린 동안은 끄고 정답 (손 FK 가정) 으로 넘긴다.
- Autoware 목표 틈은 0.01 m 다. Nav2 가 정답 측위에서 4.1 cm 덜 가서 실제 틈이 학습 명목 0.05 m 가 된다 (A0).
- 탁자 앞에서는 제자리 회전·이탈을 할 수 없다 (모서리 반경 0.623 m). 반복은 순간 이동으로 출발점에 되돌린다 (`set_pose`).
- 실행 순서와 결과 (2026-10-25, 판정 기준은 결과 전에 고정, `~/Jazzy/Isaac/context-notes.md`).

| 단계 | 내용 | 결과 |
|---|---|---|
| K0 | 관측·MLP 를 Isaac Lab 기록과 비교 (Kit 없이) | 관측 5e-6, MLP float64 4e-14 |
| P0 | 장면 앱 물리 dt 정하기 (Isaac Lab CPU) | 1/60 s 그대로, 정책 60 Hz (−0.24%p) |
| S0 | `scene_base.py` 분리 회귀 | selftest 같음, G2 3회 도착 0.042–0.043 m |
| A0 | 팔 없이 탁자 앞 정차 18회 | 통짜 탁자·틈 0.05 는 NDT 틈·측위 영향 실패 → 다리 탁자·목표 틈 0.01 로 통과 (틈 정답 0.051–0.053, NDT 0.055–0.060) |
| P1a | Isaac Lab 에피소드 200개 재생 | 성공 99.5% = Isaac Lab, 궤적 RMS 0.0175 rad (베이스 가상 관절을 학습 값으로 맞춘 뒤) |
| P1b | 상태기계 전체 200회 (정답 TF) | 100%, 펼치기·접기 간격 0.121 m |
| P2 | 마스트 카메라 실제 검출 | 탐침 64/64·7.1 mm·0.74 px (접은 자세에서 검출), 200회 98.0% |
| P3 | 임무 노드 + 인터록, 원점 10회 | 10/10, 인터록 ≤ 0.11 mm, 팔 시작 ≤ 2.12 s |
| P4 | 출발 S0·G3·G5 × 10회 × 정답·NDT (실제 검출) | 정답 도착·분포 30/30, 집기 29/30, 임무 29/30. NDT 도착·분포 30/30, 집기 27/30 (90.0%) 가 기준 93% 에 못 미침, MRM 1 (G3 출발 scan matching 경고). 탁자 접촉 0 |

- 한계. NDT 에서는 정차가 정답보다 약 6 mm 뒤·−0.65° 라 큐브가 학습 범위 먼 쪽 (반경 0.56 m 까지) 에 놓이고, 실패 셋이 거기서 났다. 검출 오차 (중앙 5 mm) 에 정책이 2%p 쯤 약하다 (P2). 탁자 앞에서 떠나는 동작은 없다.
- 떨림을 줄인 새 정책 (2026-11-29, franka_mm_lab `lift_ridgeback` v4d). 기본 시나리오는 그대로 두고 사본 `config/pick_g2_v4.yaml`·`config/deliver_basket_v4.yaml` 로 쓴다.
  - 시나리오의 `policy.gripper_hysteresis: 1.0` 이면 그리퍼가 행동 −1 아래에서 닫히고 +1 위에서 열린다. 키가 없으면 옛 부호 규칙이다. 정책 npz 에 학습 때 규칙이 기록돼 있어, 다르면 장면 앱이 멈춘다.
  - pick 배치 (P2 와 같은 200회) 성공은 98.5% 였다 (옛 정책 98.0%). 팔 포화는 43% → 0%로 줄었다. 그리퍼 열고 닫기는 에피소드당 131번 남았다.
- 잡기 강화 시도 (2026-12-08, franka_mm_lab v5–v7) 는 모두 학습 판정에 실패해서 장면 앱 정책은 v4d 그대로다. 대신 장면 앱이 그 규칙을 읽을 수 있게 됐다.
  - 정책 npz 에 `gripper_lift_lock`·`gripper_lock_depth`·`gripper_lock_tilt` 가 있으면 그리퍼는 큐브가 들리고 충분히 깊고 곧게 쥐었을 때 잠근다 (손·큐브 정답 자세로 잼).
  - `arm_acc_limit`·`arm_vel_limit`·`arm_pos_limits` 가 있으면 팔 관절 목표를 학습과 같은 이산 감속 곡선으로 제한한다. 시나리오 `policy.arm_acc_limit` 이 npz 와 다르면 멈춘다.
  - 넘겨받기 `takeover.finger_sum_lo`·`finger_sum_hi` 를 주면 손가락 창을 두 손가락 합으로 본다. 옛 npz·시나리오는 그대로 돈다.
- 잡기 강화 v8 (2026-12-09, franka_mm_lab v8) 은 학습 판정을 통과했다. v4d 가중치가 큐브 20 cm 안까지 다가가고, 정해진 동작이 넘겨받아 쥐고 든다. 사본 `config/pick_g2_v8.yaml`·`config/deliver_basket_v8.yaml`·`config/deliver_basket_v8_verify.yaml` 로 쓰고 기본 시나리오는 그대로다.
  - 정책 npz 에 `handoff_cfg` 가 있으면 `pick/handoff.py` (franka 와 같은 파일) 가 정책 출력을 받아 보낼 행동을 낸다. 주기만 장면 주기 1/60 s 로 바꾼다. trace 에는 정책 출력 8 열과 단계 1 열이 붙는다 (40 열).
  - 정해진 동작은 시뮬레이션 정답 관절각과 탁자 높이 (0.72 m) 를 쓴다. 실차에서는 손 안 큐브 인식이 필요하다.
  - 시나리오 `policy.finger_force` 가 있으면 npz 의 손가락 effort 를 덮는다. 장면 물리 (1/60 s) 에서 70 N 으로 계속 닫으면 손가락이 큐브로 파고들어 (0.3 s 에 48 → 35 mm) 배치가 0/12 였다. 그래서 v8 사본은 20 N 이다. v4d 는 매 step 다시 쥐는 떨림 덕에 이 현상을 피해 왔다.
  - pick 배치 (P2 와 같은 200회) 는 200/200 이다. 그리퍼 여닫음은 0 이고 (v4d 131), 정책 step 포화는 0% 다.
  - 대신 느리다. 정책 시작부터 정해진 동작이 다 들 때까지 중앙값 3.2 s (2.85–3.72 s) 다. 정책 몫은 처음 약 0.2 s 돌진뿐이다.
  - 옮기는 동안 손가락이 한쪽으로 쏠린다 (한쪽 0.04 m, 다른 쪽 0.0075 m). 그래서 넘겨받기 창은 0.007–0.0405 m 로 넓다 (HOLD 탐침 20/20).

## CGTrader 병원 부지 (실내·실외, `isaac_scenes/make_site.py --config`)

CGTrader 'Hospital - Medical Building' 모델 (구매품, git 밖 `~/Jazzy/Isaac/assets/cgtrader_hospital/`) 에 입구 앞 순환로, 잔디 언덕, 나무를
더한 부지다. 1층 바닥이 z=0 (로봇 베이스 높이) 이고, 좌표는 Isaac world = Autoware map 이다. 생성은 모두 Kit 없이 (pxr·numpy) 돈다.

```bash
cd ~/Jazzy/Autoware/autoware/src/manipulator/isaac_scenes
PY=~/Jazzy/Isaac/IsaacSim_6.1.0/python.sh
$PY convert_asset.py --input <building1.fbx> --out-dir ~/Jazzy/Isaac/assets/cgtrader_hospital/usd --name hospital --scale 0.0254  # FBX 머리 Y-up·cm 는 거짓, 실제 Z-up·인치
CUDA_VISIBLE_DEVICES="" $PY sitegen/site_assets.py --config config/site/hospital_site.yaml   # NVIDIA 나무·덤불·벤치·재질 (git 밖 site_lib)
CUDA_VISIBLE_DEVICES="" $PY make_site.py --config config/site/hospital_site.yaml             # 부지 층 (2 s, 탐침·다시 나눔은 처음 한 번 30 s)
$PY view_usd.py --usd ~/Jazzy/Isaac/assets/cgtrader_hospital/usd/hospital_site.usda --eye 90 -160 120 --target 190 10 0 --remote
$PY site_drive.py --paths ~/Jazzy/Isaac/assets/cgtrader_hospital/usd/site/paths.npz --out <폴더> [--record] [--headless]  # 시험 경로
CUDA_VISIBLE_DEVICES="" $PY sitegen/site_drive_check.py <폴더> --paths <…/site/paths.npz> --run-log <run.log>
$PY manual_control.py --map hospital_site --spawn 192.2 57.0 -90   # 키보드 운전 (scene_base map_spec)
```

- 층 (`hospital_site.usda` 는 subLayers 만, 강한 것부터). `site/user.usda` (사용자 편집, make_site 가 덮어쓰지 않음), `building_over.usdc`
  (오목 면 67,298 개 ear-clipping 다시 나눔 → 주 출입구 E1 이 열림, 경사 포장면 Mesh472 끔), `building_collision.usdc` (건물 2,645 메시 정적
  충돌), `props.usdc` (나무 200·덤불 120·벤치 4 instanceable, 가로등 13, 줄기·기둥 guide 콜라이더), `terrain.usdc`, `road.usdc`, `base.usda`
  (건물 참조 z −0.152, 하늘 HDRI, 해, 재질). 시험 경로·차선·연석 선은 `site/paths.npz`.
- 순환로. 도로 중심선 x 135–249.5, y −46.25..24.75, R 12 (반시계, 350.4 m). 차도 7 m (노란 겹선·흰 가장자리선), 연석 0.15 m + 인도 2 m,
  북쪽 x 184–210 은 턱 없는 승하차 구간이고 광장이 E1 (x 184.9–199.5, y 61.24) 까지 z=0 으로 이어진다. 지형은 보호 구역 10 m 안 z −0.03,
  그 밖은 1–4 m 잔디 언덕과 가장자리 둔덕 (경사 ≤ 19.1°).
- 출입구. E1 (남쪽, 차양 아래) 은 로비로 이어지고, 로비 북쪽 벽에 낸 문 (x 189.2–195.2, 높이 3 m, 설정 `building_over.doors`) 을 지나
  본관 홀로 간다 (원본 모델은 로비가 막힌 상자다). E2 (북쪽, 같은 x, y 115.8) 도 본관으로 이어진다. 둘 다 땅과 턱 없이 만난다.
- 주행 확인 (2026-11-06, 판정 기준은 결과 전에 고정). E1 앞 → 광장 → 바깥 차선 한 바퀴 → E1 앞 417.2 m. 진행 99.996%, 끝점 1.9 cm,
  횡오차 p95 0.029·최대 0.071 m, 연석 간격 최소 1.32 m, 1 s 창 이동 차 7 mm, 팔 오차 2.3e-5 rad, PhysX 오류 0, 적재 11.4 s, RTF 0.995 → 10/10 통과.
- Autoware 지도 (`~/Jazzy/Autoware/maps/hospital_site`). `sitegen/site_pcd.py` 점군 (부지 표면 표본, 352만 점) 과
  `make_lanelet_map --spec config/lanelet/hospital_site_loop.yaml` 바깥 차선 (361.4 m, lanelet 51, 검사 22/22). 이 실외 점군의 NDT 측위는 아직 시험하지 않았다.

### 1층 Autoware 지도 (GT LiDAR PCD + freespace OSM, `~/Jazzy/Autoware/maps/hospital_site_freespace`)

건물 1층 실내 (본관 홀·로비·문) 와 바깥 도로·승하차장·광장을 한 지도로 덮는다. 인도는 연석 (0.15 m) 때문에 뺀다.
PCD 는 LiDAR 스캔을 정답 자세 (`/isaac/odom`) 로 쌓은 것이고, 1층 천장 (6.65 m) 위는 잘라 낸다 (`--zmax 6.7`).

```bash
cd ~/Jazzy/Autoware/autoware/src/manipulator/isaac_scenes
PY=~/Jazzy/Isaac/IsaacSim_6.1.0/python.sh
# 1. 충돌 형상 점유 격자·포장면·스캔 위치 (Kit 없음, 13 s)
CUDA_VISIBLE_DEVICES="" $PY sitegen/site_occupancy.py --site ~/Jazzy/Isaac/assets/cgtrader_hospital/usd/hospital_site.usda --out ~/Jazzy/Autoware/maps/hospital_site_occ
# 2. GT LiDAR 스캔 (같은 ROS_DOMAIN_ID, Autoware 는 끈 채로. 1,182 곳 14분)
$PY manual_control.py --map hospital_site --spawn 228 26.5 180 --ros2 --no-tf --lidar --headless
ros2 run autoware_isaac_interface capture_pcd --waypoints ~/Jazzy/Autoware/maps/hospital_site_occ/capture_positions.json \
  --out ~/Jazzy/Autoware/maps/hospital_site_lidar --zmax 6.7
# 3. freespace 지도 (76 s, 검사 8묶음)
ros2 run autoware_isaac_interface make_freespace_map --spec ~/Jazzy/Autoware/autoware/src/manipulator/autoware_isaac_interface/config/freespace/hospital_site_freespace.yaml
# 4. 주행. 터미널 1 에서 Isaac 을 먼저 띄우고, '[manual_control] map=hospital_site' 줄이 나올 때까지 기다린다.
$PY manual_control.py --map hospital_site --spawn 228 26.5 180 --ros2 --no-tf --lidar
#    터미널 2 에서 Autoware 를 띄운다 (정답 측위. NDT 측위면 끝에 localization_mode:=ndt 를 붙인다).
ros2 launch autoware_launch e2e_simulator.launch.xml simulator_type:=isaac controller:=nav2 map_path:=$HOME/Jazzy/Autoware/maps/hospital_site_freespace
#    RViz 2D Goal Pose 로 목표를 찍고 AUTO 를 누른다. 시험 경로 11구간을 자동으로 돌리려면 터미널 3 에서 아래를 실행한다.
ros2 run autoware_isaac_interface drive_test --goals-file ~/Jazzy/Autoware/maps/hospital_site_freespace/drive_goals.yaml
```

- 폴더. `hospital_site_occ` (점유·포장면·스캔 위치), `hospital_site_lidar` (측위용 PCD 325만 점, OSM 작성용 rgb PCD 439만 점),
  `hospital_site_freespace` (lanelet2_map.osm = parking_lot 310 + 더미 차선, pointcloud_map.pcd → ../hospital_site_lidar, drive_goals.yaml).
- 갈 수 있는 곳. make_freespace_map 의 `surface` 키로 정한다 (포장면 = 높이 −0.01–0.02 m 수평면, 지형 제외).
  남쪽 별동·동남 박스는 바닥은 있지만 문이 없어 빠진다.
- A* 창 (costmap 70 m) 때문에 한 번에 축 거리 약 30 m 안의 목표만 찍는다. 더미 차선은 순환로 안 잔디 섬 (x 190–194, y −10) 에 있다.
- 2026-11-06 확인 (시험 경로 11구간 315.6 m, controller:=nav2, 매번 새로 띄운 한 바퀴).
  - 정답 측위. 11/11 도착, 도착 ≤ 0.045 m·2.18°, MRM·route 거절·계획 실패 0.
  - NDT 측위 (실내 값 그대로, make_loc_map 처리 안 함). 11/11 도착, 도착 ≤ 0.075 m·1.85°, MRM 0, NDT 수렴 100%, 초기 정합 1.5 cm.
    다만 이동 중 횡 오차 p95 5.7 cm·최대 8.3 cm, 종 최대 12.4 cm 로 옛 병원 (횡 p95 0.2–1.5 cm) 보다 크고, NVTL 최소 1.294 가 문턱 1.265 에 가깝다.
- drive_goals.yaml 의 narrow_passages 11개는 실제로 좁은 곳이 아니다. 모든 경로의 간격이 측정 상한 0.913 m 에 걸려,
  '최소 + 0.1 m' 기준이 모든 구간을 잡은 것이다.

### 목적지 웹 페이지 (`goal_web`, 브라우저 `http://localhost:8088/`)

지도에 정해 둔 지점을 브라우저에서 누르면 로봇이 그 지점으로 간다. 30 m 넘게 떨어진 지점은 다른 지점을 거쳐 가고 (구간마다 잠깐 멈춤),
구간마다 AUTO 는 앱이 대신 누른다. 지점은 출발점·승하차장·광장·로비·홀 입구·홀 서쪽·홀 동쪽·도로 북쪽·도로 북서·도로 서쪽이다.

```bash
# Isaac (터미널 1) 과 Autoware (터미널 2) 는 위 4번과 같다. goal_web 은 Autoware 런치가 함께 띄운다 (로그 '목적지 웹 페이지: http://...')
xdg-open http://localhost:8088/   # 또는 브라우저 주소창에 직접
# 같은 망·tailscale 의 휴대폰·다른 PC 에서 열려면 Autoware 런치에 goal_web_host:=0.0.0.0 을 붙인다 (인증 없음). 포트는 goal_web_port:=
```

- 페이지. 지도 (회색 = 장애물, 연한 초록 = 갈 수 있는 곳) 위의 점이나 옆 목록 버튼을 누르면 출발한다. 빨간 '멈추기' 는 그 자리에 세우고 임무를 끝낸다.
  주행 중에는 다른 지점을 받지 않는다 (멈추기 뒤 다시 누른다). 멈춘 뒤 누르면 지금 자리에서 다시 고른다.
- 지점과 링크. 설계 YAML `config/freespace/hospital_site_freespace.yaml` 의 `places` (이름·좌표·도착 방향 후보 `headings`) 다.
  make_freespace_map 이 축 거리 32.9 m 안 이웃끼리 설치된 A* 로 검사해 (출발 yaw 후보마다 명목 + 흔든 출발 4) 통과한 링크만
  drive_goals.yaml 의 `place_links` 로 남기고, 모든 지점이 서로 오갈 수 있어야 통과한다. 지점을 바꾸면 make_freespace_map 을 다시 돌린다 (약 7분).
- 도착 방향은 들어오는 방향을 동서남북에 맞춘 값이다. 차도 위 지점은 차도 방향 둘만 쓴다 (모서리를 비스듬히 건너 연석을 보고 서지 않게).
- 미리 검사되지 않는 것. 로봇이 지점 밖 (1 m 넘게) 에 있을 때의 첫 구간이다. 로봇에서 축 거리 32.9 m 안에 지점이 있어야 출발한다.
- 같이 쓰지 않는 것. RViz 2D Goal Pose 와 drive_test 도 같은 route 를 건드리므로 웹으로 가는 동안에는 쓰지 않는다.
- 2026-11-06 확인 (정답 측위, controller:=nav2, /api 로 누름).
  - 출발점 → 홀 서쪽 (승하차장·광장·로비를 거쳐 4구간) 에 도착했다. 구간 도착은 0.040–0.044 m·1.76° 이하, MRM 0 이다.
  - 홀 서쪽 → 도로 서쪽의 둘째 구간에서 멈추기를 누르면 0.34 s 만에 STOP 이 되고 임무가 끝났다.
    멈춘 자리 (지점 밖) 에서 다시 누르면 광장 → 도로 북쪽 → 도로 북서 → 도로 서쪽 4구간에 도착했다 (0.041–0.043 m·1.78° 이하).
  - 주행 중 다른 지점 누름과 다른 사이트에서 온 요청은 거절됐다.
  - NDT 측위로도 출발점 → 홀 서쪽 4구간에 도착했다 (0.052–0.071 m·0.48° 이하, MRM 0).

### 1층 방과 배달 (`hospital_site_rooms` 지도, 2026-11-07)

산 모델의 1층은 빈 껍데기라, 설정 `config/site/hospital_site.yaml` 의 `interior` 절로 방을 세웠다 (`sitegen/site_interior.py` → `site/interior.usda`,
make_site 가 함께 만든다). 서쪽 날개는 병동 (입원실 A·B·C, 간호사실, 처치실, 창고, 복도), 동쪽 홀은 외래 (진료실 1–3, 약국, 검사실, 응급실,
가운데 접수·대기) 다. 벽은 높이 3 m·두께 0.15 m 의 정적 충돌 상자이고, 바닥에는 구역 색 판을 깔았다. 가구 209개 (병원 소품·상업 가구) 는
S3 가 느려 원래 재질 대신 종류마다 단색을 입혔다. 천장 조명은 39개다.

```bash
cd ~/Jazzy/Autoware/autoware/src/manipulator/isaac_scenes
PY=~/Jazzy/Isaac/IsaacSim_6.1.0/python.sh
CUDA_VISIBLE_DEVICES="" $PY make_site.py --config config/site/hospital_site.yaml   # 방·가구·조명 층 (검사에 걸리면 실패)
# 지도: 스캔 위치에서 가구·벽 자리를 빼고 GT LiDAR 를 다시 스캔한 뒤 (위 1층 지도 2번) 방 지도를 만든다 (약 15분)
CUDA_VISIBLE_DEVICES="" $PY sitegen/site_interior.py --config config/site/hospital_site.yaml \
  --filter-waypoints ~/Jazzy/Autoware/maps/hospital_site_occ/capture_positions.json ~/Jazzy/Autoware/maps/hospital_site_occ/capture_positions_rooms.json
ros2 run autoware_isaac_interface capture_pcd --waypoints ~/Jazzy/Autoware/maps/hospital_site_occ/capture_positions_rooms.json \
  --out ~/Jazzy/Autoware/maps/hospital_site_rooms_lidar --zmax 6.7
ros2 run autoware_isaac_interface make_freespace_map --spec ~/Jazzy/Autoware/autoware/src/manipulator/autoware_isaac_interface/config/freespace/hospital_site_rooms.yaml
# 주행: 위 4번과 같고 map_path 만 방 지도다. 브라우저 http://localhost:8088/ 에서 방을 누른다
$PY manual_control.py --map hospital_site --spawn 192.2 70 90 --ros2 --no-tf --lidar   # 로비에서 출발
ros2 launch autoware_launch e2e_simulator.launch.xml simulator_type:=isaac controller:=nav2 map_path:=$HOME/Jazzy/Autoware/maps/hospital_site_rooms
# 순회 배달 시험 + 영상 (녹화는 Isaac 에 --record <폴더> 를 붙인다)
ros2 run autoware_isaac_interface delivery_tour --stops 약국,"입원실 C","입원실 B","입원실 A",간호사실,"진료실 1",로비 --out tour.json
python3 tour_video.py --frames <녹화 폴더> --tour tour.json --rooms ~/Jazzy/Isaac/assets/cgtrader_hospital/usd/site/rooms.json --out tour_x4.mp4
```

- 배달 지점 22곳 (바깥 6, 로비·접수·외래 대기·외래 동쪽, 방 9곳, 병동 입구). 이을 쌍은 설계 YAML `place_link_pairs` 로 정한다 (벽 너머 쌍을 검사하지 않게).
- 계획기는 전진만 한다. 방 안 U턴은 Autoware validator 곡률 문턱에 걸려서, 배달하는 방은 출입구 둘로 지나간다.
  - 병동 방은 복도 쪽 4 m 두 개를 쓰고 가로질러 나간다. 진료실·응급실은 같은 벽 3 m 두 개를 쓰고 U자로 돈다.
  - 지점 방향은 지나가는 방향 둘이다.
- 병동 안 서쪽 방향 링크 6개 (병동 입구→입원실 A, A→B, B→C, A→간호사실, B→처치실, 처치실→간호사실) 는 곡률 0.90–1.05 로 빠졌다.
  - 반대 방향은 있어 모든 방에 갈 수 있다. 다만 서쪽 방으로 갈 때는 남쪽 방을 거쳐 돌아간다.
  - 순회는 C → B → A 처럼 동쪽으로 도는 순서가 짧다.
- 2026-11-07 확인 (정답 측위, controller:=nav2, 녹화하며).
  - 로비 → 약국 → 입원실 C → B → A → 간호사실 → 진료실 1 → 로비, 7곳 17구간을 모두 도착했다.
  - 도착 오차는 0.042–0.045 m·1.24° 이하, MRM 0 이다. sim 761 s 가 걸렸다 (녹화 중 실시간 비율 0.35).
  - 영상은 `~/Jazzy/Isaac/logs/site/1107_rooms/tour2/tour_x4.mp4` (위 + 3인칭, 4배속) 다.
- 옛 방 없는 지도 `hospital_site_freespace` 는 지금 장면 (벽 있음) 과 맞지 않는다. 방 지도를 쓴다.
- 배달 탁자 4개를 더한 뒤 (아래 절) 의 장면에는 배달 지도 `hospital_site_deliver` 가 맞는다 (지점·쌍은 같다).

### 방 사이 물건 운반 (약국 → 입원실, `deliver_scene.py` + `deliver_mission`, 2026-11-07)

약국 탁자에 태그 큐브 (약 상자) 3개를 두고, 로봇이 하나씩 집어 입원실 A·B·C 탁자에 놓는다. Autoware 는 방 사이 주행 (goal_web 지점) 을,
장면 앱은 탁자 앞 도킹·집기·쥐기·운반·놓기를 맡는다. 배달 임무 노드가 순서대로 둘에 일을 시킨다.

```bash
cd ~/Jazzy/Autoware/autoware/src/manipulator/isaac_scenes
PY=~/Jazzy/Isaac/IsaacSim_6.1.0/python.sh
# 장면·지도: 실내 층에 탁자 4개 (설정 interior.tables) → 위 방 지도와 같은 방법으로 다시 스캔 → 배달 지도
CUDA_VISIBLE_DEVICES="" $PY make_site.py --config config/site/hospital_site.yaml
ros2 run autoware_isaac_interface make_freespace_map --spec ~/Jazzy/Autoware/autoware/src/manipulator/autoware_isaac_interface/config/freespace/hospital_site_deliver.yaml
# 실행 (터미널 3개, 같은 ROS_DOMAIN_ID). 장면 앱은 약국 지점에서 시작한다
$PY deliver_scene.py --mode ros --ros2 --no-tf [--record <녹화 폴더>] [--headless]
ros2 launch autoware_launch e2e_simulator.launch.xml simulator_type:=isaac controller:=nav2 map_path:=$HOME/Jazzy/Autoware/maps/hospital_site_deliver
ros2 run autoware_isaac_interface deliver_mission --scenario ~/Jazzy/Autoware/autoware/src/manipulator/isaac_scenes/config/deliver_pharmacy.yaml --out deliver.json
python3 deliver_video.py --frames <녹화 폴더> --deliver deliver.json --rooms ~/Jazzy/Isaac/assets/cgtrader_hospital/usd/site/rooms.json --out deliver.mp4
# Autoware 없이: 정거장 시험 (집기 → 운반 주행 시험 → 놓기 되풀이)·탐침
$PY deliver_scene.py --mode test --cycles 30 --headless --out <폴더>
$PY deliver_scene.py --mode probe --probe fk,carry,detect,rest,hold --headless --out <폴더>
```

- 정거장 일 (`pick/station_fsm.py`). Autoware 가 지점에 멈추면 장면 앱이 탁자 쪽으로 돌고 곧게 들어가 틈 5 cm 에 선다 (정답 자세로 맞춤, 정밀 도킹 센서 가정).
  - 집기는 학습한 들기 정책과 마스트 카메라 AprilTag 검출이다 (pick_scene 과 같음). 큐브마다 태그 id 0·1·2 다.
  - 정책은 큐브를 얕게 집고 매 step 그리퍼를 여닫으며 붙든다. 그래서 들린 뒤 넘겨받아 손가락을 20 N 으로 살살 쥔다 (200 N 이면 빠졌다).
  - 운반 자세는 손이 외형 안에 드는 자세 (`config/deliver_pharmacy.yaml` carry_q) 다. 놓기는 `pick/franka_kin.py` IK 로 탁자 위에 내려 연다.
  - 집기·쥐기가 실패하면 한 번 다시 한다. 도킹 중 탁자에 3 cm 보다 가까워지면 그 자리에서 멈춘다 (FAULT).
- 팔 상태 `/isaac/arm/status` 는 STOWED·CARRY·BUSY·FAULT 다. CARRY (쥐고 운반) 는 주행할 수 있다. BUSY·FAULT 면 인터록 두 층이 주행을 막고 goal_web 도 출발을 거절한다.
- 가상 관절 뿌리는 약국 가운데 도킹 자세다 (집기 때 베이스 마찰을 학습과 같게). 뿌리에서 수십 m 떨어진 관절은 작은 옆 보정을 따르지 못해서, 놓기 도킹은 도착한 옆 자리를 그대로 쓴다 (±8 cm).
- 2026-11-07 확인 (정답 측위, controller:=nav2).
  - 정거장 시험 30회. 집기 29/30 (놓친 1회는 분포 끝에서 태그를 못 찾음), 쥠·운반·놓기 실패 0, 놓기 오차 최대 2.63 cm, 도킹 끝 1.98 mm.
  - 전체 배달. 3/3 놓음 (오차 1.86·1.32·1.70 cm), 26구간 도착 4.44 cm·0.40° 이하, MRM 0, sim 1,378 s.
  - 영상은 `~/Jazzy/Isaac/logs/deliver/n6/full/deliver_video.mp4` (위 + 3인칭, 팔 2배속·주행 8배속) 다.
- 한 번에 띄우기. `~/Jazzy/Isaac/logs/deliver/run_deliver.sh <로그 폴더> [--only N] [--window --domain 1 --port 8088 --keep] [--scenario <yaml>]` (기본은 도메인 77·포트 8091·headless 녹화, 옛 시나리오).

### 바구니 운반 (약국에서 3개 싣고 한 바퀴, `config/deliver_basket.yaml`, 2026-11-09)

데크 양옆에 칸 나눈 바구니 (왼쪽 2칸 L1·L2, 오른쪽 1칸 R) 를 달았다. 약국에서 큐브 3개를 차례로 집어 칸에 싣고, 약국 → 입원실 C → B → A → 약국 한 바퀴를 돌며 입원실마다 하나씩 꺼내 탁자에 놓는다. 옛 운반 (하나씩 왕복) 은 `deliver_pharmacy.yaml` 로 그대로다.

```bash
cd ~/Jazzy/Autoware/autoware/src/manipulator/isaac_scenes
PY=~/Jazzy/Isaac/IsaacSim_6.1.0/python.sh
# 장면 앱과 임무 노드에 같은 시나리오를 준다
$PY deliver_scene.py --mode ros --ros2 --no-tf --scenario config/deliver_basket.yaml [--record <녹화 폴더>] [--headless]
ros2 launch autoware_launch e2e_simulator.launch.xml simulator_type:=isaac controller:=nav2 map_path:=$HOME/Jazzy/Autoware/maps/hospital_site_deliver
ros2 run autoware_isaac_interface deliver_mission --scenario ~/Jazzy/Autoware/autoware/src/manipulator/isaac_scenes/config/deliver_basket.yaml --out deliver.json
# 한 번에: ~/Jazzy/Isaac/logs/deliver/run_deliver.sh <로그 폴더> --scenario <위 yaml>
# Autoware 없이: 투어 시험·싣기만 (판정 E)·탐침 (바구니 정지·주행, 꺼내기 격자)
$PY deliver_scene.py --mode test --scenario config/deliver_basket.yaml --tours 10 --headless --out <폴더> [--load-only]
$PY deliver_scene.py --mode probe --probe limits,basket_mass,basket_rest,basket_drive,unload_grid --no-detect --scenario config/deliver_basket.yaml --headless --out <폴더>
```

- 팔 명령이 둘 늘었다. `load <칸>` 은 쥔 큐브를 칸에 넣고 접는다 (CARRY → STOWED). `unload <칸>` 은 칸 큐브를 쥐어 운반 자세로 간다 (STOWED → CARRY), 그다음 옛 `place` 로 놓는다. 상태 JSON 에 `basket` (칸 장부·칸 안 감시) 이 붙는다.
- 바구니는 `/World/Robot/base_link/Basket` 아래 충돌 상자 11개다 (base_link compound, 질량·관성 그대로). 칸 안쪽 12 × 12 cm, 벽 3 cm. 데크 윗판 충돌체의 실제 받침면이 z 0.290 이라 바닥판을 0.288–0.294 에 둔다.
- 꺼낼 때는 칸 안 큐브의 정답 자세 (xy·yaw) 로 손을 맞추고, 손가락 끝을 벽 위 6 mm 에 두어 큐브 윗부분을 20 N 으로 쥔다 (정답 자세 단순화, 도킹·놓기와 같음). 싣기는 칸 위에서 손 안 큐브 자세를 다시 재고 칸 가운데에 면을 벽과 나란히 놓는다.
- 팔 경로는 `pick/basket.py` 가 짠다 (칸별 seed·경유점은 시나리오, 고른 방법은 `~/Jazzy/Isaac/logs/deliver/basket/choose_slots.py`). 링크·손 캡슐, 손·손가락 상자, 쥔 큐브를 바구니·다른 큐브·마스트 (실차 L자 설계)·LiDAR 받침·팔 받침·데크와 재고, 큐브를 쥔 경로는 손을 15° 넘게 기울이지 않는다 (정책이 윗모서리만 잡아 기울면 빠진다).
- 2026-11-09 확인 (정답 측위, controller:=nav2).
  - 탐침. 3개 실은 채 주행 시험 10회 (0.83 m/s 즉시 정지 포함) 에서 칸 안 30/30 (즉시 정지에 앞벽까지 미끄러져 머묾). 꺼내기 격자 (칸마다 9자리 × yaw 3) 81/81. 싣기 30회 실림 28/28, 칸 가운데에서 최대 19.7 mm.
  - 투어 시험 10투어 (Autoware 없음). 꺼내기 27/27 첫 시도, 놓기 27/27 (최대 2.29 cm), 끝까지 놓인 것 27/30. 집기 (다시 하기 포함) 28/30 은 기준 29/30 에 1 모자란다 (정책 쪽 실패 2건).
  - 전체 배달. 3/3 놓음 (1.56–1.99 cm), 약국 → C → B → A → 약국 12구간 도착 4.45 cm·0.40° 이하, MRM 0, sim 837 s (하나씩 왕복 26구간·1,378 s 의 61%).
  - 영상은 `~/Jazzy/Isaac/logs/deliver/basket/u7_full/deliver_video.mp4` (자막에 싣기·꺼내기·바구니 개수) 다.
- 2026-11-29 새 정책 (`config/deliver_basket_v4.yaml`, 위 '가서 집기' 의 v4d) 으로 전체 배달을 다시 돌렸다. 3/3 싣고 3/3 놓음 (1.52–2.46 cm).
  - 싣기 오차는 이 판에서 1.8–5.8 mm (옛 정책 판 11.7–17.1 mm) 였다. 그러나 싣기 3투어 시험을 모으면 두 정책이 비슷하다 (새 정책 16회 중앙값 9.2 mm·최대 16.3 mm, 옛 정책 8회 9.7 mm·18.5 mm). 한 판에 3개씩이라 좋아졌다고 보지 않는다.
  - `--load-only` 3투어는 8/9 다. 집은 큐브는 모두 실었고, 실패 1건은 집기 전 태그 검출 실패다 (투어 2 큐브 2).
  - 영상은 `~/Jazzy/Isaac/logs/deliver/v4/full/deliver_video.mp4` 다.
  - 옛 정책과 나란히 놓은 집기·싣기 비교는 `~/Jazzy/Isaac/logs/deliver/v4/compare/` 에 있다.
  - 임무 노드의 기본 포트 8091 을 다른 프로그램이 쓰고 있으면 `run_deliver.sh ... --port 8093` 로 바꾼다.
- 2026-12-09 v8 (`config/deliver_basket_v8_verify.yaml`, 위 '가서 집기' 의 v8) 로 KPI 기준선 seed 1 과 같은 명령을 돌렸다. 3/3 싣고 3/3 놓음 (최대 1.99 cm), 안전 사건 0, sim 655.9 s (기준선 v4d 648.2 s) 다.
  - `--load-only` 3투어는 9/9 다 (첫 시도 집기 9/9, 싣기 오차 최대 12.2 mm, 손 안 기울기 0.002°).
  - 영상은 `~/Jazzy/Isaac/logs/deliver/v8/full_s1/deliver_video.mp4` 다. v4d (왼쪽) 와 나란히 놓은 집기·싣기 비교는 `~/Jazzy/Isaac/logs/deliver/v8/compare/` 의 `load_v4d_vs_v8.mp4`·`load_v4d_vs_v8_cube1_slow4x.mp4` 다.

### YOLO 데이터 (마스트 카메라, 3색 큐브, `config/deliver_basket_yolo.yaml`, 2026-11-22)

태그를 뗀 빨강·초록·파랑 큐브 (큐브 0·1·2 = YOLO 클래스 0·1·2, 크기·질량 그대로) 를 마스트 카메라 두 대 (1920×1200, 수평 90°) 로 찍고, 장면이 아는 정답으로 라벨을 자동으로 붙인다. 원자료 (영상·물체 마스크·정답 JSON) 를 먼저 남기고 YOLO 라벨은 변환으로 만든다.

```bash
cd ~/Jazzy/Autoware/autoware/src/manipulator/isaac_scenes
PY=~/Jazzy/Isaac/IsaacSim_6.1.0/python.sh
D=~/Jazzy/Isaac/data/yolo/pick_cube3_v1
# A 실전 분포. 투어 시험의 싣기 부분을 돌며 배포 때 카메라가 켜진 구간 (집기 직전 접은 자세 2 프레임 + 정책 중 30 Hz) 을 찍는다
$PY deliver_scene.py --mode test --scenario config/deliver_basket_yolo.yaml --tours 100 --load-only --real-tours 2 --interlock-tours 0 --capture $D/capture --headless --out <로그>
# B 무작위 장면. 정거장·큐브 자리·방해 물체·팔 자세·조명·재질·카메라 장착을 장면마다 바꿔 찍는다 (--dr-scan 이면 가라앉음 k 를 잰다)
$PY deliver_scene.py --mode probe --probe yolo_dr --scenario config/deliver_basket_yolo.yaml --dr-scenes 4104 --dr-k 14 --capture $D/capture --headless --out <로그>
# 원자료 → YOLO-pose 라벨·train/val/test 목록·data.yaml·stats·표본 (Kit 없음)
python3 pick/yolo_build.py --root $D [--kind pose|detect] [--samples 50]
# 학습 확인 (venv ~/Jazzy/Isaac/venvs/yolo, ultralytics 8.4.216)
~/Jazzy/Isaac/logs/yolo/y6/train_y6.sh $D
```

- 카메라는 `pick_scene.py` 가 `base_link` 아래 `mast_cam_{left,right}` 로 만들고 (장착값 `pick/pick_detect.mount`), 촬영은 `yolo_capture.CapturePerception` 이 같은 render product 에 `rgb` 와 `instance_segmentation_fast` annotator 를 붙여 한 프레임의 영상과 마스크를 함께 받는다. 큐브 prim 에는 semantic label (UsdSemantics LabelsAPI, `deliver_scene.py`) 이 붙어 있고, 라벨이 없는 팔·탁자·방해 물체는 마스크에서 배경이다.
- 라벨 규칙 (`pick/yolo_labels.py`, `pose4-top-cw-v2`). 상자는 마스크에서 보이는 부분의 tight 상자, 꼭짓점은 윗면 (world 위를 향한 면) 4개를 영상에서 가장 위부터 시계 방향 (flip_idx [0, 3, 2, 1]), 보임 2/1/0. 보이는 비율 ≥ 0.15 이고 보이는 화소 ≥ 40 이어야 넣는다.
- A 는 렌더가 물리보다 1–2 단계 늦어, 같은 집기의 앞 촬영 프레임 대비 큐브가 0.5 mm 넘게 움직인 프레임을 변환 때 뺀다. B 는 정거장별로 묶어 찍고 정거장이 바뀌면 첫 장면은 64 프레임 데우기만 한다. 장면을 바꾼 뒤 14 프레임 뒤에 찍는다.
- 2026-11-22 데이터셋 `pick_cube3_v1`. train 11,492장 (B 8,200 + A 학습 3,292), val 802장, test 1,710장 (A, 인스턴스 2,881). 분할은 A 투어 단위 (0–49 학습, 50–65 검증, 66–99 시험).
- 학습 확인 (yolo26n-pose, imgsz 1280, 0.7시간 = 19 에폭, A test). 상자 mAP50 0.995 (mAP50-95 0.987), pose mAP50 0.981, 다른 클래스로 맞힌 것 0/2,881, 재현율 2,862/2,881 (99.3%), 보이는 꼭짓점 오차 중앙값 1.03 px·90% 3.37 px. A test 는 A 학습과 같은 약국·조명이라 쉬운 시험이다.
- 남은 것. B 의 상자 분포가 A test 의 5–95% 범위를 덮는다는 기준과 B 빈 영상 비율 (15.2%, 기준 5–12%) 은 못 맞췄다 (context-notes 2026-11-22). YOLO → TF (PnP·두 카메라) 연결과 정책 폐루프는 다음 단계다 (2026-12-14 연결, 다음 절).

### 마커 없는 집기 (YOLO 윗면 꼭짓점, `config/deliver_basket_v4_yolo.yaml`, 2026-12-14)

배달 장면의 AprilTag 검출 자리에 YOLO 검출기를 끼워 태그 없는 큐브를 집는다. 정책 (v4d)·배치·바구니는 v4 그대로이고, 기본 시나리오 (`deliver_basket_v4.yaml`, 태그) 는 바꾸지 않았다.

```bash
cd ~/Jazzy/Autoware/autoware/src/manipulator/isaac_scenes
# 모델 내보내기 (한 번, CPU 로 됨). Isaac 파이썬에는 ultralytics 가 없어 TorchScript 로 돌린다 (torch 2.11 은 yolo venv 와 같다)
~/Jazzy/Isaac/venvs/yolo/bin/python -c "from ultralytics import YOLO; YOLO('<y6 best.pt>').export(format='torchscript', imgsz=(800, 1280), batch=2, device='cpu')"
# 집기 → 싣기 20투어 (큐브 60번)
~/Jazzy/Isaac/IsaacSim_6.1.0/python.sh deliver_scene.py --mode test --scenario config/deliver_basket_v4_yolo.yaml --tours 20 --load-only --seed 0 --headless --out <로그>
```

- 검출기 `pick/yolo_detect.py` (`YoloCubeDetector`, Kit 없음). 모델은 y6 (yolo26n-pose, `pick_cube3_v1`) 이고 1920×1200 을 1280×800 으로 줄여 넣는다. 출력은 후보 전부 (end-to-end 아님) 라 클래스마다 점수가 가장 높은 후보 하나를 쓴다. ultralytics predict 와 화면 안 꼭짓점이 같다. 장면 쪽은 `pick_scene.YoloPerception` 이고, 시나리오에 `perception.yolo` 가 있고 `appearance.tag: false` 이면 `deliver_scene.py` 가 이것을 쓴다. 모양은 `TagDetector` 와 같다 (큐브마다 `tag_id` 를 바꿔 끼움).
- 자세는 면 방식이다. 큐브가 탁자 위에 있으므로 윗면은 탁자 높이 (지도 `rooms.json`, 0.72 m) + 4.8 cm 수평면이다. 윗면 꼭짓점 4개의 광선을 그 면과 만나게 해서 중심 (네 점 평균 − 반 변) 과 yaw (네 변 방향) 를 낸다. 면 위 네 변·두 대각선 길이가 정사각형에서 6 mm 넘게 틀리면 그 카메라 검출은 버린다 (가림·잘못 잡은 꼭짓점). 정거장 탁자 높이가 여럿이면 시작을 거절한다.
- PnP 를 쓰지 않는 이유. YOLO 시험 사진 1,710장 (정답 자세 있음) 에서 PnP 중심 오차는 중앙 12–14 mm·p90 25–36 mm 였다. 4.8 cm 면을 0.8–1.7 m 에서 보니 꼭짓점 1 px 오차가 거리 2–3 cm 가 된다. 같은 사진에서 면 방식은 중앙 0.5–0.6 mm·p90 1.5–2.4 mm (거르기 없이) 다. 변 길이 거르기를 통과하는 비율은 팔을 접은 사진 96%·정책 중 92% 이고, 통과한 것의 최대 오차는 5.2·10.9 mm 다. 이 사진은 학습과 같은 약국·조명이다.
- 폐루프 결과 (2026-12-14, commit `4969a28`, seed 0, 처음 2투어 실제 도킹, 같은 조건 AprilTag 판과 비교). 판정 '마커 없는 집기 ≥ 90%' 는 결과 전에 고정했다.

  | 판 | 집기 성공 (다시 집기 포함) | 95% 구간 | 첫 시도 성공 | 싣기 | 집기 중 검출 오차 rms 중앙 |
  |---|---|---|---|---|---|
  | YOLO (태그 없는 큐브) | 59/60 = 98.3% ✅ | 91.1–100% | 57/60 | 58/60 | 5.1 mm |
  | AprilTag (태그 큐브) | 60/60 = 100% | 94.0–100% | 59/60 | 58/60 | 5.0 mm |

  - YOLO 실패 1개는 투어 11 큐브 1 이다. 팔을 접은 DETECT 에서 두 번 다 검출이 한 번도 없었다 (같은 자리에서 태그 판은 찾음). 정량지표 v1 의 태그 실패 2개와 같은 종류다.
  - 집기 하나의 검출 rms 가 20 mm 를 넘은 것이 YOLO 18/59·태그 9/60 이고, 태그 판은 모두 155.1–155.6·160.6–160.7 mm 의 같은 값이다. 같은 seed 의 1투어 시험에서 0.8 mm 였던 집기가 본 판에서 166.7 mm 로 나와 렌더 타이밍에 따라 바뀐다. 정량지표 v1 의 '초록 큐브 155–176 mm' 와 같은 현상으로 보고, 원인 (다시 켠 카메라의 묵은 영상으로 추정) 은 아직 확인하지 않았다. 이 집기들도 모두 성공했다.
  - 프레임 × 카메라 3,976 중 통과 2,404, 상자 없음 1,022 (정책 중 팔 가림 포함), 변 길이 거름 544, 꼭짓점 점수 6.
- 기록은 `~/Jazzy/Isaac/logs/yolo/pick1214/` 이다. 실행 `run_pick.sh`, 정리 `analyze.py` → `results.md`·`results.json`, 판 폴더 `yolo20`·`tag20`·`smoke` (1투어, 영상 프레임), 그림 `fig_yolo_detect.jpg`. 모델은 `~/Jazzy/Isaac/logs/yolo/y6/deploy/` 다.
- 한계. 큐브 3색만이고 약통 등 물건은 아직이다. 탁자 위에 놓인 물체만 된다 (면 가정). 웹 데모 (`run_web.sh`) 는 아직 태그 시나리오로만 돌려 봤다.

### 장애물 사진 (손 라벨링 연습용, `obstacle_capture.py`, 2026-11-29)

로봇 앞 카메라 시점 (높이 0.4–1.2 m, 아래로 0–25°, 수평 90°, 1280×720) 으로 장애물 9종을 찍고, 렌더러의 물체 마스크로 정답 상자를 자동으로 만든다. 사진은 사람이 손으로 라벨링하고, 정답지 (`answer_key/`) 는 채점용으로 따로 둔다.

```bash
cd ~/Jazzy/Autoware/autoware/src/manipulator/isaac_scenes
PY=~/Jazzy/Isaac/IsaacSim_6.1.0/python.sh
D=~/Jazzy/Isaac/data/obstacles/obstacle_v1
# 빈 공간 (바닥 판 + 360° 배경) 또는 병원 1층 실내 (hospital_site.usda, 방 12 + 열린 곳 3)
$PY obstacle_capture.py --mode empty --n 3000 --out $D --seed 0 --headless
$PY obstacle_capture.py --mode hospital --n 5000 --out $D --seed 1 --headless
# 정답 상자를 겹쳐 그린 표본, 클래스별 통계 (Kit 없음)
python3 obstacles/obstacle_sampler.py overlay $D/hospital --n 50
python3 obstacles/obstacle_sampler.py stats $D/hospital
# 한 번에 (빈 공간 → 병원 → 표본·통계, 설정 사본·commit 을 데이터셋에 남김): ~/Jazzy/Isaac/logs/obstacles/run_capture.sh 3000 5000
```

- 클래스 9개 (번호 순). wheelchair, bed, gurney, cart, chair (대기 의자·벤치 포함), trash_can, wet_floor_sign, water_dispenser, person.
  - 자산은 Isaac 병원 소품 12종과 사람 8명이다.
  - 병원 모드는 원래 있던 실내 가구에도 같은 라벨을 단다 (`config/obstacle_capture.yaml` 의 `interior_kinds`).
- 자산은 촬영 전용 `~/Jazzy/Isaac/assets/site_lib_obs` 에서 읽는다. 병원 소품 재질이 쓰는 MDL 모듈 (OmniUe4Base 등) 을 공용 `site_lib` 에 넣으면, 병원 장면 렌더가 바뀌어 태그 검출이 실패했다 (2026-11-29).
- 함정 (2026-11-29 smoke).
  - 타임라인 없이 `app.update()` 만 하면 annotator 가 비어, `rep.orchestrator.step` 으로 렌더한다.
  - instanceable 메시는 부모 라벨을 받지 못해, 형상 (Gprim) 마다 라벨을 단다.
  - 처음 렌더할 때 숨겨져 있던 prim 은 라벨이 잡히지 않는다. 그래서 쓰지 않는 장애물은 숨기지 않고 바닥 아래 (z −100) 에 둔다.
  - 사람 자산은 Reallusion 골격이라 Isaac 동작 애니메이션이 맞지 않는다. 그래서 `obstacles/make_person_pose.py` 로 팔을 내린 정지 자세를 만들어 묶는다.
  - 사람은 경계 상자 아래끝이 발보다 12–15 cm 낮아, 메시 아래끝으로 바닥에 맞춘다.
- 2026-11-29 데이터셋 `obstacle_v1`. 빈 공간 3,000장 (11분), 병원 5,000장 (58분), 정답 상자 33,229개, 클래스마다 1,978–10,677개다. 빈 화면 0, 장애물 없는 사진 0, 표본 50장 틀림 0. 자세한 내용은 데이터셋의 `README.md` 에 있다.

### 운반 물건 사진 (약통·약상자·주사기·바이알·메스 상자 + 큐브, `config/deliver_items_yolo.yaml`, 2026-11-30)

큐브 말고 병원 물건도 운반하려고 물건 5가지를 정하고, 손 라벨링 (상자 + 점, YOLO-pose) 할 마스트 카메라 사진을 찍는다. 촬영은 큐브 B 무작위 장면 촬영을 넓힌 것이고, 자동 정답지는 채점용으로 따로 둔다.

```bash
cd ~/Jazzy/Autoware/autoware/src/manipulator/isaac_scenes
PY=~/Jazzy/Isaac/IsaacSim_6.1.0/python.sh
# 자산 (한 번, GPU 안 씀). SimReady 약병·약상자·주사기 USD 층 (site_assets --extra, 받는 곳 site_lib_items) → 텍스처 → 크기 재기
python3 sitegen/items_assets.py
CUDA_VISIBLE_DEVICES="" $PY pick/items_inspect.py
# 촬영 (물건 시나리오, 촬영 세트 M) → 라벨링 묶음 (Kit 없음)
$PY deliver_scene.py --mode probe --probe yolo_dr --scenario config/deliver_items_yolo.yaml --dr-scenes 507 --dr-k 14 \
    --dr-arm-library ~/Jazzy/Isaac/data/yolo/pick_cube3_v1/capture/A/raw --capture <D>/capture --capture-set M --headless --out <D>
python3 pick/items_dataset.py --root <D> --samples 50
# 한 번에: bash ~/Jazzy/Isaac/logs/items/run_items.sh ~/Jazzy/Isaac/data/yolo/pick_items_v1 507
```

- 클래스 8개 (번호 순). cube_red, cube_green, cube_blue (pick_cube3_v1 과 같은 번호), pill_bottle, medicine_box, syringe, vial, scalpel_box.
  - 약병 (Medicine_B01–B04, 0.667배)·약상자 (Medicine_A03, 0.731배)·주사기 (Syringe_A01–A04, 길이 12 cm) 는 Isaac SimReady Hospital 자산 (CC BY 4.0) 이다. Medicine C 계열은 13.4 cm 주사 펜이라, Syringe_A05 는 두 끝에 모두 캡이 있어 바늘 쪽을 눈으로 못 가려 뺐다.
  - 바이알 4종·메스 상자 3종·약상자 3종은 직접 만든다 (`pick/items.py` 메시, `pick/item_art.py` 겉 그림). 낱개 메스는 평행 그리퍼로 집기 어려워 메스 상자로 했다.
- 물건 모델 (`pick/items.py`). 변형마다 쉬는 자세를 계산한다 (약통·바이알 세움, 상자는 넓은 면 아래, 주사기는 안정 롤 + 아래 볼록 껍질 기울기). 촬영에서는 보이기만 한다. `yolo_capture.ItemPool` 이 play 전에 prim 을 만들고 강체·충돌·관절을 끈다.
- 라벨 규칙 `items-pose4-v1` (점 자리 4, flip_idx [0, 3, 2, 1]). 큐브·상자류는 윗면 꼭짓점 4개 (큐브 규칙 그대로), 주사기는 0 = 바늘 쪽 끝·2 = 밀대 끝, 약통·바이알은 0 = 뚜껑 윗면 가운데. 넣음은 보이는 화소 ≥ 100 이고 보이는 비율 (물체 형상 점 투영 면적 대비) ≥ 0.25.
- 장면. 물건 1–4개 (클래스 겹치지 않음, 가운데가 두 카메라 화면 모두 안), 방해 물체 0–3, 빈 장면 2%. 나머지 (정거장·팔 자세·조명·덮개·카메라 장착 흔들림) 는 큐브 B 와 같다.
- 자산 함정 (2026-11-30).
  - SimReady 재질은 4K 범용 무늬 텍스처 (장당 12–24 MB, 1.3 GB) 를 참조한다. `sitegen/items_assets.py` 는 작은 그림·약 라벨 그림만 통째로 받고, 큰 무늬는 앞 512 KB 의 평균 색 단색 그림으로 바꾼다.
  - 공용 `site_lib` 에 11-29 받은 사람 몸 텍스처가 탁자 덮개 목록 (이름 규칙) 에 섞인다. 물건 시나리오는 exclude 에 people·characters 를 넣었다. 큐브 시나리오 (`deliver_basket_yolo.yaml`) 로 지금 다시 찍으면 같은 일이 생긴다.
- 2026-11-30 데이터셋 `~/Jazzy/Isaac/data/yolo/pick_items_v1`. 라벨링 사진 1,000장 (3묶음 334·334·332, 같은 장면 두 장은 같은 묶음), 보기 6장, 정답 라벨 1,962개 (클래스 212–270), 사진당 1.96개, 예상 라벨링 시간 묶음당 2.08–2.16시간. 상자 p99 1.13 px, 보이는 점 100% 가 마스크 2 px 안, 표본 50장 틀림 0. 라벨 0개 사진은 5.5% 로 기준 (5%) 을 못 맞췄다 (팔 가림 등 49장 + 빈 장면 6장). 자세한 내용은 데이터셋의 `README.md` 에 있다.

### 전체 검증 영상 (주행·앱·집기·싣기·운송·배달 + YOLO, 2026-12-05)

기능마다 한 판씩 실제로 돌려 주행, 앱 버튼과 계획, 팔 집기·싣기, 운송, 꺼내기·놓기 배달, 마스트 카메라 YOLO 인식을 mp4 로 남기고, 결과 전에 정한 기준으로 판정했다. 집기 인식은 AprilTag 그대로다. YOLO 는 판이 끝난 뒤 마스트 녹화에 돌려 보기만 한다 (제어에 안 씀).

```bash
cd ~/Jazzy/Isaac/logs/verify1205
bash run_r1.sh   # R1. 주행 시험 G1–G11 (NDT 측위, omni, 녹화) → 앱 지점 버튼 약국 → 입원실 A → 로비 (헤드리스 Chromium)
bash run_r2.sh   # R2. 바구니 배달 전체 (config/deliver_basket_v4_verify.yaml, 마스트 녹화 + 앱 화면 녹화)
bash make_videos.sh [R1 폴더|none] [R2 폴더|none] [출력 폴더]   # YOLO 오프라인 (GPU 약 2분) → V1–V4. Isaac 판이 끝난 뒤에만
python3 verify_report.py   # 판정표 verify.json·verify.md
```

- 실행기. run_r1.sh 는 `~/Jazzy/Isaac/logs/check1202/run_drive.sh <폴더> --ndt --planner omni --record --app "약국,입원실 A,로비"` 를, run_r2.sh 는 `~/Jazzy/Isaac/logs/deliver/run_deliver.sh <폴더> --mast --app watch` 를 부른다. 포트 8089·8091 은 밖의 프로그램이 써서 8093 과 ROS 도메인 77 을 쓴다.
- 이번에 더한 것.
  - 큐브 몸통을 YOLO 학습 색 (빨강·초록·파랑) 으로 칠하고 윗면 태그 판은 둔다 (`deliver_basket_v4_verify.yaml`). 약국·입원실 탁자에 운반 물건 5종을 보이기만 (물리 없음) 올린다.
  - `deliver_scene.py --mast` 는 집기·놓기 동안 마스트 카메라 두 대를 영상·물체 마스크와 함께 녹화한다. 회전 중과 켠 뒤 30 프레임은 빼고 6 step 마다 찍는다.
  - `app_rec.py` 는 헤드리스 Chromium (`~/Jazzy/Isaac/venvs/web`, playwright) 으로 진짜 goal_web 페이지를 열어 버튼을 누르거나 (click) 지켜보며 (watch) 화면을 sim 시각과 함께 남긴다.
  - `pick/mast_yolo_eval.py` 는 마스트 녹화에 items_y2 를 돌리고, 정답 (물체 마스크 + 학습과 같은 라벨 규칙) 과 짝지어 단계별 recall·혼동을 잰다.
  - `drive_video.py`·`verify_video.py` 가 V1–V4 를 만든다.
- 판정 (2026-12-05). 기준은 결과 전에 고정했고, 상세는 `~/Jazzy/Isaac/context-notes.md` 의 2026-12-05 절에 있다.

  | 항목 | 기준 | 결과 | 판정 |
  |---|---|---|---|
  | R1 주행 (NDT) | 11/11, MRM 0, 도착 ≤ 0.10 m · 2.5° | 11/11, MRM 0, 최대 0.0816 m · 1.93° | ✅ |
  | R1 앱 | 버튼 3번 모두 3 s 안 수락, 계획 선, '도착: 〈목적지〉', ≤ 0.10 m · 2.5° | 수락 ≤ 0.25 s, 도착 ≤ 4.9 cm · 1.62° | ✅ |
  | R2 배달 | 3/3 놓기, 놓기 ≤ 2.5 cm, 싣기·꺼내기 3/3, MRM 0 | 3/3, 최대 2.49 cm, 싣기·꺼내기 3/3, MRM 0 (집기 다시 하기 1번) | ✅ |
  | R2 도착 방향 | 구간마다 ≤ 2.5° | 최대 0.55° (같은 경로의 12-03 판은 26.2°) | ✅ |
  | R2 AprilTag | 집기마다 검출 ≥ 8번, rms ≤ 8 mm | 13–14번, 4.0–5.7 mm | ✅ |
  | R2 YOLO 물건 | 정지 프레임 recall ≥ 0.90 | 0.897 | ❌ |
  | R2 YOLO 큐브 | 팔 접힌 집기 프레임 recall ≥ 0.90 | 0.522 | ❌ |
  | R2 YOLO 혼동 | 물건 짝 중 다른 클래스 ≤ 3% | 14.5% (정지 프레임만 2.5%) | ❌ |

- YOLO 가 미달인 까닭. 가까이 멈춘 집기·놓기 프레임은 물건 recall 0.97–1.00, 혼동 1% 미만이다. 그러나 멀리서 움직이는 도킹 접근·떠남 프레임이 0.37–0.62, 혼동 16–31% 다. 큰 혼동은 약통 → 바이알 (멀리서 작게 보일 때), 초록 큐브 → 메스 상자 (태그 판 큐브는 학습 분포 밖), 메스 상자 → 약상자 (items_y2 의 알려진 한계) 다. YOLO 는 제어에 쓰지 않아 배달 판정과 따로 본다.
- 영상은 `~/Jazzy/Isaac/logs/verify1205/` 에 있다.
  - `V1_drive.mp4` (54 s). 주행 시험 11구간 (위 시점 + 3인칭). 위 시점에 계획 경로 (파랑)·자취 (초록)·목표를 긋고, 자막에 구간과 도착 오차를 쓴다 (8배속).
  - `V2_app.mp4` (59 s). 앱 버튼 3번을 2×2 (3인칭·위 시점·앱 화면·버튼 기록 표) 로 보인다. 버튼 누름 1 s 전부터 수락 2 s 뒤까지는 1배속, 나머지는 8배속이다.
  - `V3_deliver.mp4` (195 s). 배달 전체를 2×2 (3인칭·위 시점·앱 화면·마스트 YOLO) 로 보인다 (주행 8배속, 팔 2배속). 장면별로 `V3a_pick` (20 s), `V3b_load` (5 s), `V3c_transport` (5 s), `V3d_deliver` (25 s) 가 따로 있다.
  - `V4_yolo.mp4` (94 s). 마스트 카메라 프레임마다 YOLO 상자와 정답 상자 (맞힘 초록·놓침 빨강), 누적 recall.

## 정량지표 (v1)

배달 임무 달성표다. 정의서는 `autoware_isaac_interface/config/kpi/kpi_v1.yaml`, 판정기는 `kpi_judge` (Kit 없이 원본 로그를 읽는다) 이고, 기준은 2026-12-06 결과 전에 고정했다 (미달이어도 바꾸지 않는다). S1–S3 는 보고·시연용 배달 지표이고, B1–B5 는 논문용 결합 루프 지표로 정의만 해 두었다.

```bash
# 캠페인. seed 마다 새 판 폴더로 run_deliver.sh (마스트·앱 녹화 없음, 포트 8093·도메인 77, 임무 벽시계 상한 3000 s) → 판 판정 → MLflow 판 run.
# 판 사이에 이전 판 PGID·포트를 확인하고, 무효 판은 같은 seed 로 한 번 다시 돈다. 판당 약 17분. 판 사이에 멈추려면 <캠페인 폴더>/stop 을 만든다
~/Jazzy/Isaac/logs/kpi1206/run_campaign.sh ~/Jazzy/Isaac/logs/kpi1206/baseline --seeds 1-20
# 판정 다시 내기 (Kit 없음). 판 폴더에 kpi_run.json, 캠페인 폴더에 kpi.json·kpi.md
ros2 run autoware_isaac_interface kpi_judge <판 폴더>
ros2 run autoware_isaac_interface kpi_judge --no-write-run --campaign-out <캠페인 폴더> <판 폴더 …>
# MLflow 캠페인 run (venv ~/Jazzy/Isaac/venvs/mlflow). 이 저장소 루트에서 실행해야 git commit 이 박힌다
~/Jazzy/Isaac/venvs/mlflow/bin/python autoware_isaac_interface/tools/kpi_mlflow.py campaign <캠페인 폴더>
# 요약 그림 (물건별 결과 격자 + 놓기 오차 점 그림)
python3 ~/Jazzy/Isaac/logs/kpi1206/kpi_summary.py <캠페인 폴더>
```

- 측정 조건 (기준선). 시나리오 `isaac_scenes/config/deliver_basket_v4_verify.yaml` (집기 정책 v4d, 약국에서 큐브 3개를 바구니에 싣고 입원실 A·B·C 탁자에 놓기) 를 Nav2 제어기 + omni 계획기로 돈다 (배달 지도의 `road_lanes.yaml` 로 바깥 도로 우측통행이 켜져 있다). 측위·도킹은 정답이고 꺼내기는 정답 큐브 자세를 쓴다. 그래서 정차 오차는 이 수치에 들어가지 않는다. seed 1–20 은 큐브 배치 (cube_jitter 반경 0.45–0.55 m·방위 ±15°·yaw ±45°) 와 집기 들기 목표 (학습 LiftGoalCommand 규칙) 를 바꾸고, 둘 다 학습 분포 안이다. 코드는 commit `f1126db` 다.
- 판정 규칙. 물건 성공은 목적지 탁자에 놓였고 (장면 판정) 놓기 오차가 0.025 m 이하이며 그 판에 MRM·떨어뜨림·FAULT 가 없는 것이다. 분모는 시나리오의 계획 물건 수 (판당 3) 다. 성공률은 Clopper-Pearson 95% 구간을 같이 쓴다. 무효 판 (Isaac rc 가 0·143 이 아님, 장면 앱 준비 전 종료, 지도 적재 실패, 포트 충돌) 은 같은 seed 로 한 번 다시 돈다. 충돌은 배달 장면에 감지 장치가 없어 v1 에서 재지 않는다.
- 달성표 (2026-12-06 기준선, 유효 20판, 무효 0).

  | 지표 | 목표 | 결과 | 판정 |
  |---|---|---|---|
  | S1 임무 성공률 (물건 단위) | ≥ 57/60 | 57/60 = 95.0%, 95% 구간 86.1–99.0% | ✅ |
  | S2 물건당 시간 (sim) | 보고만 | 221.7 s (판 중앙값 216.2 s, p95 290.0 s). 주행 118.9·집기 41.1·싣기 9.0·꺼내기 9.0·놓기 39.8·그 밖 3.8 s | - |
  | S3 안전 사건 | 0 | MRM 0, 떨어뜨림 0, FAULT 0 | ✅ |
  | B1 정차 오차 분포 ε(p) | 목표 5곳 × 30 정차 (NDT), μ ≠ 0·비등방이면 go | 측정 전 | - |
  | B2 실제 정차에서 집기 성공률 | ≥ 95%, 100회 이상 | 측정 전 (참고로 10-25 옛 정책 27/30) | - |
  | B3 실측 DR 대 지금 넓은 DR | 같은 정차 분포에서 성공률 비열등 (−1%p 안) + 싣기·놓기 정밀도 개선 | 측정 전 | - |
  | B4 정차 목표 고르기 (E[S] 최대) | 성공률 차이의 95% 구간이 0 위 (목표당 30 정차 이상) | 측정 전 | - |
  | B5 루프 수렴 | 3회 안 목표 변화 ≤ 2 cm, 성공률 변화 ≤ 1%p | 측정 전 | - |

- 실패 3개.
  - 집기에서 큐브를 검출하지 못함 2개. seed 4 물건 1 (빨강 큐브 → 입원실 A) 과 seed 19 물건 2 (초록 큐브 → 입원실 B) 다. 팔을 접은 DETECT 에서 2.0 s 안에 마스트 카메라 태그 검출이 한 번도 없었고 (`isaac_scenes/pick/pick_fsm.py`), 다시 시도 1번도 같았다. 두 큐브 모두 접힌 팔 바로 앞에 놓여 있어 팔이 시야를 가렸을 수 있다 (마스트 녹화를 끈 판이라 확인 못 함). 두 판 모두 나머지 두 물건은 배달했다.
  - 놓기 오차 초과 1개. seed 16 물건 3 (파랑 큐브 → 입원실 C) 29.5 mm 다. 장면의 놓기 판정 (3 cm·10°) 으로는 놓였다.
- 진단. 다시 집기 4번, 놓기 오차 중앙값 16.9 mm·p95 22.2 mm·최대 29.5 mm, 싣기 오차 중앙값 10.3 mm·최대 17.7 mm, 도킹 최소 틈 0.0513 m, 구간 도착 최대 0.0447 m·0.58°, 임무 시간 상한에 걸린 판 0.
- 읽는 법.
  - S1 은 목표에 딱 맞췄다. 실패가 하나 더 있었으면 미달이고, 95% 하한이 86.1% 라 성공률이 95% 이상이라고 통계로 말할 수는 없다.
  - 놓기 오차가 15–23 mm 에 몰려 있어 2.5 cm 기준과의 여유가 p95 기준 약 3 mm 다.
  - 태그 검출 rms 가 12-05 R2 기준 (≤ 8 mm) 을 넘은 집기가 검출이 있던 58개 중 11개다 (58개 중앙값 4.8 mm). 8개는 초록 큐브의 155–176 mm 이고, 나머지 3개는 23.1 mm (파랑, 다시 집기)·38.9 mm (초록, 다시 집기)·8.3 mm (초록) 다. 11개 모두 집기에 성공했고, 원인은 아직 보지 않았다.
- 기록.
  - MLflow experiment `project-issac` (id 37). 판 run `kpi_v1/seed01`–`kpi_v1/seed20` 과 캠페인 run `kpi_v1/campaign` (`434adb6fb84e41729ea3a05a1a460978`) 이다. run_type eval, score (판은 그 판 물건 성공률, 캠페인은 S1), git_commit, 시나리오·정책 sha256 이 붙는다.
  - HF 에는 올리지 않았다 (2026-12-06 사용자 결정). 좌표는 `path:` + sha256 이라 hf_* 태그가 없고, 규약 검사에서 '데이터 좌표 없음' 이 나는 것은 이 결정 때문이다.
  - 원본·판정·영상은 `~/Jazzy/Isaac/logs/kpi1206/baseline/` 에 있다. 캠페인 판정 `kpi.md`·`kpi.json`, 요약 그림 `kpi_summary.png`, 판 판정 `seedNN/kpi_run.json`, 영상 `seed01/deliver_video.mp4` (성공 판, 190 s) 와 실패 판 `seed04`·`seed16`·`seed19` 의 `deliver_video.mp4` (166·191·163 s) 다.
- 다음 (12-06 사용자 결정 순서). 같은 지표를 현실 조건 (NDT 측위·실제 정차) 에서 잰 뒤 결합 루프 (B1–B5) 로 간다.
