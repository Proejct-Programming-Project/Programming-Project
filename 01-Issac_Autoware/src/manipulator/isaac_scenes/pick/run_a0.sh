#!/bin/bash
# A0 시험. 도메인 77 에서 병원 Isaac (pick_scene ros, 탁자, 접은 팔, LiDAR) + e2e (hospital_freespace, controller:=nav2) 를 띄우고
# 출발 3곳을 돌아가며 N 회 set_pose → drive_test (G2 정차 목표 하나) 를 돌린 뒤 자기가 띄운 PGID 로만 정리한다
# 사용: run_a0.sh <truth|ndt> <table|notable> [회수=3] [출력=~/Jazzy/Isaac/logs/pick/a0/<모드>_<탁자>]
#   APP=manual 이면 장면 앱을 manual_control.py (탁자 없음) 로 띄운다 (S0 주행 회귀). ONLY=S0 처럼 출발점 이름을 고를 수 있다
set -u
MODE=$1; TABLE=$2; N=${3:-3}
OUT=${4:-$HOME/Jazzy/Isaac/logs/pick/a0/${MODE}_${TABLE}}
WS=$HOME/Jazzy/Autoware/autoware
HERE=$WS/src/manipulator/isaac_scenes
MAPDIR=$HOME/Jazzy/Autoware/maps/hospital_freespace
STARTS=("S0 0.0 0.0 0.0" "G3 -7.5 10.25 180.0" "G5 -16.5 4.2 0.0")  # 출발점 (병원 원점, 북서 홀, 서쪽 복도)
E2E_ARGS="controller:=nav2"
[ "$MODE" = ndt ] && E2E_ARGS="$E2E_ARGS localization_mode:=ndt"
SCENE_ARGS="--no-cube"
[ "$TABLE" = notable ] && SCENE_ARGS="--no-table"
APP=${APP:-pick}
if [ "$APP" = manual ]; then SCENE_PY=manual_control.py; READY="\[manual_control\]"; SCENE_ARGS=""
else SCENE_PY="pick_scene.py --mode ros"; READY="\[pick_scene\] ready"; fi
export ROS_DISTRO=jazzy RMW_IMPLEMENTATION=rmw_cyclonedds_cpp CYCLONEDDS_URI=file://$HOME/Setting/DDS/cyclonedds.xml
export RCUTILS_CONSOLE_OUTPUT_FORMAT='[{severity}] [{name}]: {message}'
set +u  # ROS setup 파일은 정의 안 된 변수를 읽는다
source /opt/ros/jazzy/setup.bash
source $WS/install/local_setup.bash
set -u
export ROS_DOMAIN_ID=77
mkdir -p "$OUT/runs"
echo "[a0] $(date +%T) mode=$MODE table=$TABLE n=$N out=$OUT ROS_DOMAIN_ID=$ROS_DOMAIN_ID e2e='$E2E_ARGS' app=$APP scene='$SCENE_ARGS' only=${ONLY:-}"

# 목표 파일. hospital_freespace drive_goals.yaml 에 시나리오 Autoware 목표 (pick_g2.yaml stop.goal_gap) 하나만 남긴다
python3 - "$MAPDIR/drive_goals.yaml" "$HERE/config/pick_g2.yaml" "$OUT/a0_goals.yaml" "$HERE/pick" <<'EOF' || exit 1
import math, sys
import yaml
sys.path.insert(0, sys.argv[4])
import pick_geometry as pg
base, sc = yaml.safe_load(open(sys.argv[1])), yaml.safe_load(open(sys.argv[2]))
t, s = sc["table"], sc["stop"]
x, y, yaw = pg.stop_pose_for(pg.Table(t["center"], t["yaw_deg"], *t["size"]), s.get("goal_gap", s["gap"]), s["lateral"], s["heading_deg"])
base.update(names=["G2"], goals=[[round(x, 4), round(y, 4), round(math.degrees(yaw), 3)]])
for k in ("spawn", "narrow_passages"):
    base.pop(k, None)
yaml.safe_dump(base, open(sys.argv[3], "w"), sort_keys=False, allow_unicode=True)
print(f"[a0] 목표 G2 ({x:.4f}, {y:.4f}, {math.degrees(yaw):.2f}°)")
EOF

IPG=; LPG=
cleanup() {
  [ -n "$LPG" ] && kill -INT -- -$LPG 2>/dev/null && sleep 12
  [ -n "$IPG" ] && kill -TERM -- -$IPG 2>/dev/null
  [ -n "$LPG" ] && kill -KILL -- -$LPG 2>/dev/null
  sleep 3
  [ -n "$IPG" ] && kill -KILL -- -$IPG 2>/dev/null
  echo "[a0] $(date +%T) 정리 끝 (남은 노드 $(ros2 node list 2>/dev/null | wc -l))"
}
trap cleanup EXIT

cd "$HERE" || exit 1
setsid ~/Jazzy/Isaac/IsaacSim_6.1.0/python.sh $SCENE_PY --ros2 --no-tf --lidar --headless --spawn 0 0 0 $SCENE_ARGS \
  > "$OUT/isaac.log" 2>&1 &
IPG=$!
for i in $(seq 1 600); do
  grep -q "$READY" "$OUT/isaac.log" && break
  kill -0 $IPG 2>/dev/null || { echo "[a0] Isaac 이 준비 전에 끝났다"; tail -5 "$OUT/isaac.log"; exit 1; }
  sleep 1
done
echo "[a0] Isaac 준비 ${i}s. $(grep -m1 '\[arm\]' "$OUT/isaac.log" | cut -c1-120)"
setsid ros2 launch autoware_launch e2e_simulator.launch.xml simulator_type:=isaac map_path:=$MAPDIR rviz:=false $E2E_ARGS \
  > "$OUT/autoware.log" 2>&1 &
LPG=$!
for i in $(seq 1 90); do
  S=$(timeout 3 ros2 topic echo --once /api/localization/initialization_state 2>/dev/null | grep -m1 'state:' | awk '{print $2}')
  [ "$S" = "3" ] && break
  sleep 2
done
[ "$S" = "3" ] || { echo "[a0] 측위가 INITIALIZED 되지 않았다"; exit 1; }
sleep 5
echo "[a0] $(date +%T) Autoware 준비"

for k in $(seq 1 "$N"); do
  for st in "${STARTS[@]}"; do
    set -- $st
    [ -n "${ONLY:-}" ] && [ "$1" != "$ONLY" ] && continue
    RUN=$OUT/runs/${k}_$1
    mkdir -p "$RUN"
    ros2 run autoware_isaac_interface set_pose "$2" "$3" "$4" > "$RUN/set_pose.log" 2>&1
    rc=$?
    tail -1 "$RUN/set_pose.log"
    [ $rc -eq 0 ] || { echo "[a0] $k $1 출발점에 두지 못함 (rc $rc) → 건너뜀"; continue; }
    ros2 run autoware_isaac_interface drive_test --goals-file "$OUT/a0_goals.yaml" --timeout 240 --out-dir "$RUN" > "$RUN/drive.log" 2>&1
    echo "[a0] $(date +%T) $k $1 drive_test rc $? $(grep -a -m1 '^\[drive_test\] arrived' "$RUN/drive.log")"
  done
done
echo "[a0] $(date +%T) 모두 끝"
