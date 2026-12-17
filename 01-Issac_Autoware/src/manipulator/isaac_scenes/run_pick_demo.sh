#!/bin/bash
# '가서 집기' 데모. 도메인 77 에서 ① Isaac 장면 (pick_scene ros) ② Autoware (hospital_freespace, controller:=nav2) ③ 임무 노드 (pick_mission) 를
# 차례로 띄우고, 끝나면 (또는 Ctrl-C) 자기가 띄운 프로세스 그룹만 정리한다
# 사용: run_pick_demo.sh [--truth|--ndt] [--view] [--detect] [--trials N] [--starts "S0 G3 G5"] [--watch] [--interlock-test] [--record] [--out DIR]
#   --truth (기본) 정답 측위, --ndt NDT 측위 (Isaac LiDAR). --view 면 Isaac 창과 RViz 를 켠다. --detect 면 마스트 카메라 실제 태그 검출로 집는다
#   (기본은 정답 TF). --watch 면 목표·AUTO 는 RViz 로 직접 하고 도착 뒤 팔만 자동이다. --record 면 3인칭 영상 (video.mp4) 을 남긴다.
#   로그는 ~/Jazzy/Isaac/logs/pick/demo/<시각>/
set -u
MODE=truth; VIEW=0; DETECT=""; TRIALS=1; STARTS="S0"; WATCH=""; INTERLOCK=""; RECORD=""
OUT=$HOME/Jazzy/Isaac/logs/pick/demo/$(date +%Y%m%d_%H%M%S)
while [ $# -gt 0 ]; do
  case $1 in
    --truth) MODE=truth ;;
    --ndt) MODE=ndt ;;
    --view) VIEW=1 ;;
    --detect) DETECT="--detect" ;;
    --trials) TRIALS=$2; shift ;;
    --starts) STARTS=$2; shift ;;
    --watch) WATCH="--watch" ;;
    --interlock-test) INTERLOCK="--interlock-test" ;;
    --record) RECORD=1 ;;
    --out) OUT=$2; shift ;;
    *) echo "모르는 인자 $1"; exit 2 ;;
  esac
  shift
done
WS=$HOME/Jazzy/Autoware/autoware
HERE=$WS/src/manipulator/isaac_scenes
MAPDIR=$HOME/Jazzy/Autoware/maps/hospital_freespace
E2E_ARGS="controller:=nav2"
[ "$MODE" = ndt ] && E2E_ARGS="$E2E_ARGS localization_mode:=ndt"
HEADLESS="--headless"; RVIZ="rviz:=false"
[ "$VIEW" = 1 ] && { HEADLESS=""; RVIZ="rviz:=true"; }
export ROS_DISTRO=jazzy RMW_IMPLEMENTATION=rmw_cyclonedds_cpp CYCLONEDDS_URI=file://$HOME/Setting/DDS/cyclonedds.xml
export RCUTILS_CONSOLE_OUTPUT_FORMAT='[{severity}] [{name}]: {message}'
set +u  # ROS setup 파일은 정의 안 된 변수를 읽는다
source /opt/ros/jazzy/setup.bash
source $WS/install/local_setup.bash > /dev/null
set -u
export ROS_DOMAIN_ID=77
mkdir -p "$OUT"
echo "[demo] $(date +%T) 측위 $MODE, 검출 ${DETECT:-정답 TF}, 출발 '$STARTS' × $TRIALS ${WATCH:+(watch)}, 로그 $OUT (ROS_DOMAIN_ID=$ROS_DOMAIN_ID)"

IPG=; LPG=; MPG=
cleanup() {
  trap - EXIT INT TERM
  [ -n "$MPG" ] && kill -INT -- -$MPG 2>/dev/null && sleep 3
  [ -n "$LPG" ] && kill -INT -- -$LPG 2>/dev/null && sleep 12
  [ -n "$IPG" ] && kill -TERM -- -$IPG 2>/dev/null
  [ -n "$LPG" ] && kill -KILL -- -$LPG 2>/dev/null
  [ -n "$MPG" ] && kill -KILL -- -$MPG 2>/dev/null
  sleep 3
  [ -n "$IPG" ] && kill -KILL -- -$IPG 2>/dev/null
  echo "[demo] $(date +%T) 정리 끝 (남은 노드 $(ros2 node list 2>/dev/null | wc -l))"
}
trap cleanup EXIT INT TERM

cd "$HERE" || exit 1
# ① Isaac 장면 (원점 출발, 관절 뿌리는 시나리오 정차 자세)
setsid ~/Jazzy/Isaac/IsaacSim_6.1.0/python.sh pick_scene.py --mode ros --scenario config/pick_g2.yaml --ros2 --no-tf --lidar \
  --spawn 0 0 0 $HEADLESS $DETECT ${RECORD:+--record "$OUT/frames"} > "$OUT/isaac.log" 2>&1 &
IPG=$!
for i in $(seq 1 600); do
  grep -q "\[pick_scene\] ready" "$OUT/isaac.log" && break
  kill -0 $IPG 2>/dev/null || { echo "[demo] Isaac 이 준비 전에 끝났다"; tail -5 "$OUT/isaac.log"; exit 1; }
  sleep 1
done
echo "[demo] ① Isaac 준비 ${i}s"
# ② Autoware
setsid ros2 launch autoware_launch e2e_simulator.launch.xml simulator_type:=isaac map_path:=$MAPDIR $RVIZ $E2E_ARGS \
  > "$OUT/autoware.log" 2>&1 &
LPG=$!
S=
for i in $(seq 1 90); do
  S=$(timeout 3 ros2 topic echo --once /api/localization/initialization_state 2>/dev/null | grep -m1 'state:' | awk '{print $2}')
  [ "$S" = "3" ] && break
  sleep 2
done
[ "$S" = "3" ] || { echo "[demo] 측위가 INITIALIZED 되지 않았다"; exit 1; }
sleep 5
echo "[demo] ② Autoware 준비 ($(date +%T))"
# ③ 임무 노드
# shellcheck disable=SC2086
setsid ros2 run autoware_isaac_interface pick_mission --scenario "$HERE/config/pick_g2.yaml" --trials "$TRIALS" --starts $STARTS \
  --out-dir "$OUT" $WATCH $INTERLOCK > "$OUT/mission.log" 2>&1 &
MPG=$!
echo "[demo] ③ 임무 노드 시작 (로그 $OUT/mission.log)"
wait $MPG
echo "[demo] $(date +%T) 임무 노드 끝 $(grep -a '^\[pick_mission\] 요약' "$OUT/mission.log" | cut -c1-300)"
if [ -n "$RECORD" ] && [ -d "$OUT/frames" ]; then
  ffmpeg -loglevel error -y -framerate 30 -i "$OUT/frames/%06d.jpg" -c:v libx264 -pix_fmt yuv420p -crf 23 "$OUT/video.mp4" \
    && echo "[demo] 영상 $OUT/video.mp4 ($(ls "$OUT/frames" | wc -l) 프레임)"
fi
