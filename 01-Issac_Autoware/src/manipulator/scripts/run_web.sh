#!/bin/bash
# 서버 웹 데모 실행: Isaac 배달 장면 (화면 없이, 실시간 화면) → Autoware (배달 지도, nav2, RViz 끔, goal_web 웹 화면·이동·배달 버튼) 을 setsid 로 띄우고 PGID 를 남긴 뒤 이 스크립트만 끝난다 (SSH 를 끊어도 남는다)
# 사용: run_web.sh <로그폴더> [--scenario <yaml>] [--port 8093] [--domain 77] [--seed 1] [--fast] [--hours 12] [--launch-args "a:=b c:=d"]
#   --fast        주행 L2 (1.4 m/s, 12-09 판정 통과). 기본은 L0 (0.83 m/s, 지금 기본값)
#   --hours       Isaac 상한 시간 (넘으면 timeout 이 끈다)
#   경로 바꾸기   ISAAC_SIM (기본 ~/Jazzy/Isaac/IsaacSim_6.1.0), MAPS (기본 ~/Jazzy/Autoware/maps), AW_WS (기본 이 저장소의 작업공간)
# 끄기: stop_web.sh <로그폴더>.  노트북에서 보기: ssh -N -L 8093:127.0.0.1:8093 <사용자>@<서버> 를 켜 두고 브라우저 http://localhost:8093/
set -u
usage() { sed -n 2,7p "$0" | sed 's/^# \{0,1\}//'; exit 2; }
[ $# -ge 1 ] || usage
case "$1" in -h|--help) usage ;; esac
OUT=$(realpath -m "$1"); shift
HERE=$(dirname "$(readlink -f "$0")")
REPO=$(dirname "$HERE")                                 # src/manipulator
AW_WS=${AW_WS:-$(cd "$REPO/../.." && pwd)}              # Autoware 작업공간 (src/manipulator 의 두 단계 위)
ISAAC_SIM=${ISAAC_SIM:-$HOME/Jazzy/Isaac/IsaacSim_6.1.0}
MAPS=${MAPS:-$HOME/Jazzy/Autoware/maps}
SCN=$REPO/isaac_scenes/config/deliver_basket_v4_verify.yaml; PORT=8093; DOMAIN=77; SEED=1; FAST=0; HOURS=12; LARGS=
while [ $# -gt 0 ]; do
  case "$1" in
    --scenario) SCN=$(realpath -m "$2"); shift 2 ;;
    --port) PORT=$2; shift 2 ;;
    --domain) DOMAIN=$2; shift 2 ;;
    --seed) SEED=$2; shift 2 ;;
    --fast) FAST=1; shift ;;
    --hours) HOURS=$2; shift 2 ;;
    --launch-args) LARGS=$2; shift 2 ;;
    -h|--help) usage ;;
    *) echo "모르는 인자 $1"; usage ;;
  esac
done
MAP=$MAPS/hospital_site_deliver
say() { echo "[web] $(date +%T) $*"; }
fail() { say "실패: $*"; say "띄운 것을 끈다 (stop_web.sh)"; "$HERE/stop_web.sh" "$OUT"; exit 1; }

# 0) 미리 확인 (모자라면 아무것도 띄우지 않는다)
for f in "$ISAAC_SIM/python.sh" "$AW_WS/install/local_setup.bash" "$MAP/drive_goals.yaml" "$SCN"; do
  [ -e "$f" ] || { say "없다: $f (docs/server_web_demo.md 의 설치를 먼저)"; exit 1; }
done
if ss -ltn "sport = :$PORT" 2>/dev/null | grep -q LISTEN; then say "포트 $PORT 를 이미 누가 쓴다 (--port 로 바꾼다)"; exit 1; fi
for g in "$OUT/isaac/pgid" "$OUT/autoware_pgid"; do
  if [ -f "$g" ] && kill -0 -- -"$(cat "$g")" 2>/dev/null; then say "$OUT 에 아직 도는 판이 있다 (stop_web.sh $OUT 먼저)"; exit 1; fi
done
command -v nvidia-smi > /dev/null && nvidia-smi --query-gpu=name,driver_version,memory.used,memory.total --format=csv,noheader \
  | sed 's/^/[web] GPU /'

export ROS_DISTRO=jazzy RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_DOMAIN_ID=$DOMAIN
DDS=$HOME/Setting/DDS/cyclonedds.xml; [ -f "$DDS" ] || DDS=$HERE/cyclonedds_local.xml  # 이 컴퓨터 안 (127.0.0.1) 만 쓰는 설정
export CYCLONEDDS_URI=file://$DDS
export RCUTILS_CONSOLE_OUTPUT_FORMAT='[{severity}] [{name}]: {message}'
unset DISPLAY  # 화면 없이 (서버와 같게)
set +u
source /opt/ros/jazzy/setup.bash
source "$AW_WS/install/local_setup.bash" > /dev/null 2>&1
set -u
mkdir -p "$OUT/isaac" "$OUT/live" "$OUT/jobs"
echo "$0 $*" > "$OUT/runner_cmd.txt"
say "로그 $OUT (도메인 $DOMAIN, 포트 $PORT, 시나리오 $(basename "$SCN"), seed $SEED, 주행 $([ $FAST = 1 ] && echo L2 || echo L0), DDS $DDS)"

# 1) Isaac 배달 장면 (headless + live). 비대화형 셸이라 setsid 가 fork 하지 않아 $! 가 새 프로세스 그룹 리더 (PGID) 다
{ echo "cmd: python.sh deliver_scene.py ..."; echo "git: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null)"; date '+start %F %T'; } > "$OUT/isaac/cmd.txt"
(cd "$REPO/isaac_scenes" && exec setsid timeout -k 60 "$((HOURS * 3600))" "$ISAAC_SIM/python.sh" deliver_scene.py --mode ros --ros2 --no-tf \
  --headless --live "$OUT/live" --scenario "$SCN" --seed "$SEED" > "$OUT/isaac/run.log" 2>&1 < /dev/null) &
echo $! > "$OUT/isaac/pgid"
IPG=$(cat "$OUT/isaac/pgid")
say "① Isaac 띄움 (PGID $IPG). 준비를 기다린다 (첫 실행은 셰이더 캐시로 10분 넘게 걸릴 수 있다, 로그 $OUT/isaac/run.log)"
for i in $(seq 1 1800); do
  grep -q "\[deliver_scene\] ready" "$OUT/isaac/run.log" 2>/dev/null && break
  kill -0 -- -"$IPG" 2>/dev/null || fail "Isaac 이 준비 전에 끝났다 ($OUT/isaac/run.log 끝: $(tail -n 3 "$OUT/isaac/run.log" | tr '\n' ' '))"
  sleep 1
done
grep -q "\[deliver_scene\] ready" "$OUT/isaac/run.log" || fail "Isaac 이 30분 안에 준비되지 않았다"
say "① Isaac 준비 ${i}s"

# 2) Autoware (goal_web 은 런치가 함께 띄운다. 127.0.0.1 에만 묶는다 → SSH 터널로 연다)
L=(simulator_type:=isaac map_path:="$MAP" rviz:=false controller:=nav2 planner:=omni goal_web_port:="$PORT"
   goal_web_live:="$OUT/live/live.jpg" goal_web_deliver_scenario:="$SCN" goal_web_job_dir:="$OUT/jobs")
[ "$FAST" = "1" ] && L+=(nav2_controller:=rpp drive_speed:=1.4 wz_inplace:=0.84 wz_drive:=1.18)
# shellcheck disable=SC2206
[ -n "$LARGS" ] && L+=($LARGS)
setsid ros2 launch autoware_launch e2e_simulator.launch.xml "${L[@]}" > "$OUT/autoware.log" 2>&1 < /dev/null &
LPG=$!
echo "$LPG" > "$OUT/autoware_pgid"
say "② Autoware 띄움 (PGID $LPG). 지도 적재를 기다린다"
for i in $(seq 1 300); do
  grep -q "Succeeded to load lanelet2_map" "$OUT/autoware.log" 2>/dev/null && break
  kill -0 "$LPG" 2>/dev/null || fail "Autoware 가 지도 적재 전에 끝났다 ($OUT/autoware.log)"
  sleep 1
done
grep -q "Succeeded to load lanelet2_map" "$OUT/autoware.log" || fail "Autoware 가 5분 안에 지도를 적재하지 못했다"
say "② Autoware 지도 적재 ${i}s"

# 3) goal_web 이 측위까지 준비됐는지
for i in $(seq 1 300); do
  python3 -I -c "import json,sys,urllib.request; s=json.load(urllib.request.urlopen('http://127.0.0.1:$PORT/api/state', timeout=2)); sys.exit(0 if s.get('ready') else 1)" \
    2>/dev/null && break
  kill -0 "$LPG" 2>/dev/null || fail "Autoware 가 goal_web 준비 전에 끝났다"
  sleep 1
done
python3 -I -c "import json,sys,urllib.request; s=json.load(urllib.request.urlopen('http://127.0.0.1:$PORT/api/state', timeout=2)); sys.exit(0 if s.get('ready') else 1)" \
  2>/dev/null || fail "goal_web 이 5분 안에 준비되지 않았다 ($OUT/autoware.log 의 goal_web 줄)"
say "③ goal_web 준비 ${i}s"
cat <<EOF
[web] ---------------------------------------------------------------------------
[web] 준비 끝. 이 터미널 (SSH) 을 닫아도 Isaac·Autoware 는 남는다.
[web] 노트북에서:  ssh -N -L $PORT:127.0.0.1:$PORT <사용자>@<서버>   (켜 둔 채)
[web]            브라우저 http://localhost:$PORT/
[web] 서버에서 바로: http://127.0.0.1:$PORT/
[web] 로그:  Isaac $OUT/isaac/run.log · Autoware $OUT/autoware.log · 배달 일 $OUT/jobs/
[web] 끄기:  $HERE/stop_web.sh $OUT
[web] ---------------------------------------------------------------------------
EOF
