#!/bin/bash
# run_web.sh 로 띄운 배달 일·Autoware·Isaac 을 남겨 둔 PGID 로만 끈다 (그룹 안에 기대한 프로세스가 있을 때만. 일 KILL, Autoware INT → 12 s → KILL, Isaac TERM → 60 s → KILL)
# 사용: stop_web.sh <로그폴더>
set -u
[ $# -eq 1 ] || { echo "사용: stop_web.sh <로그폴더>"; exit 2; }
OUT=$(realpath -m "$1")
stop_group() {  # $1 PGID, $2 그룹 안에 있어야 할 명령 글자, $3 첫 신호, $4 기다릴 초
  local pg=$1
  if ! ps -o args= -g "$pg" 2>/dev/null | grep -q -- "$2"; then echo "[web] PGID $pg 에 '$2' 가 없다 (이미 꺼졌거나 다른 그룹) → 건너뜀"; return; fi
  kill -"$3" -- -"$pg" 2>/dev/null
  for i in $(seq 1 "$4"); do kill -0 -- -"$pg" 2>/dev/null || { echo "[web] PGID $pg ($2) 끝 (${i}s)"; return; }; sleep 1; done
  kill -KILL -- -"$pg" 2>/dev/null && echo "[web] PGID $pg ($2) 강제 종료"
}
for f in "$OUT"/jobs/*.pgid; do  # 배달 일 (임무 노드는 INT·TERM 을 무시한다)
  [ -f "$f" ] && stop_group "$(cat "$f")" "deliver_mission" KILL 5
done
[ -f "$OUT/autoware_pgid" ] && stop_group "$(cat "$OUT/autoware_pgid")" "ros2 launch" INT 12
[ -f "$OUT/isaac/pgid" ] && stop_group "$(cat "$OUT/isaac/pgid")" "deliver_scene" TERM 60
echo "[web] 정리 끝"
