#!/usr/bin/env bash
# 주어진 학습 프로세스 (PID) 가 끝나기를 기다린 뒤 R3 학습 단계들을 차례로 돌리는 스크립트. 단계 하나가 실패하면 멈춘다
# 실행: setsid nohup bash run_r3_chain.sh <기다릴 PID 또는 0> "<단계1>" "<단계2>" ... > <로그> 2>&1 < /dev/null &
# 단계는 run_train.sh 인자 문자열이다. 예: "Marker 1 2000 .*_rb_gt_s1"
set -u
WAIT=${1:?기다릴 PID (없으면 0)}
shift
HERE=$(dirname "$(readlink -f "$0")")
while [ "$WAIT" != 0 ] && [ -e "/proc/$WAIT" ]; do sleep 30; done
for step in "$@"; do
    echo "$(date '+%F %T') START $step"
    # shellcheck disable=SC2086
    bash "$HERE/run_train.sh" $step || { echo "$(date '+%F %T') BLOCKED $step"; exit 1; }
done
echo "$(date '+%F %T') CHAIN DONE"
