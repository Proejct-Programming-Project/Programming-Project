#!/usr/bin/env bash
# Ridgeback 들기 정책 하나를 학습하고 결과 줄을 남기는 스크립트 (태스크 GT 또는 Marker, seed, iteration, 선택으로 이어 학습할 정답 run)
# 실행: setsid nohup bash run_train.sh <GT|Marker> <seed> <iterations> [이어 학습할 run 정규식] > <로그> 2>&1 < /dev/null &
# 이어 학습은 같은 실험 폴더 run 의 마지막 체크포인트에서 시작하고, 로그도 그 폴더에 run 이름 rb_<kind>_ft_s<seed> 로 남긴다
# 환경 변수. VER 태스크 버전 (v0 기본), EXP 실험 폴더 (v0 lift_ridgeback_gt, v1 lift_ridgeback_v1), LOGDIR 로그 폴더, EXTRA hydra 덮어쓰기
set -u
KIND=${1:?GT 또는 Marker}
SEED=${2:?seed}
ITERS=${3:-3000}
INIT_RUN=${4:-}
LAB=$HOME/Jazzy/Isaac/IsaacLab
VER=${VER:-v0}
if [ "$VER" = v0 ]; then EXP=${EXP:-lift_ridgeback_gt}; else EXP=${EXP:-lift_ridgeback_$VER}; fi
OUT=${LOGDIR:-$HOME/Jazzy/Isaac/logs/train}
EXTRA=${EXTRA:-}
mkdir -p "$OUT"
cd "$LAB" || exit 99
name="rb_${KIND,,}_s${SEED}"
extra=()
if [ -n "$INIT_RUN" ]; then
    name="rb_${KIND,,}_ft_s${SEED}"
    extra=(--resume --load_run "$INIT_RUN" --checkpoint "model_.*.pt")
fi
s=$(date +%s)
# shellcheck disable=SC2086
./isaaclab.sh -p ../franka_mm_lab/scripts/rsl_rl/train.py --task "FrankaMM-Lift-Ridgeback-${KIND}-${VER}" --seed "$SEED" \
    --max_iterations "$ITERS" --run_name "$name" --experiment_name "$EXP" "${extra[@]}" $EXTRA > "$OUT/$name.log" 2>&1
rc=$?
echo "$(date '+%F %T') $name rc=$rc $(( $(date +%s) - s ))s" | tee -a "$OUT/summary.txt"
exit $rc
