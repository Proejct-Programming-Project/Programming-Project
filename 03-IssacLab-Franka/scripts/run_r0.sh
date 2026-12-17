#!/usr/bin/env bash
# R0 호환 평가 (우리 태스크·contrib 태스크 × seed 1·2) 를 차례로 돌리고 요약을 남기는 스크립트
# 실행 (어디서든): setsid nohup bash run_r0.sh > ~/Jazzy/Isaac/logs/r0/run.out 2>&1 < /dev/null &
set -u
LAB=$HOME/Jazzy/Isaac/IsaacLab
OUT=$HOME/Jazzy/Isaac/logs/r0
CK=logs/rsl_rl/lift_cube_franka/2026-10-11_15-28-44/model_1499.pt
mkdir -p "$OUT"
cd "$LAB" || exit 99
for seed in 1 2; do
    for task in FrankaMM-Lift-Cube-ContribEval-v0 IsaacContrib-Lift-Cube-Franka; do
        tag=ours
        [ "$task" = IsaacContrib-Lift-Cube-Franka ] && tag=contrib
        s=$(date +%s)
        ./isaaclab.sh -p ../franka_mm_lab/scripts/eval_lift.py --task "$task" --seed "$seed" \
            --checkpoint "$CK" --csv "$OUT/${tag}_s${seed}.csv" > "$OUT/${tag}_s${seed}.log" 2>&1
        rc=$?
        echo "$(date '+%F %T') $tag s$seed rc=$rc $(( $(date +%s) - s ))s" | tee -a "$OUT/summary.txt"
        grep "^EVAL" "$OUT/${tag}_s${seed}.log" | tee -a "$OUT/summary.txt"
    done
done
echo "DONE" | tee -a "$OUT/summary.txt"
