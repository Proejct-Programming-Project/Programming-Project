#!/usr/bin/env bash
# E2 예비 실험. seed 4–11 마다 정답 정책을 v0·v1 로 번갈아 400 it 학습해 '갇힘' (it 399 들기 보상 < 6) 수를 비교한다.
# v1 seed 4·5 는 std 추이를 보려고 처음부터 1500 it 까지 한 번에 돈다 (이어 학습하면 curriculum 이 다시 시작한다)
# 실행: setsid nohup bash run_e2.sh > ~/Jazzy/Isaac/logs/train_e2/run.out 2>&1 < /dev/null &
set -u
LAB=$HOME/Jazzy/Isaac/IsaacLab
OUT=$HOME/Jazzy/Isaac/logs/train_e2
mkdir -p "$OUT"
cd "$LAB" || exit 99
for seed in 4 5 6 7 8 9 10 11; do
    for ver in v0 v1; do
        iters=400
        if [ "$ver" = v1 ] && [ "$seed" -le 5 ]; then iters=1500; fi
        name="${ver}_s${seed}"
        s=$(date +%s)
        ./isaaclab.sh -p ../franka_mm_lab/scripts/rsl_rl/train.py --task "FrankaMM-Lift-Ridgeback-GT-$ver" --seed "$seed" \
            --max_iterations "$iters" --run_name "$name" --experiment_name lift_ridgeback_e2 > "$OUT/$name.log" 2>&1
        rc=$?
        echo "$(date '+%F %T') $name rc=$rc $(( $(date +%s) - s ))s" | tee -a "$OUT/summary.txt"
        [ $rc -eq 0 ] || { echo "$(date '+%F %T') BLOCKED $name" | tee -a "$OUT/summary.txt"; exit 1; }
    done
done
echo "$(date '+%F %T') E2 DONE" | tee -a "$OUT/summary.txt"
