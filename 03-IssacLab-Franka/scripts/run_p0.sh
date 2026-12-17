#!/usr/bin/env bash
# P0 장면 앱 등가 평가. 같은 체크포인트를 GPU 0.01×2 (기준), CPU 0.01×2, CPU 1/60×1, CPU 1/120×2 로 평가 seed 101·102 에서 돌린다
# 실행: setsid nohup bash run_p0.sh <checkpoint> > ~/Jazzy/Isaac/logs/pick/p0/run.out 2>&1 < /dev/null &
set -u
CK=${1:?checkpoint}
LAB=$HOME/Jazzy/Isaac/IsaacLab
OUT=$HOME/Jazzy/Isaac/logs/pick/p0
N=${N:-1024}
mkdir -p "$OUT"
cd "$LAB" || exit 99
declare -A CFG=([gpuA]="--device cuda:0" [cpuA]="--device cpu" [cpuB]="--device cpu --sim_dt 0.0166666667 --decimation 1"
                [cpuC]="--device cpu --sim_dt 0.00833333333 --decimation 2")
for name in gpuA cpuA cpuB cpuC; do
    for s in 101 102; do
        st=$(date +%s)
        # shellcheck disable=SC2086
        ./isaaclab.sh -p ../franka_mm_lab/scripts/eval_rb.py --checkpoint "$CK" --seed "$s" --num_envs "$N" --conditions p0 ${CFG[$name]} \
            --csv "$OUT/${name}_s${s}_{cond}.csv" > "$OUT/${name}_s${s}.log" 2>&1
        rc=$?
        echo "$(date '+%F %T') ${name}_s${s} rc=$rc $(( $(date +%s) - st ))s" | tee -a "$OUT/summary.txt"
        grep "^EVAL cond" "$OUT/${name}_s${s}.log" >> "$OUT/summary.txt"
        [ $rc -eq 0 ] || { echo "BLOCKED ${name}_s${s}" | tee -a "$OUT/summary.txt"; exit 1; }
    done
done
echo "$(date '+%F %T') P0 DONE" | tee -a "$OUT/summary.txt"
