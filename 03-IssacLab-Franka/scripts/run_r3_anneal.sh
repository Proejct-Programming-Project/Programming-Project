#!/usr/bin/env bash
# R3 3안 (끝 구간 annealing). 첫 시도 정책 6개의 마지막 체크포인트 사본에서 행동 std 를 1.0 이하로 자르고 entropy_coef 0 으로 1000 it 씩 더 학습한다 (차례로 한 줄)
# 실행: setsid nohup bash run_r3_anneal.sh > ~/Jazzy/Isaac/logs/train/anneal.out 2>&1 < /dev/null &
set -u
LAB=$HOME/Jazzy/Isaac/IsaacLab
OUT=$HOME/Jazzy/Isaac/logs/train
ITERS=1000
mkdir -p "$OUT"
cd "$LAB" || exit 99
# 첫 시도 run (entropy 0.006). 정답 3000 it, 마커는 같은 seed 정답에서 이어 2000 it
GT_RUNS=(2026-10-24_17-54-36_rb_gt_s1 2026-10-24_18-21-55_rb_gt_s2 2026-10-24_20-03-59_rb_gt_s3)
MK_RUNS=(2026-10-24_19-14-31_rb_marker_ft_s1 2026-10-24_19-38-01_rb_marker_ft_s2 2026-10-24_21-11-58_rb_marker_ft_s3)
EXP=logs/rsl_rl/lift_ridgeback_gt
train() {
    local name=$1 task=$2 seed=$3 run=$4 ck=$5 s rc
    s=$(date +%s)
    # 원래 run 은 그대로 두고 사본 폴더 <run>_std1 에서 이어 학습한다 (2안은 std 가 50 it 에 0.06 씩만 줄었다)
    CUDA_VISIBLE_DEVICES="" ./_isaac_sim/python.sh ../franka_mm_lab/scripts/reset_std.py --src "$EXP/$run/$ck" --dst "$EXP/${run}_std1/$ck" 2>&1 \
        | grep "^RESET" | sed "s/^/$name /" | tee -a "$OUT/summary.txt"
    [ -f "$EXP/${run}_std1/$ck" ] || { echo "$(date '+%F %T') BLOCKED reset $name" | tee -a "$OUT/summary.txt"; exit 1; }
    ./isaaclab.sh -p ../franka_mm_lab/scripts/rsl_rl/train.py --task "FrankaMM-Lift-Ridgeback-$task-v0" --seed "$seed" \
        --max_iterations "$ITERS" --run_name "$name" --experiment_name lift_ridgeback_gt --resume --load_run "${run}_std1" --checkpoint "$ck" \
        agent.algorithm.entropy_coef=0.0 > "$OUT/$name.log" 2>&1
    rc=$?
    echo "$(date '+%F %T') $name rc=$rc $(( $(date +%s) - s ))s from ${run}_std1/$ck" | tee -a "$OUT/summary.txt"
    [ $rc -eq 0 ] || { echo "$(date '+%F %T') BLOCKED $name" | tee -a "$OUT/summary.txt"; exit 1; }
}
for t in 1 2 3; do
    train "rb_gt_s$t" GT "$t" "${GT_RUNS[$((t - 1))]}" model_2999.pt
done
for t in 1 2 3; do
    train "rb_marker_ft_s$t" Marker "$t" "${MK_RUNS[$((t - 1))]}" model_4998.pt
done
echo "$(date '+%F %T') ANNEAL DONE" | tee -a "$OUT/summary.txt"
