#!/usr/bin/env bash
# R3 평가. 정답 정책 (rb_gt_s1–3) 과 마커 정책 (rb_marker_ft_s1–3) 의 마지막 체크포인트를 평가 seed 101·102 의 main 조건과
# 정차 방향 ±40° 의 harsh 조건으로 차례로 돌린다. 실행: setsid nohup bash run_r3_eval.sh > ~/Jazzy/Isaac/logs/r3/run.out 2>&1 < /dev/null &
# 환경 변수. EXP 실험 폴더 (기본 lift_ridgeback_gt), TASK 평가 태스크 (기본 Marker-v0), OUT 결과 폴더
set -u
LAB=$HOME/Jazzy/Isaac/IsaacLab
EXP=${EXP:-lift_ridgeback_gt}
TASK=${TASK:-FrankaMM-Lift-Ridgeback-Marker-v0}
OUT=${OUT:-$HOME/Jazzy/Isaac/logs/r3}
mkdir -p "$OUT"
cd "$LAB" || exit 99
log() { echo "$(date '+%F %T') $*" | tee -a "$OUT/summary.txt"; }
for kind in gt marker_ft; do
    for t in 1 2 3; do
        run=$(ls -d logs/rsl_rl/$EXP/*_rb_${kind}_s$t 2>/dev/null | tail -1)
        [ -n "$run" ] || { log "BLOCKED no run rb_${kind}_s$t"; exit 1; }
        ck=$(ls "$run"/model_*.pt | sort -V | tail -1)
        tag="${kind%_ft}_t$t"
        for s in 101 102; do
            for set in main harsh; do
                extra=()
                name="${tag}_s${s}"
                if [ "$set" = harsh ]; then extra=(--conditions harsh --heading_deg 40); name="${tag}_h_s${s}"; fi
                st=$(date +%s)
                ./isaaclab.sh -p ../franka_mm_lab/scripts/eval_rb.py --task "$TASK" --checkpoint "$ck" --seed "$s" "${extra[@]}" \
                    --csv "$OUT/${name}_{cond}.csv" > "$OUT/$name.log" 2>&1
                rc=$?
                log "$name rc=$rc $(( $(date +%s) - st ))s ck=$ck"
                grep "^EVAL cond" "$OUT/$name.log" >> "$OUT/summary.txt"
                [ $rc -eq 0 ] || { log "BLOCKED $name"; exit 1; }
            done
        done
    done
done
log "DONE"
