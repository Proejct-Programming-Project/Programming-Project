#!/usr/bin/env bash
# R1 학습 없는 민감도를 파일럿 (seed 0) → 관문 → 본 실행 (seed 1·2·3) → 분석 순서로 돌리는 스크립트. 관문이 깨지면 멈춘다
# 고정한 사본 (git worktree) 의 패키지·스크립트로 돌려 실행 중 저장소를 고쳐도 영향을 받지 않는다
# 실행: setsid nohup bash run_r1.sh <사본 경로> > ~/Jazzy/Isaac/logs/r1/run.out 2>&1 < /dev/null &
set -u
SNAP=${1:?사본 경로가 필요하다}
LAB=$HOME/Jazzy/Isaac/IsaacLab
OUT=$HOME/Jazzy/Isaac/logs/r1
R0=$HOME/Jazzy/Isaac/logs/r0
CK=logs/rsl_rl/lift_cube_franka/2026-10-11_15-28-44/model_1499.pt
export PYTHONPATH=$SNAP/source/franka_mm
mkdir -p "$OUT"
cd "$LAB" || exit 99

log() { echo "$(date '+%F %T') $*" | tee -a "$OUT/summary.txt"; }

run_eval() {  # seed, 조건 묶음, 파일 접두
    local s rc
    s=$(date +%s)
    ./_isaac_sim/python.sh "$SNAP/scripts/eval_lift.py" --seed "$1" --conditions "$2" --checkpoint "$CK" \
        --csv "$OUT/$3_s$1_{cond}.csv" > "$OUT/$3_s$1.log" 2>&1
    rc=$?
    log "$3 s$1 rc=$rc $(( $(date +%s) - s ))s"
    grep "^EVAL" "$OUT/$3_s$1.log" >> "$OUT/summary.txt"
    return $rc
}

where=$(CUDA_VISIBLE_DEVICES="" ./_isaac_sim/python.sh -c "import franka_mm; print(franka_mm.__file__)" 2>/dev/null | tail -1)
log "START snapshot $(git -C "$SNAP" rev-parse --short HEAD), franka_mm from $where"
case "$where" in "$SNAP"/*) ;; *) log "BLOCKED franka_mm is not loaded from the snapshot"; exit 1 ;; esac

run_eval 0 pilot pilot || { log "BLOCKED pilot eval"; exit 1; }
CUDA_VISIBLE_DEVICES="" ./_isaac_sim/python.sh "$SNAP/scripts/r1_analyze.py" "$OUT/pilot_s0_*.csv" --pilot 2>&1 \
    | grep -v "Warp CUDA" | tee -a "$OUT/summary.txt"
[ "${PIPESTATUS[0]}" -eq 0 ] || { log "BLOCKED pilot gates"; exit 1; }

for s in 1 2 3; do
    run_eval "$s" r1 r1 || { log "BLOCKED r1 s$s"; exit 1; }
done

# R0 우리 태스크 성공률 (CSV 7번째 열 success 의 평균) 을 V5 에 넘긴다
r0s=""
for s in 1 2; do
    r0s="$r0s s$s=$(awk -F, 'NR > 1 { t += $7; n++ } END { printf "%.6f", t / n }' "$R0/ours_s$s.csv")"
done
log "R0$r0s"
CUDA_VISIBLE_DEVICES="" ./_isaac_sim/python.sh "$SNAP/scripts/r1_analyze.py" "$OUT/r1_s*_*.csv" --r0 $r0s \
    --out "$OUT/summary.json" > "$OUT/analysis.txt" 2>&1
log "analysis rc=$? (analysis.txt, summary.json)"
log "DONE"
