#!/usr/bin/env bash
# 떨림 고치기 (J 계획). 3안 마커 정책을 기준으로 평가하고, v2b (그리퍼 연속값 변화 벌점) → v2c (v2b + 그리퍼 std 1.0 + 뒤집기 횟수 벌점) →
# v3 (v2c + env 안 자르기 + 팔 행동 변화 벌점) 순서로 이어 학습·평가·판정하고, 판마다 같은 장면 영상과 그때까지 판들의 비교 영상 (video_jitter.sh) 을 남긴다.
# v2 (뒤집기 횟수 벌점만)·v2b·v2c 는 J1 실패, v3 는 떨어뜨려 일찍 끝내기로 실패 (2026-11-29). v4 는 처음부터 다시 학습 (정답 TF GT_ITERS → 마커 MK_ITERS).
# v4b (v4 + 그리퍼 히스테리시스 ±1) → v4c (v4b + action_rate 끝값 −0.5) 는 v4 마커에서 차례로 이어 학습하고, 히스테리시스가 든 Marker-v4b 과제에서 평가한다.
# v5 (2026-12-08) 는 다시 처음부터 (손가락 effort F*, 히스테리시스 ±1, 첫 step 포함 action_rate, joint_vel 끝값 −2.0). v5a = 정답 GT_ITERS → 마커 MK_ITERS,
# v5 = v5a 에서 이어 학습 (action_rate 끝값 −1.0, 붕괴 감시), v5L = v5 를 래치로 평가 (G1, 기준 = v5 평가). v5 뒤에 base·v4d·v5 비교 영상을 만든다.
# v6 (2026-12-08, v5 실패 뒤) 은 v4d 에서 이어 학습 (들린 뒤 그리퍼 잠금, 손가락 70 N, 팔 관절 가속 벌점 −1e-6 → ACC_END, 붕괴 감시).
# 판정 기준 = 배포 정책 m5/base (쥐기 지표 열 있는 eval), S1 기준 = m5/v4d. v6r = 다시 하기 한 판 (역시 v4d 에서, 끝 무게 V6R_ACC_END).
# v6 은 잠긴 손가락 쏠림으로 들기 보상이 꺼져 BLOCKED (12-08). v6r 은 그 보상의 닫힘을 두 손가락 합으로 보는 Marker-v6r 과제다 (사용자 결정).
# v7 (12-08, v6r 판정 실패 뒤 사용자 결정) 은 v6r + 깊이 조건 잠금 + 팔 목표 가속 한계 (Marker-v7) 다. 출발점은 탐침 P1 이 고른 V7_FROM (v4d|v6r).
# v8 (12-09, 사용자 결정 '정책은 접근만, 쥐기는 정해진 동작') 은 평가 전용이다. v4d 가중치 (v8.ck = v4d.ck) 를 넘겨받기 core 로 감싼 Marker-v8 과제를
# 평가·영상 (base·v4d·v8)·보고·판정 (기준 m5/base, S1 기준 m5/v4d) 하고, 다시 하기는 없다.
# 실행: setsid nohup bash run_jitter.sh <학습 seed 1|2|3> [base v2b v2c v3 v4 v4b v4c v4d v5a v5 v5L v6 v6r v7 v8] > <로그> 2>&1 < /dev/null &
# 평가는 모두 Marker-v0 과제 (래퍼 ±10 자르기 = 장면 앱 규칙) 에서 seed 101 main 조건으로 돌려 에피소드끼리 짝을 맞춘다.
# 환경 변수. ITERS 이어 학습 it 수 (기본 1000), STOP_ON_FAIL 판정 실패면 멈춤 (기본 1, s2·s3 재현은 0), V3_FROM v3 시작 판 (기본 v2c),
# ACC_END v6·v7 가속 끝 무게 (기본 −0.001), V6R_ACC_END v6r 가속 끝 무게 (v6r 에 꼭 준다. 다시 하기 규칙: −0.00025 또는 −0.004),
# V7_FROM v7 이어 학습 시작 판 (v4d 또는 v6r, v7 에 꼭 준다)
set -u
T=$1
shift
STAGES=${*:-base v2b v2c v3}
ITERS=${ITERS:-1000}
STOP_ON_FAIL=${STOP_ON_FAIL:-1}
V3_FROM=${V3_FROM:-v2c}
GT_ITERS=${GT_ITERS:-3000}
MK_ITERS=${MK_ITERS:-2000}
SEED=101
LAB=$HOME/Jazzy/Isaac/IsaacLab
SCRIPTS=$HOME/Jazzy/Isaac/franka_mm_lab/scripts
OUT=$HOME/Jazzy/Isaac/logs/jitter/s$T
mkdir -p "$OUT"
cd "$LAB" || exit 99
log() { echo "$(date '+%F %T') $*" | tee -a "$OUT/summary.txt"; }
blocked() { log "BLOCKED $*"; exit 1; }
last_ck() { ls "$1"/model_*.pt 2>/dev/null | sort -V | tail -1; }

if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; then
    blocked "GPU busy: $(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | tr '\n' ' ')"
fi
base_run=$(ls -d logs/rsl_rl/lift_ridgeback_gt/*_rb_marker_ft_s$T 2>/dev/null | tail -1)
[ -n "$base_run" ] || blocked "no 3안 marker run for s$T"
BASE_CK=$(last_ck "$base_run")
log "START s$T stages=[$STAGES] iters=$ITERS base=$BASE_CK"

eval_task() {  # 판 → 평가·영상 과제. 히스테리시스 판은 그 규칙이 든 과제 (env 안 자르기라 다른 물리는 v0 와 같다). v5 갈래는 손가락 effort 도 그 과제 값
    case $1 in
        v4b | v4c | v4d) echo FrankaMM-Lift-Ridgeback-Marker-v4b ;;
        v5a | v5 | v5L) echo "FrankaMM-Lift-Ridgeback-Marker-$1" ;;
        v6 | v6r | v7 | v8) echo "FrankaMM-Lift-Ridgeback-Marker-$1" ;;
        *) echo FrankaMM-Lift-Ridgeback-Marker-v0 ;;
    esac
}

evaluate() {  # evaluate <이름> <체크포인트>
    local name=$1 ck=$2 st
    mkdir -p "$OUT/$name"
    case $name in v4b | v4c | v4d | v5a | v5 | v8) echo "hyst 1.0" ;; v5L) echo "latch 1.0" ;; v6 | v6r | v7) echo "liftlock 1.0" ;; *) echo sign ;; esac \
        > "$OUT/$name/gripper_rule.txt"
    st=$(date +%s)
    ./isaaclab.sh -p "$SCRIPTS/eval_rb.py" --task "$(eval_task "$name")" --checkpoint "$ck" --seed $SEED \
        --csv "$OUT/$name/eval_{cond}.csv" --dump_traj 299 > "$OUT/$name/eval.log" 2>&1
    local rc=$?
    log "eval $name rc=$rc $(( $(date +%s) - st ))s ck=$ck"
    grep "^EVAL cond" "$OUT/$name/eval.log" | tee -a "$OUT/summary.txt"
    [ $rc -eq 0 ] || blocked "eval $name"
}

train() {  # train <v2|v2b|v2c|v3> <시작 체크포인트> → TRAINED_CK
    local stage=$1 src=$2 exp=lift_ridgeback_$1 st run
    local src_dir="logs/rsl_rl/$exp/src_${stage}_s$T"
    mkdir -p "$src_dir"
    if [ "$stage" = v2c ]; then  # 그리퍼 std 를 1.0 으로 다시 키운 사본 (v2b 끝 0.29 면 부호를 바꾸는 표본이 약 0.07%)
        CUDA_VISIBLE_DEVICES="" ./_isaac_sim/python.sh "$SCRIPTS/reset_std.py" --src "$src" --dst "$src_dir/$(basename "$src")" \
            --max_std 99 --set_std 7=1.0 2>&1 | grep "^RESET" | tee -a "$OUT/summary.txt"
        [ -f "$src_dir/$(basename "$src")" ] || blocked "reset_std $src"
    else
        cp "$src" "$src_dir/" || blocked "copy $src"
    fi
    st=$(date +%s)
    ./isaaclab.sh -p "$SCRIPTS/rsl_rl/train.py" --task "FrankaMM-Lift-Ridgeback-Marker-$stage" --seed "$T" --max_iterations "$ITERS" \
        --run_name "rb_${stage}_s$T" --resume --load_run "src_${stage}_s$T" --checkpoint "$(basename "$src")" \
        agent.algorithm.entropy_coef=0.0 > "$OUT/train_$stage.log" 2>&1
    local rc=$?
    run=$(ls -d logs/rsl_rl/$exp/*_rb_${stage}_s$T 2>/dev/null | tail -1)
    TRAINED_CK=$(last_ck "$run")
    log "train $stage rc=$rc $(( $(date +%s) - st ))s from $src -> $TRAINED_CK"
    grep -E "Mean action std|Episode_Reward/(lifting_object|gripper_toggle|gripper_rate|action_rate|joint_vel)|Curriculum" "$OUT/train_$stage.log" | tail -8 | tee -a "$OUT/summary.txt"
    [ $rc -eq 0 ] && [ -n "$TRAINED_CK" ] || blocked "train $stage"
}

watch_v5() {  # v5 이어 학습 붕괴 감시. 끝에 action_rate 무게 −1.0 이고 들기 보상 (초당) ≥ 10 이어야 한다
    local w l
    w=$(grep "Curriculum/penalties/weight" "$OUT/train_v5.log" | tail -1 | awk '{print $2}')
    l=$(grep "Episode_Reward/lifting_object" "$OUT/train_v5.log" | tail -1 | awk '{print $2}')
    log "v5 watch: action_rate weight ${w:-none}, lifting_object ${l:-none}"
    python3 -c "import sys; sys.exit(0 if abs(float('${w:-0}') + 1.0) < 1e-6 and float('${l:-0}') >= 10.0 else 1)" ||
        blocked "v5 collapse watch (weight ${w:-none}, lifting ${l:-none})"
}

train_v6() {  # train_v6 <v6|v6r|v7> <가속 끝 무게> [시작 판, 기본 v4d] → TRAINED_CK. 시작 판 체크포인트에서 이어 학습 (Marker-<판> 과제, 끝 무게는 hydra 로 덮어씀)
    local stage=$1 acc_end=$2 exp=lift_ridgeback_v6 st rc run src
    src=$(cat "$OUT/${3:-v4d}.ck")
    local src_dir="logs/rsl_rl/$exp/src_${stage}_s$T"
    mkdir -p "$src_dir"
    cp "$src" "$src_dir/" || blocked "copy $src"
    st=$(date +%s)
    ./isaaclab.sh -p "$SCRIPTS/rsl_rl/train.py" --task "FrankaMM-Lift-Ridgeback-Marker-$stage" --seed "$T" --max_iterations "$ITERS" \
        --run_name "rb_${stage}_s$T" --resume --load_run "src_${stage}_s$T" --checkpoint "$(basename "$src")" \
        agent.algorithm.entropy_coef=0.0 "env.curriculum.arm_acc_ramp.params.end_weight=$acc_end" > "$OUT/train_$stage.log" 2>&1
    rc=$?
    run=$(ls -d logs/rsl_rl/$exp/*_rb_${stage}_s$T 2>/dev/null | tail -1)
    TRAINED_CK=$(last_ck "$run")
    log "train $stage rc=$rc $(( $(date +%s) - st ))s from $src acc_end $acc_end -> $TRAINED_CK"
    grep -E "Mean action std|Episode_Reward/(lifting_object|action_rate|joint_vel|arm_acc|object_drop_penalty)|Curriculum" "$OUT/train_$stage.log" \
        | tail -9 | tee -a "$OUT/summary.txt"
    [ $rc -eq 0 ] && [ -n "$TRAINED_CK" ] || blocked "train $stage"
}

watch_v6() {  # watch_v6 <판> <가속 끝 무게>. 학습 끝에 가속 무게가 끝값 (로그는 소수 4자리라 6e-5 안) 이고 들기 보상 (초당) ≥ 10 이어야 한다.
    # 실패면 1 을 돌려주고, 부르는 쪽이 그 판의 평가·영상을 남긴 뒤 멈춘다 (판마다 영상)
    local w l
    w=$(grep "Curriculum/arm_acc_ramp/weight" "$OUT/train_$1.log" | tail -1 | awk '{print $2}')
    l=$(grep "Episode_Reward/lifting_object" "$OUT/train_$1.log" | tail -1 | awk '{print $2}')
    log "$1 watch: arm_acc weight ${w:-none} (end $2), lifting_object ${l:-none}"
    python3 -c "import sys; sys.exit(0 if abs(float('${w:-0}') - float('$2')) < 6e-5 and float('${l:-0}') >= 10.0 else 1)" && return 0
    log "$1 collapse watch FAIL (weight ${w:-none}, lifting ${l:-none})"
    return 1
}

train_v5a() {  # 처음부터. 정답 TF GT_ITERS it → 두 램프 (action_rate −0.1, joint_vel −2.0) 가 끝값에 닿았는지 확인 → 같은 run 에서 마커 MK_ITERS it → TRAINED_CK
    local exp=lift_ridgeback_v5a st rc run ck wa wj
    st=$(date +%s)
    ./isaaclab.sh -p "$SCRIPTS/rsl_rl/train.py" --task FrankaMM-Lift-Ridgeback-GT-v5 --seed "$T" --max_iterations "$GT_ITERS" \
        --run_name "rb_v5_gt_s$T" > "$OUT/train_v5_gt.log" 2>&1
    rc=$?
    run=$(ls -d logs/rsl_rl/$exp/*_rb_v5_gt_s$T 2>/dev/null | tail -1)
    ck=$(last_ck "$run")
    wa=$(grep "Curriculum/action_rate_ramp/weight" "$OUT/train_v5_gt.log" | tail -1 | awk '{print $2}')
    wj=$(grep "Curriculum/joint_vel_ramp/weight" "$OUT/train_v5_gt.log" | tail -1 | awk '{print $2}')
    log "train v5 gt rc=$rc $(( $(date +%s) - st ))s -> $ck (action_rate weight $wa, joint_vel weight $wj)"
    grep -E "Mean action std|Episode_Reward/(lifting_object|action_rate|joint_vel|object_drop_penalty)|Curriculum" "$OUT/train_v5_gt.log" | tail -9 | tee -a "$OUT/summary.txt"
    [ $rc -eq 0 ] && [ -n "$ck" ] || blocked "train v5 gt"
    python3 -c "import sys; sys.exit(0 if abs(float('${wa:-0}') + 0.1) < 1e-6 and abs(float('${wj:-0}') + 2.0) < 1e-6 else 1)" ||
        blocked "v5 gt ramps not done (action_rate ${wa:-none}, joint_vel ${wj:-none})"
    st=$(date +%s)
    ./isaaclab.sh -p "$SCRIPTS/rsl_rl/train.py" --task FrankaMM-Lift-Ridgeback-Marker-v5a --seed "$T" --max_iterations "$MK_ITERS" \
        --run_name "rb_v5a_marker_s$T" --resume --load_run "$(basename "$run")" --checkpoint "$(basename "$ck")" > "$OUT/train_v5a_marker.log" 2>&1
    rc=$?
    run=$(ls -d logs/rsl_rl/$exp/*_rb_v5a_marker_s$T 2>/dev/null | tail -1)
    TRAINED_CK=$(last_ck "$run")
    log "train v5a marker rc=$rc $(( $(date +%s) - st ))s -> $TRAINED_CK"
    grep -E "Mean action std|Episode_Reward/(lifting_object|action_rate|joint_vel|object_drop_penalty)" "$OUT/train_v5a_marker.log" | tail -5 | tee -a "$OUT/summary.txt"
    [ $rc -eq 0 ] && [ -n "$TRAINED_CK" ] || blocked "train v5a marker"
}

train_v4() {  # 처음부터. 정답 TF GT_ITERS it → 램프가 끝값 (−0.1) 에 닿았는지 확인 → 같은 run 에서 마커 MK_ITERS it → TRAINED_CK
    local exp=lift_ridgeback_v4 st rc run ck w
    st=$(date +%s)
    ./isaaclab.sh -p "$SCRIPTS/rsl_rl/train.py" --task FrankaMM-Lift-Ridgeback-GT-v4 --seed "$T" --max_iterations "$GT_ITERS" \
        --run_name "rb_v4_gt_s$T" > "$OUT/train_v4_gt.log" 2>&1
    rc=$?
    run=$(ls -d logs/rsl_rl/$exp/*_rb_v4_gt_s$T 2>/dev/null | tail -1)
    ck=$(last_ck "$run")
    w=$(grep "Curriculum/penalties/weight" "$OUT/train_v4_gt.log" | tail -1 | awk '{print $2}')
    log "train v4 gt rc=$rc $(( $(date +%s) - st ))s -> $ck (penalty weight $w)"
    grep -E "Mean action std|Episode_Reward/(lifting_object|action_rate|joint_vel|object_drop_penalty)|Curriculum" "$OUT/train_v4_gt.log" | tail -7 | tee -a "$OUT/summary.txt"
    [ $rc -eq 0 ] && [ -n "$ck" ] || blocked "train v4 gt"
    python3 -c "import sys; sys.exit(0 if abs(float('${w:-0}') + 0.1) < 1e-6 else 1)" || blocked "v4 gt ramp not done (weight ${w:-none})"
    st=$(date +%s)
    ./isaaclab.sh -p "$SCRIPTS/rsl_rl/train.py" --task FrankaMM-Lift-Ridgeback-Marker-v4 --seed "$T" --max_iterations "$MK_ITERS" \
        --run_name "rb_v4_marker_s$T" --resume --load_run "$(basename "$run")" --checkpoint "$(basename "$ck")" > "$OUT/train_v4_marker.log" 2>&1
    rc=$?
    run=$(ls -d logs/rsl_rl/$exp/*_rb_v4_marker_s$T 2>/dev/null | tail -1)
    TRAINED_CK=$(last_ck "$run")
    log "train v4 marker rc=$rc $(( $(date +%s) - st ))s -> $TRAINED_CK"
    grep -E "Mean action std|Episode_Reward/(lifting_object|action_rate|joint_vel|object_drop_penalty)" "$OUT/train_v4_marker.log" | tail -5 | tee -a "$OUT/summary.txt"
    [ $rc -eq 0 ] && [ -n "$TRAINED_CK" ] || blocked "train v4 marker"
}

judge() {  # judge <v2|v2b|v2c|v3|v4|v4b|v4c|v4d|v5a|v5|v5L|v6|v6r|v7|v8> [기준 eval 폴더, 기본 base] [S1 기준 eval 폴더]
    python3 "$SCRIPTS/jitter_metrics.py" judge --base "${2:-$OUT/base}" --new "$OUT/$1" --stage "$1" ${3:+--ref "$3"} --out "$OUT/judge_$1.json" \
        2> "$OUT/judge_$1.err" | tee -a "$OUT/summary.txt"
    python3 -c "import json, sys; sys.exit(0 if json.load(open('$OUT/judge_$1.json'))['pass'] else 1)"
}

video() {  # video <판> → 그 판 영상 + base 부터 이 판까지 (체크포인트가 있는 판, 실패한 판 포함) 의 비교 영상. 찍은 판은 건너뛴다
    local list=(base) st fam="v2 v2b v2c v3 v4"
    case $1 in v4b | v4c | v4d) fam="v4 v4b v4c v4d" ;; v5a | v5) fam="v5a v5" ;; v6 | v6r | v7 | v8) fam="v4d $1" ;; esac  # v4 갈래는 기준 → v4 → v4b → v4c (→ v4d), v5 갈래는 기준 → v5a → v5, v6·v7·v8 은 기준 → v4d → 이 판 (세 판 비교)
    if [ "$1" != base ]; then
        for st in $fam; do
            [ -f "$OUT/$st.ck" ] && list+=("$st")
            [ "$st" = "$1" ] && break
        done
    fi
    bash "$SCRIPTS/video_jitter.sh" "$T" "${list[@]}" >> "$OUT/video_run.out" 2>&1 || blocked "video $1"
    if [ "$1" = v4 ]; then  # 처음부터 다시 한 판은 기준과 둘만 놓은 비교도 만든다
        bash "$SCRIPTS/video_jitter.sh" "$T" base v4 >> "$OUT/video_run.out" 2>&1 || blocked "video base v4"
    fi
    if [ "$1" = v5 ]; then  # 세 번째 가중치 영상 (12-08 요청). 배포 정책 → v4d → v5 를 위에서 아래로
        bash "$SCRIPTS/video_jitter.sh" "$T" base v4d v5 >> "$OUT/video_run.out" 2>&1 || blocked "video base v4d v5"
    fi
}

CK=$BASE_CK
for stage in $STAGES; do
    case $stage in
        base) evaluate base "$BASE_CK"; video base ;;
        v2 | v2b | v2c | v3 | v4 | v4b | v4c | v4d | v5a | v5)
            [ "$stage" = v2c ] && CK=$(cat "$OUT/v2b.ck")
            [ "$stage" = v4b ] && CK=$(cat "$OUT/v4.ck")
            [ "$stage" = v4c ] && CK=$(cat "$OUT/v4b.ck")
            [ "$stage" = v4d ] && CK=$(cat "$OUT/v4c.ck")
            [ "$stage" = v5 ] && CK=$(cat "$OUT/v5a.ck")
            [ "$stage" = v3 ] && [ -f "$OUT/$V3_FROM.ck" ] && CK=$(cat "$OUT/$V3_FROM.ck")
            case $stage in v4) train_v4 ;; v5a) train_v5a ;; *) train "$stage" "$CK" ;; esac
            [ "$stage" = v5 ] && watch_v5
            echo "$TRAINED_CK" > "$OUT/$stage.ck"
            CK=$TRAINED_CK
            evaluate "$stage" "$CK"
            video "$stage"
            if judge "$stage"; then log "JUDGE $stage PASS"; else
                log "JUDGE $stage FAIL"
                [ "$STOP_ON_FAIL" = 1 ] && blocked "judge $stage (설계 값을 고칠지 정한다)"
            fi
            ;;
        v6 | v6r | v7)  # v4d (v7 은 V7_FROM) 에서 이어 학습 → 붕괴 감시 → 평가 → 영상 (base·v4d·이 판) → 보고 지표 → 판정 (기준 m5/base, S1 기준 m5/v4d)
            from=v4d
            if [ "$stage" = v6 ]; then acc_end=${ACC_END:--0.001}; elif [ "$stage" = v6r ]; then
                [ -n "${V6R_ACC_END:-}" ] || blocked "v6r 는 V6R_ACC_END (다시 하기 가속 끝 무게) 가 필요하다"
                acc_end=$V6R_ACC_END
            else
                acc_end=${ACC_END:--0.001}
                from=${V7_FROM:-}
                case $from in v4d | v6r) ;; *) blocked "v7 은 V7_FROM=v4d|v6r (탐침 P1 출발점) 이 필요하다" ;; esac
            fi
            train_v6 "$stage" "$acc_end" "$from"
            watched=1
            watch_v6 "$stage" "$acc_end" || watched=0
            echo "$TRAINED_CK" > "$OUT/$stage.ck"
            CK=$TRAINED_CK
            evaluate "$stage" "$CK"
            video "$stage"
            python3 "$SCRIPTS/jitter_metrics.py" report "$OUT/m5/base" "$OUT/m5/v4d" "$OUT/$stage" --out "$OUT/report_$stage.json" 2>/dev/null \
                | tee -a "$OUT/summary.txt"
            judged=1
            judge "$stage" "$OUT/m5/base" "$OUT/m5/v4d" || judged=0
            if [ $judged = 1 ]; then log "JUDGE $stage PASS"; else log "JUDGE $stage FAIL"; fi
            [ $watched = 1 ] || blocked "$stage collapse watch (다시 하기 규칙: 가속 끝값 1/4)"
            [ $judged = 1 ] || [ "$STOP_ON_FAIL" != 1 ] || blocked "judge $stage (다시 하기 규칙으로 정한다)"
            ;;
        v8)  # 평가 전용 (학습 없음). v4d 가중치를 넘겨받기 core 로 감싼 Marker-v8 → 평가 → 영상 (base·v4d·v8) → 보고 지표 → 판정 (다시 하기 없음)
            cp "$OUT/v4d.ck" "$OUT/v8.ck" || blocked "no $OUT/v4d.ck"
            CK=$(cat "$OUT/v8.ck")
            evaluate v8 "$CK"
            video v8
            python3 "$SCRIPTS/jitter_metrics.py" report "$OUT/m5/base" "$OUT/m5/v4d" "$OUT/v8" --out "$OUT/report_v8.json" 2>/dev/null \
                | tee -a "$OUT/summary.txt"
            if judge v8 "$OUT/m5/base" "$OUT/m5/v4d"; then log "JUDGE v8 PASS"; else
                log "JUDGE v8 FAIL"
                blocked "judge v8 (다시 하기 없음, 멈추고 보고)"
            fi
            ;;
        v5L)  # 평가 전용 G1 (학습 없음). v5 체크포인트를 래치 과제로 평가하고 같은 정책의 히스테리시스 평가 (v5) 와 비교
            CK=$(cat "$OUT/v5.ck")
            evaluate v5L "$CK"
            if judge v5L "$OUT/v5"; then log "JUDGE v5L PASS"; else
                log "JUDGE v5L FAIL"
                [ "$STOP_ON_FAIL" = 1 ] && blocked "judge v5L (설계 값을 고칠지 정한다)"
            fi
            ;;
        *) blocked "unknown stage $stage" ;;
    esac
done
log "DONE s$T"
