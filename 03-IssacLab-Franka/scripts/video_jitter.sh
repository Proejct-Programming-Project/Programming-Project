#!/usr/bin/env bash
# 떨림 고치기 (J 계획) 판마다 같은 장면 영상 (옆 시점 2×3, 띠에 성공률·떨림 지표) 을 찍고, 판들을 위아래로 이어 붙인 비교 영상 (보통·4배 느림) 을 만든다
# 실행: bash video_jitter.sh <학습 seed> <판...>   예) bash video_jitter.sh 1 base v2 v2b v2c v3  (이미 찍은 판은 건너뛴다, 다시 찍기는 FORCE_VIDEO=1)
# 판 = base (summary 의 기준 체크포인트) 또는 run_jitter.sh 가 남긴 $OUT/<판>.ck. 띠 숫자는 eval 폴더 $OUT/<판> 의 Mn_hand 에서 낸다.
# 영상은 Marker-v0 과제 (래퍼 ±10 자르기 = 장면 앱 규칙, v4b·v4c·v4d 는 그리퍼 히스테리시스가 든 Marker-v4b, v5a·v5·v6·v6r·v7·v8 은 그 과제),
# v8 은 넘겨받기 (정책 접근 + 정해진 쥐기) 라 띠에 eval 로그의 반경·변형을, 칸마다 지금 단계를 적는다.
# 마커 오차 TF (Mn_hand), 기록 seed 301 에서 고른 같은 6 장면이다. GPU 를 쓴다.
set -u
T=$1
shift
LAB=$HOME/Jazzy/Isaac/IsaacLab
SCRIPTS=$HOME/Jazzy/Isaac/franka_mm_lab/scripts
OUT=$HOME/Jazzy/Isaac/logs/jitter/s$T
V=$OUT/video
mkdir -p "$V"
cd "$LAB" || exit 99
log() { echo "$(date '+%F %T') $*" | tee -a "$OUT/summary.txt"; }

handoff_tag() {  # v8 eval 로그의 'HANDOFF r=0.16 variant=a dt=0.02' → 'r 16 cm, V-a' (없으면 ?)
    local l r v
    l=$(grep -m1 "^HANDOFF" "$OUT/$1/eval.log" 2>/dev/null)
    r=$(echo "$l" | grep -o "r=[0-9.]*" | cut -d= -f2)
    v=$(echo "$l" | grep -o "variant=[ab]" | cut -d= -f2)
    if [ -n "$r" ] && [ -n "$v" ]; then python3 -c "print(f'r {100 * $r:.0f} cm, V-$v')"; else echo "?"; fi
}

describe() {  # 판 이름 → 띠 머리 (영어)
    case $1 in
        base) if [ "$T" = 1 ]; then echo "base: deployed policy (marker s1)"; else echo "base: marker s$T (same recipe as deployed s1)"; fi ;;
        v2) echo "v2: + gripper toggle-count penalty" ;;
        v2b) echo "v2b: + gripper action-rate penalty" ;;
        v2c) echo "v2c: v2b + gripper std 1.0 + toggle-count penalty" ;;
        v3) echo "v3: v2c + arm action-rate on unclipped actions" ;;
        v4) echo "v4: retrained (unclipped action-rate + drop penalty)" ;;
        v4b) echo "v4b: v4 + gripper hysteresis (+-1)" ;;
        v4c) echo "v4c: v4b + action-rate end -0.5" ;;
        v4d) echo "v4d: v4c + action-rate end -1.0" ;;
        v5a) echo "v5a: v5 with action-rate end -0.1" ;;
        v5) echo "v5: retrain, 70N grip, joint-vel -2" ;;
        v6) echo "v6: v4d + lift lock, 70N, accel penalty" ;;
        v6r) echo "v6r: v6 + finger-gap grasp check" ;;
        v7) echo "v7: v6r + deep-grasp lock + arm accel limit" ;;
        v8) echo "v8: v4d approach + scripted grasp ($(handoff_tag v8))" ;;
        *) echo "$1" ;;
    esac
}

for st in "$@"; do
    if [ "$st" = base ]; then
        ck=$(grep -o "base=[^ ]*" "$OUT/summary.txt" | head -1 | cut -d= -f2)
    else
        ck=$(cat "$OUT/$st.ck" 2>/dev/null)
    fi
    [ -n "$ck" ] || { log "BLOCKED video $st (no checkpoint)"; exit 1; }
    if [ -f "$V/$st.mp4" ] && [ "${FORCE_VIDEO:-0}" != 1 ]; then log "video $st skip (exists)"; continue; fi
    label=$(python3 "$SCRIPTS/jitter_metrics.py" label --eval_dir "$OUT/$st" --name "$(describe "$st")" 2>/dev/null) || label=$(describe "$st")
    s=$(date +%s)
    case $st in  # 히스테리시스 판은 그 규칙으로, v5 갈래는 그 과제 (손가락 effort 포함) 로
        v4b | v4c | v4d) task=FrankaMM-Lift-Ridgeback-Marker-v4b ;;
        v5a | v5) task=FrankaMM-Lift-Ridgeback-Marker-$st ;;
        v6 | v6r | v7 | v8) task=FrankaMM-Lift-Ridgeback-Marker-$st ;;
        *) task=FrankaMM-Lift-Ridgeback-Marker-v0 ;;
    esac
    ./isaaclab.sh -p "$SCRIPTS/record_rb.py" --task "$task" --checkpoint "$ck" --source model --post_grasp gt \
        --seed 301 --cameras left --width 640 --height 400 --fx 320 --out "$V/$st.mp4" --label "$label" > "$V/$st.log" 2>&1
    rc=$?
    log "video $st rc=$rc $(( $(date +%s) - s ))s $V/$st.mp4 | $label"
    grep "^RECORD" "$V/$st.log" | tee -a "$OUT/summary.txt"
    [ $rc -eq 0 ] || { log "BLOCKED video $st"; exit 1; }
done

# 비교 영상. 주어진 판 순서대로 위에서 아래로 (가로 960 으로 줄여), 보통 속도와 4배 느린 판
ins=() filt="" refs=""
k=0
for st in "$@"; do
    ins+=(-i "$V/$st.mp4")
    filt+="[$k:v]scale=960:-2[v$k];"
    refs+="[v$k]"
    k=$((k + 1))
done
name=$(IFS=_; echo "$*")
if [ $k -gt 1 ]; then
    ffmpeg -y -loglevel error "${ins[@]}" -filter_complex "${filt}${refs}vstack=inputs=$k[o]" -map "[o]" -c:v libx264 -crf 20 \
        -pix_fmt yuv420p "$V/compare_$name.mp4" &&
    ffmpeg -y -loglevel error "${ins[@]}" -filter_complex "${filt}${refs}vstack=inputs=$k,setpts=4*PTS[o]" -map "[o]" -r 50 \
        -c:v libx264 -crf 20 -pix_fmt yuv420p "$V/compare_${name}_slow4x.mp4" ||
        { log "BLOCKED compare video"; exit 1; }
    log "compare $V/compare_$name.mp4 $V/compare_${name}_slow4x.mp4"
fi
