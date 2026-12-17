<!-- franka_mm_lab 저장소 소개와 설치·시험·평가 방법 -->
# franka_mm_lab

Ridgeback + Franka Panda 모바일 매니퓰레이터의 잡기 강화학습에 물체 인식 오차 (물체에 붙인 AprilTag 36h11 마커) 를 넣는 Isaac Lab 3.0 외부 패키지입니다.
정책 입력은 팔 기준 물체 위치 (TF) 로 두고, 그 값을 만드는 출처 (정답, 마커 오차 모사, 실제 마커 검출) 만 바꿉니다.

## 설치 (Isaac Sim python 에 편집 설치)

```bash
cd ~/Jazzy/Isaac/IsaacLab
./isaaclab.sh -p -m pip install --no-deps -e ../franka_mm_lab/source/franka_mm
```

## 구성

| 경로 | 내용 |
|---|---|
| `source/franka_mm/franka_mm/mdp/perception.py` | 물체 위치 관측 항 `object_position_perceived`. `source` 로 출처를 고른다 (`gt` 정답, `model` 은 `PerceptionErrorCfg` 의 인식 오차 모형) |
| `source/franka_mm/franka_mm/mdp/rendered.py` | 마스트 카메라 영상에서 AprilTag 를 검출해 같은 관측을 내는 항 `object_position_rendered` (R2 실제 검출, 카메라 여러 대) |
| `source/franka_mm/franka_mm/perception_core/marker_detect.py` | Isaac 에 의존하지 않는 OpenCV AprilTag 36h11 검출 → 태그 자세 (나중에 ROS 2 노드와 같이 쓴다) |
| `source/franka_mm/franka_mm/tasks/lift_contrib_eval/` | Isaac Lab 기본 Franka 들기 장면 + 위 관측 항. 평가용 태스크 `FrankaMM-Lift-Cube-ContribEval-v0` |
| `source/franka_mm/franka_mm/tasks/lift_ridgeback/` | Ridgeback + Franka 잡기 태스크. 정차 방향 ±30°·물체 방위 ±55°·큐브 yaw ±45° 무작위, `panda_link0` 기준. `FrankaMM-Lift-Ridgeback-GT-v0` (정답 TF), `-Marker-v0` (마커 오차 TF + yaw, critic 은 정답) |
| `scripts/eval_lift.py` | 체크포인트 평가. 옵션이 없으면 R0 (env 마다 첫 에피소드 성공률과 관측 오차), `--conditions r1` 또는 `pilot` 이면 R1 조건을 한 프로세스에서 차례로 돈다 |
| `scripts/lift_rollout.py` | 평가의 rollout·CSV·관측 항 바꾸기 (Kit 없이 가져와 CPU 로 시험한다) |
| `scripts/r1_conditions.py` | R1 조건 31개와 정규화 상수 |
| `scripts/r1_analyze.py` | R1 CSV 의 유효성 검사, 실행 전에 고정한 판정 D1–D4, 파일럿 관문 |
| `scripts/rsl_rl/train.py`, `run_train.sh`, `run_r3_chain.sh`, `run_r3_anneal.sh`, `reset_std.py` | Ridgeback 학습 (정답 3000 it → 마커 이어 2000 it → std 를 1.0 이하로 자른 뒤 entropy 0 으로 1000 it) |
| `scripts/eval_rb.py`, `rb_rollout.py`, `rb_conditions.py`, `run_r3_eval.sh`, `r3_analyze.py` | R3 평가 (main·harsh 조건) 와 실행 전에 고정한 판정 C0–C6 |
| `scripts/verify_r2.py`, `r2_scene.py`, `probe_detect.py` | R2. 큐브 윗면 태그 + 마스트 카메라 (1920×1200 왼쪽·오른쪽) 로 실제 검출 TF 성공률과 검출 범위를 잰다 |
| `scripts/record_rb.py` | 실제 검출 TF 로 여러 방향에서 집는 2×3 화면 영상 |
| `source/franka_mm/franka_mm/tasks/lift_ridgeback/handoff.py`, `scripts/handoff_policy.py` | v8 정해진 쥐기 넘겨받기 core (numpy, 장면 앱 `isaac_scenes/pick/handoff.py` 와 같은 파일) 와 평가·영상·golden 용 torch 어댑터 |
| `tests/` | Kit 없이 CPU 로 도는 시험 |

판정 규칙과 수치 근거는 `~/Jazzy/Isaac/context-notes.md` 의 'R1 판정 규칙' (2026-10-23), 'R3 평가 규칙'·'검출 범위 원인과 두 마스트 카메라' (2026-10-24), 'R3 최종 판정' (2026-10-25) 절에 있습니다.

## 시험 (CPU)

```bash
cd ~/Jazzy/Isaac/IsaacLab
for t in test_perception test_r1_conditions test_lift_rollout test_r1_analyze test_marker_detect; do
  CUDA_VISIBLE_DEVICES="" ./_isaac_sim/python.sh ../franka_mm_lab/tests/$t.py
done
python3 ../franka_mm_lab/tests/test_r3_analyze.py
```

## 평가 (GPU, 다른 GPU 작업이 없을 때)

```bash
cd ~/Jazzy/Isaac/IsaacLab && mkdir -p ../logs/r0 ../logs/r1
CK=logs/rsl_rl/lift_cube_franka/2026-10-11_15-28-44/model_1499.pt
# R0. 태스크 2개 × seed 1·2
./isaaclab.sh -p ../franka_mm_lab/scripts/eval_lift.py --seed 1 --checkpoint $CK --csv ../logs/r0/ours_s1.csv
./isaaclab.sh -p ../franka_mm_lab/scripts/eval_lift.py --task IsaacContrib-Lift-Cube-Franka --seed 1 --checkpoint $CK --csv ../logs/r0/contrib_s1.csv
# R1. 파일럿 (seed 0) → 관문 → 본 실행 (seed 1·2·3) → 분석
./isaaclab.sh -p ../franka_mm_lab/scripts/eval_lift.py --seed 0 --conditions pilot --checkpoint $CK --csv '../logs/r1/pilot_s0_{cond}.csv'
CUDA_VISIBLE_DEVICES="" ./_isaac_sim/python.sh ../franka_mm_lab/scripts/r1_analyze.py '../logs/r1/pilot_s0_*.csv' --pilot
./isaaclab.sh -p ../franka_mm_lab/scripts/eval_lift.py --seed 1 --conditions r1 --checkpoint $CK --csv '../logs/r1/r1_s1_{cond}.csv'
CUDA_VISIBLE_DEVICES="" ./_isaac_sim/python.sh ../franka_mm_lab/scripts/r1_analyze.py '../logs/r1/r1_s*_*.csv' --r0 s1=<R0 성공률> s2=<R0 성공률> --out ../logs/r1/summary.json
```

- CSV 의 `lifted` 는 R0 정의 (25 step 뒤, z > 0.04 m, 그리퍼 닫힘 명령) 이고, `lift_t` 는 관측 항과 같은 정의 (정착 창 10 step 뒤 처음 z > `lift_z`) 입니다.
- `--r0` 에는 R0 에서 잰 우리 태스크의 seed 별 성공률 (0–1) 을 넣습니다. 없으면 분석은 판정하지 않습니다 (V5).

## Ridgeback 학습·평가 (R3, R2)

```bash
cd ~/Jazzy/Isaac/franka_mm_lab/scripts
# 정답 정책 → 같은 seed 에서 마커 정책 이어 학습 (seed 1·2·3). 끝 구간은 run_r3_anneal.sh
setsid nohup bash run_r3_chain.sh 0 "GT 1 3000" "Marker 1 2000 .*_rb_gt_s1" > ~/Jazzy/Isaac/logs/train/chain.out 2>&1 < /dev/null &
setsid nohup bash run_r3_anneal.sh > ~/Jazzy/Isaac/logs/train/anneal.out 2>&1 < /dev/null &
# R3 평가 (정책 6개 × 평가 seed 101·102 × main·harsh) → 판정
setsid nohup bash run_r3_eval.sh > ~/Jazzy/Isaac/logs/r3/run.out 2>&1 < /dev/null &
python3 r3_analyze.py --eval_dir ~/Jazzy/Isaac/logs/r3 --train_logs ~/Jazzy/Isaac/logs/train --r2 <r2_summary.json> --out ~/Jazzy/Isaac/logs/r3/r3_summary.json
# R2 실제 검출 (두 카메라 1920×1200 은 env 4 이하, 아래 주의)
cd ~/Jazzy/Isaac/IsaacLab
./isaaclab.sh -p ../franka_mm_lab/scripts/verify_r2.py --checkpoint <마커 정책 model.pt> --cameras both --width 1920 --height 1200 --fx 960 \
  --num_envs 4 --seeds $(seq -s, 201 264) --out ../logs/r2/<이름>
# 영상
./isaaclab.sh -p ../franka_mm_lab/scripts/record_rb.py --checkpoint <마커 정책 model.pt> --seed 301 --out ../logs/video/<이름>.mp4 --label "<영어 제목>"
```

- 카메라 하나에 묶인 env 전체 화소가 약 2^24 를 넘으면 렌더 영상이 빈 화면이 됩니다 (1920×1200 × 8 env). `verify_r2.py`·`record_rb.py` 는 빈 영상이면 멈춥니다.
- 학습 정책은 행동 std 가 entropy 보너스로 계속 커져 (벌점 curriculum 이 없어서), 끝 구간에서 std 를 1.0 이하로 자르고 entropy 0 으로 이어 학습합니다 (`run_r3_anneal.sh`).

## 떨림 고치기 (J, 2026-11-28~29)

배포한 마커 정책은 팔이 ±10 에 붙는 on/off (포화 38%) 이고, 그리퍼는 매 step 열고 닫았다. 보상이 래퍼가 자른 행동만 봐서 행동이 ±97 로 부푼 것이 원인이다.
판마다 같은 평가 (Marker 평가 seed 101, main 4096 env) 를 하고, 결과 전에 고정한 판정 (C1·C2·J1–J4) 과 같은 장면 영상을 남긴다.

| 과제 (`FrankaMM-Lift-Ridgeback-…`) | 내용 | 결과 |
|---|---|---|
| `Marker-v2`·`v2b`·`v2c` | 이어 학습. 그리퍼 뒤집기 횟수·연속값 변화 벌점, 그리퍼 std 다시 키우기 | J1 실패. 그리퍼가 팔의 2-step 순환을 따라감 |
| `Marker-v3` | v2c + 환경 안 자르기 + 잘리기 전 팔 행동 변화 벌점 (이어 학습) | 큐브를 던져 에피소드를 일찍 끝냄 |
| `GT-v4` → `Marker-v4` | 처음부터. 환경 안 자르기 (READY ± 5 rad), 잘리기 전 행동 변화 벌점 −1e-4 → −0.1, 떨어뜨림 벌점 | 포화 0.08%, C1·C2 통과 |
| `Marker-v4b`·`v4c`·`v4d` | v4 + 그리퍼 히스테리시스 ±1, 행동 변화 벌점 끝값 −0.5·−1.0 (이어 학습) | v4d 가 최종 후보. 포화 0.04%, 저크 평균 2.2k (기준 10.5k), J1·J3·J4 는 미달 |
| `Marker-v4L` | 한 번 닫으면 안 여는 그리퍼 (진단) | 성공 77–81%. 정책이 '매 step 다시 쥐기' 로 버팀 |

```bash
cd ~/Jazzy/Isaac/franka_mm_lab/scripts
# 판마다 학습 → 평가 → 영상 → 판정. 첫 인자는 학습 seed, 나머지는 판 (STOP_ON_FAIL=0 이면 실패해도 계속)
setsid nohup bash run_jitter.sh 1 base v4 v4b v4c v4d > ~/Jazzy/Isaac/logs/jitter/run_s1.out 2>&1 < /dev/null &
# 판정만 다시 (Kit 없음)
python3 jitter_metrics.py judge --base ~/Jazzy/Isaac/logs/jitter/s1/base --new ~/Jazzy/Isaac/logs/jitter/s1/v4d --stage v4d --out judge_v4d.json
# 영상만 다시 (판 영상 + 비교 영상 보통·4배 느림, ~/Jazzy/Isaac/logs/jitter/s<seed>/video/)
bash video_jitter.sh 1 base v4 v4b v4c v4d
# 장면 앱으로 내보내기 (히스테리시스 규칙이 든 과제로 golden 을 만든다)
cd ~/Jazzy/Isaac/IsaacLab
./isaaclab.sh -p ../franka_mm_lab/scripts/export_golden.py --task FrankaMM-Lift-Ridgeback-Marker-v4b --checkpoint <model.pt> --out <golden.npz> --policy_out <policy.npz> --device cpu
# 시험 (CPU)
CUDA_VISIBLE_DEVICES="" ./_isaac_sim/python.sh ../franka_mm_lab/tests/test_ridgeback_v2.py
python3 ../franka_mm_lab/tests/test_jitter_metrics.py
```

- 판정 규칙과 판마다 숫자는 `~/Jazzy/Isaac/context-notes.md` 2026-11-28·29 절과 `~/Jazzy/Isaac/.claude/work-orders/2026-11-30-jitter-obstacles-basket.md` 에 있다.
- 학습 seed 2 로 같은 순서를 다시 돌려도 결론이 같았다 (2026-11-29). 포화 27% → 0.13%, 저크 평균 8.0k → 3.0k, 그리퍼 뒤집힘은 그대로이고, 고르는 규칙대로면 다시 v4d 다. 결과와 영상은 `~/Jazzy/Isaac/logs/jitter/s2/` 에 있다.
- 장면 앱 쪽 (`isaac_scenes`) 은 사본 시나리오 `pick_g2_v4.yaml`·`deliver_basket_v4.yaml` 로 새 정책을 쓴다.

## 잡기 강화 (v5–v7, 2026-12-08)

v4d 를 더 다듬어 끝까지 쥐고 (H), 그리퍼를 덜 여닫고 (J1), 출발 때 팔이 갑자기 튀어 나가지 않게 (S1, 출발 0.1 s 팔 가속) 하려는 시도다.
판정 숫자는 결과 전에 고정했다 (C1·C2·H·J1·J2·S1, 기준 = 배포 정책, S1 기준 = v4d). 네 판 모두 판정에 실패해서 **배포 정책은 v4d 그대로다.**

| 과제 (`FrankaMM-Lift-Ridgeback-…`) | 내용 | 결과 |
|---|---|---|
| `GT-v5` → `Marker-v5a`·`v5` | 처음부터. 손가락 70 N, 관절 속도 벌점 끝값 −2.0 | 들기 보상이 눌려 붕괴 감시에서 멈춤 |
| `Marker-v6` | v4d 에서 이어 학습. 들린 뒤 그리퍼 잠금, 손가락 70 N, 팔 가속 벌점 램프 | 잠긴 손가락이 한쪽으로 쏠려 들기 보상이 꺼짐 |
| `Marker-v6r` | v6 + 들기·목표 보상의 닫힘을 두 손가락 합으로 | 여닫음 283 → 0, 든 뒤 진동 ¼. 얕게 집은 채 잠겨 성공 93.6% (C1·H·S1 실패) |
| `Marker-v7` | v6r 에서 이어 학습. 깊이 조건 잠금 (깊이 ≥ −25 mm, 손 안 기울기 ≤ 30°) + 팔 목표 가속 한계 100 rad/s² | 출발 가속 130 → 33 rad/s² 지만 큐브를 쳐 내 성공 55% (C1·H·J1 실패) |

```bash
cd ~/Jazzy/Isaac/IsaacLab
# 학습 없이 규칙만 바꿔 평가하기 (탐침). 손가락 힘, 들린 뒤 잠금 높이, 깊이 조건 잠금, 팔 목표 가속 한계 (inf 면 속도·관절 한계만)
./isaaclab.sh -p ../franka_mm_lab/scripts/eval_rb.py --task FrankaMM-Lift-Ridgeback-Marker-v6r --checkpoint <model.pt> --seed 202 \
    --csv '<폴더>/eval_{cond}.csv' --dump_traj 299 --lock_depth -0.025 --lock_tilt 30 --arm_acc_limit 100
# v7 이어 학습 → 감시 → 평가 → 영상 → 판정 (V7_FROM = 시작 판)
cd ~/Jazzy/Isaac/franka_mm_lab/scripts
ITERS=1500 V7_FROM=v6r setsid nohup bash run_jitter.sh 1 v7 > ~/Jazzy/Isaac/logs/jitter/s1/run_v7.out 2>&1 < /dev/null &
```

- 판마다 결정·숫자는 `~/Jazzy/Isaac/context-notes.md` 2026-12-08 절에 있다. 영상은 `~/Jazzy/Isaac/logs/jitter/s1/video/` 의 `v6r.mp4`·`v7.mp4`·`compare_base_v4d_v6r*.mp4`·`compare_base_v4d_v7*.mp4` 다.
- 깊이 조건 잠금만 (가속 한계 없이) 걸면 학습 없이도 v6r 의 끝까지 쥠이 돌아온다 (seed 202, 성공∧쥠 90.6 → 95.1%).
- 팔 목표 가속 한계를 정책 밖에서 걸면 정책이 '목표를 멀리 던졌다가 되돌려 서는' 방식이 막혀 팔이 지나간다. 이어 학습 1500 it (행동 std 0.02) 로는 되찾지 못했다.
- 깊이·기울기는 시뮬레이션 정답 자세로 잰다. 실차에서는 손 안 큐브 자세를 따로 알아야 한다.
- `export_golden.py` 는 잠금·가속 한계 상수를 정책 npz 에 적고, 장면 앱 (`isaac_scenes/pick/pick_policy.py`) 은 같은 규칙으로 돈다.

## 잡기 강화 v8 — 정책 접근 + 정해진 쥐기 (2026-12-09)

v4d 가중치가 큐브 쪽으로 다가가고, 손끝이 큐브 20 cm 안에 들어오면 정해진 동작이 넘겨받아 쥐고 든다. 학습은 하지 않았다.
판정 숫자는 결과 전에 고정했고 (v5–v7 과 같음), seed 101 한 번으로 **여섯 기준을 모두 통과했다.**

| 단계 | 팔 | 그리퍼 |
|---|---|---|
| 접근 (정책) | v4d 출력 + 관절 목표 가속 한계 100 rad/s² | 열림 강제 |
| 위로 | IK 로 손끝을 큐브 위 12 cm 에. 손은 아래, 닫힘 yaw 는 큐브 yaw + k·90° 중 가까운 것 | 열림 |
| 내려가기 | 수직 직선 (최소 저크). 손끝은 큐브 중심 5 mm 아래 | 열림 |
| 닫기 | 멈춤 0.3 s | 닫힘 |
| 들기 → 옮기기 → 유지 | 수직으로 든 뒤 목표 xy 로 수평 이동 | 닫힘 |

- 손끝 위치 오차 (중력 처짐·추종 지연) 는 적분해 IK 목표에 더한다. 큐브 높이는 탁자 (0.72 m) 위 정지 높이로 고정한다.
- 내려가다 큐브 윗면에 얹히면 (막힘) 닫힘 축으로 ±20 mm 옮겨 다시 한다 (최대 3번). 든 뒤 손가락 합이 30 mm 아래로 가면 떨어뜨린 것으로 보고 다시 한다.
- 구현은 numpy 파일 하나 (`tasks/lift_ridgeback/handoff.py`) 이고 장면 앱이 같은 파일을 쓴다. 평가·영상·golden 에서는 `scripts/handoff_policy.py` 가 정책을 감싼다.

| 기준 (seed 101) | v8 | base | 문턱 |
|---|---|---|---|
| C1 성공 GT / Mn_hand / Mn_hold | 100.00 / 99.80 / 99.80% | 99.39 / 99.51 / 99.41% | ≥ 98.39 / 98.51 / 98.41% |
| C2 성공 뒤 떨어뜨림 | 0 / 0 / 0% | 0.69 / 1.01 / 1.33% | ≤ 2.69 / 3.01 / 3.33% |
| H 끝까지 쥠 | 100.00 / 99.80 / 99.80% | 98.12 / 97.75 / 96.78% | ≥ 97.12 / 96.75 / 95.78% |
| J1 그리퍼 여닫음 (중앙값 / p95) | 0 / 0 | 283 / 288 | ≤ 2 / 6 |
| J2 정책 step 포화 | 1.43% | 38.0% | ≤ 2% |
| S1 출발 0.1 s 팔 가속 peak | 33.9 rad/s² | 130.5 rad/s² | ≤ 65.25 rad/s² |

- **정책 몫은 처음 약 0.2 s 돌진뿐이다.** 넘겨받기는 0.20 s (p95 0.28) 에 손끝 속도 1.65 m/s 로 일어난다. 정책 없이 처음부터 정해진 동작만 돌려도 (P-ref, v8.1 고치기 전 core) GT 99.78%·Mn_hand 99.27% 였다.
- **느리다.** 성공 시각이 2.86–2.88 s 다 (base 0.38 s, v4d 0.36 s). 위로 0.4 s·내려가기 1.2 s·닫기 0.3 s 를 거치기 때문이다.
- 든 뒤 정책에 돌려주는 변형 (V-b) 은 끝까지 쥠이 86.0 / 82.9 / 72.2% 로 실패했다 (정책이 옮기는 동안 큐브가 빠짐). 그래서 끝까지 정해진 동작 (V-a) 을 쓴다.
- 정해진 동작은 시뮬레이션 정답 관절각과 탁자 높이를 쓴다. 실차에서는 손 안 큐브 인식과 탁자 높이를 따로 알아야 한다.
- 장면 앱 (Isaac Sim 6.1, 물리 1/60 s) 에서는 70 N 으로 계속 닫으면 손가락이 큐브로 파고든다. 그래서 v8 시나리오 사본은 손가락 힘을 20 N 으로 둔다 (manipulator README).

```bash
cd ~/Jazzy/Isaac/IsaacLab
# 넘겨받기 반경·변형을 바꿔 평가하기 (탐침). 과제 값 (r 0.20, V-a) 을 덮어쓴다
./isaaclab.sh -p ../franka_mm_lab/scripts/eval_rb.py --task FrankaMM-Lift-Ridgeback-Marker-v8 --checkpoint <v4d model_7995.pt> --seed 202 \
    --csv '<폴더>/eval_{cond}.csv' --dump_traj 299 --handoff_r 0.20 --handoff_variant a
# 평가 → 영상 (base·v4d·v8) → 보고 → 판정 (학습 없음, v8.ck = v4d.ck)
cd ~/Jazzy/Isaac/franka_mm_lab/scripts
setsid nohup bash run_jitter.sh 1 v8 > ~/Jazzy/Isaac/logs/jitter/s1/run_v8.out 2>&1 < /dev/null &
```

- 영상은 `~/Jazzy/Isaac/logs/jitter/s1/video/` 의 `v8.mp4`·`compare_base_v4d_v8.mp4`·`compare_base_v4d_v8_slow4x.mp4` 다. 결정·탐침·숫자는 `~/Jazzy/Isaac/context-notes.md` 2026-12-09 절에 있다.
