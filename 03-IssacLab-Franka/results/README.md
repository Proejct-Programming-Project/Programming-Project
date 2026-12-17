<!-- R0–R3·E1–E3 실험의 요약 결과 파일 목록 (로그·체크포인트·영상은 저장소 밖) -->
# 결과 요약

판정 규칙과 해석은 `~/Jazzy/Isaac/context-notes.md` 에 있습니다. CSV·학습 로그·체크포인트·영상은 크기 때문에 저장소에 넣지 않았습니다 (체크포인트는 Hugging Face).

| 폴더 | 파일 | 내용 |
|---|---|---|
| `r0/` | `summary.txt` | 정답 모드 관측 항이 Isaac Lab Franka 들기와 같은지 (env 4096개, 오차 0, 성공률 차 0%p) |
| `r1/` | `analysis.txt`, `summary.json` | 학습 없는 민감도. 판정 D1–D4 (재학습 필요, 오차 구조, 우선순위, 주 TF 출처) |
| `r2/` | `probe4_*.json` | 팔을 준비 자세에 멈췄을 때 마스트 카메라의 태그 검출 범위 (해상도, 팔 숨김, 오른쪽 카메라) |
| `r2/` | `r2_marker_s1_1280_left.json` | 첫 시도 마커 정책 s1, 1280×800 왼쪽 한 대 (정착 전 검출 29%) |
| `r2/` | `r2_marker_s1_1920_both.json` | 첫 시도 마커 정책 s1, 1920×1200 두 대 (정착 전 검출 100%) |
| `r2/` | `r2_marker3_s1_1920_both.json` | 최종 (3안) 마커 정책 s1, 1920×1200 두 대. C6 근거 |
| `r3/` | `try1_*` | 첫 시도 정책 6개의 판정 (C4 실패) |
| `r3/` | `final_*` | 3안 정책 6개의 판정 (C0–C6 통과) |
| `train/` | `try1_summary.txt`, `anneal_summary.txt` | 학습 run 목록·시간, 3안의 std 자르기 전후 값 |
| `e1/` | `diagnose.json` | seed 3 이 약한 원인. 체크포인트별 실패 종류 (들었다 떨어뜨림, 목표 옆 오차 등) |
| `e2/` | `stuck_at_it399.txt`, `train_summary.txt` | v0 대 v1 (떨어뜨림 벌점 + 벌점 curriculum), seed 4–11 의 it 399 갇힘 (v0 4/8, v1 5/8) |
| `e3/` | `r3_*`, `r2_*`, `train_summary.txt` | v0 보상 + '배운 뒤 천천히' 벌점 curriculum 으로 다시 학습한 정책 6개의 판정 (C4 만 실패) |
| `r2/` | `mast_clearance.json` | 마스트 구조 후보별 팔과의 간격 (12,288 에피소드) |
