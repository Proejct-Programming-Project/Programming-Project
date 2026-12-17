# 서버에서 Isaac Sim + Autoware 를 돌리고 노트북 브라우저로 보기·명령하기

서버 (화면 없는 GPU 컴퓨터) 에서 병원 배달 장면과 Autoware 를 띄우고, 노트북에서 SSH 터널로 웹 페이지 하나를 연다.
페이지에서 Isaac 화면 (위·3인칭) 을 실시간으로 보고, **이동** (지점으로 주행) 과 **배달** (큐브 하나를 방 하나로) 을 따로 시킨다.

```
노트북                                   서버 (127.0.0.1 에만 열림)
브라우저 http://localhost:8093  ──ssh -L──▶  goal_web :8093 ─┬─ Autoware (주행, 도메인 77)
                                                            ├─ deliver_mission (배달 일 하나씩)
                                                            └─ Isaac live.jpg (위·3인칭 카메라)
```

- 페이지는 서버의 `127.0.0.1` 에만 열린다. 밖에서는 SSH 로만 닿는다 (인증은 SSH 가 맡음).
- Isaac 화면은 `/live.mjpg` (MJPEG, 최대 10 fps) 로 온다. 브라우저 플러그인·UDP 가 필요 없다.
- 스크립트는 프로세스를 `setsid` 로 띄우고 끝난다. SSH 를 끊어도 Isaac·Autoware 는 남는다.

## 1. 서버 확인

| 항목 | 조건 | 확인 명령 |
|---|---|---|
| OS | Ubuntu 24.04 (ROS 2 Jazzy apt 조건) | `lsb_release -a` |
| GPU | RT 코어가 있는 NVIDIA (RTX PRO 6000 등). 드라이버는 만든 곳 (RTX 4090) 과 같은 595 대 권장 | `nvidia-smi` |
| VRAM·RAM | 이 데모가 VRAM 약 7.2 GB, RAM 약 17 GB (Isaac 13.7 + Autoware 3.0) 를 쓴다. RAM 32 GB 이상 권장 | `free -g` |
| 디스크 | 여유 120 GB 이상 (Isaac 43 GB + zip 13 GB, Autoware 빌드 7 GB, 재료 5 GB, DVC cache 18 GB) | `df -h ~` |
| 인터넷 | 로봇 USD 를 NVIDIA S3 에서 받고, 코드는 GitHub 에서 받는다 | `curl -sI https://github.com` |

## 2. 설치 (처음 한 번)

껍데기 저장소 [NEW_ORG](https://github.com/NEW_ORG/NEW_ORG) 의 `setup.sh` 가 한 번에 세운다. 순서는 그 README 의 '새 컴퓨터 (서버) 에 세우기' 를 따른다.

1. 서버 SSH 키를 GitHub 계정에 등록한다 (저장소가 비공개).
2. rclone 으로 Google Drive 를 `~/Data/Drive/gdrive` 에 마운트한다 (DVC 원격, 원래 컴퓨터의 `rclone.conf` 를 복사).
3. `git clone git@github.com:NEW_ORG/NEW_ORG.git ~/Jazzy && cd ~/Jazzy && ./setup.sh`

`setup.sh` 는 코드 4개 (vcs), 큰 파일 (DVC: Isaac Sim zip·장면·지도·잡기 정책), ROS 2 Jazzy·Autoware 의존성 (Autoware 공식 `setup-dev-env.sh`)·Nav2, Isaac Sim 풀기, Autoware 빌드 (1–2시간) 를 한다.
경로는 만든 컴퓨터와 같은 `~/Jazzy/...` 구조가 된다 (시나리오 yaml·스크립트가 이 경로를 쓴다).

- Isaac Sim 이 서버에서 뜨는지 따로 보려면 `~/Jazzy/Isaac/IsaacSim_6.1.0/python.sh -c "from isaacsim import SimulationApp; a = SimulationApp({'headless': True}); print('isaac ok'); a.close()"` 를 돌린다.
- DDS 설정 (`~/Setting/DDS/cyclonedds.xml`) 이 없으면 `run_web.sh` 가 저장소의 `scripts/cyclonedds_local.xml` (같은 내용, 127.0.0.1 전용) 을 쓴다.

## 3. 실행 (SSH 로 접속해서)

```bash
ssh <사용자>@<서버>
~/Jazzy/Autoware/autoware/src/manipulator/scripts/run_web.sh ~/web_runs/r1
```

- 순서는 ① Isaac (화면 없이) → `[deliver_scene] ready` → ② Autoware (지도 적재) → ③ goal_web 준비다. 끝나면 아래 안내가 나오고 스크립트만 끝난다.
  ```
  [web] 준비 끝. 이 터미널 (SSH) 을 닫아도 Isaac·Autoware 는 남는다.
  [web] 노트북에서:  ssh -N -L 8093:127.0.0.1:8093 <사용자>@<서버>   (켜 둔 채)
  ```
- 걸리는 시간은 이 4090 에서 2분 38초 (Isaac 137 s, 지도 19 s, goal_web 3 s, 셰이더 캐시가 있을 때) 였다. 첫 실행은 셰이더 캐시를 만드느라 10분을 넘길 수 있다.
- 인자.
  | 인자 | 기본 | 뜻 |
  |---|---|---|
  | `--port` | 8093 | 웹 포트 |
  | `--domain` | 77 | ROS_DOMAIN_ID (같은 서버에서 다른 ROS 와 겹치면 바꾼다) |
  | `--seed` | 1 | 장면 seed |
  | `--fast` | 끔 | 주행 L2 (1.4 m/s, 12-09 판정 통과). 기본은 L0 (0.83 m/s) |
  | `--hours` | 12 | Isaac 상한 시간 (넘으면 꺼진다) |
  | `--scenario` | `isaac_scenes/config/deliver_basket_v4_verify.yaml` | 배달 시나리오 |
- 로그.
  | 무엇 | 자리 |
  |---|---|
  | Isaac | `~/web_runs/r1/isaac/run.log` |
  | Autoware (goal_web 포함) | `~/web_runs/r1/autoware.log` |
  | 배달 일 하나하나 | `~/web_runs/r1/jobs/<시각>_<종류>.log`·`.json` |
  | Isaac 화면 (마지막 한 장) | `~/web_runs/r1/live/live.jpg` |
  보면서 따라가려면 `tail -f ~/web_runs/r1/autoware.log` 를 쓴다.
- 로그아웃 뒤에도 남는지는 systemd 설정에 달렸다. Ubuntu 기본 (`KillUserProcesses=no`) 이면 남는다. `loginctl show-user $USER -p KillUserProcesses` 가 `yes` 면 `sudo loginctl enable-linger $USER` 를 한 번 해 두거나 `tmux` 안에서 띄운다.

## 4. 보기 (노트북)

```bash
ssh -N -L 8093:127.0.0.1:8093 <사용자>@<서버>     # 켜 둔 채 (Ctrl+C 로 터널만 닫힘, 서버 쪽은 그대로)
```

브라우저에서 `http://localhost:8093/` 을 연다.

| 영역 | 하는 일 |
|---|---|
| 왼쪽 위 Isaac 화면 | 위 카메라 (왼쪽) 와 3인칭 카메라 (오른쪽). 끊기면 2 s 뒤 다시 붙는다 |
| 왼쪽 아래 지도 | 로봇·계획 경로. 지도를 눌러 아무 곳으로나 보낼 수 있다 |
| **이동** | 지점 버튼 (약국·입원실 A/B/C 등) 을 누르면 그리로 주행한다. 배달 중에는 꺼진다 |
| **배달** | 큐브 (빨강·초록·파랑) 하나와 방 하나를 고르고 [배달] 을 누른다. 로봇이 약국에서 큐브를 바구니에 싣고, 방에 가서 탁자에 놓고, 약국으로 돌아온다 |
| [다시 채우기] | 쓴 큐브를 약국 탁자로 되돌린다 (팔이 접혀 있을 때만). 그다음 다시 배달할 수 있다 |
| [멈추기] | 도는 배달 일을 끝내고 로봇을 세운다. 팔이 하던 동작은 장면 쪽이라 끝까지 간다 |

- 한 번에 일 하나만 돈다. 쓴 큐브와 이미 받은 방은 다시 채우기 전까지 고를 수 없다.
- 배달이 실패하면 그 큐브는 "확인 필요" 가 된다. [다시 채우기] 로 되돌린다.
- 팔이 FAULT 가 되면 장면을 다시 띄워야 한다 (아래 5번 뒤 3번).

## 5. 끄기

```bash
~/Jazzy/Autoware/autoware/src/manipulator/scripts/stop_web.sh ~/web_runs/r1
```

배달 일 → Autoware → Isaac 순서로, 그 판이 띄운 프로세스 그룹 (PGID 파일) 만 끈다.

## 6. 문제 해결

| 증상 | 할 일 |
|---|---|
| `포트 8093 를 이미 누가 쓴다` | `--port 8094` 로 띄우고 터널도 `-L 8094:127.0.0.1:8094` 로 연다 |
| `[deliver_scene] ready` 가 안 나옴 | `isaac/run.log` 끝을 본다. 첫 실행은 셰이더 캐시로 오래 걸린다. `nvidia-smi` 로 GPU 가 보이는지, S3 에 닿는지 (로봇 USD) 본다 |
| 페이지는 뜨는데 Isaac 화면이 "기다리는 중" | `live/live.jpg` 가 계속 바뀌는지 본다 (`ls -l --time-style=+%T`). 안 바뀌면 Isaac 이 멈춘 것이다 |
| 배달 버튼이 꺼져 있음 | 카드 아래 줄에 까닭이 나온다 (이동 중, 팔이 접히지 않음, 큐브를 이미 씀 등) |
| 팔 FAULT | `stop_web.sh` 뒤 `run_web.sh` 로 다시 띄운다 |
| 로봇이 안 움직임 | `autoware.log` 에서 `Succeeded to load lanelet2_map` 와 goal_web 줄을 본다. 다른 ROS 와 도메인이 겹치면 `--domain` 을 바꾼다 |

## 7. 확인한 것 (2026-12-13, RTX 4090, `DISPLAY` 없이 서버처럼)

| 시험 | 결과 |
|---|---|
| 띄우기 | 2분 38초 뒤 준비 끝. 스크립트가 끝난 뒤에도 Isaac·Autoware 그룹이 남음 |
| Isaac 화면 | `/live.mjpg` 8.2 fps, 장당 72 KB (0.6 MB/s) |
| 이동 (약국 → 로비) | 82 s 에 도착 |
| 배달 빨강 → 입원실 B | 1/1 놓음, 놓기 오차 0.7 cm, MRM 0, 650 s. 도는 중 이동·두 번째 배달 요청은 거절됨 |
| 다시 채우기 → 배달 초록 → 입원실 A | 2 s 에 채움, 1/1 놓음, 놓기 오차 1.8 cm, MRM 0, 512 s |
| 멈추기 (파랑 → 입원실 C 주행 중) | 일 프로세스 그룹 끝, 0.83 m/s 에서 바로 섬, 파랑은 "확인 필요" → 다시 채우기로 풀림 |
| `stop_web.sh` | 그룹 7개 (Isaac·Autoware·일 5) 모두 끝, 포트 비움 |

실제 SSH 접속과 `ssh -L` 터널, RTX PRO 6000 에서의 설치·빌드는 이 컨테이너에서 시험하지 못했다.
