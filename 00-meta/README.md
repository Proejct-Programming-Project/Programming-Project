# NEW_ORG (껍데기 저장소)

Isaac Sim 병원 배달 로봇 (Ridgeback + Franka, Autoware + Nav2) 을 한 번에 세우는 **구성 전용** 저장소다.
코드는 아래 저장소 4개에, 큰 파일 (Isaac Sim 설치 파일·장면·지도·정책·영상) 은 DVC 원격에 있다. 이 저장소에는 그 목록과 설치 스크립트만 있다.
Autoware 메타 저장소 (`autoware.repos` + `setup-dev-env.sh`) 와 같은 방식이다.

```bash
git clone git@github.com:NEW_ORG/NEW_ORG.git ~/Jazzy
cd ~/Jazzy && ./setup.sh
```

코드와 시나리오가 `~/Jazzy/...` 경로를 쓰므로 **반드시 `~/Jazzy` 에 clone 한다.**

## 저장소

| 자리 (`~/Jazzy/…`) | 저장소 | 내용 |
|---|---|---|
| `Autoware/autoware` | [01-Issac_Autoware](https://github.com/NEW_ORG/01-Issac_Autoware) | Autoware 작업공간 + 우리 코드 (`src/manipulator`: Isaac 장면, Isaac ↔ Autoware 노드, goal_web, 서버 웹 데모) |
| `Isaac/IsaacLab` | [02-IssacLab](https://github.com/NEW_ORG/02-IssacLab) | Isaac Lab v3.0.0-EA 사본 (학습용) |
| `Isaac/franka_mm_lab` | [03-IssacLab-Franka](https://github.com/NEW_ORG/03-IssacLab-Franka) | Ridgeback + Franka 잡기 학습 과제, 마커 검출 (배달 장면이 씀) |
| `Isaac/cyclo_lab` | [04-IssacLab-Omy](https://github.com/NEW_ORG/04-IssacLab-Omy) | OMY 팔 학습 과제 |

목록은 `project.repos` (vcstool), 만든 컴퓨터의 버전·commit 은 `env/versions.txt` 에 있다.

## 새 컴퓨터 (서버) 에 세우기

Ubuntu 24.04, NVIDIA GPU (RT 코어), 디스크 여유 120 GB 이상, 인터넷 (GitHub·NVIDIA S3) 이 필요하다.

1. **GitHub SSH 키.** 저장소가 비공개라 서버 키를 GitHub 계정에 등록한다.
   ```bash
   ssh-keygen -t ed25519            # ~/.ssh/id_ed25519.pub 내용을 GitHub → Settings → SSH keys 에 붙인다
   ssh -T git@github.com            # "successfully authenticated" 가 나오면 된다
   ```
2. **DVC 원격 마운트 (rclone).** 큰 파일은 Google Drive, 영상은 OneDrive 에 DVC 형식으로 있다. rclone 으로 아래 자리에 마운트한다.
   ```bash
   sudo apt install -y rclone fuse3
   # rclone.conf: 원래 컴퓨터의 것 (`rclone config file` 이 자리를 알려 줌) 을 서버 ~/.config/rclone/rclone.conf 로 복사한다.
   #              토큰이 들어 있으니 git·채팅에 붙이지 않는다. 새로 만들려면 rclone config (원격 이름 gdrive = Google Drive, onedrive = OneDrive)
   mkdir -p ~/Data/Drive/gdrive ~/Data/Drive/onedrive
   rclone mount gdrive: ~/Data/Drive/gdrive --daemon --vfs-cache-mode writes
   rclone mount onedrive: ~/Data/Drive/onedrive --daemon --vfs-cache-mode writes   # 영상 (--with-media) 받을 때만
   ```
   | DVC 원격 | 자리 | 담긴 것 |
   |---|---|---|
   | `gdrive` (기본) | `~/Data/Drive/gdrive/project_dvc` | `Isaac/isaac-sim-standalone-6.1.0-linux-x86_64.zip` (13.3 GB), `data/assets.tar` (장면 재료 `Isaac/assets`, 4.1 GB), `data/maps.tar` (지도 `Autoware/maps`, 0.6 GB), `data/pick_policy.tar` (잡기 정책 `Isaac/logs/pick/policy`) |
   | `onedrive` | `~/Data/Drive/onedrive/project_media/dvc` | `data/media.tar` (발표 영상·그림 `Isaac/media`, 1.4 GB), `data/recordings.tar` (12-13 RViz 화면 녹화 원본 mkv 9개와 만든 스크립트 `Isaac/logs/video1213`, 1.3 GB), `data/ppt.tar` (발표 PPT·PPT 용 영상·만드는 스크립트 `Isaac/logs/ppt1213`, 0.4 GB) |

   OneDrive 자리는 영상 백업 폴더 안의 `dvc` 이다. DVC 3.67 은 설정 파일에 한글을 쓰지 못해서 (쓰다가 실패하면서 `.dvc/config` 를 비운다),
   `.dvc/config` 에는 ASCII 링크 `.dvc/onedrive_remote` 만 적고, setup.sh 가 그 링크를 위 폴더로 건다.
   `dvc remote modify` 로 한글 경로를 넣지 말 것.

   폴더를 낱개 파일 (1,470개) 로 올리면 마운트가 파일마다 Drive API 를 불러 한 시간 넘게 걸리고 중간에 입출력 오류가 났다. 그래서 폴더마다 tar 하나로 묶었다.

   다른 자리에 마운트했으면 `DVC_GDRIVE=… DVC_ONEDRIVE=… ./setup.sh` 로 알려 준다.
3. **setup.sh.**
   ```bash
   git clone git@github.com:NEW_ORG/NEW_ORG.git ~/Jazzy
   cd ~/Jazzy && ./setup.sh               # --with-media (영상·PPT), --with-lab (Isaac Lab 학습), --dry-run (보기만)
   ```
   | 단계 | 하는 일 |
   |---|---|
   | check | `~/Jazzy` 자리, Ubuntu, GPU, 디스크, GitHub SSH, 마운트 |
   | base | git·git-lfs·unzip·venv 등 apt |
   | tools | `Isaac/venvs/dvc` 에 dvc·vcstool |
   | code | `project.repos` 의 저장소 4개 |
   | data | `dvc pull` (위 표) → `data/*.tar` 를 `~/Jazzy` 에 풀기 (이미 있는 파일은 그대로) |
   | deps | Autoware 공식 `setup-dev-env.sh universe --no-nvidia --ros-distro jazzy` (ROS 2 Jazzy·Autoware 의존성) + Nav2 |
   | isaac | Isaac Sim zip 풀기 → `Isaac/IsaacSim_6.1.0`, `post_install.sh` |
   | autoware | Autoware 하위 저장소 (`env/autoware_src_exact.repos`) → 패치 → rosdep → colcon build (1–2시간) |
   | lab | (`--with-lab`) Isaac Lab 설치, Franka·OMY 과제 |

   이미 된 단계는 건너뛰므로 중간에 멈추면 다시 돌리면 된다. 한 단계만은 `./setup.sh --only data,isaac` 처럼 한다.
4. **서버 웹 데모.** `~/Jazzy/Autoware/autoware/src/manipulator/scripts/run_web.sh ~/web_runs/r1` 로 띄우고 노트북에서 `ssh -N -L 8093:127.0.0.1:8093 <사용자>@<서버>` → 브라우저 `http://localhost:8093`. 자세한 것은 [01 의 docs/server_web_demo.md](https://github.com/NEW_ORG/01-Issac_Autoware/blob/main/src/manipulator/docs/server_web_demo.md).

## 큰 파일을 바꿨을 때 (원래 컴퓨터)

```bash
cd ~/Jazzy && export PATH=~/Jazzy/Isaac/venvs/dvc/bin:$PATH
tar -cf data/maps.tar Autoware/maps          # 바뀐 폴더를 다시 묶는다 (assets: Isaac/assets, pick_policy: Isaac/logs/pick/policy, media: Isaac/media, recordings·ppt: 아래)
dvc add data/maps.tar && dvc push data/maps.tar.dvc
git add data/maps.tar.dvc && git commit -m "data: update maps" && git push
```

`media`·`recordings`·`ppt` 의 `.dvc` 는 `remote: onedrive` 줄이 있어야 OneDrive 로 간다 (`dvc add` 가 그 줄을 지우면 다시 넣는다).
recordings·ppt 는 폴더 일부만 묶는다 (프레임·사본 빼고).

```bash
V=Isaac/logs/video1213; tar -cf data/recordings.tar --exclude=__pycache__ $V/runs/*/rviz.mkv $V/*.py $V/*.sh $V/*.log $V/rec
tar -cf data/ppt.tar --exclude=__pycache__ --exclude=Isaac/logs/ppt1213/backup --exclude=Isaac/logs/ppt1213/render Isaac/logs/ppt1213
```

- 구매 모델 (CGTrader) 에서 만든 장면이 `Isaac/assets` 에 들어 있으므로 **이 저장소와 DVC 원격은 비공개로 둔다.**
- `.dvcignore` 는 DVC 가 `~/Jazzy` 전체를 훑지 않게 막는다. 새 자리를 DVC 로 넣으려면 `.gitignore` 와 `.dvcignore` 양쪽에 풀어 줘야 한다 (두 파일 머리의 주의 참고).

## 이 저장소의 파일

| 파일 | 내용 |
|---|---|
| `setup.sh` | 한 번에 세우기 |
| `project.repos` | 코드 저장소 4개 |
| `env/` | 버전 (`versions.txt`), ROS 패키지 (`apt_ros_jazzy.txt`), Autoware 하위 저장소의 정확한 commit (`autoware_src_exact.repos`), pip 목록 |
| `data/*.tar.dvc`, `Isaac/*.zip.dvc`, `.dvc/config` | 큰 파일 표와 DVC 원격 (tar·zip 자체는 git 에 없음) |
| `.gitignore`, `.dvcignore` | `~/Jazzy` 전체를 무시하고 위 파일만 추적 |
