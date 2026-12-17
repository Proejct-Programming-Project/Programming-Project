#!/bin/bash
# 한 번에 세우기: 확인 → 기본 apt → 도구 venv (dvc·vcstool) → 코드 4개 → 큰 파일 (DVC) → ROS 2 Jazzy·Autoware 의존성 → Isaac Sim 풀기 → Autoware 빌드
# 사용: ./setup.sh [--only 단계,단계] [--with-media] [--with-lab] [--dry-run]
#   단계          check base tools code data deps isaac autoware lab (기본: lab 빼고 전부, 이미 된 것은 건너뜀)
#   --with-media  영상 (OneDrive) 도 받는다. 발표 영상 Isaac/media, 12-13 RViz 녹화 원본, 발표 PPT
#   --with-lab    Isaac Lab 설치까지 (학습할 때만)
#   --dry-run     명령을 보여 주기만 한다
#   DVC 원격      Google Drive·OneDrive 를 rclone 으로 ~/Data/Drive/{gdrive,onedrive} 에 마운트해 둔다 (README). 다른 자리면 DVC_GDRIVE·DVC_ONEDRIVE 로 바꾼다
set -eo pipefail
usage() { sed -n 2,8p "$0" | sed 's/^# \{0,1\}//'; exit 2; }
ROOT=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
STEPS="check base tools code data deps isaac autoware"; MEDIA=0; DRY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --only) STEPS=${2//,/ }; shift 2 ;;
    --with-media) MEDIA=1; shift ;;
    --with-lab) STEPS="$STEPS lab"; shift ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) usage ;;
    *) echo "모르는 인자 $1"; usage ;;
  esac
done
DVC_GDRIVE=${DVC_GDRIVE:-$HOME/Data/Drive/gdrive/project_dvc}
DVC_ONEDRIVE=${DVC_ONEDRIVE:-"$HOME/Data/Drive/onedrive/project_media/dvc"}
TOOLS=$ROOT/Isaac/venvs/dvc                      # dvc·vcstool (apt 의 vcstool 과 안 부딪히게 venv)
AW=$ROOT/Autoware/autoware
ISAAC_ZIP=$ROOT/Isaac/isaac-sim-standalone-6.1.0-linux-x86_64.zip
ISAAC_SIM=$ROOT/Isaac/IsaacSim_6.1.0
TARS=(assets maps pick_policy)                   # data/<이름>.tar (~/Jazzy 기준 경로로 묶음: Isaac/assets, Autoware/maps, Isaac/logs/pick/policy). OneDrive 의 media·recordings·ppt 는 --with-media
NAV2="ros-jazzy-nav2-controller ros-jazzy-nav2-lifecycle-manager ros-jazzy-nav2-regulated-pure-pursuit-controller
  ros-jazzy-nav2-rotation-shim-controller ros-jazzy-nav2-mppi-controller ros-jazzy-nav2-graceful-controller
  ros-jazzy-nav2-dwb-controller ros-jazzy-nav2-velocity-smoother ros-jazzy-nav2-collision-monitor ros-jazzy-rmw-cyclonedds-cpp"

say() { echo -e "\e[36m[setup] $(date +%T) $*\e[m"; }
die() { echo -e "\e[31m[setup] 멈춤: $*\e[m" >&2; exit 1; }
run() { echo "  \$ $*"; [ $DRY = 1 ] || "$@"; }
has() { [[ " $STEPS " == *" $1 "* ]]; }
ros() { set +u; source /opt/ros/jazzy/setup.bash; }

if has check; then
  say "① 확인"
  [ "$ROOT" = "$HOME/Jazzy" ] || die "이 저장소는 ~/Jazzy 에 있어야 한다 (지금 $ROOT). 코드·시나리오가 ~/Jazzy/... 경로를 쓴다"
  . /etc/os-release; [ "$VERSION_ID" = 24.04 ] || say "주의: Ubuntu $VERSION_ID (ROS 2 Jazzy 는 24.04 기준)"
  command -v nvidia-smi > /dev/null && nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | sed 's/^/  GPU /' \
    || say "주의: nvidia-smi 없음 (Isaac Sim 에 NVIDIA 드라이버가 필요하다)"
  free=$(df -BG --output=avail "$ROOT" | tail -1 | tr -dc 0-9); [ "$free" -ge 120 ] || say "주의: 디스크 여유 ${free} GB (120 GB 이상 권장)"
  gh=$(ssh -T -o BatchMode=yes -o StrictHostKeyChecking=accept-new git@github.com 2>&1 || true)  # 성공해도 종료 코드 1
  grep -q "successfully authenticated" <<< "$gh" || die "GitHub SSH 가 안 된다. ssh-keygen -t ed25519 → ~/.ssh/id_ed25519.pub 를 GitHub 계정에 등록 (README 1번)"
  [ -d "$DVC_GDRIVE" ] || die "DVC 원격 $DVC_GDRIVE 가 없다. rclone 으로 Google Drive 를 ~/Data/Drive/gdrive 에 마운트 (README 2번)"
  [ $MEDIA = 0 ] || [ -d "$DVC_ONEDRIVE" ] || die "DVC 원격 $DVC_ONEDRIVE 가 없다. rclone 으로 OneDrive 를 ~/Data/Drive/onedrive 에 마운트 (README 2번)"
fi

if has base; then
  say "② 기본 apt (sudo)"
  run sudo apt-get update
  run sudo apt-get install -y git git-lfs curl unzip python3-venv python3-pip fuse3
  run git lfs install
fi

if has tools; then
  say "③ 도구 venv ($TOOLS: dvc·vcstool)"
  [ -x "$TOOLS/bin/pip" ] || run python3 -m venv "$TOOLS"
  "$TOOLS/bin/dvc" --version > /dev/null 2>&1 && "$TOOLS/bin/vcs" --version > /dev/null 2>&1 \
    || run "$TOOLS/bin/pip" install -q dvc vcstool "setuptools<81"   # vcstool 이 pkg_resources 를 씀 (setuptools 81 부터 없음)
fi
export PATH=$TOOLS/bin:$PATH

if has code; then
  say "④ 코드 4개 (project.repos)"
  (cd "$ROOT" && run vcs import --skip-existing --input project.repos .)
fi

if has data; then
  say "⑤ 큰 파일 (DVC pull → data/*.tar 풀기, Google Drive$([ $MEDIA = 1 ] && echo '·OneDrive'))"
  cd "$ROOT"
  run dvc remote modify --local gdrive url "$DVC_GDRIVE"
  # DVC 3.67 은 설정 파일에 한글을 못 쓴다 (configobj 가 ascii 로 쓰다 실패하며 설정을 비움).
  # 그래서 .dvc/config 의 onedrive 주소는 ASCII 링크 이름 onedrive_remote 로 두고, 링크가 실제 폴더를 가리킨다.
  run ln -sfn "$DVC_ONEDRIVE" .dvc/onedrive_remote
  run dvc config --local cache.type reflink,symlink,copy   # 받은 tar·zip 을 cache 와 작업 자리에 두 번 두지 않게
  names=("${TARS[@]}"); [ $MEDIA = 0 ] || names+=(media recordings ppt)
  t=(Isaac/isaac-sim-standalone-6.1.0-linux-x86_64.zip.dvc); for n in "${names[@]}"; do t+=(data/$n.tar.dvc); done
  run dvc pull "${t[@]}"
  for n in "${names[@]}"; do run tar -xf "data/$n.tar" -C "$ROOT" --skip-old-files; done   # 이미 있는 파일은 그대로 둔다
fi

if has deps; then
  say "⑥ ROS 2 Jazzy·Autoware 의존성 (Autoware 공식 setup-dev-env.sh, sudo, 수십 분) + Nav2"
  [ -x "$AW/setup-dev-env.sh" ] || die "$AW 가 없다 (code 단계 먼저)"
  (cd "$AW" && run ./setup-dev-env.sh universe -y --no-nvidia --ros-distro jazzy)
  run sudo apt-get install -y $NAV2
fi

if has isaac; then
  say "⑦ Isaac Sim 6.1.0 ($ISAAC_SIM)"
  if [ ! -x "$ISAAC_SIM/python.sh" ]; then
    [ -f "$ISAAC_ZIP" ] || die "$ISAAC_ZIP 가 없다 (data 단계 먼저)"
    run unzip -q "$ISAAC_ZIP" -d "$ISAAC_SIM"
    run "$ISAAC_SIM/post_install.sh"
  fi
fi

if has autoware; then
  say "⑧ Autoware 하위 저장소 (정확한 commit) → 패치 → rosdep → colcon build (1–2시간)"
  [ -d /opt/ros/jazzy ] || die "ROS 2 Jazzy 가 없다 (deps 단계 먼저)"
  cd "$AW"; ros
  run vcs import --skip-existing --input "$ROOT/env/autoware_src_exact.repos" src
  run src/manipulator/patches/apply_patches.sh
  [ -f /etc/ros/rosdep/sources.list.d/20-default.list ] || run sudo rosdep init
  run rosdep update --rosdistro jazzy
  run rosdep install -y --from-paths src --ignore-src --rosdistro jazzy
  run colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release
fi

if has lab; then
  say "⑨ Isaac Lab (학습용)"
  cd "$ROOT/Isaac/IsaacLab"
  [ -e _isaac_sim ] || run ln -s "$ISAAC_SIM" _isaac_sim
  run ./isaaclab.sh --install
  run ./isaaclab.sh -p -m pip install --no-deps -e ../franka_mm_lab/source/franka_mm -e ../cyclo_lab/source/cyclo_lab
fi

say "끝. 서버 웹 데모는 이렇게 띄운다 (안내: Autoware/autoware/src/manipulator/docs/server_web_demo.md)"
echo "  $AW/src/manipulator/scripts/run_web.sh ~/web_runs/r1"
