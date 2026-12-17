#!/bin/bash
# 공식 autoware_launch 에 Isaac 선택지(e2e_simulator simulator_type:=isaac) 패치를 적용하는 스크립트. Autoware 소스를 새로 받은 뒤 한 번 돌린다
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
WS=$(cd "$HERE/../../.." && pwd)  # src/manipulator/patches → 작업공간 루트
LAUNCH=$WS/src/launcher/autoware_launch
PATCH=$HERE/autoware_launch/isaac.patch

if git -C "$LAUNCH" apply --reverse --check "$PATCH" 2>/dev/null; then
    echo "이미 적용됨: $PATCH"
    exit 0
fi
git -C "$LAUNCH" apply "$PATCH"
echo "적용 완료: $PATCH"
echo "새 파일 반영: cd $WS && colcon build --symlink-install --packages-select autoware_launch"
