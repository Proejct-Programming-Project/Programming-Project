# arm_state (주행 가능 팔 상태) 와 goal_web 의 팔 거절 규칙 (바쁨·끊김·받은 적 없음) 시험
import time
from types import SimpleNamespace

from autoware_isaac_interface import arm_state
from autoware_isaac_interface.goal_web import GoalWeb


def test_busy():
    assert not arm_state.busy(None) and not arm_state.busy("STOWED") and not arm_state.busy("CARRY")
    assert all(arm_state.busy(s) for s in ("BUSY", "FAULT", "DETECT", "POLICY", "HOLD", "DONE", "RELEASE", "FOLD"))


def test_goal_web_arm_check():
    f = SimpleNamespace(arm=None, arm_t=None)
    assert GoalWeb.arm_check(f) is None  # 팔 없는 장면 (manual_control) 은 지금처럼 통과
    f.arm, f.arm_t = "CARRY", time.monotonic()
    assert GoalWeb.arm_check(f) is None
    f.arm = "BUSY"
    assert "일하는 중" in GoalWeb.arm_check(f)
    f.arm, f.arm_t = "STOWED", time.monotonic() - 3.0
    assert "끊겼다" in GoalWeb.arm_check(f)
