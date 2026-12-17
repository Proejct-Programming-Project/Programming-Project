# 팔 상태 문자열 규칙 (ROS 없음): 주행해도 되는 상태와 바쁨 판정. isaac_interface (인터록 2층)·goal_web·deliver_mission 이 같이 쓴다
"""장면 앱이 /isaac/arm/status (JSON) 의 state 로 내는 값.

- pick_scene. STOWED, DETECT, UNFOLD, SETTLE, POLICY, HOLD, DONE, RELEASE, RETRACT, FOLD.
- deliver_scene. STOWED, CARRY (큐브를 쥔 운반 자세, 주행 가능), BUSY (도킹·팔 일), FAULT (안전 멈춤).
"""
DRIVE_OK = ("STOWED", "CARRY")


def busy(state):
    """팔이 바빠 주행하면 안 되는가. 상태를 받은 적이 없으면 (None, 팔 없는 장면) 바쁘지 않다."""
    return state is not None and state not in DRIVE_OK
