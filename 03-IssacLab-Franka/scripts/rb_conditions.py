# Ridgeback 들기 정책 평가 조건 (인식 출처·오차 크기·들린 동안 처리). 판정 기준은 context-notes 2026-10-24 'R3 평가 규칙'
import math

from franka_mm.mdp import PerceptionErrorCfg as Err
from franka_mm.tasks.lift_ridgeback.env_cfg import MARKER_TRAIN, REST_Z_LINK0

MP_SCALE = 2.45  # 비관 마커 3D RMS 26.74 mm / 명목 10.91 mm (R1 조건표)
HARSH_SCALE = 3.5  # 학습 범위 (0.5–2.5) 밖
ROBOT_FIXED = dict(extr_rot_fixed=(0.0, 0.0, math.radians(0.6)), extr_trans_fixed=(0.0, 0.008, 0.0))  # 로봇 한 대 최악 (R1 과 같음)
LIFT_Z_FRAME = REST_Z_LINK0 + 0.019  # [m, panda_link0 z] 집기 전·후를 나누는 높이 (관측 항 lift_z 와 같음)


def _marker(scale: float, post_grasp: str, drop: float = 0.5, **kw) -> dict:
    err = MARKER_TRAIN.replace(scale_range=(scale, scale), post_grasp=post_grasp, drop_prob=drop, **kw)
    return {"source": "model", "error": err}


def conditions(which: str = "main") -> list[tuple[str, dict]]:
    """(조건 이름, 관측 항 파라미터) 를 실행 순서대로. main 은 판정 C0–C2·C5, harsh 는 학습 범위 밖 C3 용, p0 은 장면 앱 등가 평가용이다."""
    gt = ("GT", {"source": "gt", "error": None})
    if which == "main":
        return [
            gt,
            ("Mn_hand", _marker(1.0, "gt")),
            ("Mn_hold", _marker(1.0, "hold")),
            ("Mp_hand", _marker(MP_SCALE, "gt")),
            ("Mp_hold", _marker(MP_SCALE, "hold")),
            ("Robot_hand", _marker(1.0, "gt", extr_trans_std=0.0, extr_rot_std=0.0, **ROBOT_FIXED)),
        ]
    if which == "p0":
        return [gt, ("Mn_hand", _marker(1.0, "gt"))]
    if which == "harsh":
        return [gt, ("Mn_hand", _marker(1.0, "gt")), ("X_hold", _marker(HARSH_SCALE, "hold", drop=0.8))]
    raise ValueError(f"Unknown condition set '{which}'. Expected 'main', 'harsh' or 'p0'.")
