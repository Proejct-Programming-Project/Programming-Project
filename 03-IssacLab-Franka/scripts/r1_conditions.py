# R1 스윕 조건 31개와 '같은 크기' 정규화 상수를 실행 전에 고정해 둔 표 (근거와 판정 규칙은 context-notes 2026-10-23 R1 판정 규칙)
import math
import random

from franka_mm.mdp import PerceptionErrorCfg as Err

K_L = 0.028108  # [m/px] 탁자 위 정지 큐브 (생성 범위 균등) 에서 꼭짓점 1 px 이 만드는 3D RMS (기본 마스트 카메라, 격자 적분)
L_SHARE = (0.5290, 0.1751, 0.2959)  # 꼭짓점 오차의 축별 분산 몫 x/y/z (같은 적분)
RHO = 0.25  # 꼭짓점 흔들림 / 고정 (문헌 0.05 / 0.2 px)
LEVELS_CM = (1, 2, 4, 8)  # 구조 비교 크기 = 집기 전 3D RMS [cm]
MN = dict(px_fix=0.2, px_jit=0.05, extr_trans_std=0.004, extr_rot_std=math.radians(0.3))  # 마커 명목
MP = dict(px_fix=0.3, px_jit=0.1, extr_trans_std=0.010, extr_rot_std=math.radians(0.9))  # 마커 비관
NO_EXT = dict(extr_trans_std=0.0, extr_rot_std=0.0)
NO_PX = dict(px_fix=0.0, px_jit=0.0)
ROBOT_FIXED = dict(extr_rot_fixed=(0.0, 0.0, math.radians(0.6)), extr_trans_fixed=(0.0, 0.008, 0.0))  # 로봇 한 대 최악 (Mn 의 2σ, +y 쪽)
MAP_N = 0.03743  # [m/축] 지도 명목. 측위 5 cm (2D) ⊕ yaw 1° × 0.815 m ⊕ 배치 1 cm → 수평 52.94 mm
MAP_O = 0.01632  # [m/축] 지도 낙관. 측위 2 cm ⊕ yaw 0.4° × 0.815 m ⊕ 배치 1 cm → 수평 23.07 mm
PILOT = ("G0", "B4", "L4", "Mn_hold", "Mn_robot", "Pn", "D90", "G1")  # GPU 첫 관문 (짝·A/A·크기·놓침 확인)


def _marker(r: float) -> dict:
    fix = r / (K_L * math.sqrt(1 + RHO**2))
    return dict(px_fix=fix, px_jit=RHO * fix)


def table() -> dict[str, tuple[Err, float]]:
    """조건 이름 → (오차 설정, 리셋 뒤 k = 10 스냅숏의 집기 전 3D RMS 목표 [m]). 정답 조건 G0·G1·G2 는 :func:`conditions` 가 넣는다."""
    c = {}
    for cm in LEVELS_CM:
        r = cm / 100
        s = r / math.sqrt(3)
        c[f"I{cm}"] = (Err(jitter_std=(s, s, s), post_grasp="gt"), r)
        c[f"B{cm}"] = (Err(bias_std=(s, s, s), post_grasp="gt"), r)
        c[f"L{cm}"] = (Err(**_marker(r), post_grasp="gt"), r)
    c["BL2"] = (Err(bias_std=tuple(0.02 * math.sqrt(f) for f in L_SHARE), post_grasp="gt"), 0.02)
    c["F"] = (Err(post_grasp="hold"), 0.0)
    c["D50"] = (Err(drop_prob=0.5), 0.0)
    c["D90"] = (Err(drop_prob=0.9), 0.0)
    for pg in ("gt", "hold", "model"):
        c[f"Mn_{pg}"] = (Err(**MN, post_grasp=pg), 0.01091)
    c["Mn_noext"] = (Err(**{**MN, **NO_EXT}, post_grasp="gt"), 0.00579)
    c["Mn_nopx"] = (Err(**{**MN, **NO_PX}, post_grasp="gt"), 0.00924)
    c["Mn_robot"] = (Err(**{**MN, **NO_EXT}, **ROBOT_FIXED, post_grasp="gt"), 0.01581)
    for pg in ("gt", "hold"):
        c[f"Mp_{pg}"] = (Err(**MP, post_grasp=pg), 0.02674)
    c["Mp_noext"] = (Err(**{**MP, **NO_EXT}, post_grasp="gt"), 0.00889)
    c["Mp_nopx"] = (Err(**{**MP, **NO_PX}, post_grasp="gt"), 0.02522)
    c["Pn"] = (Err(bias_std=(MAP_N, MAP_N, 0.0), drop_prob=1.0, post_grasp="gt"), 0.05294)
    c["Po"] = (Err(bias_std=(MAP_O, MAP_O, 0.0), drop_prob=1.0, post_grasp="gt"), 0.02307)
    return c


def conditions(seed: int, which: str = "r1") -> list[tuple[str, str, Err | None, float]]:
    """(이름, source, error, 목표 RMS [m]) 를 실행 순서대로 준다.

    ``"r1"`` 은 G0 처음, G1 가운데 (16번째), G2 끝이고 나머지 28개는 ``random.Random(seed)`` 로 섞는다.
    ``"pilot"`` 은 :data:`PILOT` 순서다.
    """
    tab = table()
    if which == "pilot":
        return [(n, "gt", None, 0.0) if n.startswith("G") else (n, "model", *tab[n]) for n in PILOT]
    if which != "r1":
        raise ValueError(f"Unknown condition set '{which}'. Expected 'r1' or 'pilot'.")
    rest = [(name, "model", err, rms) for name, (err, rms) in tab.items()]
    random.Random(seed).shuffle(rest)
    half = len(rest) // 2
    return [("G0", "gt", None, 0.0), *rest[:half], ("G1", "gt", None, 0.0), *rest[half:], ("G2", "gt", None, 0.0)]
