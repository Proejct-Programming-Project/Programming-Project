# 팔 집기 상태기계. 접은 자세 → 첫 검출 → 펼치기 → 안정 → 정책 → 유지 → 끝 → (되접기) 놓기 → 물리기 → 접기 (Kit 없이 시험할 수 있게 입력·출력만 다룬다)
from dataclasses import dataclass

import numpy as np

STATES = ("STOWED", "DETECT", "UNFOLD", "SETTLE", "POLICY", "HOLD", "DONE", "RELEASE", "RETRACT", "FOLD")


@dataclass
class FsmCfg:
    unfold_s: float = 2.0  # [s] 접은 자세 → 준비 자세 관절 보간 시간
    settle_qd: float = 0.01  # [rad/s] 이 미만이면 안정
    settle_timeout_s: float = 2.0
    detect_timeout_s: float = 2.0  # 접은 자세에서 첫 유효 검출을 기다리는 시간. 넘으면 실패
    policy_steps: int = 360  # 학습 에피소드 6 s (장면 앱 1/60 s 물리, 정책 매 step)
    success_streak: int = 10  # 성공 조건이 이만큼 이어지면 HOLD
    hold_s: float = 2.0  # HOLD 동안 정책을 계속 돌리며 들고 있는지 본다 (성공까지 보통 0.5 s 라 학습 에피소드 6 s 안)
    release_s: float = 0.5  # 되접기. 그리퍼를 열고 기다리는 시간
    retract_s: float = 1.0  # 마지막 관절 목표 → 준비 자세 보간 시간
    fold_settle_s: float = 0.5  # 준비 자세 → 접은 자세 보간 (unfold_s) 뒤 기다리는 시간


class PickFsm:
    """step 마다 :meth:`update` 를 부른다. 돌려주는 dict 의 arm 은 팔이 할 일이다.

    arm: "stow" (접은 자세 유지, USD 게인), "unfold" (frac 만큼 보간, USD 게인), "ready" (준비 자세, 학습 게인),
    "policy" (정책 행동, 학습 게인. POLICY 와 HOLD, 들고 끝난 DONE), "release" (들어설 때의 실제 관절 각 고정·그리퍼 열기, 학습 게인),
    "retract" (그 관절 목표 → 준비 자세 frac 보간, 학습 게인),
    "fold" (준비 자세 → 접은 자세 frac 보간, USD 게인).

    첫 검출은 팔을 펴기 전 (접은 자세) 에 한다. 준비 자세에서는 손목·손이 정면 가운데 큐브를 두 카메라에서 함께 가린다
    (P2 탐침 첫 판 58/64). 측정은 유지되고 정책 동안 보이면 고쳐진다.
    HOLD 에서 팔을 멈추고 그리퍼만 닫으면 떨어뜨린다 (P1b smoke 10/10). 정책은 그리퍼를 step 마다 열고 닫으며 쥐고 있어서,
    정지 + 닫기는 학습 밖이고 '열기' step 에 넘어가면 이미 벌어진 손가락이 큐브를 놓친다. 그래서 HOLD 도 정책을 계속 돌린다.
    """

    def __init__(self, cfg: FsmCfg = FsmCfg()):
        self.cfg = cfg
        self.reset()

    def reset(self):
        self.state, self.t0, self.k, self.streak = "STOWED", 0.0, 0, 0
        self.result = None  # {"success": bool, "held": bool, "reason": str}
        self.success_seen = False

    def start(self, t: float, skip_unfold: bool = False):
        """STOWED 에서만 시작한다 (DETECT 부터). skip_unfold 면 이미 준비 자세라고 보고 검출 뒤 SETTLE 로."""
        if self.state != "STOWED":
            return False
        self.k, self.streak, self.result, self.success_seen, self.skip_unfold = 0, 0, None, False, skip_unfold
        self._go("DETECT", t)
        return True

    def request_stow(self, t: float):
        """DONE 에서만 되접기를 시작한다 (결과는 남겨 둔다)."""
        if self.state != "DONE":
            return False
        self._go("RELEASE", t)
        return True

    def _go(self, state, t):
        self.state, self.t0 = state, t

    def _finish(self, t, success, held, reason):
        self.result = {"success": success, "held": held, "reason": reason}
        self._go("DONE", t)

    def update(self, t: float, qd_max: float = 0.0, detected: bool = True, success_now: bool = False, lifted: bool = True) -> dict:
        """t sim 시각 [s], qd_max 팔 관절 속도 최대 [rad/s], detected 유효 검출이 한 번이라도 있었는가,
        success_now 이번 step 에 학습 성공 조건 (들림 + 목표 5 cm), lifted 큐브가 들려 있는가 (HOLD 판정)."""
        c, dt = self.cfg, t - self.t0
        s = self.state
        hold = "ready" if getattr(self, "skip_unfold", False) else "stow"
        if s == "DETECT":
            if detected:
                if self.skip_unfold:
                    self._go("SETTLE", t)
                    return {"arm": "ready"}
                self._go("UNFOLD", t)
                return {"arm": "unfold", "frac": 0.0}
            if dt > c.detect_timeout_s:
                self._finish(t, False, False, "물체를 검출하지 못함")
            return {"arm": hold}
        if s == "UNFOLD":
            if dt >= c.unfold_s:
                self._go("SETTLE", t)
                return {"arm": "ready"}
            return {"arm": "unfold", "frac": float(np.clip(dt / c.unfold_s, 0.0, 1.0))}
        if s == "SETTLE":
            if qd_max < c.settle_qd:
                self._go("POLICY", t)
                self.k = 0
            elif dt > c.settle_timeout_s:
                self._finish(t, False, False, "준비 자세에서 안정되지 않음")
            return {"arm": "ready"}
        if s == "POLICY":
            self.k += 1
            self.streak = self.streak + 1 if success_now else 0
            self.success_seen |= success_now
            if self.streak >= c.success_streak:
                self._go("HOLD", t)
                return {"arm": "policy"}
            if self.k >= c.policy_steps:
                self._finish(t, self.success_seen, False, "정책 시간 끝" + (" (성공 조건을 지났지만 유지 못 함)" if self.success_seen else ""))
                return {"arm": "ready"}
            return {"arm": "policy"}
        if s == "HOLD":
            if not lifted:
                self._finish(t, True, False, "유지 중 떨어뜨림")
                return {"arm": "ready"}
            if dt >= c.hold_s:
                self._finish(t, True, True, "들어서 유지")
            return {"arm": "policy"}
        if s == "RELEASE":
            if dt >= c.release_s:
                self._go("RETRACT", t)
                return {"arm": "retract", "frac": 0.0}
            return {"arm": "release"}
        if s == "RETRACT":
            if dt >= c.retract_s:
                self._go("FOLD", t)
                return {"arm": "fold", "frac": 0.0}
            return {"arm": "retract", "frac": float(np.clip(dt / c.retract_s, 0.0, 1.0))}
        if s == "FOLD":
            if dt >= c.unfold_s + c.fold_settle_s:
                self._go("STOWED", t)
                return {"arm": "stow"}
            return {"arm": "fold", "frac": float(np.clip(dt / c.unfold_s, 0.0, 1.0))}
        if s == "DONE":
            return {"arm": "policy" if self.result["held"] else "ready"}
        return {"arm": "stow"}
