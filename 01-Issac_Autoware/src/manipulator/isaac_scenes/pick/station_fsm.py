# 정거장 상태기계: 도킹 (돌기 → 곧게 들어감) → 집기 (정책 넘겨받기·쥐기·운반 자세) 또는 놓기 (정해진 동작) → 나오기. Kit 없이 시험할 수 있게 숫자 입력·문자열 출력만 쓴다
"""단계 목록 (plan) 을 차례로 밟는다. 부르는 쪽 (deliver_scene) 이 단계마다 실제 제어를 하고 신호를 넘긴다.

단계 (kind, 인자).
- ("turn", yaw)        제자리 회전. 신호 yaw_err [rad].
- ("move", (x, y))     방향 그대로 곧게 이동 (도킹 들어가기·나오기). 신호 pos_err [m], gap [m] (차체–탁자, 안전 멈춤).
- ("pick",)            pick_scene ArmRunner 집기. 신호 runner_state·runner_result·takeover_ok.
- ("grip",)            넘겨받은 뒤 쥐기 (팔 측정 각 고정, 손가락 0). grip_s 뒤 held_ok 로 판정.
- ("arm", 이름, 초)    관절 보간 (목표는 부르는 쪽이 이름으로 안다. 시작은 그 단계에 들어설 때 측정 각).
- ("release",)         손가락 열기 release_s.
- ("retry",)           runner 되접기 (집기 단계에서 실패했을 때). runner_state 가 STOWED 가 되면 끝.
- ("wait", 초)
- ("held",)            held_s 뒤 held_ok 로 들림 확인 (바구니 싣기·꺼내기).
- ("solve",)           부르는 쪽이 들어설 때 경로를 (다시) 풀고 solved = (ok, 이유) 를 넘긴다. 실패하면 다시 하지 않고 끝낸다.
실패 처리.
- 집기·쥐기 실패는 한 번 (cfg.retries) 다시 한다. 집기 단계 실패는 runner 되접기, 쥐기 실패는 팔 접기 (열기 → 준비 → 접기) 뒤에 집기부터 다시.
- 다시 해도 실패하면 같은 방법으로 접고 나오기 단계 (plan 의 끝 두 단계) 만 밟는다. 끝 상태는 STOWED, 결과 ok False.
- 도킹 중 차체–탁자 거리가 min_gap 보다 작거나 이동·회전 시간이 넘으면 그 자리에서 멈춘다 (FAULT, 이후 단계 없음).
- start 의 fold (실패한 단계 종류 → 접기 단계), restart (다시 할 때 돌아갈 단계), fail_state (실패로 끝날 때 상태) 로 op 마다 바꾼다.
  기본값은 위 집기·놓기 동작과 같다. 재시작점이 계획에 없으면 다시 하지 않고 마지막 실패로 간다.
"""
import math
from dataclasses import dataclass

ARM_FOLD = [("release",), ("arm", "ready", 2.0), ("arm", "stow", 2.0), ("wait", 0.5)]  # 쥔 자세에서 접기 (준비 자세 경유 = P1b 검증 경로)


@dataclass
class StationCfg:
    yaw_tol: float = math.radians(0.3)
    pos_tol: float = 0.005  # [m]
    min_gap: float = 0.03  # [m] 차체–탁자 거리가 이보다 작아지면 멈춤
    move_timeout_s: float = 60.0
    takeover_timeout_s: float = 3.0  # HOLD 에 들어간 뒤 넘겨받기를 기다리는 시간
    pick_timeout_s: float = 30.0
    grip_s: float = 0.5
    release_s: float = 0.5
    retries: int = 1
    held_s: float = 0.3  # 들림 확인 (held) 단계에서 기다리는 시간


def pick_plan(yaw_table, dock_xy, start_xy, yaw0, to_carry_s=3.0):
    return [("turn", yaw_table), ("move", tuple(dock_xy)), ("pick",), ("grip",), ("arm", "carry", to_carry_s),
            ("move", tuple(start_xy)), ("turn", yaw0)]


def place_plan(yaw_table, dock_xy, start_xy, yaw0):
    return [("turn", yaw_table), ("move", tuple(dock_xy)), ("arm", "pre", 3.0), ("arm", "place", 1.5), ("release",),
            ("arm", "pre", 1.0), ("arm", "ready", 2.0), ("arm", "stow", 2.0), ("wait", 0.5), ("move", tuple(start_xy)), ("turn", yaw0)]


def stow_plan():
    return list(ARM_FOLD)


# 바구니 싣기·꺼내기. 팔 단계 이름 (to_slot·down·lift·away·back·home) 의 관절 경로는 부르는 쪽 (deliver_scene) 이 안다
LOAD_FOLD = {"held": [("arm", "back", 2.5)], "solve": [("arm", "back", 2.5)]}  # 칸 위에서 실패하면 운반 자세로 돌아간다
UNLOAD_FOLD = {"grip": [("release",), ("arm", "lift", 1.0), ("arm", "home", 2.5), ("wait", 0.5)],  # 열고 곧게 올라가 접는다
               "held": [("release",), ("arm", "home", 2.5), ("wait", 0.5)]}


def load_plan(t_move=2.5, t_down=1.5, t_up=1.0):
    """쥔 큐브를 칸에 싣고 접는다 (CARRY → STOWED). 칸 위에서 들림을 확인하고, 내리기 전에 손 안 오프셋으로 경로를 다시 푼다."""
    return [("arm", "to_slot", t_move), ("held",), ("solve",), ("arm", "down", t_down), ("release",), ("arm", "lift", t_up),
            ("arm", "away", t_move), ("wait", 0.5)]


def unload_plan(t_move=2.5, t_down=1.5, t_up=1.5):
    """칸 안 큐브를 쥐어 운반 자세로 (STOWED → CARRY). solve 는 그 순간 큐브 정답 자세로 경로를 푼다 (다시 할 때도)."""
    return [("solve",), ("arm", "to_slot", t_move), ("arm", "down", t_down), ("grip",), ("arm", "lift", t_up), ("held",),
            ("arm", "away", t_move)]


class StationFsm:
    """update(t, ...) 를 물리 step 마다 부른다. 돌려주는 dict 는 지금 단계 {kind, args, frac, new, dt} 이고, 끝났으면 None."""

    def __init__(self, cfg: StationCfg = StationCfg()):
        self.cfg = cfg
        self.state, self.op, self.result, self.log = "STOWED", None, None, []
        self.fold, self.restart, self.fail_state = {}, ("pick",), "STOWED"
        self.epoch = 0  # 단계에 들어설 때마다 1 씩 (실패로 계획이 바뀌어 같은 자리에 새 단계가 와도 부르는 쪽이 알아챈다)

    @property
    def busy(self):
        return self.op is not None

    def start(self, t, op, plan, done_state, fold=None, restart=("pick",), fail_state="STOWED"):
        """op 이름 ('pick'·'place'·'stow'·'load'·'unload'), 단계 목록, 성공하면 될 상태. 바쁘면 False.

        fold = 실패한 단계 종류 → 접기 단계 (없는 종류는 집기면 ("retry",), 그 밖은 ARM_FOLD), restart = 다시 할 때 돌아갈 단계
        (앞부분이 같은 마지막 단계, None 이면 다시 하지 않음), fail_state = 실패로 끝날 때 상태."""
        if self.busy or not plan:
            return False
        self.op, self.plan, self.done_state, self.k = op, list(plan), done_state, 0
        self.fold, self.restart, self.fail_state = dict(fold or {}), (tuple(restart) if restart else None), fail_state
        self.retries, self.failed, self.fault, self.result, self.log = 0, None, False, None, []
        self.state = "BUSY"
        self._enter(t)
        return True

    def _enter(self, t):
        self.t0, self.new, self.hold_t = t, True, None
        self.epoch += 1

    def _undock(self):
        """plan 끝의 나오기 두 단계 (move·turn). 없으면 빈 목록."""
        tail = self.plan[-2:]
        return tail if len(tail) == 2 and tail[0][0] == "move" and tail[1][0] == "turn" else []

    def _advance(self, t):
        self.log.append((self.plan[self.k][0], round(self.t0, 4), round(t, 4)))
        self.k += 1
        if self.k >= len(self.plan):
            self._finish(t)
        else:
            self._enter(t)

    def _fail(self, t, reason):
        kind = self.plan[self.k][0]
        self.log.append((kind + "!", round(self.t0, 4), round(t, 4)))
        if kind in self.fold:
            fold = list(self.fold[kind])
        else:
            fold = [("retry",)] if kind == "pick" else list(ARM_FOLD)
        i = None
        if self.restart is not None:  # 지금 단계까지 중 재시작점과 앞부분이 같은 마지막 단계 (집기면 마지막 집기)
            n = len(self.restart)
            hits = [j for j in range(self.k + 1) if tuple(self.plan[j][:n]) == self.restart]
            i = max(hits) if hits else None
        if self.retries < self.cfg.retries and i is not None:
            self.retries += 1
            self.plan = self.plan[:self.k] + fold + self.plan[i:]
        else:
            self.failed = reason
            self.plan = self.plan[:self.k] + fold + self._undock()
        self._next(t)

    def _abort(self, t, reason, fold=None):
        """다시 하지 않고 끝낸다 (fold 가 있으면 그 단계만 밟는다). solve 실패에 쓴다."""
        self.log.append((self.plan[self.k][0] + "!", round(self.t0, 4), round(t, 4)))
        self.failed = reason
        self.plan = self.plan[:self.k] + list(fold or [])
        self._next(t)

    def _next(self, t):
        if self.k >= len(self.plan):
            self._finish(t)
        else:
            self._enter(t)

    def _fault(self, t, reason):
        self.log.append((self.plan[self.k][0] + "!", round(self.t0, 4), round(t, 4)))
        self.failed, self.fault = reason, True
        self._finish(t)

    def _finish(self, t):
        ok = self.failed is None
        self.state = self.done_state if ok else ("FAULT" if self.fault else self.fail_state)
        self.result = {"op": self.op, "ok": ok, "reason": "완료" if ok else self.failed, "retries": self.retries,
                       "steps": [s[0] for s in self.log]}
        self.op = None

    def update(self, t, yaw_err=0.0, pos_err=0.0, gap=math.inf, runner_state=None, runner_result=None, takeover_ok=False,
               held_ok=False, solved=None):
        if not self.busy:
            return None
        c, (kind, *args) = self.cfg, self.plan[self.k]
        dt = t - self.t0
        out = {"kind": kind, "args": args, "frac": 0.0, "new": self.new, "dt": dt}
        self.new = False
        if kind == "turn":
            if abs(yaw_err) < c.yaw_tol:
                self._advance(t)
            elif dt > c.move_timeout_s:
                self._fault(t, f"회전 시간 초과 (오차 {math.degrees(yaw_err):.2f}°)")
        elif kind == "move":
            if gap < c.min_gap:
                self._fault(t, f"탁자에 너무 가까움 ({gap:.3f} m)")
            elif pos_err < c.pos_tol:
                self._advance(t)
            elif dt > c.move_timeout_s:
                self._fault(t, f"이동 시간 초과 (오차 {pos_err:.3f} m)")
        elif kind == "pick":
            r = runner_result or {}
            if runner_state in ("HOLD", "DONE") and self.hold_t is None:
                self.hold_t = t
            if takeover_ok and runner_state in ("HOLD", "DONE"):
                self._advance(t)
            elif runner_state == "DONE" and not r.get("held"):
                self._fail(t, f"집기 실패 ({r.get('reason')})")
            elif self.hold_t is not None and t - self.hold_t > c.takeover_timeout_s:
                self._fail(t, "넘겨받지 못함 (손가락이 쥔 채 멈추지 않음)")
            elif dt > c.pick_timeout_s:
                self._fail(t, "집기 시간 초과")
        elif kind == "grip":
            if dt >= c.grip_s:
                if held_ok:
                    self._advance(t)
                else:
                    self._fail(t, "쥠 확인 실패")
        elif kind == "arm":
            dur = float(args[1])
            out["frac"] = min(1.0, dt / dur) if dur > 0 else 1.0
            if dt >= dur:
                self._advance(t)
        elif kind == "release":
            if dt >= c.release_s:
                self._advance(t)
        elif kind == "retry":
            if runner_state == "STOWED":
                self._advance(t)
            elif dt > c.pick_timeout_s:
                self._fault(t, "되접기 시간 초과")
        elif kind == "wait":
            if dt >= float(args[0]):
                self._advance(t)
        elif kind == "held":
            if dt >= c.held_s:
                if held_ok:
                    self._advance(t)
                else:
                    self._fail(t, "들림 확인 실패")
        elif kind == "solve":
            ok, why = solved if solved is not None else (False, "결과 없음")
            if ok:
                self._advance(t)
            else:
                self._abort(t, f"경로 계산 실패 ({why})", self.fold.get("solve"))
        else:
            raise ValueError(f"모르는 단계 {kind}")
        return out
