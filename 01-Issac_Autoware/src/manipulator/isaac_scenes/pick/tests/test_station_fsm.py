# station_fsm (도킹·집기 넘겨받기·쥐기·운반·놓기·다시 하기·안전 멈춤) 시험. 단계마다 가짜 신호를 내는 작은 환경으로 돌린다
# 실행: python3 tests/test_station_fsm.py (pick 폴더에서)
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import station_fsm as sf  # noqa: E402

DT = 1.0 / 60.0


class Env:
    """단계별 가짜 신호. pick_outcomes = 집기 시도마다 'ok'·'fail'·'stuck', grip_outcomes = 쥐기마다 True/False."""

    def __init__(self, pick_outcomes=("ok",), grip_outcomes=(True,), gap_min=0.5, held_outcomes=(True,), solve_outcomes=(True,)):
        self.pick_outcomes, self.grip_outcomes, self.gap_min = list(pick_outcomes), list(grip_outcomes), gap_min
        self.held_outcomes, self.solve_outcomes = list(held_outcomes), list(solve_outcomes)  # 바구니 싣기·꺼내기 (held·solve 단계마다)
        self.n_pick = self.n_grip = self.n_held = self.n_solve = 0

    def signals(self, fsm, t):
        kind = fsm.plan[fsm.k][0]
        dt = t - fsm.t0
        if kind == "turn":
            return {"yaw_err": max(0.0, 0.3 - 0.5 * dt)}
        if kind == "move":
            return {"pos_err": max(0.0, 1.0 - 0.5 * dt), "gap": max(self.gap_min, 1.0 - 0.5 * dt)}
        if kind == "pick":
            if fsm.new:
                self.n_pick += 1
            how = self.pick_outcomes[min(self.n_pick, len(self.pick_outcomes)) - 1]
            if dt < 3.0:
                return {"runner_state": "POLICY"}
            if how == "fail":
                return {"runner_state": "DONE", "runner_result": {"success": False, "held": False, "reason": "정책 시간 끝"}}
            if how == "stuck":
                return {"runner_state": "HOLD" if dt < 5.0 else "DONE", "runner_result": {"success": True, "held": True}}
            return {"runner_state": "HOLD", "takeover_ok": dt >= 3.2}
        if kind == "grip":
            if fsm.new:
                self.n_grip += 1
            return {"held_ok": self.grip_outcomes[min(self.n_grip, len(self.grip_outcomes)) - 1]}
        if kind == "retry":
            return {"runner_state": "STOWED" if dt > 2.0 else "FOLD"}
        if kind == "held":
            if fsm.new:
                self.n_held += 1
            return {"held_ok": self.held_outcomes[min(self.n_held, len(self.held_outcomes)) - 1]}
        if kind == "solve":
            if fsm.new:
                self.n_solve += 1
            ok = self.solve_outcomes[min(self.n_solve, len(self.solve_outcomes)) - 1]
            return {"solved": (ok, "시험")}
        return {}


def run(fsm, env, t_max=300.0):
    t, fracs = 0.0, []
    while fsm.busy and t < t_max:
        sig = env.signals(fsm, t)
        out = fsm.update(t, **sig)
        if out and out["kind"] == "arm":
            fracs.append(out["frac"])
        t += DT
    assert not fsm.busy, "끝나지 않음"
    return fracs


def pick(fsm):
    assert fsm.start(0.0, "pick", sf.pick_plan(0.0, (3.0, 0.0), (0.0, 0.0), -math.pi / 2), "CARRY")


def test_pick_happy():
    fsm = sf.StationFsm()
    pick(fsm)
    assert not fsm.start(0.0, "pick", sf.pick_plan(0, (1, 0), (0, 0), 0), "CARRY")  # 바쁘면 거절
    run(fsm, Env())
    assert fsm.state == "CARRY" and fsm.result["ok"] and fsm.result["retries"] == 0
    assert fsm.result["steps"] == ["turn", "move", "pick", "grip", "arm", "move", "turn"], fsm.result


def test_pick_retry_then_ok():
    fsm = sf.StationFsm()
    pick(fsm)
    run(fsm, Env(pick_outcomes=("fail", "ok")))
    assert fsm.state == "CARRY" and fsm.result["ok"] and fsm.result["retries"] == 1
    assert fsm.result["steps"] == ["turn", "move", "pick!", "retry", "pick", "grip", "arm", "move", "turn"], fsm.result


def test_pick_fail_twice():
    fsm = sf.StationFsm()
    pick(fsm)
    run(fsm, Env(pick_outcomes=("fail", "fail")))
    assert fsm.state == "STOWED" and not fsm.result["ok"] and "집기 실패" in fsm.result["reason"]
    assert fsm.result["steps"] == ["turn", "move", "pick!", "retry", "pick!", "retry", "move", "turn"], fsm.result


def test_grip_fail_retry():
    fsm = sf.StationFsm()
    pick(fsm)
    run(fsm, Env(grip_outcomes=(False, True)))
    assert fsm.state == "CARRY" and fsm.result["retries"] == 1
    assert fsm.result["steps"] == ["turn", "move", "pick", "grip!", "release", "arm", "arm", "wait", "pick", "grip", "arm", "move",
                                   "turn"], fsm.result


def test_takeover_timeout():
    fsm = sf.StationFsm()
    pick(fsm)
    run(fsm, Env(pick_outcomes=("stuck", "stuck")))
    assert fsm.state == "STOWED" and "넘겨받지 못함" in fsm.result["reason"], fsm.result
    assert fsm.result["steps"].count("pick!") == 2


def test_dock_fault():
    fsm = sf.StationFsm()
    pick(fsm)
    run(fsm, Env(gap_min=0.02))
    assert fsm.state == "FAULT" and not fsm.result["ok"] and "너무 가까움" in fsm.result["reason"]
    assert fsm.result["steps"] == ["turn", "move!"], fsm.result  # 그 자리에서 멈추고 더 움직이지 않는다


def test_place_and_stow():
    fsm = sf.StationFsm()
    assert fsm.start(0.0, "place", sf.place_plan(math.pi / 2, (0.0, 3.0), (0.0, 0.0), 0.0), "STOWED")
    fracs = run(fsm, Env())
    assert fsm.state == "STOWED" and fsm.result["ok"]
    assert fsm.result["steps"] == ["turn", "move", "arm", "arm", "release", "arm", "arm", "arm", "wait", "move", "turn"], fsm.result
    assert max(fracs) == 1.0 and 0.0 < min(fracs) <= DT / 1.0 + 1e-9  # 첫 update 는 들어선 뒤 한 step (DT / 가장 짧은 1 s 단계)
    fsm = sf.StationFsm()
    assert fsm.start(0.0, "stow", sf.stow_plan(), "STOWED")
    run(fsm, Env())
    assert fsm.result["steps"] == ["release", "arm", "arm", "wait"] and fsm.state == "STOWED"


def load(fsm):
    assert fsm.start(0.0, "load", sf.load_plan(), "STOWED", fold=sf.LOAD_FOLD, restart=None, fail_state="CARRY")


def unload(fsm):
    assert fsm.start(0.0, "unload", sf.unload_plan(), "CARRY", fold=sf.UNLOAD_FOLD, restart=("solve",), fail_state="STOWED")


def test_load_happy():
    fsm = sf.StationFsm()
    load(fsm)
    run(fsm, Env())
    assert fsm.state == "STOWED" and fsm.result["ok"] and fsm.result["retries"] == 0
    assert fsm.result["steps"] == ["arm", "held", "solve", "arm", "release", "arm", "arm", "wait"], fsm.result


def test_load_held_fail():
    fsm = sf.StationFsm()
    load(fsm)
    run(fsm, Env(held_outcomes=(False,)))
    assert fsm.state == "CARRY" and not fsm.result["ok"] and fsm.result["retries"] == 0 and "들림" in fsm.result["reason"]
    assert fsm.result["steps"] == ["arm", "held!", "arm"], fsm.result  # 다시 하지 않고 운반 자세로 (back)


def test_load_solve_fail():
    fsm = sf.StationFsm()
    load(fsm)
    run(fsm, Env(solve_outcomes=(False,)))
    assert fsm.state == "CARRY" and not fsm.result["ok"] and "경로 계산 실패" in fsm.result["reason"]
    assert fsm.result["steps"] == ["arm", "held", "solve!", "arm"], fsm.result


def test_unload_happy():
    fsm = sf.StationFsm()
    unload(fsm)
    run(fsm, Env())
    assert fsm.state == "CARRY" and fsm.result["ok"] and fsm.result["retries"] == 0
    assert fsm.result["steps"] == ["solve", "arm", "arm", "grip", "arm", "held", "arm"], fsm.result


def test_unload_grip_retry_ok():
    fsm = sf.StationFsm()
    unload(fsm)
    run(fsm, Env(grip_outcomes=(False, True)))
    assert fsm.state == "CARRY" and fsm.result["ok"] and fsm.result["retries"] == 1
    assert fsm.result["steps"] == ["solve", "arm", "arm", "grip!", "release", "arm", "arm", "wait", "solve", "arm", "arm", "grip",
                                   "arm", "held", "arm"], fsm.result


def test_unload_held_fail_twice():
    fsm = sf.StationFsm()
    unload(fsm)
    run(fsm, Env(held_outcomes=(False, False)))
    assert fsm.state == "STOWED" and not fsm.result["ok"] and fsm.result["retries"] == 1 and "들림" in fsm.result["reason"]
    assert fsm.result["steps"] == ["solve", "arm", "arm", "grip", "arm", "held!", "release", "arm", "wait", "solve", "arm", "arm",
                                   "grip", "arm", "held!", "release", "arm", "wait"], fsm.result


def test_unload_solve_fail_on_retry():
    fsm = sf.StationFsm()
    unload(fsm)
    run(fsm, Env(grip_outcomes=(False,), solve_outcomes=(True, False)))
    assert fsm.state == "STOWED" and not fsm.result["ok"] and "경로 계산 실패" in fsm.result["reason"]
    assert fsm.result["steps"] == ["solve", "arm", "arm", "grip!", "release", "arm", "arm", "wait", "solve!"], fsm.result  # 접은 채 끝


def test_no_restart_point_no_crash():
    fsm = sf.StationFsm()
    assert fsm.start(0.0, "x", [("grip",), ("wait", 0.1)], "CARRY")  # 기본 재시작점 ("pick",) 이 계획에 없다
    run(fsm, Env(grip_outcomes=(False,)))
    assert fsm.state == "STOWED" and not fsm.result["ok"] and fsm.result["retries"] == 0
    assert fsm.result["steps"] == ["grip!", "release", "arm", "arm", "wait"], fsm.result


if __name__ == "__main__":
    test_pick_happy()
    test_pick_retry_then_ok()
    test_pick_fail_twice()
    test_grip_fail_retry()
    test_takeover_timeout()
    test_dock_fault()
    test_place_and_stow()
    test_load_happy()
    test_load_held_fail()
    test_load_solve_fail()
    test_unload_happy()
    test_unload_grip_retry_ok()
    test_unload_held_fail_twice()
    test_unload_solve_fail_on_retry()
    test_no_restart_point_no_crash()
    print("test_station_fsm: 15개 통과")
