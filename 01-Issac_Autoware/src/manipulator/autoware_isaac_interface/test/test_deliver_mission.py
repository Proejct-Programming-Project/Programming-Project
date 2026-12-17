# deliver_mission 의 순수 함수 (배달 요약) 시험 (ROS 없음)
from autoware_isaac_interface import deliver_mission as dm


def test_summarize():
    rep = {"events": [{"t_sim": 10.0}, {"t_sim": 130.5}],
           "stops": [{"dest": "입원실 A", "result": "done", "sim_s": 80.0, "mrm": 0,
                      "legs": [{"to": "외래 동쪽", "dist_m": 0.04, "heading_deg": 1.0}, {"to": "입원실 A", "dist_m": 0.05, "heading_deg": -2.0}]}],
           "deliveries": [{"i": 1, "pick": {"retries": 1}, "place": {"placed": True, "place_err_m": 0.012}},
                          {"i": 2, "pick": {"retries": 0}, "skip": "운반 중 떨어뜨림"}]}
    s = dm.summarize(rep)
    assert s["deliveries"] == 2 and s["placed"] == 1 and not s["all_placed"] and s["retries"] == 1
    assert s["place_err_max_m"] == 0.012 and s["skipped"] == ["운반 중 떨어뜨림"]
    assert s["legs"] == 2 and s["leg_dist_max_m"] == 0.05 and s["leg_heading_max_deg"] == 2.0 and s["mrm"] == 0 and s["drives_done"]
    assert s["sim_s"] == 120.5
    empty = dm.summarize({"events": [], "stops": [], "deliveries": []})
    assert not empty["all_placed"] and empty["sim_s"] == 0.0 and empty["drives_done"]


# --- 바구니 투어 (run_basket) ---
import os  # noqa: E402
import types  # noqa: E402

import yaml  # noqa: E402

SC = yaml.safe_load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "isaac_scenes", "config", "deliver_basket.yaml")))


class FakeMission:
    """장면 앱·goal_web 흉내. out[op] = 결과 목록 (차례로 씀, 없으면 성공). drive_fail = 못 가는 지점 이름, out_slots = 칸 밖인 칸."""

    def __init__(self, out=None, drive_fail=(), out_slots=()):
        self.t, self.calls, self.out = 0.0, [], {k: list(v) for k, v in (out or {}).items()}
        self.drive_fail, self.out_slots = set(drive_fail), set(out_slots)
        self.status = {"state": "STOWED", "held": False, "basket": {"detail": {}}}

    def sim_t(self):
        self.t += 1.0
        return self.t

    def at(self, xy):
        return False

    def gate(self):
        return self.t

    def run_stop(self, place, events, timeout):
        self.calls.append(("drive", place))
        ok = place not in self.drive_fail
        events.append({"t_sim": self.sim_t(), "type": "arrive" if ok else "end", "dest": place})
        return {"dest": place, "result": "done" if ok else "failed", "legs": [{"dist_m": 0.05, "heading_deg": 1.0}], "sim_s": 10.0, "mrm": 0}

    def arm_op(self, op, *words):
        self.calls.append((op, *words))
        o = self.out.get(op, [])
        res = dict(o.pop(0)) if o else {}
        if res.pop("refuse", False):
            return dict(self.status, note="거절: 시험"), "거절: 시험"
        ok = res.pop("ok", True)
        state = res.pop("state", None)
        if op == "pick":
            state = state or ("CARRY" if ok else "STOWED")
            r = {"ok": ok, "retries": 0}
        elif op == "load":
            loaded = res.pop("loaded", ok)
            state = state or ("STOWED" if loaded else "CARRY")
            r = {"ok": ok, "loaded": loaded, "err_mm": 5.0}
        elif op == "unload":
            state = state or ("CARRY" if ok else "STOWED")
            r = {"ok": ok, "held": ok, "retries": res.pop("retries", 0), "nominal_mm": 3.0}
        elif op == "place":
            state = state or "STOWED"
            r = {"ok": ok, "placed": ok, "place_err_m": 0.01}
        else:
            state, r = "STOWED", {"ok": True}
        det = {s: {"inside": s not in self.out_slots} for s in ("L1", "L2", "R")}
        self.status = {"state": state, "held": state == "CARRY", "result": r, "basket": {"detail": det}}
        return dict(self.status), None


def _run(m, only=0):
    plan = SC["deliveries"][:only] if only else SC["deliveries"]
    rep = {"plan": plan, "events": [], "stops": [], "deliveries": [], "mode": "basket"}
    dm.run_basket(m, SC, rep, types.SimpleNamespace(stop_timeout=100.0))
    return rep


def _expected_calls():
    dv = {d["to"]: d for d in SC["deliveries"]}
    calls = [("drive", SC["stations"][SC["tour"][0]]["place"])]
    for d in SC["deliveries"]:
        calls += [("pick", SC["tour"][0], d["cube"]), ("load", d["slot"], d["cube"])]
    for stop in SC["tour"][1:-1]:
        d = dv[stop]
        calls += [("drive", SC["stations"][stop]["place"]), ("unload", d["slot"], d["cube"]), ("place", stop)]
    return calls + [("drive", SC["stations"][SC["tour"][-1]]["place"])]


def test_arm_timeout_keys():
    assert dm.ARM_SIM_TIMEOUT["load"] == 60.0 and dm.ARM_SIM_TIMEOUT["unload"] == 90.0
    assert {"pick", "place", "stow"} <= set(dm.ARM_SIM_TIMEOUT)


def test_run_basket_order():
    m = FakeMission()
    rep = _run(m)
    assert m.calls == _expected_calls(), m.calls
    assert [e["type"] for e in rep["events"]].count("delivered") == 3 and not any(d.get("skip") for d in rep["deliveries"])
    s = dm.summarize(rep)
    assert s["mode"] == "basket" and s["loaded"] == 3 and s["unloaded"] == 3 and s["placed"] == 3 and s["all_placed"]
    assert s["load_fail"] == 0 and s["basket_out"] == 0 and s["slot_err_max_mm"] == 5.0 and len(s["tour"]) == 5


def test_run_basket_failures():
    first, second = SC["deliveries"][0], SC["deliveries"][1]
    # 첫 배달 싣기 실패 (칸 위에서 돌아와 CARRY) → 접기, 그 배달만 건너뛴다
    m = FakeMission(out={"load": [{"ok": False, "loaded": False, "state": "CARRY"}]})
    rep = _run(m)
    assert ("stow",) in m.calls and ("unload", first["slot"], first["cube"]) not in m.calls
    assert "싣기 실패" in rep["deliveries"][0]["skip"] and dm.summarize(rep)["load_fail"] == 1 and dm.summarize(rep)["placed"] == 2
    # 꺼내기 거절은 그 배달만 건너뛴다 (다음 지점은 간다)
    m = FakeMission(out={"unload": [{"refuse": True}]})
    rep = _run(m)
    assert sum(1 for c in m.calls if c[0] == "place") == 2 and sum(1 for d in rep["deliveries"] if "꺼내기 실패" in str(d.get("skip"))) == 1
    # 운반 중 칸에서 빠짐 → 꺼내지 않고 건너뜀
    m = FakeMission(out_slots={second["slot"]})
    rep = _run(m)
    assert ("unload", second["slot"], second["cube"]) not in m.calls and dm.summarize(rep)["basket_out"] == 1
    # 첫 입원실까지 못 가면 남은 배달을 건너뛰고 멈춘다 (돌아오지 않음)
    stop1 = SC["stations"][SC["tour"][1]]["place"]
    m = FakeMission(drive_fail={stop1})
    rep = _run(m)
    assert m.calls[-1] == ("drive", stop1) and all("까지 못 감" in d["skip"] for d in rep["deliveries"])
    # 집기 FAULT 면 임무를 멈춘다
    m = FakeMission(out={"pick": [{"ok": False, "state": "FAULT"}]})
    rep = _run(m)
    assert m.calls[-1][0] == "pick" and len(rep["deliveries"]) == 3 and "집기 실패" in rep["deliveries"][0]["skip"]


def test_slot_inside():
    assert dm.slot_inside({"basket": {"detail": {"L1": {"inside": False}}}}, "L1") is False
    assert dm.slot_inside({"basket": {"detail": {}}}, "L1") is True and dm.slot_inside(None, "R") is True


# --- 웹 배달 한 건 (single_job) · 다시 채우기 (refill) ---
def test_single_job():
    plan, tour = dm.single_job(SC, 1, "ward_c")
    slot = [d["slot"] for d in SC["deliveries"] if d["cube"] == 1][0]
    assert plan == [{"cube": 1, "to": "ward_c", "slot": slot}] and tour == [SC["tour"][0], "ward_c", SC["tour"][-1]]
    for cube, room in ((5, "ward_a"), (-1, "ward_a"), (0, SC["tour"][0]), (0, "없는 방"), (0, None)):
        try:
            dm.single_job(SC, cube, room)
        except ValueError:
            continue
        raise AssertionError((cube, room))
    try:
        dm.single_job({k: v for k, v in SC.items() if k != "basket"}, 0, "ward_a")
        raise AssertionError("바구니 없는 시나리오")
    except ValueError:
        pass


def test_run_basket_single():
    plan, tour = dm.single_job(SC, 0, "ward_b")
    sc = dict(SC, tour=tour)
    m = FakeMission()
    rep = {"plan": plan, "events": [], "stops": [], "deliveries": [], "mode": "basket"}
    dm.run_basket(m, sc, rep, types.SimpleNamespace(stop_timeout=100.0))
    home, slot = SC["stations"][tour[0]]["place"], plan[0]["slot"]
    assert m.calls == [("drive", home), ("pick", tour[0], 0), ("load", slot, 0), ("drive", SC["stations"]["ward_b"]["place"]),
                       ("unload", slot, 0), ("place", "ward_b"), ("drive", home)], m.calls
    s = dm.summarize(rep)
    assert s["deliveries"] == 1 and s["all_placed"] and s["tour"] == [home, SC["stations"]["ward_b"]["place"], home]


class FakeRefill:
    def __init__(self, state, note="reset (seq 1): 큐브 다시 놓음"):
        self.status, self.note, self.sent = {"state": state}, note, []

    def send(self, *words):
        self.sent.append(words)
        return None if self.note is None else {"state": self.status["state"], "note": self.note}


def test_refill():
    m, rep = FakeRefill("STOWED"), {}
    dm.refill(m, rep)
    assert m.sent == [("reset",)] and rep["refill"]["ok"]
    m, rep = FakeRefill("CARRY"), {}
    dm.refill(m, rep)
    assert m.sent == [] and not rep["refill"]["ok"] and "STOWED" in rep["refill"]["reason"]
    m, rep = FakeRefill("STOWED", note="reset (seq 1): 명령 무시: reset [] (상태 STOWED)"), {}
    dm.refill(m, rep)
    assert not rep["refill"]["ok"]
    m, rep = FakeRefill("STOWED", note=None), {}
    dm.refill(m, rep)
    assert not rep["refill"]["ok"] and rep["refill"]["note"] == "명령이 받아들여지지 않음"
    assert dm.summarize({"events": [], "stops": [], "deliveries": [], "refill": rep["refill"]})["refill"] == rep["refill"]
