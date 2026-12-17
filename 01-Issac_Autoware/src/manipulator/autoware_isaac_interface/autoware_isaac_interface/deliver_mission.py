# 방 사이 물건 운반 임무 노드: goal_web API 로 정거장 지점까지 가고, 팔 시작 조건 뒤 장면 앱 (deliver_scene --mode ros) 에 집기·놓기 명령을 보내며 이벤트·결과를 deliver.json 에 남긴다
"""방 사이 물건 운반 임무 노드.

실행 (deliver_scene --mode ros 와 Autoware (goal_web) 가 떠 있고 같은 ROS_DOMAIN_ID):
    ros2 run autoware_isaac_interface deliver_mission --scenario <isaac_scenes>/config/deliver_pharmacy.yaml --out deliver.json [--port 8088] [--only 1]
    바구니 투어 (장면 앱도 같은 시나리오): --scenario <isaac_scenes>/config/deliver_basket.yaml
    한 건 (웹 배달, goal_web 이 띄움): --scenario <바구니 시나리오> --cube 0 --to ward_b   (약국 → 그 방 → 약국)
    다시 채우기 (큐브를 약국 탁자로): --scenario <바구니 시나리오> --reset

- 바구니 시나리오 (basket·tour 가 있으면) 는 run_basket 이다. 약국에서 (집기 → load <칸>) × 배달 → tour 지점마다
  (unload <칸> → place <정거장>) → 약국. 장면 앱의 상태 basket (칸 안 감시) 이 칸 밖이면 그 배달은 건너뛴다.

- 배달마다 집기 정거장 (약국) 지점 → 팔 시작 조건 → pick <정거장> <큐브> → CARRY → 놓기 정거장 지점 → 조건 → place <정거장> → STOWED.
- 주행은 delivery_tour.Tour.run_stop (goal_web /api/go·/api/state, 구간 도착 오차) 이다. 로봇이 이미 그 지점 1 m 안이면 건너뛴다.
- 팔 명령은 pick_mission.ArmClient (seq 를 붙여 상태에 돌아올 때까지 다시 보냄) 이고, 기다리는 한도는 sim 시각이다.
- 팔 시작 조건 (pick_mission.gate 와 같음). goal_web mode STOP, 정답 |v|·|ω| < 0.005 가 sim 1 s, 0 이 아닌 /isaac/cmd_vel 이 sim 0.5 s 없음.
- 집기가 끝내 실패하면 그 배달을 건너뛴다. 운반 중 held 가 false 면 놓기 대신 접고 다음 배달로 간다.
- 이벤트 (go·leg·arrive·pick_start·pick_end·place_start·place_end·delivered·skip, sim 시각) 는 deliver_video.py 자막에 쓴다.
- 환경변수 GOAL_WEB_JOB_TOKEN 이 있으면 goal_web 요청에 X-Job-Token 으로 붙인다 (goal_web 이 띄운 일의 주행만 받게).
"""
import argparse
import json
import math
import os
import threading
import time

import yaml

from autoware_isaac_interface import arm_state
from autoware_isaac_interface.delivery_tour import Tour, summarize as tour_summarize

AT_PLACE = 1.0  # [m] goal_web 과 같다 (이 안이면 그 지점에 있다)
GATE_HOLD, GATE_V, GATE_W, GATE_CMD_QUIET = 1.0, 0.005, 0.005, 0.5  # pick_mission 과 같다
ARM_SIM_TIMEOUT = {"pick": 240.0, "place": 180.0, "stow": 60.0, "load": 60.0, "unload": 90.0}  # [sim s] (없는 op 은 240)
# [벽시계 s] 명령 seq 가 상태에 돌아오기를 기다리는 상한. 장면은 싣기·꺼내기 경로 계획 (순수 파이썬) 동안 주 스레드가 멈춰 상태를
# 못 낸다 (12-03 진단 4–6 s, 12-02 밖의 GPU 부하 때 11.8–17.6 s 로 옛 10 s 를 넘어 4판 실패). 후보 8개를 다 봐도 남게 60 s
ARM_ACK_TIMEOUT = 60.0


def single_job(sc, cube, room):
    """웹 배달 한 건 → (계획, 투어). 칸은 시나리오 deliveries 에서 그 큐브의 칸, 투어는 [싣는 곳, room, 돌아올 곳]. 잘못이면 ValueError."""
    tour = list(sc.get("tour") or [])
    if not sc.get("basket") or len(tour) < 2:
        raise ValueError("바구니 시나리오 (basket·tour) 가 아니다")
    if not 0 <= int(cube) < len(sc["cubes"]):
        raise ValueError(f"큐브 {cube} 가 없다 (0–{len(sc['cubes']) - 1})")
    if room not in sc["stations"] or room in (tour[0], tour[-1]):
        raise ValueError(f"배달 방이 아니다: {room}")
    slots = [d["slot"] for d in sc["deliveries"] if int(d["cube"]) == int(cube)]
    if not slots:
        raise ValueError(f"큐브 {cube} 의 칸이 시나리오 deliveries 에 없다")
    return [{"cube": int(cube), "to": room, "slot": slots[0]}], [tour[0], room, tour[-1]]


def refill(m, rep):
    """큐브를 모두 약국 탁자로 되돌린다 (장면 reset, 팔이 STOWED 이고 바쁘지 않을 때만 받는다)."""
    st = m.status or {}
    if st.get("state") != "STOWED" or arm_state.busy(st.get("state")):
        rep["refill"] = {"ok": False, "reason": f"팔이 STOWED 가 아니다 ({st.get('state')})"}
    else:
        ack = m.send("reset")
        note = str((ack or {}).get("note"))
        rep["refill"] = {"ok": ack is not None and "다시 놓음" in note, "note": note if ack else "명령이 받아들여지지 않음"}
    print(f"[deliver] 다시 채우기: {'완료' if rep['refill']['ok'] else '실패'} ({rep['refill'].get('note') or rep['refill'].get('reason')})",
          flush=True)


def summarize(rep):
    """배달 기록 → 요약 (배달 수, 놓인 수, 다시 하기, 놓기 오차 최대, 구간·MRM, 시간)."""
    ds = rep["deliveries"]
    placed = [d for d in ds if (d.get("place") or {}).get("placed")]
    errs = [d["place"]["place_err_m"] for d in placed]
    tour = tour_summarize(rep["stops"])
    return {"deliveries": len(ds), "placed": len(placed), "all_placed": bool(ds) and len(placed) == len(ds),
            "retries": sum(int((d.get("pick") or {}).get("retries") or 0) for d in ds),
            "place_err_max_m": max(errs) if errs else None, "skipped": [d.get("skip") for d in ds if d.get("skip")],
            "legs": tour["legs"], "leg_dist_max_m": tour["leg_dist_max_m"], "leg_heading_max_deg": tour["leg_heading_max_deg"],
            "drives_done": tour["all_done"] or not rep["stops"], "mrm": tour["mrm"],
            "sim_s": round(rep["events"][-1]["t_sim"] - rep["events"][0]["t_sim"], 1) if rep["events"] else 0.0,
            **(basket_summary(rep) if rep.get("mode") == "basket" else {}),
            **({"refill": rep["refill"]} if "refill" in rep else {})}


def basket_summary(rep):
    """바구니 투어 요약 키 (옛 키의 뜻은 그대로)."""
    ds = rep["deliveries"]
    loads = [d.get("load") or {} for d in ds]
    unl = [d.get("unload") or {} for d in ds]
    return {"mode": "basket", "loaded": sum(bool(x.get("loaded")) for x in loads),
            "unloaded": sum(1 for x in unl if x.get("ok") and x.get("held")),
            "load_fail": sum(1 for d in ds if (d.get("pick") or {}).get("ok") and not (d.get("load") or {}).get("loaded")),
            "unload_retries": sum(int(x.get("retries") or 0) for x in unl),
            "basket_out": sum(1 for d in ds if "칸에서 빠짐" in str(d.get("skip") or "")),
            "slot_err_max_mm": max((x["err_mm"] for x in loads if x.get("err_mm") is not None), default=None),
            "tour": [st.get("dest") for st in rep["stops"]]}


class Mission(Tour):
    """Tour (goal_web 주행·정답 자세·MRM) 에 팔 명령·팔 시작 조건을 더한다."""

    def __init__(self, node, port):
        from geometry_msgs.msg import Twist
        from std_msgs.msg import String

        super().__init__(node, port)
        self.vel, self.cmd_t, self.status = None, None, None
        self.seq = int(time.time()) % 100000 * 10
        self.pub = node.create_publisher(String, "/isaac/arm/command", 10)
        self.String = String
        node.create_subscription(String, "/isaac/arm/status", self.on_status, 10)
        node.create_subscription(Twist, "/isaac/cmd_vel", self.on_cmd, 10)

    def on_odom(self, m):
        super().on_odom(m)
        tw = m.twist.twist
        self.vel = (math.hypot(tw.linear.x, tw.linear.y), abs(tw.angular.z))

    def on_cmd(self, m):
        if max(abs(m.linear.x), abs(m.linear.y), abs(m.angular.z)) > 1.0e-4:
            self.cmd_t = self.sim_t()

    def on_status(self, m):
        try:
            self.status = json.loads(m.data)
        except ValueError:
            pass

    def send(self, *words, timeout=ARM_ACK_TIMEOUT):
        """pick_mission.ArmClient.send 와 같다 (seq 가 상태에 돌아올 때까지 다시 보냄). 받아들인 상태 또는 None."""
        self.seq += 1
        msg = self.String(data=" ".join([str(self.seq)] + [str(w) for w in words]))
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            self.pub.publish(msg)
            if self.wait(lambda: self.status is not None and self.status.get("seq") == self.seq, 0.3, 0.05):
                return dict(self.status)
        return None

    def wait_sim(self, cond, sim_timeout, wall_timeout=3600.0):
        t_end, w_end = self.sim_t() + sim_timeout, time.monotonic() + wall_timeout
        while self.sim_t() < t_end and time.monotonic() < w_end:
            v = cond()
            if v:
                return v
            time.sleep(0.05)
        return None

    def gate(self, sim_timeout=30.0):
        """팔 시작 조건이 sim GATE_HOLD 이어지면 그때 sim 시각, 아니면 None."""
        since = [None]

        def ok():
            st, v, t = self.http("/api/state"), self.vel, self.sim_t()
            quiet = self.cmd_t is None or t - self.cmd_t >= GATE_CMD_QUIET
            good = st.get("mode") == "STOP" and v is not None and v[0] < GATE_V and v[1] < GATE_W and quiet
            since[0] = (since[0] if since[0] is not None else t) if good else None
            return t if since[0] is not None and t - since[0] >= GATE_HOLD else None

        return self.wait_sim(ok, sim_timeout)

    def arm_op(self, op, *words):
        """팔 명령 → (끝난 상태 dict, 거절·시간 초과 이유). 장면 앱이 BUSY 를 벗어날 때까지 기다린다."""
        ack = self.send(op, *words)
        if ack is None:
            return None, "명령이 받아들여지지 않음 (상태에 seq 가 돌아오지 않음)"
        if "거절" in str(ack.get("note")) or ack.get("state") != "BUSY":
            return ack, str(ack.get("note"))
        lim = ARM_SIM_TIMEOUT.get(op, 240.0)
        done = self.wait_sim(lambda: self.status if self.status and not arm_state.busy(self.status.get("state")) else None, lim)
        if done is None:
            return dict(self.status or {}), f"{op} 가 sim {lim:.0f} s 안에 끝나지 않음"
        return dict(done), None

    def at(self, xy):
        st = self.http("/api/state").get("robot") or {}
        return st and math.hypot(st.get("x", 1e9) - xy[0], st.get("y", 1e9) - xy[1]) < AT_PLACE


def run(m, sc, rep, args):
    ev = rep["events"]

    def drive(station):
        s = sc["stations"][station]
        if m.at(s["pose"][:2]):
            return True
        r = m.run_stop(s["place"], ev, args.stop_timeout)
        rep["stops"].append(r)
        print(f"[deliver] 주행 {s['place']}: {r.get('result')} 구간 {len(r.get('legs', []))} sim {r.get('sim_s')} s", flush=True)
        return r.get("result") == "done"

    def station_op(op, words, d, i):
        if m.gate() is None:
            return None, "팔 시작 조건이 sim 30 s 안에 서지 않음"
        ev.append({"t_sim": m.sim_t(), "type": f"{op}_start", "i": i, "n": len(rep["plan"]), **d})
        st, why = m.arm_op(op, *words)
        res = (st or {}).get("result") or {}
        ev.append({"t_sim": m.sim_t(), "type": f"{op}_end", "i": i, "n": len(rep["plan"]), "ok": bool(res.get("ok")) and not why,
                   "reason": why or res.get("reason"), "retries": res.get("retries"), "place_err_m": res.get("place_err_m"), **d})
        return st, why

    for i, d in enumerate(rep["plan"], start=1):
        k, to = int(d["cube"]), d["to"]
        frm = sc["cubes"][k]["station"]
        names = {"cube": k, "from": sc["stations"][frm]["place"], "to": sc["stations"][to]["place"]}
        rec = {"i": i, **names}
        rep["deliveries"].append(rec)
        if not drive(frm):
            rec["skip"] = f"{names['from']} 까지 못 감"
            ev.append({"t_sim": m.sim_t(), "type": "skip", "i": i, "reason": rec["skip"], **names})
            break
        st, why = station_op("pick", (frm, k), names, i)
        rec["pick"] = (st or {}).get("result")
        if why or (st or {}).get("state") != "CARRY":
            rec["skip"] = f"집기 실패: {why or (rec['pick'] or {}).get('reason')}"
            ev.append({"t_sim": m.sim_t(), "type": "skip", "i": i, "reason": rec["skip"], **names})
            if (st or {}).get("state") == "FAULT":
                break
            continue
        if not drive(to):
            rec["skip"] = f"{names['to']} 까지 못 감"
            ev.append({"t_sim": m.sim_t(), "type": "skip", "i": i, "reason": rec["skip"], **names})
            break
        if not (m.status or {}).get("held"):
            rec["skip"] = "운반 중 떨어뜨림"
            station_op("stow", (), names, i)
            ev.append({"t_sim": m.sim_t(), "type": "skip", "i": i, "reason": rec["skip"], **names})
            continue
        st, why = station_op("place", (to,), names, i)
        rec["place"] = (st or {}).get("result")
        if why or not (rec["place"] or {}).get("placed"):
            rec["skip"] = f"놓기 실패: {why or (rec['place'] or {}).get('reason')}"
            ev.append({"t_sim": m.sim_t(), "type": "skip", "i": i, "reason": rec["skip"], **names})
            if (st or {}).get("state") == "FAULT":
                break
            continue
        ev.append({"t_sim": m.sim_t(), "type": "delivered", "i": i, "n": len(rep["plan"]), **names})
        print(f"[deliver] {i}/{len(rep['plan'])} 큐브 {k} → {names['to']} 배달 완료 (오차 {rec['place'].get('place_err_m')} m)", flush=True)


def drive_to(m, sc, rep, args, station):
    """정거장 지점까지 goal_web 으로 간다 (이미 1 m 안이면 건너뜀). 도착하면 True."""
    s = sc["stations"][station]
    if m.at(s["pose"][:2]):
        return True
    print(f"[deliver] 주행 시작 → {s['place']}", flush=True)
    r = m.run_stop(s["place"], rep["events"], args.stop_timeout)
    rep["stops"].append(r)
    print(f"[deliver] 주행 {s['place']}: {r.get('result')} 구간 {len(r.get('legs', []))} sim {r.get('sim_s')} s", flush=True)
    return r.get("result") == "done"


def station_op(m, rep, op, words, d, i):
    """팔 시작 조건 → 팔 명령 → 끝날 때까지. 이벤트 {op}_start·{op}_end 를 남긴다. (끝난 상태, 이유)."""
    ev = rep["events"]
    if m.gate() is None:
        return None, "팔 시작 조건이 sim 30 s 안에 서지 않음"
    print(f"[deliver] 팔 {op} {' '.join(str(w) for w in words)}", flush=True)
    ev.append({"t_sim": m.sim_t(), "type": f"{op}_start", "i": i, "n": len(rep["plan"]), **d})
    st, why = m.arm_op(op, *words)
    res = (st or {}).get("result") or {}
    extra = {k: res.get(k) for k in ("loaded", "err_mm", "nominal_mm", "held") if k in res}
    ev.append({"t_sim": m.sim_t(), "type": f"{op}_end", "i": i, "n": len(rep["plan"]), "ok": bool(res.get("ok")) and not why,
               "reason": why or res.get("reason"), "retries": res.get("retries"), "place_err_m": res.get("place_err_m"), **extra, **d})
    return st, why


def slot_inside(status, slot):
    """장면 앱 상태 basket 의 칸 감시. 그 칸 결과가 없으면 (아직 안 잼) 칸 안으로 본다."""
    det = ((status or {}).get("basket") or {}).get("detail") or {}
    return bool((det.get(slot) or {}).get("inside", True))


def run_basket(m, sc, rep, args):
    """바구니 투어. 약국에서 (집기 → 싣기) × 배달 → tour 지점마다 (꺼내기 → 놓기) → 마지막 지점 (약국)."""
    ev, tour = rep["events"], list(sc["tour"])
    recs = {}
    for i, d in enumerate(rep["plan"], start=1):
        k = int(d["cube"])
        recs[k] = {"i": i, "cube": k, "from": sc["stations"][tour[0]]["place"], "to": sc["stations"][d["to"]]["place"], "slot": d["slot"]}
        rep["deliveries"].append(recs[k])

    def names(rec):
        return {kk: rec[kk] for kk in ("cube", "from", "to", "slot")}

    def skip(rec, why):
        rec["skip"] = why
        ev.append({"t_sim": m.sim_t(), "type": "skip", "i": rec["i"], "reason": why, **names(rec)})

    def fault(st):
        return (st or {}).get("state") == "FAULT"

    if not drive_to(m, sc, rep, args, tour[0]):
        for rec in recs.values():
            skip(rec, f"{rec['from']} 까지 못 감")
        return
    for d in rep["plan"]:  # 1. 싣기
        rec = recs[int(d["cube"])]
        st, why = station_op(m, rep, "pick", (tour[0], rec["cube"]), names(rec), rec["i"])
        rec["pick"] = (st or {}).get("result")
        if why or (st or {}).get("state") != "CARRY":
            skip(rec, f"집기 실패: {why or (rec['pick'] or {}).get('reason')}")
            if fault(st):
                return
            continue
        st, why = station_op(m, rep, "load", (rec["slot"], rec["cube"]), names(rec), rec["i"])
        rec["load"] = (st or {}).get("result")
        if why or not (rec["load"] or {}).get("loaded"):
            skip(rec, f"싣기 실패: {why or (rec['load'] or {}).get('reason')}")
            if (st or {}).get("state") == "CARRY":
                station_op(m, rep, "stow", (), names(rec), rec["i"])
            if fault(st):
                return
            continue
        print(f"[deliver] 싣기 {rec['i']}/{len(recs)} 큐브 {rec['cube']} → 칸 {rec['slot']} (칸 가운데에서 {(rec['load'] or {}).get('err_mm')} mm)",
              flush=True)
    for stop in tour[1:-1]:  # 2. 꺼내 놓기
        todo = [recs[int(d["cube"])] for d in rep["plan"] if d["to"] == stop]
        todo = [rec for rec in todo if (rec.get("load") or {}).get("loaded") and not rec.get("skip")]
        if not todo:
            continue
        if not drive_to(m, sc, rep, args, stop):
            for rec in recs.values():
                if (rec.get("load") or {}).get("loaded") and not rec.get("skip") and "place" not in rec:
                    skip(rec, f"{rec['to']} 까지 못 감")
            return
        for rec in todo:
            if not slot_inside(m.status, rec["slot"]):
                skip(rec, "운반 중 칸에서 빠짐")
                continue
            st, why = station_op(m, rep, "unload", (rec["slot"], rec["cube"]), names(rec), rec["i"])
            rec["unload"] = (st or {}).get("result")
            if why or (st or {}).get("state") != "CARRY":
                skip(rec, f"꺼내기 실패: {why or (rec['unload'] or {}).get('reason')}")
                if fault(st):
                    return
                continue
            if not (st or {}).get("held"):
                skip(rec, "꺼낸 뒤 놓침")
                station_op(m, rep, "stow", (), names(rec), rec["i"])
                continue
            st, why = station_op(m, rep, "place", (stop,), names(rec), rec["i"])
            rec["place"] = (st or {}).get("result")
            if why or not (rec["place"] or {}).get("placed"):
                skip(rec, f"놓기 실패: {why or (rec['place'] or {}).get('reason')}")
                if fault(st):
                    return
                continue
            ev.append({"t_sim": m.sim_t(), "type": "delivered", "i": rec["i"], "n": len(recs), **names(rec)})
            print(f"[deliver] {rec['i']}/{len(recs)} 큐브 {rec['cube']} → {rec['to']} 배달 완료 (오차 {rec['place'].get('place_err_m')} m)", flush=True)
    drive_to(m, sc, rep, args, tour[-1])  # 3. 돌아오기


def main():
    import rclpy
    from rclpy.parameter import Parameter

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", required=True, help="isaac_scenes/config/deliver_pharmacy.yaml (장면 앱과 같은 파일)")
    ap.add_argument("--out", required=True, help="deliver.json")
    ap.add_argument("--port", type=int, default=8088)
    ap.add_argument("--only", type=int, default=0, help="앞 배달 몇 개만 (0 이면 모두, smoke 는 1)")
    ap.add_argument("--ready-timeout", type=float, default=300.0)
    ap.add_argument("--stop-timeout", type=float, default=2400.0, help="지점 하나 주행의 벽시계 상한 [s]")
    ap.add_argument("--cube", type=int, default=None, help="한 건 배달 (웹). 큐브 번호, --to 와 같이")
    ap.add_argument("--to", default=None, help="한 건 배달 (웹). 정거장 키 (ward_a 등)")
    ap.add_argument("--reset", action="store_true", help="다시 채우기. 큐브를 모두 약국 탁자로 (장면 reset)")
    args, _ = ap.parse_known_args()
    sc = yaml.safe_load(open(os.path.expanduser(args.scenario)))
    plan = sc["deliveries"][: args.only] if args.only > 0 else sc["deliveries"]
    if args.reset:
        plan = []
    elif args.cube is not None or args.to is not None:
        try:
            plan, sc["tour"] = single_job(sc, args.cube if args.cube is not None else -1, args.to)
        except ValueError as e:
            raise SystemExit(f"[deliver] {e}")
    basket = bool(sc.get("basket")) and bool(sc.get("tour"))

    rclpy.init()
    node = rclpy.create_node("deliver_mission", parameter_overrides=[Parameter("use_sim_time", value=True)])
    m = Mission(node, args.port)
    spinner = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spinner.start()
    rep = {"scenario": os.path.expanduser(args.scenario), "plan": plan, "start_wall": time.strftime("%F %T"), "events": [], "stops": [],
           "deliveries": [], **({"mode": "basket"} if basket else {})}
    try:
        t = time.monotonic()
        ready = m.wait(lambda: m.http("/api/state").get("ready") and m.pose is not None and m.sim_t() > 0 and m.status is not None
                       and (not basket or "basket" in m.status), args.ready_timeout, 1.0)
        rep["ready_wait_s"] = round(time.monotonic() - t, 1)
        if not ready:
            raise SystemExit("goal_web 이 준비되지 않았거나 /isaac/odom·/clock·/isaac/arm/status 가 없다"
                             + (" (바구니 시나리오인데 장면 앱 상태에 basket 이 없으면 장면 앱을 같은 --scenario 로 띄운다)" if basket else ""))
        if args.reset:
            refill(m, rep)
        else:
            (run_basket if basket else run)(m, sc, rep, args)
    finally:
        rep["end_wall"] = time.strftime("%F %T")
        rep["summary"] = summarize(rep)
        with open(args.out, "w") as f:
            json.dump(rep, f, indent=1, ensure_ascii=False, default=str)
        print(json.dumps(rep["summary"], ensure_ascii=False), flush=True)
        rclpy.try_shutdown()
        spinner.join(timeout=5.0)
        node.destroy_node()


if __name__ == "__main__":
    main()
