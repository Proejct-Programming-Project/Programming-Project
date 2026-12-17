# 순회 배달 시험: 목적지 웹 페이지 (goal_web) API 로 배달 지점을 차례로 누르고, 정답 자세 (/isaac/odom) 로 구간·지점 도착 오차와 sim 시각을 tour.json 에 남긴다
"""순회 배달 시험 (goal_web API 로 배달 지점을 차례로 누르고 정답 자세로 도착을 잰다).

실행 (Isaac --ros2 --lidar 와 Autoware 가 떠 있고, goal_web 이 준비된 뒤. 같은 ROS_DOMAIN_ID):
    ros2 run autoware_isaac_interface delivery_tour --stops 로비,약국,"입원실 A","입원실 B","입원실 C","진료실 1",로비 --out tour.json

- 지점마다 /api/go 로 누르고, 임무가 끝날 때까지 /api/state 를 읽는다. 구간 도착 (k 가 올라감) 마다 그때 정답 자세로 오차를 잰다.
- 지점에 도착하면 --dwell 초 (sim) 를 머문다 (배달 넘겨주기). 임무가 도착 말고 끝나면 (멈춤·실패) 순회를 멈춘다.
- 이벤트마다 /clock sim 시각을 남긴다 (tour_video.py 가 영상 자막을 맞춘다). MRM 은 /api/fail_safe/mrm_state 로 센다.
"""
import argparse
import json
import math
import os
import threading
import time
import urllib.error
import urllib.request

MRM_OPERATING = 2  # autoware_adapi_v1_msgs/MrmState: NORMAL 1, MRM_OPERATING 2, MRM_SUCCEEDED 3, MRM_FAILED 4


def yaw_deg(q):
    return math.degrees(math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))


def err_to(pose, goal):
    """정답 자세 (x, y, yaw deg) 와 구간 목표 {x, y, yaw} 의 거리 [m]·방향 차 [deg]."""
    dyaw = (pose[2] - goal["yaw"] + 180.0) % 360.0 - 180.0
    return {"dist_m": round(math.hypot(pose[0] - goal["x"], pose[1] - goal["y"]), 4), "heading_deg": round(dyaw, 3)}


def refresh_legs(legs, m):
    """goal_web 임무 상태 m 의 구간 목표 → (새 legs, 지점 그래프로 되돌렸나). m 이 None (임무 끝) 이면 legs 그대로.
    이름이 같아도 goal_web 이 도착 yaw 를 들어온 방향으로 바꿨을 수 있어 매번 m 의 것을 쓴다 (12-05)."""
    if m is None:
        return legs, False
    return m["legs"], [leg["name"] for leg in m["legs"]] != [leg["name"] for leg in legs]


def note_plan(plans, pts, t_sim):
    """/api/state 의 계획 선 pts ([[x, y], …]) 가 앞 기록과 다르면 {t_sim, pts} 를 더한다 (검증 영상의 위 시점 계획 선, 12-05)."""
    if pts and (not plans or plans[-1]["pts"] != pts):
        plans.append({"t_sim": round(t_sim, 2), "pts": pts})


def summarize(stops):
    """지점 기록 → 표 (지점마다 결과·구간 수·도착 오차·시간) 와 합계 (모두 도착, 구간 최대 오차, MRM)."""
    rows = []
    for s in stops:
        legs = s.get("legs", [])
        last = legs[-1] if legs else {}
        rows.append({"dest": s["dest"], "result": s.get("result"), "route": s.get("route"), "legs": len(legs),
                     "arrive_dist_m": last.get("dist_m"), "arrive_heading_deg": last.get("heading_deg"),
                     "sim_s": s.get("sim_s"), "wall_s": s.get("wall_s"), "mrm": s.get("mrm", 0)})
    legs = [leg for s in stops for leg in s.get("legs", [])]
    return {"rows": rows, "all_done": bool(stops) and all(s.get("result") == "done" for s in stops),
            "legs": len(legs), "leg_dist_max_m": max((leg["dist_m"] for leg in legs), default=None),
            "leg_heading_max_deg": max((abs(leg["heading_deg"]) for leg in legs), default=None),
            "mrm": sum(s.get("mrm", 0) for s in stops), "sim_s": round(sum(s.get("sim_s") or 0.0 for s in stops), 1)}


class Tour:
    def __init__(self, node, port):
        from autoware_adapi_v1_msgs.msg import MrmState
        from nav_msgs.msg import Odometry
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

        self.node, self.base = node, f"http://127.0.0.1:{port}"
        self.pose, self.mrm_entries, self.mrm_state = None, 0, None
        node.create_subscription(Odometry, "/isaac/odom", self.on_odom, QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT))
        node.create_subscription(MrmState, "/api/fail_safe/mrm_state", self.on_mrm,
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))

    def on_odom(self, m):
        p = m.pose.pose
        self.pose = (p.position.x, p.position.y, yaw_deg(p.orientation))

    def on_mrm(self, m):
        if m.state != self.mrm_state and m.state >= MRM_OPERATING:
            self.mrm_entries += 1
        self.mrm_state = m.state

    def sim_t(self):
        return round(self.node.get_clock().now().nanoseconds * 1e-9, 3)

    def http(self, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        hdr = {"Content-Type": "application/json"}
        if os.environ.get("GOAL_WEB_JOB_TOKEN"):  # goal_web 이 띄운 일 (웹 배달) 의 요청 표시
            hdr["X-Job-Token"] = os.environ["GOAL_WEB_JOB_TOKEN"]
        r = urllib.request.Request(self.base + path, data=data, method="POST" if data is not None else "GET", headers=hdr)
        try:
            with urllib.request.urlopen(r, timeout=10) as f:
                return json.loads(f.read())
        except urllib.error.HTTPError as e:
            return json.loads(e.read())
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            return {}

    @staticmethod
    def wait(cond, timeout, every=0.2):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            v = cond()
            if v:
                return v
            time.sleep(every)
        return None

    def run_stop(self, dest, events, timeout):
        """지점 dest 를 누르고 임무가 끝날 때까지 본다 → 지점 기록."""
        rec = {"dest": dest, "t0_sim": self.sim_t()}
        w0, mrm0 = time.monotonic(), self.mrm_entries
        go = self.http("/api/go", {"place": dest})
        rec["go"] = go
        events.append({"t_sim": rec["t0_sim"], "type": "go", "dest": dest, "ok": bool(go.get("ok")), "message": go.get("message")})
        if not go.get("ok"):
            rec["result"] = "rejected"
            return rec
        st = self.wait(lambda: self.http("/api/state").get("mission"), 5.0)
        if not st:
            rec["result"] = "no_mission"
            return rec
        legs, k_seen, rec["legs"], rec["plans"] = st["legs"], 0, [], []
        rec["route"] = [st["from"]] + [leg["name"] for leg in legs]
        while time.monotonic() - w0 < timeout:
            s = self.http("/api/state")
            note_plan(rec["plans"], s.get("plan"), self.sim_t())
            m = s.get("mission")
            legs, fallback = refresh_legs(legs, m)
            if fallback:  # goal_web 이 그래프로 되돌림
                k_seen = m["k"]
                rec["route"], rec["fallback"] = [st["from"]] + [leg["name"] for leg in legs], True
            k = len(legs) if m is None else m["k"]
            while k_seen < k:  # 구간 도착마다 그때 정답 자세로 오차를 잰다
                e = dict(to=legs[k_seen]["name"], t_sim=self.sim_t(), **err_to(self.pose, legs[k_seen]))
                rec["legs"].append(e)
                events.append(dict(type="leg", dest=dest, k=k_seen + 1, n=len(legs), **e))
                k_seen += 1
            if m is None and s:
                rec["last"] = s.get("last")
                rec["result"] = (s.get("last") or {}).get("result")
                break
            time.sleep(0.2)
        else:
            rec["result"] = "timeout"
        rec["sim_s"] = round(self.sim_t() - rec["t0_sim"], 2)
        rec["wall_s"] = round(time.monotonic() - w0, 1)
        rec["mrm"] = self.mrm_entries - mrm0
        events.append({"t_sim": self.sim_t(), "type": "arrive" if rec["result"] == "done" else "end", "dest": dest,
                       "result": rec["result"], **({k: rec["legs"][-1][k] for k in ("dist_m", "heading_deg")} if rec["legs"] else {})})
        return rec


def main():
    import rclpy
    from rclpy.parameter import Parameter

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stops", required=True, help="쉼표로 나눈 배달 지점 이름 (goal_web 지점)")
    ap.add_argument("--out", required=True, help="tour.json")
    ap.add_argument("--port", type=int, default=8088)
    ap.add_argument("--dwell", type=float, default=3.0, help="지점마다 머무는 sim 시간 [s] (배달 넘겨주기)")
    ap.add_argument("--ready-timeout", type=float, default=300.0)
    ap.add_argument("--stop-timeout", type=float, default=2400.0, help="지점 하나의 벽시계 상한 [s]")
    args, _ = ap.parse_known_args()
    stops = [s.strip() for s in args.stops.split(",") if s.strip()]

    rclpy.init()
    node = rclpy.create_node("delivery_tour", parameter_overrides=[Parameter("use_sim_time", value=True)])
    tour = Tour(node, args.port)
    spinner = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spinner.start()
    rep = {"stops_planned": stops, "start_wall": time.strftime("%F %T"), "events": [], "stops": []}
    try:
        t = time.monotonic()
        ready = tour.wait(lambda: tour.http("/api/state").get("ready") and tour.pose is not None and tour.sim_t() > 0, args.ready_timeout, 1.0)
        rep["ready_wait_s"] = round(time.monotonic() - t, 1)
        if not ready:
            raise SystemExit("goal_web 이 준비되지 않았거나 /isaac/odom·/clock 이 없다")
        for i, dest in enumerate(stops):
            r = tour.run_stop(dest, rep["events"], args.stop_timeout)
            rep["stops"].append(r)
            row = summarize([r])["rows"][0]
            print(f"[tour] {i + 1}/{len(stops)} {dest}: {row['result']} legs {row['legs']} 도착 {row['arrive_dist_m']} m "
                  f"{row['arrive_heading_deg']} deg sim {row['sim_s']} s", flush=True)
            if r.get("result") != "done":
                break
            t_end = tour.sim_t() + args.dwell
            tour.wait(lambda: tour.sim_t() >= t_end, args.dwell * 20 + 10.0, 0.1)
            rep["events"].append({"t_sim": tour.sim_t(), "type": "delivered", "dest": dest, "i": i + 1, "n": len(stops)})
    finally:
        rep["end_wall"] = time.strftime("%F %T")
        rep["summary"] = summarize(rep["stops"])
        with open(args.out, "w") as f:
            json.dump(rep, f, indent=1, ensure_ascii=False)
        print(json.dumps(rep["summary"], ensure_ascii=False), flush=True)
        rclpy.try_shutdown()  # spin 을 먼저 끝내고 노드를 없앤다 (거꾸로면 'terminate called without an active exception')
        spinner.join(timeout=5.0)
        node.destroy_node()


if __name__ == "__main__":
    main()
