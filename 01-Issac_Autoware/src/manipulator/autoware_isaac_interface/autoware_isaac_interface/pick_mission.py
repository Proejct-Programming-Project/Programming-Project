# '가서 집기' 임무 노드. 출발점 → Autoware 로 G2 탁자 앞 정차 → 팔 시작 조건 확인 → 장면 앱 (pick_scene --mode ros) 에 집기 명령 → 결과 기록
"""'가서 집기' 임무 노드 (drive_test 의 구간 주행·정차 판정을 그대로 쓴다).

    ros2 run autoware_isaac_interface pick_mission --scenario ~/Jazzy/Autoware/autoware/src/manipulator/isaac_scenes/config/pick_g2.yaml
    ros2 run autoware_isaac_interface pick_mission --scenario ... --trials 10 --starts S0 G3 G5 [--interlock-test]
    ros2 run autoware_isaac_interface pick_mission --scenario ... --watch     # 목표·AUTO 는 사용자가 RViz 로, 팔만 자동

자동 모드 (시행마다). 팔이 STOWED 인지 확인 → 큐브 다시 놓기 (seed = --cube-seed + 시행 번호) → 출발점에 두기 (set_pose.place,
정답은 초기화 서비스, NDT 는 /initialpose) → drive_test.run_leg 로 정차 목표까지 (route 정하기·AUTO·ARRIVED·정지 창) →
팔 시작 조건 (ARRIVED, STOP 모드, 정답 |v| < 0.005 m/s·|ω| < 0.005 rad/s 가 1 s, 0 이 아닌 /isaac/cmd_vel 0.5 s 없음) → 학습 분포 판정
(추정 자세로 판정, 정답은 기록) → /isaac/arm/command "pick" (seq 가 상태에 돌아올 때까지 다시 보냄) → DONE 까지 →
"stow" → STOWED. --interlock-test 면 첫 시행의 팔 동작 중에 AUTO 요청·cmd_vel·teleport·키보드 흉내를 넣고 베이스 이동을 잰다.
watch 모드. ARRIVED 가 되면 같은 시작 조건과 분포 판정을 거쳐 팔만 자동으로 시작하고, 끝나면 접는다. Ctrl-C 로 끝낸다.
결과는 --out-dir/<시각>/ 의 trials.csv, summary.json 이다.
"""
import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np
import rclpy
import yaml
from autoware_adapi_v1_msgs.msg import OperationModeState, RouteState
from autoware_adapi_v1_msgs.srv import ChangeOperationMode, ClearRoute, SetRoute
from geometry_msgs.msg import Pose, Twist
from std_msgs.msg import String

from autoware_isaac_interface import drive_test as dtm
from autoware_isaac_interface import set_pose

STARTS = {"S0": (0.0, 0.0, 0.0), "G3": (-7.5, 10.25, 180.0), "G5": (-16.5, 4.2, 0.0)}  # A0 와 같은 출발점
GATE_STILL_S, GATE_V, GATE_W, GATE_CMD_QUIET_S = 1.0, 0.005, 0.005, 0.5
ARM_TIMEOUT_S = 40.0  # [wall s] 팔 시작부터 DONE 까지 (검출을 켜면 실시간보다 느리다)


class ArmClient:
    """/isaac/arm/command 를 seq 와 함께 보내고 /isaac/arm/status (JSON) 에 그 seq 가 돌아올 때까지 다시 보낸다."""

    def __init__(self, node, spin_until):
        self.pub = node.create_publisher(String, "/isaac/arm/command", 10)
        self.status, self.seq, self.spin_until = None, int(time.time()) % 100000 * 10, spin_until
        node.create_subscription(String, "/isaac/arm/status", self.on_status, 10)

    def on_status(self, m):
        try:
            self.status = json.loads(m.data)
        except ValueError:
            pass

    def send(self, *words, timeout=5.0):
        self.seq += 1
        msg = String(data=" ".join([str(self.seq)] + [str(w) for w in words]))
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            self.pub.publish(msg)
            if self.spin_until(lambda: self.status is not None and self.status.get("seq") == self.seq, 0.2):
                return dict(self.status)
        return None

    def wait(self, cond, timeout):
        ok = self.spin_until(lambda: self.status is not None and cond(self.status), timeout)
        return dict(self.status) if ok else None


class Mission:
    def __init__(self, node, args, sc, plan):
        self.node, self.args, self.sc = node, args, sc
        self.dt = dtm.DriveTest(node)
        self.dt.fs = dtm.Freespace(node, self.dt, plan, plan.get("lanelet_map"))
        self.arm = ArmClient(node, self.dt.spin_until)
        self.cmd_t = None  # 마지막으로 0 이 아닌 /isaac/cmd_vel 을 받은 sim 시각 (nav2 중재기는 멈춘 뒤에도 0 명령을 30 Hz 로 낸다)
        node.create_subscription(Twist, "/isaac/cmd_vel", self.on_cmd, 10)
        self.pub_cmd = node.create_publisher(Twist, "/isaac/cmd_vel", 1)
        self.pub_tp = node.create_publisher(Pose, "/isaac/teleport", 1)
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(args.scenario)), "..", "pick"))
        import pick_geometry as pg  # Kit 없는 배치 기하 (isaac_scenes/pick)

        self.pg = pg
        t, s = sc["table"], sc["stop"]
        self.table = pg.Table(t["center"], t["yaw_deg"], *t["size"])
        # Autoware 목표는 goal_gap (Nav2 가 덜 가는 만큼 탁자 쪽), 큐브 배치·판정 기준은 예상 실제 정차 gap (pick_g2.yaml)
        x, y, yaw = pg.stop_pose_for(self.table, s.get("goal_gap", s["gap"]), s["lateral"], s["heading_deg"])
        self.goal = [x, y, math.degrees(yaw)]

    def on_cmd(self, m):
        if max(abs(m.linear.x), abs(m.linear.y), abs(m.angular.z)) > 1.0e-4 and self.dt.last_odom:
            self.cmd_t = self.dt.last_odom[0]

    def gate(self, timeout=15.0):
        """팔 시작 조건이 설 때까지 (sim 시각) 또는 None."""
        dt, since = self.dt, [None]

        def ok():
            r, op = dt.last_odom, dt.st["op"]
            if r is None or op is None:
                return False
            quiet = self.cmd_t is None or r[0] - self.cmd_t >= GATE_CMD_QUIET_S
            good = (dt.st["route"] == RouteState.ARRIVED and op.mode == OperationModeState.STOP and quiet
                    and math.hypot(r[4], r[5]) < GATE_V and abs(r[6]) < GATE_W)
            since[0] = (since[0] if since[0] is not None else r[0]) if good else None
            return since[0] is not None and r[0] - since[0] >= GATE_STILL_S

        return dt.last_odom[0] if dt.spin_until(ok, timeout) else None

    def stop_check(self, status):
        """정차·큐브가 학습 분포 안인지 (추정 자세로 판정, 정답도 기록)."""
        dt, pg = self.dt, self.pg
        r = dt.last_odom
        gt = (r[1], r[2], r[3])
        est = dt.est[-1][1:4] if dt.est else gt
        cube = status["cube"][:2]
        ok_e, info_e = pg.in_train_distribution(self.table, est, cube)
        ok_g, info_g = pg.in_train_distribution(self.table, gt, cube)
        f = lambda i: {k: (round(float(v), 4) if not isinstance(v, dict) else v) for k, v in i.items()}  # noqa: E731
        return ok_e, {"est": f(info_e), "gt": f(info_g), "in_dist_gt": ok_g, "gt_pose": [round(v, 4) for v in gt],
                      "est_pose": [round(float(v), 4) for v in est]}

    def base_disp(self, ref):
        r = self.dt.last_odom
        return float(math.hypot(r[1] - ref[1], r[2] - ref[2]))

    def interlock_test(self, ref):
        """팔 동작 중 인터록 4종. 각 시험 뒤 베이스 이동 [m] 과 AUTO 요청 결과."""
        dt, out = self.dt, {}
        # AUTO 가 다른 이유 (route 없음) 로 거절되지 않게 출발점 S0 로 가는 route 를 정하고 'AUTO 가능' 이 된 뒤에 요청한다
        dt.call(ClearRoute, "/api/routing/clear_route", ClearRoute.Request(), check=False)  # ARRIVED 상태에서는 새 route 를 받지 않는다
        dt.spin_until(lambda: dt.st["route"] == RouteState.UNSET, 5.0)
        res = dt.call(SetRoute, "/api/routing/set_route", dt.fs.route_request(list(STARTS["S0"])), check=False)
        out["auto_route_set"] = bool(res is not None and res.status.success)
        out["auto_available"] = dt.spin_until(lambda: dt.st["op"].is_autonomous_mode_available, 15.0)
        def autoware_drives():
            op = dt.st["op"]
            return op.mode == OperationModeState.AUTONOMOUS and op.is_autoware_control_enabled

        res = dt.call(ChangeOperationMode, "/api/operation_mode/change_to_autonomous", ChangeOperationMode.Request(), check=False)
        dt.spin_until(lambda: False, 3.0)
        out["auto_response"] = None if res is None else bool(res.status.success)
        drove = autoware_drives()
        # 제어권 다시 켜기 (enable_autoware_control) 도 거절돼야 한다 (isaac_interface 가 AUTONOMOUS 제어 모드 요청을 거절)
        res = dt.call(ChangeOperationMode, "/api/operation_mode/enable_autoware_control", ChangeOperationMode.Request(), check=False)
        dt.spin_until(lambda: False, 3.0)
        out["enable_control_response"] = None if res is None else bool(res.status.success)
        drove |= autoware_drives()
        out["auto_rejected"] = not drove and not dt.st["op"].is_autoware_control_enabled
        out["auto_disp_m"] = self.base_disp(ref)
        dt.call(ChangeOperationMode, "/api/operation_mode/change_to_stop", ChangeOperationMode.Request(), check=False)
        dt.call(ClearRoute, "/api/routing/clear_route", ClearRoute.Request(), check=False)
        tw = Twist()
        tw.linear.x = 0.3
        end = time.monotonic() + 1.0
        while time.monotonic() < end:
            self.pub_cmd.publish(tw)
            dt.spin_until(lambda: False, 0.05)
        out["cmd_vel_disp_m"] = self.base_disp(ref)
        p = Pose()
        p.position.x, p.position.y = ref[1] - 1.0, ref[2]
        p.orientation.w = 1.0
        self.pub_tp.publish(p)
        dt.spin_until(lambda: False, 0.5)
        out["teleport_disp_m"] = self.base_disp(ref)
        self.arm.send("test_key", "W", 1.0)
        dt.spin_until(lambda: False, 1.2)
        out["key_disp_m"] = self.base_disp(ref)
        return out

    def run_arm(self, row, interlock=False):
        """팔 시작 → DONE → 접기. row 에 결과를 더한다."""
        dt = self.dt
        ref = dt.last_odom
        ack = self.arm.send("pick")
        if ack is None or ack.get("state") == "STOWED":
            row["arm_failed"] = f"pick 명령이 받아들여지지 않음 ({None if ack is None else ack.get('note')})"
            return
        row["t_arm_start"] = ack["t"]
        if interlock:
            row.update(self.interlock_test(ref))
        done = self.arm.wait(lambda s: s.get("state") in ("DONE", "STOWED") and s.get("result") is not None, ARM_TIMEOUT_S)
        if done is None:
            row["arm_failed"] = f"{ARM_TIMEOUT_S:.0f} s 안에 DONE 이 안 됨 (상태 {self.arm.status.get('state')})"
        else:
            row.update({k: done["result"].get(k) for k in ("success", "held", "reason")})
            row.update({k: done["m"].get(k) for k in ("t_done", "t_first_det", "started_blind")})
        row["arm_base_disp_m"] = self.base_disp(ref)
        if self.arm.status.get("state") == "DONE":
            self.arm.send("stow")
        st = self.arm.wait(lambda s: s.get("state") == "STOWED", ARM_TIMEOUT_S)
        row["stowed"] = st is not None
        if st is not None:
            row["stow_err"] = st["m"].get("stow_err")
        row["arm_total_base_disp_m"] = self.base_disp(ref)

    def trial(self, i, start_name, interlock=False):
        dt, args = self.dt, self.args
        row = {"trial": i, "start": start_name, "mode": self.mode}
        st = self.arm.wait(lambda s: s.get("state") == "STOWED", 10.0)
        if st is None:
            self.arm.send("stow")
            st = self.arm.wait(lambda s: s.get("state") == "STOWED", ARM_TIMEOUT_S)
        if st is None:
            row["failed"] = "팔이 STOWED 가 아님"
            return row
        seed = args.cube_seed + i
        self.arm.send("cube", seed)
        row["cube_seed"] = seed
        code, msg = set_pose.place(self.node, *STARTS[start_name], timeout=60.0)
        row["set_pose"] = msg
        if code != 0:
            row["failed"] = f"출발점에 두지 못함: {msg}"
            return row
        n_mrm = sum(dt.mrm_count.values())
        leg = dt.run_leg(i, "G2", self.goal, args.timeout)
        row.update(arrived=leg["arrived"], leg_failed=leg["failed"], t_arrived=leg.get("t_arrived"),
                   mrm=sum(dt.mrm_count.values()) - n_mrm)
        if leg.get("k1"):  # 주행 중 차체 외형과 탁자 윗면 사이 최소 2D 거리 (음수면 접촉)
            row["approach_min_gap"] = min(self.pg.footprint_table_distance(self.table, r[1], r[2], r[3]) for r in dt.traj[leg["k0"]:leg["k1"]])
        if not leg["arrived"]:
            row["failed"] = f"도착 못 함: {leg['failed']}"
            return row
        t_gate = self.gate()
        row["t_gate"] = t_gate
        if t_gate is None:
            row["failed"] = "팔 시작 조건이 15 s 안에 서지 않음"
            return row
        in_dist, info = self.stop_check(self.arm.status)
        row.update(in_dist=in_dist, **{f"stop_{k}": v for k, v in info.items()})
        self.run_arm(row, interlock)
        if row.get("t_arm_start") is not None and row.get("t_arrived") is not None:
            row["arrived_to_arm_s"] = row["t_arm_start"] - row["t_arrived"]
        return row

    def watch(self):
        """RViz 목표·AUTO 는 사용자가. ARRIVED 마다 팔을 자동으로 시작한다."""
        dt, rows, i = self.dt, [], 0
        print("[pick_mission] watch 모드. RViz 에서 탁자 앞 목표를 찍고 AUTO 를 누르면 도착 뒤 팔이 시작한다 (Ctrl-C 로 끝)", flush=True)
        while rclpy.ok():
            if not dt.spin_until(lambda: dt.st["route"] == RouteState.ARRIVED, 3600.0):
                continue
            t_arr = dt.t_arrived
            row = {"trial": i, "start": "watch", "mode": self.mode, "arrived": True, "t_arrived": t_arr}
            t_gate = self.gate(30.0)
            row["t_gate"] = t_gate
            if t_gate is not None:
                in_dist, info = self.stop_check(self.arm.status)
                row.update(in_dist=in_dist, **{f"stop_{k}": v for k, v in info.items()})
                print(f"[pick_mission] 도착. 학습 분포 {'안' if in_dist else '밖'} {info['est']['checks']}", flush=True)
                if in_dist or self.args.force:
                    self.run_arm(row)
                    row["arrived_to_arm_s"] = row.get("t_arm_start", float("nan")) - t_arr
            print(f"[pick_mission] 결과 {json.dumps(row, ensure_ascii=False, default=str)}", flush=True)
            rows.append(row)
            i += 1
            dt.spin_until(lambda: dt.st["route"] != RouteState.ARRIVED, 3600.0)  # 다음 목표까지
        return rows


def summarize(rows):
    ok = [r for r in rows if not r.get("failed")]
    s = {"trials": len(rows), "arrived": sum(bool(r.get("arrived")) for r in rows), "in_dist": sum(bool(r.get("in_dist")) for r in rows),
         "success": sum(bool(r.get("success")) for r in rows), "held": sum(bool(r.get("held")) for r in rows),
         "stowed": sum(bool(r.get("stowed")) for r in rows), "mrm": sum(int(r.get("mrm") or 0) for r in rows),
         "mission_success": sum(bool(r.get("arrived") and r.get("in_dist") and r.get("success")) for r in rows),
         "failed": [r.get("failed") for r in rows if r.get("failed")]}
    d = [r["arrived_to_arm_s"] for r in ok if r.get("arrived_to_arm_s") is not None]
    s["arrived_to_arm_s_max"] = max(d) if d else None
    disp = [r["arm_base_disp_m"] for r in ok if r.get("arm_base_disp_m") is not None]
    s["arm_base_disp_m_max"] = max(disp) if disp else None
    gaps = [r["approach_min_gap"] for r in rows if r.get("approach_min_gap") is not None]
    s["approach_min_gap"] = min(gaps) if gaps else None
    il = [r for r in rows if "auto_rejected" in r]
    if il:
        s["interlock"] = {k: il[0].get(k) for k in ("auto_route_set", "auto_available", "auto_response", "enable_control_response",
                                                   "auto_rejected", "auto_disp_m", "cmd_vel_disp_m", "teleport_disp_m", "key_disp_m")}
    return s


def main():
    ap = argparse.ArgumentParser(description="'가서 집기' 임무 노드")
    ap.add_argument("--scenario", required=True, help="isaac_scenes/config/pick_g2.yaml (장면 앱과 같은 파일)")
    ap.add_argument("--goals-file", default=os.path.expanduser("~/Jazzy/Autoware/maps/hospital_freespace/drive_goals.yaml"),
                    help="freespace 지도 정보 (planner·costmap·lanelet_map). goals 는 쓰지 않는다")
    ap.add_argument("--trials", type=int, default=1, help="출발점마다 시행 수")
    ap.add_argument("--starts", nargs="+", default=["S0"], choices=sorted(STARTS))
    ap.add_argument("--cube-seed", type=int, default=100)
    ap.add_argument("--timeout", type=float, default=240.0, help="구간마다 engage 뒤 도착까지 [wall s]")
    ap.add_argument("--interlock-test", action="store_true", help="첫 시행의 팔 동작 중 인터록 시험 4종")
    ap.add_argument("--watch", action="store_true", help="목표·AUTO 는 사용자가, 팔만 자동")
    ap.add_argument("--force", action="store_true", help="watch. 학습 분포 밖이어도 팔을 시작한다")
    ap.add_argument("--out-dir", default=os.path.expanduser("~/Jazzy/Isaac/logs/pick/mission"))
    args, _ = ap.parse_known_args()
    args.scenario = os.path.expanduser(args.scenario)
    sc = yaml.safe_load(open(args.scenario))
    plan = yaml.safe_load(open(os.path.expanduser(args.goals_file)))
    if plan.get("planner") != "freespace":
        ap.error("--goals-file 은 freespace 지도의 drive_goals.yaml 이어야 한다")

    rclpy.init()
    node = rclpy.create_node("pick_mission")
    m = Mission(node, args, sc, plan)
    dt = m.dt
    if not dt.spin_until(lambda: dt.st["init"] is not None and dt.last_odom and dt.st["route"] not in (None, RouteState.UNKNOWN), 90):
        raise SystemExit("측위·routing 이 90 s 안에 준비되지 않았다")
    if node.count_publishers("/isaac/cmd_source"):
        dt.nav2 = dtm.Nav2Watch(node, dt)
    m.mode = "ndt" if node.count_publishers(f"{dtm.NDT}/pose_with_covariance") else "truth"
    if m.arm.wait(lambda s: True, 10.0) is None:
        raise SystemExit("/isaac/arm/status 가 없다 (pick_scene --mode ros, 큐브 있음으로 띄웠나)")
    print(f"[pick_mission] 측위 {m.mode}, 정차 목표 {np.round(m.goal, 4).tolist()}", flush=True)
    rows = []
    try:
        if args.watch:
            rows = m.watch()
        else:
            i = 0
            for k in range(args.trials):
                for s in args.starts:
                    row = m.trial(i, s, interlock=args.interlock_test and i == 0)
                    print(f"[pick_mission] 시행 {i} {s}: " + json.dumps({k2: row.get(k2) for k2 in (
                        "arrived", "in_dist", "success", "held", "stowed", "arrived_to_arm_s", "arm_base_disp_m", "failed",
                        "auto_rejected", "cmd_vel_disp_m", "teleport_disp_m", "key_disp_m")}, ensure_ascii=False, default=str), flush=True)
                    rows.append(row)
                    i += 1
    except KeyboardInterrupt:
        pass
    out = os.path.join(args.out_dir, time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(out, exist_ok=True)
    keys = sorted({k for r in rows for k in r})
    with open(os.path.join(out, "trials.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows([{k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v) for k, v in r.items()} for r in rows])
    summary = summarize(rows)
    summary.update(mode=m.mode, goal=m.goal, scenario=args.scenario, starts=args.starts, trials_per_start=args.trials)
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1, default=str)
    print(f"[pick_mission] 요약 {json.dumps(summary, ensure_ascii=False, default=str)}", flush=True)
    print(f"[pick_mission] saved {out}", flush=True)


if __name__ == "__main__":
    main()
