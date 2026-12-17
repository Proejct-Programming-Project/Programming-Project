# 재생 실행 (NDT 모드 런치 + 정답 모드 입력 bag) 의 녹화 bag 에서 측위 오차·NDT 지표·측위 진단 사건·시각 지연 회귀를 내는 오프라인 분석
"""사용
    ros2 run autoware_isaac_interface loc_eval <녹화 bag> [--out 폴더] [--settle 5] [--perturb-window 3]
        [--stops <정답 실행 stops.csv>] [--goals-file <drive_goals.yaml>]
녹화할 토픽: /isaac/odom (재생 입력), /localization/kinematic_state, /localization/pose_estimator/pose_with_covariance,
    /localization/pose_estimator/{nearest_voxel_transformation_likelihood, transform_probability, iteration_num, exe_time_ms,
    initial_to_result_distance}, /diagnostics_graph/struct, /diagnostics_graph/status, /api/localization/initialization_state,
    /initialpose3d. (선택) /localization/util/downsample/pointcloud 를 녹화했으면 그 마지막 stamp 뒤 스캔 격자는 누락으로 세지 않는다.
- 범위. 측위가 처음 INITIALIZED 가 된 뒤 settle 초부터 정답 기록 끝까지. 초기화 뒤에 넣은 /initialpose3d 교란마다
  [교란 시각, + perturb-window] 는 측위 오차·지연 회귀·진단 사건에서 뺀다 (교란 메시지 header.stamp 는 sim 시각이어야 한다).
  NVTL 대 오차 표본 (아래) 은 교란 구간도 쓴다 (틀린 극소는 교란에서 나온다).
- 측위 오차. drive_test 와 같은 계산 (loc_metrics). 움직일 때 전체 (loc_*), 정지·직선·회전 (loc_still_*, loc_straight_*,
  loc_turn_*). NDT 원 출력도 같다 (ndt_pose_*).
- 시각 지연 회귀. 움직일 때 종 오차 = a − τ·v, yaw 오차 = b − τ_yaw·ω 의 최소제곱. τ > 0 이면 추정이 정답보다 τ 늦다.
- 측위 진단 사건. /autoware/localization 이 OK 가 아닌 구간의 수와 길이 (주행 중이었다면 autonomous 가 끊겨 MRM 으로 갔을 사건).
- NDT 스캔 점수 대 오차. 수렴해서 pose 를 낸 스캔마다 NVTL 과 그 pose 의 오차를 남긴다. 틀린 극소 (0.3 m 또는 5° 넘게 틀림)
  의 NVTL 최댓값과 맞은 스캔 (0.05 m·0.5° 안) 의 NVTL 하위 0.1% 를 낸다 (NVTL 임계를 정하는 자료, /initialpose3d 교란으로 모은다).
- 정차 e_loc (--stops, 이 bag 이 재생한 정답 실행의 drive_test stops.csv). 행마다 그 goal 과 정지 창 (t0, t1) 으로 drive_test 와
  같은 정차 분해 (loc_metrics.stop_decomposition, 추정은 kinematic_state, goal 좌표계, e_loc = 정답 − 추정) 를 낸다. 재생 정답은
  입력 bag 의 같은 /isaac/odom 이라 창을 다시 찾지 않는다. 창이 범위 밖이거나 교란 구간과 겹치면 재지 않는다 (status).
  stops_eval.csv (stops.csv 앞 16 열 + status, e_total_diff_m) 와 stop_e_loc_* 키를 낸다. e_total_diff 는 stops.csv 의 e_total 과
  이 bag 정답으로 다시 낸 e_total 의 종·횡 차다 (짝이 맞는 실행이면 0, 다른 실행의 stops.csv 면 cm 급).
- 좁은 통로 (--goals-file, make_freespace_map 이 낸 narrow_passages). 정답 위치가 상자 안이고 움직일 때의 kinematic_state
  횡 오차 p95·p99·최대·표본 수 (loc_narrow_*, loc_* 와 같은 범위·표본).
"""
import argparse
import csv
import json
import math
import os

import numpy as np
import yaml
from rclpy.serialization import deserialize_message
from rosbag2_py import ConverterOptions, SequentialReader, StorageOptions
from rosidl_runtime_py.utilities import get_message

from autoware_isaac_interface import loc_metrics as lm

NDT = "/localization/pose_estimator"
DEBUG = {"nearest_voxel_transformation_likelihood": "nvtl", "transform_probability": "tp", "iteration_num": "iter",
         "exe_time_ms": "exe_ms", "initial_to_result_distance": "itr_dist"}
INPUT = "/localization/util/downsample/pointcloud"  # NDT 입력 점군 (녹화했으면 마지막 stamp 뒤 격자는 누락으로 세지 않는다)
LOC_UNIT = "/autoware/localization"
INITIALIZED = 3  # autoware_adapi_v1_msgs/LocalizationInitializationState
BAD, GOOD = (0.3, 5.0), (0.05, 0.5)  # NDT pose 오차 [m, deg]: 틀린 극소 / 맞은 스캔


def sec(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def read(path):
    r = SequentialReader()
    r.open(StorageOptions(uri=path, storage_id="mcap"), ConverterOptions("", ""))
    types = {t.name: get_message(t.type) for t in r.get_all_topics_and_types()}
    d = {"gt": [], "est": [], "ndt": [], "dbg": {}, "init": [], "perturb": [], "diag": [], "paths": None, "inputs": []}
    while r.has_next():
        topic, data, _ = r.read_next()
        if topic not in types:
            continue
        m = deserialize_message(data, types[topic])
        if topic == "/isaac/odom":
            p, tw = m.pose.pose, m.twist.twist
            d["gt"].append((sec(m.header.stamp), p.position.x, p.position.y, yaw_of(p.orientation), tw.linear.x, tw.linear.y, tw.angular.z))
        elif topic == "/localization/kinematic_state":
            p = m.pose.pose
            d["est"].append((sec(m.header.stamp), p.position.x, p.position.y, yaw_of(p.orientation), p.position.z))
        elif topic == f"{NDT}/pose_with_covariance":
            p = m.pose.pose
            d["ndt"].append((sec(m.header.stamp), p.position.x, p.position.y, yaw_of(p.orientation), p.position.z))
            d["dbg"].setdefault(m.header.stamp.sec * 10 ** 9 + m.header.stamp.nanosec, {})["pose"] = True
        elif topic.startswith(f"{NDT}/") and topic[len(NDT) + 1:] in DEBUG:
            d["dbg"].setdefault(m.stamp.sec * 10 ** 9 + m.stamp.nanosec, {})[DEBUG[topic[len(NDT) + 1:]]] = float(m.data)
        elif topic == "/api/localization/initialization_state":
            d["init"].append((sec(m.stamp), m.state))
        elif topic == "/initialpose3d":
            p = m.pose.pose
            d["perturb"].append((sec(m.header.stamp), p.position.x, p.position.y, yaw_of(p.orientation)))
        elif topic == "/diagnostics_graph/struct":
            d["paths"] = [n.path for n in m.nodes]
        elif topic == "/diagnostics_graph/status":
            d["diag"].append((sec(m.stamp), m.nodes))
        elif topic == INPUT:
            d["inputs"].append(sec(m.header.stamp))
    return d


def regress(x, y):
    """y = a + k·x 의 (a, k). 표본이 모자라거나 x 가 변하지 않으면 None."""
    if len(x) < 10 or np.ptp(x) < 1e-6:
        return None
    k, a = np.polyfit(x, y, 1)
    return float(a), float(k)


def diag_events(diag, paths, t0):
    """/autoware/localization 이 OK (0) 가 아닌 구간 [(시작, 끝, 최대 수준)] (t0 뒤)."""
    if paths is None or LOC_UNIT not in paths:
        return None
    k = paths.index(LOC_UNIT)
    events, start, worst = [], None, 0
    for t, nodes in diag:
        if t < t0 or k >= len(nodes):
            continue
        level = nodes[k].level if isinstance(nodes[k].level, int) else int.from_bytes(nodes[k].level, "little")
        if level != 0:
            start = start if start is not None else t
            worst = max(worst, level)
        elif start is not None:
            events.append((start, t, worst))
            start, worst = None, 0
    if start is not None:
        events.append((start, diag[-1][0], worst))
    return events


def stop_errors(truth, est, stops, t0, t1, cut):
    """stops.csv 행마다 그 goal·정지 창의 정차 분해. 창이 [t0, t1] 밖이거나 교란 구간 cut 과 겹치면 재지 않는다.
    → [{row, status (ok, out_of_range, perturbed, no_samples), stop (stop_decomposition 결과 또는 None), e_total_diff_m}]"""
    out = []
    for r in stops:
        goal = (float(r["goal_x"]), float(r["goal_y"]), math.radians(float(r["goal_yaw_deg"])))
        w = (float(r["t0"]), float(r["t1"]))
        status = ("out_of_range" if w[0] < t0 or w[1] > t1
                  else "perturbed" if any(a <= w[1] and w[0] <= b for a, b in cut) else "ok")
        st = lm.stop_decomposition(truth, est, goal, w) if status == "ok" else None
        if status == "ok" and st is None:
            status = "no_samples"
        diff = (math.hypot(st["e_total"][0] - float(r["e_total_lon_m"]), st["e_total"][1] - float(r["e_total_lat_m"]))
                if st else None)
        out.append({"row": r, "status": status, "stop": st, "e_total_diff_m": diff})
    return out


def stop_keys(rows):
    """stop_errors 결과 → summary 키. 잰 정차의 |e_loc| 종·횡 [m]·yaw [deg] 최대·p95, 종횡 거리 최대, 잰 수·못 잰 수,
    e_total 차 최대. 잰 정차가 없으면 값은 None 이다."""
    e = np.array([r["stop"]["e_loc"] for r in rows if r["stop"]], float).reshape(-1, 3)
    n = len(e)
    mx = lambda j: float(np.abs(e[:, j]).max()) if n else None
    q = lambda j: float(np.percentile(np.abs(e[:, j]), 95)) if n else None
    return {"stop_e_loc_count": n, "stop_e_loc_missing": len(rows) - n,
            "stop_e_loc_dist_max_m": float(np.hypot(e[:, 0], e[:, 1]).max()) if n else None,
            "stop_e_loc_lon_max_m": mx(0), "stop_e_loc_lon_p95_m": q(0),
            "stop_e_loc_lat_max_m": mx(1), "stop_e_loc_lat_p95_m": q(1),
            "stop_e_loc_yaw_max_deg": mx(2), "stop_e_loc_yaw_p95_deg": q(2),
            "stop_e_total_diff_max_m": max((r["e_total_diff_m"] for r in rows if r["stop"]), default=None)}


def evaluate(d, settle, perturb_window, stops=None, boxes=None):
    truth = lm.Truth(d["gt"])
    t_init = next((t for t, s in d["init"] if s == INITIALIZED), None)
    if t_init is None or not len(truth.t):
        raise SystemExit("INITIALIZED 나 정답 기록이 없다 (녹화 토픽을 확인)")
    t0, t1 = max(t_init, truth.t[0]) + settle, truth.t[-1]  # INITIALIZED stamp 가 정답 기록보다 앞서도 정답 기록 안에서 잰다
    cut = [(p[0], p[0] + perturb_window) for p in d["perturb"] if p[0] > t_init]  # 초기화 결과 (/initialpose3d 첫 메시지) 는 뺀다
    keep = lambda t: t0 <= t <= t1 and not any(a <= t <= b for a, b in cut)
    s = {"t_initialized": t_init, "t_from": t0, "t_to": float(t1), "perturb_count": len(cut),
         "perturb_excluded_s": float(sum(max(0.0, min(b, t1) - max(a, t0)) for a, b in cut))}
    first = lm.compare(truth, [e for e in d["est"] if e[0] >= t_init][:1])
    if len(first["t"]):  # 초기화 직후 첫 추정 (정합 결과)
        s.update({"init_error_xy_m": float(first["dist"][0]), "init_error_yaw_deg": float(np.degrees(first["dyaw"][0]))})
    cmp = {}
    for key, prefix in (("est", "loc"), ("ndt", "ndt_pose")):
        c = lm.compare(truth, [e for e in d[key] if keep(e[0])])
        cmp[key] = c
        s.update(lm.error_keys(lm.select(c, c["phase"] != lm.STILL), prefix))
        for ph, name in ((lm.STILL, "still"), (lm.STRAIGHT, "straight"), (lm.TURN, "turn")):
            s.update(lm.error_keys(lm.select(c, c["phase"] == ph), f"{prefix}_{name}"))
    c = lm.select(cmp["est"], cmp["est"]["phase"] != lm.STILL)
    lon = regress(c["v"], c["lon"])
    yaw = regress(c["wz"], c["dyaw"])
    s["delay_lon_s"] = None if lon is None else -lon[1]
    s["delay_yaw_s"] = None if yaw is None else -yaw[1]
    s.update(lm.ndt_stats(d["dbg"], [(t0, t1)], input_end=max(d["inputs"]) if d["inputs"] else None))
    ev = diag_events(d["diag"], d["paths"], t0)
    if ev is not None:
        ev = [e for e in ev if not any(a <= e[0] <= b for a, b in cut)]  # 교란이 일으킨 사건은 뺀다
        dur = [b - a for a, b, _ in ev]
        s.update({"loc_diag_events": len(ev), "loc_diag_event_max_s": max(dur, default=0.0), "loc_diag_event_total_s": sum(dur)})
    n = cmp["ndt_all"] = lm.compare(truth, [e for e in d["ndt"] if t0 <= e[0] <= t1])  # 교란 구간 포함
    keys = sorted(d["dbg"])
    pairs = [(d["dbg"][k]["nvtl"], n["dist"][j], abs(math.degrees(n["dyaw"][j])))
             for k, j in zip(keys, lm.match_times(n["t"], keys)) if j >= 0 and "nvtl" in d["dbg"][k]]
    bad = [p[0] for p in pairs if p[1] > BAD[0] or p[2] > BAD[1]]
    good = [p[0] for p in pairs if p[1] < GOOD[0] and p[2] < GOOD[1]]
    s.update({"nvtl_bad_count": len(bad), "nvtl_bad_max": max(bad, default=None), "nvtl_good_count": len(good),
              "nvtl_good_p0_1": float(np.percentile(good, 0.1)) if good else None})
    if stops is not None:  # --stops: 정답 실행의 goal·정지 창
        cmp["stops"] = stop_errors(truth, d["est"], stops, t0, t1, cut)
        s.update(stop_keys(cmp["stops"]))
    if boxes is not None:  # --goals-file: narrow_passages 상자 (loc_* 와 같은 표본)
        s.update(lm.narrow_keys(cmp["est"], boxes))
    return s, cmp, ev


def write(out, d, s, cmp, ev):
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(s, f, indent=2, ensure_ascii=False)
    c = cmp["est"]
    with open(os.path.join(out, "localization.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "x", "y", "yaw", "truth_x", "truth_y", "truth_yaw", "lon_m", "lat_m", "yaw_err_deg", "v", "wz", "phase"])
        for j in range(len(c["t"])):
            w.writerow([f"{c[k][j]:.6f}" for k in ("t", "x", "y", "yaw", "truth_x", "truth_y", "truth_yaw", "lon", "lat")]
                       + [f"{math.degrees(c['dyaw'][j]):.4f}", f"{c['v'][j]:.4f}", f"{c['wz'][j]:.4f}", int(c["phase"][j])])
    n = cmp["ndt_all"]
    keys = sorted(d["dbg"])
    with open(os.path.join(out, "ndt.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "converged", "nvtl", "tp", "iteration", "exe_ms", "initial_to_result_m", "lon_m", "lat_m", "yaw_err_deg"])
        for k, j in zip(keys, lm.match_times(n["t"], keys)):
            r = d["dbg"][k]
            e = ["", "", ""] if j < 0 else [f"{n['lon'][j]:.5f}", f"{n['lat'][j]:.5f}", f"{math.degrees(n['dyaw'][j]):.4f}"]
            w.writerow([f"{k * 1e-9:.6f}", int(bool(r.get("pose")))] + [r.get(q, "") for q in ("nvtl", "tp", "iter", "exe_ms", "itr_dist")] + e)
    with open(os.path.join(out, "diag_events.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["start", "end", "duration_s", "max_level"])
        for a, b, lv in ev or []:
            w.writerow([f"{a:.3f}", f"{b:.3f}", f"{b - a:.3f}", lv])
    if "stops" in cmp:  # drive_test stops.csv 와 같은 앞 16 열 (goal·창은 입력 그대로)
        with open(os.path.join(out, "stops_eval.csv"), "w", newline="") as f:
            w = csv.writer(f)
            head = ["leg", "name", "goal_x", "goal_y", "goal_yaw_deg", "t0", "t1"]
            w.writerow(head + [f"{e}_{a}" for e in ("e_total", "e_ctrl", "e_loc") for a in ("lon_m", "lat_m", "yaw_deg")]
                       + ["status", "e_total_diff_m"])
            for r in cmp["stops"]:
                st = r["stop"]
                w.writerow([r["row"][k] for k in head] + ([*st["e_total"], *st["e_ctrl"], *st["e_loc"]] if st else [""] * 9)
                           + [r["status"], "" if r["e_total_diff_m"] is None else r["e_total_diff_m"]])


def main():
    ap = argparse.ArgumentParser(description="재생 측위 실행의 녹화 bag 분석")
    ap.add_argument("bag")
    ap.add_argument("--out", help="결과 폴더 (기본: <bag>_eval)")
    ap.add_argument("--settle", type=float, default=5.0, help="INITIALIZED 뒤 이 시간 [s] 은 빼고 잰다 (EKF 수렴)")
    ap.add_argument("--perturb-window", type=float, default=3.0, help="/initialpose3d 교란 뒤 지표에서 뺄 시간 [s]")
    ap.add_argument("--stops", help="이 bag 이 재생한 정답 실행의 drive_test stops.csv (goal·정지 창으로 정차 e_loc → stops_eval.csv)")
    ap.add_argument("--goals-file", help="narrow_passages 가 있는 drive_goals.yaml (좁은 통로 횡 오차 loc_narrow_*)")
    args, _ = ap.parse_known_args()
    stops, boxes = None, None  # bag 을 읽기 전에 입력을 확인한다
    if args.stops:
        with open(os.path.expanduser(args.stops), newline="") as f:
            stops = list(csv.DictReader(f))
    if args.goals_file:
        boxes = lm.passage_boxes((yaml.safe_load(open(os.path.expanduser(args.goals_file))) or {}).get("narrow_passages"))
        if not boxes:
            ap.error(f"{args.goals_file} 에 narrow_passages 가 없다")
    d = read(args.bag)
    s, cmp, ev = evaluate(d, args.settle, args.perturb_window, stops, boxes)
    out = args.out or args.bag.rstrip("/") + "_eval"
    write(out, d, s, cmp, ev)
    for k, v in s.items():
        print(f"[loc_eval] {k} = {v:.4f}" if isinstance(v, float) else f"[loc_eval] {k} = {v}", flush=True)
    if (s.get("stop_e_total_diff_max_m") or 0.0) > 1e-4:
        print(f"[loc_eval] 경고 stops.csv 의 e_total 과 이 bag 정답의 e_total 이 {s['stop_e_total_diff_max_m'] * 1e3:.2f} mm 다르다 "
              "(이 bag 이 재생한 실행의 stops.csv 인지 확인)", flush=True)
    print(f"[loc_eval] saved {out}", flush=True)
    if not s.get("ndt_scans") or not len(cmp["ndt_all"]["t"]):  # 정답 모드로 떴거나 NDT 가 돌지 않았다 (정답 누수)
        print("[loc_eval] NDT 출력이 없다 (정답 모드로 떴거나 NDT 가 돌지 않았다)", flush=True)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
