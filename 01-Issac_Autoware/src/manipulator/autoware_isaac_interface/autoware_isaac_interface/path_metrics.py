# 목적지 지점 모든 쌍에서 옛 경로 (지점 그래프 + freespace A*) 와 새 omni 경로의 길이·구간·회전·여유·곡률·계획 시간을 재고 판정 K1·K2·K3·K5 와 대표 쌍 그림을 내는 오프라인 도구 (차로 파일이 있으면 우측통행 판정 L1–L4 와 도로 쌍 그림도)
"""사용 (ROS 환경, GPU 없음)
    ros2 run autoware_isaac_interface path_metrics --map ~/Jazzy/Autoware/maps/hospital_site_deliver --out <폴더> [--no-figure]

- 옛 길이. drive_goals.yaml 의 place_links length_m (지도 도구가 freespace A* 로 잰 링크 길이) 로 지점 그래프 Dijkstra 비용,
  구간 수 = 지점 그래프 경로의 링크 수 (구간마다 정지).
- 새 길이. omni_astar.OmniMap.plan (지점 → 지점 한 구간). 2D 최단 = 같은 격자·여유에서 벌점·원호 없는 any-angle 꼭짓점 경로.
- 곡률. 새 경로를 velocity_smoother 재표본 → planning_validator 곡률 (make_freespace_map.chain_curvature, 1 m 마다 ego) 로 잰다.
- 대표 쌍 그림. 옛 경로는 설치된 freespace A* (pybind) 로 구간마다 다시 계획해 그린다 (첫 구간 출발 yaw 는 그 지점 도착 yaw 후보 가운데
  계획이 되는 첫 값, 다음 구간은 앞 구간 도착 yaw).
- 판정 (계획 2026-12-02 C, 결과 전에 고정). K1 모든 쌍 성공 + 새/2D 최단 중앙값 ≤ 1.05·최대 ≤ 1.15. K2 약국 → 입원실 A 1구간
  ≤ 1.1 × 2D 최단. K3 벽 거리 ≥ 0.82 m + validator 곡률 ≤ 1.0 (모든 쌍). K5 계획 ≤ 1 s (모든 쌍). K4 (폐루프) 는 따로 잰다.
  K 는 차로 파일이 있는 지도에서도 차로 없는 omni 로 잰다 (12-02 판정 그대로).
- 차로 판정 (지도 폴더에 road_lanes.yaml 이 있을 때, 계획 2026-12-06, 결과 전에 고정). 옛 = 차로 없는 omni, 새 = 차로 모드 omni.
  점은 지점과, 도로 위 지점의 다른 차로 자리 ('<지점> (안쪽 차로)', goal_web 이 반대 방향 도착에 세우는 자리) 다.
  쌍은 점 모든 쌍과 drive_test G 구간 (S→G1 … G10→G11) 이다.
  L1 모든 쌍 성공 + 계획 ≤ 1 s. L2 lane_check 위반 0 (출발·도착 잇기 구간 제외). L3 벽 거리 ≥ 0.82 m (여유 띠 안 끝 잇기는
  END_M) + validator 곡률 ≤ 1.0. L4 옛 경로가 도로를 안 지나는 쌍은 새 경로가 같다 (≤ 1 mm). 보고만 하는 것은 도로 쌍 길이 비
  (새/옛) 와 건넘 수다.
출력 <out>/path_metrics.json (판정·요약, 차로 판정은 lanes 키), pairs.csv (쌍마다), compare.png (대표 4쌍). 차로 파일이 있으면
lane_pairs.csv (차로 쌍마다) 와 lanes.png (대표 도로 4쌍, 옛 대 새, 차로선) 도 낸다.
"""
import argparse
import csv
import json
import math
import os
import time

import numpy as np
import yaml

from autoware_isaac_interface import make_freespace_map as M
from autoware_isaac_interface import omni_astar as O
from autoware_isaac_interface import place_graph as pg
from autoware_isaac_interface.road_lanes import RoadLanes, densify

REPRESENTATIVE = [("약국", "입원실 A"), ("입원실 C", "입원실 B"), ("간호사실", "처치실"), ("로비", "약국")]
EN = {"약국": "pharmacy", "입원실 A": "ward A", "입원실 B": "ward B", "입원실 C": "ward C", "간호사실": "nurse station",
      "처치실": "treatment", "로비": "lobby", "출발점": "start", "승하차장": "drop-off", "광장": "plaza", "도로 북쪽": "road N",
      "도로 북서": "road NW", "도로 서쪽": "road W"}
K = {"k1_median": 1.05, "k1_max": 1.15, "k2_ratio": 1.1, "k3_clear_m": O.CLEARANCE_M, "k3_validator": 1.0, "k5_plan_s": 1.0}
LANE_TAG = {0: ("바깥 차로", "outer lane"), 1: ("안쪽 차로", "inner lane")}  # 차로 0 = 반시계, 1 = 시계
# 대표 도로 쌍 (두 부지 지도에 다 있는 점): 유턴 + 좌회전 광장 진입, 유턴 + 안쪽 차로 도착, 유턴 + 바깥 차로 도착, 모서리 (R1 이 넘음)
LANE_REPRESENTATIVE = [("도로 서쪽", "로비"), ("도로 서쪽", "출발점 (안쪽 차로)"), ("출발점 (안쪽 차로)", "도로 북서"), ("G10", "G11")]
KL = {"l1_plan_s": 1.0, "l3_clear_m": O.CLEARANCE_M, "l3_end_m": O.END_M, "l3_validator": 1.0, "l4_same_m": 0.001}


def turning_deg(arr):
    """경로 접선 yaw 의 누적 변화 [deg]."""
    y = np.asarray(arr)[:, 2]
    return float(np.degrees(np.abs((np.diff(y) + math.pi) % (2 * math.pi) - math.pi).sum())) if len(y) > 1 else 0.0


def load(map_dir):
    with open(os.path.join(map_dir, "drive_goals.yaml")) as f:
        plan = yaml.safe_load(f)
    names = [p["name"] for p in plan["places"]]
    xy = [(float(p["xy"][0]), float(p["xy"][1])) for p in plan["places"]]
    hd = [tuple(float(h) for h in p.get("headings", pg.CARDINALS)) for p in plan["places"]]
    at = {n: i for i, n in enumerate(names)}
    w = {(at[k["from"]], at[k["to"]]): float(k["length_m"]) for k in plan["place_links"]}
    return plan, names, xy, hd, w


def pair_metrics(om, names, xy, hd, w, a, b):
    """한 쌍 (지점 번호 a → b) 의 옛·새 지표."""
    r_old = pg.plan_route(w, {a: 0.0}, b)
    row = {"from": names[a], "to": names[b], "old_ok": r_old is not None}
    goal_yaw = None
    if r_old is not None:
        legs = pg.legs_for(xy, r_old[1], None, hd)
        goal_yaw = legs[-1][3]
        row.update(old_length_m=round(r_old[0], 2), old_legs=len(legs), goal_yaw_deg=goal_yaw)
    ref = O.shortest_2d(om, xy[a], xy[b])
    row["shortest_2d_m"] = None if ref is None else round(ref, 3)
    r = om.plan(xy[a], xy[b])
    row.update(new_ok=r["ok"], new_error=r["error"], plan_s=r["plan_s"])
    if r["ok"]:
        arr = r["arr"]
        ego = np.arange(0.0, r["length_m"], 1.0)
        _, chain = M.chain_curvature(arr[:, :2], ego) if r["length_m"] >= 0.2 else (0.0, 0.0)
        row.update(new_length_m=r["length_m"], new_legs=1, corners=r["corners"], r_min=r["r_min"], clear_min_m=r["clear_min_m"],
                   validator_curvature_max=round(chain, 3), turning_deg=round(turning_deg(arr), 1),
                   end_rotate_deg=None if goal_yaw is None else round(math.degrees(O.wrap(math.radians(goal_yaw) - arr[-1, 2])), 1),
                   ratio=None if not ref else round(r["length_m"] / ref, 4),
                   old_over_new=None if r_old is None else round(r_old[0] / r["length_m"], 3))
    return row, r


def judge(rows):
    ok = [x for x in rows if x["new_ok"]]
    ratios = [x["ratio"] for x in ok if x.get("ratio")]
    k2 = next((x for x in rows if (x["from"], x["to"]) == REPRESENTATIVE[0]), None)
    out = {
        "pairs": len(rows), "new_ok": len(ok), "new_fail": [(x["from"], x["to"], x["new_error"]) for x in rows if not x["new_ok"]],
        "ratio_median": round(float(np.median(ratios)), 4) if ratios else None,
        "ratio_max": round(max(ratios), 4) if ratios else None,
        "clear_min_m": min((x["clear_min_m"] for x in ok), default=None),
        "validator_curvature_max": max((x["validator_curvature_max"] for x in ok), default=None),
        "plan_s_max": max((x["plan_s"] for x in rows), default=None),
        "plan_s_median": round(float(np.median([x["plan_s"] for x in rows])), 3) if rows else None,
        "old_legs_mean": round(float(np.mean([x["old_legs"] for x in rows if x.get("old_legs")])), 2),
        "old_over_new_median": round(float(np.median([x["old_over_new"] for x in ok if x.get("old_over_new")])), 3) if ok else None,
        "old_over_new_max": max((x["old_over_new"] for x in ok if x.get("old_over_new")), default=None),
        "k2_pair": k2,
    }
    out["K1"] = bool(len(ok) == len(rows) and ratios and out["ratio_median"] <= K["k1_median"] and out["ratio_max"] <= K["k1_max"])
    out["K2"] = bool(k2 and k2["new_ok"] and k2.get("ratio") is not None and k2["ratio"] <= K["k2_ratio"])
    out["K3"] = bool(ok and len(ok) == len(rows) and out["clear_min_m"] >= K["k3_clear_m"] - 1e-9
                     and out["validator_curvature_max"] <= K["k3_validator"])
    out["K5"] = bool(rows and out["plan_s_max"] <= K["k5_plan_s"])
    return out


def old_geometry(pl, xy, hd, w, a, b):
    """옛 지점 그래프 경로를 구간마다 freespace A* 로 다시 계획한 점열 목록 [(arr, 구간 끝 (x, y))] (실패 구간은 직선)."""
    _, path = pg.plan_route(w, {a: 0.0}, b)
    legs = pg.legs_for(xy, path, None, hd)
    syaws = pg.start_yaws(xy, list(w), None, hd)[a] or [0.0]
    out, s = [], None
    for k, (_, gx, gy, gyaw) in enumerate(legs):
        g = (gx, gy, gyaw)
        cands = [(xy[a][0], xy[a][1], y) for y in syaws] if k == 0 else [s]
        got = None
        for c in cands:
            q, _, _ = pl.plan(c, g)
            if q["ok"]:
                got = q["arr"]
                break
        if got is None:
            got = np.array([[cands[0][0], cands[0][1], 0.0, 0.0], [gx, gy, 0.0, 0.0]])
        out.append((got, (gx, gy)))
        s = g
    return out


def figure(path, om, names, xy, hd, w, results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    inst = M.installed()
    cm = inst["costmap"]
    pl = M.Planner(inst, om.rects, cm["grid_resolution"], int(round(cm["grid_length_x"] / cm["grid_resolution"])))
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    ext = [om.origin[0], om.origin[0] + om.shape[1] * om.res, om.origin[1], om.origin[1] + om.shape[0] * om.res]
    for ax, (na, nb) in zip(axes.ravel(), REPRESENTATIVE):
        if na not in names or nb not in names:  # 부지 지도처럼 그 지점이 없으면 칸을 비운다
            ax.set_axis_off()
            continue
        a, b = names.index(na), names.index(nb)
        row, r = results[(a, b)]
        old = old_geometry(pl, xy, hd, w, a, b)
        ax.imshow(~om.occ, origin="lower", extent=ext, cmap="gray", vmin=0, vmax=1, alpha=0.6)
        pts = [xy[a], xy[b]]
        old_len = 0.0
        for k, (arr, end) in enumerate(old):
            ax.plot(arr[:, 0], arr[:, 1], "-", color="tab:red", lw=1.8, label="old (place graph + hybrid A*)" if k == 0 else None)
            ax.plot(*end, "o", color="tab:red", ms=5)
            old_len += O.arc_len(arr[:, :2])
            pts += [tuple(p) for p in arr[:, :2]]
        if r["ok"]:
            ax.plot(r["arr"][:, 0], r["arr"][:, 1], "-", color="tab:blue", lw=2.2, label="new omni (1 leg)")
            pts += [tuple(p) for p in r["arr"][:, :2]]
        ax.plot(*xy[a], "s", color="k", ms=8)
        ax.plot(*xy[b], "*", color="k", ms=14)
        P = np.array(pts)
        lo, hi = P.min(axis=0) - 6.0, P.max(axis=0) + 6.0
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_aspect("equal")
        new = f"{row['new_length_m']:.1f} m" if r["ok"] else "FAIL"
        ax.set_title(f"{EN.get(na, na)} -> {EN.get(nb, nb)}: old {len(old)} legs {old_len:.1f} m / new 1 leg {new}"
                     f" (2D shortest {row['shortest_2d_m']} m)", fontsize=10)
        ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ------------------------------------------------------------ 차로 판정 (2026-12-06 우측통행)
def en(name):
    """그림용 영문 이름 ('<지점> (안쪽 차로)' 도)."""
    for kr, eng in LANE_TAG.values():
        if name.endswith(f" ({kr})"):
            base = name[:-len(kr) - 3]
            return f"{EN.get(base, base)} ({eng})"
    return EN.get(name, name)


def lane_points(names, xy, lanes):
    """차로 판정 점 [(이름, (x, y))] = 지점 + 도로 위 지점의 두 차로 자리 (goal_web lane_twins 와 같다) 가운데 지점과 다른 것."""
    pts = [(n, (float(q[0]), float(q[1]))) for n, q in zip(names, xy)]
    for n, q in zip(names, xy):
        _, _, t = lanes.frame([q])
        h = math.degrees(math.atan2(t[0, 1], t[0, 0]))
        for lane, yaw in ((0, h), (1, h + 180.0)):
            p = lanes.lane_target(q[0], q[1], yaw)
            if p is not None and math.hypot(p[0] - q[0], p[1] - q[1]) > 0.05:
                pts.append((f"{n} ({LANE_TAG[lane][0]})", (round(p[0], 3), round(p[1], 3))))
    return pts


def g_legs(plan):
    """drive_test 구간 [((이름, xy), (이름, xy))] = S→G1, G1→G2, … (drive_goals 의 spawn·names·goals). 없으면 빈 목록."""
    if not plan.get("goals") or not plan.get("spawn"):
        return []
    seq = [("S", (float(plan["spawn"][0]), float(plan["spawn"][1])))]
    seq += [(n, (float(g[0]), float(g[1]))) for n, g in zip(plan["names"], plan["goals"])]
    return list(zip(seq[:-1], seq[1:]))


def clear_margin(om, r):
    """경로 점 벽 거리 − 필요 거리의 최솟값 [m] (≥ 0 이면 L3 벽 거리 통과). 필요 = CLEARANCE_M 이고, 여유 띠 안 출발·도착 잇기
    구간 (잇기 직선 + 원호 1/4) 은 END_M 이다 (omni _smooth 와 같은 구간 규칙). 계획 출력 (arr·vertices·start_link·goal_link) 으로 다시 잰다."""
    arr, v = r["arr"][:, :2], r["vertices"]
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(arr, axis=0).T))])
    need = np.full(len(arr), O.CLEARANCE_M)
    if r["start_link"]:
        need[s <= O.arc_len(v[:2]) + O.RADIUS_M * math.pi / 2] = O.END_M
    if r["goal_link"]:
        need[s >= s[-1] - O.arc_len(v[-2:]) - O.RADIUS_M * math.pi / 2] = O.END_M
    return float((om.clearance_exact(arr) - need).min())


def lane_row(om, oml, lanes, kind, a, b):
    """한 쌍 (a, b = (이름, (x, y))) 의 옛 (차로 없는 omni, om) 과 새 (차로 모드, oml) 차로 지표. 반환 (행, 옛 결과, 새 결과)."""
    (na, pa), (nb, pb) = a, b
    r0, r = om.plan(pa, pb), oml.plan(pa, pb)
    row = {"kind": kind, "from": na, "to": nb, "from_xy": pa, "to_xy": pb, "old_ok": r0["ok"], "new_ok": r["ok"],
           "new_error": r["error"], "plan_s": r["plan_s"]}
    if r0["ok"]:
        a0 = r0["arr"]
        lc0 = lanes.lane_check(a0[:, :3])
        row.update(old_length_m=r0["length_m"], old_road_m=round(lanes.road_length(a0[:, :2]), 2),
                   old_on_road=bool(lanes.on_road(densify(a0[:, :2], 0.05)).any()), old_crossings=lanes.crossings(a0[:, :2]),
                   old_wrong_way=lc0["wrong_way"], old_off_band=lc0["off_band"])
    if r["ok"]:
        a1 = r["arr"]
        lc, lc_all = r["lane_check"], lanes.lane_check(a1[:, :3])  # 계획기 검사 (잇기 제외) 와 잇기 포함 다시 재기
        ego = np.arange(0.0, r["length_m"], 1.0)
        _, chain = M.chain_curvature(a1[:, :2], ego) if r["length_m"] >= 0.2 else (0.0, 0.0)
        row.update(new_length_m=r["length_m"], road_m=r["road_m"], new_on_road=bool(lanes.on_road(densify(a1[:, :2], 0.05)).any()),
                   crossings=r["crossings"], start_kind=r["start_kind"], goal_kind=r["goal_kind"], wrong_way=lc["wrong_way"],
                   off_band=lc["off_band"], worst=lc["worst"], wrong_way_all=lc_all["wrong_way"], off_band_all=lc_all["off_band"],
                   clear_min_m=r["clear_min_m"], clear_margin_m=round(clear_margin(oml, r), 3),
                   end_link=bool(r["start_link"] or r["goal_link"]), validator_curvature_max=round(chain, 3))
        if r0["ok"] and r0["length_m"] > 0:
            row["ratio_new_old"] = round(r["length_m"] / r0["length_m"], 4)
    if r0["ok"] and not row["old_on_road"]:  # L4 대상: 새 경로가 옛 경로와 같은 점열이어야 한다
        same_shape = r["ok"] and r["arr"].shape == r0["arr"].shape
        row.update(l4=True, l4_gap_m=float(np.abs(r["arr"][:, :2] - r0["arr"][:, :2]).max()) if same_shape else math.inf)
    return row, r0, r


def judge_lanes(rows):
    """차로 판정 L1–L4 (계획 2026-12-06, 결과 전에 고정) 와 보고만 하는 도로 쌍 (옛·새 가운데 하나가 도로를 지남) 길이 비·건넘 수."""
    ok = [x for x in rows if x["new_ok"]]
    all_ok = bool(rows) and len(ok) == len(rows)
    road = [x for x in ok if x.get("new_on_road") or x.get("old_on_road")]
    ratios = [x["ratio_new_old"] for x in road if x.get("ratio_new_old")]
    l4 = [x for x in rows if x.get("l4")]

    def hist(key, xs):
        vals = [x[key] for x in xs if x.get(key) is not None]
        return {str(k): vals.count(k) for k in sorted(set(vals))}
    out = {
        "pairs": len(rows), "new_ok": len(ok), "new_fail": [(x["from"], x["to"], x["new_error"]) for x in rows if not x["new_ok"]],
        "plan_s_max": max((x["plan_s"] for x in rows), default=None),
        "plan_s_median": round(float(np.median([x["plan_s"] for x in rows])), 3) if rows else None,
        "violations": [(x["from"], x["to"], x["wrong_way"], x["off_band"], x["worst"]) for x in ok if x["wrong_way"] or x["off_band"]],
        "violation_pairs_incl_end_links": sum(1 for x in ok if x["wrong_way_all"] or x["off_band_all"]),
        "clear_margin_min_m": min((x["clear_margin_m"] for x in ok), default=None),
        "clear_fail": [(x["from"], x["to"], x["clear_margin_m"]) for x in ok if x["clear_margin_m"] < -1e-6],
        "end_link_pairs": sum(1 for x in ok if x["end_link"]),
        "validator_curvature_max": max((x["validator_curvature_max"] for x in ok), default=None),
        "l4_pairs": len(l4),
        "l4_diff": [(x["from"], x["to"], x["l4_gap_m"] if math.isfinite(x["l4_gap_m"]) else "점 개수 다름")
                    for x in l4 if not x["l4_gap_m"] <= KL["l4_same_m"]],
        "l4_gap_max_m": max((x["l4_gap_m"] for x in l4 if math.isfinite(x["l4_gap_m"])), default=None),
        "road_pairs": len(road),
        "road_ratio_median": round(float(np.median(ratios)), 3) if ratios else None,
        "road_ratio_min": min(ratios, default=None), "road_ratio_max": max(ratios, default=None),
        "crossings_hist": hist("crossings", road), "old_crossings_hist": hist("old_crossings", road),
        "old_road_pairs_violating": sum(1 for x in road if x.get("old_wrong_way") or x.get("old_off_band")),
        "g_legs": [(x["from"], x["to"], x.get("crossings"), x.get("old_crossings"), x.get("wrong_way"), x.get("off_band"))
                   for x in rows if x["kind"] == "G"],
    }
    out["L1"] = bool(all_ok and out["plan_s_max"] <= KL["l1_plan_s"])
    out["L2"] = bool(all_ok and not out["violations"])
    out["L3"] = bool(all_ok and not out["clear_fail"] and out["validator_curvature_max"] <= KL["l3_validator"])
    out["L4"] = bool(l4 and not out["l4_diff"])
    return out


def lane_figure(path, oml, lanes, results):
    """대표 도로 4쌍 (LANE_REPRESENTATIVE) 의 옛 omni (빨강 점선) 대 차로 모드 (파랑) 경로와 차로선·진행 방향 화살표."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    ext = [oml.origin[0], oml.origin[0] + oml.shape[1] * oml.res, oml.origin[1], oml.origin[1] + oml.shape[0] * oml.res]
    bg = np.where(oml.occ, 0.25, np.where(oml.road, 0.85, 1.0))
    k = np.arange(0, lanes.n, 12)  # 6 m 마다 진행 방향 화살표
    for ax, key in zip(axes.ravel(), LANE_REPRESENTATIVE):
        if key not in results:
            ax.set_axis_off()
            continue
        row, r0, r = results[key]
        ax.imshow(bg, origin="lower", extent=ext, cmap="gray", vmin=0, vmax=1)
        ax.plot(lanes.center[:, 0], lanes.center[:, 1], "-", color="gold", lw=1.2)
        for lane, color in ((0, "tab:cyan"), (1, "tab:orange")):
            P, D = lanes.lane_xy[lane], lanes.lane_dir[lane]
            ax.plot(np.r_[P[:, 0], P[0, 0]], np.r_[P[:, 1], P[0, 1]], ":", color=color, lw=1.0,
                    label=f"{LANE_TAG[lane][1]} ({'CCW' if lane == 0 else 'CW'})")
            ax.quiver(P[k, 0], P[k, 1], D[k, 0], D[k, 1], color=color, angles="xy", scale_units="xy", scale=0.6, width=0.004)
        pts = [row["from_xy"], row["to_xy"]]
        if r0["ok"]:
            ax.plot(r0["arr"][:, 0], r0["arr"][:, 1], "--", color="tab:red", lw=1.6,
                    label=f"old omni {r0['length_m']:.1f} m, crossings {row['old_crossings']}, wrong-way {row['old_wrong_way']} pts")
            pts += [tuple(p) for p in r0["arr"][:, :2]]
        if r["ok"]:
            ax.plot(r["arr"][:, 0], r["arr"][:, 1], "-", color="tab:blue", lw=2.2,
                    label=f"lanes {r['length_m']:.1f} m, crossings {r['crossings']}, violations {row['wrong_way']}+{row['off_band']}")
            pts += [tuple(p) for p in r["arr"][:, :2]]
        ax.plot(*row["from_xy"], "s", color="k", ms=8)
        ax.plot(*row["to_xy"], "*", color="k", ms=14)
        P = np.array(pts)
        lo, hi = P.min(axis=0) - 6.0, P.max(axis=0) + 6.0
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_aspect("equal")
        ratio = f" (lanes/old x{row['ratio_new_old']:.2f})" if row.get("ratio_new_old") else ""
        ax.set_title(f"{en(key[0])} -> {en(key[1])}{ratio}", fontsize=10)
        ax.legend(loc="best", fontsize=7)
    fig.suptitle("right-hand traffic on the ring road: old omni (no lanes) vs lane mode", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--map", required=True, help="지도 폴더 (lanelet2_map.osm, drive_goals.yaml)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-figure", action="store_true")
    a = ap.parse_args()
    map_dir, out = os.path.expanduser(a.map), os.path.expanduser(a.out)
    os.makedirs(out, exist_ok=True)
    t0 = time.perf_counter()
    om = O.OmniMap.from_osm(os.path.join(map_dir, "lanelet2_map.osm"))
    om.graph(O.GO_M, O.PENALTY)
    om.graph(O.GO_M, 0.0)
    plan, names, xy, hd, w = load(map_dir)
    results, rows = {}, []
    for i in range(len(names)):
        for j in range(len(names)):
            if i != j:
                row, r = pair_metrics(om, names, xy, hd, w, i, j)
                results[(i, j)] = (row, r)
                rows.append(row)
    summary = judge(rows)
    lanes = RoadLanes.load(map_dir)  # 차로 파일이 있으면 차로 판정 (12-06)
    lane_rows, lane_results = [], {}
    if lanes is not None:
        oml = O.OmniMap.from_osm(os.path.join(map_dir, "lanelet2_map.osm"), lanes=lanes)
        oml.graph(O.GO_M, O.PENALTY)
        pts = lane_points(names, xy, lanes)
        pairs = [("place", p, q) for p in pts for q in pts if p[0] != q[0] and math.dist(p[1], q[1]) > 0.05]
        for kind, p, q in pairs + [("G", p, q) for p, q in g_legs(plan)]:
            row, r0, r = lane_row(om, oml, lanes, kind, p, q)
            lane_results[(p[0], q[0])] = (row, r0, r)
            lane_rows.append(row)
        summary["lanes"] = judge_lanes(lane_rows)
        summary["lanes"].update(criteria=KL, points=len(pts), link_counts=oml.link_counts,
                                lane_clear_min_m=round(oml.lane_clear_min, 3))
    summary.update(map=map_dir, criteria=K, params={k: getattr(O, k) for k in ("CLEARANCE_M", "GO_M", "RADIUS_M", "R_MIN_M",
                                                                               "SOFT_M", "PENALTY", "PEN_SLACK", "STEP_M")},
                   wall_s=round(time.perf_counter() - t0, 1))
    cols = ["from", "to", "old_ok", "old_length_m", "old_legs", "goal_yaw_deg", "shortest_2d_m", "new_ok", "new_error", "plan_s",
            "new_length_m", "new_legs", "corners", "r_min", "clear_min_m", "validator_curvature_max", "turning_deg",
            "end_rotate_deg", "ratio", "old_over_new"]
    with open(os.path.join(out, "pairs.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, cols, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(rows)
    if lane_rows:
        lane_cols = ["kind", "from", "to", "from_xy", "to_xy", "old_ok", "old_length_m", "old_road_m", "old_on_road", "old_crossings",
                     "old_wrong_way", "old_off_band", "new_ok", "new_error", "plan_s", "new_length_m", "road_m", "new_on_road",
                     "crossings", "start_kind", "goal_kind", "wrong_way", "off_band", "worst", "wrong_way_all", "off_band_all",
                     "clear_min_m", "clear_margin_m", "end_link", "validator_curvature_max", "ratio_new_old", "l4", "l4_gap_m"]
        with open(os.path.join(out, "lane_pairs.csv"), "w", newline="") as f:
            wr = csv.DictWriter(f, lane_cols, extrasaction="ignore")
            wr.writeheader()
            wr.writerows(lane_rows)
    if not a.no_figure:
        figure(os.path.join(out, "compare.png"), om, names, xy, hd, w, results)
        if lane_rows:
            lane_figure(os.path.join(out, "lanes.png"), oml, lanes, lane_results)
    with open(os.path.join(out, "path_metrics.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: summary[k] for k in ("pairs", "new_ok", "ratio_median", "ratio_max", "clear_min_m",
                                              "validator_curvature_max", "plan_s_max", "old_over_new_median", "K1", "K2", "K3",
                                              "K5")}, ensure_ascii=False))
    if "lanes" in summary:
        s = summary["lanes"]
        print(json.dumps({"lanes": {k: s[k] for k in ("pairs", "new_ok", "plan_s_max", "clear_margin_min_m", "validator_curvature_max",
                                                      "l4_pairs", "l4_gap_max_m", "road_pairs", "road_ratio_median", "road_ratio_max",
                                                      "crossings_hist", "L1", "L2", "L3", "L4")},
                          "violations": len(s["violations"]), "l4_diff": len(s["l4_diff"])}, ensure_ascii=False))


if __name__ == "__main__":
    main()
