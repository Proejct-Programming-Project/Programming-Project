# 폐루프 주행 기록 (drive_test 폴더) 의 속도·각속도·계획 추종·도착 오차·시간 몫을 그림과 numbers.json 으로 내는 도구 (CPU)
"""주행 추종 성능 그림 (2026-12-09, 계획 '주행 제어기' M1).

사용 (ROS 없이, GPU 안 씀):
  CUDA_VISIBLE_DEVICES="" python3 tools/drive_plots.py --out <출력 폴더> \\
      --run "RPP 정답" <drive 폴더> [--run "RPP NDT" <폴더> ...] [--caps "RPP 정답" 0.83 0.5 0.7]
- <drive 폴더> 는 drive_test 출력 폴더 (trajectory.csv 가 있는 곳) 또는 그 위 판 폴더 (drive/*/ 가 하나).
- 같은 이름으로 여러 판을 주면 한 묶음이다. 판 그림 (F1–F7) 은 묶음의 첫 판으로 그리고, 비교 그림·숫자는 모든 판을 쓴다.
- 구간 창은 events.csv 의 AUTONOMOUS (engage) 부터 route ARRIVED 까지다 (못 받은 쪽은 그 구간 기록 처음·끝).
- 상한 (--caps 이름 직진 제자리ωz 주행ωz) 기본은 지금 값 0.83 m/s·0.5·0.7 rad/s 다. 기준선과 '상한에 걸린 몫' 에만 쓴다.
- cmd.csv (drive_test 가 명령·목표 속도를 남긴 판) 가 있으면 명령·목표선과 속도 추종 오차를 더한다. 없으면 실측만 그린다.
- plan_lat_m 열이 없는 옛 기록 (차선 모드) 은 계획 대비 오차를 건너뛴다. 지도 배경은 summary 의 lanelet_map 으로 그린다.
- 계획 대비 오차 표본은 drive_test 와 같다 (창 안, 속도 > 0.02 m/s). summary 의 p95·최대와 다르면 경고한다.
출력: <out>/<묶음>/F1_path.png … F7_speed_curvature.png, 묶음이 둘 이상이면 <out>/compare_*.png, 그리고 <out>/numbers.json.
"""
import argparse
import csv
import glob
import json
import os
import re

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

CAPS = (0.83, 0.5, 0.7)  # 지금 상한 [m/s, rad/s, rad/s]: RPP desired_linear_vel, 중재기 WZ_INPLACE_MAX·WZ_DRIVE_MAX
V_MOVE = 0.02  # [m/s] drive_test MOVING_SPEED (계획 대비 오차 표본)
V_DRIVE = 0.05  # [m/s] 이보다 느리면 주행이 아니다 (멈춤·제자리 회전)
W_TURN = 0.05  # [rad/s] 주행이 아닐 때 이보다 크게 돌면 제자리 회전
W_CURVE = 0.1  # [rad/s] 주행 중 이보다 크게 돌면 곡선 주행
CRUISE = 0.95  # 상한의 이 몫 이상이면 '상한에 걸림' (직진은 순항)
K_MIN_V = 0.1  # [m/s] 곡률 (ωz/v) 은 이보다 빠를 때만 본다
ARRIVE_M, ARRIVE_DEG = 0.05, 2.5  # 도착 기준 (계획 판정 D1)
CATS = ("순항", "곡선 주행", "가감속·저속 직진", "제자리 회전", "멈춤")
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")  # dataviz 범주 색, 고정 순서
INK, INK2, GRID, SHADE = "#191919", "#666666", "#e6e6e6", "#f2f2f2"
SPEED_CMAP = LinearSegmentedColormap.from_list("speed", ("#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"))

for _f in glob.glob(os.path.expanduser("~/.local/share/fonts/nanum/NanumGothic*.ttf")):
    font_manager.fontManager.addfont(_f)
if any(f.name == "NanumGothic" for f in font_manager.fontManager.ttflist):
    plt.rcParams["font.family"] = ["NanumGothic", "DejaVu Sans"]  # 나눔에 없는 ω·κ·− 는 DejaVu 로
plt.rcParams.update({"axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": INK2, "axes.labelcolor": INK, "axes.titlecolor": INK, "text.color": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False, "font.size": 10,
                     "savefig.dpi": 120})


# ------------------------------------------------------------------ 읽기
def find_drive(path):
    if os.path.isfile(os.path.join(path, "trajectory.csv")):
        return path
    p = glob.glob(os.path.join(path, "drive", "*", "trajectory.csv"))
    if len(p) != 1:
        raise SystemExit(f"{path}: trajectory.csv 가 {len(p)} 개다 (drive 폴더 하나를 주라)")
    return os.path.dirname(p[0])


def read_rows(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def leg_windows(events, t, leg, n_legs):
    """구간마다 (구간, 창 시작, 창 끝). 시작은 AUTONOMOUS, 끝은 ARRIVED 사건 (없으면 그 구간 기록 처음·끝)."""
    out = []
    for k in range(n_legs):
        sel = leg == k
        if not sel.any():
            continue
        ev = [(float(e["t_sim"]), e["source"], e["detail"]) for e in events if e["leg"] == str(k) and e["t_sim"]]
        t0 = next((s for s, src, d in ev if src == "operation_mode" and d.startswith("AUTONOMOUS")), t[sel][0])
        t1 = next((s for s, src, d in ev if src == "route" and d == "ARRIVED" and s >= t0), t[sel][-1])
        out.append((k, t0, t1))
    return out


def window_steps(t, x, y, leg, windows):
    """창 안 표본 (mask), 표본마다 같은 창의 다음 표본까지 시간 dt·거리 ds (창 마지막 표본은 0).
    그래서 dt 합은 창마다 (마지막 − 첫 표본 시각) 의 합이다."""
    mask = np.zeros(len(t), bool)
    for k, t0, t1 in windows:
        mask |= (leg == k) & (t >= t0) & (t <= t1)
    dt, ds = np.zeros(len(t)), np.zeros(len(t))
    i = np.where(mask)[0]
    cur, nxt = i[:-1], i[1:]
    same = (nxt == cur + 1) & (leg[nxt] == leg[cur])
    dt[cur[same]] = t[nxt[same]] - t[cur[same]]
    ds[cur[same]] = np.hypot(x[nxt[same]] - x[cur[same]], y[nxt[same]] - y[cur[same]])
    return mask, dt, ds


def classify(v, wz, v_cap):
    """표본마다 시간 몫 범주 (CATS 의 번호). 주행 중 곡선이 순항보다 먼저다 (상한 속도로 도는 원호는 곡선)."""
    drive, aw = v >= V_DRIVE, np.abs(wz)
    c = np.full(len(v), 2)
    c[drive & (v >= CRUISE * v_cap)] = 0
    c[drive & (aw >= W_CURVE)] = 1
    c[~drive & (aw >= W_TURN)] = 3
    c[~drive & (aw < W_TURN)] = 4
    return c


def load(path):
    d = find_drive(path)
    tr = np.genfromtxt(os.path.join(d, "trajectory.csv"), delimiter=",", names=True)
    names = tr.dtype.names
    r = {"dir": d, "t": tr["t"], "x": tr["x"], "y": tr["y"], "v": np.hypot(tr["vx"], tr["vy"]), "wz": tr["wz"],
         "leg": tr["leg"].astype(int) if "leg" in names else np.zeros(len(tr), int),
         "plan_lat": tr["plan_lat_m"] if "plan_lat_m" in names else None,
         "plan_head": tr["plan_head_deg"] if "plan_head_deg" in names else None,
         "legs": read_rows(os.path.join(d, "legs.csv"))}
    sp = os.path.join(d, "summary.json")
    r["summary"] = json.load(open(sp)) if os.path.exists(sp) else {}
    r["windows"] = leg_windows(read_rows(os.path.join(d, "events.csv")), r["t"], r["leg"], len(r["legs"]))
    r["mask"], r["dt"], r["ds"] = window_steps(r["t"], r["x"], r["y"], r["leg"], r["windows"])
    plans = {}
    for p in read_rows(os.path.join(d, "plan.csv")):  # 구간마다 첫 계획 (받은 시각이 같은 점들)
        k = int(p["leg"])
        if plans.setdefault(k, (p["t"], []))[0] == p["t"]:
            plans[k][1].append((float(p["x"]), float(p["y"])))
    r["plans"] = {k: np.array(v) for k, (_, v) in plans.items()}
    cmd = read_rows(os.path.join(d, "cmd.csv"))
    r["cmd"] = {k: np.array([float(c[k]) if c[k] not in ("", None) else np.nan for c in cmd])
                for k in ("t", "nav2_vx", "nav2_wz", "cmd_vx", "cmd_wz", "ref_v")} if cmd else None
    if cmd:
        r["cmd"]["source"] = np.array([c["source"] for c in cmd])
    return r


# ------------------------------------------------------------------ 숫자
def abs_stats(a):
    a = np.abs(a[np.isfinite(a)])
    if not len(a):
        return None
    return {"p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)), "max": float(a.max()), "n": int(len(a))}


def plan_samples(r):
    if r["plan_lat"] is None:
        return None, None
    sel = r["mask"] & (r["v"] > V_MOVE) & np.isfinite(r["plan_lat"])
    return r["plan_lat"][sel], r["plan_head"][sel]


def in_windows(r, tq):
    """시각 tq 가운데 어느 구간 창 안에 드는 것 (bool)."""
    ok = np.zeros(len(tq), bool)
    for _, t0, t1 in r["windows"]:
        ok |= (tq >= t0) & (tq <= t1)
    return ok


def run_numbers(r, caps):
    v_cap, wzi, wzd = caps
    m, dt, v, aw = r["mask"], r["dt"], r["v"], np.abs(r["wz"])
    cats = classify(v, r["wz"], v_cap)
    shares = np.bincount(cats[m], weights=dt[m], minlength=len(CATS))
    drive, still = m & (v >= V_DRIVE), m & (v < V_DRIVE)
    rot = still & (aw >= W_TURN)
    frac = lambda a, b: float(dt[a].sum() / dt[b].sum()) if dt[b].sum() > 0 else None
    out = {"dir": r["dir"], "legs": len(r["legs"]), "legs_arrived": sum(g["arrived"] == "True" for g in r["legs"]),
           "time_s": float(dt[m].sum()), "distance_m": float(r["ds"][m].sum()),
           "shares_s": {c: float(s) for c, s in zip(CATS, shares)},
           "v_max": float(v[m].max()), "v_mean_driving": float(r["ds"][drive].sum() / dt[drive].sum()) if dt[drive].sum() else None,
           "wz_inplace_max": float(aw[still].max()) if still.any() else None,
           "wz_drive_max": float(aw[drive].max()) if drive.any() else None,
           "at_v_cap_frac_of_driving": frac(drive & (v >= CRUISE * v_cap), drive),
           "at_wz_inplace_cap_frac_of_rotation": frac(rot & (aw >= CRUISE * wzi), rot),
           "at_wz_drive_cap_frac_of_driving": frac(drive & (aw >= CRUISE * wzd), drive),
           "leg_time_s": [next((float(t1 - t0) for k, t0, t1 in r["windows"] if k == j), None) for j in range(len(r["legs"]))],
           "arrival": [{"name": g["name"], "arrived": g["arrived"] == "True",
                        "distance_m": float(g["final_distance_m"]) if g.get("final_distance_m") else None,
                        "heading_deg": float(g["final_heading_error_deg"]) if g.get("final_heading_error_deg") else None}
                       for g in r["legs"]],
           "nav2_cmd_rate_hz": r["summary"].get("nav2_cmd_rate_hz")}
    ok = [a for a in out["arrival"] if a["distance_m"] is not None]
    out["arrival_within"] = sum(a["arrived"] and a["distance_m"] <= ARRIVE_M and abs(a["heading_deg"]) <= ARRIVE_DEG for a in ok)
    out["arrival_distance_max_m"] = max((a["distance_m"] for a in ok), default=None)
    out["arrival_heading_max_deg"] = max((abs(a["heading_deg"]) for a in ok), default=None)
    lat, head = plan_samples(r)
    out["plan_lat_m"] = abs_stats(lat) if lat is not None else None
    out["plan_head_deg"] = abs_stats(head) if head is not None else None
    s = r["summary"]
    if out["plan_lat_m"] and s.get("plan_lateral_error_p95_m") is not None:  # drive_test 집계와 대조
        d = max(abs(out["plan_lat_m"]["p95"] - s["plan_lateral_error_p95_m"]),
                abs(out["plan_lat_m"]["max"] - s["plan_lateral_error_max_m"]))
        out["plan_lat_vs_summary_diff_m"] = d
        if d > 1e-4:
            print(f"[drive_plots] 경고 {r['dir']}: 계획 횡 오차가 summary 와 {d * 1e3:.2f} mm 다르다 (창·표본 정의 확인)")
    c = r["cmd"]
    if c is not None:  # 명령 시각에 실측 속도를 보간해 견준다 (창 안 표본만)
        sel = in_windows(r, c["t"])
        vm = np.interp(c["t"][sel], r["t"], v)
        out["speed_err_vs_cmd_mps"] = abs_stats(vm - np.abs(c["cmd_vx"][sel]))
        out["speed_err_vs_ref_mps"] = abs_stats(vm - np.abs(c["ref_v"][sel]))
        out["cmd_sources"] = {s: int(n) for s, n in zip(*np.unique(c["source"][sel], return_counts=True))}
    return out


def pooled_numbers(runs, nums):
    lat = [plan_samples(r)[0] for r in runs]
    head = [plan_samples(r)[1] for r in runs]
    times = [n["time_s"] for n in nums]
    return {"runs": len(runs), "legs_arrived": sum(n["legs_arrived"] for n in nums), "legs": sum(n["legs"] for n in nums),
            "arrival_within": sum(n["arrival_within"] for n in nums),
            "time_s_mean": float(np.mean(times)), "time_s_min": float(min(times)), "time_s_max": float(max(times)),
            "shares_s_mean": {c: float(np.mean([n["shares_s"][c] for n in nums])) for c in CATS},
            "plan_lat_m": abs_stats(np.concatenate(lat)) if all(a is not None for a in lat) else None,
            "plan_head_deg": abs_stats(np.concatenate(head)) if all(a is not None for a in head) else None,
            "arrival_distance_max_m": max((n["arrival_distance_max_m"] for n in nums if n["arrival_distance_max_m"] is not None),
                                          default=None),
            "arrival_heading_max_deg": max((n["arrival_heading_max_deg"] for n in nums if n["arrival_heading_max_deg"] is not None),
                                           default=None),
            "v_max": max(n["v_max"] for n in nums)}


# ------------------------------------------------------------------ 판 그림
def active_axis(r):
    """창 안 표본의 '주행 시간 축' (구간 사이 준비 시간을 뺀 누적 시간)."""
    m = r["mask"]
    xa = np.full(len(r["t"]), np.nan)
    cum = np.cumsum(r["dt"][m])
    xa[m] = cum - r["dt"][m]
    return xa


def shade_legs(ax, r, xa, label=True):
    for j, (k, t0, t1) in enumerate(r["windows"]):
        sel = r["mask"] & (r["leg"] == k)
        if not sel.any():
            continue
        a, b = xa[sel][0], xa[sel][-1]
        if j % 2 == 0:
            ax.axvspan(a, b, color=SHADE, zorder=0, lw=0)
        if label:  # 구간 이름은 축 안 위쪽 (제목과 겹치지 않게)
            ax.text((a + b) / 2, 0.98, r["legs"][k]["name"], transform=ax.get_xaxis_transform(), ha="center", va="top",
                    fontsize=8, color=INK2)


def cap_line(ax, y, text, style="--"):
    ax.axhline(y, color=INK2, lw=1.0, ls=style, zorder=1)
    ax.text(1.0, y, f" {text}", transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=8, color=INK2)


def longest_leg(r):
    return max(r["windows"], key=lambda w: w[2] - w[1])


def timeline(r, caps, out, title, key):
    """F2 (속도) 또는 F3 (ωz): 위는 판 전체 (주행 시간 축), 아래는 가장 긴 구간 (그 구간 engage 부터 sim 시간)."""
    v_cap, wzi, wzd = caps
    xa, m = active_axis(r), r["mask"]
    meas = r["v"] if key == "v" else r["wz"]
    c = r["cmd"]
    series = [("실측 (Isaac 정답)", r["t"], meas, SERIES[0])]
    if c is not None:
        series.append(("명령 (/isaac/cmd_vel)", c["t"], np.abs(c["cmd_vx"]) if key == "v" else c["cmd_wz"], SERIES[1]))
        if key == "v":
            series.append(("목표 (계획 궤적 최근접점)", c["t"], np.abs(c["ref_v"]), SERIES[2]))
    k, t0, t1 = longest_leg(r)
    fig, axes = plt.subplots(2, 1, figsize=(16, 8), gridspec_kw={"height_ratios": [1, 1], "hspace": 0.35})
    for ax, zoom in zip(axes, (False, True)):
        if not zoom:
            shade_legs(ax, r, xa)
        for name, ts, ys, col in series:
            if zoom:
                sel = (ts >= t0) & (ts <= t1)
                ax.plot(ts[sel] - t0, ys[sel], color=col, lw=1.3, label=name)
            elif ts is r["t"]:
                ax.plot(np.where(m, xa, np.nan), np.where(m, ys, np.nan), color=col, lw=1.0, label=name)
            else:  # 명령 시각을 주행 시간 축으로 옮긴다 (창 안만)
                sel = in_windows(r, ts)
                ax.plot(np.interp(ts[sel], r["t"][m], xa[m]), ys[sel], color=col, lw=0.8, label=name, alpha=0.85)
        if key == "v":
            cap_line(ax, v_cap, f"직진 상한 {v_cap:g} m/s")
            ax.set_ylabel("속도 [m/s]")
            ax.set_ylim(-0.03, max(v_cap * 1.2, np.nanmax(meas[m]) * 1.08))
        else:
            for s in (1, -1):
                cap_line(ax, s * wzi, f"제자리 ±{wzi:g}", ":")
                cap_line(ax, s * wzd, f"주행 ±{wzd:g}")
            ax.set_ylabel("ωz [rad/s]")
        ax.set_xlim(left=0)
    axes[0].set_xlabel("주행 시간 [s] (구간 사이 준비 시간 뺌, 회색 띠 = 구간)")
    axes[1].set_xlabel(f"{r['legs'][k]['name']} 구간 engage 뒤 시간 [s]")
    what = ("속도" if key == "v" else "각속도 ωz") + (" (실측)" if len(series) == 1 else "")
    axes[0].set_title(f"{title} — {what}, 전체 {len(r['windows'])}구간", loc="left", fontsize=12)
    axes[1].set_title(f"가장 긴 구간 {r['legs'][k]['name']} 확대", loc="left", fontsize=11)
    if len(series) > 1:
        axes[0].legend(loc="upper right", ncol=len(series), bbox_to_anchor=(1.0, 1.16))
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def fig_path(r, caps, out, title):
    fig, ax = plt.subplots(figsize=(11, 9))
    osm = r["summary"].get("lanelet_map")
    m = r["mask"]
    pts = np.stack([r["x"], r["y"]], 1)
    lo, hi = pts[m].min(0) - 3.0, pts[m].max(0) + 3.0
    if osm and os.path.exists(osm):
        try:
            from autoware_isaac_interface import omni_astar as O
            om = O.OmniMap.from_osm(osm)
            ext = [om.origin[0], om.origin[0] + om.shape[1] * om.res, om.origin[1], om.origin[1] + om.shape[0] * om.res]
            ax.imshow(~om.occ, origin="lower", extent=ext, cmap="gray", vmin=0, vmax=1, alpha=0.35, interpolation="nearest")
        except Exception as e:  # 배경은 꾸밈이다 (옛 지도 형식이면 빼고 그린다)
            print(f"[drive_plots] 지도 배경 생략 ({osm}): {e}")
    for k, p in r["plans"].items():
        ax.plot(p[:, 0], p[:, 1], "--", color=INK2, lw=0.9, alpha=0.7, label="계획 (구간 첫 계획)" if k == min(r["plans"]) else None)
    i = np.where(r["ds"] > 0)[0]
    lc = LineCollection(np.stack([pts[i], pts[i + 1]], 1), cmap=SPEED_CMAP, norm=plt.Normalize(0, caps[0] * 1.05), lw=2.6)
    lc.set_array(r["v"][i])
    ax.add_collection(lc)
    cb = fig.colorbar(lc, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("실측 속도 [m/s]")
    seen = []
    for g in r["legs"]:
        gx, gy, _ = map(float, g["goal"].split())
        dup = sum(np.hypot(gx - a, gy - b) < 0.5 for a, b in seen)  # 같은 자리 목표는 이름을 아래로 쌓는다
        seen.append((gx, gy))
        ax.plot(gx, gy, "o", ms=8, mfc="white", mec=INK, mew=1.4, zorder=5)
        ax.annotate(g["name"], (gx, gy), xytext=(6, 6 - 13 * dup), textcoords="offset points", fontsize=10, zorder=6)
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(f"{title} — 지나온 길 (속도로 색칠)", loc="left", fontsize=12)
    if r["plans"]:
        ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="none")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def fig_plan_errors(r, out, title):
    lat, head = plan_samples(r)
    if lat is None:
        return False
    sel = r["mask"] & (r["v"] > V_MOVE) & np.isfinite(r["plan_lat"])
    dist = np.cumsum(r["ds"])[sel] - r["ds"][sel]
    fig, axes = plt.subplots(2, 2, figsize=(16, 7), gridspec_kw={"width_ratios": [4, 1], "hspace": 0.4, "wspace": 0.12})
    for row, (vals, unit, scale, name) in enumerate(((lat, "cm", 100.0, "횡 오차"), (head, "°", 1.0, "헤딩 오차"))):
        ax, axh = axes[row]
        ax.plot(dist, vals * scale, ".", ms=1.2, color=SERIES[0])
        ax.axhline(0, color=INK2, lw=0.8)
        for k, _, _ in r["windows"]:
            s = sel & (r["leg"] == k)
            if s.any():
                d0 = (np.cumsum(r["ds"]) - r["ds"])[s][0]
                ax.axvline(d0, color=GRID, lw=1.0, zorder=0)
                ax.text(d0, 0.98, f" {r['legs'][k]['name']}", transform=ax.get_xaxis_transform(), fontsize=8, color=INK2, va="top")
        ax.set_ylabel(f"{name} [{unit}] (정답 − 계획)")
        st = abs_stats(vals)
        axh.hist(np.abs(vals) * scale, bins=50, color=SERIES[0], edgecolor="white", linewidth=0.5)
        for q, ls in (("p50", ":"), ("p95", "--"), ("max", "-")):
            axh.axvline(st[q] * scale, color=INK2, ls=ls, lw=1.0)
        axh.set_title(f"|{name}| p50 {st['p50'] * scale:.2f} · p95 {st['p95'] * scale:.2f} · 최대 {st['max'] * scale:.2f} {unit}",
                      fontsize=9, loc="left")
        axh.set_xlabel(f"|{name}| [{unit}]")
        axh.set_yticks([])
    axes[1][0].set_xlabel("주행 거리 [m] (움직인 표본, 세로선 = 구간 시작)")
    axes[0][0].set_title(f"{title} — 계획 경로 대비 추종 오차", loc="left", fontsize=12)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return True


def fig_arrival(r, out, title):
    legs = r["legs"]
    names = [g["name"] for g in legs]
    d = np.array([float(g["final_distance_m"]) * 100 if g.get("final_distance_m") else np.nan for g in legs])
    h = np.array([abs(float(g["final_heading_error_deg"])) if g.get("final_heading_error_deg") else np.nan for g in legs])
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.2), gridspec_kw={"wspace": 0.2})
    for ax, vals, lim, unit, name in ((axes[0], d, ARRIVE_M * 100, "cm", "도착 거리"), (axes[1], h, ARRIVE_DEG, "°", "|도착 헤딩 오차|")):
        ax.bar(np.arange(len(names)), np.nan_to_num(vals), color=SERIES[0], width=0.6)
        ax.set_xticks(np.arange(len(names)), names)
        cap_line(ax, lim, f"기준 {lim:g} {unit}")
        for j, (g, val) in enumerate(zip(legs, vals)):
            ax.text(j, (0 if np.isnan(val) else val), "실패" if g["arrived"] != "True" else f"{val:.1f}", ha="center", va="bottom",
                    fontsize=8, color=INK)
        ax.set_ylabel(f"{name} [{unit}]")
        ax.grid(axis="x", visible=False)
    axes[0].set_title(f"{title} — 구간별 도착 오차 (기록 끝, 정답)", loc="left", fontsize=12)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def stacked(ax, rows, labels, horizontal=True, pct=False):
    """rows: 막대마다 범주별 값 (CATS 순서). 범주 색은 고정 순서, 조각 사이는 흰 틈."""
    rows = np.asarray(rows, float)
    left, pos = np.zeros(len(rows)), np.arange(len(rows))
    for c in range(len(CATS)):
        val = rows[:, c]
        kw = dict(color=SERIES[c], edgecolor="white", linewidth=1.5, label=CATS[c])
        (ax.barh(pos, val, left=left, height=0.62, **kw) if horizontal else ax.bar(pos, val, bottom=left, width=0.5, **kw))
        tot = rows.sum(1)
        for j in range(len(rows)):
            if tot[j] > 0 and val[j] / tot[j] >= 0.06:
                txt = f"{100 * val[j] / tot[j]:.0f}%" if pct else f"{val[j]:.0f}"
                at = (left[j] + val[j] / 2, j) if horizontal else (j, left[j] + val[j] / 2)
                ax.text(*at, txt, ha="center", va="center", fontsize=8, color=INK)
        left += val
    (ax.set_yticks if horizontal else ax.set_xticks)(pos, labels)


def fig_shares(r, caps, out, title):
    cats = classify(r["v"], r["wz"], caps[0])
    rows, labels = [], []
    for k, _, _ in r["windows"]:
        s = r["mask"] & (r["leg"] == k)
        rows.append(np.bincount(cats[s], weights=r["dt"][s], minlength=len(CATS)))
        labels.append(r["legs"][k]["name"])
    fig, axes = plt.subplots(1, 2, figsize=(15, 0.42 * len(rows) + 2.4), gridspec_kw={"width_ratios": [4, 1], "wspace": 0.25})
    stacked(axes[0], rows[::-1], labels[::-1])
    axes[0].set_xlabel("시간 [s] (engage → 도착)")
    axes[0].grid(axis="y", visible=False)
    tot = np.sum(rows, 0)
    stacked(axes[1], [tot], [f"합 {tot.sum():.0f} s"], horizontal=False, pct=True)
    axes[1].set_yticks([])
    axes[1].grid(visible=False)
    axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=len(CATS))
    axes[0].set_title(f"{title} — 시간 몫 (순항 = 직진 상한 {CRUISE:.0%} 이상)", loc="left", fontsize=12, pad=28)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def fig_curvature(r, caps, out, title):
    v_cap, _, wzd = caps
    sel = r["mask"] & (r["v"] > K_MIN_V)
    k = np.abs(r["wz"][sel] / r["v"][sel])
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(k, r["v"][sel], ".", ms=2, alpha=0.25, color=SERIES[0], label="실측 표본 (창 안, v > 0.1 m/s)")
    kk = np.linspace(1e-3, 3.0, 400)
    ax.plot(kk, np.minimum(v_cap, wzd / kk), "--", color=INK2, lw=1.2, label=f"상한 min({v_cap:g}, {wzd:g}/|κ|)")
    ax.set_xlim(0, 3.0)
    ax.set_ylim(0, v_cap * 1.2)
    ax.set_xlabel("|곡률| = |ωz / v| [1/m]")
    ax.set_ylabel("속도 [m/s]")
    ax.set_title(f"{title} — 곡률에 따른 속도", loc="left", fontsize=12)
    ax.legend(loc="upper right")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ 비교 그림
def same_legs(groups):
    names = [[g["name"] for g in runs[0]["legs"]] for _, runs, _ in groups]
    return names[0] if all(n == names[0] for n in names) else None


def compare(groups, nums, out):
    labels = [name for name, _, _ in groups]
    cols = {name: SERIES[j % len(SERIES)] for j, name in enumerate(labels)}
    # 시간 몫
    fig, ax = plt.subplots(figsize=(14, 0.7 * len(groups) + 2.0))
    rows = [[nums[n]["pooled"]["shares_s_mean"][c] for c in CATS] for n in labels]
    stacked(ax, rows[::-1], labels[::-1])
    for j, n in enumerate(labels[::-1]):
        p = nums[n]["pooled"]
        rng = f" ({p['time_s_min']:.0f}–{p['time_s_max']:.0f})" if p["runs"] > 1 else ""
        ax.text(p["time_s_mean"], j, f"  {p['time_s_mean']:.0f} s{rng}", va="center", fontsize=9)
    ax.set_xlabel("시간 [s] (engage → 도착, 판 평균)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=len(CATS))
    ax.set_title("시간 몫 비교", loc="left", fontsize=12, pad=28)
    fig.savefig(os.path.join(out, "compare_time_shares.png"), bbox_inches="tight")
    plt.close(fig)
    # 계획 대비 오차 분포 (판을 모은 표본)
    have = [(n, runs) for n, runs, _ in groups if plan_samples(runs[0])[0] is not None]
    if len(have) >= 2:
        fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"wspace": 0.2})
        for gi, (n, runs) in enumerate(have):
            for ax, j, scale, unit in ((axes[0], 0, 100.0, "cm"), (axes[1], 1, 1.0, "°")):
                a = np.sort(np.abs(np.concatenate([plan_samples(r)[j] for r in runs]))) * scale
                y = np.arange(1, len(a) + 1) / len(a)
                ax.plot(a, y, color=cols[n], lw=1.6, label=f"{n} ({len(runs)}판)")
                p95 = np.percentile(a, 95)
                ax.plot([p95], [0.95], "o", ms=8, color=cols[n], mec="white", mew=2)
                ax.annotate(f"p95 {p95:.2f}", (p95, 0.95), xytext=(6, -12 - 12 * gi), textcoords="offset points", fontsize=8,
                            color=INK)
        axes[0].set_xlabel("|횡 오차| [cm] (정답 − 계획, 움직일 때)")
        axes[1].set_xlabel("|헤딩 오차| [°]")
        for ax in axes:
            ax.set_ylabel("누적 비율")
            ax.set_xscale("symlog", linthresh=0.1)
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))  # mathtext 지수 표기를 피한다
        axes[0].legend(loc="lower right")
        axes[0].set_title("계획 경로 대비 추종 오차 분포 (누적)", loc="left", fontsize=12)
        fig.savefig(os.path.join(out, "compare_plan_errors.png"), bbox_inches="tight")
        plt.close(fig)
    # 구간별 도착 오차·걸린 시간 (구간 이름이 같을 때만)
    names = same_legs(groups)
    if names:
        w = 0.8 / len(groups)
        fig, axes = plt.subplots(3, 1, figsize=(max(10, 1.1 * len(names) * len(groups) / 2 + 6), 11), gridspec_kw={"hspace": 0.45})
        for j, (n, runs, _) in enumerate(groups):
            xs = np.arange(len(names)) + (j - (len(groups) - 1) / 2) * w
            per = nums[n]["runs"]
            for ax, f in ((axes[0], lambda a: np.nan if a["distance_m"] is None else a["distance_m"] * 100),
                          (axes[1], lambda a: np.nan if a["heading_deg"] is None else abs(a["heading_deg"]))):
                vals = np.array([[f(a) for a in p["arrival"]] for p in per])
                ax.bar(xs, np.nanmean(vals, 0), width=w * 0.9, color=cols[n], label=f"{n} ({len(runs)}판 평균)")
                if len(runs) > 1:
                    ax.plot(np.repeat(xs[None], len(runs), 0).ravel(), vals.ravel(), "o", ms=3, color=INK, alpha=0.6)
            tv = np.array([[np.nan if x is None else x for x in p["leg_time_s"]] for p in per])
            axes[2].bar(xs, np.nanmean(tv, 0), width=w * 0.9, color=cols[n], label=f"{n}")
            if len(runs) > 1:
                axes[2].plot(np.repeat(xs[None], len(runs), 0).ravel(), tv.ravel(), "o", ms=3, color=INK, alpha=0.6)
        cap_line(axes[0], ARRIVE_M * 100, f"기준 {ARRIVE_M * 100:g} cm")
        cap_line(axes[1], ARRIVE_DEG, f"기준 {ARRIVE_DEG:g}°")
        for ax, yl in zip(axes, ("도착 거리 [cm]", "|도착 헤딩 오차| [°]", "구간 시간 [s] (engage → 도착)")):
            ax.set_xticks(np.arange(len(names)), names)
            ax.set_ylabel(yl)
            ax.grid(axis="x", visible=False)
        axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=len(groups))
        axes[0].set_title("구간별 도착 오차와 걸린 시간 (점 = 판 하나)", loc="left", fontsize=12, pad=24)
        fig.savefig(os.path.join(out, "compare_legs.png"), bbox_inches="tight")
        plt.close(fig)
    # 주행 속도 분포 (시간 가중)
    fig, ax = plt.subplots(figsize=(12, 4.6))
    bins = np.arange(0, 1.6 + 1e-9, 0.02)
    for n, runs, caps in groups:
        v = np.concatenate([r["v"][r["mask"] & (r["v"] >= V_DRIVE)] for r in runs])
        dt = np.concatenate([r["dt"][r["mask"] & (r["v"] >= V_DRIVE)] for r in runs])
        h, _ = np.histogram(v, bins=bins, weights=dt)
        ax.stairs(100 * h / dt.sum(), bins, color=cols[n], lw=1.6, label=f"{n} (상한 {caps[0]:g} m/s)")
        ax.axvline(caps[0], color=cols[n], ls="--", lw=1.0)
    ax.set_xlabel("실측 속도 [m/s] (주행 중, v ≥ 0.05)")
    ax.set_ylabel("주행 시간 몫 [%] (0.02 m/s 칸)")
    ax.legend(loc="upper left")
    ax.set_title("주행 속도 분포 (점선 = 직진 상한)", loc="left", fontsize=12)
    fig.savefig(os.path.join(out, "compare_speed.png"), bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ main
def slug(name):
    return re.sub(r"[^\w.-]+", "_", name).strip("_")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", nargs=2, action="append", required=True, metavar=("이름", "폴더"))
    ap.add_argument("--caps", nargs=4, action="append", default=[], metavar=("이름", "V", "WZ_INPLACE", "WZ_DRIVE"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    caps_of = {n: tuple(map(float, c)) for n, *c in a.caps}
    order, runs_of = [], {}
    for name, path in a.run:
        if name not in runs_of:
            order.append(name)
        runs_of.setdefault(name, []).append(load(path))
    groups = [(n, runs_of[n], caps_of.get(n, CAPS)) for n in order]
    os.makedirs(a.out, exist_ok=True)
    nums = {}
    for name, runs, caps in groups:
        per = [run_numbers(r, caps) for r in runs]
        nums[name] = {"caps": dict(zip(("v", "wz_inplace", "wz_drive"), caps)), "runs": per, "pooled": pooled_numbers(runs, per)}
        d = os.path.join(a.out, slug(name))
        os.makedirs(d, exist_ok=True)
        r, title = runs[0], name + (f" (1/{len(runs)}판)" if len(runs) > 1 else "")
        fig_path(r, caps, os.path.join(d, "F1_path.png"), title)
        timeline(r, caps, os.path.join(d, "F2_speed.png"), title, "v")
        timeline(r, caps, os.path.join(d, "F3_wz.png"), title, "wz")
        fig_plan_errors(r, os.path.join(d, "F4_plan_errors.png"), title)
        fig_arrival(r, os.path.join(d, "F5_arrival.png"), title)
        fig_shares(r, caps, os.path.join(d, "F6_time_shares.png"), title)
        fig_curvature(r, caps, os.path.join(d, "F7_speed_curvature.png"), title)
        p = nums[name]["pooled"]
        lat = p["plan_lat_m"]
        print(f"[drive_plots] {name}: {p['runs']}판, 도착 {p['legs_arrived']}/{p['legs']} (기준 안 {p['arrival_within']}), "
              f"시간 {p['time_s_mean']:.1f} s, 최고 {p['v_max']:.3f} m/s"
              + (f", 계획 횡 p95 {lat['p95'] * 100:.2f} 최대 {lat['max'] * 100:.2f} cm" if lat else ""))
    if len(groups) >= 2:
        compare(groups, nums, a.out)
    with open(os.path.join(a.out, "numbers.json"), "w") as f:
        json.dump(nums, f, indent=2, ensure_ascii=False)
    return nums


if __name__ == "__main__":
    main()
