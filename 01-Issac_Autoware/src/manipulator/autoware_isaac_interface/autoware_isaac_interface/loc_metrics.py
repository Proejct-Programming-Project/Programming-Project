# 측위 추정값을 Isaac 정답과 비교하는 공용 계산 (drive_test 온라인 기록과 loc_eval 재생 분석이 같이 쓴다)
"""오차는 정답 몸체 좌표로 낸다. 종 (lon, 앞 +), 횡 (lat, 왼쪽 +), yaw (추정 − 정답).
정답은 추정값 stamp 시각으로 선형 보간한다 (yaw 는 unwrap 뒤 보간). 정답 기록 범위 밖 표본은 뺀다.
구간 구분 (정답 속도 기준). 정지는 |v| < 0.005 m/s 이고 |ω| < 0.005 rad/s, 직선은 |ω| < 0.05 rad/s, 나머지는 회전이다
(제자리 회전은 "움직임" 이다. drive_test 지도 오차의 MOVING_SPEED 0.02 m/s 와 기준이 다르다).
정차 분해 (goal 좌표계 종·횡·yaw). e_total = 정답 − goal, e_ctrl = 추정 − goal, e_loc = 정답 − 추정 = e_total − e_ctrl.
부호 주의. 측위 오차 (compare, loc_*, localization.csv) 는 추정 − 정답 이고 e_loc 는 정답 − 추정 이라, 방향이 같으면 e_loc ≈ −loc 이다.
좁은 통로 (narrow_keys). 정답 위치가 drive_goals.yaml narrow_passages 의 상자 안이고 움직일 때 (정지 아님) 의 횡 오차 p95·p99·최대.
"""
import numpy as np

STILL_V, STILL_W, STRAIGHT_W = 0.005, 0.005, 0.05
STILL, STRAIGHT, TURN = 0, 1, 2


def wrap(a):
    return (np.asarray(a, float) + np.pi) % (2.0 * np.pi) - np.pi


class Truth:
    """정답 궤적. rows 는 (t, x, y, yaw, vx, vy, wz) 열이다 (drive_test traj 와 같은 순서)."""

    def __init__(self, rows):
        a = np.asarray(rows, float).reshape(-1, 7)
        a = a[np.argsort(a[:, 0], kind="stable")]
        self.t, self.x, self.y = a[:, 0], a[:, 1], a[:, 2]
        self.yaw = np.unwrap(a[:, 3])
        self.v, self.wz = np.hypot(a[:, 4], a[:, 5]), a[:, 6]

    def at(self, t):
        """시각 배열 → (기록 범위 안 여부, x, y, yaw, |v|, ωz)."""
        t = np.asarray(t, float)
        inside = (t >= self.t[0]) & (t <= self.t[-1]) if len(self.t) else np.zeros(t.shape, bool)
        f = lambda c: np.interp(t, self.t, c) if len(self.t) else np.full(t.shape, np.nan)
        return inside, f(self.x), f(self.y), wrap(f(self.yaw)), f(self.v), f(self.wz)

    def still(self):
        return (self.v < STILL_V) & (np.abs(self.wz) < STILL_W)


def body_errors(rx, ry, ryaw, px, py, pyaw):
    """기준 자세 (rx, ry, ryaw) 좌표계에서 본 p − 기준 (종, 횡, yaw)."""
    dx, dy = np.asarray(px, float) - rx, np.asarray(py, float) - ry
    c, s = np.cos(ryaw), np.sin(ryaw)
    return c * dx + s * dy, -s * dx + c * dy, wrap(np.asarray(pyaw, float) - ryaw)


def compare(truth, est):
    """est 의 (t, x, y, yaw, ...) 행을 같은 시각 정답과 비교한다. 열 이름별 배열 dict 를 돌려준다."""
    e = np.asarray(est, float)
    e = e.reshape(-1, e.shape[-1] if e.ndim == 2 else 4)
    inside, tx, ty, tyaw, v, wz = truth.at(e[:, 0])
    e, tx, ty, tyaw, v, wz = e[inside], tx[inside], ty[inside], tyaw[inside], v[inside], wz[inside]
    lon, lat, dyaw = body_errors(tx, ty, tyaw, e[:, 1], e[:, 2], e[:, 3])
    phase = np.where((v < STILL_V) & (np.abs(wz) < STILL_W), STILL, np.where(np.abs(wz) < STRAIGHT_W, STRAIGHT, TURN))
    return {"t": e[:, 0], "x": e[:, 1], "y": e[:, 2], "yaw": e[:, 3], "truth_x": tx, "truth_y": ty, "truth_yaw": tyaw,
            "lon": lon, "lat": lat, "dyaw": dyaw, "dist": np.hypot(lon, lat), "v": v, "wz": wz, "phase": phase}


def select(c, mask):
    return {k: v[mask] for k, v in c.items()}


def error_keys(c, prefix):
    """compare 결과 → summary 키. 표본이 없으면 값은 None 이다."""
    n = len(c["t"])
    q = lambda x, p: float(np.percentile(np.abs(x), p)) if n else None
    mx = lambda x: float(np.abs(x).max()) if n else None
    rms = lambda x: float(np.sqrt(np.mean(np.square(x)))) if n else None
    deg = lambda v: None if v is None else float(np.degrees(v))
    return {f"{prefix}_samples": n,
            f"{prefix}_error_max_m": mx(c["dist"]),
            f"{prefix}_lateral_error_max_m": mx(c["lat"]), f"{prefix}_lateral_error_p95_m": q(c["lat"], 95),
            f"{prefix}_lateral_error_rms_m": rms(c["lat"]),
            f"{prefix}_longitudinal_error_max_m": mx(c["lon"]), f"{prefix}_longitudinal_error_p95_m": q(c["lon"], 95),
            f"{prefix}_longitudinal_error_rms_m": rms(c["lon"]),
            f"{prefix}_yaw_error_max_deg": deg(mx(c["dyaw"])), f"{prefix}_yaw_error_p95_deg": deg(q(c["dyaw"], 95))}


def passage_boxes(passages):
    """drive_goals.yaml 의 narrow_passages ({leg, at, ..., box: [xmin, ymin, xmax, ymax]} 목록, make_freespace_map 이 낸다)
    → 상자 (xmin, ymin, xmax, ymax) 목록. 형식이 틀리면 (항목 목록이 아님, box 없음, 수가 아님, 4개가 아님, NaN·inf,
    min > max) ValueError 다 (주행·분석 전에 멈추게)."""
    try:
        boxes = [tuple(float(v) for v in p["box"]) for p in passages or ()]
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(f"narrow_passages 는 box: [xmin, ymin, xmax, ymax] 를 가진 항목 목록이어야 한다: {passages}") from e
    if any(len(b) != 4 or not np.isfinite(b).all() or b[0] > b[2] or b[1] > b[3] for b in boxes):
        raise ValueError(f"narrow_passages 의 box 는 [xmin, ymin, xmax, ymax] 여야 한다: {boxes}")
    return boxes


def narrow_keys(c, boxes, prefix="loc_narrow"):
    """compare 결과 중 정답 위치가 상자 (passage_boxes) 하나라도 안 (경계 포함) 이고 움직이는 (정지 아님) 표본의 횡 오차
    키 (가장 좁은 통로 측위 기준의 자료). 표본이 없으면 값은 None 이다."""
    inside = np.zeros(len(c["t"]), bool)
    for x0, y0, x1, y1 in boxes:
        inside |= (c["truth_x"] >= x0) & (c["truth_x"] <= x1) & (c["truth_y"] >= y0) & (c["truth_y"] <= y1)
    lat = np.abs(c["lat"][inside & (c["phase"] != STILL)])
    n = len(lat)
    q = lambda p: float(np.percentile(lat, p)) if n else None
    return {f"{prefix}_samples": n, f"{prefix}_lateral_error_max_m": float(lat.max()) if n else None,
            f"{prefix}_lateral_error_p95_m": q(95), f"{prefix}_lateral_error_p99_m": q(99)}


def stop_window(truth, t_from, t_until, hold=1.0):
    """t_from 뒤 정답이 hold 초 이어서 정지인 첫 창 (t0, t0 + hold). t_until 안에 끝나지 않으면 None
    (도착 뒤 계속 기어가면 다음 구간 출발·정차까지 넘어가지 않게 자른다)."""
    sel = (truth.t >= t_from) & (truth.t <= t_until)
    t0 = None
    for t, s in zip(truth.t[sel], truth.still()[sel]):
        if not s:
            t0 = None
        elif t0 is None:
            t0 = t
        elif t - t0 >= hold:
            return float(t0), float(t0 + hold)
    return None


def mean_pose(t, x, y, yaw, window):
    sel = (t >= window[0]) & (t <= window[1])
    if not sel.any():
        return None
    return float(np.mean(x[sel])), float(np.mean(y[sel])), float(np.arctan2(np.mean(np.sin(yaw[sel])), np.mean(np.cos(yaw[sel]))))


def stop_decomposition(truth, est, goal, window):
    """정지 창 평균으로 e_total·e_ctrl·e_loc (goal 좌표계 종·횡 m, yaw deg) 를 낸다. goal 은 (x, y, yaw rad)."""
    tp = mean_pose(truth.t, truth.x, truth.y, wrap(truth.yaw), window)
    e = np.asarray(est, float).reshape(-1, np.shape(est)[-1] if np.ndim(est) == 2 else 4)
    bp = mean_pose(e[:, 0], e[:, 1], e[:, 2], e[:, 3], window)
    if tp is None or bp is None:
        return None
    gx, gy, gyaw = goal
    total = body_errors(gx, gy, gyaw, *tp)
    ctrl = body_errors(gx, gy, gyaw, *bp)
    out = {"window": [float(window[0]), float(window[1])], "truth": list(tp), "belief": list(bp)}
    for name, (lon, lat, dyaw) in (("e_total", total), ("e_ctrl", ctrl),
                                   ("e_loc", (total[0] - ctrl[0], total[1] - ctrl[1], wrap(total[2] - ctrl[2])))):
        out[name] = [float(lon), float(lat), float(np.degrees(dyaw))]
    return out


def match_times(t, keys_ns, tol=1e-6):
    """시각 배열 t [s] 에서 각 ns 키와 tol 안에서 같은 표본의 인덱스 (없으면 −1).
    float 초를 ns 로 되돌려 맞추면 epoch 시각에서 어긋나므로 초 단위에서 가장 가까운 표본을 찾는다."""
    t = np.asarray(t, float)
    q = np.array([k // 10 ** 9 + (k % 10 ** 9) * 1e-9 for k in keys_ns], float)
    if not len(t) or not len(q):
        return np.full(len(q), -1)
    order = np.argsort(t, kind="stable")
    ts = t[order]
    j = np.searchsorted(ts, q)
    lo, hi = np.clip(j - 1, 0, len(ts) - 1), np.clip(j, 0, len(ts) - 1)
    pick = np.where(np.abs(ts[lo] - q) <= np.abs(ts[hi] - q), lo, hi)
    return np.where(np.abs(ts[pick] - q) <= tol, order[pick], -1)


def ndt_stats(dbg, ranges, max_iterations=30, period=0.1, input_end=None):
    """NDT 스캔 기록 (stamp ns → {nvtl, tp, exe_ms, itr_dist, iter, pose}) 중 ranges [(t0, t1)] 안 스캔의 지표.
    max_iterations 30 은 ndt_scan_matcher.param.yaml 값이다 (닿으면 WARN).
    스캔이 없으면 빈 dict (정답 모드). pose 는 수렴했을 때만 나온다.
    정합까지 간 스캔만 디버그 토픽을 내므로, 일찍 반환한 스캔 (점 부족·보간 실패·비활성 등) 을 따로 센다 (ndt_missing_scans).
    LiDAR 는 정확히 period 마다 찍히므로 (Isaac 100.000 ms), 관측한 스캔의 위상으로 [t0, t1] 안에 있어야 할 스캔 격자를 세고
    관측 수를 뺀다 (이웃 사이·구간 앞뒤 공백을 모두 센다. 경계를 간격으로 세면 위상에 따라 ±1 틀린다).
    input_end (NDT 입력 점군의 마지막 stamp) 를 주면 그 뒤 격자는 세지 않는다. 재생 입력 bag 이 끝나 NDT 에 들어오지 않은
    스캔을 누락으로 세지 않기 위해서다 (2026-10-22 사용자 결정, r1_gt1 끝 [174.1, 174.2]).
    정합 스캔이 하나도 없는 구간은 길이 / period 로 센다. 연속 미수렴 수는 구간마다 새로 센다.
    구간은 있는데 정합 스캔이 하나도 없으면 ndt_scans 0 과 ndt_missing_scans 만 낸다."""
    rows, worst, missing = [], 0, 0
    tol = 1e-4  # [s] 경계에 걸린 스캔을 고를 때와 격자를 셀 때 같은 허용 오차를 쓴다 (stamp 의 float 반올림)
    for a, b in ranges:
        keys = sorted(k for k, r in dbg.items() if "iter" in r and a - tol <= k * 1e-9 <= b + tol)
        run = 0
        for k in keys:
            run = 0 if dbg[k].get("pose") else run + 1
            worst = max(worst, run)
        end = b if input_end is None else min(b, input_end)
        if keys:
            t = keys[0] * 1e-9
            grid = int(np.floor((end + tol - t) / period)) - int(np.ceil((a - tol - t) / period)) + 1  # [a, end] 안 격자점 수
            missing += max(0, grid - len(keys))
        else:
            missing += max(0, int(np.floor((end - a + tol) / period)))
        rows += [dbg[k] for k in keys]
    if not rows:
        return {"ndt_scans": 0, "ndt_missing_scans": missing} if ranges else {}
    col = lambda name: np.array([r[name] for r in rows if name in r], float)
    f = lambda a, fn: float(fn(a)) if len(a) else None
    nvtl, tp, it, exe, itr = col("nvtl"), col("tp"), col("iter"), col("exe_ms"), col("itr_dist")
    return {"ndt_scans": len(rows), "ndt_missing_scans": missing,
            "ndt_converged_ratio": sum(1 for r in rows if r.get("pose")) / len(rows),
            "ndt_consecutive_unconverged_max": worst,
            "ndt_nvtl_min": f(nvtl, np.min), "ndt_nvtl_p1": f(nvtl, lambda v: np.percentile(v, 1)), "ndt_nvtl_mean": f(nvtl, np.mean),
            "ndt_tp_min": f(tp, np.min), "ndt_iteration_max": f(it, np.max), "ndt_iteration_mean": f(it, np.mean),
            "ndt_iteration_at_max_count": int((it >= max_iterations).sum()),
            "ndt_exe_time_ms_max": f(exe, np.max), "ndt_exe_time_ms_p99": f(exe, lambda v: np.percentile(v, 99)),
            "ndt_initial_to_result_distance_max_m": f(itr, np.max)}
