# tools/drive_plots.py (주행 추종 성능 그림) 의 범주 분류·구간 창 시간 합·숫자·그림 출력을 합성 drive 폴더로 검사한다
import csv
import json
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import drive_plots as P  # noqa: E402

HZ = 60.0
COLS = ["t", "x", "y", "yaw", "vx", "vy", "wz", "leg", "z", "map_lat_m", "map_head_deg", "clearance_m"]


def profile():
    """구간 둘의 (t, v, wz, leg). 구간 0: 0–1 s 정지 (engage 전), 1–3 s 제자리 회전 0.5 rad/s, 3–4 s 가속 0→0.8,
    4–10 s 0.83 순항, 10–11 s 감속, 11–13 s 정지 (ARRIVED 12). 구간 1 (20 s 부터): 21 s engage, 21–25 s 곡선 (0.5 m/s, 0.3 rad/s),
    25–26 s 정지 (ARRIVED 25.5)."""
    rows = []
    for t in np.arange(0, 13, 1 / HZ):
        if t < 1 or t >= 11:
            v, w = 0.0, 0.0
        elif t < 3:
            v, w = 0.0, 0.5
        elif t < 4:
            v, w = 0.8 * (t - 3), 0.0
        elif t < 10:
            v, w = 0.83, 0.0
        else:
            v, w = 0.83 * (11 - t), 0.0
        rows.append((t, v, w, 0))
    for t in np.arange(20, 26, 1 / HZ):
        rows.append((t, 0.5 if 21 <= t < 25 else 0.0, 0.3 if 21 <= t < 25 else 0.0, 1))
    return rows


def make_drive(d, plan=True, cmd=False, lat=0.01):
    os.makedirs(d)
    x = y = yaw = 0.0
    traj = []
    prev = None
    for t, v, w, leg in profile():
        if prev is not None and leg == prev[1]:
            dt = t - prev[0]
            x, y, yaw = x + v * math.cos(yaw) * dt, y + v * math.sin(yaw) * dt, yaw + w * dt
        prev = (t, leg)
        traj.append([t, x, y, yaw, v, 0.0, w, leg, 0.0, "", "", "1.0"] + ([lat, 0.5] if plan else []))
    with open(os.path.join(d, "trajectory.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLS + (["plan_lat_m", "plan_head_deg"] if plan else []))
        w.writerows(traj)
    with open(os.path.join(d, "legs.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "goal", "arrived", "failed", "final_distance_m", "final_heading_error_deg"])
        w.writerows([["G1", "5 0 0", True, "", 0.04, 1.0], ["G2", "6 1 90", True, "", 0.03, -3.0]])
    with open(os.path.join(d, "events.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_sim", "wall_s", "leg", "source", "detail"])
        w.writerows([["", 0.1, -1, "route", "UNSET"], [1.0, 1, 0, "operation_mode", "AUTONOMOUS autoware_control=True transition=True"],
                     [1.05, 1, 0, "operation_mode", "AUTONOMOUS autoware_control=True transition=False"],
                     [12.0, 2, 0, "route", "ARRIVED"], [21.0, 3, 1, "operation_mode", "AUTONOMOUS autoware_control=True transition=True"],
                     [25.5, 4, 1, "route", "ARRIVED"]])
    with open(os.path.join(d, "summary.json"), "w") as f:
        json.dump({"plan_lateral_error_p95_m": lat, "plan_lateral_error_max_m": lat} if plan else {}, f)
    if plan:
        with open(os.path.join(d, "plan.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["leg", "name", "t", "x", "y", "yaw", "is_back"])
            w.writerows([[0, "G1", 0.5, 0, 0, 0, 0], [0, "G1", 0.5, 5, 0, 0, 0], [1, "G2", 20.5, 5, 0, 0, 0], [1, "G2", 20.5, 6, 1, 1.57, 0]])
    if cmd:  # 명령 = 실측 (추종 오차 0)
        with open(os.path.join(d, "cmd.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t", "source", "nav2_vx", "nav2_wz", "cmd_vx", "cmd_wz", "ref_v"])
            w.writerows([[t, "nav2", v, wz, v, wz, v] for t, v, wz, _ in profile()[::3]])
    return d


def test_classify_categories():
    v = np.array([0.83, 0.80, 0.5, 0.5, 0.0, 0.0, 0.03, 0.83])
    wz = np.array([0.0, 0.0, 0.0, 0.3, 0.5, 0.0, 0.04, 0.2])
    # 순항, 순항 (0.95 × 0.83 = 0.7885 이상), 가감속, 곡선, 제자리 회전, 멈춤, 멈춤 (느리고 덜 돎), 곡선 (상한 속도로 도는 원호)
    assert P.classify(v, wz, 0.83).tolist() == [0, 0, 2, 1, 3, 4, 4, 1]


def test_windows_and_shares_sum(tmp_path):
    r = P.load(make_drive(str(tmp_path / "a")))
    assert [(k, a, b) for k, a, b in r["windows"]] == [(0, 1.0, 12.0), (1, 21.0, 25.5)]
    n = P.run_numbers(r, P.CAPS)
    # 창마다 (마지막 − 첫 표본) 의 합: 표본은 1/60 s 격자라 창 끝과 한 칸 안으로 맞는다
    assert n["time_s"] == pytest.approx(11.0 + 4.5, abs=2 / HZ)
    assert sum(n["shares_s"].values()) == pytest.approx(n["time_s"], abs=1e-9)
    s = n["shares_s"]
    assert s["제자리 회전"] == pytest.approx(2.0, abs=2 / HZ)
    assert s["곡선 주행"] == pytest.approx(4.0, abs=2 / HZ)
    assert s["순항"] > 6.0 and s["가감속·저속 직진"] > 1.0
    assert n["leg_time_s"] == [pytest.approx(11.0), pytest.approx(4.5)]
    assert n["plan_lat_m"]["p95"] == pytest.approx(0.01) and n["plan_lat_vs_summary_diff_m"] == pytest.approx(0.0, abs=1e-12)
    assert n["arrival_within"] == 1  # G1 (0.04 m·1.0°) 은 안, G2 (헤딩 3.0°) 는 기준 2.5° 밖
    assert n["v_max"] == pytest.approx(0.83)


def test_main_groups_old_format_and_cmd(tmp_path):
    a = make_drive(str(tmp_path / "a"))
    b1 = make_drive(str(tmp_path / "b1"), cmd=True)
    b2 = make_drive(str(tmp_path / "b2"), cmd=True, lat=0.02)
    c = make_drive(str(tmp_path / "c"), plan=False)  # 옛 12열 (계획 열·plan.csv 없음)
    out = str(tmp_path / "out")
    nums = P.main(["--out", out, "--run", "A", a, "--run", "B", b1, "--run", "B", b2, "--run", "C 옛", c,
                   "--caps", "B", "1.1", "0.66", "0.93"])
    assert nums["B"]["caps"] == {"v": 1.1, "wz_inplace": 0.66, "wz_drive": 0.93}
    assert nums["B"]["pooled"]["runs"] == 2 and nums["B"]["pooled"]["plan_lat_m"]["max"] == pytest.approx(0.02)
    assert nums["B"]["runs"][0]["speed_err_vs_cmd_mps"]["max"] == pytest.approx(0.0, abs=1e-9)
    assert set(nums["B"]["runs"][0]["cmd_sources"]) == {"nav2"}
    assert nums["C 옛"]["runs"][0]["plan_lat_m"] is None and "speed_err_vs_cmd_mps" not in nums["C 옛"]["runs"][0]
    for g, figs in (("A", 7), ("B", 7), ("C_옛", 6)):  # 옛 형식은 F4 (계획 대비 오차) 가 없다
        assert len([f for f in os.listdir(os.path.join(out, g)) if f.endswith(".png")]) == figs
    for f in ("compare_time_shares.png", "compare_plan_errors.png", "compare_legs.png", "compare_speed.png", "numbers.json"):
        assert os.path.exists(os.path.join(out, f))
    assert json.load(open(os.path.join(out, "numbers.json")))["A"]["runs"][0]["legs_arrived"] == 2
