# site_pursuit 의 경로 투영·순수 추종·운동학 모의를 직선과 둥근 사각형 고리 (반시계, 바깥 차선 반경) 로 확인하는 시험 (Kit 없음, 직접 실행)
# 실행: CUDA_VISIBLE_DEVICES="" ~/Jazzy/Isaac/IsaacSim_6.1.0/python.sh sitegen/tests/test_site_pursuit.py
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "autoware_isaac_interface"))
import site_pursuit as sp  # noqa: E402
from autoware_isaac_interface.make_lanelet_map import Loop  # noqa: E402


def loop_route(step=0.05):
    """115 × 72 m 둥근 사각형 (반시계, 반경 13.75 = 도로 R 12 + 차선 1.75) 을 한 바퀴 돌고 출발점으로 닫힌 점열."""
    lp = Loop([[0.0, 0.0, 13.75], [115.0, 0.0, 13.75], [115.0, 72.0, 13.75], [0.0, 72.0, 13.75]], 1.5)
    xy = [lp.at(s)[:2] for s in np.arange(0.0, lp.length, step)] + [lp.at(0.0)[:2]]
    return np.array(xy), lp.length


def test_project_window():
    xy, length = loop_route()
    path = sp.Path(xy)
    s, e = path.project(xy[0], 0.0)
    assert s < 0.1 and abs(e) < 1e-6, (s, e)  # 출발점에서 끝 (s ≈ length) 으로 뛰지 않는다
    s, e = path.project(xy[-1] + np.array([0.0, 0.0]), path.length - 0.5)
    assert abs(s - path.length) < 0.1, (s, path.length)
    p = path.at(10.0)
    h = path.heading(10.0)
    s, e = path.project(p + 0.3 * np.array([-math.sin(h), math.cos(h)]), 9.0)
    assert abs(s - 10.0) < 0.05 and abs(e - 0.3) < 1e-3, (s, e)  # 왼쪽 + 부호


def test_straight():
    xy = np.column_stack([np.arange(0.0, 20.0, 0.05), np.zeros(400)])
    res = sp.simulate(sp.Path(xy), (0.0, 0.0, 0.0))
    assert res["done"], "직선 끝에 닿지 못했다"
    end = np.hypot(res["x"][-1] - xy[-1, 0], res["y"][-1] - xy[-1, 1])
    assert end < 0.05 and np.max(np.abs(res["e"])) < 1e-3, (end, np.max(np.abs(res["e"])))


def test_offset_start():
    xy = np.column_stack([np.arange(0.0, 30.0, 0.05), np.zeros(600)])
    res = sp.simulate(sp.Path(xy), (0.0, 0.3, 0.0))
    late = np.abs(res["e"][res["s"] > 12.0])
    assert res["done"] and late.max() < 0.02, late.max()


def loop_errors(lookahead):
    xy, length = loop_route()
    path = sp.Path(xy)
    start = (*xy[0], path.heading(0.0))
    res = sp.simulate(path, start, lookahead=lookahead)
    e = np.abs(res["e"][res["t"] > 2.0])
    return res, path, float(np.percentile(e, 95)), float(e.max())


def test_loop():
    res, path, p95, emax = loop_errors(2.0)
    print(f"  고리 {path.length:.1f} m, Ld 2.0: 횡오차 p95 {p95:.3f} m, 최대 {emax:.3f} m, sim {res['t'][-1]:.0f} s")
    assert res["done"] and res["s"][-1] >= 0.99 * path.length, (res["done"], res["s"][-1])
    assert p95 <= 0.10 and emax <= 0.25, (p95, emax)


if __name__ == "__main__":
    test_project_window()
    test_straight()
    test_offset_start()
    test_loop()
    print("test_site_pursuit: 4개 통과")
