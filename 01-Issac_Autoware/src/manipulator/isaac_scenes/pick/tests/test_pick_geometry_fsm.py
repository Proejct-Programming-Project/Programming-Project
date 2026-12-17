# Kit 없이 배치 기하 (학습 좌표 변환, 모서리 틈, 분포 판정, 큐브 배치, 경로·탁자 교차) 와 집기 상태기계를 확인하는 시험 (직접 실행)
# 실행: python3 tests/test_pick_geometry_fsm.py
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import pick_geometry as pg  # noqa: E402
from pick_fsm import FsmCfg, PickFsm  # noqa: E402

G2 = (8.05, 5.13, math.radians(90.0))
TABLE = pg.Table(center=(8.05, 6.16), yaw_deg=90.0)


def test_train_env_maps_nominal_stop_to_g2():
    # 학습 명목 정차 (env 원점, 정면, 틈 0.05) 가 G2 가 되고, 학습 탁자 중심이 이 탁자 중심이 된다
    x, y, yaw = TABLE.from_train_env(0.0, 0.0, 0.0)
    assert np.allclose([x, y, yaw], G2, atol=1e-9)
    assert np.allclose(TABLE.from_train_env(1.03, 0.0, 0.0)[:2], TABLE.c)


def test_gap_matches_training_corner_definition():
    # 학습 정의: base_x = 앞변 − 틈 − (0.48 cos|ψ| + 0.3965 sin|ψ|). 여러 ψ·틈에서 역으로 같은 틈이 나온다
    for psi in (-30.0, -10.0, 0.0, 12.0, 30.0):
        for gap in (0.0, 0.03, 0.1):
            pose = pg.stop_pose_for(TABLE, gap, lateral=0.05, heading_deg=psi)
            rel = pg.stop_relation(TABLE, *pose)
            assert abs(rel["gap"] - gap) < 1e-9 and abs(math.degrees(rel["heading"]) - psi) < 1e-9
    assert np.allclose(pg.stop_pose_for(TABLE, 0.05), G2, atol=1e-9)


def test_distribution_check_and_cube_sampling():
    g = np.random.default_rng(0)
    for _ in range(200):
        xy, yaw = pg.sample_cube(g, TABLE, G2)
        ok, info = pg.in_train_distribution(TABLE, G2, xy)
        assert ok, info
        assert 0.45 - 1e-9 <= info["radius"] <= 0.55 + 1e-9 and abs(math.degrees(info["bearing"])) <= 15 + 1e-9
        assert abs(math.degrees(yaw)) <= 45
    # 틈 0.12 는 학습 범위 밖, 방향 35° 도 밖
    ok, info = pg.in_train_distribution(TABLE, pg.stop_pose_for(TABLE, 0.12), (8.05, 5.93))
    assert not ok and not info["checks"]["gap"]
    ok, info = pg.in_train_distribution(TABLE, pg.stop_pose_for(TABLE, 0.05, heading_deg=35), (8.05, 5.93))
    assert not ok and not info["checks"]["heading"]


def test_path_table_intersection():
    approach = [(8.05, y, math.radians(90)) for y in np.linspace(1.0, 5.13, 30)]
    assert pg.path_hits_table(TABLE, approach) is None
    over = approach + [(8.05, 5.30, math.radians(90))]  # 앞끝이 앞변 (5.66) 을 넘는다 (5.30 + 0.48)
    assert pg.path_hits_table(TABLE, over) == len(over) - 1
    turn = [(8.05, 5.13, math.radians(90 + 30))]  # 탁자 앞에서 30° 돌면 모서리가 탁자를 친다
    assert pg.path_hits_table(TABLE, turn) == 0


def test_footprint_table_distance():
    # 정면 정차 틈 g 면 외형–탁자 거리도 g, 앞으로 0.1 더 가면 0.05 겹침, 30° 돌면 모서리 기준 틈
    for g in (0.0, 0.03, 0.05, 0.2):
        assert abs(pg.footprint_table_distance(TABLE, *pg.stop_pose_for(TABLE, g)) - g) < 1e-9
    x, y, yaw = pg.stop_pose_for(TABLE, 0.05)
    assert abs(pg.footprint_table_distance(TABLE, x, y + 0.1, yaw) + 0.05) < 1e-9
    assert abs(pg.footprint_table_distance(TABLE, *pg.stop_pose_for(TABLE, 0.04, heading_deg=30)) - 0.04) < 1e-9
    # 탁자 옆 모서리 대각선 방향 (옆변 x 8.85 밖 0.3, 앞변 y 5.66 밖 0.4 에 외형 꼭짓점이 오도록)
    assert abs(pg.footprint_table_distance(TABLE, 8.85 + 0.3 + 0.3965, 5.66 - 0.4 - 0.48, math.radians(90)) - 0.5) < 1e-9


def test_table_distances():
    # 탁자 좌표 (안쪽 +x = world +y). 앞변 world y 5.66, 윗면 0.72
    above = np.array([[8.05, 6.0, 0.80]])
    assert abs(pg.points_table_distance(TABLE, above) - 0.08) < 1e-9
    front = np.array([[8.05, 5.60, 0.30], [8.05, 5.50, 0.30]])
    assert abs(pg.points_table_distance(TABLE, front) - 0.06) < 1e-9
    inside = np.array([[8.05, 5.70, 0.70]])  # 앞변에서 0.04 들어가고 윗면에서 0.02 아래 → 침투 0.02
    assert abs(pg.points_table_distance(TABLE, inside) + 0.02) < 1e-9
    corner = np.array([[8.05 + 0.8 + 0.03, 5.66 - 0.04, 0.76]])  # 옆변 밖 0.03, 앞변 밖 0.04, 윗면 위 0.04
    assert abs(pg.points_table_distance(TABLE, corner) - math.sqrt(0.03**2 + 0.04**2 + 0.04**2)) < 1e-9
    # AABB 는 점 두 개가 만든 상자. 꼭짓점은 모두 밖이어도 상자가 앞변을 걸치면 겹침이다
    straddle = np.array([[8.05, 5.60, 0.70], [8.10, 5.70, 0.80]])  # 앞변 밖·윗면 아래 0.06, 윗면 위 0.08
    assert pg.points_table_distance(TABLE, straddle) > 0 and pg.aabb_table_distance(TABLE, straddle) < 0
    assert abs(pg.aabb_table_distance(TABLE, front) - 0.06) < 1e-9


def run_fsm(fsm, n, **inputs):
    out = None
    for _ in range(n):
        fsm.t += 1 / 60
        out = fsm.update(fsm.t, **inputs)
    return out


def test_fsm_happy_path_and_failures():
    f = PickFsm(FsmCfg())
    f.t = 0.0
    assert f.start(0.0) and not f.start(0.0)  # STOWED 에서만
    out = run_fsm(f, 5, detected=False)  # 접은 자세에서 검출을 기다린다
    assert f.state == "DETECT" and out["arm"] == "stow"
    out = run_fsm(f, 1, detected=True)
    assert f.state == "UNFOLD" and out == {"arm": "unfold", "frac": 0.0}
    out = run_fsm(f, 60)
    assert f.state == "UNFOLD" and out["arm"] == "unfold" and 0.49 < out["frac"] < 0.51
    run_fsm(f, 61)
    assert f.state == "SETTLE"
    out = run_fsm(f, 1, qd_max=0.5)
    assert f.state == "SETTLE" and out["arm"] == "ready"
    run_fsm(f, 1, qd_max=0.0)
    assert f.state == "POLICY"
    run_fsm(f, 9, success_now=True)
    assert f.state == "POLICY"
    out = run_fsm(f, 1, success_now=True)
    assert f.state == "HOLD" and out["arm"] == "policy"  # HOLD 도 정책을 계속 돌린다
    out = run_fsm(f, 121, lifted=True)
    assert f.state == "DONE" and f.result == {"success": True, "held": True, "reason": "들어서 유지"} and out["arm"] == "policy"
    # 되접기. DONE 에서만, 놓기 0.5 s → 물리기 1 s → 접기 2 s + 0.5 s → STOWED, 결과는 남고 다시 시작하면 지워진다
    assert not PickFsm(FsmCfg()).request_stow(0.0) and f.request_stow(f.t)
    assert run_fsm(f, 29)["arm"] == "release"
    run_fsm(f, 2)
    assert f.state == "RETRACT"
    out = run_fsm(f, 30)
    assert out["arm"] == "retract" and 0.45 < out["frac"] < 0.55
    run_fsm(f, 31)
    assert f.state == "FOLD"
    out = run_fsm(f, 60)
    assert out["arm"] == "fold" and 0.45 < out["frac"] < 0.55
    out = run_fsm(f, 70)
    assert f.state == "FOLD" and out["frac"] == 1.0
    out = run_fsm(f, 25)
    assert f.state == "STOWED" and out["arm"] == "stow" and f.result["held"]
    assert f.start(f.t) and f.result is None and f.state == "DETECT"
    # 검출 실패 (접은 자세 2 s)
    f = PickFsm(FsmCfg())
    f.t = 0.0
    f.start(0.0)
    run_fsm(f, 130, detected=False)
    assert f.state == "DONE" and f.result["reason"] == "물체를 검출하지 못함"
    # 이미 준비 자세 (skip_unfold). 검출 뒤 바로 SETTLE, 기다리는 동안 준비 자세 유지
    f = PickFsm(FsmCfg())
    f.t = 0.0
    f.start(0.0, skip_unfold=True)
    assert run_fsm(f, 1, detected=False)["arm"] == "ready"
    run_fsm(f, 1, detected=True)
    assert f.state == "SETTLE"
    # 정책 시간 끝 (성공 한 번만 지나침)
    run_fsm(f, 1, qd_max=0.0)
    assert f.state == "POLICY"
    run_fsm(f, 3, success_now=True)
    out = run_fsm(f, 400, success_now=False)
    assert f.result["success"] and not f.result["held"] and out["arm"] == "ready"
    # 유지 중 떨어뜨림
    f = PickFsm(FsmCfg())
    f.t = 0.0
    f.start(0.0, skip_unfold=True)
    run_fsm(f, 2, qd_max=0.0, detected=True)
    run_fsm(f, 10, success_now=True)
    out = run_fsm(f, 5, lifted=False)
    assert f.result == {"success": True, "held": False, "reason": "유지 중 떨어뜨림"} and out["arm"] == "ready"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
