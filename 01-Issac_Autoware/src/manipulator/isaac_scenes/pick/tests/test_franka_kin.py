# franka_kin (Panda FK·IK·경로 검사) 시험. Franka 문서 기준값, 수치 야코비안, IK 왕복 (판정 기준 1 mm·0.5°), 외형·탁자 여유
# 실행: python3 tests/test_franka_kin.py (pick 폴더에서)
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import franka_kin as fk  # noqa: E402
import pick_policy as pp  # noqa: E402

STOW = np.array([0.0, -1.65, 0.0, -2.75, 0.0, 0.10, 0.785])  # scene_base.ARM_STOW


def test_fk_reference():
    fr = fk.chain(np.zeros(7))
    flange = fr[7]
    assert np.allclose(flange[:3, 3], [0.088, 0.0, 0.926], atol=1e-9), flange[:3, 3]  # Franka 문서: 영 자세 flange
    assert np.allclose(flange[:3, 2], [0.0, 0.0, -1.0], atol=1e-9)  # flange z 는 아래
    T = fk.tcp(np.zeros(7))
    assert np.allclose(T[:3, 3], [0.088, 0.0, 0.926 - fk.TCP_D], atol=1e-9)
    ready = fk.tcp(np.array(pp.READY_ARM))
    assert np.allclose(ready[:3, 3] + fk.LINK0, [0.600, 0.0, 0.900], atol=2e-3), ready[:3, 3] + fk.LINK0  # 준비 자세 손끝은 탁자 위
    assert ready[2, 2] < -0.999  # 손이 아래를 본다


def test_jacobian_numeric():
    rng = np.random.default_rng(0)
    for _ in range(5):
        q = rng.uniform(fk.Q_LO + 0.2, fk.Q_HI - 0.2)
        J = fk.jacobian(q)
        T0 = fk.tcp(q)
        for i in range(7):
            dq = np.zeros(7)
            dq[i] = 1e-6
            T1 = fk.tcp(q + dq)
            assert np.allclose((T1[:3, 3] - T0[:3, 3]) / 1e-6, J[:3, i], atol=1e-5)
            dR = T1[:3, :3] @ T0[:3, :3].T
            w = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]]) / 2 / 1e-6
            assert np.allclose(w, J[3:, i], atol=1e-5)


def test_ik_round_trip():
    rng = np.random.default_rng(1)
    worst_p = worst_a = 0.0
    for k in range(40):
        q_true = np.clip(np.array(pp.READY_ARM) + rng.uniform(-0.5, 0.5, 7), fk.Q_LO, fk.Q_HI)
        T = fk.tcp(q_true)
        q, ok, pe, ae = fk.ik(T[:3, 3], pp.READY_ARM, z_des=T[:3, 2])
        assert ok, (k, pe, ae)
        worst_p, worst_a = max(worst_p, pe), max(worst_a, ae)
        assert np.all(q >= fk.Q_LO - 1e-12) and np.all(q <= fk.Q_HI + 1e-12)
    assert worst_p <= 1e-3 and math.degrees(worst_a) <= 0.5, (worst_p, math.degrees(worst_a))  # 판정 기준 (N3)
    print(f"  IK 왕복 40회 최대 위치 {worst_p * 1000:.4f} mm, 각 {math.degrees(worst_a):.4f}°")


def test_place_target():
    """놓기 목표 (link0 앞 0.50 m, 탁자 위 큐브 밑면 1.5 cm) 와 그 위 0.10 m 를 손이 아래인 채로 푼다."""
    for dz in (0.0, 0.10):
        p = np.array([0.50, 0.0, 0.72 + fk.CUBE_HALF + 0.015 + dz - fk.LINK0[2]])
        q, ok, pe, ae = fk.ik(p, pp.READY_ARM)
        assert ok and pe < 1e-3 and fk.tcp(q)[2, 2] < -0.9999, (dz, pe, ae)


def test_footprint_and_path():
    assert fk.footprint_margin(STOW) > 0.0  # 접은 자세는 외형 안 (scene_base arm_report 실측과 같음)
    assert fk.footprint_margin(np.array(pp.READY_ARM)) < 0.0  # 준비 자세는 탁자 쪽으로 나간다
    table = (0.53, 1.13, -0.4, 0.4, 0.72)  # 도킹 틈 0.05 m 앞 탁자 (base_link)
    # 준비 자세에서 탁자 쪽으로 손끝을 큐브 밑면이 윗면 아래로 내려가게 → cube_table 음수
    p_low = fk.tcp(np.array(pp.READY_ARM))[:3, 3].copy()
    p_low[2] = 0.70 - fk.LINK0[2]
    q_low, ok, _, _ = fk.ik(p_low, pp.READY_ARM)
    assert ok
    m = fk.path_check(fk.interp(pp.READY_ARM, q_low), cube_off=(0.0, 0.0, 0.0), table=table)
    assert m["cube_table"] < 0.0 and m["links_table"] < 0.0, m
    m = fk.path_check([np.array(pp.READY_ARM)], cube_off=(0.0, 0.0, 0.0), table=table)
    assert m["cube_table"] > 0.1, m  # 준비 자세 손끝 z 0.90 → 큐브 밑면 0.876, 윗면 위 0.156
    tight = fk.path_check([np.array(pp.READY_ARM)], table=table)["links_table"]
    loose = fk.path_check([np.array(pp.READY_ARM)], table=table, tcp_r=0.012)["links_table"]
    assert math.isclose(loose - tight, fk.FINGER_R - 0.012, abs_tol=1e-9), (tight, loose)  # 손끝이 가장 낮은 점이면 반경 차만큼


CARRY = np.array([0.0, -1.12, 0.0, -1.84, 0.0, 0.80, 0.741])  # deliver_pharmacy.yaml carry_q


def _rot(axis, a):
    c, s = math.cos(a), math.sin(a)
    if axis == "z":
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def test_ik_custom_limits():
    lo, hi = fk.joint_limits(0.05)
    assert np.all(lo >= fk.Q_LO) and np.all(hi <= fk.Q_HI) and math.isclose(lo[3], -3.0 + 0.05, abs_tol=1e-3)
    assert math.isclose(hi[5], 3.0 - 0.05, abs_tol=1e-3) and math.isclose(hi[0], 2.8973 - 0.05, abs_tol=1e-9)
    p = np.array([0.0, 0.28, 0.33]) - fk.LINK0  # 옆 줄 바구니 자리 (link0 기준)
    q, ok, pe, ae = fk.ik(p, CARRY + np.array([2.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), lo=lo, hi=hi)
    assert np.all(q >= lo - 1e-12) and np.all(q <= hi + 1e-12), q
    if ok:
        assert pe < 1e-3


def test_set_closing_yaw_exact():
    p = np.array([0.10, 0.28, 0.40]) - fk.LINK0
    q, ok, _, _ = fk.ik(p, CARRY + np.array([1.8, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0]))
    assert ok
    T0 = fk.tcp(q)
    for yaw in (math.pi / 2, math.pi / 2 + 0.3, -0.2):
        q2 = fk.set_closing_yaw(q, yaw)
        assert q2 is not None and np.allclose(q2[:6], q[:6], atol=0.0)
        T2 = fk.tcp(q2)
        assert np.linalg.norm(T2[:3, 3] - T0[:3, 3]) < 1e-12 and np.linalg.norm(T2[:3, 2] - T0[:3, 2]) < 1e-12
        d = (fk.closing_yaw(q2) - yaw + math.pi / 2) % math.pi - math.pi / 2
        assert abs(d) < 1e-9, (yaw, fk.closing_yaw(q2))
    lo, hi = fk.Q_LO.copy(), fk.Q_HI.copy()
    lo[6] = hi[6] = q[6] + 0.5  # q7 이 한 점뿐이고 그 자리는 맞지 않는다
    assert fk.set_closing_yaw(q, fk.closing_yaw(q) + 0.2, lo, hi) is None


def test_capsules_see_thin_pole():
    q = CARRY.copy()
    fr = fk.chain(q)
    mid = (fr[3][:3, 3] + fr[4][:3, 3]) / 2 + fk.LINK0  # 팔뚝 가운데 (관절 원점에서 먼 곳)
    pole = (mid, np.eye(3), np.array([0.02, 0.02, 0.05]))  # 지름 4 cm 기둥 토막이 팔뚝을 가로지른다
    pts, rad, seg = fk.capsule_points(q)
    assert (fk.point_box_dist(pts, *pole) - rad).min() < 0.0  # 캡슐은 닿는다고 본다
    p, r = fk.body_points(q)
    assert (fk.point_box_dist(p, *pole) - r).min() > 0.0  # 관절 원점 구는 놓친다
    assert len(pts) == 9 * fk.CAPSULE_N and set(seg.tolist()) == set(range(9)) and np.isclose(rad[seg == 7], fk.HAND_R).all()


def _dense_box_points(c, R, h, step):
    g = [np.arange(-hi, hi + 1e-12, step) for hi in h]
    X, Y, Z = np.meshgrid(*g, indexing="ij")
    L = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    return c + L @ R.T


def test_box_dist_vs_dense():
    rng = np.random.default_rng(3)
    for k in range(25):
        A = (rng.uniform(-0.1, 0.1, 3), _rot("z", rng.uniform(-3, 3)) @ _rot("x", rng.uniform(-0.6, 0.6)), rng.uniform(0.01, 0.04, 3))
        B = (rng.uniform(-0.1, 0.1, 3) + np.array([0.12, 0.0, 0.0]), _rot("z", rng.uniform(-3, 3)), rng.uniform(0.01, 0.04, 3))
        d = fk.box_box_dist(A, B)
        Pa, Pb = _dense_box_points(*A, 0.002), _dense_box_points(*B, 0.002)
        if d >= 0.0:
            brute = min(fk.point_box_dist(Pa, *B).clip(0).min(), fk.point_box_dist(Pb, *A).clip(0).min())
            assert d <= brute + 1e-9 and brute - d <= 0.002 * math.sqrt(3), (k, d, brute)  # 표본은 정확 값보다 크거나 같다
        else:
            assert (fk.point_box_dist(Pa, *B) < 0).any() or (fk.point_box_dist(Pb, *A) < 0).any(), (k, d)


def test_box_dist_cases():
    I = np.eye(3)
    h = np.array([0.02, 0.02, 0.02])
    assert math.isclose(fk.box_box_dist((np.zeros(3), I, h), (np.array([0.05, 0, 0]), I, h)), 0.01, abs_tol=1e-12)  # 면–면
    assert math.isclose(fk.box_box_dist((np.zeros(3), I, h), (np.array([0.04, 0, 0]), I, h)), 0.0, abs_tol=1e-12)  # 맞닿음
    assert math.isclose(fk.box_box_dist((np.zeros(3), I, h), (np.array([0.03, 0, 0]), I, h)), -0.01, abs_tol=1e-12)  # 1 cm 겹침
    R45 = _rot("z", math.pi / 4)  # 45° 돈 상자의 모서리가 면을 본다
    d = fk.box_box_dist((np.zeros(3), I, h), (np.array([0.02 + 0.02 * math.sqrt(2) + 0.005, 0, 0]), R45, h))
    assert math.isclose(d, 0.005, abs_tol=1e-12), d
    d = fk.box_box_dist((np.zeros(3), I, h), (np.array([0.06, 0.06, 0.0]), R45, np.array([0.02, 0.02, 0.05])))  # A 의 세로 모서리 → 45° 상자 면
    assert math.isclose(d, 0.08 / math.sqrt(2) - 0.02, abs_tol=1e-12), d
    lb = fk.box_box_dist((np.zeros(3), I, h), (np.array([1.0, 0, 0]), I, h), cap=0.1)
    assert math.isclose(lb, 1.0 - 2 * np.linalg.norm(h), abs_tol=1e-12)  # 먼 쌍은 외접구 하한


def test_finger_boxes_width():
    q = CARRY.copy()
    B = dict((n, (c, R, hh)) for n, c, R, hh in fk.hand_boxes(q, w=fk.FINGER_MAX))
    H = fk.chain(q)[8]
    ys = {}
    for n in ("left_tip", "right_tip", "left_root", "right_root"):
        C = fk.box_corners(*B[n]) - fk.LINK0 - H[:3, 3]
        ys[n] = C @ H[:3, 1]  # 손 y 축 위 좌표
    assert math.isclose(ys["left_tip"].min() - ys["right_tip"].max(), 0.0798, abs_tol=1e-6)  # 안쪽 틈 80 mm
    assert math.isclose(ys["left_tip"].max() - ys["right_tip"].min(), 0.1088, abs_tol=1e-6)  # 끝 바깥 109 mm (USD)
    assert math.isclose(ys["left_root"].max() - ys["right_root"].min(), 0.1328, abs_tol=1e-6)  # 뿌리 바깥 133 mm (USD)
    tip_z = (fk.box_corners(*B["left_tip"]) - fk.LINK0 - H[:3, 3]) @ H[:3, 2]
    assert math.isclose(tip_z.max() - fk.TCP_D, 0.0088, abs_tol=1e-4)  # 손가락 끝은 TCP 아래 8.8 mm
    c, R, hc = fk.cube_box(q, (0.0, 0.0, 0.01))
    assert np.allclose(c, fk.tcp(q)[:3, 3] + fk.LINK0 + 0.01 * fk.tcp(q)[:3, 2]) and np.allclose(hc, fk.CUBE_HALF)


if __name__ == "__main__":
    test_fk_reference()
    test_jacobian_numeric()
    test_ik_round_trip()
    test_place_target()
    test_footprint_and_path()
    test_ik_custom_limits()
    test_set_closing_yaw_exact()
    test_capsules_see_thin_pole()
    test_box_dist_vs_dense()
    test_box_dist_cases()
    test_finger_boxes_width()
    print("test_franka_kin: 11개 통과")
