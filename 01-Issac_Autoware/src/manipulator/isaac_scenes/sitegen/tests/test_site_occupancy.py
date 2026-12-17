# site_occupancy 의 voxel 높이 규칙·높이 자르기·포장면 칠하기·스캔 위치 고르기·원기둥 삼각형이 맞는지 보는 시험 (Kit 없음, 직접 실행)
# 실행: CUDA_VISIBLE_DEVICES="" ~/Jazzy/Isaac/IsaacSim_6.1.0/python.sh sitegen/tests/test_site_occupancy.py
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import site_occupancy as so  # noqa: E402


def area(T):
    return float(0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1).sum())


def test_voxel_convention():
    # 바닥·차도 (0), 페인트 높이 (0.005), 1 cm 문턱 바로 아래·위, 연석 윗면 (0.15), 잔디 (−0.03)
    z = np.array([0.0, 0.005, 0.0099, 0.0101, 0.15, -0.03])
    p = np.column_stack([np.full(6, 1.23), np.full(6, -4.56), z])
    c = so.key_centers(so.voxel_keys(p))
    assert np.allclose(c[:, 2], [-0.05, -0.05, -0.05, 0.05, 0.15, -0.05]), c[:, 2]
    assert np.allclose(c[:, 0], 1.25) and np.allclose(c[:, 1], -4.55)  # 칸 중심 (0.1 m 경계)


def test_clip_z():
    T = np.array([[[0, 0, -1], [4, 0, -1], [0, 0, 3]]], float)  # 세운 직각삼각형 (밑변 4 m, 높이 4 m)
    C = so.clip_z(T, -0.15, 2.0)
    z = C[..., 2]
    assert z.min() >= -0.15 - 1e-12 and z.max() <= 2.0 + 1e-12
    w = lambda h: 4.0 * (3.0 - h) / 4.0  # noqa: E731 높이 h 에서 폭
    want = 0.5 * (w(-0.15) + w(2.0)) * 2.15
    assert abs(area(C) - want) < 1e-9, (area(C), want)
    assert len(so.clip_z(T + [0, 0, 10], -0.15, 2.0)) == 0
    assert len(so.clip_z(np.array([[[0, 0, 0], [1, 0, 0], [0, 1, 0.5]]], float), -0.15, 2.0)) == 1  # 안쪽은 그대로


def test_raster_surface():
    sq = np.array([[[0, 0, 0], [1, 0, 0], [1, 1, 0]], [[0, 0, 0], [1, 1, 0], [0, 1, 0]]], float)
    m = so.raster_surface(sq, (-0.5, -0.5), (20, 20))
    assert m.sum() == 100 and m[5:15, 5:15].all(), m.sum()  # 칸 중심 0.05..0.95, 공유 대각선에 틈 없음
    half = so.raster_surface(sq[:1], (-0.5, -0.5), (20, 20))
    assert 45 <= half.sum() <= 55, half.sum()


def test_capture_positions():
    H, W = 100, 200  # 20 × 10 m, 가운데 x 10 m 에 벽 (y 0..7 m), 위쪽 3 m 는 열림
    surface = np.ones((H, W), bool)
    obst = np.zeros((H, W), bool)
    obst[:70, 100] = True
    a = so.capture_positions(surface, obst, (0.0, 0.0), 3.0, 0.6)
    b = so.capture_positions(surface, obst, (0.0, 0.0), 3.0, 0.6)
    assert a == b and len(a) >= 10, len(a)
    P = np.array(a)
    d = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1]) + np.eye(len(P)) * 99
    assert d.min() >= 3.0 - 1e-9, d.min()
    wall = (P[:, 1] < 7.0 + 0.6) & (np.abs(P[:, 0] - 10.05) < 0.6)
    assert not wall.any(), P[wall]
    assert (P[:, 0] < 10).any() and (P[:, 0] > 10.1).any()


def test_cylinder_tris():
    M = np.eye(4)
    M[3, :3] = [5.0, -2.0, 1.5]
    T = so.cylinder_tris(0.3, 3.0, "Z", M)
    assert np.isclose(T[..., 2].min(), 0.0) and np.isclose(T[..., 2].max(), 3.0)
    r = np.hypot(T[..., 0] - 5.0, T[..., 1] + 2.0)
    assert r.max() <= 0.3 + 1e-12
    side = 2 * math.pi * 0.3 * 3.0
    assert 0.97 * side < area(T) - 2 * math.pi * 0.09 * 0.98 < 1.01 * side


if __name__ == "__main__":
    test_voxel_convention()
    test_clip_z()
    test_raster_surface()
    test_capture_positions()
    test_cylinder_tris()
    print("test_site_occupancy: 5개 통과")
