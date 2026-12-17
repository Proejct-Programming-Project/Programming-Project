# site_retri 의 오목 판정·ear-clipping·면-꼭짓점 칸 지도가 문 홈이 파인 벽과 볼록 면에서 맞는지 보는 시험 (Kit 없음, 직접 실행)
# 실행: CUDA_VISIBLE_DEVICES="" ~/Jazzy/Isaac/IsaacSim_6.1.0/python.sh sitegen/tests/test_site_retri.py
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import site_retri as sr  # noqa: E402

# y=0 평면 벽 (x 0..10, z 0..4) 에 문 홈 (x 4..6, z 0..2.5). 부채꼴 (0, i, i+1) 이면 첫 삼각형들이 홈을 덮는다
WALL = np.array([[0, 0, 0], [4, 0, 0], [4, 0, 2.5], [6, 0, 2.5], [6, 0, 0], [10, 0, 0], [10, 0, 4], [0, 0, 4]], float)
QUAD = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)


def tri_area(a, b, c):
    return 0.5 * np.linalg.norm(np.cross(b - a, c - a))


def covers_notch(V, tris):
    p = np.array([5.0, 1.0])  # 홈 가운데 (x, z)
    for t in tris:
        a, b, c = V[list(t)][:, [0, 2]]
        s = [(q[0] - o[0]) * (p[1] - o[1]) - (q[1] - o[1]) * (p[0] - o[0]) for o, q in ((a, b), (b, c), (c, a))]
        if all(v > 0 for v in s) or all(v < 0 for v in s):
            return True
    return False


def test_concave_wall():
    assert sr.is_concave(WALL) and not sr.is_concave(QUAD)
    tris, fails = sr.ear_clip(sr.project2d(WALL))
    assert fails == 0 and len(tris) == 6, (tris, fails)
    area = sum(tri_area(*WALL[list(t)]) for t in tris)
    assert abs(area - (10 * 4 - 2 * 2.5)) < 1e-9, area
    assert not covers_notch(WALL, tris)
    assert covers_notch(WALL, [(0, j, j + 1) for j in range(1, 7)])  # 부채꼴은 홈을 덮는다 (시험 자체 확인)
    n0 = sr.newell(WALL) / np.linalg.norm(sr.newell(WALL))
    for t in tris:  # 감기 방향 유지
        nt = np.cross(WALL[t[1]] - WALL[t[0]], WALL[t[2]] - WALL[t[0]])
        assert nt @ n0 > 0, t


def test_retri_mesh_maps():
    P = np.vstack([WALL, QUAD + [20, 0, 0]])
    C = np.array([4, 8])
    I = np.concatenate([np.arange(8, 12), np.arange(0, 8)])
    nC, nI, fv_map, first, num, changed, fails = sr.retri_mesh(P, C, I)
    assert changed == 1 and fails == 0
    assert nC.tolist() == [4] + [3] * 6 and first.tolist() == [0, 1] and num.tolist() == [1, 6]
    assert fv_map[:4].tolist() == [0, 1, 2, 3] and np.all(nI == I[fv_map]) and set(fv_map[4:]) <= set(range(4, 12))


def test_cut_door():
    # 로비 북쪽 벽 (face 110) 과 같은 꼴. 일직선 점이 바닥·윗변에 있고, 문이 마지막 변 (3,0) → (7,0) (첫 점으로 감기) 안에 든다
    V = np.array([[7, 0, 0], [10, 0, 0], [10, 0, 4], [7, 0, 4], [3, 0, 4], [0, 0, 4], [0, 0, 0], [3, 0, 0]], float)
    P = np.vstack([QUAD + [20, 0, 0], V])
    C = np.array([4, 8])
    I = np.concatenate([np.arange(0, 4), np.arange(4, 12)])
    up = np.array([0.0, 0.0, 1.0])
    P2, C2, I2, info = sr.cut_door(P, C, I, np.array([5.0, 0.0, 1.0]), 2.0, 2.5, up, 1e-6)
    assert C2.tolist() == [4, 12] and info["face"] == 1 and info["pos"] == 12 and info["new"] == [12, 13, 14, 15]
    assert I2[:12].tolist() == I.tolist() and I2[12:].tolist() == [12, 13, 14, 15]
    new = P2[12:]
    assert np.allclose(sorted(new[:, 0].tolist()), [4, 4, 6, 6]) and np.allclose(new[:, 1], 0)
    assert np.allclose(sorted(new[:, 2].tolist()), [0, 0, 2.5, 2.5])
    before = sr.plane_cover(P, C, I, info["frame"], info["rect_uw"], 0.1, 0.05, 1e-6)
    nC, nI, fv_map, first, num, changed, fails = sr.retri_mesh(P2, C2, I2)
    after = sr.plane_cover(P2, nC, nI, info["frame"], info["rect_uw"], 0.1, 0.05, 1e-6)
    assert before[0] == before[1] > 0 and after == (0, before[1]), (before, after)
    assert changed == 1 and fails == 0 and np.all(fv_map[:4] == [0, 1, 2, 3])
    starts = np.concatenate([[0], np.cumsum(nC)[:-1]])
    tris = [P2[nI[s:s + 3]] for s, c in zip(starts, nC) if c == 3]
    assert abs(sum(tri_area(*t) for t in tris) - (10 * 4 - 2 * 2.5)) < 1e-9
    n0 = sr.newell(V)
    assert all(np.cross(t[1] - t[0], t[2] - t[0]) @ n0 > 0 for t in tris)  # 감기 방향 유지
    for at, w, h in (([5.0, 0.0, 1.0], 5.0, 2.5), ([5.0, 0.0, 1.0], 2.0, 4.0), ([5.0, 0.5, 1.0], 2.0, 2.5)):
        try:  # 변 한 칸을 넘는 폭, 면보다 높은 문, 면 밖 점은 거절
            sr.cut_door(P, C, I, np.array(at), w, h, up, 1e-6)
            raise AssertionError(f"거절해야 한다: {at} {w} {h}")
        except ValueError:
            pass


if __name__ == "__main__":
    test_concave_wall()
    test_retri_mesh_maps()
    test_cut_door()
    print("test_site_retri: 3개 통과")
