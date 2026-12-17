# site_footprint 의 수평 단면 (짝수-홀수) 과 점-다각형 판정이 오목 면 (문 홈이 파인 벽) 에서 맞는지 보는 시험 (Kit 없음, 직접 실행)
# 실행: CUDA_VISIBLE_DEVICES="" ~/Jazzy/Isaac/IsaacSim_6.1.0/python.sh sitegen/tests/test_site_footprint.py
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import site_footprint as sf  # noqa: E402

# y=5 평면의 벽 (x 0..10, z 0..4) 에 문 홈 (x 4..6, z 0..2.5). 부채꼴 삼각분할이면 홈이 메워지는 모양이다
WALL = np.array([[0, 5, 0], [4, 5, 0], [4, 5, 2.5], [6, 5, 2.5], [6, 5, 0], [10, 5, 0], [10, 5, 4], [0, 5, 4]], float)


def test_slice_concave():
    segs = sorted(sf.slice_face(WALL, 1.0), key=lambda s: min(s[0], s[2]))
    xs = [sorted([s[0], s[2]]) for s in segs]
    assert len(segs) == 2 and np.allclose(xs, [[0, 4], [6, 10]]), xs  # 문 높이에서는 4..6 이 비어 있다
    segs = sf.slice_face(WALL, 3.0)
    assert len(segs) == 1 and np.allclose(sorted([segs[0][0], segs[0][2]]), [0, 10]), segs
    assert sf.slice_face(WALL, 5.0) == []


def test_grid_marks_gap():
    g = sf.Grid(-1.0, 11.0, 4.0, 6.0, 0.25)
    g.mark_segments(sf.slice_face(WALL, 1.0))
    i, j = g.ij(np.arange(4.3, 5.8, 0.1), np.full(15, 5.0))
    assert not g.wall[i, j].any()
    i, j = g.ij([1.0, 9.0], [5.0, 5.0])
    assert g.wall[i, j].all()


def test_point_in_l_shape():
    L = np.array([[0, 0], [4, 0], [4, 1], [1, 1], [1, 4], [0, 4]], float)  # 오목 L 자
    px = np.array([0.5, 3.0, 3.0, 0.5])
    py = np.array([3.0, 0.5, 3.0, 0.5])
    assert sf.point_in_polygon(px, py, L).tolist() == [True, True, False, True]


if __name__ == "__main__":
    test_slice_concave()
    test_grid_marks_gap()
    test_point_in_l_shape()
    print("test_site_footprint: 3개 통과")
