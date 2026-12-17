# YOLO 윗면 꼭짓점 → 큐브 중심·yaw (pick/yolo_detect) 시험: 출력 해석·점수 거르기·면 방식/PnP 방식 정답 복원·변 길이 거르기·카메라 고르기
# 실행: CUDA_VISIBLE_DEVICES="" python3 tests/test_yolo_detect.py (pick 폴더에서, 모델 없이)
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import pick_detect as pdet  # noqa: E402
import yolo_detect as yd  # noqa: E402
import yolo_labels as yl  # noqa: E402

MD = pdet.load_marker_detect("~/Jazzy/Isaac/franka_mm_lab/source/franka_mm/franka_mm/perception_core/marker_detect.py")
TABLE_Z = 0.72
TAGS = {7: 0, 8: 1, 9: 2}  # 태그 번호 → 클래스 번호 (시나리오 cubes 와 같은 모양)


def scene(rng):
    """베이스 자세 (약국 탁자 앞, 조금 흔듦) 와 탁자 위 큐브 (중심, 회전), 카메라 둘."""
    byaw = math.radians(rng.uniform(-3, 3))
    bp, bR = np.array([221.37 + rng.uniform(-0.02, 0.02), 69.40 + rng.uniform(-0.02, 0.02), 0.0]), pdet.rot_z(byaw)
    pos = bp + bR @ np.array([rng.uniform(0.70, 0.95), rng.uniform(-0.25, 0.25), 0.0])
    pos[2] = TABLE_Z + yd.HALF
    yaw = rng.uniform(-math.pi, math.pi)
    cams = [(pdet.intrinsics(), *pdet.camera_world(bp, bR, s)) for s in pdet.SIDES]
    return pos, pdet.rot_z(yaw), yaw, cams


def label_kpts(K, cam_pos, R_ros, pos, R):
    """학습 라벨과 같은 규칙 (윗면 꼭짓점, 화면 시계 방향, 가장 위부터) 의 꼭짓점 (4, 2)."""
    uv, _ = yl.project_cube(K, cam_pos, R_ros, pos, R)
    top = uv[:4]
    return top[yl.order_top(top)]


def row(kpts, cls, score=0.9, vis=0.95):
    k = np.c_[np.asarray(kpts), np.full(4, vis)]
    x0, y0 = np.asarray(kpts).min(0)
    x1, y1 = np.asarray(kpts).max(0)
    return np.concatenate([[x0, y0, x1, y1, score, cls], k.ravel()])


def det(plane=True):
    return yd.YoloCubeDetector(None, MD, TAGS, plane_z=TABLE_Z + 2 * yd.HALF if plane else None)


def yaw_diff_deg(a, b):
    return (math.degrees(a - b) + 45.0) % 90.0 - 45.0


def test_decode_picks_best_per_class():
    nc, n = 3, 6
    out = np.zeros((4 + nc + 3 * yd.N_KPT, n))
    out[:4] = [[100 + 10 * j for j in range(n)], [50] * n, [20] * n, [10] * n]  # cx, cy, w, h (입력 화소)
    out[4 + 1] = [0.1, 0.9, 0.3, 0.95, 0.2, 0.0]  # 클래스 1 은 후보 3 이 가장 높다
    out[4 + 2, 5] = 0.6
    out[4 + nc:, 3] = np.arange(12) + 1.0
    rows = yd.decode(out, (1.5, 1.5))
    assert rows.shape == (nc, 6 + 3 * yd.N_KPT)
    r = rows[1]
    assert np.allclose(r[:4], np.array([130 - 10, 50 - 5, 130 + 10, 50 + 5]) * 1.5) and r[4] == 0.95 and r[5] == 1
    k = r[6:].reshape(4, 3)
    assert np.allclose(k[:, 0], np.array([1, 4, 7, 10]) * 1.5) and np.allclose(k[:, 1], np.array([2, 5, 8, 11]) * 1.5)
    assert np.allclose(k[:, 2], [3, 6, 9, 12])  # 보임 점수는 곱하지 않는다
    assert yd.best_row(rows, 2, 0.5)[4] == 0.6 and yd.best_row(rows, 2, 0.7) is None and yd.best_row(rows, 0, 0.05) is None


def test_plane_recovers_gt():
    rng, d = np.random.default_rng(0), det(True)
    for _ in range(50):
        pos, R, yaw, cams = scene(rng)
        for K, cp, Rr in cams:
            m, why = d.measure(row(label_kpts(K, cp, Rr, pos, R), 1)[None], K, cp, Rr, 1)
            assert why == "ok", why
            assert np.linalg.norm(m["center_w"] - pos) < 1e-6 and abs(yaw_diff_deg(m["yaw_w"], yaw)) < 1e-6 and m["side_err_mm"] < 1e-6
            assert 0.5 < m["dist"] < 1.5


def test_pnp_recovers_gt():
    rng, d = np.random.default_rng(1), det(False)
    for _ in range(20):
        pos, R, yaw, cams = scene(rng)
        for K, cp, Rr in cams:
            m, why = d.measure(row(label_kpts(K, cp, Rr, pos, R), 0)[None], K, cp, Rr, 0)
            assert why == "ok", why
            assert np.linalg.norm(m["center_w"] - pos) < 1e-5 and abs(yaw_diff_deg(m["yaw_w"], yaw)) < 1e-3 and m["tilt_deg"] < 0.01


def test_plane_rejects_bad_corner_and_low_scores():
    rng, d = np.random.default_rng(2), det(True)
    pos, R, _, cams = scene(rng)
    K, cp, Rr = cams[0]
    k = label_kpts(K, cp, Rr, pos, R)
    bad = k.copy()
    bad[2] += [12.0, 0.0]  # 꼭짓점 하나가 12 px (약 1.5 cm) 틀림 → 변 길이 거르기
    assert d.measure(row(bad, 2)[None], K, cp, Rr, 2) == (None, "side")
    assert d.measure(row(k, 2, vis=0.3)[None], K, cp, Rr, 2) == (None, "kpt")
    assert d.measure(row(k, 2, score=0.4)[None], K, cp, Rr, 2) == (None, "no_box")
    assert d.measure(row(k, 1)[None], K, cp, Rr, 2) == (None, "no_box")  # 다른 클래스


def test_call_uses_tag_map_and_closest_camera():
    rng, d = np.random.default_rng(3), det(True)
    pos, R, yaw, cams = scene(rng)
    rows = [np.stack([row(label_kpts(K, cp, Rr, pos, R), c) for c in range(3)]) for K, cp, Rr in cams]
    d.infer = lambda rgbs: [rows[i] for i in range(len(rgbs))] if len(rgbs) == 2 else [rows[1]]
    assert d([np.zeros((1, 1, 3))] * 2, cams) is None  # tag_id 를 정하기 전
    d.tag_id = 9
    out = d([np.zeros((1, 1, 3))] * 2, cams)
    dists = [np.linalg.norm(pos + [0, 0, yd.HALF] - cp) for _, cp, _ in cams]
    assert set(out) >= {"center_w", "yaw_w", "dist", "cam", "corners", "per_cam"}  # TagDetector 와 같은 열
    assert out["cam"] == int(np.argmin(dists)) and out["per_cam"] == [True, True] and np.linalg.norm(out["center_w"] - pos) < 1e-6
    out = d([None, np.zeros((1, 1, 3))], cams)  # 묵은 영상 (None) 카메라는 건너뜀
    assert out["cam"] == 1 and out["per_cam"] == [False, True]
    assert d.stats["ok"] == 3 and d.stats["frames"] == 3


if __name__ == "__main__":
    test_decode_picks_best_per_class()
    test_plane_recovers_gt()
    test_pnp_recovers_gt()
    test_plane_rejects_bad_corner_and_low_scores()
    test_call_uses_tag_map_and_closest_camera()
    print("test_yolo_detect: 5개 통과")
