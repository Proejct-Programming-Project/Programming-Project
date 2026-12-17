# YOLO 라벨 기하 (pick/yolo_labels.py) 시험: 장착·투영, 윗면 꼭짓점 순서·좌우 뒤집기, 보임·가림, 상자·면적, YOLO 줄·넣는 기준, 투어 분할, JSON
# 실행: CUDA_VISIBLE_DEVICES="" python3 tests/test_yolo_labels.py (pick 폴더에서)
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import pick_detect as pdet  # noqa: E402
import yolo_labels as yl  # noqa: E402

BASE_POS, BASE_R = np.array([8.05, 5.13, 0.0]), pdet.rot_z(math.radians(90.0))
K = pdet.intrinsics()
W, H = pdet.WIDTH, pdet.HEIGHT


def cams():
    return [pdet.camera_world(BASE_POS, BASE_R, s) for s in pdet.SIDES]


def sample_poses(n, seed=0):
    """시나리오 분포 (panda_link0 기준 반경 0.45–0.55, 방위 ±15°) 의 탁자 위 큐브 자세. yaw 는 한 바퀴 전체."""
    rng = np.random.default_rng(seed)
    l0 = BASE_POS + BASE_R @ np.array([0.30, 0.0, 0.28])
    out = []
    for _ in range(n):
        r, b, yaw = rng.uniform(0.45, 0.55), math.radians(rng.uniform(-15, 15)), rng.uniform(0, 2 * math.pi)
        d = BASE_R @ np.array([math.cos(b), math.sin(b), 0.0])
        out.append((np.array([l0[0] + r * d[0], l0[1] + r * d[1], 0.72 + yl.HALF]), pdet.rot_z(yaw)))
    return out


def raster_hull(uv, k, shape=(H, W)):
    """꼭짓점 투영의 볼록 껍질을 화소 가운데 기준으로 칠한 마스크 (값 k + 1)."""
    hull = yl.convex_hull(uv)
    x0, y0 = np.floor(hull.min(axis=0)).astype(int)
    x1, y1 = np.ceil(hull.max(axis=0)).astype(int)
    xs, ys = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
    inside = np.ones_like(xs, dtype=bool)
    e1, e2 = hull[1] - hull[0], hull[2] - hull[1]
    sgn = np.sign(e1[0] * e2[1] - e1[1] * e2[0])
    for i in range(len(hull)):
        a, b = hull[i], hull[(i + 1) % len(hull)]
        inside &= sgn * ((b[0] - a[0]) * (ys - a[1]) - (b[1] - a[1]) * (xs - a[0])) >= 0
    mask = np.zeros(shape, dtype=np.uint8)
    mask[y0:y1, x0:x1][inside] = k + 1
    return mask


def test_mount_and_projection():
    for side in pdet.SIDES:
        p0, R0 = pdet.camera_world(BASE_POS, BASE_R, side)
        p1, R1 = yl.camera_from_mount(BASE_POS, BASE_R, *yl.jittered_mount(side))
        assert np.allclose(p0, p1, atol=1e-12) and np.allclose(R0, R1, atol=1e-12)
        q0, q1 = pdet.usd_local_pose(side), yl.usd_local_from_mount(*pdet.mount(side))
        assert np.allclose(q0[0], q1[0], atol=1e-12) and np.allclose(q0[1], q1[1], atol=1e-12)
        pj, Rj = yl.jittered_mount(side, (0.01, 0.0, 0.0), (0.0, 0.0, math.radians(1.0)))  # 흔들면 달라진다
        assert np.linalg.norm(pj - pdet.mount(side)[0]) > 0.009 and not np.allclose(Rj, pdet.mount(side)[1])
    (pos, R), = sample_poses(1)
    for cam_pos, R_ros in cams():
        uv, depth = yl.project_cube(K, cam_pos, R_ros, pos, R)
        for i, s in enumerate(yl._SIGNS):  # 꼭짓점마다 따로 핀홀 계산
            pw = pos + R @ (yl.HALF * s)
            pc = R_ros.T @ (pw - cam_pos)
            assert abs(uv[i, 0] - (K[0, 0] * pc[0] / pc[2] + K[0, 2])) < 1e-9 and abs(uv[i, 1] - (K[1, 1] * pc[1] / pc[2] + K[1, 2])) < 1e-9
            assert abs(depth[i] - pc[2]) < 1e-12


def test_top_order_rule():
    cyc = [np.roll([0, 1, 2, 3], -i) for i in range(4)] + [np.roll([0, 3, 2, 1], -i) for i in range(4)]
    n = 0
    for pos, R in sample_poses(200, seed=1):
        for cam_pos, R_ros in cams():
            uv, _ = yl.project_cube(K, cam_pos, R_ros, pos, R)
            order = yl.order_top(uv[:4])
            kp = uv[:4][order]
            assert kp[0, 1] <= kp[:, 1].min() + 1e-12  # 가장 위부터
            u, v = kp[:, 0], kp[:, 1]
            assert np.dot(u, np.roll(v, -1)) - np.dot(v, np.roll(u, -1)) > 0  # 화면에서 시계 방향 (v 아래)
            assert any(np.array_equal(order, c) for c in cyc), order  # 사각형 이웃 순서를 따른다
            uv_f = uv.copy()
            uv_f[:, 0] = W - uv_f[:, 0]  # 좌우 뒤집은 영상
            kp_f = uv_f[:4][yl.order_top(uv_f[:4])]
            flipped = np.column_stack([W - kp[:, 0], kp[:, 1]])[list(yl.FLIP_IDX)]
            assert np.allclose(kp_f, flipped, atol=1e-9)
            n += 1
    assert n == 400


def test_top_face_is_world_up():
    """넘어지거나 뒤집힌 큐브도 윗면 꼭짓점 (0–3) 은 world 위를 향한 면이고, 서 있는 큐브는 그대로다."""
    rx = lambda a: np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    ry = lambda a: np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    pos = np.array([1.0, 2.0, 0.744])
    rng = np.random.default_rng(3)
    for tilt in (np.eye(3), rx(math.pi), rx(math.pi / 2), rx(-math.pi / 2), ry(math.pi / 2), ry(-math.pi / 2), rx(0.3), ry(2.9)):
        R = pdet.rot_z(rng.uniform(0, 2 * math.pi)) @ tilt
        c = yl.cube_corners_world(pos, R)
        assert np.all(c[:4, 2] > c[4:, 2].max() - 1e-9), (tilt, c[:, 2])  # 윗면 네 점이 아랫면 네 점보다 높다 (기울면 위 면 기준)
        Rc = yl.up_canonical(R)
        assert abs(np.linalg.det(Rc) - 1.0) < 1e-9 and Rc[2, 2] >= max(abs(R[2])) - 1e-9
        assert sorted(map(tuple, np.round(c, 9))) == sorted(map(tuple, np.round(pos + (yl.HALF * yl._SIGNS) @ R.T, 9)))  # 같은 꼭짓점 집합
    R0 = pdet.rot_z(0.7)
    assert np.allclose(yl.cube_corners_world(pos, R0), pos + (yl.HALF * yl._SIGNS) @ R0.T)  # 서 있는 큐브는 순서까지 그대로


def test_visibility_and_occlusion():
    (pos, R), = sample_poses(1, seed=2)
    cam_pos, R_ros = cams()[0]
    uv, depth = yl.project_cube(K, cam_pos, R_ros, pos, R)
    mask = raster_hull(uv, 1)
    lab = yl.label_cube(1, uv, depth, mask)
    assert lab["keep"] and lab["vis"] == [2, 2, 2, 2], lab["vis"]
    err = yl.box_side_err(lab)
    assert lab["occlusion"] < 0.03 and err is not None and err <= 1.0, (lab["occlusion"], err)
    assert max(yl.corner_mask_dist(lab, mask == 2)) <= 1.0  # 보이는 꼭짓점은 마스크 안이거나 실루엣 경계 (화소 가운데 칠하기라 1 px 안)
    u0, v0 = (int(round(x)) for x in lab["kpts"][0])
    occ = mask.copy()
    occ[v0 - 6:v0 + 7, u0 - 6:u0 + 7] = 0  # 0번 꼭짓점 둘레를 가린다 (팔이 앞에 있는 것처럼)
    lab2 = yl.label_cube(1, uv, depth, occ)
    assert lab2["vis"][0] == 1 and lab2["vis"][1:] == [2, 2, 2] and lab2["occlusion"] > lab["occlusion"]
    m = np.zeros((H, W), dtype=bool)
    m[100:110, 0:10] = True
    assert yl.corner_vis(np.array([[-3.0, 105.0], [8.0, 101.0], [8.0, 108.0], [2.0, 108.0]]), m) == [0, 2, 2, 2]  # 화면 밖은 0
    other = yl.label_cube(0, uv, depth, mask)  # 다른 큐브 번호의 마스크는 보이지 않는다
    assert not other["keep"] and other["box"] is None and other["vis"] == [1, 1, 1, 1]


def test_box_and_area():
    m = np.zeros((H, W), dtype=bool)
    m[100:150, 200:260] = True
    assert yl.mask_box(m) == ((200.0, 100.0, 260.0, 150.0), 3000)
    area, box = yl.hull_in_frame(np.array([[-10, -10], [30, -10], [30, 30], [-10, 30]], float))
    assert abs(area - 900.0) < 1e-9 and box == (0.0, 0.0, 30.0, 30.0)
    top = np.array([[100, 100], [200, 100], [200, 120], [100, 120]], float)
    uv = np.vstack([top, top + [0.0, 30.0]])  # 껍질 = [100, 200] × [100, 150], 면적 5000
    mask = np.zeros((H, W), dtype=np.uint8)
    mask[100:125, 100:200] = 1  # 2500 화소 → 가림 0.5
    lab = yl.label_cube(0, uv, np.full(8, 1.0), mask)
    assert abs(lab["hull_px"] - 5000.0) < 1e-6 and abs(lab["occlusion"] - 0.5) < 1e-6 and lab["box"] == (100.0, 100.0, 200.0, 125.0)


def _rect_label(npx, hull_w=50, hull_h=20):
    """껍질 면적 hull_w × hull_h 인 직사각 큐브에 마스크 화소 npx 개."""
    top = np.array([[100, 100], [100 + hull_w, 100], [100 + hull_w, 100 + hull_h / 2], [100, 100 + hull_h / 2]], float)
    uv = np.vstack([top, top + [0.0, hull_h / 2]])
    flat = np.zeros(hull_w * hull_h, dtype=np.uint8)
    flat[:npx] = 1
    mask = np.zeros((H, W), dtype=np.uint8)
    mask[100:100 + hull_h, 100:100 + hull_w] = flat.reshape(hull_h, hull_w)
    return yl.label_cube(0, uv, np.full(8, 1.0), mask)


def test_yolo_lines_and_keep():
    assert not _rect_label(39, 10, 10)["keep"] and _rect_label(40, 10, 10)["keep"]  # 화소 하한 (보이는 비율 0.39·0.40)
    assert not _rect_label(149)["keep"] and _rect_label(150)["keep"]  # 보이는 비율 하한 0.15 (껍질 1000 화소)
    (pos, R), = sample_poses(1, seed=3)
    cam_pos, R_ros = cams()[1]
    uv, depth = yl.project_cube(K, cam_pos, R_ros, pos, R)
    lab = yl.label_cube(2, uv, depth, raster_hull(uv, 2))
    lab["vis"] = [2, 1, 0, 2]
    tok = yl.yolo_pose_line(lab).split()
    assert len(tok) == 17 and tok[0] == "2"
    floats = tok[1:5] + [t for i, t in enumerate(tok[5:]) if i % 3 != 2]
    assert all(len(t.split(".")[1]) == 6 and 0.0 <= float(t) <= 1.0 for t in floats)
    assert tok[5:][2::3] == ["2", "1", "0"] + ["2"] and tok[5 + 6:5 + 8] == ["0.000000", "0.000000"]
    assert len(yl.yolo_detect_line(lab).split()) == 5
    lab_drop = dict(lab, keep=False)
    assert yl.yolo_lines([lab, lab_drop]) == [yl.yolo_pose_line(lab)]


def test_split_a():
    s = [yl.split_a(t) for t in range(100)]
    assert s == [yl.split_a(t) for t in range(100)]  # 결정적
    assert (s.count("train"), s.count("val"), s.count("test")) == (50, 16, 34)
    assert s[:50] == ["train"] * 50 and s[50:66] == ["val"] * 16 and s[66:] == ["test"] * 34  # 겹침 없음


def test_label_json_and_draw():
    (pos, R), = sample_poses(1, seed=4)
    cam_pos, R_ros = cams()[0]
    uv, depth = yl.project_cube(K, cam_pos, R_ros, pos, R)
    mask = raster_hull(uv, 0)
    labs = yl.label_frame(K, cam_pos, R_ros, [(0, pos, R), (1, pos + [0.2, 0, 0], R)], mask)
    json.dumps(labs)  # 일반 타입만
    img = np.full((H, W, 3), 128, dtype=np.uint8)
    out = yl.draw(img, labs)
    assert out.shape == img.shape and int(img.sum()) == 128 * H * W * 3 and not np.array_equal(out, img)  # 원본은 그대로
    crops = yl.zoom_crops(img, labs)
    assert len(crops) == 1 and crops[0].shape[0] > 6 * 20


if __name__ == "__main__":
    test_mount_and_projection()
    test_top_order_rule()
    test_top_face_is_world_up()
    test_visibility_and_occlusion()
    test_box_and_area()
    test_yolo_lines_and_keep()
    test_split_a()
    test_label_json_and_draw()
    print("test_yolo_labels: 8개 통과")
