# Kit 없이 장애물 촬영 기하 (obstacles/obstacle_sampler.py) 의 자리·카메라 뽑기, 카메라 회전·투영, 마스크 → 상자, YOLO 줄을 확인하는 시험 (직접 실행)
# 실행: python3 obstacles/tests/test_obstacle_sampler.py (numpy 만 쓴다)
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import obstacle_sampler as osm  # noqa: E402

REGION = (0.0, 10.0, 0.0, 6.0)
OCC = [(4.0, 5.0, 2.0, 4.0), (8.5, 10.0, 0.0, 1.0)]  # 기둥·가구 바닥 투영
CAM = {"height": [0.4, 1.2], "pitch_down_deg": [0.0, 25.0], "dist": [1.5, 6.0], "yaw_jitter_deg": 25.0, "body_r": 0.25}


def test_basic_geometry():
    assert osm.shrink((0, 4, 0, 2), 0.5) == (0.5, 3.5, 0.5, 1.5) and osm.shrink((0, 1, 0, 1), 0.6) is None
    assert osm.circle_hits_rect(5.4, 3.0, 0.5, (4.0, 5.0, 2.0, 4.0))  # 가장자리에서 0.4 → 겹침
    assert not osm.circle_hits_rect(5.6, 3.0, 0.5, (4.0, 5.0, 2.0, 4.0))
    assert not osm.circle_hits_rect(5.4, 4.4, 0.5, (4.0, 5.0, 2.0, 4.0))  # 모서리까지 √(0.32) > 0.5? 0.566 → 안 겹침


def test_layout_respects_region_occupied_and_each_other():
    ok = 0
    for seed in range(200):
        rng = np.random.default_rng(seed)
        radii = list(rng.uniform(0.2, 1.1, rng.integers(1, 7)))
        placed = osm.sample_layout(rng, REGION, radii, OCC, gap=0.15)
        if placed is None:  # 큰 장애물 여러 개는 못 놓을 수 있다 (앱은 개수를 줄여 다시 뽑는다)
            continue
        ok += 1
        assert len(placed) == len(radii)
        for (x, y, yaw), r in zip(placed, radii):
            assert REGION[0] + r <= x <= REGION[1] - r and REGION[2] + r <= y <= REGION[3] - r
            assert all(not osm.circle_hits_rect(x, y, r + 0.15 - 1e-9, o) for o in OCC) and 0 <= yaw < 360
        for i in range(len(placed)):
            for j in range(i):
                d = math.hypot(placed[i][0] - placed[j][0], placed[i][1] - placed[j][1])
                assert d >= radii[i] + radii[j] + 0.15 - 1e-9
    assert ok >= 150
    assert all(osm.sample_layout(np.random.default_rng(s), REGION, [0.4, 0.3, 0.5], OCC) is not None for s in range(100))  # 쉬우면 늘 성공
    assert osm.sample_layout(np.random.default_rng(0), (0, 1, 0, 1), [0.6]) is None  # 영역보다 큼


def test_camera_in_region_and_looks_at_group():
    n = 0
    for seed in range(300):
        rng = np.random.default_rng(seed)
        radii = [0.5, 0.4]
        placed = osm.sample_layout(rng, REGION, radii, OCC)
        out = osm.sample_camera(rng, REGION, placed, radii, OCC, CAM)
        if out is None:
            continue
        n += 1
        (x, y, z), yaw, pitch = out
        assert REGION[0] + 0.25 <= x <= REGION[1] - 0.25 and REGION[2] + 0.25 <= y <= REGION[3] - 0.25
        assert not any(osm.circle_hits_rect(x, y, 0.25, o) for o in OCC)
        assert all(math.hypot(x - px, y - py) >= pr + 0.25 for (px, py, _), pr in zip(placed, radii))
        assert 0.4 <= z <= 1.2 and 0.0 <= pitch <= 25.0
        cx, cy = np.mean([p[0] for p in placed]), np.mean([p[1] for p in placed])
        assert 1.5 - 1e-9 <= math.hypot(cx - x, cy - y) <= 6.0 + 1e-9
        to = math.degrees(math.atan2(cy - y, cx - x))
        assert abs((yaw - to + 180.0) % 360.0 - 180.0) <= 25.0 + 1e-9  # 무리 중심에서 흔든 만큼만 벗어남
    assert n > 250


def test_camera_rotation_and_quaternion():
    for yaw, pitch in ((0.0, 0.0), (90.0, 10.0), (-135.0, 25.0), (33.0, 5.0)):
        R = osm.camera_rotation(yaw, pitch)
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-12) and abs(np.linalg.det(R) - 1.0) < 1e-12
        f = -R[:, 2]
        want = [math.cos(math.radians(pitch)) * math.cos(math.radians(yaw)), math.cos(math.radians(pitch)) * math.sin(math.radians(yaw)),
                -math.sin(math.radians(pitch))]
        assert np.allclose(f, want, atol=1e-12)
        assert abs(R[2, 0]) < 1e-12  # 카메라 오른쪽은 수평 (굴림 없음)
        w, x, y, z = osm.quat_wxyz(R)
        Rq = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                       [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                       [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        assert np.allclose(Rq, R, atol=1e-9)
    assert abs(osm.focal_for_hfov(90.0, 20.0) - 10.0) < 1e-12


def test_projection_signs():
    K = osm.intrinsics(1280, 720, 90.0)
    assert abs(K[0, 0] - 640.0) < 1e-9
    R, t = osm.camera_rotation(0.0, 0.0), np.array([0.0, 0.0, 1.0])  # +x 를 보는 카메라
    u, v, z = osm.project(K, R, t, [3.0, 0.0, 1.0])
    assert abs(u - 640) < 1e-9 and abs(v - 360) < 1e-9 and abs(z - 3.0) < 1e-12
    u, v, _ = osm.project(K, R, t, [3.0, 0.0, 2.0])  # 위 → 화면 위 (v 작음)
    assert v < 360 and abs(u - 640) < 1e-9
    u, v, _ = osm.project(K, R, t, [3.0, -1.0, 1.0])  # +x 를 볼 때 −y 는 오른쪽 → u 큼
    assert u > 640 and abs(v - 360) < 1e-9


def test_instance_objects_and_yolo():
    seg = np.zeros((6, 8), dtype=np.uint32)
    seg[1:3, 1:4] = 5  # 휠체어 몸통
    seg[3, 2] = 6  # 휠체어 바퀴 (같은 뿌리 아래 다른 메시)
    seg[0:2, 6:8] = 7  # 사람
    seg[5, 0] = 9  # 라벨 없는 벽
    id_to_path = {"5": "/World/Obs/wheelchair_0/asset/body", "6": "/World/Obs/wheelchair_0/asset/wheel", "7": "/World/Obs/person_1",
                  "9": "/World/Map/Site/Interior/Walls/B_003", "0": "BACKGROUND"}
    roots = {"/World/Obs/wheelchair_0": "wheelchair", "/World/Obs/person_1": "person", "/World/Obs/chair_2": "chair"}
    objs, mask = osm.instance_objects(seg, id_to_path, roots)
    assert [o["cls"] for o in objs] == ["person", "wheelchair"]  # 뿌리 이름 순, 화면에 없는 의자는 빠짐
    assert objs[1]["px"] == 7 and objs[1]["box"] == [1, 1, 4, 4] and objs[0]["box"] == [6, 0, 8, 2]
    assert mask[3, 2] == 2 and mask[0, 7] == 1 and mask[5, 0] == 0 and mask.dtype == np.uint8
    assert osm.match_root("/World/Obs/wheelchair_01/x", roots) is None  # 이름 앞부분만 같은 다른 prim 은 아님
    assert osm.match_root("/A/b/c", {"/A": "x", "/A/b": "y"}) == "/A/b"
    line = osm.yolo_line("person", [6, 0, 8, 2], 8, 6)
    assert line == "8 0.875000 0.166667 0.250000 0.333333"


def test_draw_boxes_marks_only_visible_enough():
    img = np.zeros((40, 60, 3), dtype=np.uint8)
    objs = [{"cls": "chair", "px": 500, "box": [5, 10, 30, 35]}, {"cls": "person", "px": 20, "box": [40, 5, 55, 20]}]
    out = osm.draw_boxes(img, objs, 100)
    assert out[10, 15].any() and out[34, 15].any() and not out[22, 17].any()  # 상자 테두리만, 안은 그대로
    assert not out[12, 47].any() and not img.any()  # 작은 사람은 안 그림, 원본은 그대로
    assert len(osm.PALETTE) == len(osm.CLASSES)


def test_guide_lists_every_class():
    g = osm.guide_text(100)
    assert all(osm.CLASS_KO[c] in g for c in osm.CLASSES) and "100 화소" in g
    assert len(osm.CLASSES) == 9 and len(set(osm.CLASSES)) == 9


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
