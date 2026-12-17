# 카메라 모델·태그 좌표 규약·검출 → 물체 중심 변환을 합성 영상 (태그 그림을 카메라 모델로 투영해 붙임) 으로 확인하는 시험 (직접 실행)
# 실행: CUDA_VISIBLE_DEVICES="" ~/Jazzy/Isaac/IsaacSim_6.1.0/python.sh tests/test_pick_detect.py   (cv2 4.14 aruco 필요)
import math
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import pick_detect as pdet  # noqa: E402

MD = pdet.load_marker_detect("~/Jazzy/Isaac/franka_mm_lab/source/franka_mm/franka_mm/perception_core/marker_detect.py")
BASE_POS, BASE_R = np.array([8.05, 5.13, 0.0]), pdet.rot_z(math.radians(90.0))


def render(cube_pos, cube_R, side, tag=0):
    """판 그림 (흰 여백 포함, 태그 id tag) 의 네 모서리를 투영해 회색 배경에 붙인다. 그림 위쪽 = 큐브 +y, 왼쪽 = 큐브 −x (USD st 와 같다)."""
    img = MD.tag_image(tag, 40)
    n = img.shape[0]
    plate = pdet.tag_corners_world(cube_pos, cube_R, half=pdet.PLATE_HALF)
    K = pdet.intrinsics()
    pos, R = pdet.camera_world(BASE_POS, BASE_R, side)
    px, depth = pdet.project(K, pos, R, plate)
    assert np.all(depth > 0)
    H = cv2.getPerspectiveTransform(np.float32([[0, 0], [n, 0], [n, n], [0, n]]), np.float32(px))
    canvas = np.full((pdet.HEIGHT, pdet.WIDTH), 128, np.uint8)
    warped = cv2.warpPerspective(img, H, (pdet.WIDTH, pdet.HEIGHT), flags=cv2.INTER_LINEAR, borderValue=0)
    mask = cv2.warpPerspective(np.full_like(img, 255), H, (pdet.WIDTH, pdet.HEIGHT), flags=cv2.INTER_NEAREST, borderValue=0)
    canvas[mask > 0] = warped[mask > 0]
    return canvas, (K, pos, R)


def test_mount_matches_r2():
    # r2_scene mast_rot 손계산 (기록값) yaw −26.57°, pitch +36.70° (왼쪽)
    _, R = pdet.mount("left")
    fwd = R[:, 0]
    assert abs(math.degrees(math.atan2(fwd[1], fwd[0])) + 26.565) < 0.01
    assert abs(math.degrees(math.atan2(-fwd[2], math.hypot(fwd[0], fwd[1]))) - 36.70) < 0.01
    # 광학 z 는 앞, USD −z 도 앞, 광학 y 는 아래
    Rr, Ru = R @ pdet.WORLD_TO_ROS, R @ pdet.WORLD_TO_USD
    assert np.allclose(Rr[:, 2], fwd) and np.allclose(-Ru[:, 2], fwd) and Rr[:, 1] @ R[:, 2] < -0.99
    q = pdet.usd_local_pose("left")[1]
    w, x, y, z = q
    Rq = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                   [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                   [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    assert np.allclose(Rq, Ru, atol=1e-9)


def test_synthetic_detection():
    det = pdet.TagDetector(MD)
    rng = np.random.default_rng(0)
    worst = {"pos": 0.0, "yaw": 0.0, "px": 0.0}
    for k in range(12):
        r, b, yaw = rng.uniform(0.45, 0.55), math.radians(rng.uniform(-15, 15)), math.radians(rng.uniform(-45, 45))
        link0 = BASE_POS + BASE_R @ np.array([0.30, 0.0, 0.28])
        cube = np.array([link0[0] + r * math.cos(math.pi / 2 + b), link0[1] + r * math.sin(math.pi / 2 + b), 0.744])
        cube_R = pdet.rot_z(math.pi / 2 + yaw)
        grays, cams = zip(*[render(cube, cube_R, s) for s in pdet.SIDES])
        out = det(list(grays), list(cams))
        assert out is not None, k
        K, pos, R = cams[out["cam"]]
        gt_px, _ = pdet.project(K, pos, R, pdet.tag_corners_world(cube, cube_R))
        worst["px"] = max(worst["px"], float(np.abs(out["corners"] - gt_px).max()))
        worst["pos"] = max(worst["pos"], float(np.linalg.norm(out["center_w"] - cube)))
        dyaw = (out["yaw_w"] - (math.pi / 2 + yaw) + math.pi) % (2 * math.pi) - math.pi
        worst["yaw"] = max(worst["yaw"], abs(math.degrees(dyaw)))
    print("  최악", {k: round(v, 4) for k, v in worst.items()})
    assert worst["px"] < 1.0 and worst["pos"] < 0.005 and worst["yaw"] < 1.0, worst


def test_tag_id():
    """배달 장면은 큐브마다 다른 id 를 쓴다. id 2 태그는 id 2 검출기만 찾는다."""
    link0 = BASE_POS + BASE_R @ np.array([0.30, 0.0, 0.28])
    cube = np.array([link0[0], link0[1] + 0.5, 0.744])
    cube_R = pdet.rot_z(math.pi / 2 + 0.3)
    grays, cams = zip(*[render(cube, cube_R, s, tag=2) for s in pdet.SIDES])
    assert pdet.TagDetector(MD)(list(grays), list(cams)) is None
    out = pdet.TagDetector(MD, tag_id=2)(list(grays), list(cams))
    assert out is not None and np.linalg.norm(out["center_w"] - cube) < 0.005, out


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
