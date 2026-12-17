# 마스트 카메라 두 대의 장착·내부값, 정답 태그 꼭짓점 투영, AprilTag 검출 → 물체 중심 (world)·yaw (가까운 카메라 우선). Kit 없이 numpy·cv2
"""R2 (franka_mm_lab r2_scene·rendered.py) 정의를 그대로 옮긴다.

카메라. base_link (0.20, ±0.30, 1.25) 에서 (0.80, 0, 0.75) 를 본다. 1920×1200, 수평 90° (fx 960). 회전은 'world 규약'
(앞 +x, 위 +z) 으로 yaw → pitch 이고, 검출 계산은 ROS 광학 축 (x 오른쪽, y 아래, z 앞), USD 카메라 prim 은 −z 앞·+y 위다.
카메라 자세는 센서가 보고하는 값이 아니라 base_link 물리 자세 + 장착값으로 계산한다 (R2 발견).
태그. 큐브 윗면 판 (흰 여백 포함 0.048 m, 검은 사각 0.0384 m), 태그 x·y·z = 큐브 x·y·z. 물체 중심 = 태그 중심 − 0.024 × 태그 법선.
"""
import importlib.util
import math
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

MAST_POS = (0.20, 0.30, 1.25)  # [m, base_link] 왼쪽 마스트, 오른쪽은 y 거울
MAST_TARGET = (0.80, 0.0, 0.75)  # [m, base_link]
WIDTH, HEIGHT, FX = 1920, 1200, 960.0  # 수평 90°
TAG_SIZE = 0.0384  # [m] 검은 사각
TAG_OFFSET = 0.024  # [m] 태그 중심 → 물체 중심 (rendered.py)
TAG_PLANE_Z = 0.0302 * 0.8  # [m] 큐브 좌표의 태그 판 높이 (pick_scene 판 메시, 배율 0.8)
PLATE_HALF = 0.03 * 0.8  # [m] 흰 여백 포함 판 반폭
WORLD_TO_ROS = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])  # 열 = 광학 x, y, z 를 world 규약 축으로
WORLD_TO_USD = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])  # 열 = USD 카메라 x, y, z 를 world 규약 축으로
SIDES = ("left", "right")


def load_marker_detect(path):
    """franka_mm 패키지 import 사슬 (tasks → isaaclab) 을 피해 파일 경로로 불러온다."""
    spec = importlib.util.spec_from_file_location("marker_detect", os.path.expanduser(path))
    md = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(md)
    return md


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def mount(side):
    """(위치 [m], world 규약 회전 [3, 3]) base_link 기준. r2_scene.mast_pos·mast_rot 과 같다."""
    x, y, z = MAST_POS
    p = np.array([x, y if side == "left" else -y, z])
    d = np.asarray(MAST_TARGET) - p
    yaw, pitch = math.atan2(d[1], d[0]), math.atan2(-d[2], math.hypot(d[0], d[1]))
    return p, rot_z(yaw) @ rot_y(pitch)


def intrinsics():
    return np.array([[FX, 0.0, WIDTH / 2], [0.0, FX, HEIGHT / 2], [0.0, 0.0, 1.0]])


def usd_local_pose(side):
    """USD 카메라 prim 의 base_link 기준 (위치, 쿼터니언 wxyz)."""
    p, R = mount(side)
    return p, mat_to_quat_wxyz(R @ WORLD_TO_USD)


def camera_world(base_pos, base_R, side):
    """(카메라 위치 [3], ROS 광학 축 회전 [3, 3]) world."""
    p, R = mount(side)
    return np.asarray(base_pos) + base_R @ p, base_R @ R @ WORLD_TO_ROS


def mat_to_quat_wxyz(R):
    w = math.sqrt(max(0.0, 1.0 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1.0 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1.0 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1.0 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return np.array([w, x, y, z])


def project(K, cam_pos, R_ros, pts_w):
    """world 점 (N, 3) → 화소 (N, 2) 와 깊이 (N,)."""
    pc = (np.asarray(pts_w, dtype=float) - cam_pos) @ R_ros
    return (pc[:, :2] / pc[:, 2:3]) @ K[:2, :2].T + K[:2, 2], pc[:, 2]


def tag_corners_world(cube_pos, cube_R, half=TAG_SIZE / 2):
    """검은 사각 꼭짓점 (aruco 순서 왼위·오른위·오른아래·왼아래 = 태그 (−h, h), (h, h), (h, −h), (−h, −h)) world."""
    local = np.array([[-half, half, TAG_PLANE_Z], [half, half, TAG_PLANE_Z], [half, -half, TAG_PLANE_Z], [-half, -half, TAG_PLANE_Z]])
    return np.asarray(cube_pos) + local @ np.asarray(cube_R).T


class TagDetector:
    """카메라 여러 대 영상에서 태그 tag_id 번을 찾아 가장 가까운 카메라의 물체 중심 (world)·yaw 를 낸다. 검출은 스레드 병렬 (OpenCV 가 GIL 을 푼다).

    tag_id 는 바꿔 가며 쓸 수 있다 (배달 장면은 큐브마다 다른 id, 집기 장면은 0)."""

    def __init__(self, md, tag_id=0):
        self.md, self.tag_id = md, int(tag_id)
        self.local = threading.local()
        self.pool = ThreadPoolExecutor(max_workers=len(SIDES))

    def _one(self, gray, K, R_ros):
        if gray is None:  # 이 카메라 영상은 쓰지 않는다 (묵은 영상 등)
            return None
        det = getattr(self.local, "det", None)
        if det is None:
            det = self.local.det = self.md.make_detector()
        return self.md.detect(gray, K, TAG_SIZE, det, self.tag_id, R_ros.T @ np.array([0.0, 0.0, 1.0]))

    def __call__(self, grays, cams):
        """grays: 카메라별 흑백 영상 (None 이면 그 카메라는 건너뜀), cams: 카메라별 (K, 위치, ROS 회전). 결과 dict 또는 None.

        dict: center_w (물체 중심), yaw_w, dist (카메라 → 태그 [m]), cam (번호), corners (검출 꼭짓점 [4, 2]), per_cam (카메라별 검출 여부)."""
        outs = list(self.pool.map(lambda a: self._one(*a), [(g, K, R) for g, (K, _, R) in zip(grays, cams)]))
        best = None
        for i, (out, (K, pos, R)) in enumerate(zip(outs, cams)):
            if out is None:
                continue
            R_ct, t_ct, corners = out
            dist = float(np.linalg.norm(t_ct))
            if best is not None and dist >= best["dist"]:
                continue
            z_w, x_w = R @ R_ct[:, 2], R @ R_ct[:, 0]
            best = {"center_w": pos + R @ t_ct - TAG_OFFSET * z_w, "yaw_w": math.atan2(x_w[1], x_w[0]), "dist": dist, "cam": i,
                    "corners": corners}
        if best is not None:
            best["per_cam"] = [o is not None for o in outs]
        return best
