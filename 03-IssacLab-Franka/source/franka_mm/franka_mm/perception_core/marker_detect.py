# 카메라 영상에서 AprilTag 36h11 을 찾아 태그 자세 (카메라 광학 좌표) 를 푸는 Isaac 비의존 모듈. 시뮬 검증과 나중 ROS 2 노드가 같이 쓴다
from __future__ import annotations

import cv2
import numpy as np

DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)


def make_detector() -> cv2.aruco.ArucoDetector:
    """AprilTag 꼭짓점 정밀화를 켠 검출기. OpenCV 기본 (정밀화 없음) 은 꼭짓점이 안쪽으로 약 0.6 px 치우쳐 깊이가 커진다."""
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG
    return cv2.aruco.ArucoDetector(DICT, params)


def tag_image(tag_id: int = 0, cell_px: int = 40) -> np.ndarray:
    """흰 여백 1칸을 둘러 10칸 (검은 사각 8칸) 이 되는 태그 그림 (uint8 정사각). 큐브 윗면에 붙이면 검은 사각은 한 변의 0.8 이다."""
    inner = cv2.aruco.generateImageMarker(DICT, tag_id, 8 * cell_px)
    return cv2.copyMakeBorder(inner, cell_px, cell_px, cell_px, cell_px, cv2.BORDER_CONSTANT, value=255)


def solve_tag(corners: np.ndarray, K: np.ndarray, tag_size: float, up_cam: np.ndarray | None = None):
    """꼭짓점 4개 [px] 에서 태그 자세를 푼다.

    Args:
        corners: OpenCV aruco 꼭짓점 (왼위, 오른위, 오른아래, 왼아래), shape [4, 2].
        K: 카메라 내부 행렬 [3, 3].
        tag_size: 검은 사각 한 변 [m].
        up_cam: 위쪽 방향 (카메라 광학 좌표). 주면 IPPE 의 두 해 중 태그 법선이 이쪽에 가까운 해를 고른다 (법선 뒤집힘 제거).

    Returns:
        (R, t). 태그 → 카메라 회전 [3, 3] 과 태그 중심 [m] [3]. 태그 z 축은 면 바깥 (카메라 쪽) 을 향한다.
    """
    h = tag_size / 2
    obj = np.array([[-h, h, 0.0], [h, h, 0.0], [h, -h, 0.0], [-h, -h, 0.0]])
    _, rvecs, tvecs, errs = cv2.solvePnPGeneric(
        obj, corners.reshape(4, 1, 2).astype(np.float64), K.astype(np.float64), None, flags=cv2.SOLVEPNP_IPPE_SQUARE
    )
    sols = [(cv2.Rodrigues(rv)[0], tv.reshape(3), float(e)) for rv, tv, e in zip(rvecs, tvecs, np.ravel(errs))]
    if up_cam is not None:
        R, t, _ = max(sols, key=lambda s: float(s[0][:, 2] @ up_cam))
    else:
        R, t, _ = min(sols, key=lambda s: s[2])
    return R, t


def detect(gray: np.ndarray, K: np.ndarray, tag_size: float, detector: cv2.aruco.ArucoDetector, tag_id: int = 0,
           up_cam: np.ndarray | None = None):
    """영상에서 tag_id 태그를 찾아 (R, t, 꼭짓점) 을 준다. 없으면 None."""
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None:
        return None
    for c, i in zip(corners, ids.ravel()):
        if int(i) == tag_id:
            R, t = solve_tag(c.reshape(4, 2), K, tag_size, up_cam)
            return R, t, c.reshape(4, 2)
    return None
