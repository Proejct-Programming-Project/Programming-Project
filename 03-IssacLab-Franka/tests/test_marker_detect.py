# Kit·GPU 없이 OpenCV 로 합성한 태그 영상에서 marker_detect 가 태그 자세를 푸는지 확인하는 시험 (직접 실행)
# 실행 (IsaacLab 폴더에서): CUDA_VISIBLE_DEVICES="" ./_isaac_sim/python.sh ../franka_mm_lab/tests/test_marker_detect.py
import cv2
import numpy as np

from franka_mm.perception_core import marker_detect as md

K = np.array([[640.0, 0.0, 640.0], [0.0, 640.0, 400.0], [0.0, 0.0, 1.0]])  # D455 RGB 1280×800, 수평 90°
SIZE = 0.0384  # 검은 사각 [m]


def rot(axis, a):
    return cv2.Rodrigues(np.asarray(axis, float) * a)[0]


def render(R, t, img=None, blur=0.0):
    # 태그 그림 (흰 여백 포함 10칸) 을 카메라 영상에 원근 투영한다. 여백까지 한 변 SIZE / 0.8
    tag = md.tag_image(0, 40) if img is None else img
    s = SIZE / 0.8 / 2
    plane = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]])
    cam = (R @ plane.T).T + t
    px = (K @ cam.T).T
    px = (px[:, :2] / px[:, 2:]).astype(np.float32)
    n = tag.shape[0]
    src = np.array([[0, 0], [n, 0], [n, n], [0, n]], np.float32)
    H = cv2.getPerspectiveTransform(src, px)
    out = cv2.warpPerspective(tag, H, (1280, 800), flags=cv2.INTER_AREA, borderValue=128)
    return cv2.GaussianBlur(out, (0, 0), blur) if blur > 0 else out


def test_tag_image_layout():
    # 흰 여백 1칸 + 검은 사각 8칸 = 10칸, 검은 테두리가 있다
    img = md.tag_image(0, 10)
    assert img.shape == (100, 100) and (img[:10] == 255).all() and (img[:, :10] == 255).all()
    assert (img[10:20, 10:90] == 0).all()


def test_pose_recovered_at_mast_distance():
    # 0.8 m 에서 시선각 55° 로 본 태그의 중심 위치가 2 mm 안, 법선이 1° 안으로 풀린다 (정밀화 켬)
    det = md.make_detector()
    R = rot((1, 0, 0), np.radians(180 - 55))  # 태그 법선이 카메라 쪽 (−z_cam) 에서 55° 기울어짐
    t = np.array([0.05, -0.03, 0.80])
    out = md.detect(render(R, t), K, SIZE, det, up_cam=R[:, 2])
    assert out is not None
    R_hat, t_hat, _ = out
    assert np.linalg.norm(t_hat - t) < 0.002, (t_hat, t)
    assert np.degrees(np.arccos(np.clip(R_hat[:, 2] @ R[:, 2], -1, 1))) < 1.0


def test_up_prior_picks_the_true_normal():
    # IPPE 의 두 해 중 위쪽 사전지식에 가까운 해를 고른다. 반대 방향을 주면 다른 해 (뒤집힌 법선) 가 나온다
    det = md.make_detector()
    R = rot((1, 0, 0), np.radians(180 - 30))
    t = np.array([0.0, 0.0, 0.9])
    good = md.detect(render(R, t), K, SIZE, det, up_cam=R[:, 2])[0]
    bad = md.detect(render(R, t), K, SIZE, det, up_cam=-R[:, 2])[0]
    assert good[:, 2] @ R[:, 2] > bad[:, 2] @ R[:, 2]


def test_other_ids_and_empty_images_are_ignored():
    det = md.make_detector()
    R, t = rot((1, 0, 0), np.radians(150)), np.array([0.0, 0.0, 0.7])
    assert md.detect(render(R, t, img=md.tag_image(5, 40)), K, SIZE, det) is None
    assert md.detect(np.full((800, 1280), 200, np.uint8), K, SIZE, det) is None


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
