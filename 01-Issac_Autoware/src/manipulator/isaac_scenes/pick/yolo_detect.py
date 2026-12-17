# 마스트 카메라 영상에서 YOLO-pose (큐브 윗면 꼭짓점 4개) 로 큐브를 찾아 물체 중심 (world)·yaw 를 낸다 (TagDetector 와 같은 모양, Kit 없이 torch·cv2)
"""마커 없는 집기 (2026-12-14). 배달 장면의 AprilTag 검출 (pick_detect.TagDetector) 자리에 끼운다.

모델. y6 (yolo26n-pose, pick_cube3_v1, 라벨 규칙 pose4-top-cw-v2) 를 TorchScript 로 내보낸 것. Isaac 파이썬에는 ultralytics 가
없어서 torch 만으로 돌린다. 입력은 1920×1200 RGB 를 1280×800 으로 줄인 것 (imgsz 1280 rect 추론과 같다, 덧댐 없음).
출력은 후보 전부 (1, 4 + 클래스 수 + 3·꼭짓점, 후보 수) = [cx, cy, w, h, 클래스 점수…, (x, y, 보임) × 4] 이고 좌표는 입력
화소, 점수·보임은 시그모이드 뒤다. 큐브는 클래스마다 하나뿐이라 NMS 없이 클래스마다 점수가 가장 높은 후보만 쓴다 (NMS 를
거쳐도 가장 높은 상자는 남으므로 결과가 같다).

자세는 두 방식이다. 꼭짓점 순서의 시작이 화면 기준이라 yaw 는 90° 배수만큼 다를 수 있지만 정책 관측은 sin·cos 4ψ 라 같다.
- 면 (plane_z 를 줄 때, 배달 장면 기본). 큐브가 탁자 위에 있으므로 윗면은 높이 plane_z (지도의 탁자 높이 + 2·HALF) 의
  수평면이다. 꼭짓점 4개의 광선을 그 면과 만나게 해 물체 중심 = 네 점 평균 − HALF·z, yaw = 네 변 방향의 4배 각 평균 / 4.
  거르기는 네 변·두 대각선 길이가 정사각형 (2·HALF, 2·HALF·√2) 에서 max_side_err 안. 4.8 cm 면을 1 m 넘게 떨어져 보므로
  PnP 는 꼭짓점 1 px 오차가 거리 2–3 cm 로 커지는데 (12-14 시험 사진 1,710장 중앙 12–14 mm·p90 25–36 mm), 면 방식은
  거리 모호성이 없다.
- PnP (plane_z 없음). 윗면 꼭짓점은 화면 시계 방향이라 AprilTag 꼭짓점 (왼위·오른위·오른아래·왼아래) 과 같은 감김이다.
  marker_detect.solve_tag 에 한 변 2·HALF 로 넣고 물체 중심 = 윗면 중심 − HALF·법선. 거르기는 재투영 rms·법선 기울기.
공통 거르기는 클래스 점수 ≥ conf, 꼭짓점 보임 4개 모두 ≥ kpt_conf. 못 넘으면 그 카메라는 검출 없음 (태그가 안 보일 때와 같다).
"""
import math
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import pick_detect as pdet

HALF = 0.024  # [m] 큐브 반 변 (yolo_labels.HALF)
IN_HW = (800, 1280)  # 모델 입력 (높이, 너비) = 1200×1920 의 2/3
N_KPT = 4


def resize(rgb, in_hw=IN_HW):
    """(H, W, 3) uint8 → 모델 입력 크기. ultralytics LetterBox 와 같은 cv2.INTER_LINEAR (줄이기만, 덧댐 없음)."""
    import cv2

    h, w = in_hw
    rgb = np.ascontiguousarray(rgb[..., :3])
    return rgb if rgb.shape[:2] == (h, w) else cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR)


def decode(out, scale_xy):
    """모델 출력 한 장 (4 + C + 3·N_KPT, 후보 수) → 클래스마다 가장 높은 후보 줄 (C, 6 + 3·N_KPT) =
    [x1, y1, x2, y2, 점수, 클래스, (x, y, 보임) × 4], 원본 화소."""
    out = np.asarray(out, dtype=np.float64)
    nc = out.shape[0] - 4 - 3 * N_KPT
    rows = []
    for c in range(nc):
        j = int(np.argmax(out[4 + c]))
        cx, cy, w, h = out[:4, j]
        rows.append(np.concatenate([[cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, out[4 + c, j], c], out[4 + nc:, j]]))
    rows = np.array(rows).reshape(nc, 6 + 3 * N_KPT)
    sx, sy = scale_xy
    rows[:, [0, 2]] *= sx
    rows[:, [1, 3]] *= sy
    rows[:, 6::3] *= sx
    rows[:, 7::3] *= sy
    return rows


def best_row(rows, cls, conf):
    """클래스 cls 의 점수 ≥ conf 줄 중 가장 높은 것 (없으면 None)."""
    rows = np.asarray(rows).reshape(-1, 6 + 3 * N_KPT)
    m = (np.round(rows[:, 5]).astype(int) == int(cls)) & (rows[:, 4] >= conf)
    if not m.any():
        return None
    r = rows[m]
    return r[int(np.argmax(r[:, 4]))]


def square_obj(half=HALF):
    """윗면 꼭짓점 (윗면 좌표, z = 0). marker_detect.solve_tag 의 순서와 같다."""
    return np.array([[-half, half, 0.0], [half, half, 0.0], [half, -half, 0.0], [-half, -half, 0.0]])


def face_pose(md, kpts, K, R_ros, half=HALF):
    """꼭짓점 4개 [px] → (윗면 → 카메라 회전, 윗면 중심 [m] (카메라), 재투영 rms [px])."""
    up_cam = R_ros.T @ np.array([0.0, 0.0, 1.0])
    R, t = md.solve_tag(np.asarray(kpts, dtype=np.float64).reshape(4, 2), K, 2 * half, up_cam)
    pc = square_obj(half) @ R.T + t
    uv = (pc[:, :2] / pc[:, 2:3]) @ K[:2, :2].T + K[:2, 2]
    return R, t, float(np.sqrt(((uv - np.asarray(kpts).reshape(4, 2)) ** 2).sum(1).mean()))


def ray_plane(kpts, K, cam_pos, R_ros, z):
    """화소 (N, 2) → 높이 z 수평면 위 world 점 (N, 3). 광선이 카메라 앞에서 면과 만나지 않으면 None."""
    uv1 = np.c_[np.asarray(kpts, dtype=np.float64).reshape(-1, 2), np.ones(len(kpts))]
    d = (uv1 @ np.linalg.inv(K).T) @ np.asarray(R_ros, dtype=np.float64).T  # 광학 방향 → world
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (z - cam_pos[2]) / d[:, 2]
    if not np.all(np.isfinite(s)) or (s <= 0).any():
        return None
    return np.asarray(cam_pos, dtype=np.float64) + s[:, None] * d


def cube_from_plane(P, half=HALF):
    """윗면 꼭짓점 4개 (world, 차례대로) → (물체 중심, yaw, 최대 길이 오차 [m] (네 변·두 대각선 vs 정사각형))."""
    P = np.asarray(P, dtype=np.float64)
    e = np.roll(P, -1, axis=0) - P
    a = np.arctan2(e[:, 1], e[:, 0])
    yaw = math.atan2(float(np.sin(4 * a).mean()), float(np.cos(4 * a).mean())) / 4
    side = np.linalg.norm(e[:, :2], axis=1)
    diag = np.linalg.norm((P[[2, 3]] - P[[0, 1]])[:, :2], axis=1)
    err = max(float(np.abs(side - 2 * half).max()), float(np.abs(diag - 2 * half * math.sqrt(2)).max()))
    return P.mean(axis=0) - np.array([0.0, 0.0, half]), yaw, err


def cube_from_face(R_ct, t_ct, cam_pos, R_ros, half=HALF):
    """윗면 자세 (카메라) → (물체 중심 world, world yaw, 법선 기울기 [°])."""
    z_w, x_w = R_ros @ R_ct[:, 2], R_ros @ R_ct[:, 0]
    center = np.asarray(cam_pos) + R_ros @ t_ct - half * z_w
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(z_w[2])))))
    return center, math.atan2(x_w[1], x_w[0]), tilt


class YoloCubeDetector:
    """카메라 여러 대 RGB 에서 큐브 하나 (tag_id 로 고름) 를 찾아 가장 가까운 카메라의 물체 중심·yaw 를 낸다.

    tag_id 는 TagDetector 처럼 바꿔 끼운다 (deliver_scene 이 큐브마다 cfg cubes[k].tag 를 넣는다). tag → 클래스 번호는 class_of_tag."""

    def __init__(self, weights, md, class_of_tag, conf=0.5, kpt_conf=0.5, max_reproj_px=3.0, max_tilt_deg=15.0, device="cuda",
                 half=HALF, in_hw=IN_HW, plane_z=None, max_side_err=0.006):
        self.device, self.torch, self.model = device, None, None
        if weights is not None:  # None 이면 모델 없이 measure 만 (시험)
            import torch

            self.torch, self.model = torch, torch.jit.load(weights, map_location=device).eval()
        self.md, self.class_of_tag, self.tag_id = md, {int(k): int(v) for k, v in class_of_tag.items()}, None
        self.conf, self.kpt_conf, self.max_reproj_px, self.max_tilt_deg = float(conf), float(kpt_conf), float(max_reproj_px), float(max_tilt_deg)
        self.half, self.in_hw = float(half), tuple(in_hw)
        self.plane_z, self.max_side_err = None if plane_z is None else float(plane_z), float(max_side_err)  # 면 방식 (모듈 docstring)
        self.pool = ThreadPoolExecutor(max_workers=len(pdet.SIDES))
        self.lock = threading.Lock()
        self.stats = {"frames": 0, "no_box": 0, "kpt": 0, "ray": 0, "side": 0, "reproj": 0, "tilt": 0, "ok": 0}
        self.last_rows = None

    def infer(self, rgbs):
        """RGB 여러 장 → 장마다 원본 화소 줄. 크기 줄이기는 스레드 병렬, 추론은 한 번에 (배치)."""
        torch = self.torch
        imgs = list(self.pool.map(lambda im: resize(im, self.in_hw), rgbs))
        scale = (rgbs[0].shape[1] / self.in_hw[1], rgbs[0].shape[0] / self.in_hw[0])
        x = torch.from_numpy(np.stack(imgs)).to(self.device).permute(0, 3, 1, 2).float().div_(255.0)
        with torch.inference_mode():
            y = self.model(x)
        y = (y[0] if isinstance(y, (list, tuple)) else y).float().cpu().numpy()
        return [decode(o, scale) for o in y]

    def measure(self, rows, K, cam_pos, R_ros, cls):
        """한 카메라 줄 → (결과 dict 또는 None, 거른 이유)."""
        r = best_row(rows, cls, self.conf)
        if r is None:
            return None, "no_box"
        k = r[6:].reshape(N_KPT, 3)
        if (k[:, 2] < self.kpt_conf).any():
            return None, "kpt"
        if self.plane_z is not None:
            P = ray_plane(k[:, :2], K, cam_pos, R_ros, self.plane_z)
            if P is None:
                return None, "ray"
            center, yaw, err = cube_from_plane(P, self.half)
            if err > self.max_side_err:
                return None, "side"
            return {"center_w": center, "yaw_w": yaw, "dist": float(np.linalg.norm(P.mean(axis=0) - cam_pos)), "corners": k[:, :2].copy(),
                    "score": float(r[4]), "side_err_mm": 1000 * err}, "ok"
        R_ct, t_ct, rms = face_pose(self.md, k[:, :2], K, R_ros, self.half)
        if rms > self.max_reproj_px:
            return None, "reproj"
        center, yaw, tilt = cube_from_face(R_ct, t_ct, cam_pos, R_ros, self.half)
        if tilt > self.max_tilt_deg:
            return None, "tilt"
        return {"center_w": center, "yaw_w": yaw, "dist": float(np.linalg.norm(t_ct)), "corners": k[:, :2].copy(), "score": float(r[4]),
                "reproj_px": rms, "tilt_deg": tilt}, "ok"

    def __call__(self, rgbs, cams):
        """rgbs: 카메라별 RGB (None 이면 그 카메라는 건너뜀), cams: 카메라별 (K, 위치, ROS 회전). TagDetector 와 같은 dict 또는 None."""
        idx = [i for i, im in enumerate(rgbs) if im is not None]
        if not idx or self.tag_id is None:
            return None
        cls = self.class_of_tag[int(self.tag_id)]
        rows = dict(zip(idx, self.infer([rgbs[i] for i in idx])))
        self.last_rows = rows
        best, per_cam = None, [False] * len(rgbs)
        for i in idx:
            K, pos, R = cams[i]
            out, why = self.measure(rows[i], K, pos, R, cls)
            with self.lock:
                self.stats["frames"] += 1
                self.stats[why] += 1
            if out is None:
                continue
            per_cam[i] = True
            if best is None or out["dist"] < best["dist"]:
                best = dict(out, cam=i)
        if best is not None:
            best["per_cam"] = per_cam
        return best
