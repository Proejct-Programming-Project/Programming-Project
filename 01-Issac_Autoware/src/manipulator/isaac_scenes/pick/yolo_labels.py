# 마스트 카메라 영상의 YOLO 라벨 기하 (큐브 꼭짓점 투영·윗면 꼭짓점 순서·보임·상자·가림·YOLO 줄·분할·겹쳐 그리기, numpy 만, 그리기는 cv2)
"""YOLO 데이터 취득 (2026-11-21 계획) 의 라벨 규약을 한곳에 둔다. 장면 앱 (촬영) 과 데이터셋 변환기가 같이 쓴다.

좌표 규약.
- 큐브. 가운데 원점, 반 변 HALF. 꼭짓점 0–3 은 윗면, 4–7 은 아랫면이고 xy 순서는 (−,−), (+,−), (+,+), (−,+) 다.
  윗면은 world 위쪽 (+z) 을 가장 향한 면이다 (큐브 자기 축 여섯 방향 중). 넘어지거나 뒤집힌 큐브도 화면에서 위를 향한 면이 윗면이다.
- 카메라. pick_detect 와 같다. K, world 위치, ROS 광학 회전 (x 오른쪽, y 아래, z 앞). 자세는 베이스 물리 자세 + 장착값이다.
- 화소. 연속 좌표다. 화소 (행 r, 열 c) 는 [c, c+1) × [r, r+1) 을 덮는다 (pick_detect 의 주점 W/2 와 같은 규약).
- 마스크. (H, W) uint8, 값 = 큐브 번호 + 1, 0 = 배경·다른 물체.

YOLO-pose 줄. "cls cx cy w h x1 y1 v1 … x4 y4 v4", 영상 크기로 나눈 0–1 값, 소수 6자리.
- 상자는 마스크에서 보이는 부분의 tight 상자다.
- 꼭짓점은 윗면 4개, 영상에서 가장 위 (v 최소) 부터 화면에서 시계 방향이다. 좌우 뒤집기 flip_idx = FLIP_IDX.
- 보임 2 = 보임, 1 = 화면 안이지만 가림 (위치는 투영값), 0 = 화면 밖 (좌표 0).
- 넣는 기준은 보이는 비율 (마스크 화소 / 꼭짓점 8개 투영 볼록 껍질의 화면 안 면적) ≥ MIN_VISIBLE 이고 보이는 화소 ≥ MIN_PIXELS 다.
"""
import math

import numpy as np

import pick_detect as pdet

HALF = 0.024  # [m] 큐브 반 변 (pick_policy.CUBE_HALF, DexCube 0.8배)
CLASSES = ("cube_red", "cube_green", "cube_blue")  # 클래스 번호 = 큐브 번호
FLIP_IDX = (0, 3, 2, 1)  # 좌우 뒤집으면 시계 방향이 반시계가 되므로 1·3 을 바꾼다 (가장 위는 그대로)
MIN_VISIBLE, MIN_PIXELS = 0.15, 40
VIS_INSET = 2.0  # [px] 보임 판정은 꼭짓점에서 윗면 가운데 쪽으로 이만큼 들어간 화소를 본다
LABEL_RULE = "pose4-top-cw-v2"  # 라벨 규칙 판 (meta.json 에 남김). v2 (11-22) = 윗면은 world 위를 향한 면 (v1 은 큐브 자기 +z 면)
CHECK_MAX_OCC = 0.01  # 라벨 일치 점검 대상은 가림 < 1% (11-22 사용자 결정. 가림 없는 접은 자세 최대 0.67%, 손가락 끝 얇은 가림은 뺀다)
MOTION_MM = 0.5  # [mm] 같은 집기의 앞 촬영 프레임 대비 큐브 꼭짓점이 이만큼 넘게 움직인 프레임은 뺀다 (렌더가 물리보다 1–2 단계 늦음, 11-22 Y3)
A_SPLIT = (50, 16)  # A 실전 분포 100투어 중 [0, 50) 학습, [50, 66) 검증, 나머지 34 시험 (같은 투어의 큐브 자리가 갈라지지 않게 투어 단위)
CLASS_BGR = ((40, 40, 230), (60, 200, 60), (230, 120, 40))  # 겹쳐 그리기 색 (BGR)

_SIGNS = np.array([[-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
                   [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1]], dtype=float)


def rpy_R(roll, pitch, yaw):
    """Rz(yaw) Ry(pitch) Rx(roll)."""
    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


def jittered_mount(side, dp=(0.0, 0.0, 0.0), drpy=(0.0, 0.0, 0.0)):
    """장착값 (base_link 기준 위치, world 규약 회전) 에 흔들림을 더한다. 회전 흔들림은 카메라 자기 축 (뒤에서 곱함) 이다."""
    p, R = pdet.mount(side)
    return p + np.asarray(dp, dtype=float), R @ rpy_R(*drpy)


def camera_from_mount(base_pos, base_R, p_mount, R_mount):
    """(카메라 world 위치, ROS 광학 회전). 흔들림이 없으면 pdet.camera_world 와 같다."""
    base_R = np.asarray(base_R, dtype=float)
    return np.asarray(base_pos, dtype=float) + base_R @ p_mount, base_R @ R_mount @ pdet.WORLD_TO_ROS


def usd_local_from_mount(p_mount, R_mount):
    """USD 카메라 prim 의 base_link 기준 (위치, 쿼터니언 wxyz). 흔들림이 없으면 pdet.usd_local_pose 와 같다."""
    return np.asarray(p_mount, dtype=float), pdet.mat_to_quat_wxyz(R_mount @ pdet.WORLD_TO_USD)


_UP_FLIP = {  # 큐브 자기 축 (번호, 부호) 을 새 +z 로 삼는 회전 S (S @ e_z = 그 축, det +1)
    (2, 1): np.eye(3), (2, -1): np.diag([1.0, -1.0, -1.0]),
    (0, 1): np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]), (0, -1): np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]),
    (1, 1): np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]]), (1, -1): np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]),
}


def up_canonical(R):
    """큐브 회전 R 을 같은 큐브 (대칭) 의 회전 중 자기 +z 가 world 위를 가장 향하는 것으로 바꾼다."""
    R = np.asarray(R, dtype=float)
    i = int(np.argmax(np.abs(R[2])))
    return R @ _UP_FLIP[(i, 1 if R[2, i] >= 0 else -1)]


def cube_corners_world(pos, R, half=HALF):
    """(8, 3) world. 0–3 윗면 (world 위를 향한 면), 4–7 아랫면."""
    return np.asarray(pos, dtype=float) + (half * _SIGNS) @ up_canonical(R).T


def project_cube(K, cam_pos, R_ros, pos, R, half=HALF):
    """꼭짓점 8개의 (화소 (8, 2), 깊이 (8,))."""
    return pdet.project(K, cam_pos, R_ros, cube_corners_world(pos, R, half))


def order_top(uv4):
    """윗면 꼭짓점 4개 화소 (4, 2) → 라벨 순서 번호 (4,). 가장 위 (v 최소, 같으면 u 최소) 부터 화면에서 시계 방향.

    화소 v 가 아래로 커지므로 가운데 기준 atan2(dv, du) 가 커지는 쪽이 화면에서 시계 방향이다."""
    uv4 = np.asarray(uv4, dtype=float)
    c = uv4.mean(axis=0)
    cyc = np.argsort(np.arctan2(uv4[:, 1] - c[1], uv4[:, 0] - c[0]), kind="stable")
    pts = uv4[cyc]
    start = min(range(len(cyc)), key=lambda i: (pts[i, 1], pts[i, 0]))
    return np.roll(cyc, -start)


def in_frame(uv, w=pdet.WIDTH, h=pdet.HEIGHT):
    uv = np.asarray(uv, dtype=float).reshape(-1, 2)
    return (uv[:, 0] >= 0.0) & (uv[:, 0] < w) & (uv[:, 1] >= 0.0) & (uv[:, 1] < h)


def convex_hull(pts):
    """(N, 2) → 볼록 껍질 꼭짓점 (M, 2) (Andrew monotone chain)."""
    p = sorted({(float(a), float(b)) for a, b in np.asarray(pts, dtype=float).reshape(-1, 2)})
    if len(p) <= 2:
        return np.array(p, dtype=float).reshape(-1, 2)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for q in p:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], q) <= 0:
            lower.pop()
        lower.append(q)
    for q in reversed(p):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], q) <= 0:
            upper.pop()
        upper.append(q)
    return np.array(lower[:-1] + upper[:-1], dtype=float)


def clip_rect(poly, w, h):
    """다각형을 [0, w] × [0, h] 안쪽으로 자른다 (Sutherland–Hodgman)."""

    def cut(poly, inside, inter):
        out = []
        for i in range(len(poly)):
            a, b = poly[i - 1], poly[i]
            if inside(b):
                if not inside(a):
                    out.append(inter(a, b))
                out.append(b)
            elif inside(a):
                out.append(inter(a, b))
        return out

    def at_u(u0):
        return lambda a, b: (u0, a[1] + (b[1] - a[1]) * (u0 - a[0]) / (b[0] - a[0]))

    def at_v(v0):
        return lambda a, b: (a[0] + (b[0] - a[0]) * (v0 - a[1]) / (b[1] - a[1]), v0)

    poly = [tuple(map(float, q)) for q in np.asarray(poly, dtype=float).reshape(-1, 2)]
    for inside, inter in ((lambda q: q[0] >= 0.0, at_u(0.0)), (lambda q: q[0] <= w, at_u(float(w))),
                          (lambda q: q[1] >= 0.0, at_v(0.0)), (lambda q: q[1] <= h, at_v(float(h)))):
        if not poly:
            break
        poly = cut(poly, inside, inter)
    return np.array(poly, dtype=float).reshape(-1, 2)


def poly_area(poly):
    poly = np.asarray(poly, dtype=float).reshape(-1, 2)
    if len(poly) < 3:
        return 0.0
    u, v = poly[:, 0], poly[:, 1]
    return 0.5 * abs(float(np.dot(u, np.roll(v, -1)) - np.dot(v, np.roll(u, -1))))


def hull_in_frame(uv, w=pdet.WIDTH, h=pdet.HEIGHT):
    """꼭짓점 투영의 볼록 껍질을 화면으로 자른 (면적 [화소²], 상자 (x0, y0, x1, y1) 또는 None)."""
    poly = clip_rect(convex_hull(uv), w, h)
    if len(poly) < 3:
        return 0.0, None
    return poly_area(poly), (float(poly[:, 0].min()), float(poly[:, 1].min()), float(poly[:, 0].max()), float(poly[:, 1].max()))


def mask_box(m):
    """bool (H, W) → (tight 상자 (x0, y0, x1, y1) 연속 좌표 또는 None, 화소 수)."""
    rows = np.flatnonzero(m.any(axis=1))
    if rows.size == 0:
        return None, 0
    cols = np.flatnonzero(m.any(axis=0))
    return (float(cols[0]), float(rows[0]), float(cols[-1] + 1), float(rows[-1] + 1)), int(np.count_nonzero(m))


def corner_vis(kp, m, inset=VIS_INSET):
    """윗면 꼭짓점 (4, 2) 의 보임 [2·1·0]. m 은 그 큐브의 bool 마스크 (H, W)."""
    h, w = m.shape
    kp = np.asarray(kp, dtype=float)
    c = kp.mean(axis=0)
    out = []
    for p in kp:
        if not in_frame(p, w, h)[0]:
            out.append(0)
            continue
        d = c - p
        n = float(np.linalg.norm(d))
        q = p + (inset * d / n if n > 1e-9 else 0.0)
        col, row = int(math.floor(q[0])), int(math.floor(q[1]))
        out.append(2 if 0 <= row < h and 0 <= col < w and bool(m[row, col]) else 1)
    return out


def label_cube(k, uv, depth, mask):
    """큐브 k 하나의 라벨 dict (일반 타입). uv·depth 는 project_cube 결과, mask 는 (H, W) uint8 (값 = 큐브 번호 + 1)."""
    h, w = mask.shape
    m = mask == (k + 1)
    box, npx = mask_box(m)
    uv, depth = np.asarray(uv, dtype=float), np.asarray(depth, dtype=float)
    front = bool(np.all(depth > 1e-3))
    hull_px, hull_box = hull_in_frame(uv, w, h) if front else (0.0, None)
    occ = min(1.0, max(0.0, 1.0 - npx / hull_px)) if hull_px > 0 else 1.0
    order = order_top(uv[:4])
    kp = uv[:4][order]
    vis = corner_vis(kp, m) if front else [0, 0, 0, 0]
    keep = box is not None and npx >= MIN_PIXELS and 1.0 - occ >= MIN_VISIBLE
    return {"k": int(k), "cls": int(k), "keep": bool(keep), "box": box, "px": int(npx), "hull_px": round(float(hull_px), 2),
            "hull_box": hull_box, "hull_inside": bool(front and np.all(in_frame(uv, w, h))), "occlusion": round(float(occ), 5),
            "kpts": [[round(float(a), 3), round(float(b), 3)] for a, b in kp], "vis": [int(s) for s in vis],
            "order": [int(i) for i in order], "uv": [[round(float(a), 3), round(float(b), 3)] for a, b in uv],
            "depth": [round(float(z), 5) for z in depth]}


def label_frame(K, cam_pos, R_ros, cubes, mask):
    """cubes: [(k, 위치, 회전)] → 큐브별 label_cube dict."""
    return [label_cube(k, *project_cube(K, cam_pos, R_ros, pos, R), mask) for k, pos, R in cubes]


def box_side_err(lab, max_occ=CHECK_MAX_OCC):
    """가림 < max_occ 이고 껍질이 화면 안인 큐브의 (마스크 상자 vs 꼭짓점 8개 투영 상자) 변 차 최대 [px]. 해당 없으면 None."""
    if lab["box"] is None or lab["hull_box"] is None or not lab["hull_inside"] or lab["occlusion"] >= max_occ:
        return None
    return max(abs(a - b) for a, b in zip(lab["box"], lab["hull_box"]))


def cube_motion_mm(prev, cur):
    """두 프레임 사이 큐브 꼭짓점 이동 최대 [mm]. prev·cur: {k: (위치, 회전)}. 둘 다 있는 큐브만 본다 (없으면 0)."""
    mv = [np.linalg.norm(cube_corners_world(*cur[k]) - cube_corners_world(*prev[k]), axis=1).max() for k in cur if k in prev]
    return float(max(mv)) * 1000.0 if mv else 0.0


def corner_mask_dist(lab, m):
    """보임 2 인 윗면 꼭짓점마다 그 큐브 마스크 영역까지 거리 [px] (안이면 0). m 은 bool 마스크 (H, W)."""
    out = []
    for (u, v), s in zip(lab["kpts"], lab["vis"]):
        if s != 2:
            continue
        c0, r0 = int(math.floor(u)), int(math.floor(v))
        r = 4  # 4 px 창 안에서 가장 가까운 마스크 화소 (넘으면 5.0)
        win = m[max(0, r0 - r):r0 + r + 1, max(0, c0 - r):c0 + r + 1]
        rr, cc = np.nonzero(win)
        if rr.size == 0:
            out.append(5.0)
            continue
        cx = cc + max(0, c0 - r) + 0.5  # 화소 가운데
        cy = rr + max(0, r0 - r) + 0.5
        d = np.hypot(np.clip(np.abs(cx - u) - 0.5, 0, None), np.clip(np.abs(cy - v) - 0.5, 0, None))  # 화소 칸까지 거리
        out.append(float(d.min()))
    return out


def _f6(x):
    return f"{min(1.0, max(0.0, float(x))):.6f}"


def yolo_box_vals(box, w=pdet.WIDTH, h=pdet.HEIGHT):
    x0, y0, x1, y1 = box
    return [(x0 + x1) / 2 / w, (y0 + y1) / 2 / h, (x1 - x0) / w, (y1 - y0) / h]


def yolo_pose_line(lab, w=pdet.WIDTH, h=pdet.HEIGHT):
    vals = [_f6(v) for v in yolo_box_vals(lab["box"], w, h)]
    for (u, v), s in zip(lab["kpts"], lab["vis"]):
        vals += ["0.000000", "0.000000", "0"] if s == 0 else [_f6(u / w), _f6(v / h), str(int(s))]
    return f"{int(lab['cls'])} " + " ".join(vals)


def yolo_detect_line(lab, w=pdet.WIDTH, h=pdet.HEIGHT):
    return f"{int(lab['cls'])} " + " ".join(_f6(v) for v in yolo_box_vals(lab["box"], w, h))


def yolo_lines(labels, kind="pose", w=pdet.WIDTH, h=pdet.HEIGHT):
    """넣는 기준을 넘은 라벨만 줄로. kind = pose | detect."""
    fn = yolo_pose_line if kind == "pose" else yolo_detect_line
    return [fn(lab, w, h) for lab in labels if lab["keep"]]


def split_a(tour, n_train=A_SPLIT[0], n_val=A_SPLIT[1]):
    """A 실전 분포 투어 번호 → train | val | test."""
    return "train" if tour < n_train else ("val" if tour < n_train + n_val else "test")


def draw(img_bgr, labels, all_labels=False):
    """상자·클래스·가림·꼭짓점 (번호, 보임은 채운 원, 가림은 빈 원) 을 겹쳐 그린 사본."""
    import cv2

    out = img_bgr.copy()
    for lab in labels:
        if lab["box"] is None or not (lab["keep"] or all_labels):
            continue
        col = CLASS_BGR[lab["cls"] % len(CLASS_BGR)]
        x0, y0, x1, y1 = (int(round(v)) for v in lab["box"])
        cv2.rectangle(out, (x0, y0), (x1 - 1, y1 - 1), col, 1)
        cv2.putText(out, f"{CLASSES[lab['cls']]} occ {lab['occlusion']:.2f}" + ("" if lab["keep"] else " drop"),
                    (x0, max(12, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)
        for i, ((u, v), s) in enumerate(zip(lab["kpts"], lab["vis"])):
            if s == 0:
                continue
            p = (int(round(u)), int(round(v)))
            cv2.circle(out, p, 3, (255, 255, 255) if s == 2 else (0, 0, 0), -1 if s == 2 else 1)
            cv2.putText(out, str(i), (p[0] + 4, p[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def zoom_crops(img_bgr, labels, scale=6, pad=10):
    """넣은 라벨마다 상자 둘레를 scale 배로 키운 조각 (꼭짓점은 키운 좌표에 그려 3 px 어긋남이 보이게)."""
    import cv2

    h, w = img_bgr.shape[:2]
    out = []
    for lab in labels:
        if not lab["keep"]:
            continue
        x0, y0, x1, y1 = lab["box"]
        c0, r0 = max(0, int(x0) - pad), max(0, int(y0) - pad)
        c1, r1 = min(w, int(math.ceil(x1)) + pad), min(h, int(math.ceil(y1)) + pad)
        crop = cv2.resize(img_bgr[r0:r1, c0:c1], ((c1 - c0) * scale, (r1 - r0) * scale), interpolation=cv2.INTER_NEAREST)
        col = CLASS_BGR[lab["cls"] % len(CLASS_BGR)]
        cv2.rectangle(crop, (int((x0 - c0) * scale), int((y0 - r0) * scale)), (int((x1 - c0) * scale) - 1, int((y1 - r0) * scale) - 1), col, 1)
        for i, ((u, v), s) in enumerate(zip(lab["kpts"], lab["vis"])):
            if s == 0:
                continue
            p = (int(round((u - c0) * scale)), int(round((v - r0) * scale)))
            cv2.circle(crop, p, 4, (255, 255, 255) if s == 2 else (0, 0, 0), -1 if s == 2 else 1)
            cv2.putText(crop, str(i), (p[0] + 6, p[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        out.append(crop)
    return out
