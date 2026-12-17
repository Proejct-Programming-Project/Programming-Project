# 직접 만든 운반 물건 (약상자·메스 상자·바이알) 의 겉 그림을 cv2 로 그린다 (영어 글씨·성분명, 같은 설정이면 같은 그림, Kit 없음)
"""운반 물건 늘리기 1단계 (계획 2026-11-30).

- 상자 (약상자·메스 상자). 3×2 칸 그림 (items.ATLAS 순서. 위·아래·앞 / 뒤·왼·오른). 칸마다 그 면의 가로세로 비율로 그린 뒤
  512² 로 늘려 넣는다 (UV 가 칸 전체라 붙이면 비율이 돌아온다). 그림 위쪽 = 면의 +v 방향 (items.box_mesh).
  - 약상자. 흰 바탕, 색 띠, 성분명·함량·개수, 알약 그림, 바코드.
  - 메스 상자. 위 면에 큰 메스 실루엣 (손잡이 + 칼날) 과 "STERILE SCALPEL", 칼날 번호, "10 PCS". 라벨링하는 사람이 약상자와 가를 수 있게.
- 바이알 몸통 둘레 그림 (가로 = 둘레, 세로 = 몸통 높이). 유리 색 바탕에 흰 라벨 띠 (둘레의 85%), 성분명·함량·색 줄.
글씨는 cv2 Hershey 글꼴 (시스템에 한글 글꼴이 없다). 이름은 상표가 아닌 성분명이다.
"""
import os

import numpy as np

CELL = 512
FONT, FONT_B = 0, 2  # cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX


def bgr(rgb):
    return tuple(int(round(255 * float(c))) for c in rgb[::-1])


def _text(img, s, org, scale, color, thick=2, font=FONT_B, center=False):
    import cv2

    if center:
        (w, h), _ = cv2.getTextSize(s, font, scale, thick)
        org = (int(org[0] - w / 2), int(org[1] + h / 2))
    cv2.putText(img, s, (int(org[0]), int(org[1])), font, scale, color, thick, cv2.LINE_AA)


def _fit_scale(s, width, thick=2, font=FONT_B, max_scale=4.0):
    """글씨 s 가 width 화소 안에 들어가는 가장 큰 크기."""
    import cv2

    w = cv2.getTextSize(s, font, 1.0, thick)[0][0]
    return min(max_scale, width / max(w, 1))


def _barcode(img, x0, y0, x1, y1, rng):
    x = x0
    while x < x1:
        w = int(rng.integers(1, 5))
        if rng.random() < 0.55:
            img[y0:y1, x:min(x + w, x1)] = 20
        x += w


def _cell(w_m, h_m):
    """면 크기 (가로, 세로 [m]) 비율의 빈 칸 (긴 쪽 CELL 화소)."""
    k = CELL / max(w_m, h_m)
    return np.full((max(8, int(round(h_m * k))), max(8, int(round(w_m * k))), 3), 245, dtype=np.uint8)


def _scalpel(img, cx, cy, length, color):
    """메스 실루엣 (가로 방향, 오른쪽이 칼날). 손잡이는 끝이 둥근 납작한 막대, 칼날은 등이 곧고 배가 둥근 10번 날 모양."""
    import cv2

    L = length
    hw = 0.05 * L  # 손잡이 반 폭
    x0, x1 = cx - L / 2, cx + 0.12 * L  # 손잡이 시작·끝
    cv2.rectangle(img, (int(x0 + hw), int(cy - hw)), (int(x1), int(cy + hw)), color, -1)
    cv2.circle(img, (int(x0 + hw), int(cy)), int(hw), color, -1, cv2.LINE_AA)
    for k in range(7):  # 손잡이 미끄럼 방지 홈
        xx = int(x0 + 0.10 * L + k * 0.045 * L)
        cv2.line(img, (xx, int(cy - hw * 0.55)), (xx, int(cy + hw * 0.55)), (235, 235, 235), 2)
    t = np.linspace(0.0, 1.0, 16)
    tip = np.array([cx + L / 2, cy - 0.035 * L])
    heel = np.array([x1 + 0.02 * L, cy + 0.075 * L])
    ctrl = np.array([cx + 0.42 * L, cy + 0.10 * L])
    belly = ((1 - t) ** 2)[:, None] * tip + (2 * (1 - t) * t)[:, None] * ctrl + (t ** 2)[:, None] * heel  # 둥근 날 (아래)
    back = np.array([[x1, cy + 0.035 * L], [x1, cy - 0.035 * L], [x1 + 0.10 * L, cy - 0.045 * L]])
    blade = np.vstack([back, belly[:, :]]).astype(np.int32)
    cv2.fillPoly(img, [blade], (200, 200, 205), cv2.LINE_AA)
    cv2.polylines(img, [blade], True, (90, 90, 95), 2, cv2.LINE_AA)


def _pill(img, cx, cy, r, color):
    import cv2

    cv2.ellipse(img, (int(cx), int(cy)), (int(1.8 * r), int(r)), -20, 0, 360, color, -1, cv2.LINE_AA)
    cv2.ellipse(img, (int(cx), int(cy)), (int(1.8 * r), int(r)), -20, 0, 360, (60, 60, 60), 2, cv2.LINE_AA)


def box_faces(v, rng):
    """면 이름 → 그 면 비율로 그린 BGR 그림."""
    import cv2

    L, W, H = (float(x) for x in v["size"])
    a = v["art"]
    col = bgr(a["color"])
    out = {}
    scalpel = v["cls"] == "scalpel_box"
    name = "STERILE SCALPEL" if scalpel else a["name"]
    sub = f"No. {a['blade']}" if scalpel else a["dose"]
    # 위
    img = _cell(L, W)
    h, w = img.shape[:2]
    if scalpel:
        img[: int(0.22 * h)] = col
        _text(img, name, (w / 2, 0.11 * h), _fit_scale(name, 0.9 * w), (255, 255, 255), 2, center=True)
        _scalpel(img, w / 2, 0.52 * h, 0.86 * w, (70, 40, 20) if sum(a["color"]) > 1.2 else col)
        _text(img, sub, (0.05 * w, 0.92 * h), _fit_scale(sub, 0.35 * w), col, 3)
        _text(img, "10 PCS", (0.62 * w, 0.92 * h), _fit_scale("10 PCS", 0.3 * w), (40, 40, 40), 2)
    else:
        img[:, : int(0.08 * w)] = col
        _text(img, name, (0.55 * w, 0.28 * h), _fit_scale(name, 0.8 * w), (30, 30, 30), 2, center=True)
        _text(img, sub, (0.12 * w, 0.62 * h), _fit_scale(sub, 0.4 * w), col, 3)
        _pill(img, 0.78 * w, 0.62 * h, 0.07 * h, col)
        _text(img, f"{a.get('count', 30)} TABLETS", (0.12 * w, 0.88 * h), _fit_scale("30 TABLETS", 0.45 * w, 1, FONT), (60, 60, 60), 1, FONT)
    out["top"] = img
    # 앞·뒤 (L × H)
    for f in ("front", "back"):
        img = _cell(L, H)
        h, w = img.shape[:2]
        img[int(0.75 * h):] = col
        s = f"{name}  {sub}"
        _text(img, s, (w / 2, 0.38 * h), _fit_scale(s, 0.9 * w), (30, 30, 30), 2, center=True)
        if scalpel:
            _scalpel(img, 0.5 * w, 0.62 * h, 0.4 * w, (70, 70, 70))
        out[f] = img
    # 왼·오른 (W × H)
    for f in ("left", "right"):
        img = _cell(W, H)
        h, w = img.shape[:2]
        img[: int(0.2 * h)] = col
        _text(img, sub, (w / 2, 0.55 * h), _fit_scale(sub, 0.8 * w), (30, 30, 30), 2, center=True)
        if f == "right":
            _barcode(img, int(0.1 * w), int(0.75 * h), int(0.9 * w), int(0.93 * h), rng)
        out[f] = img
    # 아래 (L × W)
    img = _cell(L, W)
    h, w = img.shape[:2]
    _barcode(img, int(0.1 * w), int(0.3 * h), int(0.6 * w), int(0.7 * h), rng)
    _text(img, f"LOT {int(rng.integers(10000, 99999))}", (0.65 * w, 0.5 * h), _fit_scale("LOT 00000", 0.3 * w, 1, FONT), (60, 60, 60), 1, FONT)
    out["bottom"] = img
    return out


def box_atlas(v, seed=0):
    """3×2 칸 그림 (BGR, 높이 2·CELL, 폭 3·CELL)."""
    import cv2

    from items import ATLAS

    rng = np.random.default_rng(seed)
    faces = box_faces(v, rng)
    atlas = np.full((2 * CELL, 3 * CELL, 3), 245, dtype=np.uint8)
    for f, (col, row) in ATLAS.items():
        atlas[row * CELL:(row + 1) * CELL, col * CELL:(col + 1) * CELL] = cv2.resize(faces[f], (CELL, CELL), interpolation=cv2.INTER_AREA)
    return atlas


def vial_label(v, seed=0):
    """바이알 몸통 둘레 그림 (BGR, 1024 × 512). 아래 줄이 몸통 바닥 (UV v = 0)."""
    rng = np.random.default_rng(seed)
    a = v["art"]
    img = np.zeros((512, 1024, 3), dtype=np.uint8)
    img[:] = bgr(a["glass"])
    y0, y1 = int(512 * (1 - 0.82)), int(512 * (1 - 0.14))  # 라벨 띠 (몸통 높이의 14–82%)
    x1 = int(0.85 * 1024)
    img[y0:y1, :x1] = 248
    col = bgr(a["color"])
    img[y0:y0 + int(0.12 * (y1 - y0)), :x1] = col
    img[y1 - int(0.10 * (y1 - y0)):y1, :x1] = col
    _text(img, a["name"], (x1 / 2, y0 + 0.36 * (y1 - y0)), _fit_scale(a["name"], 0.8 * x1), (30, 30, 30), 3, center=True)
    _text(img, a["dose"], (0.36 * x1, y0 + 0.66 * (y1 - y0)), _fit_scale(a["dose"], 0.42 * x1), col, 3, center=True)
    _barcode(img, int(0.70 * x1), int(y0 + 0.56 * (y1 - y0)), int(0.95 * x1), int(y0 + 0.80 * (y1 - y0)), rng)
    return img


def write_art(variants, out_dir):
    """직접 만든 변형마다 그림을 <out_dir>/<이름>.png 로 쓴다. 이름 → 경로."""
    import cv2

    os.makedirs(out_dir, exist_ok=True)
    paths = {}
    for v in variants:
        if v.get("kind") not in ("box", "vial"):
            continue
        img = box_atlas(v, seed=v["slot"]) if v["kind"] == "box" else vial_label(v, seed=v["slot"])
        p = os.path.join(out_dir, f"{v['name']}.png")
        cv2.imwrite(p, img)
        paths[v["name"]] = p
    return paths
