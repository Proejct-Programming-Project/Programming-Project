# 장애물 사진 촬영 (빈 공간·병원) 의 Kit 없는 기하: 클래스 표, 장애물 자리·카메라 자세 뽑기, 인스턴스 마스크 → 상자·YOLO 줄, 라벨링 안내, 겹쳐 그리기
"""장애물 라벨링용 사진 촬영 (2026-11-29 무인 런 ②, 계획 D5–D8).

사진은 애들이 손으로 라벨링한다. 자동 정답 (상자·마스크) 은 answer_key/ 에 따로 두어 나중에 채점에 쓴다.
- 자리. 영역 사각형 (방·복도·로비, 빈 공간은 큰 사각형) 안에서 장애물 원 (반지름 = 바닥 투영 반대각) 이 막힌 사각형
  (벽·칸막이·기존 가구 바닥 투영) 과 서로를 피하게 놓는다.
- 카메라. 로봇 앞 카메라 시점 (높이·아래 숙임·수평 화각은 설정) 이 장애물 무리를 바라본다. 시선은 무리 중심에서 yaw 를
  흔들어 장애물이 늘 가운데 있지 않게 한다. USD 카메라는 −Z 를 보고 +Y 가 위다.
- 정답. instance_segmentation 의 id → prim 경로를 장애물 뿌리 경로 (같거나 그 아래) 로 묶어 물체별 화소·tight 상자를 낸다.
"""
import argparse
import glob
import json
import math
import os

import numpy as np

CLASSES = ("wheelchair", "bed", "gurney", "cart", "chair", "trash_can", "wet_floor_sign", "water_dispenser", "person")
CLASS_KO = {
    "wheelchair": "휠체어", "bed": "침대", "gurney": "들것 (바퀴 달린 이동 침대)", "cart": "카트 (공급 카트·가스 카트)",
    "chair": "의자 (대기 의자·벤치 포함)", "trash_can": "휴지통", "wet_floor_sign": "젖은 바닥 표지판", "water_dispenser": "정수기", "person": "사람",
}


def shrink(rect, m):
    """(x0, x1, y0, y1) 을 안쪽으로 m 만큼. 너무 좁으면 None."""
    x0, x1, y0, y1 = rect
    r = (x0 + m, x1 - m, y0 + m, y1 - m)
    return r if r[0] < r[1] and r[2] < r[3] else None


def circle_hits_rect(x, y, r, rect):
    """원 (x, y, r) 이 축정렬 사각형 (x0, x1, y0, y1) 과 겹치면 True."""
    x0, x1, y0, y1 = rect
    dx = max(x0 - x, 0.0, x - x1)
    dy = max(y0 - y, 0.0, y - y1)
    return dx * dx + dy * dy < r * r


def sample_layout(rng, region, radii, occupied=(), gap=0.15, tries=300):
    """radii 개수만큼 장애물 자리 [(x, y, yaw_deg)] 를 뽑는다. 못 놓으면 None.

    영역 안쪽 (반지름만큼), 막힌 사각형·앞서 놓은 장애물과 gap 이상 떨어진다.
    """
    placed = []
    for r in radii:
        inner = shrink(region, r)
        if inner is None:
            return None
        for _ in range(tries):
            x, y = rng.uniform(inner[0], inner[1]), rng.uniform(inner[2], inner[3])
            if any(circle_hits_rect(x, y, r + gap, o) for o in occupied):
                continue
            if any(math.hypot(x - px, y - py) < r + pr + gap for (px, py, _), pr in zip(placed, radii)):
                continue
            placed.append((float(x), float(y), float(rng.uniform(0.0, 360.0))))
            break
        else:
            return None
    return placed


def sample_camera(rng, region, placed, radii, occupied, cam, tries=300):
    """장애물 무리를 바라보는 카메라 (위치 [x, y, z], yaw_deg, pitch_down_deg). 못 놓으면 None.

    cam 키: height [lo, hi], pitch_down_deg [lo, hi], dist [lo, hi] (무리 중심까지 바닥 거리), yaw_jitter_deg, body_r (카메라 몸 반지름).
    카메라 자리는 영역 안, 막힌 곳·장애물 원 밖이다.
    """
    cx = float(np.mean([p[0] for p in placed]))
    cy = float(np.mean([p[1] for p in placed]))
    br = float(cam.get("body_r", 0.25))
    inner = shrink(region, br)
    if inner is None:
        return None
    for _ in range(tries):
        d = rng.uniform(*cam["dist"])
        a = rng.uniform(-math.pi, math.pi)
        x, y = cx + d * math.cos(a), cy + d * math.sin(a)
        if not (inner[0] <= x <= inner[1] and inner[2] <= y <= inner[3]):
            continue
        if any(circle_hits_rect(x, y, br, o) for o in occupied):
            continue
        if any(math.hypot(x - px, y - py) < pr + br for (px, py, _), pr in zip(placed, radii)):
            continue
        yaw = math.degrees(math.atan2(cy - y, cx - x)) + rng.uniform(-1.0, 1.0) * cam.get("yaw_jitter_deg", 0.0)
        return [float(x), float(y), float(rng.uniform(*cam["height"]))], float(yaw), float(rng.uniform(*cam["pitch_down_deg"]))
    return None


def camera_rotation(yaw_deg, pitch_down_deg):
    """USD 카메라 (−Z 를 보고 +Y 가 위) 의 world 회전 행렬 [3, 3] (열 = 카메라 x·y·z 축)."""
    yw, pt = math.radians(yaw_deg), math.radians(pitch_down_deg)
    f = np.array([math.cos(pt) * math.cos(yw), math.cos(pt) * math.sin(yw), -math.sin(pt)])  # 보는 방향
    right = np.cross(f, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, f)
    return np.stack([right, up, -f], axis=1)


def quat_wxyz(R):
    """회전 행렬 → 사원수 (w, x, y, z), w ≥ 0."""
    R = np.asarray(R, dtype=float)
    w = math.sqrt(max(0.0, 1.0 + R[0, 0] + R[1, 1] + R[2, 2])) / 2.0
    x = math.copysign(math.sqrt(max(0.0, 1.0 + R[0, 0] - R[1, 1] - R[2, 2])) / 2.0, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1.0 - R[0, 0] + R[1, 1] - R[2, 2])) / 2.0, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1.0 - R[0, 0] - R[1, 1] + R[2, 2])) / 2.0, R[1, 0] - R[0, 1])
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


def focal_for_hfov(hfov_deg, h_aperture=20.0):
    """수평 화각 → USD focalLength (horizontalAperture 와 같은 단위)."""
    return h_aperture / 2.0 / math.tan(math.radians(hfov_deg) / 2.0)


def project(K, R, t, p):
    """world 점 p 를 카메라 (회전 R 열 = 카메라 축, 위치 t) 로 투영 → (u, v, 깊이). OpenCV 화소 규약 (u 오른쪽, v 아래)."""
    pc = np.asarray(R).T @ (np.asarray(p, dtype=float) - np.asarray(t, dtype=float))  # USD 카메라 좌표 (x 오른쪽, y 위, −z 앞)
    z = -pc[2]
    return K[0, 0] * pc[0] / z + K[0, 2], -K[1, 1] * pc[1] / z + K[1, 2], z


def intrinsics(w, h, hfov_deg):
    fx = w / 2.0 / math.tan(math.radians(hfov_deg) / 2.0)
    return np.array([[fx, 0.0, w / 2.0], [0.0, fx, h / 2.0], [0.0, 0.0, 1.0]])


def match_root(path, roots):
    """prim 경로가 장애물 뿌리 (같거나 그 아래) 면 그 뿌리, 아니면 None. 뿌리가 겹치면 가장 긴 것."""
    path = str(path)
    best = None
    for r in roots:
        if (path == r or path.startswith(r + "/")) and (best is None or len(r) > len(best)):
            best = r
    return best


def instance_objects(seg, id_to_path, roots):
    """instance seg (H, W) + {id: prim 경로} + {뿌리: 클래스} → (물체 목록, 마스크 uint8 값 = 물체 번호 + 1).

    물체 = {root, cls, px, box [x0, y0, x1, y1] (x1·y1 은 마지막 화소 + 1)}. 뿌리 이름 순으로 번호를 준다 (254 개까지).
    """
    seg = np.asarray(seg)
    by_root = {}
    for i, path in id_to_path.items():
        r = match_root(path, roots)
        if r is not None:
            by_root.setdefault(r, []).append(int(i))
    objs, mask = [], np.zeros(seg.shape, dtype=np.uint8)
    for k, r in enumerate(sorted(by_root)[:254]):
        m = np.isin(seg, by_root[r])
        n = int(m.sum())
        if n == 0:
            continue
        ys, xs = np.nonzero(m)
        mask[m] = len(objs) + 1
        objs.append({"root": r, "cls": roots[r], "px": n,
                     "box": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]})
    return objs, mask


def yolo_line(cls, box, w, h):
    """클래스 이름·상자 [x0, y0, x1, y1] → YOLO detect 한 줄 (값 0–1, 소수 6자리)."""
    x0, y0, x1, y1 = box
    return f"{CLASSES.index(cls)} {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}"


def guide_text(min_px):
    """애들에게 줄 한국어 라벨링 안내 (한 장)."""
    rows = "\n".join(f"{i}. {c} — {CLASS_KO[c]}" for i, c in enumerate(CLASSES))
    return f"""장애물 라벨링 안내

이 사진들은 병원 안을 돌아다니는 로봇의 앞 카메라 높이에서 찍었습니다.
사진마다 아래 9가지 장애물을 찾아 상자 (사각형) 를 그려 주세요.

클래스 (번호 — 이름)
{rows}

규칙
1. 보이는 부분만 꼭 맞게 감쌉니다. 가려진 부분을 짐작해서 크게 그리지 않습니다.
2. 화면 가장자리에 잘린 물체도 보이는 부분만 그립니다.
3. 너무 작아서 무엇인지 알아보기 어려운 것 (대략 손톱만 한 것, 약 {min_px} 화소 미만) 은 그리지 않습니다.
4. 같은 종류가 여러 개면 하나씩 따로 그립니다. 겹쳐 있어도 따로 그립니다.
5. 앉는 가구는 한 사람 의자든 여러 칸 대기 의자·벤치든 모두 '의자' 로 그립니다.
   책상·캐비닛·선반·벽·문·탁자는 장애물 클래스가 아니므로 그리지 않습니다.
6. 침대는 일반 침대 2종을 모두 '침대' 로, 바퀴 달린 이동 침대는 '들것' 으로 그립니다.
7. 카트는 공급 카트와 가스통 카트를 모두 '카트' 로 그립니다.
8. 헷갈리면 그리지 말고 사진 이름을 적어 두었다가 물어보세요.

저장 형식은 YOLO (사진 이름과 같은 .txt, 한 줄에 '클래스 번호 가운데x 가운데y 폭 높이', 값은 사진 크기로 나눈 0–1) 입니다.
"""


PALETTE = [(230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48), (145, 30, 180), (70, 240, 240), (240, 50, 230),
           (128, 128, 0)]  # 클래스 순서 (RGB)


def draw_boxes(img_rgb, objs, min_px):
    """사진 위에 정답 상자와 클래스 이름 (보이는 화소 min_px 이상만) 을 그린 사본 (RGB)."""
    import cv2

    out = np.ascontiguousarray(np.asarray(img_rgb, dtype=np.uint8).copy())
    for o in objs:
        if o["px"] < min_px:
            continue
        col = PALETTE[CLASSES.index(o["cls"])]
        x0, y0, x1, y1 = o["box"]
        cv2.rectangle(out, (x0, y0), (x1 - 1, y1 - 1), col, 2)
        cv2.putText(out, f"{o['cls']} {o['px']}", (x0 + 2, max(14, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
    return out


def main():
    """overlay: <mode 폴더> 의 사진 n 장에 정답을 그려 samples/ 에 쓴다. stats: 정답지에서 클래스별 인스턴스·사진 수."""
    import cv2

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("overlay", "stats"))
    ap.add_argument("root", help="<out>/<mode> 폴더 (images/, answer_key/)")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--min-px", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    raws = sorted(glob.glob(os.path.join(a.root, "answer_key", "raw", "*.json")))
    if a.cmd == "stats":
        inst, per = {c: 0 for c in CLASSES}, []
        for p in raws:
            objs = [o for o in json.load(open(p))["objects"] if o["px"] >= a.min_px]
            per.append(len(objs))
            for o in objs:
                inst[o["cls"]] += 1
        print(json.dumps({"images": len(raws), "instances": inst, "objects_per_image": round(float(np.mean(per)), 3) if per else 0.0,
                          "images_without_objects": int(sum(n == 0 for n in per))}, ensure_ascii=False))
        return
    rng = np.random.default_rng(a.seed)
    pick = sorted(rng.choice(len(raws), size=min(a.n, len(raws)), replace=False)) if raws else []
    os.makedirs(os.path.join(a.root, "samples"), exist_ok=True)
    for k in pick:
        raw = json.load(open(raws[k]))
        img = cv2.imread(os.path.join(a.root, "images", raw["id"] + ".jpg"))[..., ::-1]
        cv2.imwrite(os.path.join(a.root, "samples", raw["id"] + ".jpg"), draw_boxes(img, raw["objects"], a.min_px)[..., ::-1])
    print(f"overlay {len(pick)} -> {os.path.join(a.root, 'samples')}")


if __name__ == "__main__":
    main()
