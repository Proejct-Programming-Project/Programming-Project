# 물건 YOLO 평가 (test 분할 상자·pose mAP, 클래스 혼동·헷갈리는 짝, 점 오차, 정답 대 예측 그림, 판정)
"""items_yolo_split.py 분할의 test 에서 학습한 가중치를 잰다 (12-02 계획 A, 판정은 context-notes 같은 날 절).

- Ultralytics val (split=test) 로 상자·pose mAP50·mAP50-95, 클래스별 상자 AP50, 혼동 행렬.
- 사진마다 예측 (conf 0.25) 을 정답과 짝짓는다 (같은 클래스, IoU ≥ 0.5, IoU 큰 순). 짝지은 라벨의 점 오차를 정답 보임 2 (보임) 와
  1 (가림) 으로 나눠 클래스별로 잰다. 쓰지 않는 점 자리 (items.KPT_SLOTS) 는 빼고 잰다.
- 정답 (얇은 초록) 대 예측 (굵은 클래스 색, 점 번호) 을 겹쳐 그린 사진 12장과 4 × 3 모음 그림. 위 띠에 영어로 지표.
판정. 상자 mAP50 ≥ 0.90, pose mAP50 ≥ 0.80, 클래스 혼동 ≤ 2%, 클래스마다 상자 AP50 ≥ 0.85, 보이는 점 오차 중앙값 ≤ 3 px.

쓰기: ~/Jazzy/Isaac/venvs/yolo/bin/python items_yolo_eval.py --data <yolo/data.yaml> --weights <best.pt> --out <폴더> [--tag items_y1]
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import items as itm  # noqa: E402

CRITERIA = {"box_map50": 0.90, "pose_map50": 0.80, "class_confusion": 0.02, "class_ap50": 0.85, "kp_visible_median_px": 3.0}
PAIRS = (("pill_bottle", "vial"), ("medicine_box", "scalpel_box"))
CONF = 0.25
CLASS_BGR = ((40, 40, 230), (60, 200, 60), (230, 120, 40), (0, 165, 255), (200, 60, 200), (255, 220, 0), (0, 230, 230), (130, 0, 255))


def parse_gt(line, w, h):
    """YOLO-pose 줄 → (클래스, 상자 xyxy 화소, 점 (4, 3) 화소·보임)."""
    v = [float(t) for t in line.split()]
    cx, cy, bw, bh = v[1] * w, v[2] * h, v[3] * w, v[4] * h
    kp = np.array(v[5:17], dtype=float).reshape(4, 3)
    kp[:, 0] *= w
    kp[:, 1] *= h
    return int(v[0]), np.array([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2]), kp


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def match(gts, pboxes, pcls, thr=0.5):
    """정답 [(cls, box, kp)] 와 예측 상자·클래스 → [(정답 i, 예측 j)]. 같은 클래스끼리 IoU 큰 순으로 하나씩."""
    cand = sorted(((iou(g[1], pb), i, j) for i, g in enumerate(gts) for j, (pb, pc) in enumerate(zip(pboxes, pcls)) if pc == g[0]),
                  reverse=True)
    used_g, used_p, out = set(), set(), []
    for v, i, j in cand:
        if v < thr or i in used_g or j in used_p:
            continue
        used_g.add(i)
        used_p.add(j)
        out.append((i, j))
    return sorted(out)


def kp_errors(gt_cls, gt_kp, pred_xy):
    """짝 하나의 점 오차 → {"visible": [...], "occluded": [...]} (쓰는 자리만, 정답 보임 2·1)."""
    out = {"visible": [], "occluded": []}
    for s in itm.KPT_SLOTS.get(itm.CLASSES[gt_cls], (0, 1, 2, 3)):
        vis = int(round(gt_kp[s, 2]))
        if vis:
            out["visible" if vis == 2 else "occluded"].append(float(np.hypot(*(pred_xy[s] - gt_kp[s, :2]))))
    return out


def stats(xs):
    return {"n": len(xs), "median": round(float(np.median(xs)), 3) if xs else None, "p90": round(float(np.percentile(xs, 90)), 3) if xs else None}


def pick_overlays(gt_classes, n=12):
    """{사진: 정답 클래스 목록} → n 장. 아직 안 나온 클래스를 많이 더하는 사진부터, 같으면 라벨 많은 순·이름 순."""
    left, seen, out = dict(gt_classes), set(), []
    while left and len(out) < n:
        best = min(left, key=lambda k: (-len(set(left[k]) - seen), -len(left[k]), k))
        out.append(best)
        seen |= set(left.pop(best))
    return out


def confusion_summary(block):
    """혼동 행렬 블록 [예측, 정답] (배경 뺌) → 혼동률과 헷갈리는 짝 개수."""
    block = np.asarray(block, dtype=float)
    tot = block.sum()
    res = {"class_confusion": float((tot - np.trace(block)) / tot) if tot else None}
    for a, b in PAIRS:
        ia, ib = itm.CLASSES.index(a), itm.CLASSES.index(b)
        res[f"{a}<->{b}"] = int(block[ia, ib] + block[ib, ia])
    return res


def judge(res):
    ap = res["per_class_box_ap50"]
    kv = res["kp_err_px"]["all"]["visible"]["median"]
    return {"box_map50": res["box_map50"] >= CRITERIA["box_map50"], "pose_map50": res["pose_map50"] >= CRITERIA["pose_map50"],
            "class_confusion": res["confusion"]["class_confusion"] is not None and res["confusion"]["class_confusion"] <= CRITERIA["class_confusion"],
            "class_ap50": min(ap.values()) >= CRITERIA["class_ap50"],
            "kp_visible_median": kv is not None and kv <= CRITERIA["kp_visible_median_px"]}


def draw(img, gts, pboxes, pcls, pkp, band):
    import cv2

    out = img.copy()
    for c, b, kp in gts:
        cv2.rectangle(out, tuple(int(v) for v in b[:2]), tuple(int(v) for v in b[2:]), (0, 255, 0), 1)
        for s, (x, y, vis) in enumerate(kp):
            if vis:
                cv2.circle(out, (int(x), int(y)), 3, (0, 255, 0), 1)
    for b, c, kp in zip(pboxes, pcls, pkp):
        col = CLASS_BGR[int(c) % len(CLASS_BGR)]
        cv2.rectangle(out, tuple(int(v) for v in b[:2]), tuple(int(v) for v in b[2:]), col, 3)
        cv2.putText(out, itm.CLASSES[int(c)], (int(b[0]), max(16, int(b[1]) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)
        for s in itm.KPT_SLOTS.get(itm.CLASSES[int(c)], (0, 1, 2, 3)):
            x, y = kp[s]
            cv2.circle(out, (int(x), int(y)), 5, col, -1, cv2.LINE_AA)
            cv2.putText(out, str(s), (int(x) + 6, int(y) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.rectangle(out, (0, 0), (out.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(out, band, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="items_y1")
    ap.add_argument("--imgsz", type=int, default=1280)
    a = ap.parse_args()
    import cv2
    from ultralytics import YOLO

    os.makedirs(os.path.join(a.out, "overlays"), exist_ok=True)
    root = os.path.dirname(os.path.abspath(a.data))
    m = YOLO(a.weights)
    r = m.val(data=a.data, split="test", imgsz=a.imgsz, batch=8, plots=True, project=a.out, name="val_test", exist_ok=True)
    cm = np.asarray(r.confusion_matrix.matrix)  # [예측, 정답], 마지막 행·열 = 배경
    nc = cm.shape[0] - 1
    ap50 = [float(x) for x in r.box.ap50]
    res = {"tag": a.tag, "weights": a.weights, "box_map50": float(r.box.map50), "box_map50_95": float(r.box.map),
           "pose_map50": float(r.pose.map50), "pose_map50_95": float(r.pose.map),
           "per_class_box_ap50": {itm.CLASSES[int(c)]: round(v, 4) for c, v in zip(r.box.ap_class_index, ap50)},
           "confusion": confusion_summary(cm[:nc, :nc]), "confusion_matrix": cm.tolist()}
    imgs = sorted(glob.glob(os.path.join(root, "images", "test", "*.jpg")))
    errs = {c: {"visible": [], "occluded": []} for c in itm.CLASSES}
    hit = {c: [0, 0] for c in itm.CLASSES}
    preds, gt_cls = {}, {}
    for i in range(0, len(imgs), 16):
        batch = imgs[i:i + 16]
        for path, p in zip(batch, m.predict(batch, imgsz=a.imgsz, conf=CONF, verbose=False)):
            h, w = p.orig_shape
            stem = os.path.splitext(os.path.basename(path))[0]
            with open(os.path.join(root, "labels", "test", f"{stem}.txt")) as f:
                gts = [parse_gt(ln, w, h) for ln in f if ln.strip()]
            pb = p.boxes.xyxy.cpu().numpy() if p.boxes is not None else np.zeros((0, 4))
            pc = p.boxes.cls.cpu().numpy().astype(int) if p.boxes is not None else np.zeros(0, int)
            pk = p.keypoints.xy.cpu().numpy() if p.keypoints is not None else np.zeros((0, 4, 2))
            pairs = match(gts, pb, pc)
            for g in gts:
                hit[itm.CLASSES[g[0]]][1] += 1
            for gi, pj in pairs:
                c = itm.CLASSES[gts[gi][0]]
                hit[c][0] += 1
                e = kp_errors(gts[gi][0], gts[gi][2], pk[pj])
                errs[c]["visible"] += e["visible"]
                errs[c]["occluded"] += e["occluded"]
            preds[stem] = (path, gts, pb, pc, pk)
            gt_cls[stem] = [g[0] for g in gts]
    allv = [x for c in itm.CLASSES for x in errs[c]["visible"]]
    allo = [x for c in itm.CLASSES for x in errs[c]["occluded"]]
    res["recall_iou50_conf25"] = {c: {"hit": h_, "n": n_, "recall": round(h_ / n_, 4) if n_ else None} for c, (h_, n_) in hit.items()}
    res["kp_err_px"] = {"all": {"visible": stats(allv), "occluded": stats(allo)},
                        **{c: {"visible": stats(errs[c]["visible"]), "occluded": stats(errs[c]["occluded"])} for c in itm.CLASSES}}
    res["criteria"] = CRITERIA
    res["pass"] = judge(res)
    band = (f"{a.tag} | box mAP50 {res['box_map50']:.3f} | pose mAP50 {res['pose_map50']:.3f} | "
            f"confusion {100 * (res['confusion']['class_confusion'] or 0):.1f}% | kp med {res['kp_err_px']['all']['visible']['median']} px")
    tiles = []
    for stem in pick_overlays(gt_cls):
        path, gts, pb, pc, pk = preds[stem]
        im = draw(cv2.imread(path), gts, pb, pc, pk, f"{stem}  {band}")
        cv2.imwrite(os.path.join(a.out, "overlays", f"{stem}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 90])
        tiles.append(cv2.resize(im, (640, 400)))
    if tiles:
        while len(tiles) % 3:
            tiles.append(np.zeros_like(tiles[0]))
        grid = np.vstack([np.hstack(tiles[k:k + 3]) for k in range(0, len(tiles), 3)])
        cv2.imwrite(os.path.join(a.out, f"{a.tag}_test_grid.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 88])
    with open(os.path.join(a.out, "eval.json"), "w") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print(json.dumps({k: res[k] for k in ("box_map50", "pose_map50", "per_class_box_ap50", "confusion", "pass")}, ensure_ascii=False))
    print("visible kp", res["kp_err_px"]["all"]["visible"], "occluded kp", res["kp_err_px"]["all"]["occluded"])


if __name__ == "__main__":
    main()
