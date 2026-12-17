# 물건 라벨 (items-pose4-v1 YOLO 줄) 과 Roboflow COCO 키포인트 JSON 을 서로 바꾸는 도구 (Kit 없음)
"""자동 정답 (answer_key) 을 Roboflow 키포인트 프로젝트에 올리거나, Roboflow 에서 내보낸 COCO 를 우리 형식으로 되돌린다.

- Roboflow 점 이름 (12-01 사용자 설정). 큐브·상자류 0·1·2·3, 주사기 needle (자리 0)·plunger (자리 2), 약통·바이알 cap (자리 0).
  클래스마다 점 수가 달라 YOLO-pose 대신 COCO 를 쓴다 (YOLO-pose 는 모든 클래스의 점 수가 같아야 한다).
- COCO 모양은 Roboflow 내보내기를 따른다. categories 0 번은 묶음 자리 (supercategory "none"), 1–8 이 클래스다.
  keypoints 는 [x, y, v] 를 이어 붙인 한 줄 (화소), skeleton 은 1 부터 센다. v 는 2 보임·1 가림·0 없음 (x·y 도 0).
- 되돌릴 때는 클래스·점을 번호가 아닌 이름으로 맞추고, Roboflow 가 바꾼 파일 이름 (M000123_left_jpg.rf.<해시>.jpg) 을 되돌린다.

쓰기 (pick 폴더에서, CUDA_VISIBLE_DEVICES=""):
    python3 items_coco.py export --root ~/Jazzy/Isaac/data/yolo/pick_items_v1 --out <폴더> [--names M000041_right,...]
        → <폴더>/train/ 에 사진 사본과 _annotations.coco.json (Roboflow 에 폴더째 올린다)
    python3 items_coco.py to-yolo --coco <_annotations.coco.json> --out <라벨 폴더>
"""
import argparse
import glob
import json
import os
import re
import shutil

import items as itm
import pick_detect as pdet

GROUP = "items"  # categories 0 번 (Roboflow 내보내기의 묶음 자리)
KPT_NAMES = {c: ("cap",) if c in ("pill_bottle", "vial") else ("needle", "plunger") if c == "syringe" else ("0", "1", "2", "3")
             for c in itm.CLASSES}
NAME_SLOT = {"0": 0, "1": 1, "2": 2, "3": 3, "needle": 0, "plunger": 2, "cap": 0}
RF_NAME = re.compile(r"^(?P<stem>.+)_(?P<ext>jpe?g|png)\.rf\.[0-9A-Za-z]+\.(?:jpe?g|png)$", re.I)


def slots_of(cls_name):
    return itm.KPT_SLOTS.get(cls_name, (0, 1, 2, 3))


def categories():
    out = [{"id": 0, "name": GROUP, "supercategory": "none"}]
    for i, c in enumerate(itm.CLASSES):
        n = len(KPT_NAMES[c])
        sk = [[1, 2], [2, 3], [3, 4], [4, 1]] if n == 4 else [[1, 2]] if n == 2 else []
        out.append({"id": i + 1, "name": c, "supercategory": GROUP, "keypoints": list(KPT_NAMES[c]), "skeleton": sk})
    return out


def parse_line(line):
    """YOLO 줄 → (클래스, (cx, cy, w, h), [(x, y, v)] × 4). 값은 0–1."""
    v = line.split()
    kp = [(float(v[5 + 3 * k]), float(v[6 + 3 * k]), int(v[7 + 3 * k])) for k in range(4)]
    return int(v[0]), tuple(float(t) for t in v[1:5]), kp


def yolo_to_coco(labels, w=pdet.WIDTH, h=pdet.HEIGHT):
    """labels = [(사진 파일 이름, [YOLO 줄])] → COCO dict. 라벨이 없는 사진도 images 에 넣는다."""
    images, anns = [], []
    for img_id, (fname, lines) in enumerate(labels):
        images.append({"id": img_id, "license": 1, "file_name": fname, "height": h, "width": w})
        for line in lines:
            cls, (cx, cy, bw, bh), kp = parse_line(line)
            name = itm.CLASSES[cls]
            used = slots_of(name)
            if any(kp[s][2] for s in range(4) if s not in used):
                raise ValueError(f"{fname}: {name} 의 안 쓰는 점 자리에 값이 있다 ({line})")
            flat = []
            for s in used:
                x, y, vis = kp[s]
                flat += [round(x * w, 4), round(y * h, 4), vis] if vis else [0, 0, 0]
            box = [round((cx - bw / 2) * w, 4), round((cy - bh / 2) * h, 4), round(bw * w, 4), round(bh * h, 4)]
            anns.append({"id": len(anns), "image_id": img_id, "category_id": cls + 1, "bbox": box,
                         "area": round(box[2] * box[3], 4), "segmentation": [], "iscrowd": 0,
                         "keypoints": flat, "num_keypoints": sum(1 for s in used if kp[s][2])})
    return {"info": {"description": "pick_items_v1 answer key (Isaac Sim auto labels, items-pose4-v1)", "version": "1"},
            "licenses": [{"id": 1, "name": "CC BY 4.0", "url": "https://creativecommons.org/licenses/by/4.0/"}],
            "categories": categories(), "images": images, "annotations": anns}


def original_name(fname):
    """Roboflow 내보내기 이름 (M000123_left_jpg.rf.<해시>.jpg) → M000123_left.jpg. 아니면 그대로."""
    base = os.path.basename(fname)
    m = RF_NAME.match(base)
    return f"{m['stem']}.{m['ext'].lower()}" if m else base


def _fmt(vals):
    return " ".join(f"{min(1.0, max(0.0, t)):.6f}" for t in vals)


def coco_to_yolo(coco):
    """COCO dict → {원래 사진 이름 (확장자 없음): [YOLO 줄]}. 사진 크기는 images 의 width·height 로 나눈다."""
    cats = {c["id"]: c for c in coco["categories"]}
    out, img = {}, {}
    for im in coco["images"]:
        stem = os.path.splitext(original_name(im["file_name"]))[0]
        out.setdefault(stem, [])
        img[im["id"]] = (stem, float(im["width"]), float(im["height"]))
    for a in sorted(coco["annotations"], key=lambda a: a["id"]):
        c = cats[a["category_id"]]
        stem, iw, ih = img[a["image_id"]]
        x, y, bw, bh = a["bbox"]
        kp = [None] * 4
        trip = a.get("keypoints") or []
        for i, name in enumerate(c.get("keypoints", [])):
            px, py, v = trip[3 * i:3 * i + 3]
            if v:
                kp[NAME_SLOT[name]] = (px / iw, py / ih, int(v))
        pts = " ".join("0.000000 0.000000 0" if p is None else f"{_fmt(p[:2])} {p[2]}" for p in kp)
        out[stem].append(f"{itm.CLASSES.index(c['name'])} {_fmt(((x + bw / 2) / iw, (y + bh / 2) / ih, bw / iw, bh / ih))} {pts}")
    return out


def export(root, out_dir, names=None):
    """묶음 사진 (images/part*) 과 answer_key 라벨 → <out_dir>/train/ (사진 사본 + _annotations.coco.json)."""
    paths = {os.path.splitext(os.path.basename(p))[0]: p for p in glob.glob(os.path.join(root, "images", "part*", "*.jpg"))}
    stems = sorted(paths) if not names else list(names)
    missing = [s for s in stems if s not in paths]
    if missing:
        raise FileNotFoundError(f"images/part* 에 없는 사진: {missing[:5]}")
    labels = []
    for s in stems:
        with open(os.path.join(root, "answer_key", "labels", f"{s}.txt")) as f:
            labels.append((f"{s}.jpg", [ln for ln in f.read().split("\n") if ln.strip()]))
    coco = yolo_to_coco(labels)
    dst = os.path.join(out_dir, "train")
    os.makedirs(dst, exist_ok=True)
    for s in stems:
        shutil.copyfile(paths[s], os.path.join(dst, f"{s}.jpg"))
    with open(os.path.join(dst, "_annotations.coco.json"), "w") as f:
        json.dump(coco, f)
    return len(coco["images"]), len(coco["annotations"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--root", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--names", default="", help="쉼표로 나눈 사진 이름 (확장자 없음). 비우면 묶음 사진 전부")
    t = sub.add_parser("to-yolo")
    t.add_argument("--coco", required=True)
    t.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "export":
        n_img, n_ann = export(os.path.expanduser(a.root), os.path.expanduser(a.out), [s for s in a.names.split(",") if s])
        print(f"사진 {n_img}, 라벨 {n_ann} → {os.path.join(a.out, 'train')}")
    else:
        with open(a.coco) as f:
            lab = coco_to_yolo(json.load(f))
        os.makedirs(a.out, exist_ok=True)
        for stem, lines in lab.items():
            with open(os.path.join(a.out, f"{stem}.txt"), "w") as f:
                f.write("\n".join(lines) + ("\n" if lines else ""))
        print(f"사진 {len(lab)}, 라벨 {sum(len(v) for v in lab.values())} → {a.out}")


if __name__ == "__main__":
    main()
