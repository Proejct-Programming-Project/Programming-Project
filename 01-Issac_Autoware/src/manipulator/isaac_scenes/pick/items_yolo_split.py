# 물건 YOLO 학습 분할 만들기 (묶음 사진 + answer_key 라벨 → 장면 단위 train·val·test 사본과 data.yaml, Kit 없음)
"""pick_items_v1 의 라벨링 사진 1,000장 (images/part*) 과 자동 정답 (answer_key/labels, items-pose4-v1) 으로 YOLO-pose 학습 폴더를 만든다.

- 같은 장면의 두 장 (M000123_left·M000123_right) 은 같은 쪽에 둔다. 장면을 seed 로 섞어 test·val·train 순으로 자른다.
- 사진과 라벨은 사본이다 (symlink 를 쓰지 않는다). 라벨 0개 사진은 빈 .txt 로 두어 배경 사진이 된다.
- 출력 <out>/images/{train,val,test}, <out>/labels/{train,val,test}, data.yaml, split.json (장면 목록·개수).

쓰기 (pick 폴더에서): python3 items_yolo_split.py --root ~/Jazzy/Isaac/data/yolo/pick_items_v1 [--val 50 --test 50 --seed 0]
"""
import argparse
import glob
import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import items as itm  # noqa: E402

SPLITS = ("train", "val", "test")
N_FIELDS = 5 + 3 * 4  # 클래스, 상자 4, 점 4 × (x, y, v)


def scene_of(stem):
    """M000123_left → M000123."""
    return stem.rsplit("_", 1)[0]


def split_scenes(scenes, n_val, n_test, seed=0):
    """장면 목록 → {split: [장면]}. 이름 순으로 놓고 seed 로 섞어 test·val·train 으로 자른다."""
    order = sorted(scenes)
    if n_val + n_test >= len(order):
        raise ValueError(f"장면 {len(order)} 개로 val {n_val} + test {n_test} 를 뗄 수 없다")
    sh = [order[i] for i in np.random.default_rng(seed).permutation(len(order))]
    return {"test": sorted(sh[:n_test]), "val": sorted(sh[n_test:n_test + n_val]), "train": sorted(sh[n_test + n_val:])}


def read_label(path):
    """answer_key 라벨 → 줄 목록 (줄마다 칸 수 확인)."""
    with open(path) as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    for ln in lines:
        if len(ln.split()) != N_FIELDS:
            raise ValueError(f"{path}: 칸 수가 {N_FIELDS} 가 아니다 ({ln})")
    return lines


def build(root, out=None, n_val=50, n_test=50, seed=0, overwrite=False):
    out = out or os.path.join(root, "yolo")
    imgs = {os.path.splitext(os.path.basename(p))[0]: p for p in glob.glob(os.path.join(root, "images", "part*", "*.jpg"))}
    if not imgs:
        raise FileNotFoundError(f"{root}/images/part* 에 사진이 없다")
    for d in ("images", "labels"):
        if os.path.exists(os.path.join(out, d)):
            if not overwrite:
                raise FileExistsError(f"{out}/{d} 가 이미 있다 (--overwrite 로 다시 만든다)")
            shutil.rmtree(os.path.join(out, d))
    parts = split_scenes({scene_of(s) for s in imgs}, n_val, n_test, seed)
    where = {sc: sp for sp, scs in parts.items() for sc in scs}
    cnt = {sp: {"images": 0, "labels": 0, "empty": 0, "per_class": {c: 0 for c in itm.CLASSES}} for sp in SPLITS}
    for sp in SPLITS:
        os.makedirs(os.path.join(out, "images", sp))
        os.makedirs(os.path.join(out, "labels", sp))
    for stem in sorted(imgs):
        sp = where[scene_of(stem)]
        lines = read_label(os.path.join(root, "answer_key", "labels", f"{stem}.txt"))
        shutil.copyfile(imgs[stem], os.path.join(out, "images", sp, f"{stem}.jpg"))
        with open(os.path.join(out, "labels", sp, f"{stem}.txt"), "w") as f:
            f.write("".join(ln + "\n" for ln in lines))
        c = cnt[sp]
        c["images"] += 1
        c["labels"] += len(lines)
        c["empty"] += int(not lines)
        for ln in lines:
            c["per_class"][itm.CLASSES[int(ln.split()[0])]] += 1
    with open(os.path.join(out, "data.yaml"), "w") as f:
        f.write("# pick_items_v1 자동 정답 (items-pose4-v1) 학습 분할. items_yolo_split.py 가 만든다\n")
        f.write(f"path: {out}\ntrain: images/train\nval: images/val\ntest: images/test\n")
        f.write("names:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(itm.CLASSES)))
        f.write(f"kpt_shape: [4, 3]\nflip_idx: {list(itm.FLIP_IDX)}\n")
    info = {"root": root, "seed": seed, "label_rule": itm.KPT_RULE, "scenes": parts, "counts": cnt}
    with open(os.path.join(out, "split.json"), "w") as f:
        json.dump(info, f, indent=1, ensure_ascii=False)
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--val", type=int, default=50, help="val 장면 수")
    ap.add_argument("--test", type=int, default=50, help="test 장면 수")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    root = os.path.expanduser(a.root)
    info = build(root, os.path.expanduser(a.out) if a.out else None, a.val, a.test, a.seed, a.overwrite)
    print(json.dumps({sp: {k: v for k, v in c.items()} for sp, c in info["counts"].items()}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
