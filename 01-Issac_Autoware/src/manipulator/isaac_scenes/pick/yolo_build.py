# YOLO 데이터셋 만들기 (촬영 원자료 → 라벨·분할 목록·data.yaml·통계·표본·meta, Kit 없음)
"""YOLO 데이터 취득 계획 Y5.

입력은 <root>/capture/{A,B}/{images,masks,raw} 다. 원자료의 카메라 자세·큐브 자세와 마스크로 yolo_labels 를 다시 계산한다
(라벨 규칙이 한곳에 있게). 출력은 <root> 아래에 둔다.
- capture/{A,B}/labels/<fid>_<side>.txt. YOLO-pose (기본) 또는 detect. 라벨이 없으면 빈 파일 (배경 영상).
- train.txt·val.txt·test.txt. 영상 절대 경로 목록. A 는 투어 단위 (yolo_labels.split_a), B 는 모두 train.
  A 에서 같은 집기의 앞 촬영 프레임 대비 큐브가 yolo_labels.MOTION_MM 넘게 움직인 프레임은 목록에서 뺀다
  (렌더가 물리보다 1–2 단계 늦어 움직이는 큐브의 라벨이 영상과 어긋난다, context-notes 11-22).
  ultralytics 는 영상 경로의 images 를 labels 로 바꿔 라벨을 찾는다.
- data.yaml (path, train·val·test, names, kpt_shape, flip_idx), stats.json (개수·분포·판정), samples/ (겹쳐 그린 표본), meta.json.

사용: python3 pick/yolo_build.py --root ~/Jazzy/Isaac/data/yolo/pick_cube3_v1 [--kind pose|detect] [--samples 50]
"""
import argparse
import glob
import hashlib
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pick_detect as pdet  # noqa: E402
import yolo_labels as yl  # noqa: E402

CRITERIA = {"test_images": 1000, "test_instances": 1500, "test_per_class": 300, "val_images": 500, "train_images": 7000,
            "b_empty": (0.05, 0.12), "box_err_p99": 2.0, "box_err_max": 4.0, "corner_frac_2px": 0.99}
# context-notes 2026-11-21 Y5 판정과 Y2 라벨 일치 기준 (결과 전에 고정, 대상은 11-22 사용자 결정으로 가림 < 1%)
HERE = os.path.dirname(os.path.abspath(__file__))


def quat_xyzw_R(q):
    x, y, z, w = map(float, q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def frame_labels(raw, cam, mask):
    """원자료 한 카메라의 라벨 (yolo_labels.label_frame 다시 계산)."""
    cubes = [(c["k"], np.asarray(c["pos"], dtype=float), quat_xyzw_R(c["quat_xyzw"])) for c in raw["cubes"]]
    return yl.label_frame(np.asarray(cam["K"], dtype=float), np.asarray(cam["pos"], dtype=float), np.asarray(cam["R_ros"], dtype=float),
                          cubes, mask)


def key_of(labs):
    """라벨 비교 열쇠 (JSON 을 거치면 tuple 이 list 가 되므로 맞춘다)."""
    return [(int(lb["k"]), bool(lb["keep"]), None if lb["box"] is None else [round(float(v), 6) for v in lb["box"]]) for lb in labs]


def read_mask(path):
    import cv2

    m = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if m is None:
        raise FileNotFoundError(path)
    return m


def pct(xs, lo=5, hi=95):
    return [round(float(np.percentile(xs, lo)), 3), round(float(np.percentile(xs, hi)), 3)] if len(xs) else None


def covers(outer, inner):
    return outer is not None and inner is not None and outer[0] <= inner[0] and outer[1] >= inner[1]


def git_head(path):
    try:
        return subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def build(root, kind="pose", n_samples=50, seed=0, scenario=None, isaac_version_file=None):
    """데이터셋을 만들고 stats dict 를 돌려준다."""
    import cv2

    root = os.path.abspath(os.path.expanduser(root))
    lists = {"train": [], "val": [], "test": []}
    dist = {s: {"short": [], "cu": [], "cv": [], "occ": []} for s in ("A_test", "B")}
    count = {s: {"images": 0, "instances": 0, "empty": 0, "per_class": {n: 0 for n in yl.CLASSES}} for s in ("train", "val", "test")}
    sets = {"A": {"frames": 0, "images": 0, "empty": 0, "phase": {}}, "B": {"frames": 0, "images": 0, "empty": 0, "phase": {}}}
    mism, items = 0, {"A_test": [], "B": []}
    check = {s: {"box_err": [], "corner_d": []} for s in ("A", "B")}  # 넣은 프레임의 라벨 일치 점검 값
    moved, prev_pose = {"A": 0, "B": 0}, {}
    for set_name in ("A", "B"):
        base = os.path.join(root, "capture", set_name)
        raws = sorted(glob.glob(os.path.join(base, "raw", "*.json")))
        if raws:
            os.makedirs(os.path.join(base, "labels"), exist_ok=True)
        for rp in raws:
            raw = json.load(open(rp))
            split = yl.split_a(int(raw["tour"])) if set_name == "A" else "train"
            sets[set_name]["frames"] += 1
            if set_name == "A":  # 파일 이름 순 = 촬영 순. 같은 집기 (투어, 큐브) 안에서만 앞 프레임과 비교한다
                pose = {c["k"]: (np.asarray(c["pos"], dtype=float), quat_xyzw_R(c["quat_xyzw"])) for c in raw["cubes"]}
                pick = (raw["tour"], raw.get("cube"))
                mv = yl.cube_motion_mm(prev_pose[pick], pose) if pick in prev_pose else 0.0
                prev_pose[pick] = pose
                if mv > yl.MOTION_MM:
                    moved[set_name] += 1
                    continue
            sets[set_name]["phase"][raw["phase"]] = sets[set_name]["phase"].get(raw["phase"], 0) + 1
            for cam in raw["cams"]:
                mask = read_mask(os.path.join(base, cam["mask"]))
                labs = frame_labels(raw, cam, mask)
                mism += int(key_of(labs) != key_of(cam["labels"]))  # 촬영 때 계산한 라벨과 같아야 한다
                lines = yl.yolo_lines(labs, kind)
                img = os.path.join(base, cam["img"])
                stem = os.path.splitext(os.path.basename(cam["img"]))[0]
                with open(os.path.join(base, "labels", stem + ".txt"), "w") as f:
                    f.write("".join(line + "\n" for line in lines))
                lists[split].append(img)
                c = count[split]
                c["images"] += 1
                c["instances"] += len(lines)
                c["empty"] += int(not lines)
                sets[set_name]["images"] += 1
                sets[set_name]["empty"] += int(not lines)
                for lb in labs:
                    e = yl.box_side_err(lb)
                    if e is not None:
                        check[set_name]["box_err"].append(e)
                    if lb["keep"]:
                        c["per_class"][yl.CLASSES[lb["cls"]]] += 1
                        check[set_name]["corner_d"] += yl.corner_mask_dist(lb, mask == lb["k"] + 1)
                key = "A_test" if set_name == "A" and split == "test" else ("B" if set_name == "B" else None)
                if key is not None:
                    for lb in labs:
                        if lb["keep"]:
                            x0, y0, x1, y1 = lb["box"]
                            d = dist[key]
                            d["short"].append(min(x1 - x0, y1 - y0))
                            d["cu"].append((x0 + x1) / 2)
                            d["cv"].append((y0 + y1) / 2)
                            d["occ"].append(lb["occlusion"])
                    items[key].append((img, labs))
    for split, paths in lists.items():
        with open(os.path.join(root, f"{split}.txt"), "w") as f:
            f.write("".join(p + "\n" for p in paths))
    data = {"path": root, "train": "train.txt", "val": "val.txt", "test": "test.txt", "names": {i: n for i, n in enumerate(yl.CLASSES)}}
    if kind == "pose":
        data.update(kpt_shape=[4, 3], flip_idx=list(yl.FLIP_IDX))
    with open(os.path.join(root, "data.yaml"), "w") as f:
        import yaml

        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)
    ranges = {k: {m: pct(v) for m, v in d.items()} for k, d in dist.items()}
    cover = {m: covers(ranges["B"][m], ranges["A_test"][m]) for m in ("short", "cu", "cv", "occ")}
    b_empty = sets["B"]["empty"] / sets["B"]["images"] if sets["B"]["images"] else None
    lab_chk = {}
    for s_name, ch in check.items():
        be, cd = ch["box_err"], ch["corner_d"]
        lab_chk[s_name] = {"moved_frames_dropped": moved[s_name],
                           "box_err_px": {"n": len(be), "p99": round(float(np.percentile(be, 99)), 3) if be else None,
                                          "max": round(float(max(be)), 3) if be else None},
                           "corner_mask_dist_px": {"n": len(cd), "frac_le_2": round(float(np.mean(np.array(cd) <= 2.0)), 5) if cd else None}}
    have = [v for v in lab_chk.values() if v["box_err_px"]["n"]]
    t = count["test"]
    ok = {"test_images": t["images"] >= CRITERIA["test_images"], "test_instances": t["instances"] >= CRITERIA["test_instances"],
          "test_per_class": min(t["per_class"].values()) >= CRITERIA["test_per_class"],
          "val_images": count["val"]["images"] >= CRITERIA["val_images"], "train_images": count["train"]["images"] >= CRITERIA["train_images"],
          "cover": all(cover.values()), "b_empty": b_empty is not None and CRITERIA["b_empty"][0] <= b_empty <= CRITERIA["b_empty"][1],
          "label_box_err": bool(have) and all(v["box_err_px"]["p99"] <= CRITERIA["box_err_p99"] and v["box_err_px"]["max"] <= CRITERIA["box_err_max"]
                                              for v in have),
          "label_corner": all(v["corner_mask_dist_px"]["frac_le_2"] >= CRITERIA["corner_frac_2px"]
                              for v in lab_chk.values() if v["corner_mask_dist_px"]["n"])}
    stats = {"kind": kind, "count": count, "sets": sets, "label_check": lab_chk, "ranges_5_95": ranges, "cover": cover,
             "b_empty_ratio": None if b_empty is None else round(b_empty, 4), "label_recompute_mismatch": mism, "pass": ok}
    rng = np.random.default_rng(seed)
    sdir = os.path.join(root, "samples")
    os.makedirs(sdir, exist_ok=True)
    picked = []
    for key in ("A_test", "B"):
        it = items[key]
        for j in sorted(rng.choice(len(it), size=min(n_samples, len(it)), replace=False).tolist()) if it else []:
            img_path, labs = it[j]
            img = cv2.imread(img_path)
            full = cv2.resize(yl.draw(img, labs), (960, 600))
            crops = yl.zoom_crops(img, labs, scale=4)
            strip = np.zeros((600, 480, 3), np.uint8)
            yy = 0
            for cimg in crops:
                h, w = min(cimg.shape[0], 600 - yy), min(cimg.shape[1], 480)
                if h <= 0:
                    break
                strip[yy:yy + h, :w] = cimg[:h, :w]
                yy += h + 4
            name = f"{key}_{os.path.splitext(os.path.basename(img_path))[0]}.jpg"
            cv2.imwrite(os.path.join(sdir, name), np.hstack([full, strip]), [cv2.IMWRITE_JPEG_QUALITY, 90])
            picked.append(name)
    stats["samples"] = picked
    with open(os.path.join(root, "stats.json"), "w") as f:
        json.dump(stats, f, ensure_ascii=False, indent=1)
    scen = scenario or os.path.join(HERE, "..", "config", "deliver_basket_yolo.yaml")
    meta = {"label_rule": yl.LABEL_RULE, "kind": kind, "classes": list(yl.CLASSES), "image_size": [pdet.WIDTH, pdet.HEIGHT],
            "generator_commit": git_head(HERE), "builder": os.path.relpath(os.path.abspath(__file__), os.path.join(HERE, "..", "..")),
            "scenario": os.path.abspath(scen), "scenario_sha256": hashlib.sha256(open(scen, "rb").read()).hexdigest() if os.path.exists(scen) else None,
            "isaac_version": open(isaac_version_file).read().strip() if isaac_version_file and os.path.exists(isaac_version_file) else None,
            "a_split_tours": list(yl.A_SPLIT), "sample_seed": seed,
            "capture_summary": {s: json.load(open(p)) for s in ("A", "B")
                                for p in [os.path.join(root, "capture", s, "capture_summary.json")] if os.path.exists(p)}}
    with open(os.path.join(root, "meta.json"), "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    return stats


def main():
    ap = argparse.ArgumentParser(description="YOLO 데이터셋 만들기 (촬영 원자료 → 라벨·분할·data.yaml·통계·표본·meta)")
    ap.add_argument("--root", required=True)
    ap.add_argument("--kind", choices=("pose", "detect"), default="pose")
    ap.add_argument("--samples", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scenario", default=None)
    ap.add_argument("--isaac-version", default=os.path.expanduser("~/Jazzy/Isaac/IsaacSim_6.1.0/VERSION"))
    a = ap.parse_args()
    s = build(a.root, a.kind, a.samples, a.seed, a.scenario, a.isaac_version)
    print(json.dumps({k: s[k] for k in ("count", "b_empty_ratio", "cover", "label_check", "label_recompute_mismatch", "pass")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
