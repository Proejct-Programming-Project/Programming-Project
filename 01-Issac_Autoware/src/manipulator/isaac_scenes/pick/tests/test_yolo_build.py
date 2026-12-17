# YOLO 데이터셋 만들기 (pick/yolo_build.py) 시험: 가짜 원자료로 폴더·목록·data.yaml·라벨 줄 수·meta 키, 다시 만들면 라벨 바이트 같음
# 실행: CUDA_VISIBLE_DEVICES="" python3 tests/test_yolo_build.py (pick 폴더에서)
import glob
import json
import math
import os
import shutil
import sys
import tempfile

import cv2
import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import pick_detect as pdet  # noqa: E402
import yolo_build as yb  # noqa: E402
import yolo_labels as yl  # noqa: E402

W, H = pdet.WIDTH, pdet.HEIGHT
BASE_POS, BASE_R = np.array([8.05, 5.13, 0.0]), pdet.rot_z(math.radians(90.0))


def raster(uv, val, mask):
    hull = yl.convex_hull(uv)
    x0, y0 = np.clip(np.floor(hull.min(axis=0)).astype(int), 0, None)
    x1, y1 = np.ceil(hull.max(axis=0)).astype(int)
    x1, y1 = min(x1, W), min(y1, H)
    if x1 <= x0 or y1 <= y0:
        return
    xs, ys = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
    inside = np.ones_like(xs, dtype=bool)
    e1, e2 = hull[1] - hull[0], hull[2] - hull[1]
    sgn = np.sign(e1[0] * e2[1] - e1[1] * e2[0])
    for i in range(len(hull)):
        a, b = hull[i], hull[(i + 1) % len(hull)]
        inside &= sgn * ((b[0] - a[0]) * (ys - a[1]) - (b[1] - a[1]) * (xs - a[0])) >= 0
    mask[y0:y1, x0:x1][inside] = val


def quat_xyzw(yaw):
    return [0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)]


def fake_frame(base, set_name, fid, tour, cubes, pick_cube=None):
    """cubes: [(k, (x, y), yaw)] 탁자 위. 영상은 회색, 마스크는 꼭짓점 볼록 껍질 (가까운 것이 위). pick_cube = 집는 큐브 (A)."""
    os.makedirs(os.path.join(base, "images"), exist_ok=True)
    os.makedirs(os.path.join(base, "masks"), exist_ok=True)
    os.makedirs(os.path.join(base, "raw"), exist_ok=True)
    K = pdet.intrinsics()
    raw_cubes = [{"k": k, "cls": k, "pos": [x, y, 0.72 + yl.HALF], "quat_xyzw": quat_xyzw(yaw)} for k, (x, y), yaw in cubes]
    cams = []
    for side in pdet.SIDES:
        cpos, R_ros = pdet.camera_world(BASE_POS, BASE_R, side)
        mask = np.zeros((H, W), np.uint8)
        projs = []
        for c in raw_cubes:
            uv, depth = yl.project_cube(K, cpos, R_ros, c["pos"], yb.quat_xyzw_R(c["quat_xyzw"]))
            projs.append((float(depth.mean()), uv, c["k"]))
        for _, uv, k in sorted(projs, key=lambda t: -t[0]):  # 먼 것부터 칠해 가까운 것이 가린다
            raster(uv, k + 1, mask)
        img, msk = f"images/{fid}_{side}.jpg", f"masks/{fid}_{side}.png"
        cv2.imwrite(os.path.join(base, img), np.full((H, W, 3), 128, np.uint8))
        cv2.imwrite(os.path.join(base, msk), mask)
        labs = yl.label_frame(K, cpos, R_ros, [(c["k"], np.array(c["pos"]), yb.quat_xyzw_R(c["quat_xyzw"])) for c in raw_cubes], mask)
        cams.append({"side": side, "K": K.tolist(), "pos": cpos.tolist(), "R_ros": R_ros.tolist(), "img": img, "mask": msk, "labels": labs})
    raw = {"set": set_name, "fid": fid, "phase": "stow" if set_name == "A" else "dr", "tour": tour, "cube": pick_cube, "cubes": raw_cubes, "cams": cams}
    json.dump(raw, open(os.path.join(base, "raw", f"{fid}.json"), "w"))
    return raw


def make_root():
    root = tempfile.mkdtemp(prefix="yolo_build_test_")
    l0 = BASE_POS + BASE_R @ np.array([0.30, 0.0, 0.28])
    def at(r, b):  # link0 기준 반경·방위 (도)
        d = BASE_R @ np.array([math.cos(math.radians(b)), math.sin(math.radians(b)), 0.0])
        return (float(l0[0] + r * d[0]), float(l0[1] + r * d[1]))
    A = os.path.join(root, "capture", "A")
    fake_frame(A, "A", "A000000", 0, [(0, at(0.50, 0), 0.3), (1, at(0.52, 12), 0.7)])  # 학습
    fake_frame(A, "A", "A000001", 55, [(2, at(0.48, -8), 1.1)])  # 검증
    fake_frame(A, "A", "A000002", 70, [(0, at(0.50, 5), 0.2), (2, at(0.55, -14), 0.9)])  # 시험
    fake_frame(os.path.join(root, "capture", "B"), "B", "B000000", None, [])  # 빈 장면
    return root


def test_build_layout_and_repeat():
    root = make_root()
    try:
        s = yb.build(root, n_samples=2, scenario=os.path.join(HERE, "..", "..", "config", "deliver_basket_yolo.yaml"))
        lists = {k: open(os.path.join(root, f"{k}.txt")).read().split() for k in ("train", "val", "test")}
        assert len(lists["train"]) == 4 and len(lists["val"]) == 2 and len(lists["test"]) == 2, {k: len(v) for k, v in lists.items()}
        assert all("/capture/A/images/A000000_" in p or "/capture/B/images/" in p for p in lists["train"])
        assert all(p.endswith(".jpg") and os.path.exists(p) for v in lists.values() for p in v)
        data = yaml.safe_load(open(os.path.join(root, "data.yaml")))
        assert set(data) == {"path", "train", "val", "test", "names", "kpt_shape", "flip_idx"} and data["kpt_shape"] == [4, 3]
        assert data["flip_idx"] == [0, 3, 2, 1] and [data["names"][i] for i in range(3)] == list(yl.CLASSES)
        n_lines = 0
        for p in sum(lists.values(), []):
            lab = p.replace("/images/", "/labels/").replace(".jpg", ".txt")  # ultralytics 가 찾는 자리
            lines = open(lab).read().splitlines()
            n_lines += len(lines)
            assert all(len(line.split()) == 17 for line in lines)
        assert n_lines == sum(c["instances"] for c in s["count"].values()) and n_lines >= 6
        assert s["label_recompute_mismatch"] == 0 and s["count"]["train"]["empty"] == 2  # B 빈 장면 두 카메라
        meta = json.load(open(os.path.join(root, "meta.json")))
        for k in ("label_rule", "generator_commit", "scenario_sha256", "a_split_tours", "classes", "image_size"):
            assert meta.get(k) is not None, k
        assert len(meta["generator_commit"]) == 40 and meta["label_rule"] == yl.LABEL_RULE
        assert len(glob.glob(os.path.join(root, "samples", "*.jpg"))) >= 2
        before = {p: open(p, "rb").read() for p in glob.glob(os.path.join(root, "capture", "*", "labels", "*.txt"))}
        yb.build(root, n_samples=2)
        after = {p: open(p, "rb").read() for p in glob.glob(os.path.join(root, "capture", "*", "labels", "*.txt"))}
        assert before == after and len(before) == 8  # 두 번 만들면 라벨 파일이 바이트 단위로 같다
        assert set(s["pass"]) == {"test_images", "test_instances", "test_per_class", "val_images", "train_images", "cover", "b_empty",
                                  "label_box_err", "label_corner"}
        assert s["label_check"]["A"]["moved_frames_dropped"] == 0 and s["pass"]["label_corner"]
    finally:
        shutil.rmtree(root)


def test_motion_gate():
    """같은 집기 (투어, 큐브) 의 앞 프레임 대비 큐브가 0.5 mm 넘게 움직이면 목록에서 빠지고, 다른 집기와는 비교하지 않는다."""
    root = tempfile.mkdtemp(prefix="yolo_build_motion_")
    try:
        l0 = BASE_POS + BASE_R @ np.array([0.30, 0.0, 0.28])
        x0, y0 = float(l0[0] + 0.50), float(l0[1])
        A = os.path.join(root, "capture", "A")
        fake_frame(A, "A", "A000000", 70, [(0, (x0, y0), 0.3)], pick_cube=0)
        fake_frame(A, "A", "A000001", 70, [(0, (x0 + 0.0003, y0), 0.3)], pick_cube=0)  # 0.3 mm → 남김
        fake_frame(A, "A", "A000002", 70, [(0, (x0 + 0.0013, y0), 0.3)], pick_cube=0)  # 앞 프레임 대비 1 mm → 뺌
        fake_frame(A, "A", "A000003", 70, [(0, (x0 + 0.0013, y0), 0.3)], pick_cube=0)  # 바로 앞 (뺀 프레임) 대비 0 → 남김
        fake_frame(A, "A", "A000004", 70, [(0, (x0 + 0.02, y0), 0.3)], pick_cube=1)  # 다른 집기의 첫 프레임 → 남김
        s = yb.build(root, n_samples=0)
        test = open(os.path.join(root, "test.txt")).read().split()
        assert s["label_check"]["A"]["moved_frames_dropped"] == 1 and len(test) == 8, (s["label_check"], len(test))
        assert not any("A000002_" in p for p in test)
        assert abs(yl.cube_motion_mm({0: (np.zeros(3), np.eye(3))}, {0: (np.array([0.001, 0, 0]), np.eye(3))}) - 1.0) < 1e-9
        assert yl.cube_motion_mm({}, {0: (np.zeros(3), np.eye(3))}) == 0.0
    finally:
        shutil.rmtree(root)


def test_detect_kind():
    root = make_root()
    try:
        yb.build(root, kind="detect", n_samples=0)
        data = yaml.safe_load(open(os.path.join(root, "data.yaml")))
        assert "kpt_shape" not in data
        lines = open(os.path.join(root, "capture", "A", "labels", "A000002_left.txt")).read().splitlines()
        assert lines and all(len(line.split()) == 5 for line in lines)
    finally:
        shutil.rmtree(root)


if __name__ == "__main__":
    test_build_layout_and_repeat()
    test_motion_gate()
    test_detect_kind()
    print("test_yolo_build: 3개 통과")
