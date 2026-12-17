# 물건 YOLO 평가 (pick/items_yolo_eval.py) 시험: 정답 줄 읽기, 짝짓기, 점 오차 (쓰는 자리·보임 구분), 그림 고르기, 혼동·판정
# 실행: CUDA_VISIBLE_DEVICES="" python3 tests/test_items_yolo_eval.py (pick 폴더에서, ultralytics 없이)
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import items as itm  # noqa: E402
import items_yolo_eval as ev  # noqa: E402

W, H = 1920, 1200
CUBE = "1 0.5 0.5 0.1 0.1 0.5 0.45 2 0.55 0.5 2 0.5 0.55 1 0.45 0.5 0"
SYR = "5 0.3 0.3 0.1 0.05 0.25 0.3 2 0.0 0.0 0 0.35 0.3 1 0.0 0.0 0"


def test_parse_and_iou():
    c, box, kp = ev.parse_gt(CUBE, W, H)
    assert c == 1 and np.allclose(box, [864, 540, 1056, 660]) and np.allclose(kp[0], [960, 540, 2]) and kp[3, 2] == 0
    assert abs(ev.iou(box, box) - 1.0) < 1e-6 and ev.iou(box, box + 1000) == 0.0


def test_match_same_class_best_iou():
    gts = [ev.parse_gt(CUBE, W, H), ev.parse_gt(SYR, W, H)]
    b0, b1 = gts[0][1], gts[1][1]
    pboxes = np.array([b1 + 2, b0 + 30, b0 + 1])
    pcls = np.array([5, 1, 1])
    assert ev.match(gts, pboxes, pcls) == [(0, 2), (1, 0)]
    assert ev.match(gts, pboxes, np.array([6, 2, 2])) == []  # 클래스가 다르면 짝이 아니다


def test_kp_errors_used_slots_only():
    c, _, kp = ev.parse_gt(SYR, W, H)
    pred = kp[:, :2].copy()
    pred[0] += [3, 4]
    pred[1] += [100, 100]  # 주사기는 자리 1 을 쓰지 않는다
    e = ev.kp_errors(c, kp, pred)
    assert e == {"visible": [5.0], "occluded": [0.0]}
    c2, _, kp2 = ev.parse_gt(CUBE, W, H)
    e2 = ev.kp_errors(c2, kp2, kp2[:, :2])
    assert len(e2["visible"]) == 2 and len(e2["occluded"]) == 1  # 자리 3 은 보임 0


def test_pick_overlays_cover_classes():
    gt = {"a": [0, 0, 1], "b": [2, 3], "c": [4, 5, 6], "d": [7], "e": [1, 1, 1, 1]}
    got = ev.pick_overlays(gt, n=4)
    assert set().union(*(set(gt[k]) for k in got)) == set(range(8)) and got[0] == "c"


def test_confusion_and_judge():
    block = np.diag([10.0] * 8)
    block[itm.CLASSES.index("vial"), itm.CLASSES.index("pill_bottle")] = 1
    s = ev.confusion_summary(block)
    assert s["pill_bottle<->vial"] == 1 and s["medicine_box<->scalpel_box"] == 0 and abs(s["class_confusion"] - 1 / 81) < 1e-9
    res = {"box_map50": 0.95, "pose_map50": 0.9, "confusion": s, "per_class_box_ap50": {c: 0.9 for c in itm.CLASSES},
           "kp_err_px": {"all": {"visible": {"median": 2.0}}}}
    assert all(ev.judge(res).values())
    res["per_class_box_ap50"]["vial"] = 0.8
    assert not ev.judge(res)["class_ap50"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok {name}")
