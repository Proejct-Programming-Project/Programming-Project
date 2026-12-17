# 물건 라벨 ↔ Roboflow COCO 변환 (pick/items_coco.py) 시험: 점 이름·자리, 화소 값, 이름으로 되돌리기, Roboflow 파일 이름
# 실행: CUDA_VISIBLE_DEVICES="" python3 tests/test_items_coco.py (pick 폴더에서)
import copy
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import items as itm  # noqa: E402
import items_coco as ic  # noqa: E402

W, H = 1920, 1200
LINES = [  # answer_key 에서 가져온 줄 + 화면 밖 점이 있는 큐브
    "1 0.763021 0.462500 0.039583 0.063333 0.750900 0.430387 2 0.778988 0.436997 2 0.782832 0.459576 2 0.753538 0.452418 2",
    "6 0.310417 0.351250 0.014583 0.035833 0.307715 0.336216 2 0.000000 0.000000 0 0.000000 0.000000 0 0.000000 0.000000 0",
    "4 0.374479 0.451667 0.046875 0.051667 0.374422 0.409645 1 0.396669 0.443394 1 0.371907 0.457589 2 0.350657 0.422120 1",
    "5 0.892188 0.735417 0.064583 0.067500 0.921962 0.704788 2 0.000000 0.000000 0 0.864686 0.760270 2 0.000000 0.000000 0",
    "0 0.010000 0.500000 0.020000 0.040000 0.000000 0.000000 0 0.015000 0.490000 2 0.012000 0.510000 2 0.000000 0.000000 0",
]


def nums(line):
    return [float(t) for t in line.split()]


def same(a, b, tol=1.5e-6):
    return len(a) == len(b) and all(abs(x - y) <= tol for x, y in zip(nums(a), nums(b)))


def test_names_match_slots():
    for c in itm.CLASSES:
        assert [ic.NAME_SLOT[n] for n in ic.KPT_NAMES[c]] == list(ic.slots_of(c)), c
    assert ic.KPT_NAMES["syringe"] == ("needle", "plunger") and ic.KPT_NAMES["vial"] == ("cap",)
    cats = ic.categories()
    assert cats[0] == {"id": 0, "name": "items", "supercategory": "none"}
    assert [c["name"] for c in cats[1:]] == list(itm.CLASSES) and cats[6]["skeleton"] == [[1, 2]] and cats[4]["skeleton"] == []


def test_to_coco_values():
    coco = ic.yolo_to_coco([("a.jpg", LINES), ("empty.jpg", [])], W, H)
    assert len(coco["images"]) == 2 and len(coco["annotations"]) == 5
    assert coco["images"][1] == {"id": 1, "license": 1, "file_name": "empty.jpg", "height": H, "width": W}
    a0, vial, box, syr, cube = coco["annotations"]
    assert a0["category_id"] == 2 and abs(a0["bbox"][0] - (0.763021 - 0.039583 / 2) * W) < 1e-3
    assert abs(a0["bbox"][3] - 0.063333 * H) < 1e-3 and abs(a0["area"] - a0["bbox"][2] * a0["bbox"][3]) < 1e-2
    assert vial["keypoints"] == [round(0.307715 * W, 4), round(0.336216 * H, 4), 2] and vial["num_keypoints"] == 1
    assert box["keypoints"][2::3] == [1, 1, 2, 1] and box["num_keypoints"] == 4
    assert syr["keypoints"] == [round(0.921962 * W, 4), round(0.704788 * H, 4), 2, round(0.864686 * W, 4), round(0.760270 * H, 4), 2]
    assert cube["keypoints"][:3] == [0, 0, 0] and cube["num_keypoints"] == 2


def test_round_trip():
    back = ic.coco_to_yolo(ic.yolo_to_coco([("a.jpg", LINES), ("empty.jpg", [])], W, H))
    assert set(back) == {"a", "empty"} and back["empty"] == []
    assert all(same(x, y) for x, y in zip(back["a"], LINES)) and len(back["a"]) == len(LINES)


def test_by_name_not_number():
    """Roboflow 처럼 클래스 번호를 이름 순으로 다시 매기고 점 순서를 뒤집어도 같은 줄로 돌아온다."""
    coco = ic.yolo_to_coco([("a.jpg", LINES)], W, H)
    rf = copy.deepcopy(coco)
    names = sorted(c["name"] for c in coco["categories"][1:])
    new_id = {c["id"]: names.index(c["name"]) + 1 for c in coco["categories"][1:]}
    for c in rf["categories"][1:]:
        c["id"] = new_id[c["id"]]
        c["keypoints"] = c["keypoints"][::-1]
    for a in rf["annotations"]:
        a["category_id"] = new_id[a["category_id"]]
        t = a["keypoints"]
        a["keypoints"] = [v for i in range(len(t) // 3 - 1, -1, -1) for v in t[3 * i:3 * i + 3]]
    assert all(same(x, y) for x, y in zip(ic.coco_to_yolo(rf)["a"], LINES))


def test_roboflow_file_name():
    assert ic.original_name("M000123_left_jpg.rf.0a1B2c3d.jpg") == "M000123_left.jpg"
    assert ic.original_name("train/M000001_right.jpg") == "M000001_right.jpg"
    coco = ic.yolo_to_coco([("M000123_left_jpg.rf.abc123.jpg", LINES[:1])], W, H)
    assert list(ic.coco_to_yolo(coco)) == ["M000123_left"]


def test_bad_unused_slot():
    bad = "5 0.5 0.5 0.1 0.1 0.5 0.5 2 0.6 0.6 2 0.4 0.4 2 0.0 0.0 0"  # 주사기 자리 1 은 안 쓴다
    try:
        ic.yolo_to_coco([("b.jpg", [bad])], W, H)
    except ValueError:
        return
    raise AssertionError("안 쓰는 점 자리를 잡지 못했다")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok {name}")
