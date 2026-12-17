# 물건 YOLO 분할 (pick/items_yolo_split.py) 시험: 장면 짝 유지, 겹침 없음, 라벨 사본 일치, data.yaml, seed 재현
# 실행: CUDA_VISIBLE_DEVICES="" python3 tests/test_items_yolo_split.py (pick 폴더에서)
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import items as itm  # noqa: E402
import items_yolo_split as ys  # noqa: E402

LINE = "1 0.5 0.5 0.1 0.1 0.5 0.45 2 0.55 0.5 2 0.5 0.55 1 0.45 0.5 0"


def make_root(d, n_scenes=10):
    os.makedirs(os.path.join(d, "answer_key", "labels"))
    for i in range(n_scenes):
        part = os.path.join(d, "images", f"part{1 + i % 3}")
        os.makedirs(part, exist_ok=True)
        for side in ("left", "right"):
            stem = f"M{i:06d}_{side}"
            with open(os.path.join(part, f"{stem}.jpg"), "wb") as f:
                f.write(f"jpg {stem}".encode())
            with open(os.path.join(d, "answer_key", "labels", f"{stem}.txt"), "w") as f:
                f.write("" if i == 0 else LINE + "\n" + (LINE.replace("1 ", "6 ", 1) + "\n" if side == "left" else ""))


def test_split_pairs_and_copies():
    with tempfile.TemporaryDirectory() as d:
        make_root(d)
        info = ys.build(d, n_val=2, n_test=2, seed=0)
        out = os.path.join(d, "yolo")
        sets = {sp: set(info["scenes"][sp]) for sp in ys.SPLITS}
        assert sum(len(s) for s in sets.values()) == 10 and not (sets["train"] & sets["val"] or sets["train"] & sets["test"] or sets["val"] & sets["test"])
        for sp in ys.SPLITS:
            stems = sorted(os.path.splitext(f)[0] for f in os.listdir(os.path.join(out, "images", sp)))
            assert len(stems) == 2 * len(sets[sp]) and {ys.scene_of(s) for s in stems} == sets[sp]
            for s in stems:
                assert open(os.path.join(out, "labels", sp, f"{s}.txt")).read() == open(os.path.join(d, "answer_key", "labels", f"{s}.txt")).read()
                assert not os.path.islink(os.path.join(out, "images", sp, f"{s}.jpg"))
        c = info["counts"]
        assert sum(c[sp]["images"] for sp in ys.SPLITS) == 20 and sum(c[sp]["empty"] for sp in ys.SPLITS) == 2
        assert sum(c[sp]["per_class"]["vial"] for sp in ys.SPLITS) == 9 and sum(c[sp]["labels"] for sp in ys.SPLITS) == 27
        y = open(os.path.join(out, "data.yaml")).read()
        assert "test: images/test" in y and "kpt_shape: [4, 3]" in y and f"flip_idx: {list(itm.FLIP_IDX)}" in y and "7: scalpel_box" in y
        assert json.load(open(os.path.join(out, "split.json")))["seed"] == 0


def test_seed_repeat_and_overwrite_guard():
    a = ys.split_scenes([f"M{i:06d}" for i in range(50)], 5, 5, seed=3)
    b = ys.split_scenes([f"M{i:06d}" for i in reversed(range(50))], 5, 5, seed=3)
    assert a == b and len(a["train"]) == 40
    with tempfile.TemporaryDirectory() as d:
        make_root(d, 6)
        ys.build(d, n_val=1, n_test=1)
        try:
            ys.build(d, n_val=1, n_test=1)
        except FileExistsError:
            ys.build(d, n_val=1, n_test=1, overwrite=True)
            return
    raise AssertionError("이미 있는 폴더를 덮어썼다")


def test_bad_label_width():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "x.txt")
        open(p, "w").write("1 0.5 0.5 0.1 0.1\n")
        try:
            ys.read_label(p)
        except ValueError:
            return
    raise AssertionError("칸 수가 틀린 줄을 잡지 못했다")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok {name}")
