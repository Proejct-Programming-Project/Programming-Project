# 운반 물건 라벨링 묶음 (pick/items_dataset.py) 시험: 합성 마스크로 상자·점·보임, YOLO 줄, 묶음 나누기 (짝 유지), 예상 시간, 묶음 전체 만들기
# 실행: CUDA_VISIBLE_DEVICES="" python3 tests/test_items_dataset.py (pick 폴더에서, numpy·cv2·yaml)
import json
import os
import shutil
import sys
import tempfile

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import items as itm  # noqa: E402
import items_dataset as ids  # noqa: E402
import pick_detect as pdet  # noqa: E402
import yolo_labels as yl  # noqa: E402

ROOT = os.path.join(HERE, "..", "..")


def variants():
    cfg = yaml.safe_load(open(os.path.join(ROOT, "config", "deliver_items_yolo.yaml")))["items"]
    return itm.load_variants(cfg, json.load(open(os.path.join(ROOT, cfg["meta"])))["assets"])


def cams():
    K = pdet.intrinsics()
    return [(side, K, *pdet.camera_world(np.zeros(3), np.eye(3), side)) for side in pdet.SIDES]


def scene(rng, vs, names, cube_k=None):
    """탁자 (높이 0.72) 위 물건 장면 dict (yolo_dr.sample_items 와 같은 모양). 자리는 차체 앞 0.6–0.95 m 를 고르게 나눠 둔다."""
    out = []
    ys = np.linspace(-0.25, 0.25, len(names) + (cube_k is not None))
    for j, n in enumerate(names):
        v = next(x for x in vs if x["name"] == n)
        rest = itm.sample_rest(rng, v)
        c = [float(rng.uniform(0.70, 0.85)), float(ys[j]), 0.72 + float(rest["half"][2])]
        yaw = float(rng.uniform(0, 2 * np.pi))
        p0, Rw = itm.pose_world(c, yaw, rest)
        out.append({"slot": v["slot"], "name": n, "cls": itm.CLASSES.index(v["cls"]), "pos": p0.tolist(), "quat_wxyz": itm.quat_wxyz(Rw).tolist(),
                    "scale": v["scale"], "box": {"c": c, "yaw": yaw, "half": rest["half"].tolist()},
                    "rest": {"R": np.asarray(rest["R"]).tolist(), "o": rest["o"].tolist(), "how": rest["how"]}})
    cubes = [None, None, None]
    raw_cubes = [{"k": k, "pos": [0.0, 0.0, -2.0 - 0.2 * k], "quat_xyzw": [0.0, 0.0, 0.0, 1.0]} for k in range(3)]
    if cube_k is not None:
        p = [0.78, float(ys[-1]), 0.72 + yl.HALF]
        cubes[cube_k] = {"k": cube_k, "pos": p, "yaw": 0.4}
        raw_cubes[cube_k] = {"k": cube_k, "pos": p, "quat_xyzw": [0.0, 0.0, float(np.sin(0.2)), float(np.cos(0.2))]}
    return {"cubes": cubes, "items": out}, raw_cubes


def render_mask(objs, K, pos, R):
    """물체마다 꼭짓점 8개 투영 볼록 껍질을 칠한 마스크 (먼 것부터, 가까운 것이 덮음)."""
    import cv2

    mask = np.zeros((pdet.HEIGHT, pdet.WIDTH), dtype=np.uint8)
    for o in sorted(objs, key=lambda o: -float(np.linalg.norm(o["center"] - pos))):
        uv, _ = pdet.project(K, pos, R, o.get("hull3", o["corners"]))  # 형상 점 볼록 껍질 (렌더 실루엣 근사)
        hull = yl.convex_hull(uv)
        cv2.fillPoly(mask, [np.round(hull).astype(np.int32)], int(o["value"]))
    return mask


def make_capture(root, vs, n_scenes=4):
    import cv2

    cap = os.path.join(root, "capture", "M")
    for d in ("images", "masks", "raw"):
        os.makedirs(os.path.join(cap, d), exist_ok=True)
    rng = np.random.default_rng(0)
    sets = [["bottle_b01", "syringe_a02"], ["vial_epi", "scalpel_10", "box_a03"], ["box_acet"], ["syringe_a04", "vial_cefa"]]
    for i in range(n_scenes):
        sc, raw_cubes = scene(rng, vs, sets[i % len(sets)], cube_k=i % 3 if i % 2 == 0 else None)
        fid = f"M{i:06d}"
        raw = {"fid": fid, "scene": 100 + i, "cubes": raw_cubes, "dr": sc, "cams": []}
        objs = ids.objects_of(raw, vs)
        for side, K, pos, R in cams():
            img = rng.integers(0, 255, (pdet.HEIGHT, pdet.WIDTH, 3), dtype=np.uint8)
            cv2.imwrite(os.path.join(cap, "images", f"{fid}_{side}.jpg"), img)
            cv2.imwrite(os.path.join(cap, "masks", f"{fid}_{side}.png"), render_mask(objs, K, pos, R))
            raw["cams"].append({"side": side, "K": K.tolist(), "pos": pos.tolist(), "R_ros": R.tolist(), "img": f"images/{fid}_{side}.jpg",
                                "mask": f"masks/{fid}_{side}.png", "std": 70.0, "stale": False})
        json.dump(raw, open(os.path.join(cap, "raw", f"{fid}.json"), "w"))
    return cap


def test_label_object_rules():
    vs = variants()
    rng = np.random.default_rng(1)
    sc, raw_cubes = scene(rng, vs, ["bottle_b02", "syringe_a01", "scalpel_11"], cube_k=1)
    objs = ids.objects_of({"dr": sc, "cubes": raw_cubes}, vs)
    side, K, pos, R = cams()[0]
    mask = render_mask(objs, K, pos, R)
    labs = {o["name"]: ids.label_object(o, K, pos, R, mask) for o in objs}
    b, s, sb, cu = labs["bottle_b02"], labs["syringe_a01"], labs["scalpel_11"], labs["cube_green"]
    assert all(lab["keep"] for lab in labs.values())
    assert all(lab["occlusion"] < 0.05 for lab in labs.values()), {k: v["occlusion"] for k, v in labs.items()}  # 안 가린 물체 (주사기 포함)
    assert b["vis"][0] == 2 and b["vis"][1:] == [0, 0, 0] and b["kpts"][1] == [0.0, 0.0]  # 뚜껑 가운데만
    assert s["vis"][0] in (1, 2) and s["vis"][2] in (1, 2) and s["vis"][1] == s["vis"][3] == 0  # 주사기 끝 둘 (자리 0·2)
    assert sb["vis"] == [2, 2, 2, 2] and cu["vis"] == [2, 2, 2, 2]  # 위에서 보이는 상자 윗면 꼭짓점
    assert yl.box_side_err(sb) is not None and yl.box_side_err(sb) <= 2.0  # 마스크 = 껍질 (cv2 칠하기가 경계 화소를 넣어 1–1.4 px 큼)
    kp = np.asarray(sb["kpts"])
    assert np.argmin(kp[:, 1]) == 0  # 화면 맨 위 꼭짓점이 0
    line = ids.yolo_line(b).split()
    assert len(line) == 17 and line[0] == str(itm.CLASSES.index("pill_bottle")) and line[8:] == ["0.000000", "0.000000", "0"] * 3


def test_split_and_hours():
    p = ids.split_parts(list(range(10, 25)), 3, seed=0)
    assert sorted(p) == list(range(10, 25)) and sorted(np.bincount(list(p.values()))[1:]) == [5, 5, 5]
    assert p == ids.split_parts(list(range(10, 25)), 3, seed=0)
    lab = {"vis": [2, 2, 1, 0]}
    assert abs(ids.hours(10, [lab] * 20) - (10 * 5 + 20 * 5 + 20 * 2 * 1.5) / 3600) < 1e-12


def test_build_end_to_end():
    vs = variants()
    tmp = tempfile.mkdtemp(prefix="items_ds_")
    try:
        make_capture(tmp, vs, n_scenes=4)
        out = ids.build(tmp, "M", n_examples=1, n_samples=2, seed=0)
        assert out["images"] == 6 and out["examples"] == 2 and out["missing"] == 0
        parts = {}
        for p in (1, 2, 3):
            for f in os.listdir(os.path.join(tmp, f"images/part{p}")):
                parts.setdefault(f.split("_")[0], set()).add(p)
        assert all(len(v) == 1 for v in parts.values()) and len(parts) == 3  # 같은 장면 두 장은 같은 묶음
        ex = sorted(os.listdir(os.path.join(tmp, "examples")))
        assert len(ex) == 2 and ex[0].split("_")[0] == ex[1].split("_")[0]  # 보기 = 한 장면 두 장
        ncls = {int(k): len(v) for k, v in out["example_classes"].items()}
        assert list(ncls.values()) == [3] and out["scenes"]["main"] == 3 and out["scenes"]["unused"] == []  # 클래스 가짓수가 가장 많은 장면 (3)
        labels = sorted(os.listdir(os.path.join(tmp, "answer_key", "labels")))
        assert len(labels) == 8 and len(os.listdir(os.path.join(tmp, "answer_key", "masks"))) == 8
        for f in labels:
            for ln in open(os.path.join(tmp, "answer_key", "labels", f)).read().split("\n"):
                if ln:
                    vals = ln.split()
                    xy = vals[1:5] + [vals[5 + 3 * k + j] for k in range(4) for j in (0, 1)]
                    assert len(vals) == 17 and 0 <= int(vals[0]) < 8 and all(0.0 <= float(x) <= 1.0 for x in xy)
                    assert all(vals[7 + 3 * k] in ('0', '1', '2') for k in range(4))  # 보임
        assert open(os.path.join(tmp, "classes.txt")).read().split() == list(itm.CLASSES)
        dy = yaml.safe_load(open(os.path.join(tmp, "data.yaml")))
        assert dy["kpt_shape"] == [4, 3] and dy["flip_idx"] == [0, 3, 2, 1] and len(dy["names"]) == 8
        assert "점 0 = 바늘 쪽 끝" in open(os.path.join(tmp, "LABELING_GUIDE.txt")).read()
        assert out["pass"]["box_err"] and out["pass"]["kp_mask"] and out["pass"]["blank_stale_0"] and out["pass"]["files"]
        assert sum(out["per_class"].values()) == out["labels"] > 0 and len(os.listdir(os.path.join(tmp, "samples"))) == 2
        st = json.load(open(os.path.join(tmp, "stats.json")))
        assert set(st["parts"]) == {"1", "2", "3"} and all(v["hours_est"] > 0 for v in st["parts"].values() if v["images"])
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok {name}")
