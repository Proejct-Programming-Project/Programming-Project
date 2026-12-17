# B 무작위 장면 값 뽑기 (pick/yolo_dr.py) 시험: 결정성, 정차 범위, 팔·물체 겹침, 화면 안, 방해 물체 색 규칙, 빈 장면 비율, JSON, 큐브 시나리오 회귀, 물건 시나리오
# 실행: CUDA_VISIBLE_DEVICES="" python3 tests/test_yolo_dr.py (pick 폴더에서)
import hashlib
import json
import math
import os
import sys

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import franka_kin as fk  # noqa: E402
import items as itm  # noqa: E402
import pick_detect as pdet  # noqa: E402
import pick_geometry as pg  # noqa: E402
import pick_policy as pp  # noqa: E402
import yolo_dr as yd  # noqa: E402
import yolo_labels as yl  # noqa: E402

STOW9 = [0.0, -1.65, 0.0, -2.75, 0.0, 0.10, 0.785, 0.04, 0.04]  # scene_base.ARM_STOW + 손가락 열림
CLASS_COLORS = [[0.80, 0.08, 0.08], [0.10, 0.60, 0.15], [0.10, 0.25, 0.85]]  # deliver_basket_yolo.yaml appearance


def ctx():
    rng = np.random.default_rng(5)
    ready = pp.DEFAULT_POS.copy()
    lib = [ready + np.concatenate([rng.uniform(-0.3, 0.3, 7), [0.0, 0.0]]) for _ in range(20)]  # A 기록 대신 준비 자세 둘레
    return {"tables": {"pharmacy": pg.Table((222.2, 70.0), 0.0, 0.6, 1.8, 0.72), "ward_a": pg.Table((144.0, 85.15), 90.0, 0.6, 0.8, 0.72),
                       "ward_b": pg.Table((128.0, 85.15), 90.0, 0.6, 0.8, 0.72), "ward_c": pg.Table((112.0, 85.15), 90.0, 0.6, 0.8, 0.72)},
            "laterals": {"pharmacy": [-0.6, 0.0, 0.6]}, "base_z": 0.0, "stow9": STOW9, "ready9": ready.tolist(),
            "arm_library": [q.tolist() for q in lib], "class_colors": CLASS_COLORS,
            "table_colors": {"pharmacy": [0.62, 0.55, 0.45], "ward_a": [0.80, 0.86, 0.92], "ward_b": [0.80, 0.86, 0.92], "ward_c": [0.80, 0.86, 0.92]},
            "floor_color": [0.94, 0.90, 0.78], "n_textures": 5, "n_hdris": 4}


def cams_of(sc):
    bp, bR = np.array([sc["base"][0], sc["base"][1], 0.0]), pdet.rot_z(sc["base"][2])
    K = pdet.intrinsics()
    return bp, bR, [(K, *yl.camera_from_mount(bp, bR, *yl.jittered_mount(m["side"], m["dp"], m["drpy"]))) for m in sc["mounts"]]


def test_deterministic_and_json():
    c = ctx()
    a, b = yd.sample_scene(np.random.default_rng(7), c), yd.sample_scene(np.random.default_rng(7), c)
    assert json.dumps(a) == json.dumps(b)
    assert json.dumps(yd.sample_scene(np.random.default_rng(8), c)) != json.dumps(a)


def test_scene_rules():
    c, dr = ctx(), yd.merged(None)
    hues = [yd.hue_deg(x) for x in CLASS_COLORS]
    neg = [list(v) for v in yd.NEG_CUBE_COLORS.values()]
    n_obj = 0
    for i in range(300):
        sc = yd.sample_scene(np.random.default_rng(1000 + i), c)
        T = c["tables"][sc["station"]]
        rel = pg.stop_relation(T, *sc["base"])
        assert dr["gap"][0] - 1e-9 <= rel["gap"] <= dr["gap"][1] + 1e-9, rel
        assert abs(math.degrees(rel["heading"])) <= dr["yaw_deg"] + 1e-9
        assert min(abs(rel["lateral"] - l0) for l0 in c["laterals"].get(sc["station"], [0.0])) <= dr["lateral"] + 1e-9
        for m in sc["mounts"]:
            assert max(abs(v) for v in m["dp"]) <= dr["cam_dp"] and max(abs(v) for v in m["drpy"]) <= math.radians(dr["cam_drpy_deg"]) + 1e-12
        bp, bR, cams = cams_of(sc)
        boxes = [(np.asarray(cc, float), np.eye(3), np.asarray(h, float)) for cc, h in yd.ROBOT_BOXES] + [yd.table_box_base(T, bp, bR)]
        q = np.asarray(sc["arm"]["q"])
        assert yd.arm_ok(q[:7], boxes, dr["clear"]), sc["arm"]["mode"]
        P, r, _ = fk.capsule_points(q[:7])
        Pw = bp + P @ bR.T
        objs = [(np.asarray(cu["pos"]), cu["yaw"], np.full(3, yl.HALF)) for cu in sc["cubes"] if cu is not None]
        objs += [(np.asarray(d["pos"]), d["yaw"], np.asarray(d["half"])) for d in sc["distractors"]]
        for j, (p, yaw, half) in enumerate(objs):
            assert abs(p[2] - (T.height + half[2])) < 1e-9  # 탁자 위에 선다
            assert yd.visible(p, cams, dr["margin_px"])
            assert float((fk.point_box_dist(Pw, p, pdet.rot_z(yaw), half) - r).min()) >= dr["clear"] - 1e-9  # 팔과 떨어짐
            for p2, _, h2 in objs[j + 1:]:
                assert np.hypot(*(p[:2] - p2[:2])) >= np.hypot(*half[:2]) + np.hypot(*h2[:2]) + dr["clear"] - 1e-9  # 서로 떨어짐
        n_obj += len(objs)
        for d in sc["distractors"]:
            assert yd.color_ok(d["color"], hues) or d["color"] in neg, d["color"]
        assert sc["materials"]["table"]["texture"] in (None, 0, 1, 2, 3, 4) and sc["lights"]["hdri"] in (0, 1, 2, 3)
        assert dr["light_scale"][0] <= sc["lights"]["scale"] <= dr["light_scale"][1]
    assert n_obj > 600  # 장면마다 물체가 여럿 놓인다 (자리 찾기가 자주 실패하지 않음)


def test_presence_and_colors():
    c = ctx()
    empty = full = 0
    n = 600
    for i in range(n):
        sc = yd.sample_scene(np.random.default_rng(5000 + i), c)
        empty += sc["empty"]
        full += all(cu is not None for cu in sc["cubes"])
        if sc["empty"]:
            assert all(cu is None for cu in sc["cubes"])
    assert 0.05 <= empty / n <= 0.11, empty / n  # p_empty 0.08
    assert 0.45 <= full / n <= 0.65, full / n  # p_all 0.6 × (1 − 0.08), 자리 못 찾으면 줄어듦
    hues = [yd.hue_deg(x) for x in CLASS_COLORS]
    for rgb in yd.NEG_CUBE_COLORS.values():  # 클래스 밖 큐브 색도 규칙을 지킨다
        assert yd.color_ok(rgb, hues), rgb
    rng = np.random.default_rng(3)
    assert all(yd.color_ok(yd.sample_color(rng, hues), hues) for _ in range(1000))
    assert not yd.color_ok([0.9, 0.3, 0.1], hues)  # 주황 (빨강과 색상 15°) 은 안 된다


def test_merged_override():
    m = yd.merged({"arm": {"random": 0.0}, "p_empty": 0.2})
    assert m["arm"]["random"] == 0.0 and m["arm"]["library"] == yd.DEFAULT_DR["arm"]["library"] and m["p_empty"] == 0.2
    assert yd.DEFAULT_DR["arm"]["random"] == 0.1  # 기본값은 그대로


CUBE_GOLDEN = "363ce3e2f420a9f421b3ca2eb86055396e1f0e5bedd293d4338100d9191d25db"  # 물건 갈래 넣기 전 (commit 61f5a31) 코드의 seed 0–19 장면


def test_cube_scenario_unchanged():
    """물건 갈래를 넣어도 큐브 시나리오 (ctx 에 items 없음) 는 같은 seed 면 같은 장면이다 (pick_cube3_v1 B 다시 찍기)."""
    c = ctx()
    s = json.dumps([yd.sample_scene(np.random.default_rng(i), c) for i in range(20)])
    assert hashlib.sha256(s.encode()).hexdigest() == CUBE_GOLDEN


def items_ctx():
    root = os.path.join(HERE, "..", "..")
    cfg = yaml.safe_load(open(os.path.join(root, "config", "deliver_items_yolo.yaml")))
    vs = itm.load_variants(cfg["items"], json.load(open(os.path.join(root, cfg["items"]["meta"])))["assets"])
    return {**ctx(), "items": vs}, yd.merged(cfg["capture"]["dr"]), vs


def test_items_scenes():
    c, dr, vs = items_ctx()
    n_items, per_cls, n_scn, n_empty = 0, {k: 0 for k in itm.CLASSES}, 400, 0
    counts = []
    for i in range(n_scn):
        sc = yd.sample_scene(np.random.default_rng(9000 + i), c, dr)
        json.dumps(sc)
        T = c["tables"][sc["station"]]
        bp, bR, cams = cams_of(sc)
        q = np.asarray(sc["arm"]["q"])
        P, r, _ = fk.capsule_points(q[:7])
        Pw = bp + P @ bR.T
        clss = [cu["k"] for cu in sc["cubes"] if cu is not None] + [it["cls"] for it in sc["items"]]
        assert len(clss) == len(set(clss)) <= 4  # 클래스는 겹치지 않게, 장면마다 4개 이하
        n_empty += sc["empty"]
        counts.append(len(clss))
        objs = [(np.asarray(cu["pos"]), cu["yaw"], np.full(3, yl.HALF)) for cu in sc["cubes"] if cu is not None]
        for it in sc["items"]:
            v = vs[it["slot"]]
            assert v["name"] == it["name"] and itm.CLASSES[it["cls"]] == v["cls"]
            b = it["box"]
            objs.append((np.asarray(b["c"]), b["yaw"], np.asarray(b["half"])))
            rest = {"R": np.asarray(it["rest"]["R"]), "o": np.asarray(it["rest"]["o"]), "half": np.asarray(b["half"])}
            p0, Rw = itm.pose_world(b["c"], b["yaw"], rest)
            assert np.allclose(p0, it["pos"]) and np.allclose(itm.quat_wxyz(Rw), it["quat_wxyz"])
            W = itm.to_world(v, p0, Rw, v["pts"])
            assert abs(W[:, 2].min() - T.height) < 1e-6  # 탁자 윗면에 닿는다
            loc = np.array([T.to_local(w) for w in W])
            assert np.all(np.abs(loc[:, 0]) <= T.depth / 2) and np.all(np.abs(loc[:, 1]) <= T.width / 2)  # 탁자 밖으로 안 나감
            per_cls[itm.CLASSES[it["cls"]]] += 1
            n_items += 1
        for p, _, _ in objs:  # 물건·큐브는 두 카메라 화면 모두 안 (dr.items.visible all)
            assert yd.visible(p, cams, dr["margin_px"], "all")
        objs += [(np.asarray(d["pos"]), d["yaw"], np.asarray(d["half"])) for d in sc["distractors"]]
        assert len(sc["distractors"]) <= 3
        for j, (p, yaw, half) in enumerate(objs):
            assert abs(p[2] - (T.height + half[2])) < 1e-9
            assert yd.visible(p, cams, dr["margin_px"])
            assert float((fk.point_box_dist(Pw, p, pdet.rot_z(yaw), half) - r).min()) >= dr["clear"] - 1e-9
            for p2, _, h2 in objs[j + 1:]:
                assert np.hypot(*(p[:2] - p2[:2])) >= np.hypot(*half[:2]) + np.hypot(*h2[:2]) + dr["clear"] - 1e-9
        for cu in sc["cubes"]:
            if cu is not None:
                per_cls[itm.CLASSES[cu["k"]]] += 1
    assert n_empty / n_scn <= 0.05  # p_empty 0.02
    assert 2.0 <= float(np.mean(counts)) <= 2.5, np.mean(counts)  # 뽑는 수 평균 2.4 (자리 못 찾으면 조금 줄어듦)
    assert yd.merged(None)["margin_px"] == dr["margin_px"]
    lo, hi = min(per_cls.values()), max(per_cls.values())
    assert lo >= 0.6 * hi, per_cls  # 클래스가 고르게 나온다
    assert n_items > 0


if __name__ == "__main__":
    test_deterministic_and_json()
    test_scene_rules()
    test_presence_and_colors()
    test_merged_override()
    test_cube_scenario_unchanged()
    test_items_scenes()
    print("test_yolo_dr: 6개 통과")
