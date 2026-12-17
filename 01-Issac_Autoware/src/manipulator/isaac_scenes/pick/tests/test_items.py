# 운반 물건 (pick/items.py·item_art.py) 시험: 변형 읽기, 쉬는 자세가 탁자에 닿는지, world 자세·상자, 라벨 점, 메시·UV, 겉 그림 재현
# 실행: CUDA_VISIBLE_DEVICES="" python3 tests/test_items.py (pick 폴더에서, numpy·cv2·yaml)
import json
import math
import os
import sys

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import item_art as art  # noqa: E402
import items as itm  # noqa: E402
import pick_detect as pdet  # noqa: E402

ROOT = os.path.join(HERE, "..", "..")
SCEN = os.path.join(ROOT, "config", "deliver_items_yolo.yaml")


def variants():
    cfg = yaml.safe_load(open(SCEN))["items"]
    meta = json.load(open(os.path.join(ROOT, cfg["meta"])))["assets"]
    return itm.load_variants(cfg, meta)


def world_pts(v, c, yaw, rest):
    p0, Rw = itm.pose_world(c, yaw, rest)
    return itm.to_world(v, p0, Rw, v["pts"])


def test_load_variants():
    vs = variants()
    assert [v["slot"] for v in vs] == list(range(len(vs))) == list(range(19))
    per = {c: sum(v["cls"] == c for v in vs) for c in itm.CLASSES[itm.N_CUBE:]}
    assert per == {"pill_bottle": 4, "medicine_box": 4, "syringe": 4, "vial": 4, "scalpel_box": 3}, per  # syringe_a05 뺌 (두 끝 모두 캡)
    for v in vs:
        assert 0 < v["scale"] <= 1.0
        ext = v["pts"].max(axis=0) - v["pts"].min(axis=0)
        if v["cls"] == "pill_bottle":
            assert ext[2] <= 0.1001 and max(ext[:2]) <= 0.0651, ext  # 목표 크기 (배율 뒤)
        if v["cls"] == "syringe":
            assert ext.max() <= 0.1201, ext
        if v["cls"] in ("medicine_box", "scalpel_box"):
            l, w, _ = sorted(ext, reverse=True)
            assert l <= 0.1121 and w <= 0.0651, ext  # 잡는 폭 ≤ 6.5 cm


def test_rest_touches_table_and_world_box():
    vs = variants()
    rng = np.random.default_rng(0)
    for v in vs:
        for _ in range(12):
            rest = itm.sample_rest(rng, v)
            R = np.asarray(rest["R"])
            assert np.allclose(R @ R.T, np.eye(3), atol=1e-9) and abs(np.linalg.det(R) - 1) < 1e-9
            q = v["pts"] @ R.T + rest["o"]
            assert abs(q[:, 2].min()) < 1e-9  # 가장 낮은 점이 탁자 윗면
            lo, hi = q.min(axis=0), q.max(axis=0)
            assert np.allclose((lo + hi)[:2] / 2, 0, atol=1e-9) and np.allclose((hi - lo) / 2, rest["half"], atol=1e-9)
            c, yaw = np.array([10.0, -3.0, 0.72 + rest["half"][2]]), float(rng.uniform(0, 2 * math.pi))
            W = world_pts(v, c, yaw, rest)
            assert abs(W[:, 2].min() - 0.72) < 1e-9 and abs(W[:, 2].max() - (0.72 + 2 * rest["half"][2])) < 1e-9
            corners = itm.box_corners(c, yaw, rest["half"])
            Rz = itm.rot_z(yaw)
            loc = (W - c) @ Rz  # 상자 틀로 되돌린 점은 반길이 안
            assert np.all(np.abs(loc) <= np.asarray(rest["half"]) + 1e-9)
            assert np.allclose(corners[:4, 2], 0.72 + 2 * rest["half"][2]) and np.allclose(corners[4:, 2], 0.72)


def test_rest_kinds():
    vs = {v["name"]: v for v in variants()}
    rng = np.random.default_rng(1)
    b = itm.sample_rest(rng, vs["bottle_b01"])
    assert b["how"] == "upright" and np.allclose(b["R"], np.eye(3))
    for name in ("box_a03", "box_acet", "scalpel_10"):  # 넓은 면이 아래 = 높이가 가장 짧은 변
        r = itm.sample_rest(rng, vs[name])
        assert r["half"][2] <= min(r["half"][:2]) + 1e-9, (name, r["half"])
    s = vs["syringe_a01"]
    rolls = itm.stable_rolls(s)
    assert 0 < len(rolls) < 72
    for _ in range(10):
        r = itm.sample_rest(rng, s)
        q = s["pts"] @ np.asarray(r["R"]).T + r["o"]
        touch = q[q[:, 2] < 0.0005]
        assert np.ptp(touch[:, 0]) > 0.02, r["how"]  # 두 곳 이상 (길이 방향 2 cm 넘게 떨어져) 닿는다
        assert r["half"][0] > 3 * r["half"][1]  # 긴 축이 x (눕힘)


def test_sample_rest_fixed_pose_skips_rng():
    vs = {v["name"]: v for v in variants()}
    rng, ref = np.random.default_rng(5), np.random.default_rng(5)
    r = itm.sample_rest(rng, vs["box_acet"], up=True)
    assert r["how"] == "flat_up"
    roll = itm.stable_rolls(vs["syringe_a01"])[0]
    r = itm.sample_rest(rng, vs["syringe_a01"], roll=roll)
    assert r["how"] == f"lying_roll{math.degrees(roll):.1f}"
    assert rng.random() == ref.random()  # 고정 자세는 rng 를 쓰지 않는다
    a, b = np.random.default_rng(9), np.random.default_rng(9)  # None 이면 지금과 같은 rng 경로
    for name in ("box_a03", "syringe_a02", "bottle_b01"):
        ra, rb = itm.sample_rest(a, vs[name]), itm.sample_rest(b, vs[name], up=None, roll=None)
        assert ra["how"] == rb["how"] and np.allclose(ra["R"], rb["R"])


def test_static_items_on_table():
    import pick_geometry as pg

    vs = variants()
    tables = {"pharmacy": pg.Table((222.2, 70.0), 0.0, 0.6, 1.8, 0.72), "ward_a": pg.Table((144.0, 85.15), 90.0, 0.6, 0.8, 0.72)}
    spots = [{"name": "bottle_b01", "station": "pharmacy", "at": [0.21, -0.30]},
             {"name": "box_acet", "station": "pharmacy", "at": [0.21, 0.30], "yaw_deg": 20.0},
             {"name": "syringe_a02", "station": "ward_a", "at": [0.20, 0.28]}]
    out = itm.static_items(vs, tables, spots)
    by = {v["name"]: v for v in vs}
    for s, o in zip(spots, out):
        v, T = by[s["name"]], tables[s["station"]]
        assert o["station"] == s["station"] and itm.CLASSES[o["cls"]] == v["cls"] and o["slot"] == v["slot"]
        assert abs(np.linalg.norm(o["quat_wxyz"]) - 1.0) < 1e-9
        rest = {"R": np.asarray(o["rest"]["R"]), "o": o["rest"]["o"], "half": o["box"]["half"]}
        W = world_pts(v, o["box"]["c"], o["box"]["yaw"], rest)
        assert abs(W[:, 2].min() - T.height) < 1e-9  # 탁자 윗면에 닿는다
        loc = np.array([T.to_local(p[:2]) for p in W])
        assert np.all(np.abs(loc[:, 0]) <= T.depth / 2) and np.all(np.abs(loc[:, 1]) <= T.width / 2)  # 탁자 안
        assert np.allclose(T.to_local(o["box"]["c"][:2]), s["at"], atol=1e-9)
    assert out[1]["rest"]["how"] == "flat_up" and abs(out[1]["box"]["yaw"] - math.radians(20.0)) < 1e-9
    try:
        itm.static_items(vs, tables, spots + [dict(spots[0])])
        raise AssertionError("같은 변형 두 번을 막아야 한다")
    except ValueError:
        pass


def test_keypoints():
    vs = {v["name"]: v for v in variants()}
    rng = np.random.default_rng(2)
    c0 = np.array([1.0, 2.0, 0.0])
    for name in ("bottle_b02", "vial_lido"):
        v = vs[name]
        rest = itm.sample_rest(rng, v)
        c = c0 + [0, 0, 0.72 + rest["half"][2]]
        kp, used = itm.keypoints_world(v, c, 0.3, rest)
        assert used.tolist() == [True, False, False, False]
        assert abs(kp[0, 2] - (0.72 + 2 * rest["half"][2])) < 1e-6  # 뚜껑 윗면
        assert np.linalg.norm(kp[0, :2] - c[:2]) < 0.01  # 가운데 근처
    v = vs["syringe_a01"]
    rest = itm.sample_rest(rng, v)
    yaw = 0.7
    c = c0 + [0, 0, 0.72 + rest["half"][2]]
    kp, used = itm.keypoints_world(v, c, yaw, rest)
    assert used.tolist() == [True, False, True, False]
    L = 2 * rest["half"][0]
    assert abs(np.linalg.norm(kp[0] - kp[2]) - L) < 0.004  # 두 끝 거리 ≈ 길이 (기울기·축 위 점이라 조금 짧을 수 있음)
    d = (kp[0] - kp[2])[:2] / np.linalg.norm((kp[0] - kp[2])[:2])
    p0, Rw = itm.pose_world(c, yaw, rest)
    nd = (Rw @ np.array([1.0, 0.0, 0.0]))[:2]  # 자산 +x = 바늘 쪽 (needle_sign +1)
    assert float(d @ (nd / np.linalg.norm(nd))) > 0.99
    v = vs["scalpel_11"]
    rest = itm.sample_rest(rng, v)
    c = c0 + [0, 0, 0.72 + rest["half"][2]]
    kp, used = itm.keypoints_world(v, c, 1.1, rest)
    assert used.all() and np.allclose(kp[:, 2], 0.72 + 2 * rest["half"][2])


def test_quat():
    rng = np.random.default_rng(3)
    for _ in range(50):
        R = itm.rot_z(rng.uniform(-3, 3)) @ itm.rot_y(rng.uniform(-3, 3)) @ itm.rot_x(rng.uniform(-3, 3))
        q = itm.quat_wxyz(R)
        assert np.allclose(q, pdet.mat_to_quat_wxyz(R), atol=1e-9) or np.allclose(q, -np.asarray(pdet.mat_to_quat_wxyz(R)), atol=1e-9)


def test_meshes():
    m = itm.box_mesh([0.1, 0.05, 0.03])
    assert m["counts"] == [4] * 6 and len(m["points"]) == 24 and len(m["st"]) == len(m["indices"]) == 24
    P = np.asarray(m["points"])
    assert np.allclose(P.min(axis=0), [-0.05, -0.025, 0.0]) and np.allclose(P.max(axis=0), [0.05, 0.025, 0.03])
    for f, k in zip(itm.ATLAS, range(6)):
        u0, v0, u1, v1 = itm.atlas_uv(f)
        st = np.asarray(m["st"][4 * k:4 * k + 4])
        assert np.allclose(st.min(axis=0), [u0, v0]) and np.allclose(st.max(axis=0), [u1, v1])
        quad = P[4 * k:4 * k + 4]
        n = np.cross(quad[1] - quad[0], quad[2] - quad[1])
        assert float(n @ np.asarray(m["normals"][4 * k])) > 0  # 반시계 = 바깥 법선
    cm = itm.cylinder_mesh(0.01, 0.05, 0.002, n=16)
    assert cm["counts"] == [4] * 16 + [16, 16] and len(cm["st"]) == len(cm["indices"]) == len(cm["normals"])
    Q = np.asarray(cm["points"])
    assert abs(Q[:, 2].min() - 0.002) < 1e-12 and abs(Q[:, 2].max() - 0.052) < 1e-12


def test_art_deterministic():
    vs = {v["name"]: v for v in variants()}
    a1, a2 = art.box_atlas(vs["scalpel_15"], seed=4), art.box_atlas(vs["scalpel_15"], seed=4)
    assert a1.shape == (1024, 1536, 3) and np.array_equal(a1, a2)
    assert not np.array_equal(a1, art.box_atlas(vs["box_amox"], seed=4))
    v1 = art.vial_label(vs["vial_epi"], seed=1)
    assert v1.shape == (512, 1024, 3) and np.array_equal(v1, art.vial_label(vs["vial_epi"], seed=1))
    assert tuple(int(x) for x in v1[2, 2]) == art.bgr(vs["vial_epi"]["art"]["glass"])  # 띠 밖은 유리 색


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok {name}")
