# 마스트 녹화 YOLO 평가 (pick/mast_yolo_eval.py) 시험: 단계·정지 판별, 짝 상태 (맞힘·혼동·기준 밑·오검출), 지표·판정, 정답 라벨, 그림
# 실행: CUDA_VISIBLE_DEVICES="" python3 tests/test_mast_yolo_eval.py (pick 폴더에서, ultralytics 없이)
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import items as itm  # noqa: E402
import mast_yolo_eval as my  # noqa: E402
import pick_detect as pdet  # noqa: E402
import test_items_dataset as tid  # noqa: E402
import yolo_labels as yl  # noqa: E402

ROOT = os.path.join(HERE, "..", "..")


def lab(cls, box, keep=True, px=500):
    return {"cls": cls, "box": box, "keep": keep, "px": px, "occlusion": 0.1}


def test_phase_of():
    assert my.phase_of({"op": "pick", "step": "move", "arm_state": None}) == "move"
    assert my.phase_of({"op": "pick", "step": "pick", "arm_state": "DETECT"}) == "detect"
    assert my.phase_of({"op": "pick", "step": "pick", "arm_state": "POLICY"}) == "pick"
    assert my.phase_of({"op": "pick", "step": "arm", "arm_state": None}) == "pick"
    assert my.phase_of({"op": "place", "step": "release", "arm_state": None}) == "place"
    assert my.phase_of({"op": "place", "step": "move", "arm_state": None}) == "move"


def test_phases_dock_leave():
    def raw(fid, t, op, station, cube, step, arm=None):
        return {"fid": fid, "t_sim": t, "op": op, "station": station, "cube": cube, "step": step, "arm_state": arm}

    rs = [raw("a", 1.0, "pick", "pharmacy", 0, "move"), raw("b", 2.0, "pick", "pharmacy", 0, "pick", "DETECT"),
          raw("c", 3.0, "pick", "pharmacy", 0, "pick", "POLICY"), raw("d", 4.0, "pick", "pharmacy", 0, "move"),
          raw("e", 9.0, "pick", "pharmacy", 1, "move"), raw("f", 20.0, "place", "ward_c", 2, "move"), raw("g", 21.0, "place", "ward_c", 2, "release"),
          raw("h", 22.0, "place", "ward_c", 2, "move"), raw("i", 30.0, "pick", "pharmacy", 0, "move")]
    p = my.phases(list(reversed(rs)))  # 순서와 무관, 같은 키가 떨어져 다시 나오면 다른 묶음
    assert p == {"a": "dock", "b": "detect", "c": "pick", "d": "leave", "e": "dock", "f": "dock", "g": "place", "h": "leave", "i": "dock"}


def test_motion_flags():
    def raw(fid, t, x, yaw=0.0):
        c, s = np.cos(yaw), np.sin(yaw)
        return {"fid": fid, "t_sim": t, "base": {"pos": [x, 0.0, 0.0], "R": [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]}}

    rs = [raw("a", 0.0, 1.0), raw("b", 0.1, 1.0005), raw("c", 0.2, 1.0005), raw("d", 0.3, 1.03), raw("e", 0.4, 1.06),
          raw("f", 5.0, 2.0), raw("g", 7.0, 2.0), raw("h", 7.1, 2.0, yaw=np.radians(0.5))]
    f = my.motion_flags(list(reversed(rs)))  # 순서와 무관
    assert f["a"] is True and f["b"] is True  # 0.5 mm / 0.1 s = 0.5 cm/s 는 섬
    assert f["c"] is False and f["d"] is False and f["e"] is False  # 이웃 하나라도 30 cm/s 면 움직임
    assert f["f"] is None  # 0.25 s 안 이웃 없음
    assert f["g"] is False and f["h"] is False  # 0.5° / 0.1 s = 5 °/s 회전


def test_evaluate_statuses():
    A, B, C = [100, 100, 200, 200], [400, 100, 500, 220], [800, 800, 830, 820]
    labs = [lab(3, A), lab(4, B), lab(5, C, keep=False, px=60), lab(6, None, keep=False, px=0)]
    pboxes = [[102, 98, 201, 203], [405, 102, 498, 221], [801, 801, 829, 821], [1500, 900, 1600, 1000], [110, 105, 205, 210]]
    pcls, pconf = [3, 7, 5, 6, 3], [0.9, 0.8, 0.5, 0.4, 0.3]
    gts, preds = my.evaluate(labs, pboxes, pcls, pconf)
    assert [g["cls"] for g in gts] == [3, 4] and [g["hit"] for g in gts] == [True, False] and [g["found"] for g in gts] == [True, True]
    assert [p["status"] for p in preds] == ["tp", "confused", "dropped", "fp", "fp"]  # 마지막은 A 에 겹친 두 번째 예측 (중복)
    assert preds[0]["gt"] == 0 and preds[1]["gt"] == 1 and preds[3]["gt"] is None and preds[0]["kp"] is None
    g2, p2 = my.evaluate(labs, np.zeros((0, 4)), np.zeros(0, int), np.zeros(0), np.zeros((0, 4, 2)))
    assert [g["hit"] for g in g2] == [False, False] and p2 == []
    _, p3 = my.evaluate(labs[:1], [A], [3], [0.7], np.ones((1, 4, 2)))
    assert p3[0]["status"] == "tp" and p3[0]["kp"] == [[1.0, 1.0]] * 4


def rec(gts, preds, phase="detect", station="pharmacy", still=True, op="pick"):
    return {"fid": "V000000", "side": "left", "op": op, "phase": phase, "station": station, "still": still, "gts": gts, "preds": preds}


def test_summarize_report_judge():
    def g(cls, hit, found=None):
        return {"cls": cls, "hit": hit, "found": hit if found is None else found}

    def p(cls, status, gt=None):
        return {"cls": cls, "status": status, "gt": gt}

    r1 = rec([g(0, True), g(3, True), g(4, False, True)], [p(0, "tp", 0), p(3, "tp", 1), p(7, "confused", 2), p(5, "fp")])
    r2 = rec([g(1, False), g(5, True)], [p(5, "tp", 1), p(6, "dropped")], phase="place", station="ward_a", still=False, op="place")
    s = my.summarize([r1, r2])
    assert s["items"] == {"n": 3, "hit": 2, "recall": 0.6667, "found": 3, "found_rate": 1.0, "confusion": 0.3333}
    assert s["cubes"]["recall"] == 0.5 and s["cubes"]["found_rate"] == 0.5 and s["cubes"]["confusion"] == 0.0
    assert s["fp"] == 1 and s["fp_per_image"] == 0.5 and s["dropped_preds"] == 1
    pc = s["per_class"]
    assert pc["scalpel_box"]["precision"] == 0.0 and pc["medicine_box"]["recall"] == 0.0 and pc["syringe"]["precision"] == 0.5
    assert s["confusion_matrix"][4][7] == 1 and s["confusion_matrix"][3][3] == 1
    rep = my.report([r1, r2])
    assert set(rep["by_phase"]) == {"detect", "place"} and set(rep["by_station"]) == {"pharmacy", "ward_a"}
    assert set(rep["by_motion"]) == {"still", "moving"} and rep["by_motion"]["still"]["items"]["recall"] == 0.5
    j = my.judge(rep)
    assert rep["pick_folded"]["images"] == 1 and rep["pick_folded"]["cubes"]["recall"] == 1.0
    assert j["items_still_recall"] is False and j["cubes_folded_recall"] is True and j["items_confusion"] is False
    assert j["values"] == {"items_still_recall": 0.5, "cubes_folded_recall": 1.0, "items_confusion": 0.3333}
    empty = my.judge(my.report([rec([], [], phase="place", still=None, op="place")]))
    assert empty["items_still_recall"] is False and empty["cubes_folded_recall"] is False and empty["values"]["items_confusion"] is None


def test_labels_of_mast_raw():
    """MastRecorder 원자료 모양 (dr.cubes = [{k}], 큐브 cls, 고정 물건 static_items) 이 items_dataset 라벨 규칙을 그대로 지난다."""
    import pick_geometry as pg

    vs = tid.variants()
    tables = {"pharmacy": pg.Table((0.78, 0.0), 0.0, 0.6, 1.2, 0.72)}
    spots = [{"name": "bottle_b01", "station": "pharmacy", "at": [-0.05, -0.25]},
             {"name": "box_acet", "station": "pharmacy", "at": [-0.05, 0.25], "yaw_deg": 15.0}]
    items = itm.static_items(vs, tables, spots)
    cubes = [{"k": k, "cls": k, "pos": [0.78, 0.0, 0.72 + yl.HALF] if k == 0 else [0.0, 0.0, -2.0 - 0.2 * k], "quat_xyzw": [0.0, 0.0, 0.0, 1.0]}
             for k in range(3)]
    raw = {"cubes": cubes, "dr": {"cubes": [{"k": k} for k in range(3)], "items": items}}
    side, K, pos, R = tid.cams()[0]
    objs = my.ids.objects_of(raw, vs)
    mask = tid.render_mask(objs, K, pos, R)
    cam = {"K": K.tolist(), "pos": pos.tolist(), "R_ros": R.tolist()}
    labs = my.labels_of(raw, cam, mask, vs)
    kept = sorted(itm.CLASSES[x["cls"]] for x in labs if x["keep"])
    assert kept == ["cube_red", "medicine_box", "pill_bottle"], [(x["name"], x["px"], x["occlusion"]) for x in labs]
    gts, preds = my.evaluate(labs, [x["box"] for x in labs if x["keep"]], [x["cls"] for x in labs if x["keep"]], [0.9] * 3)
    assert all(x["hit"] for x in gts) and all(x["status"] == "tp" for x in preds)


def test_draw_and_pick_frames():
    img = np.zeros((600, 960, 3), dtype=np.uint8)
    r = rec([{"cls": 3, "box": [100, 100, 300, 300], "hit": True, "found": True}, {"cls": 4, "box": [900, 600, 1100, 800], "hit": False,
                                                                                     "found": False}],
            [{"cls": 3, "conf": 0.91, "box": [104, 98, 302, 297], "status": "tp", "gt": 0}])
    r["tag"] = [[1200, 400], [1300, 400], [1300, 500], [1200, 500]]
    out = my.draw_mast(img, r, band="test")
    assert out.shape == img.shape and not img.any() and out.any()
    top = out[298:303, 480:520]  # 못 맞힌 정답 위 변 (원본 y 600 → 반 크기 300) 은 빨강
    assert top[..., 2].max() >= 200 and top[..., :2].max() == 0
    recs = []
    for i in range(20):
        q = dict(r, fid=f"V{i:06d}", gts=[{"cls": i % 8, "box": [0, 0, 10, 10], "hit": i != 7, "found": i != 7}])
        recs.append(q)
    sel = my.pick_frames(recs, n=6)
    assert len(sel) == 6 and "V000007_left" in sel and len(set(sel)) == 6


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
