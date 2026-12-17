# 전체 검증 영상 (verify_video.py) 의 순수 함수 시험: 가까운 시각 고르기, 앱 화면·마스트 기록 찾기, 누적 recall, 장면별 구간, 도착 오차, 자막, 패널 크기
# 실행: CUDA_VISIBLE_DEVICES="" python3 tests/test_verify_video.py (isaac_scenes 폴더에서, Kit 없음)
import math
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import verify_video as vv  # noqa: E402

EVENTS = [
    {"t_sim": 1.0, "type": "pick_start"}, {"t_sim": 30.0, "type": "pick_end", "ok": True},
    {"t_sim": 31.0, "type": "load_start"}, {"t_sim": 45.0, "type": "load_end", "ok": True, "loaded": True},
    {"t_sim": 50.0, "type": "pick_start"}, {"t_sim": 80.0, "type": "pick_end", "ok": True},
    {"t_sim": 81.0, "type": "load_start"}, {"t_sim": 95.0, "type": "load_end", "ok": True, "loaded": True},
    {"t_sim": 96.0, "type": "go", "dest": "입원실 C"}, {"t_sim": 150.0, "type": "arrive", "dest": "입원실 C", "dist_m": 0.04},
    {"t_sim": 151.0, "type": "unload_start"}, {"t_sim": 165.0, "type": "unload_end", "ok": True},
    {"t_sim": 166.0, "type": "place_start"}, {"t_sim": 190.0, "type": "place_end", "ok": True},
    {"t_sim": 190.5, "type": "delivered", "i": 1, "n": 2, "to": "입원실 C"}, {"t_sim": 191.0, "type": "go", "dest": "입원실 B"},
]


def rec(t, side, op="pick", station="pharmacy", cube=0, gts=(), preds=()):
    return {"t_sim": t, "side": side, "op": op, "station": station, "cube": cube, "fid": f"V{int(t * 10):06d}", "gts": list(gts), "preds": list(preds)}


def test_nearest_and_shots():
    assert vv.nearest([], 1.0) is None and vv.nearest([1.0, 2.0, 3.0], 2.4) == 1 and vv.nearest([1.0, 2.0, 3.0], 2.6) == 2
    assert vv.nearest([1.0, 2.0], -5.0) == 0 and vv.nearest([1.0, 2.0], 9.0) == 1 and vv.nearest([1.0, 2.0], 1.5) == 0
    d = tempfile.mkdtemp(prefix="vv_app_")
    with open(os.path.join(d, "app.csv"), "w") as f:
        f.write("i,wall_s,t_sim,file,dest,k,last\n0,0.0,,shots/000000.jpg,,,\n1,0.3,10.0,shots/000001.jpg,,,\n2,0.6,10.2,shots/000002.jpg,약국,0,\n")
    s = vv.Shots(d)
    assert s.t == [10.0, 10.2] and s.at(10.15).endswith("000002.jpg") and s.at(9.0).endswith("000001.jpg") and s.at(20.0) is None
    assert vv.Shots(None).at(1.0) is None and vv.Shots(os.path.join(d, "none")).at(1.0) is None


def test_mast_side_and_cumulative():
    g_item, g_cube = {"cls": 4, "hit": True}, {"cls": 0, "hit": False}
    recs = [rec(1.0, "left", gts=[g_item]), rec(1.0, "right", gts=[g_item, g_cube]), rec(1.1, "right", gts=[g_item]),
            rec(1.1, "left"), rec(5.0, "left", op="place", station="ward_c", cube=2, gts=[g_item]), rec(5.0, "right", op="place", station="ward_c", cube=2)]
    m = vv.Mast(recs)
    assert m.side == {("pick", "pharmacy", 0): "right", ("place", "ward_c", 2): "left"}
    assert [(r["t_sim"], r["side"]) for r in m.recs] == [(1.0, "right"), (1.1, "right"), (5.0, "left")]
    assert m.at(1.08)["t_sim"] == 1.1 and m.at(3.0) is None and m.at(5.2)["side"] == "left"
    c = vv.Cumulative(m.all)
    assert c.upto(0.5) == {"items": (0, 0, None), "cubes": (0, 0, None)}
    assert c.upto(1.0) == {"items": (2, 2, 1.0), "cubes": (0, 1, 0.0)}
    assert c.upto(math.inf)["items"] == (4, 4, 1.0)
    assert vv.op_numbers(m.recs) == {("pick", "pharmacy", 0): (1, 1), ("place", "ward_c", 2): (1, 1)}


def test_segments_and_chapters():
    assert vv.typed_segments(EVENTS)[:3] == [("pick", 1.0, 30.0), ("load", 31.0, 45.0), ("pick", 50.0, 80.0)]
    ch = vv.chapters(EVENTS)
    assert ch == {"V3a_pick": (0.0, 31.0), "V3b_load": (30.0, 46.0), "V3c_transport": (95.0, 151.0), "V3d_deliver": (150.0, 191.5)}
    assert vv.chapters([{"t_sim": 1.0, "type": "pick_start"}]) == {}


def test_stop_plan_arrival_click():
    stops = [{"dest": "입원실 C", "t0_sim": 96.0, "sim_s": 54.0, "plans": [{"t_sim": 97.0, "pts": [[0, 0], [1, 1]]}, {"t_sim": 120.0, "pts": [[2, 2], [3, 3]]}]},
             {"dest": "x", "t0_sim": None}]
    sp = vv.stop_spans(stops)
    assert [(a, b) for a, b, _ in sp] == [(96.0, 150.0)]
    assert vv.plan_in(stops[0]["plans"], 96.5) is None and vv.plan_in(stops[0]["plans"], 100.0) == [[0, 0], [1, 1]]
    assert vv.plan_in(stops[0]["plans"], 130.0) == [[2, 2], [3, 3]] and vv.plan_in(None, 1.0) is None
    rows = [(0, 10.0, 1.0, 2.0, 179.0), (1, 10.1, 1.03, 2.04, 179.0)]
    e, h = vv.arrival_err(rows, 10.12, {"x": 1.0, "y": 2.0, "yaw": -179.0})
    assert abs(e - 0.05) < 1e-9 and abs(h + 2.0) < 1e-9 and vv.arrival_err([], 1.0, {"x": 0, "y": 0, "yaw": 0}) == (None, None)
    clicks = [{"place": "약국", "t_click": 10.0, "t_accept": 10.4, "accept_wall_s": 0.8, "t_end": 50.0, "end_msg": "도착: 약국", "result": "done"},
              {"place": "로비", "t_click": 60.0, "result": "not_accepted"}]
    assert vv.click_at(clicks, 5.0) is None and vv.click_at(clicks, 55.0)["place"] == "약국" and vv.click_at(clicks, 61.0)["place"] == "로비"
    assert vv.v2_caption(None, 1.0) == "앱: 목적지 버튼을 누르기 전"
    assert vv.v2_caption(clicks[0], 10.2) == "앱: '약국' 버튼을 눌렀다"
    assert vv.v2_caption(clicks[0], 20.0) == "앱: 약국으로 가는 중 (누른 뒤 0.8 s 에 수락, 계획 선 표시)"
    assert vv.v2_caption(clicks[0], 51.0, 0.043) == "앱: 도착: 약국 (도착 오차 4.3 cm)"
    assert vv.v2_caption(clicks[1], 62.0) == "앱: '로비' 버튼을 눌렀다 (not_accepted)"


def test_panels_and_compose():
    from PIL import Image

    im = Image.new("RGB", (1920, 1200), (200, 0, 0))
    p = vv.fit(im, vv.PW, vv.PH)
    assert p.size == (vv.PW, vv.PH) and p.getpixel((0, 0)) == vv.DARK and p.getpixel((vv.PW // 2, vv.PH // 2)) == (200, 0, 0)
    assert vv.center_crop(Image.new("RGB", (960, 720)), 960, 510).size == (960, 510)
    F = vv.fonts_of(vv.tv.FONT)
    out = vv.compose([p] * 4, ["a", "b", "c", "d"], "자막", "sim 1.0 s", F)
    assert out.size == (1920, 1080)
    assert vv.placeholder("주행 중", F["big"], "부제", F["tag"]).size == (vv.PW, vv.PH)
    t = vv.clicks_table([{"place": "약국", "t_click": 1.0, "t_accept": 1.5, "accept_wall_s": 0.9, "t_end": 9.0, "result": "done",
                          "legs": [{"x": 0.0, "y": 0.0, "yaw": 0.0}]}], 10.0, [(0, 9.0, 0.03, 0.04, 1.0)], F["tag"], F["big"])
    assert t.size == (vv.PW, vv.PH)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
