# tour_video (자막·조사·위 화면 좌표) 시험 (Kit 없음, 직접 실행 또는 pytest)
# 실행: python3 tests/test_tour_video.py
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import tour_video as tv  # noqa: E402


def test_ro():
    assert [tv.ro(w) for w in ("약국", "로비", "진료실 1", "입원실 A", "처치실", "응급실", "접수", "진료실 3")] == \
        ["으로", "로", "로", "로", "로", "로", "로", "으로"]


def test_to_px():
    cam = {"top_h": 26.0, "focal": 18.0, "aperture": 20.955, "size": (960, 720), "every": 6}
    k = tv.px_per_m(cam)
    assert abs(k - 960 / (26.0 * 20.955 / 18.0)) < 1e-9
    assert tv.to_px(cam, (100.0, 50.0), (100.0, 50.0)) == (480.0, 360.0)
    u, v = tv.to_px(cam, (100.0, 50.0), (101.0, 51.0))  # 동쪽은 오른쪽, 북쪽은 위
    assert abs(u - (480 + k)) < 1e-9 and abs(v - (360 - k)) < 1e-9


def test_caption_at():
    ev = [{"t_sim": 10.0, "type": "go", "dest": "약국"}, {"t_sim": 30.0, "type": "leg", "dest": "약국", "k": 1, "n": 2, "to": "외래 동쪽"},
          {"t_sim": 50.0, "type": "arrive", "dest": "약국", "dist_m": 0.042, "heading_deg": -0.8},
          {"t_sim": 53.0, "type": "delivered", "dest": "약국"}, {"t_sim": 54.0, "type": "go", "dest": "입원실 A"}]
    assert tv.caption_at(ev, 7, 5.0) == "출발 준비"
    assert tv.caption_at(ev, 7, 10.0) == "배달 1/7: 약국으로 출발"
    assert tv.caption_at(ev, 7, 31.0) == "배달 1/7: 약국으로 가는 중 (구간 1/2 외래 동쪽 도착)"
    assert tv.caption_at(ev, 7, 51.0) == "배달 1/7: 약국 도착 (오차 4.2 cm, -0.8°)"
    assert tv.caption_at(ev, 7, 53.5) == "배달 1/7: 약국 배달 완료"
    assert tv.caption_at(ev, 7, 60.0) == "배달 2/7: 입원실 A로 출발"


def test_trim():
    rows = [(i, i * 0.1, 0.0, 0.0, 0.0) for i in range(1000)]
    ev = [{"t_sim": 30.0, "type": "go"}, {"t_sim": 60.0, "type": "delivered"}]
    kept = tv.trim(rows, ev)
    assert kept[0][1] == 28.0 and abs(kept[-1][1] - 63.0) < 1e-9 and tv.trim(rows, []) == rows


if __name__ == "__main__":
    test_ro()
    test_to_px()
    test_caption_at()
    test_trim()
    print("test_tour_video: 4개 통과")
