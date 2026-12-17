# deliver_video 의 순수 함수 (팔 동작 구간, 배속별 프레임 고르기, 배달 자막) 시험 (Kit 없음, 직접 실행)
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import deliver_video as dv  # noqa: E402

EVENTS = [
    {"t_sim": 1.0, "type": "pick_start", "i": 1, "n": 3, "from": "약국", "to": "입원실 A"},
    {"t_sim": 21.0, "type": "pick_end", "i": 1, "n": 3, "ok": True, "retries": 1, "from": "약국", "to": "입원실 A"},
    {"t_sim": 22.0, "type": "go", "dest": "입원실 A", "ok": True},
    {"t_sim": 50.0, "type": "leg", "dest": "입원실 A", "k": 2, "n": 5, "to": "접수", "dist_m": 0.04, "heading_deg": 0.5},
    {"t_sim": 120.0, "type": "arrive", "dest": "입원실 A", "dist_m": 0.043, "heading_deg": 0.2},
    {"t_sim": 125.0, "type": "place_start", "i": 1, "n": 3, "from": "약국", "to": "입원실 A"},
    {"t_sim": 150.0, "type": "place_end", "i": 1, "n": 3, "ok": True, "place_err_m": 0.012, "from": "약국", "to": "입원실 A"},
    {"t_sim": 150.5, "type": "delivered", "i": 1, "n": 3, "from": "약국", "to": "입원실 A"},
    {"t_sim": 151.0, "type": "go", "dest": "약국", "ok": True},
]


def test_segments_and_speed():
    segs = dv.segments(EVENTS)
    assert segs == [(1.0, 21.0), (125.0, 150.0)]
    assert dv.speed_at(10.0, segs, 8, 2) == 2 and dv.speed_at(60.0, segs, 8, 2) == 8


def test_schedule():
    times = [0.1 * i for i in range(0, 1601)]  # 0..160 s 를 0.1 s 마다
    segs = [(10.0, 20.0)]
    sch = dv.schedule(times, segs, 8.0, 2.0, 30.0)
    idx = [i for i, _ in sch]
    assert idx == sorted(idx) and idx[0] == 0 and idx[-1] >= 1590
    n_station = sum(1 for i, sp in sch if sp == 2.0)
    assert abs(n_station - 10.0 * 30 / 2) <= 2  # 팔 구간 10 s 는 2배속 30 fps 로 150 프레임
    assert abs(len(sch) - (150 / 8 * 30 + 150)) <= 3  # 나머지 150 s 는 8배속


def test_captions():
    assert dv.caption_at(EVENTS, 0.5) == "출발 준비"
    assert "약국 탁자에서 약 집는 중" in dv.caption_at(EVENTS, 5.0)
    assert dv.caption_at(EVENTS, 21.5) == "배달 1/3: 약을 집었다 (다시 하기 1번)"
    assert dv.caption_at(EVENTS, 60.0) == "배달 1/3: 입원실 A로 운반 중 (구간 2/5)"
    assert dv.caption_at(EVENTS, 121.0) == "배달 1/3: 입원실 A 도착 (오차 4.3 cm)"
    assert dv.caption_at(EVENTS, 150.2) == "배달 1/3: 입원실 A 탁자에 놓았다 (오차 1.2 cm)"
    assert dv.caption_at(EVENTS, 150.7) == "배달 1/3 완료: 입원실 A"
    assert dv.caption_at(EVENTS, 152.0) == "배달 2/3: 약국으로 가는 중"


BASKET_EVENTS = [
    {"t_sim": 1.0, "type": "pick_start", "i": 1, "n": 3, "from": "약국", "to": "입원실 A", "slot": "L1", "cube": 0},
    {"t_sim": 20.0, "type": "pick_end", "i": 1, "n": 3, "ok": True, "retries": 0, "from": "약국", "to": "입원실 A", "slot": "L1", "cube": 0},
    {"t_sim": 21.0, "type": "load_start", "i": 1, "n": 3, "from": "약국", "to": "입원실 A", "slot": "L1", "cube": 0},
    {"t_sim": 30.0, "type": "load_end", "i": 1, "n": 3, "ok": True, "loaded": True, "err_mm": 7.4, "from": "약국", "to": "입원실 A", "slot": "L1",
     "cube": 0},
    {"t_sim": 31.0, "type": "pick_start", "i": 2, "n": 3, "from": "약국", "to": "입원실 C", "slot": "L2", "cube": 1},
    {"t_sim": 50.0, "type": "pick_end", "i": 2, "n": 3, "ok": True, "retries": 0, "from": "약국", "to": "입원실 C", "slot": "L2", "cube": 1},
    {"t_sim": 51.0, "type": "load_start", "i": 2, "n": 3, "from": "약국", "to": "입원실 C", "slot": "L2", "cube": 1},
    {"t_sim": 60.0, "type": "load_end", "i": 2, "n": 3, "ok": True, "loaded": True, "err_mm": 3.0, "from": "약국", "to": "입원실 C", "slot": "L2",
     "cube": 1},
    {"t_sim": 61.0, "type": "go", "dest": "입원실 C", "ok": True},
    {"t_sim": 90.0, "type": "leg", "dest": "입원실 C", "k": 1, "n": 4, "to": "접수", "dist_m": 0.04, "heading_deg": 0.5},
    {"t_sim": 120.0, "type": "arrive", "dest": "입원실 C", "dist_m": 0.04, "heading_deg": 0.2},
    {"t_sim": 121.0, "type": "unload_start", "i": 2, "n": 3, "from": "약국", "to": "입원실 C", "slot": "L2", "cube": 1},
    {"t_sim": 130.0, "type": "unload_end", "i": 2, "n": 3, "ok": True, "retries": 0, "from": "약국", "to": "입원실 C", "slot": "L2", "cube": 1},
    {"t_sim": 131.0, "type": "place_start", "i": 2, "n": 3, "from": "약국", "to": "입원실 C", "slot": "L2", "cube": 1},
    {"t_sim": 150.0, "type": "place_end", "i": 2, "n": 3, "ok": True, "place_err_m": 0.011, "from": "약국", "to": "입원실 C", "slot": "L2",
     "cube": 1},
    {"t_sim": 150.5, "type": "delivered", "i": 2, "n": 3, "from": "약국", "to": "입원실 C", "slot": "L2", "cube": 1},
    {"t_sim": 151.0, "type": "go", "dest": "입원실 B", "ok": True},
]


def test_captions_basket():
    cap = dv.caption_at
    assert cap(BASKET_EVENTS, 10.0) == "싣기 1/3: 약국 탁자에서 약 집는 중 (도킹 → 태그 검출 → 집기 → 쥐기)"
    assert cap(BASKET_EVENTS, 25.0) == "싣기 1/3: 바구니 칸 L1에 싣는 중"
    assert cap(BASKET_EVENTS, 30.5) == "싣기 1/3: 바구니 칸 L1에 실었다 (칸 가운데에서 7 mm)"
    assert cap(BASKET_EVENTS, 70.0) == "배달 1/3: 입원실 C로 가는 중 (바구니 2개)"
    assert cap(BASKET_EVENTS, 95.0) == "배달 1/3: 입원실 C로 가는 중 (구간 1/4, 바구니 2개)"
    assert cap(BASKET_EVENTS, 125.0) == "배달 1/3: 바구니 칸 L2에서 꺼내는 중"
    assert cap(BASKET_EVENTS, 130.5) == "배달 1/3: 바구니에서 꺼냈다"
    assert cap(BASKET_EVENTS, 140.0) == "배달 1/3: 입원실 C 탁자에 놓는 중"
    assert cap(BASKET_EVENTS, 150.7) == "배달 1/3 완료: 입원실 C"
    assert cap(BASKET_EVENTS, 152.0) == "배달 2/3: 입원실 B로 가는 중 (바구니 1개)"
    assert dv.segments(BASKET_EVENTS)[:2] == [(1.0, 20.0), (21.0, 30.0)]  # 싣기도 팔 구간


def test_captions_basket_go_at_last_load_time():
    """실제 판은 마지막 싣기 끝과 첫 출발이 같은 sim 시각이다 (12-03 D5 168.767, 12-05 S0c2 68.683). 그 출발부터 배달로 센다."""
    ev = [dict(e, t_sim=60.0) if e["type"] == "go" and e["t_sim"] == 61.0 else e for e in BASKET_EVENTS]
    assert dv.caption_at(ev, 70.0) == "배달 1/3: 입원실 C로 가는 중 (바구니 2개)"
    assert dv.caption_at(ev, 125.0) == "배달 1/3: 바구니 칸 L2에서 꺼내는 중"
    assert dv.caption_at(ev, 30.5) == "싣기 1/3: 바구니 칸 L1에 실었다 (칸 가운데에서 7 mm)"


if __name__ == "__main__":
    test_segments_and_speed()
    test_schedule()
    test_captions()
    test_captions_basket()
    test_captions_basket_go_at_last_load_time()
    print("test_deliver_video: 5개 통과")
