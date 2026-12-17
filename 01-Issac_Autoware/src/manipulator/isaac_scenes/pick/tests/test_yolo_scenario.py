# YOLO 시나리오 (config/deliver_basket_yolo.yaml) 시험: deliver_basket.yaml 과 겹치는 키가 같고, appearance·capture 가 라벨 규약과 맞으며, 옛 시나리오는 태그 그대로
# + 마커 없는 집기 판 (deliver_basket_v4_yolo.yaml, 12-14) 은 v4 와 appearance·perception.yolo 만 다르다
# 실행: CUDA_VISIBLE_DEVICES="" python3 tests/test_yolo_scenario.py (pick 폴더에서)
import colorsys
import os
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import yolo_labels as yl  # noqa: E402

CFG = os.path.join(HERE, "..", "..", "config")


def load(name):
    return yaml.safe_load(open(os.path.join(CFG, name)))


def test_yaml_matches_basket():
    y, b = load("deliver_basket_yolo.yaml"), load("deliver_basket.yaml")
    assert set(y) - set(b) == {"appearance", "capture"} and not set(b) - set(y)
    for k in b:
        assert y[k] == b[k], k


def test_appearance_matches_labels():
    y = load("deliver_basket_yolo.yaml")
    ap, cap = y["appearance"], y["capture"]
    assert ap["tag"] is False and tuple(ap["classes"]) == yl.CLASSES
    assert len(ap["colors"]) == len(y["cubes"]) == len(yl.CLASSES)
    hues = [colorsys.rgb_to_hsv(*c)[0] * 360.0 for c in ap["colors"]]
    for i in range(len(hues)):  # 클래스 색끼리 색상 60° 넘게 떨어진다 (조명 색이 바뀌어도 헷갈리지 않게)
        for j in range(i + 1, len(hues)):
            d = abs(hues[i] - hues[j]) % 360.0
            assert min(d, 360.0 - d) > 60.0, (i, j, hues)
    assert int(cap["stow_n"]) >= 1 and int(cap["stride"]) >= 1 and 50 <= int(cap["jpeg_quality"]) <= 100


def test_old_scenarios_keep_tags():
    for name in ("deliver_basket.yaml", "deliver_pharmacy.yaml", "pick_g2.yaml"):
        c = load(name)
        assert "appearance" not in c and "capture" not in c, name


def test_v4_yolo_is_v4_plus_yolo():
    y, v4, ycap = load("deliver_basket_v4_yolo.yaml"), load("deliver_basket_v4.yaml"), load("deliver_basket_yolo.yaml")
    assert set(y) - set(v4) == {"appearance"} and not set(v4) - set(y)
    for k in v4:
        if k == "perception":
            assert {kk: vv for kk, vv in y[k].items() if kk != "yolo"} == v4[k]
        else:
            assert y[k] == v4[k], k
    assert y["appearance"] == ycap["appearance"]  # YOLO 학습 데이터 (pick_cube3_v1) 를 찍은 큐브와 같은 모습
    yo = y["perception"]["yolo"]
    assert tuple(yo["names"]) == yl.CLASSES and set(y["appearance"]["classes"]) <= set(yo["names"])
    assert yo["weights"].endswith(".torchscript") and 0 < float(yo["max_side_err"]) < 0.02
    assert "yolo" not in v4["perception"]  # 기본 시나리오는 태그 그대로


if __name__ == "__main__":
    test_yaml_matches_basket()
    test_appearance_matches_labels()
    test_old_scenarios_keep_tags()
    test_v4_yolo_is_v4_plus_yolo()
    print("test_yolo_scenario: 4개 통과")
