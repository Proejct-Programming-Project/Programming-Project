# site_interior (벽·출입구·소품 배치 검사·조명 격자·스캔 위치 빼기) 가 판정 기준 (context-notes 11-07 방 절) 을 맞추는지 보는 시험 (Kit 없음, 직접 실행)
# 실행: CUDA_VISIBLE_DEVICES="" ~/Jazzy/Isaac/IsaacSim_6.1.0/python.sh sitegen/tests/test_site_interior.py
import os
import sys

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import site_interior as si  # noqa: E402

CFG = yaml.safe_load(open(os.path.join(HERE, "..", "..", "config", "site", "hospital_site.yaml")))


def test_geometry():
    a = si.corners(0.0, 0.0, 2.0, 1.0, 0.0)
    assert np.allclose(a.min(0), [-1.0, -0.5]) and np.allclose(a.max(0), [1.0, 0.5])
    b = si.corners(0.0, 0.0, 2.0, 1.0, 90.0)  # 90° 돌리면 가로·세로가 바뀐다
    assert np.allclose(b.min(0), [-0.5, -1.0]) and np.allclose(b.max(0), [0.5, 1.0])
    assert si.overlap(a, si.corners(1.5, 0.0, 2.0, 1.0, 0.0))
    assert not si.overlap(a, si.corners(2.0, 0.0, 2.0, 1.0, 0.0))  # 맞닿기만
    assert not si.overlap(si.corners(0, 0, 2, 2, 45), si.corners(2.9, 0, 2, 2, 45))  # 45° 마름모 사이 틈
    assert si.hits_circle(a, 0.0, 0.0, 0.1) and si.hits_circle(a, 1.5, 0.0, 0.6) and not si.hits_circle(a, 1.5, 0.0, 0.4)
    items = si.expand_items([{"a": "x", "from": [0, 0], "step": [1, 2], "n": 3, "yaw": 90}, {"a": "y", "at": [5, 5], "z": 0.8}])
    assert items == [("x", 0, 0, 90.0, 0.0), ("x", 1, 2, 90.0, 0.0), ("x", 2, 4, 90.0, 0.0), ("y", 5.0, 5.0, 0.0, 0.8)]


def test_walls():
    styles = {"s": {"wall": [1, 0, 0], "floor": [0, 1, 0]}}
    boxes, doors = si.wall_boxes([{"from": [0.0, 5.0], "to": [10.0, 5.0], "style": "s", "doors": [[7.0, 3.0], [2.0, 2.0]]},
                                  {"from": [0.0, 0.0], "to": [0.0, 4.0], "style": "s"}], styles, h=3.0, t=0.2)
    assert [b["box"] for b in boxes] == [[0.0, 1.0, 4.9, 5.1], [3.0, 5.5, 4.9, 5.1], [8.5, 10.0, 4.9, 5.1], [-0.1, 0.1, 0.0, 4.0]]
    assert [(d["x"], d["y"], d["width"]) for d in doors] == [(2.0, 5.0, 2.0), (7.0, 5.0, 3.0)]
    assert si.door_zones(doors)[1] == [7.0 - 2.0, 7.0 + 2.0, 3.0, 7.0]  # 폭 3 + 양옆 0.5, 앞뒤 2 m
    for bad in ([[0.5, 2.0]], [[9.5, 2.0]], [[4.0, 3.0], [5.0, 3.0]]):  # 벽 끝을 넘거나 서로 겹친 출입구
        try:
            si.wall_boxes([{"from": [0.0, 0.0], "to": [10.0, 0.0], "style": "s", "doors": bad}], styles)
            raise AssertionError(f"출입구 {bad} 를 받으면 안 된다")
        except ValueError:
            pass
    try:
        si.wall_boxes([{"from": [0.0, 0.0], "to": [3.0, 4.0], "style": "s"}], styles)
        raise AssertionError("비스듬한 벽을 받으면 안 된다")
    except ValueError:
        pass


def test_check_catches():
    meta = {"box": {"size": np.array([1.0, 1.0, 1.0])}}
    clear = {"rects": [[10.0, 12.0, 0.0, 10.0]], "circles": [[0.0, 20.0, 2.0]]}
    placed = [("box", 9.3, 5.0, 0.0, 0.0), ("box", 0.0, 17.6, 0.0, 0.0), ("box", 5.0, 5.0, 0.0, 0.0), ("box", 5.5, 5.0, 0.0, 0.0),
              ("box", 5.2, 5.0, 0.0, 0.8)]
    bad = si.check(placed, meta, [{"box": [5.4, 5.6, 0.0, 10.0], "h": 2}], clear, 0.3)
    assert len(bad["clear"]) == 2, bad["clear"]  # 길 띠 (9.8+0.3 ≥ 10) 와 원 (18.1+0.3 ≥ 18)
    assert len(bad["overlap"]) == 3  # 바닥 상자 둘, 둘 다 칸막이와. 책상 위 (z 0.8) 는 빼고
    mask = np.zeros((100, 100), bool)
    mask[:, :60] = True  # x < 6 만 실내 (0.1 m 칸)
    bad = si.check([("box", 3.0, 3.0, 0.0, 0.0), ("box", 5.9, 3.0, 0.0, 0.0)], meta, [], {}, 0.3, (mask, np.zeros(2), 0.1))
    assert bad["region"] == ["box@(5.9,3.0)"]
    # 벽과 겹친 소품, 문 앞뒤 자리에 든 소품, 로봇 길에 걸친 벽
    walls = [{"box": [0.0, 10.0, 29.9, 30.1]}, {"box": [11.0, 11.2, 0.0, 3.0]}]
    bad = si.check([("box", 2.0, 30.4, 0.0, 0.0), ("box", 7.0, 32.0, 0.0, 0.0)], meta, [], clear, 0.3, None, walls,
                   [[5.0, 9.0, 28.0, 32.0]])
    assert len(bad["overlap"]) == 1 and "wall" in bad["overlap"][0], bad
    assert sum("rect[5.0, 9.0" in c for c in bad["clear"]) == 1 and sum(c.startswith("wall") for c in bad["clear"]) == 1, bad


def test_tables():
    boxes, polys, info = si.table_boxes([{"name": "a", "station": "s", "center": [1.0, 2.0], "yaw": 0, "size": [0.6, 1.8, 0.72]},
                                         {"name": "b", "center": [5.0, 5.0], "yaw": -270, "size": [0.6, 0.8, 0.72]}])
    a = [b for b in boxes if b["table"] == "a"]
    assert len(a) == 5 and len(boxes) == 10  # 윗판 + 다리 4개씩
    top = a[0]
    assert np.allclose(top["box"], [0.7, 1.3, 1.1, 2.9]) and np.isclose(top["z0"], 0.68) and np.isclose(top["z0"] + top["h"], 0.72)
    for leg in a[1:]:  # 다리는 바닥부터 윗판 밑까지, 윗판 안쪽 0.03 m
        x0, x1, y0, y1 = leg["box"]
        assert leg["z0"] == 0.0 and np.isclose(leg["h"], 0.68) and np.isclose(x1 - x0, 0.05)
        assert 0.7 + 0.03 - 1e-9 <= x0 and x1 <= 1.3 - 0.03 + 1e-9 and 1.1 + 0.03 - 1e-9 <= y0 and y1 <= 2.9 - 0.03 + 1e-9
    assert info[1]["yaw"] == 90.0 and np.allclose(polys[1][1].min(0), [4.6, 4.7]) and np.allclose(polys[1][1].max(0), [5.4, 5.3])  # 깊이가 y
    try:
        si.table_boxes([{"name": "c", "center": [0, 0], "yaw": 45, "size": [1, 1, 1]}])
        raise AssertionError("비스듬한 탁자를 받으면 안 된다")
    except ValueError:
        pass
    # 검사. 원에 든 탁자 (여유 포함), 소품과 겹친 탁자, 벽과 겹친 탁자, 탁자끼리
    meta = {"box": {"size": np.array([1.0, 1.0, 1.0])}}
    _, tp, _ = si.table_boxes([{"name": "t1", "center": [0.0, 3.6], "yaw": 90, "size": [0.6, 0.8, 0.72]},
                               {"name": "t2", "center": [10.0, 0.0], "yaw": 0, "size": [0.6, 0.8, 0.72]},
                               {"name": "t3", "center": [20.0, 0.0], "yaw": 0, "size": [0.6, 0.8, 0.72]},
                               {"name": "t4", "center": [20.5, 0.0], "yaw": 0, "size": [0.6, 0.8, 0.72]}])
    bad = si.check([("box", 10.6, 0.0, 0.0, 0.0)], meta, [], {"circles": [[0.0, 0.0, 3.5]]}, 0.3,
                   walls=[{"box": [19.0, 19.75, -1.0, 1.0]}], tables=tp)
    assert bad["clear"] == ["table:t1 ∩ circle[0.0, 0.0, 3.5]"], bad["clear"]  # 앞변 3.3 − 여유 0.3 = 3.0 < 3.5
    assert sorted(bad["overlap"]) == sorted(["table:t2 ∩ box@(10.6,0.0)", "table:t3 ∩ wall[19.0, 19.75, -1.0, 1.0]",
                                             "table:t3 ∩ table:t4"]), bad["overlap"]


def test_filter_positions():
    polys = [si.corners(0.0, 0.0, 2.0, 2.0, 0.0)]
    keep, n = si.filter_positions([[0.0, 0.0, 0.0], [0.9, 0.9, 180.0], [1.1, 0.0, 0.0], [5.0, 5.0, 0.0]], polys)
    assert n == 2 and keep == [[1.1, 0.0, 0.0], [5.0, 5.0, 0.0]]


def test_lights():
    L = si.light_grid(CFG["interior"]["lights"])
    assert len(L) == 39, len(L)
    for x, y, z, w, h, inten in L:
        assert 5.5 < z < 11.0 and 0.99 * CFG["interior"]["lights"]["base"] * (z / 6.0) ** 2 <= inten <= 3.01 * CFG["interior"]["lights"]["base"] * (z / 6.0) ** 2
    lobby = [l for l in L if 176.7 < l[0] < 205.7 and 62.4 < l[1] < 78.2 and l[2] < 7]
    assert len(lobby) == 6
    for r in CFG["interior"]["rooms"]:  # 방마다 조명이 하나 이상
        x0, x1, y0, y1 = r["rect"]
        assert any(x0 < l[0] < x1 and y0 < l[1] < y1 for l in L), r["name"]


def test_config_layout():
    ic = CFG["interior"]
    placed, meta, walls, doors, parts, floors = si.layout(CFG)
    m = np.load(os.path.expanduser(ic["region"]))
    _, tpolys, tinfo = si.table_boxes(ic["tables"])
    bad = si.check(placed, meta, parts, ic["clear"], ic["margin"], (m["region"], m["origin"], float(m["src_res"])), walls,
                   si.door_zones(doors), tpolys)
    assert not any(bad.values()), {k: v[:5] for k, v in bad.items() if v}
    assert sorted(t["station"] for t in tinfo) == ["pharmacy", "ward_a", "ward_b", "ward_c"]
    assert all(np.isclose(t["size"][2], 0.72) for t in tinfo)  # 윗면 = 학습 탁자 높이
    used = {p[0] for p in placed}
    assert used == set(ic["assets"]), set(ic["assets"]) ^ used  # 안 쓰는 에셋을 받지 않는다
    assert set(ic["colors"]) == set(ic["assets"])  # 모든 소품에 색 (빨간 '재질 없음' 이 나오지 않게)
    assert all(d["width"] >= 3.0 - 1e-9 for d in doors) and len(doors) == 21, (len(doors), [d["width"] for d in doors])  # 3 m 이상, 지나가는 방은 둘씩
    for r in ic["rooms"]:  # 방마다 출입구가 하나 이상 (창고 포함)
        x0, x1, y0, y1 = r["rect"]
        assert any(x0 - 0.01 <= d["x"] <= x1 + 0.01 and y0 - 0.01 <= d["y"] <= y1 + 0.01 for d in doors), r["name"]
    print(f"  배치 {len(placed)}개, 벽 상자 {len(walls)}개, 출입구 {len(doors)}개, 커튼 {len(parts)}개, 바닥 판 {len(floors)}개, "
          f"에셋 {len(used)}종")


if __name__ == "__main__":
    test_geometry()
    test_walls()
    test_check_catches()
    test_tables()
    test_filter_positions()
    test_lights()
    test_config_layout()
    print("test_site_interior: 7개 통과")
