# scene_base.map_spec 가 기존 맵의 적재 방식 (경로·바닥 평면·조명·지도 창 범위) 을 고치기 전과 같게 두는지 보는 표 시험 (Kit 없음, 직접 실행)
# 실행: CUDA_VISIBLE_DEVICES="" ~/Jazzy/Isaac/IsaacSim_6.1.0/python.sh tests/test_scene_maps.py
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import scene_base as sb  # noqa: E402

# 고치기 전의 동작: 경로는 에셋 루트 상대, 바닥 평면은 empty·hospital 만, DistantLight 는 늘, 지도 창은 /World/Map
BEFORE = {
    "empty": (None, True),
    "grid": ("Isaac/Environments/Grid/default_environment.usd", False),
    "simple_room": ("Isaac/Environments/Simple_Room/simple_room.usd", False),
    "office": ("Isaac/Environments/Office/office.usd", False),
    "hospital": ("Isaac/Environments/Hospital/hospital.usd", True),
    "warehouse": ("Isaac/Environments/Simple_Warehouse/warehouse.usd", False),
}


def test_existing_maps_unchanged():
    for name, (path, ground) in BEFORE.items():
        s = sb.map_spec(name)
        assert s == {"path": path, "local": False, "ground_plane": ground, "distant_light": True,
                     "overview_prim": "/World/Map"}, (name, s)


def test_hospital_site():
    s = sb.map_spec("hospital_site")
    assert s["local"] and os.path.isabs(s["path"]) and s["path"].endswith("hospital_site.usda"), s
    assert not s["ground_plane"] and not s["distant_light"], s
    assert s["overview_prim"] == "/World/Map/Site/Road", s
    assert set(sb.MAPS) == set(BEFORE) | {"hospital_site"}, sorted(sb.MAPS)


if __name__ == "__main__":
    test_existing_maps_unchanged()
    test_hospital_site()
    print("test_scene_maps: 2개 통과")
