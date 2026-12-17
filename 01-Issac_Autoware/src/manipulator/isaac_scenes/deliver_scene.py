# 방 사이 물건 운반 장면 앱. 병원 부지 1층 약국 탁자에 큐브 3개 (태그 0·1·2) 를 두고, 정거장 상태기계로 도킹·집기 (학습 정책·실제 검출)·쥐기·운반·놓기 (IK)·나오기를 한다
"""방 사이 물건 운반 장면 앱 (pick_scene 의 PickWorld·ArmRunner·Perception 을 그대로 쓴다).

실행 (Isaac Sim 설치 폴더의 python.sh, isaac_scenes 폴더에서):
    탐침 (Autoware 없음). FK 대 장면, 운반 자세 외형, 약국 탁자 검출, 입원실 탁자 위 큐브 정지, HOLD trace
        python.sh deliver_scene.py --mode probe --probe fk,carry,detect,rest,hold --headless --out <폴더>
    정거장 시험 (Autoware 없음). 약국 집기 → 운반 주행 시험 → 입원실로 순간 이동 → 놓기 → 큐브 다시 놓기
        python.sh deliver_scene.py --mode test --cycles 30 --headless --out <폴더>
    Autoware 연동 (manual_control 과 같은 토픽·키보드에 팔 명령)
        python.sh deliver_scene.py --mode ros --ros2 --no-tf [--record <폴더>] [--headless]
        팔 명령 /isaac/arm/command "<seq> <명령> [인자]": pick <정거장> <큐브>, place <정거장>, stow, reset [seed],
        바구니 시나리오 (config/deliver_basket.yaml) 는 load <칸> [큐브] (쥔 큐브를 칸에), unload <칸> [큐브] (칸 큐브를 쥐어 운반 자세로)
        상태 /isaac/arm/status (JSON): seq, state (STOWED·CARRY·BUSY·FAULT), held, carrying, op, step, result, cubes, note, t (+ basket)
    바구니 투어 시험 (Autoware 없음). 투어마다 약국에서 집기 → 싣기 × 3 → 주행 시험 → 입원실마다 꺼내기 → 놓기
        python.sh deliver_scene.py --mode test --scenario config/deliver_basket.yaml --tours 10 --headless --out <폴더> [--load-only]

- 탁자는 부지 실내 층에 이미 있다 (site_interior tables). 기하는 rooms.json 에서 읽는다.
- 가상 관절 뿌리는 시나리오 root 정거장 (약국) 가운데 도킹 자세다. 팔을 쓰는 동안 베이스 마찰 0.1 (pick_scene v3) 이 관절 변위에 비례해서다.
- 도킹·놓기는 정답 자세로 맞춘다 (정밀 도킹 센서 가정). 물체 위치는 마스트 카메라 실제 태그 검출이다 (--no-detect 면 정답 TF).
- 인터록 1층. 정거장 일을 하는 동안 (BUSY·FAULT) cmd_vel·키보드를 무시하고, 순간 이동은 STOWED 일 때만 받는다.
"""
import argparse
import csv
import json
import math
import os
import time

import numpy as np
import yaml

import pick_scene as ps  # pick 폴더를 sys.path 에 넣는다
import scene_base as sb
import franka_kin as fk  # noqa: E402
import pick_detect as pdet  # noqa: E402
import pick_geometry as pg  # noqa: E402
import pick_policy as pp  # noqa: E402
import station_fsm as sf  # noqa: E402
import basket as bk  # noqa: E402
import yolo_capture as yc  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CUBE_PATH = "/World/DeliverCube{}"
BASKET_PATH = "/World/Robot/base_link/Basket"  # 데크 바구니 (base_link 자식 충돌 상자 → base_link compound 충돌체)
WARDS = ("ward_a", "ward_b", "ward_c")
PICK_KEYS = ("ok", "reason", "retries", "held", "t_takeover", "fingers_takeover", "drift_mm", "neighbor_mm", "clr_table", "dock_err_m",
             "dock_yaw_deg", "gap_min", "undock_err_m", "undock_yaw_deg", "t_total", "arm_base_mm")  # 정거장 시험 episodes.csv 열 (pick_ 붙임)
PLACE_KEYS = ("ok", "reason", "placed", "place_err_m", "tilt_deg", "on_table", "drop_m", "clr_table", "clr_cube_base", "dock_err_m", "dock_yaw_deg",
              "gap_min", "undock_err_m", "undock_yaw_deg", "drift_mm", "t_total", "path", "arm_base_mm")  # (place_ 붙임)


def wilson(k, n, z=1.96):
    """성공 k / n 의 Wilson 95% 구간."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 4), round(c + h, 4))


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def load_cfg(path):
    cfg = yaml.safe_load(open(path))
    for sec, key in (("policy", "npz"), ("perception", "marker_detect"), ("perception", "tag_dir")):
        cfg[sec][key] = os.path.expanduser(cfg[sec][key])
    rooms = json.load(open(os.path.expanduser(cfg["rooms_json"])))
    tables = {t["station"]: t for t in rooms.get("tables", [])}
    missing = [s for s in cfg["stations"] if s not in tables]
    if missing:
        raise SystemExit(f"rooms.json 에 정거장 탁자가 없다: {missing} (make_site.py --config 로 다시 만든다)")
    cfg["_tables"] = {s: pg.Table(t["center"], t["yaw"], *t["size"]) for s, t in tables.items() if s in cfg["stations"]}
    t = tables[cfg["root"]]  # PickWorld 는 cfg['table'] 을 읽는다 (탁자는 만들지 않음)
    cfg["table"] = {"center": t["center"], "yaw_deg": t["yaw"], "size": t["size"]}
    return cfg


def yolo_detector(cfg):
    """마커 없는 집기 (2026-12-14). 시나리오 perception.yolo → pick/yolo_detect.YoloCubeDetector (면 방식).

    큐브 k 의 태그 번호 → appearance.classes[k] 의 모델 클래스 번호 (perception.yolo.names 순서). 윗면 높이 = 정거장 탁자 높이
    (지도 rooms.json, 모두 같아야 함) + 2·HALF."""
    import yolo_detect as yd

    y = cfg["perception"]["yolo"]
    names = list(y["names"])
    class_of_tag = {int(c["tag"]): names.index(cfg["appearance"]["classes"][k]) for k, c in enumerate(cfg["cubes"])}
    heights = sorted({round(float(t.height), 4) for t in cfg["_tables"].values()})
    if len(heights) != 1:
        raise SystemExit(f"정거장 탁자 높이가 여럿이다 {heights} (YOLO 면 방식은 한 높이를 쓴다)")
    return yd.YoloCubeDetector(os.path.expanduser(y["weights"]), pdet.load_marker_detect(cfg["perception"]["marker_detect"]), class_of_tag,
                               conf=float(y.get("conf", 0.5)), kpt_conf=float(y.get("kpt_conf", 0.5)), plane_z=heights[0] + 2 * yd.HALF,
                               max_side_err=float(y.get("max_side_err", 0.006)))


def tag_file(cfg, md, tag):
    path = os.path.join(cfg["perception"]["tag_dir"], f"tag36h11_{int(tag)}.png")
    if not os.path.exists(path):
        import cv2

        os.makedirs(os.path.dirname(path), exist_ok=True)
        cv2.imwrite(path, md.tag_image(int(tag), 40))
    return path


def paint_solid(stage, prim, mat_path, color, roughness=0.5, root=True):
    """prim 아래 instancing 을 풀고 메시·GeomSubset 마다 단색 UsdPreviewSurface 를 안쪽 묶음보다 세게 묶는다. 묶은 prim 수.

    root=False 면 뿌리 대신 지금 있는 Imageable 자식에만 세게 묶는다. 뿌리에 strongerThanDescendants 로 묶으면 나중에 뿌리 아래에
    붙이는 태그 판 (TagQuad) 까지 칠해져 AprilTag 가 안 보인다 (12-05 검증 계획 검토)."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

    for _ in range(8):  # 안쪽 instanceable prim 을 바깥부터 차례로 푼다 (풀어야 안쪽 메시에 묶을 수 있다)
        inst = [p for p in Usd.PrimRange(prim) if p.IsInstance()]
        if not inst:
            break
        for p in inst:
            p.SetInstanceable(False)
    mat = UsdShade.Material.Define(stage, mat_path)
    pbr = UsdShade.Shader.Define(stage, f"{mat_path}/PBR")
    pbr.CreateIdAttr("UsdPreviewSurface")
    pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float, color)))
    pbr.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    mat.CreateSurfaceOutput().ConnectToSource(pbr.ConnectableAPI(), "surface")
    n = 0
    for p in Usd.PrimRange(prim):
        if p.IsA(UsdGeom.Gprim) or p.IsA(UsdGeom.Subset):
            UsdShade.MaterialBindingAPI.Apply(p).Bind(mat, UsdShade.Tokens.strongerThanDescendants)
            n += 1
    for t in ([prim] if root else [c for c in prim.GetChildren() if c.IsA(UsdGeom.Imageable)]):
        UsdShade.MaterialBindingAPI.Apply(t).Bind(mat, UsdShade.Tokens.strongerThanDescendants)
    return n


def add_cube(stage, path, xyz, png, mat_path, color=None, label=None, roughness=0.5):
    """DexCube ×0.8 (학습 강체 값) + 윗면 태그 판 (pick_scene PickWorld.before_play 와 같은 방법). 강체 prim 경로를 돌려준다.

    color 만 주면 (YOLO 시나리오) 태그 판 대신 단색 재질을 묶는다. png 와 color 를 같이 주면 (12-05 검증) 몸통을 칠하고 태그 판은
    그대로 둔다 (태그 판은 칠한 뒤 만들어 몸통 재질을 받지 않음). label 을 주면 큐브 prim 에 semantic label (class) 을 단다."""
    from isaacsim.storage.native import get_assets_root_path, path_join
    from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics, UsdSemantics, UsdShade

    prim = stage.DefinePrim(path, "Xform")
    prim.GetReferences().AddReference(path_join(get_assets_root_path(), ps.DEXCUBE))
    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp(precision=UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*map(float, xyz)))
    xf.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(1.0, 0.0, 0.0, 0.0))
    xf.AddScaleOp(precision=UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(ps.CUBE_SCALE, ps.CUBE_SCALE, ps.CUBE_SCALE))
    bodies = [p for p in Usd.PrimRange(prim) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    if not bodies:
        raise SystemExit(f"{ps.DEXCUBE} 안에 RigidBodyAPI prim 이 없다")
    for b in bodies:
        PhysxSchema.PhysxRigidBodyAPI.Apply(b)
        ps.set_attrs(b, ps.CUBE_BODY)
    body = str(bodies[0].GetPath())
    if label is not None:
        UsdSemantics.LabelsAPI.Apply(prim, "class").CreateLabelsAttr().Set([label])
    if color is not None:
        n = paint_solid(stage, prim, mat_path if png is None else f"{mat_path}Body", color, roughness, root=png is None)
        print(f"[deliver] {path} 단색 {list(color)} (묶은 메시 {n}){' + 태그 판' if png else ''}, label {label}", flush=True)
        if png is None:
            return body
    tmat = UsdShade.Material.Define(stage, mat_path)
    pbr = UsdShade.Shader.Define(stage, f"{mat_path}/PBR")
    pbr.CreateIdAttr("UsdPreviewSurface")
    pbr.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.8)
    tex = UsdShade.Shader.Define(stage, f"{mat_path}/Tex")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(png)
    for w in ("wrapS", "wrapT"):
        tex.CreateInput(w, Sdf.ValueTypeNames.Token).Set("clamp")
    st = UsdShade.Shader.Define(stage, f"{mat_path}/St")
    st.CreateIdAttr("UsdPrimvarReader_float2")
    st.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st.ConnectableAPI(), "result")
    pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
    tmat.CreateSurfaceOutput().ConnectToSource(pbr.ConnectableAPI(), "surface")
    h, z = 0.03, 0.0302
    mesh = UsdGeom.Mesh.Define(stage, f"{body}/TagQuad")
    mesh.CreatePointsAttr([(-h, -h, z), (h, -h, z), (h, h, z), (-h, h, z)])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateNormalsAttr([(0, 0, 1)] * 4)
    pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    pv.Set([(0, 0), (1, 0), (1, 1), (0, 1)])
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(tmat)
    return body


def add_basket(stage, layout, b):
    """데크 바구니 상자 (Cube + CollisionAPI, 강체·질량 API 없음) 를 base_link 아래에 둔다. 상자 prim 경로 목록을 돌려준다.

    가장 가까운 조상 강체 (base_link) 의 compound 충돌체가 되어 차체와 같이 움직이고, base_link 의 MassAPI 질량이 우선한다.
    로봇 자기 충돌이 꺼져 있어 팔·손가락과는 닿지 않고 큐브와만 닿는다 (팔 쪽 안전은 basket.Planner 기하 검사)."""
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics

    UsdGeom.Xform.Define(stage, BASKET_PATH)
    col = Gf.Vec3f(*map(float, b.get("color", (0.42, 0.30, 0.18))))
    px = b.get("physx") or {}
    paths = []
    for bx in layout.boxes:
        c, _, h = bx["box"]
        cube = UsdGeom.Cube.Define(stage, f"{BASKET_PATH}/{bx['name']}")
        cube.CreateSizeAttr(1.0)
        xf = UsdGeom.Xformable(cube)
        xf.AddTranslateOp(precision=UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*map(float, c)))
        xf.AddScaleOp().Set(Gf.Vec3f(*map(float, 2.0 * h)))
        cube.CreateDisplayColorAttr([col])
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        if px:  # 설정에 있는 것만 쓴다 (없으면 PhysX 기본값)
            pc = PhysxSchema.PhysxCollisionAPI.Apply(cube.GetPrim())
            if "contact_offset" in px:
                pc.CreateContactOffsetAttr(float(px["contact_offset"]))
            if "rest_offset" in px:
                pc.CreateRestOffsetAttr(float(px["rest_offset"]))
        paths.append(str(cube.GetPath()))
    print(f"[deliver] 바구니 상자 {len(paths)}개 {BASKET_PATH} (칸 {list(layout.slots)}, 벽 윗면 z {layout.wall_top:.3f})", flush=True)
    return paths


class ContactWatch:
    """PhysX 접촉 보고를 (actor, collider 이름) 쌍으로 센다. 바구니 상자가 base_link 소속인지, 팔–바구니 접촉이 없는지 본다 (탐침 A3)."""

    def __init__(self):
        from omni.physx import get_physx_simulation_interface

        self.pairs = {}
        self.sub = get_physx_simulation_interface().subscribe_contact_report_events(self._on)

    def _on(self, headers, data):
        from pxr import PhysicsSchemaTools

        for h in headers:
            a0, a1, c0, c1 = (str(PhysicsSchemaTools.intToSdfPath(x)) for x in (h.actor0, h.actor1, h.collider0, h.collider1))
            key = tuple(sorted([(a0, c0), (a1, c1)]))
            self.pairs[key] = self.pairs.get(key, 0) + 1

    def summary(self):
        """{cube_basket: 큐브–바구니 접촉 보고 수, cube_basket_actor_base: 그중 바구니 쪽 actor 가 base_link 인 수, panda_basket, pairs}."""
        cb = cba = pb = 0
        for key, n in self.pairs.items():
            bas = [(a, c) for a, c in key if "/Basket/" in c]
            if not bas:
                continue
            other = [a for a, c in key if "/Basket/" not in c]
            oa = other[0] if other else ""
            if oa.rsplit("/", 1)[-1].startswith("panda_"):
                pb += n
            elif oa.startswith("/World/DeliverCube"):
                cb += n
                cba += n if bas[0][0].endswith("/base_link") else 0
        top = sorted(self.pairs.items(), key=lambda kv: -kv[1])[:30]
        return {"cube_basket": cb, "cube_basket_actor_base": cba, "panda_basket": pb,
                "pairs": {" | ".join(f"{a.rsplit('/', 1)[-1]}:{c.rsplit('/', 1)[-1]}" for a, c in k): v for k, v in top}}


class DeliverWorld(ps.PickWorld):
    """PickWorld (학습 PhysX 설정·게인·관측·링크 자세) 에 큐브 여럿과 정거장 탁자 바꾸기, 'carry' 게인·'dock' 베이스를 더한다.

    탁자는 만들지 않는다 (부지 실내 층에 있음). use(k, station) 로 지금 집는 큐브와 정거장 탁자를 바꾸면
    ArmRunner·Perception·table_clearance 가 그 큐브·탁자를 쓴다."""

    def __init__(self, cfg, cameras):
        super().__init__(cfg, table=False, cube=False, cameras=cameras)
        self.tables, self.cubes_cfg = cfg["_tables"], cfg["cubes"]
        self.cube_bodies, self.cube_views, self.k = [], [], 0
        self.table = self.tables[cfg["root"]]
        self.layout = bk.Layout(cfg["basket"]) if cfg.get("basket") else None  # 시나리오에 basket 이 있을 때만 바구니를 단다
        self.basket_prims = []
        self.appearance = cfg.get("appearance") or {}  # YOLO 시나리오: 태그 판 대신 단색 + semantic label
        self.tags = bool(self.appearance.get("tag", True))
        self.item_variants, self.item_pool, self.item_art = None, None, {}  # 물건 시나리오 (config/deliver_items_yolo.yaml, 2026-11-30)
        self.static_items = []  # 12-05 검증: 탁자 위 고정 물건 (items.static, 보이기만)
        ic = cfg.get("items")
        if ic:
            import item_art
            import items as itm

            self.item_variants = itm.load_variants(ic, json.load(open(os.path.join(HERE, ic["meta"])))["assets"])
            self.item_art = item_art.write_art(self.item_variants, os.path.expanduser(ic["art_dir"]))

    def slot_xy(self, k):
        """큐브 k 의 명목 자리 (탁자 앞변에서 0.3 m 안쪽, 옆 lateral)."""
        c = self.cubes_cfg[k]
        T = self.tables[c["station"]]
        return T.to_world((-T.depth / 2 + 0.3, float(c["lateral"])))

    def before_play(self, scene):
        import omni.usd

        super().before_play(scene)  # PhysX 장면·자기 충돌 끔·마스트 카메라 (탁자·큐브는 PickWorld 가 만들지 않음)
        stage = omni.usd.get_context().get_stage()
        md = pdet.load_marker_detect(self.cfg["perception"]["marker_detect"]) if self.tags else None
        ap = self.appearance
        for k, c in enumerate(self.cubes_cfg):
            xy = self.slot_xy(k)
            z = self.tables[c["station"]].height + pp.CUBE_HALF + 0.005
            if self.tags:  # appearance 에 colors 가 있으면 태그 판 + 몸통 단색 (12-05 검증, YOLO 보기만)
                cols, cls = ap.get("colors"), ap.get("classes")
                body = add_cube(stage, CUBE_PATH.format(k), (xy[0], xy[1], z), tag_file(self.cfg, md, c["tag"]), f"/World/Looks/DeliverTag{k}",
                                color=cols[k] if cols else None, label=cls[k] if cls else None, roughness=float(ap.get("roughness", 0.5)))
            else:
                body = add_cube(stage, CUBE_PATH.format(k), (xy[0], xy[1], z), None, f"/World/Looks/DeliverCube{k}", color=ap["colors"][k],
                                label=ap["classes"][k], roughness=float(ap.get("roughness", 0.5)))
            self.cube_bodies.append(body)
        what = (f"태그 {[c['tag'] for c in self.cubes_cfg]}" + (f", 몸통 {ap['classes']}" if ap.get("colors") else "")) if self.tags \
            else f"태그 없음, {ap['classes']}"
        print(f"[deliver] 큐브 {len(self.cube_bodies)}개 ({what}), 탁자 {sorted(self.tables)}", flush=True)
        if self.item_variants:  # 물건 prim (보이기만, 물리 끔) 은 play 전에 만든다 (yolo_capture.ItemPool)
            self.item_pool = yc.ItemPool(stage, self.item_variants, os.path.expanduser(self.cfg["items"]["asset_root"]), self.item_art)
            if self.cfg["items"].get("static"):  # 12-05 검증: 탁자 위 고정 배치 (보이기만, 마스트 녹화·YOLO 평가용)
                import items as itm

                self.static_items = itm.static_items(self.item_variants, self.tables, self.cfg["items"]["static"])
                self.item_pool.apply(self.static_items)
                for o in self.static_items:
                    T = self.tables[o["station"]]
                    loc = T.to_local(o["box"]["c"][:2])
                    tgt = min(float(np.hypot(loc[0] + 0.03, loc[1] - lat)) for lat in (-0.08, 0.0, 0.08))  # 놓기 목표 (탁자 좌표 −0.03, 옆 ±0.08)
                    print(f"[deliver] 고정 물건 {o['name']} ({o['station']}) 탁자 좌표 ({loc[0]:+.2f}, {loc[1]:+.2f}), {o['rest']['how']}, "
                          f"놓기 목표까지 {tgt:.3f} m", flush=True)
        if self.layout is not None:
            from pxr import PhysxSchema

            self.basket_prims = add_basket(stage, self.layout, self.cfg["basket"])
            for prim in self.cube_bodies + ["/World/Robot/base_link"]:  # 접촉 보고 (탐침 A3, ContactWatch) 는 play 전에 붙인다
                PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(prim)).CreateThresholdAttr(0.0)

    def attach(self, scene):
        from isaacsim.core.experimental.prims import RigidPrim

        super().attach(scene)
        self.cube_views = [RigidPrim(b) for b in self.cube_bodies]
        self.hand_i = ps.ARM_LINKS.index("panda_hand")

    def use(self, k=None, station=None):
        if k is not None:
            self.k = int(k)
        if station is not None:
            self.table = self.tables[station]

    def cube_pose(self, k=None):
        pos, quat = (sb.to_np(a) for a in self.cube_views[self.k if k is None else k].get_world_poses())
        return pos[0].astype(float), ps.quat_wxyz_to_xyzw(quat[0].astype(float))

    def cube_positions(self):
        return np.array([self.cube_pose(k)[0] for k in range(len(self.cube_views))])

    def place_cube(self, pos, yaw, k=None):
        self.set_cube_pose(self.k if k is None else k, pos, np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]))

    def set_cube_pose(self, k, pos, quat_wxyz):
        v = self.cube_views[k]
        v.set_world_poses(positions=np.array([pos], dtype=float), orientations=np.array([quat_wxyz], dtype=float))
        v.set_velocities(linear_velocities=np.zeros((1, 3)), angular_velocities=np.zeros((1, 3)))

    def cube_pose_base(self, k):
        """큐브 k 의 base_link 기준 (위치, 회전 3×3)."""
        bp, bR = self.base_pose_R()
        cp, cq = self.cube_pose(k)
        return bR.T @ (cp - bp), bR.T @ ps.rot_wxyz(np.array([cq[3], cq[0], cq[1], cq[2]]))

    def set_cube_base(self, k, p_b, R_b):
        """큐브 k 를 base_link 기준 자세로 둔다 (속도 0)."""
        bp, bR = self.base_pose_R()
        self.set_cube_pose(k, bp + bR @ np.asarray(p_b, float), pdet.mat_to_quat_wxyz(bR @ np.asarray(R_b, float)))

    def basket_bounds(self):
        """바구니 상자 USD 범위 (base_link 기준) 와 설계 상자 차의 최대 [m] (탐침 A2)."""
        import omni.usd
        from pxr import Usd, UsdGeom

        stage = omni.usd.get_context().get_stage()
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
        base = stage.GetPrimAtPath("/World/Robot/base_link")
        worst = 0.0
        for bx in self.layout.boxes:
            rng = cache.ComputeRelativeBound(stage.GetPrimAtPath(f"{BASKET_PATH}/{bx['name']}"), base).ComputeAlignedRange()
            c, _, h = bx["box"]
            worst = max(worst, float(np.abs(np.array(rng.GetMin()) - (c - h)).max()), float(np.abs(np.array(rng.GetMax()) - (c + h)).max()))
        return worst

    def hand_tcp(self):
        """손끝 (panda_hand + 0.1034 z) world 위치와 손 회전."""
        p, R = self.hand_pose()
        return p + R @ np.array([0.0, 0.0, fk.TCP_D]), R

    def set_gains(self, mode):
        """'carry' = 팔 USD 게인 (처지지 않음) + 손가락 학습 게인에 힘 한계 grip_force (부드러운 쥐기). 그 밖은 PickWorld 와 같다."""
        if mode != "carry":
            return super().set_gains(mode)
        if mode == self.gain_mode:
            return
        self.set_base("drive")
        k, d, e = (np.concatenate([u[:, :7], lab[:, 7:]], axis=1) for u, lab in zip(self.usd_gains, self.lab_gains))
        e[0, 7:] = float(self.cfg["takeover"]["grip_force"])  # 부드러운 쥐기 (센 힘은 얕게 집힌 큐브를 밀어낸다)
        self.r.set_dof_gains(stiffnesses=k, dampings=d, dof_indices=self.idx)
        self.r.set_dof_max_efforts(e, dof_indices=self.idx)
        self.gain_mode = mode

    def set_base(self, mode):
        """'dock' = 주행 감쇠에 x·y 구동 힘 한계만 낮춘다 (도킹 중 탁자를 세게 밀지 않게). 그 밖은 PickWorld 와 같다."""
        if mode != "dock":
            return super().set_base(mode)
        if mode == self.base_mode:
            return
        d, e = self.drive_base[0].copy(), self.drive_base[1].copy()
        e[0, :2] = float(self.cfg["dock"]["force_xy"])
        self.r.set_dof_gains(stiffnesses=np.zeros((1, 3)), dampings=d, dof_indices=self.scene.base_idx)
        self.r.set_dof_max_efforts(e, dof_indices=self.scene.base_idx)
        for j in self.base_joint_prims:
            j.GetAttribute("physxJoint:jointFriction").Set(0.0)
        self.base_mode = mode


class StationRunner:
    """정거장 상태기계 (station_fsm) 를 장면에서 한 물리 step 씩 돌린다. ros·test·probe 모드가 같이 쓴다.

    pre_step(t) 은 팔 목표·게인을 넣고 베이스 명령 (vx, vy, wz) 을 돌려준다 (쉴 때는 None = 바깥 명령을 따름).
    부르는 쪽이 장면을 한 step 진행한 뒤 post_step(t) 를 부른다."""

    def __init__(self, world, cfg, perc, policy, seed=0):
        self.w, self.cfg, self.perc, self.sc = world, cfg, perc, world.scene
        self.mrec = None  # 12-05 검증: 마스트 카메라 녹화기 (yolo_capture.MastRecorder, main 의 --mast 가 붙임)
        s = cfg["station"]
        self.fsm = sf.StationFsm(sf.StationCfg(min_gap=s["min_gap"], takeover_timeout_s=s["takeover_timeout_s"],
                                               pos_tol=float(s.get("pos_tol", 0.005)), yaw_tol=math.radians(float(s.get("yaw_tol_deg", 0.3))),
                                               pick_timeout_s=s["pick_timeout_s"], grip_s=s["grip_s"], release_s=s["release_s"],
                                               retries=int(s["retries"])))
        self.arm = ps.ArmRunner(world, policy, int(cfg["policy"]["steps"]), perc, auto_stow=False)
        self.arm.fsm.cfg.detect_timeout_s = float(s.get("detect_timeout_s", 3.0))  # P2 는 2 s. 부지 장면은 첫 렌더가 늦을 수 있다
        self.carry_q, self.tk, self.dock = np.array(cfg["carry_q"], float), cfg["takeover"], cfg["dock"]
        self.rng = np.random.default_rng(seed + 1000)
        self.carrying, self.held, self.released, self.last = None, False, False, None
        self.epoch, self.ctx, self.m, self.still, self.trace = 0, {}, {}, 0, None
        self.targets = world.stow9.copy()
        self.v_prev = self.w_prev = 0.0
        self.k_post = 0
        self.tracker = None  # 물리 step 마다 부를 함수 (탐침 감시)
        self.hold_q = None  # STOWED 에서 접은 자세 대신 유지할 9 관절 (B 무작위 장면 탐침이 팔을 여러 자세에 둘 때)
        L = world.layout  # 바구니 (없으면 옛 운반)
        self.planner = bk.Planner(cfg["basket"]) if L is not None else None
        self.ledger = bk.Ledger(list(L.slots)) if L is not None else None
        self.basket_checks, self.basket_out = {}, []  # 칸 감시 (6 step 마다), 칸에서 빠진 기록
        self.solved, self.path, self.others0 = (False, ""), None, {}
        self.force_grip_fail, self._ff_epoch = 0, -1  # 시험: 처음 이만큼 쥐기 확인을 실패로 (다시 하기 경로)

    @property
    def state(self):
        return self.fsm.state

    @property
    def busy(self):
        return self.fsm.busy or self.fsm.state == "FAULT"

    def step_kind(self):
        return self.fsm.plan[self.fsm.k][0] if self.fsm.busy else None

    def base_still(self):
        v = sb.to_np(self.sc.robot.get_dof_velocities(dof_indices=self.sc.base_idx))[0]
        return float(np.abs(v).max()) < 0.005

    # --- 명령 ---
    def start_pick(self, t, station, k):
        if self.fsm.busy or self.fsm.state != "STOWED":
            return f"거절: 상태 {self.fsm.state}"
        if station not in self.w.tables or not 0 <= int(k) < len(self.w.cube_views):
            return f"거절: 정거장 {station} 또는 큐브 {k} 없음"
        if not self.base_still():
            return "거절: 베이스가 움직임"
        k = int(k)
        T = self.w.tables[station]
        dock = pg.stop_pose_for(T, self.dock["gap"], float(self.cfg["cubes"][k]["lateral"]))
        x, y, th = self.sc.base_pose()
        self.w.use(k=k, station=station)
        if self.perc is not None:
            self.perc.det.tag_id = int(self.cfg["cubes"][k]["tag"])
        self.ctx = {"op": "pick", "station": station, "k": k, "start": (x, y, th), "dock": dock}
        self._begin(t, "pick", station, k)
        self.fsm.start(t, "pick", sf.pick_plan(dock[2], dock[:2], (x, y), th), "CARRY")
        return "시작"

    def start_place(self, t, station):
        if self.fsm.busy or self.fsm.state != "CARRY":
            return f"거절: 상태 {self.fsm.state}"
        if not self.held or self.carrying is None:
            return "거절: 쥔 큐브가 없다"
        if station not in self.w.tables:
            return f"거절: 정거장 {station} 없음"
        if not self.base_still():
            return "거절: 베이스가 움직임"
        T = self.w.tables[station]
        self.w.use(station=station)  # 도킹 안전 거리·팔 간격을 이 정거장 탁자로 잰다
        x, y, th = self.sc.base_pose()
        # 도착한 옆 자리 (탁자 폭 방향, ±lateral_keep 로 자름) 를 그대로 도킹 옆 자리로 쓴다. 관절 뿌리 (약국) 에서 수십 m 떨어진
        # 가상 관절은 작은 속도에서 붙었다 미끄러져 (입원실 A 의 x 관절 5 mm/s 에 0%) 옆 보정이 끝나지 않았다 (N6 smoke).
        # 그래서 들어가고 나오는 이동은 탁자 법선 방향만 남기고, 놓을 자리도 이 도킹 자세 link0 앞으로 잡는다
        keep = float(self.dock.get("lateral_keep", 0.08))
        lat = float(np.clip(T.to_local((x, y))[1], -keep, keep))
        dock = pg.stop_pose_for(T, self.dock["gap"], lat)
        pl = self.cfg["place"]
        l0 = pg.link0_xy(*dock)
        tgt = np.array([l0[0] + pl["radius"] * math.cos(dock[2]), l0[1] + pl["radius"] * math.sin(dock[2]),
                        T.height + pp.CUBE_HALF + pl["clearance"]])
        p_tcp, R_tcp = self.w.hand_tcp()
        cp, _ = self.w.cube_pose(self.carrying)
        off = R_tcp.T @ (cp - p_tcp)  # 손끝 프레임의 쥔 큐브 자리 (그 순간 정답, 단순화)
        R_des = rot_z(pg.wrap(dock[2] - th)) @ R_tcp  # 도킹으로 도는 만큼 손도 돈다
        # 큐브를 손끝 위쪽으로 쥐었으면 (아랫부분을 쥠) 손끝 패드가 탁자에 가까워진다. 손끝 점 (반경 0.012) 이 윗면 위 0.02 m 를
        # 지키도록 놓는 높이를 올린다 (그만큼 큐브가 떨어지는 높이가 는다. 0.04 m 를 넘으면 거절)
        need = (T.height + 0.022 + 0.012) - (tgt[2] - (R_des @ off)[2])  # 검사 문턱 0.02 + 여유 2 mm
        if need > 0:
            tgt[2] += need
        drop = float(tgt[2] - (T.height + pp.CUBE_HALF))
        if drop > 0.04:
            return f"거절: 큐브를 너무 아래로 쥐어 {drop:.3f} m 위에서 놓아야 한다 (쥔 큐브 손끝 기준 {np.round(off, 4).tolist()})"
        p_w = tgt - R_des @ off
        Rd = rot_z(-dock[2])
        link0_w = np.array([l0[0], l0[1], fk.LINK0[2]])
        p_l0 = Rd @ (p_w - link0_w)
        q_pre, ok1, e1, _ = fk.ik(p_l0 + np.array([0.0, 0.0, pl["pre_up"]]), self.carry_q)
        q_place, ok2, e2, _ = fk.ik(p_l0, q_pre)
        tb = (pg.BASE_FRONT + self.dock["gap"], pg.BASE_FRONT + self.dock["gap"] + T.depth, -T.width / 2, T.width / 2, T.height)
        m_carry = fk.path_check(fk.interp(self.carry_q, q_pre), cube_off=off, table=tb)
        m_down = fk.path_check(fk.interp(q_pre, q_place), cube_off=off, table=tb, tcp_r=0.012)  # 손끝은 패드 끝 (약 1 cm) 만
        m_up = fk.path_check(fk.interp(q_pre, pp.READY_ARM), table=tb)
        checks = {"ik": ok1 and ok2, "carry_cube": m_carry["cube_table"] >= 0.02, "carry_links": m_carry["links_table"] >= 0.02,
                  "down_links": m_down["links_table"] >= 0.02, "up_links": m_up["links_table"] >= 0.02}
        if not all(checks.values()):
            vals = {"carry": m_carry, "down": m_down, "up": m_up}
            return (f"거절: IK·경로 검사 실패 {checks} (IK 오차 {e1:.4f}/{e2:.4f} m, 여유 "
                    + json.dumps({k: {k2: round(v2, 4) for k2, v2 in v.items()} for k, v in vals.items()}) + f", 쥔 큐브 손끝 기준 {np.round(off, 4).tolist()})")
        self.ctx = {"op": "place", "station": station, "k": self.carrying, "start": (x, y, th), "dock": dock, "target": tgt,
                    "off": off, "q_pre": q_pre, "q_place": q_place, "drop": round(drop, 4), "lateral": round(lat, 4),
                    "path": {k: round(min(m_carry[k], m_down[k], m_up[k]), 4) for k in m_carry}}
        self._begin(t, "place", station, self.carrying)
        self.fsm.start(t, "place", sf.place_plan(dock[2], dock[:2], (x, y), th), "STOWED")
        return "시작"

    def start_stow(self, t):
        if self.fsm.busy or self.fsm.state != "CARRY":
            return f"거절: 상태 {self.fsm.state}"
        x, y, th = self.sc.base_pose()
        self.ctx = {"op": "stow", "k": self.carrying, "start": (x, y, th)}
        self._begin(t, "stow", None, self.carrying)
        self.fsm.start(t, "stow", sf.stow_plan(), "STOWED")
        return "시작"

    # --- 바구니 싣기·꺼내기 ---
    def _held_offset(self, k):
        """쥔 큐브 k 의 손끝 프레임 기준 (가운데, 회전) (그 순간 정답, 놓기와 같은 단순화)."""
        p_tcp, R_tcp = self.w.hand_tcp()
        cp, cq = self.w.cube_pose(k)
        return R_tcp.T @ (cp - p_tcp), R_tcp.T @ ps.rot_wxyz(np.array([cq[3], cq[0], cq[1], cq[2]]))

    def _others(self, exclude):
        """칸에 실린 다른 큐브 상자 (base_link, 정답)."""
        return [bk.cube_box(*self.w.cube_pose_base(k)) for k in self.ledger.loaded().values() if k != exclude]

    def _floor_z(self):
        bp, _ = self.w.base_pose_R()
        return float(bp[2] + self.w.layout.floor_top)

    @staticmethod
    def _plan_timed(what, fn, *a, **kw):
        """바구니 경로 계획을 재며 부른다. 계획 동안 주 스레드 (sim·ROS 발행) 가 멈추므로 벽시계·이 스레드 CPU·본 후보 수를 찍는다 (12-03 통신 멈춤 진단)."""
        w0, c0 = time.perf_counter(), time.thread_time()
        r = fn(*a, **kw)
        print(f"[arm] 계획 {what}: 벽 {time.perf_counter() - w0:.2f} s, 스레드 CPU {time.thread_time() - c0:.2f} s, "
              f"후보 {r.get('candidates')}, ok {r['ok']}", flush=True)
        return r

    def start_load(self, t, slot, k=None):
        if self.ledger is None:
            return "거절: 바구니 없는 시나리오"
        if self.fsm.busy or self.fsm.state != "CARRY":
            return f"거절: 상태 {self.fsm.state}"
        if not self.held or self.carrying is None:
            return "거절: 쥔 큐브가 없다"
        if k is not None and int(k) != self.carrying:
            return f"거절: 쥔 큐브 {self.carrying} 가 {k} 가 아니다"
        if slot not in self.ledger.slots or self.ledger.slots[slot] is not None:
            return f"거절: 칸 {slot} 이 없거나 차 있다 ({self.ledger.slots.get(slot)})"
        if not self.base_still():
            return "거절: 베이스가 움직임"
        k = self.carrying
        q, _ = self.w.joint_state()
        off, R_off = self._held_offset(k)
        r = self._plan_timed(f"load {slot}", self.planner.plan_load, slot, off, R_off, self._others(k), q[:7], self.w.stow9[:7], self.carry_q)
        if not r["ok"]:
            return f"거절: 싣기 경로 {r['why']}"
        x, y, th = self.sc.base_pose()
        self.ctx = {"op": "load", "slot": slot, "k": k, "start": (x, y, th), "paths": r["paths"], "goal": r["goal"], "plan_mins": r["mins"],
                    "off0": off.tolist()}
        self._begin(t, "load", None, k)
        mv, dn, up = self._times(r["paths"])
        self.m["times"] = [mv, dn, up]
        self.fsm.start(t, "load", sf.load_plan(mv, dn, up), "STOWED", fold={"held": [("arm", "back", mv)], "solve": [("arm", "back", mv)]},
                       restart=None, fail_state="CARRY")
        return "시작"

    def start_unload(self, t, slot, k=None):
        if self.ledger is None:
            return "거절: 바구니 없는 시나리오"
        if self.fsm.busy or self.fsm.state != "STOWED":
            return f"거절: 상태 {self.fsm.state}"
        kk = self.ledger.slots.get(slot)
        if kk is None:
            return f"거절: 칸 {slot} 이 비었거나 없다"
        if k is not None and int(k) != kk:
            return f"거절: 칸 {slot} 의 큐브는 {kk} 다 ({k} 아님)"
        if not self.base_still():
            return "거절: 베이스가 움직임"
        chk = self.w.layout.in_slot(slot, *self.w.cube_pose_base(kk), **self._chk())
        if not chk["inside"]:
            return f"거절: 장부와 정답이 다르다 (칸 {slot} 의 큐브 {kk} 가 칸 밖 {chk})"
        r = self._plan_unload(slot, kk)
        if not r["ok"]:
            return f"거절: 꺼내기 경로 {r['why']}"
        x, y, th = self.sc.base_pose()
        self.ctx = {"op": "unload", "slot": slot, "k": kk, "start": (x, y, th), "paths": r["paths"], "goal": r["goal"], "plan_mins": r["mins"]}
        self.solved = (True, "")  # 첫 solve 단계는 지금 푼 결과를 쓴다
        self._begin(t, "unload", None, kk)
        mv, dn, up = self._times(r["paths"])
        up = max(up, 1.5)
        self.m["times"] = [mv, dn, up]
        fold = {"grip": [("release",), ("arm", "lift", up), ("arm", "home", mv), ("wait", 0.5)],
                "held": [("release",), ("arm", "home", mv), ("wait", 0.5)]}  # sf.UNLOAD_FOLD 과 같은 단계, 시간만 경로에 맞춤
        self.fsm.start(t, "unload", sf.unload_plan(mv, dn, up), "CARRY", fold=fold, restart=("solve",), fail_state="STOWED")
        return "시작"

    def _times(self, paths):
        """팔 단계 시간 (이동·내리기·들기) [s]. 설정 시간 아래로 두지 않고, 경로가 길면 관절마다 평균 v_max 로 늘린다 (쥔 큐브가 흔들리지 않게)."""
        tm = self.cfg["basket"]["times"]
        v = float(tm.get("v_max", 0.6))
        mv = max(bk.travel_time(paths[n], v, tm["move"]) for n in ("to_slot", "away", "back", "home") if n in paths)
        dn = bk.travel_time(paths["down"], v, tm["down"])
        up = bk.travel_time(paths["lift"], v, tm["up"])
        return round(mv, 2), round(dn, 2), round(up, 2)

    def _chk(self):
        c = self.cfg["basket"]["check"]
        return {"tilt_max_deg": float(c["tilt_deg"]), "z_tol": float(c["z_tol"]), "tol": float(c["tol"])}

    def _plan_unload(self, slot, k):
        p, R = self.w.cube_pose_base(k)
        q, _ = self.w.joint_state()
        return self._plan_timed(f"unload {slot}", self.planner.plan_unload, slot, p, R, self._others(k), self.w.stow9[:7], self.carry_q,
                                q_now=q[:7])

    def _solve(self):
        """solve 단계에 들어설 때. 꺼내기는 그 순간 정답 자세로 경로를 다시 풀고, 싣기는 칸 위에서 손 안 오프셋을 다시 재 내리는 경로를 다시 푼다."""
        op, slot, k = self.ctx["op"], self.ctx["slot"], self.ctx["k"]
        if op == "unload":
            r = self._plan_unload(slot, k)
        else:
            q, _ = self.w.joint_state()
            off, R_off = self._held_offset(k)
            r = self._plan_timed(f"load {slot} direct", self.planner.plan_load, slot, off, R_off, self._others(k), q[:7], self.w.stow9[:7],
                                 self.carry_q, direct=True)
            if r["ok"]:
                self.m["solve_shift_mm"] = round(1000.0 * float(np.linalg.norm(np.asarray(off) - np.asarray(self.ctx["off0"]))), 3)
        if r["ok"]:
            self.ctx.update(paths=r["paths"], goal=r["goal"])
        return (bool(r["ok"]), r["why"][:300])

    def grip_ok(self):
        """높이 조건 없는 쥠 확인 (칸 바닥에서 쥘 때). 두 손가락 합이 큐브 폭 근처이고 큐브가 손끝 grip_max_dist 안."""
        q, _ = self.w.joint_state()
        k = self.carrying if self.carrying is not None else self.ctx.get("k")
        p_tcp, _ = self.w.hand_tcp()
        cp, _ = self.w.cube_pose(k)
        f = float(q[7] + q[8])
        return bool(2 * pp.CUBE_HALF - 0.004 <= f <= 2 * pp.CUBE_HALF + 0.004 and min(q[7], q[8]) >= 0.008
                    and np.linalg.norm(cp - p_tcp) < self.tk["grip_max_dist"])

    def basket_status(self):
        return bk.status(self.ledger, self.basket_checks)

    def _watch_basket(self, t):
        """실린 칸마다 칸 안·벗어남·기울기 (상태 JSON basket). 칸 밖이 처음 보이면 기록한다."""
        chk = {}
        for slot, k in self.ledger.loaded().items():
            if self.fsm.busy and k == self.ctx.get("k") and self.ctx.get("op") in ("load", "unload"):
                continue  # 지금 싣거나 꺼내는 큐브는 감시하지 않는다
            chk[slot] = self.w.layout.in_slot(slot, *self.w.cube_pose_base(k), **self._chk())
            if not chk[slot]["inside"] and not any(e["slot"] == slot and e["cube"] == k for e in self.basket_out):
                self.basket_out.append({"t": round(t, 3), "slot": slot, "cube": int(k), **chk[slot]})
                print(f"[deliver] 칸 {slot} 의 큐브 {k} 가 칸 밖 {chk[slot]}", flush=True)
        self.basket_checks = chk

    def _mesh_pts_base(self, links=None):
        """팔·손·손가락 메시 꼭짓점 (base_link 기준). links 는 ps.ARM_LINKS 번호 목록 (없으면 모두)."""
        pos, quat = (sb.to_np(a) for a in self.w.arm_view.get_world_poses())
        bp, bR = self.w.base_pose_R()
        idx = range(len(self.w.arm_pts)) if links is None else links
        P = np.vstack([self.w.arm_pts[i] @ ps.rot_wxyz(quat[i].astype(float)).T + pos[i].astype(float) for i in idx])
        return (P - bp) @ bR

    def _basket_metrics(self, kind, args):
        """싣기·꺼내기 지표. 다른 칸 큐브 이동, 메시–마스트·LiDAR·다른 칸 상자 (clr_basket), 메시–목표 칸 상자 (내리기·쥐기·놓기·들기 빼고)."""
        L, slot = self.w.layout, self.ctx["slot"]
        P = self._mesh_pts_base()
        far = [b for c, b in self.planner.fixed if c in ("mast", "lidar")] + [bx["box"] for bx in L.boxes if slot not in bx["owners"]]
        self.m["clr_basket"] = min(self.m["clr_basket"], min(float(fk.point_box_dist(P, *b).min()) for b in far))
        name = args[0] if kind == "arm" else kind
        if name in ("to_slot", "away", "back", "home", "wait"):
            tgt = [bx["box"] for bx in L.boxes if slot in bx["owners"]]
            self.m["clr_target"] = min(self.m["clr_target"], min(float(fk.point_box_dist(P, *b).min()) for b in tgt))
        for k2, p0 in self.others0.items():
            self.m["others_mm"] = max(self.m["others_mm"], 1000.0 * float(np.linalg.norm(self.w.cube_pose_base(k2)[0] - p0)))

    def _grasp_mesh(self):
        """꺼내기 쥐기 순간 메시 여유 [mm]. 손가락 끝·손 몸체 밑면 − 벽 윗면, 손·손가락 – 이웃 큐브."""
        L = self.w.layout
        fingers = self._mesh_pts_base([ps.ARM_LINKS.index("panda_leftfinger"), ps.ARM_LINKS.index("panda_rightfinger")])
        hand = self._mesh_pts_base([ps.ARM_LINKS.index("panda_hand")])
        nb = [bk.cube_box(*self.w.cube_pose_base(k)) for k in self.ledger.loaded().values() if k != self.ctx["k"]]
        both = np.vstack([fingers, hand])
        return {"tip_over_wall_mm": round(1000.0 * float(fingers[:, 2].min() - L.wall_top), 3),
                "hand_over_wall_mm": round(1000.0 * float(hand[:, 2].min() - L.wall_top), 3),
                "neighbor_mm": (round(1000.0 * min(float(fk.point_box_dist(both, *b).min()) for b in nb), 3) if nb else None)}

    def _begin(self, t, op, station, k):
        self.m = {"op": op, "station": station, "cube": k, "t_start": round(t, 3), "gap_min": math.inf, "drift_mm": 0.0,
                  "neighbor_mm": 0.0, "clr_table": math.inf, "clr_cube_base": math.inf, "dock_err_m": None, "dock_yaw_deg": None,
                  "arm_base_mm": 0.0}
        if op in ("load", "unload"):
            self.m.update(others_mm=0.0, clr_basket=math.inf, clr_target=math.inf)
            self.others0 = {k2: self.w.cube_pose_base(k2)[0] for k2 in self.ledger.loaded().values() if k2 != k}
        self.released = False

    # --- step ---
    def pre_step(self, t):
        if not self.fsm.busy:
            self._hold_idle()
            return (0.0, 0.0, 0.0) if self.fsm.state == "FAULT" else None
        x, y, th = self.sc.base_pose()
        kind, *args = self.fsm.plan[self.fsm.k]
        sig = {}
        if kind == "turn":
            sig["yaw_err"] = pg.wrap(args[0] - th)
        elif kind == "move":
            sig["pos_err"] = math.hypot(args[0][0] - x, args[0][1] - y)
            sig["gap"] = pg.footprint_table_distance(self.w.table, x, y, th)
            self.m["gap_min"] = min(self.m["gap_min"], sig["gap"])
        elif kind in ("pick", "retry"):
            sig.update(runner_state=self.arm.state, runner_result=self.arm.fsm.result,
                       takeover_ok=self.still >= int(self.tk["still_steps"]))
        elif kind == "grip":
            ok = self.grip_ok() if self.ctx.get("op") == "unload" else self.held_now()
            if self.force_grip_fail > 0 and t - self.fsm.t0 >= self.fsm.cfg.grip_s and self._ff_epoch != self.fsm.epoch:
                ok, self.force_grip_fail, self._ff_epoch = False, self.force_grip_fail - 1, self.fsm.epoch  # 시험: 쥐기 실패 흉내
            sig["held_ok"] = ok
        elif kind == "held":
            sig["held_ok"] = self.held_now(floor_z=self._floor_z())
        elif kind == "solve":
            sig["solved"] = self.solved
        self.fsm.update(t, **sig)
        if not self.fsm.busy:
            self._finish(t)
            self._hold_idle()
            return (0.0, 0.0, 0.0)
        if self.fsm.epoch != self.epoch:
            self.epoch = self.fsm.epoch
            self._enter(t)
        return self._control(t)

    def _enter(self, t):
        kind, *args = self.fsm.plan[self.fsm.k]
        q, _ = self.w.joint_state()
        self.q_from, self.v_prev, self.w_prev = q.copy(), 0.0, 0.0
        x, y, th = self.sc.base_pose()
        self.base_at_entry = np.array([x, y])  # 팔 단계 동안 베이스가 서 있는지 (인터록) 재는 기준
        if kind in ("turn", "move"):
            self.w.set_gains("carry" if self.carrying is not None and not self.released else "usd")
            self.w.set_base("dock")
            self.move_yaw = th
            self.approach = kind == "move" and "dock" in self.ctx and np.allclose(args[0], self.ctx["dock"][:2])
        else:
            if self.m.get("dock_err_m") is None and "dock" in self.ctx and kind in ("pick", "arm"):
                d = self.ctx["dock"]  # 도킹이 끝난 자세 (집기·놓기 팔 일 시작 때)
                self.m["dock_err_m"] = round(math.hypot(x - d[0], y - d[1]), 5)
                self.m["dock_yaw_deg"] = round(math.degrees(pg.wrap(th - d[2])), 4)
        if kind == "pick":
            self.arm.fsm.reset()
            self.arm.active = False
            goal = pp.sample_goal(self.rng, self.w.cube_pose()[0])
            self.arm.start(t, goal)
            self.still = 0
            self.base_ref = np.array([x, y])
            self.cubes0 = self.w.cube_positions()
            if self.ledger is not None:
                self.basket0 = {k2: self.w.cube_pose_base(k2)[0] for k2 in self.ledger.loaded().values()}
                self.m["basket_mm"] = 0.0
        elif kind == "grip":
            self.arm.active = False  # 넘겨받기. runner 를 떼어 낸다 (pre_step·post_step 을 더 부르지 않음)
            if self.perc is not None:
                self.perc.set(False)
            self.w.set_gains("carry")  # 팔 USD 게인 + 손가락 학습 게인 (처짐 없이 그 자리에 선다)
            self.targets = np.concatenate([q[:7], [pp.FINGER_CLOSED] * 2])
            self.w.set_targets(self.targets)
            self.carrying = self.ctx["k"]
            self.released = False  # 앞 쥐기가 실패해 접기 (release) 를 거쳤으면 다시 닫는다 (_fingers 가 열림을 내던 잠복 버그)
            self.m["t_takeover"] = round(t - self.m["t_start"], 3)
            self.m["fingers_takeover"] = [round(float(v), 5) for v in q[7:]]
            if self.ctx.get("op") == "unload":
                self.m.update(self._grasp_mesh())  # 쥐기 자세 메시 여유 (탐침 D)
        elif kind == "arm":
            name = args[0]
            if "paths" in self.ctx:  # 바구니 싣기·꺼내기: 이름별 관절 경로 (첫 점은 들어설 때 측정 각)
                self.path = [q[:7].copy()] + [np.asarray(x, float) for x in self.ctx["paths"][name][1:]]
                self.q_to = self.path[-1]
            else:
                self.path = None
                self.q_to = {"carry": self.carry_q, "pre": self.ctx.get("q_pre"), "place": self.ctx.get("q_place"),
                             "ready": np.array(pp.READY_ARM), "stow": self.w.stow9[:7]}[name]
            self.w.set_gains("carry")
        elif kind == "release":
            self.released = True
            if self.ctx["op"] in ("pick", "load", "unload"):  # 쥐기 실패로 놓음 (탁자·칸으로 떨어진다) 또는 칸에 싣기
                self.carrying = None
        elif kind == "solve":
            self.solved = self._solve()
        if self.ctx.get("op") in ("load", "unload") and kind not in ("turn", "move"):
            self.w.set_base("lock")  # 싣기·꺼내기 팔 동작 동안 베이스를 잡아 둔다 (옆 칸으로 크게 도는 팔의 반작용, 탐침 D 0.97 mm)
        elif kind == "retry":
            self.arm.active = True

    def _fingers(self):
        return pp.FINGER_CLOSED if (self.carrying is not None and not self.released) else pp.FINGER_OPEN

    def _control(self, t):
        kind, *args = self.fsm.plan[self.fsm.k]
        x, y, th = self.sc.base_pose()
        dt = sb.DT
        if kind == "turn":
            err = pg.wrap(args[0] - th)
            wdes = float(np.clip(2.0 * err, -self.dock["w_max"], self.dock["w_max"]))
            self.w_prev += float(np.clip(wdes - self.w_prev, -self.dock["alpha_max"] * dt, self.dock["alpha_max"] * dt))
            self.w.set_targets(self.targets)
            return (0.0, 0.0, self.w_prev)
        if kind == "move":
            ex, ey = args[0][0] - x, args[0][1] - y
            d = math.hypot(ex, ey)
            vdes = min(self.dock["v_max"], math.sqrt(2.0 * self.dock["a_max"] * max(d - 0.002, 0.0)), 1.5 * d)
            if self.approach and d < self.dock["slow_dist"]:
                vdes = min(vdes, self.dock["v_slow"])
            self.v_prev = min(vdes, self.v_prev + self.dock["a_max"] * dt)
            c, s = math.cos(th), math.sin(th)
            bx, by = (c * ex + s * ey, -s * ex + c * ey) if d > 1e-6 else (0.0, 0.0)
            wz = float(np.clip(2.0 * pg.wrap(self.move_yaw - th), -0.3, 0.3))
            self.w.set_targets(self.targets)
            return ((self.v_prev * bx / d, self.v_prev * by / d, wz) if d > 1e-6 else (0.0, 0.0, wz))
        if kind in ("pick", "retry"):
            if kind == "retry" and self.arm.state == "DONE":
                self.arm.request_stow(t)
            if self.arm.active:
                self.arm.pre_step(t)
            return (0.0, 0.0, 0.0)
        if kind == "arm":
            frac = min(1.0, (t - self.fsm.t0) / float(args[1]))
            s = 0.5 - 0.5 * math.cos(math.pi * frac)  # 부드럽게 출발·정지
            if self.path is not None and len(self.path) > 2:
                q7 = along(self.path, s)
            else:
                q7 = self.q_from[:7] + s * (np.asarray(self.q_to) - self.q_from[:7])
            self.targets = np.concatenate([q7, [self._fingers()] * 2])
        elif kind in ("release", "wait", "grip"):
            self.targets[7:] = self._fingers()
        self.w.set_targets(self.targets)
        return (0.0, 0.0, 0.0)

    def post_step(self, t):
        self.k_post += 1
        if self.tracker is not None:
            self.tracker(t)
        if self.ledger is not None and self.k_post % 6 == 0:
            self._watch_basket(t)
        if not self.fsm.busy:
            if self.fsm.state == "CARRY" and self.carrying is not None:
                self.held = self.held and self.held_now(loose=True)  # 한 번 놓치면 다시 쥐었다고 하지 않는다
            return
        kind, *args = self.fsm.plan[self.fsm.k]
        if kind in ("pick", "retry") and self.arm.active:
            self.arm.post_step(t)
        if kind == "pick":
            q, qd = self.w.joint_state()
            f, fv = q[7:9], qd[7:9]
            in_win = self.fingers_in_window(f)
            still = bool(np.all(np.abs(fv) < self.tk["finger_v"]))
            ok = self.arm.state in ("HOLD", "DONE") and in_win and still and self.held_now()  # 들림 + 큐브–손끝 거리
            self.still = self.still + 1 if ok else 0
            x, y, _ = self.sc.base_pose()
            self.m["drift_mm"] = max(self.m["drift_mm"], 1000.0 * float(np.hypot(*(np.array([x, y]) - self.base_ref))))
            if self.k_post % 5 == 0:
                cur = self.w.cube_positions()
                others = [i for i in range(len(cur)) if i != self.w.k]
                if others:
                    self.m["neighbor_mm"] = max(self.m["neighbor_mm"], 1000.0 * float(np.linalg.norm(cur[others] - self.cubes0[others], axis=1).max()))
                for k2, p0 in (self.basket0.items() if self.ledger is not None else ()):
                    self.m["basket_mm"] = max(self.m["basket_mm"], 1000.0 * float(np.linalg.norm(self.w.cube_pose_base(k2)[0] - p0)))
            if self.trace is not None and self.arm.state in ("HOLD", "DONE"):
                p_tcp, _ = self.w.hand_tcp()
                cp, _ = self.w.cube_pose()
                self.trace.append([t, *f, *fv, float(np.linalg.norm(cp - p_tcp)), float(cp[2]), 1.0 if self.arm.state == "HOLD" else 2.0])
        if kind == "grip" and self.k_post % 3 == 0:
            q, _ = self.w.joint_state()
            p_tcp, _ = self.w.hand_tcp()
            cp, _ = self.w.cube_pose(self.ctx["k"])
            self.m.setdefault("grip_trace", []).append([round(t - self.fsm.t0, 3), round(float(np.linalg.norm(cp - p_tcp)), 4),
                                                       round(float(cp[2]), 4), round(float(q[7]), 4), round(float(q[8]), 4)])
        if kind in ("arm", "release", "wait", "grip", "held", "solve"):
            x, y, _ = self.sc.base_pose()
            self.m["arm_base_mm"] = max(self.m["arm_base_mm"], 1000.0 * float(np.hypot(*(np.array([x, y]) - self.base_at_entry))))
        if self.ctx.get("op") in ("load", "unload"):
            if self.k_post % 5 == 0:
                self._basket_metrics(kind, args)
        elif kind in ("arm", "release", "wait", "grip") and self.k_post % 5 == 0:
            name = args[0] if kind == "arm" else kind
            if name not in ("place", "release", "grip"):  # 내리기·놓기·쥐기는 손가락·큐브가 닿는다
                a, _ = self.w.table_clearance()
                self.m["clr_table"] = min(self.m["clr_table"], a)
            if self.carrying is not None and not self.released:
                bp, bR = self.w.base_pose_R()
                cp, _ = self.w.cube_pose(self.carrying)
                loc = bR.T @ (cp - bp)
                if abs(loc[0]) < pg.BASE_FRONT and abs(loc[1]) < pg.BASE_HALF_WIDTH:
                    self.m["clr_cube_base"] = min(self.m["clr_cube_base"], float(loc[2] - pp.CUBE_HALF - pg.LINK0_OFFSET[2]))

    def fingers_in_window(self, f):
        """넘겨받기 손가락 접촉 창. takeover.finger_sum_lo·hi [m] 가 있으면 두 손가락 합으로 본다 (잠긴 손가락 쌍이 한쪽으로 쏠려도
        같은 쥠, v6r 결정). 없으면 손가락마다 finger_lo·hi 창이다 (v4·v5)."""
        tk = self.tk
        if "finger_sum_lo" in tk:
            return bool(tk["finger_sum_lo"] <= float(f[0] + f[1]) <= tk["finger_sum_hi"])
        return bool(np.all((f >= tk["finger_lo"]) & (f <= tk["finger_hi"])))

    def held_now(self, loose=False, floor_z=None):
        """쥔 큐브가 손끝 grip_max_dist 안에 있고 들려 있는가 (loose 면 거리 2배, 주행 중 감시). floor_z 는 받침 높이 (없으면 탁자)."""
        k = self.carrying if self.carrying is not None else (self.ctx.get("k") if self.ctx.get("op") in ("load", "unload") else self.w.k)
        p_tcp, _ = self.w.hand_tcp()
        cp, _ = self.w.cube_pose(k)
        lim = self.tk["grip_max_dist"] * (2.0 if loose else 1.0)
        top = pp.TABLE_TOP if floor_z is None else floor_z
        return bool(np.linalg.norm(cp - p_tcp) < lim and cp[2] > top + pp.CUBE_HALF + 0.02)

    def _hold_idle(self):
        if self.fsm.state == "CARRY":
            self.w.set_gains("carry")
            self.targets = np.concatenate([self.carry_q, [pp.FINGER_CLOSED] * 2])
        elif self.fsm.state == "STOWED":
            self.w.set_gains("usd")
            self.targets = self.w.stow9.copy() if self.hold_q is None else self.hold_q.copy()
        self.w.set_targets(self.targets)

    def _finish(self, t):
        r = dict(self.fsm.result)
        r.update({k: (round(v, 5) if isinstance(v, float) and math.isfinite(v) else (None if isinstance(v, float) else v))
                  for k, v in self.m.items()})
        x, y, th = self.sc.base_pose()
        s = self.ctx.get("start")
        if s is not None:
            r["undock_err_m"] = round(math.hypot(x - s[0], y - s[1]), 5)
            r["undock_yaw_deg"] = round(math.degrees(pg.wrap(th - s[2])), 4)
        r["t_total"] = round(t - self.m["t_start"], 3)
        op = self.ctx["op"]
        if op == "pick":
            self.held = self.fsm.state == "CARRY" and self.held_now()
            if self.fsm.state != "CARRY":
                self.carrying = None
            r["held"] = self.held
            r.update({k: (round(v, 4) if isinstance(v, float) and math.isfinite(v) else (None if isinstance(v, float) else v))
                      for k, v in self.arm.result().items() if k in ("det_n", "det_err_rms_mm", "t_first_det", "started_blind")})  # 마지막 시도 검출
        elif op == "place":
            k = self.ctx["k"]
            cp, cq = self.w.cube_pose(k)
            R = ps.rot_wxyz(np.array([cq[3], cq[0], cq[1], cq[2]]))
            tilt = math.degrees(math.acos(min(1.0, max(abs(R[2, 0]), abs(R[2, 1]), abs(R[2, 2])))))
            T = self.w.tables[self.ctx["station"]]
            loc = T.to_local(cp[:2])
            on = abs(loc[0]) < T.depth / 2 and abs(loc[1]) < T.width / 2 and abs(cp[2] - (T.height + pp.CUBE_HALF)) < 0.01
            err = float(np.hypot(*(cp[:2] - self.ctx["target"][:2])))
            r.update(place_err_m=round(err, 5), tilt_deg=round(tilt, 3), on_table=bool(on), cube=k, path=self.ctx["path"], drop_m=self.ctx["drop"],
                     lateral_m=self.ctx["lateral"],
                     placed=bool(r["ok"] and on and err <= 0.03 and tilt <= 10.0))
            self.carrying, self.held = None, False
        elif op == "load":
            k, slot, L = self.ctx["k"], self.ctx["slot"], self.w.layout
            p, R = self.w.cube_pose_base(k)
            chk = L.in_slot(slot, p, R, **self._chk())
            loaded = bool(r["ok"] and chk["inside"])
            if loaded:
                self.ledger.put(slot, k)
                self.carrying, self.held = None, False
            elif self.fsm.state == "CARRY":  # 칸 위에서 실패하고 운반 자세로 돌아옴 (쥔 채인지 다시 본다)
                self.held = self.held_now(loose=True)
                self.carrying = k if self.held else None
                if not self.held:
                    self.ledger.lose(k)
            else:  # 놓았는데 칸 밖 (벽 위 착지 등)
                self.carrying, self.held = None, False
                self.ledger.lose(k)
            g = self.ctx["goal"]
            tilt, yaw = bk.cube_tilt_yaw(R)
            r.update(loaded=loaded, slot=slot, cube=k, err_mm=chk["off_mm"], dz_mm=round(1000.0 * chk["dz"], 3), tilt_deg=round(math.degrees(tilt), 3),
                     yaw_deg=round(math.degrees(yaw), 3), drop_m=round(float(g["drop"]), 4), psi_deg=round(math.degrees(g["psi"]), 2),
                     wall_landing=bool(chk["dz"] > 0.005), plan=self.ctx.get("plan_mins"))
        elif op == "unload":
            k, slot = self.ctx["k"], self.ctx["slot"]
            if self.fsm.state == "CARRY":
                self.held = self.held_now(loose=True)
                self.carrying = k
                self.ledger.take(slot)
            else:
                self.carrying, self.held = None, False
                if not self.w.layout.in_slot(slot, *self.w.cube_pose_base(k), **self._chk())["inside"]:
                    self.ledger.lose(k)
            g = self.ctx["goal"]
            r.update(slot=slot, cube=k, held=self.held, nominal_mm=g.get("nominal_mm"), dev_deg=g.get("dev_deg"), plan=self.ctx.get("plan_mins"))
        else:
            self.carrying, self.held = None, False
        if op in ("load", "unload"):
            self.w.set_base("drive")  # 잡아 둔 베이스를 주행 모드로 되돌린다 (CARRY 로 끝나도 달릴 수 있게)
        self.path = None
        self.last = r
        print(f"[deliver] {op} 끝 {json.dumps(r, ensure_ascii=False, default=str)}", flush=True)


def along(path, s):
    """관절 경유점 목록을 관절 공간 길이로 펴서 s (0..1) 자리 관절."""
    q = np.asarray(path, float)
    seg = np.linalg.norm(np.diff(q, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    if cum[-1] <= 1e-12:
        return q[-1].copy()
    d = float(np.clip(s, 0.0, 1.0)) * cum[-1]
    i = min(int(np.searchsorted(cum, d, side="right")) - 1, len(seg) - 1)
    f = 0.0 if seg[i] <= 1e-12 else (d - cum[i]) / seg[i]
    return q[i] + f * (q[i + 1] - q[i])


def move_load(runner, pose, settle_steps=30):
    """베이스를 world (x, y, yaw°) 로 순간 이동하며 쥔 큐브와 바구니 큐브를 같은 SE(2) 만큼 옮긴다.

    settle_steps 만큼 진행한 뒤 큐브들의 base 기준 자리 변화 최대 [mm] 를 돌려준다 (0 이면 진행하지 않고 0)."""
    w, sc = runner.w, runner.sc
    ks = ([runner.carrying] if runner.carrying is not None else []) + (list(runner.ledger.loaded().values()) if runner.ledger else [])
    rel = {k: w.cube_pose_base(k) for k in ks}
    bp, _ = w.base_pose_R()
    sc.teleport(pose[0], pose[1], math.radians(pose[2]), hold=False)
    w.set_targets(runner.targets)
    bR2 = rot_z(math.radians(pose[2]))
    bp2 = np.array([pose[0], pose[1], bp[2]])
    for k, (p, R) in rel.items():
        w.set_cube_pose(k, bp2 + bR2 @ p, pdet.mat_to_quat_wxyz(bR2 @ R))
    if settle_steps <= 0:
        return 0.0
    for _ in range(settle_steps):
        step_once(runner)
    return max((1000.0 * float(np.linalg.norm(w.cube_pose_base(k)[0] - p)) for k, (p, _) in rel.items()), default=0.0)


def arbitrate(runner, ext_cmd):
    """인터록 1층. 정거장 일 중 (BUSY·FAULT) 에는 바깥 명령 (키보드·cmd_vel) 을 버리고 장면 앱 명령만 쓴다."""
    own = runner.pre_step(runner.sc.SimulationManager.get_simulation_time())
    if runner.busy:
        return own if own is not None else (0.0, 0.0, 0.0), "station"
    return ext_cmd, "ext"


def step_once(runner, ext_cmd=(0.0, 0.0, 0.0), rec=None):
    sc = runner.sc
    cmd, src = arbitrate(runner, ext_cmd)
    sc.step(*cmd)
    runner.post_step(sc.SimulationManager.get_simulation_time())
    if rec is not None:
        rec.step(near=runner.busy, every=2 if runner.busy else None)
    if runner.mrec is not None:  # 12-05 검증: 마스트 카메라 녹화 (집기·놓기 중에만 켜짐, 렌더 → Perception 갱신 뒤라 같은 렌더를 읽는다)
        runner.mrec.step(runner)
    return cmd, src


def run_until_idle(runner, t_max=240.0, rec=None, ext=None):
    """정거장 일이 끝날 때까지 (sim 시간 t_max 까지). ext(kind) 는 그 단계에서 넣을 바깥 명령 (인터록 시험)."""
    sm = runner.sc.SimulationManager
    t_end = sm.get_simulation_time() + t_max
    while runner.fsm.busy and sm.get_simulation_time() < t_end:
        step_once(runner, ext(runner.step_kind()) if ext else (0.0, 0.0, 0.0), rec)
    return runner.last


def reset_cubes(world, cfg, rng, jitter=True):
    """큐브를 모두 명목 자리로 (jitter 면 도킹 자세 link0 기준 반경·방위·yaw 무작위, P0 미션 분포)."""
    j = cfg["cube_jitter"]
    for k, c in enumerate(cfg["cubes"]):
        T = world.tables[c["station"]]
        dock = pg.stop_pose_for(T, cfg["dock"]["gap"], float(c["lateral"]))
        if jitter:
            xy, yaw = pg.sample_cube(rng, T, dock, tuple(j["radius"]), j["bearing_deg"], j["yaw_deg"])
        else:
            xy, yaw = world.slot_xy(k), 0.0
        world.place_cube((xy[0], xy[1], T.height + pp.CUBE_HALF + j["drop"]), yaw, k=k)


def settle(runner, n=30):
    for _ in range(n):
        step_once(runner)


def warmup_cameras(runner, n=120):
    """마스트 카메라를 n 프레임 켜 둔다. 처음 켤 때 셰이더 컴파일이 끝나지 않아 영상이 비면 첫 검출이 시간 초과로 실패했다 (smoke5)."""
    if runner.perc is None:
        return
    runner.perc.set(True)
    got = 0
    for _ in range(n):
        step_once(runner)
        g = runner.perc.grab()
        got += int(g is not None and all(float(x[::16, ::16].mean()) > 5.0 for x in g))
    runner.perc.set(False)
    runner.perc.reset()
    print(f"[deliver] 마스트 카메라 예열 {n} 프레임 (밝은 영상 {got})", flush=True)


def teleport(runner, pose):
    """STOWED 에서 순간 이동 (팔은 접은 자세 유지)."""
    runner.sc.teleport(pose[0], pose[1], math.radians(pose[2]), hold=False)
    runner.w.set_targets(runner.targets)


def teleport_carrying(runner, pose):
    """쥔 채 순간 이동 (정거장 시험). 큐브는 베이스 SE(2) 변화만큼 옮기고, 팔·손가락 목표를 같은 프레임에 다시 넣는다."""
    w, sc = runner.w, runner.sc
    k = runner.carrying
    bp, bR = w.base_pose_R()
    cp, cq = w.cube_pose(k)
    rel_p, rel_R = bR.T @ (cp - bp), bR.T @ ps.rot_wxyz(np.array([cq[3], cq[0], cq[1], cq[2]]))
    p_tcp, _ = w.hand_tcp()
    rel0 = bR.T @ (cp - p_tcp)
    sc.teleport(pose[0], pose[1], math.radians(pose[2]), hold=False)
    w.set_targets(runner.targets)
    bR2 = rot_z(math.radians(pose[2]))
    bp2 = np.array([pose[0], pose[1], bp[2]])
    w.set_cube_pose(k, bp2 + bR2 @ rel_p, pdet.mat_to_quat_wxyz(bR2 @ rel_R))
    for _ in range(30):
        step_once(runner)
    bp, bR = w.base_pose_R()
    cp, _ = w.cube_pose(k)
    p_tcp, _ = w.hand_tcp()
    return float(np.linalg.norm(bR.T @ (cp - p_tcp) - rel0))


def drive_test(runner, soak_s=0.0, mark=None, vmax=0.83, wmax=0.7):
    """운반 주행 시험 (중재기 한계). 지금 방향으로 앞뒤 2.5 m (가속 1.0, 감속 1.5 / 비상 2.5), 0.83 m/s 에서 즉시 정지, ±90° 회전.

    vmax·wmax 는 앞뒤·즉시 정지의 직진 상한과 회전 상한이다 (12-09 주행 단계 확인 V3. 기본은 L0 궤적 속도·중재기 주행 상한, 가감속은 그대로).
    soak_s > 0 이면 앞뒤 1.5 m 를 0.5 m/s 로 그 시간만큼 오간다 (한 구간 동안 쥐고 있기). 끝에 쥔 채인지 돌려준다.
    mark(이름) 은 구간마다 처음에 부른다 (fwd·back·instant·return·turn_l·turn_r·soak, 끝은 end)."""
    dt = sb.DT

    def say(name):
        if mark is not None:
            mark(name)

    def segment(dist, vmax, acc, dec, sign, instant=False):
        v, s = 0.0, 0.0
        while s < dist:
            left = dist - s
            if instant:
                v = min(vmax, v + acc * dt)
            else:
                v = min(vmax, v + acc * dt, math.sqrt(max(2.0 * dec * left, 0.0)) + 1e-3)
            step_once(runner, (sign * v, 0.0, 0.0))
            s += v * dt
            if instant and v >= vmax - 1e-9 and s > dist * 0.5:
                break
        step_once(runner, (0.0, 0.0, 0.0))  # 즉시 정지 (명령 끊김과 같다)
        for _ in range(30):
            step_once(runner, (0.0, 0.0, 0.0))
        return s

    def turn(angle, alpha=2.0):
        w, a = 0.0, 0.0
        while a < abs(angle):
            left = abs(angle) - a
            w = min(wmax, w + alpha * dt, math.sqrt(max(2.0 * alpha * left, 0.0)) + 1e-3)
            step_once(runner, (0.0, 0.0, math.copysign(w, angle)))
            a += w * dt
        for _ in range(30):
            step_once(runner, (0.0, 0.0, 0.0))

    say("fwd")
    segment(2.5, vmax, 1.0, 1.5, +1)
    say("back")
    segment(2.5, vmax, 1.0, 2.5, -1)
    say("instant")
    s = segment(1.6, vmax, 1.0, 2.5, +1, instant=True)
    say("return")
    segment(s, 0.3, 0.5, 0.5, -1)
    say("turn_l")
    turn(math.pi / 2)
    say("turn_r")
    turn(-math.pi / 2)
    sm = runner.sc.SimulationManager
    t_end = sm.get_simulation_time() + soak_s
    while sm.get_simulation_time() < t_end:
        say("soak")
        segment(1.5, 0.5, 0.5, 0.5, +1)
        segment(1.5, 0.5, 0.5, 0.5, -1)
    say("end")
    return runner.held_now(loose=True)


def run_test(args, cfg, runner):
    """정거장 시험. 결과 episodes.csv·summary.json."""
    w, sc = runner.w, runner.sc
    os.makedirs(args.out, exist_ok=True)
    rows = []
    rec = sb.TourRecorder(sc, args.record) if args.record else None
    teleport(runner, cfg["stations"]["pharmacy"]["pose"])
    settle(runner, 30)
    warmup_cameras(runner)
    wall0 = time.perf_counter()
    for i in range(args.cycles):
        k, ward = i % len(cfg["cubes"]), WARDS[i % len(WARDS)]
        real = i < args.real_docks
        if runner.state != "STOWED":  # 앞 시행이 안전 멈춤 (FAULT) 이나 운반 중으로 끝났으면 시험에서만 접은 자세로 되돌린다
            w.set_gains("usd")
            w.snap(w.stow9)
            runner.targets, runner.carrying, runner.held = w.stow9.copy(), None, False
            runner.fsm.state, runner.fsm.op = "STOWED", None
            runner.arm.fsm.reset()
            runner.arm.active = False
        rng = np.random.default_rng(args.seed * 1000 + i)
        st = cfg["stations"]["pharmacy"]
        T = w.tables["pharmacy"]
        start = st["pose"] if real else list(pg.stop_pose_for(T, cfg["dock"]["gap"], float(cfg["cubes"][k]["lateral"])))
        if not real:
            start[2] = math.degrees(start[2])
        teleport(runner, start)
        reset_cubes(w, cfg, rng)
        settle(runner, 60)
        row = {"cycle": i, "cube": k, "ward": ward, "real_dock": real}
        il = interlock_ext() if i < args.interlock_cycles else None
        sm = sc.SimulationManager
        r = runner.start_pick(sm.get_simulation_time(), "pharmacy", k)
        if r != "시작":
            row["failed"] = f"pick {r}"
            rows.append(row)
            continue
        p0 = np.array(sc.base_pose()[:2])
        pk = run_until_idle(runner, rec=rec, ext=il) or {}
        row.update({f"pick_{key}": pk.get(key) for key in PICK_KEYS})
        row["pick_first_ok"] = bool(pk.get("ok") and pk.get("retries") == 0)
        if runner.state != "CARRY":
            rows.append(row)
            print(f"[test] {i}: 집기 실패 {pk.get('reason')}", flush=True)
            continue
        row["held_after_pick"] = runner.held
        if not real:  # 도킹 자세 (탁자 5 cm 앞) 에서는 앞으로 갈 수 없으니 약국 지점으로 쥔 채 옮긴다
            row["teleport_rel_mm_0"] = round(1000.0 * teleport_carrying(runner, st["pose"]), 3)
        row["held_after_drive"] = drive_test(runner, soak_s=args.soak if i == 0 else 0.0)
        runner.held = runner.held and row["held_after_drive"]
        wst = cfg["stations"][ward]
        pose = wst["pose"] if real else None
        if pose is None:
            d = pg.stop_pose_for(w.tables[ward], cfg["dock"]["gap"], 0.0)
            pose = [d[0], d[1], math.degrees(d[2])]
        row["teleport_rel_mm"] = round(1000.0 * teleport_carrying(runner, pose), 3)
        if not runner.held:
            row["failed"] = "운반 중 떨어뜨림"
            runner.start_stow(sm.get_simulation_time())
            run_until_idle(runner, rec=rec)
            rows.append(row)
            continue
        r = runner.start_place(sm.get_simulation_time(), ward)
        if r != "시작":
            row["failed"] = f"place {r}"
            runner.start_stow(sm.get_simulation_time())
            run_until_idle(runner, rec=rec)
            rows.append(row)
            continue
        pl = run_until_idle(runner, rec=rec, ext=il) or {}
        row.update({f"place_{key}": pl.get(key) for key in PLACE_KEYS})
        row["interlock"] = il is not None
        rows.append(row)
        print(f"[test] {i}: {json.dumps({k2: row.get(k2) for k2 in ('cube', 'ward', 'pick_ok', 'pick_retries', 'held_after_drive', 'place_placed', 'place_place_err_m', 'place_tilt_deg')}, ensure_ascii=False, default=str)} "
              f"벽시계 {time.perf_counter() - wall0:.0f} s", flush=True)
        del p0
    if rec is not None:
        rec.close()
    keys = sorted({k2 for r in rows for k2 in r})
    with open(os.path.join(args.out, "episodes.csv"), "w", newline="") as f:
        wcsv = csv.DictWriter(f, fieldnames=keys)
        wcsv.writeheader()
        wcsv.writerows([{k2: (json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v) for k2, v in r.items()} for r in rows])
    n = len(rows)
    first = sum(bool(r.get("pick_first_ok")) for r in rows)
    picked = sum(bool(r.get("pick_ok")) for r in rows)
    grip_fail = sum(1 for r in rows if r.get("pick_ok") and not r.get("held_after_pick"))
    held = [r for r in rows if r.get("held_after_pick")]
    drop = sum(1 for r in held if not r.get("held_after_drive"))
    carried = [r for r in rows if "place_ok" in r]
    place_fail = sum(1 for r in carried if not r.get("place_placed"))
    real = [r for r in rows if r.get("real_dock") and r.get("pick_dock_err_m") is not None]

    def mx(key, rs=rows):
        v = [abs(r[key]) for r in rs if r.get(key) is not None]
        return max(v) if v else None

    def mn(key, rs=rows):
        v = [r[key] for r in rs if r.get(key) is not None]
        return min(v) if v else None

    s = {"cycles": n, "pick_first": [first, n, wilson(first, n)], "pick_total": [picked, n, wilson(picked, n)],
         "grip_fail": grip_fail, "drop_after_drive": [drop, len(held)], "place_fail": [place_fail, len(carried)],
         "place_err_max_m": mx("place_place_err_m"), "tilt_max_deg": mx("place_tilt_deg"),
         "clr_table_min": min([v for v in (mn("pick_clr_table"), mn("place_clr_table")) if v is not None], default=None),
         "clr_cube_base_min": mn("place_clr_cube_base"), "neighbor_mm_max": mx("pick_neighbor_mm"), "drift_mm_max": mx("pick_drift_mm"),
         "dock_err_max_m": max([v for v in (mx("pick_dock_err_m", real), mx("place_dock_err_m", real)) if v is not None], default=None),
         "dock_yaw_max_deg": max([v for v in (mx("pick_dock_yaw_deg", real), mx("place_dock_yaw_deg", real)) if v is not None], default=None),
         "undock_err_max_m": max([v for v in (mx("pick_undock_err_m", real), mx("place_undock_err_m", real)) if v is not None], default=None),
         "undock_yaw_max_deg": max([v for v in (mx("pick_undock_yaw_deg", real), mx("place_undock_yaw_deg", real)) if v is not None],
                                   default=None),
         "gap_min_m": min([v for v in (mn("pick_gap_min", real), mn("place_gap_min", real)) if v is not None], default=None),
         "teleport_rel_max_mm": max([v for v in (mx("teleport_rel_mm"), mx("teleport_rel_mm_0")) if v is not None], default=None),
         "arm_base_max_mm": max([v for v in (mx("pick_arm_base_mm"), mx("place_arm_base_mm")) if v is not None], default=None),
         "arm_base_max_mm_interlock": max([abs(r[k2]) for r in rows if r.get("interlock") for k2 in ("pick_arm_base_mm", "place_arm_base_mm")
                                           if r.get(k2) is not None], default=None),
         "per_cube_first": {k2: [sum(bool(r.get("pick_first_ok")) for r in rows if r["cube"] == k2), sum(1 for r in rows if r["cube"] == k2)]
                            for k2 in range(len(cfg["cubes"]))},
         "failed": [r.get("failed") or r.get("pick_reason") for r in rows if r.get("failed") or not r.get("pick_ok")],
         "wall_s": round(time.perf_counter() - wall0, 1), "detect": runner.perc is not None, "seed": args.seed}
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(s, f, ensure_ascii=False, indent=1, default=str)
    print(f"[test] 요약 {json.dumps(s, ensure_ascii=False, default=str)}", flush=True)


TOUR_PICK_KEYS = PICK_KEYS + ("basket_mm", "det_n", "t_first_det", "started_blind", "det_err_rms_mm")  # 바구니 투어 시험 (옛 정거장 시험 열은 그대로)
LOAD_KEYS = ("ok", "reason", "loaded", "err_mm", "dz_mm", "tilt_deg", "yaw_deg", "drop_m", "psi_deg", "wall_landing", "solve_shift_mm",
             "others_mm", "clr_basket", "clr_target", "arm_base_mm", "t_total")
UNLOAD_KEYS = ("ok", "reason", "retries", "held", "nominal_mm", "dev_deg", "tip_over_wall_mm", "hand_over_wall_mm", "neighbor_mm",
               "others_mm", "clr_basket", "clr_target", "arm_base_mm", "t_total")


def _deg(pose):
    return [float(pose[0]), float(pose[1]), math.degrees(float(pose[2]))]


def wait_still(runner, n_still=10, max_steps=240):
    """베이스가 n_still step 이어서 멈출 때까지 진행 (정거장 일을 시작하는 조건, 임무 노드의 팔 시작 조건과 같은 뜻)."""
    k = 0
    for _ in range(max_steps):
        step_once(runner)
        k = k + 1 if runner.base_still() else 0
        if k >= n_still:
            return True
    return False


def reset_station(runner):
    """시험에서만. 안전 멈춤·운반 중으로 끝났으면 접은 자세로 되돌리고, 바구니 장부·감시를 비운다."""
    w = runner.w
    if runner.state != "STOWED" or runner.fsm.busy:
        w.set_gains("usd")
        w.snap(w.stow9)
        runner.targets, runner.carrying, runner.held = w.stow9.copy(), None, False
        runner.fsm.state, runner.fsm.op = "STOWED", None
        runner.arm.fsm.reset()
        runner.arm.active = False
    if runner.ledger is not None:
        runner.ledger.reset()
        runner.basket_out.clear()
        runner.basket_checks = {}
    w.set_base("drive")


def run_tour_test(args, cfg, runner):
    """바구니 투어 정거장 시험 (Autoware 없음). 투어마다 약국에서 (집기 → 싣기) × 3 → 3개 실은 채 주행 시험 (첫 투어 소크) →
    tour 차례로 입원실 지점에서 꺼내기 → 놓기. --load-only 면 집기 → 싣기만 (탐침 E). 결과 episodes.csv·summary.json.

    처음 real_tours 투어는 실제로 도킹하고, 나머지는 도킹 자세로 바로 옮긴다 (순간 이동은 move_load 로 바구니 큐브도 같이)."""
    w, sc = runner.w, runner.sc
    sm = sc.SimulationManager
    os.makedirs(args.out, exist_ok=True)
    rec = sb.TourRecorder(sc, args.record) if args.record else None
    ph = cfg["stations"]["pharmacy"]["pose"]
    teleport(runner, ph)
    settle(runner, 30)
    warmup_cameras(runner)
    wall0 = time.perf_counter()
    order, wards = list(cfg["deliveries"]), list(cfg["tour"][1:-1])
    rows, outs = [], []
    for i in range(args.tours):
        real = i < args.real_tours
        il = interlock_ext() if i < args.interlock_tours else None
        reset_station(runner)
        move_load(runner, ph)
        reset_cubes(w, cfg, np.random.default_rng(args.seed * 1000 + i))
        settle(runner, 60)
        trow = {}
        for d in order:
            k, slot = int(d["cube"]), d["slot"]
            row = trow[k] = {"tour": i, "cube": k, "slot": slot, "ward": d["to"], "real_dock": real, "interlock": il is not None}
            start = ph if real else _deg(pg.stop_pose_for(w.tables["pharmacy"], cfg["dock"]["gap"], float(cfg["cubes"][k]["lateral"])))
            row["teleport_rel_mm_pick"] = round(move_load(runner, start), 3)
            if isinstance(runner.perc, yc.CapturePerception):  # YOLO 촬영 원자료에 투어·큐브 번호 (투어 단위로 나눈다)
                runner.perc.meta.update(tour=i, cube=k, real_dock=real)
            r = runner.start_pick(sm.get_simulation_time(), "pharmacy", k)
            if r != "시작":
                row["failed"] = f"pick {r}"
                continue
            pk = run_until_idle(runner, rec=rec, ext=il) or {}
            row.update({f"pick_{kk}": pk.get(kk) for kk in TOUR_PICK_KEYS})
            row["pick_first_ok"] = bool(pk.get("ok") and pk.get("retries") == 0)
            if runner.state != "CARRY":
                row["failed"] = f"집기 {pk.get('reason')}"
                continue
            if not real:  # 도킹 자세에서 약국 지점으로 (쥔 큐브 + 바구니 큐브)
                row["teleport_rel_mm_load"] = round(move_load(runner, ph), 3)
            wait_still(runner)
            r = runner.start_load(sm.get_simulation_time(), slot)
            if r != "시작":
                row["failed"] = f"load {r}"
                row["load_refused"] = True
                runner.start_stow(sm.get_simulation_time())
                run_until_idle(runner, rec=rec)
                continue
            ld = run_until_idle(runner, rec=rec, ext=il) or {}
            row.update({f"load_{kk}": ld.get(kk) for kk in LOAD_KEYS})
            if runner.state == "CARRY":  # 칸 위에서 실패하고 운반 자세로 돌아옴 → 접는다 (큐브는 놓친다)
                runner.start_stow(sm.get_simulation_time())
                run_until_idle(runner, rec=rec)
        if not args.load_only:
            for row in trow.values():
                row["soak"] = i == 0
            drive_test(runner, soak_s=args.soak if i == 0 else 0.0)
            settle(runner, 30)
            for ward in wards:
                d = next(dd for dd in order if dd["to"] == ward)
                k = int(d["cube"])
                row = trow[k]
                slot = runner.ledger.slot_of(k)
                if slot is None:
                    row.setdefault("failed", "실리지 않음 또는 칸에서 빠짐")
                    continue
                row["teleport_rel_mm"] = round(move_load(runner, cfg["stations"][ward]["pose"]), 3)
                chk = w.layout.in_slot(slot, *w.cube_pose_base(k), **runner._chk())
                row["in_before_unload"], row["off_before_unload_mm"] = chk["inside"], chk["off_mm"]
                wait_still(runner)
                r = runner.start_unload(sm.get_simulation_time(), slot)
                if r != "시작":
                    row["failed"] = f"unload {r}"
                    row["unload_refused"] = True
                    continue
                ul = run_until_idle(runner, rec=rec, ext=il) or {}
                row.update({f"unload_{kk}": ul.get(kk) for kk in UNLOAD_KEYS})
                if runner.state != "CARRY":
                    row["failed"] = f"꺼내기 {ul.get('reason')}"
                    continue
                if not real:
                    dock = pg.stop_pose_for(w.tables[ward], cfg["dock"]["gap"], 0.0)
                    row["teleport_rel_mm_place"] = round(move_load(runner, _deg(dock)), 3)
                wait_still(runner)
                r = runner.start_place(sm.get_simulation_time(), ward)
                if r != "시작":
                    row["failed"] = f"place {r}"
                    runner.start_stow(sm.get_simulation_time())
                    run_until_idle(runner, rec=rec)
                    continue
                pl = run_until_idle(runner, rec=rec, ext=il) or {}
                row.update({f"place_{kk}": pl.get(kk) for kk in PLACE_KEYS})
        outs += [dict(e, tour=i) for e in runner.basket_out]
        rows += list(trow.values())
        brief = [{kk: r_.get(kk) for kk in ("cube", "slot", "pick_ok", "load_loaded", "load_err_mm", "unload_ok", "place_placed",
                                            "place_place_err_m", "failed")} for r_ in trow.values()]
        print(f"[tour] {i}: {json.dumps(brief, ensure_ascii=False, default=str)} 바구니 밖 {len(runner.basket_out)} "
              f"벽시계 {time.perf_counter() - wall0:.0f} s", flush=True)
    if rec is not None:
        rec.close()
    keys = sorted({kk for r_ in rows for kk in r_})
    with open(os.path.join(args.out, "episodes.csv"), "w", newline="") as f:
        wcsv = csv.DictWriter(f, fieldnames=keys)
        wcsv.writeheader()
        wcsv.writerows([{kk: (json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v) for kk, v in r_.items()} for r_ in rows])
    s = tour_summary(rows, outs, args)
    s["wall_s"] = round(time.perf_counter() - wall0, 1)
    if runner.perc is not None and isinstance(getattr(runner.perc.det, "stats", None), dict):  # YOLO 검출기 거른 이유 (프레임 × 카메라)
        s["yolo_stats"] = dict(runner.perc.det.stats)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(s, f, ensure_ascii=False, indent=1, default=str)
    print(f"[tour] 요약 {json.dumps(s, ensure_ascii=False, default=str)}", flush=True)


def tour_summary(rows, outs, args):
    """투어 시험 요약 (context-notes 11-09 U5 판정 기준 항목)."""
    n = len(rows)

    def vals(key, rs=rows):
        return [r[key] for r in rs if r.get(key) is not None]

    picked = [r for r in rows if ("load_ok" in r) or r.get("load_refused")]  # 집어서 싣기를 시도한 것
    first = sum(bool(r.get("pick_first_ok")) for r in rows)
    got = sum(bool(r.get("pick_ok")) for r in rows)
    loaded = [r for r in rows if r.get("load_loaded")]
    unl = [r for r in rows if ("unload_ok" in r) or r.get("unload_refused")]
    unloaded = [r for r in rows if r.get("unload_ok") and r.get("unload_held")]
    placed = [r for r in rows if r.get("place_placed")]
    real = [r for r in rows if r.get("real_dock")]
    s = {"rows": n, "pick_first": [first, n, wilson(first, n)], "pick_total": [got, n, wilson(got, n)],
         "load_fail_or_refused": [len(picked) - len(loaded), len(picked)], "loaded": [len(loaded), n, wilson(len(loaded), n)],
         "load_err_max_mm": max(vals("load_err_mm", loaded), default=None), "wall_landing": sum(bool(r.get("load_wall_landing")) for r in rows),
         "load_tilt_max_deg": max(vals("load_tilt_deg", loaded), default=None),
         "load_yaw_max_deg": max((abs(v) for v in vals("load_yaw_deg", loaded)), default=None),
         "solve_shift_max_mm": max(vals("load_solve_shift_mm"), default=None), "basket_out": len(outs),
         "in_before_unload_false": sum(1 for r in rows if r.get("in_before_unload") is False)}
    if not args.load_only:
        s.update({"unload_refused": sum(bool(r.get("unload_refused")) for r in rows), "unload_attempted": len(unl),
                  "unload_fail": sum(1 for r in unl if not (r.get("unload_ok") and r.get("unload_held"))),
                  "unload_first": sum(1 for r in unloaded if not r.get("unload_retries")),
                  "place_fail": [sum(1 for r in unloaded if not r.get("place_placed")), len(unloaded)],
                  "placed": [len(placed), n, wilson(len(placed), n)], "place_err_max_m": max(vals("place_place_err_m"), default=None),
                  "place_tilt_max_deg": max(vals("place_tilt_deg"), default=None),
                  "tip_over_wall_min_mm": min(vals("unload_tip_over_wall_mm"), default=None),
                  "hand_over_wall_min_mm": min(vals("unload_hand_over_wall_mm"), default=None),
                  "neighbor_min_mm": min(vals("unload_neighbor_mm"), default=None)})
    interlock_keys = ("load_arm_base_mm", "unload_arm_base_mm", "pick_arm_base_mm", "place_arm_base_mm")
    s.update({"others_max_mm": max(vals("load_others_mm") + vals("unload_others_mm"), default=None),
              "clr_basket_min_m": min(vals("load_clr_basket") + vals("unload_clr_basket"), default=None),
              "clr_target_min_m": min(vals("load_clr_target") + vals("unload_clr_target"), default=None),
              "pick_basket_max_mm": max(vals("pick_basket_mm"), default=None),
              "arm_base_max_mm": max(vals("pick_arm_base_mm") + vals("load_arm_base_mm") + vals("unload_arm_base_mm") + vals("place_arm_base_mm"),
                                     default=None),
              "arm_base_max_mm_interlock": max([r[kk] for r in rows if r.get("interlock") for kk in interlock_keys if r.get(kk) is not None],
                                               default=None),
              "teleport_rel_max_mm": max(vals("teleport_rel_mm") + vals("teleport_rel_mm_load") + vals("teleport_rel_mm_place"), default=None),
              "dock_err_max_m": max(vals("pick_dock_err_m", real) + vals("place_dock_err_m", real), default=None),
              "dock_yaw_max_deg": max((abs(v) for v in vals("pick_dock_yaw_deg", real) + vals("place_dock_yaw_deg", real)), default=None),
              "undock_err_max_m": max(vals("pick_undock_err_m", real) + vals("place_undock_err_m", real), default=None),
              "undock_yaw_max_deg": max((abs(v) for v in vals("pick_undock_yaw_deg", real) + vals("place_undock_yaw_deg", real)), default=None),
              "gap_min_m": min(vals("pick_gap_min", real) + vals("place_gap_min", real), default=None),
              "failed": [r.get("failed") for r in rows if r.get("failed")], "load_only": bool(args.load_only), "seed": args.seed})
    return s


def probe_unload_grid(args, cfg, runner):
    """D. 꺼내기 격자 (주행 없이 정답으로 큐브를 둔다). 칸마다 자리 9 (가운데·벽·구석) × yaw −20·0·+20°. 쥐고 들기, 쥐는 순간 메시 여유."""
    w, L, sm = runner.w, runner.w.layout, runner.sc.SimulationManager
    slots = list(L.slots)
    rows = []
    for slot in slots:
        for yaw in (-20.0, 0.0, 20.0):
            r = L.reach(math.radians(yaw))
            for sx in (-1, 0, 1):
                for sy in (-1, 0, 1):
                    reset_station(runner)
                    move_load(runner, cfg["stations"]["ward_c"]["pose"], settle_steps=0)
                    for k, s2 in enumerate(slots):
                        d = (sx * r, sy * r) if s2 == slot else (0.0, 0.0)
                        w.set_cube_base(k, np.array([*(L.slots[s2]["xy"] + np.array(d)), L.cube_z + 0.001]),
                                        bk.rot_z(math.radians(yaw if s2 == slot else 0.0)))
                        runner.ledger.put(s2, k)
                    settle(runner, 60)
                    row = {"slot": slot, "yaw": yaw, "sx": sx, "sy": sy}
                    res = runner.start_unload(sm.get_simulation_time(), slot)
                    if res != "시작":
                        row["refused"] = res
                    else:
                        ul = run_until_idle(runner) or {}
                        row.update({kk: ul.get(kk) for kk in UNLOAD_KEYS})
                        row["carry"] = runner.state == "CARRY" and bool(runner.held)
                    rows.append(row)
                    brief = {kk: row.get(kk) for kk in ("slot", "yaw", "sx", "sy", "carry", "retries", "tip_over_wall_mm", "hand_over_wall_mm",
                                                         "neighbor_mm", "others_mm", "refused", "reason")}
                    print(f"[probe] unload_grid {json.dumps(brief, ensure_ascii=False, default=str)}", flush=True)
    ok = [r for r in rows if r.get("carry")]

    def m(key, fn):
        v = [r[key] for r in rows if r.get(key) is not None]
        return fn(v) if v else None

    s = {"n": len(rows), "ok": len(ok), "refused": sum(1 for r in rows if "refused" in r), "retried": sum(1 for r in ok if r.get("retries")),
         "tip_over_wall_min_mm": m("tip_over_wall_mm", min), "hand_over_wall_min_mm": m("hand_over_wall_mm", min),
         "neighbor_min_mm": m("neighbor_mm", min), "others_max_mm": m("others_mm", max), "arm_base_max_mm": m("arm_base_mm", max)}
    s["pass"] = bool(s["ok"] >= s["n"] - 1 and (s["tip_over_wall_min_mm"] or 0) >= 4.0 and (s["hand_over_wall_min_mm"] or 0) >= 40.0
                     and (s["neighbor_min_mm"] is None or s["neighbor_min_mm"] >= 5.0) and (s["others_max_mm"] or 0) <= 1.0
                     and (s["arm_base_max_mm"] or 0) <= 1.0)
    print(f"[probe] unload_grid 요약 {s}", flush=True)
    return {**s, "rows": rows}


def interlock_ext():
    """인터록 시험용 바깥 명령. 도킹 들어가기·놓기 팔 동작 동안 0.3 m/s 앞으로 (장면 앱이 버려야 한다)."""
    return lambda kind: (0.3, 0.0, 0.2) if kind in ("move", "turn", "arm", "release") else (0.0, 0.0, 0.0)


def run_probe(args, cfg, runner):
    w, sc = runner.w, runner.sc
    os.makedirs(args.out, exist_ok=True)
    out = {}
    which = set(args.probe.split(","))
    home = cfg["stations"]["pharmacy"]["pose"]
    teleport(runner, home)
    reset_cubes(w, cfg, np.random.default_rng(0), jitter=False)
    settle(runner, 60)
    warmup_cameras(runner)
    if "fk" in which:  # FK 대 장면 (손 자세)
        rng = np.random.default_rng(7)
        worst_p = worst_a = 0.0
        w.set_gains("usd")
        for _ in range(20):
            q = np.clip(np.array(pp.READY_ARM) + rng.uniform(-0.5, 0.5, 7), fk.Q_LO + 0.05, fk.Q_HI - 0.05)
            q9 = np.concatenate([q, [pp.FINGER_OPEN] * 2])
            w.snap(q9)
            runner.targets = q9
            for _ in range(10):
                sc.step(0.0, 0.0, 0.0)
                w.set_targets(q9)
            qm, _ = w.joint_state()
            bp, bR = w.base_pose_R()
            H = fk.chain(qm[:7])[8]
            p_fk = bp + bR @ (fk.LINK0 + H[:3, 3])
            R_fk = bR @ H[:3, :3]
            pos, quat = (sb.to_np(a) for a in w.arm_view.get_world_poses())
            R_s = ps.rot_wxyz(quat[w.hand_i].astype(float))
            worst_p = max(worst_p, float(np.linalg.norm(pos[w.hand_i] - p_fk)))
            dR = R_s.T @ R_fk
            worst_a = max(worst_a, math.degrees(math.acos(min(1.0, (np.trace(dR) - 1) / 2))))
        out["fk"] = {"hand_pos_max_mm": round(1000 * worst_p, 3), "hand_rot_max_deg": round(worst_a, 4), "pass": worst_p <= 0.002}
        print(f"[probe] fk {out['fk']}", flush=True)
        w.snap(w.stow9)
        runner.targets = w.stow9.copy()
        settle(runner, 30)
    if "carry" in which:  # 운반 자세 메시 외형 (큐브 꼭짓점은 FK 손끝 기준)
        q9 = np.concatenate([runner.carry_q, [pp.FINGER_CLOSED] * 2])
        w.set_gains("carry")
        w.snap(q9)
        runner.targets = q9
        for _ in range(60):  # settle() 는 쉴 때 STOWED 자세로 되돌리므로 장면을 직접 진행한다
            sc.step(0.0, 0.0, 0.0)
            w.set_targets(q9)
        ranges = sc.body_ranges()
        arm = {n: r for n, r in ranges.items() if n.startswith("panda_")}
        lo = np.min([r[0] for r in arm.values()], axis=0)
        hi = np.max([r[1] for r in arm.values()], axis=0)
        cube = fk.tcp(runner.carry_q)[:3, 3] + fk.LINK0
        lo, hi = np.minimum(lo, cube - pp.CUBE_HALF * math.sqrt(2)), np.maximum(hi, cube + pp.CUBE_HALF * math.sqrt(2))
        fx, fy, fz = sb.FOOTPRINT
        margin = float(min(fx - hi[0], fx + lo[0], fy - abs(lo[1]), fy - abs(hi[1]), fz - hi[2]))
        out["carry"] = {"x": [round(lo[0], 3), round(hi[0], 3)], "y": [round(lo[1], 3), round(hi[1], 3)], "z": [round(lo[2], 3), round(hi[2], 3)],
                        "margin_m": round(margin, 4), "mast_clear_m": round(0.30 - max(abs(lo[1]), abs(hi[1])), 4), "pass": margin >= 0.0}
        print(f"[probe] carry {out['carry']}", flush=True)
        w.set_gains("usd")
        w.snap(w.stow9)
        runner.targets = w.stow9.copy()
        settle(runner, 30)
    if "detect" in which and runner.perc is not None:  # 약국 탁자 검출 (슬롯마다, 이웃 큐브 명목 자리)
        perc, T = runner.perc, w.tables["pharmacy"]
        out["detect"] = {}
        for k, c in enumerate(cfg["cubes"]):
            dock = pg.stop_pose_for(T, cfg["dock"]["gap"], float(c["lateral"]))
            teleport(runner, [dock[0], dock[1], math.degrees(dock[2])])
            reset_cubes(w, cfg, np.random.default_rng(0), jitter=False)
            settle(runner, 30)
            w.use(k=k, station="pharmacy")
            perc.det.tag_id = int(c["tag"])
            rng = np.random.default_rng(100 + k)
            seen, errs = 0, []
            for _ in range(args.detect_trials):
                xy, yaw = pg.sample_cube(rng, T, dock, tuple(cfg["cube_jitter"]["radius"]), cfg["cube_jitter"]["bearing_deg"],
                                         cfg["cube_jitter"]["yaw_deg"])
                w.place_cube((xy[0], xy[1], T.height + pp.CUBE_HALF + 0.005), yaw)
                settle(runner, 20)
                perc.set(False)
                perc.reset()
                perc.set(True)
                got = False
                for _ in range(args.frames):
                    sc.step(0.0, 0.0, 0.0)
                    if perc.update(gt_center=w.cube_pose()[0]) is not None:
                        got = True
                perc.set(False)
                seen += int(got)
                errs += [np.linalg.norm(e) for e in perc.err]
            out["detect"][str(k)] = {"seen": seen, "n": args.detect_trials, "ratio": round(seen / args.detect_trials, 4),
                                     "rms_mm": round(1000 * float(np.sqrt(np.mean(np.square(errs)))), 2) if errs else None}
            print(f"[probe] detect 큐브 {k} {out['detect'][str(k)]}", flush=True)
        teleport(runner, home)
        settle(runner, 30)
    if "rest" in which:  # 입원실 탁자 위 큐브 10 s 정지
        out["rest"] = {}
        for i, st in enumerate(WARDS):
            T = w.tables[st]
            p0 = np.array([T.c[0], T.c[1], T.height + pp.CUBE_HALF + 0.002])
            w.place_cube(p0, 0.3, k=i)
        settle(runner, 60)
        start = w.cube_positions()
        for _ in range(600):
            sc.step(0.0, 0.0, 0.0)
        moved = np.linalg.norm(w.cube_positions() - start, axis=1)
        out["rest"] = {"moved_mm": [round(1000 * float(v), 4) for v in moved], "z": [round(float(v), 4) for v in w.cube_positions()[:, 2]],
                       "pass": bool(moved.max() <= 0.001)}
        print(f"[probe] rest {out['rest']}", flush=True)
        reset_cubes(w, cfg, np.random.default_rng(0), jitter=False)
        settle(runner, 30)
    if "hold" in which:  # HOLD trace (넘겨받기 문턱 정하기). 넘겨받지 않고 정책 HOLD·DONE 을 끝까지 본다
        traces, results, diags = [], [], []
        k = 1
        T = w.tables["pharmacy"]
        dock = pg.stop_pose_for(T, cfg["dock"]["gap"], float(cfg["cubes"][k]["lateral"]))
        for i in range(args.hold_first, args.hold_first + args.hold_trials):
            teleport(runner, [dock[0], dock[1], math.degrees(dock[2])])
            reset_cubes(w, cfg, np.random.default_rng(500 + i))
            settle(runner, 60)
            w.use(k=k, station="pharmacy")
            if runner.perc is not None:
                runner.perc.det.tag_id = int(cfg["cubes"][k]["tag"])
            runner.trace = []
            x, y, th = sc.base_pose()
            cp0, cq0 = w.cube_pose()
            r0, b0 = pg.cube_relation(x, y, th, cp0[:2])
            diag = {"i": i, "radius": round(r0, 4), "bearing_deg": round(math.degrees(b0), 2),
                    "cube_yaw_deg": round(math.degrees(pg.wrap(pp.yaw(cq0) - th)), 2), "cube_local": np.round(T.to_local(cp0[:2]), 4).tolist(),
                    "path": []}
            runner.arm.fsm.reset()
            goal = pp.sample_goal(runner.rng, w.cube_pose()[0])
            diag["goal_dz"] = round(float(goal[2] - cp0[2]), 4)
            runner.arm.start(sc.SimulationManager.get_simulation_time(), goal)
            t_end = sc.SimulationManager.get_simulation_time() + 20.0
            n = 0
            while runner.arm.state != "DONE" and sc.SimulationManager.get_simulation_time() < t_end:
                t = sc.SimulationManager.get_simulation_time()
                runner.arm.pre_step(t)
                sc.step(0.0, 0.0, 0.0)
                t = sc.SimulationManager.get_simulation_time()
                runner.arm.post_step(t)
                n += 1
                if n % 6 == 0 and runner.arm.state in ("POLICY", "HOLD"):  # 정책 동안 0.1 s 마다 큐브 높이·손끝 거리·손가락
                    q, _ = w.joint_state()
                    p_tcp, _ = w.hand_tcp()
                    cp, _ = w.cube_pose()
                    diag["path"].append([round(t, 2), round(float(cp[2]), 4), round(float(np.linalg.norm(cp - p_tcp)), 4),
                                         round(float(q[7]), 4), runner.arm.state[0]])
                if runner.arm.state in ("HOLD", "DONE"):
                    q, qd = w.joint_state()
                    p_tcp, _ = w.hand_tcp()
                    cp, _ = w.cube_pose()
                    runner.trace.append([t, *q[7:9], *qd[7:9], float(np.linalg.norm(cp - p_tcp)), float(cp[2]),
                                         1.0 if runner.arm.state == "HOLD" else 2.0])
            results.append(dict(runner.arm.fsm.result or {}))
            traces.append(np.array(runner.trace))
            cpe, _ = w.cube_pose()
            keep = ("det_n", "det_err_rms_mm", "t_first_det", "started_blind", "cube_move_mm", "ended_early")
            diag.update({k2: v for k2, v in runner.arm.result().items() if k2 in keep})
            diag["cube_end_local"] = np.round(T.to_local(cpe[:2]), 4).tolist()
            diag["cube_end_z"] = round(float(cpe[2]), 4)
            diags.append(diag)
            runner.trace = None
            runner.arm.request_stow(sc.SimulationManager.get_simulation_time())
            while runner.arm.state != "STOWED":
                t = sc.SimulationManager.get_simulation_time()
                runner.arm.pre_step(t)
                sc.step(0.0, 0.0, 0.0)
                runner.arm.post_step(sc.SimulationManager.get_simulation_time())
            runner.arm.active = False
            print(f"[probe] hold {i}: {results[-1]} trace {len(traces[-1])} step "
                  f"{json.dumps({k2: v for k2, v in diag.items() if k2 != 'path'}, ensure_ascii=False, default=str)}", flush=True)
        np.savez(os.path.join(args.out, "hold_traces.npz"), **{f"t{i}": tr for i, tr in enumerate(traces)})
        out["hold"] = {"results": results, "diag": diags, "first": args.hold_first,
                       "cols": "t, finger1, finger2, v1, v2, cube_tcp_dist, cube_z, state(1 HOLD 2 DONE)"}
    if "lateral" in which:  # 옆 방향 작은 명령에 베이스가 따르는지 (관절 뿌리에서 먼 입원실 A 와 가까운 약국, 도킹·주행 모드)
        out["lateral"] = {}
        for where, pose in (("ward_a", [144.0, 84.0, 90.0]), ("pharmacy", [221.0, 70.0, 0.0])):
            for mode in ("dock", "drive"):
                teleport(runner, pose)
                settle(runner, 30)
                w.set_base(mode)
                fr = [j.GetAttribute("physxJoint:jointFriction").Get() for j in w.base_joint_prims]
                res = []
                for v in (0.005, 0.01, 0.02, 0.05):
                    x0, y0, _ = sc.base_pose()
                    for _ in range(120):  # 2 s
                        sc.step(0.0, -v, 0.0)
                        w.set_targets(runner.targets)
                    x1, y1, _ = sc.base_pose()
                    res.append([v, round(1000 * math.hypot(x1 - x0, y1 - y0) / (2.0 * v * 1000) * 1000, 1)])  # 명령 대비 % 
                    for _ in range(30):
                        sc.step(0.0, 0.0, 0.0)
                out["lateral"][f"{where}_{mode}"] = {"friction": fr, "follow_pct": res}
                print(f"[probe] lateral {where} {mode} 마찰 {fr} 따름 % {res}", flush=True)
        w.set_base("drive")
    if "grip" in which:  # 넘겨받은 뒤 손가락 방식 비교 (1.5 s 정지 → 3 s 동안 운반 자세로 → 쥔 채인지)
        out["grip"] = probe_grip(args, cfg, runner)
    if "limits" in which:  # A1 USD 관절 한계 (franka_kin.Q_LO_USD·Q_HI_USD 와 같은가)
        ai = sc.robot.get_dof_indices(list(pp.ARM_JOINTS))
        lo, hi = (sb.to_np(a)[0].astype(float) for a in sc.robot.get_dof_limits(dof_indices=ai))
        d = float(max(np.abs(lo - fk.Q_LO_USD).max(), np.abs(hi - fk.Q_HI_USD).max()))
        out["limits"] = {"lo": np.round(lo, 5).tolist(), "hi": np.round(hi, 5).tolist(), "max_diff_rad": round(d, 6), "pass": d <= 1e-3}
        print(f"[probe] limits {out['limits']}", flush=True)
    if "basket_mass" in which:  # A2 base_link 질량·CoM·관성 (바구니 유무를 두 번 돌려 비교), 링크·DOF 수, 바구니 상자 범위
        r = sc.robot
        names = list(r.link_names)
        kb = names.index("base_link")
        m = sb.to_np(r.get_link_masses())[0]
        cp, cq = (sb.to_np(a)[0] for a in r.get_link_coms())
        inertia = sb.to_np(r.get_link_inertias())[0]
        out["basket_mass"] = {"basket": w.layout is not None, "links": len(names), "dofs": int(r.num_dofs), "base_mass": float(m[kb]),
                              "base_com": np.round(cp[kb], 7).tolist(), "base_com_q": np.round(cq[kb], 7).tolist(),
                              "base_inertia": np.round(np.asarray(inertia[kb]).ravel(), 7).tolist(),
                              "bounds_err_m": (round(w.basket_bounds(), 7) if w.layout is not None else None)}
        print(f"[probe] basket_mass {out['basket_mass']}", flush=True)
    cw = ContactWatch() if w.layout is not None and any(x in which for x in ("basket_rest", "basket_drive", "unload_grid")) else None
    if "deck_rest" in which:  # 바구니 밖 데크 (x −0.30, y 0) 위 큐브 높이 (데크 윗면 0.28 + 0.024 와의 차, 접촉 높이 진단)
        teleport(runner, cfg["stations"]["pharmacy"]["pose"])
        settle(runner, 30)
        w.set_cube_base(0, np.array([-0.30, 0.0, 0.28 + pp.CUBE_HALF + 0.001]), np.eye(3))
        settle(runner, 120)
        p0, _ = w.cube_pose_base(0)
        out["deck_rest"] = {"z": round(float(p0[2]), 5), "dz_mm": round(1000.0 * float(p0[2] - 0.28 - pp.CUBE_HALF), 3)}
        print(f"[probe] deck_rest {out['deck_rest']}", flush=True)
    if "basket_rest" in which and w.layout is not None:  # B 칸 안 정지
        out["basket_rest"] = probe_basket_rest(args, cfg, runner)
    if "basket_drive" in which and w.layout is not None:  # C 3개 실은 채 주행 시험
        out["basket_drive"] = probe_basket_drive(args, cfg, runner)
    if "unload_grid" in which and w.layout is not None:  # D 꺼내기 격자 (주행 없이 정답으로 큐브를 둠)
        out["unload_grid"] = probe_unload_grid(args, cfg, runner)
    if "yolo_dr" in which and isinstance(runner.perc, yc.CapturePerception):  # YOLO B 무작위 장면 촬영 (--capture 필요)
        out["yolo_dr"] = probe_yolo_dr(args, cfg, runner)
    if cw is not None:
        out["contacts"] = cw.summary()
        print(f"[probe] contacts {json.dumps({k: v for k, v in out['contacts'].items() if k != 'pairs'}, ensure_ascii=False)}", flush=True)
    with open(os.path.join(args.out, "probe.json"), "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=str)
    print(f"[probe] 끝 {json.dumps({k: v for k, v in out.items() if k != 'hold'}, ensure_ascii=False, default=str)}", flush=True)


def probe_yolo_dr(args, cfg, runner):
    """B 무작위 장면 촬영 (YOLO 데이터 취득 Y4). 장면마다 pick/yolo_dr.sample_scene → 큐브 치우기·베이스·팔·큐브 놓기 + DomainRandomizer
    (조명·재질·덮개·바닥판·방해 물체·카메라 장착) → k 프레임 → 찍기 (원자료 <capture>/B).

    --dr-scan 이면 장면마다 바꾼 뒤 프레임 1..dr_kmax+8 을 받아 두 카메라 모두 '프레임 j 와 j+8 평균 절대 차 ≤ 1 (8비트)' 인
    가장 작은 j (가라앉음 k) 를 잰다 (smoke). 팔 관절 기록은 A 원자료 (--dr-arm-library, 기본 <capture>/A/raw) 에서 읽는다."""
    import glob
    import re

    import omni.usd
    import yolo_dr as yd

    w, perc = runner.w, runner.perc
    cc = cfg["capture"]
    lib_dir = os.path.expanduser(args.dr_arm_library) if args.dr_arm_library else os.path.join(os.path.dirname(perc.root), "A", "raw")
    lib = []
    for f in sorted(glob.glob(os.path.join(lib_dir, "*.json"))):
        try:
            lib.append(json.load(open(f))["joints"])
        except (ValueError, KeyError):  # 쓰는 중이던 파일 등
            pass
    tx = cc["textures"]
    inc, exc = re.compile(tx["include"]), re.compile(tx["exclude"])
    textures = sorted(p for p in glob.glob(os.path.join(os.path.expanduser(tx["root"]), "**", "*"), recursive=True)
                      if p.lower().endswith((".png", ".jpg")) and inc.search(os.path.basename(p)) and not exc.search(p))
    hdris = [p for p in (os.path.expanduser(h) for h in cc["hdris"]) if os.path.exists(p)]
    ctx = {"tables": w.tables, "laterals": {cfg["root"]: [float(c["lateral"]) for c in cfg["cubes"]]}, "base_z": float(w.base_pose_R()[0][2]),
           "stow9": [float(v) for v in w.stow9], "ready9": [float(v) for v in ps.READY9], "arm_library": lib,
           "class_colors": cfg["appearance"]["colors"], "table_colors": cc["table_colors"], "floor_color": cc["floor_color"],
           "n_textures": len(textures), "n_hdris": len(hdris), **({"items": w.item_variants} if w.item_variants else {})}
    print(f"[yolo_dr] 팔 기록 {len(lib)} ({lib_dir}), 텍스처 {len(textures)}, HDRI {len(hdris)}, 장면 {args.dr_scenes}, k {args.dr_k}, "
          f"scan {args.dr_scan}", flush=True)
    dr = yc.DomainRandomizer(omni.usd.get_context().get_stage(), perc, textures, hdris, items=w.item_pool)
    import carb

    with open(os.path.join(args.out, "rtx_settings.json"), "w") as f:  # 렌더 설정 기록 (가라앉음 진단·재현용)
        json.dump(carb.settings.get_settings().get("/rtx"), f, indent=1, default=str)
    rng = np.random.default_rng(args.seed * 7919 + 17)
    perc.set(True)
    for _ in range(ps.CAM_DISCARD + 2):
        step_once(runner)
    scan, n_cap, n_warm, t0 = [], 0, 0, time.perf_counter()
    park = np.array([1.0, 0.0, 0.0, 0.0])
    plan = [yd.sample_scene(rng, ctx, cc.get("dr")) for _ in range(args.dr_scenes)]
    # 정거장별로 묶어 찍는다 (11-22 E3. 정거장이 바뀐 장면은 조명 수렴이 최대 18 프레임, 같은 정거장 안은 최대 12).
    # 묶음의 첫 장면은 찍지 않고 --dr-warmup 프레임 동안 데우기만 한다. 그래서 찍는 장면은 모두 같은 정거장 안에서 바뀐 장면이다
    order = sorted(range(len(plan)), key=lambda n: plan[n]["station"])
    st_prev = None
    for n_done, i in enumerate(order):
        s = plan[i]
        warm = s["station"] != st_prev
        st_prev = s["station"]
        bx, by, byaw = s["base"]
        for kk in range(len(w.cube_views)):  # 안 쓰는 큐브는 바닥 아래 (카메라 밖)
            w.set_cube_pose(kk, (bx, by, -2.0 - 0.2 * kk), park)
        teleport(runner, [bx, by, math.degrees(byaw)])
        q9 = np.asarray(s["arm"]["q"], dtype=float)
        w.snap(q9)
        runner.targets, runner.hold_q = q9.copy(), q9.copy()  # 쉬는 동안 접은 자세로 끌려가지 않게 (11-22 E2. 안 하면 2.6 rad/s 로 접힘)
        for cu in s["cubes"]:
            if cu is not None:
                w.place_cube(cu["pos"], cu["yaw"], k=cu["k"])
        paths = dr.apply(s, w, w.tables)
        perc.dr = {**s, **paths}
        if warm:
            for _ in range(args.dr_warmup):
                step_once(runner)
            n_warm += 1
            continue
        n_steps = args.dr_kmax + 9 if args.dr_scan else args.dr_k
        frames, p_prev, q_err = [], None, []
        for j in range(n_steps):
            p_prev = np.asarray(w.base_pose_R()[0], dtype=float)
            step_once(runner)
            if args.dr_scan:
                g = perc.grab()
                frames.append(None if g is None else [x[::2, ::2].astype(np.int16) for x in g])
                q_err.append(round(float(np.abs(w.joint_state()[0][:7] - q9[:7]).max()), 4))  # 팔이 놓은 자세에 머무는지 [rad]
        if args.dr_scan:
            if i < args.dr_scan_dump:  # 진단용. 바꾼 뒤 프레임 몇 장과 차 영상을 남긴다
                import cv2

                ddir = os.path.join(args.out, "scan_frames")
                os.makedirs(ddir, exist_ok=True)
                for j in sorted({0, 4, 8, 16, args.dr_kmax, args.dr_kmax + 8}):
                    if j < len(frames) and frames[j] is not None:
                        cv2.imwrite(os.path.join(ddir, f"s{i:03d}_f{j:03d}.jpg"), cv2.cvtColor(frames[j][0].astype(np.uint8), cv2.COLOR_RGB2BGR))
                if frames[16] is not None and frames[24 if len(frames) > 24 else -1] is not None:
                    dv = np.abs(frames[16][0] - frames[24 if len(frames) > 24 else -1][0]).astype(np.float32)
                    cv2.imwrite(os.path.join(ddir, f"s{i:03d}_diff16.png"), np.clip(dv * 8, 0, 255).astype(np.uint8)[..., ::-1])
            diffs = [max(float(np.abs(frames[j][c] - frames[j + 8][c]).mean()) for c in range(len(frames[j])))
                     if frames[j] is not None and frames[j + 8] is not None else 99.0 for j in range(args.dr_kmax + 1)]
            k_ok = [j + 1 for j, dv in enumerate(diffs) if dv <= 1.0]
            scan.append({"scene": i, "diffs": [round(x, 3) for x in diffs], "k_min": k_ok[0] if k_ok else None, "arm_mode": s["arm"]["mode"],
                         "q_err": q_err})
        rgbs = perc.grab()
        if rgbs is None:
            continue
        move = 1000.0 * float(np.linalg.norm(np.asarray(w.base_pose_R()[0], dtype=float) - p_prev))
        perc.capture(rgbs, "dr", "B", move, extra={"scene": i})
        n_cap += 1
        if (n_done + 1) % 200 == 0:
            print(f"[yolo_dr] {n_done + 1}/{args.dr_scenes} 장면, {(time.perf_counter() - t0) / (n_done + 1):.3f} s/장면", flush=True)
    runner.hold_q = None
    wall = time.perf_counter() - t0
    out = {"scenes": args.dr_scenes, "warmup_scenes": n_warm, "captured": n_cap, "k": args.dr_k, "wall_s": round(wall, 1),
           "s_per_scene": round(wall / max(1, args.dr_scenes), 4), "arm_library": len(lib), "textures": len(textures), "hdris": len(hdris)}
    if args.dr_scan:
        ks = [r["k_min"] for r in scan]
        out["scan"] = {"k_worst": None if any(k is None for k in ks) else max(ks), "never_settled": sum(k is None for k in ks),
                       "k_hist": {str(k): ks.count(k) for k in sorted(set(k for k in ks if k is not None))}}
        with open(os.path.join(args.out, "yolo_dr_scan.json"), "w") as f:
            json.dump({"summary": out["scan"], "scenes": scan}, f, indent=1)
    print(f"[yolo_dr] 끝 {out}", flush=True)
    return out


def place_in_slots(runner, offs, yaw_deg=0.0, lift=0.001):
    """큐브 k 를 k 번째 칸에 둔다 (칸 가운데 + offs[k] (base_link xy), yaw, 바닥 위 lift 띄움)."""
    w = runner.w
    L = w.layout
    for k, slot in enumerate(L.slots):
        w.set_cube_base(k, np.array([*(L.slots[slot]["xy"] + np.asarray(offs[k], float)), L.cube_z + lift]), bk.rot_z(math.radians(yaw_deg)))


def probe_basket_rest(args, cfg, runner):
    """B. 칸 안 큐브 정지 (가운데·앞벽·구석 × yaw 0·15°, 약국·입원실 C) 동안 이동·기울기·높이."""
    w, L = runner.w, runner.w.layout
    slots = list(L.slots)
    rows = []
    for where in ("pharmacy", "ward_c"):
        teleport(runner, cfg["stations"][where]["pose"])
        settle(runner, 30)
        for pos in ("center", "front", "corner"):
            for yaw in (0.0, 15.0):
                r = L.reach(math.radians(yaw))
                d = {"center": (0.0, 0.0), "front": (r, 0.0), "corner": (r, r)}[pos]
                place_in_slots(runner, [d] * len(slots), yaw)
                settle(runner, 60)
                p0 = [w.cube_pose_base(k)[0] for k in range(len(slots))]
                tilt = [0.0] * len(slots)
                for i in range(int(round(args.rest_s / sb.DT))):
                    step_once(runner)
                    if i % 6 == 0:
                        tilt = [max(tilt[k], math.degrees(bk.cube_tilt_yaw(w.cube_pose_base(k)[1])[0])) for k in range(len(slots))]
                for k, slot in enumerate(slots):
                    p1, R1 = w.cube_pose_base(k)
                    rows.append({"where": where, "pos": pos, "yaw": yaw, "slot": slot, "moved_mm": round(1000.0 * float(np.linalg.norm(p1 - p0[k])), 4),
                                 "tilt_deg": round(tilt[k], 4), "dz_mm": round(1000.0 * float(p1[2] - L.cube_z), 4),
                                 "inside": L.in_slot(slot, p1, R1)["inside"]})
                print(f"[probe] basket_rest {where} {pos} yaw {yaw:.0f}: {[(r_['slot'], r_['moved_mm'], r_['tilt_deg'], r_['dz_mm']) for r_ in rows[-len(slots):]]}",
                      flush=True)
    s = {"n": len(rows), "moved_max_mm": max(r["moved_mm"] for r in rows), "tilt_max_deg": max(r["tilt_deg"] for r in rows),
         "dz_max_mm": max(abs(r["dz_mm"]) for r in rows), "inside": sum(r["inside"] for r in rows)}
    s["pass"] = bool(s["moved_max_mm"] <= 1.0 and s["tilt_max_deg"] <= 0.5 and s["dz_max_mm"] <= 1.0 and s["inside"] == s["n"])
    print(f"[probe] basket_rest 요약 {s}", flush=True)
    return {**s, "rows": rows}


def probe_basket_drive(args, cfg, runner):
    """C. 3개 실은 채 drive_test (즉시 정지·±90° 회전, 첫 회 소크). 시행마다 칸 안·높이·기울기·튐, 정상 구간 이동."""
    w, L = runner.w, runner.w.layout
    slots = list(L.slots)
    n = len(slots)
    teleport(runner, cfg["stations"]["pharmacy"]["pose"])
    settle(runner, 30)
    place_in_slots(runner, [(0.0, 0.0)] * n)
    settle(runner, 60)
    trk = {"seg": None, "start": None, "moves": [], "hop": [0.0] * n, "tilt": [0.0] * n}

    def mark(name):
        cur = [w.cube_pose_base(k)[0] for k in range(n)]
        if trk["seg"] is not None:
            trk["moves"].append((trk["seg"], max(float(np.linalg.norm(cur[k] - trk["start"][k])) for k in range(n))))
        trk["seg"], trk["start"] = name, cur

    def track(t):
        if runner.k_post % 2:
            return
        for k in range(n):
            p, R = w.cube_pose_base(k)
            trk["hop"][k] = max(trk["hop"][k], float(p[2] - L.cube_z))
            trk["tilt"][k] = max(trk["tilt"][k], math.degrees(bk.cube_tilt_yaw(R)[0]))

    rows = []
    runner.tracker = track
    try:
        for i in range(args.drive_trials):
            trk.update(seg=None, start=None, moves=[], hop=[0.0] * n, tilt=[0.0] * n)
            drive_test(runner, soak_s=args.soak if i == 0 else 0.0, mark=mark, vmax=args.drive_v, wmax=args.drive_wz)
            settle(runner, 30)
            end = [L.in_slot(slot, *w.cube_pose_base(k), tilt_max_deg=2.0, z_tol=0.002) for k, slot in enumerate(slots)]
            normal = [mv for seg, mv in trk["moves"] if seg not in ("instant", "end")]
            row = {"trial": i, "inside": sum(e["inside"] for e in end), "off_mm": [e["off_mm"] for e in end],
                   "axis_mm": [round(1000.0 * max(abs(e["dx"]), abs(e["dy"])), 2) for e in end], "dz_mm": [round(1000 * e["dz"], 3) for e in end],
                   "tilt_end_deg": [e["tilt_deg"] for e in end], "tilt_mid_max_deg": round(max(trk["tilt"]), 3),
                   "hop_max_mm": round(1000.0 * max(trk["hop"]), 3), "normal_move_max_mm": round(1000.0 * max(normal, default=0.0), 3),
                   "instant_move_mm": round(1000.0 * max((mv for seg, mv in trk["moves"] if seg == "instant"), default=0.0), 3)}
            rows.append(row)
            print(f"[probe] basket_drive {i}: {row}", flush=True)
    finally:
        runner.tracker = None
    s = {"trials": len(rows), "inside": sum(r["inside"] for r in rows), "of": n * len(rows), "off_max_mm": max(max(r["off_mm"]) for r in rows),
         "axis_max_mm": max(max(r["axis_mm"]) for r in rows),
         "dz_max_mm": max(max(abs(x) for x in r["dz_mm"]) for r in rows), "tilt_end_max_deg": max(max(r["tilt_end_deg"]) for r in rows),
         "tilt_mid_max_deg": max(r["tilt_mid_max_deg"] for r in rows), "hop_max_mm": max(r["hop_max_mm"] for r in rows),
         "normal_move_max_mm": max(r["normal_move_max_mm"] for r in rows), "drive_v": args.drive_v, "drive_wz": args.drive_wz}
    # 칸 안 = 축마다 벗어남 ≤ 칸 여유 + 1 mm (37 mm). 가운데에서의 유클리드 거리 (off) 는 벽에 붙은 큐브가 옆으로 비키면 더 커서 기록만 한다
    s["pass"] = bool(s["inside"] == s["of"] and s["axis_max_mm"] <= 37.0 and s["dz_max_mm"] <= 2.0 and s["tilt_end_max_deg"] <= 2.0
                     and s["tilt_mid_max_deg"] <= 15.0 and s["hop_max_mm"] <= 5.0 and s["normal_move_max_mm"] <= 2.0)
    print(f"[probe] basket_drive 요약 {s}", flush=True)
    return {**s, "rows": rows}


def probe_grip(args, cfg, runner):
    """쥐기 방식 탐침. zero = 목표 0 (학습 게인 200 N), freeze = 넘겨받은 손가락 자리 고정, minus1 = 그 자리 − 1 mm,
    soft = 목표 0 에 힘 20 N, dither = 정책처럼 step 마다 닫기·열기. 정책은 큐브 윗모서리를 얕게 집어 세게 조이면 빠진다 (smoke2)."""
    w, sc = runner.w, runner.sc
    sm = sc.SimulationManager
    k, T = 1, w.tables["pharmacy"]
    dock = pg.stop_pose_for(T, cfg["dock"]["gap"], float(cfg["cubes"][k]["lateral"]))
    res = {}
    for v in args.grip_variants.split(","):
        rows = []
        for j in range(args.grip_trials):
            teleport(runner, [dock[0], dock[1], math.degrees(dock[2])])
            reset_cubes(w, cfg, np.random.default_rng(700 + j))
            settle(runner, 60)
            w.use(k=k, station="pharmacy")
            runner.arm.fsm.reset()
            runner.arm.start(sm.get_simulation_time(), pp.sample_goal(runner.rng, w.cube_pose()[0]))
            run, t_end, took = 0, sm.get_simulation_time() + 20.0, False
            while sm.get_simulation_time() < t_end:
                t = sm.get_simulation_time()
                runner.arm.pre_step(t)
                sc.step(0.0, 0.0, 0.0)
                runner.arm.post_step(sm.get_simulation_time())
                q, _ = w.joint_state()
                f = q[7:9]
                ok = runner.arm.state in ("HOLD", "DONE") and runner.fingers_in_window(f) and runner.held_now()
                run = run + 1 if ok else 0
                if run >= int(runner.tk["still_steps"]):
                    took = True
                    break
                if runner.arm.state == "DONE" and not (runner.arm.fsm.result or {}).get("held"):
                    break
            row = {"trial": j, "takeover": took}
            if took:
                runner.arm.active = False
                q0, _ = w.joint_state()
                w.set_gains("carry")
                if v == "soft":
                    e = sb.to_np(w.r.get_dof_max_efforts(dof_indices=w.idx)).copy()
                    e[0, 7:] = 20.0
                    w.r.set_dof_max_efforts(e, dof_indices=w.idx)
                    w.gain_mode = "carry_soft"
                hold_f = {"zero": [0.0, 0.0], "freeze": list(q0[7:9]), "minus1": list(q0[7:9] - 0.001), "soft": [0.0, 0.0]}.get(v)
                n = 0

                def fingers():
                    if v == "dither":
                        return [pp.FINGER_CLOSED] * 2 if n % 2 == 0 else [pp.FINGER_OPEN] * 2
                    return hold_f

                for n in range(90):  # 1.5 s 정지
                    w.set_targets(np.concatenate([q0[:7], fingers()]))
                    sc.step(0.0, 0.0, 0.0)
                row["held_rest"] = runner.held_now()
                q1, _ = w.joint_state()
                row["fingers_rest"] = [round(float(x), 4) for x in q1[7:9]]
                for n in range(180):  # 3 s 동안 운반 자세로 (부드러운 보간)
                    sfr = 0.5 - 0.5 * math.cos(math.pi * (n + 1) / 180)
                    w.set_targets(np.concatenate([q0[:7] + sfr * (runner.carry_q - q0[:7]), fingers()]))
                    sc.step(0.0, 0.0, 0.0)
                for n in range(60):
                    w.set_targets(np.concatenate([runner.carry_q, fingers()]))
                    sc.step(0.0, 0.0, 0.0)
                runner.carrying = k
                row["held_carry"] = runner.held_now(loose=True)
                p_tcp, _ = w.hand_tcp()
                row["dist_carry_mm"] = round(1000 * float(np.linalg.norm(w.cube_pose()[0] - p_tcp)), 1)
                runner.carrying = None
                for qa, steps in ((np.array(pp.READY_ARM), 120), (w.stow9[:7], 150)):  # 열고 접기
                    qs, _ = w.joint_state()
                    for n in range(steps):
                        sfr = 0.5 - 0.5 * math.cos(math.pi * (n + 1) / steps)
                        w.set_targets(np.concatenate([qs[:7] + sfr * (qa - qs[:7]), [pp.FINGER_OPEN] * 2]))
                        sc.step(0.0, 0.0, 0.0)
            else:
                runner.arm.request_stow(sm.get_simulation_time())
                t_end = sm.get_simulation_time() + 15.0
                while runner.arm.state != "STOWED" and sm.get_simulation_time() < t_end:
                    t = sm.get_simulation_time()
                    runner.arm.pre_step(t)
                    sc.step(0.0, 0.0, 0.0)
                    runner.arm.post_step(sm.get_simulation_time())
            runner.arm.active = False
            runner.arm.fsm.reset()
            w.set_gains("usd")
            w.snap(w.stow9)
            runner.targets = w.stow9.copy()
            rows.append(row)
            print(f"[probe] grip {v} {j}: {row}", flush=True)
        took = [r for r in rows if r["takeover"]]
        res[v] = {"trials": len(rows), "takeover": len(took), "held_rest": sum(bool(r.get("held_rest")) for r in took),
                  "held_carry": sum(bool(r.get("held_carry")) for r in took), "rows": rows}
        print(f"[probe] grip {v} 요약 {json.dumps({k2: v2 for k2, v2 in res[v].items() if k2 != 'rows'}, ensure_ascii=False)}", flush=True)
    return res


def status(runner, arm, note):
    w = runner.w
    return {"seq": arm.seq, "state": runner.state, "held": runner.held, "carrying": runner.carrying, "op": runner.fsm.op,
            "step": runner.step_kind(), "result": runner.last, "cubes": np.round(w.cube_positions(), 4).tolist(),
            "t": runner.sc.SimulationManager.get_simulation_time(), "note": note,
            **({"basket": runner.basket_status()} if runner.ledger is not None else {})}


def run_ros(args, cfg, runner):
    """manual_control 과 같은 ROS 연동 루프 (키보드 우선, /isaac/cmd_vel, /isaac/teleport, 실시간 맞춤) 에 정거장 명령을 더한다."""
    w, sc = runner.w, runner.sc
    ros = sc.ros
    teleport(runner, args.start)
    reset_cubes(w, cfg, np.random.default_rng(args.seed))
    settle(runner, 60)
    warmup_cameras(runner)
    sc.arm_report()
    teleop = sb.KeyboardTeleop(args, help_text=__doc__)
    if not args.headless:
        teleop.overview_window = sc.setup_overview()
    arm = ps.ArmRos(ros)
    rec = (sb.TourRecorder(sc, args.live, live=True) if args.live  # 웹 실시간 화면 (goal_web live_jpg)
           else sb.TourRecorder(sc, args.record) if args.record else None)
    note, hud_t, dt = "", 0.0, sb.DT
    sm = sc.SimulationManager
    x0, y0, th0 = sc.base_pose()
    print(f"[deliver_scene] ready map={args.map} spawn=({x0:.2f}, {y0:.2f}, {math.degrees(th0):.0f}deg) root=({sc.sx:.2f}, {sc.sy:.2f}) "
          f"cubes={len(w.cube_views)} detect={runner.perc is not None}", flush=True)
    next_wall = time.perf_counter()
    try:
        while sc.app.is_running():
            t = sm.get_simulation_time()
            new = arm.poll()
            if new is not None:
                seq, name, rest = new
                if name == "pick" and len(rest) == 2:
                    note = runner.start_pick(t, rest[0], int(rest[1]))
                elif name == "place" and len(rest) == 1:
                    note = runner.start_place(t, rest[0])
                elif name == "stow":
                    note = runner.start_stow(t)
                elif name in ("load", "unload") and len(rest) in (1, 2):
                    fn = runner.start_load if name == "load" else runner.start_unload
                    note = fn(t, rest[0], int(rest[1]) if len(rest) == 2 else None)
                elif name == "reset" and not runner.busy and runner.state == "STOWED":
                    reset_cubes(w, cfg, np.random.default_rng(int(rest[0]) if rest else args.seed))
                    if runner.ledger is not None:
                        runner.ledger.reset()
                    note = "큐브 다시 놓음"
                else:
                    note = f"명령 무시: {name} {rest} (상태 {runner.state})"
                note = f"{name} (seq {seq}): {note}"
                print(f"[arm] {note}", flush=True)
            tp = ros.teleport_request() if ros is not None else None
            if tp is not None:
                if runner.busy or runner.state != "STOWED":
                    print(f"[arm] 상태 {runner.state} 라 teleport 무시", flush=True)
                else:
                    move_load(runner, (tp[0], tp[1], math.degrees(tp[2])), settle_steps=0)  # 바구니 큐브도 같이 옮긴다
                    print(f"[ros2] teleport → ({tp[0]:+.2f}, {tp[1]:+.2f}, {math.degrees(tp[2]):+.1f}deg)", flush=True)
            if teleop.reset_requested:
                teleop.reset_requested = False
            cmd, src = teleop.command(), "key"
            if not any(cmd) and "SPACE" not in teleop.pressed:
                ros_cmd = ros.command() if ros is not None else None
                cmd, src = (ros_cmd, "ros") if ros_cmd is not None else ((0.0, 0.0, 0.0), "-")
            cmd, who = step_once(runner, cmd, rec)
            arm.publish(status(runner, arm, note))
            if teleop.follow:
                sc.follow_camera()
            hud_t += dt
            if hud_t >= 0.5:
                hud_t = 0.0
                x, y, th = sc.base_pose()
                print(f"[hud] pose=({x:+.2f}, {y:+.2f}, {math.degrees(th):+6.1f}deg) cmd=({cmd[0]:+.2f}, {cmd[1]:+.2f}, {cmd[2]:+.2f}) "
                      f"src={src if who == 'ext' else 'station'} state={runner.state} step={runner.step_kind()} held={runner.held}", flush=True)
            next_wall += dt
            delay = next_wall - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                next_wall = time.perf_counter()
    finally:
        if rec is not None:
            rec.close()


def main():
    parser = argparse.ArgumentParser(description="방 사이 물건 운반 장면 앱")
    sb.add_scene_args(parser)
    parser.add_argument("--mode", choices=("ros", "test", "probe"), default="ros")
    parser.add_argument("--scenario", default=os.path.join(HERE, "config", "deliver_pharmacy.yaml"))
    parser.add_argument("--no-detect", action="store_true", help="정답 TF 로 집는다 (진단용, 마스트 카메라 끔)")
    parser.add_argument("--probe", default="fk,carry,detect,rest,hold", help="probe. 쉼표로 고른다")
    parser.add_argument("--frames", type=int, default=30, help="probe detect. 자리마다 검출 프레임")
    parser.add_argument("--detect-trials", type=int, default=64, help="probe detect. 슬롯마다 자리 수")
    parser.add_argument("--hold-trials", type=int, default=20)
    parser.add_argument("--hold-first", type=int, default=0, help="probe hold. 시행 번호 시작 (큐브 자리 seed = 500 + 번호)")
    parser.add_argument("--grip-variants", default="zero,freeze,minus1,soft,dither", help="probe grip. 쥐기 방식")
    parser.add_argument("--grip-trials", type=int, default=5, help="probe grip. 방식마다 시행 수")
    parser.add_argument("--rest-s", type=float, default=10.0, help="probe basket_rest. 칸 안 정지 시간 [sim s]")
    parser.add_argument("--tours", type=int, default=10, help="test (바구니). 투어 수 (투어마다 3개 싣고 내려놓음)")
    parser.add_argument("--real-tours", type=int, default=2, help="test (바구니). 처음 이만큼은 실제로 도킹")
    parser.add_argument("--interlock-tours", type=int, default=1, help="test (바구니). 처음 이만큼은 정거장 일 중에 바깥 명령을 넣는다")
    parser.add_argument("--load-only", action="store_true", help="test (바구니). 집기 → 싣기만 (탐침 E 싣기 정밀도)")
    parser.add_argument("--drive-trials", type=int, default=10, help="probe basket_drive. 3개 실은 채 주행 시험 횟수")
    parser.add_argument("--drive-v", type=float, default=0.83, help="probe basket_drive. 앞뒤·즉시 정지의 직진 상한 [m/s] (12-09 주행 단계 확인 V3, 기본 L0)")
    parser.add_argument("--drive-wz", type=float, default=0.7, help="probe basket_drive. ±90° 회전 상한 [rad/s] (기본은 중재기 주행 상한 0.7)")
    parser.add_argument("--force-grip-fail", type=int, default=0, help="test. 처음 이만큼 쥐기 확인을 실패로 (다시 하기 경로 시험)")
    parser.add_argument("--cycles", type=int, default=30, help="test. 시행 수 (슬롯·입원실을 차례로)")
    parser.add_argument("--real-docks", type=int, default=6, help="test. 처음 이만큼은 실제로 도킹 (나머지는 도킹 자세로 바로)")
    parser.add_argument("--interlock-cycles", type=int, default=3, help="test. 처음 이만큼은 정거장 일 중에 바깥 명령을 넣는다 (인터록)")
    parser.add_argument("--soak", type=float, default=240.0, help="test. 첫 시행의 쥐고 있기 주행 [sim s]")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=os.path.expanduser("~/Jazzy/Isaac/logs/deliver/run"))
    parser.add_argument("--record", default=None, help="TourRecorder (위 + 3인칭) JPEG 폴더")
    parser.add_argument("--live", default=None, help="ros 모드. 웹 실시간 화면 폴더 (TourRecorder live, <폴더>/live.jpg 한 장을 덮어씀, --record 보다 먼저)")
    parser.add_argument("--mast", default=None, help="12-05 검증: 마스트 카메라 2대 녹화 폴더 (집기·놓기 중, 원자료 + 마스크, yolo_capture.MastRecorder, 시나리오 mast_record)")
    parser.add_argument("--capture", default=None, help="YOLO 원자료 촬영 폴더 (태그 없는 시나리오만, 정답 TF 집기). test 모드는 A 실전 분포")
    parser.add_argument("--capture-bbox", action="store_true", help="촬영 smoke. bounding_box_2d_tight_fast 를 붙여 마스크 상자와 교차 확인")
    parser.add_argument("--capture-set", default=None, help="촬영 세트 이름 (원자료 하위 폴더·파일 이름 앞). 기본 probe B, test A. 물건 사진은 M")
    parser.add_argument("--dr-scenes", type=int, default=50, help="probe yolo_dr. B 무작위 장면 수")
    parser.add_argument("--dr-k", type=int, default=8, help="probe yolo_dr. 장면을 바꾼 뒤 찍기 전 프레임 수 (smoke 의 가라앉음 k)")
    parser.add_argument("--dr-scan", action="store_true", help="probe yolo_dr. 장면마다 가라앉음 k 를 잰다 (smoke)")
    parser.add_argument("--dr-kmax", type=int, default=16, help="probe yolo_dr. 가라앉음 k 상한")
    parser.add_argument("--dr-warmup", type=int, default=64, help="probe yolo_dr. 정거장 묶음 첫 장면 (안 찍음) 에서 데우는 프레임 수")
    parser.add_argument("--dr-scan-dump", type=int, default=0, help="probe yolo_dr --dr-scan. 처음 N 장면의 바꾼 뒤 프레임·차 영상 저장 (진단)")
    parser.add_argument("--dr-arm-library", default=None, help="probe yolo_dr. 팔 관절 기록 (A 원자료 raw 폴더, 기본 <capture>/A/raw)")
    args, _ = parser.parse_known_args()
    args.map = "hospital_site"
    args.out = os.path.expanduser(args.out)
    cfg = load_cfg(args.scenario)
    tags = bool((cfg.get("appearance") or {}).get("tag", True))
    if args.capture and tags:
        raise SystemExit("--capture 는 태그 없는 시나리오 (appearance.tag: false, 예 config/deliver_basket_yolo.yaml) 에서만 쓴다")
    use_yolo = not tags and bool(cfg["perception"].get("yolo")) and not args.no_detect and not args.capture  # 마커 없는 집기 (12-14)
    app = sb.create_app(args)
    world = DeliverWorld(cfg, cameras=(tags and not args.no_detect) or use_yolo or bool(args.capture) or bool(args.mast))
    world.arm_base_friction, world.base_for_arm = 0.1, "lab"  # pick_scene v3 (검증한 베이스)
    root = pg.stop_pose_for(cfg["_tables"][cfg["root"]], cfg["dock"]["gap"], 0.0)
    args.start = list(cfg["spawn"])
    args.spawn = [root[0], root[1], 0.0]  # 관절 뿌리
    scene = sb.Scene(app, args, dt=sb.DT, before_play=world.before_play, extra_ros=ps.ARM_ROS if args.mode == "ros" else None)
    world.attach(scene)
    if args.capture:  # 정답 TF 로 검출을 대신하고 배포 때 카메라가 켜진 구간에서 찍는다
        perc = yc.CapturePerception(world, cfg, os.path.expanduser(args.capture),
                                    set_name=args.capture_set or ("B" if args.mode == "probe" else "A"),
                                    bbox_check=args.capture_bbox)
    elif use_yolo:  # 태그 없는 큐브를 YOLO 윗면 꼭짓점으로 (pick/yolo_detect)
        perc = ps.YoloPerception(world, yolo_detector(cfg))
    elif args.no_detect or not tags:  # 태그가 없고 perception.yolo 도 없으면 정답 TF
        perc = None
    else:
        perc = ps.Perception(world, pdet.load_marker_detect(cfg["perception"]["marker_detect"]))
    runner = StationRunner(world, cfg, perc, world.use_policy(pp.MLPPolicy(cfg["policy"]["npz"], cfg["policy"].get("gripper_hysteresis"),
                                                                           cfg["policy"].get("arm_acc_limit")), cfg["policy"].get("finger_force")),
                           seed=args.seed)
    if args.capture:
        perc.arm = runner.arm  # DETECT (접은 자세) 와 정책 중을 가른다
    if args.mast:  # Perception 과 별개의 render product (force_new). 집기·놓기 중에만 켠다
        runner.mrec = yc.MastRecorder(world, cfg, os.path.expanduser(args.mast))
    try:
        runner.force_grip_fail = args.force_grip_fail
        if args.mode == "test":
            (run_tour_test if world.layout is not None else run_test)(args, cfg, runner)
        elif args.mode == "probe":
            run_probe(args, cfg, runner)
        else:
            run_ros(args, cfg, runner)
    finally:
        if args.capture:
            perc.close()  # 쓰기 스레드를 기다리고 capture_summary.json (판정 점검 값)
        if runner.mrec is not None:
            runner.mrec.close()  # 쓰기 스레드를 기다리고 mast_summary.json
        scene.close()


if __name__ == "__main__":
    main()
