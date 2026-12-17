# 장애물 라벨링용 사진 촬영 Kit 앱: 빈 공간 또는 병원 1층 실내에 장애물 (병원 소품·사람) 을 놓고 로봇 앞 카메라 시점으로 찍어 사진과 정답지를 남긴다
"""실행: ~/Jazzy/Isaac/IsaacSim_6.1.0/python.sh obstacle_capture.py --mode empty|hospital --n 3000 \\
        --out ~/Jazzy/Isaac/data/obstacles/obstacle_v1 --headless [--seed 0] [--start 0] [--max-minutes 90]

2026-11-29 무인 런 ② (계획 D5–D8). 사진 (images/) 은 애들이 손으로 라벨링하고, 자동 정답 (answer_key/) 은 채점용으로 따로 둔다.
- 장애물 풀. 클래스·자산마다 사본 (copies) 을 숨겨 두고, 장면마다 클래스를 고르게 뽑아 1–6개를 놓는다. 자산은 site_interior 와
  같게 놓는다 (단위 배율, 바닥 투영 가운데·밑면을 원점에). Y-up 자산 (사람) 은 x 축으로 90° 돌린다.
- 병원 모드. 실내 층의 기존 소품 중 interior_kinds 에 있는 것에도 같은 라벨을 단다. 실내 층의 모든 것 (소품·벽·칸막이·탁자) 의
  바닥 투영을 막힌 곳으로 쓰고, 영역은 방 (rooms.json) + 열린 곳 (extra_regions) 이다. 조명은 실내 조명 세기를 장마다 바꾼다.
- 빈 공간 모드. 바닥 판 (무작위 색·텍스처) + 돔 (HDRI) + 해. HDRI·텍스처는 switch_every 장마다, 나머지는 장마다 바꾼다.
- 장면을 바꾼 뒤 rep.orchestrator.step(rt_subframes=settle_frames) 로 렌더한 영상을 쓴다 (타임라인을 돌리지 않는다). 라벨 장애물이 min_px_keep 이상 보이지 않거나 빈 영상이면 다시 뽑는다.

출력 <out>/<mode>/: images/<id>.jpg, answer_key/{labels/<id>.txt (YOLO), masks/<id>.png (물체 번호 + 1), raw/<id>.json},
stats.json. <out>/ 에 classes.txt, LABELING_GUIDE.txt.
"""
import argparse
import json
import math
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
PARK_Z = -100.0  # [m] 쓰지 않는 장애물 자리 (바닥 아래라 카메라에 안 보임)
sys.path[:0] = [os.path.join(HERE, "obstacles"), HERE]
import obstacle_sampler as osm  # noqa: E402


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(HERE, "config", "obstacle_capture.yaml"))
    ap.add_argument("--mode", choices=("empty", "hospital"), required=True)
    ap.add_argument("--n", type=int, required=True, help="남길 사진 수")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--start", type=int, default=0, help="사진 번호 시작 (이어 찍기)")
    ap.add_argument("--max-minutes", type=float, default=0.0, help="0 보다 크면 이 시간이 지나면 멈춘다")
    ap.add_argument("--settle", type=int, default=None, help="설정 settle_frames 대신")
    ap.add_argument("--render-mode", default=None, help="예: RaytracedLighting, PathTracing (기본은 Kit 기본값)")
    ap.add_argument("--headless", action="store_true")
    return ap.parse_args()


def expand(p):
    return os.path.expanduser(p)


def texture_list(tx):
    inc, exc = re.compile(tx["include"]), re.compile(tx["exclude"])
    out = []
    for dp, _, fs in os.walk(expand(tx["root"])):
        out += [os.path.join(dp, f) for f in fs if f.lower().endswith((".png", ".jpg", ".jpeg")) and inc.search(f) and not exc.search(f)]
    return sorted(out)


class Writer:
    """사진·정답지를 쓰는 스레드 4개 (cv2 가 GIL 을 푼다)."""

    def __init__(self, root, quality):
        self.root, self.q = root, int(quality)
        for d in ("images", "answer_key/labels", "answer_key/masks", "answer_key/raw"):
            os.makedirs(os.path.join(root, d), exist_ok=True)
        self.pool, self.jobs = ThreadPoolExecutor(max_workers=4), []

    def write(self, iid, rgb, mask, lines, raw):
        import cv2

        def job():
            cv2.imwrite(os.path.join(self.root, "images", f"{iid}.jpg"), np.ascontiguousarray(rgb[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, self.q])
            cv2.imwrite(os.path.join(self.root, "answer_key", "masks", f"{iid}.png"), mask)
            with open(os.path.join(self.root, "answer_key", "labels", f"{iid}.txt"), "w") as f:
                f.write("".join(line + "\n" for line in lines))
            with open(os.path.join(self.root, "answer_key", "raw", f"{iid}.json"), "w") as f:
                json.dump(raw, f, ensure_ascii=False)

        self.jobs = [j for j in self.jobs if not j.done()] + [self.pool.submit(job)]

    def close(self):
        for j in self.jobs:
            j.result()
        self.pool.shutdown(wait=True)


def main():
    args = parse()
    cfg = yaml.safe_load(open(args.config))
    W, H = int(cfg["image"]["width"]), int(cfg["image"]["height"])
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": args.headless, "width": W, "height": H})
    import carb
    import isaacsim.core.experimental.utils.stage as stage_utils
    import omni.replicator.core as rep
    import omni.usd
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdSemantics, UsdShade, UsdSkel

    if args.render_mode:
        carb.settings.get_settings().set("/rtx/rendermode", args.render_mode)
    rng = np.random.default_rng(args.seed)
    sc, camc = cfg["scene"], cfg["camera"]
    settle = int(args.settle if args.settle is not None else sc["settle_frames"])
    out_root = expand(args.out)
    root = os.path.join(out_root, args.mode)
    os.makedirs(root, exist_ok=True)
    with open(os.path.join(out_root, "classes.txt"), "w") as f:
        f.write("".join(c + "\n" for c in osm.CLASSES))
    with open(os.path.join(out_root, "LABELING_GUIDE.txt"), "w") as f:
        f.write(osm.guide_text(sc["min_px_label"]))

    stage_utils.create_new_stage()
    stage_utils.set_stage_up_axis("Z")
    stage_utils.set_stage_units(meters_per_unit=1.0)
    stage = omni.usd.get_context().get_stage()
    UsdGeom.Xform.Define(stage, "/World")

    def label(prim, cls):
        """class 라벨을 달고 하위 트리의 instanceable 을 모두 푼다. instanceable 메시는 프로토타입 안에 있어 부모 라벨을 받지 못하고
        instance seg 에서 UNLABELLED 가 된다 (smoke 11-29: 기존 실내 소품, 그다음 새 장애물까지)."""
        for _ in range(8):
            inst = [q for q in Usd.PrimRange(prim) if q.IsInstanceable()]
            if not inst:
                break
            for q in inst:
                q.SetInstanceable(False)
        n = 0
        for q in Usd.PrimRange(prim):  # 뿌리와 형상 (Gprim) 마다 직접 단다 (상속에 기대지 않음)
            if q == prim or q.IsA(UsdGeom.Gprim):
                UsdSemantics.LabelsAPI.Apply(q, "class").CreateLabelsAttr().Set([cls])
                n += 1
        return n

    def preview_material(path):
        mat = UsdShade.Material.Define(stage, path)
        pbr = UsdShade.Shader.Define(stage, f"{path}/PBR")
        pbr.CreateIdAttr("UsdPreviewSurface")
        rough = pbr.CreateInput("roughness", Sdf.ValueTypeNames.Float)
        col = pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
        tex = UsdShade.Shader.Define(stage, f"{path}/Tex")
        tex.CreateIdAttr("UsdUVTexture")
        tfile = tex.CreateInput("file", Sdf.ValueTypeNames.Asset)
        for w in ("wrapS", "wrapT"):
            tex.CreateInput(w, Sdf.ValueTypeNames.Token).Set("repeat")
        stv = UsdShade.Shader.Define(stage, f"{path}/St")
        stv.CreateIdAttr("UsdPrimvarReader_float2")
        stv.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(stv.ConnectableAPI(), "result")
        scale = tex.CreateInput("scale", Sdf.ValueTypeNames.Float4)
        mat.CreateSurfaceOutput().ConnectToSource(pbr.ConnectableAPI(), "surface")
        return {"mat": mat, "col": col, "rough": rough, "tex": tex, "file": tfile, "scale": scale}

    bbc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    # ---- 장애물 풀
    pool = []  # {root, cls, r, xf, t, rz}
    aroot = expand(cfg["assets_root"])
    for cls in osm.CLASSES:
        for vi, rel in enumerate(cfg["props"].get(cls, [])):
            f = os.path.join(aroot, rel)
            if not os.path.exists(f):
                print(f"[obs] 자산 없음, 건너뜀: {rel}", flush=True)
                continue
            ast = Usd.Stage.Open(f)
            s = UsdGeom.GetStageMetersPerUnit(ast)
            y_up = UsdGeom.GetStageUpAxis(ast) == "Y"
            r3 = bbc.ComputeWorldBound(ast.GetDefaultPrim()).ComputeAlignedRange()
            lo, hi = np.array(r3.GetMin()) * s, np.array(r3.GetMax()) * s
            if cls == "person":  # 사람 (skinned) 은 경계 상자 아래끝이 발보다 12–15 cm 낮다 → 메시 점의 아래끝으로 바닥을 맞춘다 (smoke 11-29)
                ax = 1 if y_up else 2
                low = []
                for q in ast.Traverse():
                    if q.IsA(UsdGeom.Mesh):
                        pts = UsdGeom.Mesh(q).GetPointsAttr().Get()
                        if pts:
                            m = UsdGeom.Xformable(q).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                            low.append(min(m.Transform(v)[ax] for v in pts[::7]))
                if low:
                    lo[ax] = min(low) * s
            if y_up:  # x 축 +90°: (x, y, z) → (x, −z, y)
                lo, hi = np.array([lo[0], -hi[2], lo[1]]), np.array([hi[0], -lo[2], hi[1]])
            size = hi - lo
            c = (lo + hi) / 2.0
            radius = 0.5 * math.hypot(size[0], size[1])
            for k in range(int(cfg["copies"])):
                xf = UsdGeom.Xform.Define(stage, f"/World/Obs/{cls}_{vi}_{k}")
                t = xf.AddTranslateOp(precision=UsdGeom.XformOp.PrecisionDouble)
                rz = xf.AddRotateZOp()
                a = UsdGeom.Xform.Define(stage, xf.GetPath().AppendChild("asset"))
                a.AddTranslateOp(precision=UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(-c[0], -c[1], -lo[2]))
                if y_up:
                    a.AddRotateXOp().Set(90.0)
                a.AddScaleOp().Set(Gf.Vec3f(s, s, s))
                a.GetPrim().GetReferences().AddReference(f)
                n_lab = label(xf.GetPrim(), cls)  # 참조가 붙은 뒤에 불러야 자산 안의 instanceable 까지 푼다
                if k == 0:
                    print(f"[obs] 풀 {cls} {os.path.basename(rel)}: 라벨 prim {n_lab}", flush=True)
                t.Set(Gf.Vec3d(0.0, 0.0, PARK_Z))  # 숨기지 않고 바닥 아래에 둔다 (숨긴 채 처음 렌더한 prim 은 라벨이 안 잡혔다, smoke 11-29)
                pool.append({"root": str(xf.GetPath()), "cls": cls, "r": float(radius), "xf": xf, "t": t, "rz": rz,
                             "size": [round(float(v), 3) for v in size], "asset": rel})
    # 사람 자세. 기본 T자 대신 make_person_pose.py 의 정지 자세를 사본마다 번갈아 골격에 묶는다 (Reallusion 골격)
    pc, n_bound, poses = cfg.get("person_pose") or {}, 0, {}
    for p in [p for p in pool if p["cls"] == "person"] if pc else []:
        name = os.path.splitext(os.path.basename(p["asset"]))[0]
        k = int(p["root"].rsplit("_", 1)[1])
        variant = pc["variants"][k % len(pc["variants"])]
        f = os.path.join(aroot, pc["dir"], f"{name}_{variant}.usda")
        if not os.path.exists(f):
            print(f"[obs] 자세 없음, T자 그대로: {f}", flush=True)
            continue
        if f not in poses:
            pp_ = stage.DefinePrim(f"/World/Poses/p{len(poses)}")
            pp_.GetReferences().AddReference(f)
            poses[f] = pp_.GetPath()
        for q in Usd.PrimRange(stage.GetPrimAtPath(p["root"])):
            if q.IsA(UsdSkel.Skeleton):
                UsdSkel.BindingAPI.Apply(q).CreateAnimationSourceRel().SetTargets([poses[f]])
                n_bound += 1
        p["pose"] = variant
    print(f"[obs] 사람 자세 {len(poses)}개, 골격 {n_bound}개에 묶음", flush=True)
    by_cls = {}
    for p in pool:
        by_cls.setdefault(p["cls"], []).append(p)
    print(f"[obs] 장애물 풀 {len(pool)} (클래스 {sorted(by_cls)})", flush=True)

    # ---- 장면
    regions, occupied, lights = [], [], []
    if args.mode == "hospital":
        hc = cfg["hospital"]
        stage_utils.add_reference_to_stage(usd_path=expand(hc["usd"]), path="/World/Map")
        for _ in range(5):
            app.update()
        rooms = json.load(open(expand(hc["rooms_json"])))
        rects = [(r["name"], r["rect"]) for r in rooms["rooms"]] + list(hc["extra_regions"].items())
        regions = [(n, osm.shrink(tuple(r), hc["wall_margin"])) for n, r in rects]
        regions = [(n, r) for n, r in regions if r is not None]
        interior = stage.GetPrimAtPath(hc["interior"])
        if not interior.IsValid():
            raise SystemExit(f"실내 층이 없다: {hc['interior']}")
        kinds = cfg["interior_kinds"]
        existing = {}
        for grp in interior.GetChildren():
            if grp.GetName() in ("Looks", "Lights"):
                continue
            for p in grp.GetChildren():
                rng3 = bbc.ComputeWorldBound(p).ComputeAlignedRange()
                if rng3.IsEmpty():
                    continue
                lo, hi = rng3.GetMin(), rng3.GetMax()
                if hi[2] < 0.05 or lo[2] > 2.2:  # 바닥 판·천장 조명판은 길을 막지 않는다
                    continue
                occupied.append((lo[0], hi[0], lo[1], hi[1]))
                kind = re.sub(r"_\d+$", "", p.GetName())
                if grp.GetName() == "Props" and kind in kinds:
                    label(p, kinds[kind])
                    existing[str(p.GetPath())] = kinds[kind]
        for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/Map")):
            if prim.HasAPI(UsdLux.LightAPI) and str(prim.GetPath()).startswith(hc["interior"]):
                L = UsdLux.LightAPI(prim)
                lights.append((L, float(L.GetIntensityAttr().Get() or 0.0)))
        print(f"[obs] 병원: 영역 {len(regions)}, 막힌 곳 {len(occupied)}, 기존 라벨 소품 {len(existing)}, 실내 조명 {len(lights)}", flush=True)
    else:
        ec = cfg["empty"]
        existing = {}
        regions = [("빈 공간", tuple(ec["region"]))]
        h = float(ec["floor_half"])
        floor = UsdGeom.Mesh.Define(stage, "/World/Floor")
        floor.CreatePointsAttr([(-h, -h, 0), (h, -h, 0), (h, h, 0), (-h, h, 0)])
        floor.CreateFaceVertexCountsAttr([4])
        floor.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        floor.CreateNormalsAttr([(0, 0, 1)] * 4)
        floor.CreateExtentAttr([(-h, -h, 0), (h, h, 0)])
        st = UsdGeom.PrimvarsAPI(floor).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.varying)
        st.Set([(0, 0), (h, 0), (h, h), (0, h)])  # 1 m 마다 텍스처 한 번
        fm_col = preview_material("/World/Looks/FloorColor")
        fm_tex = preview_material("/World/Looks/FloorTex")
        fm_tex["col"].ConnectToSource(fm_tex["tex"].ConnectableAPI(), "rgb")
        dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
        dome.CreateTextureFormatAttr("latlong")
        dome_rot = UsdGeom.Xformable(dome).AddRotateZOp()
        sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
        sun.CreateAngleAttr(0.5)
        sun_rot = UsdGeom.Xformable(sun).AddRotateXYZOp()
        hdris = [expand(p) for p in ec["hdris"] if os.path.exists(expand(p))]
        textures = texture_list(cfg["textures"])
        print(f"[obs] 빈 공간: HDRI {len(hdris)}, 바닥 텍스처 {len(textures)}", flush=True)

    roots = {p["root"]: p["cls"] for p in pool} | existing
    # ---- 카메라
    cam = UsdGeom.Camera.Define(stage, "/World/ObsCam")
    cam.CreateFocalLengthAttr(osm.focal_for_hfov(cfg["image"]["hfov_deg"], 20.0))
    cam.CreateHorizontalApertureAttr(20.0)
    cam.CreateVerticalApertureAttr(20.0 * H / W)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 200.0))
    cxf = UsdGeom.Xformable(cam)
    cam_t = cxf.AddTranslateOp(precision=UsdGeom.XformOp.PrecisionDouble)
    cam_q = cxf.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble)
    rep.orchestrator.set_capture_on_play(False)  # 타임라인 없이 orchestrator.step 으로 렌더한다 (Replicator 예제와 같음)
    rp = rep.create.render_product("/World/ObsCam", (W, H))
    ann_rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    ann_seg = rep.AnnotatorRegistry.get_annotator("instance_segmentation_fast")
    ann_rgb.attach([rp])
    ann_seg.attach([rp])
    for _ in range(3):
        rep.orchestrator.step(rt_subframes=4, delta_time=0.0, pause_timeline=False)
    n_debug = 3
    n_debug_paths = int(os.environ.get("OBS_DEBUG_PATHS", "0"))

    writer = Writer(root, cfg["image"]["jpeg_quality"])
    stats = {"kept": 0, "tries": 0, "no_layout": 0, "no_camera": 0, "not_visible": 0, "blank": 0, "stale": 0,
             "instances": {c: 0 for c in osm.CLASSES}, "existing_instances": 0, "objects_per_image": [], "seconds": 0.0}
    t0, prev_sum, shown = time.time(), None, []
    hdri_i = tex_i = None
    i = 0
    while stats["kept"] < args.n:
        if args.max_minutes > 0 and time.time() - t0 > 60.0 * args.max_minutes:
            print("[obs] 시간 상한, 멈춘다", flush=True)
            break
        iid = f"{args.mode[0]}{args.start + stats['kept']:05d}"
        got = None
        for _ in range(int(sc["max_tries"])):
            stats["tries"] += 1
            name, region = regions[int(rng.integers(len(regions)))]
            n_obs = int(rng.integers(sc["n_obstacles"][0], sc["n_obstacles"][1] + 1))
            classes = [list(by_cls)[int(j)] for j in rng.integers(len(by_cls), size=n_obs)]
            picks, used = [], set()
            for c in classes:
                free = [p for p in by_cls[c] if p["root"] not in used]
                if free:
                    p = free[int(rng.integers(len(free)))]
                    used.add(p["root"])
                    picks.append(p)
            radii = [p["r"] for p in picks]
            placed = osm.sample_layout(rng, region, radii, occupied, gap=sc["gap"])
            while placed is None and len(picks) > 1:  # 못 놓으면 하나씩 줄인다
                picks, radii = picks[:-1], radii[:-1]
                placed = osm.sample_layout(rng, region, radii, occupied, gap=sc["gap"])
            if placed is None:
                stats["no_layout"] += 1
                continue
            cam_pose = osm.sample_camera(rng, region, placed, radii, occupied, camc)
            if cam_pose is None:
                stats["no_camera"] += 1
                continue
            # 적용
            for p in shown:
                p["t"].Set(Gf.Vec3d(0.0, 0.0, PARK_Z))
            for p, (x, y, yaw) in zip(picks, placed):
                p["t"].Set(Gf.Vec3d(x, y, 0.0))
                p["rz"].Set(float(yaw))
            shown = picks
            (cx, cy, cz), cyaw, cpitch = cam_pose
            q = osm.quat_wxyz(osm.camera_rotation(cyaw, cpitch))
            cam_t.Set(Gf.Vec3d(cx, cy, cz))
            cam_q.Set(Gf.Quatd(float(q[0]), Gf.Vec3d(float(q[1]), float(q[2]), float(q[3]))))
            light = {}
            if args.mode == "hospital":
                g = float(rng.uniform(*cfg["hospital"]["light_scale"]))
                for L, base in lights:
                    L.GetIntensityAttr().Set(base * g * float(rng.uniform(0.9, 1.1)))
                light = {"scale": round(g, 3)}
            else:
                ec = cfg["empty"]
                k = stats["kept"] // int(ec["switch_every"])
                if hdris and hdri_i != k % len(hdris):
                    hdri_i = k % len(hdris)
                    dome.CreateTextureFileAttr().Set(Sdf.AssetPath(hdris[hdri_i]))
                dome.CreateIntensityAttr().Set(float(rng.uniform(*ec["dome_intensity"])))
                dome_rot.Set(float(rng.uniform(0.0, 360.0)))
                sun.CreateIntensityAttr().Set(float(rng.uniform(*ec["sun_intensity"])))
                el = float(rng.uniform(*ec["sun_elevation_deg"]))
                sun_rot.Set(Gf.Vec3f(90.0 - el, 0.0, float(rng.uniform(0.0, 360.0))))
                use_tex = bool(textures) and rng.uniform() < ec["floor_texture_prob"]
                fm = fm_tex if use_tex else fm_col
                if use_tex and tex_i != (k * 7919) % len(textures):
                    tex_i = (k * 7919) % len(textures)
                    fm_tex["file"].Set(Sdf.AssetPath(textures[tex_i]))
                tint = rng.uniform(0.55, 1.0, 3) if use_tex else rng.uniform(0.15, 0.95, 3)
                (fm_tex["scale"] if use_tex else fm["col"]).Set(Gf.Vec4f(*map(float, tint), 1.0) if use_tex else Gf.Vec3f(*map(float, tint)))
                fm["rough"].Set(float(rng.uniform(0.3, 0.9)))
                UsdShade.MaterialBindingAPI.Apply(floor.GetPrim()).Bind(fm["mat"])
                light = {"hdri": os.path.basename(hdris[hdri_i]) if hdris else None, "floor_tex": os.path.basename(textures[tex_i]) if use_tex else None,
                         "floor_tint": [round(float(v), 3) for v in tint], "sun_el": round(el, 1)}
            rep.orchestrator.step(rt_subframes=settle, delta_time=0.0, pause_timeline=False)  # 렌더 + 경로 추적 subframe
            rgb = np.asarray(ann_rgb.get_data())
            sd = ann_seg.get_data()
            if n_debug > 0:
                n_debug -= 1
                info = (sd.get("info") or {}) if isinstance(sd, dict) else {}
                print(f"[obs] debug rgb {rgb.shape} {rgb.dtype} mean {float(rgb.mean()) if rgb.size else -1:.1f} std "
                      f"{float(rgb.std()) if rgb.size else -1:.1f} seg {type(sd).__name__} info {list(info)[:4]} ids {len(info.get('idToLabels') or {})}", flush=True)
            if rgb.ndim != 3 or rgb.shape[0] != H:
                stats["blank"] += 1
                continue
            rgb = rgb[..., :3]
            s_now = int(rgb[::8, ::8].astype(np.int64).sum())
            if prev_sum is not None and s_now == prev_sum:
                stats["stale"] += 1
                rep.orchestrator.step(rt_subframes=settle, delta_time=0.0, pause_timeline=False)
                rgb = np.asarray(ann_rgb.get_data())[..., :3]
                sd = ann_seg.get_data()
                s_now = int(rgb[::8, ::8].astype(np.int64).sum())
            if float(rgb.std()) < 2.0:
                stats["blank"] += 1
                continue
            seg = np.asarray(sd["data"]).reshape(H, W)
            id_to_path = (sd.get("info") or {}).get("idToLabels") or {}
            objs, mask = osm.instance_objects(seg, id_to_path, roots)
            if n_debug_paths > 0:  # 뿌리에 안 맞은 경로 (기존 소품 라벨이 빠지는지 진단)
                n_debug_paths -= 1
                um = sorted({str(v) for v in id_to_path.values() if osm.match_root(v, roots) is None})
                print(f"[obs] debug unmatched {len(um)}: {um[:12]}", flush=True)
                print(f"[obs] debug ids {[(k, str(v)[-60:]) for k, v in list(id_to_path.items())[:14]]} placed {[p['root'] for p in picks]}", flush=True)
            if not any(o["px"] >= sc["min_px_keep"] for o in objs):
                stats["not_visible"] += 1
                continue
            prev_sum = s_now
            got = (name, objs, mask, rgb, (cx, cy, cz, cyaw, cpitch), picks, placed, light)
            break
        if got is None:
            print(f"[obs] {iid}: {sc['max_tries']} 번 뽑아도 못 찍음, 다음으로", flush=True)
            i += 1
            if i > 3 * args.n:
                break
            continue
        name, objs, mask, rgb, campose, picks, placed, light = got
        keep = [o for o in objs if o["px"] >= sc["min_px_label"]]
        lines = [osm.yolo_line(o["cls"], o["box"], W, H) for o in keep]
        for o in keep:
            stats["instances"][o["cls"]] += 1
            stats["existing_instances"] += int(o["root"] in existing)
        stats["objects_per_image"].append(len(keep))
        raw = {"id": iid, "mode": args.mode, "region": name, "size": [W, H],
               "camera": {"pos": [round(v, 4) for v in campose[:3]], "yaw_deg": round(campose[3], 2), "pitch_down_deg": round(campose[4], 2),
                          "hfov_deg": cfg["image"]["hfov_deg"]},
               "placed": [{"root": p["root"], "cls": p["cls"], "asset": p["asset"], "xy_yaw": [round(v, 4) for v in pl]} for p, pl in zip(picks, placed)],
               "objects": objs, "light": light, "settle": settle}
        writer.write(iid, rgb, mask, lines, raw)
        stats["kept"] += 1
        if stats["kept"] % 50 == 0 or stats["kept"] == args.n:
            el = time.time() - t0
            print(f"[obs] {stats['kept']}/{args.n} ({el / stats['kept']:.2f} s/장, 시도 {stats['tries']}, 안 보임 {stats['not_visible']}, "
                  f"빈 {stats['blank']}, 묵은 {stats['stale']}) 인스턴스 {stats['instances']}", flush=True)
    writer.close()
    stats["seconds"] = round(time.time() - t0, 1)
    opi = stats.pop("objects_per_image")
    stats["objects_per_image_mean"] = round(float(np.mean(opi)), 3) if opi else 0.0
    stats.update({"mode": args.mode, "seed": args.seed, "start": args.start, "settle": settle,
                  "render_mode": carb.settings.get_settings().get("/rtx/rendermode")})
    with open(os.path.join(root, f"stats_{args.start:05d}.json"), "w") as f:
        json.dump(stats, f, indent=1, ensure_ascii=False)
    print("[obs] STATS " + json.dumps(stats, ensure_ascii=False), flush=True)
    app.close()


if __name__ == "__main__":
    main()
