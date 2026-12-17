# 변환한 건물 USD 에 땅·하늘·해를 더한 장면 USD 를 만든다 (1층 바닥을 z=0 에 두고 출입구가 땅과 평평하게 이어지게)
"""실행 (Isaac Sim python 의 pxr 만 쓴다. Kit·GPU 를 쓰지 않는다):
    CUDA_VISIBLE_DEVICES="" ~/Jazzy/Isaac/IsaacSim_6.1.0/python.sh make_site.py --config config/site/hospital_site.yaml
    (예전 평평한 땅 모드) ... make_site.py --building <건물.usda> --out <장면.usda> --floor-z 0.152 [--margin 100] [--sky <HDRI>]

--config 모드는 부지를 층으로 만든다 (sitegen/). root 는 subLayers 만 가진다 (강한 것부터 site/user.usda (사용자 편집, 덮어쓰지
않음), building_over.usdc (오목 면 다시 나눔·끈 prim), building_collision.usdc, interior.usda (설정에 interior 절이 있을 때,
1층 방 벽·바닥 색 판·소품·커튼·천장 조명, 옆에 rooms.json), props.usdc (나무·덤불·가로등·벤치·콜라이더),
terrain.usdc, road.usdc (차도·차선·연석+인도·광장), base.usda (건물 참조·내리기·하늘·해·재질)). 시험 경로·연석 선은 site/paths.npz.
건물 접면 탐침 (footprint.npz) 과 building_over 는 없을 때만 만든다 (--rebuild 로 다시).

건물은 --floor-z 만큼 내려 1층 바닥을 z=0 (로봇 베이스가 다니는 높이) 에 둔다. 땅은 건물 범위를 --margin 만큼 넓힌 판이고,
1층 바닥과 같은 높이면 두 면이 얼룩지므로 --ground-gap 만큼 아래에 둔다. 그러면 1층 출입구가 모두 땅과 평평하게 이어진다.
하늘 (DomeLight + HDRI) 과 해 (DistantLight) 는 장면 파일 안에 넣는다. Kit 은 조명이 하나도 없는 장면을 열면 기본 조명 리그를
켜고 장면 조명을 쓰지 않기 때문이다 (omni.kit.viewport.menubar.lighting 의 autoLightRig).
"""
import argparse
import os


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="부지 설정 YAML (층 모드)")
    ap.add_argument("--rebuild", action="store_true", help="층 모드에서 탐침·building_over 도 다시 만든다")
    ap.add_argument("--building", help="건물 USD (convert_asset.py 의 감싸개)")
    ap.add_argument("--out", help="만들 장면 USD")
    ap.add_argument("--floor-z", type=float, help="건물 1층 바닥 높이 (m). 이만큼 내려 z=0 에 둔다")
    ap.add_argument("--margin", type=float, default=100.0, help="건물 범위 밖으로 땅을 넓힐 거리 (m)")
    ap.add_argument("--ground-gap", type=float, default=0.02, help="땅을 1층 바닥보다 낮출 거리 (m)")
    ap.add_argument("--sky", default=None, help="하늘 HDRI (latlong). 없으면 무늬 없는 하늘빛")
    ap.add_argument("--sky-intensity", type=float, default=1000.0)
    ap.add_argument("--sun-intensity", type=float, default=2000.0)
    return ap.parse_args()


def asset_path(path, out_dir):
    """장면 파일 기준 상대 경로 (./ 나 ../ 로 시작해야 장면 파일 위치에 묶인다)."""
    rel = os.path.relpath(os.path.abspath(os.path.expanduser(path)), out_dir)
    return rel if rel.startswith("..") else "./" + rel


def build_site(cfg_path, rebuild=False):
    """--config 모드: 부지 층 파일을 모두 쓰고 site/site_report.json 을 남긴다."""
    import hashlib
    import json
    import sys
    import time

    import numpy as np
    import yaml

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "sitegen"))
    import site_footprint
    import site_retri
    import site_road
    import site_scatter
    import site_terrain
    import site_usd

    t0 = time.time()
    cfg = yaml.safe_load(open(cfg_path))
    ex = os.path.expanduser
    out, building = ex(cfg["out"]), ex(cfg["building"])
    sd = os.path.join(os.path.dirname(out), "site")
    os.makedirs(sd, exist_ok=True)
    over_paths = cfg["building_over"]["deactivate"]
    wrapper_excl = [p.replace("/World/Building/hospital", "/World/hospital", 1) for p in over_paths]
    rep = {"config": os.path.abspath(cfg_path)}

    fp = ex(cfg["terrain"]["footprint"])
    if rebuild or not os.path.exists(fp):
        arrays, frep, g = site_footprint.compute(building, cfg["floor_z"], wrapper_excl)
        site_footprint.save(os.path.dirname(fp), arrays, frep, g)
        rep["footprint"] = {k: v for k, v in frep.items() if k != "south_edge_y"}
    foot = np.load(fp)
    over = os.path.join(sd, "building_over.usdc")
    if rebuild or not os.path.exists(over):
        only = None if cfg["building_over"]["retriangulate"] == "all" else cfg["building_over"]["retriangulate"]
        rep["building_over"] = site_retri.run(building, over, only, over_paths, cfg["floor_z"],
                                              cfg["building_over"].get("doors", []))

    meshes, paths, rep["road"], loop = site_road.build(cfg, foot)
    site_usd.write_meshes(os.path.join(sd, "road.usdc"), "/World/Site/Road", meshes, {"road", "walk", "plaza"})
    np.savez(os.path.join(sd, "paths.npz"), **paths)
    Z, xs, ys, _ = site_terrain.heightfield(cfg, paths, foot)
    site_usd.write_meshes(os.path.join(sd, "terrain.usdc"), "/World/Site/Terrain", {"ground": site_terrain.mesh(Z, xs, ys)},
                          {"ground"})
    sl = site_terrain.slope_deg(Z, xs[1] - xs[0])
    rep["terrain"] = {"vertices": int(Z.size), "max_height": float(Z.max()), "max_slope_deg": float(sl.max())}
    sc = site_scatter.build(cfg, paths, foot, Z, xs, ys, loop)
    ac = cfg["assets"]
    root = ex(ac["root"])
    files = {}
    for kind in ("trees", "shrubs"):
        for name in cfg["scatter"][kind]["species"]:
            f = os.path.join(root, ac[kind], f"{name}.usd")
            if os.path.exists(f):
                files[name] = f
    if os.path.exists(os.path.join(root, ac["bench"])):
        files["bench"] = os.path.join(root, ac["bench"])
    rep["props"] = site_usd.write_props(os.path.join(sd, "props.usdc"), sc, files)
    mdl = {k: os.path.join(root, v[0]) for k, v in ac["materials"].items() if os.path.exists(os.path.join(root, v[0]))}
    rep["materials_mdl"] = sorted(mdl)
    site_usd.write_base(os.path.join(sd, "base.usda"), cfg, building, mdl, ac.get("texture_scale", {}))
    rep["building_collision_meshes"] = site_usd.write_building_collision(os.path.join(sd, "building_collision.usdc"), building)
    interior = []
    if cfg.get("interior"):  # 1층 방 (벽·소품·커튼·천장 조명, sitegen/site_interior.py)
        import site_interior

        interior = [os.path.join(sd, "interior.usda")]
        rep["interior"] = site_interior.build(cfg, interior[0])
    layers = [over, os.path.join(sd, "building_collision.usdc")] + interior + [
        os.path.join(sd, "props.usdc"), os.path.join(sd, "terrain.usdc"), os.path.join(sd, "road.usdc"), os.path.join(sd, "base.usda")]
    site_usd.write_root(out, layers)
    h = lambda a: hashlib.sha1(np.ascontiguousarray(a).tobytes()).hexdigest()[:12]  # noqa: E731
    rep["hash"] = {"road": h(meshes["road"]["points"]), "terrain": h(Z),
                   "trees": h(np.array([[t["x"], t["y"], t["z"]] for t in sc["trees"]])), "route": h(paths["route"])}
    rep["seconds"] = round(time.time() - t0, 1)
    rep["sizes_mb"] = {os.path.basename(p): round(os.path.getsize(p) / 1e6, 1) for p in layers}
    with open(os.path.join(sd, "site_report.json"), "w") as f:
        json.dump(rep, f, indent=1, ensure_ascii=False, default=str)
    print(json.dumps(rep, ensure_ascii=False, default=str))


def main():
    args = parse()
    if args.config:
        return build_site(args.config, args.rebuild)
    if not (args.building and args.out and args.floor_z is not None):
        raise SystemExit("--config 가 없으면 --building, --out, --floor-z 가 필요하다")
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

    out = os.path.abspath(os.path.expanduser(args.out))
    out_dir = os.path.dirname(out)
    building = os.path.abspath(os.path.expanduser(args.building))
    bstage = Usd.Stage.Open(building)  # 변수에 잡아 둔다. 바로 쓰고 버리면 범위 계산 전에 stage 가 풀려 prim 이 사라진다
    rng = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]) \
        .ComputeWorldBound(bstage.GetPseudoRoot()).ComputeAlignedRange()
    lo, hi = rng.GetMin(), rng.GetMax()

    if os.path.exists(out):
        os.remove(out)  # 장면은 인자대로 매번 새로 쓴다
    st = Usd.Stage.CreateNew(out)
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    world = UsdGeom.Xform.Define(st, "/World")
    st.SetDefaultPrim(world.GetPrim())

    bld = UsdGeom.Xform.Define(st, "/World/Building")
    bld.GetPrim().GetReferences().AddReference(asset_path(building, out_dir))
    bld.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -args.floor_z))

    m, z = args.margin, -args.ground_gap
    x0, x1, y0, y1 = lo[0] - m, hi[0] + m, lo[1] - m, hi[1] + m
    ground = UsdGeom.Mesh.Define(st, "/World/Ground")
    ground.CreatePointsAttr([Gf.Vec3f(x0, y0, z), Gf.Vec3f(x1, y0, z), Gf.Vec3f(x1, y1, z), Gf.Vec3f(x0, y1, z)])
    ground.CreateFaceVertexCountsAttr([4])
    ground.CreateFaceVertexIndicesAttr([0, 1, 2, 3])  # 위에서 보아 반시계 → 법선 +z
    ground.CreateNormalsAttr([Gf.Vec3f(0.0, 0.0, 1.0)] * 4)
    ground.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    ground.CreateExtentAttr([Gf.Vec3f(x0, y0, z), Gf.Vec3f(x1, y1, z)])
    UsdGeom.Scope.Define(st, "/World/Looks")
    mat = UsdShade.Material.Define(st, "/World/Looks/Ground")
    shader = UsdShade.Shader.Define(st, "/World/Looks/Ground/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.36, 0.36, 0.34))  # 회색 포장
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.9)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(ground.GetPrim()).Bind(mat)

    sky = UsdLux.DomeLight.Define(st, "/World/Sky")
    sky.CreateIntensityAttr(args.sky_intensity)
    if args.sky:
        sky.CreateTextureFileAttr(Sdf.AssetPath(asset_path(args.sky, out_dir)))
        sky.CreateTextureFormatAttr(UsdLux.Tokens.latlong)
    UsdGeom.XformCommonAPI(sky).SetRotate(Gf.Vec3f(270.0, 0.0, 0.0))  # Z-up 장면의 하늘 돔 (Isaac replicator 예제와 같은 값)
    sun = UsdLux.DistantLight.Define(st, "/World/Sun")
    sun.CreateIntensityAttr(args.sun_intensity)
    sun.CreateAngleAttr(0.53)  # 해의 시직경
    UsdGeom.XformCommonAPI(sun).SetRotate(Gf.Vec3f(35.0, 0.0, 30.0))  # 비스듬히 내리쬐어 그림자로 모양이 보이게
    st.GetRootLayer().Save()

    print(f"[site] {out}")
    print(f"[site] 건물 {asset_path(building, out_dir)} 를 z {-args.floor_z:+.3f} m 옮김 (1층 바닥 → z=0)")
    print(f"[site] 땅 x {x0:.1f}..{x1:.1f} y {y0:.1f}..{y1:.1f} m ({x1 - x0:.0f} × {y1 - y0:.0f} m), z {z:+.3f}")
    print(f"[site] 하늘 {asset_path(args.sky, out_dir) if args.sky else '(단색)'} {args.sky_intensity}, 해 {args.sun_intensity}")


if __name__ == "__main__":
    main()
