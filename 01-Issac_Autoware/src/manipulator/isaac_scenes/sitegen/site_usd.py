# 부지 층 파일 쓰기: 메시 (재질 묶음·충돌), 재질 (MDL + UsdPreviewSurface 대체), 소품 (instanceable 참조·절차 가로등·guide 콜라이더), 건물 충돌 over, root·user 층 (Kit 없음, pxr)
"""모든 층은 .tmp 로 쓴 뒤 os.replace 로 바꾼다 (중간에 실패해도 앞 판이 남는다). user.usda 는 없을 때만 만든다.
참조한 에셋의 뿌리 prim 이 이미 xformOp 를 가질 수 있어서, 배치 변환은 부모 Xform 에 두고 참조는 자식 'asset' 에 둔다.
"""
import os

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt

LOOKS = "/World/Site/Looks"


def rel(path, from_dir):
    r = os.path.relpath(os.path.abspath(os.path.expanduser(path)), from_dir).replace(os.sep, "/")
    return r if r.startswith("..") else "./" + r


class Layer:
    """with Layer(path) as st: ... → 끝나면 저장하고 제자리로 옮긴다."""

    def __init__(self, path):
        self.path = path
        ext = os.path.splitext(path)[1]
        self.tmp = path + ".tmp" + ext
        if os.path.exists(self.tmp):
            os.remove(self.tmp)
        self.stage = Usd.Stage.CreateNew(self.tmp)
        UsdGeom.SetStageUpAxis(self.stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(self.stage, 1.0)
        world = UsdGeom.Xform.Define(self.stage, "/World")
        self.stage.SetDefaultPrim(world.GetPrim())

    def __enter__(self):
        return self.stage

    def __exit__(self, exc_type, *a):
        if exc_type is None:
            self.stage.GetRootLayer().Save()
            os.replace(self.tmp, self.path)
        return False


def vertex_normals(P, counts, idx):
    """면적 가중 꼭짓점 법선 (Newell)."""
    N = np.zeros_like(P)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    for n in np.unique(counts):
        f = np.nonzero(counts == n)[0]
        k = starts[f][:, None] + np.arange(n)[None, :]
        V = P[idx[k]]
        Vn = np.roll(V, -1, axis=1)
        fn = np.stack([np.sum((V[..., 1] - Vn[..., 1]) * (V[..., 2] + Vn[..., 2]), axis=1),
                       np.sum((V[..., 2] - Vn[..., 2]) * (V[..., 0] + Vn[..., 0]), axis=1),
                       np.sum((V[..., 0] - Vn[..., 0]) * (V[..., 1] + Vn[..., 1]), axis=1)], axis=1)
        for c in range(n):
            np.add.at(N, idx[k[:, c]], fn)
    ln = np.linalg.norm(N, axis=1, keepdims=True)
    return N / np.where(ln > 0, ln, 1.0)


def bind(prim, material_path):
    api = UsdShade.MaterialBindingAPI.Apply(prim)
    api.GetDirectBindingRel().SetTargets([Sdf.Path(material_path)])


def collide(prim, approximation="none"):
    UsdPhysics.CollisionAPI.Apply(prim)
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(approximation)


def write_mesh(st, path, m, collision=True):
    P = np.asarray(m["points"], float)
    C = np.asarray(m["counts"], int)
    I = np.asarray(m["indices"], int)
    mesh = UsdGeom.Mesh.Define(st, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(P.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(C.astype(np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(I.astype(np.int32)))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDoubleSidedAttr(bool(m.get("double_sided", False)))
    mesh.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*P.min(axis=0)), Gf.Vec3f(*P.max(axis=0))]))
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(vertex_normals(P, C, I).astype(np.float32)))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    pv.Set(Vt.Vec2fArray.FromNumpy(np.asarray(m["st"], np.float32)))
    bind(mesh.GetPrim(), f"{LOOKS}/{m['material']}")
    if collision:
        collide(mesh.GetPrim())
    return mesh


def material(st, name, color, mdl=None, sub=None, inputs=None, roughness=0.8):
    """MDL (RTX) + UsdPreviewSurface (그 밖의 렌더러) 를 같이 가진 재질."""
    path = f"{LOOKS}/{name}"
    mat = UsdShade.Material.Define(st, path)
    pv = UsdShade.Shader.Define(st, path + "/Preview")
    pv.CreateIdAttr("UsdPreviewSurface")
    pv.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    pv.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    mat.CreateSurfaceOutput().ConnectToSource(pv.ConnectableAPI(), "surface")
    if mdl:
        sh = UsdShade.Shader.Define(st, path + "/MDL")
        sh.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
        sh.SetSourceAsset(Sdf.AssetPath(mdl), "mdl")
        sh.SetSourceAssetSubIdentifier(sub, "mdl")
        for k, (tname, v) in (inputs or {}).items():
            sh.CreateInput(k, tname).Set(v)
        out = sh.CreateOutput("out", Sdf.ValueTypeNames.Token)
        mat.CreateSurfaceOutput("mdl").ConnectToSource(out)
    return mat


def write_base(path, cfg, building, mdl_paths, scales):
    """건물 참조·내리기, 하늘·해, 재질 (Looks)."""
    d = os.path.dirname(path)
    with Layer(path) as st:
        b = UsdGeom.Xform.Define(st, "/World/Building")
        b.GetPrim().GetReferences().AddReference(rel(building, d))
        b.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -cfg["floor_z"]))
        sky = UsdLux.DomeLight.Define(st, "/World/Sky")
        sky.CreateIntensityAttr(cfg["sky"]["intensity"])
        sky.CreateTextureFileAttr(Sdf.AssetPath(rel(cfg["sky"]["hdr"], d)))
        sky.CreateTextureFormatAttr(UsdLux.Tokens.latlong)
        UsdGeom.XformCommonAPI(sky).SetRotate(Gf.Vec3f(cfg["sky"]["rotate_x"], 0.0, 0.0))
        sun = UsdLux.DistantLight.Define(st, "/World/Sun")
        sun.CreateIntensityAttr(cfg["sun"]["intensity"])
        sun.CreateAngleAttr(cfg["sun"]["angle"])
        UsdGeom.XformCommonAPI(sun).SetRotate(Gf.Vec3f(*cfg["sun"]["rotate"]))
        UsdGeom.Scope.Define(st, "/World/Site")
        UsdGeom.Scope.Define(st, LOOKS)
        fallback = {"asphalt": (0.12, 0.12, 0.12), "concrete": (0.62, 0.61, 0.58), "paving": (0.55, 0.50, 0.45),
                    "grass": (0.20, 0.38, 0.12)}
        for key, (mdl_rel, sub) in cfg["assets"]["materials"].items():
            mdl = mdl_paths.get(key)
            inputs = {"texture_scale": (Sdf.ValueTypeNames.Float2, Gf.Vec2f(*scales[key]))} if key in scales else None
            material(st, key, fallback[key], rel(mdl, d) if mdl else None, sub, inputs)
        for name, col in (("line_white", (0.92, 0.92, 0.90)), ("line_yellow", (0.95, 0.72, 0.08))):
            material(st, name, col, "OmniPBR.mdl", "OmniPBR",
                     {"diffuse_color_constant": (Sdf.ValueTypeNames.Color3f, Gf.Vec3f(*col)),
                      "reflection_roughness_constant": (Sdf.ValueTypeNames.Float, 0.6)}, 0.6)
        material(st, "metal", (0.18, 0.19, 0.20), "OmniPBR.mdl", "OmniPBR",
                 {"diffuse_color_constant": (Sdf.ValueTypeNames.Color3f, Gf.Vec3f(0.18, 0.19, 0.20)),
                  "metallic_constant": (Sdf.ValueTypeNames.Float, 0.6),
                  "reflection_roughness_constant": (Sdf.ValueTypeNames.Float, 0.4)}, 0.4)
        material(st, "trunk_proxy", (0.35, 0.25, 0.15))
        material(st, "canopy_proxy", (0.16, 0.36, 0.14))


def write_meshes(path, scope, meshes, collision_keys):
    with Layer(path) as st:
        UsdGeom.Scope.Define(st, "/World/Site")
        UsdGeom.Scope.Define(st, scope)
        for name, m in meshes.items():
            write_mesh(st, f"{scope}/{name}", m, collision=name in collision_keys)


def place(st, path, x, y, z, yaw, scale, asset_rel=None, instanceable=True):
    xf = UsdGeom.Xform.Define(st, path)
    api = UsdGeom.XformCommonAPI(xf)
    api.SetTranslate(Gf.Vec3d(x, y, z))
    api.SetRotate(Gf.Vec3f(0.0, 0.0, yaw))
    api.SetScale(Gf.Vec3f(scale, scale, scale))
    if asset_rel:
        a = UsdGeom.Xform.Define(st, path + "/asset")
        a.GetPrim().GetReferences().AddReference(asset_rel)
        a.GetPrim().SetInstanceable(instanceable)
    return xf


def proxy_tree(st, path):
    """에셋이 없을 때의 절차 나무 (원기둥 줄기 + 구 수관 2개, 단위 m)."""
    trunk = UsdGeom.Cylinder.Define(st, path + "/trunk")
    trunk.CreateRadiusAttr(0.18)
    trunk.CreateHeightAttr(3.0)
    UsdGeom.XformCommonAPI(trunk).SetTranslate(Gf.Vec3d(0, 0, 1.5))
    bind(trunk.GetPrim(), f"{LOOKS}/trunk_proxy")
    for k, (z, r) in enumerate(((4.2, 2.2), (5.6, 1.5))):
        s = UsdGeom.Sphere.Define(st, f"{path}/canopy{k}")
        s.CreateRadiusAttr(r)
        UsdGeom.XformCommonAPI(s).SetTranslate(Gf.Vec3d(0, 0, z))
        bind(s.GetPrim(), f"{LOOKS}/canopy_proxy")


def collider(st, path, x, y, z, radius, height):
    c = UsdGeom.Cylinder.Define(st, path)
    c.CreateRadiusAttr(radius)
    c.CreateHeightAttr(height)
    c.CreateAxisAttr(UsdGeom.Tokens.z)
    c.CreatePurposeAttr(UsdGeom.Tokens.guide)
    UsdGeom.XformCommonAPI(c).SetTranslate(Gf.Vec3d(x, y, z + height / 2))
    UsdPhysics.CollisionAPI.Apply(c.GetPrim())


def street_light(st, path, L):
    xf = place(st, path, L["x"], L["y"], L["z"], L["yaw"], 1.0)
    pole = UsdGeom.Cylinder.Define(st, path + "/pole")
    pole.CreateRadiusAttr(0.07)
    pole.CreateHeightAttr(L["height"])
    UsdGeom.XformCommonAPI(pole).SetTranslate(Gf.Vec3d(0, 0, L["height"] / 2))
    arm = UsdGeom.Cube.Define(st, path + "/arm")
    arm.CreateSizeAttr(1.0)
    UsdGeom.XformCommonAPI(arm).SetTranslate(Gf.Vec3d(L["arm"] / 2, 0, L["height"] - 0.05))
    UsdGeom.XformCommonAPI(arm).SetScale(Gf.Vec3f(L["arm"], 0.07, 0.07))
    head = UsdGeom.Cube.Define(st, path + "/head")
    head.CreateSizeAttr(1.0)
    UsdGeom.XformCommonAPI(head).SetTranslate(Gf.Vec3d(L["arm"], 0, L["height"] - 0.12))
    UsdGeom.XformCommonAPI(head).SetScale(Gf.Vec3f(0.6, 0.25, 0.1))
    for p in (pole, arm, head):
        bind(p.GetPrim(), f"{LOOKS}/metal")
    return xf


def write_props(path, sc, asset_files, scale_unit=0.01):
    """나무·덤불·벤치 (받은 에셋이면 instanceable 참조, 없으면 절차) 와 가로등, guide 콜라이더."""
    d = os.path.dirname(path)
    counts = {"trees_asset": 0, "trees_proxy": 0, "shrubs": 0, "lights": 0, "benches": 0}
    with Layer(path) as st:
        for p in ("/World/Site", "/World/Site/Props", "/World/Site/Props/Trees", "/World/Site/Props/Shrubs",
                  "/World/Site/Props/Lights", "/World/Site/Props/Benches", "/World/Site/Colliders"):
            UsdGeom.Scope.Define(st, p)
        for k, t in enumerate(sc["trees"]):
            p = f"/World/Site/Props/Trees/{t['species']}_{k:03d}"
            f = asset_files.get(t["species"])
            if f:
                place(st, p, t["x"], t["y"], t["z"], t["yaw"], scale_unit * t["scale"], rel(f, d))
                counts["trees_asset"] += 1
            else:
                place(st, p, t["x"], t["y"], t["z"], t["yaw"], t["scale"])
                proxy_tree(st, p)
                counts["trees_proxy"] += 1
            collider(st, f"/World/Site/Colliders/tree_{k:03d}", t["x"], t["y"], t["z"], 0.3, 3.0)  # 줄기만
        for k, t in enumerate(sc["shrubs"]):
            f = asset_files.get(t["species"])
            if f:
                place(st, f"/World/Site/Props/Shrubs/{t['species']}_{k:03d}", t["x"], t["y"], t["z"], t["yaw"],
                      scale_unit * t["scale"], rel(f, d))
                counts["shrubs"] += 1
        for k, L in enumerate(sc["lights"]):
            street_light(st, f"/World/Site/Props/Lights/L_{k:02d}", L)
            collider(st, f"/World/Site/Colliders/light_{k:02d}", L["x"], L["y"], L["z"], 0.1, L["height"])
            counts["lights"] += 1
        f = asset_files.get("bench")
        if f:
            for k, b in enumerate(sc["benches"]):
                place(st, f"/World/Site/Props/Benches/B_{k}", b["x"], b["y"], b["z"], b["yaw"], scale_unit, rel(f, d))
                counts["benches"] += 1
    return counts


def write_building_collision(path, building, prefix_from="/World/hospital", prefix_to="/World/Building/hospital", keep=None):
    """건물 메시마다 정적 삼각형 충돌 over (keep 이 주어지면 그 경로만)."""
    stage = Usd.Stage.Open(os.path.expanduser(building))
    ext = os.path.splitext(path)[1]
    tmp = path + ".tmp" + ext
    if os.path.exists(tmp):
        os.remove(tmp)
    layer = Sdf.Layer.CreateNew(tmp)
    n = 0
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        sp = str(prim.GetPath())
        if keep is not None and sp not in keep:
            continue
        spec = Sdf.CreatePrimInLayer(layer, sp.replace(prefix_from, prefix_to, 1))
        spec.SetInfo("apiSchemas", Sdf.TokenListOp.Create(prependedItems=["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]))
        a = Sdf.AttributeSpec(spec, "physics:approximation", Sdf.ValueTypeNames.Token, Sdf.VariabilityUniform)
        a.default = "none"
        n += 1
    layer.Save()
    os.replace(tmp, path)
    return n


def write_root(path, sublayers):
    """root: subLayers 만 (강한 것부터). user.usda 는 없을 때만 만든다."""
    d = os.path.dirname(path)
    user = os.path.join(d, "site", "user.usda")
    if not os.path.exists(user):
        lay = Sdf.Layer.CreateNew(user)
        lay.comment = "사용자 편집 층 (make_site 가 덮어쓰지 않는다)"
        lay.Save()
    tmp = path + ".tmp.usda"
    if os.path.exists(tmp):
        os.remove(tmp)
    lay = Sdf.Layer.CreateNew(tmp)
    lay.subLayerPaths = [rel(user, d)] + [rel(p, d) for p in sublayers]
    lay.defaultPrim = "World"
    lay.pseudoRoot.SetInfo("upAxis", "Z")  # 층 메타데이터는 pseudoRoot 에 쓴다
    lay.pseudoRoot.SetInfo("metersPerUnit", 1.0)
    lay.Save()
    os.replace(tmp, path)
