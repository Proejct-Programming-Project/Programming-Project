# R2 장면 공용 부품. 큐브 윗면 AprilTag 사각판 붙이기와 base_link 마스트 카메라 설정 (verify_r2·record_rb 가 같이 쓴다, Kit 가 떠 있어야 한다)
import math

import torch
from pxr import Sdf, UsdGeom, UsdShade

import isaaclab.sim as sim_utils
from isaaclab.sensors import CameraCfg
from isaaclab.sim.utils.stage import get_current_stage
from isaaclab.utils.math import quat_from_euler_xyz

MAST_POS = (0.20, 0.30, 1.25)  # [m, base_link] 팔 base 왼쪽 옆 마스트 (차량 높이 1.30 m 안)
MAST_TARGET = (0.80, 0.0, 0.75)  # [m, base_link] 바라보는 점 (탁자 위 큐브 영역 가운데)
TAG_SIZE = 0.0384  # [m] 검은 사각 (0.048 m 윗면의 0.8)


def mast_pos(side: str = "left") -> tuple[float, float, float]:
    """마스트 카메라 위치. ``"right"`` 는 왼쪽 마스트를 차체 가운데 면에 거울로 비춘 자리다."""
    x, y, z = MAST_POS
    return (x, y if side == "left" else -y, z)


def mast_rot(side: str = "left") -> tuple[float, float, float, float]:
    """world 규약 (앞 +x, 위 +z) 마스트 카메라 회전 XYZW. yaw 로 돌리고 pitch 로 아래를 본다."""
    dx, dy, dz = (t - e for t, e in zip(MAST_TARGET, mast_pos(side)))
    yaw, pitch = math.atan2(dy, dx), math.atan2(-dz, math.hypot(dx, dy))
    q = quat_from_euler_xyz(torch.tensor([0.0]), torch.tensor([pitch]), torch.tensor([yaw]))[0]
    return tuple(float(v) for v in q)


def mast_camera_cfg(width: int = 1280, height: int = 800, fx: float = 640.0, side: str = "left") -> CameraCfg:
    """base_link 에 붙는 RGB 카메라. 기본은 1280×800, 수평 90° (fx 640) 로 D455 RGB 가정이다."""
    return CameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base_link/mast_cam" + ("" if side == "left" else "_r"), update_period=0.0,
        height=height, width=width, data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=20.0 * fx / width, horizontal_aperture=20.0, clipping_range=(0.05, 10.0)),
        offset=CameraCfg.OffsetCfg(pos=mast_pos(side), rot=mast_rot(side), convention="world"),
    )


def camera_mount(side: str = "left") -> tuple:
    """검출 항의 camera_mount 인자 (몸체, 위치, world 규약 회전)."""
    return ("base_link", mast_pos(side), mast_rot(side))


def attach_tags(n: int, png: str) -> None:
    """큐브 (DexCube 0.06 m 를 0.8 배로 생성) 윗면 전체에 태그 그림 사각판을 자식 메시로 붙인다. 좌표는 배율 전 단위다."""
    stage = get_current_stage()
    mat = UsdShade.Material.Define(stage, "/World/Looks/TagMat")
    pbr = UsdShade.Shader.Define(stage, "/World/Looks/TagMat/PBR")
    pbr.CreateIdAttr("UsdPreviewSurface")
    pbr.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.8)
    tex = UsdShade.Shader.Define(stage, "/World/Looks/TagMat/Tex")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(png)
    for w in ("wrapS", "wrapT"):
        tex.CreateInput(w, Sdf.ValueTypeNames.Token).Set("clamp")
    st = UsdShade.Shader.Define(stage, "/World/Looks/TagMat/St")
    st.CreateIdAttr("UsdPrimvarReader_float2")
    st.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st.ConnectableAPI(), "result")
    pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
    mat.CreateSurfaceOutput().ConnectToSource(pbr.ConnectableAPI(), "surface")
    h, z = 0.03, 0.0302
    for i in range(n):
        mesh = UsdGeom.Mesh.Define(stage, f"/World/envs/env_{i}/Object/TagQuad")
        mesh.CreatePointsAttr([(-h, -h, z), (h, -h, z), (h, h, z), (-h, h, z)])
        mesh.CreateFaceVertexCountsAttr([4])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        mesh.CreateNormalsAttr([(0, 0, 1)] * 4)
        pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        pv.Set([(0, 0), (1, 0), (1, 1), (0, 1)])
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
