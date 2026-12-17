# 병원 '가서 집기' 장면 앱. scene_base 장면에 탁자·큐브(태그 판)·학습과 같은 PhysX 설정을 얹고 팔 상태기계·numpy 정책으로 큐브를 든다
"""병원 '가서 집기' 장면 앱.

실행 (Isaac Sim 설치 폴더의 python.sh):
    batch 재생. Isaac Lab 평가 CSV 의 에피소드 (정차·큐브·목표, 학습 env 좌표) 를 탁자 변환으로 world 에 옮겨 그대로 돌린다
        ~/Jazzy/Isaac/IsaacSim_6.1.0/python.sh pick_scene.py --mode batch --scenario config/pick_g2.yaml \\
            --replay ~/Jazzy/Isaac/logs/pick/p1/lab_cpuB_mission_s101_GT.csv --episodes 200 \\
            --out ~/Jazzy/Isaac/logs/pick/p1/p1a --headless
        기본 (P1a) 은 준비 자세에서 바로 정책, --fsm (P1b) 이면 접은 자세에서 상태기계 전체 (펼치기 … 되접기).
        결과는 --out 의 episodes.csv (에피소드별), traj.npz (처음 25 step 관측·출력), summary.json.
    ros 연동 (A0·P3). manual_control 과 같은 인자·토픽 (--ros2 --no-tf --lidar, /isaac/cmd_vel·/isaac/teleport, 키보드) 에 탁자·큐브.
        ~/Jazzy/Isaac/IsaacSim_6.1.0/python.sh pick_scene.py --mode ros --ros2 --no-tf --lidar [--no-cube] [--no-table] [--headless]
        팔은 접은 자세 (USD 게인) 로 둔다. 큐브는 G2 정차 자세 기준 시나리오 분포에서 --seed 로 한 번 뽑아 놓는다.

물리는 학습 장면과 맞춘다 (franka_mm_lab env.yaml sim.physics). TGS, bounce 0.01, friction offset 0.04·correlation 0.00625,
안정화 끔, 위치 반복 1–255·속도 0–255, 외력 매 반복, 기본 재질 정지·운동 마찰 0.5·반발 0, 로봇 자기 충돌 끔.
물리 dt 는 1/60 s 그대로이고 정책은 물리 step 마다 돈다 (P0 결정).
"""
import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np
import yaml

import scene_base as sb

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "pick"))
import pick_detect as pdet  # noqa: E402
import pick_geometry as pg  # noqa: E402
import pick_policy as pp  # noqa: E402
from pick_fsm import FsmCfg, PickFsm  # noqa: E402

DEXCUBE = "Isaac/Props/Blocks/DexCube/dex_cube_instanceable.usd"
CUBE_SCALE = 0.8  # DexCube 0.06 m → 0.048 m (학습과 같음)
TABLE_PATH, CUBE_PATH = "/World/PickTable", "/World/PickCube"
LIFT_MIN = pp.TABLE_TOP + pp.CUBE_HALF + 0.02  # [m] 큐브 중심이 이보다 높으면 들림 (학습 LIFT_MIN)
DROP_Z = pp.TABLE_TOP - 0.1  # [m] 이보다 낮으면 떨어짐 (학습 종료 조건)
GOAL_TOL = 0.05  # [m] 성공 = 들린 채 목표 5 cm 안 (rb_rollout)
LIFT_COUNT_FROM = 25  # 'lifted' 는 이 step 부터 센다 (rb_rollout SETTLE)
TRAJ_STEPS = 25  # 처음 이만큼 step 의 관측·출력을 남긴다 (Isaac Lab --dump_traj 와 비교)
LIFT_Z_LINK0 = pp.TABLE_TOP + pp.CUBE_HALF - pp.LINK0_OFFSET[2] + 0.019  # [m] 팔 링크 기준 이보다 높으면 들림 → 검출 대신 정답 (R2 lift_z 0.483)
CAM_DISCARD = 3  # 카메라를 켠 뒤 버리는 프레임 (켜기 전 장면이 남을 수 있다)
CAM_STALE_MAX = 30  # 다시 켠 뒤 끄기 직전 영상과 같은 프레임은 묵은 것으로 보고 쓰지 않는다 (진단에서 4 프레임). 이만큼 넘게 같으면 받아들인다
CAM_PATH = "/World/Robot/base_link/mast_cam_{}"
PHYSX_SCENE = {  # franka_mm_lab env.yaml sim.physics 를 Isaac Lab PhysxManager 가 쓰는 이름 그대로
    "physxScene:solverType": ("Token", "TGS"),
    "physxScene:broadphaseType": ("Token", "MBP"),
    "physxScene:enableGPUDynamics": ("Bool", False),
    "physxScene:enableCCD": ("Bool", False),
    "physxScene:enableStabilization": ("Bool", False),
    "physxScene:enableEnhancedDeterminism": ("Bool", False),
    "physxScene:enableExternalForcesEveryIteration": ("Bool", True),
    "physxScene:solveArticulationContactLast": ("Bool", False),
    "physxScene:bounceThreshold": ("Float", 0.01),
    "physxScene:frictionOffsetThreshold": ("Float", 0.04),
    "physxScene:frictionCorrelationDistance": ("Float", 0.00625),
    "physxScene:minPositionIterationCount": ("UInt", 1),
    "physxScene:maxPositionIterationCount": ("UInt", 255),
    "physxScene:minVelocityIterationCount": ("UInt", 0),
    "physxScene:maxVelocityIterationCount": ("UInt", 255),
}
CUBE_BODY = {  # 학습 큐브 RigidBodyPropertiesCfg (Isaac Lab 이 physxRigidBody:* 에 값을 그대로 쓴다)
    "physxRigidBody:solverPositionIterationCount": ("Int", 16),
    "physxRigidBody:solverVelocityIterationCount": ("Int", 1),
    "physxRigidBody:maxAngularVelocity": ("Float", 1000.0),
    "physxRigidBody:maxLinearVelocity": ("Float", 1000.0),
    "physxRigidBody:maxDepenetrationVelocity": ("Float", 5.0),
    "physxRigidBody:disableGravity": ("Bool", False),
}
LAB_BASE = (np.array([[1.0e5] * 3]), np.array([[1000.0] * 3]))  # 학습 베이스 가상 관절 (감쇠, 힘 한계). 강성 0, 속도 모드
LOCK_BASE = (np.array([[1.0e9] * 3]), np.array([[1.0e6] * 3]))  # 팔을 쓰는 동안 베이스를 사실상 잠근다 (학습의 관절 마찰 0.1 대신)
LAB_GAINS = (  # Isaac Lab ImplicitActuator (ridgeback_franka.py), 팔 7 + 손가락 2, rad 단위 API 에 그대로
    np.array([[800.0] * 7 + [1.0e5] * 2]), np.array([[40.0] * 7 + [1.0e3] * 2]), np.array([[87.0] * 4 + [12.0] * 3 + [200.0] * 2]))
READY9 = pp.DEFAULT_POS.copy()  # 준비 자세 + 손가락 열림
ARM_LINKS = ("panda_link1", "panda_link2", "panda_link3", "panda_link4", "panda_link5", "panda_link6", "panda_link7",
             "panda_hand", "panda_leftfinger", "panda_rightfinger")


def set_attrs(prim, attrs):
    """스키마가 정의한 속성은 그 형식으로, 없으면 주어진 형식으로 만들어 값을 쓴다."""
    from pxr import Sdf

    for name, (type_name, value) in attrs.items():
        a = prim.GetAttribute(name)
        if not a.IsValid():
            a = prim.CreateAttribute(name, getattr(Sdf.ValueTypeNames, type_name))
        a.Set(value)


def quat_wxyz_to_xyzw(q):
    return np.array([q[1], q[2], q[3], q[0]])


def rot_wxyz(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def load_scenario(path):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for sec, key in (("policy", "npz"), ("perception", "marker_detect"), ("perception", "tag_png")):
        cfg[sec][key] = os.path.expanduser(cfg[sec][key])
    return cfg


def tag_png(cfg):
    """태그 그림 (AprilTag 36h11 id 0, 흰 여백 포함) 이 없으면 franka_mm_lab marker_detect 로 만든다 (파일 경로로 import)."""
    png = cfg["perception"]["tag_png"]
    if not os.path.exists(png):
        import cv2

        md = pdet.load_marker_detect(cfg["perception"]["marker_detect"])
        os.makedirs(os.path.dirname(png), exist_ok=True)
        cv2.imwrite(png, md.tag_image(0, 40))
    return png


class PickWorld:
    """탁자·큐브·태그 판과 학습 물리 설정 (play 전), 팔 게인·목표·관측과 링크·큐브 자세 읽기 (play 뒤)."""

    def __init__(self, cfg, table=True, cube=True, cameras=False):
        self.cfg, self.with_table, self.with_cube, self.with_cameras = cfg, table, table and cube, cameras
        t = cfg["table"]
        self.table = pg.Table(t["center"], t["yaw_deg"], *t["size"])
        self.cube_body = None
        self.arm_base_friction = 0.1  # 팔을 쓰는 동안 x·y 가상 관절 마찰 (학습 USD 값)
        self.base_for_arm = "lab"
        self.base_joint_prims = []
        self.table_shape = None  # None 이면 시나리오 table.shape
        self.lab_gains = tuple(g.copy() for g in LAB_GAINS)  # 'lab' 게인. 손가락은 use_policy 가 정책 npz 값으로 바꾼다

    def use_policy(self, policy, finger_force=None):
        """정책을 학습한 손가락 게인 (MLPPolicy.finger_gains = 강성, 감쇠, effort) 을 'lab' 게인에 넣고 정책을 돌려준다.

        v5 (12-08) 부터 과제마다 손가락 effort 가 다르다. 정책을 만드는 곳에서 부른다. 옛 npz 는 LEGACY_FINGER_GAINS 라 그대로다.
        finger_force (시나리오 policy.finger_force) 가 있으면 effort 만 그 값으로 바꾼다. 장면 물리 (dt 1/60 s) 에서는 70 N 으로
        계속 닫으면 손가락이 큐브로 파고든다 (12-09 v8 M9, 0.3 s 에 48 → 35 mm, 사용자 결정 '장면만 20 N')."""
        k, d, e = policy.finger_gains
        e = e if finger_force is None else float(finger_force)
        for g, v in zip(self.lab_gains, (k, d, e)):
            g[0, 7:] = v
        self.gain_mode = None  # 다음 set_gains 가 새 값을 넣는다
        note = "" if finger_force is None else f" (시나리오 finger_force, 정책 npz {policy.finger_gains[2]})"
        print(f"[pick] 정책 손가락 게인 k {k} d {d} 힘 {e}{note}", flush=True)
        if getattr(policy, "gripper_lift_lock", None) is not None:
            print(f"[pick] 정책 그리퍼 들린 뒤 잠금 (큐브 중심 > 탁자 + 반변 + {policy.gripper_lift_lock} m)", flush=True)
        return policy

    # --- play 전 (scene_base.Scene 의 before_play) ---
    def before_play(self, scene):
        import omni.usd
        from isaacsim.storage.native import get_assets_root_path, path_join
        from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

        stage = omni.usd.get_context().get_stage()
        # PhysX 장면 (setup_simulation 이 만든 것과 맵에 있던 것 모두)
        scenes = [p for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)]
        for sp in scenes:
            PhysxSchema.PhysxSceneAPI.Apply(sp)
            set_attrs(sp, PHYSX_SCENE)
            us = UsdPhysics.Scene(sp)
            us.CreateGravityDirectionAttr().Set(Gf.Vec3f(0.0, 0.0, -1.0))
            us.CreateGravityMagnitudeAttr().Set(9.81)
            mat = UsdShade.Material.Define(stage, sp.GetPath().AppendChild("defaultMaterial"))
            m = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
            m.CreateStaticFrictionAttr().Set(0.5)
            m.CreateDynamicFrictionAttr().Set(0.5)
            m.CreateRestitutionAttr().Set(0.0)
            UsdShade.MaterialBindingAPI.Apply(sp).Bind(mat, bindingStrength=UsdShade.Tokens.weakerThanDescendants,
                                                       materialPurpose="physics")
        print(f"[pick] PhysX 장면 {[str(p.GetPath()) for p in scenes]} 을 학습 설정으로", flush=True)

        # x·y 가상 관절. scene_base 가 지운 옛 관절 마찰 (USD 0.1) 은 팔을 쓰는 동안만 되살린다 (set_base, play 뒤 USD 변경도 바로 반영)
        self.base_joint_prims = [p for p in Usd.PrimRange(stage.GetPrimAtPath("/World/Robot")) if p.GetName() in sb.BASE_JOINTS[:2]]
        # 로봇 자기 충돌 끔 (학습 ArticulationRootPropertiesCfg(enabled_self_collisions=False))
        roots = [p for p in Usd.PrimRange(stage.GetPrimAtPath("/World/Robot")) if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
        for r in roots:
            PhysxSchema.PhysxArticulationAPI.Apply(r)
            set_attrs(r, {"physxArticulation:enabledSelfCollisions": ("Bool", False)})
        print(f"[pick] 로봇 자기 충돌 끔 {[str(r.GetPath()) for r in roots]}", flush=True)
        if self.with_cameras:  # 마스트 카메라 두 대 (base_link 자식, 1920×1200, 수평 90° = 초점 10 mm / 조리개 20 mm)
            for side in pdet.SIDES:
                cam = UsdGeom.Camera.Define(stage, CAM_PATH.format(side))
                cam.CreateFocalLengthAttr(20.0 * pdet.FX / pdet.WIDTH)
                cam.CreateHorizontalApertureAttr(20.0)
                cam.CreateVerticalApertureAttr(20.0 * pdet.HEIGHT / pdet.WIDTH)
                cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 10.0))
                p, q = pdet.usd_local_pose(side)
                cxf = UsdGeom.Xformable(cam)
                cxf.AddTranslateOp(precision=UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*map(float, p)))
                cxf.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(*map(float, q)))
            print(f"[pick] 마스트 카메라 {[CAM_PATH.format(s) for s in pdet.SIDES]} {pdet.WIDTH}×{pdet.HEIGHT} fx {pdet.FX}", flush=True)
        if not self.with_table:
            return
        # 탁자. 충돌만 있는 정적 직육면체들 (윗면 정확히 높이). solid = 학습 CuboidCfg 와 같은 통짜, legs = 윗판 + 다리 4개
        tb, tc = self.table, self.cfg["table"]
        shape = self.table_shape or tc.get("shape", "solid")
        if shape == "solid":
            boxes = [((0.0, 0.0, tb.height / 2), (tb.depth, tb.width, tb.height))]
        else:
            top, leg, inset = tc["top"], tc["leg"], tc["leg_inset"]
            lx, ly = tb.depth / 2 - inset - leg / 2, tb.width / 2 - inset - leg / 2
            boxes = [((0.0, 0.0, tb.height - top / 2), (tb.depth, tb.width, top))]
            boxes += [((sx * lx, sy * ly, (tb.height - top) / 2), (leg, leg, tb.height - top)) for sx in (-1, 1) for sy in (-1, 1)]
        UsdGeom.Xform.Define(stage, TABLE_PATH)
        for k, (ctr, size) in enumerate(boxes):
            cube = UsdGeom.Cube.Define(stage, f"{TABLE_PATH}/part{k}")
            cube.CreateSizeAttr(1.0)
            xf = UsdGeom.Xformable(cube)
            w = tb.to_world(ctr[:2])
            xf.AddTranslateOp().Set(Gf.Vec3d(float(w[0]), float(w[1]), float(ctr[2])))
            xf.AddRotateZOp().Set(float(tc["yaw_deg"]))
            xf.AddScaleOp().Set(Gf.Vec3f(*map(float, size)))
            cube.CreateDisplayColorAttr([Gf.Vec3f(*tc["color"])])
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        print(f"[pick] 탁자 {shape} 중심 ({tb.c[0]:.2f}, {tb.c[1]:.2f}) yaw {tc['yaw_deg']:.0f}°, 크기 {tb.depth} × {tb.width} × {tb.height}",
              flush=True)
        if not self.with_cube:
            return

        # 큐브. DexCube ×0.8, 강체 속성은 학습 값. 처음에는 탁자 위 명목 자리에 둔다
        prim = stage.DefinePrim(CUBE_PATH, "Xform")
        prim.GetReferences().AddReference(path_join(get_assets_root_path(), DEXCUBE))
        cx, cy = tb.to_world((-tb.depth / 2 + 0.3, 0.0))
        cxf = UsdGeom.Xformable(prim)
        cxf.ClearXformOpOrder()
        cxf.AddTranslateOp(precision=UsdGeom.XformOp.PrecisionDouble).Set(
            Gf.Vec3d(float(cx), float(cy), tb.height + pp.CUBE_HALF + 0.005))
        cxf.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(1.0, 0.0, 0.0, 0.0))
        cxf.AddScaleOp(precision=UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(CUBE_SCALE, CUBE_SCALE, CUBE_SCALE))
        bodies = [p for p in Usd.PrimRange(prim) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        if not bodies:
            raise SystemExit(f"{DEXCUBE} 안에 RigidBodyAPI prim 이 없다")
        for b in bodies:
            PhysxSchema.PhysxRigidBodyAPI.Apply(b)
            set_attrs(b, CUBE_BODY)
        self.cube_body = str(bodies[0].GetPath())
        # 태그 판. 윗면 전체를 덮는 사각 메시 (물리 없음, R2 attach_tags 와 같은 크기·높이, 배율 전 단위)
        tmat = UsdShade.Material.Define(stage, "/World/Looks/TagMat")
        pbr = UsdShade.Shader.Define(stage, "/World/Looks/TagMat/PBR")
        pbr.CreateIdAttr("UsdPreviewSurface")
        pbr.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.8)
        tex = UsdShade.Shader.Define(stage, "/World/Looks/TagMat/Tex")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(tag_png(self.cfg))
        for w in ("wrapS", "wrapT"):
            tex.CreateInput(w, Sdf.ValueTypeNames.Token).Set("clamp")
        st = UsdShade.Shader.Define(stage, "/World/Looks/TagMat/St")
        st.CreateIdAttr("UsdPrimvarReader_float2")
        st.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st.ConnectableAPI(), "result")
        pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
        tmat.CreateSurfaceOutput().ConnectToSource(pbr.ConnectableAPI(), "surface")
        h, z = 0.03, 0.0302
        mesh = UsdGeom.Mesh.Define(stage, f"{self.cube_body}/TagQuad")
        mesh.CreatePointsAttr([(-h, -h, z), (h, -h, z), (h, h, z), (-h, h, z)])
        mesh.CreateFaceVertexCountsAttr([4])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        mesh.CreateNormalsAttr([(0, 0, 1)] * 4)
        pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        pv.Set([(0, 0), (1, 0), (1, 1), (0, 1)])
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(tmat)
        print(f"[pick] 큐브 강체 {self.cube_body} (태그 판 {self.cfg['perception']['tag_png']})", flush=True)

    # --- play 뒤 ---
    def attach(self, scene):
        import omni.usd
        from isaacsim.core.experimental.prims import RigidPrim
        from pxr import Usd, UsdGeom

        self.scene, r = scene, scene.robot
        self.r = r
        self.idx = r.get_dof_indices(list(pp.ARM_JOINTS) + list(pp.FINGER_JOINTS))
        k, d = (sb.to_np(a).copy() for a in r.get_dof_gains(dof_indices=self.idx))
        self.usd_gains = (k, d, sb.to_np(r.get_dof_max_efforts(dof_indices=self.idx)).copy())
        self.gain_mode = None
        bi = scene.base_idx
        self.drive_base = (sb.to_np(r.get_dof_gains(dof_indices=bi)[1]).copy(), sb.to_np(r.get_dof_max_efforts(dof_indices=bi)).copy())
        self.base_mode = "drive"
        try:
            fr = [sb.to_np(a)[0].round(4).tolist() for a in r.get_dof_friction_properties(dof_indices=bi)]
            print(f"[pick] 베이스 관절 마찰 (static, dynamic, viscous) {fr}", flush=True)
        except Exception as e:  # 진단 출력만
            print(f"[pick] 베이스 관절 마찰 읽기 실패 {type(e).__name__} {e}", flush=True)
        print(f"[pick] 베이스 주행 감쇠 {self.drive_base[0][0].tolist()} 힘 {self.drive_base[1][0].tolist()} → "
              f"학습 감쇠 {LAB_BASE[0][0].tolist()} 힘 {LAB_BASE[1][0].tolist()}", flush=True)
        self.stow9 = np.concatenate([[q for _, q in sb.ARM_STOW["ridgeback_franka"]], [pp.FINGER_OPEN] * 2])
        paths = r.link_paths[0]
        by_name = {p.rsplit("/", 1)[-1]: p for p in paths}
        self.base_view = RigidPrim([by_name["base_link"], by_name["panda_link0"]])
        self.arm_view = RigidPrim([by_name[n] for n in ARM_LINKS])
        self.cube_view = RigidPrim(self.cube_body) if self.cube_body else None
        # 팔 링크 메시 꼭짓점 (링크 좌표). 메시 → 링크 변환은 USD 에서 고정 (scene_base.body_ranges 와 같은 방법)
        stage = omni.usd.get_context().get_stage()
        xc = UsdGeom.XformCache(Usd.TimeCode.Default())
        self.arm_pts = []
        for n in ARM_LINKS:
            link = stage.GetPrimAtPath(by_name[n])
            inv = xc.GetLocalToWorldTransform(link).GetInverse()
            pts = []
            for prim in Usd.PrimRange(link, Usd.TraverseInstanceProxies()):
                if prim.IsA(UsdGeom.Mesh) and prim.GetAttribute("points").Get():
                    m = np.array(xc.GetLocalToWorldTransform(prim) * inv)
                    pts.append(np.asarray(prim.GetAttribute("points").Get(), dtype=np.float64) @ m[:3, :3] + m[3, :3])
            self.arm_pts.append(np.vstack(pts))
        print(f"[pick] 팔·손가락 USD 게인 k {k[0].tolist()} d {d[0].tolist()} 힘 {self.usd_gains[2][0].tolist()} → "
              f"학습 게인 k {self.lab_gains[0][0].tolist()} d {self.lab_gains[1][0].tolist()} 힘 {self.lab_gains[2][0].tolist()}", flush=True)
        print(f"[pick] 간격 계산 꼭짓점 {sum(len(p) for p in self.arm_pts)} 개 ({len(ARM_LINKS)} 링크)", flush=True)

    def set_gains(self, mode):
        """'lab' (SETTLE 부터, 학습 값) 또는 'usd' (펼치기·접기·주행). 베이스 가상 관절도 같이 바꾼다 (lab 이면 base_for_arm).

        학습 베이스는 감쇠 1e5 (yaw 포함)·힘 1000 이고 장면 앱 주행 값은 x·y 힘 1e5, yaw 감쇠 USD 5.7e6 이다. P1a 진단에서
        이 차가 팔 궤적을 초반부터 벌렸다 (context-notes 'P1a 결과')."""
        if mode == self.gain_mode:
            return
        self.set_base(self.base_for_arm if mode == "lab" else "drive")
        k, d, e = self.lab_gains if mode == "lab" else self.usd_gains
        self.r.set_dof_gains(stiffnesses=k, dampings=d, dof_indices=self.idx)
        self.r.set_dof_max_efforts(e, dof_indices=self.idx)
        self.gain_mode = mode

    def set_base(self, mode):
        """'lab' (학습 베이스 감쇠·힘 + x·y 관절 마찰, 팔을 쓰는 동안), 'drive' (scene_base 주행 값, 마찰 0), 'lock' (진단).

        학습 베이스 (Isaac Lab) 는 감쇠 1e5·힘 1000 에 USD 관절 마찰 0.1 이 붙어 있다. 이 옛 마찰은 관절 변위가 클수록 세지므로
        (scene_base 주석) 관절 뿌리를 정차 자세에 둘 때 (--root stop) 학습과 같아진다. 주행 중에는 0 이어야 한다."""
        if mode == self.base_mode:
            return
        d, e = {"lab": LAB_BASE, "lock": LOCK_BASE}.get(mode, self.drive_base)
        bi = self.scene.base_idx
        self.r.set_dof_gains(stiffnesses=np.zeros((1, 3)), dampings=d, dof_indices=bi)
        self.r.set_dof_max_efforts(e, dof_indices=bi)
        friction = self.arm_base_friction if mode == "lab" else 0.0
        for j in self.base_joint_prims:
            j.GetAttribute("physxJoint:jointFriction").Set(float(friction))
        self.base_mode = mode

    def set_targets(self, q9):
        self.r.set_dof_position_targets(np.asarray(q9, dtype=float)[None], dof_indices=self.idx)
        self.r.set_dof_velocity_targets(np.zeros((1, 9)), dof_indices=self.idx)

    def snap(self, q9):
        self.r.set_dof_positions(np.asarray(q9, dtype=float)[None], dof_indices=self.idx)
        self.r.set_dof_velocities(np.zeros((1, 9)), dof_indices=self.idx)
        self.set_targets(q9)

    def joint_state(self):
        return (sb.to_np(self.r.get_dof_positions(dof_indices=self.idx))[0].astype(float),
                sb.to_np(self.r.get_dof_velocities(dof_indices=self.idx))[0].astype(float))

    def link0(self):
        pos, quat = (sb.to_np(a) for a in self.base_view.get_world_poses())
        return pos[1].astype(float), quat_wxyz_to_xyzw(quat[1].astype(float)), pos[0].astype(float)

    def base_pose_R(self):
        pos, quat = (sb.to_np(a) for a in self.base_view.get_world_poses())
        return pos[0].astype(float), rot_wxyz(quat[0].astype(float))

    def cube_pose(self):
        pos, quat = (sb.to_np(a) for a in self.cube_view.get_world_poses())
        return pos[0].astype(float), quat_wxyz_to_xyzw(quat[0].astype(float))

    def hand_pose(self):
        """panda_hand world 위치와 회전 (깊이 조건 잠금의 쥐기 깊이·곧음, 운반의 손끝)."""
        pos, quat = (sb.to_np(a) for a in self.arm_view.get_world_poses())
        i = ARM_LINKS.index("panda_hand")
        return pos[i].astype(float), rot_wxyz(quat[i].astype(float))

    def place_cube(self, pos, yaw):
        self.cube_view.set_world_poses(positions=np.array([pos], dtype=float),
                                       orientations=np.array([[math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]]))
        self.cube_view.set_velocities(linear_velocities=np.zeros((1, 3)), angular_velocities=np.zeros((1, 3)))

    def obs(self, goal_w, last_action, perc=None):
        """정책 관측. perc 가 측정을 갖고 있고 정답 큐브가 들리지 않았으면 물체 항은 검출값, 아니면 정답 (들린 동안 손 FK 넘김 가정)."""
        q, qd = self.joint_state()
        l0p, l0q, _ = self.link0()
        cp, cq = self.cube_pose()
        if perc is not None and perc.meas is not None and pp.to_frame(l0p, l0q, cp)[2] <= LIFT_Z_LINK0:
            obj = pp.object_obs_from_yaw(l0p, l0q, perc.meas, perc.yaw)
        else:
            obj = pp.object_obs(l0p, l0q, cp, cq)
        return pp.build_obs(q, qd, obj, pp.to_frame(l0p, l0q, goal_w), last_action)

    def cube_lifted(self):
        l0p, l0q, _ = self.link0()
        return pp.to_frame(l0p, l0q, self.cube_pose()[0])[2] > LIFT_Z_LINK0

    def table_clearance(self):
        """(링크별 메시 AABB 와 탁자 사이 최소 거리, 꼭짓점과 탁자 사이 최소 거리) [m]."""
        pos, quat = (sb.to_np(a) for a in self.arm_view.get_world_poses())
        world = [p @ rot_wxyz(q).T + t for p, q, t in zip(self.arm_pts, quat.astype(float), pos.astype(float))]
        return (min(pg.aabb_table_distance(self.table, w) for w in world),
                pg.points_table_distance(self.table, np.vstack(world)))


class Perception:
    """마스트 카메라 두 대 (render product + rgb 주석기) 와 태그 검출, R2 상태 규칙.

    켠 뒤 CAM_DISCARD 프레임은 버리고, 카메라마다 끄기 직전 영상과 같은 프레임 (render product 를 다시 켜면 4 프레임쯤 남는다) 도
    쓰지 않는다. 검출이 없으면 마지막 측정을 유지한다. 들린 동안은 끄고 (부르는 쪽) 측정을 받지 않는다.
    카메라 자세는 base_link 물리 자세 + 장착값으로 계산한다. 베이스가 서 있는 동안만 쓰므로 렌더 1 프레임 지연은 무시한다."""

    def __init__(self, world, md):
        import omni.replicator.core as rep

        self.world, self.det, self.K = world, pdet.TagDetector(md), pdet.intrinsics()
        self.rps, self.anns = [], []
        for side in pdet.SIDES:
            rp = rep.create.render_product(CAM_PATH.format(side), (pdet.WIDTH, pdet.HEIGHT))
            ann = rep.AnnotatorRegistry.get_annotator("rgb")
            ann.attach([rp])
            self.rps.append(rp)
            self.anns.append(ann)
        self.on, self.sums = None, [None] * len(self.rps)
        self.set(False)
        self.reset()

    def reset(self):
        self.seen, self.meas, self.yaw, self.frames, self.n, self.err, self.last = False, None, None, 0, 0, [], None

    def set(self, on):
        if on == self.on:
            return
        for rp in self.rps:
            rp.hydra_texture.set_updates_enabled(bool(on))
        self.on, self.frames, self.fresh = on, 0, [False] * len(self.rps)

    def cams(self):
        bp, bR = self.world.base_pose_R()
        return [(self.K, *pdet.camera_world(bp, bR, s)) for s in pdet.SIDES]

    def grab(self):
        import cv2

        out = []
        for ann in self.anns:
            d = np.asarray(ann.get_data())
            if d.ndim != 3 or d.shape[0] != pdet.HEIGHT:
                return None
            out.append(cv2.cvtColor(np.ascontiguousarray(d[..., :3]), cv2.COLOR_RGB2GRAY))
        return out

    def update(self, gt_center=None):
        """물리 step 뒤에 부른다. 켜져 있고 버릴 프레임이 지났으면 검출해 측정을 고친다. 이번에 유효 검출했으면 결과 dict."""
        if not self.on:
            return None
        self.frames += 1
        grays = self.grab()
        if grays is None:
            return None
        sums = [int(g[::8, ::8].astype(np.int64).sum()) for g in grays]
        self.fresh = [f or s != p or self.frames > CAM_STALE_MAX for f, s, p in zip(self.fresh, sums, self.sums)]
        self.sums = sums
        if self.frames <= CAM_DISCARD or not any(self.fresh):
            return None
        out = self.det([g if f else None for g, f in zip(grays, self.fresh)], self.cams())
        if out is None:
            return None
        self.meas, self.yaw, self.seen, self.last = out["center_w"], out["yaw_w"], True, out
        self.n += 1
        if gt_center is not None:
            self.err.append(np.asarray(out["center_w"]) - gt_center)
        return out


class YoloPerception(Perception):
    """Perception 과 같고 검출기만 YOLO (pick/yolo_detect.YoloCubeDetector, 태그 없는 큐브, 2026-12-14). 영상은 RGB 그대로 넘긴다."""

    def __init__(self, world, detector):
        super().__init__(world, None)  # render product + rgb 주석기 (태그 검출기는 쓰지 않는다)
        self.det = detector

    def grab(self):
        out = []
        for ann in self.anns:
            d = np.asarray(ann.get_data())
            if d.ndim != 3 or d.shape[0] != pdet.HEIGHT:
                return None
            out.append(np.ascontiguousarray(d[..., :3]))
        return out


def episode_from_row(table, row):
    """Isaac Lab CSV 한 행 (리셋 자세·목표, 학습 env 좌표) → world (베이스 x·y·yaw, 큐브 위치·yaw, 목표)."""
    f = {k: float(v) for k, v in row.items()}
    base = table.from_train_env(f["base_x"], f["base_y"], f["base_yaw"])
    cxy = table.to_world(np.array([f["cube_x"], f["cube_y"]]) - pg.TRAIN_TABLE_CENTER)
    gxy = table.to_world(np.array([f["goal_x"], f["goal_y"]]) - pg.TRAIN_TABLE_CENTER)
    return (base, np.array([cxy[0], cxy[1], f["cube_z"]]), pg.wrap(f["cube_yaw"] + table.yaw),
            np.array([gxy[0], gxy[1], f["goal_z"]]))


def reset_episode(world, base, cube, cube_yaw, q9, gains):
    """베이스 순간 이동 → 팔 자세 → 큐브 → 물리 1 step (링크 자세 갱신) → 팔·큐브를 다시 같은 값으로."""
    sc = world.scene
    world.set_gains(gains)
    for k in range(2):
        sc.teleport(*base, hold=False)
        world.snap(q9)
        world.place_cube(cube, cube_yaw)
        if k == 0:
            sc.step(0.0, 0.0, 0.0)


def new_gripper(policy):
    """정책의 그리퍼 규칙 (MLPPolicy.gripper_hysteresis) 을 따르는 새 상태. 다른 정책 객체 (시험용) 는 부호 규칙."""
    return policy.new_gripper() if hasattr(policy, "new_gripper") else pp.Gripper()


def new_arm_limiter(policy):
    """정책의 팔 목표 가속 한계 (v7 npz, 정책 주기 = 물리 1 step). 한계가 없는 정책·시험용 정책은 None."""
    return policy.new_arm_limiter(sb.DT) if hasattr(policy, "new_arm_limiter") else None


def new_handoff(policy):
    """정책의 넘겨받기 core (v8 npz, 정책 주기 = 물리 1 step). 넘겨받기가 없는 정책·시험용 정책은 None."""
    return policy.new_handoff(sb.DT) if hasattr(policy, "new_handoff") else None


def policy_step(world, policy, goal, last, perc=None, grip=None, limiter=None, core=None):
    """관측 → 정책 → 팔 목표. (관측, 정책 출력, 자른 행동, 보낸 목표 9). grip 은 그리퍼 상태 (없으면 부호 규칙).

    grip 에 들린 뒤 잠금 (lift_lock) 이 있으면 큐브 정답 중심 z 가 지금 탁자 위 반변 + lift_lock 보다 높은지를 넘긴다
    (학습 lock_lift_height = 탁자 0.72 + 반변 + 0.02 와 같은 문턱, 넘겨받기 held_now 와 같은 정답 자세).
    깊이 조건 잠금 (v7) 이면 손·큐브 정답 자세로 잰 쥐기 깊이·곧음 cos 도 넘긴다. limiter (v7) 가 있으면 팔 목표는 그 제한값이다.
    core (v8 넘겨받기) 가 있으면 정책 출력을 core 에 거친 행동을 보낸다 (자른 행동·다음 관측의 직전 행동도 그 값, Isaac Lab 과 같음).
    core 는 정책 관측만 본다 (손끝은 관측 관절의 FK, 큐브 z 는 탁자 0.72 위 정지 높이). 반환의 정책 출력은 core 전 값이다 (J2)."""
    obs = world.obs(goal, last, perc)
    raw = policy(obs)
    act = raw if core is None else core(np.asarray(obs, dtype=np.float64)[None], np.asarray(raw, dtype=np.float64)[None])[0]
    lifted, depth, cos = False, None, None
    if grip is not None and grip.lift_lock is not None:
        cp, cq = world.cube_pose()
        lifted = bool(cp[2] > world.table.height + pp.CUBE_HALF + grip.lift_lock)
        if grip.needs_grasp:
            depth, cos = pp.grasp_depth_cos(*world.hand_pose(), cp, pp.quat_matrix(cq))
    a, arm7, finger = pp.process_action(act, grip, lifted, depth, cos)
    if limiter is not None:
        arm7 = limiter(arm7)
    targets = np.concatenate([arm7, finger])
    world.set_targets(targets)
    return obs, raw, a, targets


def run_replay(world, policy, ep, steps):
    """P1a. 준비 자세에서 바로 정책 (학습 리셋과 같은 시작)."""
    base, cube, cube_yaw, goal = ep
    sc = world.scene
    reset_episode(world, base, cube, cube_yaw, READY9, "lab")
    sm = sc.SimulationManager
    t0, n0 = sm.get_simulation_time(), sm.get_num_physics_steps()
    b0 = np.array(sc.base_pose())
    last, obs_rec, act_rec = np.zeros(pp.ACT_DIM), [], []
    grip = new_gripper(policy)  # 에피소드마다 열림에서 시작 (학습 리셋)
    limiter = new_arm_limiter(policy)
    if limiter is not None:
        limiter.reset(READY9[:7])  # 학습 리셋처럼 준비 자세에서 속도 0
    core = new_handoff(policy)  # 새 core 는 첫 호출의 관측에서 시작한다 (학습 리셋)
    out = {"success": False, "lifted": False, "ended_early": False, "drift_mm": 0.0}
    for t in range(steps):
        obs, raw, last, _ = policy_step(world, policy, goal, last, grip=grip, limiter=limiter, core=core)
        if t <= TRAJ_STEPS:
            obs_rec.append(obs)
        if t < TRAJ_STEPS:
            act_rec.append(raw)
        sc.step(0.0, 0.0, 0.0)
        cp, _ = world.cube_pose()
        out["drift_mm"] = max(out["drift_mm"], 1000 * float(np.hypot(*(np.array(sc.base_pose()[:2]) - b0[:2]))))
        if cp[2] < DROP_Z:
            out["ended_early"] = True
            break
        up = cp[2] > LIFT_MIN
        out["success"] |= bool(up and np.linalg.norm(goal - cp) < GOAL_TOL)
        if t >= LIFT_COUNT_FROM:
            out["lifted"] |= bool(up and grip.closed)  # 그리퍼 명령이 닫힘 (부호 규칙이면 last[7] < 0 과 같다)
    out.update(steps=t + 1, sim_dt=(sm.get_simulation_time() - t0) / (t + 1), phys_steps=sm.get_num_physics_steps() - n0)
    return out, np.array(obs_rec), np.array(act_rec)


class ArmRunner:
    """팔 상태기계를 장면에서 한 물리 step 씩 돌린다 (batch run_fsm 과 ros 모드가 같이 쓴다).

    pre_step(t) 가 상태기계를 고치고 팔 게인·목표를 넣는다. 부르는 쪽이 장면을 한 step 진행한 뒤 post_step(t) 를 부른다.
    auto_stow 면 DONE 이 되자마자 되접기를 시작한다 (batch). 아니면 request_stow (ros 명령) 까지 DONE 에 머문다 (들고 있으면 정책 계속).
    perc 가 없으면 정답 TF (검출은 늘 있음), 있으면 실제 검출."""

    CLR_STATES = ("UNFOLD", "SETTLE", "RETRACT", "FOLD")

    def __init__(self, world, policy, steps, perc=None, auto_stow=True):
        self.world, self.policy, self.perc, self.auto_stow = world, policy, perc, auto_stow
        self.fsm = PickFsm(FsmCfg(policy_steps=steps))
        self.targets, self.last, self.active, self.m = world.stow9.copy(), np.zeros(pp.ACT_DIM), False, {}
        self.grip = new_gripper(policy)
        self.limiter = new_arm_limiter(policy)
        self.core = new_handoff(policy)

    @property
    def state(self):
        return self.fsm.state

    def start(self, t, goal):
        """STOWED 에서만. goal 은 들기 목표 (world)."""
        if self.perc is not None:
            self.perc.set(False)
            self.perc.reset()
        if not self.fsm.start(t):
            return False
        self.goal, self.t_start, self.t_settle = np.asarray(goal, dtype=float), t, None
        self.last, self.q_hold, self.prev_state, self.prev_arm, self.k = np.zeros(pp.ACT_DIM), None, None, None, 0
        self.grip.reset()  # 집기 에피소드는 열린 그리퍼에서 시작 (히스테리시스 상태가 앞 집기에서 넘어오지 않게)
        self.targets = self.world.stow9.copy()
        self.cube_ref = self.cube_at_policy = None
        self.clr = {s: [9.9, 9.9] for s in self.CLR_STATES}
        self.m = {"t_done": float("nan"), "t_stowed": float("nan"), "ended_early": False, "t_first_det": float("nan"), "started_blind": 0}
        self.active = True
        return True

    def request_stow(self, t):
        return self.fsm.request_stow(t)

    def pre_step(self, t):
        w, fsm, perc = self.world, self.fsm, self.perc
        q, qd = w.joint_state()
        cp, _ = w.cube_pose()
        up = cp[2] > LIFT_MIN
        inputs = dict(qd_max=float(np.abs(qd[:7]).max()), detected=True if perc is None else perc.seen,
                      success_now=bool(up and np.linalg.norm(self.goal - cp) < GOAL_TOL), lifted=bool(up))
        cmd = fsm.update(t, **inputs)
        if fsm.state == "DONE":
            if np.isnan(self.m["t_done"]):
                self.m["t_done"] = t - self.t_start
            if self.auto_stow:
                fsm.request_stow(t)
                cmd = fsm.update(t, **inputs)
        state, arm = fsm.state, cmd["arm"]
        if state == "STOWED":  # 되접기가 끝났다 (또는 시작 전)
            if self.active:
                self.m["t_stowed"] = t - self.t_start
                self.m["stow_err"] = float(np.abs(q[:7] - w.stow9[:7]).max())
                self.active = False
            if perc is not None:
                perc.set(False)
            w.set_gains("usd")
            self.targets = w.stow9.copy()
            w.set_targets(self.targets)
            self.prev_state = state
            return state
        if state == "SETTLE" and self.prev_state != "SETTLE":
            self.t_settle = t
        if state == "POLICY" and self.prev_state != "POLICY":
            self.cube_at_policy = cp.copy()
            self.m["started_blind"] += int(perc is not None and not perc.seen)
        if state == "RETRACT" and self.prev_state != "RETRACT":
            self.q_hold = self.targets.copy()
        self.prev_state = state
        if arm == "release" and self.prev_arm == "policy":
            # 정책 관절 목표 (준비 자세 + 0.5·행동, 행동은 ±10 까지) 는 실제 자세와 수 rad 떨어진 토크 명령 같은 값이라
            # 그대로 고정하면 팔이 계속 휘두른다. 놓기는 그 순간 실제 관절 각을 목표로 한다
            self.targets = np.concatenate([q[:7], self.targets[7:]])
        if arm == "policy" and self.prev_arm != "policy" and self.limiter is not None:
            self.limiter.reset(self.targets[:7])  # 정책 시작 = 직전 목표 (SETTLE 의 준비 자세) 에서 속도 0 (학습 리셋과 같은 뜻)
        if arm == "policy" and self.prev_arm != "policy" and self.core is not None:
            self.core.reset()  # 정책 시작 = 넘겨받기 처음 (APPROACH, 첫 호출의 관측 자세에서). HOLD·DONE 도 'policy' 라 그동안 core 가 계속 잡는다
        self.prev_arm = arm
        raw, phase = np.full(pp.ACT_DIM, np.nan), -1  # trace 의 정책 출력·넘겨받기 단계 (정책 밖이면 NaN·−1)
        w.set_gains("usd" if arm in ("stow", "unfold", "fold") else "lab")
        if arm == "unfold":
            self.targets = w.stow9 + cmd["frac"] * (READY9 - w.stow9)
        elif arm == "ready":
            self.targets = READY9.copy()
        elif arm == "policy":
            _, raw, self.last, self.targets = policy_step(w, self.policy, self.goal, self.last, perc, self.grip, self.limiter,
                                                          self.core)  # 실제로 보낸 목표
            phase = int(self.core.phase[0]) if self.core is not None else -1  # core 호출 뒤 단계 (Isaac Lab 기록과 같은 시점)
        elif arm == "release":
            self.targets = np.concatenate([self.targets[:7], [pp.FINGER_OPEN] * 2])
        elif arm == "retract":
            self.targets = self.q_hold + cmd["frac"] * (READY9 - self.q_hold)
            self.targets[7:] = pp.FINGER_OPEN
        elif arm == "fold":
            self.targets = READY9 + cmd["frac"] * (w.stow9 - READY9)
        else:
            self.targets = w.stow9.copy()
        if arm != "policy":
            w.set_targets(self.targets)
        # 행 31 열 = [t, 상태, 큐브 xyz, q 9, 보낸 목표 9, 자른 행동 8]. 넘겨받기 정책 (v8) 은 정책 출력 8·단계 1 을 더해 40 열이다 (jitter_metrics scene)
        self.trace_row = np.concatenate([[t, STATE_CODE[state]], cp, q, self.targets, self.last]
                                        + ([raw, [phase]] if self.core is not None else []))
        return state

    def post_step(self, t):
        w, perc, state = self.world, self.perc, self.fsm.state
        if perc is not None:  # 검출 (접은 자세)·정책·유지 동안 카메라를 켜고, 들린 동안과 그 밖에는 끈다
            # 펼치기·안정 (2.2 s) 동안은 팔이 시야를 지나갈 뿐이라 끈다 (렌더가 시간의 대부분, 측정은 DETECT 값을 유지)
            on = state in ("DETECT", "POLICY", "HOLD") and not w.cube_lifted()
            perc.set(on)
            if on and perc.update(gt_center=w.cube_pose()[0]) is not None and np.isnan(self.m["t_first_det"]):
                self.m["t_first_det"] = t - self.t_start  # 시작 (접은 자세 DETECT) 부터
        self.k += 1
        if self.k == 30:
            self.cube_ref = w.cube_pose()[0]
        if state in self.clr and self.k % 5 == 0:
            a, v = w.table_clearance()
            self.clr[state] = [min(self.clr[state][0], a), min(self.clr[state][1], v)]
        if w.cube_pose()[0][2] < DROP_Z and state in ("POLICY", "HOLD"):
            self.m["ended_early"] = True

    def result(self):
        out = dict(self.m)
        if self.perc is not None:
            e = np.array(self.perc.err).reshape(-1, 3)
            out.update(det_n=self.perc.n, det_err_rms_mm=1000 * float(np.sqrt((e**2).sum(1).mean())) if len(e) else float("nan"))
        r = self.fsm.result or {}
        out.update(success=bool(r.get("success")), held=bool(r.get("held")), reason=r.get("reason"),
                   cube_move_mm=1000 * float(np.linalg.norm(self.cube_at_policy - self.cube_ref))
                   if self.cube_at_policy is not None and self.cube_ref is not None else float("nan"),
                   **{f"clr_aabb_{s.lower()}": v[0] for s, v in self.clr.items()},
                   **{f"clr_pts_{s.lower()}": v[1] for s, v in self.clr.items()})
        return out


def run_fsm(world, policy, ep, steps, trace=None, perc=None):
    """P1b·P2. 접은 자세에서 상태기계 전체. 집기 결과 뒤 되접기까지."""
    base, cube, cube_yaw, goal = ep
    sc = world.scene
    sm = sc.SimulationManager
    if perc is not None:
        perc.set(False)
        perc.reset()
    reset_episode(world, base, cube, cube_yaw, world.stow9, "usd")
    runner = ArmRunner(world, policy, steps, perc, auto_stow=True)
    t_start = sm.get_simulation_time()
    runner.start(t_start, goal)
    while True:
        t = sm.get_simulation_time()
        if runner.pre_step(t) == "STOWED":
            break
        if trace is not None:
            trace.append(runner.trace_row)
        sc.step(0.0, 0.0, 0.0)
        runner.post_step(sm.get_simulation_time())
        if t - t_start > 60.0:
            raise RuntimeError(f"상태기계가 60 s 안에 끝나지 않았다 ({runner.state})")
    return runner.result()


STATE_CODE = {s: i for i, s in enumerate(("STOWED", "DETECT", "UNFOLD", "SETTLE", "POLICY", "HOLD", "DONE", "RELEASE", "RETRACT", "FOLD"))}


def run_batch(args, cfg, world, perc=None):
    with open(os.path.expanduser(args.replay)) as f:
        rows = list(csv.DictReader(f))[args.first:args.first + args.episodes]
    policy = world.use_policy(pp.MLPPolicy(cfg["policy"]["npz"], cfg["policy"].get("gripper_hysteresis"), cfg["policy"].get("arm_acc_limit")),
                              cfg["policy"].get("finger_force"))
    steps = args.steps or int(cfg["policy"]["steps"])
    jitter = np.random.default_rng(12345)  # --goal-jitter 진단용 (민감성 시험)
    os.makedirs(args.out, exist_ok=True)
    results, trajs, wall0 = [], [], time.perf_counter()
    for i, row in enumerate(rows):
        ep = episode_from_row(world.table, row)
        if args.goal_jitter:
            ep = ep[:3] + (ep[3] + jitter.uniform(-args.goal_jitter, args.goal_jitter, 3),)
        ok, info = pg.in_train_distribution(world.table, ep[0], ep[1][:2])
        w0 = time.perf_counter()
        if args.fsm:
            tr = [] if i < args.trace else None
            res = run_fsm(world, policy, ep, steps, tr, perc)
            if tr:
                np.save(os.path.join(args.out, f"trace_{i:03d}.npy"), np.array(tr))
        else:
            res, obs, act = run_replay(world, policy, ep, steps)
            trajs.append((obs, act))
        res.update(ep=i, env=int(row["env"]), lab_success=int(row["success"]), in_dist=int(ok), gap=info["gap"],
                   wall_s=time.perf_counter() - w0)
        results.append(res)
        if i % 10 == 0 or i == len(rows) - 1:
            n = len(results)
            print(f"[batch] {n}/{len(rows)} 성공 {sum(r['success'] for r in results)}/{n} (Isaac Lab {sum(r['lab_success'] for r in results)}/{n}) "
                  f"벽시계 {time.perf_counter() - wall0:.0f} s, 마지막 {res}", flush=True)
    keys = list(results[0].keys())
    with open(os.path.join(args.out, "episodes.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(results)
    if trajs:
        np.savez(os.path.join(args.out, "traj.npz"), obs=np.stack([o for o, _ in trajs]), act=np.stack([a for _, a in trajs]),
                 env=np.array([r["env"] for r in results]))
    summary = {"mode": ("fsm_detect" if perc is not None else "fsm") if args.fsm else "replay", "replay": args.replay,
               "first": args.first, "episodes": len(results),
               "steps": steps, "goal_jitter": args.goal_jitter,
               "success": float(np.mean([r["success"] for r in results])), "lab_success": float(np.mean([r["lab_success"] for r in results])),
               "wall_s": time.perf_counter() - wall0, "scenario": cfg}
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1, default=float)
    print(f"[batch] 끝. 성공 {100 * summary['success']:.1f}% (Isaac Lab 같은 에피소드 {100 * summary['lab_success']:.1f}%) → {args.out}", flush=True)


def run_probe(args, cfg, world, perc):
    """P2 탐침. G2 정차 자세에서 팔을 --probe-arm (stow = 접은 자세 USD 게인, 상태기계 DETECT 와 같음 / ready = 준비 자세 학습 게인)
    으로 두고 큐브를 시나리오 분포 자리에 차례로 두며 자리마다 --frames 프레임 검출한다.

    자리마다 본 여부, 프레임 검출률, 검출 물체 중심 3D 오차, 검출한 카메라에 투영한 정답 꼭짓점과 검출 꼭짓점 차 [px] 를 남긴다."""
    st, c = cfg["stop"], cfg["cube"]
    stop = pg.stop_pose_for(world.table, st["gap"], st["lateral"], st["heading_deg"])
    rng = np.random.default_rng(args.seed)
    sc = world.scene
    world.set_gains("lab" if args.probe_arm == "ready" else "usd")
    sc.teleport(*stop, hold=False)
    world.snap(READY9 if args.probe_arm == "ready" else world.stow9)
    for _ in range(120):
        sc.step(0.0, 0.0, 0.0)
    rows, wall0 = [], time.perf_counter()
    for i in range(args.episodes):
        xy, yaw = pg.sample_cube(rng, world.table, stop, tuple(c["radius"]), c["bearing_deg"], c["yaw_deg"])
        world.place_cube((xy[0], xy[1], world.table.height + pp.CUBE_HALF + c["drop"]), yaw)
        perc.set(False)
        for _ in range(30):  # 큐브 정착, 렌더도 새 자리로
            sc.step(0.0, 0.0, 0.0)
        perc.reset()
        perc.set(True)
        cp, cq = world.cube_pose()
        cube_R = rot_wxyz(np.array([cq[3], cq[0], cq[1], cq[2]]))
        gt_corners = pdet.tag_corners_world(cp, cube_R)
        dets, reproj, cams_used = 0, [], [0, 0]
        for _ in range(args.frames + CAM_DISCARD):
            sc.step(0.0, 0.0, 0.0)
            out = perc.update(gt_center=cp)
            if out is None:
                continue
            dets += 1
            K, pos, R = perc.cams()[out["cam"]]
            reproj.append(float(np.abs(out["corners"] - pdet.project(K, pos, R, gt_corners)[0]).max()))
            cams_used[out["cam"]] += 1
        e = np.array(perc.err).reshape(-1, 3)
        r, b = pg.cube_relation(*stop, cp[:2])
        rows.append({"pos": i, "cube_x": cp[0], "cube_y": cp[1], "yaw_deg": math.degrees(yaw), "radius": r, "bearing_deg": math.degrees(b),
                     "seen": int(dets > 0), "det_frames": dets, "frames": args.frames, "cam_left": cams_used[0], "cam_right": cams_used[1],
                     "err_rms_mm": 1000 * float(np.sqrt((e**2).sum(1).mean())) if dets else float("nan"),
                     "err_max_mm": 1000 * float(np.linalg.norm(e, axis=1).max()) if dets else float("nan"),
                     "reproj_max_px": max(reproj) if reproj else float("nan"), "_err": e, "_reproj": reproj})
        if i % 8 == 0 or i == args.episodes - 1:
            print(f"[probe] {i + 1}/{args.episodes} 본 자리 {sum(r['seen'] for r in rows)}, 벽시계 {time.perf_counter() - wall0:.0f} s, "
                  f"마지막 {({k: v for k, v in rows[-1].items() if not k.startswith('_')})}", flush=True)
    perc.set(False)
    os.makedirs(args.out, exist_ok=True)
    keys = [k for k in rows[0] if not k.startswith("_")]
    with open(os.path.join(args.out, "probe.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows([{k: r[k] for k in keys} for r in rows])
    e = np.vstack([r["_err"] for r in rows if r["seen"]]) if any(r["seen"] for r in rows) else np.zeros((0, 3))
    rp = np.array([v for r in rows for v in r["_reproj"]])
    summary = {"positions": len(rows), "seen_frac": float(np.mean([r["seen"] for r in rows])),
               "frame_det_rate": float(sum(r["det_frames"] for r in rows) / (len(rows) * args.frames)),
               "err_rms_mm": 1000 * float(np.sqrt((e**2).sum(1).mean())) if len(e) else None,
               "err_rms_xyz_mm": (1000 * np.sqrt((e**2).mean(0))).round(2).tolist() if len(e) else None,
               "reproj_p95_px": float(np.percentile(rp, 95)) if len(rp) else None, "reproj_max_px": float(rp.max()) if len(rp) else None,
               "cam_left": int(sum(r["cam_left"] for r in rows)), "cam_right": int(sum(r["cam_right"] for r in rows)),
               "frames": args.frames, "seed": args.seed, "arm": args.probe_arm, "wall_s": time.perf_counter() - wall0}
    with open(os.path.join(args.out, "probe_summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print(f"[probe] 끝 {summary}", flush=True)


ARM_ROS = {  # 팔 명령·상태 (범용 OmniGraph ROS 2 구독·발행, std_msgs/String). 상태 data 는 실행 중에 넣는다 (메시지 형식을 정한 뒤 생긴다)
    "create": [("ArmCmd", "isaacsim.ros2.bridge.ROS2Subscriber"), ("ArmCmdCount", "omni.graph.action.Counter"),
               ("ArmStatus", "isaacsim.ros2.bridge.ROS2Publisher")],
    "tick": ["ArmCmd", "ArmStatus"],
    "connect": [("ArmCmd.outputs:execOut", "ArmCmdCount.inputs:execIn")],
    "values": [("ArmCmd.inputs:topicName", "isaac/arm/command"), ("ArmCmd.inputs:messagePackage", "std_msgs"),
               ("ArmCmd.inputs:messageName", "String"), ("ArmStatus.inputs:topicName", "isaac/arm/status"),
               ("ArmStatus.inputs:messagePackage", "std_msgs"), ("ArmStatus.inputs:messageName", "String")],
}


class ArmRos:
    """/isaac/arm/command ("<seq> <명령> [인자]") 을 읽고 /isaac/arm/status (JSON) 를 낸다. 같은 tick 에 두 메시지가 오면 마지막 것만
    읽으므로 보내는 쪽은 상태의 seq 가 돌아올 때까지 다시 보낸다."""

    def __init__(self, ros):
        import omni.graph.core as og

        self.og, self.ros = og, ros
        self.count, self.last_count, self.seq = ros.attr("ArmCmdCount.outputs:count"), 0, -1

    def poll(self):
        """새 명령 (seq, 명령, 인자 목록) 또는 None. 같은 seq 다시 보내기는 None."""
        n = self.og.Controller.get(self.count)
        if n == self.last_count:
            return None
        self.last_count = n
        parts = str(self.og.Controller.get(self.ros.attr("ArmCmd.outputs:data"))).split()
        if len(parts) < 2 or not parts[0].lstrip("-").isdigit() or int(parts[0]) == self.seq:
            return None
        self.seq = int(parts[0])
        return self.seq, parts[1], parts[2:]

    def publish(self, status):
        try:
            self.og.Controller.set(self.ros.attr("ArmStatus.inputs:data"), json.dumps(status, ensure_ascii=False, default=float))
        except Exception:  # 첫 계산 전에는 data 입력이 없다
            pass


class Recorder:
    """영상용 3인칭 카메라 (로봇 뒤 1.6 m·왼쪽 1.2 m·위 1.5 m 에서 로봇 앞 0.8 m 를 본다) 렌더를 every 프레임마다 JPEG 로 남긴다 (--record)."""

    PATH = "/World/RecordCam"

    def __init__(self, out, every=2, size=(1280, 720)):
        import omni.replicator.core as rep
        import omni.usd
        from pxr import Gf, UsdGeom

        os.makedirs(out, exist_ok=True)
        stage = omni.usd.get_context().get_stage()
        cam = UsdGeom.Camera.Define(stage, self.PATH)
        cam.CreateFocalLengthAttr(14.0)
        cam.CreateHorizontalApertureAttr(20.955)
        cam.CreateVerticalApertureAttr(20.955 * size[1] / size[0])
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 100.0))
        xf = UsdGeom.Xformable(cam)
        self.t_op = xf.AddTranslateOp(precision=UsdGeom.XformOp.PrecisionDouble)
        self.q_op = xf.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble)
        self.rp = rep.create.render_product(self.PATH, size)
        self.ann = rep.AnnotatorRegistry.get_annotator("rgb")
        self.ann.attach([self.rp])
        self.out, self.every, self.k, self.n = out, every, 0, 0

    def step(self, scene):
        import cv2
        from pxr import Gf

        self.k += 1
        x, y, th = scene.base_pose()
        c, s = math.cos(th), math.sin(th)
        eye = np.array([x - 1.6 * c - 1.2 * s, y - 1.6 * s + 1.2 * c, 1.5])
        target = np.array([x + 0.8 * c, y + 0.8 * s, 0.6])
        z = (eye - target) / np.linalg.norm(eye - target)  # USD 카메라는 −z 를 본다
        xa = np.cross([0.0, 0.0, 1.0], z)
        xa /= np.linalg.norm(xa)
        q = pdet.mat_to_quat_wxyz(np.column_stack([xa, np.cross(z, xa), z]))
        self.t_op.Set(Gf.Vec3d(*map(float, eye)))
        self.q_op.Set(Gf.Quatd(*map(float, q)))
        if self.k % self.every:
            return
        d = np.asarray(self.ann.get_data())
        if d.ndim == 3 and d.size:
            cv2.imwrite(os.path.join(self.out, f"{self.n:06d}.jpg"), cv2.cvtColor(np.ascontiguousarray(d[..., :3]), cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 90])
            self.n += 1


def run_ros(args, cfg, world, perc=None):
    """A0·P3. manual_control 의 ROS 연동 루프 (키보드 우선, /isaac/cmd_vel, /isaac/teleport, 실시간 맞춤) 에 팔을 더한다.

    팔 명령. pick (STOWED 이고 베이스가 서 있을 때, 목표는 학습 규칙), stow (DONE 일 때 되접기), cube <seed> (STOWED 일 때 큐브를
    시나리오 분포에서 다시 놓기), test_key <키> <초> (인터록 시험용 키 누름 흉내).
    인터록 1층. 팔이 STOWED 가 아니면 cmd_vel·키보드·teleport·R 키를 무시하고 베이스 속도 목표를 0 으로 둔다."""
    scene = world.scene
    ros = scene.ros
    st, c = cfg["stop"], cfg["cube"]
    stop = pg.stop_pose_for(world.table, st["gap"], st["lateral"], st["heading_deg"])

    def place_cube(seed):
        xy, yaw = pg.sample_cube(np.random.default_rng(seed), world.table, stop, tuple(c["radius"]), c["bearing_deg"], c["yaw_deg"])
        world.place_cube((xy[0], xy[1], world.table.height + pp.CUBE_HALF + c["drop"]), yaw)
        print(f"[pick] 큐브 ({xy[0]:.3f}, {xy[1]:.3f}) yaw {math.degrees(yaw):+.1f}° (seed {seed}, 정차 {np.round(stop, 3).tolist()})",
              flush=True)

    if world.with_cube:
        place_cube(args.seed)
    start = (args.start[0], args.start[1], math.radians(args.start[2]))
    scene.teleport(*start)
    for _ in range(30):
        scene.step(0.0, 0.0, 0.0)
    scene.arm_report()
    teleop = sb.KeyboardTeleop(args, help_text=__doc__)
    if not args.headless:
        teleop.overview_window = scene.setup_overview()
    arm = ArmRos(ros) if (ros is not None and world.with_cube) else None
    runner = ArmRunner(world, world.use_policy(pp.MLPPolicy(cfg["policy"]["npz"], cfg["policy"].get("gripper_hysteresis"),
                                                            cfg["policy"].get("arm_acc_limit")), cfg["policy"].get("finger_force")),
                       int(cfg["policy"]["steps"]), perc, auto_stow=False) if arm else None
    goal_rng = np.random.default_rng(args.seed + 1000)
    rec = Recorder(args.record) if args.record else None
    note, key_until = "", 0.0
    sm = scene.SimulationManager
    x0, y0, th0 = scene.base_pose()
    print(f"[pick_scene] ready map={args.map} spawn=({x0:.2f}, {y0:.2f}, {math.degrees(th0):.0f}deg) "
          f"root=({scene.sx:.2f}, {scene.sy:.2f}) table={world.with_table} cube={world.with_cube} arm={'ros' if arm else 'off'} "
          f"detect={perc is not None}", flush=True)
    hud_t, dt = 0.0, sb.DT
    next_wall = time.perf_counter()
    while scene.app.is_running():
        t = sm.get_simulation_time()
        busy = runner is not None and runner.state != "STOWED"
        new = arm.poll() if arm else None
        if new is not None:
            seq, name, rest = new
            v = sb.to_np(scene.robot.get_dof_velocities(dof_indices=scene.base_idx))[0]
            if name == "pick" and not busy and np.abs(v).max() < 0.005:
                goal = pp.sample_goal(goal_rng, world.cube_pose()[0])
                runner.start(t, goal)
                note = f"pick 시작 (seq {seq})"
            elif name == "pick":
                note = f"pick 거절 (seq {seq}): " + ("팔이 이미 움직임" if busy else f"베이스가 움직임 {np.abs(v).max():.4f}")
            elif name == "stow":
                note = f"stow (seq {seq}) " + ("시작" if runner.request_stow(t) else f"거절 (상태 {runner.state})")
            elif name == "cube" and not busy:
                place_cube(int(rest[0]) if rest else args.seed)
                note = f"큐브 다시 놓음 (seq {seq})"
            elif name == "test_key" and len(rest) == 2:
                teleop.pressed, key_until = {rest[0].upper()}, t + float(rest[1])
                note = f"키 {rest[0]} {rest[1]} s 누름 흉내 (seq {seq})"
            else:
                note = f"명령 무시 (seq {seq}): {name} {rest} (상태 {runner.state})"
            print(f"[arm] {note}", flush=True)
        if key_until and t >= key_until:
            teleop.pressed, key_until = set(), 0.0
        busy = runner is not None and runner.state != "STOWED"
        if teleop.reset_requested:  # R 키 = 시작 자세로 (팔을 쓰는 동안은 무시)
            if not busy:
                scene.teleport(*start)
            teleop.reset_requested = False
        tp = ros.teleport_request() if ros is not None else None
        if tp is not None:
            if busy:
                print(f"[arm] 팔을 쓰는 중이라 teleport ({tp[0]:+.2f}, {tp[1]:+.2f}) 무시", flush=True)
            else:
                scene.teleport(*tp)
                print(f"[ros2] teleport → ({tp[0]:+.2f}, {tp[1]:+.2f}, {math.degrees(tp[2]):+.1f}deg)", flush=True)
        cmd, src = teleop.command(), "key"
        if not any(cmd) and "SPACE" not in teleop.pressed:  # 키보드로 운전하지 않을 때만 ROS 명령을 쓴다
            ros_cmd = ros.command() if ros is not None else None
            cmd, src = (ros_cmd, "ros") if ros_cmd is not None else ((0.0, 0.0, 0.0), "-")
        if busy:  # 인터록 1층
            cmd, src = (0.0, 0.0, 0.0), f"arm({src})"
        if runner is not None and runner.active:
            runner.pre_step(t)
        scene.step(*cmd)
        if runner is not None and runner.active:
            runner.post_step(sm.get_simulation_time())
        if rec is not None:
            rec.step(scene)
        if arm is not None:
            cp = world.cube_pose()[0]
            arm.publish({"seq": arm.seq, "state": runner.state, "active": runner.active, "t": sm.get_simulation_time(),
                         "result": runner.fsm.result, "m": {k: v for k, v in runner.m.items()}, "cube": cp.tolist(),
                         "seen": None if perc is None else perc.seen, "note": note})
        if teleop.follow:
            scene.follow_camera()
        hud_t += dt
        if hud_t >= 0.5:
            hud_t = 0.0
            x, y, th = scene.base_pose()
            gap = f" table_gap={pg.footprint_table_distance(world.table, x, y, th):.3f}" if world.with_table else ""
            state = f" arm={runner.state}" if runner is not None else ""
            print(f"[hud] pose=({x:+.2f}, {y:+.2f}, {math.degrees(th):+6.1f}deg) cmd=({cmd[0]:+.2f}, {cmd[1]:+.2f}, {cmd[2]:+.2f}) "
                  f"src={src} arm_err={scene.arm_error():.5f}{gap}{state}", flush=True)
        next_wall += dt  # 실시간 맞추기 (manual_control 과 같음)
        delay = next_wall - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        else:
            next_wall = time.perf_counter()


def main():
    parser = argparse.ArgumentParser(description="병원 '가서 집기' 장면 앱")
    sb.add_scene_args(parser)
    parser.add_argument("--mode", choices=("batch", "ros", "probe"), default="batch")
    parser.add_argument("--scenario", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "config", "pick_g2.yaml"))
    parser.add_argument("--replay", help="batch. Isaac Lab 평가 CSV (rb_rollout REPLAY_COLS 와 goal 열)")
    parser.add_argument("--first", type=int, default=0, help="batch. 재생 시작 행")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--fsm", action="store_true", help="batch. 접은 자세에서 상태기계 전체 (P1b)")
    parser.add_argument("--detect", action="store_true", help="batch --fsm. 정답 TF 대신 마스트 카메라 실제 태그 검출 (P2)")
    parser.add_argument("--frames", type=int, default=30, help="probe. 자리마다 검출할 프레임 수")
    parser.add_argument("--probe-arm", choices=("stow", "ready"), default="stow",
                        help="probe. 팔 자세 (stow = 상태기계 DETECT 와 같은 접은 자세, ready = 준비 자세, 첫 판)")
    parser.add_argument("--base-drive", choices=("drive", "lab", "lock"), default="lab",
                        help="팔을 학습 게인으로 쓰는 동안 베이스 가상 관절 감쇠·힘 (lab = 학습 값, drive = 주행 값 그대로, 진단용)")
    parser.add_argument("--base-friction", type=float, default=0.1,
                        help="--base-drive lab 일 때 x·y 가상 관절 마찰 (학습 USD 0.1, 0 이면 P1a v2 재현)")
    parser.add_argument("--root", choices=("stop", "spawn"), default="stop",
                        help="관절 뿌리 (가상 관절 원점) 자리. stop = 시나리오 정차 자세 (학습처럼 팔을 쓸 때 관절 변위가 작다), "
                             "spawn = --spawn (manual_control 과 같음). stop 이면 시작 때 --spawn 으로 순간 이동한다")
    parser.add_argument("--trace", type=int, default=0, help="batch --fsm. 처음 이만큼 에피소드의 step 별 상태를 trace_*.npy 로 (디버그)")
    parser.add_argument("--steps", type=int, default=0, help="batch. 정책 step 수 (0 이면 시나리오 값). 짧은 진단용")
    parser.add_argument("--goal-jitter", type=float, default=0.0,
                        help="batch. 목표 xyz 에 U(±이 값) [m] 을 더한다 (재생 입력 반올림 크기의 민감성 진단)")
    parser.add_argument("--out", default=os.path.expanduser("~/Jazzy/Isaac/logs/pick/p1/run"))
    parser.add_argument("--no-table", action="store_true", help="ros. 탁자·큐브를 두지 않는다 (NDT 기준선)")
    parser.add_argument("--table-shape", choices=("solid", "legs"), default=None,
                        help="탁자 모양 (기본은 시나리오 table.shape). solid 는 P1a·P1b·A0 첫 판과 같은 통짜")
    parser.add_argument("--no-cube", action="store_true", help="ros. 큐브를 두지 않는다 (A0 탁자만)")
    parser.add_argument("--seed", type=int, default=0, help="ros. 큐브 자리 무작위 seed")
    parser.add_argument("--record", default=None, help="ros. 3인칭 카메라 영상을 이 폴더에 JPEG 로 (2 프레임마다, 30 fps)")
    args, _ = parser.parse_known_args()
    if args.lidar and not args.ros2:
        parser.error("--lidar 는 --ros2 와 함께 쓴다 (점군을 ROS 2 로 낸다)")
    if args.mode == "batch" and not args.replay:
        parser.error("batch 는 --replay 가 필요하다")
    if args.detect and args.mode == "batch" and not args.fsm:
        parser.error("batch 의 --detect 는 --fsm 과 함께 쓴다")
    args.out = os.path.expanduser(args.out)
    cfg = load_scenario(args.scenario)

    app = sb.create_app(args)
    cameras = args.detect or args.mode == "probe"  # ros 모드에서 --detect 면 실제 검출로 집는다
    world = PickWorld(cfg, table=not args.no_table, cube=args.mode in ("batch", "probe") or not args.no_cube, cameras=cameras)
    world.arm_base_friction = args.base_friction
    world.table_shape = args.table_shape
    args.start = tuple(args.spawn)  # 시작 자세 (x, y, yaw deg)
    if args.root == "stop":
        st = cfg["stop"]
        sx, sy, _ = pg.stop_pose_for(world.table, st["gap"], st["lateral"], st["heading_deg"])
        args.spawn = [sx, sy, 0.0]
    scene = sb.Scene(app, args, dt=sb.DT, before_play=world.before_play,
                     extra_ros=ARM_ROS if args.mode == "ros" and world.with_cube else None)
    world.attach(scene)
    world.base_for_arm = args.base_drive
    perc = Perception(world, pdet.load_marker_detect(cfg["perception"]["marker_detect"])) if cameras else None
    try:
        if args.mode == "batch":
            run_batch(args, cfg, world, perc)
        elif args.mode == "probe":
            run_probe(args, cfg, world, perc)
        else:
            run_ros(args, cfg, world, perc)
    finally:
        scene.close()


if __name__ == "__main__":
    main()
