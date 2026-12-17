# 장애물 촬영의 사람 자산 (Reallusion 골격, 기본 자세는 T자) 에 팔을 내린 서 있기 정지 애니메이션 (UsdSkel) 을 사람마다 만든다 (Kit 없음, pxr 만)
"""실행: CUDA_VISIBLE_DEVICES="" ~/Jazzy/Isaac/IsaacSim_6.1.0/python.sh obstacles/make_person_pose.py --root ~/Jazzy/Isaac/assets/site_lib_obs \\
        --chars Isaac/People/Characters/F_Medical_01/F_Medical_01.usd ... [--down-deg 78] [--fwd-deg 8]

Isaac 사람 자산은 모두 Reallusion 골격 (RL_BoneRoot/…) 이라 Isaac 동작 애니메이션 (Root/Pelvis/… 골격) 과 관절 이름이 맞지 않는다
(2026-11-29 확인, 공통 관절 0). 그래서 기본 자세에서 위팔 두 관절만 돌린 정지 SkelAnimation 을 직접 만든다.
- 위팔 world 방향 (위팔 → 아래팔 관절) 을 '아래로 down-deg + 앞으로 fwd-deg' 로 돌린다. 앞 = 두 발 가운데에서 발끝 쪽 수평 방향.
- 관절 local 회전 = 부모 world 회전⁻¹ · Δ · 부모 world 회전 · 기존 local 회전 (관절 위치는 그대로, 어깨를 축으로 돈다).
- 애니메이션은 두 관절만 가진다 (나머지 관절은 기본 자세). 사람마다 뼈 길이가 달라 파일을 따로 쓴다: <root>/Isaac/People/Poses/<이름>_<suffix>.usda.
"""
import argparse
import math
import os

import numpy as np


def rot_between(a, b):
    """단위 벡터 a 를 b 로 돌리는 회전 행렬 (로드리게스)."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(np.dot(a, b))
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * (1.0 / (1.0 + c))


def target_dir(side_sign, fwd, up, down_deg, fwd_deg):
    """팔 목표 방향 (골격 공간). 수직 아래에서 옆으로 (90 − down) °, 앞으로 fwd °. up 은 엉덩이 → 머리 방향."""
    side = np.cross(fwd, up) * side_sign  # 오른쪽 +
    out = math.radians(90.0 - down_deg)
    d = -np.asarray(up) * math.cos(out) + math.sin(out) * side
    d = d / np.linalg.norm(d)
    f = math.radians(fwd_deg)
    return d * math.cos(f) + fwd * math.sin(f)


def make(char_path, out_path, down_deg, fwd_deg):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdSkel, Vt

    st = Usd.Stage.Open(char_path)
    sk = UsdSkel.Skeleton([p for p in st.Traverse() if p.IsA(UsdSkel.Skeleton)][0])
    joints = [str(j) for j in sk.GetJointsAttr().Get()]
    rest = [np.array(m).T for m in sk.GetRestTransformsAttr().Get()]  # USD 행벡터 행렬 → 열벡터 규약
    topo = UsdSkel.Topology(sk.GetJointsAttr().Get())
    parents = list(topo.GetParentIndices())
    world = [None] * len(joints)
    for i in range(len(joints)):
        world[i] = rest[i] if parents[i] < 0 else world[parents[i]] @ rest[i]
    pos = {j: world[i][:3, 3] for i, j in enumerate(joints)}

    def find(name):
        hits = [j for j in joints if j.split("/")[-1] == name]
        if not hits:
            raise SystemExit(f"{char_path}: 관절 {name} 없음")
        return hits[0]

    l_up, r_up = find("L_Upperarm"), find("R_Upperarm")
    l_fo, r_fo = find("L_Forearm"), find("R_Forearm")
    feet = [find(n) for n in ("L_Foot", "R_Foot")]
    toes = [find(n) for n in ("L_ToeBase", "R_ToeBase")]
    up_v = pos[find("Head")] - pos[find("Hip")]  # 골격 공간의 위 (리깅 축과 무관하게)
    up_v /= np.linalg.norm(up_v)
    fwd = np.mean([pos[t] for t in toes], 0) - np.mean([pos[f] for f in feet], 0)
    fwd -= np.dot(fwd, up_v) * up_v
    fwd /= np.linalg.norm(fwd)
    side_of = {}
    for up in (l_up, r_up):  # 어깨가 몸 가운데에서 어느 쪽인지로 옆 방향 부호
        right = np.cross(fwd, up_v)
        side_of[up] = 1.0 if np.dot(pos[up] - np.mean([pos[l_up], pos[r_up]], 0), right) > 0 else -1.0
    out_joints, rots, trans, scales = [], [], [], []
    report = {}
    for up, fo in ((l_up, l_fo), (r_up, r_fo)):
        i = joints.index(up)
        d0 = pos[fo] - pos[up]
        d1 = target_dir(side_of[up], fwd, up_v, down_deg, fwd_deg) * np.linalg.norm(d0)
        delta = rot_between(d0, d1)
        pw = world[parents[i]][:3, :3]
        lr = rest[i][:3, :3]
        new_local = np.linalg.inv(pw) @ delta @ pw @ lr
        q = Gf.Matrix3d(*new_local.T.flatten().tolist()).ExtractRotation().GetQuat()  # 행벡터 규약으로 되돌림
        out_joints.append(up)
        rots.append(Gf.Quatf(q))
        trans.append(Gf.Vec3f(*rest[i][:3, 3].tolist()))
        s = [float(np.linalg.norm(rest[i][:3, k])) for k in range(3)]
        scales.append(Gf.Vec3h(*s))
        below = lambda d: round(math.degrees(math.asin(float(np.dot(-d, up_v)) / np.linalg.norm(d))), 1)  # noqa: E731
        report[up.split("/")[-1]] = {"before_deg_below_horizontal": below(d0), "after_deg_below_horizontal": below(d1)}
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    out = Usd.Stage.CreateNew(out_path)
    anim = UsdSkel.Animation.Define(out, "/Pose")
    out.SetDefaultPrim(anim.GetPrim())
    anim.CreateJointsAttr(Vt.TokenArray(out_joints))
    anim.CreateRotationsAttr(Vt.QuatfArray(rots))
    anim.CreateTranslationsAttr(Vt.Vec3fArray(trans))
    anim.CreateScalesAttr(Vt.Vec3hArray(scales))
    out.GetRootLayer().Save()
    return report, Sdf


def check(char_path, pose_path):
    """사람에 자세를 묶고 손이 어깨보다 얼마나 아래로 왔는지 (UsdSkel 로 계산, Kit 없음)."""
    from pxr import Usd, UsdSkel

    st = Usd.Stage.CreateInMemory()
    c = st.DefinePrim("/Char")
    c.GetReferences().AddReference(char_path)
    a = st.DefinePrim("/Pose")
    a.GetReferences().AddReference(pose_path)
    sk_prim = [p for p in Usd.PrimRange(c) if p.IsA(UsdSkel.Skeleton)][0]
    UsdSkel.BindingAPI.Apply(sk_prim).CreateAnimationSourceRel().SetTargets([a.GetPath()])
    cache = UsdSkel.Cache()
    root = [p for p in Usd.PrimRange(c) if p.IsA(UsdSkel.Root)][0]
    cache.Populate(UsdSkel.Root(root), Usd.TraverseInstanceProxies())
    q = cache.GetSkelQuery(UsdSkel.Skeleton(sk_prim))
    names = [str(j) for j in q.GetJointOrder()]
    xf = q.ComputeJointSkelTransforms(Usd.TimeCode.Default())
    p = {n.split("/")[-1]: [float(v) for v in xf[i].ExtractTranslation()] for i, n in enumerate(names)}
    up = np.array(p["Head"]) - np.array(p["Hip"])
    up /= np.linalg.norm(up)
    return {s: round(float(np.dot(np.array(p[f"{s}_Upperarm"]) - np.array(p[f"{s}_Hand"]), up)), 3) for s in ("L", "R")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--chars", nargs="+", required=True)
    ap.add_argument("--down-deg", type=float, default=78.0)
    ap.add_argument("--fwd-deg", type=float, default=8.0)
    ap.add_argument("--suffix", default="stand", help="출력 이름 <사람>_<suffix>.usda (자세 종류)")
    a = ap.parse_args()
    root = os.path.expanduser(a.root)
    for rel in a.chars:
        f = os.path.join(root, rel)
        name = os.path.splitext(os.path.basename(f))[0]
        out = os.path.join(root, "Isaac", "People", "Poses", f"{name}_{a.suffix}.usda")
        rep, _ = make(f, out, a.down_deg, a.fwd_deg)
        drop = check(f, out)
        print(f"POSE {rel} -> {os.path.relpath(out, root)} {rep} 손이 어깨보다 아래 [skel 단위] {drop}", flush=True)


if __name__ == "__main__":
    main()
