# FBX·OBJ 모델을 Isaac Sim USD 로 바꾸고 단위·위 축을 바로잡는 감싸개 USD 를 만든다 (모델 파일은 git 에 넣지 않는다)
"""실행 (Isaac Sim python, GPU 를 쓴다):
    ~/Jazzy/Isaac/IsaacSim_6.1.0/python.sh convert_asset.py --input <모델.fbx|.obj> --out-dir <폴더> [--name 이름] [--scale 0.0254] [--rot-x 0]

변환기에는 단위·축을 바꾸지 말라고 하고 원좌표 그대로 <이름>_raw.usd 로 내보낸다. 파일 머리의 단위·위 축 표기가 실제 정점과
다를 수 있어서다 (CGTrader 병원 FBX 는 머리에 'Y-up·cm' 라 적혔지만 정점은 SketchUp 의 Z-up·인치다. 같은 모델의 OBJ 머리는
'File units = inches' 이고 정점 값이 FBX 와 같다). 감싸개 <이름>.usda (미터·Z-up) 의 /World/<이름> 이 raw 를 참조하며
--rot-x 와 --scale 을 건다. raw·감싸개의 메시·삼각형·재질 수와 범위를 찍는다.
"""
import argparse
import asyncio
import os
import time


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="FBX·OBJ 파일")
    ap.add_argument("--out-dir", required=True, help="출력 폴더 (없으면 만든다)")
    ap.add_argument("--name", default=None, help="출력 파일·prim 이름 (기본은 입력 파일 이름)")
    ap.add_argument("--scale", type=float, default=1.0, help="원좌표 한 단위의 미터 값 (인치 0.0254, cm 0.01)")
    ap.add_argument("--rot-x", type=float, default=0.0, help="X 축 회전 (도). 정점이 Y-up 이면 90")
    ap.add_argument("--force", action="store_true", help="raw USD 가 있어도 다시 변환한다")
    return ap.parse_args()


async def convert(src, dst):
    import omni.kit.asset_converter as conv

    ctx = conv.AssetConverterContext()
    ctx.ignore_animations = ctx.ignore_camera = ctx.ignore_light = True  # 조명·카메라는 보는 쪽에서 둔다
    ctx.single_mesh = True  # 하위 USD 로 쪼개지 않고 한 파일에
    ctx.use_meter_as_world_unit = False  # 단위·축은 감싸개에서 맞춘다 (위 설명)
    ctx.convert_fbx_to_y_up = ctx.convert_fbx_to_z_up = False
    last = [-1]

    def progress(step, total):
        tenth = int(10 * step / max(total, 1))
        if tenth != last[0]:
            last[0] = tenth
            print(f"[convert] {10 * tenth}%", flush=True)

    task = conv.get_instance().create_converter_task(src, dst, progress, ctx)
    ok = await task.wait_until_finished()
    if not ok:
        print(f"[convert] 실패 status={task.get_status()} {task.get_error_message()}", flush=True)
    return ok


def stats(path, label):
    import numpy as np
    from pxr import Usd, UsdGeom, UsdShade

    st = Usd.Stage.Open(path)
    n_mesh = n_tri = n_mat = 0
    for p in st.Traverse():
        if p.IsA(UsdGeom.Mesh):
            n_mesh += 1
            counts = UsdGeom.Mesh(p).GetFaceVertexCountsAttr().Get()
            if counts is not None and len(counts):
                n_tri += int(np.sum(np.asarray(counts) - 2))
        elif p.IsA(UsdShade.Material):
            n_mat += 1
    root = st.GetDefaultPrim()
    ops = [(op.GetOpName(), op.Get()) for op in UsdGeom.Xformable(root).GetOrderedXformOps()] if root else []
    rng = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]) \
        .ComputeWorldBound(st.GetPseudoRoot()).ComputeAlignedRange()
    lo, hi = rng.GetMin(), rng.GetMax()
    print(f"[{label}] {path}", flush=True)
    print(f"[{label}] metersPerUnit={UsdGeom.GetStageMetersPerUnit(st)} upAxis={UsdGeom.GetStageUpAxis(st)} "
          f"defaultPrim={root.GetPath() if root else None} 변환={ops}", flush=True)
    print(f"[{label}] 메시 {n_mesh}, 삼각형 {n_tri:,}, 재질 {n_mat}", flush=True)
    print(f"[{label}] 범위 min ({lo[0]:.3f}, {lo[1]:.3f}, {lo[2]:.3f}) max ({hi[0]:.3f}, {hi[1]:.3f}, {hi[2]:.3f}) "
          f"크기 ({hi[0] - lo[0]:.3f}, {hi[1] - lo[1]:.3f}, {hi[2] - lo[2]:.3f})", flush=True)


def write_wrapper(raw, out, name, scale, rot_x):
    from pxr import Gf, Usd, UsdGeom

    if os.path.exists(out):
        os.remove(out)  # 감싸개는 인자대로 매번 새로 쓴다
    st = Usd.Stage.CreateNew(out)
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    world = UsdGeom.Xform.Define(st, "/World")
    st.SetDefaultPrim(world.GetPrim())
    # 단위·축은 /World/<이름> 에 걸고 raw 는 그 아래 model 이 참조한다. raw 의 /World 가 이미 xformOp
    # (translate·rotateXYZ·scale) 를 가져서, 참조한 prim 에 같은 op 를 더하면 'already exists' 로 실패한다
    model = UsdGeom.Xform.Define(st, f"/World/{name}")
    if rot_x:
        model.AddRotateXOp().Set(rot_x)
    model.AddScaleOp().Set(Gf.Vec3f(scale, scale, scale))
    ref = UsdGeom.Xform.Define(st, f"/World/{name}/model")
    ref.GetPrim().GetReferences().AddReference("./" + os.path.basename(raw))
    st.GetRootLayer().Save()


def main():
    args = parse()
    src = os.path.abspath(os.path.expanduser(args.input))
    out_dir = os.path.abspath(os.path.expanduser(args.out_dir))
    if not os.path.isfile(src):
        raise SystemExit(f"입력 파일이 없다: {src}")
    os.makedirs(out_dir, exist_ok=True)

    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True})
    from isaacsim.core.experimental.utils.app import enable_extension
    from pxr import Tf

    enable_extension("omni.kit.asset_converter")
    app.update()
    name = Tf.MakeValidIdentifier(args.name or os.path.splitext(os.path.basename(src))[0])
    raw = os.path.join(out_dir, f"{name}_raw.usd")
    wrap = os.path.join(out_dir, f"{name}.usda")
    if args.force or not os.path.exists(raw):
        t0 = time.time()
        ok = asyncio.get_event_loop().run_until_complete(convert(src, raw))
        print(f"[convert] {'완료' if ok else '실패'} {time.time() - t0:.0f} s → {raw}", flush=True)
        if not ok:
            app.close()
            raise SystemExit(1)
    else:
        print(f"[convert] 이미 있어 건너뛴다 (--force 로 다시): {raw}", flush=True)
    stats(raw, "raw")
    write_wrapper(raw, wrap, name, args.scale, args.rot_x)
    stats(wrap, "wrap")
    app.close()


if __name__ == "__main__":
    main()
