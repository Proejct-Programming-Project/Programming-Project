# USD 장면을 Isaac Sim 창에 띄우고 장면 전체가 보이는 비스듬한 조감 시점에 카메라를 둔다 (보기 전용, 물리·ROS 없음)
"""실행 (Isaac Sim python, GPU 를 쓴다):
    ~/Jazzy/Isaac/IsaacSim_6.1.0/python.sh view_usd.py --usd <장면.usd|.usda> [--frame <prim 경로>] [--eye X Y Z --target X Y Z] [--remote]

--remote 는 Isaac 의 Python Server (isaacsim.code_editor.python_server, 127.0.0.1:8226) 를 켠다. 그러면 떠 있는 창에
파이썬을 보내 장면을 고칠 수 있다 (클라이언트 IsaacSim_6.1.0/skills/isaac-sim-remote/scripts/isaacsim_send.py, 이 컴퓨터 안에서만).

조명은 장면 파일의 것을 쓴다. 조명이 하나도 없는 장면을 열면 Kit 이 기본 조명 리그를 켜고 배경은 검다. 열고 나서 넣은 조명은
쓰이지 않으므로 하늘·땅은 make_site.py 로 장면 파일에 넣는다.
화면 조작 (Kit 기본). Alt+왼쪽 끌기 회전, 가운데 끌기 이동, 휠 앞뒤, 오른쪽 누른 채 W·A·S·D·Q·E 비행 (누른 동안 휠로 속도),
Stage 창에서 prim 을 고르고 F 를 누르면 그 prim 에 맞춘다. 창을 닫으면 끝난다.
"""
import argparse
import os


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--usd", required=True, help="열 USD 파일")
    ap.add_argument("--frame", default=None, help="카메라를 맞출 prim 경로 (기본은 장면 전체)")
    ap.add_argument("--eye", type=float, nargs=3, default=None, help="카메라 위치 (기본은 맞출 범위에서 계산)")
    ap.add_argument("--target", type=float, nargs=3, default=None, help="바라볼 점 (기본은 맞출 범위 가운데)")
    ap.add_argument("--remote", action="store_true", help="Python Server (127.0.0.1:8226) 를 켜 원격으로 장면을 고칠 수 있게 한다")
    return ap.parse_args()


def main():
    args = parse()
    path = os.path.abspath(os.path.expanduser(args.usd))
    if not os.path.isfile(path):
        raise SystemExit(f"USD 파일이 없다: {path}")

    from isaacsim import SimulationApp

    app = SimulationApp({"headless": False})
    if args.remote:
        from isaacsim.core.experimental.utils.app import enable_extension

        enable_extension("isaacsim.code_editor.python_server")  # .ui (표시) 확장은 SimulationApp 에서 이벤트 루프가 없어 시작에 실패한다
    import omni.usd
    from isaacsim.core.rendering_manager import ViewportManager
    from pxr import Gf, Usd, UsdGeom

    ctx = omni.usd.get_context()
    if not ctx.open_stage(path):
        app.close()
        raise SystemExit(f"열 수 없다: {path}")
    for _ in range(10):
        app.update()
    stage = ctx.get_stage()

    framed = stage.GetPrimAtPath(args.frame) if args.frame else stage.GetPseudoRoot()
    if not framed.IsValid():
        app.close()
        raise SystemExit(f"맞출 prim 이 없다: {args.frame}")
    rng = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]) \
        .ComputeWorldBound(framed).ComputeAlignedRange()
    lo, hi = rng.GetMin(), rng.GetMax()
    size = hi - lo
    reach = max(size[0], size[1], 10.0)
    target = args.target or [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]]
    # 남쪽 (-y) 에서 조금 서쪽으로 비껴, 장면 가로 크기만큼 떨어져 35° 쯤 내려다본다
    eye = args.eye or [target[0] - 0.35 * reach, target[1] - 0.75 * reach, target[2] + 0.6 * reach]

    camera = ViewportManager.get_camera("Viewport")
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        # 실내로 들어가도 가까운 벽이 잘리지 않고, 멀리서도 장면 전체가 보이게
        camera.GetClippingRangeAttr().Set(Gf.Vec2f(0.05, 20.0 * reach))
    ViewportManager.set_camera_view(camera, eye=eye, target=target)
    print(f"[view] {path}", flush=True)
    print(f"[view] 범위 min ({lo[0]:.1f}, {lo[1]:.1f}, {lo[2]:.1f}) max ({hi[0]:.1f}, {hi[1]:.1f}, {hi[2]:.1f}) m, "
          f"카메라 eye {[round(v, 1) for v in eye]} → target {[round(v, 1) for v in target]}", flush=True)
    if args.remote:
        print("[view] Python Server 127.0.0.1:8226 켜짐", flush=True)
    print("[view] 준비 끝. 창을 닫으면 끝난다", flush=True)
    while app.is_running():
        app.update()
    app.close()


if __name__ == "__main__":
    main()
