# 병원 부지에서 Ridgeback+Franka 가 시험 경로 (입구 → 순환로 한 바퀴 → 입구) 를 순수 추종으로 달리는지 보는 장면 앱 (CSV·요약·영상)
"""실행 (Isaac Sim python, GPU 를 쓴다. 결과는 --out 폴더):
    ~/Jazzy/Isaac/IsaacSim_6.1.0/python.sh site_drive.py --paths <site/paths.npz> --out <폴더> [--record] [--headless]
    연기 (경로를 즉석에서 만든다): --smoke X Y YAW_DEG LEN R   (직선 LEN m 뒤 반경 R 의 왼쪽 90° 호)

scene_base 장면 (물리 1/60, 가상 관절 베이스, 팔 접음) 에서 sitegen/site_pursuit 의 순수 추종 명령을 매 step 넣는다. 실시간 맞춤은
하지 않고 RTF (sim 시간 / 벽시계) 를 기록한다. 매 step drive.csv 에 자세·명령·진행·횡오차·팔 오차를 쓰고, 끝나면 summary.json 을
쓴다. 판정은 Kit 없는 sitegen/site_drive_check.py 가 한다. --record 면 3인칭 카메라 (뒤 6 m·위 3 m) 프레임을 out/frames 에 남긴다.
"""
import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "sitegen"))
import scene_base as sb  # noqa: E402
import site_pursuit as sp  # noqa: E402


def smoke_path(x, y, yaw_deg, length, r, step=0.05):
    """직선 length m 뒤 반경 r 의 왼쪽 90° 호 (평평한 부지 연기용)."""
    th = math.radians(yaw_deg)
    pts = [(x + math.cos(th) * d, y + math.sin(th) * d) for d in np.arange(0.0, length, step)]
    ex, ey = x + math.cos(th) * length, y + math.sin(th) * length
    cx, cy = ex - math.sin(th) * r, ey + math.cos(th) * r
    phi0 = th - math.pi / 2
    pts += [(cx + r * math.cos(phi0 + a), cy + r * math.sin(phi0 + a)) for a in np.arange(0.0, math.pi / 2 + 1e-9, step / r)]
    return np.array(pts)


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sb.add_scene_args(ap)
    ap.set_defaults(map="hospital_site")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--paths", help="make_site --config 가 만든 paths.npz")
    src.add_argument("--smoke", nargs=5, type=float, metavar=("X", "Y", "YAW_DEG", "LEN", "R"))
    ap.add_argument("--route-key", default="route", help="paths.npz 안의 경로 배열 이름")
    ap.add_argument("--lookahead", type=float, default=2.0, help="순수 추종 앞보기 거리 [m]")
    ap.add_argument("--out", required=True, help="결과 폴더 (drive.csv, summary.json, frames/)")
    ap.add_argument("--record", action="store_true", help="3인칭 영상 프레임을 남긴다")
    ap.add_argument("--max-time", type=float, default=1500.0, help="sim 시간 상한 [s]")
    return ap.parse_args()


def make_recorder(out):
    """pick_scene.Recorder 를 부지용으로. 멀리까지 보이게 (far 2000 m), 뒤 6 m·위 3 m 에서 앞 4 m 를 보고, 처음 60 step 은 버린다."""
    import omni.usd
    import pick_scene as ps
    from pxr import Gf, UsdGeom

    class SiteRecorder(ps.Recorder):
        def __init__(self, out):
            super().__init__(out)
            UsdGeom.Camera.Get(omni.usd.get_context().get_stage(), self.PATH).GetClippingRangeAttr().Set(Gf.Vec2f(0.1, 2000.0))

        def step(self, scene):
            import cv2

            self.k += 1
            x, y, th = scene.base_pose()
            c, s = math.cos(th), math.sin(th)
            eye = np.array([x - 6.0 * c, y - 6.0 * s, 3.0])
            target = np.array([x + 4.0 * c, y + 4.0 * s, 0.8])
            z = (eye - target) / np.linalg.norm(eye - target)  # USD 카메라는 −z 를 본다
            xa = np.cross([0.0, 0.0, 1.0], z)
            xa /= np.linalg.norm(xa)
            q = ps.pdet.mat_to_quat_wxyz(np.column_stack([xa, np.cross(z, xa), z]))
            self.t_op.Set(Gf.Vec3d(*map(float, eye)))
            self.q_op.Set(Gf.Quatd(*map(float, q)))
            if self.k <= 60 or self.k % self.every:  # 렌더 예열
                return
            d = np.asarray(self.ann.get_data())
            if d.ndim == 3 and d.size:
                cv2.imwrite(os.path.join(self.out, f"{self.n:06d}.jpg"),
                            cv2.cvtColor(np.ascontiguousarray(d[..., :3]), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
                self.n += 1

    return SiteRecorder(out)


def main():
    args = parse()
    route = np.load(os.path.expanduser(args.paths))[args.route_key] if args.paths else smoke_path(*args.smoke)
    path = sp.Path(route)
    x0, y0 = map(float, path.xy[0])
    yaw0 = path.heading(0.0)
    args.spawn = [x0, y0, math.degrees(yaw0)]
    os.makedirs(args.out, exist_ok=True)
    np.save(os.path.join(args.out, "route.npy"), path.xy)

    w0 = time.perf_counter()
    app = sb.create_app(args)
    scene = sb.Scene(app, args)
    ready_s = time.perf_counter() - w0
    print(f"[site_drive] ready {ready_s:.1f} s, map={args.map}, 경로 {path.length:.1f} m, "
          f"출발 ({x0:.2f}, {y0:.2f}, {math.degrees(yaw0):.1f}deg)", flush=True)
    scene.teleport(x0, y0, yaw0)
    for _ in range(30):
        scene.step(0.0, 0.0, 0.0)
    rec = make_recorder(os.path.join(args.out, "frames")) if args.record else None
    pur = sp.Pursuit(path, v_max=args.max_speed, lookahead=args.lookahead, wz_max=args.max_yaw_rate, dt=sb.DT)

    f = open(os.path.join(args.out, "drive.csv"), "w", newline="")
    wr = csv.writer(f)
    wr.writerow(["t", "x", "y", "th", "vx", "vy", "wz", "cmd_wx", "cmd_wy", "s", "e", "arm_err"])
    t, after_done, next_log = 0.0, 0, 10.0
    drive_w0 = time.perf_counter()
    while t < args.max_time and after_done < 30:
        x, y, th = scene.base_pose()
        vx, vy, wz = pur.command(x, y, th)
        c, s = math.cos(th), math.sin(th)
        wr.writerow([f"{t:.4f}", f"{x:.5f}", f"{y:.5f}", f"{th:.6f}", f"{vx:.5f}", f"{vy:.5f}", f"{wz:.5f}",
                     f"{c * vx - s * vy:.5f}", f"{s * vx + c * vy:.5f}", f"{pur.s:.4f}", f"{pur.e:.5f}", f"{scene.arm_error():.6f}"])
        scene.step(vx, vy, wz)
        if rec is not None:
            rec.step(scene)
        t += sb.DT
        after_done += pur.done
        if t >= next_log:
            next_log += 10.0
            wall = time.perf_counter() - drive_w0
            print(f"[site_drive] t={t:6.1f} s  s={pur.s:7.2f}/{path.length:.2f} m  e={pur.e:+.3f}  RTF={t / wall:.2f}", flush=True)
    f.close()
    wall = time.perf_counter() - drive_w0
    x, y, th = scene.base_pose()
    summary = {
        "map": args.map, "paths": args.paths, "smoke": args.smoke, "lookahead": args.lookahead,
        "v_max": args.max_speed, "wz_max": args.max_yaw_rate, "path_length": path.length, "progress": pur.s,
        "done": pur.done, "sim_s": t, "wall_s": wall, "rtf": t / wall if wall > 0 else None, "ready_s": ready_s,
        "end_xy": [float(x), float(y)], "end_dist": float(np.hypot(x - path.xy[-1, 0], y - path.xy[-1, 1])),
        "frames": rec.n if rec is not None else 0,
    }
    with open(os.path.join(args.out, "summary.json"), "w") as fo:
        json.dump(summary, fo, indent=1, default=float)  # 관절 값이 numpy float32 라 json 이 못 쓴다
    print(f"[site_drive] 끝 {json.dumps(summary, ensure_ascii=False)}", flush=True)
    scene.close()


if __name__ == "__main__":
    main()
