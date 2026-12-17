# 주행 시험 (drive_test G1–G11) 녹화 프레임에 계획 경로·실제 자취·목표와 구간 자막을 얹어 mp4 로 만든다 (Kit 없음, PIL + ffmpeg)
"""실행:
    python3 drive_video.py --frames <녹화 폴더> --drive <drive_test 출력 폴더> --rooms <rooms.json> --out V1_drive.mp4 [--speed 8]

- 녹화 폴더는 manual_control --record 의 JPEG (왼쪽 위에서 본 화면 960×720 + 오른쪽 3인칭) 와 frames.csv (sim 시각·정답 자세) 다.
- drive_test 출력 (--drive 는 그 폴더 또는 시각 이름 하위 폴더가 하나 있는 부모) 의 plan.csv (구간·받은 sim 시각마다 계획 점),
  trajectory.csv (정답 자취), legs.csv (도착 오차), events.csv (route SET·ARRIVED 의 sim 시각) 를 쓴다.
- 위 화면에 지금 구간의 마지막 계획 경로 (파랑), 지금까지 자취 (초록), 목표 G1–G11 (지금 목표는 노랑 + 방향) 을 긋는다.
- 자막은 구간 k/n 과 목표, 도착하면 그 구간 도착 오차 (legs.csv final_distance_m·final_heading_error_deg) 다.
- 주행 구간 (첫 SET 2 s 전 ~ 마지막 ARRIVED 3 s 뒤) 만 쓰고, 출력 프레임마다 sim 시각을 배속만큼 나아가며 가장 가까운 녹화 프레임을 고른다.
"""
import argparse
import bisect
import csv
import json
import os
import subprocess

import deliver_video as dv
import tour_video as tv

PLAN_RGB, TRAIL_RGB, GOAL_RGB, ACTIVE_RGB = (40, 120, 255), (60, 220, 90), (255, 255, 255), (255, 214, 0)


def find_run(path):
    """plan.csv 가 있는 폴더. 없으면 그런 하위 폴더 중 이름이 가장 뒤인 것 (drive_test 는 시각 이름 하위 폴더에 쓴다)."""
    if os.path.exists(os.path.join(path, "plan.csv")):
        return path
    subs = sorted(d for d in os.listdir(path) if os.path.exists(os.path.join(path, d, "plan.csv")))
    if not subs:
        raise SystemExit(f"plan.csv 가 {path} 에 없다")
    return os.path.join(path, subs[-1])


def read_rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def plans_of(rows):
    """plan.csv 줄 → [(구간, sim 시각, [(x, y), …])] (sim 시각 순). 같은 구간·시각의 줄이 한 계획이다."""
    out = {}
    for r in rows:
        out.setdefault((int(r["leg"]), float(r["t"])), []).append((float(r["x"]), float(r["y"])))
    return [(k, t, pts) for (k, t), pts in sorted(out.items(), key=lambda kv: (kv[0][1], kv[0][0]))]


def legs_of(leg_rows, event_rows):
    """legs.csv + events.csv → 구간마다 {k, name, goal (x, y, yaw_deg), t_set, t_arrive, arrived, dist_m, heading_deg}."""
    t_set, t_arr = {}, {}
    for e in event_rows:
        if e["source"] != "route" or not e["t_sim"]:
            continue
        k = int(e["leg"])
        if e["detail"] == "SET":
            t_set.setdefault(k, float(e["t_sim"]))
        elif e["detail"] == "ARRIVED":
            t_arr.setdefault(k, float(e["t_sim"]))
    out = []
    for k, r in enumerate(leg_rows):
        gx, gy, gyaw = (float(v) for v in r["goal"].split())

        def num(key):
            return float(r[key]) if r.get(key) not in (None, "") else None

        out.append({"k": k, "name": r["name"], "goal": (gx, gy, gyaw), "t_set": t_set.get(k), "t_arrive": t_arr.get(k),
                    "arrived": r.get("arrived") == "True", "dist_m": num("final_distance_m"), "heading_deg": num("final_heading_error_deg")})
    return out


def leg_at(legs, t):
    """sim 시각 t 의 구간 (SET 이 t 이전인 마지막 구간) 또는 None."""
    cur = None
    for leg in legs:
        if leg["t_set"] is not None and leg["t_set"] <= t:
            cur = leg
    return cur


def caption(legs, t):
    leg = leg_at(legs, t)
    if leg is None:
        return "출발 준비"
    n, name = len(legs), leg["name"]
    head = f"구간 {leg['k'] + 1}/{n}: "
    if leg["t_arrive"] is not None and t >= leg["t_arrive"]:
        if leg["dist_m"] is None:
            return head + f"{name} 도착"
        return head + f"{name} 도착 (오차 {leg['dist_m'] * 100:.1f} cm, {leg['heading_deg']:+.1f}°)"
    gx, gy, gyaw = leg["goal"]
    return head + f"{name}{tv.ro(name)} 가는 중 (목표 {gx:.1f}, {gy:.1f}, {gyaw:.0f}°)"


def plan_at(plans, leg, t):
    """구간 leg 에서 t 까지 받은 마지막 계획 점들 또는 None."""
    pts = None
    if leg is None:
        return None
    for k, tp, p in plans:
        if tp > t:
            break
        if k == leg["k"]:
            pts = p
    return pts


def span(legs, before=2.0, after=3.0):
    """자를 sim 구간 (첫 SET before 초 전 ~ 마지막 ARRIVED after 초 뒤). 마지막으로 SET 한 구간이 도착하지 못했으면 끝은 열어 둔다
    (실패 장면이 영상에 남게)."""
    set_legs = [leg for leg in legs if leg["t_set"] is not None]
    if not set_legs:
        return None
    last = max(set_legs, key=lambda leg: leg["t_set"])
    return min(leg["t_set"] for leg in set_legs) - before, (last["t_arrive"] + after if last["t_arrive"] is not None else float("inf"))


class Trail:
    """정답 자취 (t, x, y) → t 까지의 점 (every 초 간격으로 솎음)."""

    def __init__(self, rows, every=0.2):
        self.t, self.xy, last = [], [], -1e9
        for r in rows:
            t = float(r["t"])
            if t - last >= every - 1e-6:  # 부동소수 (0.6 - 0.4 < 0.2) 로 밀리지 않게
                self.t.append(t)
                self.xy.append((float(r["x"]), float(r["y"])))
                last = t

    def upto(self, t, t0=None):
        i0 = 0 if t0 is None else bisect.bisect_left(self.t, t0)
        return self.xy[i0:bisect.bisect_right(self.t, t)]


def draw_path(d, cam, robot_xy, pts, fill, width):
    """위 화면 (cam 크기 그림) 에 바닥 점 줄을 긋는다."""
    if pts and len(pts) >= 2:
        d.line([tv.to_px(cam, robot_xy, p) for p in pts], fill=fill, width=width, joint="curve")


def draw_goal(d, cam, robot_xy, goal, label, active, font):
    """목표 점 (x, y, yaw_deg): 원 + 이름, 지금 목표면 노랑 + 방향 화살."""
    import math

    u, v = tv.to_px(cam, robot_xy, goal[:2])
    if not (-20 <= u <= cam["size"][0] + 20 and -20 <= v <= cam["size"][1] + 20):
        return
    col, r = (ACTIVE_RGB, 9) if active else (GOAL_RGB, 6)
    d.ellipse([u - r, v - r, u + r, v + r], outline=col, width=3)
    if active and len(goal) > 2:
        a = math.radians(goal[2])
        d.line([(u, v), (u + 26 * math.cos(a), v - 26 * math.sin(a))], fill=col, width=4)
    d.text((u + r + 3, v - r - 16), label, font=font, fill=col, stroke_width=2, stroke_fill=(0, 0, 0))


def draw_marks(d, cam, robot_xy, marks, font):
    """방·탁자 이름표 (tour_video 와 같은 모양)."""
    for name, c in marks:
        u, v = tv.to_px(cam, robot_xy, c)
        if 0 <= u < cam["size"][0] and 0 <= v < cam["size"][1]:
            w = d.textlength(name, font=font)
            d.rectangle([u - w / 2 - 5, v - 13, u + w / 2 + 5, v + 13], fill=(20, 24, 32))
            d.text((u - w / 2, v - 12), name, font=font, fill=(255, 255, 255))


def room_marks(rooms):
    return ([(r["name"], r["center"]) for r in rooms["rooms"]] + [(lb["name"], lb["at"]) for lb in rooms.get("labels", [])]
            + [(t["name"], t["center"]) for t in rooms.get("tables", [])])


def main():
    from PIL import Image, ImageDraw, ImageFont

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--drive", required=True)
    ap.add_argument("--rooms", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--speed", type=float, default=8.0)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--loc", default="NDT 측위", help="오른쪽 아래 꼬리표 (측위 방식)")
    ap.add_argument("--font", default=tv.FONT)
    args = ap.parse_args()
    run = find_run(args.drive)
    cam, rows = tv.read_frames(args.frames)
    legs = legs_of(read_rows(os.path.join(run, "legs.csv")), read_rows(os.path.join(run, "events.csv")))
    plans = plans_of(read_rows(os.path.join(run, "plan.csv")))
    trail = Trail(read_rows(os.path.join(run, "trajectory.csv")))
    marks = room_marks(json.load(open(os.path.expanduser(args.rooms))))
    sp = span(legs)
    if sp:
        rows = [r for r in rows if sp[0] <= r[1] <= sp[1]]
    sched = dv.schedule([r[1] for r in rows], [], args.speed, args.speed, args.fps)
    f_label, f_cap, f_tag = ImageFont.truetype(args.font, 18), ImageFont.truetype(args.font, 28), ImageFont.truetype(args.font, 20)
    TW, TH = cam["size"]
    bar = 56
    W, H = 2 * TW, TH
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H + bar}", "-r", f"{args.fps:g}",
                           "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart", args.out],
                          stdin=subprocess.PIPE)
    cache = {}
    for i, _ in sched:
        fr, t, x, y, _ = rows[i]
        if fr not in cache:
            cache.clear()
            cache[fr] = Image.open(os.path.join(args.frames, f"{fr:06d}.jpg")).convert("RGB")
        im = cache[fr]
        top = im.crop((0, 0, TW, TH))
        d = ImageDraw.Draw(top)
        draw_marks(d, cam, (x, y), marks, f_label)
        leg = leg_at(legs, t)
        draw_path(d, cam, (x, y), trail.upto(t), TRAIL_RGB, 3)
        draw_path(d, cam, (x, y), plan_at(plans, leg, t), PLAN_RGB, 3)
        for g in legs:
            draw_goal(d, cam, (x, y), g["goal"], f"G{g['k'] + 1}", leg is not None and g["k"] == leg["k"], f_label)
        d.text((10, 8), "위에서 본 모습 · 계획 경로 (파랑) · 자취 (초록) · 목표 (노랑)", font=f_tag, fill=(255, 230, 120))
        out = Image.new("RGB", (W, H + bar), (24, 26, 30))
        out.paste(top, (0, 0))
        out.paste(im.crop((TW, 0, 2 * TW, TH)), (TW, 0))
        d = ImageDraw.Draw(out)
        d.text((TW + 10, 8), "3인칭", font=f_tag, fill=(255, 230, 120))
        d.text((16, H + 12), caption(legs, t), font=f_cap, fill=(255, 255, 255))
        tag = f"{args.loc} · sim {t:6.1f} s · {args.speed:g}배속"
        d.text((W - d.textlength(tag, font=f_tag) - 16, H + 18), tag, font=f_tag, fill=(170, 180, 190))
        ff.stdin.write(out.tobytes())
    ff.stdin.close()
    if ff.wait() != 0:
        raise SystemExit("ffmpeg 실패")
    print(json.dumps({"out_frames": len(sched), "seconds": round(len(sched) / args.fps, 1), "legs": len(legs),
                      "sim_s": round(rows[-1][1] - rows[0][1], 1), "out": args.out}, ensure_ascii=False))


if __name__ == "__main__":
    main()
