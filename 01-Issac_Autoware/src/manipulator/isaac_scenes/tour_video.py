# 배달 순회 녹화 프레임 (manual_control --record) 에 방 이름표와 배달 자막을 얹어 mp4 로 만든다 (Kit 없음, PIL + ffmpeg)
"""실행:
    python3 tour_video.py --frames <녹화 폴더> --tour tour.json --rooms ~/Jazzy/Isaac/assets/cgtrader_hospital/usd/site/rooms.json \\
        --out tour_x4.mp4 [--speed 4]

- 녹화 폴더는 manual_control --record 가 남긴 JPEG (왼쪽 위에서 본 화면 + 오른쪽 3인칭) 와 frames.csv (sim 시각·로봇 자세) 다.
- 위 화면은 로봇 위에서 회전 없이 아래를 보고 화면 위 = +Y 라, 방 가운데 (rooms.json) 를 바닥 높이에서 화면 점으로 바로 옮긴다.
- 자막은 delivery_tour 의 tour.json 이벤트 (go·leg·arrive·delivered, /clock sim 시각) 를 프레임 sim 시각에 맞춘다.
- 녹화가 sim 10 fps (6 스텝마다) 이면 --speed 4 는 40 fps 로 묶는다 (실제 시간의 4배속).
- 순회 구간 (첫 출발 2 s 전부터 마지막 이벤트 3 s 뒤까지) 만 쓴다 (Autoware 를 기다리는 동안 찍힌 프레임은 뺀다).
"""
import argparse
import json
import os
import subprocess

FONT = os.path.expanduser("~/.local/share/fonts/nanum/NanumGothic-Bold.ttf")
DT = 1.0 / 60.0  # 장면 앱 물리 스텝 [s]


def ro(word):
    """'로' / '으로' (받침이 있고 ㄹ 이 아니면 '으로'). 영문·숫자는 읽는 소리로 (3 삼, 6 육, 0 영 은 받침)."""
    c = word.strip()[-1] if word.strip() else ""
    if "가" <= c <= "힣":
        jong = (ord(c) - 0xAC00) % 28
        return "로" if jong in (0, 8) else "으로"
    return "으로" if c in "360" else "로"


def read_frames(folder):
    """frames.csv → (카메라 정보 dict, [(프레임, sim_t, x, y, yaw_deg)])."""
    info, rows = {}, []
    with open(os.path.join(folder, "frames.csv")) as f:
        for line in f:
            line = line.strip()
            if line.startswith("#"):
                for kv in line[1:].split():
                    k, v = kv.split("=")
                    info[k] = v
            elif line and not line.startswith("frame"):
                a = line.split(",")
                rows.append((int(a[0]), float(a[1]), float(a[2]), float(a[3]), float(a[4])))
    w, h = (int(v) for v in info["size"].split("x"))
    cam = {"top_h": float(info["top_h"]), "focal": float(info["focal"]), "aperture": float(info["aperture"]), "size": (w, h),
           "every": int(info.get("every", 6))}
    return cam, rows


def px_per_m(cam):
    """위 화면에서 바닥 (z=0) 1 m 가 몇 화소인지 (바닥 폭 = 높이 × 조리개 / 초점거리)."""
    return cam["size"][0] / (cam["top_h"] * cam["aperture"] / cam["focal"])


def to_px(cam, robot_xy, xy):
    """바닥 점 (x, y) → 위 화면 화소 (u, v). 화면 가운데 = 로봇, 위 = +Y."""
    k = px_per_m(cam)
    return cam["size"][0] / 2.0 + (xy[0] - robot_xy[0]) * k, cam["size"][1] / 2.0 - (xy[1] - robot_xy[1]) * k


def trim(rows, events, before=2.0, after=3.0):
    """순회 구간 프레임만 남긴다 (첫 이벤트 before 초 전 ~ 마지막 이벤트 after 초 뒤). 이벤트가 없으면 그대로."""
    if not events:
        return rows
    t0, t1 = min(e["t_sim"] for e in events) - before, max(e["t_sim"] for e in events) + after
    return [r for r in rows if t0 <= r[1] <= t1]


def caption_at(events, n_stops, t):
    """sim 시각 t 의 자막 한 줄 (가장 최근 이벤트로)."""
    cur, i = None, 0
    for e in events:
        if e["t_sim"] > t:
            break
        if e["type"] == "go":
            i += 1
        cur = e
    if cur is None:
        return "출발 준비"
    d = cur.get("dest", "")
    head = f"배달 {i}/{n_stops}: "
    if cur["type"] == "go":
        return head + f"{d}{ro(d)} 출발"
    if cur["type"] == "leg":
        return head + f"{d}{ro(d)} 가는 중 (구간 {cur['k']}/{cur['n']} {cur['to']} 도착)"
    if cur["type"] == "arrive":
        return head + f"{d} 도착 (오차 {cur['dist_m'] * 100:.1f} cm, {cur['heading_deg']:+.1f}°)"
    if cur["type"] == "delivered":
        return head + f"{d} 배달 완료"
    return head + f"{d} 멈춤 ({cur.get('result')})"


def main():
    from PIL import Image, ImageDraw, ImageFont

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--tour", required=True)
    ap.add_argument("--rooms", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--speed", type=float, default=4.0)
    ap.add_argument("--font", default=FONT)
    args = ap.parse_args()
    cam, rows = read_frames(args.frames)
    tour = json.load(open(args.tour))
    rooms = json.load(open(os.path.expanduser(args.rooms)))
    marks = [(r["name"], r["center"]) for r in rooms["rooms"]] + [(lb["name"], lb["at"]) for lb in rooms.get("labels", [])]
    events = sorted(tour["events"], key=lambda e: e["t_sim"])
    n_stops = len(tour.get("stops_planned", [])) or len([e for e in events if e["type"] == "go"])
    rows = trim(rows, events)
    f_label, f_cap, f_tag = ImageFont.truetype(args.font, 22), ImageFont.truetype(args.font, 30), ImageFont.truetype(args.font, 20)
    first = Image.open(os.path.join(args.frames, f"{rows[0][0]:06d}.jpg"))
    W, H = first.size
    bar = 56
    fps = args.speed / (DT * cam["every"])
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H + bar}", "-r", f"{fps:g}",
                           "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "21", args.out], stdin=subprocess.PIPE)
    for fr, t, x, y, _ in rows:
        im = Image.open(os.path.join(args.frames, f"{fr:06d}.jpg")).convert("RGB")
        out = Image.new("RGB", (W, H + bar), (24, 26, 30))
        out.paste(im, (0, 0))
        d = ImageDraw.Draw(out)
        for name, c in marks:  # 왼쪽 위 화면에만 방 이름표
            u, v = to_px(cam, (x, y), c)
            if 0 <= u < cam["size"][0] and 0 <= v < cam["size"][1]:
                w = d.textlength(name, font=f_label)
                d.rectangle([u - w / 2 - 6, v - 15, u + w / 2 + 6, v + 15], fill=(20, 24, 32))
                d.text((u - w / 2, v - 13), name, font=f_label, fill=(255, 255, 255))
        d.text((10, 8), "위에서 본 모습 (천장 잘라냄)", font=f_tag, fill=(255, 230, 120))
        d.text((cam["size"][0] + 10, 8), "3인칭", font=f_tag, fill=(255, 230, 120))
        d.text((16, H + 12), caption_at(events, n_stops, t), font=f_cap, fill=(255, 255, 255))
        tag = f"sim {t:6.1f} s · {args.speed:g}배속"
        d.text((W - d.textlength(tag, font=f_tag) - 16, H + 18), tag, font=f_tag, fill=(170, 180, 190))
        ff.stdin.write(out.tobytes())
    ff.stdin.close()
    if ff.wait() != 0:
        raise SystemExit("ffmpeg 실패")
    print(json.dumps({"frames": len(rows), "fps": fps, "sim_s": round(rows[-1][1] - rows[0][1], 1), "out": args.out}, ensure_ascii=False))


if __name__ == "__main__":
    main()
