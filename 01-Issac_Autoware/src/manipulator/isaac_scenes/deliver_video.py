# 방 사이 물건 운반 녹화 프레임 (deliver_scene --record) 에 방·탁자 이름표와 배달 자막을 얹어 mp4 로 만든다. 주행은 빠르게, 팔 동작은 느리게 (Kit 없음, PIL + ffmpeg)
"""실행:
    python3 deliver_video.py --frames <녹화 폴더> --deliver deliver.json --rooms <rooms.json> --out deliver.mp4 [--drive-speed 8] [--station-speed 2]

- 녹화 폴더는 TourRecorder 의 JPEG (왼쪽 위 + 오른쪽 3인칭) 와 frames.csv 다. 정거장 동작 중에는 3인칭이 가깝고 2 step 마다 찍혀 있다.
- 자막·배속은 deliver_mission 의 deliver.json 이벤트 (go·leg·arrive·pick_*·place_*·load_*·unload_*·delivered·skip, sim 시각) 로 정한다.
- 출력 프레임마다 sim 시각을 배속만큼 나아가며 가장 가까운 녹화 프레임을 고른다. 팔 동작 구간 ([X_start, X_end]) 은 station-speed 다.
"""
import argparse
import bisect
import json
import os
import subprocess

import tour_video as tv

FONT = tv.FONT


def segments(events):
    """팔 동작 구간 [(t0, t1)] (pick·place·stow·load·unload 의 _start ~ _end)."""
    out, open_t = [], {}
    for e in sorted(events, key=lambda e: e["t_sim"]):
        typ = e["type"]
        if typ.endswith("_start"):
            open_t[typ[:-6]] = e["t_sim"]
        elif typ.endswith("_end") and typ[:-4] in open_t:
            out.append((open_t.pop(typ[:-4]), e["t_sim"]))
    return out


def speed_at(t, segs, drive, station):
    return station if any(a <= t <= b for a, b in segs) else drive


def schedule(times, segs, drive, station, fps):
    """녹화 프레임 sim 시각 (오름차순) → 출력 프레임마다 고른 녹화 프레임 번호와 그때 배속."""
    out, t = [], times[0]
    while t <= times[-1]:
        i = bisect.bisect_left(times, t)
        if i > 0 and (i == len(times) or t - times[i - 1] <= times[i] - t):
            i -= 1
        sp = speed_at(t, segs, drive, station)
        out.append((i, sp))
        t += sp / fps
    return out


def caption_at(events, t):
    """sim 시각 t 의 자막 한 줄 (가장 최근 이벤트로). 바구니 투어 (load_* 이벤트가 있음) 는 싣는 단계 머리말이 '싣기 i/n' 이고,
    투어 단계는 배달한 차례로 세며 주행 자막에 바구니 개수를 붙인다."""
    evs = [e for e in sorted(events, key=lambda e: e["t_sim"]) if e["t_sim"] <= t]
    if not evs:
        return "출발 준비"
    n = max((e.get("n") or 0 for e in events if "i" in e), default=0) or 1  # 배달 수 (leg 의 n 은 구간 수라 뺀다)
    basket = any(e["type"].startswith("load_") for e in events)
    t_tour = None  # 바구니 투어 단계 시작 (마지막 싣기 뒤 첫 go. 실제 판은 마지막 싣기 끝과 첫 go 가 같은 sim 시각이다, 12-05)
    if basket:
        last = max(e["t_sim"] for e in events if e["type"].startswith("load_"))
        t_tour = min((e["t_sim"] for e in events if e["type"] == "go" and e["t_sim"] >= last), default=None)
    touring = basket and t_tour is not None and t >= t_tour
    done = sum(1 for e in evs if e["type"] in ("delivered", "skip") and (not touring or e["t_sim"] >= t_tour))
    cur = evs[-1]
    carrying, in_basket = False, 0
    for e in evs:  # 집기 성공 뒤 놓기 시작 전이면 운반 중. 바구니는 실은 수 − 꺼낸 수
        if e["type"] == "pick_end":
            carrying = bool(e.get("ok"))
        elif e["type"] == "load_start":
            carrying = False
        elif e["type"] == "load_end" and e.get("loaded"):
            in_basket += 1
        elif e["type"] == "unload_end" and e.get("ok"):
            carrying, in_basket = True, max(0, in_basket - 1)
        elif e["type"] in ("place_start", "stow_start", "skip"):
            carrying = False
    typ = cur["type"]
    if basket and not touring:
        head = f"싣기 {cur.get('i') or min(done + 1, n)}/{n}: "
    elif touring:
        head = f"배달 {min(done + 1, n)}/{n}: "
    else:
        head = f"배달 {cur.get('i') or min(done + 1, n)}/{n}: "
    if typ in ("go", "leg"):
        d = cur.get("dest", "")
        how = "운반 중" if carrying else "가는 중"
        extra = ([f"구간 {cur['k']}/{cur['n']}"] if typ == "leg" else []) + ([f"바구니 {in_basket}개"] if touring and in_basket else [])
        return head + f"{d}{tv.ro(d)} {how}" + (f" ({', '.join(extra)})" if extra else "")
    if typ in ("arrive", "end"):
        d = cur.get("dest", "")
        return head + (f"{d} 도착 (오차 {cur['dist_m'] * 100:.1f} cm)" if typ == "arrive" and "dist_m" in cur else f"{d} 멈춤 ({cur.get('result')})")
    if typ == "pick_start":
        return head + f"{cur['from']} 탁자에서 약 집는 중 (도킹 → 태그 검출 → 집기 → 쥐기)"
    if typ == "pick_end":
        r = cur.get("retries") or 0
        return head + (f"약을 집었다{f' (다시 하기 {r}번)' if r else ''}" if cur.get("ok") else f"집기 실패 ({cur.get('reason')})")
    if typ == "load_start":
        return head + f"바구니 칸 {cur.get('slot')}에 싣는 중"
    if typ == "load_end":
        err = cur.get("err_mm")
        return head + (f"바구니 칸 {cur.get('slot')}에 실었다" + (f" (칸 가운데에서 {err:.0f} mm)" if err is not None else "")
                       if cur.get("ok") and cur.get("loaded") else f"싣기 실패 ({cur.get('reason')})")
    if typ == "unload_start":
        return head + f"바구니 칸 {cur.get('slot')}에서 꺼내는 중"
    if typ == "unload_end":
        r = cur.get("retries") or 0
        return head + (f"바구니에서 꺼냈다{f' (다시 하기 {r}번)' if r else ''}" if cur.get("ok") else f"꺼내기 실패 ({cur.get('reason')})")
    if typ == "place_start":
        return head + f"{cur['to']} 탁자에 놓는 중"
    if typ == "place_end":
        err = cur.get("place_err_m")
        return head + (f"{cur['to']} 탁자에 놓았다" + (f" (오차 {err * 100:.1f} cm)" if err is not None else "") if cur.get("ok")
                       else f"놓기 실패 ({cur.get('reason')})")
    if typ == "delivered":
        return f"배달 {done if touring else cur['i']}/{n} 완료: {cur['to']}"
    if typ == "skip":
        return head + f"건너뜀 ({cur.get('reason')})"
    return head + typ


def main():
    from PIL import Image, ImageDraw, ImageFont

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--deliver", required=True)
    ap.add_argument("--rooms", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--drive-speed", type=float, default=8.0)
    ap.add_argument("--station-speed", type=float, default=2.0)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--font", default=FONT)
    args = ap.parse_args()
    cam, rows = tv.read_frames(args.frames)
    rep = json.load(open(args.deliver))
    rooms = json.load(open(os.path.expanduser(args.rooms)))
    marks = ([(r["name"], r["center"]) for r in rooms["rooms"]] + [(lb["name"], lb["at"]) for lb in rooms.get("labels", [])]
             + [(t["name"], t["center"]) for t in rooms.get("tables", [])])
    events = sorted(rep["events"], key=lambda e: e["t_sim"])
    rows = tv.trim(rows, events)
    segs = segments(events)
    sched = schedule([r[1] for r in rows], segs, args.drive_speed, args.station_speed, args.fps)
    f_label, f_cap, f_tag = ImageFont.truetype(args.font, 20), ImageFont.truetype(args.font, 28), ImageFont.truetype(args.font, 20)
    W, H = Image.open(os.path.join(args.frames, f"{rows[0][0]:06d}.jpg")).size
    bar = 56
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H + bar}", "-r", f"{args.fps:g}",
                           "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart", args.out],
                          stdin=subprocess.PIPE)
    cache = {}
    for i, sp in sched:
        fr, t, x, y, _ = rows[i]
        if fr not in cache:
            cache.clear()
            cache[fr] = Image.open(os.path.join(args.frames, f"{fr:06d}.jpg")).convert("RGB")
        out = Image.new("RGB", (W, H + bar), (24, 26, 30))
        out.paste(cache[fr], (0, 0))
        d = ImageDraw.Draw(out)
        for name, c in marks:  # 왼쪽 위 화면에만 이름표
            u, v = tv.to_px(cam, (x, y), c)
            if 0 <= u < cam["size"][0] and 0 <= v < cam["size"][1]:
                w = d.textlength(name, font=f_label)
                d.rectangle([u - w / 2 - 5, v - 13, u + w / 2 + 5, v + 13], fill=(20, 24, 32))
                d.text((u - w / 2, v - 12), name, font=f_label, fill=(255, 255, 255))
        d.text((10, 8), "위에서 본 모습 (천장 잘라냄)", font=f_tag, fill=(255, 230, 120))
        d.text((cam["size"][0] + 10, 8), "3인칭 (팔 동작 때 가까이)", font=f_tag, fill=(255, 230, 120))
        d.text((16, H + 12), caption_at(events, t), font=f_cap, fill=(255, 255, 255))
        tag = f"sim {t:6.1f} s · {'팔' if sp == args.station_speed else '주행'} {sp:g}배속"
        d.text((W - d.textlength(tag, font=f_tag) - 16, H + 18), tag, font=f_tag, fill=(170, 180, 190))
        ff.stdin.write(out.tobytes())
    ff.stdin.close()
    if ff.wait() != 0:
        raise SystemExit("ffmpeg 실패")
    print(json.dumps({"out_frames": len(sched), "seconds": round(len(sched) / args.fps, 1), "station_segments": len(segs),
                      "sim_s": round(rows[-1][1] - rows[0][1], 1), "out": args.out}, ensure_ascii=False))


if __name__ == "__main__":
    main()
