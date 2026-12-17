# 12-05 전체 검증 영상 V2 (앱 버튼)·V3 (배달 2×2 + 장면별 4개)·V4 (마스트 + YOLO) 를 녹화·앱 화면·마스트 사진·YOLO 예측으로 만든다 (Kit 없음, PIL·cv2 + ffmpeg)
"""실행 (판이 끝난 뒤. V3·V4 는 pick/mast_yolo_eval.py 다음):
    python3 verify_video.py v3 --frames R2/frames --deliver R2/deliver.json --app R2/app --mast R2/mast --yolo R2/mast_yolo/preds.json \\
        --rooms <rooms.json> --out V3_deliver.mp4 [--chapters <폴더>]
    python3 verify_video.py v2 --frames R1/frames --app R1/app --rooms <rooms.json> --out V2_app.mp4
    python3 verify_video.py v4 --mast R2/mast --yolo R2/mast_yolo/preds.json --deliver R2/deliver.json --out V4_yolo.mp4

- V3 (1920×1080). 2×2 패널 (각 960×510) + 자막 띠 60 px. 3인칭 (비율 유지 680×510), 위 시점 (가운데 960×510, 지금 지점의 계획 선·자취),
  앱 페이지 (sim 시각이 가장 가까운 화면), 마스트 카메라 + YOLO 상자 (0.25 s 안 프레임, 정거장 일마다 정답이 많은 쪽 카메라).
  배속·자막은 deliver_video 의 schedule·caption_at (주행 8배속, 팔 2배속). --chapters 면 첫 집기·첫 싣기·싣기 뒤 첫 운송·
  첫 꺼내기 ~ 첫 배달 완료를 V3a–d 로 따로 쓴다.
- V2 (1920×1080). 같은 2×2 에 넷째 패널은 버튼 기록 표. 버튼 누름 1 s 전 ~ 수락 2 s 뒤는 1배속, 나머지는 8배속.
  도착 오차는 녹화 frames.csv 의 정답 자세와 마지막 구간 목표 (app.json legs) 로 잰다.
- V4 (1280×800, 20 fps = sim 2배속). 고른 쪽 마스트 사진을 시간 순으로 크게, 위 띠에 일·정거장·단계, 아래 띠에 이번 예측과
  누적 recall (양쪽 카메라 합, mast_yolo.json 의 all 과 끝 값이 같다).
"""
import argparse
import bisect
import csv
import json
import math
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "pick"))
import deliver_video as dv  # noqa: E402
import drive_video as dr  # noqa: E402
import mast_yolo_eval as my  # noqa: E402
import tour_video as tv  # noqa: E402

PW, PH, BAR = 960, 510, 60
DARK, LABEL_RGB = (24, 26, 30), (255, 230, 120)
OP_KO = {"pick": "집기", "place": "놓기"}
PHASE_KO = {"dock": "도킹 접근", "detect": "태그 검출", "pick": "정책·쥐기·운반 자세", "place": "놓기", "leave": "떠남", "move": "이동"}
ITEM_CLS, CUBE_CLS = set(my.ITEM_CLS), set(my.CUBE_CLS)


def nearest(ts, t):
    """오름차순 ts 에서 t 에 가장 가까운 번호 (없으면 None)."""
    if not ts:
        return None
    i = bisect.bisect_left(ts, t)
    if i == len(ts) or (i > 0 and t - ts[i - 1] <= ts[i] - t):
        i -= 1
    return i


class Shots:
    """app_rec 의 app.csv → sim 시각이 가장 가까운 앱 화면 파일 (max_dt 초 안)."""

    def __init__(self, folder, max_dt=3.0):
        self.folder, self.t, self.f, self.max_dt = folder, [], [], max_dt
        path = os.path.join(folder, "app.csv") if folder else ""
        if path and os.path.exists(path):
            with open(path) as fh:
                for r in csv.DictReader(fh):
                    if r["t_sim"]:
                        self.t.append(float(r["t_sim"]))
                        self.f.append(r["file"])

    def at(self, t):
        i = nearest(self.t, t)
        return None if i is None or abs(self.t[i] - t) > self.max_dt else os.path.join(self.folder, self.f[i])


class Mast:
    """mast_yolo_eval 의 preds.json → 정거장 일 (op, station, cube) 마다 정답이 많은 쪽 카메라 기록 (sim 시각 순)."""

    def __init__(self, recs, max_dt=0.25):
        score = {}
        for r in recs:
            s = score.setdefault((r["op"], r["station"], r["cube"]), {})
            s[r["side"]] = s.get(r["side"], 0.0) + len(r["gts"]) + 1e-3 * len(r["preds"])
        self.side = {k: max(sorted(v), key=v.get) for k, v in score.items()}
        self.recs = sorted((r for r in recs if self.side[(r["op"], r["station"], r["cube"])] == r["side"]), key=lambda r: r["t_sim"])
        self.all = sorted(recs, key=lambda r: (r["t_sim"], r["side"]))
        self.t, self.max_dt = [r["t_sim"] for r in self.recs], max_dt

    def at(self, t):
        i = nearest(self.t, t)
        return None if i is None or abs(self.t[i] - t) > self.max_dt else self.recs[i]


class Cumulative:
    """시간 순 기록 (양쪽 카메라) 을 t 까지 더한 물건·큐브 recall."""

    def __init__(self, recs):
        self.recs, self.i, self.n = recs, 0, {"items": [0, 0], "cubes": [0, 0]}

    def upto(self, t):
        while self.i < len(self.recs) and self.recs[self.i]["t_sim"] <= t:
            for g in self.recs[self.i]["gts"]:
                k = "cubes" if g["cls"] in CUBE_CLS else "items"
                self.n[k][0] += int(g["hit"])
                self.n[k][1] += 1
            self.i += 1
        return {k: (h, n, round(h / n, 3) if n else None) for k, (h, n) in self.n.items()}


def typed_segments(events):
    """팔 동작 구간 [(종류, t0, t1)] (pick·place·stow·load·unload 의 _start ~ _end)."""
    out, open_t = [], {}
    for e in sorted(events, key=lambda e: e["t_sim"]):
        typ = e["type"]
        if typ.endswith("_start"):
            open_t[typ[:-6]] = e["t_sim"]
        elif typ.endswith("_end") and typ[:-4] in open_t:
            out.append((typ[:-4], open_t.pop(typ[:-4]), e["t_sim"]))
    return out


def chapters(events):
    """장면별 영상의 sim 구간 {이름: (t0, t1)}. 첫 집기, 첫 싣기, 마지막 싣기 뒤 첫 운송 (go ~ arrive), 첫 꺼내기 ~ 그 뒤 첫 배달 완료."""
    ev = sorted(events, key=lambda e: e["t_sim"])

    def first(typ, after=-math.inf):
        return next((e["t_sim"] for e in ev if e["type"] == typ and e["t_sim"] > after), None)

    out = {}
    for name, a, b in (("V3a_pick", "pick_start", "pick_end"), ("V3b_load", "load_start", "load_end")):
        t0 = first(a)
        t1 = first(b, t0) if t0 is not None else None
        if t1 is not None:
            out[name] = (t0 - 1.0, t1 + 1.0)
    last_load = max((e["t_sim"] for e in ev if e["type"] == "load_end"), default=None)
    g = first("go", last_load if last_load is not None else -math.inf)
    arr = first("arrive", g) if g is not None else None
    if arr is not None:
        out["V3c_transport"] = (g - 1.0, arr + 1.0)
    u = first("unload_start")
    dl = first("delivered", u) if u is not None else None
    if dl is not None:
        out["V3d_deliver"] = (u - 1.0, dl + 1.0)
    return out


def stop_spans(stops):
    """deliver.json stops → [(t0, t1, stop)] (t1 = t0 + sim_s)."""
    return [(s["t0_sim"], s["t0_sim"] + (s.get("sim_s") or 0.0), s) for s in stops if s.get("t0_sim") is not None]


def plan_in(plans, t):
    """[{t_sim, pts}] 중 t 까지 받은 마지막 계획 점들 또는 None."""
    pts = None
    for p in plans or []:
        if p["t_sim"] > t:
            break
        pts = p["pts"]
    return pts


def arrival_err(rows, t, goal):
    """녹화 frames.csv 정답 자세 중 t 에 가장 가까운 것과 목표 {x, y, yaw (deg)} 의 거리 [m]·방향 차 [deg]."""
    i = nearest([r[1] for r in rows], t)
    if i is None:
        return None, None
    _, _, x, y, yaw = rows[i]
    return math.hypot(x - goal["x"], y - goal["y"]), (yaw - goal["yaw"] + 180.0) % 360.0 - 180.0


def click_at(clicks, t):
    cur = None
    for c in clicks:
        if c.get("t_click") is not None and c["t_click"] <= t:
            cur = c
    return cur


def v2_caption(c, t, err=None):
    if c is None:
        return "앱: 목적지 버튼을 누르기 전"
    p = c["place"]
    if c.get("t_accept") is None or t < c["t_accept"]:
        return f"앱: '{p}' 버튼을 눌렀다" + ("" if c.get("t_accept") is not None else f" ({c.get('result')})")
    if c.get("t_end") is None or t < c["t_end"]:
        return f"앱: {p}{tv.ro(p)} 가는 중 (누른 뒤 {c['accept_wall_s']:.1f} s 에 수락, 계획 선 표시)"
    return f"앱: {c.get('end_msg') or c.get('result')}" + (f" (도착 오차 {err * 100:.1f} cm)" if err is not None else "")


# --- 그림 ---
def fit(im, w, h, bg=DARK):
    """비율을 지켜 w×h 안에 넣고 가운데 둔다."""
    from PIL import Image

    s = min(w / im.width, h / im.height)
    r = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.BILINEAR)
    out = Image.new("RGB", (w, h), bg)
    out.paste(r, ((w - r.width) // 2, (h - r.height) // 2))
    return out


def center_crop(im, w, h):
    x0, y0 = (im.width - w) // 2, (im.height - h) // 2
    return im.crop((x0, y0, x0 + w, y0 + h))


def placeholder(text, font, sub=None, sub_font=None):
    from PIL import Image, ImageDraw

    im = Image.new("RGB", (PW, PH), (36, 38, 44))
    d = ImageDraw.Draw(im)
    w = d.textlength(text, font=font)
    d.text(((PW - w) / 2, PH / 2 - 24), text, font=font, fill=(200, 205, 215))
    if sub:
        w = d.textlength(sub, font=sub_font)
        d.text(((PW - w) / 2, PH / 2 + 16), sub, font=sub_font, fill=(150, 155, 165))
    return im


def mast_image(rec, root, w, h):
    """마스트 사진 (BGR 읽기) 을 w×h 안으로 줄이고 YOLO·정답·AprilTag 를 그린 PIL 그림."""
    import cv2
    from PIL import Image

    img = cv2.imread(os.path.join(root, rec["img"]))
    s = min(w / img.shape[1], h / img.shape[0])
    small = cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    return Image.fromarray(np.ascontiguousarray(my.draw_mast(small, rec)[:, :, ::-1]))


def top_panel(im, cam, robot_xy, marks, plan, trail, goal, fonts):
    """녹화 프레임 왼쪽 (위 시점) 에 이름표·자취·계획 선·목표를 긋고 가운데 PW×PH 로 자른다."""
    from PIL import ImageDraw

    TW, TH = cam["size"]
    top = im.crop((0, 0, TW, TH))
    d = ImageDraw.Draw(top)
    dr.draw_marks(d, cam, robot_xy, marks, fonts["label"])
    dr.draw_path(d, cam, robot_xy, trail, dr.TRAIL_RGB, 3)
    dr.draw_path(d, cam, robot_xy, plan, dr.PLAN_RGB, 3)
    if goal is not None:
        dr.draw_goal(d, cam, robot_xy, goal[1], goal[0], True, fonts["label"])
    return center_crop(top, PW, PH)


def compose(panels, labels, caption, tag, fonts):
    """2×2 패널 + 아래 자막 띠 → 1920×1080 그림."""
    from PIL import Image, ImageDraw

    out = Image.new("RGB", (2 * PW, 2 * PH + BAR), DARK)
    d = ImageDraw.Draw(out)
    for i, (p, lab) in enumerate(zip(panels, labels)):
        x, y = (i % 2) * PW, (i // 2) * PH
        out.paste(p, (x, y))
        d.text((x + 10, y + 8), lab, font=fonts["tag"], fill=LABEL_RGB, stroke_width=2, stroke_fill=(0, 0, 0))
    d.line([(PW, 0), (PW, 2 * PH)], fill=(70, 74, 82), width=2)
    d.line([(0, PH), (2 * PW, PH)], fill=(70, 74, 82), width=2)
    d.text((16, 2 * PH + 12), caption, font=fonts["cap"], fill=(255, 255, 255))
    d.text((2 * PW - d.textlength(tag, font=fonts["tag"]) - 16, 2 * PH + 19), tag, font=fonts["tag"], fill=(170, 180, 190))
    return out


class Out:
    """rgb24 프레임을 ffmpeg 로 mp4 에 쓴다 (처음 쓸 때 연다)."""

    def __init__(self, path, size, fps, crf=23):
        self.path, self.size, self.fps, self.crf, self.p, self.n = path, size, fps, crf, None, 0

    def write(self, im):
        if self.p is None:
            self.p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{self.size[0]}x{self.size[1]}",
                                       "-r", f"{self.fps:g}", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(self.crf),
                                       "-movflags", "+faststart", self.path], stdin=subprocess.PIPE)
        self.p.stdin.write(im.tobytes())
        self.n += 1

    def close(self):
        if self.p is not None:
            self.p.stdin.close()
            if self.p.wait() != 0:
                raise SystemExit(f"ffmpeg 실패 {self.path}")
        return {"out": self.path, "frames": self.n, "seconds": round(self.n / self.fps, 1)}


def fonts_of(path):
    from PIL import ImageFont

    return {"label": ImageFont.truetype(path, 18), "cap": ImageFont.truetype(path, 28), "tag": ImageFont.truetype(path, 20),
            "big": ImageFont.truetype(path, 30)}


def load_frame(cache, folder, fr):
    from PIL import Image

    if fr not in cache:
        cache.clear()
        cache[fr] = Image.open(os.path.join(folder, f"{fr:06d}.jpg")).convert("RGB")
    return cache[fr]


def cached(cache, key, make, keep=4):
    if key not in cache:
        if len(cache) >= keep:
            cache.pop(next(iter(cache)))
        cache[key] = make()
    return cache[key]


def app_panel(cache, shot, fonts):
    """앱 화면 파일 → PW×PH 패널 (없으면 자리 표시)."""
    from PIL import Image

    if shot is None:
        return placeholder("앱 화면 없음", fonts["big"])
    return cached(cache, shot, lambda: fit(Image.open(shot).convert("RGB"), PW, PH))


def trail_of(rows, times, t0, t):
    """녹화 정답 자세 중 [t0, t] 의 (x, y), 두 장에 하나."""
    return [(r[2], r[3]) for r in rows[bisect.bisect_left(times, t0):bisect.bisect_right(times, t)][::2]]


def chase_panel(im, cam):
    TW, TH = cam["size"]
    return fit(im.crop((TW, 0, 2 * TW, TH)), PW, PH)


# --- 영상 ---
def make_v3(a):
    cam, rows = tv.read_frames(a.frames)
    rep = json.load(open(a.deliver))
    events = sorted(rep["events"], key=lambda e: e["t_sim"])
    rows = tv.trim(rows, events)
    marks = dr.room_marks(json.load(open(os.path.expanduser(a.rooms))))
    segs, tsegs = dv.segments(events), typed_segments(events)
    times = [r[1] for r in rows]
    sched = dv.schedule(times, segs, a.drive_speed, a.station_speed, a.fps)
    spans, shots = stop_spans(rep.get("stops", [])), Shots(a.app)
    mast = Mast(json.load(open(a.yolo)) if a.yolo else [])
    root = os.path.join(a.mast, "V") if a.mast else ""
    F = fonts_of(a.font)
    size = (2 * PW, 2 * PH + BAR)
    main_out = Out(a.out, size, a.fps)
    chap = {k: (v, Out(os.path.join(a.chapters, f"{k}.mp4"), size, a.fps)) for k, v in chapters(events).items()} if a.chapters else {}
    fcache, acache, mcache = {}, {}, {}
    for i, sp in sched:
        fr, t, x, y, _ = rows[i]
        im = load_frame(fcache, a.frames, fr)
        st = next((s for t0, t1, s in spans if t0 <= t <= t1), None)
        plan = plan_in(st.get("plans"), t) if st else None
        trail = trail_of(rows, times, st["t0_sim"], t) if st else None
        goal = ((st["dest"] if len(st.get("route") or []) <= 2 else "구간 목표"), tuple(plan[-1])) if st and plan else None
        p_top = top_panel(im, cam, (x, y), marks, plan, trail, goal, F)
        shot = shots.at(t)
        p_app = app_panel(acache, shot, F)
        mrec = mast.at(t)
        if mrec is not None:
            p_mast = cached(mcache, (mrec["fid"], mrec["side"]), lambda: fit(mast_image(mrec, root, PW, PH), PW, PH))
            side = {"left": "왼쪽", "right": "오른쪽"}.get(mrec["side"], mrec["side"])
            m_lab = f"마스트 카메라 ({side}) · YOLO items_y2 · 정답 맞힘 초록·놓침 빨강"
        else:
            kind = next((k for k, t0, t1 in tsegs if t0 <= t <= t1), None)
            if kind in ("load", "unload"):
                p_mast = placeholder("싣기·꺼내기 중 — 마스트 녹화 꺼짐", F["big"], "데크 바구니는 마스트 카메라 화각 밖", F["tag"])
            elif kind in ("pick", "place"):
                p_mast = placeholder("정거장 일 — 마스트 녹화 대기", F["big"], "회전 중이거나 켠 뒤 30 프레임 (예열)", F["tag"])
            else:
                p_mast = placeholder("주행 중 — 마스트 녹화 꺼짐", F["big"], "집기·놓기 때만 녹화", F["tag"])
            m_lab = "마스트 카메라 · YOLO items_y2"
        frame = compose([chase_panel(im, cam), p_top, p_app, p_mast],
                        ["3인칭 (팔 동작 때 가까이)", "위에서 본 모습 · 계획 경로 (파랑) · 자취 (초록)", "앱 화면 (goal_web, 헤드리스 Chromium)", m_lab],
                        dv.caption_at(events, t), f"sim {t:6.1f} s · {'팔' if sp == a.station_speed else '주행'} {sp:g}배속", F)
        main_out.write(frame)
        for (t0, t1), o in chap.values():
            if t0 <= t <= t1:
                o.write(frame)
    res = {"v3": main_out.close(), "chapters": {k: o.close() for k, (_, o) in chap.items()}, "sim_s": round(rows[-1][1] - rows[0][1], 1)}
    print(json.dumps(res, ensure_ascii=False))


def clicks_table(clicks, t, rows, font, font_b):
    """V2 넷째 패널: t 까지 누른 버튼의 수락 시간·결과·도착 오차 표."""
    from PIL import Image, ImageDraw

    im = Image.new("RGB", (PW, PH), (36, 38, 44))
    d = ImageDraw.Draw(im)
    d.text((24, 56), "버튼 기록 (진짜 페이지의 지점 버튼을 눌렀다)", font=font_b, fill=(255, 255, 255))
    d.text((24, 104), "지점            수락          결과          도착 오차 (정답 자세)", font=font, fill=(170, 180, 190))
    y = 140
    for c in clicks:
        if c.get("t_click") is None or c["t_click"] > t:
            continue
        acc = f"{c['accept_wall_s']:.1f} s" if c.get("accept_wall_s") is not None and t >= (c.get("t_accept") or math.inf) else "…"
        done = c.get("t_end") is not None and t >= c["t_end"]
        res = (c.get("result") or "-") if done else "가는 중"
        err = "…"
        if done and c.get("legs"):
            e, h = arrival_err(rows, c["t_end"], c["legs"][-1])
            err = f"{e * 100:.1f} cm, {h:+.1f}°" if e is not None else "-"
        for x, s in ((24, c["place"]), (210, acc), (370, res), (530, err)):
            d.text((x, y), s, font=font, fill=(255, 255, 255))
        y += 40
    return im


def make_v2(a):
    cam, rows = tv.read_frames(a.frames)
    rep = json.load(open(os.path.join(a.app, "app.json")))
    clicks = [c for c in rep["clicks"] if c.get("t_click") is not None]
    if not clicks:
        raise SystemExit("app.json 에 누른 버튼이 없다")
    t0 = min(c["t_click"] for c in clicks) - 2.0
    t1 = max((c.get("t_end") or c.get("t_accept") or c["t_click"]) for c in clicks) + 3.0
    rows = [r for r in rows if t0 <= r[1] <= t1]
    segs = [(c["t_click"] - 1.0, (c.get("t_accept") or c["t_click"]) + 2.0) for c in clicks]
    times = [r[1] for r in rows]
    sched = dv.schedule(times, segs, a.drive_speed, 1.0, a.fps)
    marks = dr.room_marks(json.load(open(os.path.expanduser(a.rooms))))
    shots, F = Shots(a.app), fonts_of(a.font)
    out = Out(a.out, (2 * PW, 2 * PH + BAR), a.fps)
    fcache, acache = {}, {}
    for i, sp in sched:
        fr, t, x, y, _ = rows[i]
        im = load_frame(fcache, a.frames, fr)
        c = click_at(clicks, t)
        active = c is not None and t <= (c.get("t_end") or math.inf)
        plan = plan_in(c.get("plans"), t) if active else None
        trail = trail_of(rows, times, c["t_click"], t) if active else None
        goal = (c["place"], (c["legs"][-1]["x"], c["legs"][-1]["y"], c["legs"][-1]["yaw"])) if active and c.get("legs") else None
        shot = shots.at(t)
        p_app = app_panel(acache, shot, F)
        err = None
        if c is not None and c.get("t_end") is not None and t >= c["t_end"] and c.get("legs"):
            err = arrival_err(rows, c["t_end"], c["legs"][-1])[0]
        frame = compose([chase_panel(im, cam), top_panel(im, cam, (x, y), marks, plan, trail, goal, F), p_app,
                         clicks_table(clicks, t, rows, F["tag"], F["big"])],
                        ["3인칭", "위에서 본 모습 · 앱 계획 경로 (파랑) · 자취 (초록) · 목적지 (노랑)", "앱 화면 (goal_web, 헤드리스 Chromium)", "버튼 기록"],
                        v2_caption(c, t, err), f"sim {t:6.1f} s · {sp:g}배속", F)
        out.write(frame)
    print(json.dumps({"v2": out.close(), "clicks": len(clicks)}, ensure_ascii=False))


def op_numbers(recs):
    """정거장 일 (op, station, cube) → (그 op 의 차례 i, 그 op 의 수 n), 처음 나온 시각 순."""
    order = []
    for r in sorted(recs, key=lambda r: r["t_sim"]):
        k = (r["op"], r["station"], r["cube"])
        if k not in order:
            order.append(k)
    out = {}
    for op in {k[0] for k in order}:
        ks = [k for k in order if k[0] == op]
        out.update({k: (i + 1, len(ks)) for i, k in enumerate(ks)})
    return out


def make_v4(a):
    from PIL import Image, ImageDraw

    recs = json.load(open(a.yolo))
    mast, cum = Mast(recs), Cumulative(sorted(recs, key=lambda r: (r["t_sim"], r["side"])))
    root = os.path.join(a.mast, "V")
    import yaml

    scen = a.scenario or json.load(open(a.deliver)).get("scenario")
    places = {k: v.get("place", k) for k, v in yaml.safe_load(open(scen))["stations"].items()} if scen else {}
    nums, F = op_numbers(mast.recs), fonts_of(a.font)
    W, H, band = 1280, 800, 42
    out = Out(a.out, (W, H), a.v4_fps)
    for r in mast.recs:
        im = fit(mast_image(r, root, W, H), W, H)
        c = cum.upto(r["t_sim"])
        d = ImageDraw.Draw(im, "RGBA")
        d.rectangle([0, 0, W, band], fill=(0, 0, 0, 170))
        d.rectangle([0, H - band, W, H], fill=(0, 0, 0, 170))
        i, n = nums[(r["op"], r["station"], r["cube"])]
        side = {"left": "왼쪽", "right": "오른쪽"}.get(r["side"], r["side"])
        head = (f"{OP_KO.get(r['op'], r['op'])} {i}/{n} · {places.get(r['station'], r['station'])} · {PHASE_KO.get(r['phase'], r['phase'])} · 마스트 {side} · "
                f"sim {r['t_sim']:.1f} s")
        d.text((12, 8), head, font=F["tag"], fill=(255, 255, 255))
        seen = ", ".join(f"{my.itm.CLASSES[p['cls']]} {p['conf']:.2f}" for p in sorted(r["preds"], key=lambda p: -p["conf"])[:4]) or "예측 없음"

        def fmt(v):
            h, nn, rr = v
            return f"{rr:.2f} ({h}/{nn})" if nn else "-"

        foot = f"이번: {seen}   |   누적 recall 물건 {fmt(c['items'])} · 큐브 {fmt(c['cubes'])}"
        d.text((12, H - band + 9), foot, font=F["tag"], fill=(255, 255, 255))
        out.write(im)
    print(json.dumps({"v4": out.close(), "cumulative": cum.upto(math.inf)}, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=("v2", "v3", "v4"))
    ap.add_argument("--frames")
    ap.add_argument("--deliver")
    ap.add_argument("--app")
    ap.add_argument("--mast")
    ap.add_argument("--yolo", help="mast_yolo_eval 의 preds.json")
    ap.add_argument("--scenario", help="v4: 정거장 이름 (기본 deliver.json 의 scenario)")
    ap.add_argument("--rooms")
    ap.add_argument("--out", required=True)
    ap.add_argument("--chapters", help="v3: 장면별 영상 폴더")
    ap.add_argument("--drive-speed", type=float, default=8.0)
    ap.add_argument("--station-speed", type=float, default=2.0)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--v4-fps", type=float, default=20.0)
    ap.add_argument("--font", default=tv.FONT)
    a = ap.parse_args()
    if a.chapters:
        os.makedirs(a.chapters, exist_ok=True)
    {"v2": make_v2, "v3": make_v3, "v4": make_v4}[a.kind](a)


if __name__ == "__main__":
    main()
