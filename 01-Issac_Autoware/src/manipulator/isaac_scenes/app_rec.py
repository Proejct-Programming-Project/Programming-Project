# 목적지 웹 앱 (goal_web) 페이지를 헤드리스 Chromium 으로 열어 화면을 찍고, click 모드면 지점 버튼을 진짜로 눌러 수락·계획 선·도착을 남긴다
"""12-05 전체 검증 영상의 앱 화면 녹화 (계획 1). playwright venv (~/Jazzy/Isaac/venvs/web) 로 돈다. ROS 는 쓰지 않는다.

- watch. 페이지 (창 1280×680) 를 --every 초 (벽시계) 마다 JPEG 로 찍고, 같은 순간 /api/state 의 t_sim·임무·마지막 결과를 app.csv 에
  남긴다. 영상 (verify_video.py) 은 t_sim 으로 sim 시각에 맞춘다. --stop-file 이 생기거나 SIGTERM 을 받으면 끝낸다.
- click. 위와 같이 찍으면서 --places 의 지점 버튼 (.places button, 이름 정확히 일치) 을 차례로 누른다. 버튼마다 누른 sim 시각,
  수락 (/api/state 에 그 목적지 임무가 뜸) 까지 벽시계 초, 화면 문구, 계획 선 ({t_sim, pts}, 바뀔 때만), 끝 (last.result) 을
  app.json 에 남긴다. 도착 오차는 정답 자세 (녹화 frames.csv) 로 영상 도구가 잰다 (이 도구는 ROS 를 모른다).
쓰기: ~/Jazzy/Isaac/venvs/web/bin/python app_rec.py --out <폴더> [--port 8093] [--mode watch|click] [--places 약국,"입원실 A",로비]
"""
import argparse
import json
import os
import signal
import time
import urllib.error
import urllib.request

VIEW = {"width": 1280, "height": 680}
STOP = {"flag": False}


def note_plan(plans, pts, t_sim):
    """계획 선 pts 가 앞 기록과 다르면 {t_sim, pts} 를 더한다 (delivery_tour.note_plan 과 같은 규칙)."""
    if pts and (not plans or plans[-1]["pts"] != pts):
        plans.append({"t_sim": round(float(t_sim), 2), "pts": pts})


def csv_row(i, wall, f, s):
    """app.csv 한 줄: 번호, 벽시계 초, sim 시각, 파일, 임무 목적지, 구간 k, 마지막 결과."""
    m, last = s.get("mission") or {}, s.get("last") or {}
    t = s.get("t_sim")
    return (f"{i},{wall:.3f},{'' if t is None else t},{f},{m.get('dest', '')},{'' if not m else m.get('k')},"
            f"{last.get('result', '')}\n")


class AppRec:
    def __init__(self, out, port, every):
        self.out, self.base, self.every = out, f"http://127.0.0.1:{port}", every
        os.makedirs(os.path.join(out, "shots"), exist_ok=True)
        self.csv = open(os.path.join(out, "app.csv"), "w")
        self.csv.write("i,wall_s,t_sim,file,dest,k,last\n")
        self.i, self.w0, self.next_t, self.page, self.last_state = 0, time.monotonic(), 0.0, None, {}

    def state(self):
        try:
            with urllib.request.urlopen(self.base + "/api/state", timeout=5) as f:
                return json.loads(f.read())
        except (urllib.error.URLError, ConnectionError, TimeoutError, ValueError):
            return {}

    def tick(self):
        """/api/state 를 새로 읽고, 찍을 때가 되었으면 한 장 찍어 그 상태를 app.csv 에 남긴다. 돌려주는 값은 방금 읽은 상태."""
        s = self.state()
        now = time.monotonic() - self.w0
        if now >= self.next_t:
            self.next_t = now + self.every
            f = f"shots/{self.i:06d}.jpg"
            self.page.screenshot(path=os.path.join(self.out, f), type="jpeg", quality=85)
            self.csv.write(csv_row(self.i, now, f, s))
            self.i += 1
            if self.i % 200 == 0:
                self.csv.flush()
        self.last_state = s
        return s

    def text(self, sel):
        return self.page.locator(sel).inner_text().strip()

    def wait(self, cond, timeout, plans=None):
        """찍기를 계속하며 cond(state) 가 참이 될 때까지 (벽시계 timeout 초). 참이 된 state 또는 None. plans 가 있으면 계획 선을 모은다."""
        end = time.monotonic() + timeout
        while time.monotonic() < end and not STOP["flag"]:
            s = self.tick()
            if plans is not None and s:
                note_plan(plans, s.get("plan"), s.get("t_sim") or 0.0)
            if s and cond(s):
                return s
            time.sleep(0.05)
        return None

    def click(self, place, timeout, dwell):
        """지점 버튼 하나를 눌러 끝날 때까지 본다 → 기록 dict. 수락·끝은 페이지 문구가 바뀐 순간으로 잰다 (페이지는 0.2 s 마다 읽음)."""
        rec = {"place": place}
        s = self.wait(lambda s: s.get("ready") and s.get("mission") is None, 600.0)
        if s is None:
            rec["result"] = "not_ready"
            return rec
        btn = [b for b in self.page.locator(".places button").all() if b.inner_text().strip() == place]
        if len(btn) != 1:
            rec["result"] = f"button_not_found ({len(btn)})"
            return rec
        rec["t_click"], w0, rec["plans"] = s.get("t_sim"), time.monotonic(), []
        btn[0].click()  # playwright 는 버튼이 켜질 때까지 기다렸다 누른다
        s = self.wait(lambda s: self.text("#m-title").startswith(place) and self.text("#m-title").endswith("가는 중"), 10.0, rec["plans"])
        if s is None:
            rec["result"], rec["last"], rec["title"] = "not_accepted", self.last_state.get("last"), self.text("#m-title")
            return rec
        rec["accept_wall_s"], rec["t_accept"], rec["title"] = round(time.monotonic() - w0, 2), s.get("t_sim"), self.text("#m-title")
        m = s.get("mission") or {}
        rec["legs"], rec["from"] = m.get("legs"), m.get("from")

        def ended(s):
            m = s.get("mission")
            if m is not None and m.get("legs"):  # goal_web 이 도착 yaw 를 들어온 방향으로 바꿀 수 있어 마지막 것을 남긴다 (12-05)
                rec["legs"] = m["legs"]
            return m is None and self.text("#m-title") == "대기 중"

        s = self.wait(ended, timeout, rec["plans"])
        if s is None:
            rec["result"] = "timeout"
            return rec
        rec["t_end"], rec["last"], rec["end_msg"] = s.get("t_sim"), s.get("last"), self.text("#m-msg")
        rec["result"] = (s.get("last") or {}).get("result")
        t_end = (rec.get("t_end") or 0.0) + dwell
        self.wait(lambda s: (s.get("t_sim") or 0.0) >= t_end, dwell * 20 + 10.0)
        return rec


def main():
    from playwright.sync_api import sync_playwright

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=8093)
    ap.add_argument("--mode", choices=("watch", "click"), default="watch")
    ap.add_argument("--places", default="", help="click 모드에서 차례로 누를 지점 이름 (쉼표)")
    ap.add_argument("--every", type=float, default=0.3, help="찍는 간격 [벽시계 s]")
    ap.add_argument("--timeout", type=float, default=1800.0, help="지점 하나의 벽시계 상한 [s]")
    ap.add_argument("--dwell", type=float, default=3.0, help="도착 뒤 다음 버튼까지 sim 초")
    ap.add_argument("--stop-file", default=None, help="watch 모드는 이 파일이 생기면 끝낸다")
    args = ap.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: STOP.update(flag=True))
    signal.signal(signal.SIGINT, lambda *_: STOP.update(flag=True))
    rec = AppRec(args.out, args.port, args.every)
    rep = {"mode": args.mode, "port": args.port, "every": args.every, "start_wall": time.strftime("%F %T"), "clicks": []}
    with sync_playwright() as p:
        browser = p.chromium.launch()
        rec.page = browser.new_page(viewport=VIEW, locale="ko-KR")
        for _ in range(600):  # goal_web 이 뜰 때까지
            try:
                rec.page.goto(rec.base + "/", wait_until="load", timeout=5000)
                break
            except Exception:  # noqa: BLE001 (playwright 연결 거부·시간 초과)
                if STOP["flag"]:
                    break
                time.sleep(1.0)
        try:
            if args.mode == "click":
                for place in [s.strip() for s in args.places.split(",") if s.strip()]:
                    r = rec.click(place, args.timeout, args.dwell)
                    rep["clicks"].append(r)
                    print(f"[app_rec] {place}: {r.get('result')} 수락 {r.get('accept_wall_s')} s 계획 선 {len(r.get('plans', []))} 번", flush=True)
                    if r.get("result") != "done" or STOP["flag"]:
                        break
            else:
                while not STOP["flag"] and not (args.stop_file and os.path.exists(args.stop_file)):
                    rec.tick()
                    time.sleep(0.05)
        finally:
            rec.csv.close()
            rep["end_wall"], rep["shots"] = time.strftime("%F %T"), rec.i
            with open(os.path.join(args.out, "app.json"), "w") as f:
                json.dump(rep, f, ensure_ascii=False, indent=1)
            browser.close()
    print(f"[app_rec] 끝: 화면 {rec.i} 장, 버튼 {len(rep['clicks'])}", flush=True)


if __name__ == "__main__":
    main()
