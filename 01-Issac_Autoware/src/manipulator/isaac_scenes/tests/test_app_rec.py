# 앱 녹화 (app_rec.py) 시험: 진짜 goal_web 페이지를 내주는 흉내 서버로 click·watch 모드를 Isaac·ROS 없이 끝까지 돌린다
# 실행: ~/Jazzy/Isaac/venvs/web/bin/python tests/test_app_rec.py (isaac_scenes 폴더에서). playwright 가 없으면 건너뛴다
import csv
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import app_rec  # noqa: E402

PAGE = os.path.join(HERE, "..", "..", "autoware_isaac_interface", "web", "goal_web.html")
PLACES = [("약국", 0.0, 0.0), ("입원실 A", 10.0, 0.0), ("로비", 5.0, 6.0)]


class FakeApp:
    """goal_web 흉내: go 를 받으면 임무 (구간 1개) 를 1.2 s (벽시계) 동안 진행하고 도착으로 끝낸다. t_sim = 벽시계 × 0.5.
    0.6 s 뒤 구간 도착 yaw 를 0 → 134.1 로 바꾼다 (goal_web 이 도착 방향을 들어온 방향으로 바꾸는 흉내, 12-05)."""

    def __init__(self):
        self.t0, self.lock, self.mission, self.last, self.pos = time.monotonic(), threading.Lock(), None, None, (0.0, 0.0)

    def t_sim(self):
        return round((time.monotonic() - self.t0) * 0.5, 3)

    def state(self):
        with self.lock:
            m, plan = self.mission, None
            if m is not None and time.monotonic() - m["w0"] > 1.2:
                self.pos = (m["x"], m["y"])
                self.last = {"result": "done", "message": f"도착: {m['dest']}", "dest": m["dest"], "from": m["from"], "legs_done": 1, "legs": 1}
                self.mission = m = None
            if m is not None:
                plan = [[self.pos[0], self.pos[1]], [m["x"], m["y"]]] if time.monotonic() - m["w0"] > 0.3 else None
            return {"ready": True, "why": None, "loc": "INITIALIZED", "mode": "AUTONOMOUS" if m else "STOP", "route": "SET" if m else "UNSET",
                    "robot": {"x": self.pos[0], "y": self.pos[1], "yaw": 0.0, "v": 0.0}, "last": self.last, "plan": plan, "arm": None,
                    "t_sim": self.t_sim(),
                    "mission": None if m is None else {"dest": m["dest"], "from": m["from"], "k": 0, "phase": "주행",
                                                       "legs": [{"name": m["dest"], "x": m["x"], "y": m["y"],
                                                                 "yaw": 134.1 if time.monotonic() - m["w0"] > 0.6 else 0.0}]}}

    def go(self, place):
        with self.lock:
            p = next((q for q in PLACES if q[0] == place), None)
            if p is None or self.mission is not None:
                return {"ok": False, "message": "거절"}
            frm = next((q[0] for q in PLACES if (q[1], q[2]) == self.pos), "?")
            self.mission = {"dest": place, "from": frm, "x": p[1], "y": p[2], "w0": time.monotonic()}
            return {"ok": True, "message": f"{place} 출발"}


def serve(app):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def reply(self, ctype, body):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/":
                self.reply("text/html; charset=utf-8", open(PAGE, "rb").read())
            elif path == "/api/map":
                body = {"origin": None, "res": 0.1, "size": [1, 1], "window_m": 30.0, "places": [{"name": n, "x": x, "y": y} for n, x, y in PLACES],
                        "links": [[0, 1], [1, 2]]}
                self.reply("application/json; charset=utf-8", json.dumps(body, ensure_ascii=False).encode())
            elif path == "/api/state":
                self.reply("application/json; charset=utf-8", json.dumps(app.state(), ensure_ascii=False).encode())
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n).decode() or "{}")
            self.reply("application/json; charset=utf-8", json.dumps(app.go(body.get("place")), ensure_ascii=False).encode())

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def test_note_plan_and_csv_row():
    plans = []
    app_rec.note_plan(plans, None, 1.0)
    app_rec.note_plan(plans, [[0, 0], [1, 1]], 2.004)
    app_rec.note_plan(plans, [[0, 0], [1, 1]], 3.0)
    assert plans == [{"t_sim": 2.0, "pts": [[0, 0], [1, 1]]}]
    row = app_rec.csv_row(3, 1.23456, "shots/000003.jpg", {"t_sim": 4.5, "mission": {"dest": "약국", "k": 0}, "last": None})
    assert row == "3,1.235,4.5,shots/000003.jpg,약국,0,\n"
    assert app_rec.csv_row(0, 0.0, "f", {}) == "0,0.000,,f,,,\n"


def run(args, timeout=120):
    return subprocess.run([sys.executable, os.path.join(HERE, "..", "app_rec.py")] + args, capture_output=True, text=True, timeout=timeout)


def test_click_and_watch_end_to_end():
    try:
        import playwright  # noqa: F401
    except ImportError:
        print("skip: playwright 없음 (web venv 로 실행)")
        return
    app = FakeApp()
    srv = serve(app)
    port = str(srv.server_address[1])
    tmp = tempfile.mkdtemp(prefix="app_rec_")
    try:
        r = run(["--out", os.path.join(tmp, "click"), "--port", port, "--mode", "click", "--places", "입원실 A,로비", "--every", "0.2",
                 "--dwell", "0.5"])
        assert r.returncode == 0, r.stderr[-2000:]
        rep = json.load(open(os.path.join(tmp, "click", "app.json")))
        assert [c["place"] for c in rep["clicks"]] == ["입원실 A", "로비"] and all(c["result"] == "done" for c in rep["clicks"]), rep
        a, b = rep["clicks"]
        assert a["title"] == "입원실 A로 가는 중" and b["title"] == "로비로 가는 중" and a["accept_wall_s"] < 3.0
        assert a["end_msg"] == "도착: 입원실 A" and a["from"] == "약국" and b["from"] == "입원실 A"
        assert a["plans"] and a["plans"][0]["pts"][-1] == [10.0, 0.0] and a["t_click"] <= a["t_accept"] <= a["t_end"]
        assert a["legs"] == [{"name": "입원실 A", "x": 10.0, "y": 0.0, "yaw": 134.1}] and b["legs"][-1]["yaw"] == 134.1  # 바뀐 yaw 를 남김
        rows = list(csv.DictReader(open(os.path.join(tmp, "click", "app.csv"))))
        assert len(rows) == rep["shots"] >= 5 and all(os.path.exists(os.path.join(tmp, "click", x["file"])) for x in rows)
        assert any(x["dest"] == "로비" for x in rows) and float(rows[-1]["t_sim"]) > float(rows[0]["t_sim"])
        stop = os.path.join(tmp, "stop")
        p = subprocess.Popen([sys.executable, os.path.join(HERE, "..", "app_rec.py"), "--out", os.path.join(tmp, "watch"), "--port", port,
                              "--every", "0.2", "--stop-file", stop], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        time.sleep(4.0)
        open(stop, "w").close()
        out, err = p.communicate(timeout=60)
        assert p.returncode == 0, err[-2000:]
        w = json.load(open(os.path.join(tmp, "watch", "app.json")))
        assert w["mode"] == "watch" and w["shots"] >= 3 and w["clicks"] == []
    finally:
        srv.shutdown()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
