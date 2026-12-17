# goal_web 웹 배달 일 관리: deliver_mission 한 건 배달·다시 채우기를 setsid 로 띄우고 지켜보며, 쓴 큐브·받은 방 장부를 가진다
"""goal_web 의 웹 배달 일 (job) 관리.

- 일 하나만 돈다. 배달은 ``deliver_mission --cube N --to ROOM``, 다시 채우기는 ``deliver_mission --reset`` 이다.
  setsid (새 세션 = 새 프로세스 그룹) 로 띄워 멈추기·종료 때 그 그룹만 KILL 한다 (임무 노드는 INT·TERM 을 무시한다).
- 일에는 GOAL_WEB_JOB_TOKEN 을 주어 goal_web 이 일의 주행 요청과 사람의 이동 클릭을 구분하게 한다.
- 장부. 이번 회차에 배달한 큐브 → 방, 받은 방 → 큐브, 결과를 모르는 큐브 (실패·멈춤) 를 가진다.
  다시 채우기가 성공하면 비운다. 장면은 방 탁자 자리가 하나라 한 회차에 방마다 한 건만 받는다.
- ROS 를 쓰지 않는다 (goal_web 타이머가 poll 을 부른다). 시험은 spawn 을 바꿔 끼운다.
"""
import json
import os
import secrets
import signal
import subprocess
import time

import yaml

PKG = "autoware_isaac_interface"
COLOR = {"cube_red": "빨강", "cube_green": "초록", "cube_blue": "파랑"}
PROGRESS_EVERY = 1.0  # [wall s] 일 로그에서 진행 줄을 다시 읽는 간격
TAIL = 4096  # [B] 진행 줄을 찾을 로그 끝 크기


def last_progress(text):
    """일 로그 끝에서 마지막 '[deliver] …' 줄 (없으면 None)."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip().startswith("[deliver]")]
    return lines[-1][len("[deliver]"):].strip() if lines else None


def default_spawn(argv, log_path, env):
    """새 세션으로 띄운다 (PGID = PID). stdout·stderr 는 일 로그."""
    with open(log_path, "wb") as log:
        return subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env,
                                start_new_session=True)


class Jobs:
    def __init__(self, scenario, port, out_dir, spawn=default_spawn):
        self.scenario, self.port, self.out_dir, self.spawn = os.path.expanduser(scenario), int(port), os.path.expanduser(out_dir), spawn
        with open(self.scenario) as f:
            sc = yaml.safe_load(f)
        tour, st = list(sc.get("tour") or []), sc["stations"]
        if not sc.get("basket") or len(tour) < 2:
            raise ValueError(f"바구니 시나리오 (basket·tour) 가 아니다: {self.scenario}")
        self.home = tour[0]
        self.rooms = [k for k in st if k not in (tour[0], tour[-1])]
        self.place = {k: v["place"] for k, v in st.items()}
        classes = (sc.get("appearance") or {}).get("classes") or []
        self.cubes = [COLOR.get(classes[i], f"큐브 {i}") if i < len(classes) else f"큐브 {i}" for i in range(len(sc["cubes"]))]
        self.token = secrets.token_hex(8)
        self.job, self.last, self.n = None, None, 0
        self.used, self.got, self.unknown = {}, {}, set()  # 큐브 → 방, 방 → 큐브, 결과를 모르는 큐브

    # ---------------------------------------------------------------- 페이지용
    def info(self):
        """페이지가 처음 한 번 읽는 목록 (/api/map 의 deliver)."""
        return {"cubes": [{"id": i, "name": n} for i, n in enumerate(self.cubes)],
                "rooms": [{"id": r, "name": self.place[r]} for r in self.rooms], "home": self.place[self.home]}

    def state(self):
        j = self.job
        return {"job": None if j is None else {k: j[k] for k in ("kind", "cube", "room", "n", "progress")} | {
                    "elapsed_s": round(time.monotonic() - j["t0"]), "label": self.label(j)},
                "last": self.last, "used": {str(k): self.place[v] for k, v in self.used.items()},
                "got": {self.place[k]: v for k, v in self.got.items()}, "unknown": sorted(self.unknown)}

    def label(self, j):
        return "다시 채우기" if j["kind"] == "refill" else f"{self.cubes[j['cube']]} → {self.place[j['room']]}"

    # ---------------------------------------------------------------- 검사
    def why_not(self, kind, cube=None, room=None):
        """장부·인자로 본 거절 이유 (주행·팔 상태는 goal_web 이 본다). 받을 수 있으면 None."""
        if self.job is not None:
            return f"다른 일이 도는 중이다 ({self.label(self.job)})"
        if kind == "refill":
            return None
        if not isinstance(cube, int) or not 0 <= cube < len(self.cubes):
            return f"물건을 고른다 (0–{len(self.cubes) - 1})"
        if room not in self.rooms:
            return "방을 고른다"
        if cube in self.unknown:
            return f"{self.cubes[cube]} 큐브는 지난 일이 끝나지 않아 자리를 모른다. 다시 채우기를 먼저 누른다"
        if cube in self.used:
            return f"{self.cubes[cube]} 큐브는 이미 {self.place[self.used[cube]]} 에 배달했다. 다시 채우기를 먼저 누른다"
        if room in self.got:
            return f"{self.place[room]} 은 이번 회차에 이미 받았다 (탁자 자리가 하나). 다시 채우기를 먼저 누른다"
        return None

    # ---------------------------------------------------------------- 띄우기·지켜보기·끝내기
    def start(self, kind, cube=None, room=None):
        """일을 띄운다 (why_not 이 None 일 때만 부른다). 페이지에 보일 글."""
        self.n += 1
        os.makedirs(self.out_dir, exist_ok=True)
        stem = os.path.join(self.out_dir, f"job_{self.n:02d}_{kind}")
        argv = ["ros2", "run", PKG, "deliver_mission", "--scenario", self.scenario, "--port", str(self.port), "--out", stem + ".json"]
        argv += ["--reset"] if kind == "refill" else ["--cube", str(cube), "--to", room]
        proc = self.spawn(argv, stem + ".log", dict(os.environ, GOAL_WEB_JOB_TOKEN=self.token))
        with open(stem + ".pgid", "w") as f:  # stop_web.sh 가 goal_web 보다 먼저 이 그룹을 끝낼 수 있게
            f.write(f"{proc.pid}\n")
        self.job = {"kind": kind, "cube": cube, "room": room, "n": self.n, "proc": proc, "t0": time.monotonic(), "stem": stem,
                    "progress": "시작", "read_t": 0.0}
        return f"{self.label(self.job)} 시작 (일 {self.n})"

    def poll(self):
        """도는 일을 본다. 끝났으면 결과를 읽고 장부를 고친 뒤 True."""
        j = self.job
        if j is None:
            return False
        now = time.monotonic()
        if now - j["read_t"] >= PROGRESS_EVERY:
            j["read_t"] = now
            j["progress"] = self.read_progress(j) or j["progress"]
        if j["proc"].poll() is None:
            return False
        self.end(self.read_summary(j), None)
        return True

    def kill(self, why):
        """도는 일의 프로세스 그룹을 KILL 한다 (멈추기·종료). 팔 동작은 장면 쪽이라 끝까지 간다."""
        j = self.job
        if j is None:
            return False
        if j["proc"].poll() is None:
            try:
                os.killpg(j["proc"].pid, signal.SIGKILL)  # setsid 로 띄워 PGID = PID (우리가 띄운 그룹만)
            except (ProcessLookupError, PermissionError):
                pass
            try:
                j["proc"].wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                pass
        self.end(None, why)
        return True

    def end(self, summary, why):
        j, self.job = self.job, None
        ok = False
        if j["kind"] == "refill":
            ok = bool(((summary or {}).get("refill") or {}).get("ok"))
            if ok:
                self.used, self.got, self.unknown = {}, {}, set()
        else:
            ok = bool((summary or {}).get("all_placed"))
            if ok:
                self.used[j["cube"]], self.got[j["room"]] = j["room"], j["cube"]
            else:
                self.unknown.add(j["cube"])
        if why is None and summary is None:
            why = "일이 결과 없이 끝났다 (로그를 본다)"
        elif why is None and not ok:
            why = self.fail_reason(j, summary)
        self.last = {"label": self.label(j), "n": j["n"], "ok": ok, "message": "완료" if ok else why,
                     "log": j["stem"] + ".log", "elapsed_s": round(time.monotonic() - j["t0"])}
        if ok and j["kind"] == "deliver":
            err = (summary or {}).get("place_err_max_m")
            self.last["message"] = "배달 완료" + (f" (놓기 오차 {err * 100:.1f} cm)" if err is not None else "")

    @staticmethod
    def fail_reason(j, summary):
        if j["kind"] == "refill":
            r = (summary or {}).get("refill") or {}
            return f"다시 채우기 실패: {r.get('reason') or r.get('note')}"
        sk = [s for s in (summary or {}).get("skipped") or [] if s]
        return f"배달 실패: {sk[0]}" if sk else "배달 실패 (로그를 본다)"

    @staticmethod
    def read_progress(j):
        try:
            with open(j["stem"] + ".log", "rb") as f:
                f.seek(0, os.SEEK_END)
                f.seek(max(0, f.tell() - TAIL))
                return last_progress(f.read().decode("utf-8", "replace"))
        except OSError:
            return None

    @staticmethod
    def read_summary(j):
        try:
            with open(j["stem"] + ".json") as f:
                return json.load(f).get("summary")
        except (OSError, ValueError):
            return None
