# goal_web 웹 배달 일 관리 (web_jobs) 시험: 장부 (쓴 큐브·받은 방·모르는 큐브), 다시 채우기, 진행 줄, 멈추기 (ROS 없음, 가짜 임무 프로세스)
import json
import os
import subprocess

import pytest

from autoware_isaac_interface import web_jobs as wj

SCN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "isaac_scenes", "config", "deliver_basket_v4_verify.yaml")


class FakeProc:
    def __init__(self):
        self.code, self.pid = None, -1

    def poll(self):
        return self.code

    def wait(self, timeout=None):
        return self.code


class Spawner:
    """start 가 부르는 spawn 대신. 마지막 일의 argv·env·로그 경로와 가짜 프로세스를 남긴다."""

    def __init__(self):
        self.calls = []

    def __call__(self, argv, log_path, env):
        p = FakeProc()
        self.calls.append({"argv": argv, "log": log_path, "env": env, "proc": p})
        return p

    def finish(self, summary, log="[deliver] 주행 시작 → 약국\n[deliver] 1/1 큐브 0 → 입원실 B 배달 완료\n"):
        c = self.calls[-1]
        with open(c["log"], "w") as f:
            f.write(log)
        if summary is not None:
            out = c["argv"][c["argv"].index("--out") + 1]
            with open(out, "w") as f:
                json.dump({"summary": summary}, f)
        c["proc"].code = 0


@pytest.fixture
def jobs(tmp_path):
    sp = Spawner()
    return wj.Jobs(SCN, 8093, str(tmp_path / "jobs"), spawn=sp), sp


def test_info_names(jobs):
    j, _ = jobs
    info = j.info()
    assert [c["name"] for c in info["cubes"]] == ["빨강", "초록", "파랑"]
    assert [r["id"] for r in info["rooms"]] == ["ward_a", "ward_b", "ward_c"] and info["home"] == "약국"


def test_last_progress():
    assert wj.last_progress("x\n[deliver] 주행 시작 → 약국\n[INFO] y\n[deliver] 팔 pick pharmacy 0\n") == "팔 pick pharmacy 0"
    assert wj.last_progress("[INFO] 없음\n") is None


def test_deliver_ledger_and_refill(jobs):
    j, sp = jobs
    assert j.why_not("deliver", None, "ward_b") and j.why_not("deliver", 0, "pharmacy") and j.why_not("deliver", 7, "ward_b")
    assert j.why_not("deliver", 0, "ward_b") is None
    j.start("deliver", 0, "ward_b")
    c = sp.calls[-1]
    assert c["argv"][:4] == ["ros2", "run", wj.PKG, "deliver_mission"] and c["argv"][-4:] == ["--cube", "0", "--to", "ward_b"]
    assert c["env"]["GOAL_WEB_JOB_TOKEN"] == j.token and "--port" in c["argv"] and "8093" in c["argv"]
    assert "다른 일" in j.why_not("refill") and not j.poll()  # 도는 중
    sp.finish({"all_placed": True, "place_err_max_m": 0.012})
    j.job["read_t"] = -1e9  # 진행 줄을 바로 읽게
    assert j.poll() and j.job is None and j.last["ok"] and "1.2 cm" in j.last["message"]
    assert j.used == {0: "ward_b"} and j.got == {"ward_b": 0}
    assert "이미" in j.why_not("deliver", 0, "ward_a") and "이미 받았다" in j.why_not("deliver", 1, "ward_b")
    assert j.why_not("deliver", 1, "ward_a") is None
    st = j.state()
    assert st["used"] == {"0": "입원실 B"} and st["got"] == {"입원실 B": 0} and st["job"] is None
    j.start("refill")
    assert sp.calls[-1]["argv"][-1] == "--reset"
    sp.finish({"refill": {"ok": True, "note": "reset (seq 1): 큐브 다시 놓음"}})
    assert j.poll() and j.last["ok"] and j.used == {} and j.got == {}


def test_failed_and_lost_jobs(jobs):
    j, sp = jobs
    j.start("deliver", 2, "ward_c")
    sp.finish({"all_placed": False, "skipped": ["집기 실패: 시험"]})
    assert j.poll() and not j.last["ok"] and "집기 실패" in j.last["message"] and j.unknown == {2}
    assert "자리를 모른다" in j.why_not("deliver", 2, "ward_a") and j.why_not("deliver", 1, "ward_c") is None
    j.start("deliver", 1, "ward_c")
    sp.finish(None)  # 결과 JSON 없이 끝남
    assert j.poll() and "결과 없이" in j.last["message"] and j.unknown == {1, 2}
    j.start("refill")
    sp.finish({"refill": {"ok": False, "reason": "팔이 STOWED 가 아니다 (CARRY)"}})
    assert j.poll() and not j.last["ok"] and "STOWED" in j.last["message"] and j.unknown == {1, 2}


def test_progress_and_state_while_running(jobs):
    j, sp = jobs
    j.start("deliver", 0, "ward_a")
    with open(sp.calls[-1]["log"], "w") as f:
        f.write("[deliver] 주행 시작 → 약국\n[deliver] 팔 pick pharmacy 0\n")
    j.job["read_t"] = -1e9
    assert not j.poll() and j.state()["job"]["progress"] == "팔 pick pharmacy 0" and j.state()["job"]["label"] == "빨강 → 입원실 A"


def test_kill_ends_real_process_group(tmp_path):
    """멈추기는 setsid 로 띄운 그룹만 KILL 하고, 그 큐브는 자리를 모르는 것으로 둔다."""
    def spawn(argv, log_path, env):
        with open(log_path, "wb") as log:
            return subprocess.Popen(["sleep", "30"], stdout=log, stderr=subprocess.STDOUT, start_new_session=True)

    j = wj.Jobs(SCN, 8093, str(tmp_path / "jobs"), spawn=spawn)
    j.start("deliver", 1, "ward_a")
    proc = j.job["proc"]
    assert os.getpgid(proc.pid) == proc.pid  # 새 그룹
    assert j.kill("멈춤 (시험)") and proc.poll() is not None and j.job is None
    assert j.last["message"] == "멈춤 (시험)" and not j.last["ok"] and j.unknown == {1}
    assert not j.kill("두 번째")


def test_not_basket_scenario(tmp_path):
    p = tmp_path / "s.yaml"
    p.write_text("stations: {a: {place: A}}\ncubes: []\n")
    with pytest.raises(ValueError):
        wj.Jobs(str(p), 8093, str(tmp_path))
