# goal_web 시험 (ROS 환경에서 import). 출발 문구의 조사 고르기 ('로' / '으로'), 도착 방향을 들어온 방향으로 바꾸기, 도로 위 지점 차로 자리 (가짜 self)
import types

from autoware_isaac_interface import place_graph as pg
from autoware_isaac_interface.goal_web import GoalWeb, ro
from autoware_isaac_interface.road_lanes import RoadLanes


def test_ro_particle():
    names = ["접수", "로비", "약국", "응급실", "병동 입구", "외래 동쪽", "진료실 1", "진료실 3", "입원실 A"]
    assert [n + ro(n) for n in names] == ["접수로", "로비로", "약국으로", "응급실로", "병동 입구로", "외래 동쪽으로", "진료실 1로",
                                          "진료실 3으로", "입원실 A로"]


class Log:
    def __init__(self):
        self.lines = []

    def info(self, s):
        self.lines.append(s)

    warn = info


def fake(legs, end_yaw, fallback=None, lanes=None, xy=((1.0, 2.0), (5.0, 2.0))):
    """face_approach·fail·차로 자리가 쓰는 것만 가진 가짜 노드 (지점 0 은 입원실처럼 0°·180°, 지점 1 은 동서남북)."""
    log = Log()
    s = types.SimpleNamespace(mission={"legs": legs, "k": 0, "phase": "plan", "fallback": fallback}, plan_end_yaw=end_yaw,
                              hd=[(0.0, 180.0), pg.CARDINALS], log=log, get_logger=lambda: log, lanes=lanes, xy=list(xy))
    s.enter = lambda phase: s.mission.update(phase=phase)
    s.leg_xy = lambda i, yaw: GoalWeb.leg_xy(s, i, yaw)
    s.lane_twins = lambda q: GoalWeb.lane_twins(s, q)
    s.spots = [[q] + (s.lane_twins(q) if lanes is not None else []) for q in s.xy]
    return s


def test_face_approach_resets_arrival_yaw_once_per_leg():
    """끝 회전이 15° 를 넘으면 도착 yaw 를 들어온 방향으로 바꾸고 True, 같은 구간 두 번째는 False 다 (12-05 S0c 약국 → 입원실 A)."""
    s = fake([(0, 1.0, 2.0, 0.0)], 134.1)
    assert GoalWeb.face_approach(s) is True and s.mission["legs"] == [(0, 1.0, 2.0, 134.1)] and s.mission["yaw_reset_k"] == 0
    assert "도착 방향 0.0° → 134.1°" in s.log.lines[0] and "끝 회전 -134.1°" in s.log.lines[0]
    assert GoalWeb.face_approach(s) is False and len(s.log.lines) == 1  # 다시 짠 계획이 같은 접선이면 그대로 (로그 없음)
    s.plan_end_yaw = 60.0  # 다시 짠 계획 끝 방향이 또 달라도 한 구간에 한 번만 바꾸고, 경고만 남긴다
    assert GoalWeb.face_approach(s) is False and s.mission["legs"] == [(0, 1.0, 2.0, 134.1)] and "그대로 간다" in s.log.lines[1]
    s.mission["legs"].append((1, 5.0, 2.0, 90.0))
    s.mission["k"], s.plan_end_yaw = 1, 95.0
    assert GoalWeb.face_approach(s) is False and s.mission["legs"][1] == (1, 5.0, 2.0, 90.0)  # 다음 구간, 끝 회전 5° 는 그대로
    s.plan_end_yaw = 120.0
    assert GoalWeb.face_approach(s) is True and s.mission["legs"][1] == (1, 5.0, 2.0, 120.0)
    assert GoalWeb.face_approach(fake([(0, 1.0, 2.0, 0.0)], None)) is False  # 계획 끝 방향을 모르면 그대로


def test_fallback_clears_the_reset_mark():
    """다시 정한 한 구간이 거절돼 지점 그래프로 되돌리면 첫 그래프 구간도 도착 방향을 본다. 되돌림 구간 자체는 바뀌지 않는다."""
    graph = [(1, 5.0, 2.0, 90.0), (0, 1.0, 2.0, 0.0)]
    s = fake([graph[-1]], 134.1, fallback=graph)
    assert GoalWeb.face_approach(s) is True and graph[-1] == (0, 1.0, 2.0, 0.0)
    s.mission["phase"] = "set"
    GoalWeb.fail(s, "route 거절")
    assert s.mission["legs"] is graph and s.mission["phase"] == "wait_stop" and s.mission["yaw_reset_k"] is None
    s.plan_end_yaw = 120.0
    assert GoalWeb.face_approach(s) is True and s.mission["legs"][0] == (1, 5.0, 2.0, 120.0)


SITE = RoadLanes([[135.0, -46.25, 12.0], [249.5, -46.25, 12.0], [249.5, 24.75, 12.0], [135.0, 24.75, 12.0]], 3.5)  # 부지 순환로


def test_road_place_lane_spot_and_at_place():
    """도로 위 지점 (도로 북쪽 170, 26.5) 은 도착 yaw 의 오른쪽 차로에 서고, 두 차로 자리 모두 그 지점이다. 광장 지점은 그대로 (12-06)."""
    s = fake([], None, lanes=SITE, xy=((170.0, 26.5), (192.2, 45.0)))
    assert GoalWeb.leg_xy(s, 0, 0.0) == (170.0, 23.0) and GoalWeb.leg_xy(s, 0, 180.0) == (170.0, 26.5)
    assert GoalWeb.leg_xy(s, 0, 90.0) == (170.0, 26.5) and GoalWeb.leg_xy(s, 1, 0.0) == (192.2, 45.0)
    assert GoalWeb.lane_legs(s, [(1, 192.2, 45.0, 90.0), (0, 170.0, 26.5, 0.0)]) == [(1, 192.2, 45.0, 90.0), (0, 170.0, 23.0, 0.0)]
    assert len(s.spots[0]) == 3 and len(s.spots[1]) == 1
    assert GoalWeb.place_at(s, (170.2, 23.1)) == 0 and GoalWeb.place_at(s, (170.0, 26.4)) == 0
    assert GoalWeb.place_at(s, (170.0, 24.75)) is None and GoalWeb.place_at(s, (192.0, 45.3)) == 1
    plain = fake([], None, xy=((170.0, 26.5),))  # 차로 없음 (planner:=freespace) 은 지점 자리 그대로
    assert GoalWeb.leg_xy(plain, 0, 0.0) == (170.0, 26.5) and GoalWeb.place_at(plain, (170.0, 23.0)) is None


def test_face_approach_moves_road_spot_with_new_yaw():
    """도로 위 지점에서 도착 방향을 바꾸면 차로 자리도 새 방향의 차로로 다시 정한다."""
    s = fake([(0, 170.0, 23.0, 0.0)], 180.0, lanes=SITE, xy=((170.0, 26.5), (192.2, 45.0)))
    assert GoalWeb.face_approach(s) is True and s.mission["legs"] == [(0, 170.0, 26.5, 180.0)]
    assert "차로 자리 (170.00, 23.00) → (170.00, 26.50)" in s.log.lines[0]
    s = fake([(1, 192.2, 45.0, 90.0)], 0.0, lanes=SITE, xy=((170.0, 26.5), (192.2, 45.0)))  # 광장 지점은 자리 그대로
    assert GoalWeb.face_approach(s) is True and s.mission["legs"] == [(1, 192.2, 45.0, 0.0)] and "차로 자리" not in s.log.lines[0]


# --- 12-13 웹 실시간 화면 (MJPEG) · 배달 일 잠금 ---
import os  # noqa: E402
import time  # noqa: E402

from autoware_isaac_interface import goal_web as gw  # noqa: E402


def test_mjpeg_part_and_read_live(tmp_path):
    part = gw.mjpeg_part(b"\xff\xd8abc\xff\xd9")
    head, body = part.split(b"\r\n\r\n", 1)
    assert head.startswith(f"--{gw.MJPEG_BOUNDARY}".encode()) and b"Content-Length: 7" in head and body == b"\xff\xd8abc\xff\xd9\r\n"
    p = str(tmp_path / "live.jpg")
    assert gw.read_live(p, None) == (None, None)  # 아직 없음
    with open(p + ".tmp", "wb") as f:
        f.write(b"one")
    os.replace(p + ".tmp", p)
    data, key = gw.read_live(p, None)
    assert data == b"one" and gw.read_live(p, key) == (None, key)  # 바뀌지 않으면 안 보냄
    time.sleep(0.01)
    with open(p + ".tmp", "wb") as f:
        f.write(b"second")
    os.replace(p + ".tmp", p)
    data2, key2 = gw.read_live(p, key)
    assert data2 == b"second" and key2 != key


def job_node(job=None, mission=None, mode=1, arm="STOWED", arm_age=0.0, ready=None):
    jobs = types.SimpleNamespace(token="tok", job=job, label=lambda j: "빨강 → 입원실 B")
    s = types.SimpleNamespace(jobs=jobs, mission=mission, mode=mode, arm=arm, arm_t=None if arm is None else time.monotonic() - arm_age)
    s.not_ready = lambda: ready
    return s


def test_job_running_only_blocks_people():
    j = {"n": 1}
    s = job_node(job=j)
    assert GoalWeb.job_running(s, {"token": None}) is j and GoalWeb.job_running(s, {"token": "nope"}) is j
    assert GoalWeb.job_running(s, {"token": "tok"}) is None  # 일 자신의 주행 요청
    assert GoalWeb.job_running(job_node(), {"token": None}) is None
    assert GoalWeb.job_running(types.SimpleNamespace(jobs=None), {"token": None}) is None


def test_deliver_block_reasons():
    assert GoalWeb.deliver_block(job_node()) is None
    assert "이동 중" in GoalWeb.deliver_block(job_node(mission={"k": 0}))
    assert "이동 중" in GoalWeb.deliver_block(job_node(mode=gw.AUTO))
    assert GoalWeb.deliver_block(job_node(ready="측위 전")) == "측위 전"
    assert "팔 상태" in GoalWeb.deliver_block(job_node(arm=None))
    assert "끊겼다" in GoalWeb.deliver_block(job_node(arm_age=gw.ARM_STALE + 1.0))
    assert "다시 띄워야" in GoalWeb.deliver_block(job_node(arm="FAULT"))
    assert "CARRY" in GoalWeb.deliver_block(job_node(arm="CARRY"))
