# nav2 중재기 (nav2_arbiter) 의 기본 상한이 지금과 같고 실험 상한 (12-09 drive_speed·wz_inplace·wz_drive) 이 적용되는지, 런치 대체값이 Nav2 설정 (RPP·MPPI) 과 같은지 검사한다
import os
import re

import pytest
import yaml

from autoware_isaac_interface import nav2_arbiter as A

PKG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SERVER = "/nav2/controller_server"
COSTMAP = "/nav2/local_costmap/local_costmap"
FASTEST_LEVEL_V = 1.4  # 12-09 sweep 의 가장 빠른 단계 (L2 drive_speed)


def nav2_yaml(name):
    return yaml.safe_load(open(os.path.join(PKG, "config", "nav2", name)))


def launch_literal(name):
    """런치 let 의 -1 대체값 ($(eval 'X if float(...) < 0 else ...') 의 X)."""
    launch = open(os.path.join(PKG, "launch", "autoware_isaac_interface.launch.xml")).read()
    return float(re.search(rf'<let name="{name}" value="\$\(eval \'([0-9.]+) if float', launch).group(1))


def test_default_caps_are_current_values():
    assert A.caps_from() == (A.V_MAX, A.WZ_INPLACE_MAX, A.WZ_DRIVE_MAX) == (0.85, 0.5, 0.7)
    assert A.caps_from(0.0, 0.0, -1.0) == A.caps_from()  # 0 이하는 지금 값
    a = A.Arbiter()
    assert (a.v_max, a.wz_inplace_max, a.wz_drive_max) == (0.85, 0.5, 0.7)


def test_caps_from_experiment_args():
    assert A.caps_from(1.1, 0.66, 0.93) == (pytest.approx(1.12), 0.66, 0.93)
    assert A.caps_from(1.4, -1, 1.18) == (pytest.approx(1.42), 0.5, 1.18)


@pytest.mark.parametrize("caps, vmax, wzi, wzd", [((), 0.85, 0.5, 0.7), ((1.42, 0.84, 1.18), 1.42, 0.84, 1.18)])
def test_caps_applied(caps, vmax, wzi, wzd):
    # 직진: 궤적 상한이 넉넉하면 직진 상한에서 멈춘다 (가속 1.0 m/s² 라 2 s 틱)
    a = A.Arbiter(*caps)
    assert a.step(2.0, "nav2", None, (3.0, 0.0), 10.0) == (pytest.approx(vmax), 0.0)
    # 제자리 회전: |ωz| 는 제자리 상한에서 자른다
    a = A.Arbiter(*caps)
    assert a.step(1.0, "nav2", None, (0.0, 2.0), 10.0) == (0.0, pytest.approx(wzi))
    # 주행 중 |ωz| 가 주행 상한을 넘으면 v 와 ωz 를 같은 비율로 줄여 곡률을 지킨다
    a = A.Arbiter(*caps)
    vx, wz = a.step(1.0, "nav2", None, (0.6, 2.0), 10.0)
    assert wz == pytest.approx(wzd) and vx == pytest.approx(0.6 * wzd / 2.0)


def test_default_matches_explicit_constants_over_a_sequence():
    """기본 생성과 모듈 상수를 직접 준 생성이 틱마다 같은 명령을 낸다 (불허 감속 포함)."""
    seq = [("nav2", None, (0.9, 0.2), 1.0), ("nav2", None, (0.0, 0.8), 0.9), ("nav2", None, (0.8, 0.9), 0.5),
           ("pause", 1.5, None, 0.5), ("nav2", None, (0.4, -0.3), 0.06), ("mrm", 2.5, None, 0.0)]
    a, b = A.Arbiter(), A.Arbiter(A.V_MAX, A.WZ_INPLACE_MAX, A.WZ_DRIVE_MAX)
    for src, dec, cmd, cap in seq * 5:
        assert a.step(1 / 30, src, dec, cmd, cap) == b.step(1 / 30, src, dec, cmd, cap)


def test_launch_fallbacks_match_controller_yaml():
    """런치는 -1 일 때 controller_server 에 대체값을 넘긴다. 그 값이 controller.param.yaml 과 같아야 기본이 지금과 같다."""
    fp = nav2_yaml("controller.param.yaml")[SERVER]["ros__parameters"]["FollowPath"]
    assert launch_literal("nav2_linear_vel") == fp["desired_linear_vel"] == 0.83
    assert launch_literal("nav2_rotate_vel") == fp["rotate_to_heading_angular_vel"] == 0.5
    assert A.V_MAX == pytest.approx(fp["desired_linear_vel"] + A.V_MARGIN)


def test_mppi_yaml_differs_only_in_follow_path_and_costmap_size():
    """MPPI 설정 (nav2_controller:=mppi) 은 RPP 설정의 사본이고 FollowPath 의 주 제어기·끝 정렬과 local costmap 크기만 다르다.
    costmap 반폭은 가장 빠른 단계의 MPPI 지평 거리보다 커야 한다 (12-09 S0, 6×6 은 L2 직선을 1.07 m/s 에 묶었다).
    런치 대체값은 MPPI 상한 (vx_max·wz_max) 과 같아 L0 에서 두 팔의 상한이 같다."""
    rpp, mppi = nav2_yaml("controller.param.yaml"), nav2_yaml("controller_mppi.param.yaml")
    assert {k: v for k, v in rpp.items() if k not in (SERVER, COSTMAP)} == \
        {k: v for k, v in mppi.items() if k not in (SERVER, COSTMAP)}  # lifecycle
    cr, cm = rpp[COSTMAP]["ros__parameters"], mppi[COSTMAP]["ros__parameters"]
    size = ("width", "height")
    assert {k: v for k, v in cr.items() if k not in size} == {k: v for k, v in cm.items() if k not in size}
    assert (cr["width"], cr["height"]) == (6, 6)  # RPP 팔은 그대로
    pr, pm = rpp[SERVER]["ros__parameters"], mppi[SERVER]["ros__parameters"]
    assert {k: v for k, v in pr.items() if k != "FollowPath"} == {k: v for k, v in pm.items() if k != "FollowPath"}
    fr, fm = pr["FollowPath"], pm["FollowPath"]
    shim = ("plugin", "angular_dist_threshold", "angular_disengage_threshold", "forward_sampling_distance",
            "simulate_ahead_time", "rotate_to_heading_once", "closed_loop", "rotate_to_heading_angular_vel", "max_angular_accel")
    assert {k: fr[k] for k in shim} == {k: fm[k] for k in shim}
    assert fm["primary_controller"] == "nav2_mppi_controller::MPPIController" and fm["rotate_to_goal_heading"] is True
    assert launch_literal("nav2_linear_vel") == fm["vx_max"] == 0.83
    assert launch_literal("nav2_wz_max") == fm["wz_max"] == A.WZ_DRIVE_MAX == 0.7
    horizon_m = FASTEST_LEVEL_V * fm["time_steps"] * fm["model_dt"]
    assert min(cm["width"], cm["height"]) / 2 > horizon_m == pytest.approx(3.92)
