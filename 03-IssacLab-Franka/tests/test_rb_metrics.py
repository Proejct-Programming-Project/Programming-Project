# Kit 없이 CPU 에서 rb_rollout 의 쥐기 보고 지표 (손 좌표 큐브 깊이·손 안 기울기) 셈과 eval CSV 열 순서를 확인하는 시험 (직접 실행)
# 실행 (IsaacLab 폴더에서): CUDA_VISIBLE_DEVICES="" ./_isaac_sim/python.sh ../franka_mm_lab/tests/test_rb_metrics.py
import csv
import math
import os
import sys
import tempfile

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
import rb_rollout as rb  # noqa: E402

from isaaclab.utils.math import matrix_from_quat, quat_from_euler_xyz, quat_from_matrix  # noqa: E402

from franka_mm.tasks.lift_ridgeback import env_cfg as ec  # noqa: E402

# 12-08 전 eval CSV 헤더 (logs/jitter/s1/v4d/eval_GT.csv). 새 열은 이 뒤에만 붙어야 한다
OLD_HEADER = ("env,spawn_x,spawn_y,goal_x,goal_y,goal_z,success,lifted,ended_early,min_ee_cube_dist,err_max,err_snap,err_pre_rms,"
              "err_post_rms,stale_pre_frac,lift_t,heading,bearing,radius,yaw,base_x,base_y,base_yaw,cube_x,cube_y,cube_z,cube_yaw").split(",")
TCP = 0.1034


def hand_down():
    """손 z 가 월드 −z (아래) 를 보고 손 y (닫는 축) 가 월드 −y 인 자세 (x 축 둘레 180°)."""
    return quat_from_euler_xyz(torch.tensor([math.pi]), torch.tensor([0.0]), torch.tensor([0.0]))


def rot(axis, deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return {"x": torch.tensor([[1, 0, 0], [0, c, -s], [0, s, c]]), "y": torch.tensor([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
            "z": torch.tensor([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis].float()


def cube_in_hand(axis, deg):
    """손과 같은 자세에서 손 축 ``axis`` 둘레로 ``deg`` 돈 큐브의 월드 쿼터니언."""
    R_c = matrix_from_quat(hand_down())[0] @ rot(axis, deg)
    return quat_from_matrix(R_c[None])


def fold(deg):
    m = deg % 90.0
    return min(m, 90.0 - m)


def test_tilt_folds_about_closing_axis():
    h, p = hand_down(), torch.zeros(1, 3)
    for deg in (0, 10, 30, 45, 60, 80, 90, 100, 135, -20, 179):
        _, R_rel = rb.hand_frame_cube(p, h, p, cube_in_hand("y", deg))
        assert abs(float(rb.in_hand_tilt_deg(R_rel)[0]) - fold(deg)) < 1e-3, deg
        _, R_rel = rb.hand_frame_cube(p, h, p, cube_in_hand("x", deg))  # 손가락 방향 축 둘레도 같은 접기
        assert abs(float(rb.in_hand_tilt_deg(R_rel)[0]) - fold(deg)) < 1e-3, deg
    for deg in (0, 25, 70, 200):  # 손 z 둘레 (yaw) 는 기울기가 아니다
        _, R_rel = rb.hand_frame_cube(p, h, p, cube_in_hand("z", deg))
        assert float(rb.in_hand_tilt_deg(R_rel)[0]) < 1e-3


def test_depth_sign():
    # 손이 아래를 볼 때 큐브 중심이 손끝 TCP (손 아래 0.1034) 면 깊이 0, 손 쪽으로 1 cm 들어오면 +0.01, 손끝 밖 1 cm 면 −0.01
    h, hp = hand_down(), torch.tensor([[0.2, -0.1, 1.0]])
    for dz, want in ((0.0, 0.0), (0.01, 0.01), (-0.01, -0.01)):
        cp = torch.tensor([[0.2, -0.1, 1.0 - TCP + dz]])
        p, _ = rb.hand_frame_cube(hp, h, cp, h)
        assert abs((TCP - float(p[0, 2])) - want) < 1e-6, dz
    assert ec.RidgebackLiftSceneCfg(num_envs=1, env_spacing=3.0).ee_frame.target_frames[0].offset.pos[2] == TCP  # rollout 이 읽는 값


def fake_result(n=3):
    z, f = torch.zeros(n), torch.tensor([True, False, True])
    r = {"spawn": torch.zeros(n, 2), "goal": torch.zeros(n, 3), "success": f, "lifted": f, "ended_early": ~f, "min_d": z,
         "lift_t": torch.tensor([5, -1, 7]), "info": torch.zeros(n, 4), "replay": torch.zeros(n, 7)}
    r |= {c: z.clone() for c in rb.EXTRA_COLS[:-1]}
    r |= {"grip_depth": torch.tensor([0.004, float("nan"), -0.002]), "grip_tilt_med": torch.tensor([12.5, float("nan"), 3.0]),
          "grip_tilt_max": torch.tensor([44.0, float("nan"), 5.0]), "held_end": f, "held_frac": torch.tensor([1.0, float("nan"), 0.25]),
          "success_t": torch.tensor([40, -1, 120]), "qd_ratio_start": torch.tensor([1.0, 0.3, 0.42]),
          "qd_ratio_max": torch.tensor([1.0, 0.5, 0.9]), "tcp_vmax": torch.tensor([1.8, 0.2, 0.9])}
    return r


def test_csv_appends_metric_columns_after_old_ones():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "x.csv")
        rb.write_csv(path, fake_result())
        rows = list(csv.reader(open(path)))
        assert rows[0] == OLD_HEADER + rb.METRIC_COLS and len(rows) == 4
        m = dict(zip(rows[0], rows[1]))
        assert m["held_end"] == "1" and m["success_t"] == "40" and m["grip_tilt_max"] == "44" and float(m["grip_depth"]) == 0.004
        m = dict(zip(rows[0], rows[2]))
        assert m["held_end"] == "0" and m["success_t"] == "-1" and m["grip_depth"] == "nan"
        old = fake_result()
        for c in rb.METRIC_COLS:
            del old[c]
        rb.write_csv(path, old)  # 지표 없는 결과는 옛 형식 그대로
        assert next(csv.reader(open(path))) == OLD_HEADER


def test_csv_appends_lock_columns_last():
    # 잠금 그리퍼 진단 (v7) 은 METRIC_COLS 뒤에 붙고, 안 잠긴 env 는 −1·nan
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "x.csv")
        rb.write_csv(path, fake_result() | {"lock_t": torch.tensor([12, -1, 30]), "lock_depth": torch.tensor([-0.004, float("nan"), 0.002]),
                                             "lock_tilt": torch.tensor([7.5, float("nan"), 1.0])})
        rows = list(csv.reader(open(path)))
        assert rows[0] == OLD_HEADER + rb.METRIC_COLS + rb.LOCK_COLS and rb.LOCK_COLS == ["lock_t", "lock_depth", "lock_tilt"]
        m = dict(zip(rows[0], rows[1]))
        assert m["lock_t"] == "12" and float(m["lock_depth"]) == -0.004 and m["lock_tilt"] == "7.5"
        m = dict(zip(rows[0], rows[2]))
        assert m["lock_t"] == "-1" and m["lock_depth"] == "nan" and m["lock_tilt"] == "nan"


def test_csv_appends_handoff_columns_last():
    # 넘겨받기 core 진단 (v8) 은 LOCK_COLS 뒤에 붙고 (히스테리시스 항이라 lock 열이 늘 있다), 이름·순서는 어댑터의 DIAG_COLS 와 같다.
    # 넘겨받지 않은 env 는 −1·nan
    import handoff_policy as hpol

    lock = {"lock_t": torch.tensor([-1, -1, -1]), "lock_depth": torch.full((3,), float("nan")), "lock_tilt": torch.full((3,), float("nan"))}
    hand = {"handoff_t": torch.tensor([0.24, -1.0, 0.3]), "handoff_d": torch.tensor([0.158, float("nan"), 0.16]),
            "handoff_v": torch.tensor([1.95, float("nan"), 2.1]), "close_t": torch.tensor([1.42, -1.0, 3.2]),
            "attempts": torch.tensor([1.0, 0.0, 2.0]), "blocked_n": torch.tensor([0.0, 0.0, 1.0]),
            "ik_fail": torch.tensor([0.0, 0.0, 0.0]), "failed": torch.tensor([0.0, 0.0, 0.0])}
    assert rb.HANDOFF_COLS == list(hpol.DIAG_COLS)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "x.csv")
        rb.write_csv(path, fake_result() | lock | hand)
        rows = list(csv.reader(open(path)))
        assert rows[0] == OLD_HEADER + rb.METRIC_COLS + rb.LOCK_COLS + rb.HANDOFF_COLS and len(rows) == 4
        m = dict(zip(rows[0], rows[1]))
        assert m["handoff_t"] == "0.24" and m["handoff_d"] == "0.158" and m["close_t"] == "1.42" and m["attempts"] == "1"
        m = dict(zip(rows[0], rows[2]))
        assert m["handoff_t"] == "-1" and m["handoff_d"] == "nan" and m["handoff_v"] == "nan" and m["attempts"] == "0"
        m = dict(zip(rows[0], rows[3]))
        assert m["blocked_n"] == "1" and m["attempts"] == "2" and m["failed"] == "0"
        rb.write_csv(path, fake_result() | lock)  # 감싸지 않은 결과 (v7 까지) 는 lock 열에서 끝난다
        assert next(csv.reader(open(path))) == OLD_HEADER + rb.METRIC_COLS + rb.LOCK_COLS


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
