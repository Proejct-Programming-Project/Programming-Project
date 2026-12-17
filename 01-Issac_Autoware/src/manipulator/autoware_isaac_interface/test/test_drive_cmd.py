# drive_test 의 cmd.csv (명령·목표 속도 기록) 순수 함수 (계획 궤적 최근접점 속도, 빈칸 처리) 를 검사한다 (ROS 환경에서만)
import csv
import math

import numpy as np
import pytest

pytest.importorskip("rclpy")
pytest.importorskip("autoware_planning_validator")
from autoware_isaac_interface import drive_test as D  # noqa: E402


def test_nearest_speed():
    xy = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    v = np.array([0.1, 0.5, 0.0])
    assert D.nearest_speed(xy, v, 0.9, 0.3) == 0.5
    assert D.nearest_speed(xy, v, 5.0, 0.0) == 0.0  # 끝을 지나면 끝점
    assert math.isnan(D.nearest_speed(np.zeros((0, 2)), np.zeros(0), 0.0, 0.0))


def test_write_cmd_blanks(tmp_path):
    rows = [(1.0, "nav2", 0.5, 0.1, 0.45, 0.1, 0.83), (1.05, None, math.nan, math.nan, 0.0, 0.0, math.nan)]
    p = tmp_path / "cmd.csv"
    D.write_cmd(str(p), rows)
    got = list(csv.DictReader(open(p)))
    # tools/drive_plots.py load 가 읽는 열 이름과 같아야 한다
    assert list(got[0]) == D.CMD_COLUMNS == ["t", "source", "nav2_vx", "nav2_wz", "cmd_vx", "cmd_wz", "ref_v"]
    assert float(got[0]["cmd_vx"]) == 0.45 and float(got[0]["ref_v"]) == 0.83
    assert got[1]["source"] == "" and got[1]["nav2_vx"] == "" and got[1]["ref_v"] == ""
