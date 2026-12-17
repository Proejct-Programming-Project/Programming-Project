# Kit 없이 CPU 에서 R1 조건표 (scripts/r1_conditions.py) 의 정규화 상수, 목표 RMS, 실행 순서를 확인하는 시험 (직접 실행)
# 실행 (IsaacLab 폴더에서): CUDA_VISIBLE_DEVICES="" ./_isaac_sim/python.sh ../franka_mm_lab/tests/test_r1_conditions.py
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "scripts")]
import r1_conditions as rc  # noqa: E402
from test_perception import gt, make_term, table_env  # noqa: E402

from franka_mm.mdp import PerceptionErrorCfg, marker_sigmas  # noqa: E402


def test_normalization_constants_match_grid():
    # K_L 과 마커 축별 분산 몫을 생성 범위 401² 격자에서 다시 적분한다 (카메라·태그를 바꾸고 상수를 안 고치면 잡힌다)
    g = (torch.arange(401, dtype=torch.float64) + 0.5) / 401
    gx, gy = torch.meshgrid(0.4 + 0.2 * g, -0.25 + 0.5 * g, indexing="ij")
    err = PerceptionErrorCfg()
    z = torch.full((gx.numel(),), 0.021 + err.tag_offset, dtype=torch.float64)
    tag = torch.stack([gx.flatten(), gy.flatten(), z], 1)
    _, los, s_par, s_perp = marker_sigmas(tag, torch.tensor(err.cam_pos, dtype=torch.float64), err)
    var_axis = s_par**2 * los**2 + s_perp**2 * (1 - los**2)
    k_l = float(var_axis.sum(1).mean().sqrt())
    share = (var_axis.mean(0) / var_axis.sum(1).mean()).tolist()
    assert abs(k_l / rc.K_L - 1) < 0.003, k_l
    assert all(abs(a - b) < 0.002 for a, b in zip(share, rc.L_SHARE)), share


def test_condition_targets_realized_at_snapshot():
    # 조건마다 리셋 뒤 k = 10 (정착 직후) 스냅숏의 3D RMS 가 목표 3% 안이다 (평가 V4 와 같은 때). BL2 는 축별로도 본다
    n = 20000
    for name, (err, target) in rc.table().items():
        if target == 0.0:
            continue
        env = table_env(n)
        term, params = make_term(env, "model", err)
        for _ in range(err.settle_steps):
            term(env, **params)
        e = term(env, **params) - gt(env)
        rms = float(e.pow(2).sum(1).mean().sqrt())
        assert abs(rms / target - 1) < 0.03, (name, rms, target)
        if name == "BL2":
            axis = e.pow(2).mean(0).sqrt()
            assert torch.allclose(axis, torch.tensor(err.bias_std), rtol=0.03), axis


def test_drop_conditions_rate():
    # D50·D90 은 정착 뒤 측정의 0.5·0.9 를 놓친다
    table = rc.table()
    for name, p in (("D50", 0.5), ("D90", 0.9)):
        err = table[name][0]
        env = table_env(20000)
        term, params = make_term(env, "model", err)
        for _ in range(err.settle_steps + 3):
            term(env, **params)
        assert abs(float((~term.valid).float().mean()) - p) < 0.02, name


def test_condition_order_and_construction():
    # r1 은 31개 (이름 유일), G0 처음·G1 가운데·G2 끝, seed 마다 같은 집합·다른 순서다. 파일럿은 고정 순서다.
    # 모든 조건이 관측 항 생성 검사를 통과하고, 모르는 묶음 이름은 ValueError 다
    c1, c2 = rc.conditions(1), rc.conditions(2)
    names = [c[0] for c in c1]
    assert len(names) == 31 and len(set(names)) == 31, names
    assert (names[0], names[15], names[30]) == ("G0", "G1", "G2"), names
    assert sorted(names) == sorted(c[0] for c in c2) and names != [c[0] for c in c2]
    assert [c[0] for c in rc.conditions(0, "pilot")] == list(rc.PILOT)
    for name, source, err, _ in c1 + rc.conditions(0, "pilot"):
        make_term(table_env(2), source, err)
    try:
        rc.conditions(1, "R1")
    except ValueError:
        return
    raise AssertionError("알 수 없는 조건 묶음을 받아들였다")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
