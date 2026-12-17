# Kit 없이 CPU 에서 평가 rollout·CSV·조건 바꾸기 (scripts/lift_rollout.py) 를 가짜 들기 env 로 확인하는 시험 (직접 실행)
# 가짜 env 는 실제 ObservationManager (franka_mm 관측 항) 와 실제 UniformPoseCommand 를 쓰고, 큐브·손은 정해 둔 대본대로 움직인다
# 실행 (IsaacLab 폴더에서): CUDA_VISIBLE_DEVICES="" ./_isaac_sim/python.sh ../franka_mm_lab/tests/test_lift_rollout.py
import csv
import os
import sys
import tempfile
from types import SimpleNamespace

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
import lift_rollout as lr  # noqa: E402

from isaaclab.envs.mdp.commands.commands_cfg import UniformPoseCommandCfg  # noqa: E402
from isaaclab.envs.mdp.commands.pose_command import UniformPoseCommand  # noqa: E402
from isaaclab.managers import ObservationGroupCfg, ObservationManager, ObservationTermCfg  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402

from franka_mm.mdp import PerceptionErrorCfg as Err  # noqa: E402
from franka_mm.mdp import object_position_perceived  # noqa: E402

REST_Z, HOME = 0.021, (0.3, 0.0, 0.4)  # 정착한 큐브 중심 z [m], 손 출발 위치 [m]


def _pad(env):
    # 물체 위치 앞에 오는 다른 관측 (열 찾기 시험용)
    return torch.zeros(env.num_envs, 2)


@configclass
class _PolicyCfg(ObservationGroupCfg):
    pad = ObservationTermCfg(func=_pad)
    object_position = ObservationTermCfg(func=object_position_perceived, params={"source": "gt"})


@configclass
class _ObsCfg:
    policy: _PolicyCfg = _PolicyCfg()


class _Scene(dict):
    def __init__(self, items, env_origins):
        super().__init__(items)
        self.env_origins = env_origins


class FakeLiftEnv:
    """RslRlVecEnvWrapper 와 그 unwrapped 를 겸하는 가짜 들기 env.

    대본 (k = 리셋 뒤 step 수). 모든 큐브는 z 0.055 에서 4 step 동안 떨어져 탁자에 놓인다. env 0 은 손이 다가가
    k 15–20 에 큐브를 목표까지 들어 성공한다. env 1 은 손만 닿고 들지 못한다. env 2 는 k 3 에 탁자 밖으로 떨어져 끝난다.
    나머지는 그대로 있다.
    """

    def __init__(self, n=6, T=40, seed=1):
        def proxy(t):
            return SimpleNamespace(torch=t)  # ProxyArray 의 .torch 모양

        ident = torch.tensor([[0.0, 0.0, 0.0, 1.0]]).repeat(n, 1)
        self.num_envs, self.device, self.max_episode_length, self.step_dt = n, "cpu", T, 0.02
        self.cfg = SimpleNamespace(seed=seed, compute_final_obs=False)
        self.recorder_manager = SimpleNamespace(active_terms=[])
        registry = SimpleNamespace(add_debug_vis_callback=lambda term: 1, clear_debug_vis_callback=lambda term: None)
        self.sim = SimpleNamespace(is_playing=lambda: True, vis_marker_registry=registry)
        self.episode_length_buf = torch.zeros(n, dtype=torch.long)
        self.robot = SimpleNamespace(
            find_bodies=lambda name: ([0], [name]),
            data=SimpleNamespace(
                root_pos_w=proxy(torch.zeros(n, 3)),
                root_quat_w=proxy(ident.clone()),
                body_pos_w=proxy(torch.zeros(n, 1, 3)),
                body_quat_w=proxy(ident.clone()[:, None, :]),
            ),
        )
        self.cube = SimpleNamespace(data=SimpleNamespace(root_pos_w=proxy(torch.zeros(n, 3))))
        self.ee = SimpleNamespace(data=SimpleNamespace(target_pos_w=proxy(torch.zeros(n, 1, 3))))
        self.scene = _Scene({"robot": self.robot, "object": self.cube, "ee_frame": self.ee}, torch.zeros(n, 3))
        self._xy0 = torch.zeros(n, 2)
        ranges = UniformPoseCommandCfg.Ranges(
            pos_x=(0.4, 0.6), pos_y=(-0.25, 0.25), pos_z=(0.25, 0.5), roll=(0.0, 0.0), pitch=(0.0, 0.0), yaw=(0.0, 0.0)
        )
        cmd_cfg = UniformPoseCommandCfg(
            asset_name="robot", body_name="panda_hand", resampling_time_range=(5.0, 5.0), debug_vis=False, ranges=ranges
        )
        self._cmd = UniformPoseCommand(cmd_cfg, self)
        self.command_manager = SimpleNamespace(get_command=lambda name: self._cmd.command)
        self.observation_manager = ObservationManager(_ObsCfg(), self)
        self.unwrapped = self
        self.reset(seed=seed)

    def _reset_idx(self, ids):
        # 실제 env 처럼 자세를 먼저 쓰고, 관측 관리자 → 명령 순서로 리셋한다. 생성 위치는 전역 RNG 로 뽑는다
        k = len(ids)
        self._xy0[ids] = torch.rand(k, 2) * torch.tensor([0.2, 0.5]) + torch.tensor([0.4, -0.25])
        self.cube.data.root_pos_w.torch[ids] = torch.cat([self._xy0[ids], torch.full((k, 1), 0.055)], 1)
        self.ee.data.target_pos_w.torch[ids] = torch.tensor(HOME)
        self.episode_length_buf[ids] = 0
        self.observation_manager.reset(ids)
        self._cmd.reset(ids)

    def reset(self, seed=None):
        if seed is not None:
            torch.manual_seed(seed)
        self._reset_idx(torch.arange(self.num_envs, dtype=torch.int32))
        self.obs_buf = self.observation_manager.compute(update_history=True)
        return self.obs_buf, {}

    def get_observations(self):
        return self.obs_buf

    def step(self, actions):
        self.episode_length_buf += 1
        k = self.episode_length_buf.float()
        pos, ee = self.cube.data.root_pos_w.torch, self.ee.data.target_pos_w.torch[:, 0]
        pos[:] = torch.cat([self._xy0, torch.clamp(0.055 - 0.0085 * k, min=REST_Z)[:, None]], 1)
        a = float(((k[0] - 15) / 5).clamp(0, 1))
        rest0 = torch.cat([self._xy0[0], torch.tensor([REST_Z])])
        pos[0] = (1 - a) * rest0 + a * self._cmd.command[0, :3]  # env 0 은 k 15–20 에 목표까지 든다
        if k[2] == 3:
            pos[2, 2] = -0.1  # env 2 는 떨어진다
        for i in (0, 1):  # 손은 k 10 까지 큐브로 다가가고 그 뒤로 큐브를 따라간다
            b = float((k[i] / 10).clamp(max=1))
            ee[i] = (1 - b) * torch.tensor(HOME) + b * pos[i]
        dones = pos[:, 2] < -0.05
        ids = dones.nonzero().flatten().int()
        if len(ids):
            self._reset_idx(ids)
        self._cmd.compute(self.step_dt)
        self.obs_buf = self.observation_manager.compute(update_history=True)
        return self.obs_buf, torch.zeros(self.num_envs), dones.long(), {}


def policy(obs):
    # env 0 만 그리퍼를 닫는다 (마지막 행동이 음수면 닫힘)
    a = torch.ones(obs["policy"].shape[0], 8)
    a[0, -1] = -1.0
    return a


def read_csv(path):
    with open(path) as f:
        return list(csv.reader(f))


def test_rollout_follows_script_and_r0_csv_format():
    # 대본대로 성공·들림·조기 종료·접근 거리·들린 때가 나오고, 정답 관측이라 오차가 0 이며, 기본 CSV 는 R0 형식 그대로다
    env = FakeLiftEnv()
    r = lr.rollout(env, policy)
    assert r["success"].tolist() == [True, False, False, False, False, False]
    assert r["lifted"].tolist() == [True, False, False, False, False, False]
    assert r["ended_early"].tolist() == [False, False, True, False, False, False]
    assert float(r["min_d"][0]) < 1e-6 and float(r["min_d"][1]) < 1e-6 and float(r["min_d"][3]) > 0.1
    assert r["lift_t"].tolist() == [15, -1, -1, -1, -1, -1]  # k 16 에 처음 z > 0.04 (정착 창 10 뒤)
    assert r["err_max_all"] == 0.0 and r["err_rms_all"] == 0.0 and float(r["err_max"].max()) == 0.0
    snap = r["err_snap"]
    assert torch.isnan(snap[2]) and torch.equal(snap[[0, 1, 3, 4, 5]], torch.zeros(5))  # env 2 는 k 10 전에 끝났다
    assert torch.equal(r["stale_pre_frac"][[1, 3]], torch.zeros(2))  # 정답은 놓친 측정이 없다
    path = os.path.join(tempfile.mkdtemp(), "r0.csv")
    lr.write_csv(path, r)
    rows = read_csv(path)
    assert rows[0] == lr.BASE_COLS
    for i, row in enumerate(rows[1:]):
        spawn, goal = r["spawn"][i].tolist(), r["goal"][i].tolist()
        flags = [int(r["success"][i]), int(r["lifted"][i]), int(r["ended_early"][i])]
        expect = [str(i)] + [f"{v:.4f}" for v in spawn + goal] + [str(v) for v in flags] + [f"{float(r['min_d'][i]):.4f}"]
        assert row == expect, (row, expect)
    lines = lr.r0_lines("T", 1, r)
    assert lines[0].startswith("EVAL task=T seed=1 envs=6 success=16.67% (95% CI ") and "ended_early=1" in lines[0]
    assert lines[1] == "EVAL policy obs object_position - gt: max |err| 0.000e+00 m, rms 0.000e+00 m"


def test_sweep_conditions_paired_bias_and_reset_inside_inference_mode():
    # 조건을 바꿔도 생성 위치·목표가 같다 (짝). 고정 치우침 조건의 집기 전 오차는 그 env 의 치우침 크기이고, 들린 뒤는 정답 넘김이라 0 이다.
    # 대조. rollout 뒤 밖에서 리셋하면 실제 명령 항이 RuntimeError 를 낸다 (run_condition 은 안에서 리셋해 피한다)
    env = FakeLiftEnv()
    tc = lr.policy_term_cfg(env)
    r_gt = lr.run_condition(env, policy, tc, "gt", None, 1)
    try:
        env.reset(seed=1)
    except RuntimeError as e:
        assert "inference" in str(e).lower(), e
    else:
        raise AssertionError("가짜 env 가 inference 텐서 리셋 오류를 재현하지 못했다")
    r_b = lr.run_condition(env, policy, tc, "model", Err(bias_std=(0.01,) * 3, post_grasp="gt"), 1)
    b = 0.01 * tc.func._z[:, 0:3]
    r_gt2 = lr.run_condition(env, policy, tc, "gt", None, 1)
    for r in (r_b, r_gt2):
        assert torch.equal(r["spawn"], r_gt["spawn"]) and torch.equal(r["goal"], r_gt["goal"])
    assert torch.equal(r_gt["success"], r_gt2["success"]) and float(r_gt2["err_max"].max()) == 0.0
    torch.testing.assert_close(r_b["err_snap"][3:], b[3:].norm(dim=1), atol=1e-6, rtol=0.0)
    torch.testing.assert_close(r_b["err_pre_rms"][3:], b[3:].norm(dim=1), atol=1e-6, rtol=0.0)
    assert float(r_b["err_post_rms"][0]) == 0.0 and int(r_b["lift_t"][0]) == 15
    assert torch.equal(r_b["stale_pre_frac"][3:], torch.zeros(3))
    path = os.path.join(tempfile.mkdtemp(), "r1_s1_B.csv")
    lr.write_csv(path, r_b, extra=True)
    rows = read_csv(path)
    assert rows[0] == lr.BASE_COLS + lr.EXTRA_COLS
    col = {c: k for k, c in enumerate(rows[0])}
    assert rows[1 + 2][col["err_snap"]] == "nan" and rows[1 + 0][col["lift_t"]] == "15"
    assert abs(float(rows[1 + 3][col["err_snap"]]) - float(b[3].norm())) < 1e-6
    assert "paired_with_first=True" in lr.condition_line("B", 0.0, r_b, r_gt, 1.0)


def test_drop_condition_stale_fraction():
    # 놓침 0.9 조건은 집기 전 측정의 약 90% 를 놓친다 (정지한 큐브는 오차 0 그대로)
    env = FakeLiftEnv(n=300)
    r = lr.run_condition(env, policy, lr.policy_term_cfg(env), "model", Err(drop_prob=0.9), 1)
    stale = r["stale_pre_frac"][3:]
    assert abs(float(stale.mean()) - 0.9) < 0.02, float(stale.mean())
    assert float(r["err_pre_rms"][3:].max()) == 0.0


def test_policy_term_cfg_guard():
    # 관리자가 부르는 항 설정이 아닌 객체를 고치려 하면 (Isaac Lab 이 바뀌었을 때) 조용히 넘어가지 않는다
    env = FakeLiftEnv()
    om = env.observation_manager
    om.cfg.policy.object_position = om.cfg.policy.object_position.copy()
    try:
        lr.policy_term_cfg(env)
    except RuntimeError:
        return
    raise AssertionError("다른 설정 객체를 받아들였다")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
