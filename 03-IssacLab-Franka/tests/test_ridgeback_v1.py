# Kit 없이 CPU 에서 Ridgeback v1 의 벌점 curriculum (잡기를 배운 뒤 천천히) 과 v1 설정 (떨어뜨림 벌점) 을 확인하는 시험 (직접 실행)
# 실행 (IsaacLab 폴더에서): CUDA_VISIBLE_DEVICES="" ./_isaac_sim/python.sh ../franka_mm_lab/tests/test_ridgeback_v1.py
from types import SimpleNamespace

import torch

from isaaclab.managers import CurriculumTermCfg, RewardTermCfg

from franka_mm.tasks.lift_ridgeback.mdp import ramp_penalties_after_lift

N = 64
PARAMS = {"term_names": ["action_rate", "joint_vel"], "start_weight": -1e-4, "end_weight": -1e-2, "lift_threshold": 10.0,
          "ramp_steps": 1000}


class FakeRewards:
    # curriculum 항이 읽고 쓰는 것만 가진 보상 관리자 (에피소드 합은 무게·dt 를 곱한 값)
    def __init__(self):
        self._episode_sums = {"lifting_object": torch.zeros(N)}
        self.cfgs = {k: RewardTermCfg(func=lambda env: None, weight=-1e-4) for k in PARAMS["term_names"]}

    def get_term_cfg(self, name):
        return self.cfgs[name]

    def set_term_cfg(self, name, cfg):
        self.cfgs[name] = cfg


def make():
    env = SimpleNamespace(num_envs=N, device="cpu", reward_manager=FakeRewards(), max_episode_length_s=6.0, common_step_counter=0)
    term = ramp_penalties_after_lift(CurriculumTermCfg(func=ramp_penalties_after_lift, params=PARAMS), env)
    return env, term


def step(env, term, lift_per_s, ids=slice(None)):
    # 리셋되는 env 들의 에피소드 들기 합이 lift_per_s × 6 s 인 채로 한 step
    env.reward_manager._episode_sums["lifting_object"][:] = lift_per_s * env.max_episode_length_s
    env.common_step_counter += 1
    return term(env, ids, **PARAMS)


def test_slow_seed_never_gets_penalties():
    # 들기 보상이 문턱 아래 (첫 시도 seed 3 은 it 1000 에 4.2) 면 아무리 오래 돌아도 무게는 처음 값이다
    env, term = make()
    for _ in range(20000):
        out = step(env, term, 4.2)
    assert out["weight"] == -1e-4 and abs(out["lift_ema"] - 4.2) < 1e-3
    assert all(c.weight == -1e-4 for c in env.reward_manager.cfgs.values())


def test_ramp_starts_after_lift_and_is_linear_then_holds():
    env, term = make()
    for _ in range(300):
        step(env, term, 3.0)
    k = 0
    while True:  # 이동 평균이 3 → 12 로 가며 10 을 넘는 step 을 찾는다
        k += 1
        out = step(env, term, 12.0)
        if term._start_step is not None:
            break
        assert out["weight"] == -1e-4
    start = env.common_step_counter
    assert 60 < k < 90  # alpha 0.02 에서 12 − 9 × 0.98^k ≥ 10 → k ≈ 75
    for _ in range(PARAMS["ramp_steps"] // 2):
        out = step(env, term, 12.0)
    mid = -1e-4 + (env.common_step_counter - start) / PARAMS["ramp_steps"] * (-1e-2 + 1e-4)
    assert abs(out["weight"] - mid) < 1e-9
    assert all(abs(c.weight - mid) < 1e-9 for c in env.reward_manager.cfgs.values())  # 두 항 모두
    for _ in range(2 * PARAMS["ramp_steps"]):
        out = step(env, term, 2.0)  # 켜진 뒤에는 들기가 떨어져도 되돌리지 않는다
    assert out["weight"] == -1e-2


def test_empty_reset_batch_leaves_average():
    env, term = make()
    step(env, term, 12.0)
    before = term._lift_ema
    step(env, term, 0.0, ids=torch.tensor([], dtype=torch.long))
    assert term._lift_ema == before


def test_v1_cfg_adds_drop_penalty_and_curriculum_only():
    from franka_mm.tasks.lift_ridgeback import env_cfg as ec

    v0, v1, m0, m1 = ec.RidgebackLiftEnvCfg(), ec.RidgebackLiftV1EnvCfg(), ec.RidgebackLiftMarkerEnvCfg(), ec.RidgebackLiftMarkerV1EnvCfg()
    for cfg in (v1, m1):
        assert cfg.rewards.object_drop_penalty.weight == -200.0
        assert cfg.rewards.object_drop_penalty.params == {"term_keys": "object_dropping"}
        assert cfg.curriculum.penalties.params["end_weight"] == -1e-2
    for cfg in (v0, m0):
        assert not hasattr(cfg.rewards, "object_drop_penalty") and cfg.curriculum is None
    # 보상 나머지·관측은 v0 와 같다 (마커 v1 은 마커 v0 와 같은 오차 관측)
    for name in ("reaching_object", "lifting_object", "object_goal_tracking", "action_rate", "joint_vel"):
        assert getattr(v1.rewards, name).weight == getattr(v0.rewards, name).weight
    assert m1.observations.policy.object.params == m0.observations.policy.object.params
    assert m1.observations.policy.object.params["source"] == "model"
    assert v1.observations.policy.object.params["source"] == "gt"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
