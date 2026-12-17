# 정책 출력을 v8 넘겨받기 core (franka_mm.tasks.lift_ridgeback.handoff, numpy) 로 감싸 env 에 보낼 행동을 내는 torch 어댑터 (eval_rb·record_rb 가 쓴다)
import numpy as np
import torch

from franka_mm.tasks.lift_ridgeback import handoff as ho

DIAG_COLS = ("handoff_t", "handoff_d", "handoff_v", "close_t", "attempts", "blocked_n", "ik_fail", "failed")  # core 진단 (env 별)
POLICY_PHASES = ho.POLICY_PHASES


class HandoffPolicy:
    """``act = hp(obs)`` 는 정책 출력 (raw) 을 core 에 거쳐 env 에 보낼 행동을 돌려준다.

    env 를 리셋한 뒤 ``hp.reset()``, 매 env.step 뒤 ``hp.reset(dones)`` 를 부른다 (끝난 env 는 다음 호출의 관측에서 처음부터).
    마지막 정책 출력·단계는 ``raw`` (torch)·``phase`` (torch long) 다. core 는 float64 numpy 로 돌고, 마지막 core 출력 (float64 numpy) 은
    ``act`` 다 (export_golden 이 장면 앱 K0 대조용으로 기록한다)."""

    def __init__(self, policy, num_envs: int, device, cfg: ho.HandoffCfg):
        self.policy, self.device, self.cfg = policy, device, cfg
        self.core = ho.Handoff(num_envs, cfg)
        self.raw, self.act = None, None

    @property
    def phase(self) -> torch.Tensor:
        return torch.as_tensor(self.core.phase, device=self.device)

    def __call__(self, obs):
        raw = self.policy(obs)
        self.raw = raw
        x = obs if torch.is_tensor(obs) else obs["policy"]
        a = self.core(x.detach().double().cpu().numpy(), raw.detach().double().cpu().numpy())
        self.act = a
        return torch.as_tensor(a, dtype=raw.dtype, device=raw.device)

    def reset(self, dones=None) -> None:
        self.core.reset(None if dones is None else dones.detach().bool().cpu().numpy())

    def diag(self) -> dict:
        """env 별 진단 (DIAG_COLS → torch float, self.device)."""
        return {k: torch.as_tensor(np.asarray(getattr(self.core, k), dtype=np.float64), device=self.device).float() for k in DIAG_COLS}


def handoff_cfg(env_cfg, step_dt: float, radius=None, variant=None):
    """과제의 handoff_radius·handoff_variant 를 덮어쓰기 인자와 합친 HandoffCfg. 과제에도 인자에도 없으면 None (감싸지 않음)."""
    r = radius if radius is not None else getattr(env_cfg, "handoff_radius", None)
    v = variant if variant is not None else getattr(env_cfg, "handoff_variant", None)
    if r is None and v is None:
        return None
    if r is None or v is None:
        raise ValueError(f"넘겨받기는 반경과 변형이 둘 다 있어야 한다 (radius={r}, variant={v}). v8 과제를 쓰거나 둘 다 준다")
    return ho.HandoffCfg(radius=float(r), variant=str(v), dt=float(step_dt))


def wrap(policy, env_cfg, num_envs: int, device, step_dt: float, radius=None, variant=None):
    """handoff_cfg 가 있으면 HandoffPolicy, 없으면 정책 그대로."""
    cfg = handoff_cfg(env_cfg, step_dt, radius, variant)
    return policy if cfg is None else HandoffPolicy(policy, num_envs, device, cfg)
