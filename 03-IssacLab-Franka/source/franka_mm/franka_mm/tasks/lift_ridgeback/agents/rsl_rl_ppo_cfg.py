# Ridgeback 들기 태스크의 rsl_rl PPO 설정. actor 는 정책 관측, critic 은 정책 관측 + 정답 (비대칭)
from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class RidgebackLiftPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 3000
    save_interval = 100
    experiment_name = "lift_ridgeback_gt"
    obs_groups = {"actor": ["policy"], "critic": ["policy", "privileged"]}
    clip_actions = 10.0  # 행동 폭주를 막는다 (OMY 에서 배운 것, cyclo_lab ae70eb3)
    actor = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 64],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    critic = RslRlMLPModelCfg(hidden_dims=[256, 128, 64], activation="elu", obs_normalization=False)
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.006,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-4,
        schedule="adaptive",
        gamma=0.98,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class RidgebackLiftMarkerPPORunnerCfg(RidgebackLiftPPORunnerCfg):
    experiment_name = "lift_ridgeback_marker"


@configclass
class RidgebackLiftV1PPORunnerCfg(RidgebackLiftPPORunnerCfg):
    experiment_name = "lift_ridgeback_v1"


@configclass
class RidgebackLiftV2PPORunnerCfg(RidgebackLiftPPORunnerCfg):
    experiment_name = "lift_ridgeback_v2"


@configclass
class RidgebackLiftV2bPPORunnerCfg(RidgebackLiftPPORunnerCfg):
    experiment_name = "lift_ridgeback_v2b"


@configclass
class RidgebackLiftV2cPPORunnerCfg(RidgebackLiftPPORunnerCfg):
    experiment_name = "lift_ridgeback_v2c"


@configclass
class RidgebackLiftV3PPORunnerCfg(RidgebackLiftPPORunnerCfg):
    """v3 는 env 안에서 자른다 (팔 목표 READY ± 5 rad, 관측 last_action ±10). 보상이 잘리기 전 행동을 보게 래퍼 자르기를 끈다."""

    experiment_name = "lift_ridgeback_v3"
    clip_actions = None


@configclass
class RidgebackLiftV4PPORunnerCfg(RidgebackLiftPPORunnerCfg):
    """v4 (처음부터, 정답 3000 it → 마커 2000 it). env 안에서 자르므로 래퍼 자르기를 끈다."""

    experiment_name = "lift_ridgeback_v4"
    clip_actions = None


@configclass
class RidgebackLiftV4bPPORunnerCfg(RidgebackLiftV4PPORunnerCfg):
    experiment_name = "lift_ridgeback_v4b"


@configclass
class RidgebackLiftV4cPPORunnerCfg(RidgebackLiftV4PPORunnerCfg):
    experiment_name = "lift_ridgeback_v4c"


@configclass
class RidgebackLiftV4dPPORunnerCfg(RidgebackLiftV4PPORunnerCfg):
    experiment_name = "lift_ridgeback_v4d"


@configclass
class RidgebackLiftV5aPPORunnerCfg(RidgebackLiftV4PPORunnerCfg):
    """v5a (처음부터, 정답 3000 it → 같은 실험 폴더에서 마커 2000 it). env 안에서 자르므로 래퍼 자르기를 끈다."""

    experiment_name = "lift_ridgeback_v5a"


@configclass
class RidgebackLiftV5PPORunnerCfg(RidgebackLiftV4PPORunnerCfg):
    """v5 (v5a 에서 이어 학습) 와 v5L (평가 전용 래치)."""

    experiment_name = "lift_ridgeback_v5"


@configclass
class RidgebackLiftV6PPORunnerCfg(RidgebackLiftV4PPORunnerCfg):
    """v6 (v4d 에서 이어 학습, 들린 뒤 잠금 그리퍼 + 70 N + 팔 가속 벌점). env 안에서 자르므로 래퍼 자르기를 끈다."""

    experiment_name = "lift_ridgeback_v6"
