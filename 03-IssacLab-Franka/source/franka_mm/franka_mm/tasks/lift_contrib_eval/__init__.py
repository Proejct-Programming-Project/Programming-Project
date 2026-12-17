# Isaac Lab 기본 Franka 들기 장면에 franka_mm 물체 위치 관측 항을 넣은 평가용 태스크 등록
import gymnasium as gym

gym.register(
    id="FrankaMM-Lift-Cube-ContribEval-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:FrankaCubeLiftPerceptionEvalEnvCfg",
        # 기존 체크포인트 (lift_cube_franka) 를 불러오도록 contrib 와 같은 에이전트 설정을 쓴다
        "rsl_rl_cfg_entry_point": "isaaclab_tasks.contrib.lift.config.franka.agents.rsl_rl_ppo_cfg:LiftCubePPORunnerCfg",
    },
    disable_env_checker=True,
)
