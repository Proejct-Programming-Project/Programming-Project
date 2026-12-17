# Ridgeback + Franka 탁자 앞 들기 태스크 등록 (정답 TF 기준 / 마커 오차 TF)
import gymnasium as gym

from . import agents

gym.register(
    id="FrankaMM-Lift-Ridgeback-GT-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:RidgebackLiftEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:RidgebackLiftPPORunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="FrankaMM-Lift-Ridgeback-Marker-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:RidgebackLiftMarkerEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:RidgebackLiftMarkerPPORunnerCfg",
    },
    disable_env_checker=True,
)

# v1. 떨어뜨림 벌점 + 잡기를 배운 뒤 천천히 켜는 벌점 curriculum (실험 폴더 lift_ridgeback_v1)
gym.register(
    id="FrankaMM-Lift-Ridgeback-GT-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:RidgebackLiftV1EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:RidgebackLiftV1PPORunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="FrankaMM-Lift-Ridgeback-Marker-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:RidgebackLiftMarkerV1EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:RidgebackLiftV1PPORunnerCfg",
    },
    disable_env_checker=True,
)

# v2. 그리퍼 뒤집기 벌점, v3. v2 + env 안 자르기·잘리기 전 팔 행동 변화 벌점 (떨림 고치기, 배포 정책에서 이어 학습. 실험 폴더 lift_ridgeback_v2·v3)
gym.register(
    id="FrankaMM-Lift-Ridgeback-Marker-v2",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:RidgebackLiftMarkerV2EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:RidgebackLiftV2PPORunnerCfg",
    },
    disable_env_checker=True,
)

# v2b. v2 뒤집기 횟수 벌점 대신 그리퍼 행동 연속값 변화 벌점 (v2 는 J1 실패, 탐색이 부호를 못 바꿈). v3 는 v2b 위에 쌓는다
gym.register(
    id="FrankaMM-Lift-Ridgeback-Marker-v2b",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:RidgebackLiftMarkerV2bEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:RidgebackLiftV2bPPORunnerCfg",
    },
    disable_env_checker=True,
)

# v2c. v2b 결과 + 그리퍼 std 1.0 으로 다시 키움 + 뒤집기 횟수 벌점 (v2b 는 진폭만 줄고 부호 순환 그대로). v3 는 v2c 위에 쌓는다
gym.register(
    id="FrankaMM-Lift-Ridgeback-Marker-v2c",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:RidgebackLiftMarkerV2cEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:RidgebackLiftV2cPPORunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="FrankaMM-Lift-Ridgeback-Marker-v3",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:RidgebackLiftMarkerV3EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:RidgebackLiftV3PPORunnerCfg",
    },
    disable_env_checker=True,
)

# v4. 처음부터 다시 학습 (env 안 자르기 + 잘리기 전 행동 벌점 −1e-4 → −1e-1 + 떨어뜨림 벌점). 정답 TF 3000 it → 마커 2000 it (실험 폴더 lift_ridgeback_v4)
gym.register(
    id="FrankaMM-Lift-Ridgeback-GT-v4",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:RidgebackLiftV4EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:RidgebackLiftV4PPORunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="FrankaMM-Lift-Ridgeback-Marker-v4",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:RidgebackLiftMarkerV4EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:RidgebackLiftV4PPORunnerCfg",
    },
    disable_env_checker=True,
)

# v4b. v4 + 그리퍼 히스테리시스 (±1), v4c. v4b + action_rate 끝값 −0.5 (v4 마커에서 차례로 이어 학습)
# (id 는 글자 그대로 적는다. Isaac Lab 3.0 train.py 는 Isaac Sim 을 띄우기 전에 이 파일을 글자로 읽어 과제 이름을 찾는다)
gym.register(
    id="FrankaMM-Lift-Ridgeback-Marker-v4b",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:RidgebackLiftMarkerV4bEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:RidgebackLiftV4bPPORunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="FrankaMM-Lift-Ridgeback-Marker-v4c",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:RidgebackLiftMarkerV4cEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:RidgebackLiftV4cPPORunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="FrankaMM-Lift-Ridgeback-Marker-v4d",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:RidgebackLiftMarkerV4dEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:RidgebackLiftV4dPPORunnerCfg",
    },
    disable_env_checker=True,
)

# 평가 전용 진단. v4b 그리퍼의 래치판 (한 번 닫으면 에피소드 끝까지 안 엶)
gym.register(
    id="FrankaMM-Lift-Ridgeback-Marker-v4L",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:RidgebackLiftMarkerV4LatchEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:RidgebackLiftV4bPPORunnerCfg",
    },
    disable_env_checker=True,
)

# v5 (2026-12-08). 다시 처음부터 (손가락 effort 70 N + 히스테리시스 ±1 + 첫 step 포함 action_rate + joint_vel −2.0).
# 정답 3000 it → 마커 2000 it = v5a (실험 폴더 lift_ridgeback_v5a), v5a 에서 action_rate 끝값 −1.0 으로 이어 학습 = v5
# (lift_ridgeback_v5), v5L = v5 래치판 (평가 전용 G1)
gym.register(
    id="FrankaMM-Lift-Ridgeback-GT-v5",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:RidgebackLiftV5EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:RidgebackLiftV5aPPORunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="FrankaMM-Lift-Ridgeback-Marker-v5a",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:RidgebackLiftMarkerV5aEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:RidgebackLiftV5aPPORunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="FrankaMM-Lift-Ridgeback-Marker-v5",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:RidgebackLiftMarkerV5EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:RidgebackLiftV5PPORunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="FrankaMM-Lift-Ridgeback-Marker-v5L",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:RidgebackLiftMarkerV5LatchEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:RidgebackLiftV5PPORunnerCfg",
    },
    disable_env_checker=True,
)

# v6 (2026-12-08, v4d 에서 이어 학습): 손가락 70 N + 들린 뒤 잠금 그리퍼 + 팔 가속 벌점 램프 (lift_ridgeback_v6)
gym.register(
    id="FrankaMM-Lift-Ridgeback-Marker-v6",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:RidgebackLiftMarkerV6EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:RidgebackLiftV6PPORunnerCfg",
    },
    disable_env_checker=True,
)

# v6r (2026-12-08, v6 다시 하기): v6 + 들기·목표 보상의 닫힘을 두 손가락 합으로 (잠긴 손가락 쏠림). 러너는 v6 과 같다 (run 이름으로 구분)
gym.register(
    id="FrankaMM-Lift-Ridgeback-Marker-v6r",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:RidgebackLiftMarkerV6rEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:RidgebackLiftV6PPORunnerCfg",
    },
    disable_env_checker=True,
)

# v7 (2026-12-08, v6r 판정 실패 뒤): v6r + 깊이 조건 잠금 + 팔 관절 목표 가속 한계. 러너는 v6 과 같다 (run 이름으로 구분)
gym.register(
    id="FrankaMM-Lift-Ridgeback-Marker-v7",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:RidgebackLiftMarkerV7EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:RidgebackLiftV6PPORunnerCfg",
    },
    disable_env_checker=True,
)

# v8 (2026-12-09, 평가 전용): v4d 가중치 + 넘겨받기 core (정책은 접근만, 쥐기는 정해진 동작, 손가락 70 N). 러너는 v4b 와 같다 (가중치 모양 같음)
gym.register(
    id="FrankaMM-Lift-Ridgeback-Marker-v8",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:RidgebackLiftMarkerV8EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:RidgebackLiftV4bPPORunnerCfg",
    },
    disable_env_checker=True,
)
