# Isaac Lab 기본 Franka 들기 환경에서 정책의 물체 위치 관측만 franka_mm 관측 항으로 바꾼 평가용 설정
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.utils import configclass

from isaaclab_tasks.contrib.lift.config.franka.joint_pos_env_cfg import FrankaCubeLiftEnvCfg

from franka_mm import mdp


@configclass
class FrankaCubeLiftPerceptionEvalEnvCfg(FrankaCubeLiftEnvCfg):
    """contrib Franka 들기 환경에서 물체 위치 관측을 :class:`franka_mm.mdp.object_position_perceived` 로 바꾼 설정."""

    def __post_init__(self):
        super().__post_init__()
        # 같은 이름의 항을 덮어써 관측 순서와 차원을 그대로 둔다 (기존 체크포인트 호환)
        self.observations.policy.object_position = ObsTerm(
            func=mdp.object_position_perceived, params={"source": "gt"}
        )
