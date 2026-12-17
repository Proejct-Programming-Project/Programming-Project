# Ridgeback + Franka 가 병원 탁자 앞에 여러 방향으로 멈춘 상태에서 큐브를 집어 드는 강화학습 환경 설정 (정답 TF / 마커 오차 TF)
import math

from isaaclab_physx.physics import PhysxCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs import mdp as base_mdp
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import FrameTransformerCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import OffsetCfg
from isaaclab.sim.schemas.schemas_cfg import RigidBodyPropertiesCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import GroundPlaneCfg, UsdFileCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

from isaaclab_tasks.contrib.lift import mdp as lift_mdp

from franka_mm.mdp import PerceptionErrorCfg, object_position_perceived

from . import mdp

from isaaclab_assets.robots.ridgeback_franka import RIDGEBACK_FRANKA_PANDA_CFG  # isort: skip

TABLE_TOP = 0.72  # [m] 병원 침대 옆 탁자 높이 (Autoware 장면에는 탁자가 없어 정한 값)
TABLE_EDGE = 0.53  # [m] 명목 정차 (차체 정면, 틈 0.05 m) 때 차체 앞끝 0.48 m 에서 0.05 m
TABLE_DEPTH, TABLE_HALF_WIDTH = 1.0, 0.8  # [m]
CUBE_HALF = 0.024  # [m] DexCube 0.06 m × 0.8
LINK0_Z = mdp.LINK0_OFFSET[2]  # [m] 바닥 위 panda_link0 높이
REST_Z_LINK0 = TABLE_TOP + CUBE_HALF - LINK0_Z  # [m] 팔 링크 기준 정착한 큐브 중심 높이 0.464
LIFT_MIN = TABLE_TOP + CUBE_HALF + 0.02  # [m] 월드 z 가 이보다 높으면 들림 (탁자 위 큐브보다 2 cm)
GRIPPER_CLOSED = 0.035  # [m] 두 손가락 관절이 이보다 작으면 닫힘 (열림 0.04)
LINK0 = SceneEntityCfg("robot", body_names="panda_link0")
FINGERS = SceneEntityCfg("robot", joint_names=["panda_finger_joint.*"])
ARM_HAND = SceneEntityCfg("robot", joint_names=["panda_joint.*", "panda_finger_joint.*"])

# 학습용 마커 오차. 명목 마커 (꼭짓점 0.2/0.05 px, 외부 보정 4 mm·0.3°) 에 에피소드마다 0.5–2.5 배 (비관 수준까지),
# 정착 뒤 놓침 0.5, 들린 동안은 에피소드마다 멈춤·손 FK 넘김 반반. 카메라는 Ridgeback base_link (0.20, 0.30, 1.25) 의 팔 링크 좌표
MARKER_TRAIN = PerceptionErrorCfg(
    px_fix=0.2,
    px_jit=0.05,
    extr_trans_std=0.004,
    extr_rot_std=math.radians(0.3),
    scale_range=(0.5, 2.5),
    drop_prob=0.5,
    post_grasp="mix",
    hold_prob=0.5,
    lift_z=REST_Z_LINK0 + 0.019,
    cam_pos=(-0.10, 0.30, 0.97),
)


# 준비 자세. 손끝이 팔 링크 기준 (0.30, 0, 0.62) (탁자 윗면 위 0.18 m) 에서 아래를 보고 팔꿈치는 팔 base 뒤 높이 있다
# (Franka DH 순기구학·IK 로 계산. Ridgeback 기본 자세는 손끝이 탁자 윗면보다 0.19 m 낮아 탁자 옆면을 민다)
READY_STATE = RIDGEBACK_FRANKA_PANDA_CFG.init_state.replace(
    joint_pos={
        "dummy_base_prismatic_y_joint": 0.0,
        "dummy_base_prismatic_x_joint": 0.0,
        "dummy_base_revolute_z_joint": 0.0,
        "panda_joint1": 0.0,
        "panda_joint2": -0.658,
        "panda_joint3": 0.0,
        "panda_joint4": -1.915,
        "panda_joint5": 0.0,
        "panda_joint6": 1.257,
        "panda_joint7": 0.741,
        "panda_finger_joint.*": 0.04,
    }
)


@configclass
class RidgebackLiftSceneCfg(InteractiveSceneCfg):
    """Ridgeback + Franka, 탁자, 큐브, 손끝 프레임."""

    robot = RIDGEBACK_FRANKA_PANDA_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot", init_state=READY_STATE)
    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(TABLE_EDGE + TABLE_DEPTH / 2, 0.0, TABLE_TOP / 2)),
        spawn=sim_utils.CuboidCfg(
            size=(TABLE_DEPTH, 2 * TABLE_HALF_WIDTH, TABLE_TOP),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.62, 0.55, 0.45)),
        ),
    )
    object = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Object",
        init_state=RigidObjectCfg.InitialStateCfg(pos=(TABLE_EDGE + 0.3, 0.0, TABLE_TOP + CUBE_HALF + 0.005), rot=(0, 0, 0, 1)),
        spawn=UsdFileCfg(
            usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/Blocks/DexCube/dex_cube_instanceable.usd",
            scale=(0.8, 0.8, 0.8),
            rigid_props=RigidBodyPropertiesCfg(
                solver_position_iteration_count=16,
                solver_velocity_iteration_count=1,
                max_angular_velocity=1000.0,
                max_linear_velocity=1000.0,
                max_depenetration_velocity=5.0,
                disable_gravity=False,
            ),
        ),
    )
    ee_frame = FrameTransformerCfg(
        prim_path="{ENV_REGEX_NS}/Robot/panda_link0",
        debug_vis=False,
        target_frames=[
            FrameTransformerCfg.FrameCfg(
                prim_path="{ENV_REGEX_NS}/Robot/panda_hand", name="end_effector", offset=OffsetCfg(pos=(0.0, 0.0, 0.1034))
            )
        ],
    )
    plane = AssetBaseCfg(prim_path="/World/GroundPlane", spawn=GroundPlaneCfg())
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0))


@configclass
class CommandsCfg:
    object_goal = mdp.LiftGoalCommandCfg(resampling_time_range=(1.0e6, 1.0e6), debug_vis=False, table_top=TABLE_TOP)


@configclass
class ActionsCfg:
    arm_action = base_mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=["panda_joint.*"], scale=0.5, use_default_offset=True
    )
    gripper_action = base_mdp.BinaryJointPositionActionCfg(
        asset_name="robot",
        joint_names=["panda_finger.*"],
        open_command_expr={"panda_finger_.*": 0.04},
        close_command_expr={"panda_finger_.*": 0.0},
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        """정책 (actor) 관측. 물체는 인식 출처의 팔 링크 기준 위치 + 마커 yaw (sin 4ψ, cos 4ψ)."""

        joint_pos = ObsTerm(func=base_mdp.joint_pos_rel, params={"asset_cfg": ARM_HAND})
        joint_vel = ObsTerm(func=base_mdp.joint_vel_rel, params={"asset_cfg": ARM_HAND})
        object = ObsTerm(func=object_position_perceived, params={"source": "gt", "yaw": True, "robot_cfg": LINK0})
        target = ObsTerm(func=base_mdp.generated_commands, params={"command_name": "object_goal"})
        actions = ObsTerm(func=base_mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class PrivilegedCfg(ObsGroup):
        """critic 에만 주는 정답 (비대칭 학습). 큐브의 정답 위치·yaw 와 선속도 (팔 링크 기준)."""

        object_gt = ObsTerm(func=object_position_perceived, params={"source": "gt", "yaw": True, "robot_cfg": LINK0})
        object_vel = ObsTerm(func=mdp.object_lin_vel_in_frame, params={"robot_cfg": LINK0})

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    privileged: PrivilegedCfg = PrivilegedCfg()


@configclass
class EventCfg:
    reset_all = EventTerm(func=base_mdp.reset_scene_to_default, mode="reset")
    reset_stop_and_object = EventTerm(
        func=mdp.reset_stop_and_object,
        mode="reset",
        params={
            "table_edge": TABLE_EDGE,
            "table_top": TABLE_TOP,
            "table_half_width": TABLE_HALF_WIDTH,
            "heading_range": (-math.radians(30.0), math.radians(30.0)),
            "gap_range": (0.03, 0.10),
            "lateral_range": (-0.10, 0.10),
            "radius_range": (0.38, 0.60),
            "bearing_range": (-math.radians(55.0), math.radians(55.0)),
            "yaw_range": (-math.pi / 4, math.pi / 4),
        },
    )


@configclass
class RewardsCfg:
    reaching_object = RewTerm(func=lift_mdp.object_ee_distance, params={"std": 0.1}, weight=1.0)
    grasp_alignment = RewTerm(
        func=mdp.grasp_yaw_alignment, params={"std": 0.05, "hand_cfg": SceneEntityCfg("robot", body_names="panda_hand")}, weight=0.5
    )
    lifting_object = RewTerm(
        func=mdp.object_lifted_closed,
        params={"minimal_height": LIFT_MIN, "gripper_threshold": GRIPPER_CLOSED, "gripper_cfg": FINGERS},
        weight=15.0,
    )
    object_goal_tracking = RewTerm(
        func=mdp.object_goal_distance_closed,
        params={"std": 0.3, "minimal_height": LIFT_MIN, "gripper_threshold": GRIPPER_CLOSED, "gripper_cfg": FINGERS,
                "command_name": "object_goal"},
        weight=16.0,
    )
    object_goal_tracking_fine_grained = RewTerm(
        func=mdp.object_goal_distance_closed,
        params={"std": 0.05, "minimal_height": LIFT_MIN, "gripper_threshold": GRIPPER_CLOSED, "gripper_cfg": FINGERS,
                "command_name": "object_goal"},
        weight=5.0,
    )
    action_rate = RewTerm(func=base_mdp.action_rate_l2, weight=-1e-4)
    joint_vel = RewTerm(func=base_mdp.joint_vel_l2, weight=-1e-4, params={"asset_cfg": ARM_HAND})


@configclass
class RewardsV1Cfg(RewardsCfg):
    """v1. 큐브를 탁자 밖으로 떨어뜨려 끝나면 벌점 (dt 를 곱해 한 번에 −4). R3 seed 3 은 it 200–1000 에 떨어뜨림 60–78% 에 갇혔다."""

    object_drop_penalty = RewTerm(func=base_mdp.is_terminated_term, weight=-200.0, params={"term_keys": "object_dropping"})


@configclass
class CurriculumV1Cfg:
    """v1. 잡기를 배운 뒤 (들기 보상 ≥ 10) 500 it 동안 행동·관절 속도 벌점을 −1e-4 → −1e-2 로 (원래 Franka −1e-1 의 1/10)."""

    penalties = CurrTerm(
        func=mdp.ramp_penalties_after_lift,
        params={"term_names": ["action_rate", "joint_vel"], "start_weight": -1e-4, "end_weight": -1e-2, "lift_threshold": 10.0,
                "ramp_steps": 500 * 24},  # 24 = rsl_rl num_steps_per_env
    )


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=base_mdp.time_out, time_out=True)
    object_dropping = DoneTerm(
        func=base_mdp.root_height_below_minimum, params={"minimum_height": TABLE_TOP - 0.1, "asset_cfg": SceneEntityCfg("object")}
    )


@configclass
class RidgebackLiftEnvCfg(ManagerBasedRLEnvCfg):
    """정답 TF 를 받는 기준 환경. :class:`RidgebackLiftMarkerEnvCfg` 는 정책 관측만 마커 오차 TF 로 바꾼다."""

    scene: RidgebackLiftSceneCfg = RidgebackLiftSceneCfg(num_envs=4096, env_spacing=3.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()

    def __post_init__(self):
        self.decimation = 2
        self.episode_length_s = 6.0
        self.sim.dt = 0.01  # 100 Hz, 정책 50 Hz
        self.sim.render_interval = self.decimation
        self.sim.physics = PhysxCfg(
            bounce_threshold_velocity=0.01,
            gpu_found_lost_aggregate_pairs_capacity=1024 * 1024 * 4,
            gpu_total_aggregate_pairs_capacity=64 * 1024,
            friction_correlation_distance=0.00625,
        )


@configclass
class RidgebackLiftMarkerEnvCfg(RidgebackLiftEnvCfg):
    """정책이 마커 오차 TF (위치 + yaw) 를 받는 환경. critic 은 그대로 정답을 본다."""

    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.object = ObsTerm(
            func=object_position_perceived, params={"source": "model", "error": MARKER_TRAIN, "yaw": True, "robot_cfg": LINK0}
        )


@configclass
class RidgebackLiftV1EnvCfg(RidgebackLiftEnvCfg):
    """v1 정답 TF 환경 (떨어뜨림 벌점 + 배운 뒤 천천히 켜는 벌점 curriculum)."""

    rewards: RewardsV1Cfg = RewardsV1Cfg()
    curriculum: CurriculumV1Cfg = CurriculumV1Cfg()


@configclass
class RidgebackLiftMarkerV1EnvCfg(RidgebackLiftMarkerEnvCfg):
    """v1 마커 오차 TF 환경."""

    rewards: RewardsV1Cfg = RewardsV1Cfg()
    curriculum: CurriculumV1Cfg = CurriculumV1Cfg()


# v2·v3 (2026-11-28 떨림 고치기). 배포 정책은 든 채 그리퍼를 거의 매 step 열고 닫고 (golden 269번), 팔 행동이 래퍼 자르기
# ±10 에 붙은 on/off 제어다 (잘리기 전 ±97). 벌점은 들기를 배운 뒤 (이어 학습이면 곧바로) 500 it 동안 천천히 올린다
WRAPPER_CLIP = 10.0  # [행동] v0–v2 rsl_rl 래퍼 clip_actions (agents/rsl_rl_ppo_cfg.py) 와 같은 값
ARM_SCALE = 0.5  # ActionsCfg.arm_action.scale
ARM_TARGET_CLIP = {
    f"panda_joint{i}": (READY_STATE.joint_pos[f"panda_joint{i}"] - WRAPPER_CLIP * ARM_SCALE,
                        READY_STATE.joint_pos[f"panda_joint{i}"] + WRAPPER_CLIP * ARM_SCALE)
    for i in range(1, 8)
}
"""[rad] v3 팔 목표 범위. READY ± 5 rad = 래퍼가 ±10 으로 자른 뒤 0.5 배 한 목표와 같은 물리 목표."""


def use_env_clip(cfg) -> None:
    """자르기를 래퍼 밖 (env 안) 으로. 팔 목표 READY ± 5 rad, 관측 last_action ±10 → 물리 목표·관측은 래퍼 ±10 자르기와 같다 (v3·v4)."""
    cfg.actions.arm_action = cfg.actions.arm_action.replace(clip=dict(ARM_TARGET_CLIP))
    cfg.observations.policy.actions = ObsTerm(func=base_mdp.last_action, clip=(-WRAPPER_CLIP, WRAPPER_CLIP))


@configclass
class RewardsV2Cfg(RewardsCfg):
    """v2. 그리퍼 명령 뒤집기 벌점 (무게는 curriculum 이 0 → −5 로 올린다, step 당 최대 −0.1 = 들기 최대의 1/3)."""

    gripper_toggle = RewTerm(func=mdp.gripper_toggle, weight=0.0)


@configclass
class CurriculumV2Cfg:
    gripper = CurrTerm(
        func=mdp.ramp_penalties_after_lift,
        params={"term_names": ["gripper_toggle"], "start_weight": 0.0, "end_weight": -5.0, "lift_threshold": 10.0,
                "ramp_steps": 500 * 24},  # 24 = rsl_rl num_steps_per_env
    )


@configclass
class RewardsV2bCfg(RewardsCfg):
    """v2b. 그리퍼 행동 연속값 변화 벌점 (curriculum 이 −1e-4 → −1e-1). v2 뒤집기 횟수 벌점은 J1 실패 (2026-11-29, 283 → 283).

    ±6 을 번갈아 내는 지금 정책은 step 당 변화 제곱 약 144 → −1e-1 에서 step 당 약 0.29 (들기 최대 0.3) 를 잃는다.
    """

    gripper_rate = RewTerm(func=mdp.gripper_action_rate_l2, weight=-1e-4)


@configclass
class CurriculumV2bCfg:
    gripper = CurrTerm(
        func=mdp.ramp_penalties_after_lift,
        params={"term_names": ["gripper_rate"], "start_weight": -1e-4, "end_weight": -1e-1, "lift_threshold": 10.0,
                "ramp_steps": 500 * 24},
    )


@configclass
class RewardsV2cCfg(RewardsV2bCfg):
    """v2c. v2b 결과에서 이어 학습. 연속값 변화 벌점은 v2b 끝값 −1e-1 에 고정하고 뒤집기 횟수 벌점 (0 → −5) 을 얹는다.

    v2b 는 진폭만 ±6 → ±1.3 으로 줄이고 매 step 부호를 바꾸는 2-step 순환은 그대로였다 (J1 283 → 282, 2026-11-29).
    진폭이 작아져 그리퍼 std 를 1.0 으로 다시 키우면 (run_jitter.sh, reset_std --set_std 7=1.0) 뒤집지 않는 표본이 생겨
    횟수 벌점을 배울 수 있다 (v2 때는 ±6 대 std 0.75 라 없었다).
    """

    gripper_rate = RewTerm(func=mdp.gripper_action_rate_l2, weight=-1e-1)
    gripper_toggle = RewTerm(func=mdp.gripper_toggle, weight=0.0)


@configclass
class CurriculumV2cCfg:
    toggle = CurrTerm(
        func=mdp.ramp_penalties_after_lift,
        params={"term_names": ["gripper_toggle"], "start_weight": 0.0, "end_weight": -5.0, "lift_threshold": 10.0,
                "ramp_steps": 500 * 24},
    )


@configclass
class RewardsV3Cfg(RewardsV2cCfg):
    """v3. v2c 결과에서 이어 학습. action_rate 를 잘리기 전 팔 7차원 행동 변화로 바꾼다.

    그리퍼 두 벌점은 v2c 끝값 (연속값 −1e-1, 뒤집기 −5) 에 고정한다. v2c 까지 그리퍼만 벌해서는 2-step 순환이 남았고
    (J1 283 → 282), 그리퍼 출력이 직전 팔 행동 부호를 따라갔다 (부호만 바꾸면 78% 뒤집힘) → 팔 순환을 직접 끊는다.
    """

    gripper_toggle = RewTerm(func=mdp.gripper_toggle, weight=-5.0)
    action_rate = RewTerm(func=mdp.arm_action_rate_l2, weight=-1e-4)


@configclass
class CurriculumV3Cfg:
    arm = CurrTerm(
        func=mdp.ramp_penalties_after_lift,
        params={"term_names": ["action_rate"], "start_weight": -1e-4, "end_weight": -1e-1, "lift_threshold": 10.0,
                "ramp_steps": 500 * 24},  # 끝 무게 = 원래 Isaac Lab Franka 들기
    )


@configclass
class RidgebackLiftMarkerV2EnvCfg(RidgebackLiftMarkerEnvCfg):
    """v2 마커 오차 TF 환경 (v0 마커 + 그리퍼 뒤집기 벌점)."""

    rewards: RewardsV2Cfg = RewardsV2Cfg()
    curriculum: CurriculumV2Cfg = CurriculumV2Cfg()


@configclass
class RidgebackLiftMarkerV2bEnvCfg(RidgebackLiftMarkerEnvCfg):
    """v2b 마커 오차 TF 환경 (v0 마커 + 그리퍼 행동 연속값 변화 벌점)."""

    rewards: RewardsV2bCfg = RewardsV2bCfg()
    curriculum: CurriculumV2bCfg = CurriculumV2bCfg()


@configclass
class RidgebackLiftMarkerV2cEnvCfg(RidgebackLiftMarkerEnvCfg):
    """v2c 마커 오차 TF 환경 (v2b 고정 무게 + 그리퍼 뒤집기 횟수 벌점)."""

    rewards: RewardsV2cCfg = RewardsV2cCfg()
    curriculum: CurriculumV2cCfg = CurriculumV2cCfg()


@configclass
class RidgebackLiftMarkerV3EnvCfg(RidgebackLiftMarkerV2cEnvCfg):
    """v3 마커 오차 TF 환경. 자르기를 래퍼 밖 (env 안) 으로 옮겨 벌점이 잘리기 전 행동을 본다.

    러너는 clip_actions=None 이다. 팔 목표는 READY ± 5 rad, 관측 last_action 은 ±10 으로 잘라서 물리 목표·관측이
    v0–v2 (그리고 장면 앱 pick_policy) 와 같다. 바뀌는 것은 보상이 보는 행동뿐이다.
    """

    rewards: RewardsV3Cfg = RewardsV3Cfg()
    curriculum: CurriculumV3Cfg = CurriculumV3Cfg()

    def __post_init__(self):
        super().__post_init__()
        use_env_clip(self)


# v4 (2026-11-29, 처음부터 다시 학습). 이어 학습 갈래 (v2·v2b·v2c·v3) 는 배포 정책의 ±97 행동과 팔·그리퍼 2-step 순환 때문에
# 실패했다 (v3 는 벌점이 들기를 압도해 큐브를 떨어뜨려 일찍 끝냈다). 처음부터 벌점이 잘리기 전 행동을 보면 행동이 부풀 수 없다
PENALTY_END_V4 = -1e-1  # 원래 Isaac Lab Franka 들기의 action_rate·joint_vel 끝값


@configclass
class RewardsV4Cfg(RewardsV1Cfg):
    """v4. v1 (떨어뜨림 종료 벌점 −200) + action_rate 를 잘리기 전 8차원 전부 (팔 + 그리퍼) 의 변화로 (리셋 첫 step 제외)."""

    action_rate = RewTerm(func=mdp.action_rate_l2_masked, weight=-1e-4)


@configclass
class CurriculumV4Cfg:
    """들기를 배운 뒤 500 it 동안 action_rate·joint_vel 을 −1e-4 → −1e-1."""

    penalties = CurrTerm(
        func=mdp.ramp_penalties_after_lift,
        params={"term_names": ["action_rate", "joint_vel"], "start_weight": -1e-4, "end_weight": PENALTY_END_V4,
                "lift_threshold": 10.0, "ramp_steps": 500 * 24},
    )


@configclass
class RidgebackLiftV4EnvCfg(RidgebackLiftEnvCfg):
    """v4 정답 TF 환경 (처음 3000 it). env 안 자르기 + 잘리기 전 행동 벌점 램프 + 떨어뜨림 벌점."""

    rewards: RewardsV4Cfg = RewardsV4Cfg()
    curriculum: CurriculumV4Cfg = CurriculumV4Cfg()

    def __post_init__(self):
        super().__post_init__()
        use_env_clip(self)


@configclass
class RidgebackLiftMarkerV4EnvCfg(RidgebackLiftMarkerEnvCfg):
    """v4 마커 오차 TF 환경 (정답 TF run 에서 이어 2000 it). 벌점은 끝값 −1e-1 고정이다.

    이어 학습에서 curriculum 이 다시 −1e-4 부터 램프하면 벌점이 풀리므로 고정한다. 정답 단계 끝에 램프가 다 올랐는지는
    run_jitter.sh 가 학습 로그로 확인한다.
    """

    rewards: RewardsV4Cfg = RewardsV4Cfg()

    def __post_init__(self):
        super().__post_init__()
        use_env_clip(self)
        self.rewards.action_rate.weight = PENALTY_END_V4
        self.rewards.joint_vel.weight = PENALTY_END_V4


# v4b·v4c (2026-11-29). v4 는 팔 포화를 없앴지만 (38% → 0.08%) 그리퍼가 ±0.8 로 매 step 부호를 바꾸고 (J1 282),
# 팔 목표가 step 마다 0.1–0.4 rad 출렁인다 (J3·J4). 한 번에 하나씩, v4 마커에서 이어 학습한다
GRIP_HYST = 1.0  # [행동] 그리퍼 히스테리시스 문턱
PENALTY_END_V4C = -0.5  # v4c action_rate 끝값


@configclass
class RidgebackLiftMarkerV4bEnvCfg(RidgebackLiftMarkerV4EnvCfg):
    """v4b. v4 마커 + 그리퍼 히스테리시스 (문턱 ±1). 벌점은 v4 마커와 같다 (−0.1 고정)."""

    def __post_init__(self):
        super().__post_init__()
        g = self.actions.gripper_action
        self.actions.gripper_action = mdp.HysteresisBinaryJointPositionActionCfg(
            asset_name=g.asset_name, joint_names=g.joint_names, open_command_expr=g.open_command_expr,
            close_command_expr=g.close_command_expr, threshold=GRIP_HYST,
        )


@configclass
class CurriculumV4cCfg:
    """v4b 결과에서 action_rate 만 −0.1 → −0.5 (500 it)."""

    penalties = CurrTerm(
        func=mdp.ramp_penalties_after_lift,
        params={"term_names": ["action_rate"], "start_weight": PENALTY_END_V4, "end_weight": PENALTY_END_V4C,
                "lift_threshold": 10.0, "ramp_steps": 500 * 24},
    )


@configclass
class RidgebackLiftMarkerV4cEnvCfg(RidgebackLiftMarkerV4bEnvCfg):
    """v4c. v4b + action_rate 끝값 −0.5 (joint_vel −0.1 그대로)."""

    curriculum: CurriculumV4cCfg = CurriculumV4cCfg()


# v4d (D1, v4c 뒤 J3·J4 실패 때 설계 값 한 번 다시). v4c 결과에서 action_rate 끝값만 −0.5 → −1.0
PENALTY_END_V4D = -1.0


@configclass
class CurriculumV4dCfg:
    """v4c 결과에서 action_rate 만 −0.5 → −1.0 (500 it)."""

    penalties = CurrTerm(
        func=mdp.ramp_penalties_after_lift,
        params={"term_names": ["action_rate"], "start_weight": PENALTY_END_V4C, "end_weight": PENALTY_END_V4D,
                "lift_threshold": 10.0, "ramp_steps": 500 * 24},
    )


@configclass
class RidgebackLiftMarkerV4dEnvCfg(RidgebackLiftMarkerV4bEnvCfg):
    """v4d. v4b (히스테리시스 그리퍼) + action_rate 끝값 −1.0 (v4c 에서 이어 학습)."""

    curriculum: CurriculumV4dCfg = CurriculumV4dCfg()


@configclass
class RidgebackLiftMarkerV4LatchEnvCfg(RidgebackLiftMarkerV4bEnvCfg):
    """평가 전용 진단 (2026-11-29). v4b 그리퍼에서 여는 문턱을 없앤 래치 (한 번 닫으면 에피소드 끝까지 안 엶).

    v4b·v4c 정책은 그리퍼를 매 step 열고 닫는다 (J1 282). 래치로 평가해 성공률이 유지되면 그 뒤집기는 쓸모없는 버릇이고,
    떨어지면 정책이 다시 쥐기로 버틴다는 뜻이다. 학습에는 쓰지 않는다.
    """

    def __post_init__(self):
        super().__post_init__()
        self.actions.gripper_action = self.actions.gripper_action.replace(open_threshold=1.0e9)


# v5 (2026-12-08, 다시 처음부터). v4d 는 큐브 윗모서리를 얕게 쥐고 매 step 다시 쥐어 버틴다 (래치 평가 성공 76–81%, 끝까지 쥔 env 0).
# 손가락 강성 1e5 라 쥘 때마다 effort 한계 200 N 으로 조이는 탓이다. 래치 힘 탐침 (logs/jitter/s1/probe_force) 에서 70 N 이 끝까지
# 쥠 90.4% 로 가장 좋았다. 히스테리시스 ±1 은 처음부터, action_rate 는 리셋 첫 step 도 센다 (출발 목표 점프에 대가), joint_vel 끝값은
# −2.0 이다 (배포 정책·v4d 는 출발 0.4 s 동안 팔 관절이 한계 속도로 달린다, 12-08 측정)
FINGER_EFFORT_V5 = 70.0  # [N] 힘 탐침 F* (실제 Franka 손 연속 힘과 같다). 강성 1e5·감쇠 1e3 은 그대로
PENALTY_END_V5_JV = -2.0  # joint_vel 끝값


def use_v5_hand(cfg, effort: float = FINGER_EFFORT_V5) -> None:
    """v5 손. 손가락 effort 한계만 새 dict 로 바꾸고 (원본 RIDGEBACK_FRANKA_PANDA_CFG 는 그대로) 그리퍼를 히스테리시스 ±1 로."""
    acts = cfg.scene.robot.actuators
    cfg.scene.robot.actuators = {**acts, "panda_hand": acts["panda_hand"].replace(joint_effort_limit=effort)}
    g = cfg.actions.gripper_action
    cfg.actions.gripper_action = mdp.HysteresisBinaryJointPositionActionCfg(
        asset_name=g.asset_name, joint_names=g.joint_names, open_command_expr=g.open_command_expr,
        close_command_expr=g.close_command_expr, threshold=GRIP_HYST,
    )


@configclass
class RewardsV5Cfg(RewardsV1Cfg):
    """v5. v1 (떨어뜨림 종료 벌점 −200) + action_rate 는 Isaac Lab 기본 (8차원, 리셋 첫 step 포함 = 첫 목표 점프 ‖a₀‖² 에도 대가)."""

    action_rate = RewTerm(func=base_mdp.action_rate_l2, weight=-1e-4)


@configclass
class CurriculumV5aCfg:
    """들기를 배운 뒤 500 it 동안 action_rate −1e-4 → −0.1, joint_vel −1e-4 → −2.0. 끝값이 달라 항이 둘이고, 같은 들기 기준이라 같은 때 시작한다."""

    action_rate_ramp = CurrTerm(
        func=mdp.ramp_penalties_after_lift,
        params={"term_names": ["action_rate"], "start_weight": -1e-4, "end_weight": PENALTY_END_V4, "lift_threshold": 10.0,
                "ramp_steps": 500 * 24},
    )
    joint_vel_ramp = CurrTerm(
        func=mdp.ramp_penalties_after_lift,
        params={"term_names": ["joint_vel"], "start_weight": -1e-4, "end_weight": PENALTY_END_V5_JV, "lift_threshold": 10.0,
                "ramp_steps": 500 * 24},
    )


@configclass
class RidgebackLiftV5EnvCfg(RidgebackLiftEnvCfg):
    """v5 정답 TF 환경 (처음 3000 it). env 안 자르기 + v5 손 (70 N, 히스테리시스) + 두 벌점 램프 + 떨어뜨림 벌점."""

    rewards: RewardsV5Cfg = RewardsV5Cfg()
    curriculum: CurriculumV5aCfg = CurriculumV5aCfg()

    def __post_init__(self):
        super().__post_init__()
        use_env_clip(self)
        use_v5_hand(self)


@configclass
class RidgebackLiftMarkerV5aEnvCfg(RidgebackLiftMarkerEnvCfg):
    """v5a 마커 오차 TF 환경 (정답 run 에서 이어 2000 it). 벌점은 끝값 고정 (action_rate −0.1, joint_vel −2.0, v4 마커와 같은 이유)."""

    rewards: RewardsV5Cfg = RewardsV5Cfg()

    def __post_init__(self):
        super().__post_init__()
        use_env_clip(self)
        use_v5_hand(self)
        self.rewards.action_rate.weight = PENALTY_END_V4
        self.rewards.joint_vel.weight = PENALTY_END_V5_JV


@configclass
class CurriculumV5Cfg:
    """v5a 결과에서 action_rate 만 −0.1 → −1.0 (500 it, v4d 끝값)."""

    penalties = CurrTerm(
        func=mdp.ramp_penalties_after_lift,
        params={"term_names": ["action_rate"], "start_weight": PENALTY_END_V4, "end_weight": PENALTY_END_V4D,
                "lift_threshold": 10.0, "ramp_steps": 500 * 24},
    )


@configclass
class RidgebackLiftMarkerV5EnvCfg(RidgebackLiftMarkerV5aEnvCfg):
    """v5. v5a + action_rate 끝값 −1.0 (v5a 에서 이어 학습, joint_vel −2.0 그대로)."""

    curriculum: CurriculumV5Cfg = CurriculumV5Cfg()


@configclass
class RidgebackLiftMarkerV5LatchEnvCfg(RidgebackLiftMarkerV5EnvCfg):
    """평가 전용 G1 (2026-12-08). v5 그리퍼의 래치판 (한 번 닫으면 에피소드 끝까지 안 엶). 학습에는 쓰지 않는다."""

    def __post_init__(self):
        super().__post_init__()
        self.actions.gripper_action = self.actions.gripper_action.replace(open_threshold=1.0e9)


# v6 (2026-12-08, v4d 에서 이어 학습). v5 (처음부터, joint_vel −2.0) 는 들기 보상을 눌러 실패했다. v4d 는 든 뒤 매 step 그리퍼를
# 다시 쥐어 버티고 (action_rate −6.7/s 대부분이 그 뒤집기), 팔은 25 Hz 로 떨며 (정책이 만든 진동), 출발 첫 step 에 관절 가속도
# 130 rad/s² 로 한 step 만에 속도 한계다. 들린 뒤 그리퍼를 잠그고 (장면 앱 넘겨받기와 같은 뜻), 손가락 70 N (v5 힘 탐침),
# 팔 관절 가속 벌점 (리셋 뒤 정지에서 잼) 을 들기 EMA ≥ 10 뒤 500 it 동안 −1e-6 → −1e-3 으로 올린다. action_rate·joint_vel 은 v4d 그대로
ACC_START_V6 = -1.0e-6  # 0 이면 매니저가 항을 부르지 않아 직전 속도가 낡는다
ACC_END_V6 = -1.0e-3  # v4d 움직임 그대로면 −13.4/s (들기 13.3/s 와 비슷), 첫 step 점프 0.72 > 한 step 늦음 0.42 (12-08 어림)
ARM = SceneEntityCfg("robot", joint_names=["panda_joint.*"])


@configclass
class RewardsV6Cfg(RewardsV4Cfg):
    """v6. v4 (떨어뜨림 −200, action_rate 첫 step 뺌) + 팔 7 관절 가속도 벌점."""

    arm_acc = RewTerm(func=mdp.arm_joint_acc_l2, weight=ACC_START_V6, params={"asset_cfg": ARM})


@configclass
class CurriculumV6Cfg:
    """들기 EMA ≥ 10 뒤 500 it 동안 팔 가속 벌점만 −1e-6 → −1e-3."""

    arm_acc_ramp = CurrTerm(
        func=mdp.ramp_penalties_after_lift,
        params={"term_names": ["arm_acc"], "start_weight": ACC_START_V6, "end_weight": ACC_END_V6, "lift_threshold": 10.0,
                "ramp_steps": 500 * 24},
    )


@configclass
class RidgebackLiftMarkerV6EnvCfg(RidgebackLiftMarkerV4EnvCfg):
    """v6. v4d (마커, env 안 자르기, action_rate −1.0, joint_vel −0.1) + 손가락 70 N + 들린 뒤 잠금 그리퍼 + 팔 가속 벌점 램프."""

    rewards: RewardsV6Cfg = RewardsV6Cfg()
    curriculum: CurriculumV6Cfg = CurriculumV6Cfg()

    def __post_init__(self):
        super().__post_init__()
        self.rewards.action_rate.weight = PENALTY_END_V4D
        use_v5_hand(self)
        self.actions.gripper_action = self.actions.gripper_action.replace(lock_lift_height=LIFT_MIN)


# v6r (2026-12-08 사용자 결정 '간격 기준으로 고쳐 다시'). v6 은 들린 뒤 잠긴 손가락 쌍이 한쪽 관절 끝으로 쏠려 (0.040 / 0.005 m)
# '두 손가락 모두 < 0.035 m' 들기·목표 보상이 거의 꺼졌다 (들기 1.7/s, v4d 13.3). 그래서 들기 EMA 가 10 에 못 닿아 가속 램프가 돌지 않았다
GRASP_SUM_TERMS = ("lifting_object", "object_goal_tracking", "object_goal_tracking_fine_grained")


@configclass
class RidgebackLiftMarkerV6rEnvCfg(RidgebackLiftMarkerV6EnvCfg):
    """v6r. v6 + 들기·목표 보상의 닫힘 판정을 두 손가락 합 < 0.07 m 로 (쏠림과 무관, 열린 손은 계속 뺀다). 물리·램프는 v6 그대로."""

    def __post_init__(self):
        super().__post_init__()
        for name in GRASP_SUM_TERMS:
            term = getattr(self.rewards, name)
            term.params = {**term.params, "closed_by_sum": True}


# v7 (2026-12-08 사용자 결정 '깊이 조건 잠금'·'가속 한계 두기'). v6r 은 들린 첫 순간에 얕고 비뚤게 쥔 것도 잠가 놓치고 (든 뒤 놓침 5.74%,
# 그 env 깊이 중앙값 −51.6 mm·기울기 31°), 출발 첫 step 에 손목이 속도 한계에 닿는다 (S1 130.5). 값은 학습 없는 탐침 (seed 202) 의 결과 전 규칙으로 정했다.
# P0 → D −25 mm·T 30° (좋은 쥐기 92.5%·나쁜 쥐기 24.0% 잠김), P1 → 출발점 v6r, P2 → A 100 (S1 33.5, 학습 전 Mn_hand 성공 52.9%)
LOCK_DEPTH_V7 = -0.025  # [m] 잠금 최소 쥐기 깊이 (tcp_offset − 손 좌표 큐브 중심 z)
LOCK_TILT_V7 = 30.0  # [deg] 잠금 최대 손 안 기울기
ARM_ACC_V7 = 100.0  # [rad/s²] 팔 관절 목표 가속 한계 (가속·감속 같음, 최고 속도는 sim 관절 속도 한계 그대로)


@configclass
class RidgebackLiftMarkerV7EnvCfg(RidgebackLiftMarkerV6rEnvCfg):
    """v7. v6r + 깊이 조건 잠금 (깊이 ≥ D ∧ 손 안 기울기 ≤ T 일 때만 들린 뒤 잠금) + 팔 관절 목표 가속 한계. 보상·램프·물리는 v6r 그대로."""

    def __post_init__(self):
        super().__post_init__()
        self.actions.gripper_action = self.actions.gripper_action.replace(lock_min_depth=LOCK_DEPTH_V7, lock_max_tilt_deg=LOCK_TILT_V7)
        self.actions.arm_action = mdp.accel_limited_arm_cfg(self.actions.arm_action, ARM_ACC_V7)


# v8 (2026-12-09 사용자 결정 '정책은 접근만, 쥐기는 정해진 동작'). v5–v7 은 정책이 얕고 비뚤게 쥔 뒤 매 step 다시 쥐어 판정에 실패했다
# (보상에 깊이 항이 없음). 학습 없이 v4d 가중치를 numpy 넘겨받기 core (handoff.py) 로 감싼다. 평가·영상·golden 이 과제의 handoff_* 상수로
# 정책을 감싼다 (scripts/handoff_policy.py). 반경·변형은 학습 없는 탐침 (seed 202) P1·P2 의 결과 전 규칙으로 정한다
HANDOFF_RADIUS_V8 = 0.20  # [m] 넘겨받는 손끝–큐브 거리. 탐침 P1 r 규칙 (Mn_hand 성공∧쥠 r 8·12·16·20 = 86.77/88.60/95.21/97.95%) → 20 cm
HANDOFF_VARIANT_V8 = "a"  # 끝까지 정해진 동작. P2 문 규칙에서 V-b 는 H 72–86% 로 실패, V-a 는 v8.1 고침 (84dc983) 뒤 통과 (p1fix_r20)


@configclass
class RidgebackLiftMarkerV8EnvCfg(RidgebackLiftMarkerV4bEnvCfg):
    """v8 (평가 전용). v4b 마커 과제 (env 안 자르기, 히스테리시스 ±1) + v5 손 (손가락 70 N) + 넘겨받기 상수.
    팔 행동은 일반 관절 위치다 (가속 한계는 core 안에 있다). 그리퍼는 잠그지 않는다 (core 가 든 뒤 열지 않는다)."""

    handoff_radius: float = HANDOFF_RADIUS_V8
    handoff_variant: str = HANDOFF_VARIANT_V8

    def __post_init__(self):
        super().__post_init__()
        use_v5_hand(self)
