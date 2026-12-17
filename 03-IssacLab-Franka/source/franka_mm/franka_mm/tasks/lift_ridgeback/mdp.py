# Ridgeback + Franka 탁자 앞 들기 태스크의 MDP 항. 정차 자세·물체 배치 리셋, 팔 링크 기준 들기 목표, 그리퍼 닫힘 조건 보상
from __future__ import annotations

import math
from dataclasses import MISSING, fields
from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp.actions.actions_cfg import BinaryJointPositionActionCfg, JointPositionActionCfg
from isaaclab.envs.mdp.actions.binary_joint_actions import BinaryJointPositionAction
from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
from isaaclab.managers import CommandTerm, CommandTermCfg, EventTermCfg, ManagerTermBase, SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import euler_xyz_from_quat, matrix_from_quat, quat_from_euler_xyz, subtract_frame_transforms

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

BASE_JOINTS = ("dummy_base_prismatic_x_joint", "dummy_base_prismatic_y_joint", "dummy_base_revolute_z_joint")
LINK0_OFFSET = (0.30, 0.0, 0.28)
"""base_link → panda_link0 [m] (USD 의 base_to_arm_mount_joint (0, 0, 0.28) + panda_arm_mount_joint (0.3, 0, 0))."""
BASE_FRONT, BASE_HALF_WIDTH = 0.48, 0.3965
"""Ridgeback 외형의 앞끝 [m] 과 반폭 [m] (base_link 기준)."""


class reset_stop_and_object(ManagerTermBase):
    """차체를 탁자 앞에 여러 방향으로 세우고 (가상 base 관절), 팔이 닿는 탁자 위 자리에 큐브를 놓는 리셋 이벤트.

    정차 방향 ψ 는 탁자 법선 기준이고, 차체 앞 모서리가 탁자 가장자리에서 ``gap`` 만큼 떨어지도록 뒤로 물린다.
    큐브는 팔 base (panda_link0) 기준 반경·방위 후보 중 탁자 안쪽 (가장자리·옆끝에서 ``edge_margin``) 에 놓이는 첫 후보다.
    env 별 기록 :attr:`info` = (정차 방향 ψ, 팔 기준 방위 β, 반경 r, 큐브 yaw) [rad, rad, m, rad] 는 평가가 방향 칸을 나눌 때 쓴다.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        robot = env.scene[cfg.params.get("robot_cfg", SceneEntityCfg("robot")).name]
        self._jids = robot.find_joints(list(BASE_JOINTS), preserve_order=True)[0]
        self.info = torch.zeros(env.num_envs, 4, device=env.device)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: torch.Tensor,
        table_edge: float,
        table_top: float,
        table_half_width: float,
        heading_range: tuple[float, float],
        gap_range: tuple[float, float],
        lateral_range: tuple[float, float],
        radius_range: tuple[float, float],
        bearing_range: tuple[float, float],
        yaw_range: tuple[float, float],
        edge_margin: float = 0.05,
        object_half: float = 0.024,
        num_candidates: int = 32,
        robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ):
        robot, obj = env.scene[robot_cfg.name], env.scene[object_cfg.name]
        dev, n = env.device, len(env_ids)

        def uniform(r, *shape):
            return torch.empty(*shape, device=dev).uniform_(*r)

        psi, gap, lat = uniform(heading_range, n), uniform(gap_range, n), uniform(lateral_range, n)
        corner = BASE_FRONT * torch.cos(psi.abs()) + BASE_HALF_WIDTH * torch.sin(psi.abs())  # 돌린 차체의 가장 앞 x
        bx, by = table_edge - gap - corner, lat
        q = torch.stack([bx, by, psi], 1)
        robot.write_joint_position_to_sim_index(position=q, joint_ids=self._jids, env_ids=env_ids)
        robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q), joint_ids=self._jids, env_ids=env_ids)
        c, s = torch.cos(psi), torch.sin(psi)
        lx = bx + c * LINK0_OFFSET[0] - s * LINK0_OFFSET[1]
        ly = by + s * LINK0_OFFSET[0] + c * LINK0_OFFSET[1]
        r, beta = uniform(radius_range, n, num_candidates), uniform(bearing_range, n, num_candidates)
        ox, oy = lx[:, None] + r * torch.cos(psi[:, None] + beta), ly[:, None] + r * torch.sin(psi[:, None] + beta)
        ok = (ox >= table_edge + edge_margin) & (oy.abs() <= table_half_width - edge_margin)
        # 첫 유효 후보를 고른다. 하나도 없으면 (드묾) 정면 가운데 반경으로 둔다
        pick = ok.float().argmax(1)
        rows = torch.arange(n, device=dev)
        r_sel, b_sel = r[rows, pick], beta[rows, pick]
        none = ~ok.any(1)
        r_sel = torch.where(none, torch.full_like(r_sel, sum(radius_range) / 2), r_sel)
        b_sel = torch.where(none, torch.zeros_like(b_sel), b_sel)
        x, y = lx + r_sel * torch.cos(psi + b_sel), ly + r_sel * torch.sin(psi + b_sel)
        yaw = uniform(yaw_range, n)
        z = torch.full((n,), table_top + object_half + 0.005, device=dev)
        pos = torch.stack([x, y, z], 1) + env.scene.env_origins[env_ids]
        quat = quat_from_euler_xyz(torch.zeros_like(yaw), torch.zeros_like(yaw), yaw)
        obj.write_root_pose_to_sim_index(root_pose=torch.cat([pos, quat], 1), env_ids=env_ids)
        obj.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=dev), env_ids=env_ids)
        self.info[env_ids] = torch.stack([psi, b_sel, r_sel, yaw], 1)


class LiftGoalCommand(CommandTerm):
    """들기 목표. 월드 목표 ``goal_w`` 는 리셋 때 정하고, 명령 (관측) 은 매 step 팔 링크 기준으로 바꾼다."""

    cfg: LiftGoalCommandCfg

    def __init__(self, cfg: LiftGoalCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.robot, self.obj = env.scene[cfg.asset_name], env.scene[cfg.object_name]
        self.frame_id = self.robot.find_bodies(cfg.frame_body)[0][0]
        self.goal_w = torch.zeros(self.num_envs, 3, device=self.device)
        self.goal_b = torch.zeros(self.num_envs, 3, device=self.device)
        self.metrics["goal_distance"] = torch.zeros(self.num_envs, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        """팔 링크 기준 목표 위치 [m], shape [N, 3]."""
        return self.goal_b

    def _resample_command(self, env_ids):
        n, c = len(env_ids), self.cfg
        obj = self.obj.data.root_pos_w.torch[env_ids]
        off = torch.stack(
            [torch.empty(n, device=self.device).uniform_(*r) for r in (c.dx, c.dy, c.dz)], 1
        )
        z = torch.full((n,), c.table_top + c.object_half, device=self.device) + self._env.scene.env_origins[env_ids, 2]
        self.goal_w[env_ids] = torch.stack([obj[:, 0] + off[:, 0], obj[:, 1] + off[:, 1], z + off[:, 2]], 1)
        self._update_command()

    def _update_command(self):
        pos = self.robot.data.body_pos_w.torch[:, self.frame_id]
        quat = self.robot.data.body_quat_w.torch[:, self.frame_id]
        self.goal_b[:] = subtract_frame_transforms(pos, quat, self.goal_w)[0]

    def _update_metrics(self):
        self.metrics["goal_distance"] = torch.linalg.vector_norm(self.goal_w - self.obj.data.root_pos_w.torch, dim=1)


@configclass
class LiftGoalCommandCfg(CommandTermCfg):
    """큐브를 들어 올릴 목표 위치. 리셋 때 큐브 자리 위로 뽑고, 관측은 팔 링크 기준이다."""

    class_type: type = LiftGoalCommand
    asset_name: str = "robot"
    object_name: str = "object"
    frame_body: str = "panda_link0"
    table_top: float = MISSING
    object_half: float = 0.024
    dx: tuple[float, float] = (-0.04, 0.04)
    dy: tuple[float, float] = (-0.04, 0.04)
    dz: tuple[float, float] = (0.05, 0.12)
    """탁자 윗면 위 큐브 중심 높이에 더하는 범위 [m]."""


def fingers_closed(env: ManagerBasedRLEnv, threshold: float, gripper_cfg: SceneEntityCfg, by_sum: bool = False) -> torch.Tensor:
    """두 손가락 관절이 모두 ``threshold`` [m] 보다 닫혀 있는지 (열림 0.04 m, 4.8 cm 큐브를 쥐면 0.024 m).

    by_sum 이면 두 손가락 합이 2·threshold 보다 작은지 본다 (v6r). 잠근 손가락 쌍은 둘 다 effort 한계로 같은 힘을 내 가운데로
    돌아오지 않고 한쪽 관절 끝까지 쏠린다 (v6 들린 뒤 0.040 / 0.005 m). 합은 쏠림과 무관하고, 열린 손 (합 0.08 m) 은 여전히 뺀다.
    """
    q = env.scene[gripper_cfg.name].data.joint_pos.torch[:, gripper_cfg.joint_ids]
    return q.sum(dim=1) < 2 * threshold if by_sum else (q < threshold).all(dim=1)


def object_lifted_closed(
    env: ManagerBasedRLEnv,
    minimal_height: float,
    gripper_threshold: float,
    gripper_cfg: SceneEntityCfg,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    closed_by_sum: bool = False,
) -> torch.Tensor:
    """큐브 중심이 월드 z ``minimal_height`` 보다 높고 그리퍼가 닫혀 있으면 1 (열린 손가락으로 튕기는 꼼수를 막는다).
    closed_by_sum 은 닫힘을 두 손가락 합으로 본다 (fingers_closed by_sum, v6r)."""
    up = env.scene[object_cfg.name].data.root_pos_w.torch[:, 2] - env.scene.env_origins[:, 2] > minimal_height
    return (up & fingers_closed(env, gripper_threshold, gripper_cfg, closed_by_sum)).float()


def object_goal_distance_closed(
    env: ManagerBasedRLEnv,
    std: float,
    minimal_height: float,
    gripper_threshold: float,
    gripper_cfg: SceneEntityCfg,
    command_name: str,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    closed_by_sum: bool = False,
) -> torch.Tensor:
    """들린 채 닫혀 있을 때만 목표 거리 tanh 커널 보상 (closed_by_sum 은 object_lifted_closed 와 같다)."""
    goal_w = env.command_manager.get_term(command_name).goal_w
    d = torch.linalg.vector_norm(goal_w - env.scene[object_cfg.name].data.root_pos_w.torch, dim=1)
    return (object_lifted_closed(env, minimal_height, gripper_threshold, gripper_cfg, object_cfg, closed_by_sum)
            * (1 - torch.tanh(d / std)))


def grasp_yaw_alignment(
    env: ManagerBasedRLEnv,
    std: float,
    hand_cfg: SceneEntityCfg,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """손가락이 벌어지는 축 (손 y 축) 을 큐브 면에 맞추면 커지는 보상 (90° 대칭). 손끝이 큐브에 가까울수록 크게 준다."""
    robot, obj = env.scene[hand_cfg.name], env.scene[object_cfg.name]
    hand_y = matrix_from_quat(robot.data.body_quat_w.torch[:, hand_cfg.body_ids[0]])[:, :, 1]
    a_hand = torch.atan2(hand_y[:, 1], hand_y[:, 0])
    a_obj = euler_xyz_from_quat(obj.data.root_quat_w.torch)[2]
    near = 1 - torch.tanh(
        torch.linalg.vector_norm(obj.data.root_pos_w.torch - env.scene[ee_frame_cfg.name].data.target_pos_w.torch[:, 0], dim=1) / std
    )
    return 0.5 * (1 + torch.cos(4 * (a_hand - a_obj))) * near


def gripper_toggle(env: ManagerBasedRLEnv, index: int = 7) -> torch.Tensor:
    """그리퍼 명령 (부호 이진, 행동 < 0 이면 닫힘) 이 직전 step 과 바뀌었으면 1 (v2).

    리셋 직후 직전 행동은 0 (= 열림) 이다. 배포 정책은 큐브를 든 채 거의 매 step 열고 닫았다 (golden 269번).
    """
    a, prev = env.action_manager.action[:, index], env.action_manager.prev_action[:, index]
    return ((a < 0) != (prev < 0)).float()


def gripper_action_rate_l2(env: ManagerBasedRLEnv, index: int = 7) -> torch.Tensor:
    """그리퍼 행동 (연속값) 변화 제곱 (v2b). 리셋 직후 첫 step 은 뺀다.

    v2 의 뒤집기 횟수 벌점은 배우지 못했다. 그리퍼 행동이 ±6 을 번갈아 내는데 std 가 0.75 라 표본 부호가 바뀌지 않아
    모든 표본이 같은 벌점을 받기 때문이다. 연속값 변화는 표본마다 달라 PPO 신호가 생긴다 (±6 은 래퍼 자르기 ±10 안이라 보인다).
    """
    d = env.action_manager.action[:, index] - env.action_manager.prev_action[:, index]
    return d.square() * (env.episode_length_buf > 1).float()


def arm_action_rate_l2(env: ManagerBasedRLEnv, n_arm: int = 7) -> torch.Tensor:
    """팔 행동 변화 제곱합 (v3). 래퍼 자르기를 끈 v3 에서는 잘리기 전 행동이 보여 ±10 밖으로 커진 평균도 벌점을 받는다.

    리셋 직후 첫 step 은 뺀다 (직전 행동이 0 으로 지워져 변화가 행동 크기 자체가 된다).
    """
    d = env.action_manager.action[:, :n_arm] - env.action_manager.prev_action[:, :n_arm]
    return torch.sum(d.square(), dim=1) * (env.episode_length_buf > 1).float()


def action_rate_l2_masked(env: ManagerBasedRLEnv) -> torch.Tensor:
    """행동 전체 (팔 + 그리퍼) 변화 제곱합, 리셋 직후 첫 step 은 뺀다 (v4, 래퍼 자르기를 꺼 잘리기 전 행동을 본다)."""
    d = env.action_manager.action - env.action_manager.prev_action
    return torch.sum(d.square(), dim=1) * (env.episode_length_buf > 1).float()


class arm_joint_acc_l2(ManagerTermBase):
    """관절 가속도 제곱합 [(rad/s²)²] (v6). 가속도는 정책 step 사이 관절 속도 차 / ``env.step_dt`` 다.

    리셋 뒤 첫 step 은 정지 (속도 0) 에서 잰다 (출발 점프에 대가). 물리 substep 차분인 Isaac Lab ``joint_acc`` 와 달리
    정책 주기로 재서, 평가 궤적 (50 Hz 관측) 으로 고른 무게와 같은 값이다. 무게 0 이면 매니저가 부르지 않아 직전 속도가 낡으므로
    curriculum 시작 무게는 0 이 아닌 작은 값으로 둔다.
    """

    def __init__(self, cfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._prev: torch.Tensor | None = None

    def reset(self, env_ids=None) -> None:
        if self._prev is not None:
            self._prev[slice(None) if env_ids is None else env_ids] = 0.0

    def __call__(self, env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
        qd = env.scene[asset_cfg.name].data.joint_vel.torch[:, asset_cfg.joint_ids]
        if self._prev is None:
            self._prev = torch.zeros_like(qd)
        acc = (qd - self._prev) / env.step_dt
        self._prev = qd.clone()
        return acc.square().sum(dim=1)


def object_lin_vel_in_frame(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """큐브 선속도를 팔 링크 프레임으로 [m/s], shape [N, 3] (critic 전용 정답 관측)."""
    quat = env.scene[robot_cfg.name].data.body_quat_w.torch[:, robot_cfg.body_ids[0]]
    v = env.scene[object_cfg.name].data.root_lin_vel_w.torch
    return (matrix_from_quat(quat).transpose(1, 2) @ v[:, :, None])[:, :, 0]


class ramp_penalties_after_lift(ManagerTermBase):
    """들기 보상 (로그와 같은 초당 값) 의 이동 평균이 ``lift_threshold`` 를 넘은 뒤 ``ramp_steps`` 동안 벌점 항 무게를
    ``start_weight`` 에서 ``end_weight`` 로 선형으로 바꾸는 curriculum.

    잡기를 아직 못 배운 seed 에는 벌점이 켜지지 않는다. OMY 는 고정 시점 (10000 step) 에 벌점을 −1e-1 로 올리자 배우던
    들기가 무너졌다 (cyclo_lab de14e23). 벌점이 없으면 entropy 보너스만 행동 std 를 키운다 (R3 첫 시도 std 2.0–5.7).
    """

    def __init__(self, cfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._lift_ema = 0.0
        self._start_step: int | None = None

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids,
        term_names: list[str],
        start_weight: float,
        end_weight: float,
        lift_threshold: float,
        ramp_steps: int,
        lift_term: str = "lifting_object",
        alpha: float = 0.02,
    ) -> dict[str, float]:
        # 리셋되는 env 의 에피소드 합 (무게·dt 곱한 값) / 에피소드 길이 = 로그의 Episode_Reward 값. 보상 합 초기화 전에 불린다
        lift = env.reward_manager._episode_sums[lift_term][env_ids]
        if lift.numel() > 0:
            self._lift_ema += alpha * (float(lift.mean()) / env.max_episode_length_s - self._lift_ema)
        if self._start_step is None and self._lift_ema >= lift_threshold:
            self._start_step = env.common_step_counter
        frac = 0.0 if self._start_step is None else min(1.0, (env.common_step_counter - self._start_step) / ramp_steps)
        weight = start_weight + frac * (end_weight - start_weight)
        for name in term_names:
            term_cfg = env.reward_manager.get_term_cfg(name)
            if term_cfg.weight != weight:
                term_cfg.weight = weight
                env.reward_manager.set_term_cfg(name, term_cfg)
        return {"weight": weight, "lift_ema": self._lift_ema}


def hand_frame_cube(hand_pos: torch.Tensor, hand_quat: torch.Tensor, cube_pos: torch.Tensor, cube_quat: torch.Tensor):
    """손 (panda_hand) 좌표의 큐브 중심 [N, 3] 과 큐브 회전 [N, 3, 3]."""
    R_t = matrix_from_quat(hand_quat).transpose(1, 2)
    return (R_t @ (cube_pos - hand_pos)[:, :, None])[:, :, 0], R_t @ matrix_from_quat(cube_quat)


def in_hand_upright_cos(R_rel: torch.Tensor) -> torch.Tensor:
    """손 좌표 큐브 회전 → 손 z 와 가장 곧은 큐브 축 사이 각의 cos (90° 대칭, 1 이면 곧음). 잠금 문턱은 이 cos 로 비교한다."""
    return R_rel[:, 2, :].abs().amax(dim=1)


def in_hand_tilt_deg(R_rel: torch.Tensor) -> torch.Tensor:
    """손 안 기울기 [deg]. 손 z 와 가장 곧은 큐브 축 사이 각 (장면 앱 basket.cube_tilt_yaw 와 같은 정의, 90° 대칭)."""
    return torch.rad2deg(torch.acos(in_hand_upright_cos(R_rel).clamp(max=1.0)))


def grasp_depth_cos(robot, hand_id: int, obj, tcp_offset: float) -> tuple[torch.Tensor, torch.Tensor]:
    """쥐기 깊이 [m] 와 손 안 곧음 cos. 깊이 = tcp_offset − 손 좌표 큐브 중심 z (큐브 중심이 손끝보다 손 쪽이면 양수, 평가 grip_depth 와 같은 정의)."""
    hp, R_rel = hand_frame_cube(robot.data.body_pos_w.torch[:, hand_id], robot.data.body_quat_w.torch[:, hand_id],
                                obj.data.root_pos_w.torch, obj.data.root_quat_w.torch)
    return tcp_offset - hp[:, 2], in_hand_upright_cos(R_rel)


class HysteresisBinaryJointPositionAction(BinaryJointPositionAction):
    """히스테리시스 이진 그리퍼 (v4b). 열린 상태면 행동 < −threshold 일 때만 닫고, 닫힌 상태면 행동 > +threshold 일 때만 연다.

    부호 규칙은 v4 처럼 행동이 ±0.8 로 작게 흔들려도 매 step 열고 닫는다 (J1 283 → 282). 리셋 때 열림이다.
    장면 앱 pick_policy 도 같은 규칙을 써야 한다.

    ``lock_lift_height`` 가 있으면 들린 뒤 잠금 (v6) 이다. 행동을 처리하기 전에 직전 명령이 닫힘이고 물체 중심 z (env 원점 기준) 가
    그보다 높으면 잠그고, 잠긴 env 는 리셋까지 닫힘이다 (장면 앱 넘겨받기처럼 든 뒤 다시 열지 않는다, 들기 전 다시 쥐기는 그대로).
    ``lock_min_depth``·``lock_max_tilt_deg`` 가 있으면 깊이 조건 잠금 (v7) 이다. 쥐기 깊이가 그 이상이고 손 안 기울기가 그 이하일 때만
    잠근다 (얕거나 비뚤게 집으면 잠그지 않아 다시 쥘 수 있다). 잠긴 step·그때 깊이·곧음 cos 는 ``lock_t``·``lock_depth``·``lock_cos`` 에
    남는다 (평가 진단, 리셋 때 −1·NaN).
    """

    cfg: HysteresisBinaryJointPositionActionCfg

    def __init__(self, cfg: HysteresisBinaryJointPositionActionCfg, env):
        super().__init__(cfg, env)
        self._closed = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._locked = torch.zeros_like(self._closed)
        self._hand_id = self._asset.find_bodies(cfg.hand_body)[0][0]
        self.lock_t = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)
        self.lock_depth = torch.full((self.num_envs,), float("nan"), device=self.device)
        self.lock_cos = torch.full_like(self.lock_depth, float("nan"))

    def process_actions(self, actions: torch.Tensor):
        self._raw_actions[:] = actions
        a = actions[:, 0]
        if self.cfg.lock_lift_height is not None:
            obj = self._env.scene[self.cfg.object_name]
            z = obj.data.root_pos_w.torch[:, 2] - self._env.scene.env_origins[:, 2]
            new = self._closed & (z > self.cfg.lock_lift_height) & ~self._locked
            depth, cos = grasp_depth_cos(self._asset, self._hand_id, obj, self.cfg.tcp_offset)
            if self.cfg.lock_min_depth is not None:
                new &= depth >= self.cfg.lock_min_depth
            if self.cfg.lock_max_tilt_deg is not None:
                new &= cos >= math.cos(math.radians(self.cfg.lock_max_tilt_deg))
            self.lock_t[:] = torch.where(new, self._env.episode_length_buf, self.lock_t)
            self.lock_depth[:] = torch.where(new, depth, self.lock_depth)
            self.lock_cos[:] = torch.where(new, cos, self.lock_cos)
            self._locked |= new
        open_th = self.cfg.threshold if self.cfg.open_threshold is None else self.cfg.open_threshold
        self._closed = (a < -self.cfg.threshold) | (self._closed & ~(a > open_th)) | self._locked
        self._processed_actions = torch.where(self._closed[:, None], self._close_command, self._open_command)
        if self.cfg.clip is not None:
            self._processed_actions = torch.clamp(self._processed_actions, min=self._clip[:, :, 0], max=self._clip[:, :, 1])

    def reset(self, env_ids=None) -> None:
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self._closed[ids] = False
        self._locked[ids] = False
        self.lock_t[ids] = -1
        self.lock_depth[ids] = float("nan")
        self.lock_cos[ids] = float("nan")


@configclass
class HysteresisBinaryJointPositionActionCfg(BinaryJointPositionActionCfg):
    class_type: type = HysteresisBinaryJointPositionAction
    threshold: float = 1.0
    """[행동] 반대쪽으로 바꾸려면 넘어야 하는 크기."""
    open_threshold: float | None = None
    """[행동] 닫힌 상태에서 열려면 넘어야 하는 크기 (None 이면 threshold). 아주 크게 두면 래치 (에피소드 안에서 다시 안 엶, 진단용)."""
    lock_lift_height: float | None = None
    """[m] 들린 뒤 잠금 높이 (물체 중심 z, env 원점 기준). None 이면 잠그지 않는다 (v4b–v5)."""
    lock_min_depth: float | None = None
    """[m] 깊이 조건 잠금의 최소 쥐기 깊이 (``grasp_depth_cos``). None 이면 깊이를 보지 않는다 (v6·v6r)."""
    lock_max_tilt_deg: float | None = None
    """[deg] 깊이 조건 잠금의 최대 손 안 기울기 (cos 로 비교). None 이면 기울기를 보지 않는다 (v6·v6r)."""
    object_name: str = "object"
    """잠금이 보는 물체 이름 (장면 entity)."""
    hand_body: str = "panda_hand"
    """쥐기 깊이·기울기를 재는 손 링크 이름."""
    tcp_offset: float = 0.1034
    """[m] 손 링크 → 손끝 TCP (env_cfg ee_frame offset 과 같은 값)."""


def stop_speed(dist: torch.Tensor, a: float, dt: float) -> torch.Tensor:
    """거리 dist [rad] 에 정확히 서는 이번 step 최대 속도 [rad/s] (이산 감속 곡선). 이번 step 에 그 속도로 가고 다음부터 step 마다
    a [rad/s] 씩 줄이면 dist 를 다 가서 v = 0 이 된다. n 은 꽉 채운 감속 step 수, 나머지는 첫 step 에 싣는다."""
    n = torch.floor((torch.sqrt(1.0 + 8.0 * dist / (a * dt)) - 1.0) / 2.0)
    return a * n + ((dist - a * dt * n * (n + 1.0) / 2.0) / (dt * (n + 1.0))).clamp(0.0, a)


def accel_limited_step(p: torch.Tensor, v: torch.Tensor, q_cmd: torch.Tensor, acc_limit: float, v_lim: torch.Tensor,
                       q_lo: torch.Tensor, q_hi: torch.Tensor, dt: float) -> tuple[torch.Tensor, torch.Tensor]:
    """가속 한계 목표 한 step (v7, 학습·장면 앱 같은 식). 내부 목표 p [rad] 와 목표 속도 v [rad/s] 를 명령 q_cmd 쪽으로 옮긴다.

    속도는 step 마다 a = acc_limit·dt 까지만 바뀌고, 관절 한계로 자른 명령 g 에 v = 0 으로 정확히 서는 최대 속도 (이산 감속 곡선,
    이번 step 에 v 로 가고 다음부터 a 씩 줄이며 가는 거리 = |g − p|) 와 속도 한계 v_lim 을 넘지 않는다. 그래서 멈춘 상태에서 출발하면
    g 를 지나치지 않고 (g, 0) 이 고정점이다. g 가 관절 한계 안이라 명령이 한계 밖에 오래 있어도 p 가 쌓이지 않는다 (windup 없음).
    acc_limit 이 inf 면 속도 한계·관절 한계만 건다 (진단).
    """
    g = torch.minimum(torch.maximum(q_cmd, q_lo), q_hi)
    e = g - p
    if math.isinf(acc_limit):
        v = torch.minimum(torch.maximum(e / dt, -v_lim), v_lim)
        return p + v * dt, v
    a = acc_limit * dt
    v = v + (torch.sign(e) * torch.minimum(stop_speed(e.abs(), a, dt), v_lim) - v).clamp(-a, a)
    return p + v * dt, v


class AccelLimitedJointPositionAction(JointPositionAction):
    """가속 한계 관절 위치 목표 (v7 팔). 행동 → 목표 (scale·offset·자르기) 는 :class:`JointPositionAction` 그대로이고,
    그 목표를 바로 보내지 않고 :func:`accel_limited_step` 으로 옮긴 내부 목표 :attr:`p` 를 보낸다.

    출발 점프 (첫 step 에 관절이 속도 한계에 닿음) 를 물리적으로 막는다. 최고 속도는 관절 속도 한계 그대로다.
    리셋된 env 는 다음 :meth:`process_actions` 에서 내부 목표 = 그때 관절 위치, 목표 속도 = 0 으로 다시 시작한다.
    """

    cfg: AccelLimitedJointPositionActionCfg

    def __init__(self, cfg: AccelLimitedJointPositionActionCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.dt = env.step_dt
        lim = self._asset.data.soft_joint_pos_limits.torch[:, self._joint_ids]
        self.q_lo, self.q_hi = lim[..., 0].clone(), lim[..., 1].clone()
        self.v_lim = self._asset.data.joint_vel_limits.torch[:, self._joint_ids].clone()
        self.p = torch.zeros_like(self._raw_actions)
        self.v = torch.zeros_like(self._raw_actions)
        self._fresh = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)

    def process_actions(self, actions: torch.Tensor):
        super().process_actions(actions)
        fresh = self._fresh[:, None]
        self.p[:] = torch.where(fresh, self._asset.data.joint_pos.torch[:, self._joint_ids], self.p)
        self.v[:] = torch.where(fresh, 0.0, self.v)
        self._fresh[:] = False
        p, v = accel_limited_step(self.p, self.v, self._processed_actions, self.cfg.acc_limit, self.v_lim, self.q_lo, self.q_hi, self.dt)
        self.p[:] = p
        self.v[:] = v
        self._processed_actions = p

    def reset(self, env_ids=None):
        super().reset(env_ids)
        self._fresh[slice(None) if env_ids is None else env_ids] = True


@configclass
class AccelLimitedJointPositionActionCfg(JointPositionActionCfg):
    class_type: type = AccelLimitedJointPositionAction
    acc_limit: float = MISSING
    """[rad/s²] 관절 목표 가속·감속 한계 (팔 관절 모두 같음). inf 면 속도 한계·관절 한계만 건다 (진단)."""


def accel_limited_arm_cfg(arm_cfg: JointPositionActionCfg, acc_limit: float) -> AccelLimitedJointPositionActionCfg:
    """팔 행동 설정을 같은 관절·scale·offset·자르기의 가속 한계 설정으로 바꾼다 (eval 덮어쓰기와 v7 과제가 같이 쓴다)."""
    if isinstance(arm_cfg, AccelLimitedJointPositionActionCfg):
        return arm_cfg.replace(acc_limit=acc_limit)
    kw = {f.name: getattr(arm_cfg, f.name) for f in fields(arm_cfg) if f.name != "class_type"}
    return AccelLimitedJointPositionActionCfg(**kw, acc_limit=acc_limit)
