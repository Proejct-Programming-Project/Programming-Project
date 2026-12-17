# 정책이 받는 물체 위치 (로봇 root 또는 팔 링크 기준, 선택으로 마커 yaw) 를 출처별로 만드는 관측 항. 정답 (gt) 과 인식 오차 모형 (model)
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, ObservationTermCfg, SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import euler_xyz_from_quat, quat_inv, quat_mul, subtract_frame_transforms

if TYPE_CHECKING:
    from isaaclab.assets import Articulation, RigidObject
    from isaaclab.envs import ManagerBasedRLEnv

SOURCES = ("gt", "model")
"""물체 위치 출처. ``"gt"`` 는 시뮬 정답, ``"model"`` 은 정답에 :class:`PerceptionErrorCfg` 의 오차를 넣은 인식 모형이다."""
POST_GRASP = ("model", "gt", "hold", "mix")
"""들린 동안의 처리. ``"model"`` 은 오차 모형 그대로, ``"gt"`` 는 정답 (손 FK 로 넘기는 것의 이상화), ``"hold"`` 는 멈춤,
``"mix"`` 는 에피소드마다 ``hold_prob`` 확률로 멈춤, 나머지는 정답이다."""
_SEED_OFFSET = 7919
"""전용 난수 생성기 seed. 에피소드용 2·seed + 7919 는 홀수, step 용 2·seed + 7920 은 짝수라 seed 가 달라도 수열이 겹치지 않는다."""
_NZ, _NW = 13, 7
"""에피소드 표준정규 수 (치우침 3, 꼭짓점 고정 3, 외부 회전 3, 외부 이동 3, yaw 꼭짓점 고정 1) 와 step 표준정규 수
(흔들림 3, 꼭짓점 흔들림 3, yaw 꼭짓점 흔들림 1). 크기와 상관없이 늘 이만큼 뽑아 조건끼리 같은 난수를 쓴다."""


@configclass
class PerceptionErrorCfg:
    """``source="model"`` 의 인식 오차. 모든 크기가 0 이면 정답과 비트 단위로 같다. 위치는 모두 기준 프레임 (로봇 root 또는 팔 링크) 기준이다."""

    jitter_std: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """매 측정 독립 흔들림의 축별 표준편차 [m]."""
    bias_std: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """에피소드 고정 치우침의 축별 표준편차 [m]. 리셋 때 다시 뽑는다."""
    px_fix: float = 0.0
    """마커 꼭짓점의 자세별 고정 오차 [px]. 방향은 리셋 때 뽑고, 크기는 매 측정의 카메라-마커 기하를 따른다."""
    px_jit: float = 0.0
    """마커 꼭짓점의 매 측정 흔들림 [px]."""
    extr_trans_std: float = 0.0
    """카메라 외부 보정의 이동 오차, 축별 [m]. 에피소드 고정이다."""
    extr_rot_std: float = 0.0
    """카메라 외부 보정의 회전 오차, 축별 [rad]. 에피소드 고정이고 카메라 광학 중심을 기준으로 돈다."""
    extr_rot_fixed: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """로봇 한 대의 고정 장착 회전 오차 [rad, 기준 프레임 축]. 모든 env·에피소드에 같고 카메라 광학 중심을 기준으로 돈다."""
    extr_trans_fixed: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """로봇 한 대의 고정 장착 이동 오차 [m]. 모든 env·에피소드에 같다."""
    scale_range: tuple[float, float] = (1.0, 1.0)
    """에피소드마다 무작위 오차 (치우침, 흔들림, 꼭짓점, 외부 보정) 에 곱하는 배율의 균등 범위. 고정 장착 오차에는 곱하지 않는다."""
    drop_prob: float = 0.0
    """정착 뒤 측정마다 놓칠 확률. 놓치면 마지막으로 받은 값을 유지한다. 1 이면 정착 창의 마지막 값에 고정된다 (지도 좌표 출처)."""
    post_grasp: str = "model"
    """들린 동안 (정착 뒤 물체 z > ``lift_z``) 의 처리. :data:`POST_GRASP` 중 하나다."""
    hold_prob: float = 0.5
    """``post_grasp="mix"`` 일 때 에피소드가 멈춤으로 정해질 확률."""
    settle_steps: int = 10
    """리셋 뒤 이 호출 수 동안은 늘 측정을 받고 들림 판정을 하지 않는다 [step]. 공중 생성 낙하와 첫 검출을 덮는다."""
    lift_z: float = 0.04
    """이보다 높으면 들린 것으로 본다 [m, 기준 프레임 z]. contrib ``object_is_lifted`` 의 minimal_height 와 같다."""
    cam_pos: tuple[float, float, float] = (-0.10, 0.30, 0.50)
    """마스트 카메라 광학 중심 [m, 기준 프레임]. 팔 base 왼쪽 옆이다 (뒤 가운데는 팔이 시선을 가린다)."""
    focal_px: float = 640.0
    """카메라 초점거리 [px] (D455 RGB 1280 폭, 수평 화각 90°)."""
    tag_size: float = 0.0384
    """태그 검은 사각 한 변 [m] (한 변 0.048 m 윗면을 흰 여백까지 10칸으로 채운다)."""
    tag_offset: float = 0.024
    """물체 중심에서 윗면 마커 중심까지 [m, 기준 프레임 +z] (큐브가 서 있다고 본다)."""


def marker_sigmas(
    tag_b: torch.Tensor, cam_b: torch.Tensor, err: PerceptionErrorCfg
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """마커 꼭짓점 1 px 오차가 만드는 위치 오차의 크기를 카메라-마커 기하로 구한다.

    Args:
        tag_b: 마커 중심 [m], shape [N, 3].
        cam_b: 카메라 광학 중심 [m], shape [3].
        err: 초점거리와 태그 크기를 읽는다.

    Returns:
        카메라→마커 벡터 [m] [N, 3], 단위 시선 [N, 3], 시선 방향 크기 d²/(f s) [m/px] [N, 1],
        시선에 수직인 축당 크기 d/(2f) [m/px] [N, 1]. 1 px 당 yaw 오차는 시선 방향 크기 / d 다 (d/(f s) [rad/px]).
    """
    v = tag_b - cam_b
    d = v.norm(dim=1, keepdim=True)
    return v, v / d, d * d / (err.focal_px * err.tag_size), 0.5 * d / err.focal_px


def _check(err: PerceptionErrorCfg | None) -> None:
    if not isinstance(err, PerceptionErrorCfg):
        raise ValueError(f"source='model' needs a PerceptionErrorCfg, got {type(err).__name__}.")
    stds = (*err.jitter_std, *err.bias_std, err.px_fix, err.px_jit, err.extr_trans_std, err.extr_rot_std)
    lo, hi = err.scale_range
    if (
        len(err.jitter_std) != 3
        or len(err.bias_std) != 3
        or len(err.extr_rot_fixed) != 3
        or len(err.extr_trans_fixed) != 3
        or min(stds) < 0.0
        or not 0.0 <= lo <= hi
        or not 0.0 <= err.drop_prob <= 1.0
        or not 0.0 <= err.hold_prob <= 1.0
        or err.post_grasp not in POST_GRASP
        or err.settle_steps < 1
    ):
        raise ValueError(f"Invalid PerceptionErrorCfg: {err}")


def _frame_pose(robot, robot_cfg: SceneEntityCfg) -> tuple[torch.Tensor, torch.Tensor]:
    # robot_cfg 에 몸체 하나 (예 panda_link0) 가 지정돼 있으면 그 몸체, 아니면 articulation root 가 기준 프레임이다
    if isinstance(robot_cfg.body_ids, slice):
        return robot.data.root_pos_w.torch, robot.data.root_quat_w.torch
    b = robot_cfg.body_ids[0]
    return robot.data.body_pos_w.torch[:, b], robot.data.body_quat_w.torch[:, b]


class object_position_perceived(ManagerTermBase):
    """인식 출처가 알려 주는 기준 프레임의 물체 위치 [m], shape [N, 3]. ``yaw=True`` 면 마커 yaw 를 더해 [N, 5] 다.

    ``source="gt"`` 이고 기준이 root 면 contrib ``object_position_in_robot_root_frame`` 과 같은 값이고 상태가 없다.
    ``source="model"`` 은 ``error`` 의 오차 구조를 넣는다. yaw 는 큐브의 90° 대칭에 맞춰 (sin 4ψ, cos 4ψ) 로 낸다.
    파라미터는 생성 때 읽으므로, 조건을 바꾸려면 항을 새로 만든다.
    """

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        source, err = cfg.params.get("source", "gt"), cfg.params.get("error")
        if source not in SOURCES:
            raise ValueError(f"Unknown object position source '{source}'. Expected one of {SOURCES}.")
        self._model = source == "model"
        if not self._model:
            if err is not None:
                raise ValueError("'error' is only used with source='model'.")
            return
        _check(err)
        # 상태가 env step 마다 한 번만 진행되도록, 같은 step 에 관측을 다시 계산하는 두 경로를 막는다
        if env.cfg.compute_final_obs or len(env.recorder_manager.active_terms) > 0:
            raise ValueError("source='model' does not support compute_final_obs or recorder terms.")
        if env.cfg.seed is None:
            raise ValueError("source='model' needs env.cfg.seed for reproducible error draws.")
        n, dev = env.num_envs, env.device
        self._err = err
        self._jit = torch.tensor(err.jitter_std, device=dev)
        self._bias = torch.tensor(err.bias_std, device=dev)
        self._cam = torch.tensor(err.cam_pos, device=dev)
        self._up = torch.tensor((0.0, 0.0, err.tag_offset), device=dev)
        self._rot_fixed = torch.tensor(err.extr_rot_fixed, device=dev)
        self._trans_fixed = torch.tensor(err.extr_trans_fixed, device=dev)
        # 전역 RNG 를 쓰지 않아 env.reset(seed) 의 생성 위치·목표가 오차 조건과 상관없이 같다
        seed = 2 * int(env.cfg.seed) + _SEED_OFFSET
        self._g_ep = torch.Generator(device=dev).manual_seed(seed)
        self._g_step = torch.Generator(device=dev).manual_seed(seed + 1)
        # 상태는 여기서 한 번 만들고 제자리로만 고친다 (inference_mode 안에서 새로 만들면 밖에서 고칠 수 없다)
        self._z = torch.zeros(n, _NZ, device=dev)  # 에피소드 표준정규
        self._scale = torch.ones(n, device=dev)  # 에피소드 오차 배율
        self._hold = torch.zeros(n, dtype=torch.bool, device=dev)  # mix 에서 이 에피소드가 멈춤인지
        self._held = torch.zeros(n, 3, device=dev)  # 마지막으로 받은 위치 측정 [m]
        self._held_yaw = torch.zeros(n, device=dev)  # 마지막으로 받은 yaw 측정 [rad]
        self._k = torch.zeros(n, dtype=torch.long, device=dev)  # 리셋 뒤 호출 수
        self.valid = torch.ones(n, dtype=torch.bool, device=dev)
        """이번 호출에서 측정을 받았는지, shape [N]. 평가 기록용이다."""

    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> None:
        if not self._model:
            return
        # 관리자는 리셋 이벤트 뒤, 목표와 episode_length_buf 를 고치기 전에 부른다. 그래서 env 상태는 읽지 않는다
        ids = slice(None) if env_ids is None else env_ids
        k = self.num_envs if env_ids is None else len(env_ids)
        self._z[ids] = torch.randn(k, _NZ, generator=self._g_ep, device=self.device)
        u = torch.rand(k, 2, generator=self._g_ep, device=self.device)
        lo, hi = self._err.scale_range
        self._scale[ids] = lo + (hi - lo) * u[:, 0]
        self._hold[ids] = u[:, 1] < self._err.hold_prob
        self._k[ids] = 0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        source: str = "gt",
        error: PerceptionErrorCfg | None = None,
        yaw: bool = False,
        robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ) -> torch.Tensor:
        robot: Articulation = env.scene[robot_cfg.name]
        obj: RigidObject = env.scene[object_cfg.name]
        f_pos, f_quat = _frame_pose(robot, robot_cfg)
        p, _ = subtract_frame_transforms(f_pos, f_quat, obj.data.root_pos_w.torch[:, :3])
        psi = euler_xyz_from_quat(quat_mul(quat_inv(f_quat), obj.data.root_quat_w.torch))[2] if yaw else None
        if not self._model:
            return torch.cat([p, torch.sin(4 * psi)[:, None], torch.cos(4 * psi)[:, None]], 1) if yaw else p
        e, z, s = self._err, self._z, self._scale[:, None]
        w = torch.randn(self.num_envs, _NW, generator=self._g_step, device=self.device)
        u = torch.rand(self.num_envs, generator=self._g_step, device=self.device)  # 놓침
        rand = self._bias * z[:, 0:3] + self._jit * w[:, 0:3]
        v, los, s_par, s_perp = marker_sigmas(p + self._up, self._cam, e)
        for px, zeta in ((e.px_fix, z[:, 3:6]), (e.px_jit, w[:, 3:6])):
            # 등방 표본을 시선 방향은 s_par, 수직은 s_perp 로 늘린다
            rand = rand + px * (s_perp * zeta + (s_par - s_perp) * (los * zeta).sum(dim=1, keepdim=True) * los)
        rand = rand + e.extr_rot_std * torch.linalg.cross(z[:, 6:9], v) + e.extr_trans_std * z[:, 9:12]
        meas = p + s * rand + torch.linalg.cross(self._rot_fixed.expand_as(v), v) + self._trans_fixed
        settled = self._k >= e.settle_steps
        lifted = settled & (p[:, 2] > e.lift_z)
        hold_now = {"model": None, "gt": False, "hold": True, "mix": self._hold}[e.post_grasp]
        valid = ~settled | (u >= e.drop_prob)
        if hold_now is not None:
            valid &= ~lifted  # 들린 동안은 윗면 마커가 손에 가려 측정이 없다
        handover = lifted & ~torch.as_tensor(hold_now, device=self.device) if hold_now is not None else None
        self.valid.copy_(valid)
        self._held.copy_(torch.where(valid[:, None], meas, self._held))
        if yaw:
            # 마커 yaw 오차 = 꼭짓점 오차 × d/(f s) + 외부 보정의 z 축 회전
            g = s_par[:, 0] / v.norm(dim=1)
            dyaw = s[:, 0] * ((e.px_fix * z[:, 12] + e.px_jit * w[:, 6]) * g + e.extr_rot_std * z[:, 8]) + self._rot_fixed[2]
            self._held_yaw.copy_(torch.where(valid, psi + dyaw, self._held_yaw))
        self._k += 1
        pos = torch.where(handover[:, None], p, self._held) if handover is not None else self._held.clone()
        if not yaw:
            return pos
        out_yaw = torch.where(handover, psi, self._held_yaw) if handover is not None else self._held_yaw
        return torch.cat([pos, torch.sin(4 * out_yaw)[:, None], torch.cos(4 * out_yaw)[:, None]], 1)
