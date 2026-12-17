# 마스트 카메라 영상에서 AprilTag 를 검출해 정책이 받는 물체 위치·yaw (기준 링크) 를 만드는 관측 항. R2 실제 검출 검증용이고 검출은 CPU 다
from __future__ import annotations

import math
import os
import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

import cv2
import numpy as np
import torch

from isaaclab.managers import ManagerTermBase, ObservationTermCfg, SceneEntityCfg
from isaaclab.utils.math import euler_xyz_from_quat, matrix_from_quat, quat_inv, quat_mul, subtract_frame_transforms

from franka_mm.perception_core import marker_detect as md

from .perception import _frame_pose

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


_WORLD_TO_ROS = torch.tensor([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
"""world 규약 (앞 +x, 위 +z) 카메라 축에서 ROS 광학 축 (x 오른쪽, y 아래, z 앞) 으로. 열이 광학 x, y, z 다."""

_POOL: ThreadPoolExecutor | None = None
_LOCAL = threading.local()


def _detect(gray: np.ndarray, K: np.ndarray, tag_size: float, up_cam: np.ndarray):
    # ArucoDetector 는 스레드끼리 나눠 쓰지 않는다. OpenCV 가 GIL 을 풀어 스레드 병렬이 된다 (1920×1200 한 장 28 ms → 16 스레드 장당 5 ms)
    det = getattr(_LOCAL, "det", None)
    if det is None:
        det = _LOCAL.det = md.make_detector()
    return md.detect(gray, K, tag_size, det, 0, up_cam)


def _pool() -> ThreadPoolExecutor:
    """검출 스레드 풀. 항 인스턴스가 조건마다 새로 생겨도 풀은 프로세스에 하나다."""
    global _POOL
    if _POOL is None:
        _POOL = ThreadPoolExecutor(max_workers=min(16, os.cpu_count() or 1))
    return _POOL


class object_position_rendered(ManagerTermBase):
    """카메라 ``camera_name`` 의 RGB 에서 태그 0 번을 찾아 낸 기준 프레임의 물체 위치 [m] (+ yaw 면 (sin 4ψ, cos 4ψ)).

    물체 중심 = 태그 중심 − ``tag_offset`` × 태그 법선. 검출이 없으면 마지막 값을 유지한다. 들린 동안 (정착 뒤 z > ``lift_z``)
    은 손이 윗면을 가려 측정을 받지 않고 (검출도 하지 않는다), ``post_grasp="gt"`` 면 정답 (손 FK 넘김), ``"hold"`` 면 멈춘 값을 낸다.
    ``camera_mount`` = (몸체 이름, 위치, world 규약 쿼터니언 XYZW) 를 주면 카메라 자세를 그 몸체에서 계산한다.
    ``camera_name`` 이 이름 튜플이면 ``camera_mount`` 도 카메라마다 하나씩 준다. 여러 카메라가 검출하면 태그까지 가장 가까운
    카메라 값을 쓴다 (깊이 오차가 거리 제곱에 비례).
    리셋 직후 영상은 리셋 전 장면이라 쓰지 않는다. 정착 창 안에서 아직 한 번도 못 봤으면 정답을 넣어 둔다
    (실제 로봇은 첫 검출 전까지 팔을 움직이지 않는다는 이상화). 그 env 는 :attr:`seen_at_settle` 로 따로 센다.
    """

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        n, dev = env.num_envs, env.device
        self._mount_ids: dict[str, int] = {}
        self._held = torch.zeros(n, 3, device=dev)
        self._held_yaw = torch.zeros(n, device=dev)
        self._k = torch.zeros(n, dtype=torch.long, device=dev)
        self._seen = torch.zeros(n, dtype=torch.bool, device=dev)
        self.valid = torch.zeros(n, dtype=torch.bool, device=dev)
        """이번 호출에서 측정을 받았는지 (검출됐고 들리지 않음)."""
        self.seen_at_settle = torch.zeros(n, dtype=torch.bool, device=dev)
        """정착 창이 끝날 때까지 한 번이라도 검출했는지."""
        self.det_sq = torch.zeros(n, 3, device=dev)
        self.det_n = torch.zeros(n, device=dev)
        """정착 뒤 집기 전 검출의 위치 오차 제곱합 (기준 프레임 축별) 과 개수. 검출 오차 통계용."""
        self.los_sq = torch.zeros(n, 2, device=dev)
        """같은 검출의 시선 방향·시선 수직 오차 제곱합."""
        self.last_meas_w = torch.full((n, 3), float("nan"), device=dev)
        """이번 호출의 검출 물체 중심 [m, 월드]. 검출이 없거나 들려서 검출하지 않았으면 nan (점검용)."""

    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self._k[ids] = 0
        self._seen[ids] = False

    def _camera_pose(self, robot, cam, mount: tuple | None) -> tuple[torch.Tensor, torch.Tensor]:
        """카메라 위치 (N, 3) 와 ROS 광학 축 회전 (N, 3, 3) [월드]."""
        if mount is None:
            pos_c, quat_c = cam.data.pos_w, cam.data.quat_w_ros
            pos_c = pos_c.torch if hasattr(pos_c, "torch") else pos_c
            return pos_c, matrix_from_quat(quat_c.torch if hasattr(quat_c, "torch") else quat_c)
        # 카메라 자세 = 장착 몸체 자세 ∘ 장착 오프셋 (world 규약 → ROS 광학 축). 가상 관절로 옮긴 차체에서는 센서가 보고하는 자세가
        # 갱신되지 않아 (Isaac Lab 3.0, 2026-10-24 확인) 몸체 자세로 직접 계산한다. 실제 로봇도 base_link + 장착 보정값으로 구한다
        body, mpos, mquat = mount
        if body not in self._mount_ids:
            self._mount_ids[body] = robot.find_bodies(body)[0][0]
        bid, dev = self._mount_ids[body], self.device
        bp, bR = robot.data.body_pos_w.torch[:, bid], matrix_from_quat(robot.data.body_quat_w.torch[:, bid])
        mR = matrix_from_quat(torch.tensor([mquat], device=dev))[0] @ _WORLD_TO_ROS.to(dev)
        return bp + (bR @ torch.tensor(mpos, device=dev)[:, None])[:, :, 0], bR @ mR

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        camera_name: str | tuple[str, ...] = "mast_cam",
        tag_size: float = 0.0384,
        tag_offset: float = 0.024,
        post_grasp: str = "gt",
        settle_steps: int = 10,
        lift_z: float = 0.04,
        yaw: bool = True,
        camera_mount: tuple | None = None,
        robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ) -> torch.Tensor:
        robot, obj = env.scene[robot_cfg.name], env.scene[object_cfg.name]
        names, mounts = ((camera_name,), (camera_mount,)) if isinstance(camera_name, str) else (camera_name, camera_mount or (None,) * len(camera_name))
        n, dev = self.num_envs, self.device
        f_pos, f_quat = _frame_pose(robot, robot_cfg)
        p, _ = subtract_frame_transforms(f_pos, f_quat, obj.data.root_pos_w.torch)
        psi = euler_xyz_from_quat(quat_mul(quat_inv(f_quat), obj.data.root_quat_w.torch))[2]
        settled = self._k >= settle_steps
        lifted = settled & (p[:, 2] > lift_z)
        todo = np.nonzero(((self._k > 0) & ~lifted).cpu().numpy())[0]  # 리셋 직후 영상은 리셋 전 장면이고, 들린 동안은 측정을 받지 않는다
        meas_w = np.full((n, 3), np.nan)
        yaw_w = np.full(n, np.nan)
        best = np.full(n, np.inf)
        cam_w = None
        for name, mount in zip(names, mounts):
            cam = env.scene[name]
            rgb = cam.data.output["rgb"]
            rgb = (rgb.torch if hasattr(rgb, "torch") else rgb)[..., :3].to(torch.uint8).cpu().numpy()
            K = cam.data.intrinsic_matrices
            K = (K.torch if hasattr(K, "torch") else K).cpu().numpy()
            pos_c, R_wc = self._camera_pose(robot, cam, mount)
            pos_np, R_np = pos_c.cpu().numpy(), R_wc.cpu().numpy()
            cam_w = pos_np.copy() if cam_w is None else cam_w
            outs = _pool().map(
                lambda i: _detect(cv2.cvtColor(rgb[i], cv2.COLOR_RGB2GRAY), K[i], tag_size, R_np[i].T @ np.array([0.0, 0.0, 1.0])), todo)
            for i, out in zip(todo, outs):
                if out is None or np.linalg.norm(out[1]) >= best[i]:
                    continue
                R_ct, t_ct, _ = out
                best[i] = np.linalg.norm(t_ct)
                z_w, x_w = R_np[i] @ R_ct[:, 2], R_np[i] @ R_ct[:, 0]
                meas_w[i] = pos_np[i] + R_np[i] @ t_ct - tag_offset * z_w
                yaw_w[i] = math.atan2(x_w[1], x_w[0])
                cam_w[i] = pos_np[i]
        det = torch.from_numpy(~np.isnan(yaw_w)).to(dev)
        self.last_meas_w.copy_(torch.from_numpy(meas_w).float().to(dev))
        meas, _ = subtract_frame_transforms(f_pos, f_quat, torch.from_numpy(np.nan_to_num(meas_w)).float().to(dev))
        yaw_f = euler_xyz_from_quat(f_quat)[2]
        meas_yaw = torch.from_numpy(np.nan_to_num(yaw_w)).float().to(dev) - yaw_f
        valid = det & ~lifted
        # 검출 오차 통계 (정착 뒤 집기 전). 시선 방향은 검출한 카메라 → 태그
        use = valid & settled
        e = torch.where(use[:, None], meas - p, torch.zeros_like(p))
        self.det_sq += e**2
        self.det_n += use.float()
        los_w = obj.data.root_pos_w.torch + torch.tensor([0.0, 0.0, tag_offset], device=dev) - torch.from_numpy(cam_w).float().to(dev)
        los = subtract_frame_transforms(f_pos, f_quat, los_w + f_pos)[0]  # 방향만 기준 프레임으로
        los = los / los.norm(dim=1, keepdim=True)
        along = (e * los).sum(1)
        self.los_sq += torch.stack([along**2, (e**2).sum(1) - along**2], 1)
        init = ~self._seen & ~valid & ~settled
        self._held.copy_(torch.where(valid[:, None], meas, torch.where(init[:, None], p, self._held)))
        self._held_yaw.copy_(torch.where(valid, meas_yaw, torch.where(init, psi, self._held_yaw)))
        self._seen |= valid
        self.seen_at_settle.copy_(torch.where(self._k == settle_steps - 1, self._seen, self.seen_at_settle))
        self.valid.copy_(valid)
        self._k += 1
        handover = lifted if post_grasp == "gt" else torch.zeros_like(lifted)
        pos = torch.where(handover[:, None], p, self._held)
        if not yaw:
            return pos
        out_yaw = torch.where(handover, psi, self._held_yaw)
        return torch.cat([pos, torch.sin(4 * out_yaw)[:, None], torch.cos(4 * out_yaw)[:, None]], 1)
