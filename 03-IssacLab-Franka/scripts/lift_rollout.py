# 들기 평가의 rollout, CSV, 요약 줄, 관측 항 바꾸기를 모은 모듈. Kit 없이 가져올 수 있어 CPU 시험이 가짜 env 로 확인한다
import csv
import math

import torch

from isaaclab.utils.math import combine_frame_transforms
from isaaclab_tasks.contrib.lift.mdp.observations import object_position_in_robot_root_frame

from franka_mm.mdp import PerceptionErrorCfg, object_position_perceived

# 판정 규칙 (2026-10-23 context-notes 에 고정). 성공은 contrib 보상의 success_threshold 정의와 같다.
# 에피소드 안에서 한 번이라도 물체가 들린 채 (월드 z > LIFT_Z) 목표와 GOAL_TOL 안에 들어오면 성공이다
LIFT_Z, GOAL_TOL = 0.04, 0.05  # [m]
SETTLE = 25  # 공중에서 생성돼 떨어지는 동안은 'lifted' 집계에서 뺀다 (step)
BASE_COLS = ["env", "spawn_x", "spawn_y", "goal_x", "goal_y", "goal_z", "success", "lifted", "ended_early", "min_ee_cube_dist"]
EXTRA_COLS = ["err_max", "err_snap", "err_snap_x", "err_snap_y", "err_snap_z", "err_pre_rms", "err_post_rms", "stale_pre_frac", "lift_t"]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    # 이항 비율의 95% Wilson 구간
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def policy_obs_cols(uw) -> slice:
    """정책 관측 벡터에서 물체 위치 항이 차지하는 열."""
    names = uw.observation_manager.active_terms["policy"]
    dims = [d[-1] for d in uw.observation_manager.group_obs_term_dim["policy"]]
    k = names.index("object_position")
    return slice(sum(dims[:k]), sum(dims[: k + 1]))


def rollout(env, policy, term=None) -> dict:
    """막 리셋된 env 를 env 마다 첫 에피소드만, 시간 초과 리셋 전까지 (T−1 step) 돌려 env 별 결과를 준다.

    ``term`` 이 오차 모형이면 그 정착 창·들림 높이로 집기 전·후를 나누고, 새 측정을 못 받은 step 을 센다.
    """
    uw = env.unwrapped
    dev, n = uw.device, uw.num_envs
    robot, cube, ee_frame = uw.scene["robot"], uw.scene["object"], uw.scene["ee_frame"]
    org = uw.scene.env_origins
    cols = policy_obs_cols(uw)
    err_cfg = (term.cfg.params.get("error") if term is not None else None) or PerceptionErrorCfg()
    valid = getattr(term, "valid", None)
    nan = torch.full((n,), float("nan"), device=dev)
    alive = torch.ones(n, dtype=torch.bool, device=dev)  # 첫 에피소드가 아직 안 끝난 env
    success = torch.zeros(n, dtype=torch.bool, device=dev)
    lifted = torch.zeros_like(success)
    min_d = torch.full((n,), 9.9, device=dev)
    err_max = torch.zeros(n, device=dev)
    snap, snap_xyz = nan.clone(), torch.full((n, 3), float("nan"), device=dev)
    pre_sq, pre_n, post_sq, post_n, stale = (torch.zeros(n, device=dev) for _ in range(5))
    lift_t = torch.full((n,), -1, dtype=torch.long, device=dev)
    err_max_all, err_sq_all, err_cnt = 0.0, 0.0, 0
    spawn = goal_b = None
    obs = env.get_observations()
    with torch.inference_mode():
        for t in range(int(uw.max_episode_length) - 1):  # 시간 초과 리셋 전까지만 돈다
            actions = policy(obs)
            obs, _, dones, _ = env.step(actions)
            alive &= ~dones.bool()  # 끝난 env 는 이미 다음 에피소드로 리셋돼 있어 이 step 부터 뺀다
            p = object_position_in_robot_root_frame(uw)
            err = obs["policy"][:, cols] - p  # 정책이 받은 물체 위치 - 정답 (정답 출처면 0)
            err_max_all = max(err_max_all, float(err.abs().max()))
            err_sq_all += float((err**2).sum())
            err_cnt += err.numel()
            err_max = torch.where(alive, torch.maximum(err_max, err.abs().amax(dim=1)), err_max)
            # 이 step 의 관측은 리셋 뒤 t + 1 번째 호출이다. 정착 직후 (k = settle_steps) 가 집기 전 오차 크기 확인 때다
            settled = t + 1 >= err_cfg.settle_steps
            if t + 1 == err_cfg.settle_steps:
                snap = torch.where(alive, err.norm(dim=1), nan)
                snap_xyz = torch.where(alive[:, None], err, snap_xyz)
            command_b = uw.command_manager.get_command("object_pose")[:, :3]
            pos_w = cube.data.root_pos_w.torch
            if spawn is None:
                spawn = (pos_w - org)[:, :2].clone()  # 첫 step 의 x, y = 생성 위치 (z 는 떨어지는 중)
                goal_b = command_b.clone()  # 목표는 5 s 마다 다시 뽑혀 에피소드 동안 그대로다
            goal_w, _ = combine_frame_transforms(robot.data.root_pos_w.torch, robot.data.root_quat_w.torch, command_b)
            up = pos_w[:, 2] > LIFT_Z
            success |= alive & up & (torch.linalg.vector_norm(goal_w - pos_w, dim=1) < GOAL_TOL)
            if t >= SETTLE:
                lifted |= alive & up & (actions[:, -1] < 0)  # 그리퍼 닫힘 명령일 때만
            d = torch.linalg.vector_norm(pos_w - ee_frame.data.target_pos_w.torch[:, 0, :], dim=1)
            min_d = torch.where(alive, torch.minimum(min_d, d), min_d)
            # 관측 항과 같은 들림 판정 (정착 뒤 root 기준 z > lift_z) 으로 집기 전·후를 나눈다
            lift_t = torch.where(alive & (lift_t < 0) & settled & (p[:, 2] > err_cfg.lift_z), t, lift_t)
            pre, post = alive & settled & (lift_t < 0), alive & (lift_t >= 0)
            e2 = (err**2).sum(dim=1)
            pre_sq += torch.where(pre, e2, 0.0)
            pre_n += pre.float()
            post_sq += torch.where(post, e2, 0.0)
            post_n += post.float()
            if valid is not None:
                stale += (pre & ~valid).float()
    return {
        "spawn": spawn,
        "goal": goal_b,
        "success": success,
        "lifted": lifted,
        "ended_early": ~alive,
        "min_d": min_d,
        "err_max": err_max,
        "err_snap": snap,
        "err_snap_xyz": snap_xyz,
        "err_pre_rms": torch.where(pre_n > 0, (pre_sq / pre_n.clamp(min=1)).sqrt(), nan),
        "err_post_rms": torch.where(post_n > 0, (post_sq / post_n.clamp(min=1)).sqrt(), nan),
        "stale_pre_frac": torch.where(pre_n > 0, stale / pre_n.clamp(min=1), nan),
        "lift_t": lift_t,
        "err_max_all": err_max_all,
        "err_rms_all": math.sqrt(err_sq_all / max(err_cnt, 1)),
    }


def write_csv(path: str, r: dict, extra: bool = False) -> None:
    """env 별 결과를 CSV 로 쓴다. 기본 열은 R0 형식 그대로이고, ``extra`` 면 R1 열을 뒤에 붙인다 (값이 없으면 nan)."""
    base = torch.cat([r["spawn"], r["goal"]], 1).cpu().tolist()
    flags = torch.stack([r["success"], r["lifted"], r["ended_early"]], 1).long().cpu().tolist()
    min_d = r["min_d"].cpu().tolist()
    if extra:
        ext = torch.cat(
            [r["err_max"][:, None], r["err_snap"][:, None], r["err_snap_xyz"], r["err_pre_rms"][:, None],
             r["err_post_rms"][:, None], r["stale_pre_frac"][:, None]], 1
        ).cpu().tolist()
        lift_t = r["lift_t"].cpu().tolist()
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(BASE_COLS + (EXTRA_COLS if extra else []))
        for i, row in enumerate(base):
            out = [i] + [f"{v:.4f}" for v in row] + flags[i] + [f"{min_d[i]:.4f}"]
            if extra:
                out += [f"{v:.6g}" for v in ext[i]] + [lift_t[i]]
            w.writerow(out)


def r0_lines(task: str, seed: int, r: dict) -> list[str]:
    """R0 평가가 찍던 요약 두 줄 (형식 그대로)."""
    n, ns = r["success"].numel(), int(r["success"].sum())
    lo, hi = wilson(ns, n)
    return [
        f"EVAL task={task} seed={seed} envs={n} success={100 * ns / n:.2f}% (95% CI {100 * lo:.2f}-{100 * hi:.2f})"
        f" lifted={100 * float(r['lifted'].float().mean()):.2f}% ended_early={int(r['ended_early'].sum())}",
        f"EVAL policy obs object_position - gt: max |err| {r['err_max_all']:.3e} m, rms {r['err_rms_all']:.3e} m",
    ]


def _nanmean(x: torch.Tensor) -> float:
    x = x[~torch.isnan(x)]
    return float(x.mean()) if x.numel() else float("nan")


def condition_line(name: str, target: float, r: dict, first: dict, wall: float) -> str:
    """R1 조건 하나의 요약 줄. 스냅숏 RMS 대 목표, 집기 전 놓친 비율, 첫 조건과 생성 위치·목표가 같은지 (짝) 를 같이 찍는다."""
    n, ns = r["success"].numel(), int(r["success"].sum())
    lo, hi = wilson(ns, n)
    snap = r["err_snap"][~torch.isnan(r["err_snap"])]
    snap_rms = float(snap.pow(2).mean().sqrt()) if snap.numel() else float("nan")
    paired = torch.equal(r["spawn"], first["spawn"]) and torch.equal(r["goal"], first["goal"])
    return (
        f"EVAL cond={name} success={100 * ns / n:.2f}% (95% CI {100 * lo:.2f}-{100 * hi:.2f})"
        f" lifted={100 * float(r['lifted'].float().mean()):.2f}% ended_early={int(r['ended_early'].sum())}"
        f" max|err|={float(r['err_max'].max()):.3e} snap_rms={snap_rms:.4f} target={target:.4f}"
        f" stale_pre={_nanmean(r['stale_pre_frac']):.3f} wall={wall:.1f}s paired_with_first={paired}"
    )


def aa_lines(gt_success: dict[str, torch.Tensor]) -> list[str]:
    """정답 조건 (G0·G1·G2) 쌍의 env 불일치율, 성공률 차, 실패 env 겹침 비율."""
    lines = []
    for a, b in (("G0", "G1"), ("G0", "G2"), ("G1", "G2")):
        if a in gt_success and b in gt_success:
            ya, yb = gt_success[a], gt_success[b]
            fail_a = ~ya
            overlap = float((fail_a & ~yb).sum()) / max(int(fail_a.sum()), 1)
            lines.append(
                f"EVAL A/A {a}-{b} disagree={100 * float((ya != yb).float().mean()):.2f}%"
                f" success_diff={100 * (float(ya.float().mean()) - float(yb.float().mean())):+.2f}%p fail_overlap={overlap:.2f}"
            )
    return lines


def policy_term_cfg(uw):
    """관측 관리자가 실제로 부르는 정책 '물체 위치' 항 설정. 이 객체의 func 를 바꾸면 다음 reset·compute 부터 새 항이 쓰인다."""
    om = uw.observation_manager
    tc = om.cfg.policy.object_position
    k = om.active_terms["policy"].index("object_position")
    if tc is not om._group_obs_term_cfgs["policy"][k] or not any(tc is c for c in om._group_obs_class_term_cfgs["policy"]):
        raise RuntimeError("The object_position term cfg is not the one the observation manager calls (Isaac Lab changed?).")
    return tc


def run_condition(env, policy, term_cfg, source: str, error: PerceptionErrorCfg | None, seed: int) -> dict:
    """관측 항을 조건에 맞게 새로 만들고 같은 seed 로 리셋한 뒤 rollout 한다 (조건끼리 생성 위치·목표가 같다)."""
    uw = env.unwrapped
    term_cfg.params = {"source": source, "error": error}
    term_cfg.func = object_position_perceived(term_cfg, uw)  # 새 상태·새 생성기. 상태가 보통 텐서가 되도록 inference_mode 밖에서 만든다
    with torch.inference_mode():
        # 앞 rollout 에서 inference 텐서가 된 버퍼 (명령 지표 등) 를 제자리로 고치므로 리셋도 inference_mode 안에서 한다
        uw.reset(seed=seed)
    return rollout(env, policy, term_cfg.func)
