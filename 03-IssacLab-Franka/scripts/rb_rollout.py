# Ridgeback 들기 정책 평가의 rollout·CSV·조건 바꾸기 모듈. 팔 링크 기준 오차, 탁자 기준 들림, env 별 정차 방향·물체 방위·yaw, 쥐기 깊이·손 안 기울기·끝까지 쥠·팔 속도를 남긴다
import csv

import torch

from isaaclab.utils.math import euler_xyz_from_quat, subtract_frame_transforms

from franka_mm.mdp import object_position_perceived
from franka_mm.mdp.perception import _frame_pose
from franka_mm.tasks.lift_ridgeback.mdp import hand_frame_cube, in_hand_tilt_deg
from lift_rollout import BASE_COLS, wilson

INFO_COLS = ["heading", "bearing", "radius", "yaw"]
EXTRA_COLS = ["err_max", "err_snap", "err_pre_rms", "err_post_rms", "stale_pre_frac", "lift_t"]
REPLAY_COLS = ["base_x", "base_y", "base_yaw", "cube_x", "cube_y", "cube_z", "cube_yaw"]  # 리셋 직후 자세 (env 원점 기준, 다른 장면에서 재생용)
METRIC_COLS = ["grip_depth", "grip_tilt_med", "grip_tilt_max", "held_end", "held_frac", "success_t", "qd_ratio_start", "qd_ratio_max",
               "tcp_vmax"]  # 쥐기·버팀·속도 보고 지표 (v5, 2026-12-08 context-notes 정의). REPLAY_COLS 뒤에 붙인다
LOCK_COLS = ["lock_t", "lock_depth", "lock_tilt"]  # 잠금 그리퍼가 잠근 step·그때 쥐기 깊이 [m]·손 안 기울기 [deg] (v7 진단, 안 잠기면 −1·NaN). METRIC_COLS 뒤
HANDOFF_COLS = ["handoff_t", "handoff_d", "handoff_v", "close_t", "attempts", "blocked_n", "ik_fail", "failed"]  # 넘겨받기 core 진단 (v8, 첫 에피소드,
# handoff_policy.DIAG_COLS 와 같은 순서). 넘겨받은 시각 [s]·손끝–큐브 거리 [m]·손끝 속도 [m/s] (없으면 −1·nan·nan), 처음 닫은 시각 [s], 시도 수,
# 막힘 수, IK 실패 (FALLBACK), 시도 소진. LOCK_COLS 뒤
GOAL_TOL = 0.05  # [m] 성공은 들린 채 목표 5 cm 안에 한 번이라도 (R0 정의와 같은 꼴)
SETTLE = 25  # 'lifted' 는 이 step 뒤부터 센다
START_STEPS = 20  # [step] 출발 구간 0.4 s (qd_ratio_start 는 이 step 들의 평균)


def term_cfg_of(uw, name="object"):
    """관측 관리자가 실제로 부르는 정책 관측 항 설정 (lift_rollout.policy_term_cfg 와 같은 검사)."""
    om = uw.observation_manager
    tc = getattr(om.cfg.policy, name)
    k = om.active_terms["policy"].index(name)
    if tc is not om._group_obs_term_cfgs["policy"][k] or not any(tc is c for c in om._group_obs_class_term_cfgs["policy"]):
        raise RuntimeError(f"The {name} term cfg is not the one the observation manager calls (Isaac Lab changed?).")
    return tc


def rollout(env, policy, term_cfg, lift_min: float, lift_z_frame: float, settle_steps: int = 10, traj_steps: int = 0) -> dict:
    """막 리셋된 env 를 env 마다 첫 에피소드만 시간 초과 전까지 돌린다.

    Args:
        lift_min: 성공·lifted 판정의 큐브 중심 월드 높이 (env 원점 기준) [m].
        lift_z_frame: 집기 전·후를 나누는 큐브 높이 (관측 항 기준 프레임 z) [m]. 관측 항의 lift_z 와 같게 준다.
        settle_steps: 정착 창 [step]. 그 직후가 스냅숏 때다.
        traj_steps: 0 보다 크면 처음 이만큼 step 의 정책 관측 (step 전, traj_steps + 1 개) 과 정책 출력을 남긴다 (다른 장면 재생 비교용).
            그 step 들에 그리퍼 항이 실제로 보낸 명령 (닫힘 True, 히스테리시스·들린 뒤 잠금 포함) 도 같이 남긴다.

    policy 가 넘겨받기 감싸개 (handoff_policy.HandoffPolicy, ``core`` 속성) 면 시작 때 모든 env 를, 매 step 뒤 끝난 env 를 리셋하고,
    traj 의 행동은 보낸 행동, ``traj_raw``·``traj_phase`` 는 정책 출력·단계다. 결과에 HANDOFF_COLS (첫 에피소드 값) 를 더한다.
    """
    uw = env.unwrapped
    dev, n = uw.device, uw.num_envs
    robot, cube, ee = uw.scene["robot"], uw.scene["object"], uw.scene["ee_frame"]
    goal_term = uw.command_manager.get_term("object_goal")
    grip_term = uw.action_manager.get_term("gripper_action")
    org = uw.scene.env_origins
    names = uw.observation_manager.active_terms["policy"]
    dims = [d[-1] for d in uw.observation_manager.group_obs_term_dim["policy"]]
    k = names.index("object")
    c0 = sum(dims[:k])
    term = term_cfg.func
    robot_cfg = term_cfg.params["robot_cfg"]
    valid = getattr(term, "valid", None)
    info = uw.event_manager.get_term_cfg("reset_stop_and_object").func.info.clone()  # 리셋 때 뽑은 정차·물체
    nan = torch.full((n,), float("nan"), device=dev)
    alive = torch.ones(n, dtype=torch.bool, device=dev)
    success, lifted = torch.zeros_like(alive), torch.zeros_like(alive)
    min_d = torch.full((n,), 9.9, device=dev)
    err_max, snap = torch.zeros(n, device=dev), nan.clone()
    pre_sq, pre_n, post_sq, post_n, stale = (torch.zeros(n, device=dev) for _ in range(5))
    lift_t = torch.full((n,), -1, dtype=torch.long, device=dev)
    spawn = goal = None
    base_id = robot.find_bodies("base_link")[0][0]
    hand_id = robot.find_bodies("panda_hand")[0][0]
    arm_ids = robot.find_joints("panda_joint.*")[0]
    vlim = robot.data.joint_vel_limits.torch[:, arm_ids]
    tcp_off = float(uw.cfg.scene.ee_frame.target_frames[0].offset.pos[2])  # [m] panda_hand → 손끝 TCP (0.1034)
    steps = int(uw.max_episode_length) - 1
    depth, tilt = (torch.full((n, steps), float("nan"), device=dev) for _ in range(2))  # 들린 step 만 채운다
    first_up, success_t = (torch.full((n,), -1, dtype=torch.long, device=dev) for _ in range(2))
    held_n, after_n, qd_start, qd_start_n, qd_max, tcp_vmax = (torch.zeros(n, device=dev) for _ in range(6))
    tcp_prev = None
    has_lock = hasattr(grip_term, "lock_t")  # 잠금 그리퍼 (v4b 이후 히스테리시스 항) 만 잠금 진단을 가진다
    lock_t = torch.full((n,), -1, dtype=torch.long, device=dev)
    lock_depth, lock_cos = nan.clone(), nan.clone()
    hand = policy if getattr(policy, "core", None) is not None else None  # 넘겨받기 감싸개 (v8)
    if hand is not None:
        hand.reset()  # 막 리셋된 env (run_condition) 를 모두 처음부터
        hdiag = hand.diag()

    def wrapped_yaw(q):
        y = euler_xyz_from_quat(q)[2]
        return torch.atan2(torch.sin(y), torch.cos(y))

    base0 = torch.cat([(robot.data.body_pos_w.torch[:, base_id] - org)[:, :2], wrapped_yaw(robot.data.body_quat_w.torch[:, base_id])[:, None]], 1)
    cube0 = torch.cat([cube.data.root_pos_w.torch - org, wrapped_yaw(cube.data.root_quat_w.torch)[:, None]], 1)
    obs = env.get_observations()
    traj_obs, traj_act, traj_grip, traj_raw, traj_phase = [], [], [], [], []
    with torch.inference_mode():
        for t in range(steps):
            actions = policy(obs)
            if hand is not None:  # 끝난 env 는 첫 에피소드 값을 그대로 둔다 (다음 호출부터 core 가 새 에피소드를 센다)
                hdiag = {k: torch.where(alive, v, hdiag[k]) for k, v in hand.diag().items()}
            if t < traj_steps:
                traj_obs.append(obs["policy"].clone())
                traj_act.append(actions.clone())
                if hand is not None:
                    traj_raw.append(hand.raw.clone())
                    traj_phase.append(hand.phase.clone())
            obs, _, dones, _ = env.step(actions)
            if hand is not None:
                hand.reset(dones)
            if t < traj_steps:  # 이 행동으로 그리퍼 항이 낸 손가락 목표 (열림 0.04, 닫힘 0)
                traj_grip.append(grip_term.processed_actions[:, 0] < 0.02)
            if t + 1 == traj_steps:
                traj_obs.append(obs["policy"].clone())
            alive &= ~dones.bool()
            if has_lock:  # 첫 에피소드 안에서 처음 잠긴 step 과 그때 깊이·곧음 (끝난 env 는 자동 리셋으로 진단이 지워져 alive 만 읽는다)
                new = alive & (lock_t < 0) & (grip_term.lock_t >= 0)
                lock_t = torch.where(new, grip_term.lock_t, lock_t)
                lock_depth = torch.where(new, grip_term.lock_depth, lock_depth)
                lock_cos = torch.where(new, grip_term.lock_cos, lock_cos)
            f_pos, f_quat = _frame_pose(robot, robot_cfg)
            p, _ = subtract_frame_transforms(f_pos, f_quat, cube.data.root_pos_w.torch)
            err = obs["policy"][:, c0 : c0 + 3] - p
            err_max = torch.where(alive, torch.maximum(err_max, err.abs().amax(dim=1)), err_max)
            settled = t + 1 >= settle_steps
            if t + 1 == settle_steps:
                snap = torch.where(alive, err.norm(dim=1), nan)
            pos_w = cube.data.root_pos_w.torch - org
            if spawn is None:
                spawn, goal = pos_w[:, :2].clone(), (goal_term.goal_w - org).clone()
            up = pos_w[:, 2] > lift_min
            success |= alive & up & (torch.linalg.vector_norm(goal_term.goal_w - cube.data.root_pos_w.torch, dim=1) < GOAL_TOL)
            if t >= SETTLE:
                lifted |= alive & up & (actions[:, -1] < 0)
            d = torch.linalg.vector_norm(cube.data.root_pos_w.torch - ee.data.target_pos_w.torch[:, 0], dim=1)
            min_d = torch.where(alive, torch.minimum(min_d, d), min_d)
            lift_t = torch.where(alive & (lift_t < 0) & settled & (p[:, 2] > lift_z_frame), t, lift_t)
            pre, post = alive & settled & (lift_t < 0), alive & (lift_t >= 0)
            e2 = (err**2).sum(dim=1)
            pre_sq += torch.where(pre, e2, 0.0)
            pre_n += pre.float()
            post_sq += torch.where(post, e2, 0.0)
            post_n += post.float()
            if valid is not None:
                stale += (pre & ~valid).float()
            # 쥐기·버팀·속도 보고 지표 (v5). 일찍 끝난 env 는 자동 리셋 뒤라 그 step 부터 세지 않는다
            success_t = torch.where(success & (success_t < 0), t, success_t)
            first_up = torch.where(alive & up & (first_up < 0), t, first_up)
            after = alive & (first_up >= 0)
            held_n += (after & up).float()
            after_n += after.float()
            hp, R_rel = hand_frame_cube(robot.data.body_pos_w.torch[:, hand_id], robot.data.body_quat_w.torch[:, hand_id],
                                        cube.data.root_pos_w.torch, cube.data.root_quat_w.torch)
            depth[:, t] = torch.where(alive & up, tcp_off - hp[:, 2], depth[:, t])
            tilt[:, t] = torch.where(alive & up, in_hand_tilt_deg(R_rel), tilt[:, t])
            r = (robot.data.joint_vel.torch[:, arm_ids].abs() / vlim).amax(dim=1)
            if t < START_STEPS:
                qd_start += torch.where(alive, r, 0.0)
                qd_start_n += alive.float()
            qd_max = torch.where(alive, torch.maximum(qd_max, r), qd_max)
            tcp = ee.data.target_pos_w.torch[:, 0].clone()
            if tcp_prev is not None:
                tcp_vmax = torch.where(alive, torch.maximum(tcp_vmax, (tcp - tcp_prev).norm(dim=1) / uw.step_dt), tcp_vmax)
            tcp_prev = tcp
    out = ({"traj_obs": torch.stack(traj_obs, 1), "traj_act": torch.stack(traj_act, 1), "traj_grip": torch.stack(traj_grip, 1)}
           if traj_steps else {})
    if hand is not None:
        out |= {c: hdiag[c] for c in HANDOFF_COLS}
        if traj_steps:
            out |= {"traj_raw": torch.stack(traj_raw, 1), "traj_phase": torch.stack(traj_phase, 1)}
    return out | {
        "spawn": spawn, "goal": goal, "success": success, "lifted": lifted, "ended_early": ~alive, "min_d": min_d,
        "err_max": err_max, "err_snap": snap,
        "err_pre_rms": torch.where(pre_n > 0, (pre_sq / pre_n.clamp(min=1)).sqrt(), nan),
        "err_post_rms": torch.where(post_n > 0, (post_sq / post_n.clamp(min=1)).sqrt(), nan),
        "stale_pre_frac": torch.where(pre_n > 0, stale / pre_n.clamp(min=1), nan),
        "lift_t": lift_t, "info": info, "replay": torch.cat([base0, cube0], 1),
        "grip_depth": torch.nanmedian(depth, dim=1).values, "grip_tilt_med": torch.nanmedian(tilt, dim=1).values,
        "grip_tilt_max": torch.where(tilt.isnan().all(dim=1), nan, torch.nan_to_num(tilt, nan=-1.0).amax(dim=1)),
        "held_end": alive & up, "held_frac": torch.where(after_n > 0, held_n / after_n.clamp(min=1), nan), "success_t": success_t,
        "qd_ratio_start": qd_start / qd_start_n.clamp(min=1), "qd_ratio_max": qd_max, "tcp_vmax": tcp_vmax,
    } | ({"lock_t": lock_t, "lock_depth": lock_depth, "lock_tilt": torch.rad2deg(torch.acos(lock_cos.clamp(max=1.0)))} if has_lock else {})


def write_csv(path: str, r: dict) -> None:
    """env 별 결과. 기본 열 (R0 형식) + 오차 열 + 리셋 기록 (정차 방향·물체 방위·반경·yaw)."""
    base = torch.cat([r["spawn"], r["goal"]], 1).cpu().tolist()
    flags = torch.stack([r["success"], r["lifted"], r["ended_early"]], 1).long().cpu().tolist()
    min_d = r["min_d"].cpu().tolist()
    ext = torch.stack([r[c] for c in EXTRA_COLS[:-1]], 1).cpu().tolist()
    lift_t, info = r["lift_t"].cpu().tolist(), r["info"].cpu().tolist()
    replay = r["replay"].cpu().tolist() if "replay" in r else None
    metric = torch.stack([r[c].float() for c in METRIC_COLS], 1).cpu().tolist() if "held_end" in r else None
    lock = torch.stack([r[c].float() for c in LOCK_COLS], 1).cpu().tolist() if metric and "lock_t" in r else None
    hand = torch.stack([r[c].float() for c in HANDOFF_COLS], 1).cpu().tolist() if lock and "handoff_t" in r else None
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(BASE_COLS + EXTRA_COLS + INFO_COLS + (REPLAY_COLS if replay else []) + (METRIC_COLS if metric else [])
                   + (LOCK_COLS if lock else []) + (HANDOFF_COLS if hand else []))
        for i, row in enumerate(base):
            w.writerow([i] + [f"{v:.4f}" for v in row] + flags[i] + [f"{min_d[i]:.4f}"] + [f"{v:.6g}" for v in ext[i]]
                       + [lift_t[i]] + [f"{v:.5f}" for v in info[i]] + ([f"{v:.6f}" for v in replay[i]] if replay else [])
                       + ([f"{v:.6g}" for v in metric[i]] if metric else []) + ([f"{v:.6g}" for v in lock[i]] if lock else [])
                       + ([f"{v:.6g}" for v in hand[i]] if hand else []))


def summary_line(name: str, r: dict, first: dict, wall: float) -> str:
    n, ns = r["success"].numel(), int(r["success"].sum())
    lo, hi = wilson(ns, n)
    snap = r["err_snap"][~torch.isnan(r["err_snap"])]
    stale = r["stale_pre_frac"][~torch.isnan(r["stale_pre_frac"])]
    paired = torch.equal(r["spawn"], first["spawn"]) and torch.equal(r["goal"], first["goal"])
    return (
        f"EVAL cond={name} success={100 * ns / n:.2f}% (95% CI {100 * lo:.2f}-{100 * hi:.2f})"
        f" lifted={100 * float(r['lifted'].float().mean()):.2f}% ended_early={int(r['ended_early'].sum())}"
        f" snap_rms={float(snap.pow(2).mean().sqrt()) if snap.numel() else float('nan'):.4f}"
        f" stale_pre={float(stale.mean()) if stale.numel() else float('nan'):.3f} wall={wall:.1f}s paired_with_first={paired}"
    )


def run_condition(env, policy, term_cfg, params: dict, seed: int, lift_min: float, lift_z_frame: float,
                  term_class=object_position_perceived, traj_steps: int = 0) -> dict:
    """관측 항을 조건에 맞게 새로 만들고 같은 seed 로 리셋한 뒤 rollout 한다 (조건끼리 정차·물체·목표가 같다).

    항 인자는 공통 (yaw, robot_cfg) 만 남기고 ``params`` 를 더한다. ``term_class`` 로 검출 항 (R2) 도 쓸 수 있다.
    """
    uw = env.unwrapped
    term_cfg.params = {"yaw": term_cfg.params["yaw"], "robot_cfg": term_cfg.params["robot_cfg"], **params}
    term_cfg.func = term_class(term_cfg, uw)  # 상태가 보통 텐서가 되도록 inference_mode 밖에서 만든다
    with torch.inference_mode():
        uw.reset(seed=seed)  # 앞 rollout 의 inference 텐서를 고치므로 리셋도 inference_mode 안에서 한다
    err = term_cfg.params.get("error")
    return rollout(env, policy, term_cfg, lift_min, lift_z_frame, err.settle_steps if err is not None else 10, traj_steps)
