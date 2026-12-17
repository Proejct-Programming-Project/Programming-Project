# Kit 없이 CPU 에서 franka_mm 물체 위치 관측 항과 평가용 설정을 확인하는 단위 시험 (Isaac Sim python 에 pytest 가 없어 직접 실행)
# 실행 (IsaacLab 폴더에서): CUDA_VISIBLE_DEVICES="" ./_isaac_sim/python.sh ../franka_mm_lab/tests/test_perception.py
import math
from types import SimpleNamespace

import torch

from isaaclab.managers import ObservationGroupCfg, ObservationManager, ObservationTermCfg, SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import subtract_frame_transforms
from isaaclab_tasks.contrib.lift.mdp.observations import object_position_in_robot_root_frame

from franka_mm.mdp import PerceptionErrorCfg as Err
from franka_mm.mdp import object_position_perceived


def make_env(robot_pos, robot_quat, object_pos, seed=1, compute_final_obs=False, recorder_terms=()):
    # 관측 항과 ObservationManager 가 읽는 필드만 가진 가짜 env (자산 데이터는 .torch 로 꺼내는 ProxyArray 모양)
    n = robot_pos.shape[0]
    robot = SimpleNamespace(
        data=SimpleNamespace(root_pos_w=SimpleNamespace(torch=robot_pos), root_quat_w=SimpleNamespace(torch=robot_quat))
    )
    obj = SimpleNamespace(data=SimpleNamespace(root_pos_w=SimpleNamespace(torch=object_pos)))
    return SimpleNamespace(
        scene={"robot": robot, "object": obj},
        num_envs=n,
        device="cpu",
        cfg=SimpleNamespace(seed=seed, compute_final_obs=compute_final_obs),
        recorder_manager=SimpleNamespace(active_terms=list(recorder_terms)),
        sim=SimpleNamespace(is_playing=lambda: True),
        episode_length_buf=torch.zeros(n, dtype=torch.long),
    )


def table_env(n, seed=1, layout_seed=123, **kwargs):
    # 로봇 root 는 원점·회전 없음, 큐브는 contrib 생성 범위 (x 0.4–0.6, y ±0.25) 에 정지해 있다 (중심 z 0.021)
    g = torch.Generator().manual_seed(layout_seed)
    obj = torch.stack(
        [0.4 + 0.2 * torch.rand(n, generator=g), -0.25 + 0.5 * torch.rand(n, generator=g), torch.full((n,), 0.021)], 1
    )
    quat = torch.tensor([[0.0, 0.0, 0.0, 1.0]]).repeat(n, 1)
    return make_env(torch.zeros(n, 3), quat, obj, seed=seed, **kwargs)


def make_term(env, source="gt", error=None):
    cfg = ObservationTermCfg(func=object_position_perceived, params={"source": source, "error": error})
    term = object_position_perceived(cfg, env)
    term.reset(torch.arange(env.num_envs, dtype=torch.int32))  # 관리자처럼 생성 뒤 리셋한다 (env.reset 은 int32 id 를 준다)
    return term, cfg.params


def gt(env):
    return object_position_in_robot_root_frame(env)


def cube(env):
    return env.scene["object"].data.root_pos_w.torch


def test_gt_matches_contrib_observation():
    # 임의 자세에서 contrib 관측 함수와 1e-6 안
    g = torch.Generator().manual_seed(0)
    n = 64
    quat = torch.randn(n, 4, generator=g)
    quat = quat / quat.norm(dim=1, keepdim=True)
    env = make_env(torch.randn(n, 3, generator=g), quat, torch.randn(n, 3, generator=g))
    term, params = make_term(env)
    torch.testing.assert_close(term(env, **params), object_position_in_robot_root_frame(env), atol=1e-6, rtol=0.0)


def test_gt_hand_example():
    # 로봇이 (1, 0, 0) 에서 z 축으로 +90° 돌아 있으면 월드 (1, 1, 0) 은 로봇 앞 1 m 다 (쿼터니언 XYZW)
    s = math.sqrt(0.5)
    env = make_env(torch.tensor([[1.0, 0.0, 0.0]]), torch.tensor([[0.0, 0.0, s, s]]), torch.tensor([[1.0, 1.0, 0.0]]))
    term, params = make_term(env)
    torch.testing.assert_close(term(env, **params), torch.tensor([[1.0, 0.0, 0.0]]), atol=1e-6, rtol=0.0)


def test_unknown_source_rejected():
    env = make_env(torch.zeros(1, 3), torch.tensor([[0.0, 0.0, 0.0, 1.0]]), torch.zeros(1, 3))
    try:
        make_term(env, source="GT")
    except ValueError:
        return
    raise AssertionError("알 수 없는 출처를 받아들였다")


def test_eval_cfg_only_swaps_object_position():
    # 평가용 설정은 물체 위치 항의 함수만 바꾸고, 정책 관측 항의 이름·순서는 contrib 와 같아야 한다 (체크포인트 호환)
    from isaaclab_tasks.contrib.lift.config.franka.joint_pos_env_cfg import FrankaCubeLiftEnvCfg

    from franka_mm.tasks.lift_contrib_eval.env_cfg import FrankaCubeLiftPerceptionEvalEnvCfg

    def policy_terms(cfg):
        return {k: v for k, v in vars(cfg.observations.policy).items() if isinstance(v, ObservationTermCfg)}

    base, ours = policy_terms(FrankaCubeLiftEnvCfg()), policy_terms(FrankaCubeLiftPerceptionEvalEnvCfg())
    assert list(base) == list(ours), (list(base), list(ours))
    assert ours["object_position"].func is object_position_perceived
    assert ours["object_position"].params == {"source": "gt"}
    for name in base:
        if name != "object_position":
            assert ours[name].func == base[name].func and ours[name].params == base[name].params, name


def test_model_zero_error_is_gt():
    # 오차 크기가 모두 0 이면 정착 창 안팎 모두 contrib 함수와 비트 단위로 같다 (임의 root 자세, 움직이는 큐브)
    n = 64
    g = torch.Generator().manual_seed(0)
    quat = torch.randn(n, 4, generator=g)
    env = make_env(0.3 * torch.randn(n, 3, generator=g), quat / quat.norm(dim=1, keepdim=True), torch.randn(n, 3, generator=g))
    term, params = make_term(env, "model", Err())
    for _ in range(15):
        cube(env)[:] += 0.01 * torch.randn(n, 3, generator=g)
        torch.testing.assert_close(term(env, **params), gt(env), atol=0.0, rtol=0.0)


def test_jitter_independent_per_axis_and_step():
    # 축별 크기가 맞고, 축 사이·이웃 step 사이가 독립이다 (세 축이 난수 하나를 나눠 쓰거나 값이 굳으면 잡힌다)
    n, sd = 20000, torch.tensor([0.01, 0.02, 0.03])
    env = table_env(n)
    term, params = make_term(env, "model", Err(jitter_std=tuple(sd.tolist())))
    e1 = term(env, **params) - gt(env)
    e2 = term(env, **params) - gt(env)
    assert torch.allclose(e1.std(0), sd, rtol=0.03), e1.std(0)
    assert (torch.corrcoef(e1.T) - torch.eye(3)).abs().max() < 0.03
    assert abs(float(torch.corrcoef(torch.stack([e1[:, 0], e2[:, 0]]))[0, 1])) < 0.03


def test_bias_fixed_in_episode_and_redrawn_only_for_reset_envs():
    # 에피소드 안에서는 같고, 리셋을 거듭해도 크기가 쌓이지 않으며 (random walk 금지), 리셋한 env 만 바뀐다
    n, sd = 20000, torch.tensor([0.01, 0.01, 0.02])
    env = table_env(n)
    term, params = make_term(env, "model", Err(bias_std=tuple(sd.tolist())))
    e0 = term(env, **params) - gt(env)
    assert torch.equal(e0, term(env, **params) - gt(env))
    assert torch.allclose(e0.std(0), sd, rtol=0.03) and (torch.corrcoef(e0.T) - torch.eye(3)).abs().max() < 0.03
    for _ in range(5):
        term.reset(torch.arange(n, dtype=torch.int32))
        e = term(env, **params) - gt(env)
    assert torch.allclose(e.std(0), sd, rtol=0.03), e.std(0)
    ids = torch.arange(0, n, 2, dtype=torch.int32)
    term.reset(ids)
    e2 = term(env, **params) - gt(env)
    kept = torch.ones(n, dtype=torch.bool)
    kept[ids.long()] = False
    assert torch.equal(e2[kept], e[kept]) and (e2[~kept] != e[~kept]).all()


def test_marker_error_along_line_of_sight():
    # 꼭짓점 흔들림은 시선 방향으로 d²/(f s), 수직 축당 d/(2f) 배이고 (거리 2배면 4배·2배) 매 step 새로 뽑힌다.
    # 꼭짓점 고정 몫은 정지한 큐브에서 변하지 않는다
    n, f, s, px = 40000, 640.0, 0.0384, 0.3
    los = torch.tensor([math.sin(math.radians(60)), 0.0, -math.cos(math.radians(60))])  # 시선각 60°
    out = []
    for dist in (0.4, 0.8):
        env = table_env(n)
        cube(env)[:] = (dist * los - torch.tensor([0.0, 0.0, 0.024])).expand(n, 3)  # 마커 중심이 카메라에서 dist
        term, params = make_term(env, "model", Err(px_jit=px, cam_pos=(0.0, 0.0, 0.0), tag_offset=0.024))
        e1 = term(env, **params) - gt(env)
        e2 = term(env, **params) - gt(env)
        along = e1 @ los
        perp = float((e1 - along[:, None] * los).norm(dim=1).pow(2).mean().sqrt())
        assert abs(float(along.std()) / (px * dist * dist / (f * s)) - 1) < 0.03
        assert abs(perp / (px * dist / (2 * f) * math.sqrt(2)) - 1) < 0.03
        assert abs(float(torch.corrcoef(torch.stack([along, e2 @ los]))[0, 1])) < 0.03
        out.append((float(along.std()), perp))
    assert abs(out[1][0] / out[0][0] - 4) < 0.15 and abs(out[1][1] / out[0][1] - 2) < 0.08, out
    env = table_env(8)
    term, params = make_term(env, "model", Err(px_fix=0.2))
    first = term(env, **params)
    assert torch.equal(first, term(env, **params)) and not torch.equal(first, gt(env))


def test_extrinsic_rotation_about_camera_and_translation():
    # 외부 보정 회전은 카메라 광학 중심을 돌아 시선에 수직인 오차 (크기 ∝ 거리) 를, 이동은 축별 등방 오차를 만든다.
    # 둘 다 에피소드 고정이라 정지한 큐브에서는 다음 step 에도 같다
    n, cam, offset = 40000, (-0.10, 0.30, 0.50), 0.024
    env = table_env(n)
    term, params = make_term(env, "model", Err(extr_rot_std=0.01, cam_pos=cam, tag_offset=offset))
    e = term(env, **params) - gt(env)
    assert torch.equal(e, term(env, **params) - gt(env))
    v = gt(env) + torch.tensor([0.0, 0.0, offset]) - torch.tensor(cam)
    assert float(((e * v).sum(1) / v.norm(dim=1)).abs().max()) < 1e-6  # 시선 방향 성분 0 (float32 반올림 수준)
    rms = 0.01 * math.sqrt(2) * float(v.pow(2).sum(1).mean().sqrt())
    assert abs(float(e.pow(2).sum(1).mean().sqrt()) / rms - 1) < 0.03
    term, params = make_term(env, "model", Err(extr_trans_std=0.004))
    e = term(env, **params) - gt(env)
    assert torch.equal(e, term(env, **params) - gt(env))
    assert torch.allclose(e.std(0), torch.full((3,), 0.004), rtol=0.03)


def test_one_robot_fixed_extrinsic_is_shared_and_constant():
    # 로봇 한 대의 고정 장착 오차는 모든 env·에피소드에 같은 회전·이동이다. 오차 = r × v + t (v 는 카메라→마커) 이고 리셋해도 그대로다
    n, cam, offset = 1000, (-0.10, 0.30, 0.50), 0.024
    r, t = (0.0, 0.0, 0.01), (0.0, 0.008, 0.0)
    env = table_env(n)
    term, params = make_term(env, "model", Err(extr_rot_fixed=r, extr_trans_fixed=t, cam_pos=cam, tag_offset=offset))
    e = term(env, **params) - gt(env)
    v = gt(env) + torch.tensor([0.0, 0.0, offset]) - torch.tensor(cam)
    torch.testing.assert_close(e, torch.linalg.cross(torch.tensor(r).expand_as(v), v) + torch.tensor(t), atol=1e-7, rtol=0.0)
    term.reset(torch.arange(n, dtype=torch.int32))
    torch.testing.assert_close(term(env, **params) - gt(env), e, atol=0.0, rtol=0.0)


def with_poses(env, body_pos=None, body_quat=None, obj_quat=None):
    # 가짜 env 에 몸체 자세 (기준 링크용) 와 물체 회전 (yaw 용) 을 붙인다
    robot, obj = env.scene["robot"].data, env.scene["object"].data
    if body_pos is not None:
        robot.body_pos_w, robot.body_quat_w = SimpleNamespace(torch=body_pos), SimpleNamespace(torch=body_quat)
    if obj_quat is not None:
        obj.root_quat_w = SimpleNamespace(torch=obj_quat)
    return env


def yaw_quat_z(a):
    # z 축 회전 a [rad] 의 쿼터니언 (XYZW)
    return torch.stack([torch.zeros_like(a), torch.zeros_like(a), torch.sin(a / 2), torch.cos(a / 2)], 1)


def test_frame_body_uses_link_pose():
    # robot_cfg 에 몸체 하나를 지정하면 root 가 아니라 그 몸체 (예 panda_link0) 기준 위치를 낸다
    n = 32
    g = torch.Generator().manual_seed(3)
    env = table_env(n)
    q = torch.randn(n, 2, 4, generator=g)
    q = q / q.norm(dim=2, keepdim=True)
    body_pos = torch.randn(n, 2, 3, generator=g)
    with_poses(env, body_pos=body_pos, body_quat=q)
    cfg = ObservationTermCfg(func=object_position_perceived, params={"source": "gt"})
    term = object_position_perceived(cfg, env)
    link = SceneEntityCfg("robot", body_ids=[1])
    out = term(env, robot_cfg=link)
    ref, _ = subtract_frame_transforms(body_pos[:, 1], q[:, 1], cube(env))
    torch.testing.assert_close(out, ref, atol=0.0, rtol=0.0)
    assert not torch.allclose(out, gt(env))


def test_yaw_output_gt_symmetry_and_frame():
    # yaw 는 기준 프레임에 대한 큐브 yaw ψ 의 (sin 4ψ, cos 4ψ) 이고, 큐브를 90° 돌려도 같다. 위치 열은 yaw 를 꺼도 같다
    n = 64
    g = torch.Generator().manual_seed(4)
    a, f = (torch.rand(n, generator=g) - 0.5) * 6.0, (torch.rand(n, generator=g) - 0.5) * 2.0
    env = with_poses(table_env(n), obj_quat=yaw_quat_z(a))
    env.scene["robot"].data.root_quat_w.torch[:] = yaw_quat_z(f)
    term, params = make_term(env)
    out = term(env, **params, yaw=True)
    psi = a - f
    torch.testing.assert_close(out[:, 3:], torch.stack([torch.sin(4 * psi), torch.cos(4 * psi)], 1), atol=1e-5, rtol=0.0)
    torch.testing.assert_close(out[:, :3], term(env, **params), atol=0.0, rtol=0.0)
    env.scene["object"].data.root_quat_w.torch[:] = yaw_quat_z(a + torch.pi / 2)
    torch.testing.assert_close(term(env, **params, yaw=True)[:, 3:], out[:, 3:], atol=1e-5, rtol=0.0)


def test_yaw_error_from_extrinsic_and_corners():
    # 마커 yaw 오차는 외부 보정 z 축 회전 (에피소드 고정) 과 꼭짓점 오차 × d/(f s) 다. 꼭짓점 흔들림 몫은 매 step 바뀐다
    n = 4000
    env = with_poses(table_env(n), obj_quat=yaw_quat_z(torch.zeros(n)))
    term, params = make_term(env, "model", Err(extr_rot_std=0.01))
    out = term(env, **params, yaw=True)
    dyaw = 0.01 * term._z[:, 8]
    torch.testing.assert_close(out[:, 3:], torch.stack([torch.sin(4 * dyaw), torch.cos(4 * dyaw)], 1), atol=2e-5, rtol=0.0)
    cam = torch.tensor(Err().cam_pos)
    d = (gt(env) + torch.tensor([0.0, 0.0, 0.024]) - cam).norm(dim=1)
    term, params = make_term(env, "model", Err(px_jit=0.3))
    y1 = torch.atan2(*term(env, **params, yaw=True)[:, 3:].unbind(1)) / 4
    y2 = torch.atan2(*term(env, **params, yaw=True)[:, 3:].unbind(1)) / 4
    expect = 0.3 * d / (640.0 * 0.0384)
    assert abs(float((y1 / expect).std()) - 1) < 0.05, float((y1 / expect).std())
    assert abs(float(torch.corrcoef(torch.stack([y1, y2]))[0, 1])) < 0.05


def test_scale_range_multiplies_random_parts_per_episode():
    # 배율은 에피소드마다 범위 안에서 뽑혀 무작위 오차에 곱해지고, 리셋한 env 만 다시 뽑힌다. 고정 장착 오차에는 곱하지 않는다
    n = 4000
    env = table_env(n)
    term, params = make_term(env, "model", Err(bias_std=(0.01,) * 3, scale_range=(0.5, 2.5)))
    expect = term._scale[:, None] * 0.01 * term._z[:, 0:3]
    torch.testing.assert_close(term(env, **params) - gt(env), expect, atol=2e-7, rtol=0.0)
    assert float(term._scale.min()) >= 0.5 and float(term._scale.max()) <= 2.5 and float(term._scale.std()) > 0.5
    before = term._scale.clone()
    term.reset(torch.arange(0, n, 2, dtype=torch.int32))
    assert torch.equal(term._scale[1::2], before[1::2]) and not torch.equal(term._scale[0::2], before[0::2])
    t = (0.0, 0.008, 0.0)
    term, params = make_term(env, "model", Err(extr_trans_fixed=t, scale_range=(2.0, 2.0)))
    torch.testing.assert_close(term(env, **params) - gt(env), torch.tensor(t).expand(n, 3), atol=1e-7, rtol=0.0)
    env = with_poses(table_env(n), obj_quat=yaw_quat_z(torch.zeros(n)))
    term, params = make_term(env, "model", Err(extr_rot_std=0.01, scale_range=(0.5, 2.5)))
    out = term(env, **params, yaw=True)
    dyaw = term._scale * 0.01 * term._z[:, 8]  # yaw 오차에도 배율이 곱해진다
    torch.testing.assert_close(out[:, 3:], torch.stack([torch.sin(4 * dyaw), torch.cos(4 * dyaw)], 1), atol=2e-5, rtol=0.0)


def test_mix_mode_chooses_hold_or_handover_per_episode():
    # mix 는 에피소드마다 hold_prob 확률로 멈춤, 나머지는 정답 넘김이다. 들린 동안 멈춤 env 는 들리기 직전 값, 넘김 env 는 정답이다
    # yaw 도 같다 (멈춤은 들리기 직전 yaw, 넘김은 정답 yaw)
    n = 4000
    env = with_poses(table_env(n), obj_quat=yaw_quat_z(torch.full((n,), 0.1)))
    err = Err(bias_std=(0.01,) * 3, extr_rot_std=0.01, post_grasp="mix", hold_prob=0.3, settle_steps=1)
    term, params = make_term(env, "model", err)
    term(env, **params, yaw=True)
    before = term(env, **params, yaw=True).clone()
    cube(env)[:, 2] = 0.10  # 들림
    env.scene["object"].data.root_quat_w.torch[:] = yaw_quat_z(torch.full((n,), 0.3))  # 손에서 돈다
    out = term(env, **params, yaw=True)
    hold = term._hold.clone()
    assert abs(float(hold.float().mean()) - 0.3) < 0.03
    torch.testing.assert_close(out[hold], before[hold], atol=0.0, rtol=0.0)
    truth = torch.cat([gt(env), torch.full((n, 1), torch.sin(torch.tensor(1.2))), torch.full((n, 1), torch.cos(torch.tensor(1.2)))], 1)
    torch.testing.assert_close(out[~hold], truth[~hold], atol=1e-5, rtol=0.0)
    term.reset(torch.arange(n, dtype=torch.int32))
    assert not torch.equal(term._hold, hold)


def test_drop_rate_hold_and_no_leak_after_reset():
    # 놓침률이 맞고, 놓치면 0 이 아니라 마지막 값을 유지하며, 리셋 뒤 첫 측정은 늘 새 자세다 (이전 에피소드 값이 새지 않는다)
    n = 50000
    env = table_env(n)
    term, params = make_term(env, "model", Err(drop_prob=0.3, settle_steps=1))
    term(env, **params)
    lost = []
    for _ in range(4):
        cube(env)[:, 0] += 0.001
        term(env, **params)
        lost.append(float((~term.valid).float().mean()))
    assert all(abs(x - 0.3) < 0.01 for x in lost), lost
    for settle in (1, 3):
        env = table_env(4)
        term, params = make_term(env, "model", Err(drop_prob=1.0, settle_steps=settle))
        for _ in range(settle):
            term(env, **params)
        last = gt(env).clone()
        for _ in range(5):
            cube(env)[:, 0] += 0.02
            out = term(env, **params)
        torch.testing.assert_close(out, last, atol=0.0, rtol=0.0)  # 정착 창의 마지막 값에 고정 (0 이 아님)
        cube(env)[0] = torch.tensor([0.45, 0.1, 0.021])
        term.reset(torch.tensor([0], dtype=torch.int32))
        out = term(env, **params)
        torch.testing.assert_close(out[0], gt(env)[0], atol=0.0, rtol=0.0)  # 리셋 뒤 첫 측정은 새 자세
        torch.testing.assert_close(out[1:], last[1:], atol=0.0, rtol=0.0)


def test_post_grasp_modes_and_spawn_fall():
    # 낙하 중에는 들림으로 오판하지 않고, 들린 동안 model·gt·hold 가 정의대로 움직이며,
    # 지도형 (drop 1) 은 정착 창의 마지막 값 (k = 9) 에 고정된다
    def run(err):
        env = table_env(3)
        term, params = make_term(env, "model", err)
        b = term._z[:, 0:3] * 0.01  # 이 시험의 치우침 (bias_std 0.01)
        out, p = [], []
        for k in range(30):
            # 0-2 공중 생성 낙하 (z > lift_z 지만 정착 전), 3-14 탁자, 15-21 들림, 22- 다시 내려놓음
            cube(env)[:, 2] = 0.055 - 0.005 * k if k < 3 else (0.10 if 15 <= k < 22 else 0.021)
            if 7 <= k < 15 or k >= 22:
                cube(env)[:, 0] += 0.001  # 정착 창 경계 앞뒤로 밀린다 (지도 출처는 따라가지 못한다)
            out.append(term(env, **params).clone())
            p.append(gt(env).clone())
        return out, p, b

    bias = (0.01,) * 3
    out, p, b = run(Err(bias_std=bias))
    assert all(torch.allclose(out[k] - p[k], b, atol=1e-7) for k in range(30))  # model 은 들려도 같은 치우침
    out, p, b = run(Err(bias_std=bias, post_grasp="gt"))
    assert all(torch.allclose(out[k] - p[k], b, atol=1e-7) for k in range(15))  # 낙하 중 들림 오판 없음
    assert all(torch.equal(out[k], p[k]) for k in range(15, 22))  # gt 는 들린 동안 정답
    assert all(torch.allclose(out[k] - p[k], b, atol=1e-7) for k in range(22, 30))  # 내려놓으면 다시 모형
    out, p, b = run(Err(bias_std=bias, post_grasp="hold"))
    assert all(torch.allclose(out[k], p[14] + b, atol=1e-7) for k in range(15, 22))  # hold 는 들리기 직전 값
    assert all(torch.allclose(out[k] - p[k], b, atol=1e-7) for k in range(22, 30))
    out, p, b = run(Err(bias_std=bias, drop_prob=1.0, post_grasp="gt"))  # 지도 좌표 출처
    assert all(torch.allclose(out[k], p[9] + b, atol=1e-7) for k in range(10, 15))  # 밀려도 k = 9 의 값
    assert all(torch.equal(out[k], p[k]) for k in range(15, 22))
    assert all(torch.allclose(out[k], p[9] + b, atol=1e-7) for k in range(22, 30))  # 내려놓으면 정답이 아니라 고정 값


def test_real_manager_call_order_inference_mode_rng_and_episode_length():
    # 실제 ObservationManager 로 생성 (차원 확인 호출 + reset), env.reset, inference_mode 안 300 step (int32 부분 리셋,
    # 시간 초과 250) 을 돈다. 리셋 뒤 호출 수가 맞고, 리셋한 env 의 고정분만 바뀌고, 전역 RNG 를 건드리지 않고,
    # 상태가 inference 텐서가 되지 않는다. episode_length_buf 를 바꿔 끼워도 (rsl_rl init_at_random_ep_len) 출력이 같다
    n, T = 6, 250

    def run(swap):
        env = table_env(n, layout_seed=5)

        @configclass
        class PolicyCfg(ObservationGroupCfg):
            pos = ObservationTermCfg(
                func=object_position_perceived,
                params={"source": "model", "error": Err(bias_std=(0.01,) * 3, jitter_std=(0.002,) * 3, px_fix=0.2, drop_prob=0.2)},
            )

        @configclass
        class ObsCfg:
            policy: PolicyCfg = PolicyCfg()

        om = ObservationManager(ObsCfg(), env)
        term = om._group_obs_term_cfgs["policy"][0].func
        om.reset(torch.arange(n, dtype=torch.int32))
        outs = [om.compute(update_history=True)["policy"].clone()]
        if swap:
            env.episode_length_buf = torch.randint_like(env.episode_length_buf, high=T)
        since = torch.ones(n, dtype=torch.long)
        clock = torch.zeros(n, dtype=torch.long)
        ok = True
        with torch.inference_mode():
            for step in range(300):
                rng = torch.get_rng_state()
                z_prev = term._z.clone()
                env.episode_length_buf += 1
                clock += 1
                done = (clock >= T) | ((torch.arange(n) == step % n) & (step % 37 == 0))
                ids = done.nonzero().squeeze(-1).int()
                if len(ids):
                    om.reset(ids)
                    env.episode_length_buf[ids] = 0
                    clock[ids.long()] = 0
                    since[ids.long()] = 0
                cube(env)[:] += 0.001
                outs.append(om.compute(update_history=True)["policy"].clone())
                since += 1
                kept = torch.ones(n, dtype=torch.bool)
                kept[ids.long()] = False
                ok &= torch.equal(term._k, since)
                ok &= torch.equal(term._z[kept], z_prev[kept]) and bool((term._z[~kept] != z_prev[~kept]).all())
                ok &= torch.equal(rng, torch.get_rng_state())
        assert ok
        assert not any(t.is_inference() for t in (term._z, term._held, term._k, term.valid))
        om.reset(torch.arange(n, dtype=torch.int32))  # inference_mode 밖 리셋도 된다
        om.compute(update_history=True)
        return torch.stack(outs)

    torch.testing.assert_close(run(False), run(True), atol=0.0, rtol=0.0)


def test_guard_and_config_validation():
    # 같은 step 재계산 경로 (compute_final_obs, recorder 항) 와 잘못된 설정은 model 에서 ValueError, gt 는 상태가 없어 허용
    for kwargs in ({"compute_final_obs": True}, {"recorder_terms": ["obs"]}):
        try:
            make_term(table_env(2, **kwargs), "model", Err())
        except ValueError:
            pass
        else:
            raise AssertionError(f"막지 않았다: {kwargs}")
        make_term(table_env(2, **kwargs), "gt")
    env = table_env(2)
    bad = [
        ("gt", Err()),
        ("model", None),
        ("model", Err(post_grasp="GT")),
        ("model", Err(bias_std=(-0.01, 0.0, 0.0))),
        ("model", Err(jitter_std=(0.01, 0.01))),
        ("model", Err(extr_rot_fixed=(0.0, 0.01))),
        ("model", Err(scale_range=(2.0, 1.0))),
        ("model", Err(scale_range=(-0.5, 1.0))),
        ("model", Err(post_grasp="MIX")),
        ("model", Err(post_grasp="mix", hold_prob=1.5)),
        ("model", Err(drop_prob=1.5)),
        ("model", Err(settle_steps=0)),
    ]
    for source, err in bad:
        try:
            make_term(env, source, err)
        except ValueError:
            continue
        raise AssertionError(f"받아들였다: {source} {err}")
    env.cfg.seed = None
    try:
        make_term(env, "model", Err())
    except ValueError:
        return
    raise AssertionError("seed None 을 받아들였다")


def test_common_random_numbers_and_independent_streams():
    # 같은 seed 면 크기만 2배인 조건의 오차가 정확히 2배이고 (조건끼리 같은 난수), seed 가 다르면 다르다.
    # 다른 env 의 리셋이 step 난수열을 밀지 않고, seed s 의 step 수열과 seed s+1 의 에피소드 수열이 다르다
    env = table_env(1000)
    outs = []
    for seed, scale in ((1, 1.0), (1, 2.0), (2, 1.0)):
        env.cfg.seed = seed
        err = Err(
            bias_std=(0.01 * scale,) * 3,
            jitter_std=(0.01 * scale,) * 3,
            px_fix=0.2 * scale,
            px_jit=0.05 * scale,
            extr_trans_std=0.004 * scale,
            extr_rot_std=0.005 * scale,
        )
        term, params = make_term(env, "model", err)
        outs.append(term(env, **params) - gt(env))
    torch.testing.assert_close(outs[1], 2 * outs[0], atol=6e-7, rtol=1e-5)  # float32 뺄셈 반올림 몇 번
    assert not torch.allclose(outs[2], outs[0])
    env.cfg.seed = 1
    runs = []
    for reset_env0 in (False, True):
        term, params = make_term(env, "model", Err(jitter_std=(0.01,) * 3))
        for k in range(10):
            if reset_env0 and k == 5:
                term.reset(torch.tensor([0], dtype=torch.int32))
            o = term(env, **params)
        runs.append(o[1:] - gt(env)[1:])
    assert torch.equal(runs[0], runs[1])
    env1, env2 = table_env(4, seed=1), table_env(4, seed=2)
    t1, p1 = make_term(env1, "model", Err(jitter_std=(1.0,) * 3))
    t2, p2 = make_term(env2, "model", Err(bias_std=(1.0,) * 3))
    assert not torch.allclose(t1(env1, **p1)[0] - gt(env1)[0], t2(env2, **p2)[0] - gt(env2)[0])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
