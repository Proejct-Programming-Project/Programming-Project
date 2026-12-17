# 장면 앱 넘겨받기 core (pick/handoff.py) 가 franka_mm_lab 사본과 같고, Isaac Lab v8 golden 의 core 출력·단계와 보낸 팔·손가락 목표를 그대로 다시 내는지 보는 K0 시험 (직접 실행)
# 실행 (IsaacLab 폴더에서, golden 을 만든 것과 같은 numpy): CUDA_VISIBLE_DEVICES="" ./_isaac_sim/python.sh <isaac_scenes>/pick/tests/test_handoff.py [golden.npz] [policy.npz]
import dataclasses
import json
import os
import sys
import tempfile
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import franka_kin as fk  # noqa: E402
import handoff as ho  # noqa: E402
import pick_policy as pp  # noqa: E402
import pick_scene as ps  # noqa: E402  (Kit 은 함수 안에서만 import 한다)

FRANKA = os.path.expanduser("~/Jazzy/Isaac/franka_mm_lab/source/franka_mm/franka_mm/tasks/lift_ridgeback/handoff.py")
LOGS = os.path.expanduser("~/Jazzy/Isaac/logs/pick")
GOLDEN = sys.argv[1] if len(sys.argv) > 1 else os.path.join(LOGS, "k0/v8/golden_cpu_s7_v8_model7995.npz")
POLICY = sys.argv[2] if len(sys.argv) > 2 else os.path.join(LOGS, "policy/v8_v4d_s1_model7995.npz")
G = np.load(GOLDEN)
V8 = "handoff_cfg" in G.files  # 옛 golden (넘겨받기 없음) 은 사본 비교와 옛 npz 규칙만 본다
OBS_LAST = slice(26, 34)  # 관측의 직전 행동 항 (관절 9 + 속도 9 + 물체 5 + 목표 3 다음)


def golden_cfg():
    return json.loads(str(G["handoff_cfg"]))


def test_same_file_as_franka():
    # 두 저장소가 같은 파일을 쓴다 (계획 설계 1). franka_mm_lab 이 없는 곳에서는 건너뛴다
    if not os.path.exists(FRANKA):
        print(f"  ({FRANKA} 없음, 건너뜀)")
        return
    with open(os.path.join(HERE, "..", "handoff.py"), "rb") as a, open(FRANKA, "rb") as b:
        assert a.read() == b.read(), "pick/handoff.py 가 franka_mm_lab 사본과 다르다 (cp 로 다시 맞춘다)"


def test_core_fk_matches_scene_kin_and_golden():
    # K0 FK 대조. core FK (env 묶음) 가 장면 앱 기구학 (franka_kin.chain, 같은 수정 DH) 과 프레임 10개 모두 같고 (무작위 관절 200),
    # golden 이 기록한 Isaac 손 자세 (link0 기준으로 바꾼 정답) 와 0.01 mm·0.001° 안이다 (12-09 측정 0.0004 mm·0.00003°)
    Q = fk.Q_LO + (fk.Q_HI - fk.Q_LO) * np.random.default_rng(0).random((200, 7))
    batch = ho.chain(Q)
    worst = max(float(np.abs(b[i] - s).max()) for i, q in enumerate(Q) for b, s in zip(batch, fk.chain(q)))
    assert len(batch) == len(fk.chain(Q[0])) == 10 and worst < 1e-12, worst
    if "state_hand_pos" not in G.files:
        print(f"  core 대 franka_kin 최대 차 {worst:.1e} (손 자세 없는 golden, golden 대조 건너뜀)")
        return
    def unit(q):  # float32 기록 쿼터니언은 크기가 1 에서 ~1e-7 벗어난다 (그대로 쓰면 1 근처 arccos 가 0.035° 로 키운다)
        q = np.asarray(q, dtype=np.float64)
        return q / np.linalg.norm(q)

    dp, da = 0.0, 0.0
    for t in range(len(G["obs"])):
        R0 = pp.quat_matrix(unit(G["state_link0_quat_xyzw"][t]))
        p = R0.T @ (G["state_hand_pos"][t] - G["state_link0_pos"][t])
        R = R0.T @ pp.quat_matrix(unit(G["state_hand_quat_xyzw"][t]))
        H = ho.chain(G["state_joint_pos"][t][3:10][None])[-2][0]  # panda_hand (가상 base 3 다음 팔 7)
        E = H[:3, :3].T @ R
        sin = np.linalg.norm([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]]) / 2.0
        dp = max(dp, float(np.linalg.norm(H[:3, 3] - p)))
        da = max(da, float(np.degrees(np.arctan2(sin, (np.trace(E) - 1.0) / 2.0))))  # 작은 각에서 안정한 회전 차
    print(f"  core 대 franka_kin 최대 차 {worst:.1e}, golden 손 자세 대비 {1000 * dp:.4f} mm·{da:.5f}° ({len(G['obs'])} step)")
    assert dp < 1e-5 and da < 1e-3


def test_golden_core_replay():
    # K0. golden 관측·정책 출력 (float32 기록 → float64, Isaac Lab 어댑터와 같은 변환) 을 golden 주기의 core 에 차례로 넣으면
    # 매 step core 출력이 golden handoff_act 와 1e-6 안이고 단계가 같다. 보낸 행동 (자름) 은 golden action_clipped 다
    if not V8:
        print("  (넘겨받기 없는 golden, 건너뜀)")
        return
    cfg = golden_cfg()
    assert abs(cfg["dt"] - float(G["step_dt"])) < 1e-12
    core = ho.Handoff(1, ho.HandoffCfg(**cfg))
    worst, bad, flow = 0.0, [], []
    for t, (o, r) in enumerate(zip(G["obs"], G["action_raw"])):
        a = core(o[None].astype(np.float64), r[None].astype(np.float64))[0]
        worst = max(worst, float(np.abs(a - G["handoff_act"][t]).max()))
        ph = int(core.phase[0])
        bad += [t] if ph != int(G["handoff_phase"][t]) else []
        flow += [(t, ph)] if not flow or flow[-1][1] != ph else []
    print(f"  core 재생 {len(G['obs'])} step 최대 차 {worst:.1e}, 단계 다른 step {len(bad)} {bad[:5]}, 단계 흐름 (step, 단계) {flow}")
    assert worst <= 1e-6 and not bad
    assert np.abs(np.clip(G["handoff_act"], -pp.CLIP_ACTIONS, pp.CLIP_ACTIONS) - G["action_clipped"]).max() < 1e-6


class GoldenWorld:
    """policy_step 이 부르는 world 메서드만. 관측은 golden 기록을 돌려주며 넘겨받은 직전 행동이 관측의 직전 행동 항과 같은지 보고,
    보낸 목표를 모은다 (잠금·가속 한계가 없는 v8 정책은 큐브·손 자세를 묻지 않는다)."""

    def __init__(self):
        self.t, self.sent, self.last_err = 0, [], 0.0

    def obs(self, goal, last, perc):
        self.last_err = max(self.last_err, float(np.abs(np.asarray(last) - G["obs"][self.t][OBS_LAST]).max()))
        return G["obs"][self.t]

    def set_targets(self, targets):
        self.sent.append(np.array(targets, dtype=np.float64))


def test_scene_policy_step_matches_golden():
    # K0. 장면 앱 policy_step (관측 → 정책 → core → process_action → 보낸 목표) 을 golden 관측으로 돌리면 보낸 팔·손가락 목표가
    # Isaac Lab 팔·그리퍼 항이 낸 목표 (golden arm_target·finger_target) 와 같고, 다음 관측의 직전 행동 = 보낸 행동 (자름) 이다.
    # 정책은 golden 정책 출력을 그대로 돌려준다 (MLP 동일성은 test_pick_policy 가 본다). core·그리퍼는 정책 npz 로 만든다 (주기만 golden)
    if not V8:
        print("  (넘겨받기 없는 golden, 건너뜀)")
        return
    pol = pp.MLPPolicy(POLICY)
    core, grip = pol.new_handoff(float(G["step_dt"])), pol.new_gripper()
    world, last, phases, raws = GoldenWorld(), np.zeros(pp.ACT_DIM), [], []
    recorded = iter(G["action_raw"])
    for t in range(len(G["obs"])):
        world.t = t
        _, raw, last, targets = ps.policy_step(world, lambda o: next(recorded).astype(np.float64), None, last, grip=grip, core=core)
        phases.append(int(core.phase[0]))
        raws.append(raw)
    sent = np.stack(world.sent)
    d_arm, d_fin = np.abs(sent[:, :7] - G["arm_target"]).max(), np.abs(sent[:, 7:] - G["finger_target"]).max()
    print(f"  보낸 목표 차 팔 {d_arm:.1e} rad, 손가락 {d_fin:.1e} m, 직전 행동 항 차 {world.last_err:.1e}")
    assert phases == [int(p) for p in G["handoff_phase"]]
    assert np.array_equal(np.stack(raws), G["action_raw"].astype(np.float64))  # 반환하는 정책 출력은 core 전 값 (J2)
    assert d_arm < 1e-5 and d_fin < 1e-6 and world.last_err < 1e-6


def test_policy_new_handoff():
    # 정책 npz 의 넘겨받기 상수 = golden 상수 (같은 export). 장면 앱 core 는 dt 만 장면 주기이고 나머지는 같다. 옛 npz 는 None
    pol = pp.MLPPolicy(POLICY)
    if not V8:
        assert pol.handoff_cfg is None and pol.new_handoff(ps.sb.DT) is None and ps.new_handoff(pol) is None
        return
    cfg = golden_cfg()
    assert pol.handoff_cfg == cfg
    core = ps.new_handoff(pol)
    assert isinstance(core, ho.Handoff) and core.n == 1 and core.cfg.dt == ps.sb.DT == 1.0 / 60.0
    assert dataclasses.replace(core.cfg, dt=cfg["dt"]) == ho.HandoffCfg(**cfg)
    assert ps.new_handoff(object()) is None  # 시험용 정책 객체
    w = dict(np.load(POLICY))
    w.pop("handoff_cfg")
    with tempfile.TemporaryDirectory() as d:
        old = os.path.join(d, "old.npz")
        np.savez(old, **w)
        assert pp.MLPPolicy(old).handoff_cfg is None and pp.MLPPolicy(old).new_handoff(ps.sb.DT) is None
        bad = os.path.join(d, "bad.npz")  # 다른 판 core 의 상수 이름은 받지 않는다
        np.savez(bad, **w, handoff_cfg=np.array(json.dumps({**cfg, "no_such_constant": 1.0})))
        try:
            pp.MLPPolicy(bad).new_handoff(ps.sb.DT)
            raise AssertionError("모르는 상수가 있으면 멈춰야 한다")
        except TypeError:
            pass


def test_use_policy_finger_force():
    # 시나리오 policy.finger_force 가 있으면 'lab' 게인의 손가락 effort 만 그 값이고 (손가락 강성·감쇠와 팔은 그대로), 없으면 정책 npz 값이다.
    # 장면 물리에서 70 N 으로 계속 닫으면 손가락이 큐브로 파고들어 v8 장면 사본은 20 N 을 쓴다 (12-09 M9, 사용자 결정 '장면만 20 N')
    pol = pp.MLPPolicy(POLICY)
    w = types.SimpleNamespace(lab_gains=tuple(g.copy() for g in ps.LAB_GAINS), gain_mode="lab")
    assert ps.PickWorld.use_policy(w, pol) is pol and w.gain_mode is None  # 다음 set_gains 가 새 값을 넣는다
    first = [g.copy() for g in w.lab_gains]
    assert all(np.all(g[0, 7:] == v) for g, v in zip(first, pol.finger_gains))
    w.gain_mode = "lab"
    ps.PickWorld.use_policy(w, pol, 20.0)
    k, d, e = w.lab_gains
    assert np.all(e[0, 7:] == 20.0) and np.array_equal(e[0, :7], ps.LAB_GAINS[2][0, :7]) and w.gain_mode is None
    assert np.array_equal(k, first[0]) and np.array_equal(d, first[1])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
