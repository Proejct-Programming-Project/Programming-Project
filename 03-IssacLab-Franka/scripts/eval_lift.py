# 학습된 들기 정책을 env 마다 첫 에피소드 한 번씩 돌려 성공률과, 정책이 받은 물체 위치와 정답의 차이를 재는 평가 스크립트
# 실행 (IsaacLab 폴더에서): ./isaaclab.sh -p ../franka_mm_lab/scripts/eval_lift.py --seed 1 --checkpoint <model.pt> --csv <out.csv>
# R1 스윕: --conditions r1|pilot --csv '<dir>/r1_s<seed>_{cond}.csv' 이면 r1_conditions 의 조건을 한 프로세스에서 차례로 돈다
import argparse
import importlib.metadata as metadata
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="FrankaMM-Lift-Cube-ContribEval-v0")
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--csv", required=True, help="env 별 결과 저장 경로 (--conditions 면 {cond} 를 넣는다)")
parser.add_argument("--conditions", choices=("r1", "pilot"), default=None, help="R1 조건 묶음 (scripts/r1_conditions.py)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.conditions and "{cond}" not in args.csv:
    parser.error("--conditions 를 쓰면 --csv 에 {cond} 가 있어야 한다")
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import franka_mm  # noqa: E402, F401
import lift_rollout as lr  # noqa: E402  (scripts 폴더가 sys.path[0])
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa: E402
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg  # noqa: E402

env_cfg = parse_env_cfg(args.task, device="cuda:0", num_envs=args.num_envs)
env_cfg.seed = args.seed
env_cfg.observations.policy.enable_corruption = False
agent_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))
env = RslRlVecEnvWrapper(gym.make(args.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
runner.load(args.checkpoint)
policy = runner.get_inference_policy(device=env.unwrapped.device)

if args.conditions is None:  # R0 와 같은 동작·출력
    res = lr.rollout(env, policy)
    for line in lr.r0_lines(args.task, args.seed, res):
        print(line)
    lr.write_csv(args.csv, res)
    print("EVAL csv", args.csv)
else:
    import r1_conditions  # noqa: E402

    tc = lr.policy_term_cfg(env.unwrapped)
    lr.run_condition(env, policy, tc, "gt", None, args.seed)  # 예열 (버림). G0 도 앞 rollout 뒤 상태에서 시작하게 한다
    first, gt_success = None, {}
    for name, source, err, target in r1_conditions.conditions(args.seed, args.conditions):
        t0 = time.time()
        res = lr.run_condition(env, policy, tc, source, err, args.seed)
        first = first or res
        print(lr.condition_line(name, target, res, first, time.time() - t0))
        lr.write_csv(args.csv.format(cond=name), res, extra=True)
        if source == "gt":
            gt_success[name] = res["success"]
    for line in lr.aa_lines(gt_success):
        print(line)

env.close()
app.close()
