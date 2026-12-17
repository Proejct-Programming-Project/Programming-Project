# rsl_rl 체크포인트 사본을 만들며 행동 분포 std 를 max_std 이하로 자르거나 차원별로 정하는 스크립트 (평균 행동·critic·optimizer 는 그대로, CPU)
# 실행: CUDA_VISIBLE_DEVICES="" ./_isaac_sim/python.sh ../franka_mm_lab/scripts/reset_std.py --src <model.pt> --dst <새 폴더/model.pt> [--max_std 1.0] [--set_std 7=1.0 ...]
import argparse
import math
import os

import torch

parser = argparse.ArgumentParser()
parser.add_argument("--src", required=True)
parser.add_argument("--dst", required=True)
parser.add_argument("--max_std", type=float, default=1.0)
parser.add_argument("--set_std", nargs="*", default=[], help="차원=값. 자르기 뒤에 그 차원 std 를 정한다 (v2c 그리퍼 7=1.0)")
args = parser.parse_args()
if os.path.abspath(args.src) == os.path.abspath(args.dst) or os.path.exists(args.dst):
    raise SystemExit(f"{args.dst} 가 이미 있거나 원본과 같다")
ck = torch.load(args.src, map_location="cpu", weights_only=False)
actor = ck["actor_state_dict"]
if "distribution.std_param" in actor:
    key, before = "distribution.std_param", actor["distribution.std_param"].clone()
    actor[key] = before.clamp(max=args.max_std)
    for kv in args.set_std:
        i, v = kv.split("=")
        actor[key][int(i)] = float(v)
    after = actor[key]
else:
    key, before = "distribution.log_std_param", actor["distribution.log_std_param"].exp()
    actor[key] = actor[key].clamp(max=math.log(args.max_std))
    for kv in args.set_std:
        i, v = kv.split("=")
        actor[key][int(i)] = math.log(float(v))
    after = actor[key].exp()
os.makedirs(os.path.dirname(os.path.abspath(args.dst)), exist_ok=True)
torch.save(ck, args.dst)
print(f"RESET {key} mean {before.mean():.3f} -> {after.mean():.3f} | {[round(v, 3) for v in before.tolist()]} -> {[round(v, 3) for v in after.tolist()]}")
