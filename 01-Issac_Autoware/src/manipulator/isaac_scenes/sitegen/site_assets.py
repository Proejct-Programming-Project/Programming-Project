# 부지에 쓸 NVIDIA 에셋 (나무·덤불·벤치·재질) 을 S3 에서 경로 구조 그대로 받고, USD·MDL 의존 (MDL·텍스처) 을 따라가 마저 받는다 (Kit 없음)
"""실행: CUDA_VISIBLE_DEVICES="" ~/Jazzy/Isaac/IsaacSim_6.1.0/python.sh sitegen/site_assets.py --config config/site/hospital_site.yaml

받는 곳은 설정 assets.root (git 밖) 이고, 상대 경로는 assets.url 아래와 같다. 이미 있는 파일은 건너뛴다.
- 시작 목록: 나무·덤불 종 (scatter.*.species 의 이름 → assets.trees|shrubs/<이름>.usd), 벤치, 재질 MDL, 실내 소품 (interior.assets).
  --extra 를 주면 그 상대 경로들만 받는다 (예: 장애물 촬영의 사람 자산 Isaac/People/Characters/...). 보고서는 --report 이름으로 쓴다.
- USD: UsdUtils.ComputeAllDependencies 의 미해결 경로를 같은 상대 위치에서 받는다 (서브레이어·참조·MDL·텍스처).
- MDL: 파일 안의 "....png|jpg|exr|hdr|tga" 상대 경로와 상대 .mdl import 를 받는다 (::nvidia::core_definitions 같은 내장은 로컬).
받은 파일은 데이터로만 다룬다 (실행하지 않는다).
"""
import argparse
import json
import os
import re
import time
import urllib.request

import yaml

TEX = re.compile(r'"([^"]+\.(?:png|jpg|jpeg|exr|hdr|tga|tif))"', re.I)
IMPORT = re.compile(r'^\s*import\s+([.\w:/]+)::', re.M)
USING = re.compile(r'^\s*using\s+([.\w:/]+)\s+import', re.M)  # 'using .::OmniUe4Base import *;' (병원 소품 재질)


def fetch(url, dst, retries=3):
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return "있음"
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    for k in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r, open(dst + ".part", "wb") as f:
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
            os.replace(dst + ".part", dst)
            return "받음"
        except Exception as e:  # noqa: BLE001
            if getattr(e, "code", None) == 404:
                return "없음(404)"
            time.sleep(2 * (k + 1))
    return "실패"


def rel_norm(base_rel, ref):
    """base_rel 파일 (루트 상대) 에서 본 상대 참조 ref 의 루트 상대 경로."""
    return os.path.normpath(os.path.join(os.path.dirname(base_rel), ref)).replace(os.sep, "/")


def main():
    from pxr import UsdUtils

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--extra", nargs="*", default=None, help="이 상대 경로들만 받는다 (의존은 똑같이 따라감)")
    ap.add_argument("--report", default="download_report.json", help="assets.root 아래 보고서 파일 이름")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    ac, sc = cfg["assets"], cfg["scatter"]
    root, url = os.path.expanduser(ac["root"]), ac["url"].rstrip("/")
    todo = [f"{ac['trees']}/{n}.usd" for n in sc["trees"]["species"]]
    todo += [f"{ac['shrubs']}/{n}.usd" for n in sc["shrubs"]["species"]]
    todo += [ac["bench"]] + [m[0] for m in ac["materials"].values()]
    todo += list(cfg.get("interior", {}).get("assets", {}).values())  # 실내 소품 (병원 소품·상업 가구)
    if args.extra is not None:
        todo = list(args.extra)
    seen, log, t0 = set(), {}, time.time()
    while todo:
        rel = todo.pop(0)
        if rel in seen or rel.startswith(".."):
            continue
        seen.add(rel)
        dst = os.path.join(root, rel)
        st = fetch(f"{url}/{rel}", dst)
        log[rel] = st
        if not os.path.exists(dst):
            continue
        if rel.endswith((".usd", ".usda", ".usdc")):
            try:
                _, _, unresolved = UsdUtils.ComputeAllDependencies(dst)
            except Exception as e:  # noqa: BLE001
                log[rel] += f" (의존 계산 실패 {e})"
                continue
            for u in unresolved:
                u = str(u)
                if u.startswith(root):
                    todo.append(os.path.relpath(u, root).replace(os.sep, "/"))
        elif rel.endswith(".mdl"):
            txt = open(dst, errors="replace").read()
            todo += [rel_norm(rel, t) for t in TEX.findall(txt) if not t.startswith(("/", "http"))]
            todo += [rel_norm(rel, m.replace("::", "/").lstrip("./") + ".mdl") for m in IMPORT.findall(txt) + USING.findall(txt)
                     if m.startswith(".")]  # 상대 모듈 import·using 만
    size = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(root) for f in fs)
    rep = {"files": len(log), "받음": sum(v.startswith("받음") for v in log.values()),
           "있음": sum(v.startswith("있음") for v in log.values()),
           "문제": {k: v for k, v in log.items() if not v.startswith(("받음", "있음"))},
           "size_mb": round(size / 1e6, 1), "seconds": round(time.time() - t0, 1)}
    with open(os.path.join(root, args.report), "w") as f:
        json.dump({"report": rep, "files": log}, f, indent=1, ensure_ascii=False)
    print(json.dumps(rep, ensure_ascii=False))


if __name__ == "__main__":
    main()
