# 정량지표 v1 판정 결과 (kpi_run.json·kpi.json) 를 ML_Platform MLflow 에 기록하는 도구 (mlflow venv 로 실행, repo 안으로 옮겨 git 좌표를 박음)
"""정량지표 v1 → ML_Platform MLflow (규약은 ml-platform 스킬).

사용:
  ~/Jazzy/Isaac/venvs/mlflow/bin/python autoware_isaac_interface/tools/kpi_mlflow.py run <판 폴더> [--dry-run]
  ~/Jazzy/Isaac/venvs/mlflow/bin/python autoware_isaac_interface/tools/kpi_mlflow.py campaign <캠페인 폴더> [--dry-run]

- 한 run 에 평가 하나다. 판마다 run 'kpi_v1/<판 폴더 이름>', 캠페인 집계 run 'kpi_v1/campaign' 이다. experiment·project 태그는 project-issac 이다.
- run_type eval, 메트릭 score (판은 그 판 물건 성공률, 캠페인은 S1). git_commit 은 판을 돌린 코드다 (isaac/cmd.txt 의 rev 를 40자리로).
- HF 에 올리지 않는다 (사용자 결정 2026-12-06 "올리진 말고"). model_source 는 path: 이고 정책·시나리오는 sha256 태그로 남겨
  hf_* 태그가 없다 (규약 검사 '데이터 좌표 없음' 미통과를 감수하고 notes 에 적는다).
- 아티팩트는 kpi_run.json (판), kpi.json·kpi.md (캠페인) 만 올린다 (파일당 10 MB 이하). 영상·frames 는 로컬 logs 에 둔다.
- 폴더에 mlflow_run.txt (run id) 가 있으면 다시 올리지 않는다. 기록 뒤 서버에서 run 을 다시 읽어 필수 태그·score 를 확인한다.
"""
import argparse
import hashlib
import json
import os
import platform
import re
import socket
import subprocess
import sys

TRACKING = "http://localhost:5000"
EXPERIMENT = PROJECT = "project-issac"
KPI_VERSION = "v1"
NOTES = ("정량지표 v1 배달 기준선 (정답 측위·정답 자세 도킹·omni 계획, 마스트·앱 녹화 없음). "
         "HF 미업로드 (사용자 결정 2026-12-06), 좌표는 path·sha256")
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # src/manipulator (git 저장소 안)
DEFINITION = os.path.join(REPO, "autoware_isaac_interface", "config", "kpi", "kpi_v1.yaml")
ARTIFACT_MAX = 10 * 1024 * 1024
REQUIRED_TAGS = ("run_type", "git_commit", "model_source", "project")


def sh(*cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def sha256(path):
    try:
        h = hashlib.sha256()
        with open(os.path.expanduser(path), "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
        return h.hexdigest()
    except OSError:
        return "없음"


def read(path):
    try:
        with open(path, errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def flat(d, prefix=""):
    """중첩 사전 → 'a.b.c' 키의 params (리스트는 JSON 문자열)."""
    out = {}
    for k, v in (d or {}).items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flat(v, key + "."))
        else:
            out[key] = json.dumps(v, ensure_ascii=False) if isinstance(v, (list, tuple)) else v
    return out


def env_tags():
    """환경 태그. 수집에 실패해도 예외를 던지지 않는다."""
    t = {"env.host": socket.gethostname(), "env.os": platform.platform(), "env.ros": os.environ.get("ROS_DISTRO") or "jazzy"}
    gpu = sh("nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader").splitlines()
    if gpu:
        t["env.gpu"], t["env.gpu_count"] = gpu[0].split(",")[0].strip(), str(len(gpu))
        t["env.driver"] = gpu[0].split(",")[-1].strip()
    cuda = re.search(r"CUDA Version: ([\d.]+)", sh("nvidia-smi"))
    if cuda:
        t["env.cuda"] = cuda.group(1)
    isaac = re.search(r"IsaacSim_([\d.]+)", read(os.path.expanduser("~/Jazzy/Isaac/logs/site/1107_rooms/run_isaac.sh")))
    if isaac:
        t["env.isaac_sim"] = isaac.group(1)
    return {k: v for k, v in t.items() if v}


def run_git(run_dir):
    """판 isaac/cmd.txt 의 'git: <rev> (변경 파일 N개)' → (40자리 commit, 변경 파일 수)."""
    m = re.search(r"^git: (\w+) \(변경 파일 (\d+)개\)", read(os.path.join(run_dir, "isaac", "cmd.txt")), re.M)
    if not m:
        return "", None
    return sh("git", "-C", REPO, "rev-parse", m.group(1)), int(m.group(2))


def definition_params():
    import yaml
    with open(DEFINITION) as f:
        d = yaml.safe_load(f)
    s1 = d["system"]["S1"]
    return {"kpi.version": d["version"], "kpi.place_tol_m": s1["place_tol_m"], "kpi.s1_target": f"{s1['target']['ok']}/{s1['target']['n']}",
            "kpi.ci": f"{s1['ci']['method']} {s1['ci']['conf']}", "kpi.mission_timeout_s": d["rules"]["mission_timeout_s"],
            "kpi.valid_scene_rc": json.dumps(d["rules"]["valid_scene_rc"]), **flat(d["campaign"], "campaign.")}


def scenario_coords(path):
    """시나리오 yaml → (params, 정책 npz 경로, 좌표 태그)."""
    import yaml
    path = os.path.expanduser(path or "")
    with open(path) as f:
        sc = yaml.safe_load(f)
    npz = sc["policy"]["npz"]
    tags = {"scenario": os.path.basename(path), "scenario_sha256": sha256(path), "model_source": f"path:{npz}", "policy_sha256": sha256(npz)}
    return flat(sc, "scenario."), tags


def metrics_of(d, keys, prefix=""):
    out = {}
    for k in keys:
        v = d.get(k)
        if isinstance(v, bool):
            v = int(v)
        if isinstance(v, (int, float)):
            out[prefix + k] = float(v)
    return out


def record(name, tags, params, metrics, artifacts, folder, dry):
    print(f"[kpi_mlflow] run {name}\n  태그 {json.dumps(tags, ensure_ascii=False)}\n  params {len(params)}개, metrics {json.dumps(metrics)}\n"
          f"  아티팩트 {[os.path.basename(a) for a in artifacts]}", flush=True)
    for a in artifacts:
        if os.path.getsize(a) > ARTIFACT_MAX:
            raise SystemExit(f"아티팩트 {a} 가 10 MB 를 넘는다 (규약)")
    if dry:
        print("[kpi_mlflow] --dry-run: 서버에 올리지 않는다", flush=True)
        return None
    import mlflow
    mlflow.set_tracking_uri(TRACKING)
    exp = mlflow.set_experiment(EXPERIMENT)
    os.chdir(REPO)  # MLflow 는 cwd 의 git 을 mlflow.source.git.commit 에 자동으로 박는다
    with mlflow.start_run(run_name=name) as run:
        mlflow.set_tags(tags)
        mlflow.set_tag("mlflow.source.git.commit", tags["git_commit"])  # 기록 때 HEAD 가 아니라 판을 돌린 코드
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        for a in artifacts:
            mlflow.log_artifact(a)
    rid = run.info.run_id
    with open(os.path.join(folder, "mlflow_run.txt"), "w") as f:
        f.write(rid + "\n")
    check(rid, exp.experiment_id)
    return rid


def check(rid, exp_id):
    """서버에서 run 을 다시 읽어 규약 필수 태그·score 를 확인한다."""
    from mlflow import MlflowClient
    r = MlflowClient(TRACKING).get_run(rid)
    miss = [k for k in REQUIRED_TAGS if not r.data.tags.get(k)]
    if len(r.data.tags.get("git_commit", "")) != 40:
        miss.append("git_commit 40자리")
    if r.data.tags.get("mlflow.source.git.commit") != r.data.tags.get("git_commit"):
        miss.append("mlflow.source.git.commit = git_commit")
    if "score" not in r.data.metrics:
        miss.append("metric score")
    print(f"[kpi_mlflow] 서버 확인 {'통과' if not miss else '빠짐 ' + str(miss)} (hf_* 없음은 사용자 결정): "
          f"{TRACKING}/#/experiments/{exp_id}/runs/{rid}", flush=True)
    if miss:
        raise SystemExit(2)


def cmd_run(run_dir, dry):
    run_dir = os.path.abspath(run_dir)
    if os.path.exists(os.path.join(run_dir, "mlflow_run.txt")) and not dry:
        print(f"[kpi_mlflow] 이미 기록됨 ({read(os.path.join(run_dir, 'mlflow_run.txt')).strip()}), 건너뜀", flush=True)
        return
    kr_path = os.path.join(run_dir, "kpi_run.json")
    with open(kr_path) as f:
        kr = json.load(f)
    commit, dirty = run_git(run_dir)
    if len(commit) != 40:
        raise SystemExit(f"판 git rev 를 40자리로 못 풀었다 ({commit!r})")
    sc_params, coords = scenario_coords(kr["scenario"])
    cmd_txt = read(os.path.join(run_dir, "isaac", "cmd.txt"))
    runner = read(os.path.join(run_dir, "runner_cmd.txt")).strip()
    elapsed = re.search(r"^elapsed_s (\d+)", cmd_txt, re.M)
    notes = NOTES + (f". 판 시작 때 변경 파일 {dirty}개 (dirty)" if dirty else "") + ("" if kr["valid"] else f". 무효 판: {kr['invalid_reason']}")
    tags = {"run_type": "eval", "git_commit": commit, **coords, "project": PROJECT, "kpi_version": KPI_VERSION,
            "seed": str(kr["seed"]), "campaign": os.path.basename(os.path.dirname(run_dir)), "valid": str(kr["valid"]).lower(),
            "entrypoint": (runner.split() or ["run_deliver.sh"])[0], "cmd": runner or (re.search(r"^cmd: (.*)$", cmd_txt, re.M) or [""])[0],
            "duration_sec": elapsed.group(1) if elapsed else "", "notes": notes, **env_tags()}
    tags = {k: v for k, v in tags.items() if v != ""}
    m = {"score": kr["items_ok"] / kr["items_total"] if kr["items_total"] else 0.0,
         **metrics_of(kr, ("items_ok", "items_total", "items_own_ok", "placed", "valid", "mission_timeout", "sim_s", "per_item_s",
                           "place_err_max_m", "retries", "leg_dist_max_m", "leg_heading_max_deg", "scene_rc")),
         **metrics_of(kr["safety"], ("mrm", "drops", "events")), "faults": float(len(kr["safety"]["faults"])),
         **{f"seg_{k}_s": float(v) for k, v in kr["segments"].items()}}
    record(f"kpi_v1/{os.path.basename(run_dir)}", tags, {**sc_params, **definition_params()}, m, [kr_path], run_dir, dry)


def cmd_campaign(camp, dry):
    camp = os.path.abspath(camp)
    if os.path.exists(os.path.join(camp, "mlflow_run.txt")) and not dry:
        print(f"[kpi_mlflow] 이미 기록됨 ({read(os.path.join(camp, 'mlflow_run.txt')).strip()}), 건너뜀", flush=True)
        return
    with open(os.path.join(camp, "kpi.json")) as f:
        c = json.load(f)
    used = [r for r in c["runs"] if r["valid"]]
    commits = sorted({run_git(r["run_dir"])[0] for r in c["runs"]})
    if not used or len(commits) != 1 or len(commits[0]) != 40:
        raise SystemExit(f"캠페인 판들의 git commit 이 하나가 아니다 ({commits}) — 사람이 확인")
    scns = sorted({json.load(open(os.path.join(r["run_dir"], "kpi_run.json")))["scenario"] for r in used})
    if len(scns) != 1:
        raise SystemExit(f"캠페인 판들의 시나리오가 하나가 아니다 ({scns})")
    sc_params, coords = scenario_coords(scns[0])
    child = {os.path.basename(r["run_dir"]): read(os.path.join(r["run_dir"], "mlflow_run.txt")).strip() for r in c["runs"]}
    s1, s2, s3, dg = c["S1"], c["S2"], c["S3"], c["diag"]
    verdict = {None: "pending", True: "pass", False: "fail"}
    tags = {"run_type": "eval", "git_commit": commits[0], **coords, "project": PROJECT, "kpi_version": KPI_VERSION,
            "campaign": os.path.basename(camp), "s1_pass": verdict[s1["pass"]], "s3_pass": verdict[s3["pass"]],
            "seeds": json.dumps(sorted({r["seed"] for r in used if r["seed"] is not None})), "child_runs": json.dumps(child),
            "entrypoint": "logs/kpi1206/run_campaign.sh", "cmd": f"kpi_judge --campaign-out {camp}", "notes": NOTES, **env_tags()}
    m = {"score": s1["rate"] if s1["rate"] is not None else 0.0, "s1_ok": s1["ok"], "s1_n": s1["n"], "s1_ci_lo": s1["ci95"][0],
         "s1_ci_hi": s1["ci95"][1], "s1_own_ok": s1["own_ok"], **metrics_of(s2, ("per_item_s", "run_per_item_median_s", "run_per_item_p95_s"), "s2_"),
         **{f"s2_seg_{k}_s": float(v) for k, v in s2["segments_per_item_s"].items() if v is not None},
         **metrics_of(s3, ("mrm", "drops", "faults", "events"), "s3_"), **metrics_of(c, ("runs_used", "runs_invalid", "runs_duplicate")),
         **metrics_of(dg, dg.keys(), "diag_")}
    if s1["pass"] is not None:
        m["s1_pass"] = float(s1["pass"])
    record("kpi_v1/campaign", tags, {**sc_params, **definition_params()}, m,
           [os.path.join(camp, "kpi.json"), os.path.join(camp, "kpi.md")], camp, dry)


def main():
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("run", "campaign"))
    ap.add_argument("folder")
    ap.add_argument("--dry-run", action="store_true", help="올릴 태그·params·metrics 를 보여 주기만 한다")
    a = ap.parse_args()
    (cmd_run if a.what == "run" else cmd_campaign)(a.folder, a.dry_run)


if __name__ == "__main__":
    sys.exit(main())
