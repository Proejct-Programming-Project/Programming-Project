# 배달 판 로그 (deliver.json·autoware.log·mission.log·isaac/cmd.txt) 를 정량지표 v1 (S1 임무 성공률·S2 물건당 시간·S3 안전 사건) 로 판정하는 도구 (ROS 없음)
"""정량지표 v1 판정 (계획 2026-12-06, 정의서 config/kpi/kpi_v1.yaml, 판정 기준은 결과 전에 고정).

판 하나 (logs/deliver/run_deliver.sh 판 폴더) → <판>/kpi_run.json. 판 여러 개 (캠페인) → --campaign-out 폴더의 kpi.json·kpi.md.

- S1 물건 성공. 시나리오 계획 물건마다, 목적지 탁자에 놓였고 (place.placed) 놓기 오차 ≤ 0.025 m 이며 그 판에 안전 사건
  (MRM·떨어뜨림·FAULT) 이 없다. MRM 은 시각을 물건에 나누지 않고 그 판 물건 모두를 실패로 센다 (보수적). 분모는 계획 물건 수다
  (시작 실패로 deliveries 가 비어도).
- S3 안전 사건. MRM 은 autoware.log 의 goal_web 준비 줄 뒤 'NORMAL -> MRM_OPERATING' 수다 (기동 때 한 번은 그 줄 전에 찍힌다).
  떨어뜨림은 skip 사유 ('칸에서 빠짐'·'꺼낸 뒤 놓침'·'운반 중 떨어뜨림'), FAULT 는 팔 동작 결과 사유가 station_fsm 의 FAULT 사유
  (회전·이동·되접기 시간 초과, 탁자에 너무 가까움) 인 것이다. 충돌은 배달 장면에 감지 장치가 없어 재지 않는다.
- 유효 판. 장면 앱 준비·Autoware 지도 적재·goal_web 웹 서버가 됐고 장면 앱 rc ∈ {0, 143} (정상 정리는 TERM 143) 이다. 아니면 무효
  (실행기 문제, 같은 seed 로 다시 돈다).
- 임무 시간 상한 (run_deliver.sh --mission-timeout 이 판 폴더에 mission_timeout 을 남김) 에 걸렸어도 장면 앱이 정상 정리됐으면 유효하고,
  남은 물건은 실패다. 그때는 임무가 KILL 되어 deliver.json 이 없을 수 있어 mission.log 의 '배달 완료' 줄로 놓인 물건을 되살린다.
- S2 물건당 시간 = 판 sim_s / 놓은 물건 수. 이벤트 t_sim 으로 주행 (go → arrive)·집기·싣기·꺼내기·놓기 ({op}_start → {op}_end) 를 나눈다.
"""
import argparse
import json
import os
import re
import statistics

from scipy.stats import beta

PLACE_TOL_M = 0.025  # 12-02 K4 판정에서 고정한 놓기 오차 (장면의 placed 는 3 cm·10° 라 따로 적용)
S1_TARGET = (57, 60)  # 사용자 결정 2026-12-06 (95%, 물건 60개)
CONF = 0.95
VALID_RC = (0, 143)
FAULT_REASONS = ("회전 시간 초과", "탁자에 너무 가까움", "이동 시간 초과", "되접기 시간 초과")  # isaac_scenes/pick/station_fsm._fault
DROP_SKIPS = ("칸에서 빠짐", "꺼낸 뒤 놓침", "운반 중 떨어뜨림")  # deliver_mission skip 사유
OPS = ("pick", "load", "unload", "place")
SCENE_READY = "[deliver_scene] ready"
MAP_READY = "Succeeded to load lanelet2_map"
WEB_READY = "[goal_web]: 목적지 웹 페이지"
WEB_FAIL = "[goal_web]: 웹 서버를"  # "웹 서버를 host:port 에 띄우지 못했다" (포트 충돌)
MRM_LINE = "NORMAL -> MRM_OPERATING"
DONE_RE = re.compile(r"\[deliver\] (\d+)/(\d+) 큐브 (\d+) → (.+?) 배달 완료 \(오차 ([^ )]+) m\)")
SEED_RE = re.compile(r"--seed (\d+)")
SCENARIO_RE = re.compile(r"--scenario (\S+)")


def clopper_pearson(x, n, conf=CONF):
    """이항 x/n 의 양측 정확 (Clopper-Pearson) 신뢰구간 (lo, hi)."""
    if n <= 0:
        return 0.0, 1.0
    a = 1.0 - conf
    lo = 0.0 if x <= 0 else float(beta.ppf(a / 2, x, n - x + 1))
    hi = 1.0 if x >= n else float(beta.ppf(1 - a / 2, x + 1, n - x))
    return lo, hi


def _read(path):
    try:
        with open(path, errors="replace") as f:
            return f.read()
    except OSError:
        return None


def _load_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def scene_cmd(run_dir):
    """isaac/cmd.txt → (rc 또는 None, seed 또는 None, 시나리오 경로 또는 None, git rev 줄)."""
    txt = _read(os.path.join(run_dir, "isaac", "cmd.txt")) or ""
    rc = re.search(r"^rc (-?\d+)", txt, re.M)
    seed = SEED_RE.search(txt)
    scn = SCENARIO_RE.search(txt)
    git = re.search(r"^git: (.*)$", txt, re.M)
    return (int(rc.group(1)) if rc else None, int(seed.group(1)) if seed else None,
            scn.group(1) if scn else None, git.group(1) if git else None)


def validity(run_dir, rc):
    """(유효, 사유). 실행기 문제 (장면 앱·Autoware·포트·장면 rc) 면 무효."""
    run_log = _read(os.path.join(run_dir, "isaac", "run.log")) or ""
    aw = _read(os.path.join(run_dir, "autoware.log")) or ""
    if SCENE_READY not in run_log:
        return False, "장면 앱 준비 안 됨"
    if MAP_READY not in aw:
        return False, "Autoware 지도 적재 안 됨"
    if WEB_FAIL in aw:
        return False, "goal_web 포트 충돌"
    if rc is None:
        return False, "장면 앱 rc 없음 (판이 안 끝났거나 실행기가 비정상 종료)"
    if rc not in VALID_RC:
        return False, f"장면 앱 rc {rc} (124 timeout, 137 KILL, 그 밖은 크래시)"
    return True, ""


def mrm_count(aw_text):
    """goal_web 준비 줄 뒤 'NORMAL -> MRM_OPERATING' 수와, 그 줄 전에 기동 MRM 이 찍혔는지. 준비 줄이 없으면 (None, False)."""
    k = aw_text.find(WEB_READY)
    if k < 0:
        return None, False
    return aw_text[k:].count(MRM_LINE), MRM_LINE in aw_text[:k]


def plan_count(rep, scenario_path, default=3):
    """계획 물건 수. deliver.json plan → 시나리오 yaml deliveries → default."""
    if rep and rep.get("plan"):
        return len(rep["plan"])
    if scenario_path:
        try:
            import yaml
            with open(os.path.expanduser(scenario_path)) as f:
                return len(yaml.safe_load(f).get("deliveries") or []) or default
        except (OSError, ValueError, AttributeError):
            pass
    return default


def fault_reasons(rec):
    """물건 기록의 팔 동작 결과 가운데 FAULT 사유."""
    out = []
    for op in OPS:
        reason = str((rec.get(op) or {}).get("reason") or "")
        if reason.startswith(FAULT_REASONS):
            out.append(f"{op}: {reason}")
    return out


def item_rows(rep, n):
    """계획 물건 i = 1..n 마다 행. 기록이 없는 물건 (앞에서 임무가 끝남) 은 recorded False 다."""
    recs = {int(d["i"]): d for d in (rep or {}).get("deliveries") or [] if d.get("i") is not None}
    rows = []
    for i in range(1, n + 1):
        d = recs.get(i, {})
        pick, load, unload, place = ((d.get(k) or {}) for k in OPS)
        skip = d.get("skip")
        rows.append({
            "i": i, "cube": d.get("cube"), "to": d.get("to"), "slot": d.get("slot"), "recorded": bool(d),
            "picked": bool(pick.get("ok")), "pick_retries": int(pick.get("retries") or 0),
            "loaded": bool(load.get("loaded")) if load else None, "load_err_mm": load.get("err_mm"),
            "unloaded": (bool(unload.get("ok")) and bool(unload.get("held"))) if unload else None,
            "placed": bool(place.get("placed")), "place_err_m": place.get("place_err_m"), "tilt_deg": place.get("tilt_deg"),
            "gap_min_m": min((x["gap_min"] for x in (pick, place) if x.get("gap_min") is not None), default=None),
            "skip": skip, "dropped": any(s in str(skip or "") for s in DROP_SKIPS), "faults": fault_reasons(d),
        })
    return rows


def rows_from_mission_log(text, n):
    """deliver.json 이 없을 때 (임무 KILL) mission.log 의 '배달 완료' 줄로 놓인 물건만 되살린다."""
    done = {}
    for m in DONE_RE.finditer(text or ""):
        err = m.group(5)
        done[int(m.group(1))] = {"cube": int(m.group(3)), "to": m.group(4), "err": None if err == "None" else float(err)}
    rows = []
    for i in range(1, n + 1):
        d = done.get(i)
        rows.append({"i": i, "cube": d["cube"] if d else None, "to": d["to"] if d else None, "slot": None, "recorded": bool(d),
                     "picked": bool(d), "pick_retries": None, "loaded": None, "load_err_mm": None, "unloaded": None,
                     "placed": bool(d), "place_err_m": d["err"] if d else None, "tilt_deg": None, "gap_min_m": None,
                     "skip": None if d else "기록 없음 (deliver.json 없음)", "dropped": False, "faults": []})
    return rows


SEGMENTS = ("drive", "pick", "load", "unload", "place", "stow", "rest")


def segments(rep):
    """이벤트 t_sim 으로 구간 시간 [sim s]. 주행은 go (받아들임) → arrive, 팔 동작은 {op}_start → {op}_end 다.
    rest 는 sim_s 에서 나머지를 뺀 것 (팔 시작 조건 대기·명령 사이) 이라 구간 합이 sim_s 와 같다."""
    seg = dict.fromkeys(SEGMENTS, 0.0)
    opened, go_t = {}, None
    for e in (rep or {}).get("events") or []:
        t, typ = e.get("t_sim"), str(e.get("type") or "")
        if t is None:
            continue
        if typ == "go":
            go_t = float(t) if e.get("ok", True) else None
        elif typ == "arrive" and go_t is not None:
            seg["drive"] += float(t) - go_t
            go_t = None
        elif typ.endswith("_start"):
            opened[(typ[:-6], e.get("i"))] = float(t)
        elif typ.endswith("_end"):
            op = typ[:-4]
            t0 = opened.pop((op, e.get("i")), None)
            if t0 is not None and op in seg and op != "rest":
                seg[op] += float(t) - t0
    sim_s = ((rep or {}).get("summary") or {}).get("sim_s")
    if sim_s is not None:
        seg["rest"] = float(sim_s) - sum(seg.values())
    return {k: round(v, 2) for k, v in seg.items()}


def judge_run(run_dir, tol=PLACE_TOL_M):
    """판 폴더 하나 → kpi_run 사전 (물건 행, 안전 사건, 유효, 시간)."""
    run_dir = os.path.abspath(os.path.expanduser(run_dir))
    rep = _load_json(os.path.join(run_dir, "deliver.json"))
    rc, seed, scn, git = scene_cmd(run_dir)
    valid, why = validity(run_dir, rc)
    n = plan_count(rep, scn)
    timed_out = os.path.exists(os.path.join(run_dir, "mission_timeout"))
    if rep is not None:
        rows, source = item_rows(rep, n), "deliver.json"
    else:
        rows, source = rows_from_mission_log(_read(os.path.join(run_dir, "mission.log")), n), "mission.log"
    summ = (rep or {}).get("summary") or {}
    mrm_log, startup_mrm = mrm_count(_read(os.path.join(run_dir, "autoware.log")) or "")
    mrm = mrm_log if mrm_log is not None else int(summ.get("mrm") or 0)
    drops = sum(r["dropped"] for r in rows)
    faults = [f"{r['i']} {f}" for r in rows for f in r["faults"]]
    events = mrm + drops + len(faults)
    for r in rows:
        err = r["place_err_m"]
        r["own_ok"] = bool(r["placed"] and err is not None and err <= tol)
        r["ok"] = bool(r["own_ok"] and events == 0)
        r["why"] = ("" if r["ok"] else "판 안전 사건" if r["own_ok"]
                    else f"놓기 오차 {err:.4f} m > {tol}" if r["placed"] and err is not None
                    else r["skip"] or ("임무 시간 상한" if timed_out else "처리 안 됨 (앞에서 임무가 끝남)"))
    placed = sum(r["placed"] for r in rows)
    sim_s = summ.get("sim_s")
    warn = []
    if mrm_log is not None and mrm_log > 0 and not startup_mrm:
        warn.append("기동 MRM 이 goal_web 준비 줄 전에 없다 (준비 줄 뒤로 밀렸을 수 있어 MRM 수를 사람이 확인)")
    if rep is not None and mrm_log is not None and int(summ.get("mrm") or 0) != mrm_log:
        warn.append(f"MRM 수가 다르다 (deliver.json 주행 구간 {summ.get('mrm')}, 로그 {mrm_log}). 로그가 많으면 팔 동작 중이나 정리 중 MRM 이라 "
                    "autoware.log 를 사람이 확인")
    return {
        "run_dir": run_dir, "seed": seed, "scenario": scn, "git": git, "scene_rc": rc, "valid": valid, "invalid_reason": why,
        "source": source, "mission_timeout": timed_out, "items_total": n, "items_ok": sum(r["ok"] for r in rows),
        "items_own_ok": sum(r["own_ok"] for r in rows), "placed": placed,
        "safety": {"mrm": mrm, "mrm_log": mrm_log, "mrm_json": summ.get("mrm"), "startup_mrm_before_ready": startup_mrm,
                   "drops": drops, "faults": faults, "events": events},
        "sim_s": sim_s, "per_item_s": round(sim_s / placed, 2) if sim_s and placed else None,
        "segments": segments(rep),
        "retries": sum(r["pick_retries"] or 0 for r in rows),
        "place_err_max_m": max((r["place_err_m"] for r in rows if r["place_err_m"] is not None), default=None),
        "leg_dist_max_m": summ.get("leg_dist_max_m"), "leg_heading_max_deg": summ.get("leg_heading_max_deg"),
        "warnings": warn, "items": rows,
    }


def _q(xs, p):
    """xs 의 p 분위 (선형 보간). 비면 None."""
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    k = (len(xs) - 1) * p
    lo = int(k)
    hi = min(lo + 1, len(xs) - 1)
    return round(xs[lo] + (xs[hi] - xs[lo]) * (k - lo), 4)


def judge_campaign(runs, target=S1_TARGET):
    """판 결과 여러 개 → 캠페인 판정. seed 마다 첫 유효 판만 쓰고 (무효 뒤 다시 돈 판), 나머지 유효 판은 중복으로 뺀다."""
    used, dup, invalid, seen = [], [], [], set()
    for r in runs:
        if not r["valid"]:
            invalid.append(r)
            continue
        if r["seed"] is not None and r["seed"] in seen:
            dup.append(r)
            continue
        if r["seed"] is not None:
            seen.add(r["seed"])
        used.append(r)
    items = [dict(it, run=os.path.basename(r["run_dir"]), seed=r["seed"]) for r in used for it in r["items"]]
    x, n = sum(it["ok"] for it in items), len(items)
    lo, hi = clopper_pearson(x, n)
    need_x, need_n = target
    s1 = None if n != need_n else x >= need_x
    mrm = sum(r["safety"]["mrm"] for r in used)
    drops = sum(r["safety"]["drops"] for r in used)
    faults = sum(len(r["safety"]["faults"]) for r in used)
    placed = sum(r["placed"] for r in used)
    sim_total = sum(r["sim_s"] or 0.0 for r in used)
    seg = {k: round(sum(r["segments"][k] for r in used) / placed, 2) if placed else None for k in SEGMENTS}
    errs = [it["place_err_m"] for it in items if it["placed"] and it["place_err_m"] is not None]
    loads = [it["load_err_mm"] for it in items if it["load_err_mm"] is not None]
    gaps = [it["gap_min_m"] for it in items if it["gap_min_m"] is not None]
    return {
        "kpi_version": "v1", "runs_used": len(used), "runs_invalid": len(invalid), "runs_duplicate": len(dup),
        "S1": {"ok": x, "n": n, "rate": round(x / n, 4) if n else None, "ci95": [round(lo, 4), round(hi, 4)],
               "target": f">= {need_x}/{need_n}", "pass": s1, "own_ok": sum(it["own_ok"] for it in items)},
        "S2": {"per_item_s": round(sim_total / placed, 2) if placed else None,
               "run_per_item_median_s": _q([r["per_item_s"] for r in used], 0.5),
               "run_per_item_p95_s": _q([r["per_item_s"] for r in used], 0.95), "segments_per_item_s": seg},
        "S3": {"mrm": mrm, "drops": drops, "faults": faults, "events": mrm + drops + faults, "pass": mrm + drops + faults == 0},
        "diag": {"pick_retries": sum(r["retries"] for r in used), "place_err_median_m": _q(errs, 0.5), "place_err_p95_m": _q(errs, 0.95),
                 "place_err_max_m": max(errs, default=None), "over_tol": sum(1 for e in errs if e > PLACE_TOL_M),
                 "load_err_median_mm": _q(loads, 0.5), "load_err_max_mm": max(loads, default=None),
                 "gap_min_m": min(gaps, default=None),
                 "leg_dist_max_m": max((r["leg_dist_max_m"] for r in used if r["leg_dist_max_m"] is not None), default=None),
                 "leg_heading_max_deg": max((r["leg_heading_max_deg"] for r in used if r["leg_heading_max_deg"] is not None), default=None),
                 "mission_timeouts": sum(r["mission_timeout"] for r in used)},
        "failures": [{"run": it["run"], "seed": it["seed"], "i": it["i"], "cube": it["cube"], "to": it["to"], "why": it["why"]}
                     for it in items if not it["ok"]],
        "invalid": [{"run": os.path.basename(r["run_dir"]), "seed": r["seed"], "why": r["invalid_reason"]} for r in invalid],
        "warnings": [f"{os.path.basename(r['run_dir'])}: {w}" for r in used for w in r["warnings"]],
        "runs": [{k: r[k] for k in ("run_dir", "seed", "valid", "invalid_reason", "items_ok", "items_total", "placed", "sim_s",
                                    "per_item_s", "retries", "place_err_max_m", "mission_timeout")} | {"safety": r["safety"]}
                 for r in runs],
    }


def mark(v):
    return "판정 전 (표본 부족)" if v is None else ("✅" if v else "❌")


def campaign_md(c):
    """캠페인 판정 → 사람이 읽는 달성표 (Markdown)."""
    s1, s2, s3, dg = c["S1"], c["S2"], c["S3"], c["diag"]
    rate = f"{s1['rate'] * 100:.1f}%" if s1["rate"] is not None else "-"
    lines = [
        "# 정량지표 v1 캠페인 판정", "",
        f"유효 판 {c['runs_used']}, 무효 판 {c['runs_invalid']}, 중복 {c['runs_duplicate']}", "",
        "| 지표 | 목표 | 결과 | 판정 |", "|---|---|---|---|",
        f"| S1 임무 성공률 | {s1['target']} | {s1['ok']}/{s1['n']} ({rate}), 95% 구간 {s1['ci95'][0] * 100:.1f}–{s1['ci95'][1] * 100:.1f}% "
        f"(안전 사건 빼고 물건 자체 성공 {s1['own_ok']}) | {mark(s1['pass'])} |",
        f"| S2 물건당 시간 (sim) | 보고만 | {s2['per_item_s']} s (판 중앙값 {s2['run_per_item_median_s']}, p95 {s2['run_per_item_p95_s']}) | - |",
        f"| S3 안전 사건 | 0 | MRM {s3['mrm']}, 떨어뜨림 {s3['drops']}, FAULT {s3['faults']} | {mark(s3['pass'])} |", "",
        "물건당 구간 시간 (sim s) " + ", ".join(f"{k} {v}" for k, v in s2["segments_per_item_s"].items()), "",
        f"진단. 다시 집기 {dg['pick_retries']}, 놓기 오차 중앙값 {dg['place_err_median_m']} m·p95 {dg['place_err_p95_m']} m·최대 "
        f"{dg['place_err_max_m']} m (2.5 cm 초과 {dg['over_tol']}), 싣기 오차 중앙값 {dg['load_err_median_mm']} mm·최대 {dg['load_err_max_mm']} mm, "
        f"도킹 최소 틈 {dg['gap_min_m']} m, 구간 도착 최대 {dg['leg_dist_max_m']} m·{dg['leg_heading_max_deg']}°, 임무 시간 상한 {dg['mission_timeouts']}판", "",
    ]
    if c["failures"]:
        lines += ["## 실패 물건", "", "| 판 | seed | 물건 | 큐브 | 목적지 | 사유 |", "|---|---|---|---|---|---|"]
        lines += [f"| {f['run']} | {f['seed']} | {f['i']} | {f['cube']} | {f['to']} | {f['why']} |" for f in c["failures"]]
        lines.append("")
    if c["invalid"]:
        lines += ["## 무효 판", ""] + [f"- {v['run']} (seed {v['seed']}): {v['why']}" for v in c["invalid"]] + [""]
    if c["warnings"]:
        lines += ["## 확인할 것", ""] + [f"- {w}" for w in c["warnings"]] + [""]
    lines += ["## 판별", "", "| 판 | seed | 유효 | 성공 | 놓음 | sim s | 물건당 s | MRM | 떨어뜨림 | FAULT |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in c["runs"]:
        s = r["safety"]
        lines.append(f"| {os.path.basename(r['run_dir'])} | {r['seed']} | {'예' if r['valid'] else '아니오 (' + r['invalid_reason'] + ')'} | "
                     f"{r['items_ok']}/{r['items_total']} | {r['placed']} | {r['sim_s']} | {r['per_item_s']} | {s['mrm']} | {s['drops']} | "
                     f"{len(s['faults'])} |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="판 폴더 (run_deliver.sh 의 출력 폴더)")
    ap.add_argument("--campaign-out", help="캠페인 판정 kpi.json·kpi.md 를 쓸 폴더 (없으면 판마다 kpi_run.json 만)")
    ap.add_argument("--no-write-run", action="store_true", help="판 폴더에 kpi_run.json 을 쓰지 않는다 (남의 기록을 읽기만 할 때)")
    args = ap.parse_args()
    runs = []
    for d in args.runs:
        r = judge_run(d)
        runs.append(r)
        if not args.no_write_run:
            with open(os.path.join(r["run_dir"], "kpi_run.json"), "w") as f:
                json.dump(r, f, indent=1, ensure_ascii=False)
        print(f"[kpi] {os.path.basename(r['run_dir'])}: seed {r['seed']} 유효 {r['valid']} {r['invalid_reason']} 성공 {r['items_ok']}/{r['items_total']} "
              f"(자체 {r['items_own_ok']}) 안전 사건 {r['safety']['events']} sim {r['sim_s']} s", flush=True)
    if args.campaign_out:
        c = judge_campaign(runs)
        os.makedirs(args.campaign_out, exist_ok=True)
        with open(os.path.join(args.campaign_out, "kpi.json"), "w") as f:
            json.dump(c, f, indent=1, ensure_ascii=False)
        md = campaign_md(c)
        with open(os.path.join(args.campaign_out, "kpi.md"), "w") as f:
            f.write(md)
        print(md, flush=True)


if __name__ == "__main__":
    main()
