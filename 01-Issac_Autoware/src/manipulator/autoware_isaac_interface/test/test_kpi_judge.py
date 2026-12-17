# kpi_judge 시험: 합성 판 폴더 (성공·놓기 2.6 cm·집기 실패·시작 실패·MRM·떨어뜨림·FAULT·무효 rc·임무 시간 상한) 판정, Clopper-Pearson, 캠페인 합산, 정의서와 상수 일치
import json
import os
import sys
from math import comb

import pytest
import yaml

from autoware_isaac_interface import kpi_judge as K

HERE = os.path.dirname(os.path.abspath(__file__))
TO = ["입원실 A", "입원실 B", "입원실 C"]
SLOT = ["L1", "L2", "R"]


def rec(i, err=0.015, placed=True, skip=None, pick_ok=True, place_reason="완료"):
    d = {"i": i, "cube": i - 1, "from": "약국", "to": TO[i - 1], "slot": SLOT[i - 1],
         "pick": {"ok": pick_ok, "reason": "완료" if pick_ok else "집기 실패 (정책 시간 끝)", "retries": 0 if pick_ok else 1, "gap_min": 0.052}}
    if pick_ok:
        d["load"] = {"ok": True, "loaded": True, "err_mm": 7.0}
        d["unload"] = {"ok": True, "held": True}
        d["place"] = {"ok": placed, "placed": placed, "reason": place_reason, "place_err_m": err, "tilt_deg": 1.0, "gap_min": 0.051}
    if skip:
        d["skip"] = skip
    return d


def make_run(root, name, deliveries=None, rc=143, seed=1, mrm_after=0, report=True, timeout=False, mission_log="", web_fail=False,
             scenario=None, sim_s=600.0):
    run = os.path.join(root, name)
    os.makedirs(os.path.join(run, "isaac"))
    scn = scenario or "/x/deliver_basket_v4_verify.yaml"
    with open(os.path.join(run, "isaac", "cmd.txt"), "w") as f:
        f.write(f"cmd: python.sh deliver_scene.py --mode ros --ros2 --no-tf --scenario {scn} --headless --seed {seed}\n"
                "git: abc1234 (변경 파일 0개)\nstart 2026-12-06 01:00:00\n" + (f"rc {rc}\nelapsed_s 1000\n" if rc is not None else ""))
    with open(os.path.join(run, "isaac", "run.log"), "w") as f:
        f.write("[deliver_scene] ready\n")
    aw = ["[autoware_mrm_handler_node-27] [INFO] [system.mrm_handler]: MRM State changed: NORMAL -> MRM_OPERATING",
          "[map_loader-1] [INFO] [lanelet2_map_loader]: Succeeded to load lanelet2_map."]
    if web_fail:
        aw.append("[goal_web-10] [ERROR] [goal_web]: 웹 서버를 127.0.0.1:8093 에 띄우지 못했다 (Address already in use)")
    aw.append("[goal_web-10] [INFO] [goal_web]: 목적지 웹 페이지: http://localhost:8093/ (지점 22, 링크 50, 주소 127.0.0.1)")
    aw += ["[autoware_mrm_handler_node-27] [INFO] [system.mrm_handler]: MRM State changed: NORMAL -> MRM_OPERATING"] * mrm_after
    with open(os.path.join(run, "autoware.log"), "w") as f:
        f.write("\n".join(aw) + "\n")
    if report:
        ds = [rec(1), rec(2), rec(3)] if deliveries is None else deliveries
        rep = {"plan": [{"cube": 0, "to": "ward_a"}, {"cube": 1, "to": "ward_b"}, {"cube": 2, "to": "ward_c"}], "deliveries": ds,
               "events": [], "stops": [], "summary": {"sim_s": sim_s, "mrm": 0, "leg_dist_max_m": 0.04, "leg_heading_max_deg": 2.0}}
        with open(os.path.join(run, "deliver.json"), "w") as f:
            json.dump(rep, f, ensure_ascii=False)
    with open(os.path.join(run, "mission.log"), "w") as f:
        f.write(mission_log)
    if timeout:
        open(os.path.join(run, "mission_timeout"), "w").close()
    return run


def test_clopper_pearson_known_values():
    for n in (3, 30, 60):  # 모두 성공이면 양측 하한 = 0.025^(1/n)
        lo, hi = K.clopper_pearson(n, n)
        assert abs(lo - 0.025 ** (1 / n)) < 1e-9 and hi == 1.0
    assert round(K.clopper_pearson(3, 3)[0], 3) == 0.292 and round(K.clopper_pearson(30, 30)[0], 3) == 0.884
    lo, hi = K.clopper_pearson(0, 10)
    assert lo == 0.0 and abs(hi - (1 - 0.025 ** 0.1)) < 1e-9
    for x, n in ((27, 30), (57, 60), (14, 27)):  # 정의대로 이항 꼬리 확률이 양쪽 0.025 인지 (scipy 와 독립)
        lo, hi = K.clopper_pearson(x, n)
        assert abs(sum(comb(n, k) * lo ** k * (1 - lo) ** (n - k) for k in range(x, n + 1)) - 0.025) < 1e-9
        assert abs(sum(comb(n, k) * hi ** k * (1 - hi) ** (n - k) for k in range(0, x + 1)) - 0.025) < 1e-9
    assert K.clopper_pearson(0, 0) == (0.0, 1.0)


def test_success_run(tmp_path):
    r = K.judge_run(make_run(tmp_path, "ok"))
    assert r["valid"] and r["seed"] == 1 and r["scene_rc"] == 143 and r["source"] == "deliver.json"
    assert (r["items_ok"], r["items_total"], r["placed"]) == (3, 3, 3) and r["safety"]["events"] == 0
    assert r["per_item_s"] == 200.0 and r["place_err_max_m"] == 0.015 and r["warnings"] == []
    assert r["safety"]["mrm"] == 0 and r["safety"]["startup_mrm_before_ready"]


def test_place_over_tol_and_pick_fail(tmp_path):
    r = K.judge_run(make_run(tmp_path, "tol", [rec(1), rec(2, err=0.026), rec(3, err=0.025)]))
    assert r["items_ok"] == 2 and [it["ok"] for it in r["items"]] == [True, False, True]  # 0.025 는 경계 포함
    assert r["items"][1]["why"] == "놓기 오차 0.0260 m > 0.025" and r["placed"] == 3
    r = K.judge_run(make_run(tmp_path, "pick", [rec(1, pick_ok=False, skip="집기 실패: 집기 실패 (정책 시간 끝)"), rec(2), rec(3)]))
    assert r["items_ok"] == 2 and r["items"][0]["why"].startswith("집기 실패") and r["retries"] == 1
    assert r["items"][0]["loaded"] is None and r["safety"]["events"] == 0  # 집기 실패는 안전 사건이 아니다


def test_start_failure_counts_plan(tmp_path):
    r = K.judge_run(make_run(tmp_path, "start", [], sim_s=40.0))  # 시작 실패로 deliveries 가 비어도 분모는 계획 3
    assert (r["items_ok"], r["items_total"], r["placed"]) == (0, 3, 0) and r["per_item_s"] is None
    assert all(it["why"] == "처리 안 됨 (앞에서 임무가 끝남)" for it in r["items"])
    ds = [rec(i, pick_ok=False, skip="약국 까지 못 감") for i in (1, 2, 3)]
    for d in ds:
        d.pop("pick")
    r = K.judge_run(make_run(tmp_path, "start2", ds))
    assert r["items_ok"] == 0 and {it["why"] for it in r["items"]} == {"약국 까지 못 감"}


def test_safety_events_fail_whole_run(tmp_path):
    r = K.judge_run(make_run(tmp_path, "mrm", mrm_after=1))  # 기동 MRM (준비 줄 전) 은 세지 않고 그 뒤 1번
    assert r["safety"]["mrm"] == 1 and r["items_own_ok"] == 3 and r["items_ok"] == 0
    assert {it["why"] for it in r["items"]} == {"판 안전 사건"} and r["warnings"]  # json 0 대 로그 1 → 사람이 확인
    r = K.judge_run(make_run(tmp_path, "drop", [rec(1), rec(2, placed=False, err=None, skip="운반 중 칸에서 빠짐"), rec(3)]))
    assert r["safety"]["drops"] == 1 and r["items_ok"] == 0 and r["items_own_ok"] == 2
    r = K.judge_run(make_run(tmp_path, "fault", [rec(1), rec(2), rec(3, placed=False, err=None, place_reason="회전 시간 초과 (오차 1.20°)",
                                                                     skip="놓기 실패: 회전 시간 초과 (오차 1.20°)")]))
    assert r["safety"]["faults"] == ["3 place: 회전 시간 초과 (오차 1.20°)"] and r["items_ok"] == 0
    r = K.judge_run(make_run(tmp_path, "notfault", [rec(1), rec(2), rec(3, placed=False, err=None, place_reason="놓기 시간 초과",
                                                                        skip="놓기 실패: 놓기 시간 초과")]))
    assert r["safety"]["events"] == 0 and r["items_ok"] == 2  # FAULT 가 아닌 실패는 그 물건만


def test_invalid_runs(tmp_path):
    r = K.judge_run(make_run(tmp_path, "rc137", rc=137))
    assert not r["valid"] and "137" in r["invalid_reason"]
    assert not K.judge_run(make_run(tmp_path, "norc", rc=None))["valid"]
    assert K.judge_run(make_run(tmp_path, "rc0", rc=0))["valid"]
    assert K.judge_run(make_run(tmp_path, "web", web_fail=True))["invalid_reason"] == "goal_web 포트 충돌"
    run = make_run(tmp_path, "noready")
    os.remove(os.path.join(run, "isaac", "run.log"))
    assert K.judge_run(run)["invalid_reason"] == "장면 앱 준비 안 됨"


def test_mission_timeout_falls_back_to_mission_log(tmp_path):
    scn = tmp_path / "scn.yaml"
    scn.write_text(yaml.safe_dump({"deliveries": [{"cube": 0}, {"cube": 1}, {"cube": 2}]}))
    log = "[deliver] 싣기 1/3 큐브 0 → 칸 L1\n[deliver] 1/3 큐브 2 → 입원실 C 배달 완료 (오차 0.0123 m)\n"
    r = K.judge_run(make_run(tmp_path, "to", report=False, timeout=True, mission_log=log, scenario=str(scn)))
    assert r["valid"] and r["source"] == "mission.log" and r["mission_timeout"] and r["items_total"] == 3
    assert [it["ok"] for it in r["items"]] == [True, False, False] and r["items"][0]["place_err_m"] == 0.0123
    assert r["items"][1]["skip"] == "기록 없음 (deliver.json 없음)" and r["sim_s"] is None


def test_segments_sum_to_sim_s():
    ev = [{"t_sim": 0.0, "type": "go", "ok": True}, {"t_sim": 100.0, "type": "arrive"},
          {"t_sim": 100.0, "type": "pick_start", "i": 1}, {"t_sim": 140.0, "type": "pick_end", "i": 1},
          {"t_sim": 141.0, "type": "go", "ok": False}, {"t_sim": 142.0, "type": "arrive"},  # 거절된 go 는 주행이 아니다
          {"t_sim": 150.0, "type": "place_start", "i": 1}, {"t_sim": 190.0, "type": "place_end", "i": 1}]
    s = K.segments({"events": ev, "summary": {"sim_s": 200.0}})
    assert (s["drive"], s["pick"], s["place"], s["rest"]) == (100.0, 40.0, 40.0, 20.0) and set(s) == set(K.SEGMENTS)
    assert K.segments(None) == dict.fromkeys(K.SEGMENTS, 0.0)


def fake_run(seed, ok=3, valid=True, placed=3, sim_s=600.0, name=None):
    items = [{"i": i, "cube": i - 1, "to": TO[i - 1], "ok": i <= ok, "own_ok": i <= ok, "placed": i <= placed, "place_err_m": 0.01 + 0.002 * i,
              "load_err_mm": 7.0, "gap_min_m": 0.05, "why": "" if i <= ok else "집기 실패"} for i in (1, 2, 3)]
    return {"run_dir": f"/c/{name or f'seed{seed}'}", "seed": seed, "valid": valid, "invalid_reason": "" if valid else "장면 앱 rc 137",
            "items": items, "items_ok": ok, "items_total": 3, "placed": placed, "sim_s": sim_s, "per_item_s": sim_s / placed if placed else None,
            "retries": 0, "place_err_max_m": 0.016, "mission_timeout": False, "leg_dist_max_m": 0.04, "leg_heading_max_deg": 2.0,
            "segments": dict.fromkeys(K.SEGMENTS, 10.0), "safety": {"mrm": 0, "drops": 0, "faults": [], "events": 0}, "warnings": []}


def test_campaign_judgement():
    runs = [fake_run(s) for s in range(1, 21)]
    runs[4] = fake_run(5, ok=1, placed=1)  # 2개 실패 → 58/60 이면 통과
    c = K.judge_campaign(runs)
    assert (c["S1"]["ok"], c["S1"]["n"], c["S1"]["pass"]) == (58, 60, True) and c["S3"]["pass"]
    assert len(c["failures"]) == 2 and c["S2"]["per_item_s"] == round(20 * 600.0 / 58, 2)
    runs[5] = fake_run(6, ok=1, placed=1)  # 56/60 → 미달
    assert K.judge_campaign(runs)["S1"]["pass"] is False
    # 무효 판 뒤 같은 seed 로 다시 돈 판만 센다. 유효 판 중복은 뺀다
    runs2 = [fake_run(1, valid=False, ok=0, placed=0, name="seed1"), fake_run(1, name="seed1_r")] + [fake_run(s) for s in range(2, 21)]
    runs2.append(fake_run(2, ok=0, placed=0, name="seed2_dup"))
    c = K.judge_campaign(runs2)
    assert (c["runs_used"], c["runs_invalid"], c["runs_duplicate"]) == (20, 1, 1) and c["S1"]["ok"] == 60 and c["S1"]["pass"]
    assert K.judge_campaign(runs2[:5])["S1"]["pass"] is None  # 60개가 아니면 판정 전
    md = K.campaign_md(c)
    assert "S1 임무 성공률" in md and "60/60" in md and "seed1 (seed 1)" in md


def test_definition_matches_constants():
    with open(os.path.join(HERE, "..", "config", "kpi", "kpi_v1.yaml")) as f:
        d = yaml.safe_load(f)
    s1, s3, rules = d["system"]["S1"], d["system"]["S3"], d["rules"]
    assert d["version"] == "v1" and s1["place_tol_m"] == K.PLACE_TOL_M
    assert (s1["target"]["ok"], s1["target"]["n"]) == K.S1_TARGET and s1["ci"]["conf"] == K.CONF
    assert tuple(rules["valid_scene_rc"]) == K.VALID_RC
    assert tuple(s3["drop_skips"]) == K.DROP_SKIPS and tuple(s3["fault_reasons"]) == K.FAULT_REASONS
    assert all(d["research"][b]["status"] == "defined" for b in ("B1", "B2", "B3", "B4", "B5"))


def test_main_writes_outputs(tmp_path, monkeypatch, capsys):
    a, b = make_run(tmp_path, "a", seed=1), make_run(tmp_path, "b", seed=2, deliveries=[rec(1), rec(2), rec(3, err=0.03)])
    out = tmp_path / "camp"
    monkeypatch.setattr(sys, "argv", ["kpi_judge", a, b, "--campaign-out", str(out)])
    K.main()
    assert json.load(open(os.path.join(a, "kpi_run.json")))["items_ok"] == 3
    c = json.load(open(out / "kpi.json"))
    assert (c["S1"]["ok"], c["S1"]["n"]) == (5, 6) and "놓기 오차 0.0300 m" in (out / "kpi.md").read_text()
    monkeypatch.setattr(sys, "argv", ["kpi_judge", str(tmp_path / "x_missing"), "--no-write-run"])
    os.makedirs(tmp_path / "x_missing")
    K.main()  # 빈 폴더도 예외 없이 무효로 판정한다
    assert "유효 False" in capsys.readouterr().out and not os.path.exists(tmp_path / "x_missing" / "kpi_run.json")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
