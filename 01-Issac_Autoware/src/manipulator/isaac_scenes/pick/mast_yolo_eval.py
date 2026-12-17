# 마스트 카메라 녹화 (MastRecorder) 에 물건 YOLO 를 판 뒤에 돌려 인식률을 잰다 (12-05 전체 검증, 집기 제어에는 쓰지 않음)
"""12-05 전체 검증의 YOLO 평가 (계획 6, 판정은 context-notes 2026-12-05 절, 결과 전에 고정).

입력은 deliver_scene.py --mast <mast> 가 남긴 <mast>/V/{images,masks,raw} 다.
- 정답. items_dataset.objects_of·label_object 로 학습과 같은 규칙 (보이는 화소 ≥ 100, 보이는 비율 ≥ 0.25) 의 라벨을 만든다.
  물건 변형 표는 시나리오 yaml 의 items 블록에서 deliver_scene 과 똑같이 읽는다 (슬롯 → 변형).
- 추론. items_y2 (imgsz 1280, conf 0.25) 를 사진 전부에 돌린다.
- 짝짓기 (evaluate). 먼저 같은 클래스끼리 IoU ≥ 0.5 큰 순 (items_yolo_eval.match) 으로 맞힘 (tp) 을 고른다. 남은 정답·예측을 클래스
  없이 다시 짝지은 것이 혼동이다. 그래도 남은 예측은 오검출인데, 넣음 기준에 못 미친 물체 (작거나 많이 가림) 와 겹치면 따로 센다.
- 지표 (summarize). 물건·큐브 recall (클래스별 포함), 큐브 찾기 (클래스 무시), 클래스별 precision, 혼동 (맞힌 상자 중 다른 클래스),
  사진당 오검출. 묶음은 단계 (dock = 일 전 도킹 접근, detect = 팔 DETECT, pick = 정책·쥐기·운반 자세, place = 놓기,
  leave = 일 뒤 떠남), 정거장, 정지·움직임 (차체가 앞뒤 프레임과 1 cm/s·1 °/s 안) 이다. 태그 큐브와 물건은 따로 적는다.
- 판정 (judge). 정지 프레임 물건 recall ≥ 0.90, 팔이 접힌 집기 프레임 (dock + detect) 큐브 recall ≥ 0.90 (태그 판이 윗면을 덮어
  학습 분포 밖), 물건 혼동 ≤ 3% (큐브를 넣은 값은 all 에 따로 적음). 큐브 집합은 S0b 에서 DETECT 가 녹화 프레임 0–1장뿐이라
  넓혔다 (context-notes 12-05, YOLO 결과 전).
출력 (<out>). mast_yolo.json (지표·판정), preds.json (사진마다 정답·예측·짝, verify_video 가 그린다), overlays/ (12장).
쓰기: ~/Jazzy/Isaac/venvs/yolo/bin/python pick/mast_yolo_eval.py --mast <mast> --scenario <yaml> --weights <best.pt> --out <폴더>
"""
import argparse
import glob
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import items as itm  # noqa: E402
import items_dataset as ids  # noqa: E402
import items_yolo_eval as ev  # noqa: E402
import pick_detect as pdet  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CRITERIA = {"items_still_recall": 0.90, "cubes_folded_recall": 0.90, "items_confusion": 0.03}  # context-notes 2026-12-05 (결과 전에 고정)
CUBE_CLS = [itm.CLASSES.index(c) for c in itm.CLASSES if c.startswith("cube_")]
ITEM_CLS = [i for i in range(len(itm.CLASSES)) if i not in CUBE_CLS]
IOU_THR, BLANK_STD = 0.5, 2.0


def load_variants(scenario):
    """시나리오 yaml 의 items 블록 → 슬롯 순 변형 목록 (deliver_scene 이 ItemPool 을 만드는 것과 같은 표)."""
    import yaml

    icfg = yaml.safe_load(open(scenario))["items"]
    return itm.load_variants(icfg, json.load(open(os.path.join(HERE, "..", icfg["meta"])))["assets"])


def phase_of(raw):
    """녹화 한 프레임의 단계 (앞뒤를 모름). move 는 도킹 접근·떠남 (차체가 움직임), detect 는 팔이 접힌 채 태그를 보는 동안이다."""
    if raw.get("step") == "move":
        return "move"
    if raw.get("op") == "pick":
        return "detect" if raw.get("arm_state") == "DETECT" else "pick"
    return "place"


def phases(raws):
    """fid → 단계. 시간 순으로 같은 정거장 일 (op, station, cube) 이 이어진 묶음마다 move 를 첫 일 프레임 전이면 dock (팔 접힘),
    마지막 일 프레임 뒤면 leave 로 나눈다 (일 프레임이 없는 묶음의 move 는 모두 dock)."""
    rs = sorted(raws, key=lambda r: r["t_sim"])
    out, groups = {}, []
    for r in rs:
        key = (r.get("op"), r.get("station"), r.get("cube"))
        if not groups or groups[-1][0] != key:
            groups.append((key, []))
        groups[-1][1].append(r)
    for _, g in groups:
        work = [r["t_sim"] for r in g if r.get("step") != "move"]
        for r in g:
            p = phase_of(r)
            if p == "move":
                p = "dock" if not work or r["t_sim"] < work[0] else ("leave" if r["t_sim"] > work[-1] else "move")
            out[r["fid"]] = p
    return out


def motion_flags(raws, v_max=0.01, w_max_deg=1.0, gap=0.25):
    """fid → True (섬)·False (움직임)·None (gap 초 안 이웃 프레임 없음). 앞·뒤 이웃과의 차체 속도가 둘 다 기준 안이면 섬."""
    rs = sorted(raws, key=lambda r: r["t_sim"])
    pose = [(float(r["t_sim"]), np.asarray(r["base"]["pos"][:2], dtype=float), math.atan2(r["base"]["R"][1][0], r["base"]["R"][0][0])) for r in rs]
    out = {}
    for i, r in enumerate(rs):
        sp = []
        for j in (i - 1, i + 1):
            if 0 <= j < len(rs) and 0.0 < abs(pose[j][0] - pose[i][0]) <= gap:
                dt = abs(pose[j][0] - pose[i][0])
                dyaw = abs((pose[j][2] - pose[i][2] + math.pi) % (2 * math.pi) - math.pi)
                sp.append((float(np.linalg.norm(pose[j][1] - pose[i][1])) / dt, math.degrees(dyaw) / dt))
        out[r["fid"]] = None if not sp else all(v <= v_max and w <= w_max_deg for v, w in sp)
    return out


def labels_of(raw, cam, mask, variants):
    """사진 하나의 정답 라벨 (items_dataset.label_object 결과, 넣음 아닌 것 포함)."""
    K, pos, R = np.asarray(cam["K"]), np.asarray(cam["pos"]), np.asarray(cam["R_ros"])
    return [ids.label_object(o, K, pos, R, mask) for o in ids.objects_of(raw, variants)]


def evaluate(labs, pboxes, pcls, pconf, pkp=None, thr=IOU_THR):
    """사진 하나 → (정답 [{cls, box, px, occ, hit, found}], 예측 [{cls, conf, box, kp, status, gt}]).

    status: tp (같은 클래스 짝), confused (클래스 없이 짝, 클래스 다름), dropped (넣음 기준 밑 물체와 겹침), fp. gt 는 짝 정답 번호."""
    kept = [lab for lab in labs if lab["keep"]]
    gts = [(int(lab["cls"]), np.asarray(lab["box"], dtype=float), None) for lab in kept]
    pb, pc = [np.asarray(b, dtype=float) for b in pboxes], [int(c) for c in pcls]
    status, gt_of = [None] * len(pb), [None] * len(pb)
    hit, found = [False] * len(gts), [False] * len(gts)
    for i, j in ev.match(gts, pb, pc, thr):
        hit[i] = found[i] = True
        status[j], gt_of[j] = "tp", i
    rest_g = [i for i in range(len(gts)) if not hit[i]]
    rest_p = [j for j in range(len(pb)) if status[j] is None]
    for a, b in ev.match([(0, gts[i][1], None) for i in rest_g], [pb[j] for j in rest_p], [0] * len(rest_p), thr):
        i, j = rest_g[a], rest_p[b]
        found[i] = True
        status[j], gt_of[j] = "confused", i
    drop = [np.asarray(lab["box"], dtype=float) for lab in labs if not lab["keep"] and lab["box"] is not None]
    for j in range(len(pb)):
        if status[j] is None:
            status[j] = "dropped" if any(ev.iou(pb[j], d) >= thr for d in drop) else "fp"
    g_out = [{"cls": g[0], "box": [round(float(v), 1) for v in g[1]], "px": int(lab["px"]), "occ": lab["occlusion"], "hit": h, "found": f}
             for g, lab, h, f in zip(gts, kept, hit, found)]
    p_out = [{"cls": c, "conf": round(float(cf), 4), "box": [round(float(v), 1) for v in b], "status": s, "gt": g,
              "kp": None if pkp is None else [[round(float(x), 1), round(float(y), 1)] for x, y in pkp[j]]}
             for j, (b, c, cf, s, g) in enumerate(zip(pb, pc, pconf, status, gt_of))]
    return g_out, p_out


def summarize(recs):
    """사진 기록 묶음 → {images, items, cubes, per_class, fp_per_image, dropped_preds, confusion_matrix [정답, 예측]}."""
    nc = len(itm.CLASSES)
    per = {c: {"n": 0, "hit": 0, "found": 0, "pred": 0, "tp": 0} for c in itm.CLASSES}
    cm = np.zeros((nc, nc), dtype=int)
    fp = dropped = 0
    for r in recs:
        for g in r["gts"]:
            p = per[itm.CLASSES[g["cls"]]]
            p["n"] += 1
            p["hit"] += int(g["hit"])
            p["found"] += int(g["found"])
        for q in r["preds"]:
            per[itm.CLASSES[q["cls"]]]["pred"] += 1
            if q["status"] in ("tp", "confused"):
                cm[r["gts"][q["gt"]]["cls"], q["cls"]] += 1
                per[itm.CLASSES[q["cls"]]]["tp"] += int(q["status"] == "tp")
            fp += int(q["status"] == "fp")
            dropped += int(q["status"] == "dropped")

    def ratio(a, b):
        return round(a / b, 4) if b else None

    def pool(cs):
        n, h, f = (sum(per[itm.CLASSES[c]][k] for c in cs) for k in ("n", "hit", "found"))
        blk = int(cm[cs].sum())
        return {"n": n, "hit": h, "recall": ratio(h, n), "found": f, "found_rate": ratio(f, n),
                "confusion": ratio(blk - sum(int(cm[c, c]) for c in cs), blk)}

    return {"images": len(recs), "items": pool(ITEM_CLS), "cubes": pool(CUBE_CLS), "all": pool(list(range(nc))),
            "per_class": {c: {**v, "recall": ratio(v["hit"], v["n"]), "precision": ratio(v["tp"], v["pred"])} for c, v in per.items()},
            "fp_per_image": ratio(fp, len(recs)), "fp": fp, "dropped_preds": dropped, "confusion_matrix": cm.tolist()}


def report(recs):
    """전체와 단계·정거장·정지 묶음별 summarize."""
    def by(key):
        groups = {}
        for r in recs:
            groups.setdefault(str(r[key]), []).append(r)
        return {k: summarize(v) for k, v in sorted(groups.items())}

    motion = {"still": [r for r in recs if r["still"] is True], "moving": [r for r in recs if r["still"] is False],
              "unknown": [r for r in recs if r["still"] is None]}
    return {"all": summarize(recs), "by_phase": by("phase"), "by_station": by("station"),
            "by_motion": {k: summarize(v) for k, v in motion.items() if v},
            "pick_folded": summarize([r for r in recs if r["op"] == "pick" and r["phase"] in ("dock", "detect")])}


def judge(rep):
    s = rep["by_motion"].get("still", {}).get("items", {}).get("recall")
    d = rep["pick_folded"]["cubes"]["recall"]
    c = rep["all"]["items"]["confusion"]
    return {"items_still_recall": s is not None and s >= CRITERIA["items_still_recall"],
            "cubes_folded_recall": d is not None and d >= CRITERIA["cubes_folded_recall"],
            "items_confusion": c is not None and c <= CRITERIA["items_confusion"],
            "values": {"items_still_recall": s, "cubes_folded_recall": d, "items_confusion": c}}


def draw_mast(img, rec, band=None):
    """사진 (원본 1920×1200 또는 같은 비율로 줄인 것) 에 정답 (얇게, 맞힘 초록·못 맞힘 빨강), 예측 (굵은 클래스 색, 이름·신뢰도),
    AprilTag 검출 모서리 (노랑) 를 그린 사본. band 가 있으면 위 띠에 쓴다."""
    import cv2

    out = img.copy()
    s = out.shape[1] / pdet.WIDTH
    t1, t2, fs = max(1, round(2 * s)), max(2, round(4 * s)), max(0.4, 0.9 * s)

    def pt(x, y):
        return int(round(x * s)), int(round(y * s))

    for g in rec["gts"]:
        x0, y0, x1, y1 = g["box"]
        cv2.rectangle(out, pt(x0, y0), pt(x1, y1), (0, 220, 0) if g["hit"] else (0, 0, 255), t1, cv2.LINE_AA)
    for q in rec["preds"]:
        col = ev.CLASS_BGR[q["cls"] % len(ev.CLASS_BGR)]
        x0, y0, x1, y1 = q["box"]
        cv2.rectangle(out, pt(x0, y0), pt(x1, y1), col, t2, cv2.LINE_AA)
        p = pt(x0, y0)
        cv2.putText(out, f"{itm.CLASSES[q['cls']]} {q['conf']:.2f}", (p[0], max(int(18 * s) + 4, p[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, fs,
                    col, t1, cv2.LINE_AA)
    if rec.get("tag"):
        poly = np.array([pt(x, y) for x, y in rec["tag"]], dtype=np.int32)
        cv2.polylines(out, [poly], True, (0, 230, 255), t2, cv2.LINE_AA)
        cv2.putText(out, "AprilTag", (int(poly[:, 0].max()) + 6, int(poly[:, 1].min()) + 6), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 230, 255), t1,
                    cv2.LINE_AA)
    if band:
        hb = max(20, int(round(40 * s)))
        cv2.rectangle(out, (0, 0), (out.shape[1], hb), (0, 0, 0), -1)
        cv2.putText(out, band, (8, int(hb * 0.7)), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), t1, cv2.LINE_AA)
    return out


def pick_frames(recs, n=12):
    """그림으로 남길 사진. 클래스를 고르게 덮는 사진 (items_yolo_eval.pick_overlays) 2/3 + 못 맞힌 정답이 많은 사진 1/3."""
    keys = {f"{r['fid']}_{r['side']}": r for r in recs}
    miss = sorted((k for k, r in keys.items() if any(not g["hit"] for g in r["gts"])),
                  key=lambda k: (-sum(not g["hit"] for g in keys[k]["gts"]), k))[: n // 3]
    cover = ev.pick_overlays({k: [g["cls"] for g in r["gts"]] for k, r in keys.items() if k not in miss}, n - len(miss))
    return cover + miss


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mast", required=True, help="deliver_scene.py --mast 폴더 (V/{images,masks,raw})")
    ap.add_argument("--scenario", required=True, help="그 판의 시나리오 yaml (items 블록)")
    ap.add_argument("--weights", default=os.path.expanduser("~/Jazzy/Isaac/logs/yolo/items_y2/train/weights/best.pt"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--batch", type=int, default=8)
    a = ap.parse_args()
    import cv2
    from ultralytics import YOLO

    os.makedirs(os.path.join(a.out, "overlays"), exist_ok=True)
    root = os.path.join(a.mast, "V")
    variants = load_variants(a.scenario)
    raws = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(root, "raw", "*.json")))]
    still, ph = motion_flags(raws), phases(raws)
    items = []  # (raw, 카메라 번호, cam)
    blank = 0
    for raw in raws:
        for i, cam in enumerate(raw["cams"]):
            if float(cam.get("std", 99.0)) < BLANK_STD:
                blank += 1
                continue
            items.append((raw, i, cam))
    m = YOLO(a.weights)
    recs = []
    for b0 in range(0, len(items), a.batch):
        chunk = items[b0:b0 + a.batch]
        res = m.predict([os.path.join(root, cam["img"]) for _, _, cam in chunk], imgsz=a.imgsz, conf=ev.CONF, verbose=False)
        for (raw, i, cam), p in zip(chunk, res):
            mask = cv2.imread(os.path.join(root, cam["mask"]), cv2.IMREAD_UNCHANGED)
            labs = labels_of(raw, cam, mask, variants)
            pb = p.boxes.xyxy.cpu().numpy() if p.boxes is not None else np.zeros((0, 4))
            pc = p.boxes.cls.cpu().numpy().astype(int) if p.boxes is not None else np.zeros(0, int)
            pf = p.boxes.conf.cpu().numpy() if p.boxes is not None else np.zeros(0)
            pk = p.keypoints.xy.cpu().numpy() if p.keypoints is not None else None
            gts, preds = evaluate(labs, pb, pc, pf, pk)
            tag = raw.get("apriltag")
            recs.append({"fid": raw["fid"], "side": cam["side"], "cam": i, "img": cam["img"], "t_sim": raw["t_sim"], "op": raw["op"],
                         "station": raw["station"], "cube": raw["cube"], "step": raw["step"], "arm_state": raw["arm_state"],
                         "phase": ph[raw["fid"]], "still": still[raw["fid"]],
                         "tag": tag["corners"] if tag and int(tag["cam"]) == i else None, "gts": gts, "preds": preds})
        print(f"[mast_yolo] {min(b0 + a.batch, len(items))}/{len(items)}", flush=True)
    rep = report(recs)
    res = {"mast": a.mast, "scenario": a.scenario, "weights": a.weights, "imgsz": a.imgsz, "conf": ev.CONF, "iou": IOU_THR,
           "frames": len(raws), "images": len(recs), "blank_images": blank, "criteria": CRITERIA, "judge": judge(rep), **rep}
    with open(os.path.join(a.out, "mast_yolo.json"), "w") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    with open(os.path.join(a.out, "preds.json"), "w") as f:
        json.dump(recs, f, ensure_ascii=False)
    keys = {f"{r['fid']}_{r['side']}": r for r in recs}
    for k in pick_frames(recs):
        r = keys[k]
        band = f"{r['fid']} {r['side']} {r['op']}/{r['phase']} {r['station']} t={r['t_sim']:.1f}s"
        cv2.imwrite(os.path.join(a.out, "overlays", f"{k}.jpg"), draw_mast(cv2.imread(os.path.join(root, r["img"])), r, band),
                    [cv2.IMWRITE_JPEG_QUALITY, 90])
    al = rep["all"]
    print(f"[mast_yolo] 사진 {len(recs)} (빈 {blank}), 물건 recall {al['items']['recall']}, 큐브 recall {al['cubes']['recall']} "
          f"(찾기 {al['cubes']['found_rate']}), 물건 혼동 {al['items']['confusion']}, 사진당 오검출 {al['fp_per_image']}, 판정 {res['judge']}",
          flush=True)


if __name__ == "__main__":
    main()
