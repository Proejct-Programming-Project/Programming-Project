# 운반 물건 라벨링 묶음 만들기 (촬영 원자료 → 상자+점 라벨·숨긴 정답지·3묶음·보기·표본·통계·판정·안내문, Kit 없음)
"""운반 물건 늘리기 1단계 (계획 2026-11-30, 판정 1–6 은 context-notes 같은 날 절).

입력은 deliver_scene.py --probe yolo_dr --scenario config/deliver_items_yolo.yaml --capture <root>/capture --capture-set M 의
원자료 <root>/capture/M/{images,masks,raw} 다. 라벨은 원자료 (카메라 K·위치·회전, 큐브 자세, 장면 dict 의 items) 와 마스크로
다시 계산한다.

라벨 규칙 items-pose4-v1 (pick/items.py). YOLO-pose 한 줄 "cls cx cy w h x0 y0 v0 … x3 y3 v3" (0–1, 소수 6자리).
- 상자는 마스크에서 보이는 부분의 tight 상자다.
- 점. 큐브·상자류 = 윗면 꼭짓점 4 (yolo_labels.order_top 순서), 주사기 = 자리 0 바늘 쪽 끝·자리 2 밀대 끝, 약통·바이알 = 자리 0
  뚜껑 윗면 가운데. 보임 2 = 보임 (물체 가운데 쪽으로 VIS_INSET 들어간 화소가 그 물체 마스크), 1 = 화면 안이지만 가림,
  0 = 화면 밖 또는 안 쓰는 자리 (좌표 0).
- 넣음 = 보이는 화소 ≥ MIN_PIXELS 이고 보이는 비율 (마스크 화소 / 물체 형상 점 투영 볼록 껍질 면적) ≥ MIN_VISIBLE.
  형상 점은 큐브 꼭짓점 8개, 물건은 변형의 볼록 점 (items.load_variants pts) 이다. 11-30 본 촬영 첫 정리는 물건도 쉬는 틀 상자
  꼭짓점 8개로 재서, 가는 주사기는 가림이 없어도 가림 0.60–0.70 으로 나와 넣음 기준이 사실상 더 엄격했다 (고침).

출력 (<root> 아래).
- 나눠 줄 것. images/part1–3/ (같은 장면 두 장은 같은 묶음), examples/ (보기 장면 = 클래스 가짓수가 많은 장면, 정답을 그림),
  classes.txt, data.yaml,
  LABELING_GUIDE.txt.
- 주지 않을 것. answer_key/{labels,masks,raw}/, samples/ (정답 겹쳐 그린 표본), stats.json (개수·분포·예상 라벨링 시간·판정).
사용: python3 pick/items_dataset.py --root ~/Jazzy/Isaac/data/yolo/pick_items_v1 [--set M] [--examples 3] [--main 500] [--samples 50]
"""
import argparse
import glob
import json
import math
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import items as itm  # noqa: E402
import pick_detect as pdet  # noqa: E402
import yolo_labels as yl  # noqa: E402

MIN_PIXELS, MIN_VISIBLE, VIS_INSET = 100, 0.25, 2.0
N_PARTS = 3
TIME_S = {"box": 5.0, "point": 1.5, "image": 5.0}  # 라벨링 시간 가정 (계획 2026-11-30)
CRITERIA = {"labels_per_image": (1.8, 2.6), "max_per_image": 6, "zero_frac": 0.05, "per_class": 200, "box_err_p99": 2.0,
            "kp_frac_2px": 0.99, "hours_per_part": 2.5}  # context-notes 2026-11-30 판정 (결과 전에 고정)
BOX_LIKE = {0, 1, 2, itm.CLASSES.index("medicine_box"), itm.CLASSES.index("scalpel_box")}
CLASS_BGR = ((40, 40, 230), (60, 200, 60), (230, 120, 40), (0, 165, 255), (200, 60, 200), (255, 220, 0), (0, 230, 230), (130, 0, 255))


def quat_wxyz_R(q):
    w, x, y, z = map(float, q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def objects_of(raw, variants):
    """원자료 한 장면의 라벨 물체 목록. 큐브는 물리 자세 (raw cubes), 물건은 놓은 자세 (raw dr.items)."""
    sc = raw["dr"]
    out = []
    for cu in sc.get("cubes") or []:
        if cu is None:
            continue
        k = int(cu["k"])
        c = next(x for x in raw["cubes"] if int(x["k"]) == k)
        qx, qy, qz, qw = c["quat_xyzw"]
        corners = yl.cube_corners_world(c["pos"], quat_wxyz_R((qw, qx, qy, qz)))
        out.append({"value": k + 1, "cls": k, "name": itm.CLASSES[k], "corners": corners, "kp3": corners[:4],
                    "used": np.ones(4, dtype=bool), "center": np.asarray(c["pos"], dtype=float)})
    for it in sc.get("items") or []:
        v = variants[int(it["slot"])]
        b = it["box"]
        rest = {"R": np.asarray(it["rest"]["R"]), "o": np.asarray(it["rest"]["o"]), "half": np.asarray(b["half"])}
        kp3, used = itm.keypoints_world(v, b["c"], b["yaw"], rest)
        p0, Rw = itm.pose_world(b["c"], b["yaw"], rest)
        out.append({"value": 4 + int(it["slot"]), "cls": int(it["cls"]), "name": v["name"], "corners": itm.box_corners(b["c"], b["yaw"], b["half"]),
                    "hull3": itm.to_world(v, p0, Rw, v["pts"]), "kp3": kp3, "used": used, "center": np.asarray(b["c"], dtype=float)})
    return out


def label_object(obj, K, cam_pos, R_ros, mask):
    """물체 하나의 라벨 dict (일반 타입)."""
    h, w = mask.shape
    m = mask == obj["value"]
    box, npx = yl.mask_box(m)
    uv8, z8 = pdet.project(K, cam_pos, R_ros, obj.get("hull3", obj["corners"]))  # 형상 점 (큐브는 꼭짓점 8개)
    front = bool(np.all(z8 > 1e-3))
    hull_px, hull_box = yl.hull_in_frame(uv8, w, h) if front else (0.0, None)
    occ = min(1.0, max(0.0, 1.0 - npx / hull_px)) if hull_px > 0 else 1.0
    uvk, zk = pdet.project(K, cam_pos, R_ros, obj["kp3"])
    slots = [int(i) for i in np.flatnonzero(obj["used"])]
    kpts, vis = np.zeros((4, 2)), [0, 0, 0, 0]
    if slots == [0, 1, 2, 3]:
        order = yl.order_top(uvk)
        kp_uv, kp_z = uvk[order], zk[order]
    else:
        kp_uv, kp_z = uvk, zk
    cu, _ = pdet.project(K, cam_pos, R_ros, np.asarray([obj["center"]]))
    for s in slots:
        if kp_z[s] <= 1e-3 or not yl.in_frame(kp_uv[s], w, h)[0]:
            continue
        kpts[s] = kp_uv[s]
        d = cu[0] - kp_uv[s]
        n = float(np.linalg.norm(d))
        q = kp_uv[s] + (VIS_INSET * d / n if n > 1e-9 else 0.0)
        col, row = int(math.floor(q[0])), int(math.floor(q[1]))
        vis[s] = 2 if 0 <= row < h and 0 <= col < w and bool(m[row, col]) else 1
    keep = box is not None and npx >= MIN_PIXELS and 1.0 - occ >= MIN_VISIBLE
    return {"value": int(obj["value"]), "cls": int(obj["cls"]), "name": obj["name"], "keep": bool(keep), "box": box, "px": int(npx),
            "hull_px": round(float(hull_px), 2), "hull_box": hull_box, "hull_inside": bool(front and np.all(yl.in_frame(uv8, w, h))),
            "occlusion": round(float(occ), 5), "kpts": [[round(float(a), 3), round(float(b), 3)] for a, b in kpts], "vis": vis}


def yolo_line(lab, w=pdet.WIDTH, h=pdet.HEIGHT):
    vals = [f"{min(1.0, max(0.0, v)):.6f}" for v in yl.yolo_box_vals(lab["box"], w, h)]
    for (u, v), s in zip(lab["kpts"], lab["vis"]):
        vals += ["0.000000", "0.000000", "0"] if s == 0 else [f"{min(1.0, max(0.0, u / w)):.6f}", f"{min(1.0, max(0.0, v / h)):.6f}", str(int(s))]
    return f"{int(lab['cls'])} " + " ".join(vals)


def draw(img_bgr, labels):
    """넣은 라벨의 상자·클래스 이름·점 (번호, 보임은 채운 원, 가림은 빈 원) 을 그린 사본."""
    import cv2

    out = img_bgr.copy()
    for lab in labels:
        if not lab["keep"]:
            continue
        col = CLASS_BGR[lab["cls"] % len(CLASS_BGR)]
        x0, y0, x1, y1 = (int(round(v)) for v in lab["box"])
        cv2.rectangle(out, (x0, y0), (x1 - 1, y1 - 1), col, 2)
        cv2.putText(out, itm.CLASSES[lab["cls"]], (x0, max(14, y0 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2, cv2.LINE_AA)
        for i, ((u, v), s) in enumerate(zip(lab["kpts"], lab["vis"])):
            if s == 0:
                continue
            p = (int(round(u)), int(round(v)))
            cv2.circle(out, p, 4, (255, 255, 255) if s == 2 else (0, 0, 0), -1 if s == 2 else 2, cv2.LINE_AA)
            cv2.putText(out, str(i), (p[0] + 5, p[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def split_parts(scenes, n_parts=N_PARTS, seed=0):
    """장면 번호 목록 → {장면: 묶음 1..n_parts} (seed 로 섞어 차례로 나눔)."""
    order = [scenes[i] for i in np.random.default_rng(seed).permutation(len(scenes))]
    return {s: 1 + i % n_parts for i, s in enumerate(order)}


def hours(n_images, labels):
    """예상 라벨링 시간 [h] (TIME_S 가정). labels = 넣은 라벨 목록."""
    pts = sum(sum(1 for s in lab["vis"] if s == 2) for lab in labels)
    return (TIME_S["image"] * n_images + TIME_S["box"] * len(labels) + TIME_S["point"] * pts) / 3600.0


def guide_text():
    names = "\n".join(f"{i}. {c} — {d}" for i, (c, d) in enumerate(zip(itm.CLASSES, (
        "빨간 큐브 (한 변 4.8 cm)", "초록 큐브", "파란 큐브", "약통 (뚜껑 달린 알약 병, 높이 약 10 cm)",
        "약상자 (성분명·알약 그림이 있는 납작한 상자)", "주사기 (가늘고 긴 몸통·밀대와 바늘 캡, 탁자에 누워 있음)",
        "바이알 (높이 약 5 cm 작은 주사약 병, 색 뚜껑)", "메스 상자 (위 면에 메스 그림과 STERILE SCALPEL 글씨)"))))
    return f"""운반 물건 라벨링 안내 (pick_items_v1)

이 사진들은 병원 로봇의 마스트 카메라 (차체 위 왼쪽·오른쪽 두 대) 에서 탁자 위 물건을 본 것입니다.
사진마다 아래 8가지 물건을 찾아 상자 (네모 칸) 를 그리고, 물건마다 정해진 점을 찍어 주세요.

클래스 (번호 — 이름 — 설명)
{names}

상자 규칙
1. 보이는 부분만 꼭 맞게 감쌉니다. 가려진 부분을 짐작해서 크게 그리지 않습니다.
2. 화면 가장자리에 잘린 물체도 보이는 부분만 그립니다.
3. 아주 작은 물체 (보이는 부분이 대략 10×10 화소 미만) 나 4분의 3 넘게 가려진 물체는 그리지 않습니다.
4. 노랑·흰·검정·회색 큐브, 글씨나 뚜껑이 없는 단색 상자·원기둥·공은 운반 물건이 아니므로 그리지 않습니다.
   로봇 팔·탁자·의자 같은 가구도 그리지 않습니다.
5. 약상자와 메스 상자는 겉 그림으로 가릅니다. 메스 그림이나 SCALPEL 글씨가 있으면 메스 상자입니다.
   상자가 뒤집혀 위 면에 바코드만 보이면 옆면 글씨 (STERILE SCALPEL 또는 약 이름) 로 가립니다.
6. 약통 (크고 흰 병) 과 바이알 (작은 유리병) 은 크기로 가릅니다.

점 규칙 (점 자리 0–3. 보이는 점만 찍고, 안 보이는 점은 비웁니다)
- 큐브·약상자·메스 상자. 윗면 꼭짓점 4개입니다. 화면에서 가장 위에 있는 꼭짓점이 0 이고, 거기서 시계 방향으로 1·2·3 입니다.
- 주사기. 점 0 = 바늘 쪽 끝 (바늘 캡 끝), 점 2 = 밀대 끝 (엄지로 누르는 쪽 끝) 입니다. 점 1·3 은 비웁니다.
- 약통·바이알. 점 0 = 뚜껑 윗면 가운데입니다. 점 1·2·3 은 비웁니다.
- examples 폴더의 보기 사진에 상자와 점을 그려 두었습니다 (흰 원 = 보이는 점, 옆 숫자 = 점 자리).
- items_overview.jpg 에 클래스마다 실제 모양 (변형 22가지) 을 모아 두었습니다.

Roboflow 에서 라벨링할 때
- 상자 도구로 물건을 감싸고 클래스를 먼저 고른 뒤 점을 끌어 놓습니다. 클래스를 나중에 바꾸면 점이 기본 자리로 돌아갈 수 있습니다.
- 점 이름. 큐브·약상자·메스 상자는 0·1·2·3 (위 점 규칙 그대로), 주사기는 needle (점 0)·plunger (점 2), 약통·바이알은 cap (점 0) 입니다.
- 상자를 그리면 점이 모두 기본 상태 (Visible) 로 나타납니다. 안 보이는 점은 가려졌든 화면 밖이든 점을 오른쪽 클릭해 Deleted 로 바꿉니다.
  그대로 두면 엉뚱한 자리가 보이는 점으로 저장됩니다. 상자를 오른쪽 클릭해 Edit Keypoint Visibility 로 한꺼번에 고칠 수도 있습니다.
- Roboflow 를 쓰면 아래 저장 형식은 신경 쓰지 않아도 됩니다.

저장 형식 (Roboflow 없이 직접 저장할 때, YOLO-pose)
- 사진과 같은 이름의 .txt 파일에 물건 하나당 한 줄로 저장합니다.
- 한 줄은 "클래스 가운데x 가운데y 폭 높이 x0 y0 v0 x1 y1 v1 x2 y2 v2 x3 y3 v3" 입니다. 값은 사진 폭·높이로 나눈 0–1 값입니다.
- v 는 보이는 점이면 2, 비운 점이면 0 입니다 (비운 점은 x·y 도 0).
- 도구 예. CVAT (점 4개 skeleton 을 만들고 Ultralytics YOLO Pose 로 내보내기), X-AnyLabeling. 클래스 순서는 classes.txt 와 같아야 합니다.

헷갈리면 그리지 말고 사진 이름을 적어 두었다가 물어보세요.
"""


def pick_examples(scene_info, n):
    """보기 장면 n 개. 넣은 라벨의 클래스 가짓수가 많은 장면부터 (같으면 라벨 수, 그다음 장면 번호)."""
    order = sorted(scene_info, key=lambda s: (-len(scene_info[s]["classes"]), -scene_info[s]["labels"], s))
    return set(order[:n])


def build(root, set_name="M", n_examples=3, n_samples=50, seed=0, n_main=500, scenario=None):
    """묶음을 만들고 stats dict 를 돌려준다. 보기 장면을 고른 뒤 남은 장면 중 번호 순 n_main 개가 라벨링 사진이다 (나머지는 안 씀)."""
    import cv2
    import yaml

    here = os.path.dirname(os.path.abspath(__file__))
    scenario = scenario or os.path.join(here, "..", "config", "deliver_items_yolo.yaml")
    icfg = yaml.safe_load(open(scenario))["items"]
    variants = itm.load_variants(icfg, json.load(open(os.path.join(here, "..", icfg["meta"])))["assets"])
    cap = os.path.join(root, "capture", set_name)
    raws = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(cap, "raw", "*.json")))]
    recs, scene_info, missing = [], {}, 0  # 1차: 라벨 계산
    for raw in raws:
        objs = objects_of(raw, variants)
        sc = int(raw["scene"])
        info = scene_info.setdefault(sc, {"classes": set(), "labels": 0})
        for cam in raw["cams"]:
            name = os.path.splitext(os.path.basename(cam["img"]))[0]
            src_img, src_mask = os.path.join(cap, cam["img"]), os.path.join(cap, cam["mask"])
            if not (os.path.exists(src_img) and os.path.exists(src_mask)):
                missing += 1
                continue
            mask = cv2.imread(src_mask, cv2.IMREAD_UNCHANGED)
            labs = [label_object(o, np.asarray(cam["K"]), np.asarray(cam["pos"]), np.asarray(cam["R_ros"]), mask) for o in objs]
            kd = [d for lab in labs if lab["keep"] for d in yl.corner_mask_dist(lab, mask == lab["value"])]
            recs.append({"raw": raw, "cam": cam, "name": name, "img": src_img, "mask": src_mask, "labs": labs, "kd": kd, "scene": sc})
            info["classes"] |= {lab["cls"] for lab in labs if lab["keep"]}
            info["labels"] += sum(lab["keep"] for lab in labs)
    ex_scenes = pick_examples(scene_info, n_examples) if n_examples else set()
    rest = sorted(s for s in scene_info if s not in ex_scenes)
    main_scenes, unused = rest[:n_main], rest[n_main:]
    parts = split_parts(main_scenes, N_PARTS, seed)
    for d in ["answer_key/labels", "answer_key/masks", "answer_key/raw", "examples", "samples"] + [f"images/part{p}" for p in range(1, N_PARTS + 1)]:
        os.makedirs(os.path.join(root, d), exist_ok=True)
    st = {"images": 0, "examples": 0, "blank": 0, "stale": 0, "per_class": {c: 0 for c in itm.CLASSES},
          "per_class_points": {c: 0 for c in itm.CLASSES}, "labels_per_image": [], "box_err": [], "kp_dist": [],
          "parts": {p: {"images": 0, "labels": []} for p in range(1, N_PARTS + 1)}, "dropped_small": 0}
    main_recs = []
    for r in recs:  # 2차: 쓰기 (안 쓰는 장면은 건너뜀)
        sc = r["scene"]
        if sc not in ex_scenes and sc not in parts:
            continue
        kept = [lab for lab in r["labs"] if lab["keep"]]
        with open(os.path.join(root, "answer_key", "labels", f"{r['name']}.txt"), "w") as f:
            f.write("".join(yolo_line(lab) + "\n" for lab in kept))
        shutil.copyfile(r["mask"], os.path.join(root, "answer_key", "masks", f"{r['name']}.png"))
        shutil.copyfile(os.path.join(cap, "raw", f"{r['raw']['fid']}.json"), os.path.join(root, "answer_key", "raw", f"{r['raw']['fid']}.json"))
        if sc in ex_scenes:
            cv2.imwrite(os.path.join(root, "examples", f"{r['name']}.jpg"), draw(cv2.imread(r["img"]), r["labs"]), [cv2.IMWRITE_JPEG_QUALITY, 92])
            st["examples"] += 1
            continue
        st["blank"] += int(r["cam"]["std"] < 2.0)
        st["stale"] += int(r["cam"]["stale"])
        st["dropped_small"] += sum(1 for lab in r["labs"] if lab["px"] > 0 and not lab["keep"])
        for lab in kept:
            if lab["cls"] in BOX_LIKE:
                e = yl.box_side_err(lab)
                if e is not None:
                    st["box_err"].append(e)
        st["kp_dist"] += r["kd"]
        p = parts[sc]
        shutil.copyfile(r["img"], os.path.join(root, f"images/part{p}", f"{r['name']}.jpg"))
        st["images"] += 1
        st["parts"][p]["images"] += 1
        st["parts"][p]["labels"] += kept
        st["labels_per_image"].append(len(kept))
        for lab in kept:
            st["per_class"][itm.CLASSES[lab["cls"]]] += 1
            st["per_class_points"][itm.CLASSES[lab["cls"]]] += sum(1 for s_ in lab["vis"] if s_ == 2)
        main_recs.append(r)
    rng = np.random.default_rng(seed + 1)
    for i in rng.choice(len(main_recs), size=min(n_samples, len(main_recs)), replace=False):
        r = main_recs[int(i)]
        cv2.imwrite(os.path.join(root, "samples", f"{r['name']}.jpg"), draw(cv2.imread(r["img"]), r["labs"]), [cv2.IMWRITE_JPEG_QUALITY, 92])
    with open(os.path.join(root, "classes.txt"), "w") as f:
        f.write("\n".join(itm.CLASSES) + "\n")
    with open(os.path.join(root, "data.yaml"), "w") as f:
        f.write("# 라벨을 넣은 뒤 학습·검증으로 나눠 train·val 을 바꿔 쓴다 (같은 장면 두 장은 같은 쪽에)\n")
        yaml.safe_dump({"path": root, "train": "images", "val": "images", "names": dict(enumerate(itm.CLASSES)),
                        "kpt_shape": [4, 3], "flip_idx": list(itm.FLIP_IDX)}, f, sort_keys=False, allow_unicode=True)
    with open(os.path.join(root, "LABELING_GUIDE.txt"), "w") as f:
        f.write(guide_text())
    lpi = np.array(st["labels_per_image"]) if st["labels_per_image"] else np.zeros(1)
    be, kd = np.array(st["box_err"]), np.array(st["kp_dist"])
    hrs = {p: round(hours(v["images"], v["labels"]), 3) for p, v in st["parts"].items()}
    out = {"label_rule": itm.KPT_RULE, "classes": list(itm.CLASSES), "images": st["images"], "examples": st["examples"],
           "scenes": {"captured": len(scene_info), "main": len(main_scenes), "examples": sorted(ex_scenes), "unused": unused},
           "example_classes": {str(s): sorted(itm.CLASSES[c] for c in scene_info[s]["classes"]) for s in sorted(ex_scenes)},
           "missing": missing, "blank": st["blank"], "stale": st["stale"],
           "per_class": st["per_class"], "per_class_points": st["per_class_points"],
           "labels_per_image": {"mean": round(float(lpi.mean()), 3), "max": int(lpi.max()), "zero_frac": round(float(np.mean(lpi == 0)), 4),
                                "hist": {str(k): int(np.sum(lpi == k)) for k in range(int(lpi.max()) + 1)}},
           "labels": int(sum(st["per_class"].values())), "dropped_small": st["dropped_small"],
           "parts": {str(p): {"images": v["images"], "labels": len(v["labels"]), "hours_est": hrs[p]} for p, v in st["parts"].items()},
           "time_assumption_s": TIME_S,
           "box_err_px": {"n": int(be.size), "p99": round(float(np.percentile(be, 99)), 3) if be.size else None, "max": round(float(be.max()), 3) if be.size else None},
           "kp_mask_dist_px": {"n": int(kd.size), "frac_le_2": round(float(np.mean(kd <= 2.0)), 5) if kd.size else None},
           "criteria": {k: list(v) if isinstance(v, tuple) else v for k, v in CRITERIA.items()}}
    lo, hi = CRITERIA["labels_per_image"]
    out["pass"] = {"blank_stale_0": st["blank"] == 0 and st["stale"] == 0, "files": missing == 0,
                   "density": lo <= out["labels_per_image"]["mean"] <= hi and out["labels_per_image"]["max"] <= CRITERIA["max_per_image"]
                   and out["labels_per_image"]["zero_frac"] <= CRITERIA["zero_frac"],
                   "per_class": min(st["per_class"].values()) >= CRITERIA["per_class"],
                   "box_err": be.size > 0 and out["box_err_px"]["p99"] <= CRITERIA["box_err_p99"],
                   "kp_mask": kd.size > 0 and out["kp_mask_dist_px"]["frac_le_2"] >= CRITERIA["kp_frac_2px"],
                   "hours": max(hrs.values()) <= CRITERIA["hours_per_part"]}
    with open(os.path.join(root, "stats.json"), "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--set", default="M")
    ap.add_argument("--examples", type=int, default=3, help="보기 장면 수 (클래스 가짓수가 많은 장면)")
    ap.add_argument("--main", type=int, default=500, help="라벨링 장면 수 (장면마다 사진 2장)")
    ap.add_argument("--samples", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = build(os.path.expanduser(args.root), args.set, args.examples, args.samples, args.seed, args.main)
    print(json.dumps({k: out[k] for k in ("images", "examples", "scenes", "labels", "per_class", "labels_per_image", "parts", "box_err_px",
                                          "kp_mask_dist_px", "pass")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
