# B 무작위 장면의 값 뽑기 (정차·카메라 흔들림·팔·큐브·방해 물체·조명·재질, numpy 만, Kit 없음). 같은 seed 면 같은 장면
"""YOLO 데이터 취득 계획 Y4.

sample_scene(rng, ctx, dr) 가 장면 하나의 무작위 값을 일반 타입 dict 로 낸다. Kit 쪽 (yolo_capture.DomainRandomizer) 은 이 dict 를
장면에 적용만 한다. 범위는 시나리오 capture.dr 이고, 없는 키는 DEFAULT_DR 을 쓴다.

- 정차. 정거장 탁자 도킹 자세에서 틈·옆·yaw 를 흔든다 (pick_geometry.stop_pose_for, 가장 가까운 모서리 기준 틈).
- 카메라 장착 흔들림. 위치 ±cam_dp, 각 ±cam_drpy_deg (카메라 자기 축, yolo_labels.jittered_mount).
- 팔. A 관절 기록 / 접은·준비 자세 / 준비 자세 둘레 무작위. 캡슐 (franka_kin.capsule_points) 이 탁자·차체·마스트·LiDAR 와
  clear 안으로 들어오면 다시 뽑는다 (자기 충돌이 꺼져 있어 겹친 그림이 나오지 않게).
- 큐브. 클래스마다 0/1개 (셋 다 p_all, 빈 장면 p_empty). 자리는 탁자 위 균등이고, 두 카메라 중 하나의 화면 안 (가장자리 margin_px)
  이며, 서로·방해 물체·팔 캡슐과 clear 넘게 떨어진다. yaw 는 0–90° 균등.
- 방해 물체. 상자·원기둥·구 (크기 distractor_size) 와 클래스 크기 큐브 (NEG_CUBE_COLORS). 색은 클래스 색과 색상이 HUE_GAP 넘게
  떨어지거나 채도가 낮다 (≤ LOW_SAT).
- 조명. 전체 세기 배율, 색온도, 돔 회전, 돔 HDRI 번호. 재질. 탁자 덮개·바닥 색 (원래 색 둘레 색상·채도·명도), roughness, 덮개 텍스처 번호.
- 물건 시나리오 (ctx["items"] 가 있을 때, 2026-11-30). 큐브 대신 sample_items 가 큐브·물건을 함께 놓는다 (나머지 값 뽑기는 같다).
  ctx 에 items 가 없으면 이 갈래를 타지 않아 큐브 시나리오는 같은 seed 면 같은 장면이다.
"""
import colorsys
import math

import numpy as np

import basket as bk
import franka_kin as fk
import items as itm
import pick_detect as pdet
import pick_geometry as pg
import yolo_labels as yl

DEFAULT_DR = {
    "stations": {"pharmacy": 0.7, "ward_a": 0.1, "ward_b": 0.1, "ward_c": 0.1},
    "gap": [0.03, 0.12], "lateral": 0.10, "yaw_deg": 10.0,
    "p_all": 0.6, "p_empty": 0.08,
    "n_distractors": [0, 6], "distractor_size": [0.02, 0.12], "p_neg_cube": 0.3,
    "arm": {"library": 0.7, "stow_ready": 0.2, "random": 0.1, "random_span": 0.5},
    "clear": 0.01, "margin_px": 30, "edge": 0.03,
    "light_scale": [0.4, 1.6], "color_temp": [4000.0, 6500.0],
    "hue": 0.08, "sv": [0.7, 1.3], "roughness": [0.3, 0.9], "p_texture": 0.3, "p_floor": 0.5,
    "cam_dp": 0.01, "cam_drpy_deg": 1.0,
}
HUE_GAP, LOW_SAT = 60.0, 0.15  # [deg], 채도 (이하면 색상과 상관없이 허용)
NEG_CUBE_COLORS = {"yellow": (0.74, 0.80, 0.10), "white": (0.85, 0.85, 0.85), "black": (0.04, 0.04, 0.04), "gray": (0.40, 0.40, 0.40)}
ROBOT_BOXES = bk.MAST + bk.LIDAR + bk.DECK  # base_link 기준 (가운데, 반길이). 팔 받침 (ARM_BASE) 은 팔 캡슐 시작점이라 뺀다
SHAPES = ("box", "cylinder", "sphere")


def merged(dr):
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULT_DR.items()}
    for k, v in (dr or {}).items():
        out[k] = {**out[k], **v} if isinstance(out.get(k), dict) and isinstance(v, dict) else v
    return out


def hue_deg(rgb):
    return colorsys.rgb_to_hsv(*map(float, rgb))[0] * 360.0


def hue_dist(a, b):
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


def color_ok(rgb, class_hues):
    """방해 물체 색 규칙. 채도가 낮거나, 모든 클래스 색과 색상이 HUE_GAP 넘게 떨어진다."""
    s = colorsys.rgb_to_hsv(*map(float, rgb))[1]
    return s <= LOW_SAT or min(hue_dist(hue_deg(rgb), c) for c in class_hues) > HUE_GAP


def sample_color(rng, class_hues):
    for _ in range(200):
        if rng.random() < 0.4:  # 흰·회색·검정 쪽
            rgb = colorsys.hsv_to_rgb(rng.uniform(0, 1), rng.uniform(0, LOW_SAT), rng.uniform(0.05, 0.95))
        else:
            rgb = colorsys.hsv_to_rgb(rng.uniform(0, 1), rng.uniform(0.4, 1.0), rng.uniform(0.3, 1.0))
        rgb = [round(float(c), 4) for c in rgb]  # 반올림한 값으로 규칙을 본다 (채도 경계)
        if color_ok(rgb, class_hues):
            return rgb
    return [0.5, 0.5, 0.5]


def jitter_color(rng, rgb, dr):
    h, s, v = colorsys.rgb_to_hsv(*map(float, rgb))
    h = (h + rng.uniform(-dr["hue"], dr["hue"])) % 1.0
    s = min(1.0, s * rng.uniform(*dr["sv"]))
    v = min(1.0, v * rng.uniform(*dr["sv"]))
    return [round(float(c), 4) for c in colorsys.hsv_to_rgb(h, s, v)]


def base_R(yaw):
    return pdet.rot_z(yaw)


def table_box_base(T, bp, bR):
    """탁자 (바닥부터 윗면까지 통짜) 를 base_link 기준 상자 (가운데, 회전, 반길이) 로."""
    c_w = np.array([T.c[0], T.c[1], T.height / 2.0])
    return bR.T @ (c_w - bp), bR.T @ pdet.rot_z(T.yaw), np.array([T.depth / 2, T.width / 2, T.height / 2])


def arm_ok(q7, boxes, clear):
    """팔 캡슐이 상자들 (base_link 기준 (가운데, 회전, 반길이)) 과 clear 넘게 떨어졌는지."""
    P, r, _ = fk.capsule_points(np.asarray(q7, dtype=float))
    return all(float((fk.point_box_dist(P, c, R, h) - r).min()) >= clear for c, R, h in boxes)


def sample_arm(rng, ctx, dr, boxes):
    """(방식, 관절 9) . 캡슐 겹침이면 같은 방식에서 다시 뽑고, 끝내 안 되면 접은 자세."""
    a = dr["arm"]
    lib = ctx.get("arm_library") or []
    modes, p = ["library", "stow_ready", "random"], np.array([a["library"] if lib else 0.0, a["stow_ready"], a["random"]], dtype=float)
    mode = modes[int(rng.choice(3, p=p / p.sum()))]
    lo, hi = fk.joint_limits(0.05)
    ready = np.asarray(ctx["ready9"], dtype=float)
    for _ in range(50):
        if mode == "library":
            q = np.asarray(lib[int(rng.integers(len(lib)))], dtype=float)
        elif mode == "stow_ready":
            q = np.asarray(ctx["stow9"] if rng.random() < 0.5 else ready, dtype=float)
        else:
            q = ready.copy()
            q[:7] = np.clip(ready[:7] + rng.uniform(-a["random_span"], a["random_span"], 7), lo, hi)
        if arm_ok(q[:7], boxes, dr["clear"]):
            return mode, [float(v) for v in q]
    return "stow_ready", [float(v) for v in ctx["stow9"]]


def visible(p, cams, margin, need="any"):
    """점 p 가 카메라 화면 안 (가장자리 margin) 인지. need = any (하나라도) | all (모두)."""
    hits = []
    for K, cpos, R_ros in cams:
        uv, z = pdet.project(K, cpos, R_ros, np.asarray([p], dtype=float))
        hits.append(bool(z[0] > 0.05 and margin <= uv[0, 0] < pdet.WIDTH - margin and margin <= uv[0, 1] < pdet.HEIGHT - margin))
    return all(hits) if need == "all" else any(hits)


def place_on_table(rng, T, half, cams, occupied, caps_w, dr, need="any"):
    """탁자 위 자리 (가운데 world, yaw) 또는 None. half = 반길이 (x, y, z). occupied = [(xy, 반지름)], caps_w = (점, 반지름) world.
    need 는 visible 과 같다 (물건 시나리오는 dr.items.visible)."""
    rad = float(np.hypot(half[0], half[1]))
    ex, ey = T.depth / 2 - dr["edge"] - rad, T.width / 2 - dr["edge"] - rad
    if ex <= 0 or ey <= 0:
        return None
    P, r = caps_w
    for _ in range(200):
        xy = T.to_world((rng.uniform(-ex, ex), rng.uniform(-ey, ey)))
        p = np.array([xy[0], xy[1], T.height + half[2]])
        if not visible(p, cams, dr["margin_px"], need):
            continue
        if any(np.hypot(*(xy - o)) < rad + orad + dr["clear"] for o, orad in occupied):
            continue
        yaw = float(rng.uniform(0.0, 2.0 * math.pi))
        if float((fk.point_box_dist(P, p, pdet.rot_z(yaw), half) - r).min()) < dr["clear"]:
            continue
        occupied.append((xy, rad))
        return [float(v) for v in p], yaw
    return None


def sample_items(rng, ctx, dr, T, cams, occupied, caps_w):
    """물건 시나리오 장면의 (빈 장면, 큐브 3칸 목록, 물건 목록).

    물건 수 n 은 dr.items (n_objects 중 p_objects 확률) 이고, 화면 조건은 dr.items.visible (any | all) 이다. 클래스는 items.CLASSES 8개에서 겹치지 않게 n 개를 뽑아 뽑힌 순서대로 놓는다.
    큐브 클래스는 큐브 자리 뽑기와 같고, 물건 클래스는 그 클래스 변형 하나 (같은 확률) + 쉬는 자세 (items.sample_rest) + place_on_table 이다.
    물건 = {slot, name, cls, pos (자산 뿌리 world), quat_wxyz, scale, box {c, yaw, half} (쉬는 틀 상자), rest {R, o, how}}."""
    ic = dr.get("items") or {}
    n_opts, p_opts = list(ic.get("n_objects", [1, 2, 3, 4])), np.asarray(ic.get("p_objects", [0.2, 0.35, 0.3, 0.15]), dtype=float)
    cubes, out = [None] * itm.N_CUBE, []
    if rng.random() < dr["p_empty"]:
        return True, cubes, out
    n = int(n_opts[int(rng.choice(len(n_opts), p=p_opts / p_opts.sum()))])
    by_cls = {}
    for v in ctx["items"]:
        by_cls.setdefault(v["cls"], []).append(v)
    half_c, need = np.full(3, yl.HALF), ic.get("visible", "any")
    for c in (int(x) for x in rng.choice(len(itm.CLASSES), size=n, replace=False)):
        if c < itm.N_CUBE:
            spot = place_on_table(rng, T, half_c, cams, occupied, caps_w, dr, need)
            cubes[c] = None if spot is None else {"k": c, "pos": spot[0], "yaw": spot[1]}
            continue
        vs = by_cls[itm.CLASSES[c]]
        v = vs[int(rng.integers(len(vs)))]
        rest = itm.sample_rest(rng, v)
        spot = place_on_table(rng, T, rest["half"], cams, occupied, caps_w, dr, need)
        if spot is None:
            continue
        p0, Rw = itm.pose_world(spot[0], spot[1], rest)
        out.append({"slot": int(v["slot"]), "name": v["name"], "cls": c, "pos": [float(x) for x in p0],
                    "quat_wxyz": [float(x) for x in itm.quat_wxyz(Rw)], "scale": float(v["scale"]),
                    "box": {"c": spot[0], "yaw": float(spot[1]), "half": [float(x) for x in rest["half"]]},
                    "rest": {"R": np.asarray(rest["R"]).tolist(), "o": [float(x) for x in rest["o"]], "how": rest["how"]}})
    return False, cubes, out


def sample_scene(rng, ctx, dr=None):
    """장면 하나의 무작위 값 (일반 타입 dict). ctx 는 tables (이름 → pick_geometry.Table), laterals (정거장 → 도킹 옆 목록),
    base_z, stow9, ready9, arm_library (관절 9 목록), class_colors, table_colors (정거장 → rgb), floor_color, n_textures, n_hdris."""
    dr = merged(dr)
    names = list(dr["stations"])
    p = np.array([dr["stations"][n] for n in names], dtype=float)
    st = names[int(rng.choice(len(names), p=p / p.sum()))]
    T = ctx["tables"][st]
    lat0 = float(rng.choice(ctx["laterals"].get(st, [0.0])))
    x, y, yaw = pg.stop_pose_for(T, rng.uniform(*dr["gap"]), lat0 + rng.uniform(-dr["lateral"], dr["lateral"]),
                                 rng.uniform(-dr["yaw_deg"], dr["yaw_deg"]))
    bp, bR = np.array([x, y, ctx["base_z"]]), base_R(yaw)
    mounts = []
    for side in pdet.SIDES:
        dp = rng.uniform(-dr["cam_dp"], dr["cam_dp"], 3)
        drpy = np.radians(rng.uniform(-dr["cam_drpy_deg"], dr["cam_drpy_deg"], 3))
        mounts.append({"side": side, "dp": [float(v) for v in dp], "drpy": [float(v) for v in drpy]})
    K = pdet.intrinsics()
    cams = [(K, *yl.camera_from_mount(bp, bR, *yl.jittered_mount(m["side"], m["dp"], m["drpy"]))) for m in mounts]
    boxes = [(np.asarray(c, float), np.eye(3), np.asarray(h, float)) for c, h in ROBOT_BOXES] + [table_box_base(T, bp, bR)]
    mode, q9 = sample_arm(rng, ctx, dr, boxes)
    P_b, r_cap, _ = fk.capsule_points(np.asarray(q9[:7]))
    caps_w = (bp + P_b @ bR.T, r_cap)
    class_hues = [hue_deg(c) for c in ctx["class_colors"]]
    items_out = None
    if ctx.get("items"):  # 물건 시나리오 (큐브도 물건 클래스로 같이 뽑는다)
        occupied, half_c = [], np.full(3, yl.HALF)  # half_c 는 아래 방해 물체 (클래스 크기 큐브) 가 쓴다
        empty, cubes, items_out = sample_items(rng, ctx, dr, T, cams, occupied, caps_w)
    else:
        empty = bool(rng.random() < dr["p_empty"])
        if empty:
            present = [False] * len(ctx["class_colors"])
        elif rng.random() < dr["p_all"]:
            present = [True] * len(ctx["class_colors"])
        else:
            while True:
                present = [bool(rng.random() < 0.5) for _ in ctx["class_colors"]]
                if any(present):
                    break
        occupied, cubes = [], []
        half_c = np.full(3, yl.HALF)
        for k, on in enumerate(present):
            spot = place_on_table(rng, T, half_c, cams, occupied, caps_w, dr) if on else None
            cubes.append(None if spot is None else {"k": k, "pos": spot[0], "yaw": spot[1]})
    dists, counts = [], {s: 0 for s in SHAPES}
    for _ in range(int(rng.integers(dr["n_distractors"][0], dr["n_distractors"][1] + 1))):
        if rng.random() < dr["p_neg_cube"]:
            shape, half = "box", half_c.copy()
            color = list(NEG_CUBE_COLORS[list(NEG_CUBE_COLORS)[int(rng.integers(len(NEG_CUBE_COLORS)))]])
        else:
            shape = SHAPES[int(rng.integers(len(SHAPES)))]
            a, b = dr["distractor_size"]
            if shape == "box":
                half = rng.uniform(a, b, 3) / 2
            elif shape == "cylinder":
                rr = rng.uniform(a, b) / 2
                half = np.array([rr, rr, rng.uniform(a, b) / 2])
            else:
                rr = rng.uniform(a, b) / 2
                half = np.full(3, rr)
            color = sample_color(rng, class_hues)
        spot = place_on_table(rng, T, half, cams, occupied, caps_w, dr)
        if spot is None:
            continue
        dists.append({"shape": shape, "slot": counts[shape], "pos": spot[0], "yaw": spot[1], "half": [float(v) for v in half],
                      "color": [float(c) for c in color]})
        counts[shape] += 1
    tex = int(rng.integers(ctx["n_textures"])) if ctx.get("n_textures") and rng.random() < dr["p_texture"] else None
    return {"station": st, "base": [float(x), float(y), float(yaw)], "mounts": mounts, "arm": {"mode": mode, "q": q9},
            "empty": empty, "cubes": cubes, "distractors": dists, **({"items": items_out} if items_out is not None else {}),
            "lights": {"scale": float(rng.uniform(*dr["light_scale"])), "color_temp": float(rng.uniform(*dr["color_temp"])),
                       "dome_rot_deg": float(rng.uniform(0.0, 360.0)), "hdri": int(rng.integers(ctx["n_hdris"])) if ctx.get("n_hdris") else None},
            "materials": {"table": {"color": jitter_color(rng, ctx["table_colors"][st], dr), "roughness": float(rng.uniform(*dr["roughness"])),
                                    "texture": tex},
                          "floor": {"on": bool(rng.random() < dr["p_floor"]), "color": jitter_color(rng, ctx["floor_color"], dr),
                                    "roughness": float(rng.uniform(*dr["roughness"]))}}}
