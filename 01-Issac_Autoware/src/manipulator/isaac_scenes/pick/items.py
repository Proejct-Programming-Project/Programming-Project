# 운반 물건 (큐브 3색 + 약통·약상자·주사기·바이알·메스 상자) 의 클래스·변형·쉬는 자세·라벨 점·메시를 한곳에 둔다 (numpy 만, Kit 없음)
"""운반 물건 늘리기 1단계 (계획 2026-11-30, context-notes 같은 날 절).

좌표.
- 변형 (variant) 의 자기 좌표는 SimReady 는 자산 뿌리, 직접 만든 것은 바닥 가운데 원점이다 (Z 위, 미터). 배율 scale 을 곱해 쓴다.
- 쉬는 자세 (rest) 는 회전 R 과 옮김 o 다. q = R @ (scale·p) + o 가 '쉬는 틀' 점이고, 그 상자는 가운데 (0, 0, hz)·반길이 half 다
  (q 의 가장 낮은 점 z = 0 이 탁자 윗면에 닿고, 가로 가운데가 원점).
- 놓기 (yolo_dr) 가 상자 가운데 c (world, z = 탁자 + hz) 와 yaw 를 정하면, 자산 뿌리 world 자세는
  p0 = c − (0, 0, hz) + Rz(yaw) @ o, 회전 Rz(yaw) @ R, 배율 scale 이다 (pose_world).

라벨 점 (KPT_RULE, 자리 4개, flip_idx FLIP_IDX).
- 큐브·약상자·메스 상자. 윗면 꼭짓점 4개 (쉬는 틀 상자의 윗면. 화면 순서는 yolo_labels.order_top).
- 주사기. 자리 0 = 바늘 쪽 끝, 자리 2 = 밀대 끝 (몸통 축 위 점). 약통·바이알. 자리 0 = 뚜껑 윗면 가운데.

쉬는 자세 종류 (REST_OF).
- upright. 자기 Z 를 위로 세운다 (약통·바이알).
- flat. 가장 얇은 축을 세워 넓은 면이 아래 (약상자·메스 상자). 윗면이 위인 쪽 확률 p_top_up.
- lying. 가장 긴 축을 눕히고 그 축 둘레 롤을 고른 뒤 (무게중심이 가장 낮은 롤 둘레), 긴 축 세로 단면의 아래 볼록 껍질에서
  무게중심 (상자 가운데로 근사) 아래 변이 탁자에 닿게 기울인다 (주사기).
"""
import math

import numpy as np

CLASSES = ("cube_red", "cube_green", "cube_blue", "pill_bottle", "medicine_box", "syringe", "vial", "scalpel_box")
N_CUBE = 3  # 0–2 는 pick_cube3_v1 (yolo_labels.CLASSES) 과 같은 번호
KPT_RULE = "items-pose4-v1"
FLIP_IDX = (0, 3, 2, 1)
KPT_SLOTS = {"pill_bottle": (0,), "vial": (0,), "syringe": (0, 2)}  # 없는 클래스 (큐브·상자류) 는 (0, 1, 2, 3) 윗면 꼭짓점
REST_OF = {"pill_bottle": "upright", "vial": "upright", "medicine_box": "flat", "scalpel_box": "flat", "syringe": "lying"}
ROLL_STEP_DEG, ROLL_STABLE_MM, ROLL_JITTER_DEG = 5.0, 1.0, 3.0
_SIGNS = np.array([[-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
                   [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1]], dtype=float)  # yolo_labels 와 같은 꼭짓점 순서


def kpt_slots(cls):
    return KPT_SLOTS.get(cls, (0, 1, 2, 3))


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def quat_wxyz(R):
    """회전 3×3 → 쿼터니언 (w, x, y, z), w ≥ 0."""
    R = np.asarray(R, dtype=float)
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = math.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k]) * 2
        q = [0.0] * 4
        q[0] = (R[k, j] - R[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (R[j, i] + R[i, j]) / s
        q[1 + k] = (R[k, i] + R[i, k]) / s
    q = np.array(q)
    return (q if q[0] >= 0 else -q) / np.linalg.norm(q)


def cylinder_points(r, h, z0=0.0, n=24):
    a = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    ring = np.stack([r * np.cos(a), r * np.sin(a)], axis=1)
    return np.concatenate([np.c_[ring, np.full(n, z0)], np.c_[ring, np.full(n, z0 + h)]])


def box_points(size):
    lx, ly, lz = (float(v) for v in size)
    return np.array([[sx * lx / 2, sy * ly / 2, z] for sx in (-1, 1) for sy in (-1, 1) for z in (0.0, lz)])


def vial_dims(v):
    """직접 만든 바이알 부품 (이름, 반지름, 아래 z, 높이). 몸통 0.74 h, 목 0.08 h (0.62 r), 알루미늄 띠 0.10 h (0.80 r), 뚜껑 0.08 h (0.84 r)."""
    r, h = float(v["radius"]), float(v["height"])
    parts, z = [], 0.0
    for name, fr, fh in (("body", 1.0, 0.74), ("neck", 0.62, 0.08), ("crimp", 0.80, 0.10), ("cap", 0.84, 0.08)):
        parts.append((name, r * fr, z, h * fh))
        z += h * fh
    return parts


def load_variants(items_cfg, meta_assets):
    """시나리오 items.variants + items_meta.json 의 assets → 변형 dict 목록 (pool 슬롯 = 목록 번호).

    변형 = {slot, name, cls, kind (simready|box|vial), scale, pts (배율 곱한 자기 좌표 볼록 점), kp_local {자리: 점}, ...원래 설정}."""
    out = []
    for slot, vc in enumerate(items_cfg["variants"]):
        v = dict(vc)
        if v["cls"] not in CLASSES[N_CUBE:]:
            raise ValueError(f"물건 클래스가 아니다: {v['cls']}")
        v["slot"] = slot
        if "simready" in v:
            m = meta_assets[v["simready"]]
            s = float(v.get("scale", m.get("scale") or 1.0))
            v.update(kind="simready", usd=m["usd"], scale=s, pts=s * np.asarray(m["hull"], dtype=float))
            lo, hi = s * np.asarray(m["bbox_min"]), s * np.asarray(m["bbox_max"])
            if v["cls"] == "syringe":  # 축 = 몸통 부품 가로 단면 가운데, 끝 = 전체 상자의 긴 축 양 끝
                a = int(m["long_axis"])
                barrel = next(p for p in m["parts"] if p["name"].startswith("barrel"))
                axis_pt = s * 0.5 * (np.asarray(barrel["min"]) + np.asarray(barrel["max"]))
                ends = {}
                for slot_k, sign in ((0, int(m["needle_sign"])), (2, -int(m["needle_sign"]))):
                    p = axis_pt.copy()
                    p[a] = hi[a] if sign > 0 else lo[a]
                    ends[slot_k] = p
                v["kp_local"] = ends
            elif v["cls"] in ("pill_bottle", "vial"):
                v["kp_local"] = {0: np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, hi[2]])}
        elif v.get("proc") == "box":
            v.update(kind="box", scale=1.0, pts=box_points(v["size"]))
        elif v.get("proc") == "vial":
            parts = vial_dims(v)
            pts = np.concatenate([cylinder_points(r, h, z0) for _, r, z0, h in parts])
            v.update(kind="vial", scale=1.0, pts=pts, kp_local={0: np.array([0.0, 0.0, float(v["height"])])})
        else:
            raise ValueError(f"변형 종류를 모른다: {vc}")
        out.append(v)
    return out


def _settle(q):
    """점 q (쉬는 틀 회전 뒤) → 옮김 o (가로 가운데 원점, 가장 낮은 점 z 0) 와 반길이."""
    lo, hi = q.min(axis=0), q.max(axis=0)
    o = np.array([-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]])
    return o, (hi - lo) / 2


def lying_tilt(q):
    """긴 축이 x 인 점 q → 아래 볼록 껍질 (x–z 단면) 중 상자 가운데 x 아래 변이 수평이 되게 y 축 둘레로 돌리는 회전."""
    xz = sorted({(float(a), float(b)) for a, b in q[:, [0, 2]]})
    lower = []
    for p in xz:
        while len(lower) >= 2 and ((lower[-1][0] - lower[-2][0]) * (p[1] - lower[-2][1]) - (lower[-1][1] - lower[-2][1]) * (p[0] - lower[-2][0])) <= 0:
            lower.pop()
        lower.append(p)
    xc = 0.5 * (q[:, 0].min() + q[:, 0].max())
    for (x0, z0), (x1, z1) in zip(lower[:-1], lower[1:]):
        if x0 <= xc <= x1 and x1 > x0:
            return rot_y(math.atan2(z1 - z0, x1 - x0))
    return np.eye(3)


def lying_R(v, roll):
    """lying 변형의 회전 (긴 축 → x, 롤, 기울기)."""
    P = np.asarray(v["pts"], dtype=float)
    a = int(np.argmax(P.max(axis=0) - P.min(axis=0)))
    A = np.eye(3) if a == 0 else (rot_z(-math.pi / 2) if a == 1 else rot_y(math.pi / 2))  # 긴 축을 x 로
    R0 = rot_x(roll) @ A
    return lying_tilt(P @ R0.T) @ R0


def stable_rolls(v):
    """lying 변형의 롤 격자 중 무게중심 (상자 가운데로 근사) 높이가 최저 + ROLL_STABLE_MM 안인 롤 [rad]."""
    if "_rolls" not in v:
        P = np.asarray(v["pts"], dtype=float)
        c = 0.5 * (P.min(axis=0) + P.max(axis=0))
        rolls = np.radians(np.arange(0.0, 360.0, ROLL_STEP_DEG))
        hs = []
        for r in rolls:
            R = lying_R(v, r)
            q = P @ R.T
            hs.append(float((R @ c)[2] - q[:, 2].min()))
        hs = np.array(hs)
        v["_rolls"] = [float(r) for r in rolls[hs <= hs.min() + ROLL_STABLE_MM / 1000.0]]
    return v["_rolls"]


def sample_rest(rng, v, p_top_up=0.8, up=None, roll=None):
    """변형의 쉬는 자세 {R, o, half, how}. flat 은 변형 설정 p_top_up 이 있으면 그 값을 쓴다.

    up (flat, 윗면 위면 True) · roll (lying, rad) 을 주면 rng 를 쓰지 않고 그 자세로 둔다 (12-05 검증 영상의 고정 배치).
    None 이면 지금과 같아 rng 소비도 같다 (같은 seed 재현 유지)."""
    P = np.asarray(v["pts"], dtype=float)
    kind = REST_OF[v["cls"]]
    if kind == "upright":
        R, how = np.eye(3), "upright"
    elif kind == "flat":
        a = int(np.argmin(P.max(axis=0) - P.min(axis=0)))
        up = bool(rng.random() < float(v.get("p_top_up", p_top_up))) if up is None else bool(up)
        if a == 2:
            R = np.eye(3) if up else rot_x(math.pi)
        elif a == 0:
            R = rot_y(-math.pi / 2 if up else math.pi / 2)  # up 이면 자기 +x 면이 위 (rot_y(−90°) 가 +x 를 +z 로)
        else:
            R = rot_x(math.pi / 2 if up else -math.pi / 2)
        how = "flat_up" if up else "flat_down"
    else:
        if roll is None:
            rolls = stable_rolls(v)
            roll = float(rolls[int(rng.integers(len(rolls)))]) + math.radians(float(rng.uniform(-ROLL_JITTER_DEG, ROLL_JITTER_DEG)))
        R, how = lying_R(v, roll), f"lying_roll{math.degrees(roll):.1f}"
    o, half = _settle(P @ R.T)
    return {"R": R, "o": o, "half": half, "how": how}


def static_items(variants, tables, spots):
    """고정 배치 (12-05 검증 영상, 보이기만) → yolo_dr.sample_items 와 같은 물건 목록 (+ station).

    spots = [{name, station, at: [x, y] (탁자 좌표 m, x 는 탁자 안쪽 +, y 는 옆), yaw_deg (탁자 기준)}], tables = 이름 → Table.
    flat 은 윗면을 위로 (겉 그림이 보이게), lying 은 가장 낮은 안정 롤로 놓는다. 같은 변형을 두 번 쓰면 ItemPool 이 하나만 놓으므로 막는다."""
    by_name = {v["name"]: v for v in variants}
    names = [s["name"] for s in spots]
    if len(set(names)) != len(names):
        raise ValueError(f"고정 배치에 같은 변형이 두 번 있다: {names}")
    out = []
    for s in spots:
        v, T = by_name[s["name"]], tables[s["station"]]
        rest = sample_rest(None, v, up=True, roll=stable_rolls(v)[0] if REST_OF[v["cls"]] == "lying" else None)
        xy = T.to_world((float(s["at"][0]), float(s["at"][1])))
        c = [float(xy[0]), float(xy[1]), float(T.height + rest["half"][2])]
        yaw = float(T.yaw + math.radians(float(s.get("yaw_deg", 0.0))))
        p0, Rw = pose_world(c, yaw, rest)
        out.append({"slot": int(v["slot"]), "name": v["name"], "cls": CLASSES.index(v["cls"]), "pos": [float(x) for x in p0],
                    "quat_wxyz": [float(x) for x in quat_wxyz(Rw)], "scale": float(v["scale"]),
                    "box": {"c": c, "yaw": yaw, "half": [float(x) for x in rest["half"]]},
                    "rest": {"R": np.asarray(rest["R"]).tolist(), "o": [float(x) for x in rest["o"]], "how": rest["how"]},
                    "station": s["station"]})
    return out


def pose_world(c, yaw, rest):
    """상자 가운데 c (world) · yaw · 쉬는 자세 → (자산 뿌리 world 위치, 회전)."""
    Rz = rot_z(yaw)
    p0 = np.asarray(c, dtype=float) - np.array([0.0, 0.0, rest["half"][2]]) + Rz @ np.asarray(rest["o"], dtype=float)
    return p0, Rz @ np.asarray(rest["R"], dtype=float)


def to_world(v, p0, Rw, p_local):
    """배율 전 자기 좌표가 아닌, 배율을 곱한 자기 좌표 점 → world."""
    return np.asarray(p0, dtype=float) + np.asarray(p_local, dtype=float) @ np.asarray(Rw, dtype=float).T


def box_corners(c, yaw, half):
    """쉬는 틀 상자 꼭짓점 8개 world (0–3 윗면, 4–7 아랫면, yolo_labels 순서)."""
    return np.asarray(c, dtype=float) + (np.asarray(half, dtype=float) * _SIGNS) @ rot_z(yaw).T


def keypoints_world(v, c, yaw, rest):
    """라벨 점 4자리 world (4, 3) 와 쓰는 자리 bool (4,). 안 쓰는 자리는 0."""
    used = np.zeros(4, dtype=bool)
    out = np.zeros((4, 3))
    slots = kpt_slots(v["cls"])
    if slots == (0, 1, 2, 3):
        out[:] = box_corners(c, yaw, rest["half"])[:4]
    else:
        p0, Rw = pose_world(c, yaw, rest)
        for k in slots:
            out[k] = to_world(v, p0, Rw, v["kp_local"][k])
    used[list(slots)] = True
    return out, used


# ---- 직접 만든 물건 메시 (USD Mesh 용 점·면·UV·법선, faceVarying) ----

def _quad_mesh(quads, uvs, normals):
    pts, idx, st, nrm = [], [], [], []
    for quad, uv, n in zip(quads, uvs, normals):
        base = len(pts)
        pts += [tuple(map(float, p)) for p in quad]
        idx += [base, base + 1, base + 2, base + 3]
        st += [tuple(map(float, t)) for t in uv]
        nrm += [tuple(map(float, n))] * 4
    return {"points": pts, "counts": [4] * len(quads), "indices": idx, "st": st, "normals": nrm}


ATLAS = {"top": (0, 0), "bottom": (1, 0), "front": (2, 0), "back": (0, 1), "left": (1, 1), "right": (2, 1)}  # 3×2 칸 (열, 행), 행 0 이 그림 위


def atlas_uv(face):
    """3×2 칸 그림에서 면의 UV 사각 (u0, v0, u1, v1) (v 는 아래가 0)."""
    col, row = ATLAS[face]
    return col / 3.0, 1.0 - (row + 1) / 2.0, (col + 1) / 3.0, 1.0 - row / 2.0


def box_mesh(size):
    """바닥 가운데 원점 상자 (길이 x, 폭 y, 높이 z). 면마다 atlas 칸 UV."""
    lx, ly, lz = float(size[0]) / 2, float(size[1]) / 2, float(size[2])
    x0, x1, y0, y1, z0, z1 = -lx, lx, -ly, ly, 0.0, lz
    faces = {  # 반시계 (바깥 법선), 첫 꼭짓점이 그림 왼쪽 아래
        "top": ([(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], (0, 0, 1)),
        "bottom": ([(x0, y1, z0), (x1, y1, z0), (x1, y0, z0), (x0, y0, z0)], (0, 0, -1)),
        "front": ([(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)], (0, -1, 0)),
        "back": ([(x1, y1, z0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1)], (0, 1, 0)),
        "left": ([(x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1)], (-1, 0, 0)),
        "right": ([(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)], (1, 0, 0)),
    }
    quads, uvs, nrms = [], [], []
    for f, (q, n) in faces.items():
        u0, v0, u1, v1 = atlas_uv(f)
        quads.append(q)
        uvs.append([(u0, v0), (u1, v0), (u1, v1), (u0, v1)])
        nrms.append(n)
    return _quad_mesh(quads, uvs, nrms)


def cylinder_mesh(r, h, z0=0.0, n=32, caps=True):
    """옆면 UV 는 u = 둘레 (0–1), v = 높이 (0–1). 뚜껑 UV 는 0.5 둘레 원 (그림 가운데 한 점 근처라 단색처럼 보임)."""
    quads, uvs, nrms = [], [], []
    for i in range(n):
        a0, a1 = 2 * math.pi * i / n, 2 * math.pi * (i + 1) / n
        p = [(r * math.cos(a0), r * math.sin(a0)), (r * math.cos(a1), r * math.sin(a1))]
        quads.append([(p[0][0], p[0][1], z0), (p[1][0], p[1][1], z0), (p[1][0], p[1][1], z0 + h), (p[0][0], p[0][1], z0 + h)])
        uvs.append([(i / n, 0.0), ((i + 1) / n, 0.0), ((i + 1) / n, 1.0), (i / n, 1.0)])
        am = 0.5 * (a0 + a1)
        nrms.append((math.cos(am), math.sin(am), 0.0))
    m = _quad_mesh(quads, uvs, nrms)
    if caps:
        for z, nz in ((z0 + h, 1.0), (z0, -1.0)):
            base = len(m["points"])
            ring = [(r * math.cos(2 * math.pi * i / n), r * math.sin(2 * math.pi * i / n), z) for i in range(n)]
            m["points"] += ring
            order = list(range(n)) if nz > 0 else list(range(n))[::-1]
            m["counts"].append(n)
            m["indices"] += [base + i for i in order]
            m["st"] += [(0.5, 0.02)] * n
            m["normals"] += [(0.0, 0.0, nz)] * n
    return m
