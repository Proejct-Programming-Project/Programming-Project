# 건물 1층 실내 (벽·출입구·바닥 색 판·소품 instanceable 참조와 색·칸막이·천장 RectLight) 를 설정대로 배치하고 로봇 길 침범·실내 밖·겹침을 검사해 site/interior.usda 로 쓴다 (Kit 없음)
"""설정 interior 절 (config/site/hospital_site.yaml).

- assets: {이름: assets.url 아래 상대 경로}. 소품은 바운딩 박스 가운데를 at 에, 바닥을 z (기본 0) 에 둔다 (원점이 모서리인 에셋이 있다).
- colors: {에셋 이름: [r, g, b]}. 그 에셋 소품마다 UsdPreviewSurface 를 strongerThanDescendants 로 묶는다 (MDL 재질을 받지 못해도 색이 나온다).
- items: {a, at: [x, y], yaw, z} 하나, 또는 {a, from: [x, y], step: [dx, dy], n, yaw, z} 줄. yaw [deg] 는 가운데를 축으로 돈다.
  z > 0 (책상 위 컴퓨터 등) 은 겹침 검사에서 뺀다.
- walls: {from: [x, y], to: [x, y], style, doors: [[가운데, 폭]]} 축에 나란한 벽. 출입구 자리를 비우고 상자로 쓴다 (정적 충돌).
  wall: {h, t} 기본 높이·두께, styles: {이름: {wall: 색, floor: 색}}.
- rooms: {name, rect: [x0, x1, y0, y1], style} 방마다 바닥 색 판 (충돌 없음) 과 rooms.json (영상 이름표용).
- partitions: {box: [x0, x1, y0, y1], h, color} 절차 상자 (커튼·칸막이, 충돌 없음).
- clear: {rects: [[x0, x1, y0, y1]], circles: [[x, y, r]]} 로봇 길. 소품·커튼 발자국 + margin 이나 벽이 닿으면 실패.
  출입구마다 (폭 + 1 m) × 4 m 문 앞뒤 자리도 비운다 (소품·커튼만).
- region: 갈 수 있는 곳 마스크 npz (region·origin·src_res). 소품·커튼 발자국 표본점이 모두 그 안이어야 한다.
- lights: {base, color, zones: [{rect, z, spacing, gain}]} 구역마다 격자 RectLight (판 = 칸의 0.4 배, 밝기 = base × (z/6)² × gain).
- scan_exclude: [[x0, x1, y0, y1]] 스캔 위치에서 뺄 닫힌 곳 (--filter-waypoints).
- tables: {name, station, center: [x, y], yaw, size: [깊이, 폭, 높이], top, leg, inset, color} 배달 탁자 (윗판 + 다리 4개, 정적 충돌).
  yaw 는 탁자 안쪽 방향 (0·90·180·−90 만) 이고 로봇은 −yaw 쪽 앞변 앞에 선다 (pick_geometry.Table 과 같음). rooms.json 에 tables 로 남긴다.
"""
import json
import math
import os

import numpy as np

FILL = 0.4  # 조명 판 한 변 = 칸 한 변 × FILL (천장 면적의 16%, 11-07 시험의 111개 배치와 같은 비율)
FLOOR_H = 0.006  # [m] 방 바닥 색 판 두께. LiDAR 장애물 띠 (z 0.1–1.8) 아래라 지도에는 바닥이다
DOOR_DEPTH = 2.0  # [m] 출입구 앞뒤로 비울 거리
DOOR_SIDE = 0.5  # [m] 출입구 양옆으로 더 비울 폭
TABLE_PARTS = {"top": 0.04, "leg": 0.05, "inset": 0.03}  # [m] 다리 탁자 윗판 두께·다리 한 변·모서리에서 안쪽 (pick_g2.yaml legs 와 같음)


def expand_items(items):
    """줄 (from·step·n) 을 하나씩으로 펼친다 → [(이름, x, y, yaw, z)]."""
    out = []
    for it in items:
        yaw, z = float(it.get("yaw", 0.0)), float(it.get("z", 0.0))
        if "at" in it:
            out.append((it["a"], float(it["at"][0]), float(it["at"][1]), yaw, z))
        else:
            for k in range(int(it["n"])):
                out.append((it["a"], it["from"][0] + k * it["step"][0], it["from"][1] + k * it["step"][1], yaw, z))
    return out


def cross2(a, b):
    """2차원 외적 (numpy 2 의 np.cross 는 2차원 벡터를 받지 않는다). 끝 축이 (x, y)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def corners(cx, cy, sx, sy, yaw_deg):
    """가운데 (cx, cy), 크기 (sx, sy) 상자를 yaw 만큼 돌린 네 꼭짓점 (반시계)."""
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    loc = np.array([[-sx, -sy], [sx, -sy], [sx, sy], [-sx, sy]]) / 2.0
    return loc @ np.array([[c, s], [-s, c]]) + [cx, cy]


def overlap(a, b):
    """볼록 다각형 둘이 겹치는지 (분리축). 맞닿기만 하면 겹침이 아니다."""
    for poly in (a, b):
        for i in range(len(poly)):
            e = poly[(i + 1) % len(poly)] - poly[i]
            n = np.array([-e[1], e[0]])
            pa, pb = a @ n, b @ n
            if pa.max() <= pb.min() + 1e-9 or pb.max() <= pa.min() + 1e-9:
                return False
    return True


def rect_poly(r):
    x0, x1, y0, y1 = r
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)


def hits_circle(poly, cx, cy, r):
    """다각형이 원 (cx, cy, r) 에 닿는지: 가운데가 안이거나 변까지 거리 < r."""
    inside = all(cross2(poly[(i + 1) % 4] - poly[i], np.subtract([cx, cy], poly[i])) >= 0 for i in range(4))
    if inside:
        return True
    for i in range(4):
        p, q = poly[i], poly[(i + 1) % 4]
        t = np.clip(np.dot([cx, cy] - p, q - p) / max(np.dot(q - p, q - p), 1e-12), 0, 1)
        if np.hypot(*(p + t * (q - p) - [cx, cy])) < r:
            return True
    return False


def footprints(placed, meta, margin=0.0):
    """소품마다 발자국 다각형 (margin 만큼 키움)."""
    out = []
    for name, x, y, yaw, z in placed:
        m = meta[name]
        out.append(corners(x, y, m["size"][0] + 2 * margin, m["size"][1] + 2 * margin, yaw))
    return out


def wall_boxes(walls, styles, h=3.0, t=0.15):
    """축에 나란한 벽 선분에서 출입구 자리를 빼 상자로 → (상자 [{box, h, color, wall}], 출입구 [{x, y, horizontal, width}])."""
    boxes, doors = [], []
    for k, w in enumerate(walls):
        (x0, y0), (x1, y1) = w["from"], w["to"]
        horiz = abs(y1 - y0) < 1e-9
        if not horiz and abs(x1 - x0) > 1e-9:
            raise ValueError(f"벽 {k} 는 축에 나란해야 한다: {w}")
        a0, a1 = sorted((x0, x1) if horiz else (y0, y1))
        c = float(y0 if horiz else x0)
        s = a0
        segs = []
        for d0, d1 in sorted((d[0] - d[1] / 2.0, d[0] + d[1] / 2.0) for d in w.get("doors", [])):
            if not (a0 < d0 and d1 < a1 and d0 >= s):  # 양옆에 벽이 남고, 앞 출입구와 겹치지 않아야 한다
                raise ValueError(f"벽 {k} 의 출입구 [{d0}, {d1}] 가 벽 [{a0}, {a1}] 밖이거나 겹친다")
            segs.append((s, d0))
            s = d1
            doors.append({"x": (d0 + d1) / 2.0 if horiz else c, "y": c if horiz else (d0 + d1) / 2.0,
                          "horizontal": horiz, "width": d1 - d0, "wall": k})
        segs.append((s, a1))
        for s0, s1 in segs:
            if s1 - s0 > 1e-6:
                box = [s0, s1, c - t / 2.0, c + t / 2.0] if horiz else [c - t / 2.0, c + t / 2.0, s0, s1]
                boxes.append({"box": box, "h": float(w.get("h", h)), "color": styles[w["style"]]["wall"], "wall": k})
    return boxes, doors


def door_zones(doors):
    """출입구마다 비울 자리 [x0, x1, y0, y1] (폭 + 2·DOOR_SIDE) × (2·DOOR_DEPTH)."""
    out = []
    for d in doors:
        a, b = d["width"] / 2.0 + DOOR_SIDE, DOOR_DEPTH
        out.append([d["x"] - a, d["x"] + a, d["y"] - b, d["y"] + b] if d["horizontal"]
                   else [d["x"] - b, d["x"] + b, d["y"] - a, d["y"] + a])
    return out


def table_boxes(tables):
    """배달 탁자 → (충돌 상자 [{box, z0, h, color, table}], 발자국 [(이름, 다각형)], rooms.json 항목).

    윗판은 높이 − top 부터 top 두께, 다리 4개는 바닥부터 윗판 밑까지다. 축 정렬만 받는다 (yaw 0·90·180·−90)."""
    boxes, polys, info = [], [], []
    for t in tables:
        yaw = (float(t["yaw"]) + 180.0) % 360.0 - 180.0
        if min(abs(yaw - a) for a in (-180.0, -90.0, 0.0, 90.0, 180.0)) > 1e-6:
            raise ValueError(f"탁자 {t['name']} 는 축 정렬 yaw 만 받는다: {t['yaw']}")
        d, w, h = (float(v) for v in t["size"])
        top, leg, inset = (float(t.get(k, v)) for k, v in TABLE_PARTS.items())
        sx, sy = (d, w) if abs(yaw) in (0.0, 180.0) else (w, d)  # world x·y 크기
        cx, cy = (float(v) for v in t["center"])
        col = tuple(t.get("color", (0.62, 0.55, 0.45)))
        rect = [cx - sx / 2, cx + sx / 2, cy - sy / 2, cy + sy / 2]
        boxes.append({"box": rect, "z0": h - top, "h": top, "color": col, "table": t["name"]})
        lx, ly = sx / 2 - inset - leg / 2, sy / 2 - inset - leg / 2
        for ex in (-1, 1):
            for ey in (-1, 1):
                x, y = cx + ex * lx, cy + ey * ly
                boxes.append({"box": [x - leg / 2, x + leg / 2, y - leg / 2, y + leg / 2], "z0": 0.0, "h": h - top, "color": col,
                              "table": t["name"]})
        polys.append((t["name"], rect_poly(rect)))
        info.append({"name": t["name"], "station": t.get("station"), "center": [cx, cy], "yaw": yaw, "size": [d, w, h], "top": top})
    return boxes, polys, info


def check(placed, meta, partitions, clear, margin, region=None, walls=(), doorz=(), tables=()):
    """로봇 길 침범·실내 밖·겹침을 센다 → {kind: [설명]} (빈 목록이면 통과).

    소품·커튼·탁자는 발자국 + margin 이 clear·문 앞뒤 (doorz) 에 닿으면 안 되고, 실내 영역 안이어야 한다.
    벽은 clear 에 닿으면 안 된다 (문 앞뒤는 벽 자리라 빼고, 실내 영역도 건물 벽에 걸칠 수 있어 빼고).
    바닥에 놓인 소품끼리, 소품과 커튼, 소품과 벽, 탁자와 소품·커튼·벽·다른 탁자는 겹치면 안 된다.
    tables 는 table_boxes 의 발자국 [(이름, 다각형)] 이다.
    """
    bad = {"clear": [], "region": [], "overlap": []}
    polys = footprints(placed, meta)
    grown = footprints(placed, meta, margin)
    parts = [rect_poly(p["box"]) for p in partitions]
    wps = [rect_poly(w["box"]) for w in walls]
    tpolys = [p for _, p in tables]
    names = ([f"{p[0]}@({p[1]:.1f},{p[2]:.1f})" for p in placed] + [f"partition{p['box']}" for p in partitions]
             + [f"table:{n}" for n, _ in tables])
    soft = (grown + [rect_poly(np.add(p["box"], [-margin, margin, -margin, margin])) for p in partitions]
            + [rect_poly(np.add([p[:, 0].min(), p[:, 0].max(), p[:, 1].min(), p[:, 1].max()], [-margin, margin, -margin, margin]))
               for p in tpolys])
    for i, g in enumerate(soft):
        for r in list(clear.get("rects", [])) + list(doorz):
            if overlap(g, rect_poly(r)):
                bad["clear"].append(f"{names[i]} ∩ rect{[round(v, 2) for v in r]}")
        for c in clear.get("circles", []):
            if hits_circle(g, *c):
                bad["clear"].append(f"{names[i]} ∩ circle{c}")
    for w, wp in zip(walls, wps):
        for r in clear.get("rects", []):
            if overlap(wp, rect_poly(r)):
                bad["clear"].append(f"wall{w['box']} ∩ rect{r}")
        for c in clear.get("circles", []):
            if hits_circle(wp, *c):
                bad["clear"].append(f"wall{w['box']} ∩ circle{c}")
    if region is not None:
        mask, origin, res = region
        for i, poly in enumerate(polys + parts + tpolys):
            lo, hi = poly.min(0), poly.max(0)
            gx, gy = np.meshgrid(np.arange(lo[0], hi[0] + 1e-9, 0.2), np.arange(lo[1], hi[1] + 1e-9, 0.2))
            pts = np.stack([gx.ravel(), gy.ravel()], 1)
            inside = np.all([cross2(poly[(k + 1) % 4] - poly[k], pts - poly[k]) >= -1e-9 for k in range(4)], axis=0)
            pts = pts[inside]
            ix = ((pts[:, 0] - origin[0]) / res).astype(int)
            iy = ((pts[:, 1] - origin[1]) / res).astype(int)
            ok = (ix >= 0) & (ix < mask.shape[1]) & (iy >= 0) & (iy < mask.shape[0])
            if not ok.all() or not mask[iy[ok], ix[ok]].all():
                bad["region"].append(names[i])
    floor = [i for i, p in enumerate(placed) if p[4] == 0.0]
    for a in range(len(floor)):
        for b in range(a + 1, len(floor)):
            if overlap(polys[floor[a]], polys[floor[b]]):
                bad["overlap"].append(f"{names[floor[a]]} ∩ {names[floor[b]]}")
        for k, pp in enumerate(parts):
            if overlap(polys[floor[a]], pp):
                bad["overlap"].append(f"{names[floor[a]]} ∩ {names[len(placed) + k]}")
        for w, wp in zip(walls, wps):
            if overlap(polys[floor[a]], wp):
                bad["overlap"].append(f"{names[floor[a]]} ∩ wall{w['box']}")
    t0 = len(placed) + len(partitions)
    for k, tp in enumerate(tpolys):
        others = ([(names[i], polys[i]) for i in floor] + [(names[len(placed) + j], pp) for j, pp in enumerate(parts)]
                  + [(f"wall{w['box']}", wp) for w, wp in zip(walls, wps)] + [(names[t0 + j], tpolys[j]) for j in range(k + 1, len(tpolys))])
        for n, p in others:
            if overlap(tp, p):
                bad["overlap"].append(f"{names[t0 + k]} ∩ {n}")
    return bad


def light_grid(lights):
    """구역마다 격자 RectLight → [(x, y, z, w, h, intensity)]."""
    out = []
    for zn in lights["zones"]:
        x0, x1, y0, y1 = zn["rect"]
        nx = max(1, round((x1 - x0) / zn["spacing"]))
        ny = max(1, round((y1 - y0) / zn["spacing"]))
        cx, cy = (x1 - x0) / nx, (y1 - y0) / ny
        for i in range(nx):
            for j in range(ny):
                out.append((x0 + (i + 0.5) * cx, y0 + (j + 0.5) * cy, zn["z"], FILL * cx, FILL * cy,
                            lights["base"] * (zn["z"] / 6.0) ** 2 * zn.get("gain", 1.0)))
    return out


def floor_boxes(rooms, styles, inset=0.08):
    """방마다 바닥 색 판 상자 (벽 두께 안쪽으로 inset 만큼 줄임)."""
    return [{"box": [r["rect"][0] + inset, r["rect"][1] - inset, r["rect"][2] + inset, r["rect"][3] - inset],
             "h": FLOOR_H, "color": styles[r["style"]]["floor"], "room": r["name"]} for r in rooms]


def asset_meta(root, assets):
    """에셋마다 metersPerUnit·바운딩 박스 (미터) → {이름: {file, scale, lo, hi, size}}. Z-up 에셋만 받는다."""
    from pxr import Usd, UsdGeom

    meta = {}
    for name, rel in assets.items():
        f = os.path.join(root, rel)
        st = Usd.Stage.Open(f)
        if UsdGeom.GetStageUpAxis(st) != "Z":
            raise ValueError(f"{name}: Z-up 에셋만 받는다 ({rel})")
        s = UsdGeom.GetStageMetersPerUnit(st)
        bb = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(
            st.GetDefaultPrim()).ComputeAlignedRange()
        lo, hi = np.array(bb.GetMin()) * s, np.array(bb.GetMax()) * s
        meta[name] = {"file": f, "scale": s, "lo": lo, "hi": hi, "size": hi - lo}
    return meta


def write(path, placed, meta, boxes, lights, colors=None):
    """interior.usda 를 쓴다 (.tmp 로 쓴 뒤 바꾼다).

    소품은 instanceable 참조 (colors 에 있으면 소품 뿌리에 색 재질을 strongerThanDescendants 로 묶음),
    boxes 는 Cube ({box, h, color, z0, kind, collide}), 조명은 RectLight.
    """
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

    colors = colors or {}
    d = os.path.dirname(path)
    tmp = path + ".tmp.usda"
    if os.path.exists(tmp):
        os.remove(tmp)
    st = Usd.Stage.CreateNew(tmp)
    UsdGeom.SetStageUpAxis(st, "Z")
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    UsdGeom.Xform.Define(st, "/World")
    st.SetDefaultPrim(st.GetPrimAtPath("/World"))
    UsdGeom.Scope.Define(st, "/World/Site")
    base = "/World/Site/Interior"
    UsdGeom.Scope.Define(st, base)
    mats = {}

    def material(key, col):
        if key not in mats:
            mp = f"{base}/Looks/{key}"
            mat = UsdShade.Material.Define(st, mp)
            sh = UsdShade.Shader.Define(st, mp + "/shader")
            sh.CreateIdAttr("UsdPreviewSurface")
            sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float, col)))
            sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.6)
            mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
            mats[key] = mat
        return mats[key]

    counts = {}
    for name, x, y, yaw, z in placed:
        m = meta[name]
        k = counts[name] = counts.get(name, -1) + 1
        xf = UsdGeom.Xform.Define(st, f"{base}/Props/{name}_{k:03d}")
        UsdGeom.XformCommonAPI(xf).SetTranslate(Gf.Vec3d(x, y, z))
        UsdGeom.XformCommonAPI(xf).SetRotate(Gf.Vec3f(0.0, 0.0, yaw))
        c = (m["lo"] + m["hi"]) / 2.0
        a = UsdGeom.Xform.Define(st, xf.GetPath().AppendChild("asset"))
        UsdGeom.XformCommonAPI(a).SetTranslate(Gf.Vec3d(-c[0], -c[1], -m["lo"][2]))
        UsdGeom.XformCommonAPI(a).SetScale(Gf.Vec3f(m["scale"], m["scale"], m["scale"]))
        a.GetPrim().GetReferences().AddReference(os.path.relpath(m["file"], d).replace(os.sep, "/"))
        a.GetPrim().SetInstanceable(True)
        if name in colors:
            UsdShade.MaterialBindingAPI.Apply(xf.GetPrim()).Bind(
                material(f"prop_{name}", colors[name]), bindingStrength=UsdShade.Tokens.strongerThanDescendants)
    kinds = {}
    for b in boxes:
        kind = b.get("kind", "Partitions")
        i = kinds[kind] = kinds.get(kind, -1) + 1
        x0, x1, y0, y1 = b["box"]
        z0 = b.get("z0", 0.0)
        cube = UsdGeom.Cube.Define(st, f"{base}/{kind}/B_{i:03d}")
        cube.CreateSizeAttr(1.0)
        UsdGeom.XformCommonAPI(cube).SetTranslate(Gf.Vec3d((x0 + x1) / 2, (y0 + y1) / 2, z0 + b["h"] / 2))
        UsdGeom.XformCommonAPI(cube).SetScale(Gf.Vec3f(x1 - x0, y1 - y0, b["h"]))
        col = tuple(b.get("color", (0.8, 0.84, 0.82)))
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(material("box_" + "_".join(f"{int(v * 1000):03d}" for v in col), col))
        if b.get("collide"):
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim())  # 강체 없이 = 정적 충돌 (로봇이 벽을 뚫지 않는다)
    for i, (x, y, z, w, h, inten) in enumerate(light_grid(lights)):
        L = UsdLux.RectLight.Define(st, f"{base}/Lights/L_{i:03d}")  # 국소 -Z 로 비춘다 = 아래
        L.CreateWidthAttr(w)
        L.CreateHeightAttr(h)
        L.CreateIntensityAttr(inten)
        L.CreateColorAttr(Gf.Vec3f(*lights.get("color", (1.0, 0.96, 0.9))))
        UsdGeom.XformCommonAPI(L).SetTranslate(Gf.Vec3d(x, y, z))
    st.GetRootLayer().Save()
    os.replace(tmp, path)


def layout(cfg):
    """설정 → (소품, meta, 벽 상자, 출입구, 커튼, 바닥 판). 쓰기·검사·스캔 위치 빼기가 같이 쓴다."""
    ic = cfg["interior"]
    meta = asset_meta(os.path.expanduser(cfg["assets"]["root"]), ic["assets"])
    wd = ic.get("wall", {})
    walls, doors = wall_boxes(ic.get("walls", []), ic.get("styles", {}), wd.get("h", 3.0), wd.get("t", 0.15))
    floors = floor_boxes(ic.get("rooms", []), ic.get("styles", {}))
    return expand_items(ic["items"]), meta, walls, doors, ic.get("partitions", []), floors


def build(cfg, path):
    """설정 interior 절로 배치·검사·쓰기 → 보고 dict. 검사에 걸리면 ValueError. rooms.json 을 옆에 쓴다."""
    ic = cfg["interior"]
    placed, meta, walls, doors, parts, floors = layout(cfg)
    region = None
    if ic.get("region"):
        m = np.load(os.path.expanduser(ic["region"]))
        region = (m["region"], m["origin"], float(m["src_res"]))
    tboxes, tpolys, tinfo = table_boxes(ic.get("tables", []))
    bad = check(placed, meta, parts, ic.get("clear", {}), float(ic.get("margin", 0.3)), region, walls, door_zones(doors), tpolys)
    if any(bad.values()):
        raise ValueError("실내 배치 검사 실패: " + "; ".join(f"{k} {len(v)}개 {v[:4]}" for k, v in bad.items() if v))
    boxes = ([dict(w, kind="Walls", collide=True) for w in walls] + [dict(p, kind="Partitions") for p in parts]
             + [dict(f, kind="Floors") for f in floors] + [dict(b, kind="Tables", collide=True) for b in tboxes])
    write(path, placed, meta, boxes, ic["lights"], ic.get("colors"))
    rooms = [{"name": r["name"], "rect": r["rect"], "center": [(r["rect"][0] + r["rect"][1]) / 2, (r["rect"][2] + r["rect"][3]) / 2],
              "style": r["style"]} for r in ic.get("rooms", [])]
    with open(os.path.join(os.path.dirname(path), "rooms.json"), "w") as f:
        json.dump({"rooms": rooms, "labels": ic.get("labels", []), "doors": doors, "tables": tinfo}, f, indent=1, ensure_ascii=False)
    per = {}
    for p in placed:
        per[p[0]] = per.get(p[0], 0) + 1
    return {"props": len(placed), "per_asset": per, "walls": len(walls), "doors": len(doors), "rooms": len(rooms),
            "partitions": len(parts), "tables": len(tinfo), "lights": len(light_grid(ic["lights"])),
            "colored_assets": len(ic.get("colors", {}))}


def keep_out(cfg, margin):
    """스캔 위치를 뺄 다각형: 바닥 소품·커튼·벽·탁자 발자국 (margin 만큼 키움) 과 scan_exclude 직사각형."""
    placed, meta, walls, _, parts, _ = layout(cfg)
    placed = [p for p in placed if p[4] == 0.0]
    grow = [-margin, margin, -margin, margin]
    tables = [b for b in table_boxes(cfg["interior"].get("tables", []))[0] if b["z0"] > 0.0]  # 윗판 = 탁자 발자국
    return (footprints(placed, meta, margin) + [rect_poly(np.add(p["box"], grow)) for p in parts]
            + [rect_poly(np.add(w["box"], grow)) for w in walls] + [rect_poly(np.add(t["box"], grow)) for t in tables]
            + [rect_poly(r) for r in cfg["interior"].get("scan_exclude", [])])


def filter_positions(positions, polys):
    """다각형 안에 든 위치를 뺀다 → (남은 위치, 뺀 수)."""
    keep = []
    for p in positions:
        q = np.asarray(p[:2], float)
        if not any(all(cross2(g[(k + 1) % 4] - g[k], q - g[k]) >= 0 for k in range(4)) for g in polys):
            keep.append(p)
    return keep, len(positions) - len(keep)


def main():
    """스캔 위치 파일에서 실내 소품·벽 자리와 닫힌 곳을 뺀다 (GT LiDAR 다시 스캔용)."""
    import argparse

    import yaml

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--filter-waypoints", nargs=2, required=True, metavar=("IN", "OUT"))
    ap.add_argument("--margin", type=float, default=0.6, help="발자국을 키우는 값 [m] (스캔 위치 장애물 간격과 같은 0.6)")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    src = json.load(open(os.path.expanduser(a.filter_waypoints[0])))
    keep, n = filter_positions(src["positions"], keep_out(cfg, a.margin))
    out = dict(src, positions=keep, count=len(keep), interior_removed=n, interior_margin_m=a.margin)
    json.dump(out, open(os.path.expanduser(a.filter_waypoints[1]), "w"), indent=1)
    print(json.dumps({"in": len(src["positions"]), "removed": n, "out": len(keep)}))


if __name__ == "__main__":
    main()
