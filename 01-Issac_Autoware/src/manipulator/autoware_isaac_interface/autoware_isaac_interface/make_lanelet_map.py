# 차선 설계 YAML(꼭짓점·필렛·분할점)로 Autoware lanelet2 차선 지도(OSM)를 만들고 형식·연결·곡률·장애물 간격을 스스로 검증하는 도구
"""Autoware lanelet2 차선 지도 만들기 (한 방향 고리).

    ros2 run autoware_isaac_interface make_lanelet_map [--spec 설계.yaml] [--out-dir 지도폴더] [--check-only]

설계 YAML (기본 config/lanelet/hospital_center_loop.yaml) 의 꼭짓점을 필렛 호로 이어 닫힌 중심선을 만든다.
큰 코너·분할점·최대 길이로 lanelet 을 나누고, 중심선 ±폭/2 로 경계를 만든다.
- 이웃 lanelet 은 경계점 node id 를 공유한다 (Autoware·lanelet2 의 연결 조건, 좌표만 같으면 연결 안 됨).
- lanelet 마다 0.5 m 이하 간격 centerline way 를 넣는다 (직선·호 접점 포함). Autoware 로더가 centerline 을 5 m 로 다시 만들어도
  use_waypoints 로 이 점들이 경로 중심이 된다 (route_handler getCenterLinePath).
출력 (--out-dir): lanelet2_map.osm, lanelet2_preview.png, lanelet2_report.json, drive_goals.yaml.
검증은 쓴 파일을 다시 읽어서 한다. 하나라도 실패하면 종료 코드 1.
"""
import argparse
import json
import math
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np
import yaml
from scipy.spatial import cKDTree

from autoware_isaac_interface.pcd_io import read_pcd

SIDE_LEFT, SIDE_RIGHT, SIDE_CENTER = 1, 2, 3
OCC_OBSTACLE_Z = (0.0, 1.8)  # 점유 격자 장애물 높이. 바닥 칸 (z -0.05) 은 빼고 바닥 위 첫 칸 (z 0.05, 낮은 물체) 부터
MIN_PIECE = 0.1  # [m] lanelet 끝이나 앞 접점에서 이보다 가까운 직선·호 접점에는 점을 따로 두지 않는다 (아주 짧은 선분 방지)


def node_id(k, side):
    return 3 * k + side  # 위치 k 의 왼쪽·오른쪽·중심 node


def way_id(i, side):
    return 10000 + 3 * i + side - 1  # lanelet i 의 왼쪽·오른쪽·중심 way


def relation_id(i):
    return 20000 + i


def unit(v):
    return v / np.linalg.norm(v)


class Loop:
    """꼭짓점을 필렛 호로 이은 닫힌 중심선. 조각은 ('line', p0, p1) 또는 ('arc', c, r, phi0, sweep, 꼭짓점)."""

    def __init__(self, vertices, min_radius):
        V = [np.array(v[:2], float) for v in vertices]
        n = len(V)
        arcs = []
        for i in range(n):
            r = float(vertices[i][2])
            if r < min_radius:
                raise ValueError(f"꼭짓점 {i} 의 필렛 반경 {r} m 가 하한 {min_radius} m 보다 작다")
            u_in, u_out = unit(V[i] - V[i - 1]), unit(V[(i + 1) % n] - V[i])
            sweep = math.atan2(u_in[0] * u_out[1] - u_in[1] * u_out[0], float(u_in @ u_out))  # + = 좌회전
            d = r * math.tan(abs(sweep) / 2.0)
            t1, t2 = V[i] - u_in * d, V[i] + u_out * d
            c = t1 + np.array([-u_in[1], u_in[0]]) * r * math.copysign(1.0, sweep)
            arcs.append({"t1": t1, "t2": t2, "c": c, "r": r, "sweep": sweep, "d": d,
                         "phi0": math.atan2(t1[1] - c[1], t1[0] - c[0])})
        for i in range(n):
            edge = float(np.linalg.norm(V[(i + 1) % n] - V[i]))
            if arcs[i]["d"] + arcs[(i + 1) % n]["d"] > edge + 1e-9:
                raise ValueError(f"꼭짓점 {i}→{(i + 1) % n} 직선({edge:.2f} m)이 두 필렛 접선 길이 합"
                                 f"({arcs[i]['d'] + arcs[(i + 1) % n]['d']:.2f} m)보다 짧다")
        self.prims = []  # 마지막 꼭짓점 호의 출구(t2)에서 시작한다 (s = 0)
        for i in range(n):
            a_prev, a = arcs[i - 1], arcs[i]
            if np.linalg.norm(a["t1"] - a_prev["t2"]) > 1e-9:
                self.prims.append(("line", a_prev["t2"], a["t1"]))
            self.prims.append(("arc", a["c"], a["r"], a["phi0"], a["sweep"], i))
        self.lengths = np.array([float(np.linalg.norm(p[2] - p[1])) if p[0] == "line" else p[2] * abs(p[4])
                                 for p in self.prims])
        self.starts = np.concatenate([[0.0], np.cumsum(self.lengths)[:-1]])
        self.length = float(self.lengths.sum())
        self._s = np.arange(0.0, self.length, 0.01)
        self._xy = np.array([self.at(s)[:2] for s in self._s])
        self._tree = cKDTree(self._xy)

    def at(self, s):
        """고리 위 s 에서 (x, y, 방향, 곡률)."""
        s = s % self.length
        k = int(np.searchsorted(self.starts, s, side="right") - 1)
        p, u = self.prims[k], s - self.starts[k]
        if p[0] == "line":
            d = p[2] - p[1]
            xy = p[1] + d * (u / np.linalg.norm(d))
            return float(xy[0]), float(xy[1]), math.atan2(d[1], d[0]), 0.0
        _, c, r, phi0, sweep, _ = p
        sg = math.copysign(1.0, sweep)
        phi = phi0 + sg * u / r
        return float(c[0] + r * math.cos(phi)), float(c[1] + r * math.sin(phi)), phi + sg * math.pi / 2, sg / r

    def project(self, x, y):
        d, i = self._tree.query([x, y])
        return float(self._s[i]), float(d)


def lanelet_starts(loop, spec):
    """lanelet 시작 위치 s 목록. 큰 코너 접점·45° 등분, 분할점, 최대 길이로 자른다."""
    cuts = [0.0]
    for k, p in enumerate(loop.prims):
        deg = math.degrees(abs(p[4])) if p[0] == "arc" else 0.0
        if deg >= spec["corner_split_deg"]:
            m = max(1, round(deg / spec["corner_split_deg"]))
            cuts += [loop.starts[k] + loop.lengths[k] * j / m for j in range(m + 1)]
    for sx, sy in spec["splits"]:
        s, d = loop.project(sx, sy)
        if d > 0.05:
            raise ValueError(f"분할점 ({sx}, {sy}) 이 고리에서 {d:.2f} m 떨어져 있다")
        cuts.append(s)
    merged = []
    for c in sorted(c % loop.length for c in cuts):
        if not merged or c - merged[-1] > 0.05:
            merged.append(c)
    if loop.length - merged[-1] < 0.05:
        merged.pop()
    out = []
    for a, b in zip(merged, merged[1:] + [loop.length]):
        m = max(1, math.ceil((b - a) / spec["max_lanelet_length"] - 1e-9))
        out += [a + (b - a) * j / m for j in range(m)]
    return out


def build(loop, spec):
    """위치(점)와 lanelet 목록. 이웃 lanelet 은 경계 위치를 공유하고, 마지막 lanelet 의 끝은 위치 0 이다.
    lanelet 안의 직선·호 접점에도 점을 둔다. 접점을 건너뛰는 현은 짧은 직선과 호가 만나는 곳에서
    설계 곡선을 깎고 중심선 점열의 접선을 3° 넘게 틀리게 한다."""
    starts = lanelet_starts(loop, spec)
    positions, lanelets = [], []
    for i, (a, b) in enumerate(zip(starts, starts[1:] + [loop.length])):
        cuts = [a]
        for j in loop.starts:  # 꺾임 0 인 꼭짓점은 길이 0 호라 같은 접점이 두 번 나온다
            if a + MIN_PIECE < j < b - MIN_PIECE and j - cuts[-1] >= MIN_PIECE:
                cuts.append(float(j))
        cuts.append(b)
        ss = []
        for c0, c1 in zip(cuts, cuts[1:]):
            n = max(1, math.ceil((c1 - c0) / spec["centerline_step"] - 1e-9))
            ss += [c0 + (c1 - c0) * j / n for j in range(n)]
        first = len(positions)
        positions += [loop.at(s) for s in ss]
        lanelets.append({"index": i, "s0": a, "s1": b, "first": first, "n": len(ss)})
    k_total = len(positions)
    for ll in lanelets:
        ll["pos"] = [(ll["first"] + j) % k_total for j in range(ll["n"] + 1)]
    xy = np.array([p[:2] for p in positions])
    th = np.array([p[2] for p in positions])
    normal = np.column_stack([-np.sin(th), np.cos(th)]) * spec["lane_width"] / 2.0
    return lanelets, xy, xy + normal, xy - normal


def write_osm(path, spec, lanelets, center, left, right):
    root = ET.Element("osm", {"generator": "make_lanelet_map", "version": "0.6"})
    ET.SubElement(root, "MetaInfo", {"format_version": "1", "map_version": "1"})
    for k in range(len(center)):
        for side, xy in ((SIDE_LEFT, left[k]), (SIDE_RIGHT, right[k]), (SIDE_CENTER, center[k])):
            e = ET.SubElement(root, "node", {"id": str(node_id(k, side)), "lat": "0.00000000000", "lon": "0.00000000000"})
            for key, val in (("local_x", f"{xy[0]:.4f}"), ("local_y", f"{xy[1]:.4f}"), ("ele", "0.0000")):
                ET.SubElement(e, "tag", {"k": key, "v": val})
    for ll in lanelets:
        for side in (SIDE_LEFT, SIDE_RIGHT, SIDE_CENTER):
            e = ET.SubElement(root, "way", {"id": str(way_id(ll["index"], side))})
            for k in ll["pos"]:
                ET.SubElement(e, "nd", {"ref": str(node_id(k, side))})
            if side != SIDE_CENTER:  # 경계는 얇은 실선 (road_border·curbstone 은 감속·비상정지를 부른다)
                ET.SubElement(e, "tag", {"k": "type", "v": "line_thin"})
                ET.SubElement(e, "tag", {"k": "subtype", "v": "solid"})
    for ll in lanelets:
        e = ET.SubElement(root, "relation", {"id": str(relation_id(ll["index"]))})
        for side, role in ((SIDE_LEFT, "left"), (SIDE_RIGHT, "right"), (SIDE_CENTER, "centerline")):
            ET.SubElement(e, "member", {"type": "way", "role": role, "ref": str(way_id(ll["index"], side))})
        for key, val in (("type", "lanelet"), ("subtype", "road"), ("location", "urban"), ("one_way", "yes"),
                         ("speed_limit", str(spec["speed_limit"]))):
            ET.SubElement(e, "tag", {"k": key, "v": val})
    ET.indent(root, space="  ")
    ET.ElementTree(root).write(path, encoding="UTF-8", xml_declaration=True)


def read_osm(path):
    """우리 형식 OSM 을 읽는다. lanelet 은 relation id 순서 (= 진행 순서)."""
    root = ET.parse(path).getroot()
    nodes, ways, rels, ids = {}, {}, [], []
    for e in root.iter("node"):
        t = {g.get("k"): g.get("v") for g in e.iter("tag")}
        nodes[int(e.get("id"))] = t
        ids.append(int(e.get("id")))
    for e in root.iter("way"):
        ways[int(e.get("id"))] = {"nd": [int(n.get("ref")) for n in e.iter("nd")],
                                  "tags": {g.get("k"): g.get("v") for g in e.iter("tag")}}
        ids.append(int(e.get("id")))
    for e in root.iter("relation"):
        rels.append({"id": int(e.get("id")), "members": {m.get("role"): int(m.get("ref")) for m in e.iter("member")},
                     "tags": {g.get("k"): g.get("v") for g in e.iter("tag")}})
        ids.append(int(e.get("id")))
    rels.sort(key=lambda r: r["id"])
    return root.find("MetaInfo"), nodes, ways, rels, ids


def inside(poly, p):
    """다각형 안의 점 (ray casting). poly (N, 2), p (M, 2) → (M,) bool."""
    x, y = p[:, 0], p[:, 1]
    res = np.zeros(len(p), bool)
    j = len(poly) - 1
    for i in range(len(poly)):
        (xi, yi), (xj, yj) = poly[i], poly[j]
        res ^= ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-300) + xi)
        j = i
    return res


def polylen(p):
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())


def resample(p, n):
    cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    t = np.linspace(0.0, cum[-1], n + 1)
    return np.column_stack([np.interp(t, cum, p[:, 0]), np.interp(t, cum, p[:, 1])])


def dist_to_polyline(q, p):
    """점들 q (M, 2) 에서 폴리라인 p 까지 거리 (M,)."""
    a, b = p[:-1], p[1:]
    ab = b - a
    t = np.clip(((q[:, None, :] - a[None]) * ab[None]).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-12)[None], 0, 1)
    proj = a[None] + t[..., None] * ab[None]
    return np.linalg.norm(q[:, None, :] - proj, axis=-1).min(axis=1)


def menger(p):
    """닫힌 점열의 3점 곡률 (부호 없음)."""
    a, b, c = np.roll(p, 1, 0), p, np.roll(p, -1, 0)
    cross = np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
    den = np.linalg.norm(b - a, axis=1) * np.linalg.norm(c - b, axis=1) * np.linalg.norm(c - a, axis=1)
    return 2.0 * cross / np.maximum(den, 1e-12)


def box_clearance(tree, obs, x, y, th, hx, hy, reach=1.5):
    """로봇 사각형(반길이 hx, 반폭 hy) 과 장애물 점 사이 최소 거리 (안으로 들어오면 음수)."""
    idx = tree.query_ball_point([x, y], math.hypot(hx, hy) + reach)
    if not idx:
        return reach
    q = obs[idx] - (x, y)
    c, s = math.cos(th), math.sin(th)
    dx, dy = np.abs(q[:, 0] * c + q[:, 1] * s) - hx, np.abs(-q[:, 0] * s + q[:, 1] * c) - hy
    return float(np.min(np.hypot(np.maximum(dx, 0), np.maximum(dy, 0)) + np.minimum(np.maximum(dx, dy), 0)))


class Checks:
    def __init__(self):
        self.items = []

    def add(self, name, ok, value=None, limit=None, detail=""):
        self.items.append({"name": name, "ok": bool(ok), "value": value, "limit": limit, "detail": detail})
        print(f"[check] {'통과' if ok else '실패'} {name}" + (f" = {value}" if value is not None else "")
              + (f" (기준 {limit})" if limit is not None else "") + (f" {detail}" if detail else ""), flush=True)

    @property
    def ok(self):
        return all(c["ok"] for c in self.items)


def geometry_from_file(nodes, ways, rels):
    """파일에서 lanelet 별 왼쪽·오른쪽·중심 좌표와 다각형."""
    xy = {nid: np.array([float(t["local_x"]), float(t["local_y"])]) for nid, t in nodes.items()}
    out = []
    for r in rels:
        g = {role: np.array([xy[n] for n in ways[wid]["nd"]]) for role, wid in r["members"].items()}
        g["poly"] = np.vstack([g["left"], g["right"][::-1]])
        g["id"] = r["id"]
        out.append(g)
    return out


def validate(spec, osm_path, out_dir):
    checks = Checks()
    meta, nodes, ways, rels, ids = read_osm(osm_path)
    lim = spec["limits"]

    # 1. 형식
    checks.add("id 가 node·way·relation 통틀어 유일", len(ids) == len(set(ids)), len(ids))
    missing = [n for w in ways.values() for n in w["nd"] if n not in nodes]
    missing += [m for r in rels for m in r["members"].values() if m not in ways]
    checks.add("참조한 id 가 모두 있음", not missing, len(missing))
    checks.add("MetaInfo format_version", meta is not None and meta.get("format_version") == "1")
    bad_nodes = [n for n, t in nodes.items() if not {"local_x", "local_y", "ele"} <= set(t)]
    checks.add("모든 node 에 local_x·local_y·ele", not bad_nodes, len(bad_nodes))
    need = {"type": "lanelet", "subtype": "road", "location": "urban", "one_way": "yes"}
    bad_rel = [r["id"] for r in rels if any(r["tags"].get(k) != v for k, v in need.items())
               or not {"left", "right", "centerline"} <= set(r["members"])]
    checks.add("lanelet 태그·멤버 (left, right, centerline)", not bad_rel, len(bad_rel))

    geo = geometry_from_file(nodes, ways, rels)
    n_ll = len(geo)

    # 2. 연결 (lanelet2 RoutingGraph, Autoware 와 같은 규칙: Germany/Vehicle)
    start_ll = goal_ll = None
    try:
        import lanelet2
        from lanelet2.core import AttributeMap, Lanelet, LaneletMap, LineString3d, Point3d
    except ImportError as e:
        checks.add("lanelet2 python 불러오기", False, detail=f"ROS 환경에서 실행 ({e})")
        lanelet2 = None
    if lanelet2 is not None:
        pts = {nid: Point3d(nid, float(t["local_x"]), float(t["local_y"]), float(t["ele"])) for nid, t in nodes.items()}
        lls, lmap = [], LaneletMap()
        for r in rels:
            ls = {role: LineString3d(wid, [pts[n] for n in ways[wid]["nd"]], AttributeMap(ways[wid]["tags"]))
                  for role, wid in r["members"].items()}
            ll = Lanelet(r["id"], ls["left"], ls["right"], AttributeMap(r["tags"]))
            lmap.add(ll)
            lls.append(ll)
        rules = lanelet2.traffic_rules.create(lanelet2.traffic_rules.Locations.Germany,
                                              lanelet2.traffic_rules.Participants.Vehicle)
        graph = lanelet2.routing.RoutingGraph(lmap, rules)
        errors = list(graph.checkValidity()) if hasattr(graph, "checkValidity") else []
        checks.add("RoutingGraph checkValidity", not errors, len(errors))
        fol = [len(graph.following(ll)) for ll in lls]
        pre = [len(graph.previous(ll)) for ll in lls]
        checks.add("lanelet 마다 다음·이전이 정확히 1개", all(f == 1 for f in fol) and all(p == 1 for p in pre),
                   f"다음 {sorted(set(fol))}, 이전 {sorted(set(pre))}")
        seen, cur = [], lls[0]
        for _ in range(n_ll):
            seen.append(cur.id)
            nxt = graph.following(cur)
            if len(nxt) != 1:
                break
            cur = nxt[0]
        checks.add("following 을 따라가면 모든 lanelet 을 지나 처음으로 돌아옴",
                   len(set(seen)) == n_ll and cur.id == lls[0].id, f"{len(set(seen))}/{n_ll}")

        def containing(x, y):
            hit = [k for k, g in enumerate(geo) if inside(g["poly"], np.array([[x, y]]))[0]]
            return hit[0] if hit else None

        names = ["start"] + list(spec["goals"])
        poses = {"start": spec["start"], **spec["goals"]}
        where = {n: containing(*poses[n][:2]) for n in names}
        start_ll, goal_ll = where["start"], {n: where[n] for n in spec["goals"]}
        checks.add("출발·goal 이 모두 lanelet 안", all(v is not None for v in where.values()),
                   {n: (geo[v]["id"] if v is not None else None) for n, v in where.items()})
        bad_routes = []
        if all(v is not None for v in where.values()):
            for a in names:
                for b in names:
                    if a == b or b == "start" or where[a] == where[b]:
                        continue
                    route = graph.getRoute(lls[where[a]], lls[where[b]])
                    path = [ll.id for ll in route.shortestPath()] if route else []
                    if not path or len(path) != len(set(path)):
                        bad_routes.append(f"{a}->{b}")
        checks.add("출발·goal 모든 쌍에 경로가 있고 같은 lanelet 을 두 번 안 지남", not bad_routes, len(bad_routes),
                   detail=", ".join(bad_routes[:5]))

    # 3. 기하 (파일 좌표)
    wrong_side = 0
    end_mismatch = 0
    coarse = []
    for g in geo:
        c, l = g["centerline"], g["left"]
        heading = np.diff(c, axis=0)
        heading = np.vstack([heading, heading[-1:]])
        cross = heading[:, 0] * (l - c)[:, 1] - heading[:, 1] * (l - c)[:, 0]
        wrong_side += int((cross <= 0).sum())
        for k in (0, -1):
            end_mismatch += int(np.linalg.norm(c[k] - (g["left"][k] + g["right"][k]) / 2) > 1e-3)
        n_seg = max(1, math.ceil(max(polylen(g["left"]), polylen(g["right"])) / 5.0))
        rough = (resample(g["left"], n_seg) + resample(g["right"], n_seg)) / 2  # Autoware 로더의 5 m centerline
        coarse.append(float(dist_to_polyline(c, rough).max()))
    checks.add("왼쪽 경계가 진행 방향 왼쪽", wrong_side == 0, wrong_side)
    checks.add("중심선 끝점 = 경계 끝점의 가운데", end_mismatch == 0, end_mismatch)
    loop_c = np.vstack([g["centerline"][:-1] for g in geo])
    kappa = menger(loop_c)
    checks.add("중심선 곡률 최대", kappa.max() <= lim["max_curvature"], round(float(kappa.max()), 3), lim["max_curvature"])
    checks.add("5 m centerline 과 촘촘한 중심선 차이 최대", max(coarse) <= lim["coarse_dev"], round(max(coarse), 3),
               lim["coarse_dev"], f"(lanelet {geo[int(np.argmax(coarse))]['id']})")
    overlap = []
    for i in range(n_ll):
        for j in range(n_ll):
            if abs(i - j) in (0, 1, n_ll - 1):
                continue
            if inside(geo[j]["poly"], geo[i]["centerline"][1:-1]).any():
                overlap.append((geo[i]["id"], geo[j]["id"]))
    checks.add("이웃이 아닌 lanelet 끼리 겹치지 않음", not overlap, len(overlap))

    # 4. 장애물·천장 (점유 격자 + LiDAR)
    occ = read_pcd(os.path.expanduser(spec["occupancy_pcd"]))
    oz = occ["z"]
    # obstacle_z (선택): 장애물 높이 띠. 실외 부지는 [0.2, 1.8] 로 연석·인도 (0.15 m) 를 장애물에서 뺀다. 없으면 예전 값
    oz_lo, oz_hi = spec.get("obstacle_z", OCC_OBSTACLE_Z)
    obs = [np.column_stack([occ["x"], occ["y"]])[(oz > oz_lo) & (oz < oz_hi)]]
    ceil_xy = np.column_stack([occ["x"], occ["y"]])[(oz > 2.5) & (oz < 3.6)]
    if spec.get("lidar_pcd") and os.path.exists(os.path.expanduser(spec["lidar_pcd"])):
        lid = read_pcd(os.path.expanduser(spec["lidar_pcd"]))
        lid_lo, lid_hi = spec.get("obstacle_z", (0.1, 1.8))
        obs.append(np.column_stack([lid["x"], lid["y"]])[(lid["z"] > lid_lo) & (lid["z"] < lid_hi)])
    obs = np.vstack(obs).astype(np.float64)
    tree = cKDTree(obs)
    hx, hy = spec["robot"]["length"] / 2.0, spec["robot"]["width"] / 2.0
    dense = resample(np.vstack([loop_c, loop_c[:1]]), max(1, int(polylen(np.vstack([loop_c, loop_c[:1]])) / 0.05)))
    head = np.arctan2(*np.diff(np.vstack([dense, dense[1:2]]), axis=0).T[::-1])
    robot_clr = np.array([box_clearance(tree, obs, x, y, t, hx, hy) for (x, y), t in zip(dense, head)])
    k_min = int(np.argmin(robot_clr))
    checks.add("로봇 외곽 - 장애물 최소", robot_clr.min() >= lim["robot_clearance"], round(float(robot_clr.min()), 3),
               lim["robot_clearance"], f"at ({dense[k_min][0]:.2f}, {dense[k_min][1]:.2f})")
    bounds = np.vstack([resample(g[side], max(1, int(polylen(g[side]) / 0.05))) for g in geo for side in ("left", "right")])
    bd, bi = tree.query(bounds)
    checks.add("차선 경계 - 장애물 최소", bd.min() >= lim["bound_clearance"], round(float(bd.min()), 3),
               lim["bound_clearance"], f"at ({bounds[int(np.argmin(bd))][0]:.2f}, {bounds[int(np.argmin(bd))][1]:.2f})")
    if lim.get("require_ceiling", True):  # 실내 지도 기본. 실외 부지는 limits.require_ceiling: false
        cd, _ = cKDTree(ceil_xy).query(loop_c)
        checks.add("중심선 모든 점 위에 천장 (건물 안)", cd.max() <= 0.15, round(float(cd.max()), 3), 0.15)

    # 5. 출발·goal 자리
    goal_info = {}
    if start_ll is not None and goal_ll is not None and all(v is not None for v in goal_ll.values()):
        def at_pose(name, x, y, yaw_deg, k):
            g = geo[k]
            c = g["centerline"]
            seg = np.diff(c, axis=0)
            d = dist_to_polyline(np.array([[x, y]]), c)[0]
            j = int(np.argmin(np.linalg.norm(c[:-1] + seg / 2 - (x, y), axis=1)))
            lane_yaw = math.degrees(math.atan2(seg[j][1], seg[j][0]))
            dyaw = (yaw_deg - lane_yaw + 180) % 360 - 180
            cum = np.concatenate([[0], np.cumsum(np.linalg.norm(seg, axis=1))])
            s_in = cum[j] + float(np.dot((x, y) - c[j], seg[j] / np.linalg.norm(seg[j])))
            return g, d, dyaw, s_in, cum[-1], c

        g, d, dyaw, s_in, length, _ = at_pose("start", *spec["start"], start_ll)
        checks.add("출발이 중심선 위·차선 방향", d < 0.1 and abs(dyaw) < 5.0, f"lanelet {g['id']} 횡 {d:.3f} m, "
                   f"방향 차 {dyaw:+.1f}°")
        for name, (x, y, yaw) in spec["goals"].items():
            k = goal_ll[name]
            g, d, dyaw, s_in, length, c = at_pose(name, x, y, yaw, k)
            straight = menger(c)[1:-1].max() < 1e-3 if len(c) >= 3 else True  # 열린 점열이라 양 끝(감아 붙인 값)은 뺀다
            margin = min(s_in, length - s_in)
            rad = math.radians(yaw)
            corners = np.array([[x + a * hx * math.cos(rad) - b * hy * math.sin(rad),
                                 y + a * hx * math.sin(rad) + b * hy * math.cos(rad)]
                                for a in np.linspace(-1, 1, 9) for b in (-1, 1)] +
                               [[x + a * hx * math.cos(rad) - b * hy * math.sin(rad),
                                 y + a * hx * math.sin(rad) + b * hy * math.cos(rad)]
                                for a in (-1, 1) for b in np.linspace(-1, 1, 9)])
            union = np.zeros(len(corners), bool)
            for kk in ((k - 1) % n_ll, k, (k + 1) % n_ll):
                union |= inside(geo[kk]["poly"], corners)
            ok = straight and margin >= lim["goal_end_margin"] and d < 0.1 and abs(dyaw) < 5.0 and union.all()
            goal_info[name] = {"lanelet": g["id"], "lateral": round(float(d), 3), "yaw_diff": round(dyaw, 2),
                               "end_margin": round(float(margin), 2), "straight": bool(straight),
                               "footprint_in_lane": bool(union.all())}
            checks.add(f"goal {name} 자리", ok, goal_info[name])
    return checks, geo, dense, robot_clr, goal_info


def draw_preview(path, spec, geo, dense, robot_clr):
    from PIL import Image, ImageDraw

    occ = read_pcd(os.path.expanduser(spec["occupancy_pcd"]))
    allb = np.vstack([g["poly"] for g in geo])
    lo, hi = allb.min(0) - 2.0, allb.max(0) + 2.0
    res = 0.05
    w, h = int((hi[0] - lo[0]) / res) + 1, int((hi[1] - lo[1]) / res) + 1

    def px(p):
        p = np.atleast_2d(p)
        return np.column_stack([(p[:, 0] - lo[0]) / res, (hi[1] - p[:, 1]) / res])

    img = Image.new("RGB", (w, h), (255, 255, 255))
    d = ImageDraw.Draw(img)
    sel = (occ["z"] > OCC_OBSTACLE_Z[0]) & (occ["z"] < OCC_OBSTACLE_Z[1]) & (occ["x"] > lo[0]) & (occ["x"] < hi[0]) & (occ["y"] > lo[1]) & (occ["y"] < hi[1])
    for u, v in px(np.column_stack([occ["x"][sel], occ["y"][sel]])):
        d.rectangle([u - 1, v - 1, u + 1, v + 1], fill=(90, 90, 90))
    for i, g in enumerate(geo):
        d.polygon([tuple(q) for q in px(g["poly"])], fill=(205, 225, 250) if i % 2 else (180, 205, 245),
                  outline=(60, 90, 160))
    color = [(0, 160, 0) if c >= 0.6 else (230, 140, 0) if c >= spec["limits"]["robot_clearance"] else (220, 0, 0)
             for c in robot_clr]
    q = px(dense)
    for k in range(len(q) - 1):
        d.line([tuple(q[k]), tuple(q[k + 1])], fill=color[k], width=3)
    for g in geo:
        m = px(g["centerline"][len(g["centerline"]) // 2])[0]
        d.text((m[0] + 4, m[1] - 12), str(g["id"] - 20000), fill=(0, 0, 120))
    for name, (x, y, yaw) in [("S", spec["start"])] + list(spec["goals"].items()):
        u, v = px([x, y])[0]
        r = math.radians(yaw)
        col = (0, 0, 220) if name == "S" else (200, 0, 0)
        d.ellipse([u - 6, v - 6, u + 6, v + 6], outline=col, width=2)
        d.line([u, v, u + 18 * math.cos(r), v - 18 * math.sin(r)], fill=col, width=2)
        d.text((u + 8, v + 4), name, fill=col)
    img.save(path)


def main():
    ap = argparse.ArgumentParser(description="설계 YAML 로 Autoware lanelet2 차선 지도(OSM) 만들기와 검증")
    ap.add_argument("--spec", default=None, help="설계 YAML (기본: 패키지 config/lanelet/hospital_center_loop.yaml)")
    ap.add_argument("--out-dir", default=os.path.expanduser("~/Jazzy/Autoware/maps/hospital_lidar"))
    ap.add_argument("--check-only", action="store_true", help="이미 있는 lanelet2_map.osm 만 다시 검증한다")
    args, _ = ap.parse_known_args()
    if args.spec is None:
        from ament_index_python.packages import get_package_share_directory

        args.spec = os.path.join(get_package_share_directory("autoware_isaac_interface"),
                                 "config", "lanelet", "hospital_center_loop.yaml")
    spec = yaml.safe_load(open(args.spec))
    os.makedirs(args.out_dir, exist_ok=True)
    osm_path = os.path.join(args.out_dir, "lanelet2_map.osm")
    info = {"spec": os.path.abspath(args.spec)}
    if not args.check_only:
        loop = Loop(spec["loop"], spec["limits"]["min_radius"])
        lanelets, center, left, right = build(loop, spec)
        write_osm(osm_path, spec, lanelets, center, left, right)
        info.update({"loop_length_m": round(loop.length, 3), "lanelets": [
            {"id": relation_id(ll["index"]), "s0": round(ll["s0"], 3), "s1": round(ll["s1"], 3),
             "length": round(ll["s1"] - ll["s0"], 3), "points": ll["n"] + 1} for ll in lanelets],
            "max_design_curvature": round(max(1.0 / p[2] if p[0] == "arc" else 0.0 for p in loop.prims), 3)})
        print(f"[lanelet] 고리 {loop.length:.2f} m, lanelet {len(lanelets)} 개, 점 {len(center)} 위치 → {osm_path}",
              flush=True)
    checks, geo, dense, robot_clr, goal_info = validate(spec, osm_path, args.out_dir)
    draw_preview(os.path.join(args.out_dir, "lanelet2_preview.png"), spec, geo, dense, robot_clr)
    info.update({"checks": checks.items, "goals": goal_info, "ok": checks.ok,
                 "robot_clearance_min_m": round(float(robot_clr.min()), 3)})
    with open(os.path.join(args.out_dir, "lanelet2_report.json"), "w") as f:
        json.dump(info, f, indent=2, ensure_ascii=False, default=str)
    goals = {"lanelet_map": osm_path, "clearance_pcd": os.path.expanduser(spec["occupancy_pcd"]),
             "spawn": spec["start"], "names": spec["route"], "goals": [spec["goals"][n] for n in spec["route"]]}
    with open(os.path.join(args.out_dir, "drive_goals.yaml"), "w") as f:
        f.write("# make_lanelet_map 이 설계 YAML 에서 만든 drive_test 입력 (map = Isaac world, yaw deg)\n")
        yaml.safe_dump(goals, f, allow_unicode=True, sort_keys=False)
    print(f"[lanelet] 검증 {'통과' if checks.ok else '실패'} ({sum(c['ok'] for c in checks.items)}/{len(checks.items)}). "
          f"미리보기 {os.path.join(args.out_dir, 'lanelet2_preview.png')}", flush=True)
    sys.exit(0 if checks.ok else 1)


if __name__ == "__main__":
    main()
