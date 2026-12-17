# 순환로 (차도·차선·연석+인도·skirt·끝막음), 승하차장 광장 (0.25 m 칸), 시험 경로를 만든다 (Kit 없음). 메시는 dict, 경로는 paths.npz 용 dict
"""단위 m, 부지 좌표 (1층 바닥 z=0). 도로 중심선은 make_lanelet_map.Loop (반시계). d 는 진행 방향 왼쪽 (+, 고리 안쪽) 오프셋이다.

- 차도. z=0, d −3.5..+3.5. 표본은 0.25 m 간격에 호 접점·승하차 경계를 더하고, 이음매는 s=L 열을 따로 둬 UV 가 끊기지 않게 한다.
- 차선. z=+lift. 중앙 노란 겹선 d ±(gap/2 .. gap/2+w), 가장자리 흰 선 d ±(3.5−2w .. 3.5−w).
- 연석+인도. 높이 h 의 띠 d ±(3.5..5.65). 차도 쪽 세운 면 (0 → h), 바깥 세운 면 (h → −skirt). 끊긴 곳은 끝막음.
- 승하차 구간. 북쪽 변 바깥 (건물 쪽) x0..x1 은 띠를 빼고, 광장이 차도 가장자리 (d −3.5) 에 붙는다.
- 광장. 다각형 안 0.25 m 칸 (중심이 안에 든 칸) 중 건물 바닥과 같은 높이 (|z| < 0.01) 인 칸을 뺀 것. 꼭짓점은 칸 격자를 공유한다.
- 시험 경로. 출발점 → (필렛) 바깥 차선 → 고리 한 바퀴 (반경 R+1.75 의 동심 호) → (필렛) 출발점. 0.05 m 점열.
메시 dict: points (N×3), counts, indices, st (N×2, 꼭짓점 UV, 미터), material, double_sided.
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "autoware_isaac_interface"))
from autoware_isaac_interface.make_lanelet_map import Loop  # noqa: E402


def make_loop(cfg):
    return Loop(cfg["road"]["loop"], cfg["road"]["min_radius"])


def dropoff_range(loop, cfg):
    """승하차 구간의 s 범위 (북쪽 변 = 중심선 y 가 가장 큰 직선)."""
    dc = cfg["road"]["dropoff"]
    xy = loop._xy
    y_n = xy[:, 1].max()
    m = (np.abs(xy[:, 1] - y_n) < 1e-6) & (xy[:, 0] >= dc["x0"]) & (xy[:, 0] <= dc["x1"])
    s = loop._s[m]
    return float(s.min()), float(s.max())


def samples(loop, step, extra=()):
    s = np.concatenate([np.arange(0.0, loop.length, step), loop.starts, np.asarray(extra, float)])
    s = np.unique(np.round(s[(s >= 0) & (s < loop.length)], 9))
    return np.concatenate([s, [loop.length]])  # 이음매 열 (s=L 은 s=0 과 같은 자리)


def frame(loop, s):
    """중심점 (n×2) 과 왼쪽 법선 (n×2)."""
    a = np.array([loop.at(v) for v in s])
    h = a[:, 2]
    return a[:, :2], np.column_stack([-np.sin(h), np.cos(h)])


def ribbon(c, n, s, d0, d1, z, material):
    """수평 띠 (d0..d1, 높이 z). UV = (s, d)."""
    k = len(s)
    P = np.vstack([np.column_stack([c + n * d0, np.full(k, z)]), np.column_stack([c + n * d1, np.full(k, z)])])
    st = np.vstack([np.column_stack([s, np.full(k, d0)]), np.column_stack([s, np.full(k, d1)])])
    q = np.arange(k - 1)
    idx = np.column_stack([q, q + 1, k + q + 1, k + q])  # d0 → d1 이 왼쪽이면 위에서 반시계
    if d1 < d0:
        idx = idx[:, ::-1]
    return {"points": P, "counts": np.full(k - 1, 4), "indices": idx.ravel(), "st": st, "material": material,
            "double_sided": False}


def wall(c, n, s, d, z0, z1, material):
    """세운 띠 (오프셋 d, 높이 z0..z1). UV = (s, z). 양면."""
    k = len(s)
    xy = c + n * d
    P = np.vstack([np.column_stack([xy, np.full(k, z0)]), np.column_stack([xy, np.full(k, z1)])])
    st = np.vstack([np.column_stack([s, np.full(k, z0)]), np.column_stack([s, np.full(k, z1)])])
    q = np.arange(k - 1)
    idx = np.column_stack([q, q + 1, k + q + 1, k + q])
    return {"points": P, "counts": np.full(k - 1, 4), "indices": idx.ravel(), "st": st, "material": material,
            "double_sided": True}


def cap(c, n, d0, d1, z0, z1, material):
    """띠 끝막음 (한 점 c 에서 d0..d1 × z0..z1 의 세운 사각형). 양면."""
    a, b = c + n * d0, c + n * d1
    P = np.array([[*a, z0], [*b, z0], [*b, z1], [*a, z1]])
    st = np.array([[d0, z0], [d1, z0], [d1, z1], [d0, z1]])
    return {"points": P, "counts": np.array([4]), "indices": np.arange(4), "st": st, "material": material,
            "double_sided": True}


def merge(meshes, material=None):
    """같은 재질 메시들을 하나로 (꼭짓점 번호를 밀어 붙인다)."""
    P, C, I, ST, off = [], [], [], [], 0
    for m in meshes:
        P.append(m["points"])
        C.append(m["counts"])
        I.append(m["indices"] + off)
        ST.append(m["st"])
        off += len(m["points"])
    return {"points": np.vstack(P), "counts": np.concatenate(C), "indices": np.concatenate(I), "st": np.vstack(ST),
            "material": material or meshes[0]["material"], "double_sided": any(m["double_sided"] for m in meshes)}


def point_in_polygon(px, py, poly):
    inside = np.zeros(np.shape(px), bool)
    for (a, b), (c, d) in zip(poly, np.roll(poly, -1, axis=0)):
        cross = (b > py) != (d > py)
        xi = a + (py - b) * (c - a) / np.where(d != b, d - b, 1e-12)
        inside ^= cross & (px < xi)
    return inside


def plaza(cfg, footprint=None):
    """광장 칸 메시와 칸 표 (bool 격자, 원점, 크기)."""
    pc = cfg["plaza"]
    poly = np.asarray(pc["polygon"], float)
    r = pc["cell"]
    x0, y0 = np.floor(poly.min(axis=0) / r) * r
    nx, ny = (np.ceil((poly.max(axis=0) - [x0, y0]) / r)).astype(int)
    cx = x0 + (np.arange(nx) + 0.5) * r
    cy = y0 + (np.arange(ny) + 0.5) * r
    X, Y = np.meshgrid(cx, cy)
    keep = point_in_polygon(X, Y, poly)
    removed = 0
    if footprint is not None:
        fo, fr, ft = footprint["origin"], float(footprint["res"]), footprint["floor_top"]
        i = np.floor((Y - fo[1]) / fr).astype(int)
        j = np.floor((X - fo[0]) / fr).astype(int)
        ok = (i >= 0) & (i < ft.shape[0]) & (j >= 0) & (j < ft.shape[1])
        z = np.full(X.shape, np.nan)
        z[ok] = ft[i[ok], j[ok]]
        same = keep & (np.abs(z) < 0.01)
        removed = int(same.sum())
        keep &= ~same
    ii, jj = np.nonzero(keep)
    node = lambda i, j: i * (nx + 1) + j  # noqa: E731
    quads = np.column_stack([node(ii, jj), node(ii, jj + 1), node(ii + 1, jj + 1), node(ii + 1, jj)])
    used, inv = np.unique(quads.ravel(), return_inverse=True)
    gi, gj = used // (nx + 1), used % (nx + 1)
    P = np.column_stack([x0 + gj * r, y0 + gi * r, np.zeros(len(used))])
    mesh = {"points": P, "counts": np.full(len(quads), 4), "indices": inv, "st": P[:, :2].copy(), "material": "paving",
            "double_sided": False}
    return mesh, {"cells": keep, "origin": np.array([x0, y0]), "cell": r, "removed_floor_cells": removed}


def fillet_open(vertices, step=0.05):
    """열린 꺾은선 [(x, y, r)] 을 꼭짓점마다 반경 r 필렛으로 이은 점열 (처음·끝 r 무시)."""
    V = [np.array(v[:2], float) for v in vertices]
    pts = [V[0]]
    for i in range(1, len(V) - 1):
        r = float(vertices[i][2])
        u_in = (V[i] - V[i - 1]) / np.linalg.norm(V[i] - V[i - 1])
        u_out = (V[i + 1] - V[i]) / np.linalg.norm(V[i + 1] - V[i])
        sweep = math.atan2(u_in[0] * u_out[1] - u_in[1] * u_out[0], float(u_in @ u_out))
        d = r * math.tan(abs(sweep) / 2.0)
        t1, t2 = V[i] - u_in * d, V[i] + u_out * d
        if np.linalg.norm(t1 - pts[-1]) > 1e-9 and (t1 - pts[-1]) @ u_in < 0:
            raise ValueError(f"꼭짓점 {i}: 앞 구간이 필렛 접선 길이 {d:.2f} m 보다 짧다")
        c = t1 + np.array([-u_in[1], u_in[0]]) * r * math.copysign(1.0, sweep)
        pts += list(_line(pts[-1], t1, step)[1:])
        phi0 = math.atan2(t1[1] - c[1], t1[0] - c[0])
        na = max(int(math.ceil(abs(sweep) * r / step)), 1)
        pts += [c + r * np.array([math.cos(phi0 + sweep * k / na), math.sin(phi0 + sweep * k / na)]) for k in range(1, na + 1)]
    pts += list(_line(pts[-1], V[-1], step)[1:])
    return np.array(pts)


def _line(a, b, step):
    n = max(int(math.ceil(np.linalg.norm(b - a) / step)), 1)
    return [a + (b - a) * k / n for k in range(n + 1)]


def lane_loop_vertices(cfg, offset):
    """도로 중심선 꼭짓점 (볼록·반시계 사각형) 을 바깥으로 offset 만큼 민 동심 차선 꼭짓점."""
    V = np.asarray(cfg["road"]["loop"], float)
    c = V[:, :2].mean(axis=0)
    out = []
    for x, y, r in V:
        sx, sy = math.copysign(1.0, x - c[0]), math.copysign(1.0, y - c[1])
        out.append([x + sx * offset, y + sy * offset, r + offset])
    return out


def route(cfg):
    """시험 경로 점열과 출발 자세."""
    rc = cfg["route"]
    x, y = rc["start"]
    lane = lane_loop_vertices(cfg, rc["lane_offset"])  # [남서, 남동, 북동, 북서]
    y_lane = lane[2][1]
    sw, se, ne, nw = lane
    verts = [[x, y, 0.0], [x, y_lane, rc["turn_radius"]], nw, sw, se, ne, [x, y_lane, rc["turn_radius"]], [x, y, 0.0]]
    xy = fillet_open(verts, rc["step"])
    return xy, np.array([x, y, math.degrees(math.atan2(xy[1, 1] - xy[0, 1], xy[1, 0] - xy[0, 0]))])


def offset_line(loop, d, step=0.05, s_range=None):
    s = np.arange(0.0, loop.length, step)
    if s_range is not None:
        a, b = s_range
        s = s[(s < a) | (s > b)]
    c, n = frame(loop, s)
    return c + n * d


def build(cfg, footprint=None):
    """(메시 dict 들, 경로 dict, 보고 dict)."""
    rd = cfg["road"]
    loop = make_loop(cfg)
    lw, lc, cb, sw, sk = rd["lane_width"], rd["line"], rd["curb"], rd["sidewalk"]["width"], rd["skirt"]
    edge, h = lw, cb["height"]
    outer = edge + cb["width"] + sw
    s_a, s_b = dropoff_range(loop, cfg)
    s = samples(loop, rd["sample"], (s_a, s_b))
    c, n = frame(loop, s)
    meshes = {"road": ribbon(c, n, s, -edge, edge, 0.0, "asphalt")}
    g, w, z = lc["gap"], lc["width"], lc["lift"]
    meshes["line_yellow"] = merge([ribbon(c, n, s, g / 2, g / 2 + w, z, "line_yellow"),
                                   ribbon(c, n, s, -g / 2 - w, -g / 2, z, "line_yellow")])
    meshes["line_white"] = merge([ribbon(c, n, s, edge - 2 * w, edge - w, z, "line_white"),
                                  ribbon(c, n, s, -edge + w, -edge + 2 * w, z, "line_white")])
    # 안쪽 연석+인도 (고리 전체)
    walk = [ribbon(c, n, s, edge, outer, h, "concrete"), wall(c, n, s, edge, 0.0, h, "concrete"),
            wall(c, n, s, outer, -sk, h, "concrete")]
    # 바깥 연석+인도 (승하차 구간 빼고, s_b → s_a + L 로 이어진 열린 띠)
    so = np.concatenate([s[(s >= s_b) & (s < loop.length)], s[s <= s_a] + loop.length])
    co, no = frame(loop, so % loop.length)
    walk += [ribbon(co, no, so, -outer, -edge, h, "concrete"), wall(co, no, so, -edge, 0.0, h, "concrete"),
             wall(co, no, so, -outer, -sk, h, "concrete"),
             cap(co[0], no[0], -edge, -outer, -sk, h, "concrete"), cap(co[-1], no[-1], -edge, -outer, -sk, h, "concrete")]
    meshes["walk"] = merge(walk)
    meshes["plaza"], pz = plaza(cfg, footprint)
    rxy, start = route(cfg)
    paths = {
        "route": rxy, "start": start, "loop_vertices": np.asarray(rd["loop"], float),
        "center": offset_line(loop, 0.0), "lane_outer": offset_line(loop, -rd["lane_width"] / 2),
        "edge_outer": offset_line(loop, -edge), "edge_inner": offset_line(loop, edge),
        "walk_outer": offset_line(loop, -outer), "walk_inner": offset_line(loop, outer),
        "curb_xy": np.vstack([offset_line(loop, -edge, s_range=(s_a, s_b)), offset_line(loop, edge)]),
        "plaza_polygon": np.asarray(cfg["plaza"]["polygon"], float), "dropoff_s": np.array([s_a, s_b]),
        "lane_loop_vertices": np.asarray(lane_loop_vertices(cfg, rd["lane_width"] / 2), float),
    }
    rep = {"loop_length": loop.length, "dropoff_length": s_b - s_a, "route_length": float(np.sum(np.linalg.norm(np.diff(rxy, axis=0), axis=1))),
           "samples": len(s), "plaza_cells": int(pz["cells"].sum()), "plaza_removed_floor_cells": pz["removed_floor_cells"],
           "min_inner_walk_radius": min(float(v[2]) - outer for v in rd["loop"])}
    return meshes, paths, rep, loop
