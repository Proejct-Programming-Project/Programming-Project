# 제자리 회전 로봇용으로 방향 없이 지도 전체 격자에서 any-angle 최단 경로를 짜고 꺾이는 곳을 원호로 둥글리는 ROS 없는 모듈 (omni_planner·path_metrics 가 쓴다)
"""omni 계획 (계획 2026-12-02 C, 사용자 설계 '방향 상관없이 최단 경로 → 제자리 회전 → 주행').

1. 격자. lanelet2 지도의 parking_lot 직사각형을 costmap_generator 와 같은 규칙 (칸 중심이 직사각형 안이면 자유, 0.2 m, 원점은
   0.2 m 배수) 으로 지도 전체 한 장에 그린다 (make_freespace_map.costmap_grid). 70 m 창 제한이 없다.
2. 여유. 칸마다 장애물 칸 가장자리까지 거리 (field). 외접원 0.62 m + 0.2 m = CLEARANCE_M 0.82 m 를 지켜야 한다. 그래프와 직선
   검사는 칸 근사 오차를 덮게 0.05 m 를 더 띄운다 (GO_M). 벽에서 SOFT_M (= 원호 반지름) 안쪽 띠는 벌점을 둬 갈 곳이 넓으면
   원호가 들어갈 만큼 떨어져 지나간다.
3. 최단 경로. 8-이웃 격자 Dijkstra (scipy) → 줄 당기기 (앞 점에서 보이는 가장 먼 점으로 건너뛰기, 직선이 벌점 띠에 원래 경로보다
   깊이 들어가지 않을 때만) 로 any-angle 꼭짓점 경로를 만든다.
4. 모서리. 꺾이는 곳마다 반지름 RADIUS_M 원호를 넣는다 (곡률 0.83 ≤ planning_validator 1.0, yaw_first 사슬 검사 0.9).
   두 원호가 한 직선에 다 들어가지 않으면 같은 쪽으로 꺾는 두 꼭짓점은 앞뒤 직선의 교점 하나로 합치고, 아니면 반지름을 R_MIN_M
   까지 줄인다. 원호가 벽에 0.82 m 보다 가까우면 반지름을 줄여 본다. 그래도 안 되면 실패다.
5. 출발·도착이 여유 띠 안이면 (탁자 앞 등) 가장 가까운 갈 수 있는 칸까지 직선으로 잇는다 (그 구간은 외접원 + 0.02 m 만 지킨다).
6. yaw 는 경로 접선이다. 출발 회전은 Rotation Shim, 도착 방향은 다리 (nav2_path_bridge) 가 끝 자세를 goal yaw 로 바꿔 RPP 가
   끝에서 제자리 회전으로 맞춘다.
7. 차로 모드 (lanes = road_lanes.RoadLanes, 2026-12-06 우측통행). 도로 칸은 격자에서 빠지고 도로 위는 차로 마디로만 간다.
   그래프는 방향이 있다. 격자는 양방향, 차로 사슬은 진행 방향만 (바깥 반시계, 안쪽 시계), 유턴·광장 연결은 꼭짓점이 있는 큰
   간선이다 (가운데선을 건너면 벌점 10 m). 도로 위 출발은 자기 차로 앞 마디 또는 그 자리 유턴으로, 도로 위 도착은 자기 차로
   뒤 마디에서 잇는다. 격자 구간만 줄 당기고 (직선이 도로 칸을 지나면 안 보임), 차로 마디는 그대로 둔 뒤 4 의 원호를 넣는다.
   결과에 crossings (가운데선 건넘 수)·road_m·lane_check 를 더한다. lanes 가 없으면 1–6 그대로다.
plan() 은 {ok, error, arr [[x, y, yaw, 0]], length_m, plan_s, corners, r_min, clear_min_m, ...} 를 돌려준다.
"""
import math
import time
import xml.etree.ElementTree as ET

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from autoware_isaac_interface import make_freespace_map as M
from autoware_isaac_interface.road_lanes import densify

RES = 0.2  # costmap_generator 와 같은 칸
PAD_M = 2.0  # 직사각형 둘레 밖 여백 (점유)
CIRCUM_M = 0.6226  # 베이스 0.96 × 0.793 m 외접원 반지름 (Nav2 footprint)
CLEARANCE_M = 0.82  # 외접원 + 0.2 m
GO_M = CLEARANCE_M + 0.05  # 그래프·직선 검사 문턱 (칸 근사 오차 덮기)
END_M = CIRCUM_M + 0.02  # 여유 띠 안 출발·도착 잇기 구간이 지킬 거리 (제자리 회전)
LINK_M = 1.5  # 여유 띠 안 끝점에서 이 안의 잇기 직선만 go 보다 벽에 가까워도 된다
RADIUS_M = 1.2  # 모서리 원호 반지름
R_MIN_M = 1.12  # 곡률 0.893 (yaw_first 사슬 검사 0.9 아래)
SOFT_M = 1.2  # 벽에서 이 안이면 벌점 (원호가 들어갈 자리)
PENALTY = 3.0  # 벌점 띠 가장 안쪽에서 길이 1 m 당 더하는 비용
PEN_SLACK = 0.1  # 줄 당기기 직선이 원래 경로보다 벌점 띠에 더 들어가도 되는 정도 (띠 폭의 10% = 0.03 m)
LEAD_START_M = 0.6  # 첫 원호 앞 직선 (Shim 은 경로 앞 0.5 m 점의 방위로 돈다)
LEAD_END_M = 0.5  # 끝 원호 뒤 직선 (RPP 끝 접근)
STEP_M = 0.2  # 출력 점 간격
LOS_STEP_M = 0.05  # 직선 검사 표본 간격
NEIGHBORS = ((0, 1), (1, 0), (1, 1), (1, -1))


def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def read_parking_lots(osm):
    """lanelet2 OSM → parking_lot 직사각형 [[x0, x1, y0, y1]] (make_freespace_map.write_osm 이 쓴 축 나란한 네 점)."""
    root = ET.parse(osm).getroot()
    nodes = {}
    for n in root.iter("node"):
        tag = {t.get("k"): t.get("v") for t in n.findall("tag")}
        nodes[n.get("id")] = (float(tag["local_x"]), float(tag["local_y"]))
    rects = []
    for w in root.iter("way"):
        tag = {t.get("k"): t.get("v") for t in w.findall("tag")}
        if tag.get("type") != "parking_lot":
            continue
        p = np.array([nodes[nd.get("ref")] for nd in w.findall("nd")])
        xs, ys = np.unique(np.round(p[:, 0], 4)), np.unique(np.round(p[:, 1], 4))
        if len(p) != 4 or len(xs) != 2 or len(ys) != 2:
            raise ValueError(f"{osm}: parking_lot way {w.get('id')} 가 축 나란한 직사각형이 아니다")
        rects.append([xs[0], xs[1], ys[0], ys[1]])
    if not rects:
        raise ValueError(f"{osm}: parking_lot 이 없다")
    return np.array(rects)


def arc_len(xy):
    xy = np.asarray(xy, float)
    return float(np.hypot(*np.diff(xy, axis=0).T).sum()) if len(xy) > 1 else 0.0


class OmniMap:
    """지도 한 장의 격자·여유·그래프. 한 번 만들고 계획마다 쓴다."""

    def __init__(self, rects, res=RES, lanes=None):
        rm = np.asarray(rects, float)
        self.rects, self.res = rm, res
        cx, cy = (rm[:, 0].min() + rm[:, 1].max()) / 2.0, (rm[:, 2].min() + rm[:, 3].max()) / 2.0
        n = int(math.ceil(max(rm[:, 1].max() - rm[:, 0].min(), rm[:, 3].max() - rm[:, 2].min()) / res + 2 * PAD_M / res))
        n += n % 2  # 짝수면 원점이 res 배수 (costmap_generator 70 m 창과 같은 격자)
        self.occ, self.origin = M.costmap_grid(rm, (cx, cy), res, n)
        H, W = self.occ.shape
        # 칸 중심 → 가장 가까운 장애물 칸 가장자리 (축 방향은 정확, 대각은 ≤ 0.04 m 크게 본다. 최종 검사는 clearance_exact)
        self.field = ndimage.distance_transform_edt(~self.occ) * res - res / 2.0
        edge = self.occ & ndimage.binary_dilation(~self.occ, structure=np.ones((3, 3), bool))
        iy, ix = np.nonzero(edge)
        self.edge_xy = np.column_stack([self.origin[0] + (ix + 0.5) * res, self.origin[1] + (iy + 0.5) * res])
        self.tree = cKDTree(self.edge_xy)
        self.pen = np.clip((SOFT_M - self.field) / (SOFT_M - GO_M), 0.0, 1.0)
        self.graphs = {}
        self.shape = (H, W)
        self.lanes = lanes
        if lanes is not None:
            self._init_lanes()

    @classmethod
    def from_osm(cls, osm, res=RES, lanes=None):
        return cls(read_parking_lots(osm), res, lanes)

    # ------------------------------------------------------------ 좌표
    def cell(self, x, y):
        return int(math.floor((y - self.origin[1]) / self.res)), int(math.floor((x - self.origin[0]) / self.res))

    def center(self, i, j):
        return self.origin[0] + (j + 0.5) * self.res, self.origin[1] + (i + 0.5) * self.res

    def inside(self, i, j):
        return 0 <= i < self.shape[0] and 0 <= j < self.shape[1]

    def sample(self, grid, xy):
        """칸 값 격자를 점 (N, 2) 에서 쌍선형 보간 (칸 중심 기준). 밖은 가장자리 값."""
        fx = (xy[:, 0] - self.origin[0]) / self.res - 0.5
        fy = (xy[:, 1] - self.origin[1]) / self.res - 0.5
        H, W = self.shape
        j0 = np.clip(np.floor(fx).astype(int), 0, W - 2)
        i0 = np.clip(np.floor(fy).astype(int), 0, H - 2)
        tx, ty = np.clip(fx - j0, 0.0, 1.0), np.clip(fy - i0, 0.0, 1.0)
        return ((1 - ty) * ((1 - tx) * grid[i0, j0] + tx * grid[i0, j0 + 1])
                + ty * ((1 - tx) * grid[i0 + 1, j0] + tx * grid[i0 + 1, j0 + 1]))

    def clearance_exact(self, xy):
        """점 (N, 2) 에서 장애물 칸 (정사각형) 까지 정확한 거리 [m]. 칸 안이면 0."""
        xy = np.atleast_2d(np.asarray(xy, float))
        _, idx = self.tree.query(xy, k=min(9, len(self.edge_xy)))
        c = self.edge_xy[np.atleast_2d(idx)]
        h = self.res / 2.0
        dx = np.maximum(np.abs(c[..., 0] - xy[:, None, 0]) - h, 0.0)
        dy = np.maximum(np.abs(c[..., 1] - xy[:, None, 1]) - h, 0.0)
        d = np.hypot(dx, dy).min(axis=1)
        ij = np.floor((xy - np.asarray(self.origin)) / self.res).astype(int)
        H, W = self.shape
        ok = (ij[:, 0] >= 0) & (ij[:, 0] < W) & (ij[:, 1] >= 0) & (ij[:, 1] < H)
        occ = np.ones(len(xy), bool)
        occ[ok] = self.occ[ij[ok, 1], ij[ok, 0]]
        return np.where(occ, 0.0, d)

    # ------------------------------------------------------------ 그래프
    def graph(self, go, penalty):
        """field ≥ go 칸의 8-이웃 그래프 (가중 = 길이 × (1 + penalty × 두 칸 벌점 평균)). 캐시한다.
        차로 모드는 도로 칸을 빼고 방향 있는 그래프다 (격자 양방향 + 차로 사슬 진행 방향 + 유턴·광장 큰 간선, 모듈 설명 7)."""
        key = (round(go, 4), round(penalty, 4))
        if key not in self.graphs:
            H, W = self.shape
            ok = self.field >= go
            if self.lanes is not None:
                ok &= ~self.road
            idx = np.arange(H * W).reshape(H, W)
            rows, cols, ws = [], [], []
            for dy, dx in NEIGHBORS:
                sa = (slice(0, H - dy), slice(max(0, -dx), W - max(0, dx)))
                sb = (slice(dy, H), slice(max(0, dx), W + min(0, dx)))
                m = ok[sa] & ok[sb]
                rows.append(idx[sa][m])
                cols.append(idx[sb][m])
                pa, pb = self.pen[sa][m], self.pen[sb][m]
                ws.append(self.res * math.hypot(dy, dx) * (1.0 + penalty * 0.5 * (pa + pb)))
            n_all = H * W
            if self.lanes is not None:
                L = self.lanes
                rows, cols, ws = rows + cols, cols + rows, ws + ws
                k = np.arange(L.n)
                for lane, nxt in ((0, (k + 1) % L.n), (1, (k - 1) % L.n)):
                    rows.append(self.N0 + lane * L.n + k)
                    cols.append(self.N0 + lane * L.n + nxt)
                    ws.append(np.hypot(*(L.lane_xy[lane, nxt] - L.lane_xy[lane, k]).T))
                if self.macro:
                    keys = np.array(list(self.macro.keys()), dtype=np.int64)
                    rows.append(keys[:, 0])
                    cols.append(keys[:, 1])
                    ws.append(np.array([c for _, c in self.macro.values()]))
                n_all = self.N0 + 2 * L.n
            g = coo_matrix((np.concatenate(ws), (np.concatenate(rows), np.concatenate(cols))), shape=(n_all, n_all)).tocsr()
            self.graphs[key] = (g, ok)
        return self.graphs[key]

    def nearest_ok(self, ok, x, y, max_m=3.0):
        """(x, y) 에서 가장 가까운 ok 칸 (i, j) (max_m 안), 없으면 None. 둘레 창만 본다."""
        i, j = self.cell(x, y)
        r = int(math.ceil(max_m / self.res)) + 1
        H, W = self.shape
        i0, i1, j0, j1 = max(0, i - r), min(H, i + r + 1), max(0, j - r), min(W, j + r + 1)
        sub = ok[i0:i1, j0:j1]
        if not sub.any():
            return None
        ii, jj = np.nonzero(sub)
        cx = self.origin[0] + (jj + j0 + 0.5) * self.res
        cy = self.origin[1] + (ii + i0 + 0.5) * self.res
        d = np.hypot(cx - x, cy - y)
        k = int(np.argmin(d))
        return (int(ii[k] + i0), int(jj[k] + j0)) if d[k] <= max_m else None

    def grid_path(self, s_ij, g_ij, go, penalty):
        """칸 경로 [(i, j)] (s → g), 없으면 None."""
        g, ok = self.graph(go, penalty)
        W = self.shape[1]
        a, b = s_ij[0] * W + s_ij[1], g_ij[0] * W + g_ij[1]
        dist, pred = dijkstra(g, directed=False, indices=a, return_predecessors=True, limit=np.inf)
        if not np.isfinite(dist[b]):
            return None
        out = [b]
        while out[-1] != a:
            out.append(int(pred[out[-1]]))
        return [(k // W, k % W) for k in out[::-1]]

    # ------------------------------------------------------------ 줄 당기기
    def seg_points(self, a, b, step=LOS_STEP_M):
        n = max(1, int(math.ceil(math.hypot(b[0] - a[0], b[1] - a[1]) / step)))
        t = np.linspace(0.0, 1.0, n + 1)
        return np.column_stack([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t])

    def visible(self, a, b, go, pen_cap):
        pts = self.seg_points(a, b)
        if self.lanes is not None and self.touches_road(pts):
            return False
        return bool((self.sample(self.field, pts) >= go).all() and (self.sample(self.pen, pts) <= pen_cap + PEN_SLACK).all())

    def touches_road(self, pts):
        """차로 모드: 점들 가운데 도로 칸 (쌍선형 ≥ 0.5) 이 있나. 격자 직선은 도로를 지나지 않는다 (도로는 차로 마디로만 간다)."""
        return bool((self.sample(self.road_f, np.asarray(pts, float)) >= 0.5).any())

    def string_pull(self, pts, go, use_pen=True):
        """칸 중심 점열 → any-angle 꼭짓점. 앞 꼭짓점에서 보이는 가장 먼 점으로 (배로 늘려 찾고 반으로 좁힌다)."""
        pts = [tuple(p) for p in pts]
        pen = self.sample(self.pen, np.array(pts)) if use_pen else np.zeros(len(pts))
        out, a = [pts[0]], 0
        n = len(pts)
        while a < n - 1:
            def ok(k):
                cap = float(pen[a:k + 1].max()) if use_pen else 1.0
                return self.visible(pts[a], pts[k], go, cap)
            step, best = 1, a + 1
            while a + step < n and ok(a + step):
                best = a + step
                step *= 2
            lo, hi = best, min(n - 1, a + step)
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if ok(mid):
                    lo = mid
                else:
                    hi = mid
            if hi != lo and ok(hi):
                lo = hi
            out.append(pts[lo])
            a = lo
        return self.prune(out, go, use_pen)

    def seg_pen(self, a, b):
        return float(self.sample(self.pen, self.seg_points(a, b)).max())

    def prune(self, verts, go, use_pen=True):
        """앞뒤 꼭짓점이 서로 보이면 가운데 꼭짓점을 뺀다 (줄 당기기가 남긴 짧은 계단). 새 직선은 두 직선보다 벌점 띠에
        깊이 들어가지 않아야 한다."""
        v = list(verts)
        changed = True
        while changed and len(v) > 2:
            changed = False
            k = 1
            while k < len(v) - 1:
                cap = max(self.seg_pen(v[k - 1], v[k]), self.seg_pen(v[k], v[k + 1])) if use_pen else 1.0
                if self.visible(v[k - 1], v[k + 1], go, cap):
                    del v[k]
                    changed = True
                else:
                    k += 1
        return v

    # ------------------------------------------------------------ 계획
    def anchor(self, ok, x, y, go):
        """출발·도착 점 → (칸, 잇기 구간 [점]) . 갈 수 있는 칸이면 잇기 없음. 여유 띠 안이면 가장 가까운 칸까지 직선 (END_M 지킴)."""
        i, j = self.cell(x, y)
        if self.inside(i, j) and ok[i, j] and float(self.sample(self.field, np.array([[x, y]]))[0]) >= go:
            return (i, j), [], None
        c = self.nearest_ok(ok, x, y)
        if c is None:
            return None, None, "갈 수 있는 칸이 3 m 안에 없다"
        e = self.center(*c)
        clear = self.clearance_exact(self.seg_points((x, y), e))
        if clear.min() < END_M:
            return None, None, f"여유 띠 안이고 잇는 직선이 벽에 {clear.min():.2f} m (< {END_M:.2f})"
        return c, [e], None

    def link_ok(self, end, far, go):
        """여유 띠 안 끝점 end 에서 far 로 바로 가도 되나: 직선이 END_M 을 지키고, go 보다 가까운 점은 end 에서 LINK_M 안이다."""
        pts = self.seg_points(end, far)
        if self.lanes is not None and self.touches_road(pts):
            return False
        c = self.clearance_exact(pts)
        near = np.hypot(pts[:, 0] - end[0], pts[:, 1] - end[1]) <= LINK_M
        return bool((c >= END_M).all() and ((c >= go) | near).all())

    def plan(self, s, g, go=GO_M, penalty=PENALTY, radius=RADIUS_M, fillet_on=True):
        """s, g = (x, y[, yaw]). yaw 는 쓰지 않는다 (경로 접선). 반환 dict (모듈 설명)."""
        t0 = time.perf_counter()
        out = {"ok": False, "error": "", "start": list(s[:2]), "goal": list(g[:2])}
        if self.lanes is not None:
            return self._plan_lanes(s, g, go, penalty, radius, fillet_on, t0, out)
        _, ok = self.graph(go, penalty)
        sc, s_link, err = self.anchor(ok, s[0], s[1], go)
        if err:
            out.update(error=f"출발: {err}", plan_s=round(time.perf_counter() - t0, 3))
            return out
        gc, g_link, err = self.anchor(ok, g[0], g[1], go)
        if err:
            out.update(error=f"도착: {err}", plan_s=round(time.perf_counter() - t0, 3))
            return out
        cells = self.grid_path(sc, gc, go, penalty)
        if cells is None:
            out.update(error="이어진 길이 없다", plan_s=round(time.perf_counter() - t0, 3))
            return out
        grid_pts = [self.center(i, j) for i, j in cells]
        grid_pts[0] = grid_pts[0] if s_link else (float(s[0]), float(s[1]))
        grid_pts[-1] = grid_pts[-1] if g_link else (float(g[0]), float(g[1]))
        verts = self.string_pull(grid_pts, go, use_pen=penalty > 0)
        verts = ([(float(s[0]), float(s[1]))] if s_link else []) + verts + ([(float(g[0]), float(g[1]))] if g_link else [])
        verts = drop_close(verts)
        if s_link and len(verts) >= 3 and self.link_ok(verts[0], verts[2], go):  # 띠 밖 첫 칸을 거치지 않고 바로 간다
            del verts[1]
        if g_link and len(verts) >= 3 and self.link_ok(verts[-1], verts[-3], go):
            del verts[-2]
        return self._smooth(out, verts, s_link, g_link, go, radius, fillet_on, t0)

    def _smooth(self, out, verts, s_link, g_link, go, radius, fillet_on, t0):
        """꼭짓점 경로 → 모서리 원호 → 벽에 가까운 원호 반지름 줄이기 (모듈 설명 4·5). out 을 채워 돌려준다."""
        out.update(vertices=[list(map(float, v)) for v in verts], polyline_m=round(arc_len(verts), 3),
                   start_link=bool(s_link), goal_link=bool(g_link))
        if not fillet_on:
            out.update(ok=True, length_m=out["polyline_m"], plan_s=round(time.perf_counter() - t0, 3))
            return out
        f = fillet(verts, radius, R_MIN_M, LEAD_START_M, LEAD_END_M)
        if f["error"]:  # 원호가 안 들어가면 벌점 띠 조건 없이 (여유만 보고) 꼭짓점을 더 빼 본다
            relaxed = self.prune(verts, go, use_pen=False)
            if len(relaxed) < len(verts):
                f2 = fillet(relaxed, radius, R_MIN_M, LEAD_START_M, LEAD_END_M)
                if not f2["error"]:
                    verts, f = relaxed, f2
                    out.update(vertices=[list(map(float, v)) for v in verts], polyline_m=round(arc_len(verts), 3), relaxed=True)
        if f["error"]:
            out.update(error=f["error"], plan_s=round(time.perf_counter() - t0, 3))
            return out
        radii = list(f["radii"])
        for _ in range(8):  # 벽에 가까운 원호는 반지름을 줄여 다시
            arr = sample_path(f["verts"], radii, STEP_M)
            clear = self.clearance_exact(arr[:, :2])
            s_arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(arr[:, :2], axis=0).T))])
            need = np.full(len(arr), CLEARANCE_M)
            if s_link:
                need[s_arc <= arc_len(verts[:2]) + radius * math.pi / 2] = END_M
            if g_link:
                need[s_arc >= s_arc[-1] - arc_len(verts[-2:]) - radius * math.pi / 2] = END_M
            bad = clear < need - 1e-6
            if not bad.any():
                break
            hit = corner_of(f["verts"], radii, arr[bad, :2])
            shrink = [k for k in hit if radii[k] > R_MIN_M + 1e-6]
            if not shrink:
                k = int(np.argmax(bad))
                out.update(error=f"원호가 벽에 {clear[k]:.2f} m (< {need[k]:.2f}), ({arr[k, 0]:.1f}, {arr[k, 1]:.1f})",
                           plan_s=round(time.perf_counter() - t0, 3))
                return out
            for k in shrink:
                radii[k] = max(R_MIN_M, radii[k] - 0.04)
        else:
            out.update(error="원호 반지름 줄이기가 끝나지 않았다", plan_s=round(time.perf_counter() - t0, 3))
            return out
        arr = np.column_stack([arr, np.zeros(len(arr))])
        r_used = [r for r in radii if r > 0]
        out.update(ok=True, arr=arr, length_m=round(float(s_arc[-1]), 3), corners=len(r_used),
                   r_min=round(min(r_used), 3) if r_used else None, clear_min_m=round(float(clear.min()), 3),
                   merged=f["merged"], plan_s=round(time.perf_counter() - t0, 3))
        return out

    # ------------------------------------------------------------ 차로 모드 (2026-12-06 우측통행)
    def _init_lanes(self):
        """도로 칸 (칸 중심이 lanes.on_road) 을 표시하고 차로 마디 2n 개를 격자 칸 뒤 번호 (N0 + lane·n + k) 로 붙인다.
        유턴·광장 연결은 꼭짓점이 있는 큰 간선 (macro[(u, v)] = (꼭짓점, 비용)) 이다."""
        L = self.lanes
        H, W = self.shape
        iy, ix = np.nonzero(~self.occ)
        road = np.zeros((H, W), bool)
        road[iy, ix] = L.on_road(np.column_stack([self.origin[0] + (ix + 0.5) * self.res, self.origin[1] + (iy + 0.5) * self.res]))
        self.road, self.road_f = road, road.astype(float)
        self.N0 = H * W
        self.lane_clear_min = float(self.clearance_exact(L.lane_xy.reshape(-1, 2)).min())
        self.plaza = L.plaza_links(L.grid_attach(self.field, self.origin, self.res, GO_M), self.clearance_exact, CLEARANCE_M)
        self.link_counts = {k: sum(1 for lk in self.plaza if lk["kind"] == k) for k in ("merge", "exit", "cross_in", "cross_out")}
        self.macro = {}
        for a, k, b, land, pts, cost in L.uturns():
            self._add_macro(self.lane_node(a, k), self.lane_node(b, land), pts, cost)
        for lk in self.plaza:
            c, ln = lk["cell"][0] * W + lk["cell"][1], self.lane_node(lk["lane"], lk["k"])
            u, v = (c, ln) if lk["kind"] in ("merge", "cross_in") else (ln, c)
            self._add_macro(u, v, lk["pts"], lk["cost"])

    def _add_macro(self, u, v, pts, cost):
        if (u, v) not in self.macro or cost < self.macro[(u, v)][1]:
            self.macro[(u, v)] = (np.asarray(pts, float), float(cost))

    def lane_node(self, lane, k):
        return self.N0 + lane * self.lanes.n + int(k)

    def node_xy(self, i):
        """그래프 노드 → 점 (격자 칸 중심 또는 차로 마디)."""
        if i < self.N0:
            return self.center(i // self.shape[1], i % self.shape[1])
        j = i - self.N0
        p = self.lanes.lane_xy[j // self.lanes.n, j % self.lanes.n]
        return float(p[0]), float(p[1])

    def _plan_lanes(self, s, g, go, penalty, radius, fillet_on, t0, out):
        """차로 모드 계획 (모듈 설명 7). 출발·도착 후보마다 잇기 비용 + 방향 있는 Dijkstra 로 가장 싼 쌍을 고른다."""
        L, W = self.lanes, self.shape[1]
        G, ok = self.graph(go, penalty)
        sp, gp = np.array(s[:2], float), np.array(g[:2], float)
        s_road, g_road = (bool(v) for v in L.on_road([sp, gp]))

        def fail(msg):
            out.update(error=msg, plan_s=round(time.perf_counter() - t0, 3))
            return out

        # 후보 (노드, 잇기 비용, 잇기 꼭짓점, 종류). 도로 위는 차로 마디로, 도로 밖은 격자 칸으로 (여유 띠 안이면 칸 중심까지 직선)
        if s_road:
            starts = [(self.lane_node(lane, k), c, pts, kind) for lane, k, pts, c, kind in L.start_links(*sp)]
            s_link = bool(self.clearance_exact(sp)[0] < go)
        else:
            sc, link, err = self.anchor(ok, s[0], s[1], go)
            if err:
                return fail(f"출발: {err}")
            starts, s_link = [(sc[0] * W + sc[1], 0.0, np.array([sp] + link), "grid")], bool(link)
        if g_road:
            goals = [(self.lane_node(lane, k), c, pts, kind) for lane, k, pts, c, kind in L.goal_links(*gp)]
            g_link = bool(self.clearance_exact(gp)[0] < go)
        else:
            gc, link, err = self.anchor(ok, g[0], g[1], go)
            if err:
                return fail(f"도착: {err}")
            goals, g_link = [(gc[0] * W + gc[1], 0.0, np.array(link + [gp]), "grid")], bool(link)
        best = None
        if s_road and g_road and L.direct_ok(sp, gp):  # 같은 차로 앞 목표는 바로 간다
            best = (float(np.hypot(*(gp - sp))), None, None, None)
        for si, (sn, s_cost, _, _) in enumerate(starts):
            dist, pred = dijkstra(G, directed=True, indices=sn, return_predecessors=True)
            for gi, (gn, g_cost, _, _) in enumerate(goals):
                tot = s_cost + float(dist[gn]) + g_cost
                if math.isfinite(tot) and (best is None or tot < best[0] - 1e-9):
                    best = (tot, si, gi, pred)
        if best is None:
            return fail("이어진 길이 없다")
        if best[1] is None:
            verts, skip, kinds = [tuple(sp), tuple(gp)], (math.inf, 0.0), ("direct", "direct")
        else:
            _, si, gi, pred = best
            sn, _, s_pts, s_kind = starts[si]
            gn, _, g_pts, g_kind = goals[gi]
            seq = [gn]
            while seq[-1] != sn:
                seq.append(int(pred[seq[-1]]))
            runs = self._lane_runs(seq[::-1])
            # 출발·도착 잇기를 붙인다. 칸 안 출발·도착은 칸 중심을 그 점으로 바꾼다 (줄 당기기 전에, 옛 계획과 같다)
            if s_kind == "grid" and not s_link:
                runs[0][1][0] = tuple(sp)
            else:
                runs.insert(0, ("fixed", [tuple(p) for p in s_pts[:-1]]))
            if g_kind == "grid" and not g_link:
                runs[-1][1][-1] = tuple(gp)
            else:
                runs.append(("fixed", [tuple(p) for p in g_pts[1:]]))
            verts = []
            for kind, pts in runs:
                verts += self.string_pull(pts, go, use_pen=penalty > 0) if kind == "grid" and len(pts) > 1 else pts
            verts = drop_close(verts)
            if s_kind == "grid" and s_link and len(verts) >= 3 and self.link_ok(verts[0], verts[2], go):
                del verts[1]
            if g_kind == "grid" and g_link and len(verts) >= 3 and self.link_ok(verts[-1], verts[-3], go):
                del verts[-2]
            # 차로 검사에서 뺄 도로 위 출발·도착 잇기 직선 (차로 가운데에서 떨어진 출발·도착이 비스듬히 들어온다)
            skip = (arc_len(s_pts[:2]) + 0.05 if s_kind != "grid" else 0.0, arc_len(g_pts[-2:]) + 0.05 if g_kind != "grid" else 0.0)
            kinds = (s_kind, g_kind)
        r = self._smooth(out, verts, s_link, g_link, go, radius, fillet_on, t0)
        if r["ok"]:
            pts = r["arr"][:, :2] if fillet_on else densify(verts, 0.1)
            r.update(crossings=L.crossings(pts), road_m=round(L.road_length(pts), 3), start_kind=kinds[0], goal_kind=kinds[1],
                     cost_m=round(best[0], 3))
            if fillet_on:
                r["lane_check"] = L.lane_check(r["arr"][:, :3], skip=skip)
            r["plan_s"] = round(time.perf_counter() - t0, 3)
        return r

    def _lane_runs(self, seq):
        """노드 열 → [(kind, [점])]. 격자 칸 줄은 'grid' (줄 당기기), 차로 마디·큰 간선 꼭짓점은 'fixed'. 이웃 줄은 점을 나누지 않는다."""
        runs = [("grid" if seq[0] < self.N0 else "fixed", [self.node_xy(seq[0])])]

        def add(kind, pts):
            pts = [tuple(map(float, p)) for p in pts]
            if not pts:
                return
            if runs[-1][0] == kind:
                runs[-1][1].extend(pts)
            else:
                runs.append((kind, pts))
        for u, v in zip(seq[:-1], seq[1:]):
            m = self.macro.get((u, v))
            if m is None:  # 격자 이웃 또는 차로 사슬
                add("grid" if v < self.N0 else "fixed", [self.node_xy(v)])
            elif v < self.N0:  # 차로 → 광장 (분기·가로지름): 광장 칸 중심부터 새 격자 줄
                add("fixed", m[0][1:-1])
                add("grid", m[0][-1:])
            else:  # 광장 → 차로 (합류·가로지름), 유턴: 첫 꼭짓점은 앞 줄의 끝이다
                add("fixed", m[0][1:])
        return runs


def drop_close(verts, eps=1e-6, collinear_rad=1e-3):
    """같은 점과 일직선 가운데 꼭짓점을 뺀다."""
    v = [verts[0]]
    for p in verts[1:]:
        if math.hypot(p[0] - v[-1][0], p[1] - v[-1][1]) > eps:
            v.append(p)
    k = 1
    while k < len(v) - 1:
        a = math.atan2(v[k][1] - v[k - 1][1], v[k][0] - v[k - 1][0])
        b = math.atan2(v[k + 1][1] - v[k][1], v[k + 1][0] - v[k][0])
        if abs(wrap(b - a)) < collinear_rad:
            del v[k]
        else:
            k += 1
    return v


def turn(v, k):
    a = math.atan2(v[k][1] - v[k - 1][1], v[k][0] - v[k - 1][0])
    b = math.atan2(v[k + 1][1] - v[k][1], v[k + 1][0] - v[k][0])
    return wrap(b - a)


def line_meet(p1, p2, p3, p4):
    """직선 p1p2 와 p3p4 의 교점 (나란하면 None)."""
    d1 = (p2[0] - p1[0], p2[1] - p1[1])
    d2 = (p4[0] - p3[0], p4[1] - p3[1])
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) < 1e-9:
        return None
    t = ((p3[0] - p1[0]) * d2[1] - (p3[1] - p1[1]) * d2[0]) / den
    return (p1[0] + t * d1[0], p1[1] + t * d1[1])


def fillet(verts, radius, r_min, lead0, lead1, max_iter=200):
    """꼭짓점 경로에 원호 반지름을 정한다. 반환 {verts, radii (꼭짓점마다, 끝은 0), merged, error}."""
    v = drop_close(list(verts))
    merged = 0
    for _ in range(max_iter):
        n = len(v)
        if n <= 2:
            return {"verts": v, "radii": [0.0] * n, "merged": merged, "error": ""}
        th = [0.0] + [abs(turn(v, k)) for k in range(1, n - 1)] + [0.0]
        if max(th) > math.radians(179.0):
            return {"verts": v, "radii": [0.0] * n, "merged": merged, "error": "거의 되돌아가는 꼭짓점"}
        radii = [0.0] + [radius] * (n - 2) + [0.0]
        tan_h = [math.tan(t / 2.0) for t in th]
        changed = False
        for _ in range(4 * n):  # 직선마다 두 원호가 들어가게 반지름을 줄인다
            fixed = True
            for j in range(n - 1):
                L = math.hypot(v[j + 1][0] - v[j][0], v[j + 1][1] - v[j][1])
                avail = L - (lead0 if j == 0 else 0.0) - (lead1 if j == n - 2 else 0.0)
                need = radii[j] * tan_h[j] + radii[j + 1] * tan_h[j + 1]
                if need <= avail + 1e-9:
                    continue
                fixed = False
                den = tan_h[j] + tan_h[j + 1]
                r_fit = avail / den if den > 0 and avail > 0 else 0.0
                if r_fit >= r_min:
                    for k in (j, j + 1):
                        if 0 < k < n - 1:
                            radii[k] = min(radii[k], r_fit)
                    continue
                # 반지름을 더 줄일 수 없다. 같은 쪽으로 꺾는 가운데 두 꼭짓점이면 앞뒤 직선의 교점 하나로 합친다
                if 0 < j and j + 1 < n - 1 and turn(v, j) * turn(v, j + 1) > 0 and th[j] + th[j + 1] < math.radians(175.0):
                    q = line_meet(v[j - 1], v[j], v[j + 1], v[j + 2])
                    if q is not None:
                        v = drop_close(v[:j] + [q] + v[j + 2:])
                        merged += 1
                        changed = True
                        break
                return {"verts": v, "radii": radii, "merged": merged,
                        "error": f"원호 (반지름 ≥ {r_min} m) 가 꼭짓점 {j}–{j + 1} 사이 {L:.2f} m 직선에 들어가지 않는다"}
            if changed or fixed:
                break
        if not changed:
            return {"verts": v, "radii": radii, "merged": merged, "error": ""}
    return {"verts": v, "radii": [0.0] * len(v), "merged": merged, "error": "꼭짓점 합치기가 끝나지 않았다"}


def corner_geom(v, k, r):
    """꼭짓점 k 의 원호: (접점1, 접점2, 중심, 시작 각, 부호 있는 회전각)."""
    a = math.atan2(v[k][1] - v[k - 1][1], v[k][0] - v[k - 1][0])
    d = turn(v, k)
    t = r * math.tan(abs(d) / 2.0)
    p1 = (v[k][0] - t * math.cos(a), v[k][1] - t * math.sin(a))
    b = a + d
    p2 = (v[k][0] + t * math.cos(b), v[k][1] + t * math.sin(b))
    sgn = 1.0 if d > 0 else -1.0
    c = (p1[0] - sgn * r * math.sin(a), p1[1] + sgn * r * math.cos(a))
    return p1, p2, c, a - sgn * math.pi / 2.0, d


def sample_path(v, radii, step=STEP_M):
    """꼭짓점 + 원호 반지름 → 점 (x, y, yaw) 를 step 마다 (끝점 포함, 원호 위 점 포함)."""
    pieces = []  # ("line", p, q) 또는 ("arc", c, r, a0, d)
    cur = v[0]
    for k in range(1, len(v) - 1):
        if radii[k] > 0:
            p1, p2, c, a0, d = corner_geom(v, k, radii[k])
            pieces.append(("line", cur, p1))
            pieces.append(("arc", c, radii[k], a0, d))
            cur = p2
        else:
            pieces.append(("line", cur, v[k]))
            cur = v[k]
    pieces.append(("line", cur, v[-1]))
    lens = [math.hypot(p[2][0] - p[1][0], p[2][1] - p[1][1]) if p[0] == "line" else abs(p[2] * p[4]) for p in pieces]
    total = sum(lens)
    n = max(1, int(math.ceil(total / step)))
    ss = np.linspace(0.0, total, n + 1)
    out, base, pi = [], 0.0, 0
    for s in ss:
        while pi < len(pieces) - 1 and s > base + lens[pi] + 1e-12:
            base += lens[pi]
            pi += 1
        p, u = pieces[pi], (s - base)
        if p[0] == "line":
            L = lens[pi]
            h = math.atan2(p[2][1] - p[1][1], p[2][0] - p[1][0]) if L > 1e-9 else (out[-1][2] if out else 0.0)
            f = 0.0 if L <= 1e-9 else min(max(u / L, 0.0), 1.0)
            out.append((p[1][0] + (p[2][0] - p[1][0]) * f, p[1][1] + (p[2][1] - p[1][1]) * f, h))
        else:
            _, c, r, a0, d = p
            sgn = 1.0 if d > 0 else -1.0
            ang = a0 + sgn * min(max(u / r, 0.0), abs(d))
            out.append((c[0] + r * math.cos(ang), c[1] + r * math.sin(ang), wrap(ang + sgn * math.pi / 2.0)))
    return np.array(out)


def corner_of(v, radii, pts):
    """벽에 가까운 점들이 어느 원호 꼭짓점에 속하는지 (원호 중심에서 반지름 + 0.05 안) 꼭짓점 번호 목록."""
    hit = set()
    for k in range(1, len(v) - 1):
        if radii[k] <= 0:
            continue
        _, _, c, _, _ = corner_geom(v, k, radii[k])
        d = np.hypot(pts[:, 0] - c[0], pts[:, 1] - c[1])
        if (np.abs(d - radii[k]) < 0.05).any():
            hit.add(k)
    return sorted(hit)


def shortest_2d(om, s, g):
    """비교 기준 2D 최단: 같은 격자·여유 (GO_M) 에서 벌점·원호 없는 any-angle 꼭짓점 경로 길이 [m] (없으면 None)."""
    r = om.plan(s, g, go=GO_M, penalty=0.0, fillet_on=False)
    return r["length_m"] if r["ok"] else None


def max_curvature(arr):
    """점열 (x, y, ...) 의 세 점 Menger 곡률 최댓값 (원호 반지름 확인용)."""
    p = np.asarray(arr)[:, :2]
    if len(p) < 3:
        return 0.0
    a, b, c = p[:-2], p[1:-1], p[2:]
    cross = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    d = np.hypot(*(b - a).T) * np.hypot(*(c - b).T) * np.hypot(*(c - a).T)
    k = np.where(d > 1e-12, 2.0 * np.abs(cross) / np.maximum(d, 1e-12), 0.0)
    return float(k.max())

