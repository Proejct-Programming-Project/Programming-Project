# '가서 집기' 시나리오의 배치 기하. 학습 환경 좌표 ↔ 병원 world 변환, 차체 모서리와 탁자 틈, 학습 분포 판정, 큐브 배치, 경로·탁자 교차 (numpy 만)
import math

import numpy as np

BASE_FRONT, BASE_HALF_WIDTH = 0.48, 0.3965  # [m] Ridgeback 외형 (base_link 기준, franka_mm_lab mdp.py 와 같음)
LINK0_OFFSET = (0.30, 0.0, 0.28)  # [m] base_link → panda_link0
TRAIN_TABLE_CENTER = (1.03, 0.0)  # [m] 학습 env 의 탁자 중심 (앞변 x 0.53, 깊이 1.0)
TRAIN_RANGES = {  # 학습 배치 분포 (franka_mm_lab env_cfg EventCfg)
    "heading_deg": 30.0, "gap": (0.03, 0.10), "lateral": 0.10, "radius": (0.38, 0.60), "bearing_deg": 55.0, "yaw_deg": 45.0}


def wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class Table:
    """탁자 (world 중심 cx·cy, yaw = 탁자 안쪽 방향, 깊이·폭·높이). yaw 방향으로 깊이, 로봇은 −yaw 쪽 앞변 앞에 선다."""

    def __init__(self, center, yaw_deg, depth=1.0, width=1.6, height=0.72):
        self.c = np.asarray(center, dtype=float)
        self.yaw = math.radians(yaw_deg)
        self.depth, self.width, self.height = depth, width, height
        self.R = np.array([[math.cos(self.yaw), -math.sin(self.yaw)], [math.sin(self.yaw), math.cos(self.yaw)]])

    def to_local(self, p):
        """world xy → 탁자 좌표 (원점 탁자 중심, +x 탁자 안쪽, 앞변 x = −depth/2)."""
        return self.R.T @ (np.asarray(p, dtype=float)[:2] - self.c)

    def to_world(self, q):
        return self.c + self.R @ np.asarray(q, dtype=float)[:2]

    def from_train_env(self, x, y, yaw):
        """학습 env 좌표 (탁자 중심 (1.03, 0), 탁자 안쪽 +x) 의 자세 → world 자세."""
        p = self.to_world(np.array([x, y]) - TRAIN_TABLE_CENTER)
        return float(p[0]), float(p[1]), wrap(yaw + self.yaw)

    def corners(self, margin=0.0):
        d, w = self.depth / 2 + margin, self.width / 2 + margin
        return np.array([self.to_world(q) for q in ((-d, -w), (d, -w), (d, w), (-d, w))])


def base_corners(x, y, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    pts = np.array([(BASE_FRONT, BASE_HALF_WIDTH), (BASE_FRONT, -BASE_HALF_WIDTH), (-BASE_FRONT, -BASE_HALF_WIDTH),
                    (-BASE_FRONT, BASE_HALF_WIDTH)])
    return np.array([[x + c * px - s * py, y + s * px + c * py] for px, py in pts])


def stop_relation(table: Table, x, y, yaw):
    """정차 자세와 탁자의 관계. heading (탁자 법선 기준), gap (앞변과 가장 앞 모서리 사이, 학습 정의), lateral (앞변 방향 위치)."""
    heading = wrap(yaw - table.yaw)
    local = np.array([table.to_local(p) for p in base_corners(x, y, yaw)])
    gap = -table.depth / 2 - local[:, 0].max()
    lateral = float(table.to_local((x, y))[1])
    return {"heading": heading, "gap": float(gap), "lateral": lateral}


def link0_xy(x, y, yaw):
    return np.array([x + math.cos(yaw) * LINK0_OFFSET[0], y + math.sin(yaw) * LINK0_OFFSET[0]])


def cube_relation(x, y, yaw, cube_xy):
    """panda_link0 기준 큐브 수평 반경과 방위 (차체 방향 기준)."""
    d = np.asarray(cube_xy, dtype=float)[:2] - link0_xy(x, y, yaw)
    return float(np.hypot(*d)), wrap(math.atan2(d[1], d[0]) - yaw)


def in_train_distribution(table: Table, base, cube_xy, ranges=TRAIN_RANGES):
    """정차·큐브 배치가 학습 분포 안인지와 항목별 값."""
    rel = stop_relation(table, *base)
    r, b = cube_relation(*base, cube_xy)
    checks = {
        "heading": abs(math.degrees(rel["heading"])) <= ranges["heading_deg"],
        "gap": ranges["gap"][0] <= rel["gap"] <= ranges["gap"][1],
        "lateral": abs(rel["lateral"]) <= ranges["lateral"],
        "radius": ranges["radius"][0] <= r <= ranges["radius"][1],
        "bearing": abs(math.degrees(b)) <= ranges["bearing_deg"],
    }
    return all(checks.values()), {**rel, "radius": r, "bearing": b, "checks": checks}


def stop_pose_for(table: Table, gap, lateral=0.0, heading_deg=0.0):
    """탁자 앞 정차 자세 (world x, y, yaw). gap 은 학습 정의 (앞변과 가장 앞 모서리)."""
    h = math.radians(heading_deg)
    corner = BASE_FRONT * math.cos(abs(h)) + BASE_HALF_WIDTH * math.sin(abs(h))
    p = table.to_world((-table.depth / 2 - gap - corner, lateral))
    return float(p[0]), float(p[1]), wrap(table.yaw + h)


def sample_cube(rng: np.random.Generator, table: Table, base, radius=(0.45, 0.55), bearing_deg=15.0, yaw_deg=45.0, edge_margin=0.05):
    """정차 자세의 panda_link0 기준 반경·방위로 큐브 xy·yaw 를 뽑는다 (탁자 안쪽 edge_margin 을 지킬 때까지 다시 뽑음)."""
    for _ in range(100):
        r, b = rng.uniform(*radius), math.radians(rng.uniform(-bearing_deg, bearing_deg))
        xy = link0_xy(*base) + r * np.array([math.cos(base[2] + b), math.sin(base[2] + b)])
        q = table.to_local(xy)
        if abs(q[0]) <= table.depth / 2 - edge_margin and abs(q[1]) <= table.width / 2 - edge_margin:
            return xy, math.radians(rng.uniform(-yaw_deg, yaw_deg))
    raise ValueError("탁자 안에 큐브 자리를 못 찾았다")


def path_hits_table(table: Table, poses, margin=0.0):
    """경로 자세들 (N, 3) 에서 차체 외형이 탁자 (margin 만큼 키운) 와 겹치는 첫 인덱스, 없으면 None.

    외형은 꼭짓점·변 위 점, 탁자는 탁자 좌표의 축 정렬 사각형이라 점 포함 검사로 충분하다 (외형 0.96 × 0.79 m 가 탁자보다 작다).
    """
    d, w = table.depth / 2 + margin, table.width / 2 + margin
    t = np.linspace(0.0, 1.0, 9)
    for i, (x, y, yaw) in enumerate(np.asarray(poses, dtype=float)):
        c = base_corners(x, y, yaw)
        pts = np.vstack([c[k] + t[:, None] * (c[(k + 1) % 4] - c[k]) for k in range(4)])
        loc = (pts - table.c) @ table.R
        if np.any((np.abs(loc[:, 0]) <= d) & (np.abs(loc[:, 1]) <= w)):
            return i
    return None


def _table_local3(table: Table, pts):
    p = np.asarray(pts, dtype=float).reshape(-1, 3)
    return np.column_stack([(p[:, :2] - table.c) @ table.R, p[:, 2]])


def points_table_distance(table: Table, pts) -> float:
    """점들 (N, 3, world) 과 탁자 상자 (바닥 z 0 ~ 높이) 사이 최소 거리 [m]. 안에 들어간 점이 있으면 음수 (가장 깊은 침투)."""
    loc = _table_local3(table, pts)
    ex = np.column_stack([np.abs(loc[:, 0]) - table.depth / 2, np.abs(loc[:, 1]) - table.width / 2,
                          np.maximum(loc[:, 2] - table.height, -loc[:, 2])])  # 축별 상자 밖 거리 (안이면 음수)
    outside = np.linalg.norm(np.maximum(ex, 0.0), axis=1)
    return float(np.where(outside > 0, outside, ex.max(axis=1)).min())


def aabb_table_distance(table: Table, pts) -> float:
    """점들 (한 링크 메시) 을 탁자 좌표로 옮긴 축 정렬 상자와 탁자 상자 사이 거리 [m]. 겹치면 음수 (가장 얕은 겹침 깊이)."""
    loc = _table_local3(table, pts)
    lo, hi = loc.min(axis=0), loc.max(axis=0)
    blo = np.array([-table.depth / 2, -table.width / 2, 0.0])
    bhi = np.array([table.depth / 2, table.width / 2, table.height])
    gap = np.maximum(lo - bhi, blo - hi)  # 축별 틈 (겹치면 음수)
    if np.all(gap < 0):
        return float(gap.max())
    return float(np.linalg.norm(np.maximum(gap, 0.0)))


def _seg_dist(p, a, b):
    ab = b - a
    t = np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0.0, 1.0)
    return float(np.linalg.norm(p - (a + t * ab)))


def footprint_table_distance(table: Table, x, y, yaw) -> float:
    """차체 외형 (0.96 × 0.793 m 직사각형) 과 탁자 윗면 직사각형 사이 2D 거리 [m]. 겹치면 음수 (분리축 최소 겹침).

    차체 (높이 0.28, 접은 팔은 외형 안) 는 탁자 (바닥부터 윗면까지 통짜) 보다 낮아 평면 거리로 충분하다.
    """
    A, B = base_corners(x, y, yaw), table.corners()
    overlap = np.inf
    for poly in (A, B):
        for k in range(4):
            e = poly[(k + 1) % 4] - poly[k]
            n = np.array([-e[1], e[0]]) / np.linalg.norm(e)
            pa, pb = A @ n, B @ n
            o = min(pa.max(), pb.max()) - max(pa.min(), pb.min())
            if o <= 0:
                overlap = None
                break
            overlap = min(overlap, o)
        if overlap is None:
            break
    if overlap is not None:
        return -float(overlap)
    return min(min(_seg_dist(p, Q[k], Q[(k + 1) % 4]) for k in range(4)) for P, Q in ((A, B), (B, A)) for p in P)
