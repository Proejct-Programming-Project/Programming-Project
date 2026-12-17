# 목적지 지점끼리 잇는 규칙 (후보 링크·도착 yaw·경로 고르기) 을 모은 ROS 없는 모듈 (make_freespace_map 과 goal_web 이 같이 쓴다)
"""목적지 지점 그래프.

지점은 이름과 지도 좌표 (x, y) 만 갖는다. 두 지점 사이 구간 (링크) 은 Autoware freespace A* 창 (차량 중심 costmap, 축마다
length/2 − res) 안에서 계획되어야 하므로, '축 거리 + 외형 반경' 이 창에서 spare 이상 남는 순서쌍만 후보로 둔다
(make_freespace_map.check_window 와 같은 식). 생성기가 후보를 A* 로 검사해 통과한 것만 drive_goals.yaml 의 place_links 로 남는다.

도착 yaw 는 들어오는 방위각을 그 지점의 도착 방향 후보 (headings, 기본 동서남북 0·90·180·−90°) 가운데 가장 가까운 값에
맞춘다. 이 지도의 차도·홀은 축에 나란해 11구간 시험 경로의 yaw 가 이 규칙으로 그대로 나온다. 차도 위 지점은 차도 방향 둘만
후보로 둔다 (순환로 모서리를 비스듬히 건너는 링크가 동서남북 맞춤으로 연석을 보고 서게 하면, 전진만 하는 A* 가 거기서 못 나온다).
한 지점에서 출발할 때의 yaw 는 그 지점으로 들어오는 링크들의 도착 yaw 가운데 하나 (출발점이면 spawn yaw 도) 이고,
생성기는 그 후보마다 링크를 검사한다.
"""
import heapq
import math

CARDINALS = (0.0, 90.0, 180.0, -90.0)


def wrap_deg(a):
    """[-180, 180) 로 접는다."""
    return (a + 180.0) % 360.0 - 180.0


def snap_yaw(bearing, allowed=CARDINALS):
    """방위각 [deg] 을 allowed (기본 동서남북) 가운데 가장 가까운 값으로 맞춘다 (거리가 같으면 allowed 의 앞 값)."""
    return float(min(allowed, key=lambda c: abs(wrap_deg(bearing - c))))


def arrival_yaw(a, b, allowed=CARDINALS):
    """지점 a 에서 b 로 갈 때 b 에서의 도착 yaw [deg] 를 돌려준다 (allowed 는 b 의 도착 방향 후보)."""
    return snap_yaw(math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])), allowed)


def approach_yaw(goal_yaw, end_yaw, allowed=CARDINALS, max_turn=15.0):
    """계획 끝 접선 end_yaw [deg] 로 들어와 goal_yaw 로 서려면 끝에서 제자리로 돌 각이 max_turn 을 넘을 때 대신 쓸 도착 yaw [deg].

    allowed (지점 도착 방향 후보) 가운데 접선에서 max_turn 안인 값이 있으면 그 값, 없으면 접선 (0.1° 반올림) 이다.
    안 바꿔도 되면 (끝 회전이 max_turn 안이거나 접선을 모르면) None.
    """
    if end_yaw is None or abs(wrap_deg(goal_yaw - end_yaw)) <= max_turn:
        return None
    c = snap_yaw(end_yaw, allowed)
    return c if abs(wrap_deg(c - end_yaw)) <= max_turn else round(wrap_deg(end_yaw), 1)


def axis_dist(a, b):
    return max(abs(b[0] - a[0]), abs(b[1] - a[1]))


def axis_limit(length, res, extent, spare):
    """한 구간 축 거리의 상한 [m]. check_window 의 '창 − (축 거리 + 외형) ≥ spare' 를 축 거리로 푼 값이다."""
    return length / 2.0 - res - extent - spare


def candidate_links(xy, limit):
    """축 거리가 limit 이하인 순서쌍 (i, j) 목록 (i ≠ j, 양방향 모두)."""
    n = len(xy)
    return [(i, j) for i in range(n) for j in range(n) if i != j and axis_dist(xy[i], xy[j]) <= limit + 1e-9]


def allowed_links(cand, names, pairs):
    """후보 링크 가운데 허용 쌍 (이름 [a, b], 양방향) 만 남긴다.

    방이 많으면 벽 너머 쌍까지 후보가 되어 A* 검사가 길어지므로, spec 의 place_link_pairs 로 이을 쌍을 정한다.
    허용 쌍의 지점 이름이 없거나 그 쌍이 축 거리 창 밖 (후보가 아님) 이면 ValueError.
    """
    idx = {n: i for i, n in enumerate(names)}
    want = set()
    for a, b in pairs:
        if a not in idx or b not in idx:
            raise ValueError(f"place_link_pairs 에 없는 지점: {a}, {b}")
        want |= {(idx[a], idx[b]), (idx[b], idx[a])}
    missing = sorted(want - set(cand))
    if missing:
        raise ValueError(f"place_link_pairs 가 축 거리 창 밖: {sorted({tuple(sorted((names[a], names[b]))) for a, b in missing})}")
    return [link for link in cand if link in want]


def start_yaws(xy, links, spawn=None, headings=None):
    """지점마다 출발 yaw 후보 [deg] 를 정렬해 돌려준다.

    들어오는 링크의 도착 yaw 전부이고, spawn = (지점, yaw) 이면 그 yaw 도 넣는다. headings 는 지점마다 도착 방향 후보 (None 이면 동서남북).
    """
    hd = headings or [CARDINALS] * len(xy)
    out = {i: set() for i in range(len(xy))}
    for a, b in links:
        out[b].add(arrival_yaw(xy[a], xy[b], hd[b]))
    if spawn is not None:
        out[spawn[0]].add(float(spawn[1]))
    return {i: sorted(v) for i, v in out.items()}


def strongly_connected(n, links):
    """방향 있는 링크만으로 n 개 지점이 모두 서로 오갈 수 있는가."""
    if n == 0:
        return True
    fwd, bwd = {i: [] for i in range(n)}, {i: [] for i in range(n)}
    for a, b in links:
        fwd[a].append(b)
        bwd[b].append(a)

    def reaches_all(adj):
        seen, stack = {0}, [0]
        while stack:
            for k in adj[stack.pop()]:
                if k not in seen:
                    seen.add(k)
                    stack.append(k)
        return len(seen) == n

    return reaches_all(fwd) and reaches_all(bwd)


def plan_route(weights, starts, dst):
    """Dijkstra 로 가장 싼 경로를 찾는다.

    weights {(i, j): 비용}, starts {지점: 처음 비용} (여러 출발). (비용, [지점, ...]) 또는 None 을 돌려준다.
    경로의 첫 지점은 starts 가운데 하나다.
    """
    adj = {}
    for (a, b), w in weights.items():
        adj.setdefault(a, []).append((b, float(w)))
    dist = {i: float(c) for i, c in starts.items()}
    prev, done = {}, set()
    heap = [(c, i) for i, c in dist.items()]
    heapq.heapify(heap)
    while heap:
        c, i = heapq.heappop(heap)
        if i in done or c > dist[i]:
            continue
        done.add(i)
        if i == dst:
            path = [i]
            while path[-1] in prev:
                path.append(prev[path[-1]])
            return c, path[::-1]
        for j, w in adj.get(i, ()):
            if c + w < dist.get(j, math.inf):
                dist[j], prev[j] = c + w, i
                heapq.heappush(heap, (c + w, j))
    return None


def at_place(xy, p, radius):
    """점 p 에서 radius 안의 가장 가까운 지점 번호를 돌려준다 (없으면 None)."""
    best = min(range(len(xy)), key=lambda i: math.hypot(xy[i][0] - p[0], xy[i][1] - p[1]), default=None)
    if best is None or math.hypot(xy[best][0] - p[0], xy[best][1] - p[1]) > radius:
        return None
    return best


def virtual_starts(xy, p, limit):
    """지점 밖 로봇 p 의 첫 구간 후보 {지점: 직선 거리} (축 거리가 limit 이하인 지점)."""
    return {i: math.hypot(q[0] - p[0], q[1] - p[1]) for i, q in enumerate(xy) if axis_dist(p, q) <= limit + 1e-9}


def legs_for(xy, path, start_xy=None, headings=None):
    """경로 지점들을 구간 목표 [(지점, x, y, yaw deg)] 로 바꾼다.

    start_xy 가 없으면 로봇이 path[0] 지점에 있어 path[1] 부터 가고, 있으면 (로봇이 지점 밖) 첫 구간이 start_xy → path[0] 이다.
    headings 는 지점마다 도착 방향 후보 (None 이면 동서남북) 다.
    """
    hd = headings or [CARDINALS] * len(xy)
    out, prev = [], start_xy
    for i in path:
        if prev is not None:
            out.append((i, xy[i][0], xy[i][1], arrival_yaw(prev, xy[i], hd[i])))
        prev = xy[i]
    return out
