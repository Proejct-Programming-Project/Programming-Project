# Autoware freespace 부분 궤적을 Nav2 FollowPath 경로로 바꾸는 순수 계산 (판 식별, 원호 보간, 로봇 뒤 자르기, 끝 근처 판단)
"""nav2_path_bridge 가 쓴다. ROS 메시지를 가져오지 않는다 (자세는 (x, y, yaw rad) 튜플)."""
import math

STEP_M = 0.05  # 원호 보간 간격
KEEP_BEHIND_M = 0.05  # 로봇 투영점보다 이만큼 넘게 뒤인 점은 뺀다 (Rotation Shim 은 경로 첫 점에서 0.5 m 앞 점의 방위를 봐서,
#                      뒤를 많이 남기면 표본점이 로봇 바로 앞에 와 작은 횡 오차에도 제자리 회전을 한다)
HEADING_GATE = math.radians(45.0)  # 가장 가까운 점은 헤딩이 로봇과 이 안인 점에서 먼저 찾는다 (스스로 엇갈리는 경로)
HEADING_SLACK_M = 0.5  # 헤딩 우선은 최근접 거리 + 이 안의 점에서만 본다 (제자리 회전 출발 경로의 먼 같은 헤딩 구간을 고르지 않게).
#                       로봇이 자기 가지에서 이보다 더 벗어나 있고 반대 헤딩 가지가 더 가까우면 그 가지를 고른다
#                       (B5 경로는 가지 사이가 2.76 m 넘어 course-out 1.0 m 전에는 생기지 않는다, 리뷰 2026-10-24)
MOVING_V = 0.01


def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def plan_key(points):
    """궤적 판 식별값: 점 (x, y) 를 mm 로 반올림한 튜플의 hash. freespace_planner 는 같은 판을 10 Hz 로 다시 낸다."""
    return hash(tuple((round(p[0], 3), round(p[1], 3)) for p in points))


def is_moving(velocities):
    """정지 궤적 (모두 0, 완료·course-out·재계획 대기) 이 아니면 참."""
    return any(abs(v) > MOVING_V for v in velocities)


def has_reverse(velocities):
    """후진 (음의 속도) 점이 있으면 참. 다리는 전진 경로만 넘긴다 (RPP allow_reversing false)."""
    return any(v < -MOVING_V for v in velocities)


def arc_points(a, b, step=STEP_M):
    """자세 a → b 사이를 a 헤딩에서 시작해 헤딩 변화 Δθ 만큼 도는 원호로 채운 점들 (a 는 빼고 b 는 넣는다).
    A* 점은 같은 조향의 원호 위에 있어 끝이 b 에 맞는다. 맞지 않는 만큼 (첫 점 shifted pose 등) 은 호 길이에 비례해 나눠 더한다."""
    (x0, y0, t0), (x1, y1, t1) = a, b
    c = math.hypot(x1 - x0, y1 - y0)
    if c < 1e-9:
        return [b]
    d = wrap(t1 - t0)
    if abs(d) < 1e-4:
        length, k = c, 0.0
    else:
        length = c * (d / 2.0) / math.sin(d / 2.0)
        k = d / length

    def at(s):
        if abs(k) < 1e-9:
            return x0 + s * math.cos(t0), y0 + s * math.sin(t0), t0
        return (x0 + (math.sin(t0 + k * s) - math.sin(t0)) / k, y0 - (math.cos(t0 + k * s) - math.cos(t0)) / k, t0 + k * s)

    ex, ey, _ = at(length)
    ex, ey = x1 - ex, y1 - ey
    n = max(1, int(math.ceil(length / step)))
    out = []
    for i in range(1, n + 1):
        s = length * i / n
        x, y, t = at(s)
        out.append((x + ex * s / length, y + ey * s / length, wrap(t)))
    out[-1] = (x1, y1, wrap(t1))
    return out


def densify(poses, step=STEP_M):
    if not poses:
        return []
    out = [(poses[0][0], poses[0][1], wrap(poses[0][2]))]
    for a, b in zip(poses[:-1], poses[1:]):
        out += arc_points(a, b, step)
    return out


def nearest_index(path, x, y, yaw=None):
    """가장 가까운 점. yaw 가 있으면 최근접 거리 + 0.5 m 안에서 헤딩이 그 45° 안인 점을 먼저 찾는다 (없으면 최근접점)."""
    d2 = [(p[0] - x) ** 2 + (p[1] - y) ** 2 for p in path]
    i0 = min(range(len(path)), key=d2.__getitem__)
    if yaw is None:
        return i0
    lim = (math.sqrt(d2[i0]) + HEADING_SLACK_M) ** 2
    near = [i for i in range(len(path)) if d2[i] <= lim and abs(wrap(path[i][2] - yaw)) <= HEADING_GATE]
    return min(near, key=d2.__getitem__) if near else i0


def crop_behind(path, x, y, keep=KEEP_BEHIND_M, yaw=None):
    """로봇 (x, y) 에 가장 가까운 점보다 keep 넘게 뒤인 점을 뺀다 (경로 호 길이 기준)."""
    if len(path) < 2:
        return list(path)
    i = nearest_index(path, x, y, yaw)
    walked, j = 0.0, i
    while j > 0:
        walked += math.hypot(path[j][0] - path[j - 1][0], path[j][1] - path[j - 1][1])
        if walked > keep + 1e-6:  # 0.05 m 간격 점의 부동소수 누적
            break
        j -= 1
    return path[j:]


def near_end(path, x, y, radius):
    return bool(path) and math.hypot(path[-1][0] - x, path[-1][1] - y) <= radius
