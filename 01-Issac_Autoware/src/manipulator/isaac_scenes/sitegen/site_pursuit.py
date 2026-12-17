# 경로 점열을 몸체 명령 (vx, vy=0, wz) 으로 따라가는 순수 추종 (pure pursuit) 과 운동학 모의 (Kit 없음, site_drive·시험이 같이 쓴다)
"""경로는 N×2 점열 (부지 좌표 m) 이다. 누적 길이 s 로 위치를 센다.

- 가장 가까운 점은 직전 s 의 [-back, +ahead] 창에서만 찾는다. 고리처럼 경로가 스스로 가까워지는 곳에서 엉뚱한 s 로 뛰지 않게 한다.
- 목표점은 s + Ld 에 있는 경로 점이다. 몸체 좌표로 (x_b, y_b) 이면 곡률 2·y_b/(x_b²+y_b²), wz = v·곡률 (`--max-yaw-rate` 로 자름).
- 속도는 ramp_up 동안 0 → v_max 로 올리고, 끝에서는 감속도 v_max/ramp_down 로 멈춘다 (v = sqrt(2·a·남은 거리)).
"""
import math

import numpy as np


class Path:
    """점열 경로. s 는 누적 길이 [m]."""

    def __init__(self, xy):
        xy = np.asarray(xy, float)
        if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 2:
            raise ValueError("경로는 N×2 (N ≥ 2) 점열이어야 한다")
        d = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        keep = np.concatenate([[True], d > 1e-9])  # 겹친 점 제거
        self.xy = xy[keep]
        d = np.linalg.norm(np.diff(self.xy, axis=0), axis=1)
        self.s = np.concatenate([[0.0], np.cumsum(d)])
        self.length = float(self.s[-1])

    def _index(self, s):
        return min(max(int(np.searchsorted(self.s, s, side="right") - 1), 0), len(self.s) - 2)

    def at(self, s):
        """s 에서의 점 (x, y)."""
        s = min(max(float(s), 0.0), self.length)
        i = self._index(s)
        t = (s - self.s[i]) / max(self.s[i + 1] - self.s[i], 1e-12)
        return self.xy[i] + t * (self.xy[i + 1] - self.xy[i])

    def heading(self, s):
        """s 에서의 진행 방향 [rad]."""
        i = self._index(min(max(float(s), 0.0), self.length))
        d = self.xy[i + 1] - self.xy[i]
        return math.atan2(d[1], d[0])

    def project(self, p, s_prev, back=1.0, ahead=3.0):
        """점 p 를 s_prev 근처 창에 투영한다. (s, 부호 있는 횡오차 [m], 왼쪽 +)."""
        p = np.asarray(p, float)
        lo = max(int(np.searchsorted(self.s, s_prev - back)) - 1, 0)
        hi = min(int(np.searchsorted(self.s, s_prev + ahead)) + 1, len(self.s) - 1)
        a, b = self.xy[lo:hi], self.xy[lo + 1:hi + 1]
        ab = b - a
        L2 = np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-24)
        t = np.clip(np.einsum("ij,ij->i", p - a, ab) / L2, 0.0, 1.0)
        q = a + t[:, None] * ab
        d = np.linalg.norm(p - q, axis=1)
        k = int(np.argmin(d))
        cross = ab[k, 0] * (p[1] - q[k, 1]) - ab[k, 1] * (p[0] - q[k, 0])
        return float(self.s[lo + k] + t[k] * math.sqrt(L2[k])), float(math.copysign(d[k], cross) if d[k] > 0 else 0.0)


class Pursuit:
    """순수 추종 제어기. command(x, y, θ) 를 dt 마다 부른다."""

    def __init__(self, path, v_max=0.6, lookahead=2.0, wz_max=0.8, ramp_up=2.0, ramp_down=1.0, dt=1.0 / 60.0,
                 stop_tol=0.02):
        self.path, self.v_max, self.ld, self.wz_max = path, v_max, lookahead, wz_max
        self.ramp_up, self.decel, self.dt, self.stop_tol = ramp_up, v_max / ramp_down, dt, stop_tol
        self.s, self.t, self.e, self.done = 0.0, 0.0, 0.0, False

    def command(self, x, y, th):
        """(vx, vy, wz) 몸체 명령. 끝점에 닿으면 done = True 와 0 명령."""
        s, e = self.path.project((x, y), self.s)
        self.s, self.e = max(self.s, s), e  # 진행은 뒤로 가지 않는다
        rem = self.path.length - self.s
        self.t += self.dt
        if self.done or rem <= self.stop_tol:
            self.done = True
            return 0.0, 0.0, 0.0
        v = min(self.v_max, self.v_max * self.t / self.ramp_up, math.sqrt(2.0 * self.decel * rem))
        tx, ty = self.path.at(self.s + self.ld)
        dx, dy = tx - x, ty - y
        xb = math.cos(th) * dx + math.sin(th) * dy
        yb = -math.sin(th) * dx + math.cos(th) * dy
        dist2 = max(xb * xb + yb * yb, 1e-6)
        wz = max(-self.wz_max, min(self.wz_max, v * 2.0 * yb / dist2))
        return v, 0.0, wz


def simulate(path, start, dt=1.0 / 60.0, delay_steps=1, follow=0.996, t_max=None, **kw):
    """운동학 모의. 명령은 delay_steps 늦게, 위치는 명령의 follow 배만 움직인다 (가상 관절 추종률).

    반환은 dict (t, x, y, th, s, e, vx, wz 배열과 done).
    """
    pur = Pursuit(path, dt=dt, **kw)
    x, y, th = start
    queue = [(0.0, 0.0, 0.0)] * delay_steps
    t_max = t_max or (path.length / max(pur.v_max, 1e-3) * 2.0 + 30.0)
    out = {k: [] for k in ("t", "x", "y", "th", "s", "e", "vx", "wz")}
    t = 0.0
    while t < t_max:
        cmd = pur.command(x, y, th)
        queue.append(cmd)
        vx, vy, wz = queue.pop(0)
        x += follow * (vx * math.cos(th) - vy * math.sin(th)) * dt
        y += follow * (vx * math.sin(th) + vy * math.cos(th)) * dt
        th += follow * wz * dt
        t += dt
        for k, v in zip(out, (t, x, y, th, pur.s, pur.e, cmd[0], cmd[2])):
            out[k].append(v)
        if pur.done and all(abs(c) < 1e-12 for q in queue for c in q):
            break
    res = {k: np.asarray(v) for k, v in out.items()}
    res["done"] = pur.done
    return res
