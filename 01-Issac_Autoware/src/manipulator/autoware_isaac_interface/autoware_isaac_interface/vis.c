// 측위 지도 점의 가시성 판정 (3D 점유 격자 위 Amanatides-Woo 광선 진행, 뒷면 제거, 자기 면 무시) C 도우미. make_loc_map 이 gcc 로 빌드해 ctypes 로 부른다
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

typedef struct {
  int nx, ny, nz;
  double ox, oy, oz, res;
  const uint8_t *occ;
  const int8_t *vn;  /* 칸마다 LiDAR 지도 점 바깥 법선 평균 ×100 (점 없으면 0) */
  double lmax;       /* 자기 면 무시를 허용하는 칸 중심까지 최대 거리 */
} grid_t;

static inline int occ_at(const grid_t *g, int ix, int iy, int iz) {
  if (ix < 0 || iy < 0 || iz < 0 || ix >= g->nx || iy >= g->ny || iz >= g->nz) return 0;
  return g->occ[((size_t)ix * g->ny + iy) * g->nz + iz];
}

/* s 에서 단위 방향 d 로 tmax 까지 진행한다. 진입 거리 t >= tmin 인 점유 칸 중 '무시 조건' 에 걸리지 않는 첫 칸의 진입 거리 (없으면 -1).
   mode 0: 무시 없음. mode 1: 칸 중심 c 가 목표 평면 (점 p, 바깥 법선 n) 에서 (c-p)·n <= tau 이면 무시 (자기 면과 그 뒤).
   mode 2: |(c-p)·n| <= tau 이면 무시 (양면). */
static double march(const grid_t *g, const double *s, const double *d, double tmin, double tmax, int mode,
                    const double *p, const double *n, double tau) {
  double q[3] = {(s[0] - g->ox) / g->res, (s[1] - g->oy) / g->res, (s[2] - g->oz) / g->res};
  int idx[3], step[3];
  double tnext[3], tdelta[3];
  for (int a = 0; a < 3; a++) {
    idx[a] = (int)floor(q[a]);
    if (d[a] > 1e-12) {
      step[a] = 1;
      tdelta[a] = g->res / d[a];
      tnext[a] = ((idx[a] + 1) - q[a]) * g->res / d[a];
    } else if (d[a] < -1e-12) {
      step[a] = -1;
      tdelta[a] = -g->res / d[a];
      tnext[a] = (q[a] - idx[a]) * g->res / (-d[a]);
    } else {
      step[a] = 0;
      tdelta[a] = INFINITY;
      tnext[a] = INFINITY;
    }
  }
  double t = 0.0;
  while (t <= tmax) {
    if (t >= tmin && occ_at(g, idx[0], idx[1], idx[2])) {
      int ignore = 0;
      if (mode) {
        double c0 = g->ox + (idx[0] + 0.5) * g->res - p[0];
        double c1 = g->oy + (idx[1] + 0.5) * g->res - p[1];
        double c2 = g->oz + (idx[2] + 0.5) * g->res - p[2];
        double h = c0 * n[0] + c1 * n[1] + c2 * n[2];
        int near = (c0 * c0 + c1 * c1 + c2 * c2) <= g->lmax * g->lmax;
        ignore = near && ((mode == 1) ? (h <= tau) : (fabs(h) <= tau));
        if (ignore && g->vn && mode == 1) {
          const int8_t *v = g->vn + 3 * (((size_t)idx[0] * g->ny + idx[1]) * g->nz + idx[2]);
          double vv = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) * 1e-4;
          double dn = (v[0] * n[0] + v[1] * n[1] + v[2] * n[2]) * 1e-2;
          if (vv >= 0.09 && ((mode == 1) ? (dn < 0.5) : (fabs(dn) < 0.5))) ignore = 0; /* 다른 면 (예: T 자 이음의 벽) 은 가린다 */
        }
      }
      if (!ignore) return t;
    }
    int a = (tnext[0] < tnext[1]) ? ((tnext[0] < tnext[2]) ? 0 : 2) : ((tnext[1] < tnext[2]) ? 1 : 2);
    t = tnext[a];
    tnext[a] += tdelta[a];
    idx[a] += step[a];
  }
  return -1.0;
}

/* 점 i 를 센서 s 에서 보나. kind: 0 평면 아님 (끝 eps_np 무시), 1 바깥 법선 확실 (뒷면 제거 + 자기 면 무시),
   2 방향 모르는 평면 (양면 무시). tau: 점마다 자기 면 두께 여유. */
static int visible(const grid_t *g, const double *s, const double *p, const double *n, int kind, double tau, double rmin,
                   double rmax, double el_lo, double el_hi, double eps_np, double tmin, int *side) {
  double d[3] = {p[0] - s[0], p[1] - s[1], p[2] - s[2]};
  double r = sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
  if (r < rmin || r > rmax) return 0;
  double el = asin(d[2] / r) * 57.29577951308232;
  if (el < el_lo || el > el_hi) return 0;
  d[0] /= r;
  d[1] /= r;
  d[2] /= r;
  double cosi = -(d[0] * n[0] + d[1] * n[1] + d[2] * n[2]);
  if (side) *side = cosi > 0 ? 1 : -1;
  if (kind == 1) {
    if (cosi <= 0.0) return 0;
    return march(g, s, d, tmin, r - 0.02, 1, p, n, tau) < 0.0;
  } else if (kind == 2) {
    return march(g, s, d, tmin, r - 0.02, 2, p, n, tau) < 0.0;
  }
  return march(g, s, d, tmin, r - eps_np, 0, p, n, 0.0) < 0.0;
}

/* 점마다 센서 위치 K 곳 중 보이는 곳의 수 (maxcount 에서 멈춤) 와 처음 보인 위치 번호. */
void vis_count(int nx, int ny, int nz, double ox, double oy, double oz, double res, const uint8_t *occ, const int8_t *vn, double lmax, int K,
               const double *S, int N, const double *P, const double *Nrm, const uint8_t *kind, const float *tau,
               double rmin, double rmax, double el_lo, double el_hi, double eps_np, double tmin, int maxcount,
               uint16_t *count, int32_t *first) {
  grid_t g = {nx, ny, nz, ox, oy, oz, res, occ, vn, lmax};
#pragma omp parallel for schedule(dynamic, 512)
  for (int i = 0; i < N; i++) {
    const double *p = P + 3 * (size_t)i;
    const double *n = Nrm + 3 * (size_t)i;
    int c = 0, f = -1;
    for (int k = 0; k < K && c < maxcount; k++) {
      if (visible(&g, S + 3 * (size_t)k, p, n, kind[i], tau[i], rmin, rmax, el_lo, el_hi, eps_np, tmin, NULL)) {
        c++;
        if (f < 0) f = k;
      }
    }
    count[i] = (uint16_t)c;
    first[i] = f;
  }
}

/* 법선 양쪽 투표 (양면 기준으로 보이는 위치를 법선 + 쪽, − 쪽으로 센다). */
void vote_side(int nx, int ny, int nz, double ox, double oy, double oz, double res, const uint8_t *occ, const int8_t *vn, double lmax, int K,
               const double *S, int N, const double *P, const double *Nrm, const uint8_t *kind, const float *tau,
               double rmin, double rmax, double el_lo, double el_hi, double eps_np, double tmin, uint16_t *plus,
               uint16_t *minus) {
  grid_t g = {nx, ny, nz, ox, oy, oz, res, occ, vn, lmax};
#pragma omp parallel for schedule(dynamic, 512)
  for (int i = 0; i < N; i++) {
    const double *p = P + 3 * (size_t)i;
    const double *n = Nrm + 3 * (size_t)i;
    int cp = 0, cm = 0;
    for (int k = 0; k < K; k++) {
      int side = 0;
      if (visible(&g, S + 3 * (size_t)k, p, n, kind[i], tau[i], rmin, rmax, el_lo, el_hi, eps_np, tmin, &side)) {
        if (side > 0) cp++; else cm++;
      }
    }
    plus[i] = (uint16_t)cp;
    minus[i] = (uint16_t)cm;
  }
}

/* 센서 한 곳에서 점마다 보임 (0/1). 정차 국소 정리용. */
void vis_one(int nx, int ny, int nz, double ox, double oy, double oz, double res, const uint8_t *occ, const int8_t *vn, double lmax, const double *s,
             int N, const double *P, const double *Nrm, const uint8_t *kind, const float *tau, double rmin,
             double rmax, double el_lo, double el_hi, double eps_np, double tmin, uint8_t *out) {
  grid_t g = {nx, ny, nz, ox, oy, oz, res, occ, vn, lmax};
#pragma omp parallel for schedule(dynamic, 4096)
  for (int i = 0; i < N; i++)
    out[i] = (uint8_t)visible(&g, s, P + 3 * (size_t)i, Nrm + 3 * (size_t)i, kind[i], tau[i], rmin, rmax, el_lo, el_hi,
                              eps_np, tmin, NULL);
}
