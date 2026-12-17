# 측위 지도에서 주행 영역·정차 자세가 실제로 보는 면만 남겨 NDT 정지 편향 (끝벽 뒷면 등) 을 줄이는 지도 도구 (광선 필터 → 정차 국소 정리 → 실제 스캔 되살림 → 복제)
"""사용
    ros2 run autoware_isaac_interface make_loc_map --recipe 이름 [--spec 설계.yaml] [--out-root 폴더] [--masks 표지.npz]

- 설계 YAML 기본값은 패키지 share 의 config/locmap/hospital_locmap.yaml 이다. recipes 의 이름 (repro, final) 으로 고르고,
  defaults 위에 recipe 값을 덮어쓴다 (얕은 합침). 상대 경로는 설계 YAML 폴더 기준이다. recipe 에 out_root 가 없으면 --out-root 를 준다.
- 순서 (시제품 ~/Jazzy/Isaac/plans/2026-10-21-design/plan_design/locmap 의 vislib·s03·s04·s09·s09c 를 묶었다).
  1. 지도 점 PCA 법선과 바깥 방향 투표. 원 capture 위치 (capture_pcd.plan_waypoints, seed 0) 에서 보이는 쪽이 바깥이다.
     지도 옆 capture_info.json 이 있으면 위치 수·방향·점유 PCD 가 다시 계산한 것과 같은지 본다.
  2. (b) 합집합 광선 필터. 바탕 시점 (capture: 영역 안 capture 위치 × capture 방향, lattice: 영역 중심 집합 격자 × 방향)
     어디서도 안 보이는 점을 지운다. 판단 대상은 원 capture 위치에서 판정기가 보는 점 (J) 이고, J 밖 점은 0.3 m 안 J 이웃 다수결.
  3. (d) 정차 국소 정리. Q 자세 (경로 표본, 정차 stop_radius 밖) 마다 보이는 점이 min_visible 개 이상인 NDT 칸 안에서는
     Q 어디서든 보이는 점만 남긴다 (판단 불가 점도 지운다). bag odom 경로는 ODOM_JUMP 넘는 점프에서 끊고, 계획 경로는
     옆 freespace_report.json (통과·구간·reach) 과 맞아야 한다. Q 의 base 위치가 영역 밖이면 멈춘다.
  4. 되살림. 실제 주행 스캔 (정답 odom 으로 점마다 옮김, 정차 stop_radius 안 스캔은 뺌) 이 맞힌 지도 점 중 2 의 남김에 드는 점.
     restore.heldout 의 bag 은 되살리지 않고 맞힘 보존만 잰다 (L4 '보류 bag 실제 맞힘 보존' 기준).
  5. 복제. outputs 의 배수만큼 남긴 점을 되풀이해 쓴다 (사전항 축소).
- 출력 폴더마다 pointcloud_map.pcd, map_projector_info.yaml (복사), lanelet2_map.osm (차선 지도 상대 symlink),
  loc_map_info.json (입력 sha256, recipe, 판정기 상수, 지움 통계) 을 쓴다. 출력 폴더가 입력 폴더 (symlink 의 실제 폴더 포함) 이거나,
  이미 있는데 비지 않았고 이 도구의 loc_map_info.json 이 없거나, lanelet2_map.osm 이 일반 파일이면 계산 전에 멈춘다.
  설정·영역·Q·capture 검사도 무거운 계산 전에 한다.
- 광선 계산은 같은 폴더의 vis.c 를 처음 실행 때 gcc 로 ~/.cache/autoware_isaac_interface 에 빌드해 ctypes 로 부른다
  (스레드 수는 OMP_NUM_THREADS). ROS 노드를 만들지 않고, bag 은 rosbag2_py 로 읽는다.
"""
import argparse
import ctypes
import functools
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import yaml
from scipy.spatial import cKDTree

from autoware_isaac_interface.pcd_io import read_pcd, write_pcd

PKG = "autoware_isaac_interface"
ODOM_TOPIC, POINTS_TOPIC = "/isaac/odom", "/isaac/points"
CACHE = os.path.expanduser("~/.cache/autoware_isaac_interface")
CFLAGS = ["-O3", "-fopenmp", "-shared", "-fPIC"]  # -march=native 는 결과·시간 이득이 없고 CPU 가 다른 기계와 캐시를 같이 쓰면 위험하다

# 판정기 상수 (시제품에서 검증: 고리 실제 스캔 맞힘 재현율 91.2%, 출발점 거리 영상 판정 일치 96.9~97.3%)
T_L = np.array([0.420, 0.0, 0.3962])  # base_link → LiDAR 광학 중심 (isaac_sensor_kit, 회전 없음)
EL0, DEL = -22.125, (22.075 + 22.125) / 31.0  # OS1-32 고리 32개 고도 [deg] (n8bias 실측)
EL_LO, EL_HI = EL0 - DEL / 2, EL0 + 31 * DEL + DEL / 2
RMIN, RMAX = 0.3, 25.0  # 센서 거리 범위 [m] (capture_pcd 와 같음)
EPS_NP, TMIN = 0.12, 0.1  # 평면 아닌 점 앞 무시 거리, 광선 시작 무시 거리 [m]
TAU_WALL, TAU_FLOOR = 0.10, 0.0  # 자기 면 두께 여유 [m] (충돌 형상 칸이 LiDAR 면보다 튀어나온 정도, 바닥은 z=0 이 칸 경계)
LMAX = 0.35  # 자기 면 무시를 허용하는 칸 중심까지 거리 [m]
OCC_RES, OCC_PAD = 0.1, 1.0  # 점유 격자 [m]
PCA_K, PCA_RAD, PLANAR_RATIO = 16, 0.25, 0.25  # 법선 이웃 수·반경 [m], 평면 판정 (최소/중간 고윳값)
VOTE_CONF = 0.8  # 바깥 방향 투표 확신 하한
NEIGHBOR_R = 0.3  # J 밖 점 다수결 반경 [m]
SELF_BOX = ((-0.48, 0.48), (-0.3965, 0.3965), (0.0, 1.30))  # crop_box_filter_self (base_link, 안쪽을 뺀다)
RANGE_BOX = ((-60.0, 60.0), (-60.0, 60.0), (-30.0, 50.0))  # crop_box_filter_measurement_range (base_link)
DENSIFY = 0.1  # 경로 표본 전 보간 간격 [m]
ODOM_JUMP = 0.5  # bag odom 연속 표본 간 이 거리 [m] 를 넘으면 (teleport) 경로를 끊는다 (r1_gt1·r1_gt2 최대 한 걸음 0.014 m)
DT = {1: "i1", 2: "u1", 3: "<i2", 4: "<u2", 5: "<i4", 6: "<u4", 7: "<f4", 8: "<f8"}  # PointField datatype → numpy


# ---------------------------------------------------------------- 설정
def share(pkg):
    from ament_index_python.packages import get_package_share_directory

    return get_package_share_directory(pkg)


def sha256(path):
    """파일은 내용, 폴더 (bag) 는 파일 이름순 (이름, 내용 sha256) 의 sha256."""
    if os.path.isdir(path):
        h = hashlib.sha256()
        for f in sorted(os.listdir(path)):
            h.update(f.encode() + sha256(os.path.join(path, f)).encode())
        return h.hexdigest()
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def load_recipe(spec_path, name):
    spec = yaml.safe_load(open(spec_path))
    if name not in spec["recipes"]:
        raise SystemExit(f"recipe {name} 가 {spec_path} 에 없다 (있는 것: {', '.join(spec['recipes'])})")
    cfg = {**spec.get("defaults", {}), **spec["recipes"][name]}
    rc = cfg["restore"]
    rc.setdefault("heldout", [])
    bad = []
    if not cfg["outputs"] or any(int(k) < 1 for k in cfg["outputs"].values()):
        bad.append(f"outputs 는 하나 이상이고 복제 배수는 1 이상이다 ({cfg['outputs']})")
    if not cfg["q"]["paths"] or any(("bag" in e) == ("plans" in e) for e in cfg["q"]["paths"]):
        bad.append("q.paths 는 하나 이상이고 항목마다 bag 또는 plans 하나만 있다")
    if not rc["bags"] or any("bag" not in e for e in rc["bags"] + rc["heldout"]):
        bad.append("restore.bags 는 하나 이상이고 restore.bags·heldout 항목마다 bag 이 있다")
    if bad:
        raise SystemExit(f"recipe {name} 설정 오류: {'; '.join(bad)}")
    base = os.path.dirname(os.path.abspath(spec_path))

    def p(v):
        v = os.path.expanduser(v)
        return v if os.path.isabs(v) else os.path.normpath(os.path.join(base, v))

    for k in ("map_pcd", "occupancy_pcd", "lanelet_map", "projector_info"):
        cfg[k] = p(cfg[k])
    if cfg.get("out_root"):
        cfg["out_root"] = p(cfg["out_root"])
    for k in ("masks", "freespace_spec"):
        if k in cfg["region"]:
            cfg["region"][k] = p(cfg["region"][k])
    for e in cfg["q"]["paths"] + rc["bags"] + rc["heldout"]:
        for k in ("bag", "plans"):
            if k in e:
                e[k] = p(e[k])
    return cfg


def input_paths(cfg):
    r, rc = cfg["region"], cfg["restore"]
    return ([cfg[k] for k in ("map_pcd", "occupancy_pcd", "lanelet_map", "projector_info")]
            + [r[k] for k in ("masks", "freespace_spec") if k in r]
            + [e.get("bag") or e.get("plans") for e in cfg["q"]["paths"] + rc["bags"] + rc["heldout"]])


def made_here(d):
    """이미 있는 폴더 d 가 비었거나 이 도구가 만든 출력 폴더 (loc_map_info.json 의 tool) 인가."""
    if not os.path.isdir(d):
        return False
    if not os.listdir(d):
        return True
    try:
        return json.load(open(os.path.join(d, "loc_map_info.json"))).get("tool") == "make_loc_map"
    except (OSError, ValueError):
        return False


def check_outputs(outs, inputs):
    """출력 폴더가 입력 폴더 (적힌 경로와 symlink 를 따라간 실제 폴더 둘 다) 가 아니고, 이미 있으면 이 도구가 만든 폴더인지 본다."""
    in_dirs = {os.path.realpath(os.path.dirname(os.path.abspath(p))) for p in inputs}
    in_dirs |= {os.path.dirname(os.path.realpath(p)) for p in inputs}
    for o in outs:
        if os.path.realpath(o) in in_dirs:
            raise SystemExit(f"출력 폴더 {o} 가 입력 폴더와 같다 (입력을 덮어쓰지 않는다)")
        if os.path.lexists(o) and not made_here(o):
            raise SystemExit(f"출력 폴더 {o} 가 비어 있지 않고 make_loc_map 의 loc_map_info.json 이 없다 (덮어쓰지 않는다)")
        osm = os.path.join(o, "lanelet2_map.osm")
        if os.path.lexists(osm) and not os.path.islink(osm):
            raise SystemExit(f"{osm} 가 symlink 가 아닌 실제 파일이다 (덮어쓰지 않는다)")


# ---------------------------------------------------------------- C 도우미 (vis.c)
@functools.lru_cache(maxsize=None)
def vis_lib():
    """vis.c 를 사용자 캐시에 빌드해 읽는다. 이름에 소스·옵션 해시를 넣어 vis.c 가 바뀌면 다시 빌드한다."""
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vis.c")
    tag = hashlib.sha256(open(src, "rb").read() + " ".join(CFLAGS).encode()).hexdigest()[:16]
    so = os.path.join(CACHE, f"libvis_{tag}.so")
    if not os.path.exists(so):
        os.makedirs(CACHE, exist_ok=True)
        tmp = f"{so}.{os.getpid()}.tmp"
        try:
            subprocess.check_call(["gcc", *CFLAGS, src, "-o", tmp, "-lm"])
        except FileNotFoundError:
            raise SystemExit("gcc 가 없어 vis.c 를 빌드하지 못했다 (sudo apt install gcc)")
        os.replace(tmp, so)
        print(f"[make_loc_map] vis.c 빌드 → {so}", flush=True)
    lib = ctypes.CDLL(so)
    I, D, P = ctypes.c_int, ctypes.c_double, ctypes.c_void_p
    g = [I] * 3 + [D] * 4 + [P, P, D]  # 격자 크기, 원점, 칸, 점유, 칸 법선, lmax
    lib.vis_count.argtypes = g + [I, P, I, P, P, P, P] + [D] * 6 + [I, P, P]
    lib.vote_side.argtypes = g + [I, P, I, P, P, P, P] + [D] * 6 + [P, P]
    lib.vis_one.argtypes = g + [P, I, P, P, P, P] + [D] * 6 + [P]
    return lib


class Grid:
    """0.1 m 3D 점유 격자 (충돌 형상 점유 PCD 의 칸 중심). LiDAR 지도 점은 넣지 않는다 (바닥 점이 z 0~0.1 칸을 채워 바닥 광선을 막는다)."""

    def __init__(self, occ_xyz):
        self.origin = np.floor((occ_xyz.min(0) - OCC_PAD) / OCC_RES) * OCC_RES
        self.shape = tuple(int(v) for v in np.ceil((occ_xyz.max(0) + OCC_PAD - self.origin) / OCC_RES).astype(int) + 1)
        self.occ = np.zeros(self.shape, np.uint8)
        i = np.floor((occ_xyz - self.origin) / OCC_RES).astype(int)
        self.occ[i[:, 0], i[:, 1], i[:, 2]] = 1
        self.vn = None

    def args(self):
        return (*self.shape, *(float(v) for v in self.origin), OCC_RES, self.occ.ctypes.data,
                None if self.vn is None else self.vn.ctypes.data, LMAX)

    def set_vnorm(self, P, nrm, kind):
        """칸마다 LiDAR 지도 점 바깥 법선 평균 (×100, int8). 자기 면 무시 판정에서 다른 면 칸 (T 자 이음 벽 등) 을 가려낸다."""
        i = np.floor((P - self.origin) / OCC_RES).astype(int)
        ok = np.all((i >= 0) & (i < np.array(self.shape)), axis=1) & (kind == 1)
        u, inv = np.unique(np.ravel_multi_index(i[ok].T, self.shape), return_inverse=True)
        m = np.stack([np.bincount(inv, weights=nrm[ok, c]) for c in range(3)], 1) / np.bincount(inv)[:, None]
        vn = np.zeros((int(np.prod(self.shape)), 3), np.int8)
        vn[u] = np.clip(np.round(m * 100), -100, 100).astype(np.int8)
        self.vn = vn.reshape(*self.shape, 3)


def _c(a, dt):
    return np.ascontiguousarray(a, dt)


def pca_normals(P, chunk=200000):
    """지도 점마다 이웃 PCA 법선 (부호 미정) 과 평면 여부."""
    tree = cKDTree(P)
    nrm = np.zeros((len(P), 3))
    lam = np.full((len(P), 3), np.nan)
    for a in range(0, len(P), chunk):
        dist, idx = tree.query(P[a:a + chunk], k=PCA_K, distance_upper_bound=PCA_RAD)
        valid = np.isfinite(dist)
        nb = P[np.where(valid, idx, 0)]
        w = valid[..., None].astype(float)
        cnt = np.maximum(w.sum(1), 1)
        dlt = (nb - ((nb * w).sum(1) / cnt)[:, None]) * w
        ev, V = np.linalg.eigh(np.einsum("nki,nkj->nij", dlt, dlt) / cnt[..., None])
        ev[valid.sum(1) < 5] = np.nan
        nrm[a:a + chunk] = V[:, :, 0]
        lam[a:a + chunk] = ev
    return nrm, np.isfinite(lam[:, 0]) & (lam[:, 0] < PLANAR_RATIO * np.maximum(lam[:, 1], 1e-12))


def vote_orient(grid, S, P, nrm, planar):
    """원 capture 센서 위치에서 (양면 기준) 보이는 쪽으로 법선 부호를 정한다. 반환 (바깥 법선, kind 0 평면 아님/1 확실/2 방향 모름, 투표 0 비율)."""
    S, P, nrm = _c(S, np.float64), _c(P, np.float64), _c(nrm, np.float64)
    kind0 = _c(np.where(planar, 2, 0), np.uint8)
    tau = _c(np.where(planar, TAU_WALL, 0.0), np.float32)
    plus, minus = np.zeros(len(P), np.uint16), np.zeros(len(P), np.uint16)
    vis_lib().vote_side(*grid.args(), len(S), S.ctypes.data, len(P), P.ctypes.data, nrm.ctypes.data, kind0.ctypes.data,
                        tau.ctypes.data, RMIN, RMAX, EL_LO, EL_HI, EPS_NP, TMIN, plus.ctypes.data, minus.ctypes.data)
    out = nrm.copy()
    out[minus > plus] *= -1.0
    tot = plus.astype(int) + minus.astype(int)
    conf = np.where(tot > 0, np.maximum(plus, minus) / np.maximum(tot, 1), 0.0)
    kind = np.where(planar, 2, 0).astype(np.uint8)
    kind[planar & (tot > 0) & (conf >= VOTE_CONF)] = 1
    # 수평면은 센서 높이 (모든 위치 같음) 보다 낮으면 위에서만, 높으면 아래에서만 보인다 (얇은 천장판에서 투표가 틀린다)
    hor = planar & (np.abs(nrm[:, 2]) > 0.8)
    out[hor] = 0.0
    out[hor, 2] = np.where(P[hor, 2] < T_L[2], 1.0, -1.0)
    kind[hor] = 1
    return out, kind, float((tot == 0).mean())


class Judge:
    """가시성 판정기. 점유 격자 광선 진행 + 바깥 법선 뒷면 제거 + 자기 면 두께 무시 (다른 면 칸은 가린다)."""

    def __init__(self, grid, P, nrm, kind):
        grid.set_vnorm(P, nrm, kind)
        self.grid, self.P, self.nrm, self.kind = grid, _c(P, np.float64), _c(nrm, np.float64), _c(kind, np.uint8)
        tau = np.full(len(P), TAU_WALL, np.float32)
        tau[(kind > 0) & (P[:, 2] < 0.05) & (np.abs(nrm[:, 2]) > 0.9)] = TAU_FLOOR
        self.tau = tau

    def _pts(self):
        return (len(self.P), self.P.ctypes.data, self.nrm.ctypes.data, self.kind.ctypes.data, self.tau.ctypes.data,
                RMIN, RMAX, EL_LO, EL_HI, EPS_NP, TMIN)

    def seen_any(self, S):
        """센서 위치 S (K×3) 중 한 곳에서라도 보이는 점."""
        S = _c(S, np.float64)
        count, first = np.zeros(len(self.P), np.uint16), np.full(len(self.P), -1, np.int32)
        vis_lib().vis_count(*self.grid.args(), len(S), S.ctypes.data, *self._pts(), 1, count.ctypes.data, first.ctypes.data)
        return count > 0

    def seen_from(self, s):
        s = _c(np.asarray(s, np.float64).reshape(3), np.float64)
        out = np.zeros(len(self.P), np.uint8)
        vis_lib().vis_one(*self.grid.args(), s.ctypes.data, *self._pts(), out.ctypes.data)
        return out.astype(bool)


# ---------------------------------------------------------------- 시점·영역·자세
def sensor_poses(xy, yaws_rad):
    """base 위치·방향 → LiDAR 위치 (센서는 base_link x 축 위)."""
    xy, a = np.asarray(xy, float).reshape(-1, 2), np.asarray(yaws_rad, float)
    return np.column_stack([xy[:, 0] + T_L[0] * np.cos(a), xy[:, 1] + T_L[0] * np.sin(a), np.full(len(a), T_L[2])])


def every_heading(xy, headings_deg):
    """위치마다 방향마다 (위치 순, 방향 순) 센서 위치."""
    xy = np.asarray(xy, float).reshape(-1, 2)
    a = np.radians(np.asarray(headings_deg, float))
    return sensor_poses(np.repeat(xy, len(a), axis=0), np.tile(a, len(xy)))


def region_masks(r):
    """영역 (P2 정의 하나). 출발점에서 벽 거리 >= reach 로 8-연결된 중심 집합 (core) 과 reach 만큼 되불린 영역.
    masks 면 P2 산출물 freespace_masks.npz 를 읽고, freespace_spec 이면 P2 규칙 (make_freespace_map.region_open) 으로 계산한다.
    반환 (core, region, 원점, 칸, 읽은 파일)."""
    if "masks" in r:
        z = np.load(r["masks"])
        if abs(float(z["reach"]) - r["reach"]) > 1e-9:
            raise SystemExit(f"영역 표지 {r['masks']} 의 reach {float(z['reach'])} 가 recipe reach {r['reach']} 와 다르다")
        return z["core"], z["region"], tuple(z["origin"]), float(z["src_res"]), [r["masks"]]
    from autoware_isaac_interface import make_freespace_map as F

    fs = F.load_spec(r["freespace_spec"])
    if not r.get("lidar_obstacles", True):
        fs["lidar_pcd"] = None
    src = F.source_masks(fs)
    core, region = F.region_open(src, fs["region"]["seed"], r["reach"], fs["region"].get("exclude_boxes") or ())
    files = [r["freespace_spec"], fs["occupancy_pcd"]] + ([fs["lidar_pcd"]] if fs["lidar_pcd"] else [])
    return core, region, src["origin"], F.SRC_RES, files


def in_mask(mask, origin, res, xy):
    xy = np.asarray(xy, float).reshape(-1, 2)
    ix = np.floor((xy[:, 0] - origin[0]) / res).astype(int)
    iy = np.floor((xy[:, 1] - origin[1]) / res).astype(int)
    ok = (ix >= 0) & (ix < mask.shape[1]) & (iy >= 0) & (iy < mask.shape[0])
    out = np.zeros(len(xy), bool)
    out[ok] = mask[iy[ok], ix[ok]]
    return out


def lattice_xy(core, origin, res, spacing):
    """중심 집합 칸 중 spacing 격자 위 칸의 중심."""
    st = int(round(spacing / res))
    iy, ix = np.mgrid[st // 2:core.shape[0]:st, st // 2:core.shape[1]:st]
    ok = core[iy, ix]
    return np.column_stack([origin[0] + (ix[ok] + 0.5) * res, origin[1] + (iy[ok] + 0.5) * res])


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def sample_path(x, y, yaw, step, yaw_step):
    """경로를 DENSIFY 간격으로 보간한 뒤 지난 표본에서 step [m] 이상 가거나 yaw_step [rad] 넘게 돌 때마다 고른다. 반환 (x, y, yaw) 배열."""
    xs, ys, ws = [x[0]], [y[0]], [yaw[0]]
    for i in range(1, len(x)):
        n = max(1, int(math.ceil(math.hypot(x[i] - x[i - 1], y[i] - y[i - 1]) / DENSIFY)))
        dw = wrap(yaw[i] - yaw[i - 1])
        for k in range(1, n):
            t = k / n
            xs.append(x[i - 1] + t * (x[i] - x[i - 1]))
            ys.append(y[i - 1] + t * (y[i] - y[i - 1]))
            ws.append(yaw[i - 1] + t * dw)
        xs.append(x[i])
        ys.append(y[i])
        ws.append(yaw[i])
    xs, ys, ws = map(np.asarray, (xs, ys, ws))
    s = np.r_[0, np.cumsum(np.hypot(np.diff(xs), np.diff(ys)))]
    out, last_s, last_w = [], -1e9, 1e9
    for i in range(len(xs)):
        if s[i] - last_s >= step or abs(wrap(ws[i] - last_w)) > yaw_step:
            out.append((xs[i], ys[i], ws[i]))
            last_s, last_w = s[i], ws[i]
    return np.array(out).reshape(-1, 3)


def split_jumps(xyw):
    """odom 경로 (x, y, yaw) 를 연속 표본 간 ODOM_JUMP 넘는 점프에서 끊는다 (teleport 를 벽 너머로 보간하지 않게)."""
    return np.split(xyw, np.flatnonzero(np.hypot(*np.diff(xyw[:, :2], axis=0).T) > ODOM_JUMP) + 1)


def read_plans(path, reach):
    """P2 계획 경로 (freespace_plans.json, 구간 이름 → path). 옆 freespace_report.json 이 통과이고, 그 route 구간이 순서대로 다 있고,
    같은 실행 (osm_sha256) 이고, 영역 reach 가 recipe 와 같은지 본다. 반환 (계획, 보고서 경로)."""
    rep_path = os.path.join(os.path.dirname(path), "freespace_report.json")
    if not os.path.exists(rep_path):
        raise SystemExit(f"계획 {path} 옆에 {os.path.basename(rep_path)} 가 없다 (make_freespace_map --check-legs 결과를 쓴다)")
    pl, rep = json.load(open(path)), json.load(open(rep_path))
    legs = list(rep["checks"].get("legs", {}).get("legs", {}))
    if not (rep["ok"] and legs and list(pl["plans"]) == legs and pl["osm_sha256"] == rep["osm_sha256"]
            and abs(rep["region"]["reach_m"] - reach) < 1e-9):
        raise SystemExit(f"계획 {path} 가 {rep_path} 와 맞지 않다 (보고서 ok {rep['ok']}, 계획 구간 {list(pl['plans'])}, "
                         f"보고서 구간 {legs}, reach {rep['region']['reach_m']} 대 recipe {reach})")
    return pl["plans"], rep_path


def check_capture(map_pcd, occ_pcd, n_pos, yaws_deg):
    """지도 (symlink 면 실제 파일) 옆 capture_info.json 의 위치 수·방향·점유 PCD 가 다시 계산한 capture 와 같은지 본다.
    반환 읽은 파일 목록 (파일이 없으면 빈 목록, 대조하지 못함)."""
    f = os.path.join(os.path.dirname(os.path.realpath(map_pcd)), "capture_info.json")
    if not os.path.exists(f):
        return []
    c = json.load(open(f))
    if (c["waypoints"] != n_pos or [float(a) for a in c["yaws_deg"]] != [float(a) for a in yaws_deg]
            or os.path.realpath(c["source_pcd"]) != os.path.realpath(occ_pcd)):
        raise SystemExit(f"{f} (위치 {c['waypoints']}, 방향 {c['yaws_deg']}, 점유 {c['source_pcd']}) 가 recipe capture 로 다시 계산한 "
                         f"위치 {n_pos}, 방향 {yaws_deg}, 점유 {occ_pcd} 와 다르다 (판단 가능 점·법선이 원 지도와 어긋난다)")
    return [f]


# ---------------------------------------------------------------- bag
def bag_messages(bag, topic):
    from rclpy.serialization import deserialize_message
    from rosbag2_py import ConverterOptions, SequentialReader, StorageFilter, StorageOptions
    from rosidl_runtime_py.utilities import get_message

    storage = yaml.safe_load(open(os.path.join(bag, "metadata.yaml")))["rosbag2_bagfile_information"]["storage_identifier"]
    r = SequentialReader()
    r.open(StorageOptions(uri=bag, storage_id=storage), ConverterOptions("", ""))
    r.set_filter(StorageFilter(topics=[topic]))
    types = {t.name: get_message(t.type) for t in r.get_all_topics_and_types()}
    while r.has_next():
        t, data, _ = r.read_next()
        yield deserialize_message(data, types[t])


def stamp(header):
    return header.stamp.sec + header.stamp.nanosec * 1e-9


@functools.lru_cache(maxsize=None)
def read_odom(bag):
    """정답 odom (시각, x, y, yaw) 를 시각순·중복 없이."""
    rows = []
    for m in bag_messages(bag, ODOM_TOPIC):
        p, o = m.pose.pose.position, m.pose.pose.orientation
        rows.append((stamp(m.header), p.x, p.y, 2.0 * math.atan2(o.z, o.w)))
    od = np.array(rows, float)
    od = od[np.argsort(od[:, 0], kind="stable")]
    _, u = np.unique(np.round(od[:, 0], 4), return_index=True)
    return od[u]


def cloud_array(m):
    dt = np.dtype({"names": [f.name for f in m.fields],
                   "formats": [(DT[f.datatype], (f.count,)) if f.count > 1 else DT[f.datatype] for f in m.fields],
                   "offsets": [f.offset for f in m.fields], "itemsize": m.point_step})
    return np.frombuffer(bytes(m.data), dtype=dt, count=m.width * m.height)


def in_box(p, b):
    (x0, x1), (y0, y1), (z0, z1) = b
    return (p[:, 0] > x0) & (p[:, 0] < x1) & (p[:, 1] > y0) & (p[:, 1] < y1) & (p[:, 2] > z0) & (p[:, 2] < z1)


def scan_hits(e, stride, match_dist, tree, n_map, stops, stop_radius):
    """bag 의 스캔 (창마다 stride 장에 하나) 을 정답 odom 으로 점마다 map 에 옮겨, 지도 점에서 match_dist 안이면 맞힘.
    반환 (모든 스캔의 맞힘, 정차 stop_radius 밖 스캔의 맞힘, 스캔 센서 위치, 통계)."""
    od = read_odom(e["bag"])
    t, yaw_u = od[:, 0], np.unwrap(od[:, 3])
    windows = e.get("windows") or [[-math.inf, math.inf]]
    seen = [0] * len(windows)
    hit_all, hit_far = np.zeros(n_map, bool), np.zeros(n_map, bool)
    S, n_far, n_skip = [], 0, 0
    for m in bag_messages(e["bag"], POINTS_TOPIC):
        h = stamp(m.header)
        pick = False
        for k, (t0, t1) in enumerate(windows):
            if t0 <= h <= t1:
                pick |= seen[k] % stride == 0
                seen[k] += 1
        if not pick:
            continue
        if h - 0.1 < t[0] or h > t[-1]:  # 스캔 동안의 정답 자세가 없다
            n_skip += 1
            continue
        a = cloud_array(m)
        xyz = np.column_stack([a["x"], a["y"], a["z"]]).astype(np.float64)
        fin = np.all(np.isfinite(xyz), axis=1)
        pb = xyz[fin] + T_L  # lidar_link → base_link (회전 없음)
        keep = ~in_box(pb, SELF_BOX) & in_box(pb, RANGE_BOX)
        pb = pb[keep]
        if "timestamp" in a.dtype.names:  # 점마다 절대 시각 [ns] (uint32 두 개)
            ts = a["timestamp"][fin][keep].astype(np.uint64)
            ti = ((ts[:, 1] << np.uint64(32)) | ts[:, 0]).astype(np.float64) * 1e-9
        else:
            ti = np.full(len(pb), h - 0.05)
        x, y, yaw = np.interp(ti, t, od[:, 1]), np.interp(ti, t, od[:, 2]), np.interp(ti, t, yaw_u)
        world = np.column_stack([np.cos(yaw) * pb[:, 0] - np.sin(yaw) * pb[:, 1] + x,
                                 np.sin(yaw) * pb[:, 0] + np.cos(yaw) * pb[:, 1] + y, pb[:, 2]])
        dist, idx = tree.query(world, distance_upper_bound=match_dist)
        ids = idx[np.isfinite(dist)]
        hit_all[ids] = True
        tm = h - 0.05  # 스캔 가운데 (header 는 스캔 끝)
        xm, ym, yaw_m = np.interp(tm, t, od[:, 1]), np.interp(tm, t, od[:, 2]), np.interp(tm, t, yaw_u)
        if np.min(np.hypot(stops[:, 0] - xm, stops[:, 1] - ym)) > stop_radius:
            hit_far[ids] = True
            n_far += 1
        S.append(sensor_poses([xm, ym], [yaw_m])[0])
    return hit_all, hit_far, np.array(S).reshape(-1, 3), {"scans": len(S), "scans_far": n_far, "scans_without_odom": n_skip}


# ---------------------------------------------------------------- 지움 단계
def union_filter(judge, S, J):
    """(b) 바탕 시점 어디서도 안 보이는 판단 가능 점을 지운다. J 밖 점은 NEIGHBOR_R 안 J 이웃의 다수결 (이웃 없으면 남김)."""
    P = judge.P
    rem = J & ~judge.seen_any(S)
    q = P[~J]
    n_j = cKDTree(P[J]).query_ball_point(q, r=NEIGHBOR_R, return_length=True)
    n_rem = cKDTree(P[rem]).query_ball_point(q, r=NEIGHBOR_R, return_length=True) if rem.any() else np.zeros(len(q), int)
    rem[~J] = 2 * n_rem > n_j
    return ~rem


def stop_local(judge, Q, cell, min_visible):
    """(d) Q 자세마다 보이는 점이 min_visible 개 이상인 NDT 칸 (cell 격자) 안에서는 Q 어디서든 보이는 점만 남긴다."""
    ck = np.floor(judge.P / cell).astype(np.int64)
    _, cid = np.unique(ck, axis=0, return_inverse=True)
    cid = cid.ravel()
    nc = int(cid.max()) + 1
    used, keep_used = np.zeros(nc, bool), np.zeros(len(cid), bool)
    for q in Q:
        v = judge.seen_from(q)
        u = np.bincount(cid[v], minlength=nc) >= min_visible
        used |= u
        keep_used |= v & u[cid]
    return ~used[cid] | keep_used, int(used.sum())


# ---------------------------------------------------------------- 출력
def write_output(out, xyz, inten, copies, cfg, info):
    """pointcloud_map.pcd (복제 copies 배), map_projector_info.yaml, lanelet2_map.osm symlink, loc_map_info.json.
    파일은 임시 파일 뒤 os.replace 로 바꿔 넣는다 (같은 이름의 symlink 가 있으면 그 대상이 아니라 링크를 바꾼다).
    lanelet2_map.osm 은 있던 symlink 만 지우고 다시 건다 (일반 파일이면 os.symlink 가 실패하고 지우지 않는다)."""
    os.makedirs(out, exist_ok=True)
    pcd = os.path.join(out, "pointcloud_map.pcd")
    write_pcd(pcd + ".tmp", np.tile(xyz, (copies, 1)), np.tile(inten, copies))
    os.replace(pcd + ".tmp", pcd)
    proj = os.path.join(out, "map_projector_info.yaml")
    shutil.copyfile(cfg["projector_info"], proj + ".tmp")
    os.replace(proj + ".tmp", proj)
    osm = os.path.join(out, "lanelet2_map.osm")
    if os.path.islink(osm):
        os.remove(osm)
    os.symlink(os.path.relpath(cfg["lanelet_map"], out), osm)
    info = dict(info, output={"dir": out, "copies": copies, "points": int(len(xyz) * copies), "pcd_sha256": sha256(pcd),
                              "lanelet2_map_link": os.readlink(osm)})
    path = os.path.join(out, "loc_map_info.json")
    with open(path + ".tmp", "w") as f:
        json.dump(info, f, indent=1, ensure_ascii=False)
    os.replace(path + ".tmp", path)
    return info["output"]


def main():
    ap = argparse.ArgumentParser(description="보이는 면만 남긴 NDT 측위 지도 만들기")
    ap.add_argument("--recipe", required=True, help="설계 YAML recipes 의 이름 (repro, final)")
    ap.add_argument("--spec", default=None, help="설계 YAML (기본: 패키지 share 의 config/locmap/hospital_locmap.yaml)")
    ap.add_argument("--out-root", default=None, help="출력 폴더들의 상위 폴더 (기본: recipe out_root, 없으면 꼭 준다)")
    ap.add_argument("--masks", default=None, help="단계별 남김 표지를 이 npz 로도 쓴다 (검증용)")
    from rclpy.utilities import remove_ros_args

    args = ap.parse_args(remove_ros_args(sys.argv)[1:])  # 모르는 인자는 거부한다 (오타 옵션이 recipe 기본 출력 폴더로 새지 않게)
    t0 = time.time()

    def log(msg):
        print(f"[make_loc_map] {msg} | {time.time() - t0:.0f} s", flush=True)

    spec_path = os.path.abspath(args.spec or os.path.join(share(PKG), "config/locmap/hospital_locmap.yaml"))
    cfg = load_recipe(spec_path, args.recipe)
    if args.out_root:
        cfg["out_root"] = os.path.abspath(os.path.expanduser(args.out_root))
    if not cfg.get("out_root"):
        raise SystemExit(f"recipe {args.recipe} 에 out_root 가 없다 (--out-root 로 준다)")
    missing = [p for p in input_paths(cfg) if not os.path.exists(p)]
    if missing:
        raise SystemExit(f"입력이 없다: {missing}")
    outs = {os.path.join(cfg["out_root"], n): int(k) for n, k in cfg["outputs"].items()}

    # 0. 무거운 계산 전 확인 (영역, 출력 폴더, Q 자세가 영역 안인지)
    reg = cfg["region"]
    core, region, origin, res, reg_files = region_masks(reg)
    check_outputs(outs, input_paths(cfg) + reg_files + [spec_path])
    stops = np.array(list(cfg["stops"].values()), float)[:, :2]
    qc = cfg["q"]
    paths, legs, n_cut, sources = [], [], 0, list(reg_files)
    for e in qc["paths"]:
        if "bag" in e:
            seg = split_jumps(read_odom(e["bag"])[:, 1:4])
            paths += seg
            n_cut += len(seg) - 1
            sources.append(e["bag"])
        else:
            plans, rep_path = read_plans(e["plans"], reg["reach"])
            legs += list(plans)
            paths += [np.asarray(v["path"], float)[:, :3] for v in plans.values()]
            sources += [e["plans"], rep_path]
    Qb = np.vstack([sample_path(*p.T, qc["step"], math.radians(qc["yaw_step_deg"])) for p in paths])
    Qs = sensor_poses(Qb[:, :2], Qb[:, 2])
    far = np.min(np.hypot(Qs[:, None, 0] - stops[None, :, 0], Qs[:, None, 1] - stops[None, :, 1]), axis=1) > cfg["stop_radius"]
    Q = Qs[far]
    outside = ~in_mask(region, origin, res, Qb[far, :2])
    if outside.any():
        raise SystemExit(f"Q 자세 {int(outside.sum())}/{len(Q)} 곳의 base 위치가 영역 (reach {reg['reach']}) 밖이다 "
                         f"(예 {Qb[far][outside][:5, :2].round(2).tolist()}). 영역이 Q 유효 범위다")
    inputs = {k: {"path": cfg[k], "sha256": sha256(cfg[k])} for k in ("map_pcd", "occupancy_pcd", "lanelet_map", "projector_info")}

    # 1. 지도·점유 격자·법선과 바깥 방향
    m = read_pcd(cfg["map_pcd"])
    P = np.column_stack([m["x"], m["y"], m["z"]]).astype(np.float64)
    occ = read_pcd(cfg["occupancy_pcd"])
    grid = Grid(np.column_stack([occ["x"], occ["y"], occ["z"]]).astype(np.float64))
    from autoware_isaac_interface.capture_pcd import plan_waypoints

    cap = cfg["capture"]
    cap_xy = np.array(plan_waypoints(occ, cap["spacing"], cap["clearance"]))
    cap_files = check_capture(cfg["map_pcd"], cfg["occupancy_pcd"], len(cap_xy), cap["yaws_deg"])
    sources += cap_files
    S_cap = every_heading(cap_xy, cap["yaws_deg"])
    nrm0, planar = pca_normals(P)
    nrm, kind, vote_zero = vote_orient(grid, S_cap, P, nrm0, planar)
    nrm = nrm.astype(np.float32).astype(np.float64)  # 법선은 float32 로 둔다 (시제품 normals.npz 와 같게)
    judge = Judge(grid, P, nrm, kind)
    J = judge.seen_any(S_cap)
    log(f"지도 {len(P)} 점, capture 위치 {len(cap_xy)} ({'capture_info 일치' if cap_files else 'capture_info 없음, 대조 못 함'}), "
        f"평면 {planar.mean():.3f}, 판단 가능 J {J.mean():.4f}")

    # 2. (b) 합집합 광선 필터
    b = cfg["base"]
    if b["type"] == "capture":
        base_xy = cap_xy[in_mask(core, origin, res, cap_xy)]
        S_base = every_heading(base_xy, cap["yaws_deg"])
    elif b["type"] == "lattice":
        base_xy = lattice_xy(core, origin, res, b["spacing"])
        S_base = every_heading(base_xy, b["headings_deg"])
    else:
        raise SystemExit(f"base type {b['type']} 는 capture 또는 lattice 다")
    keep_base = union_filter(judge, S_base, J)
    log(f"(b) 바탕 {b['type']} 위치 {len(base_xy)}, 시점 {len(S_base)}, 지움 {int((~keep_base).sum())}")

    # 3. (d) 정차 국소 정리 (Q 는 0 에서 만들었다)
    lc = cfg["local"]
    keep_local, cells_used = stop_local(judge, Q, lc["cell"], lc["min_visible"])
    log(f"(d) Q {len(Q)}/{len(Qs)} 자세 (영역 밖 {int(outside.sum())}, odom 끊음 {n_cut}, 계획 구간 {len(legs)}), "
        f"쓰는 칸 {cells_used}, 지움 {int((keep_base & ~keep_local).sum())}")

    # 4. 실제 주행 스캔 되살림
    rc = cfg["restore"]
    tree = cKDTree(P)
    hit_all, hit_far, S_scan, scan_stats = np.zeros(len(P), bool), np.zeros(len(P), bool), [], []
    for e in rc["bags"]:
        ha, hf, S, st = scan_hits(e, rc["stride"], rc["match_dist"], tree, len(P), stops, cfg["stop_radius"])
        hit_all |= ha
        hit_far |= hf
        S_scan.append(S)
        scan_stats.append({"bag": e["bag"], **st})
    keep = (keep_local | hit_far) & keep_base
    seen_scan = judge.seen_any(np.vstack(S_scan))
    log(f"되살림 스캔 {sum(s['scans'] for s in scan_stats)}, 되살림 {int((keep & ~keep_local).sum())}, 남김 {int(keep.sum())}")
    held = []
    for e in rc["heldout"]:  # 되살리지 않은 bag 의 실제 맞힘 보존 (L4 기준)
        ha, hf, _, st = scan_hits(e, rc["stride"], rc["match_dist"], tree, len(P), stops, cfg["stop_radius"])
        held.append({"bag": e["bag"], **st, "hit_all": int(ha.sum()), "hit_kept_frac": round(float(keep[ha].mean()), 4),
                     "hit_far_kept_frac": round(float(keep[hf].mean()), 4)})
    if held:
        log("보류 bag 맞힘 보존 " + ", ".join(f"{os.path.basename(h['bag'])} {h['hit_kept_frac']} (정차 밖 스캔 {h['hit_far_kept_frac']})"
                                        for h in held))

    inputs["sources"] = {}  # 영역·Q·capture·되살림·보류 파일 (bag 은 폴더 전체)
    for f in sources + [e["bag"] for e in rc["bags"] + rc["heldout"]]:
        if f not in inputs["sources"]:
            inputs["sources"][f] = sha256(f)
    boxes = {}
    for n, (x0, x1, y0, y1) in (cfg.get("report_boxes") or {}).items():
        bx = (P[:, 0] > x0) & (P[:, 0] < x1) & (P[:, 1] > y0) & (P[:, 1] < y1)
        boxes[n] = {"box": [x0, x1, y0, y1], "points": int(bx.sum()), "removed": int((bx & ~keep).sum()),
                    "removed_base": int((bx & ~keep_base).sum()), "removed_frac": round(float((bx & ~keep).sum() / max(bx.sum(), 1)), 4)}
    stats = {
        "map_points": int(len(P)), "capture_positions": int(len(cap_xy)), "capture_info": cap_files[0] if cap_files else None,
        "judgeable": int(J.sum()),
        "planar_frac": round(float(planar.mean()), 4), "vote_zero_frac": round(vote_zero, 4),
        "kind_hist": {int(a): int(c) for a, c in zip(*np.unique(kind, return_counts=True))},
        "region": {"reach": reg["reach"], "core_cells": int(core.sum()), "region_cells": int(region.sum())},
        "base": {"type": b["type"], "positions": int(len(base_xy)), "viewpoints": int(len(S_base)), "removed": int((~keep_base).sum())},
        "local": {"q_poses": int(len(Q)), "q_poses_before_stop_exclusion": int(len(Qs)),
                  "q_outside_region": int(outside.sum()), "odom_cuts": n_cut, "plan_legs": legs, "cells_used": cells_used,
                  "removed": int((keep_base & ~keep_local).sum())},
        "restore": {"bags": scan_stats, "hit_all": int(hit_all.sum()), "hit_far": int(hit_far.sum()),
                    "restored": int((keep & ~keep_local).sum()), "heldout": held},
        "kept": int(keep.sum()), "removed": int((~keep).sum()), "removed_frac": round(float((~keep).mean()), 4),
        "hit_kept_frac": round(float(keep[hit_all].mean()), 4),  # 실제 스캔이 맞힌 점 중 남긴 비율
        "judge_recall_on_hit": round(float(seen_scan[hit_all].mean()), 4),  # 판정기가 스캔 위치에서 본다고 한 비율
        "boxes": boxes,
    }
    info = {"tool": "make_loc_map", "spec": spec_path, "spec_sha256": sha256(spec_path), "recipe_name": args.recipe,
            "recipe": cfg, "judge": {"sensor_offset": T_L.tolist(), "elevation_deg": [EL_LO, EL_HI], "range": [RMIN, RMAX],
                                     "eps_np": EPS_NP, "tmin": TMIN, "tau_wall": TAU_WALL, "tau_floor": TAU_FLOOR, "lmax": LMAX,
                                     "occ_res": OCC_RES, "pca": [PCA_K, PCA_RAD, PLANAR_RATIO], "vote_conf": VOTE_CONF,
                                     "neighbor_r": NEIGHBOR_R, "self_box": SELF_BOX, "range_box": RANGE_BOX},
            "inputs": inputs, "stats": stats, "wall_time_s": round(time.time() - t0, 1)}
    if args.masks:
        np.savez_compressed(args.masks, J=J, keep_base=keep_base, keep_local=keep_local, hit_all=hit_all, hit_far=hit_far, keep=keep)
    xyz = np.column_stack([m["x"], m["y"], m["z"]])[keep]
    inten = np.asarray(m["intensity"], np.float32)[keep]
    info["outputs"] = [write_output(o, xyz, inten, k, cfg, info) for o, k in outs.items()]
    for o in info["outputs"]:
        log(f"→ {o['dir']} (×{o['copies']}, {o['points']} 점)")
    log(f"끝벽 뒤 상자 {boxes}, 맞힘 보존 {stats['hit_kept_frac']}, 판정기 재현율 {stats['judge_recall_on_hit']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
