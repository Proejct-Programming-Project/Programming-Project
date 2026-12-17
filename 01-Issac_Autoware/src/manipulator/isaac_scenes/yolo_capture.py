# YOLO 데이터 촬영 (Kit 쪽): 정답 TF 로 검출을 대신하는 Perception, 마스트 카메라 rgb + 물체 마스크 annotator, 원자료 저장기 (쓰기 스레드)·점검 통계
"""YOLO 데이터 취득 (2026-11-21 계획 Y2). 태그 없는 3색 큐브 시나리오 (config/deliver_basket_yolo.yaml) 에서 쓴다.

CapturePerception 은 pick_scene.Perception 을 이어받는다. ArmRunner 가 배포 때와 같은 구간 (DETECT·POLICY·HOLD, 큐브가 들리기 전)
에만 update() 를 부르므로, 거기서 찍으면 배포 때 YOLO 가 볼 영상과 같은 분포가 된다. 켠 뒤 버리기·묵은 프레임 규칙도 Perception 과 같다.
- DETECT (접은 자세). 두 카메라가 다 새 영상인 유효 프레임 stow_n 장을 찍은 뒤 '검출' 로 본다 (배포 때 첫 검출 자리).
- POLICY·HOLD. 유효 프레임 stride 장마다 찍는다 (60 Hz 에서 15 = 0.25 s).
- 측정은 정답 큐브 중심·yaw 다 (태그 검출기 자리를 대신함. 정책 관측은 정답 TF 와 같다).

원자료는 <out>/<set>/ 아래 images/<fid>_<side>.jpg (RGB JPEG), masks/<fid>_<side>.png (값 = 큐브 번호 + 1), raw/<fid>.json (정답) 이다.
마스크는 instance_segmentation_fast 에서 semantic label 이 붙은 큐브 prim (/World/DeliverCube{k}) 만 골라 만든다 (팔·탁자는 라벨이 없어 배경).
물건 시나리오 (2026-11-30, config/deliver_items_yolo.yaml) 는 ItemPool 의 물건 prim 도 마스크에 넣는다 (값 = 4 + 슬롯).
"""
import json
import math
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import pick_scene as ps  # pick 폴더를 sys.path 에 넣는다
import pick_detect as pdet  # noqa: E402
import yolo_labels as yl  # noqa: E402

CUBE_PATH = "/World/DeliverCube{}"


def _pct(xs, q):
    return round(float(np.percentile(xs, q)), 4) if len(xs) else None


class FrameWriter:
    """원자료를 root/{images,masks,raw}/ 에 쓴다. 쓰기는 스레드 4개 (cv2 가 GIL 을 푼다)."""

    def __init__(self, root, quality=95):
        self.root, self.quality = root, int(quality)
        for d in ("images", "masks", "raw"):
            os.makedirs(os.path.join(root, d), exist_ok=True)
        self.pool = ThreadPoolExecutor(max_workers=4)
        self.jobs, self.n = [], 0

    def write(self, fid, imgs, masks, raw):
        import cv2

        def job():
            for side, img, m in zip(pdet.SIDES, imgs, masks):
                cv2.imwrite(os.path.join(self.root, "images", f"{fid}_{side}.jpg"), np.ascontiguousarray(img[..., ::-1]),
                            [cv2.IMWRITE_JPEG_QUALITY, self.quality])
                cv2.imwrite(os.path.join(self.root, "masks", f"{fid}_{side}.png"), m)
            with open(os.path.join(self.root, "raw", f"{fid}.json"), "w") as f:
                json.dump(raw, f)

        self.jobs = [j for j in self.jobs if not j.done()] + [self.pool.submit(job)]
        self.n += 1

    def close(self):
        for j in self.jobs:
            j.result()
        self.pool.shutdown(wait=True)


class CaptureStats:
    """판정 기준 (context-notes 11-21) 의 촬영 점검 값을 모은다."""

    def __init__(self):
        self.frames, self.blank, self.stale, self.box_err, self.corner_d, self.base_mm, self.ann_err = 0, 0, 0, [], [], [], []
        self.phase, self.kept, self.seen = Counter(), Counter(), Counter()
        self.red_rb = []  # 빨강 큐브 마스크 안 (R 평균, B 평균) (채널 순서 확인)

    def add(self, raw, rgbs, masks):
        self.frames += 1
        self.phase[raw["phase"]] += 1
        self.base_mm.append(raw["base_move_mm"])
        for cam, img, m in zip(raw["cams"], rgbs, masks):
            self.blank += int(cam["std"] < 2.0)
            self.stale += int(cam["stale"])
            for lab in cam["labels"]:
                self.seen[lab["cls"]] += int(lab["px"] > 0)
                self.kept[lab["cls"]] += int(lab["keep"])
                e = yl.box_side_err(lab)
                if e is not None:
                    self.box_err.append(e)
                if lab["keep"]:
                    self.corner_d += yl.corner_mask_dist(lab, m == lab["k"] + 1)
                if lab["cls"] == 0 and lab["px"] >= 200:
                    px = img[m == 1]
                    self.red_rb.append((float(px[:, 0].mean()), float(px[:, 2].mean())))
            for a in cam.get("bbox_ann", []):
                lab = next((x for x in cam["labels"] if x["k"] == a["k"]), None)
                if lab is not None and lab["box"] is not None:
                    x0, y0, x1, y1 = a["box"]  # annotator 는 끝을 포함하는지 문서에 없어 둘 중 가까운 쪽으로 잰다
                    b = lab["box"]
                    e_in = max(abs(x0 - b[0]), abs(y0 - b[1]), abs(x1 + 1 - b[2]), abs(y1 + 1 - b[3]))
                    e_ex = max(abs(x0 - b[0]), abs(y0 - b[1]), abs(x1 - b[2]), abs(y1 - b[3]))
                    self.ann_err.append(min(e_in, e_ex))

    def summary(self, with_base=True):
        be, cd, ae = self.box_err, self.corner_d, self.ann_err
        out = {"frames": self.frames, "images": 2 * self.frames, "phase": dict(self.phase), "blank": self.blank, "stale": self.stale,
               "seen_per_class": {yl.CLASSES[k]: v for k, v in sorted(self.seen.items())},
               "kept_per_class": {yl.CLASSES[k]: v for k, v in sorted(self.kept.items())},
               "box_err_px": {"n": len(be), "p99": _pct(be, 99), "max": round(max(be), 3) if be else None},
               "corner_mask_dist_px": {"n": len(cd), "frac_le_2": round(float(np.mean(np.array(cd) <= 2.0)), 5) if cd else None, "p99": _pct(cd, 99)},
               "base_move_mm_max": round(max(self.base_mm), 4) if self.base_mm else None,
               "ann_box_err_px": {"n": len(ae), "frac_le_1": round(float(np.mean(np.array(ae) <= 1.0)), 5) if ae else None, "max": max(ae) if ae else None},
               "red_r_gt_b": all(r > b for r, b in self.red_rb) if self.red_rb else None, "red_n": len(self.red_rb)}
        ok = {"blank_0": self.blank == 0, "stale_0": self.stale == 0,
              "box_err": bool(be) and out["box_err_px"]["p99"] <= 2.0 and out["box_err_px"]["max"] <= 4.0,
              "corner_2px_99": bool(cd) and out["corner_mask_dist_px"]["frac_le_2"] >= 0.99}
        if with_base:
            ok["base_move_0p5mm"] = out["base_move_mm_max"] is not None and out["base_move_mm_max"] <= 0.5
        if ae:
            ok["ann_box_1px_99"] = out["ann_box_err_px"]["frac_le_1"] >= 0.99
        if self.red_rb:
            ok["red_channel"] = out["red_r_gt_b"]
        out["pass"] = ok
        return out


class CapturePerception(ps.Perception):
    """정답 TF 로 검출을 대신하고, 배포 때 카메라가 켜진 구간에서 원자료를 찍는다 (모듈 docstring)."""

    def __init__(self, world, cfg, out_dir, set_name="A", bbox_check=False):
        import omni.replicator.core as rep

        self.n_stow = self.k_policy = 0
        super().__init__(world, None)  # render product + rgb 주석기 (태그 검출기는 쓰지 않는다)
        cc = cfg.get("capture") or {}
        self.stow_n, self.stride = int(cc.get("stow_n", 2)), int(cc.get("stride", 15))
        self.inst, self.bbox = [], []
        for rp in self.rps:
            a = rep.AnnotatorRegistry.get_annotator("instance_segmentation_fast")
            a.attach([rp])
            self.inst.append(a)
            if bbox_check:
                b = rep.AnnotatorRegistry.get_annotator("bounding_box_2d_tight_fast")
                b.attach([rp])
                self.bbox.append(b)
        self.set_name, self.root = set_name, os.path.join(out_dir, set_name)
        self.writer = FrameWriter(self.root, cc.get("jpeg_quality", 95))
        self.stats = CaptureStats()
        self.mounts = [pdet.mount(s) for s in pdet.SIDES]  # B 무작위 장면은 흔든 장착값으로 바꾼다
        self.arm, self.meta, self.dr, self.fid = None, {}, None, 0
        self.prev_base, self.pre_on, self.last_sums = None, [None] * len(self.rps), [None] * len(self.rps)
        self.n_cubes = len(cfg["cubes"])
        pool = getattr(world, "item_pool", None)  # 물건 시나리오 (DeliverWorld.before_play 가 만든 ItemPool)
        self.item_roots = pool.roots() if pool is not None else {}

    def reset(self):
        super().reset()
        self.n_stow = self.k_policy = 0

    def set(self, on):
        if on and not self.on:
            self.pre_on = list(self.sums)  # 켜기 전 마지막 영상 합 (같은 영상을 찍으면 묵은 영상)
        super().set(on)

    def grab(self):
        out = []
        for ann in self.anns:
            d = np.asarray(ann.get_data())
            if d.ndim != 3 or d.shape[0] != pdet.HEIGHT:
                return None
            out.append(d[..., :3])
        return out

    def cams(self):
        bp, bR = self.world.base_pose_R()
        return [(self.K, *yl.camera_from_mount(bp, bR, *self.mounts[i])) for i in range(len(self.mounts))]

    def update(self, gt_center=None):
        """물리 step 뒤에 부른다 (ArmRunner). 켜져 있고 버릴 프레임이 지났으면 촬영하고 정답 측정을 낸다."""
        if not self.on:
            return None
        self.frames += 1
        bp = np.asarray(self.world.base_pose_R()[0], dtype=float)
        move = 0.0 if self.prev_base is None else 1000.0 * float(np.linalg.norm(bp - self.prev_base))
        self.prev_base = bp
        rgbs = self.grab()
        if rgbs is None:
            return None
        sums = [int(g[::8, ::8].astype(np.int64).sum()) for g in rgbs]
        self.fresh = [f or s != p or self.frames > ps.CAM_STALE_MAX for f, s, p in zip(self.fresh, sums, self.sums)]
        self.sums = sums
        if self.frames <= ps.CAM_DISCARD or not any(self.fresh):
            return None
        both = all(self.fresh)
        state = self.arm.fsm.state if self.arm is not None else "?"
        if state == "DETECT":
            if both and self.n_stow < self.stow_n:
                self.capture(rgbs, "stow", state, move)
                self.n_stow += 1
            if self.n_stow < self.stow_n and self.frames <= ps.CAM_DISCARD + self.stow_n + ps.CAM_STALE_MAX:
                return None  # 접은 자세를 더 찍는다 (상한을 넘으면 그냥 검출로 본다)
        else:
            if both and self.k_policy % self.stride == 0:
                self.capture(rgbs, "policy", state, move)
            self.k_policy += 1
        cp, cq = self.world.cube_pose()
        R = ps.rot_wxyz(np.array([cq[3], cq[0], cq[1], cq[2]]))
        out = {"center_w": np.asarray(cp, dtype=float), "yaw_w": math.atan2(R[1, 0], R[0, 0]), "dist": 0.0, "cam": 0, "corners": None,
               "per_cam": [True] * len(self.rps)}
        self.meas, self.yaw, self.seen, self.last = out["center_w"], out["yaw_w"], True, out
        self.n += 1
        if gt_center is not None:
            self.err.append(np.asarray(cp) - gt_center)
        return out

    def cube_mask(self, d):
        """instance_segmentation_fast 결과 → (H, W) uint8 (값 = 큐브 번호 + 1, 물건은 ItemPool 값 4 + 슬롯)."""
        data = np.asarray(d["data"]).reshape(pdet.HEIGHT, pdet.WIDTH)
        mask = np.zeros(data.shape, dtype=np.uint8)
        roots = [(CUBE_PATH.format(k), k + 1) for k in range(self.n_cubes)] + list(self.item_roots.items())
        for i, path in (d.get("info", {}).get("idToLabels") or {}).items():
            for pre, val in roots:
                if str(path) == pre or str(path).startswith(pre + "/"):
                    mask[data == int(i)] = val
                    break
        return mask

    def bbox_rows(self, d):
        out = []
        labels = d.get("info", {}).get("idToLabels") or {}
        for row in np.asarray(d["data"]).reshape(-1):
            lab = labels.get(str(int(row["semanticId"]))) or labels.get(int(row["semanticId"])) or {}
            cls = str(lab.get("class", "")).split(",")[-1].strip()
            if cls in yl.CLASSES:
                out.append({"k": yl.CLASSES.index(cls), "box": [int(row["x_min"]), int(row["y_min"]), int(row["x_max"]), int(row["y_max"])],
                            "occ": round(float(row["occlusionRatio"]), 4)})
        return out

    def capture(self, rgbs, phase, state, base_move_mm=0.0, extra=None):
        """지금 영상·마스크·정답을 원자료로 쓴다. 원자료 dict 를 돌려준다."""
        w = self.world
        bp, bR = w.base_pose_R()
        cubes = []
        for k in range(self.n_cubes):
            cp, cq = w.cube_pose(k)
            cubes.append((k, np.asarray(cp, dtype=float), ps.rot_wxyz(np.array([cq[3], cq[0], cq[1], cq[2]])), cq))
        masks = [self.cube_mask(a.get_data()) for a in self.inst]
        anns = [self.bbox_rows(b.get_data()) for b in self.bbox] if self.bbox else None
        fid = f"{self.set_name}{self.fid:06d}"
        self.fid += 1
        cams = []
        for i, ((K, cpos, R_ros), img, m) in enumerate(zip(self.cams(), rgbs, masks)):
            labs = yl.label_frame(K, cpos, R_ros, [(k, p, R) for k, p, R, _ in cubes], m)
            s = int(img[::8, ::8].astype(np.int64).sum())
            stale = s == self.pre_on[i] if phase in ("stow", "policy") else s == self.last_sums[i]
            self.last_sums[i] = s
            cam = {"side": pdet.SIDES[i], "K": K.tolist(), "pos": [float(v) for v in cpos], "R_ros": R_ros.tolist(),
                   "mount": {"p": [float(v) for v in self.mounts[i][0]], "R": np.asarray(self.mounts[i][1]).tolist()},
                   "img": f"images/{fid}_{pdet.SIDES[i]}.jpg", "mask": f"masks/{fid}_{pdet.SIDES[i]}.png",
                   "std": round(float(img[::4, ::4].std()), 3), "sum": s, "stale": bool(stale), "labels": labs}
            if anns is not None:
                cam["bbox_ann"] = anns[i]
            cams.append(cam)
        q = w.joint_state()[0]
        raw = {"set": self.set_name, "fid": fid, "phase": phase, "arm_state": state, "t_sim": float(w.scene.SimulationManager.get_simulation_time()),
               **self.meta, "base": {"pos": [float(v) for v in bp], "R": np.asarray(bR).tolist()}, "base_move_mm": round(float(base_move_mm), 5),
               "joints": [float(v) for v in q], "label_rule": yl.LABEL_RULE,
               "cubes": [{"k": k, "cls": k, "pos": [float(v) for v in p], "quat_xyzw": [float(v) for v in cq]} for k, p, _, cq in cubes],
               "cams": cams, **({"dr": self.dr} if self.dr is not None else {}), **(extra or {})}
        self.writer.write(fid, [g.copy() for g in rgbs], masks, raw)
        self.stats.add(raw, rgbs, masks)
        return raw

    def close(self):
        self.writer.close()
        out = self.stats.summary(with_base=self.set_name == "A")
        out["root"] = self.root
        with open(os.path.join(self.root, "capture_summary.json"), "w") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)
        print(f"[capture] {self.set_name} 프레임 {out['frames']} (영상 {out['images']}), 판정 {out['pass']}", flush=True)
        return out


class DomainRandomizer:
    """B 무작위 장면 dict (pick/yolo_dr.sample_scene) 를 장면에 적용한다 (YOLO 데이터 취득 Y4).

    탁자 덮개 (윗면 위 0.5 mm 사각 메시)·바닥판 (방 바닥판 위 1 mm, 8 m 사각)·방해 물체 (모양마다 N_POOL 개) 는 /World/YoloDR 아래에
    충돌·semantic label 없이 둔다 (물체 마스크에서 배경). 조명은 처음 세기에 배율을 곱하고 색온도를 켠다. 카메라 장착 흔들림은
    마스트 카메라 prim 의 translate·orient 와 perc.mounts 를 같이 바꾼다 (라벨은 흔든 자세로 계산)."""

    ROOT, N_POOL, FLOOR_Z, FLOOR_HALF, TILE = "/World/YoloDR", 6, 0.007, 4.0, 0.5

    def __init__(self, stage, perc, textures, hdris, items=None):
        from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade

        self.stage, self.perc, self.textures, self.hdris = stage, perc, list(textures), list(hdris)
        self.items = items  # ItemPool (물건 시나리오) 또는 None
        self.lights = []
        for prim in stage.Traverse():
            if prim.HasAPI(UsdLux.LightAPI) and not str(prim.GetPath()).startswith(self.ROOT):
                L = UsdLux.LightAPI(prim)
                self.lights.append((L, float(L.GetIntensityAttr().Get() or 0.0)))
        domes = [L.GetPrim() for L, _ in self.lights if L.GetPrim().IsA(UsdLux.DomeLight)]
        self.dome = UsdLux.DomeLight(domes[0]) if domes else None
        self.dome_rot = None
        if self.dome is not None:
            xf = UsdGeom.Xformable(self.dome.GetPrim())
            old = xf.GetOrderedXformOps()
            self.dome_rot = xf.AddRotateZOp(opSuffix="yoloDR")
            xf.SetXformOpOrder([self.dome_rot] + list(old))  # 맨 바깥 = world z 둘레 회전
        print(f"[yolo_dr] 조명 {len(self.lights)}개 (돔 {self.dome is not None}), 텍스처 {len(self.textures)}, HDRI {len(self.hdris)}", flush=True)

        def material(path, tex):
            mat = UsdShade.Material.Define(stage, path)
            pbr = UsdShade.Shader.Define(stage, f"{path}/PBR")
            pbr.CreateIdAttr("UsdPreviewSurface")
            pbr.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.5)
            col = pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
            col.Set(Gf.Vec3f(0.5, 0.5, 0.5))
            t = None
            if tex:
                t = UsdShade.Shader.Define(stage, f"{path}/Tex")
                t.CreateIdAttr("UsdUVTexture")
                t.CreateInput("file", Sdf.ValueTypeNames.Asset)
                for w in ("wrapS", "wrapT"):
                    t.CreateInput(w, Sdf.ValueTypeNames.Token).Set("repeat")
                st = UsdShade.Shader.Define(stage, f"{path}/St")
                st.CreateIdAttr("UsdPrimvarReader_float2")
                st.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
                t.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st.ConnectableAPI(), "result")
                col.ConnectToSource(t.ConnectableAPI(), "rgb")
            mat.CreateSurfaceOutput().ConnectToSource(pbr.ConnectableAPI(), "surface")
            return mat, pbr, t

        def quad(path):
            m = UsdGeom.Mesh.Define(stage, path)
            m.CreateFaceVertexCountsAttr([4])
            m.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
            m.CreateNormalsAttr([(0, 0, 1)] * 4)
            m.CreateDoubleSidedAttr(False)
            xf = UsdGeom.Xformable(m)
            ops = (xf.AddTranslateOp(precision=UsdGeom.XformOp.PrecisionDouble), xf.AddRotateZOp(precision=UsdGeom.XformOp.PrecisionDouble))
            return m, ops

        self.cloth, self.cloth_ops = quad(f"{self.ROOT}/Cloth")
        self.cloth_col = material(f"{self.ROOT}/Looks/ClothColor", False)
        self.cloth_tex = material(f"{self.ROOT}/Looks/ClothTex", True)
        self.floor, self.floor_ops = quad(f"{self.ROOT}/Floor")
        self.floor_mat = material(f"{self.ROOT}/Looks/Floor", False)
        UsdShade.MaterialBindingAPI.Apply(self.floor.GetPrim()).Bind(self.floor_mat[0])
        h = self.FLOOR_HALF
        self.floor.CreatePointsAttr([(-h, -h, 0), (h, -h, 0), (h, h, 0), (-h, h, 0)])
        self.floor.CreateExtentAttr([(-h, -h, 0), (h, h, 0)])
        self.pool = {}
        for shape, cls in (("box", UsdGeom.Cube), ("cylinder", UsdGeom.Cylinder), ("sphere", UsdGeom.Sphere)):
            items = []
            for i in range(self.N_POOL):
                g = cls.Define(stage, f"{self.ROOT}/D_{shape}{i}")
                if shape == "box":
                    g.CreateSizeAttr(2.0)  # 반길이 1 → scale = 반길이
                elif shape == "cylinder":
                    g.CreateRadiusAttr(1.0)
                    g.CreateHeightAttr(2.0)
                    g.CreateAxisAttr("Z")
                else:
                    g.CreateRadiusAttr(1.0)
                xf = UsdGeom.Xformable(g)
                ops = (xf.AddTranslateOp(precision=UsdGeom.XformOp.PrecisionDouble), xf.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble),
                       xf.AddScaleOp(precision=UsdGeom.XformOp.PrecisionDouble))
                mat = material(f"{self.ROOT}/Looks/D_{shape}{i}", False)
                UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(mat[0])
                UsdGeom.Imageable(g).MakeInvisible()
                items.append((g, ops, mat[1]))
            self.pool[shape] = items
        for g in (self.cloth, self.floor):
            UsdGeom.Imageable(g).MakeInvisible()
        self.cams = [UsdGeom.Xformable(stage.GetPrimAtPath(ps.CAM_PATH.format(s))).GetOrderedXformOps() for s in pdet.SIDES]

    def apply(self, sc, world, tables):
        """장면 dict 의 조명·재질·덮개·바닥판·방해 물체·카메라 장착·물건을 적용한다 (베이스·팔·큐브는 부르는 쪽). 쓴 파일 경로 dict."""
        from pxr import Gf, UsdGeom, UsdShade

        T = tables[sc["station"]]
        mt = sc["materials"]["table"]
        tex = self.textures[mt["texture"]] if mt["texture"] is not None and self.textures else None
        d, w = T.depth / 2, T.width / 2
        self.cloth.CreatePointsAttr([(-d, -w, 0), (d, -w, 0), (d, w, 0), (-d, w, 0)])
        self.cloth.CreateExtentAttr([(-d, -w, 0), (d, w, 0)])
        s = 1.0 / self.TILE
        UsdGeom.PrimvarsAPI(self.cloth).CreatePrimvar("st", sdf_tex2(), UsdGeom.Tokens.vertex).Set(
            [(0, 0), (2 * d * s, 0), (2 * d * s, 2 * w * s), (0, 2 * w * s)])
        self.cloth_ops[0].Set(Gf.Vec3d(float(T.c[0]), float(T.c[1]), float(T.height) + 0.0005))
        self.cloth_ops[1].Set(math.degrees(T.yaw))
        mat, pbr, tsh = self.cloth_tex if tex else self.cloth_col
        if tex:
            tsh.GetInput("file").Set(tex)
        else:
            pbr.GetInput("diffuseColor").Set(Gf.Vec3f(*map(float, mt["color"])))
        pbr.GetInput("roughness").Set(float(mt["roughness"]))
        UsdShade.MaterialBindingAPI.Apply(self.cloth.GetPrim()).Bind(mat, UsdShade.Tokens.strongerThanDescendants)
        UsdGeom.Imageable(self.cloth).MakeVisible()
        fl = sc["materials"]["floor"]
        if fl["on"]:
            bx, by, byaw = sc["base"]
            self.floor_ops[0].Set(Gf.Vec3d(bx + math.cos(byaw), by + math.sin(byaw), self.FLOOR_Z))  # 차체 앞 1 m 가운데
            self.floor_ops[1].Set(math.degrees(byaw))
            self.floor_mat[1].GetInput("diffuseColor").Set(Gf.Vec3f(*map(float, fl["color"])))
            self.floor_mat[1].GetInput("roughness").Set(float(fl["roughness"]))
            UsdGeom.Imageable(self.floor).MakeVisible()
        else:
            UsdGeom.Imageable(self.floor).MakeInvisible()
        used = {k: 0 for k in self.pool}
        for dd in sc["distractors"]:
            g, ops, pbr_d = self.pool[dd["shape"]][dd["slot"]]
            ops[0].Set(Gf.Vec3d(*map(float, dd["pos"])))
            ops[1].Set(Gf.Quatd(math.cos(dd["yaw"] / 2), 0.0, 0.0, math.sin(dd["yaw"] / 2)))
            ops[2].Set(Gf.Vec3d(*map(float, dd["half"])))
            pbr_d.GetInput("diffuseColor").Set(Gf.Vec3f(*map(float, dd["color"])))
            UsdGeom.Imageable(g).MakeVisible()
            used[dd["shape"]] = max(used[dd["shape"]], dd["slot"] + 1)
        for shape, items in self.pool.items():
            for g, _, _ in items[used[shape]:]:
                UsdGeom.Imageable(g).MakeInvisible()
        lt = sc["lights"]
        for L, i0 in self.lights:
            L.GetIntensityAttr().Set(i0 * lt["scale"])
            L.CreateEnableColorTemperatureAttr().Set(True)
            L.CreateColorTemperatureAttr().Set(float(lt["color_temp"]))
        hdri = self.hdris[lt["hdri"]] if lt.get("hdri") is not None and self.hdris else None
        if self.dome is not None:
            self.dome_rot.Set(float(lt["dome_rot_deg"]))
            if hdri:
                self.dome.CreateTextureFileAttr().Set(hdri)
        mounts = []
        for i, m in enumerate(sc["mounts"]):
            p, R = yl.jittered_mount(m["side"], m["dp"], m["drpy"])
            pu, qu = yl.usd_local_from_mount(p, R)
            self.cams[i][0].Set(Gf.Vec3d(*map(float, pu)))
            self.cams[i][1].Set(Gf.Quatd(*map(float, qu)))
            mounts.append((p, R))
        self.perc.mounts = mounts
        if self.items is not None:
            self.items.apply(sc.get("items") or [])
        return {"texture": tex, "hdri": hdri}


def sdf_tex2():
    from pxr import Sdf

    return Sdf.ValueTypeNames.TexCoord2fArray


def label_tree(prim, cls):
    """class 라벨을 달고 하위 트리의 instanceable 을 모두 푼다 (obstacle_capture.py label 과 같은 방법). instanceable 메시는
    프로토타입 안에 있어 부모 라벨을 받지 못하고 instance seg 에서 UNLABELLED 가 된다 (11-29 장애물 smoke). 라벨 단 prim 수."""
    from pxr import Usd, UsdGeom, UsdSemantics

    for _ in range(8):
        inst = [q for q in Usd.PrimRange(prim) if q.IsInstanceable()]
        if not inst:
            break
        for q in inst:
            q.SetInstanceable(False)
    n = 0
    for q in Usd.PrimRange(prim):  # 뿌리와 형상 (Gprim) 마다 직접 단다 (상속에 기대지 않음)
        if q == prim or q.IsA(UsdGeom.Gprim):
            UsdSemantics.LabelsAPI.Apply(q, "class").CreateLabelsAttr().Set([cls])
            n += 1
    return n


def preview_material(stage, path, color=(0.5, 0.5, 0.5), tex=None, roughness=0.5, metallic=0.0):
    """UsdPreviewSurface (단색 또는 텍스처, 텍스처 좌표 primvar st)."""
    from pxr import Gf, Sdf, UsdShade

    mat = UsdShade.Material.Define(stage, path)
    pbr = UsdShade.Shader.Define(stage, f"{path}/PBR")
    pbr.CreateIdAttr("UsdPreviewSurface")
    pbr.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    pbr.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
    col = pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
    col.Set(Gf.Vec3f(*map(float, color)))
    if tex:
        t = UsdShade.Shader.Define(stage, f"{path}/Tex")
        t.CreateIdAttr("UsdUVTexture")
        t.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(tex)
        for w in ("wrapS", "wrapT"):
            t.CreateInput(w, Sdf.ValueTypeNames.Token).Set("clamp")
        st = UsdShade.Shader.Define(stage, f"{path}/St")
        st.CreateIdAttr("UsdPrimvarReader_float2")
        st.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        t.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st.ConnectableAPI(), "result")
        col.ConnectToSource(t.ConnectableAPI(), "rgb")
    mat.CreateSurfaceOutput().ConnectToSource(pbr.ConnectableAPI(), "surface")
    return mat


def define_mesh(stage, path, m, material):
    """items.box_mesh·cylinder_mesh dict → UsdGeom.Mesh (법선·st 는 faceVarying, 세분 없음) + 재질."""
    from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt

    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*p) for p in m["points"]]))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray(m["counts"]))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(m["indices"]))
    mesh.CreateNormalsAttr(Vt.Vec3fArray([Gf.Vec3f(*n) for n in m["normals"]]))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    pts = np.asarray(m["points"], dtype=float)
    mesh.CreateExtentAttr([Gf.Vec3f(*pts.min(axis=0)), Gf.Vec3f(*pts.max(axis=0))])
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying).Set(
        Vt.Vec2fArray([Gf.Vec2f(*t) for t in m["st"]]))
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    return mesh


class ItemPool:
    """운반 물건 변형마다 prim 하나 (ROOT/<이름>) 를 만들어 두고 장면마다 놓거나 치운다 (물건 시나리오, 계획 2026-11-30).

    DeliverWorld.before_play 에서 (play 전에) 만든다. 그래야 PhysX 가 SimReady 강체를 만들지 않는다.
    - SimReady 변형. 자산 뿌리 USD 를 참조하고 배율을 준다. 촬영에서는 보이기만 하므로 Joints 를 끄고 (SetActive False)
      강체·충돌을 끈다. instanceable 을 풀고 뿌리·Gprim 마다 class 라벨을 단다 (label_tree).
    - 직접 만든 변형. box 는 items.box_mesh + 겉 그림 (3×2 칸), vial 은 부품 원기둥 (몸통 = 둘레 그림, 목 = 유리 색, 띠 = 알루미늄, 뚜껑 = 색).
    - 안 쓰는 물건은 숨기지 않고 z PARK_Z 에 둔다 (장애물 촬영 교훈). 마스크 값은 VALUE0 + 슬롯 (큐브 1–3 다음)."""

    ROOT, PARK_Z, VALUE0 = "/World/YoloDR/Items", -100.0, 4

    def __init__(self, stage, variants, asset_root, art_paths):
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        import items as itm

        self.variants, self.ops, self.paths = variants, [], []
        UsdGeom.Xform.Define(stage, self.ROOT)
        n_lab, n_phys = 0, 0
        for v in variants:
            path = f"{self.ROOT}/{v['name']}"
            xf = UsdGeom.Xform.Define(stage, path)
            prim = xf.GetPrim()
            ops = (xf.AddTranslateOp(precision=UsdGeom.XformOp.PrecisionDouble), xf.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble),
                   xf.AddScaleOp(precision=UsdGeom.XformOp.PrecisionDouble))
            ops[0].Set(Gf.Vec3d(0.0, 0.0, self.PARK_Z))
            ops[1].Set(Gf.Quatd(1.0, 0.0, 0.0, 0.0))
            ops[2].Set(Gf.Vec3d(*([float(v["scale"])] * 3)))
            look = f"{self.ROOT}/Looks/{v['name']}"
            if v["kind"] == "simready":
                prim.GetReferences().AddReference(os.path.join(asset_root, v["usd"]))
                joints = stage.GetPrimAtPath(f"{path}/Joints")
                if joints.IsValid():
                    joints.SetActive(False)
                n_lab += label_tree(prim, v["cls"])  # instanceable 을 먼저 풀어야 아래 물리 끄기가 안쪽 메시에 닿는다
                for q in Usd.PrimRange(prim):
                    if q.HasAPI(UsdPhysics.RigidBodyAPI):
                        UsdPhysics.RigidBodyAPI(q).CreateRigidBodyEnabledAttr(False)
                        n_phys += 1
                    if q.HasAPI(UsdPhysics.CollisionAPI):
                        UsdPhysics.CollisionAPI(q).CreateCollisionEnabledAttr(False)
                        n_phys += 1
                    if q.HasAPI(UsdPhysics.ArticulationRootAPI):
                        q.RemoveAPI(UsdPhysics.ArticulationRootAPI)
            elif v["kind"] == "box":
                define_mesh(stage, f"{path}/Body", itm.box_mesh(v["size"]), preview_material(stage, f"{look}/Print", tex=art_paths[v["name"]], roughness=0.6))
                n_lab += label_tree(prim, v["cls"])
            else:  # vial
                a = v["art"]
                mats = {"body": preview_material(stage, f"{look}/Body", tex=art_paths[v["name"]], roughness=0.15),
                        "neck": preview_material(stage, f"{look}/Glass", color=a["glass"], roughness=0.15),
                        "crimp": preview_material(stage, f"{look}/Crimp", color=(0.75, 0.75, 0.77), roughness=0.3, metallic=1.0),
                        "cap": preview_material(stage, f"{look}/Cap", color=a["cap"], roughness=0.4)}
                for name, r, z0, h in itm.vial_dims(v):
                    define_mesh(stage, f"{path}/{name.capitalize()}", itm.cylinder_mesh(r, h, z0), mats[name])
                n_lab += label_tree(prim, v["cls"])
            self.ops.append(ops)
            self.paths.append(path)
        print(f"[items] 물건 prim {len(variants)}개 {self.ROOT} (라벨 {n_lab}, 물리 끔 {n_phys})", flush=True)

    def roots(self):
        """prim 경로 → 마스크 값."""
        return {p: self.VALUE0 + v["slot"] for p, v in zip(self.paths, self.variants)}

    def apply(self, items):
        """장면 dict 의 items (yolo_dr.sample_items) 를 놓고 나머지는 치운다."""
        from pxr import Gf

        used = {int(it["slot"]): it for it in items}
        for v, ops in zip(self.variants, self.ops):
            it = used.get(int(v["slot"]))
            if it is None:
                ops[0].Set(Gf.Vec3d(0.0, 0.0, self.PARK_Z))
                continue
            w, x, y, z = (float(c) for c in it["quat_wxyz"])
            ops[0].Set(Gf.Vec3d(*map(float, it["pos"])))
            ops[1].Set(Gf.Quatd(w, x, y, z))


class MastRecorder:
    """12-05 전체 검증 영상: 마스트 카메라 2대를 집기·놓기 정거장 일 중에만 녹화한다 (YOLO 는 판 뒤 오프라인, pick/mast_yolo_eval.py).

    - Perception 과 별개인 render product 에 rgb + instance_segmentation_fast 를 붙인다. 같은 카메라·해상도면 rep.create.render_product
      가 Perception 의 것을 돌려주므로 force_new·name 이 꼭 필요하다 (계획 검토의 함정). 그래서 AprilTag 검출 코드는 그대로다.
    - 켜는 조건은 runner.fsm.op ∈ ops 이고 runner.step_kind() ∉ skip_steps 다. 싣기·꺼내기 (데크 바구니) 는 화각 밖이라 끄고,
      그 계획 멈춤 중에는 렌더가 없다. 켠 뒤 settle 프레임은 버리고 (화질 누적·텍스처 스트리밍) every step 마다 찍는다.
    - 원자료는 촬영 (CapturePerception) 과 같은 형식이다. <out>/V/{images,masks,raw} + <out>/index.csv. raw dr = {cubes, items}
      라 items_dataset.objects_of·label_object 로 학습과 같은 규칙의 정답을 만든다. 마스크 값은 큐브 k+1, 물건 4+슬롯."""

    def __init__(self, world, cfg, out_dir):
        import omni.replicator.core as rep

        mc = cfg.get("mast_record") or {}
        self.ops, self.skip = set(mc.get("ops", ("pick", "place"))), set(mc.get("skip_steps", ("turn",)))
        self.every, self.settle = int(mc.get("every", 6)), int(mc.get("settle", 30))
        self.world, self.K, self.n_cubes = world, pdet.intrinsics(), len(cfg["cubes"])
        self.rps, self.rgb, self.inst = [], [], []
        for side in pdet.SIDES:
            rp = rep.create.render_product(ps.CAM_PATH.format(side), (pdet.WIDTH, pdet.HEIGHT), force_new=True, name=f"MastRec_{side}")
            a = rep.AnnotatorRegistry.get_annotator("rgb")
            a.attach([rp])
            b = rep.AnnotatorRegistry.get_annotator("instance_segmentation_fast")
            b.attach([rp])
            self.rps.append(rp)
            self.rgb.append(a)
            self.inst.append(b)
        os.makedirs(out_dir, exist_ok=True)
        self.out, self.root = out_dir, os.path.join(out_dir, "V")
        self.writer = FrameWriter(self.root, mc.get("jpeg_quality", 90))
        pool = getattr(world, "item_pool", None)
        self.item_roots = pool.roots() if pool is not None else {}
        self.items = list(getattr(world, "static_items", None) or [])
        self.index = open(os.path.join(out_dir, "index.csv"), "w")
        self.index.write("fid,t_sim,op,station,cube,step,arm_state,perc_on,since_on\n")
        self.on, self.since_on, self.fid, self.counts, self.lut_ids = None, 0, 0, Counter(), None
        self.set(False)
        print(f"[mast] 녹화 준비 {self.root} (일 {sorted(self.ops)}, 뺄 단계 {sorted(self.skip)}, {self.every} step 마다, 켠 뒤 {self.settle} 프레임 버림, "
              f"고정 물건 {len(self.items)})", flush=True)

    def set(self, on):
        if on == self.on:
            return
        for rp in self.rps:
            rp.hydra_texture.set_updates_enabled(bool(on))
        self.on, self.since_on = on, 0
        if on:
            self.counts["on"] += 1

    def mask(self, d):
        """instance_segmentation_fast → (H, W) uint8 (큐브 k+1, 물건 4+슬롯). id → 값 표 (LUT) 한 번으로 만든다."""
        data = np.asarray(d["data"]).reshape(pdet.HEIGHT, pdet.WIDTH)
        roots = [(CUBE_PATH.format(k), k + 1) for k in range(self.n_cubes)] + list(self.item_roots.items())
        labels = d.get("info", {}).get("idToLabels") or {}
        lut = np.zeros(max([int(i) for i in labels] + [0]) + 1, dtype=np.uint8)
        for i, path in labels.items():
            for pre, val in roots:
                if str(path) == pre or str(path).startswith(pre + "/"):
                    lut[int(i)] = val
                    break
        return np.where(data < len(lut), lut[np.minimum(data, len(lut) - 1)], 0).astype(np.uint8)

    def step(self, runner):
        """deliver_scene.step_once 마지막에 부른다 (렌더 → Perception 갱신 → 여기)."""
        kind = runner.step_kind()
        want = bool(runner.fsm.busy and runner.fsm.op in self.ops and kind not in self.skip)
        self.set(want)
        if not want:
            return
        self.since_on += 1
        if self.since_on <= self.settle or (self.since_on - self.settle - 1) % self.every:
            return
        rgbs = [np.asarray(a.get_data()) for a in self.rgb]
        if any(d.ndim != 3 or d.shape[0] != pdet.HEIGHT for d in rgbs):
            self.counts["empty"] += 1
            return
        rgbs = [d[..., :3].copy() for d in rgbs]
        masks = [self.mask(b.get_data()) for b in self.inst]
        w = self.world
        bp, bR = w.base_pose_R()
        cubes = []
        for k in range(self.n_cubes):
            cp, cq = w.cube_pose(k)
            cubes.append({"k": k, "cls": k, "pos": [float(v) for v in cp], "quat_xyzw": [float(v) for v in cq]})
        fid = f"V{self.fid:06d}"
        cams = []
        for i, (side, img) in enumerate(zip(pdet.SIDES, rgbs)):
            cpos, R_ros = pdet.camera_world(bp, bR, side)
            cams.append({"side": side, "K": self.K.tolist(), "pos": [float(v) for v in cpos], "R_ros": np.asarray(R_ros).tolist(),
                         "img": f"images/{fid}_{side}.jpg", "mask": f"masks/{fid}_{side}.png",
                         "sum": int(img[::8, ::8].astype(np.int64).sum()), "std": round(float(img[::4, ::4].std()), 3)})
        perc = runner.perc
        tag = None
        if perc is not None and perc.on and perc.last is not None and perc.last.get("corners") is not None:
            tag = {"n": int(perc.n), "cam": int(perc.last["cam"]), "corners": np.asarray(perc.last["corners"], dtype=float).tolist()}
        ctx = runner.ctx or {}
        arm_state = runner.arm.state if kind in ("pick", "retry") else None
        t = float(w.scene.SimulationManager.get_simulation_time())
        raw = {"set": "V", "fid": fid, "phase": runner.fsm.op, "arm_state": arm_state, "t_sim": t, "op": runner.fsm.op,
               "station": ctx.get("station"), "cube": ctx.get("k"), "step": kind, "perc_on": bool(perc is not None and perc.on),
               "since_on": self.since_on, "apriltag": tag, "base": {"pos": [float(v) for v in bp], "R": np.asarray(bR).tolist()},
               "joints": [float(v) for v in w.joint_state()[0]], "cubes": cubes, "cams": cams,
               "dr": {"cubes": [{"k": k} for k in range(self.n_cubes)], "items": self.items}}
        self.writer.write(fid, rgbs, masks, raw)
        self.index.write(f"{fid},{t:.4f},{runner.fsm.op},{ctx.get('station')},{ctx.get('k')},{kind},{arm_state},{int(raw['perc_on'])},{self.since_on}\n")
        self.fid += 1
        self.counts[f"op_{runner.fsm.op}"] += 1

    def close(self):
        self.set(False)
        self.writer.close()
        self.index.close()
        out = {"frames": self.fid, "images": 2 * self.fid, **dict(self.counts), "root": self.root}
        with open(os.path.join(self.out, "mast_summary.json"), "w") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)
        print(f"[mast] 녹화 끝 {out}", flush=True)
        return out
