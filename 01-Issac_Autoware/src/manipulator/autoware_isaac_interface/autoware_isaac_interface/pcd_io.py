# Autoware 지도용 binary PCD 를 읽고 쓰는 공용 함수 (capture_pcd·make_lanelet_map·drive_test 가 같이 쓴다)
import numpy as np


def read_pcd(path):
    """binary PCD 를 numpy 구조 배열로 읽는다."""
    raw = open(path, "rb").read()
    i = raw.index(b"DATA binary\n") + len(b"DATA binary\n")
    lines = {ln.split()[0]: ln.split()[1:] for ln in raw[:i].decode("ascii").splitlines() if ln and ln[0] != "#"}
    kind = {"F": "<f", "U": "<u", "I": "<i"}
    dt = np.dtype([(f, kind[t] + s) for f, s, t in zip(lines["FIELDS"], lines["SIZE"], lines["TYPE"])])
    return np.frombuffer(raw[i:], dtype=dt)


def write_pcd(path, xyz, intensity, rgb=None):
    """binary PCD (x y z intensity [rgb]). rgb 는 PCL 방식으로 4바이트에 B, G, R 를 담는다."""
    fields = [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("intensity", "<f4")] + ([("rgb", "<u4")] if rgb is not None else [])
    rec = np.zeros(len(xyz), dtype=fields)
    rec["x"], rec["y"], rec["z"], rec["intensity"] = xyz[:, 0], xyz[:, 1], xyz[:, 2], intensity
    if rgb is not None:
        c = np.clip(rgb, 0, 255).astype(np.uint32)
        rec["rgb"] = c[:, 2] | (c[:, 1] << 8) | (c[:, 0] << 16)
    n = len(rec)
    header = ("# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\n"
              f"FIELDS {' '.join(f for f, _ in fields)}\nSIZE {' '.join('4' for _ in fields)}\n"
              f"TYPE {' '.join('U' if t == '<u4' else 'F' for _, t in fields)}\nCOUNT {' '.join('1' for _ in fields)}\n"
              f"WIDTH {n}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {n}\nDATA binary\n")
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(rec.tobytes())
