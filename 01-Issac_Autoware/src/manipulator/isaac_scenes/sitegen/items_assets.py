# 운반 물건 SimReady 자산 (약병·약상자·주사기) 의 텍스처를 받는다. 작은 그림은 그대로, 큰 범용 무늬 (4K) 는 앞부분만 받아 평균 색 작은 그림으로 대신한다 (Kit 없음)
"""실행 (USD 층은 먼저 site_assets.py --extra 로 받아 둔다):
    python3 sitegen/items_assets.py --root ~/Jazzy/Isaac/assets/site_lib_items

왜 대신하나 (2026-11-30). 물건 자산의 재질은 범용 무늬 텍스처 (플라스틱·금속·고무·판지, 장당 12–24 MB, 4096²) 를 참조해서
받을 양이 약 1.3 GB 인데, 그날 S3 속도가 초당 5–100 KB 였다. 마스트 카메라에서 물건은 50–200 화소라 미세 무늬는 보이지 않는다.
- max_mb 이하 그림과 약 라벨 그림 (t_medicine_*_alb, 글씨가 있어 평균 색으로 바꾸면 안 됨) 은 그대로 받는다.
- 그보다 큰 그림은 앞 partial_kb 만 받아 PIL 로 풀린 줄 (약 150줄) 의 채널 평균을 재고, 같은 이름·같은 모드의 256² 단색 PNG 를 쓴다.
  (알베도·노멀·ORM 모두 같은 방법. 범용 무늬는 거의 균일하다. 주황 플라스틱 알베도 표준편차 약 1/255)
- 같은 이름 그림은 ETag 가 같으면 한 번만 받고 다른 자산 폴더에는 복사한다 (symlink 아님).
- 결과 목록은 <root>/items_textures.json (그림마다 full|mean, 원본 크기, ETag, 평균).
- 이미 있는 그림은 건너뛴다 (앞 결과 목록의 줄을 그대로 쓴다). 쓰는 자산은 Medicine A03 (약상자)·B01–B04 (약병)·Syringe A01–A05 다.
  C02–C06 은 재 보니 13 cm 주사 펜이라 쓰지 않는다 (pick/items_inspect.py).
"""
import argparse
import io
import json
import os
import re
import shutil
import time
import urllib.request

import numpy as np

URL = "https://omniverse-content-production.s3.us-west-2.amazonaws.com/Assets/Isaac/6.1"  # s3-us-west-2 (대시) 주소보다 그날 4배 빨랐다
HOSP = "Isaac/SimReady/Hospital"
ASSETS = [f"{HOSP}/Medicine/Medicine_{m}" for m in ("A03", "B01", "B02", "B03", "B04")] + \
         [f"{HOSP}/Medical_Devices/Syringe_{s}" for s in ("A01", "A02", "A03", "A04", "A05")]
TEXREF = re.compile(r"@(\.\./Textures/[^@]+\.png)@")
ALWAYS_FULL = re.compile(r"^t_medicine_\w+_alb\.png$", re.I)  # 약 라벨 그림 (상표·글씨) 은 크기와 상관없이 통째로 받는다


def texture_refs(asset_dir):
    """자산 폴더 payloads/*.usda 가 참조하는 텍스처 (자산 폴더 상대 경로) 목록."""
    out = set()
    pdir = os.path.join(asset_dir, "payloads")
    for f in sorted(os.listdir(pdir)) if os.path.isdir(pdir) else []:
        if f.endswith(".usda"):
            out |= {os.path.normpath(os.path.join("payloads", r)).replace(os.sep, "/") for r in TEXREF.findall(open(os.path.join(pdir, f)).read())}
    return sorted(out)


def head(url, retries=4):
    for k in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
                return int(r.headers["Content-Length"]), r.headers.get("ETag", "").strip('"')
        except Exception:  # noqa: BLE001
            time.sleep(2 * (k + 1))
    raise RuntimeError(f"HEAD 실패 {url}")


def get(url, nbytes=None, retries=4):
    hdr = {"Range": f"bytes=0-{nbytes - 1}"} if nbytes else {}
    for k in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=hdr), timeout=120) as r:
                return r.read()
        except Exception:  # noqa: BLE001
            time.sleep(3 * (k + 1))
    raise RuntimeError(f"GET 실패 {url}")


def mean_from_partial(data):
    """잘린 PNG 바이트 → (모드, 크기, 풀린 줄 수, 채널 평균 list, 채널 표준편차 list)."""
    from PIL import Image, ImageFile

    ImageFile.LOAD_TRUNCATED_IMAGES = True
    im = Image.open(io.BytesIO(data))
    mode, size = im.mode, im.size
    im.load()
    a = np.asarray(im)
    a2 = a.reshape(a.shape[0], -1)
    nz = np.flatnonzero(a2.any(axis=1))
    last = int(nz[-1]) if nz.size else 0  # 마지막 줄은 반만 풀렸을 수 있어 뺀다
    if last < 8:
        raise RuntimeError(f"풀린 줄이 너무 적다 ({last})")
    rows = a[:last].reshape(-1, a.shape[2] if a.ndim == 3 else 1).astype(np.float64)
    return mode, size, last, rows.mean(axis=0).tolist(), rows.std(axis=0).tolist()


def flat_png(path, mode, mean, side=256):
    from PIL import Image

    v = [int(round(x)) for x in mean]
    arr = np.tile(np.array(v, dtype=np.uint8), (side, side, 1)) if len(v) > 1 else np.full((side, side), v[0], dtype=np.uint8)
    Image.fromarray(arr, mode if mode in ("RGB", "RGBA", "L", "LA") else None).save(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.expanduser("~/Jazzy/Isaac/assets/site_lib_items"))
    ap.add_argument("--url", default=URL)
    ap.add_argument("--max-mb", type=float, default=3.0, help="이 크기 이하는 그대로 받는다")
    ap.add_argument("--partial-kb", type=int, default=512, help="큰 그림은 앞에서 이만큼만 받는다")
    args = ap.parse_args()
    root = os.path.expanduser(args.root)
    man = os.path.join(root, "items_textures.json")
    prev = {(r["asset"], r["file"]): r for r in json.load(open(man))["textures"]} if os.path.exists(man) else {}
    done, rows, t0 = {}, [], time.time()  # (이름, ETag) → 받은 파일 경로
    for asset in ASSETS:
        adir = os.path.join(root, asset)
        if not os.path.isdir(adir):
            print(f"[items_assets] 없음 (USD 층 먼저) {asset}", flush=True)
            continue
        for rel in texture_refs(adir):
            dst = os.path.join(adir, rel)
            if os.path.exists(dst) and os.path.getsize(dst) > 0 and (asset, rel) in prev:
                rows.append(prev[(asset, rel)])
                continue
            url = f"{args.url}/{asset}/{rel}"
            size, etag = head(url)
            key = (os.path.basename(rel), etag)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            row = {"asset": asset, "file": rel, "src_bytes": size, "etag": etag}
            if key in done:
                if os.path.abspath(done[key]["path"]) != os.path.abspath(dst):
                    shutil.copyfile(done[key]["path"], dst)
                row.update({k: v for k, v in done[key].items() if k != "path"}, copied_from=os.path.relpath(done[key]["path"], root))
            elif os.path.exists(dst) and os.path.getsize(dst) == size:  # 앞서 (site_assets 등으로) 통째로 받아 둔 것
                row["mode"] = "full"
                done[key] = {"path": dst, "mode": "full"}
            elif size <= args.max_mb * 1e6 or ALWAYS_FULL.match(os.path.basename(rel)):
                with open(dst + ".part", "wb") as f:
                    f.write(get(url))
                os.replace(dst + ".part", dst)
                row["mode"] = "full"
                done[key] = {"path": dst, "mode": "full"}
            else:
                mode, wh, nrows, mean, std = mean_from_partial(get(url, args.partial_kb * 1024))
                flat_png(dst, mode, mean)
                row.update(mode="mean", src_size=list(wh), src_mode=mode, rows=nrows, mean=[round(x, 2) for x in mean], std=[round(x, 2) for x in std])
                done[key] = {"path": dst, **{k: row[k] for k in ("mode", "src_size", "src_mode", "rows", "mean", "std")}}
            rows.append(row)
            print(f"[items_assets] {asset.rsplit('/', 1)[-1]} {os.path.basename(rel)} {row['mode']} "
                  f"{size / 1e6:.1f} MB{' (복사)' if 'copied_from' in row else ''}", flush=True)
    out = {"url": args.url, "max_mb": args.max_mb, "partial_kb": args.partial_kb, "seconds": round(time.time() - t0, 1), "textures": rows}
    with open(os.path.join(root, "items_textures.json"), "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    n_mean = sum(r["mode"] == "mean" for r in rows)
    print(f"[items_assets] 끝 그림 {len(rows)} (평균 대신 {n_mean}), {out['seconds']} s", flush=True)


if __name__ == "__main__":
    main()
