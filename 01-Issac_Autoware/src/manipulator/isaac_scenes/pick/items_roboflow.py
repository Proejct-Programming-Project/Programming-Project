# 자동 정답 라벨을 Roboflow 프로젝트에 이미 올린 사진에 붙이는 도구 (REST API, 키는 파일에서만 읽고 화면·로그에 찍지 않음)
"""pick_items_v1 의 Roboflow 묶음 (items_coco.py export 결과 <묶음>/train/) 을 Roboflow 키포인트 프로젝트에 붙인다.

흐름은 Roboflow Python SDK 1.7.4 의 Workspace.upload_dataset 사진별 흐름과 같다 (SDK 는 설치하지 않고 requests 만 쓴다).
1. 사진을 다시 올린다 (POST /dataset/<project>/upload). 이미 있는 사진이면 서버가 duplicate 와 기존 사진 id 를 돌려준다.
   duplicate 가 아니면 같은 사진이 둘이 된 것이므로 --allow-new 가 없으면 라벨을 붙이지 않고, 첫 장이 그러면 바로 멈춘다.
2. 그 id 에 사진 한 장짜리 COCO 를 덮어써 붙인다 (POST /dataset/<project>/annotate/<id>?overwrite=true).
   라벨 없는 사진은 SDK 처럼 category 0 가짜 주석 하나를 넣는다 (빈 annotations 는 서버가 COCO 로 읽지 못한다).
3. 사진마다 결과를 <묶음>/attach_log.jsonl 에 남긴다. verify 는 사진 상세 응답을 <묶음>/verify/<사진>.json 에 저장한다.

키는 환경 변수 ROBOFLOW_API_KEY 또는 --key-file (기본 ~/.config/roboflow/api_key) 에서 읽는다.

쓰기 (pick 폴더에서):
    python3 items_roboflow.py check
    python3 items_roboflow.py attach --set ~/Jazzy/Isaac/data/yolo/pick_items_v1/roboflow/test3
    python3 items_roboflow.py verify --set ~/Jazzy/Isaac/data/yolo/pick_items_v1/roboflow/test3
"""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

API = "https://api.roboflow.com"
WORKSPACE = "your-workspace"
PROJECT_NAME = "IsaacSim-MedicalSupplies"
ANN_NAME = "annotation.coco.json"  # 서버가 이름으로 형식을 가른다 (SDK 와 같음)
FAKE_ANN = {"id": 999999999, "image_id": 999999999, "category_id": 0, "area": 1, "segmentation": [], "iscrowd": 0}
LOG_NAME = "attach_log.jsonl"


def read_key(path):
    key = os.environ.get("ROBOFLOW_API_KEY", "").strip()
    if not key:
        with open(os.path.expanduser(path)) as f:
            key = f.read().strip()
    if not key:
        raise SystemExit("Roboflow 키가 비어 있다")
    return key


def one_image_coco(coco, im, anns):
    """사진 한 장짜리 COCO (SDK folderparser._filterIndividualAnnotations 와 같은 모양)."""
    return {"info": coco.get("info", {}), "licenses": coco.get("licenses", []), "categories": coco["categories"],
            "images": [im], "annotations": anns or [FAKE_ANN]}


def per_image(coco, names=None):
    """COCO → [(사진 dict, 그 사진 주석 목록)]. names (확장자 없는 이름) 가 있으면 그 사진만, 없는 이름은 오류."""
    by_img = {}
    for a in coco["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)
    items = [(im, by_img.get(im["id"], [])) for im in coco["images"]]
    if names:
        want = set(names)
        items = [(im, a) for im, a in items if os.path.splitext(im["file_name"])[0] in want]
        missing = want - {os.path.splitext(im["file_name"])[0] for im, _ in items}
        if missing:
            raise SystemExit(f"묶음에 없는 사진: {sorted(missing)[:5]}")
    return items


def find_project(ws_json, name=PROJECT_NAME, slug=None):
    """워크스페이스 응답에서 대상 프로젝트 (slug, dict). slug 를 주면 slug 로, 아니면 이름 (대소문자 무시) 으로 찾는다."""
    for p in ws_json.get("workspace", {}).get("projects", []):
        s = str(p.get("id", "")).rsplit("/", 1)[-1]
        if (slug and s == slug) or (not slug and str(p.get("name", "")).lower() == name.lower()):
            return s, p
    return None, None


class Client:
    """Roboflow REST 호출. 응답은 (상태 코드, JSON dict). 오류 문자열은 hide() 로 키를 가린다."""

    def __init__(self, key, workspace=WORKSPACE, session=None):
        if session is None:
            import requests
            session = requests.Session()
        self.key, self.ws, self.s = key, workspace, session

    def hide(self, s):
        return str(s).replace(self.key, "***") if self.key else str(s)

    @staticmethod
    def _json(r):
        try:
            j = r.json()
        except ValueError:
            j = {"text": r.text[:300]}
        return r.status_code, j if isinstance(j, dict) else {"value": j}

    def workspace(self):
        return self._json(self.s.get(f"{API}/{self.ws}", params={"api_key": self.key}, timeout=60))

    def upload(self, project, path, batch):
        name = os.path.basename(path)
        with open(path, "rb") as f:
            data = f.read()
        return self._json(self.s.post(f"{API}/dataset/{project}/upload", params={"api_key": self.key, "batch": batch},
                                      data={"name": name, "split": "train"}, files={"file": (name, data, "image/jpeg")},
                                      timeout=(60, 300)))

    def annotate(self, project, image_id, coco_one):
        return self._json(self.s.post(f"{API}/dataset/{project}/annotate/{image_id}",
                                      params={"api_key": self.key, "name": ANN_NAME, "overwrite": "true"},
                                      json={"annotationFile": json.dumps(coco_one), "labelmap": None}, timeout=(60, 120)))

    def image(self, project, image_id):
        return self._json(self.s.get(f"{API}/{self.ws}/{project}/images/{image_id}", params={"api_key": self.key}, timeout=60))


def attach_one(client, project, train, coco, im, anns, batch, allow_new, tries=3):
    """사진 한 장. 기록 dict (키 없음) 을 돌려준다."""
    rec = {"name": os.path.splitext(im["file_name"])[0], "labels": len(anns)}
    for k in range(tries):
        try:
            code, up = client.upload(project, os.path.join(train, im["file_name"]), batch)
            rec.update(up_code=code, image_id=up.get("id"), duplicate=bool(up.get("duplicate")))
            if code != 200 or not (up.get("success") or up.get("duplicate")):
                rec["error"] = "사진 올리기 실패: " + client.hide(json.dumps(up, ensure_ascii=False))[:300]
                return rec
            if not rec["duplicate"] and not allow_new:
                rec["error"] = "기존 사진을 찾지 못하고 새 사진으로 올라감 (라벨은 붙이지 않음)"
                return rec
            code, an = client.annotate(project, rec["image_id"], one_image_coco(coco, im, anns))
            rec.update(ann_code=code, ann_ok=code == 200 and bool(an.get("success")))
            if not rec["ann_ok"]:
                rec["error"] = "라벨 붙이기 실패: " + client.hide(json.dumps(an, ensure_ascii=False))[:300]
            else:
                rec.pop("error", None)
            return rec
        except Exception as e:  # 네트워크 오류만 다시 시도한다
            rec["error"] = "예외: " + client.hide(repr(e))[:300]
            time.sleep(2.0 * (k + 1))
    return rec


def attach(client, project, set_dir, names=None, allow_new=False, batch="auto-labels", workers=6, say=print):
    """묶음의 사진에 라벨을 붙이고 기록 목록을 돌려준다. 첫 장은 혼자 해서 기존 사진을 찾는지 먼저 본다."""
    train = os.path.join(set_dir, "train")
    with open(os.path.join(train, "_annotations.coco.json")) as f:
        coco = json.load(f)
    items = per_image(coco, names)
    log_path = os.path.join(set_dir, LOG_NAME)
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S")
    recs = []

    def write(rec):
        rec["run"] = stamp
        with open(log_path, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        recs.append(rec)

    first = attach_one(client, project, train, coco, *items[0], batch, allow_new)
    write(first)
    if "error" in first:
        say(f"첫 장 {first['name']} 에서 멈춤: {first['error']}")
        return recs
    done = 1
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for rec in ex.map(lambda it: attach_one(client, project, train, coco, *it, batch, allow_new), items[1:]):
            write(rec)
            done += 1
            if done % 50 == 0:
                say(f"{done}/{len(items)}")
    return recs


def summary(recs):
    s = {"images": len(recs), "existing": sum(1 for r in recs if r.get("duplicate")),
         "new": sum(1 for r in recs if r.get("image_id") and not r.get("duplicate")),
         "labeled": sum(1 for r in recs if r.get("ann_ok")), "errors": sum(1 for r in recs if "error" in r)}
    s["first_errors"] = [f"{r['name']}: {r['error']}" for r in recs if "error" in r][:3]
    return s


def last_ids(set_dir):
    """기록에서 사진 이름 → 마지막으로 받은 사진 id."""
    ids = {}
    with open(os.path.join(set_dir, LOG_NAME)) as f:
        for line in f:
            r = json.loads(line)
            if r.get("image_id"):
                ids[r["name"]] = r["image_id"]
    return ids


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--key-file", default="~/.config/roboflow/api_key")
    ap.add_argument("--workspace", default=WORKSPACE)
    ap.add_argument("--project-name", default=PROJECT_NAME)
    ap.add_argument("--project", default="", help="프로젝트 slug (비우면 --project-name 으로 찾음)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    a = sub.add_parser("attach")
    a.add_argument("--set", required=True, help="items_coco.py export 폴더 (train/ 이 있는 곳)")
    a.add_argument("--names", default="", help="쉼표로 나눈 사진 이름 (확장자 없음). 비우면 묶음 전부")
    a.add_argument("--allow-new", action="store_true", help="기존 사진이 아니어도 라벨을 붙인다")
    a.add_argument("--workers", type=int, default=6)
    v = sub.add_parser("verify")
    v.add_argument("--set", required=True)
    v.add_argument("--names", default="")
    args = ap.parse_args()

    client = Client(read_key(args.key_file), args.workspace)
    code, ws = client.workspace()
    if code != 200 or "workspace" not in ws:
        raise SystemExit(f"워크스페이스 응답 {code}: {client.hide(json.dumps(ws, ensure_ascii=False))[:300]}")
    slug, proj = find_project(ws, args.project_name, args.project or None)
    if args.cmd == "check":
        w = ws["workspace"]
        print(f"워크스페이스 {w.get('name')} ({w.get('url')}), 프로젝트 {len(w.get('projects', []))}개")
        for p in w.get("projects", []):
            print(f"- {p.get('name')} | id {p.get('id')} | type {p.get('type')} | images {p.get('images')} | classes {p.get('classes')}")
        print(f"대상 프로젝트: {slug or '못 찾음'}")
        return
    if not slug:
        raise SystemExit(f"프로젝트를 찾지 못함 ({args.project or args.project_name}). check 로 목록을 본다")
    set_dir = os.path.expanduser(args.set)
    names = [s for s in args.names.split(",") if s]
    if args.cmd == "attach":
        recs = attach(client, slug, set_dir, names, args.allow_new, workers=args.workers)
        print(json.dumps(summary(recs), ensure_ascii=False, indent=1))
        print(f"기록: {os.path.join(set_dir, LOG_NAME)}")
    else:
        ids = last_ids(set_dir)
        out = os.path.join(set_dir, "verify")
        os.makedirs(out, exist_ok=True)
        for n in names or sorted(ids):
            code, j = client.image(slug, ids[n])
            with open(os.path.join(out, f"{n}.json"), "w") as f:
                f.write(client.hide(json.dumps(j, ensure_ascii=False, indent=1)))
            print(f"{n}: {code}")
        print(f"사진 상세: {out}")


if __name__ == "__main__":
    main()
