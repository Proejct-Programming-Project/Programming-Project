# Roboflow 라벨 붙이기 (pick/items_roboflow.py) 시험: 사진 한 장 COCO, 기존 사진에만 덮어쓰기, 새 사진이면 멈춤, 키 가림 (가짜 서버)
# 실행: CUDA_VISIBLE_DEVICES="" python3 tests/test_items_roboflow.py (pick 폴더에서)
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import items_coco as ic  # noqa: E402
import items_roboflow as irf  # noqa: E402

KEY = "SECRETKEY123"
LINES = ["1 0.763021 0.462500 0.039583 0.063333 0.750900 0.430387 2 0.778988 0.436997 2 0.782832 0.459576 2 0.753538 0.452418 2",
         "5 0.892188 0.735417 0.064583 0.067500 0.921962 0.704788 2 0.000000 0.000000 0 0.864686 0.760270 2 0.000000 0.000000 0"]


class Resp:
    def __init__(self, code, j):
        self.status_code, self._j, self.text = code, j, json.dumps(j)

    def json(self):
        return self._j


class FakeServer:
    """upload 는 dup 이면 duplicate + 기존 id, 아니면 새 id. annotate 는 성공 (fail_ann 이면 키가 든 오류)."""

    def __init__(self, dup=True, fail_ann=False):
        self.dup, self.fail_ann, self.calls = dup, fail_ann, []

    def post(self, url, params=None, data=None, files=None, json=None, timeout=None):
        self.calls.append({"url": url, "params": dict(params or {}), "data": data, "json": json})
        if url.endswith("/upload"):
            name = data["name"]
            return Resp(200, {"duplicate": True, "id": "old_" + name} if self.dup else {"success": True, "id": "new_" + name})
        if self.fail_ann:
            return Resp(400, {"error": {"message": f"bad request api_key={KEY}"}})
        return Resp(200, {"success": True})

    def get(self, url, params=None, timeout=None):
        self.calls.append({"url": url, "params": dict(params or {})})
        return Resp(200, {"image": {"id": url.rsplit("/", 1)[-1]}})


def make_set(root):
    coco = ic.yolo_to_coco([("A.jpg", LINES), ("B.jpg", []), ("C.jpg", LINES[:1])])
    train = os.path.join(root, "train")
    os.makedirs(train)
    for im in coco["images"]:
        with open(os.path.join(train, im["file_name"]), "wb") as f:
            f.write(b"\xff\xd8 fake " + im["file_name"].encode())
    with open(os.path.join(train, "_annotations.coco.json"), "w") as f:
        json.dump(coco, f)
    return coco


def test_one_image_coco():
    coco = ic.yolo_to_coco([("A.jpg", LINES), ("B.jpg", [])])
    items = irf.per_image(coco)
    one = irf.one_image_coco(coco, *items[0])
    assert one["images"] == [coco["images"][0]] and len(one["annotations"]) == 2 and one["categories"] == coco["categories"]
    assert all(a["image_id"] == coco["images"][0]["id"] for a in one["annotations"])
    empty = irf.one_image_coco(coco, *items[1])
    assert empty["annotations"] == [irf.FAKE_ANN] and empty["images"][0]["file_name"] == "B.jpg"
    assert [im["file_name"] for im, _ in irf.per_image(coco, ["B"])] == ["B.jpg"]
    try:
        irf.per_image(coco, ["Z"])
    except SystemExit:
        return
    raise AssertionError("없는 사진 이름을 잡지 못했다")


def test_attach_existing():
    with tempfile.TemporaryDirectory() as d:
        coco = make_set(d)
        srv = FakeServer(dup=True)
        recs = irf.attach(irf.Client(KEY, session=srv), "proj", d, workers=2, say=lambda s: None)
        s = irf.summary(recs)
        assert s == {"images": 3, "existing": 3, "new": 0, "labeled": 3, "errors": 0, "first_errors": []}, s
        anns = [c for c in srv.calls if "/annotate/" in c["url"]]
        assert len(anns) == 3 and all(c["params"]["overwrite"] == "true" and c["params"]["name"] == irf.ANN_NAME for c in anns)
        sent = {c["url"].rsplit("/", 1)[-1]: json.loads(c["json"]["annotationFile"]) for c in anns}
        assert len(sent["old_A.jpg"]["annotations"]) == 2 and sent["old_B.jpg"]["annotations"] == [irf.FAKE_ANN]
        back = ic.coco_to_yolo(sent["old_A.jpg"])  # 보낸 한 장 COCO 를 되돌리면 원래 줄
        assert list(back) == ["A"] and len(back["A"]) == 2
        log = open(os.path.join(d, irf.LOG_NAME)).read()
        assert KEY not in log and irf.last_ids(d) == {"A": "old_A.jpg", "B": "old_B.jpg", "C": "old_C.jpg"}
        assert coco["images"][0]["file_name"] == "A.jpg"


def test_stop_when_new():
    with tempfile.TemporaryDirectory() as d:
        make_set(d)
        srv = FakeServer(dup=False)
        recs = irf.attach(irf.Client(KEY, session=srv), "proj", d, say=lambda s: None)
        assert len(recs) == 1 and "error" in recs[0] and not any("/annotate/" in c["url"] for c in srv.calls)


def test_key_hidden_in_errors():
    with tempfile.TemporaryDirectory() as d:
        make_set(d)
        recs = irf.attach(irf.Client(KEY, session=FakeServer(fail_ann=True)), "proj", d, say=lambda s: None)
        assert len(recs) == 1 and "***" in recs[0]["error"] and KEY not in json.dumps(recs)
        assert KEY not in open(os.path.join(d, irf.LOG_NAME)).read()


def test_find_project():
    ws = {"workspace": {"projects": [{"id": "your-workspace/other", "name": "Other"},
                                     {"id": "your-workspace/isaacsim-medicalsupplies", "name": "IsaacSim-MedicalSupplies"}]}}
    assert irf.find_project(ws)[0] == "isaacsim-medicalsupplies"
    assert irf.find_project(ws, slug="other")[0] == "other" and irf.find_project(ws, name="none")[0] is None


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok {name}")
