"""分数记录：分布与门槛的一致性、各分数段留图、清空、接口，以及流水线里真的记下了分数。"""

from __future__ import annotations

import time

import cv2
import numpy as np

from oresorter.runtime import scores as SC
from oresorter.runtime.pipeline import Pipeline


def _crop(value: int = 200) -> np.ndarray:
    c = np.full((40, 30, 4), value, np.uint8)
    c[..., 3] = 255
    return c


def test_hist_matches_threshold_and_counts():
    r = SC.ScoreRecorder(1, ["B"], seed=0)
    rng = np.random.default_rng(1)
    scores = rng.random(500).astype(np.float32)
    for s in scores:
        r.add(
            float(s), cls="B" if s >= 0.5 else "A", conf=max(float(s), 1 - float(s)), blown=s >= 0.5
        )
    r.add_excluded(3)
    for thr in (0, 1, 77, 128, 180, 255):
        d = r.summary(thr)
        assert d["would_blow"] == int(sum(float(s) >= thr / 255.0 for s in scores))
        assert d["threshold"] == thr
    d = r.summary()
    assert d["available"] and d["total"] == 500 and d["excluded"] == 3 and sum(d["hist"]) == 500
    assert d["blown"] == int((scores >= 0.5).sum()) and d["classes"] == ["B"]
    assert "would_blow" not in d and d["thumbs"] == []  # 没给切图就不留小图


def test_keeps_a_few_thumbs_per_band_and_serves_jpeg():
    r = SC.ScoreRecorder(1, ["B"], seed=0)
    made = []

    def crop():
        made.append(1)
        return _crop()

    for _ in range(400):  # 全落在同一段（刻度 128~135）
        r.add(0.51, cls="B", conf=0.51, blown=True, crop=crop)
    r.add(0.02, cls="A", conf=0.98, blown=False, crop=crop)
    d = r.summary(128)
    assert len(d["thumbs"]) == SC.KEEP + 1
    assert [t["score"] for t in d["thumbs"]] == sorted(t["score"] for t in d["thumbs"])
    assert d["thumbs"][0] == {
        "id": d["thumbs"][0]["id"],
        "score": 5,
        "score_pct": 2.0,
        "cls": "A",
        "conf": 0.98,
        "blown": False,
    }
    assert len(made) < 120  # 留不下的不去切图、缩小
    assert len({t["id"] for t in d["thumbs"]}) == SC.KEEP + 1
    jpg = r.thumb_jpeg(d["thumbs"][-1]["id"])
    img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
    assert img.shape[:2] == (SC.THUMB_PX, 72)
    assert r.thumb_jpeg(d["thumbs"][-1]["id"]) is jpg  # 压一次就记住
    assert r.thumb_jpeg(10**9) is None


def test_bad_crop_is_skipped_and_reset_clears():
    r = SC.ScoreRecorder(1, ["B"], seed=0)
    r.add(0.9, cls="B", conf=0.9, blown=True, crop=lambda: None)
    r.add(0.9, cls="B", conf=0.9, blown=True, crop=lambda: np.zeros((0, 5, 4), np.uint8))
    r.add(0.9, cls="B", conf=0.9, blown=True, crop=_crop)
    d = r.summary(0)
    assert d["total"] == 3 and len(d["thumbs"]) == 1
    old = d["thumbs"][0]["id"]
    r.reset(["A", "B"])
    d = r.summary(0)
    assert d["total"] == 0 and d["thumbs"] == [] and d["classes"] == ["A", "B"]
    assert r.thumb_jpeg(old) is None
    assert SC.ScoreRecorder(1, [], seed=0).summary(0)["would_blow"] == 0  # 一个类别都没选：不吹


def test_scores_api_before_any_run(client):
    body = client.get("/api/v1/run/scores").json()
    assert body["available"] is False and body["running"] is False and body["total"] == 0
    assert len(body["hist"]) == 256 and body["thumbs"] == []
    assert body["threshold"] == client.ctx.cfg.blow.min_confidence and body["would_blow"] == 0
    assert client.get("/api/v1/run/scores?camera_id=99").status_code == 404
    assert client.get("/api/v1/run/scores/thumbs/1").status_code == 404


def test_scores_api_serves_recorded_run(client):
    rec = SC.ScoreRecorder(1, ["B"], seed=0)
    rec.add(0.9, cls="B", conf=0.9, blown=True, crop=_crop)
    rec.add(0.4, cls="A", conf=0.6, blown=False, crop=_crop)
    client.ctx.scores[1] = rec
    body = client.get("/api/v1/run/scores?camera_id=1").json()
    assert body["available"] is True and body["total"] == 2 and body["classes"] == ["B"]
    thr = body["threshold"]
    assert body["would_blow"] == sum(body["hist"][thr:])
    assert [t["score"] for t in body["thumbs"]] == [102, 229]
    r = client.get(f"/api/v1/run/scores/thumbs/{body['thumbs'][0]['id']}")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    assert r.content[:2] == b"\xff\xd8"


def test_pipeline_records_scores_and_survives_recorder_error(ctx, monkeypatch):
    ctx.cfg.capture.bg_mode = "color"
    pipe = Pipeline(ctx, ctx.cameras[1], mode="sort")
    pipe.start()
    deadline = time.monotonic() + 20
    while pipe.stats()["chunks"] < 12 and time.monotonic() < deadline:
        time.sleep(0.02)
    assert pipe.stop()
    assert ctx.scores[1].classes == tuple(ctx.cfg.blow.classes)
    first = ctx.scores[1]

    def boom(self, *a, **k):
        raise RuntimeError("x")

    monkeypatch.setattr(SC.ScoreRecorder, "add", boom)
    monkeypatch.setattr(SC.ScoreRecorder, "add_excluded", boom)
    pipe.start()
    assert ctx.scores[1] is not first  # 每次开始都是新的一份
    base = pipe.stats()["chunks"]
    while pipe.stats()["chunks"] < base + 3 and time.monotonic() < deadline:
        time.sleep(0.02)
    st = pipe.stats()
    assert pipe.stop()
    assert st["chunks"] >= base + 3 and st["errors"] == 0


# --------------------------------------------------------------------------------------
# 分选 sink 真的把每颗的分数记下来（含抢先吹过、整颗过完不再分类的那种）
# --------------------------------------------------------------------------------------


class _ByBrightness:
    """分类器替身：越暗越像 B。亮石头给 B 0.1，中等的 0.4，暗的 0.9。"""

    backend = "fake"
    image_size = 32
    classes = ["A", "B"]

    def predict(self, batch: np.ndarray):
        from oresorter.vision.preprocess import denormalize

        level = [int(denormalize(chw).max()) for chw in batch]
        pb = np.array([0.1 if v > 190 else 0.4 if v > 95 else 0.9 for v in level], np.float32)
        return np.stack([1.0 - pb, pb], axis=1), list(self.classes)


def _sort_three_stones(early_ms: float):
    from oresorter.camera.base import Frame
    from oresorter.config import BlowParams, CaptureSettings, ValveParams
    from oresorter.runtime.pipeline import ClassifySink
    from oresorter.vision import segment as sg
    from oresorter.vision.nozzle import NozzleMap
    from oresorter.vision.stitch import ChunkStitcher

    rate, width, chunk = 21500.0, 1024, 128
    belt = np.empty((chunk * 12, width, 3), np.uint8)
    belt[:] = (0, 0, 255)
    for x0, level in ((100, 230), (400, 140), (700, 50)):  # 亮 / 中 / 暗，同一排
        cv2.rectangle(belt, (x0, 300), (x0 + 59, 300 + 199), (level, level, level), -1)
    st = CaptureSettings(
        bg_mode="color", bg_color=[0, 0, 255], erode_px=0, dilate_px=0, min_area_px=50
    )
    valve = ValveParams(early_ms=early_ms)
    sink = ClassifySink(
        _ByBrightness(),
        NozzleMap(0, width, 64),
        blow=BlowParams(classes=["B"], min_confidence=128),
        valve=lambda: valve,
        line_rate_hz=rate,
        offset_x=0,
        max_area_px=2_000_000,
    )
    rec = sink.start_scores(1)
    stitcher = ChunkStitcher(768)
    stones = []
    for k in range(belt.shape[0] // chunk):
        f = Frame(
            seq=k,
            line_start=k * chunk,
            image=belt[k * chunk : (k + 1) * chunk],
            ts=(k + 1) * chunk / rate,
            camera_id=1,
        )
        parts = stitcher.process(f, lambda im: sg.segment(im, None, st))
        sink.handle(f, parts, stitcher.pending)
        stones += parts
    return sink, rec, stones


def test_sink_records_every_stone_score():
    sink, rec, stones = _sort_three_stones(early_ms=0.0)
    assert sorted(p.extra["score"] for p in stones) == [0.1, 0.4, 0.9]
    d = rec.summary(128)
    assert d["total"] == 3 and d["blown"] == 1 and d["would_blow"] == 1 and d["excluded"] == 0
    assert [(t["score"], t["cls"], t["blown"]) for t in d["thumbs"]] == [
        (25, "A", False),
        (102, "A", False),
        (229, "B", True),
    ]
    assert rec.summary(102)["would_blow"] == 2  # 门槛放到四成：中等的那颗也吹
    assert all(rec.thumb_jpeg(t["id"]) for t in d["thumbs"])
    # 换了要吹的类别，之前的分数不再可比
    from oresorter.config import BlowParams

    sink.set_blow(BlowParams(classes=["B"], min_confidence=60))
    assert rec.summary(60)["total"] == 3
    sink.set_blow(BlowParams(classes=["A"], min_confidence=60))
    assert rec.summary(60)["total"] == 0 and rec.classes == ("A",)


def test_sink_records_early_blown_stone_once_with_a_thumb():
    """抢先吹过的矿石整颗过完时不再分类：分数用抢先判断时的，小图用整颗的，只记一次。"""
    sink, rec, stones = _sort_three_stones(early_ms=3.0)
    assert sink.early_sent == 1 and len(stones) == 3
    d = rec.summary(128)
    assert d["total"] == 3 and d["blown"] == 1
    top = d["thumbs"][-1]
    assert top["score"] == 229 and top["blown"] is True
    img = cv2.imdecode(np.frombuffer(rec.thumb_jpeg(top["id"]), np.uint8), cv2.IMREAD_COLOR)
    assert img.shape[0] == SC.THUMB_PX  # 整颗（高 200、宽 60）的小图，不是抢先时只露出一截的
    assert img.shape[1] < 40
