"""API tests. Run from the `backend` folder:  python -m pytest

Uses the real models from GLAUCOMA_MODELS_DIR / <repo>/models and synthetic images,
so they check the API contract, not the medical correctness of predictions.
"""
import base64
import io

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import config
from app.main import app

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
JPEG_MAGIC = b"\xff\xd8\xff"


def synthetic_fundus(size: int = 600) -> np.ndarray:
    """Reddish retina with a bright optic disc and a few dark vessels (BGR)."""
    img = np.zeros((size, size, 3), np.uint8)
    c, r = size // 2, int(size * 0.47)
    cv2.circle(img, (c, c), r, (20, 60, 150), -1)
    disc = (int(size * 0.65), c)
    cv2.circle(img, disc, int(size * 0.08), (120, 200, 240), -1)
    cv2.circle(img, disc, int(size * 0.04), (200, 240, 255), -1)
    for end in [(0, 0), (size, size), (0, size), (size // 3, size)]:
        cv2.line(img, disc, end, (10, 30, 110), 4)
    return img


def encode(img_bgr: np.ndarray, ext: str) -> bytes:
    ok, buf = cv2.imencode(ext, img_bgr)
    assert ok
    return buf.tobytes()


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # runs the lifespan -> loads the models once
        yield c


def post_image(client, data: bytes, filename: str = "fundus.png", content_type: str = "image/png", **params):
    return client.post("/analyze", files={"file": (filename, data, content_type)}, params=params)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert r.json()["models_loaded"] is True


def test_analyze_png_returns_full_result(client):
    r = post_image(client, encode(synthetic_fundus(), ".png"))
    assert r.status_code == 200, r.text
    body = r.json()

    assert body["label"] in {"normal", "early_glaucoma", "advanced_glaucoma"}
    assert 0 <= body["vcdr"] <= 1
    s1 = body["probabilities"]["stage1"]
    assert s1["normal"] + s1["glaucoma"] == pytest.approx(1, abs=1e-5)

    # Stage 2: the committee always votes; the soft vote is the weighted mean of the members.
    s2 = body["probabilities"]["stage2"]
    assert s2["early"] + s2["advanced"] == pytest.approx(1, abs=1e-5)
    assert s2["threshold"] == config.STAGE2_ADVANCED_THRESHOLD
    assert [m["name"] for m in s2["members"]] == [s.name for s in config.STAGE2_COMMITTEE]
    weighted = sum(m["weight"] * m["advanced"] for m in s2["members"]) / sum(m["weight"] for m in s2["members"])
    assert s2["advanced"] == pytest.approx(weighted, abs=1e-6)
    if body["label"] != "normal":
        assert (body["label"] == "advanced_glaucoma") == (s2["advanced"] >= s2["threshold"])
    assert body["xai_target"] == ("advanced" if body["label"] == "advanced_glaucoma" else "early")

    assert body["analysis"]["image_width"] == 600
    assert body["analysis"]["roi_detected"] == (body["roi_box"] is not None)
    assert body["disclaimer"]

    images = body["images"]
    magic = {"image/jpeg": JPEG_MAGIC, "image/png": PNG_MAGIC}
    for name in ("original", "roi", "vessels", "disc_cup", "gradcam"):
        assert base64.b64decode(images[name]).startswith(magic[images["formats"][name]]), name
    assert images["formats"]["vessels"] == "image/png"
    assert set(images["xai"]) == {"gradcam", "gradcam_pp", "eigencam", "input_grad"}
    assert set(images["committee"]) == {s.name for s in config.STAGE2_COMMITTEE}
    for group in ("xai", "committee"):
        for name, data in images[group].items():
            assert base64.b64decode(data).startswith(magic[images["formats"][group]]), f"{group}.{name}"


def test_analyze_jpeg_without_images(client):
    r = post_image(client, encode(synthetic_fundus(), ".jpg"), "fundus.jpg", "image/jpeg", include_images=False)
    assert r.status_code == 200, r.text
    assert r.json()["images"] is None


def test_large_photo_preview_is_downscaled(client):
    r = post_image(client, encode(synthetic_fundus(2400), ".jpg"), "big.jpg", "image/jpeg")
    assert r.status_code == 200, r.text
    preview = Image.open(io.BytesIO(base64.b64decode(r.json()["images"]["original"])))
    assert max(preview.size) == config.PREVIEW_MAX_SIDE
    assert r.json()["analysis"]["image_width"] == 2400


def test_content_is_checked_not_the_extension(client):
    # PNG bytes sent as "photo.jpg" with a wrong Content-Type are still accepted.
    r = post_image(client, encode(synthetic_fundus(300), ".png"), "photo.jpg", "application/octet-stream",
                   include_images=False)
    assert r.status_code == 200, r.text


def preflight(client, origin: str):
    return client.options(
        "/analyze",
        headers={"Origin": origin, "Access-Control-Request-Method": "POST"},
    )


def test_cors_allows_configured_origin(client):
    r = preflight(client, "http://localhost:5173")
    assert r.status_code == 200
    assert r.headers["access-control-allow-origin"] == "http://localhost:5173"


def test_cors_rejects_unknown_origin(client):
    r = preflight(client, "https://evil.example")
    assert "access-control-allow-origin" not in r.headers


def test_missing_file(client):
    assert client.post("/analyze").status_code == 422


def test_empty_file(client):
    assert post_image(client, b"").status_code == 400


def test_not_an_image(client):
    r = post_image(client, b"definitely not an image", "notes.png", "image/png")
    assert r.status_code == 415


def test_unsupported_image_format(client):
    buf = io.BytesIO()
    Image.new("RGB", (300, 300), (200, 50, 50)).save(buf, format="GIF")
    r = post_image(client, buf.getvalue(), "fundus.gif", "image/gif")
    assert r.status_code == 415


def test_image_too_small(client):
    r = post_image(client, encode(synthetic_fundus(32), ".png"))
    assert r.status_code == 422


def test_file_too_large(client):
    r = post_image(client, PNG_MAGIC + b"\0" * config.MAX_UPLOAD_BYTES)
    assert r.status_code == 413
