"""Chạy: python -m pytest tests"""
import io
import json
import os
import random
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import taothemdata  # noqa: E402
import xlas  # noqa: E402

SAMPLES = os.path.join(ROOT, "static", "samples")


def leaf_on_purple():
    """Hình tròn xanh lá trên nền tím xám, giống tấm nền của bộ dữ liệu."""
    img = np.full((256, 256, 3), (170, 150, 165), np.uint8)
    cv2.circle(img, (128, 128), 70, (60, 140, 60), -1)
    return img


def test_background_becomes_black_and_leaf_stays():
    mask, masked, enhanced = xlas.preprocess(leaf_on_purple())
    assert mask[128, 128] == 255 and mask[5, 5] == 0
    assert masked[5, 5].tolist() == [0, 0, 0]
    assert enhanced[5, 5].max() == 0 and enhanced[128, 128].max() > 0


def test_fit_square_keeps_whole_photo():
    out = xlas.fit_square(np.full((300, 900, 3), 200, np.uint8))
    assert out.shape == (256, 256, 3)
    assert out[128].min() == 200 and out[0].max() == 0


def test_model_input_shape_and_range():
    x = xlas.to_input(leaf_on_purple())
    assert x.shape == (128, 128, 3) and x.dtype == np.float32
    assert 0 <= x.min() and x.max() <= 1


def test_augment_gives_five_images_with_black_background():
    random.seed(0)
    np.random.seed(0)
    enhanced = xlas.preprocess(leaf_on_purple())[2]
    for _ in range(20):
        images = taothemdata.augment(enhanced)
        assert len(images) == 5
        assert all(im.shape == enhanced.shape and im[2, 2].max() == 0 for im in images)


def test_noise_does_not_whiten_image():
    np.random.seed(0)
    img = np.full((64, 64, 3), 100, np.uint8)
    assert abs(float(taothemdata.gaussian_noise(img).mean()) - 100) < 2


def test_app_predicts_sample_and_rejects_bad_file():
    import leaf_app
    leaf_app.load_model()
    client = leaf_app.app.test_client()
    assert client.get("/").status_code == 200

    with open(os.path.join(SAMPLES, "la-1.jpg"), "rb") as f:
        r = client.post("/predict", data={"file": (io.BytesIO(f.read()), "la.jpg")})
    body = r.get_json()
    assert body["success"] and body["prediction"]["class"] in leaf_app.classes
    assert set(body["images"]) == {"original", "mask", "masked", "enhanced"}

    r = client.post("/predict", data={"file": (io.BytesIO(b"khong phai anh"), "a.jpg")})
    assert r.status_code == 400 and not r.get_json()["success"]


def test_every_class_has_info():
    with open(os.path.join(ROOT, "leaf_classes.json"), encoding="utf-8") as f:
        classes = json.load(f)
    with open(os.path.join(ROOT, "disease_info.json"), encoding="utf-8") as f:
        info = json.load(f)
    assert set(classes) == set(info)
