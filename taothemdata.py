"""Tăng cường dữ liệu cho hai lớp ít ảnh nhất trong tập train.

    python taothemdata.py --train data_xu_ly/train

Mỗi ảnh gốc sinh thêm 5 ảnh, mỗi ảnh dùng một kỹ thuật chọn ngẫu nhiên
trong 9 kỹ thuật. Tên file có đuôi _aug0 ... _aug4.
"""
import argparse
import os
import random

import cv2
import numpy as np

from xlas import IMG_EXT, read_image, write_image

# ========== CONFIG ==========
TARGET_CLASSES = ["Potato___healthy", "Tomato__Tomato_mosaic_virus"]
AUG_PER_IMAGE = 5
SEED = 42


# ========== 9 KỸ THUẬT ==========
def _warp(img, matrix):
    h, w = img.shape[:2]
    return cv2.warpAffine(img, np.float32(matrix), (w, h))


def flip_horizontal(img):
    return cv2.flip(img, 1)


def flip_vertical(img):
    return cv2.flip(img, 0)


def rotate(img):
    h, w = img.shape[:2]
    return _warp(img, cv2.getRotationMatrix2D((w // 2, h // 2), random.choice([-30, -15, 15, 30]), 1))


def zoom(img):
    h, w = img.shape[:2]
    return _warp(img, cv2.getRotationMatrix2D((w // 2, h // 2), 0, 1.1))


def shift(img):
    return _warp(img, [[1, 0, random.randint(-10, 10)], [0, 1, random.randint(-10, 10)]])


def brightness_contrast(img):
    alpha = random.uniform(0.8, 1.2)
    beta = random.randint(-30, 30)
    return np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)


def hue_shift(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.int16)
    hsv[..., 0] = (hsv[..., 0] + random.randint(-15, 15)) % 180
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def saturation(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * random.uniform(0.8, 1.2), 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def gaussian_noise(img):
    # Cộng trên số thực rồi mới ép về uint8. Nếu ép nhiễu âm sang uint8 trước,
    # -5 thành 251 và ảnh bị trắng xóa.
    noise = np.random.normal(0, 10, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


GEOMETRIC = [flip_horizontal, flip_vertical, rotate, zoom, shift]
PHOTOMETRIC = [brightness_contrast, hue_shift, saturation, gaussian_noise]


def augment(img, count=AUG_PER_IMAGE):
    """Chọn ngẫu nhiên `count` kỹ thuật khác nhau, mỗi kỹ thuật cho một ảnh."""
    results = []
    for technique in random.sample(GEOMETRIC + PHOTOMETRIC, count):
        out = technique(img)
        if technique in PHOTOMETRIC:
            out[img.max(axis=2) < 12] = 0  # nền đen vẫn là nền đen
        results.append(out)
    return results


def main(train_dir):
    random.seed(SEED)
    np.random.seed(SEED)
    for cls in TARGET_CLASSES:
        folder = os.path.join(train_dir, cls)
        originals = sorted(f for f in os.listdir(folder)
                           if f.lower().endswith(IMG_EXT) and "_aug" not in f)
        for fname in originals:
            img = read_image(os.path.join(folder, fname))
            name = os.path.splitext(fname)[0]
            for i, out in enumerate(augment(img)):
                write_image(os.path.join(folder, f"{name}_aug{i}.jpg"), out)
        print(f"{cls}: {len(originals)} ảnh gốc, thêm {len(originals) * AUG_PER_IMAGE} ảnh")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tăng cường dữ liệu cho lớp ít ảnh")
    parser.add_argument("--train", default=os.path.join("data_xu_ly", "train"))
    main(parser.parse_args().train)
