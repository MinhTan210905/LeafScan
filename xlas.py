"""Xử lý ảnh lá: tách nền bằng HSV rồi tăng tương phản bằng CLAHE.

Chạy cho cả bộ dữ liệu:
    python xlas.py --data data --out data_xu_ly

Ảnh gốc được giữ nguyên, ảnh đã xử lý nằm trong thư mục --out.
leaf_app.py dùng lại đúng các hàm ở đây, nên ảnh người dùng gửi lên
được xử lý giống hệt ảnh lúc huấn luyện.
"""
import argparse
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

# ========== CONFIG ==========
HSV_LOWER = np.array([15, 20, 20])
HSV_UPPER = np.array([100, 255, 255])
CLAHE_CLIP = 2.0
CLAHE_TILE = (8, 8)
WORK_SIZE = 256          # cỡ ảnh trong bộ dữ liệu
IMG_SIZE = (128, 128)    # cỡ ảnh đưa vào CNN
IMG_EXT = (".jpg", ".jpeg", ".png")
FILL_LESIONS = False     # True: giữ lại vết bệnh màu nâu nằm bên trong lá


# ========== BƯỚC 1: TÁCH NỀN ==========
def fill_lesions(mask):
    """Vết bệnh nâu có Hue dưới 15 nên bị ngưỡng HSV coi là nền, để lại lỗ
    trên lá. Nối các khe nhỏ rồi tô kín phần nằm trong đường viền lá."""
    side = max(3, round(max(mask.shape) * 0.05)) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side))
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    big = [c for c in contours if cv2.contourArea(c) > 0.005 * mask.size]
    if not big:
        return mask
    return cv2.drawContours(np.zeros_like(mask), big, -1, 255, cv2.FILLED)


def remove_background(img, fill=None):
    """Trả về (mask, ảnh đã tách nền). Mask: 255 là lá, 0 là nền."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, HSV_LOWER, HSV_UPPER)
    if FILL_LESIONS if fill is None else fill:
        mask = fill_lesions(mask)
    return mask, cv2.bitwise_and(img, img, mask=mask)


# ========== BƯỚC 2: TĂNG TƯƠNG PHẢN ==========
def enhance_contrast(masked, mask):
    """CLAHE trên kênh L, chỉ thay các điểm ảnh thuộc lá."""
    l, a, b = cv2.split(cv2.cvtColor(masked, cv2.COLOR_BGR2LAB))
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_TILE)
    l_enhanced = clahe.apply(l)

    l_output = l.copy()
    mask_bool = mask > 0
    l_output[mask_bool] = l_enhanced[mask_bool]
    return cv2.cvtColor(cv2.merge((l_output, a, b)), cv2.COLOR_LAB2BGR)


def preprocess(img):
    """Chạy cả hai bước. Trả về (mask, ảnh tách nền, ảnh sau CLAHE)."""
    mask, masked = remove_background(img)
    return mask, masked, enhance_contrast(masked, mask)


# ========== ẢNH NGƯỜI DÙNG GỬI LÊN ==========
def fit_square(img, size=WORK_SIZE):
    """Thu ảnh về khung vuông, phần thiếu để màu đen (đen được coi là nền)."""
    h, w = img.shape[:2]
    scale = size / max(h, w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    canvas = np.zeros((size, size, 3), np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=interp)
    return canvas


def to_input(img):
    """Resize 128x128 và đưa về [0, 1] để vào CNN."""
    return cv2.resize(img, IMG_SIZE).astype("float32") / 255.0


# ========== CHẠY CẢ BỘ DỮ LIỆU ==========
def read_image(path):
    # np.fromfile để đọc được đường dẫn có dấu tiếng Việt trên Windows
    data = np.fromfile(path, np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def write_image(path, img):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if ok:
        buf.tofile(path)
    return ok


def _process_file(src, dst):
    img = read_image(src)
    return img is not None and write_image(dst, preprocess(img)[2])


def process_dataset(data_dir, out_dir):
    jobs = []
    for split in ("train", "val", "test"):
        split_dir = os.path.join(data_dir, split)
        if not os.path.isdir(split_dir):
            continue
        for cls in sorted(os.listdir(split_dir)):
            src_dir = os.path.join(split_dir, cls)
            if not os.path.isdir(src_dir):
                continue
            dst_dir = os.path.join(out_dir, split, cls)
            os.makedirs(dst_dir, exist_ok=True)
            for fname in sorted(os.listdir(src_dir)):
                name, ext = os.path.splitext(fname)
                # bỏ file lạ và ảnh _aug cũ, taothemdata.py sẽ tạo lại
                if ext.lower() not in IMG_EXT or "_aug" in name:
                    continue
                jobs.append((os.path.join(src_dir, fname), os.path.join(dst_dir, name + ".jpg")))

    if len({dst for _, dst in jobs}) != len(jobs):
        raise SystemExit("Có hai ảnh trùng tên khác đuôi trong cùng một lớp, hãy đổi tên trước.")

    with ThreadPoolExecutor() as pool:
        done = sum(pool.map(lambda job: _process_file(*job), jobs))
    print(f"Đã xử lý {done}/{len(jobs)} ảnh, lưu ở {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tách nền HSV và CLAHE cho bộ ảnh lá")
    parser.add_argument("--data", default="data", help="thư mục có train/ val/ test/")
    parser.add_argument("--out", default="data_xu_ly", help="nơi lưu ảnh đã xử lý")
    args = parser.parse_args()
    process_dataset(args.data, args.out)
