import argparse
import base64
import json
import os

import cv2
import numpy as np
import onnxruntime as ort
from flask import Flask, jsonify, render_template, request

from xlas import fit_square, preprocess, to_input

# public/static để Vercel phát thẳng CSS, JS, ảnh mà không phải chạy Python
app = Flask(__name__, static_folder="public/static", static_url_path="/static")
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max

# ========== CONFIG ==========
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MIN_CONFIDENCE = 0.6    # dưới mức này thì báo là chưa chắc
MIN_LEAF_AREA = 0.05    # vùng lá dưới 5% ảnh thì coi như không thấy lá


def read_json(name, default=None):
    path = os.path.join(BASE_DIR, name)
    if not os.path.exists(path):
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ========== LOAD MODEL ==========
disease_model = None
classes = read_json("leaf_classes.json", [])
DISEASE_INFO = read_json("disease_info.json", {})


def load_model():
    """leaf_model.onnx là leaf_model.h5 đổi định dạng (xuat_onnx.py), chạy không cần TensorFlow."""
    global disease_model
    try:
        disease_model = ort.InferenceSession(os.path.join(BASE_DIR, "leaf_model.onnx"),
                                             providers=["CPUExecutionProvider"])
        print(f"[SUCCESS] Model loaded | {len(classes)} classes")
    except Exception as e:
        print(f"[ERROR] Load model error: {e}")


def predict_proba(leaf):
    x = to_input(leaf)[np.newaxis]
    return disease_model.run(None, {disease_model.get_inputs()[0].name: x})[0][0]


load_model()


# ========== SỐ ĐO TRÊN TẬP TEST ==========
def label_of(class_name):
    """Potato___Late_blight -> Khoai tây, mốc sương (úa muộn)"""
    info = DISEASE_INFO.get(class_name)
    if not info:
        return class_name
    return f"{info['crop']}, {info['name'][0].lower()}{info['name'][1:]}"


def build_model_card():
    """Lấy số từ test_results.json, không ghi cứng số nào vào trang."""
    results = read_json("test_results.json")
    if not results:
        return None
    test = results["test"]
    rows = []
    for i, name in enumerate(test["classes"]):
        counts = test["confusion_matrix"][i]
        total, right = sum(counts), counts[i]
        others = [(n, j) for j, n in enumerate(counts) if j != i and n]
        worst = max(others) if others else None
        rows.append({
            "label": label_of(name),
            "right": right,
            "total": total,
            "percent": 100 * right / total if total else 0,
            "confused": f"{label_of(test['classes'][worst[1]])} ({worst[0]})" if worst else "",
        })
    rows.sort(key=lambda r: r["percent"])
    return {**results, "test": test, "rows": rows, "comparison": read_json("comparison.json")}


@app.template_filter("vn")
def vn_number(value, digits=0):
    """1234.5 -> 1.234,5 theo cách viết số tiếng Việt"""
    text = f"{value:,.{digits}f}"
    return text.replace(",", " ").replace(".", ",").replace(" ", ".")


# ========== ẢNH ==========
def to_data_url(img):
    _, buffer = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return "data:image/jpeg;base64," + base64.b64encode(buffer).decode('ascii')


def error(message, status=400):
    return jsonify({"success": False, "error": message}), status


# ========== ROUTES ==========
@app.route('/')
def index():
    return render_template('index.html', card=build_model_card(),
                           samples=read_json("samples.json", []),
                           num_classes=len(classes))


@app.route('/predict', methods=['POST'])
def predict():
    if disease_model is None:
        return error("Chưa nạp được mô hình. Xem lại file leaf_model.onnx.", 500)

    file = request.files.get('file')
    if file is None or file.filename == '':
        return error("Bạn chưa chọn ảnh.")

    data = np.frombuffer(file.read(), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if img is None:
        return error("Không đọc được ảnh này. Thử một ảnh JPG hoặc PNG khác.")

    try:
        original = fit_square(img)
        mask, masked, enhanced = preprocess(original)
        leaf_area = float((mask > 0).mean())
        proba = predict_proba(enhanced)
    except Exception as e:
        app.logger.exception("Predict error: %s", e)
        return error("Có lỗi khi phân tích ảnh. Bạn thử lại nhé.", 500)

    top_predictions = []
    for i in np.argsort(proba)[::-1][:5]:
        info = DISEASE_INFO.get(classes[i], {})
        top_predictions.append({
            "class": classes[i],
            "crop": info.get("crop", ""),
            "name": info.get("name", classes[i]),
            "label": label_of(classes[i]),
            "confidence": float(proba[i]),
        })

    best = top_predictions[0]
    info = DISEASE_INFO.get(best["class"], {})
    return jsonify({
        "success": True,
        "prediction": {
            **best,
            "en": info.get("en", ""),
            "healthy": info.get("healthy", False),
            "signs": info.get("signs", ""),
            "actions": info.get("actions", []),
            "uncertain": best["confidence"] < MIN_CONFIDENCE,
            "no_leaf": leaf_area < MIN_LEAF_AREA,
        },
        "top_predictions": top_predictions,
        "images": {
            "original": to_data_url(original),
            "mask": to_data_url(mask),
            "masked": to_data_url(masked),
            "enhanced": to_data_url(enhanced),
        },
    })


@app.errorhandler(413)
def too_large(_):
    return error("Ảnh nặng quá 16 MB. Bạn thu nhỏ rồi gửi lại nhé.", 413)


@app.route('/health')
def health():
    return jsonify({
        "status": "ok",
        "model_loaded": disease_model is not None,
        "num_classes": len(classes),
    })


# ========== RUN ==========
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Trang web LeafScan")
    parser.add_argument("--lan", action="store_true", help="cho điện thoại cùng Wi-Fi mở được trang")
    args = parser.parse_args()
    print("Mở http://localhost:5000" + (" hoặc địa chỉ IP của máy này, cổng 5000" if args.lan else ""))
    app.run(host='0.0.0.0' if args.lan else '127.0.0.1', port=5000)
