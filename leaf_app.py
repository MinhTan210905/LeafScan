import os
import json
import numpy as np
import cv2
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
import base64
import tensorflow as tf

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max
app.config['UPLOAD_FOLDER'] = 'uploads'

os.makedirs('uploads', exist_ok=True)

# ========== CONFIG ==========
IMG_SIZE = (128, 128)
MODEL_DIR = os.path.dirname(os.path.abspath(__file__))

# ========== LOAD MODEL ==========
disease_model = None
classes = []

def load_model_and_classes():
    global disease_model, classes
    try:
        model_path = os.path.join(MODEL_DIR, "leaf_model.h5")
        classes_path = os.path.join(MODEL_DIR, "leaf_classes.json")
        disease_model = tf.keras.models.load_model(model_path)
        with open(classes_path, "r", encoding="utf-8") as f:
            classes = json.load(f)
        print(f"[SUCCESS] Model loaded | Classes: {classes}")
    except Exception as e:
        print(f"[ERROR] Load model error: {e}")

# ========== PREPROCESS ==========
def preprocess_image(img):
    img_resized = cv2.resize(img, IMG_SIZE)

    try:
        mask = np.zeros(img_resized.shape[:2], np.uint8)
        bgdModel = np.zeros((1, 65), np.float64)
        fgdModel = np.zeros((1, 65), np.float64)
        rect = (10, 10, IMG_SIZE[0] - 20, IMG_SIZE[1] - 20)
        cv2.grabCut(img_resized, mask, rect, bgdModel, fgdModel, 5, cv2.GC_INIT_WITH_RECT)
        mask2 = np.where((mask == 2) | (mask == 0), 0, 1).astype('uint8')
        leaf = img_resized * mask2[:, :, np.newaxis]
    except:
        leaf = img_resized

    leaf = cv2.GaussianBlur(leaf, (3, 3), 0)
    sharpen_kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    leaf = cv2.filter2D(leaf, -1, sharpen_kernel)

    lab = cv2.cvtColor(leaf, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    lab_enh = cv2.merge((cl, a, b))
    leaf = cv2.cvtColor(lab_enh, cv2.COLOR_LAB2BGR)

    leaf_float = leaf.astype("float32") / 255.0
    return leaf_float, leaf

def img_to_base64(img_array):
    """Convert numpy image to base64 string for frontend display"""
    if img_array.dtype != np.uint8:
        img_array = (img_array * 255).astype(np.uint8)
    _, buffer = cv2.imencode('.jpg', img_array)
    return base64.b64encode(buffer).decode('utf-8')

# ========== DISEASE INFO ==========
DISEASE_INFO = {
    "healthy": {
        "icon": "🌿",
        "color": "#22c55e",
        "advice": "Lá cây khỏe mạnh! Tiếp tục chăm sóc tốt.",
        "severity": "Bình thường"
    },
    "default": {
        "icon": "⚠️",
        "color": "#f59e0b",
        "advice": "Phát hiện bệnh. Hãy tham khảo chuyên gia nông nghiệp.",
        "severity": "Cần xử lý"
    }
}

def get_disease_info(class_name):
    name_lower = class_name.lower()
    if "healthy" in name_lower or "khoe" in name_lower:
        return DISEASE_INFO["healthy"]
    return DISEASE_INFO["default"]

# ========== ROUTES ==========
@app.route('/')
def index():
    return render_template('index.html', classes=classes)

@app.route('/predict', methods=['POST'])
def predict():
    if disease_model is None:
        return jsonify({"success": False, "error": "Model chưa được load"}), 500

    if 'file' not in request.files:
        return jsonify({"success": False, "error": "Không có file"}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({"success": False, "error": "Chưa chọn file"}), 400

    try:
        file_bytes = np.frombuffer(file.read(), np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if img is None:
            return jsonify({"success": False, "error": "Không đọc được ảnh"}), 400

        # Original image (RGB for display)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        original_b64 = img_to_base64(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))

        # Preprocess
        leaf_float, leaf_uint8 = preprocess_image(img)
        preprocessed_b64 = img_to_base64(leaf_uint8)

        # Predict
        X = np.expand_dims(leaf_float, axis=0)
        proba = disease_model.predict(X)[0]

        pred_idx = int(np.argmax(proba))
        pred_class = classes[pred_idx]
        confidence = float(proba[pred_idx])

        # Top predictions
        top_indices = np.argsort(proba)[::-1][:min(5, len(classes))]
        top_predictions = [
            {
                "class": classes[i],
                "class_display": classes[i].replace("_", " ").title(),
                "confidence": float(proba[i]),
                "percentage": round(float(proba[i]) * 100, 2)
            }
            for i in top_indices
        ]

        disease_info = get_disease_info(pred_class)

        return jsonify({
            "success": True,
            "prediction": {
                "class": pred_class,
                "class_display": pred_class.replace("_", " ").title(),
                "confidence": confidence,
                "percentage": round(confidence * 100, 2),
                "icon": disease_info["icon"],
                "color": disease_info["color"],
                "advice": disease_info["advice"],
                "severity": disease_info["severity"]
            },
            "top_predictions": top_predictions,
            "images": {
                "original": original_b64,
                "preprocessed": preprocessed_b64
            }
        })

    except Exception as e:
        print(f"❌ Predict error: {e}")
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/health')
def health():
    return jsonify({
        "status": "ok",
        "model_loaded": disease_model is not None,
        "num_classes": len(classes),
        "classes": classes
    })

# ========== RUN ==========
if __name__ == '__main__':
    load_model_and_classes()
    print("\n" + "=" * 50)
    print("LEAF DISEASE CLASSIFIER")
    print("=" * 50)
    print(f"http://localhost:5000")
    print("=" * 50 + "\n")
    app.run(debug=True, host='0.0.0.0', port=5000)