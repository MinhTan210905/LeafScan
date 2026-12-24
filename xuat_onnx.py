"""Đổi leaf_model.h5 sang leaf_model.onnx để trang web chạy không cần TensorFlow.

    python xuat_onnx.py     # chạy sau train_ml.py
"""
import os

import numpy as np
import onnxruntime as ort
import tensorflow as tf

from xlas import IMG_SIZE, preprocess, read_image, to_input

SAMPLES = os.path.join("public", "static", "samples")

model = tf.keras.models.load_model("leaf_model.h5", compile=False)
model.export("leaf_model.onnx", format="onnx", verbose=False,
             input_signature=[tf.keras.InputSpec(shape=(None, *IMG_SIZE, 3), dtype="float32")])

# Hai bản phải cho cùng kết quả trên ảnh mẫu
session = ort.InferenceSession("leaf_model.onnx", providers=["CPUExecutionProvider"])
photos = [read_image(os.path.join(SAMPLES, name)) for name in sorted(os.listdir(SAMPLES))]
x = np.stack([to_input(preprocess(img)[2]) for img in photos])
gap = np.abs(model.predict(x, verbose=0) - session.run(None, {session.get_inputs()[0].name: x})[0]).max()
print(f"Lệch nhiều nhất giữa hai bản: {gap:.1e}")
if gap > 1e-4:
    raise SystemExit("Bản ONNX không khớp, đừng dùng.")
