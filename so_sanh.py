"""So sánh hai CNN tự xây với VGG16 và MobileNetV2 trên cùng tập test.

    python so_sanh.py --data data_xu_ly     # chạy sau khi đã train cả hai bản

Hai mô hình pretrained giữ nguyên trọng số ImageNet, chỉ học thêm lớp phân loại.
Đặc trưng được trích một lần rồi lưu lại, nên chạy được trên CPU.
"""
import argparse
import json
import os

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, roc_auc_score, roc_curve
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2, VGG16, mobilenet_v2, vgg16

from train_ml import BATCH_SIZE, EPOCHS, PATIENCE, SEED, load_split
from xlas import IMG_SIZE

OUR_MODELS = {
    "CNN cải tiến": "leaf_model.h5",
    "CNN theo báo cáo": os.path.join("bao_cao", "leaf_model.h5"),
}

# preprocess_input phải đi đúng cặp với mô hình và nhận ảnh RGB
BACKBONES = {
    "VGG16": (VGG16, vgg16.preprocess_input),
    "MobileNetV2": (MobileNetV2, mobilenet_v2.preprocess_input),
}


def score(labels, proba):
    report = classification_report(labels, proba.argmax(1), output_dict=True, zero_division=0)
    macro = report["macro avg"]
    # ROC trung bình macro: nội suy từng lớp lên cùng một trục FPR
    grid = np.linspace(0, 1, 101)
    tpr = np.zeros_like(grid)
    for c in range(proba.shape[1]):
        fpr_c, tpr_c, _ = roc_curve(labels == c, proba[:, c])
        tpr += np.interp(grid, fpr_c, tpr_c)
    return {
        "accuracy": report["accuracy"],
        "precision": macro["precision"],
        "recall": macro["recall"],
        "f1": macro["f1-score"],
        "auc": float(roc_auc_score(labels, proba, multi_class="ovr", average="macro")),
        "roc": {"fpr": grid.round(3).tolist(), "tpr": (tpr / proba.shape[1]).round(4).tolist()},
    }


def train_backbone(name, splits, num_classes):
    build, prep = BACKBONES[name]
    base = build(include_top=False, weights="imagenet", input_shape=(*IMG_SIZE, 3), pooling="avg")
    base.trainable = False

    def features(images):
        ds = tf.data.Dataset.from_tensor_slices(images).batch(64)
        ds = ds.map(lambda x: prep(tf.cast(x[..., ::-1], tf.float32)), tf.data.AUTOTUNE)
        return base.predict(ds.prefetch(2), verbose=2)

    feats = {split: features(images) for split, (images, _) in splits.items()}
    head = models.Sequential([
        layers.Input(shape=feats["train"].shape[1:]),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation="softmax"),
    ])
    head.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    head.fit(feats["train"], splits["train"][1], shuffle=True, batch_size=BATCH_SIZE,
             validation_data=(feats["val"], splits["val"][1]), epochs=EPOCHS * 2, verbose=2,
             callbacks=[tf.keras.callbacks.EarlyStopping(patience=PATIENCE, restore_best_weights=True)])
    result = score(splits["test"][1], head.predict(feats["test"], verbose=0))
    result["params"] = base.count_params() + head.count_params()
    return result


def main(data_dir):
    tf.keras.utils.set_random_seed(SEED)
    splits, classes = {}, []
    for split in ("train", "val", "test"):
        images, labels, classes = load_split(data_dir, split)
        splits[split] = (images, labels)

    test_X, test_y = splits["test"]
    results = {}
    for name, path in OUR_MODELS.items():
        cnn = tf.keras.models.load_model(path, compile=False)
        results[name] = score(test_y, cnn.predict(test_X.astype("float32") / 255.0, verbose=0))
        results[name]["params"] = cnn.count_params()
    for name in BACKBONES:
        results[name] = train_backbone(name, splits, len(classes))

    with open("comparison.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    for name, r in results.items():
        print(f"{name:18s} accuracy {r['accuracy']:.4f}  F1 {r['f1']:.4f}  AUC {r['auc']:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="So sánh CNN với VGG16 và MobileNetV2")
    parser.add_argument("--data", default="data_xu_ly")
    main(parser.parse_args().data)
