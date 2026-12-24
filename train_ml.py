"""Huấn luyện CNN nhận diện bệnh lá cây rồi đo trên tập test.

    python xlas.py --data data --out data_xu_ly
    python taothemdata.py --train data_xu_ly/train
    python train_ml.py --model bao_cao       # đúng kiến trúc trong báo cáo, lưu ở bao_cao/
    python train_ml.py --model cai_tien      # bản leaf_app.py đang dùng, lưu ở thư mục gốc
"""
import argparse
import json
import os

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from tensorflow.keras import layers, models

from xlas import IMG_EXT, IMG_SIZE, read_image

# ========== CONFIG ==========
BATCH_SIZE = 32
EPOCHS = 15             # bản báo cáo, dừng sớm khi val loss không giảm
PATIENCE = 3
EPOCHS_IMPROVED = 12    # bản cải tiến, tốc độ học giảm dần về 0
SEED = 42
AUTOTUNE = tf.data.AUTOTUNE


# ========== ĐỌC DỮ LIỆU ==========
def load_split(data_dir, split):
    folder = os.path.join(data_dir, split)
    class_names = sorted(d for d in os.listdir(folder)
                         if os.path.isdir(os.path.join(folder, d)))
    images, labels = [], []
    for i, cls in enumerate(class_names):
        for fname in sorted(os.listdir(os.path.join(folder, cls))):
            if not fname.lower().endswith(IMG_EXT):
                continue
            img = read_image(os.path.join(folder, cls, fname))
            if img is not None:
                images.append(cv2.resize(img, IMG_SIZE))
                labels.append(i)
    print(f"{split}: {len(images)} ảnh, {len(class_names)} lớp")
    return np.array(images, np.uint8), np.array(labels, np.int32), class_names


def random_flip_rotate(images, labels):
    """Lật và xoay 90 độ ngẫu nhiên. Lá nằm hướng nào cũng vẫn là bệnh đó."""
    images = tf.image.random_flip_left_right(images)
    images = tf.image.random_flip_up_down(images)
    images = tf.image.rot90(images, tf.random.uniform([], 0, 4, tf.int32))
    images = tf.image.random_brightness(images, 0.1)
    images = tf.image.random_contrast(images, 0.85, 1.15)
    return tf.clip_by_value(images, 0.0, 1.0), labels


def make_dataset(images, labels, training=False, augment=False):
    ds = tf.data.Dataset.from_tensor_slices((images, labels))
    if training:
        # Ảnh được đọc theo từng lớp, nên phải trộn trên TOÀN BỘ tập train.
        # shuffle(300) chỉ trộn trong 300 ảnh kề nhau: mỗi batch gần như chỉ có
        # một lớp và mô hình quên sạch các lớp trước.
        ds = ds.shuffle(len(images), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.batch(BATCH_SIZE)
    ds = ds.map(lambda x, y: (tf.cast(x, tf.float32) / 255.0, y), AUTOTUNE)
    if augment:
        ds = ds.map(random_flip_rotate, AUTOTUNE)
    return ds.prefetch(AUTOTUNE)


# ========== MÔ HÌNH ==========
def build_report_model(num_classes):
    """Đúng Hình 7 và Bảng 1 trong báo cáo."""
    return models.Sequential([
        layers.Input(shape=(*IMG_SIZE, 3)),
        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(128, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation="softmax"),
    ])


def build_improved_model(num_classes):
    """Vẫn học từ đầu, thêm một khối tích chập và BatchNorm. Thay Flatten bằng
    trung bình toàn cục nên ít tham số hơn bản báo cáo khoảng 8 lần."""
    stack = [layers.Input(shape=(*IMG_SIZE, 3))]
    for filters in (32, 64, 128, 256):
        stack += [
            layers.Conv2D(filters, (3, 3), padding="same", use_bias=False),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.MaxPooling2D((2, 2)),
        ]
    stack += [
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation="softmax"),
    ]
    return models.Sequential(stack)


# ========== ĐÁNH GIÁ ==========
def evaluate(model, images, labels, class_names):
    proba = model.predict(make_dataset(images, labels), verbose=0)
    pred = proba.argmax(axis=1)
    report = classification_report(labels, pred, target_names=class_names,
                                   output_dict=True, zero_division=0)
    text = classification_report(labels, pred, target_names=class_names,
                                 digits=4, zero_division=0)
    true_proba = np.clip(proba[np.arange(len(labels)), labels], 1e-7, 1)
    summary = {
        "images": int(len(labels)),
        "correct": int((pred == labels).sum()),
        "accuracy": float((pred == labels).mean()),
        "loss": float(-np.log(true_proba).mean()),
        "precision": report["macro avg"]["precision"],
        "recall": report["macro avg"]["recall"],
        "f1": report["macro avg"]["f1-score"],
        "auc": float(roc_auc_score(labels, proba, multi_class="ovr", average="macro")),
        "classes": class_names,
        "per_class": [report[c] for c in class_names],
        "confusion_matrix": confusion_matrix(labels, pred).tolist(),
    }
    return summary, text


# ========== CHẠY ==========
def main(data_dir, kind, epochs, out_dir):
    tf.keras.utils.set_random_seed(SEED)
    os.makedirs(out_dir, exist_ok=True)

    train_X, train_y, classes = load_split(data_dir, "train")
    val_X, val_y, val_classes = load_split(data_dir, "val")
    test_X, test_y, test_classes = load_split(data_dir, "test")
    if not classes == val_classes == test_classes:
        raise SystemExit("train, val và test phải có cùng tên các lớp.")

    improved = kind == "cai_tien"
    train_ds = make_dataset(train_X, train_y, training=True, augment=improved)
    if improved:
        epochs = epochs or EPOCHS_IMPROVED
        leaf_model = build_improved_model(len(classes))
        steps = epochs * -(-len(train_X) // BATCH_SIZE)
        optimizer = tf.keras.optimizers.Adam(tf.keras.optimizers.schedules.CosineDecay(2e-3, steps))
        patience = epochs
    else:
        epochs = epochs or EPOCHS
        leaf_model = build_report_model(len(classes))
        optimizer = "adam"
        patience = PATIENCE
    leaf_model.compile(optimizer=optimizer, loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    leaf_model.summary()

    history = leaf_model.fit(
        train_ds,
        validation_data=make_dataset(val_X, val_y),
        epochs=epochs,
        callbacks=[tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=patience, restore_best_weights=True)],
        verbose=2,
    )
    best_epoch = int(np.argmin(history.history["val_loss"])) + 1

    # Tập test chỉ dùng sau khi đã chọn xong trọng số bằng tập val
    val_result, _ = evaluate(leaf_model, val_X, val_y, classes)
    test_result, report = evaluate(leaf_model, test_X, test_y, classes)

    def out(name):
        return os.path.join(out_dir, name)

    pd.DataFrame(history.history).to_csv(out("training_metrics.csv"), index=False)
    with open(out("leaf_classes.json"), "w") as f:
        json.dump(classes, f)
    with open(out("training_report.txt"), "w", encoding="utf-8") as f:
        f.write("=== Training Report (tập test) ===\n")
        f.write(report)
    with open(out("test_results.json"), "w", encoding="utf-8") as f:
        json.dump({
            "model": kind,
            "params": leaf_model.count_params(),
            "train_images": int(len(train_X)),
            "epochs_run": len(history.history["loss"]),
            "best_epoch": best_epoch,
            "val_accuracy": val_result["accuracy"],
            "test": test_result,
        }, f, ensure_ascii=False, indent=1)
    # Bỏ trạng thái của Adam, file nhẹ còn một phần ba mà dự đoán vẫn y hệt
    leaf_model.save(out("leaf_model.h5"), include_optimizer=False)

    print(report)
    print(f"Test accuracy: {test_result['accuracy']:.4f} "
          f"({test_result['correct']}/{test_result['images']})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Huấn luyện CNN nhận diện bệnh lá")
    parser.add_argument("--data", default="data_xu_ly")
    parser.add_argument("--model", choices=["cai_tien", "bao_cao"], default="cai_tien")
    parser.add_argument("--epochs", type=int, default=0, help="0: số epoch mặc định của từng bản")
    parser.add_argument("--out", default="", help="nơi lưu kết quả")
    args = parser.parse_args()
    main(args.data, args.model, args.epochs, args.out or ("bao_cao" if args.model == "bao_cao" else "."))
