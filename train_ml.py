import tensorflow as tf
from tensorflow.keras import layers, models
import cv2
import numpy as np
import os
import json
import pandas as pd
from sklearn.metrics import classification_report

# ========== CONFIG ==========
IMG_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 15
AUTOTUNE = tf.data.AUTOTUNE

# ========== DATA DIR ==========
LEAF_DATASET_DIR = r"C:\Users\ASUS\Downloads\HM_XLAS\data"

# ========== FUNCT: XỬ LÝ ẢNH ==========
def preprocess_and_extract_leaf_cv(img_path):
    img = cv2.imread(img_path)
    if img is None:
        return None
    img = cv2.resize(img, IMG_SIZE)

    try:
        mask = np.zeros(img.shape[:2], np.uint8)
        bgdModel = np.zeros((1, 65), np.float64)
        fgdModel = np.zeros((1, 65), np.float64)
        rect = (10, 10, IMG_SIZE[0]-20, IMG_SIZE[1]-20)
        cv2.grabCut(img, mask, rect, bgdModel, fgdModel, 5, cv2.GC_INIT_WITH_RECT)
        mask2 = np.where((mask==2)|(mask==0), 0, 1).astype('uint8')
        leaf = img * mask2[:, :, np.newaxis]
    except:
        leaf = img

    leaf = cv2.GaussianBlur(leaf, (3,3), 0)
    sharpen_kernel = np.array([[0,-1,0], [-1,5,-1], [0,-1,0]])
    leaf = cv2.filter2D(leaf, -1, sharpen_kernel)

    lab = cv2.cvtColor(leaf, cv2.COLOR_BGR2LAB)
    l,a,b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8,8))
    cl = clahe.apply(l)
    lab_enh = cv2.merge((cl,a,b))
    leaf = cv2.cvtColor(lab_enh, cv2.COLOR_LAB2BGR)

    leaf = leaf.astype("float32") / 255.0
    return leaf

# ========== FUNCT: TẠO DATASET ==========
def load_preprocessed_dataset(folder_path):
    images, labels = [], []

    # Chỉ lấy folder class
    class_names = sorted([d for d in os.listdir(folder_path)
                          if os.path.isdir(os.path.join(folder_path, d))])
    class_dict = {name: i for i, name in enumerate(class_names)}

    for cls in class_names:
        cls_folder = os.path.join(folder_path, cls)

        for fname in os.listdir(cls_folder):
            fpath = os.path.join(cls_folder, fname)

            print("Loading:", fpath)   # 👈 IN TẠI ĐÂY

            leaf_img = preprocess_and_extract_leaf_cv(fpath)
            if leaf_img is not None:
                images.append(leaf_img)
                labels.append(class_dict[cls])

    images = np.array(images, dtype=np.float32)
    labels = np.array(labels, dtype=np.int32)

    return images, labels, class_names


# ========== LOAD DATA ==========
train_X, train_y, leaf_classes = load_preprocessed_dataset(os.path.join(LEAF_DATASET_DIR, "train"))
val_X, val_y, _ = load_preprocessed_dataset(os.path.join(LEAF_DATASET_DIR, "val"))


# ========== TF DATASET ==========
train_ds = tf.data.Dataset.from_tensor_slices((train_X, train_y)).shuffle(300).batch(BATCH_SIZE).prefetch(AUTOTUNE)
val_ds = tf.data.Dataset.from_tensor_slices((val_X, val_y)).batch(BATCH_SIZE).prefetch(AUTOTUNE)

# ========== BUILD MODEL ==========
if len(leaf_classes) == 2:
    leaf_model = models.Sequential([
        layers.Input(shape=(*IMG_SIZE, 3)),
        layers.Conv2D(32,3,activation="relu"), layers.MaxPooling2D(),
        layers.Conv2D(64,3,activation="relu"), layers.MaxPooling2D(),
        layers.Conv2D(128,3,activation="relu"), layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dense(1, activation="sigmoid")
    ])
    loss_fn = "binary_crossentropy"
else:
    leaf_model = models.Sequential([
        layers.Input(shape=(*IMG_SIZE, 3)),
        layers.Conv2D(32,3,activation="relu"), layers.MaxPooling2D(),
        layers.Conv2D(64,3,activation="relu"), layers.MaxPooling2D(),
        layers.Conv2D(128,3,activation="relu"), layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dense(len(leaf_classes), activation="softmax")
    ])
    loss_fn = "sparse_categorical_crossentropy"

leaf_model.compile(optimizer="adam", loss=loss_fn, metrics=["accuracy"])

# ========== TRAIN ==========
history = leaf_model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, verbose=1)

# ========== SAVE METRICS ==========
df = pd.DataFrame(history.history)
df.to_csv("training_metrics.csv", index=False)

# ========== SAVE CLASS NAMES ==========
with open("leaf_classes.json", "w") as f:
    json.dump(leaf_classes, f)

# ========== SAVE MODEL ==========
leaf_model.save("leaf_model.h5")

# ========== EXTRA METRICS ==========
y_pred = leaf_model.predict(val_X)
y_pred_classes = np.argmax(y_pred, axis=1) if len(leaf_classes) > 2 else (y_pred > 0.5).astype("int32").flatten()

report = classification_report(val_y, y_pred_classes, target_names=leaf_classes, digits=4)
with open("training_report.txt", "w", encoding="utf-8") as f:
    f.write("=== Training Report ===\n")
    f.write(report)

print("✅ Training xong, đã lưu model (.h5), class names (.json), metrics (.csv) và report (.txt)")