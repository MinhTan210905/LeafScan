# 🌿 LeafScan: Plant Disease Diagnostics (Nhận Diện Bệnh Trên Lá Cây)

*🇻🇳 Tiếng Việt bên dưới | 🇬🇧 English below*

---

## 🇻🇳 Tiếng Việt

### 📌 Tổng Quan
**LeafScan** nhận diện bệnh trên lá ớt chuông, khoai tây và cà chua từ một tấm ảnh. Ảnh được tách nền và tăng tương phản bằng OpenCV, rồi đưa vào một mạng nơ-ron tích chập (CNN) tự xây, không dùng mô hình có sẵn. Đây là đồ án môn Học máy và Xử lý ảnh số, Trường Đại học Sư phạm TP.HCM.

Hệ thống bao gồm:
- **Tiền xử lý ảnh (`xlas.py`):** Tách nền bằng ngưỡng màu HSV, tăng tương phản bằng CLAHE trên kênh L.
- **Tăng cường dữ liệu (`taothemdata.py`):** 9 kỹ thuật, chỉ áp dụng cho hai lớp ít ảnh nhất.
- **Mô hình CNN (`train_ml.py`):** Có hai bản, đều học từ đầu. `bao_cao` đúng kiến trúc trong báo cáo môn học. `cai_tien` thêm một khối tích chập, BatchNorm và lật xoay ảnh lúc huấn luyện.
- **Giao diện Web (`leaf_app.py`):** Flask, chạy trên máy cá nhân hoặc trên Vercel. Web dùng `leaf_model.onnx`, bản đổi định dạng của `leaf_model.h5`, nên không cần cài TensorFlow.

### 📊 Kết Quả
Đo trên 2.076 ảnh test không dùng lúc huấn luyện:

| Mô hình | Accuracy | F1 | AUC | Tham số |
| :-- | --: | --: | --: | --: |
| CNN cải tiến (ứng dụng đang dùng) | 94,85% | 94,51% | 0,9989 | 393.711 |
| CNN đúng theo báo cáo | 89,31% | 88,29% | 0,9937 | 3.306.575 |
| VGG16 (ImageNet, giữ nguyên) | 82,23% | 80,88% | 0,9878 | 14.782.287 |
| MobileNetV2 (ImageNet, giữ nguyên) | 90,08% | 88,88% | 0,9953 | 2.423.887 |

Số liệu từng lớp nằm trong `training_report.txt`, ma trận nhầm lẫn trong `test_results.json`.

Ảnh trong bộ dữ liệu chụp từng lá trên nền trơn. Với ảnh ngoài vườn có nhiều lá hoặc nhiều bóng, mô hình dễ sai hơn.

### 🚀 Tính Năng Chính
- 📷 Chọn ảnh, kéo thả, dán bằng Ctrl+V hoặc chụp thẳng bằng điện thoại.
- 🌱 Kéo thanh trượt để so ảnh gốc với ảnh đã xử lý, xem từng bước xử lý.
- 🧠 Cho biết mức chắc chắn, các khả năng khác và báo khi mô hình chưa chắc.
- 📝 Kèm dấu hiệu thường thấy và việc nên làm cho từng bệnh.

### ⚙️ Cài Đặt & Khởi Chạy
1. Cài đặt các thư viện cần thiết:
   ```bash
   pip install -r requirements.txt
   ```
2. Khởi chạy ứng dụng Web:
   ```bash
   python leaf_app.py
   ```
3. Truy cập vào trình duyệt web tại địa chỉ: `http://localhost:5000`

Muốn mở bằng điện thoại cùng Wi-Fi thì chạy `python leaf_app.py --lan`, rồi vào địa chỉ IP của máy tính, cổng 5000.

### 🔁 Huấn Luyện Lại
Tải bộ ảnh [PlantVillage trên Kaggle](https://www.kaggle.com/datasets/emmarex/plantdisease), chia thành `data/train`, `data/val`, `data/test` (70/20/10), mỗi lớp một thư mục. Sau đó chạy lần lượt:
```bash
pip install -r requirements-train.txt
python xlas.py --data data --out data_xu_ly
python taothemdata.py --train data_xu_ly/train
python train_ml.py --data data_xu_ly --model bao_cao
python train_ml.py --data data_xu_ly --model cai_tien
python xuat_onnx.py
python so_sanh.py --data data_xu_ly
```

---

## 🇬🇧 English

### 📌 Overview
**LeafScan** identifies diseases on bell pepper, potato and tomato leaves from a single photo. Images are segmented and contrast-enhanced with OpenCV, then classified by a Convolutional Neural Network (CNN) built from scratch, with no pretrained model. It is a course project for Machine Learning and Digital Image Processing at Ho Chi Minh City University of Education.

The system includes:
- **Image Preprocessing (`xlas.py`):** Background removal with HSV thresholds, CLAHE on the L channel.
- **Data Augmentation (`taothemdata.py`):** 9 techniques, applied only to the two smallest classes.
- **CNN Model (`train_ml.py`):** Two versions, both trained from scratch. `bao_cao` is the architecture in the course report. `cai_tien` adds one convolutional block, BatchNorm, and random flips and rotations during training.
- **Web Interface (`leaf_app.py`):** Flask, runs on your own machine or on Vercel. It uses `leaf_model.onnx`, converted from `leaf_model.h5`, so TensorFlow is not needed.

### 📊 Results
Measured on 2,076 test images that were not used for training:

| Model | Accuracy | F1 | AUC | Parameters |
| :-- | --: | --: | --: | --: |
| Improved CNN (used by the app) | 94.85% | 94.51% | 0.9989 | 393,711 |
| CNN as in the course report | 89.31% | 88.29% | 0.9937 | 3,306,575 |
| VGG16 (ImageNet, frozen) | 82.23% | 80.88% | 0.9878 | 14,782,287 |
| MobileNetV2 (ImageNet, frozen) | 90.08% | 88.88% | 0.9953 | 2,423,887 |

Per-class figures are in `training_report.txt`, the confusion matrix is in `test_results.json`.

The dataset shows single leaves on a plain background. Expect more mistakes on garden photos with many leaves or heavy shadows.

### 🚀 Core Features
- 📷 Pick, drag and drop, paste, or take a photo with your phone.
- 🌱 Slide between the original and the processed image, and see each processing step.
- 🧠 Shows the confidence score, other candidates, and a notice when the model is unsure.
- 📝 Lists common signs and next steps for each disease.

### ⚙️ Installation & Run
1. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Launch the web application:
   ```bash
   python leaf_app.py
   ```
3. Open your browser and navigate to: `http://localhost:5000`

To open it from a phone on the same Wi-Fi, run `python leaf_app.py --lan` and visit your computer's IP address on port 5000.

---

## 🧠 Model Architecture & Pipeline
- **Input:** 128x128 image (BGR, as read by OpenCV)
- **Layers (cai_tien):** Conv2D → BatchNorm → ReLU → MaxPooling (4 Blocks: 32, 64, 128, 256) → GlobalAveragePooling → Dropout 0.5 → Output (Softmax)
- **Layers (bao_cao):** Conv2D → ReLU → MaxPooling (3 Blocks: 32, 64, 128) → Flatten → Dense 128 → Dropout 0.5 → Output (Softmax)
- **Pipeline:** HSV mask (Segmentation) → CLAHE (Contrast) → Resize → Normalize (0-1).

## 📂 Project Structure
```text
LeafScan/
│
├── xlas.py (HSV + CLAHE preprocessing, shared by training and the web app)
├── taothemdata.py (Data augmentation)
├── train_ml.py (Training and test evaluation)
├── so_sanh.py (Comparison with VGG16 and MobileNetV2)
├── xuat_onnx.py (Converts leaf_model.h5 to leaf_model.onnx for the web app)
├── leaf_app.py (Flask Web Application)
├── app.py, vercel.json (Vercel entry point and settings)
├── templates/ and public/static/ (Web UI)
├── disease_info.json (Signs and next steps for each class)
├── leaf_model.h5 (Trained Model Weights, cai_tien)
├── leaf_model.onnx (Same model, used by the web app)
├── bao_cao/ (Weights and results of the model in the course report)
├── leaf_classes.json (Class labels map)
├── training_metrics.csv, training_report.txt, test_results.json, comparison.json (Results)
├── requirements.txt (Web app), requirements-train.txt (Training)
└── tests/ (python -m pytest tests)
```

## 📚 Nguồn / Sources
- Ảnh / Images: [PlantVillage](https://arxiv.org/abs/1511.08060) (Hughes & Salathé, 2015)
- Thông tin bệnh / Disease notes: [UMass](https://www.umass.edu/agriculture-food-environment/vegetable/fact-sheets/recognizing-tomato-blights), [UMN](https://extension.umn.edu/disease-management/bacterial-spot-tomato-and-pepper), [UConn](https://ipm.cahnr.uconn.edu/?p=2068), [UF/IFAS](https://ask.ifas.ufl.edu/publication/PP351/pdf), [NC State](https://content.ces.ncsu.edu/tomato-yellow-leaf-curl-virus), [WSU](https://hortsense.cahnrs.wsu.edu/fact-sheet/tomato-spider-mites/)

## 👨‍💻 Author
**Minh Tan**
- GitHub: [MinhTan210905](https://github.com/MinhTan210905)
