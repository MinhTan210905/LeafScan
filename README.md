# 🌿 LeafScan Pro: AI-Powered Plant Disease Diagnostics (Hệ Thống Chẩn Đoán Bệnh Lá Cây Bằng AI)

*🇻🇳 Tiếng Việt bên dưới | 🇬🇧 English below*

---

## 🇻🇳 Tiếng Việt

### 📌 Tổng Quan
**LeafScan Pro** là một ứng dụng Deep Learning gọn nhẹ, sử dụng Mạng Nơ-ron Tích chập (CNN) để phân loại và nhận diện các loại bệnh trên lá cây. Giao diện ứng dụng được thiết kế lại hoàn toàn theo phong cách **Premium Glassmorphism (kính mờ sang trọng)** để mang lại trải nghiệm người dùng hiện đại và đẳng cấp.

Hệ thống bao gồm:
- **Tiền xử lý ảnh (Image Preprocessing):** Sử dụng OpenCV để xử lý nhiễu, tăng độ tương phản (CLAHE) và làm nét ảnh.
- **Phân vùng lá (Leaf Segmentation):** Sử dụng thuật toán GrabCut để tách nền và chỉ lấy phần lá.
- **Mô hình CNN (Deep Learning):** Xây dựng bằng TensorFlow/Keras để huấn luyện nhận diện bệnh.
- **Giao diện Web (Flask):** UI hiện đại, hiệu ứng mượt mà.

### 🚀 Tính Năng Chính
- 📷 Nhận diện bệnh dựa trên ảnh chụp lá cây thực tế.
- 🌱 Cung cấp cái nhìn trực quan: hiển thị song song ảnh gốc và ảnh sau khi được tiền xử lý.
- 🧠 Đánh giá độ tin cậy (Confidence Score) cho top 5 dự đoán có khả năng nhất.
- 💅 Chế độ Dark Mode với hiệu ứng đổ bóng kính chuyên nghiệp.

### ⚙️ Cài Đặt & Khởi Chạy
1. Cài đặt các thư viện cần thiết:
   ```bash
   pip install tensorflow opencv-python numpy pandas scikit-learn flask
   ```
2. Khởi chạy ứng dụng Web:
   ```bash
   python leaf_app.py
   ```
3. Truy cập vào trình duyệt web tại địa chỉ: `http://localhost:5000`

---

## 🇬🇧 English

### 📌 Overview
**LeafScan Pro** is a Deep Learning application that utilizes a Convolutional Neural Network (CNN) to classify and identify plant leaf diseases. The application features a **Premium Glassmorphism UI** for a modern and professional user experience.

The system includes:
- **Image Preprocessing:** Uses OpenCV for noise reduction, contrast enhancement (CLAHE), and sharpening.
- **Leaf Segmentation:** Employs the GrabCut algorithm for background removal.
- **CNN Model:** Built with TensorFlow/Keras for disease classification.
- **Web Interface (Flask):** Modern, responsive, and intuitive UI.

### 🚀 Core Features
- 📷 Accurate disease recognition from real-world leaf images.
- 🌱 Side-by-side comparison of original and preprocessed (segmented & sharpened) images.
- 🧠 Displays Confidence Scores for the top 5 most likely predictions.
- 💅 Premium Dark Mode Glassmorphism aesthetic.

### ⚙️ Installation & Run
1. Install the required dependencies:
   ```bash
   pip install tensorflow opencv-python numpy pandas scikit-learn flask
   ```
2. Launch the web application:
   ```bash
   python leaf_app.py
   ```
3. Open your browser and navigate to: `http://localhost:5000`

---

## 🧠 Model Architecture & Pipeline
- **Input:** 128x128 RGB Image
- **Layers:** Conv2D → ReLU → MaxPooling (3 Blocks) → Flatten → Dense → Output (Softmax)
- **Pipeline:** Resize → GrabCut (Segmentation) → Gaussian Blur → Sharpening Filter → CLAHE (Contrast) → Normalize (0-1).

## 📂 Project Structure
```text
HM_XLAS/
│
├── data/ (train/val/test images)
├── templates/
│   └── index.html (Premium Glassmorphism UI)
├── leaf_model.h5 (Trained Model Weights)
├── leaf_classes.json (Class labels map)
├── leaf_app.py (Flask Web Application)
└── train_ml.py (Training Script)
```

## 👨‍💻 Author
**Minh Tan**
- GitHub: [MinhTan210905](https://github.com/MinhTan210905)
