# 🌿 Leaf Classification using Deep Learning

## 📌 Overview
This project is a **mini Deep Learning application** for classifying plant leaves using a Convolutional Neural Network (CNN).

The system includes:
- Image preprocessing using OpenCV
- Dataset loading and labeling
- CNN model built with TensorFlow/Keras
- Training, evaluation, and reporting

---

## 🚀 Features

- 📷 Image preprocessing (resize, noise reduction, CLAHE, sharpening)
- 🌱 Leaf segmentation using GrabCut (OpenCV)
- 🧠 CNN model for classification
- 📊 Training metrics saved (CSV)
- 📁 Model + class labels exported
- 📄 Classification report (precision, recall, f1-score)

---

## 🧠 Model Architecture

- Conv2D → ReLU → MaxPooling
- Conv2D → ReLU → MaxPooling
- Conv2D → ReLU → MaxPooling
- Flatten → Dense → Output

Supports:
- ✅ Binary classification (sigmoid)
- ✅ Multi-class classification (softmax)

---

## 📂 Project Structure
HM_XLAS/
│
├── data/
│ ├── train/
│ └── val/
│
├── leaf_model.h5
├── leaf_classes.json
├── training_metrics.csv
├── training_report.txt
│
├── main.py
└── README.md


---

## ⚙️ Installation

-bash
pip install tensorflow opencv-python numpy pandas scikit-learn

▶️ Run Project
python main.py 

📊 Output Files
After training, the system generates:

File	Description
leaf_model.h5	Trained model
leaf_classes.json	Class labels
training_metrics.csv	Loss & accuracy per epoch
training_report.txt	Classification report
🖼️ Preprocessing Pipeline
Resize image → (128x128)
Leaf extraction (GrabCut)
Gaussian blur
Sharpen filter
CLAHE (contrast enhancement)
Normalize (0 → 1)
📈 Example Results
Model Accuracy: ~XX% (update after training)
Supports real-time inference after training
🧪 Technologies Used
Python
TensorFlow / Keras
OpenCV
NumPy / Pandas
Scikit-learn
🎯 Future Improvements
Data augmentation
Transfer Learning (ResNet, MobileNet)
Deploy as API (Flask/FastAPI)
Build UI for prediction
👨‍💻 Author

Đinh Tin

GitHub: https://github.com/Tindinhh
LinkedIn: https://www.linkedin.com/in/tinn-đinh-3523711ab/
⭐ Notes

This is a mini project developed as part of my learning journey in:

Machine Learning
Deep Learning
Computer Vision
