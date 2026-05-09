# 🌿 Plant Disease Detection using CNN (MobileNetV2)

> Deep learning model to detect **38 plant disease classes** from leaf images.  
> Trained on the **PlantVillage dataset** — 163,000+ images across 14 plant species.  
> **Validation Accuracy: 96.94%** | Deployed on Hugging Face Spaces

---

## 🚀 Live Demo

**👉 [Try the app on Hugging Face Spaces](https://huggingface.co/spaces/Yogesh-016/plant-disease-detection)**

---

## 📸 App Preview

![Plant Disease Detection App](https://github.com/user-attachments/assets/5fc6a3b4-f0f5-440e-81eb-f4a7d7fda01c)

> Upload any plant leaf image → get instant disease diagnosis, confidence score, severity level, and treatment advice.

---

## 🗂️ Project Structure

```
plant-disease-detection/
│
├── src/
│   ├── train.py               # Full training pipeline (2-phase transfer learning)
│   └── predict.py             # Predictor class + CLI tool + disease info for all 38 classes
│
├── app/
│   └── app.py                 # Streamlit web app (upload, analyze, visualize)
│
├── notebooks/
│   └── plant_disease_EDA.ipynb  # Full EDA + augmentation + batch prediction demo
│
├── models/                    # Created after training
│   ├── plant_disease_model.h5
│   ├── class_indices.json
│   ├── training_curves.png
│   └── confusion_matrix.png
│
├── data/
│   └── plantvillage-dataset/
│       └── color/             ← point DATA_DIR here (38 sub-folders)
│
├── utils/
│   ├── dataset_checker.py     # Validates dataset structure before training
│   └── visualize_results.py   # Regenerates training plots after training
│
├── outputs/                   # EDA plots saved by notebook
├── requirements.txt
├── setup.py
└── README.md
```

---

## 🚀 Quickstart

### 1. Clone & Install
```bash
git clone https://github.com/Yogesh-016/plant-disease-detection
cd plant-disease-detection
pip install -r requirements.txt
```

### 2. Download Dataset
```bash
# Option A — Kaggle CLI (recommended)
pip install kaggle
# Place your kaggle.json in ~/.kaggle/
kaggle datasets download -d abdallahalidev/plantvillage-dataset
unzip plantvillage-dataset.zip -d data/

# Option B — Manual
# Visit: https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset
# Download and extract to: data/plantvillage-dataset/
```

Your folder structure should look like:
```
data/plantvillage-dataset/
├── color/               ← USE THIS FOLDER
│   ├── Apple__Apple_scab/        (630 images)
│   ├── Apple__Black_rot/         (621 images)
│   ├── Apple__healthy/           (1645 images)
│   ├── Tomato__Late_blight/      (1909 images)
│   └── ... (38 folders total)
├── grayscale/           ← ignore
└── segmented/           ← ignore
```

### 3. Train the Model
```bash
python src/train.py
```

Training runs in **2 phases**:

| Phase | Epochs | What happens |
|-------|--------|-------------|
| Warm-up | 5 | Only the classification head is trained (backbone frozen) |
| Fine-tuning | 15 | Top 50 layers of MobileNetV2 are unfrozen and trained |

Saved files after training:
```
models/
├── plant_disease_model.h5    ← final model
├── best_warmup.h5            ← best checkpoint from phase 1
├── best_finetune.h5          ← best checkpoint from phase 2
├── class_indices.json        ← class name ↔ index mapping
├── training_curves.png       ← accuracy & loss plots
└── confusion_matrix.png      ← 38×38 confusion matrix
```

### 4. Predict from CLI
```bash
python src/predict.py path/to/leaf_image.jpg
```

Example output:
```
==================================================
  🌿  Plant Disease Detection Result
==================================================
  Plant       : Tomato
  Disease     : Late Blight
  Status      : Diseased 🔴
  Severity    : SEVERE
  Confidence  : 97.3%

  Description : Water-soaked dark lesions spreading rapidly...
  Treatment   : Apply metalaxyl or mancozeb immediately...

  Top-5 Predictions:
    1. Tomato__Late_blight          97.3%  ██████████████████████████████
    2. Tomato__Early_blight          1.8%  █
    3. Tomato__Leaf_Mold             0.5%
    4. Potato__Late_blight           0.3%
    5. Tomato__Septoria_leaf_spot    0.1%
==================================================
```

### 5. Launch Streamlit Web App
```bash
streamlit run app/app.py
```

---

## 📥 Download Trained Model

The trained model is not included in this repo (file size too large for GitHub).

**[⬇️ Download from Google Drive](https://drive.google.com/drive/folders/1cMOnrkaShkXhjWb-uEZ6GyD0RBgZYHqv?usp=drive_link)**

After downloading, place the files here:
```
models/
├── plant_disease_model.h5
└── class_indices.json
```

---

## 🧠 Model Architecture

```
Input (224 × 224 × 3)
        │
        ▼
MobileNetV2 Backbone
(pretrained on ImageNet, 154 layers)
        │
        ▼
GlobalAveragePooling2D
        │
        ▼
BatchNormalization
        │
        ▼
Dense(512, ReLU) → Dropout(0.4)
        │
        ▼
Dense(256, ReLU) → Dropout(0.3)
        │
        ▼
Dense(38, Softmax)   ← 38 disease classes
```

---

## 📊 Dataset Details

| Property | Value |
|----------|-------|
| Source | [abdallahalidev/plantvillage-dataset](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset) |
| Total Images | 163,000+ |
| Total Classes | 38 |
| Plant Species | 14 |
| Healthy Classes | 14 |
| Disease Classes | 24 |
| Image Format | JPG (color) |
| Folder Used | `color/` |

---

## 🌱 All 38 Supported Classes

| # | Plant | Disease | Severity |
|---|-------|---------|----------|
| 1 | Apple | Apple Scab | 🟡 Moderate |
| 2 | Apple | Black Rot | 🔴 Severe |
| 3 | Apple | Cedar Apple Rust | 🟡 Moderate |
| 4 | Apple | Healthy | 🟢 None |
| 5 | Blueberry | Healthy | 🟢 None |
| 6 | Cherry | Powdery Mildew | 🟡 Moderate |
| 7 | Cherry | Healthy | 🟢 None |
| 8 | Corn | Cercospora / Gray Leaf Spot | 🟡 Moderate |
| 9 | Corn | Common Rust | 🟡 Moderate |
| 10 | Corn | Northern Leaf Blight | 🔴 Severe |
| 11 | Corn | Healthy | 🟢 None |
| 12 | Grape | Black Rot | 🔴 Severe |
| 13 | Grape | Esca (Black Measles) | 🔴 Severe |
| 14 | Grape | Leaf Blight | 🟡 Moderate |
| 15 | Grape | Healthy | 🟢 None |
| 16 | Orange | Citrus Greening (HLB) | 🔴 Severe |
| 17 | Peach | Bacterial Spot | 🟡 Moderate |
| 18 | Peach | Healthy | 🟢 None |
| 19 | Bell Pepper | Bacterial Spot | 🟡 Moderate |
| 20 | Bell Pepper | Healthy | 🟢 None |
| 21 | Potato | Early Blight | 🟡 Moderate |
| 22 | Potato | Late Blight | 🔴 Severe |
| 23 | Potato | Healthy | 🟢 None |
| 24 | Raspberry | Healthy | 🟢 None |
| 25 | Soybean | Healthy | 🟢 None |
| 26 | Squash | Powdery Mildew | 🟡 Moderate |
| 27 | Strawberry | Leaf Scorch | 🟡 Moderate |
| 28 | Strawberry | Healthy | 🟢 None |
| 29 | Tomato | Bacterial Spot | 🟡 Moderate |
| 30 | Tomato | Early Blight | 🟡 Moderate |
| 31 | Tomato | Late Blight | 🔴 Severe |
| 32 | Tomato | Leaf Mold | 🟡 Moderate |
| 33 | Tomato | Septoria Leaf Spot | 🟡 Moderate |
| 34 | Tomato | Spider Mites | 🟡 Moderate |
| 35 | Tomato | Target Spot | 🟡 Moderate |
| 36 | Tomato | Yellow Leaf Curl Virus | 🔴 Severe |
| 37 | Tomato | Tomato Mosaic Virus | 🔴 Severe |
| 38 | Tomato | Healthy | 🟢 None |

---

## 📈 Results

| Metric | Value |
|--------|-------|
| Train Accuracy | 96.64% |
| Validation Accuracy | **96.94%** |
| Validation Loss | 0.0932 |
| Best Epoch | 12 |
| Model Size | ~14 MB |
| Inference Speed | ~50ms / image (CPU) |
| Training Time | ~30 min (GPU) / ~2–3 hrs (CPU) |

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| TensorFlow / Keras | Model training & inference |
| MobileNetV2 | Transfer learning backbone |
| Streamlit | Web application (local) |
| Gradio | Web application (Hugging Face) |
| Plotly | Interactive charts |
| Scikit-learn | Evaluation metrics |
| Pandas | Data analysis |
| Matplotlib / Seaborn | EDA visualizations |

---

## ☁️ Deployment

| Platform | Link |
|----------|------|
| 🤗 Hugging Face Spaces | [Live Demo](https://huggingface.co/spaces/Yogesh-016/plant-disease-detection) |
| 📦 GitHub | [Source Code](https://github.com/Yogesh-016/plant-disease-detection) |
| 💾 Trained Model | [Google Drive](https://drive.google.com/drive/folders/1cMOnrkaShkXhjWb-uEZ6GyD0RBgZYHqv?usp=drive_link) |

---

## 👤 Author

**Yogesh** — [github.com/Yogesh-016](https://github.com/Yogesh-016)

---

## 📜 License

MIT License — free to use, modify, and distribute.
