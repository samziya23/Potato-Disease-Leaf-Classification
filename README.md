# 🥔 PotatoGuard AI — Potato Leaf Disease Classification

A production-ready **Streamlit** web app that uses a custom **Convolutional Neural Network (CNN)** built with TensorFlow/Keras to classify potato leaf diseases from images.

---

## ✨ Features

- 🔬 **Instant Diagnosis** — upload a photo, get results in under a second
- 📊 **Confidence Score** — per-class probability bars for full transparency
- 💡 **Actionable Advice** — disease-specific treatment recommendations
- 🎨 **Dark-themed UI** — polished GitHub-inspired design with custom CSS
- 🟡 **Demo Mode** — runs without a model for UI testing

---

## 🦠 Detectable Conditions

| Class | Description |
|-------|-------------|
| ✅ **Healthy** | No disease detected |
| ⚠️ **Early Blight** | *Alternaria solani* — concentric-ring lesions on older leaves |
| 🚨 **Late Blight** | *Phytophthora infestans* — water-soaked rapidly spreading lesions |

---

## 🛠 Tech Stack

| Layer | Technology |
|-------|------------|
| Frontend | Streamlit 1.35+ |
| Model | TensorFlow 2.x / Keras |
| Image Processing | Pillow, NumPy |
| Dataset | PlantVillage (via Kaggle) |
| Architecture | Custom 6-block CNN |

---

## 📁 Project Structure

```
potato_disease_app/
├── app.py                  # Main Streamlit application
├── requirements.txt        # Python dependencies
├── models/
│   ├── README.txt          # Instructions for placing model
│   └── potato_model.h5     # ← Place your trained model here
└── utils/
    ├── __init__.py
    └── preprocessing.py    # Image preprocessing & prediction helpers
```

---

## 🚀 Setup & Run

### 1. Clone / download this folder

```bash
git clone <repo-url>
cd potato_disease_app
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate        # macOS/Linux
venv\Scripts\activate.bat       # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add your trained model

Export your Keras model and save it:

```python
# In your training notebook:
model.save("potato_model.h5")
```

Then copy `potato_model.h5` into the `models/` folder.

### 5. Run the app

```bash
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

> **No model?** The app still runs in **Demo Mode** — predictions are simulated from image statistics.

---

## 🧠 Model Architecture

```
Input (256×256×3)
  → Rescaling [0,255] → [0,1]
  → RandomFlip + RandomRotation (augmentation)
  → Conv2D(32, 3×3) + MaxPool
  → Conv2D(64, 3×3) + MaxPool
  → Conv2D(128, 3×3) + MaxPool
  → Conv2D(128, 3×3) + MaxPool
  → Conv2D(256, 3×3) + MaxPool
  → Conv2D(256, 3×3) + MaxPool
  → Flatten → Dense(64) → Dense(3, softmax)
```

- **Optimizer**: Adam
- **Loss**: sparse_categorical_crossentropy
- **Epochs**: 10
- **Validation Accuracy**: ~96%
- **Test Accuracy**: ~97%

---

## 📸 Screenshots

> _Add screenshots of your running app here._

```
[<img width="1912" height="894" alt="image" src="https://github.com/user-attachments/assets/e4322150-a6e2-411c-9b02-0155558f20d1" />
]  
```
Author-Samridhi
---

