# Human Emotion Recognition Using Convolutional Neural Network (CNN)

An academic Artificial Intelligence and Computer Vision project that detects human faces using **OpenCV** and classifies visible facial expressions into seven categories (**Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise**) using a **Convolutional Neural Network (CNN)** trained on the **FER-2013** dataset and served through a responsive **Flask** web application.

> **Ethical & Scientific Scope:** This system classifies **visible facial expression patterns** (such as a smile, raised eyebrows, or furrowed brow) based on labeled training images. Facial expressions alone do not reliably identify a person's true internal feelings or psychological state.

---

## Table of Contents
1. [Project Introduction](#project-introduction)
2. [Objectives](#objectives)
3. [Key Features](#key-features)
4. [Technologies Used](#technologies-used)
5. [Project Folder Structure](#project-folder-structure)
6. [Screenshots](#screenshots)
7. [Running Locally](#running-locally)
8. [Deploying the Flask & CNN Backend](#deploying-the-flask--cnn-backend)
9. [Limitations](#limitations)

---

## Project Introduction
Human communication relies heavily on facial expressions. Classical computer vision methods used manual geometric rules that often failed under varying lighting or head poses. This project uses a 4-block CNN built with **TensorFlow/Keras** to automatically learn facial features from `48×48` grayscale images in the **FER-2013** dataset and exposes predictions through an interactive **Flask** web interface with an **Emotion Analysis Dashboard**.

## Objectives
- Preprocess and train a Convolutional Neural Network on the FER-2013 dataset across 7 facial expression classes.
- Detect human faces accurately using OpenCV Haar Cascade classifiers.
- Provide both **image upload** and **real-time webcam** facial expression recognition in a browser.
- Display the predicted expression label, confidence score, and probability breakdown across all 7 classes.
- Visualize session detection statistics on a live **Emotion Analysis Dashboard** using Chart.js.
- Enforce proper input validation, file size limits, and honest model-readiness error handling (no fabricated predictions when model weights are absent).

## Key Features
- **Facial Image Upload:** Drag-and-drop or browse JPG/PNG/WEBP images (validated up to 5 MB) with OpenCV bounding-box annotation.
- **Real-Time Webcam Recognition:** Browser-based webcam capture (`getUserMedia`) sending frames to Flask (`/predict_frame`) so live detection works both locally and when deployed to a cloud URL.
- **7-Class Probability Breakdown:** Displays predicted expression, confidence %, and sorted confidence bars for all seven FER-2013 categories.
- **Emotion Analysis Dashboard:** Live Chart.js bar chart and recent predictions table updated via `/api/dashboard-stats`.
- **Training Curves & History Export:** `train_model.py` saves real training/validation plots (`static/images/training_curves.png`) and JSON history (`static/data/training_history.json`) after actual training runs.

## Technologies Used
| Layer | Technologies |
| :--- | :--- |
| **Language** | Python 3.10+ |
| **Deep Learning** | TensorFlow, Keras (Conv2D, BatchNormalization, MaxPooling2D, Dropout, Softmax) |
| **Computer Vision** | OpenCV (`cv2`), Haar Cascade Frontal Face Detector |
| **Data & Plotting** | NumPy, Matplotlib |
| **Backend Server** | Flask, Werkzeug, Gunicorn |
| **Frontend UI** | HTML5, CSS3 (Responsive Grid/Flexbox), Vanilla JavaScript, Chart.js |

---

## Project Folder Structure
```text
human-emotion-recognition-cnn/
├── .gitignore
├── Procfile
├── README.md
├── requirements.txt
├── train_model.py
├── app.py
├── docs/
│   └── screenshots/
│       └── .gitkeep
├── model/
│   └── .gitkeep
├── static/
│   ├── css/
│   │   └── style.css
│   ├── data/
│   │   └── .gitkeep
│   ├── images/
│   │   └── .gitkeep
│   ├── js/
│   │   └── script.js
│   └── uploads/
│       └── .gitkeep
└── templates/
    └── index.html
```

---

## Screenshots
Before submitting your repository, run the project locally, test real faces, and save actual screenshots into `docs/screenshots/`:

1. **Image Upload & Prediction View** — `docs/screenshots/upload_prediction.png`
2. **Live Webcam Recognition View** — `docs/screenshots/webcam_detection.png`
3. **Emotion Analysis Dashboard** — `docs/screenshots/analytics_dashboard.png`
4. **Actual CNN Training Curves** — `static/images/training_curves.png` (generated automatically when you run `python train_model.py`)

Once saved, embed them in this README like:
```markdown
![Upload Prediction](docs/screenshots/upload_prediction.png)
![Analytics Dashboard](docs/screenshots/analytics_dashboard.png)
```

---

## Running Locally

### 1. Clone the Repository
```bash
git clone https://github.com/<your-username>/human-emotion-recognition-cnn.git
cd human-emotion-recognition-cnn
```

### 2. Create and Activate a Virtual Environment
```bash
python -m venv venv

# Windows:
venv\Scripts\activate

# macOS / Linux:
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Download the FER-2013 Dataset
Download **FER-2013** from Kaggle (`msambare/fer2013`) and extract it so your folders match:
```text
data/train/<angry, disgust, fear, happy, neutral, sad, surprise>/
data/test/<angry, disgust, fear, happy, neutral, sad, surprise>/
```

### 5. Train the CNN Model
```bash
python train_model.py
```
This trains the CNN on your machine, evaluates on `data/test/`, and writes the real model weights to `model/emotion_cnn_model.h5` along with `static/images/training_curves.png` and `static/data/training_history.json`.

### 6. Start the Flask Web Server
```bash
python app.py
```
Open **http://127.0.0.1:5000** in Chrome, Edge, or Firefox.

---

## Deploying the Flask & CNN Backend
Because this app uses **Python + Flask + TensorFlow + OpenCV**, static hosts like GitHub Pages cannot execute the Python backend. Deploy the full repository to a Python-capable cloud host such as **Render**, **Railway**, or **Hugging Face Spaces (Docker)**:

1. **Ensure `model/emotion_cnn_model.h5` is trained and available** (note: if the `.h5` file is under 100 MB, you can commit it to GitHub; if larger, use Git LFS or download it at startup from cloud storage).
2. **Use `opencv-python-headless` in `requirements.txt`** on Linux servers (already configured) so OpenCV does not fail looking for desktop X11/OpenGL libraries.
3. **Use Gunicorn as the production start command** (defined in `Procfile`):
   ```bash
   gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 120
   ```
   *(Using `--workers 1 --threads 4` keeps TensorFlow memory usage low on free/starter cloud instances while supporting concurrent requests.)*
4. **Browser Webcam over HTTPS:** Deployed cloud apps automatically serve over HTTPS, allowing the browser's `getUserMedia` webcam stream to send captured frames to `POST /predict_frame` cleanly.

---

## Limitations
- **Visible Expressions Only:** Facial muscle patterns do not reliably reveal true internal feelings.
- **Dataset Imbalance:** In FER-2013, `Disgust` (547 samples) has far fewer images than `Happy` (8,989 samples).
- **Lighting & Occlusion:** Poor backlighting, extreme angles, masks, or heavy glasses can reduce face detection accuracy.
