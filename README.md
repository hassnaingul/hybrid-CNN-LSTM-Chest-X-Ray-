# Chest X-ray AI Analyzer

**Optimized Hybrid CNN–LSTM for Chest X-ray Pneumonia Classification**, served as an interactive Streamlit dashboard.

Upload a chest X-ray (JPG, JPEG or PNG) and the app returns a pneumonia probability, the complementary normal probability, the predicted class (`NORMAL` or `PNEUMONIA`) and the decision threshold that was applied.

> **Research and education only.** This project is not a medical device and must not be used for diagnosis, treatment or any clinical decision. See [Medical disclaimer](#medical-disclaimer).

---

## Overview

The model was developed in a Jupyter notebook trained on the *Chest X-Ray Images (Pneumonia)* dataset. It combines a pretrained CNN for spatial feature extraction with a bidirectional LSTM that reads the spatial feature map as a sequence. This repository contains only the **inference application**. It loads the already trained model and does not retrain or modify it.

## Features

- **Drag-and-drop upload** for JPG, JPEG and PNG files (up to 10 MB), with a live preview.
- **Image details**: filename, original dimensions, format, file size and model input size.
- **Analysis dashboard**: predicted class card, circular probability gauge, probability bars with a visible decision-threshold marker, and summary statistics.
- **Replace or remove** the current image at any time. Results are tied to the exact uploaded file, so a stale result is never shown for a new image.
- **About the model** section explaining the architecture, training strategy and reported test-set results.
- **Responsive design** for desktop and mobile, with a dark navy, cyan and soft-blue healthcare theme.
- **Efficient inference**: the model is loaded once per server process with `st.cache_resource`. No external APIs are used.

## Model architecture

```
Chest X-ray (224 × 224 × 3, RGB)
   │  training-only augmentation · MobileNetV2 scaling to [-1, 1] (inside the model)
   ▼
MobileNetV2 backbone (ImageNet-pretrained)         → 7 × 7 × 1280
   │
1 × 1 Conv2D feature projection (256, ReLU)        → 7 × 7 × 256
   │
Reshape to spatial feature sequence                → 49 × 256
   │
Bidirectional LSTM (48 units per direction)        → 96
   │
Dense (64, ReLU) → Dropout (0.35)
   │
Dense (1, sigmoid) → P(PNEUMONIA)
```

| Item | Value |
|---|---|
| Input | 224 × 224 RGB |
| Classes | `NORMAL = 0`, `PNEUMONIA = 1` |
| Output | Sigmoid probability of PNEUMONIA |
| Total parameters | 2,709,313 |
| Framework | TensorFlow 2.21 / Keras 3 |
| Decision rule | `PNEUMONIA` if P(pneumonia) ≥ threshold, otherwise `NORMAL` |
| Decision threshold | Read from `optimized_hybrid_cnn_lstm_config.txt` (selected on the validation set) |

### Training strategy (from the notebook)

1. **Stage 1:** MobileNetV2 is frozen. The projection, LSTM and dense head train with Adam at `3e-4` for up to 10 epochs.
2. **Stage 2:** The top 30 MobileNetV2 layers are fine-tuned with Adam at `1e-5` for up to 15 epochs. BatchNorm layers stay frozen.
3. Early stopping and checkpointing both monitor validation loss. The checkpoint with the lower validation loss is kept.
4. The decision threshold is chosen by maximising validation accuracy over 0.10–0.90, then frozen before the single test-set evaluation.

### Reported test-set results

These values come from the training notebook's held-out test evaluation at threshold 0.775. The application displays them as reported and does not recompute them.

| Metric | Value |
|---|---|
| Accuracy | 88.5% |
| Sensitivity (recall for PNEUMONIA) | 98.7% |
| Specificity | 71.4% |
| ROC-AUC | 0.965 |

## Inference pipeline

The app reproduces the notebook's inference path exactly:

1. Decode the upload to RGB (`tf.io.decode_image(channels=3)`).
2. Resize to 224 × 224 with `tf.image.resize(..., antialias=True)`.
3. Feed float32 pixels in the **0–255** range. MobileNetV2 scaling is part of the saved model, so it is **not** applied again.
4. Read the sigmoid output as P(PNEUMONIA). Compute NORMAL as `1 − P(PNEUMONIA)`.
5. Apply the saved threshold from the config file.

## Technologies

- Python 3.12 or 3.13
- TensorFlow 2.21 (CPU build) and Keras 3
- MobileNetV2 (ImageNet backbone)
- CNN-LSTM hybrid model
- Streamlit 1.68
- NumPy, Pillow

## Repository structure

```
chest-xray-pneumonia-classification/
│
├── app.py                                  # Streamlit application (UI + inference)
├── requirements.txt                        # Pinned dependencies
├── README.md                               # This file
├── optimized_hybrid_cnn_lstm.keras         # Trained model (you add this file)
└── optimized_hybrid_cnn_lstm_config.txt    # Decision threshold and image size (you add this file)
```

## Installation

Requirements: Python 3.12 or 3.13, pip, and about 1 GB of free memory for TensorFlow.

```bash
git clone https://github.com/<your-username>/chest-xray-pneumonia-classification.git
cd chest-xray-pneumonia-classification

python -m venv .venv
# Windows:    .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

## Model files

Place both files from your training run in the **same folder as `app.py`**:

| File | Source in the notebook |
|---|---|
| `optimized_hybrid_cnn_lstm.keras` | `/kaggle/working/cnn_lstm_outputs/` (saved by section 14) |
| `optimized_hybrid_cnn_lstm_config.txt` | `/kaggle/working/cnn_lstm_outputs/` (saved by section 14) |

The config file must contain these lines, as the notebook writes them:

```
Decision threshold: 0.775000
Image size: (224, 224)
```

The app checks both values at startup. It refuses to run if the threshold is missing or outside (0, 1), or if the image size is not 224 × 224.

The model file is about 26 MB. That is under GitHub's 100 MB per-file limit, so it can be committed directly, but the web uploader rejects files over 25 MB. Push with Git (command line or GitHub Desktop) instead. If the file ever exceeds 100 MB, use [Git LFS](https://git-lfs.com) (`git lfs track "*.keras"`) before committing. Streamlit Community Cloud clones LFS files automatically.

## Running locally

```bash
streamlit run app.py
```

Then open the URL shown in the terminal (usually `http://localhost:8501`).

## Deploying on Streamlit Community Cloud

1. Push the repository to GitHub, including `app.py`, `requirements.txt`, `optimized_hybrid_cnn_lstm.keras` and `optimized_hybrid_cnn_lstm_config.txt`.
2. Sign in at [share.streamlit.io](https://share.streamlit.io) with your GitHub account and choose **Create app**.
3. Select the repository, branch `main`, and main file path `app.py`.
4. Open **Advanced settings** and choose Python **3.12** (or 3.13).
5. Click **Deploy**. The first build installs TensorFlow and can take several minutes.

Streamlit Community Cloud runs on CPU with limited memory, which is enough for this model. If the app is restarted or goes to sleep, it reloads the model on the next visit.

## Troubleshooting

| Symptom | Likely cause and fix |
|---|---|
| "Model file not found" | The `.keras` file is not in the same folder as `app.py`. |
| "model file is a Git LFS pointer" | The repository has the LFS placeholder, not the file. Run `git lfs pull`. |
| "Decision threshold was not found" | The config file is missing the `Decision threshold:` line. Copy the file the notebook produced. |
| Very slow first analysis | TensorFlow is initialising. Later analyses are much faster because the model stays cached. |
| `tensorflow-cpu` fails to install | Use Python 3.12 or 3.13 on a 64-bit system. Other Python versions have no matching TensorFlow wheel. |

## Medical disclaimer

This application is provided for **educational and research purposes only**.

- It is **not** a medical device and has not been validated or approved for clinical use.
- Its outputs are statistical probability scores from a model trained on a single research dataset. They are **not** a diagnosis and must not be used alone for any medical decision.
- Performance may not generalise to other imaging equipment, populations, age groups or clinical settings. Standard dataset splits do not, by themselves, guarantee independence between patients.
- Sensitivity and specificity trade off against each other at any chosen threshold. Review both before drawing conclusions.
- Any clinical question must be assessed by a qualified healthcare professional who reviews the full clinical context and the original radiograph.

## License

Add your chosen license here (for example, MIT) before publishing.
