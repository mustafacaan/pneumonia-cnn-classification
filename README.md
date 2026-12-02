---
title: Pneumonia CNN Classifier
emoji: 🫁
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
pinned: false
---

# Pneumonia Classification from Chest X-rays (Customized CNN)

Deep Learning L4 lab assignment, 2 Dec 2026. Mustafa Can (UID 53622), VIZJA University.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mustafacaan/pneumonia-cnn-classification/blob/main/pneumonia_cnn.ipynb)

A small CNN, built and trained from scratch (no pre-trained model), that classifies a chest X-ray as **Normal** or **Pneumonia**.
It is trained on a limited, balanced subset of 300 images and wrapped in a Gradio web app.

> **Disclaimer:** academic and research use only. This is not a medical diagnostic tool.

## Files

| File | What it is |
|---|---|
| `pneumonia_cnn.ipynb` | notebook: data, preprocessing, augmentation, CNN, training, evaluation, timing |
| `prepare_subset.py` | builds the 300-image subset from the Kaggle dataset |
| `data_subset/` | the subset (images + `subset.csv` with patient, label and split) |
| `pneumonia_cnn.keras` | trained model |
| `app.py` | Gradio app (upload, preview, Classify Image, probabilities, Clear, disclaimer), runs locally |
| `web/` | the deployed static web app (TensorFlow.js) |
| `export_web_weights.py` | exports the Keras weights for the web app |
| `requirements.txt` | packages for the app |
| `training_curves.png`, `confusion_matrix.png` | result plots |

## Data

Kaggle *Chest X-ray Pneumonia* dataset by Paul Mooney:
https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia
(original data: Kermany et al., 2018, *Cell* 172(5), 1122–1131).

- 150 Normal + 150 Pneumonia images, **one image per patient**, so a patient never appears in two splits
- split before augmentation: 210 train / 44 validation / 46 test (70/15/15, stratified)
- grayscale, resized to 128×128, scaled to [0, 1]
- augmentation only on the training set (small rotation, shift, zoom)

## Model

Input 128×128×1 → Conv 32 (3×3, ReLU) → MaxPool → Conv 64 → MaxPool → Conv 128 → MaxPool → Flatten → Dropout 0.5 →
Dense 128 (ReLU) → Dense 1 (sigmoid). 3.3 M parameters.
Adam (lr 0.001), binary cross-entropy, batch size 16, 10 epochs, weights from the epoch with the lowest validation loss.

## Results (test set, 46 images, Pneumonia = positive class)

| Metric | Value |
|---|---|
| Accuracy | 0.870 |
| Precision | 0.815 |
| Recall / Sensitivity | 0.957 |
| Specificity | 0.783 |
| F1-score | 0.880 |
| Confusion matrix | TP 22, TN 18, FP 5, FN 1 |
| Training time | 16.6 s (CPU) |
| Model size | 37.9 MB |
| Inference time | 16.6 ms per image (CPU, average of 50 runs) |

The test set is very small, so these numbers are only a rough estimate.

## Deployment

**Live app (Hugging Face Spaces):** https://huggingface.co/spaces/canmustafa/pneumonia-cnn-classifier

I first tried to deploy the Gradio app (`app.py`) as a Gradio Space, but Hugging Face refused it with
`402 Payment Required`: *"Static Spaces are free for everyone, but hosting Gradio and Docker Spaces on free cpu-basic requires a PRO subscription."*
So the deployed version is a static Space (`web/`): the same CNN is rebuilt in TensorFlow.js and loads the trained Keras
weights (exported with `export_web_weights.py` to `web/weights.bin`). The model runs in the browser.
It has the same functions as the Gradio app: upload (JPG/JPEG/PNG), preview, Classify Image, predicted class,
probabilities for both classes, Clear and the disclaimer. It also shows all 46 test images: you can click one to see
the prediction next to the true label, or click "Analyse all 46" to run the model on the whole test set.

Check: on the 46 test images the web app gives the same result as Keras (40/46 correct, TP 22, TN 18, FP 5, FN 1).
The probabilities differ a little (0.017 on average, at most 0.06), because the browser resizes the image a bit
differently than Pillow, but no prediction changes.

## Run it

```bash
pip install -r requirements.txt gradio
python app.py
```

To rebuild the subset: `pip install kagglehub pandas` and then `python prepare_subset.py`.
