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
Grad-CAM: Selvaraju et al., *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*, ICCV 2017.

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

I first tried a Gradio Space with `app.py`, but Hugging Face refused it with `402 Payment Required`
(free Gradio Spaces now need PRO). So the live app is a static Space (`web/`): the same CNN rebuilt in TensorFlow.js,
with the trained Keras weights exported by `export_web_weights.py`. It runs in the browser.

It has everything the Gradio app has (upload, preview, Classify Image, class and probabilities, Clear, disclaimer)
and all 46 test images: click one to see the prediction and the true label, or click "Run on all 46".
After each prediction it also shows a Grad-CAM heat map and a short explanation (see below).

The CNN only knows two classes, so it would call any picture Normal or Pneumonia. Before classifying, the app checks
that the image looks like a chest X-ray: no colour, no large flat areas (screenshots, documents), and either a layout
similar to the average training X-ray (correlation at 32×32) or a clearly left-right symmetric image. I added the
symmetry rule after an adult chest X-ray was rejected: all my training images are of children, and adult X-rays are
framed differently. The limits are in `web/xray_check.json`. If the check fails, the app shows "Not a chest X-ray".
In my tests it accepted 299 of 301 X-rays (my 300 plus the adult one). Out of about 1,050 other images (wallpapers,
photos, plots, screenshots, each also as grayscale, inverted, equalised and blurred versions, plus 20 X-rays that I
inverted or turned by 90°), 29 got through, mostly inverted or equalised grayscale images and the turned X-rays.

### Why this prediction? (Grad-CAM)

Next to the result, the app explains which parts of the X-ray the model used. It computes Grad-CAM
(Selvaraju et al., 2017) in the browser: it takes the output of the last conv layer (28×28×128), weights each
feature map by the average gradient of the class score and adds them up. Red areas on the image had the most
influence. A short text says where the strongest part of the map is (one or both lungs, the heart and spine area,
or the edge of the image). The browser version gives the same maps as the same method in Keras (correlation 0.999 on
the 46 test images).

This also showed a weak point of my model: on 20 of the 46 test images it looks mostly at the edge of the image and
not at the lungs. With only 300 training images it learned shortcuts like this, so in that case the app tells the
user to take the result with care. More data, cropping the image borders or stronger augmentation would be the next
things to try.

Check: on the test set the web app gets the same result as Keras (40/46, TP 22, TN 18, FP 5, FN 1). The probabilities
differ by 0.017 on average because the browser resizes images a bit differently than Pillow, but no prediction changes.

## Run it

```bash
pip install -r requirements.txt gradio
python app.py
```

To rebuild the subset: `pip install kagglehub pandas` and then `python prepare_subset.py`.
