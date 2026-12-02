import os
import numpy as np
import gradio as gr
from PIL import Image
from tensorflow import keras

IMG_SIZE = 128
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pneumonia_cnn.keras")
model = keras.models.load_model(MODEL_PATH)

DISCLAIMER = ("**Disclaimer:** this application is for academic and research use only. "
              "It is NOT a medical diagnostic tool and must not be used to diagnose, treat or guide medical decisions. "
              "Please upload only non-identifiable images.")


def preprocess(img):
    # same steps as in training: grayscale, 128x128, scale to [0, 1]
    img = img.convert("L").resize((IMG_SIZE, IMG_SIZE))
    x = np.asarray(img, dtype=np.float32) / 255.0
    return x[np.newaxis, :, :, np.newaxis]


def looks_like_xray(img):
    # X-rays are grayscale, so a very colorful picture is probably not an X-ray
    rgb = np.asarray(img.convert("RGB").resize((64, 64)), dtype=np.float32)
    return np.abs(rgb - rgb.mean(axis=2, keepdims=True)).mean() < 12


def classify(path):
    if path is None:
        return None, "Please upload an image first."
    if not path.lower().endswith((".jpg", ".jpeg", ".png")):
        return None, "Only JPG, JPEG and PNG files are supported."
    img = Image.open(path)
    p = float(model.predict(preprocess(img), verbose=0)[0, 0])
    probs = {"Normal": 1 - p, "Pneumonia": p}
    label = "Pneumonia" if p >= 0.5 else "Normal"
    text = f"### Prediction: {label}\nPneumonia probability: {p:.4f}"
    if not looks_like_xray(img):
        text += ("\n\n**Warning:** this image does not look like a chest X-ray, "
                 "so the prediction is not meaningful.")
    return probs, text


with gr.Blocks(title="Pneumonia Classification (Customized CNN)") as demo:
    gr.Markdown("# Pneumonia Classification from Chest X-rays\n"
                "A customized CNN (3 conv blocks, trained from scratch on a limited subset of the Kaggle "
                "Chest X-ray Pneumonia dataset) classifies an uploaded chest X-ray as **Normal** or **Pneumonia**. "
                "Upload a JPG, JPEG or PNG image and click **Classify Image**.")
    with gr.Row():
        with gr.Column():
            inp = gr.Image(type="filepath", label="Chest X-ray (JPG, JPEG or PNG)", sources=["upload"], height=320)
            with gr.Row():
                btn = gr.Button("Classify Image", variant="primary")
                clear = gr.ClearButton(value="Clear")
        with gr.Column():
            out_label = gr.Label(num_top_classes=2, label="Class probabilities")
            out_text = gr.Markdown()
    gr.Markdown(DISCLAIMER)

    btn.click(classify, inputs=inp, outputs=[out_label, out_text])
    clear.add([inp, out_label, out_text])

if __name__ == "__main__":
    demo.launch()
