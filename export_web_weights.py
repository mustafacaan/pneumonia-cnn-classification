"""Exports the trained Keras weights to one binary file for the TF.js web app (web/weights.bin)."""
import json
import numpy as np
from tensorflow import keras

model = keras.models.load_model("pneumonia_cnn.keras")
weights = model.get_weights()
shapes = [list(w.shape) for w in weights]
np.concatenate([w.astype("<f4").ravel() for w in weights]).tofile("web/weights.bin")
json.dump(shapes, open("web/weight_shapes.json", "w"))
print(shapes)
