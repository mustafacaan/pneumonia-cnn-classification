// Same CNN as in the notebook, rebuilt in TensorFlow.js. The trained Keras weights are loaded from weights.bin
// (exported with export_web_weights.py, layer order and shapes are in weight_shapes.json).
const IMG_SIZE = 128;
let model = null;
let currentImage = null;

const $ = (id) => document.getElementById(id);

function buildModel() {
  const m = tf.sequential();
  m.add(tf.layers.conv2d({ inputShape: [IMG_SIZE, IMG_SIZE, 1], filters: 32, kernelSize: 3, activation: "relu" }));
  m.add(tf.layers.maxPooling2d({ poolSize: 2 }));
  m.add(tf.layers.conv2d({ filters: 64, kernelSize: 3, activation: "relu" }));
  m.add(tf.layers.maxPooling2d({ poolSize: 2 }));
  m.add(tf.layers.conv2d({ filters: 128, kernelSize: 3, activation: "relu" }));
  m.add(tf.layers.maxPooling2d({ poolSize: 2 }));
  m.add(tf.layers.flatten());
  m.add(tf.layers.dropout({ rate: 0.5 }));
  m.add(tf.layers.dense({ units: 128, activation: "relu" }));
  m.add(tf.layers.dense({ units: 1, activation: "sigmoid" }));
  return m;
}

async function loadModel() {
  const shapes = await (await fetch("weight_shapes.json")).json();
  const buffer = await (await fetch("weights.bin")).arrayBuffer();
  const all = new Float32Array(buffer);
  let offset = 0;
  const tensors = shapes.map((shape) => {
    const size = shape.reduce((a, b) => a * b, 1);
    const t = tf.tensor(all.subarray(offset, offset + size), shape);
    offset += size;
    return t;
  });
  model = buildModel();
  model.setWeights(tensors);
  $("info").textContent = "Model loaded. Upload an image.";
}

// grayscale + resize to 128x128 + scale to [0, 1], same as in training
function preprocess(img) {
  const canvas = document.createElement("canvas");
  canvas.width = IMG_SIZE;
  canvas.height = IMG_SIZE;
  const ctx = canvas.getContext("2d");
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(img, 0, 0, IMG_SIZE, IMG_SIZE);
  const rgba = ctx.getImageData(0, 0, IMG_SIZE, IMG_SIZE).data;
  const gray = new Float32Array(IMG_SIZE * IMG_SIZE);
  let colorDiff = 0;
  for (let i = 0; i < gray.length; i++) {
    const r = rgba[4 * i], g = rgba[4 * i + 1], b = rgba[4 * i + 2];
    const l = (r * 299 + g * 587 + b * 114) / 1000;  // same formula as PIL convert("L")
    gray[i] = l / 255;
    colorDiff += (Math.abs(r - l) + Math.abs(g - l) + Math.abs(b - l)) / 3;
  }
  return { x: tf.tensor4d(gray, [1, IMG_SIZE, IMG_SIZE, 1]), colorful: colorDiff / gray.length >= 12 };
}

function showImage(src) {
  const img = new Image();
  img.crossOrigin = "anonymous";  // example images are served from the HF file CDN
  img.onload = () => {
    currentImage = img;
    $("preview").innerHTML = "";
    $("preview").appendChild(img);
    $("classify").disabled = !model;
    resetResult();
  };
  img.src = src;
}

function resetResult() {
  $("prediction").textContent = "Prediction: -";
  $("p-normal").textContent = "-";
  $("p-pneumonia").textContent = "-";
  $("bar-normal").style.width = "0";
  $("bar-pneumonia").style.width = "0";
  $("warning").hidden = true;
  $("info").textContent = model ? "Click Classify Image." : "Loading model...";
}

function classify() {
  if (!currentImage || !model) return;
  const { x, colorful } = preprocess(currentImage);
  const p = model.predict(x).dataSync()[0];
  x.dispose();
  const label = p >= 0.5 ? "Pneumonia" : "Normal";
  $("prediction").textContent = "Prediction: " + label;
  $("p-normal").textContent = ((1 - p) * 100).toFixed(1) + "%";
  $("p-pneumonia").textContent = (p * 100).toFixed(1) + "%";
  $("bar-normal").style.width = ((1 - p) * 100) + "%";
  $("bar-pneumonia").style.width = (p * 100) + "%";
  $("info").textContent = "Pneumonia probability: " + p.toFixed(4);
  if (colorful) {
    $("warning").textContent = "Warning: this image does not look like a chest X-ray, so the prediction is not meaningful.";
    $("warning").hidden = false;
  }
}

$("file").addEventListener("change", (e) => {
  const f = e.target.files[0];
  if (!f) return;
  if (!/\.(jpe?g|png)$/i.test(f.name)) {
    $("info").textContent = "Only JPG, JPEG and PNG files are supported.";
    e.target.value = "";
    return;
  }
  showImage(URL.createObjectURL(f));
});

document.querySelectorAll(".examples a").forEach((a) =>
  a.addEventListener("click", (e) => { e.preventDefault(); showImage(a.dataset.src); }));

$("classify").addEventListener("click", classify);

$("clear").addEventListener("click", () => {
  currentImage = null;
  $("file").value = "";
  $("preview").innerHTML = "<span>No image selected</span>";
  $("classify").disabled = true;
  resetResult();
});

loadModel().then(() => { if (currentImage) $("classify").disabled = false; })
  .catch((err) => { $("info").textContent = "Could not load the model: " + err; });
