// Same CNN as in the notebook, rebuilt in TensorFlow.js. The trained Keras weights are loaded from weights.bin
// (exported with export_web_weights.py, layer order and shapes are in weight_shapes.json).
const IMG_SIZE = 128;
let model = null;
let currentImage = null;
let currentSample = null;
let samples = [];  // all test-set images, listed in samples.json

const $ = (id) => document.getElementById(id);

function setStatus(kind, text) {
  $("status").className = "status " + kind;
  $("status").textContent = text;
}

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

// returns the pneumonia probability (sigmoid output)
function predict(img) {
  const { x, colorful } = preprocess(img);
  const p = model.predict(x).dataSync()[0];
  x.dispose();
  return { p, colorful };
}

function loadImage(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";  // sample images are served from the HF file CDN
    img.onload = () => resolve(img);
    img.onerror = reject;
    img.src = src;
  });
}

async function showImage(src, name, sample) {
  const img = await loadImage(src);
  currentImage = img;
  currentSample = sample || null;
  $("drop").innerHTML = "";
  $("drop").appendChild(img);
  $("drop").classList.add("has-image");
  $("filename").textContent = name;
  document.querySelectorAll(".sample").forEach((b) => b.classList.toggle("selected", !!sample && b.dataset.file === sample.file));
  $("classify").disabled = !model;
  resetResult();
  if (sample) classify();  // clicked test sample: run the analysis right away
}

function resetResult() {
  $("prediction").textContent = "Prediction: -";
  $("prediction").className = "prediction empty";
  $("confidence").textContent = "";
  $("p-normal").textContent = "-";
  $("p-pneumonia").textContent = "-";
  $("bar-normal").style.width = "0";
  $("bar-pneumonia").style.width = "0";
  $("warning").hidden = true;
  $("truth").hidden = true;
  if (!model) $("info").textContent = "Loading model...";
  else $("info").textContent = currentImage ? "Click Classify Image." : "Upload an image or pick a test sample.";
}

function markSample(sample, p) {
  const btn = document.querySelector(`.sample[data-file="${sample.file}"]`);
  const correct = (p >= 0.5) === (sample.label === "Pneumonia");
  let mark = btn.querySelector(".mark");
  if (!mark) { mark = document.createElement("span"); btn.appendChild(mark); }
  mark.className = "mark " + (correct ? "ok" : "bad");
  mark.textContent = correct ? "✓" : "✗";
  btn.title = `True: ${sample.label}, predicted: ${p >= 0.5 ? "Pneumonia" : "Normal"} (pneumonia probability ${p.toFixed(3)})`;
  return correct;
}

function classify() {
  if (!currentImage || !model) return;
  const { p, colorful } = predict(currentImage);
  const label = p >= 0.5 ? "Pneumonia" : "Normal";
  $("prediction").textContent = "Prediction: " + label;
  $("prediction").className = "prediction " + label.toLowerCase();
  $("confidence").textContent = "Confidence: " + (Math.max(p, 1 - p) * 100).toFixed(1) + "%";
  $("p-normal").textContent = ((1 - p) * 100).toFixed(1) + "%";
  $("p-pneumonia").textContent = (p * 100).toFixed(1) + "%";
  $("bar-normal").style.width = ((1 - p) * 100) + "%";
  $("bar-pneumonia").style.width = (p * 100) + "%";
  $("info").textContent = "Pneumonia probability (sigmoid output): " + p.toFixed(4) + ", threshold 0.5.";
  if (currentSample) {
    const correct = markSample(currentSample, p);
    $("truth").textContent = "True label (test set): " + currentSample.label +
      (correct ? " – correct" : " – wrong prediction");
    $("truth").className = "truth " + (correct ? "ok" : "bad");
    $("truth").hidden = false;
  }
  if (colorful) {
    $("warning").textContent = "Warning: this image does not look like a chest X-ray, so the prediction is not meaningful.";
    $("warning").hidden = false;
  }
}

function openFile(f) {
  if (!f) return;
  if (!/\.(jpe?g|png)$/i.test(f.name)) {
    $("info").textContent = "Only JPG, JPEG and PNG files are supported.";
    $("file").value = "";
    return;
  }
  showImage(URL.createObjectURL(f), f.name);
}

async function runAll() {
  if (!model || !samples.length) return;
  $("run-all").disabled = true;
  let tp = 0, tn = 0, fp = 0, fn = 0;
  for (let i = 0; i < samples.length; i++) {
    $("run-all").textContent = `Analysing ${i + 1}/${samples.length}...`;
    const s = samples[i];
    const { p } = predict(await loadImage(s.file));
    markSample(s, p);
    const pos = p >= 0.5, truePos = s.label === "Pneumonia";
    if (pos && truePos) tp++; else if (!pos && !truePos) tn++; else if (pos) fp++; else fn++;
  }
  const n = samples.length, f3 = (v) => v.toFixed(3);
  const precision = tp / (tp + fp), recall = tp / (tp + fn);
  $("summary").innerHTML =
    `<b>Result on all ${n} test images (this web app):</b> ${tp + tn}/${n} correct, accuracy ${f3((tp + tn) / n)},
     precision ${f3(precision)}, recall ${f3(recall)}, specificity ${f3(tn / (tn + fp))},
     F1 ${f3(2 * precision * recall / (precision + recall))}.
     <table><tr><th></th><th>Predicted Normal</th><th>Predicted Pneumonia</th></tr>
     <tr><th>True Normal</th><td>TN ${tn}</td><td>FP ${fp}</td></tr>
     <tr><th>True Pneumonia</th><td>FN ${fn}</td><td>TP ${tp}</td></tr></table>`;
  $("summary").hidden = false;
  $("run-all").textContent = `Analyse all ${n}`;
  $("run-all").disabled = false;
}

function buildGallery() {
  samples.forEach((s) => {
    const btn = document.createElement("button");
    btn.className = "sample";
    btn.dataset.file = s.file;
    btn.title = s.label;
    btn.innerHTML = `<img src="${s.file}" alt="${s.label} test X-ray" loading="lazy">`;
    btn.addEventListener("click", () => {
      if (!model) { $("info").textContent = "Model is still loading, please wait a moment."; return; }
      $("file").value = "";
      showImage(s.file, s.file.replace("samples/", "") + " (test set)", s);
      // on a narrow screen the result card is under the image, so scroll to it
      if (window.innerWidth <= 760) document.querySelector(".result").scrollIntoView({ behavior: "smooth" });
      else window.scrollTo({ top: 0, behavior: "smooth" });
    });
    $(s.label === "Normal" ? "gallery-normal" : "gallery-pneumonia").appendChild(btn);
  });
}

$("file").addEventListener("change", (e) => openFile(e.target.files[0]));

const drop = $("drop");
["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("dragover"); }));
["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, () => drop.classList.remove("dragover")));
drop.addEventListener("drop", (e) => { e.preventDefault(); openFile(e.dataTransfer.files[0]); });

$("classify").addEventListener("click", classify);
$("run-all").addEventListener("click", runAll);

$("clear").addEventListener("click", () => {
  currentImage = null;
  currentSample = null;
  $("file").value = "";
  $("filename").textContent = "";
  $("drop").classList.remove("has-image");
  $("drop").innerHTML = '<span>Click to choose an image<br><small>or drag and drop it here (JPG, JPEG, PNG)</small></span>';
  document.querySelectorAll(".sample.selected").forEach((b) => b.classList.remove("selected"));
  $("classify").disabled = true;
  resetResult();
});

fetch("samples.json").then((r) => r.json()).then((list) => { samples = list; buildGallery(); })
  .catch(() => { $("gallery-normal").textContent = "Could not load the test samples."; });

loadModel()
  .then(() => {
    setStatus("ready", "Model ready · runs in your browser");
    $("run-all").disabled = false;
    if (currentImage) $("classify").disabled = false;
    resetResult();
  })
  .catch((err) => {
    setStatus("error", "Model could not be loaded");
    $("info").textContent = "Could not load the model: " + err;
  });
