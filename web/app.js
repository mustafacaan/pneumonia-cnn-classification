// Same CNN as in the notebook, rebuilt in TensorFlow.js. The trained Keras weights are loaded from weights.bin
// (exported with export_web_weights.py, layer order and shapes are in weight_shapes.json).
const IMG_SIZE = 128;
let model = null;
let currentImage = null;
let currentSample = null;
let samples = [];  // all test-set images, listed in samples.json
let xrayCheck = null;  // limits and average X-ray for the "is this a chest X-ray?" check (xray_check.json)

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
  return { x: tf.tensor4d(gray, [1, IMG_SIZE, IMG_SIZE, 1]), xray: looksLikeXray(gray, colorDiff / gray.length) };
}

// The CNN only knows two classes, so it would call any image Normal or Pneumonia.
// Before classifying I check three simple things, with limits taken from my 300 X-rays:
// 1) no colour, 2) not many flat areas (screenshots, documents), 3) similar layout to the average training X-ray
// or a clearly left-right symmetric image (chest X-rays are symmetric, so adult X-rays framed differently still pass).
function looksLikeXray(gray, colour) {
  if (!xrayCheck) return true;
  let flat = 0;
  for (let y = 0; y < IMG_SIZE; y++)
    for (let x = 1; x < IMG_SIZE; x++)
      if (Math.abs(gray[y * IMG_SIZE + x] - gray[y * IMG_SIZE + x - 1]) * 255 < 1) flat++;
  flat /= IMG_SIZE * (IMG_SIZE - 1);
  // 32x32 version, standardised, compared with the average training X-ray (Pearson correlation)
  const S = xrayCheck.size, k = IMG_SIZE / S, small = new Float32Array(S * S);
  for (let y = 0; y < S; y++)
    for (let x = 0; x < S; x++) {
      let s = 0;
      for (let dy = 0; dy < k; dy++) for (let dx = 0; dx < k; dx++) s += gray[(y * k + dy) * IMG_SIZE + x * k + dx];
      small[y * S + x] = s / (k * k);
    }
  const mean = small.reduce((a, b) => a + b, 0) / small.length;
  const std = Math.sqrt(small.reduce((a, b) => a + (b - mean) ** 2, 0) / small.length) + 1e-6;
  let sim = 0, sym = 0;
  for (let y = 0; y < S; y++)
    for (let x = 0; x < S; x++) {
      const v = (small[y * S + x] - mean) / std;
      sim += v * xrayCheck.template[y * S + x];
      sym += v * (small[y * S + S - 1 - x] - mean) / std;  // left-right symmetry (adult X-rays are framed differently)
    }
  sim /= small.length;
  sym /= small.length;
  return colour < xrayCheck.max_colour && flat <= xrayCheck.max_flat &&
    (sim >= xrayCheck.min_similarity || sym >= xrayCheck.min_symmetry);
}

// returns the pneumonia probability (sigmoid output); withCam also returns the Grad-CAM map
function predict(img, withCam = false) {
  const { x, xray } = preprocess(img);
  const out = model.predict(x);
  const p = out.dataSync()[0];
  const cam = withCam && xray ? gradCam(x, p) : null;
  out.dispose();
  x.dispose();
  return { p, xray, cam };
}

// Grad-CAM (Selvaraju et al., 2017) shows which parts of the image pushed the model towards its prediction.
// I take the output of the last conv layer (28x28x128), compute the gradient of the class score for each of
// the 128 feature maps, average it to one weight per map and add up the weighted maps.
const LAST_CONV = 4;  // model.layers[4] is the third Conv2D in buildModel()

function gradCam(x, p) {
  const camTensor = tf.tidy(() => {
    const layers = model.layers;
    let maps = x;
    for (let i = 0; i <= LAST_CONV; i++) maps = layers[i].apply(maps);
    const [kernel, bias] = layers[layers.length - 1].getWeights();
    const score = (m) => {
      let h = m;
      for (let i = LAST_CONV + 1; i < layers.length - 1; i++) h = layers[i].apply(h);
      const logit = h.matMul(kernel).add(bias).sum();  // value before the sigmoid
      return p >= 0.5 ? logit : logit.neg();  // for Normal the score goes the other way
    };
    const grads = tf.grad(score)(maps);
    const cam = maps.mul(grads.mean([1, 2], true)).sum(-1).relu().squeeze();
    return cam.div(cam.max().add(1e-8));
  });
  const cam = camTensor.arraySync();  // 28x28, values from 0 to 1
  camTensor.dispose();
  return cam;
}

// image with the Grad-CAM map on top, red = more influence
function drawCam(img, cam) {
  const scale = Math.min(1, 512 / Math.max(img.naturalWidth, img.naturalHeight));
  const w = Math.round(img.naturalWidth * scale), h = Math.round(img.naturalHeight * scale);
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(img, 0, 0, w, h);
  // the map gets an empty 1-cell frame so that it fades out instead of ending with a hard edge
  const n = cam.length, m = n + 2, small = document.createElement("canvas");
  small.width = m;
  small.height = m;
  const sctx = small.getContext("2d"), data = sctx.createImageData(m, m);
  for (let y = 0; y < n; y++)
    for (let x = 0; x < n; x++) {
      const i = 4 * ((y + 1) * m + x + 1);
      data.data[i] = 220; data.data[i + 1] = 30; data.data[i + 2] = 30;
      data.data[i + 3] = Math.round(255 * 0.65 * Math.max(0, (cam[y][x] - 0.2) / 0.8));
    }
  sctx.putImageData(data, 0, 0);
  // cell i of the map sees input pixels 4i+6.5 to 4i+10.5 (valid convolutions), so the map covers 6.5..118.5 of 128
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(small, (2.5 / IMG_SIZE) * w, (2.5 / IMG_SIZE) * h, (120 / IMG_SIZE) * w, (120 / IMG_SIZE) * h);
  return canvas;
}

// short text about where the model looked, from the strongest part of the map
function describeCam(cam, p) {
  const n = cam.length;
  const zone = { right: 0, left: 0, middle: 0, border: 0 };
  let total = 0, lungY = 0, lungW = 0;
  for (let y = 0; y < n; y++)
    for (let x = 0; x < n; x++) {
      const v = cam[y][x];
      if (v < 0.5) continue;
      total += v;
      if (x <= 1 || x >= n - 2 || y <= 1 || y >= n - 2) zone.border += v;
      else if (x >= 10 && x <= 17) zone.middle += v;
      else {
        // the patient's right lung is on the left side of the image
        if (x < 10) zone.right += v; else zone.left += v;
        lungY += v * y / (n - 1);
        lungW += v;
      }
    }
  if (!total) return "The map is empty for this image, so there is no clear region to show.";
  const lungs = zone.right + zone.left;
  const part = !lungW ? "" : lungY / lungW < 0.4 ? "upper" : lungY / lungW < 0.62 ? "middle" : "lower";
  const label = p >= 0.5 ? "Pneumonia" : "Normal";
  if (zone.border >= Math.max(lungs, zone.middle))
    return `The model looked mostly at the edge of the image, outside the lungs, and this pushed the prediction towards ${label}. ` +
      "The edge says nothing about the lungs. With only 300 training images the model also learned shortcuts like this, " +
      "so take this result with care.";
  let where;
  if (zone.middle > lungs) where = "the middle of the chest, around the heart and spine";
  else if (Math.min(zone.right, zone.left) >= 0.35 * lungs) where = `both lungs, especially their ${part} parts`;
  else if (zone.right > zone.left) where = `the ${part} part of the right lung (left side of the image)`;
  else where = `the ${part} part of the left lung (right side of the image)`;
  let text = `The model looked mostly at ${where}. These areas pushed the prediction towards ${label}. `;
  text += p >= 0.5
    ? "In pneumonia, parts of the lungs usually look cloudy and white instead of dark."
    : "In a normal X-ray the lungs look dark and clear, without cloudy white patches.";
  if (zone.border >= 0.3 * total) text += " Some attention is also on the edge of the image, which is a shortcut and not a sign of illness.";
  return text;
}

let camCanvas = null;  // current image with the heat map, shown when the checkbox is on

function showPreview() {
  const el = camCanvas && $("show-cam").checked ? camCanvas : currentImage;
  if (!el || $("drop").firstChild === el) return;
  $("drop").innerHTML = "";
  $("drop").appendChild(el);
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
  camCanvas = null;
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
  $("bars").hidden = false;
  $("confidence").hidden = false;
  $("info").hidden = false;
  $("explain").hidden = true;
  camCanvas = null;
  showPreview();
  if (!model) $("info").textContent = "Loading model...";
  else $("info").textContent = currentImage ? "Click Classify Image." : "Upload an image or click a test image.";
}

function markSample(sample, p) {
  const btn = document.querySelector(`.sample[data-file="${sample.file}"]`);
  const correct = (p >= 0.5) === (sample.label === "Pneumonia");
  let mark = btn.querySelector(".mark");
  if (!mark) { mark = document.createElement("span"); btn.appendChild(mark); }
  mark.className = "mark " + (correct ? "ok" : "bad");
  mark.textContent = correct ? "✓" : "✗";
  btn.title = `True: ${sample.label}, predicted: ${p >= 0.5 ? "Pneumonia" : "Normal"}`;
  return correct;
}

function classify() {
  if (!currentImage || !model) return;
  const { p, xray, cam } = predict(currentImage, true);
  if (!xray) {
    resetResult();
    $("prediction").textContent = "Not a chest X-ray";
    $("prediction").className = "prediction rejected";
    // no class probabilities for an image the model was not made for
    $("bars").hidden = true;
    $("confidence").hidden = true;
    $("info").hidden = true;
    $("warning").textContent = "This image does not look like a chest X-ray, so the model does not classify it. " +
      "Please upload a frontal chest X-ray.";
    $("warning").hidden = false;
    return;
  }
  const label = p >= 0.5 ? "Pneumonia" : "Normal";
  $("prediction").textContent = "Prediction: " + label;
  $("prediction").className = "prediction " + label.toLowerCase();
  $("confidence").textContent = "Confidence: " + (Math.max(p, 1 - p) * 100).toFixed(1) + "%";
  $("p-normal").textContent = ((1 - p) * 100).toFixed(1) + "%";
  $("p-pneumonia").textContent = (p * 100).toFixed(1) + "%";
  $("bar-normal").style.width = ((1 - p) * 100) + "%";
  $("bar-pneumonia").style.width = (p * 100) + "%";
  $("info").textContent = "Model output: " + p.toFixed(3) + " (Pneumonia if 0.5 or more)";
  camCanvas = drawCam(currentImage, cam);
  showPreview();
  $("explain-text").textContent = describeCam(cam, p);
  $("explain").hidden = false;
  if (currentSample) {
    const correct = markSample(currentSample, p);
    $("truth").textContent = "True label: " + currentSample.label + (correct ? " (correct)" : " (wrong)");
    $("truth").className = "truth " + (correct ? "ok" : "bad");
    $("truth").hidden = false;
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
    $("run-all").textContent = `Running ${i + 1}/${samples.length}...`;
    const s = samples[i];
    const { p } = predict(await loadImage(s.file));
    markSample(s, p);
    const pos = p >= 0.5, truePos = s.label === "Pneumonia";
    if (pos && truePos) tp++; else if (!pos && !truePos) tn++; else if (pos) fp++; else fn++;
  }
  const n = samples.length, f3 = (v) => v.toFixed(3);
  const precision = tp / (tp + fp), recall = tp / (tp + fn);
  $("summary").innerHTML =
    `<b>${tp + tn} of ${n} correct</b> (accuracy ${f3((tp + tn) / n)}). Precision ${f3(precision)},
     recall ${f3(recall)}, specificity ${f3(tn / (tn + fp))}, F1 ${f3(2 * precision * recall / (precision + recall))}.
     <table><tr><th></th><th>Predicted Normal</th><th>Predicted Pneumonia</th></tr>
     <tr><th>True Normal</th><td>TN ${tn}</td><td>FP ${fp}</td></tr>
     <tr><th>True Pneumonia</th><td>FN ${fn}</td><td>TP ${tp}</td></tr></table>`;
  $("summary").hidden = false;
  $("run-all").textContent = `Run on all ${n}`;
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
      if (!model) { $("info").textContent = "The model is still loading."; return; }
      $("file").value = "";
      showImage(s.file, s.file.replace("samples/", ""), s);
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
$("show-cam").addEventListener("change", showPreview);
$("run-all").addEventListener("click", runAll);

$("clear").addEventListener("click", () => {
  currentImage = null;
  currentSample = null;
  camCanvas = null;
  $("file").value = "";
  $("filename").textContent = "";
  $("drop").classList.remove("has-image");
  $("drop").innerHTML = '<span>Click to choose an image<br><small>or drag it here (JPG, JPEG, PNG)</small></span>';
  document.querySelectorAll(".sample.selected").forEach((b) => b.classList.remove("selected"));
  $("classify").disabled = true;
  resetResult();
});

fetch("samples.json").then((r) => r.json()).then((list) => { samples = list; buildGallery(); })
  .catch(() => { $("gallery-normal").textContent = "Could not load the test images."; });

Promise.all([loadModel(), fetch("xray_check.json?v=7").then((r) => r.json()).then((c) => { xrayCheck = c; })])
  .then(() => {
    $("run-all").disabled = false;
    if (currentImage) $("classify").disabled = false;
    resetResult();
  })
  .catch((err) => {
    $("info").textContent = "Could not load the model: " + err;
  });
