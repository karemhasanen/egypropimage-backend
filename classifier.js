const ort = require("onnxruntime-node");
const sharp = require("sharp");
const path = require("path");

// --- Constants (must match training pipeline) ---
const MODEL_PATH = path.join(__dirname, "model", "model.onnx");
const IMAGE_SIZE = 224;
const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];
const CLASS_NAMES = [
  "Building Live",
  "Building Render",
  "Floorplan",
  "Layout",
  "Live photo",
  "Masterplan",
  "Paymentplan",
  "Renders",
  "Siteplan",
  "Unit Location",
  "Unit number",
];

// --- Lazy-load the ONNX session ---
let session = null;

async function getSession() {
  if (!session) {
    console.log("Loading ONNX model...");
    session = await ort.InferenceSession.create(MODEL_PATH);
    console.log("ONNX model loaded ✅");
  }
  return session;
}

/**
 * Pre-process the uploaded image buffer to match the PyTorch validation transform:
 *   Resize(224, 224) → ToTensor() → Normalize(mean, std)
 *
 * Returns a Float32Array in NCHW layout [1, 3, 224, 224].
 */
async function preprocess(imageBuffer) {
  // Resize to 224×224, get raw RGB pixels
  const { data, info } = await sharp(imageBuffer)
    .resize(IMAGE_SIZE, IMAGE_SIZE, { fit: "fill" })
    .removeAlpha()
    .raw()
    .toBuffer({ resolveWithObject: true });

  const { width, height, channels } = info;
  const pixels = new Float32Array(1 * 3 * height * width);

  // Convert HWC → CHW, scale [0,255] → [0,1], then normalize
  for (let c = 0; c < channels; c++) {
    for (let h = 0; h < height; h++) {
      for (let w = 0; w < width; w++) {
        const srcIdx = (h * width + w) * channels + c; // HWC
        const dstIdx = c * height * width + h * width + w; // CHW
        const val = data[srcIdx] / 255.0; // ToTensor
        pixels[dstIdx] = (val - MEAN[c]) / STD[c]; // Normalize
      }
    }
  }

  return new ort.Tensor("float32", pixels, [1, 3, IMAGE_SIZE, IMAGE_SIZE]);
}

/**
 * Softmax helper
 */
function softmax(logits) {
  const max = Math.max(...logits);
  const exps = logits.map((v) => Math.exp(v - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sum);
}

/**
 * Classify an image buffer.
 * Returns { prediction, confidence, scores: [{class, score}] }
 */
async function classify(imageBuffer) {
  const sess = await getSession();
  const inputTensor = await preprocess(imageBuffer);

  const feeds = { image: inputTensor };
  const results = await sess.run(feeds);
  const logits = Array.from(results.logits.data);

  const probs = softmax(logits);

  // Build scores array sorted by confidence desc
  const scores = CLASS_NAMES.map((name, i) => ({
    class: name,
    score: parseFloat((probs[i] * 100).toFixed(2)),
  })).sort((a, b) => b.score - a.score);

  return {
    prediction: scores[0].class,
    confidence: scores[0].score,
    scores,
  };
}

module.exports = { classify };
