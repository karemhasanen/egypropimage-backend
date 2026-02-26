const express = require("express");
const cors = require("cors");
const multer = require("multer");
const path = require("path");
const { classify } = require("./classifier");

const app = express();
const PORT = process.env.PORT || 5000;

// --- Middleware ---
app.use(cors());
app.use(express.json());

// --- Multer: accept image uploads in memory ---
const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 10 * 1024 * 1024 }, // 10 MB max
  fileFilter: (_req, file, cb) => {
    const allowed = /jpeg|jpg|png|jfif|webp/;
    const ext = allowed.test(path.extname(file.originalname).toLowerCase());
    const mime = allowed.test(file.mimetype);
    if (ext && mime) return cb(null, true);
    cb(new Error("Only image files (jpg, png, webp, jfif) are allowed"));
  },
});

// --- Routes ---

// Health check
app.get("/api/health", (_req, res) => {
  res.json({ status: "ok" });
});

// Classify an uploaded image
app.post("/api/classify", upload.single("image"), async (req, res) => {
  try {
    if (!req.file) {
      return res.status(400).json({ error: "No image file uploaded" });
    }

    const result = await classify(req.file.buffer);
    res.json(result);
  } catch (err) {
    console.error("Classification error:", err);
    res.status(500).json({ error: err.message });
  }
});

// --- Start Server ---
app.listen(PORT, () => {
  console.log(`🚀 Backend running on http://localhost:${PORT}`);
});
