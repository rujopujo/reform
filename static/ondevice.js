/**
 * ReForm on-device engine.
 *
 * Runs both classifiers in the browser with TensorFlow.js, so identification works
 * offline and the photo never leaves the phone. Mirrors src/server.py and
 * src/reform_core.py: same preprocessing, image-quality checks, temperature
 * calibration and knowledge-base lookup, and returns the same response shape as
 * POST /api/step1-classify (minus the Grad-CAM heatmap).
 */
(function () {
  "use strict";

  const IMG_SIZE = 224;
  const BUNDLE_KEY = "reform.bundle.v1";

  let models = null;     // { stage0, stage1 }
  let bundle = null;     // GET /api/bundle
  let loading = null;

  // ── Bundle (class names, calibration, knowledge base) ────────────────────
  async function loadBundle() {
    try {
      const res = await fetch("/api/bundle");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      bundle = await res.json();
      localStorage.setItem(BUNDLE_KEY, JSON.stringify(bundle));
    } catch (err) {
      const cached = localStorage.getItem(BUNDLE_KEY);
      if (!cached) throw new Error("Offline data not downloaded yet. Open ReForm once while online.");
      bundle = JSON.parse(cached);
    }
    return bundle;
  }

  async function init() {
    if (models) return;
    if (loading) return loading;
    loading = (async () => {
      if (typeof tf === "undefined") throw new Error("TensorFlow.js failed to load.");
      await loadBundle();
      const [stage0, stage1] = await Promise.all([
        tf.loadLayersModel("/static/models/stage0/model.json"),
        tf.loadLayersModel("/static/models/stage1/model.json"),
      ]);
      // Warm up so the first real photo isn't slow.
      tf.tidy(() => {
        const z = tf.zeros([1, IMG_SIZE, IMG_SIZE, 3]);
        stage0.predict(z); stage1.predict(z);
      });
      models = { stage0, stage1 };
    })();
    try { await loading; } finally { loading = null; }
  }

  // ── Image quality (same thresholds as reform_core.check_image_quality) ───
  function checkQuality(source, width, height) {
    const t = bundle.quality_thresholds;
    const c = document.createElement("canvas");
    c.width = 256; c.height = 256;
    const ctx = c.getContext("2d", { willReadFrequently: true });
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(source, 0, 0, 256, 256);
    const px = ctx.getImageData(0, 0, 256, 256).data;
    const g = new Float32Array(256 * 256);
    let sum = 0;
    for (let i = 0, j = 0; i < px.length; i += 4, j++) {
      g[j] = 0.299 * px[i] + 0.587 * px[i + 1] + 0.114 * px[i + 2];
      sum += g[j];
    }
    const mean = sum / g.length;
    let varSum = 0;
    for (let j = 0; j < g.length; j++) varSum += (g[j] - mean) ** 2;
    const std = Math.sqrt(varSum / g.length);
    // Laplacian variance over the interior pixels.
    let lSum = 0, lSq = 0, n = 0;
    for (let y = 1; y < 255; y++) {
      for (let x = 1; x < 255; x++) {
        const k = y * 256 + x;
        const v = g[k - 256] + g[k + 256] + g[k - 1] + g[k + 1] - 4 * g[k];
        lSum += v; lSq += v * v; n++;
      }
    }
    const lap = lSq / n - (lSum / n) ** 2;

    const issues = [];
    let blocking = false;
    if (Math.min(width, height) < t.min_side_px) {
      issues.push({ code: "too_small", message: `The photo is only ${width}×${height} pixels. Use a larger photo.` });
      blocking = true;
    }
    if (std < t.min_contrast_std) {
      issues.push({ code: "blank", message: "The photo looks blank (almost one flat colour). Point the camera at the item." });
      blocking = true;
    } else if (mean < t.dark_mean && std < t.dark_std) {
      issues.push({ code: "too_dark", message: "The photo is very dark. Add light or move closer to a window." });
    } else if (mean > t.bright_mean) {
      issues.push({ code: "too_bright", message: "The photo is washed out. Avoid flash glare and direct sunlight." });
    }
    if (!blocking && lap < t.blur_laplacian_var) {
      issues.push({ code: "blurry", message: "The photo looks blurry. Hold the phone steady and tap to focus." });
    }
    return {
      ok: issues.length === 0, blocking, issues,
      metrics: { width, height, brightness: +mean.toFixed(1), contrast: +std.toFixed(1), sharpness: +lap.toFixed(1) },
    };
  }

  // ── Inference ─────────────────────────────────────────────────────────────
  function calibrate(probs, temperature) {
    const logits = probs.map((p) => Math.log(Math.max(p, 1e-12)) / temperature);
    const m = Math.max(...logits);
    const e = logits.map((l) => Math.exp(l - m));
    const s = e.reduce((a, b) => a + b, 0);
    return e.map((v) => v / s);
  }

  function predict(model, input, classNames, temperature) {
    const raw = tf.tidy(() => model.predict(input).dataSync());
    const probs = calibrate(Array.from(raw), temperature);
    let idx = 0;
    probs.forEach((p, i) => { if (p > probs[idx]) idx = i; });
    const probMap = {};
    classNames.forEach((c, i) => { probMap[c] = +probs[i].toFixed(4); });
    return { label: classNames[idx], confidence: probs[idx], probabilities: probMap };
  }

  function toDataUrl(source, width, height) {
    const c = document.createElement("canvas");
    const scale = Math.min(1, 640 / Math.max(width, height));
    c.width = Math.round(width * scale); c.height = Math.round(height * scale);
    c.getContext("2d").drawImage(source, 0, 0, c.width, c.height);
    return c.toDataURL("image/jpeg", 0.85);
  }

  /** Classify an <img>, <canvas> or <video> frame. Returns the /api/step1-classify response shape. */
  async function classify(source) {
    await init();
    const width = source.naturalWidth || source.videoWidth || source.width;
    const height = source.naturalHeight || source.videoHeight || source.height;

    const quality = checkQuality(source, width, height);
    if (quality.blocking) return { rejected: true, quality, engine: "device" };

    const input = tf.tidy(() =>
      tf.image.resizeBilinear(tf.browser.fromPixels(source).toFloat(), [IMG_SIZE, IMG_SIZE])
        .div(127.5).sub(1).expandDims(0));
    const threshold = bundle.threshold;
    const preview = toDataUrl(source, width, height);
    try {
      const s0 = predict(models.stage0, input, bundle.stage0_classes, bundle.temperatures.stage0);
      const isPlastic = s0.label === bundle.plastic_class;
      const belowThreshold = s0.confidence < threshold;
      const response = {
        rejected: false, quality, calibrated: true, engine: "device",
        is_plastic: isPlastic, below_threshold: belowThreshold, threshold,
        original_preview: preview,
        stage0: { label: s0.label, confidence: +s0.confidence.toFixed(4), probabilities: s0.probabilities, gradcam_overlay: null },
      };

      if (!isPlastic) {
        const routes = bundle.nonplastic_routes;
        const route = routes[s0.label] || routes.unknown || {};
        response.nonplastic_route = {
          label: route.label || s0.label,
          recovery_route: route.recovery_route || "E-waste processing",
          recovery_detail: route.recovery_detail || "",
          recyclable_note: route.recyclable_note || "Check with authorized recycler",
          hazards: route.hazards || [],
          handling_rules: route.handling_rules || [],
          reuse_options: route.reuse_options || [],
          regulation_note: route.regulation_note || "Follow E-Waste (Management) Rules 2022.",
          safety_warning: s0.label === "battery" ? (route.safety_warning || "") : null,
        };
        return response;
      }

      if (!belowThreshold) {
        const s1 = predict(models.stage1, input, bundle.stage1_classes, bundle.temperatures.stage1);
        let effective = s1.label;
        if (s1.confidence < threshold || s1.label === "unknown") effective = "other_plastic";
        const kb = bundle.knowledge_base;
        const item = kb[effective] || kb.other_plastic || {};
        response.stage1 = {
          label: s1.label, effective_item: effective,
          confidence: +s1.confidence.toFixed(4), probabilities: s1.probabilities, gradcam_overlay: null,
          typical_plastic: item.typical_plastic || "Unknown",
          bfr_risk: item.bfr_risk || "unknown",
          hazards: item.hazards || [],
          handling_rules: item.handling_rules || [],
          reuse_options: item.reuse_options || [],
          recyclable_note: item.recyclable_note || "",
          regulation_note: item.regulation_note || "",
        };
      }
      return response;
    } finally {
      input.dispose();
    }
  }

  window.ReformOnDevice = {
    init,
    classify,
    isReady: () => models !== null,
    backend: () => (typeof tf !== "undefined" ? tf.getBackend() : null),
  };
})();
