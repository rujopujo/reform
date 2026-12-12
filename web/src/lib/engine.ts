/**
 * On-device classifier. Runs both MobileNetV2 models in the browser with TensorFlow.js,
 * so the photo never leaves the phone and identification works offline.
 *
 * Mirrors src/reform_core.py and src/server.py: same preprocessing (x / 127.5 - 1 at 224 px),
 * image-quality checks, temperature calibration, 70% threshold and knowledge-base lookup.
 */
import type * as TF from "@tensorflow/tfjs";
import type { NonplasticRoute, PlasticItem, Prediction, Quality, ScanResult } from "./types";

const IMG_SIZE = 224;

type Bundle = {
  stage0_classes: string[];
  stage1_classes: string[];
  temperatures: { stage0: number; stage1: number };
  threshold: number;
  plastic_class: string;
  knowledge_base: Record<string, Record<string, unknown>>;
  nonplastic_routes: Record<string, Record<string, unknown>>;
  quality_thresholds: {
    min_side_px: number; min_contrast_std: number; dark_mean: number;
    dark_std: number; bright_mean: number; blur_laplacian_var: number;
  };
};

type Source = HTMLImageElement | HTMLCanvasElement;

let tf: typeof TF | null = null;
let bundle: Bundle | null = null;
let models: { stage0: TF.LayersModel; stage1: TF.LayersModel } | null = null;
let loading: Promise<void> | null = null;

export function isReady() {
  return models !== null;
}

export function backendName() {
  return tf?.getBackend() ?? null;
}

export function init(): Promise<void> {
  if (models) return Promise.resolve();
  if (!loading) {
    loading = (async () => {
      tf = await import("@tensorflow/tfjs");
      await tf.ready();
      bundle = await fetch("/data/bundle.json").then((r) => {
        if (!r.ok) throw new Error("Couldn't load the offline data. Check your connection and reload.");
        return r.json();
      });
      const [stage0, stage1] = await Promise.all([
        tf.loadLayersModel("/models/stage0/model.json"),
        tf.loadLayersModel("/models/stage1/model.json"),
      ]);
      // Warm up so the first real photo is fast.
      tf.tidy(() => {
        const z = tf!.zeros([1, IMG_SIZE, IMG_SIZE, 3]);
        stage0.predict(z);
        stage1.predict(z);
      });
      models = { stage0, stage1 };
    })().catch((err) => {
      loading = null;
      throw err;
    });
  }
  return loading;
}

function checkQuality(source: Source, width: number, height: number): Quality {
  const t = bundle!.quality_thresholds;
  const c = document.createElement("canvas");
  c.width = 256;
  c.height = 256;
  const ctx = c.getContext("2d", { willReadFrequently: true })!;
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
  let lSum = 0, lSq = 0, n = 0;
  for (let y = 1; y < 255; y++) {
    for (let x = 1; x < 255; x++) {
      const k = y * 256 + x;
      const v = g[k - 256] + g[k + 256] + g[k - 1] + g[k + 1] - 4 * g[k];
      lSum += v; lSq += v * v; n++;
    }
  }
  const lap = lSq / n - (lSum / n) ** 2;

  const issues: Quality["issues"] = [];
  let blocking = false;
  if (Math.min(width, height) < t.min_side_px) {
    issues.push({ code: "too_small", message: `The photo is only ${width}×${height} pixels. Use a larger photo.` });
    blocking = true;
  }
  if (std < t.min_contrast_std) {
    issues.push({ code: "blank", message: "The photo is almost one flat colour. Point the camera at the item." });
    blocking = true;
  } else if (mean < t.dark_mean && std < t.dark_std) {
    issues.push({ code: "too_dark", message: "The photo is very dark. Add light or move near a window." });
  } else if (mean > t.bright_mean) {
    issues.push({ code: "too_bright", message: "The photo is washed out. Avoid flash glare and direct sunlight." });
  }
  if (!blocking && lap < t.blur_laplacian_var) {
    issues.push({ code: "blurry", message: "The photo looks blurry. Hold the phone steady and tap to focus." });
  }
  return { ok: issues.length === 0, blocking, issues };
}

function calibrate(probs: number[], temperature: number) {
  const logits = probs.map((p) => Math.log(Math.max(p, 1e-12)) / temperature);
  const m = Math.max(...logits);
  const e = logits.map((l) => Math.exp(l - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}

function predict(model: TF.LayersModel, input: TF.Tensor, classes: string[], temperature: number): Prediction {
  const raw = tf!.tidy(() => (model.predict(input) as TF.Tensor).dataSync());
  const probs = calibrate(Array.from(raw), temperature);
  let idx = 0;
  probs.forEach((p, i) => { if (p > probs[idx]) idx = i; });
  const probabilities: Record<string, number> = {};
  classes.forEach((c, i) => { probabilities[c] = probs[i]; });
  return { label: classes[idx], confidence: probs[idx], probabilities };
}

function preview(source: Source, width: number, height: number) {
  const c = document.createElement("canvas");
  const scale = Math.min(1, 720 / Math.max(width, height));
  c.width = Math.round(width * scale);
  c.height = Math.round(height * scale);
  c.getContext("2d")!.drawImage(source, 0, 0, c.width, c.height);
  return c.toDataURL("image/jpeg", 0.85);
}

// The knowledge base marks unverified citations with "VERIFY/CITE"; keep those out of the UI.
const clean = (s: string) => s.replace(/\s*VERIFY\/CITE\b[\s\S]*$/, "").trim();
const list = (v: unknown) => (Array.isArray(v) ? (v as string[]).map(clean).filter(Boolean) : []);
const str = (v: unknown, d = "") => (typeof v === "string" && clean(v) ? clean(v) : d);

export async function classify(source: Source): Promise<ScanResult> {
  await init();
  const b = bundle!;
  const width = source instanceof HTMLImageElement ? source.naturalWidth : source.width;
  const height = source instanceof HTMLImageElement ? source.naturalHeight : source.height;

  const quality = checkQuality(source, width, height);
  if (quality.blocking) return { rejected: true, quality };

  const started = performance.now();
  const input = tf!.tidy(() =>
    tf!.image.resizeBilinear(tf!.browser.fromPixels(source).toFloat(), [IMG_SIZE, IMG_SIZE])
      .div(127.5).sub(1).expandDims(0));
  try {
    const stage0 = predict(models!.stage0, input, b.stage0_classes, b.temperatures.stage0);
    const isPlastic = stage0.label === b.plastic_class;
    const below = stage0.confidence < b.threshold;
    const result: Extract<ScanResult, { rejected: false }> = {
      rejected: false, quality, is_plastic: isPlastic, below_threshold: below,
      threshold: b.threshold, preview: preview(source, width, height), stage0, ms: 0,
    };

    if (!isPlastic) {
      const r = b.nonplastic_routes[stage0.label] ?? b.nonplastic_routes.unknown ?? {};
      const route: NonplasticRoute = {
        label: str(r.label, stage0.label),
        recovery_route: str(r.recovery_route, "E-waste processing"),
        recovery_detail: str(r.recovery_detail),
        recyclable_note: str(r.recyclable_note, "Check with an authorised recycler."),
        hazards: list(r.hazards),
        handling_rules: list(r.handling_rules),
        reuse_options: list(r.reuse_options),
        regulation_note: str(r.regulation_note, "Follow the E-Waste (Management) Rules, 2022."),
        safety_warning: stage0.label === "battery" ? str(r.safety_warning) || null : null,
      };
      result.route = route;
    } else if (!below) {
      const s1 = predict(models!.stage1, input, b.stage1_classes, b.temperatures.stage1);
      const effective = s1.confidence < b.threshold || s1.label === "unknown" ? "other_plastic" : s1.label;
      const kb = b.knowledge_base[effective] ?? b.knowledge_base.other_plastic ?? {};
      const item: PlasticItem = {
        ...s1,
        effective_item: effective,
        typical_plastic: str(kb.typical_plastic, "Unknown"),
        bfr_risk: str(kb.bfr_risk, "unknown").toLowerCase(),
        bfr_note: str(kb.bfr_note),
        hazards: list(kb.hazards),
        handling_rules: list(kb.handling_rules),
        reuse_options: list(kb.reuse_options),
        recyclable_note: str(kb.recyclable_note),
        regulation_note: str(kb.regulation_note),
      };
      result.stage1 = item;
    }
    result.ms = Math.round(performance.now() - started);
    return result;
  } finally {
    input.dispose();
  }
}
