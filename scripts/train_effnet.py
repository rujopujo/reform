"""Train the ReForm classifiers on EfficientNetV2 (GPU recommended).

Differences from train_full.py (MobileNetV2):
  * EfficientNetV2-B0 backbone (ImageNet-21k pretrained, fine-tuned on 1k), fully fine-tuned.
  * Random-resized crops, flips, small rotations and colour jitter, generated fresh each epoch.
  * Label smoothing, AdamW with warm-up and cosine decay, mixed precision on GPU.
  * The model takes the same input as before (pixels scaled to [-1, 1], whole photo resized to
    224 x 224), so src/server.py, src/app.py and the web app need no preprocessing changes.
  * Writes to models/candidates/<name>/ and never touches models/ itself.

Run with GPU TensorFlow 2.15, for example in Docker from the repository root:
    docker run --gpus all --rm -v "%cd%":/work -w /work tensorflow/tensorflow:2.15.0-gpu \
        bash -c "pip install -q scikit-learn pillow && python scripts/train_effnet.py --stage 0 1"
"""
import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
IMG = 224          # input size, same as the app
LOAD = 256         # training images are decoded at this size, then randomly cropped to IMG
SEED = 42
MEAN = np.array([0.485, 0.456, 0.406], dtype="float32")
STD = np.array([0.229, 0.224, 0.225], dtype="float32")

BACKBONES = {
    "b0": keras.applications.EfficientNetV2B0,
    "b1": keras.applications.EfficientNetV2B1,
    "b2": keras.applications.EfficientNetV2B2,
}


def build_model(num_classes, backbone="b0", weights="imagenet", dropout=0.3, flat=False):
    """[-1, 1] RGB in, softmax out. ImageNet normalisation is a frozen 1x1 depthwise conv, which
    TensorFlow.js supports (unlike the Normalization layer).

    flat=False nests the backbone as one layer (easy to freeze while training); flat=True builds
    the same network with every layer at the top level, which Grad-CAM needs ("top_activation")."""
    inp = keras.Input((IMG, IMG, 3), name="input_image")
    norm = layers.DepthwiseConv2D(1, use_bias=True, trainable=False, name="imagenet_norm")
    x = norm(inp)
    # x01 = (x + 1) / 2 ; y = (x01 - mean) / std  =>  y = x * 1/(2 std) + (0.5 - mean) / std
    norm.set_weights([(1.0 / (2.0 * STD)).reshape(1, 1, 3, 1), (0.5 - MEAN) / STD])
    if flat:
        base = BACKBONES[backbone](include_top=False, weights=weights, include_preprocessing=False,
                                   input_tensor=x)
        x = base.output
    else:
        base = BACKBONES[backbone](include_top=False, weights=weights, include_preprocessing=False,
                                   input_shape=(IMG, IMG, 3))
        x = base(x)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(dropout, name="dropout")(x)
    out = layers.Dense(num_classes, activation="softmax", dtype="float32", name="predictions")(x)
    return keras.Model(inp, out, name=f"reform_effnetv2{backbone}"), base


# ── Data ────────────────────────────────────────────────────────────────────
def load(split_dir, size, class_names=None, shuffle=False):
    return keras.utils.image_dataset_from_directory(
        str(split_dir), labels="inferred", label_mode="int", class_names=class_names, batch_size=None,
        image_size=(size, size), shuffle=shuffle, seed=SEED, interpolation="bilinear")


def to_uint8(ds):
    return ds.map(lambda x, y: (tf.cast(tf.round(x), tf.uint8), y), num_parallel_calls=tf.data.AUTOTUNE)


def random_boxes(n):
    """Random-resized-crop boxes: 45-100% of the area, aspect 3:4 to 4:3."""
    area = tf.random.uniform([n], 0.45, 1.0)
    logr = tf.random.uniform([n], tf.math.log(3 / 4), tf.math.log(4 / 3))
    r = tf.exp(logr)
    h = tf.minimum(tf.sqrt(area / r), 1.0)
    w = tf.minimum(tf.sqrt(area * r), 1.0)
    y0 = tf.random.uniform([n]) * (1.0 - h)
    x0 = tf.random.uniform([n]) * (1.0 - w)
    full = tf.cast(tf.random.uniform([n]) < 0.2, tf.float32)   # 20%: the whole photo, as the app sees it
    y0, x0 = y0 * (1 - full), x0 * (1 - full)
    h, w = h + (1 - h) * full, w + (1 - w) * full
    return tf.stack([y0, x0, y0 + h, x0 + w], axis=1)


rotate = layers.RandomRotation(15 / 360, fill_mode="reflect")


def augment(x, y):
    x = tf.cast(x, tf.float32) / 255.0
    n = tf.shape(x)[0]
    x = tf.image.crop_and_resize(x, random_boxes(n), tf.range(n), (IMG, IMG))
    x = tf.where(tf.random.uniform([n, 1, 1, 1]) < 0.5, tf.image.flip_left_right(x), x)
    x = rotate(x, training=True)
    # Colour jitter, per image.
    x = x * tf.random.uniform([n, 1, 1, 1], 0.7, 1.3)                                  # brightness
    m = tf.reduce_mean(x, axis=[1, 2, 3], keepdims=True)
    x = (x - m) * tf.random.uniform([n, 1, 1, 1], 0.7, 1.3) + m                        # contrast
    g = tf.reduce_mean(x, axis=3, keepdims=True)
    x = (x - g) * tf.random.uniform([n, 1, 1, 1], 0.6, 1.4) + g                        # saturation
    x = tf.clip_by_value(x, 0.0, 1.0)
    return x * 2.0 - 1.0, y


def prep_eval(x, y):
    return tf.cast(x, tf.float32) / 127.5 - 1.0, y


# ── Schedule ────────────────────────────────────────────────────────────────
class WarmupCosine(keras.optimizers.schedules.LearningRateSchedule):
    def __init__(self, peak, total, warmup):
        self.peak, self.total, self.warmup = peak, float(total), float(warmup)

    def __call__(self, step):
        step = tf.cast(step, tf.float32)
        warm = self.peak * step / tf.maximum(self.warmup, 1.0)
        prog = tf.clip_by_value((step - self.warmup) / tf.maximum(self.total - self.warmup, 1.0), 0.0, 1.0)
        cos = 0.5 * self.peak * (1 + tf.cos(np.pi * prog))
        return tf.where(step < self.warmup, warm, cos)

    def get_config(self):
        return dict(peak=self.peak, total=self.total, warmup=self.warmup)


def evaluate(model, ds, names, tta):
    probs, ys = [], []
    for x, y in ds:
        p = model(x, training=False).numpy()
        if tta:
            p = (p + model(tf.image.flip_left_right(x), training=False).numpy()) / 2
        probs.append(p)
        ys.append(y.numpy())
    probs, ys = np.concatenate(probs), np.concatenate(ys)
    return probs, ys


def report(stage, names, probs, ys, title):
    from sklearn.metrics import classification_report, confusion_matrix
    pred = probs.argmax(1)
    acc = float((pred == ys).mean())
    cm = confusion_matrix(ys, pred, labels=range(len(names)))
    pairs = sorted(((cm[i, j], names[i], names[j]) for i in range(len(names)) for j in range(len(names))
                    if i != j and cm[i, j]), reverse=True)[:6]
    lines = [f"STAGE {stage} {title} ({len(ys)} images)", f"Accuracy: {acc*100:.2f}%", "",
             classification_report(ys, pred, labels=range(len(names)), target_names=names, digits=3, zero_division=0),
             "Confusion matrix (rows = true, columns = predicted):", "classes: " + ", ".join(names)]
    lines += [" ".join(f"{v:5d}" for v in row) + f"   <- {names[i]}" for i, row in enumerate(cm)]
    lines += ["", "Most common mistakes (count: true -> predicted):"] + [f"  {n}: {t} -> {p}" for n, t, p in pairs]
    return acc, "\n".join(lines)


# ── Training ────────────────────────────────────────────────────────────────
def train_stage(stage, args, out_dir):
    d = DATA / f"stage{stage}"
    t0 = time.time()
    train_raw = load(d / "train", LOAD, shuffle=True)
    names = train_raw.class_names
    exclude = set()
    if args.exclude:
        exclude = set(json.loads(Path(args.exclude).read_text()).get(f"stage{stage}", []))
    paths = train_raw.file_paths
    keep = np.array([Path(p).name not in exclude for p in paths])
    labels_all = np.array([names.index(Path(p).parent.name) for p in paths])
    print(f"\nSTAGE {stage}: {names}\n  train {len(paths)} images, excluding {int((~keep).sum())} flagged")

    val_raw = load(d / "val", IMG, class_names=names)
    test_raw = load(d / "test", IMG, class_names=names)

    keep_t = tf.constant(keep)
    train_u8 = to_uint8(train_raw).enumerate().filter(lambda i, xy: tf.gather(keep_t, i)).map(lambda i, xy: xy)
    train_u8 = train_u8.cache()
    n_train = int(keep.sum())
    y_kept = labels_all[keep]

    # sqrt-balanced class weights, as in train_full.py
    counts = np.bincount(y_kept, minlength=len(names)).astype("float32")
    w = np.sqrt(len(y_kept) / (len(names) * counts))
    w = w / w.mean()
    class_weights = {i: float(v) for i, v in enumerate(w)}
    print("  class weights:", {names[i]: round(v, 2) for i, v in class_weights.items()})

    B = args.batch
    train_ds = (train_u8.shuffle(4096, seed=SEED, reshuffle_each_iteration=True).batch(B, drop_remainder=True)
                .map(augment, num_parallel_calls=tf.data.AUTOTUNE)
                .map(lambda x, y: (x, tf.one_hot(y, len(names))), num_parallel_calls=tf.data.AUTOTUNE)
                .prefetch(tf.data.AUTOTUNE))
    val_u8 = to_uint8(val_raw).cache()
    test_u8 = to_uint8(test_raw).cache()
    val_ds = val_u8.batch(B).map(prep_eval).map(lambda x, y: (x, tf.one_hot(y, len(names)))).prefetch(2)
    val_eval = val_u8.batch(B).map(prep_eval).prefetch(2)
    test_eval = test_u8.batch(B).map(prep_eval).prefetch(2)

    # Sanity check: labels still line up with files after caching.
    got = np.concatenate([y.numpy() for _, y in val_u8.batch(512).take(1)])
    want = [names.index(Path(p).parent.name) for p in val_raw.file_paths[:len(got)]]
    assert list(got) == want, "Label/file mismatch in the validation pipeline."

    model, base = build_model(len(names), args.backbone, dropout=args.dropout)
    loss = keras.losses.CategoricalCrossentropy(label_smoothing=args.smoothing)
    steps = n_train // B

    # Phase 1: head only, a few epochs, so the new classifier doesn't wreck the backbone.
    base.trainable = False
    model.compile(keras.optimizers.Adam(1e-3), loss, metrics=["accuracy"])
    model.fit(train_ds, epochs=args.head_epochs, validation_data=val_ds, class_weight=class_weights, verbose=2)

    # Phase 2: everything, AdamW + warm-up + cosine.
    base.trainable = True
    for l in base.layers:   # keep BatchNorm statistics from ImageNet; small batches make them noisy
        if isinstance(l, layers.BatchNormalization):
            l.trainable = False
    sched = WarmupCosine(args.lr, steps * args.epochs, steps)
    opt = keras.optimizers.AdamW(learning_rate=sched, weight_decay=args.wd)
    model.compile(opt, loss, metrics=["accuracy"])
    ckpt = out_dir / f"stage{stage}_best.weights.h5"
    cbs = [keras.callbacks.ModelCheckpoint(str(ckpt), monitor="val_accuracy", save_best_only=True,
                                           save_weights_only=True, verbose=0),
           keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=args.patience, verbose=1)]
    hist = model.fit(train_ds, epochs=args.epochs, validation_data=val_ds, class_weight=class_weights,
                     callbacks=cbs, verbose=2)
    model.load_weights(str(ckpt))

    # Save a clean float32 copy.
    keras.mixed_precision.set_global_policy("float32")
    clean, _ = build_model(len(names), args.backbone, weights=None, dropout=args.dropout)
    clean.set_weights(model.get_weights())
    path = out_dir / f"stage{stage}_model.keras"
    clean.save(str(path))
    (out_dir / f"stage{stage}_classes.json").write_text(json.dumps(names, indent=2))
    if args.mixed:
        keras.mixed_precision.set_global_policy("mixed_float16")

    results = {}
    for tta in (False, True):
        tag = "tta" if tta else "plain"
        pv, yv = evaluate(clean, val_eval, names, tta)
        pt, yt = evaluate(clean, test_eval, names, tta)
        va, _ = report(stage, names, pv, yv, "VALIDATION")
        ta, text = report(stage, names, pt, yt, "TEST" + (" (with flip TTA)" if tta else ""))
        print("\n" + text)
        (out_dir / f"stage{stage}_test_report{'_tta' if tta else ''}.txt").write_text(text)
        results[tag] = dict(val_accuracy=va, test_accuracy=ta)
        if not tta:
            np.save(out_dir / f"stage{stage}_val_probs.npy", pv)
            np.save(out_dir / f"stage{stage}_test_probs.npy", pt)

    # Training-set losses, used to find likely mislabelled photos.
    if args.score_train:
        tr_plain = to_uint8(load(d / "train", IMG, class_names=names)).batch(B).map(prep_eval)
        ptr, ytr = evaluate(clean, tr_plain, names, True)
        np.save(out_dir / f"stage{stage}_train_probs.npy", ptr)
        (out_dir / f"stage{stage}_train_files.json").write_text(json.dumps([Path(p).name for p in paths]))

    minutes = (time.time() - t0) / 60
    results.update(n_train=n_train, minutes=round(minutes, 1), epochs_run=len(hist.history["loss"]),
                   best_val_accuracy_during_training=float(max(hist.history["val_accuracy"])), classes=names)
    print(f"\nSTAGE {stage} done in {minutes:.1f} min: test {results['plain']['test_accuracy']*100:.2f}% "
          f"(TTA {results['tta']['test_accuracy']*100:.2f}%)")
    keras.backend.clear_session()
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--backbone", default="b0", choices=list(BACKBONES))
    ap.add_argument("--name", default=None, help="output folder under models/candidates/")
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--head-epochs", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--wd", type=float, default=1e-5)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--smoothing", type=float, default=0.1)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--exclude", default=None, help="JSON {stage0: [file names], stage1: [...]} to leave out")
    ap.add_argument("--score-train", action="store_true", help="save training-set predictions for cleaning")
    args = ap.parse_args()

    gpus = tf.config.list_physical_devices("GPU")
    for g in gpus:
        tf.config.experimental.set_memory_growth(g, True)
    args.mixed = bool(gpus)
    if args.mixed:
        keras.mixed_precision.set_global_policy("mixed_float16")
    tf.keras.utils.set_random_seed(SEED)
    print(f"TensorFlow {tf.__version__} | GPU: {[g.name for g in gpus] or 'none'} | backbone {args.backbone}")

    out_dir = ROOT / "models" / "candidates" / (args.name or f"effnetv2{args.backbone}")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    summary["config"] = {k: v for k, v in vars(args).items()}
    for s in args.stage:
        summary[f"stage{s}"] = train_stage(s, args, out_dir)
        summary_path.write_text(json.dumps(summary, indent=2))
    print("\nSaved to", out_dir)


if __name__ == "__main__":
    main()
