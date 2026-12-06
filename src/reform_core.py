"""
reform_core.py — Logic shared by the FastAPI server, the Streamlit app and the scripts.

- Image quality checks (reject blank or tiny photos, warn about dark or blurry ones)
- Temperature-scaled (calibrated) confidence
- Authorised recycler search (CPCB list, nearest by distance)
- Impact log (SQLite) and summary statistics
"""

from __future__ import annotations

import json
import math
import sqlite3
from contextlib import contextmanager
import threading
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data"
RECYCLERS_PATH = DATA_DIR / "recyclers.json"
CALIBRATION_PATH = MODELS_DIR / "calibration.json"

IMG_SIZE = 224
CONF_THRESHOLD = 0.70


# ── Cross-platform model loading ──────────────────────────────────────────────
def patch_keras_h5_paths() -> None:
    """Models saved on Linux store weight paths with '/', Windows looks them up with '\\'. Try both."""
    try:
        from keras.src.saving import saving_lib
    except Exception:
        return
    if getattr(saving_lib.H5IOStore.get, "_reform_patched", False):
        return
    original = saving_lib.H5IOStore.get

    def _get(self, path):
        res = original(self, path)
        if not res and path:
            res = original(self, path.replace("/", "\\") if "/" in path else path.replace("\\", "/"))
        return res

    _get._reform_patched = True
    saving_lib.H5IOStore.get = _get


patch_keras_h5_paths()


# ── Image quality ─────────────────────────────────────────────────────────────
# Thresholds come from the 2,701 test photos: no real photo has contrast (grey-level
# standard deviation) below 9.5 or a shorter side below 96 px. Dark and blurry photos
# do occur in the dataset (e.g. PCBs on black backgrounds), so those only warn.
MIN_SIDE_PX = 64
MIN_CONTRAST_STD = 6.0
DARK_MEAN, DARK_STD = 12.0, 20.0
BRIGHT_MEAN = 245.0
BLUR_LAPLACIAN_VAR = 4.0


def check_image_quality(bgr: np.ndarray) -> dict:
    """Return {"ok", "blocking", "issues": [{"code", "message"}], "metrics"} for a BGR image."""
    issues, blocking = [], False
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    small = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA)
    mean, std = float(small.mean()), float(small.std())
    lap = float(cv2.Laplacian(small, cv2.CV_64F).var())

    if min(h, w) < MIN_SIDE_PX:
        issues.append({"code": "too_small", "message": f"The photo is only {w}×{h} pixels. Use a larger photo."})
        blocking = True
    if std < MIN_CONTRAST_STD:
        issues.append({"code": "blank", "message": "The photo looks blank (almost one flat colour). Point the camera at the item."})
        blocking = True
    elif mean < DARK_MEAN and std < DARK_STD:
        issues.append({"code": "too_dark", "message": "The photo is very dark. Add light or move closer to a window."})
    elif mean > BRIGHT_MEAN:
        issues.append({"code": "too_bright", "message": "The photo is washed out. Avoid flash glare and direct sunlight."})
    if not blocking and lap < BLUR_LAPLACIAN_VAR:
        issues.append({"code": "blurry", "message": "The photo looks blurry. Hold the phone steady and tap to focus."})

    return {"ok": not issues, "blocking": blocking, "issues": issues,
            "metrics": {"width": w, "height": h, "brightness": round(mean, 1),
                        "contrast": round(std, 1), "sharpness": round(lap, 1)}}


# ── Calibrated confidence ─────────────────────────────────────────────────────
def apply_temperature(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Softmax(log(p) / T). log(p) equals the logits up to a constant, so this is exact temperature scaling."""
    logits = np.log(np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)) / float(temperature)
    logits -= logits.max(axis=-1, keepdims=True)
    e = np.exp(logits)
    return (e / e.sum(axis=-1, keepdims=True)).astype(np.float32)


def load_temperatures(path: Path = CALIBRATION_PATH) -> dict:
    """{0: T0, 1: T1}; 1.0 (no change) when calibration has not been run."""
    try:
        cal = json.loads(Path(path).read_text(encoding="utf-8"))
        return {0: float(cal["stage0"]["temperature"]), 1: float(cal["stage1"]["temperature"])}
    except Exception:
        return {0: 1.0, 1: 1.0}


# ── Authorised recyclers ──────────────────────────────────────────────────────
def load_recyclers(path: Path = RECYCLERS_PATH) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return {"meta": {}, "recyclers": []}


def haversine_km(lat1, lon1, lat2, lon2) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def maps_url(rec: dict) -> str:
    from urllib.parse import quote_plus
    return "https://www.google.com/maps/search/?api=1&query=" + quote_plus(f"{rec['name']}, {rec['address']}, {rec['state']}")


def find_recyclers(recyclers: list, lat: float | None = None, lon: float | None = None,
                   state: str | None = None, limit: int = 5) -> list:
    """Nearest recyclers to (lat, lon), or all in a state sorted by capacity when no location is given."""
    rows = []
    for r in recyclers:
        if state and r.get("state") != state:
            continue
        item = dict(r, maps_url=maps_url(r))
        if lat is not None and lon is not None:
            if r.get("lat") is None:
                continue
            item["distance_km"] = round(haversine_km(lat, lon, r["lat"], r["lon"]), 1)
        rows.append(item)
    if lat is not None and lon is not None:
        rows.sort(key=lambda r: r["distance_km"])
    else:
        rows.sort(key=lambda r: -(r.get("capacity_tpa") or 0))
    return rows[:limit]


def recycler_states(recyclers: list) -> list:
    return sorted({r["state"] for r in recyclers if r.get("state")})


# ── Impact log ────────────────────────────────────────────────────────────────
# Stores only what was identified and what the user chose to do with it. No images,
# no location, no device identifiers.
EVENT_TYPES = {"scan", "dropoff", "resin_confirmed"}


class ImpactLog:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                event TEXT NOT NULL,
                material TEXT,
                item TEXT,
                hazardous INTEGER NOT NULL DEFAULT 0,
                bfr_risk TEXT,
                polymer TEXT,
                confirmed_by_ocr INTEGER NOT NULL DEFAULT 0,
                on_device INTEGER NOT NULL DEFAULT 0
            )""")

    @contextmanager
    def _connect(self):
        """Open, commit and always close (sqlite3's own context manager doesn't close the connection)."""
        db = sqlite3.connect(self.path, timeout=10)
        try:
            yield db
            db.commit()
        finally:
            db.close()

    def record(self, event: str, material: str | None = None, item: str | None = None,
               hazardous: bool = False, bfr_risk: str | None = None, polymer: str | None = None,
               confirmed_by_ocr: bool = False, on_device: bool = False) -> int:
        if event not in EVENT_TYPES:
            raise ValueError(f"unknown event {event!r}")
        clean = lambda s: (str(s)[:40] if s is not None else None)
        with self._lock, self._connect() as db:
            cur = db.execute(
                "INSERT INTO events (ts, event, material, item, hazardous, bfr_risk, polymer, confirmed_by_ocr, on_device)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (time.time(), event, clean(material), clean(item), int(bool(hazardous)), clean(bfr_risk),
                 clean(polymer), int(bool(confirmed_by_ocr)), int(bool(on_device))))
            return int(cur.lastrowid)

    def summary(self) -> dict:
        with self._connect() as db:
            q = lambda sql, *a: db.execute(sql, a).fetchall()
            scans = q("SELECT COUNT(*) FROM events WHERE event='scan'")[0][0]
            dropoffs = q("SELECT COUNT(*) FROM events WHERE event='dropoff'")[0][0]
            hazardous = q("SELECT COUNT(*) FROM events WHERE event='scan' AND hazardous=1")[0][0]
            bfr = q("SELECT COUNT(*) FROM events WHERE event='scan' AND bfr_risk IN ('medium','high','very high')")[0][0]
            ocr = q("SELECT COUNT(*) FROM events WHERE event='resin_confirmed'")[0][0]
            on_device = q("SELECT COUNT(*) FROM events WHERE event='scan' AND on_device=1")[0][0]
            by_material = dict(q("SELECT material, COUNT(*) FROM events WHERE event='scan' GROUP BY material ORDER BY 2 DESC"))
            by_item = dict(q("SELECT item, COUNT(*) FROM events WHERE event='scan' AND item IS NOT NULL GROUP BY item ORDER BY 2 DESC"))
            by_polymer = dict(q("SELECT polymer, COUNT(*) FROM events WHERE event='resin_confirmed' GROUP BY polymer ORDER BY 2 DESC"))
            dropoff_by_material = dict(q("SELECT material, COUNT(*) FROM events WHERE event='dropoff' GROUP BY material ORDER BY 2 DESC"))
            daily = q("SELECT date(ts, 'unixepoch') AS d, SUM(event='scan'), SUM(event='dropoff') FROM events "
                      "GROUP BY d ORDER BY d DESC LIMIT 30")
        return {
            "scans": scans,
            "dropoffs": dropoffs,
            "dropoff_rate": round(dropoffs / scans, 3) if scans else 0.0,
            "hazardous_flagged": hazardous,
            "bfr_plastics_flagged": bfr,
            "polymers_confirmed_by_ocr": ocr,
            "scans_on_device": on_device,
            "by_material": by_material,
            "by_item": by_item,
            "by_polymer": by_polymer,
            "dropoffs_by_material": dropoff_by_material,
            "daily": [{"date": d, "scans": s or 0, "dropoffs": o or 0} for d, s, o in reversed(daily)],
        }
