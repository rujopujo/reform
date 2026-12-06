"""Unit tests for src/reform_core.py. Run with: python -m unittest discover tests"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import reform_core as core  # noqa: E402


def noise_image(h=480, w=640, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 255, (h, w, 3), dtype=np.uint8)


class QualityTests(unittest.TestCase):
    def test_blank_images_are_rejected(self):
        for value in (0, 128, 255):
            q = core.check_image_quality(np.full((480, 640, 3), value, np.uint8))
            self.assertTrue(q["blocking"], value)
            self.assertIn("blank", [i["code"] for i in q["issues"]])

    def test_tiny_image_is_rejected(self):
        q = core.check_image_quality(noise_image(32, 32))
        self.assertTrue(q["blocking"])
        self.assertIn("too_small", [i["code"] for i in q["issues"]])

    def test_normal_image_passes(self):
        q = core.check_image_quality(noise_image())
        self.assertFalse(q["blocking"])
        self.assertTrue(q["ok"])

    def test_blurry_image_warns_but_is_not_rejected(self):
        img = np.zeros((480, 640, 3), np.uint8)
        img[:, 320:] = 200  # one soft edge
        import cv2
        img = cv2.GaussianBlur(img, (0, 0), 25)
        q = core.check_image_quality(img)
        self.assertFalse(q["blocking"])
        self.assertIn("blurry", [i["code"] for i in q["issues"]])

    def test_real_test_photos_are_never_rejected(self):
        import cv2
        photos = sorted((ROOT / "data").glob("stage*/test/*/*"))[::25]
        self.assertGreater(len(photos), 50)
        for p in photos:
            img = cv2.imread(str(p))
            if img is not None:
                self.assertFalse(core.check_image_quality(img)["blocking"], p.name)


class CalibrationTests(unittest.TestCase):
    def test_temperature_one_is_identity(self):
        p = np.array([0.7, 0.2, 0.1], np.float32)
        np.testing.assert_allclose(core.apply_temperature(p, 1.0), p, atol=1e-6)

    def test_higher_temperature_softens_but_keeps_argmax(self):
        p = np.array([0.96, 0.03, 0.01], np.float32)
        q = core.apply_temperature(p, 1.8)
        self.assertEqual(q.argmax(), p.argmax())
        self.assertLess(q.max(), p.max())
        self.assertAlmostEqual(float(q.sum()), 1.0, places=5)

    def test_calibration_file_is_loaded(self):
        t = core.load_temperatures()
        self.assertGreater(t[0], 0)
        self.assertGreater(t[1], 0)


class RecyclerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = core.load_recyclers()
        cls.rows = cls.data["recyclers"]

    def test_full_cpcb_list_is_present(self):
        self.assertEqual(len(self.rows), 569)
        self.assertIn("source_url", self.data["meta"])
        self.assertTrue(all(r["lat"] is not None for r in self.rows))

    def test_nearest_is_sorted_by_distance(self):
        res = core.find_recyclers(self.rows, lat=12.97, lon=77.59, limit=10)  # Bengaluru
        d = [r["distance_km"] for r in res]
        self.assertEqual(d, sorted(d))
        self.assertEqual(res[0]["state"], "Karnataka")

    def test_state_filter(self):
        res = core.find_recyclers(self.rows, state="Delhi", limit=100)
        self.assertTrue(res)
        self.assertTrue(all(r["state"] == "Delhi" for r in res))

    def test_haversine(self):
        # Delhi to Mumbai is about 1,150 km in a straight line.
        self.assertAlmostEqual(core.haversine_km(28.61, 77.21, 19.08, 72.88), 1150, delta=30)


class ImpactLogTests(unittest.TestCase):
    def test_summary_counts(self):
        with tempfile.TemporaryDirectory() as d:
            log = core.ImpactLog(Path(d) / "impact.db")
            log.record("scan", material="battery", hazardous=True, on_device=True)
            log.record("scan", material="plastic", item="keyboard", bfr_risk="medium")
            log.record("resin_confirmed", material="plastic", item="keyboard", polymer="ABS", confirmed_by_ocr=True)
            log.record("dropoff", material="battery", hazardous=True)
            s = log.summary()
            self.assertEqual(s["scans"], 2)
            self.assertEqual(s["dropoffs"], 1)
            self.assertEqual(s["dropoff_rate"], 0.5)
            self.assertEqual(s["hazardous_flagged"], 1)
            self.assertEqual(s["bfr_plastics_flagged"], 1)
            self.assertEqual(s["polymers_confirmed_by_ocr"], 1)
            self.assertEqual(s["scans_on_device"], 1)
            self.assertEqual(s["by_polymer"], {"ABS": 1})

    def test_unknown_event_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                core.ImpactLog(Path(d) / "impact.db").record("delete_everything")


if __name__ == "__main__":
    unittest.main()
