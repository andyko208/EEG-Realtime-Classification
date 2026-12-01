import tempfile
import unittest
from pathlib import Path

import numpy as np

from eeg_bci.features.matrix import extract
from eeg_bci.stream.csv import read_recording
from EEG_feature_extraction import generate_feature_vectors_from_samples as from_csv
from EEG_feature_extraction_realtime import generate_feature_vectors_from_samples as from_array

ROOT = Path(__file__).resolve().parents[1]
RECORDING = ROOT / "dataset/raw_dataset/minecraft-state-final/subjecta-building-1.csv"
REFERENCE = ROOT / "tests/fixtures/legacy/reference.npz"


class FeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.samples = read_recording(RECORDING)
        cls.elapsed = cls.samples[:, 0] - cls.samples[0, 0]

    def test_frozen_feature_names_and_values(self):
        with np.load(REFERENCE) as reference:
            for i in range(2):
                chunk = self.samples[(self.elapsed >= i * 5) & (self.elapsed < (i + 1) * 5)]
                matrix, names = extract(chunk)
                np.testing.assert_array_equal(names, reference["feature_names"])
                np.testing.assert_allclose(matrix, reference[f"features_{i}"], rtol=1e-7, atol=1e-9)

    def test_short_prefixes(self):
        with np.load(REFERENCE) as reference:
            for seconds, rows in ((0., 0), (0.5, 0), (1.5, 1)):
                matrix, names = extract(self.samples[self.elapsed < seconds])
                self.assertEqual(matrix.shape, (rows, 988))
                np.testing.assert_array_equal(names, reference["feature_names"])
                if rows:
                    # Only the lag window has the same endpoint as the five-second fixture.
                    lag = np.char.startswith(reference["feature_names"], "lag1_")
                    np.testing.assert_allclose(matrix[0, lag], reference["features_0"][0, lag],
                                               rtol=1e-7, atol=1e-9)
                    self.assertTrue(np.isfinite(matrix).all())

    def test_legacy_file_and_array_entry_points(self):
        chunk = self.samples[self.elapsed < 5.]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "reordered.csv"
            np.savetxt(path, chunk[:, [4, 3, 2, 1, 0]], delimiter=",",
                       header="TP10,AF8,AF7,TP9,timestamps", comments="")
            labeled, names = from_csv(path, 150, 1., state=2)
        values, live_names = from_array(chunk, 150, 1.)
        np.testing.assert_array_equal(labeled[:, :-1], values)
        np.testing.assert_array_equal(labeled[:, -1], 2)
        self.assertEqual(names, live_names + ["Label"])
        explicit, _ = from_array(chunk, 150, 1., cols_to_ignore=-1)
        self.assertEqual(explicit.shape, (8, 735))

    def test_missing_duplicate_and_auxiliary_channels(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.csv"
            for header in ("timestamps,TP10,AF7,AF8", "timestamps,TP10,AF7,AF8,TP9,TP9"):
                path.write_text(header + "\n")
                with self.assertRaisesRegex(ValueError, "TP9"):
                    read_recording(path)
            path.write_text("timestamps,TP10,AF7,AF8,TP9,AUX\n0,4,2,3,1,unused\n")
            np.testing.assert_array_equal(read_recording(path), [[0, 1, 2, 3, 4]])
