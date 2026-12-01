"""Exercise the public replay pipeline with the checked-in, frozen GRU."""
import importlib.util
import json
import unittest
from pathlib import Path

import numpy as np

from eeg_bci.dataset import sha256
from eeg_bci.models import load_model
from eeg_bci.pipeline import replay, run


ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "tests/fixtures/legacy"


@unittest.skipUnless(importlib.util.find_spec("tensorflow"), "requires the model install profile")
class ReplayParity(unittest.TestCase):
    def test_full_recording_and_frozen_predictions(self):
        metadata = json.loads((BASELINE / "measurements.json").read_text())
        for filename, digest in metadata["sha256"].items():
            self.assertEqual(sha256(ROOT / filename), digest)
        recording = ROOT / "dataset/raw_dataset/minecraft-state-final/subjecta-building-1.csv"
        model = load_model(ROOT / "saved_models/final-gru_1024_dense_256_200.h5")
        observed = []
        summary = run(replay(recording, chunk_size=17), model, on_batch=observed.append)
        self.assertEqual((summary.batches, summary.rows, summary.skipped_samples), (11, 88, 58))
        with np.load(BASELINE / "reference.npz") as ref:
            for batch, expected in zip(observed, metadata["batches"]):
                np.testing.assert_array_equal(batch.names, ref["feature_names"])
                np.testing.assert_allclose(batch.features, ref[f"features_{batch.index}"],
                                           rtol=1e-7, atol=1e-9)
                probs = ref[f"probabilities_{batch.index}"]
                np.testing.assert_allclose(batch.probabilities, probs, rtol=1e-5, atol=1e-6)
                np.testing.assert_array_equal(batch.probabilities.argmax(axis=1), probs.argmax(axis=1))
                self.assertEqual((batch.samples, len(batch.features), batch.decision, batch.carry),
                                 (expected["samples"], expected["rows"], expected["decision"], expected["carry"]))
