import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from eeg_bci.actuation import DirectInput
from eeg_bci.models import Classifier, load_model, schema_hash
from eeg_bci.models.filter import decide
from eeg_bci.pipeline import Summary, _batches, run
from eeg_bci.stream.live import live


class RuntimeTests(unittest.TestCase):
    def test_chunk_boundaries_and_backwards_timestamps(self):
        times = [100., 104.99, 105.01, 104.995, 105.2, 110., 110.01]
        samples = np.column_stack([times] * 5)
        for size in (1, 3, 256):
            summary = Summary()
            chunks = (samples[i:i + size] for i in range(0, len(samples), size))
            batches = list(_batches(chunks, summary))
            self.assertEqual([i for i, _ in batches], [0, 1])
            np.testing.assert_array_equal(batches[0][1][:, 0], [100., 104.99, 104.995])
            np.testing.assert_array_equal(batches[1][1][:, 0], [105.01, 105.2])
            self.assertEqual(summary.skipped_samples, 2)

    def test_legacy_filter_threshold_carry_and_scan(self):
        probs = [[0.1, 0.9, 0.]] * 5
        self.assertEqual(decide(probs[:4]), (4, [1, 1]))
        self.assertEqual(decide(probs), (1, [1, 1]))
        self.assertEqual(decide(probs[:3], [1, 1]), (1, [1, 1]))
        self.assertEqual(decide([[0.101, 0.899, 0.]] * 5), (4, []))
        tail = [[0., 0., 1.]] * 3
        self.assertEqual(decide(probs + tail), (1, [2, 2]))
        self.assertEqual(decide(probs + tail * 2), (2, [2, 2]))

    def test_wrong_feature_order_and_invalid_probabilities(self):
        model = MagicMock()
        classifier = Classifier(model.predict, schema_hash(["a", "b"]), ["wandering", "mining", "building"])
        with self.assertRaisesRegex(ValueError, "schema"):
            classifier.predict(np.ones((1, 2)), ["b", "a"])
        model.predict.assert_not_called()
        model.predict.return_value = np.zeros((1, 3))
        with self.assertRaisesRegex(ValueError, "probability distribution"):
            classifier.predict(np.ones((1, 2)), ["a", "b"])

    def test_unknown_joblib_rejected_before_deserialization(self):
        joblib = MagicMock()
        with TemporaryDirectory() as tmp, patch.dict(sys.modules, joblib=joblib):
            path = Path(tmp) / "xgb.joblib"
            path.write_bytes(b"unrecognized archive")
            with self.assertRaisesRegex(ValueError, "original"):
                load_model(path)
        joblib.load.assert_not_called()

    def test_interrupt_closes_source_and_releases_all_held_controls(self):
        actuator = object.__new__(DirectInput)
        actuator.device = MagicMock()
        closed = []

        def chunks():
            try:
                yield np.column_stack([[0., 5.2]] * 5)
            finally:
                closed.append(True)

        model = MagicMock()
        model.predict.return_value = np.array([[0., 0., 1.]] * 5)
        with patch("eeg_bci.pipeline.extract", return_value=(np.ones((5, 2)), ["a", "b"])), \
                patch("eeg_bci.actuation.time.sleep", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                run(chunks(), model, actuator=actuator)
        self.assertEqual(closed, [True])
        self.assertEqual([c.args for c in actuator.device.keyUp.call_args_list], [("s",), ("1",)])
        actuator.device.mouseUp.assert_called_once_with(button="right")

    def test_lsl_adapter_selects_channels_and_closes_inlet(self):
        names = ["TP10", "AF7", "unused", "TP9", "AF8"]
        channel = MagicMock()
        channel.child_value.side_effect = names
        channel.next_sibling.return_value = channel
        inlet = MagicMock()
        info = inlet.info.return_value
        info.desc.return_value.child.return_value.first_child.return_value = channel
        info.channel_count.return_value = len(names)
        inlet.pull_chunk.return_value = ([[4, 2, 99, 1, 3]], [5.5])
        pylsl = SimpleNamespace(StreamInlet=MagicMock(return_value=inlet), resolve_byprop=MagicMock(return_value=[MagicMock()]))
        with patch.dict(sys.modules, pylsl=pylsl):
            stream = live()
            np.testing.assert_array_equal(next(stream), [[5.5, 1., 2., 3., 4.]])
            stream.close()
        inlet.close_stream.assert_called_once()


if __name__ == "__main__":
    unittest.main()
