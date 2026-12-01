import json
from pathlib import Path
from tempfile import TemporaryDirectory
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
import unittest

import numpy as np

from eeg_bci.dataset import Recording, export, sha256
from eeg_bci.training import revision, split_recordings
from EEG_generate_training_matrix import gen_training_matrix


class TrainingDataTests(unittest.TestCase):
    def test_subject_holdout_separates_all_trials_and_classes(self):
        files = [Recording(Path(f"{subject}-{label}-1.csv"), subject, label)
                 for subject in ("a", "b", "c", "d") for label in range(3)]
        first = split_recordings(files, "subject", 0.25, 123, 3)
        self.assertEqual(first, split_recordings(files, "subject", 0.25, 123, 3))
        train, validation = first
        self.assertTrue({r.subject for r in train}.isdisjoint(r.subject for r in validation))
        self.assertEqual({r.label for r in validation}, {0, 1, 2})
        with self.assertRaisesRegex(ValueError, "independent"):
            split_recordings(files[:3], "subject", 0.25, 123, 3)
        with self.assertRaisesRegex(ValueError, "exactly classes"):
            split_recordings(files, "subject", 0.25, 123, 4)

    def test_recording_holdout_stratifies_whole_trials(self):
        files = [Recording(Path(f"a-{label}-{trial}.csv"), "a", label)
                 for label in range(3) for trial in range(2)]
        train, validation = split_recordings(files, "recording", 0.3, 123, 3)
        self.assertTrue(set(train).isdisjoint(validation))
        self.assertEqual(sorted(r.label for r in train), [0, 1, 2])
        self.assertEqual(sorted(r.label for r in validation), [0, 1, 2])

    def test_export_retains_stable_labels_and_row_provenance(self):
        recording = (Path(__file__).resolve().parents[1] / "dataset/raw_dataset"
                     / "minecraft-state-final/subjecta-building-1.csv")
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            path = directory / "subjecta-concentrating-1.csv"
            path.write_bytes(b"".join(recording.read_bytes().splitlines(keepends=True)[:1001]))
            dest = directory / "run"
            with ThreadPoolExecutor(max_workers=2) as workers:
                jobs = [workers.submit(export, directory, dest) for _ in range(2)]
            successes = [job.result() for job in jobs if job.exception() is None]
            self.assertEqual(len(successes), 1)
            row_count = successes[0]
            output = dest / "matrix.csv"
            expected_hash = sha256(output)
            manifest = dest / "rows.json"
            data = json.loads(manifest.read_text())
            self.assertEqual(data["matrix_sha256"], expected_hash)
            self.assertEqual(len(data["rows"]), row_count)
            self.assertEqual(data["inputs"], {path.name: sha256(path)})
            self.assertEqual(data["rows"][0], {"subject": "subjecta", "recording": path.name,
                                               "window_start_seconds": 0.0})
            matrix = np.loadtxt(output, delimiter=",", skiprows=1)
            self.assertEqual(matrix.shape, (row_count, 989))
            np.testing.assert_array_equal(matrix[:, -1], np.full(row_count, 2))
            repeat = directory / "repeat"
            self.assertEqual(export(directory, repeat), row_count)
            self.assertEqual(sha256(repeat / "matrix.csv"), expected_hash)
            self.assertEqual(sha256(repeat / "rows.json"), sha256(manifest))
            with self.assertRaisesRegex(ValueError, "overwrite"):
                gen_training_matrix(directory, path)
            with self.assertRaises(FileExistsError):
                export(directory, path)
            original_hash = data["inputs"][path.name]
            self.assertEqual(sha256(path), original_hash)

            failed = directory / "incomplete"
            with patch("eeg_bci.dataset.json.dumps", side_effect=ValueError("synthetic write failure")):
                with self.assertRaisesRegex(ValueError, "synthetic"):
                    export(directory, failed)
            self.assertFalse(failed.exists())

    def test_git_is_optional_for_installed_training(self):
        with patch("subprocess.run", side_effect=FileNotFoundError):
            self.assertIsNone(revision())
