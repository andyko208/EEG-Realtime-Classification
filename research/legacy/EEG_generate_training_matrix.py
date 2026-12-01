"""Compatibility entry point for legacy notebooks and extraction commands."""
import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from eeg_bci.dataset import labeled_matrix, recordings
from EEG_feature_extraction import generate_feature_vectors_from_samples


def gen_training_matrix(directory_path, output_file, cols_to_ignore=None):
    output = Path(output_file)
    if output.is_file():
        with output.open(encoding="utf-8-sig", newline="") as f:
            if "timestamps" in next(csv.reader(f), []):
                raise ValueError(f"Output would overwrite a recording: {output}")
    selected = recordings(directory_path, exclude=output)
    if cols_to_ignore is None or np.asarray(cols_to_ignore).size == 0:
        data, names, _ = labeled_matrix(selected)
        names = [*names, "Label"]
    else:
        # Earlier notebooks sometimes selected a nonstandard channel set explicitly.
        blocks = []
        for recording in selected:
            values, names = generate_feature_vectors_from_samples(
                str(recording.path), 150, 1.0, recording.label, True, cols_to_ignore)
            blocks.append(values)
        data = np.concatenate(blocks)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / "matrix.csv"
        np.savetxt(staged, data, delimiter=",", header=",".join(names), comments="")
        staged.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output_file", type=Path)
    args = parser.parse_args()
    gen_training_matrix(args.directory, args.output_file)


if __name__ == "__main__":
    main()
