"""Build labeled matrices in recording order with a traceable origin for each row."""
import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .config import WINDOW_SECONDS
from .features.matrix import extract
from .stream.csv import read_recording


LABELS = {"wandering": 0, "relaxed": 0, "mining": 1, "neutral": 1,
          "building": 2, "concentrating": 2, "stationary": 3}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class Recording:
    path: Path
    subject: str
    label: int


def recordings(directory, *, exclude=None):
    """Select direct CSV children of one named dataset, retaining legacy test exclusion."""
    directory = Path(directory)
    result = []
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.suffix.lower() != ".csv" or "test" in path.name.lower():
            continue
        if exclude is not None and path.resolve() == Path(exclude).resolve():
            continue
        parts = path.stem.lower().split("-")
        if len(parts) != 3 or not all(parts) or parts[1] not in LABELS:
            raise ValueError(f"Expected <subject>-<state>-<trial>.csv, got {path.name}")
        result.append(Recording(path, parts[0], LABELS[parts[1]]))
    if not result:
        raise ValueError(f"No recordings in {directory}")
    return result


def labeled_matrix(selected):
    blocks = []
    origins = []
    feature_names = None
    for recording in selected:
        samples = read_recording(recording.path)
        values, names = extract(samples)
        if feature_names is None:
            feature_names = list(names)
        elif list(names) != feature_names:
            raise ValueError(f"Inconsistent feature schema in {recording.path}")
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite features in {recording.path}")
        labels = np.full(len(values), recording.label)
        blocks.append(np.column_stack((values, labels)))
        for row in range(len(values)):
            # A row pairs the lag window starting at this offset with the next window.
            origins.append({"recording": recording.path.name, "subject": recording.subject,
                            "window_start_seconds": row * (WINDOW_SECONDS / 2)})
    return np.concatenate(blocks), feature_names, origins


def export(directory, output):
    """Publish matrix.csv and rows.json together as one complete, immutable export."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Choose a new export directory: {output}")
    selected = recordings(directory)
    inputs = {r.path.name: sha256(r.path) for r in selected}
    data, names, origins = labeled_matrix(selected)
    if inputs != {r.path.name: sha256(r.path) for r in selected}:
        raise ValueError("Source recordings changed during extraction")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as work:
        staging = Path(work) / "export"
        staging.mkdir()
        matrix = staging / "matrix.csv"
        np.savetxt(matrix, data, delimiter=",", header=",".join([*names, "Label"]), comments="")
        manifest = {"matrix_sha256": sha256(matrix), "inputs": inputs, "rows": origins}
        (staging / "rows.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        staging.rename(output)
    return len(data)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path, help="new directory for matrix.csv and rows.json")
    args = parser.parse_args(argv)
    print(f"Wrote {export(args.directory, args.output)} labeled rows to {args.output / 'matrix.csv'}")
