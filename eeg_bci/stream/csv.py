"""Read Muse recordings by channel name while retaining sample order."""
import csv
from pathlib import Path

import numpy as np

from ..config import CHANNELS


def column_indices(header, required):
    for name in required:
        if header.count(name) != 1:
            raise ValueError(f"Expected exactly one {name!r} column, found {header.count(name)}")
    return [header.index(name) for name in required]


def read_recording(path):
    """Return timestamps, TP9, AF7, AF8 and TP10. Ignore auxiliary columns."""
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, [])
        indices = column_indices(header, ("timestamps", *CHANNELS))
        rows = []
        for row in reader:
            if not row:
                continue
            try:
                rows.append([float(row[i]) for i in indices])
            except (ValueError, IndexError) as error:
                raise ValueError(f"{path}, line {reader.line_num}: invalid timestamp or EEG value") from error
    samples = np.asarray(rows, dtype=float).reshape(-1, len(indices))
    if not np.isfinite(samples).all():
        raise ValueError(f"{path}: nonfinite timestamp or EEG value")
    return samples
