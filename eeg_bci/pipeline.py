"""Classify timestamped EEG batches from a recording or a live inlet."""
import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import BATCH_SECONDS
from .actuation import DirectInput
from .features.matrix import extract
from .models import load_model
from .models.filter import CLASS_NAMES, UNDETERMINED, decide
from .stream.csv import read_recording
from .stream.live import live

DEFAULT_MODEL = "final-gru_1024_dense_256_200.h5"


@dataclass
class Batch:
    index: int
    samples: int
    features: np.ndarray
    names: list
    probabilities: np.ndarray
    decision: int
    carry: list


@dataclass
class Summary:
    batches: int = 0
    rows: int = 0
    skipped_samples: int = 0


def replay(path, chunk_size=256):
    """Yield canonical rows in the order they occur in the recording."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    samples = read_recording(path)
    for start in range(0, len(samples), chunk_size):
        yield samples[start:start + chunk_size]


def _batches(chunks, summary):
    origin = None
    pending = {}
    closed_before = 0
    latest = 0.
    for chunk in chunks:
        if chunk.ndim != 2 or chunk.shape[1] != 5 or not np.isfinite(chunk).all():
            raise ValueError("Expected finite timestamp, TP9, AF7, AF8, TP10 rows")
        for row in chunk:
            if origin is None:
                origin = row[0]
            elapsed = row[0] - origin
            index = int(elapsed // BATCH_SECONDS)
            if index < closed_before:
                raise ValueError("Late sample belongs to an already closed EEG batch")
            pending.setdefault(index, []).append(row)
            latest = max(latest, elapsed)
            # Recorded Muse timestamps sometimes step backwards across boundaries.
            # Hold 100 ms of subsequent data before dispatching a completed batch.
            boundary = int((latest - 0.1) // BATCH_SECONDS)
            if boundary > closed_before:
                for ready in sorted(k for k in pending if k < boundary):
                    yield ready, np.asarray(pending.pop(ready))
                closed_before = boundary
    for index, rows in sorted(pending.items()):
        if (index + 1) * BATCH_SECONDS <= latest:
            yield index, np.asarray(rows)
        else:
            summary.skipped_samples += len(rows)


def run(chunks, model, on_batch=None, actuator=None):
    """Run to EOF. The optional callbacks receive a Batch and a state ID respectively."""
    summary = Summary()
    carry = []
    source = iter(chunks)
    try:
        for index, samples in _batches(source, summary):
            features, names = extract(samples)
            probabilities = model.predict(features, names)
            decision, carry = decide(probabilities, carry)
            summary.batches += 1
            summary.rows += len(features)
            if on_batch is not None:
                on_batch(Batch(index, len(samples), features, names, probabilities, decision, carry.copy()))
            if actuator is not None and decision != UNDETERMINED:
                actuator(decision)
    finally:
        close = getattr(source, "close", None)
        if close is not None:
            close()
    return summary


def log_batch(batch):
    name = CLASS_NAMES[batch.decision] if batch.decision != UNDETERMINED else "undetermined"
    print(f"batch={batch.index} samples={batch.samples} rows={len(batch.features)} state={name}")


def main(argv=None, legacy_model=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=legacy_model is None)
    source.add_argument("--live", action="store_true", help="receive a Muse LSL stream")
    source.add_argument("--replay", type=Path, metavar="CSV")
    parser.add_argument("--model", type=Path, default=legacy_model, required=legacy_model is None)
    parser.add_argument("--chunk-size", type=int, help="input samples per chunk")
    parser.add_argument("--stream-name", help="name of the live LSL outlet")
    parser.add_argument("--actuator", choices=("log", "directinput"), default="log")
    args = parser.parse_args(argv)
    if args.chunk_size is not None and args.chunk_size < 1:
        parser.error("--chunk-size must be positive")
    if args.replay and args.stream_name:
        parser.error("--stream-name applies to --live")
    try:
        actuator = DirectInput() if args.actuator == "directinput" else None
        model = load_model(args.model)
        if args.replay:
            chunks = replay(args.replay, args.chunk_size or 256)
        else:
            chunks = live(args.chunk_size or 12, args.stream_name)
        summary = run(chunks, model, log_batch, actuator)
    except KeyboardInterrupt:
        return 130
    print(f"batches={summary.batches} rows={summary.rows} skipped_samples={summary.skipped_samples}")
    return 0
