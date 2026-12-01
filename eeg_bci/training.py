"""Train a notebook-style GRU or LSTM with grouped validation and a saved run manifest."""
import argparse
from collections import Counter
from importlib import metadata
from itertools import combinations
import hashlib
import json
from pathlib import Path
import platform
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from .dataset import labeled_matrix, recordings, sha256


def split_recordings(selected, group_by, fraction, seed, classes):
    """Assign groups before feature extraction, with all task classes on both sides."""
    if not 0 < fraction < 1:
        raise ValueError("Validation fraction must be between zero and one")
    if group_by not in ("subject", "recording"):
        raise ValueError("Group by subject or recording")
    labels = set(range(classes))
    if {r.label for r in selected} != labels:
        raise ValueError(f"Selected task requires recordings for exactly classes {sorted(labels)}")
    group_labels = {}
    for r in selected:
        group = r.subject if group_by == "subject" else r.path.name
        group_labels.setdefault(group, set()).add(r.label)
    for label in labels:
        if sum(label in group for group in group_labels.values()) < 2:
            raise ValueError(f"Class {label} needs at least two independent {group_by} groups")
    groups = sorted(group_labels)
    np.random.default_rng(seed).shuffle(groups)
    count = min(len(groups) - 1, max(1, round(len(groups) * fraction)))
    # Recording groups have a single class; stratify directly to avoid searching subsets.
    if group_by == "recording":
        valid = set()
        for label in sorted(labels):
            candidates = [g for g in groups if label in group_labels[g]]
            keep = min(len(candidates) - 1, max(1, round(len(candidates) * fraction)))
            valid.update(candidates[:keep])
    else:
        for candidate in combinations(groups, count):
            valid = set(candidate)
            train_labels = set().union(*(group_labels[g] for g in groups if g not in valid))
            valid_labels = set().union(*(group_labels[g] for g in valid))
            if train_labels == valid_labels == labels:
                break
        else:
            raise ValueError(f"No class-complete holdout with {count} of {len(groups)} subjects")
    training, validation = [], []
    for r in selected:
        group = r.subject if group_by == "subject" else r.path.name
        (validation if group in valid else training).append(r)
    return training, validation


def membership(selected):
    return [{"recording": r.path.name, "subject": r.subject, "label": r.label} for r in selected]


def build_model(tf, architecture, width, classes, units, dense_units):
    inputs = tf.keras.Input(shape=(width,))
    sequence = tf.keras.layers.Reshape((width, 1))(inputs)
    layer = {"gru": tf.keras.layers.GRU, "lstm": tf.keras.layers.LSTM}[architecture]
    hidden = layer(units, return_sequences=True)(sequence)
    hidden = tf.keras.layers.Dense(dense_units, activation="relu")(hidden)
    flat = tf.keras.layers.Flatten()(hidden)
    outputs = tf.keras.layers.Dense(classes, activation="softmax")(flat)
    model = tf.keras.Model(inputs, outputs)
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def revision():
    package = Path(__file__).resolve().parent
    if not (package.parent / ".git").exists():
        return None
    try:
        result = subprocess.run(["git", "-C", str(package), "rev-parse", "HEAD"],
                                capture_output=True, text=True)
    except FileNotFoundError:
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8")


def train(directory, output, *, model="gru", group_by="subject", seed=123,
          validation_fraction=0.3, classes=3, epochs=None, units=256, dense_units=16,
          batch_size=32):
    from .models.filter import CLASS_NAMES
    import tensorflow as tf

    directory, output = Path(directory), Path(output)
    if output.exists():
        raise FileExistsError(f"Choose a new run directory: {output}")
    if model not in ("gru", "lstm") or classes not in (3, 4):
        raise ValueError("Select a GRU or LSTM and a three- or four-class task")
    if epochs is None:
        epochs = {"gru": 50, "lstm": 100}[model]
    if min(epochs, units, dense_units, batch_size) < 1:
        raise ValueError("Epochs, layer sizes, and batch size must be positive")

    selected = recordings(directory)
    training, validation = split_recordings(selected, group_by, validation_fraction, seed, classes)
    input_hashes = {r.path.name: sha256(r.path) for r in selected}
    train_rows, names, _ = labeled_matrix(training)
    val_rows, _, _ = labeled_matrix(validation)
    if input_hashes != {r.path.name: sha256(r.path) for r in selected}:
        raise ValueError("Source recordings changed during extraction")
    x, y = train_rows[:, :-1], train_rows[:, -1].astype(int)
    vx, vy = val_rows[:, :-1], val_rows[:, -1].astype(int)
    if set(y) != set(range(classes)) or set(vy) != set(range(classes)):
        raise ValueError("Each class must produce windows on both sides of the split")
    tf.keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()
    network = build_model(tf, model, x.shape[1], classes, units, dense_units)
    network.fit(x, y, epochs=epochs, batch_size=batch_size, validation_data=(vx, vy), verbose=2)
    probabilities = network.predict(vx, verbose=0)
    if not np.isfinite(probabilities).all():
        raise ValueError("Validation produced nonfinite class probabilities")
    predictions = probabilities.argmax(axis=1)
    confusion = np.zeros((classes, classes), dtype=int)
    np.add.at(confusion, (vy, predictions), 1)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        run = Path(temporary) / "run"
        run.mkdir()
        weights = run / "model.keras"
        network.save(weights)
        restored = tf.keras.models.load_model(weights, compile=False).predict(vx, verbose=0)
        np.testing.assert_allclose(restored, probabilities, rtol=1e-5, atol=1e-6)
        np.testing.assert_array_equal(predictions, restored.argmax(axis=1))
        schema = {"feature_names": names, "class_names": list(CLASS_NAMES[:classes]),
                  "model_sha256": sha256(weights)}
        write_json(run / "model.json", schema)
        split = {"group_by": group_by, "seed": seed, "validation_fraction": validation_fraction,
                 "training": membership(training), "validation": membership(validation)}
        write_json(run / "split.json", split)
        versions = {dist.metadata["Name"]: dist.version for dist in metadata.distributions()}
        environment_hash = hashlib.sha256(json.dumps(versions, sort_keys=True).encode()).hexdigest()
        metrics = {"validation_accuracy": float(np.mean(predictions == vy)),
                   "correct": int(np.sum(predictions == vy)), "total": len(vy),
                   "confusion_true_by_predicted": confusion.tolist(),
                   "reload_max_abs_difference": float(np.max(np.abs(restored - probabilities)))}
        package = Path(__file__).resolve().parent
        sources = {p.relative_to(package).as_posix(): sha256(p) for p in sorted(package.rglob("*.py"))}
        report = {
            "dataset": directory.name, "input_sha256": input_hashes, "source_sha256": sources,
            "code_revision": revision(), "python": platform.python_version(), "platform": platform.platform(),
            "packages": versions, "environment_sha256": environment_hash,
            "devices": [d.name for d in tf.config.list_logical_devices()],
            "model": model, "epochs": epochs, "units": units, "dense_units": dense_units,
            "batch_size": batch_size, "optimizer": "adam", "seed": seed,
            "training_subjects": sorted({r.subject for r in training}),
            "validation_subjects": sorted({r.subject for r in validation}),
            "training_class_counts": dict(Counter(map(int, y))),
            "validation_class_counts": dict(Counter(map(int, vy))), "metrics": metrics,
            "split_sha256": sha256(run / "split.json"), "model_sha256": schema["model_sha256"],
        }
        write_json(run / "run.json", report)
        run.rename(output)
    return metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", choices=("gru", "lstm"), default="gru")
    parser.add_argument("--group-by", choices=("subject", "recording"), default="subject")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--validation-fraction", type=float, default=0.3)
    parser.add_argument("--classes", type=int, choices=(3, 4), default=3)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--units", type=int, default=256)
    parser.add_argument("--dense-units", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=32)
    metrics = train(**vars(parser.parse_args(argv)))
    print(json.dumps(metrics, indent=2))
