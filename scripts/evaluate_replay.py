"""Score full-recording replay against the task labels encoded in filenames."""
import argparse
import json
from pathlib import Path

from eeg_bci.dataset import recordings, sha256
from eeg_bci.models import load_model
from eeg_bci.pipeline import replay, run


def evaluate(directory, model_path, subjects=None):
    model = load_model(model_path)
    rows = []
    decisions = []
    records = []
    selected = recordings(directory)
    if subjects:
        missing = set(subjects) - {r.subject for r in selected}
        if missing:
            raise ValueError(f"Unknown subjects: {sorted(missing)}")
        selected = [r for r in selected if r.subject in subjects]
    for recording in selected:
        if recording.label >= len(model.class_names):
            raise ValueError(f"{recording.path} has a label outside this model’s class set")
        def count(batch):
            rows.extend((recording.label, int(i)) for i in batch.probabilities.argmax(axis=1))
            decisions.append((recording.label, batch.decision))

        summary = run(replay(recording.path), model, on_batch=count)
        records.append({"recording": recording.path.name, "sha256": sha256(recording.path),
                        "batches": summary.batches, "rows": summary.rows,
                        "skipped_samples": summary.skipped_samples})
        print(f"{recording.path.name}: {summary.rows} predictions, {summary.batches} decisions", flush=True)

    def score(pairs, predicted):
        classes = sorted({label for label, _ in pairs})
        confusion = [[sum((actual, guess) == (label, col) for actual, guess in pairs)
                      for col in predicted] for label in classes]
        correct = sum(actual == guess for actual, guess in pairs)
        return {"actual_classes": classes, "predicted_classes": predicted,
                "confusion": confusion, "correct": correct, "count": len(pairs),
                "accuracy": correct / len(pairs) if pairs else None}

    predicted = list(range(len(model.class_names)))
    return {"model": model_path.name, "model_sha256": sha256(model_path),
            "dataset": directory.name, "recordings": records,
            "feature_rows": score(rows, predicted), "batch_decisions": score(decisions, [*predicted, 4])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--subjects", nargs="+", help="only score the named subjects")
    args = parser.parse_args()
    report = evaluate(args.directory, args.model, args.subjects)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for stage in ("feature_rows", "batch_decisions"):
        print(stage, report[stage])
