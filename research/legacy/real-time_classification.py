"""Legacy live entry point. Model selection and replay are also available."""
from pathlib import Path

from eeg_bci.pipeline import DEFAULT_MODEL, main as run_classifier


def main(argv=None):
    model = Path(__file__).resolve().parents[2] / "saved_models" / DEFAULT_MODEL
    return run_classifier(argv, legacy_model=model)


if __name__ == "__main__":
    raise SystemExit(main())
