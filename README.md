# Muse EEG classification for Minecraft

This repository classifies Muse recordings into wandering, mining, and building. The same feature extractor serves training, recorded replay, and live classification. A replay logs one decision per complete five-second batch and exits at the end of the recording.

## Replay a recording

From the repository root, create and activate a Python 3.10 virtual environment. The measured environment is macOS arm64 with Python 3.10.0. The command below pins the reference NumPy and SciPy versions across platforms. On macOS arm64, use `requirements/requirements-macos-arm64.txt` for the full reference lock. CI also defines replay checks for Linux, Windows, and Python 3.11.

```sh
python -m pip install -c requirements/replay-constraints.txt ".[model]"
eeg-replay --replay dataset/raw_dataset/minecraft-state-final/subjecta-building-1.csv --model saved_models/final-gru_1024_dense_256_200.h5
```

Expect 11 batches, 88 row predictions, and 58 skipped samples in the incomplete final batch. The first two decisions are building. Once installed, the commands also work from another directory with explicit recording and model paths. The checked-in weights and datasets live in the checkout.

The seven bundled Keras H5 models use the model profile. For the original XGBoost classifier, install the `xgb` extra and pass `--model saved_models/xgb.joblib`. On the tested Mac, building XGBoost 1.4.2 with modern CMake required `CMAKE_POLICY_VERSION_MINIMUM=3.5 python -m pip install ".[xgb]"`.

## Extract features and train

```sh
eeg-extract dataset/raw_dataset/minecraft-state-final outputs/features
eeg-train dataset/raw_dataset/minecraft-state-final outputs/gru --model gru --group-by subject --seed 123
eeg-replay --replay dataset/raw_dataset/minecraft-state-final/subjecta-mining-1.csv --model outputs/gru/model.keras
```

Use a new output directory for each export or training run. Extraction writes `matrix.csv` and `rows.json`, with the source recording, subject, and window start for each row. It selects TP9, AF7, AF8, and TP10 by name. A base install (`python -m pip install .`) suffices for extraction.

Training splits whole subjects before windowing. The run directory contains the model, ordered features and classes, split membership, environment, input hashes, and validation metrics. Choose `--model lstm` for the historical LSTM architecture or `--group-by recording` for a recording-level evaluation. For labeled stationary recordings, `--classes 4` requires sufficient independent groups for all four classes. The original notebooks and UTF-16 requirements remain available for historical experiments.

## Live acquisition and Minecraft controls

Start a named EEG outlet using your Muse setup, then install the live profile and run the classifier. The inlet requires liblsl. The existing vendored MuseLSL tools and BlueMuse acquisition workflow remain available in the checkout. On Windows the live adapter attempts to open BlueMuse when the default EEG outlet is missing. Start streaming in BlueMuse and rerun the command.

```sh
python -m pip install ".[model,live]"
eeg-replay --live --model saved_models/final-gru_1024_dense_256_200.h5
```

Use `--stream-name NAME` when multiple outlets are visible. Logging is the default on all platforms. On Windows, install `.[windows]` and select `--actuator directinput` to send game inputs to the focused application. Inputs run synchronously. Physical headset timing and game input have yet to be measured.

| State | Enabled Windows action |
| --- | --- |
| Wandering | Move forward with turns and lateral movement |
| Mining | Aim down and hold the left mouse button |
| Building | Select slot 1, move backward, and hold the right mouse button |
| Stationary | Wait, when produced by a four-class model |
| Undetermined | No input |

## Code and verification

Follow a decision from `eeg_bci/stream/` through `features/matrix.py`, `models/`, and `pipeline.py` to `actuation/`. Dataset assembly and grouped training live in `dataset.py` and `training.py`. The root-level legacy Python entry points delegate to the package.

```sh
python -m unittest discover -s tests -v
python scripts/evaluate_replay.py dataset/raw_dataset/minecraft-state-final saved_models/final-gru_1024_dense_256_200.h5 replay-results.json
```

The original project observed that stabilized EEG can yield persistent single-state predictions.

## Project background

![BCI processing steps](bci_steps.png)

- [Mental-state classification study](https://www.researchgate.net/publication/328615252_A_Study_on_Mental_State_Classification_using_EEG-based_Brain-Machine_Interface)
- [EEG classification research](https://link.springer.com/chapter/10.1007%2F978-3-030-29933-0_37)
- [Original EEG feature generation](https://github.com/jordan-bird/eeg-feature-generation)

Project contact: peanut61313@gmail.com
