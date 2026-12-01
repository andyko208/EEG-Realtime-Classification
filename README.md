# Muse EEG classification for Minecraft

**Can a four-channel Muse headset distinguish wandering, mining, and building in Minecraft?** This project replays a player's EEG recording and predicts the activity once every five seconds.

In subject A's building session, the first two predictions matched the recorded task. On the reference Mac, replay reproduced the original classifier's features and probabilities exactly for both windows. You can run the same recording without a headset. [Recording](dataset/raw_dataset/minecraft-state-final/subjecta-building-1.csv) · [Replay pipeline](eeg_bci/pipeline.py) · [Reference measurements](tests/fixtures/legacy/measurements.json)

```text
Recording label       0-5 seconds       5-10 seconds
building              building          building
```

## Results

Each score counts five-second decisions that match the activity in the recording's filename. An undetermined decision counts as incorrect.

| Model | Recordings evaluated | Correct decisions |
| --- | --- | ---: |
| Default GRU | Development recordings from eight people (24 sessions) | [259/264 (98.11%)](results/default-gru-replay.json) |
| GRU trained on subjects A and B | Six other people, C through H (18 sessions) | [51/198 (25.76%)](results/two-subject-gru-replay.json) |

The default model's original training assignments are unknown. Its score describes replay on the development recordings. The second model performed poorly on participants outside its training group. The models use different weights and cohorts, so the difference between scores cannot measure the effect of the cleanup.

## Replay the example

From the repository root with a Python 3.10 virtual environment active, run:

```sh
python -m pip install -c requirements/replay-constraints.txt ".[model]"
eeg-replay --replay dataset/raw_dataset/minecraft-state-final/subjecta-building-1.csv --model saved_models/final-gru_1024_dense_256_200.h5
```

Expect 11 complete batches and 88 row predictions. Replay skips the final 58 samples and exits. The reference run used macOS on Apple silicon. [Reference environment](requirements/requirements-macos-arm64.txt)

<details>
<summary>Extract features, train a model, or use XGBoost</summary>

```sh
eeg-extract dataset/raw_dataset/minecraft-state-final outputs/features
eeg-train dataset/raw_dataset/minecraft-state-final outputs/gru --model gru --group-by subject --seed 123
eeg-replay --replay dataset/raw_dataset/minecraft-state-final/subjecta-mining-1.csv --model outputs/gru/model.keras
```

Use a new output directory for each export or training run. Extraction writes `matrix.csv` and `rows.json`, with the source recording, subject, and window start for each row. It selects TP9, AF7, AF8, and TP10 by name. A base install (`python -m pip install .`) suffices for extraction.

Training splits whole subjects before windowing. The run directory contains the model, ordered features and classes, split membership, environment, input hashes, and validation metrics. Choose `--model lstm` for the historical LSTM architecture or `--group-by recording` for a recording-level evaluation. For labeled stationary recordings, `--classes 4` requires sufficient independent groups for all four classes. The original notebooks and pinned dependencies are in [research/](research/).

The seven bundled Keras H5 models use the model profile. For the original XGBoost classifier, install the `xgb` extra and pass `--model saved_models/xgb.joblib`. On the tested Mac, building XGBoost 1.4.2 with modern CMake required `CMAKE_POLICY_VERSION_MINIMUM=3.5 python -m pip install ".[xgb]"`.

</details>

<details>
<summary>Live Muse acquisition and optional Minecraft controls</summary>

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

The original project observed that stabilized EEG can yield persistent single-state predictions.

</details>

<details>
<summary>Reproduce the evaluation</summary>

```sh
python -m unittest discover -s tests -v
python scripts/evaluate_replay.py dataset/raw_dataset/minecraft-state-final saved_models/final-gru_1024_dense_256_200.h5 replay-results.json
python scripts/evaluate_replay.py dataset/raw_dataset/minecraft-state-final saved_models/their-gru_dense_50.h5 held-out-results.json --subjects subjectc subjectd subjecte subjectf subjectg subjecth
```

</details>

<details>
<summary>Repository layout</summary>

```text
.
|-- dataset/        Recorded EEG and training matrices
|-- saved_models/   Trained classifiers used for replay
|-- results/        Scores by model, recording hashes, and confusion counts
|-- eeg_bci/        Recording -> features -> predictions -> batch decision
|-- scripts/        Training, replay, and evaluation commands
|-- tests/          Automated checks and frozen reference outputs
|-- research/       Original notebooks, symposium poster, and headset setup
|-- muselsl/        Muse acquisition tools
`-- requirements/   Reference environment and replay constraints
```

The root Python files preserve the original script names and notebook imports. The installed commands are defined in [pyproject.toml](pyproject.toml).

</details>

<details>
<summary>Research materials and references</summary>

[Symposium poster](research/SROP_Symposium.pdf) · [Original experiment notebook](research/EEG_Progress.ipynb) · [BCI processing steps](research/bci_steps.png)

- [Mental-state classification study](https://www.researchgate.net/publication/328615252_A_Study_on_Mental_State_Classification_using_EEG-based_Brain-Machine_Interface)
- [EEG classification research](https://link.springer.com/chapter/10.1007%2F978-3-030-29933-0_37)
- [Original EEG feature generation](https://github.com/jordan-bird/eeg-feature-generation)

Project contact: peanut61313@gmail.com

</details>
