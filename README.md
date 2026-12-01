# EEG Realtime Classification

A GRU neural network classified **wandering, mining, and building** from four channels of Muse EEG with **87.9% validation accuracy**. The trained model also powers a live classifier that reports a player's activity every five seconds.

## What the model learned

The final model correctly classified **684 of 778 (87.9%) validation examples**. It recognized wandering most consistently (243 of 270 examples). Its most frequent mistake was predicting building when the player was mining (28 examples).

![Confusion matrix. Rows are recorded activities and columns are predictions, both ordered wandering, mining, building. Row counts: 243, 12, 15; 4, 227, 28; 13, 22, 214.](results/gru-validation.png)

Each example is a window of EEG features. The original notebook reserved a random 30% of windows for validation (seed 123). The same player could contribute windows to both training and validation.

## Set up the environment

From the repository root, create and activate a Python 3.10 virtual environment. Choose the commands for your shell.

**macOS or Linux**

```sh
python3.10 -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Then install the classifier with its model dependencies.

```sh
python -m pip install -c requirements/replay-constraints.txt ".[model]"
```

## Classify a saved EEG recording

The command below reads a bundled EEG recording and prints one activity prediction per complete five-second interval. This building session produces 11 predictions. The first is `building`. You can substitute another recording from the same dataset after `--replay`.

```sh
eeg-replay --replay dataset/raw_dataset/minecraft-state-final/subjecta-building-1.csv --model saved_models/final-gru_1024_dense_256_200.h5
```

## Train a model

This command trains a GRU on the bundled recordings, keeps each player in a single data split, and saves the model and validation results to a new output directory.

```sh
eeg-train dataset/raw_dataset/minecraft-state-final outputs/gru --group-by subject --seed 123
```

## Live Minecraft controls

With a Muse EEG stream running, the live classifier prints predicted activities. On Windows, optional game controls translate wandering into movement, mining into a held left click, and building into backward movement while placing blocks.

```sh
python -m pip install ".[model,live]"
eeg-replay --live --model saved_models/final-gru_1024_dense_256_200.h5
```

To enable game input on Windows, run `python -m pip install ".[windows]"` and add `--actuator directinput` to the live command.

## Resources

| Topic | Links |
| --- | --- |
| Experiments | [Experiment notebook](research/EEG_Progress.ipynb) · [GRU training notebook](research/trainings/train_gru.ipynb) · [Final model notes](saved_models/_description.txt) · [Unseen-player evaluation](results/two-subject-gru-replay.json) |
| Implementation | [Classifier code](eeg_bci/pipeline.py) · [BCI processing diagram](research/bci_steps.png) · [Minecraft controls](eeg_bci/actuation/__init__.py) |
| Recordings | [Example EEG files](dataset/raw_dataset/minecraft-state-final/) · [Headset setup](research/muse_setup/) |
| Research references | [Feature extraction source](https://github.com/jordan-bird/eeg-feature-generation) · [Related study](https://www.researchgate.net/publication/328615252_A_Study_on_Mental_State_Classification_using_EEG-based_Brain-Machine_Interface) · [Further reading](https://link.springer.com/chapter/10.1007%2F978-3-030-29933-0_37) |
