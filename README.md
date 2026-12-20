# EEG Realtime Classification

A GRU neural network achieved **87.9% test accuracy** identifying three Minecraft activities from four channels of Muse EEG. The live classifier predicts **wandering, mining, or building** every five seconds.

## What the model learned

The final model correctly classified **684 of 778 EEG windows** held out for testing. It recognized wandering most consistently (243 of 270 windows). Its most frequent mistake was predicting building when the player was mining (28 windows).

The original notebook randomly reserved 30% of EEG windows for testing (seed 123) and also used those windows to monitor training after each epoch. The same player could appear in both sets.

![Test confusion matrix. Rows are recorded activities and columns are predictions, both ordered wandering, mining, building. Row counts: 243, 12, 15; 4, 227, 28; 13, 22, 214.](results/gru-test.png)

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

This command trains a new GRU and saves the model and scores to `outputs/gru`. It splits the data by player, so it measures performance on people outside the training group.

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
