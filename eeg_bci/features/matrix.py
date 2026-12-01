"""Timestamp windows and lagged matrices shared by training and inference."""
import numpy as np
from scipy.signal import resample

from ..config import RESAMPLED_POINTS, WINDOW_SECONDS
from .extraction import calc_feature_vector, window_names


def get_time_slice(full_matrix, start=0., period=1.):
    # Row order matters. Recorded timestamps can step backwards.
    times = full_matrix[:, 0]
    begin = times[0] + start
    first = np.flatnonzero(times <= begin)[-1]
    last = np.flatnonzero(times <= begin + period)[-1]
    return full_matrix[first:last], times[last] - times[first]


def extract(samples, nsamples=RESAMPLED_POINTS, period=WINDOW_SECONDS, remove_redundant=True):
    """Return paired-window features and names from timestamps plus ordered EEG channels."""
    samples = np.asarray(samples, dtype=float)
    if samples.ndim != 2 or samples.shape[1] < 2:
        raise ValueError("Expected a matrix of timestamps and EEG channels")
    if not np.isfinite(samples).all():
        raise ValueError("Recording contains nonfinite timestamps or EEG values")
    if not np.isfinite(period) or period <= 0 or nsamples < 4:
        raise ValueError("Expected a positive period and at least four resampled points")

    n_channels = samples.shape[1] - 1
    rows = []
    previous = None
    start = 0.
    while len(samples):
        window, duration = get_time_slice(samples, start, period)
        if len(window) < 2 or duration < 0.9 * period:
            break
        resampled = resample(window[:, 1:], nsamples, axis=0)
        current, names = calc_feature_vector(resampled)
        if previous is not None:
            rows.append(np.concatenate((previous, current)))
        previous = current
        start += period / 2

    if previous is None:
        names = window_names(nsamples, n_channels)
    paired_names = ["lag1_" + name for name in names] + names
    matrix = np.asarray(rows).reshape(-1, len(paired_names))
    if remove_redundant:
        redundant = {f"lag1_{metric}_{part}_{channel}"
                     for metric in ("mean", "min", "max")
                     for part in ("q3", "q4", "d_q3q4")
                     for channel in range(n_channels)}
        keep = [i for i, name in enumerate(paired_names) if name not in redundant]
        return matrix[:, keep], [paired_names[i] for i in keep]
    return matrix, paired_names
