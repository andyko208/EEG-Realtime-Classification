"""EEG window statistics and spectra from the Manso/Campelo feature extractor.

The ordered names are part of the saved classifiers' input contract.
"""
from functools import lru_cache
from itertools import combinations, combinations_with_replacement

import numpy as np
from scipy import fft, linalg, stats


def _names(metric, count):
    return [f"{metric}_{channel}" for channel in range(count)]


def feature_mean(matrix):
    return np.mean(matrix, axis=0), _names("mean", matrix.shape[1])


def feature_max(matrix):
    return np.max(matrix, axis=0), _names("max", matrix.shape[1])


def feature_min(matrix):
    return np.min(matrix, axis=0), _names("min", matrix.shape[1])


def feature_stddev(matrix):
    return np.std(matrix, axis=0, ddof=1), _names("std", matrix.shape[1])


def _half_difference(statistic, metric, h1, h2):
    return statistic(h2)[0] - statistic(h1)[0], _names(f"{metric}_d_h2h1", h1.shape[1])


def feature_mean_d(h1, h2):
    return _half_difference(feature_mean, "mean", h1, h2)


def feature_stddev_d(h1, h2):
    return _half_difference(feature_stddev, "std", h1, h2)


def feature_max_d(h1, h2):
    return _half_difference(feature_max, "max", h1, h2)


def feature_min_d(h1, h2):
    return _half_difference(feature_min, "min", h1, h2)


def _quarter_metrics(metric):
    for i in range(1, 5):
        yield f"{metric}_q{i}"
    for i, j in combinations(range(1, 5), 2):
        yield f"{metric}_d_q{i}q{j}"


def _quarters(statistic, metric, quarters):
    values = [statistic(q)[0] for q in quarters]
    differences = [a - b for a, b in combinations(values, 2)]
    names = [name for m in _quarter_metrics(metric) for name in _names(m, quarters[0].shape[1])]
    return np.concatenate(values + differences), names


def feature_mean_q(q1, q2, q3, q4):
    return _quarters(feature_mean, "mean", (q1, q2, q3, q4))


def feature_max_q(q1, q2, q3, q4):
    return _quarters(feature_max, "max", (q1, q2, q3, q4))


def feature_min_q(q1, q2, q3, q4):
    return _quarters(feature_min, "min", (q1, q2, q3, q4))


def feature_moments(matrix):
    skew = stats.skew(matrix, axis=0, bias=False)
    kurtosis = stats.kurtosis(matrix, axis=0, bias=False)
    return np.concatenate([skew, kurtosis]), _names("skew", matrix.shape[1]) + _names("kurt", matrix.shape[1])


def _upper_names(metric, count):
    return [f"{metric}_{i}_{j}" for i, j in combinations_with_replacement(range(count), 2)]


def feature_covariance_matrix(matrix):
    cov = np.atleast_2d(np.cov(matrix.T))
    return cov[np.triu_indices(len(cov))], _upper_names("covM", len(cov)), cov


def feature_eigenvalues(covM):
    return np.linalg.eigvals(covM), _names("eigenval", len(covM))


def feature_logcov(covM):
    log_cov = linalg.logm(covM)
    return np.abs(log_cov[np.triu_indices(len(covM))]), _upper_names("logcovM", len(covM)), log_cov


@lru_cache(maxsize=32)
def _fft_bins(count, period, mains_f, filter_mains, filter_DC):
    # The training data uses this inclusive frequency grid.
    freqs = np.linspace(0., 1. / (2. * (period / count)), count // 2)
    keep = np.ones(len(freqs), dtype=bool)
    if filter_DC:
        keep[0] = False
    if filter_mains:
        keep &= np.abs(freqs - mains_f) > 1.
    return freqs[keep], keep


def _fft_names(freqs, n_channels, ntop, get_power_spectrum):
    names = [f"topFreq_{rank}_{ch}" for ch in range(n_channels)
             for rank in range(1, min(len(freqs), ntop) + 1)]
    if get_power_spectrum:
        tenths = (10 * np.round(freqs, 1)).astype(int)
        names.extend(f"freq_{f:03d}_{ch}" for ch in range(n_channels) for f in tenths)
    return names


def feature_fft(matrix, period=1., mains_f=50., filter_mains=True, filter_DC=True,
                normalise_signals=True, ntop=10, get_power_spectrum=True):
    count, n_channels = matrix.shape
    if normalise_signals:
        matrix = -1 + 2 * (matrix - np.min(matrix)) / (np.max(matrix) - np.min(matrix))
    spectrum = np.abs(fft.fft(matrix, axis=0))[:count // 2] * 2 / count
    freqs, keep = _fft_bins(count, period, mains_f, filter_mains, filter_DC)
    spectrum = spectrum[keep]
    indices = np.argsort(spectrum, axis=0)[::-1][:ntop]
    values = freqs[indices].flatten(order="F")
    if get_power_spectrum:
        values = np.concatenate([values, spectrum.flatten(order="F")])
    return values, _fft_names(freqs, n_channels, ntop, get_power_spectrum)


def window_names(nsamples, n_channels):
    """Construct the schema even when the recording contains no complete window."""
    metrics = ["mean", "mean_d_h2h1", *_quarter_metrics("mean"),
               "std", "std_d_h2h1", "skew", "kurt",
               "max", "max_d_h2h1", *_quarter_metrics("max"),
               "min", "min_d_h2h1", *_quarter_metrics("min")]
    names = [name for metric in metrics for name in _names(metric, n_channels)]
    freqs, _ = _fft_bins(nsamples, 1., 50., True, True)
    return (names + _upper_names("covM", n_channels) + _names("eigenval", n_channels)
            + _upper_names("logcovM", n_channels) + _fft_names(freqs, n_channels, 10, True))


def calc_feature_vector(matrix, state=None):
    """Calculate one resampled window. The optional label supports legacy callers."""
    count = len(matrix)
    halves = np.split(matrix, [count // 2])
    quarters = np.split(matrix, [count // 4, count // 2, 3 * count // 4])
    cov_values, cov_names, cov = feature_covariance_matrix(matrix)
    log_values, log_names, _ = feature_logcov(cov)
    parts = [
        feature_mean(matrix), feature_mean_d(*halves), feature_mean_q(*quarters),
        feature_stddev(matrix), feature_stddev_d(*halves), feature_moments(matrix),
        feature_max(matrix), feature_max_d(*halves), feature_max_q(*quarters),
        feature_min(matrix), feature_min_d(*halves), feature_min_q(*quarters),
        (cov_values, cov_names), feature_eigenvalues(cov), (log_values, log_names), feature_fft(matrix),
    ]
    if state is not None:
        parts.append(([state], ["Label"]))
    return np.concatenate([values for values, _ in parts]), [name for _, names in parts for name in names]


__all__ = [name for name in globals() if name.startswith("feature_")] + ["calc_feature_vector"]
