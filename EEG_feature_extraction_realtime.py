"""Compatibility exports for the original Muse feature module."""
from eeg_bci.features.extraction import *  # Re-export the original numerical functions.
from eeg_bci.features.legacy import generate, matrix_from_csv_file
from eeg_bci.features.matrix import get_time_slice


def generate_feature_vectors_from_samples(full_matrix, nsamples, period, state=None,
                                         remove_redundant=True, cols_to_ignore=None):
    return generate(full_matrix, nsamples, period, state, remove_redundant, cols_to_ignore)
