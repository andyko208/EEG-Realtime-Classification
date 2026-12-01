"""Compatibility adapter for the original realtime classifier."""
from EEG_feature_extraction_realtime import generate_feature_vectors_from_samples


def gen_training_matrix(full_matrix, cols_to_ignore):
    matrix, _ = generate_feature_vectors_from_samples(
        full_matrix, nsamples=150, period=1., cols_to_ignore=cols_to_ignore,
    )
    return matrix
