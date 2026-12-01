"""Adapters for the original positional-column feature APIs."""
from os import PathLike

import numpy as np

from ..stream.csv import read_recording
from .matrix import extract


def matrix_from_csv_file(file_path):
    if isinstance(file_path, (str, PathLike)):
        return np.loadtxt(file_path, delimiter=",", skiprows=1, ndmin=2)
    return np.asarray(file_path)


def generate(source, nsamples, period, state, remove_redundant, cols_to_ignore):
    ignore = [] if cols_to_ignore is None else cols_to_ignore
    if isinstance(source, (str, PathLike)) and not np.size(ignore):
        samples = read_recording(source)
    else:
        samples = np.delete(matrix_from_csv_file(source), ignore, axis=1)
    matrix, names = extract(samples, nsamples, period, remove_redundant)
    if state is not None:
        matrix = np.column_stack((matrix, np.full(len(matrix), state)))
        names = names + ["Label"]
    return matrix, names
