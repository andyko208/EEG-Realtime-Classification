"""Read an existing Muse LSL EEG outlet in canonical electrode order."""
import os

import numpy as np

from .csv import CHANNELS, column_indices


def live(chunk_size=12, stream_name=None):
    from pylsl import StreamInlet, resolve_byprop

    streams = resolve_byprop("type", "EEG", timeout=2)
    if stream_name:
        streams = [s for s in streams if s.name() == stream_name]
    if not streams:
        if os.name == "nt" and not stream_name:
            os.startfile("bluemuse:")
        raise RuntimeError("No matching EEG stream. Start the Muse outlet and retry.")
    if len(streams) > 1:
        raise RuntimeError("Multiple EEG streams found. Select one with --stream-name.")
    inlet = StreamInlet(streams[0], max_chunklen=chunk_size)
    try:
        info = inlet.info()
        channel = info.desc().child("channels").first_child()
        names = []
        for _ in range(info.channel_count()):
            names.append(channel.child_value("label"))
            channel = channel.next_sibling()
        indices = column_indices(names, CHANNELS)
        while True:
            samples, timestamps = inlet.pull_chunk(timeout=1., max_samples=chunk_size)
            if timestamps:
                yield np.column_stack((timestamps, np.asarray(samples)[:, indices]))
    finally:
        inlet.close_stream()
