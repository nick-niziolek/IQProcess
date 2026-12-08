"""Read the AERPAW A2G SigMF recordings (data/<flight>.sigmf-meta + .sigmf-data).

Follows the reading helpers of github.com/anilgurses/USRP-Channel-Sounder
(post_processing/utils/sigmf_handler.py), adapted to this dataset:
  * One .sigmf-data file holds every capture of a flight (7-13 GB), so the samples are memory-mapped and a
    capture is addressed by its index (read_capture).
  * The waveform and position fields are in the metadata's `a2g:` namespace rather than `core:`.
"""
import json
from pathlib import Path

import numpy as np

EARTH_RADIUS = 6378137.0  # WGS-84 equatorial radius [m]


def read_meta(path):
    """SigMF metadata dict for `path` (either the .sigmf-meta or the .sigmf-data file)."""
    meta = json.loads(Path(path).with_suffix(".sigmf-meta").read_text())
    if meta["global"]["core:datatype"] != "cf32_le":
        raise ValueError("only cf32_le (complex float32, little-endian) data is supported")
    return meta


def read_samples(path):
    """Every I/Q sample of the recording as a read-only complex64 memmap (nothing is loaded yet)."""
    return np.memmap(Path(path).with_suffix(".sigmf-data"), dtype="<c8", mode="r")


def read_capture(meta, samples, index):
    """I/Q of capture `index` (0-based): from its core:sample_start up to the next capture's start."""
    caps = meta["captures"]
    start = caps[index]["core:sample_start"]
    stop = caps[index + 1]["core:sample_start"] if index + 1 < len(caps) else samples.size
    return np.asarray(samples[start:stop], dtype=np.complex128)


def read_reference(path, meta):
    """Stored transmitted burst (`reference`, 4,872 samples) from the NPZ named by a2g:reference_npz."""
    with np.load(Path(path).parent / meta["global"]["a2g:reference_npz"]) as npz:
        return npz["reference"].astype(np.complex128)


def get_trajectory(meta):
    """UAV track from the per-capture telemetry, in metres relative to the (fixed) TX.

    Arrays over the captures that have telemetry (none is logged when no fix lies within 0.2 s of a
    capture): capture index, rx_time [s], east, north, up (UAV AGL - TX AGL) and alt (UAV AGL). Uses a
    flat-earth (equirectangular) projection about the TX, which is adequate over a few km.
    """
    caps = meta["captures"]
    idx = np.array([i for i, c in enumerate(caps) if "a2g:receiver" in c])
    tx = caps[idx[0]]["a2g:transmitter"]
    lat, lon, alt = (np.array([caps[i]["a2g:receiver"][k] for i in idx])
                     for k in ("latitude", "longitude", "altitude_agl_m"))
    return {"index": idx,
            "rx_time": np.array([caps[i]["a2g:rx_time_s"] for i in idx]),
            "east": EARTH_RADIUS * np.radians(lon - tx["longitude"]) * np.cos(np.radians(tx["latitude"])),
            "north": EARTH_RADIUS * np.radians(lat - tx["latitude"]),
            "up": alt - tx["altitude_agl_m"],
            "alt": alt}
