"""Stage 1: signal processing of one A2G flight recording (data/<flight>.sigmf-meta + .sigmf-data).

  1. Correlate one capture against the expected Zadoff-Chu (ZC) sequence and plot it
       -> figures/<flight>_capture<N>.png
  2. Scan every capture of the flight for the ZC peak spacing and the phase step between ZC repeats, against
     the UAV radial velocity (doppler_scan.py)
       -> results/<flight>_doppler_scan.csv + .txt, the input of post_process.py

Usage:
    python process.py f11                      # mid-flight capture + full-flight scan
    python process.py f12 --capture 3150 --show
    python process.py f11 --stride 10          # scan every 10th capture only
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import plotting
from doppler_scan import scan
from sigmf_handler import get_trajectory, read_capture, read_meta, read_reference, read_samples
from signal_processing import correlate, find_peaks
from waveform import zc_burst, zc_sequence

HERE = Path(__file__).resolve().parent
DATA_DIR, OUT_DIR, RESULTS_DIR = HERE / "data", HERE / "figures", HERE / "results"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("flight", choices=["f10", "f11", "f12", "f13"], help="flight to process")
    parser.add_argument("--capture", type=int, help="capture index (default: mid-flight; negative counts from the end)")
    parser.add_argument("--stride", type=int, default=1, help="scan every Nth capture of the flight (default: all)")
    parser.add_argument("--show", action="store_true", help="show the figure as well as saving it")
    args = parser.parse_args()

    # 1. Read the SigMF metadata, memory-map the I/Q and pull out one capture (28,000 samples = 0.5 ms)
    path = DATA_DIR / f"{args.flight}.sigmf-meta"
    if not path.exists():
        parser.error(f"{path} not found")
    meta, samples = read_meta(path), read_samples(path)
    g, caps = meta["global"], meta["captures"]
    i = range(len(caps))[len(caps) // 2 if args.capture is None else args.capture]  # IndexError if out of range
    x, fs, rx_time = read_capture(meta, samples, i), g["core:sample_rate"], caps[i]["a2g:rx_time_s"]
    print(f"{args.flight} capture {i}/{len(caps)}: rx time {rx_time:.2f} s, {x.size} samples at {fs / 1e6:.0f} MS/s")

    # 2. Expected waveform from the ZC parameters in the metadata, checked against the stored transmitted burst
    zc = zc_sequence(g["a2g:zc_root"], g["a2g:zc_length"])
    burst = zc_burst(zc, g["a2g:zc_repeats"])
    ref = read_reference(path, meta)  # ZC part + 640-sample OFDM tail
    error = np.abs(burst - ref[:burst.size]).max()
    print(f"  generated ZC burst vs. stored reference[:{burst.size}]: max |error| = {error:.1e}")

    # 3. Correlate with one ZC repeat (as the reference does): one peak per repeat, where each ZC starts
    xcorr, lags = correlate(x, zc)
    peaks = find_peaks(xcorr, lags, zc.size)
    print(f"  {peaks.size} ZC peaks at samples {peaks.tolist()}, spacing {np.diff(peaks).tolist()}")

    # 4. Figure: the capture, and its received ZC samples (aligned to the first peak) against the expected ones
    if peaks.size == 0:
        print(f"  no ZC burst in capture {i}: skipping its figure (try another --capture)")
    else:
        start = peaks[0]
        rx = x[start:start + burst.size]
        expected = burst[:rx.size]
        on = expected != 0  # ZC samples only: drop the zero guards

        fig, ax = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle(f"{args.flight.upper()} capture {i}: rx time {rx_time:.2f} s, "
                     f"fc {caps[i]['core:frequency'] / 1e9:.2f} GHz, fs {fs / 1e6:.0f} MS/s")
        plotting.plot_spectrogram(ax[0, 0], x, fs)
        plotting.plot_correlation(ax[0, 1], xcorr, lags, peaks, fs)
        for a in ax[0]:  # zoom both time axes to the full burst (ZC + OFDM tail), with equal noise on either side
            a.set_xlim(0, (2 * start + ref.size) / fs * 1e6)
        plotting.plot_constellation(ax[1, 0], rx[on], expected[on])
        plotting.plot_trajectory(ax[1, 1], get_trajectory(meta), i)
        fig.tight_layout()

        OUT_DIR.mkdir(exist_ok=True)
        out = OUT_DIR / f"{args.flight}_capture{i}.png"
        fig.savefig(out, dpi=150)
        print(f"  saved {out.relative_to(HERE)}")

    # 5. Whole flight: one CSV row per capture with all 8 ZC peaks, and a .txt summary
    RESULTS_DIR.mkdir(exist_ok=True)
    scan(meta, samples, zc, RESULTS_DIR / f"{args.flight}_doppler_scan.csv", args.stride)
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
