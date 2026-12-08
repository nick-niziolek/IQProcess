"""Scan a flight: ZC peak timing and phase vs. UAV radial velocity, per capture.

Only captures with all 8 ZC peaks are kept: exactly 8 peaks, each within ±1 sample of the 529-sample
repeat grid. For each kept capture it logs:
  mean_dt_us       mean time between ZC peaks, nominally 529 samples = 9.446 µs. Motion scales it by
                   (1 + v_r/c), i.e. ~2e-5 samples at 10 m/s, far below the 1-sample peak resolution.
  mean_dphi_rad    mean phase step between consecutive ZC repeats (signal_processing.peak_phase_step).
  freq_offset_hz   that phase step as a frequency, dphi * fs / (2*pi*529). It is the Doppler shift
                   (-v_r * fc / c, about -11.3 Hz per m/s at 3.4 GHz) plus the TX/RX oscillator offset.
  radial_velocity_mps  from the TX, + away / - towards. The dataset has no velocity logs, only UAV
                   positions (10 Hz fixes, each repeated for ~10 captures), so this is the time derivative
                   of the TX-to-UAV distance at each fix, interpolated to the capture times.
  tx_distance_m    3D TX-to-UAV distance from the same fixes, interpolated to the capture times.

Writes results/<flight>_doppler_scan.csv (one row per kept capture) and a .txt summary next to it.
"""
from pathlib import Path

import numpy as np

from sigmf_handler import get_trajectory, read_capture
from signal_processing import correlate, find_peaks, peak_phase_step
from waveform import GUARD_LEN, SPEED_OF_LIGHT

COLUMNS = ["capture", "rx_time_s", "mean_dt_us", "mean_dphi_rad", "freq_offset_hz", "radial_velocity_mps",
           "tx_distance_m"]
FORMATS = ["%d", "%.9f", "%.6f", "%.6f", "%.1f", "%.3f", "%.2f"]  # of the CSV columns, in order


def tx_geometry(meta):
    """TX-to-UAV distance [m] and radial velocity [m/s] (+ away, - towards) at every capture's rx time.

    Both are NaN for captures outside the telemetry (before the first / after the last fix).
    """
    traj = get_trajectory(meta)
    dist = np.sqrt(traj["east"] ** 2 + traj["north"] ** 2 + traj["up"] ** 2)
    # A position is held until the next fix, so differentiate only where it changes (else dt = 10 ms, dd = 0)
    new = np.r_[True, np.diff(dist) != 0]
    t_fix, d_fix = traj["rx_time"][new], dist[new]
    v_fix = np.gradient(d_fix, t_fix)  # d(dist)/dt: > 0 away from the TX, < 0 towards it
    t_cap = np.array([c["a2g:rx_time_s"] for c in meta["captures"]])
    return (np.interp(t_cap, t_fix, d_fix, left=np.nan, right=np.nan),
            np.interp(t_cap, t_fix, v_fix, left=np.nan, right=np.nan))


def scan(meta, samples, zc, out_csv, stride=1):
    """Scan every `stride`-th capture; write the kept ones to `out_csv` and a summary to the matching .txt."""
    caps, fs = meta["captures"], meta["global"]["core:sample_rate"]
    repeats, period = meta["global"]["a2g:zc_repeats"], zc.size + GUARD_LEN  # 8 repeats, 529 samples apart
    dist, v_r = tx_geometry(meta)
    n_peaks, rows = [], []
    for i in range(0, len(caps), stride):
        xcorr, lags = correlate(read_capture(meta, samples, i), zc)
        peaks = find_peaks(xcorr, lags, zc.size)
        n_peaks.append(peaks.size)
        # Keep only captures whose peaks are the 8 ZC repeats: right count, every spacing 529 ± 1 samples
        if peaks.size == repeats and np.all(np.abs(np.diff(peaks) - period) <= 1):
            dt = np.diff(peaks).mean() / fs  # mean time between consecutive ZC peaks [s]
            dphi = peak_phase_step(xcorr, lags, peaks[0], period, repeats)
            rows.append((i, caps[i]["a2g:rx_time_s"], dt * 1e6, dphi, dphi * fs / (2 * np.pi * period), v_r[i],
                         dist[i]))
        if i % (1000 * stride) == 0:
            print(f"\r  scanning capture {i}/{len(caps)}", end="", flush=True)

    rows = np.array(rows).reshape(-1, len(COLUMNS))
    np.savetxt(out_csv, rows, delimiter=",", header=",".join(COLUMNS), comments="", fmt=FORMATS)
    summary = Path(out_csv).with_suffix(".txt")
    summary.write_text(summarize(meta, np.array(n_peaks), rows, stride, period))
    print(f"\r  kept {len(rows)} of {len(n_peaks)} captures (all {repeats} ZC peaks on the repeat grid): "
          f"{out_csv}, {summary.name}")


def summarize(meta, n_peaks, rows, stride, period):
    """Text report: how many captures were kept or dropped, column statistics, and fits against radial velocity.

    `n_peaks` is the number of peaks found in each scanned capture and `rows` the CSV rows of the kept ones.
    """
    g, fc = meta["global"], meta["captures"][0]["core:frequency"]
    fs, repeats = g["core:sample_rate"], g["a2g:zc_repeats"]
    _, _, dt_us, dphi, f_hz, v, dist = rows.T
    dt_samp = dt_us * 1e-6 * fs
    tel = ~np.isnan(v)  # kept captures that also have UAV telemetry
    out = [f"Doppler scan summary: {meta['captures'][0]['a2g:flight']} ({g['core:dataset']})",
           f"fc {fc / 1e9:.2f} GHz, fs {fs / 1e6:.0f} MS/s, ZC {g['a2g:zc_length']} x {repeats}, "
           f"repeat period {period} samples = {period / fs * 1e6:.6f} us",
           "",
           f"Captures scanned:                  {len(n_peaks)} of {len(meta['captures'])} (stride {stride})",
           f"Kept (all {repeats} ZC peaks):           {len(rows)} ({len(rows) / len(n_peaks) * 100:.1f} %)",
           f"Dropped, no burst (0 peaks):       {np.sum(n_peaks == 0)}",
           f"Dropped, 1-{repeats - 1} peaks:               {np.sum((n_peaks > 0) & (n_peaks < repeats))}",
           f"Dropped, >{repeats} peaks (noise peaks):   {np.sum(n_peaks > repeats)}",
           f"Dropped, {repeats} peaks off the {period}-sample grid: {np.sum(n_peaks == repeats) - len(rows)}",
           f"Kept with UAV telemetry (v_r):     {tel.sum()}"]
    if len(rows):
        robust_std = 1.4826 * np.median(np.abs(f_hz - np.median(f_hz)))
        out += ["",
                "Mean time between ZC peaks",
                f"  mean {dt_us.mean():.6f} us, std {dt_us.std() * 1e3:.3f} ns, min {dt_us.min():.6f} us, "
                f"max {dt_us.max():.6f} us",
                f"  in samples: mean {dt_samp.mean():.4f}; exactly {period}: "
                f"{np.mean(np.isclose(dt_samp, period)) * 100:.1f} %",
                "Mean phase offset between ZC peaks",
                f"  median {np.median(dphi):+.6f} rad, std {dphi.std():.6f} rad",
                "Frequency offset (from the phase offset)",
                f"  median {np.median(f_hz):+.1f} Hz, mean {f_hz.mean():+.1f} Hz, std {f_hz.std():.1f} Hz, "
                f"robust std {robust_std:.1f} Hz (1.4826 x MAD; std is inflated by weak captures)",
                f"  5-95th pct {np.percentile(f_hz, 5):+.1f} to {np.percentile(f_hz, 95):+.1f} Hz"]
    if tel.sum() > 2:
        v, f_hz, dt_us, dist = v[tel], f_hz[tel], dt_us[tel], dist[tel]
        (slope, icpt), cov = np.polyfit(v, f_hz, 1, cov=True)
        v_max = np.abs(v).max()
        out += ["Radial velocity (+ away from TX)",
                f"  min {v.min():+.2f}, max {v.max():+.2f}, mean |v_r| {np.abs(v).mean():.2f} m/s",
                "TX-to-UAV distance",
                f"  min {dist.min():.1f}, max {dist.max():.1f}, mean {dist.mean():.1f} m",
                "",
                f"Versus radial velocity ({tel.sum()} captures)",
                f"  corr(mean_dt, v_r)        {np.corrcoef(dt_us, v)[0, 1]:+.4f}",
                f"  corr(freq_offset, v_r)    {np.corrcoef(f_hz, v)[0, 1]:+.4f}",
                f"  fit freq_offset = a*v_r + b:  a = {slope:+.2f} +/- {np.sqrt(cov[0, 0]):.2f} Hz/(m/s)"
                f"  (Doppler theory -fc/c = {-fc / SPEED_OF_LIGHT:+.2f}),  b = {icpt:+.1f} +/- "
                f"{np.sqrt(cov[1, 1]):.1f} Hz (oscillator offset)",
                f"  predicted change in mean_dt at |v_r| = {v_max:.1f} m/s: {period * v_max / SPEED_OF_LIGHT:.1e} "
                f"samples (resolution of a {repeats}-peak mean: 1/{repeats - 1} sample)"]
    return "\n".join(out) + "\n"
