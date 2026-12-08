"""Figure panels for the A2G channel sounder. Each function draws one panel onto a given matplotlib Axes."""
import numpy as np
from scipy import signal, stats

from analysis import binned_median
from waveform import DOPPLER_SLOPE, HZ_PER_RAD


# ---- One capture (process.py) ----

def plot_constellation(ax, rx, expected):
    """I/Q scatter of received samples vs. the expected (transmitted) ZC samples.

    No channel or CFO correction is applied. `rx` is only scaled to the RMS of `expected` so both share the
    axes. An ideal ZC has constant envelope (|x| = 0.85), so its points lie on a circle. The received ZC
    samples should form a ring that is rotated by the channel phase and broadened by noise and multipath.
    """
    rx = rx * np.sqrt(np.mean(np.abs(expected) ** 2) / np.mean(np.abs(rx) ** 2))
    ax.scatter(rx.real, rx.imag, s=2, alpha=0.4, lw=0, label=f"Received ({rx.size} samples)")
    ax.scatter(expected.real, expected.imag, s=12, marker="x", color="k", lw=0.7, label="Expected ZC")
    lim = 1.2 * max(np.percentile(np.abs(rx), 99.5), np.abs(expected).max())
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), xlabel="In-phase (I)", ylabel="Quadrature (Q)",
           title="Constellation (RMS-scaled only)")
    ax.set_aspect("equal")
    ax.legend(loc="upper right", markerscale=3)


def plot_spectrogram(ax, x, fs, nfft=256, hop=64):
    """Short-time PSD of `x`: time [µs] vs. offset from the centre frequency [MHz].

    A root-1 ZC is a discrete linear chirp, so each repeat shows as a sawtooth sweeping the full ±fs/2 band
    once per 401 samples (7.16 µs at 56 MS/s).
    """
    f, t, s = signal.spectrogram(x, fs=fs, window="hann", nperseg=nfft, noverlap=nfft - hop,
                                 detrend=False, return_onesided=False, mode="psd")
    s_db = 10 * np.log10(np.fft.fftshift(s, axes=0) + 1e-30)  # fftshift: put negative freqs first
    im = ax.pcolormesh(t * 1e6, np.fft.fftshift(f) / 1e6, s_db, shading="nearest", cmap="magma",
                       vmin=np.percentile(s_db, 5), vmax=s_db.max())
    ax.figure.colorbar(im, ax=ax, label="PSD [dB re FS²/Hz]")
    ax.set(xlabel="Time within capture [µs]", ylabel="Offset from fc [MHz]", title="Spectrogram")


def plot_correlation(ax, xcorr, lags, peaks, fs):
    """Matched-filter output |xcorr| [dB re max] vs. lag [µs]. Triangles mark the detected ZC starts.

    Lag = the sample where the ZC starts in the capture, so this shares a time axis with the spectrogram.
    """
    db = 20 * np.log10(np.abs(xcorr) / np.abs(xcorr).max())
    ax.plot(lags / fs * 1e6, db, lw=0.6)
    ax.plot(peaks / fs * 1e6, db[peaks - lags[0]], "v", color="C3", label=f"{peaks.size} ZC peaks")
    ax.set(xlabel="Lag = time within capture [µs]", ylabel="|xcorr| [dB re max]",
           ylim=(np.percentile(db, 1), 3), title="Correlation with one ZC repeat")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right")


def plot_trajectory(ax, traj, index):
    """UAV track from sigmf_handler.get_trajectory() (east/north of the TX [m]), coloured by altitude.

    The star marks the telemetry point nearest capture `index`.
    """
    sc = ax.scatter(traj["east"], traj["north"], c=traj["alt"], s=2, cmap="viridis")
    j = np.abs(traj["index"] - index).argmin()
    ax.plot(traj["east"][j], traj["north"][j], "*", color="C3", ms=14, mec="k", label=f"Capture {index}")
    ax.plot(0, 0, "k^", ms=10, label="TX")
    ax.figure.colorbar(sc, ax=ax, label="Altitude AGL [m]")
    ax.set(xlabel="East of TX [m]", ylabel="North of TX [m]", title="UAV trajectory")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right")


# ---- Whole flights (post_process.py): phase step between ZC repeats [rad], its residuals and their fits ----

FLIGHT_COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]  # categorical slots 1-3, assigned in flight order (never cycled)
THEORY_COLOR = "#0b0b0b"
COMBINED_COLOR = "#52514e"  # neutral ink for all flights together: an aggregate, not another flight
V_LABEL, DPHI_LABEL = "Radial velocity from TX [m/s]  (+ away)", "Phase step between ZC repeats [rad]"
LEGEND = dict(fontsize=8, framealpha=0.9)
MARKERS = dict(fmt="o", ms=5, mec="white", mew=0.8, elinewidth=1, capsize=0)  # binned medians with error bars


def add_hz_axis(ax, label="Frequency offset [Hz]", side="right"):
    """Second axis that re-labels a phase step [rad] as the frequency offset it implies [Hz]: on the right for
    a phase step on the y-axis, on the "top" for one on the x-axis."""
    axis = "y" if side == "right" else "x"
    sec = getattr(ax, f"secondary_{axis}axis")(side, functions=(lambda rad: rad * HZ_PER_RAD,
                                                                lambda hz: hz / HZ_PER_RAD))
    sec.set(**{f"{axis}label": label})


def finish_panel(ax):
    """Faint zero line, grid and legend shared by the phase-step panels."""
    ax.axhline(0, color="0.6", lw=0.6, zorder=0)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", **LEGEND)


def plot_trend(ax, xx, slope, icpt, color, label, lw=2.5):
    """Trend line over the x-range `xx`, on a white outline so that it stays visible on top of dense points."""
    ax.plot(xx, slope * xx + icpt, color="white", lw=lw + 2)
    ax.plot(xx, slope * xx + icpt, color=color, lw=lw, label=label)


def plot_phase_vs_velocity(ax, v, dphi, color, label, ylim):
    """One flight: density of per-capture phase step vs. radial velocity, binned medians, fit and Doppler theory.

    Each capture is one point (mean_dphi_rad vs. radial_velocity_mps); the grey hexbin shows where they fall
    (log count). The coloured markers are 0.5 m/s binned medians with ±1 standard error, the coloured line is
    the least-squares fit over all captures, and the dashed line is the Doppler slope -fc/c through the fitted
    intercept (i.e. what a perfect Doppler measurement with the same oscillator offset would show).
    Returns the fit's (slope, intercept).
    """
    hb = ax.hexbin(v, dphi, gridsize=(60, 40), extent=(v.min(), v.max(), *ylim), bins="log", mincnt=1,
                   cmap="Greys", linewidths=0)
    ax.figure.colorbar(hb, ax=ax, label="Captures per bin", pad=0.12)

    slope, icpt = np.polyfit(v, dphi, 1)
    vv = np.array([v.min(), v.max()])
    ax.plot(vv, DOPPLER_SLOPE * vv + icpt, "--", color=THEORY_COLOR, lw=1.5,
            label=f"Doppler theory: {DOPPLER_SLOPE * 1e3:+.3f} mrad/(m/s)")
    ax.plot(vv, slope * vv + icpt, color=color, lw=2, label=f"Fit: {slope * 1e3:+.3f} mrad/(m/s)")
    centres, medians, errors = binned_median(v, dphi)
    ax.errorbar(centres, medians, yerr=errors, color=color, label="Median per 0.5 m/s bin (±1 s.e.)", **MARKERS)

    ax.set(xlabel=V_LABEL, ylabel=DPHI_LABEL, ylim=ylim,
           title=f"{label}: {v.size:,} captures, corr = {np.corrcoef(v, dphi)[0, 1]:+.3f}")
    finish_panel(ax)
    add_hz_axis(ax)
    return slope, icpt


def plot_phase_vs_velocity_binned(ax, flights):
    """All flights on one axis: binned medians (±1 s.e.), offset-removed, against the Doppler slope.

    `flights` = {label: (v, dphi)}. Each flight's fitted intercept (its oscillator offset) is subtracted so
    that flights with different offsets share the axis and can be compared with the theory line through 0.
    With several flights, a grey line is also fitted to all their offset-removed captures together.
    """
    offsets = [np.polyfit(v, dphi, 1)[1] for v, dphi in flights.values()]
    v_all = np.concatenate([v for v, _ in flights.values()])
    vv = np.array([v_all.min(), v_all.max()])
    ax.plot(vv, DOPPLER_SLOPE * vv, "--", color=THEORY_COLOR, lw=1.5,
            label=f"Doppler theory ({DOPPLER_SLOPE * 1e3:+.3f} mrad/(m/s))")
    for (label, (v, dphi)), offset, color in zip(flights.items(), offsets, FLIGHT_COLORS):
        centres, medians, errors = binned_median(v, dphi)
        ax.errorbar(centres, medians - offset, yerr=errors, color=color, label=f"{label} binned median", **MARKERS)
    if len(flights) > 1:  # one fit over every flight's offset-removed captures (the pooled within-flight slope)
        d_all = np.concatenate([dphi - offset for (_, dphi), offset in zip(flights.values(), offsets)])
        slope, icpt = np.polyfit(v_all, d_all, 1)
        plot_trend(ax, vv, slope, icpt, COMBINED_COLOR, f"All flights fit ({slope * 1e3:+.3f} mrad/(m/s))")
    ax.set(xlabel=V_LABEL, ylabel="Phase step − fitted offset [rad]",
           title="Flights compared (oscillator offset removed)")
    finish_panel(ax)
    add_hz_axis(ax)


def plot_scatter(ax, flights, colors=None, xlabel=V_LABEL, ylabel=DPHI_LABEL,
                 slope_text=lambda s: f"{s * 1e3:+.3f} mrad/(m/s)", seed=0):
    """Every capture as a point, with the least-squares trend line over all the points shown.

    `flights` = {label: (x, y)}. One flight is drawn with its trend line in its own colour (`colors` = [its
    colour], to keep the colour it has next to the other flights). Several flights are drawn in a random
    interleaved order, so that no flight hides behind another, with one grey trend line for all of them.
    `slope_text` turns the trend line's slope into its legend text.
    """
    colors = np.array(colors if colors is not None else FLIGHT_COLORS[:len(flights)])
    x, y = (np.concatenate(c) for c in zip(*flights.values()))
    which = np.repeat(np.arange(len(flights)), [xf.size for xf, _ in flights.values()])
    order = np.random.default_rng(seed).permutation(x.size)
    ax.scatter(x[order], y[order], s=2, c=colors[which[order]], alpha=0.25, lw=0, rasterized=True)
    for (label, (xf, _)), color in zip(flights.items(), colors):
        ax.scatter([], [], s=20, color=color, label=f"{label} captures ({xf.size:,})")  # legend swatch

    name, color, lw = (*flights, colors[0], 2.5) if len(flights) == 1 else ("All flights", COMBINED_COLOR, 3)
    slope, icpt = np.polyfit(x, y, 1)
    plot_trend(ax, np.array([x.min(), x.max()]), slope, icpt, color, f"{name} trend: {slope_text(slope)}", lw)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    finish_panel(ax)


def plot_hist(ax, x, edges, curves=(), color="C0", what="captures", xlabel="Residual from trend line", log=False):
    """Histogram of `x` [rad] over the bins `edges`, with fitted densities drawn on top.

    `curves` = [(label, pdf, line properties), ...], where pdf(x) is a probability density of `x`; each is
    scaled to counts per bin. `what` names the entries of `x` and `xlabel` the quantity (the unit is added).
    The linear panel carries the legend, a box with the moments of `x` and a top axis in Hz; with `log` the
    count axis is logarithmic, which shows the tails, and those are left out.
    """
    ax.hist(x, bins=edges, color=color, alpha=0.85, ec="white", lw=0.3, label=f"{x.size:,} {what}")
    xx = np.linspace(edges[0], edges[-1], 600)
    for label, pdf, style in curves:
        ax.plot(xx, x.size * (edges[1] - edges[0]) * pdf(xx), label=label, **style)
    ax.axvline(0, color="0.6", lw=0.6, zorder=0)
    ax.set(xlim=(edges[0], edges[-1]), xlabel=f"{xlabel} [rad]", ylabel=f"{what.capitalize()} per bin")
    ax.grid(alpha=0.25)
    if log:
        ax.set(yscale="log", ylim=(0.5, None))
        return
    mean, std = x.mean(), x.std()
    outside = np.mean((x < edges[0]) | (x > edges[-1])) * 100
    ax.text(0.03, 0.97, f"mean {mean * 1e3:+.2f} mrad ({mean * HZ_PER_RAD:+.1f} Hz)\n"
                        f"std {std * 1e3:.2f} mrad ({std * HZ_PER_RAD:.0f} Hz)\n"
                        f"skewness {stats.skew(x):+.2f}, excess kurtosis {stats.kurtosis(x):+.2f}\n"
                        f"outside plot range: {outside:.1f} %",
            transform=ax.transAxes, va="top", ha="left", fontsize=8,
            bbox=dict(boxstyle="round", fc="white", ec="0.8", alpha=0.9))
    add_hz_axis(ax, f"{xlabel} [Hz]", side="top")
    ax.legend(loc="upper right", **LEGEND)


def plot_residual_psd(ax, f, psd, color, label, harmonic_hz=1.0):
    """PSD of the trend-line residuals on a log scale, with faint guides at multiples of `harmonic_hz`."""
    for h in np.arange(harmonic_hz, f[-1] + 1e-9, harmonic_hz):
        ax.axvline(h, color="0.85", lw=0.6, zorder=0)
    ax.semilogy(f, psd, color=color, lw=1.2, label=label)
    ax.set(xlim=(0, f[-1]), xlabel="Frequency of the variation in the error [Hz]",
           ylabel="PSD of residual from trend line [rad²/Hz]")
    ax.grid(alpha=0.25, which="major", axis="y")
    ax.legend(loc="upper right", **LEGEND)


def plot_amplitude_spectra(ax, spectra, marks, f_min):
    """Amplitude spectra [mrad] on log axes from `f_min` up, with the fitted frequencies `marks` [Hz] as dashed
    lines. `spectra` = [(label, f, amplitude [rad], line properties), ...] from analysis.amplitude_spectrum."""
    for label, f, amplitude, style in spectra:
        keep = f >= f_min
        ax.plot(f[keep], amplitude[keep] * 1e3, label=label, **style)
    for f0 in marks:
        ax.axvline(f0, color=THEORY_COLOR, lw=1, ls="--", zorder=0,
                   label=f"Fitted: {f0:.4g} Hz (period {1 / f0:.3g} s)")
    ax.set(xscale="log", yscale="log", ylim=(1e-2, None), xlabel="Frequency of the variation in the error [Hz]",
           ylabel="Amplitude [mrad]")  # the dips between peaks go far lower and carry nothing
    ax.grid(alpha=0.25, which="both")
    ax.legend(loc="lower left", **LEGEND)
