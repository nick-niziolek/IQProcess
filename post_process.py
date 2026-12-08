"""Stage 2: statistics of the whole-flight scans (results/<flight>_doppler_scan.csv, written by process.py).

Stacks the per-flight CSVs and studies the phase step between ZC repeats (mean_dphi_rad) against the UAV radial
velocity. A capture's "residual" is its phase step minus the least-squares trend line in radial velocity
(add_residuals). Outputs, by folder of figures/:

  all_captures/                every capture
  periodic_outliers_removed/   without the captures at x.00 s and x.20 s of each second (drop_periodic_outliers)
      phase_vs_velocity.png                    density, binned medians and fit against Doppler theory
      phase_vs_velocity_scatter.png            every capture as a point, with trend lines
      phase_fit_residuals.png                  histogram of the residuals
      phase_fit_residuals_<dist>.png           the same with a fitted density: chi2 and lognorm (shifted
                                               chi-squared and log-normal), gaussmix (Gaussian mixture)
      phase_fit_residuals_<dist>_test.txt      goodness of fit of that density (Pearson, Kolmogorov-Smirnov)
      phase_fit_residuals_fit_comparison.txt   the chi-squared and log-normal fits side by side
      phase_fit_residuals_vs_distance.png      residual vs. distance from the transmitter
      phase_fit_residual_psd.png               periodogram of the residual over flight time
      phase_fit_residual_autocorrelation.txt   its autocorrelation from capture to capture
  periodic_outliers_removed_sinusoid_fit/      the same captures, fitted with 2 sinusoids in flight time on top
                                               of the trend line (analysis.fit_trend)
      phase_fit_parameters.txt                 the fitted slope, intercept and sinusoids
      phase_fit_periodic_spectrum.png          amplitude spectrum of the residual before and after the sinusoids
      phase_fit_residual*.png / .txt           as in the folders above
  capture_to_capture_differences/              change of the residual from one capture to the next
      residual_differences_fit.png             histogram with normal, Cauchy, Student t and Gaussian-mixture fits
      residual_differences_fit_test.txt        goodness of fit of those
  velocity_correlation/                        is the phase step correlated with the radial velocity?
      phase_vs_velocity_correlation.png        radial velocity vs. phase step, with the trend line
      phase_vs_velocity_magnitude.png          the same in absolute value: |radial velocity| vs. |phase step - offset|
      phase_vs_velocity_correlation.txt        Pearson r and slope, and whether r differs from 0

The last three folders use the captures of periodic_outliers_removed.

Usage:
    python post_process.py                  # every results/*_doppler_scan.csv
    python post_process.py f11 f12 --show
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from numpy.lib import recfunctions
from scipy import stats

import analysis
import plotting
from waveform import CAPTURE_INTERVAL, CENTER_FREQ, DOPPLER_SLOPE, HZ_PER_RAD, PERIOD, SAMPLE_RATE

HERE = Path(__file__).resolve().parent
RESULTS_DIR, OUT_DIR = HERE / "results", HERE / "figures"
ALL_DIR, CLEAN_DIR = OUT_DIR / "all_captures", OUT_DIR / "periodic_outliers_removed"
SINUSOID_DIR = OUT_DIR / "periodic_outliers_removed_sinusoid_fit"
DIFF_DIR, CORR_DIR = OUT_DIR / "capture_to_capture_differences", OUT_DIR / "velocity_correlation"

OUTLIER_SLOTS_S = (0.0, 0.2)  # times within each second whose captures are ~±1150 Hz off (drop_periodic_outliers)
N_BINS = 160      # bins of every histogram, over a symmetric range that holds 99.95 % of the values (hist_edges)
MIX_K = 2         # components of the Gaussian mixture fitted to the straight-line residuals (None: chosen by the BIC)
N_PERIODIC = 2    # sinusoids in flight time fitted on top of the trend line in SINUSOID_DIR
BLOCK_S = 20.0    # block of flight time [s] resampled by the correlation bootstrap: much longer than the ~0.3 s
                  # over which the residual stays correlated
POOLED = "All flights"  # label of the panel that pools every flight
POOLED_TITLE = f"{POOLED} (combined trend line)"


# ---- Data: the scan results, their residuals, and how they split into figure panels ----

def load_results(flights=None):
    """Stack results/<flight>_doppler_scan.csv for `flights` (default: every one found).

    Returns a structured array with the CSV columns plus a `flight` column (e.g. "f11").
    """
    paths = [RESULTS_DIR / f"{f}_doppler_scan.csv" for f in flights] if flights else \
        sorted(RESULTS_DIR.glob("*_doppler_scan.csv"))
    if not paths:
        raise FileNotFoundError(f"no *_doppler_scan.csv in {RESULTS_DIR} (run process.py first)")
    tables = []
    for p in paths:
        t = np.genfromtxt(p, delimiter=",", names=True)
        flight = np.full(t.size, p.name.split("_")[0], dtype="U8")
        tables.append(recfunctions.append_fields(t, "flight", flight, usemask=False))
    return np.concatenate(tables)


def drop_periodic_outliers(res):
    """Remove the captures at fixed times within each second (rx_time_s mod 1 = 0.00 s and 0.20 s).

    Those captures carry a phase-step error of about -1150 Hz (x.00 s) and +1150 Hz (x.20 s) in 95-100 % of
    seconds on both flights, so the error comes from the recording, not from the channel. Every other capture
    is kept. Returns the remaining rows.
    """
    slot = np.round(res["rx_time_s"] % 1 / CAPTURE_INTERVAL).astype(int) % round(1 / CAPTURE_INTERVAL)
    bad = np.isin(slot, np.round(np.asarray(OUTLIER_SLOTS_S) / CAPTURE_INTERVAL).astype(int))
    return res[~bad]


def add_residuals(res, n_periodic=0):
    """Fit the phase step (analysis.fit_trend) and append each capture's residual to `res` as two columns:
    "residual" from its own flight's fit and "residual_all" from the combined fit of all flights (NaN for
    captures without telemetry). Every residual analysis reads these columns.

    Returns (res with the columns, fits): fits = [(label, flight labels, fit_trend result), ...], one per
    flight and then POOLED.
    """
    names = list(dict.fromkeys(res["flight"][~np.isnan(res["radial_velocity_mps"])]))
    masks = [(res["flight"] == n) & ~np.isnan(res["radial_velocity_mps"]) for n in names]
    data = [tuple(res[c][m] for c in ("radial_velocity_mps", "mean_dphi_rad", "rx_time_s")) for m in masks]
    own, combined = np.full(res.size, np.nan), np.full(res.size, np.nan)
    fits = []
    for name, m, flight in zip(names, masks, data):
        fits.append((name.upper(), [name.upper()], analysis.fit_trend([flight], n_periodic)))
        own[m] = fits[-1][2]["residuals"][0]
    fits.append((POOLED, [n.upper() for n in names], analysis.fit_trend(data, n_periodic)))
    for m, r in zip(masks, fits[-1][2]["residuals"]):
        combined[m] = r
    return recfunctions.append_fields(res, ("residual", "residual_all"), (own, combined), usemask=False), fits


def split_flights(res, *cols):
    """{"F11": (column, ...), ...}: the columns `cols` of each flight's captures that have telemetry (the
    earliest captures have no radial velocity)."""
    res = res[~np.isnan(res["radial_velocity_mps"])]
    return {n.upper(): tuple(res[c][res["flight"] == n] for c in cols) for n in dict.fromkeys(res["flight"])}


def residual_series(res):
    """The residuals behind each panel, as time series: [(label, [(capture index, residuals), ...]), ...].

    One panel per flight, with its residuals from its own fit, and then the POOLED panel, with every flight's
    residuals from the combined fit (one pair per flight).
    """
    flights = split_flights(res, "capture", "residual", "residual_all")
    panels = [(label, [(capture, r)]) for label, (capture, r, _) in flights.items()]
    return panels + [(POOLED, [(capture, r) for capture, _, r in flights.values()])]


def hist_edges(x):
    """Histogram bin edges: N_BINS over a symmetric range that holds 99.95 % of `x`. For the residuals that
    is wide enough to show their secondary clusters near ±0.07 rad."""
    lim = np.percentile(np.abs(x), 99.95)
    return np.linspace(-lim, lim, N_BINS + 1)


def residual_panels(res):
    """The residuals behind each panel (residual_series, without the time order) and the bin edges that every
    panel's histogram uses. Returns ([(label, residuals), ...], edges)."""
    panels = [(label, np.concatenate([r for _, r in series])) for label, series in residual_series(res)]
    return panels, hist_edges(panels[-1][1])


def residual_differences(res):
    """Change of the residual from one capture to the next, for the panels of residual_series.

    Only pairs of captures one capture interval apart are used: a pair that spans a missing or removed capture
    is a change over a longer time and is left out, and no pair spans two flights.
    Returns [(label, differences), ...].
    """
    def adjacent(capture, r):
        order = np.argsort(capture)
        return np.diff(r[order])[np.diff(capture[order]) == 1]

    return [(label, np.concatenate([adjacent(capture, r) for capture, r in series]))
            for label, series in residual_series(res)]


# ---- Output helpers ----

def new_figure(title, n_cols, n_rows=1, width=6.5, height=6.0, **kwargs):
    """Figure of `n_rows` x `n_cols` panels (each `width` x `height` inches) under `title`.
    Returns (fig, axes): a 1-D array of axes for one row, else 2-D."""
    fig, ax = plt.subplots(n_rows, n_cols, figsize=(width * n_cols, height * n_rows), squeeze=False, **kwargs)
    fig.suptitle(title)
    return fig, ax[0] if n_rows == 1 else ax


def save_figure(fig, path, note, no_ylabel=()):
    """Save `fig` to `path` (making its folder), with the `note` that names the data set under its title.
    The axes `no_ylabel` lose their y-label: panels to the right of one with the same y-axis."""
    for a in np.ravel(no_ylabel):
        a.set_ylabel("")
    # Laid out before and after the note is added: with colorbars or secondary axes, tight_layout still moves
    # the panels on a second pass
    fig.tight_layout()
    fig.suptitle(f"{fig.get_suptitle()}\n{note}")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    print(f"  saved {path.relative_to(HERE)}")


def write_report(path, header, columns, rows, footer=()):
    """Write a text report: the `header` lines, a table with the headings `columns` and one line per entry of
    `rows` (columns padded to their widest cell), then the `footer` lines."""
    table = [[str(cell) for cell in row] for row in (columns, *rows)]
    widths = [max(len(row[i]) for row in table) for i in range(len(columns))]
    lines = [*header, ""] + ["  ".join(cell.ljust(w) for cell, w in zip(row, widths)).rstrip() for row in table]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines + ([""] if footer else []) + list(footer)) + "\n", encoding="utf-8")
    print(f"  saved {path.relative_to(HERE)}")


def panel_colors(panels):
    """Colour of each panel: one per flight, then the neutral one for the pooled panel."""
    return plotting.FLIGHT_COLORS[:len(panels) - 1] + [plotting.COMBINED_COLOR]


def scatter_panels(ax, per_flight, pooled, **kwargs):
    """plotting.plot_scatter of each flight on its own panel and of all flights together on the last one.

    `per_flight` and `pooled` = {label: (x, y)}: the same flights, with the y of whichever fit each panel
    shows. `kwargs` go to plot_scatter.
    """
    for a, (label, xy), color in zip(ax, per_flight.items(), plotting.FLIGHT_COLORS):
        plotting.plot_scatter(a, {label: xy}, [color], **kwargs)
        a.set_title(label)
    plotting.plot_scatter(ax[-1], pooled, **kwargs)


# Lines shared by the goodness-of-fit reports
PANELS_NOTE = ("F11, F12: residuals from that flight's own trend line. "
               "All flights: pooled, from the combined trend line.")
TESTS_NOTE = (f"Tests at the 5 % level: Pearson X2 on the {N_BINS}-bin histogram plus its two tails (bins merged to "
              ">= 5 expected), and Kolmogorov-Smirnov D with a parametric-bootstrap p ({n_boot} refitted samples).")
TEST_COLUMNS = ("X2/dof", "p(X2)", "KS D", "p(KS)", "verdict")


def test_cells(t):
    """The cells of a report table under TEST_COLUMNS, from the results `t` of analysis.gof_tests. The verdict
    is at the 5 % level, from the Pearson and the bootstrap Kolmogorov-Smirnov p-values."""
    rejected = [name for name, p in (("Pearson", t["p_pearson"]), ("KS", t["p_boot"])) if p < 0.05]
    verdict = "not rejected" if not rejected else "REJECTED" if len(rejected) == 2 else f"REJECTED ({rejected[0]} only)"
    return [f"{t['pearson'] / t['dof']:.2f}", f"{t['p_pearson']:.2g}", f"{t['d']:.4f}", f"{t['p_boot']:.2g}", verdict]


def mix_text(fit):
    """A Gaussian mixture (w, mu, sd) as text: "54 % N(-2.59, 4.85) + ...", means and stds in mrad."""
    return " + ".join(f"{w * 100:.3g} % N({mu * 1e3:+.2f}, {sd * 1e3:.2f})" for w, mu, sd in zip(*fit))


# ---- Phase step vs. radial velocity ----

def phase_vs_velocity(res, out_dir, note):
    """Figure: one density panel per flight + one panel comparing the flights' binned medians and fits."""
    flights = split_flights(res, "radial_velocity_mps", "mean_dphi_rad")
    # Common y-range; the far tails are weak captures
    ylim = np.percentile(np.concatenate([dphi for _, dphi in flights.values()]), [1, 99])
    fig, ax = new_figure(f"Phase step between consecutive ZC repeats vs. UAV radial velocity (fc "
                         f"{CENTER_FREQ / 1e9:.1f} GHz, {PERIOD} samples = {PERIOD / SAMPLE_RATE * 1e6:.3f} µs apart)",
                         len(flights) + 1, width=7, height=6.5)
    print("Phase step vs. radial velocity (least squares over all captures with telemetry)")
    for a, (label, (v, dphi)), color in zip(ax, flights.items(), plotting.FLIGHT_COLORS):
        slope, icpt = plotting.plot_phase_vs_velocity(a, v, dphi, color, label, ylim)
        print(f"  {label}: {v.size} captures, slope {slope * 1e3:+.4f} mrad/(m/s) = {slope * HZ_PER_RAD:+.2f} "
              f"Hz/(m/s), intercept {icpt:+.5f} rad = {icpt * HZ_PER_RAD:+.1f} Hz")
    print(f"  Doppler theory: {DOPPLER_SLOPE * 1e3:+.4f} mrad/(m/s)")
    plotting.plot_phase_vs_velocity_binned(ax[-1], flights)
    save_figure(fig, out_dir / "phase_vs_velocity.png", note)


def phase_vs_velocity_scatter(res, out_dir, note):
    """Figure: every capture as a point, with its trend line; one panel per flight + all flights overlaid."""
    flights = split_flights(res, "radial_velocity_mps", "mean_dphi_rad")
    fig, ax = new_figure("Phase step between consecutive ZC repeats vs. UAV radial velocity: every capture "
                         "(y-axis clipped to the 1-99th percentile)", len(flights) + 1, sharey=True)
    scatter_panels(ax, flights, flights)
    ax[-1].set_title(POOLED)
    ax[0].set_ylim(np.percentile(np.concatenate([dphi for _, dphi in flights.values()]), [1, 99]))
    save_figure(fig, out_dir / "phase_vs_velocity_scatter.png", note, ax[1:])


def velocity_correlation(res, out_dir, note, n_boot=2000):
    """Figures + text file: is the phase step between ZC repeats correlated with the UAV radial velocity?

    Two versions, each with one panel per flight + all flights pooled, every capture a point, with the
    least-squares trend line:
      * signed (phase_vs_velocity_correlation.png): radial velocity vs. the measured phase step.
      * magnitude (phase_vs_velocity_magnitude.png): |radial velocity| vs. |phase step - fitted offset|, the
        offset being the intercept of the signed trend line (the oscillator offset; without removing it the
        phase step is positive almost everywhere and its absolute value says nothing new).
    Text file (phase_vs_velocity_correlation.txt): Pearson r and the slope of each panel, with two tests of
    r = 0: the usual t-test, which takes every capture as independent, and a block bootstrap over BLOCK_S
    stretches of flight time (analysis.block_bootstrap_line), which does not.
    """
    flights = split_flights(res, "radial_velocity_mps", "mean_dphi_rad", "capture")
    per_block = round(BLOCK_S / CAPTURE_INTERVAL)
    # (v_r, phase step, block label) of each panel; the block labels of different flights do not overlap
    panels = {label: (v, d, capture // per_block + i * 1e9)
              for i, (label, (v, d, capture)) in enumerate(flights.items())}
    panels[POOLED] = tuple(np.concatenate(c) for c in zip(*panels.values()))
    split = np.cumsum([v.size for v, _, _ in flights.values()])[:-1]  # where each flight ends in the pooled panel
    # kind: (file, figure title, x label, y label)
    kinds = {"signed": ("phase_vs_velocity_correlation.png",
                        "Phase step between consecutive ZC repeats vs. UAV radial velocity",
                        plotting.V_LABEL, plotting.DPHI_LABEL),
             "magnitude": ("phase_vs_velocity_magnitude.png",
                           "Size of the phase step (oscillator offset removed) vs. size of the UAV radial velocity",
                           "|Radial velocity| [m/s]", "|Phase step − fitted offset| [rad]")}
    rows = []
    for kind, (filename, title, xlabel, ylabel) in kinds.items():
        xy, titles = {}, []
        for label, (v, d, block) in panels.items():
            x, y = xy[label] = (v, d) if kind == "signed" else (np.abs(v), np.abs(d - np.polyfit(v, d, 1)[1]))
            r, p_independent = stats.pearsonr(x, y)
            slope = np.polyfit(x, y, 1)[0]
            r_boot, slope_boot = analysis.block_bootstrap_line(x, y, block, n_boot)
            p_block = 2 * stats.norm.sf(abs(r) / r_boot.std())
            r_ci, slope_ci = np.percentile(r_boot, [2.5, 97.5]), np.percentile(slope_boot, [2.5, 97.5]) * 1e3
            significant = r_ci[0] > 0 or r_ci[1] < 0
            rows.append([label, kind, f"{x.size:,}", f"{r:+.4f}", f"{r_ci[0]:+.3f} .. {r_ci[1]:+.3f}",
                         f"{p_independent:.2g}", f"{p_block:.2g}", "yes" if significant else "no",
                         f"{slope * 1e3:+.4f}", f"{slope_ci[0]:+.3f} .. {slope_ci[1]:+.3f}"])
            titles.append(f"{label}: r = {r:+.3f}, {'significant' if significant else 'not significant'}")

        x, y = xy.pop(POOLED)
        fig, ax = new_figure(f"{title}: every capture, with the least-squares trend line "
                             "(y-axis clipped to the 1-99th percentile)", len(panels), sharey=True)
        scatter_panels(ax, xy, dict(zip(xy, zip(np.split(x, split), np.split(y, split)))), xlabel=xlabel, ylabel=ylabel)
        for a, panel_title in zip(ax, titles):
            a.set_title(panel_title)
        ax[0].set_ylim(np.percentile(y, [1, 99]))
        save_figure(fig, out_dir / filename, note, ax[1:])

    write_report(out_dir / "phase_vs_velocity_correlation.txt",
                 ["Correlation between the UAV radial velocity and the phase step between ZC repeats",
                  f"Data: {note}",
                  "signed: v_r vs. phase step (phase_vs_velocity_correlation.png). magnitude: |v_r| vs. "
                  "|phase step - fitted offset| (phase_vs_velocity_magnitude.png). All flights: pooled.",
                  f"r: Pearson correlation. slope: least-squares trend line in mrad/(m/s); Doppler theory "
                  f"{DOPPLER_SLOPE * 1e3:+.4f} (signed).",
                  "p(indep.): t-test of r = 0 taking every capture as independent; too small, because "
                  "neighbouring captures are correlated.",
                  f"95 % intervals and p(block): block bootstrap, {n_boot} resamples of {BLOCK_S:g} s blocks of "
                  "flight time. significant: the 95 % interval of r excludes 0."],
                 ["panel", "", "n", "r", "r 95 %", "p(indep.)", "p(block)", "significant", "slope", "slope 95 %"], rows)


# ---- Residuals from the trend line: their distribution ----

def phase_fit_residuals(res, out_dir, note, dist=None, mix=None):
    """Figure: histogram of the residuals from the trend line, one panel per flight (its own fit) + all flights
    pooled (the combined fit).

    With `dist` (a key of analysis.FIT_DISTS), that shifted, scaled density fitted to each histogram is drawn
    on top (-> phase_fit_residuals_<dist>.png). With `mix`, each panel's Gaussian mixture (w, mu, sd) from
    gauss_mix_report, the mixture and its components are (-> phase_fit_residuals_gaussmix.png).
    """
    panels, edges = residual_panels(res)
    name = f", with a shifted {analysis.FIT_DISTS[dist]['name']} fit" if dist else \
        ", with a Gaussian-mixture fit" if mix else ""
    fig, ax = new_figure("Error of each capture's phase step from the phase-vs-radial-velocity trend line" + name,
                         len(panels), height=5.5)
    line = dict(color=plotting.THEORY_COLOR, lw=1.5)
    for a, (label, r), color, fit in zip(ax, panels, panel_colors(panels), mix or [None] * len(panels)):
        curves = []
        if dist:
            d = analysis.FIT_DISTS[dist]
            shape, loc, scale = analysis.fit_dist_hist(r, edges, dist)
            curves = [(f"{d['symbol']} fit: {d['shape_symbol']} = {shape:.3g}, loc = {loc * 1e3:+.1f} mrad,\n"
                       f"scale = {scale * 1e3:.2f} mrad", d["dist"](shape, loc, scale).pdf, line)]
        elif fit:
            w, mu, sd = fit
            curves = [(["Its components (weight x Gaussian)"] + [None] * (w.size - 1),
                       lambda x: w * stats.norm.pdf(x[:, None], mu, sd), dict(line, lw=0.8, alpha=0.55)),
                      (f"Gaussian mixture fit, {w.size} components", lambda x: analysis.gauss_mix_pdf(x, *fit), line)]
        plotting.plot_hist(a, r, edges, curves, color)
        a.set_title(label)
    ax[-1].set_title(POOLED_TITLE)
    save_figure(fig, out_dir / f"phase_fit_residuals{'_' + dist if dist else '_gaussmix' if mix else ''}.png", note)


def gof_report(res, out_dir, note, dist, n_boot=200):
    """Text file: goodness of fit (analysis.dist_gof) of the shifted density `dist` to the residuals of every
    panel of phase_fit_residuals_<dist>.png, with the same bins and the same fits."""
    info = analysis.FIT_DISTS[dist]
    panels, edges = residual_panels(res)
    rows = []
    for label, r in panels:
        t = analysis.dist_gof(r, edges, dist, n_boot)
        shape, loc, scale = t["fit"]
        rows.append([label, f"{t['n']:,}", f"{shape:.3f}", f"{loc * 1e3:+.3f}", f"{scale * 1e3:.3f}", *test_cells(t),
                     np.sum(r < loc)])
    write_report(out_dir / f"phase_fit_residuals_{dist}_test.txt",
                 [f"Residuals from the trend line vs. a shifted {info['name']} fitted to their {N_BINS}-bin "
                  f"histogram (phase_fit_residuals_{dist}.png)",
                  f"Data: {note}", PANELS_NOTE, TESTS_NOTE.format(n_boot=n_boot),
                  "below loc: captures below the fit's lower bound, where its density is zero."],
                 ["panel", "n", info["shape"], "loc [mrad]", "scale [mrad]", *TEST_COLUMNS, "below loc"], rows)


def fit_comparison_report(res, out_dir, note):
    """Text file: the fits of analysis.FIT_DISTS to the residual histograms side by side, with the data's own
    moments for reference. Every candidate has three fitted parameters and is fitted the same way to the same
    bins, so the last four columns compare directly (lower = closer to the data):

      * misfit: sum over the bins of (count - fit)^2 / max(count, 1), the quantity the fit minimises.
      * X2: Pearson, as in analysis.gof_tests, but on bins merged until every candidate expects >= 5 captures.
      * KS D: largest gap between the data's CDF and the fit's.
      * below loc: residuals the fit says cannot happen.
    """
    panels, edges = residual_panels(res)
    centres, width = (edges[1:] + edges[:-1]) / 2, edges[1] - edges[0]
    full_edges = np.concatenate([[-np.inf], edges, [np.inf]])
    names = [d["name"] for d in analysis.FIT_DISTS.values()]
    rows = []
    for label, r in panels:
        counts = np.histogram(r, edges)[0]
        rows.append([label, "data", f"{r.std() * 1e3:.2f}", f"{stats.skew(r):+.2f}", f"{stats.kurtosis(r):+.2f}",
                     f"{counts.max():,}", "", "", "", ""])
        params = [analysis.fit_dist_hist(r, edges, key) for key in analysis.FIT_DISTS]
        fits = [d["dist"](*p) for d, p in zip(analysis.FIT_DISTS.values(), params)]
        obs, *exps = analysis.merge_bins(np.histogram(r, full_edges)[0],
                                         *(r.size * np.diff(fit.cdf(full_edges)) for fit in fits))
        for name, (_, loc, _), fit, exp in zip(names, params, fits, exps):
            _, var, skew, kurt = fit.stats(moments="mvsk")
            curve = r.size * width * fit.pdf(centres)
            rows.append(["", name, f"{np.sqrt(var) * 1e3:.2f}", f"{skew:+.2f}", f"{kurt:+.2f}", f"{curve.max():,.0f}",
                         f"{np.sum((counts - curve) ** 2 / np.maximum(counts, 1)):,.0f}",
                         f"{np.sum((obs - exp) ** 2 / exp):,.0f}", f"{stats.kstest(r, fit.cdf).statistic:.4f}",
                         np.sum(r < loc)])
    write_report(out_dir / "phase_fit_residuals_fit_comparison.txt",
                 ["Residuals from the trend line: " + " vs. ".join(names)
                  + f" fit, both fitted the same way to the {N_BINS}-bin histogram",
                  f"Data: {note}", PANELS_NOTE,
                  "misfit: weighted squared error of the histogram fit. X2: Pearson on bins common to both fits. "
                  "below loc: captures below the fit's lower bound. Lower = closer in all four."],
                 ["panel", "", "std [mrad]", "skewness", "excess kurtosis", "peak [per bin]", "misfit", "X2",
                  "KS D", "below loc"], rows)


def gauss_mix_report(res, out_dir, note, k=None, n_boot=200):
    """Text file: goodness of fit (analysis.gauss_mix_gof) of a Gaussian mixture to the residuals of every
    panel, on the bins of the other goodness-of-fit reports; `k` components, or as many as the BIC chooses if
    it is None. Returns each panel's mixture (w, mu, sd), in panel order."""
    panels, edges = residual_panels(res)
    rows, bic_lines, fits = [], [], []
    for label, r in panels:
        t = analysis.gauss_mix_gof(r, edges, k, n_boot)
        fits.append(t["fit"])
        rows.append([label, f"{t['n']:,}", t["k"], *test_cells(t), mix_text(t["fit"])])
        if k is None:
            bic_lines.append(f"  {label}: " + "  ".join(f"{b - t['bic'].min():.0f}" for b in t["bic"]))
    choice = f"the one with the lowest BIC of K = 1 .. {analysis.MIX_MAX}" if k is None else f"fixed at {k}"
    write_report(out_dir / "phase_fit_residuals_gaussmix_test.txt",
                 ["Residuals from the trend line vs. a Gaussian mixture fitted by maximum likelihood "
                  "(phase_fit_residuals_gaussmix.png)",
                  f"Data: {note}", PANELS_NOTE, TESTS_NOTE.format(n_boot=n_boot),
                  f"K: number of components, {choice}. Components: weight N(mean, std) in mrad."],
                 ["panel", "n", "K", *TEST_COLUMNS, "components"], rows,
                 [f"BIC above the lowest, for K = 1 .. {analysis.MIX_MAX}:", *bic_lines] if k is None else [])
    return fits


# ---- Residuals from the trend line: against distance and over flight time ----

def phase_fit_residuals_vs_distance(res, out_dir, note):
    """Figure: each capture's residual from the trend line vs. its distance from the TX, one panel per flight
    (its own fit) + all flights pooled (the combined fit)."""
    flights = split_flights(res, "tx_distance_m", "residual", "residual_all")
    fig, ax = new_figure("Error of each capture's phase step from the phase-vs-radial-velocity trend line "
                         "vs. distance from the transmitter", len(flights) + 1, sharey=True)
    scatter_panels(ax, {label: (x, r) for label, (x, r, _) in flights.items()},
                   {label: (x, r) for label, (x, _, r) in flights.items()},
                   xlabel="Distance from TX [m]", ylabel="Residual from trend line [rad]",
                   slope_text=lambda s: f"{s * 1e6:+.2f} µrad/m")
    ax[-1].set_title(POOLED_TITLE)
    edges = residual_panels(res)[1]  # the range of the residual histograms, so the secondary clusters show
    ax[0].set_ylim(edges[0], edges[-1])
    plotting.add_hz_axis(ax[-1], "Residual [Hz]")  # shared y-axis: rad on the left of the first panel, Hz here
    save_figure(fig, out_dir / "phase_fit_residuals_vs_distance.png", note, ax[1:])


def phase_fit_residual_psd(res, out_dir, note):
    """Figure: periodogram of the residuals from the trend line as a time series over the flight, one panel
    per flight (its own fit) + all flights (the combined fit, the flights' PSDs averaged by segment count).

    A pattern that repeats every second shows up as lines at 1, 2, 3, ... Hz. If it is a pair of captures
    0.2 s apart with opposite-sign errors, the line at k Hz scales as |sin(pi k 0.2)|, i.e. it vanishes at
    multiples of 5 Hz.
    """
    flights = split_flights(res, "capture", "residual", "residual_all")
    fig, ax = new_figure(f"Periodogram of each capture's error from the phase-vs-radial-velocity trend line over "
                         f"flight time (captures every {CAPTURE_INTERVAL * 1e3:g} ms, Welch, 10 s segments)",
                         len(flights) + 1, height=5.5, sharey=True)
    for a, (label, (capture, r, _)), color in zip(ax, flights.items(), plotting.FLIGHT_COLORS):
        f, psd, _ = analysis.residual_psd(capture, r)
        plotting.plot_residual_psd(a, f, psd, color, f"{label} ({capture.size:,} captures)")
        a.set_title(label)
    _, psds, n_segments = zip(*(analysis.residual_psd(capture, r) for capture, _, r in flights.values()))
    plotting.plot_residual_psd(ax[-1], f, np.average(psds, axis=0, weights=n_segments), plotting.COMBINED_COLOR,
                               "All flights, averaged")
    ax[-1].set_title(POOLED_TITLE)
    save_figure(fig, out_dir / "phase_fit_residual_psd.png", note, ax[1:])


def residual_autocorrelation_report(res, out_dir, note, lags=(1, 2, 5, 10, 20, 50, 100), max_lag=1000):
    """Text file: is the residual from the trend line correlated from capture to capture? For each panel, the
    autocorrelation at `lags` captures, the 95 % bound a white (uncorrelated) series would stay within,
    1.96 / sqrt(pairs), and the first lag at which the autocorrelation has fallen below 1/e."""
    interval = CAPTURE_INTERVAL * 1e3
    rows = []
    for label, series in residual_series(res):
        acf, pairs = analysis.residual_autocorrelation(series, max_lag)
        bound = 1.96 / np.sqrt(pairs[0])
        below = np.flatnonzero(acf < np.exp(-1))
        decay = f"{below[0] + 1} ({(below[0] + 1) * interval:g} ms)" if below.size else f"> {max_lag}"
        rows.append([label, f"{sum(r.size for _, r in series):,}", *(f"{acf[k - 1]:+.3f}" for k in lags),
                     f"{bound:.3f}", decay, "yes" if abs(acf[0]) > bound else "no"])
    write_report(out_dir / "phase_fit_residual_autocorrelation.txt",
                 ["Autocorrelation of the residuals from the trend line over flight time",
                  f"Data: {note}", PANELS_NOTE,
                  f"r(k): correlation between the residuals of captures k apart (1 capture = {interval:g} ms; "
                  "pairs with a missing capture left out).",
                  "bound: a series that is uncorrelated in time has |r(k)| below it 95 % of the time. "
                  "1/e lag: first k with r(k) < 1/e = 0.368."],
                 ["panel", "captures", *(f"r({k})" for k in lags), "bound", "1/e lag [captures]", "correlated in time"],
                 rows)


def residual_differences_fit(res, out_dir, note, mix_k=None, n_boot=200):
    """Figure + text file: which distribution does the change of the residual from one capture to the next
    follow?

    Candidates, all fitted by maximum likelihood: normal, Cauchy, Student t (which spans the Cauchy, nu = 1,
    and the normal, nu -> infinity) and a Gaussian mixture of `mix_k` components, or as many as the BIC
    chooses if it is None.
    Figure (residual_differences_fit.png): one column per panel of residual_differences, the histogram of the
    differences with every fit on top, on a linear count axis (the peak) and below it on a log one (the tails).
    Text file (residual_differences_fit_test.txt): analysis.gof_tests of every fit.
    """
    panels = residual_differences(res)
    edges = hist_edges(panels[-1][1])
    interval = f"{CAPTURE_INTERVAL * 1e3:g} ms"
    line = dict(color=plotting.THEORY_COLOR, lw=1.2)
    fig, ax = new_figure(f"Change of each capture's error from the trend line since the capture {interval} before, "
                         "with fitted distributions", len(panels), n_rows=2, height=5)
    rows = []
    for (top, bottom), (label, d), color in zip(ax.T, panels, panel_colors(panels)):
        normal, cauchy, student = (analysis.ml_gof(d, edges, dist, shapes0, n_boot)
                                   for dist, shapes0 in ((stats.norm, ()), (stats.cauchy, ()), (stats.t, (4.0,))))
        mix = analysis.gauss_mix_gof(d, edges, mix_k, n_boot)
        (mean, std), (loc, scale), (nu, t_loc, t_scale) = normal["fit"], cauchy["fit"], student["fit"]
        fits = [("normal", normal, f"mean {mean * 1e3:+.3f}, std {std * 1e3:.3f}"),
                ("Cauchy", cauchy, f"loc {loc * 1e3:+.3f}, scale {scale * 1e3:.3f}"),
                ("Student t", student, f"nu {nu:.2f}, loc {t_loc * 1e3:+.3f}, scale {t_scale * 1e3:.3f}"),
                (f"Gaussian mixture, K = {mix['k']}", mix, mix_text(mix["fit"]))]
        rows += [[label if i == 0 else "", f"{d.size:,}" if i == 0 else "", name, *test_cells(t), parameters]
                 for i, (name, t, parameters) in enumerate(fits)]

        curves = [("Normal", stats.norm(mean, std).pdf, dict(line, ls=":")),
                  ("Cauchy", stats.cauchy(loc, scale).pdf, dict(line, ls="--")),
                  (f"Student t, ν = {nu:.1f}", stats.t(nu, t_loc, t_scale).pdf, dict(line, ls="-.")),
                  (f"Gaussian mixture, {mix['k']} components", lambda x: analysis.gauss_mix_pdf(x, *mix["fit"]),
                   dict(line, lw=1.8))]
        for a, log in ((top, False), (bottom, True)):
            plotting.plot_hist(a, d, edges, curves, color, what="differences",
                               xlabel="Change of residual between consecutive captures", log=log)
        top.set_title(label)
    ax[0, -1].set_title(POOLED_TITLE)
    save_figure(fig, out_dir / "residual_differences_fit.png", note, ax[:, 1:])

    choice = f"the one with the lowest BIC of K = 1 .. {analysis.MIX_MAX}" if mix_k is None else f"fixed at {mix_k}"
    write_report(out_dir / "residual_differences_fit_test.txt",
                 [f"Change of the trend-line residual between captures {interval} apart vs. fitted distributions "
                  "(residual_differences_fit.png)",
                  f"Data: {note}", PANELS_NOTE,
                  f"All fits by maximum likelihood; K of the Gaussian mixture is {choice}. "
                  "Parameters in mrad; mixture as weight N(mean, std).",
                  TESTS_NOTE.format(n_boot=n_boot),
                  "The tests assume independent values; consecutive differences share a capture, so they are not."],
                 ["panel", "n", "fit", *TEST_COLUMNS, "parameters"], rows)


# ---- Trend line with sinusoids in flight time ----

def periodic_fit_report(res, linear, fits, out_dir, note):
    """Figure + text file for a fit with sinusoids (add_residuals with n_periodic > 0).

    `res` carries the residuals of that fit, `linear` the same captures with the residuals of the straight
    trend line, and `fits` is the second output of add_residuals.
    Text file (phase_fit_parameters.txt): slope, intercept and every sinusoid of each flight's own fit and of
    the combined fit, with the rms residual before and after the sinusoids.
    Figure (phase_fit_periodic_spectrum.png): for each flight, the amplitude spectrum of the residuals of the
    straight line and of the flight's own fit, with the fitted frequencies marked.
    """
    rows = []
    for label, flight_labels, fit in fits:
        removed = (1 - (fit["rms"] / fit["rms_line"]) ** 2) * 100
        head = [label, f"{fit['slope'] * 1e3:+.4f}", f"{fit['intercept'] * 1e3:+.3f}", f"{fit['rms_line'] * 1e3:.3f}",
                f"{fit['rms'] * 1e3:.3f}", f"{removed:.2f}"]
        for flight, sinusoids in zip(flight_labels, fit["sinusoids"]):
            for amplitude, f, phase in sinusoids:
                rows.append([*head, flight, f"{amplitude * 1e3:.3f}", f"{amplitude * HZ_PER_RAD:.1f}", f"{f:.5f}",
                             f"{1 / f:.2f}", f"{phase:+.3f}"])
                head = [""] * len(head)  # the fit's own columns only on its first line
    n = len(fits[0][2]["sinusoids"][0])
    write_report(out_dir / "phase_fit_parameters.txt",
                 [f"Phase step = slope x radial velocity + intercept + {n} sinusoids A sin(2 pi f t + phase), "
                  "t = rx_time_s, by nonlinear least squares",
                  f"Data: {note}",
                  "F11, F12: that flight's own fit. All flights: one slope and intercept, each flight's own sinusoids.",
                  "Each sinusoid starts at the highest peak of the amplitude spectrum of the residuals so far; "
                  "then all parameters are refined together.",
                  "rms: of the residuals, with the straight line alone and with the sinusoids. removed: share of "
                  "the line-only residual variance the sinusoids take out."],
                 ["fit", "slope [mrad/(m/s)]", "intercept [mrad]", "rms line [mrad]", "rms [mrad]", "removed [%]",
                  "flight", "A [mrad]", "A [Hz]", "f [Hz]", "period [s]", "phase [rad]"], rows)

    before, after = (split_flights(data, "rx_time_s", "residual") for data in (linear, res))
    fig, ax = new_figure("Amplitude spectrum of each capture's error from the straight trend line, and with "
                         f"{n} fitted sinusoids removed", len(before), width=7.5, height=5.5, sharey=True)
    for a, (label, (t, r)), (_, r_fit), color, (_, _, fit) in zip(ax, before.items(), after.values(),
                                                                 plotting.FLIGHT_COLORS, fits):
        spectra = [("Straight trend line", *analysis.amplitude_spectrum(t, r), dict(color="0.6", lw=0.6)),
                   ("With the sinusoids", *analysis.amplitude_spectrum(t, r_fit), dict(color=color, lw=0.6))]
        plotting.plot_amplitude_spectra(a, spectra, fit["sinusoids"][0][:, 1], 1 / (t.max() - t.min()))
        a.set_title(label)
    save_figure(fig, out_dir / "phase_fit_periodic_spectrum.png", note, ax[1:])


# ---- Runner ----

def residual_analysis(res, out_dir, note, mix_k=None):
    """Every figure and text file about the residuals of the fit in `res` (the columns of add_residuals). The
    Gaussian mixture has `mix_k` components, or as many as the BIC chooses if it is None."""
    phase_fit_residuals(res, out_dir, note)
    for dist in analysis.FIT_DISTS:
        phase_fit_residuals(res, out_dir, note, dist=dist)
        gof_report(res, out_dir, note, dist)
    fit_comparison_report(res, out_dir, note)
    phase_fit_residuals(res, out_dir, note, mix=gauss_mix_report(res, out_dir, note, mix_k))
    phase_fit_residuals_vs_distance(res, out_dir, note)
    phase_fit_residual_psd(res, out_dir, note)
    residual_autocorrelation_report(res, out_dir, note)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("flights", nargs="*", help="flights to include (default: every results/*_doppler_scan.csv)")
    parser.add_argument("--show", action="store_true", help="show the figures as well as saving them")
    args = parser.parse_args()

    def section(note, out_dir):
        """Start a set of outputs: print its heading and, unless they are to be shown, close the figures so far."""
        if not args.show:
            plt.close("all")
        print(f"\n=== {note} -> {out_dir.relative_to(HERE)} ===")
        return note

    res = load_results(args.flights)
    print(f"Loaded {res.size} captures from {', '.join(dict.fromkeys(res['flight']))}")
    clean = drop_periodic_outliers(res)
    slots = " and ".join(f"x.{s * 100:02.0f} s" for s in OUTLIER_SLOTS_S)
    removed = f"Captures at {slots} of every second removed ({res.size - clean.size:,} captures)"

    # Straight trend line: every capture, then without the periodic outliers
    for data, out_dir, note in ((res, ALL_DIR, "All captures"), (clean, CLEAN_DIR, removed)):
        section(note, out_dir)
        linear, _ = add_residuals(data)
        phase_vs_velocity(linear, out_dir, note)
        phase_vs_velocity_scatter(linear, out_dir, note)
        residual_analysis(linear, out_dir, note, MIX_K)

    # From here on: the captures without the periodic outliers. `linear` has their straight-line residuals.
    note = section(f"{removed}; differences between captures {CAPTURE_INTERVAL * 1e3:g} ms apart", DIFF_DIR)
    residual_differences_fit(linear, DIFF_DIR, note, MIX_K)

    section(removed, CORR_DIR)
    velocity_correlation(linear, CORR_DIR, removed)

    note = section(f"{removed}; trend line = line in radial velocity + {N_PERIODIC} sinusoids in flight time",
                   SINUSOID_DIR)
    periodic, fits = add_residuals(clean, N_PERIODIC)
    periodic_fit_report(periodic, linear, fits, SINUSOID_DIR, note)
    residual_analysis(periodic, SINUSOID_DIR, note)
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
