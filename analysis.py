"""Numerics behind post_process.py: trend fits, spectra, distribution fits and goodness-of-fit tests.

Works on plain arrays: phase steps and their residuals in rad, times in s, captures CAPTURE_INTERVAL apart.
Nothing here plots or writes files.
"""
import numpy as np
from scipy import optimize, signal, special, stats

from waveform import CAPTURE_INTERVAL

MIX_MAX = 7  # most components tried when the BIC chooses the size of a Gaussian mixture


def robust_std(x):
    """Standard deviation estimated as 1.4826 x the median absolute deviation, which outliers barely move."""
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def binned_median(v, y, width=0.5, min_count=100):
    """Median of `y` in `width`-wide bins of `v`, for the bins with at least `min_count` points.

    Returns (bin centres, medians, standard errors of the medians). The standard error uses the robust spread
    and the factor 1.253 for the median of a normal sample, so a few wildly wrong captures do not inflate it.
    """
    edges = np.arange(np.floor(v.min() / width) * width, v.max() + width, width)
    idx = np.digitize(v, edges) - 1
    rows = [(edges[b] + width / 2, np.median(yb), 1.253 * robust_std(yb) / np.sqrt(yb.size))
            for b in range(edges.size - 1) if (yb := y[idx == b]).size >= min_count]
    return np.array(rows).reshape(-1, 3).T


# ---- Trend of the phase step: a line in radial velocity, optionally with sinusoids in flight time ----

def amplitude_spectrum(t, r, pad=8):
    """Amplitude spectrum of the series `r` sampled at the times `t` on the capture grid, with gaps.

    The series is put on the grid with zeros at the missing times and Fourier-transformed, zero-padded `pad`
    times so that a peak can be located to a fraction of 1/span. Returns (f [Hz], amplitude): a sinusoid of
    amplitude A in `r` shows as a peak of height about A at its frequency.
    """
    index = np.round((t - t.min()) / CAPTURE_INTERVAL).astype(int)
    grid = np.zeros(index.max() + 1)
    grid[index] = r - r.mean()
    nfft = pad * 2 ** int(np.ceil(np.log2(grid.size)))
    return np.fft.rfftfreq(nfft, CAPTURE_INTERVAL), 2 * np.abs(np.fft.rfft(grid, nfft)) / r.size


def strongest_sinusoid(t, r):
    """The sinusoid A sin(2 pi f t + phase) that stands out most in the series `r` at the times `t`.

    f is the highest peak of the amplitude spectrum between one cycle per record and the Nyquist frequency;
    A and phase then follow by linear least squares at that f. Returns (A, f, phase).
    """
    f, amplitude = amplitude_spectrum(t, r)
    f0 = f[np.argmax(np.where(f >= 1 / (t.max() - t.min()), amplitude, 0))]
    arg = 2 * np.pi * f0 * t
    (a, b), *_ = np.linalg.lstsq(np.column_stack([np.sin(arg), np.cos(arg)]), r - r.mean(), rcond=None)
    return np.hypot(a, b), f0, np.arctan2(b, a)


def fit_trend(flights, n_periodic=0):
    """Least-squares fit of the phase step against radial velocity, with `n_periodic` sinusoids in flight time:

        phase step = slope * v_r + intercept + sum_j A_j sin(2 pi f_j t + phase_j),   t = rx_time_s

    `flights` = [(v_r, phase step, t), ...]. One flight gives that flight's own fit. With several, the slope
    and intercept are shared and each flight has its own sinusoids (the combined fit).
    With `n_periodic` = 0 this is the straight trend line. Otherwise the fit is nonlinear in f_j and phase_j,
    and a frequency only converges from close by, so the sinusoids are added one at a time: each starts at the
    strongest_sinusoid of the residuals so far, and then every parameter is refined together.
    Returns a dict: slope, intercept, sinusoids (one (n_periodic, 3) array of A, f, phase per flight, with
    A >= 0 and -pi < phase <= pi), residuals (one array per flight), and rms_line / rms: the rms residual of
    the straight line alone and of the full fit.
    """
    v, dphi = (np.concatenate(c) for c in list(zip(*flights))[:2])
    split = np.cumsum([f[0].size for f in flights])[:-1]  # where each flight ends in v and dphi
    # Time from the middle of each flight: far from t = 0 a frequency and its phase would be strongly correlated
    middle = [(t.min() + t.max()) / 2 for _, _, t in flights]
    times = [t - m for (_, _, t), m in zip(flights, middle)]

    def model(p):  # p = [slope, intercept, then (A, f, phase) of every sinusoid, flight by flight]
        sinusoids = p[2:].reshape(len(flights), -1, 3)
        periodic = [(s[:, 0] * np.sin(2 * np.pi * s[:, 1] * t[:, None] + s[:, 2])).sum(1)
                    for t, s in zip(times, sinusoids)]
        return p[0] * v + p[1] + np.concatenate(periodic)

    line = np.polyfit(v, dphi, 1)
    sinusoids = np.zeros((len(flights), 0, 3))
    residual = dphi - np.polyval(line, v)
    rms_line = residual.std()
    for _ in range(n_periodic):
        new = [strongest_sinusoid(t, r) for t, r in zip(times, np.split(residual, split))]
        start = np.concatenate([line, np.concatenate([sinusoids, np.array(new)[:, None]], axis=1).ravel()])
        p = optimize.least_squares(lambda q: model(q) - dphi, start, x_scale="jac").x
        line, sinusoids, residual = p[:2], p[2:].reshape(len(flights), -1, 3), dphi - model(p)

    # Report with A >= 0 and the phase at rx_time_s = 0
    amplitude, f = np.abs(sinusoids[..., 0]), sinusoids[..., 1]
    phase = sinusoids[..., 2] + np.pi * (sinusoids[..., 0] < 0) - 2 * np.pi * f * np.array(middle)[:, None]
    phase = np.pi - (np.pi - phase) % (2 * np.pi)
    return dict(slope=line[0], intercept=line[1], sinusoids=list(np.stack([amplitude, f, phase], axis=-1)),
                residuals=np.split(residual, split), rms_line=rms_line, rms=residual.std())


# ---- Residuals as a time series over the flight ----

def residual_psd(capture, r, seg_s=10.0):
    """Welch-averaged periodogram of the residuals `r` of the captures with indices `capture`.

    Missing captures are filled with zero and the PSD is scaled up by the fraction filled, so gaps do not
    lower the level. Segments of `seg_s` seconds (Hann window, 50 % overlap) give a frequency resolution of
    1/`seg_s` Hz, fine enough to separate the harmonics of a once-per-second pattern.
    Returns (frequency [Hz], PSD [rad^2/Hz], number of segments).
    """
    capture = capture.astype(int)
    x = np.zeros(capture.max() - capture.min() + 1)
    x[capture - capture.min()] = r - r.mean()
    nperseg = int(round(seg_s / CAPTURE_INTERVAL))
    f, psd = signal.welch(x, fs=1 / CAPTURE_INTERVAL, nperseg=nperseg, detrend=False)
    return f, psd * x.size / capture.size, (x.size - nperseg) // (nperseg // 2) + 1


def residual_autocorrelation(series, max_lag):
    """Autocorrelation of the residuals at lags of 1 .. `max_lag` captures.

    `series` = [(capture index, residuals), ...], one pair per flight. r(k) = mean product of the
    (mean-removed) residuals of two captures k apart, over every such pair in every flight, divided by the
    variance; a pair with a missing capture does not count. Returns (r, pairs): r(k) and the number of pairs
    behind it.
    """
    values = np.concatenate([r for _, r in series])
    total, pairs = np.zeros(max_lag), np.zeros(max_lag)
    for capture, r in series:
        index = (capture - capture.min()).astype(int)
        grid = np.full(index.max() + 1, np.nan)
        grid[index] = r - values.mean()
        for k in range(1, max_lag + 1):
            product = grid[:-k] * grid[k:]
            total[k - 1] += np.nansum(product)
            pairs[k - 1] += np.count_nonzero(~np.isnan(product))
    return total / pairs / values.var(), pairs


def block_bootstrap_line(x, y, block, n_boot=2000, seed=0):
    """Block bootstrap of the correlation and the least-squares slope of `y` against `x`.

    `block` labels each point with the stretch of flight time it belongs to. Whole blocks are drawn with
    replacement, as many as there are, so the correlation between neighbouring captures inside a block is
    kept; drawing single captures would treat them as independent and make every interval far too narrow.
    Returns (r, slope): one value per resample.
    """
    index = np.unique(block, return_inverse=True)[1]
    # Both statistics follow from six sums, so sum each block once and then add up the drawn blocks
    sums = np.stack([np.bincount(index, w) for w in (np.ones_like(x), x, y, x * x, y * y, x * y)], axis=1)
    draws = np.random.default_rng(seed).integers(0, len(sums), (n_boot, len(sums)))
    n, sx, sy, sxx, syy, sxy = sums[draws].sum(1).T
    cov, var_x, var_y = n * sxy - sx * sy, n * sxx - sx ** 2, n * syy - sy ** 2
    return cov / np.sqrt(var_x * var_y), cov / var_x


# ---- Distribution fits ----

# Skewed densities that can be fitted to a residual histogram (fit_dist_hist). All have the parameters
# (shape, loc, scale) and zero density below `loc`. `shape` names the shape parameter in text output and
# `shape_symbol` in figure legends (the console cannot always print Greek). `shape0` gives a starting shape
# from the sample skewness g:
#   chi-squared: skewness = sqrt(8/k);  log-normal: skewness = (e^s² + 2) sqrt(e^s² - 1) ~ 3 s for small s.
FIT_DISTS = {
    "chi2": dict(dist=stats.chi2, name="chi-squared", symbol="χ²", shape="k", shape_symbol="k",
                 shape0=lambda g: 8 / g ** 2, bounds=(0.5, 1e4)),
    "lognorm": dict(dist=stats.lognorm, name="log-normal", symbol="Log-normal", shape="sigma", shape_symbol="σ",
                    shape0=lambda g: g / 3, bounds=(1e-3, 5.0)),
}


def fit_dist_hist(r, edges, dist):
    """Fit the shifted, scaled density `dist` (a key of FIT_DISTS) to the histogram of `r` over the bins `edges`.

    Model: counts per bin = N * bin width * pdf(x, shape, loc, scale), with N = r.size, so the curve has the
    histogram's normalisation and only (shape, loc, scale) are fitted. Weighted least squares on the bin
    counts (Poisson sigma = sqrt(count), at least 1), started from the moment estimates (shape from the
    skewness, then loc and scale from the mean and std).
    A maximum-likelihood fit does not work here: the density is zero below `loc`, so the MLE puts `loc` at the
    single most negative residual and the shape that results ignores the bulk of the data.
    Returns (shape, loc, scale): k for the chi-squared, the log-space sigma for the log-normal.
    """
    d = FIT_DISTS[dist]
    counts = np.histogram(r, edges)[0]
    centres, width = (edges[1:] + edges[:-1]) / 2, edges[1] - edges[0]
    inside = r[(r >= edges[0]) & (r <= edges[-1])]
    shape0 = d["shape0"](max(stats.skew(inside), 0.1))
    unit_mean, unit_var = d["dist"].stats(shape0, moments="mv")  # of the density with loc 0, scale 1
    scale0 = inside.std() / np.sqrt(unit_var)
    p, _ = optimize.curve_fit(lambda x, shape, loc, scale: r.size * width * d["dist"].pdf(x, shape, loc, scale),
                              centres, counts, p0=[shape0, inside.mean() - unit_mean * scale0, scale0],
                              sigma=np.sqrt(np.maximum(counts, 1)), maxfev=20000,
                              bounds=([d["bounds"][0], -np.inf, 1e-9], [d["bounds"][1], np.inf, np.inf]))
    return tuple(p)


def on_grid(r):
    """`r` rounded to a grid of 1/25 of its robust standard deviation, far finer than any fitted feature.

    A likelihood summed over the grid values, each weighted by its count, is then fast enough to maximise
    again on every bootstrap sample. Returns (grid values, counts, robust standard deviation).
    """
    sd = robust_std(r)
    index, counts = np.unique(np.round(25 * r / sd).astype(np.int64), return_counts=True)
    return index * sd / 25, counts, sd


def fit_dist_ml(r, dist, shapes0=()):
    """Maximum-likelihood fit to `r` of the scipy distribution `dist`, which must be positive everywhere
    (stats.norm, stats.cauchy, stats.t); `shapes0` are starting values for its shape parameters, if any.

    Nelder-Mead on the log of the shapes, loc and log scale (on_grid values), started at the median and the
    robust standard deviation. Returns (*shapes, loc, scale).
    """
    x, counts, sd = on_grid(r)

    def unpack(p):  # optimiser variables -> (*shapes, loc, scale)
        return (*np.exp(p[:len(shapes0)]), p[-2] * sd, np.exp(p[-1]) * sd)

    best = optimize.minimize(lambda p: -counts @ dist.logpdf(x, *unpack(p)),
                             [*np.log(shapes0), np.median(r) / sd, 0.0], method="Nelder-Mead",
                             options=dict(xatol=1e-6, fatol=1e-6, maxiter=4000))
    return unpack(best.x)


def gauss_mix_pdf(x, w, mu, sd):
    """Density at `x` of the Gaussian mixture with component weights `w`, means `mu` and standard deviations `sd`."""
    return (w * stats.norm.pdf(np.asarray(x)[..., None], mu, sd)).sum(-1)


def gauss_mix_cdf(x, w, mu, sd):
    """CDF at `x` of the Gaussian mixture (w, mu, sd)."""
    return (w * stats.norm.cdf(np.asarray(x)[..., None], mu, sd)).sum(-1)


def fit_gauss_mix(r, k, start=None, max_iter=3000, tol=1e-10):
    """Maximum-likelihood fit of a `k`-component Gaussian mixture to `r` by expectation-maximisation (EM).

    Unlike the densities in FIT_DISTS a mixture is positive everywhere, so maximum likelihood works (on_grid
    values). EM only finds a local maximum, so it is run from two starting points and the fit with the higher
    likelihood is kept: (1) means spread over the quantiles of `r`, equal widths; (2) equal means, widths
    spread by factors of 2 (a scale mixture). Pass `start` = (w, mu, sd) to run it once from there instead.
    Returns (w, mu, sd): weights, means and standard deviations, from the narrowest component to the widest.
    """
    x, counts, robust_sd = on_grid(r)
    x, width = x[:, None], robust_sd / 25

    def em(w, mu, sd):
        loglik = -np.inf
        for _ in range(max_iter):
            logp = np.log(w) - np.log(sd) - 0.5 * ((x - mu) / sd) ** 2
            total = special.logsumexp(logp, axis=1)
            previous, loglik = loglik, counts @ total
            if loglik - previous < tol * abs(loglik):
                break
            resp = counts[:, None] * np.exp(logp - total[:, None])  # captures of each grid value owed to each component
            n_k = resp.sum(0)
            w, mu = n_k / r.size, (resp * x).sum(0) / n_k
            sd = np.maximum(np.sqrt((resp * (x - mu) ** 2).sum(0) / n_k), width)
        return loglik, (w, mu, sd)

    if start is not None:
        starts = [start]
    else:
        equal, steps = np.full(k, 1 / k), np.arange(k) - (k - 1) / 2
        starts = [(equal, np.quantile(r, (np.arange(k) + 0.5) / k), np.full(k, r.std())),
                  (equal, np.median(r) + 0.1 * robust_sd * steps, robust_sd * 2.0 ** steps)]
    _, (w, mu, sd) = max((em(*s) for s in starts), key=lambda fit: fit[0])
    order = np.argsort(sd)
    return w[order], mu[order], sd[order]


# ---- Goodness of fit ----

def merge_bins(observed, *expected, min_expected=5.0):
    """Merge neighbouring bins (left to right) until each has at least `min_expected` expected counts, as the
    Pearson test needs; a short remainder at the end is merged into the last full bin. With several `expected`
    arrays (one per candidate distribution) every one of them must reach `min_expected`, so the candidates end
    up on the same bins. Returns the merged (observed, *expected)."""
    rows = np.array([observed, *expected], dtype=float)
    merged, acc = [], np.zeros(len(rows))
    for col in rows.T:
        acc = acc + col
        if acc[1:].min() >= min_expected:
            merged.append(acc)
            acc = np.zeros(len(rows))
    merged[-1] = merged[-1] + acc
    return tuple(np.array(merged).T)


def gof_tests(r, edges, cdf, n_par, simulate_d, n_boot=200, seed=0):
    """Test whether the values `r` are a sample from a fitted distribution with CDF `cdf` and `n_par` fitted
    parameters. Returns a dict of results:

      * Pearson chi-squared (pearson, dof, p_pearson): on the histogram bins `edges` plus one bin for each
        tail outside them, merged so every bin expects >= 5 values; degrees of freedom = bins - 1 - `n_par`.
      * Kolmogorov-Smirnov (d, p_boot): D = largest gap between the data's and the fit's CDFs. The textbook
        p-value assumes the parameters were not taken from the same data, so it is too lenient; the parametric
        bootstrap p-value instead calls `simulate_d(rng)` `n_boot` times, which must draw a sample of the same
        size from the fit, refit it the same way and return its D, and counts how often that D reaches the
        observed one.
    Both tests assume the values are independent of each other.
    """
    full_edges = np.concatenate([[-np.inf], edges, [np.inf]])
    observed = np.histogram(r, full_edges)[0]
    obs, exp = merge_bins(observed, r.size * np.diff(cdf(full_edges)))
    pearson = np.sum((obs - exp) ** 2 / exp)
    dof = obs.size - 1 - n_par

    d_obs = stats.kstest(r, cdf).statistic
    rng = np.random.default_rng(seed)
    d_boot = np.array([simulate_d(rng) for _ in range(n_boot)])
    return dict(n=r.size, pearson=pearson, dof=dof, p_pearson=stats.chi2.sf(pearson, dof),
                d=d_obs, p_boot=(np.sum(d_boot >= d_obs) + 1) / (n_boot + 1))


def _fitted_gof(r, edges, dist, fit, n_boot, seed):
    """gof_tests of `r` against the scipy distribution `dist` with the parameters fit(r). The bootstrap samples
    are refitted with `fit` too. Adds the parameters to the results as "fit"."""
    p = fit(r)

    def simulate_d(rng):
        sim = dist.rvs(*p, size=r.size, random_state=rng)
        return stats.kstest(sim, dist.cdf, args=fit(sim)).statistic

    return dict(gof_tests(r, edges, lambda x: dist.cdf(x, *p), len(p), simulate_d, n_boot, seed), fit=p)


def dist_gof(r, edges, dist, n_boot=200, seed=0):
    """gof_tests of `r` against the density `dist` (a key of FIT_DISTS) fitted to its histogram over `edges`
    (fit_dist_hist). Adds the fit (shape, loc, scale) to the results."""
    return _fitted_gof(r, edges, FIT_DISTS[dist]["dist"], lambda x: fit_dist_hist(x, edges, dist), n_boot, seed)


def ml_gof(r, edges, dist, shapes0=(), n_boot=200, seed=0):
    """gof_tests of `r` against the scipy distribution `dist` fitted to it by maximum likelihood (fit_dist_ml).
    Adds the fit (*shapes, loc, scale) to the results."""
    return _fitted_gof(r, edges, dist, lambda x: fit_dist_ml(x, dist, shapes0), n_boot, seed)


def gauss_mix_gof(r, edges, k=None, n_boot=200, seed=0):
    """Fit a Gaussian mixture of `k` components to `r` (fit_gauss_mix) and run gof_tests on it.

    Without `k`, mixtures of 1 .. MIX_MAX components are fitted and the one with the lowest
    BIC = (3K - 1) ln N - 2 ln L is kept: chosen by the BIC, not by the tests, so that passing them is not
    built in. The bootstrap samples are refitted with the same number of components, with the EM started from
    the fit they were drawn from. The parameters are fitted to the values, not to the test's bins, so the
    Pearson p-value is slightly too low. Adds to the results the fit (w, mu, sd), its `k`, and `bic`: the BIC
    of every K tried (None when `k` was given).
    """
    bic = None
    if k is None:
        bic = np.array([(3 * j - 1) * np.log(r.size) - 2 * np.sum(np.log(gauss_mix_pdf(r, *fit_gauss_mix(r, j))))
                        for j in range(1, MIX_MAX + 1)])
        k = int(np.argmin(bic)) + 1
    fit = w, mu, sd = fit_gauss_mix(r, k)

    def simulate_d(rng):
        component = rng.choice(k, size=r.size, p=w)
        sim = rng.normal(mu[component], sd[component])
        return stats.kstest(sim, gauss_mix_cdf, args=fit_gauss_mix(sim, k, start=fit)).statistic

    t = gof_tests(r, edges, lambda x: gauss_mix_cdf(x, *fit), 3 * k - 1, simulate_d, n_boot, seed)
    return dict(t, fit=fit, k=k, bic=bic)
