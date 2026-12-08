# AERPAW A2G Channel Sounding Analysis

Analysis of the AERPAW 3.4 GHz air-to-ground channel-sounding dataset: the frequency offset of every sounding
burst, measured from the phase step between its repeated Zadoff-Chu (ZC) sequences, and how that offset relates to
the UAV's radial velocity (Doppler). See [docs/DATASET.md](docs/DATASET.md) for the dataset and
[docs/EXPECTED_SIGNAL.md](docs/EXPECTED_SIGNAL.md) for the transmitted waveform. The signal processing follows the
reference sounder, [anilgurses/USRP-Channel-Sounder](https://github.com/anilgurses/USRP-Channel-Sounder).

## Running

Requires Python with `numpy`, `scipy` and `matplotlib` (tested with Python 3.11, numpy 2.2, scipy 1.13,
matplotlib 3.8). Run from this folder:

```
python process.py f11                  # stage 1: figure of the mid-flight capture + scan of the whole flight
python process.py f12 --capture 3150   # choose the capture shown in the figure
python process.py f11 --stride 10      # scan only every 10th capture (faster)
python post_process.py                 # stage 2: statistics of every results/*_doppler_scan.csv (about 4 minutes)
python post_process.py f11 --show      # one flight only, and show the figures as well as saving them
```

`process.py` reads the recordings from `data/` (`<flight>.sigmf-meta`, `<flight>.sigmf-data` and the reference
NPZ named in the metadata), which are not part of this folder. `post_process.py` only needs the scan results in
`results/`; those of flights f11 and f12 are included.

## Code

| Module | Role |
|---|---|
| [process.py](process.py) | **Stage 1 runner**: one capture's figure, then the scan of the whole flight |
| [waveform.py](waveform.py) | Expected ZC sequence and burst; sounder settings and the conversions derived from them |
| [sigmf_handler.py](sigmf_handler.py) | Reads the SigMF metadata, I/Q samples and UAV telemetry |
| [signal_processing.py](signal_processing.py) | Correlation, peak detection, phase step between ZC repeats |
| [doppler_scan.py](doppler_scan.py) | Per-capture scan of a flight: results CSV and summary |
| [post_process.py](post_process.py) | **Stage 2 runner**: stacks the results CSVs, builds every figure and text report |
| [analysis.py](analysis.py) | Numerics for stage 2: trend fits, spectra, distribution fits, goodness-of-fit tests |
| [plotting.py](plotting.py) | Figure panels for both stages, one function per panel |

## Outputs

Stage 1 (`process.py`):

| Output | Contents |
|---|---|
| `figures/<flight>_capture<N>.png` | Spectrogram, correlation, constellation and UAV track for one capture |
| `results/<flight>_doppler_scan.csv` | One row per kept capture: `capture, rx_time_s, mean_dt_us, mean_dphi_rad, freq_offset_hz, radial_velocity_mps, tx_distance_m` |
| `results/<flight>_doppler_scan.txt` | Kept/dropped counts, column statistics, fit of frequency offset against radial velocity |

Stage 2 (`post_process.py`) fits the phase step (`mean_dphi_rad`) against radial velocity by least squares and
studies each capture's *residual* from that trend line: for each flight on its own, and for all flights pooled
against one combined line. It writes one folder of figures and text reports per data set:

| Folder in `figures/` | Captures | Contents |
|---|---|---|
| `all_captures/` | Every kept capture | Phase step vs. radial velocity (density and scatter); histogram of the residuals, plain and with shifted chi-squared, shifted log-normal and Gaussian-mixture fits, each with its goodness-of-fit report; residual vs. distance from the TX; periodogram and autocorrelation of the residual over flight time |
| `periodic_outliers_removed/` | Without the captures at x.00 s and x.20 s of every second, which are about ±1150 Hz off | The same |
| `periodic_outliers_removed_sinusoid_fit/` | As above | The trend line refitted with two sinusoids in flight time: fitted parameters, amplitude spectrum before and after, then the same residual analyses |
| `capture_to_capture_differences/` | As above | Change of the residual from one capture to the next, with normal, Cauchy, Student t and Gaussian-mixture fits and their goodness-of-fit report |
| `velocity_correlation/` | As above | Correlation between radial velocity and phase step, signed and in magnitude, tested with a block bootstrap over flight time |

The module docstring of [post_process.py](post_process.py) lists every file. Each text report states its data set,
its columns and the tests it used.

## How the frequency offset is calculated

### The idea

Each capture holds one sounding burst: 8 identical Zadoff-Chu (ZC) sequences of $N = 401$ samples, each followed
by $G = 128$ zeros. Consecutive repeats therefore start $P = N + G = 529$ samples ($9.446\ \mu s$ at
$f_s = 56$ MS/s) apart. If the received signal is offset in frequency by $f$, every repeat arrives rotated in phase by
$2\pi f P / f_s$ relative to the one before it. The frequency offset is found by measuring that phase step.

### Steps (per capture)

1. **Read the capture**: $x[n]$, 28,000 complex samples (`sigmf_handler.read_capture`).
2. **Build the expected sequence**: $z[n] = e^{-j\pi u n (n+1)/N}$ with root $u = 1$, unit amplitude
   (`waveform.zc_sequence`). This is the same formula as `commpy.zcsequence`, which the reference uses. It matches
   the stored transmitted waveform to $1.5\times10^{-7}$.
3. **Matched filter**: $c[m] = \sum_n x[n+m]\, z^*[n]$ (`signal_processing.correlate`, which is
   `scipy.signal.correlate`, as in the reference `getCIR`). Lag $m$ is the sample where the ZC would start, so there
   is one peak per repeat.
4. **Find the 8 ZC peaks** $p_0 \dots p_7$ (`signal_processing.find_peaks`):
   - Peaks must be at least $N$ samples apart.
   - $\max|c|$ must be at least 8 times the median $|c|$ (the noise floor).
   - Each peak must reach at least half of $\max|c|$.

   The capture is kept only if there are exactly 8 peaks and every spacing is $529 \pm 1$ samples.
5. **Sample the correlation on the repeat grid**: $c_k = c[p_0 + kP]$ for $k = 0 \dots 7$.
6. **Mean phase offset between ZC peaks** (`signal_processing.peak_phase_step`; CSV column `mean_dphi_rad`):

$$\Delta\phi = \arg \sum_{k=0}^{6} c_{k+1}\, c_k^*$$

7. **Convert to frequency** (CSV column `freq_offset_hz`):

$$\hat f = \frac{\Delta\phi\, f_s}{2\pi P} = \frac{\Delta\phi}{2\pi \cdot 9.446\ \mu s}$$

### Why it works

Let $y[n]$ be the burst as received through the channel but without any frequency offset. Then
$x[n] = e^{j(2\pi f n/f_s + \theta)}\, y[n]$, plus noise. The 8 repeats are identical. If the channel is static over
the 87 µs burst, then $y[n + P] = y[n]$ from one repeat to the next. Substituting into the correlation gives:

$$c_k = \sum_{n=0}^{N-1} x[p_0 + kP + n]\, z^*[n] = e^{j 2\pi f k P / f_s}\, c_0
\quad\Rightarrow\quad c_{k+1}\, c_k^* = |c_k|^2\, e^{j 2\pi f P / f_s}$$

Everything except the per-repeat rotation cancels: the ZC modulation, the channel phase and the phase drift
within one sequence. A positive $\Delta\phi$ means the received signal is above the nominal centre frequency.

The derivation assumes:
- $f$ is constant over the burst.
- The channel does not change within 87 µs.
- Multipath delays are shorter than the 128-sample (2.29 µs) guard, so no echo of one repeat spills into the next
  repeat's window.

### Design choices

- **Grid instead of detected peaks.** In about 17 % of captures one detected peak lands one sample off the grid
  (a 528- or 530-sample spacing). This happens when the true peak falls between two samples. The correlation phase
  changes quickly across a peak, so taking the phase at the detected peaks gave errors of about 940 Hz on those
  captures (f11 test). Sampling at $p_0 + kP$ reads the same point of the channel response in every repeat.
- **Sum of complex products instead of averaging angles.** Averaging wrapped angles breaks near $\pm\pi$.
  The angle of the summed products is a circular mean, and it gives more weight to strong peaks
  (each pair counts in proportion to $|c_k|^2$).
- **Neighbouring repeats only, single pass.** The reference `SigProcessor.estimateZCFreqOffset` differs in three
  ways:
  - It correlates raw sample blocks, `vdot(block[k], block[k+lag])`, at every lag from 1 to 7.
  - It combines the lags with a magnitude-weighted average.
  - It runs a coarse pass, corrects the signal, then runs a fine pass.

  Here only lag 1 is used, on the matched-filter outputs, and the signal is not corrected.
- **Repeat period.** The reference (commit `c2051a8`) cuts blocks every `seq_len` = 401 samples and is set up with
  4 repeats. That assumes back-to-back repeats with no guard. This dataset has 128-sample guards, so $P = 529$ is
  used here (`waveform.GUARD_LEN`).

### Range and sensitivity

- **Unambiguous range:** $|f| < f_s / (2P) = \pm 52.9$ kHz. Observed offsets are a few hundred Hz.
- **Sensitivity:** 1 Hz corresponds to $\Delta\phi = 2\pi P / f_s = 5.94\times10^{-5}$ rad. The typical
  +135 Hz is $\Delta\phi \approx 0.008$ rad.

### What the frequency offset contains

$$\hat f = f_D + f_\mathrm{osc}, \qquad f_D = -\frac{v_r f_c}{c} \approx -11.34\ \mathrm{Hz\ per\ m/s}\ \ (f_c = 3.4\ \mathrm{GHz})$$

- $f_\mathrm{osc}$ is the frequency offset between the TX and RX oscillators.
- $v_r$ is the radial velocity from the TX: positive moving away, negative moving towards it.

The dataset has no velocity logs, only UAV position fixes at 10 Hz, so $v_r$ is derived from position
(`doppler_scan.tx_geometry`):
1. Compute the 3D TX-to-UAV distance from the telemetry with a flat-earth projection about the TX. This matches the
   dataset's `uav2ground_dist` to about 0.1 m.
2. Differentiate it at each new fix with `np.gradient`.
3. Interpolate to each capture's rx time. Captures before the telemetry starts get NaN.

The distance from step 1, interpolated the same way, is saved as `tx_distance_m`.

The summary fits $\hat f = a\, v_r + b$ by least squares over the kept captures that have telemetry:

| | f11 | f12 |
|---|---|---|
| Captures kept (all 8 peaks on the grid) | 29,986 / 30,901 | 58,624 / 58,659 |
| Median $\hat f$ (robust spread, 1.4826 × MAD) | +134.8 Hz (156.9 Hz) | +126.4 Hz (122.9 Hz) |
| Slope $a$ (theory −11.34 Hz per m/s) | −11.69 ± 0.39 | −8.84 ± 0.38 |
| Intercept $b$, the oscillator offset | +154.6 ± 1.4 Hz | +141.9 ± 0.9 Hz |
| corr($\hat f$, $v_r$) | −0.17 | −0.10 |

The ± values come from the `np.polyfit` covariance, which treats captures as independent. Captures 10 ms apart
are correlated, so the true uncertainties are larger.

### Limitations

- **Per-capture noise is larger than the Doppler signal.**
  - Even on strong captures, $\hat f$ scatters by about 140 Hz around its local trend.
  - That is well above what thermal noise alone predicts at that SNR. Oscillator phase noise is a likely but
    unverified cause.
  - Doppler here spans only about ±90–120 Hz, so it shows up only when many captures are averaged (the fit), not in
    a single capture.
- **f12's slope is 22 % below theory**, well outside its standard error. The cause is not known. Possibilities
  include oscillator drift that happens to track the flight pattern, or timing offsets between telemetry and
  captures.
- **Clipped captures are included.** Strong captures near the TX clip at the ADC rail.
- **Lag 1 only.** Using longer lags, as the reference does, would reduce the per-capture noise.

### Why the peak spacing (`mean_dt_us`) is not used

Doppler also stretches the repeat period, by a factor of $(1 + v_r/c)$. That is $P\, v_r / c \approx 2\times10^{-5}$
samples at 10 m/s. Integer peak positions averaged over 7 spacings resolve only 1/7 of a sample (2.55 ns).
`mean_dt_us` is therefore 529 samples in about 85 % of captures and 529.14 (one peak a sample late) in most of the
rest. It carries no usable velocity information. Its correlation with $v_r$ is +0.03 for f11 and +0.02 for f12.
