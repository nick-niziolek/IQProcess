"""Signal processing for the A2G channel sounder: correlation, peak picking and the phase step between repeats.

Mirrors SigProcessor in github.com/anilgurses/USRP-Channel-Sounder post_processing/utils/sig_processor.py:
  correlate()        SigProcessor.getCIR()
  find_peaks()       SigProcessor.getPeaks() + corrPeaksToSampleIndices()
  peak_phase_step()  lag-1 term of SigProcessor.estimateZCFreqOffset()
"""
import numpy as np
from scipy import signal


def correlate(rx, ref):
    """Matched filter: cross-correlate the received samples `rx` with the known sequence `ref`.

    xcorr[i] = sum_n rx[n + lags[i]] * conj(ref[n])   (scipy conjugates the second argument)

    lags[i] is the sample of `rx` where `ref` would start. With `ref` = one ZC repeat there is one peak per
    repeat (8 per burst, 529 samples apart), and the shape around each peak approximates the channel
    impulse response.
    """
    xcorr = signal.correlate(rx, ref, mode="full", method="fft")
    lags = signal.correlation_lags(len(rx), len(ref), mode="full")
    return xcorr, lags


def find_peaks(xcorr, lags, ref_len, noise_factor=8.0, rel_height=0.5):
    """Start samples (in rx) of each detected copy of the reference sequence.

    As in the reference getPeaks(), peaks of |xcorr| must be at least `ref_len` apart. The reference also
    asks for a fixed prominence of 40. That is an absolute level, and weak bursts in this dataset peak below
    it (f11 capture 15000 peaks at ~15), so two relative thresholds are used instead:
      * gate: max |xcorr| must exceed `noise_factor` x median |xcorr| (the noise floor). Noise-only
        captures sit at ~4x, real bursts at >~14x (300 f11 captures checked).
      * height: peaks must reach `rel_height` x the max. A noise-floor threshold alone would also pick up
        the ZC x OFDM-tail cross-correlation (~9 % of the main peak) on strong captures.
    Peaks whose full sequence would not fit inside rx are dropped, as in corrPeaksToSampleIndices().
    """
    mag = np.abs(xcorr)
    if mag.max() < noise_factor * np.median(mag):
        return np.array([], dtype=int)  # nothing rises above the noise floor: no burst
    peaks, _ = signal.find_peaks(mag, distance=ref_len, height=rel_height * mag.max())
    starts = lags[peaks]
    n_rx = lags[-1] + 1  # the last 'full' lag is len(rx) - 1
    return starts[(starts >= 0) & (starts + ref_len <= n_rx)]


def peak_phase_step(xcorr, lags, first_peak, period, repeats):
    """Mean phase step [rad] between consecutive ZC repeats: angle(sum_k c[k+1] * conj(c[k])).

    c[k] is xcorr at first_peak + k*period: the same point of the channel response in every repeat.
    Taking each detected peak instead fails when one lands on a neighbouring sample, because the
    correlation phase changes quickly across a peak. On f11 that gave ~940 Hz errors in 17 % of captures.
    Summing the complex products is a magnitude-weighted circular mean, so wrapping at ±pi is handled.
    A frequency offset f advances the phase by 2*pi*f*period/fs per repeat.
    (The reference uses raw sample blocks, vdot(block[k], block[k+1]), at every lag.)
    """
    c = xcorr[first_peak + period * np.arange(repeats) - lags[0]]  # xcorr index = lag - lags[0]
    return np.angle(np.sum(c[1:] * np.conj(c[:-1])))
