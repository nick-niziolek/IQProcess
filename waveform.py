"""Expected (transmitted) Zadoff-Chu waveform and settings of the AERPAW A2G channel sounder.

Mirrors the transmitter in github.com/anilgurses/USRP-Channel-Sounder:
  sounder/WaveformGenerator.py            create_zadoff_chu(), create_waveform()
  config/a2g_500m/baseline_56mhz_tx.yaml  the parameter values below

Only the ZC part of the burst is built. The transmitted burst also ends with a 640-sample CP-OFDM symbol
(create_OFDM) after the last guard, which is not generated here.
"""
import numpy as np

# Waveform, from baseline_56mhz_tx.yaml. The first three are also in the SigMF global metadata.
ZC_ROOT = 1       # WAV_OPTS.ZC.ROOT_IND     (a2g:zc_root)
ZC_LEN = 401      # WAV_OPTS.ZC.SEQ_LEN      (a2g:zc_length), prime
ZC_REPEATS = 8    # WAV_OPTS.ZC.NUM_REPEATS  (a2g:zc_repeats)
GUARD_LEN = 128   # WAV_OPTS.GUARD_LEN_SAMPS: zeros after each ZC repeat
TX_PEAK = 0.85    # create_waveform() default: burst peak backed off from DAC full scale
PERIOD = ZC_LEN + GUARD_LEN  # samples from one ZC repeat to the next (529)

# Radio settings. process.py reads them from the SigMF metadata; post_process.py works from the results CSVs,
# which do not carry them, and uses these.
SAMPLE_RATE = 56e6        # [S/s]
CENTER_FREQ = 3.4e9       # [Hz]
CAPTURE_INTERVAL = 10e-3  # one burst (capture) every 10 ms
SPEED_OF_LIGHT = 299792458.0  # [m/s]

# A frequency offset f advances the phase by 2 pi f PERIOD / SAMPLE_RATE from one ZC repeat to the next
HZ_PER_RAD = SAMPLE_RATE / (2 * np.pi * PERIOD)  # frequency offset per unit of that phase step
# Doppler theory, f_D = -v_r fc / c, as a phase step per unit radial velocity [rad per m/s]
DOPPLER_SLOPE = -CENTER_FREQ / SPEED_OF_LIGHT * 2 * np.pi * PERIOD / SAMPLE_RATE


def zc_sequence(root=ZC_ROOT, length=ZC_LEN):
    """Unit-amplitude ZC sequence, identical to commpy.zcsequence(root, length) used by the reference.

    x[n] = exp(-j*pi*u*n*(n + cf) / N),  cf = N mod 2,  n = 0..N-1
    """
    n = np.arange(length)
    return np.exp(-1j * np.pi * root * n * (n + length % 2) / length)


def zc_burst(zc, repeats=ZC_REPEATS, guard_len=GUARD_LEN, tx_peak=TX_PEAK):
    """ZC part of the transmitted burst: `repeats` x [ZC, `guard_len` zeros] = 8 x 529 = 4,232 samples.

    create_waveform() follows every repeat with a guard and scales the whole burst so that its peak is
    TX_PEAK. The unit-amplitude ZC sets that peak (the OFDM symbol peaks at 0.9), so the ZC amplitude is TX_PEAK.
    """
    return tx_peak * np.tile(np.concatenate([zc, np.zeros(guard_len)]), repeats)
