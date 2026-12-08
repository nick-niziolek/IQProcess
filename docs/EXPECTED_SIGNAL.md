# Expected Signal in the AERPAW 3.4 GHz A2G Dataset

This note describes the signal you should expect to find in the raw I/Q captures (`data/f1x.sigmf-data`), what it looks like in time, frequency, and I/Q space, and how that was determined from the dataset. In short:

> Each capture contains **one sounding burst of 4,872 samples (87.0 µs at 56 MS/s)**. The burst is **eight repeats of a length-401, root-1 Zadoff–Chu (ZC) sequence**, each followed by **128 zeros**, and then **one CP-OFDM symbol** (128-sample cyclic prefix + 512-point symbol, 492 QPSK-loaded subcarriers). It is centred on 3.4 GHz and fills the whole ±28 MHz receive band.

The ZC part is what the metadata advertises. The OFDM tail is not described anywhere in the metadata or README. It was found by inspecting the reference waveform directly (see [§3.4](#34-the-640-sample-tail-is-a-cp-ofdm-symbol)).

---

## 1. Summary of the expected signal

| Property | Value | Source |
|---|---|---|
| Carrier frequency | 3.4 GHz | `core:frequency` (every capture) |
| Sample rate / complex bandwidth | 56 MS/s → 56 MHz (±28 MHz) | `core:sample_rate` |
| Receiver hardware | Ettus USRP B210 | `core:hw` |
| Sample format | `cf32_le` (complex float32) | `core:datatype` |
| Waveform type | Zadoff–Chu | `a2g:waveform` |
| ZC length *N* | 401 (prime) | `a2g:zc_length` |
| ZC root *u* | 1 | `a2g:zc_root` |
| ZC repeats | 8 | `a2g:zc_repeats` |
| ZC sequence | `x[n] = 0.85 · exp(−jπ·u·n(n+1)/N)`, n = 0…400 | fitted to `reference` (error 6×10⁻⁸) |
| Guard after each ZC | 128 zero samples (2.29 µs) | `reference` |
| ZC repeat period | 529 samples (9.45 µs) | `reference` |
| Tail | 640-sample CP-OFDM symbol (11.43 µs) | `reference` |
| Total burst length | 4,872 samples (87.0 µs) | `reference` |
| Capture length | 28,000 samples (0.5 ms) | `core:sample_start` spacing |
| Capture interval | ~10 ms (100 captures/s) | `a2g:rx_time_s` spacing |
| Bursts per capture | 1, typically starting ~130–200 samples (~2.4–3.5 µs) in | cross-correlation of real captures |
| Burst duty cycle within the flight | ≈ 0.87 % (87 µs every 10 ms) | derived |

The reference waveform is identical in `f11.npz` and `f12.npz`, so the same burst is used in every flight.

---

## 2. Burst structure

```
|<------------------------------ 4,872 samples = 87.0 µs ------------------------------>|
| ZC 401 | 0×128 | ZC 401 | 0×128 | ... (8 repeats total) ... | ZC 401 | 0×128 | CP 128 | OFDM 512 |
0       401     529      930    1058                         3703    4104    4232     4360       4872
|<- 529 ->|
```

The 17 segments of the reference waveform, measured from `reference`:

| Samples | Length | Content |
|---|---|---|
| 0 – 400 | 401 | ZC repeat 1 |
| 401 – 528 | 128 | zeros |
| 529 – 929 | 401 | ZC repeat 2 |
| … | … | … (same pattern, period 529) |
| 3703 – 4103 | 401 | ZC repeat 8 |
| 4104 – 4231 | 128 | zeros |
| 4232 – 4359 | 128 | OFDM cyclic prefix (exact copy of samples 4744–4871) |
| 4360 – 4871 | 512 | OFDM symbol body |

All eight ZC repeats are bit-identical. Each correlates at 1.000000 with the ideal root-1 sequence.

### 2.1 The Zadoff–Chu section

For an odd length *N* and a root *u* coprime with *N*, the Zadoff–Chu sequence is

$$
x_u[n] = \exp\!\left(-j\,\frac{\pi\,u\,n\,(n+1)}{N}\right), \qquad n = 0,1,\dots,N-1 .
$$

Here *N* = 401 and *u* = 1. In the dataset it is scaled by 0.85, which leaves some headroom below the DAC full scale. The fitted complex gain is exactly `0.85 + 0j`.

What this sequence looks like:

- **In time (magnitude):** flat. Every ZC sample has |x| = 0.85. Within a repeat the envelope does not vary at all, and PAPR = 0 dB.
- **In time (phase):** quadratic in *n*. The phase increases by an amount that grows linearly from sample to sample.
- **Instantaneous frequency:** because the phase is quadratic, the frequency is linear in time, so **a root-1 ZC is a discrete linear chirp**. It is f(n) = −u(n + ½)/N · fs (wrapped to ±fs/2). Each repeat therefore starts near 0 Hz and sweeps down to −28 MHz. It then wraps to +28 MHz and continues down to 0 Hz. The whole 56 MHz band is swept exactly once every 401 samples (7.16 µs). Measured values from the reference: −0.14, −3.63, −7.12, … −24.58, then +27.93, +24.44, … +3.49 MHz, a constant step of −3.49 MHz every 25 samples (0.140 MHz per sample). A spectrogram shows eight sawtooth chirps.
- **In frequency:** the DFT magnitude is exactly flat. |X[k]| = √401 = 20.025 for all 401 bins (max/min = 1.0000001). The burst puts equal energy at every frequency in the band.
- **On an I/Q (constellation) plot:** not a QAM/PSK grid. The ideal ZC is **401 points spread around a single circle of radius 0.85**. A received, equalised burst should form a ring, not clusters.

### 2.2 The OFDM tail

After the eighth ZC guard there is one cyclic-prefix OFDM symbol:

| Parameter | Value |
|---|---|
| FFT size | 512 |
| Cyclic prefix | 128 samples (2.29 µs), equal to the 128-sample ZC guard |
| Subcarrier spacing | 56 MHz / 512 = 109.375 kHz |
| Active subcarriers | 492 of 512, indices −255…−10 and +10…+255 |
| Null subcarriers | DC ±9 (19 bins, ≈ ±1 MHz around the carrier) plus the Nyquist bin −256 |
| Subcarrier modulation | 4-point PSK on the axes, {+1, +j, −1, −j}, all with equal magnitude |
| Occupied bandwidth | ≈ ±27.9 MHz |

Unlike the ZC section, the OFDM tail is **not** constant-envelope. Its amplitude ranges from 0.011 to 0.765, PAPR is 8.4 dB, and the I/Q values are close to Gaussian (kurtosis 3.05). On a constellation plot its raw time samples form a cloud, not a ring. Equalised in the frequency domain, they should collapse to the four axis points.

The null bins around DC fit a direct-conversion radio like the B210. Its LO leakage and DC offset land at 0 Hz, so data is usually kept out of those bins. That is an inference about why the designers did it, not something the dataset states.

---

## 3. How this was determined

There are four lines of evidence: the metadata, the stored reference waveform, the received I/Q, and the theory of why a channel sounder would use this waveform.

### 3.1 The metadata says it is Zadoff–Chu

The `global` block of every `.sigmf-meta` file contains:

```json
"a2g:waveform": "Zadoff-Chu",
"a2g:zc_length": 401,
"a2g:zc_root": 1,
"a2g:zc_repeats": 8,
"a2g:reference_npz": "f11.npz"
```

and the README says the NPZ's `reference` array is "the transmitted reference waveform." The README also points to the USRP Channel Sounder code (github.com/anilgurses/USRP-Channel-Sounder) as the generator. This is the starting hypothesis. Each claim was then checked against the actual numbers.

### 3.2 The reference waveform matches the ZC formula exactly

The first 401 samples of `reference` were compared with three candidate formulas:

| Candidate | Normalised correlation | Max sample error |
|---|---|---|
| exp(−jπ·u·n(n+1)/N), u = 1 | **1.000000** | **5.8 × 10⁻⁸** (float32 rounding) |
| exp(+jπ·u·n(n+1)/N) (conjugate root) | 0.050 | 0.89 |
| exp(−jπ·u·n²/N) (even-N form) | 0.637 | 1.01 |

The match is exact to float32 precision with a gain of 0.85. This confirms the standard odd-length ZC definition, its sign convention, *N* = 401, and *u* = 1. All eight repeats (starting at 0, 529, 1058, …, 3703) gave the same 1.000000 correlation.

The burst layout (401 on / 128 off ×8, then 640 on) came from scanning `|reference| > 0` for runs of non-zero and zero samples.

### 3.3 Properties checked against theory

The ideal sequence was computed directly to confirm the CAZAC (Constant Amplitude, Zero AutoCorrelation) properties the sounder relies on:

| Property | Theory | Measured |
|---|---|---|
| Constant amplitude | \|x[n]\| = const | 0.85 for every ZC sample |
| Flat spectrum | \|X[k]\| = √N | 20.025 = √401 for every bin |
| Periodic autocorrelation | N at lag 0, 0 elsewhere | 401 at lag 0, max sidelobe 4.8 × 10⁻¹² |
| Cross-correlation between roots | \|·\| = √N at all lags (N prime) | root 1 vs root 2: exactly 20.025 at every lag |

For the full 4,872-sample burst (aperiodic autocorrelation), the main peak is accompanied by "comb" peaks at multiples of ±529 samples. This is expected because the ZC repeats every 529 samples; the lag-529 peak is 0.854 of the main peak. Away from those lags, the largest sidelobe is 2.5 % of the main peak (−32 dB).

### 3.4 The 640-sample tail is a CP-OFDM symbol

The metadata mentions only the ZC repeats, so the last 640 samples needed their own analysis:

1. **It is not ZC.** Its correlation with root 1–5 ZC sequences is ≤ 0.055. Its best match against any cyclic shift of the root-1 ZC is 0.093.
2. **It is not constant-envelope.** The amplitude spans 0.011–0.765, PAPR is 8.4 dB, and the I-channel kurtosis is 3.05, which is Gaussian-like and typical of OFDM.
3. **It contains an exact internal repeat at lag 512.** Self-correlation of the tail is 1.000 at lag 512 and ≤ 0.33 at every other lag. Samples 0–127 equal samples 512–639 to zero error. This is the signature of a **128-sample cyclic prefix on a 512-sample OFDM symbol**.
4. **A 512-point FFT of the symbol body** (removing the CP) shows 492 occupied bins with identical magnitude (0.29556 ± 1×10⁻⁷). There are 20 empty bins: DC through ±9 and bin −256. Every occupied bin's phase is one of 0, ±π/2, π. Raising the symbols to the 4th power gives exactly 1 (error 9×10⁻⁷), which confirms 4-point PSK on the {±1, ±j} axes.

The dataset does not say what this symbol is for. Common uses for a known OFDM symbol in a sounder are a frequency-domain channel estimate (one complex gain per 109 kHz subcarrier) and a second synchronisation reference. Because its contents are fully known (it is part of `reference`), it can be used exactly like the ZC section for matched filtering.

### 3.5 The received captures contain this burst

The analysis also checked that the waveform is actually present in the raw I/Q. **300 captures spread evenly across flight F11** (from 30,901) were cross-correlated with `reference`:

| Check | Result |
|---|---|
| Normalised correlation with `reference` at the peak | median **0.80**; 5th–95th percentile 0.52–0.94 |
| Captures with a clear burst (correlation > 0.3) | **97.3 %** |
| Captures with **exactly 8** ZC correlation peaks (>50 % of max) | **95 %** (285/300) |
| Spacing between ZC peaks (example mid-flight capture) | 217, 746, 1275, …, 3920 → **exactly 529 samples apart** |
| Wrong-root test: peak with a root-2 ZC ÷ peak with root 1 | median **0.10** (root 1 is clearly the transmitted root) |
| Burst start within the 28,000-sample capture | mostly samples ~134–194 (≈ 2.4–3.5 µs) |
| Second full-burst correlation peak elsewhere in capture | median 0.9 % of the main peak (one burst per capture) |
| Estimated burst SNR | median 20.7 dB; 5th–95th percentile 1.4–31.1 dB |
| Carrier frequency offset (from phase rotation across 529-sample repeats) | median +112 Hz; 5th–95th percentile −113 to +491 Hz |
| Received burst spectrum (strongest capture) | 28.1 / 30.3 / 30.9 / 29.5 / 26.4 dB in −28…−25 / −20…−10 / −5…5 / 10…20 / 25…28 MHz |

The received spectrum is nearly flat across the band, as the ZC's flat DFT predicts. The 2–4 dB roll-off at ±25–28 MHz is expected from the B210's anti-alias filter near the Nyquist edge. The few captures without 8 clean peaks are low-SNR captures where noise peaks pass the 50 % threshold. This fits the 2.7 % of captures with weak correlation.

The CFO is small (hundreds of Hz). Two effects contribute: the residual offset between the TX and RX oscillators, and Doppler, which at 3.4 GHz is about 11 Hz per m/s of radial UAV velocity. This is well inside the ±52.9 kHz range that can be estimated without ambiguity from the 529-sample repeat spacing (±fs / (2·529)).

---

## 4. Why a channel sounder uses this waveform

These properties explain why the waveform was chosen. They also tell you what each part of the data should be used for.

1. **Delay-domain impulse response by correlation.** Because the periodic autocorrelation is a perfect delta, correlating the received signal with the ZC gives the channel impulse response h(τ) directly, without sidelobes that could hide weak multipath. The delay resolution is 1/56 MHz = 17.9 ns, or ≈ 5.4 m of path-length difference.
2. **Flat spectrum = equal SNR at every frequency.** All of the 56 MHz band is probed with the same power, so the channel frequency response H(f) can be estimated uniformly across the band.
3. **Constant envelope = efficient transmission.** A PAPR of 0 dB lets the transmitter's power amplifier run near saturation without distortion. This maximises link budget, which matters for air-to-ground path-loss measurements that reach long ranges.
4. **Prime length (401).** When N is prime, every root 1…400 is valid and the cross-correlation between any two roots is a constant √N. Different transmitters (or links) could use different roots with low mutual interference.
5. **Zero guard of 128 samples.** It absorbs multipath up to 2.29 µs of excess delay (≈ 686 m of extra path length) before the next repeat starts, so echoes from one repeat do not overlap the next.
6. **Eight repeats.** These allow (a) coherent averaging, giving up to 10·log₁₀(8) ≈ 9 dB processing gain on top of the 26 dB (10·log₁₀ 401) from one ZC correlation, and (b) CFO/Doppler estimation from the phase change between repeats 529 samples apart.
7. **Duty cycle.** One 87 µs burst every 10 ms gives 100 channel snapshots per second. At typical UAV speeds (~10 m/s) that is one snapshot every ~10 cm, or about one wavelength (8.8 cm at 3.4 GHz). That is enough to track small-scale fading. The `path_loss_db` column in the CSV is reported at this same 10 ms rate.

---

## 5. What you should therefore see in the data

| View | Expected appearance |
|---|---|
| **Capture envelope \|x(t)\|** | Noise floor, then ~2.5–3.5 µs into the capture eight flat-topped 7.16 µs pulses separated by 2.29 µs gaps, then a fluctuating 11.4 µs OFDM segment, then noise for the remaining ~410 µs. Multipath and the receiver filter round the pulse edges. |
| **Spectrogram within a capture** | Eight sawtooth chirps sweeping 0 → −28 MHz, wrapping to +28 → 0 MHz in 7.16 µs each, followed by a short block that fills the band evenly except for a ~2 MHz notch at DC. |
| **Flight-long waterfall (PSD per capture)** | A wideband, nearly flat plateau across ±28 MHz whose level follows path loss (stronger when the UAV is near the tower), sitting ~0.9 % duty-cycle-averaged above the noise floor. |
| **Raw I/Q constellation** | A noise blob (most of the capture) plus a ring/annulus from the ZC samples, rotated and smeared by channel phase, CFO, and multipath. |
| **After CFO removal + single complex gain** | A ring of radius 0.85, broadened by multipath ISI and the band-edge filter roll-off. |
| **After a data-aided FIR (LS) equaliser** | A tight ring at radius 0.85 that matches the 401 ideal ZC points. Residual error is largest for samples whose chirp frequency is near ±28 MHz. |
| **Matched-filter output with one ZC repeat** | 8 sharp peaks 529 samples apart. Each peak's shape is the channel impulse response (direct path + delayed echoes, e.g. ground reflection). |
| **512-point FFT of the OFDM body (after CP removal, CFO correction, and dividing by the channel)** | 492 points clustered at {+1, +j, −1, −j} (scaled), with nulls at DC ±9 and bin −256. |

---

## 6. Reproducing the checks

```python
import json, numpy as np

ref = np.load("data/f11.npz")["reference"].astype(complex)        # 4,872 samples
N, u = 401, 1
n = np.arange(N)
zc = np.exp(-1j * np.pi * u * n * (n + 1) / N)

# 1. Reference = 0.85 * ZC, repeated every 529 samples
for r in range(8):
    seg = ref[r * 529 : r * 529 + N]
    print(r, abs(np.vdot(zc, seg)) / (np.linalg.norm(zc) * np.linalg.norm(seg)))  # -> 1.0
print(np.vdot(zc, ref[:N]) / N)                                     # -> (0.85+0j)

# 2. Tail is CP-OFDM: 128-sample CP on a 512-point symbol, QPSK on axes
tail = ref[4232:]
print(np.abs(tail[:128] - tail[512:]).max())                       # -> 0.0
S = np.fft.fft(tail[128:])
occ = np.abs(S) > 1e-3 * np.abs(S).max()
print(occ.sum(), np.unique(np.round(np.angle(S[occ]) / (np.pi / 2)) % 4))  # -> 492, [0 1 2 3]

# 3. Find the burst in a real capture
meta = json.load(open("data/f11.sigmf-meta"))
iq = np.memmap("data/f11.sigmf-data", dtype="<c8", mode="r")
s = meta["captures"][15000]["core:sample_start"]
x = np.asarray(iq[s : s + 28000]).astype(complex)
c = np.abs(np.correlate(x, zc, "valid"))
peaks = np.flatnonzero((c > 0.5 * c.max()) & (c >= np.roll(c, 1)) & (c >= np.roll(c, -1)))
print(peaks, np.diff(peaks))                                       # 8 peaks, spacing 529
```

---

## 7. Caveats

- The ZC parameters come from both the metadata and an exact numerical fit. The OFDM tail's structure was **inferred from the waveform alone**. Its purpose (what the post-processing does with it) is not documented in the dataset, so check the referenced USRP Channel Sounder code before relying on any particular interpretation.
- The received-data statistics in §3.5 come from 300 captures of flight F11 (~1 % sample). F12 uses the same reference waveform and metadata parameters, but its captures were not statistically re-checked here.
- The +1.2 dB higher median power after the burst than before it, inside the same capture, was not investigated. Possible causes are receiver AGC/settling or a late echo. It does not change the conclusions above.
- The 128-sample zero guard limits clean single-repeat delay profiles to ≲ 2.29 µs of excess delay. Echoes longer than that will overlap the next ZC repeat. This is unlikely at 60 m altitude over the Lake Wheeler site, but it is a hard limit of the waveform.
