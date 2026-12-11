# Methodology

How VitalVision turns webcam video into a heart rate, stage by stage, and how
it is evaluated. Code references are to `src/vitalvision/`.

## Background

Each heartbeat pushes blood into the skin's capillaries, and the extra
haemoglobin absorbs slightly more light. A camera sees this as a periodic
colour change in skin pixels: a fraction of one grey level, strongest in
green, where haemoglobin absorption is high and light reaches capillary
depth. Remote photoplethysmography (rPPG) recovers that change and reads its
frequency as the heart rate.

```mermaid
flowchart LR
    A[Webcam frame] --> B[MediaPipe Face Landmarker<br/>478 landmarks]
    B --> C[Forehead ROI polygon]
    C --> D[Mean R, G, B<br/>per frame]
    D --> E[Resample to 30 Hz]
    E --> F[rPPG method<br/>Green / CHROM / POS]
    F --> G[Detrend + band-pass]
    G --> H[Zero-padded FFT]
    H --> I[BPM + SNR]
```

## 1. Face and region of interest — `face.py`

- **Detector.** MediaPipe Face Landmarker in video mode, CPU delegate, one
  face. (The GPU/Metal delegate crashes on Apple Silicon with the pinned
  MediaPipe 0.10.35.)
- **ROI.** A forehead band built from two rows of five landmarks: one near
  the hairline (67, 109, 10, 338, 297) and one along the top of the eyebrows
  (66, 107, 9, 336, 296). The ROI's edges sit 25% and 75% of the way between
  those rows, which keeps it clear of hair and eyebrow motion. The forehead is
  used because it is flat, evenly lit, rarely covered by facial hair, and
  barely moves with speech.
- **Measurement.** Each frame produces one sample: the mean R, G and B over
  the ROI's pixels (`roi_mean_rgb`). Averaging thousands of pixels is what
  lifts a sub-grey-level signal above sensor noise.
- **Timing.** Timestamps come from `time.monotonic()`, which never jumps
  backwards, unlike wall-clock time.

## 2. Resampling — `signal.resample_uniform`

Webcams do not deliver frames at a steady rate. Frames are dropped, and
processing time varies. The FFT assumes even spacing, so each trace is
linearly interpolated onto a uniform 30 Hz grid before any analysis.
`tests/test_pipeline.py` checks recovery from jittered 22–40 Hz frame timing.

## 3. rPPG methods — `methods.py`

All three take an `(N, 3)` RGB trace and return a band-passed pulse signal.

**Green** (baseline). The green channel alone, detrended and band-passed. It
is the simplest option, and any change in brightness corrupts it directly.

**CHROM** (de Haan & Jeanne, 2013). Each channel is divided by its mean,
which removes brightness. Two chrominance signals are then built:

$$X = 3R - 2G, \qquad Y = 1.5R + G - 1.5B$$

and combined as $S = X - \alpha Y$ with $\alpha = \sigma_X / \sigma_Y$, chosen
so that the brightness-related parts of $X$ and $Y$ cancel. The weights come
from a standardised skin-tone model.

**POS** (Wang et al., 2017, "Plane-Orthogonal-to-Skin"). For every 1.6 s
sliding window: normalise each channel by its window mean, project onto the
plane orthogonal to the skin-tone direction,

$$\begin{bmatrix} S_1 \\ S_2 \end{bmatrix} =
\begin{bmatrix} 0 & 1 & -1 \\ -2 & 1 & 1 \end{bmatrix}
\begin{bmatrix} R_n \\ G_n \\ B_n \end{bmatrix}, \qquad
h = S_1 + \frac{\sigma_{S_1}}{\sigma_{S_2}} S_2$$

then subtract the window's mean and overlap-add $h$ into the output. Because
the projection is re-fitted on every short window, POS follows lighting that
changes during a recording, where CHROM fits one projection to the whole clip.

`tests/test_methods.py` checks the property that matters most: a brightness
flicker that scales all channels equally pulls the green method onto the
flicker's frequency, while CHROM and POS ignore it and find the pulse.

## 4. Filtering — `signal.detrend`, `signal.bandpass_filter`

- **Linear detrend** removes slow drift in the whole clip's baseline.
- **Band-pass**: a 3rd-order Butterworth filter run forwards and backwards
  (`filtfilt`), which gives zero phase distortion and an effective 6th-order
  roll-off. The default band is **55–150 BPM**. See
  [KNOWN_LIMITATIONS.md §1](../KNOWN_LIMITATIONS.md) for why that is a
  deliberate trade-off rather than a physiological constant. Every script and
  function accepts a custom band.

## 5. Heart rate and signal quality — `signal.bpm_from_pulse`, `signal.snr_db`

- **Spectrum.** Hann window, then an FFT zero-padded to at least 4096 points.
  Without padding, a 10 s window at 30 Hz has 0.1 Hz (6 BPM) bins, and live
  readings would move in 6 BPM steps. Padding interpolates between bins, which
  places a single peak to about 0.4 BPM.
- **BPM.** The frequency of the largest power value inside the search band.
- **SNR** (de Haan & Jeanne, 2013). Power within ±6 BPM of the heart rate and
  of its second harmonic, divided by all other in-band power, in dB.
  Evaluation measures it at the **ground-truth** rate, which is the standard
  metric. The live overlay measures it at the **estimated** rate, which shows
  how dominant the chosen peak is but not whether it is right.

## 6. Live pipeline — `pipeline.py`

Each frame's ROI colour is appended to a rolling buffer holding the last
10 s. Once per second, the buffer is resampled, run through the selected
method and peak-picked. Estimates wait until half a window (5 s) has
arrived. `estimate_bpm_from_buffer` returns an `Estimate(bpm, snr_db)`.

## 7. Evaluation protocol — `evaluate.py`, `scripts/phase5_evaluate.py`

1. Record a clip with `scripts/phase2_signal_extraction.py`: sit still under
   steady light for 25–40 s, then press `q`. This writes
   `data/raw/signal_<id>.csv`.
2. Measure the reference rate straight away: count the radial pulse for
   15 s and multiply by 4. Better still, log a pulse oximeter during the
   recording.
3. Save it as `data/raw/gt_<id>.csv` (`timestamp_s,bpm`).
4. Run `python scripts/phase5_evaluate.py --all`.

The report is per-method **MAE**, **RMSE**, **bias** (signed mean error),
**share within 5 BPM**, and mean **SNR** at the true rate. It also scores a
mean-of-three ensemble. Per-clip and summary CSVs go to `results/`.

## 8. Synthetic sensitivity study — `scripts/band_sensitivity.py`

Synthetic 40 s clips combine a weak pulse (0.25 grey levels, with a second
harmonic), random-walk drift at three strengths and white noise. They are
run through the shipped `green` method at two search bands, covering true
rates from 48 to 110 BPM. The drift is placed on the green channel only. That
is a worst case, because CHROM and POS would cancel brightness drift shared by
all three channels.

## References

- W. Verkruysse, L. O. Svaasand, J. S. Nelson. *Remote plethysmographic
  imaging using ambient light.* Optics Express, 2008.
- M.-Z. Poh, D. J. McDuff, R. W. Picard. *Non-contact, automated cardiac
  pulse measurements using video imaging and blind source separation.*
  Optics Express, 2010.
- G. de Haan, V. Jeanne. *Robust pulse rate from chrominance-based rPPG.*
  IEEE Transactions on Biomedical Engineering, 2013.
- W. Wang, A. C. den Brinker, S. Stuijk, G. de Haan. *Algorithmic principles
  of remote PPG.* IEEE Transactions on Biomedical Engineering, 2017.
