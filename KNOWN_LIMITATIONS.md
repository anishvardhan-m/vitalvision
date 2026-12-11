# Known Limitations

Limitations **found while building and testing this project**, not a generic
disclaimer list. Real-recording numbers come from webcam clips evaluated with
`scripts/phase5_evaluate.py`; each is tagged with the commit it was measured
on, because the pipeline changed between measurements. Synthetic numbers are
reproducible with `python scripts/band_sensitivity.py`.

---

## 1. The heart-rate search band is an assumption about the user, and the default excludes rates below 55 BPM

**Finding.** On the first three ground-truthed clips, with a 42–180 BPM search
band (commit `20e088f`), the green-channel estimate landed between 49.5 and
55.5 BPM every time, while the true rate was 76–80 BPM. Narrowing the band
to 55–150 (commit `061fd29`) brought the error on those same three clips
down sharply:

| method | MAE, 42–180 band | MAE, 55–150 band |
|---|---|---|
| green | 26.4 BPM | 6.6 BPM |
| CHROM | 22.5 BPM | 6.1 BPM |
| POS | 17.3 BPM | 6.5 BPM |

**Why.** The original explanation (a periodic camera auto-exposure artifact
near 50 BPM) did not hold up. A synthetic study with a weak pulse plus slow
random-walk drift reproduces the failure: after band-pass filtering, the
drift's 1/f spectrum is strongest just above the low cutoff, so when the
pulse is weak the FFT peak lands near the bottom of the band. Under heavy
drift, every wrong 42–180 estimate in simulation fell between 48 and 66 BPM,
several at 49.2–49.7, close to the real clips' 49.5 and 49.7. A large
exposure "warm-up" ramp at the start of each recording, visible in all four
plotted clips, turned out *not* to move the peak in simulation.

**The cost.** The narrow band cannot report a rate it does not search. From
`scripts/band_sensitivity.py` (green method, 30 synthetic clips per cell,
mean absolute error / share within 5 BPM):

| drift | true BPM | 42–180 band | 55–150 band |
|---|---|---|---|
| moderate (0.3) | 48 | 6.6 / 63% | **28.6 / 0%** |
| moderate (0.3) | 76 | 4.3 / 80% | 0.2 / 100% |
| moderate (0.3) | 110 | 3.7 / 93% | 0.2 / 100% |
| heavy (0.5) | 76 | 10.4 / 43% | 6.7 / 57% |
| heavy (0.5) | 110 | 28.6 / 43% | 20.7 / 53% |

**Practical consequence.** The default suits typical resting adults (roughly
60–100 BPM). For anyone whose resting rate may be under 55 (endurance
athletes, people on beta blockers), pass `--band 42 180` and expect more
drift sensitivity. Smoothness-priors detrending, harmonic-sum peak picking,
local-maximum picking and 1/f spectral whitening were each tried as a way to
avoid choosing a band. Each one helped at one end of the heart-rate range and
failed at the other, so none was shipped.

---

## 2. Ground truth is a manual pulse count, accurate to about ±4 BPM

**Finding.** Each clip's reference rate is the subject's radial pulse,
counted by hand for 15 s right after recording and multiplied by 4.

**Consequences.**
- A one-beat miscount is a 4 BPM error, and the reference only takes values
  in steps of 4. **Method errors under about 4 BPM cannot be told apart from
  reference error.**
- The count is taken *after* the clip, not during it, and is one number for
  the whole clip. Heart-rate changes within a clip are invisible to the
  evaluation.
- A finger pulse oximeter logged alongside the recording (the
  `timestamp_s,bpm` ground-truth format already supports a time series)
  would remove both problems.

---

## 3. One subject, one camera, one room, five clips

**Finding.** Every real number in this repository comes from one person, one
built-in laptop webcam, and indoor lighting, across five clips with ground
truth (76–88 BPM).

**What has not been tested.** Other skin tones (published rPPG work reports
lower signal quality on darker skin, because melanin absorbs more of the
light the method relies on), other cameras, low or changing light, motion,
talking, glasses, beards or fringes over the forehead ROI, and heart rates
outside 76–88 BPM. Treat all results as a single-subject feasibility check,
not an accuracy claim.

---

## 4. The best method changes from clip to clip

**Finding.** Per-clip errors after narrowing the band (commit `061fd29`):

| clip | true BPM | green | CHROM | POS |
|---|---|---|---|---|
| 1792725394 | 80 | +11.6 | +2.3 | +2.3 |
| 1792726016 | 78 | +1.4 | −15.0 | −6.2 |
| 1792726267 | 76 | −6.7 | −1.0 | −10.9 |
| 1792729205 | 84 | −22.6 | +17.4 | −11.9 |
| 1792729645 | 88 | −12.2 | +1.0 | −29.1 |
| **MAE** | | **10.9** | **7.3** | **12.1** |

Each method is the best on at least one clip and the worst on another. POS led
after four clips, and the fifth clip moved it to last. **Five clips are too
few to rank methods**, and the ranking should not be quoted as a general
result. The live demo defaults to POS because published benchmarks favour it,
not because of these numbers.

---

## 5. No exposure or white-balance lock

OpenCV's macOS (AVFoundation) backend gives no reliable control over the
camera's auto-exposure and auto-white-balance. Both keep adjusting during a
recording, which adds slow brightness changes and the start-up ramp seen in
every clip. CHROM and POS cancel brightness changes that affect all three
channels equally (`tests/test_methods.py` checks this). They do not cancel
white-balance shifts, which change the channels unequally.

---

## 6. The live SNR measures peak dominance, not correctness

The live overlay's SNR uses the pipeline's *own* estimate as the reference
frequency. A strong artifact peak, such as flicker or rhythmic motion, gets a
high SNR even though its BPM is wrong. Only the evaluation script's SNR,
measured at the ground-truth rate, is the standard metric from the
literature.

---

## 7. Live readings lag and have no motion rejection

Each live estimate covers the last 10 s and refreshes once per second, so a
real change in heart rate takes several seconds to show. Head motion or
facial expressions inside the window corrupt the estimate with no warning,
because nothing detects or discards motion-affected frames.

---

## 8. FFT zero-padding improves precision, not resolution

Zero-padding the FFT to 4096 points places a single dominant peak to about
0.4 BPM. It does not separate two peaks closer than the window allows (about
6 BPM for the 10 s live window), so a pulse sitting next to an artifact peak
can still merge with it.

---

## Summary

| # | Limitation | Key number |
|---|---|---|
| 1 | Default band cannot report rates under 55 BPM | 28.6 BPM MAE at a true 48 BPM (synthetic) |
| 2 | Manual-count ground truth | ±4 BPM resolution |
| 3 | Single subject and setup | 5 ground-truthed clips, 76–88 BPM |
| 4 | Method ranking unstable | each method is best on ≥1 clip and worst on another |
| 5 | No exposure or white-balance lock | start-up ramp in every recording |
| 6 | Live SNR is self-referenced | high SNR ≠ correct BPM |
| 7 | 10 s window, no motion rejection | several seconds of lag |
| 8 | Zero-padding ≠ resolution | ~6 BPM separation limit live |
