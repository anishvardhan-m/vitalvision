# VitalVision

[![CI](https://github.com/anishvardhan-m/vitalvision/actions/workflows/ci.yml/badge.svg)](https://github.com/anishvardhan-m/vitalvision/actions/workflows/ci.yml)

Contactless heart-rate measurement from an ordinary webcam, using remote
photoplethysmography (rPPG). Each heartbeat changes the colour of facial skin
by a fraction of a grey level. VitalVision tracks a forehead region with
MediaPipe, extracts that colour signal, and recovers the pulse with three
published rPPG methods (Green, CHROM and POS). It shows the heart rate live
and comes with an evaluation pipeline that scores every method against
measured ground truth.

**Status:** Feature-complete. Live demo, offline analysis, three rPPG methods,
batch evaluation and a synthetic sensitivity study, with 45 tests in CI on
Python 3.11 and 3.12. Accuracy has been measured on one subject only; see
[KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md) before reading anything into the
numbers.

## How it works

```mermaid
flowchart LR
    A[Webcam frame] --> B[MediaPipe Face Landmarker]
    B --> C[Forehead ROI]
    C --> D[Mean R, G, B per frame]
    D --> E[Resample to 30 Hz]
    E --> F[Green / CHROM / POS]
    F --> G[Detrend + band-pass]
    G --> H[Zero-padded FFT]
    H --> I[BPM + SNR]
```

1. **Face and ROI.** MediaPipe's 478-point face mesh places a forehead
   polygon on every frame. The forehead is flat, evenly lit and barely moves
   when you talk.
2. **Signal.** The mean R, G and B inside the ROI is one sample per frame.
   Frames arrive unevenly, so each trace is resampled to a uniform 30 Hz.
3. **rPPG method.** *Green* uses the green channel alone. *CHROM* and *POS*
   combine all three channels so that brightness changes cancel out and the
   blood-volume signal remains.
4. **Heart rate.** A detrend, a zero-phase Butterworth band-pass, and a
   zero-padded FFT. The tallest in-band peak is the BPM, and its dominance
   over the rest of the band is reported as an SNR in dB.

The equations, design decisions and evaluation protocol are in
[docs/METHODOLOGY.md](docs/METHODOLOGY.md).

## Key features

- **Real-time demo.** A live BPM overlay with signal quality, method
  switching on the fly (`g` / `c` / `p`), a BPM trend sparkline, and a saved
  session log.
- **Three rPPG methods behind one interface.** Every method takes
  `(rgb, fs_hz, low_bpm, high_bpm)` and returns a pulse signal.
- **Evaluation pipeline.** `phase5_evaluate.py --all` pairs every recording
  with its ground truth and reports MAE, RMSE, bias, share within 5 BPM and
  SNR per method, plus a mean-of-three ensemble.
- **Evidence-backed design choices.** The default search band came out of a
  real failure on recorded clips and is quantified by a reproducible synthetic
  study (`scripts/band_sensitivity.py`).
- **Robust to webcam timing.** Dropped and jittered frames are handled by
  resampling against `time.monotonic()` timestamps, and tests cover
  22–40 Hz jitter.

## Results

Five clips with a manually counted reference pulse (76–88 BPM), one subject,
one laptop webcam, measured on commit `061fd29`:

| method | MAE | best on | worst on |
|---|---|---|---|
| Green | 10.9 BPM | 1 clip | 2 clips |
| CHROM | 7.3 BPM | 2 clips (+1 tie) | 1 clip |
| POS | 12.1 BPM | 1 clip (+1 tie) | 2 clips |

The reference itself is only good to about ±4 BPM, and five clips are too
few to rank the methods: each one is best on some clip and worst on another.
The most useful finding was a failure. With the original 42–180 BPM search
band, the green-channel estimate read **49.5–55.5 BPM on every clip whose
true rate was 76–80**. The cause was slow drift dominating the bottom of
the band. Narrowing the band cut MAE on those clips from 17–26 BPM to
6–7 BPM, at the cost of not detecting rates below 55. The full analysis and
the cost of that fix are in
[KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md).

## Quick start

Requires **Python 3.11 or 3.12**, since MediaPipe 0.10.35 has no 3.13 wheels.
On macOS: `brew install python@3.12`.

```bash
git clone https://github.com/anishvardhan-m/vitalvision.git
cd vitalvision
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
scripts/download_model.sh        # fetches models/face_landmarker.task
python scripts/check_env.py      # versions + one test frame from the webcam
```

**Live demo:**

```bash
python scripts/phase6_demo.py    # g/c/p = method, d = landmarks, q = quit + save
```

**Record, then evaluate:**

```bash
python scripts/phase2_signal_extraction.py            # sit still ~30 s, q to save
ls data/raw/                                           # e.g. signal_1792726267.csv
# count your pulse for 15 s x 4 and save it under the same id:
printf "timestamp_s,bpm\n0,76\n" > data/raw/gt_1792726267.csv
python scripts/phase3_bpm_estimate.py data/raw/signal_1792726267.csv --plot
python scripts/phase5_evaluate.py --all                # every clip with a gt file
```

Every analysis script takes `--band LOW HIGH` (default `55 150`). Use
`--band 42 180` for anyone whose resting rate may be under 55 BPM.

## Scripts

| Script | What it does |
|---|---|
| `phase1_face_roi.py` | Live face landmarks and the forehead ROI (`s` saves a screenshot) |
| `phase2_signal_extraction.py` | Records ROI colour per frame to `data/raw/signal_<id>.csv` |
| `phase3_bpm_estimate.py` | Offline BPM and SNR for one recording, `--plot` for signal and spectrum |
| `phase4_realtime_pipeline.py` | Minimal live BPM overlay (POS, 10 s window, 1 s refresh) |
| `phase5_evaluate.py` | Compares methods on one clip, or on every clip with `--all` |
| `phase6_demo.py` | Full demo: method switching, SNR, sparkline, session log |
| `band_sensitivity.py` | Synthetic study of the search-band trade-off |

## Repository structure

```
vitalvision/
├── src/vitalvision/          # The library
│   ├── face.py               # MediaPipe landmarker, forehead ROI, ROI mean colour
│   ├── signal.py             # Resampling, filtering, FFT peak, SNR
│   ├── methods.py            # Green, CHROM, POS
│   ├── pipeline.py           # Rolling-buffer live estimation
│   ├── evaluate.py           # MAE, RMSE, bias, within-5
│   └── io.py                 # Signal, session and ground-truth CSVs
├── scripts/                  # Runnable phases, evaluation, sensitivity study
├── tests/                    # pytest suite (45 tests)
├── docs/METHODOLOGY.md       # Technical write-up
├── KNOWN_LIMITATIONS.md      # What the measurements do and don't support
├── data/raw/                 # Recordings (gitignored)
└── models/                   # face_landmarker.task (gitignored)
```

## Testing

```bash
pytest
```

45 tests. Every signal-processing test uses synthetic signals with a known
heart rate, and between them they cover recovery across 60–140 BPM, irregular
frame timing, the search-band trade-off, FFT precision, SNR behaviour,
cancellation of brightness flicker by CHROM and POS, ROI geometry, the
evaluation metrics, and both evaluation CLI modes end to end. CI runs lint,
format checks and the full suite with real MediaPipe and OpenCV on Python
3.11 and 3.12.

## References

- de Haan & Jeanne, *Robust pulse rate from chrominance-based rPPG*, IEEE TBME 2013.
- Wang, den Brinker, Stuijk & de Haan, *Algorithmic principles of remote PPG*, IEEE TBME 2017.
- Verkruysse, Svaasand & Nelson, *Remote plethysmographic imaging using ambient light*, Optics Express 2008.
