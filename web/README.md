# VitalVision browser monitor

From this directory run `bash setup.sh` to install the pinned MediaPipe Face Mesh runtime. Run `node test.cjs` to check all three methods. Serve dist over HTTPS or localhost with a static file preview. No backend required.

Start camera and allow video access. Stay still for at least 12 seconds. Without WebGL2, tap your forehead to select a fixed area. In manual mode, reposition after movement. Stop to make session CSVs available under Sessions until reload. Try demo generates a synthetic 72 BPM signal. No frames are uploaded.

This independent browser adaptation samples a rectangular forehead region, resamples to 30 Hz and computes sliding-window color projections and a Hann-windowed discrete frequency scan from 55 through 150 BPM. Its peak-to-background threshold is heuristic. Unlike the Python pipeline it does not use a Butterworth filter. Estimates may be wrong, especially under motion or changing lighting. No clinical validation. Python evaluation scores do not apply.

The face illustration projects the MediaPipe canonical face model (Google, Apache 2.0) into a stylized SVG. Runtime from @mediapipe/face_mesh under Apache 2.0.

## Verification and operating limits

Run `node test.cjs && node camera-test.cjs` with Node 20+. The first suite checks synthetic color traces, competing frequencies, timing, dropouts and invalid inputs. The second uses simulated frames and landmarks to exercise fixed and tracked sampling, stalled streams and cleanup. These tests do not establish human accuracy.

A full 12-second window must contain at least 120 samples. The strongest peak must dominate the remaining spectrum and agree with both overlapping seven-second segments. These are provisional quality filters. Periodic motion and lighting can still pass them. Manual selection cannot detect a missing face. The displayed eight-second waveform ends 0.8 seconds before the latest sample to avoid partial overlap at the edge of the filter.

Camera use requires HTTPS or localhost, user consent, and a browser that permits video. Automatic detection needs WebGL2. If unavailable, tap the forehead to select a fixed region. Moving or resizing requires repositioning. Hide the tab or press Stop to release the camera. Only ten sessions remain in memory. Each ends after ten minutes. Downloaded CSVs contain sensitive estimates and remain on the device.

Before broader release, test on Safari, Chrome and mobile hardware with a physical camera. Check camera rejection, delayed permission, unplugging, multiple faces, low light and moving subjects. Compare simultaneous readings with an independent reference across varied devices, skin tones and lighting. Report error and reading availability together. Do not extrapolate Python results to the web app.

## Displayed estimate

Green, CHROM and POS share a 12-second input. The main value requires an unambiguous pair within 5 BPM or the median of three within 5 BPM. Camera mode waits for three consecutive estimates with a spread of at most 6 BPM, then shows the median of up to five updates. Losing agreement clears the history. These overlapping windows are correlated, and shared interference can pass all checks. Waveform selection cannot change the displayed estimate or add CSV rows. The preloaded demo skips the initial stability delay.

### Longer acquisition

When fewer than two methods pass, the monitor retains up to 26 seconds of samples and retries over 24 seconds. It can report a lower-confidence single method only when that method is the sole accepted one in both windows and its full peak passes stricter dominance and two separate half-window checks. Conflicting pairs remain suppressed. CSV method values distinguish consensus, extended and single-method results. These thresholds are experimental. Repeating lighting artifacts can also produce strong peaks. The manual selection control supports a fixed forehead or upper cheek region until the camera is stopped.
