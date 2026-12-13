# VitalVision browser monitor

From this directory run `bash setup.sh` to install the pinned MediaPipe Face Mesh runtime. Run `node test.cjs` to check all three methods. Serve dist over HTTPS or localhost with a static file preview. No backend required.

Start camera and allow video access. Stay still for at least 12 seconds. Without WebGL2, tap your forehead to select a fixed area. In manual mode, reposition after movement. Stop to make session CSVs available under Sessions until reload. Try demo generates a synthetic 72 BPM signal. No frames are uploaded.

This independent browser adaptation samples a rectangular forehead region, resamples to 30 Hz and computes sliding-window color projections and a Hann-windowed discrete frequency scan from 55 through 150 BPM. Its peak-to-background threshold is heuristic. Unlike the Python pipeline it does not use a Butterworth filter. Estimates may be wrong, especially under motion or changing lighting. No clinical validation. Python evaluation scores do not apply.

The face illustration projects the MediaPipe canonical face model (Google, Apache 2.0) into a stylized SVG. Runtime from @mediapipe/face_mesh under Apache 2.0.
