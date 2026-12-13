const $ = (s) => document.querySelector(s),
  icons = {
    pulse: "M1 13h5l4-10 4 18 4-12 2 4h3",
    heart: "M12 21C-8 8 6 -2 12 6C18 -2 32 8 12 21Z",
    cam: "M3 6h12v12H3zM15 10l6-4v12l-6-4",
    play: "M7 4l12 8-12 8z",
    lock: "M5 10h14v11H5zM8 10V7a4 4 0 0 1 8 0v3",
    sun: "M17 12a5 5 0 1 1-10 0 5 5 0 1 1 10 0M12 1v2m0 18v2M1 12h2m18 0h2M4 4l2 2m12 12 2 2M4 20l2-2M18 6l2-2",
    clock: "M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M12 6v6l4 2",
    face: "M2 8V3h5m10 0h5v5M2 16v5h5m10 0h5v-5M8 9v1m8-1v1M8 15q4 4 8 0",
  };
document
  .querySelectorAll("i")
  .forEach(
    (i) =>
      (i.innerHTML =
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="' +
        icons[i.dataset.i] +
        '"/></svg>'),
  );
const video = $("video"),
  frame = document.createElement("canvas"),
  ctx = frame.getContext("2d", { willReadFrequently: true }),
  plot = $("canvas").getContext("2d"),
  start = $("#start"),
  demo = $("#demo"),
  dialog = $("dialog"),
  initial = start.innerHTML,
  trial = demo.innerHTML;
frame.width = 480;
frame.height = 360;
let watch,
  frameTime = 0,
  received = false,
  manual = false,
  region = null;
let method = "CHROM",
  mode = "",
  epoch = 0,
  stream,
  tracker,
  buffer = [],
  rows = [],
  historyLog = [],
  began,
  last = -1,
  previous,
  interval;
const now = () => performance.now() / 1000;
function draw(data = []) {
  plot.clearRect(0, 0, 960, 240);
  plot.strokeStyle = "#54f2c3";
  plot.shadowColor = "#54f2c399";
  plot.shadowBlur = 8;
  plot.lineWidth = 3;
  plot.beginPath();
  let p = data.slice(-264, -24),
    max = Math.max(0.00001, ...p.map(Math.abs));
  for (let i = 0; i < 240; i++)
    plot.lineTo((i * 960) / 239, 120 - ((p[i] || 0) * 99) / max);
  plot.stroke();
}
const smooth = stableReading();
let traces = null;
function reset(message) {
  $("#diagnose").hidden = true;
  $("#stats").textContent = "";
  smooth(null);
  traces = null;
  $("progress").max = 12;
  $("progress").value = 0;
  $("#bpm").textContent = "––";
  $("#quality").textContent = "No signal";
  $("#notice").textContent = message;
  draw();
}
function select(b) {
  document
    .querySelectorAll(".choices button")
    .forEach((c) => c.classList.toggle("on", c === b));
  document
    .querySelectorAll(".choices button")
    .forEach((c) => c.setAttribute("aria-pressed", String(c === b)));
  method = b.textContent;
  $("#description").textContent = {
    Green: "Tracks changes in the green channel.",
    CHROM: "Combines color channels to reduce lighting noise.",
    POS: "Separates pulse changes from skin brightness.",
  }[method];
  if (traces) draw(traces[method].pulse);
}
document
  .querySelectorAll(".choices button")
  .forEach((b) => (b.onclick = () => select(b)));
select($(".choices .on"));
draw();
function update() {
  const t = now() - began;
  $("time").textContent = [Math.floor(t / 60), Math.floor(t % 60)]
    .map((x) => String(x).padStart(2, "0"))
    .join(":");
  if (mode === "Demo") {
    if (t >= 600) return finish("Demo complete · See Sessions");
    if (!buffer.length) buffer.push(synthetic(t - 13));
    while (buffer.at(-1)[0] < t)
      buffer.push(synthetic(buffer.at(-1)[0] + 1 / 30));
  }
  if (!buffer.length) return;
  while (buffer.length && buffer[0][0] < t - 26) buffer.shift();
  if (!buffer.length || t - buffer.at(-1)[0] > 0.5) {
    buffer = [];
    reset("Tracking interrupted");
    return;
  }
  if (t - last < 0.45) return;
  last = t;
  const methods = ["Green", "CHROM", "POS"];
  traces = Object.fromEntries(methods.map((m) => [m, analyze(buffer, m)]));
  let result = traces[method];
  const elapsed = buffer.at(-1)[0] - buffer[0][0];
  if (!result) {
    reset(
      elapsed < 12
        ? "Collecting signal · " + Math.ceil(12 - elapsed) + "s remaining"
        : "Signal interrupted · Improve lighting or camera speed",
    );
    if (mode === "Camera" && elapsed > 1) {
      $("#diagnose").hidden = false;
      $("#stats").textContent =
        Math.round((buffer.length - 1) / elapsed) + " fps · Collecting";
    }
    $("progress").value = Math.min(12, elapsed);
    return;
  }
  const { value: candidate, source, reason } = resolvePulse(buffer, traces);
  const fps = Math.round((buffer.length - 1) / elapsed);
  const extended =
    reason === "collect" ||
    source === "extended" ||
    source?.startsWith("single");
  const single = source?.startsWith("single");

  const bpm = mode === "Demo" ? candidate : smooth(candidate);
  $("progress").max = extended ? 24 : 12;
  $("progress").value =
    reason === "collect" ? Math.min(elapsed, 24) : $("progress").max;
  draw(result.pulse);
  $("#bpm").textContent = bpm || "––";
  $("#quality").textContent =
    mode === "Demo"
      ? "Synthetic"
      : bpm
        ? single
          ? "Single method"
          : source === "extended"
            ? "24s agreement"
            : "Methods agree"
        : candidate
          ? "Confirming…"
          : reason === "collect"
            ? "Checking 24s"
            : reason === "split"
              ? "Conflicting peaks"
              : "Weak signal";
  $("#notice").textContent =
    mode === "Demo"
      ? "Synthetic demo · Camera off"
      : bpm
        ? single
          ? "Lower confidence · " + source.slice(7).toUpperCase() + " only"
          : manual
            ? "Fixed area · Tap to reposition"
            : "Tracking forehead"
        : candidate
          ? "Checking consecutive readings…"
          : reason === "collect"
            ? "Checking a longer sample · " + Math.ceil(24 - elapsed) + "s left"
            : reason === "split"
              ? "Methods disagree · Try steady daylight"
              : fps < 14
                ? "Low frame rate · Close other camera apps"
                : manual
                  ? "Weak signal · Tap a different forehead area"
                  : "Weak signal · Use Pick area to try your cheek";
  if (mode === "Camera") {
    $("#diagnose").hidden = false;
    $("#stats").textContent =
      fps +
      " fps · " +
      methods.filter((m) => traces[m].bpm).length +
      "/3 methods passed";
    if (!candidate && reason === "weak" && elapsed >= 24) {
      $("#notice").textContent = manual
        ? "Weak signal · Try the brighter cheek"
        : "Weak signal · Pick a brighter area";
    }
  }
  if (bpm)
    rows.push([
      t.toFixed(2),
      bpm,
      source,
      manual
        ? region?.ref
          ? "patch"
          : "fixed"
        : mode === "Camera"
          ? "face"
          : "simulated",
    ]);
}
function finish(message = "Center your face in the frame") {
  epoch++;
  clearInterval(interval);
  clearInterval(watch);
  received = false;
  ctx.clearRect(0, 0, frame.width, frame.height);
  sensor.clearRect(0, 0, crop.width, crop.height);
  manual = false;
  region = null;
  video.onclick = null;
  $("#area").hidden = true;
  $("#area").onclick = null;
  $(".stage").classList.remove("manual", "selected");
  stream?.getTracks().forEach((t) => t.stop());
  video.srcObject = null;
  stream = null;
  try {
    tracker?.close()?.catch(() => {});
  } catch {}
  tracker = null;
  if (rows.length) {
    historyLog.unshift({
      mode,
      rows,
      date: new Date().toLocaleTimeString(),
      duration: Math.floor(now() - began),
    });
    historyLog.length = Math.min(historyLog.length, 10);
  }
  sessionCount();
  rows = [];
  mode = "";
  buffer = [];
  previous = null;
  last = -1;
  $(".stage").classList.remove("live");
  $("#state").className = "";
  $("#state").textContent = "Camera off";
  $("time").textContent = "00:00";
  start.innerHTML = initial;
  demo.innerHTML = trial;
  reset(message);
}
function sample(points, t) {
  if (!points) {
    buffer = [];
    previous = null;
    reset("No face detected · Look at the camera");
    return;
  }
  let a = points[10],
    b = points[9],
    w = Math.abs(points[297].x - points[67].x) * 480 * 0.55,
    h = (b.y - a.y) * 360 * 0.5;
  let x = (a.x + b.x) * 240,
    y = (a.y + b.y) * 180;
  if (
    w < 14 ||
    h < 5 ||
    x < w / 2 ||
    x + w / 2 > 480 ||
    y < h / 2 ||
    y + h / 2 > 360
  ) {
    buffer = [];
    reset("Move closer and center your face");
    return;
  }
  if (previous && Math.hypot(x - previous.x, y - previous.y) > w * 0.2) {
    buffer = [];
    reset("Hold still to resume");
  }
  // Reduce one-pixel jumps at the sampling edges from landmark jitter.
  if (previous && buffer.length) {
    x = previous.x * 0.65 + x * 0.35;
    y = previous.y * 0.65 + y * 0.35;
    w = previous.w * 0.65 + w * 0.35;
    h = previous.h * 0.65 + h * 0.35;
  }
  previous = { x, y, w, h };
  takeSample(x, y, w, h, t);
}
// Keep color measurement independent of the smaller landmark preview.
const crop = document.createElement("canvas"),
  sensor = crop.getContext("2d", { willReadFrequently: true });
function follow(t) {
  const { x, y } = region;
  let dx = 0,
    dy = 0;
  if (x >= 48 && x <= 432 && y >= 36 && y <= 324) {
    const patch = ctx.getImageData(
      Math.round(x) - 48,
      Math.round(y) - 36,
      96,
      72,
    ).data;
    if (patch.length === 96 * 72 * 4) {
      const next = trackPatch(patch, region.ref, region.dx, region.dy);
      if (
        next.score < 0.65 ||
        Math.abs(next.x) >= 14 ||
        Math.abs(next.y) >= 10
      ) {
        region = null;
        buffer = [];
        $(".stage").classList.remove("selected");
        reset("Tracking lost · Tap your forehead again");
        return;
      }
      region.ref = next.reference;
      dx = region.dx = next.x;
      dy = region.dy = next.y;
      $(".stage").style.setProperty(
        "--x",
        region.left - dx * region.scaleX + "px",
      );
      $(".stage").style.setProperty(
        "--y",
        region.top + dy * region.scaleY + "px",
      );
      $("#state").textContent = "Area tracking";
    }
  }
  takeSample(x + dx, y + dy, 32, 12, t);
}
function takeSample(x, y, w, h, t) {
  const sx = video.videoWidth / 480,
    sy = video.videoHeight / 360;
  const width = Math.max(1, Math.round(w * sx)),
    height = Math.max(1, Math.round(h * sy));
  if (crop.width !== width) crop.width = width;
  if (crop.height !== height) crop.height = height;
  sensor.drawImage(
    video,
    Math.round((x - w / 2) * sx),
    Math.round((y - h / 2) * sy),
    width,
    height,
    0,
    0,
    width,
    height,
  );
  let pixels = sensor.getImageData(0, 0, width, height).data,
    r = 0,
    g = 0,
    blue = 0;
  for (let i = 0; i < pixels.length; i += 4) {
    r += pixels[i];
    g += pixels[i + 1];
    blue += pixels[i + 2];
  }
  let count = pixels.length / 4;
  if (g / count < 20 || r / count > 248) {
    buffer = [];
    reset("Adjust lighting");
    return;
  }
  if (buffer.length && t - buffer.at(-1)[0] > 0.35) {
    buffer = [];
    reset("Tracking interrupted");
  }
  if (buffer.length && t <= buffer.at(-1)[0]) return;
  buffer.push([t, r / count, g / count, blue / count]);
  update();
}
async function begin(kind) {
  finish();
  mode = kind;
  const id = epoch;
  began = now();
  $("#state").textContent = kind === "Demo" ? "Demo mode" : "Connecting…";
  $("#state").className = "active";
  if (kind === "Demo") {
    demo.textContent = "Stop demo";
    update();
    interval = setInterval(update, 100);
    return;
  }
  start.textContent = "Stop camera";
  reset("Allow camera access to begin");
  try {
    if (!navigator.mediaDevices?.getUserMedia)
      return finish("Camera needs HTTPS and a supported browser");
    let media = await navigator.mediaDevices.getUserMedia({
      video: {
        width: { ideal: 1280 },
        height: { ideal: 960 },
        aspectRatio: { ideal: 4 / 3 },
        frameRate: { ideal: 30 },
        facingMode: "user",
      },
      audio: false,
    });
    if (id !== epoch) {
      media.getTracks().forEach((t) => t.stop());
      return;
    }
    stream = media;
    video.srcObject = media;
    frameTime = now();
    watch = setInterval(() => {
      if (id !== epoch) return;
      let lag = now() - frameTime;
      if (now() - began >= 600)
        return finish("10-minute session complete · See Sessions");
      if (lag > (received ? 8 : 30))
        return finish("Camera timed out · Please retry");
      if (received && lag > 1) {
        buffer = [];
        previous = null;
        reset("Waiting for fresh frames");
      }
    }, 500);
    await video.play();
    if (id !== epoch) return;
    $(".stage").classList.add("live");
    reset("Loading face tracker…");
    let stamp, mesh;
    function fixed() {
      $("#area").hidden = true;
      manual = true;
      buffer = [];
      $(".stage").classList.add("manual");
      $("#state").textContent = "Manual area";
      reset("Tap your forehead or upper cheek");
      video.onclick = (e) => {
        let rect = video.getBoundingClientRect(),
          scale = Math.max(
            rect.width / video.videoWidth,
            rect.height / video.videoHeight,
          );
        let dx = e.clientX - rect.left,
          dy = e.clientY - rect.top;
        let x =
            480 * (0.5 - (dx - rect.width / 2) / (video.videoWidth * scale)),
          y =
            360 * (0.5 + (dy - rect.height / 2) / (video.videoHeight * scale));
        if (x < 16 || x > 464 || y < 6 || y > 354) return;
        region = {
          x,
          y,
          left: dx,
          top: dy,
          scaleX: (video.videoWidth * scale) / 480,
          scaleY: (video.videoHeight * scale) / 360,
        };
        buffer = [];
        last = -1;
        reset("Collecting signal");
        const stage = $(".stage");
        stage.classList.add("selected");
        stage.style.setProperty("--x", (dx / rect.width) * 100 + "%");
        stage.style.setProperty("--y", (dy / rect.height) * 100 + "%");
        stage.style.setProperty(
          "--w",
          (32 * video.videoWidth * scale) / 480 + "px",
        );
        stage.style.setProperty(
          "--h",
          (12 * video.videoHeight * scale) / 360 + "px",
        );
      };
    }
    $("#state").textContent = "Camera on";
    began = now();
    if (
      document.createElement("canvas").getContext("webgl2") &&
      window.FaceMesh
    ) {
      $("#area").hidden = false;
      $("#area").onclick = () => {
        if (id === epoch) fixed();
      };
      mesh = tracker = new FaceMesh({ locateFile: (f) => "mesh/" + f });
      mesh.setOptions({
        maxNumFaces: 2,
        refineLandmarks: false,
        minDetectionConfidence: 0.6,
        minTrackingConfidence: 0.6,
      });
      mesh.onResults((res) => {
        if (id !== epoch || manual || now() - began - stamp > 1) return;
        if (res.multiFaceLandmarks?.length > 1) {
          buffer = [];
          previous = null;
          reset("Keep only one face in the frame");
          return;
        }
        received = true;
        sample(res.multiFaceLandmarks?.[0], stamp);
      });
    } else fixed();
    media.getVideoTracks()[0].onended = () => {
      if (id === epoch) finish("Camera disconnected");
    };
    async function tick() {
      if (id !== epoch) return;
      try {
        if (media.getVideoTracks()[0].readyState === "ended")
          return finish("Camera disconnected");
        ctx.drawImage(video, 0, 0, 480, 360);
        frameTime = now();
        stamp = frameTime - began;
        if (manual || (stamp > 1 && buffer.length)) received = true;
        if (manual) {
          if (region) follow(stamp);
        } else {
          try {
            await mesh.send({ image: frame });
          } catch (e) {
            if (id === epoch) fixed();
          }
        }
        if (id === epoch)
          video.requestVideoFrameCallback
            ? video.requestVideoFrameCallback(tick)
            : requestAnimationFrame(tick);
      } catch (e) {
        console.error(e);
        if (id === epoch) finish("Tracker unavailable · Try the demo");
      }
    }
    tick();
  } catch (e) {
    if (id === epoch)
      finish(
        e.name === "NotReadableError"
          ? "Camera busy · Close other camera apps"
          : e.name === "NotAllowedError"
            ? "Camera blocked · Allow access in browser settings"
            : "Camera unavailable · Try the demo",
      );
  }
}
start.onclick = () => (mode === "Camera" ? finish() : begin("Camera"));
demo.onclick = () => (mode === "Demo" ? finish() : begin("Demo"));
window.onpagehide = () => finish();
document.onvisibilitychange = () => {
  if (document.hidden && mode) finish("Session stopped while tab was hidden");
};
function show(html) {
  $("article").innerHTML = html;
  $("article h2").id = "dialog-title";
  if (!dialog.open) dialog.showModal();
}
$("#monitor").onclick = () => window.scrollTo({ top: 0, behavior: "smooth" });
$("#about").onclick = $("#info").onclick = () =>
  show(
    "<h2>How VitalVision works</h2><p>MediaPipe Face Mesh locates your forehead. If automatic tracking is unavailable, tap your forehead or cheek. Area tracking follows small shifts in nearby contrast. Near the edge the selection stays fixed. Neither mode of manual selection verifies a face. VitalVision samples its color over 12 seconds and looks for a repeating pattern between 55 and 150 beats per minute.</p><p>Green uses one channel. CHROM combines normalized colors. POS projects changes away from brightness. The buttons change the waveform only. The first check requires two methods within 5 BPM. If fewer pass, a 24-second check can recover a shared peak. A lower-confidence single method must also have a strong matching peak in both 12-second halves and the current window. Ambiguous splits are withheld. Camera estimates need three consistent updates and use a rolling median of up to five. Agreement cannot rule out shared noise.</p><p>This browser adaptation uses a windowed frequency scan and a peak strength check. It has no clinical validation. Motion, skin visibility and lighting can give false readings. The demo uses a simulated 72 BPM signal.</p><p>Frames stay on your device. Save signal CSV downloads up to 26 seconds of time and average color values, which may contain pulse information. It contains no images or audio. Up to ten sessions are kept in memory until refresh. Sessions stop when the tab is hidden or after ten minutes. Stop a session to download it.</p>",
  );
function sessionCount() {
  $("#sessions").textContent =
    "Sessions" + (historyLog.length ? " (" + historyLog.length + ")" : "");
}
function download({ mode, rows, date }) {
  const a = document.createElement("a");
  a.download = "VitalVision-" + mode + "-" + date.replace(/\W/g, "") + ".csv";
  const csv =
    "timestamp_s,bpm,method,source,tracking\r\n" +
    rows
      .map(([t, b, m, tracking]) => [t, b, m, mode, tracking].join(","))
      .join("\r\n");
  const url = URL.createObjectURL(
    new Blob([csv], { type: "text/csv;charset=utf-8" }),
  );
  a.href = url;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 5000);
}
$("#diagnose").onclick = () => {
  if (mode !== "Camera" || !buffer.length) return;
  const start = buffer[0][0];
  const body = buffer
    .map(([t, r, g, b]) =>
      [(t - start).toFixed(5), r.toFixed(5), g.toFixed(5), b.toFixed(5)].join(
        ",",
      ),
    )
    .join("\r\n");
  const url = URL.createObjectURL(
    new Blob(["timestamp_s,mean_r,mean_g,mean_b\r\n" + body], {
      type: "text/csv",
    }),
  );
  const a = document.createElement("a");
  a.download = "VitalVision-signal.csv";
  a.href = url;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 5000);
};
function sessions() {
  show(
    "<h2>Sessions</h2><p>The last 10 sessions with estimates stay in this tab until refresh. Download a CSV to keep a copy.</p>" +
      (historyLog.length
        ? ""
        : "<p>Stop a camera reading or demo to see the results here.</p>"),
  );
  historyLog.forEach((session, index) => {
    const { mode, rows, date, duration } = session;
    const values = rows.map((r) => r[1]).sort((a, b) => a - b);
    const med = Math.round(
      (values[Math.floor(values.length / 2)] +
        values[Math.floor((values.length - 1) / 2)]) /
        2,
    );
    const card = document.createElement("section");
    card.className = "record";
    card.innerHTML =
      '<div class="row"><h2>' +
      mode +
      '</h2><small></small></div><div class="stats"><div>Median<b>' +
      med +
      " BPM</b></div><div>Range<b>" +
      values[0] +
      "–" +
      values.at(-1) +
      "</b></div><div>Duration<b>" +
      Math.floor(duration / 60) +
      ":" +
      String(duration % 60).padStart(2, "0") +
      '</b></div></div><div class="row"><button class="download">Download CSV ↓</button><button class="remove">Delete</button></div>';
    card.querySelector("small").textContent = date;
    card.querySelector(".download").onclick = () => download(session);
    const remove = card.querySelector(".remove");
    remove.onclick = () => {
      if (remove.textContent === "Delete") {
        remove.textContent = "Confirm delete";
        return;
      }
      historyLog.splice(index, 1);
      sessionCount();
      sessions();
      $("dialog form button").focus();
    };
    $("article").append(card);
  });
}
$("#sessions").onclick = sessions;
window.onresize = () => {
  if (manual && region) {
    region = null;
    buffer = [];
    $(".stage").classList.remove("selected");
    reset("View resized · Tap the sampling area again");
  }
};
