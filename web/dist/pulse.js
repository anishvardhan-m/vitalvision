function analyze(samples, method, seconds = 12) {
  if (
    !Array.isArray(samples) ||
    samples.length < 2 ||
    !["Green", "CHROM", "POS"].includes(method)
  )
    return null;
  if (
    samples.some(
      (row, i) =>
        row.length !== 4 ||
        !row.every(Number.isFinite) ||
        (i && row[0] <= samples[i - 1][0]),
    )
  )
    return null;
  const n = seconds * 30,
    start = samples.at(-1)[0] - (n - 1) / 30;
  if (samples[0][0] > start) return null;
  // Resampling cannot recover detail from a very slow or stalled camera.
  if (samples.filter((row) => row[0] >= start).length < seconds * 10)
    return null;
  let j = 1,
    rgb = [];
  for (let i = 0; i < n; i++) {
    let t = start + i / 30;
    while (j < samples.length - 1 && samples[j][0] < t) j++;
    let a = samples[j - 1],
      b = samples[j],
      gap = b[0] - a[0];
    if (gap > 0.35 || gap <= 0) return null;
    rgb.push([1, 2, 3].map((k) => a[k] + ((b[k] - a[k]) * (t - a[0])) / gap));
  }
  // Remove slow exposure drift and sensor noise before estimating projection weights.
  // Zero-phase forward/backward biquads with reflected boundaries.
  for (let k = 0; k < 3; k++) {
    const channel = rgb.map((row) => row[k]);
    const base = channel.reduce((a, b) => a + b, 0) / n;
    if (base < 10 || base > 249) return null;
    const filtered = bandpass(channel.map((x) => x - base));
    rgb.forEach((row, i) => (row[k] = base + filtered[i]));
  }
  let pulse = Array(n).fill(0),
    mean = (x) => x.reduce((a, b) => a + b, 0) / x.length;
  for (let i = 0; i <= n - 48; i += 1) {
    let rows = rgb.slice(i, i + 48),
      m = [0, 1, 2].map((k) => mean(rows.map((r) => r[k])));
    if (Math.min(...m) < 10 || Math.max(...m) > 249) return null;
    let x = [],
      y = [];
    for (let row of rows) {
      let [r, g, b] = row.map((v, k) => v / m[k] - 1);
      x.push(method === "Green" ? g : method === "POS" ? g - b : 3 * r - 2 * g);
      y.push(method === "POS" ? g + b - 2 * r : 1.5 * r + g - 1.5 * b);
    }
    let energy = (a) => a.reduce((s, v) => s + v * v, 0);
    let alpha =
      method === "Green"
        ? 0
        : (method === "POS" ? 1 : -1) * Math.sqrt(energy(x) / (energy(y) || 1));
    x.forEach((v, k) => (pulse[i + k] += (v + alpha * y[k]) / 48));
  }
  // Check temporal consistency as well as the full-window peak.
  const full = scan(pulse),
    first = scan(pulse.slice(0, seconds === 12 ? 210 : 360)),
    second = scan(pulse.slice(seconds === 12 ? -210 : -360));
  const steady =
    Math.abs(first.rate - second.rate) <= 9 &&
    Math.abs(first.rate - full.rate) <= 8 &&
    Math.abs(second.rate - full.rate) <= 8;
  const valid =
    steady &&
    full.peak > 0.0001 &&
    full.ratio >= 10 &&
    full.runnerUp < full.peak * 0.55;
  return {
    bpm: valid ? full.rate : null,
    ratio: full.ratio,
    pulse,
    repeated:
      valid &&
      full.ratio >= 20 &&
      [first, second].every(
        (part) =>
          part.peak > 0.0001 &&
          part.ratio >= 10 &&
          part.runnerUp < part.peak * 0.55 &&
          Math.abs(part.rate - full.rate) <= 3,
      ) &&
      Math.abs(first.rate - second.rate) <= 4,
  };
}
// Use a Hann window and a recurrence for each 1 BPM frequency bin.
function scan(signal) {
  const windowed = signal.map(
    (v, i) =>
      v * (0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (signal.length - 1))),
  );
  const bins = [];
  for (let bpm = 55; bpm <= 150; bpm++) {
    let coeff = 2 * Math.cos((Math.PI * bpm) / 900),
      p = 0,
      q = 0;
    for (const v of windowed) {
      let r = v + coeff * p - q;
      q = p;
      p = r;
    }
    bins.push(Math.max(0, p * p + q * q - coeff * p * q));
  }
  const peak = Math.max(...bins),
    idx = bins.indexOf(peak);
  const rest = bins.filter((_, i) => Math.abs(i - idx) > 7);
  return {
    rate: 55 + idx,
    peak,
    runnerUp: Math.max(...rest),
    ratio:
      peak / Math.max(1e-12, rest.reduce((a, b) => a + b, 0) / rest.length),
  };
}
function synthetic(t) {
  let p =
      Math.sin(t * 2 * Math.PI * 1.2) + 0.16 * Math.sin(t * 2 * Math.PI * 2.4),
    d = 0.002 * Math.cos(t * 2.7);
  return [
    t,
    170 * (1 + d + 0.003 * p),
    126 * (1 + d + 0.012 * p),
    106 * (1 + d + 0.002 * p),
  ];
}
if (typeof module !== "undefined") module.exports = { analyze, synthetic };

// Reject ambiguous splits, e.g. 70, 74, 78 has two equally plausible pairs.
function agree(values) {
  const v = values.filter(Number.isFinite).sort((a, b) => a - b);
  if (v.length < 2) return null;
  if (v.length === 3 && v[2] - v[0] <= 5) return v[1];
  const pairs = v
    .slice(1)
    .flatMap((x, i) => (x - v[i] <= 5 ? [Math.round((x + v[i]) / 2)] : []));
  return pairs.length === 1 ? pairs[0] : null;
}
function stableReading() {
  let recent = [];
  return (value) => {
    if (!Number.isFinite(value)) {
      recent = [];
      return null;
    }
    if (recent.some((x) => Math.abs(x - value) > 6)) recent = [];
    recent.push(value);
    if (recent.length > 5) recent.shift();
    if (recent.length < 3) return null;
    const sorted = [...recent].sort((a, b) => a - b);
    return Math.round(
      (sorted[Math.floor((sorted.length - 1) / 2)] +
        sorted[Math.floor(sorted.length / 2)]) /
        2,
    );
  };
}
if (typeof module !== "undefined")
  Object.assign(module.exports, { agree, stableReading });

// Extend only when the short window has insufficient evidence, never to break a disagreement.
function resolvePulse(samples, traces) {
  const methods = Object.keys(traces);
  const rates = methods.map((m) => traces[m]?.bpm);
  const accepted = rates.filter(Number.isFinite);
  const consensus = agree(rates);
  if (consensus) return { value: consensus, source: "consensus" };
  if (accepted.length > 1) return { reason: "split" };
  if (samples.at(-1)[0] - samples[0][0] < 24) return { reason: "collect" };
  const extended = methods.map((m) => analyze(samples, m, 24));
  const long = extended.map((r) => r?.bpm);
  const combined = agree(long);
  if (combined && (!accepted.length || Math.abs(combined - accepted[0]) <= 5))
    return { value: combined, source: "extended" };
  const index = rates.findIndex(Number.isFinite);
  if (
    index >= 0 &&
    long.filter(Number.isFinite).length === 1 &&
    extended[index]?.repeated &&
    Math.abs(long[index] - rates[index]) <= 3
  )
    return {
      value: long[index],
      source: "single-" + methods[index].toLowerCase(),
    };
  return { reason: long.filter(Number.isFinite).length > 1 ? "split" : "weak" };
}
if (typeof module !== "undefined") module.exports.resolvePulse = resolvePulse;

function bandpass(values) {
  const edge = 60;
  let data = [
    ...values.slice(1, edge + 1).reverse(),
    ...values,
    ...values.slice(-edge - 1, -1).reverse(),
  ];
  for (const [hz, sign] of [
    [0.68, -1],
    [3.2, 1],
  ]) {
    const w = (2 * Math.PI * hz) / 30,
      c = Math.cos(w),
      alpha = Math.sin(w) / Math.SQRT2;
    const b = (1 - sign * c) / (2 * (1 + alpha)),
      a1 = (-2 * c) / (1 + alpha),
      a2 = (1 - alpha) / (1 + alpha);
    for (let pass = 0; pass < 2; pass++) {
      let x1 = 0,
        x2 = 0,
        y1 = 0,
        y2 = 0;
      data = data
        .map((x) => {
          const y = b * (x + 2 * sign * x1 + x2) - a1 * y1 - a2 * y2;
          x2 = x1;
          x1 = x;
          y2 = y1;
          y1 = y;
          return y;
        })
        .reverse();
    }
  }
  return data.slice(edge, -edge);
}
// Track the surrounding contrast pattern without storing the camera frame.
function trackPatch(pixels, reference, dx = 0, dy = 0) {
  const center = (x, y) => 4 * ((36 + y) * 96 + 48 + x) + 1;
  function pattern(x, y) {
    const p = [];
    for (let j = -24; j <= 24; j += 4)
      for (let i = -32; i <= 32; i += 4) p.push(pixels[center(x + i, y + j)]);
    const avg = p.reduce((a, b) => a + b, 0) / p.length;
    return p.map((v) => v - avg);
  }
  if (!reference) {
    const p = pattern(0, 0);
    return { reference: p, x: 0, y: 0, score: 1 };
  }
  const power = reference.reduce((sum, x) => sum + x * x, 0);
  if (power < reference.length * 16) return { reference, x: 0, y: 0, score: 0 };
  let best = { reference, x: dx, y: dy, score: -1 };
  for (let y = Math.max(-10, dy - 3); y <= Math.min(10, dy + 3); y++)
    for (let x = Math.max(-14, dx - 3); x <= Math.min(14, dx + 3); x++) {
      let dot = 0,
        sq = 0,
        sum = 0,
        k = 0;
      for (let j = -24; j <= 24; j += 4)
        for (let i = -32; i <= 32; i += 4) {
          const v = pixels[center(x + i, y + j)];
          dot += v * reference[k++];
          sq += v * v;
          sum += v;
        }
      const score =
        dot / Math.sqrt(power * Math.max(1, sq - (sum * sum) / k)) -
        0.001 * ((x - dx) ** 2 + (y - dy) ** 2);
      if (score > best.score) best = { reference, x, y, score };
    }
  return best;
}
if (typeof module !== "undefined") module.exports.trackPatch = trackPatch;
