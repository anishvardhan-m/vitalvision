const { analyze, synthetic } = require("./dist/pulse.js"),
  assert = require("node:assert/strict");
for (const method of ["Green", "CHROM", "POS"]) {
  for (const rate of [58, 72, 90, 118, 145]) {
    let a = Array.from({ length: 360 }, (_, i) => {
      let t = i / 26 + 0.003 * Math.sin(i),
        row = synthetic((t * rate) / 72);
      row[0] = t;
      return row;
    });
    assert.equal(analyze(a, method).bpm, rate);
    assert.equal(analyze(a.slice(0, 120), method), null);
    a.splice(100, 20);
    assert.equal(analyze(a, method), null);
  }
  assert.equal(
    analyze(
      Array.from({ length: 400 }, (_, i) => [i / 30, 150, 120, 100]),
      method,
    ).bpm,
    null,
  );
}
console.log("48 assertions passed");
for (const method of ["Green", "CHROM", "POS"]) {
  const signal = (fn, fs = 30) =>
    Array.from({ length: fs * 14 }, (_, i) => {
      const t = i / fs,
        v = fn(t);
      return [t, 170 + v, 126 + v * 2, 106 + v * 0.4];
    });
  const sin = (t, rate) => Math.sin((t * Math.PI * rate) / 30);
  const clean = signal((t) => sin(t, 76));
  assert.equal(analyze(clean, method).bpm, 76);
  assert.equal(
    analyze(
      signal((t) => sin(t, 76) + sin(t, 113)),
      method,
    ).bpm,
    null,
  );
  assert.equal(
    analyze(
      signal((t) => sin(t, t < 8 ? 76 : 130)),
      method,
    ).bpm,
    null,
  );
  assert.equal(
    analyze(
      signal((t) => sin(t, 76), 6),
      method,
    ),
    null,
  );
  assert.equal(analyze([], method), null);
  assert.equal(analyze([...clean, clean.at(-1)], method), null);
  clean[30][1] = NaN;
  assert.equal(analyze(clean, method), null);
}
console.log("21 additional robustness checks passed");
const { agree, stableReading } = require("./dist/pulse.js");
for (const [inputs, expected] of [
  [[72, 73, 115], 73],
  [[115, 73, 72], 73],
  [[null, 71, 73], 72],
  [[72, 90, 130], null],
  [[70, 74, 78], null],
  [[72, null, null], null],
  [[72, 70, 74], 72],
])
  assert.equal(agree(inputs), expected);
const smooth = stableReading();
assert.deepEqual([72, 73, 72, 74, 73, 110, 111, 112, null, 72].map(smooth), [
  null,
  null,
  72,
  73,
  73,
  null,
  null,
  111,
  null,
  null,
]);
console.log("Consensus and stability checks passed");
const { resolvePulse } = require("./dist/pulse.js");
function readWindow(a) {
  const traces = Object.fromEntries(
    ["Green", "CHROM", "POS"].map((m) => [m, analyze(a, m)]),
  );
  return resolvePulse(a, traces);
}
const weak = Array.from({ length: 5401 }, (_, i) => {
  const t = i / 30,
    d = 0.001 * Math.sin(t * Math.PI * 2.6);
  return [t, 160 * (1 + d), 120 * (1 + d), 95];
});
assert.equal(readWindow(weak.slice(0, 600)).reason, "collect");
for (let i = 720; i <= 5400; i += 150) {
  const r = readWindow(weak.slice(i - 720, i + 1));
  assert.equal(r.value, 78);
  assert.equal(r.source, "single-green");
}
let seed = 1;
const noise = () => (seed = (seed * 16807) % 2147483647) / 2147483647 - 0.5;
for (let i = 0; i < 12; i++) {
  let n = weak
    .slice(0, 750)
    .map(([t]) => [t, 170 + noise(), 130 + noise(), 95 + noise()]);
  assert.equal(readWindow(n).value, undefined);
}
assert.equal(
  resolvePulse(weak, {
    Green: { bpm: 78 },
    POS: { bpm: 112 },
    CHROM: { bpm: null },
  }).reason,
  "split",
);
console.log("Extended-window regression passed");
const { trackPatch } = require("./dist/pulse.js");
function patch(dx, dy, light) {
  const data = new Uint8Array(96 * 72 * 4);
  for (let y = 0; y < 72; y++)
    for (let x = 0; x < 96; x++)
      data[4 * (y * 96 + x) + 1] =
        light + (((x - dx) ** 2 + (y - dy) * 19 + (x - dx) * (y - dy)) % 89);
  return data;
}
const ref = trackPatch(patch(0, 0, 80)).reference;
const shifted = trackPatch(patch(2, -1, 100), ref);
assert.deepEqual([shifted.x, shifted.y], [2, -1]);
assert.ok(shifted.score > 0.9);
assert.ok(trackPatch(new Uint8Array(96 * 72 * 4), ref).score < 0.65);
console.log("Tracking checks passed");
