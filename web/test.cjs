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
