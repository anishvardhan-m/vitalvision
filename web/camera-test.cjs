const fs = require("fs"),
  vm = require("vm"),
  assert = require("assert");
for (let manualMode of [true, false]) {
  let faceCount = 1,
    t = 0,
    tick,
    stopped = false,
    els = {};
  const context = {
    clearRect() {},
    beginPath() {},
    lineTo() {},
    stroke() {},
    drawImage() {},
    getImageData() {
      return { data: env.synthetic(t).slice(1).concat(255) };
    },
  };
  function el() {
    return {
      setAttribute() {},
      style: { setProperty() {} },
      classList: { add() {}, remove() {}, toggle() {} },
      textContent: "CHROM",
      getContext: (k) => (k === "2d" ? context : !manualMode),
      play() {},
      videoWidth: 640,
      videoHeight: 480,
      getBoundingClientRect: () => ({
        left: 0,
        top: 0,
        width: 640,
        height: 480,
      }),
      requestVideoFrameCallback: (f) => (tick = f),
    };
  }
  let track = {
    stop() {
      stopped = true;
    },
  };
  const env = {
    console,
    document: {
      querySelector: (s) => (els[s] ??= el()),
      querySelectorAll: () => [],
      createElement: el,
    },
    window: { FaceMesh: true },
    performance: { now: () => t * 1000 },
    navigator: {
      mediaDevices: {
        getUserMedia: () => ({
          getVideoTracks: () => [track],
          getTracks: () => [track],
        }),
      },
    },
    clearInterval,
    setInterval: (fn) => {
      env.watchFn = fn;
    },
    FaceMesh: class {
      setOptions() {}
      onResults(f) {
        this.f = f;
      }
      close() {}
      send() {
        this.f({
          multiFaceLandmarks: Array(faceCount).fill({
            10: { x: 0.5, y: 0.2 },
            9: { x: 0.5, y: 0.35 },
            297: { x: 0.7 },
            67: { x: 0.3 },
          }),
        });
      }
    },
  };
  vm.createContext(env);
  for (let file of ["pulse", "app"])
    vm.runInContext(fs.readFileSync("dist/" + file + ".js", "utf8"), env);
  (async () => {
    await env.begin("Camera");
    if (manualMode) els.video.onclick({ clientX: 320, clientY: 110 });
    for (let i = 1; i < 405; i++) {
      t = i / 30;
      await tick();
    }
    assert.equal(els["#diagnose"].hidden, false);
    assert.match(els["#stats"].textContent, /30 fps/);
    assert.equal(els["#bpm"].textContent, 72);
    const before = vm.runInContext("rows.length", env);
    for (const textContent of ["Green", "POS", "CHROM"]) {
      env.select({ textContent });
      assert.equal(els["#bpm"].textContent, 72);
      assert.equal(vm.runInContext("rows.length", env), before);
    }
    if (manualMode) {
      env.window.onresize();
      assert.match(els["#notice"].textContent, /resized/);
    } else {
      faceCount = 2;
      t += 0.04;
      await tick();
      assert.match(els["#notice"].textContent, /only one face/);
      faceCount = 0;
      t += 0.04;
      await tick();
      assert.match(els["#notice"].textContent, /No face/);
    }
    assert.equal(els["#bpm"].textContent, "––");
    for (let i = 0; i < 405; i++) {
      t += 1 / 30;
      if (manualMode && i === 0)
        els.video.onclick({ clientX: 320, clientY: 110 });
      faceCount = 1;
      await tick();
    }
    assert.equal(els["#bpm"].textContent, 72);
    t += 2;
    env.watchFn();
    assert.equal(els["#bpm"].textContent, "––");
    t += 9;
    env.watchFn();
    assert(stopped);
    const media = env.navigator.mediaDevices;
    stopped = false;
    await env.begin("Camera");
    env.document.hidden = true;
    env.document.onvisibilitychange();
    assert(stopped);
    env.document.hidden = false;
    stopped = false;
    const original = media.getUserMedia;
    let permit;
    media.getUserMedia = () =>
      new Promise((resolve) => {
        permit = resolve;
      });
    const pending = env.begin("Camera");
    env.finish();
    permit(original());
    await pending;
    assert(stopped);
    assert.equal(els.video.srcObject, null);
    media.getUserMedia = () => Promise.reject({ name: "NotAllowedError" });
    await env.begin("Camera");
    assert.match(els["#notice"].textContent, /blocked/);
    console.log(manualMode ? "Manual" : "Auto", "mock passed");
  })();
}
