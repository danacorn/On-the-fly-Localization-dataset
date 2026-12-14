(() => {
  "use strict";

  const chart = window.LabCharts;
  const $ = id => document.getElementById(id);
  const floor = $("floor");
  const playback = $("audio");
  const axisNames = ["x", "y", "z"];
  const number = id => $(id).valueAsNumber;
  const round = n => Math.round(n * 10000) / 10000;
  const clamp = (n, lo, hi) => Math.min(hi, Math.max(lo, n));
  const picks = {
    "early-order": "early_order", "late-paths": "late_paths", "direct-jitter": "direct_jitter_fraction",
    "early-jitter": "early_jitter_fraction", "common-jitter": "common_jitter_samples",
    "wall-jitter": "wall_jitter_samples", "early-negative": "hybrid_early_negative_probability",
  };
  const configInputs = ["t60", "fixed-seconds", "seed", "roll", "pitch", "yaw", "yaw-rate",
    "duration", "knot-rate", "source-speed", "array-speed", "path-seed", "walls", "band-low", "band-high",
    "window", "late-stride", "preset", "array-type", "reference", "comparison"];
  const state = {
    room: [8, 6, 3], base: {source: [5.8, 4.3, 1.6], array: [3.6, 2.7, 1.35]},
    paths: {source: [], array: []}, mics: [], rir: {}, presets: null, fp16: false,
    time: 0, edit: "place", clip: "demo", result: null, audition: null,
  };
  let layout, drag, timer, previewTask, actionBusy = false, pending = false;
  let audioUrls = {};
  let playbackTick;
  let lastSpeechInspect = -1;
  let scope = 0;

  function signAngle(angle) {
    return `${angle > 0 ? "+" : ""}${(Math.round(angle * 10) / 10).toFixed(1)}°`;
  }
  const angles = pair => pair ? pair.map(signAngle).join(" / ") : "—";
  const micLabel = n => `M${String(n + 1).padStart(2, "0")}`;
  const delta = (a, b) => Math.hypot(...a.map((x, i) => x - b[i]));
  const selectedReference = () => Number($("reference").value);
  const setStatus = (id, text, error = false) => {
    const el = $(id);
    el.textContent = text;
    el.classList.toggle("error", error);
    el.hidden = !text;
  };

  async function request(path, data, binary = false) {
    const response = await fetch(path, data == null ? {} : {
      method: "POST", headers: {"Content-Type": binary ? "application/octet-stream" : "application/json"},
      body: binary ? data : JSON.stringify(data),
    });
    const body = await response.json();
    if (!response.ok) {
      const error = new Error(body.error || "The renderer could not complete the request.");
      error.status = response.status;
      throw error;
    }
    return body;
  }

  function actorAt(actor, time) {
    const track = state.paths[actor];
    if (!track.length) return state.base[actor];
    let distance = time * Math.max(0, number(`${actor}-speed`) || 0);
    for (let i = 1; i < track.length; i++) {
      const left = track[i - 1], right = track[i];
      const segment = delta(left, right);
      if (segment > 0 && distance < segment) {
        return left.map((x, j) => x + (right[j] - x) * distance / segment);
      }
      distance -= segment;
    }
    return track.at(-1);
  }

  function pose(t) {
    return {
      source: actorAt("source", t).map(round),
      center: actorAt("array", t).map(round),
      rpy: [number("roll"), number("pitch"), round(number("yaw") + number("yaw-rate") * t)],
    };
  }

  function margin(actor, axis) {
    const radius = Math.max(0, ...state.mics.map(mic => Math.hypot(...mic)));
    return Math.min(state.room[axis] * 0.49, actor === "source" ? 0.055 : radius + 0.055);
  }
  function bounded(point, actor) {
    return point.map((x, i) => {
      const pad = margin(actor, i);
      return round(clamp(x, pad, state.room[i] - pad));
    });
  }
  function validPoints(points, min = 0, max = 180) {
    if (!Array.isArray(points) || points.length < min || points.length > max ||
      !points.every(p => Array.isArray(p) && p.length === 3 && p.every(Number.isFinite))) {
      throw new Error(`Use ${min}–${max} finite [x, y, z] points.`);
    }
  }

  function showPaths() {
    const unpack = track => `[${track.map(p => JSON.stringify(p)).join(", ")}]`;
    $("paths-json").value = `{\n  "source": ${unpack(state.paths.source)},\n  "array": ${unpack(state.paths.array)}\n}`;
  }

  function showPose() {
    if (!state.presets) return;
    const p = pose(state.time);
    layout = chart.floor(floor, {room: state.room, mics: state.mics, paths: state.paths, pose: p,
      reference: selectedReference()});
    $("pose-time").value = `${state.time.toFixed(2)} s`;
    for (const [actor, points] of [["source", p.source], ["array", p.center]]) {
      axisNames.forEach((axis, i) => {
        const field = $(`${actor}-${axis}`);
        if (document.activeElement !== field) field.value = points[i].toFixed(2);
      });
    }
  }

  function drawPlots() {
    chart.rir($("rir-plot"), state.result, $("rir-view").value);
    chart.srp($("srp-plot"), state.result);
    chart.gcc($("gcc-plot"), state.result);
  }

  function showResults(result, request) {
    state.result = result;
    const {rir, truth, baseline, half} = result;
    const ref = request.reference, other = request.comparison;
    $("rir-facts").textContent = [
      micLabel(ref), `${rir.length_ms.toFixed(1)} ms`,
      result.early_images == null ? null : `${result.early_images} early image candidates`,
      result.late_paths == null ? null : `${result.late_paths} late paths`,
      rir.t20 == null ? null : `T20 estimate ${rir.t20.toFixed(2)} s`,
    ].filter(Boolean).join(" · ");
    $("live-direction").textContent = $("truth-value").textContent = angles(truth);
    $("live-arrival").textContent = $("arrival-value").textContent = `${result.tof_ms.toFixed(3)} ms`;
    $("error-value").textContent = baseline ? `${result.srp_error.toFixed(1)}°` +
      (half ? ` / FP16 ${result.srp_error_half.toFixed(1)}°` : "") : "—";
    $("gcc-value").textContent = angles(baseline?.gcc);
    $("shift-value").textContent = half ? `${result.srp_shift.toFixed(1)}°` : "—";
    $("fp16-legend").hidden = !half;
    $("srp-estimate").textContent = baseline
      ? `Peak ${angles(baseline.srp)}${half ? " · FP16 " + angles(half.srp) : ""}`
      : "No usable energy in this analysis window";
    $("gcc-estimate").textContent = baseline ? [
      `${micLabel(ref)} − ${micLabel(other)}`, `Peak ${baseline.peak_ms.toFixed(3)} ms`,
      baseline.rank < 3 ? "3D GCC direction needs a noncoplanar array" : null,
    ].filter(Boolean).join(" · ") : "Pair lag and array direction estimate";
    drawPlots();
    const kind = request.render_id ? "Speech" : "Impulse";
    setStatus("preview-state", `${kind} · pose ${request.time.toFixed(2)} s · ${result.latency_ms} ms backend`);
  }

  function spec() {
    return {
      room: state.room, mics: state.mics, rir: state.rir, walls: $("walls").value.split(",").map(x => Number(x.trim())),
      seed: number("seed"), pose: pose(state.time), time: state.time, reference: selectedReference(),
      comparison: Number($("comparison").value), band: [number("band-low"), number("band-high")],
      fixed_seconds: number("fixed-seconds"), t60: number("t60"),
    };
  }

  function queuePreview() {
    pending = true;
    if (timer == null && !previewTask && !actionBusy && state.presets) timer = setTimeout(sendPreview, 95);
  }

  function sendPreview() {
    timer = null;
    if (actionBusy || !pending) return;
    pending = false;
    const stamp = scope;
    const params = spec();
    if ($("diagnostic-mode").value === "speech" && state.audition) params.render_id = state.audition.id;
    setStatus("preview-state", "Updating response…");
    previewTask = request("/api/lab/preview", params).then(result => {
      if (stamp === scope) showResults(result, params);
    }).catch(error => {
      if (error.status === 409) pending = true;
      else if (stamp === scope) {
        state.result = null;
        drawPlots();
        setStatus("preview-state", error.message, true);
      }
    }).finally(() => {
      previewTask = null;
      if (pending) queuePreview();
    });
  }

  function resetAudio() {
    if (!state.audition) return;
    playback.pause();
    playback.removeAttribute("src");
    playback.load();
    for (const url of Object.values(audioUrls)) URL.revokeObjectURL(url);
    audioUrls = {};
    state.audition = null;
    $("diagnostic-mode").options[1].disabled = true;
    $("diagnostic-mode").value = "impulse";
    $("listen-audio").hidden = true;
    $("comparison-stats").textContent = "";
  }

  function updateGeometry(continuous = false) {
    if (!continuous) scope++;
    resetAudio();
    showPose();
    queuePreview();
  }

  function movePlaced(actor, point) {
    const p = actorAt(actor, state.time);
    const points = state.paths[actor];
    if (!points.length) {
      state.base[actor] = bounded(point, actor);
    } else {
      const shift = point.map((value, i) => {
        const axis = points.map(row => row[i]);
        const pad = margin(actor, i);
        return clamp(value - p[i], pad - Math.min(...axis), state.room[i] - pad - Math.max(...axis));
      });
      state.paths[actor] = points.map(row => row.map((x, i) => round(x + shift[i])));
    }
  }

  let plotResize;
  function bindRoom() {
    floor.addEventListener("pointerdown", event => {
      if (!layout || actionBusy || event.button !== 0) return;
      const local = [event.offsetX, event.offsetY];
      const actor = state.edit !== "place" ? state.edit :
        Math.hypot(local[0] - layout.array[0], local[1] - layout.array[1]) < 23 ? "array" : "source";
      drag = {actor, drawing: state.edit !== "place"};
      scope++;
      floor.setPointerCapture(event.pointerId);
      pointEvent(event, true);
    });
    floor.addEventListener("pointermove", event => { if (drag) pointEvent(event, false); });
    for (const type of ["pointerup", "pointercancel", "lostpointercapture"]) {
      floor.addEventListener(type, () => {
        if (!drag) return;
        drag = null;
        showPaths();
        queuePreview();
      });
    }
    plotResize = new ResizeObserver(() => { showPose(); drawPlots(); });
    for (const id of ["floor", "rir-plot", "srp-plot", "gcc-plot"]) plotResize.observe($(id));
  }

  function pointEvent(event, initial) {
    const rect = floor.getBoundingClientRect();
    const {actor, drawing} = drag;
    const point = bounded(layout.point(event.clientX - rect.left, event.clientY - rect.top,
      actorAt(actor, state.time)[2]), actor);
    if (drawing) {
      const track = state.paths[actor];
      if (track.length >= 180 || (track.length && !initial && delta(point, track.at(-1)) < 0.14)) return;
      if (!track.length || delta(point, track.at(-1)) >= 0.025) track.push(point);
    } else {
      movePlaced(actor, point);
    }
    updateGeometry(true);
  }

  function selectEdit(mode) {
    state.edit = mode;
    for (const button of document.querySelectorAll("[data-edit]")) {
      button.setAttribute("aria-pressed", String(button.dataset.edit === mode));
    }
    $("placement-hint").textContent = mode === "place"
      ? "Drag the source or array. Click the floor to place the source."
      : `Sketch a ${mode === "array" ? "receiver" : "source"} path or click to add waypoints. Scrub pose time to inspect it.`;
  }

  function setMics(mics, wantedRef = 0, wantedOther = null) {
    validPoints(mics, 2, 24);
    if (new Set(mics.map(mic => JSON.stringify(mic))).size !== mics.length) {
      throw new Error("Microphones must have distinct coordinates.");
    }
    state.mics = mics;
    const ref = clamp(wantedRef, 0, mics.length - 1);
    const farthest = mics.reduce((best, current, i) =>
      delta(mics[ref], current) > delta(mics[ref], mics[best]) ? i : best, 0);
    const other = wantedOther == null || wantedOther === ref || wantedOther >= mics.length ? farthest : wantedOther;
    for (const [id, index] of [["reference", ref], ["comparison", other]]) {
      const select = $(id);
      select.replaceChildren(...mics.map((_, i) => new Option(micLabel(i), String(i))));
      select.value = index;
    }
    updatePairChoices();
    $("mic-json").value = JSON.stringify(mics.map(mic => mic.map(round)));
  }

  function updatePairChoices() {
    const ref = selectedReference();
    const select = $("comparison");
    if (Number(select.value) === ref) {
      let best = state.mics.findIndex((_, i) => i !== ref);
      for (const [i, mic] of state.mics.entries()) {
        if (delta(state.mics[ref], mic) > delta(state.mics[ref], state.mics[best])) best = i;
      }
      select.value = best;
    }
    for (const item of select.options) item.disabled = Number(item.value) === ref;
  }

  function updateRoom() {
    const size = axisNames.map(axis => number(`room-${axis}`));
    if (!size.every(x => x >= 0.7 && x <= 40)) {
      setStatus("action-status", "Set each room dimension to 0.7–40 m.", true);
      return;
    }
    state.room = size;
    for (const who of ["source", "array"]) {
      state.base[who] = bounded(state.base[who], who);
      state.paths[who] = state.paths[who].map(p => bounded(p, who));
    }
    showPaths();
    updateGeometry();
  }

  function applyRir(value) {
    if (value == null || typeof value !== "object" || Array.isArray(value)) throw new Error("Use a RIRConfig JSON object.");
    state.rir = value;
    for (const [id, key] of Object.entries(picks)) {
      if (key in value) $(id).value = value[key];
    }
    const hybrid = state.rir.backend === "hybrid";
    $("early-order").disabled = !hybrid || state.rir.hybrid_early_coverage === "to_handoff";
    $("early-negative").disabled = !hybrid;
    $("late-paths").disabled = !hybrid || state.rir.late_policy !== "native";
    $("rir-json").value = JSON.stringify(value, null, 2);
  }
  function setPreset(name) {
    applyRir({...state.presets[name].rir});
  }

  function setTime(time, seek = false) {
    state.time = clamp(time, 0, number("duration"));
    if (state.audition && !state.audition.moving && state.time !== state.audition.poseTime) {
      scope++;
      resetAudio();
    }
    $("playhead").value = state.time;
    if (seek && state.audition?.moving) {
      const seconds = Math.min(state.time, state.audition.motion_duration);
      if (Number.isFinite(playback.duration)) playback.currentTime = seconds;
    }
    showPose();
    queuePreview();
  }

  async function runAction(task) {
    if (actionBusy) return;
    actionBusy = true;
    const buttons = ["play-pose", "play-motion", "random-paths", "speech-file"];
    buttons.forEach(id => { $(id).disabled = true; });
    try {
      if (previewTask) await previewTask;
      setStatus("action-status", "");
      await task();
    } catch (error) {
      setStatus("action-status", error.message, true);
    } finally {
      actionBusy = false;
      buttons.forEach(id => { $(id).disabled = false; });
      queuePreview();
    }
  }

  function playMode(mode, time = 0, playNow = true) {
    playback.src = audioUrls[mode];
    if (time > 0) playback.addEventListener("loadedmetadata", () => {
      playback.currentTime = Math.min(time, playback.duration);
    }, {once: true});
    if (playNow) playback.play().catch(error => {
      if (error.name !== "AbortError") setStatus("action-status", "Audio is ready. Press Play on the player.");
    });
  }

  async function renderAudio(moving) {
    await runAction(async () => {
      playback.pause();
      const params = spec();
      const stamp = scope;
      if (moving) {
        const n = Math.ceil(number("duration") * number("knot-rate"));
        if (!Number.isInteger(n) || n < 1 || n > 240) throw new Error("Motion needs 2–241 RIR knots.");
        params.times = Array.from({length: n + 1}, (_, i) => number("duration") * i / n);
        params.poses = params.times.map(pose);
      }
      params.audio = {motion: moving, fp16: $("compare").checked, clip: state.clip, window: $("window").value,
        late_stride: number("late-stride")};
      setStatus("action-status", moving ? "Rendering speech along the motion paths…" : "Convolving speech at the selected pose…");
      const render = await request("/api/lab/render", params);
      if (scope !== stamp || (!moving && state.time !== params.time)) {
        setStatus("action-status", "The scene changed during rendering. Play again to hear the current settings.");
        return;
      }
      resetAudio();
      state.audition = {...render, moving, poseTime: state.time};
      for (const [key, base64] of Object.entries(render.audio)) {
        const bytes = Uint8Array.from(atob(base64), x => x.charCodeAt(0));
        audioUrls[key] = URL.createObjectURL(new Blob([bytes], {type: "audio/wav"}));
      }
      const select = $("monitor");
      select.options[2].disabled = !audioUrls.fp16;
      select.value = "fp32";
      $("diagnostic-mode").options[1].disabled = false;
      $("diagnostic-mode").value = "speech";
      $("comparison-stats").textContent = render.metrics
        ? `FP16 vs FP32 at reference mic · ${render.metrics.snr_db.toFixed(1)} dB SNR · peak error ${render.metrics.max_abs.toExponential(2)}`
        : "";
      $("listen-audio").hidden = false;
      if (moving) setTime(0);
      playMode(select.value);
      setStatus("action-status", "");
    });
  }

  function animate() {
    if (!state.audition?.moving || playback.paused) return;
    state.time = Math.min(number("duration"), playback.currentTime);
    $("playhead").value = state.time;
    showPose();
    if (Math.abs(state.time - lastSpeechInspect) > 0.22) {
      lastSpeechInspect = state.time;
      queuePreview();
    }
    playbackTick = requestAnimationFrame(animate);
  }

  function applyPaths(paths) {
    for (const name of ["source", "array"]) validPoints(paths[name]);
    state.paths = Object.fromEntries(["source", "array"].map(name =>
      [name, paths[name].map(point => bounded(point, name))]));
    showPaths();
    updateGeometry();
  }

  function save() {
    const data = {version: 1, room: state.room, base: state.base, paths: state.paths, mics: state.mics, rir: state.rir,
      time: state.time, fp16: $("compare").checked, controls: Object.fromEntries(configInputs.map(id => [id, $(id).value]))};
    const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], {type: "application/json"}));
    const link = document.createElement("a");
    link.href = url; link.download = "rir-lab-settings.json"; link.click();
    setTimeout(() => URL.revokeObjectURL(url), 500);
  }

  async function load(file) {
    const saved = JSON.parse(await file.text());
    if (saved.version !== 1 || !saved.controls) throw new Error("Choose a settings file created by RIR Lab.");
    validPoints(saved.mics, 2, 24);
    for (const name of ["source", "array"]) validPoints(saved.paths[name]);
    if (![...saved.base.source, ...saved.base.array, ...saved.room].every(Number.isFinite)) {
      throw new Error("Invalid coordinates in settings file.");
    }
    for (const id of configInputs) if (id in saved.controls) $(id).value = saved.controls[id];
    axisNames.forEach((axis, i) => { $(`room-${axis}`).value = saved.room[i]; });
    state.base = saved.base;
    state.paths = saved.paths;
    setMics(saved.mics, Number(saved.controls.reference), Number(saved.controls.comparison));
    applyRir(saved.rir);
    $("compare").checked = state.fp16 && Boolean(saved.fp16);
    $("playhead").max = number("duration");
    updateRoom();
    setTime(Number(saved.time) || 0);
  }

  function safe(action) {
    try {
      action();
      setStatus("action-status", "");
    } catch (error) {
      setStatus("action-status", error.message, true);
    }
  }

  function bindControls() {
    document.querySelectorAll("[data-edit]").forEach(button => button.addEventListener("click", () => selectEdit(button.dataset.edit)));
    for (const actor of ["source", "array"]) {
      axisNames.forEach(axis => {
        $(`${actor}-${axis}`).addEventListener("change", () => safe(() => {
          const point = axisNames.map(a => number(`${actor}-${a}`));
          if (!point.every(Number.isFinite)) throw new Error("Enter finite source and array coordinates.");
          movePlaced(actor, point);
          showPaths();
          updateGeometry();
        }));
      });
      $(`clear-${actor}`).addEventListener("click", () => {
        state.base[actor] = actorAt(actor, state.time);
        state.paths[actor] = [];
        showPaths();
        updateGeometry();
      });
    }
    axisNames.forEach(axis => $(`room-${axis}`).addEventListener("change", updateRoom));
    for (const id of ["roll", "pitch", "yaw", "yaw-rate", "duration", "knot-rate", "source-speed",
      "array-speed", "t60", "fixed-seconds", "seed", "walls", "window", "late-stride"]) {
      $(id).addEventListener("change", () => {
        $("playhead").max = number("duration");
        updateGeometry();
        setTime(state.time);
      });
    }
    for (const [id, key] of Object.entries(picks)) {
      $(id).addEventListener("change", () => {
        applyRir({...state.rir, [key]: number(id)});
        updateGeometry();
      });
    }
    for (const id of ["band-low", "band-high", "comparison", "diagnostic-mode"]) {
      $(id).addEventListener("change", () => { scope++; queuePreview(); });
    }
    $("rir-view").addEventListener("change", drawPlots);
    $("reference").addEventListener("change", () => { updatePairChoices(); updateGeometry(); });
    $("playhead").addEventListener("input", event => setTime(Number(event.target.value), true));
    $("preset").addEventListener("change", () => { setPreset($("preset").value); updateGeometry(); });
    $("reroll").addEventListener("click", () => {
      $("seed").value = crypto.getRandomValues(new Uint32Array(1))[0];
      updateGeometry();
    });
    $("array-type").addEventListener("change", () => safe(() => {
      const value = $("array-type").value;
      if (value === "custom") {
        $("mic-json").closest("details").open = true;
        $("mic-json").focus();
        return;
      }
      const ring = Array.from({length: 8}, (_, i) => [0.055 * Math.cos(i * Math.PI / 4),
        0.055 * Math.sin(i * Math.PI / 4), 0]);
      const line = Array.from({length: 4}, (_, i) => [(i - 1.5) * 0.035, 0, 0]);
      setMics(value === "benchmark2" ? state.benchmark : value === "ring" ? ring : line);
      updateRoom();
    }));
    $("apply-mics").addEventListener("click", () => safe(() => {
      setMics(JSON.parse($("mic-json").value));
      $("array-type").value = "custom";
      updateRoom();
    }));
    $("apply-rir").addEventListener("click", () => safe(() => {
      applyRir({...state.presets[$("preset").value].rir, ...JSON.parse($("rir-json").value)});
      updateGeometry();
    }));
    $("apply-paths").addEventListener("click", () => safe(() => applyPaths(JSON.parse($("paths-json").value))));
    $("random-paths").addEventListener("click", () => runAction(async () => {
      const paths = await request("/api/lab/random", {...spec(), duration: number("duration"),
        path_seed: number("path-seed"), speeds: [number("source-speed"), number("array-speed")]});
      applyPaths(paths);
      setTime(0);
    }));
    $("speech-file").addEventListener("change", event => {
      const [file] = event.target.files;
      if (!file) return;
      void runAction(async () => {
        const clip = await request("/api/lab/speech", file, true);
        state.clip = clip.id;
        resetAudio();
        $("clip-note").textContent = `${file.name} · ${clip.duration.toFixed(2)} s`;
      });
    });
    $("save-settings").addEventListener("click", save);
    $("load-settings").addEventListener("change", async event => {
      if (event.target.files.length) {
        try {
          await load(event.target.files[0]);
          setStatus("action-status", "");
        } catch (error) {
          setStatus("action-status", error.message, true);
        }
      }
      event.target.value = "";
    });
    $("compare").addEventListener("change", () => { scope++; resetAudio(); queuePreview(); });
    $("play-pose").addEventListener("click", () => renderAudio(false));
    $("play-motion").addEventListener("click", () => renderAudio(true));
    $("monitor").addEventListener("change", () => playMode($("monitor").value, playback.currentTime, !playback.paused));
    playback.addEventListener("play", () => {
      cancelAnimationFrame(playbackTick);
      lastSpeechInspect = -1;
      animate();
    });
    playback.addEventListener("pause", () => cancelAnimationFrame(playbackTick));
    playback.addEventListener("ended", () => queuePreview());
  }

  async function initialize() {
    const info = await request("/api/lab");
    state.presets = info.presets;
    state.benchmark = info.benchmark2;
    state.fp16 = info.fp16;
    $("compute").textContent = `${info.device.toUpperCase()} · ${info.sample_rate / 1000} kHz · ${info.fp16 ? "FP16 available" : "FP16 requires CUDA + Triton"}`;
    $("compare").disabled = !info.fp16;
    $("preset").replaceChildren(...Object.entries(info.presets).map(([key, preset]) => new Option(preset.title, key)));
    setPreset("hybrid_native");
    setMics(info.benchmark2);
    showPaths();
    bindRoom();
    bindControls();
    showPose();
    queuePreview();
  }

  initialize().catch(error => setStatus("preview-state", error.message, true));
})();
