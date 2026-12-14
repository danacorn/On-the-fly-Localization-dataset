(() => {
  "use strict";

  const g = window.SceneGraphics;
  const byId = id => document.getElementById(id);
  const room = byId("room");
  const wave = byId("waveform");
  const seek = byId("seek");
  const play = byId("play");
  const timeText = byId("time");
  const settings = byId("settings");
  const form = byId("form");
  const status = byId("status");
  let scene, audioURLs, mixer, playback;
  let focus = "mix";
  let previewTime = 0;
  let resumeAfterSeek = false;
  let animation = 0;
  let sceneToken = 0;
  let rows = [];

  function statusText(text, error = false) {
    status.textContent = text;
    status.classList.toggle("error", error);
    status.hidden = !text;
  }

  function context(canvas) {
    const box = canvas.getBoundingClientRect();
    const ratio = Math.min(devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(box.width * ratio));
    const h = Math.max(1, Math.round(box.height * ratio));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, box.width, box.height);
    return {ctx, w: box.width, h: box.height};
  }

  function renderFrame(t) {
    if (!scene) return;
    const current = Math.max(0, Math.min(scene.duration, t));
    const track = focus === "sequence" ? g.chapterAt(scene, current).track : focus;
    if (mixer && playback) mixer.select(track);
    const frame = g.at(scene, current);
    const r = context(room);
    g.drawRoom(r.ctx, scene, frame, track, {x: 0, y: 0, w: r.w, h: r.h}, g.viewerRoom);
    frame.sources.forEach((data, i) => {
      const row = rows[i];
      const audible = track === "mix" || data.track === track;
      row.el.classList.toggle("quiet", !audible);
      row.az.textContent = g.formatAngle(data.az);
      row.elev.textContent = g.formatAngle(data.el);
      const active = data.vad >= 0.5;
      row.vad.textContent = data.kind === "noise" ? "—" : active ? "ON" : "OFF";
      row.vad.dataset.active = active && audible;
    });
    timeText.textContent = `${current.toFixed(2).padStart(5, "0")} / ${scene.duration.toFixed(2)}`;
    seek.value = current;
    seek.setAttribute("aria-valuetext", `${current.toFixed(2)} seconds`);
    const w = context(wave);
    const values = scene.tracks[track].waveform;
    const step = w.w / values.length;
    const head = current / scene.duration * w.w;
    for (const [i, peak] of values.entries()) {
      const x = i * step;
      const half = Math.max(0.7, Math.sqrt(peak) * w.h * 0.44);
      w.ctx.fillStyle = x <= head ? g.viewerTrackColor(track) : "#869db6";
      w.ctx.fillRect(x, w.h / 2 - half, Math.max(1, step * 0.6), half * 2);
    }
  }

  function setupTracks() {
    const container = byId("tracks");
    container.replaceChildren();
    const entries = [["mix", "Full mix"], ...Object.keys(scene.tracks)
      .filter(key => key.startsWith("speaker-")).map(key => [key, g.trackTitle(key).replace(" solo", "")]),
    ["noise", "Noise only"], ["sequence", "Guided playback"]];
    entries.forEach(([id, name]) => {
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = name;
      button.className = "track";
      button.dataset.track = id;
      button.style.setProperty("--track", g.viewerTrackColor(id));
      button.setAttribute("aria-pressed", String(id === focus));
      button.addEventListener("click", () => {
        focus = id;
        for (const item of container.children) item.setAttribute("aria-pressed", String(item === button));
        if (id === "sequence") resetPosition();
        renderFrame(playback ? playback.clock() : previewTime);
      });
      container.append(button);
    });
  }

  function div(text, klass) {
    const node = document.createElement("div");
    node.className = klass;
    node.textContent = text;
    return node;
  }

  function setupTelemetry() {
    const telemetry = byId("telemetry");
    const header = div("", "source-row source-header");
    ["Source", "Azimuth", "Elevation", "VAD"].forEach(label => header.append(div(label, "")));
    telemetry.replaceChildren(header);
    rows = scene.sources.map(source => {
      const el = div("", "source-row source-data");
      el.style.setProperty("--track", g.viewerTrackColor(source.track));
      const az = div("", "angle");
      const elev = div("", "angle");
      const vad = div("", "vad");
      el.append(div(source.name, "source-name"), az, elev, vad);
      telemetry.append(el);
      return {el, az, elev, vad};
    });
    const facts = byId("facts");
    facts.replaceChildren();
    const snr = scene.directional_snr;
    const values = [
      ["Microphones", scene.microphones],
      ["T60", `${scene.t60.toFixed(2)} s`],
      ["RIR backend", scene.rir === "hybrid" ? "Hybrid" : scene.rir],
      ["Noise SNR", snr == null ? "—" : `${snr.toFixed(1)} dB`],
    ];
    for (const [key, value] of values) {
      const fact = div("", "fact");
      const label = document.createElement("span");
      label.textContent = key;
      const num = document.createElement("strong");
      num.textContent = value;
      fact.append(label, num);
      facts.append(fact);
    }
    byId("channels").textContent = `Stereo monitor · microphones ${scene.stereo_mics.join(" and ")}`;
  }

  function setupCredits(arrayURL) {
    const credits = byId("credits");
    credits.replaceChildren();
    const items = [...scene.credits];
    if (arrayURL) items.unshift({ text: `Download ${scene.microphones}-channel WAV`, url: arrayURL, download: true });
    for (const item of items) {
      let url;
      try {
        url = item.url ? new URL(item.url, location.href) : null;
      } catch {
        url = null;
      }
      const link = url && (item.download || ["http:", "https:"].includes(url.protocol));
      const element = document.createElement(link ? "a" : "span");
      element.textContent = item.text;
      if (link) element.href = url.href;
      if (item.download) element.download = "array-mix.wav";
      credits.append(element);
    }
  }

  // All stems share one audio clock. Switching a track changes gain on running sources.
  async function initMixer() {
    const audio = new AudioContext();
    await audio.resume();
    const urls = audioURLs;
    try {
      const entries = await Promise.all(Object.entries(urls).map(async ([id, url]) => {
        const response = await fetch(url);
        if (!response.ok) throw new Error(`Audio for ${id} is unavailable.`);
        return [id, await audio.decodeAudioData(await response.arrayBuffer())];
      }));
      let nodes = {};
      let selected;
      return {
        async start(offset, track) {
          await audio.resume();
          this.stop();
          const start = audio.currentTime + 0.025;
          for (const [id, buffer] of entries) {
            const source = audio.createBufferSource();
            const volume = audio.createGain();
            source.buffer = buffer;
            volume.gain.value = id === track ? 1 : 0;
            source.connect(volume);
            volume.connect(audio.destination);
            source.start(start, offset);
            nodes[id] = {source, volume};
          }
          selected = track;
          return {clock: () => offset + Math.max(0, audio.currentTime - start)};
        },
        select(track) {
          if (track === selected) return;
          selected = track;
          for (const [id, {volume}] of Object.entries(nodes)) {
            volume.gain.setTargetAtTime(id === track ? 1 : 0, audio.currentTime, 0.012);
          }
        },
        stop() {
          for (const {source, volume} of Object.values(nodes)) {
            source.stop();
            source.disconnect();
            volume.disconnect();
          }
          nodes = {};
        },
        close() { return audio.close(); },
      };
    } catch (error) {
      await audio.close();
      throw error;
    }
  }

  function tick() {
    if (!playback) return;
    const t = playback.clock();
    if (t >= scene.duration) {
      pause();
      return;
    }
    renderFrame(t);
    animation = requestAnimationFrame(tick);
  }

  function setPlaying(active) {
    play.classList.toggle("playing", active);
    play.setAttribute("aria-label", active ? "Pause scene" : "Play scene");
    play.title = active ? "Pause scene" : "Play scene";
  }

  async function start() {
    if (play.disabled) return;
    play.disabled = true;
    const token = sceneToken;
    try {
      if (!mixer) {
        const created = await initMixer();
        if (token !== sceneToken) {
          await created.close();
          return;
        }
        mixer = created;
      }
      if (previewTime >= scene.duration - 0.01) previewTime = 0;
      const track = focus === "sequence" ? g.chapterAt(scene, previewTime).track : focus;
      const session = await mixer.start(previewTime, track);
      if (token !== sceneToken) return;
      playback = session;
      setPlaying(true);
      renderFrame(previewTime);
      animation = requestAnimationFrame(tick);
    } catch (error) {
      statusText(error.message, true);
    } finally {
      play.disabled = false;
    }
  }

  function pause() {
    cancelAnimationFrame(animation);
    if (playback) previewTime = Math.min(scene.duration, playback.clock());
    mixer?.stop();
    playback = null;
    setPlaying(false);
    renderFrame(previewTime);
  }

  function resetPosition() {
    const playing = Boolean(playback);
    pause();
    previewTime = 0;
    if (playing) void start();
  }

  async function openScene(data, audio, arrayURL) {
    sceneToken++;
    resumeAfterSeek = false;
    pause();
    if (mixer) {
      await mixer.close();
      mixer = null;
    }
    scene = data;
    audioURLs = audio;
    focus = "mix";
    previewTime = 0;
    seek.max = scene.duration;
    setupTracks();
    setupTelemetry();
    setupCredits(arrayURL);
    byId("viewer").hidden = false;
    renderFrame(0);
  }

  async function openURL(url) {
    const response = await fetch(url);
    if (!response.ok) throw new Error("Unable to load the scene.");
    const data = await response.json();
    const resolve = name => new URL(name, new URL(url, location.href)).href;
    return openScene(data, Object.fromEntries(Object.entries(data.tracks).map(([id, info]) => [id, resolve(info.file)])),
      data.array_audio ? resolve(data.array_audio) : null);
  }

  function checkMode() {
    const fromPlan = form.elements.mode.value === "plan";
    for (const [id, hidden] of [["new-fields", fromPlan], ["plan-fields", !fromPlan]]) {
      const pane = byId(id);
      pane.hidden = hidden;
      for (const input of pane.querySelectorAll("input, select")) input.disabled = hidden;
    }
  }

  function setDefaults(config) {
    const scene = config.scene || {};
    const formValues = { source_root: Array.isArray(scene.source_root) ? "" : scene.source_root,
      noise_path: config.noise_path, speakers: scene.sources?.[0], duration: scene.duration, t60: scene.t60?.[0],
      snr: scene.directional_snr?.[0], x: scene.room_min?.[0], y: scene.room_min?.[1], z: scene.room_min?.[2],
      seed: scene.seed, plan: config.plan, split: config.split, index: config.index, epoch: config.epoch };
    for (const [name, value] of Object.entries(formValues)) {
      if (value != null) form.elements[name].value = value;
    }
    form.elements.mode.value = config.plan ? "plan" : "new";
    checkMode();
  }

  play.addEventListener("click", () => playback ? pause() : void start());
  seek.addEventListener("pointerdown", () => {
    resumeAfterSeek = Boolean(playback);
    if (resumeAfterSeek) pause();
  });
  seek.addEventListener("input", () => {
    const wasPlaying = Boolean(playback);
    const wanted = Number(seek.value);
    if (wasPlaying) pause();
    previewTime = wanted;
    renderFrame(previewTime);
    if (wasPlaying) void start();
  });
  for (const event of ["pointerup", "pointercancel", "change"]) {
    seek.addEventListener(event, () => {
      if (!resumeAfterSeek) return;
      resumeAfterSeek = false;
      void start();
    });
  }
  form.elements.mode.addEventListener("change", checkMode);
  form.addEventListener("submit", async event => {
    event.preventDefault();
    const button = byId("generate");
    button.disabled = true;
    button.textContent = "Rendering…";
    statusText("");
    try {
      const fields = Object.fromEntries(new FormData(form));
      const response = await fetch("/api/generate", {method: "POST", headers: {"Content-Type": "application/json"},
        body: JSON.stringify(fields)});
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || "Rendering failed.");
      await openURL(result.scene);
      settings.open = false;
      byId("viewer").scrollIntoView({behavior: "smooth", block: "start"});
    } catch (error) {
      statusText(error.message, true);
    } finally {
      button.disabled = false;
      button.textContent = "Generate scene";
    }
  });

  new ResizeObserver(() => {
    if (!playback) renderFrame(previewTime);
  }).observe(room);

  async function initialize() {
    if (window.SCENE_DEMO) {
      await openScene(window.SCENE_DEMO.scene, window.SCENE_DEMO.audio);
      return;
    }
    byId("lab-link").hidden = false;
    const response = await fetch("/api/state");
    if (!response.ok) throw new Error("Start the demo server to load or generate scenes.");
    const initial = await response.json();
    settings.hidden = false;
    setDefaults(initial.config);
    if (initial.scene) await openURL(initial.scene);
    else settings.open = true;
  }

  initialize().catch(error => statusText(error.message, true));
})();
