(() => {
  "use strict";

  const ink = "#ecf5ff";
  const dim = "#91a5bd";
  const accent = "#64eadc";
  const line = "#263950";
  const dark = "#090f1b";
  const width = 1080;
  const height = 1350;
  const font = "Inter, system-ui, sans-serif";
  const mono = "'IBM Plex Mono', ui-monospace, monospace";
  const mix = (a, b, f) => a + (b - a) * f;
  const lerp = (a, b, f) => a.map((x, i) => mix(x, b[i], f));
  const wrap = x => ((x + 180) % 360 + 360) % 360 - 180;
  const alpha = (color, opacity) => color + Math.round(Math.max(0, Math.min(1, opacity)) * 255)
    .toString(16).padStart(2, "0");

  function at(scene, t) {
    const final = scene.times.length - 1;
    const frame = Math.max(0, Math.min(final, t / scene.times[final] * final));
    const a = Math.floor(frame);
    const b = Math.min(a + 1, final);
    const f = frame - a;
    const atPose = positions => lerp(positions[a], positions[b], f);
    return {
      time: t,
      index: a,
      centers: atPose(scene.array.positions),
      forward: atPose(scene.array.forward),
      mics: scene.array.mics[a].map((p, i) => lerp(p, scene.array.mics[b][i], f)),
      sources: scene.sources.map(source => {
        const current = source.labels[a];
        const next = source.labels[b];
        const level = scene.tracks[source.track].levels;
        return {
          ...source, position: atPose(source.positions),
          az: wrap(current[0] + f * wrap(next[0] - current[0])),
          el: mix(current[1], next[1], f), vad: mix(current[2], next[2], f),
          level: mix(level[a], level[b], f),
        };
      }),
    };
  }

  function formatAngle(value) {
    const rounded = Math.round(value);
    return `${rounded > 0 ? "+" : ""}${rounded}°`;
  }

  function text(ctx, value, x, y, options = {}) {
    const { color = ink, size = 26, weight = 500, family = font, align = "left" } = options;
    ctx.fillStyle = color;
    ctx.font = `${weight} ${size}px ${family}`;
    ctx.textAlign = align;
    ctx.textBaseline = "middle";
    ctx.fillText(value, x, y);
  }

  function raised(ctx, x, y, w, h, r, fill, stroke) {
    ctx.beginPath();
    ctx.roundRect(x, y, w, h, r);
    if (fill) {
      ctx.fillStyle = fill;
      ctx.fill();
    }
    if (stroke) {
      ctx.strokeStyle = stroke;
      ctx.lineWidth = 1;
      ctx.stroke();
    }
  }

  function path(ctx, vertices, color, weight = 1, fill = null) {
    ctx.beginPath();
    vertices.forEach(([x, y], i) => i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y));
    if (fill) {
      ctx.closePath();
      ctx.fillStyle = fill;
      ctx.fill();
    }
    if (color) {
      ctx.strokeStyle = color;
      ctx.lineWidth = weight;
      ctx.stroke();
    }
  }

  function circle(ctx, x, y, radius, fill, stroke = null, weight = 1) {
    ctx.beginPath();
    ctx.arc(x, y, radius, 0, 2 * Math.PI);
    if (fill) {
      ctx.fillStyle = fill;
      ctx.fill();
    }
    if (stroke) {
      ctx.strokeStyle = stroke;
      ctx.lineWidth = weight;
      ctx.stroke();
    }
  }

  function projection(room, box) {
    const raw = ([x, y, z]) => [0.86 * x - 0.68 * y, 0.30 * x + 0.40 * y - 0.69 * z];
    const extent = [
      raw([0, 0, room[2]])[1], raw(room.map((r, i) => i === 2 ? 0 : r))[1],
      raw([0, room[1], 0])[0], raw([room[0], 0, 0])[0],
    ];
    const [top, bottom, left, right] = extent;
    const scale = Math.min(box.w / (right - left), box.h / (bottom - top));
    const ox = box.x + box.w / 2 - scale * (left + right) / 2;
    const oy = box.y + box.h / 2 - scale * (top + bottom) / 2;
    return xyz => {
      const [x, y] = raw(xyz);
      return [ox + scale * x, oy + scale * y];
    };
  }

  const videoRoom = {
    surface: "#0c1627", border: "#20334d", glow: "#182d45", wallX: ["#1a2b45", "#14223a"],
    wallY: ["#16273c", "#1f354c"], wallEdge: "#3b5976", floor: "#192c43", floorEdge: "#52718e",
    grid: "#304863", wallGrid: "#2b425d", front: "#5c7c9c", dim,
    arrayTrail: "#8fb2c639", arrayRecent: "#c9e8ffac", arrayDrop: "#c4e9fc63",
    arrayFoot: "#c9e8ffb5", arraySurface: "#0c1629", arrayEdge: "#d5ebff",
    arrayCenter: "#20425a", arrayCenterEdge: "#678da5", capsule: "#d7f5ff", heading: "#e9f9ff",
    labelSurface: "#101b2c", labelEdge: "#44607a", labelText: ink,
    marker: "#13253b", mutedMarker: "#152232",
  };
  const viewerRoom = {
    surface: "#fff", border: "#cbd8e7", glow: "#f3f7fc", wallX: ["#ebf2fb", "#f3f7fc"],
    wallY: ["#f7faff", "#e9f1fa"], wallEdge: "#a2b8ce", floor: "#e2edf8", floorEdge: "#819bb6",
    grid: "#b9ccdf", wallGrid: "#c1d1e1", front: "#6c8aa7", dim: "#485c74",
    arrayTrail: "#25488848", arrayRecent: "#254888bc", arrayDrop: "#25488875",
    arrayFoot: "#254888ab", arraySurface: "#fff", arrayEdge: "#254888",
    arrayCenter: "#e4eefc", arrayCenterEdge: "#7899b9", capsule: "#254888", heading: "#254888",
    labelSurface: "#fff", labelEdge: "#9bb0c9", labelText: "#162840",
    marker: "#fff", mutedMarker: "#f3f7fb",
    tracks: {
      mix: "#254888", sequence: "#254888", noise: "#995a0b",
      "speaker-1": "#08695f", "speaker-2": "#6540a3", "speaker-3": "#ad462d",
      "speaker-4": "#2455a5", "speaker-5": "#91356e",
    },
  };

  function viewerTrackColor(track) {
    return viewerRoom.tracks[track] || viewerRoom.tracks.mix;
  }

  function drawRoom(ctx, scene, frame, listen, box, colors = videoRoom) {
    const unit = Math.min(box.w / 960, box.h / 525);
    const inner = {x: box.x + 60 * unit, y: box.y + 49 * unit, w: box.w - 120 * unit, h: box.h - 93 * unit};
    const project = projection(scene.room, inner);
    const [x, y, z] = scene.room;
    const draw = (points, color, weight, fill) => path(ctx, points.map(project), color, weight * unit, fill);
    const floor = [[0, 0, 0], [x, 0, 0], [x, y, 0], [0, y, 0]];
    const wallX = [[0, 0, 0], [x, 0, 0], [x, 0, z], [0, 0, z]];
    const wallY = [[0, 0, 0], [0, y, 0], [0, y, z], [0, 0, z]];
    ctx.save();
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    raised(ctx, box.x, box.y, box.w, box.h, 26 * unit, colors.surface, colors.border);
    ctx.clip();
    const glow = ctx.createRadialGradient(box.x + box.w * 0.5, box.y + box.h * 0.61, 18,
      box.x + box.w * 0.5, box.y + box.h * 0.61, box.w * 0.63);
    glow.addColorStop(0, colors.glow);
    glow.addColorStop(1, colors.surface);
    ctx.fillStyle = glow;
    ctx.fillRect(box.x, box.y, box.w, box.h);
    const xWall = ctx.createLinearGradient(box.x, box.y, box.x + box.w, box.y);
    xWall.addColorStop(0, colors.wallX[0]); xWall.addColorStop(1, colors.wallX[1]);
    const yWall = ctx.createLinearGradient(box.x, box.y, box.x + box.w, box.y);
    yWall.addColorStop(0, colors.wallY[0]); yWall.addColorStop(1, colors.wallY[1]);
    draw(wallX, colors.wallEdge, 1.25, xWall);
    draw(wallY, colors.wallEdge, 1.25, yWall);
    draw(floor, colors.floorEdge, 1.4, colors.floor);

    for (let i = x / Math.ceil(x); i < x - 0.001; i += x / Math.ceil(x)) {
      draw([[i, 0, z], [i, 0, 0], [i, y, 0]], colors.grid, 0.73);
    }
    for (let j = y / Math.ceil(y); j < y - 0.001; j += y / Math.ceil(y)) {
      draw([[0, j, z], [0, j, 0], [x, j, 0]], colors.grid, 0.73);
    }
    for (let h = z / 4; h < z - 0.001; h += z / 4) {
      draw([[0, y, h], [0, 0, h], [x, 0, h]], colors.wallGrid, 0.7);
    }
    draw([[x, 0, 0], [x, y, 0], [0, y, 0]], colors.front, 1.7);
    text(ctx, "ROOM VIEW", box.x + 28 * unit, box.y + 32 * unit,
      {color: colors.dim, size: 17 * unit, weight: 650, family: mono});
    text(ctx, `${x.toFixed(1)} × ${y.toFixed(1)} × ${z.toFixed(1)} m`,
      box.x + box.w - 28 * unit, box.y + 32 * unit,
      {color: colors.dim, size: 16 * unit, family: mono, align: "right"});

    const center = project(frame.centers);
    const floorPoint = xyz => project([xyz[0], xyz[1], 0]);
    const lit = source => listen === "mix" || source.track === listen;
    const trailStart = Math.max(0, frame.index - 132);
    path(ctx, scene.array.positions.map(project), colors.arrayTrail, 1.8 * unit);
    path(ctx, [...scene.array.positions.slice(trailStart, frame.index + 1), frame.centers].map(project),
      colors.arrayRecent, 2.6 * unit);
    for (const source of frame.sources) {
      const on = lit(source);
      const speaking = source.kind === "noise" || source.vad >= 0.5;
      const p = project(source.position);
      const foot = floorPoint(source.position);
      const end = Math.min(source.positions.length - 1, frame.index + 1);
      const color = colors.tracks?.[source.track] || source.color;
      path(ctx, source.positions.map(project), alpha(color, on ? 0.24 : 0.08), 1.6 * unit);
      path(ctx, [...source.positions.slice(trailStart, end), source.position].map(project),
        alpha(color, on ? 0.84 : 0.18), 3 * unit);
      path(ctx, [foot, p], alpha(color, on ? 0.36 : 0.12), 1.15 * unit);
      circle(ctx, foot[0], foot[1], 4.8 * unit, alpha(color, on ? 0.55 : 0.17));
      if (on && speaking) {
        ctx.setLineDash([5 * unit, 7 * unit]);
        path(ctx, [center, p], alpha(color, source.kind === "noise" ? 0.47 : 0.55), 1.9 * unit);
        ctx.setLineDash([]);
      }
    }

    const arrayFoot = floorPoint(frame.centers);
    path(ctx, [arrayFoot, center], colors.arrayDrop, 1.4 * unit);
    circle(ctx, arrayFoot[0], arrayFoot[1], 5.5 * unit, colors.arrayFoot);
    circle(ctx, center[0], center[1], 29 * unit, colors.arraySurface, colors.arrayEdge, 1.6 * unit);
    circle(ctx, center[0], center[1], 24.5 * unit, colors.arrayCenter, colors.arrayCenterEdge, 0.9 * unit);

    // Expand the topology glyph around the true centre so physical capsule positions remain readable.
    const scaled = frame.mics.map(mic => project(mic.map((v, i) => frame.centers[i] + 8 * (v - frame.centers[i]))));
    const maxRadius = Math.max(...scaled.map(p => Math.hypot(p[0] - center[0], p[1] - center[1])), 1);
    const factor = 19 * unit / maxRadius;
    for (const [px, py] of scaled) {
      circle(ctx, center[0] + (px - center[0]) * factor, center[1] + (py - center[1]) * factor,
        2.18 * unit, colors.capsule);
    }
    const v = project(frame.centers.map((q, i) => q + frame.forward[i]));
    const angle = Math.atan2(v[1] - center[1], v[0] - center[0]);
    const along = (r, a = angle) => [center[0] + Math.cos(a) * r * unit, center[1] + Math.sin(a) * r * unit];
    path(ctx, [along(27), along(49)], colors.heading, 2.4 * unit);
    const tip = along(49);
    path(ctx, [tip, [tip[0] - 9 * unit * Math.cos(angle - 0.48), tip[1] - 9 * unit * Math.sin(angle - 0.48)],
      [tip[0] - 9 * unit * Math.cos(angle + 0.48), tip[1] - 9 * unit * Math.sin(angle + 0.48)]],
    null, 1, colors.heading);
    const arrayLabel = `${scene.microphones}-MIC ARRAY`;
    ctx.font = `650 ${15 * unit}px ${mono}`;
    const labelWidth = ctx.measureText(arrayLabel).width + 20 * unit;
    const labelY = center[1] + 26 * unit;
    const markerPoints = frame.sources.map(source => project(source.position));
    const options = [center[0] - labelWidth - 33 * unit, center[0] + 33 * unit];
    if (Math.cos(angle) <= 0.22) options.reverse();
    const overlaps = x => markerPoints.some(([px, py]) => px > x - 23 * unit &&
      px < x + labelWidth + 23 * unit && Math.abs(py - labelY) < 36 * unit);
    const labelX = options.find(x => !overlaps(x)) ?? (center[0] - labelWidth * 0.5);
    raised(ctx, labelX, labelY - 12 * unit, labelWidth, 24 * unit, 7 * unit, colors.labelSurface, colors.labelEdge);
    text(ctx, arrayLabel, labelX + 10 * unit, labelY, {color: colors.labelText, size: 15 * unit, weight: 650, family: mono});

    const ordered = [...frame.sources].sort((a, b) => project(a.position)[1] - project(b.position)[1]);
    for (const source of ordered) {
      const [px, py] = project(source.position);
      const on = lit(source);
      const active = on && (source.vad >= 0.5 || source.kind === "noise");
      const energy = Math.min(1, Math.sqrt(source.level * 7));
      const color = colors.tracks?.[source.track] || source.color;
      const r = (source.kind === "noise" ? 17 : 19) * unit;
      if (active) {
        circle(ctx, px, py, r + (8 + 10 * energy) * unit, alpha(color, 0.055 + 0.045 * energy),
          alpha(color, 0.20 + 0.2 * energy), 1.25 * unit);
      }
      circle(ctx, px, py, r, on ? colors.marker : colors.mutedMarker, alpha(color, on ? 0.96 : 0.38), 2.05 * unit);
      text(ctx, source.short, px, py + unit, {size: 16 * unit, family: mono, weight: 700,
        color: alpha(color, on ? 1 : 0.56), align: "center"});
      if (source.kind === "noise" && on) {
        text(ctx, "NOISE", px, py - 31 * unit, {size: 14 * unit, family: mono, weight: 650,
          color, align: "center"});
      }
    }
    ctx.restore();
  }

  function trackTitle(track) {
    if (track === "mix") return "Full mix";
    if (track === "noise") return "Noise solo";
    return `Speaker ${track.split("-")[1].padStart(2, "0")} solo`;
  }

  function trackColor(scene, track) {
    return scene.sources.find(source => source.track === track)?.color ||
      (track === "noise" ? "#ffc772" : "#79dcff");
  }

  function chapterAt(scene, time) {
    return scene.chapters.findLast(chapter => chapter.start <= time) || scene.chapters[0];
  }

  function backdrop(ctx) {
    const bg = ctx.createLinearGradient(0, 0, 950, 1250);
    bg.addColorStop(0, "#0a1121");
    bg.addColorStop(0.6, dark);
    bg.addColorStop(1, "#15152a");
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, width, height);
  }

  function endCard(ctx, scene) {
    const frame = at(scene, scene.duration);
    backdrop(ctx);
    ctx.globalAlpha = 0.48;
    drawRoom(ctx, scene, frame, "mix", { x: 51, y: 322, w: 978, h: 540 });
    ctx.globalAlpha = 1;
    text(ctx, "OPEN-SOURCE PYTORCH DATALOADER", 58, 94, {color: accent, size: 22, weight: 700, family: mono});
    text(ctx, "Spatial audio", 53, 167, {size: 83, weight: 750});
    text(ctx, "in motion", 53, 257, {size: 83, weight: 750});
    raised(ctx, 51, 818, 978, 414, 25, "#101b2ef7", "#314860");
    text(ctx, "On-the-fly Localization Dataset", 84, 883, {size: 41, weight: 740});
    text(ctx, "github.com/danacorn/On-the-fly-Localization-dataset", 84, 938,
      {color: accent, size: 23, family: mono});
    path(ctx, [[84, 981], [996, 981]], line);
    const credits = scene.credit_lines.length ? scene.credit_lines : [
      "Moving sources, a moving array and synchronized DOA/VAD labels.",
      "Generate scenes with your own speech and noise corpora.",
    ];
    credits.forEach((copy, i) => text(ctx, copy, 84, 1022 + 40 * i,
      {color: i === 0 ? ink : dim, size: i === 0 ? 24 : 22}));
  }

  function drawVideo(ctx, scene, time) {
    if (time >= scene.duration) {
      endCard(ctx, scene);
      return;
    }
    const frame = at(scene, time);
    const chapter = chapterAt(scene, time);
    const color = trackColor(scene, chapter.track);
    const audible = chapter.track === "mix" ? "All speakers + moving noise" : "One rendered voice at a time";
    backdrop(ctx);
    circle(ctx, 64, 59, 4.8, accent);
    text(ctx, "ON-THE-FLY SPATIAL AUDIO  /  PYTORCH", 82, 59,
      {color: "#b2c6d9", size: 20, weight: 650, family: mono});
    text(ctx, "Spatial audio in motion", 50, 126, {size: 70, weight: 760});
    text(ctx, "Moving speakers · moving & rotating array · moving noise", 54, 190, {size: 28, color: dim});
    drawRoom(ctx, scene, frame, chapter.track, { x: 51, y: 237, w: 978, h: 555 });

    raised(ctx, 51, 809, 978, 73, 18, "#142339", "#2a405b");
    circle(ctx, 83, 846, 6, color);
    text(ctx, trackTitle(chapter.track), 104, 846, {size: 31, weight: 720, color});
    const signal = scene.tracks[chapter.track].levels;
    for (let i = 0; i < 24; i++) {
      const level = signal[Math.max(0, frame.index - 23 + i)];
      const h = Math.max(3, Math.min(37, Math.sqrt(level) * 118));
      raised(ctx, 503 + 6.9 * i, 846 - h / 2, 3.4, h, 1.7, alpha(color, 0.23 + 0.63 * (i / 23)), null);
    }
    text(ctx, audible, 1000, 846, {size: 21, color: dim, align: "right"});

    const headers = { source: 77, az: 490, el: 690, vad: 900 };
    const header = {color: dim, size: 20, weight: 630, family: mono};
    const top = 919;
    const rowHeight = Math.min(55, 213 / Math.max(1, frame.sources.length));
    text(ctx, "SOURCE", headers.source, top, header);
    text(ctx, "AZIMUTH", headers.az, top, header);
    text(ctx, "ELEVATION", headers.el, top, header);
    text(ctx, "VAD", headers.vad, top, header);
    for (const [i, source] of frame.sources.entries()) {
      const y = 960 + i * rowHeight;
      const selected = chapter.track === "mix" || source.track === chapter.track;
      const speaking = source.vad >= 0.5;
      const color = source.color;
      raised(ctx, 51, y - rowHeight / 2 + 2, 978, rowHeight - 4, 10,
        selected ? "#142238" : "#0f1a2c", null);
      circle(ctx, 78, y, 5, alpha(color, selected ? 1 : 0.50));
      text(ctx, source.name, 97, y, {color: selected ? ink : dim, size: 26, weight: 660});
      for (const [x, angle] of [[headers.az, source.az], [headers.el, source.el]]) {
        text(ctx, formatAngle(angle), x, y, {size: 25, family: mono, color: selected ? ink : dim});
      }
      const status = source.kind === "noise" ? "—" : (speaking ? "ON" : "OFF");
      text(ctx, status, headers.vad, y, {size: 22, weight: 700, family: mono,
        color: speaking && selected ? color : dim});
    }
    text(ctx, "ARRAY-LOCAL GROUND TRUTH", 54, 1185, {color: dim, size: 17, family: mono, weight: 650});
    text(ctx, `${time.toFixed(1).padStart(4, "0")} / ${scene.duration.toFixed(1)} s`, 1027, 1185,
      {color: ink, size: 19, family: mono, align: "right"});

    for (const [i, part] of scene.chapters.entries()) {
      const start = part.start / scene.duration;
      const stop = (scene.chapters[i + 1]?.start ?? scene.duration) / scene.duration;
      const x = 54 + 975 * start;
      const w = 975 * (stop - start) - 4;
      const hue = trackColor(scene, part.track);
      raised(ctx, x, 1218, w, 6, 3, alpha(hue, 0.27), null);
      const progress = Math.min(1, Math.max(0, (time / scene.duration - start) / (stop - start)));
      if (progress > 0) raised(ctx, x, 1218, Math.max(2, w * progress), 6, 3, hue, null);
      text(ctx, part.track === "mix" ? "MIX" : part.track === "noise" ? "NOISE" :
        `SOLO ${part.track.split("-")[1].padStart(2, "0")}`, x, 1250, {
        color: part === chapter ? hue : dim, size: 18, weight: 650, family: mono,
      });
    }
    text(ctx, `STEREO MONITOR   /   MICS ${scene.stereo_mics.join(" + ")}`, 54, 1307,
      {color: dim, size: 17, family: mono});
    text(ctx, `T60 ${scene.t60.toFixed(2)} s`, 1028, 1307,
      {color: dim, size: 17, family: mono, align: "right"});
  }

  window.SceneGraphics = { at, drawRoom, drawVideo, formatAngle, trackTitle, viewerTrackColor, viewerRoom, chapterAt, width, height };
})();
