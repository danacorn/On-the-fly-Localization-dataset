(() => {
  "use strict";
  const ink = "#162840";
  const muted = "#435a72";
  const grid = "#d8e3ee";
  const teal = "#09695f";
  const blue = "#214fae";
  const pink = "#8e3477";
  const gold = "#964819";
  const font = "ui-monospace, monospace";
  const context = canvas => {
    const bounds = canvas.getBoundingClientRect();
    const w = bounds.width, h = bounds.height;
    const scale = Math.min(window.devicePixelRatio || 1, 2);
    const px = Math.max(1, Math.round(w * scale)), py = Math.max(1, Math.round(h * scale));
    if (canvas.width !== px || canvas.height !== py) {
      canvas.width = px;
      canvas.height = py;
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(scale, 0, 0, scale, 0, 0);
    ctx.clearRect(0, 0, w, h);
    return {ctx, w, h};
  };
  const text = (ctx, content, x, y, color = muted, align = "left", size = 12) => {
    ctx.font = `600 ${size}px ${font}`;
    ctx.fillStyle = color;
    ctx.textAlign = align;
    ctx.textBaseline = "middle";
    ctx.fillText(content, x, y);
  };
  function stroke(ctx, points, color, width = 1) {
    if (!points.length) return;
    ctx.beginPath();
    points.forEach(([x, y], i) => i ? ctx.lineTo(x, y) : ctx.moveTo(x, y));
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.stroke();
  }
  function dot(ctx, x, y, radius, fill, border = null, width = 1) {
    ctx.beginPath();
    ctx.arc(x, y, radius, 0, 2 * Math.PI);
    ctx.fillStyle = fill;
    ctx.fill();
    if (border) {
      ctx.strokeStyle = border;
      ctx.lineWidth = width;
      ctx.stroke();
    }
  }
  function empty({ctx, w, h}, message) {
    text(ctx, message, w / 2, h / 2, muted, "center", 12);
  }

  function floor(canvas, view) {
    const {ctx, w, h} = context(canvas);
    const [rx, ry] = view.room;
    const scale = Math.min((w - 82) / rx, (h - 53) / ry);
    const rw = rx * scale, rh = ry * scale;
    const left = (w - rw) / 2, bottom = (h + rh) / 2 - 5;
    const xy = point => [left + point[0] * scale, bottom - point[1] * scale];
    ctx.fillStyle = "#f5f9fd";
    ctx.fillRect(left, bottom - rh, rw, rh);
    ctx.strokeStyle = "#7991aa";
    ctx.lineWidth = 1.2;
    ctx.strokeRect(left, bottom - rh, rw, rh);
    const interval = Math.max(0.5, Math.ceil(Math.max(rx, ry) / 10));
    for (let x = interval; x < rx - 0.001; x += interval) {
      stroke(ctx, [xy([x, 0]), xy([x, ry])], grid);
      text(ctx, x.toFixed(x % 1 ? 1 : 0), xy([x, 0])[0], bottom + 12, muted, "center");
    }
    for (let y = interval; y < ry - 0.001; y += interval) {
      stroke(ctx, [xy([0, y]), xy([rx, y])], grid);
      text(ctx, y.toFixed(y % 1 ? 1 : 0), left - 10, xy([0, y])[1], muted, "right");
    }
    text(ctx, "0", left - 10, bottom + 12, muted, "right");
    text(ctx, "x  m", left + rw, bottom + 12, muted, "center");
    text(ctx, "y  m", left - 10, bottom - rh - 8, muted, "right");
    const [sx, sy] = xy(view.pose.source);
    const [ax, ay] = xy(view.pose.center);

    ctx.save();
    ctx.beginPath();
    ctx.rect(left, bottom - rh, rw, rh);
    ctx.clip();
    ctx.setLineDash([4, 5]);
    stroke(ctx, [[ax, ay], [sx, sy]], "#6c8299", 1.25);
    ctx.setLineDash([]);
    for (const [actor, color] of [["source", teal], ["array", blue]]) {
      const route = view.paths[actor].map(xy);
      stroke(ctx, route, color, 2);
      if (route.length > 1) {
        dot(ctx, ...route[0], 3, color);
        dot(ctx, ...route[route.length - 1], 4, "#fff", color);
      }
    }
    dot(ctx, ax, ay, 20, "#fff", blue, 1.7);
    const yaw = view.pose.rpy[2] * Math.PI / 180;
    const pitch = view.pose.rpy[1] * Math.PI / 180;
    const roll = view.pose.rpy[0] * Math.PI / 180;
    const [cy, syaw, cp, sp, cr, sr] = [Math.cos(yaw), Math.sin(yaw), Math.cos(pitch),
      Math.sin(pitch), Math.cos(roll), Math.sin(roll)];
    const radius = Math.max(...view.mics.map(mic => Math.hypot(...mic)), 0.01);
    for (const [i, [x, y, z]] of view.mics.entries()) {
      const py = y * cr - z * sr;
      const pz = y * sr + z * cr;
      const px = x * cp + pz * sp;
      dot(ctx, ax + 11 * (cy * px - syaw * py) / radius, ay - 11 * (syaw * px + cy * py) / radius,
        i === view.reference ? 2.8 : 1.55, i === view.reference ? gold : blue);
    }
    const tx = ax + 34 * cy, ty = ay - 34 * syaw;
    stroke(ctx, [[ax + 20 * cy, ay - 20 * syaw], [tx, ty]], blue, 1.8);
    stroke(ctx, [[tx - 6 * Math.cos(yaw - 0.49), ty + 6 * Math.sin(yaw - 0.49)], [tx, ty],
      [tx - 6 * Math.cos(yaw + 0.49), ty + 6 * Math.sin(yaw + 0.49)]], blue, 1.8);
    dot(ctx, sx, sy, 19, "#e3f3f0", "#9ccac2", 1.2);
    dot(ctx, sx, sy, 11, teal);
    text(ctx, "S", sx, sy, "#fff", "center", 12);
    ctx.restore();
    const align = sx > w / 2 ? "right" : "left";
    const offset = align === "right" ? -17 : 17;
    text(ctx, "Source", sx + offset, sy - 16, teal, align);
    const arrayY = ay + (ay + 32 < bottom ? 31 : -32);
    text(ctx, `Array · M${String(view.reference + 1).padStart(2, "0")}`, ax, arrayY, blue, "center");
    return {
      point: (x, y, z) => [(x - left) / scale, (bottom - y) / scale, z],
      source: [sx, sy], array: [ax, ay],
    };
  }

  function axes(c, xLow, xHigh, yLow, yHigh, examples, yMarks, label) {
    const {ctx, w, h} = c;
    const l = 64, t = 14, right = w - 22, bottom = h - 48;
    const x = v => l + (v - xLow) / (xHigh - xLow) * (right - l);
    const y = v => bottom - (v - yLow) / (yHigh - yLow) * (bottom - t);
    ctx.fillStyle = "#fff";
    ctx.fillRect(l, t, right - l, bottom - t);
    for (const [value, label] of examples) {
      stroke(ctx, [[x(value), t], [x(value), bottom]], grid);
      text(ctx, label, x(value), bottom + 13, muted, "center");
    }
    for (const [value, label] of yMarks) {
      stroke(ctx, [[l, y(value)], [right, y(value)]], grid);
      text(ctx, label, l - 7, y(value), muted, "right");
    }
    text(ctx, label, (l + right) / 2, h - 11, ink, "center");
    ctx.strokeStyle = "#8fa6bd";
    ctx.strokeRect(l, t, right - l, bottom - t);
    return {ctx, x, y, l, t, right, bottom};
  }
  const marks = (a, b, n, format) => Array.from({length: n + 1}, (_, i) => {
    const v = a + (b - a) * i / n;
    return [v, format(v)];
  });

  function rir(canvas, data, view) {
    const c = context(canvas);
    if (!data) return empty(c, "RIR updates as you move the source");
    const response = data.rir;
    const decay = view === "decay";
    const levels = view === "levels";
    const logarithmic = decay || levels;
    const duration = view === "early" ? Math.min(50, response.length_ms) : response.length_ms;
    const peak = Math.max(response.peak * 1.12, 1e-8);
    const floor = levels ? -100 : -80;
    const label = decay ? "Schroeder energy decay (dB)" : levels ? "Peak level (dB re max)" : "Amplitude";
    const a = axes(c, 0, duration, logarithmic ? floor : -peak, logarithmic ? 0 : peak,
      marks(0, duration, c.w > 700 ? 8 : 4, v => duration < 10 ? v.toFixed(1) : Math.round(v)),
      logarithmic ? marks(floor, 0, -floor / 20, v => String(v)) : marks(-peak, peak, 4, v => v === 0 ? "0" : v.toPrecision(2)),
      `Time (ms)  ·  ${label}`);
    const {ctx, x, y, l, t, right, bottom} = a;
    ctx.save();
    ctx.beginPath(); ctx.rect(l, t, right - l, bottom - t); ctx.clip();
    if (decay) {
      stroke(ctx, response.decay.map(([ms, db]) => [x(ms), y(Math.max(floor, db))]), blue, 2.2);
    } else if (levels) {
      const reference = Math.max(response.peak, 1e-12);
      const points = response.traces.full.map(([ms, lo, hi]) => {
        const ratio = Math.max(Math.abs(lo), Math.abs(hi)) / reference;
        return [x(ms), y(Math.max(floor, 20 * Math.log10(ratio)))];
      });
      stroke(ctx, points, blue, 1.7);
    } else {
      const trace = response.traces[view];
      const baseline = y(0);
      stroke(ctx, [[l, baseline], [right, baseline]], "#8da2b9", 1.05);
      ctx.beginPath();
      for (const [ms, lo, hi] of trace) {
        if (lo === 0 && hi === 0) continue;
        const at = x(ms);
        ctx.moveTo(at, y(Math.min(0, lo)));
        ctx.lineTo(at, y(Math.max(0, hi)));
      }
      ctx.strokeStyle = blue;
      ctx.lineWidth = 1.55;
      ctx.stroke();
    }
    if (data.tof_ms <= duration) {
      ctx.setLineDash([4, 4]);
      stroke(ctx, [[x(data.tof_ms), t], [x(data.tof_ms), bottom]], gold);
      ctx.setLineDash([]);
      const labelX = Math.min(x(data.tof_ms) + 7, right - 107);
      ctx.fillStyle = "#ffffffed";
      ctx.fillRect(labelX - 3, t + 4, 105, 18);
      text(ctx, "Geometric TOA", labelX, t + 13, gold, "left", 12);
    }
    ctx.restore();
  }

  function mapImage(encoded) {
    const values = atob(encoded);
    const cv = document.createElement("canvas");
    cv.width = 72;
    cv.height = 37;
    const ctx = cv.getContext("2d");
    const bitmap = ctx.createImageData(72, 37);
    const palette = [[247, 251, 254], [194, 224, 240], [112, 177, 216], [59, 118, 183], [24, 50, 118]];
    for (let iy = 0; iy < 37; iy++) {
      for (let ix = 0; ix < 72; ix++) {
        const fraction = values.charCodeAt((36 - iy) * 72 + ix) / 255;
        const value = Math.min(3.99999, fraction * 4);
        const k = Math.floor(value), f = value - k;
        const p = (iy * 72 + ix) * 4;
        for (let ch = 0; ch < 3; ch++) bitmap.data[p + ch] = palette[k][ch] * (1 - f) + palette[k + 1][ch] * f;
        bitmap.data[p + 3] = 255;
      }
    }
    ctx.putImageData(bitmap, 0, 0);
    return cv;
  }

  function srp(canvas, data) {
    const c = context(canvas);
    if (!data?.baseline) return empty(c, data ? "No usable energy in this analysis window" : "Waiting for SRP scan");
    const a = axes(c, -180, 180, -90, 90,
      marks(-180, 180, 6, n => `${n}°`), marks(-90, 90, 4, n => `${n}°`),
      "Azimuth (°)  ·  Elevation vertical");
    const {ctx, x, y, l, t, right, bottom} = a;
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(mapImage(data.baseline.map), l, t, right - l, bottom - t);
    for (const az of [-120, -60, 0, 60, 120]) stroke(ctx, [[x(az), t], [x(az), bottom]], "#55728f55");
    for (const el of [-45, 0, 45]) stroke(ctx, [[l, y(el)], [right, y(el)]], "#55728f55");
    const [ax, ex] = data.truth;
    dot(ctx, x(ax), y(ex), 8, "#fffffff2", gold, 1.7);
    stroke(ctx, [[x(ax) - 12, y(ex)], [x(ax) + 12, y(ex)]], gold, 1);
    stroke(ctx, [[x(ax), y(ex) - 12], [x(ax), y(ex) + 12]], gold, 1);
    const peak = (angle, color, r) => {
      const px = x(angle[0]), py = y(angle[1]);
      ctx.beginPath(); ctx.moveTo(px, py - r); ctx.lineTo(px + r, py); ctx.lineTo(px, py + r);
      ctx.lineTo(px - r, py); ctx.closePath();
      ctx.strokeStyle = "#fff"; ctx.lineWidth = 4; ctx.stroke();
      ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.stroke();
    };
    peak(data.baseline.srp, teal, 6);
    if (data.half) peak(data.half.srp, pink, 10);
  }

  function gcc(canvas, data) {
    const c = context(canvas);
    if (!data?.baseline) return empty(c, data ? "No usable energy in this analysis window" : "Waiting for GCC curve");
    const curves = [data.baseline.curve, ...(data.half ? [data.half.curve] : [])];
    const extent = Math.max(Math.abs(curves[0][0][0]), Math.abs(curves[0].at(-1)[0]));
    const peak = Math.max(1e-8, ...curves.flatMap(curve => curve.map(pair => Math.abs(pair[1]))));
    const a = axes(c, -extent, extent, -peak * 1.12, peak * 1.12,
      marks(-extent, extent, 4, v => v.toFixed(2)), marks(-peak, peak, 4, v => v === 0 ? "0" : v.toPrecision(2)),
      "Lag (ms)  ·  Reference − comparison");
    const {ctx, x, y, t, bottom} = a;
    ctx.fillStyle = "#e9f3fa";
    ctx.fillRect(x(-data.baseline_ms), t, x(data.baseline_ms) - x(-data.baseline_ms), bottom - t);
    ctx.setLineDash([4, 4]);
    stroke(ctx, [[x(data.lag_ms), t], [x(data.lag_ms), bottom]], gold, 1.3);
    ctx.setLineDash([]);
    curves.forEach((curve, i) => {
      ctx.setLineDash(i ? [4, 3] : []);
      stroke(ctx, curve.map(([ms, v]) => [x(ms), y(v)]), i ? pink : teal, i ? 1.6 : 2);
    });
    ctx.setLineDash([]);
    const pair = data.baseline.curve.reduce((closest, point) =>
      Math.abs(point[0] - data.baseline.peak_ms) < Math.abs(closest[0] - data.baseline.peak_ms) ? point : closest);
    dot(ctx, x(pair[0]), y(pair[1]), 3.5, teal, "#fff");
  }

  window.LabCharts = {floor, rir, srp, gcc};
})();
