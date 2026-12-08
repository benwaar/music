// Seeded PRNG (mulberry32) — replicates NumPy RandomState for deterministic band proportions
function mulberry32(seed) {
  let s = seed | 0;
  return () => {
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function hsvToRgb(h, s, v) {
  h = ((h % 360) + 360) % 360;
  const c = v * s;
  const x = c * (1 - Math.abs(((h / 60) % 2) - 1));
  const m = v - c;
  let r, g, b;
  if (h < 60) { r = c; g = x; b = 0; }
  else if (h < 120) { r = x; g = c; b = 0; }
  else if (h < 180) { r = 0; g = c; b = x; }
  else if (h < 240) { r = 0; g = x; b = c; }
  else if (h < 300) { r = x; g = 0; b = c; }
  else { r = c; g = 0; b = x; }
  return [
    Math.round((r + m) * 255),
    Math.round((g + m) * 255),
    Math.round((b + m) * 255),
  ];
}

function hueShift(base, offset) {
  return ((base + offset) % 360 + 360) % 360;
}

function varyBrightness(base, factor) {
  return Math.max(0.05, Math.min(1.0, base * factor));
}

function nBands(motion) {
  if (motion < 0.35) return 2;
  if (motion < 0.55) return 3;
  if (motion < 0.75) return 4;
  return 5;
}

function bandProportions(motion, n) {
  if (n === 1) return [1.0];
  const rng = mulberry32(Math.floor(motion * 10000));
  const props = new Array(n);
  for (let i = 0; i < n; i++) {
    // Approximate exponential distribution from uniform
    const u = Math.max(1e-10, rng());
    const scale = 0.3 + motion * 1.5;
    props[i] = 1.0 + (-Math.log(u) * scale) * motion;
  }
  props[0] *= 1.0 + motion * 2.0;
  const total = props.reduce((a, b) => a + b, 0);
  return props.map((p) => p / total);
}

function bandColours(hue, saturation, brightness, n) {
  const colours = [hsvToRgb(hue, saturation, brightness)];
  const shifts = [30, -20, 45, -35, 60];
  const briFacs = [0.7, 1.2, 0.5, 0.85, 0.6];
  for (let i = 1; i < n; i++) {
    const idx = (i - 1) % shifts.length;
    const h = hueShift(hue, shifts[idx]);
    const b = varyBrightness(brightness, briFacs[idx]);
    const s = Math.max(0.1, Math.min(1.0, saturation * (0.8 + 0.4 * ((i % 2) === 0 ? 1 : 0))));
    colours.push(hsvToRgb(h, s, b));
  }
  return colours;
}

function edgeSigma(texture, bandHeight) {
  const frac = 0.15 - texture * 0.14;
  return Math.max(1, frac * bandHeight);
}

function rgbStr(rgb) {
  return `rgb(${rgb[0]},${rgb[1]},${rgb[2]})`;
}

function rgbAlpha(rgb, a) {
  return `rgba(${rgb[0]},${rgb[1]},${rgb[2]},${a})`;
}

export function renderRothko(canvas, hue, saturation, brightness, motion, texture) {
  const w = canvas.width;
  const h = canvas.height;
  const ctx = canvas.getContext('2d');
  const margin = 0.06;
  const mx = Math.floor(w * margin);
  const my = Math.floor(h * margin);
  const paintW = w - 2 * mx;
  const paintH = h - 2 * my;

  // Background — dark desaturated version of dominant hue
  const bgRgb = hsvToRgb(hue, saturation * 0.15, brightness * 0.2);
  ctx.fillStyle = rgbStr(bgRgb);
  ctx.fillRect(0, 0, w, h);

  const n = nBands(motion);
  const proportions = bandProportions(motion, n);
  const colours = bandColours(hue, saturation, brightness, n);
  const gap = Math.floor(paintH * 0.02);
  const totalGap = gap * (n - 1);
  const available = paintH - totalGap;
  const bandHeights = proportions.map((p) => Math.max(1, Math.floor(p * available)));

  let y = my;
  for (let i = 0; i < n; i++) {
    let bh = bandHeights[i];
    if (y + bh > h - my) bh = h - my - y;
    if (bh <= 0) break;

    const sigma = edgeSigma(texture, bh);
    const colour = colours[i];

    // Solid band fill
    ctx.fillStyle = rgbStr(colour);
    ctx.fillRect(mx, y, paintW, bh);

    // Soft top edge — gradient from background to transparent
    const topGrad = ctx.createLinearGradient(0, y, 0, y + sigma);
    topGrad.addColorStop(0, rgbStr(bgRgb));
    topGrad.addColorStop(1, rgbAlpha(bgRgb, 0));
    ctx.fillStyle = topGrad;
    ctx.fillRect(mx, y, paintW, sigma);

    // Soft bottom edge
    const bottomGrad = ctx.createLinearGradient(0, y + bh - sigma, 0, y + bh);
    bottomGrad.addColorStop(0, rgbAlpha(bgRgb, 0));
    bottomGrad.addColorStop(1, rgbStr(bgRgb));
    ctx.fillStyle = bottomGrad;
    ctx.fillRect(mx, y + bh - sigma, paintW, sigma);

    // Soft left edge
    const hSigma = sigma * 0.6;
    const leftGrad = ctx.createLinearGradient(mx, 0, mx + hSigma, 0);
    leftGrad.addColorStop(0, rgbStr(bgRgb));
    leftGrad.addColorStop(1, rgbAlpha(bgRgb, 0));
    ctx.fillStyle = leftGrad;
    ctx.fillRect(mx, y, hSigma, bh);

    // Soft right edge
    const rightGrad = ctx.createLinearGradient(mx + paintW - hSigma, 0, mx + paintW, 0);
    rightGrad.addColorStop(0, rgbAlpha(bgRgb, 0));
    rightGrad.addColorStop(1, rgbStr(bgRgb));
    ctx.fillStyle = rightGrad;
    ctx.fillRect(mx + paintW - hSigma, y, hSigma, bh);

    y += bh + gap;
  }
}
