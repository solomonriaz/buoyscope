// The Pacific extent is 115°E–75°W by 35°N–35°S. Latitude is linear.
const W = 1700,
  H = 700;
const palette = {
  anomaly: [
    "#291967",
    "#3449bc",
    "#008bd3",
    "#52c1de",
    "#addfe0",
    "#f4efdd",
    "#ffce87",
    "#ff9354",
    "#e94b3e",
    "#c12249",
    "#781943",
  ],
  difference: [
    "#0a3347",
    "#125d79",
    "#2d94a7",
    "#91c9b3",
    "#f5e19b",
    "#ffa451",
    "#e65a3f",
    "#bc2559",
  ],
  sd: [
    "#0e3147",
    "#166579",
    "#249692",
    "#54b79b",
    "#9ed391",
    "#f7e18c",
    "#f0b961",
    "#df8145",
  ],
};
export function scale(mode) {
  if (mode === "sd")
    return {
      colors: palette.sd,
      lo: 0,
      hi: 1,
      step: 0.125,
      labels: ["0", "0.25", "0.5", "0.75", "1+"],
      caption: "Posterior SD · °C",
    };
  if (mode === "difference")
    return {
      colors: palette.difference,
      lo: 0,
      hi: 1.6,
      step: 0.2,
      labels: ["0", "0.4", "0.8", "1.2", "1.6+"],
      caption: "Absolute error · °C",
    };
  return {
    colors: palette.anomaly,
    lo: -2.5,
    hi: 2.5,
    step: 0.5,
    labels: ["−2.5", "−1.25", "0", "+1.25", "+2.5"],
    caption: "Temperature anomaly · °C",
  };
}
function swatch({ colors }) {
  const rgb = colors.map((c) =>
    [1, 3, 5].map((i) => parseInt(c.slice(i, i + 2), 16)),
  );
  return Array.from({ length: 1025 }, (_, i) => {
    const j = (i * (rgb.length - 1)) / 1024,
      k = Math.min(rgb.length - 2, Math.floor(j));
    return rgb[k].map((v, ch) => v + (j - k) * (rgb[k + 1][ch] - v));
  });
}
const tables = Object.fromEntries(
  Object.keys(palette).map((key) => [key, swatch(scale(key))]),
);
const clamp = (x, min, max) => Math.max(min, Math.min(x, max));
export function latitude(v) {
  return Math.abs(v) + "°" + (v === 0 ? "" : v < 0 ? "S" : "N");
}
export function longitude(v) {
  return (v > 180 ? 360 - v : v) + "°" + (v === 180 ? "" : v < 180 ? "E" : "W");
}

function canvas(width, height) {
  const c = document.createElement("canvas");
  c.width = width;
  c.height = height;
  return c;
}

function raster(grid, index) {
  const [height, width] = grid,
    density = 10;
  const c = canvas(width * density, height * density);
  const ctx = c.getContext("2d"),
    bitmap = ctx.createImageData(c.width, c.height),
    dest = bitmap.data;
  const rows = new Int32Array(height * width).fill(-1);
  index.forEach((cell, i) => (rows[cell] = i));
  const size = c.width * c.height,
    ids = new Int32Array(4 * size),
    weights = new Float32Array(4 * size);
  // Precompute bilinear interpolation weights. Renormalize over available water cells.
  for (let y = 0; y < c.height; y++)
    for (let x = 0; x < c.width; x++) {
      const u = clamp((x + 0.5) / density - 0.5, 0, width - 1.00001);
      const v = clamp((y + 0.5) / density - 0.5, 0, height - 1.00001);
      const start = 4 * (y * c.width + x),
        cell = Math.floor(v) * width + Math.floor(u);
      const a = u % 1,
        b = v % 1;
      let sum = 0;
      for (let k = 0; k < 4; k++) {
        const i = rows[cell + (k % 2) + (k > 1 ? width : 0)];
        if (i < 0) continue;
        ids[start + k] = i;
        const w = (k % 2 ? a : 1 - a) * (k > 1 ? b : 1 - b);
        weights[start + k] = w;
        sum += w;
      }
      if (sum > 0) for (let k = 0; k < 4; k++) weights[start + k] /= sum;
      dest[start + 3] = Math.round(255 * clamp((sum - 0.05) * 3, 0, 1));
    }
  return (values, mode) => {
    const table = tables[mode] ?? tables.anomaly;
    const { lo, hi, step } = scale(mode);
    for (let p = 0; p < dest.length; p += 4) {
      if (!dest[p + 3]) continue;
      const v =
        values[ids[p]] * weights[p] +
        values[ids[p + 1]] * weights[p + 1] +
        values[ids[p + 2]] * weights[p + 2] +
        values[ids[p + 3]] * weights[p + 3];
      const i = clamp(Math.round(((v - lo) / (hi - lo)) * 1024), 0, 1024);
      const rgb = table[i];
      // Fine isotherms mark physical values, including those outside the color range.
      const edge = Math.abs(v / step - Math.round(v / step));
      const light = 1 - 0.061 * clamp(1 - edge * 32, 0, 1);
      dest[p] = rgb[0] * light;
      dest[p + 1] = rgb[1] * light;
      dest[p + 2] = rgb[2] * light;
    }
    ctx.putImageData(bitmap, 0, 0);
    return c;
  };
}

function backdrop(land) {
  const layer = canvas(W, H),
    g = layer.getContext("2d");
  const shape = new Path2D(land);
  g.save();
  g.fillStyle = "#122737";
  g.fill(shape, "evenodd");
  g.clip(shape, "evenodd");
  g.strokeStyle = "#cbeeff0d";
  g.lineWidth = 1.3;
  g.beginPath();
  for (let i = -H; i < W; i += 10) {
    g.moveTo(i, H);
    g.lineTo(i + H, 0);
  }
  g.stroke();
  g.restore();
  g.strokeStyle = "#c6f6fc90";
  g.lineWidth = 1.5;
  g.stroke(shape);
  g.lineWidth = 1;
  for (let j = 1; j <= 8; j++) {
    const x = j * 200 - 150;
    g.strokeStyle = "#152b4833";
    g.beginPath();
    g.moveTo(x, 0);
    g.lineTo(x, H);
    g.stroke();
  }
  for (let lat = -30; lat <= 30; lat += 10) {
    const y = (35 - lat) * 10;
    g.strokeStyle = lat === 0 ? "#10273988" : "#0b293b26";
    g.setLineDash(lat === 0 ? [10, 6] : []);
    g.beginPath();
    g.moveTo(0, y);
    g.lineTo(W, y);
    g.stroke();
  }
  g.setLineDash([]);
  g.textAlign = "center";
  g.textBaseline = "middle";
  g.fillStyle = "#b5cdda";
  g.font = "550 15px Atlas, sans-serif";
  g.fillText("A U S T R A L I A", 170, 594);
  g.fillText("M E X I C O", 1408, 77);
  g.font = "550 15px Mono, monospace";
  for (let lat = -20; lat <= 20; lat += 20) {
    const y = (35 - lat) * 10;
    g.fillStyle = "#11202da6";
    g.beginPath();
    g.roundRect(9, y - 13, 54, 26, 5);
    g.fill();
    g.fillStyle = "#ffffff";
    g.fillText(latitude(lat), 36, y + 1);
  }
  for (let lon = 140; lon < 280; lon += 20) {
    const x = (lon - 115) * 10;
    g.fillStyle = "#11202da6";
    g.beginPath();
    g.roundRect(x - 31, H - 35, 62, 26, 5);
    g.fill();
    g.fillStyle = "#fff";
    g.fillText(longitude(lon), x, H - 21);
  }
  return layer;
}

export function makeChart(element, ocean, land) {
  const { x, y, index, grid, candidates } = ocean;
  const coord = (i) => [(x[i] - 115) * 10, (35 - y[i]) * 10];
  const points = candidates.map(coord);
  const cells = new Int32Array(grid[0] * grid[1]).fill(-1);
  index.forEach((i, n) => (cells[i] = n));
  const geo = backdrop(land),
    render = raster(grid, index);
  const left = canvas(W, H),
    right = canvas(W, H);
  element.width = W;
  element.height = H;
  const ctx = element.getContext("2d", { alpha: false });
  let previous = null,
    prevMode = "";
  const drawRaster = (dest, vals, mode) => {
    const g = dest.getContext("2d");
    g.fillStyle = "#345263";
    g.fillRect(0, 0, W, H);
    g.imageSmoothingQuality = "high";
    g.drawImage(render(vals, mode), 0, 0, W, H);
  };

  function paint(result, mode, sites, split, show, hover) {
    if (result !== previous || mode !== prevMode) {
      drawRaster(left, result[mode === "compare" ? "estimate" : mode], mode);
      if (mode === "compare") drawRaster(right, result.reference, mode);
      previous = result;
      prevMode = mode;
    }
    ctx.drawImage(left, 0, 0);
    if (mode === "compare") {
      const start = Math.floor(W * split);
      if (start < W)
        ctx.drawImage(right, start, 0, W - start, H, start, 0, W - start, H);
    }
    ctx.drawImage(geo, 0, 0);
    const mobile = element.getBoundingClientRect().width < 610;
    const radius = mobile ? 15 : 10.4;
    if (show) {
      for (const site of sites) {
        const [u, v] = points[site];
        ctx.beginPath();
        ctx.arc(u, v, radius + 5, 0, Math.PI * 2);
        ctx.fillStyle = "#001a3950";
        ctx.fill();
        ctx.beginPath();
        ctx.arc(u, v, radius, 0, Math.PI * 2);
        ctx.fillStyle = "#112638";
        ctx.fill();
        ctx.lineWidth = mobile ? 5 : 3.3;
        ctx.strokeStyle = "#fff";
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(u, v, radius * 0.4, 0, Math.PI * 2);
        ctx.fillStyle = "#6ffbd5";
        ctx.fill();
      }
    }
    if (hover != null) {
      const [u, v] = points[hover];
      ctx.lineWidth = 3;
      ctx.strokeStyle = "#082b39";
      ctx.fillStyle = "#fff9";
      ctx.beginPath();
      ctx.arc(u, v, radius + 9, 0, Math.PI * 2);
      ctx.stroke();
      if (!sites.includes(hover)) ctx.fill();
    }
  }
  function locate(px, py, sites) {
    const rect = element.getBoundingClientRect();
    const u = ((px - rect.left) * W) / rect.width,
      v = ((py - rect.top) * H) / rect.height;
    const cell = cells[Math.floor(v / 20) * grid[1] + Math.floor(u / 20)];
    let nearest = -1,
      distance = Infinity;
    points.forEach(([cx, cy], i) => {
      const d = (u - cx) ** 2 + (v - cy) ** 2;
      if (d < distance) {
        nearest = i;
        distance = d;
      }
    });
    if (distance > 32 ** 2 || (cell < 0 && distance > 16 ** 2)) return null;
    const [cx, cy] = points[nearest];
    return {
      site: nearest,
      active: sites.includes(nearest),
      u: cx / W,
      v: cy / H,
      cell: candidates[nearest],
    };
  }
  return { paint, locate };
}
