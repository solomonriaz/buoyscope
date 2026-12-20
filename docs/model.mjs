// The browser receives the trained gates, the empirical basis and the replay archive.
// Inference never needs an external library or an API call.
const floats = (n) => new Float64Array(n);
const sq = (x) => x * x;

function dense(x, rows, bias, hidden) {
  const out = floats(rows.length);
  for (let row = 0; row < out.length; row++) {
    const w = rows[row];
    let z = bias[row];
    for (let i = 0; i < x.length; i++) z += x[i] * w[i];
    out[row] = hidden ? z / (1 + Math.exp(-z)) : z;
  }
  return out;
}

export function createOcean(meta, basisBytes, archiveBytes) {
  const {
    rank,
    groups,
    residual,
    inputs,
    gates,
    dates,
    index,
    candidates,
    noise,
    ranges,
    grid,
  } = meta;
  const basis = new Float32Array(basisBytes),
    archive = new Int16Array(archiveBytes);
  const count = index.length,
    stride = count + candidates.length;
  const sourceWidth = rank + 1 + inputs,
    width = rank + residual.length;
  if (
    meta.version !== 1 ||
    basis.length !== sourceWidth * count ||
    archive.length !== stride * dates.length
  ) {
    throw Error("Unexpected model or archive dimensions.");
  }
  const x = index.map((k) => 116 + 2 * (k % grid[1]));
  const y = index.map((k) => 34 - 2 * Math.floor(k / grid[1]));
  const lattice = new Set(candidates);
  const w = Float64Array.from(y, (lat, i) =>
    lattice.has(i) ? 0 : Math.cos((lat * Math.PI) / 180),
  );
  const area = w.reduce((a, v) => a + v, 0);
  for (let i = 0; i < count; i++) w[i] /= area;
  const months = dates.map((d) => Number(d.slice(5, 7)) - 1);
  const kernels = new Map();
  const columnCache = new Map();
  let lastMonth = -1,
    lastLayout = null;

  // Compile the positive, season-dependent scales only on a month's first visit.
  function season(month) {
    if (kernels.has(month)) return kernels.get(month);
    const params = floats(width * count),
      variance = floats(count);
    const theta = (month * Math.PI) / 6;
    const context = [
      Math.sin(theta),
      Math.cos(theta),
      Math.sin(2 * theta),
      Math.cos(2 * theta),
    ];
    for (let i = 0; i < count; i++) {
      const src = i * sourceWidth,
        dst = i * width;
      let h = floats(inputs + 4);
      h.set(basis.subarray(src + rank + 1, src + sourceWidth));
      h.set(context, inputs);
      for (const j of [0, 2, 4])
        h = dense(h, gates[j + ".weight"], gates[j + ".bias"], j !== 4);
      const scales = h.map((v) => Math.exp(meta.limit * Math.tanh(v)));
      for (let g = 0; g < groups.length; g++) {
        const [start, end] = groups[g];
        for (let j = start; j < end; j++)
          params[dst + j] = basis[src + j] * scales[g];
      }
      for (let g = 0; g < residual.length; g++) {
        params[dst + rank + g] =
          basis[src + rank] * residual[g] * scales[groups.length + g];
      }
      for (let j = 0; j < width; j++) variance[i] += sq(params[dst + j]);
    }
    const result = { params, variance };
    kernels.set(month, result);
    return result;
  }

  // One N-vector suffices for each new station, even when the map has thousands of cells.
  function column(month, site) {
    if (lastMonth !== month) {
      lastMonth = month;
      columnCache.clear();
    }
    if (columnCache.has(site)) return columnCache.get(site);
    const k = floats(count),
      p = season(month).params,
      s = candidates[site],
      start = s * width;
    for (let i = 0; i < count; i++) {
      let v = 0;
      const offset = width * i;
      for (let j = 0; j < rank; j++) v += p[offset + j] * p[start + j];
      const u = x[i] - x[s],
        t = y[i] - y[s];
      for (let l = 0; l < ranges.length; l++) {
        const r = Math.sqrt(3 * (sq(u / ranges[l][0]) + sq(t / ranges[l][1])));
        v +=
          p[offset + rank + l] * p[start + rank + l] * (1 + r) * Math.exp(-r);
      }
      k[i] = v;
    }
    k[s] += sq(p[start + width - 1]);
    columnCache.set(site, k);
    return k;
  }

  function removeProjections(vector, cell, updates) {
    for (const { direction } of updates) {
      const scale = direction[cell];
      for (let i = 0; i < count; i++) vector[i] -= scale * direction[i];
    }
    return vector;
  }

  function condition(month, sites) {
    if (
      !Number.isInteger(month) ||
      month < 0 ||
      month > 11 ||
      new Set(sites).size !== sites.length ||
      sites.some((j) => !Number.isInteger(j) || j < 0 || j >= candidates.length)
    ) {
      throw Error("Check month and station indices.");
    }
    const key = month + "|" + sites.join(",");
    if (lastLayout?.key === key) return lastLayout;
    const variance = season(month).variance.slice(),
      updates = [];
    for (const site of sites) {
      const cell = candidates[site];
      const direction = removeProjections(
        column(month, site).slice(),
        cell,
        updates,
      );
      const sigma = Math.sqrt(direction[cell] + noise ** 2);
      for (let i = 0; i < count; i++) {
        direction[i] /= sigma;
        variance[i] -= direction[i] ** 2;
      }
      updates.push({ site, cell, direction, sigma });
    }
    const sd = variance.map((v) => Math.sqrt(Math.max(v, 0)));
    lastLayout = { key, sd, updates };
    return lastLayout;
  }

  // Score the next buoy using the current posterior covariance only.
  // No reference temperatures or readings enter this calculation.
  async function suggest(month, sites, pause) {
    const { updates } = condition(month, sites);
    const chosen = new Set(sites);
    let gain = -Infinity,
      site = -1;
    for (let j = 0; j < candidates.length; j++) {
      if (chosen.has(j)) continue;
      const cell = candidates[j];
      const v = removeProjections(column(month, j).slice(), cell, updates);
      let value = 0;
      for (let i = 0; i < count; i++) value += w[i] * v[i] * v[i];
      value /= v[cell] + noise ** 2;
      if (value > gain) {
        site = j;
        gain = value;
      }
      if (pause && j % 64 === 63) await pause();
    }
    return { site, gain };
  }

  function replay(week, sites) {
    if (!Number.isInteger(week) || week < 0 || week >= dates.length)
      throw Error("No such week.");
    const offset = week * stride;
    const { sd, updates } = condition(months[week], sites);
    const estimate = floats(count);
    for (const { site, cell, direction, sigma } of updates) {
      const value = archive[offset + count + site] / 1000;
      const a = (value - estimate[cell]) / sigma;
      for (let i = 0; i < count; i++) estimate[i] += a * direction[i];
    }
    const reference = floats(count),
      difference = floats(count);
    let mse = 0,
      base = 0,
      expected = 0;
    for (let i = 0; i < count; i++) {
      reference[i] = archive[offset + i] / 1000;
      difference[i] = Math.abs(estimate[i] - reference[i]);
      mse += w[i] * sq(difference[i]);
      base += w[i] * sq(reference[i]);
      expected += w[i] * sq(sd[i]);
    }
    const reading = (site) => archive[offset + count + site] / 1000;
    return {
      estimate,
      reference,
      sd,
      difference,
      reading,
      rmse: Math.sqrt(mse),
      baseline: Math.sqrt(base),
      uncertainty: Math.sqrt(expected),
    };
  }

  function history() {
    return dates.map((_, i) => {
      let t = 0;
      for (let j = 0; j < count; j++)
        t += (archive[i * stride + j] * w[j]) / 1000;
      return t;
    });
  }
  return {
    x,
    y,
    w,
    index,
    grid,
    candidates,
    months,
    dates,
    layouts: meta.layouts,
    history,
    replay,
    condition,
    suggest,
  };
}
