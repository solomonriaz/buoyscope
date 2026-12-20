import { createOcean } from "./model.mjs";
import { makeChart, scale, latitude, longitude } from "./map.mjs";
const $ = (id) => document.getElementById(id);
const all = (sel) => Array.from(document.querySelectorAll(sel));
const clamp = (v, a, b) => Math.min(Math.max(v, a), b);
const pct = (v) => (Math.abs(v) * 100).toFixed(1) + "%";
const temp = (v, sign = false) =>
  (sign && v > 0 ? "+" : "") + v.toFixed(2).replace("-", "−") + " °C";
const MAX = 48;
const MODES = all("[data-mode]").map((b) => b.dataset.mode);
const DEFAULT_WEEK = 390;
const tip = "Select a buoy to remove it. Click the ocean to place another.";

async function loadAsset(name, kind = "json") {
  const res = await fetch(new URL(name, import.meta.url));
  if (!res.ok) throw Error("Unable to load " + name);
  return res[kind]();
}
async function checked(bytes, hash) {
  if (!globalThis.crypto?.subtle) return;
  const digest = await crypto.subtle.digest("SHA-256", bytes);
  const hex = Array.from(new Uint8Array(digest), (v) =>
    v.toString(16).padStart(2, "0"),
  ).join("");
  if (hex !== hash) throw Error("Model and archive version mismatch.");
}

function report(data, n) {
  const scores = data.layouts[n],
    reference = scores.random;
  const labels = {
    integrated: "Optimized year-round",
    even: "Even coverage",
    random: "Random",
    monthly: "Optimized by month",
    uncertainty: "Highest uncertainty",
    farthest: "Farthest first",
  };
  const maximum = Math.max(...Object.values(scores));
  $("bars").innerHTML = Object.entries(scores)
    .sort((a, b) => a[1] - b[1])
    .map(([key, value]) => {
      const match = key === "integrated";
      return `<div class="bar-label"><span>${match ? "<b>" : ""}${labels[key]}${match ? "</b>" : ""}</span><span>${value.toFixed(3)} °C</span></div>
    <div class="track"><i class="${match ? "best" : ""}" style="width:${(100 * value) / maximum}%"></i></div>`;
    })
    .join("");
  $("finding").textContent =
    `With ${n} buoys, the year-round network has ${pct(1 - scores.integrated / reference)} less error than random placement. ${n === 16 ? "The difference from even coverage is only 0.3%, within the uncertainty of this comparison." : "Lower RMSE means a closer match to the historical maps."}`;
  const { integrated, resilient } = data.outages;
  $("stress").textContent =
    `At 16 sites, the worst single outage raised year-round RMSE from ${integrated[0].toFixed(3)} to ${integrated[1].toFixed(3)} °C. The outage-aware search reached ${resilient[1].toFixed(3)} °C in its worst case. Its expected advantage did not carry over to these years.`;
  all("[data-n]").forEach((el) =>
    el.setAttribute("aria-pressed", +el.dataset.n === n),
  );
}

function plotHistory(series) {
  const plot = $("graph"),
    { width, height } = plot.getBoundingClientRect();
  if (!width || !height) return;
  const dpr = Math.min(devicePixelRatio || 1, 2);
  plot.width = width * dpr;
  plot.height = height * dpr;
  const ctx = plot.getContext("2d");
  ctx.scale(dpr, dpr);
  const min = Math.min(0, ...series) - 0.04,
    max = Math.max(...series) + 0.03;
  const py = (v) => ((max - v) / (max - min)) * height;
  ctx.strokeStyle = "#344750";
  ctx.beginPath();
  ctx.moveTo(0, py(0));
  ctx.lineTo(width, py(0));
  ctx.stroke();
  ctx.beginPath();
  series.forEach((v, i) =>
    ctx.lineTo((i / (series.length - 1)) * width, py(v)),
  );
  ctx.lineWidth = 1.35;
  ctx.strokeStyle = "#69d8c2";
  ctx.stroke();
  ctx.lineTo(width, height);
  ctx.lineTo(0, height);
  ctx.closePath();
  const wash = ctx.createLinearGradient(0, 0, 0, height);
  wash.addColorStop(0, "#70ffd954");
  wash.addColorStop(1, "#70ffd904");
  ctx.fillStyle = wash;
  ctx.fill();
}

async function boot() {
  const [meta, basis, archive, land, summary] = await Promise.all([
    loadAsset("model.json"),
    loadAsset("basis.bin", "arrayBuffer"),
    loadAsset("archive.bin", "arrayBuffer"),
    loadAsset("land.txt", "text"),
    loadAsset("summary.json"),
    document.fonts.ready,
  ]);
  await Promise.all([
    checked(basis, meta.hash["basis.bin"]),
    checked(archive, meta.hash["archive.bin"]),
  ]);
  const ocean = createOcean(meta, basis, archive);
  const { dates, months, layouts, candidates } = ocean;
  const chart = makeChart($("field"), ocean, land);
  const series = ocean.history(),
    last = dates.length - 1;
  const format = new Intl.DateTimeFormat("en-US", {
    month: "short",
    day: "numeric",
    year: "numeric",
    timeZone: "UTC",
  });
  const formatted = dates.map((d) => format.format(new Date(d + "T00:00:00Z")));
  const locationOf = (j) =>
    latitude(ocean.y[candidates[j]]) +
    " · " +
    longitude(ocean.x[candidates[j]]);
  const defaults = () => ({
    week: DEFAULT_WEEK,
    mode: "compare",
    split: 0.535,
    show: true,
    network: "integrated",
    sites: layouts.integrated.slice(0, 16),
  });
  let state = defaults(),
    result,
    hover = null,
    timer = 0,
    revision = 0,
    pending = 0,
    linkTimer;
  const edits = [];
  const params = new URLSearchParams(location.hash.slice(1));
  if (params.has("w") && dates.includes(params.get("w")))
    state.week = dates.indexOf(params.get("w"));
  if (MODES.includes(params.get("mode"))) state.mode = params.get("mode");
  if (params.has("s")) {
    const raw = params.get("s"),
      ids = raw === "" ? [] : raw.split(",").map(Number);
    if (
      ids.length <= MAX &&
      new Set(ids).size === ids.length &&
      ids.every((j) => Number.isInteger(j) && j >= 0 && j < candidates.length)
    ) {
      state.sites = ids;
      state.network = "custom";
      const key = params.get("layout");
      const candidate =
        key === "monthly"
          ? layouts.monthly[months[state.week]]
          : Object.hasOwn(layouts, key)
            ? layouts[key]
            : null;
      if (
        candidate &&
        candidate.slice(0, 16).join(",") === raw &&
        Array.from($("layout").options).some((el) => el.value === key)
      )
        state.network = key;
    }
  }
  if (params.has("p") && Number.isFinite(+params.get("p")))
    state.split = clamp(+params.get("p") / 100, 0, 1);
  state.show = params.get("pins") !== "0";

  function sitesFor(key) {
    if (key === "random") {
      const pool = candidates.map((_, j) => j);
      for (let i = 0; i < 16; i++) {
        const j = i + Math.floor(Math.random() * (pool.length - i));
        [pool[i], pool[j]] = [pool[j], pool[i]];
      }
      return pool.slice(0, 16);
    }
    return (
      key === "monthly" ? layouts.monthly[months[state.week]] : layouts[key]
    ).slice(0, 16);
  }

  function paint() {
    chart.paint(
      result,
      state.mode,
      state.sites,
      state.split,
      state.show,
      hover,
    );
    const compare = state.mode === "compare";
    $("splitter").hidden = !compare;
    $("splitter").style.left = state.split * 100 + "%";
    $("splitter").setAttribute("aria-valuenow", Math.round(state.split * 100));
    document.querySelector(".tag-left").hidden = !compare || state.split < 0.2;
    document.querySelector(".tag-right").hidden = !compare || state.split > 0.8;
  }
  function hideTip() {
    $("tooltip").hidden = true;
    if (hover !== null) {
      hover = null;
      paint();
    }
  }

  function sync() {
    revision++;
    pending = 0;
    hover = null;
    $("tooltip").hidden = true;
    const { week, network, sites } = state;
    result = ocean.replay(week, sites);
    paint();
    $("week").value = String(week);
    $("when").textContent = formatted[week];
    $("scrub").value = week;
    $("scrub").setAttribute("aria-valuetext", formatted[week]);
    $("cursor").style.left = (week * 100) / last + "%";
    all("#years button").forEach((b) =>
      b.classList.toggle("active", dates[week].startsWith(b.textContent)),
    );
    $("active").textContent = sites.length;
    $("station-list").setAttribute(
      "aria-label",
      sites.length + " active buoys. Edit stations",
    );
    $("layout").value = network;
    $("markers").setAttribute("aria-pressed", state.show);
    $("undo").disabled = !edits.length;
    $("clear").disabled = !sites.length;
    $("recommend").disabled = sites.length >= MAX;
    $("recommend").querySelector("span").textContent = "Add best site";
    all("[data-mode]").forEach((b) =>
      b.setAttribute("aria-pressed", b.dataset.mode === state.mode),
    );
    const key = scale(state.mode);
    $("spectrum").style.background =
      "linear-gradient(90deg," + key.colors.join(",") + ")";
    $("quantity").textContent = key.caption;
    $("ticks").innerHTML = key.labels
      .map((v) => "<span>" + v + "</span>")
      .join("");
    const { rmse, baseline } = result;
    $("error").textContent = rmse.toFixed(3);
    const delta = 1 - rmse / baseline;
    $("delta").textContent =
      (delta > 0 ? "↓ " : delta < 0 ? "↑ " : "") + pct(delta);
    $("delta").classList.toggle("up", delta < 0);
    $("delta").title = "Change in error from the seasonal baseline";
    $("with").textContent = rmse.toFixed(3) + " °C";
    $("without").textContent = baseline.toFixed(3) + " °C";
    const max = Math.max(rmse, baseline, 1e-5);
    $("sense-bar").style.width = (rmse / max) * 100 + "%";
    $("base-bar").style.width = (baseline / max) * 100 + "%";
    if ($("stations").open) listStations();
  }
  function stop() {
    clearInterval(timer);
    timer = 0;
    $("play").setAttribute("aria-label", "Play weeks");
    $("play").querySelector("use").setAttribute("href", "#i-play");
  }
  function jump(i, keepPlaying = false) {
    if (!keepPlaying) stop();
    state.week = (i + dates.length) % dates.length;
    if (state.network === "monthly") state.sites = sitesFor("monthly");
    $("hint").textContent =
      state.network === "monthly"
        ? "This network moves at the start of each month. Edit it to freeze the sites."
        : tip;
    sync();
  }
  function change(sites, network, message = tip, remember = true) {
    stop();
    if (remember) {
      edits.push({ sites: state.sites, network: state.network });
      if (edits.length > 60) edits.shift();
    }
    state.sites = sites;
    state.network = network;
    state.show = true;
    $("hint").textContent = message;
    sync();
  }
  function toggle(j) {
    if (state.sites.includes(j)) {
      change(
        state.sites.filter((item) => item !== j),
        "custom",
        "Buoy offline at " + locationOf(j) + ". Undo to reconnect it.",
      );
    } else if (state.sites.length < MAX) {
      change(
        [...state.sites, j],
        "custom",
        "Added a reading at " + locationOf(j) + ".",
      );
    } else
      $("hint").textContent =
        "All 48 stations are in use. Remove one to place another.";
  }
  $("undo").onclick = () => {
    const prev = edits.pop();
    if (prev)
      change(
        prev.network === "monthly" ? sitesFor("monthly") : prev.sites,
        prev.network,
        tip,
        false,
      );
  };
  $("reset").onclick = () => {
    stop();
    edits.length = 0;
    state = defaults();
    $("hint").textContent = tip;
    if (location.hash && location.protocol !== "file:")
      history.replaceState(null, "", location.pathname + location.search);
    sync();
  };
  $("clear").onclick = () =>
    change(
      [],
      "custom",
      "Start with the seasonal average. Pick a site on the map or add the model’s top choice.",
    );
  $("layout").onchange = (e) => {
    const key = e.target.value;
    change(
      sitesFor(key),
      key,
      key === "monthly"
        ? "This network moves each month. Edit it to freeze the sites."
        : "Loaded 16 sites. Select any buoy to simulate an outage.",
    );
  };
  $("markers").onclick = () => {
    state.show = !state.show;
    $("markers").setAttribute("aria-pressed", state.show);
    hideTip();
    paint();
  };
  $("recommend").onclick = async () => {
    if (pending || state.sites.length >= MAX) return;
    stop();
    const request = revision;
    pending = request;
    $("recommend").disabled = true;
    $("recommend").querySelector("span").textContent = "Scoring sites…";
    const pause = () => new Promise((resolve) => setTimeout(resolve, 0));
    const choice = await ocean.suggest(months[state.week], state.sites, pause);
    if (request !== revision) return;
    const current = result.uncertainty ** 2;
    change(
      [...state.sites, choice.site],
      "custom",
      "Added " +
        locationOf(choice.site) +
        ". Expected variance fell " +
        pct(choice.gain / current) +
        " for this month.",
    );
  };

  for (const b of all("[data-mode]"))
    b.onclick = () => {
      state.mode = b.dataset.mode;
      sync();
    };
  $("play").onclick = () => {
    if (timer) return stop();
    $("play").querySelector("use").setAttribute("href", "#i-pause");
    $("play").setAttribute("aria-label", "Pause replay");
    timer = setInterval(() => jump(state.week + 1, true), 210);
  };
  $("next").onclick = () => jump(state.week + 1);
  $("prev").onclick = () => jump(state.week - 1);
  $("week").innerHTML = formatted
    .map((s, i) => `<option value="${i}">${s}</option>`)
    .join("");
  $("week").onchange = (e) => jump(+e.target.value);
  $("scrub").max = last;
  $("scrub").oninput = (e) => jump(+e.target.value);
  for (let year = 2015; year <= 2022; year++) {
    const b = document.createElement("button");
    b.textContent = year;
    b.onclick = () => jump(dates.findIndex((s) => s.startsWith(String(year))));
    $("years").append(b);
  }
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) stop();
  });
  const split = $("splitter"),
    box = $("mapbox");
  function moveDivider(e) {
    const r = box.getBoundingClientRect();
    state.split = clamp((e.clientX - r.left) / r.width, 0, 1);
    paint();
  }
  split.onpointerdown = (e) => {
    hideTip();
    split.setPointerCapture(e.pointerId);
    moveDivider(e);
  };
  split.onpointermove = (e) => {
    if (split.hasPointerCapture(e.pointerId)) moveDivider(e);
  };
  split.onkeydown = (e) => {
    if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(e.key)) return;
    e.preventDefault();
    state.split =
      e.key === "Home"
        ? 0
        : e.key === "End"
          ? 1
          : clamp(state.split + (e.key === "ArrowRight" ? 0.05 : -0.05), 0, 1);
    paint();
  };
  const field = $("field"),
    tooltip = $("tooltip");
  field.onpointermove = (e) => {
    if (e.pointerType !== "mouse") return;
    const loc = chart.locate(e.clientX, e.clientY, state.sites);
    if (!loc) {
      hideTip();
      return;
    }
    if (hover === loc.site && !tooltip.hidden) return;
    hover = loc.site;
    paint();
    const { site, cell, u, v, active } = loc;
    tooltip.innerHTML =
      "<b>" +
      locationOf(site) +
      "</b>" +
      [
        ["Model", temp(result.estimate[cell], true)],
        ["NOAA", temp(result.reference[cell], true)],
        ["SD", temp(result.sd[cell])],
        ...(active ? [["Sensor", temp(result.reading(site), true)]] : []),
      ]
        .map(([name, val]) => "<div>" + name + "<span>" + val + "</span></div>")
        .join("") +
      "<small>" +
      (active ? "Click to remove" : "Click to add a buoy") +
      "</small>";
    tooltip.hidden = false;
    const width = box.clientWidth,
      height = box.clientHeight;
    tooltip.style.left =
      clamp(
        u * width + (u > 0.6 ? -tooltip.offsetWidth - 18 : 18),
        4,
        width - tooltip.offsetWidth - 4,
      ) + "px";
    tooltip.style.top =
      clamp(
        v * height - tooltip.offsetHeight * 0.5,
        4,
        height - tooltip.offsetHeight - 4,
      ) + "px";
  };
  field.onpointerleave = hideTip;
  field.onclick = (e) => {
    const loc = chart.locate(e.clientX, e.clientY, state.sites);
    if (loc) toggle(loc.site);
    else
      $("hint").textContent =
        "Pick open water near a candidate site. Coastal cells may be excluded.";
  };

  function listStations() {
    $("station-rows").innerHTML =
      state.sites
        .map(
          (site) =>
            `<div class="readout"><span>${locationOf(site)}</span><span>${temp(result.reading(site), true)}</span>
      <button data-remove="${site}" aria-label="Remove buoy at ${locationOf(site)}">Remove</button></div>`,
        )
        .join("") || "<p>No active buoys yet.</p>";
    for (const b of all("[data-remove]")) {
      b.onclick = () => {
        const idx = all("[data-remove]").indexOf(b);
        toggle(+b.dataset.remove);
        const row = all("[data-remove]");
        (row[Math.min(idx, row.length - 1)] ?? $("available")).focus();
      };
    }
    const active = new Set(state.sites);
    $("available").innerHTML = candidates
      .map((_, j) =>
        active.has(j) ? "" : `<option value="${j}">${locationOf(j)}</option>`,
      )
      .join("");
    $("manual").querySelector("button").disabled = state.sites.length >= MAX;
  }
  $("manual").onsubmit = (e) => {
    e.preventDefault();
    toggle(+$("available").value);
  };
  $("station-list").onclick = () => {
    stop();
    listStations();
    $("stations").showModal();
  };
  $("share").onclick = async () => {
    const url = new URL("https://solomonriaz.github.io/buoyscope/");
    url.hash = new URLSearchParams({
      w: dates[state.week],
      s: state.sites.join(","),
      layout: state.network,
      mode: state.mode,
      p: Math.round(state.split * 100),
      pins: Number(state.show),
    }).toString();
    try {
      await navigator.clipboard.writeText(url.href);
      clearTimeout(linkTimer);
      const old = $("share").lastChild;
      old.textContent = "Copied";
      linkTimer = setTimeout(() => {
        old.textContent = "Copy link";
      }, 2000);
    } catch {
      stop();
      $("url-value").value = url.href;
      $("link-note").showModal();
      $("url-value").select();
    }
  };
  $("csv").onclick = () => {
    stop();
    const siteByCell = new Map(
      state.sites.map((site) => [candidates[site], site]),
    );
    const lines = [
      "week_start,latitude,longitude_east,model_anomaly_c,noaa_anomaly_c,absolute_error_c,posterior_sd_c,reading_c,evaluation_weight",
    ];
    for (let i = 0; i < ocean.x.length; i++)
      lines.push(
        [
          dates[state.week],
          ocean.y[i],
          ocean.x[i],
          result.estimate[i].toFixed(7),
          result.reference[i].toFixed(3),
          result.difference[i].toFixed(7),
          result.sd[i].toFixed(7),
          siteByCell.has(i) ? result.reading(siteByCell.get(i)).toFixed(3) : "",
          ocean.w[i],
        ].join(","),
      );
    const a = document.createElement("a");
    a.href = URL.createObjectURL(
      new Blob([lines.join("\n") + "\n"], { type: "text/csv" }),
    );
    a.download = "buoyscope-" + dates[state.week] + ".csv";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 5000);
  };
  for (const dialog of all("dialog")) {
    dialog.querySelector(".close").onclick = () => dialog.close();
    dialog.onclick = (e) => {
      if (e.target !== dialog) return;
      const rect = dialog.getBoundingClientRect();
      if (
        e.clientX < rect.left ||
        e.clientX > rect.right ||
        e.clientY < rect.top ||
        e.clientY > rect.bottom
      )
        dialog.close();
    };
  }
  function guide() {
    stop();
    $("about").showModal();
    $("about").scrollTop = 0;
  }
  $("guide").onclick = $("info").onclick = guide;
  for (const n of Object.keys(summary.layouts)) {
    const b = document.createElement("button");
    b.dataset.n = n;
    b.textContent = n;
    b.setAttribute("aria-label", n + " buoys");
    b.onclick = () => report(summary, +n);
    $("budgets").append(b);
  }
  $("results").onclick = $("to-results").onclick = () => {
    stop();
    $("about").close();
    report(summary, 16);
    $("benchmark").showModal();
    $("benchmark").scrollTop = 0;
  };
  $("loading").textContent = "";
  $("lab").setAttribute("aria-busy", "false");
  sync();
  const observer = new ResizeObserver(() => {
    plotHistory(series);
    paint();
  });
  observer.observe($("field"));
  observer.observe($("graph"));
}
boot().catch((e) => {
  console.error(e);
  $("loading").textContent =
    "The archive could not load. Open the hosted demo or serve the docs directory over HTTP.";
});
