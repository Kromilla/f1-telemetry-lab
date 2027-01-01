const COLORS = {
  ver: "#3671C6",
  ham: "#27F4D2",
  red: "#E10600",
  gold: "#F5C518",
  muted: "#9AA0B4",
  grid: "rgba(255,255,255,0.08)",
  text: "#F4F4F7",
  soft: "#E10600",
  medium: "#F5C518",
  hard: "#D0D4E4",
};

const GALLERY = [
  { src: "assets/abu_dhabi_2021_telemetry.png", titleKey: "gallery.telemetryTitle", captionKey: "gallery.telemetryCaption", width: 1920, height: 1080 },
  { src: "assets/abu_dhabi_2021_track_dominance.png", titleKey: "gallery.trackTitle", captionKey: "gallery.trackCaption", width: 1920, height: 1080 },
  { src: "assets/abu_dhabi_2021_reel_9x16.png", titleKey: "gallery.reelTitle", captionKey: "gallery.reelCaption", portrait: true, width: 1080, height: 1920 },
  { src: "assets/model_benchmark_dashboard.png", titleKey: "gallery.benchmarkTitle", captionKey: "gallery.benchmarkCaption", width: 1920, height: 1080 },
  { src: "assets/pit_window_dashboard.png", titleKey: "gallery.pitTitle", captionKey: "gallery.pitCaption", width: 1920, height: 1080 },
  { src: "assets/tire_degradation_curves.png", titleKey: "gallery.tyreTitle", captionKey: "gallery.tyreCaption", width: 1920, height: 1080 },
];

const charts = {};
const state = {
  lap: null,
  metrics: null,
  insights: null,
  roc: null,
  tyres: null,
  telemetryKind: "speed",
  importanceKind: "classification",
  loaded: false,
  statusKey: "hero.loading",
  statusError: false,
  statusVars: null,
};

Chart.defaults.color = COLORS.muted;
Chart.defaults.borderColor = COLORS.grid;
Chart.defaults.font.family = "Titillium Web, Segoe UI, sans-serif";

function t(path, vars) {
  return I18n.t(path, vars);
}

function fmt(n, digits = 3) {
  return Number(n).toLocaleString(I18n.locale(), {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

function modelName(name) {
  return t(`modelNames.${name}`) === `modelNames.${name}` ? name : t(`modelNames.${name}`);
}

function setStatus(key, isError = false, vars = null) {
  state.statusKey = key;
  state.statusError = isError;
  state.statusVars = vars;
  const el = document.getElementById("load-status");
  el.removeAttribute("data-i18n");
  el.textContent = key.startsWith("hero.") || key.startsWith("raw:")
    ? (key.startsWith("raw:") ? key.slice(4) : t(key, vars || {}))
    : t(key, vars || {});
  el.classList.toggle("error", isError);
}

async function loadJSON(path) {
  const res = await fetch(path);
  if (!res.ok) throw new Error(t("hero.loadError", { path, status: res.status }));
  return res.json();
}

async function loadText(path) {
  const res = await fetch(path);
  if (!res.ok) throw new Error(t("hero.loadError", { path, status: res.status }));
  return res.text();
}

function parseCSV(text) {
  const [header, ...rows] = text.trim().split(/\r?\n/);
  const keys = header.split(",");
  return rows.map((line) => {
    const values = line.split(",");
    return Object.fromEntries(keys.map((key, i) => [key, Number.isNaN(Number(values[i])) ? values[i] : Number(values[i])]));
  });
}

function destroyChart(id) {
  if (charts[id]) {
    charts[id].destroy();
    delete charts[id];
  }
}

function makeChart(id, config) {
  destroyChart(id);
  charts[id] = new Chart(document.getElementById(id), config);
}

function downsample(xs, ys, maxPoints = 240) {
  if (xs.length <= maxPoints) return { xs, ys };
  const step = Math.ceil(xs.length / maxPoints);
  const outX = [];
  const outY = [];
  for (let i = 0; i < xs.length; i += step) {
    outX.push(xs[i]);
    outY.push(ys[i]);
  }
  if (outX[outX.length - 1] !== xs[xs.length - 1]) {
    outX.push(xs[xs.length - 1]);
    outY.push(ys[ys.length - 1]);
  }
  return { xs: outX, ys: outY };
}

function lineDataset(label, data, color, extra = {}) {
  return {
    label,
    data,
    borderColor: color,
    backgroundColor: color,
    borderWidth: 2,
    pointRadius: 0,
    tension: 0.15,
    ...extra,
  };
}

function renderDrivers(lap) {
  const host = document.getElementById("driver-cards");
  host.innerHTML = ["VER", "HAM"].map((code) => {
    const d = lap.drivers[code];
    const maxSpeed = lap.summary.max_speed[code].max_kmh;
    return `
      <article class="driver ${code.toLowerCase()}">
        <div class="code">${d.code} · ${d.name}</div>
        <div class="time">${d.lap_time}</div>
        <div class="muted">${d.team} · ${t("duel.positionAfter", { pos: d.position_after_lap })}</div>
        <div class="pills">
          <span class="pill">${t("duel.tyre", { compound: t(`compounds.${d.compound}`), life: d.tyre_life_laps })}</span>
          <span class="pill">S1 ${fmt(d.sector_times_s[0])} s</span>
          <span class="pill">S2 ${fmt(d.sector_times_s[1])} s</span>
          <span class="pill">S3 ${fmt(d.sector_times_s[2])} s</span>
          <span class="pill">${t("duel.maxSpeed", { speed: fmt(maxSpeed, 0) })}</span>
        </div>
      </article>
    `;
  }).join("");
}

function telemetryConfig(kind) {
  const lap = state.lap;
  const tel = lap.telemetry;
  const dist = tel.distance_m;
  const title = document.getElementById("telemetry-title");
  const caption = document.getElementById("telemetry-caption");

  if (kind === "speed") {
    title.textContent = t("telemetry.speedTitle");
    caption.textContent = t("telemetry.speedCaption");
    return {
      type: "line",
      data: {
        labels: dist,
        datasets: [
          lineDataset("VER", tel.VER.speed_kmh, COLORS.ver),
          lineDataset("HAM", tel.HAM.speed_kmh, COLORS.ham),
        ],
      },
      options: axisOptions(t("telemetry.axisDistance"), t("telemetry.axisSpeed")),
    };
  }

  if (kind === "delta") {
    title.textContent = t("telemetry.deltaTitle");
    caption.textContent = t("telemetry.deltaCaption");
    return {
      type: "line",
      data: {
        labels: dist,
        datasets: [lineDataset(t("telemetry.deltaSeries"), tel.delta_s, COLORS.gold, { fill: false })],
      },
      options: axisOptions(t("telemetry.axisDistance"), t("telemetry.axisSeconds")),
    };
  }

  if (kind === "gap") {
    title.textContent = t("telemetry.gapTitle");
    caption.textContent = t("telemetry.gapCaption");
    return {
      type: "line",
      data: {
        labels: dist,
        datasets: [lineDataset(t("telemetry.gapSeries"), tel.gap_s, COLORS.ham)],
      },
      options: axisOptions(t("telemetry.axisDistance"), t("telemetry.axisSeconds")),
    };
  }

  if (kind === "throttle") {
    title.textContent = t("telemetry.throttleTitle");
    caption.textContent = t("telemetry.throttleCaption");
    return {
      type: "line",
      data: {
        labels: dist,
        datasets: [
          lineDataset("VER", tel.VER.throttle_pct, COLORS.ver),
          lineDataset("HAM", tel.HAM.throttle_pct, COLORS.ham),
        ],
      },
      options: axisOptions(t("telemetry.axisDistance"), t("telemetry.axisPercent")),
    };
  }

  title.textContent = t("telemetry.cornersTitle");
  caption.textContent = t("telemetry.cornersCaption");
  const corners = lap.summary.corner_min_speeds;
  return {
    type: "bar",
    data: {
      labels: corners.map((c) => `C${c.corner}`),
      datasets: [
        { label: "VER", data: corners.map((c) => c.VER), backgroundColor: COLORS.ver },
        { label: "HAM", data: corners.map((c) => c.HAM), backgroundColor: COLORS.ham },
      ],
    },
    options: axisOptions(t("telemetry.axisCorner"), t("telemetry.axisSpeed")),
  };
}

function axisOptions(xTitle, yTitle) {
  return {
    responsive: true,
    maintainAspectRatio: false,
    interaction: { mode: "index", intersect: false },
    plugins: { legend: { labels: { color: COLORS.text } } },
    scales: {
      x: { title: { display: Boolean(xTitle), text: xTitle, color: COLORS.muted }, ticks: { maxTicksLimit: 8 } },
      y: { title: { display: Boolean(yTitle), text: yTitle, color: COLORS.muted } },
    },
  };
}

function renderMiniSectors() {
  const sectors = state.lap.mini_sectors;
  makeChart("chart-minisectors", {
    type: "bar",
    data: {
      labels: sectors.map((s) => s.index),
      datasets: [{
        label: t("telemetry.deltaChange"),
        data: sectors.map((s) => s.delta_change_s),
        backgroundColor: sectors.map((s) => (s.faster === "VER" ? COLORS.ver : COLORS.ham)),
      }],
    },
    options: {
      ...axisOptions(t("telemetry.axisMini"), t("telemetry.axisSeconds")),
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            afterLabel(ctx) {
              const s = sectors[ctx.dataIndex];
              return `${s.faster} · ${Math.round(s.from_m)}–${Math.round(s.to_m)} m`;
            },
          },
        },
      },
    },
  });
}

function sortedEntries(models, key, asc = true) {
  return Object.entries(models).sort((a, b) => (asc ? a[1][key] - b[1][key] : b[1][key] - a[1][key]));
}

function renderModelTables(metrics) {
  const reg = sortedEntries(metrics.regression.models, "mae_s", true);
  const clf = sortedEntries(metrics.classification.models, "roc_auc", false);
  document.getElementById("table-regression").innerHTML = reg.map(([name, m]) => `
    <tr class="${name === metrics.regression.best_model ? "winner" : ""}">
      <td>${modelName(name)}${name === metrics.regression.best_model ? " 🏆" : ""}</td>
      <td class="num">${fmt(m.mae_s, 4)}</td>
      <td class="num">${fmt(m.rmse_s, 4)}</td>
      <td class="num">${fmt(m.r2, 4)}</td>
    </tr>
  `).join("");
  document.getElementById("table-classification").innerHTML = clf.map(([name, m]) => `
    <tr class="${name === metrics.classification.best_model ? "winner" : ""}">
      <td>${modelName(name)}${name === metrics.classification.best_model ? " 🏆" : ""}</td>
      <td class="num">${fmt(m.roc_auc, 4)}</td>
      <td class="num">${fmt(m.pr_auc, 4)}</td>
      <td class="num">${fmt(m["f1_at_0.5"], 4)}</td>
      <td class="num">${fmt(m["precision_at_0.5"], 4)}</td>
      <td class="num">${fmt(m["recall_at_0.5"], 4)}</td>
    </tr>
  `).join("");

  const bestReg = metrics.regression.models[metrics.regression.best_model];
  const bestClf = metrics.classification.models[metrics.classification.best_model];
  document.getElementById("model-metrics").innerHTML = `
    <article class="metric"><strong>${modelName(metrics.regression.best_model)}</strong><span>${t("models.bestRegression")}</span><em>${t("models.maeBest", { value: fmt(bestReg.mae_s, 4) })}</em></article>
    <article class="metric"><strong>${fmt(bestReg.r2, 3)}</strong><span>${t("models.r2Ridge")}</span><em>${t("models.unseenRaces")}</em></article>
    <article class="metric"><strong>${modelName(metrics.classification.best_model)}</strong><span>${t("models.bestClassifier")}</span><em>${t("models.rocBest", { value: fmt(bestClf.roc_auc, 4) })}</em></article>
    <article class="metric"><strong>${fmt(bestClf.pr_auc, 3)}</strong><span>${t("models.prAuc")}</span><em>${t("models.baseRate")}</em></article>
  `;

  makeChart("chart-mae", {
    type: "bar",
    data: {
      labels: reg.map(([name]) => modelName(name)),
      datasets: [{
        label: t("models.mae"),
        data: reg.map(([, m]) => m.mae_s),
        backgroundColor: reg.map(([name]) => (name === metrics.regression.best_model ? COLORS.gold : COLORS.ver)),
      }],
    },
    options: { ...axisOptions("", t("models.mae")), indexAxis: "y", plugins: { legend: { display: false } } },
  });

  makeChart("chart-auc", {
    type: "bar",
    data: {
      labels: clf.map(([name]) => modelName(name)),
      datasets: [{
        label: t("models.rocAuc"),
        data: clf.map(([, m]) => m.roc_auc),
        backgroundColor: clf.map(([name]) => (name === metrics.classification.best_model ? COLORS.gold : COLORS.ham)),
      }],
    },
    options: { ...axisOptions("", t("models.rocAuc")), indexAxis: "y", plugins: { legend: { display: false } } },
  });
}

function renderROC(roc) {
  const palette = ["#E10600", "#3671C6", "#27F4D2", "#F5C518", "#FF8700", "#B24BFF", "#9AA0B4"];
  const datasets = Object.entries(roc.curves).map(([name, curve], i) => {
    const sampled = downsample(curve.fpr, curve.tpr);
    return {
      label: `${modelName(name)} · ${fmt(curve.auc, 3)}`,
      data: sampled.xs.map((x, idx) => ({ x, y: sampled.ys[idx] })),
      borderColor: palette[i % palette.length],
      backgroundColor: palette[i % palette.length],
      borderWidth: name === "HistGradientBoosting" ? 3 : 1.6,
      pointRadius: 0,
      tension: 0.05,
    };
  });
  datasets.push({
    label: t("models.chance"),
    data: [{ x: 0, y: 0 }, { x: 1, y: 1 }],
    borderColor: "rgba(255,255,255,0.25)",
    borderDash: [6, 6],
    pointRadius: 0,
  });
  makeChart("chart-roc", {
    type: "line",
    data: { datasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      parsing: false,
      plugins: { legend: { labels: { color: COLORS.text, boxWidth: 12 } } },
      scales: {
        x: { type: "linear", min: 0, max: 1, title: { display: true, text: t("models.fpr") } },
        y: { min: 0, max: 1, title: { display: true, text: t("models.tpr") } },
      },
    },
  });
}

function renderImportance(kind) {
  const source = kind === "regression"
    ? state.insights.regression_permutation_importance
    : state.insights.classification_permutation_importance;
  const entries = Object.entries(source).sort((a, b) => b[1] - a[1]);
  makeChart("chart-importance", {
    type: "bar",
    data: {
      labels: entries.map(([key]) => t(`features.${key}`)),
      datasets: [{
        label: t("models.importanceSeries"),
        data: entries.map(([, value]) => value),
        backgroundColor: COLORS.red,
      }],
    },
    options: { ...axisOptions("", t("models.importanceAxis")), indexAxis: "y", plugins: { legend: { display: false } } },
  });
}

function renderTyres(rows) {
  const compounds = ["SOFT", "MEDIUM", "HARD"];
  const color = { SOFT: COLORS.soft, MEDIUM: COLORS.medium, HARD: COLORS.hard };
  document.getElementById("tyre-cards").innerHTML = compounds.map((compound) => {
    const info = state.insights.tire_degradation[compound];
    return `
      <article class="metric">
        <strong>${compound} · ${t(`compounds.${compound}`)}</strong>
        <span>${t("tyres.laps", { count: info.n_laps.toLocaleString(I18n.locale()) })}</span>
        <em>${t("tyres.loss", { value: fmt(info.linear_loss_s_per_lap, 3) })}</em>
      </article>
    `;
  }).join("");

  const datasets = [];
  compounds.forEach((compound) => {
    const subset = rows.filter((r) => r.compound === compound);
    const label = t(`compounds.${compound}`);
    datasets.push({
      type: "scatter",
      label: t("tyres.real", { compound: label }),
      data: subset.map((r) => ({ x: r.tyre_life, y: r.real_mean })),
      backgroundColor: color[compound],
      pointRadius: 4,
    });
    datasets.push({
      type: "line",
      label: t("tyres.model", { compound: label }),
      data: subset.map((r) => ({ x: r.tyre_life, y: r.degradation_model })),
      borderColor: color[compound],
      backgroundColor: color[compound],
      pointRadius: 0,
      borderWidth: 2,
    });
    datasets.push({
      type: "line",
      label: t("tyres.ridge", { compound: label }),
      data: subset.map((r) => ({ x: r.tyre_life, y: r.winner_model })),
      borderColor: color[compound],
      borderDash: [5, 5],
      pointRadius: 0,
      borderWidth: 1.5,
    });
  });

  makeChart("chart-tyres", {
    type: "scatter",
    data: { datasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { labels: { color: COLORS.text, boxWidth: 10 } } },
      scales: {
        x: { title: { display: true, text: t("tyres.axisAge") } },
        y: { title: { display: true, text: t("tyres.axisLoss") } },
      },
    },
  });
}

function renderGallery() {
  const host = document.getElementById("gallery");
  host.innerHTML = GALLERY.map((item) => {
    const title = t(item.titleKey);
    return `
    <button class="gallery-item ${item.portrait ? "portrait" : ""}" type="button" data-src="${item.src}" data-alt="${title}">
      <span class="gallery-thumb">
        <img src="${item.src}" alt="${title}" width="${item.width}" height="${item.height}" loading="lazy" decoding="async">
      </span>
      <figcaption>
        <strong>${title}</strong>
        <span>${t(item.captionKey)}</span>
      </figcaption>
    </button>
  `;
  }).join("");
}

function bindLightbox() {
  const host = document.getElementById("gallery");
  const lightbox = document.getElementById("lightbox");
  const image = document.getElementById("lightbox-image");
  const closeBtn = document.getElementById("lightbox-close");

  function closeLightbox() {
    lightbox.classList.remove("open");
    document.body.classList.remove("lightbox-open");
  }

  host.addEventListener("click", (event) => {
    const button = event.target.closest(".gallery-item");
    if (!button) return;
    image.src = button.dataset.src;
    image.alt = button.dataset.alt;
    lightbox.classList.add("open");
    document.body.classList.add("lightbox-open");
    closeBtn.focus();
  });
  closeBtn.addEventListener("click", closeLightbox);
  lightbox.addEventListener("click", (event) => {
    if (event.target === lightbox) closeLightbox();
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && lightbox.classList.contains("open")) closeLightbox();
  });
}

function bindTabs() {
  document.getElementById("telemetry-tabs").addEventListener("click", (event) => {
    const chip = event.target.closest("[data-chart]");
    if (!chip) return;
    state.telemetryKind = chip.dataset.chart;
    document.querySelectorAll("#telemetry-tabs .chip").forEach((el) => el.classList.toggle("active", el === chip));
    if (state.lap) makeChart("chart-telemetry", telemetryConfig(state.telemetryKind));
  });
  document.querySelectorAll("[data-importance]").forEach((chip) => {
    chip.addEventListener("click", () => {
      state.importanceKind = chip.dataset.importance;
      document.querySelectorAll("[data-importance]").forEach((el) => el.classList.toggle("active", el === chip));
      if (state.insights) renderImportance(state.importanceKind);
    });
  });
}

function renderHeroNumbers() {
  const laps = document.getElementById("stat-laps");
  const auc = document.getElementById("stat-auc");
  if (laps) laps.textContent = (6964).toLocaleString(I18n.locale());
  if (auc) auc.textContent = fmt(0.791, 3);
}

function renderAll() {
  renderGallery();
  renderHeroNumbers();
  if (!state.loaded) return;
  renderDrivers(state.lap);
  makeChart("chart-telemetry", telemetryConfig(state.telemetryKind));
  renderMiniSectors();
  renderModelTables(state.metrics);
  renderROC(state.roc);
  renderImportance(state.importanceKind);
  renderTyres(state.tyres);
}

async function boot() {
  await I18n.init();
  bindLightbox();
  bindTabs();
  renderGallery();
  I18n.onChange(() => {
    renderAll();
    if (state.statusError) {
      const el = document.getElementById("load-status");
      el.classList.add("error");
    } else {
      setStatus(state.statusKey, false, state.statusVars);
    }
  });
  try {
    const [lap, metrics, modelInsights, roc, tyreCSV] = await Promise.all([
      loadJSON("data/abu_dhabi_2021_lap58.json"),
      loadJSON("data/metrics.json"),
      loadJSON("data/model_insights.json"),
      loadJSON("data/roc_curves_auxiliary.json"),
      loadText("data/tire_degradation_curves.csv"),
    ]);
    state.lap = lap;
    state.metrics = metrics;
    state.insights = modelInsights;
    state.roc = roc;
    state.tyres = parseCSV(tyreCSV);
    state.loaded = true;
    renderAll();
    setStatus("hero.loaded");
  } catch (error) {
    console.error(error);
    const el = document.getElementById("load-status");
    el.removeAttribute("data-i18n");
    el.textContent = error.message;
    el.classList.add("error");
    state.statusError = true;
  }
}

window.addEventListener("DOMContentLoaded", boot);
