/* Frontend SEMANA 16 – AI VISION & TINYML LAB */
const SECTION_TITLES = {
  overview: "Panel Principal",
  ej1: "Ejercicio 1 – Inspección Visual con OpenCV",
  ej2: "Ejercicio 2 – Clasificador CNN y Cuantización TFLite",
  ej3: "Ejercicio 3 – TinyML Acelerómetro (Simulación PC)",
  ej4: "Ejercicio 4 – Sistema Edge y Fog en Tiempo Real",
  tests: "Centro de Pruebas y Validación",
  deliverables: "Informes y Entregables"
};

const PLOT_LAYOUT_BASE = {
  paper_bgcolor: "rgba(0,0,0,0)",
  plot_bgcolor: "rgba(11,15,25,0.65)",
  font: { color: "#e2e8f0", size: 11 },
  margin: { t: 24, r: 16, b: 42, l: 48 },
  xaxis: { gridcolor: "#1e293b" },
  yaxis: { gridcolor: "#1e293b" }
};

let activeSection = "overview";
let currentJobId = null;
let jobTimer = null;
let ej4PollTimer = null;
let ej2Cache = null;
let ej3Cache = null;
let ej3AnimTimer = null;
let ej3AutoRunning = false;

// Estado de animacion en vivo para Ejercicio 4 (Edge -> Fog -> SQLite)
let ej4LatestSnap = null;
let ej4KnownIds = new Set();
let ej4LastDupCount = null;
let ej4LastPendVis = 0;
let ej4LastPendMot = 0;
let ej4Packets = [];
let ej4ShieldFlash = 0;
let ej4DbFlash = 0;
let ej4RecoveryFlash = 0;
let ej4RafId = null;

function showToast(msg, type = "info") {
  const colors = { success: "text-bg-success", error: "text-bg-danger", warning: "text-bg-warning", info: "text-bg-primary" };
  const el = document.createElement("div");
  el.className = `toast align-items-center ${colors[type] || "text-bg-primary"} border-0`;
  el.innerHTML = `<div class="d-flex"><div class="toast-body">${msg}</div><button type="button" class="btn-close btn-close-white me-2 m-auto" data-bs-dismiss="toast"></button></div>`;
  document.getElementById("toast-container").appendChild(el);
  const t = new bootstrap.Toast(el, { delay: 4000 });
  t.show();
  el.addEventListener("hidden.bs.toast", () => el.remove());
}

async function apiFetch(url, options = {}) {
  const resp = await fetch(url, options);
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    throw new Error(data.detail || `Error HTTP ${resp.status}`);
  }
  return data;
}

function navigateTo(section) {
  if (activeSection === "ej3" && section !== "ej3") stopEj3Auto();
  if (activeSection === "ej4" && section !== "ej4") stopEj4Animator();
  activeSection = section;
  document.querySelectorAll(".sidebar .nav-link").forEach(a => {
    a.classList.toggle("active", a.dataset.target === section);
  });
  document.querySelectorAll(".section-view").forEach(s => {
    s.classList.toggle("active", s.id === `sec-${section}`);
  });
  document.getElementById("topbar-title").textContent = SECTION_TITLES[section] || "Panel";
  document.getElementById("sidebar").classList.remove("open");

  if (section === "overview") loadOverview();
  if (section === "ej1") loadEj1();
  if (section === "ej2") loadEj2();
  if (section === "ej3") loadEj3();
  if (section === "ej4") loadEj4();
  if (section === "tests") loadTests();
  if (section === "deliverables") loadDeliverables();
}

/* ---- SEGUIMIENTO DE TRABAJOS EN SEGUNDO PLANO ---- */
function trackJob(jobId, title, onDone) {
  currentJobId = jobId;
  const card = document.getElementById("global-job-card");
  card.classList.remove("d-none");
  document.getElementById("job-title").textContent = title;
  document.getElementById("job-spinner").classList.remove("d-none");
  if (jobTimer) clearInterval(jobTimer);

  const poll = async () => {
    try {
      const jb = await apiFetch(`/api/jobs/${jobId}`);
      document.getElementById("job-pct").textContent = `${jb.progress}%`;
      document.getElementById("job-bar").style.width = `${jb.progress}%`;
      document.getElementById("job-logs").textContent = (jb.logs || []).slice(-30).join("\n");
      const box = document.getElementById("job-logs");
      box.scrollTop = box.scrollHeight;

      if (jb.status === "completed" || jb.status === "failed") {
        clearInterval(jobTimer);
        jobTimer = null;
        document.getElementById("job-spinner").classList.add("d-none");
        if (jb.status === "completed") {
          showToast(jb.message || "Tarea completada", "success");
          if (onDone) onDone(jb);
        } else {
          showToast(jb.message || "Error en la tarea", "error");
        }
      }
    } catch (err) {
      clearInterval(jobTimer);
    }
  };
  poll();
  jobTimer = setInterval(poll, 900);
}

/* ---- 1. PANEL PRINCIPAL ---- */
async function loadOverview() {
  try {
    const ov = await apiFetch("/api/overview");
    document.getElementById("ov-exercises").textContent = ov.total_exercises;
    document.getElementById("ov-executed-sub").textContent = `Con resultados: ${ov.exercises_with_results}/4 · Validados: ${ov.tests_executed_in_center}/4`;
    document.getElementById("ov-models").textContent = `${ov.models_ready_count}/4`;
    document.getElementById("ov-images").textContent = ov.total_test_images;
    document.getElementById("ov-images-sub").textContent = `${ov.ej1_scenes_count} escenas Ej1 · ${ov.ej2_cutouts_count} recortes Ej2`;
    document.getElementById("ov-accuracy").textContent = `${ov.average_accuracy_pct}%`;
    document.getElementById("ov-classifications").textContent = `Clasificaciones acumuladas: ${ov.total_classifications}`;

    const fogUp = ov.edge_fog_processes.fog_server.running;
    const topBadge = document.getElementById("top-fog-badge");
    topBadge.className = `badge ${fogUp ? "text-bg-success" : "text-bg-secondary"}`;
    topBadge.innerHTML = `<i class="bi bi-circle-fill me-1"></i> Fog: ${fogUp ? "EN LÍNEA" : "DETENIDO"}`;

    const stList = document.getElementById("ov-status-list");
    const ms = ov.models_status;
    const pr = ov.edge_fog_processes;
    stList.innerHTML = `
      <li class="list-group-item bg-transparent text-light d-flex justify-content-between px-0"><span>Modelo CNN Keras / INT8</span><span class="badge ${ms.ej2_int8 ? "text-bg-success" : "text-bg-warning"}">${ms.ej2_int8 ? "Listo" : "Pendiente"}</span></li>
      <li class="list-group-item bg-transparent text-light d-flex justify-content-between px-0"><span>Modelo TinyML (PC)</span><span class="badge ${ms.ej3_tinyml ? "text-bg-success" : "text-bg-warning"}">${ms.ej3_tinyml ? "Listo" : "Pendiente"}</span></li>
      <li class="list-group-item bg-transparent text-light d-flex justify-content-between px-0"><span>Nodo Edge Visual</span><span class="badge ${pr.edge_visual.running ? "text-bg-success" : "text-bg-secondary"}">${pr.edge_visual.running ? "Activo" : "Detenido"}</span></li>
      <li class="list-group-item bg-transparent text-light d-flex justify-content-between px-0"><span>Nodo Edge Movimiento</span><span class="badge ${pr.edge_motion.running ? "text-bg-success" : "text-bg-secondary"}">${pr.edge_motion.running ? "Activo" : "Detenido"}</span></li>
      <li class="list-group-item bg-transparent text-light d-flex justify-content-between px-0"><span>Servidor Fog (SQLite)</span><span class="badge ${fogUp ? "text-bg-success" : "text-bg-secondary"}">${fogUp ? "En línea" : "Detenido"}</span></li>
    `;

    const ab = ov.accuracy_breakdown;
    Plotly.newPlot("plot-overview-acc", [{
      x: ["Ej.1 Config A", "Ej.1 Config B", "Ej.2 TFLite INT8", "Ej.3 TinyML (PC)"],
      y: [ab.ej1_config_a, ab.ej1_config_b, ab.ej2_int8, ab.ej3_tinyml],
      type: "bar",
      text: [`${ab.ej1_config_a}%`, `${ab.ej1_config_b}%`, `${ab.ej2_int8}%`, `${ab.ej3_tinyml}%`],
      textposition: "auto",
      marker: { color: ["#f59e0b", "#10b981", "#2563eb", "#38bdf8"] }
    }], {
      ...PLOT_LAYOUT_BASE,
      yaxis: { title: "Exactitud (%)", range: [0, 112], gridcolor: "#1e293b" }
    }, { responsive: true });

    const tbody = document.getElementById("ov-activity-tbody");
    tbody.innerHTML = ov.recent_activity.map(a => `
      <tr>
        <td class="text-secondary">${a.timestamp.slice(11, 19)}</td>
        <td><span class="badge text-bg-dark border border-secondary">${a.module.toUpperCase()}</span></td>
        <td>${a.action}</td>
        <td><span class="badge ${a.status === "success" ? "text-bg-success" : a.status === "error" ? "text-bg-danger" : "text-bg-warning"}">${a.status}</span></td>
        <td class="text-secondary">${a.detail}</td>
      </tr>
    `).join("") || `<tr><td colspan="5" class="text-center text-secondary">Sin actividad registrada aún</td></tr>`;
  } catch (err) {
    showToast(err.message, "error");
  }
}

/* ---- 2. EJERCICIO 1 – OPENCV ---- */
async function loadEj1() {
  const data = await apiFetch("/api/ej1/state");
  const sel = document.getElementById("ej1-scene-select");
  const prev = sel.value;
  sel.innerHTML = `<option value="ALL">TODAS las 12 escenas (48 estados)</option>` +
    data.scenes.map(s => `<option value="${s.id}">${s.name} [${s.category}]</option>`).join("");
  if (prev && Array.from(sel.options).some(o => o.value === prev)) sel.value = prev;

  if (data.summary) {
    document.getElementById("ej1-acc-badge").textContent =
      `Config A: ${data.summary.accuracy_a_pct}% (${data.summary.correct_a}/48) | Config B: ${data.summary.accuracy_b_pct}% (${data.summary.correct_b}/48)`;
    const cb = data.summary.category_breakdown;
    Plotly.newPlot("plot-ej1-comp", [
      {
        name: "Config. A (Baseline)",
        x: ["Total", "Frontales", "Oblicuas", "Iluminación"],
        y: [data.summary.accuracy_a_pct, cb.frontal.a / 16 * 100, cb.oblicua.a / 16 * 100, cb.iluminacion.a / 16 * 100],
        type: "bar", marker: { color: "#f59e0b" }
      },
      {
        name: "Config. B (Homografía+CLAHE)",
        x: ["Total", "Frontales", "Oblicuas", "Iluminación"],
        y: [data.summary.accuracy_b_pct, cb.frontal.b / 16 * 100, cb.oblicua.b / 16 * 100, cb.iluminacion.b / 16 * 100],
        type: "bar", marker: { color: "#10b981" }
      }
    ], { ...PLOT_LAYOUT_BASE, barmode: "group", yaxis: { title: "Aciertos (%)", range: [0, 112], gridcolor: "#1e293b" } }, { responsive: true });
  }
  renderEj1Table(data.detail_48 || []);
}

function renderEj1Table(rows) {
  const tbody = document.getElementById("ej1-results-tbody");
  tbody.innerHTML = rows.map(r => `
    <tr>
      <td>${r.archivo}</td>
      <td><strong>${r.puesto}</strong></td>
      <td><span class="state-pill pill-${r.estado_esperado}">${r.estado_esperado}</span></td>
      <td><span class="state-pill pill-${r.detectado_config_a}">${r.detectado_config_a}</span></td>
      <td><span class="state-pill pill-${r.detectado_config_b}">${r.detectado_config_b}</span></td>
    </tr>
  `).join("");
}

/* ---- 3. EJERCICIO 2 – TENSORFLOW ---- */
async function loadEj2() {
  const data = await apiFetch("/api/ej2/status");
  ej2Cache = data;
  document.getElementById("ej2-total-imgs").textContent = data.total_images;

  const cc = document.getElementById("ej2-class-counts");
  cc.innerHTML = Object.entries(data.counts_by_class).map(([cls, n]) =>
    `<span class="state-pill pill-${cls}">${cls}: ${n} imágenes</span>`
  ).join("") + `<span class="badge text-bg-dark border border-success">Anti-fuga: ${data.leakage_checks?.leakage_free_verified ? "0 solapamientos SHA-256" : "Pendiente"}</span>`;

  const gal = document.getElementById("ej2-samples-gallery");
  gal.innerHTML = "";
  for (const cls of data.classes) {
    (data.samples[cls] || []).slice(0, 3).forEach(s => {
      const img = document.createElement("img");
      img.src = s.url;
      img.className = "thumb-cutout";
      img.title = `Probar ${cls} (${s.session}/${s.name})`;
      img.onclick = () => predictEj2Sample(`${s.session}/${cls}/${s.name}`);
      gal.appendChild(img);
    });
  }

  const sum = data.summary || {};
  if (sum.history) {
    const ep = sum.history.accuracy.map((_, i) => i + 1);
    Plotly.newPlot("plot-ej2-acc", [
      { x: ep, y: sum.history.accuracy, name: "Train", mode: "lines+markers", line: { color: "#38bdf8" } },
      { x: ep, y: sum.history.val_accuracy, name: "Val (S3)", mode: "lines+markers", line: { color: "#10b981" } }
    ], { ...PLOT_LAYOUT_BASE, xaxis: { title: "Época", gridcolor: "#1e293b" }, yaxis: { title: "Accuracy", range: [0, 1.05], gridcolor: "#1e293b" } }, { responsive: true });

    Plotly.newPlot("plot-ej2-loss", [
      { x: ep, y: sum.history.loss, name: "Train Loss", mode: "lines+markers", line: { color: "#f59e0b" } },
      { x: ep, y: sum.history.val_loss, name: "Val Loss", mode: "lines+markers", line: { color: "#ef4444" } }
    ], { ...PLOT_LAYOUT_BASE, xaxis: { title: "Época", gridcolor: "#1e293b" }, yaxis: { title: "Loss", gridcolor: "#1e293b" } }, { responsive: true });
  }
  renderEj2Cm();

  const tbody = document.getElementById("ej2-comp-tbody");
  tbody.innerHTML = (sum.comparison || []).map(r => `
    <tr>
      <td><strong>${r.version_modelo}</strong></td>
      <td><code>${r.precision_datos}</code></td>
      <td>${r.tamano_kib} KiB</td>
      <td>${r.aciertos_pct_sintetico}%</td>
      <td>${r.inferencia_media_ms} ms</td>
      <td><span class="badge ${r.cumple_presupuesto_256kib_100ms ? "text-bg-success" : "text-bg-danger"}">${r.cumple_presupuesto_256kib_100ms ? "CUMPLE" : "NO CUMPLE"}</span></td>
    </tr>
  `).join("");
}

function renderEj2Cm() {
  const cms = ej2Cache?.summary?.confusion_matrices;
  if (!cms) return;
  const key = document.getElementById("ej2-cm-select").value;
  const mat = cms[key] || cms.tflite_int8;
  const shortLbl = ["LIBRE", "OCUPADO", "MANTEN."];
  Plotly.newPlot("plot-ej2-cm", [{
    z: mat,
    x: shortLbl,
    y: shortLbl,
    type: "heatmap",
    colorscale: "Blues",
    text: mat.map(r => r.map(String)),
    texttemplate: "%{text}",
    showscale: false
  }], { ...PLOT_LAYOUT_BASE, margin: { t: 18, r: 16, b: 48, l: 78 }, yaxis: { autorange: "reversed" } }, { responsive: true });
}

async function predictEj2Sample(samplePath) {
  try {
    const res = await apiFetch("/api/ej2/predict-sample", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ sample_path: samplePath })
    });
    renderEj2PredictBox(res);
  } catch (err) {
    showToast(err.message, "error");
  }
}

function renderEj2PredictBox(res) {
  const box = document.getElementById("ej2-predict-output");
  const rows = [
    ["Keras (.keras)", res.keras],
    ["TFLite float32", res.tflite_float32],
    ["TFLite INT8", res.tflite_int8]
  ];
  box.innerHTML = `
    <div class="d-flex align-items-center gap-2 mb-2">
      <img src="${res.image_url}" style="width:52px;height:52px;border-radius:6px;border:1px solid #38bdf8;" />
      <div>
        <div class="fw-bold text-info">Resultado TFLite INT8: <span class="state-pill pill-${res.tflite_int8.predicted_class}">${res.tflite_int8.predicted_class}</span></div>
        <div class="text-secondary">Probabilidades: LIBRE ${res.tflite_int8.probabilities.LIBRE}% · OCUPADO ${res.tflite_int8.probabilities.OCUPADO}% · MANTEN. ${res.tflite_int8.probabilities.MANTENIMIENTO}%</div>
      </div>
    </div>
    ${rows.map(([lbl, d]) => `<div class="d-flex justify-content-between border-top border-secondary pt-1"><span>${lbl}</span><span><strong>${d.predicted_class}</strong> (${d.confidence_pct}% · ${d.latency_ms} ms)</span></div>`).join("")}
  `;
}

/* ---- 4. EJERCICIO 3 – TINYML ---- */
async function loadEj3() {
  const data = await apiFetch("/api/ej3/status");
  ej3Cache = data;
  const sel = document.getElementById("ej3-window-select");
  const prev = sel.value;
  sel.innerHTML = (data.test_windows || []).map(w => `<option value="${w.window_id}">${w.window_id} (${w.label})</option>`).join("");
  if (prev && Array.from(sel.options).some(o => o.value === prev)) sel.value = prev;

  if (sel.value) {
    await predictEj3Window(sel.value, false);
  } else if (data.sample_signals) {
    const first = Object.values(data.sample_signals)[0];
    if (first) {
      plotEj3Wave(first, "Muestra inicial");
      drawEj3Board3D(first.ax[0], first.ay[0], first.az[0], "Reposo horizontal", 1, first.ax.length);
    }
  }

  const m = data.metrics;
  if (m?.confusion_matrix) {
    const cm = m.confusion_matrix;
    Plotly.newPlot("plot-ej3-cm", [{
      z: cm.matrix,
      x: ["Reposo", "Inclin.", "Oscil."],
      y: ["Reposo", "Inclin.", "Oscil."],
      type: "heatmap",
      colorscale: "Greens",
      text: cm.matrix.map(r => r.map(String)),
      texttemplate: "%{text}",
      showscale: false
    }], { ...PLOT_LAYOUT_BASE, margin: { t: 18, r: 14, b: 44, l: 64 }, yaxis: { autorange: "reversed" } }, { responsive: true });
    document.getElementById("ej3-summary-meta").innerHTML =
      `Modelo: <code>${m.tflite_file}</code> (${m.tflite_size_kib} KiB) · Exactitud PC (sint.): <strong>${m.test_accuracy_pct_synthetic}%</strong> · Latencia PC: <strong>${m.pc_mean_inference_ms} ms</strong>`;
  }

  document.getElementById("ej3-preds-tbody").innerHTML = (data.test_predictions || []).slice(0, 30).map(r => `
    <tr>
      <td><code>${r.window_id}</code></td>
      <td>${r.real_sintetico}</td>
      <td><strong>${r.predicho_tflite_int8}</strong></td>
      <td>${(r.confianza * 100).toFixed(1)}%</td>
      <td>${r.inferencia_pc_ms} ms</td>
      <td><span class="badge ${r.acierto ? "text-bg-success" : "text-bg-danger"}">${r.acierto ? "OK" : "ERR"}</span></td>
    </tr>
  `).join("");
}

function plotEj3Wave(wf, title) {
  Plotly.newPlot("plot-ej3-xyz", [
    { x: wf.t_ms, y: wf.ax, name: "Eje X (g)", mode: "lines", line: { color: "#38bdf8", width: 2 } },
    { x: wf.t_ms, y: wf.ay, name: "Eje Y (g)", mode: "lines", line: { color: "#f59e0b", width: 2 } },
    { x: wf.t_ms, y: wf.az, name: "Eje Z (g)", mode: "lines", line: { color: "#10b981", width: 2 } }
  ], { ...PLOT_LAYOUT_BASE, title: { text: title, font: { size: 12 } }, xaxis: { title: "Tiempo (ms)", gridcolor: "#1e293b" }, yaxis: { title: "Aceleración (g)", gridcolor: "#1e293b" } }, { responsive: true });
}

function drawEj3Board3D(ax, ay, az, predClass, sampleIdx, totalSamples) {
  const canvas = document.getElementById("ej3-board-canvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  // Calcular angulos fisicos reales a partir de las componentes (ax, ay, az) en g
  const pitchRad = Math.atan2(ax, Math.sqrt(ay * ay + az * az));
  const rollRad = Math.atan2(ay, az);
  const magG = Math.sqrt(ax * ax + ay * ay + az * az);
  const pitchDeg = (pitchRad * 180) / Math.PI;
  const rollDeg = (rollRad * 180) / Math.PI;

  const tel = document.getElementById("ej3-telemetry-line");
  if (tel) {
    tel.innerHTML = `
      <span>Pitch: <strong class="text-info">${pitchDeg.toFixed(1)}°</strong></span>
      <span>Roll: <strong class="text-warning">${rollDeg.toFixed(1)}°</strong></span>
      <span>|a|: <strong class="text-success">${magG.toFixed(2)} g</strong></span>
      <span>Muestra: <strong>${sampleIdx}/${totalSamples}</strong></span>
    `;
  }

  // Suelo cuadriculado de referencia
  ctx.strokeStyle = "rgba(56, 189, 248, 0.10)";
  ctx.lineWidth = 1;
  for (let gx = 40; gx < W; gx += 36) {
    ctx.beginPath(); ctx.moveTo(gx, H - 14); ctx.lineTo(W / 2 + (gx - W / 2) * 0.55, 40); ctx.stroke();
  }
  for (let gy = 55; gy <= H - 15; gy += 32) {
    ctx.beginPath(); ctx.moveTo(25, gy); ctx.lineTo(W - 25, gy); ctx.stroke();
  }

  // Proyeccion 3D (Rx(roll + vista isometrica) * Ry(pitch))
  const viewTilt = 0.48; // ~27.5 grados de elevacion de camara
  const rx = rollRad + viewTilt;
  const ry = -pitchRad;
  const cosX = Math.cos(rx), sinX = Math.sin(rx);
  const cosY = Math.cos(ry), sinY = Math.sin(ry);
  // Desplazamiento dinamico sutil por aceleracion lateral durante oscilacion
  const shakeX = Math.max(-28, Math.min(28, ax * 16));
  const shakeY = Math.max(-16, Math.min(16, (az - 1.0) * 14));

  function proj(x, y, z) {
    // Rotar en Y (pitch), luego en X (roll + camara)
    const x1 = x * cosY + z * sinY;
    const z1 = -x * sinY + z * cosY;
    const y2 = y * cosX - z1 * sinX;
    const z2 = y * sinX + z1 * cosX;
    const dist = 420;
    const f = dist / (dist + z2);
    return [W / 2 + shakeX + x1 * f, H / 2 + 8 + shakeY + y2 * f, z2];
  }

  // Geometria de la placa Nano 33 BLE Sense Rev2 (170 x 80 x 8 px)
  const hw = 95, hh = 42, th = 6;
  const topPts = [proj(-hw, -hh, -th), proj(hw, -hh, -th), proj(hw, hh, -th), proj(-hw, hh, -th)];
  const botPts = [proj(-hw, -hh, th), proj(hw, -hh, th), proj(hw, hh, th), proj(-hw, hh, th)];

  // Sombra proyectada en la mesa
  ctx.fillStyle = "rgba(0, 0, 0, 0.38)";
  ctx.beginPath();
  botPts.forEach((p, idx) => idx === 0 ? ctx.moveTo(p[0], p[1] + 24) : ctx.lineTo(p[0], p[1] + 24));
  ctx.closePath();
  ctx.fill();

  // Borde/grosor lateral de la PCB
  ctx.fillStyle = "#0f3b5f";
  for (let e = 0; e < 4; e++) {
    const n = (e + 1) % 4;
    ctx.beginPath();
    ctx.moveTo(topPts[e][0], topPts[e][1]);
    ctx.lineTo(topPts[n][0], topPts[n][1]);
    ctx.lineTo(botPts[n][0], botPts[n][1]);
    ctx.lineTo(botPts[e][0], botPts[e][1]);
    ctx.closePath();
    ctx.fill();
  }

  // Cara superior de la PCB
  const clsColor = predClass === "Reposo horizontal" ? "#10b981" : predClass === "Inclinacion sostenida" ? "#f59e0b" : "#ef4444";
  ctx.fillStyle = "#0f4c75";
  ctx.strokeStyle = clsColor;
  ctx.lineWidth = 2.4;
  ctx.beginPath();
  topPts.forEach((p, idx) => idx === 0 ? ctx.moveTo(p[0], p[1]) : ctx.lineTo(p[0], p[1]));
  ctx.closePath();
  ctx.fill();
  ctx.stroke();

  // Conector USB metalico (borde izquierdo)
  const usb = [proj(-hw - 8, -14, -th - 3), proj(-hw + 14, -14, -th - 3), proj(-hw + 14, 14, -th - 3), proj(-hw - 8, 14, -th - 3)];
  ctx.fillStyle = "#cbd5e1";
  ctx.beginPath();
  usb.forEach((p, idx) => idx === 0 ? ctx.moveTo(p[0], p[1]) : ctx.lineTo(p[0], p[1]));
  ctx.closePath();
  ctx.fill();

  // Chip IMU BMI270 + nRF52840 en el centro
  const chip = [proj(-18, -14, -th - 2), proj(18, -14, -th - 2), proj(18, 14, -th - 2), proj(-18, 14, -th - 2)];
  ctx.fillStyle = "#1e293b";
  ctx.strokeStyle = "#64748b";
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  chip.forEach((p, idx) => idx === 0 ? ctx.moveTo(p[0], p[1]) : ctx.lineTo(p[0], p[1]));
  ctx.closePath();
  ctx.fill();
  ctx.stroke();

  // Pines laterales dorados
  ctx.fillStyle = "#fbbf24";
  for (let px = -76; px <= 76; px += 12) {
    const pTop = proj(px, -hh + 5, -th - 1);
    const pBot = proj(px, hh - 5, -th - 1);
    ctx.beginPath(); ctx.arc(pTop[0], pTop[1], 2.2, 0, Math.PI * 2); ctx.fill();
    ctx.beginPath(); ctx.arc(pBot[0], pBot[1], 2.2, 0, Math.PI * 2); ctx.fill();
  }

  // LED indicador de estado detectado
  const ledPos = proj(hw - 18, -hh + 14, -th - 2);
  ctx.fillStyle = clsColor;
  ctx.shadowColor = clsColor;
  ctx.shadowBlur = 12;
  ctx.beginPath(); ctx.arc(ledPos[0], ledPos[1], 5, 0, Math.PI * 2); ctx.fill();
  ctx.shadowBlur = 0;

  // Etiqueta sobre el canvas
  ctx.fillStyle = "#e2e8f0";
  ctx.font = "bold 12px Segoe UI, Arial";
  ctx.fillText("Nano 33 BLE Rev2 (Sim. Física BMI270)", 12, 20);
  ctx.fillStyle = clsColor;
  ctx.font = "bold 13px Segoe UI, Arial";
  ctx.fillText(predClass || "Listo", 12, 38);
}

function animateEj3Window(res, onFinished) {
  if (ej3AnimTimer) {
    clearInterval(ej3AnimTimer);
    ej3AnimTimer = null;
  }
  const wf = res.waveform;
  const total = wf.t_ms.length;
  let k = 0;

  // Inicializar grafica progresiva vacia o con trazo tenue de fondo
  Plotly.newPlot("plot-ej3-xyz", [
    { x: [wf.t_ms[0]], y: [wf.ax[0]], name: "Eje X (g)", mode: "lines", line: { color: "#38bdf8", width: 2.3 } },
    { x: [wf.t_ms[0]], y: [wf.ay[0]], name: "Eje Y (g)", mode: "lines", line: { color: "#f59e0b", width: 2.3 } },
    { x: [wf.t_ms[0]], y: [wf.az[0]], name: "Eje Z (g)", mode: "lines", line: { color: "#10b981", width: 2.3 } }
  ], {
    ...PLOT_LAYOUT_BASE,
    title: { text: `Ventana ${res.window_id} | Predicho: ${res.predicted_class}`, font: { size: 12 } },
    xaxis: { title: "Tiempo (ms)", range: [0, 1000], gridcolor: "#1e293b" },
    yaxis: { title: "Aceleración (g)", range: [-1.4, 1.8], gridcolor: "#1e293b" }
  }, { responsive: true });

  ej3AnimTimer = setInterval(() => {
    if (k >= total) {
      clearInterval(ej3AnimTimer);
      ej3AnimTimer = null;
      if (onFinished) onFinished();
      return;
    }
    drawEj3Board3D(wf.ax[k], wf.ay[k], wf.az[k], res.predicted_class, k + 1, total);
    // Actualizar grafica cada 2 muestras (25 fps fluidos) o al final
    if (k % 2 === 0 || k === total - 1) {
      const end = k + 1;
      Plotly.restyle("plot-ej3-xyz", {
        x: [wf.t_ms.slice(0, end), wf.t_ms.slice(0, end), wf.t_ms.slice(0, end)],
        y: [wf.ax.slice(0, end), wf.ay.slice(0, end), wf.az.slice(0, end)]
      });
    }
    k++;
  }, 24);
}

async function predictEj3Window(wid, withAnimation = true) {
  try {
    const res = await apiFetch("/api/ej3/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ window_id: wid })
    });
    document.getElementById("ej3-pred-box").innerHTML = `
      <div class="d-flex justify-content-between flex-wrap">
        <span><strong class="text-info">Predicción TinyML (PC):</strong> ${res.predicted_class} (${res.confidence_pct}%)</span>
        <span><strong>Referencia sintética:</strong> ${res.expected_synthetic} · <strong>Latencia PC:</strong> ${res.latency_pc_ms} ms</span>
      </div>
    `;
    if (withAnimation) {
      return await new Promise(resolve => animateEj3Window(res, () => resolve(res)));
    } else {
      plotEj3Wave(res.waveform, `Ventana ${res.window_id} | Predicho: ${res.predicted_class}`);
      const wf = res.waveform;
      drawEj3Board3D(wf.ax[0], wf.ay[0], wf.az[0], res.predicted_class, wf.ax.length, wf.ax.length);
      return res;
    }
  } catch (err) {
    showToast(err.message, "error");
    return null;
  }
}

function stopEj3Auto() {
  ej3AutoRunning = false;
  if (ej3AnimTimer) {
    clearInterval(ej3AnimTimer);
    ej3AnimTimer = null;
  }
  const bStart = document.getElementById("btn-ej3-auto");
  const bStop = document.getElementById("btn-ej3-auto-stop");
  const badge = document.getElementById("ej3-auto-badge");
  if (bStart) bStart.disabled = false;
  if (bStop) bStop.classList.add("d-none");
  if (badge) {
    badge.className = "badge text-bg-secondary";
    badge.textContent = "Detenido";
  }
}

async function startEj3AutoTest() {
  if (!ej3Cache?.test_windows?.length) {
    return showToast("No hay ventanas de prueba disponibles.", "warning");
  }
  if (ej3AutoRunning) return;
  ej3AutoRunning = true;
  document.getElementById("btn-ej3-auto").disabled = true;
  document.getElementById("btn-ej3-auto-stop").classList.remove("d-none");
  const badge = document.getElementById("ej3-auto-badge");
  badge.className = "badge text-bg-success";
  badge.textContent = "PRUEBA AUTOMÁTICA EN VIVO";

  // Intercalar ventanas de las 3 clases (Reposo, Inclinacion, Oscilacion) para ver el cambio real
  const byLbl = { "Reposo horizontal": [], "Inclinacion sostenida": [], "Oscilacion": [] };
  for (const w of ej3Cache.test_windows) {
    if (byLbl[w.label]) byLbl[w.label].push(w);
  }
  const sequence = [];
  for (let i = 0; i < 4; i++) {
    for (const lbl of ["Reposo horizontal", "Inclinacion sostenida", "Oscilacion"]) {
      if (byLbl[lbl][i]) sequence.push(byLbl[lbl][i]);
    }
  }

  let tested = 0, hits = 0;
  for (const item of sequence) {
    if (!ej3AutoRunning) break;
    document.getElementById("ej3-window-select").value = item.window_id;
    const res = await predictEj3Window(item.window_id, true);
    if (!ej3AutoRunning || !res) break;
    tested++;
    if (res.predicted_class === res.expected_synthetic) hits++;
    const acc = ((hits / tested) * 100).toFixed(1);
    document.getElementById("ej3-auto-score").innerHTML = `
      <div class="d-flex justify-content-between align-items-center flex-wrap">
        <span><strong>Progreso automático:</strong> ${tested}/${sequence.length} ventanas</span>
        <span><strong>Aciertos en vivo:</strong> <span class="text-success fw-bold">${hits}/${tested} (${acc}%)</span></span>
      </div>
    `;
    await new Promise(r => setTimeout(r, 300));
  }
  if (ej3AutoRunning) {
    showToast(`Prueba automática finalizada: ${hits}/${tested} aciertos en vivo.`, "success");
    stopEj3Auto();
    badge.className = "badge text-bg-info";
    badge.textContent = `Completado (${hits}/${tested})`;
  }
}

/* ---- 5. EJERCICIO 4 – EDGE & FOG (CON ANIMACIÓN EN VIVO) ---- */
function ej4ColorForResult(res) {
  if (res === "LIBRE" || res === "Reposo horizontal") return "#10b981";
  if (res === "OCUPADO" || res === "Oscilacion") return "#ef4444";
  if (res === "MANTENIMIENTO" || res === "Inclinacion sostenida") return "#f59e0b";
  return "#94a3b8";
}

function spawnEj4Packet(kind, source, label, color) {
  // kind: "event" | "ack" | "dup" | "queue_hold" | "db_write"
  ej4Packets.push({
    kind,
    source, // "visual" | "motion"
    label: label || "",
    color: color || "#38bdf8",
    t: 0.0,
    speed: kind === "ack" ? 0.018 : kind === "dup" ? 0.013 : 0.013,
    bounced: false,
  });
  if (ej4Packets.length > 45) ej4Packets = ej4Packets.slice(-45);
}

function startEj4Animator() {
  if (ej4RafId !== null) return;
  const loop = () => {
    if (activeSection !== "ej4") {
      ej4RafId = null;
      return;
    }
    renderEj4Canvas();
    ej4RafId = requestAnimationFrame(loop);
  };
  ej4RafId = requestAnimationFrame(loop);
}

function stopEj4Animator() {
  if (ej4RafId !== null) {
    cancelAnimationFrame(ej4RafId);
    ej4RafId = null;
  }
}

function drawRoundedBox(ctx, x, y, w, h, r, fill, stroke, lw = 2) {
  ctx.beginPath();
  ctx.roundRect(x, y, w, h, r);
  ctx.fillStyle = fill;
  ctx.fill();
  if (stroke) {
    ctx.lineWidth = lw;
    ctx.strokeStyle = stroke;
    ctx.stroke();
  }
}

function renderEj4Canvas() {
  const canvas = document.getElementById("ej4-flow-canvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  const nowSec = performance.now() / 1000.0;
  ctx.clearRect(0, 0, W, H);

  // Fondo cuadriculado sutil
  ctx.fillStyle = "#080c16";
  ctx.fillRect(0, 0, W, H);
  ctx.strokeStyle = "rgba(35, 49, 77, 0.35)";
  ctx.lineWidth = 1;
  for (let gx = 0; gx < W; gx += 40) {
    ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, H); ctx.stroke();
  }
  for (let gy = 0; gy < H; gy += 40) {
    ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(W, gy); ctx.stroke();
  }

  const snap = ej4LatestSnap;
  const fogUp = !!snap?.processes?.fog_server?.running;
  const visUp = !!snap?.processes?.edge_visual?.running;
  const motUp = !!snap?.processes?.edge_motion?.running;
  const outActive = !!snap?.outage?.active;
  const remS = snap?.outage?.remaining_s || 0;
  const pendVis = snap?.queues?.visual?.pending || 0;
  const pendMot = snap?.queues?.motion?.pending || 0;
  const uniques = snap?.fog_state?.total_unique_events || 0;
  const dups = snap?.fog_state?.duplicate_attempts_blocked || 0;
  const meanMs = snap?.queues?.mean_latency_ms || 0;

  if (ej4ShieldFlash > 0) ej4ShieldFlash = Math.max(0, ej4ShieldFlash - 0.013);
  if (ej4DbFlash > 0) ej4DbFlash = Math.max(0, ej4DbFlash - 0.018);
  if (ej4RecoveryFlash > 0) ej4RecoveryFlash = Math.max(0, ej4RecoveryFlash - 0.01);

  // Coordenadas clave
  const visOut = { x: 285, y: 78 };
  const motOut = { x: 285, y: 214 };
  const fogInTop = { x: 525, y: 118 };
  const fogInBot = { x: 525, y: 174 };
  const fogOutTop = { x: 765, y: 112 };
  const fogOutBot = { x: 765, y: 180 };
  const dbIn = { x: 845, y: 78 };
  const boardIn = { x: 845, y: 214 };

  // 1. DIBUJAR ENLACES EDGE -> FOG
  const drawConduit = (p0, p1, active, broken, labelColor) => {
    ctx.save();
    ctx.beginPath();
    const cx = (p0.x + p1.x) / 2;
    ctx.moveTo(p0.x, p0.y);
    ctx.bezierCurveTo(cx, p0.y, cx, p1.y, p1.x, p1.y);
    if (broken) {
      ctx.setLineDash([8, 8]);
      ctx.lineDashOffset = -nowSec * 25;
      ctx.strokeStyle = "rgba(239, 68, 68, 0.75)";
      ctx.lineWidth = 3;
    } else if (active) {
      ctx.strokeStyle = labelColor;
      ctx.lineWidth = 3.2;
      ctx.shadowColor = labelColor;
      ctx.shadowBlur = 8;
    } else {
      ctx.setLineDash([5, 6]);
      ctx.strokeStyle = "rgba(100, 116, 139, 0.45)";
      ctx.lineWidth = 2;
    }
    ctx.stroke();
    ctx.restore();
  };

  drawConduit(visOut, fogInTop, fogUp && (visUp || ej4Packets.some(p => p.source === "visual")), !fogUp, "rgba(16, 185, 129, 0.65)");
  drawConduit(motOut, fogInBot, fogUp && (motUp || ej4Packets.some(p => p.source === "motion")), !fogUp, "rgba(56, 189, 248, 0.65)");
  drawConduit(fogOutTop, dbIn, fogUp, false, "rgba(59, 130, 246, 0.65)");
  drawConduit(fogOutBot, boardIn, fogUp, false, "rgba(168, 85, 247, 0.65)");

  // Etiquetas sutiles de protocolo en zonas libres del diagrama
  ctx.save();
  ctx.fillStyle = "#64748b";
  ctx.font = "10.5px Consolas, monospace";
  ctx.textAlign = "center";
  ctx.fillText("POST /events (HTTP + JSON UUID)", 405, 34);
  ctx.fillText(fogUp ? "Canal bidireccional con ACK 200" : "Sin enlace Fog · Persistencia local Edge", 405, 266);
  ctx.restore();

  // Flujo continuo sutil de pulso cuando el enlace esta activo
  if (fogUp) {
    const pulseT = (nowSec * 0.55) % 1.0;
    if (visUp) {
      const pt = evalBezier(visOut, fogInTop, pulseT);
      ctx.fillStyle = "rgba(16, 185, 129, 0.55)";
      ctx.beginPath(); ctx.arc(pt.x, pt.y, 4, 0, Math.PI * 2); ctx.fill();
    }
    if (motUp) {
      const pt = evalBezier(motOut, fogInBot, (pulseT + 0.4) % 1.0);
      ctx.fillStyle = "rgba(56, 189, 248, 0.55)";
      ctx.beginPath(); ctx.arc(pt.x, pt.y, 4, 0, Math.PI * 2); ctx.fill();
    }
  }

  // 2. ACTUALIZAR Y DIBUJAR PAQUETES ANIMADOS REALES
  const nextPackets = [];
  for (const pk of ej4Packets) {
    pk.t += pk.speed;
    if (pk.kind === "event") {
      if (pk.t >= 1.0) {
        ej4DbFlash = 1.0;
        spawnEj4Packet("ack", pk.source, "ACK 200", "#38bdf8");
        spawnEj4Packet("db_write", pk.source, "", pk.color);
        continue;
      }
      const p0 = pk.source === "visual" ? visOut : motOut;
      const p1 = pk.source === "visual" ? fogInTop : fogInBot;
      const pos = evalBezier(p0, p1, pk.t);
      drawPacketChip(ctx, pos.x, pos.y, pk.label, pk.color);
      nextPackets.push(pk);
    } else if (pk.kind === "ack") {
      if (pk.t >= 1.0) continue;
      const p0 = pk.source === "visual" ? fogInTop : fogInBot;
      const p1 = pk.source === "visual" ? visOut : motOut;
      const pos = evalBezier(p0, p1, pk.t);
      ctx.fillStyle = "#38bdf8";
      ctx.beginPath(); ctx.arc(pos.x, pos.y, 5, 0, Math.PI * 2); ctx.fill();
      ctx.font = "bold 10px Consolas, monospace";
      ctx.fillText("ACK", pos.x - 10, pos.y - 9);
      nextPackets.push(pk);
    } else if (pk.kind === "queue_hold") {
      // Paquete que llega hasta la barrera de corte y regresa a la cola local
      if (pk.t >= 1.0) continue;
      const p0 = pk.source === "visual" ? visOut : motOut;
      const p1 = pk.source === "visual" ? fogInTop : fogInBot;
      const prog = pk.t < 0.45 ? pk.t : (0.9 - pk.t);
      const pos = evalBezier(p0, p1, Math.max(0.02, prog));
      drawPacketChip(ctx, pos.x, pos.y, "COLA SQLITE", "#f59e0b");
      nextPackets.push(pk);
    } else if (pk.kind === "dup") {
      if (pk.t >= 1.0) continue;
      const p0 = pk.source === "visual" ? visOut : motOut;
      const p1 = pk.source === "visual" ? fogInTop : fogInBot;
      if (!pk.bounced && pk.t >= 0.85) {
        pk.bounced = true;
        ej4ShieldFlash = 1.0;
      }
      const prog = pk.bounced ? Math.max(0.05, 0.85 - (pk.t - 0.85) * 3.5) : pk.t;
      const pos = evalBezier(p0, p1, prog);
      drawPacketChip(ctx, pos.x, pos.y, pk.bounced ? "BLOQUEADO!" : "DUP ID", "#ef4444");
      nextPackets.push(pk);
    } else if (pk.kind === "db_write") {
      if (pk.t >= 1.0) continue;
      const pos1 = evalBezier(fogOutTop, dbIn, pk.t);
      const pos2 = evalBezier(fogOutBot, boardIn, pk.t);
      ctx.fillStyle = pk.color;
      ctx.beginPath(); ctx.arc(pos1.x, pos1.y, 5, 0, Math.PI * 2); ctx.fill();
      ctx.beginPath(); ctx.arc(pos2.x, pos2.y, 5, 0, Math.PI * 2); ctx.fill();
      nextPackets.push(pk);
    }
  }
  ej4Packets = nextPackets;

  // 3. INDICADOR DE CORTE DE RED O ESCUDO DE RECUPERACIÓN EN MEDIO DEL ENLACE
  if (!fogUp) {
    const blink = 0.7 + 0.3 * Math.sin(nowSec * 6);
    drawRoundedBox(ctx, 342, 122, 136, 46, 10, `rgba(127, 29, 29, ${0.88 * blink})`, "#ef4444", 2);
    ctx.fillStyle = "#fecaca";
    ctx.font = "bold 11.5px Segoe UI, Arial";
    ctx.textAlign = "center";
    ctx.fillText(outActive ? `CORTE SIMULADO: ${remS}s` : "ENLACE CORTADO", 410, 142);
    ctx.font = "10.5px Segoe UI, Arial";
    ctx.fillText("Reteniendo en colas Edge", 410, 158);
    ctx.textAlign = "left";
  } else if (ej4RecoveryFlash > 0) {
    drawRoundedBox(ctx, 336, 125, 148, 38, 10, `rgba(6, 95, 70, ${ej4RecoveryFlash})`, "#10b981", 2);
    ctx.fillStyle = "#d1fae5";
    ctx.font = "bold 11px Segoe UI, Arial";
    ctx.textAlign = "center";
    ctx.fillText("RECUPERACIÓN AUTOMÁTICA", 410, 148);
    ctx.textAlign = "left";
  }

  // 4. NODOS EDGE (IZQUIERDA)
  drawEdgeNodeCard(ctx, 24, 20, 260, 114, "NODO EDGE VISUAL", "OpenCV + tarjetas_int8.tflite", visUp, pendVis, "#10b981", nowSec);
  drawEdgeNodeCard(ctx, 24, 156, 260, 114, "NODO EDGE MOVIMIENTO", "TinyML movimiento.tflite", motUp, pendMot, "#38bdf8", nowSec);

  // 5. NODO SERVIDOR FOG (CENTRO)
  const fogBorder = fogUp ? "#2563eb" : "#ef4444";
  drawRoundedBox(ctx, 525, 48, 240, 196, 14, "#131c2e", fogBorder, 2.4);
  // Escudo deduplicacion en el borde izquierdo de Fog
  const shCol = ej4ShieldFlash > 0 ? `rgba(245, 158, 11, ${0.4 + 0.6 * ej4ShieldFlash})` : "rgba(56, 189, 248, 0.25)";
  drawRoundedBox(ctx, 514, 78, 20, 136, 6, shCol, ej4ShieldFlash > 0 ? "#fbbf24" : "#38bdf8", 1.8);
  ctx.save();
  ctx.translate(524, 146);
  ctx.rotate(-Math.PI / 2);
  ctx.fillStyle = ej4ShieldFlash > 0 ? "#fef3c7" : "#bae6fd";
  ctx.font = "bold 9.5px Consolas, monospace";
  ctx.textAlign = "center";
  ctx.fillText("ESCUDO UUID", 0, 3);
  ctx.restore();

  // Contenido de Servidor Fog
  ctx.fillStyle = "#ffffff";
  ctx.font = "bold 14px Segoe UI, Arial";
  ctx.fillText("SERVIDOR FOG", 548, 78);
  ctx.fillStyle = fogUp ? "#34d399" : "#f87171";
  ctx.font = "bold 11px Segoe UI, Arial";
  ctx.fillText(fogUp ? "● EN LÍNEA (Puerto 8096)" : (outActive ? `● CORTE (${remS}s)` : "● DETENIDO"), 548, 97);

  ctx.fillStyle = "#94a3b8";
  ctx.font = "11.5px Segoe UI, Arial";
  ctx.fillText("FastAPI + Uvicorn + Dedup.", 548, 122);
  ctx.fillStyle = "#e2e8f0";
  ctx.font = "bold 12px Consolas, monospace";
  ctx.fillText(`Eventos únicos : ${uniques}`, 548, 154);
  ctx.fillStyle = "#fbbf24";
  ctx.fillText(`Dup. bloqueados: ${dups}`, 548, 174);
  ctx.fillStyle = "#38bdf8";
  ctx.fillText(`Latencia media : ${meanMs} ms`, 548, 194);
  if (ej4ShieldFlash > 0) {
    ctx.fillStyle = "#fbbf24";
    ctx.font = "bold 11px Segoe UI, Arial";
    ctx.fillText("¡DUPLICADO RECHAZADO!", 548, 222);
  }

  // 6. BASE DE DATOS SQLITE (ARRIBA DERECHA)
  const dbGlow = ej4DbFlash > 0 ? "#38bdf8" : "#3b82f6";
  drawRoundedBox(ctx, 845, 20, 250, 114, 14, "#131c2e", dbGlow, ej4DbFlash > 0 ? 3 : 2);
  ctx.fillStyle = "#93c5fd";
  ctx.font = "bold 13.5px Segoe UI, Arial";
  ctx.fillText("BASE DE DATOS SQLITE", 863, 48);
  ctx.fillStyle = "#94a3b8";
  ctx.font = "11.5px Consolas, monospace";
  ctx.fillText("fog_data.db (UNIQUE event_id)", 863, 68);
  drawRoundedBox(ctx, 863, 82, 214, 36, 8, "#0b1120", "#1e3a8a", 1.2);
  ctx.fillStyle = "#34d399";
  ctx.font = "bold 13px Consolas, monospace";
  ctx.fillText(`Filas persistidas: ${uniques}`, 876, 105);

  // 7. TABLERO P01..P04 + TINYML (ABAJO DERECHA)
  drawRoundedBox(ctx, 845, 156, 250, 114, 14, "#131c2e", "#8b5cf6", 2);
  ctx.fillStyle = "#ddd6fe";
  ctx.font = "bold 13px Segoe UI, Arial";
  ctx.fillText("TABLERO EN TIEMPO REAL", 863, 182);
  const stMap = snap?.fog_state?.stations || {};
  ["P01", "P02", "P03", "P04"].forEach((pid, idx) => {
    const bx = 863 + idx * 54;
    const res = stMap[pid]?.result || "SIN_SENAL";
    const col = ej4ColorForResult(res);
    drawRoundedBox(ctx, bx, 194, 48, 34, 6, "rgba(15,23,42,0.9)", col, 1.8);
    ctx.fillStyle = "#fff";
    ctx.font = "bold 10.5px Segoe UI, Arial";
    ctx.textAlign = "center";
    ctx.fillText(pid, bx + 24, 210);
    ctx.fillStyle = col;
    ctx.font = "bold 8.5px Segoe UI, Arial";
    ctx.fillText(res === "MANTENIMIENTO" ? "MANT." : res === "SIN_SENAL" ? "S/S" : res, bx + 24, 223);
  });
  ctx.textAlign = "left";
  const lm = snap?.fog_state?.latest_motion?.result || "Sin mov.";
  ctx.fillStyle = "#38bdf8";
  ctx.font = "11px Segoe UI, Arial";
  ctx.fillText(`TinyML: ${lm}`, 863, 252);
}

function evalBezier(p0, p1, t) {
  const cx = (p0.x + p1.x) / 2;
  const u = 1 - t;
  const x = u * u * u * p0.x + 3 * u * u * t * cx + 3 * u * t * t * cx + t * t * t * p1.x;
  const y = u * u * u * p0.y + 3 * u * u * t * p0.y + 3 * u * t * t * p1.y + t * t * t * p1.y;
  return { x, y };
}

function drawPacketChip(ctx, x, y, text, color) {
  ctx.save();
  ctx.font = "bold 10px Consolas, monospace";
  const w = Math.max(54, ctx.measureText(text).width + 14);
  drawRoundedBox(ctx, x - w / 2, y - 11, w, 22, 6, "#0b1120", color, 2);
  ctx.fillStyle = color;
  ctx.textAlign = "center";
  ctx.fillText(text, x, y + 3.5);
  ctx.restore();
}

function drawEdgeNodeCard(ctx, x, y, w, h, title, sub, isOn, pendingCount, accent, nowSec) {
  drawRoundedBox(ctx, x, y, w, h, 14, "#131c2e", isOn ? accent : "#334155", isOn ? 2.2 : 1.5);
  // LED indicador
  const pulse = isOn ? (0.65 + 0.35 * Math.sin(nowSec * 5)) : 1.0;
  ctx.fillStyle = isOn ? accent : "#64748b";
  ctx.globalAlpha = pulse;
  ctx.beginPath(); ctx.arc(x + 20, y + 24, 6, 0, Math.PI * 2); ctx.fill();
  ctx.globalAlpha = 1.0;

  ctx.fillStyle = "#f8fafc";
  ctx.font = "bold 12.5px Segoe UI, Arial";
  ctx.fillText(title, x + 34, y + 28);
  ctx.fillStyle = "#94a3b8";
  ctx.font = "11px Segoe UI, Arial";
  ctx.fillText(sub, x + 16, y + 48);

  // Barra visual de Cola Local SQLite
  drawRoundedBox(ctx, x + 16, y + 62, w - 32, 36, 8, "#090d16", pendingCount > 0 ? "#f59e0b" : "#1e293b", 1.4);
  ctx.fillStyle = pendingCount > 0 ? "#fbbf24" : "#94a3b8";
  ctx.font = "bold 11px Consolas, monospace";
  ctx.fillText(`Cola: ${pendingCount} pend.`, x + 24, y + 84);

  // Cuadraditos de eventos retenidos en la cola
  const blocks = Math.min(8, pendingCount);
  for (let b = 0; b < blocks; b++) {
    ctx.fillStyle = "#f59e0b";
    ctx.fillRect(x + w - 26 - b * 10, y + 72, 7, 16);
  }
}

async function loadEj4() {
  startEj4Animator();
  try {
    const snap = await apiFetch("/api/ej4/snapshot");
    const prevPendTotal = (ej4LatestSnap?.queues?.total_pending) || 0;
    const wasOutage = !!ej4LatestSnap?.outage?.active;
    ej4LatestSnap = snap;

    const pr = snap.processes;
    const out = snap.outage;
    const fg = snap.fog_state;
    const recent = snap.recent_events || [];

    // Detectar eventos nuevos reales para disparar animacion de paquetes
    const freshEvents = [];
    for (const ev of recent) {
      if (!ej4KnownIds.has(ev.event_id)) {
        ej4KnownIds.add(ev.event_id);
        freshEvents.push(ev);
      }
    }
    if (ej4LastDupCount === null) {
      // Primera carga: sincroniza estado actual sin spamear historial antiguo
    } else {
      freshEvents.slice(0, 6).reverse().forEach((ev, idx) => {
        setTimeout(() => {
          const src = ev.source.includes("visual") ? "visual" : "motion";
          const lbl = ev.station_code ? `${ev.station_code} ${ev.result}` : ev.result.split(" ")[0];
          spawnEj4Packet("event", src, lbl, ej4ColorForResult(ev.result));
        }, idx * 140);
      });
    }

    // Detectar incremento en cola local durante corte
    const pv = snap.queues.visual.pending;
    const pm = snap.queues.motion.pending;
    if (pv > ej4LastPendVis) spawnEj4Packet("queue_hold", "visual", "COLA", "#f59e0b");
    if (pm > ej4LastPendMot) spawnEj4Packet("queue_hold", "motion", "COLA", "#f59e0b");
    ej4LastPendVis = pv;
    ej4LastPendMot = pm;

    // Detectar recuperacion tras corte
    if ((wasOutage || prevPendTotal > 0) && snap.queues.total_pending === 0 && pr.fog_server.running) {
      ej4RecoveryFlash = 1.0;
    }

    // Detectar bloqueo real de duplicados
    if (ej4LastDupCount !== null && fg.duplicate_attempts_blocked > ej4LastDupCount) {
      spawnEj4Packet("dup", "visual", "DUP", "#ef4444");
    }
    ej4LastDupCount = fg.duplicate_attempts_blocked;

    const topBadge = document.getElementById("top-fog-badge");
    if (topBadge) {
      topBadge.className = `badge ${pr.fog_server.running ? "text-bg-success" : out.active ? "text-bg-danger" : "text-bg-secondary"}`;
      topBadge.innerHTML = `<i class="bi bi-circle-fill me-1"></i> Fog: ${pr.fog_server.running ? "EN LÍNEA" : out.active ? `CORTE (${out.remaining_s}s)` : "DETENIDO"}`;
    }
    document.getElementById("ej4-fog-st").innerHTML = pr.fog_server.running
      ? `<span class="text-success">EN LÍNEA</span>`
      : `<span class="text-danger">${out.active ? `CORTE (${out.remaining_s}s)` : "DETENIDO"}</span>`;
    document.getElementById("ej4-nodes-st").innerHTML =
      `Visual: <span class="${pr.edge_visual.running ? "text-success" : "text-secondary"}">${pr.edge_visual.running ? "ON" : "OFF"}</span> · Mov: <span class="${pr.edge_motion.running ? "text-success" : "text-secondary"}">${pr.edge_motion.running ? "ON" : "OFF"}</span>`;
    document.getElementById("ej4-queues-pend").textContent =
      `Colas -> Visual: ${snap.queues.visual.pending} | Mov.: ${snap.queues.motion.pending}`;
    document.getElementById("ej4-uniques").textContent = `${fg.total_unique_events} / ${fg.duplicate_attempts_blocked}`;
    document.getElementById("ej4-latency").textContent = `${snap.queues.mean_latency_ms} ms`;
    document.getElementById("ej4-recovery-ms").textContent = out.last_recovery_ms ? `Última recuperación: ${out.last_recovery_ms} ms` : "Sin corte reciente";

    const pill = document.getElementById("ej4-outage-pill");
    if (out.active) {
      pill.className = "ms-auto badge text-bg-danger";
      pill.textContent = `INTERRUPCIÓN ACTIVA: ${out.remaining_s}s restantes (encolando en Edge)`;
    } else if (pr.fog_server.running) {
      pill.className = "ms-auto badge text-bg-success";
      pill.textContent = "Enlace Edge → Fog: Estable";
    } else {
      pill.className = "ms-auto badge text-bg-secondary";
      pill.textContent = "Servidor Fog detenido";
    }

    const sGrid = document.getElementById("ej4-stations-grid");
    sGrid.innerHTML = ["P01", "P02", "P03", "P04"].map(pid => {
      const info = fg.stations[pid];
      const st = info ? info.result : "SIN_SENAL";
      return `
        <div class="col-6">
          <div class="station-tile">
            <div class="d-flex justify-content-between align-items-center mb-1">
              <strong>${pid}</strong>
              <span class="state-pill pill-${st}">${st}</span>
            </div>
            <div class="small text-secondary">${info ? `${(info.confidence * 100).toFixed(1)}% · ${info.event_id.slice(0, 8)}` : "Sin evento"}</div>
          </div>
        </div>
      `;
    }).join("") + `
      <div class="col-12">
        <div class="station-tile border-info">
          <div class="d-flex justify-content-between">
            <strong>Movimiento TinyML más reciente:</strong>
            <span class="text-info fw-bold">${fg.latest_motion ? fg.latest_motion.result : "Sin datos"}</span>
          </div>
        </div>
      </div>
    `;

    if (recent.length > 0) {
      document.getElementById("ej4-json-preview").textContent = JSON.stringify(recent[0], null, 2);
    }
    document.getElementById("ej4-history-tbody").innerHTML = recent.map(ev => `
      <tr>
        <td><code>${ev.event_id.slice(0, 12)}...</code></td>
        <td>${ev.source}</td>
        <td>${ev.event_type}</td>
        <td>${ev.station_code || "—"}</td>
        <td><span class="state-pill pill-${ev.result.replace(/ /g, "_")}">${ev.result}</span></td>
        <td>${(ev.confidence * 100).toFixed(1)}%</td>
        <td class="text-secondary">${ev.timestamp}</td>
      </tr>
    `).join("");

    const qv = snap.queues.visual.latencies || [];
    const qm = snap.queues.motion.latencies || [];
    Plotly.newPlot("plot-ej4-latency", [
      { x: qv.map((_, i) => i + 1), y: qv.map(r => r.send_to_ack_ms), name: "Edge Visual (ms)", mode: "lines+markers", line: { color: "#10b981" } },
      { x: qm.map((_, i) => i + 1), y: qm.map(r => r.send_to_ack_ms), name: "Edge Mov. (ms)", mode: "lines+markers", line: { color: "#38bdf8" } }
    ], { ...PLOT_LAYOUT_BASE, xaxis: { title: "Últimos eventos confirmados", gridcolor: "#1e293b" }, yaxis: { title: "Latencia envío→ACK (ms)", gridcolor: "#1e293b" } }, { responsive: true });
  } catch (err) {
    // evitar ruido excesivo en polling
  }
}

/* ---- 6. CENTRO DE PRUEBAS ---- */
async function loadTests() {
  const data = await apiFetch("/api/tests/status");
  document.getElementById("tests-tbody").innerHTML = data.tests.map(t => {
    const badgeCls = t.status === "passed" ? "text-bg-success" : t.status === "failed" ? "text-bg-danger" : "text-bg-secondary";
    const statusTxt = t.status === "passed" ? "APROBADO (PC)" : t.status === "failed" ? "ERROR" : "PENDIENTE";
    return `
      <tr>
        <td><strong>${t.name}</strong></td>
        <td><span class="badge ${badgeCls}">${statusTxt}</span></td>
        <td class="text-secondary">${t.executed_at || "No ejecutado aún"}</td>
        <td>${t.passed_checks}/${t.total_checks}</td>
        <td class="small">${t.error_message ? `<span class="text-danger">${t.error_message}</span>` : (t.metric_summary || "—")}</td>
        <td><button class="btn btn-outline-info btn-sm run-one-test" data-eid="${t.exercise_id}">Ejecutar</button></td>
      </tr>
    `;
  }).join("");

  document.querySelectorAll(".run-one-test").forEach(btn => {
    btn.onclick = async () => {
      const eid = btn.dataset.eid;
      const r = await apiFetch(`/api/tests/run/${eid}`, { method: "POST" });
      trackJob(r.job_id, `Validando ${eid.toUpperCase()}`, () => loadTests());
    };
  });

  const fc = data.files_check;
  document.getElementById("files-ok-badge").textContent = `${fc.present}/${fc.total}`;
  document.getElementById("files-check-tbody").innerHTML = fc.items.map(it => `
    <tr>
      <td><code>${it.path}</code></td>
      <td><span class="badge ${it.exists ? "text-bg-success" : "text-bg-danger"}">${it.exists ? "OK" : "Falta"}</span></td>
      <td>${it.size_kb}</td>
    </tr>
  `).join("");

  document.getElementById("tests-activity-log").textContent =
    data.activity.map(a => `[${a.timestamp}] [${a.module.toUpperCase()}] (${a.status}) ${a.action}: ${a.detail}`).join("\n");
}

/* ---- 7. INFORMES Y DESCARGAS ---- */
async function loadDeliverables() {
  const data = await apiFetch("/api/deliverables");
  document.getElementById("deliverables-grid").innerHTML = data.items.map(it => `
    <div class="col-md-6 col-xl-4">
      <div class="panel-card h-100 d-flex flex-column justify-content-between">
        <div>
          <div class="d-flex justify-content-between align-items-start mb-2">
            <h6 class="fw-bold mb-0">${it.title}</h6>
            <span class="badge ${it.ready ? "text-bg-success" : "text-bg-warning"}">${it.ready ? "Disponible" : "Pendiente"}</span>
          </div>
          <p class="small text-secondary mb-3">${it.description}${it.size_kb ? ` (${it.size_kb} KB)` : ""}</p>
        </div>
        <a href="${it.download_url}" class="btn btn-outline-info btn-sm w-100 ${it.ready ? "" : "disabled"}">
          <i class="bi bi-cloud-arrow-down me-1"></i>Descargar
        </a>
      </div>
    </div>
  `).join("");
}

/* ---- ENLACE DE EVENTOS DE BOTONES ---- */
document.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll(".sidebar .nav-link, .shortcut-btn").forEach(el => {
    el.addEventListener("click", () => navigateTo(el.dataset.target));
  });
  document.getElementById("btn-toggle-sidebar").addEventListener("click", () => {
    document.getElementById("sidebar").classList.toggle("open");
  });
  document.getElementById("btn-refresh-global").addEventListener("click", () => navigateTo(activeSection));

  // Ej1
  document.getElementById("btn-ej1-generate").addEventListener("click", async () => {
    try {
      await apiFetch("/api/ej1/generate", { method: "POST" });
      showToast("12 escenas sintéticas regeneradas.", "success");
      loadEj1();
    } catch (e) { showToast(e.message, "error"); }
  });
  document.getElementById("btn-ej1-upload").addEventListener("click", async () => {
    const inp = document.getElementById("ej1-file-input");
    if (!inp.files.length) return showToast("Selecciona una imagen primero.", "warning");
    const fd = new FormData();
    fd.append("file", inp.files[0]);
    try {
      const res = await apiFetch("/api/ej1/upload", { method: "POST", body: fd });
      await loadEj1();
      document.getElementById("ej1-scene-select").value = res.id;
      document.getElementById("ej1-img-orig").src = res.url;
      showToast(`Imagen cargada: ${res.name}`, "success");
    } catch (e) { showToast(e.message, "error"); }
  });
  document.getElementById("btn-ej1-run").addEventListener("click", async () => {
    const target_id = document.getElementById("ej1-scene-select").value || "ALL";
    const stations = Array.from(document.querySelectorAll(".ej1-station-chk:checked")).map(c => c.value);
    try {
      const res = await apiFetch("/api/ej1/run-test", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ target_id, stations })
      });
      document.getElementById("ej1-img-orig").src = res.original_url + "?t=" + Date.now();
      document.getElementById("ej1-img-proc").src = res.processed_url + "?t=" + Date.now();
      document.getElementById("btn-ej1-csv").href = res.csv_download_url;
      renderEj1Table(res.rows);
      if (res.accuracy_b_pct !== null) {
        document.getElementById("ej1-acc-badge").textContent = `Config A: ${res.accuracy_a_pct}% | Config B: ${res.accuracy_b_pct}%`;
      } else {
        document.getElementById("ej1-acc-badge").textContent = `Imagen de usuario procesada (${res.stations.join(",")})`;
      }
      if (res.mode === "ALL") loadEj1();
      showToast("Prueba OpenCV ejecutada correctamente.", "success");
    } catch (e) { showToast(e.message, "error"); }
  });

  // Ej2
  document.getElementById("btn-ej2-train").addEventListener("click", async () => {
    const r = await apiFetch("/api/ej2/train", { method: "POST" });
    trackJob(r.job_id, "Entrenamiento CNN + TFLite (Ejercicio 2)", () => loadEj2());
  });
  document.getElementById("btn-ej2-convert").addEventListener("click", async () => {
    try {
      await apiFetch("/api/ej2/convert-tflite", { method: "POST" });
      showToast("Modelos TFLite float32 e INT8 convertidos y evaluados.", "success");
      loadEj2();
    } catch (e) { showToast(e.message, "error"); }
  });
  document.getElementById("ej2-cm-select").addEventListener("change", renderEj2Cm);
  document.getElementById("btn-ej2-predict-upload").addEventListener("click", async () => {
    const inp = document.getElementById("ej2-file-input");
    if (!inp.files.length) return showToast("Selecciona un recorte o imagen para clasificar.", "warning");
    const fd = new FormData();
    fd.append("file", inp.files[0]);
    try {
      const res = await apiFetch("/api/ej2/predict-upload", { method: "POST", body: fd });
      renderEj2PredictBox(res);
      showToast(`Clasificado como ${res.tflite_int8.predicted_class}`, "success");
    } catch (e) { showToast(e.message, "error"); }
  });

  // Ej3
  document.getElementById("btn-ej3-generate").addEventListener("click", async () => {
    try {
      await apiFetch("/api/ej3/generate", { method: "POST" });
      showToast("Señales sintéticas X, Y, Z regeneradas (360 ventanas).", "success");
      loadEj3();
    } catch (e) { showToast(e.message, "error"); }
  });
  document.getElementById("btn-ej3-train").addEventListener("click", async () => {
    const r = await apiFetch("/api/ej3/train", { method: "POST" });
    trackJob(r.job_id, "Entrenamiento TinyML y Exportación (.tflite, .h, .ino)", () => loadEj3());
  });
  document.getElementById("btn-ej3-predict").addEventListener("click", () => {
    stopEj3Auto();
    const wid = document.getElementById("ej3-window-select").value;
    if (wid) predictEj3Window(wid, true);
  });
  document.getElementById("btn-ej3-auto").addEventListener("click", startEj3AutoTest);
  document.getElementById("btn-ej3-auto-stop").addEventListener("click", stopEj3Auto);

  // Ej4
  const bindProc = (id, url, msg) => {
    document.getElementById(id).addEventListener("click", async () => {
      try {
        await apiFetch(url, { method: "POST" });
        showToast(msg, "success");
        loadEj4();
      } catch (e) { showToast(e.message, "error"); }
    });
  };
  bindProc("btn-ej4-fog-start", "/api/ej4/process/fog/start", "Servidor Fog iniciado en puerto 8096.");
  bindProc("btn-ej4-fog-stop", "/api/ej4/process/fog/stop", "Servidor Fog detenido.");
  bindProc("btn-ej4-vis-start", "/api/ej4/process/edge_visual/start", "Nodo Edge Visual iniciado.");
  bindProc("btn-ej4-vis-stop", "/api/ej4/process/edge_visual/stop", "Nodo Edge Visual detenido.");
  bindProc("btn-ej4-mot-start", "/api/ej4/process/edge_motion/start", "Nodo Edge Movimiento iniciado.");
  bindProc("btn-ej4-mot-stop", "/api/ej4/process/edge_motion/stop", "Nodo Edge Movimiento detenido.");
  bindProc("btn-ej4-stop-all", "/api/ej4/process/all/stop", "Todos los procesos Edge y Fog detenidos.");

  document.getElementById("btn-ej4-gen-ev").addEventListener("click", async () => {
    try {
      const r = await apiFetch("/api/ej4/generate-events", { method: "POST" });
      showToast(`Generados ${r.generated_count} eventos (ACK=${r.acked_now}, en cola=${r.pending_total}).`, "info");
      loadEj4();
    } catch (e) { showToast(e.message, "error"); }
  });
  document.getElementById("btn-ej4-outage").addEventListener("click", async () => {
    await apiFetch("/api/ej4/outage-30s", { method: "POST" });
    showToast("Corte de red de 30 s iniciado. Los nodos Edge encolan eventos en SQLite.", "warning");
    loadEj4();
  });
  document.getElementById("btn-ej4-restore").addEventListener("click", async () => {
    const r = await apiFetch("/api/ej4/restore", { method: "POST" });
    showToast(`Enlace restablecido (${r.recovery_ms} ms). Drenados: ${r.drained_count}.`, "success");
    loadEj4();
  });
  document.getElementById("btn-ej4-dedup").addEventListener("click", async () => {
    try {
      const r = await apiFetch("/api/ej4/resend-duplicate", { method: "POST" });
      showToast(`Duplicado bloqueado (${r.server_response}). Filas en SQLite para ID: ${r.rows_in_sqlite_for_id}.`, "success");
      loadEj4();
    } catch (e) { showToast(e.message, "error"); }
  });
  document.getElementById("btn-ej4-full-test").addEventListener("click", async () => {
    const r = await apiFetch("/api/ej4/full-test", { method: "POST" });
    trackJob(r.job_id, "Prueba Integral Edge-Fog (incluye corte real de 31 s)", () => loadEj4());
  });

  // Centro de pruebas
  document.getElementById("btn-tests-run-all").addEventListener("click", async () => {
    const r = await apiFetch("/api/tests/run/all", { method: "POST" });
    trackJob(r.job_id, "Ejecución completa de los 4 ejercicios en el Centro de Pruebas", () => loadTests());
  });
  document.getElementById("btn-tests-export").addEventListener("click", async () => {
    await apiFetch("/api/tests/export", { method: "POST" });
    showToast("Reporte CSV y JSON generado y listo para descarga.", "success");
  });

  // Entregables
  document.getElementById("btn-deliv-regen").addEventListener("click", async () => {
    try {
      await apiFetch("/api/deliverables/regenerate", { method: "POST" });
      showToast("Informe Word y Presentación PowerPoint actualizados.", "success");
      loadDeliverables();
    } catch (e) { showToast(e.message, "error"); }
  });

  // Polling rapido (1 s) para mantener Edge-Fog y animacion sincronizados en tiempo real
  ej4PollTimer = setInterval(() => {
    if (activeSection === "ej4") loadEj4();
  }, 1000);

  loadOverview();
});
