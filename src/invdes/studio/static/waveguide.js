const SVG_NS = "http://www.w3.org/2000/svg";
const folderSelect = document.getElementById("folder-select");
const designSelect = document.getElementById("design-select");
const statusEl = document.getElementById("wg-status");
const wgSvg = document.getElementById("wg-svg");
const svgWrap = document.getElementById("svg-wrap");

let viewBox = { x: -6, y: -14, w: 44, h: 28 };
let baseViewBox = { ...viewBox };
let dragging = false;
let dragStart = { x: 0, y: 0, vx: 0, vy: 0 };
let csrfToken = "";
let builderTab = "forward";
let lastBuilderData = null;
let optionalPollTimer = null;

function el(tag, attrs = {}, parent = null) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
  if (parent) parent.appendChild(node);
  return node;
}

function setStatus(msg) {
  if (!msg) {
    statusEl.hidden = true;
    statusEl.textContent = "";
  } else {
    statusEl.hidden = false;
    statusEl.textContent = msg;
  }
}

function applyViewBox() {
  wgSvg.setAttribute("viewBox", `${viewBox.x} ${viewBox.y} ${viewBox.w} ${viewBox.h}`);
}

function cross2(u, v) {
  return u[0] * v[1] - u[1] * v[0];
}

function clippedTrianglePath(cx, cy, L, up) {
  const M = Math.sqrt(3) * L / 2;
  const rho = L / Math.sqrt(3) / 1.5;
  let tri = up
    ? [[cx, cy + (2 * M) / 3], [cx + L / 2, cy - M / 3], [cx - L / 2, cy - M / 3]]
    : [[cx, cy - (2 * M) / 3], [cx - L / 2, cy + M / 3], [cx + L / 2, cy + M / 3]];
  const v1 = [tri[1][0] - tri[0][0], tri[1][1] - tri[0][1]];
  const v2 = [tri[2][0] - tri[0][0], tri[2][1] - tri[0][1]];
  if (cross2(v1, v2) < 0) tri = [tri[2], tri[1], tri[0]];

  const segs = [];
  for (let j = 0; j < 3; j++) {
    const p = tri[j];
    const q = tri[(j + 1) % 3];
    const dx = q[0] - p[0];
    const dy = q[1] - p[1];
    const fx = p[0] - cx;
    const fy = p[1] - cy;
    const A = dx * dx + dy * dy;
    const B = 2 * (fx * dx + fy * dy);
    const C = fx * fx + fy * fy - rho * rho;
    const disc = Math.sqrt(Math.max(0, B * B - 4 * A * C));
    const t0 = (-B - disc) / (2 * A);
    const t1 = (-B + disc) / (2 * A);
    segs.push([
      [p[0] + t0 * dx, p[1] + t0 * dy],
      [p[0] + t1 * dx, p[1] + t1 * dy],
    ]);
  }
  const r = rho.toFixed(5);
  let d = `M ${segs[0][0][0].toFixed(5)} ${segs[0][0][1].toFixed(5)}`;
  for (let j = 0; j < 3; j++) {
    const e1 = segs[j][1];
    const nextE0 = segs[(j + 1) % 3][0];
    d += ` L ${e1[0].toFixed(5)} ${e1[1].toFixed(5)}`;
    d += ` A ${r} ${r} 0 0 1 ${nextE0[0].toFixed(5)} ${nextE0[1].toFixed(5)}`;
  }
  return d + " Z";
}

function renderGeometryIntoSvg(svgEl, design) {
  svgEl.innerHTML = "";
  const [xmin, xmax, ymin, ymax] = design.window;
  const pml = design.pml;
  const ox = xmin - pml;
  const oy = ymin - pml;
  const ow = xmax - xmin + 2 * pml;
  const oh = ymax - ymin + 2 * pml;
  const vb = { x: ox - 1.0, y: -(oy + oh + 1.0), w: ow + 2.0, h: oh + 2.0 };
  svgEl.setAttribute("viewBox", `${vb.x} ${vb.y} ${vb.w} ${vb.h}`);

  const root = el("g", { transform: "scale(1, -1)" }, svgEl);
  el("rect", {
    x: ox, y: oy, width: ow, height: oh,
    fill: "#dce3eb", stroke: "#4a5568", "stroke-width": 0.14,
  }, root);
  el("rect", {
    x: xmin, y: ymin, width: xmax - xmin, height: ymax - ymin,
    fill: "#f9fbfd", stroke: "#1a202c", "stroke-width": 0.14, "stroke-dasharray": "0.5 0.35",
  }, root);

  const l1 = design.unit_cell.L1_um / design.a_um;
  const l2 = design.unit_cell.L2_um / design.a_um;
  const lMid = 0.5 * (l1 + l2);
  const bigParts = [];
  const smallParts = [];
  for (const t of design.triangles) {
    const pathStr = clippedTrianglePath(t.c[0], t.c[1], t.L, t.up);
    if (t.L >= lMid) bigParts.push(pathStr);
    else smallParts.push(pathStr);
  }
  if (bigParts.length) {
    el("path", {
      d: bigParts.join(" "),
      fill: "#d1603d", stroke: "#7a2c15", "stroke-width": 0.035, "fill-opacity": 0.92,
    }, root);
  }
  if (smallParts.length) {
    el("path", {
      d: smallParts.join(" "),
      fill: "#2a6fdb", stroke: "#153c7e", "stroke-width": 0.035, "fill-opacity": 0.92,
    }, root);
  }

  if (Array.isArray(design.input_monitor_x) && design.input_monitor_x.length === 2) {
    const [ix0, ix1] = design.input_monitor_x;
    el("rect", {
      x: ix0, y: ymin, width: ix1 - ix0, height: ymax - ymin,
      fill: "#0ea5e9", "fill-opacity": 0.16, stroke: "#0369a1", "stroke-width": 0.12, "stroke-dasharray": "0.35 0.25",
    }, root);
  }
  const [mx0, mx1] = design.monitor_x;
  el("rect", {
    x: mx0, y: ymin, width: mx1 - mx0, height: ymax - ymin,
    fill: "#10b981", "fill-opacity": 0.25, stroke: "#047857", "stroke-width": 0.14,
  }, root);

  const pts = design.path.map((p) => `${p[0]},${p[1]}`).join(" ");
  el("polyline", {
    points: pts, fill: "none", stroke: "#111827", "stroke-width": 0.22,
  }, root);

  const [sx, sy] = design.source;
  el("circle", {
    cx: sx, cy: sy, r: 0.35, fill: "#f59e0b", stroke: "#111827", "stroke-width": 0.12,
  }, root);
  return vb;
}

function renderDesignSvg(design) {
  baseViewBox = renderGeometryIntoSvg(wgSvg, design);
  viewBox = { ...baseViewBox };
  applyViewBox();
  document.getElementById("m-layout").textContent = `${design.layout} · ${design.kind}`;
  document.getElementById("m-holes").textContent = `${design.triangles.length} holes · ${design.wall} · L_path=${Number(design.path_length_source_to_monitor).toFixed(2)}a`;
  document.getElementById("m-dims").textContent = `${design.unit_cell.L1_um.toFixed(2)}, ${design.unit_cell.L2_um.toFixed(2)} µm`;
  document.getElementById("m-a").textContent = `a = ${design.a_um.toFixed(2)} µm · band ${design.band_GHz[0].toFixed(1)}–${design.band_GHz[1].toFixed(1)} GHz`;
}

function renderEdgeChart(payload) {
  const svg = document.getElementById("edge-svg");
  svg.innerHTML = "";
  const note = document.getElementById("edge-note");
  if (!payload || !payload.available) {
    note.textContent = "Run M4/M5 to populate results.json and view edge dispersion.";
    return;
  }
  const r = payload.results;
  const g1 = r.bulk.f1_max;
  const g2 = r.bulk.f2_min;
  const edge = r.edge || {};
  document.getElementById("m-gap").textContent = `${g1.toFixed(2)}–${g2.toFixed(2)} GHz`;
  document.getElementById("m-cv").textContent = `|C_v| = ${edge.Cv != null ? Math.abs(edge.Cv).toFixed(4) : "—"}`;
  const sm = edge.single_mode_GHz;
  document.getElementById("m-sm").textContent = sm ? `${sm[0].toFixed(1)}–${sm[1].toFixed(1)} GHz` : "—";

  const pad = { l: 52, r: 18, t: 18, b: 36 };
  const W = 560, H = 280;
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;
  const flo = g1 - 18, fhi = g2 + 18;
  const xMap = (k) => pad.l + (k / 0.5) * pw;
  const yMap = (f) => pad.t + ((fhi - f) / (fhi - flo)) * ph;

  el("rect", { x: pad.l, y: yMap(g2), width: pw, height: yMap(g1) - yMap(g2), fill: "#fff3d6" }, svg);
  if (sm) {
    el("rect", { x: pad.l, y: yMap(sm[1]), width: pw, height: yMap(sm[0]) - yMap(sm[1]), fill: "#d9ecff", "fill-opacity": 0.65 }, svg);
  }
  const xk = xMap(1 / 3);
  el("line", { x1: xk, y1: pad.t, x2: xk, y2: pad.t + ph, stroke: "#889", "stroke-dasharray": "4 3" }, svg);

  const sweep = payload.edge_sweep;
  if (sweep && sweep.phi) {
    const ks = sweep.phi.map((p) => p / (2 * Math.PI));
    (sweep.bulk || []).forEach((rec, i) => {
      for (const f of rec.f) {
        if (f >= flo && f <= fhi) el("circle", { cx: xMap(ks[i]), cy: yMap(f), r: 1.7, fill: "#b0b8c0" }, svg);
      }
    });
    (sweep.wall || []).forEach((rec, i) => {
      const p1Arr = rec.profile_w1 || null;
      const p2Arr = rec.profile_w2 || null;
      const useLoc = (sweep.n || 8) >= 12 && p1Arr && p2Arr;
      for (let j = 0; j < rec.f.length; j++) {
        const f = rec.f[j], w1 = rec.w1[j], w2 = rec.w2[j];
        const l1 = useLoc && p1Arr[j] ? p1Arr[j].slice(0, 4).reduce((a, b) => a + b, 0) : w1;
        const l2 = useLoc && p2Arr[j] ? p2Arr[j].slice(0, 4).reduce((a, b) => a + b, 0) : w2;
        if (f > g1 && f < g2 && Math.max(l1, l2) > 0.5) {
          el("circle", { cx: xMap(ks[i]), cy: yMap(f), r: 3.1, fill: w1 > w2 ? "#d1603d" : "#2a6fdb" }, svg);
        }
      }
    });
  }
  el("rect", { x: pad.l, y: pad.t, width: pw, height: ph, fill: "none", stroke: "#cbd5e1" }, svg);
  const lbl = el("text", { x: xk + 4, y: pad.t + 14, "font-size": 11, fill: "#475569" }, svg);
  lbl.textContent = "K (1/3)";
  const ylbl = el("text", { x: 8, y: pad.t + 12, "font-size": 10, fill: "#475569" }, svg);
  ylbl.textContent = `${fhi.toFixed(0)} GHz`;
  const ylbl2 = el("text", { x: 8, y: pad.t + ph, "font-size": 10, fill: "#475569" }, svg);
  ylbl2.textContent = `${flo.toFixed(0)} GHz`;
  note.textContent = `Wall=${edge.wall || "—"} · f(K)=${edge.f_K ? edge.f_K.toFixed(2) : "—"} GHz · n_g(K)=${edge.ng_K ? edge.ng_K.toFixed(2) : "—"}`;
}

function renderTransmissionChart(payload) {
  const svg = document.getElementById("trans-svg");
  svg.innerHTML = "";
  const note = document.getElementById("trans-note");
  if (!payload || !payload.available || !payload.results.transmission) {
    note.textContent = "Run M4/M5 to populate transmission spectra.";
    return;
  }
  const tr = payload.results.transmission;
  const fs = tr.f_GHz || [];
  if (!fs.length) return;
  const sm = (payload.results.edge || {}).single_mode_GHz;
  const inBandIdx = fs.map((f, i) => (!sm || (f >= sm[0] && f <= sm[1])) ? i : -1).filter((i) => i >= 0);
  const med = (vals) => {
    const s = [...vals].sort((a, b) => a - b);
    return s.length ? s[Math.floor(s.length / 2)] : 1e-12;
  };
  const refSt = med(inBandIdx.map((i) => tr.P_straight_topo[i]));
  const hasTtrue = Array.isArray(tr.T_true_topo);
  const tTopo = fs.map((_, i) => tr.P_straight_topo[i] > 0.02 * refSt
    ? (hasTtrue ? tr.T_true_topo[i] : tr.P_zbend_topo[i] / Math.max(tr.P_straight_topo[i], 1e-12))
    : NaN);
  const rTopo = Array.isArray(tr.R_topo)
    ? fs.map((_, i) => tr.P_straight_topo[i] > 0.02 * refSt ? tr.R_topo[i] : NaN)
    : null;
  const meanConv = tr.mean_T_true_conv != null ? tr.mean_T_true_conv : tr.mean_T_bend_conv;

  const pad = { l: 52, r: 18, t: 18, b: 36 };
  const W = 560, H = 280;
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;
  const fmin = Math.min(...fs), fmax = Math.max(...fs);
  const ymax = hasTtrue ? 1.08 : 1.25;
  const xMap = (f) => pad.l + ((f - fmin) / Math.max(fmax - fmin, 1e-6)) * pw;
  const yMap = (v) => pad.t + ((ymax - Math.max(0, Math.min(ymax, v))) / ymax) * ph;

  if (sm) {
    const x0 = Math.max(pad.l, xMap(sm[0])), x1 = Math.min(pad.l + pw, xMap(sm[1]));
    if (x1 > x0) el("rect", { x: x0, y: pad.t, width: x1 - x0, height: ph, fill: "#eaf4ec" }, svg);
  }
  el("line", { x1: pad.l, y1: yMap(0.9), x2: pad.l + pw, y2: yMap(0.9), stroke: "#94a3b8", "stroke-dasharray": "4 3" }, svg);
  el("line", { x1: pad.l, y1: yMap(1.0), x2: pad.l + pw, y2: yMap(1.0), stroke: "#cbd5e1" }, svg);

  const validPairs = (arr) => arr.map((v, i) => Number.isFinite(v) ? `${xMap(fs[i]).toFixed(1)},${yMap(v).toFixed(1)}` : null).filter(Boolean).join(" ");
  el("polyline", { points: validPairs(tTopo), fill: "none", stroke: "#d1603d", "stroke-width": 2.2 }, svg);
  if (rTopo) {
    el("polyline", { points: validPairs(rTopo), fill: "none", stroke: "#475569", "stroke-width": 1.5, "stroke-dasharray": "3 3" }, svg);
  }
  if (meanConv != null && Number.isFinite(meanConv)) {
    el("line", { x1: pad.l, y1: yMap(meanConv), x2: pad.l + pw, y2: yMap(meanConv), stroke: "#2a6fdb", "stroke-width": 1.7, "stroke-dasharray": "6 4" }, svg);
  }
  el("rect", { x: pad.l, y: pad.t, width: pw, height: ph, fill: "none", stroke: "#cbd5e1" }, svg);

  const validSm = inBandIdx.map((i) => tTopo[i]).filter(Number.isFinite);
  const meanTopo = tr.mean_T_true_topo != null ? tr.mean_T_true_topo : (validSm.length ? validSm.reduce((a, b) => a + b, 0) / validSm.length : 0);
  const lossCtr = tr.bend_loss_center_dB != null ? `${tr.bend_loss_center_dB.toFixed(3)} dB` : "—";
  document.getElementById("m-tbend").textContent = `mean T_true = ${meanTopo.toFixed(4)} (${lossCtr})`;
  note.textContent = `Orange: topo T_true (${meanTopo.toFixed(4)}) · Slate: R · Blue dashed: conv. band-mean (${meanConv != null ? meanConv.toFixed(2) : "—"}, multimode)`;
}

function renderDisorderTable(payload) {
  const sec = document.getElementById("disorder-section");
  const tbody = document.getElementById("disorder-tbody");
  tbody.innerHTML = "";
  const dis = payload && payload.available && payload.results && payload.results.disorder;
  if (!dis || !Array.isArray(dis.summary_rows) || !dis.summary_rows.length) {
    sec.hidden = true;
    return;
  }
  sec.hidden = false;
  document.getElementById("disorder-note").textContent = `Seeds ${dis.seeds.join(", ")} · ±${dis.rows_perturbed} wall rows · ${dis.n_freqs_per_pair} frequencies/pair (${dis.conventional_note})`;
  for (const row of dis.summary_rows) {
    const trEl = document.createElement("tr");
    const cvStr = row.abs_Cv ? Number(row.abs_Cv).toFixed(4) : "—";
    const tStr = row.n_seeds > 1 ? `${Number(row.mean_T_true).toFixed(4)} ± ${Number(row.std_T_true).toFixed(4)}` : Number(row.mean_T_true).toFixed(4);
    const lStr = row.n_seeds > 1 ? `${Number(row.mean_loss_dB).toFixed(3)} ± ${Number(row.std_loss_dB).toFixed(3)}` : Number(row.mean_loss_dB).toFixed(3);
    for (const val of [row.design, row.kind, cvStr, `${row.sigma_pct}%`, tStr, lStr, Number(row.mean_R).toFixed(4)]) {
      const td = document.createElement("td");
      td.textContent = val;
      trEl.appendChild(td);
    }
    tbody.appendChild(trEl);
  }
}

async function loadSelectedDesign() {
  const folder = folderSelect.value;
  const name = designSelect.value;
  if (!name) return;
  const qs = folder ? `?folder=${encodeURIComponent(folder)}` : "";
  const resp = await fetch(`/api/waveguide/design/${encodeURIComponent(name)}${qs}`);
  if (!resp.ok) {
    setStatus(`Failed to load design ${name}`);
    return;
  }
  setStatus("");
  renderDesignSvg(await resp.json());
}

async function loadFolder(folder) {
  const qs = folder ? `?folder=${encodeURIComponent(folder)}` : "";
  const listResp = await fetch(`/api/waveguide/designs${qs}`);
  const listData = await listResp.json();
  folderSelect.innerHTML = "";
  for (const f of listData.folders || []) {
    const opt = document.createElement("option");
    opt.value = f;
    opt.textContent = f;
    if (f === listData.folder) opt.selected = true;
    folderSelect.appendChild(opt);
  }
  designSelect.innerHTML = "";
  for (const item of listData.designs || []) {
    const opt = document.createElement("option");
    opt.value = item.name;
    opt.textContent = `${item.name} (${item.holes} holes)`;
    designSelect.appendChild(opt);
  }
  if (!listData.designs || !listData.designs.length) {
    setStatus("No vpc-waveguide-design/1 JSON files found in output/.");
    return;
  }
  await loadSelectedDesign();
  const resResp = await fetch(`/api/waveguide/results${qs}`);
  const resData = await resResp.json();
  renderEdgeChart(resData);
  renderTransmissionChart(resData);
  renderDisorderTable(resData);
}

// --- M8 Design Builder & COMSOL 6.4 Export ---
async function ensureToken() {
  if (csrfToken) return csrfToken;
  const r = await fetch("/api/bootstrap", { cache: "no-store" });
  const d = await r.json();
  csrfToken = d.csrf_token || "";
  return csrfToken;
}

function parseCustomSegments(raw) {
  const rows = [];
  for (const line of raw.split(/\r?\n/)) {
    const s = line.trim();
    if (!s) continue;
    const parts = s.split(/[,\s]+/).map(Number);
    if (parts.length !== 2 || !Number.isFinite(parts[0]) || !Number.isFinite(parts[1])) {
      throw new Error(`Invalid segment line '${line}': expected 'length_a, turn_deg'`);
    }
    rows.push({ length_a: parts[0], turn_deg: parts[1] });
  }
  return rows;
}

function gatherBuilderPayload(kindOverride = null) {
  const layout = document.getElementById("b-layout").value;
  const payload = {
    tab: builderTab,
    a_um: Number(document.getElementById("b-a").value),
    layout,
    cladding_rows: Number(document.getElementById("b-clad").value),
    pml: Number(document.getElementById("b-pml").value),
    source: [Number(document.getElementById("b-src-x").value), Number(document.getElementById("b-src-y").value)],
  };
  if (builderTab === "forward") {
    payload.L1_um = Number(document.getElementById("b-l1").value);
    payload.L2_um = Number(document.getElementById("b-l2").value);
  } else {
    payload.target_f1_GHz = Number(document.getElementById("b-f1").value);
    payload.target_f2_GHz = Number(document.getElementById("b-f2").value);
  }
  if (layout === "custom") {
    payload.segments = parseCustomSegments(document.getElementById("b-segments").value);
  }
  if (kindOverride) payload.kind = kindOverride;
  return payload;
}

function setBuilderTab(tab) {
  builderTab = tab;
  document.getElementById("b-tab-fwd").classList.toggle("active", tab === "forward");
  document.getElementById("b-tab-inv").classList.toggle("active", tab === "inverse");
  document.getElementById("b-fwd-fields").hidden = tab !== "forward";
  document.getElementById("b-inv-fields").hidden = tab !== "inverse";
}

function updateGpRangeNote() {
  const aVal = Number(document.getElementById("b-a").value) || 242.5;
  const b = aVal / Math.sqrt(3);
  document.getElementById("b-gp-range").textContent =
    `GP training range (scaled to a=${aVal.toFixed(1)} µm): L1 ${(1.0 * b).toFixed(1)}–${(1.35 * b).toFixed(1)} µm · L2 ${(0.65 * b).toFixed(1)}–${(1.0 * b).toFixed(1)} µm`;
}

async function runBuilderPreview() {
  const errEl = document.getElementById("b-error");
  const warnEl = document.getElementById("b-warn");
  errEl.hidden = true;
  warnEl.hidden = true;
  try {
    const token = await ensureToken();
    const body = gatherBuilderPayload();
    const resp = await fetch("/api/waveguide/builder/preview", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Studio-Token": token },
      body: JSON.stringify(body),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
    lastBuilderData = data;
    const gp = data.gp;
    if (builderTab === "inverse") {
      document.getElementById("b-l1").value = gp.L1_um.toFixed(6);
      document.getElementById("b-l2").value = gp.L2_um.toFixed(6);
    }
    updateGpRangeNote();
    document.getElementById("b-gap-out").textContent = `${gp.f1_max_GHz.toFixed(2)} – ${gp.f2_min_GHz.toFixed(2)} GHz (${gp.gap_GHz.toFixed(2)})`;
    document.getElementById("b-std-out").textContent =
      `GP σ = ±${gp.std_GHz[0].toFixed(3)}, ±${gp.std_GHz[1].toFixed(3)} GHz · ${gp.in_gp_range ? "inside GP bounds" : "OUTSIDE GP bounds"}`;

    const ft = data.fabrication.topological;
    const fc = data.fabrication.conventional;
    document.getElementById("b-wall-out").textContent = `${ft.thinnest_silicon_wall_um.toFixed(2)} µm (${ft.thinnest_silicon_wall_a.toFixed(4)}a)`;
    document.getElementById("b-size-out").textContent =
      `Window ${ft.window_size_um[0].toFixed(0)} × ${ft.window_size_um[1].toFixed(0)} µm (+PML ${ft.total_size_with_pml_um[0].toFixed(0)} × ${ft.total_size_with_pml_um[1].toFixed(0)} µm)`;
    document.getElementById("b-holes-out").textContent = `${data.topological.wall} · ${ft.hole_count} / ${fc.hole_count}`;
    document.getElementById("b-turn-out").textContent =
      data.path_info.turn_angles_deg.length ? `Turns: ${data.path_info.turn_angles_deg.join("°, ")}°` : "Straight path (0°)";

    if (data.warnings && data.warnings.length) {
      warnEl.textContent = data.warnings.join(" | ");
      warnEl.hidden = false;
    }

    renderGeometryIntoSvg(document.getElementById("b-svg-topo"), data.topological);
    renderGeometryIntoSvg(document.getElementById("b-svg-conv"), data.conventional);
    document.getElementById("b-topo-sub").textContent = `${ft.hole_count} holes · wall: ${data.topological.wall}`;
    document.getElementById("b-conv-sub").textContent = `${fc.hole_count} holes · line defect`;
    document.getElementById("b-opt-status").textContent = "Not computed (no full simulation auto-run on builder)";
  } catch (err) {
    errEl.textContent = err.message;
    errEl.hidden = false;
  }
}

async function downloadComsolZip(kind) {
  const errEl = document.getElementById("b-error");
  errEl.hidden = true;
  try {
    const token = await ensureToken();
    const body = gatherBuilderPayload(kind);
    const resp = await fetch("/api/waveguide/builder/export", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Studio-Token": token },
      body: JSON.stringify(body),
    });
    if (!resp.ok) {
      const errJson = await resp.json();
      throw new Error(errJson.error || `HTTP ${resp.status}`);
    }
    const blob = await resp.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `comsol_${body.layout}_${kind}.zip`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  } catch (err) {
    errEl.textContent = err.message;
    errEl.hidden = false;
  }
}

async function startOptionalCompute(action) {
  const statusSpan = document.getElementById("b-opt-status");
  if (optionalPollTimer) { clearTimeout(optionalPollTimer); optionalPollTimer = null; }
  try {
    const token = await ensureToken();
    const L1_um = lastBuilderData ? lastBuilderData.gp.L1_um : Number(document.getElementById("b-l1").value);
    const L2_um = lastBuilderData ? lastBuilderData.gp.L2_um : Number(document.getElementById("b-l2").value);
    const a_um = Number(document.getElementById("b-a").value) || 242.5;
    statusSpan.textContent = `Launching background ${action} solve…`;
    const resp = await fetch("/api/waveguide/builder/optional_job", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Studio-Token": token },
      body: JSON.stringify({ action, L1_um, L2_um, a_um }),
    });
    const d = await resp.json();
    if (!resp.ok) throw new Error(d.error || `HTTP ${resp.status}`);
    const poll = async () => {
      const pr = await fetch(`/api/waveguide/builder/optional_job/${encodeURIComponent(d.job_id)}`);
      const pd = await pr.json();
      if (pd.status === "complete") {
        const r = pd.result;
        if (r.action === "valley_chern") {
          statusSpan.textContent = `|C_v| = ${Number(r.abs_Cv).toFixed(4)} · FEM bulk gap ${r.f1_max_FEM_GHz.toFixed(2)}–${r.f2_min_FEM_GHz.toFixed(2)} GHz`;
        } else {
          const sm = r.single_mode_GHz ? `${r.single_mode_GHz[0].toFixed(2)}–${r.single_mode_GHz[1].toFixed(2)} GHz` : "none";
          statusSpan.textContent = `W1 single-mode: ${sm} · f(K)=${r.f_at_K_GHz ? r.f_at_K_GHz.toFixed(2) : "—"} GHz · n_g=${r.n_g_at_K ? r.n_g_at_K.toFixed(2) : "—"}`;
        }
      } else if (pd.status === "failed") {
        statusSpan.textContent = `Optional job failed: ${pd.error}`;
      } else {
        statusSpan.textContent = `Computing ${action} in background…`;
        optionalPollTimer = setTimeout(poll, 3000);
      }
    };
    optionalPollTimer = setTimeout(poll, 2000);
  } catch (err) {
    statusSpan.textContent = err.message;
  }
}

svgWrap.addEventListener("wheel", (e) => {
  e.preventDefault();
  const rect = svgWrap.getBoundingClientRect();
  const mx = (e.clientX - rect.left) / rect.width;
  const my = (e.clientY - rect.top) / rect.height;
  const factor = e.deltaY > 0 ? 1.15 : 1 / 1.15;
  const nw = viewBox.w * factor;
  const nh = viewBox.h * factor;
  viewBox.x += (viewBox.w - nw) * mx;
  viewBox.y += (viewBox.h - nh) * my;
  viewBox.w = nw;
  viewBox.h = nh;
  applyViewBox();
}, { passive: false });

svgWrap.addEventListener("mousedown", (e) => {
  dragging = true;
  dragStart = { x: e.clientX, y: e.clientY, vx: viewBox.x, vy: viewBox.y };
});
window.addEventListener("mousemove", (e) => {
  if (!dragging) return;
  const rect = svgWrap.getBoundingClientRect();
  viewBox.x = dragStart.vx - ((e.clientX - dragStart.x) / rect.width) * viewBox.w;
  viewBox.y = dragStart.vy - ((e.clientY - dragStart.y) / rect.height) * viewBox.h;
  applyViewBox();
});
window.addEventListener("mouseup", () => { dragging = false; });

document.getElementById("zoom-in").addEventListener("click", () => {
  const cx = viewBox.x + viewBox.w / 2, cy = viewBox.y + viewBox.h / 2;
  viewBox.w /= 1.3; viewBox.h /= 1.3;
  viewBox.x = cx - viewBox.w / 2; viewBox.y = cy - viewBox.h / 2;
  applyViewBox();
});
document.getElementById("zoom-out").addEventListener("click", () => {
  const cx = viewBox.x + viewBox.w / 2, cy = viewBox.y + viewBox.h / 2;
  viewBox.w *= 1.3; viewBox.h *= 1.3;
  viewBox.x = cx - viewBox.w / 2; viewBox.y = cy - viewBox.h / 2;
  applyViewBox();
});
document.getElementById("zoom-reset").addEventListener("click", () => {
  viewBox = { ...baseViewBox };
  applyViewBox();
});

folderSelect.addEventListener("change", () => loadFolder(folderSelect.value));
designSelect.addEventListener("change", loadSelectedDesign);

document.getElementById("b-tab-fwd").addEventListener("click", () => setBuilderTab("forward"));
document.getElementById("b-tab-inv").addEventListener("click", () => setBuilderTab("inverse"));
document.getElementById("b-a").addEventListener("input", updateGpRangeNote);
document.getElementById("b-layout").addEventListener("change", () => {
  document.getElementById("b-custom-fields").hidden = document.getElementById("b-layout").value !== "custom";
});
document.getElementById("m8-form").addEventListener("submit", (e) => {
  e.preventDefault();
  runBuilderPreview();
});
document.getElementById("b-dl-topo").addEventListener("click", () => downloadComsolZip("topological"));
document.getElementById("b-dl-conv").addEventListener("click", () => downloadComsolZip("conventional"));
document.getElementById("b-btn-cv").addEventListener("click", () => startOptionalCompute("valley_chern"));
document.getElementById("b-btn-edge").addEventListener("click", () => startOptionalCompute("edge_bands"));

loadFolder(null);
runBuilderPreview();
