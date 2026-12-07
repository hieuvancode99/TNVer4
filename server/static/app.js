let cySmartHome = null;
let cySmartFactory = null;
let autoFlEnabled = true;
let edgeLatSamples = [];
let totalWeightKb = 0;
let currentSchema = {
  schema_version: 1,
  class_names: ["Normal", "DDoS", "DoS", "Reconnaissance"],
  num_classes: 4,
};

function makeCy(containerId) {
  if (typeof cytoscape === "undefined") return null;
  return cytoscape({
    container: document.getElementById(containerId),
    elements: [],
    style: [
      {
        selector: "node",
        style: {
          "background-color": (ele) =>
            ele.data("role") === "target_gateway"
              ? "#ef4444"
              : ele.data("role") === "attacker_source"
              ? "#a855f7"
              : "#10b981",
          "border-width": 2.5,
          "border-color": (ele) =>
            ele.data("role") === "target_gateway"
              ? "#fca5a5"
              : ele.data("role") === "attacker_source"
              ? "#e9d5ff"
              : "#6ee7b7",
          label: "data(label)",
          color: "#f8fafc",
          "font-size": "10px",
          "font-weight": "600",
          "text-wrap": "wrap",
          "text-max-width": "140px",
          "text-valign": "bottom",
          "text-margin-y": "6px",
          "text-background-color": "#070c18",
          "text-background-opacity": 0.85,
          "text-background-padding": "3px",
          "text-background-shape": "roundrectangle",
          width: (ele) =>
            ele.data("role") === "target_gateway"
              ? 42
              : ele.data("role") === "attacker_source"
              ? 36
              : 26,
          height: (ele) =>
            ele.data("role") === "target_gateway"
              ? 42
              : ele.data("role") === "attacker_source"
              ? 36
              : 26,
        },
      },
      {
        selector: "edge[?isMalicious]",
        style: {
          width: 3.8,
          "line-color": "#f97316",
          "target-arrow-color": "#f97316",
          "target-arrow-shape": "triangle",
          "curve-style": "bezier",
          label: "data(label)",
          color: "#fde047",
          "font-size": "9.5px",
          "font-weight": "700",
          "text-background-color": "#070c18",
          "text-background-opacity": 0.88,
          "text-background-padding": "3px",
        },
      },
      {
        selector: "edge[!isMalicious]",
        style: {
          width: 1.5,
          "line-style": "dashed",
          "line-color": "#475569",
          "target-arrow-color": "#475569",
          "target-arrow-shape": "triangle",
          "curve-style": "bezier",
          opacity: 0.78,
          label: "data(label)",
          color: "#94a3b8",
          "font-size": "8.5px",
          "text-background-color": "#070c18",
          "text-background-opacity": 0.8,
          "text-background-padding": "2px",
        },
      },
    ],
    layout: { name: "preset" },
  });
}

function renderSchema(schema) {
  if (!schema || !schema.class_names) return;
  currentSchema = schema;
  document.getElementById("kpi-schema-ver").textContent = schema.schema_version;

  const badgeBox = document.getElementById("schema-badges");
  badgeBox.innerHTML = `<span style="font-size:0.78rem; color:var(--muted);">Global Schema v${schema.schema_version} (${schema.num_classes} lớp):</span>`;
  schema.class_names.forEach((name, idx) => {
    const span = document.createElement("span");
    span.className = "badge " + (idx >= 4 ? "purple" : idx === 0 ? "green" : "cyan");
    span.textContent = `${idx}: ${name}`;
    badgeBox.appendChild(span);
  });

  const sel = document.getElementById("triage-existing-class");
  const prev = sel.value;
  sel.innerHTML = "";
  schema.class_names.forEach((name, idx) => {
    const opt = document.createElement("option");
    opt.value = String(idx);
    opt.textContent = `${idx}: ${name}`;
    sel.appendChild(opt);
  });
  sel.value = prev !== "" && Number(prev) < schema.class_names.length ? prev : "2";
}

function renderDomainGraph(domain, evt) {
  const isSH = domain === "smart_home";
  const cyInstance = isSH ? cySmartHome : cySmartFactory;
  const prefix = isSH ? "sh" : "sf";

  const pred = evt.prediction || {};
  const badge = document.getElementById(`${prefix}-pred-badge`);
  badge.textContent = `${pred.label || "?"} (${((pred.confidence || 0) * 100).toFixed(1)}%) | v${evt.model_version}`;
  badge.className =
    "badge " + (pred.is_ood ? "amber" : pred.class_id >= 4 ? "purple" : pred.is_attack ? "red" : "green");

  document.getElementById(`${prefix}-ood`).textContent =
    pred.min_prototype_dist !== undefined
      ? `${pred.min_prototype_dist.toFixed(3)} (${pred.is_ood ? "OOD!" : "In-Dist"})`
      : "-";

  const m = evt.xai_metrics;
  if (m) {
    document.getElementById(`${prefix}-fidp`).textContent = m.fidelity_plus.toFixed(3);
    document.getElementById(`${prefix}-spa`).textContent = `${m.sparsity_pct.toFixed(1)}%`;
    document.getElementById(`${prefix}-lat`).textContent = `${m.edge_latency_ms}ms (Local Edge)`;
  }

  if (evt.subgraph && evt.subgraph.explanation_text) {
    const sumEl = document.getElementById(`${prefix}-xai-summary`);
    if (sumEl) sumEl.textContent = evt.subgraph.explanation_text;
  }

  if (!cyInstance || !evt.subgraph || !evt.subgraph.nodes) return;
  const attackers = evt.subgraph.nodes.filter((n) => n.role === "attacker_source");
  const gateways = evt.subgraph.nodes.filter((n) => n.role === "target_gateway");
  const normals = evt.subgraph.nodes.filter((n) => n.role !== "attacker_source" && n.role !== "target_gateway");

  const elements = [];
  const placeColumn = (list, xPos, gapY) => {
    const mid = (list.length - 1) / 2.0;
    list.forEach((n, idx) => {
      elements.push({
        data: {
          id: n.id,
          label: n.label || n.id,
          role: n.role,
          importance: n.importance || 0.5,
        },
        position: { x: xPos, y: 140 + (idx - mid) * gapY },
      });
    });
  };

  placeColumn(attackers, 95, 92);
  placeColumn(gateways, 310, 95);
  placeColumn(normals, 525, 78);

  evt.subgraph.edges.forEach((e, idx) => {
    const isMal = e.is_malicious !== false;
    const lbl = isMal
      ? `XAI: ${e.combined_score.toFixed(2)} | ${e.service_bucket || ""}`
      : `XAI: ${e.combined_score.toFixed(2)} (Bình thường)`;
    elements.push({
      data: {
        id: `${prefix}_e_${idx}`,
        source: e.source,
        target: e.target,
        score: e.combined_score,
        isMalicious: isMal,
        label: lbl,
      },
    });
  });
  cyInstance.elements().remove();
  cyInstance.add(elements);
  cyInstance.layout({ name: "preset", fit: true, padding: 36 }).run();
}

function renderLayerDeltas(layerDeltas) {
  const container = document.getElementById("layer-deltas");
  container.innerHTML = "";
  const entries = [
    ["classifier_head_incremental", "Classifier Head [Lớp mở rộng K≥5]", "#a855f7"],
    ["classifier_head_base_4cls", "Classifier Head [4 Lớp gốc]", "#38bdf8"],
    ["classifier_hidden", "Classifier Hidden", "#22c55e"],
    ["gat2", "GATv2Conv Layer 2", "#f59e0b"],
    ["gat1", "GATv2Conv Layer 1", "#fb923c"],
    ["encoders", "Node & Edge Encoders", "#64748b"],
  ];
  const vals = entries.map(([k]) => (layerDeltas && layerDeltas[k] ? layerDeltas[k] : 0));
  const maxVal = Math.max(0.1, ...vals);

  entries.forEach(([key, label, color], i) => {
    const v = vals[i];
    const pct = Math.min(100, (v / maxVal) * 100);
    const row = document.createElement("div");
    row.className = "layer-bar-row";
    row.innerHTML = `
      <span style="color:${key === 'classifier_head_incremental' ? '#d8b4fe' : '#cbd5e1'}; font-weight:${key === 'classifier_head_incremental' ? 700 : 400}">${label}</span>
      <div class="bar-bg"><div class="bar-fill" style="width:${pct.toFixed(1)}%; background:${color}"></div></div>
      <span style="text-align:right; font-variant-numeric:tabular-nums">${v.toFixed(4)}</span>
    `;
    container.appendChild(row);
  });
}

function renderClientCard(st) {
  const cid = st.client_id;
  let box = document.getElementById(`box-${cid}`);
  if (!box) {
    box = document.createElement("div");
    box.className = "client-box";
    box.id = `box-${cid}`;
    document.getElementById("clients-grid").appendChild(box);
  }
  const stateColor =
    st.fl_state === "HOT_RELOADED"
      ? "green"
      : st.fl_state === "LOCAL_TRAINING" || st.fl_state === "UPLOADING_WEIGHTS"
      ? "purple"
      : "cyan";

  const numCls = (st.class_names || currentSchema.class_names).length;
  box.innerHTML = `
    <div class="c-head">
      <strong>${cid.toUpperCase()} — ${st.domain}</strong>
      <span class="badge ${stateColor}">${st.fl_state}</span>
    </div>
    <div class="c-meta">
      <span>Model: <strong style="color:${st.model_version > 1 ? '#4ade80' : '#7dd3fc'}">v${st.model_version} (${numCls} cls)</strong></span>
      <span>Target: <strong>:${st.target_port}</strong></span>
      <span>Pending OOD: <strong style="color:${st.pending_ood_count > 0 ? '#fbbf24' : '#4ade80'}">${st.pending_ood_count || 0}</strong></span>
      <span>Confirmed Buffer: <strong>${st.untrained_new_samples || 0} / ${st.local_buffer_threshold || 5}</strong></span>
      <span>Total Confirmed: <strong>${st.confirmed_new_samples_total || 0} mẫu</strong></span>
      <span>Last Pred: <strong style="color:${st.last_is_ood ? '#fbbf24' : '#e2e8f0'}">${st.last_prediction}</strong></span>
    </div>
    <div style="margin-top:8px; display:flex; justify-content:space-between; font-size:0.74rem;">
      <span style="color:#4ade80">Raw Sent: 0 B | Mode: ${st.triage_mode || "STRICT_HITL"}</span>
      <a href="${st.ui_url}" target="_blank" style="color:#38bdf8; text-decoration:none;">Mở Client UI ↗</a>
    </div>
  `;
}

function addTimelineLog(text, color = "#7dd3fc") {
  const box = document.getElementById("fl-timeline-box");
  const div = document.createElement("div");
  div.className = "log-entry";
  div.style.color = color;
  div.textContent = `[${new Date().toLocaleTimeString()}] ${text}`;
  box.prepend(div);
  while (box.children.length > 40) box.removeChild(box.lastChild);
}

function appendFLRoundRows(evt) {
  const tbody = document.getElementById("fl-rounds-tbody");
  if (tbody.querySelector("td[colspan]")) tbody.innerHTML = "";
  const isFCIL = evt.branch_mode === "FCIL_NEW_CLASS";
  const isPublished = evt.is_published !== false;
  const verTag = isPublished
    ? `<span class="badge green" style="padding:1px 6px; font-size:0.7rem;">✓ v${evt.new_model_version}</span>`
    : `<span style="color:#94a3b8; font-size:0.76rem;">(staging)</span>`;
  for (const c of evt.clients || []) {
    const incWeights = c.incremental_class_weights || {};
    const incStr = Object.keys(incWeights).length
      ? Object.entries(incWeights)
          .map(([k, v]) => `${k}:${(v * 100).toFixed(0)}%`)
          .join(", ")
      : "-";
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><strong>S${evt.session_id} R${evt.round_in_session}/${evt.total_rounds_in_session}</strong> ${verTag}</td>
      <td><span class="badge ${isFCIL ? 'purple' : 'cyan'}">${isFCIL ? 'FCIL K+1' : '4-Cls Drift'}</span></td>
      <td><strong>${c.client_id}</strong> (${c.domain})</td>
      <td>${c.new_samples} / ${c.replay_samples}</td>
      <td>${c.local_loss.toFixed(4)}</td>
      <td><strong>${(c.agg_weight_fedavg * 100).toFixed(1)}%</strong> (${c.total_examples})</td>
      <td style="color:${incStr !== '-' ? '#d8b4fe' : '#64748b'}; font-weight:700">${incStr}</td>
      <td>${c.weight_delta_l2.toFixed(3)}</td>
    `;
    tbody.prepend(tr);
  }
}

function appendAlertRow(evt) {
  const m = evt.xai_metrics;
  if (!m) return;
  const tbody = document.getElementById("alerts-tbody");
  if (tbody.querySelector("td[colspan]")) tbody.innerHTML = "";

  edgeLatSamples.push(m.edge_latency_ms);
  const avgEdge = edgeLatSamples.reduce((a, b) => a + b, 0) / edgeLatSamples.length;
  document.getElementById("kpi-edge-avg").textContent = `${avgEdge.toFixed(1)} ms`;
  if (document.getElementById("kpi-latency-save").textContent === "-") {
    document.getElementById("kpi-latency-save").textContent = `${avgEdge.toFixed(1)} ms (Edge)`;
  }

  const pred = evt.prediction || {};
  const tr = document.createElement("tr");
  if (evt.event_id) tr.dataset.eventId = evt.event_id;
  const tStr = new Date(evt.timestamp || Date.now()).toLocaleTimeString();
  const badgeCls = pred.is_ood ? "amber" : pred.class_id >= 4 ? "purple" : "red";

  tr.innerHTML = `
    <td>${tStr}</td>
    <td><strong>${evt.client_id}</strong> / ${evt.domain}</td>
    <td>v${evt.model_version}</td>
    <td><span class="badge ${badgeCls}">${pred.label}</span></td>
    <td style="color:${pred.is_ood ? '#fbbf24' : '#4ade80'}; font-weight:700">${(pred.min_prototype_dist || 0).toFixed(3)}</td>
    <td>${(pred.energy_score || 0).toFixed(2)} / ${(pred.entropy || 0).toFixed(2)}</td>
    <td><strong>${m.fidelity_plus.toFixed(3)}</strong></td>
    <td>${m.fidelity_minus.toFixed(3)}</td>
    <td>${m.sparsity_pct.toFixed(1)}%</td>
    <td style="color:#4ade80; font-weight:700">${m.edge_latency_ms} ms</td>
    <td style="color:#4ade80">✓ Zero IP Leak</td>
  `;
  tbody.prepend(tr);
  while (tbody.children.length > 30) tbody.removeChild(tbody.lastChild);
}

function handlePendingOodPruned(evt) {
  const prunedIds = new Set(evt.pruned_event_ids || []);
  if (prunedIds.size > 0) {
    const tbody = document.getElementById("alerts-tbody");
    Array.from(tbody.querySelectorAll("tr[data-event-id]")).forEach((row) => {
      if (prunedIds.has(row.dataset.eventId)) row.remove();
    });
    if (tbody.children.length === 0) {
      tbody.innerHTML = `<tr><td colspan="11" style="color:var(--muted); text-align:center;">Chưa nhận được cảnh báo XAI nào từ Edge Clients</td></tr>`;
    }
  }
  const box = document.getElementById(`box-${evt.client_id}`);
  if (box) {
    const spans = box.querySelectorAll(".c-meta span");
    spans.forEach((sp) => {
      if (sp.textContent.includes("Pending OOD:")) {
        const rem = evt.remaining_pending_ood_count || 0;
        sp.innerHTML = `Pending OOD: <strong style="color:${rem > 0 ? '#fbbf24' : '#4ade80'}">${rem}</strong>`;
      }
    });
  }
  addTimelineLog(`[${evt.client_id}] ${evt.message}`, "#4ade80");
}

function updateFLWeightEvent(evt) {
  const numCls = (evt.class_names || currentSchema.class_names).length;
  const isPublished = evt.is_published !== false;
  if (isPublished) {
    document.getElementById("global-ver-badge").textContent = `Model v${evt.new_model_version} (${numCls} cls)`;
    document.getElementById("kpi-ver").textContent = `v${evt.new_model_version} (${numCls} Classes)`;
  }
  document.getElementById("kpi-rounds").textContent = evt.round_id;
  document.getElementById("kpi-global-delta").textContent = evt.global_weight_delta_l2.toFixed(4);
  document.getElementById("kpi-inc-delta").textContent = (evt.incremental_head_delta_l2 || 0).toFixed(4);
  document.getElementById("agg-strategy-badge").textContent = evt.strategy || "Standard FedAvg + FedRS";
  totalWeightKb += evt.total_weight_payload_kb || 0;
  document.getElementById("kpi-weight-kb").textContent = `${totalWeightKb.toFixed(1)} KB`;
  renderLayerDeltas(evt.layer_deltas);
  appendFLRoundRows(evt);
  addTimelineLog(
    `[S${evt.session_id} R${evt.round_in_session}/${evt.total_rounds_in_session}] ${evt.strategy} -> ${
      isPublished ? `✓ Published v${evt.new_model_version}` : "(staging)"
    } | ||ΔW||₂=${evt.global_weight_delta_l2}`,
    isPublished ? "#4ade80" : "#93c5fd"
  );
}

function updateAutoButton() {
  const btn = document.getElementById("btn-auto-fl");
  btn.textContent = autoFlEnabled ? "Event-FL: ON" : "Event-FL: PAUSED";
  btn.className = autoFlEnabled ? "green-btn" : "amber-btn";
}

async function toggleAutoFL() {
  autoFlEnabled = !autoFlEnabled;
  await fetch("/api/fl/auto-mode", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ enabled: autoFlEnabled }),
  });
  updateAutoButton();
}

async function submitSOCTriageExisting() {
  const clientId = document.getElementById("triage-client-a").value;
  const classId = Number(document.getElementById("triage-existing-class").value);
  const res = await fetch("/api/soc/triage", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      client_id: clientId,
      action: "assign_existing",
      target_class_id: classId,
      trigger_fl_if_ready: true,
    }),
  });
  const data = await res.json();
  if (!res.ok) {
    addTimelineLog(`[TRIAGE ERROR] ${data.detail}`, "#f87171");
    return;
  }
  addTimelineLog(`[SOC HITL Branch A] ${clientId} OOD -> Existing Class #${data.target_class_id} '${data.target_class_name}'`, "#38bdf8");
}

async function submitSOCTriageNewClass() {
  const clientId = document.getElementById("triage-client-b").value;
  const newName = document.getElementById("triage-new-class-name").value.trim();
  if (!newName) return;
  const res = await fetch("/api/soc/triage", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      client_id: clientId,
      action: "create_new_class",
      new_class_name: newName,
      trigger_fl_if_ready: true,
    }),
  });
  const data = await res.json();
  if (!res.ok) {
    addTimelineLog(`[TRIAGE ERROR] ${data.detail}`, "#f87171");
    return;
  }
  if (data.schema) renderSchema(data.schema);
  addTimelineLog(`[SOC HITL Branch B] Registered Class #${data.target_class_id} '${data.target_class_name}' -> ${clientId}`, "#d8b4fe");
}

async function manualTriggerFL() {
  const res = await fetch("/api/fl/trigger", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ rounds_per_session: 3, local_epochs: 3, learning_rate: 0.0025 }),
  });
  const data = await res.json();
  addTimelineLog(`[SOC TRIGGER] ${data.message || data.detail}`, "#fcd34d");
}

async function runOfflineBenchmark() {
  addTimelineLog("[OFFLINE BENCHMARK] Running synthetic Edge vs Cloud XAI baseline (0 B live client data)...", "#38bdf8");
  const res = await fetch("/api/benchmark/offline-xai", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ simulated_wan_rtt_ms: 85.0 }),
  });
  const data = await res.json();
  if (res.ok) applyOfflineBenchmark(data);
}

function applyOfflineBenchmark(data) {
  document.getElementById("kpi-cloud-avg").textContent =
    `Edge ${data.edge_baseline_ms}ms vs Cloud ${data.cloud_latency_ms}ms`;
  document.getElementById("kpi-latency-save").textContent =
    `Giảm ${data.latency_reduction_pct}% trễ (Offline)`;
  addTimelineLog(
    `[OFFLINE BASELINE] Edge=${data.edge_baseline_ms}ms vs Cloud=${data.cloud_latency_ms}ms (-${data.latency_reduction_pct}% | Fid+=${data.fidelity_plus})`,
    "#4ade80"
  );
}

async function resetAllModels() {
  if (!confirm("Reset Global Model, Global Schema Registry và toàn bộ Edge Clients về Base 4-Class v1?")) {
    return;
  }
  const res = await fetch("/api/system/reset", { method: "POST" });
  const data = await res.json();
  if (!res.ok) {
    addTimelineLog(`[RESET FAILED] ${data.detail || "Error"}`, "#f87171");
    return;
  }
  applyLocalServerReset(data.reset_clients || [], data.schema);
}

function applyLocalServerReset(resetClients = [], schema = null) {
  edgeLatSamples = [];
  totalWeightKb = 0;
  renderSchema(
    schema || {
      schema_version: 1,
      class_names: ["Normal", "DDoS", "DoS", "Reconnaissance"],
      num_classes: 4,
    }
  );
  document.getElementById("fl-gate-badge").textContent = "WAITING_FOR_TRIGGER";
  document.getElementById("global-ver-badge").textContent = "Model v1 (4 cls)";
  document.getElementById("kpi-ver").textContent = "v1 (4 Classes Base)";
  document.getElementById("kpi-rounds").textContent = "0";
  document.getElementById("kpi-inc-delta").textContent = "0.000";
  document.getElementById("kpi-global-delta").textContent = "0.000";
  document.getElementById("kpi-weight-kb").textContent = "0 KB";
  document.getElementById("kpi-latency-save").textContent = "-";
  document.getElementById("kpi-edge-avg").textContent = "-";
  document.getElementById("kpi-cloud-avg").textContent = "Chưa chạy";

  renderLayerDeltas({});
  document.getElementById("fl-rounds-tbody").innerHTML =
    `<tr><td colspan="8" style="color:var(--muted); text-align:center;">Chưa có vòng huấn luyện FL nào diễn ra</td></tr>`;
  document.getElementById("alerts-tbody").innerHTML =
    `<tr><td colspan="11" style="color:var(--muted); text-align:center;">Chưa nhận được cảnh báo XAI nào từ Edge Clients</td></tr>`;

  if (cySmartHome) cySmartHome.elements().remove();
  if (cySmartFactory) cySmartFactory.elements().remove();
  for (const prefix of ["sh", "sf"]) {
    const b = document.getElementById(`${prefix}-pred-badge`);
    b.textContent = "Chờ cảnh báo";
    b.className = "badge green";
    document.getElementById(`${prefix}-ood`).textContent = "-";
    document.getElementById(`${prefix}-fidp`).textContent = "-";
    document.getElementById(`${prefix}-spa`).textContent = "-";
    document.getElementById(`${prefix}-lat`).textContent = "-";
    const sumEl = document.getElementById(`${prefix}-xai-summary`);
    if (sumEl) sumEl.textContent = "Chưa có cảnh báo — Đang chờ sự kiện tấn công mới.";
  }
  document.getElementById("fl-timeline-box").innerHTML = "";
  addTimelineLog(
    `[SYSTEM RESET] Server + Clients (${resetClients.join(", ") || "all"}) đã quay về Base 4-Class v1!`,
    "#4ade80"
  );
}

function connectWS() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws/dashboard`);
  ws.onopen = () => {
    const el = document.getElementById("ws-badge");
    el.textContent = "Live SOC Connected";
    el.className = "badge green";
  };
  ws.onclose = () => {
    const el = document.getElementById("ws-badge");
    el.textContent = "Reconnecting...";
    el.className = "badge amber";
    setTimeout(connectWS, 2000);
  };
  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.event_type === "initial_snapshot") {
      if (msg.schema) renderSchema(msg.schema);
      autoFlEnabled = msg.fl.auto_fl_enabled;
      updateAutoButton();
      const numCls = (msg.schema || currentSchema).num_classes;
      document.getElementById("fl-gate-badge").textContent = msg.fl.state;
      document.getElementById("global-ver-badge").textContent = `Model v${msg.fl.model_version} (${numCls} cls)`;
      document.getElementById("kpi-ver").textContent = `v${msg.fl.model_version} (${numCls} Classes)`;
      document.getElementById("kpi-rounds").textContent = msg.fl.current_round;
      document.getElementById("kpi-proto-cnt").textContent = msg.prototype_count || 0;

      Object.values(msg.network.client_states || {}).forEach(renderClientCard);
      (msg.fl.round_history || []).forEach(updateFLWeightEvent);
      Object.entries(msg.network.domain_latest_xai || {}).forEach(([dom, alert]) =>
        renderDomainGraph(dom, alert)
      );
      (msg.network.recent_alerts || []).slice().reverse().forEach(appendAlertRow);
    } else if (msg.event_type === "schema_updated") {
      if (msg.schema) renderSchema(msg.schema);
      addTimelineLog(msg.message, "#d8b4fe");
    } else if (msg.event_type === "client_status") {
      renderClientCard(msg);
    } else if (msg.event_type === "fl_lifecycle") {
      document.getElementById("fl-gate-badge").textContent =
        msg.stage === "SESSION_ABORTED" ? "WAITING_FOR_TRIGGER" : msg.stage;
      const logColor =
        msg.stage === "SESSION_ABORTED"
          ? "#f87171"
          : msg.stage === "SOC_TRIAGE_APPLIED"
          ? "#d8b4fe"
          : "#7dd3fc";
      addTimelineLog(msg.message, logColor);
    } else if (msg.event_type === "fl_weight_update") {
      document.getElementById("fl-gate-badge").textContent =
        msg.is_published !== false ? "BROADCASTING_MODEL" : "ROUND_IN_PROGRESS";
      updateFLWeightEvent(msg);
    } else if (msg.event_type === "pending_ood_pruned") {
      handlePendingOodPruned(msg);
    } else if (msg.event_type === "fl_round_evaluated") {
      if (msg.session_completed) {
        document.getElementById("fl-gate-badge").textContent = "WAITING_FOR_TRIGGER";
      }
      addTimelineLog(msg.message, "#4ade80");
    } else if (msg.event_type === "fl_client_step") {
      addTimelineLog(`[${msg.client_id}] ${msg.message}`, "#c4b5fd");
    } else if (msg.event_type === "fl_auto_mode_changed") {
      autoFlEnabled = msg.auto_fl_enabled;
      updateAutoButton();
    } else if (msg.event_type === "offline_benchmark_result") {
      applyOfflineBenchmark(msg);
    } else if (msg.event_type === "demo_reset") {
      applyLocalServerReset(msg.reset_clients || [], msg.schema);
    } else if (msg.event_type === "xai_alert") {
      renderDomainGraph(msg.domain, msg);
      appendAlertRow(msg);
    }
  };
}

cySmartHome = makeCy("cy-smart-home");
cySmartFactory = makeCy("cy-smart-factory");
renderSchema(currentSchema);
renderLayerDeltas({});
connectWS();
