const BASE_COLORS = ["#22c55e", "#f97316", "#ef4444", "#38bdf8", "#a855f7", "#ec4899", "#eab308"];

let classNames = ["Normal", "DDoS", "DoS", "Reconnaissance"];
let lossPoints = [];
let cy = null;
let lastModelVersion = 1;

function initCytoscape() {
  if (typeof cytoscape === "undefined") return;
  cy = cytoscape({
    container: document.getElementById("local-cy"),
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
          label: "data(scoreLabel)",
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
          label: "data(scoreLabel)",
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

function updateClassDropdown() {
  const sel = document.getElementById("edge-existing-class");
  if (!sel) return;
  const prev = sel.value;
  sel.innerHTML = "";
  classNames.forEach((name, idx) => {
    const opt = document.createElement("option");
    opt.value = String(idx);
    opt.textContent = `${idx}: ${name}`;
    sel.appendChild(opt);
  });
  sel.value = prev !== "" && Number(prev) < classNames.length ? prev : "2";
}

function renderSubgraph(subgraph) {
  if (subgraph && subgraph.explanation_text) {
    const sumEl = document.getElementById("local-xai-summary");
    if (sumEl) sumEl.textContent = subgraph.explanation_text;
  }
  if (!cy || !subgraph || !subgraph.nodes || subgraph.nodes.length === 0) return;

  // Deterministic 3-Column Topology: Left = Attackers, Center = Victim Gateway, Right = Normal IoT
  const attackers = subgraph.nodes.filter((n) => n.role === "attacker_source");
  const gateways = subgraph.nodes.filter((n) => n.role === "target_gateway");
  const normals = subgraph.nodes.filter((n) => n.role !== "attacker_source" && n.role !== "target_gateway");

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
        position: { x: xPos, y: 130 + (idx - mid) * gapY },
      });
    });
  };

  placeColumn(attackers, 95, 92);
  placeColumn(gateways, 310, 95);
  placeColumn(normals, 525, 78);

  subgraph.edges.forEach((e, idx) => {
    const isMal = e.is_malicious !== false;
    const lbl = isMal
      ? `XAI: ${e.combined_score.toFixed(2)} | ${e.service_bucket || ""}`
      : `XAI: ${e.combined_score.toFixed(2)} (Bình thường)`;
    elements.push({
      data: {
        id: `e_${idx}`,
        source: e.source,
        target: e.target,
        score: e.combined_score,
        isMalicious: isMal,
        scoreLabel: lbl,
      },
    });
  });

  cy.elements().remove();
  cy.add(elements);
  cy.layout({ name: "preset", fit: true, padding: 34 }).run();
}

function renderProbBars(probs) {
  const container = document.getElementById("prob-bars");
  container.innerHTML = "";
  classNames.forEach((cname, idx) => {
    const val = probs && probs[cname] !== undefined ? probs[cname] : 0;
    const pct = (val * 100).toFixed(1);
    const color = BASE_COLORS[idx % BASE_COLORS.length];
    const row = document.createElement("div");
    row.className = "prob-row";
    row.innerHTML = `
      <span style="color:${idx >= 4 ? '#d8b4fe' : '#cbd5e1'}; font-weight:${val > 0.5 ? 700 : 400}">${cname}</span>
      <div class="prob-bar-bg"><div class="prob-bar-fill" style="width:${pct}%; background:${color}"></div></div>
      <span style="text-align:right; font-variant-numeric:tabular-nums">${pct}%</span>
    `;
    container.appendChild(row);
  });
}

function setFLStage(stage) {
  const order = ["IDLE", "RECEIVING_GLOBAL", "LOCAL_TRAINING", "UPLOADING_WEIGHTS", "HOT_RELOADED"];
  const idx = order.indexOf(stage);
  document.getElementById("fl-state-badge").textContent = stage;
  document.querySelectorAll(".stepper .step").forEach((el) => {
    const sIdx = order.indexOf(el.dataset.stage);
    el.classList.remove("active", "done");
    if (sIdx === idx) el.classList.add("active");
    else if (idx > 0 && sIdx < idx) el.classList.add("done");
  });
}

function renderLossChart() {
  const svg = document.getElementById("loss-chart");
  if (!lossPoints.length) {
    svg.innerHTML = `<text x="230" y="72" text-anchor="middle" fill="#64748b" font-size="12">Chưa có vòng Local Training nào</text>`;
    return;
  }
  const W = 460, H = 135, padL = 38, padR = 16, padT = 16, padB = 24;
  const maxLoss = Math.max(0.5, ...lossPoints.map((p) => p.loss));
  const n = Math.max(1, lossPoints.length - 1);
  const pts = lossPoints.map((p, i) => {
    const x = padL + (i / n) * (W - padL - padR);
    const y = padT + (1 - p.loss / maxLoss) * (H - padT - padB);
    return { x, y, ...p };
  });
  const pathD = pts.map((p, i) => `${i === 0 ? "M" : "L"}${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");
  let html = `
    <line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="#233354" />
    <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="#233354" />
    <text x="6" y="${padT + 8}" fill="#94a3b8" font-size="9">${maxLoss.toFixed(2)}</text>
    <text x="14" y="${H - padB}" fill="#94a3b8" font-size="9">0.0</text>
    <path d="${pathD}" fill="none" stroke="#38bdf8" stroke-width="2.2" />
  `;
  for (const p of pts) {
    html += `<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="3.5" fill="#22c55e" />`;
    html += `<text x="${p.x.toFixed(1)}" y="${H - 8}" text-anchor="middle" fill="#94a3b8" font-size="8.5">R${p.round_in_session || 1}E${p.epoch}</text>`;
  }
  const latest = pts[pts.length - 1];
  html += `<text x="${W - padR}" y="13" text-anchor="end" fill="#7dd3fc" font-size="10">S${latest.session_id || 1} R${latest.round_in_session || 1} | Loss: ${latest.loss} | Acc: ${latest.acc}% (${latest.mode})</text>`;
  svg.innerHTML = html;
}

function prependLog(boxId, text, color = "#cbd5e1") {
  const box = document.getElementById(boxId);
  const div = document.createElement("div");
  div.className = "log-entry";
  div.style.color = color;
  div.textContent = text;
  box.prepend(div);
  while (box.children.length > 25) box.removeChild(box.lastChild);
}

function updateStatusUI(st) {
  if (!st) return;
  if (st.class_names && st.class_names.length) {
    classNames = st.class_names;
    updateClassDropdown();
  }
  const numCls = classNames.length;
  document.getElementById("client-title").textContent = `${st.client_id.toUpperCase()} — Edge Monitor`;
  document.title = `${st.client_id.toUpperCase()} (${st.domain}) — Federated GAT`;
  document.getElementById("domain-badge").textContent = st.domain;
  document.getElementById("capture-badge").textContent = `Kali Target :${st.target_port}`;
  document.getElementById("kali-cmd-slow").textContent =
    `slowhttptest -c 150 -H -i 5 -r 50 -t GET -u http://<WINDOWS_IP>:${st.target_port}/iot/sensor -x 24 -p 3`;
  document.getElementById("kali-cmd-syn").textContent =
    `sudo hping3 -S -p ${st.target_port} -i u20000 -d 120 <WINDOWS_IP>`;

  const mv = st.model_version || 1;
  document.getElementById("model-ver-badge").textContent = `Model v${mv} (${numCls} cls)`;
  document.getElementById("kpi-model-ver").textContent = `v${mv} (${numCls} Classes)`;
  if (mv > lastModelVersion) {
    lastModelVersion = mv;
    const card = document.getElementById("kpi-model-card");
    card.classList.remove("pulse-upgrade");
    void card.offsetWidth;
    card.classList.add("pulse-upgrade");
  }

  document.getElementById("kpi-confirmed-seen").textContent = `${st.confirmed_new_samples_total || 0} mẫu`;
  document.getElementById("kpi-pending-ood").textContent = st.pending_ood_count || 0;
  document.getElementById("triage-pending-badge").textContent = `${st.pending_ood_count || 0} mẫu chờ duyệt`;
  document.getElementById("active-cluster-hint").textContent = st.active_cluster_label
    ? `| Đang gom cụm đã duyệt: '${st.active_cluster_label}'`
    : "";

  const bufCur = st.untrained_new_samples || 0;
  const bufThr = st.local_buffer_threshold || 5;
  document.getElementById("kpi-buffer").textContent = `${bufCur} / ${bufThr} mẫu`;
  document.getElementById("buffer-bar").style.width = `${Math.min(100, (bufCur / Math.max(1, bufThr)) * 100)}%`;
  const bufHint = document.getElementById("kpi-buffer-hint");
  if (bufHint) {
    if (bufCur === 0 && (st.confirmed_new_samples_total || 0) > 0) {
      bufHint.textContent = `Đã chạy FL xong (${st.confirmed_new_samples_total} mẫu trong Replay) — về 0 chờ đợt mới`;
      bufHint.style.color = "#4ade80";
    } else if (bufCur === 0 && (st.pending_ood_count || 0) > 0) {
      bufHint.textContent = `Đang có ${st.pending_ood_count} mẫu OOD chờ bấm duyệt ở mục 1 bên dưới`;
      bufHint.style.color = "#fbbf24";
    } else {
      bufHint.textContent = "Đủ 5 mẫu đã duyệt sẽ tự chạy 1 phiên FL (3 vòng → +1 version)";
      bufHint.style.color = "var(--muted)";
    }
  }
  document.getElementById("kpi-pkts").textContent = `${st.packets_captured || 0} gói`;
  document.getElementById("val-graphs").textContent = st.graphs_processed || 0;

  if (st.extra) {
    if (st.extra.total_weight_kb_sent !== undefined) {
      document.getElementById("kpi-weights-kb").textContent = `${st.extra.total_weight_kb_sent} KB`;
    }
    if (st.extra.prototype_count !== undefined) {
      document.getElementById("kpi-protos").textContent = st.extra.prototype_count;
    }
    if (st.extra.last_probs) {
      renderProbBars(st.extra.last_probs);
    }
    if (st.extra.last_min_proto_dist !== undefined) {
      document.getElementById("val-proto-dist").textContent = st.extra.last_min_proto_dist.toFixed(3);
    }
  }
  setFLStage(st.fl_state || "IDLE");
}

function handleInferenceEvent(evt) {
  const pred = evt.prediction;
  if (!pred) return;
  renderProbBars(pred.probabilities);
  document.getElementById("val-proto-dist").textContent = (pred.min_prototype_dist || 0).toFixed(3);
  document.getElementById("val-entropy").textContent = `${(pred.energy_score || 0).toFixed(2)} / ${(pred.entropy || 0).toFixed(2)}`;
  const badge = document.getElementById("pred-badge");
  badge.textContent = `${pred.label} (${(pred.confidence * 100).toFixed(1)}%)`;
  badge.className =
    "badge " + (pred.is_ood ? "amber" : pred.class_id >= 4 ? "purple" : pred.is_attack ? "red" : "green");

  const oodEl = document.getElementById("val-ood");
  oodEl.textContent = pred.is_ood ? `OOD! (${pred.ood_reason})` : "In-Distribution";
  oodEl.style.color = pred.is_ood ? "#fbbf24" : "#4ade80";

  if (evt.xai_metrics) {
    document.getElementById("m-fid-p").textContent = evt.xai_metrics.fidelity_plus.toFixed(3);
    document.getElementById("m-fid-m").textContent = evt.xai_metrics.fidelity_minus.toFixed(3);
    document.getElementById("m-spa").textContent = `${evt.xai_metrics.sparsity_pct.toFixed(1)}%`;
    document.getElementById("m-edge-ms").textContent = `${evt.xai_metrics.edge_latency_ms} ms`;
  }
  if (evt.subgraph) renderSubgraph(evt.subgraph);
  fetchState();
}

async function fetchState() {
  try {
    const res = await fetch("/api/state");
    if (!res.ok) return;
    const snap = await res.json();
    if (snap.class_names) {
      classNames = snap.class_names;
      updateClassDropdown();
    }
    updateStatusUI(snap.status);
  } catch (_) {}
}

async function quarantineLastAsOOD() {
  const res = await fetch("/api/quarantine-last", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ count: 5 }),
  });
  const data = await res.json();
  prependLog("fl-log-box", data.message || "[SOC OVERRIDE] Updated OOD queue", "#fbbf24");
  fetchState();
}

async function edgeTriageExisting() {
  const classId = Number(document.getElementById("edge-existing-class").value);
  const res = await fetch("/api/triage", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ action: "assign_existing", target_class_id: classId, trigger_fl_if_ready: true }),
  });
  const data = await res.json();
  if (!res.ok) {
    prependLog("fl-log-box", `[TRIAGE BỊ CHẶN] ${data.detail || "Không có mẫu OOD chờ duyệt"}`, "#f87171");
    return;
  }
  prependLog("fl-log-box", `[HITL Branch A] Assigned OOD -> '${data.target_class_name}'`, "#38bdf8");
  fetchState();
}

async function edgeTriageNewClass() {
  const name = document.getElementById("edge-new-class-name").value.trim();
  if (!name) return;
  const res = await fetch("/api/triage", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ action: "create_new_class", new_class_name: name, trigger_fl_if_ready: true }),
  });
  const data = await res.json();
  if (!res.ok) {
    prependLog("fl-log-box", `[TRIAGE BỊ CHẶN] ${data.detail || "Không có mẫu OOD chờ duyệt"}`, "#f87171");
    return;
  }
  prependLog("fl-log-box", `[HITL Branch B] Registered NEW Class #${data.target_class_id} '${data.target_class_name}'`, "#d8b4fe");
  fetchState();
}

async function syncWithServer() {
  const res = await fetch("/api/sync", { method: "POST" });
  const data = await res.json();
  prependLog("fl-log-box", `[SYNC] Synced with Server: v${data.model_version || 1} (${(data.class_names || classNames).length} classes)`, "#4ade80");
  fetchState();
}

async function triggerDryRun(style, bursts) {
  prependLog("pkt-log-box", `[Dry-Run] Injecting ${bursts}x ${style} Kali burst...`, "#f87171");
  await fetch("/api/dry-run/kali", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ attack_style: style, bursts }),
  });
}

async function replayBase(classId) {
  await fetch("/api/replay-base", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ class_id: classId }),
  });
}

async function resetClientModel() {
  if (!confirm("Reset mô hình GAT và xóa local confirmed buffer của Client này về Base 4-Class v1?")) return;
  await fetch("/api/reset", { method: "POST" });
}

function applyClientReset(snap) {
  lastModelVersion = 1;
  lossPoints = [];
  classNames = ["Normal", "DDoS", "DoS", "Reconnaissance"];
  updateClassDropdown();
  renderLossChart();
  if (cy) cy.elements().remove();
  document.getElementById("kpi-swap-hint").textContent = "Đã reset về Base 4-Class Model v1";
  document.getElementById("pred-badge").textContent = "Normal (100%)";
  document.getElementById("pred-badge").className = "badge green";
  document.getElementById("val-ood").textContent = "In-Distribution";
  document.getElementById("val-ood").style.color = "#4ade80";
  document.getElementById("m-fid-p").textContent = "-";
  document.getElementById("m-fid-m").textContent = "-";
  document.getElementById("m-spa").textContent = "-";
  const sumEl = document.getElementById("local-xai-summary");
  if (sumEl) {
    sumEl.textContent = "Chưa có cảnh báo tấn công — Sơ đồ sẽ chỉ rõ IP nào tấn công IP nào và loại trừ các thiết bị IoT bình thường.";
  }
  document.getElementById("fl-log-box").innerHTML =
    `<div class="log-entry" style="color:#4ade80">[RESET] Client đã quay về Base 4-Class v1!</div>`;
  document.getElementById("pkt-log-box").innerHTML =
    `<div class="log-entry" style="color:var(--muted)">Đang lắng nghe gói tin thực tế từ máy ảo Kali...</div>`;
  if (snap && snap.status) updateStatusUI(snap.status);
}

function connectWS() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws/client-ui`);
  ws.onopen = () => {
    const el = document.getElementById("ws-status");
    el.textContent = "Live WS Connected";
    el.className = "badge green";
  };
  ws.onclose = () => {
    const el = document.getElementById("ws-status");
    el.textContent = "Reconnecting...";
    el.className = "badge amber";
    setTimeout(connectWS, 2000);
  };
  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.event_type === "demo_reset") {
      applyClientReset(msg);
      return;
    }
    if (msg.event_type === "client_snapshot") {
      if (msg.class_names) {
        classNames = msg.class_names;
        updateClassDropdown();
      }
      updateStatusUI(msg.status);
      if (msg.fl_train_history && msg.fl_train_history.length) {
        lossPoints = msg.fl_train_history;
        renderLossChart();
      }
      if (msg.recent_events && msg.recent_events.length) {
        handleInferenceEvent(msg.recent_events[0]);
      }
      if (msg.fl_round_logs && msg.fl_round_logs.length) {
        document.getElementById("fl-log-box").innerHTML = "";
        msg.fl_round_logs.slice().reverse().forEach((l) => prependLog("fl-log-box", l.message || JSON.stringify(l), "#7dd3fc"));
      }
    } else if (msg.event_type === "client_status") {
      updateStatusUI(msg);
    } else if (msg.event_type === "xai_alert" || msg.event_type === "inference_event") {
      handleInferenceEvent(msg);
    } else if (msg.event_type === "hitl_confirmed") {
      prependLog("fl-log-box", msg.message, "#fcd34d");
      fetchState();
    } else if (msg.event_type === "pending_ood_pruned") {
      const rem = msg.remaining_pending_ood_count || 0;
      document.getElementById("kpi-pending-ood").textContent = rem;
      document.getElementById("triage-pending-badge").textContent = `${rem} mẫu chờ duyệt`;
      prependLog("fl-log-box", msg.message, "#4ade80");
      fetchState();
    } else if (msg.event_type === "fl_local_epoch") {
      if (msg.round_in_session === 1 && msg.epoch === 1) lossPoints = [];
      lossPoints.push(msg);
      setFLStage("LOCAL_TRAINING");
      renderLossChart();
    } else if (msg.event_type === "fl_client_step") {
      setFLStage(msg.stage);
      const col = msg.stage === "HOT_RELOADED" ? "#4ade80" : "#7dd3fc";
      prependLog("fl-log-box", msg.message, col);
      if (msg.swap_latency_ms !== undefined) {
        document.getElementById("kpi-swap-hint").textContent =
          `Hot-Reloaded v${msg.model_version} (${msg.num_classes} cls) in ${msg.swap_latency_ms}ms | Base Acc: ${msg.eval_acc_base}%`;
      }
      fetchState();
    } else if (msg.event_type === "auto_fl_signal_sent") {
      prependLog("fl-log-box", `[EVENT-FL] ${msg.message} (${msg.branch_mode})`, "#fcd34d");
    } else if (msg.event_type === "packet_captured") {
      const p = msg.packet;
      document.getElementById("kpi-pkts").textContent = `${msg.capture.total_packets} gói`;
      prependLog(
        "pkt-log-box",
        `[LIVE] ${p.src} -> ${p.dst} | ${p.proto} flags=${p.flags} len=${p.len}${p.slow_http ? " [SLOW_HTTP]" : ""}`,
        p.slow_http ? "#d8b4fe" : "#93c5fd"
      );
    }
  };
}

initCytoscape();
updateClassDropdown();
renderProbBars({});
renderLossChart();
connectWS();
