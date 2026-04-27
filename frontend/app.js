// Single-page vanilla-JS frontend. Owns chat history; backend is stateless on /chat.
//
// Wires:
//   GET  /campaigns                 → left rail
//   POST /scan                      → snapshot feed
//   POST /apply                     → one of the snapshot card buttons
//   POST /escalate                  → another snapshot card button
//   POST /chat (SSE)                → streamed chat + live trajectory panel

const state = {
  campaigns: [],
  snapshotsById: {},   // snapshot_id -> snapshot
  activeSnapshotId: null,
  chatHistory: [],     // [{role, content}]
  currentTrajectoryId: null,
};

// ---------------------------------------------------------------------------
// DOM lookup
// ---------------------------------------------------------------------------

const $ = (sel) => document.querySelector(sel);
const el = {
  scanBtn:        $("#scan-btn"),
  resetBtn:       $("#reset-btn"),
  status:         $("#status"),
  campaignsList:  $("#campaigns-list"),
  feed:           $("#snapshots-feed"),
  chatLog:        $("#chat-log"),
  chatForm:       $("#chat-form"),
  chatInput:      $("#chat-input"),
  chatSend:       $("#chat-send"),
  chatContext:    $("#chat-context"),
  trajectoryList: $("#trajectory-list"),
  trajectoryId:   $("#trajectory-id"),
  confirmDialog:  $("#confirm-dialog"),
  confirmTitle:   $("#confirm-title"),
  confirmBody:    $("#confirm-body"),
};

// ---------------------------------------------------------------------------
// Boot
// ---------------------------------------------------------------------------

(async function init() {
  el.scanBtn.addEventListener("click", runScan);
  el.resetBtn.addEventListener("click", resetAll);
  el.chatForm.addEventListener("submit", onChatSubmit);
  await loadCampaigns();
})();

async function resetAll() {
  const ok = await openConfirm(
    "Reset to fresh demo state?",
    "This re-seeds the database and clears all in-memory state:\n" +
    "  • snapshot feed\n" +
    "  • chat history\n" +
    "  • trajectory log\n" +
    "  • applied / escalated actions audit log\n\n" +
    "Campaigns themselves stay (they're seed data)."
  );
  if (!ok) return;
  setStatus("resetting…");
  el.resetBtn.disabled = true;
  try {
    await fetch("/reset", { method: "POST" });
    // Clear local UI state.
    state.snapshotsById = {};
    state.activeSnapshotId = null;
    state.chatHistory = [];
    state.currentTrajectoryId = null;
    el.feed.innerHTML = "";
    el.chatLog.innerHTML = "";
    el.trajectoryList.innerHTML = "";
    el.trajectoryId.textContent = "";
    el.chatContext.textContent = "";
    el.chatInput.value = "";
    el.chatInput.disabled = true;
    el.chatSend.disabled = true;
    el.chatInput.placeholder = "Click a snapshot's Discuss button to start chatting…";
    setStatus("reset complete — press Run Scan to start fresh");
  } catch (err) {
    setStatus(`reset failed: ${err}`);
  } finally {
    el.resetBtn.disabled = false;
  }
}

async function loadCampaigns() {
  try {
    const r = await fetch("/campaigns");
    const data = await r.json();
    state.campaigns = data.campaigns;
    renderCampaigns();
  } catch (err) {
    setStatus(`failed to load campaigns: ${err}`);
  }
}

function renderCampaigns() {
  el.campaignsList.innerHTML = "";
  for (const c of state.campaigns) {
    const li = document.createElement("li");
    li.innerHTML = `
      <div>${escapeHtml(c.name)}</div>
      <div class="id">${escapeHtml(c.id)}</div>
    `;
    el.campaignsList.appendChild(li);
  }
}

function setStatus(msg) {
  el.status.textContent = msg || "";
}

// ---------------------------------------------------------------------------
// Scan
// ---------------------------------------------------------------------------

async function runScan() {
  setStatus("scanning…");
  el.scanBtn.disabled = true;
  try {
    const r = await fetch("/scan", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ reset_dedup: true }),
    });
    const data = await r.json();
    el.feed.innerHTML = "";   // overwrite — demo: each scan replaces the feed
    state.snapshotsById = {};
    for (const snap of data.snapshots) {
      state.snapshotsById[snap.snapshot_id] = snap;
      el.feed.appendChild(renderSnapshotCard(snap));
    }
    setStatus(`${data.snapshots.length} snapshot(s) — ${countAnomalous(data.snapshots)} with anomalies`);
  } catch (err) {
    setStatus(`scan failed: ${err}`);
  } finally {
    el.scanBtn.disabled = false;
  }
}

function countAnomalous(snaps) {
  return snaps.filter((s) => s.anomalies && s.anomalies.length > 0).length;
}

// ---------------------------------------------------------------------------
// Snapshot card
// ---------------------------------------------------------------------------

function renderSnapshotCard(snap) {
  const card = document.createElement("article");
  card.className = "snapshot-card " + cardClass(snap);
  card.dataset.snapshotId = snap.snapshot_id;

  const m = snap.headline_metrics || {};
  const cpaClass = vsTargetClass(m.vs_target_pct);
  const winClass = winRateClass(m.win_rate, m.baseline_win_rate);
  const time = new Date(snap.timestamp).toLocaleTimeString();

  card.innerHTML = `
    <div class="header">
      <h3>${escapeHtml(snap.campaign_name)} <span class="muted">· ${escapeHtml(snap.campaign_id)}</span></h3>
      <span class="timestamp">${time}</span>
    </div>
    <div class="metrics-row">
      <div class="m"><label>Spend (24h)</label><div class="v">$${fmt(m.spend_24h)}</div></div>
      <div class="m"><label>Conversions</label><div class="v">${fmt(m.conversions_24h)}</div></div>
      <div class="m"><label>CPA</label><div class="v ${cpaClass}">${m.cpa != null ? "$" + fmt(m.cpa) : "—"}</div></div>
      ${m.target_cpa != null ? `<div class="m"><label>Target CPA</label><div class="v">$${fmt(m.target_cpa)}</div></div>` : ""}
      ${m.vs_target_pct != null ? `<div class="m"><label>vs target</label><div class="v ${cpaClass}">${m.vs_target_pct >= 0 ? "+" : ""}${m.vs_target_pct.toFixed(1)}%</div></div>` : ""}
      <div class="m"><label>Win rate</label><div class="v ${winClass}">${(m.win_rate * 100).toFixed(0)}%</div></div>
    </div>
    ${renderAnomalyBadges(snap.anomalies)}
    ${renderHypotheses(snap.diagnosis)}
    ${renderActions(snap)}
  `;

  // Wire button handlers (delegated to the card root via closure data).
  card.querySelectorAll("[data-action]").forEach((btn) => {
    btn.addEventListener("click", () => onCardAction(snap, btn.dataset.action, btn.dataset.fixId));
  });
  return card;
}

function cardClass(snap) {
  if (!snap.anomalies || snap.anomalies.length === 0) return "is-routine";
  if (snap.escalation_available) return "is-escalation";
  return "is-anomalous";
}

function vsTargetClass(pct) {
  if (pct == null) return "";
  if (pct >= 30) return "bad";
  if (pct >= 10) return "warn";
  return "good";
}

function winRateClass(cur, base) {
  if (cur == null || base == null) return "";
  if (cur < base * 0.5) return "bad";
  if (cur < base * 0.8) return "warn";
  return "good";
}

function renderAnomalyBadges(anomalies) {
  if (!anomalies || anomalies.length === 0) {
    return `<div class="muted" style="font-size:12px;">All metrics on target. No anomalies detected.</div>`;
  }
  return `<div class="anomaly-row">${anomalies
    .map((a) => `<span class="badge ${a.severity}" title="${escapeHtml(a.description)}">${escapeHtml(a.kind)} · ${a.deviation_pct >= 0 ? "+" : ""}${a.deviation_pct.toFixed(0)}%</span>`)
    .join("")}</div>`;
}

function renderHypotheses(diagnosis) {
  if (!diagnosis || !diagnosis.hypotheses || diagnosis.hypotheses.length === 0) return "";
  const escBanner = diagnosis.should_escalate
    ? `<div class="badge warning" style="display:inline-block;margin-bottom:8px;">should_escalate · top conf ${diagnosis.overall_confidence.toFixed(2)} below threshold</div>`
    : "";
  return escBanner + diagnosis.hypotheses.map(renderHypothesis).join("");
}

function renderHypothesis(h) {
  const evList = (h.evidence || []).map((e) => `<li>${escapeHtml(e.description)}</li>`).join("");
  let fixHtml = "";
  if (h.suggested_fix) {
    const f = h.suggested_fix;
    const human = f.requires_human ? `<span class="badge warning">needs verification</span>` : `<span class="badge info">advertiser-side</span>`;
    fixHtml = `
      <div class="fix">
        <div><span class="label">Suggested fix:</span> <code>${escapeHtml(f.action)}</code> ${human}</div>
        <div style="margin-top:4px;">${escapeHtml(f.rationale)}</div>
      </div>
    `;
  }
  return `
    <div class="hypothesis">
      <div class="htop">
        <span class="name">${escapeHtml(h.name)}</span>
        <span class="conf">conf ${h.confidence.toFixed(2)}</span>
      </div>
      <div class="summary">${escapeHtml(h.summary)}</div>
      ${evList ? `<ul class="evidence">${evList}</ul>` : ""}
      ${fixHtml}
    </div>
  `;
}

function renderActions(snap) {
  // The agent only suggests; the advertiser applies manually in their console.
  // The card shows Discuss (always) and Escalate (only when the engine flags it).
  const buttons = [`<button data-action="discuss">Discuss in chat</button>`];
  if (snap.escalation_available) {
    buttons.push(`<button class="danger" data-action="escalate">Escalate</button>`);
  }
  return `<div class="actions">${buttons.join("")}</div>`;
}

// ---------------------------------------------------------------------------
// Card actions
// ---------------------------------------------------------------------------

async function onCardAction(snap, action, fixId) {
  if (action === "discuss") {
    setActiveSnapshot(snap);
    return;
  }
  if (action === "escalate") {
    setStatus(`escalating ${snap.campaign_id}…`);
    try {
      const r = await fetch("/escalate", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({
          campaign_id: snap.campaign_id,
          reason: "User-initiated escalation from snapshot card",
          trajectory_id: state.currentTrajectoryId,
        }),
      });
      const data = await r.json();
      if (data.escalated) {
        const next = (data.payload && data.payload.suggested_next_steps) || [];
        await openConfirm(
          `Escalation ticket #${data.action_id} created`,
          `Next steps for the human:\n\n${next.map((s, i) => `${i + 1}. ${s}`).join("\n")}\n\nFull trajectory_id: ${data.payload.full_trajectory_id || "(none)"}`
        );
        setStatus(`escalated (action_id=${data.action_id})`);
      } else {
        setStatus(`escalate returned: ${JSON.stringify(data)}`);
      }
    } catch (err) {
      setStatus(`escalate failed: ${err}`);
    }
  }
}

// ---------------------------------------------------------------------------
// Active snapshot + chat
// ---------------------------------------------------------------------------

function setActiveSnapshot(snap) {
  state.activeSnapshotId = snap.snapshot_id;
  state.chatHistory = [];
  state.currentTrajectoryId = null;
  el.chatLog.innerHTML = "";
  el.trajectoryList.innerHTML = "";
  el.trajectoryId.textContent = "";
  el.chatContext.textContent = `· ${snap.campaign_id}`;
  el.chatInput.disabled = false;
  el.chatSend.disabled = false;
  el.chatInput.placeholder = "Ask a follow-up about this snapshot…";
  el.chatInput.focus();
}

async function onChatSubmit(ev) {
  ev.preventDefault();
  const text = el.chatInput.value.trim();
  if (!text || !state.activeSnapshotId) return;
  el.chatInput.value = "";
  el.chatInput.disabled = true;
  el.chatSend.disabled = true;

  appendChatBubble("user", text);
  state.chatHistory.push({ role: "user", content: text });

  // Reset trajectory panel for this turn.
  el.trajectoryList.innerHTML = "";
  el.trajectoryId.textContent = "";
  state.currentTrajectoryId = null;

  const assistantBubble = appendChatBubble("assistant", "", { streaming: true });
  let assistantText = "";

  try {
    const resp = await fetch("/chat", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        snapshot_id: state.activeSnapshotId,
        message: text,
        history: state.chatHistory.slice(0, -1),     // history excludes the message we just sent
      }),
    });
    if (!resp.ok || !resp.body) {
      throw new Error(`/chat failed: ${resp.status}`);
    }
    await consumeSSE(resp.body, (event) => {
      // meta: side-channel only (trajectory_id), don't render
      if (event.type === "meta") {
        state.currentTrajectoryId = event.trajectory_id;
        el.trajectoryId.textContent = `· ${event.trajectory_id}`;
        return;
      }
      // assistant_delta: stream into the chat bubble, don't render in trajectory
      // (one event per token would overwhelm the panel)
      if (event.type === "assistant_delta") {
        assistantText += (event.payload && event.payload.delta) || "";
        assistantBubble.textContent = assistantText;
        el.chatLog.scrollTop = el.chatLog.scrollHeight;
        return;
      }
      // Capture the final assistant text so chatHistory uses the canonical version,
      // *and* surface it in the trajectory as one entry per assistant turn.
      if (event.type === "assistant_text") {
        assistantText = (event.payload && event.payload.text) || assistantText;
      }
      // Everything else lands in the trajectory: user, assistant_text, tool_call,
      // tool_result, escalation, error, done. The panel becomes a real audit trail
      // — even when the LLM answers from context without calling any tools.
      appendTrajectoryEvent(event);
    });
    assistantBubble.classList.remove("streaming");
    state.chatHistory.push({ role: "assistant", content: assistantText });
  } catch (err) {
    assistantBubble.classList.remove("streaming");
    assistantBubble.textContent = assistantText + `\n\n[error: ${err.message}]`;
    setStatus(`chat error: ${err.message}`);
  } finally {
    el.chatInput.disabled = false;
    el.chatSend.disabled = false;
    el.chatInput.focus();
  }
}

function appendChatBubble(role, text, opts = {}) {
  const div = document.createElement("div");
  div.className = `chat-bubble ${role}`;
  if (opts.streaming) div.classList.add("streaming");
  div.textContent = text;
  el.chatLog.appendChild(div);
  el.chatLog.scrollTop = el.chatLog.scrollHeight;
  return div;
}

function appendTrajectoryEvent(event) {
  const wrap = document.createElement("div");
  wrap.className = "trajectory-event";
  wrap.dataset.type = event.type;
  const head = document.createElement("div");
  head.className = "head";
  head.innerHTML = `
    <span class="seq">#${event.seq}</span>
    <span class="type">${escapeHtml(event.type)}</span>
    <span class="summary">${escapeHtml(event.summary || "")}</span>
  `;
  wrap.appendChild(head);
  const pre = document.createElement("pre");
  pre.style.display = "none";
  pre.textContent = JSON.stringify(event.payload, null, 2);
  wrap.appendChild(pre);
  head.addEventListener("click", () => {
    pre.style.display = pre.style.display === "none" ? "block" : "none";
  });
  el.trajectoryList.appendChild(wrap);
  el.trajectoryList.scrollTop = el.trajectoryList.scrollHeight;
}

// ---------------------------------------------------------------------------
// SSE reader: text/event-stream into onEvent(parsedJson)
// ---------------------------------------------------------------------------

async function consumeSSE(stream, onEvent) {
  const reader = stream.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    // SSE event boundaries are blank lines.
    let idx;
    while ((idx = buffer.indexOf("\n\n")) !== -1) {
      const raw = buffer.slice(0, idx);
      buffer = buffer.slice(idx + 2);
      const dataLines = raw
        .split("\n")
        .filter((line) => line.startsWith("data:"))
        .map((line) => line.slice(5).trimStart());
      if (dataLines.length === 0) continue;
      const payload = dataLines.join("\n");
      try {
        onEvent(JSON.parse(payload));
      } catch (err) {
        console.warn("bad SSE payload", payload, err);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Confirm dialog
// ---------------------------------------------------------------------------

function openConfirm(title, body) {
  return new Promise((resolve) => {
    el.confirmTitle.textContent = title;
    el.confirmBody.textContent = body;
    el.confirmDialog.returnValue = "";
    el.confirmDialog.showModal();
    el.confirmDialog.addEventListener(
      "close",
      () => resolve(el.confirmDialog.returnValue === "confirm"),
      { once: true }
    );
  });
}

// ---------------------------------------------------------------------------
// Utils
// ---------------------------------------------------------------------------

function fmt(n) {
  if (n == null || Number.isNaN(n)) return "—";
  if (typeof n !== "number") return String(n);
  return n.toLocaleString(undefined, { maximumFractionDigits: 2 });
}

function escapeHtml(s) {
  if (s == null) return "";
  return String(s)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}
