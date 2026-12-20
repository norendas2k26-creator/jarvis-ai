const state = {
  ws: null,
  httpFallback: false,
  deploymentMode: "local",
  liveWs: null,
  wakeWord: "jarvis",
  recognition: null,
  recRunning: false,
  speechApiBlocked: false,
  listeningPtt: false,
  pendingPttStart: false,
  pttBuffer: "",
  pttInterim: "",
  pttSession: null,
  pttRecognition: null,
  pttAutoSendTimer: null,
  vadSession: null,
  vadTranscribing: false,
  wakeActive: false,
  isSpeaking: false,
  isProcessing: false,
  awakeUntil: 0,
  wakeRestartTimer: null,
  wakeErrorCount: 0,
  lastWakeTranscript: "",
  lastWakeAt: 0,
  activeUtterance: null,
  pendingRequestId: null,
  pendingConfirmSource: null,
  pendingClientActions: [],
  pendingImage: null,
  liveAudioCtx: null,
  liveStream: null,
  liveNextTime: 0,
  deferredInstallPrompt: null,
  apiToken: localStorage.getItem("jarvis_api_token") || "",
  authPrompted: false,
  memSearchTimer: null,
  memSearchAbort: null,
};

const els = {
  connDot: document.getElementById("conn-dot"),
  statusDetail: document.getElementById("status-detail"),
  agentStateBadge: document.getElementById("agent-state-badge"),
  reactor: document.getElementById("reactor"),
  coreLabel: document.getElementById("core-label"),
  statCpu: document.getElementById("stat-cpu"),
  statRam: document.getElementById("stat-ram"),
  statDisk: document.getElementById("stat-disk"),
  statSafety: document.getElementById("stat-safety"),
  installAppBtn: document.getElementById("install-app-btn"),
  keyWarning: document.getElementById("key-warning"),
  wakeWordText: document.getElementById("wake-word-text"),
  pttBtn: document.getElementById("ptt-btn"),
  pttLabel: document.getElementById("ptt-label"),
  wakeToggle: document.getElementById("wake-toggle"),
  ttsToggle: document.getElementById("tts-toggle"),
  liveBtn: document.getElementById("live-btn"),
  liveLabel: document.getElementById("live-label"),
  voiceHint: document.getElementById("voice-hint"),
  toolFeed: document.getElementById("tool-feed"),
  clearToolsBtn: document.getElementById("clear-tools-btn"),
  visionPanel: document.getElementById("vision-panel"),
  screenPreview: document.getElementById("screen-preview"),
  chatStream: document.getElementById("chat-stream"),
  chatForm: document.getElementById("chat-form"),
  chatInput: document.getElementById("chat-input"),
  clearChatBtn: document.getElementById("clear-chat-btn"),
  imageInput: document.getElementById("image-input"),
  attachmentBar: document.getElementById("attachment-bar"),
  attachmentName: document.getElementById("attachment-name"),
  removeAttachmentBtn: document.getElementById("remove-attachment-btn"),
  approvalBanner: document.getElementById("approval-banner"),
  approvalTitle: document.getElementById("approval-title"),
  approvalArgs: document.getElementById("approval-args"),
  approveBtn: document.getElementById("approve-btn"),
  denyBtn: document.getElementById("deny-btn"),
  memCount: document.getElementById("mem-count"),
  memSearch: document.getElementById("mem-search"),
  memAddForm: document.getElementById("mem-add-form"),
  memAddInput: document.getElementById("mem-add-input"),
  memoryList: document.getElementById("memory-list"),
  taskCount: document.getElementById("task-count"),
  taskAddForm: document.getElementById("task-add-form"),
  taskAddInput: document.getElementById("task-add-input"),
  taskList: document.getElementById("task-list"),
  audioMeter: document.getElementById("audio-meter"),
};

function setAgentState(st, detail = "") {
  els.reactor.dataset.state = st;
  els.agentStateBadge.textContent = st.toUpperCase();
  els.coreLabel.textContent = st === "idle" ? "STANDBY" : st.toUpperCase();
  if (detail) {
    els.statusDetail.textContent = detail;
  }
}

function appendChatMessage(role, text, meta = "") {
  const div = document.createElement("div");
  div.className = `msg ${role}`;
  div.textContent = text;
  if (meta) {
    const m = document.createElement("div");
    m.className = "msg-meta";
    m.textContent = meta;
    div.appendChild(m);
  }
  els.chatStream.appendChild(div);
  els.chatStream.scrollTop = els.chatStream.scrollHeight;
  return div;
}

function resolveActionTarget(action) {
  if (!action) return "";
  return action.fallback_url || action.url || "";
}

function launchClientAction(action, autoTriggered = false) {
  const target = resolveActionTarget(action);
  if (!target) return;
  try {
    if (target.startsWith("http://") || target.startsWith("https://")) {
      const opened = window.open(target, "_blank", "noopener,noreferrer");
      if (!opened && autoTriggered) {
        els.voiceHint.textContent = `Tap "${action.label || "Open"}" in chat to launch.`;
      }
      return;
    }
    if (!autoTriggered) {
      window.location.assign(target);
    }
  } catch {
    // fallback to manual button tap
  }
}

function appendActionButtons(actions, container) {
  if (!Array.isArray(actions) || !actions.length) return;
  const host = container || els.chatStream;
  const wrap = document.createElement("div");
  wrap.className = "msg-actions";
  const isAndroid = /Android/i.test(navigator.userAgent || "");
  for (const act of actions) {
    const target = resolveActionTarget(act);
    if (!target) continue;
    const link = document.createElement("a");
    link.className = "btn-chip action-launch-chip";
    link.textContent = act.label || "Open App";
    link.href = target;
    if (target.startsWith("http://") || target.startsWith("https://")) {
      link.target = "_blank";
      link.rel = "noopener noreferrer";
    }
    wrap.appendChild(link);

    if (isAndroid && act.android_url && act.android_url !== target && act.android_url.startsWith("intent://")) {
      const intentLink = document.createElement("a");
      intentLink.className = "btn-chip action-launch-chip";
      intentLink.textContent = "Launch Native App";
      intentLink.href = act.android_url;
      intentLink.target = "_blank";
      intentLink.rel = "noopener noreferrer";
      wrap.appendChild(intentLink);
    }
  }
  if (wrap.children.length) {
    host.appendChild(wrap);
    els.chatStream.scrollTop = els.chatStream.scrollHeight;
  }
}

function appendToolEvent(title, payloadObj) {
  if (els.toolFeed.querySelector(".empty-state")) {
    els.toolFeed.innerHTML = "";
  }
  const card = document.createElement("div");
  card.className = "tool-card";
  const name = document.createElement("div");
  name.className = "tool-name";
  name.textContent = title;
  const pre = document.createElement("pre");
  pre.textContent = JSON.stringify(payloadObj, null, 2);
  card.append(name, pre);
  els.toolFeed.prepend(card);
}

function stopSpeaking() {
  if ("speechSynthesis" in window) {
    window.speechSynthesis.cancel();
  }
  state.activeUtterance = null;
  state.isSpeaking = false;
}

function resetPttButton() {
  state.listeningPtt = false;
  state.pendingPttStart = false;
  els.pttBtn.classList.remove("active");
  els.pttLabel.textContent = "Push to Talk";
}
function clearWakeRestartTimer() {
  if (state.wakeRestartTimer) {
    clearTimeout(state.wakeRestartTimer);
    state.wakeRestartTimer = null;
  }
}

function pauseSpeechRecognition() {
  clearWakeRestartTimer();
  if (state.recognition && state.recRunning) {
    try {
      state.recognition.abort();
    } catch {
      // ignore
    }
  }
}

function scheduleWakeRestart(delayMs = 450) {
  clearWakeRestartTimer();
  if (
    !state.wakeActive ||
    !state.recognition ||
    state.recRunning ||
    state.isSpeaking ||
    state.isProcessing ||
    state.listeningPtt
  ) {
    return;
  }
  state.wakeRestartTimer = setTimeout(() => {
    state.wakeRestartTimer = null;
    if (
      !state.wakeActive ||
      !state.recognition ||
      state.recRunning ||
      state.isSpeaking ||
      state.isProcessing ||
      state.listeningPtt
    ) {
      return;
    }
    try {
      state.recognition.start();
    } catch {
      // already started
    }
  }, delayMs);
}

function speakText(text) {
  if (!els.ttsToggle.checked || !("speechSynthesis" in window)) {
    if (state.wakeActive) scheduleWakeRestart(300);
    return;
  }
  window.speechSynthesis.cancel();
  const clean = text.replace(/[*_`#]/g, "").slice(0, 1200).trim();
  if (!clean) {
    if (state.wakeActive) scheduleWakeRestart(300);
    return;
  }

  state.isSpeaking = true;
  pauseSpeechRecognition();

  const utter = new SpeechSynthesisUtterance(clean);
  state.activeUtterance = utter;
  utter.rate = 1.04;
  utter.pitch = 0.96;
  utter.onstart = () => setAgentState("speaking", "Speaking response");
  const finishSpeaking = () => {
    if (state.activeUtterance !== utter) return;
    state.activeUtterance = null;
    state.isSpeaking = false;
    setAgentState("idle", "Standing by");
    if (state.wakeActive) {
      scheduleWakeRestart(450);
    }
  };
  utter.onend = finishSpeaking;
  utter.onerror = finishSpeaking;
  window.speechSynthesis.speak(utter);
}

function buildWsUrl(path) {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  const suffix = state.apiToken ? `?token=${encodeURIComponent(state.apiToken)}` : "";
  return `${proto}//${location.host}${path}${suffix}`;
}

async function apiFetch(url, options = {}) {
  const headers = { ...(options.headers || {}) };
  if (state.apiToken && !headers.Authorization) {
    headers.Authorization = `Bearer ${state.apiToken}`;
  }
  let res = await fetch(url, { ...options, headers });
  if (res.status === 401 && !state.authPrompted) {
    state.authPrompted = true;
    const entered = window.prompt("Enter JARVIS API token:");
    if (entered && entered.trim()) {
      state.apiToken = entered.trim();
      localStorage.setItem("jarvis_api_token", state.apiToken);
      headers.Authorization = `Bearer ${state.apiToken}`;
      res = await fetch(url, { ...options, headers });
    }
  }
  return res;
}

async function sendUserMessage(text) {
  const clean = text.trim();
  if (!clean && !state.pendingImage) return;

  const images = state.pendingImage ? [state.pendingImage] : [];
  state.isProcessing = true;
  pauseSpeechRecognition();
  appendChatMessage("user", clean || "[Image attached]");
  clearAttachment();

  if (state.ws && state.ws.readyState === WebSocket.OPEN && !state.httpFallback) {
    state.ws.send(
      JSON.stringify({
        type: "user_message",
        text: clean,
        session_id: "default",
        images,
      })
    );
    return;
  }

  // Stateless HTTP mode (used automatically on Vercel & mobile HTTPS)
  setAgentState("thinking", "Processing request...");
  try {
    const reqInit = {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      credentials: "same-origin",
      redirect: "manual",
      body: JSON.stringify({ text: clean, session_id: "default", images }),
    };
    let res;
    try {
      res = await apiFetch("/api/chat", reqInit);
    } catch {
      await new Promise((r) => setTimeout(r, 450));
      res = await apiFetch("/api/chat", reqInit);
    }
    if (res.type === "opaqueredirect" || res.status === 401 || res.status === 403) {
      state.isProcessing = false;
      const errMsg = appendChatMessage(
        "system",
        "Session expired (Vercel authentication). Reload to re-authenticate."
      );
      const reloadBtn = document.createElement("button");
      reloadBtn.type = "button";
      reloadBtn.className = "btn-chip action-launch-chip";
      reloadBtn.textContent = "Reload App";
      reloadBtn.onclick = () => window.location.reload();
      errMsg.appendChild(document.createElement("div")).appendChild(reloadBtn);
      setAgentState("idle", "Re-authentication needed");
      return;
    }
    const data = await readJsonResponse(res);
    state.isProcessing = false;
    if (!res.ok) {
      appendChatMessage("system", `Error: ${data.detail || res.statusText || `HTTP ${res.status}`}`);
      setAgentState("idle", "Standing by");
      return;
    }
    for (const tc of data.tool_calls || []) {
      appendToolEvent(`-> ${tc.name}`, tc.args || {});
      appendToolEvent(`<- ${tc.name}`, tc.result || {});
    }
    for (const ev of data.events || []) {
      if (ev.type === "screen_capture" && ev.data_base64) {
        els.screenPreview.src = `data:${ev.mime_type || "image/jpeg"};base64,${ev.data_base64}`;
        els.visionPanel.classList.remove("hidden");
      }
    }
    const toolsUsed = (data.tool_calls || []).map((t) => t.name);
    const meta = toolsUsed.length ? `tools: ${toolsUsed.join(", ")}` : "";
    const msgEl = appendChatMessage("assistant", data.text || "", meta);
    const actions = Array.isArray(data.client_actions) ? data.client_actions : [];
    if (actions.length) {
      appendActionButtons(actions, msgEl);
      launchClientAction(actions[actions.length - 1], true);
    }
    speakText(data.text || "");
    refreshMemories();
    refreshTasks();
    if (!state.isSpeaking) {
      setAgentState("idle", "Standing by");
    }
  } catch (err) {
    state.isProcessing = false;
    const msg = /failed to fetch/i.test(String(err && err.message))
      ? "Network error (Failed to fetch). Check your connection or reload if Vercel session expired."
      : `Error: ${err.message}`;
    const errMsg = appendChatMessage("system", msg);
    if (/failed to fetch/i.test(String(err && err.message))) {
      const reloadBtn = document.createElement("button");
      reloadBtn.type = "button";
      reloadBtn.className = "btn-chip action-launch-chip";
      reloadBtn.textContent = "Reload App";
      reloadBtn.onclick = () => window.location.reload();
      errMsg.appendChild(document.createElement("div")).appendChild(reloadBtn);
    }
    setAgentState("idle", "Standing by");
    if (state.wakeActive) scheduleWakeRestart(500);
  }
}

function clearAttachment() {
  state.pendingImage = null;
  els.imageInput.value = "";
  els.attachmentBar.classList.add("hidden");
  els.attachmentName.textContent = "";
}

function connectAgentWs() {
  if (state.httpFallback) {
    els.connDot.classList.add("online");
    setAgentState("idle", "JARVIS online (HTTPS)");
    return;
  }
  const ws = new WebSocket(buildWsUrl("/ws/agent"));
  state.ws = ws;
  let opened = false;

  ws.onopen = () => {
    opened = true;
    els.connDot.classList.add("online");
    setAgentState("idle", "JARVIS online");
  };

  ws.onclose = () => {
    state.isProcessing = false;
    state.pendingClientActions = [];
    if (state.pendingConfirmSource === "ws") {
      state.pendingRequestId = null;
      state.pendingConfirmSource = null;
      els.approvalBanner.classList.add("hidden");
    }
    if (!opened) {
      state.httpFallback = true;
      els.connDot.classList.add("online");
      setAgentState("idle", "JARVIS online (HTTPS)");
      return;
    }
    els.connDot.classList.remove("online");
    setAgentState("idle", "Disconnected — retrying...");
    setTimeout(connectAgentWs, 2500);
  };

  ws.onmessage = (event) => {
    const data = JSON.parse(event.data);
    switch (data.type) {
      case "status":
        setAgentState(data.state || "idle", data.detail || "");
        break;
      case "tool_start":
        appendToolEvent(`-> ${data.name}`, data.args || {});
        break;
      case "tool_result":
        appendToolEvent(`<- ${data.name}`, data.result || {});
        if (["remember_fact", "forget_memory", "manage_tasks"].includes(data.name)) {
          refreshMemories();
          refreshTasks();
        }
        break;
      case "screen_capture":
        if (data.data_base64) {
          els.screenPreview.src = `data:${data.mime_type || "image/jpeg"};base64,${data.data_base64}`;
          els.visionPanel.classList.remove("hidden");
        }
        break;
      case "confirmation_request":
        state.pendingRequestId = data.request_id;
        state.pendingConfirmSource = "ws";
        els.approvalTitle.textContent = `Approve ${data.tool}?`;
        els.approvalArgs.textContent = JSON.stringify(data.args || {}, null, 2);
        els.approvalBanner.classList.remove("hidden");
        setAgentState("awaiting_approval", `Waiting approval for ${data.tool}`);
        break;
      case "client_action":
        if (data.action) {
          if (state.isProcessing) {
            state.pendingClientActions.push(data.action);
          } else {
            appendActionButtons([data.action]);
          }
          launchClientAction(data.action, true);
        }
        break;
      case "assistant_message": {
        state.isProcessing = false;
        const meta = (data.tools_used && data.tools_used.length)
          ? `tools: ${data.tools_used.join(", ")}`
          : "";
        const msgEl = appendChatMessage("assistant", data.text || "", meta);
        if (state.pendingClientActions.length) {
          appendActionButtons(state.pendingClientActions, msgEl);
          state.pendingClientActions = [];
        }
        speakText(data.text || "");
        refreshMemories();
        refreshTasks();
        break;
      }
      case "error":
        state.isProcessing = false;
        state.pendingClientActions = [];
        appendChatMessage("system", `Error: ${data.message}`);
        if (state.wakeActive) scheduleWakeRestart(500);
        break;
    }
  };
}

function respondConfirmation(approved) {
  const socket = state.pendingConfirmSource === "live" ? state.liveWs : state.ws;
  if (!state.pendingRequestId || !socket || socket.readyState !== WebSocket.OPEN) {
    state.pendingRequestId = null;
    state.pendingConfirmSource = null;
    els.approvalBanner.classList.add("hidden");
    return;
  }
  socket.send(
    JSON.stringify({
      type: "confirmation_response",
      request_id: state.pendingRequestId,
      approved,
    })
  );
  state.pendingRequestId = null;
  state.pendingConfirmSource = null;
  els.approvalBanner.classList.add("hidden");
}

async function readJsonResponse(res) {
  const raw = await res.text();
  if (!raw) return {};
  try {
    return JSON.parse(raw);
  } catch {
    return { detail: raw.slice(0, 200) };
  }
}

// --- REST Polling & Data Panels ---
async function refreshHealthAndSystem() {
  try {
    const [hRes, sRes] = await Promise.all([apiFetch("/api/health"), apiFetch("/api/system")]);
    if (hRes.ok) {
      const h = await hRes.json();
      state.wakeWord = (h.wake_word || "jarvis").toLowerCase();
      state.deploymentMode = h.deployment || "local";
      if (state.deploymentMode === "vercel") {
        state.httpFallback = true;
        if (state.ws) {
          try {
            state.ws.onclose = null;
            state.ws.close();
          } catch {
            // ignore
          }
          state.ws = null;
        }
        els.connDot.classList.add("online");
        els.liveBtn.title = "Gemini Live WebSocket requires local mode; use Push to Talk on Vercel.";
      }
      els.wakeWordText.textContent = state.wakeWord;
      els.statSafety.textContent = h.safety_mode || "ask";
      els.keyWarning.classList.toggle("hidden", Boolean(h.gemini_configured));
    }
    if (sRes.ok) {
      const s = await sRes.json();
      if (s.ok) {
        els.statCpu.textContent = `${s.cpu_percent}%`;
        els.statRam.textContent = `${s.memory_used_gb}/${s.memory_total_gb}GB`;
        els.statDisk.textContent = `${s.disk_percent}%`;
      }
    }
  } catch {
    // ignore transient poll errors
  }
}

async function refreshHistory() {
  const res = await apiFetch("/api/history?limit=40");
  if (!res.ok) return;
  const data = await res.json();
  els.chatStream.innerHTML = "";
  if (!data.messages.length) {
    appendChatMessage("assistant", "Good day. All systems are online and standing by.");
    return;
  }
  for (const m of data.messages) {
    const tools = m.metadata && Array.isArray(m.metadata.tools) && m.metadata.tools.length
      ? `tools: ${m.metadata.tools.join(", ")}`
      : "";
    appendChatMessage(m.role, m.content, tools);
  }
}

async function refreshMemories() {
  if (state.memSearchAbort) {
    state.memSearchAbort.abort();
  }
  const controller = new AbortController();
  state.memSearchAbort = controller;
  const q = encodeURIComponent(els.memSearch.value.trim());
  let res;
  try {
    res = await apiFetch(`/api/memories?query=${q}`, { signal: controller.signal });
  } catch (err) {
    if (err && err.name === "AbortError") return;
    throw err;
  } finally {
    if (state.memSearchAbort === controller) {
      state.memSearchAbort = null;
    }
  }
  if (!res.ok) return;
  const data = await res.json();
  const items = data.memories || [];
  els.memCount.textContent = String(items.length);
  els.memoryList.innerHTML = "";
  if (!items.length) {
    els.memoryList.innerHTML = '<div class="empty-state">No memories stored yet.</div>';
    return;
  }
  for (const m of items) {
    const row = document.createElement("div");
    row.className = "item-card";
    const body = document.createElement("div");
    const cat = document.createElement("span");
    cat.className = "item-cat";
    cat.textContent = `[${m.category}]`;
    body.append(cat, document.createTextNode(m.content));
    const del = document.createElement("button");
    del.className = "btn-link";
    del.textContent = "x";
    del.onclick = async () => {
      await apiFetch(`/api/memories/${m.id}`, { method: "DELETE" });
      refreshMemories();
    };
    row.append(body, del);
    els.memoryList.appendChild(row);
  }
}

async function refreshTasks() {
  const res = await apiFetch("/api/tasks");
  if (!res.ok) return;
  const data = await res.json();
  const tasks = data.tasks || [];
  const pendingCount = tasks.filter((t) => t.status === "pending" || t.status === "in_progress").length;
  els.taskCount.textContent = String(pendingCount);
  els.taskList.innerHTML = "";
  if (!tasks.length) {
    els.taskList.innerHTML = '<div class="empty-state">No tasks yet.</div>';
    return;
  }
  for (const t of tasks) {
    const row = document.createElement("div");
    row.className = `item-card ${t.status === "done" ? "done" : ""}`;
    const left = document.createElement("label");
    left.className = "switch-label";
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.checked = t.status === "done";
    cb.onchange = async () => {
      await apiFetch(`/api/tasks/${t.id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ status: cb.checked ? "done" : "pending" }),
      });
      refreshTasks();
    };
    left.append(cb, document.createTextNode(t.title));
    const del = document.createElement("button");
    del.className = "btn-link";
    del.textContent = "x";
    del.onclick = async () => {
      await apiFetch(`/api/tasks/${t.id}`, { method: "DELETE" });
      refreshTasks();
    };
    row.append(left, del);
    els.taskList.appendChild(row);
  }
}

function drawMeterFromAnalyser(analyser, isActiveFn) {
  const canvas = els.audioMeter;
  const ctx = canvas.getContext("2d");
  const data = new Uint8Array(analyser.frequencyBinCount);

  function frame() {
    if (!isActiveFn()) {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      return;
    }
    analyser.getByteFrequencyData(data);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const barW = canvas.width / data.length;
    for (let i = 0; i < data.length; i++) {
      const h = (data[i] / 255) * canvas.height;
      ctx.fillStyle = "#38bdf8";
      ctx.fillRect(i * barW, canvas.height - h, barW - 2, h);
    }
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}

function downsampleBuffer(float32, inputRate, targetRate = 16000) {
  if (inputRate === targetRate) return float32;
  const ratio = inputRate / targetRate;
  const outLength = Math.max(1, Math.round(float32.length / ratio));
  const out = new Float32Array(outLength);
  for (let i = 0; i < outLength; i++) {
    const pos = i * ratio;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const s0 = float32[idx] || 0;
    const s1 = float32[Math.min(idx + 1, float32.length - 1)] || 0;
    out[i] = s0 + (s1 - s0) * frac;
  }
  return out;
}

function encodeWavBase64(chunks, inputRate) {
  let totalLen = 0;
  for (const c of chunks) totalLen += c.length;
  const merged = new Float32Array(totalLen);
  let offset = 0;
  for (const c of chunks) {
    merged.set(c, offset);
    offset += c.length;
  }
  const resampled = downsampleBuffer(merged, inputRate, 16000);
  const dataBytes = resampled.length * 2;
  const buffer = new ArrayBuffer(44 + dataBytes);
  const view = new DataView(buffer);

  const writeStr = (pos, s) => {
    for (let i = 0; i < s.length; i++) view.setUint8(pos + i, s.charCodeAt(i));
  };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + dataBytes, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, 16000, true);
  view.setUint32(28, 32000, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, dataBytes, true);

  for (let i = 0; i < resampled.length; i++) {
    const s = Math.max(-1, Math.min(1, resampled[i]));
    view.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }

  const bytes = new Uint8Array(buffer);
  let bin = "";
  const step = 0x8000;
  for (let i = 0; i < bytes.length; i += step) {
    bin += String.fromCharCode(...bytes.subarray(i, i + step));
  }
  return btoa(bin);
}

async function transcribeWavChunks(chunks, sampleRate) {
  const audioBase64 = encodeWavBase64(chunks, sampleRate);
  const res = await apiFetch("/api/transcribe", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ audio_base64: audioBase64, mime_type: "audio/wav" }),
  });
  if (!res.ok) {
    const err = await readJsonResponse(res);
    throw new Error(err.detail || `Transcription failed (${res.status})`);
  }
  const data = await readJsonResponse(res);
  return (data.text || "").trim();
}

function handleWakeTranscript(transcript) {
  const clean = (transcript || "").trim();
  if (!clean) return;
  const now = Date.now();
  const lower = clean.toLowerCase();
  if (lower === state.lastWakeTranscript && now - state.lastWakeAt < 1500) {
    return;
  }
  state.lastWakeTranscript = lower;
  state.lastWakeAt = now;

  const idx = lower.indexOf(state.wakeWord);
  if (idx !== -1) {
    const command = clean.slice(idx + state.wakeWord.length).replace(/^[\s,.:;!?]+/, "").trim();
    if (command) {
      state.awakeUntil = 0;
      sendUserMessage(command);
    } else {
      state.awakeUntil = Date.now() + 10000;
      speakText("Yes? How can I assist?");
    }
  } else if (now < state.awakeUntil) {
    state.awakeUntil = 0;
    sendUserMessage(clean);
  }
}

function startPttSpeechRecognition() {
  const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SpeechRec || state.speechApiBlocked) {
    startPttRecording();
    return;
  }

  state.pttBuffer = "";
  state.pttInterim = "";
  clearTimeout(state.pttAutoSendTimer);

  const rec = new SpeechRec();
  rec.lang = "en-US";
  rec.continuous = true;
  rec.interimResults = true;
  rec.maxAlternatives = 1;
  state.pttRecognition = rec;
  let fallbackTriggered = false;

  rec.onstart = () => {
    setAgentState("listening", "Listening (free browser speech)... Click to send");
    els.voiceHint.textContent = "Free browser speech active; auto-sends on pause or click to send.";
  };

  rec.onresult = (event) => {
    if (state.pttRecognition !== rec || !state.listeningPtt) return;
    let interim = "";
    for (let i = event.resultIndex; i < event.results.length; i++) {
      const piece = event.results[i][0].transcript;
      if (event.results[i].isFinal) {
        state.pttBuffer = `${state.pttBuffer} ${piece}`.trim();
      } else {
        interim = `${interim} ${piece}`.trim();
      }
    }
    state.pttInterim = interim;
    const preview = `${state.pttBuffer} ${state.pttInterim}`.trim();
    if (preview) {
      els.voiceHint.textContent = `Heard: "${preview}"`;
    }
    if (state.pttBuffer) {
      clearTimeout(state.pttAutoSendTimer);
      state.pttAutoSendTimer = setTimeout(() => {
        if (state.pttRecognition === rec && state.listeningPtt) {
          stopPttRecording(true);
        }
      }, 1200);
    }
  };

  rec.onerror = (event) => {
    const err = event && event.error ? String(event.error) : "unknown";
    if (err === "aborted" || err === "no-speech") return;

    if (err === "network" || err === "service-not-allowed") {
      fallbackTriggered = true;
      state.speechApiBlocked = true;
      state.pttRecognition = null;
      clearTimeout(state.pttAutoSendTimer);
      try {
        rec.stop();
      } catch {
        // ignore
      }
      if (state.listeningPtt) {
        els.voiceHint.textContent = "Browser speech unavailable; switching to Gemini transcription.";
        startPttRecording();
      }
      return;
    }

    state.pttRecognition = null;
    clearTimeout(state.pttAutoSendTimer);
    resetPttButton();
    els.voiceHint.textContent = `Speech error (${err}). Check mic permissions.`;
    appendChatMessage("system", `Microphone/speech error (${err}).`);
    setAgentState("idle", "Microphone unavailable");
  };

  rec.onend = () => {
    if (fallbackTriggered || state.pttRecognition !== rec) return;
    if (state.listeningPtt) {
      stopPttRecording(true);
    }
  };

  try {
    rec.start();
  } catch {
    state.pttRecognition = null;
    startPttRecording();
  }
}

async function startPttRecording() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    resetPttButton();
    appendChatMessage("system", "Microphone API unavailable in this browser.");
    return;
  }

  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true },
    });
    if (!state.listeningPtt) {
      stream.getTracks().forEach((t) => t.stop());
      return;
    }

    const audioCtx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 16000 });
    const source = audioCtx.createMediaStreamSource(stream);
    const analyser = audioCtx.createAnalyser();
    analyser.fftSize = 64;
    const processor = audioCtx.createScriptProcessor(4096, 1, 1);
    const silentGain = audioCtx.createGain();
    silentGain.gain.value = 0;

    source.connect(analyser);
    analyser.connect(processor);
    processor.connect(silentGain);
    silentGain.connect(audioCtx.destination);

    const session = {
      stream,
      audioCtx,
      source,
      processor,
      chunks: [],
      sampleRate: audioCtx.sampleRate,
      startedAt: Date.now(),
      heardSpeech: false,
      lastSpeechAt: Date.now(),
      stopping: false,
    };
    state.pttSession = session;

    drawMeterFromAnalyser(analyser, () => state.pttSession === session && state.listeningPtt);
    setAgentState("listening", "Listening... Speak now (click to send)");

    processor.onaudioprocess = (ev) => {
      if (state.pttSession !== session || session.stopping) return;
      const input = ev.inputBuffer.getChannelData(0);
      session.chunks.push(new Float32Array(input));

      let sum = 0;
      for (let i = 0; i < input.length; i++) sum += input[i] * input[i];
      const rms = Math.sqrt(sum / input.length);
      const now = Date.now();
      if (rms > 0.018) {
        session.heardSpeech = true;
        session.lastSpeechAt = now;
      }

      const elapsed = now - session.startedAt;
      const silenceMs = now - session.lastSpeechAt;
      if ((session.heardSpeech && silenceMs > 1300) || elapsed > 15000) {
        stopPttRecording(true);
      }
    };
  } catch (err) {
    resetPttButton();
    els.voiceHint.textContent = `Microphone error: ${err.message}`;
    appendChatMessage("system", `Microphone error: ${err.message}`);
    setAgentState("idle", "Microphone unavailable");
  }
}

async function stopPttRecording(submit = true) {
  clearTimeout(state.pttAutoSendTimer);
  const pttRec = state.pttRecognition;
  if (pttRec) {
    state.pttRecognition = null;
    resetPttButton();
    try {
      pttRec.stop();
    } catch {
      // ignore
    }
    const spoken = `${state.pttBuffer} ${state.pttInterim}`.trim();
    state.pttBuffer = "";
    state.pttInterim = "";
    if (submit && spoken) {
      sendUserMessage(spoken);
    } else {
      if (submit) {
        els.voiceHint.textContent = "No speech detected. Click Push to Talk and speak.";
      }
      setAgentState("idle", "Standing by");
    }
    return;
  }

  const session = state.pttSession;
  state.pttSession = null;
  resetPttButton();

  if (!session) {
    setAgentState("idle", "Standing by");
    return;
  }

  session.stopping = true;
  try {
    session.processor.disconnect();
    session.source.disconnect();
    session.stream.getTracks().forEach((t) => t.stop());
    session.audioCtx.close();
  } catch {
    // ignore cleanup errors
  }

  if (!submit || !session.chunks.length) {
    setAgentState("idle", "Standing by");
    return;
  }

  if (!session.heardSpeech) {
    els.voiceHint.textContent = "No speech detected. Click Push to Talk and speak.";
    setAgentState("idle", "No speech detected");
    return;
  }

  setAgentState("thinking", "Transcribing voice...");
  try {
    const text = await transcribeWavChunks(session.chunks, session.sampleRate);
    if (text) {
      sendUserMessage(text);
    } else {
      els.voiceHint.textContent = "No speech detected. Click Push to Talk and try again.";
      setAgentState("idle", "Standing by");
    }
  } catch (err) {
    appendChatMessage("system", `Voice transcription error: ${err.message}`);
    setAgentState("idle", "Standing by");
  }
}

async function startVadWakeWord() {
  if (state.vadSession || !state.wakeActive) return;
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    state.wakeActive = false;
    els.wakeToggle.checked = false;
    appendChatMessage("system", "Microphone API unavailable for wake word.");
    return;
  }

  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true },
    });
    if (!state.wakeActive) {
      stream.getTracks().forEach((t) => t.stop());
      return;
    }

    const audioCtx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 16000 });
    const source = audioCtx.createMediaStreamSource(stream);
    const analyser = audioCtx.createAnalyser();
    analyser.fftSize = 64;
    const processor = audioCtx.createScriptProcessor(4096, 1, 1);
    const silentGain = audioCtx.createGain();
    silentGain.gain.value = 0;

    source.connect(analyser);
    analyser.connect(processor);
    processor.connect(silentGain);
    silentGain.connect(audioCtx.destination);

    const session = {
      stream,
      audioCtx,
      source,
      processor,
      sampleRate: audioCtx.sampleRate,
      preBuffer: [],
      utteranceChunks: [],
      capturing: false,
      captureStartAt: 0,
      lastLoudAt: 0,
    };
    state.vadSession = session;

    drawMeterFromAnalyser(analyser, () => state.vadSession === session && state.wakeActive);
    setAgentState("listening", `Listening for "${state.wakeWord}" (local mic)...`);
    els.voiceHint.textContent = `Local wake-word mic active. Say "${state.wakeWord} <command>".`;

    processor.onaudioprocess = (ev) => {
      if (state.vadSession !== session || !state.wakeActive) return;
      if (state.isSpeaking || state.isProcessing || state.vadTranscribing) {
        session.capturing = false;
        session.utteranceChunks = [];
        return;
      }

      const copy = new Float32Array(ev.inputBuffer.getChannelData(0));
      let sum = 0;
      for (let i = 0; i < copy.length; i++) sum += copy[i] * copy[i];
      const rms = Math.sqrt(sum / copy.length);
      const now = Date.now();

      if (!session.capturing) {
        session.preBuffer.push(copy);
        if (session.preBuffer.length > 3) session.preBuffer.shift();
        if (rms > 0.024) {
          session.capturing = true;
          session.captureStartAt = now;
          session.lastLoudAt = now;
          session.utteranceChunks = [...session.preBuffer, copy];
        }
        return;
      }

      session.utteranceChunks.push(copy);
      if (rms > 0.015) {
        session.lastLoudAt = now;
      }

      const duration = now - session.captureStartAt;
      const silence = now - session.lastLoudAt;
      if (silence > 850 || duration > 5000) {
        const chunksToSend = session.utteranceChunks;
        session.capturing = false;
        session.utteranceChunks = [];
        if (duration >= 350 && chunksToSend.length >= 2) {
          state.vadTranscribing = true;
          transcribeWavChunks(chunksToSend, session.sampleRate)
            .then((text) => {
              if (state.wakeActive) handleWakeTranscript(text);
            })
            .catch(() => {
              // ignore transient transcription hiccup in wake mode
            })
            .finally(() => {
              state.vadTranscribing = false;
              if (state.wakeActive && !state.isSpeaking && !state.isProcessing) {
                setAgentState(
                  "listening",
                  Date.now() < state.awakeUntil
                    ? "Awaiting your command..."
                    : `Listening for "${state.wakeWord}" (local mic)...`
                );
              }
            });
        }
      }
    };
  } catch (err) {
    state.wakeActive = false;
    els.wakeToggle.checked = false;
    els.voiceHint.textContent = `Wake word mic error: ${err.message}`;
    appendChatMessage("system", `Wake word disabled: ${err.message}`);
    setAgentState("idle", "Microphone unavailable");
  }
}

function stopVadWakeWord() {
  const session = state.vadSession;
  state.vadSession = null;
  if (!session) return;
  try {
    session.processor.disconnect();
    session.source.disconnect();
    session.stream.getTracks().forEach((t) => t.stop());
    session.audioCtx.close();
  } catch {
    // ignore
  }
}

// --- Browser Speech Recognition (Wake Word with Local VAD Fallback) ---
function setupSpeechRecognition() {
  const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SpeechRec) {
    state.speechApiBlocked = true;
    els.voiceHint.textContent = "Using local mic + Gemini voice transcription.";
    return;
  }

  const rec = new SpeechRec();
  rec.lang = "en-US";
  rec.interimResults = false;
  rec.maxAlternatives = 1;
  state.recognition = rec;

  rec.onstart = () => {
    state.recRunning = true;
    state.wakeErrorCount = 0;
    const msg = state.wakeActive
      ? (Date.now() < state.awakeUntil ? "Awaiting your command..." : `Listening for "${state.wakeWord}"...`)
      : "Listening...";
    setAgentState("listening", msg);
  };

  rec.onresult = (event) => {
    if (state.isSpeaking || state.isProcessing || !state.wakeActive) return;

    let finalText = "";
    for (let i = event.resultIndex; i < event.results.length; i++) {
      if (event.results[i].isFinal) {
        finalText += " " + event.results[i][0].transcript;
      }
    }
    handleWakeTranscript(finalText);
  };

  rec.onerror = (event) => {
    const err = event && event.error ? String(event.error) : "unknown";

    if (err === "aborted" || err === "no-speech") {
      return;
    }

    if (err === "network" || err === "service-not-allowed") {
      state.speechApiBlocked = true;
      clearWakeRestartTimer();
      if (state.wakeActive) {
        startVadWakeWord();
      }
      return;
    }

    if (err === "not-allowed" || err === "audio-capture") {
      state.wakeActive = false;
      els.wakeToggle.checked = false;
      clearWakeRestartTimer();
      els.voiceHint.textContent = `Speech recognition stopped (${err}). Check mic permissions.`;
      appendChatMessage("system", `Wake word disabled: microphone/speech error (${err}).`);
      setAgentState("idle", "Microphone unavailable");
      return;
    }

    state.wakeErrorCount += 1;
    if (state.wakeActive && state.wakeErrorCount >= 4) {
      state.wakeActive = false;
      els.wakeToggle.checked = false;
      clearWakeRestartTimer();
      els.voiceHint.textContent = `Wake word stopped after repeated errors (${err}).`;
      appendChatMessage("system", `Wake word stopped after repeated speech errors (${err}).`);
      setAgentState("idle", "Standing by");
    }
  };

  rec.onend = () => {
    state.recRunning = false;
    if (state.wakeActive && !state.speechApiBlocked) {
      const backoff = state.wakeErrorCount > 0 ? Math.min(4000, 700 * state.wakeErrorCount) : 450;
      scheduleWakeRestart(backoff);
    } else if (!state.listeningPtt && !state.isSpeaking && !state.isProcessing && !state.vadSession) {
      setAgentState("idle", "Standing by");
    }
  };
}

// --- Gemini Live Audio Mode (/ws/live) ---
function floatToPcm16Base64(float32) {
  const buf = new ArrayBuffer(float32.length * 2);
  const view = new DataView(buf);
  for (let i = 0; i < float32.length; i++) {
    const s = Math.max(-1, Math.min(1, float32[i]));
    view.setInt16(i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  const bytes = new Uint8Array(buf);
  let bin = "";
  for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
  return btoa(bin);
}

function playPcm24Base64(b64) {
  if (!state.liveAudioCtx) return;
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  const samples = new Int16Array(bytes.buffer);
  const float32 = new Float32Array(samples.length);
  for (let i = 0; i < samples.length; i++) float32[i] = samples[i] / 32768;

  const audioBuf = state.liveAudioCtx.createBuffer(1, float32.length, 24000);
  audioBuf.getChannelData(0).set(float32);
  const src = state.liveAudioCtx.createBufferSource();
  src.buffer = audioBuf;
  src.connect(state.liveAudioCtx.destination);
  const startAt = Math.max(state.liveAudioCtx.currentTime, state.liveNextTime);
  src.start(startAt);
  state.liveNextTime = startAt + audioBuf.duration;
}

async function toggleGeminiLive() {
  if (state.liveWs) {
    state.liveWs.close();
    return;
  }

  stopSpeaking();
  if (state.listeningPtt) {
    stopPttRecording(false);
  }
  state.wakeActive = false;
  state.awakeUntil = 0;
  els.wakeToggle.checked = false;
  clearWakeRestartTimer();
  pauseSpeechRecognition();
  stopVadWakeWord();

  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, sampleRate: 16000, echoCancellation: true, noiseSuppression: true },
    });
    const audioCtx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 16000 });
    state.liveStream = stream;
    state.liveAudioCtx = audioCtx;
    state.liveNextTime = audioCtx.currentTime;

    const lws = new WebSocket(buildWsUrl("/ws/live"));
    state.liveWs = lws;
    els.liveBtn.classList.add("active");
    els.liveLabel.textContent = "Disconnect Live Audio";

    const source = audioCtx.createMediaStreamSource(stream);
    const analyser = audioCtx.createAnalyser();
    analyser.fftSize = 64;
    const processor = audioCtx.createScriptProcessor(4096, 1, 1);
    const silentGain = audioCtx.createGain();
    silentGain.gain.value = 0;
    source.connect(analyser);
    analyser.connect(processor);
    processor.connect(silentGain);
    silentGain.connect(audioCtx.destination);

    drawMeterFromAnalyser(analyser, () => state.liveWs === lws);

    processor.onaudioprocess = (ev) => {
      if (lws.readyState !== WebSocket.OPEN) return;
      const pcm = downsampleBuffer(ev.inputBuffer.getChannelData(0), audioCtx.sampleRate, 16000);
      const pcmB64 = floatToPcm16Base64(pcm);
      lws.send(JSON.stringify({ type: "audio", data: pcmB64 }));
    };

    lws.onmessage = (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.type === "live_ready") {
        setAgentState("listening", `Gemini Live active (${msg.model})`);
      } else if (msg.type === "status") {
        setAgentState(msg.state || "listening", msg.detail || "");
      } else if (msg.type === "audio" && msg.data) {
        setAgentState("speaking", "Gemini Live speaking");
        playPcm24Base64(msg.data);
      } else if (msg.type === "input_transcript" && msg.text) {
        appendChatMessage("user", msg.text, "voice");
      } else if (msg.type === "output_transcript" && msg.text) {
        appendChatMessage("assistant", msg.text, "live voice");
      } else if (msg.type === "tool_start") {
        appendToolEvent(`-> ${msg.name} (live)`, msg.args || {});
      } else if (msg.type === "tool_result") {
        appendToolEvent(`<- ${msg.name} (live)`, msg.result || {});
        if (["remember_fact", "forget_memory", "manage_tasks"].includes(msg.name)) {
          refreshMemories();
          refreshTasks();
        }
      } else if (msg.type === "screen_capture" && msg.data_base64) {
        els.screenPreview.src = `data:${msg.mime_type || "image/jpeg"};base64,${msg.data_base64}`;
        els.visionPanel.classList.remove("hidden");
      } else if (msg.type === "client_action" && msg.action) {
        appendActionButtons([msg.action]);
        launchClientAction(msg.action, true);
      } else if (msg.type === "confirmation_request") {
        state.pendingRequestId = msg.request_id;
        state.pendingConfirmSource = "live";
        els.approvalTitle.textContent = `Approve ${msg.tool}?`;
        els.approvalArgs.textContent = JSON.stringify(msg.args || {}, null, 2);
        els.approvalBanner.classList.remove("hidden");
        setAgentState("awaiting_approval", `Waiting approval for ${msg.tool}`);
      } else if (msg.type === "turn_complete") {
        setAgentState("listening", "Gemini Live listening");
      } else if (msg.type === "error") {
        appendChatMessage("system", msg.message);
      }
    };

    lws.onclose = () => {
      processor.disconnect();
      silentGain.disconnect();
      source.disconnect();
      stream.getTracks().forEach((t) => t.stop());
      audioCtx.close();
      state.liveWs = null;
      state.liveStream = null;
      state.liveAudioCtx = null;
      if (state.pendingConfirmSource === "live") {
        state.pendingRequestId = null;
        state.pendingConfirmSource = null;
        els.approvalBanner.classList.add("hidden");
      }
      els.liveBtn.classList.remove("active");
      els.liveLabel.textContent = "Connect Gemini Live Audio";
      setAgentState("idle", "Standing by");
    };
  } catch (err) {
    appendChatMessage("system", `Microphone error: ${err.message}`);
  }
}

// --- Event Listeners ---
els.chatForm.addEventListener("submit", (e) => {
  e.preventDefault();
  const txt = els.chatInput.value;
  els.chatInput.value = "";
  sendUserMessage(txt);
});

els.pttBtn.addEventListener("click", () => {
  if (state.listeningPtt) {
    stopPttRecording(true);
    return;
  }
  if (state.isProcessing) {
    els.voiceHint.textContent = "Still processing previous request...";
    return;
  }

  stopSpeaking();
  state.wakeActive = false;
  state.awakeUntil = 0;
  els.wakeToggle.checked = false;
  clearWakeRestartTimer();
  pauseSpeechRecognition();
  stopVadWakeWord();

  state.listeningPtt = true;
  els.pttBtn.classList.add("active");
  els.pttLabel.textContent = "Listening... (Click to Send)";
  els.voiceHint.textContent = "Speak your command; auto-sends on pause or click to send.";
  startPttSpeechRecognition();
});

els.wakeToggle.addEventListener("change", () => {
  state.wakeActive = els.wakeToggle.checked;
  state.wakeErrorCount = 0;
  state.awakeUntil = 0;
  if (state.wakeActive) {
    if (state.listeningPtt) {
      stopPttRecording(false);
    }
    if (state.speechApiBlocked || !state.recognition) {
      startVadWakeWord();
    } else {
      state.recognition.continuous = true;
      state.recognition.interimResults = false;
      els.voiceHint.textContent = `Say "${state.wakeWord} <command>" or just "${state.wakeWord}".`;
      scheduleWakeRestart(50);
    }
  } else {
    pauseSpeechRecognition();
    stopVadWakeWord();
    setAgentState("idle", "Standing by");
  }
});

els.liveBtn.addEventListener("click", toggleGeminiLive);
els.approveBtn.addEventListener("click", () => respondConfirmation(true));
els.denyBtn.addEventListener("click", () => respondConfirmation(false));

els.clearToolsBtn.addEventListener("click", () => {
  els.toolFeed.innerHTML = '<div class="empty-state">No tool executions yet.</div>';
});

els.clearChatBtn.addEventListener("click", async () => {
  await apiFetch("/api/history/clear", { method: "POST" });
  refreshHistory();
});

document.querySelectorAll(".btn-chip").forEach((btn) => {
  btn.addEventListener("click", () => {
    const prompt = btn.getAttribute("data-prompt");
    if (prompt) sendUserMessage(prompt);
  });
});

els.imageInput.addEventListener("change", () => {
  const file = els.imageInput.files && els.imageInput.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {
    const result = String(reader.result || "");
    const idx = result.indexOf(",");
    state.pendingImage = {
      mime_type: file.type || "image/png",
      data_base64: idx >= 0 ? result.slice(idx + 1) : result,
    };
    els.attachmentName.textContent = `Attached: ${file.name}`;
    els.attachmentBar.classList.remove("hidden");
  };
  reader.readAsDataURL(file);
});

els.removeAttachmentBtn.addEventListener("click", clearAttachment);

els.memSearch.addEventListener("input", () => {
  clearTimeout(state.memSearchTimer);
  state.memSearchTimer = setTimeout(() => {
    refreshMemories().catch(() => {});
  }, 250);
});

els.memAddForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const content = els.memAddInput.value.trim();
  if (!content) return;
  await apiFetch("/api/memories", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ content, category: "fact", importance: 3 }),
  });
  els.memAddInput.value = "";
  refreshMemories();
});

els.taskAddForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const title = els.taskAddInput.value.trim();
  if (!title) return;
  await apiFetch("/api/tasks", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ title }),
  });
  els.taskAddInput.value = "";
  refreshTasks();
});

// Initialize HUD & PWA
function setupPwaInstall() {
  if ("serviceWorker" in navigator) {
    navigator.serviceWorker.register("/sw.js").catch(() => {});
  }
  window.addEventListener("beforeinstallprompt", (e) => {
    e.preventDefault();
    state.deferredInstallPrompt = e;
    if (els.installAppBtn) {
      els.installAppBtn.classList.remove("hidden");
    }
  });
  window.addEventListener("appinstalled", () => {
    state.deferredInstallPrompt = null;
    if (els.installAppBtn) {
      els.installAppBtn.classList.add("hidden");
    }
  });
  if (els.installAppBtn) {
    els.installAppBtn.addEventListener("click", async () => {
      if (!state.deferredInstallPrompt) return;
      state.deferredInstallPrompt.prompt();
      await state.deferredInstallPrompt.userChoice.catch(() => {});
      state.deferredInstallPrompt = null;
      els.installAppBtn.classList.add("hidden");
    });
  }
}

setupPwaInstall();
setupSpeechRecognition();
connectAgentWs();
refreshHealthAndSystem();
refreshHistory();
refreshMemories();
refreshTasks();
setInterval(() => {
  if (state.deploymentMode !== "vercel") {
    refreshHealthAndSystem();
  }
}, 5000);
