"use strict";

const $ = (id) => document.getElementById(id);
const DEFAULTS = { dilate: 3, feather: 3, crf: 16, minimax_steps: 6, opencv_method: "telea", theme: "system" };
const ENGINE_SHORT = { propainter: "标准", minimax: "高质量", opencv: "无显卡" };

const state = {
  status: null,
  file: null,
  engine: null,
  session: null,      // {session_id, info, original_name}
  objects: [],
  selected: new Set(),
  frame: 0,
  view: "mask",
  tool: "box",
  previewUrl: null,
  previewKey: "",
  settings: { ...DEFAULTS },
  jobs: [],
  openPlayers: new Set(),
};

// ---------------------------------------------------------------- utilities

function store(key, value) { try { localStorage.setItem(key, JSON.stringify(value)); } catch (e) { /* private mode */ } }
function load(key, fallback) { try { const v = localStorage.getItem(key); return v ? JSON.parse(v) : fallback; } catch (e) { return fallback; } }

let toastTimer;
function toast(message, isError = false) {
  const el = $("toast");
  el.textContent = message;
  el.classList.toggle("error", isError);
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.hidden = true; }, isError ? 6000 : 3000);
}

async function api(path, options = {}) {
  const init = { ...options };
  if (init.json !== undefined) {
    init.method = init.method || "POST";
    init.headers = { "Content-Type": "application/json" };
    init.body = JSON.stringify(init.json);
    delete init.json;
  }
  let res;
  try { res = await fetch(path, init); } catch (e) { throw new Error("连不上本机服务，请确认 start-server.bat 已运行。"); }
  if (!res.ok) {
    let detail = `请求失败（${res.status}）`;
    try { const body = await res.json(); if (body.detail) detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail); } catch (e) { /* not json */ }
    throw new Error(detail);
  }
  return res;
}

function formatBytes(n) {
  if (n > 1e9) return (n / 1e9).toFixed(2) + " GB";
  if (n > 1e6) return (n / 1e6).toFixed(1) + " MB";
  return Math.max(1, Math.round(n / 1e3)) + " KB";
}

function setBusy(text) {
  $("stage-busy").hidden = !text;
  $("stage-busy-text").textContent = text || "";
}

// ---------------------------------------------------------------- theme & settings

function applyTheme(theme) {
  if (theme === "light" || theme === "dark") document.documentElement.dataset.theme = theme;
  else delete document.documentElement.dataset.theme;
  try { localStorage.setItem("wmc-theme", theme); } catch (e) { /* ignore */ }
}

function currentThemeIsDark() {
  const t = document.documentElement.dataset.theme;
  if (t) return t === "dark";
  return window.matchMedia("(prefers-color-scheme: dark)").matches;
}

function loadSettings() {
  state.settings = { ...DEFAULTS, ...load("wmc-settings", {}) };
  state.settings.theme = localStorage.getItem("wmc-theme") || state.settings.theme;
  $("set-dilate").value = state.settings.dilate;
  $("set-feather").value = state.settings.feather;
  $("set-crf").value = String(state.settings.crf);
  $("set-steps").value = String(state.settings.minimax_steps);
  $("set-opencv").value = state.settings.opencv_method;
  $("set-theme").value = state.settings.theme;
}

function saveSettings() {
  const clamp = (v, lo, hi, d) => { const n = parseInt(v, 10); return Number.isFinite(n) ? Math.min(hi, Math.max(lo, n)) : d; };
  state.settings.dilate = clamp($("set-dilate").value, 0, 40, DEFAULTS.dilate);
  state.settings.feather = clamp($("set-feather").value, 0, 40, DEFAULTS.feather);
  state.settings.crf = clamp($("set-crf").value, 0, 40, DEFAULTS.crf);
  state.settings.minimax_steps = clamp($("set-steps").value, 1, 50, DEFAULTS.minimax_steps);
  state.settings.opencv_method = $("set-opencv").value;
  state.settings.theme = $("set-theme").value;
  store("wmc-settings", state.settings);
  applyTheme(state.settings.theme);
  invalidatePreview();
}

function requestSettings() {
  const s = state.settings;
  return { dilate: s.dilate, feather: s.feather, crf: s.crf, minimax_steps: s.minimax_steps, opencv_method: s.opencv_method };
}

function toggleSettings(open) {
  const panel = $("settings-panel");
  const show = open ?? panel.hidden;
  panel.hidden = !show;
  $("settings-toggle").setAttribute("aria-expanded", String(show));
}

// ---------------------------------------------------------------- status & engines

async function loadStatus() {
  const el = $("service-status");
  try {
    state.status = await (await api("/api/status")).json();
  } catch (e) {
    el.textContent = "本机服务未连接";
    el.className = "service-status warn";
    return;
  }
  const s = state.status;
  el.textContent = s.gpu ? `显卡就绪 · ${s.gpu.replace(/^NVIDIA GeForce /, "")}` : "未检测到显卡，仅可用快速模式";
  el.className = "service-status " + (s.gpu ? "online" : "warn");
  renderEngines();
}

function renderEngines() {
  const box = $("engine-switch");
  const engines = state.status?.engines || [];
  const saved = load("wmc-engine", null);
  const usable = engines.filter((e) => !e.unavailable).map((e) => e.name);
  state.engine = usable.includes(saved) ? saved : (usable.includes(state.status.default_engine) ? state.status.default_engine : usable[0]);
  box.innerHTML = "";
  for (const e of engines) {
    const label = document.createElement("label");
    label.title = e.unavailable ? `不可用：${e.unavailable}` : e.description;
    label.innerHTML = `<input type="radio" name="engine" value="${e.name}"><span>${ENGINE_SHORT[e.name] || e.label}</span>`;
    const input = label.querySelector("input");
    input.checked = e.name === state.engine;
    input.disabled = !!e.unavailable;
    input.addEventListener("change", () => { state.engine = e.name; store("wmc-engine", e.name); renderEngineNote(); invalidatePreview(); });
    box.appendChild(label);
  }
  renderEngineNote();
}

function renderEngineNote() {
  const e = (state.status?.engines || []).find((x) => x.name === state.engine);
  const text = e ? `${e.label}：${e.description}` : "没有可用的去除引擎，请先运行 scripts/setup_models.py。";
  $("engine-note").textContent = text;
  $("run-note").textContent = e ? `使用 ${e.label}。成品保存在 output 文件夹，原音轨保留。` : text;
}

// ---------------------------------------------------------------- choose & upload

function setFile(file) {
  state.file = file;
  const zone = $("drop-zone");
  zone.classList.toggle("has-file", !!file);
  $("drop-title").textContent = file ? file.name : "把视频拖到这里，或点击选择";
  $("drop-hint").textContent = file ? "点击可重新选择" : "视频只在这台电脑上处理";
  $("file-summary").textContent = file ? `${formatBytes(file.size)} · 准备就绪` : "还没有选择文件";
  $("clear-file").hidden = !file;
  $("upload-button").disabled = !file;
}

function uploadWithProgress(file, onProgress) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/sessions");
    xhr.upload.onprogress = (ev) => { if (ev.lengthComputable) onProgress(ev.loaded / ev.total); };
    xhr.onload = () => {
      let body = {};
      try { body = JSON.parse(xhr.responseText); } catch (e) { /* ignore */ }
      if (xhr.status >= 200 && xhr.status < 300) resolve(body);
      else reject(new Error(body.detail || `上传失败（${xhr.status}）`));
    };
    xhr.onerror = () => reject(new Error("上传中断，请确认本机服务仍在运行。"));
    const form = new FormData();
    form.append("video", file);
    xhr.send(form);
  });
}

async function startSession() {
  if (!state.file) return;
  const button = $("upload-button");
  const label = button.querySelector("span");
  button.disabled = true;
  try {
    const session = await uploadWithProgress(state.file, (p) => { label.textContent = `上传中 ${Math.round(p * 100)}%`; });
    openEditor(session);
    if ($("detect-mode").value === "auto") await runDetection();
    else renderObjects();
  } catch (e) {
    toast(e.message, true);
  } finally {
    label.textContent = "上传并定位水印";
    button.disabled = !state.file;
  }
}

function openEditor(session) {
  state.session = session;
  state.objects = [];
  state.selected = new Set();
  state.frame = 0;
  state.showAllCandidates = false;
  invalidatePreview();
  const info = session.info;
  $("video-title").textContent = session.original_name;
  $("video-meta").textContent = `${info.width}×${info.height} · ${info.frame_count} 帧 · ${info.fps.toFixed(2)} fps`;
  const slider = $("frame-slider");
  slider.max = Math.max(0, info.frame_count - 1);
  slider.value = 0;
  $("composer").hidden = true;
  $("editor").hidden = false;
  setView("mask");
  refreshStage();
}

function closeEditor() {
  state.session = null;
  $("editor").hidden = true;
  $("composer").hidden = false;
  setFile(null);
  $("file-input").value = "";
}

async function runDetection() {
  setBusy("正在自动检测水印…首次会加载 SAM 2.1 模型，约需半分钟");
  try {
    const data = await (await api(`/api/sessions/${state.session.session_id}/detect`, { method: "POST" })).json();
    state.objects = data.objects;
    // Preselect only confident, watermark-sized candidates: refined by SAM, under ~2.5% of the frame.
    const info = state.session.info;
    const frameArea = info.width * info.height;
    const top = state.objects.length ? state.objects[0].score || 0 : 0;
    state.objects.slice(0, 3).forEach((o) => {
      const boxArea = o.bbox[2] * o.bbox[3];
      if (o.refined && boxArea <= 0.025 * frameArea && (o.score || 0) >= top * 0.75) state.selected.add(o.id);
    });
    if (!data.sam_used && state.status?.sam?.unavailable) toast(`轮廓精修未启用：${state.status.sam.unavailable}`);
  } catch (e) {
    toast(e.message, true);
  } finally {
    setBusy(null);
    renderObjects();
    refreshStage();
  }
}

// ---------------------------------------------------------------- stage

function setView(view) {
  state.view = view;
  for (const input of document.querySelectorAll('input[name="view"]')) input.checked = input.value === view;
}

function invalidatePreview() {
  if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
  state.previewUrl = null;
  state.previewKey = "";
  if (state.view === "preview") setView("mask");
}

function stageWidth() {
  return Math.min(1600, Math.round(($("stage").clientWidth || 900) * (window.devicePixelRatio || 1)));
}

let stageRequest = 0;
function refreshStage() {
  if (!state.session) return;
  const img = $("stage-image");
  const id = state.session.session_id;
  const ticket = ++stageRequest;
  let src;
  if (state.view === "preview" && state.previewUrl) {
    src = state.previewUrl;
  } else {
    const objects = state.view === "mask" ? [...state.selected].join(",") : "";
    src = `/api/sessions/${id}/frame/${state.frame}?width=${stageWidth()}&objects=${encodeURIComponent(objects)}`;
  }
  const loader = new Image();
  loader.onload = () => { if (ticket === stageRequest) { img.src = src; drawOverlay(); } };
  loader.onerror = () => { if (ticket === stageRequest) toast("读取画面失败。", true); };
  loader.src = src;
  $("frame-label").textContent = `第 ${state.frame} 帧`;
}

function setFrame(index) {
  const max = Math.max(0, (state.session?.info.frame_count || 1) - 1);
  state.frame = Math.min(max, Math.max(0, Math.round(index)));
  $("frame-slider").value = state.frame;
  invalidatePreview();
  refreshStage();
}

// Drawing on the overlay canvas (box drag or clicks), in display pixels.
let drag = null;

function canvasPoint(ev) {
  const rect = $("stage-canvas").getBoundingClientRect();
  return { x: ev.clientX - rect.left, y: ev.clientY - rect.top, w: rect.width, h: rect.height };
}

function drawOverlay() {
  const canvas = $("stage-canvas");
  const rect = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(rect.width * dpr);
  canvas.height = Math.round(rect.height * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, rect.width, rect.height);
  if (!drag) return;
  const accent = getComputedStyle(document.documentElement).getPropertyValue("--accent").trim() || "#206747";
  const x = Math.min(drag.x0, drag.x1), y = Math.min(drag.y0, drag.y1);
  ctx.fillStyle = currentThemeIsDark() ? "#9ad7ad33" : "#20674733";
  ctx.strokeStyle = accent;
  ctx.lineWidth = 2;
  ctx.setLineDash([6, 4]);
  ctx.fillRect(x, y, Math.abs(drag.x1 - drag.x0), Math.abs(drag.y1 - drag.y0));
  ctx.strokeRect(x, y, Math.abs(drag.x1 - drag.x0), Math.abs(drag.y1 - drag.y0));
}

function toVideo(p) {
  const info = state.session.info;
  return [p.x * info.width / p.w, p.y * info.height / p.h];
}

async function addObject(payload) {
  setBusy("正在用 SAM 2.1 找出水印轮廓…");
  try {
    const obj = await (await api(`/api/sessions/${state.session.session_id}/objects`, {
      json: { frame_index: state.frame, track: false, ...payload },
    })).json();
    state.objects.push(obj);
    state.selected.add(obj.id);
    invalidatePreview();
    setView("mask");
  } catch (e) {
    toast(e.message, true);
  } finally {
    setBusy(null);
    renderObjects();
    refreshStage();
  }
}

function onPointerDown(ev) {
  if (!state.session || !$("stage-busy").hidden) return;
  const p = canvasPoint(ev);
  drag = { x0: p.x, y0: p.y, x1: p.x, y1: p.y, w: p.w, h: p.h, button: ev.button };
  $("stage-canvas").setPointerCapture(ev.pointerId);
}

function onPointerMove(ev) {
  if (!drag) return;
  const p = canvasPoint(ev);
  if (state.tool === "box") { drag.x1 = Math.min(Math.max(p.x, 0), p.w); drag.y1 = Math.min(Math.max(p.y, 0), p.h); drawOverlay(); }
}

function onPointerUp(ev) {
  if (!drag) return;
  const d = drag;
  drag = null;
  drawOverlay();
  const small = Math.abs(d.x1 - d.x0) < 6 || Math.abs(d.y1 - d.y0) < 6;
  if (state.tool === "box" && !small) {
    const [x0, y0] = toVideo({ x: Math.min(d.x0, d.x1), y: Math.min(d.y0, d.y1), w: d.w, h: d.h });
    const [x1, y1] = toVideo({ x: Math.max(d.x0, d.x1), y: Math.max(d.y0, d.y1), w: d.w, h: d.h });
    addObject({ box: [x0, y0, x1, y1] });
  } else {
    const [x, y] = toVideo({ x: d.x0, y: d.y0, w: d.w, h: d.h });
    addObject({ points: [[x, y, 1]] });
  }
}

// ---------------------------------------------------------------- objects

function renderObjects() {
  const list = $("object-list");
  list.innerHTML = "";
  $("object-count").textContent = state.objects.length;
  $("objects-empty").hidden = state.objects.length > 0;
  const samOff = state.status?.sam?.unavailable;
  // Long candidate lists bury the useful ones: show the top few unless asked for more.
  const autos = state.objects.filter((o) => o.kind === "auto");
  const hiddenAutos = state.showAllCandidates ? [] : autos.slice(4).filter((o) => !state.selected.has(o.id));
  for (const obj of state.objects) {
    if (hiddenAutos.includes(obj)) continue;
    const item = document.createElement("div");
    item.className = "object-item" + (state.selected.has(obj.id) ? " selected" : "");
    const [x, y, w, h] = obj.bbox;
    const where = `位置 ${x},${y} · ${w}×${h}`;
    const kind = obj.kind === "auto" ? (obj.refined ? "自动检测 · 已精修轮廓" : "自动检测") : "手动选择";
    item.innerHTML = `
      <input type="checkbox" aria-label="去除 ${obj.label}">
      <div class="object-main"><b></b><small></small></div>
      <div class="object-actions"></div>`;
    item.querySelector("b").textContent = obj.label;
    item.querySelector("small").textContent = `${kind} · ${where}`;
    const check = item.querySelector("input");
    check.checked = state.selected.has(obj.id);
    check.addEventListener("change", () => {
      if (check.checked) state.selected.add(obj.id); else state.selected.delete(obj.id);
      item.classList.toggle("selected", check.checked);
      invalidatePreview();
      refreshStage();
    });
    const actions = item.querySelector(".object-actions");
    if (obj.prompt && !samOff) {
      const label = document.createElement("label");
      label.className = "track-toggle";
      label.title = "水印位置会变化时打开：逐帧跟踪，处理会慢一些";
      label.innerHTML = `<input type="checkbox"> 随画面移动`;
      const tog = label.querySelector("input");
      tog.checked = !!obj.track;
      tog.addEventListener("change", async () => {
        try {
          const updated = await (await api(`/api/sessions/${state.session.session_id}/objects/${obj.id}`, { method: "PATCH", json: { track: tog.checked } })).json();
          Object.assign(obj, updated);
        } catch (e) { tog.checked = !tog.checked; toast(e.message, true); }
      });
      actions.appendChild(label);
    }
    const del = document.createElement("button");
    del.className = "icon-button";
    del.type = "button";
    del.textContent = "×";
    del.setAttribute("aria-label", `删除 ${obj.label}`);
    del.addEventListener("click", async () => {
      try {
        await api(`/api/sessions/${state.session.session_id}/objects/${obj.id}`, { method: "DELETE" });
        state.objects = state.objects.filter((o) => o.id !== obj.id);
        state.selected.delete(obj.id);
        invalidatePreview();
        renderObjects();
        refreshStage();
      } catch (e) { toast(e.message, true); }
    });
    actions.appendChild(del);
    list.appendChild(item);
  }
  if (hiddenAutos.length) {
    const more = makeButton(`显示其余 ${hiddenAutos.length} 个候选`, "text-button more-button", () => { state.showAllCandidates = true; renderObjects(); });
    list.appendChild(more);
  }
  $("run-button").disabled = state.selected.size === 0 || !state.engine;
  $("preview-button").disabled = state.selected.size === 0 || !state.engine;
}

// ---------------------------------------------------------------- preview & run

async function runPreview() {
  if (!state.selected.size) return;
  const key = JSON.stringify([state.frame, [...state.selected].sort(), state.engine, requestSettings()]);
  if (state.previewUrl && key === state.previewKey) { setView("preview"); refreshStage(); return; }
  setBusy(state.engine === "minimax" ? "正在生成预览…首次加载扩散模型约需一分钟" : "正在生成预览…");
  try {
    const res = await api(`/api/sessions/${state.session.session_id}/preview`, {
      json: { object_ids: [...state.selected], frame_index: state.frame, engine: state.engine, settings: requestSettings() },
    });
    invalidatePreview();
    state.previewUrl = URL.createObjectURL(await res.blob());
    state.previewKey = key;
    setView("preview");
    refreshStage();
  } catch (e) {
    toast(e.message, true);
  } finally {
    setBusy(null);
  }
}

async function runJob() {
  if (!state.selected.size) return;
  const button = $("run-button");
  button.disabled = true;
  try {
    await api("/api/jobs", {
      json: { session_id: state.session.session_id, object_ids: [...state.selected], engine: state.engine, settings: requestSettings() },
    });
    toast("已加入任务列表，处理完成后可以下载。");
    await refreshJobs();
    document.querySelector(".queue-section").scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (e) {
    toast(e.message, true);
  } finally {
    button.disabled = state.selected.size === 0;
  }
}

// ---------------------------------------------------------------- jobs

function jobStatusText(job) {
  if (job.state === "running") return `${job.stage} · ${Math.round(job.progress * 100)}%`;
  if (job.state === "queued") return "排队中";
  if (job.state === "done") return `已完成 · ${job.output_name}`;
  if (job.state === "failed") return `失败：${job.message}`;
  return job.stage;
}

function renderJobs() {
  const list = $("job-list");
  $("job-count").textContent = state.jobs.length;
  $("jobs-empty").hidden = state.jobs.length > 0;
  const existing = new Map([...list.children].map((el) => [el.dataset.id, el]));
  const keep = new Set();
  for (const job of state.jobs) {
    keep.add(job.id);
    let item = existing.get(job.id);
    if (!item) {
      item = document.createElement("div");
      item.dataset.id = job.id;
      item.innerHTML = `<h3></h3><div class="queue-meta"></div><div class="queue-status"></div>
        <div class="progress-track"><div class="progress-fill"></div></div><div class="queue-actions"></div>`;
      list.appendChild(item);
    }
    const signature = `${job.state}|${job.output_name}`;
    item.className = `queue-item ${job.state}`;
    item.querySelector("h3").textContent = job.title;
    item.querySelector(".queue-meta").textContent = new Date(job.created * 1000).toLocaleString();
    const status = item.querySelector(".queue-status");
    status.textContent = jobStatusText(job);
    status.classList.toggle("running", job.state === "running");
    item.querySelector(".progress-track").hidden = !(job.state === "running" || job.state === "queued");
    item.querySelector(".progress-fill").style.width = `${Math.round(job.progress * 100)}%`;
    if (item.dataset.signature !== signature) {
      item.dataset.signature = signature;
      const actions = item.querySelector(".queue-actions");
      actions.innerHTML = "";
      if (job.state === "running" || job.state === "queued") {
        actions.appendChild(makeButton("取消", "text-button", () => api(`/api/jobs/${job.id}/cancel`, { method: "POST" }).then(refreshJobs).catch((e) => toast(e.message, true))));
      }
      if (job.state === "done") {
        actions.appendChild(makeButton("播放", "quiet-button", () => togglePlayer(item, job)));
        const a = document.createElement("a");
        a.className = "text-button";
        a.href = `/api/jobs/${job.id}/download`;
        a.textContent = "下载";
        actions.appendChild(a);
        actions.appendChild(makeButton("打开文件夹", "text-button", () => api(`/api/jobs/${job.id}/reveal`, { method: "POST" }).catch((e) => toast(e.message, true))));
      }
    }
  }
  for (const [id, el] of existing) if (!keep.has(id)) el.remove();
}

function makeButton(text, cls, onClick) {
  const b = document.createElement("button");
  b.type = "button";
  b.className = cls;
  b.textContent = text;
  b.addEventListener("click", onClick);
  return b;
}

function togglePlayer(item, job) {
  const current = item.querySelector("video");
  if (current) { current.remove(); return; }
  const video = document.createElement("video");
  video.controls = true;
  video.src = `/api/jobs/${job.id}/download?inline=true`;
  item.appendChild(video);
  video.play().catch(() => {});
}

let jobTimer;
async function refreshJobs() {
  clearTimeout(jobTimer);
  try {
    state.jobs = await (await api("/api/jobs")).json();
    renderJobs();
  } catch (e) { /* service down: status line shows it */ }
  const active = state.jobs.some((j) => j.state === "running" || j.state === "queued");
  jobTimer = setTimeout(refreshJobs, active ? 1000 : 5000);
}

// ---------------------------------------------------------------- wiring

function wire() {
  $("theme-toggle").addEventListener("click", () => {
    const next = currentThemeIsDark() ? "light" : "dark";
    $("set-theme").value = next;
    saveSettings();
  });
  $("settings-toggle").addEventListener("click", () => toggleSettings());
  $("settings-close").addEventListener("click", () => toggleSettings(false));
  for (const id of ["set-dilate", "set-feather", "set-crf", "set-steps", "set-opencv", "set-theme"]) $(id).addEventListener("change", saveSettings);
  $("settings-reset").addEventListener("click", () => { store("wmc-settings", DEFAULTS); try { localStorage.removeItem("wmc-theme"); } catch (e) { /* ignore */ } loadSettings(); saveSettings(); toast("已恢复默认偏好。"); });

  const zone = $("drop-zone");
  $("file-input").addEventListener("change", (ev) => setFile(ev.target.files[0] || null));
  zone.addEventListener("dragover", (ev) => { ev.preventDefault(); zone.classList.add("dragging"); });
  zone.addEventListener("dragleave", () => zone.classList.remove("dragging"));
  zone.addEventListener("drop", (ev) => {
    ev.preventDefault();
    zone.classList.remove("dragging");
    const file = ev.dataTransfer.files[0];
    if (file) setFile(file);
  });
  $("clear-file").addEventListener("click", () => { setFile(null); $("file-input").value = ""; });
  $("upload-button").addEventListener("click", startSession);
  $("change-video").addEventListener("click", closeEditor);

  for (const input of document.querySelectorAll('input[name="tool"]')) input.addEventListener("change", () => { state.tool = input.value; });
  for (const input of document.querySelectorAll('input[name="view"]')) {
    input.addEventListener("change", () => {
      if (input.value === "preview" && !state.previewUrl) { runPreview(); return; }
      state.view = input.value;
      refreshStage();
    });
  }
  const canvas = $("stage-canvas");
  canvas.addEventListener("pointerdown", onPointerDown);
  canvas.addEventListener("pointermove", onPointerMove);
  canvas.addEventListener("pointerup", onPointerUp);
  canvas.addEventListener("pointercancel", () => { drag = null; drawOverlay(); });

  const slider = $("frame-slider");
  let sliderTimer;
  slider.addEventListener("input", () => {
    $("frame-label").textContent = `第 ${slider.value} 帧`;
    clearTimeout(sliderTimer);
    sliderTimer = setTimeout(() => setFrame(+slider.value), 150);
  });
  const step = () => Math.max(1, Math.round(state.session?.info.fps || 25));
  $("frame-prev").addEventListener("click", () => setFrame(state.frame - step()));
  $("frame-next").addEventListener("click", () => setFrame(state.frame + step()));

  $("preview-button").addEventListener("click", runPreview);
  $("run-button").addEventListener("click", runJob);
  $("clear-jobs").addEventListener("click", () => api("/api/jobs", { method: "DELETE" }).then(refreshJobs).catch((e) => toast(e.message, true)));

  let resizeTimer;
  window.addEventListener("resize", () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(drawOverlay, 100); });
}

loadSettings();
applyTheme(state.settings.theme);
wire();
loadStatus();
refreshJobs();
