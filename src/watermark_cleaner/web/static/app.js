"use strict";

const $ = (id) => document.getElementById(id);
const DEFAULTS = { dilate: 3, feather: 3, crf: 16, minimax_steps: 6, opencv_method: "telea", theme: "system" };
const MEDIA_EXT = {
  video: [".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".flv", ".ts"],
  image: [".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"],
  pdf: [".pdf"],
  docx: [".docx", ".doc", ".wps", ".rtf"],
};
const mediaLabel = (media) => t(`media.${media}`);
const IMAGE_EXT = new Set(MEDIA_EXT.image);

const state = {
  status: null,
  file: null,
  fileMedia: null,    // media of the chosen (not yet uploaded) file
  engine: null,
  session: null,      // {session_id, info, original_name}
  objects: [],
  selected: new Set(),
  frame: 0,
  view: "mask",
  tool: "box",
  previewUrl: null,
  previewKey: "",
  busy: null,         // key of the busy message on the stage
  settings: { ...DEFAULTS },
  jobs: [],
  openPlayers: new Set(),
  license: null,      // /api/license; edition "personal" has nothing to show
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
  const init = { ...options, headers: { "X-UI-Lang": I18N.get() } };
  if (init.json !== undefined) {
    init.method = init.method || "POST";
    init.headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(init.json);
    delete init.json;
  }
  let res;
  try { res = await fetch(path, init); } catch (e) { throw new Error(t("err.offline")); }
  if (!res.ok) {
    let detail = t("err.request", { status: res.status });
    try { const body = await res.json(); if (body.detail) detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail); } catch (e) { /* not json */ }
    const error = new Error(detail);
    error.license = res.headers.get("X-License-Required");   // commercial edition: not licensed
    throw error;
  }
  return res;
}

function formatBytes(n) {
  if (n > 1e9) return (n / 1e9).toFixed(2) + " GB";
  if (n > 1e6) return (n / 1e6).toFixed(1) + " MB";
  return Math.max(1, Math.round(n / 1e3)) + " KB";
}

function mediaOfName(name) {
  const ext = (name.match(/\.[^.]+$/) || [""])[0].toLowerCase();
  return Object.keys(MEDIA_EXT).find((m) => MEDIA_EXT[m].includes(ext)) || null;
}

function currentMedia() { return state.session?.media || state.fileMedia || "video"; }
function isPaged() { return ["pdf", "docx"].includes(currentMedia()); }

// Size of the picture on screen in source pixels (PDF pages can differ in size).
function frameSize() {
  const info = state.session.info;
  const page = info.pages && info.pages[state.frame];
  return page ? { width: page[0], height: page[1] } : { width: info.width, height: info.height };
}

function setBusy(key) {
  state.busy = key || null;
  $("stage-busy").hidden = !key;
  $("stage-busy-text").textContent = key ? t(key) : "";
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
    $("detect-mode").querySelector('[value="cloud"]').hidden = !state.status.modal_gpu;
    $("component-settings").hidden = state.status.public_trial;
    if (state.status.public_trial) $("file-input").accept = ".mp4,video/mp4";
  } catch (e) {
    el.textContent = t("status.offline");
    el.className = "service-status warn";
    return;
  }
  const s = state.status;
  const cloudGpu = (s.engines || []).some((engine) => engine.name.startsWith("modal_") && !engine.unavailable);
  el.textContent = cloudGpu ? t("status.cloudgpu") : s.gpu ? t("status.gpu", { gpu: s.gpu.replace(/^NVIDIA GeForce /, "") }) : t("status.nogpu");
  el.className = "service-status " + (cloudGpu || s.gpu ? "online" : "warn");
  renderEngines();
}

// ---------------------------------------------------------------- license (commercial edition)

const DAY_MS = 86400000;

function licenseSummary(lic) {
  if (!lic.allowed) return t("license.blocked");
  if (lic.state === "PERMANENT") return t("license.permanent");
  const days = Math.max(1, Math.ceil(lic.remaining_ms / DAY_MS));
  return t(lic.state === "TRIAL" ? "license.trial" : "license.active", { days });
}

function renderLicense() {
  const lic = state.license;
  const button = $("license-status");
  button.hidden = !lic || lic.edition !== "commercial";
  if (button.hidden) return;
  const ending = lic.allowed && lic.remaining_ms !== null && lic.remaining_ms < 3 * DAY_MS;
  button.textContent = licenseSummary(lic);
  button.className = "license-status" + (!lic.allowed ? " error" : ending ? " warn" : "");

  const line = $("license-state");
  line.replaceChildren();
  const strong = document.createElement("strong");
  strong.textContent = licenseSummary(lic);
  line.append(strong);
  const extra = [];
  if (lic.allowed && lic.expires_at) extra.push(t("license.until", { date: new Date(lic.expires_at).toLocaleDateString(I18N.get()) }));
  if (lic.allowed && lic.offline) extra.push(t("license.offline"));
  if (!lic.allowed && lic.message) extra.push(lic.message);
  if (extra.length) line.append(document.createElement("br"), extra.join(" · "));
}

function showLicenseError(message) {
  const el = $("license-error");
  el.textContent = message || "";
  el.hidden = !message;
}

function openLicense(message) {
  renderLicense();
  showLicenseError(message);
  const dialog = $("license-dialog");
  if (!dialog.open) dialog.showModal();
  $("license-code").focus();
}

async function loadLicense() {
  try {
    state.license = await (await api("/api/license")).json();
  } catch (e) {
    state.license = null;
  }
  renderLicense();
  if (state.license?.edition === "commercial" && !state.license.allowed) openLicense();
}

async function licenseAction(path, body) {
  const buttons = [$("license-activate"), $("license-refresh")];
  for (const b of buttons) b.disabled = true;
  showLicenseError("");
  try {
    state.license = await (await api(path, body ? { json: body } : { method: "POST" })).json();
    renderLicense();
    if (state.license.activation_error) {
      showLicenseError(state.license.activation_error);   // the code was refused; the current license stays
    } else if (state.license.allowed) {
      $("license-dialog").close();
      $("license-code").value = "";
      toast(body ? t("license.activated") : licenseSummary(state.license));
    } else {
      showLicenseError(state.license.message);
    }
  } catch (e) {
    showLicenseError(e.message);
  } finally {
    for (const b of buttons) b.disabled = false;
  }
}

// ---------------------------------------------------------------- component packages (导入模型包)

let importTimer = null;

function renderComponents(data) {
  const list = $("component-list");
  list.replaceChildren();
  for (const pkg of data.packages || []) {
    const row = document.createElement("div");
    row.className = "component-row";
    const name = document.createElement("div");
    name.textContent = engineLabel({ name: pkg.package, label: pkg.name });
    const hint = document.createElement("small");
    hint.textContent = t(`components.hint.${pkg.package}`);
    name.append(hint);
    const status = document.createElement("span");
    const ready = pkg.installed && !pkg.unavailable;
    status.className = "component-state" + (ready ? " ok" : "");
    status.textContent = !pkg.installed ? t("components.missing")
      : pkg.version ? t("components.installedVersion", { version: pkg.version }) : t("components.installed");
    if (pkg.unavailable) status.title = pkg.unavailable;
    row.append(name, status);
    list.append(row);
  }
  renderImport(data.import || { state: "idle" });
}

function renderImport(task) {
  const running = task.state === "running";
  $("component-progress").hidden = !running;
  $("component-import").disabled = running;
  $("component-cancel").hidden = !running;
  if (running) {
    $("component-stage").textContent = t("components.progress", { stage: task.stage || "", pct: Math.round((task.progress || 0) * 100) });
    $("component-fill").style.width = `${Math.round((task.progress || 0) * 100)}%`;
  }
}

async function loadComponents() {
  try { renderComponents(await (await api("/api/components")).json()); } catch (e) { /* the service status shows offline */ }
}

async function pollImport() {
  clearTimeout(importTimer);
  let task;
  try { task = await (await api("/api/components/import")).json(); } catch (e) { importTimer = setTimeout(pollImport, 2000); return; }
  renderImport(task);
  if (task.state === "running") { importTimer = setTimeout(pollImport, 700); return; }
  if (task.state === "done") {
    const names = (task.installed || []).map((p) => p.name).join(", ");
    toast(t("components.done", { names }));
    for (const w of task.warnings || []) toast(w, true);
  } else if (task.state === "error") {
    toast(task.error, true);
  }
  loadComponents();
  loadStatus();   // engines may have become available
}

async function importComponents() {
  const button = $("component-import");
  button.disabled = true;
  try {
    const picked = await (await api("/api/components/pick", { method: "POST" })).json();
    if (!picked.path) { button.disabled = false; return; }
    renderImport(await (await api("/api/components/import", { json: { path: picked.path } })).json());
    pollImport();
  } catch (e) {
    button.disabled = false;
    toast(e.message, true);
  }
}

function engineKind() { return currentMedia() === "video" ? "video" : "image"; }

// Scanned PDFs default to the paper-aware engine (keeps text under the watermark).
function scannedDocument() { return currentMedia() === "pdf" && !!state.session?.info?.scanned; }

function engineLabel(engine) {
  const modeKey = `engine.short.${engine.name.replace(/^modal_/, "")}`;
  return MESSAGES.en[modeKey] ? t(modeKey) : engine.label;
}

// Product guidance is shared by local and hosted implementations of each mode.
function engineDescription(engine) {
  const key = `engine.description.${engine.name.replace(/^modal_/, "")}`;
  return MESSAGES.en[key] ? t(key) : engine.description;
}

function renderEngines() {
  const box = $("engine-switch");
  const kind = engineKind();
  const engines = (state.status?.engines || []).filter((e) => (e.media || ["video"]).includes(kind));
  const storeKey = kind === "video" ? "wmc-engine" : (scannedDocument() ? "wmc-engine-scan" : "wmc-engine-image");
  const saved = load(storeKey, null);
  const fallback = kind === "video" ? state.status?.default_engine
    : (scannedDocument() ? state.status?.default_document_engine : state.status?.default_image_engine);
  const usable = engines.filter((e) => !e.unavailable).map((e) => e.name);
  state.engine = usable.includes(saved) ? saved : (usable.includes(fallback) ? fallback : usable[0]);
  box.innerHTML = "";
  for (const e of engines) {
    const label = document.createElement("label");
    label.title = e.unavailable ? t("engine.unavailable", { reason: e.unavailable }) : engineDescription(e);
    label.innerHTML = `<input type="radio" name="engine" value="${e.name}"><span></span>`;
    label.querySelector("span").textContent = engineLabel(e);
    const input = label.querySelector("input");
    input.checked = e.name === state.engine;
    input.disabled = !!e.unavailable;
    input.addEventListener("change", () => { state.engine = e.name; store(storeKey, e.name); renderEngineNote(); invalidatePreview(); });
    box.appendChild(label);
  }
  renderEngineNote();
}

function renderEngineNote() {
  const media = currentMedia();
  const e = (state.status?.engines || []).find((x) => x.name === state.engine);
  const missing = t("engine.missing");
  const label = e ? engineLabel(e) : "";
  const engineName = e ? ` ${label} ` : t("engine.fallback");
  let note = e ? t("engine.note", { label, description: engineDescription(e) }) : missing;
  let run = e ? t("engine.run.video", { label }) : missing;
  if (media === "image") {
    run = e ? t("engine.run.image", { label }) : missing;
  } else if (media === "pdf") {
    note = t("engine.note.pdf", { engine: engineName });
    run = t("engine.run.pdf");
  } else if (media === "docx") {
    const word = state.status?.documents?.word_preview;
    note = t("engine.note.docx", { engine: engineName, word: word ? t("engine.note.docxWord", { reason: word }) : "" });
    run = t("engine.run.docx");
  }
  $("engine-note").textContent = note;
  $("run-note").textContent = run;
}

// ---------------------------------------------------------------- choose & upload

function setFile(file) {
  const media = file ? mediaOfName(file.name) : null;
  if (file && !media) { toast(t("file.unsupported"), true); file = null; }
  state.file = file;
  state.fileMedia = media;
  const zone = $("drop-zone");
  zone.classList.toggle("has-file", !!file);
  $("drop-title").textContent = file ? file.name : t("drop.title");
  $("drop-hint").textContent = t(file ? "drop.again" : "drop.hint");
  const hint = t(["image", "pdf", "docx"].includes(media) ? `file.hint.${media}` : "file.hint.ready");
  $("file-summary").textContent = file ? t("file.summary", { media: mediaLabel(media), size: formatBytes(file.size), hint }) : t("file.none");
  $("clear-file").hidden = !file;
  $("upload-button").disabled = !file;
  $("detect-label").hidden = !!media && !["video", "image"].includes(media);
  $("upload-button").querySelector("span").textContent = uploadLabel();
  if (state.status) renderEngines();
}

function uploadLabel() {
  return t(["pdf", "docx"].includes(state.fileMedia) ? "upload.document" : "upload.locate");
}

function uploadWithProgress(file, onProgress) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/sessions");
    xhr.setRequestHeader("X-UI-Lang", I18N.get());
    xhr.upload.onprogress = (ev) => { if (ev.lengthComputable) onProgress(ev.loaded / ev.total); };
    xhr.onload = () => {
      let body = {};
      try { body = JSON.parse(xhr.responseText); } catch (e) { /* ignore */ }
      if (xhr.status >= 200 && xhr.status < 300) resolve(body);
      else reject(new Error(body.detail || t("upload.failed", { status: xhr.status })));
    };
    xhr.onerror = () => reject(new Error(t("upload.interrupted")));
    const form = new FormData();
    form.append("file", file);
    xhr.send(form);
  });
}

async function startSession() {
  if (!state.file) return;
  const button = $("upload-button");
  const label = button.querySelector("span");
  button.disabled = true;
  try {
    const session = await uploadWithProgress(state.file, (p) => { label.textContent = t("upload.progress", { pct: Math.round(p * 100) }); });
    openEditor(session);
    const media = session.media || "video";
    if (media === "pdf" || media === "docx" || $("detect-mode").value !== "manual") await runDetection();
    else renderObjects();
  } catch (e) {
    toast(e.message, true);
  } finally {
    label.textContent = uploadLabel();
    button.disabled = !state.file;
  }
}

function openEditor(session) {
  session.media = session.media || "video";
  state.session = session;
  state.objects = [];
  state.selected = new Set();
  state.frame = 0;
  state.showAllCandidates = false;
  invalidatePreview();
  const media = session.media;
  $("video-title").textContent = session.original_name;
  $("tool-switch").hidden = media === "docx";
  $("view-mask").hidden = media === "docx";
  renderEditorLabels();
  updateFrameControls();
  renderEngines();
  $("composer").hidden = true;
  $("editor").hidden = false;
  setView(media === "docx" ? "original" : "mask");
  if (hasStage()) refreshStage();
}

function renderEditorLabels() {
  const media = state.session.media;
  $("media-kind").textContent = t("media.current", { media: mediaLabel(media) });
  $("view-original-text").textContent = t(isPaged() ? "view.original.doc" : (media === "image" ? "view.original.image" : "view.original.video"));
  $("preview-button").textContent = t(isPaged() ? "preview.page" : (media === "image" ? "preview.image" : "preview.frame"));
}

// Word pages exist only once Word has rendered the document (during analysis).
function hasStage() {
  const info = state.session?.info || {};
  return state.session && (state.session.media !== "docx" || (info.preview !== false && info.frame_count > 0));
}

function updateFrameControls() {
  const session = state.session;
  const info = session.info;
  const media = session.media;
  let meta = t("meta.video", { w: info.width, h: info.height, frames: info.frame_count, fps: (info.fps || 0).toFixed(2) });
  if (media === "image") meta = `${info.width}×${info.height}`;
  if (media === "pdf") meta = t("meta.pdf", { n: info.frame_count }) + (info.scanned ? t("meta.scanned") : "");
  if (media === "docx") meta = info.frame_count ? t("meta.docx", { n: info.frame_count }) : t(info.preview === false ? "meta.nopreview" : "meta.layout");
  $("video-meta").textContent = meta;
  const slider = $("frame-slider");
  slider.max = Math.max(0, (info.frame_count || 1) - 1);
  slider.value = state.frame;
  $("frame-row").hidden = media === "image" || (info.frame_count || 0) <= 1;
  $("stage").hidden = !hasStage();
  $("view-switch").hidden = !hasStage();
  $("preview-button").hidden = !hasStage();
  $("frame-label").textContent = frameLabel(state.frame);
}

function frameLabel(index) {
  if (isPaged()) return t("frame.page", { n: +index + 1, total: state.session?.info.frame_count || 1 });
  return t("frame.label", { n: index });
}

function closeEditor() {
  state.session = null;
  $("editor").hidden = true;
  $("composer").hidden = false;
  setFile(null);
  $("file-input").value = "";
}

async function runDetection() {
  const media = state.session.media;
  setBusy(["image", "pdf", "docx"].includes(media) ? `busy.detect.${media}` : "busy.detect.video");
  $("stage").hidden = false;
  try {
    const cloud = $("detect-mode").value === "cloud" && state.status?.modal_gpu;
    const data = await (await api(`/api/sessions/${state.session.session_id}/detect?cloud=${!!cloud}`, { method: "POST" })).json();
    state.objects = data.objects;
    if (data.info) { state.session.info = data.info; updateFrameControls(); renderEngines(); }
    if (media !== "video") {
      for (const o of state.objects) if (o.preselect) state.selected.add(o.id);
      if (data.note) toast(data.note, true);
      else if (!state.objects.length) {
        toast(t({ image: "toast.noneImage", pdf: "toast.nonePdf", docx: "toast.noneDocx" }[media]));
      } else if (!state.selected.size) {
        toast(t("toast.unconfirmed"));
      }
      return;
    }
    // AI findings say themselves whether they are confirmed.
    if (state.objects.some((o) => o.preselect != null)) {
      for (const o of state.objects) if (o.preselect) state.selected.add(o.id);
      if (!state.selected.size) toast(t("toast.unconfirmed"));
      return;
    }
    // Preselect only confident, watermark-sized candidates: refined by SAM, under ~2.5% of the frame.
    const info = state.session.info;
    const frameArea = info.width * info.height;
    const top = state.objects.length ? state.objects[0].score || 0 : 0;
    state.objects.slice(0, 3).forEach((o) => {
      const boxArea = o.bbox[2] * o.bbox[3];
      if (o.refined && boxArea <= 0.025 * frameArea && (o.score || 0) >= top * 0.75) state.selected.add(o.id);
    });
    if (!data.sam_used && state.status?.sam?.unavailable) toast(t("toast.samOff", { reason: state.status.sam.unavailable }));
  } catch (e) {
    toast(e.message, true);
  } finally {
    setBusy(null);
    renderObjects();
    updateFrameControls();
    if (hasStage()) refreshStage();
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
  // The stage shrinks to the picture, so size the request by the space it may fill.
  return Math.min(1600, Math.round(($("stage").parentElement.clientWidth || 900) * (window.devicePixelRatio || 1)));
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
  loader.onerror = () => { if (ticket === stageRequest) toast(t("toast.frameFailed"), true); };
  loader.src = src;
  $("frame-label").textContent = frameLabel(state.frame);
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
  const size = frameSize();
  return [p.x * size.width / p.w, p.y * size.height / p.h];
}

async function addObject(payload) {
  setBusy("busy.segment");
  try {
    const obj = await (await api(`/api/sessions/${state.session.session_id}/objects`, {
      json: { frame_index: state.frame, track: state.session.media === "pdf", ...payload },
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
  if (!state.session || !$("stage-busy").hidden || state.session.media === "docx") return;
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
  const media = state.session?.media || "video";
  const samOff = state.status?.sam?.unavailable;
  const kind = ["image", "pdf", "docx"].includes(media) ? media : "video";
  $("objects-empty-title").textContent = t(`empty.${kind}.title`);
  $("objects-empty-text").textContent = t(`empty.${kind}.text`);
  $("objects-hint").textContent = t(`objects.hint.${kind}`);
  // Long candidate lists bury the useful ones: show the top few unless asked for more.
  const autos = state.objects.filter((o) => o.kind === "auto");
  const hiddenAutos = state.showAllCandidates ? [] : autos.slice(4).filter((o) => !state.selected.has(o.id));
  for (const obj of state.objects) {
    if (hiddenAutos.includes(obj)) continue;
    const item = document.createElement("div");
    const struct = obj.kind === "struct";
    item.className = "object-item" + (struct ? " struct" : "") + (state.selected.has(obj.id) ? " selected" : "");
    let description;
    if (struct) {
      description = t("object.struct", { detail: obj.detail || "" });
    } else if (obj.kind === "media") {
      description = obj.detail || "";
    } else {
      const [x, y, w, h] = obj.bbox;
      const kind = obj.kind === "auto" ? (obj.detail || t(obj.refined ? "object.autoRefined" : "object.auto")) : t("object.manual");
      const page = media === "pdf" ? t("object.onPage", { n: (obj.page || 0) + 1 }) : "";
      description = t("object.position", { kind, page, x, y, w, h });
    }
    item.innerHTML = `
      <input type="checkbox">
      <div class="object-main"><b></b><small></small></div>
      <div class="object-actions"></div>`;
    item.querySelector("b").textContent = obj.label;
    item.querySelector("small").textContent = description;
    const check = item.querySelector("input");
    check.setAttribute("aria-label", t("object.remove", { label: obj.label }));
    check.checked = state.selected.has(obj.id);
    check.addEventListener("change", () => {
      if (check.checked) state.selected.add(obj.id); else state.selected.delete(obj.id);
      item.classList.toggle("selected", check.checked);
      updateActions();
      invalidatePreview();
      refreshStage();
    });
    const actions = item.querySelector(".object-actions");
    const toggleText = media === "pdf" && !struct ? [t("object.everyPage"), t("object.everyPageTip")]
      : (media === "video" && obj.prompt && !samOff ? [t("object.follow"), t("object.followTip")] : null);
    if (toggleText) {
      const label = document.createElement("label");
      label.className = "track-toggle";
      label.title = toggleText[1];
      label.innerHTML = `<input type="checkbox"> ${toggleText[0]}`;
      const tog = label.querySelector("input");
      tog.checked = !!obj.track;
      tog.addEventListener("change", async () => {
        try {
          const updated = await (await api(`/api/sessions/${state.session.session_id}/objects/${obj.id}`, { method: "PATCH", json: { track: tog.checked } })).json();
          Object.assign(obj, updated);
          invalidatePreview();
          refreshStage();
        } catch (e) { tog.checked = !tog.checked; toast(e.message, true); }
      });
      actions.appendChild(label);
    }
    const del = document.createElement("button");
    del.className = "icon-button";
    del.type = "button";
    del.textContent = "×";
    del.setAttribute("aria-label", t("object.delete", { label: obj.label }));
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
    const more = makeButton(t("objects.more", { n: hiddenAutos.length }), "text-button more-button", () => { state.showAllCandidates = true; renderObjects(); });
    list.appendChild(more);
  }
  updateActions();
}

function updateActions() {
  const blocked = state.selected.size === 0 || (needsEngine() && !state.engine);
  $("run-button").disabled = blocked;
  $("preview-button").disabled = blocked;
}

// Document objects are deleted from the file; only pixel selections need an inpainting engine.
function needsEngine() {
  return state.objects.some((o) => state.selected.has(o.id) && o.kind !== "struct");
}

// ---------------------------------------------------------------- preview & run

async function runPreview() {
  if (!state.selected.size) return;
  const key = JSON.stringify([state.frame, [...state.selected].sort(), state.engine, requestSettings()]);
  if (state.previewUrl && key === state.previewKey) { setView("preview"); refreshStage(); return; }
  setBusy(state.session.media === "docx" ? "busy.previewDocx"
    : (needsEngine() && state.engine === "minimax" ? "busy.previewMinimax" : "busy.preview"));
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
    if (e.license) openLicense(e.message); else toast(e.message, true);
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
    toast(t("toast.queued"));
    await refreshJobs();
    document.querySelector(".queue-section").scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (e) {
    if (e.license) openLicense(e.message); else toast(e.message, true);
  } finally {
    button.disabled = state.selected.size === 0 || (needsEngine() && !state.engine);
  }
}

// ---------------------------------------------------------------- jobs

function jobStatusText(job) {
  if (job.state === "running") return t("job.running", { stage: job.stage, pct: Math.round(job.progress * 100) });
  if (job.state === "queued") return job.queue_position ? t("trial.position", { n: job.queue_position }) : t("job.queued");
  if (job.state === "done") return t("job.done", { name: job.output_name });
  if (job.state === "failed") return t("job.failed", { message: job.message });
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
    const signature = `${job.state}|${job.output_name}|${I18N.get()}`;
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
        actions.appendChild(makeButton(t("job.cancel"), "text-button", () => api(`/api/jobs/${job.id}/cancel`, { method: "POST" }).then(refreshJobs).catch((e) => toast(e.message, true))));
      }
      if (job.state === "done") {
        const ext = (job.output_name.match(/\.[^.]+$/) || [""])[0].toLowerCase();
        if (ext === ".mp4") actions.appendChild(makeButton(t("job.play"), "quiet-button", () => togglePlayer(item, job)));
        if (IMAGE_EXT.has(ext)) actions.appendChild(makeButton(t("job.view"), "quiet-button", () => toggleImage(item, job)));
        if (ext === ".pdf") {
          const open = document.createElement("a");
          open.className = "quiet-button";
          open.href = `/api/jobs/${job.id}/download?inline=true`;
          open.target = "_blank";
          open.rel = "noopener";
          open.textContent = t("job.open");
          actions.appendChild(open);
        }
        const a = document.createElement("a");
        a.className = "text-button";
        a.href = `/api/jobs/${job.id}/download`;
        a.textContent = t("job.download");
        actions.appendChild(a);
        if (!state.status?.public_trial) actions.appendChild(makeButton(t("job.reveal"), "text-button", () => api(`/api/jobs/${job.id}/reveal`, { method: "POST" }).catch((e) => toast(e.message, true))));
      }
    }
  }
  for (const [id, el] of existing) if (!keep.has(id)) el.remove();
  // Newest first, like the API. Only move items when the order is off (moving a playing video resets it).
  const order = state.jobs.map((j) => j.id);
  if ([...list.children].map((el) => el.dataset.id).join() !== order.join()) {
    const byId = new Map([...list.children].map((el) => [el.dataset.id, el]));
    for (const id of order) list.appendChild(byId.get(id));
  }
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

function toggleImage(item, job) {
  const current = item.querySelector(".result-image");
  if (current) { current.remove(); return; }
  const img = document.createElement("img");
  img.className = "result-image";
  img.alt = job.output_name;
  img.src = `/api/jobs/${job.id}/download?inline=true`;
  item.appendChild(img);
}

let jobTimer;
async function refreshJobs() {
  const quota = $("trial-quota");
  try {
    const trial = await (await api("/api/trial-quota")).json();
    quota.hidden = !trial.enabled;
    if (trial.enabled) quota.textContent = t("trial.remaining", { n: trial.remaining });
  } catch {
    quota.hidden = true;
  }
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
  $("license-status").addEventListener("click", () => openLicense());
  $("license-close").addEventListener("click", () => $("license-dialog").close());
  $("license-form").addEventListener("submit", (ev) => {
    ev.preventDefault();
    const code = $("license-code").value.trim();
    if (!code) { showLicenseError(t("license.empty")); $("license-code").focus(); return; }
    licenseAction("/api/license/activate", { code });
  });
  $("license-refresh").addEventListener("click", () => licenseAction("/api/license/refresh"));
  for (const id of ["set-dilate", "set-feather", "set-crf", "set-steps", "set-opencv", "set-theme"]) $(id).addEventListener("change", saveSettings);
  $("component-import").addEventListener("click", importComponents);
  $("component-cancel").addEventListener("click", () => api("/api/components/import/cancel", { method: "POST" }).catch((e) => toast(e.message, true)));
  $("settings-reset").addEventListener("click", () => { store("wmc-settings", DEFAULTS); try { localStorage.removeItem("wmc-theme"); } catch (e) { /* ignore */ } loadSettings(); saveSettings(); toast(t("toast.reset")); });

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
    $("frame-label").textContent = frameLabel(slider.value);
    clearTimeout(sliderTimer);
    sliderTimer = setTimeout(() => setFrame(+slider.value), 150);
  });
  const step = () => (isPaged() ? 1 : Math.max(1, Math.round(state.session?.info.fps || 25)));
  $("frame-prev").addEventListener("click", () => setFrame(state.frame - step()));
  $("frame-next").addEventListener("click", () => setFrame(state.frame + step()));

  $("preview-button").addEventListener("click", runPreview);
  $("run-button").addEventListener("click", runJob);
  $("clear-jobs").addEventListener("click", () => api("/api/jobs", { method: "DELETE" }).then(refreshJobs).catch((e) => toast(e.message, true)));

  let resizeTimer;
  window.addEventListener("resize", () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(drawOverlay, 100); });
}

// Everything on screen re-renders in the new language; the page and its state stay.
function relocalize() {
  setFile(state.file);
  if (state.session) {
    renderEditorLabels();
    updateFrameControls();
    renderObjects();
  }
  if (state.busy) $("stage-busy-text").textContent = t(state.busy);
  loadStatus();   // engine names come from the service in the chosen language
  refreshJobs();
  if (state.license?.edition === "commercial") loadLicense();   // its message is in the service's language
  loadComponents();
}

$("lang-slot").replaceWith(I18N.select());
I18N.apply();
I18N.onChange(relocalize);
setFile(null);
loadSettings();
applyTheme(state.settings.theme);
wire();
loadStatus();
refreshJobs();
loadLicense();
loadComponents().then(() => { if (!$("component-cancel").hidden) pollImport(); });
