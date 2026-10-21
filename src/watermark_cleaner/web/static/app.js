"use strict";

const $ = (id) => document.getElementById(id);
const DEFAULTS = { dilate: 3, feather: 3, crf: 16, minimax_steps: 6, opencv_method: "telea", theme: "system" };
const ENGINE_SHORT = { propainter: "标准", minimax: "高质量", lama: "AI 修复", document: "文档净化", opencv: "快速" };
const MEDIA_EXT = {
  video: [".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".flv", ".ts"],
  image: [".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"],
  pdf: [".pdf"],
  docx: [".docx", ".doc", ".wps", ".rtf"],
};
const MEDIA_LABEL = { video: "视频", image: "图片", pdf: "PDF", docx: "Word 文档" };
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

function engineKind() { return currentMedia() === "video" ? "video" : "image"; }

// Scanned PDFs default to the paper-aware engine (keeps text under the watermark).
function scannedDocument() { return currentMedia() === "pdf" && !!state.session?.info?.scanned; }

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
    label.title = e.unavailable ? `不可用：${e.unavailable}` : e.description;
    label.innerHTML = `<input type="radio" name="engine" value="${e.name}"><span>${ENGINE_SHORT[e.name] || e.label}</span>`;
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
  const missing = "没有可用的去除引擎，请先运行 scripts/setup_models.py。";
  let note = e ? `${e.label}：${e.description}` : missing;
  let run = e ? `使用 ${e.label}。成品保存在 output 文件夹，原音轨保留。` : missing;
  if (media === "image") {
    run = e ? `使用 ${e.label}。成品保存在 output 文件夹，格式与原图相同。` : missing;
  } else if (media === "pdf") {
    note = `PDF 里单独存放的水印（文字、图片、水印图层、水印批注）会直接从文件中删除，正文保持原样、仍可选中；印在扫描页或插图上的水印会自动识别，用${e ? ` ${e.label} ` : "修复模型"}按原分辨率修补。`;
    run = "成品是新的 PDF，保存在 output 文件夹。扫描页和插图就地修补，文字层保留。";
  } else if (media === "docx") {
    const word = state.status?.documents?.word_preview;
    note = `Word 水印（页眉里的文字水印、图片水印）会从文档中直接删除，正文、页眉文字不受影响；插图里印着的水印会自动识别，用${e ? ` ${e.label} ` : "修复模型"}修补后放回文档。支持 .docx；.doc 需要本机装有 Word。${word ? `页面预览不可用：${word}。` : ""}`;
    run = "成品是新的 .docx，保存在 output 文件夹，其他内容保持原样。";
  }
  $("engine-note").textContent = note;
  $("run-note").textContent = run;
}

// ---------------------------------------------------------------- choose & upload

function setFile(file) {
  const media = file ? mediaOfName(file.name) : null;
  if (file && !media) { toast("不支持这种文件。请选择视频、图片、PDF 或 Word 文档。", true); file = null; }
  state.file = file;
  state.fileMedia = media;
  const zone = $("drop-zone");
  zone.classList.toggle("has-file", !!file);
  $("drop-title").textContent = file ? file.name : "把视频、图片、PDF 或 Word 拖到这里，或点击选择";
  $("drop-hint").textContent = file ? "点击可重新选择" : "文件只在这台电脑上处理";
  const hint = { image: "上传后自动识别水印，也可以自己框选", pdf: "上传后自动找出水印", docx: "上传后自动找出 Word 水印" }[media] || "准备就绪";
  $("file-summary").textContent = file ? `${MEDIA_LABEL[media]} · ${formatBytes(file.size)} · ${hint}` : "还没有选择文件";
  $("clear-file").hidden = !file;
  $("upload-button").disabled = !file;
  $("detect-label").hidden = !!media && !["video", "image"].includes(media);
  $("upload-button").querySelector("span").textContent = uploadLabel();
  if (state.status) renderEngines();
}

function uploadLabel() {
  return { pdf: "上传并分析文档", docx: "上传并分析文档" }[state.fileMedia] || "上传并定位水印";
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
    const session = await uploadWithProgress(state.file, (p) => { label.textContent = `上传中 ${Math.round(p * 100)}%`; });
    openEditor(session);
    const media = session.media || "video";
    if (media === "pdf" || media === "docx" || $("detect-mode").value === "auto") await runDetection();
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
  $("media-kind").textContent = `当前${MEDIA_LABEL[media]}`;
  $("tool-switch").hidden = media === "docx";
  $("view-mask").hidden = media === "docx";
  $("view-original-text").textContent = isPaged() ? "原文档" : (media === "image" ? "原图" : "原画面");
  $("preview-button").textContent = isPaged() ? "预览这一页" : (media === "image" ? "预览效果" : "预览这一帧");
  updateFrameControls();
  renderEngines();
  $("composer").hidden = true;
  $("editor").hidden = false;
  setView(media === "docx" ? "original" : "mask");
  if (hasStage()) refreshStage();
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
  let meta = `${info.width}×${info.height} · ${info.frame_count} 帧 · ${(info.fps || 0).toFixed(2)} fps`;
  if (media === "image") meta = `${info.width}×${info.height}`;
  if (media === "pdf") meta = `${info.frame_count} 页${info.scanned ? " · 扫描件" : ""}`;
  if (media === "docx") meta = info.frame_count ? `${info.frame_count} 页` : (info.preview === false ? "无页面预览" : "正在排版…");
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
  if (isPaged()) return `第 ${+index + 1} / ${state.session?.info.frame_count || 1} 页`;
  return `第 ${index} 帧`;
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
  setBusy({
    image: "正在自动识别水印…首次会加载识别模型，约需半分钟",
    pdf: "正在分析 PDF 里的水印…首次会加载识别模型，约需半分钟",
    docx: "正在分析 Word 文档，并用 Word 排版出页面预览…",
  }[media] || "正在自动检测水印…首次会加载 SAM 2.1 模型，约需半分钟");
  $("stage").hidden = false;
  try {
    const data = await (await api(`/api/sessions/${state.session.session_id}/detect`, { method: "POST" })).json();
    state.objects = data.objects;
    if (data.info) { state.session.info = data.info; updateFrameControls(); renderEngines(); }
    if (media !== "video") {
      for (const o of state.objects) if (o.preselect) state.selected.add(o.id);
      if (data.note) toast(data.note, true);
      else if (!state.objects.length) {
        toast({
          image: "没有识别到水印。可以在图片上拖框圈住它。",
          pdf: "没有找到水印。如果水印印在扫描页上，请在页面上框住它。",
          docx: "没有找到 Word 水印（页眉里的文字、图片水印，或插图里的水印）。",
        }[media]);
      } else if (!state.selected.size) {
        toast("找到的都是没确认的候选，没有默认勾选；看看“水印范围”再决定。");
      }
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
    if (!data.sam_used && state.status?.sam?.unavailable) toast(`轮廓精修未启用：${state.status.sam.unavailable}`);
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
  setBusy("正在用 SAM 2.1 找出水印轮廓…");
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
  const emptyText = {
    image: ["没有识别到水印。", "在上面的图片里拖一个框圈住水印，SAM 2.1 会自动找出它的轮廓；也可以点一下水印。"],
    pdf: ["没有找到水印。", "如果水印印在页面上没被识别出来，在页面上拖框圈住它。"],
    docx: ["没有找到 Word 水印。", "支持 Word / WPS 添加的文字水印、图片水印，页眉页脚里衬于文字下方的图形，以及插图里印着的水印。"],
  }[media] || ["还没有水印区域。", "在上面的画面里拖一个框圈住水印，SAM 2.1 会自动找出它的轮廓。"];
  $("objects-empty-title").textContent = emptyText[0];
  $("objects-empty-text").textContent = emptyText[1];
  $("objects-hint").textContent = {
    pdf: "勾选要删除的对象；扫描件上的水印在页面上拖框。",
    docx: "勾选要删除的水印对象。",
    image: "勾选要去除的水印；漏掉的在图片上拖框补上。",
  }[media] || "勾选要去除的区域；没找到就在画面上拖一个框。";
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
      description = `从文件中删除 · ${obj.detail || ""}`;
    } else if (obj.kind === "media") {
      description = obj.detail || "";
    } else {
      const [x, y, w, h] = obj.bbox;
      const kind = obj.kind === "auto" ? (obj.detail || (obj.refined ? "自动检测 · 已精修轮廓" : "自动检测")) : "手动选择";
      const page = media === "pdf" ? `画在第 ${(obj.page || 0) + 1} 页 · ` : "";
      description = `${kind} · ${page}位置 ${x},${y} · ${w}×${h}`;
    }
    item.innerHTML = `
      <input type="checkbox" aria-label="去除 ${obj.label}">
      <div class="object-main"><b></b><small></small></div>
      <div class="object-actions"></div>`;
    item.querySelector("b").textContent = obj.label;
    item.querySelector("small").textContent = description;
    const check = item.querySelector("input");
    check.checked = state.selected.has(obj.id);
    check.addEventListener("change", () => {
      if (check.checked) state.selected.add(obj.id); else state.selected.delete(obj.id);
      item.classList.toggle("selected", check.checked);
      updateActions();
      invalidatePreview();
      refreshStage();
    });
    const actions = item.querySelector(".object-actions");
    const toggleText = media === "pdf" && !struct ? ["每一页", "打开：每一页的同一位置都修补；关闭：只修补画框的这一页"]
      : (media === "video" && obj.prompt && !samOff ? ["随画面移动", "水印位置会变化时打开：逐帧跟踪，处理会慢一些"] : null);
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
  setBusy(state.session.media === "docx" ? "正在用 Word 排版去除后的页面…"
    : (needsEngine() && state.engine === "minimax" ? "正在生成预览…首次加载扩散模型约需一分钟" : "正在生成预览…"));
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
    button.disabled = state.selected.size === 0 || (needsEngine() && !state.engine);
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
        const ext = (job.output_name.match(/\.[^.]+$/) || [""])[0].toLowerCase();
        if (ext === ".mp4") actions.appendChild(makeButton("播放", "quiet-button", () => togglePlayer(item, job)));
        if (IMAGE_EXT.has(ext)) actions.appendChild(makeButton("查看", "quiet-button", () => toggleImage(item, job)));
        if (ext === ".pdf") {
          const open = document.createElement("a");
          open.className = "quiet-button";
          open.href = `/api/jobs/${job.id}/download?inline=true`;
          open.target = "_blank";
          open.rel = "noopener";
          open.textContent = "打开";
          actions.appendChild(open);
        }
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

loadSettings();
applyTheme(state.settings.theme);
wire();
loadStatus();
refreshJobs();
