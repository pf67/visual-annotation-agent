const form = document.querySelector("#jobForm");
const serverState = document.querySelector("#serverState");
const refreshBtn = document.querySelector("#refreshBtn");
const jobLabel = document.querySelector("#jobLabel");
const statusText = document.querySelector("#statusText");
const validationCount = document.querySelector("#validationCount");
const nonemptyCount = document.querySelector("#nonemptyCount");
const badCount = document.querySelector("#badCount");
const reviewDir = document.querySelector("#reviewDir");
const xmlDir = document.querySelector("#xmlDir");
const stdoutLog = document.querySelector("#stdoutLog");
const stderrLog = document.querySelector("#stderrLog");
const historyList = document.querySelector("#historyList");
const submitBtn = form.querySelector("button[type='submit']");
const endpointInput = document.querySelector("#endpointInput");
const modelInput = document.querySelector("#modelInput");
const modelOptions = document.querySelector("#modelOptions");
const modelStatus = document.querySelector("#modelStatus");
const detectModelsBtn = document.querySelector("#detectModelsBtn");
const sam3PresetBtn = document.querySelector("#sam3PresetBtn");
const sam3DetectBtn = document.querySelector("#sam3DetectBtn");
const sam3ConfigStatus = document.querySelector("#sam3ConfigStatus");
const sam3ConfigReport = document.querySelector("#sam3ConfigReport");
const sourceUploadBtn = document.querySelector("#sourceUploadBtn");
const referenceUploadBtn = document.querySelector("#referenceUploadBtn");
const sourcePreview = document.querySelector("#sourcePreview");
const referencePreview = document.querySelector("#referencePreview");
const previewHint = document.querySelector("#previewHint");
const sourceUploadMemory = document.querySelector("#sourceUploadMemory");
const referenceUploadMemory = document.querySelector("#referenceUploadMemory");
const resultSelect = document.querySelector("#resultSelect");
const resultSummary = document.querySelector("#resultSummary");
const resultViewer = document.querySelector("#resultViewer");
const progressList = document.querySelector("#progressList");
const progressSummary = document.querySelector("#progressSummary");

const MEMORY_KEYS = {
  sourceImagePath: "visualAnnotation.source.imagePath",
  sourceImageDir: "visualAnnotation.source.imageDir",
  sourceUploadNames: "visualAnnotation.source.uploadNames",
  referenceImagePaths: "visualAnnotation.reference.imagePaths",
  referenceImageDir: "visualAnnotation.reference.imageDir",
  referenceUploadNames: "visualAnnotation.reference.uploadNames",
};

const SAM31_PRESET = {
  sam3ModelPath: "G:\\AI\\llama-server\\models\\sam3.1-onnx-fp16",
  sam3TokenizerPath: "G:\\AI\\llama-server\\models\\sam3-nvfp4",
  sam3Backend: "auto",
  sam3Device: "auto",
  sam3RemoteUrl: "",
  sam3ScoreThreshold: "0.40",
  sam3MaskThreshold: "0.50",
  sam3MaxCandidates: "80",
  sam3CandidateScale: "1.03",
  sam3MaxBoxAreaFrac: "0.08",
};

let activeJobId = null;
let pollTimer = null;
let modelProbeTimer = null;
let sam3ProbeTimer = null;
let previewTimer = null;
let currentResultKey = "";
let sourceUploadUrl = "";
let referenceUploadUrls = [];
const jobs = new Map();

function setServerState(ok, text) {
  const dot = serverState.querySelector(".dot");
  dot.classList.toggle("ok", ok);
  serverState.querySelector("span:last-child").textContent = text;
}

function imageUrlForPath(path) {
  return `/api/image?path=${encodeURIComponent(path)}`;
}

function readMemory(key, fallback = "") {
  try {
    return window.localStorage.getItem(key) || fallback;
  } catch {
    return fallback;
  }
}

function writeMemory(key, value) {
  try {
    if (value) {
      window.localStorage.setItem(key, value);
    } else {
      window.localStorage.removeItem(key);
    }
  } catch {
    // Local storage can be disabled; uploads still work without persistence.
  }
}

function fileNames(files) {
  return Array.from(files || []).map((file) => file.name).filter(Boolean);
}

function setUploadMemoryText(node, names, emptyText) {
  if (!node) return;
  node.textContent = names.length ? `上次选择：${names.join("、")}` : emptyText;
}

function readNameMemory(key) {
  try {
    const parsed = JSON.parse(readMemory(key, "[]"));
    return Array.isArray(parsed) ? parsed.filter(Boolean).map(String) : [];
  } catch {
    return [];
  }
}

function rememberPathField(name, key) {
  const value = String(form.elements[name].value || "").trim();
  writeMemory(key, value);
}

function restorePathMemories() {
  const fields = [
    ["imagePath", MEMORY_KEYS.sourceImagePath],
    ["imageDir", MEMORY_KEYS.sourceImageDir],
    ["referenceImagePaths", MEMORY_KEYS.referenceImagePaths],
    ["referenceImageDir", MEMORY_KEYS.referenceImageDir],
  ];
  for (const [name, key] of fields) {
    const value = readMemory(key);
    if (value && !form.elements[name].value) {
      form.elements[name].value = value;
    }
  }
  setUploadMemoryText(sourceUploadMemory, readNameMemory(MEMORY_KEYS.sourceUploadNames), "未选择单图");
  setUploadMemoryText(referenceUploadMemory, readNameMemory(MEMORY_KEYS.referenceUploadNames), "未选择参考图");
}

function rememberUploadNames(input, key, node, emptyText) {
  const names = fileNames(input.files);
  writeMemory(key, JSON.stringify(names));
  setUploadMemoryText(node, names, emptyText);
}

async function chooseFilesWithSeparateMemory(options) {
  const button = options.kind === "source" ? sourceUploadBtn : referenceUploadBtn;
  const originalText = button.textContent;
  button.disabled = true;
  button.textContent = "选择中...";
  try {
    const data = await fetchJson(`/api/pick-image?kind=${encodeURIComponent(options.kind)}&multiple=${options.multiple ? "1" : "0"}`);
    const paths = data.paths || [];
    if (!paths.length) return;
    if (options.kind === "source") {
      form.elements.sourceUpload.value = "";
      form.elements.imagePath.value = paths[0];
      rememberPathField("imagePath", MEMORY_KEYS.sourceImagePath);
      setUploadMemoryText(sourceUploadMemory, [trimName(paths[0])], "未选择单图");
      writeMemory(MEMORY_KEYS.sourceUploadNames, JSON.stringify([trimName(paths[0])]));
    } else {
      form.elements.referenceUploads.value = "";
      form.elements.referenceImagePaths.value = paths.join("\n");
      rememberPathField("referenceImagePaths", MEMORY_KEYS.referenceImagePaths);
      const names = paths.map((path) => trimName(path));
      setUploadMemoryText(referenceUploadMemory, names, "未选择参考图");
      writeMemory(MEMORY_KEYS.referenceUploadNames, JSON.stringify(names));
    }
    updatePreviews();
  } catch (error) {
    const node = options.kind === "source" ? sourceUploadMemory : referenceUploadMemory;
    node.textContent = `选择失败：${error.message || error}`;
  } finally {
    button.disabled = false;
    button.textContent = originalText;
  }
}

function debouncePreview() {
  window.clearTimeout(previewTimer);
  previewTimer = window.setTimeout(updatePreviews, 450);
}

function setMode() {
  const mode = new FormData(form).get("sourceMode");
  document.querySelector(".source-single").classList.toggle("hidden", mode !== "single");
  document.querySelector(".source-folder").classList.toggle("hidden", mode !== "folder");
  debouncePreview();
}

function statusClass(status) {
  if (status === "running") return "status-running";
  if (status === "failed") return "status-failed";
  if (status === "complete") return "status-complete";
  return "";
}

function trimName(value) {
  if (!value) return "";
  const normalized = String(value).replaceAll("\\", "/");
  return normalized.split("/").filter(Boolean).pop() || value;
}

function clearNode(node) {
  while (node.firstChild) node.removeChild(node.firstChild);
}

function addEmpty(node, text) {
  const empty = document.createElement("div");
  empty.className = "empty-state";
  empty.textContent = text;
  node.appendChild(empty);
}

function renderPreviewGrid(node, items, emptyText) {
  clearNode(node);
  if (!items.length) {
    addEmpty(node, emptyText);
    return;
  }
  for (const item of items) {
    const figure = document.createElement("figure");
    figure.className = "preview-tile";
    const img = document.createElement("img");
    img.src = item.url;
    img.alt = item.name || "preview";
    img.addEventListener("error", () => figure.classList.add("is-broken"), { once: true });
    const caption = document.createElement("figcaption");
    caption.textContent = item.name || "图片";
    figure.append(img, caption);
    node.appendChild(figure);
  }
}

async function fetchImageList(dir, limit = 18) {
  if (!dir.trim()) return [];
  try {
    const data = await fetchJson(`/api/images?dir=${encodeURIComponent(dir.trim())}&limit=${limit}`);
    return (data.images || []).map((item) => ({ name: item.name, url: item.url, path: item.path }));
  } catch {
    return [];
  }
}

async function updatePreviews() {
  const data = new FormData(form);
  const mode = data.get("sourceMode");
  const sourceItems = [];
  const sourceFile = form.elements.sourceUpload.files[0];
  if (sourceUploadUrl) {
    URL.revokeObjectURL(sourceUploadUrl);
    sourceUploadUrl = "";
  }
  if (sourceFile) {
    sourceUploadUrl = URL.createObjectURL(sourceFile);
    sourceItems.push({ name: sourceFile.name, url: sourceUploadUrl });
  } else if (mode === "single") {
    const path = String(data.get("imagePath") || "").trim();
    if (path) sourceItems.push({ name: trimName(path), url: imageUrlForPath(path) });
  } else {
    sourceItems.push(...(await fetchImageList(String(data.get("imageDir") || ""), 12)));
  }
  renderPreviewGrid(sourcePreview, sourceItems, "暂无源图预览");

  for (const url of referenceUploadUrls) URL.revokeObjectURL(url);
  referenceUploadUrls = [];
  const referenceItems = [];
  for (const file of Array.from(form.elements.referenceUploads.files || [])) {
    const url = URL.createObjectURL(file);
    referenceUploadUrls.push(url);
    referenceItems.push({ name: file.name, url });
  }
  const pathLines = String(data.get("referenceImagePaths") || "")
    .split(/\r?\n|;/)
    .map((line) => line.trim())
    .filter(Boolean);
  for (const path of pathLines.slice(0, 12)) {
    referenceItems.push({ name: trimName(path), url: imageUrlForPath(path) });
  }
  referenceItems.push(...(await fetchImageList(String(data.get("referenceImageDir") || ""), 12)));
  renderPreviewGrid(referencePreview, referenceItems, "暂无参考图预览");
  previewHint.textContent = `${sourceItems.length} 张源图预览 · ${referenceItems.length} 张参考图`;
}

async function fetchJson(url, options) {
  const response = await fetch(url, options);
  const data = await response.json();
  if (!response.ok) {
    throw new Error(data.error || `${response.status} ${response.statusText}`);
  }
  return data;
}

async function fetchHealth() {
  try {
    await fetchJson("/api/health");
    setServerState(true, "已连接");
  } catch {
    setServerState(false, "未连接");
  }
}

function scheduleModelProbe() {
  window.clearTimeout(modelProbeTimer);
  modelStatus.textContent = "等待检测模型...";
  modelProbeTimer = window.setTimeout(detectModels, 700);
}

async function detectModels() {
  const endpoint = endpointInput.value.trim();
  if (!endpoint) {
    modelStatus.textContent = "请先填写多模态分析地址。";
    return;
  }
  detectModelsBtn.disabled = true;
  modelStatus.textContent = "正在检测模型列表...";
  try {
    const data = await fetchJson(`/api/models?endpoint=${encodeURIComponent(endpoint)}`);
    const models = data.models || [];
    clearNode(modelOptions);
    for (const model of models) {
      const option = document.createElement("option");
      option.value = model.id;
      option.label = model.name || model.model || model.id;
      modelOptions.appendChild(option);
    }
    if (models.length && !models.some((item) => item.id === modelInput.value)) {
      modelInput.value = models[0].id;
    }
    modelStatus.textContent = models.length
      ? `已检测到 ${models.length} 个可用模型。`
      : `接口可访问，但未返回模型列表：${data.url}`;
  } catch (error) {
    modelStatus.textContent = `检测失败：${error.message || error}`;
  } finally {
    detectModelsBtn.disabled = false;
  }
}

function formatBytes(value) {
  const size = Number(value || 0);
  if (!size) return "missing";
  if (size > 1024 * 1024 * 1024) return `${(size / 1024 / 1024 / 1024).toFixed(2)} GB`;
  if (size > 1024 * 1024) return `${(size / 1024 / 1024).toFixed(1)} MB`;
  if (size > 1024) return `${(size / 1024).toFixed(1)} KB`;
  return `${size} B`;
}

function countExisting(files) {
  return (files || []).filter((item) => item.exists).length;
}

function addSam3Check(label, ok, meta) {
  const item = document.createElement("div");
  item.className = `sam3-check ${ok ? "is-ok" : "is-bad"}`;
  const strong = document.createElement("strong");
  strong.textContent = label;
  const span = document.createElement("span");
  span.textContent = meta || "";
  item.append(strong, span);
  sam3ConfigReport.appendChild(item);
}

function renderSam3Config(data) {
  const status = data.status || "error";
  sam3ConfigStatus.textContent = data.summary || "SAM3.1 配置未检测";
  sam3ConfigStatus.className = `sam3-status is-${status}`;
  sam3ConfigReport.className = `sam3-report is-visible is-${status}`;
  clearNode(sam3ConfigReport);

  const summary = document.createElement("div");
  summary.className = "sam3-summary";
  const issues = Array.isArray(data.issues) && data.issues.length ? ` · ${data.issues.join("；")}` : "";
  summary.textContent = `${data.summary || "SAM3.1 配置检测完成"}${issues}`;
  sam3ConfigReport.appendChild(summary);

  const files = data.files || {};
  const required = files.required || [];
  const tokenizer = files.tokenizer || [];
  const optional = files.optional || [];
  const runtime = data.onnxRuntime || {};
  const providers = runtime.providers || [];
  addSam3Check("ONNX 必需文件", required.length > 0 && countExisting(required) === required.length, `${countExisting(required)}/${required.length}`);
  addSam3Check("Tokenizer", tokenizer.length > 0 && countExisting(tokenizer) === tokenizer.length, `${countExisting(tokenizer)}/${tokenizer.length}`);
  addSam3Check("CUDA Provider", !!runtime.hasCuda, providers.length ? providers.join(" / ") : runtime.error || "未检测到 provider");
  addSam3Check("可选 ONNX 图", optional.length > 0 && countExisting(optional) > 0, `${countExisting(optional)}/${optional.length}`);
  addSam3Check("当前后端", data.detectedBackend === "onnx", data.detectedBackend || data.requestedBackend || "auto");
  const largest = required.concat(optional).filter((item) => item.exists).sort((a, b) => Number(b.size || 0) - Number(a.size || 0))[0];
  addSam3Check("最大权重文件", !!largest, largest ? `${largest.name} · ${formatBytes(largest.size)}` : "未找到");
}

function applySam31Preset() {
  for (const [name, value] of Object.entries(SAM31_PRESET)) {
    if (form.elements[name]) form.elements[name].value = value;
  }
  if (form.elements.sam3Candidates) form.elements.sam3Candidates.checked = true;
  if (form.elements.targetDescription && !String(form.elements.targetDescription.value || "").trim()) {
    form.elements.targetDescription.value = "tank";
  }
  detectSam3Config();
}

function scheduleSam3Probe() {
  window.clearTimeout(sam3ProbeTimer);
  sam3ConfigStatus.textContent = "等待检测 SAM3.1 配置...";
  sam3ProbeTimer = window.setTimeout(detectSam3Config, 700);
}

async function detectSam3Config() {
  if (!sam3DetectBtn) return;
  const params = new URLSearchParams({
    modelPath: form.elements.sam3ModelPath?.value || "",
    tokenizerPath: form.elements.sam3TokenizerPath?.value || "",
    backend: form.elements.sam3Backend?.value || "auto",
    remoteUrl: form.elements.sam3RemoteUrl?.value || "",
  });
  sam3DetectBtn.disabled = true;
  sam3ConfigStatus.textContent = "正在检测 SAM3.1...";
  try {
    const data = await fetchJson(`/api/sam3-config?${params.toString()}`);
    renderSam3Config(data);
  } catch (error) {
    renderSam3Config({
      status: "error",
      summary: `SAM3.1 检测失败：${error.message || error}`,
      issues: [],
      files: {},
      onnxRuntime: {},
    });
  } finally {
    sam3DetectBtn.disabled = false;
  }
}

function renderJob(job) {
  activeJobId = job.id;
  jobs.set(job.id, job);
  jobLabel.textContent = job.id || "未启动任务";
  statusText.textContent = job.status || "idle";
  statusText.className = statusClass(job.status);
  validationCount.textContent = job.validationCount ?? 0;
  nonemptyCount.textContent = job.nonemptyCount ?? 0;
  badCount.textContent = job.badCount ?? 0;
  reviewDir.textContent = job.reviewDir || "-";
  xmlDir.textContent = job.xmlDir || "-";
  stdoutLog.textContent = job.stdoutTail || "";
  stderrLog.textContent = job.stderrTail || "";
  stdoutLog.scrollTop = stdoutLog.scrollHeight;
  stderrLog.scrollTop = stderrLog.scrollHeight;
  submitBtn.disabled = job.status === "running";
  renderProgress(job);
  renderResults(job);
  renderHistory();
}

function renderHistory() {
  const rows = Array.from(jobs.values()).sort((a, b) => String(b.id).localeCompare(String(a.id)));
  historyList.innerHTML = "";
  if (!rows.length) {
    const empty = document.createElement("p");
    empty.textContent = "暂无任务";
    historyList.appendChild(empty);
    return;
  }
  for (const job of rows) {
    const item = document.createElement("div");
    item.className = "history-item";
    const time = document.createElement("strong");
    time.textContent = job.startedAt || job.id;
    const state = document.createElement("span");
    state.textContent = `${job.status} · ${job.nonemptyCount || 0}/${job.validationCount || 0}`;
    state.className = statusClass(job.status);
    const action = document.createElement("button");
    action.type = "button";
    action.className = "ghost";
    action.textContent = "查看";
    action.addEventListener("click", () => {
      activeJobId = job.id;
      fetchJob(job.id);
    });
    item.append(time, state, action);
    historyList.appendChild(item);
  }
}

function renderProgress(job) {
  const progress = job.progress || {};
  const validations = progress.validationRows || [];
  const candidates = progress.candidateRows || [];
  const sam3Rows = progress.sam3Rows || [];
  const lines = progress.stdoutLines || [];
  clearNode(progressList);
  progressSummary.textContent = `${validations.length} 条验证 · ${candidates.length} 条复核候选 · ${sam3Rows.length} 条 SAM3`;
  const rows = [];
  for (const row of validations.slice(-8).reverse()) {
    rows.push({
      label: row.image || "image",
      meta: `目标 ${row.objectCount} · 坏框 ${row.badCount}`,
      tone: row.badCount ? "warn" : "ok",
    });
  }
  for (const row of sam3Rows.slice(-6).reverse()) {
    const errors = Array.isArray(row.errors) ? row.errors : [];
    const errorText = errors.map((item) => item.error || "").filter(Boolean).join(" | ");
    rows.push({
      label: `${row.image || "image"} SAM3`,
      meta: errorText || `${row.backend || row.requested_backend || "auto"} · raw ${row.raw_count || 0} · kept ${row.candidate_count || 0}`,
      tone: errorText ? "warn" : "ok",
    });
  }
  for (const row of candidates.slice(-8).reverse()) {
    rows.push({
      label: `${row.image || ""} ${row.cid || ""}`.trim(),
      meta: `${row.final_keep === "true" ? "保留" : "候选"} · conf ${row.vlm_confidence || "-"} · ${row.reason || ""}`,
      tone: row.final_keep === "true" ? "ok" : "",
    });
  }
  if (!rows.length && lines.length) {
    for (const line of lines.slice(-8).reverse()) {
      rows.push({ label: line, meta: "", tone: "" });
    }
  }
  if (!rows.length) {
    addEmpty(progressList, "暂无处理中记录");
    return;
  }
  for (const row of rows.slice(0, 16)) {
    const div = document.createElement("div");
    div.className = `progress-row ${row.tone ? `is-${row.tone}` : ""}`;
    const label = document.createElement("strong");
    label.textContent = row.label || "process";
    const meta = document.createElement("span");
    meta.textContent = row.meta || "";
    div.append(label, meta);
    progressList.appendChild(div);
  }
}

function resultKey(item) {
  return item.xmlPath || item.filename || "";
}

function renderResults(job) {
  const results = job.results || [];
  const previous = currentResultKey || resultSelect.value;
  clearNode(resultSelect);
  if (!results.length) {
    resultSelect.disabled = true;
    resultSummary.textContent = "任务完成后会在这里展示标注框位置，不展示 XML 原文。";
    clearNode(resultViewer);
    addEmpty(resultViewer, "暂无结果图");
    return;
  }
  resultSelect.disabled = false;
  for (const item of results) {
    const option = document.createElement("option");
    option.value = resultKey(item);
    option.textContent = `${item.filename || "image"} · ${item.objectCount || 0} 框`;
    resultSelect.appendChild(option);
  }
  const selected = results.find((item) => resultKey(item) === previous) || results[0];
  currentResultKey = resultKey(selected);
  resultSelect.value = currentResultKey;
  renderResultViewer(selected);
}

function renderResultViewer(item) {
  clearNode(resultViewer);
  const objectCount = item.objects?.length || 0;
  resultSummary.textContent = `${item.filename || "图片"} · ${objectCount} 个标注框 · ${item.width || "-"}x${item.height || "-"}`;
  if (!item.imageUrl) {
    addEmpty(resultViewer, "找不到源图，无法展示框位");
    return;
  }
  const stage = document.createElement("div");
  stage.className = "image-stage";
  const img = document.createElement("img");
  img.src = item.imageUrl;
  img.alt = item.filename || "result image";
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", `0 0 ${item.width || 1} ${item.height || 1}`);
  svg.setAttribute("preserveAspectRatio", "none");
  svg.classList.add("box-overlay");
  for (const obj of item.objects || []) {
    const width = Math.max(1, Number(obj.xmax) - Number(obj.xmin));
    const height = Math.max(1, Number(obj.ymax) - Number(obj.ymin));
    const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    rect.setAttribute("x", obj.xmin);
    rect.setAttribute("y", obj.ymin);
    rect.setAttribute("width", width);
    rect.setAttribute("height", height);
    rect.classList.add("result-box");
    const text = document.createElementNS("http://www.w3.org/2000/svg", "text");
    text.setAttribute("x", Number(obj.xmin) + 4);
    text.setAttribute("y", Math.max(14, Number(obj.ymin) - 5));
    text.textContent = obj.name || "object";
    text.classList.add("box-text");
    svg.append(rect, text);
  }
  stage.append(img, svg);
  resultViewer.appendChild(stage);
  if (!objectCount) {
    const note = document.createElement("p");
    note.className = "mini-note";
    note.textContent = "该图当前没有保留框。可在处理过程和候选图中复核原因。";
    resultViewer.appendChild(note);
  }
  const artifactItems = [
    item.afterApplyUrl ? { url: item.afterApplyUrl, name: "复核输出图" } : null,
    item.candidateSheetUrl ? { url: item.candidateSheetUrl, name: "候选过程图" } : null,
  ].filter(Boolean);
  if (artifactItems.length) {
    const strip = document.createElement("div");
    strip.className = "artifact-strip";
    for (const artifact of artifactItems) {
      const link = document.createElement("a");
      link.href = artifact.url;
      link.target = "_blank";
      link.rel = "noreferrer";
      const thumb = document.createElement("img");
      thumb.src = artifact.url;
      thumb.alt = artifact.name;
      const span = document.createElement("span");
      span.textContent = artifact.name;
      link.append(thumb, span);
      strip.appendChild(link);
    }
    resultViewer.appendChild(strip);
  }
}

async function fetchJob(jobId) {
  if (!jobId) return;
  try {
    const job = await fetchJson(`/api/jobs/${jobId}`);
    renderJob(job);
    if (job.status === "running") {
      startPolling();
    } else {
      stopPolling();
      submitBtn.disabled = false;
    }
  } catch (error) {
    stderrLog.textContent = String(error.message || error);
    stopPolling();
    submitBtn.disabled = false;
  }
}

function startPolling() {
  stopPolling();
  pollTimer = window.setInterval(() => fetchJob(activeJobId), 2200);
}

function stopPolling() {
  if (pollTimer) {
    window.clearInterval(pollTimer);
    pollTimer = null;
  }
}

async function submitJob(event) {
  event.preventDefault();
  submitBtn.disabled = true;
  statusText.textContent = "starting";
  stdoutLog.textContent = "";
  stderrLog.textContent = "";
  clearNode(progressList);
  addEmpty(progressList, "任务启动中");
  const data = new FormData(form);
  try {
    const job = await fetchJson("/api/jobs", {
      method: "POST",
      body: data,
    });
    renderJob(job);
    startPolling();
  } catch (error) {
    submitBtn.disabled = false;
    statusText.textContent = "failed";
    statusText.className = "status-failed";
    stderrLog.textContent = String(error.message || error);
  }
}

async function fetchJobs() {
  try {
    const list = await fetchJson("/api/jobs");
    for (const job of list) {
      jobs.set(job.id, job);
    }
    if (!activeJobId && list.length) {
      renderJob(list[0]);
      return;
    }
    renderHistory();
  } catch {
    renderHistory();
  }
}

form.addEventListener("submit", submitJob);
refreshBtn.addEventListener("click", () => fetchJob(activeJobId));
detectModelsBtn.addEventListener("click", detectModels);
endpointInput.addEventListener("input", scheduleModelProbe);
sam3PresetBtn.addEventListener("click", applySam31Preset);
sam3DetectBtn.addEventListener("click", detectSam3Config);
["sam3ModelPath", "sam3TokenizerPath", "sam3Backend", "sam3Device", "sam3RemoteUrl"].forEach((name) => {
  form.elements[name].addEventListener("input", scheduleSam3Probe);
  form.elements[name].addEventListener("change", scheduleSam3Probe);
});
resultSelect.addEventListener("change", () => {
  currentResultKey = resultSelect.value;
  const job = jobs.get(activeJobId);
  const item = (job?.results || []).find((entry) => resultKey(entry) === currentResultKey);
  if (item) renderResultViewer(item);
});
form.querySelectorAll(".mode-row label").forEach((label) => {
  label.addEventListener("click", () => {
    const input = label.querySelector("input[name='sourceMode']");
    if (!input) return;
    input.checked = true;
    input.dispatchEvent(new Event("change", { bubbles: true }));
  });
});
form.querySelectorAll("input[name='sourceMode']").forEach((input) => input.addEventListener("change", setMode));
[
  ["imagePath", MEMORY_KEYS.sourceImagePath],
  ["imageDir", MEMORY_KEYS.sourceImageDir],
  ["referenceImagePaths", MEMORY_KEYS.referenceImagePaths],
  ["referenceImageDir", MEMORY_KEYS.referenceImageDir],
].forEach(([name, key]) => {
  form.elements[name].addEventListener("input", () => {
    rememberPathField(name, key);
    debouncePreview();
  });
});
sourceUploadBtn.addEventListener("click", () => {
  chooseFilesWithSeparateMemory({
    kind: "source",
    multiple: false,
  });
});
referenceUploadBtn.addEventListener("click", () => {
  chooseFilesWithSeparateMemory({
    kind: "reference",
    multiple: true,
  });
});
form.elements.sourceUpload.addEventListener("change", () => {
  rememberUploadNames(form.elements.sourceUpload, MEMORY_KEYS.sourceUploadNames, sourceUploadMemory, "未选择单图");
  updatePreviews();
});
form.elements.referenceUploads.addEventListener("change", () => {
  rememberUploadNames(form.elements.referenceUploads, MEMORY_KEYS.referenceUploadNames, referenceUploadMemory, "未选择参考图");
  updatePreviews();
});

setMode();
restorePathMemories();
fetchHealth();
detectModels();
detectSam3Config();
fetchJobs();
updatePreviews();
