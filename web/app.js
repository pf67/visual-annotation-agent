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
const sourcePreview = document.querySelector("#sourcePreview");
const referencePreview = document.querySelector("#referencePreview");
const previewHint = document.querySelector("#previewHint");
const resultSelect = document.querySelector("#resultSelect");
const resultSummary = document.querySelector("#resultSummary");
const resultViewer = document.querySelector("#resultViewer");
const progressList = document.querySelector("#progressList");
const progressSummary = document.querySelector("#progressSummary");

let activeJobId = null;
let pollTimer = null;
let modelProbeTimer = null;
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
  const lines = progress.stdoutLines || [];
  clearNode(progressList);
  progressSummary.textContent = `${validations.length} 条验证 · ${candidates.length} 条候选`;
  const rows = [];
  for (const row of validations.slice(-8).reverse()) {
    rows.push({
      label: row.image || "image",
      meta: `目标 ${row.objectCount} · 坏框 ${row.badCount}`,
      tone: row.badCount ? "warn" : "ok",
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
["imagePath", "imageDir", "referenceImagePaths", "referenceImageDir"].forEach((name) => {
  form.elements[name].addEventListener("input", debouncePreview);
});
form.elements.sourceUpload.addEventListener("change", updatePreviews);
form.elements.referenceUploads.addEventListener("change", updatePreviews);

setMode();
fetchHealth();
detectModels();
fetchJobs();
updatePreviews();
