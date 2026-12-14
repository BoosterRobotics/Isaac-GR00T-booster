"use strict";

const state = { data: null, filtered: [], current: null, hoverPoint: null };
const $ = (id) => document.getElementById(id);
const elements = {
  modelMeta: $("modelMeta"), batchFilter: $("batchFilter"), outcomeFilter: $("outcomeFilter"),
  interventionFilter: $("interventionFilter"), sampleCount: $("sampleCount"), sampleList: $("sampleList"),
  coverageNote: $("coverageNote"),
  previous: $("previousEpisode"), next: $("nextEpisode"), episodeName: $("episodeName"),
  episodeBadges: $("episodeBadges"), taskText: $("taskText"), video: $("episodeVideo"),
  currentValue: $("currentValue"), currentTarget: $("currentTarget"), currentTime: $("currentTime"),
  summaryStrip: $("summaryStrip"), canvas: $("valueChart"), chartWrap: $("chartWrap"),
  tooltip: $("chartTooltip"), progressTrack: $("progressTrack"), interventionTrack: $("interventionTrack"),
  interventionDuration: $("interventionDuration")
};

function badge(text, className = "") { return `<span class="badge ${className}">${text}</span>`; }
function interventionLabel(value) { return value === null ? "介入不适用" : value ? "有介入" : "无介入"; }
function outcomeLabel(value) { return value === "success" ? "成功" : "失败"; }
function formatValue(value) { return Number.isFinite(value) ? value.toFixed(3) : "--"; }
function escapeHtml(value) { const span = document.createElement("span"); span.textContent = String(value); return span.innerHTML; }

function groupLabel(episode) {
  return `${episode.batch_id} · ${outcomeLabel(episode.outcome)} · ${interventionLabel(episode.has_intervention)}`;
}

function applyFilters() {
  const batch = elements.batchFilter.value;
  const outcome = elements.outcomeFilter.value;
  const intervention = elements.interventionFilter.value;
  state.filtered = state.data.episodes.filter((episode) => {
    const interventionMatch = intervention === "all" ||
      (intervention === "yes" && episode.has_intervention === true) ||
      (intervention === "no" && episode.has_intervention === false) ||
      (intervention === "na" && episode.has_intervention === null);
    return (batch === "all" || episode.batch_id === batch) &&
      (outcome === "all" || episode.outcome === outcome) && interventionMatch;
  });
  elements.sampleCount.textContent = String(state.filtered.length);
  renderSampleList();
  if (!state.filtered.some((item) => state.current && item.episode_index === state.current.episode_index)) {
    selectEpisode(state.filtered[0] || null);
  } else {
    updateNavigation();
  }
}

function renderSampleList() {
  if (!state.filtered.length) { elements.sampleList.innerHTML = `<div class="empty">当前筛选没有样本</div>`; return; }
  let html = ""; let previousGroup = "";
  for (const episode of state.filtered) {
    const group = groupLabel(episode);
    if (group !== previousGroup) { html += `<div class="sample-group">${escapeHtml(group)}</div>`; previousGroup = group; }
    const active = state.current && state.current.episode_index === episode.episode_index ? " active" : "";
    html += `<button class="sample-item${active}" data-episode="${episode.episode_index}" type="button">
      <span class="sample-row"><span class="sample-id">EP ${String(episode.episode_index).padStart(3, "0")}</span>
      <span>${badge(outcomeLabel(episode.outcome), episode.outcome)}</span></span>
      <span class="sample-row"><span class="sample-stats">${episode.duration_seconds.toFixed(1)}s · ${episode.value_points.length} value points</span>
      <span class="sample-stats">ΔV ${(episode.summary.value_end - episode.summary.value_start).toFixed(3)}</span></span></button>`;
  }
  elements.sampleList.innerHTML = html;
  elements.sampleList.querySelectorAll("[data-episode]").forEach((button) => {
    button.addEventListener("click", () => selectEpisode(state.data.episodes.find((item) => item.episode_index === Number(button.dataset.episode))));
  });
}

function selectEpisode(episode) {
  state.current = episode;
  state.hoverPoint = null;
  renderSampleList();
  if (!episode) {
    elements.episodeName.textContent = "无样本"; elements.video.removeAttribute("src"); drawChart(); return;
  }
  elements.episodeName.textContent = `Episode ${String(episode.episode_index).padStart(3, "0")}`;
  elements.episodeBadges.innerHTML = badge(episode.batch_id) + badge(outcomeLabel(episode.outcome), episode.outcome) +
    badge(interventionLabel(episode.has_intervention), episode.has_intervention ? "intervention" : "");
  elements.taskText.textContent = episode.task;
  elements.video.src = episode.video_url;
  elements.video.currentTime = 0;
  elements.summaryStrip.innerHTML = `<span>V 范围 <strong>${formatValue(episode.summary.value_min)} — ${formatValue(episode.summary.value_max)}</strong></span>
    <span>起点 <strong>${formatValue(episode.summary.value_start)}</strong></span><span>终点 <strong>${formatValue(episode.summary.value_end)}</strong></span>
    <span>终点目标 <strong>${formatValue(episode.summary.target_end)}</strong></span>`;
  renderTracks(); updateCurrentPoint(0); updateNavigation(); requestAnimationFrame(drawChart);
}

function updateNavigation() {
  const index = state.filtered.findIndex((item) => state.current && item.episode_index === state.current.episode_index);
  elements.previous.disabled = index <= 0; elements.next.disabled = index < 0 || index >= state.filtered.length - 1;
}

function nearestPoint(points, time) {
  if (!state.current) return null;
  return points.reduce((best, point) =>
    !best || Math.abs(point.time_seconds - time) < Math.abs(best.time_seconds - time) ? point : best, null);
}

function updateCurrentPoint(time) {
  if (!state.current) return;
  const valuePoint = nearestPoint(state.current.value_points, time);
  const targetPoint = nearestPoint(state.current.target_points, time);
  elements.currentValue.textContent = formatValue(valuePoint && valuePoint.value);
  elements.currentTarget.textContent = formatValue(targetPoint && targetPoint.target_return);
  elements.currentTime.textContent = `${time.toFixed(2)} s`;
  document.querySelectorAll(".event-cursor").forEach((cursor) => { cursor.style.left = `${Math.min(100, time / state.current.duration_seconds * 100)}%`; });
  drawChart();
}

function renderTracks() {
  const duration = state.current.duration_seconds;
  const segmentHtml = (segment, extraClass) => {
    const left = Math.max(0, segment.start_seconds / duration * 100);
    const width = Math.max(0, (segment.end_seconds - segment.start_seconds) / duration * 100);
    return `<span class="event-segment ${extraClass}" style="left:${left}%;width:${width}%" title="${segment.start_seconds.toFixed(2)}–${segment.end_seconds.toFixed(2)}s"></span>`;
  };
  elements.progressTrack.innerHTML = state.current.progress_segments.map((s) => segmentHtml(s, s.progress)).join("") + `<span class="event-cursor"></span>`;
  elements.interventionTrack.innerHTML = state.current.intervention_segments.map((s) => segmentHtml(s, "intervention")).join("") + `<span class="event-cursor"></span>`;
  const interventionSeconds = state.current.intervention_segments.reduce((sum, s) => sum + s.end_seconds - s.start_seconds, 0);
  elements.interventionDuration.textContent = state.current.has_intervention === null ? "不适用" : `${interventionSeconds.toFixed(2)} s`;
}

function chartGeometry() {
  const rect = elements.chartWrap.getBoundingClientRect(); const ratio = window.devicePixelRatio || 1;
  if (elements.canvas.width !== Math.round(rect.width * ratio) || elements.canvas.height !== Math.round(rect.height * ratio)) {
    elements.canvas.width = Math.round(rect.width * ratio); elements.canvas.height = Math.round(rect.height * ratio);
  }
  const width = rect.width, height = rect.height, pad = { left: 48, right: 16, top: 18, bottom: 30 };
  return { rect, ratio, width, height, pad, plotW: width - pad.left - pad.right, plotH: height - pad.top - pad.bottom };
}

function drawChart() {
  const g = chartGeometry(); const ctx = elements.canvas.getContext("2d");
  ctx.setTransform(g.ratio, 0, 0, g.ratio, 0, 0); ctx.clearRect(0, 0, g.width, g.height);
  if (!state.current) return;
  const points = state.current.value_points;
  const targets = state.current.target_points;
  const allValues = points.map((p) => p.value).concat(targets.map((p) => p.target_return)).filter(Number.isFinite);
  let minY = Math.min(...allValues, -1), maxY = Math.max(...allValues, 1);
  const margin = Math.max(0.1, (maxY - minY) * 0.08); minY -= margin; maxY += margin;
  const x = (time) => g.pad.left + time / state.current.duration_seconds * g.plotW;
  const y = (value) => g.pad.top + (maxY - value) / (maxY - minY) * g.plotH;
  ctx.font = "10px ui-monospace, monospace"; ctx.fillStyle = "#89939b"; ctx.strokeStyle = "#30363b"; ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i += 1) {
    const value = minY + (maxY - minY) * i / 4; const yy = y(value);
    ctx.beginPath(); ctx.moveTo(g.pad.left, yy); ctx.lineTo(g.width - g.pad.right, yy); ctx.stroke();
    ctx.textAlign = "right"; ctx.fillText(value.toFixed(2), g.pad.left - 7, yy + 3);
  }
  for (let i = 0; i <= 4; i += 1) {
    const time = state.current.duration_seconds * i / 4; const xx = x(time);
    ctx.textAlign = "center"; ctx.fillText(`${time.toFixed(0)}s`, xx, g.height - 9);
  }
  const line = (series, key, color, width) => {
    ctx.beginPath(); ctx.setLineDash([]); ctx.lineWidth = width; ctx.strokeStyle = color;
    series.forEach((point, index) => { const px = x(point.time_seconds), py = y(point[key]); index ? ctx.lineTo(px, py) : ctx.moveTo(px, py); }); ctx.stroke();
  };
  line(targets, "target_return", "#9da6ac", 1.4);
  line(points, "value", "#35bdd0", 2);
  ctx.fillStyle = "#b9c0c5";
  targets.forEach((point) => {
    if (!point.is_training_anchor) return;
    ctx.beginPath(); ctx.arc(x(point.time_seconds), y(point.target_return), 2.5, 0, Math.PI * 2); ctx.fill();
  });
  const playheadX = x(Math.min(state.current.duration_seconds, elements.video.currentTime || 0));
  ctx.strokeStyle = "rgba(255,255,255,.8)"; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(playheadX, g.pad.top); ctx.lineTo(playheadX, g.pad.top + g.plotH); ctx.stroke();
  if (state.hoverPoint) {
    ctx.fillStyle = "#f6f7f8"; ctx.beginPath(); ctx.arc(x(state.hoverPoint.time_seconds), y(state.hoverPoint.value), 3.5, 0, Math.PI * 2); ctx.fill();
  }
}

function chartTimeFromEvent(event) {
  const g = chartGeometry(); const position = Math.max(0, Math.min(g.plotW, event.clientX - g.rect.left - g.pad.left));
  return position / g.plotW * state.current.duration_seconds;
}

elements.video.addEventListener("timeupdate", () => updateCurrentPoint(elements.video.currentTime));
elements.canvas.addEventListener("mousemove", (event) => {
  if (!state.current) return; const time = chartTimeFromEvent(event); const valuePoint = nearestPoint(state.current.value_points, time);
  const targetPoint = nearestPoint(state.current.target_points, time); state.hoverPoint = { ...valuePoint, target_return: targetPoint.target_return };
  elements.tooltip.hidden = false; elements.tooltip.style.left = `${event.clientX - elements.chartWrap.getBoundingClientRect().left}px`;
  elements.tooltip.style.top = `${event.clientY - elements.chartWrap.getBoundingClientRect().top}px`;
  elements.tooltip.innerHTML = `${state.hoverPoint.time_seconds.toFixed(2)} s<br>V ${formatValue(state.hoverPoint.value)}<br>G ${formatValue(state.hoverPoint.target_return)}`; drawChart();
});
elements.canvas.addEventListener("mouseleave", () => { state.hoverPoint = null; elements.tooltip.hidden = true; drawChart(); });
elements.canvas.addEventListener("click", (event) => { if (state.current) elements.video.currentTime = chartTimeFromEvent(event); });
elements.previous.addEventListener("click", () => { const index = state.filtered.findIndex((item) => item.episode_index === state.current.episode_index); if (index > 0) selectEpisode(state.filtered[index - 1]); });
elements.next.addEventListener("click", () => { const index = state.filtered.findIndex((item) => item.episode_index === state.current.episode_index); if (index < state.filtered.length - 1) selectEpisode(state.filtered[index + 1]); });
[elements.batchFilter, elements.outcomeFilter, elements.interventionFilter].forEach((element) => element.addEventListener("change", applyFilters));
window.addEventListener("resize", drawChart);

fetch("value_data.json").then((response) => { if (!response.ok) throw new Error(`HTTP ${response.status}`); return response.json(); }).then((data) => {
  state.data = data; const replanSeconds = Number.isFinite(data.replan_interval_seconds) ? data.replan_interval_seconds : data.anchor_interval_seconds;
  elements.modelMeta.textContent = `${data.checkpoint} · ${data.episodes.length} 条样本 · ${replanSeconds.toFixed(1)}s/replan`;
  const shortages = data.availability.filter((cell) => cell.selected < cell.requested).map((cell) => {
    const intervention = cell.intervention === null ? "" : cell.intervention ? "有介入" : "无介入";
    return `${cell.batch_id} ${outcomeLabel(cell.outcome)}${intervention} ${cell.selected}/${cell.requested}`;
  });
  if (shortages.length) { elements.coverageNote.textContent = `样本不足：${shortages.join(" · ")}`; elements.coverageNote.classList.add("visible"); }
  Object.keys(data.batch_ranges).forEach((batch) => { const option = document.createElement("option"); option.value = batch; option.textContent = `${batch} · EP ${data.batch_ranges[batch][0]}–${data.batch_ranges[batch][1]}`; elements.batchFilter.appendChild(option); });
  applyFilters();
}).catch((error) => { elements.sampleList.innerHTML = `<div class="empty">加载失败：${escapeHtml(error.message)}</div>`; });
