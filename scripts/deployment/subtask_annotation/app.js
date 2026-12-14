const $ = (id) => document.getElementById(id);
const state = { taxonomy: [], episodes: [], current: null, segments: [], filter: "all" };

async function api(path, options = {}) {
  const response = await fetch(path, options);
  const body = await response.json();
  if (!response.ok) throw new Error(body.error || response.statusText);
  return body;
}

function time(value) { return `${Number(value).toFixed(3)} s`; }
function subtask(id) { return state.taxonomy.find((item) => item.id === id); }

function renderEpisodes() {
  const root = $("episodes"); root.innerHTML = "";
  state.episodes.filter((episode) => {
    if (state.filter === "pending") return episode.review_status === "unreviewed";
    if (state.filter === "proposed") return episode.proposal_count > 0;
    return true;
  }).forEach((episode) => {
    const button = document.createElement("button");
    button.className = `episode ${state.current?.episode_index === episode.episode_index ? "selected" : ""}`;
    button.innerHTML = `<b>#${episode.episode_index}</b><span>${episode.review_status}</span><small>${episode.proposal_count ? `Qwen ${episode.proposal_count}` : ""}</small>`;
    button.onclick = () => loadEpisode(episode.episode_index);
    const item = document.createElement("li"); item.append(button); root.append(item);
  });
}

function renderSegments() {
  const root = $("segments"); root.innerHTML = "";
  state.segments.sort((a, b) => a.start_seconds - b.start_seconds).forEach((segment, index) => {
    const node = $("segmentTemplate").content.firstElementChild.cloneNode(true);
    const entry = subtask(segment.subtask);
    node.querySelector(".segment-name").textContent = entry?.label || segment.subtask;
    node.querySelector(".segment-time").textContent = `${time(segment.start_seconds)} - ${time(segment.end_seconds)}`;
    node.querySelector(".seek-segment").onclick = () => { $("video").currentTime = segment.start_seconds; };
    node.querySelector(".remove-segment").onclick = () => { state.segments.splice(index, 1); renderSegments(); };
    root.append(node);
  });
}

function renderProposal(proposal) {
  const root = $("proposal"); root.innerHTML = "";
  if (!proposal) { root.textContent = "尚未生成候选。"; return; }
  const note = document.createElement("p"); note.textContent = `${proposal.model}，${proposal.sample_count} 帧采样，状态：${proposal.review_status}`; root.append(note);
  proposal.segments.forEach((segment) => {
    const entry = subtask(segment.subtask);
    const row = document.createElement("div"); row.className = "proposal-row";
    row.textContent = `${entry?.label || segment.subtask}: ${time(segment.start_seconds)} - ${time(segment.end_seconds)}，置信度 ${segment.confidence}`;
    row.onclick = () => { $("video").currentTime = segment.start_seconds; };
    root.append(row);
  });
}

async function loadEpisode(index) {
  state.current = await api(`/api/episodes/${index}`);
  state.segments = structuredClone(state.current.review.segments || []);
  $("title").textContent = `Episode ${index} / ${time(state.current.duration_seconds)}`;
  $("status").textContent = state.current.review.review_status;
  $("needsAttention").checked = state.current.review.review_status === "needs_attention";
  $("video").src = `/media/episode_${String(index).padStart(6, "0")}.mp4`;
  renderSegments(); renderProposal(state.current.proposal); renderEpisodes();
}

function loadProposal() {
  if (!state.current?.proposal) return;
  state.segments = state.current.proposal.segments.map(({ subtask, start_seconds, end_seconds }) => ({ subtask, start_seconds, end_seconds }));
  renderSegments();
}

function addSegment() {
  const segment = { subtask: $("subtask").value, start_seconds: Number($("start").value), end_seconds: Number($("end").value) };
  if (!Number.isFinite(segment.start_seconds) || !Number.isFinite(segment.end_seconds) || segment.end_seconds <= segment.start_seconds) {
    alert("请输入有效的起止时间。"); return;
  }
  state.segments.push(segment); renderSegments();
}

async function save() {
  if (!state.current) return;
  const body = { segments: state.segments, review_status: $("needsAttention").checked ? "needs_attention" : "reviewed" };
  try {
    const result = await api(`/api/episodes/${state.current.episode_index}/review`, { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    state.current.review = result; $("status").textContent = result.review_status;
    const episode = state.episodes.find((entry) => entry.episode_index === state.current.episode_index);
    episode.review_status = result.review_status; renderEpisodes();
  } catch (error) { alert(error.message); }
}

function bind() {
  $("video").ontimeupdate = () => { $("currentTime").textContent = time($("video").currentTime); };
  $("jumpBack").onclick = () => { $("video").currentTime = Math.max(0, $("video").currentTime - 1); };
  $("jumpForward").onclick = () => { $("video").currentTime = Math.min($("video").duration || Infinity, $("video").currentTime + 1); };
  $("setStart").onclick = () => { $("start").value = $("video").currentTime.toFixed(3); };
  $("setEnd").onclick = () => { $("end").value = $("video").currentTime.toFixed(3); };
  $("addSegment").onclick = addSegment; $("useProposal").onclick = loadProposal; $("save").onclick = save;
  [["showAll", "all"], ["showPending", "pending"], ["showProposed", "proposed"]].forEach(([id, filter]) => $(id).onclick = () => {
    state.filter = filter; document.querySelectorAll(".filters button").forEach((button) => button.classList.toggle("active", button.id === id)); renderEpisodes();
  });
}

async function main() {
  const status = await api("/api/status"); state.taxonomy = status.taxonomy.subtasks;
  $("taxonomy").textContent = state.taxonomy.map((item) => item.label).join(" / ");
  state.taxonomy.forEach((item) => { const option = document.createElement("option"); option.value = item.id; option.textContent = item.label; $("subtask").append(option); });
  state.episodes = (await api("/api/episodes")).episodes; bind(); renderEpisodes();
}
main().catch((error) => { document.body.innerHTML = `<pre>${error.message}</pre>`; });
