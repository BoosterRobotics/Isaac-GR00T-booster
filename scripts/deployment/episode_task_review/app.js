const $ = (id) => document.getElementById(id);
const state = { episodes: [], tasks: [], current: null, selected: null, dirty: false };
const names = { reviewed: "已确认", needs_attention: "需要复查", discarded: "已丢弃", pending: "待标注" };

async function api(path, options = {}) {
  const response = await fetch(path, options);
  const body = await response.json();
  if (!response.ok) throw new Error(body.error || response.statusText);
  return body;
}

function taskById(taskId) {
  return state.tasks.find((task) => String(task.task_id) === String(taskId));
}

function effectiveTaskId(row) {
  if (row?.task_id) return String(row.task_id);
  if (row?.review?.task_id) return String(row.review.task_id);
  const text = row?.review?.task || row?.original_task;
  return state.tasks.find((task) => task.task === text)?.task_id ?? null;
}

function effectiveTaskText(row) {
  return taskById(effectiveTaskId(row))?.task || row?.review?.task || row?.original_task || "未选择任务";
}

function statusOf(row) {
  return row?.review_status || row?.review?.review_status || "pending";
}

function frequentTasks() {
  const usage = new Map();
  state.episodes.forEach((row) => {
    const taskId = effectiveTaskId(row);
    if (taskId) usage.set(taskId, (usage.get(taskId) || 0) + 1);
  });
  return state.tasks
    .map((task) => ({ ...task, usageCount: usage.get(String(task.task_id)) || 0 }))
    .filter((task) => task.usageCount > 0)
    .sort((left, right) => {
      const countOrder = right.usageCount - left.usageCount;
      if (countOrder) return countOrder;
      return String(left.task).localeCompare(String(right.task));
    })
    .slice(0, 5);
}

function renderQuickTasks() {
  const root = $("quickTasks");
  root.replaceChildren();
  frequentTasks().forEach((task) => {
    const button = document.createElement("button");
    const selected = String(task.task_id) === String(state.selected);
    button.type = "button";
    button.className = `quick-task ${selected ? "selected" : ""}`;
    button.setAttribute("aria-pressed", selected ? "true" : "false");
    button.title = `${task.task}（${task.usageCount} 个 episode）`;
    button.textContent = `${task.task} · ${task.usageCount}`;
    button.onclick = () => selectTask(task.task_id);
    root.append(button);
  });
}

function visible() {
  return state.episodes.filter((row) => {
    const status = statusOf(row);
    const taskId = effectiveTaskId(row);
    return ($("filter").value === "all" || $("filter").value === status) &&
      ($("taskFilter").value === "all" || $("taskFilter").value === taskId);
  });
}

function renderTaskOptions() {
  const filterValue = $("taskFilter").value;
  const select = $("taskSelect");
  const filter = $("taskFilter");
  select.replaceChildren();
  filter.replaceChildren(new Option("全部任务", "all"));
  select.append(new Option("请选择任务描述", ""));
  state.tasks.forEach((task) => {
    const value = String(task.task_id);
    select.append(new Option(task.task, value));
    filter.append(new Option(task.task, value));
  });
  filter.value = [...filter.options].some((option) => option.value === filterValue) ? filterValue : "all";
  select.value = state.selected === null ? "" : String(state.selected);
  $("taskText").textContent = taskById(state.selected)?.task || "";
  renderQuickTasks();
}

function renderList() {
  const root = $("episodes");
  root.replaceChildren();
  const reviewed = state.episodes.filter((episode) => statusOf(episode) === "reviewed").length;
  $("progress").textContent = `${reviewed} / ${state.episodes.length} 已确认 · ${state.tasks.length} 个任务`;
  visible().forEach((row) => {
    const item = document.createElement("li");
    const button = document.createElement("button");
    const status = statusOf(row);
    button.className = `episode ${row.episode_index === state.current?.episode_index ? "selected" : ""}`;
    const title = document.createElement("b");
    title.textContent = `源 #${row.source_episode_index}`;
    const badge = document.createElement("span");
    badge.textContent = names[status];
    badge.className = status;
    const label = document.createElement("span");
    label.className = "task";
    label.textContent = effectiveTaskText(row);
    button.append(title, badge, label);
    button.onclick = () => load(row);
    item.append(button);
    root.append(item);
  });
}

function selectTask(value, dirty = true) {
  state.selected = value === "" || value === null ? null : String(value);
  if (dirty) state.dirty = true;
  $("taskSelect").value = state.selected === null ? "" : String(state.selected);
  $("taskText").textContent = taskById(state.selected)?.task || "";
  renderQuickTasks();
}

function setVideo(retainTime = false) {
  if (!state.current) return;
  const video = $("video");
  const at = retainTime ? video.currentTime : 0;
  video.src = `/media/ego_view/episode_${String(state.current.episode_index).padStart(6, "0")}.mp4`;
  video.onloadedmetadata = () => {
    video.currentTime = Math.min(at, video.duration);
    video.playbackRate = Number($("speed").value);
  };
}

function load(row) {
  if (state.dirty && !window.confirm("当前更改尚未保存，是否切换？")) return;
  state.current = row;
  state.dirty = false;
  state.selected = effectiveTaskId(row);
  $("title").textContent = `源 Episode #${row.source_episode_index} · ${row.duration_seconds.toFixed(2)} s`;
  $("original").textContent = `当前 task: ${row.original_task || "无"}`;
  $("status").textContent = names[statusOf(row)];
  $("attention").checked = statusOf(row) === "needs_attention";
  $("discarded").checked = statusOf(row) === "discarded";
  $("message").textContent = "";
  renderTaskOptions();
  setVideo();
  renderList();
}

function navigate(direction) {
  const rows = visible();
  const at = rows.findIndex((row) => row.episode_index === state.current?.episode_index);
  const next = rows[at + direction];
  if (next) load(next);
}

async function addTask() {
  const input = $("newTask");
  if (!input.value.trim()) {
    $("message").textContent = "请输入新的 task 描述";
    input.focus();
    return;
  }
  $("addTask").disabled = true;
  try {
    const task = await api("/api/tasks", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ task: input.value }),
    });
    if (!state.tasks.some((item) => String(item.task_id) === String(task.task_id))) {
      state.tasks.push(task);
      state.tasks.sort((left, right) => String(left.task).localeCompare(String(right.task)));
    }
    input.value = "";
    renderTaskOptions();
    selectTask(task.task_id);
    $("message").textContent = "任务已加入任务库，请保存当前 episode";
  } catch (error) {
    $("message").textContent = error.message;
  } finally {
    $("addTask").disabled = false;
  }
}

async function save(advance = false) {
  if (!state.current || state.selected === null) {
    $("message").textContent = "请选择或新建任务描述";
    return;
  }
  const rows = visible();
  const at = rows.findIndex((row) => row.episode_index === state.current.episode_index);
  const next = rows[at + 1];
  $("save").disabled = $("saveNext").disabled = true;
  try {
    const status = $("discarded").checked
      ? "discarded"
      : $("attention").checked
        ? "needs_attention"
        : "reviewed";
    const review = await api(`/api/episodes/${state.current.episode_index}/review`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ task_id: state.selected, review_status: status }),
    });
    state.current.review = review;
    state.current.review_status = review.review_status;
    state.current.task_id = review.task_id;
    state.current.task_index = review.task_index;
    state.current.task = review.task;
    state.dirty = false;
    $("status").textContent = names[review.review_status];
    $("message").textContent = "已保存";
    renderTaskOptions();
    renderList();
    if (advance && next) load(next);
  } catch (error) {
    $("message").textContent = error.message;
  } finally {
    $("save").disabled = $("saveNext").disabled = false;
  }
}

async function refresh() {
  const body = await api("/api/episodes");
  state.episodes = body.episodes;
  state.tasks = body.tasks;
  if (state.current) {
    state.current = state.episodes.find((row) => row.episode_index === state.current.episode_index);
    if (!state.dirty) state.selected = effectiveTaskId(state.current);
  }
  renderTaskOptions();
  renderList();
}

async function main() {
  await refresh();
  $("filter").onchange = $("taskFilter").onchange = renderList;
  $("taskSelect").onchange = (event) => selectTask(event.target.value);
  $("addTask").onclick = addTask;
  $("newTask").onkeydown = (event) => { if (event.key === "Enter") addTask(); };
  $("speed").onchange = () => { $("video").playbackRate = Number($("speed").value); };
  $("video").ontimeupdate = () => { $("time").textContent = `${$("video").currentTime.toFixed(2)} s`; };
  $("back").onclick = () => { $("video").currentTime = Math.max(0, $("video").currentTime - 1); };
  $("forward").onclick = () => { $("video").currentTime = Math.min($("video").duration || 0, $("video").currentTime + 1); };
  $("previous").onclick = () => navigate(-1);
  $("next").onclick = () => navigate(1);
  $("save").onclick = () => save();
  $("saveNext").onclick = () => save(true);
  $("attention").onchange = () => { state.dirty = true; };
  $("discarded").onchange = () => { state.dirty = true; };
  window.addEventListener("beforeunload", (event) => {
    if (state.dirty) { event.preventDefault(); event.returnValue = ""; }
  });
  if (state.episodes.length) load(state.episodes[0]);
  setInterval(() => { refresh().catch(() => {}); }, 15000);
}

main().catch((error) => { $("message").textContent = error.message; });
