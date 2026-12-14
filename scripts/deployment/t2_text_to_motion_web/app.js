// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

const $ = (id) => document.getElementById(id);
const promptInput = $("prompt");
const seedInput = $("seed");
const denoiseInput = $("denoise");
const replanInput = $("replan");
const actionSmoothingInput = $("action-smoothing");
const actionSmoothingModeInput = $("action-smoothing-mode");
const actionSmoothingLambdaInput = $("action-smoothing-lambda");
const scheduleInput = $("inference-schedule");
const rtcOverlapInput = $("rtc-overlap");
const rtcFrozenInput = $("rtc-frozen");
const rtcRampInput = $("rtc-ramp");
const simulateInput = $("simulate");
const executionTargetInput = $("execution-target");
const rolloutModeInput = simulateInput.closest(".rollout-mode");
const runtimeStatus = $("runtime-status");
let snapshot = null;
let actionInFlight = false;
let framePollInFlight = false;
let lastReplanError = null;
let lastControlError = null;
let robotBridgePollInFlight = false;
let robotBridgeConnected = false;
let robotBridgePlaying = false;
let robotPrediction = null;
const UI_REFRESH_HZ = 25;

function log(message, kind = "") {
  const line = document.createElement("div");
  line.className = "log-line";
  const now = new Date().toLocaleTimeString([], {hour12: false});
  line.innerHTML = `<span>${now}</span><b class="${kind}">${message}</b>`;
  $("event-log").prepend(line);
}

function updateGenerateButton() {
  const label = executionTargetInput.value === "robot"
    ? "Send prompt to robot"
    : snapshot?.trajectory
      ? "Apply prompt from current frame"
      : "Generate local plan";
  $("generate").innerHTML = `<span class="button-dot"></span> ${label}`;
}

function updateTargetPresentation() {
  const robotTarget = executionTargetInput.value === "robot";
  $("execution-target-copy").textContent = robotTarget
    ? "Prompt and reference publishing address the bridge. Low-level play and launcher 'r' tracking remain on the robot."
    : "Generate and play the native MuJoCo rollout.";
  [seedInput, denoiseInput, replanInput, actionSmoothingInput, actionSmoothingModeInput, actionSmoothingLambdaInput, scheduleInput, rtcOverlapInput, rtcFrozenInput, rtcRampInput, simulateInput]
    .forEach((element) => {
      element.disabled = robotTarget
        || Boolean(
          snapshot?.trajectory
          && element !== simulateInput
          && ![actionSmoothingInput, actionSmoothingModeInput, actionSmoothingLambdaInput].includes(element)
        );
    });
  $("step").disabled = robotTarget || !snapshot?.trajectory || Boolean(snapshot?.playing) || Boolean(snapshot?.replan_pending);
  $("run").textContent = robotTarget
    ? (robotBridgePlaying ? "Stop refs" : "Publish refs")
    : snapshot?.playing ? "Pause" : "Play local rollout";
  $("reset").textContent = robotTarget ? "Reset bridge" : "Reset local";
  $("reset").disabled = robotTarget && !robotBridgeConnected;
  $("generate").disabled = runtimeStatus.textContent !== "READY" || (robotTarget && !robotBridgeConnected);
  if (robotTarget) {
    $("stage-mode-kicker").textContent = "ROBOT REFERENCE MIRROR";
    $("execution-mode-tag").textContent = "ROBOT REFERENCE";
    $("runtime-mode").textContent = "ROBOT BRIDGE / READ ONLY MIRROR";
    $("execution-contract").textContent = "bridge reference + measured state";
    $("controller-status").textContent = "remote; launcher tracking";
  }
  updateGenerateButton();
}

function updateModePresentation(simulate, hasTrajectory = false) {
  rolloutModeInput.classList.toggle("simulation-selected", simulate);
  $("rollout-mode-copy").textContent = simulate
    ? "EQD controller, contacts and physics"
    : "Predicted pose with root-position playback";
  $("execution-mode-tag").textContent = simulate ? "EQD + MUJOCO" : "KINEMATIC POSE";
  $("runtime-mode").textContent = simulate ? "EQD + MUJOCO / 50 HZ" : "KINEMATIC / 50 HZ";
  $("stage-mode-kicker").textContent = simulate ? "LIVE MUJOCO STATE" : "LIVE KINEMATIC STATE";
  $("execution-contract").textContent = simulate
    ? "EQD target + MuJoCo plant"
    : "reference pose + root trajectory";
  $("execution-note-copy").innerHTML = simulate
    ? `EQD runs every frame · GR00T replans every <b id="replan-note">${replanInput.value} frames</b>`
    : `Root pose advances every frame · GR00T replans every <b id="replan-note">${replanInput.value} frames</b>`;
  $("controller-status").textContent = simulate ? "ready" : "bypassed";
  $("telemetry-time-label").textContent = simulate ? "MuJoCo time" : "Playback time";
  $("telemetry-time-copy").textContent = simulate ? "from mj_step" : "at 50 Hz";
  $("telemetry-contact-copy").textContent = simulate ? "plant contact count" : "physics disabled";
  if (hasTrajectory) simulateInput.checked = simulate;
}

function updateSchedulePresentation(schedule = scheduleInput.value, hasTrajectory = false) {
  const rtc = schedule === "realtime_chunking";
  document.querySelectorAll(".rtc-field, .rtc-ramp-row").forEach((element) => {
    element.classList.toggle("schedule-hidden", !rtc);
  });
  replanInput.disabled = rtc;
  scheduleInput.disabled = hasTrajectory;
  rtcOverlapInput.disabled = hasTrajectory;
  rtcFrozenInput.disabled = hasTrajectory;
  rtcRampInput.disabled = hasTrajectory;
  const mode = simulateInput.checked ? "EQD + MUJOCO" : "KINEMATIC";
  $("runtime-mode").textContent = `${mode} / ${rtc ? "RTC" : "FIXED"}`;
  const tickCopy = simulateInput.checked ? "EQD runs every frame" : "Root pose advances every frame";
  $("execution-note-copy").innerHTML = rtc
    ? `${tickCopy} · RTC overlap <b>${rtcOverlapInput.value} frames</b>`
    : `${tickCopy} · GR00T replans every <b id="replan-note">${replanInput.value} frames</b>`;
}

async function api(path, body) {
  const response = await fetch(path, body ? {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)} : {});
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || `HTTP ${response.status}`);
  return payload;
}

function updateRobotBridge(data) {
  const configured = Boolean(data?.configured);
  const connected = Boolean(data?.connected);
  robotBridgeConnected = connected;
  const status = data?.status || {};
  robotBridgePlaying = Boolean(status.playing);
  const bridgeStatus = $("robot-bridge-status");
  bridgeStatus.textContent = !configured ? "NOT CONFIGURED" : connected ? "CONNECTED" : "OFFLINE";
  bridgeStatus.className = `mono ${connected ? "robot-online" : configured ? "robot-offline" : "muted"}`;
  if (data?.url && !$('robot-bridge-url').value) $('robot-bridge-url').value = data.url;
  $("robot-bridge-copy").textContent = !configured
    ? "Robot target is disabled until a bridge URL is configured."
    : !connected
      ? (data.error || "Bridge did not answer; check the robot IP and port 8090.")
      : `reference publish: ${status.playing ? "on" : "hold"} · GR00T calls: ${status.inference_count || 0} · low-level play/r tracking stay on robot`;
  const measured = status.measured?.key_joints || {};
  const reference = status.reference_summary?.key_joints || {};
  const format = (value) => value == null ? "--" : Number(value).toFixed(3);
  const measuredText = Object.entries(measured).map(([name, value]) => `${name.replace(/_joint$/, "")}:${format(value)}`).join(" ");
  const referenceText = Object.entries(reference).map(([name, value]) => `${name.replace(/_joint$/, "")}:${format(value.first)} [${format(value.min)},${format(value.max)}]`).join(" ");
  $("robot-reference-diagnostics").textContent = configured && connected
    ? `MEASURED  ${measuredText || "--"}\nREFERENCE ${referenceText || "--"}`
    : "MEASURED  --\nREFERENCE --";
}

function renderRobotMirror() {
  if (executionTargetInput.value !== "robot") return;
  $("stage-title").textContent = robotPrediction?.reference?.prompt || "Robot reference mirror";
  const revision = robotPrediction?.reference?.revision;
  $("frame-readout").textContent = revision == null ? "REFERENCE --" : `REFERENCE REV ${revision}`;
  $("progress-bar").style.width = robotPrediction?.reference ? "100%" : "0%";
  $("telemetry-frame").textContent = robotPrediction?.measured?.seq != null
    ? `STATE ${robotPrediction.measured.seq}`
    : "--";
  $("telemetry-latency").textContent = robotPrediction?.reference?.latency_ms != null
    ? `${Number(robotPrediction.reference.latency_ms).toFixed(0)} ms`
    : "--";
  $("telemetry-sim-time").textContent = "--";
  $("telemetry-contacts").textContent = "--";
  $("telemetry-mag").textContent = "--";
  $("telemetry-planner").textContent = robotPrediction?.reference ? "REFERENCE" : "IDLE";
  $("telemetry-planner-copy").textContent = robotPrediction?.reference
    ? `revision ${revision}`
    : "waiting for bridge inference";
  $("telemetry-control-rate").textContent = "--";
  $("telemetry-control-copy").textContent = "robot-side state stream";
}

async function refreshRobotBridge() {
  if (robotBridgePollInFlight) return;
  robotBridgePollInFlight = true;
  try {
    const status = await api("/api/robot/status");
    updateRobotBridge(status);
    if (executionTargetInput.value === "robot" && status.connected) {
      try {
        robotPrediction = (await api("/api/robot/prediction")).prediction;
      } catch (_) {
        robotPrediction = null;
      }
      renderRobotMirror();
    } else if (executionTargetInput.value === "robot") {
      robotPrediction = null;
      renderRobotMirror();
    }
    updateTargetPresentation();
  } catch (error) {
    updateRobotBridge({configured: Boolean($("robot-bridge-url").value), connected: false, error: error.message});
    if (executionTargetInput.value === "robot") {
      robotPrediction = null;
      renderRobotMirror();
    }
  } finally {
    robotBridgePollInFlight = false;
  }
}

async function robotCommand(path, body, message) {
  try {
    updateRobotBridge(await api(path, body));
    log(message, "ok");
  } catch (error) {
    log(error.message, "warn");
    await refreshRobotBridge();
  }
}

function updateStatus(data) {
  const state = data.status || "loading";
  runtimeStatus.textContent = state.toUpperCase();
  runtimeStatus.className = `status-pill ${state === "ready" ? "ready" : state === "error" ? "error" : "loading"}`;
  $("generate").disabled = state !== "ready" || (executionTargetInput.value === "robot" && !robotBridgeConnected);
  updateGenerateButton();
  $("model-path").textContent = data.model_path ? data.model_path.split("/checkpoints/").pop() : "checkpoint loading…";
  if (data.robot_control_url && !$("robot-bridge-url").value) $("robot-bridge-url").value = data.robot_control_url;
  $("gen-count").textContent = `${data.generation_count || 0} ROLLOUTS · ${data.inference_count || 0} CALLS`;
  $("contract-text").textContent = state === "ready"
    ? simulateInput.checked
      ? "GR00T + EQD + MuJoCo ready"
      : "GR00T kinematic playback ready"
    : state === "error" ? "Runtime failed to load" : "Loading GR00T + EQD weights";
  const simulate = data.has_trajectory ? data.simulate !== false : simulateInput.checked;
  if (!data.has_trajectory && Number.isFinite(Number(data.action_smoothing_sigma))) {
    actionSmoothingInput.value = Number(data.action_smoothing_sigma).toFixed(1);
    $("action-smoothing-value").textContent = Number(data.action_smoothing_sigma).toFixed(1);
  }
  if (!data.has_trajectory && data.action_smoothing_mode && document.activeElement !== actionSmoothingModeInput) {
    actionSmoothingModeInput.value = data.action_smoothing_mode;
  }
  if (!data.has_trajectory && Number.isFinite(Number(data.action_smoothing_lambda)) && document.activeElement !== actionSmoothingLambdaInput) {
    actionSmoothingLambdaInput.value = Number(data.action_smoothing_lambda);
    $("action-smoothing-lambda-value").textContent = Number(data.action_smoothing_lambda).toFixed(0);
  }
  updateModePresentation(simulate, Boolean(data.has_trajectory));
  updateSchedulePresentation(data.inference_schedule || scheduleInput.value, Boolean(data.has_trajectory));
  const contract = data.checkpoint_contract || {};
  const rootPositionPresent = Boolean(contract.action_groups?.motion_root_position);
  $("checkpoint-summary").textContent = data.model_path
    ? `${data.model_path.split("/checkpoints/").pop()} · autoregressive references through the persisted EQD ONNX.`
    : "Loading the T2 checkpoint contract.";
  $("contract-input").textContent = contract.input || "loading";
  $("contract-output").textContent = contract.output || "loading";
  $("contract-root-position").textContent = rootPositionPresent ? "trajectory output only" : "not provided";
  $("contract-root-position").className = rootPositionPresent ? "" : "warning";
  $("root-position-tag").textContent = rootPositionPresent ? "ROOT XYZ OUTPUT" : "NO ROOT XY IN GR00T";
  if (state === "error") log(data.error || "Runtime error", "warn");
  updateTargetPresentation();
}

function render(data) {
  if (data.compact && snapshot?.trajectory) {
    data = {
      ...snapshot,
      ...data,
      summary: snapshot.summary,
      trajectory: snapshot.trajectory,
    };
  }
  const hadSnapshot = Boolean(snapshot);
  snapshot = data;
  const robotTarget = executionTargetInput.value === "robot";
  if (!hadSnapshot || data.trajectory) simulateInput.checked = data.simulate !== false;
  simulateInput.disabled = robotTarget || Boolean(data.trajectory);
  updateStatus(data);
  const frame = data.frame;
  const horizon = data.horizon || data.chunk_horizon || 40;
  const finalFrame = Math.max(0, horizon - 1);
  $("stage-title").textContent = robotTarget ? "Robot reference mirror" : data.prompt ? data.prompt : "Waiting for a motion plan";
  const cursor = data.cursor || 0;
  $("frame-readout").textContent = `FRAME ${String(cursor).padStart(3, "0")} / ${String(finalFrame).padStart(3, "0")}`;
  $("progress-bar").style.width = `${Math.min(100, cursor / Math.max(finalFrame, 1) * 100)}%`;
  $("telemetry-frame").textContent = data.trajectory
    ? `${String(data.execution_frame ?? cursor).padStart(3, "0")} · ${String(cursor).padStart(2, "0")} / ${String(finalFrame).padStart(2, "0")}`
    : "--";
  const residual = frame?.controller_residual;
  const rolloutTime = data.simulate ? frame?.simulation_time : frame?.playback_time;
  $("telemetry-sim-time").textContent = rolloutTime != null ? rolloutTime.toFixed(2) + " s" : "--";
  $("telemetry-contacts").textContent = data.simulate && frame?.simulation_contact_count != null ? String(frame.simulation_contact_count) : "--";
  $("telemetry-mag").textContent = residual ? Math.hypot(...residual).toFixed(2) : "--";
  $("telemetry-latency").textContent = data.last_latency_ms ? `${data.last_latency_ms.toFixed(0)} ms` : "--";
  $("telemetry-replan").textContent = data.inference_schedule === "realtime_chunking"
    ? `${data.rtc_overlap_frames || Number(rtcOverlapInput.value)}f`
    : `${data.replan_interval_frames || Number(replanInput.value)}f`;
  $("telemetry-planner").textContent = data.replan_pending
    ? "PLANNING"
    : data.rtc_plan_ready
      ? "WAITING"
      : "IDLE";
  $("telemetry-planner-copy").textContent = data.replan_pending
    ? `at execution ${data.replan_start_execution_frame ?? data.replan_start_cursor}`
    : data.rtc_plan_ready
      ? `waiting for execution alignment`
      : `${data.replan_latency_frames || 0}f latency compensated`;
  $("telemetry-control-rate").textContent = data.control_rate_hz
    ? `${data.control_rate_hz.toFixed(1)} Hz`
    : "--";
  $("telemetry-control-copy").textContent = `${data.control_deadline_misses || 0} deadline misses`;
  const replanNote = $("replan-note");
  if (replanNote) replanNote.textContent = data.inference_schedule === "realtime_chunking"
    ? `${data.rtc_overlap_frames || Number(rtcOverlapInput.value)} overlap frames`
    : `${data.replan_interval_frames || Number(replanInput.value)} frames`;
  $("step").disabled = robotTarget || !data.trajectory || data.playing || data.replan_pending;
  $("run").disabled = robotTarget ? !robotBridgeConnected || actionInFlight : !data.trajectory || actionInFlight;
  $("run").textContent = robotTarget
    ? (robotBridgePlaying ? "Stop refs" : "Publish refs")
    : data.playing ? "Pause" : "Play local rollout";
  if (robotTarget) renderRobotMirror();
}

async function refreshFrame() {
  if (framePollInFlight) return;
  framePollInFlight = true;
  try {
    const previousInference = snapshot?.inference_count || 0;
    let data = await api("/api/frame");
    if (
      data.has_trajectory
      && (!snapshot?.trajectory || data.trajectory_revision !== snapshot.trajectory_revision)
    ) {
      data = await api("/api/frame?full=1");
    }
    render(data);
    if ((data.inference_count || 0) > previousInference && !data.replan_pending) {
      log(`Async plan applied at frame ${data.cursor} · compensated ${data.replan_latency_frames || 0}f`, "ok");
    }
    if (data.replan_error && data.replan_error !== lastReplanError) {
      lastReplanError = data.replan_error;
      log(data.replan_error, "warn");
    }
    if (data.control_error && data.control_error !== lastControlError) {
      lastControlError = data.control_error;
      log(data.control_error, "warn");
    }
  } catch (error) {
    log(error.message, "warn");
  } finally {
    framePollInFlight = false;
  }
}

async function setPlayback(playing) {
  if (actionInFlight || !snapshot?.trajectory) return;
  actionInFlight = true;
  try {
    render(await api("/api/play", {playing}));
    log(playing ? "50 Hz control loop started" : "Control loop paused", "ok");
  } catch (error) {
    log(error.message, "warn");
  } finally {
    actionInFlight = false;
    if (snapshot) render(snapshot);
  }
}

$("denoise").addEventListener("input", () => { $("denoise-value").textContent = denoiseInput.value; });
actionSmoothingInput.addEventListener("input", () => {
  $("action-smoothing-value").textContent = Number(actionSmoothingInput.value).toFixed(1);
});
actionSmoothingLambdaInput.addEventListener("input", () => {
  $("action-smoothing-lambda-value").textContent = Number(actionSmoothingLambdaInput.value).toFixed(0);
});
replanInput.addEventListener("input", () => {
  const note = $("replan-note");
  if (note) note.textContent = `${replanInput.value} frames`;
});
simulateInput.addEventListener("change", () => updateModePresentation(simulateInput.checked));
scheduleInput.addEventListener("change", () => updateSchedulePresentation(scheduleInput.value, Boolean(snapshot?.trajectory)));
rtcOverlapInput.addEventListener("input", () => updateSchedulePresentation(scheduleInput.value, Boolean(snapshot?.trajectory)));
rtcFrozenInput.addEventListener("input", () => updateSchedulePresentation(scheduleInput.value, Boolean(snapshot?.trajectory)));
rtcRampInput.addEventListener("input", () => updateSchedulePresentation(scheduleInput.value, Boolean(snapshot?.trajectory)));
document.querySelectorAll(".preset").forEach((button) => button.addEventListener("click", () => { promptInput.value = button.dataset.prompt; }));
$("generate").addEventListener("click", async () => {
  if (actionInFlight) return;
  actionInFlight = true;
  const button = $("generate"); button.disabled = true; button.textContent = "Generating…";
  if (executionTargetInput.value === "robot") {
    try {
      await robotCommand("/api/robot/prompt", {prompt: promptInput.value}, "Prompt sent; press 'r' on the robot launcher to start tracking");
    } finally {
      actionInFlight = false;
      updateTargetPresentation();
    }
    return;
  }
  const continueFromCurrent = Boolean(snapshot?.trajectory);
  log(continueFromCurrent ? "Live prompt replan queued" : `Inference started · seed ${seedInput.value}`, "");
  try {
    render(await api("/api/generate", {
      prompt: promptInput.value,
      seed: Number(seedInput.value),
      denoising_steps: Number(denoiseInput.value),
      replan_interval_frames: Number(replanInput.value),
      inference_schedule: scheduleInput.value,
      rtc_overlap_frames: Number(rtcOverlapInput.value),
      rtc_frozen_frames: Number(rtcFrozenInput.value),
      rtc_ramp_rate: Number(rtcRampInput.value),
      action_smoothing_sigma: Number(actionSmoothingInput.value),
      action_smoothing_mode: actionSmoothingModeInput.value,
      action_smoothing_lambda: Number(actionSmoothingLambdaInput.value),
      continue_from_current: continueFromCurrent,
      simulate: simulateInput.checked,
    }));
    log(continueFromCurrent
      ? `Prompt accepted at execution ${snapshot.execution_frame}; control continues`
      : scheduleInput.value === "realtime_chunking"
        ? `RTC rollout ready · ${rtcOverlapInput.value} frame overlap`
        : `Autoregressive rollout ready · replan every ${replanInput.value} frames`, "ok");
  }
  catch (error) { log(error.message, "warn"); await refreshFrame(); }
  finally {
    actionInFlight = false;
    updateGenerateButton();
    button.disabled = runtimeStatus.textContent !== "READY";
  }
});
$("step").addEventListener("click", async () => {
  if (actionInFlight) return;
  actionInFlight = true;
  const previousInference = snapshot?.inference_count || 0;
  try {
    render(await api("/api/step", {frames: 10}));
    log(snapshot.inference_count > previousInference ? `Replanned from frame ${snapshot.cursor}` : `Advanced to frame ${snapshot.cursor}`, "ok");
  } catch (error) { log(error.message, "warn"); }
  finally { actionInFlight = false; }
});
$("run").addEventListener("click", async () => {
  if (executionTargetInput.value === "robot") {
    await robotCommand("/api/robot/play", {playing: !robotBridgePlaying}, robotBridgePlaying ? "Reference publishing stopped; robot low-level play is unchanged" : "Reference publishing enabled; press 'r' on the robot launcher to start tracking");
  } else {
    await setPlayback(!snapshot?.playing);
  }
});
$("reset").addEventListener("click", async () => {
  if (actionInFlight) return;
  actionInFlight = true;
  try {
    if (executionTargetInput.value === "robot") {
      await robotCommand("/api/robot/reset", {}, "Robot bridge reset; press 'r' again to resume tracking");
    } else {
      render(await api("/api/reset", {})); log("Local playback reset", "ok");
    }
  }
  catch (error) { log(error.message, "warn"); }
  finally { actionInFlight = false; }
});
$("robot-bridge-connect").addEventListener("click", async () => {
  const url = $("robot-bridge-url").value.trim();
  try {
    updateRobotBridge(await api("/api/robot/config", {url}));
    log(url ? `Robot bridge connected through ${url}` : "Robot bridge disconnected", "ok");
    await refreshRobotBridge();
  } catch (error) {
    log(error.message, "warn");
    await refreshRobotBridge();
  }
});
$('execution-target').addEventListener('change', () => {
  updateTargetPresentation();
  if (executionTargetInput.value === 'robot') {
    log("Robot target selected: bridge publishes references; press 'r' in t2_eqd_robot_launcher to enter tracking", "warn");
    renderRobotMirror();
    refreshRobotBridge();
  } else {
    log("Local target selected: web rollout is MuJoCo-only", "ok");
  }
});
$("clear-log").addEventListener("click", () => { $("event-log").innerHTML = ""; });
updateSchedulePresentation(); updateTargetPresentation(); refreshFrame(); refreshRobotBridge();
const frameTimer = setInterval(refreshFrame, 1000 / UI_REFRESH_HZ);
const robotBridgeTimer = setInterval(refreshRobotBridge, 2000);
