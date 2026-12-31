const POLL_MS = 150;
const EVENT_RETENTION = 1200;
const SVG_NS = "http://www.w3.org/2000/svg";

const STEPS = [
  { title: "接收任务", status: "任务已提交" },
  { title: "拆解指令", status: "指令分析中" },
  { title: "停稳观测", status: "等待停稳观测" },
  { title: "VLM 决策", status: "VLM 决策中" },
  { title: "路径执行", status: "SCAN 执行中" },
  { title: "子任务验证", status: "子任务验证中" },
  { title: "任务完成", status: "任务完成" },
];

const IMAGE_DEFS = {
  panorama: {
    image: "panorama-image",
    status: "panorama-status",
    dot: "panorama-dot",
    placeholder: "panorama-placeholder",
    overlay: "panorama_overlay",
    raw: "panorama_raw",
    freshText: "实时",
    staleText: "延迟",
  },
  front: {
    image: "front-image",
    status: "front-status",
    dot: "front-dot",
    placeholder: "front-placeholder",
    overlay: "front_overlay",
    raw: "front_raw",
    freshText: "实时",
    staleText: "延迟",
  },
  geometric: {
    image: "geometric-image",
    status: "geometric-status",
    dot: "geometric-dot",
    placeholder: "geometric-placeholder",
    source: "geometric_map",
    mapKey: "geometric",
    mapOverlay: "geometric-overlay",
    freshText: "已更新",
    staleText: "静止",
  },
  topology: {
    image: "topology-image",
    status: "topology-status",
    dot: "topology-dot",
    placeholder: "topology-placeholder",
    source: "topology_overlay",
    freshText: "已更新",
    staleText: "延迟",
  },
};

const PHASE_STEPS = {
  mission_start: 0,
  decomposition_requested: 1,
  instruction_decomposed: 1,
  decomposition_failed: 1,
  waiting_still: 2,
  observation_unavailable: 2,
  selecting: 3,
  planning_cycle_started: 3,
  vlm_request: 3,
  vlm_response: 3,
  decision_result: 3,
  selection_rejected: 3,
  query_result: 3,
  vlm_request_error: 3,
  postprocessing_error: 3,
  goal_published: 4,
  route_waypoint_published: 4,
  waiting_motion: 4,
  waiting_stop: 4,
  subtask_verification_requested: 5,
  subtask_verification_result: 5,
  verifying_subtask: 5,
  mission_complete: 6,
  mission_finished: 6,
};

const VLM_OUTPUT_PHASES = new Set([
  "instruction_decomposed",
  "decomposition_failed",
  "decision_result",
  "selection_rejected",
  "vlm_request_error",
  "postprocessing_error",
  "observation_unavailable",
]);

const STATUS_LABELS = {
  accepted: "已通过",
  executable: "已通过校验",
  published: "已发送执行",
  completed: "已完成",
  model_response: "模型已响应",
  requesting_correction: "等待模型修正",
  not_executable: "未产生可执行动作",
  rejected: "未通过校验",
  failed: "执行异常",
  cancelled: "已结束",
  retryable: "等待重试",
};

const ROUTE_LABELS = {
  geometric: "几何点",
  panorama_road: "几何点（全景道路映射）",
  panorama: "候选点",
  candidate: "候选点",
  frontier: "前沿点",
};

const client = {
  afterSeq: 0,
  events: new Map(),
  snapshot: null,
  connected: false,
  polling: false,
  pollTimer: null,
  actionPending: false,
  cancelPending: false,
  pendingInstruction: "",
  lastInstruction: "",
  imageChoice: {},
  imageSequence: {},
  imageLayers: {},
  failedImages: new Set(),
  renderQueued: false,
};

const $ = id => document.getElementById(id);

function setText(id, value) {
  const node = typeof id === "string" ? $(id) : id;
  if (!node) return;
  const text = value == null ? "" : String(value);
  if (node.textContent !== text) node.textContent = text;
}

function setClass(node, name) {
  if (!node) return;
  for (const value of [...node.classList]) {
    if (value !== "status-pill" && value !== "task-pill"
      && value !== "severity-pill"
      && value !== "composer-message" && value !== "live-dot") {
      node.classList.remove(value);
    }
  }
  if (name) node.classList.add(name);
}

function finiteNumber(value) {
  if (value === null || value === undefined || value === "") return null;
  const number = Number(value);
  return Number.isFinite(number) ? number : null;
}

function normalizeText(value) {
  return String(value || "").replace(/\s+/g, " ").trim();
}

function formatClock(timestamp) {
  const value = finiteNumber(timestamp);
  if (value === null) return "";
  const date = new Date(value * 1000);
  return date.toLocaleTimeString("zh-CN", {
    hour12: false,
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

function updateClock() {
  const now = new Date();
  setText("clock", now.toLocaleTimeString("zh-CN", {
    hour12: false,
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  }));
}

function sortedEvents() {
  return [...client.events.values()].sort(
    (left, right) => Number(left.seq || 0) - Number(right.seq || 0),
  );
}

function eventInstruction(event) {
  if (!event || typeof event !== "object") return "";
  const data = event.details && event.details.data;
  return normalizeText(
    event.instruction
    || (event.decision && event.decision.instruction)
    || (event.details && event.details.instruction)
    || (data && data.instruction),
  );
}

function latestEventInstruction(events) {
  for (let index = events.length - 1; index >= 0; index -= 1) {
    const instruction = eventInstruction(events[index]);
    if (instruction) return instruction;
  }
  return "";
}

function snapshotInstruction(snapshot) {
  const navigation = (snapshot && snapshot.navigation) || {};
  const auto = navigation.auto_status || {};
  return normalizeText(
    navigation.instruction
    || auto.navigation_instruction
    || client.pendingInstruction
    || client.lastInstruction,
  );
}

function taskFloor(events, instruction) {
  if (!instruction) return 0;
  let floor = 0;
  for (const event of events) {
    if (eventInstruction(event) !== instruction) continue;
    const isStart = (
      event.phase === "mission_start"
      || event.phase === "decomposition_requested"
      || (
        event.kind === "command"
        && event.details
        && event.details.action === "mission_start"
      )
    );
    if (isStart) floor = Math.max(floor, Number(event.seq || 0));
  }
  return floor;
}

function eventsForTask(snapshot) {
  const events = sortedEvents();
  const instruction = snapshotInstruction(snapshot);
  const floor = taskFloor(events, instruction);
  if (!floor) {
    if (!instruction) return events;
    return events.filter(
      event => !eventInstruction(event)
        || eventInstruction(event) === instruction,
    );
  }
  return events.filter(event => Number(event.seq || 0) >= floor);
}

function latestBy(events, predicate) {
  for (let index = events.length - 1; index >= 0; index -= 1) {
    if (predicate(events[index])) return events[index];
  }
  return null;
}

function phaseStep(phase) {
  return Object.prototype.hasOwnProperty.call(PHASE_STEPS, phase)
    ? PHASE_STEPS[phase]
    : null;
}

function isCancellationEvent(event) {
  if (!event) return false;
  if (event.phase === "cancelled" || event.status === "cancelled") {
    return true;
  }
  return Boolean(
    event.decision
    && event.decision.task_cancelled,
  );
}

function phaseFromEvent(event) {
  if (!event || !event.phase) return "";
  const normalized = String(event.phase);
  if (PHASE_STEPS[normalized] !== undefined) {
    if (normalized === "mission_finished"
      && event.status !== "completed") {
      return "";
    }
    return normalized;
  }
  return "";
}

function lastProgressStep(events) {
  for (let index = events.length - 1; index >= 0; index -= 1) {
    const step = phaseStep(phaseFromEvent(events[index]));
    if (step !== null) return step;
  }
  return null;
}

function computeProgress(snapshot, taskEvents) {
  const navigation = (snapshot && snapshot.navigation) || {};
  const auto = navigation.auto_status || {};
  const latest = taskEvents.length
    ? taskEvents[taskEvents.length - 1]
    : null;
  const active = Boolean(
    navigation.health === "running"
    || auto.auto_active,
  );
  const tasks = navigation.instruction_tasks || {};
  const tasksBusy = Boolean(tasks.busy);
  const phase = String(navigation.phase || auto.auto_phase || "idle");
  const instruction = snapshotInstruction(snapshot);
  const completed = Boolean(
    navigation.health === "completed"
    || auto.mission_complete
    || (latest && latest.phase === "mission_complete")
    || (
      latest
      && latest.phase === "mission_finished"
      && latest.status === "completed"
    ),
  );
  const cancelled = !completed && !active && (
    isCancellationEvent(latest)
    || (
      navigation.health === "idle"
      && instruction
      && /结束当前任务|当前任务已结束/.test(
        String(navigation.message || auto.auto_message || ""),
      )
    )
  );
  const failed = !completed && !active && !cancelled && Boolean(
    latest && latest.severity === "error",
  );

  let currentStep = null;
  if (completed) {
    currentStep = 6;
  } else if (cancelled) {
    currentStep = null;
  } else if (active) {
    if (phaseStep(phase) !== null) {
      currentStep = phaseStep(phase);
    } else {
      currentStep = lastProgressStep(taskEvents);
    }
  } else if (tasksBusy || /^decomposition_/.test(
    String(latest && latest.phase || ""),
  )) {
    currentStep = 1;
  } else if (failed) {
    currentStep = lastProgressStep(taskEvents);
    if (currentStep === 6) currentStep = 3;
  } else if (client.pendingInstruction) {
    currentStep = 0;
  } else {
    currentStep = lastProgressStep(taskEvents);
  }

  if (currentStep === null && instruction && !cancelled && !failed) {
    currentStep = 0;
  }

  return {
    active,
    tasksBusy,
    phase,
    instruction,
    latest,
    completed,
    cancelled,
    failed,
    currentStep,
  };
}

function renderConnection(progress) {
  const pill = $("connection-pill");
  pill.classList.toggle("online", client.connected);
  setText(pill, client.connected ? "已连接" : "连接中断");

  const taskPill = $("task-pill");
  let statusClass = "";
  let statusText = "等待任务";
  if (progress.completed) {
    statusClass = "complete";
    statusText = "任务完成";
  } else if (progress.active || progress.tasksBusy) {
    statusClass = "running";
    statusText = progress.currentStep === null
      ? "正在执行"
      : STEPS[progress.currentStep].status;
  } else if (progress.cancelled) {
    statusText = "任务已结束";
  } else if (progress.failed) {
    statusClass = "failed";
    statusText = "执行异常";
  }
  setClass(taskPill, statusClass);
  setText(taskPill, statusText);
}

function renderBattery(snapshot) {
  const pill = $("battery-pill");
  const fill = $("battery-fill");
  const battery = (
    snapshot
    && snapshot.interaction
    && snapshot.interaction.battery
  ) || {};
  const rawPercent = finiteNumber(battery.percent);
  const hasReading = rawPercent !== null;
  const percent = hasReading
    ? Math.max(0, Math.min(100, rawPercent))
    : 0;
  const available = Boolean(
    client.connected
    && battery.available === true
    && hasReading,
  );

  let state = "offline";
  let description = "尚未收到机械狗电量数据";
  if (available) {
    state = percent < 15
      ? "critical"
      : (percent < 30 ? "warning" : "good");
    description = `机械狗电量 ${Math.round(percent)}%`;
  } else if (hasReading) {
    state = "stale";
    description = `机械狗电量 ${Math.round(percent)}%，数据已过期`;
  } else if (!client.connected) {
    description = "连接中断，暂时无法获取机械狗电量";
  }

  pill.classList.remove("good", "warning", "critical", "stale", "offline");
  pill.classList.add(state);
  fill.style.width = hasReading ? `${percent}%` : "0%";
  setText("battery-value", hasReading ? `${Math.round(percent)}%` : "--%");
  pill.title = description;
  pill.setAttribute("aria-label", description);
}

function renderWorkflow(progress, taskEvents) {
  const seenSteps = new Set();
  for (const event of taskEvents) {
    const step = phaseStep(phaseFromEvent(event));
    if (step !== null) seenSteps.add(step);
  }
  const furthestSeen = seenSteps.size ? Math.max(...seenSteps) : null;
  const nodes = document.querySelectorAll("#mission-steps li[data-step]");

  for (const node of nodes) {
    const step = Number(node.dataset.step);
    const current = progress.currentStep === step;
    let visited = false;
    if (progress.completed) {
      visited = true;
    } else if (progress.currentStep !== null) {
      visited = step < progress.currentStep;
    } else if (progress.cancelled && furthestSeen !== null) {
      visited = step <= furthestSeen;
    }
    node.classList.toggle("current", current);
    node.classList.toggle("visited", visited && !current);
    node.classList.toggle(
      "success",
      current && progress.completed,
    );
    node.classList.toggle(
      "failed",
      current && progress.failed,
    );
    if (current) {
      node.setAttribute("aria-current", "step");
    } else {
      node.removeAttribute("aria-current");
    }
  }
}

function renderTaskState(snapshot, taskEvents) {
  const progress = computeProgress(snapshot, taskEvents);
  renderWorkflow(progress, taskEvents);
  renderConnection(progress);
  renderBattery(snapshot);
  renderDecisionInput(snapshot, progress);
  renderDecisionOutput(snapshot, taskEvents, progress);
  renderControls(progress);
}

function renderDecisionInput(snapshot, progress) {
  const navigation = (snapshot && snapshot.navigation) || {};
  const auto = navigation.auto_status || {};
  setText(
    "decision-input-instruction",
    progress.instruction || "尚未开始任务",
  );

  const context = [];
  const cycle = finiteNumber(navigation.cycle);
  if (cycle !== null && cycle > 0) context.push(`第 ${cycle} 轮`);
  if (progress.currentStep !== null) {
    context.push(STEPS[progress.currentStep].title);
  }
  const subtasks = navigation.instruction_tasks || {};
  const subtaskList = Array.isArray(subtasks.subtasks)
    ? subtasks.subtasks
    : [];
  const subtaskIndex = finiteNumber(
    auto.subtask_index !== undefined
      ? auto.subtask_index
      : auto.subtaskIndex,
  );
  if (
    subtaskList.length
    && subtaskIndex !== null
    && subtaskIndex >= 0
    && subtaskIndex < subtaskList.length
  ) {
    context.push(`子任务 ${subtaskIndex + 1}/${subtaskList.length}`);
    const subtask = subtaskList[subtaskIndex];
    const label = subtask && (
      subtask.task || subtask.description || subtask.title
    );
    if (label) context.push(normalizeText(label));
  } else if (auto.current_subtask) {
    context.push(normalizeText(auto.current_subtask));
  }
  setText(
    "decision-input-context",
    context.length ? context.join(" · ") : "等待自主导航",
  );

  const images = (snapshot && snapshot.images) || {};
  const imageState = (keys) => {
    let best = null;
    for (const key of keys) {
      const meta = images[key];
      if (!meta || !meta.available) continue;
      if (!best || Number(meta.sequence || 0) > Number(best.sequence || 0)) {
        best = meta;
      }
    }
    if (!best) return "offline";
    return best.fresh ? "live" : "stale";
  };
  const sourceItems = [
    {
      text: "全景相机 · 360° / 道路标记",
      state: imageState(["panorama_overlay", "panorama_raw"]),
    },
    {
      text: "前置相机 · 当前近景",
      state: imageState(["front_overlay", "front_raw"]),
    },
    {
      text: "几何全局 BEV · 道路 / P候选 / F前沿",
      state: imageState(["geometric_map"]),
    },
    {
      text: "任务上下文 · 指令 / 空间记忆",
      state: progress.instruction ? "live" : "context",
      context: true,
    },
  ];

  const list = $("decision-input-sources");
  const desired = sourceItems.map(item => (
    `${item.context ? "context" : item.state}|${item.text}`
  ));
  if (list.dataset.signature !== desired.join("||")) {
    const fragment = document.createDocumentFragment();
    for (const item of sourceItems) {
      const badge = document.createElement("span");
      badge.className = "source-badge";
      if (item.context) {
        badge.classList.add("context");
      } else if (item.state === "stale") {
        badge.classList.add("stale");
      } else if (item.state === "offline") {
        badge.classList.add("offline");
      }
      badge.textContent = item.text;
      fragment.append(badge);
    }
    list.replaceChildren(fragment);
    list.dataset.signature = desired.join("||");
  }
}

function severityLabel(value) {
  return {
    success: "成功",
    warning: "需关注",
    error: "异常",
    info: "信息",
  }[value] || "信息";
}

function statusLabel(event) {
  if (!event) return "";
  if (event.accepted === true) return "已通过";
  if (event.accepted === false) {
    return STATUS_LABELS[event.status] || "未通过";
  }
  return STATUS_LABELS[event.status] || "";
}

function outputKind(event) {
  if (event.kind === "reasoning") return "VLM 模型返回";
  if (event.phase === "instruction_decomposed") return "指令拆解决策";
  if (event.phase === "decision_result") return "VLM 判断与选点";
  if (event.phase === "selection_rejected") return "选点待修正";
  if (event.phase && event.phase.endsWith("error")) return "请求异常";
  return "VLM 本轮判断";
}

function parsedDecision(event) {
  if (!event) return {};
  if (event.decision && typeof event.decision === "object") {
    return event.decision;
  }
  return {};
}

function formatRawOutput(event) {
  if (!event) return "";
  const finalContent = normalizeText(event.final_content);
  if (finalContent) {
    try {
      return JSON.stringify(JSON.parse(finalContent), null, 2);
    } catch (_error) {
      return String(event.final_content);
    }
  }
  if (event.decision && typeof event.decision === "object") {
    try {
      return JSON.stringify(event.decision, null, 2);
    } catch (_error) {
      return String(event.decision);
    }
  }
  return event.message || "";
}

function formatPoint(point, size, precision) {
  if (!Array.isArray(point) || point.length < 2) return "";
  const values = point.slice(0, size || 3)
    .map(finiteNumber)
    .filter(value => value !== null);
  if (values.length < 2) return "";
  return `[${values.map(value => value.toFixed(precision)).join(", ")}]`;
}

function candidateLabel(value, prefix) {
  const compact = normalizeText(value)
    .toUpperCase()
    .replace(/^#/, "")
    .replace(/\s+/g, "");
  if (!compact) return "";
  const match = compact.match(/(\d+)$/);
  if (!match) return compact;
  if (/^[FP]/.test(compact)) return compact;
  return `${prefix}${match[1]}`;
}

function decisionChoiceType(decision) {
  const action = String(decision.action || "").trim().toLowerCase();
  if (decision.mission_complete || action === "stop") return "无需再选点";
  if (action === "rotate") return "原地旋转";
  if (action === "backup") return "后退";
  const route = String(decision.route_source || "").trim().toLowerCase();
  return ROUTE_LABELS[route] || (route ? route : "未选点");
}

function decisionChoicePoint(decision) {
  const action = String(decision.action || "").trim().toLowerCase();
  if (decision.mission_complete || action === "stop") return "已到达目标";
  if (action === "rotate") {
    const angle = finiteNumber(decision.rotate_deg);
    const direction = String(decision.direction || "").toLowerCase();
    const side = direction.includes("right") ? "右转" : "左转";
    return angle === null
      ? `${side}调整视角`
      : `${side} ${Math.abs(angle).toFixed(0)}°`;
  }
  if (action === "backup") {
    const distance = finiteNumber(decision.backup_distance_m);
    return distance === null ? "后退" : `后退 ${distance.toFixed(2)} m`;
  }

  const route = String(decision.route_source || "").trim().toLowerCase();
  const parts = [];
  if (decision.candidate_id !== undefined && decision.candidate_id !== null) {
    parts.push(candidateLabel(
      decision.candidate_id,
      route === "frontier" ? "F" : "P",
    ));
  }
  const geometric = [
    decision.geometric_x,
    decision.geometric_y,
  ];
  const geometricText = formatPoint(geometric, 2, 2);
  if (geometricText) parts.push(`几何图 ${geometricText}`);
  const panoramaNormalized = (
    Array.isArray(decision.panorama_pixel_normalized)
      ? decision.panorama_pixel_normalized
      : [decision.panorama_x, decision.panorama_y]
  );
  const panoramaText = formatPoint(panoramaNormalized, 2, 2);
  if (panoramaText && route === "panorama_road") {
    parts.push(`全景 ${panoramaText}`);
  }
  const worldText = formatPoint(decision.target_xyz, 2, 2);
  if (worldText) parts.push(`世界 ${worldText} m`);
  return parts.length ? parts.join(" · ") : "-";
}

function decisionJudgment(event, decision) {
  if (event.phase === "instruction_decomposed") {
    return normalizeText(event.message) || "已完成指令拆解";
  }
  if (event.phase === "vlm_request_error") return "VLM 请求失败";
  if (event.phase === "postprocessing_error") return "决策后处理失败";
  if (event.phase === "selection_rejected") return "选点未通过安全检查";

  const action = String(decision.action || "").trim().toLowerCase();
  if (decision.mission_complete || action === "stop") {
    return "已到达目标，任务完成";
  }
  if (action === "rotate") return "当前方向不可直接前进，需要调整视角";
  if (action === "backup") return "前方受阻，需要后退恢复通行空间";
  if (decision.detected_target && typeof decision.detected_target === "object") {
    return "已发现目标，前往安全观察位置";
  }

  const route = String(decision.route_source || "").trim().toLowerCase();
  if (
    route === "frontier"
    || decision.target_visible_in_panorama === false
    || decision.selection_kind === "exploration"
  ) {
    return "当前区域未发现目标，继续探索未知区域";
  }
  if (route) return "选择安全路径继续执行任务";
  return normalizeText(event.message) || "完成本轮判断";
}

function decisionReason(event, decision) {
  return normalizeText(
    decision.reason
    || decision.message
    || decision.error
    || event.message
    || event.error_code
    || "模型未提供理由",
  );
}

function currentOutputEvent(taskEvents) {
  return latestBy(taskEvents, event => (
    !isCancellationEvent(event)
    && (
      event.kind === "reasoning"
      || (
      event.kind === "decision"
      && VLM_OUTPUT_PHASES.has(event.phase)
      )
    )
  ));
}

function renderDecisionOutput(snapshot, taskEvents, progress) {
  const navigation = (snapshot && snapshot.navigation) || {};
  const output = currentOutputEvent(taskEvents);
  const currentCycle = finiteNumber(navigation.cycle);
  const outputCycle = output ? finiteNumber(output.cycle) : null;
  const waitingForNewCycle = Boolean(
    progress.active
    && output
    && currentCycle !== null
    && outputCycle !== null
    && currentCycle > outputCycle,
  );

  const empty = $("decision-empty");
  const content = $("decision-content");
  if (!output || waitingForNewCycle) {
    content.hidden = true;
    empty.hidden = false;
    const strong = empty.querySelector("strong");
    const copy = empty.querySelector("span:last-child");
    if (waitingForNewCycle) {
      setText(strong, `第 ${currentCycle} 轮等待 VLM 输出`);
      setText(
        copy,
        "机械狗停稳且观测同步后，VLM 的输入判断和决策结果会显示在这里。",
      );
    } else if (progress.cancelled) {
      setText(strong, "本轮任务没有新的 VLM 输出");
      setText(copy, "可以提交新的自然语言指令重新开始。");
    } else {
      setText(strong, "尚未收到 VLM 输出");
      setText(
        copy,
        "开始自主导航后，本轮判断、选点类型、位置和理由会显示在这里。",
      );
    }
    setText("decision-meta", currentCycle ? `第 ${currentCycle} 轮` : "");
    return;
  }

  empty.hidden = true;
  content.hidden = false;

  const reasonEvent = latestBy(taskEvents, event => event.kind === "reasoning");
  let decision = parsedDecision(output);
  if (!Object.keys(decision).length && reasonEvent) {
    const reasonCycle = finiteNumber(reasonEvent.cycle);
    if (
      outputCycle === null
      || reasonCycle === null
      || outputCycle === reasonCycle
    ) {
      decision = parsedDecision(reasonEvent);
    }
  }

  const severity = ["info", "success", "warning", "error"].includes(
    output.severity,
  ) ? output.severity : "info";
  const status = statusLabel(output);

  setText("decision-output-kind", outputKind(output));
  setText("decision-judgment", decisionJudgment(output, decision));
  setText("decision-choice-type", decisionChoiceType(decision));
  setText("decision-choice-point", decisionChoicePoint(decision));
  setText("decision-reason", decisionReason(output, decision));

  const raw = formatRawOutput(output);
  const rawBlock = $("decision-output-block");
  rawBlock.hidden = !raw;
  setText("decision-output", raw);

  const severityNode = $("decision-severity");
  setClass(severityNode, severity === "info" ? "" : severity);
  setText(severityNode, severityLabel(severity));

  const meta = [];
  const cycle = Number.isFinite(Number(output.cycle))
    ? `第 ${Number(output.cycle)} 轮`
    : "";
  if (cycle) meta.push(cycle);
  const attempt = finiteNumber(output.attempt);
  if (attempt !== null && attempt > 0) meta.push(`尝试 ${attempt}`);
  if (status) meta.push(status);
  const time = formatClock(output.timestamp);
  if (time) meta.push(time);
  setText("decision-meta", meta.join(" · "));
}

function renderControls(progress) {
  const start = $("start-navigation");
  const end = $("end-task");
  const starting = Boolean(
    client.pendingInstruction
    && !progress.cancelled
    && !progress.completed
    && !progress.failed,
  );
  const busy = progress.active || progress.tasksBusy || starting;
  start.disabled = client.actionPending || busy;
  end.disabled = client.actionPending
    || client.cancelPending
    || (!progress.active && !progress.tasksBusy && !starting);
}

function chooseImage(def, images) {
  if (def.source) {
    const meta = images[def.source];
    return meta && meta.available ? { key: def.source, meta } : null;
  }
  const choices = [def.overlay, def.raw];
  for (const key of choices) {
    const meta = images[key];
    if (
      meta
      && meta.available
      && meta.fresh
      && !client.failedImages.has(`${key}:${meta.sequence}`)
    ) {
      return { key, meta };
    }
  }
  for (const key of choices) {
    const meta = images[key];
    if (
      meta
      && meta.available
      && !client.failedImages.has(`${key}:${meta.sequence}`)
    ) {
      return { key, meta };
    }
  }
  return null;
}

function activeImageLayer(name) {
  const layers = client.imageLayers[name];
  if (!layers) return $(IMAGE_DEFS[name].image);
  return layers.active;
}

function renderImages(snapshot) {
  const images = (snapshot && snapshot.images) || {};
  for (const [name, def] of Object.entries(IMAGE_DEFS)) {
    const layers = client.imageLayers[name];
    const activeLayer = activeImageLayer(name);
    const status = $(def.status);
    const dot = $(def.dot);
    const chosen = chooseImage(def, images);

    if (!chosen) {
      dot.className = "live-dot offline";
      setText(status, "离线");
      client.imageChoice[name] = "";
      client.imageSequence[name] = 0;
      continue;
    }

    const fresh = Boolean(chosen.meta.fresh);
    dot.className = `live-dot ${fresh ? "live" : "stale"}`;
    const age = finiteNumber(chosen.meta.age_s);
    const ageText = age === null
      ? ""
      : (age < 10 ? age.toFixed(1) : Math.round(age));
    setText(
      status,
      `${fresh ? def.freshText : def.staleText}${ageText ? ` · ${ageText}s` : ""}`,
    );

    const sequence = Number(chosen.meta.sequence || 0);
    const changed = (
      client.imageChoice[name] !== chosen.key
      || client.imageSequence[name] !== sequence
    );
    if (changed) {
      client.imageChoice[name] = chosen.key;
      client.imageSequence[name] = sequence;
      const hasActiveFrame = layers.active.classList.contains("active-frame");
      const incoming = hasActiveFrame
        ? (layers.active === layers.a ? layers.b : layers.a)
        : layers.active;
      incoming.classList.remove("loaded", "active-frame");
      incoming.dataset.imageKey = chosen.key;
      incoming.dataset.imageSequence = String(sequence);
      incoming.src = `/api/image/${encodeURIComponent(chosen.key)}?v=${sequence}`;
    }
  }
}

function renderTopologySummary(snapshot) {
  const metrics = $("topology-metrics");
  if (!metrics) return;
  const topology = (snapshot && snapshot.topology) || {};
  if (!topology.available) {
    metrics.hidden = true;
    metrics.className = "topology-metrics";
    return;
  }
  const summary = topology.summary || {};
  const counts = summary.counts || {};
  const plan = topology.target_plan || topology.exploration_plan || {};
  const verification = (
    topology.target_plan
      ? topology.target_verification
      : topology.exploration_verification
  ) || null;
  const fallback = topology.fallback_plan || {};
  const fallbackSelected = fallback.selected || null;
  const route = Array.isArray(plan.route) ? plan.route : [];
  let routeText = route.length
    ? route.map(item => item.kind || item.node_id || "node").join(" → ")
    : (plan.status || "等待可行区域");
  if (!route.length && fallbackSelected) {
    routeText = `安全前沿 ${fallbackSelected.id || "F#"} 可用`;
  }
  const current = summary.current_region_id
    ? `当前位置 ${summary.current_region_id}`
    : "当前位置未知";
  const verificationText = fallbackSelected && fallbackSelected.verified
    ? "安全前沿 A* 已验证"
    : verification
    ? (verification.valid ? "A* 已验证" : "A* 未通过")
    : "尚未验证";

  setText(
    "topology-counts",
    `房间 ${Number(counts.rooms || 0)} · 走廊 ${Number(counts.corridors || 0)}`
      + ` · 门 ${Number(counts.portals || 0)} · 物体 ${Number(counts.objects || 0)}`,
  );
  setText(
    "topology-route",
    `${topology.fresh ? current : "拓扑延迟"} · ${routeText} · ${verificationText}`,
  );
  metrics.hidden = false;
  metrics.className = "topology-metrics";
  if (
    (verification && verification.valid)
    || (fallbackSelected && fallbackSelected.verified)
  ) {
    metrics.classList.add("verified");
  } else if (verification && !verification.valid) {
    metrics.classList.add("rejected");
  }
}

function svgNode(tag, className, attributes) {
  const node = document.createElementNS(SVG_NS, tag);
  if (className) node.setAttribute("class", className);
  for (const [key, value] of Object.entries(attributes || {})) {
    node.setAttribute(key, String(value));
  }
  return node;
}

function worldToPixel(projection, imageWidth, imageHeight, x, y) {
  const centerX = finiteNumber(projection.center_x);
  const centerY = finiteNumber(projection.center_y);
  const range = finiteNumber(projection.view_range_m);
  const rect = projection.map_rect;
  const sourceSize = finiteNumber(projection.size);
  if (
    centerX === null
    || centerY === null
    || range === null
    || range <= 0
    || !Array.isArray(rect)
    || rect.length < 4
    || sourceSize === null
    || sourceSize <= 0
  ) {
    return null;
  }
  const normX = 0.5 + (x - centerX) / range;
  const normY = 0.5 - (y - centerY) / range;
  if (normX < 0 || normX > 1 || normY < 0 || normY > 1) return null;
  const scaleX = imageWidth / sourceSize;
  const scaleY = imageHeight / sourceSize;
  return {
    x: (Number(rect[0]) + normX * Number(rect[2])) * scaleX,
    y: (Number(rect[1]) + normY * Number(rect[3])) * scaleY,
  };
}

function latestTargetWorld(taskEvents, snapshot) {
  const interaction = (snapshot && snapshot.interaction) || {};
  const target = interaction.bev && interaction.bev.target;
  if (target) {
    const x = finiteNumber(target.world_x);
    const y = finiteNumber(target.world_y);
    if (x !== null && y !== null) return [x, y];
  }
  for (let index = taskEvents.length - 1; index >= 0; index -= 1) {
    const event = taskEvents[index];
    const decision = event.decision && typeof event.decision === "object"
      ? event.decision
      : {};
    const xyz = decision.target_xyz || decision.target;
    if (!Array.isArray(xyz) || xyz.length < 2) continue;
    const x = finiteNumber(xyz[0]);
    const y = finiteNumber(xyz[1]);
    if (x !== null && y !== null) return [x, y];
  }
  return null;
}

function appendPolyline(parent, points, className) {
  if (points.length < 2) return;
  const value = points.map(point => (
    `${point.x.toFixed(2)},${point.y.toFixed(2)}`
  )).join(" ");
  parent.append(svgNode("polyline", className, { points: value }));
}

function appendRobot(parent, point, yaw) {
  const angle = finiteNumber(yaw);
  const rotation = angle === null ? 0 : -angle * 180 / Math.PI;
  const group = svgNode("g", "overlay-robot", {
    transform: `translate(${point.x.toFixed(2)} ${point.y.toFixed(2)}) rotate(${rotation.toFixed(1)})`,
  });
  group.append(
    svgNode("circle", "overlay-robot-ring", { r: 17 }),
    svgNode("polygon", "overlay-robot-body", {
      points: "14,0 -10,-8 -6,0 -10,8",
    }),
    svgNode("polygon", "overlay-robot-heading", {
      points: "10,0 4,-2.5 4,2.5",
    }),
  );
  parent.append(group);
}

function renderMapOverlay(mapName, taskEvents, snapshot) {
  const def = IMAGE_DEFS[mapName];
  const img = activeImageLayer(mapName);
  const viewport = img.closest(".viewport");
  const overlay = $(def.mapOverlay);
  const maps = (
    snapshot
    && snapshot.interaction
    && snapshot.interaction.maps
  ) || {};
  const mapInfo = maps[def.mapKey];
  const projection = mapInfo && mapInfo.available
    ? mapInfo.projection
    : null;

  if (!projection || !img.classList.contains("active-frame")) {
    overlay.replaceChildren();
    return;
  }

  const imageMetaData = (
    snapshot
    && snapshot.images
    && snapshot.images[def.source]
  ) || {};
  const imageWidth = finiteNumber(imageMetaData.width)
    || finiteNumber(projection.size)
    || 768;
  const imageHeight = finiteNumber(imageMetaData.height)
    || finiteNumber(projection.size)
    || 768;
  const viewWidth = Math.max(1, viewport.clientWidth);
  const viewHeight = Math.max(1, viewport.clientHeight);
  const scale = Math.min(
    viewWidth / imageWidth,
    viewHeight / imageHeight,
  );
  const displayWidth = imageWidth * scale;
  const displayHeight = imageHeight * scale;
  const offsetX = (viewWidth - displayWidth) / 2;
  const offsetY = (viewHeight - displayHeight) / 2;
  overlay.setAttribute("viewBox", `0 0 ${viewWidth} ${viewHeight}`);
  overlay.setAttribute("preserveAspectRatio", "xMidYMid meet");
  const mapGroup = svgNode("g", "overlay-map-content", {
    transform: `translate(${offsetX.toFixed(2)} ${offsetY.toFixed(2)}) scale(${scale.toFixed(6)})`,
  });
  overlay.replaceChildren(mapGroup);

  const interaction = (snapshot && snapshot.interaction) || {};
  const bev = interaction.bev || {};
  const pathPoints = [];
  for (const item of bev.path_world_xy || []) {
    if (!Array.isArray(item) || item.length < 2) continue;
    const x = finiteNumber(item[0]);
    const y = finiteNumber(item[1]);
    if (x === null || y === null) continue;
    const point = worldToPixel(
      projection,
      imageWidth,
      imageHeight,
      x,
      y,
    );
    if (point) pathPoints.push(point);
  }
  appendPolyline(mapGroup, pathPoints, "overlay-shadow");
  appendPolyline(mapGroup, pathPoints, "overlay-path");

  const navigation = bev.navigation || {};
  const routeSource = navigation.active
    ? navigation.route
    : bev.waypoints_world_xy;
  const routePoints = [];
  for (const item of routeSource || []) {
    if (!Array.isArray(item) || item.length < 2) continue;
    const x = finiteNumber(item[0]);
    const y = finiteNumber(item[1]);
    if (x === null || y === null) continue;
    const point = worldToPixel(
      projection,
      imageWidth,
      imageHeight,
      x,
      y,
    );
    if (point) routePoints.push(point);
  }
  appendPolyline(mapGroup, routePoints, "overlay-shadow");
  appendPolyline(mapGroup, routePoints, "overlay-route");
  for (const point of routePoints) {
    mapGroup.append(svgNode("circle", "overlay-waypoint", {
      cx: point.x.toFixed(2),
      cy: point.y.toFixed(2),
      r: 5,
    }));
  }

  const target = latestTargetWorld(taskEvents, snapshot);
  if (target) {
    const point = worldToPixel(
      projection,
      imageWidth,
      imageHeight,
      target[0],
      target[1],
    );
    if (point) {
      mapGroup.append(
        svgNode("circle", "overlay-target-ring", {
          cx: point.x.toFixed(2),
          cy: point.y.toFixed(2),
          r: 13,
        }),
        svgNode("circle", "overlay-target-core", {
          cx: point.x.toFixed(2),
          cy: point.y.toFixed(2),
          r: 4.5,
        }),
      );
    }
  }

  const mapRobotX = finiteNumber(projection.robot_x);
  const mapRobotY = finiteNumber(projection.robot_y);
  if (mapRobotX !== null && mapRobotY !== null) {
    const point = worldToPixel(
      projection,
      imageWidth,
      imageHeight,
      mapRobotX,
      mapRobotY,
    );
    if (point) appendRobot(mapGroup, point, projection.robot_yaw);
  }
}

function renderAll() {
  if (!client.snapshot) return;
  const snapshot = client.snapshot;
  const taskEvents = eventsForTask(snapshot);
  renderTaskState(snapshot, taskEvents);
  renderImages(snapshot);
  renderTopologySummary(snapshot);
  renderMapOverlay("geometric", taskEvents, snapshot);
}

function scheduleRender() {
  if (client.renderQueued) return;
  client.renderQueued = true;
  requestAnimationFrame(() => {
    client.renderQueued = false;
    renderAll();
  });
}

function pruneEvents() {
  if (client.events.size <= EVENT_RETENTION) return;
  const records = sortedEvents();
  const removeCount = records.length - EVENT_RETENTION;
  for (let index = 0; index < removeCount; index += 1) {
    client.events.delete(records[index].seq);
  }
}

function schedulePoll(delay) {
  clearTimeout(client.pollTimer);
  client.pollTimer = setTimeout(pollSnapshot, delay);
}

async function pollSnapshot() {
  if (client.polling) return;
  client.polling = true;
  const pollStarted = performance.now();
  try {
    const response = await fetch(
      `/api/snapshot?after_seq=${encodeURIComponent(client.afterSeq)}&limit=500`,
      { cache: "no-store" },
    );
    if (!response.ok) {
      throw new Error(`页面服务返回 ${response.status}`);
    }
    const snapshot = await response.json();
    client.snapshot = snapshot;
    client.connected = true;
    for (const event of snapshot.events || []) {
      if (event && event.seq !== undefined) {
        client.events.set(Number(event.seq), event);
      }
    }
    const nextSeq = finiteNumber(snapshot.next_seq);
    if (nextSeq !== null && nextSeq >= client.afterSeq) {
      client.afterSeq = nextSeq;
    }
    pruneEvents();

    const navigation = snapshot.navigation || {};
    const auto = navigation.auto_status || {};
    const taskEvents = eventsForTask(snapshot);
    const latestTaskEvent = taskEvents.length
      ? taskEvents[taskEvents.length - 1]
      : null;
    const instruction = normalizeText(
      navigation.instruction
      || auto.navigation_instruction
      || latestEventInstruction(sortedEvents()),
    );
    if (instruction) client.lastInstruction = instruction;
    if (
      !client.actionPending
      && client.pendingInstruction
      && instruction === client.pendingInstruction
      && (auto.auto_active || navigation.health === "running")
    ) {
      client.pendingInstruction = "";
    }
    if (client.cancelPending && !auto.auto_active) {
      client.cancelPending = false;
    }
    if (
      client.pendingInstruction
      && (
        navigation.health === "completed"
        || auto.mission_complete
        || isCancellationEvent(latestTaskEvent)
        || Boolean(latestTaskEvent && latestTaskEvent.severity === "error")
      )
    ) {
      client.pendingInstruction = "";
    }
    renderAll();
    schedulePoll(Math.max(20, POLL_MS - (performance.now() - pollStarted)));
  } catch (error) {
    client.connected = false;
    renderConnection(
      client.snapshot
        ? computeProgress(client.snapshot, eventsForTask(client.snapshot))
        : {
          active: false,
          tasksBusy: false,
          completed: false,
          cancelled: false,
          failed: false,
          currentStep: null,
        },
    );
    schedulePoll(1250);
  } finally {
    client.polling = false;
  }
}

function setComposerMessage(text, kind) {
  const node = $("navigation-message");
  setClass(node, kind || "");
  setText(node, text);
}

function showToast(text, kind) {
  const container = $("toast-container");
  const toast = document.createElement("div");
  toast.className = `toast ${kind || ""}`.trim();
  toast.textContent = text;
  container.append(toast);
  setTimeout(() => toast.remove(), 5200);
}

async function postAction(payload) {
  const response = await fetch("/api/action", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  let result = {};
  try {
    result = await response.json();
  } catch (_error) {
    result = {};
  }
  if (!response.ok) {
    throw new Error(result.error || `操作失败（${response.status}）`);
  }
  return result;
}

async function submitNavigation(event) {
  event.preventDefault();
  if (client.actionPending) return;
  const input = $("instruction-input");
  const instruction = normalizeText(input.value).slice(0, 240);
  if (!instruction) {
    setComposerMessage("请先输入自然语言导航指令。", "error");
    input.focus();
    return;
  }

  client.actionPending = true;
  client.pendingInstruction = instruction;
  setComposerMessage("正在提交自主导航任务…", "");
  renderControls({
    active: false,
    tasksBusy: true,
    completed: false,
    cancelled: false,
    instruction,
  });
  try {
    const result = await postAction({
      action: "mission_start",
      instruction,
    });
    client.lastInstruction = result.instruction || instruction;
    input.value = "";
    setComposerMessage(result.message || "自主导航任务已提交。", "success");
    showToast("自主导航任务已提交", "success");
    schedulePoll(0);
  } catch (error) {
    client.pendingInstruction = "";
    setComposerMessage(`提交失败：${error.message || error}`, "error");
    showToast(`提交失败：${error.message || error}`, "error");
    renderAll();
  } finally {
    client.actionPending = false;
  }
}

async function cancelNavigation() {
  if (client.actionPending) return;
  client.actionPending = true;
  client.cancelPending = true;
  setComposerMessage("正在结束当前任务…", "");
  renderControls({
    active: true,
    tasksBusy: false,
    completed: false,
    cancelled: false,
    instruction: client.lastInstruction,
  });
  try {
    const result = await postAction({ action: "task_cancel" });
    client.pendingInstruction = "";
    setComposerMessage(result.message || "当前任务已结束。", "");
    showToast("已结束当前任务", "success");
    schedulePoll(0);
  } catch (error) {
    client.cancelPending = false;
    setComposerMessage(`结束失败：${error.message || error}`, "error");
    showToast(`结束失败：${error.message || error}`, "error");
    renderAll();
  } finally {
    client.actionPending = false;
  }
}

function bindImageEvents() {
  for (const [name, def] of Object.entries(IMAGE_DEFS)) {
    const primary = $(def.image);
    const buffer = primary.cloneNode(false);
    buffer.removeAttribute("id");
    buffer.className = "frame-buffer";
    buffer.alt = "";
    buffer.setAttribute("aria-hidden", "true");
    primary.after(buffer);
    const viewport = primary.closest(".viewport");
    const layers = { a: primary, b: buffer, active: primary };
    client.imageLayers[name] = layers;

    const bindLayer = layer => {
      layer.addEventListener("load", () => {
        if (!layer.dataset.imageKey) return;
        layer.classList.add("loaded");
        if (layers.active !== layer) {
          layers.active.classList.remove("active-frame");
          layers.active = layer;
        }
        layer.classList.add("active-frame");
        viewport.classList.add("has-image");
        scheduleRender();
      });
      layer.addEventListener("error", () => {
        const marker = (
          `${layer.dataset.imageKey}:${layer.dataset.imageSequence}`
        );
        if (layer.dataset.imageKey) client.failedImages.add(marker);
        layer.classList.remove("loaded", "active-frame");
        if (layers.active === layer) {
          const other = layer === layers.a ? layers.b : layers.a;
          if (other.classList.contains("active-frame")) {
            layers.active = other;
          } else {
            viewport.classList.remove("has-image");
          }
        }
        scheduleRender();
      });
    };
    bindLayer(primary);
    bindLayer(buffer);
  }
}

function bindControls() {
  $("navigation-form").addEventListener("submit", submitNavigation);
  $("end-task").addEventListener("click", cancelNavigation);
  $("instruction-input").addEventListener("keydown", event => {
    if (
      event.key === "Enter"
      && !event.shiftKey
      && !event.isComposing
    ) {
      event.preventDefault();
      $("navigation-form").requestSubmit();
    }
  });
  for (const button of document.querySelectorAll(".quick-prompt")) {
    button.addEventListener("click", () => {
      const input = $("instruction-input");
      input.value = button.dataset.prompt || "";
      input.focus();
    });
  }
}

function init() {
  bindImageEvents();
  bindControls();
  updateClock();
  setInterval(updateClock, 1000);
  window.addEventListener("resize", scheduleRender, { passive: true });
  renderAll();
  pollSnapshot();
}

document.addEventListener("DOMContentLoaded", init, { once: true });
