/**
 * KineCF · 前端交互与零依赖 3D 骨架渲染引擎
 */

(() => {
  "use strict";

  const JOINT_LABELS_ZH = {
    pelvis: "骨盆",
    left_hip: "左髋",
    right_hip: "右髋",
    spine1: "下脊柱",
    left_knee: "左膝",
    right_knee: "右膝",
    spine2: "中脊柱",
    left_ankle: "左踝",
    right_ankle: "右踝",
    spine3: "上脊柱",
    left_foot: "左脚掌",
    right_foot: "右脚掌",
    neck: "颈部",
    left_collar: "左锁骨",
    right_collar: "右锁骨",
    head: "头部",
    left_shoulder: "左肩",
    right_shoulder: "右肩",
    left_elbow: "左肘",
    right_elbow: "右肘",
    left_wrist: "左腕",
    right_wrist: "右腕",
  };

  const INTERVENTION_LABELS = {
    joint_constraint: "关节受限",
    text_edit: "局部替换",
    swap_persona: "风格切换",
    trajectory_avoid: "路径避障",
  };

  function readThemeColors() {
    const cs = getComputedStyle(document.documentElement);
    const get = (name, fallback) => cs.getPropertyValue(name).trim() || fallback;
    return {
      bg: get("--canvas-bg", "#f4f6f9"),
      grid: get("--canvas-grid", "#dfe4ec"),
      axis: get("--canvas-axis", "#c4ccd8"),
      factual: get("--canvas-factual", "#1d4ed8"),
      cfBase: get("--canvas-cf", "#334155"),
      intervened: get("--canvas-intervened", "#c2410c"),
      obstacle: get("--canvas-obstacle", "#b91c1c"),
      shadow: get("--canvas-shadow", "rgba(17, 24, 39, 0.14)"),
      muted: get("--ink-muted", "#5b6472"),
    };
  }

  const {
    CAM_PRESETS,
    CAM_SHORTCUT_KEYS,
    getCameraBasis,
    createCameraFromPreset,
    syncCameraPivotFromForward,
    syncCameraPosFromOrbit,
    SkeletonViewport,
  } = window.KineViewer3D;

  const state = {
    view: "workbench",
    subtab: "joints",
    activeMode: "zeroshot_cascade",
    engineModes: [],
    personas: [],
    slots: [],
    sampleFiles: [],
    sampleMotions: [],
    result: null,
    imuPreview: null,
    frameIdx: 0,
    imuFrameIdx: 0,
    playing: true,
    speed: 1.0,
    overlayMode: false,
    showTrail: true,
    followPelvis: true,
    cameraPreset: "iso_fl",
    camera: createCameraFromPreset("iso_fl"),
    imuCamera: createCameraFromPreset("iso_fl"),
    keysDown: new Set(),
    lastPelvis: null,
    lastTick: 0,
    frameAccum: 0,
  };

  const els = {
    tabs: document.querySelectorAll(".nav-tab"),
    subtabs: document.querySelectorAll(".sub-tab"),
    panels: {
      workbench: document.getElementById("view-workbench"),
      imu: document.getElementById("view-imu"),
      slots: document.getElementById("view-slots"),
    },
    subpanels: {
      joints: document.getElementById("subpanel-joints"),
      physics: document.getElementById("subpanel-physics"),
      trace: document.getElementById("subpanel-trace"),
    },
    modeBadge: document.getElementById("global-mode-badge"),
    engineModeSelect: document.getElementById("engine-mode-select"),
    engineRouteHint: document.getElementById("engine-route-hint"),
    modesTbody: document.getElementById("modes-tbody"),
    personaSelect: document.getElementById("persona-select"),
    personaTraits: document.getElementById("persona-traits"),
    promptInput: document.getElementById("prompt-input"),
    durationInput: document.getElementById("duration-input"),
    seedInput: document.getElementById("seed-input"),
    ivKind: document.getElementById("iv-kind"),
    ivJoint: document.getElementById("iv-joint"),
    ivEditAction: document.getElementById("iv-edit-action"),
    ivTargetPersona: document.getElementById("iv-target-persona"),
    ivObsZ: document.getElementById("iv-obs-z"),
    ivObsR: document.getElementById("iv-obs-r"),
    ivStrength: document.getElementById("iv-strength"),
    ivStrengthVal: document.getElementById("iv-strength-val"),
    ivQuality: document.getElementById("iv-quality"),
    ivPanelJoint: document.getElementById("iv-panel-joint"),
    ivPanelEdit: document.getElementById("iv-panel-edit"),
    ivPanelSwap: document.getElementById("iv-panel-swap"),
    ivPanelObstacle: document.getElementById("iv-panel-obstacle"),
    ivPanelStrength: document.getElementById("iv-panel-strength"),
    btnRun: document.getElementById("btn-run"),
    btnResetCam: document.getElementById("btn-reset-cam"),
    btnExportNpy: document.getElementById("btn-export-npy"),
    btnExportJson: document.getElementById("btn-export-json"),
    btnModeSplit: document.getElementById("btn-mode-split"),
    btnModeOverlay: document.getElementById("btn-mode-overlay"),
    camPresetBtns: document.querySelectorAll(".cam-preset-btn"),
    chkTrail: document.getElementById("chk-trail"),
    chkFollow: document.getElementById("chk-follow"),
    viewportGrid: document.getElementById("viewport-grid"),
    leftVpTitle: document.getElementById("left-vp-title"),
    leftVpMeta: document.getElementById("left-vp-meta"),
    rightVpMeta: document.getElementById("right-vp-meta"),
    workbenchStatus: document.getElementById("workbench-status"),
    btnPrev: document.getElementById("btn-prev"),
    btnPlay: document.getElementById("btn-play"),
    iconPause: document.getElementById("icon-pause"),
    iconPlay: document.getElementById("icon-play"),
    btnStep: document.getElementById("btn-step"),
    frameSlider: document.getElementById("frame-slider"),
    frameCounter: document.getElementById("frame-counter"),
    speedSelect: document.getElementById("speed-select"),
    mIvMean: document.getElementById("m-iv-mean"),
    mIvPeak: document.getElementById("m-iv-peak"),
    mNonIv: document.getElementById("m-non-iv"),
    mIsolation: document.getElementById("m-isolation"),
    mRootDelta: document.getElementById("m-root-delta"),
    jointDiffTbody: document.getElementById("joint-diff-tbody"),
    physicsEvalTbody: document.getElementById("physics-eval-tbody"),
    pipelineTraceTbody: document.getElementById("pipeline-trace-tbody"),
    imuLabelInput: document.getElementById("imu-label-input"),
    imuFileInput: document.getElementById("imu-file-input"),
    chkImuCalib: document.getElementById("chk-imu-calib"),
    btnUploadImu: document.getElementById("btn-upload-imu"),
    sampleImuList: document.getElementById("sample-imu-list"),
    sampleMotionList: document.getElementById("sample-motion-list"),
    imuStatus: document.getElementById("imu-status"),
    imuPreviewMeta: document.getElementById("imu-preview-meta"),
    imuTraceTbody: document.getElementById("imu-trace-tbody"),
    slotsTbody: document.getElementById("slots-tbody"),
  };

  let vpFactual;
  let vpCf;
  let vpImu;

  function setStatus(el, text, kind = "info") {
    if (!text) {
      el.hidden = true;
      return;
    }
    el.hidden = false;
    el.textContent = text;
    el.className = "notice-bar";
    if (kind === "error") el.classList.add("notice-bar--error");
    if (kind === "ok") el.classList.add("notice-bar--ok");
  }

  function syncPlayIcon() {
    els.iconPause.hidden = !state.playing;
    els.iconPlay.hidden = state.playing;
  }

  function switchView(viewName, syncUrl = true) {
    if (!els.panels[viewName]) viewName = "workbench";
    state.view = viewName;
    els.tabs.forEach((btn) => {
      btn.setAttribute("aria-selected", btn.dataset.view === viewName ? "true" : "false");
    });
    Object.entries(els.panels).forEach(([k, panel]) => {
      panel.hidden = k !== viewName;
    });
    if (syncUrl) {
      const url = new URL(window.location.href);
      url.searchParams.set("view", viewName);
      window.history.replaceState(null, "", url.toString());
    }
    renderFrame();
  }

  function switchSubtab(name) {
    state.subtab = name;
    els.subtabs.forEach((btn) => {
      btn.setAttribute("aria-selected", btn.dataset.subtab === name ? "true" : "false");
    });
    Object.entries(els.subpanels).forEach(([k, panel]) => {
      panel.hidden = k !== name;
    });
  }

  function updateInterventionVisibility() {
    const k = els.ivKind.value;
    els.ivPanelJoint.hidden = k !== "joint_constraint";
    els.ivPanelEdit.hidden = k !== "text_edit";
    els.ivPanelSwap.hidden = k !== "swap_persona";
    els.ivPanelObstacle.hidden = k !== "trajectory_avoid";
    els.ivPanelStrength.hidden = k === "swap_persona";
  }

  function populatePersonas(selectedId) {
    const prevPrimary = selectedId || els.personaSelect.value || "subject_a";
    const prevTarget = els.ivTargetPersona.value || "subject_b";

    els.personaSelect.innerHTML = "";
    els.ivTargetPersona.innerHTML = "";

    for (const p of state.personas) {
      const opt1 = document.createElement("option");
      opt1.value = p.persona_id;
      opt1.textContent = p.label;
      els.personaSelect.appendChild(opt1);

      const opt2 = document.createElement("option");
      opt2.value = p.persona_id;
      opt2.textContent = p.label;
      els.ivTargetPersona.appendChild(opt2);
    }

    if (state.personas.some((p) => p.persona_id === prevPrimary)) {
      els.personaSelect.value = prevPrimary;
    }
    if (state.personas.some((p) => p.persona_id === prevTarget && p.persona_id !== els.personaSelect.value)) {
      els.ivTargetPersona.value = prevTarget;
    } else {
      const alt = state.personas.find((p) => p.persona_id !== els.personaSelect.value);
      if (alt) els.ivTargetPersona.value = alt.persona_id;
    }

    renderSelectedPersonaTraits();
  }

  function renderSelectedPersonaTraits() {
    const p = state.personas.find((x) => x.persona_id === els.personaSelect.value);
    if (!p) {
      els.personaTraits.innerHTML = "";
      return;
    }
    const t = p.traits || {};
    const rows = [
      ["步频", `${Number(t.cadence || 0).toFixed(2)} Hz`],
      ["步幅", `${Number(t.stride_scale || 0).toFixed(2)}x`],
      ["前倾", `${(Number(t.torso_lean || 0) * 57.3).toFixed(1)}°`],
      ["摆臂", `${Number(t.arm_swing || 0).toFixed(2)}`],
    ];
    els.personaTraits.innerHTML = rows
      .map(([lbl, val]) => `<div class="trait-row"><span>${lbl}</span><span class="num">${val}</span></div>`)
      .join("");
  }

  function getActiveModeSpec() {
    return state.engineModes.find((m) => m.mode_id === state.activeMode) || state.engineModes[0] || null;
  }

  function renderEngineModeControls() {
    if (!state.engineModes.length || !els.engineModeSelect) return;
    els.engineModeSelect.innerHTML = "";
    for (const m of state.engineModes) {
      const opt = document.createElement("option");
      opt.value = m.mode_id;
      opt.textContent = m.label;
      els.engineModeSelect.appendChild(opt);
    }
    els.engineModeSelect.value = state.activeMode;
    renderRouteHint();
    renderModesTable();
  }

  function escapeHtml(val) {
    return String(val ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  let runSeq = 0;
  let activeRunController = null;

  function renderRouteHint() {
    if (!els.engineRouteHint) return;
    const spec = getActiveModeSpec();
    if (!spec) {
      els.engineRouteHint.textContent = "";
      return;
    }
    const kind = els.ivKind.value;
    const route = spec.routes && spec.routes[kind];
    if (!route) {
      els.engineRouteHint.textContent = spec.description;
      return;
    }
    const fbTag = route.fallback_to_mock || spec.personalize?.fallback_to_mock
      ? "（Mock 兜底演示）"
      : "（真实模型）";
    const presetMap = { fast: "50步", balanced: "150步", high: "250步" };
    const stepTag = els.ivQuality && route.target === "dno"
      ? ` · DNO ${presetMap[els.ivQuality.value] || "150步"}`
      : "";
    els.engineRouteHint.textContent = `${route.strategy}${stepTag}${fbTag}`;
  }

  function renderModesTable() {
    if (!els.modesTbody || !state.engineModes.length) return;
    const readinessMap = {
      real_full: { text: "真实全链路就绪", cls: "role-text--cf" },
      real_partial: { text: "部分真实 + Mock 兜底", cls: "role-text--cf" },
      mock_fallback: { text: "Mock 兜底（待接权重）", cls: "role-text" },
    };
    els.modesTbody.innerHTML = state.engineModes
      .map((m) => {
        const isCurrent = m.mode_id === state.activeMode;
        const st = readinessMap[m.readiness] || readinessMap.mock_fallback;
        const btnHtml = isCurrent
          ? `<span class="role-text--cf">当前启用</span>`
          : `<button type="button" class="btn btn--xs" data-switch-mode="${escapeHtml(m.mode_id)}">切换</button>`;
        return `<tr>
          <td><strong>${escapeHtml(m.label)}</strong></td>
          <td class="num">${escapeHtml(m.backbone)}</td>
          <td>${escapeHtml(m.cold_start)}</td>
          <td><span class="${st.cls}">${st.text}</span></td>
          <td>${btnHtml}</td>
        </tr>`;
      })
      .join("");

    els.modesTbody.querySelectorAll("[data-switch-mode]").forEach((btn) => {
      btn.addEventListener("click", () => switchEngineMode(btn.dataset.switchMode));
    });
  }

  async function switchEngineMode(modeId) {
    if (!modeId || modeId === state.activeMode) return;
    try {
      const resp = await fetch("/api/mode", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ engine_mode: modeId }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
      state.activeMode = data.active_mode || modeId;
      state.engineModes = data.engine_modes || state.engineModes;
      state.slots = data.slots || state.slots;
      renderEngineModeControls();
      renderSlotsTable();
      await runCounterfactual();
    } catch (err) {
      setStatus(els.workbenchStatus, `切换推理模式失败：${err.message}`, "error");
    }
  }

  function renderSlotsTable() {
    if (!state.slots.length) return;
    const realCount = state.slots.filter((s) => s.mode === "real").length;
    const spec = getActiveModeSpec();
    const modePrefix = spec ? `${spec.short_label} · ` : "";
    els.modeBadge.textContent = realCount > 0
      ? `${modePrefix}真实 ${realCount}/4`
      : `${modePrefix}Mock 演示内核`;

    els.slotsTbody.innerHTML = state.slots
      .map((s) => {
        const cls = s.mode === "real" ? "role-text--cf" : "role-text";
        const modeTxt = s.mode === "real" ? "真实模型" : "Mock 占位";
        return `<tr>
          <td class="num">${escapeHtml(s.slot_id)}</td>
          <td>${escapeHtml(s.title)}</td>
          <td class="num">${escapeHtml(s.name)}</td>
          <td><span class="${cls}">${modeTxt}</span></td>
          <td>${escapeHtml(s.paper_ref)}</td>
        </tr>`;
      })
      .join("");
  }

  function renderSampleImuButtons() {
    els.sampleImuList.innerHTML = "";
    if (!state.sampleFiles.length) {
      els.sampleImuList.textContent = "未检测到示例文件。";
    } else {
      for (const fname of state.sampleFiles) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "btn";
        btn.textContent = fname;
        btn.addEventListener("click", () => loadSampleImu(fname));
        els.sampleImuList.appendChild(btn);
      }
    }

    if (els.sampleMotionList) {
      els.sampleMotionList.innerHTML = "";
      if (!state.sampleMotions.length) {
        els.sampleMotionList.textContent = "未检测到示例动捕文件。";
      } else {
        for (const fname of state.sampleMotions) {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "btn";
          btn.textContent = fname;
          btn.addEventListener("click", () => loadSampleMotion(fname));
          els.sampleMotionList.appendChild(btn);
        }
      }
    }
  }

  async function fetchSystemStatus() {
    try {
      const resp = await fetch("/api/status");
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      state.activeMode = data.active_mode || state.activeMode;
      state.engineModes = data.engine_modes || [];
      state.slots = data.slots || [];
      state.personas = data.personas || [];
      state.sampleFiles = data.sample_imu_files || [];
      state.sampleMotions = data.sample_motion_files || [];
      populatePersonas();
      renderEngineModeControls();
      renderSlotsTable();
      renderSampleImuButtons();
    } catch (err) {
      setStatus(els.workbenchStatus, `无法连接后端服务：${err.message}`, "error");
    }
  }

  async function runCounterfactual() {
    const seq = ++runSeq;
    if (activeRunController) {
      activeRunController.abort();
    }
    const controller = new AbortController();
    activeRunController = controller;

    els.btnRun.disabled = true;
    els.btnRun.textContent = "计算中…";

    const payload = {
      engine_mode: state.activeMode,
      prompt: els.promptInput.value.trim() || "向前平稳行走四秒",
      persona_id: els.personaSelect.value,
      duration_sec: parseFloat(els.durationInput.value) || 4.0,
      seed: parseInt(els.seedInput.value, 10) || 42,
      intervention: {
        kind: els.ivKind.value,
        target_joint: els.ivJoint.value,
        edit_action: els.ivEditAction.value,
        target_persona_id: els.ivTargetPersona.value,
        obstacle_x: 0.0,
        obstacle_z: parseFloat(els.ivObsZ.value) || 1.65,
        obstacle_radius: parseFloat(els.ivObsR.value) || 0.42,
        strength: parseFloat(els.ivStrength.value) || 0.75,
        quality_preset: els.ivQuality ? els.ivQuality.value : "balanced",
      },
    };

    try {
      const resp = await fetch("/api/counterfactual", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: controller.signal,
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
      if (seq !== runSeq) return;

      state.result = data;
      state.frameIdx = 0;
      state.frameAccum = 0;
      state.lastPelvis = null;

      const maxFrame = Math.max(0, (data.factual?.num_frames || 1) - 1);
      els.frameSlider.max = String(maxFrame);
      els.frameSlider.value = "0";

      updateResultPanels(data);
      setStatus(els.workbenchStatus, "", "info");
      renderFrame();
    } catch (err) {
      if (err && err.name === "AbortError") return;
      if (seq !== runSeq) return;
      setStatus(els.workbenchStatus, `推演失败：${err.message}`, "error");
    } finally {
      if (seq === runSeq) {
        els.btnRun.disabled = false;
        els.btnRun.textContent = "运行推演";
      }
    }
  }

  function updateResultPanels(data) {
    const m = data.metrics || {};
    els.mIvMean.textContent = `${Number(m.intervened_mean_disp_cm || 0).toFixed(2)} cm`;
    els.mIvPeak.textContent = `${Number(m.intervened_peak_disp_cm || 0).toFixed(2)} cm`;
    els.mNonIv.textContent = `${Number(m.unintervened_drift_cm || 0).toFixed(2)} cm`;
    if (els.mIsolation) {
      const localIso = m.local_isolation_ratio ?? m.isolation_ratio ?? 0;
      els.mIsolation.textContent = `${Number(localIso).toFixed(1)}x`;
    }
    els.mRootDelta.textContent = `${Number(m.root_xz_delta_cm || 0).toFixed(2)} cm`;

    els.leftVpMeta.textContent = `${data.persona.label}  ${data.factual.num_frames} 帧`;
    const ivText = INTERVENTION_LABELS[data.intervention.kind] || data.intervention.kind;
    const modeTag = data.routing_decision?.short_label ? `${data.routing_decision.short_label} · ` : "";
    els.rightVpMeta.textContent = `${modeTag}${ivText}  seed ${data.seed}`;

    const diffs = (m.joint_diffs || []).slice(0, 8);
    const maxPeak = Math.max(1, ...diffs.map((r) => r.peak_cm));
    els.jointDiffTbody.innerHTML = diffs
      .map((row) => {
        const trCls = row.intervened ? "is-intervened" : "";
        const role = row.intervened
          ? `<span class="role-text role-text--cf">受干预</span>`
          : `<span class="role-text">锁定</span>`;
        const pct = Math.min(100, Math.round((row.peak_cm / maxPeak) * 100));
        const fillCls = row.intervened ? "delta-bar-fill delta-bar-fill--cf" : "delta-bar-fill";
        const zh = JOINT_LABELS_ZH[row.name] || row.name;
        return `<tr class="${trCls}">
          <td>${escapeHtml(zh)} <span class="num num--muted">${escapeHtml(row.name)}</span></td>
          <td>${role}</td>
          <td class="num">${row.mean_cm.toFixed(2)} cm</td>
          <td class="num">${row.peak_cm.toFixed(2)} cm</td>
          <td><div class="delta-bar-track"><div class="${fillCls}" style="width:${pct}%"></div></div></td>
        </tr>`;
      })
      .join("");

    renderPhysicsTable(m);
    renderTraceRows(els.pipelineTraceTbody, data.pipeline_trace || []);
  }

  function renderPhysicsTable(m) {
    if (!els.physicsEvalTbody) return;
    const fp = m.factual_physics || {};
    const cp = m.cf_physics || {};
    const kd = m.kinematic_deltas || {};
    const fmtDelta = (v, unit) => `${v >= 0 ? "+" : ""}${Number(v).toFixed(2)} ${unit}`;

    const rows = [
      ["局部未干预漂移 (根不变)", "0.00 cm", `${Number(m.local_unintervened_drift_cm || 0).toFixed(2)} cm`, `隔离度 ${Number(m.local_isolation_ratio || 0).toFixed(1)}x`],
      ["脚滑步率 (Foot Skating)", `${Number(fp.foot_skating_ratio_pct || 0).toFixed(1)}%`, `${Number(cp.foot_skating_ratio_pct || 0).toFixed(1)}%`, fmtDelta((cp.foot_skating_ratio_pct || 0) - (fp.foot_skating_ratio_pct || 0), "%")],
      ["最大地面穿透 (Penetration)", `${Number(fp.max_ground_penetration_cm || 0).toFixed(2)} cm`, `${Number(cp.max_ground_penetration_cm || 0).toFixed(2)} cm`, fmtDelta((cp.max_ground_penetration_cm || 0) - (fp.max_ground_penetration_cm || 0), "cm")],
      ["骨长抖动标准差 (Bone Std)", `${Number(fp.bone_length_std_mm || 0).toFixed(2)} mm`, `${Number(cp.bone_length_std_mm || 0).toFixed(2)} mm`, fmtDelta((cp.bone_length_std_mm || 0) - (fp.bone_length_std_mm || 0), "mm")],
      ["平滑度均值 (Jerk)", `${Number(fp.mean_jerk_m_s3 || 0).toFixed(1)} m/s³`, `${Number(cp.mean_jerk_m_s3 || 0).toFixed(1)} m/s³`, fmtDelta((cp.mean_jerk_m_s3 || 0) - (fp.mean_jerk_m_s3 || 0), "m/s³")],
      ["左膝最大屈曲角", `${Number(fp.left_knee_max_flex_deg || 0).toFixed(1)}°`, `${Number(cp.left_knee_max_flex_deg || 0).toFixed(1)}°`, fmtDelta(kd.left_knee_max_flex_delta_deg || 0, "°")],
      ["右肩最大抬举角", `${Number(fp.right_shoulder_max_elev_deg || 0).toFixed(1)}°`, `${Number(cp.right_shoulder_max_elev_deg || 0).toFixed(1)}°`, fmtDelta(kd.right_shoulder_max_elev_delta_deg || 0, "°")],
      ["躯干平均前倾角", `${Number(fp.spine_mean_lean_deg || 0).toFixed(1)}°`, `${Number(cp.spine_mean_lean_deg || 0).toFixed(1)}°`, fmtDelta(kd.spine_mean_lean_delta_deg || 0, "°")],
    ];

    if (m.obstacle_eval) {
      const ob = m.obstacle_eval;
      const verdict = ob.avoidance_success
        ? `<span class="role-text--cf">避障成功 (0 碰撞帧)</span>`
        : `<span class="role-text">发生碰撞 (${Number(ob.cf_collision_frames)} 帧)</span>`;
      rows.unshift([
        "障碍物最小净距",
        `${Number(ob.factual_min_clearance_cm).toFixed(1)} cm`,
        `${Number(ob.cf_min_clearance_cm).toFixed(1)} cm`,
        verdict,
      ]);
    }

    els.physicsEvalTbody.innerHTML = rows
      .map(([name, fv, cv, dv]) => `<tr>
        <td>${escapeHtml(name)}</td>
        <td class="num">${escapeHtml(fv)}</td>
        <td class="num">${escapeHtml(cv)}</td>
        <td class="num">${dv.startsWith("<span") ? dv : escapeHtml(dv)}</td>
      </tr>`)
      .join("");
  }

  function renderTraceRows(tbody, traces) {
    if (!traces.length) return;
    tbody.innerHTML = traces
      .map((t) => {
        const modeLabel = t.mode === "real" ? "真实" : "Mock";
        return `<tr>
          <td class="num">${escapeHtml(t.stage)}</td>
          <td class="num">${escapeHtml(t.adapter_name)}</td>
          <td>${modeLabel}</td>
          <td class="num">${Number(t.latency_ms).toFixed(2)} ms</td>
          <td>${escapeHtml(t.note)}</td>
        </tr>`;
      })
      .join("");
  }

  function arrayBufferToBase64(buf) {
    const bytes = new Uint8Array(buf);
    let bin = "";
    const chunk = 0x8000;
    for (let i = 0; i < bytes.length; i += chunk) {
      bin += String.fromCharCode(...bytes.subarray(i, i + chunk));
    }
    return btoa(bin);
  }

  async function uploadImuFile() {
    const file = els.imuFileInput.files && els.imuFileInput.files[0];
    if (!file) {
      setStatus(els.imuStatus, "请先选择本地 csv / json / npy / npz 文件。", "error");
      return;
    }
    els.btnUploadImu.disabled = true;
    const isNumpy = /\.(npy|npz)$/i.test(file.name);
    setStatus(els.imuStatus, `正在解析 ${file.name}…`, "info");
    try {
      let resp;
      if (isNumpy) {
        const b64 = arrayBufferToBase64(await file.arrayBuffer());
        resp = await fetch("/api/motion/upload", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            filename: file.name,
            label: els.imuLabelInput.value.trim() || undefined,
            content_b64: b64,
            apply_tpose_calib: Boolean(els.chkImuCalib && els.chkImuCalib.checked),
          }),
        });
      } else {
        const content = await file.text();
        resp = await fetch("/api/imu/upload", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            filename: file.name,
            label: els.imuLabelInput.value.trim() || undefined,
            content,
            apply_tpose_calib: Boolean(els.chkImuCalib && els.chkImuCalib.checked),
          }),
        });
      }
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
      handleImuIngested(data);
    } catch (err) {
      setStatus(els.imuStatus, `导入失败：${err.message}`, "error");
    } finally {
      els.btnUploadImu.disabled = false;
    }
  }

  async function loadSampleImu(filename) {
    setStatus(els.imuStatus, `正在加载 ${filename}…`, "info");
    try {
      const resp = await fetch("/api/imu/load-sample", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          filename,
          apply_tpose_calib: Boolean(els.chkImuCalib && els.chkImuCalib.checked),
        }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
      handleImuIngested(data);
    } catch (err) {
      setStatus(els.imuStatus, `加载失败：${err.message}`, "error");
    }
  }

  async function loadSampleMotion(filename) {
    setStatus(els.imuStatus, `正在解码动捕文件 ${filename}…`, "info");
    try {
      const resp = await fetch("/api/motion/load-sample", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ filename }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
      handleImuIngested(data);
    } catch (err) {
      setStatus(els.imuStatus, `解码失败：${err.message}`, "error");
    }
  }

  function handleImuIngested(data) {
    state.imuPreview = data.reconstructed_preview;
    state.imuFrameIdx = 0;

    const idx = state.personas.findIndex((p) => p.persona_id === data.persona.persona_id);
    if (idx >= 0) state.personas[idx] = data.persona;
    else state.personas.push(data.persona);
    populatePersonas(data.persona.persona_id);

    els.imuPreviewMeta.textContent = `${data.persona.label}  ${data.reconstructed_preview.num_frames} 帧`;
    renderTraceRows(els.imuTraceTbody, data.traces || []);
    setStatus(els.imuStatus, `已注册画像「${data.persona.label}」，可在反事实对比页直接选用。`, "ok");
    renderFrame();
  }

  function getCurrentPelvis() {
    if (state.view === "workbench" && state.result) {
      const f = state.result.factual;
      const idx = Math.max(0, Math.min(state.frameIdx, f.num_frames - 1));
      const p = f.joints[idx]?.[0];
      if (p) return [p[0], Math.max(0.4, p[1]), p[2]];
    } else if (state.view === "imu" && state.imuPreview) {
      const m = state.imuPreview;
      const idx = state.imuFrameIdx % m.num_frames;
      const p = m.joints[idx]?.[0];
      if (p) return [p[0], Math.max(0.4, p[1]), p[2]];
    }
    return [0, 0.90, 0];
  }

  function isFlyKeyActive() {
    return (
      state.keysDown.has("KeyW") ||
      state.keysDown.has("KeyA") ||
      state.keysDown.has("KeyS") ||
      state.keysDown.has("KeyD") ||
      state.keysDown.has("KeyQ") ||
      state.keysDown.has("KeyE")
    );
  }

  function shortestAngleLerp(from, to, t) {
    let diff = ((to - from + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI) - Math.PI;
    return from + diff * t;
  }

  function updateFreeCamera(cam, dt) {
    const flying = isFlyKeyActive();
    if (flying) {
      cam.animGoal = null;
      const boost = state.keysDown.has("ShiftLeft") || state.keysDown.has("ShiftRight") ? 2.4 : 1.0;
      const speed = 2.4 * boost * dt;
      const { fwd, right } = getCameraBasis(cam.yaw, cam.pitch);

      let mf = 0;
      let mr = 0;
      let mu = 0;
      if (state.keysDown.has("KeyW")) mf += 1;
      if (state.keysDown.has("KeyS")) mf -= 1;
      if (state.keysDown.has("KeyD")) mr += 1;
      if (state.keysDown.has("KeyA")) mr -= 1;
      if (state.keysDown.has("KeyE")) mu += 1;
      if (state.keysDown.has("KeyQ")) mu -= 1;

      cam.pos[0] += (fwd[0] * mf + right[0] * mr) * speed;
      cam.pos[1] = Math.max(0.08, cam.pos[1] + (fwd[1] * mf + mu) * speed);
      cam.pos[2] += (fwd[2] * mf + right[2] * mr) * speed;
      syncCameraPivotFromForward(cam);
      els.camPresetBtns.forEach((b) => b.setAttribute("aria-pressed", "false"));
      return true;
    }

    if (cam.animGoal) {
      const g = cam.animGoal;
      const t = 1.0 - Math.exp(-11.0 * dt);
      for (let k = 0; k < 3; k++) {
        cam.pos[k] += (g.pos[k] - cam.pos[k]) * t;
        cam.pivot[k] += (g.pivot[k] - cam.pivot[k]) * t;
      }
      cam.yaw = shortestAngleLerp(cam.yaw, g.yaw, t);
      cam.pitch += (g.pitch - cam.pitch) * t;
      cam.dist += (g.dist - cam.dist) * t;

      const posErr = Math.hypot(g.pos[0] - cam.pos[0], g.pos[1] - cam.pos[1], g.pos[2] - cam.pos[2]);
      if (posErr < 0.008 && Math.abs(g.pitch - cam.pitch) < 0.004) {
        cam.pos = [...g.pos];
        cam.pivot = [...g.pivot];
        cam.yaw = g.yaw;
        cam.pitch = g.pitch;
        cam.dist = g.dist;
        cam.animGoal = null;
      }
      return true;
    }

    return false;
  }

  function startFocusAnimation(cam, presetName = null) {
    const pelvis = getCurrentPelvis();
    let yaw = cam.yaw;
    let pitch = cam.pitch;
    let dist = Math.max(2.2, Math.min(4.6, cam.dist));
    let pivotY = pelvis[1];

    if (presetName && CAM_PRESETS[presetName]) {
      const p = CAM_PRESETS[presetName];
      yaw = p.yaw;
      pitch = p.pitch;
      dist = p.dist;
      pivotY = p.pivotY;
    } else if (Math.abs(pitch) > 1.2) {
      pitch = -0.25;
    }

    const { fwd } = getCameraBasis(yaw, pitch);
    const pivot = [pelvis[0], pivotY, pelvis[2]];
    cam.animGoal = {
      pivot,
      pos: [
        pivot[0] - fwd[0] * dist,
        Math.max(0.15, pivot[1] - fwd[1] * dist),
        pivot[2] - fwd[2] * dist,
      ],
      yaw,
      pitch,
      dist,
    };
  }

  function renderFrame() {
    const colors = readThemeColors();
    const flying = isFlyKeyActive();

    if (state.view === "workbench" && state.result) {
      const f = state.result.factual;
      const c = state.result.counterfactual;
      const total = Math.min(f.num_frames, c.num_frames);
      const idx = Math.max(0, Math.min(state.frameIdx, total - 1));
      const fJoints = f.joints[idx];
      const cJoints = c.joints[idx];
      const hiSet = new Set(state.result.intervened_joint_indices || []);

      // 平滑随动（Dolly Delta）：循环回绕与拖动时间轴时同步回退位移，彻底杜绝镜头越漂越远
      if (fJoints && fJoints[0]) {
        const curP = fJoints[0];
        if (state.followPelvis && state.lastPelvis) {
          const dx = curP[0] - state.lastPelvis[0];
          const dz = curP[2] - state.lastPelvis[2];
          state.camera.pos[0] += dx;
          state.camera.pos[2] += dz;
          state.camera.pivot[0] += dx;
          state.camera.pivot[2] += dz;
          if (state.camera.animGoal) {
            state.camera.animGoal.pos[0] += dx;
            state.camera.animGoal.pos[2] += dz;
            state.camera.animGoal.pivot[0] += dx;
            state.camera.animGoal.pivot[2] += dz;
          }
        }
        state.lastPelvis = [curP[0], curP[1], curP[2]];
      }

      const fTrail = f.joints.map((fr) => fr[0]);
      const cTrail = c.joints.map((fr) => fr[0]);

      if (state.overlayMode) {
        els.leftVpTitle.textContent = "同屏叠加（蓝：事实 / 橙红：干预部位）";
        vpFactual.render({
          isFlying: flying,
          showTrail: state.showTrail,
          primaryTrail: fTrail,
          primaryColor: colors.factual,
          secondaryTrail: cTrail,
          secondaryColor: colors.intervened,
          obstacle: state.result.obstacle,
          ghostSkeleton: { joints: fJoints, edges: f.edges, color: colors.factual },
          skeleton: { joints: cJoints, edges: c.edges, color: colors.cfBase, highlightSet: hiSet },
        });
      } else {
        els.leftVpTitle.textContent = "事实基准 (Factual)";
        vpFactual.render({
          isFlying: flying,
          showTrail: state.showTrail,
          primaryTrail: fTrail,
          primaryColor: colors.factual,
          skeleton: { joints: fJoints, edges: f.edges, color: colors.factual, highlightSet: null },
        });
        vpCf.render({
          isFlying: flying,
          showTrail: state.showTrail,
          primaryTrail: fTrail,
          primaryColor: colors.factual,
          secondaryTrail: cTrail,
          secondaryColor: colors.intervened,
          obstacle: state.result.obstacle,
          skeleton: { joints: cJoints, edges: c.edges, color: colors.cfBase, highlightSet: hiSet },
        });
      }

      els.frameSlider.value = String(idx);
      const sec = (idx / Math.max(f.fps, 1)).toFixed(2);
      const pad = String(idx + 1).padStart(2, "0");
      els.frameCounter.textContent = `${pad} / ${total}  ${sec}s`;
    }

    if (state.view === "imu" && state.imuPreview) {
      const m = state.imuPreview;
      const idx = state.imuFrameIdx % m.num_frames;
      vpImu.render({
        isFlying: flying,
        showTrail: true,
        primaryTrail: m.joints.map((fr) => fr[0]),
        primaryColor: colors.factual,
        skeleton: { joints: m.joints[idx], edges: m.edges, color: colors.factual, highlightSet: null },
      });
    }
  }

  function animationLoop(ts) {
    if (!state.lastTick) state.lastTick = ts;
    const dt = Math.min(0.05, (ts - state.lastTick) / 1000.0);
    state.lastTick = ts;

    let needsRender = false;
    const activeCam = state.view === "imu" ? state.imuCamera : state.camera;
    if (state.view === "workbench" || state.view === "imu") {
      if (updateFreeCamera(activeCam, dt)) {
        needsRender = true;
      }
    }

    if (state.playing) {
      if (state.view === "workbench" && state.result) {
        const fps = state.result.factual.fps || 20;
        const total = Math.min(state.result.factual.num_frames, state.result.counterfactual.num_frames);
        state.frameAccum += dt * fps * state.speed;
        if (state.frameAccum >= 1.0) {
          const step = Math.floor(state.frameAccum);
          state.frameAccum -= step;
          state.frameIdx = (state.frameIdx + step) % total;
          needsRender = true;
        }
      } else if (state.view === "imu" && state.imuPreview) {
        const fps = state.imuPreview.fps || 20;
        state.frameAccum += dt * fps;
        if (state.frameAccum >= 1.0) {
          const step = Math.floor(state.frameAccum);
          state.frameAccum -= step;
          state.imuFrameIdx = (state.imuFrameIdx + step) % state.imuPreview.num_frames;
          needsRender = true;
        }
      }
    }

    if (needsRender) renderFrame();
    window.requestAnimationFrame(animationLoop);
  }

  function stepFrame(delta) {
    if (!state.result) return;
    state.playing = false;
    syncPlayIcon();
    const total = Math.min(state.result.factual.num_frames, state.result.counterfactual.num_frames);
    state.frameIdx = (state.frameIdx + delta + total) % total;
    renderFrame();
  }

  function bindEvents() {
    els.tabs.forEach((btn) => {
      btn.addEventListener("click", () => switchView(btn.dataset.view));
    });

    els.subtabs.forEach((btn) => {
      btn.addEventListener("click", () => switchSubtab(btn.dataset.subtab));
    });

    els.personaSelect.addEventListener("change", () => {
      renderSelectedPersonaTraits();
      if (els.ivTargetPersona.value === els.personaSelect.value) {
        const alt = state.personas.find((p) => p.persona_id !== els.personaSelect.value);
        if (alt) els.ivTargetPersona.value = alt.persona_id;
      }
    });

    document.querySelectorAll("[data-prompt]").forEach((btn) => {
      btn.addEventListener("click", () => {
        els.promptInput.value = btn.dataset.prompt;
        runCounterfactual();
      });
    });

    if (els.engineModeSelect) {
      els.engineModeSelect.addEventListener("change", () => {
        switchEngineMode(els.engineModeSelect.value);
      });
    }

    els.ivKind.addEventListener("change", () => {
      updateInterventionVisibility();
      renderRouteHint();
      runCounterfactual();
    });

    [els.ivJoint, els.ivEditAction, els.ivTargetPersona].forEach((sel) => {
      sel.addEventListener("change", () => runCounterfactual());
    });

    els.ivStrength.addEventListener("input", () => {
      els.ivStrengthVal.textContent = Number(els.ivStrength.value).toFixed(2);
    });

    if (els.ivQuality) {
      els.ivQuality.addEventListener("change", () => {
        renderRouteHint();
      });
    }

    els.btnRun.addEventListener("click", runCounterfactual);

    async function downloadMotionExport(target, fmt) {
      if (!state.result) {
        setStatus(els.workbenchStatus, "请先运行推演后再导出结果。", "error");
        return;
      }
      const rid = state.result.result_id ? `&result_id=${encodeURIComponent(state.result.result_id)}` : "";
      const url = `/api/export/motion?target=${encodeURIComponent(target)}&format=${encodeURIComponent(fmt)}${rid}`;
      try {
        const resp = await fetch(url);
        if (!resp.ok) {
          let errMsg = `HTTP ${resp.status}`;
          try {
            const errJson = await resp.json();
            if (errJson.error) errMsg = errJson.error;
          } catch (_) {}
          throw new Error(errMsg);
        }
        const blob = await resp.blob();
        const disp = resp.headers.get("Content-Disposition") || "";
        const m = disp.match(/filename="([^"]+)"/);
        const fname = m ? m[1] : `kinecf_${target}.${fmt}`;
        const a = document.createElement("a");
        const objUrl = URL.createObjectURL(blob);
        a.href = objUrl;
        a.download = fname;
        document.body.appendChild(a);
        a.click();
        a.remove();
        URL.revokeObjectURL(objUrl);
      } catch (err) {
        setStatus(els.workbenchStatus, `导出失败：${err.message}`, "error");
      }
    }

    if (els.btnExportNpy) {
      els.btnExportNpy.addEventListener("click", () => downloadMotionExport("counterfactual", "npy"));
    }
    if (els.btnExportJson) {
      els.btnExportJson.addEventListener("click", () => downloadMotionExport("counterfactual", "json"));
    }

    function applyCameraPreset(presetName) {
      state.cameraPreset = presetName;
      const cam = state.view === "imu" ? state.imuCamera : state.camera;
      startFocusAnimation(cam, presetName);
      els.camPresetBtns.forEach((b) => {
        b.setAttribute("aria-pressed", b.dataset.camPreset === presetName ? "true" : "false");
      });
      renderFrame();
    }

    els.camPresetBtns.forEach((btn) => {
      btn.addEventListener("click", () => applyCameraPreset(btn.dataset.camPreset));
    });

    els.btnResetCam.addEventListener("click", () => applyCameraPreset("iso_fl"));

    if (els.chkFollow) {
      els.chkFollow.addEventListener("change", () => {
        state.followPelvis = els.chkFollow.checked;
        state.lastPelvis = null;
        renderFrame();
      });
    }

    els.btnModeSplit.addEventListener("click", () => {
      state.overlayMode = false;
      els.btnModeSplit.setAttribute("aria-pressed", "true");
      els.btnModeOverlay.setAttribute("aria-pressed", "false");
      els.viewportGrid.classList.remove("is-overlay");
      renderFrame();
    });

    els.btnModeOverlay.addEventListener("click", () => {
      state.overlayMode = true;
      els.btnModeSplit.setAttribute("aria-pressed", "false");
      els.btnModeOverlay.setAttribute("aria-pressed", "true");
      els.viewportGrid.classList.add("is-overlay");
      renderFrame();
    });

    els.chkTrail.addEventListener("change", () => {
      state.showTrail = els.chkTrail.checked;
      renderFrame();
    });

    els.btnPlay.addEventListener("click", () => {
      state.playing = !state.playing;
      syncPlayIcon();
    });

    els.btnPrev.addEventListener("click", () => stepFrame(-1));
    els.btnStep.addEventListener("click", () => stepFrame(1));

    els.frameSlider.addEventListener("input", () => {
      state.playing = false;
      syncPlayIcon();
      state.frameIdx = parseInt(els.frameSlider.value, 10) || 0;
      renderFrame();
    });

    els.speedSelect.addEventListener("change", () => {
      state.speed = parseFloat(els.speedSelect.value) || 1.0;
    });

    els.btnUploadImu.addEventListener("click", uploadImuFile);

    window.addEventListener("resize", () => renderFrame());
    window.addEventListener("blur", () => state.keysDown.clear());
    window.addEventListener("keyup", (e) => {
      state.keysDown.delete(e.code);
    });
    window.addEventListener("keydown", (e) => {
      if (e.target && ["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName)) return;
      if (["KeyW", "KeyA", "KeyS", "KeyD", "KeyQ", "KeyE", "ShiftLeft", "ShiftRight"].includes(e.code)) {
        state.keysDown.add(e.code);
        return;
      }
      if (e.code === "KeyF") {
        e.preventDefault();
        const cam = state.view === "imu" ? state.imuCamera : state.camera;
        startFocusAnimation(cam, null);
      } else if (CAM_SHORTCUT_KEYS[e.code]) {
        applyCameraPreset(CAM_SHORTCUT_KEYS[e.code]);
      } else if (e.code === "Space") {
        e.preventDefault();
        state.playing = !state.playing;
        syncPlayIcon();
      } else if (e.code === "ArrowRight") {
        stepFrame(1);
      } else if (e.code === "ArrowLeft") {
        stepFrame(-1);
      }
    });
  }

  async function init() {
    const onWorkbenchCameraDrag = (clearPreset, dragMode) => {
      if (dragMode === "focus") {
        startFocusAnimation(state.camera, "iso_fl");
        els.camPresetBtns.forEach((b) => b.setAttribute("aria-pressed", b.dataset.camPreset === "iso_fl" ? "true" : "false"));
        return;
      }
      if (clearPreset) {
        els.camPresetBtns.forEach((b) => b.setAttribute("aria-pressed", "false"));
      }
      renderFrame();
    };
    const onImuCameraDrag = (_clearPreset, dragMode) => {
      if (dragMode === "focus") {
        startFocusAnimation(state.imuCamera, "iso_fl");
        return;
      }
      renderFrame();
    };
    vpFactual = new SkeletonViewport(document.getElementById("canvas-factual"), state.camera, onWorkbenchCameraDrag);
    vpCf = new SkeletonViewport(document.getElementById("canvas-cf"), state.camera, onWorkbenchCameraDrag);
    vpImu = new SkeletonViewport(document.getElementById("canvas-imu-preview"), state.imuCamera, onImuCameraDrag);

    bindEvents();
    syncPlayIcon();
    updateInterventionVisibility();

    const params = new URLSearchParams(window.location.search);
    const initialView = params.get("view") || "workbench";
    switchView(initialView, false);

    await fetchSystemStatus();
    await runCounterfactual();
    window.requestAnimationFrame(animationLoop);
  }

  document.addEventListener("DOMContentLoaded", init);
})();
