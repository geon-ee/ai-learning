(() => {
  const STATUS_KO = {
    CRUISE: "순항",
    AVOID: "회피 조향",
    STOP: "정지",
    REVERSE: "후진 제동",
    "YIELD TO DIVER": "다이버 양보",
  };

  const CLASS_KO = {
    BW: "배경 수역",
    HD: "다이버",
    PF: "해초·수초",
    WR: "난파선·구조물",
    RO: "수중 로봇·장비",
    RI: "산호초·암초",
    FV: "어류·해양생물",
    SR: "모래·해저면",
  };

  const state = {
    sampleId: null,
    cacheKey: null,
    mode: "image",
    galleryMode: "curated", // curated | all
    curatedSamples: [],
    testCategory: "all",
    testPage: 1,
    testTotalPages: 1,
    testAllStems: [],
    videoFrames: [],
    videoIdx: 0,
    playTimer: null,
    gamma: 2.0,
    stopThreshold: 0.55,
    emaAlpha: 0.35,
    metrics: null,
    debounceTimer: null,
  };

  const els = {
    hwChip: document.getElementById("hwChip"),
    topStatusBadge: document.getElementById("topStatusBadge"),
    kpiMiou: document.getElementById("kpiMiou"),
    kpiPixelAcc: document.getElementById("kpiPixelAcc"),
    kpiReduction: document.getElementById("kpiReduction"),
    kpiReductionSub: document.getElementById("kpiReductionSub"),
    kpiFps: document.getElementById("kpiFps"),
    kpiLatency: document.getElementById("kpiLatency"),
    kpiStatusPill: document.getElementById("kpiStatusPill"),
    kpiCenterRisk: document.getElementById("kpiCenterRisk"),
    kpiCompare2d: document.getElementById("kpiCompare2d"),
    sampleStrip: document.getElementById("sampleStrip"),
    tabGalleryCurated: document.getElementById("tabGalleryCurated"),
    tabGalleryAll: document.getElementById("tabGalleryAll"),
    btnRandomTest: document.getElementById("btnRandomTest"),
    galleryBrowserBar: document.getElementById("galleryBrowserBar"),
    categoryFilters: document.getElementById("categoryFilters"),
    btnPrevPage: document.getElementById("btnPrevPage"),
    btnNextPage: document.getElementById("btnNextPage"),
    pagerLabel: document.getElementById("pagerLabel"),
    mediaUpload: document.getElementById("mediaUpload"),
    activeSourceTitle: document.getElementById("activeSourceTitle"),
    inferTimingBadge: document.getElementById("inferTimingBadge"),
    viewportContainer: document.getElementById("viewportContainer"),
    imgSeg: document.getElementById("imgSeg"),
    imgDepth: document.getElementById("imgDepth"),
    imgRisk: document.getElementById("imgRisk"),
    imgHud: document.getElementById("imgHud"),
    videoScrubber: document.getElementById("videoScrubber"),
    btnPlayPause: document.getElementById("btnPlayPause"),
    frameSlider: document.getElementById("frameSlider"),
    frameCounter: document.getElementById("frameCounter"),
    classLegend: document.getElementById("classLegend"),
    sliderGamma: document.getElementById("sliderGamma"),
    sliderStop: document.getElementById("sliderStop"),
    sliderEma: document.getElementById("sliderEma"),
    valGamma: document.getElementById("valGamma"),
    valStop: document.getElementById("valStop"),
    valEma: document.getElementById("valEma"),
    btnResetParams: document.getElementById("btnResetParams"),
    panelStatusPill: document.getElementById("panelStatusPill"),
    compassVec: document.getElementById("compassVec"),
    compassTip: document.getElementById("compassTip"),
    valSurge: document.getElementById("valSurge"),
    valYaw: document.getElementById("valYaw"),
    valHeave: document.getElementById("valHeave"),
    barSurge: document.getElementById("barSurge"),
    barYaw: document.getElementById("barYaw"),
    barHeave: document.getElementById("barHeave"),
    advisoryText: document.getElementById("advisoryText"),
    sectorMatrix: document.getElementById("sectorMatrix"),
    dominantHazardTag: document.getElementById("dominantHazardTag"),
    compare2dVal: document.getElementById("compare2dVal"),
    compare25dVal: document.getElementById("compare25dVal"),
    compareDiverVal: document.getElementById("compareDiverVal"),
    evalMiouPill: document.getElementById("evalMiouPill"),
    iouBars: document.getElementById("iouBars"),
    evalTestCount: document.getElementById("evalTestCount"),
    tableAvoidance: document.getElementById("tableAvoidance"),
    benchSpeedupPill: document.getElementById("benchSpeedupPill"),
    tableBench: document.getElementById("tableBench"),
    emaSvg: document.getElementById("emaSvg"),
    emaJitterPill: document.getElementById("emaJitterPill"),
  };

  function statusLabel(status) {
    return STATUS_KO[status] || status;
  }

  function statusClass(status) {
    if (status === "CRUISE") return "status-cruise";
    if (status === "AVOID") return "status-avoid";
    return "status-danger";
  }

  function statusHex(status) {
    if (status === "CRUISE") return "#2E6F6D";
    if (status === "AVOID") return "#B7813A";
    return "#B84A4A";
  }

  function applyStatusBadge(el, status) {
    el.textContent = statusLabel(status);
    el.classList.remove("status-cruise", "status-avoid", "status-danger");
    el.classList.add(statusClass(status));
  }

  function fmtSigned(v) {
    const num = Number(v || 0);
    return (num >= 0 ? "+" : "") + num.toFixed(2);
  }

  function renderMetrics(m) {
    state.metrics = m;
    const seg = m.segmentation;
    const av = m.avoidance_comparison;
    const bench = m.benchmark;

    els.hwChip.textContent = bench.device || "CUDA GPU";
    els.kpiMiou.textContent = `${seg.miou_pct.toFixed(1)}%`;
    els.kpiPixelAcc.textContent = `픽셀 정확도 ${seg.pixel_acc_pct.toFixed(1)}% · ${seg.image_size}px`;

    els.kpiReduction.textContent = `-${av.false_stop_reduction_pct.toFixed(1)}%`;
    els.kpiReductionSub.textContent = `원거리 정지 ${av.distant_2d_false_stops}건 → ${av.distant_25d_stops}건 (N=${av.distant_obstacle_scenes})`;

    els.kpiFps.textContent = `${bench.fp16.fps.toFixed(1)} FPS`;
    els.kpiLatency.textContent = `평균 ${bench.fp16.mean_latency_ms.toFixed(1)} ms · P95 ${bench.fp16.p95_latency_ms.toFixed(1)} ms`;

    els.evalMiouPill.textContent = `mIoU ${seg.miou_pct.toFixed(2)}%`;
    els.evalTestCount.textContent = `SUIM 테스트 ${m.dataset.test_images}장`;
    els.benchSpeedupPill.textContent = `FP16 P95 ${bench.fp16.p95_latency_ms.toFixed(1)} ms`;

    // 클래스 범례
    els.classLegend.innerHTML = "";
    (m.palette || []).forEach((cls) => {
      const koName = CLASS_KO[cls.code] || cls.name;
      const span = document.createElement("span");
      span.className = "legend-item";
      span.innerHTML = `<i class="legend-swatch" style="background:${cls.color}"></i><strong>${cls.code}</strong> ${koName} <span class="mono">(W=${cls.weight.toFixed(1)})</span>`;
      els.classLegend.appendChild(span);
    });

    // 클래스별 IoU 가로 바 차트
    els.iouBars.innerHTML = "";
    (m.palette || []).forEach((cls) => {
      const koName = CLASS_KO[cls.code] || cls.name;
      const iou = Number(seg.per_class_iou[cls.code] || 0) * 100;
      const row = document.createElement("div");
      row.className = "iou-row";
      row.innerHTML = `
        <div class="iou-name" title="${koName}">
          <i class="legend-swatch" style="background:${cls.color}"></i>
          <span><strong>${cls.code}</strong> ${koName}</span>
        </div>
        <div class="iou-track">
          <div class="iou-fill" style="width:${Math.min(100, Math.max(0, iou)).toFixed(1)}%; background:${cls.color}"></div>
        </div>
        <div class="iou-val mono">${iou.toFixed(1)}%</div>
      `;
      els.iouBars.appendChild(row);
    });

    // 2D vs 2.5D 비교표
    const d2 = av.status_distribution_2d || {};
    const d25 = av.status_distribution_25d || {};
    const rows = [
      [
        "원거리 장애물 불필요 정지 (STOP)",
        `${av.distant_2d_false_stops}건`,
        `${av.distant_25d_stops}건`,
        `-${av.false_stop_reduction_pct.toFixed(1)}%`,
      ],
      [
        "원거리 장애물 불필요 경고 전체",
        `${av.distant_2d_false_alerts}건`,
        `${av.distant_25d_alerts}건`,
        `-${av.false_alert_reduction_pct.toFixed(1)}%`,
      ],
      [
        "전체 정지·다이버 양보 빈도",
        `${av.overall_2d_stops}건`,
        `${av.overall_25d_stops}건`,
        `-${av.overall_stop_reduction_pct.toFixed(1)}%`,
      ],
      [
        "정상 순항 (CRUISE) 프레임",
        `${d2.CRUISE || 0}건`,
        `${d25.CRUISE || 0}건`,
        `+${(d25.CRUISE || 0) - (d2.CRUISE || 0)}건`,
      ],
      [
        "능동 회피 (AVOID) 프레임",
        `${d2.AVOID || 0}건`,
        `${d25.AVOID || 0}건`,
        `${(d25.AVOID || 0) - (d2.AVOID || 0) >= 0 ? "+" : ""}${(d25.AVOID || 0) - (d2.AVOID || 0)}건`,
      ],
    ];
    els.tableAvoidance.innerHTML = rows
      .map(
        ([label, v2, v25, delta]) => `
        <tr>
          <td>${label}</td>
          <td class="num">${v2}</td>
          <td class="num">${v25}</td>
          <td class="num delta-good">${delta}</td>
        </tr>`
      )
      .join("");

    // 벤치마크 표
    const bRows = [
      ["FP32 (단정밀도)", bench.fp32],
      ["FP16 (혼합정밀도 AMP)", bench.fp16],
    ];
    els.tableBench.innerHTML = bRows
      .map(
        ([label, b]) => `
        <tr>
          <td>${label}</td>
          <td class="num">${b.seg_ms.toFixed(2)}</td>
          <td class="num">${b.depth_ms.toFixed(2)}</td>
          <td class="num"><strong>${b.mean_latency_ms.toFixed(2)}</strong></td>
          <td class="num">${b.p95_latency_ms.toFixed(2)}</td>
          <td class="num delta-good">${b.fps.toFixed(1)}</td>
        </tr>`
      )
      .join("");
  }

  function renderTelemetry(cmd, baseline2d) {
    const color = statusHex(cmd.status);
    applyStatusBadge(els.topStatusBadge, cmd.status);
    applyStatusBadge(els.kpiStatusPill, cmd.status);
    applyStatusBadge(els.panelStatusPill, cmd.status);

    els.kpiCenterRisk.textContent = `위험도 ${cmd.center_risk.toFixed(2)}`;
    if (baseline2d) {
      els.kpiCompare2d.textContent = `2D 기준: ${statusLabel(baseline2d.status)} (위험도 ${baseline2d.center_risk.toFixed(2)})`;
      els.compare2dVal.textContent = statusLabel(baseline2d.status);
    } else {
      els.kpiCompare2d.textContent = "연속 영상 EMA 시퀀스 모드";
      els.compare2dVal.textContent = "시퀀스";
    }
    els.compare25dVal.textContent = statusLabel(cmd.status);
    els.compareDiverVal.textContent = cmd.diver_risk.toFixed(2);
    const hzName = CLASS_KO[cmd.dominant_hazard_class] || cmd.dominant_hazard_class;
    els.dominantHazardTag.textContent = `주요 위험: ${hzName} (${cmd.dominant_hazard_class})`;
    els.advisoryText.textContent = cmd.advisory;

    // 조향 나침반 SVG
    const maxR = 58;
    const tx = 90 + cmd.yaw * maxR;
    const ty = 90 - cmd.heave * maxR;
    els.compassVec.setAttribute("x2", tx.toFixed(1));
    els.compassVec.setAttribute("y2", ty.toFixed(1));
    els.compassVec.style.stroke = color;
    els.compassTip.setAttribute("cx", tx.toFixed(1));
    els.compassTip.setAttribute("cy", ty.toFixed(1));
    els.compassTip.style.fill = color;

    // 명령 게이지 바
    els.valSurge.textContent = fmtSigned(cmd.surge);
    els.valYaw.textContent = fmtSigned(cmd.yaw);
    els.valHeave.textContent = fmtSigned(cmd.heave);

    const surgePct = Math.max(0, Math.min(100, ((cmd.surge + 0.5) / 1.5) * 100));
    els.barSurge.style.left = "0%";
    els.barSurge.style.width = `${surgePct.toFixed(1)}%`;
    els.barSurge.style.background = color;

    const setCenteredBar = (bar, val) => {
      const clamped = Math.max(-1, Math.min(1, val));
      const w = Math.abs(clamped) * 50;
      bar.style.left = clamped >= 0 ? "50%" : `${(50 - w).toFixed(1)}%`;
      bar.style.width = `${w.toFixed(1)}%`;
      bar.style.background = color;
    };
    setCenteredBar(els.barYaw, cmd.yaw);
    setCenteredBar(els.barHeave, cmd.heave);

    // 3x3 섹터 매트릭스
    const labels = [
      ["좌상", "중앙상", "우상"],
      ["좌측", "중앙", "우측"],
      ["좌하", "중앙하", "우하"],
    ];
    const stopTh = state.stopThreshold;
    const avoidTh = Math.min(0.28, stopTh * 0.75);
    const cells = [];
    for (let r = 0; r < 3; r += 1) {
      for (let c = 0; c < 3; c += 1) {
        const v = cmd.sector_grid[r][c];
        const cls = v >= stopTh ? "risk-danger" : v >= avoidTh ? "risk-avoid" : "risk-safe";
        cells.push(`
          <div class="sector-cell ${cls}">
            <span class="sector-pos">${labels[r][c]}</span>
            <span class="sector-val mono">${v.toFixed(2)}</span>
          </div>`);
      }
    }
    els.sectorMatrix.innerHTML = cells.join("");
  }

  function renderViews(views) {
    els.imgSeg.src = views.segmentation;
    els.imgDepth.src = views.depth;
    els.imgRisk.src = views.risk;
    els.imgHud.src = views.hud;
  }

  function renderEmaChart(telemetry, jitterReductionPct) {
    if (!telemetry || telemetry.length < 2) return;
    const W = 680;
    const H = 150;
    const padX = 24;
    const padY = 18;
    const innerW = W - padX * 2;
    const innerH = H - padY * 2;

    const toX = (i) => padX + (i / (telemetry.length - 1)) * innerW;
    const toY = (v) => padY + ((1 - Math.max(-1, Math.min(1, v))) / 2) * innerH;

    const rawPts = telemetry.map((t, i) => `${toX(i).toFixed(1)},${toY(t.raw_yaw).toFixed(1)}`).join(" ");
    const emaPts = telemetry.map((t, i) => `${toX(i).toFixed(1)},${toY(t.ema_yaw).toFixed(1)}`).join(" ");
    const midY = toY(0).toFixed(1);

    els.emaSvg.innerHTML = `
      <line x1="${padX}" y1="${midY}" x2="${W - padX}" y2="${midY}" stroke="#D0D5DD" stroke-width="1" />
      <text x="4" y="${padY + 4}" font-size="10" fill="#667085" font-family="monospace">+1</text>
      <text x="8" y="${Number(midY) + 3}" font-size="10" fill="#667085" font-family="monospace">0</text>
      <text x="4" y="${H - padY + 4}" font-size="10" fill="#667085" font-family="monospace">-1</text>
      <polyline fill="none" stroke="#98A2B3" stroke-width="1.8" stroke-dasharray="5 4" points="${rawPts}" />
      <polyline fill="none" stroke="#2E6F6D" stroke-width="2.4" stroke-linejoin="round" points="${emaPts}" />
    `;
    els.emaJitterPill.textContent = `Yaw 지터 -${Number(jitterReductionPct || 0).toFixed(1)}% (α=${state.emaAlpha.toFixed(2)})`;
  }

  async function refreshSequenceDemo() {
    if (state.mode === "video") return;
    try {
      const res = await fetch(`/api/sequence-demo?ema_alpha=${state.emaAlpha.toFixed(2)}`);
      if (!res.ok) return;
      const data = await res.json();
      renderEmaChart(data.frames, data.jitter_reduction_pct);
    } catch (_) {
      // 일시적 네트워크 오류 무시
    }
  }

  function showVideoFrame(idx) {
    if (!state.videoFrames.length) return;
    state.videoIdx = Math.max(0, Math.min(state.videoFrames.length - 1, idx));
    const f = state.videoFrames[state.videoIdx];
    els.frameSlider.value = String(state.videoIdx);
    els.frameCounter.textContent = `프레임 ${state.videoIdx + 1} / ${state.videoFrames.length}`;
    renderViews(f.views);
    renderTelemetry(f.command, null);
  }

  function stopPlayback() {
    if (state.playTimer) {
      clearInterval(state.playTimer);
      state.playTimer = null;
      els.btnPlayPause.textContent = "재생";
    }
  }

  async function runInference({ sampleId = null, file = null, useCache = false } = {}) {
    stopPlayback();
    const form = new FormData();
    form.append("gamma", state.gamma.toFixed(2));
    form.append("stop_threshold", state.stopThreshold.toFixed(2));
    form.append("avoid_threshold", Math.min(0.28, state.stopThreshold * 0.65).toFixed(2));
    form.append("ema_alpha", state.emaAlpha.toFixed(2));

    if (file) {
      form.append("file", file);
    } else if (useCache && state.cacheKey) {
      form.append("cache_key", state.cacheKey);
    } else if (sampleId || state.sampleId) {
      form.append("sample_id", sampleId || state.sampleId);
    }

    els.inferTimingBadge.textContent = "계산 중...";
    const res = await fetch("/api/infer", { method: "POST", body: form });
    if (!res.ok) {
      const msg = await res.text();
      els.advisoryText.textContent = `추론 오류: ${msg}`;
      return;
    }
    const data = await res.json();
    state.cacheKey = data.cache_key;
    state.mode = data.mode;
    els.activeSourceTitle.textContent = data.source_name;

    if (data.mode === "video") {
      state.videoFrames = data.frames || [];
      els.videoScrubber.classList.remove("hidden");
      els.frameSlider.max = String(Math.max(0, state.videoFrames.length - 1));
      els.inferTimingBadge.textContent = `${state.videoFrames.length}프레임 · EMA 적용`;
      showVideoFrame(0);
      const raw = (data.telemetry || []).map((t) => t.raw_yaw);
      const ema = (data.telemetry || []).map((t) => t.ema_yaw);
      let rj = 0;
      let ej = 0;
      for (let i = 1; i < raw.length; i += 1) {
        rj += Math.abs(raw[i] - raw[i - 1]);
        ej += Math.abs(ema[i] - ema[i - 1]);
      }
      const pct = rj > 1e-6 ? ((rj - ej) / rj) * 100 : 0;
      renderEmaChart(data.telemetry, pct);
    } else {
      state.videoFrames = [];
      els.videoScrubber.classList.add("hidden");
      const ms = data.timings ? data.timings.recompute_ms : 0;
      els.inferTimingBadge.textContent = `2.5D 재계산 ${ms.toFixed(1)} ms`;
      renderViews(data.views);
      renderTelemetry(data.command, data.baseline_2d);
    }
  }

  function scheduleSliderRecalc() {
    clearTimeout(state.debounceTimer);
    state.debounceTimer = setTimeout(() => {
      runInference({ useCache: true });
      refreshSequenceDemo();
    }, 65);
  }

  function renderGalleryCards(items) {
    els.sampleStrip.innerHTML = "";
    items.forEach((s) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "sample-btn" + (state.sampleId === s.id ? " active" : "");
      btn.dataset.sampleId = s.id;
      btn.innerHTML = `
        <img src="${s.thumb_url}" alt="${s.title}" loading="lazy" />
        <div class="sample-meta">
          <span class="sample-title">${s.title}</span>
          <span class="sample-tag">${s.tag}</span>
        </div>`;
      btn.addEventListener("click", () => {
        document.querySelectorAll(".sample-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.sampleId = s.id;
        state.cacheKey = null;
        runInference({ sampleId: s.id });
      });
      els.sampleStrip.appendChild(btn);
    });
  }

  async function loadTestGalleryPage(page = 1) {
    const url = `/api/test-images?category=${encodeURIComponent(state.testCategory)}&page=${page}&page_size=12`;
    const res = await fetch(url);
    if (!res.ok) return;
    const data = await res.json();
    state.testPage = data.page;
    state.testTotalPages = data.total_pages;
    state.testAllStems = data.all_stems || [];

    els.tabGalleryAll.textContent = `전체 TEST (${data.total_all}장)`;
    els.pagerLabel.textContent = `${data.page} / ${data.total_pages}`;
    els.btnPrevPage.disabled = data.page <= 1;
    els.btnNextPage.disabled = data.page >= data.total_pages;

    const counts = data.counts || {};
    const names = { all: "전체", d: "다이버", f: "어류·산호", w: "난파선", n: "로봇·기타" };
    els.categoryFilters.querySelectorAll(".filter-pill").forEach((pill) => {
      const cat = pill.dataset.cat;
      pill.textContent = `${names[cat] || cat} (${counts[cat] ?? 0})`;
      pill.classList.toggle("active", cat === state.testCategory);
    });

    if (state.galleryMode === "all") {
      renderGalleryCards(data.items || []);
    }
  }

  function setGalleryMode(mode) {
    state.galleryMode = mode;
    const isAll = mode === "all";
    els.tabGalleryCurated.classList.toggle("active", !isAll);
    els.tabGalleryCurated.setAttribute("aria-selected", String(!isAll));
    els.tabGalleryAll.classList.toggle("active", isAll);
    els.tabGalleryAll.setAttribute("aria-selected", String(isAll));
    els.galleryBrowserBar.classList.toggle("hidden", !isAll);

    if (isAll) {
      loadTestGalleryPage(state.testPage);
    } else {
      renderGalleryCards(state.curatedSamples);
    }
  }

  function bindEvents() {
    // 갤러리 모드 전환 (대표 6종 / 전체 TEST 110장)
    els.tabGalleryCurated.addEventListener("click", () => setGalleryMode("curated"));
    els.tabGalleryAll.addEventListener("click", () => setGalleryMode("all"));

    els.categoryFilters.querySelectorAll(".filter-pill").forEach((pill) => {
      pill.addEventListener("click", () => {
        state.testCategory = pill.dataset.cat;
        state.testPage = 1;
        loadTestGalleryPage(1);
      });
    });

    els.btnPrevPage.addEventListener("click", () => {
      if (state.testPage > 1) loadTestGalleryPage(state.testPage - 1);
    });
    els.btnNextPage.addEventListener("click", () => {
      if (state.testPage < state.testTotalPages) loadTestGalleryPage(state.testPage + 1);
    });

    els.btnRandomTest.addEventListener("click", async () => {
      if (!state.testAllStems.length) {
        await loadTestGalleryPage(1);
      }
      if (!state.testAllStems.length) return;
      const pick = state.testAllStems[Math.floor(Math.random() * state.testAllStems.length)];
      state.sampleId = `test:${pick}`;
      state.cacheKey = null;
      document.querySelectorAll(".sample-btn").forEach((b) => {
        b.classList.toggle("active", b.dataset.sampleId === state.sampleId);
      });
      runInference({ sampleId: state.sampleId });
    });

    document.querySelectorAll(".viewer-header .tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".viewer-header .tab-btn").forEach((b) => {
          b.classList.remove("active");
          b.setAttribute("aria-selected", "false");
        });
        btn.classList.add("active");
        btn.setAttribute("aria-selected", "true");
        const mode = btn.dataset.view;
        const panels = els.viewportContainer.querySelectorAll(".panel-frame");
        if (mode === "grid") {
          els.viewportContainer.classList.add("viewport-grid");
          els.viewportContainer.classList.remove("viewport-single");
          panels.forEach((p) => p.classList.remove("hidden"));
        } else {
          els.viewportContainer.classList.remove("viewport-grid");
          els.viewportContainer.classList.add("viewport-single");
          panels.forEach((p) => {
            p.classList.toggle("hidden", p.dataset.panel !== mode);
          });
        }
      });
    });

    els.sliderGamma.addEventListener("input", () => {
      state.gamma = parseFloat(els.sliderGamma.value);
      els.valGamma.textContent = state.gamma.toFixed(1);
      scheduleSliderRecalc();
    });
    els.sliderStop.addEventListener("input", () => {
      state.stopThreshold = parseFloat(els.sliderStop.value);
      els.valStop.textContent = state.stopThreshold.toFixed(2);
      scheduleSliderRecalc();
    });
    els.sliderEma.addEventListener("input", () => {
      state.emaAlpha = parseFloat(els.sliderEma.value);
      els.valEma.textContent = state.emaAlpha.toFixed(2);
      scheduleSliderRecalc();
    });

    els.btnResetParams.addEventListener("click", () => {
      state.gamma = 2.0;
      state.stopThreshold = 0.55;
      state.emaAlpha = 0.35;
      els.sliderGamma.value = "2.0";
      els.sliderStop.value = "0.55";
      els.sliderEma.value = "0.35";
      els.valGamma.textContent = "2.0";
      els.valStop.textContent = "0.55";
      els.valEma.textContent = "0.35";
      scheduleSliderRecalc();
    });

    els.mediaUpload.addEventListener("change", (ev) => {
      const f = ev.target.files && ev.target.files[0];
      if (!f) return;
      document.querySelectorAll(".sample-btn").forEach((b) => b.classList.remove("active"));
      runInference({ file: f });
      ev.target.value = "";
    });

    els.frameSlider.addEventListener("input", () => {
      stopPlayback();
      showVideoFrame(parseInt(els.frameSlider.value, 10));
    });
    els.btnPlayPause.addEventListener("click", () => {
      if (state.playTimer) {
        stopPlayback();
      } else if (state.videoFrames.length > 1) {
        els.btnPlayPause.textContent = "일시정지";
        state.playTimer = setInterval(() => {
          showVideoFrame((state.videoIdx + 1) % state.videoFrames.length);
        }, 380);
      }
    });
  }

  async function init() {
    bindEvents();
    const [metricsRes, samplesRes] = await Promise.all([
      fetch("/api/metrics"),
      fetch("/api/samples"),
    ]);
    if (metricsRes.ok) {
      renderMetrics(await metricsRes.json());
    }
    if (samplesRes.ok) {
      const { samples } = await samplesRes.json();
      state.curatedSamples = samples || [];
      if (state.curatedSamples.length > 0) {
        state.sampleId = state.curatedSamples[0].id;
        renderGalleryCards(state.curatedSamples);
        await runInference({ sampleId: state.sampleId });
      }
    }
    await Promise.all([loadTestGalleryPage(1), refreshSequenceDemo()]);
  }

  init();
})();
