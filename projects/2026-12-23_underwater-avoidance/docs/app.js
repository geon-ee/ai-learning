(() => {
  const BUNDLE = window.__STATIC_DEMO__;
  if (!BUNDLE) {
    document.body.innerHTML = "<p style='padding:24px;font-family:sans-serif'>data.js 를 불러오지 못했습니다.</p>";
    return;
  }

  const [DISP_W, DISP_H] = BUNDLE.disp_size;
  const [MAP_W, MAP_H] = BUNDLE.map_size;
  const RISK_WEIGHTS = BUNDLE.risk_weights;
  const SEG_PALETTE = BUNDLE.seg_palette;
  const CIVIDIS_LUT = BUNDLE.cividis_lut;
  const RISK_LUT = BUNDLE.risk_lut;

  const CLASS_CODES = ["BW", "HD", "PF", "WR", "RO", "RI", "FV", "SR"];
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
  const STATUS_KO = {
    CRUISE: "순항",
    AVOID: "회피 조향",
    STOP: "정지",
    REVERSE: "후진 제동",
    "YIELD TO DIVER": "다이버 양보",
  };

  const state = {
    sceneId: BUNDLE.scenes[0]?.id || null,
    galleryMode: "curated",
    category: "all",
    gamma: 2.0,
    stopThreshold: 0.55,
    emaAlpha: 0.35,
    decodedCache: new Map(),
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
    btnRandomScene: document.getElementById("btnRandomScene"),
    galleryBrowserBar: document.getElementById("galleryBrowserBar"),
    categoryFilters: document.getElementById("categoryFilters"),
    galleryCountLabel: document.getElementById("galleryCountLabel"),
    activeSourceTitle: document.getElementById("activeSourceTitle"),
    inferTimingBadge: document.getElementById("inferTimingBadge"),
    viewportContainer: document.getElementById("viewportContainer"),
    cvSeg: document.getElementById("cvSeg"),
    cvDepth: document.getElementById("cvDepth"),
    cvRisk: document.getElementById("cvRisk"),
    cvHud: document.getElementById("cvHud"),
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

  // Offscreen helper canvases
  const offOrig = document.createElement("canvas");
  offOrig.width = DISP_W;
  offOrig.height = DISP_H;
  const ctxOrig = offOrig.getContext("2d", { willReadFrequently: true });

  const offMap = document.createElement("canvas");
  offMap.width = MAP_W;
  offMap.height = MAP_H;
  const ctxMap = offMap.getContext("2d", { willReadFrequently: true });

  const offRenderMap = document.createElement("canvas");
  offRenderMap.width = MAP_W;
  offRenderMap.height = MAP_H;
  const ctxRenderMap = offRenderMap.getContext("2d");

  function statusLabel(s) { return STATUS_KO[s] || s; }
  function statusClass(s) { return s === "CRUISE" ? "status-cruise" : s === "AVOID" ? "status-avoid" : "status-danger"; }
  function statusHex(s) { return s === "CRUISE" ? "#2E6F6D" : s === "AVOID" ? "#B7813A" : "#B84A4A"; }
  function applyStatusBadge(el, s) {
    el.textContent = statusLabel(s);
    el.classList.remove("status-cruise", "status-avoid", "status-danger");
    el.classList.add(statusClass(s));
  }
  function fmtSigned(v) { return (v >= 0 ? "+" : "") + v.toFixed(2); }
  function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }

  function loadImage(src) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = reject;
      img.src = src;
    });
  }

  async function decodeScene(scene) {
    if (state.decodedCache.has(scene.id)) {
      return state.decodedCache.get(scene.id);
    }
    const [origImg, segImg, proxImg] = await Promise.all([
      loadImage(scene.orig),
      loadImage(scene.seg),
      loadImage(scene.prox),
    ]);

    ctxOrig.drawImage(origImg, 0, 0, DISP_W, DISP_H);
    const origRgba = new Uint8ClampedArray(ctxOrig.getImageData(0, 0, DISP_W, DISP_H).data);

    // Grayscale copy of original at map resolution for risk-map backdrop
    ctxMap.drawImage(origImg, 0, 0, MAP_W, MAP_H);
    const smallOrig = ctxMap.getImageData(0, 0, MAP_W, MAP_H).data;
    const graySmall = new Uint8Array(MAP_W * MAP_H);
    for (let i = 0; i < MAP_W * MAP_H; i += 1) {
      const o = i * 4;
      graySmall[i] = Math.round(0.299 * smallOrig[o] + 0.587 * smallOrig[o + 1] + 0.114 * smallOrig[o + 2]);
    }

    ctxMap.drawImage(segImg, 0, 0, MAP_W, MAP_H);
    const segRgba = ctxMap.getImageData(0, 0, MAP_W, MAP_H).data;
    const segIds = new Uint8Array(MAP_W * MAP_H);
    for (let i = 0; i < MAP_W * MAP_H; i += 1) {
      segIds[i] = Math.min(7, segRgba[i * 4]);
    }

    ctxMap.drawImage(proxImg, 0, 0, MAP_W, MAP_H);
    const proxRgba = ctxMap.getImageData(0, 0, MAP_W, MAP_H).data;
    const proxU8 = new Uint8Array(MAP_W * MAP_H);
    for (let i = 0; i < MAP_W * MAP_H; i += 1) {
      proxU8[i] = proxRgba[i * 4];
    }

    const decoded = { origImg, origRgba, graySmall, segIds, proxU8 };
    state.decodedCache.set(scene.id, decoded);
    return decoded;
  }

  // Fast 3x3 morphological opening (erosion -> dilation) for marine-snow speckle removal
  function morphOpen3x3(src, w, h) {
    const eroded = new Uint8Array(w * h);
    const opened = new Uint8Array(w * h);
    for (let y = 0; y < h; y += 1) {
      const y0 = y > 0 ? y - 1 : 0;
      const y1 = y < h - 1 ? y + 1 : h - 1;
      for (let x = 0; x < w; x += 1) {
        const x0 = x > 0 ? x - 1 : 0;
        const x1 = x < w - 1 ? x + 1 : w - 1;
        let mn = 255;
        for (let yy = y0; yy <= y1; yy += 1) {
          const row = yy * w;
          for (let xx = x0; xx <= x1; xx += 1) {
            const v = src[row + xx];
            if (v < mn) mn = v;
          }
        }
        eroded[y * w + x] = mn;
      }
    }
    for (let y = 0; y < h; y += 1) {
      const y0 = y > 0 ? y - 1 : 0;
      const y1 = y < h - 1 ? y + 1 : h - 1;
      for (let x = 0; x < w; x += 1) {
        const x0 = x > 0 ? x - 1 : 0;
        const x1 = x < w - 1 ? x + 1 : w - 1;
        let mx = 0;
        for (let yy = y0; yy <= y1; yy += 1) {
          const row = yy * w;
          for (let xx = x0; xx <= x1; xx += 1) {
            const v = eroded[row + xx];
            if (v > mx) mx = v;
          }
        }
        opened[y * w + x] = mx;
      }
    }
    return opened;
  }

  function percentileU8(values, pct) {
    if (!values.length) return 0;
    // Counting histogram (O(N) exact percentile for 0..255!)
    const hist = new Int32Array(256);
    for (let i = 0; i < values.length; i += 1) hist[values[i]] += 1;
    const target = Math.floor((pct / 100) * (values.length - 1));
    let acc = 0;
    for (let b = 0; b < 256; b += 1) {
      acc += hist[b];
      if (acc > target) return b / 255.0;
    }
    return 1.0;
  }

  function computeControl(segIds, proxU8, gamma, stopTh, ignoreDepth = false) {
    const n = MAP_W * MAP_H;
    const rawU8 = new Uint8Array(n);
    const powLut = new Float32Array(256);
    for (let i = 0; i < 256; i += 1) {
      powLut[i] = ignoreDepth ? 1.0 : Math.pow(i / 255.0, gamma);
    }
    for (let i = 0; i < n; i += 1) {
      const r = RISK_WEIGHTS[segIds[i]] * powLut[proxU8[i]];
      rawU8[i] = Math.min(255, Math.max(0, Math.round(r * 255)));
    }
    const riskU8 = morphOpen3x3(rawU8, MAP_W, MAP_H);

    // 3x3 sector P95
    const rEdges = [0, Math.floor(MAP_H / 3), Math.floor((2 * MAP_H) / 3), MAP_H];
    const cEdges = [0, Math.floor(MAP_W / 3), Math.floor((2 * MAP_W) / 3), MAP_W];
    const grid = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    for (let r = 0; r < 3; r += 1) {
      for (let c = 0; c < 3; c += 1) {
        const hist = new Int32Array(256);
        let cnt = 0;
        for (let y = rEdges[r]; y < rEdges[r + 1]; y += 1) {
          const row = y * MAP_W;
          for (let x = cEdges[c]; x < cEdges[c + 1]; x += 1) {
            hist[riskU8[row + x]] += 1;
            cnt += 1;
          }
        }
        const target = Math.floor(0.95 * Math.max(0, cnt - 1));
        let acc = 0;
        let p95 = 0;
        for (let b = 0; b < 256; b += 1) {
          acc += hist[b];
          if (acc > target) { p95 = b / 255.0; break; }
        }
        grid[r][c] = p95;
      }
    }

    const sCenter = grid[1][1];
    const sLeft = 0.20 * grid[0][0] + 0.65 * grid[1][0] + 0.15 * grid[2][0];
    const sRight = 0.20 * grid[0][2] + 0.65 * grid[1][2] + 0.15 * grid[2][2];
    const sTop = 0.25 * grid[0][0] + 0.50 * grid[0][1] + 0.25 * grid[0][2];
    const sBottom = 0.20 * grid[2][0] + 0.60 * grid[2][1] + 0.20 * grid[2][2];
    const forwardRisk = Math.max(grid[1][1], 0.85 * grid[1][0], 0.85 * grid[1][2], 0.70 * grid[0][1]);

    // Diver proximity in central 2/3 band
    const diverVals = [];
    const yA = Math.floor(MAP_H / 6), yB = Math.floor((5 * MAP_H) / 6);
    const xA = Math.floor(MAP_W / 6), xB = Math.floor((5 * MAP_W) / 6);
    for (let y = yA; y < yB; y += 1) {
      const row = y * MAP_W;
      for (let x = xA; x < xB; x += 1) {
        if (segIds[row + x] === 1) diverVals.push(riskU8[row + x]);
      }
    }
    const diverRisk = diverVals.length >= 12 ? percentileU8(diverVals, 95) : 0.0;

    // Dominant hazard in center sector
    const clsSum = new Float64Array(8);
    const clsCnt = new Int32Array(8);
    let centerTotal = 0;
    for (let y = rEdges[1]; y < rEdges[2]; y += 1) {
      const row = y * MAP_W;
      for (let x = cEdges[1]; x < cEdges[2]; x += 1) {
        const cid = segIds[row + x];
        clsCnt[cid] += 1;
        clsSum[cid] += riskU8[row + x] / 255.0;
        centerTotal += 1;
      }
    }
    let bestCls = "BW";
    let bestScore = 0.02;
    for (let cid = 1; cid < 8; cid += 1) {
      if (clsCnt[cid] > 0) {
        const score = (clsSum[cid] / clsCnt[cid]) * Math.pow(clsCnt[cid] / Math.max(1, centerTotal), 0.35);
        if (score > bestScore) { bestScore = score; bestCls = CLASS_CODES[cid]; }
      }
    }

    const avoidTh = Math.min(0.28, stopTh * 0.65);
    const reverseTh = Math.max(0.78, stopTh + 0.18);
    const yaw = clamp(1.65 * (sLeft - sRight), -1.0, 1.0);
    const effHeave = sBottom > sTop ? Math.max(0, sBottom - 0.30) - sTop : sBottom - sTop;
    const heave = clamp(1.35 * effHeave, -1.0, 1.0);

    let status = "CRUISE";
    let surge = clamp(1.0 - 0.5 * sCenter, 0.65, 1.0);
    let advisory = "전방 항로가 안전합니다. 정상 순항 속도를 유지합니다.";

    if (diverRisk >= stopTh * 0.78) {
      status = "YIELD TO DIVER";
      surge = 0.0;
      advisory = "근접 다이버가 감지되었습니다. 전진을 정지하고 안전 거리를 유지하며 양보합니다.";
    } else if (sCenter >= reverseTh) {
      status = "STOP";
      surge = -0.35;
      advisory = "전방 중앙 충돌 위험이 매우 높습니다. 역추진 제동을 작동합니다.";
    } else if (sCenter >= stopTh) {
      status = "STOP";
      surge = 0.0;
      advisory = "전방 중앙 위험도가 정지 임계값을 초과하여 전진을 중단합니다.";
    } else if (sCenter >= avoidTh || forwardRisk >= avoidTh * 1.25 || Math.abs(yaw) >= 0.28) {
      status = "AVOID";
      surge = clamp(1.0 - (sCenter / Math.max(stopTh, 1e-4)) * 0.85, 0.15, 0.90);
      const steerDir = yaw > 0.08 ? "우측 회피" : yaw < -0.08 ? "좌측 회피" : "중앙 유지";
      const vertDir = heave > 0.08 ? "상승" : heave < -0.08 ? "하강" : "수심 유지";
      advisory = `전방 장애물(${CLASS_KO[bestCls] || bestCls}) 감지 — ${steerDir} 및 ${vertDir} 조향을 수행합니다.`;
    }

    return {
      riskU8,
      cmd: {
        status, surge, yaw, heave,
        center_risk: sCenter,
        diver_risk: diverRisk,
        sector_grid: grid,
        dominant_hazard_class: bestCls,
        advisory,
      },
    };
  }

  function renderCanvases(decoded, riskU8, cmd) {
    const { origImg, graySmall, segIds, proxU8 } = decoded;
    const stopTh = state.stopThreshold;
    const avoidTh = Math.min(0.28, stopTh * 0.65);

    // 1. Segmentation overlay
    const segImgData = ctxRenderMap.createImageData(MAP_W, MAP_H);
    const sd = segImgData.data;
    // Draw orig on cvSeg then blend muted seg colors on top via offRenderMap
    const ctx1 = els.cvSeg.getContext("2d");
    ctx1.drawImage(origImg, 0, 0, DISP_W, DISP_H);
    for (let i = 0; i < MAP_W * MAP_H; i += 1) {
      const cid = segIds[i];
      const pal = SEG_PALETTE[cid];
      const o = i * 4;
      sd[o] = pal[0];
      sd[o + 1] = pal[1];
      sd[o + 2] = pal[2];
      sd[o + 3] = cid === 0 ? 44 : 128;
    }
    ctxRenderMap.putImageData(segImgData, 0, 0);
    ctx1.imageSmoothingEnabled = true;
    ctx1.drawImage(offRenderMap, 0, 0, DISP_W, DISP_H);

    // 2. Depth CIVIDIS map
    const depthImgData = ctxRenderMap.createImageData(MAP_W, MAP_H);
    const dd = depthImgData.data;
    for (let i = 0; i < MAP_W * MAP_H; i += 1) {
      const rgb = CIVIDIS_LUT[proxU8[i]];
      const o = i * 4;
      dd[o] = rgb[0];
      dd[o + 1] = rgb[1];
      dd[o + 2] = rgb[2];
      dd[o + 3] = 255;
    }
    ctxRenderMap.putImageData(depthImgData, 0, 0);
    const ctx2 = els.cvDepth.getContext("2d");
    ctx2.imageSmoothingEnabled = true;
    ctx2.drawImage(offRenderMap, 0, 0, DISP_W, DISP_H);

    // 3. 2.5D Fused Risk map
    const riskImgData = ctxRenderMap.createImageData(MAP_W, MAP_H);
    const rd = riskImgData.data;
    for (let i = 0; i < MAP_W * MAP_H; i += 1) {
      const rgb = RISK_LUT[riskU8[i]];
      const g = graySmall[i] * 0.65;
      const o = i * 4;
      rd[o] = Math.round(g * 0.28 + rgb[0] * 0.72);
      rd[o + 1] = Math.round(g * 0.28 + rgb[1] * 0.72);
      rd[o + 2] = Math.round(g * 0.28 + rgb[2] * 0.72);
      rd[o + 3] = 255;
    }
    ctxRenderMap.putImageData(riskImgData, 0, 0);
    const ctx3 = els.cvRisk.getContext("2d");
    ctx3.imageSmoothingEnabled = true;
    ctx3.drawImage(offRenderMap, 0, 0, DISP_W, DISP_H);

    // 4. 3x3 Sector Grid & Steering HUD
    const ctx4 = els.cvHud.getContext("2d");
    ctx4.drawImage(origImg, 0, 0, DISP_W, DISP_H);
    // Subtle risk tint
    const tintData = ctxRenderMap.createImageData(MAP_W, MAP_H);
    const td = tintData.data;
    for (let i = 0; i < MAP_W * MAP_H; i += 1) {
      const u = riskU8[i];
      const rgb = RISK_LUT[u];
      const o = i * 4;
      td[o] = rgb[0];
      td[o + 1] = rgb[1];
      td[o + 2] = rgb[2];
      td[o + 3] = Math.round((u / 255) * 105);
    }
    ctxRenderMap.putImageData(tintData, 0, 0);
    ctx4.drawImage(offRenderMap, 0, 0, DISP_W, DISP_H);

    // 3x3 grid lines
    const rx = [0, DISP_W / 3, (2 * DISP_W) / 3, DISP_W];
    const ry = [0, DISP_H / 3, (2 * DISP_H) / 3, DISP_H];
    ctx4.strokeStyle = "rgba(228, 231, 236, 0.65)";
    ctx4.lineWidth = 1;
    ctx4.beginPath();
    ctx4.moveTo(rx[1], 0); ctx4.lineTo(rx[1], DISP_H);
    ctx4.moveTo(rx[2], 0); ctx4.lineTo(rx[2], DISP_H);
    ctx4.moveTo(0, ry[1]); ctx4.lineTo(DISP_W, ry[1]);
    ctx4.moveTo(0, ry[2]); ctx4.lineTo(DISP_W, ry[2]);
    ctx4.stroke();

    // Sector P95 badges
    ctx4.font = "600 11px ui-monospace, SFMono-Regular, Menlo, monospace";
    for (let r = 0; r < 3; r += 1) {
      for (let c = 0; c < 3; c += 1) {
        const v = cmd.sector_grid[r][c];
        const bg = v >= stopTh ? "rgba(184,74,74,0.82)" : v >= avoidTh ? "rgba(183,129,58,0.82)" : "rgba(30,41,59,0.75)";
        const bx = rx[c + 1] - 42;
        const by = ry[r + 1] - 24;
        ctx4.fillStyle = bg;
        ctx4.beginPath();
        ctx4.roundRect(bx, by, 36, 18, 5);
        ctx4.fill();
        ctx4.fillStyle = "#F8FAFC";
        ctx4.fillText(v.toFixed(2), bx + 5, by + 13);
      }
    }

    // Center reticle & steering arrow
    const cx = DISP_W / 2, cy = DISP_H / 2;
    const sColor = statusHex(cmd.status);
    ctx4.strokeStyle = "#F8FAFC";
    ctx4.lineWidth = 1.5;
    ctx4.beginPath();
    ctx4.arc(cx, cy, 5, 0, Math.PI * 2);
    ctx4.stroke();

    const maxLen = Math.min(DISP_W, DISP_H) * 0.28;
    let dx = cmd.yaw * maxLen;
    let dy = -cmd.heave * maxLen;
    if ((cmd.status === "STOP" || cmd.status === "YIELD TO DIVER") && Math.abs(dx) < 8 && Math.abs(dy) < 8) {
      ctx4.strokeStyle = sColor;
      ctx4.lineWidth = 2.5;
      ctx4.beginPath();
      ctx4.arc(cx, cy, 26, 0, Math.PI * 2);
      ctx4.stroke();
    } else {
      if (Math.abs(dx) < 6 && Math.abs(dy) < 6) dy = -34;
      const ex = cx + dx, ey = cy + dy;
      const angle = Math.atan2(dy, dx);
      const drawArrow = (color, width) => {
        ctx4.strokeStyle = color;
        ctx4.fillStyle = color;
        ctx4.lineWidth = width;
        ctx4.beginPath();
        ctx4.moveTo(cx, cy);
        ctx4.lineTo(ex, ey);
        ctx4.stroke();
        ctx4.beginPath();
        ctx4.moveTo(ex, ey);
        ctx4.lineTo(ex - 11 * Math.cos(angle - 0.42), ey - 11 * Math.sin(angle - 0.42));
        ctx4.lineTo(ex - 11 * Math.cos(angle + 0.42), ey - 11 * Math.sin(angle + 0.42));
        ctx4.closePath();
        ctx4.fill();
      };
      drawArrow("rgba(248,250,252,0.92)", 4.2);
      drawArrow(sColor, 2.4);
    }

    // Top-left HUD capsule (Korean status + numeric telemetry)
    ctx4.fillStyle = "rgba(17, 24, 39, 0.82)";
    ctx4.beginPath();
    ctx4.roundRect(10, 10, 232, 46, 9);
    ctx4.fill();
    ctx4.fillStyle = sColor;
    ctx4.beginPath();
    ctx4.arc(22, 24, 4, 0, Math.PI * 2);
    ctx4.fill();
    ctx4.fillStyle = "#F8FAFC";
    ctx4.font = "600 12px 'Noto Sans KR', sans-serif";
    ctx4.fillText(statusLabel(cmd.status), 32, 28);
    ctx4.fillStyle = "#CBD5E1";
    ctx4.font = "500 10.5px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx4.fillText(`SURGE ${fmtSigned(cmd.surge)} | YAW ${fmtSigned(cmd.yaw)} | HEAVE ${fmtSigned(cmd.heave)}`, 18, 46);
  }

  function renderTelemetry(cmd, base2d) {
    const color = statusHex(cmd.status);
    applyStatusBadge(els.topStatusBadge, cmd.status);
    applyStatusBadge(els.kpiStatusPill, cmd.status);
    applyStatusBadge(els.panelStatusPill, cmd.status);

    els.kpiCenterRisk.textContent = `위험도 ${cmd.center_risk.toFixed(2)}`;
    els.kpiCompare2d.textContent = `2D 기준: ${statusLabel(base2d.status)} (위험도 ${base2d.center_risk.toFixed(2)})`;
    els.compare2dVal.textContent = statusLabel(base2d.status);
    els.compare25dVal.textContent = statusLabel(cmd.status);
    els.compareDiverVal.textContent = cmd.diver_risk.toFixed(2);
    const hz = CLASS_KO[cmd.dominant_hazard_class] || cmd.dominant_hazard_class;
    els.dominantHazardTag.textContent = `주요 위험: ${hz} (${cmd.dominant_hazard_class})`;
    els.advisoryText.textContent = cmd.advisory;

    const maxR = 58;
    const tx = 90 + cmd.yaw * maxR;
    const ty = 90 - cmd.heave * maxR;
    els.compassVec.setAttribute("x2", tx.toFixed(1));
    els.compassVec.setAttribute("y2", ty.toFixed(1));
    els.compassVec.style.stroke = color;
    els.compassTip.setAttribute("cx", tx.toFixed(1));
    els.compassTip.setAttribute("cy", ty.toFixed(1));
    els.compassTip.style.fill = color;

    els.valSurge.textContent = fmtSigned(cmd.surge);
    els.valYaw.textContent = fmtSigned(cmd.yaw);
    els.valHeave.textContent = fmtSigned(cmd.heave);

    const surgePct = clamp(((cmd.surge + 0.5) / 1.5) * 100, 0, 100);
    els.barSurge.style.left = "0%";
    els.barSurge.style.width = `${surgePct.toFixed(1)}%`;
    els.barSurge.style.background = color;

    const setCentered = (bar, val) => {
      const c = clamp(val, -1, 1);
      const w = Math.abs(c) * 50;
      bar.style.left = c >= 0 ? "50%" : `${(50 - w).toFixed(1)}%`;
      bar.style.width = `${w.toFixed(1)}%`;
      bar.style.background = color;
    };
    setCentered(els.barYaw, cmd.yaw);
    setCentered(els.barHeave, cmd.heave);

    const labels = [["좌상", "중앙상", "우상"], ["좌측", "중앙", "우측"], ["좌하", "중앙하", "우하"]];
    const stopTh = state.stopThreshold;
    const avoidTh = Math.min(0.28, stopTh * 0.65);
    const cells = [];
    for (let r = 0; r < 3; r += 1) {
      for (let c = 0; c < 3; c += 1) {
        const v = cmd.sector_grid[r][c];
        const cls = v >= stopTh ? "risk-danger" : v >= avoidTh ? "risk-avoid" : "risk-safe";
        cells.push(`<div class="sector-cell ${cls}"><span class="sector-pos">${labels[r][c]}</span><span class="sector-val mono">${v.toFixed(2)}</span></div>`);
      }
    }
    els.sectorMatrix.innerHTML = cells.join("");
  }

  function renderEmaChart() {
    const frames = BUNDLE.sequence_demo?.frames || [];
    if (frames.length < 2) return;
    const alpha = state.emaAlpha;
    let emaYaw = frames[0].raw_yaw;
    const rawArr = [];
    const emaArr = [];
    frames.forEach((f, i) => {
      const r = Number(f.raw_yaw);
      emaYaw = i === 0 ? r : alpha * r + (1 - alpha) * emaYaw;
      rawArr.push(r);
      emaArr.push(emaYaw);
    });
    let rj = 0, ej = 0;
    for (let i = 1; i < rawArr.length; i += 1) {
      rj += Math.abs(rawArr[i] - rawArr[i - 1]);
      ej += Math.abs(emaArr[i] - emaArr[i - 1]);
    }
    const pct = rj > 1e-6 ? ((rj - ej) / rj) * 100 : 0;

    const W = 680, H = 150, padX = 24, padY = 18;
    const toX = (i) => padX + (i / (rawArr.length - 1)) * (W - padX * 2);
    const toY = (v) => padY + ((1 - clamp(v, -1, 1)) / 2) * (H - padY * 2);
    const rawPts = rawArr.map((v, i) => `${toX(i).toFixed(1)},${toY(v).toFixed(1)}`).join(" ");
    const emaPts = emaArr.map((v, i) => `${toX(i).toFixed(1)},${toY(v).toFixed(1)}`).join(" ");
    const midY = toY(0).toFixed(1);

    els.emaSvg.innerHTML = `
      <line x1="${padX}" y1="${midY}" x2="${W - padX}" y2="${midY}" stroke="#D0D5DD" stroke-width="1" />
      <text x="4" y="${padY + 4}" font-size="10" fill="#667085" font-family="monospace">+1</text>
      <text x="8" y="${Number(midY) + 3}" font-size="10" fill="#667085" font-family="monospace">0</text>
      <text x="4" y="${H - padY + 4}" font-size="10" fill="#667085" font-family="monospace">-1</text>
      <polyline fill="none" stroke="#98A2B3" stroke-width="1.8" stroke-dasharray="5 4" points="${rawPts}" />
      <polyline fill="none" stroke="#2E6F6D" stroke-width="2.4" stroke-linejoin="round" points="${emaPts}" />
    `;
    els.emaJitterPill.textContent = `Yaw 지터 -${pct.toFixed(1)}% (α=${alpha.toFixed(2)})`;
  }

  async function updateActiveScene() {
    const scene = BUNDLE.scenes.find((s) => s.id === state.sceneId) || BUNDLE.scenes[0];
    if (!scene) return;
    const t0 = performance.now();
    const decoded = await decodeScene(scene);
    const res25d = computeControl(decoded.segIds, decoded.proxU8, state.gamma, state.stopThreshold, false);
    const res2d = computeControl(decoded.segIds, decoded.proxU8, 1.0, state.stopThreshold, true);
    renderCanvases(decoded, res25d.riskU8, res25d.cmd);
    renderTelemetry(res25d.cmd, res2d.cmd);
    const dt = performance.now() - t0;
    els.activeSourceTitle.textContent = scene.curated ? scene.title : `SUIM TEST · ${scene.stem} (${scene.tag})`;
    els.inferTimingBadge.textContent = `브라우저 실시간 ${dt.toFixed(1)} ms`;
  }

  function renderGallery() {
    const allScenes = BUNDLE.scenes;
    const items = state.galleryMode === "curated"
      ? allScenes.filter((s) => s.curated)
      : allScenes.filter((s) => state.category === "all" || s.category === state.category);

    els.galleryCountLabel.textContent = `${items.length}장`;
    els.sampleStrip.innerHTML = "";
    items.forEach((s) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "sample-btn" + (s.id === state.sceneId ? " active" : "");
      btn.innerHTML = `
        <img src="${s.orig}" alt="${s.title}" />
        <div class="sample-meta">
          <span class="sample-title">${s.title}</span>
          <span class="sample-tag">${s.tag}</span>
        </div>`;
      btn.addEventListener("click", () => {
        state.sceneId = s.id;
        renderGallery();
        updateActiveScene();
      });
      els.sampleStrip.appendChild(btn);
    });
  }

  function renderMetrics() {
    const m = BUNDLE.metrics;
    const seg = m.segmentation;
    const av = m.avoidance_comparison;
    const bench = m.benchmark;

    els.kpiMiou.textContent = `${seg.miou_pct.toFixed(1)}%`;
    els.kpiPixelAcc.textContent = `픽셀 정확도 ${seg.pixel_acc_pct.toFixed(1)}% · ${seg.image_size}px`;
    els.kpiReduction.textContent = `-${av.false_stop_reduction_pct.toFixed(1)}%`;
    els.kpiReductionSub.textContent = `원거리 정지 ${av.distant_2d_false_stops}건 → ${av.distant_25d_stops}건 (N=${av.distant_obstacle_scenes})`;
    els.kpiFps.textContent = `${bench.fp16.fps.toFixed(1)} FPS`;
    els.kpiLatency.textContent = `평균 ${bench.fp16.mean_latency_ms.toFixed(1)} ms · P95 ${bench.fp16.p95_latency_ms.toFixed(1)} ms`;
    els.evalMiouPill.textContent = `mIoU ${seg.miou_pct.toFixed(2)}%`;
    els.evalTestCount.textContent = `SUIM 테스트 ${m.dataset.test_images}장`;
    els.benchSpeedupPill.textContent = `FP16 P95 ${bench.fp16.p95_latency_ms.toFixed(1)} ms`;

    els.classLegend.innerHTML = "";
    m.palette.forEach((cls) => {
      const span = document.createElement("span");
      span.className = "legend-item";
      span.innerHTML = `<i class="legend-swatch" style="background:${cls.color}"></i><strong>${cls.code}</strong> ${cls.name} <span class="mono">(W=${cls.weight.toFixed(1)})</span>`;
      els.classLegend.appendChild(span);
    });

    els.iouBars.innerHTML = "";
    m.palette.forEach((cls) => {
      const iou = Number(seg.per_class_iou[cls.code] || 0) * 100;
      const row = document.createElement("div");
      row.className = "iou-row";
      row.innerHTML = `
        <div class="iou-name" title="${cls.name}">
          <i class="legend-swatch" style="background:${cls.color}"></i>
          <span><strong>${cls.code}</strong> ${cls.name}</span>
        </div>
        <div class="iou-track"><div class="iou-fill" style="width:${clamp(iou, 0, 100).toFixed(1)}%;background:${cls.color}"></div></div>
        <div class="iou-val mono">${iou.toFixed(1)}%</div>`;
      els.iouBars.appendChild(row);
    });

    const d2 = av.status_distribution_2d || {};
    const d25 = av.status_distribution_25d || {};
    const rows = [
      ["원거리 장애물 불필요 정지 (STOP)", `${av.distant_2d_false_stops}건`, `${av.distant_25d_stops}건`, `-${av.false_stop_reduction_pct.toFixed(1)}%`],
      ["원거리 장애물 불필요 경고 전체", `${av.distant_2d_false_alerts}건`, `${av.distant_25d_alerts}건`, `-${av.false_alert_reduction_pct.toFixed(1)}%`],
      ["전체 정지·다이버 양보 빈도", `${av.overall_2d_stops}건`, `${av.overall_25d_stops}건`, `-${av.overall_stop_reduction_pct.toFixed(1)}%`],
      ["정상 순항 (CRUISE) 프레임", `${d2.CRUISE || 0}건`, `${d25.CRUISE || 0}건`, `+${(d25.CRUISE || 0) - (d2.CRUISE || 0)}건`],
      ["능동 회피 (AVOID) 프레임", `${d2.AVOID || 0}건`, `${d25.AVOID || 0}건`, `${(d25.AVOID || 0) - (d2.AVOID || 0) >= 0 ? "+" : ""}${(d25.AVOID || 0) - (d2.AVOID || 0)}건`],
    ];
    els.tableAvoidance.innerHTML = rows.map(([l, a, b, d]) =>
      `<tr><td>${l}</td><td class="num">${a}</td><td class="num">${b}</td><td class="num delta-good">${d}</td></tr>`
    ).join("");

    els.tableBench.innerHTML = [["FP32 (단정밀도)", bench.fp32], ["FP16 (혼합정밀도 AMP)", bench.fp16]].map(([l, b]) =>
      `<tr><td>${l}</td><td class="num">${b.seg_ms.toFixed(2)}</td><td class="num">${b.depth_ms.toFixed(2)}</td><td class="num"><strong>${b.mean_latency_ms.toFixed(2)}</strong></td><td class="num">${b.p95_latency_ms.toFixed(2)}</td><td class="num delta-good">${b.fps.toFixed(1)}</td></tr>`
    ).join("");
  }

  function bindEvents() {
    els.tabGalleryCurated.addEventListener("click", () => {
      state.galleryMode = "curated";
      els.tabGalleryCurated.classList.add("active");
      els.tabGalleryAll.classList.remove("active");
      els.galleryBrowserBar.classList.add("hidden");
      renderGallery();
    });
    els.tabGalleryAll.addEventListener("click", () => {
      state.galleryMode = "all";
      els.tabGalleryAll.classList.add("active");
      els.tabGalleryCurated.classList.remove("active");
      els.galleryBrowserBar.classList.remove("hidden");
      renderGallery();
    });
    els.categoryFilters.querySelectorAll(".filter-pill").forEach((pill) => {
      pill.addEventListener("click", () => {
        state.category = pill.dataset.cat;
        els.categoryFilters.querySelectorAll(".filter-pill").forEach((p) => p.classList.toggle("active", p === pill));
        renderGallery();
      });
    });
    els.btnRandomScene.addEventListener("click", () => {
      const pick = BUNDLE.scenes[Math.floor(Math.random() * BUNDLE.scenes.length)];
      if (pick) {
        state.sceneId = pick.id;
        renderGallery();
        updateActiveScene();
      }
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
          panels.forEach((p) => p.classList.toggle("hidden", p.dataset.panel !== mode));
        }
      });
    });

    els.sliderGamma.addEventListener("input", () => {
      state.gamma = parseFloat(els.sliderGamma.value);
      els.valGamma.textContent = state.gamma.toFixed(1);
      updateActiveScene();
    });
    els.sliderStop.addEventListener("input", () => {
      state.stopThreshold = parseFloat(els.sliderStop.value);
      els.valStop.textContent = state.stopThreshold.toFixed(2);
      updateActiveScene();
    });
    els.sliderEma.addEventListener("input", () => {
      state.emaAlpha = parseFloat(els.sliderEma.value);
      els.valEma.textContent = state.emaAlpha.toFixed(2);
      renderEmaChart();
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
      updateActiveScene();
      renderEmaChart();
    });
  }

  // Update category counts on filter pills
  const counts = { all: BUNDLE.scenes.length, d: 0, f: 0, w: 0, n: 0 };
  BUNDLE.scenes.forEach((s) => { counts[s.category] = (counts[s.category] || 0) + 1; });
  const catNames = { all: "전체", d: "다이버", f: "어류·산호", w: "난파선", n: "로봇·기타" };
  els.categoryFilters.querySelectorAll(".filter-pill").forEach((p) => {
    const c = p.dataset.cat;
    p.textContent = `${catNames[c]} (${counts[c] || 0})`;
  });
  els.tabGalleryAll.textContent = `전체 ${BUNDLE.scenes.length}장`;

  bindEvents();
  renderMetrics();
  renderGallery();
  renderEmaChart();
  updateActiveScene();
})();
