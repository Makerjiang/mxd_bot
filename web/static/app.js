(function () {
  "use strict";

  var STATE_MS = 1000;
  var LEASE_MS = 1500;
  var FRAME_MS = 120;
  var LIVE_MS = 60;
  var LOG_MS = 1000;

  var S = {
    tab: "overview",
    state: null,
    override: false,
    gen: 0,
    previewOn: false,
    leaseTimer: null,
    frameTimer: null,
    liveTimer: null,
    stateTimer: null,
    logTimer: null,
    alive: true,
    prevUrl: null,
    miniUrl: null,
    topo: null,
    topoReady: false,
    vb: { x: 0, y: 0, w: 800, h: 600 },
    drag: null,
    lastLog: 0,
    liveCount: 0,
    refreshTick: 0,
    skillsSig: "",
    dirtySkills: {},
    keysSig: "",
    activeSkill: 0,
    frameDrawn: false,
    cropMode: false,
    lockedCrop: null,
    cropDraft: null,
    baseFrame: null,
    draggingCrop: false,
    featureMode: false,
    featureDraft: null,
    draggingFeature: false,
    miniMode: false,
    miniDraft: null,
    miniRect: null,
    draggingMini: false,
    mapListLoaded: false
  };

  var SVG_NS = "http://www.w3.org/2000/svg";

  function $(id) {
    return document.getElementById(id);
  }

  function log(msg) {
    var box = $("log-box");
    if (!box) return;
    var now = new Date();
    var pad = function (n) { return (n < 10 ? "0" : "") + n; };
    var ts = pad(now.getHours()) + ":" + pad(now.getMinutes()) + ":" + pad(now.getSeconds());
    box.textContent += "[" + ts + "] " + msg + "\n";
    var lines = box.textContent.split("\n");
    if (lines.length > 200) {
      box.textContent = lines.slice(lines.length - 200).join("\n");
    }
    box.scrollTop = box.scrollHeight;
  }

  function setText(id, value) {
    var el = $(id);
    if (el) el.textContent = value;
  }

  function setBadge(el, text, cls) {
    if (!el) return;
    el.textContent = text;
    el.className = "badge " + cls;
  }

  function setError(msg) {
    var el = $("error-banner");
    if (!el) return;
    if (S.override || !msg) {
      el.classList.add("hidden");
      el.textContent = "";
      return;
    }
    el.textContent = msg;
    el.classList.remove("hidden");
  }

  function fetchJson(path, options) {
    return fetch(path, options || { cache: "no-store" }).then(function (resp) {
      return resp.json().then(function (data) {
        return { status: resp.status, ok: resp.ok, data: data };
      });
    });
  }

  function command(action, params) {
    var body = { action: action };
    if (params) {
      Object.keys(params).forEach(function (k) { body[k] = params[k]; });
    }
    return fetchJson("/api/command", {
      method: "POST",
      headers: { "Content-Type": "application/json", "Sec-Fetch-Site": "same-origin" },
      body: JSON.stringify(body)
    }).then(function (r) { return r.data || { ok: false }; });
  }

  // ---- override card ----
  function fmtTime(ts) {
    if (!ts) return "-";
    var d = new Date(ts * 1000);
    return d.toLocaleTimeString();
  }

  function enterOverride(st) {
    if (S.override) return;
    S.override = true;
    S.gen += 1;
    stopPreviewTimers();
    stopLiveTimer();
    setError("");
    var card = $("override-card");
    setText("ov-game", "类型: " + (st.override_game_type || "-"));
    setText("ov-phase", "阶段: " + (st.override_phase || "-"));
    setText("ov-since", "开始时间: " + fmtTime(st.override_started_at));
    if (card) card.classList.remove("hidden");
    setBadge($("badge-ov"), "小游戏接管中", "badge-ov");
    var ov = $("badge-ov");
    if (ov) ov.classList.remove("hidden");
    log("检测到高优接管，暂停画面/拓扑轮询");
  }

  function exitOverride() {
    if (!S.override) return;
    S.override = false;
    S.gen += 1;
    var card = $("override-card");
    if (card) card.classList.add("hidden");
    var ov = $("badge-ov");
    if (ov) ov.classList.add("hidden");
    if (S.previewOn) startPreviewTimers();
    if (S.tab === "topology") startLiveTimer();
    log("接管结束，自动恢复轮询");
  }

  // ---- state ----
  function applyState(st) {
    if (!st) return;
    S.state = st;
    var wasOverride = S.override;
    if (st.override_active && !wasOverride) {
      enterOverride(st);
    } else if (!st.override_active && wasOverride) {
      exitOverride();
    } else if (st.override_active) {
      setText("ov-game", "类型: " + (st.override_game_type || "-"));
      setText("ov-phase", "阶段: " + (st.override_phase || "-"));
      setText("ov-since", "开始时间: " + fmtTime(st.override_started_at));
    }

    var startBtn = $("btn-start");
    var stopBtn = $("btn-stop");
    var pendingMode = st.pending_patrol_mode || "";
    var scriptActive = !!(st.running && (pendingMode || (st.patrol_mode && st.patrol_mode !== "off")));
    if (st.running) {
      setBadge($("badge-run"), "运行中", "badge-on");
    } else {
      setBadge($("badge-run"), "未运行", "badge-off");
    }
    // 引擎启动用于实时预览/自动 OCR；点击“启动脚本”才真正开启打怪/巡逻
    if (startBtn) startBtn.disabled = scriptActive;
    if (stopBtn) stopBtn.disabled = !scriptActive;
    setBadge($("badge-mode"), st.mode || "idle", st.paused ? "badge-idle" : "badge-active");
    setText("st-mode", pendingMode ? ("等待地图/" + pendingMode) : (st.mode || "-"));
    setText("st-paused", st.override_active ? "override" : (st.human_paused ? "human" : "-"));
    var mapTxt = st.map_name ? (st.map_name + " (" + st.map_id + ")") : "-";
    if (!st.map_name) {
      if (pendingMode) mapTxt = "等待自动识别地图…";
      if (st.map_ocr_error) mapTxt += " | OCR异常:" + st.map_ocr_error;
      else if (st.map_ocr_text) mapTxt += " | OCR:" + st.map_ocr_text;
    }
    setText("st-map", mapTxt);
    var pos = st.position || [0, 0];
    setText("st-pos", pos[0] + ", " + pos[1]);
    var fname = st.facing_name || (st.facing === 1 ? "right" : (st.facing === -1 ? "left" : ""));
  var fzh = fname === "right" ? "右" : (fname === "left" ? "左" : "-");
  var faceTxt = fzh;
  if (st.facing_confidence != null) faceTxt += " · 置信" + Number(st.facing_confidence).toFixed(2);
  if (st.is_facing_locked) faceTxt += " · 攻击锁定";
  if (st.facing_source) faceTxt += " · " + st.facing_source;
  setText("st-facing", faceTxt);
    setText("st-fps", (st.capture_fps || 0) + " fps");
    setText("st-objects", String(st.objects || 0));
    setText("st-tick", (st.last_tick_ms || 0) + " ms");
    setText("st-ticks", String(st.ticks || 0));
    setText("st-auto", st.auto_combat ? "开" : "关");
    setText("st-casts", String(st.cast_count || 0));
    setText("st-last-skill", st.last_skill || "-");
    setText("st-random", String(st.random_ms === undefined ? "-" : st.random_ms) + " ms");
    S.lockedCrop = Array.isArray(st.capture_crop_norm) ? st.capture_crop_norm.slice() : null;
    var rawSize = Array.isArray(st.raw_size) ? st.raw_size : [0, 0];
    var cropSize = Array.isArray(st.crop_size) ? st.crop_size : [0, 0];
    setText("st-crop", S.lockedCrop
      ? ("已锁定 " + cropSize[0] + "x" + cropSize[1])
      : ("全画面 " + rawSize[0] + "x" + rawSize[1]));
    var rc = st.recognition || {};
    if (rc.method) {
      var selRecog = $("sel-recognition");
      if (selRecog && document.activeElement !== selRecog) selRecog.value = rc.method;
      setText("recog-hint", (rc.name || rc.method) + " · 类别 " + (rc.num_classes || 0) +
        (rc.ok ? " · 已加载" : (" · 异常:" + (rc.error || "未加载"))));
    }
    var flt = (st.vision && st.vision.filter) || null;
    var rejected = 0;
    if (flt) {
      rejected = (flt.rej_conf || 0) + (flt.rej_size || 0) + (flt.rej_roi || 0) +
        (flt.rej_source || 0) + (flt.rej_unstable || 0);
    }
    setText("st-filter", (st.objects || 0) + " / " + rejected);
    setText("st-town", st.target_blocked ? ("拦截:" + (st.target_block_reason || "town")) : "否");
    var ca = st.character_anchor || {};
    if (ca.configured) {
      var tplSize = Array.isArray(ca.template_size) ? (ca.template_size[0] + "x" + ca.template_size[1]) : "-";
      var stdTxt = ca.standard === "nameplate" ? "名牌" : (ca.standard === "fullbody" ? "全身" : "自动");
      var featTxt = "已设置 " + tplSize + " · 标准:" + stdTxt;
      if (ca.detected) {
        featTxt += " · 已识别" + (ca.used ? "（无黄点兜底）" : "");
      } else {
        featTxt += " · 未识别";
      }
      setText("st-anchor", featTxt);
      var scr = Array.isArray(ca.screen) ? ("，屏幕脚点 " + Math.round(ca.screen[0]) + "," + Math.round(ca.screen[1])) : "";
      setText("feat-hint", "角色特征：" + featTxt + "，匹配度 " +
        (typeof ca.score === "number" ? ca.score.toFixed(2) : "-") + scr);
    } else {
      setText("st-anchor", "未设置");
      setText("feat-hint", "角色特征：未设置（无黄点兜底）；点击“框选角色特征”后在实时画面上框住角色名牌或明显服饰，再点“保存角色特征”。");
    }
    setText("st-loc", st.localization_source === "minimap" ? "小地图黄点" :
      (st.localization_source === "character_anchor" ? "角色特征（无黄点）" : "无"));
    renderMinimapOverlay(st);
    setText("crop-hint", S.lockedCrop
      ? ("窗口锁定：" + S.lockedCrop.join(", ") + "  → 裁剪后 " + cropSize[0] + "x" + cropSize[1])
      : "窗口锁定：未锁定（全画面 " + rawSize[0] + "x" + rawSize[1] + "）；点击“框选游戏窗口”后在预览画面上拖拽选择游戏区域，再点“锁定窗口”。");
    if (flt) {
      setText("target-hint",
        "目标过滤：通过 " + (flt.out || 0) + " / 输入 " + (flt.in || 0) +
        " ｜ 低置信 " + (flt.rej_conf || 0) + " ｜ 尺寸 " + (flt.rej_size || 0) +
        " ｜ ROI " + (flt.rej_roi || 0) + " ｜ 非YOLO/混合 " + (flt.rej_source || 0) +
        " ｜ 未稳定 " + (flt.rej_unstable || 0));
    }
    if (!S.cropMode && !S.draggingCrop) {
      S.cropDraft = S.lockedCrop ? S.lockedCrop.slice() : null;
    }
    drawOverlay();

    var status = st.status || {};
    var hp = status.hp_pct || 0;
    var mp = status.mp_pct || 0;
    var exp = status.exp_pct || 0;
    if ($("bar-hp")) $("bar-hp").style.width = Math.max(0, Math.min(100, hp)) + "%";
    if ($("bar-mp")) $("bar-mp").style.width = Math.max(0, Math.min(100, mp)) + "%";
    if ($("bar-exp")) $("bar-exp").style.width = Math.max(0, Math.min(100, exp)) + "%";
    setText("hp-text", (status.hp_text || (hp + "%")));
    setText("mp-text", (status.mp_text || (mp + "%")));
    setText("exp-text", (status.exp_text || (exp + "%")));

    setError(st.override_active ? "" : (st.error ? ("错误: " + st.error) : ""));

    var auto = $("chk-auto-combat");
    if (auto && document.activeElement !== auto) {
      auto.checked = !!st.auto_combat;
    }
    var modeSel = $("sel-patrol-mode");
    if (modeSel && document.activeElement !== modeSel && st.patrol_mode && st.patrol_mode !== "off") {
      modeSel.value = st.patrol_mode;
    }
    S.miniRect = Array.isArray(st.minimap_rect_norm) && st.minimap_rect_norm.length === 4
      ? st.minimap_rect_norm.slice() : null;
    var navp = st.nav_params || null;
    if (navp) {
      var nSpeed = $("inp-speed"); var nTp = $("inp-tp"); var nCliff = $("inp-cliff");
      if (nSpeed && document.activeElement !== nSpeed && typeof navp.speed_pct === "number") nSpeed.value = String(navp.speed_pct);
      if (nTp && document.activeElement !== nTp && typeof navp.teleport_dist_x === "number") nTp.value = String(navp.teleport_dist_x);
      if (nCliff && document.activeElement !== nCliff && typeof navp.cliff_margin_px === "number") nCliff.value = String(navp.cliff_margin_px);
    }
    var mapSel = $("sel-map-list");
    if (mapSel && document.activeElement !== mapSel && st.map_id) {
      var sid = String(st.map_id);
      var hasOpt = false;
      for (var oi = 0; oi < mapSel.options.length; oi++) {
        if (mapSel.options[oi].value === sid) { hasOpt = true; break; }
      }
      if (hasOpt) mapSel.value = sid;
    }
    var inpSel = $("sel-input-mode");
    if (inpSel && document.activeElement !== inpSel && st.input && st.input.mode) {
      inpSel.value = st.input.mode;
    }

    var skills = st.skills || [];
    var sig = skills.map(function (s) {
      return s.name + ":" + s.key + ":" + (s.kind || "") + ":" + (s.min_targets || 0) + ":" + (s.interval_s || 0);
    }).join("|");
    if (sig !== S.skillsSig) {
      S.skillsSig = sig;
      S.dirtySkills = {};
      renderSkills(skills);
    } else {
      syncSkillInputs(skills);
    }
    var keys = st.keys || {};
    var ksig = JSON.stringify(keys);
    if (ksig !== S.keysSig) {
      S.keysSig = ksig;
      renderKeyTest(keys);
      renderKeyEditor(keys);
    }
    var rms = $("inp-random-ms");
    if (rms && document.activeElement !== rms && typeof st.random_ms === "number") {
      rms.value = String(st.random_ms);
    }
    var rr = st.recognize_range;
    if (rr) {
      var rx = $("inp-recog-x");
      var ry = $("inp-recog-y");
      if (rx && document.activeElement !== rx && typeof rr.extra_x === "number") {
        rx.value = String(rr.extra_x);
      }
      if (ry && document.activeElement !== ry && typeof rr.extra_y === "number") {
        ry.value = String(rr.extra_y);
      }
    }
  }

  function refreshState() {
    fetchJson("/api/state").then(function (r) {
      if (r.status === 200 && r.data && r.data.ok) {
        setError("");
        applyState(r.data.state);
      }
    }).catch(function () {
      if (!S.override) setError("与本地控制台连接断开，正在重试...");
    });
  }

  // ---- preview lease & live canvas ----
  function acquireLease() {
    if (!S.previewOn || S.override) return;
    command("preview_acquire", {}).catch(function () {});
  }

  function fetchFrame() {
    if (!S.previewOn || S.override) return;
    var g = S.gen;
    fetch("/api/frame?t=" + Date.now(), { cache: "no-store" }).then(function (resp) {
      if (g !== S.gen || !S.previewOn || S.override) return null;
      if (resp.status === 204) {
        var ov = resp.headers.get("X-Override-Active");
        if (ov === "1") return null;
        return null;
      }
      if (resp.status === 503) {
        var empty = $("canvas-empty");
        if (empty && !S.frameDrawn) empty.textContent = "等待采集帧...";
        return null;
      }
      if (!resp.ok) throw new Error("HTTP " + resp.status);
      return resp.blob();
    }).then(function (blob) {
      if (!blob || g !== S.gen || !S.previewOn || S.override) return null;
      if (typeof createImageBitmap === "function") {
        return createImageBitmap(blob).then(function (bmp) {
          if (g !== S.gen || !S.previewOn || S.override) {
            if (bmp && bmp.close) bmp.close();
            return;
          }
          drawFrameBitmap(bmp);
          if (bmp && bmp.close) bmp.close();
        });
      }
      return blob.arrayBuffer().then(function () {
        return null;
      });
    }).catch(function (e) {
      if (S.override || g !== S.gen) return;
      var empty = $("canvas-empty");
      if (empty && !S.frameDrawn) empty.textContent = "画面获取失败";
    });
  }

  function drawFrameBitmap(bmp) {
    var canvas = $("live-canvas");
    if (!canvas) return;
    var ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.drawImage(bmp, 0, 0, canvas.width, canvas.height);
    if (!S.baseFrame) {
      S.baseFrame = document.createElement("canvas");
      S.baseFrame.width = canvas.width;
      S.baseFrame.height = canvas.height;
    }
    S.baseFrame.getContext("2d").drawImage(bmp, 0, 0, canvas.width, canvas.height);
    S.frameDrawn = true;
    var empty = $("canvas-empty");
    if (empty) empty.classList.add("hidden");
    drawOverlay();
    drawFeatureModalCanvas();
  }

  function drawOverlay() {
    var canvas = $("live-canvas");
    if (!canvas || !S.baseFrame) return;
    var ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.drawImage(S.baseFrame, 0, 0, canvas.width, canvas.height);
    var rect = S.cropMode ? S.cropDraft : S.lockedCrop;
    if (rect && rect.length === 4) {
      var x1 = Math.min(rect[0], rect[2]) * canvas.width;
      var y1 = Math.min(rect[1], rect[3]) * canvas.height;
      var x2 = Math.max(rect[0], rect[2]) * canvas.width;
      var y2 = Math.max(rect[1], rect[3]) * canvas.height;
      if (x2 - x1 >= 2 && y2 - y1 >= 2) {
        ctx.fillStyle = "rgba(0,0,0,0.48)";
        ctx.fillRect(0, 0, canvas.width, y1);
        ctx.fillRect(0, y2, canvas.width, canvas.height - y2);
        ctx.fillRect(0, y1, x1, y2 - y1);
        ctx.fillRect(x2, y1, canvas.width - x2, y2 - y1);
        ctx.strokeStyle = S.cropMode ? "#ffcc66" : "#4fd1ff";
        ctx.lineWidth = 2;
        ctx.strokeRect(x1 + 1, y1 + 1, x2 - x1 - 2, y2 - y1 - 2);
        ctx.fillStyle = S.cropMode ? "#ffcc66" : "#4fd1ff";
        ctx.font = "12px sans-serif";
        ctx.fillText(S.cropMode ? "框选游戏窗口中..." : "已锁定游戏窗口", x1 + 6, Math.max(14, y1 + 16));
      }
    }
    // 小地图框选：草稿直接是预览帧归一化；已保存框是裁剪后游戏帧归一化，需要换算到整帧
    var mdRect = null;
    if (S.miniMode && S.miniDraft) {
      mdRect = [
        Math.min(S.miniDraft[0], S.miniDraft[2]), Math.min(S.miniDraft[1], S.miniDraft[3]),
        Math.max(S.miniDraft[0], S.miniDraft[2]), Math.max(S.miniDraft[1], S.miniDraft[3])
      ];
    } else if (S.miniRect && S.miniRect.length === 4) {
      mdRect = gameRectToPreview([S.miniRect[0], S.miniRect[1],
        S.miniRect[0] + S.miniRect[2], S.miniRect[1] + S.miniRect[3]]);
    }
    if (mdRect && mdRect.length === 4) {
      var mmx1 = mdRect[0] * canvas.width;
      var mmy1 = mdRect[1] * canvas.height;
      var mmx2 = mdRect[2] * canvas.width;
      var mmy2 = mdRect[3] * canvas.height;
      if (mmx2 - mmx1 >= 2 && mmy2 - mmy1 >= 2) {
        ctx.save();
        ctx.setLineDash([5, 3]);
        ctx.strokeStyle = "#b47cff";
        ctx.lineWidth = 2;
        ctx.strokeRect(mmx1 + 1, mmy1 + 1, mmx2 - mmx1 - 2, mmy2 - mmy1 - 2);
        ctx.fillStyle = "#b47cff";
        ctx.font = "12px sans-serif";
        ctx.fillText(S.miniMode ? "框选小地图中..." : "小地图框", mmx1 + 4, Math.max(14, mmy1 - 4));
        ctx.restore();
      }
    }
    var fr = S.featureDraft;
    if (fr && fr.length === 4) {
      // 样本框坐标是裁剪后游戏画面归一化坐标，实时画布是整帧，需映射回整帧坐标
      var p1n = Math.min(fr[0], fr[2]);
      var p2n = Math.max(fr[0], fr[2]);
      var p3n = Math.min(fr[1], fr[3]);
      var p4n = Math.max(fr[1], fr[3]);
      var lc = S.lockedCrop;
      if (Array.isArray(lc) && lc.length === 4) {
        var cw = lc[2] - lc[0];
        var ch = lc[3] - lc[1];
        if (cw > 1e-4 && ch > 1e-4) {
          p1n = lc[0] + p1n * cw;
          p2n = lc[0] + p2n * cw;
          p3n = lc[1] + p3n * ch;
          p4n = lc[1] + p4n * ch;
        }
      }
      var fx1 = p1n * canvas.width;
      var fy1 = p3n * canvas.height;
      var fx2 = p2n * canvas.width;
      var fy2 = p4n * canvas.height;
      if (fx2 - fx1 >= 2 && fy2 - fy1 >= 2) {
        ctx.save();
        ctx.setLineDash([5, 3]);
        ctx.strokeStyle = "#66e28a";
        ctx.lineWidth = 2;
        ctx.strokeRect(fx1 + 1, fy1 + 1, fx2 - fx1 - 2, fy2 - fy1 - 2);
        ctx.fillStyle = "#66e28a";
        ctx.font = "12px sans-serif";
        ctx.fillText("角色特征样本", fx1 + 4, Math.max(14, fy1 - 4));
        ctx.restore();
      }
    }
    var vo = S.state && S.state.vision_overlay;
    if (vo && vo.visible) {
      var drawVBox = function (b, color, label, fill, lineWidth) {
        if (!b || b.length !== 4) return;
        var vx = b[0] * canvas.width;
        var vy = b[1] * canvas.height;
        var vw = b[2] * canvas.width;
        var vh = b[3] * canvas.height;
        if (vw < 2 || vh < 2) return;
        ctx.save();
        if (fill) {
          ctx.fillStyle = fill;
          ctx.fillRect(vx, vy, vw, vh);
        }
        ctx.strokeStyle = color;
        ctx.lineWidth = lineWidth || 2;
        ctx.strokeRect(vx + 0.5, vy + 0.5, vw, vh);
        ctx.font = "bold 12px sans-serif";
        var tw = ctx.measureText(label).width + 8;
        var ly = Math.max(16, vy + 15);
        ctx.fillStyle = "rgba(0,0,0,0.62)";
        ctx.fillRect(vx + 2, ly - 13, tw, 16);
        ctx.fillStyle = color;
        ctx.fillText(label, vx + 6, ly - 1);
        ctx.restore();
      };
      drawVBox(vo.recognize_box, "#ff9900", "识别范围", "rgba(255,153,0,0.07)", 2);
      drawVBox(vo.attack_box, "#ff3030", "攻击范围", "rgba(255,48,48,0.10)", 2);
      drawVBox(vo.character_box, "#00ff44", "角色", null, 3);
      var ft = vo.front_target || {};
      if (ft.enabled && ft.front_box && ft.front_box.length === 4) {
        var ftCol = ft.front_has_monster ? "#ff3040" : "#33ff88";
        var ftLabel = "前方框 " + (ft.front_has_monster ? "有怪·跳攻" : "无怪·跳跳") +
          " " + (ft.x_px || 0) + "/" + (ft.y_px || 0) + " " + (ft.w_px || 0) + "x" + (ft.h_px || 0);
        drawVBox(ft.front_box, ftCol, ftLabel,
          ft.front_has_monster ? "rgba(255,48,64,0.08)" : "rgba(51,255,136,0.06)", 2);
      }
      var mons = vo.monsters || [];
      for (var mi = 0; mi < mons.length; mi++) {
        var m = mons[mi];
        var mb = m.box;
        if (!mb || mb.length !== 4) continue;
        var mx = mb[0] * canvas.width;
        var my = mb[1] * canvas.height;
        var mw = mb[2] * canvas.width;
        var mh = mb[3] * canvas.height;
        var mcol = m.in_attack_box ? "#ffd400" : "#00e5ff";
        ctx.save();
        ctx.strokeStyle = mcol;
        ctx.lineWidth = 2;
        ctx.strokeRect(mx + 0.5, my + 0.5, mw, mh);
        var mtxt = "#" + m.rank + " " + (m.label || "怪物") + " " + Math.round(m.dist) + "px" +
          (m.in_attack_box ? " 可攻" : " 靠近");
        ctx.font = "bold 11px sans-serif";
        var mtw = ctx.measureText(mtxt).width + 8;
        var mty = Math.max(14, my - 14);
        ctx.fillStyle = "rgba(0,0,0,0.68)";
        ctx.fillRect(mx, mty - 12, mtw, 15);
        ctx.fillStyle = mcol;
        ctx.fillText(mtxt, mx + 4, mty);
        ctx.restore();
      }
      if (mons.length) {
        var orderTxt = "识别范围内怪物 " + mons.length + " 只，距离攻击顺序: " +
          mons.map(function (mm) { return "#" + mm.rank; }).join("→");
        ctx.save();
        ctx.font = "bold 12px sans-serif";
        var otw = ctx.measureText(orderTxt).width + 12;
        ctx.fillStyle = "rgba(0,0,0,0.72)";
        ctx.fillRect(8, 8, otw, 20);
        ctx.fillStyle = "#00e5ff";
        ctx.fillText(orderTxt, 14, 22);
        ctx.restore();
      }
    }
  }

  function startPreviewTimers() {
    if (S.leaseTimer) clearInterval(S.leaseTimer);
    if (S.frameTimer) clearInterval(S.frameTimer);
    S.leaseTimer = setInterval(acquireLease, LEASE_MS);
    S.frameTimer = setInterval(fetchFrame, FRAME_MS);
    fetchFrame();
  }

  function stopPreviewTimers() {
    if (S.leaseTimer) clearInterval(S.leaseTimer);
    if (S.frameTimer) clearInterval(S.frameTimer);
    S.leaseTimer = null;
    S.frameTimer = null;
  }

  function startPreview() {
    if (S.previewOn) return;
    S.previewOn = true;
    setText("preview-hint", "自动实时预览中（每 1.5s 续租，2.5s 无续租自动停止编码）");
    acquireLease();
    if (!S.override) startPreviewTimers();
    log("预览已开启");
  }

  function stopPreview() {
    if (!S.previewOn) return;
    S.previewOn = false;
    stopPreviewTimers();
    command("preview_release", {}).catch(function () {});
    setText("preview-hint", "预览已暂停");
    var canvas = $("live-canvas");
    if (canvas) {
      var ctx = canvas.getContext("2d");
      if (ctx) ctx.clearRect(0, 0, canvas.width, canvas.height);
    }
    S.frameDrawn = false;
    var empty = $("canvas-empty");
    if (empty) {
      empty.textContent = "暂无画面";
      empty.classList.remove("hidden");
    }
    clearMinimap();
    log("预览已关闭");
  }

  // ---- topology ----
  function clearMinimap() {
    var img = $("minimap-img");
    if (img) img.removeAttribute("src");
    if (S.miniUrl) {
      URL.revokeObjectURL(S.miniUrl);
      S.miniUrl = null;
    }
    renderMinimapOverlay(S.state || {});
  }

  function mmPlace(node, box, nx, ny) {
    var x = (box[0] + nx * box[2]) * 100;
    var y = (box[1] + ny * box[3]) * 100;
    node.style.left = x.toFixed(2) + "%";
    node.style.top = y.toFixed(2) + "%";
  }

  function mmFillLayer(layer, points, box, cls, title) {
    if (!layer) return;
    while (layer.firstChild) layer.removeChild(layer.firstChild);
    (points || []).forEach(function (pt) {
      if (!Array.isArray(pt) || pt.length < 2) return;
      var d = document.createElement("div");
      d.className = "mm-dot " + cls;
      if (title) d.title = title;
      mmPlace(d, box, Number(pt[0]), Number(pt[1]));
      layer.appendChild(d);
    });
  }

  function renderMinimapOverlay(st) {
    var img = $("minimap-img");
    var boxEl = $("mm-box");
    var youEl = $("mm-you");
    var infoEl = $("mm-overlay-info");
    if (!img || !boxEl || !youEl) return;
    var ov = (st && st.minimap_overlay) || null;
    var box = ov && Array.isArray(ov.box_norm) && ov.box_norm.length === 4 ? ov.box_norm : null;
    var hasImg = !!(img.getAttribute("src")) && !img.hidden;
    var show = hasImg && box;
    boxEl.hidden = !show;
    youEl.hidden = true;
    mmFillLayer($("mm-others"), show ? ov.other_players : [], box || [0, 0, 1, 1], "mm-other", "其他玩家");
    mmFillLayer($("mm-portals"), show ? ov.portals : [], box || [0, 0, 1, 1], "mm-portal", "传送门");
    if (!show) {
      setText("mm-overlay-info", "-");
      return;
    }
    boxEl.style.left = (box[0] * 100).toFixed(2) + "%";
    boxEl.style.top = (box[1] * 100).toFixed(2) + "%";
    boxEl.style.width = (box[2] * 100).toFixed(2) + "%";
    boxEl.style.height = (box[3] * 100).toFixed(2) + "%";
    if (ov.found && Array.isArray(ov.norm_pos)) {
      mmPlace(youEl, box, Number(ov.norm_pos[0]), Number(ov.norm_pos[1]));
      youEl.hidden = false;
      youEl.title = "我 (黄点)";
    }
    var srcTxt = ov.localization_source === "minimap" ? "黄点" :
      (ov.localization_source === "character_anchor" ? "特征兜底" : "无定位");
    var txt = srcTxt;
    if (ov.found) txt += " (" + (ov.raw_position || [0, 0]).join(", ") + ")";
    if (ov.scrolled) txt += " · 滚动图";
    txt += " · 玩家 " + ((ov.other_players || []).length) +
      " / 传送门 " + ((ov.portals || []).length);
    setText("mm-overlay-info", txt);
  }

  function fetchMinimap() {
    if (!S.previewOn || S.override || S.tab !== "topology") return;
    var g = S.gen;
    fetch("/api/minimap_frame?t=" + Date.now(), { cache: "no-store" }).then(function (resp) {
      if (g !== S.gen || !S.previewOn || S.override || S.tab !== "topology") return null;
      if (resp.status !== 200) return null;
      return resp.blob();
    }).then(function (blob) {
      if (!blob || g !== S.gen || !S.previewOn || S.override || S.tab !== "topology") return;
      var img = $("minimap-img");
      if (!img) return;
      var url = URL.createObjectURL(blob);
      var old = S.miniUrl;
      S.miniUrl = url;
      img.src = url;
      if (old) URL.revokeObjectURL(old);
      renderMinimapOverlay(S.state || {});
    }).catch(function () {});
  }

  function el(tag, attrs, parent) {
    var node = document.createElementNS(SVG_NS, tag);
    Object.keys(attrs || {}).forEach(function (k) { node.setAttribute(k, attrs[k]); });
    if (parent) parent.appendChild(node);
    return node;
  }

  function applyViewBox() {
    var svg = $("topo-svg");
    if (!svg) return;
    svg.setAttribute("viewBox", S.vb.x + " " + S.vb.y + " " + S.vb.w + " " + S.vb.h);
  }

  function renderTopology(topo) {
    S.topo = topo;
    var lp = $("layer-platforms");
    var lr = $("layer-ropes");
    var lpo = $("layer-portals");
    if (!lp || !lr || !lpo) return;
    while (lp.firstChild) lp.removeChild(lp.firstChild);
    while (lr.firstChild) lr.removeChild(lr.firstChild);
    while (lpo.firstChild) lpo.removeChild(lpo.firstChild);
    var platforms = topo.platforms || [];
    var ropes = topo.ropes || [];
    var portals = topo.portals || [];
    platforms.forEach(function (p) {
      el("line", {
        x1: p.x1, y1: p.y, x2: p.x2, y2: p.y2,
        stroke: p.is_narrow ? "#e8c35a" : "#5aa9e6",
        "stroke-width": p.is_narrow ? 3 : 2.5,
        "stroke-linecap": "round"
      }, lp);
    });
    ropes.forEach(function (r) {
      el("line", {
        x1: r.x, y1: r.y1, x2: r.x, y2: r.y2,
        stroke: r.is_ladder ? "#7ee787" : "#9f8cff",
        "stroke-width": 2,
        "stroke-dasharray": r.is_ladder ? "3 2" : "6 3"
      }, lr);
    });
    portals.forEach(function (p) {
      var c = el("circle", { cx: p.x, cy: p.y, r: 5, fill: "#c792ea", opacity: 0.9 }, lpo);
      el("title", {}, c).textContent = "传送门 " + (p.name || p.index) + " -> " + (p.to_map || "?");
    });
    var b = topo.bounds || [0, 0, 1, 1];
    var w = Math.max(1, b[2] - b[0]);
    var h = Math.max(1, b[3] - b[1]);
    var pad = Math.max(w, h) * 0.05;
    S.vb = { x: b[0] - pad, y: b[1] - pad, w: w + pad * 2, h: h + pad * 2 };
    applyViewBox();
    S.topoReady = true;
    setText("topo-info", (topo.map_name || "-") + " (" + (topo.map_id || 0) + ")  平台 " +
      platforms.length + " / 绳索 " + ropes.length + " / 传送门 " + portals.length +
      "  feet_offset " + topo.feet_offset);
  }

  function updateLive(live) {
    if (!S.topoReady || !S.topo) return;
    var feet = S.topo.feet_offset || 0;
    var dot = $("you-dot");
    if (dot) {
      dot.setAttribute("transform", "translate(" + live.wx + " " + (live.wy + feet) + ")");
    }
    var edDot = $("ed-you");
    if (edDot) {
      var sameMap = !!(S.edDoc && S.edDoc.map_id && S.topo && Number(S.edDoc.map_id) === Number(S.topo.map_id));
      edDot.setAttribute("opacity", sameMap ? "1" : "0");
      if (sameMap) edDot.setAttribute("transform", "translate(" + live.wx + " " + (live.wy + feet) + ")");
    }
    var line = $("route-line");
    if (!line) return;
    var route = live.route || [];
    if (!route.length) {
      line.setAttribute("points", "");
      return;
    }
    var yByPid = {};
    (S.topo.platforms || []).forEach(function (p) {
      yByPid[p.id] = (p.y + p.y2) / 2;
    });
    var pts = [];
    route.forEach(function (st) {
      var y = (yByPid[st.to_pid] !== undefined) ? yByPid[st.to_pid] : (live.wy + feet);
      var y0 = (yByPid[st.from_pid] !== undefined) ? yByPid[st.from_pid] : y;
      pts.push(st.takeoff_x + "," + y0);
      pts.push(st.land_x + "," + y);
    });
    line.setAttribute("points", pts.join(" "));
  }

  function livePoll() {
    if (S.override || S.tab !== "topology") return;
    var g = S.gen;
    fetchJson("/api/topology/live").then(function (r) {
      if (g !== S.gen || S.override || S.tab !== "topology") return;
      if (r.status === 200 && r.data && r.data.ok) updateLive(r.data);
    }).catch(function () {});
    S.liveCount += 1;
    if (S.liveCount % 5 === 0) fetchMinimap();
  }

  function startLiveTimer() {
    stopLiveTimer();
    if (S.override || S.tab !== "topology") return;
    S.liveTimer = setInterval(livePoll, LIVE_MS);
    livePoll();
  }

  function stopLiveTimer() {
    if (S.liveTimer) clearInterval(S.liveTimer);
    S.liveTimer = null;
  }

  function loadTopology() {
    return fetchJson("/api/topology").then(function (r) {
      if (r.status === 200 && r.data && r.data.ok) {
        renderTopology(r.data);
        if (r.data.map_id) {
          var inp = $("map-id-input");
          if (inp && document.activeElement !== inp) inp.value = String(r.data.map_id);
        }
      }
    }).catch(function (e) {
      log("拓扑加载失败: " + e);
    });
  }

  // ---- 自定义拓扑编辑器 ----
  function edClone(obj) {
    return JSON.parse(JSON.stringify(obj || {}));
  }

  function edClamp(v, lo, hi) {
    if (hi < lo) return (lo + hi) / 2;
    return Math.max(lo, Math.min(hi, v));
  }

  function edNextId(list) {
    var mx = 0;
    (list || []).forEach(function (it) { if (it && it.id > mx) mx = it.id; });
    return mx + 1;
  }

  function edActionLabel(action) {
    var mp = {
      CLIMB_UP: "绳上爬", CLIMB_DOWN: "绳下爬", JUMP_LEFT: "左跳↑", JUMP_RIGHT: "右跳↑",
      DOWN_JUMP: "悬空跳→", WALK_LEFT_DROP: "左走落", WALK_RIGHT_DROP: "右走落",
      TP_LEFT: "左传送", TP_RIGHT: "右传送", PORTAL: "传送门"
    };
    return mp[action] || action || "航线";
  }

  function edRouteActionColor(action) {
    if (action === "CLIMB_UP" || action === "CLIMB_DOWN") return "#4fd1ff";
    if (action === "JUMP_LEFT" || action === "JUMP_RIGHT") return "#7ee787";
    if (action === "DOWN_JUMP") return "#ffb347";
    if (action === "WALK_LEFT_DROP" || action === "WALK_RIGHT_DROP") return "#c792ea";
    return "#ffcc66";
  }

  function edRouteKey(fromId, toId, action, ladderId) {
    return String(fromId) + ">" + String(toId) + ":" + String(action) + ":" +
      String(ladderId || 0);
  }

  function edRouteKeyFromMr(mr) {
    return edRouteKey(mr.from_id, mr.to_id, mr.action, mr.ladder_id);
  }

  function edDocFromPayload(p) {
    p = p || {};
    return {
      map_id: Number(p.map_id || 0),
      map_name: String(p.map_name || ""),
      platforms: (p.platforms || []).map(function (x) {
        return { id: x.id, x1: Math.round(x.x1), x2: Math.round(x.x2),
                 y: Math.round(x.y), y2: Math.round(x.y2 === undefined ? x.y : x.y2) };
      }),
      ropes: (p.ropes || []).map(function (x) {
        return { id: x.id, x: Math.round(x.x), y1: Math.round(x.y1), y2: Math.round(x.y2),
                 is_ladder: !!x.is_ladder,
                 top_platform_id: x.top_platform_id === undefined ? null : x.top_platform_id,
                 bottom_platform_id: x.bottom_platform_id === undefined ? null : x.bottom_platform_id };
      }),
      portals: edClone(p.portals || []),
      manual_routes: (p.manual_routes || []).map(function (m) { return edClone(m); }),
      blocked_routes: (p.blocked_routes || []).slice(),
      auto_connect: p.auto_connect !== false
    };
  }

  function edCleanDocForSave() {
    var d = S.edDoc || edDocFromPayload({});
    var midIn = $("ed-map-id");
    var nameIn = $("ed-map-name");
    if (midIn) {
      var mid = parseInt(String(midIn.value || "").trim(), 10);
      if (mid > 0) d.map_id = mid;
    }
    if (nameIn) d.map_name = String(nameIn.value || "").trim();
    return {
      map_id: Number(d.map_id || 0),
      map_name: String(d.map_name || ""),
      platforms: edClone(d.platforms || []),
      ropes: edClone(d.ropes || []),
      portals: edClone(d.portals || []),
      manual_routes: edClone(d.manual_routes || []),
      blocked_routes: (d.blocked_routes || []).slice(),
      auto_connect: d.auto_connect !== false
    };
  }

  function edApplyViewBox() {
    var vb = S.edVb || { x: 0, y: -400, w: 800, h: 800 };
    var svg = $("ed-svg");
    if (svg) svg.setAttribute("viewBox", vb.x + " " + vb.y + " " + vb.w + " " + vb.h);
    var bg = $("ed-bg");
    if (bg) {
      bg.setAttribute("x", vb.x);
      bg.setAttribute("y", vb.y);
      bg.setAttribute("width", vb.w);
      bg.setAttribute("height", vb.h);
    }
  }

  function edFitView(bounds) {
    var vb = null;
    if (bounds && bounds.length === 4 && isFinite(bounds[0]) && isFinite(bounds[1]) &&
        isFinite(bounds[2]) && isFinite(bounds[3]) &&
        bounds[2] > bounds[0] && bounds[3] > bounds[1]) {
      vb = bounds;
    } else if (S.topo && S.topo.bounds && S.edDoc && S.topo.map_id === S.edDoc.map_id) {
      vb = S.topo.bounds;
    }
    if (vb) {
      var w = Math.max(40, vb[2] - vb[0]);
      var h = Math.max(40, vb[3] - vb[1]);
      var pad = Math.max(w, h) * 0.08;
      S.edVb = { x: vb[0] - pad, y: vb[1] - pad, w: w + pad * 2, h: h + pad * 2 };
    } else {
      S.edVb = { x: 0, y: -400, w: 800, h: 800 };
    }
    edApplyViewBox();
  }

  function edSetHint(msg) {
    setText("ed-tip", msg || "");
  }

  function edUpdateStatus(p) {
    var parts = [];
    if (!S.edDoc || !S.edDoc.map_id) parts.push("未选择地图");
    if (p) {
      if (p.exists) parts.push("自定义拓扑已保存");
      else if (p.source === "current") parts.push("基于当前系统拓扑（未保存为自定义）");
      else if (p.source === "auto_map") parts.push("基于系统自动拓扑（未保存为自定义）");
      else parts.push("空白拓扑（未保存）");
      if (p.active) parts.push("已生效");
      var sm = p.summary || {};
      parts.push("平台 " + (p.platforms || []).length +
        " · 绳索 " + (p.ropes || []).length +
        " · 航线 " + (p.routes || []).length +
        " · 强连通 " + (sm.strongly_connected ? "是" : "否"));
    }
    setText("ed-status", parts.join(" · "));
    if (p && p.summary) {
      var s = p.summary;
      setText("ed-summary", "平台 " + (s.platforms || 0) + " / 绳 " +
        (s.ropes_bound || 0) + "/" + (s.ropes || 0) + " / 边 " + (s.edges || 0) +
        " / 强连通 " + (s.strongly_connected ? "是" : "否") +
        (p.exists ? " / 已保存" : " / 未保存"));
    } else {
      setText("ed-summary", "-");
    }
    var rc = $("ed-route-count");
    if (rc) rc.textContent = p ? ((p.routes || []).length + " 条") : "";
  }

  function edApplyPayload(p, opts) {
    opts = opts || {};
    S.edPayload = p || {};
    if (!opts.keepDoc) {
      S.edDoc = edDocFromPayload(p || {});
      S.edUndo = [];
      S.edSelected = null;
      S.edSelectedRoute = null;
      S.edPendingFrom = null;
      S.edPendingRope = null;
      S.edDraft = null;
      S.edDrag = null;
      var mi = $("ed-map-id");
      var mn = $("ed-map-name");
      if (mi) mi.value = S.edDoc.map_id ? String(S.edDoc.map_id) : "";
      if (mn) mn.value = S.edDoc.map_name || "";
      edFitView(p && p.bounds);
    }
    var chk = $("chk-ed-auto");
    if (chk && S.edDoc) chk.checked = S.edDoc.auto_connect !== false;
    edUpdateStatus(S.edPayload);
    edRenderRoutes();
    edRender();
  }

  function loadCustomTopologyEditor(mapId) {
    var params = {};
    if (mapId !== undefined && mapId !== null && mapId !== "") params.map_id = mapId;
    return command("custom_topology_get", params).then(function (r) {
      if (!r || !r.ok) {
        edSetHint("加载编辑器失败: " + ((r && r.error) || "未知错误"));
        return null;
      }
      edApplyPayload(r, { keepDoc: false });
      edSetHint(r.exists ? "已载入自定义拓扑" :
        (r.source === "blank" ? "空白拓扑：请使用“标平台 / 画直绳”开始绘制" :
          "已载入系统拓扑草稿，可继续编辑并保存为自定义拓扑"));
      return r;
    }).catch(function (e) {
      edSetHint("加载编辑器异常: " + e);
      return null;
    });
  }

  function edPushUndoSnapshot(snapshot) {
    if (!S.edUndo) S.edUndo = [];
    S.edUndo.push(snapshot || edClone(S.edDoc));
    if (S.edUndo.length > 50) S.edUndo = S.edUndo.slice(S.edUndo.length - 50);
  }

  function edSave(opts) {
    opts = opts || {};
    if (opts.pushUndo) edPushUndoSnapshot();
    if (!S.edDoc) return Promise.resolve(null);
    S.edSaveSeq = (S.edSaveSeq || 0) + 1;
    var seq = S.edSaveSeq;
    var activation = !!opts.activate;
    if (S.edSaveTimer) clearTimeout(S.edSaveTimer);
    var delay = opts.immediate ? 0 : 280;
    return new Promise(function (resolve) {
      S.edSaveTimer = setTimeout(function () {
        var body = edCleanDocForSave();
        body.activate = activation;
        command("custom_topology_save", body).then(function (r) {
          if (seq !== S.edSaveSeq) { resolve(r); return; }
          if (r && r.ok) {
            S.edPayload = r;
            if (S.edDoc && r.map_id === Number(S.edDoc.map_id)) {
              // 保留本地文档（含拖拽精度），只刷新派生航线与边缘点
            }
            edUpdateStatus(r);
            edRenderRoutes();
            edRender();
            if (r.message) log(r.message);
            if (r.fsm_restart_required) {
              edSetHint("拓扑已保存；全图巡逻正在使用旧拓扑，请停止脚本后重新启动");
            } else if (activation && r.activated) {
              edSetHint((r.message || "自定义拓扑已保存") +
                (r.map_loaded === false ? "（缺少系统地图定位数据）" :
                  "，已应用：选择“全图巡逻”后点击“启动脚本”即可按新拓扑巡逻打怪"));
            }
            resolve(r);
          } else {
            var msg = (r && r.error) || "未知错误";
            setText("ed-status", "保存失败: " + msg);
            edSetHint("自定义拓扑保存失败: " + msg);
            log("自定义拓扑保存失败: " + msg);
            resolve(r);
          }
        }).catch(function (e) {
          edSetHint("自定义拓扑保存异常: " + e);
          log("自定义拓扑保存异常: " + e);
          resolve(null);
        });
      }, delay);
    });
  }

  function edLoadClicked() {
    var midIn = $("ed-map-id");
    var mid = parseInt(String((midIn && midIn.value) || "").trim(), 10);
    var params = {};
    if (mid > 0) params.map_id = mid;
    command("custom_topology_get", params).then(function (r) {
      if (!r || !r.ok) {
        log("载入地图拓扑失败: " + ((r && r.error) || "未知错误"));
        return;
      }
      edApplyPayload(r, { keepDoc: false });
      log("已载入地图拓扑: " + (r.map_name || "-") + " (" + r.map_id + ") · " +
        (r.exists ? "自定义拓扑" : (r.source === "blank" ? "空白" : "系统自动拓扑草稿")));
      edSetHint(r.source === "blank" ? "该地图没有系统拓扑数据，可手动绘制平台与绳索" :
        "已载入，可编辑平台/绳索/航线");
    }).catch(function (e) { log("载入地图拓扑异常: " + e); });
  }

  function edNewBlank() {
    var midIn = $("ed-map-id");
    var nameIn = $("ed-map-name");
    var mid = parseInt(String((midIn && midIn.value) || "").trim(), 10);
    if (!(mid > 0)) {
      edSetHint("请先填写大于 0 的地图编号，例如 104040000");
      if (midIn) midIn.focus();
      return;
    }
    var name = String((nameIn && nameIn.value) || "").trim();
    command("custom_topology_get", { map_id: mid, map_name: name, blank: true }).then(function (r) {
      if (!r || !r.ok) {
        log("新建空白拓扑失败: " + ((r && r.error) || "未知错误"));
        return;
      }
      edApplyPayload(r, { keepDoc: false });
      log("已新建空白自定义拓扑: 地图 " + mid + (name ? " " + name : ""));
      edSetHint("空白拓扑：先用“1 标平台”和“2 画直绳”绘制，再点“7 路径串联”");
    }).catch(function (e) { log("新建空白拓扑异常: " + e); });
  }

  function edSaveApply() {
    if (!S.edDoc) return;
    var body = edCleanDocForSave();
    if (!(body.map_id > 0)) {
      edSetHint("请先填写有效的地图编号");
      return;
    }
    if (!body.platforms.length) {
      edSetHint("请先绘制至少一个平台，再保存并应用");
      return;
    }
    edSave({ activate: true, immediate: true }).then(function (r) {
      if (r && r.ok) {
        loadTopology();
        refreshState();
      }
    });
  }

  function edDeleteCustom() {
    var midIn = $("ed-map-id");
    var mid = parseInt(String((midIn && midIn.value) || "").trim(), 10);
    if (!(mid > 0)) return;
    if (!window.confirm("确定删除地图 " + mid + " 的自定义拓扑并恢复系统自动拓扑吗？")) return;
    command("custom_topology_delete", { map_id: mid }).then(function (r) {
      if (r && r.ok) {
        log(r.message || "已删除自定义拓扑");
        edApplyPayload(r, { keepDoc: false });
        loadTopology();
        refreshState();
      } else {
        log("删除自定义拓扑失败: " + ((r && r.error) || "未知错误"));
      }
    }).catch(function (e) { log("删除自定义拓扑异常: " + e); });
  }

  function edAutoConnect() {
    if (!S.edDoc) return;
    edPushUndoSnapshot();
    S.edDoc.auto_connect = true;
    var chk = $("chk-ed-auto");
    if (chk) chk.checked = true;
    edSave({ immediate: true }).then(function (r) {
      if (r && r.ok) {
        var s = r.summary || {};
        var n = (r.routes || []).length;
        var msg = "路径串联完成: 共 " + n + " 条航线，" +
          (s.strongly_connected ? "平台全部强连通" : "存在不连通平台，请补充绳索/跳跃航线") +
          (s.edges > n ? "" : "");
        edSetHint(msg);
        log("自定义拓扑 " + msg);
      }
    });
  }

  function edRestoreRoutes() {
    if (!S.edDoc) return;
    edPushUndoSnapshot();
    S.edDoc.blocked_routes = [];
    S.edDoc.auto_connect = true;
    var chk = $("chk-ed-auto");
    if (chk) chk.checked = true;
    edSave({ immediate: true }).then(function (r) {
      if (r && r.ok) {
        edSetHint("已恢复自动串联航线，共 " + (r.routes || []).length + " 条");
        log("已恢复自动航线: " + (r.routes || []).length + " 条");
      }
    });
  }

  function edClear() {
    if (!S.edDoc) return;
    if (!window.confirm("确定清空当前自定义拓扑的平台、绳索和航线吗？（可撤销）")) return;
    edPushUndoSnapshot();
    S.edDoc.platforms = [];
    S.edDoc.ropes = [];
    S.edDoc.manual_routes = [];
    S.edDoc.blocked_routes = [];
    S.edDoc.auto_connect = true;
    S.edSelected = null;
    S.edSelectedRoute = null;
    S.edPendingFrom = null;
    S.edPendingRope = null;
    S.edDraft = null;
    edSave({ immediate: true });
    edSetHint("已清空拓扑内容，可点“8 撤销”恢复");
  }

  function edUndo() {
    if (!S.edUndo || !S.edUndo.length) {
      edSetHint("没有可撤销的操作");
      return;
    }
    S.edDoc = S.edUndo.pop();
    S.edSelected = null;
    S.edSelectedRoute = null;
    S.edPendingFrom = null;
    S.edPendingRope = null;
    S.edDraft = null;
    S.edDrag = null;
    var chk = $("chk-ed-auto");
    if (chk) chk.checked = S.edDoc.auto_connect !== false;
    edRender();
    edSave({ immediate: true });
    edSetHint("已撤销上一步");
  }

  function edDeleteRoute(route) {
    if (!route || !S.edDoc) return;
    edPushUndoSnapshot();
    S.edDoc.manual_routes = (S.edDoc.manual_routes || []).filter(function (mr) {
      return edRouteKeyFromMr(mr) !== route.key;
    });
    var blocked = S.edDoc.blocked_routes || [];
    if (blocked.indexOf(route.key) < 0) blocked.push(route.key);
    S.edDoc.blocked_routes = blocked;
    if (S.edSelectedRoute === route.key) S.edSelectedRoute = null;
    edSave({ immediate: true });
    edSetHint("已删除航线: P" + route.from_id + " → P" + route.to_id + " [" + route.label + "]");
  }

  function edFindPlatform(pid) {
    if (!S.edDoc) return null;
    var arr = S.edDoc.platforms || [];
    for (var i = 0; i < arr.length; i++) {
      if (Number(arr[i].id) === Number(pid)) return arr[i];
    }
    return null;
  }

  function edFindRope(rid) {
    if (!S.edDoc) return null;
    var arr = S.edDoc.ropes || [];
    for (var i = 0; i < arr.length; i++) {
      if (Number(arr[i].id) === Number(rid)) return arr[i];
    }
    return null;
  }

  function edDeleteSelected() {
    if (!S.edDoc) return;
    if (S.edSelectedRoute) {
      var rt = null;
      ((S.edPayload && S.edPayload.routes) || []).forEach(function (x) {
        if (x.key === S.edSelectedRoute) rt = x;
      });
      if (rt) edDeleteRoute(rt);
      return;
    }
    var sel = S.edSelected;
    if (!sel) return;
    if (sel.kind === "platform") {
      edPushUndoSnapshot();
      S.edDoc.platforms = (S.edDoc.platforms || []).filter(function (p) { return p.id !== sel.id; });
      S.edDoc.ropes = (S.edDoc.ropes || []).filter(function (r) {
        return r.top_platform_id !== sel.id && r.bottom_platform_id !== sel.id;
      });
      S.edDoc.manual_routes = (S.edDoc.manual_routes || []).filter(function (mr) {
        return mr.from_id !== sel.id && mr.to_id !== sel.id;
      });
      S.edSelected = null;
      edSave({ immediate: true });
      edSetHint("已删除平台 #" + sel.id + " 及其关联绳索/手动航线");
      return;
    }
    if (sel.kind === "rope") {
      edPushUndoSnapshot();
      S.edDoc.ropes = (S.edDoc.ropes || []).filter(function (r) { return r.id !== sel.id; });
      S.edDoc.manual_routes = (S.edDoc.manual_routes || []).filter(function (mr) {
        return !(mr.ladder_id && Number(mr.ladder_id) === Number(sel.id));
      });
      S.edSelected = null;
      edSave({ immediate: true });
      edSetHint("已删除绳索 #" + sel.id);
    }
  }

  function edSetTool(tool) {
    S.edTool = tool || "select";
    S.edPendingFrom = null;
    S.edPendingRope = null;
    S.edDraft = null;
    S.edDrag = null;
    var btns = document.querySelectorAll("#ed-tools [data-ed-tool]");
    for (var i = 0; i < btns.length; i++) {
      var b = btns[i];
      if (b.getAttribute("data-ed-tool") === S.edTool) b.classList.add("active");
      else b.classList.remove("active");
    }
    var tips = {
      select: "选择/拖动：点选平台、端点、绳索或航线；拖动平台/端点/绳索可调整",
      platform: "标平台：在空白处按住拖出一条水平平台线（左右端为边缘点）",
      rope: "画直绳：在空白处按住竖向拖出一条绳索",
      "jump-left": "左跳↑：先点击起跳平台，再点击目标平台",
      "jump-right": "右跳↑：先点击起跳平台，再点击目标平台",
      "jump-down": "悬空跳→：先点击起跳平台，再点击目标平台",
      "rope-bind": "撑绳台：先点击一条绳索，再点击作为绳顶或绳底的平台线"
    };
    edSetHint(tips[S.edTool] || "");
    edRender();
  }

  function edCancelPending() {
    if (S.edDrag && S.edDrag.origDoc) {
      S.edDoc = S.edDrag.origDoc;
    }
    S.edDrag = null;
    S.edDraft = null;
    S.edPendingFrom = null;
    S.edPendingRope = null;
    edSetHint("已取消当前连线/拖拽");
    edRender();
  }

  function edEventPt(ev) {
    var svg = $("ed-svg");
    if (!svg) return { x: 0, y: 0 };
    var pt = svg.createSVGPoint();
    pt.x = ev.clientX;
    pt.y = ev.clientY;
    var m = svg.getScreenCTM();
    if (!m) return { x: pt.x, y: pt.y };
    var p = pt.matrixTransform(m.inverse());
    return { x: p.x, y: p.y };
  }

  function edCapture(ev) {
    var svg = $("ed-svg");
    if (svg && svg.setPointerCapture && ev.pointerId !== undefined) {
      try { svg.setPointerCapture(ev.pointerId); } catch (e) { /* ignore */ }
    }
  }

  function edPlatformPointerDown(ev, p) {
    if (ev.button === 2) return;
    var pt = edEventPt(ev);
    if (S.edTool === "select") {
      ev.stopPropagation();
      edCapture(ev);
      S.edSelected = { kind: "platform", id: p.id };
      S.edSelectedRoute = null;
      S.edDrag = { kind: "platform", id: p.id, start: pt,
                   origDoc: edClone(S.edDoc), moved: false };
      edSetHint("选中平台 #" + p.id + " (Y:" + p.y + ")，可拖动平台或端点；Delete 删除");
      edRender();
      edRenderRoutes();
      return;
    }
    if (S.edTool === "rope-bind") {
      ev.stopPropagation();
      edBindPlatformClick(p);
      return;
    }
    if (S.edTool === "jump-left" || S.edTool === "jump-right" || S.edTool === "jump-down") {
      ev.stopPropagation();
      edJumpPlatformClick(p, pt);
      return;
    }
    if (S.edTool === "platform") {
      ev.stopPropagation();
      edSetHint("请从画布空白处开始拖动绘制新平台");
    }
  }

  function edPlatformHandleDown(ev, p, side) {
    if (S.edTool !== "select" || ev.button === 2) return;
    ev.stopPropagation();
    edCapture(ev);
    S.edSelected = { kind: "platform", id: p.id };
    S.edSelectedRoute = null;
    S.edDrag = { kind: "platform-end", id: p.id, side: side,
                 origDoc: edClone(S.edDoc), moved: false };
    edSetHint("拖动橙色端点调整平台 #" + p.id + " 的边缘");
    edRender();
  }

  function edRopePointerDown(ev, r) {
    if (ev.button === 2) return;
    if (S.edTool === "select") {
      ev.stopPropagation();
      edCapture(ev);
      S.edSelected = { kind: "rope", id: r.id };
      S.edSelectedRoute = null;
      S.edDrag = { kind: "rope", id: r.id, start: edEventPt(ev),
                   origDoc: edClone(S.edDoc), moved: false };
      edSetHint("选中绳索 #" + r.id + "，可拖动整条绳索或端点；Delete 删除");
      edRender();
      edRenderRoutes();
      return;
    }
    if (S.edTool === "rope-bind") {
      ev.stopPropagation();
      S.edPendingRope = { id: r.id };
      S.edSelected = { kind: "rope", id: r.id };
      S.edSelectedRoute = null;
      edSetHint("已选绳索 #" + r.id + "，请点击平台线：靠近绳顶为顶平台，靠近绳底为底平台");
      edRender();
    }
  }

  function edRopeHandleDown(ev, r, side) {
    if (S.edTool !== "select" || ev.button === 2) return;
    ev.stopPropagation();
    edCapture(ev);
    S.edSelected = { kind: "rope", id: r.id };
    S.edSelectedRoute = null;
    S.edDrag = { kind: "rope-end", id: r.id, side: side,
                 origDoc: edClone(S.edDoc), moved: false };
    edSetHint("拖动绳索 #" + r.id + " 的端点调整位置");
    edRender();
  }

  function edRoutePointerDown(ev, rt) {
    if (ev.button === 2) return;
    ev.stopPropagation();
    if (S.edTool !== "select") return;
    S.edSelected = null;
    S.edSelectedRoute = rt.key;
    edSetHint("正在高亮预览: P" + rt.from_id + " → P" + rt.to_id +
      " [" + (rt.manual ? "手动" : "自动") + "·" + rt.label + "]");
    edRender();
    edRenderRoutes();
  }

  function edJumpPlatformClick(p, pt) {
    if (!S.edPendingFrom) {
      var x = p.x1 + 12 <= p.x2 - 12 ? Math.round(edClamp(pt.x, p.x1 + 12, p.x2 - 12))
        : Math.round((p.x1 + p.x2) / 2);
      S.edPendingFrom = { pid: p.id, x: x };
      S.edSelected = { kind: "platform", id: p.id };
      S.edSelectedRoute = null;
      edSetHint("已选起点 P" + p.id + " x=" + x + "，请点击目标平台（右键/Esc 取消）");
      edRender();
      return;
    }
    if (Number(S.edPendingFrom.pid) === Number(p.id)) {
      S.edPendingFrom = null;
      edSetHint("已取消起点选择，请重新点击起跳平台");
      edRender();
      return;
    }
    var src = edFindPlatform(S.edPendingFrom.pid);
    if (!src) {
      S.edPendingFrom = null;
      edRender();
      return;
    }
    var action = S.edTool === "jump-left" ? "JUMP_LEFT" :
      (S.edTool === "jump-right" ? "JUMP_RIGHT" : "DOWN_JUMP");
    var lx = p.x1 + 12 <= p.x2 - 12 ? Math.round(edClamp(pt.x, p.x1 + 12, p.x2 - 12))
      : Math.round((p.x1 + p.x2) / 2);
    var tx = Math.round(S.edPendingFrom.x);
    var mr = {
      from_id: src.id, to_id: p.id, action: action,
      takeoff_x: tx, trigger_x: tx, landing_x: lx,
      target_y: Math.round(p.y),
      description: "手动 " + edActionLabel(action) + " P" + src.id + "→P" + p.id
    };
    var key = edRouteKeyFromMr(mr);
    edPushUndoSnapshot();
    S.edDoc.manual_routes = (S.edDoc.manual_routes || []).filter(function (m) {
      return edRouteKeyFromMr(m) !== key;
    });
    S.edDoc.manual_routes.push(mr);
    S.edDoc.blocked_routes = (S.edDoc.blocked_routes || []).filter(function (k) {
      return k !== key;
    });
    S.edPendingFrom = null;
    S.edSelectedRoute = key;
    S.edSelected = null;
    edSetHint("已添加手动航线: P" + src.id + " → P" + p.id + " [" + edActionLabel(action) + "]");
    log("已添加手动航线: P" + src.id + " → P" + p.id + " [" + edActionLabel(action) + "]");
    edSave({ immediate: true });
  }

  function edBindPlatformClick(p) {
    if (!S.edPendingRope) {
      edSetHint("请先点击一条绳索，再点击平台线");
      return;
    }
    var r = edFindRope(S.edPendingRope.id);
    if (!r) {
      S.edPendingRope = null;
      return;
    }
    var topDiff = Math.abs(Number(p.y) - Number(r.y1));
    var botDiff = Math.abs(Number(p.y) - Number(r.y2));
    var side = topDiff <= botDiff ? "top" : "bottom";
    edPushUndoSnapshot();
    if (side === "top") r.top_platform_id = p.id;
    else r.bottom_platform_id = p.id;
    S.edPendingRope = null;
    S.edSelected = { kind: "rope", id: r.id };
    S.edSelectedRoute = null;
    edSetHint("绳索 #" + r.id + " 已绑定 " + (side === "top" ? "顶" : "底") + "平台 P" + p.id);
    edSave({ immediate: true });
  }

  function edSvgPointerDown(ev) {
    if (ev.button === 2) return;
    if (!S.edDoc) return;
    if (ev.target && ev.target.id === "ed-bg" || ev.target && ev.target.id === "ed-svg") {
      // 背景事件
    } else {
      // 点击到背景之外的 SVG 空白区域
    }
    var pt = edEventPt(ev);
    if (S.edTool === "platform" || S.edTool === "rope") {
      edCapture(ev);
      if (S.edTool === "platform") {
        S.edDraft = { type: "platform", x1: pt.x, y1: pt.y, x2: pt.x, y2: pt.y };
        S.edDrag = { kind: "draw-platform", start: pt, origDoc: edClone(S.edDoc), moved: false };
        edSetHint("按住拖动绘制平台，松开完成（Esc 取消）");
      } else {
        S.edDraft = { type: "rope", x: pt.x, y1: pt.y, y2: pt.y };
        S.edDrag = { kind: "draw-rope", start: pt, origDoc: edClone(S.edDoc), moved: false };
        edSetHint("按住竖向拖动绘制绳索，松开完成（Esc 取消）");
      }
      edRender();
      return;
    }
    if (S.edTool !== "select") {
      S.edPendingFrom = null;
      S.edPendingRope = null;
      edSetHint("请点击已有平台/绳索，或切换到“选择/拖动”后拖动画面平移");
      edRender();
      return;
    }
    edCapture(ev);
    S.edSelected = null;
    S.edSelectedRoute = null;
    var vb = S.edVb;
    S.edDrag = { kind: "pan", startClient: { x: ev.clientX, y: ev.clientY },
                 startVb: { x: vb.x, y: vb.y, w: vb.w, h: vb.h }, moved: false };
    edRenderRoutes();
    edRender();
  }

  function edSvgPointerMove(ev) {
    var d = S.edDrag;
    if (!d) return;
    var svg = $("ed-svg");
    if (d.kind === "pan") {
      var rect = svg.getBoundingClientRect();
      var vb0 = d.startVb;
      var scale = Math.max(vb0.w / Math.max(1, rect.width), vb0.h / Math.max(1, rect.height));
      var dx = (ev.clientX - d.startClient.x) * scale;
      var dy = (ev.clientY - d.startClient.y) * scale;
      if (Math.abs(dx) + Math.abs(dy) > 1) d.moved = true;
      S.edVb = { x: vb0.x - dx, y: vb0.y - dy, w: vb0.w, h: vb0.h };
      edApplyViewBox();
      return;
    }
    var pt = edEventPt(ev);
    d.moved = true;
    if (d.kind === "draw-platform" && S.edDraft) {
      S.edDraft.x2 = pt.x;
      S.edDraft.y2 = S.edDraft.y1;
      edRender();
      return;
    }
    if (d.kind === "draw-rope" && S.edDraft) {
      S.edDraft.y2 = pt.y;
      edRender();
      return;
    }
    if (d.kind === "platform") {
      var p = edFindPlatform(d.id);
      if (!p) return;
      var dxw = Math.round(pt.x - d.start.x);
      var dyw = Math.round(pt.y - d.start.y);
      p.x1 = Math.round(d.origDoc.platforms.filter(function (x) { return x.id === d.id; })[0].x1 + dxw);
      p.x2 = Math.round(d.origDoc.platforms.filter(function (x) { return x.id === d.id; })[0].x2 + dxw);
      p.y = Math.round(d.origDoc.platforms.filter(function (x) { return x.id === d.id; })[0].y + dyw);
      p.y2 = p.y;
      edRender();
      return;
    }
    if (d.kind === "platform-end") {
      var pe = edFindPlatform(d.id);
      if (!pe) return;
      var px = Math.round(pt.x);
      if (d.side === "left") pe.x1 = Math.min(px, pe.x2 - 4);
      else pe.x2 = Math.max(px, pe.x1 + 4);
      edRender();
      return;
    }
    if (d.kind === "rope") {
      var r = edFindRope(d.id);
      if (!r) return;
      var origR = null;
      (d.origDoc.ropes || []).forEach(function (x) { if (x.id === d.id) origR = x; });
      if (!origR) return;
      var rdx = Math.round(pt.x - d.start.x);
      var rdy = Math.round(pt.y - d.start.y);
      r.x = Math.round(origR.x + rdx);
      r.y1 = Math.round(origR.y1 + rdy);
      r.y2 = Math.round(origR.y2 + rdy);
      edRender();
      return;
    }
    if (d.kind === "rope-end") {
      var re = edFindRope(d.id);
      if (!re) return;
      re.x = Math.round(pt.x);
      var ry = Math.round(pt.y);
      if (d.side === "y1") re.y1 = Math.min(ry, re.y2 - 6);
      else re.y2 = Math.max(ry, re.y1 + 6);
      edRender();
    }
  }

  function edSvgPointerUp(ev) {
    var d = S.edDrag;
    if (!d) return;
    S.edDrag = null;
    var svg = $("ed-svg");
    if (svg && svg.releasePointerCapture && ev.pointerId !== undefined) {
      try { svg.releasePointerCapture(ev.pointerId); } catch (e) { /* ignore */ }
    }
    if (d.kind === "pan") {
      if (!d.moved) {
        S.edSelected = null;
        S.edSelectedRoute = null;
        edRenderRoutes();
        edRender();
      }
      return;
    }
    if (d.kind === "draw-platform") {
      var dr = S.edDraft;
      S.edDraft = null;
      if (dr) {
        var x1 = Math.round(Math.min(dr.x1, dr.x2));
        var x2 = Math.round(Math.max(dr.x1, dr.x2));
        var y = Math.round(dr.y1);
        if (x2 - x1 >= 8) {
          edPushUndoSnapshot(d.origDoc);
          var id = edNextId(S.edDoc.platforms);
          S.edDoc.platforms.push({ id: id, x1: x1, x2: x2, y: y, y2: y });
          S.edSelected = { kind: "platform", id: id };
          S.edSelectedRoute = null;
          edSetHint("已添加平台 #" + id + " (Y:" + y + ")，左右边缘点已自动标出");
          edSave({ immediate: true });
        } else {
          edSetHint("平台太短已取消，请拖出更长线段");
          edRender();
        }
      }
      return;
    }
    if (d.kind === "draw-rope") {
      var rr = S.edDraft;
      S.edDraft = null;
      if (rr) {
        var rx = Math.round(rr.x);
        var ry1 = Math.round(Math.min(rr.y1, rr.y2));
        var ry2 = Math.round(Math.max(rr.y1, rr.y2));
        if (ry2 - ry1 >= 8) {
          edPushUndoSnapshot(d.origDoc);
          var rid = edNextId(S.edDoc.ropes);
          S.edDoc.ropes.push({ id: rid, x: rx, y1: ry1, y2: ry2, is_ladder: false,
                               top_platform_id: null, bottom_platform_id: null });
          S.edSelected = { kind: "rope", id: rid };
          S.edSelectedRoute = null;
          edSetHint("已添加绳索 #" + rid + "，如未自动绑定平台可用“6 撑绳台”指定");
          edSave({ immediate: true });
        } else {
          edSetHint("绳索太短已取消，请拖出更长竖线");
          edRender();
        }
      }
      return;
    }
    if (d.moved) {
      edPushUndoSnapshot(d.origDoc);
      edSave({ immediate: true });
    } else {
      edRender();
      edRenderRoutes();
    }
  }

  function edWheel(ev) {
    if (!S.edVb) return;
    ev.preventDefault();
    var pt = edEventPt(ev);
    var factor = ev.deltaY > 0 ? 1.12 : 0.89;
    var vb = S.edVb;
    var nw = Math.max(20, Math.min(20000, vb.w * factor));
    var nh = Math.max(20, Math.min(20000, vb.h * factor));
    var rx = (pt.x - vb.x) / vb.w;
    var ry = (pt.y - vb.y) / vb.h;
    S.edVb = { x: pt.x - rx * nw, y: pt.y - ry * nh, w: nw, h: nh };
    edApplyViewBox();
  }

  function edRenderDraftLayer(layer) {
    if (!S.edDraft) return;
    var dr = S.edDraft;
    if (dr.type === "platform") {
      el("line", { x1: dr.x1, y1: dr.y1, x2: dr.x2, y2: dr.y2, stroke: "#7ee787",
                   "stroke-width": 3, "stroke-dasharray": "6 4" }, layer);
    } else if (dr.type === "rope") {
      el("line", { x1: dr.x, y1: dr.y1, x2: dr.x, y2: dr.y2, stroke: "#4fd1ff",
                   "stroke-width": 2.5, "stroke-dasharray": "5 4" }, layer);
    }
  }

  function edRender() {
    if (!S.edDoc) return;
    var lp = $("ed-platforms");
    var lr = $("ed-ropes");
    var lrt = $("ed-routes");
    var lep = $("ed-edgepoints");
    var lpo = $("ed-portals");
    var ld = $("ed-draft");
    if (!lp || !lr || !lrt || !lep || !lpo || !ld) return;
    [lp, lr, lrt, lep, lpo, ld].forEach(function (g) {
      while (g.firstChild) g.removeChild(g.firstChild);
    });
    edApplyViewBox();
    var doc = S.edDoc;
    var platforms = doc.platforms || [];
    var ropes = doc.ropes || [];
    var platById = {};
    platforms.forEach(function (p) { platById[p.id] = p; });

    // 航线（先画在底层）
    var routes = (S.edPayload && S.edPayload.routes) || [];
    routes.forEach(function (rt) {
      var sel = S.edSelectedRoute === rt.key;
      var src = platById[rt.from_id];
      var dst = platById[rt.to_id];
      if (!src || !dst) return;
      var col = edRouteActionColor(rt.action);
      var sx, sy, ex, ey;
      if (rt.action === "CLIMB_UP" || rt.action === "CLIMB_DOWN") {
        var rope = null;
        (doc.ropes || []).forEach(function (r) { if (rt.ladder_id && r.id === rt.ladder_id) rope = r; });
        sx = ex = rope ? rope.x : (Number(rt.trigger_x) || src.x1);
        sy = src.y;
        ey = dst.y;
      } else {
        sx = (rt.trigger_x !== undefined && rt.trigger_x !== null) ? Number(rt.trigger_x) :
          ((rt.takeoff_x !== undefined && rt.takeoff_x !== null) ? Number(rt.takeoff_x) :
            (Number(rt.landing_x) || (src.x1 + src.x2) / 2));
        ex = (rt.landing_x !== undefined && rt.landing_x !== null) ? Number(rt.landing_x) :
          ((dst.x1 + dst.x2) / 2);
        sy = src.y;
        ey = dst.y;
      }
      var op = sel ? 1.0 : (rt.manual ? 0.78 : 0.34);
      var sw = sel ? 3.0 : (rt.manual ? 2.1 : 1.2);
      var line = el("line", {
        x1: sx, y1: sy, x2: ex, y2: ey, stroke: col, "stroke-width": sw,
        "stroke-dasharray": rt.action.indexOf("CLIMB") >= 0 ? "4 3" : "7 4",
        opacity: op, "stroke-linecap": "round"
      }, lrt);
      if (sel) line.setAttribute("marker-end", "url(#ed-arrow)");
      el("title", {}, line).textContent = "P" + rt.from_id + "→P" + rt.to_id + " " +
        (rt.manual ? "手动" : "自动") + "·" + rt.label + (rt.description ? "\n" + rt.description : "");
      var hit = el("line", {
        x1: sx, y1: sy, x2: ex, y2: ey, stroke: "transparent", "stroke-width": 12,
        "pointer-events": "stroke", style: "cursor:pointer"
      }, lrt);
      hit.addEventListener("pointerdown", function (ev) { edRoutePointerDown(ev, rt); });
    });

    // 平台
    platforms.forEach(function (p) {
      var sel = S.edSelected && S.edSelected.kind === "platform" && S.edSelected.id === p.id;
      el("line", {
        x1: p.x1, y1: p.y, x2: p.x2, y2: p.y,
        stroke: sel ? "#ffd54f" : "#7ee787", "stroke-width": sel ? 4 : 3,
        "stroke-linecap": "round"
      }, lp);
      var hit = el("line", {
        x1: p.x1, y1: p.y, x2: p.x2, y2: p.y, stroke: "transparent",
        "stroke-width": 14, "pointer-events": "stroke", style: "cursor:pointer"
      }, lp);
      hit.addEventListener("pointerdown", function (ev) { edPlatformPointerDown(ev, p); });
      [["left", p.x1], ["right", p.x2]].forEach(function (it) {
        var c = el("circle", {
          cx: it[1], cy: p.y, r: 5, fill: "#ffb347", stroke: "#2b1a00", "stroke-width": 1,
          "pointer-events": S.edTool === "select" ? "all" : "none",
          style: S.edTool === "select" ? "cursor:ew-resize" : ""
        }, lp);
        if (S.edTool === "select") {
          c.addEventListener("pointerdown", function (ev) { edPlatformHandleDown(ev, p, it[0]); });
        }
      });
      var tx = el("text", { x: p.x1 + 3, y: p.y - 7, fill: sel ? "#ffe7a3" : "#cfe9ff", "font-size": 11 }, lp);
      tx.textContent = "P" + p.id + "(Y:" + p.y + ")";
    });

    // 绳索
    ropes.forEach(function (r) {
      var sel = S.edSelected && S.edSelected.kind === "rope" && S.edSelected.id === r.id;
      var pending = S.edPendingRope && S.edPendingRope.id === r.id;
      var bound = r.top_platform_id && r.bottom_platform_id;
      var col = sel || pending ? "#ffd54f" : (bound ? "#4fd1ff" : "#ff9f6b");
      el("line", {
        x1: r.x, y1: r.y1, x2: r.x, y2: r.y2, stroke: col,
        "stroke-width": sel || pending ? 3 : 2.2,
        "stroke-dasharray": r.is_ladder ? "3 2" : "6 4"
      }, lr);
      var hit = el("line", {
        x1: r.x, y1: r.y1, x2: r.x, y2: r.y2, stroke: "transparent",
        "stroke-width": 14, "pointer-events": "stroke", style: "cursor:pointer"
      }, lr);
      hit.addEventListener("pointerdown", function (ev) { edRopePointerDown(ev, r); });
      [["y1", r.y1], ["y2", r.y2]].forEach(function (it) {
        var c = el("circle", {
          cx: r.x, cy: it[1], r: 4.5, fill: "#9f8cff", stroke: "#140a2b", "stroke-width": 1,
          "pointer-events": S.edTool === "select" ? "all" : "none",
          style: S.edTool === "select" ? "cursor:ns-resize" : ""
        }, lr);
        if (S.edTool === "select") {
          c.addEventListener("pointerdown", function (ev) { edRopeHandleDown(ev, r, it[0]); });
        }
      });
      var tx = el("text", { x: r.x + 5, y: (r.y1 + r.y2) / 2, fill: "#bcd2ee", "font-size": 10 }, lr);
      tx.textContent = "R" + r.id + (bound ? "" : " 未绑定");
    });

    // 自动划分的平台边缘点（红/蓝标记）
    var pts = (S.edPayload && S.edPayload.edge_points) || [];
    pts.forEach(function (pt) {
      if (pt.kind === "edge") return;
      var col = pt.kind === "rope" ? "#4fd1ff" : (pt.kind === "safe" ? "#ff5c7a" : "#ff5c7a");
      var len = pt.kind === "rope" ? 7 : 6;
      var ln = el("line", {
        x1: pt.x, y1: pt.y - len, x2: pt.x, y2: pt.y + len, stroke: col,
        "stroke-width": pt.kind === "landing" || pt.kind === "takeoff" ? 2 : 1.5,
        opacity: 0.95
      }, lep);
      el("title", {}, ln).textContent = "P" + pt.platform_id + " " + (pt.label || pt.kind) +
        " (" + pt.x + ", " + pt.y + ")";
    });

    // 待选起跳点提示
    if (S.edPendingFrom) {
      var sp = edFindPlatform(S.edPendingFrom.pid);
      if (sp) {
        el("line", { x1: S.edPendingFrom.x, y1: sp.y - 10, x2: S.edPendingFrom.x, y2: sp.y + 10,
                     stroke: "#ff5c7a", "stroke-width": 3 }, lep);
      }
    }

    // 传送门
    (S.edPayload && S.edPayload.portals || []).forEach(function (pt, idx) {
      if (!isFinite(pt.x) || !isFinite(pt.y)) return;
      var c = el("circle", { cx: pt.x, cy: pt.y, r: 5, fill: "#c792ea", opacity: 0.9 }, lpo);
      el("title", {}, c).textContent = "传送门 " + (pt.name || idx);
    });

    edRenderDraftLayer(ld);
  }

  function edRenderRoutes() {
    var box = $("ed-route-list");
    if (!box) return;
    while (box.firstChild) box.removeChild(box.firstChild);
    var routes = (S.edPayload && S.edPayload.routes) || [];
    if (!routes.length) {
      var empty = document.createElement("div");
      empty.className = "ed-route-empty";
      empty.textContent = "暂无航线：绘制平台/绳索后点击“7 路径串联”，或用左跳/右跳/悬空跳手动添加";
      box.appendChild(empty);
      return;
    }
    routes.forEach(function (rt) {
      var row = document.createElement("div");
      row.className = "ed-route-item" + (S.edSelectedRoute === rt.key ? " selected" : "");
      row.title = rt.description || "";
      var dot = document.createElement("span");
      dot.style.cssText = "display:inline-block;width:7px;height:7px;border-radius:50%;flex:0 0 auto;background:" +
        edRouteActionColor(rt.action);
      row.appendChild(dot);
      var tag = document.createElement("span");
      tag.className = "tag" + (rt.manual ? " manual" : "");
      tag.textContent = (rt.manual ? "手动" : "自动") + "·" + rt.label;
      row.appendChild(tag);
      var nm = document.createElement("span");
      nm.className = "route-name";
      nm.textContent = "P" + rt.from_id + "→P" + rt.to_id;
      row.appendChild(nm);
      var del = document.createElement("button");
      del.type = "button";
      del.className = "del";
      del.textContent = "删除";
      del.addEventListener("click", function (ev) {
        ev.stopPropagation();
        edDeleteRoute(rt);
      });
      row.appendChild(del);
      row.addEventListener("click", function () {
        S.edSelected = null;
        S.edSelectedRoute = rt.key;
        edSetHint("正在高亮预览: P" + rt.from_id + " → P" + rt.to_id +
          " [" + (rt.manual ? "手动" : "自动") + "·" + rt.label + "]" +
          (rt.description ? " · " + rt.description : ""));
        edRenderRoutes();
        edRender();
      });
      box.appendChild(row);
    });
  }

  function bindTopologyEditor() {
    var on = function (id, ev, fn) {
      var node = $(id);
      if (node) node.addEventListener(ev, fn);
    };
    on("ed-load", "click", edLoadClicked);
    on("ed-new", "click", edNewBlank);
    on("ed-save-apply", "click", edSaveApply);
    on("ed-delete", "click", edDeleteCustom);
    on("ed-auto", "click", edAutoConnect);
    on("ed-undo", "click", edUndo);
    on("ed-clear", "click", edClear);
    on("ed-restore-routes", "click", edRestoreRoutes);
    on("chk-ed-auto", "change", function (ev) {
      if (!S.edDoc) return;
      edPushUndoSnapshot();
      S.edDoc.auto_connect = !!ev.target.checked;
      edSave({ immediate: true });
      edSetHint(S.edDoc.auto_connect ? "已开启自动串联" : "已关闭自动串联（仅保留绳索与手动航线）");
    });
    on("ed-map-id", "change", function (ev) {
      if (!S.edDoc) return;
      var mid = parseInt(String(ev.target.value || "").trim(), 10);
      if (mid > 0) S.edDoc.map_id = mid;
      edUpdateStatus(S.edPayload);
    });
    on("ed-map-name", "change", function (ev) {
      if (!S.edDoc) return;
      S.edDoc.map_name = String(ev.target.value || "").trim();
      edUpdateStatus(S.edPayload);
    });
    var toolBtns = document.querySelectorAll("#ed-tools [data-ed-tool]");
    for (var i = 0; i < toolBtns.length; i++) {
      (function (btn) {
        btn.addEventListener("click", function () {
          edSetTool(btn.getAttribute("data-ed-tool") || "select");
        });
      })(toolBtns[i]);
    }
    var svg = $("ed-svg");
    if (svg) {
      svg.addEventListener("pointerdown", edSvgPointerDown);
      svg.addEventListener("pointermove", edSvgPointerMove);
      svg.addEventListener("pointerup", edSvgPointerUp);
      svg.addEventListener("pointercancel", edSvgPointerUp);
      svg.addEventListener("wheel", edWheel, { passive: false });
      svg.addEventListener("contextmenu", function (ev) {
        ev.preventDefault();
        edCancelPending();
      });
    }
    document.addEventListener("keydown", function (ev) {
      if (S.tab !== "topology") return;
      var tag = (ev.target && ev.target.tagName) || "";
      if (/^(INPUT|TEXTAREA|SELECT)$/.test(tag) || (ev.target && ev.target.isContentEditable)) return;
      if (ev.key === "Escape") {
        if (S.edPendingFrom || S.edPendingRope || S.edDraft || S.edDrag) {
          ev.preventDefault();
          edCancelPending();
        }
      } else if (ev.key === "Delete" || ev.key === "Backspace") {
        if (S.edSelected || S.edSelectedRoute) {
          ev.preventDefault();
          edDeleteSelected();
        }
      } else if ((ev.ctrlKey || ev.metaKey) && String(ev.key || "").toLowerCase() === "z") {
        ev.preventDefault();
        edUndo();
      }
    });
    edSetTool("select");
  }

  // ---- vision & keys ----
  function skillKindOf(sk) {
    var k = String((sk && sk.kind) || "").toLowerCase();
    if (k === "single" || k === "aoe" || k === "support") return k;
    if (sk && sk.is_support) return "support";
    if (sk && sk.is_hold) return "single";
    return "aoe";
  }

  function skillCategory(sk) {
    var k = skillKindOf(sk);
    if (k === "support") return "辅助";
    if (k === "single") return "单攻";
    return "群攻";
  }

  function updateSkillPreview(skill, index) {
    if (!skill) return;
    S.activeSkill = index;
    var rect = $("skill-rect");
    if (rect) {
      if (skill.is_support) {
        rect.setAttribute("x", "-30");
        rect.setAttribute("y", "-30");
        rect.setAttribute("width", "60");
        rect.setAttribute("height", "60");
      } else {
        rect.setAttribute("x", String(-skill.behind_x));
        rect.setAttribute("y", String(-skill.reach_y_up));
        rect.setAttribute("width", String(skill.reach_x + skill.behind_x));
        rect.setAttribute("height", String(skill.reach_y_up + skill.reach_y_down));
      }
    }
    if (skill.is_support) {
      setText("skill-preview-label", "辅助 · " + skill.name + ": 按键 " + skill.key +
        "  后摇 " + skill.cast_lock_ms + "ms ±" + skill.jitter_ms + "ms  间隔 " + skill.interval_s + "s");
    } else {
      setText("skill-preview-label", skillCategory(skill) + " · " + skill.name + ": 按键 " + skill.key +
        "  攻击范围 前" + skill.reach_x + " / 后" + skill.behind_x +
        " / 上" + skill.reach_y_up + " / 下" + skill.reach_y_down +
        "  后摇 " + skill.cast_lock_ms + "ms ±" + skill.jitter_ms + "ms");
    }
    var cards = document.querySelectorAll(".skill-card");
    for (var i = 0; i < cards.length; i++) {
      if (i === index) cards[i].classList.add("active"); else cards[i].classList.remove("active");
    }
  }

  function readSkillCard(card, skill) {
    var pick = function (f, def) {
      var node = card.querySelector('[data-f="' + f + '"]');
      if (!node) return def;
      if (node.type === "text") return String(node.value || "").trim();
      return parseFloat(node.value);
    };
    var kindNode = card.querySelector('[data-f="kind"]');
    var kind = kindNode ? String(kindNode.value || "single") : skillKindOf(skill);
    var isSupport = kind === "support";
    var out = {
      name: skill.name,
      kind: kind,
      key: pick("key", skill.key),
      cast_lock_ms: pick("cast_lock_ms", skill.cast_lock_ms),
      jitter_ms: pick("jitter_ms", skill.jitter_ms),
      tap_ms: pick("tap_ms", skill.tap_ms),
      is_hold: kind === "single",
      is_support: isSupport,
      min_targets: pick("min_targets", skill.min_targets || 2),
      priority: pick("priority", skill.priority),
      interval_s: pick("interval_s", skill.interval_s || 60)
    };
    if (isSupport) {
      out.behind_x = 0;
      out.reach_x = 60;
      out.reach_y_up = 60;
      out.reach_y_down = 60;
    } else {
      out.reach_x = pick("reach_x", skill.reach_x);
      out.behind_x = pick("behind_x", skill.behind_x);
      out.reach_y_up = pick("reach_y_up", skill.reach_y_up);
      out.reach_y_down = pick("reach_y_down", skill.reach_y_down);
    }
    return out;
  }

  function applySkillCard(card, sk, idx) {
    var cur = readSkillCard(card, sk);
    var payload = {
      index: idx, kind: cur.kind, key: cur.key, cast_lock_ms: cur.cast_lock_ms,
      jitter_ms: cur.jitter_ms, tap_ms: cur.tap_ms
    };
    if (cur.kind === "support") {
      payload.interval_s = cur.interval_s;
    } else {
      payload.reach_x = cur.reach_x;
      payload.behind_x = cur.behind_x;
      payload.reach_y_up = cur.reach_y_up;
      payload.reach_y_down = cur.reach_y_down;
      payload.min_targets = cur.kind === "aoe" ? cur.min_targets : 1;
      payload.priority = cur.kind === "aoe" ? (cur.priority || 10) : 0;
    }
    // 输入未完成（空值/非数字）时暂不提交，待有效数字后再自动应用
    var numFields = ["cast_lock_ms", "jitter_ms", "tap_ms"];
    if (cur.kind === "support") numFields.push("interval_s");
    else numFields.push("reach_x", "behind_x", "reach_y_up", "reach_y_down");
    if (cur.kind === "aoe") numFields.push("min_targets", "priority");
    for (var i = 0; i < numFields.length; i++) {
      if (!isFinite(payload[numFields[i]])) return;
    }
    command("set_skill", payload).then(function (r) {
      if (r.ok) {
        delete S.dirtySkills[sk.name];
        log("技能自动生效: " + sk.name + " [" + skillCategory(cur) + "] key=" + cur.key);
        S.skillsSig = "";
        refreshState();
      } else {
        log("技能更新失败: " + (r.error || "未知错误"));
      }
    }).catch(function (e) { log("技能更新异常: " + e); });
  }

  function renderSkills(skills) {
    var box = $("skill-list");
    if (!box) return;
    box.innerHTML = "";
    skills.forEach(function (sk, idx) {
      var card = document.createElement("div");
      card.className = "skill-card";
      card.setAttribute("data-index", String(idx));
      var kindNow = skillKindOf(sk);
      var isSupport = kindNow === "support";
      var title = document.createElement("div");
      title.className = "row wrap";
      var nm = document.createElement("span");
      nm.className = "name";
      nm.textContent = sk.name;
      title.appendChild(nm);
      var ksel = document.createElement("select");
      ksel.setAttribute("data-f", "kind");
      [["single", "单体攻击"], ["aoe", "群体攻击"], ["support", "辅助技能"]].forEach(function (opt) {
        var o = document.createElement("option");
        o.value = opt[0];
        o.textContent = opt[1];
        ksel.appendChild(o);
      });
      ksel.value = kindNow;
      ksel.addEventListener("change", function () {
        S.dirtySkills[sk.name] = true;
        applySkillCard(card, sk, idx);
      });
      title.appendChild(ksel);
      var delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "btn danger";
      delBtn.textContent = "删除";
      delBtn.addEventListener("click", function () {
        command("delete_skill", { index: idx }).then(function (r) {
          if (r.ok) {
            log("已删除技能: " + sk.name);
            S.skillsSig = "";
            S.dirtySkills = {};
            refreshState();
          } else {
            log("删除技能失败: " + (r.error || "未知错误"));
          }
        }).catch(function (e) { log("删除技能异常: " + e); });
      });
      title.appendChild(delBtn);
      card.appendChild(title);
      var fields = [["key", "按键", "text", sk.key]];
      if (!isSupport) {
        fields.push(["reach_x", "前方范围", "number", sk.reach_x]);
        fields.push(["behind_x", "身后范围", "number", sk.behind_x]);
        fields.push(["reach_y_up", "上方范围", "number", sk.reach_y_up]);
        fields.push(["reach_y_down", "下方范围", "number", sk.reach_y_down]);
        if (kindNow === "aoe") {
          fields.push(["min_targets", "群攻触发怪物数", "number", sk.min_targets || 2]);
          fields.push(["priority", "优先级", "number", sk.priority || 10]);
        }
      } else {
        fields.push(["interval_s", "间隔(秒)", "number", sk.interval_s || 60]);
      }
      fields.push(["cast_lock_ms", "后摇(毫秒)", "number", sk.cast_lock_ms]);
      fields.push(["jitter_ms", "随机±(毫秒)", "number", sk.jitter_ms]);
      fields.push(["tap_ms", "按键(毫秒)", "number", sk.tap_ms]);
      var row = document.createElement("div");
      row.className = "row wrap";
      var pendingTimer = null;
      fields.forEach(function (f) {
        var lab = document.createElement("label");
        lab.className = "inline";
        lab.textContent = f[1] + " ";
        var inp = document.createElement("input");
        inp.type = f[2];
        if (f[2] === "number") inp.step = "any";
        if (f[0] === "key") inp.className = "key-input";
        inp.setAttribute("data-f", f[0]);
        inp.value = String(f[3] === undefined || f[3] === null ? "" : f[3]);
        inp.addEventListener("input", function () {
          S.dirtySkills[sk.name] = true;
          var cur = readSkillCard(card, sk);
          updateSkillPreview(cur, idx);
          if (pendingTimer) clearTimeout(pendingTimer);
          pendingTimer = setTimeout(function () {
            pendingTimer = null;
            applySkillCard(card, sk, idx);
          }, 650);
        });
        inp.addEventListener("change", function () {
          if (pendingTimer) { clearTimeout(pendingTimer); pendingTimer = null; }
          applySkillCard(card, sk, idx);
        });
        lab.appendChild(inp);
        row.appendChild(lab);
      });
      card.appendChild(row);
      card.addEventListener("click", function () {
        var cur = readSkillCard(card, sk);
        updateSkillPreview(cur, idx);
      });
      box.appendChild(card);
    });
    if (skills.length) {
      var first = box.querySelector(".skill-card");
      if (first) {
        var cur = readSkillCard(first, skills[0]);
        updateSkillPreview(cur, 0);
      }
    }
  }

  function syncSkillInputs(skills) {
    var cards = document.querySelectorAll(".skill-card");
    for (var i = 0; i < cards.length && i < skills.length; i++) {
      var card = cards[i];
      var sk = skills[i];
      if (S.dirtySkills[sk.name]) continue;   // user is editing this card
      var names = ["key", "cast_lock_ms", "jitter_ms", "tap_ms", "interval_s",
        "reach_x", "behind_x", "reach_y_up", "reach_y_down", "min_targets", "priority"];
      names.forEach(function (k) {
        var inp = card.querySelector('[data-f="' + k + '"]');
        if (!inp || document.activeElement === inp) return;
        var expected = sk[k];
        if (expected === undefined || expected === null) return;
        if (inp.type === "text") {
          if (inp.value !== String(expected)) inp.value = String(expected);
        } else if (Math.abs(parseFloat(inp.value) - expected) > 1e-6) {
          inp.value = String(expected);
        }
      });
      var ksel = card.querySelector('[data-f="kind"]');
      if (ksel && document.activeElement !== ksel) ksel.value = skillKindOf(sk);
    }
  }

  var KEY_EDITOR_VISIBLE = ["hp_pot", "mp_pot"];

  function renderKeyEditor(keys) {
    var box = $("key-edit-list");
    if (!box) return;
    box.innerHTML = "";
    Object.keys(keys).filter(function (name) {
      return KEY_EDITOR_VISIBLE.indexOf(name) >= 0;
    }).forEach(function (name) {
      var row = document.createElement("div");
      row.className = "key-edit-row";
      var lab = document.createElement("label");
      lab.textContent = name;
      var inp = document.createElement("input");
      inp.type = "text";
      inp.setAttribute("data-key-name", name);
      inp.setAttribute("data-orig", keys[name]);
      inp.value = keys[name];
      inp.addEventListener("keydown", function (ev) {
        if (ev.key === "Enter") {
          ev.preventDefault();
          inp.blur();
        }
      });
      inp.addEventListener("change", function () {
        var orig = inp.getAttribute("data-orig") || "";
        var val = String(inp.value || "").trim().toLowerCase();
        if (!val) { inp.value = orig; return; }
        if (!/^[A-Za-z0-9_]{1,16}$/.test(val)) {
          log("改键失败: 键名只能包含字母/数字/下划线，长度 1..16");
          inp.value = orig;
          return;
        }
        if (val === orig) return;
        command("set_key", { name: name, key: val }).then(function (r) {
          if (r.ok) {
            inp.setAttribute("data-orig", val);
            S.keysSig = "";
            setText("key-edit-hint", "已自动保存: " + name + " -> " + val);
            log("改键已自动生效: " + name + " -> " + val);
            refreshState();
          } else {
            inp.value = orig;
            log("改键失败: " + name + " -> " + val + " (" + (r.error || "未知错误") + ")");
          }
        }).catch(function (e) { inp.value = orig; log("改键异常: " + e); });
      });
      row.appendChild(lab);
      row.appendChild(inp);
      box.appendChild(row);
    });
    setText("key-edit-hint", "输入键名后离开输入框自动保存：a-z / 0-9 / space / alt / ctrl / shift / left / right / up / down / end / pgdn 等");
  }

  function saveKeys() {
    var box = $("key-edit-list");
    if (!box) return;
    var inputs = box.querySelectorAll("input[data-key-name]");
    var chain = Promise.resolve();
    var changed = 0;
    var failed = 0;
    for (var i = 0; i < inputs.length; i++) {
      (function (inp) {
        var name = inp.getAttribute("data-key-name");
        var orig = inp.getAttribute("data-orig");
        var val = String(inp.value || "").trim().toLowerCase();
        if (!val || val === orig) return;
        changed += 1;
        chain = chain.then(function () {
          return command("set_key", { name: name, key: val }).then(function (r) {
            if (r.ok) {
              inp.setAttribute("data-orig", val);
              log("改键成功: " + name + " -> " + val);
            } else {
              failed += 1;
              log("改键失败: " + name + " -> " + val + " (" + (r.error || "未知错误") + ")");
            }
          });
        });
      })(inputs[i]);
    }
    chain.then(function () {
      if (changed === 0) log("没有需要保存的按键修改");
      else log("改键保存完成: 成功 " + (changed - failed) + " 项，失败 " + failed + " 项");
      refreshState();
    }).catch(function (e) { log("改键异常: " + e); });
  }

  function applyRandomMs() {
    var node = $("inp-random-ms");
    if (!node || String(node.value || "").trim() === "") return;
    var v = parseFloat(node.value);
    if (!isFinite(v) || v < 0 || v > 1000) {
      log("随机时间未应用: 需填写 0..1000 的数字");
      return;
    }
    command("set_random_ms", { random_ms: v }).then(function (r) {
      if (r.ok) log("随机时间已自动应用: ±" + r.random_ms + " ms");
      else log("随机时间设置失败: " + (r.error || "未知错误"));
    }).catch(function (e) { log("随机时间设置异常: " + e); });
  }

  function applyRecognizeRange() {
    var payload = {};
    var xNode = $("inp-recog-x");
    var yNode = $("inp-recog-y");
    if (xNode && String(xNode.value || "").trim() !== "") {
      var ex = parseFloat(xNode.value);
      if (!isFinite(ex) || ex < 0 || ex > 2000) {
        log("识别范围横向扩展未应用: 需填写 0..2000 的数字");
        return;
      }
      payload.recognize_extra_x = ex;
    }
    if (yNode && String(yNode.value || "").trim() !== "") {
      var ey = parseFloat(yNode.value);
      if (!isFinite(ey) || ey < 0 || ey > 2000) {
        log("识别范围纵向扩展未应用: 需填写 0..2000 的数字");
        return;
      }
      payload.recognize_extra_y = ey;
    }
    if (!Object.keys(payload).length) return;
    command("set_recognize_range", payload).then(function (r) {
      if (r.ok) log("识别范围扩展已自动应用: X=±" + r.recognize_extra_x + " Y=±" + r.recognize_extra_y);
      else log("识别范围设置失败: " + (r.error || "未知错误"));
    }).catch(function (e) { log("识别范围设置异常: " + e); });
  }

  function renderKeyTest(keys) {
    var box = $("key-test-list");
    if (!box) return;
    box.innerHTML = "";
    Object.keys(keys).forEach(function (name) {
      var btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn key-btn";
      btn.textContent = name + " [" + keys[name] + "]";
      btn.addEventListener("click", function () {
        command("key_test", { key: name, duration_ms: 60 }).then(function (r) {
          if (r.ok) log("按键测试成功: " + name);
          else log("按键测试失败: " + (r.error || r.code || "未知错误"));
        }).catch(function (e) { log("按键测试异常: " + e); });
      });
      box.appendChild(btn);
    });
  }

  // ---- logs ----
  function refreshLogs() {
    fetchJson("/api/logs?since=" + S.lastLog).then(function (r) {
      if (r.status !== 200 || !r.data || !r.data.ok) return;
      var lines = r.data.lines || [];
      if (lines.length) {
        var box = $("log-box");
        if (box) {
          box.textContent += lines.join("\n") + "\n";
          var all = box.textContent.split("\n");
          if (all.length > 200) box.textContent = all.slice(all.length - 200).join("\n");
          box.scrollTop = box.scrollHeight;
        }
      }
      S.lastLog = r.data.total || (S.lastLog + lines.length);
    }).catch(function () {});
  }

  // ---- capture crop (lock game window) ----
  function canvasNormPoint(canvas, ev) {
    var r = canvas.getBoundingClientRect();
    if (!r.width || !r.height) return null;
    var nx = (ev.clientX - r.left) / r.width;
    var ny = (ev.clientY - r.top) / r.height;
    return [Math.max(0, Math.min(1, nx)), Math.max(0, Math.min(1, ny))];
  }

  // 预览整帧归一化 <-> 裁剪后游戏帧归一化
  function previewRectToGame(x1, y1, x2, y2) {
    var lc = S.lockedCrop;
    if (Array.isArray(lc) && lc.length === 4) {
      var cw = lc[2] - lc[0];
      var ch = lc[3] - lc[1];
      if (cw > 1e-4 && ch > 1e-4) {
        return [Math.max(0, Math.min(1, (x1 - lc[0]) / cw)),
                Math.max(0, Math.min(1, (y1 - lc[1]) / ch)),
                Math.max(0, Math.min(1, (x2 - lc[0]) / cw)),
                Math.max(0, Math.min(1, (y2 - lc[1]) / ch))];
      }
    }
    return [x1, y1, x2, y2];
  }

  function gameRectToPreview(rect) {
    var x1 = Math.min(rect[0], rect[2]);
    var y1 = Math.min(rect[1], rect[3]);
    var x2 = Math.max(rect[0], rect[2]);
    var y2 = Math.max(rect[1], rect[3]);
    var lc = S.lockedCrop;
    if (Array.isArray(lc) && lc.length === 4) {
      var cw = lc[2] - lc[0];
      var ch = lc[3] - lc[1];
      if (cw > 1e-4 && ch > 1e-4) {
        return [lc[0] + x1 * cw, lc[1] + y1 * ch, lc[0] + x2 * cw, lc[1] + y2 * ch];
      }
    }
    return [x1, y1, x2, y2];
  }

  function toggleMiniMode() {
    if (S.featureMode) toggleFeatureMode();
    if (S.cropMode) toggleCropMode();
    S.miniMode = !S.miniMode;
    var btn = $("btn-mini-mode");
    var canvas = $("live-canvas");
    if (btn) btn.textContent = S.miniMode ? "退出框选小地图" : "框选小地图";
    if (canvas) {
      if (S.miniMode) canvas.classList.add("crop-mode");
      else canvas.classList.remove("crop-mode");
    }
    if (S.miniMode) {
      S.miniDraft = null;
      if (!S.previewOn) startPreview();
      setText("preview-hint", "框选小地图：在实时画面上拖拽框住小地图区域，松开鼠标自动保存并恢复识别");
      log("进入小地图框选模式：拖拽框选小地图区域，松开即自动保存");
    } else {
      S.draggingMini = false;
      drawOverlay();
    }
  }

  function clearMinimapRect() {
    command("set_minimap_rect", { rect_norm: null }).then(function (r) {
      if (r.ok) {
        S.miniRect = null;
        S.miniMode = false;
        S.miniDraft = null;
        var btn = $("btn-mini-mode");
        var cv = $("live-canvas");
        if (btn) btn.textContent = "框选小地图";
        if (cv) cv.classList.remove("crop-mode");
        log("小地图已恢复自动识别");
        drawOverlay();
        refreshState();
      } else {
        log("恢复自动识别小地图失败: " + (r.error || "未知错误"));
      }
    }).catch(function (e) { log("恢复自动识别小地图异常: " + e); });
  }

  function bindCropCanvas() {
    var canvas = $("live-canvas");
    if (!canvas) return;
    canvas.addEventListener("pointerdown", function (ev) {
      if (!S.cropMode && !S.featureMode && !S.miniMode) return;
      var p = canvasNormPoint(canvas, ev);
      if (!p) return;
      if (S.featureMode) {
        S.draggingFeature = true;
        S.featureDraft = [p[0], p[1], p[0], p[1]];
        if (canvas.setPointerCapture) canvas.setPointerCapture(ev.pointerId);
        drawOverlay();
        return;
      }
      if (S.miniMode) {
        S.draggingMini = true;
        S.miniDraft = [p[0], p[1], p[0], p[1]];
        if (canvas.setPointerCapture) canvas.setPointerCapture(ev.pointerId);
        drawOverlay();
        return;
      }
      S.draggingCrop = true;
      S.cropDraft = [p[0], p[1], p[0], p[1]];
      if (canvas.setPointerCapture) canvas.setPointerCapture(ev.pointerId);
      drawOverlay();
    });
    canvas.addEventListener("pointermove", function (ev) {
      var p = canvasNormPoint(canvas, ev);
      if (!p) return;
      if (S.draggingFeature && S.featureMode) {
        if (!S.featureDraft) return;
        S.featureDraft[2] = p[0];
        S.featureDraft[3] = p[1];
        drawOverlay();
        return;
      }
      if (S.draggingMini && S.miniMode) {
        if (!S.miniDraft) return;
        S.miniDraft[2] = p[0];
        S.miniDraft[3] = p[1];
        drawOverlay();
        return;
      }
      if (!S.draggingCrop || !S.cropMode) return;
      if (!S.cropDraft) return;
      S.cropDraft[2] = p[0];
      S.cropDraft[3] = p[1];
      drawOverlay();
    });
    var finish = function () {
      if (S.draggingMini) {
        S.draggingMini = false;
        if (S.miniDraft) {
          var px1 = Math.min(S.miniDraft[0], S.miniDraft[2]);
          var py1 = Math.min(S.miniDraft[1], S.miniDraft[3]);
          var px2 = Math.max(S.miniDraft[0], S.miniDraft[2]);
          var py2 = Math.max(S.miniDraft[1], S.miniDraft[3]);
          if (px2 - px1 < 0.01 || py2 - py1 < 0.01) {
            S.miniDraft = null;
            drawOverlay();
            return;
          }
          var gr = previewRectToGame(px1, py1, px2, py2);
          var rect = [gr[0], gr[1], gr[2] - gr[0], gr[3] - gr[1]].map(function (v) {
            return Math.round(v * 100000) / 100000;
          });
          command("set_minimap_rect", { rect_norm: rect }).then(function (r) {
            if (r.ok) {
              S.miniRect = r.rect_norm ? r.rect_norm.slice() : rect;
              S.miniMode = false;
              S.miniDraft = null;
              var btn = $("btn-mini-mode");
              var cv = $("live-canvas");
              if (btn) btn.textContent = "框选小地图";
              if (cv) cv.classList.remove("crop-mode");
              setText("preview-hint", "小地图框选已保存，小地图定位已按新框生效");
              log("小地图框选已保存: " + JSON.stringify(rect));
              drawOverlay();
              refreshState();
            } else {
              S.miniDraft = null;
              log("保存小地图框选失败: " + (r.error || "未知错误"));
              drawOverlay();
            }
          }).catch(function (e) {
            S.miniDraft = null;
            log("保存小地图框选异常: " + e);
            drawOverlay();
          });
        }
        drawOverlay();
        return;
      }
      if (S.draggingFeature) {
        S.draggingFeature = false;
        if (S.featureDraft) {
          var fx1 = Math.min(S.featureDraft[0], S.featureDraft[2]);
          var fy1 = Math.min(S.featureDraft[1], S.featureDraft[3]);
          var fx2 = Math.max(S.featureDraft[0], S.featureDraft[2]);
          var fy2 = Math.max(S.featureDraft[1], S.featureDraft[3]);
          S.featureDraft = [fx1, fy1, fx2, fy2];
          setText("feat-hint", "已框选角色特征区域（归一化）：" + [fx1, fy1, fx2, fy2].map(function (v) {
            return v.toFixed(3);
          }).join(", ") + "；点击“保存角色特征”生效");
        }
        drawOverlay();
        return;
      }
      if (!S.draggingCrop) return;
      S.draggingCrop = false;
      if (S.cropDraft) {
        var x1 = Math.min(S.cropDraft[0], S.cropDraft[2]);
        var y1 = Math.min(S.cropDraft[1], S.cropDraft[3]);
        var x2 = Math.max(S.cropDraft[0], S.cropDraft[2]);
        var y2 = Math.max(S.cropDraft[1], S.cropDraft[3]);
        S.cropDraft = [x1, y1, x2, y2];
        setText("crop-hint", "框选区域（归一化）：" + [x1, y1, x2, y2].map(function (v) {
          return v.toFixed(3);
        }).join(", ") + "；点击“锁定窗口”生效");
      }
      drawOverlay();
    };
    canvas.addEventListener("pointerup", finish);
    canvas.addEventListener("pointercancel", finish);
  }

  function toggleCropMode() {
    if (S.featureMode) toggleFeatureMode();
    S.cropMode = !S.cropMode;
    var btn = $("btn-crop-mode");
    var canvas = $("live-canvas");
    if (btn) btn.textContent = S.cropMode ? "退出框选" : "框选游戏窗口";
    if (canvas) {
      if (S.cropMode) canvas.classList.add("crop-mode");
      else canvas.classList.remove("crop-mode");
    }
    if (!S.cropMode) {
      S.cropDraft = S.lockedCrop ? S.lockedCrop.slice() : null;
    } else {
      if (!S.previewOn) startPreview();   // ensure live frame is visible for dragging
      S.cropDraft = S.lockedCrop ? S.lockedCrop.slice() : null;
      setText("crop-hint", "框选模式：在实时画面上按住鼠标拖拽框住游戏窗口区域，然后点击“锁定窗口”");
      log("进入框选模式：在实时画面上拖拽框选游戏窗口");
    }
    drawOverlay();
  }

  function applyCrop() {
    var rect = S.cropDraft;
    if (!rect || rect.length !== 4) {
      log("请先点击“框选游戏窗口”并在画面上拖拽框选");
      return;
    }
    var x1 = Math.min(rect[0], rect[2]);
    var y1 = Math.min(rect[1], rect[3]);
    var x2 = Math.max(rect[0], rect[2]);
    var y2 = Math.max(rect[1], rect[3]);
    if (x2 - x1 < 0.05 || y2 - y1 < 0.05) {
      log("框选区域过小，请重新框选游戏窗口");
      return;
    }
    var norm = [x1, y1, x2, y2].map(function (v) { return Math.round(v * 10000) / 10000; });
    command("set_capture_crop", { crop_norm: norm }).then(function (r) {
      if (r.ok) {
        S.lockedCrop = r.crop_norm ? r.crop_norm.slice() : null;
        S.cropDraft = S.lockedCrop ? S.lockedCrop.slice() : null;
        S.cropMode = false;
        var btn = $("btn-crop-mode");
        var cv = $("live-canvas");
        if (btn) btn.textContent = "框选游戏窗口";
        if (cv) cv.classList.remove("crop-mode");
        log("已锁定游戏窗口: " + (S.lockedCrop ? S.lockedCrop.join(", ") : "全画面"));
        drawOverlay();
        refreshState();
      } else {
        log("锁定窗口失败: " + (r.error || "未知错误"));
      }
    }).catch(function (e) { log("锁定窗口异常: " + e); });
  }

  function autoLocateWindow() {
    log("开始自动扫描左上角窗口标题（冒险岛怀旧服）...");
    command("auto_locate_window", {}).then(function (r) {
      if (r.ok) {
        S.lockedCrop = Array.isArray(r.crop_norm) ? r.crop_norm.slice() : null;
        S.cropDraft = S.lockedCrop ? S.lockedCrop.slice() : null;
        S.cropMode = false;
        var btn = $("btn-crop-mode");
        var cv = $("live-canvas");
        if (btn) btn.textContent = "框选游戏窗口";
        if (cv) cv.classList.remove("crop-mode");
        log("自动定位成功: 标题=" + (r.text || "") + " 置信度=" +
          (typeof r.score === "number" ? r.score.toFixed(2) : "-") +
          " 裁剪=" + (S.lockedCrop ? S.lockedCrop.join(", ") : "-"));
        drawOverlay();
        refreshState();
      } else {
        log("自动定位失败: " + (r.error || "未知错误"));
      }
    }).catch(function (e) { log("自动定位异常: " + e); });
  }

  function clearCrop() {
    command("set_capture_crop", { crop_norm: null }).then(function (r) {
      if (r.ok) {
        S.lockedCrop = null;
        S.cropDraft = null;
        S.cropMode = false;
        var btn = $("btn-crop-mode");
        var cv = $("live-canvas");
        if (btn) btn.textContent = "框选游戏窗口";
        if (cv) cv.classList.remove("crop-mode");
        log("已解除游戏窗口锁定（全画面）");
        drawOverlay();
        refreshState();
      } else {
        log("解除锁定失败: " + (r.error || "未知错误"));
      }
    }).catch(function (e) { log("解除锁定异常: " + e); });
  }

  // ---- custom character feature selection ----
  function featBaseDims() {
    var base = S.featBase;
    if (base && base.width > 0 && base.height > 0) return [base.width, base.height];
    return [1375, 801];
  }

  function featDrawMetrics() {
    var canvas = $("feat-canvas");
    var base = S.featBase;
    if (!canvas || !base || !base.width || !base.height) return null;
    var v = S.featView || (S.featView = { z: 1, ox: 0, oy: 0 });
    var baseScale = canvas.width / base.width;
    var drawW = base.width * baseScale * v.z;
    var drawH = base.height * baseScale * v.z;
    return { canvas: canvas, base: base, view: v, drawW: drawW, drawH: drawH };
  }

  function clampFeatView() {
    var d = featDrawMetrics();
    if (!d) return;
    var v = d.view;
    if (v.z <= 1.001) {
      v.z = 1;
      v.ox = 0;
      v.oy = 0;
      return;
    }
    v.ox = Math.min(0, Math.max(d.canvas.width - d.drawW, v.ox));
    v.oy = Math.min(0, Math.max(d.canvas.height - d.drawH, v.oy));
  }

  function fitFeatureCanvas(resetView) {
    var stage = $("feat-stage");
    var canvas = $("feat-canvas");
    if (!stage || !canvas) return;
    var dims = featBaseDims();
    var cw = stage.clientWidth - 4;
    var ch = stage.clientHeight - 4;
    if (cw <= 0 || ch <= 0) return;
    var scale = Math.min(cw / dims[0], ch / dims[1]);
    var dispW = Math.max(1, Math.floor(dims[0] * scale));
    var dispH = Math.max(1, Math.floor(dims[1] * scale));
    canvas.style.width = dispW + "px";
    canvas.style.height = dispH + "px";
    if (canvas.width !== dispW || canvas.height !== dispH) {
      canvas.width = dispW;
      canvas.height = dispH;
    }
    if (resetView || !S.featView) S.featView = { z: 1, ox: 0, oy: 0 };
    clampFeatView();
  }

  function drawFeatureModalCanvas() {
    if (!S.featureMode) return;
    var canvas = $("feat-canvas");
    if (!canvas) return;
    var ctx = canvas.getContext("2d");
    if (!ctx) return;
    if (!S.featBase) {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      return;
    }
    clampFeatView();
    var d = featDrawMetrics();
    if (!d) return;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(d.base, d.view.ox, d.view.oy, d.drawW, d.drawH);
    var fr = S.featureDraft;
    if (fr && fr.length === 4) {
      var fx1 = d.view.ox + Math.min(fr[0], fr[2]) * d.drawW;
      var fy1 = d.view.oy + Math.min(fr[1], fr[3]) * d.drawH;
      var fx2 = d.view.ox + Math.max(fr[0], fr[2]) * d.drawW;
      var fy2 = d.view.oy + Math.max(fr[1], fr[3]) * d.drawH;
      if (fx2 - fx1 >= 2 && fy2 - fy1 >= 2) {
        ctx.save();
        ctx.fillStyle = "rgba(0,0,0,0.5)";
        var cx1 = Math.max(0, Math.min(canvas.width, fx1));
        var cy1 = Math.max(0, Math.min(canvas.height, fy1));
        var cx2 = Math.max(0, Math.min(canvas.width, fx2));
        var cy2 = Math.max(0, Math.min(canvas.height, fy2));
        ctx.fillRect(0, 0, canvas.width, cy1);
        ctx.fillRect(0, cy2, canvas.width, canvas.height - cy2);
        ctx.fillRect(0, cy1, cx1, cy2 - cy1);
        ctx.fillRect(cx2, cy1, canvas.width - cx2, cy2 - cy1);
        ctx.setLineDash([6, 4]);
        ctx.strokeStyle = "#66e28a";
        ctx.lineWidth = 2;
        ctx.strokeRect(fx1 + 1, fy1 + 1, fx2 - fx1 - 2, fy2 - fy1 - 2);
        ctx.fillStyle = "#66e28a";
        ctx.font = "13px sans-serif";
        ctx.fillText("角色特征样本", fx1 + 4, Math.max(16, fy1 - 5));
        ctx.restore();
      }
    }
  }

  function featPoint(ev) {
    var d = featDrawMetrics();
    if (!d) return null;
    var canvas = d.canvas;
    var rect = canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return null;
    var sx = (ev.clientX - rect.left) * (canvas.width / rect.width);
    var sy = (ev.clientY - rect.top) * (canvas.height / rect.height);
    var nx = (sx - d.view.ox) / d.drawW;
    var ny = (sy - d.view.oy) / d.drawH;
    nx = Math.min(1, Math.max(0, nx));
    ny = Math.min(1, Math.max(0, ny));
    return [nx, ny];
  }

  function openFeatureModal() {
    var m = $("feat-modal");
    if (m) m.hidden = false;
    S.featureDraft = null;
    S.featBase = null;
    S.featView = { z: 1, ox: 0, oy: 0 };
    fitFeatureCanvas(true);
    drawFeatureModalCanvas();
    requestSnapshot();
  }

  function closeFeatureModal() {
    var m = $("feat-modal");
    if (m) m.hidden = true;
  }

  function requestSnapshot() {
    S.featureDraft = null;
    setText("feat-modal-hint", "正在快速截屏...");
    var seq = S.gen;
    command("capture_anchor_snapshot", {}).then(function (r) {
      if (!r || !r.ok) throw new Error((r && r.error) || "截屏失败");
      return fetch("/api/anchor_frame?t=" + Date.now(), { cache: "no-store" });
    }).then(function (resp) {
      if (!resp || resp.status !== 200) throw new Error("获取截屏失败");
      return resp.blob();
    }).then(function (blob) {
      if (!S.featureMode || seq !== S.gen) return null;
      if (typeof createImageBitmap === "function") {
        return createImageBitmap(blob).then(function (bmp) {
          if (!S.featureMode || seq !== S.gen) {
            if (bmp && bmp.close) bmp.close();
            return;
          }
          if (!S.featBase) S.featBase = document.createElement("canvas");
          S.featBase.width = bmp.width;
          S.featBase.height = bmp.height;
          S.featBase.getContext("2d").drawImage(bmp, 0, 0);
          if (bmp.close) bmp.close();
          S.featView = { z: 1, ox: 0, oy: 0 };
          setText("feat-zoom-txt", "缩放 100%");
          fitFeatureCanvas(true);
          drawFeatureModalCanvas();
          setText("feat-modal-hint", "已快速截屏 " + S.featBase.width + "x" + S.featBase.height +
            "：滚轮缩放 · 右键拖拽平移 · 左键拖拽框选角色特征，选好识别标准后点击“保存角色特征”");
        });
      }
      return null;
    }).catch(function (e) {
      setText("feat-modal-hint", "截屏失败: " + e);
      log("截屏失败: " + e);
    });
  }

  function bindFeatureCanvas() {
    var canvas = $("feat-canvas");
    if (!canvas) return;
    var finishDrag = function () {
      if (!S.draggingFeature) return;
      S.draggingFeature = false;
      if (S.featureDraft) {
        var fx1 = Math.min(S.featureDraft[0], S.featureDraft[2]);
        var fy1 = Math.min(S.featureDraft[1], S.featureDraft[3]);
        var fx2 = Math.max(S.featureDraft[0], S.featureDraft[2]);
        var fy2 = Math.max(S.featureDraft[1], S.featureDraft[3]);
        S.featureDraft = [fx1, fy1, fx2, fy2];
        var txt = "已框选角色特征区域（归一化）：" + [fx1, fy1, fx2, fy2].map(function (v) {
          return v.toFixed(3);
        }).join(", ") + "；选择识别标准后点击“保存角色特征”";
        setText("feat-hint", txt);
        setText("feat-modal-hint", txt);
      }
      drawFeatureModalCanvas();
    };
    canvas.addEventListener("contextmenu", function (ev) { ev.preventDefault(); });
    canvas.addEventListener("pointerdown", function (ev) {
      if (!S.featureMode) return;
      if (ev.button === 1 || ev.button === 2) {
        var d = featDrawMetrics();
        if (!d || d.view.z <= 1.001) return;
        ev.preventDefault();
        var rect = canvas.getBoundingClientRect();
        S.featPan = {
          x: ev.clientX, y: ev.clientY, ox: d.view.ox, oy: d.view.oy,
          rx: rect.width ? canvas.width / rect.width : 1,
          ry: rect.height ? canvas.height / rect.height : 1
        };
        return;
      }
      if (ev.button !== 0) return;
      var p = featPoint(ev);
      if (!p) return;
      ev.preventDefault();
      S.draggingFeature = true;
      S.featureDraft = [p[0], p[1], p[0], p[1]];
      if (canvas.setPointerCapture) {
        try { canvas.setPointerCapture(ev.pointerId); } catch (e) { /* ignore */ }
      }
      drawFeatureModalCanvas();
    });
    window.addEventListener("pointermove", function (ev) {
      if (!S.featureMode) return;
      if (S.featPan) {
        var d = featDrawMetrics();
        if (!d) return;
        var pan = S.featPan;
        d.view.ox = pan.ox + (ev.clientX - pan.x) * pan.rx;
        d.view.oy = pan.oy + (ev.clientY - pan.y) * pan.ry;
        clampFeatView();
        drawFeatureModalCanvas();
        return;
      }
      if (!S.draggingFeature || !S.featureDraft) return;
      var p = featPoint(ev);
      if (!p) return;
      S.featureDraft[2] = p[0];
      S.featureDraft[3] = p[1];
      drawFeatureModalCanvas();
    });
    var finishAll = function () {
      if (S.featPan) {
        S.featPan = null;
        return;
      }
      finishDrag();
    };
    window.addEventListener("pointerup", finishAll);
    window.addEventListener("pointercancel", finishAll);
    canvas.addEventListener("wheel", function (ev) {
      if (!S.featureMode) return;
      var d = featDrawMetrics();
      if (!d) return;
      ev.preventDefault();
      var rect = canvas.getBoundingClientRect();
      if (!rect.width || !rect.height) return;
      var sx = (ev.clientX - rect.left) * (canvas.width / rect.width);
      var sy = (ev.clientY - rect.top) * (canvas.height / rect.height);
      var v = d.view;
      var nx = (sx - v.ox) / d.drawW;
      var ny = (sy - v.oy) / d.drawH;
      var factor = ev.deltaY < 0 ? 1.15 : 1 / 1.15;
      var newZ = Math.min(6, Math.max(1, v.z * factor));
      if (newZ <= 1.001) {
        S.featView = { z: 1, ox: 0, oy: 0 };
        setText("feat-zoom-txt", "缩放 100%");
      } else {
        var baseScale = canvas.width / S.featBase.width;
        var drawW = S.featBase.width * baseScale * newZ;
        var drawH = S.featBase.height * baseScale * newZ;
        v.z = newZ;
        v.ox = sx - nx * drawW;
        v.oy = sy - ny * drawH;
        clampFeatView();
        setText("feat-zoom-txt", "缩放 " + Math.round(newZ * 100) + "%");
      }
      drawFeatureModalCanvas();
    }, { passive: false });
  }

  function toggleFeatureMode() {
    S.featureMode = !S.featureMode;
    var btn = $("btn-feat-mode");
    var canvas = $("live-canvas");
    if (btn) btn.textContent = S.featureMode ? "退出框选" : "框选角色特征";
    if (canvas) {
      if (S.featureMode) canvas.classList.add("crop-mode");
      else canvas.classList.remove("crop-mode");
    }
    if (S.featureMode) {
      if (S.cropMode) {
        S.cropMode = false;
        var cbtn = $("btn-crop-mode");
        if (cbtn) cbtn.textContent = "框选游戏窗口";
        if (canvas) canvas.classList.remove("crop-mode");
      }
      S.featureDraft = null;
      if (!S.previewOn) startPreview();
      openFeatureModal();
      setText("feat-hint", "角色特征框选模式：快速截屏上滚轮缩放、拖拽框住角色名牌或明显服饰特征，选择识别标准后点击“保存角色特征”");
      log("进入角色特征框选模式：快速截屏，拖拽框选角色名牌/服饰特征");
    } else {
      S.draggingFeature = false;
      S.featPan = null;
      closeFeatureModal();
      drawOverlay();
    }
  }

  function applyFeature() {
    var rect = S.featureDraft;
    if (!rect || rect.length !== 4) {
      log("请先点击“框选角色特征”并在画面上拖拽框选");
      setText("feat-modal-hint", "请先在放大画面上拖拽框选角色特征区域");
      return;
    }
    var x1 = Math.min(rect[0], rect[2]);
    var y1 = Math.min(rect[1], rect[3]);
    var x2 = Math.max(rect[0], rect[2]);
    var y2 = Math.max(rect[1], rect[3]);
    if (x2 - x1 < 0.005 || y2 - y1 < 0.005) {
      log("角色特征框选过小，请重新框选");
      setText("feat-modal-hint", "框选区域过小，请重新拖拽框选");
      return;
    }
    // HD snapshot coords are game-frame normalized; convert to preview-frame normalized for backend
    var pr = [x1, y1, x2, y2];
    var lc = S.lockedCrop;
    if (Array.isArray(lc) && lc.length === 4) {
      var cw = lc[2] - lc[0];
      var ch = lc[3] - lc[1];
      if (cw > 1e-4 && ch > 1e-4) {
        pr = [lc[0] + x1 * cw, lc[1] + y1 * ch, lc[0] + x2 * cw, lc[1] + y2 * ch];
      }
    }
    var norm = pr.map(function (v) { return Math.round(v * 10000) / 10000; });
    var selStd = $("sel-feat-standard");
    var std = selStd ? selStd.value : "auto";
    command("set_character_anchor", { rect_norm: norm, standard: std }).then(function (r) {
      if (r.ok) {
        S.featureMode = false;
        var btn = $("btn-feat-mode");
        var cv = $("live-canvas");
        if (btn) btn.textContent = "框选角色特征";
        if (cv) cv.classList.remove("crop-mode");
        closeFeatureModal();
        var stdName = r.standard === "nameplate" ? "名牌/勋章" : (r.standard === "fullbody" ? "全身/服饰" : (r.standard || std));
        log("已保存自定义角色特征模板（识别标准=" + stdName + "）");
        drawOverlay();
        refreshState();
      } else {
        log("保存角色特征失败: " + (r.error || "未知错误"));
        setText("feat-modal-hint", "保存失败: " + (r.error || "未知错误"));
      }
    }).catch(function (e) {
      log("保存角色特征异常: " + e);
      setText("feat-modal-hint", "保存异常: " + e);
    });
  }

  function runLocCompare() {
    var out = $("loc-compare-out");
    if (out) out.textContent = "正在执行三者识别校验...";
    command("compare_localization", {}).then(function (r) {
      if (!r || !r.ok) throw new Error((r && r.error) || "校验失败");
      var y = r.yellow_dot || {};
      var ny = r.no_yellow || {};
      var f = r.feature || {};
      var lines = [];
      lines.push("地图: " + (r.map_name || r.map_id));
      lines.push("【黄点】found=" + y.found +
        " 世界raw=(" + (y.world_raw || []).join(", ") + ")" +
        " 小地图norm=(" + (y.norm_pos || []).join(", ") + ")" +
        " 模板=" + (y.template_used ? "是" : "否") +
        " 滚动=" + (y.scrolled ? "是" : "否"));
      lines.push("【无黄点】遮蔽黄点后locator_found=" + ny.masked_found +
        " 保持世界=(" + (ny.held_world || []).join(", ") + ")" +
        " 吸附后=(" + (ny.held_snapped || []).join(", ") + ")" +
        " 兜底来源=" + ny.fallback_source +
        " 与黄点Δ=(" + (r.hold_delta || []).join(", ") + ")" +
        " 容差=" + r.hold_tolerance);
      if (f.detected) {
        lines.push("【特征】检测到 屏幕=(" + (f.screen || []).join(", ") + ")" +
          " 屏幕norm=(" + (f.screen_norm || []).join(", ") + ")" +
          " bbox=" + JSON.stringify(f.bbox) +
          " score=" + f.score + " 标准=" + f.standard);
      } else {
        lines.push("【特征】未检测到" + (f.configured === false ? "（未配置模板）" : ""));
      }
      if (r.geometry) {
        lines.push("【统一性】推算镜头偏移=(" + (r.geometry.implied_camera || []).join(", ") + ")" +
          " 在本地图世界范围内=" + (r.geometry.camera_in_map_bounds ? "是" : "否") +
          " → " + (r.unified ? "三者位置统一" : "存在偏差"));
      } else {
        lines.push("【统一性】缺少黄点或特征结果，无法几何校验 → 否");
      }
      if (out) out.textContent = lines.join("\n");
      log("三者识别校验完成: unified=" + r.unified);
    }).catch(function (e) {
      if (out) out.textContent = "校验失败: " + e;
      log("三者识别校验失败: " + e);
    });
  }

  function clearFeature() {
    command("clear_character_anchor", {}).then(function (r) {
      if (r.ok) {
        S.featureDraft = null;
        S.featureMode = false;
        var btn = $("btn-feat-mode");
        var cv = $("live-canvas");
        if (btn) btn.textContent = "框选角色特征";
        if (cv) cv.classList.remove("crop-mode");
        closeFeatureModal();
        log("已清除自定义角色特征模板");
        drawOverlay();
        refreshState();
      } else {
        log("清除角色特征失败: " + (r.error || "未知错误"));
      }
    }).catch(function (e) { log("清除角色特征异常: " + e); });
  }

  // ---- controls wiring ----
  function switchTab(tab) {
    S.tab = tab;
    ["overview", "topology", "vision"].forEach(function (t) {
      var page = $("page-" + t);
      var btn = $("tab-" + t);
      if (page) {
        if (t === tab) page.classList.add("active"); else page.classList.remove("active");
      }
      if (btn) {
        if (t === tab) btn.classList.add("active"); else btn.classList.remove("active");
      }
    });
    if (tab === "topology") {
      loadTopology();
      loadCustomTopologyEditor();
      startLiveTimer();
    } else {
      stopLiveTimer();
      clearMinimap();
    }
  }

  function applyRecognitionMethod() {
    var sel = $("sel-recognition");
    if (!sel) return;
    command("set_live", { recognition_method: sel.value }).then(function (r) {
      if (r.ok) log("识别方式已切换: " + sel.value);
      else log("识别方式切换失败: " + (r.error || "未知错误"));
    }).catch(function (e) { log("识别方式切换异常: " + e); });
  }

  function applyLiveSettings() {
    var payload = {};
    payload.use_cv = !!($("chk-use-cv") && $("chk-use-cv").checked);
    payload.use_yolo = !!($("chk-use-yolo") && $("chk-use-yolo").checked);
    payload.show_labels = !!($("chk-show-labels") && $("chk-show-labels").checked);
    var fpsNode = $("inp-target-fps");
    if (fpsNode && String(fpsNode.value || "").trim() !== "") {
      var fps = parseFloat(fpsNode.value);
      if (isFinite(fps) && fps >= 5 && fps <= 60) payload.target_fps = fps;
    }
    var hystNode = $("inp-facing-hyst");
    if (hystNode && String(hystNode.value || "").trim() !== "") {
      var hyst = parseInt(hystNode.value, 10);
      if (isFinite(hyst) && hyst >= 1 && hyst <= 10) payload.facing_hysteresis = hyst;
    }
    command("set_live", payload).then(function (r) {
      if (r.ok) log("视觉参数已自动更新");
      else log("视觉参数更新失败: " + (r.error || "未知错误"));
    }).catch(function (e) { log("视觉参数更新异常: " + e); });
  }

  function bindTopoSvg() {
    var svg = $("topo-svg");
    if (!svg) return;
    svg.addEventListener("wheel", function (ev) {
      ev.preventDefault();
      var factor = ev.deltaY > 0 ? 1.15 : 0.87;
      var pt = svg.createSVGPoint();
      pt.x = ev.clientX;
      pt.y = ev.clientY;
      var ctm = svg.getScreenCTM();
      if (!ctm) return;
      var loc = pt.matrixTransform(ctm.inverse());
      S.vb.x = loc.x - (loc.x - S.vb.x) * factor;
      S.vb.y = loc.y - (loc.y - S.vb.y) * factor;
      S.vb.w *= factor;
      S.vb.h *= factor;
      applyViewBox();
    }, { passive: false });
    svg.addEventListener("pointerdown", function (ev) {
      S.drag = { px: ev.clientX, py: ev.clientY, x: S.vb.x, y: S.vb.y };
      if (svg.setPointerCapture) svg.setPointerCapture(ev.pointerId);
    });
    svg.addEventListener("pointermove", function (ev) {
      if (!S.drag) return;
      var rect = svg.getBoundingClientRect();
      if (!rect.width || !rect.height) return;
      var dx = (ev.clientX - S.drag.px) * (S.vb.w / rect.width);
      var dy = (ev.clientY - S.drag.py) * (S.vb.h / rect.height);
      S.vb.x = S.drag.x - dx;
      S.vb.y = S.drag.y - dy;
      applyViewBox();
    });
    var endDrag = function () { S.drag = null; };
    svg.addEventListener("pointerup", endDrag);
    svg.addEventListener("pointercancel", endDrag);
    svg.addEventListener("pointerleave", endDrag);
  }

  function autoBind(id, fn, ms) {
    var node = $(id);
    if (!node) return;
    var timer = null;
    node.addEventListener("change", function () {
      if (timer) { clearTimeout(timer); timer = null; }
      fn();
    });
    node.addEventListener("input", function () {
      if (timer) clearTimeout(timer);
      timer = setTimeout(function () { timer = null; fn(); }, ms || 650);
    });
  }

  function applyNavParams() {
    var specs = [
      ["inp-speed", "speed_pct", 50, 200, "速度%"],
      ["inp-tp", "teleport_dist_x", 40, 500, "传送距离x"],
      ["inp-cliff", "cliff_margin_px", 0, 60, "崖边余量px"]
    ];
    var payload = {};
    for (var i = 0; i < specs.length; i++) {
      var sp = specs[i];
      var node = $(sp[0]);
      if (!node || String(node.value || "").trim() === "") continue;
      var v = parseFloat(node.value);
      if (!isFinite(v) || v < sp[2] || v > sp[3]) {
        log(sp[4] + "未应用: 需填写 " + sp[2] + ".." + sp[3] + " 的数字");
        return;
      }
      payload[sp[1]] = v;
    }
    if (!Object.keys(payload).length) return;
    command("set_nav_params", payload).then(function (r) {
      if (r.ok) {
        log("导航参数已自动生效: 速度" + (payload.speed_pct !== undefined ? payload.speed_pct : "-") +
          "% 传送距离" + (payload.teleport_dist_x !== undefined ? payload.teleport_dist_x : "-") +
          "px 崖边余量" + (payload.cliff_margin_px !== undefined ? payload.cliff_margin_px : "-") + "px");
      } else log("导航参数应用失败: " + (r.error || "未知错误"));
    }).catch(function (e) { log("导航参数异常: " + e); });
  }

  function loadMapById(mid, label) {
    if (!mid || isNaN(mid)) { log("请输入有效的地图编号"); return; }
    command("load_map", { map_id: mid }).then(function (r) {
      if (r.ok) {
        log("地图已加载: " + (label || r.name || "") + " (" + (r.map_id || mid) + ")");
        S.skillsSig = "";
        return loadTopology().then(function () {
          return loadCustomTopologyEditor(mid);
        });
      }
      log("地图加载失败: " + (r.error || "未知错误"));
      return null;
    }).catch(function (e) { log("地图加载异常: " + e); });
  }

  function loadMapList() {
    fetchJson("/api/maps").then(function (r) {
      if (r.status !== 200 || !r.data || !r.data.ok) return;
      var sel = $("sel-map-list");
      if (!sel) return;
      var cur = sel.value;
      sel.innerHTML = "";
      var first = document.createElement("option");
      first.value = "";
      first.textContent = "自动识别中 / 请选择地图";
      sel.appendChild(first);
      (r.data.maps || []).forEach(function (m) {
        var o = document.createElement("option");
        o.value = String(m.map_id);
        o.textContent = m.name + " (" + m.map_id + ")";
        sel.appendChild(o);
      });
      if (cur) sel.value = cur;
      else if (r.data.current) sel.value = String(r.data.current);
      S.mapListLoaded = true;
    }).catch(function () {});
  }

  function startScript() {
    var modeSel = $("sel-patrol-mode");
    var mode = modeSel ? modeSel.value : "stationary";
    var names = { stationary: "原地打怪", platform: "本平台打怪", full_map: "全图巡逻" };
    log("正在启动脚本…");
    command("start", {}).then(function (r) {
      if (r.state) applyState(r.state);
      if (!r.ok) {
        log("启动脚本失败: " + (r.error || "未知错误"));
        return null;
      }
      if (!r.state || !r.state.running) {
        log("启动脚本失败: " + ((r.state && r.state.error) || "引擎未能运行"));
        return null;
      }
      var inp = r.state.input || (S.state && S.state.input) || null;
      var prep = Promise.resolve();
      if (inp && inp.mode === "local_window" && !inp.bound) {
        prep = command("bind_local_window", {}).then(function (br) {
          if (br && br.ok) log("本机窗口已绑定");
          else log("本机窗口绑定失败: " + ((br && br.error) || "未找到游戏窗口"));
          return null;
        }).catch(function (e) {
          log("本机窗口绑定异常: " + e);
          return null;
        });
      }
      return prep.then(function () {
        if (!S.previewOn) startPreview(); else acquireLease();
        return command("set_patrol_mode", { mode: mode });
      }).then(function (pr) {
        if (!pr) return null;
        if (pr.pending) {
          log("启动脚本成功，等待自动识别地图后自动开始: " +
            (names[pr.pending_patrol_mode || mode] || mode) +
            (pr.map_ocr_error ? ("（OCR异常: " + pr.map_ocr_error + "）") : ""));
        } else if (pr.ok) {
          log("启动脚本成功，打怪模式: " + (names[mode] || mode));
        } else {
          log("启动脚本失败: " + (pr.error || "未知错误"));
        }
        refreshState();
        return pr;
      });
    }).catch(function (e) { log("启动脚本异常: " + e); });
  }

  function bind() {
    ["overview", "topology", "vision"].forEach(function (t) {
      var btn = $("tab-" + t);
      if (btn) btn.addEventListener("click", function () { switchTab(t); });
    });
    var on = function (id, ev, fn) {
      var node = $(id);
      if (node) node.addEventListener(ev, fn);
    };
    bindTopologyEditor();
    on("btn-start", "click", startScript);
    on("btn-stop", "click", function () {
      command("set_patrol_mode", { mode: "off" }).catch(function () { return null; }).then(function () {
        return command("stop", {});
      }).then(function (r) {
        log("停止脚本: " + (r && r.ok ? "成功" : ("失败 " + ((r && r.error) || ""))));
        if (r && r.state) applyState(r.state);
        stopPreview();
        refreshState();
      }).catch(function (e) { log("停止异常: " + e); });
    });
    on("btn-release", "click", function () {
      command("release_all", {}).then(function () { log("已释放全部按键"); }).catch(function () {});
    });
    on("btn-mini-mode", "click", toggleMiniMode);
    on("btn-mini-clear", "click", clearMinimapRect);
    on("btn-crop-auto", "click", autoLocateWindow);
    on("btn-crop-mode", "click", toggleCropMode);
    on("btn-crop-apply", "click", applyCrop);
    on("btn-crop-clear", "click", clearCrop);
    on("btn-feat-mode", "click", toggleFeatureMode);
    on("btn-feat-apply", "click", applyFeature);
    on("btn-feat-clear", "click", clearFeature);
    on("btn-loc-compare", "click", runLocCompare);
    on("btn-feat-modal-apply", "click", applyFeature);
    on("btn-feat-modal-cancel", "click", function () {
      if (S.featureMode) toggleFeatureMode();
    });
    on("btn-feat-recapture", "click", function () {
      requestSnapshot();
    });
    window.addEventListener("resize", function () {
      if (S.featureMode) {
        fitFeatureCanvas(true);
        drawFeatureModalCanvas();
      }
    });
    document.addEventListener("keydown", function (ev) {
      if (!S.featureMode) return;
      if (ev.key === "Escape") {
        ev.preventDefault();
        toggleFeatureMode();
      }
    });
    bindCropCanvas();
    bindFeatureCanvas();
    on("sel-map-list", "change", function (ev) {
      var v = parseInt(ev.target.value, 10);
      if (v && !isNaN(v)) loadMapById(v, ev.target.options[ev.target.selectedIndex].textContent);
    });
    on("map-id-input", "change", function (ev) {
      var mid = parseInt(String(ev.target.value || "").trim(), 10);
      if (mid && !isNaN(mid)) loadMapById(mid);
    });
    on("chk-auto-combat", "change", function (ev) {
      var v = !!ev.target.checked;
      command("set_auto_combat", { value: v }).then(function (r) {
        log("自动战斗: " + (r.ok ? (v ? "开" : "关") : ("失败 " + (r.error || ""))));
      }).catch(function () {});
    });
    autoBind("inp-speed", applyNavParams);
    autoBind("inp-tp", applyNavParams);
    autoBind("inp-cliff", applyNavParams);
    autoBind("inp-random-ms", applyRandomMs);
    autoBind("inp-recog-x", applyRecognizeRange);
    autoBind("inp-recog-y", applyRecognizeRange);
    autoBind("inp-target-fps", applyLiveSettings);
    autoBind("inp-facing-hyst", applyLiveSettings);
    on("chk-use-cv", "change", applyLiveSettings);
    on("chk-use-yolo", "change", applyLiveSettings);
    on("chk-show-labels", "change", applyLiveSettings);
    on("sel-recognition", "change", applyRecognitionMethod);
    on("btn-add-attack-skill", "click", function () {
      command("add_skill", { kind: "single" }).then(function (r) {
        if (r.ok) {
          log("已添加攻击技能: " + r.skill.name + "，可在卡片中切换单体/群攻");
          S.skillsSig = "";
          refreshState();
        } else log("添加技能失败: " + (r.error || "未知错误"));
      }).catch(function (e) { log("添加技能异常: " + e); });
    });
    on("btn-add-support-skill", "click", function () {
      command("add_skill", { kind: "support" }).then(function (r) {
        if (r.ok) {
          log("已添加辅助技能: " + r.skill.name);
          S.skillsSig = "";
          refreshState();
        } else log("添加辅助技能失败: " + (r.error || "未知错误"));
      }).catch(function (e) { log("添加辅助技能异常: " + e); });
    });
    on("chk-cal-record", "change", function (ev) {
      var v = !!ev.target.checked;
      command("set_calibration", { record_mode: v }).then(function (r) {
        log("录制校准模式: " + (r.ok ? (v ? "开" : "关") : ("失败 " + (r.error || ""))));
      }).catch(function (e) { log("校准开关异常: " + e); });
    });
    on("chk-cal-auto", "change", function (ev) {
      var v = !!ev.target.checked;
      command("set_calibration", { auto_enabled: v }).then(function (r) {
        log("运行期自动校准: " + (r.ok ? (v ? "开" : "关") : ("失败 " + (r.error || ""))));
      }).catch(function (e) { log("校准开关异常: " + e); });
    });
    on("btn-restore-topology", "click", function () {
      command("restore_topology_backup", {}).then(function (r) {
        log(r.ok ? "已恢复备份拓扑" : ("恢复备份失败: " + (r.error || "未知错误")));
      }).catch(function (e) { log("恢复备份异常: " + e); });
    });
    function inputHint(st) {
      var el = $("input-hint");
      if (!el || !st) return;
      if (st.mode === "local_window") {
        var w = st.window || {};
        el.textContent = st.bound
          ? ("本机窗口: " + (w.title || "") + " HWND=" + w.hwnd + (w.foreground ? " [前台]" : " [后台]"))
          : ("本机窗口未绑定: " + (st.last_error || ""));
      } else {
        el.textContent = "HID: " + (st.backend || "") + (st.connected ? " 已连接" : " 未连接");
      }
    }
    on("sel-input-mode", "change", function (ev) {
      var mode = (ev.target && ev.target.value) || "hid";
      command("set_input_mode", { mode: mode }).then(function (r) {
        if (r.ok) { log("输入模式已自动切换: " + mode); inputHint(r.input); }
        else { log("输入模式切换失败: " + (r.error || "未知错误")); inputHint(r.input); }
      }).catch(function (e) { log("输入模式切换异常: " + e); });
    });
    on("btn-bind-window", "click", function () {
      command("bind_local_window", {}).then(function (r) {
        if (r.ok) log("本机窗口已绑定");
        else log("本机窗口绑定失败: " + (r.error || "未知错误"));
        inputHint(r.input);
      }).catch(function (e) { log("绑定窗口异常: " + e); });
    });
    bindTopoSvg();
    document.addEventListener("visibilitychange", function () {
      if (document.hidden) {
        stopPreview();
      } else if (S.tab === "topology") {
        startLiveTimer();
      }
    });
    window.addEventListener("beforeunload", function () {
      S.alive = false;
      if (S.previewOn && navigator.sendBeacon) {
        navigator.sendBeacon("/api/command",
          new Blob([JSON.stringify({ action: "preview_release" })], { type: "application/json" }));
      }
    });
  }

  function init() {
    bind();
    log("控制台已就绪");
    refreshState();
    S.stateTimer = setInterval(refreshState, STATE_MS);
    S.logTimer = setInterval(refreshLogs, LOG_MS);
    refreshLogs();
    loadTopology();
    loadMapList();
    startPreview();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
