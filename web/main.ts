import init, { SeamoonEngine } from './pkg/seamoon_web.js';
import { NavMapOverlay } from './navMap';

const params = new URLSearchParams(location.search);
const isLocalHost =
  location.hostname === 'localhost' ||
  location.hostname === '127.0.0.1' ||
  location.hostname.endsWith('.local') ||
  /^192\.168\./.test(location.hostname) ||
  /^10\./.test(location.hostname) ||
  /^172\.(1[6-9]|2\d|3[01])\./.test(location.hostname);
const enableLocalProfiler = isLocalHost && params.get('profile') !== '0';
const isTouchDevice =
  params.get('touch') === '1' ||
  (params.get('touch') !== '0' &&
    (('ontouchstart' in window) || navigator.maxTouchPoints > 0 || window.matchMedia('(pointer: coarse)').matches));

if (isTouchDevice) {
  document.body.classList.add('is-touch');
}

const canvas = document.getElementById('gl-canvas') as HTMLCanvasElement;
const hudEl = document.getElementById('hud') as HTMLDivElement;
const helpBarEl = document.getElementById('help-bar') as HTMLDivElement;
const reticleEl = document.getElementById('reticle') as SVGElement;
const errBanner = document.getElementById('err-banner') as HTMLDivElement;
const FLIGHT_HELP_TEXT =
  'クリック: マウス視点 / WASD: 移動 / Q・E: 上下 / Z・X: ロール / Shift: 加速 / L: 自動水平ON/OFF / C: クルーズ / B: バギー / P: 月⇄地球自動飛行 / N: 宇宙ステーション / K: 月面都市 / U: 次の都市 / T: 時間 / V: 画質 / M: 地図 / H: 詳細';
const CRUISE_HELP_TEXT =
  'W/S: 機首上下 / A・D: ロール旋回 / Z・X: ラダー / E・Q: スロットル / Shift: AB / G・B: バギーへ変形 / F: 視点切替 / C: 解除 / T: 時間 / M: 地図';
const BUGGY_HELP_TEXT =
  'W: アクセル / S: ブレーキ・後退 / A・D: ステア / Space: ドリフト / Shift: ターボ / G・C: 飛行機へ変形 / F: 視点切替 / B: 解除 / T: 時間 / M: 地図';

function showError(err: unknown) {
  errBanner.style.display = 'block';
  errBanner.textContent = `Seamoon WebGL2/WASM Error:\n${String(err)}`;
  console.error(err);
}

function getPixelBudget(mobile: boolean, quality: number): { dprCap: number; maxPixels: number } {
  if (mobile) {
    return quality === 0
      ? { dprCap: 0.78, maxPixels: 620_000 }
      : quality === 1
      ? { dprCap: 1.0, maxPixels: 1_050_000 }
      : { dprCap: 1.35, maxPixels: 1_850_000 };
  }
  return quality === 0
    ? { dprCap: 0.9, maxPixels: 1_050_000 }   // ~720p
    : quality === 1
    ? { dprCap: 1.15, maxPixels: 2_150_000 }  // ~1080p (crisply upscaled via FSR RCAS on 3K/4K displays!)
    : { dprCap: Math.min(window.devicePixelRatio || 1, 2.0), maxPixels: 8_500_000 }; // native up to 4K
}

async function boot() {
  await init();

  const forceForwardZ = params.get('revz') === '0';
  let quality = isTouchDevice ? 0 : 1;
  // Automatic resolution: fraction of the quality preset's pixel size per axis
  const SCALES = [1, 0.86, 0.74, 0.62];
  let scaleStep = isTouchDevice ? 1 : 0;
  const applyCanvasSize = (eng?: SeamoonEngine) => {
    const { dprCap, maxPixels } = getPixelBudget(isTouchDevice, quality);
    let dpr = Math.min(window.devicePixelRatio || 1, dprCap);
    const cssArea = Math.max(1, window.innerWidth * window.innerHeight);
    if (cssArea * dpr * dpr > maxPixels) {
      dpr = Math.sqrt(maxPixels / cssArea);
    }
    if (quality < 2) dpr *= SCALES[scaleStep];
    const w = Math.max(1, Math.round(window.innerWidth * dpr));
    const h = Math.max(1, Math.round(window.innerHeight * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
      eng?.resize(w, h);
    }
  };
  applyCanvasSize();

  const engine = new SeamoonEngine(canvas, isTouchDevice, forceForwardZ);
  // One worker for terrain tiles, one for the much slower city cells. If either fails, build in place as before.
  const workers: Worker[] = [];
  const stopWorkers = (why: unknown) => {
    console.warn('Background world building disabled:', why);
    for (const w of workers.splice(0)) w.terminate();
    engine.set_async_builds(false);
  };
  if (params.get('workers') !== '0') {
    try {
      let up = 0;
      for (let i = 0; i < 2; i++) {
        const w = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
        workers.push(w);
        w.onerror = (e) => stopWorkers(e.message);
        w.onmessage = (e: MessageEvent<{ job: Uint32Array; bytes: Uint8Array; error?: string } | null>) => {
          if (!workers.includes(w)) return;
          if (!e.data) {
            if (++up === 2) engine.set_async_builds(true);
          } else if (e.data.error) {
            stopWorkers(e.data.error);
          } else {
            engine.deliver_job(e.data.job, e.data.bytes);
          }
        };
        w.postMessage(null);
      }
    } catch (err) {
      stopWorkers(err);
    }
  }
  function postJobs() {
    const jobs = engine.take_jobs();
    for (let i = 0; i < jobs.length && workers.length; i += 6) {
      workers[jobs[i] === 3 ? 1 : 0].postMessage({ job: jobs.slice(i, i + 6), mobile: isTouchDevice });
    }
  }

  const navMap = new NavMapOverlay(document.getElementById('nav-map') as HTMLCanvasElement, isTouchDevice);

  // URL test/spawn params
  if (params.has('lat') && params.has('lon')) {
    const lat = Number(params.get('lat'));
    const lon = Number(params.get('lon'));
    const alt = Number(params.get('alt') ?? '350');
    const hdg = Number(params.get('hdg') ?? '0');
    const pitch = Number(params.get('pitch') ?? '-10');
    if (Number.isFinite(lat) && Number.isFinite(lon)) {
      engine.teleport_earth(lat, lon, alt, hdg, pitch);
    }
  }
  if (params.get('moon') === '1') {
    engine.spawn_moon();
  }
  const nth = (key: string) => Math.max(0, Math.floor(Number(params.get(key)) || 0));
  if (params.has('station')) engine.goto_nth_structure(nth('station'), false);
  if (params.has('mooncity')) engine.goto_nth_structure(nth('mooncity'), true);
  if (params.has('city')) engine.goto_next_city();
  if (params.has('sunElev')) {
    const se = Number(params.get('sunElev'));
    if (Number.isFinite(se)) engine.set_sun_elev(se);
  }
  if (params.get('mode') === 'cruise') engine.toggle_cruise();
  else if (params.get('mode') === 'buggy') engine.toggle_buggy();
  else if (params.get('mode') === 'voyage') engine.toggle_voyage();

  window.addEventListener('resize', () => applyCanvasSize(engine));

  // ---- Input State ----
  const keys = new Set<string>();
  let showDetails = !isTouchDevice;
  let stickX = 0;
  let stickY = 0;
  let touchUp = false;
  let touchDown = false;
  let touchBoost = false;

  // Desktop keyboard & pointer lock
  window.addEventListener('keydown', (e) => {
    if (e.code === 'Space' || e.code.startsWith('Arrow')) {
      e.preventDefault();
    }
    if (e.repeat) return;
    keys.add(e.code);
    switch (e.code) {
      case 'KeyC': engine.toggle_cruise(); syncButtons(); break;
      case 'KeyB': engine.toggle_buggy(); syncButtons(); break;
      case 'KeyG': engine.transform_craft(); syncButtons(); break;
      case 'KeyF': engine.toggle_third_person(); syncButtons(); break;
      case 'KeyP': engine.toggle_voyage(); syncButtons(); break;
      case 'KeyL': engine.toggle_auto_level(); syncButtons(); break;
      case 'KeyN': engine.goto_next_structure(false); syncButtons(); break;
      case 'KeyK': engine.goto_next_structure(true); syncButtons(); break;
      case 'KeyU': engine.goto_next_city(); syncButtons(); break;
      case 'KeyT': engine.cycle_sun_time(); break;
      case 'KeyV':
        quality = engine.cycle_quality();
        applyCanvasSize(engine);
        break;
      case 'KeyH': showDetails = !showDetails; break;
      case 'KeyM': navMap.toggle(); syncButtons(); break;
      case 'BracketLeft': engine.set_sun_elev(6.0); break;
      case 'BracketRight': engine.set_sun_elev(38.0); break;
    }
  });
  window.addEventListener('keyup', (e) => keys.delete(e.code));

  canvas.addEventListener('click', () => {
    if (!isTouchDevice && document.pointerLockElement !== canvas) {
      canvas.requestPointerLock?.();
    }
  });

  window.addEventListener('mousemove', (e) => {
    if (document.pointerLockElement === canvas) {
      engine.add_look(e.movementX * 0.0022, e.movementY * 0.0022);
    }
  });

  window.addEventListener('wheel', (e) => {
    engine.adjust_speed_mult(e.deltaY < 0 ? 1.25 : 0.8);
  }, { passive: true });

  // ---- Mobile Dual-Thumb Touch UI ----
  const btnVoyage = document.getElementById('btn-voyage')!;
  const btnStation = document.getElementById('btn-station')!;
  const btnMoonCity = document.getElementById('btn-mooncity')!;
  const btnCity = document.getElementById('btn-city')!;
  const btnCruise = document.getElementById('btn-cruise')!;
  const btnBuggy = document.getElementById('btn-buggy')!;
  const btnTransform = document.getElementById('btn-transform')!;
  const btnCam = document.getElementById('btn-cam')!;
  const btnClouds = document.getElementById('btn-clouds')!;
  const btnLevel = document.getElementById('btn-level')!;
  const btnTime = document.getElementById('btn-time')!;
  const btnQuality = document.getElementById('btn-quality')!;
  const btnMap = document.getElementById('btn-map')!;
  const btnDetails = document.getElementById('btn-details')!;
  const actUpEl = document.getElementById('act-up')!;
  const actDownEl = document.getElementById('act-down')!;
  const actBoostEl = document.getElementById('act-boost')!;

  const syncButtons = () => {
    const mode = engine.mode_id();
    const isCruise = mode === 1;
    const isBuggy = mode === 2;
    btnCruise.classList.toggle('active', isCruise);
    btnBuggy.classList.toggle('active', isBuggy);
    btnTransform.classList.toggle('active', isCruise || isBuggy);
    btnTransform.textContent = isBuggy ? '✈ 変形' : isCruise ? '🚗 変形' : '変形';
    btnVoyage.classList.toggle('active', mode === 3);
    btnCam.classList.toggle('active', engine.third_person());
    btnCam.textContent = engine.third_person() ? '3人称' : '1人称';
    btnClouds.classList.toggle('active', engine.clouds_enabled());
    btnLevel.classList.toggle('active', engine.auto_level_active());
    btnMap.classList.toggle('active', navMap.isVisible());
    btnDetails.classList.toggle('active', showDetails);
    reticleEl.classList.toggle('show', isCruise && !engine.third_person());
    helpBarEl.textContent = isBuggy ? BUGGY_HELP_TEXT : isCruise ? CRUISE_HELP_TEXT : FLIGHT_HELP_TEXT;
    actUpEl.textContent = isBuggy ? '🔥 ドリフト' : isCruise ? '⬆ 推力+' : '↑ 上昇';
    actDownEl.textContent = isBuggy ? '🛑 ブレーキ' : isCruise ? '⬇ 推力-' : '↓ 下降';
    actBoostEl.textContent = isBuggy ? '⚡ ターボ' : isCruise ? '🔥 AB' : '⚡ 加速';
  };
  syncButtons();

  btnVoyage.addEventListener('click', () => { engine.toggle_voyage(); syncButtons(); });
  btnStation.addEventListener('click', () => { engine.goto_next_structure(false); syncButtons(); });
  btnMoonCity.addEventListener('click', () => { engine.goto_next_structure(true); syncButtons(); });
  btnCity.addEventListener('click', () => { engine.goto_next_city(); syncButtons(); });
  btnCruise.addEventListener('click', () => { engine.toggle_cruise(); syncButtons(); });
  btnBuggy.addEventListener('click', () => { engine.toggle_buggy(); syncButtons(); });
  btnTransform.addEventListener('click', () => { engine.transform_craft(); syncButtons(); });
  btnCam.addEventListener('click', () => { engine.toggle_third_person(); syncButtons(); });
  btnClouds.addEventListener('click', () => { engine.toggle_clouds(); syncButtons(); });
  btnLevel.addEventListener('click', () => { engine.toggle_auto_level(); syncButtons(); });
  btnTime.addEventListener('click', () => { engine.cycle_sun_time(); });
  btnQuality.addEventListener('click', () => {
    quality = engine.cycle_quality();
    applyCanvasSize(engine);
  });
  btnMap.addEventListener('click', () => { navMap.toggle(); syncButtons(); });
  btnDetails.addEventListener('click', () => { showDetails = !showDetails; syncButtons(); });

  // Left Analog Stick
  const stickZone = document.getElementById('stick-zone')!;
  const stickKnob = document.getElementById('stick-knob')!;
  let stickId: number | null = null;
  let stickCx = 0;
  let stickCy = 0;
  const maxR = 42;

  stickZone.addEventListener('pointerdown', (e) => {
    e.stopPropagation();
    stickZone.setPointerCapture(e.pointerId);
    stickId = e.pointerId;
    const rect = stickZone.getBoundingClientRect();
    stickCx = rect.left + rect.width * 0.5;
    stickCy = rect.top + rect.height * 0.5;
    updateStick(e.clientX, e.clientY);
  });
  stickZone.addEventListener('pointermove', (e) => {
    if (e.pointerId === stickId) updateStick(e.clientX, e.clientY);
  });
  const endStick = (e: PointerEvent) => {
    if (e.pointerId === stickId) {
      stickId = null;
      stickX = 0;
      stickY = 0;
      stickKnob.style.transform = 'translate(0px, 0px)';
    }
  };
  stickZone.addEventListener('pointerup', endStick);
  stickZone.addEventListener('pointercancel', endStick);

  function updateStick(x: number, y: number) {
    let dx = x - stickCx;
    let dy = y - stickCy;
    const len = Math.hypot(dx, dy);
    if (len > maxR) {
      dx = (dx / len) * maxR;
      dy = (dy / len) * maxR;
    }
    stickKnob.style.transform = `translate(${dx}px, ${dy}px)`;
    stickX = dx / maxR;
    stickY = -dy / maxR; // up = +forward
  }

  // Open-canvas touch drag look
  let lookId: number | null = null;
  let lastLookX = 0;
  let lastLookY = 0;
  canvas.addEventListener('pointerdown', (e) => {
    if (!isTouchDevice || lookId !== null) return;
    lookId = e.pointerId;
    lastLookX = e.clientX;
    lastLookY = e.clientY;
  });
  canvas.addEventListener('pointermove', (e) => {
    if (e.pointerId !== lookId) return;
    const dx = e.clientX - lastLookX;
    const dy = e.clientY - lastLookY;
    lastLookX = e.clientX;
    lastLookY = e.clientY;
    engine.add_look(dx * 0.0055, dy * 0.0055);
  });
  const endLook = (e: PointerEvent) => { if (e.pointerId === lookId) lookId = null; };
  canvas.addEventListener('pointerup', endLook);
  canvas.addEventListener('pointercancel', endLook);

  // Right Action Buttons
  const bindHold = (id: string, setter: (v: boolean) => void) => {
    const el = document.getElementById(id)!;
    el.addEventListener('pointerdown', (e) => { e.stopPropagation(); el.classList.add('pressed'); setter(true); });
    const off = () => { el.classList.remove('pressed'); setter(false); };
    el.addEventListener('pointerup', off);
    el.addEventListener('pointercancel', off);
    el.addEventListener('pointerleave', off);
  };
  bindHold('act-up', (v) => { touchUp = v; });
  bindHold('act-down', (v) => { touchDown = v; });
  bindHold('act-boost', (v) => { touchBoost = v; });
  document.getElementById('act-speed')!.addEventListener('click', () => engine.adjust_speed_mult(2.0));

  // Floating label over the closest station / lunar city
  const markerEl = document.getElementById('marker') as HTMLDivElement;
  let markerName = '';
  let markerTick = 0;
  function updateMarker() {
    if (markerTick++ % 30 === 0) markerName = engine.nearest_structure_label();
    const [x, y, d, visible] = engine.nearest_structure_marker(canvas.width / canvas.height);
    const show = visible > 0 && d > 2800 && d < 4e7;
    markerEl.style.display = show ? 'block' : 'none';
    if (!show) return;
    markerEl.style.transform = `translate(${x * window.innerWidth}px, ${y * window.innerHeight}px)`;
    const km = d / 1000;
    markerEl.textContent = `◇ ${markerName}  ${km < 10 ? km.toFixed(1) : Math.round(km).toLocaleString()} km`;
  }

  // ---- Main rAF Loop (+ Local-Only Frame Profiler) ----
  let lastTs = performance.now();
  let hudTick = 0;

  interface ProfSample {
    t: number;
    dt: number;
    jsMs: number;
    navMs: number;
    sim: number;
    atmo: number;
    eLod: number;
    sLod: number;
    mLod: number;
    scat: number;
    draw: number;
    eB: number;
    sB: number;
    mB: number;
    scB: number;
    eT: number;
    dc: number;
    alt: number;
    mode: number;
  }
  const profBuf: ProfSample[] = [];
  let lastFlushMs = performance.now();
  const sessionId = Math.random().toString(36).slice(2, 8);

  function flushProfile(now: number) {
    if (!enableLocalProfiler || profBuf.length === 0) return;
    const dts = profBuf.map((x) => x.dt).sort((a, b) => a - b);
    const p50 = dts[Math.floor(dts.length * 0.5)] ?? 0;
    const p95 = dts[Math.floor(dts.length * 0.95)] ?? 0;
    const maxDt = dts[dts.length - 1] ?? 0;
    // Pick top 6 worst-frame spikes in this window so server sees exact culprit breakdown!
    const spikes = [...profBuf]
      .sort((a, b) => b.jsMs - a.jsMs)
      .slice(0, 6)
      .map((x) => ({
        dt: +x.dt.toFixed(1),
        js: +x.jsMs.toFixed(1),
        nav: +x.navMs.toFixed(1),
        eLod: +x.eLod.toFixed(1),
        sLod: +x.sLod.toFixed(1),
        scat: +x.scat.toFixed(1),
        draw: +x.draw.toFixed(1),
        eB: x.eB,
        sB: x.sB,
        scB: x.scB,
        eT: x.eT,
        dc: x.dc,
        alt: Math.round(x.alt),
        mode: x.mode,
      }));
    const payload = JSON.stringify({
      sid: sessionId,
      ua: navigator.userAgent.slice(0, 80),
      touch: isTouchDevice,
      w: canvas.width,
      h: canvas.height,
      q: quality,
      n: profBuf.length,
      p50Dt: +p50.toFixed(1),
      p95Dt: +p95.toFixed(1),
      maxDt: +maxDt.toFixed(1),
      spikes,
    });
    profBuf.length = 0;
    lastFlushMs = now;
    try {
      navigator.sendBeacon('/api/profile', new Blob([payload], { type: 'application/json' }));
    } catch {
      // ignore if endpoint unavailable
    }
  }

  // Lower the resolution while frames run long, but only keep a step that really helped: when the CPU or a
  // display cap is the limit, fewer pixels would just blur the picture.
  let winStart = performance.now();
  const winDts: number[] = [];
  let trial: { before: number } | null = null;
  let holdUntil = winStart + 4000;
  let calmWindows = 0;
  let upgradeWait = 6;
  function tuneResolution(now: number, dtMs: number) {
    if (dtMs > 250) { winDts.length = 0; winStart = now; return; } // tab was hidden
    winDts.push(dtMs);
    if (now - winStart < 1500 || winDts.length < 12) return;
    const med = winDts.sort((a, b) => a - b)[winDts.length >> 1];
    winDts.length = 0;
    winStart = now;
    if (quality >= 2 || now < holdUntil) return;
    if (trial) {
      if (med > trial.before * 0.93) {
        scaleStep--;
        applyCanvasSize(engine);
        holdUntil = now + 45_000;
      }
      trial = null;
      calmWindows = 0;
      return;
    }
    if (med > 21 && scaleStep < SCALES.length - 1) {
      // Dropping straight after a raise means the raise was too optimistic: wait longer next time
      if (calmWindows === 0) upgradeWait = Math.min(upgradeWait * 2, 80);
      trial = { before: med };
      scaleStep++;
      applyCanvasSize(engine);
    } else if (med < 17.6 && scaleStep > 0 && ++calmWindows >= upgradeWait) {
      calmWindows = 0;
      scaleStep--;
      applyCanvasSize(engine);
    }
  }

  function frame(now: number) {
    const dtMs = now - lastTs;
    tuneResolution(now, dtMs);
    const dt = Math.min(dtMs * 0.001, 0.05);
    lastTs = now;
    const tFrame0 = performance.now();

    const mode = engine.mode_id();
    const isBuggy = mode === 2;
    let kf = (keys.has('KeyW') || keys.has('ArrowUp') ? 1 : 0) - (keys.has('KeyS') || keys.has('ArrowDown') ? 1 : 0);
    if (isBuggy && touchDown) kf = -1;
    const ks = (keys.has('KeyD') || keys.has('ArrowRight') ? 1 : 0) - (keys.has('KeyA') || keys.has('ArrowLeft') ? 1 : 0);
    const kv = (keys.has('KeyE') || (!isBuggy && keys.has('Space')) ? 1 : 0) - (keys.has('KeyQ') ? 1 : 0)
             + (!isBuggy && touchUp ? 1 : 0) - (!isBuggy && touchDown ? 1 : 0);
    const kr = (keys.has('KeyZ') ? -1 : 0) + (keys.has('KeyX') ? 1 : 0);
    const boost = keys.has('ShiftLeft') || keys.has('ShiftRight') || touchBoost;
    const handbrake = keys.has('Space') || (isBuggy && touchUp);

    engine.set_move_input(
      Math.max(-1, Math.min(1, kf + stickY)),
      Math.max(-1, Math.min(1, ks + stickX)),
      Math.max(-1, Math.min(1, kv)),
      kr,
      boost,
      handbrake,
    );

    try {
      engine.step_and_render(dt);
    } catch (err) {
      showError(err);
      return;
    }

    postJobs();
    updateMarker();

    let navMs = 0;
    hudTick++;
    if (hudTick % 6 === 0) {
      hudEl.textContent = showDetails ? engine.hud_details() : engine.hud_summary();
      const tNav0 = performance.now();
      navMap.update(engine, now);
      navMs = performance.now() - tNav0;
      syncButtons();
    }

    if (enableLocalProfiler) {
      const jsMs = performance.now() - tFrame0;
      const pf = engine.profile_frame();
      profBuf.push({
        t: now,
        dt: dtMs,
        jsMs,
        navMs,
        sim: pf[0],
        atmo: pf[1],
        eLod: pf[2],
        sLod: pf[3],
        mLod: pf[4],
        scat: pf[5],
        draw: pf[6],
        eB: pf[7],
        sB: pf[8],
        mB: pf[9],
        scB: pf[10],
        eT: pf[11],
        dc: pf[13],
        alt: pf[14],
        mode: pf[15],
      });
      if (now - lastFlushMs >= 1800) {
        flushProfile(now);
      }
    }

    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}

boot().catch(showError);
