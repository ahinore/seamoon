import init, { SeamoonEngine, plain_towns } from './pkg/seamoon_web.js';
import { NavMapOverlay } from './navMap';
import { Sound } from './sound';
import { MODE, Ui } from './ui';
import { compileAhead, fetchWasm, Loading } from './start';
import wasmUrl from './pkg/seamoon_web_bg.wasm?url';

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

// A PC whose screen can be touched, too, is no phone: it gets the picture of a PC, with buttons for fingers
const isPhone = isTouchDevice && (params.get('touch') === '1' || !window.matchMedia('(pointer: fine)').matches);

if (isTouchDevice) {
  document.body.classList.add('is-touch');
}

const canvas = document.getElementById('gl-canvas') as HTMLCanvasElement;
const hudEl = document.getElementById('hud') as HTMLDivElement;
const reticleEl = document.getElementById('reticle') as SVGElement;
const errBanner = document.getElementById('err-banner') as HTMLDivElement;
const loading = new Loading();
function showError(err: unknown) {
  loading.end();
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
  loading.at('data');
  await init({ module_or_path: fetchWasm(wasmUrl, 4_800_000, (part) => loading.at('data', part)) });

  const forceForwardZ = params.get('revz') === '0';
  // `quality=low`, `standard` or `high`, or their numbers
  const wished = (params.get('quality') ?? '').toLowerCase();
  const level = Math.max(['low', 'standard', 'high'].indexOf(wished), ['0', '1', '2'].indexOf(wished));
  // A PC gets the best picture unless the address says otherwise: WebGPU and high quality. Phones start light
  const wantsGpu = params.get('gpu') === '1' || (!isPhone && params.get('gpu') !== '0');
  let quality = level >= 0 ? level : isPhone ? 0 : wantsGpu ? 2 : 1;
  // Automatic resolution: fraction of the quality preset's pixel size per axis
  const SCALES = [1, 0.86, 0.74, 0.62];
  let scaleStep = isPhone ? 1 : 0;
  // Phones leave out more at the fast setting (1), and still more where that is not enough (2)
  let ease = isPhone ? 1 : 0;
  // Least time between two pictures: 30 a second, evenly, look smoother than 40 that come as they please.
  // `fps=30` starts that way, `fps=60` never does
  const EVEN_MS = 30;
  let beat = params.get('fps') === '30' ? EVEN_MS : 0;
  const applyCanvasSize = (eng?: SeamoonEngine) => {
    const { dprCap, maxPixels } = getPixelBudget(isPhone, quality);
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

  await loading.before('plan');
  if (params.get('town') === 'old') plain_towns();
  const rehearse = () => {
    const e = new SeamoonEngine(canvas, isPhone, forceForwardZ);
    if (level >= 0 || !isPhone) e.set_quality(quality);
    for (let i = 0; i < 8; i++) e.step_and_render(1 / 60);
    e.free();
  };
  // The last few take longest: time moves the bar a little too
  const compiling = performance.now();
  const compiled = (done: number, all: number) => loading.at('shaders', (0.75 * done) / Math.max(all, 1) + 0.25 * (1 - Math.exp((compiling - performance.now()) / 5000)), `${done} / ${all}`);
  // The same renderer on WebGPU, where there is one
  let why: string | null = 'not asked for';
  if (wantsGpu) {
    why = await (await import('./gpu/gl')).useGpu(canvas, rehearse, compiled);
    if (why) {
      console.warn('WebGPU cannot be used here:', why);
      // Probably no strong graphics card either
      if (level < 0 && !isPhone) {
        quality = 1;
        applyCanvasSize();
      }
    }
  }
  if (why && params.get('ahead') !== '0') await compileAhead(canvas, rehearse, compiled);
  await loading.before('engine');
  const engine = new SeamoonEngine(canvas, isPhone, forceForwardZ);
  if (level >= 0 || !isPhone) engine.set_quality(quality);
  engine.set_ease(ease);
  if (params.get('sea') === 'old') engine.simple_sea();
  if (params.get('river') === 'old') engine.simple_rivers();
  if (params.get('stars') === 'old') engine.simple_stars();
  if (params.get('tree') === 'old') engine.simple_trees();
  if (params.get('tree') === 'old' || params.get('tree') === 'mesh') engine.without_splats();
  if (params.get('people') === 'old') engine.simple_people();
  if (params.get('animals') === 'old') engine.simple_beasts();
  if (params.get('plants') === 'old') engine.simple_plants();
  if (params.get('grass') === 'near') engine.near_grass();
  if (params.get('cloud') === 'sum') engine.plain_clouds();
  if (params.get('cloud') === 'old' || params.get('workers') === '0') engine.simple_clouds();
  // The first `ground` workers take terrain tiles, the next one the much slower town plans and city cells, and where there
  // are cores to spare others help with cells. If any fails, build in place as before.
  const workers: Worker[] = [];
  const busy = [0, 0, 0, 0, 0];
  // A town plan takes as long as many cells: those are better off with somebody else
  const weight = (kind: number) => (kind === 4 ? 8 : 1);
  const cores = isPhone ? 0 : navigator.hardwareConcurrency;
  const ground = cores >= 10 ? 2 : 1;
  // The air that clouds are made of is kept moving by a worker of its own
  let sky: Worker | undefined;
  const stopWorkers = (why: unknown) => {
    console.warn('Background world building disabled:', why);
    for (const w of workers.splice(0)) w.terminate();
    sky?.terminate();
    sky = undefined;
    engine.simple_clouds();
    engine.set_async_builds(false, 1);
  };
  if (params.get('workers') !== '0') {
    try {
      let up = 0;
      const count = cores >= 10 ? 5 : cores >= 6 ? 3 : 2;
      for (let i = 0; i < count; i++) {
        const w = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
        workers.push(w);
        w.onerror = (e) => stopWorkers(e.message);
        w.onmessage = (e: MessageEvent<{ job: Uint32Array; bytes: Uint8Array; error?: string } | null>) => {
          if (!workers.includes(w)) return;
          if (!e.data) {
            if (++up === count) engine.set_async_builds(true, count - ground);
          } else if (e.data.error) {
            stopWorkers(e.data.error);
          } else {
            busy[workers.indexOf(w)] -= weight(e.data.job[0]);
            engine.deliver_job(e.data.job, e.data.bytes);
          }
        };
        if (params.get('town') === 'old') w.postMessage('plain');
        w.postMessage(null);
      }
      if (params.get('cloud') !== 'old') {
        sky = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
        sky.onerror = () => engine.simple_clouds();
        sky.onmessage = (e: MessageEvent<{ job: Uint32Array; bytes: Uint8Array; error?: string }>) => {
          if (e.data.error) engine.simple_clouds();
          else engine.deliver_job(e.data.job, e.data.bytes);
        };
      }
    } catch (err) {
      stopWorkers(err);
    }
  }
  // Numbers per job, as in `jobs.rs`
  const WORDS = 20;
  function postJobs() {
    const jobs = engine.take_jobs();
    for (let i = 0; i < jobs.length && workers.length; i += WORDS) {
      if (jobs[i] === 5) {
        sky?.postMessage({ job: jobs.slice(i, i + WORDS), mobile: isPhone });
        continue;
      }
      // Town plans always go to the same one
      // Towns are surveyed there too, as it needs to know them itself; single buildings go to whoever has time
      let n = jobs[i] < 3 || jobs[i] === 9 ? 0 : ground;
      const end = jobs[i] < 3 ? ground : jobs[i] === 3 || jobs[i] === 9 ? workers.length : n + 1;
      for (let k = n + 1; k < end; k++) if (busy[k] < busy[n]) n = k;
      busy[n] += weight(jobs[i]);
      workers[n].postMessage({ job: jobs.slice(i, i + WORDS), mobile: isPhone });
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
  if (params.has('dbg')) (window as unknown as { sm: unknown }).sm = engine;
  if (params.has('wx')) engine.set_weather(nth('wx'));
  const start: Record<string, number> = { cruise: MODE.plane, buggy: MODE.buggy, walk: MODE.walk, ship: MODE.ship, sub: MODE.sub, space: MODE.space };
  const wish = params.get('mode') ?? '';
  if (start[wish] !== undefined) engine.go(start[wish]);
  else if (wish === 'voyage') engine.toggle_voyage();

  window.addEventListener('resize', () => applyCanvasSize(engine));

  // ---- Input State ----
  const keys = new Set<string>();
  let showDetails = params.get('details') === '1';
  let stickX = 0;
  let stickY = 0;
  let touchUp = false;
  let touchDown = false;
  let touchBoost = false;
  let touchHalt = false;
  let touchRoll = 0;

  const sound = new Sound(engine, isTouchDevice);
  if (params.has('dbg')) (window as unknown as { sound: unknown }).sound = sound;
  const ui = new Ui({
    engine, navMap, sound, touch: isTouchDevice,
    quality: () => quality,
    setQuality: (q) => { quality = q; engine.set_quality(q); applyCanvasSize(engine); },
    details: () => showDetails,
    setDetails: (on) => { showDetails = on; },
  });

  // Desktop keyboard & pointer lock
  const typing = (e: Event) => e.target instanceof HTMLInputElement;
  const inPanel = (e: Event) => e.target instanceof Element && e.target.closest('.panel') !== null;
  window.addEventListener('keydown', (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (typing(e) && e.code !== 'Escape') return;
    // Inside a panel Tab, Enter, Space and the arrows belong to its buttons
    if (inPanel(e) && ['Tab', 'Enter', 'Space', 'ArrowUp', 'ArrowDown'].includes(e.code)) return;
    if (e.code === 'Space' || e.code === 'Tab' || e.code.startsWith('Arrow')) e.preventDefault();
    if (e.repeat || ui.key(e.code)) return;
    keys.add(e.code);
    if (e.code === 'BracketLeft') engine.set_sun_elev(6.0);
    else if (e.code === 'BracketRight') engine.set_sun_elev(38.0);
  });
  window.addEventListener('blur', () => keys.clear());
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

  // Seen from behind a craft or a walker, the wheel moves the camera; flying freely, it sets the speed
  const chasing = () => engine.third_person() && engine.mode_id() !== MODE.fly;
  window.addEventListener('wheel', (e) => {
    if (inPanel(e) || e.deltaY === 0) return;
    if (chasing()) ui.zoomBy(Math.exp(Math.max(-1, Math.min(1, e.deltaY / 100)) * 0.13));
    else engine.adjust_speed_mult(e.deltaY < 0 ? 1.25 : 0.8);
  }, { passive: true });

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
  // A second finger: pinch to set the distance of the camera
  let pinch: { id: number; x: number; y: number } | null = null;
  const spread = () => (pinch ? Math.hypot(pinch.x - lastLookX, pinch.y - lastLookY) : 0);
  canvas.addEventListener('pointerdown', (e) => {
    if (!isTouchDevice) return;
    if (lookId !== null) {
      if (!pinch) pinch = { id: e.pointerId, x: e.clientX, y: e.clientY };
      return;
    }
    lookId = e.pointerId;
    lastLookX = e.clientX;
    lastLookY = e.clientY;
  });
  canvas.addEventListener('pointermove', (e) => {
    if (pinch && (e.pointerId === pinch.id || e.pointerId === lookId)) {
      const before = spread();
      if (e.pointerId === pinch.id) { pinch.x = e.clientX; pinch.y = e.clientY; }
      else { lastLookX = e.clientX; lastLookY = e.clientY; }
      if (chasing()) ui.zoomBy(Math.max(before, 20) / Math.max(spread(), 20));
      return;
    }
    if (e.pointerId !== lookId) return;
    const dx = e.clientX - lastLookX;
    const dy = e.clientY - lastLookY;
    lastLookX = e.clientX;
    lastLookY = e.clientY;
    engine.add_look(dx * 0.0055, dy * 0.0055);
  });
  const endLook = (e: PointerEvent) => {
    if (e.pointerId === pinch?.id) pinch = null;
    else if (e.pointerId === lookId) {
      // The finger that stays goes on looking around
      lookId = pinch?.id ?? null;
      if (pinch) { lastLookX = pinch.x; lastLookY = pinch.y; }
      pinch = null;
    }
  };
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
  bindHold('act-roll-l', (v) => { touchRoll = v ? -1 : 0; });
  bindHold('act-roll-r', (v) => { touchRoll = v ? 1 : 0; });
  document.getElementById('act-speed')!.addEventListener('click', () => { if (engine.mode_id() === MODE.fly) engine.adjust_speed_mult(2.0); });
  bindHold('act-speed', (v) => { touchHalt = v; });

  // Floating label over the closest station / lunar city
  const markerEl = document.getElementById('marker') as HTMLDivElement;
  let markerName = '';
  let markerTick = 0;
  const ruinEl = document.getElementById('ruin-marker')!;
  function updateMarker() {
    if (!ui.markers) {
      markerEl.style.display = ruinEl.style.display = 'none';
      return;
    }
    if (markerTick++ % 30 === 0) markerName = engine.nearest_structure_label();
    const [rx, ry, rd, seen] = engine.ruin_marker(canvas.width / canvas.height);
    ruinEl.style.display = seen > 0 ? 'block' : 'none';
    if (seen > 0) {
      ruinEl.style.transform = `translate(${rx * window.innerWidth}px, ${ry * window.innerHeight}px)`;
      ruinEl.textContent = `？ 未知の遺跡  ${rd < 1000 ? `${Math.round(rd / 10) * 10} m` : `${(rd / 1000).toFixed(1)} km`}`;
    }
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
    /** What the parts above leave out: results taken in, ruins, and what the page itself does. */
    more: Record<string, number>;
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
    // The slowest frames, with what they spent their time on
    const spikes = [...profBuf]
      .sort((a, b) => b.jsMs - a.jsMs)
      .slice(0, 3)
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
        sim: Math.round(x.sim),
        ...x.more,
      }));
    const payload = JSON.stringify({
      sid: sessionId,
      ua: navigator.userAgent.slice(0, 80),
      touch: isTouchDevice,
      w: canvas.width,
      h: canvas.height,
      q: quality,
      ease,
      beat,
      step: scaleStep,
      dpr: window.devicePixelRatio,
      think: +thinking.toFixed(1),
      draw: +(profBuf.map((x) => x.draw).sort((a, b) => a - b)[profBuf.length >> 1] ?? 0).toFixed(1),
      simMed: +(profBuf.map((x) => x.sim).sort((a, b) => a - b)[profBuf.length >> 1] ?? 0).toFixed(1),
      scatMed: +(profBuf.map((x) => x.scat).sort((a, b) => a - b)[profBuf.length >> 1] ?? 0).toFixed(1),
      jsMed: +(profBuf.map((x) => x.jsMs).sort((a, b) => a - b)[profBuf.length >> 1] ?? 0).toFixed(1),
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
  let slowWindows = 0;
  let upgradeWait = 6;
  // What a frame costs before anything is handed to the graphics chip (ms), smoothed
  let thinking = 0;
  function tuneResolution(now: number, dtMs: number) {
    if (dtMs > 250) { winDts.length = 0; winStart = now; return; } // tab was hidden
    winDts.push(dtMs);
    if (now - winStart < 1500 || winDts.length < 12) return;
    const med = winDts.sort((a, b) => a - b)[winDts.length >> 1];
    winDts.length = 0;
    winStart = now;
    if (!loading.over) holdUntil = now + 3000;
    if (quality >= 2 || now < holdUntil) return;
    const slow = beat ? 38 : 21, fine = beat ? 35 : 17.6;
    // Twice in a row, or it was just something being built
    slowWindows = med > slow ? slowWindows + 1 : 0;
    if (isPhone && !trial && slowWindows >= 2) {
      if (ease < 2 && quality === 0) {
        if (calmWindows === 0) upgradeWait = Math.min(upgradeWait * 2, isPhone ? 20 : 80);
        engine.set_ease(++ease);
      } else if (!beat && params.get('fps') !== '60') beat = EVEN_MS;
      else slowWindows = 9;
      if (slowWindows < 9) {
        slowWindows = calmWindows = 0;
        holdUntil = now + 2500;
        return;
      }
    }
    if (isPhone && med > slow && slowWindows < 9) return;
    if (trial) {
      // Around it other things change too: only what is clearly better was the pixels' doing
      if (med > trial.before * (isPhone ? 0.85 : 0.93)) {
        scaleStep--;
        applyCanvasSize(engine);
        holdUntil = now + 45_000;
      }
      trial = null;
      calmWindows = 0;
      return;
    }
    // Where the processor is the limit, a coarser picture is no faster
    if (isPhone && thinking > slow * 0.6) return;
    if (med > slow && scaleStep < SCALES.length - 1) {
      // Dropping straight after a raise means the raise was too optimistic: wait longer next time
      if (calmWindows === 0) upgradeWait = Math.min(upgradeWait * 2, isPhone ? 20 : 80);
      trial = { before: med };
      scaleStep++;
      applyCanvasSize(engine);
    } else if (med < fine && (scaleStep > 0 || ease > 1) && ++calmWindows >= upgradeWait) {
      calmWindows = 0;
      if (scaleStep > 0) {
        scaleStep--;
        applyCanvasSize(engine);
      } else engine.set_ease(--ease);
    }
  }

  // The bar goes once the land around the eye is there: nothing is being built any more, or it takes too long
  const began = performance.now();
  let calm = 0, most = 1, asked = false;
  function watchWorld(now: number) {
    const open = busy.reduce((a, b) => a + b, 0);
    most = Math.max(most, open);
    asked ||= open > 0;
    // The workers need a moment before they can be asked for anything
    calm = open === 0 && (asked || !workers.length) ? calm + 1 : 0;
    loading.at('world', Math.max(asked ? 1 - open / most : 0, (now - began) / 8000) * 0.98);
    if (calm > 12 || now - began > 8000) loading.end();
  }

  function frame(now: number) {
    if (!loading.over) watchWorld(now);
    const dtMs = now - lastTs;
    if (dtMs < beat) {
      requestAnimationFrame(frame);
      return;
    }
    tuneResolution(now, dtMs);
    const dt = Math.min(dtMs * 0.001, 0.05);
    lastTs = now;
    const tFrame0 = performance.now();

    const mode = engine.mode_id();
    const isBuggy = mode === MODE.buggy;
    // Where Space and the upper button do something else than rise
    const flat = isBuggy || mode === MODE.walk || mode === MODE.ship;
    const rises = mode === MODE.fly || mode === MODE.plane;
    let kf = (keys.has('KeyW') || keys.has('ArrowUp') ? 1 : 0) - (keys.has('KeyS') || keys.has('ArrowDown') ? 1 : 0);
    if (isBuggy && touchDown) kf = -1;
    const ks = (keys.has('KeyD') || keys.has('ArrowRight') ? 1 : 0) - (keys.has('KeyA') || keys.has('ArrowLeft') ? 1 : 0);
    const kv = (keys.has('KeyE') || (rises && keys.has('Space')) ? 1 : 0) - (keys.has('KeyQ') ? 1 : 0)
             + (!flat && touchUp ? 1 : 0) - (!flat && touchDown ? 1 : 0);
    const kr = (keys.has('KeyZ') ? -1 : 0) + (keys.has('KeyX') ? 1 : 0) + touchRoll;
    const boost = keys.has('ShiftLeft') || keys.has('ShiftRight') || touchBoost;
    const handbrake = keys.has('Space') || (touchHalt && mode !== MODE.fly) || (flat && touchUp);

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

    const tDone = performance.now();
    postJobs();
    updateMarker();
    const tUi = performance.now();
    ui.update(now);
    const tSound = performance.now();
    sound.update(now);
    const tEnd = performance.now();

    const tMap = performance.now();
    navMap.paint(engine);
    let navMs = performance.now() - tMap;
    hudTick++;
    if (hudTick % 6 === 0) {
      hudEl.textContent = showDetails ? engine.hud_details() : engine.hud_summary();
      const tNav0 = performance.now();
      navMap.update(engine, now);
      navMs += performance.now() - tNav0;
      ui.sync();
      reticleEl.classList.toggle('show', mode === MODE.plane && !engine.third_person());
    }

    if (isPhone) {
      const pf = engine.profile_frame();
      thinking += (Math.min(performance.now() - tFrame0 - pf[6], 100) - thinking) * 0.05;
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
        more: {
          step: Math.round(tDone - tFrame0),
          acc: Math.round(pf[16]),
          rest: Math.round(pf[17]),
          post: Math.round(tUi - tDone),
          ui: Math.round(tSound - tUi),
          snd: Math.round(tEnd - tSound),
          lat: +pf[18].toFixed(3),
          lon: +pf[19].toFixed(3),
        },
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
