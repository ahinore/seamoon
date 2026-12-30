import type { SeamoonEngine } from './pkg/seamoon_web.js';
import { MODE } from './ui';

/** Numbers per settlement in `radar_towns` and per map in `town_charts`. */
const TOWN = 7;
const CHART = 8;
/** Edge length of a town picture. */
const PICTURE = 512;
const TIER_CITY = 2;

const people = (n: number) => (n >= 10_000 ? `${(n / 10_000).toFixed(1)}万人` : `${Math.round(n).toLocaleString()}人`);
const clock = (h: number) => {
  const m = Math.floor(h * 60) % 1440;
  return `${String(Math.floor(m / 60)).padStart(2, '0')}:${String(m % 60).padStart(2, '0')}`;
};

/**
 * Ultra-thin 2D Surface Topographic / Earth-Moon Space Map rendered from Rust WASM samples.
 */
export class NavMapOverlay {
  private canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private offscreen: HTMLCanvasElement;
  private offCtx: CanvasRenderingContext2D;
  private imgData: ImageData;
  /** 0 = hidden, 1 = corner map, 2 = large map with names. */
  private size = 1;
  private w = 154;
  private h = 178;
  private readonly touch: boolean;
  private readonly names = new Map<number, string>();
  private readonly plans = new Map<number, HTMLCanvasElement>();
  private nearestKm = Infinity;
  private lastSampleLat = 999;
  private lastSampleLon = 999;
  private lastSampleRadiusM = 12000;
  private curRadiusM = 12000;
  private lastSampleMs = 0;
  private grid = 44;
  private wasMoon = false;
  /** The map being painted, a few rows per frame, and where. */
  private painting: { lat: number; lon: number; radius: number } | null = null;

  constructor(canvas: HTMLCanvasElement, isMobile = false) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d')!;
    this.touch = isMobile;
    this.offscreen = document.createElement('canvas');
    this.offCtx = this.offscreen.getContext('2d')!;
    this.imgData = this.offCtx.createImageData(1, 1);
    this.setSize(1);
  }

  mapSize(): number {
    return this.size;
  }

  setSize(size: number) {
    this.size = size;
    this.canvas.style.display = size ? 'block' : 'none';
    if (!size) return;
    const large = Math.min(460, window.innerWidth - 20, window.innerHeight - 130);
    [this.w, this.h] = size === 2 ? [large, large + 24] : [154, 178];
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    this.canvas.width = Math.round(this.w * dpr);
    this.canvas.height = Math.round(this.h * dpr);
    const css = this.touch && size === 1 ? 0.8 : 1;
    this.canvas.style.width = `${this.w * css}px`;
    this.canvas.style.height = `${this.h * css}px`;
    this.ctx.setTransform(this.canvas.width / this.w, 0, 0, this.canvas.height / this.h, 0, 0);
    this.grid = (this.touch ? 32 : 44) * size;
    this.offscreen.width = this.grid;
    this.offscreen.height = this.grid;
    this.imgData = this.offCtx.createImageData(this.grid, this.grid);
    this.lastSampleMs = 0;
    this.painting = null;
  }

  /** Called every frame. */
  paint(engine: SeamoonEngine) {
    const p = this.painting;
    if (!p) return;
    const bytes = engine.sample_surface_map(p.radius, this.grid);
    if (!bytes.length) return;
    this.painting = null;
    this.imgData.data.set(bytes);
    this.offCtx.putImageData(this.imgData, 0, 0);
    this.lastSampleLat = p.lat;
    this.lastSampleLon = p.lon;
    this.lastSampleRadiusM = p.radius;
  }

  /** Altitude-adaptive radius: the streets around the player in a town, ~10 km in the country, ~1,800 km at 150+ km. */
  private computeTargetRadiusM(altM: number): number {
    const a = Math.max(0, altM);
    const r = 10_000 + Math.pow(a, 0.88) * 52;
    const wide = Math.max(10_000, Math.min(1_800_000, r));
    return this.nearestKm < 3 + a * 0.002 ? Math.min(wide, 1_500 + a * 6) : wide;
  }

  /** Corner map -> large map -> off. */
  toggle() {
    this.setSize((this.size + 1) % 3);
  }

  /** The painted plan of a town, fetched once. */
  private plan(engine: SeamoonEngine, id: number): HTMLCanvasElement | undefined {
    let c = this.plans.get(id);
    if (!c) {
      const px = engine.town_picture(id);
      if (!px.length) return undefined;
      // Alpha says how brightly a spot is lit at night; on the map anything built is opaque
      for (let i = 3; i < px.length; i += 4) px[i] = px[i] >= 64 ? 255 : 0;
      c = document.createElement('canvas');
      c.width = c.height = PICTURE;
      const g = c.getContext('2d')!;
      const img = g.createImageData(PICTURE, PICTURE);
      img.data.set(px);
      g.putImageData(img, 0, 0);
      if (this.plans.size >= 8) this.plans.delete(this.plans.keys().next().value!);
      this.plans.set(id, c);
    }
    return c;
  }

  update(engine: SeamoonEngine, nowMs: number) {
    if (!this.size) return;
    const st = engine.nav_state();
    const lat = st[0], lon = st[1], hdg = st[2], altM = st[3], onMoon = st[4] > 0.5;
    const moonX = st[5], moonZ = st[6], camX = st[7], camZ = st[8];

    const w = this.w;
    const h = this.h;
    const ctx = this.ctx;
    ctx.clearRect(0, 0, w, h);

    // Panel backdrop
    ctx.fillStyle = 'rgba(10, 18, 34, 0.78)';
    ctx.strokeStyle = 'rgba(160, 200, 255, 0.28)';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.roundRect(1, 1, w - 2, h - 2, 10);
    ctx.fill();
    ctx.stroke();

    const cx = w * 0.5;
    const cy = this.size === 2 ? h * 0.5 : 80;
    const r = this.size === 2 ? w * 0.5 - 24 : 58;

    const inVoyage = engine.mode_id() === MODE.voyage;
    const isSpace = altM > 200_000 || inVoyage;
    if (!isSpace) {
      const globe = onMoon ? 1_737_400 : 6_371_000;
      if (onMoon !== this.wasMoon) {
        this.wasMoon = onMoon;
        this.lastSampleMs = 0;
        this.painting = null;
      }
      const targetRadiusM = this.computeTargetRadiusM(altM);
      if (this.lastSampleMs === 0) {
        this.curRadiusM = targetRadiusM;
      } else {
        this.curRadiusM += (targetRadiusM - this.curRadiusM) * 0.22;
      }

      // Re-sample topographic bitmap when moving >= ~5% of current map radius OR when altitude zoom shifts radius >= 14%!
      const moveDegThresh = Math.max(0.0025, (this.curRadiusM / globe) * (180 / Math.PI) * 0.055);
      const moved = Math.hypot(lat - this.lastSampleLat, lon - this.lastSampleLon) > moveDegThresh;
      const zoomed = Math.abs(this.curRadiusM - this.lastSampleRadiusM) / Math.max(1, this.lastSampleRadiusM) > 0.14;
      const elapsed = nowMs - this.lastSampleMs;
      if (!this.painting && (this.lastSampleMs === 0 || (zoomed && elapsed > 180) || (moved && elapsed > 550))) {
        this.painting = { lat, lon, radius: this.curRadiusM };
        this.lastSampleMs = nowMs;
      }

      // Settlements are fixed to the ground and worked out once, so this is cheap and never flickers
      const towns = engine.radar_towns(this.curRadiusM);
      const townCount = towns.length / TOWN;
      // Distance to the edge of town counts, so a big city is not outdone by the hamlet next to it
      const edge = (i: number) => towns[i * TOWN + 3] - towns[i * TOWN + 6];
      let nearest = -1;
      for (let i = 0; i < townCount; i++) {
        if (nearest < 0 || edge(i) < edge(nearest)) nearest = i;
        if (!this.names.has(towns[i * TOWN])) this.names.set(towns[i * TOWN], engine.town_name(i));
      }
      this.nearestKm = nearest < 0 ? Infinity : towns[nearest * TOWN + 3];
      const zoomScale = Math.max(0.65, Math.min(1.55, this.lastSampleRadiusM / Math.max(1, this.curRadiusM)));
      const radiusKm = this.curRadiusM * 0.001;

      // Smoothly shift cached terrain bitmap between resamples so terrain & live city markers stay glued together!
      const degToM = (Math.PI / 180) * globe;
      let dLon = lon - this.lastSampleLon;
      if (dLon > 180) dLon -= 360;
      else if (dLon < -180) dLon += 360;
      const shiftEastM = dLon * Math.cos((lat * Math.PI) / 180) * degToM;
      const shiftNorthM = (lat - this.lastSampleLat) * degToM;
      const shiftPxX = Math.max(-r * 0.35, Math.min(r * 0.35, -(shiftEastM / this.curRadiusM) * r));
      const shiftPxY = Math.max(-r * 0.35, Math.min(r * 0.35, (shiftNorthM / this.curRadiusM) * r));

      // Draw circular topographic radar rotated by player heading (heading-up!) with smooth live zoom scaling
      ctx.save();
      ctx.beginPath();
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
      ctx.clip();
      ctx.fillStyle = '#071428';
      ctx.fillRect(cx - r, cy - r, r * 2, r * 2);
      ctx.translate(cx, cy);
      ctx.rotate((-hdg * Math.PI) / 180);
      const drawR = r * zoomScale;
      ctx.drawImage(this.offscreen, -drawR + shiftPxX, -drawR + shiftPxY, drawR * 2, drawR * 2);

      // The very plans the towns are built from
      const charts = engine.town_charts();
      const kmToPx = r / radiusKm;
      ctx.imageSmoothingEnabled = true;
      for (let i = 0; i < charts.length; i += CHART) {
        const [id, half, cxKm, czKm, ex, ez, nx, nz] = charts.subarray(i, i + CHART);
        if (half * kmToPx < 4 || Math.hypot(cxKm, czKm) > radiusKm + half * 1.5) continue;
        const img = this.plan(engine, id);
        if (!img) continue;
        const k = ((2 * half) / PICTURE) * kmToPx;
        ctx.save();
        ctx.transform(
          k * ex, -k * ez, k * nx, -k * nz,
          (cxKm - half * (ex + nx)) * kmToPx, -(czKm - half * (ez + nz)) * kmToPx,
        );
        ctx.drawImage(img, 0, 0);
        ctx.restore();
      }

      // Settlements as diamonds sized by tier, unless their plan already fills that part of the map
      const diamond = (x: number, y: number, s: number, fill: string) => {
        ctx.fillStyle = fill;
        ctx.strokeStyle = '#1b1200';
        ctx.lineWidth = 1.1;
        ctx.beginPath();
        ctx.moveTo(x, y - s);
        ctx.lineTo(x + s, y);
        ctx.lineTo(x, y + s);
        ctx.lineTo(x - s, y);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
      };
      const labels: [string, number, number][] = [];
      const [sinH, cosH] = [Math.sin((-hdg * Math.PI) / 180), Math.cos((-hdg * Math.PI) / 180)];
      for (let i = townCount - 1; i >= 0; i--) {
        const [id, dx, dz, , tier] = towns.subarray(i * TOWN, i * TOWN + TOWN);
        const x = dx * kmToPx;
        const y = -dz * kmToPx;
        const d = Math.hypot(x, y);
        const city = tier >= TIER_CITY;
        if (d > r - 5) {
          // The closest city outside the map: an arrow on the rim
          if (i !== 0 || !city) continue;
          ctx.save();
          ctx.rotate(Math.atan2(y, x));
          ctx.translate(r - 6.5, 0);
          ctx.fillStyle = '#ffd54f';
          ctx.beginPath();
          ctx.moveTo(5.2, 0);
          ctx.lineTo(-3.6, -4);
          ctx.lineTo(-1.8, 0);
          ctx.lineTo(-3.6, 4);
          ctx.closePath();
          ctx.fill();
          ctx.restore();
          continue;
        }
        if (radiusKm > 5) diamond(x, y, 2.2 + tier * 0.9, city ? '#ffb74d' : '#ffe082');
        labels.push([this.names.get(id)!, x * cosH - y * sinH, x * sinH + y * cosH]);
      }
      // Ruins: stars once found, question marks before
      const ruins = engine.map_ruins(this.curRadiusM);
      // The corner map only has room for the nearest
      const most = this.size === 2 ? 40 : 7;
      const apart = [];
      for (let i = 0; i < ruins.length; i += 4) apart.push(Math.hypot(ruins[i + 1], ruins[i + 2]));
      const limit = [...apart].sort((a, b) => a - b)[most] ?? Infinity;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      for (let i = 0; i < ruins.length; i += 4) {
        if (apart[i / 4] >= limit) continue;
        const [id, dx, dz, found] = ruins.subarray(i, i + 4);
        const [x, y] = [dx * kmToPx, -dz * kmToPx];
        ctx.save();
        ctx.translate(x, y);
        ctx.rotate((hdg * Math.PI) / 180);
        ctx.font = `bold ${this.size === 2 ? 15 : 12}px system-ui, sans-serif`;
        ctx.lineWidth = 2.5;
        ctx.strokeStyle = 'rgba(20, 6, 0, 0.85)';
        ctx.fillStyle = found ? '#7dffd0' : '#ffb35c';
        const sign = found ? '▲' : '？';
        ctx.strokeText(sign, 0, 0);
        ctx.fillText(sign, 0, 0);
        ctx.restore();
        if (found) labels.unshift([engine.ruin_name(id).split('|')[0], x * cosH - y * sinH, x * sinH + y * cosH]);
      }
      ctx.textAlign = 'left';
      ctx.textBaseline = 'alphabetic';
      ctx.restore();

      // Subtle concentric range ring (50% radius) + outer radar border
      ctx.strokeStyle = 'rgba(155, 225, 255, 0.22)';
      ctx.lineWidth = 0.8;
      ctx.beginPath();
      ctx.arc(cx, cy, r * 0.5, 0, Math.PI * 2);
      ctx.stroke();

      ctx.strokeStyle = 'rgba(155, 225, 255, 0.55)';
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
      ctx.stroke();

      ctx.fillStyle = '#5ee8ff';
      ctx.beginPath();
      ctx.moveTo(cx, cy - 6);
      ctx.lineTo(cx + 4.5, cy + 5);
      ctx.lineTo(cx, cy + 2.5);
      ctx.lineTo(cx - 4.5, cy + 5);
      ctx.closePath();
      ctx.fill();

      if (this.size === 2) {
        // Heading-up map, upright names; cities win over villages where they would overlap
        ctx.font = 'bold 11px system-ui, sans-serif';
        ctx.textAlign = 'center';
        ctx.lineWidth = 3;
        ctx.strokeStyle = 'rgba(6, 12, 24, 0.85)';
        ctx.fillStyle = '#fff3cf';
        const taken: [number, number][] = [];
        for (const [name, x, y] of labels.reverse()) {
          if (taken.some(([a, b]) => Math.abs(a - x) < 78 && Math.abs(b - y) < 14)) continue;
          taken.push([x, y]);
          ctx.strokeText(name, cx + x, cy + y - 9);
          ctx.fillText(name, cx + x, cy + y - 9);
        }
        ctx.textAlign = 'left';
      }

      // Title, map radius and heading; below, the nearest settlement with its population and clock
      const rangeStr = `R:${radiusKm >= 10 ? Math.round(radiusKm) : radiusKm.toFixed(1)}km`;
      ctx.fillStyle = '#dceaff';
      ctx.font = 'bold 10px system-ui, sans-serif';
      ctx.fillText(`${onMoon ? '月面' : '地表'}マップ ${rangeStr}`, 8, 14);
      ctx.fillStyle = '#9ec2f0';
      ctx.font = '10px ui-monospace, monospace';
      ctx.fillText(`${Math.round(hdg)}°`, w - 30, 14);
      if (onMoon) {
        const km = engine.nearest_structure_marker(1)[2] * 1e-3;
        ctx.fillStyle = '#ffd54f';
        ctx.font = 'bold 10.5px system-ui, sans-serif';
        ctx.fillText(engine.nearest_structure_label(), 8, h - 20, w - 62);
        ctx.textAlign = 'right';
        ctx.fillText(`${km < 100 ? km.toFixed(1) : Math.round(km)}km`, w - 7, h - 20);
        ctx.textAlign = 'left';
        ctx.fillStyle = '#c9d8ee';
        ctx.font = '10px system-ui, sans-serif';
        ctx.fillText(`発見した遺跡 ${engine.found_count()}か所`, 8, h - 7, w - 14);
        return;
      }
      if (nearest < 0) {
        ctx.fillStyle = '#8aa2c2';
        ctx.fillText(`${lat.toFixed(1)},${lon.toFixed(1)}  上昇で探索`, 8, h - 8);
        return;
      }
      const at = nearest * TOWN;
      const life = engine.town_life();
      const alive = life.length > 0 && life[0] === towns[at];
      const dKm = towns[at + 3];
      ctx.fillStyle = '#ffd54f';
      ctx.font = 'bold 10.5px system-ui, sans-serif';
      ctx.fillText(this.names.get(towns[at])!, 8, h - 20, w - 62);
      ctx.textAlign = 'right';
      ctx.fillText(`${dKm < 100 ? dKm.toFixed(1) : Math.round(dKm)}km`, w - 7, h - 20);
      ctx.textAlign = 'left';
      ctx.fillStyle = '#c9d8ee';
      ctx.font = '10px system-ui, sans-serif';
      const facts = `${engine.town_tier_label(nearest)} 人口${people(towns[at + 5])}`;
      const share = alive ? towns[at + 5] / Math.max(1, life[2]) : 0;
      const now = !alive ? '' : this.size === 2
        ? `  ${clock(life[1])}  勤務中 ${people(life[7] * share)}・在宅 ${people(life[6] * share)}・移動中 ${people((life[3] + life[4] + life[5]) * share)}`
        : `  ${clock(life[1])}`;
      ctx.fillText(facts + now, 8, h - 7, w - 14);
    } else {
      // 2D Earth-Moon Orbital Space Map
      ctx.fillStyle = '#dceaff';
      ctx.font = 'bold 10px system-ui, sans-serif';
      ctx.fillText('宇宙マップ (地球–月)', 8, 14);

      const scale = (r * 0.85) / 400.0; // 400 Mm fits inside radius
      // Lunar orbit ring
      ctx.strokeStyle = 'rgba(150, 190, 255, 0.25)';
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.arc(cx, cy, 384.4 * scale, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);

      // Earth at center
      ctx.fillStyle = '#3b9eff';
      ctx.beginPath();
      ctx.arc(cx, cy, 6, 0, Math.PI * 2);
      ctx.fill();

      // Moon
      const mx = cx + moonX * scale;
      const my = cy + moonZ * scale;
      ctx.fillStyle = '#d4d8df';
      ctx.beginPath();
      ctx.arc(mx, my, 4, 0, Math.PI * 2);
      ctx.fill();

      // Player dot
      const px = cx + camX * scale;
      const py = cy + camZ * scale;
      ctx.fillStyle = '#5ee8ff';
      ctx.beginPath();
      ctx.arc(px, py, 3.2, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = '#9ec2f0';
      ctx.font = '10px ui-monospace, monospace';
      ctx.fillText(onMoon ? '月圏内' : `高度 ${(altM * 1e-3).toFixed(0)}km`, 8, h - 7);
    }
  }
}
