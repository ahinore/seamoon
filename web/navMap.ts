import type { SeamoonEngine } from './pkg/seamoon_web.js';

/** Radar entries at least this urban are neon cities, the rest are towns (`road_net::CITY_URBAN`). */
const CITY_URBAN = 0.439;

/**
 * Ultra-thin 2D Surface Topographic / Earth-Moon Space Map rendered from Rust WASM samples.
 */
export class NavMapOverlay {
  private canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private offscreen: HTMLCanvasElement;
  private offCtx: CanvasRenderingContext2D;
  private imgData: ImageData;
  private visible = true;
  private lastSampleLat = 999;
  private lastSampleLon = 999;
  private lastSampleRadiusM = 12000;
  private curRadiusM = 12000;
  private lastSampleMs = 0;
  private readonly grid: number;

  constructor(canvas: HTMLCanvasElement, isMobile = false) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d')!;
    this.grid = isMobile ? 32 : 44;
    this.offscreen = document.createElement('canvas');
    this.offscreen.width = this.grid;
    this.offscreen.height = this.grid;
    this.offCtx = this.offscreen.getContext('2d')!;
    this.imgData = this.offCtx.createImageData(this.grid, this.grid);
  }

  /** Compute altitude-adaptive surface map radius: ~10 km near ground -> ~180 km at 10 km alt -> ~1,800 km at 150+ km alt! */
  private computeTargetRadiusM(altM: number): number {
    const a = Math.max(0, altM);
    const r = 10_000 + Math.pow(a, 0.88) * 52;
    return Math.max(10_000, Math.min(1_800_000, r));
  }

  setVisible(v: boolean) {
    this.visible = v;
    this.canvas.style.display = v ? 'block' : 'none';
  }

  toggle(): boolean {
    this.setVisible(!this.visible);
    return this.visible;
  }

  isVisible(): boolean {
    return this.visible;
  }

  update(engine: SeamoonEngine, nowMs: number) {
    if (!this.visible) return;
    const st = engine.nav_state();
    const lat = st[0], lon = st[1], hdg = st[2], altM = st[3], onMoon = st[4] > 0.5;
    const moonX = st[8], moonZ = st[9], camX = st[10], camZ = st[11];

    const w = this.canvas.width;
    const h = this.canvas.height;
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
    const cy = h * 0.52;
    const r = Math.min(w, h) * 0.38;

    const inVoyage = engine.mode_id() === 3;
    const isSpace = altM > 200_000 || inVoyage;
    if (!isSpace && !onMoon) {
      const targetRadiusM = this.computeTargetRadiusM(altM);
      if (this.lastSampleMs === 0) {
        this.curRadiusM = targetRadiusM;
      } else {
        this.curRadiusM += (targetRadiusM - this.curRadiusM) * 0.22;
      }

      // Re-sample topographic bitmap when moving >= ~5% of current map radius OR when altitude zoom shifts radius >= 14%!
      const moveDegThresh = Math.max(0.0025, (this.curRadiusM / 6_371_000) * (180 / Math.PI) * 0.055);
      const moved = Math.hypot(lat - this.lastSampleLat, lon - this.lastSampleLon) > moveDegThresh;
      const zoomed = Math.abs(this.curRadiusM - this.lastSampleRadiusM) / Math.max(1, this.lastSampleRadiusM) > 0.14;
      const elapsed = nowMs - this.lastSampleMs;
      if (this.lastSampleMs === 0 || (zoomed && elapsed > 180) || (moved && elapsed > 550)) {
        const bytes = engine.sample_surface_map(this.curRadiusM, this.grid);
        this.imgData.data.set(bytes);
        this.offCtx.putImageData(this.imgData, 0, 0);
        this.lastSampleLat = lat;
        this.lastSampleLon = lon;
        this.lastSampleRadiusM = this.curRadiusM;
        this.lastSampleMs = nowMs;
      }

      // Query LIVE deterministic world-fixed multi-city list (O(1) cached in Rust WASM -> zero flicker & live tracking!)
      const cities = engine.radar_cities(this.curRadiusM);
      const cityCount = Math.floor(cities.length / 4);
      const cDist = cityCount > 0 ? cities[2] : -1;
      const zoomScale = Math.max(0.65, Math.min(1.55, this.lastSampleRadiusM / Math.max(1, this.curRadiusM)));
      const radiusKm = this.curRadiusM * 0.001;

      // Smoothly shift cached terrain bitmap between resamples so terrain & live city markers stay glued together!
      const degToM = (Math.PI / 180) * 6_371_000;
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

      // Draw ALL discovered nearby cities (towns and other cities first, nearest neon city on top!)
      for (let ci = cityCount - 1; ci >= 0; ci--) {
        const dxKm = cities[ci * 4];
        const dzKm = cities[ci * 4 + 1];
        const urban = cities[ci * 4 + 3];
        const rawX = (dxKm / radiusKm) * r;
        const rawY = -(dzKm / radiusKm) * r;
        const dPix = Math.hypot(rawX, rawY);
        const isPrimary = ci === 0 && urban >= CITY_URBAN;

        if (!isPrimary) {
          // Secondary city inside radar circle
          if (dPix > r - 4) continue;
          const isMajor = urban >= CITY_URBAN;
          const sz = isMajor ? 3.8 : 2.9;
          if (isMajor) {
            ctx.strokeStyle = 'rgba(255, 196, 88, 0.42)';
            ctx.lineWidth = 1.1;
            ctx.beginPath();
            ctx.arc(rawX, rawY, 5.4, 0, Math.PI * 2);
            ctx.stroke();
          }
          ctx.fillStyle = isMajor ? '#ffb74d' : '#ffe082';
          ctx.strokeStyle = '#1b1200';
          ctx.lineWidth = 1.1;
          ctx.beginPath();
          ctx.moveTo(rawX, rawY - sz);
          ctx.lineTo(rawX + sz, rawY);
          ctx.lineTo(rawX, rawY + sz);
          ctx.lineTo(rawX - sz, rawY);
          ctx.closePath();
          ctx.fill();
          ctx.stroke();
        } else {
          // Nearest primary city: glowing gold diamond inside radar, or crisp directional rim chevron if outside!
          const clamped = dPix > r - 7;
          if (clamped) {
            const ang = Math.atan2(rawY, rawX);
            const mx = (rawX / dPix) * (r - 6.5);
            const my = (rawY / dPix) * (r - 6.5);
            ctx.save();
            ctx.translate(mx, my);
            ctx.rotate(ang);
            ctx.fillStyle = '#ffd54f';
            ctx.strokeStyle = '#1b1400';
            ctx.lineWidth = 1.2;
            ctx.beginPath();
            ctx.moveTo(5.2, 0);
            ctx.lineTo(-3.6, -4.0);
            ctx.lineTo(-1.8, 0);
            ctx.lineTo(-3.6, 4.0);
            ctx.closePath();
            ctx.fill();
            ctx.stroke();
            ctx.restore();
          } else {
            ctx.strokeStyle = 'rgba(255, 224, 102, 0.65)';
            ctx.lineWidth = 1.5;
            ctx.beginPath();
            ctx.arc(rawX, rawY, 7.5, 0, Math.PI * 2);
            ctx.stroke();

            ctx.fillStyle = '#ffd54f';
            ctx.strokeStyle = '#1b1400';
            ctx.lineWidth = 1.4;
            ctx.beginPath();
            ctx.moveTo(rawX, rawY - 5.0);
            ctx.lineTo(rawX + 5.0, rawY);
            ctx.lineTo(rawX, rawY + 5.0);
            ctx.lineTo(rawX - 5.0, rawY);
            ctx.closePath();
            ctx.fill();
            ctx.stroke();
          }
        }
      }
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

      // Labels: title, current altitude-driven map radius, heading, lat/lon & nearest city distance + count
      const rangeStr = radiusKm >= 100 ? `R:${Math.round(radiusKm)}km` : `R:${radiusKm.toFixed(0)}km`;
      ctx.fillStyle = '#dceaff';
      ctx.font = 'bold 10px system-ui, sans-serif';
      ctx.fillText(`地表マップ ${rangeStr}`, 8, 14);
      ctx.fillStyle = '#9ec2f0';
      ctx.font = '10px ui-monospace, monospace';
      ctx.fillText(`${Math.round(hdg)}°`, w - 30, 14);
      ctx.font = '9.5px ui-monospace, monospace';
      ctx.fillText(`${lat.toFixed(1)},${lon.toFixed(1)}`, 7, h - 7);
      let neon = 0;
      while (neon < cityCount && cities[neon * 4 + 3] >= CITY_URBAN) neon++;
      const label = neon > 0 ? '都市' : '町';
      const extraCnt = neon > 1 ? `(+${neon - 1})` : '';
      const cityTxt =
        cDist >= 0
          ? cDist >= 100
            ? `${label}${Math.round(cDist)}km${extraCnt}`
            : `${label}${cDist.toFixed(1)}km${extraCnt}`
          : '上昇で探索';
      ctx.fillStyle = cDist >= 0 ? '#ffd54f' : '#8aa2c2';
      ctx.textAlign = 'right';
      ctx.fillText(cityTxt, w - 6, h - 7);
      ctx.textAlign = 'left';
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
