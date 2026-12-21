import type { SeamoonEngine } from './pkg/seamoon_web.js';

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
  private lastSampleMs = 0;
  private readonly grid: number;
  private readonly radiusM = 16000;

  constructor(canvas: HTMLCanvasElement, isMobile = false) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d')!;
    this.grid = isMobile ? 30 : 38;
    this.offscreen = document.createElement('canvas');
    this.offscreen.width = this.grid;
    this.offscreen.height = this.grid;
    this.offCtx = this.offscreen.getContext('2d')!;
    this.imgData = this.offCtx.createImageData(this.grid, this.grid);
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
    const cityDx = st[5], cityDz = st[6], cityDist = st[7];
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
    const isSpace = altM > 35_000 || inVoyage;
    if (!isSpace && !onMoon) {
      // Only re-sample Rust WASM topographic bitmap on initial frame or after moving > ~450m!
      // Eliminates 20-40ms idle stutter spikes completely!
      const moved = Math.hypot(lat - this.lastSampleLat, lon - this.lastSampleLon) > 0.004;
      const elapsed = nowMs - this.lastSampleMs;
      if (this.lastSampleMs === 0 || (moved && elapsed > 900)) {
        const bytes = engine.sample_surface_map(this.radiusM, this.grid);
        this.imgData.data.set(bytes);
        this.offCtx.putImageData(this.imgData, 0, 0);
        this.lastSampleLat = lat;
        this.lastSampleLon = lon;
        this.lastSampleMs = nowMs;
      }

      // Draw circular topographic radar rotated by player heading (heading-up!)
      ctx.save();
      ctx.beginPath();
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
      ctx.clip();
      ctx.translate(cx, cy);
      ctx.rotate((-hdg * Math.PI) / 180);
      ctx.drawImage(this.offscreen, -r, -r, r * 2, r * 2);

      // Nearest city diamond marker
      if (cityDist >= 0) {
        const mx = (cityDx / (this.radiusM * 0.001)) * r;
        const my = -(cityDz / (this.radiusM * 0.001)) * r;
        ctx.fillStyle = '#ffd54f';
        ctx.strokeStyle = '#1b1400';
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.moveTo(mx, my - 5);
        ctx.lineTo(mx + 5, my);
        ctx.lineTo(mx, my + 5);
        ctx.lineTo(mx - 5, my);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
      }
      ctx.restore();

      // Radar ring + player chevron
      ctx.strokeStyle = 'rgba(155, 225, 255, 0.5)';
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

      // Labels
      ctx.fillStyle = '#dceaff';
      ctx.font = 'bold 10px system-ui, sans-serif';
      ctx.fillText('地表マップ', 8, 14);
      ctx.fillStyle = '#9ec2f0';
      ctx.font = '10px ui-monospace, monospace';
      ctx.fillText(`${Math.round(hdg)}°`, w - 32, 14);
      ctx.fillText(`${lat.toFixed(1)}°, ${lon.toFixed(1)}°`, 8, h - 7);
      const cityTxt = cityDist >= 0 ? `都市 ${cityDist.toFixed(1)}km` : '都市 圏外';
      ctx.fillStyle = cityDist >= 0 ? '#ffd54f' : '#8aa2c2';
      ctx.fillText(cityTxt, w - 68, h - 7);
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
