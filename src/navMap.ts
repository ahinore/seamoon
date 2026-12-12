import * as THREE from 'three';
import { EARTH, MOON } from './frames';
import { terrainHeight, terrainMoisture, terrainFeatures } from './terrain';
import { moonHeight } from './moon';
import { MOON_ORBIT_R, INCLINATION } from './moonOrbit';

interface CityMarker {
  /** Unit direction on Earth sphere. */
  dir: THREE.Vector3;
  /** Peak urban intensity 0..1. */
  strength: number;
  /** Latitude/longitude in degrees. */
  latDeg: number;
  lonDeg: number;
}

const fmtKm = (m: number): string =>
  m >= 1e6 ? `${(m / 1e6).toFixed(1)}Mm` : m >= 1e4 ? `${(m / 1e3).toFixed(0)}km` : m >= 1000 ? `${(m / 1e3).toFixed(1)}km` : `${Math.round(m)}m`;

/**
 * Clear 2D Dual-Mode Navigation Map:
 *  - Surface mode (alt <= 40 km on Earth or Moon):
 *      Heading-up topographic map of surrounding terrain (ocean, rivers, canyons,
 *      forests, mountains, and glowing urban zones) with player icon in the center,
 *      rotating compass ring, and automatic nearby City locator pins + edge arrows.
 *  - Space mode (alt > 40 km):
 *      Clean 2D top-down Earth–Moon orbital plane map showing Earth, Moon + orbit ring,
 *      player position & forward heading ray, and range lines to both bodies.
 */
export class NavMap {
  private readonly container: HTMLDivElement;
  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D;
  private readonly size = 220;

  // Offscreen north-up surface terrain bitmap (progressively baked to avoid frame spikes)
  private readonly gridN = 68;
  private readonly offCanvas: HTMLCanvasElement;
  private readonly offCtx: CanvasRenderingContext2D;
  private readonly imgData: ImageData;

  private anchorDir = new THREE.Vector3();
  private anchorEast = new THREE.Vector3(1, 0, 0);
  private anchorNorth = new THREE.Vector3(0, 1, 0);
  private anchorBody: 'earth' | 'moon' | null = null;
  private anchorRadiusM = 0;
  private bakeRow = 999; // >= gridN means done
  private bakeReady = false;

  // Nearby procedural cities found around the current Earth region (up to ~180 km)
  private cities: CityMarker[] = [];
  private cityAnchorDir = new THREE.Vector3();
  private hasCityScan = false;

  private acc = 1;
  visible = true;

  private readonly _up = new THREE.Vector3();
  private readonly _east = new THREE.Vector3();
  private readonly _north = new THREE.Vector3();
  private readonly _fwd = new THREE.Vector3();
  private readonly _tmp = new THREE.Vector3();
  private readonly _rel = new THREE.Vector3();

  constructor(container: HTMLDivElement, canvas: HTMLCanvasElement) {
    this.container = container;
    this.canvas = canvas;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.canvas.width = Math.round(this.size * dpr);
    this.canvas.height = Math.round(this.size * dpr);
    this.canvas.style.width = `${this.size}px`;
    this.canvas.style.height = `${this.size}px`;
    const ctx = this.canvas.getContext('2d');
    if (!ctx) throw new Error('NavMap: 2D context unavailable');
    this.ctx = ctx;
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    this.offCanvas = document.createElement('canvas');
    this.offCanvas.width = this.gridN;
    this.offCanvas.height = this.gridN;
    this.offCtx = this.offCanvas.getContext('2d')!;
    this.imgData = this.offCtx.createImageData(this.gridN, this.gridN);
  }

  /** Pick map half-width in meters based on surface altitude. */
  private pickRangeM(altM: number): number {
    if (altM < 1500) return 14_000;
    if (altM < 7000) return 32_000;
    return 75_000;
  }

  private buildTangent(up: THREE.Vector3, eastOut: THREE.Vector3, northOut: THREE.Vector3): void {
    const ref = Math.abs(up.y) < 0.96 ? this._tmp.set(0, 1, 0) : this._tmp.set(1, 0, 0);
    eastOut.crossVectors(ref, up).normalize();
    northOut.crossVectors(up, eastOut).normalize();
  }

  /** Start a progressive terrain bitmap bake around `up` for `body` covering ±radiusM. */
  private beginBake(body: 'earth' | 'moon', up: THREE.Vector3, radiusM: number): void {
    this.anchorBody = body;
    this.anchorDir.copy(up);
    this.anchorRadiusM = radiusM;
    this.buildTangent(this.anchorDir, this.anchorEast, this.anchorNorth);
    this.bakeRow = 0;
    // Clear previous buffer subtly only if switching body
    if (!this.bakeReady) {
      this.imgData.data.fill(0);
    }
  }

  /** Progressive bake: 8 rows per call (~1–2 ms) so framerate never hitches. */
  private stepBake(rowsPerStep = 8): void {
    if (this.bakeRow >= this.gridN || !this.anchorBody) return;
    const N = this.gridN;
    const bodyR = this.anchorBody === 'moon' ? MOON.radius : EARTH.radius;
    // Bake 1.45x larger than visible radius so rotation never reveals corners
    const spanRad = (this.anchorRadiusM * 1.45) / bodyR;
    const data = this.imgData.data;
    const endRow = Math.min(this.bakeRow + rowsPerStep, N);
    const ex = this.anchorEast.x, ey = this.anchorEast.y, ez = this.anchorEast.z;
    const nx = this.anchorNorth.x, ny = this.anchorNorth.y, nz = this.anchorNorth.z;
    const ux = this.anchorDir.x, uy = this.anchorDir.y, uz = this.anchorDir.z;

    for (let py = this.bakeRow; py < endRow; py++) {
      // py=0 is NORTH (+north), py=N-1 is SOUTH (-north)
      const fn = (1 - (py + 0.5) / N * 2) * spanRad;
      for (let px = 0; px < N; px++) {
        // px=0 is WEST (-east), px=N-1 is EAST (+east)
        const fe = ((px + 0.5) / N * 2 - 1) * spanRad;
        let dx = ux + ex * fe + nx * fn;
        let dy = uy + ey * fe + ny * fn;
        let dz = uz + ez * fe + nz * fn;
        const invL = 1 / Math.hypot(dx, dy, dz);
        dx *= invL; dy *= invL; dz *= invL;

        let r = 10, g = 22, b = 40;
        if (this.anchorBody === 'moon') {
          const h = moonHeight(dx, dy, dz, 0);
          const v = Math.min(Math.max((h + 3200) / 7200, 0), 1);
          const c = Math.round(42 + v * 158);
          r = c; g = c; b = Math.min(255, c + 6);
        } else {
          const h = terrainHeight(dx, dy, dz, 0);
          if (h <= 0) {
            const dt = Math.min(Math.max(-h / 1800, 0), 1);
            r = Math.round(28 - dt * 18);
            g = Math.round(92 - dt * 62);
            b = Math.round(138 - dt * 68);
          } else {
            const m = terrainMoisture(dx, dy, dz);
            const ft = terrainFeatures(dx, dy, dz, h, 0.05, m);
            if (ft.river > 0.42) {
              r = 45; g = 148; b = 212;
            } else if (ft.urban > 0.20) {
              // Bright amber-gold urban footprint so cities pop off the map!
              const u = Math.min(1, (ft.urban - 0.15) / 0.6);
              r = Math.round(205 + u * 50);
              g = Math.round(145 + u * 70);
              b = Math.round(48 + u * 35);
            } else if (ft.canyon > 0.25) {
              r = 166; g = 92; b = 58;
            } else if (h > 2100) {
              r = 215; g = 222; b = 232;
            } else if (h > 1050) {
              const t = Math.min((h - 1050) / 1050, 1);
              r = Math.round(115 + t * 55);
              g = Math.round(112 + t * 52);
              b = Math.round(96 + t * 56);
            } else if (ft.forest > 0.22) {
              r = 34; g = 98; b = 52;
            } else if (m < -0.25) {
              r = 168; g = 142; b = 96;
            } else if (h < 10) {
              r = 185; g = 170; b = 128;
            } else {
              const elevT = Math.min(h / 900, 1);
              r = Math.round(78 + elevT * 42);
              g = Math.round(134 - elevT * 18);
              b = Math.round(68 + elevT * 16);
            }
          }
        }
        const idx = (py * N + px) * 4;
        data[idx] = r;
        data[idx + 1] = g;
        data[idx + 2] = b;
        data[idx + 3] = 255;
      }
    }
    this.bakeRow = endRow;
    if (this.bakeRow >= N) {
      this.offCtx.putImageData(this.imgData, 0, 0);
      this.bakeReady = true;
    }
  }

  /** Scan surrounding Earth region (up to ~180 km) for nearest procedural cities. */
  private scanNearbyCities(up: THREE.Vector3): void {
    this.cityAnchorDir.copy(up);
    this.hasCityScan = true;
    const east = new THREE.Vector3();
    const north = new THREE.Vector3();
    this.buildTangent(up, east, north);

    const candidates: CityMarker[] = [];
    // Sample rings from 4 km out to 180 km (fast: ~260 points total, < 2 ms)
    const ringsKm = [4, 10, 18, 30, 48, 72, 105, 145, 185];
    const tmp = new THREE.Vector3();
    for (const rKm of ringsKm) {
      const ang = rKm / (EARTH.radius * 0.001);
      const count = rKm < 25 ? 16 : rKm < 80 ? 24 : 32;
      for (let i = 0; i < count; i++) {
        const theta = (i / count) * Math.PI * 2;
        tmp
          .copy(up)
          .addScaledVector(east, Math.cos(theta) * ang)
          .addScaledVector(north, Math.sin(theta) * ang)
          .normalize();
        const h = terrainHeight(tmp.x, tmp.y, tmp.z, 0);
        if (h < 3 || h > 520) continue;
        const m = terrainMoisture(tmp.x, tmp.y, tmp.z);
        const ft = terrainFeatures(tmp.x, tmp.y, tmp.z, h, 0.04, m);
        if (ft.urban > 0.26) {
          // Cluster deduplication: merge within ~10 km keeping strongest urban core
          const minDot = Math.cos(10 / 6371);
          let merged = false;
          for (const c of candidates) {
            if (c.dir.dot(tmp) > minDot) {
              if (ft.urban > c.strength) {
                c.dir.copy(tmp);
                c.strength = ft.urban;
                c.latDeg = Math.asin(Math.max(-1, Math.min(1, tmp.y))) * 180 / Math.PI;
                c.lonDeg = Math.atan2(tmp.z, tmp.x) * 180 / Math.PI;
              }
              merged = true;
              break;
            }
          }
          if (!merged) {
            candidates.push({
              dir: tmp.clone(),
              strength: ft.urban,
              latDeg: Math.asin(Math.max(-1, Math.min(1, tmp.y))) * 180 / Math.PI,
              lonDeg: Math.atan2(tmp.z, tmp.x) * 180 / Math.PI,
            });
          }
        }
      }
    }
    candidates.sort((a, b) => b.dir.dot(up) - a.dir.dot(up));
    this.cities = candidates.slice(0, 6);
  }

  update(
    dt: number,
    absCam: THREE.Vector3,
    camera: THREE.PerspectiveCamera,
    nearBody: 'earth' | 'moon',
    enabled: boolean,
  ): boolean {
    const show = enabled && this.visible;
    this.container.style.display = show ? 'block' : 'none';
    if (!show) return false;

    const bodyCenter = nearBody === 'moon' ? MOON.center : EARTH.center;
    const bodyR = nearBody === 'moon' ? MOON.radius : EARTH.radius;
    const distCenter = absCam.distanceTo(bodyCenter);
    const altM = distCenter - bodyR;
    const isSpace = altM > 40_000;

    // Throttle map canvas redraws to ~20 Hz (super responsive, almost zero CPU)
    this.acc += dt;
    if (!isSpace && this.bakeRow < this.gridN) {
      this.stepBake(8);
    }
    if (this.acc < 0.05) return isSpace;
    this.acc = 0;

    if (isSpace) {
      this.drawSpaceMap(absCam, camera);
    } else {
      this.drawSurfaceMap(absCam, camera, nearBody, altM);
    }
    return isSpace;
  }

  private drawSurfaceMap(
    absCam: THREE.Vector3,
    camera: THREE.PerspectiveCamera,
    body: 'earth' | 'moon',
    altM: number,
  ): void {
    const ctx = this.ctx;
    const S = this.size;
    const cx = S * 0.5;
    const cy = S * 0.5;
    const mapR = S * 0.44;
    const bodyCenter = body === 'moon' ? MOON.center : EARTH.center;
    const bodyR = body === 'moon' ? MOON.radius : EARTH.radius;

    this._up.copy(absCam).sub(bodyCenter).normalize();
    this.buildTangent(this._up, this._east, this._north);

    // Camera horizontal heading angle (0 = North, +PI/2 = East)
    camera.getWorldDirection(this._fwd);
    const fwdE = this._fwd.dot(this._east);
    const fwdN = this._fwd.dot(this._north);
    const hdgRad = Math.hypot(fwdE, fwdN) > 0.05 ? Math.atan2(fwdE, fwdN) : 0;
    const hdgDeg = ((hdgRad * 180 / Math.PI) + 360) % 360;

    const rangeM = this.pickRangeM(Math.max(altM, 0));
    const movedM = this.anchorBody === body
      ? Math.acos(Math.min(1, Math.max(-1, this._up.dot(this.anchorDir)))) * bodyR
      : Infinity;
    if (this.anchorBody !== body || this.anchorRadiusM !== rangeM || movedM > rangeM * 0.25) {
      this.beginBake(body, this._up, rangeM);
      this.stepBake(16);
    }
    if (body === 'earth') {
      const cityMovedM = this.hasCityScan
        ? Math.acos(Math.min(1, Math.max(-1, this._up.dot(this.cityAnchorDir)))) * EARTH.radius
        : Infinity;
      if (!this.hasCityScan || cityMovedM > 28_000) {
        this.scanNearbyCities(this._up);
      }
    }

    // Background
    ctx.clearRect(0, 0, S, S);
    ctx.fillStyle = 'rgba(6, 14, 28, 0.88)';
    ctx.fillRect(0, 0, S, S);

    // Clip circular radar viewport
    ctx.save();
    ctx.beginPath();
    ctx.arc(cx, cy, mapR, 0, Math.PI * 2);
    ctx.clip();

    // Draw cached terrain bitmap rotated heading-up around player
    if (this.bakeReady) {
      // Offset of anchor relative to current player in local (east, north) meters
      this._rel.copy(this.anchorDir).sub(this._up);
      const offEm = this._rel.dot(this._east) * bodyR;
      const offNm = this._rel.dot(this._north) * bodyR;
      const pxPerM = mapR / rangeM;
      const drawHalf = this.anchorRadiusM * 1.45 * pxPerM;

      ctx.save();
      ctx.translate(cx, cy);
      ctx.rotate(-hdgRad); // heading-up!
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(
        this.offCanvas,
        offEm * pxPerM - drawHalf,
        -offNm * pxPerM - drawHalf,
        drawHalf * 2,
        drawHalf * 2,
      );
      ctx.restore();
    } else {
      ctx.fillStyle = '#0c1c30';
      ctx.fillRect(0, 0, S, S);
    }

    // Subtle range rings & crosshairs
    ctx.strokeStyle = 'rgba(180, 220, 255, 0.22)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(cx, cy, mapR * 0.5, 0, Math.PI * 2);
    ctx.stroke();

    // Forward nose guide line
    ctx.strokeStyle = 'rgba(120, 235, 255, 0.45)';
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(cx, cy - mapR);
    ctx.stroke();
    ctx.setLineDash([]);

    // Draw nearby City markers (Earth mode)
    let nearestCityDistM = Infinity;
    let nearestCityBearing = 0;
    if (body === 'earth') {
      const pxPerM = mapR / rangeM;
      const cosH = Math.cos(hdgRad);
      const sinH = Math.sin(hdgRad);
      for (const c of this.cities) {
        const dot = Math.min(1, Math.max(-1, this._up.dot(c.dir)));
        const distM = Math.acos(dot) * EARTH.radius;
        this._rel.copy(c.dir).sub(this._up);
        const eM = this._rel.dot(this._east) * EARTH.radius;
        const nM = this._rel.dot(this._north) * EARTH.radius;
        // Rotate into heading-up screen coordinates (up = -y, right = +x)
        const sx = (eM * cosH - nM * sinH) * pxPerM;
        const sy = -(eM * sinH + nM * cosH) * pxPerM;
        const rPx = Math.hypot(sx, sy);

        if (distM < nearestCityDistM) {
          nearestCityDistM = distM;
          nearestCityBearing = Math.atan2(sx, -sy);
        }

        if (rPx <= mapR - 6) {
          const px = cx + sx;
          const py = cy + sy;
          // Amber glowing city diamond
          ctx.fillStyle = '#ffcc44';
          ctx.strokeStyle = '#1a1200';
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          ctx.moveTo(px, py - 5);
          ctx.lineTo(px + 5, py);
          ctx.lineTo(px, py + 5);
          ctx.lineTo(px - 5, py);
          ctx.closePath();
          ctx.fill();
          ctx.stroke();

          ctx.font = 'bold 9px ui-monospace, Consolas, monospace';
          ctx.textAlign = 'center';
          ctx.fillStyle = 'rgba(0,0,0,0.75)';
          ctx.fillText(`都市 ${fmtKm(distM)}`, px + 1, py - 7);
          ctx.fillStyle = '#ffe07a';
          ctx.fillText(`都市 ${fmtKm(distM)}`, px, py - 8);
        }
      }

      // If nearest city is outside the map circle, pin a bright directional chevron on the rim!
      if (nearestCityDistM < Infinity && nearestCityDistM > rangeM * 0.96) {
        const ang = nearestCityBearing - Math.PI * 0.5;
        const rx = cx + Math.cos(ang) * (mapR - 8);
        const ry = cy + Math.sin(ang) * (mapR - 8);
        ctx.save();
        ctx.translate(rx, ry);
        ctx.rotate(ang);
        ctx.fillStyle = '#ffbf33';
        ctx.strokeStyle = '#000';
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.moveTo(6, 0);
        ctx.lineTo(-4, 4.5);
        ctx.lineTo(-2, 0);
        ctx.lineTo(-4, -4.5);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
        ctx.restore();
      }
    }

    // Center YOU aircraft/player icon (always pointing UP = your nose!)
    ctx.save();
    ctx.translate(cx, cy);
    ctx.fillStyle = '#5ef2ff';
    ctx.strokeStyle = '#001524';
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    ctx.moveTo(0, -9);
    ctx.lineTo(7, 7);
    ctx.lineTo(0, 3.5);
    ctx.lineTo(-7, 7);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    ctx.restore();

    ctx.restore(); // end circular clip

    // Map border ring
    ctx.strokeStyle = 'rgba(140, 200, 255, 0.55)';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(cx, cy, mapR, 0, Math.PI * 2);
    ctx.stroke();

    // Rotating N / E / S / W compass letters around rim
    ctx.font = 'bold 9px ui-monospace, Consolas, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    const dirs: [string, number, string][] = [
      ['N', 0, '#ff6e6e'],
      ['E', Math.PI * 0.5, '#b8d8ff'],
      ['S', Math.PI, '#b8d8ff'],
      ['W', Math.PI * 1.5, '#b8d8ff'],
    ];
    for (const [lbl, a, col] of dirs) {
      const screenAng = a - hdgRad - Math.PI * 0.5;
      const lx = cx + Math.cos(screenAng) * (mapR - 8);
      const ly = cy + Math.sin(screenAng) * (mapR - 8);
      ctx.fillStyle = 'rgba(0, 8, 20, 0.72)';
      ctx.beginPath();
      ctx.arc(lx, ly, 6.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = col;
      ctx.fillText(lbl, lx, ly + 0.5);
    }

    // Top bar: Mode + Heading + Scale
    ctx.textBaseline = 'alphabetic';
    ctx.font = 'bold 10px ui-monospace, Consolas, monospace';
    ctx.textAlign = 'left';
    ctx.fillStyle = body === 'moon' ? '#e2e6f5' : '#8fd4ff';
    ctx.fillText(body === 'moon' ? '月面マップ' : '地表マップ', 7, 13);
    ctx.textAlign = 'right';
    ctx.fillStyle = '#cfe3ff';
    ctx.fillText(`R=${fmtKm(rangeM)} ${Math.round(hdgDeg)}°`, S - 7, 13);

    // Bottom bar: Lat/Lon + Nearest City indicator
    const latDeg = Math.asin(Math.max(-1, Math.min(1, this._up.y))) * 180 / Math.PI;
    const lonDeg = Math.atan2(this._up.z, this._up.x) * 180 / Math.PI;
    ctx.font = '9.5px ui-monospace, Consolas, monospace';
    ctx.textAlign = 'left';
    ctx.fillStyle = '#a8c6e8';
    ctx.fillText(`${latDeg.toFixed(1)}°, ${lonDeg.toFixed(1)}°`, 7, S - 5);

    ctx.textAlign = 'right';
    if (body === 'earth') {
      if (nearestCityDistM < Infinity) {
        ctx.fillStyle = '#ffd25a';
        ctx.fillText(`最寄り都市 ${fmtKm(nearestCityDistM)}`, S - 7, S - 5);
      } else {
        ctx.fillStyle = '#7b97b5';
        ctx.fillText('周辺180km都市なし', S - 7, S - 5);
      }
    } else {
      ctx.fillStyle = '#cbd4ea';
      ctx.fillText(`月面高度 ${fmtKm(Math.max(altM, 0))}`, S - 7, S - 5);
    }
  }

  /**
   * Crystal-clear 2D Earth–Moon orbital plane map when in space (alt > 40 km).
   * Always frames Earth, Moon, Moon's orbit ring, and YOU with heading ray.
   */
  private drawSpaceMap(absCam: THREE.Vector3, camera: THREE.PerspectiveCamera): void {
    const ctx = this.ctx;
    const S = this.size;
    const cx = S * 0.5;
    const cy = S * 0.5;
    const mapR = S * 0.42;

    ctx.clearRect(0, 0, S, S);
    ctx.fillStyle = 'rgba(4, 10, 22, 0.90)';
    ctx.fillRect(0, 0, S, S);

    // Project onto the Moon's orbital plane:
    // U axis = +X (world X), V axis = cos(i)*Z + sin(i)*Y (orbital plane perpendicular)
    const ci = Math.cos(INCLINATION);
    const si = Math.sin(INCLINATION);
    const proj = (v: THREE.Vector3): [number, number] => [v.x, v.z * ci + v.y * si];

    const [ex, ez] = proj(EARTH.center);
    const [mx, mz] = proj(MOON.center);
    const [px, pz] = proj(absCam);

    // Fit Earth, Moon, and YOU cleanly inside the 2D orbital radar (centered on Earth-Moon midpoint or Earth)
    const maxR = Math.max(MOON_ORBIT_R * 1.18, Math.hypot(px, pz) * 1.22);
    const scale = mapR / maxR;
    const toScreen = (wx: number, wz: number): [number, number] => [cx + wx * scale, cy + wz * scale];

    const [esx, esy] = toScreen(ex, ez);
    const [msx, msy] = toScreen(mx, mz);
    const [psx, psy] = toScreen(px, pz);

    // Dashed Moon orbit ring
    ctx.strokeStyle = 'rgba(130, 175, 235, 0.30)';
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.arc(esx, esy, MOON_ORBIT_R * scale, 0, Math.PI * 2);
    ctx.stroke();
    ctx.setLineDash([]);

    // Range guide lines from YOU -> Earth & Moon
    ctx.strokeStyle = 'rgba(110, 185, 255, 0.38)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(psx, psy);
    ctx.lineTo(esx, esy);
    ctx.stroke();

    ctx.strokeStyle = 'rgba(220, 225, 245, 0.38)';
    ctx.beginPath();
    ctx.moveTo(psx, psy);
    ctx.lineTo(msx, msy);
    ctx.stroke();

    // Earth icon (bright blue + atmosphere glow)
    const eRad = 8;
    const eGrad = ctx.createRadialGradient(esx - 2, esy - 2, 1, esx, esy, eRad + 4);
    eGrad.addColorStop(0, '#78c8ff');
    eGrad.addColorStop(0.65, '#2b7be0');
    eGrad.addColorStop(1, 'rgba(43, 123, 224, 0)');
    ctx.fillStyle = eGrad;
    ctx.beginPath();
    ctx.arc(esx, esy, eRad + 4, 0, Math.PI * 2);
    ctx.fill();

    // Moon icon (bright silver cratered disc)
    ctx.fillStyle = '#dce2f0';
    ctx.strokeStyle = '#6c768e';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(msx, msy, 5.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    // Labels for Earth & Moon
    ctx.font = 'bold 9.5px ui-monospace, Consolas, monospace';
    ctx.textAlign = 'center';
    ctx.fillStyle = '#7fc2ff';
    ctx.fillText('地球', esx, esy + 18);
    ctx.fillStyle = '#e2e6f5';
    ctx.fillText('月', msx, msy - 9);

    // YOU chevron rotated to camera forward in orbital plane + sight ray
    camera.getWorldDirection(this._fwd);
    const [fx, fz] = proj(this._fwd);
    const fLen = Math.hypot(fx, fz);
    const ang = fLen > 0.05 ? Math.atan2(fz, fx) : -Math.PI * 0.5;

    ctx.save();
    ctx.translate(psx, psy);
    ctx.rotate(ang);
    // Forward beam
    ctx.strokeStyle = 'rgba(255, 215, 110, 0.75)';
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(6, 0);
    ctx.lineTo(24, 0);
    ctx.stroke();
    // Bright gold YOU triangle
    ctx.fillStyle = '#ffd55a';
    ctx.strokeStyle = '#120d00';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(8, 0);
    ctx.lineTo(-5, 5.5);
    ctx.lineTo(-2.5, 0);
    ctx.lineTo(-5, -5.5);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    ctx.restore();

    ctx.fillStyle = '#ffe082';
    ctx.font = 'bold 9.5px ui-monospace, Consolas, monospace';
    ctx.textAlign = 'left';
    ctx.fillText('YOU', psx + 9, psy - 6);

    // Top & Bottom telemetry
    const dE = Math.max(absCam.length() - EARTH.radius, 0);
    const dM = Math.max(absCam.distanceTo(MOON.center) - MOON.radius, 0);
    ctx.font = 'bold 10px ui-monospace, Consolas, monospace';
    ctx.textAlign = 'left';
    ctx.fillStyle = '#8fd4ff';
    ctx.fillText('宇宙マップ (地球-月)', 7, 13);

    ctx.font = '9.5px ui-monospace, Consolas, monospace';
    ctx.fillStyle = '#7fc2ff';
    ctx.fillText(`地球 ${fmtKm(dE)}`, 7, S - 6);
    ctx.textAlign = 'right';
    ctx.fillStyle = '#e2e6f5';
    ctx.fillText(`月 ${fmtKm(dM)}`, S - 7, S - 6);
  }
}
