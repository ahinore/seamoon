import * as THREE from 'three';
import { buildTileGeometry, cubeToSphereDir, EARTH_BODY, type BodySurface } from './tileGeometry';
import { MOON_BODY } from './moonBody';
import { buildTileScatterBuffers, type ScatterTransfer } from './scatter';

/**
 * Tile-builder worker — offloads BOTH terrain geometry AND forest/rock
 * scatter generation off the main thread.
 *
 * When building Earth tiles at level >= 8 with veg enabled, scatter samples
 * elevation and slope by bilinearly interpolating the tile's already-computed
 * `aBiome` lattice (zero extra terrainHeight() calls!) and transfers the
 * flat instance matrices + colors back zero-copy.
 */

interface Req {
  seq: number;
  face: number;
  level: number;
  ix: number;
  iy: number;
  radius: number;
  res: number;
  body: 'earth' | 'moon';
  veg: boolean;
}

const BODIES: Record<string, BodySurface> = {
  earth: EARTH_BODY,
  moon: MOON_BODY,
};

interface WorkerScope {
  onmessage: ((e: MessageEvent) => void) | null;
  postMessage(msg: unknown, transfer?: Transferable[]): void;
}

const ctx = self as unknown as WorkerScope;
const _pA = new THREE.Vector3();
const _pB = new THREE.Vector3();

ctx.onmessage = (e: MessageEvent<Req>) => {
  const r = e.data;
  const body = BODIES[r.body] ?? EARTH_BODY;
  const built = buildTileGeometry(r.face, r.level, r.ix, r.iy, r.radius, r.res, body);
  const g = built.geometry;
  const pos = g.getAttribute('position').array as Float32Array;
  const nrm = g.getAttribute('normal').array as Float32Array;
  const cen = g.getAttribute('center').array as Float32Array;
  const grd = g.getAttribute('aGrid').array as Float32Array;
  const col = g.getAttribute('color').array as Float32Array;
  const bio = g.getAttribute('aBiome').array as Float32Array;
  const idx = g.getIndex()!.array as Uint32Array;
  const c = built.center;

  const transfers: Transferable[] = [
    pos.buffer, nrm.buffer, cen.buffer, grd.buffer, col.buffer, bio.buffer, idx.buffer,
  ];

  // Off-thread vegetation & rock scatter (reuses the tile's aBiome height+slope lattice!)
  let scatter: ScatterTransfer | undefined;
  if (r.veg && r.body === 'earth' && r.level >= 8) {
    const scale = 2 / (1 << r.level);
    const u0 = -1 + r.ix * scale;
    const v0 = -1 + r.iy * scale;
    cubeToSphereDir(r.face, u0, v0, _pA).multiplyScalar(r.radius);
    cubeToSphereDir(r.face, u0 + scale, v0, _pB).multiplyScalar(r.radius);
    const edgeM = _pA.distanceTo(_pB);

    const n = r.res;
    const nu = n + 2;
    const sampleSurface = (uNorm: number, vNorm: number): { h: number; slope: number } => {
      const fx = Math.min(Math.max(uNorm, 0), 1) * (n - 1);
      const fy = Math.min(Math.max(vNorm, 0), 1) * (n - 1);
      const ix0 = Math.min(Math.floor(fx), n - 2);
      const iy0 = Math.min(Math.floor(fy), n - 2);
      const tx = fx - ix0;
      const ty = fy - iy0;
      const k00 = ((iy0 + 1) * nu + (ix0 + 1)) * 4;
      const k10 = ((iy0 + 1) * nu + (ix0 + 2)) * 4;
      const k01 = ((iy0 + 2) * nu + (ix0 + 1)) * 4;
      const k11 = ((iy0 + 2) * nu + (ix0 + 2)) * 4;
      const h0 = bio[k00] + (bio[k10] - bio[k00]) * tx;
      const h1 = bio[k01] + (bio[k11] - bio[k01]) * tx;
      const s0 = bio[k00 + 1] + (bio[k10 + 1] - bio[k00 + 1]) * tx;
      const s1 = bio[k01 + 1] + (bio[k11 + 1] - bio[k01 + 1]) * tx;
      return {
        h: h0 + (h1 - h0) * ty,
        slope: s0 + (s1 - s0) * ty,
      };
    };

    scatter = buildTileScatterBuffers(
      r.face, r.level, r.ix, r.iy,
      c, edgeM,
      { res: r.res, sampleSurface },
    );
    transfers.push(
      scatter.pines.matrices.buffer,
      scatter.pines.colors.buffer,
      scatter.broadleaves.matrices.buffer,
      scatter.broadleaves.colors.buffer,
      scatter.rocks.matrices.buffer,
      scatter.rocks.colors.buffer,
    );
  }

  const resp: Resp = {
    seq: r.seq,
    position: pos, normal: nrm, center: cen, aGrid: grd, color: col, biome: bio, index: idx,
    centerAbs: [c.x, c.y, c.z],
    triangles: idx.length / 3,
    scatter,
  };
  ctx.postMessage(resp, transfers as unknown as Transferable[]);
};

interface Resp {
  seq: number;
  position: Float32Array;
  normal: Float32Array;
  center: Float32Array;
  aGrid: Float32Array;
  color: Float32Array;
  biome: Float32Array;
  index: Uint32Array;
  centerAbs: [number, number, number];
  triangles: number;
  scatter?: ScatterTransfer;
}
