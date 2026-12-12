import * as THREE from 'three';
import { hash3a, gradFbm3 } from './noise';
import { terrainHeight, terrainMoisture, terrainFeatures, SEED } from './terrain';
import { cubeToSphereDir } from './tileGeometry';

/**
 * Vegetation & rocks (Phase 10 M10.2, reworked for M12 "forest scatter").
 *
 * Design:
 *  - Scattering is per CAMERA-LEVEL tile (level >= minLevel). The set is
 *    derived purely from the tile's (face, level, ix, iy) — same input, same
 *    objects, on any machine, any thread, forever (deterministic-noise rule).
 *  - Placement lattice: a GLOBAL cube-face lattice of `cellM`-meter cells in
 *    face UV space. Every face carries exactly one lattice, shared by every
 *    LOD level, so a tree's position is a pure function of its global cell
 *    (gu, gv) and the face — never of the tile that happens to draw it.
 *    A tile only emits the global cells whose jittered uv falls inside its
 *    own [u0,u1) x [v0,v1) rectangle, so each tree belongs to EXACTLY ONE
 *    tile at ANY level: LOD splits re-partition the forest, they never
 *    regenerate it (no warping, no duplicates, no popping).
 *  - Density & LOD stratification: `cellM` defaults to 16 m for deep tiles
 *    (level >= 12) where individual trunks are visible. Coarser tiles
 *    (level 8..11) evaluate a power-of-2 STRIDE of the same global lattice
 *    (gu % stride === 0) so their cell count per tile stays capped near
 *    48x48 — a coarse tile therefore shows an exact SUBSET of the same
 *    forest, and finer levels grow trees in rather than swapping them.
 *  - Biome gate: the same moisture/temperature/slope rules terrainColor
 *    uses, plus a medium-scale clustering fbm so forests form organic groves
 *    and clearings instead of uniform speckles.
 *  - GPU instancing: the caller wraps the matrices into one InstancedMesh per
 *    species per tile, so even 1000+ objects cost 3 draw calls per tile.
 *
 * Precision: instance matrices are TILE-LOCAL (origin = tile center, meters,
 * |offset| <= tile edge/2) — the tile mesh position already carries the
 * absolute placement (same pattern as tile vertices). No large-magnitude
 * float32 anywhere.
 *
 * Height sampling uses spacing 0 (full detail): at every scatter level the
 * tile mesh's own spacing already keeps every terrain octave unfaded (the
 * finest wavelength is ~2.5 km vs <=620 m vertex spacing at L8), so full
 * detail matches the visible ground AND — critically — makes the height a
 * pure function of the direction, i.e. exactly LOD-invariant.
 */

/** Species ids stored in ScatterBucket order. */
const KIND_PINE = 0;
const KIND_BROADLEAF = 1;
const KIND_ROCK = 2;
const KIND_TOWER = 3;
const KIND_BLOCK = 4;

/** Default placement cell size (meters of face arc).
 *  22 m keeps forests lush while cutting total instance count by ~45% vs 16 m,
 *  and trees now ONLY grow inside true forest patches (`forest > 0.20`). */
const DEFAULT_CELL_M = 22;
const STRIDE_MAX_LEVEL = 14;
/** Cap on evaluated lattice cells per tile axis for coarse tiles (keeps worker builds < 5 ms). */
const MAX_CELLS_PER_AXIS = 36;
/** Instance world-size multipliers (geometry is ~1 unit tall). */
const TREE_M = 16;
const ROCK_M = 7;
/** Fallback planet radius when a caller passes a zero center. */
const PLANET_R = 6_371_000;

/**
 * Independent random streams. Every roll keys a DIFFERENT salt into the hash
 * (both as the z coordinate and into the seed) so no two rolls can alias —
 * this is the fix for the old bug where `r0b` and `r1` hashed identical
 * inputs and trees got correlated jitter/scale.
 */
const SALT = {
  uJit: 1,
  vJit: 2,
  scale: 3,
  scaleY: 4,
  yaw: 5,
  tilt: 6,
  kind: 7,
  colorR: 8,
  colorG: 9,
  colorB: 10,
  density: 11,
  /** Coastal/shoreline boulder roll + species accent variation. */
  aux: 12,
} as const;

/** Deterministic [0,1) roll for global lattice cell (gu,gv) on `face`. */
const roll = (gu: number, gv: number, face: number, salt: number): number =>
  hash3a(gu, gv, face * 997 + salt * 17, SEED + salt * 7919);

const clamp01 = (x: number): number => (x < 0 ? 0 : x > 1 ? 1 : x);
const smoothstep01 = (e0: number, e1: number, x: number): number => {
  const t = clamp01((x - e0) / (e1 - e0));
  return t * t * (3 - 2 * t);
};

export interface SurfaceSample {
  h: number;
  slope: number;
  moisture?: number;
  river?: number;
  canyon?: number;
  urban?: number;
  forest?: number;
}

export interface ScatterOptions {
  /** Min quadtree level at which scattering appears. */
  minLevel?: number;
  /** Placement cell size in meters. */
  cellM?: number;
  /** Tile vertex-grid resolution (kept for API compatibility). */
  res?: number;
  /** Worker-friendly bilinear sampler over the tile's aBiome + aFeature lattice. */
  sampleSurface?: (uNorm: number, vNorm: number) => SurfaceSample;
}

/** Flat, transferable instance buffer for one species. */
export interface ScatterBucket {
  /** count * 16 column-major instance matrices. */
  matrices: Float32Array;
  /** count * 3 linear-RGB per-instance tints. */
  colors: Float32Array;
  count: number;
}

/** One tile's scatter, split by species & city buildings, ready for postMessage transfer. */
export interface ScatterTransfer {
  pines: ScatterBucket;
  broadleaves: ScatterBucket;
  rocks: ScatterBucket;
  towers: ScatterBucket;
  blocks: ScatterBucket;
}

/** Backward-compatible result shape consumed by cubeSphereLod.ts today. */
export interface ScatterResult {
  trees: THREE.Matrix4[];
  rocks: THREE.Matrix4[];
  pines?: ScatterBucket;
  broadleaves?: ScatterBucket;
  rockBucket?: ScatterBucket;
}

const _up = new THREE.Vector3(0, 1, 0);
const _n = new THREE.Vector3();
const _pU = new THREE.Vector3();
const _pV = new THREE.Vector3();
const _t1 = new THREE.Vector3();
const _t2 = new THREE.Vector3();
const _axis = new THREE.Vector3();
const _pos = new THREE.Vector3();
const _scl = new THREE.Vector3();
const _q = new THREE.Quaternion();
const _qYaw = new THREE.Quaternion();
const _qOut = new THREE.Quaternion();

interface Placed {
  kind: number;
  matrix: THREE.Matrix4;
  color: [number, number, number];
}

/**
 * Deterministic scatter for one tile, in TILE-LOCAL space
 * (+x/+y/+z = world axes, origin = tile center, meters). The tile mesh's
 * local frame is world-axis aligned, so the instance ground point is
 * `dir*(R+h) - center` — the same expression tileGeometry uses for vertices.
 */
function computeScatter(
  face: number, level: number, ix: number, iy: number,
  center: THREE.Vector3,
  edgeM: number,
  opts: ScatterOptions,
): Placed[] {
  const minLevel = opts.minLevel ?? 11;
  const cellM = opts.cellM ?? DEFAULT_CELL_M;
  const out: Placed[] = [];
  const R = center.length() > 0 ? center.length() : PLANET_R;
  if (level < minLevel || edgeM <= 0 || cellM <= 0) return out;

  // ---- exact tile uv bounds (identical math to tileGeometry) ----
  const scale = 2 / (1 << level);
  const u0 = -1 + ix * scale;
  const u1 = u0 + scale;
  const v0 = -1 + iy * scale;
  const v1 = v0 + scale;

  // ---- one global lattice per face ----
  const faceArcM = (Math.PI * 0.5) * R;
  const nGlobal = Math.max(1, Math.round(faceArcM / cellM));
  const clampCell = (c: number): number => Math.min(Math.max(c, 0), nGlobal - 1);
  // Overlapping global cell range (one cell of padding so a jittered tree from
  // the neighbouring cell can still land inside this tile).
  const guMin = clampCell(Math.floor(((u0 + 1) * 0.5) * nGlobal) - 1);
  const guMax = clampCell(Math.ceil(((u1 + 1) * 0.5) * nGlobal));
  const gvMin = clampCell(Math.floor(((v0 + 1) * 0.5) * nGlobal) - 1);
  const gvMax = clampCell(Math.ceil(((v1 + 1) * 0.5) * nGlobal));

  // ---- LOD stratification (coarse levels only) ----
  // Cells across one tile edge: identical for every tile at a given level, so
  // the stride can never differ between neighbours (no density seams).
  const levelSpan = Math.ceil(nGlobal / (1 << level));
  let stride = 1;
  if (level < STRIDE_MAX_LEVEL && levelSpan > MAX_CELLS_PER_AXIS) {
    stride = 1 << Math.ceil(Math.log2(levelSpan / MAX_CELLS_PER_AXIS));
  }

  const du = 2 / nGlobal; // one lattice cell in uv space
  const sampler = opts.sampleSurface;

  for (let gv = gvMin; gv <= gvMax; gv++) {
    if (gv % stride !== 0) continue;
    for (let gu = guMin; gu <= guMax; gu++) {
      if (gu % stride !== 0) continue;

      // Jittered uv strictly inside the cell (0.1..0.9).
      const u = -1 + 2 * ((gu + 0.1 + 0.8 * roll(gu, gv, face, SALT.uJit)) / nGlobal);
      const v = -1 + 2 * ((gv + 0.1 + 0.8 * roll(gu, gv, face, SALT.vJit)) / nGlobal);
      // Ownership test: exactly one tile at any level accepts this tree.
      if (u < u0 || u >= u1 || v < v0 || v >= v1) continue;

      cubeToSphereDir(face, u, v, _n);

      let h: number;
      let slope: number;
      let m: number;
      let riverF: number;
      let canyonF: number;
      let urbanF: number;
      let forestF: number;
      if (sampler) {
        const s = sampler(clamp01((u - u0) / scale), clamp01((v - v0) / scale));
        h = s.h;
        slope = s.slope;
        if (h <= 0.5) continue;
        m = s.moisture ?? terrainMoisture(_n.x, _n.y, _n.z);
        if (s.forest !== undefined && s.urban !== undefined && s.river !== undefined && s.canyon !== undefined) {
          riverF = s.river;
          canyonF = s.canyon;
          urbanF = s.urban;
          forestF = s.forest;
        } else {
          const ft = terrainFeatures(_n.x, _n.y, _n.z, h, slope, m);
          riverF = ft.river; canyonF = ft.canyon; urbanF = ft.urban; forestF = ft.forest;
        }
      } else {
        h = terrainHeight(_n.x, _n.y, _n.z, 0);
        if (h <= 0.5) continue;
        cubeToSphereDir(face, u + du, v, _pU);
        cubeToSphereDir(face, u, v + du, _pV);
        const hU = terrainHeight(_pU.x, _pU.y, _pU.z, 0);
        const hV = terrainHeight(_pV.x, _pV.y, _pV.z, 0);
        slope = Math.min((Math.abs(hU - h) + Math.abs(hV - h)) / (2 * cellM), 1);
        m = terrainMoisture(_n.x, _n.y, _n.z);
        const ft = terrainFeatures(_n.x, _n.y, _n.z, h, slope, m);
        riverF = ft.river; canyonF = ft.canyon; urbanF = ft.urban; forestF = ft.forest;
      }
      if (h <= 0.5) continue;

      const latRad = Math.asin(Math.min(Math.max(_n.y, -1), 1));
      const temp =
        Math.pow(Math.abs(latRad) / (Math.PI / 2), 1.35) * (3400 / 3000) +
        h / 6000 * 0.55 -
        m * 0.06;
      const snowH = 3400 - temp * 3000;
      if (h > snowH) continue;

      const rocky = h > snowH * 0.72 || slope > 0.52 || canyonF > 0.45;
      const wet = clamp01((m + 0.25) / 0.6);
      const cold = clamp01((temp - 0.25) / 0.55);

      const rDensity = roll(gu, gv, face, SALT.density);
      const rKind = roll(gu, gv, face, SALT.kind);
      const rAux = roll(gu, gv, face, SALT.aux);
      const rScale = roll(gu, gv, face, SALT.scale);
      const rScaleY = roll(gu, gv, face, SALT.scaleY);
      const rYaw = roll(gu, gv, face, SALT.yaw);
      const rTilt = roll(gu, gv, face, SALT.tilt);

      // ---- 1. Procedural 3D City Buildings (aligned to local orthogonal street grid!) ----
      if (urbanF > 0.16 && riverF < 0.25 && canyonF < 0.20 && slope < 0.18) {
        // Leave broad avenues along every 4th lattice cell + green parks in mid/outer districts
        if ((gu % 4 === 0) || (gv % 4 === 0)) continue;
        if (urbanF < 0.72 && rAux > 0.82) continue;
        const bldgProb = smoothstep01(0.16, 0.60, urbanF) * 0.72;
        if (rDensity < bldgProb) {
          // Concentrate skyscrapers strictly in compact downtown cores so skyline tapers naturally
          const isTower = urbanF > 0.66 && rKind < smoothstep01(0.64, 0.94, urbanF) * 0.46;
          const kind = isTower ? KIND_TOWER : KIND_BLOCK;

          // Align building orthogonally to local East/North on the sphere (0/90/180/270 deg)
          _q.setFromUnitVectors(_up, _n);
          const q90 = Math.floor(rYaw * 4) * (Math.PI * 0.5);
          _qYaw.setFromAxisAngle(_up, q90);
          _qOut.copy(_q).multiply(_qYaw);

          const r = R + h;
          _pos.set(_n.x * r - center.x, _n.y * r - center.y, _n.z * r - center.z);

          let sx: number, sy: number, sz: number;
          const landmark = isTower && rAux > 0.94;
          if (isTower) {
            const coreBoost = smoothstep01(0.66, 0.95, urbanF);
            sx = 15 + 13 * rScale;
            sz = 15 + 13 * rAux;
            // 50..195 m glass towers; downtown core pushes toward the tall end.
            sy = 50 + 145 * Math.pow(rScaleY, 1.55) * (0.45 + 0.55 * coreBoost);
            if (landmark) {
              // Occasional slender landmark tower with its aviation spire.
              sx *= 0.80;
              sz *= 0.80;
              sy = Math.min(sy * 1.22, 195);
            }
          } else {
            sx = 12 + 11 * rScale;
            sz = 11 + 10 * rAux;
            // 8..34 m mid/low-rise blocks.
            sy = 8 + 26 * Math.pow(rScaleY, 1.2) * (0.40 + 0.60 * smoothstep01(0.16, 0.70, urbanF));
          }
          _scl.set(sx, sy, sz);

          // Realistic architectural facade palette: cool blue glass / brushed
          // steel / dark charcoal curtain walls for towers, and warm limestone,
          // pale concrete, muted terracotta brick or dark slate for blocks.
          const cR = roll(gu, gv, face, SALT.colorR);
          const cG = roll(gu, gv, face, SALT.colorG);
          let br: number, bg: number, bb: number;
          if (isTower) {
            const t = 0.60 + 0.50 * cR;
            if (cG < 0.30) {
              // Cool blue-green glass curtain wall
              br = t * 0.84; bg = t * 0.94; bb = t * 1.12;
            } else if (cG < 0.70) {
              // Silver / brushed-steel clad
              br = t * 0.98; bg = t * 1.00; bb = t * 1.03;
            } else {
              // Dark charcoal / smoked glass
              br = t * 0.66; bg = t * 0.71; bb = t * 0.78;
            }
          } else {
            const tone = 0.70 + 0.40 * cR;
            if (cG < 0.22) {
              // warm limestone / sandstone
              br = tone * 1.14; bg = tone * 1.02; bb = tone * 0.84;
            } else if (cG < 0.44) {
              // pale concrete
              br = tone * 1.00; bg = tone * 1.01; bb = tone * 0.98;
            } else if (cG < 0.62) {
              // muted terracotta / red brick
              br = tone * 1.10; bg = tone * 0.80; bb = tone * 0.68;
            } else if (cG < 0.78) {
              // dark slate / brownstone
              br = tone * 0.72; bg = tone * 0.76; bb = tone * 0.80;
            } else {
              // warm ochre render / stucco
              br = tone * 1.06; bg = tone * 0.94; bb = tone * 0.76;
            }
          }
          out.push({
            kind,
            matrix: new THREE.Matrix4().compose(_pos, _qOut, _scl),
            color: [br, bg, bb],
          });
        }
        continue;
      }

      // Keep river channels completely clear of trees & boulders
      if (riverF > 0.25) continue;

      const tintOf = (kind: number): [number, number, number] => {
        const cR = roll(gu, gv, face, SALT.colorR);
        const cG = roll(gu, gv, face, SALT.colorG);
        const cB = roll(gu, gv, face, SALT.colorB);
        let tr = 0.74 + 0.46 * cR;
        let tg = 0.74 + 0.46 * cG;
        let tb = 0.74 + 0.46 * cB;
        if (kind === KIND_PINE) {
          const spruce = roll(gu, gv, face, SALT.aux);
          tr *= 0.84 + 0.18 * (1 - spruce);
          tg *= 0.90 + 0.18 * spruce;
          tb *= 0.98 + 0.24 * spruce;
          tg *= 0.94 + 0.12 * wet;
        } else if (kind === KIND_BROADLEAF) {
          if (rAux < 0.13) {
            // ~13% of broadleaves carry a subtle warm birch / autumn-ochre cast
            tr *= 1.22; tg *= 1.04; tb *= 0.74;
          } else {
            tr *= 1.00 + 0.18 * cG;
            tg *= 1.02 + 0.16 * cR;
            tb *= 0.82 + 0.16 * cB;
            tg *= 0.92 + 0.18 * wet;
          }
        } else {
          // boulders: realistic correlated granite / slate / warm canyon stone (never pink!)
          const stone = 0.72 + 0.44 * cR;
          const warm = (cG - 0.5) * 0.08 + canyonF * 0.14;
          tr = stone * (1.02 + warm);
          tg = stone * (1.00 + warm * 0.35);
          tb = stone * (0.95 - warm * 0.85);
        }
        tr *= 1 - 0.12 * cold;
        tg *= 1 - 0.08 * cold;
        const cc = (x: number): number => Math.min(Math.max(x, 0.6), 1.35);
        return [cc(tr), cc(tg), cc(tb)];
      };

      const emit = (kind: number, tint: [number, number, number]): void => {
        _qYaw.setFromAxisAngle(_up, 2 * Math.PI * rYaw);
        _q.setFromUnitVectors(_up, _n);
        _axis.set(1, 0, 0);
        if (Math.abs(_n.x) > 0.9) _axis.set(0, 1, 0);
        _t1.crossVectors(_axis, _n).normalize();
        _t2.crossVectors(_n, _t1).normalize();
        const tdir = 2 * Math.PI * ((rTilt * 7.13) % 1);
        _axis.copy(_t1).multiplyScalar(Math.cos(tdir)).addScaledVector(_t2, Math.sin(tdir)).normalize();
        _qOut.setFromAxisAngle(_axis, (rTilt - 0.5) * 2 * (4 * Math.PI / 180));
        _qOut.multiply(_q).multiply(_qYaw);

        const r = R + h;
        _pos.set(_n.x * r - center.x, _n.y * r - center.y, _n.z * r - center.z);

        let s: number;
        let sy: number;
        if (kind === KIND_ROCK) {
          s = (0.55 + 0.75 * rScale) * ROCK_M;
          sy = s * (0.70 + 0.50 * rScaleY);
        } else {
          s = (0.80 + 0.75 * rScale) * TREE_M;
          sy = s * (0.98 + 0.14 * rScaleY);
        }
        _scl.set(s, sy, s);
        out.push({
          kind,
          matrix: new THREE.Matrix4().compose(_pos, _qOut, _scl),
          color: tint,
        });
      };

      if (rocky) {
        // Sparse alpine scree & canyon talus boulders
        const rockP = 0.10 + 0.08 * canyonF;
        if (rDensity < rockP) emit(KIND_ROCK, tintOf(KIND_ROCK));
        continue;
      }

      // Coastal rocky shoreline boulders
      if (h >= 0.8 && h < 12 && slope > 0.22 && rAux < 0.20) {
        emit(KIND_ROCK, tintOf(KIND_ROCK));
        continue;
      }

      if (h < 4.0) continue;

      // ---- 2. STRICT FOREST-ONLY TREES (zero trees in open meadows, plains, deserts, or cities!) ----
      // Trees ONLY spawn where the shared terrain forest mask is genuinely forested (> 0.20).
      if (forestF > 0.20) {
        const forestProb = smoothstep01(0.20, 0.78, forestF) * 0.76;
        if (rDensity < forestProb) {
          const alt = clamp01(h / (snowH * 0.72 + 1));
          const pineBias = clamp01(0.35 + 0.45 * cold + 0.20 * alt - 0.10 * wet);
          const kind = rKind < pineBias ? KIND_PINE : KIND_BROADLEAF;
          emit(kind, tintOf(kind));
        } else if (rDensity < forestProb + 0.02) {
          emit(KIND_ROCK, tintOf(KIND_ROCK));
        }
      } else if (rDensity < 0.015) {
        // Rare isolated boulder in open meadows / plateaus
        emit(KIND_ROCK, tintOf(KIND_ROCK));
      }
    }
  }
  return out;
}

function allocBucket(count: number): ScatterBucket {
  return {
    matrices: new Float32Array(count * 16),
    colors: new Float32Array(count * 3),
    count,
  };
}

/** Split placed instances into per-species & building flat buffers. */
function makeBuckets(placed: Placed[]): ScatterTransfer {
  let np = 0, nb = 0, nr = 0, nt = 0, nk = 0;
  for (const p of placed) {
    if (p.kind === KIND_PINE) np++;
    else if (p.kind === KIND_BROADLEAF) nb++;
    else if (p.kind === KIND_ROCK) nr++;
    else if (p.kind === KIND_TOWER) nt++;
    else nk++;
  }
  const pines = allocBucket(np);
  const broadleaves = allocBucket(nb);
  const rocks = allocBucket(nr);
  const towers = allocBucket(nt);
  const blocks = allocBucket(nk);
  let ip = 0, ib = 0, ir = 0, it = 0, ik = 0;
  for (const p of placed) {
    let bucket: ScatterBucket;
    let idx: number;
    if (p.kind === KIND_PINE) { bucket = pines; idx = ip++; }
    else if (p.kind === KIND_BROADLEAF) { bucket = broadleaves; idx = ib++; }
    else if (p.kind === KIND_ROCK) { bucket = rocks; idx = ir++; }
    else if (p.kind === KIND_TOWER) { bucket = towers; idx = it++; }
    else { bucket = blocks; idx = ik++; }
    const e = p.matrix.elements;
    const mo = idx * 16;
    for (let k = 0; k < 16; k++) bucket.matrices[mo + k] = e[k];
    bucket.colors[idx * 3] = p.color[0];
    bucket.colors[idx * 3 + 1] = p.color[1];
    bucket.colors[idx * 3 + 2] = p.color[2];
  }
  return { pines, broadleaves, rocks, towers, blocks };
}

/**
 * Deterministic scatter for one tile, in TILE-LOCAL space.
 *
 * @param tangentU tangentV kept for backward compatibility with the previous
 *   signature (placement is now driven by the face uv lattice, not a tangent
 *   offset basis — the old basis math shifted forests by half a tile and
 *   warped them across LOD splits).
 * @param edgeM tile edge length in meters.
 */
export function buildTileScatter(
  face: number, level: number, ix: number, iy: number,
  center: THREE.Vector3,
  tangentU: THREE.Vector3, tangentV: THREE.Vector3,
  edgeM: number,
  opts: ScatterOptions = {},
): ScatterResult {
  void tangentU;
  void tangentV;
  const placed = computeScatter(face, level, ix, iy, center, edgeM, opts);
  const trees: THREE.Matrix4[] = [];
  const rocks: THREE.Matrix4[] = [];
  for (const p of placed) {
    if (p.kind === KIND_ROCK) rocks.push(p.matrix);
    else trees.push(p.matrix);
  }
  const buckets = makeBuckets(placed);
  return {
    trees,
    rocks,
    pines: buckets.pines,
    broadleaves: buckets.broadleaves,
    rockBucket: buckets.rocks,
  };
}

/**
 * Worker-friendly variant: same deterministic forest, returned as flat typed
 * arrays (no THREE objects) so a worker can build it off the main thread and
 * transfer the buffers with zero copies.
 */
export function buildTileScatterBuffers(
  face: number, level: number, ix: number, iy: number,
  center: THREE.Vector3,
  edgeM: number,
  opts: ScatterOptions = {},
): ScatterTransfer {
  return makeBuckets(computeScatter(face, level, ix, iy, center, edgeM, opts));
}

// ---------------------------------------------------------------------------
// Procedural geometries
// ---------------------------------------------------------------------------

/**
 * Writes aCol + aHeightNorm onto a non-indexed geometry. `topY` maps vertex y
 * to aHeightNorm (0 at the ground base, 1 at the crown tip).
 */
function setVegAttrs(
  geo: THREE.BufferGeometry,
  colorOf: (x: number, y: number, z: number) => [number, number, number],
  topY: number,
  foliage = false,
): void {
  const p = geo.getAttribute('position') as THREE.BufferAttribute;
  const n = p.count;
  const col = new Float32Array(n * 3);
  const hn = new Float32Array(n);
  const fo = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const x = p.getX(i);
    const y = p.getY(i);
    const z = p.getZ(i);
    const c = colorOf(x, y, z);
    col[i * 3] = c[0];
    col[i * 3 + 1] = c[1];
    col[i * 3 + 2] = c[2];
    hn[i] = topY > 0 ? clamp01(y / topY) : 0;
    fo[i] = foliage ? 1 : 0;
  }
  geo.setAttribute('aCol', new THREE.BufferAttribute(col, 3));
  geo.setAttribute('aHeightNorm', new THREE.BufferAttribute(hn, 1));
  // 1 = leaf canopy (gets subsurface translucency + self-AO), 0 = trunk / bark.
  geo.setAttribute('aFoliage', new THREE.BufferAttribute(fo, 1));
}

/** toNonIndexed without the "already non-indexed" warning (polyhedra are). */
function nonIndexed(g: THREE.BufferGeometry): THREE.BufferGeometry {
  return g.index ? g.toNonIndexed() : g;
}

/** Concatenate non-indexed parts (position/normal/aCol/aHeightNorm/aFoliage). */
function mergeParts(parts: THREE.BufferGeometry[]): THREE.BufferGeometry {
  let total = 0;
  for (const g of parts) total += (g.getAttribute('position') as THREE.BufferAttribute).count;
  const pos = new Float32Array(total * 3);
  const nrm = new Float32Array(total * 3);
  const col = new Float32Array(total * 3);
  const hn = new Float32Array(total);
  const fo = new Float32Array(total);
  let o3 = 0;
  let o1 = 0;
  for (const g of parts) {
    const p = g.getAttribute('position') as THREE.BufferAttribute;
    const n = p.count;
    pos.set(p.array as Float32Array, o3);
    nrm.set((g.getAttribute('normal') as THREE.BufferAttribute).array as Float32Array, o3);
    col.set((g.getAttribute('aCol') as THREE.BufferAttribute).array as Float32Array, o3);
    hn.set((g.getAttribute('aHeightNorm') as THREE.BufferAttribute).array as Float32Array, o1);
    const fa = g.getAttribute('aFoliage') as THREE.BufferAttribute | undefined;
    if (fa) fo.set(fa.array as Float32Array, o1);
    o3 += n * 3;
    o1 += n;
  }
  const outGeo = new THREE.BufferGeometry();
  outGeo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  outGeo.setAttribute('normal', new THREE.BufferAttribute(nrm, 3));
  outGeo.setAttribute('aCol', new THREE.BufferAttribute(col, 3));
  outGeo.setAttribute('aHeightNorm', new THREE.BufferAttribute(hn, 1));
  outGeo.setAttribute('aFoliage', new THREE.BufferAttribute(fo, 1));
  outGeo.computeBoundingSphere();
  for (const g of parts) g.dispose();
  return outGeo;
}

/**
 * AAA conifer: slender dark-bark trunk + 4 staggered, irregular swept-down
 * bough tiers (widest drooping skirt at the bottom, slender spire tip at the
 * top), with a strong internal vertical AO ramp in aCol — deep forest shadow
 * under each tier, muted sunlit conifer needle tips on the outer/upper boughs.
 * Height ~1 unit; instance matrices scale to ~13..28 m. 64 tris.
 */
export function makePineGeometry(): THREE.BufferGeometry {
  const TOP = 1.0;
  const parts: THREE.BufferGeometry[] = [];

  // Slender 6-sided bark trunk, rooted -0.16 below y=0 so trunks never float on steep slopes!
  const trunk = new THREE.CylinderGeometry(0.032, 0.098, 0.66, 6, 1, false).toNonIndexed();
  trunk.translate(0, 0.19, 0);
  trunk.computeVertexNormals();
  setVegAttrs(trunk, (_x, y) => {
    const k = 0.55 + 0.45 * clamp01(y / 0.50); // dark rooted base
    return [0.082 * k, 0.052 * k, 0.038 * k];
  }, TOP);
  parts.push(trunk);

  // 4 staggered tiers: yBase, height, radius, shade (0 = lowest/darkest tier).
  const tiers: Array<[number, number, number, number]> = [
    [0.17, 0.54, 0.42, 0.00],
    [0.34, 0.47, 0.33, 0.34],
    [0.52, 0.40, 0.23, 0.68],
    [0.68, 0.30, 0.13, 1.00],
  ];
  const SEG = 10;
  for (let ti = 0; ti < tiers.length; ti++) {
    const [yb, hgt, rad, shade] = tiers[ti];
    // openEnded: no interior cap to z-fight inside the canopy
    const cone = new THREE.ConeGeometry(rad, hgt, SEG, 1, true).toNonIndexed();
    const p = cone.getAttribute('position') as THREE.BufferAttribute;
    for (let i = 0; i < p.count; i++) {
      const x = p.getX(i);
      const y = p.getY(i);
      const z = p.getZ(i);
      const ang = Math.atan2(z, x);
      const hs = Math.round(ang * 977);
      const t = clamp01((y + hgt * 0.5) / hgt); // 0 = base rim, 1 = spire tip
      // Deterministic radial spread per angular step. Keyed on the angle (not
      // the vertex index) so shared corners move together and the tier stays
      // watertight.
      const j = 0.76 + 0.46 * hash3a(hs, ti * 37, 3, SEED + 2200);
      // Swept-down bough droop: the outer rim hangs below the tier base by a
      // per-branch random amount while the spire tip stays clean, so each
      // tier reads as organic layered boughs instead of a smooth cone.
      const d0 = (1 - t) * (1 - t) * hgt * (0.22 + 0.42 * hash3a(hs, ti * 53, 7, SEED + 2210));
      const droop = Math.min(d0, yb * 0.85); // never punch through the ground
      // Ragged vertical perturbation per tier: uneven bough heights around the
      // rim (zero at the tip so the spire stays crisp).
      const yJ = (1 - t) * hgt * 0.11 * (hash3a(hs, ti * 91, 5, SEED + 2220) - 0.5);
      p.setXYZ(i, x * j, y - droop + yJ, z * j);
    }
    cone.translate(0, yb + hgt * 0.5, 0);
    cone.computeVertexNormals();
    // Smooth canopy normals: blend flat facet normal 72% toward outward radial-up direction
    // so conifers read as lush organic layered boughs instead of faceted low-poly cones!
    {
      const np = cone.getAttribute('normal') as THREE.BufferAttribute;
      const cy = yb + hgt * 0.28;
      for (let i = 0; i < p.count; i++) {
        const vx = p.getX(i), vy = p.getY(i) - cy, vz = p.getZ(i);
        const rLen = Math.hypot(vx, vy * 0.65, vz) || 1;
        const sx = vx / rLen, sy = (vy * 0.65 + 0.22 * rLen) / rLen, sz = vz / rLen;
        const nx = np.getX(i) * 0.28 + sx * 0.72;
        const ny = np.getY(i) * 0.28 + sy * 0.72;
        const nz = np.getZ(i) * 0.28 + sz * 0.72;
        const nl = Math.hypot(nx, ny, nz) || 1;
        np.setXYZ(i, nx / nl, ny / nl, nz / nl);
      }
    }
    setVegAttrs(cone, (_x, y) => {
      const t = clamp01((y - yb) / hgt);
      const lit = (0.40 + 0.60 * t) * (0.66 + 0.34 * shade);
      const blue = 0.20 + 0.80 * t; // tips lean slightly blue-green (spruce)
      return [
        0.078 * lit * (1.0 - 0.10 * blue),
        0.152 * lit,
        0.070 * lit * (1.0 + 0.18 * blue),
      ];
    }, TOP, true);
    parts.push(cone);
  }
  return mergeParts(parts);
}

/**
 * Lean 7-sided leaf clump (14 tris): a squashed, radially jittered bipyramid
 * with a sharp equator ring. Cheap enough that a whole broadleaf crown costs
 * 56 tris, yet the ring + apex reads as a rounded foliage lobe once the crown
 * normals are smoothed.
 */
function makeLeafLobe(seed: number): THREE.BufferGeometry {
  const SEG = 7;
  const ring: Array<[number, number, number]> = [];
  for (let k = 0; k < SEG; k++) {
    const a = (k / SEG) * Math.PI * 2;
    const r = 1.0 + 0.34 * (hash3a(k, 11, seed, SEED + 2310) - 0.5);
    const y = 0.22 * (hash3a(k, 23, seed, SEED + 2320) - 0.5);
    ring.push([Math.cos(a) * r, y, Math.sin(a) * r]);
  }
  const apex: [number, number, number] = [0, 0.88, 0];
  const nadir: [number, number, number] = [0, -0.94, 0];
  const verts: number[] = [];
  for (let k = 0; k < SEG; k++) {
    const a = ring[k];
    const b = ring[(k + 1) % SEG];
    verts.push(a[0], a[1], a[2], apex[0], apex[1], apex[2], b[0], b[1], b[2]);
    verts.push(a[0], a[1], a[2], b[0], b[1], b[2], nadir[0], nadir[1], nadir[2]);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(verts), 3));
  g.computeVertexNormals();
  return g;
}

/**
 * AAA broadleaf: dark bark trunk + 4 overlapping, slightly asymmetric foliage
 * lobes (lower wide boughs + domed sunlit crown). Canopy aCol carries a rich
 * AO gradient: deep shaded interior/underside to muted sunlit green crown.
 * 76 tris.
 */
export function makeBroadleafGeometry(): THREE.BufferGeometry {
  const TOP = 1.02;
  const parts: THREE.BufferGeometry[] = [];

  // Rooted -0.16 below y=0 so trunks stay firmly grounded on steep hillsides
  const trunk = new THREE.CylinderGeometry(0.050, 0.128, 0.62, 5, 1, false).toNonIndexed();
  trunk.translate(0, 0.17, 0);
  trunk.computeVertexNormals();
  setVegAttrs(trunk, (_x, y) => {
    const k = 0.55 + 0.45 * clamp01(y / 0.46);
    return [0.086 * k, 0.056 * k, 0.038 * k];
  }, TOP);
  parts.push(trunk);

  // 4 clustered irregular lobes: x, y, z, radius, squashY, squashXZ, yaw.
  const lobes: Array<[number, number, number, number, number, number, number]> = [
    [0.00, 0.62, 0.00, 0.40, 0.88, 1.06, 0.35],
    [0.25, 0.70, 0.10, 0.30, 0.94, 0.92, 1.15],
    [-0.23, 0.66, -0.12, 0.29, 0.90, 1.00, 2.05],
    [0.03, 0.89, -0.03, 0.25, 1.00, 0.90, 3.20],
  ];
  for (let bi = 0; bi < lobes.length; bi++) {
    const [bx, by, bz, br, sy, sxz, yaw] = lobes[bi];
    const g = makeLeafLobe(bi);
    g.rotateY(yaw);
    g.scale(br * sxz, br * sy, br * sxz);
    g.translate(bx, by, bz);
    const p = g.getAttribute('position') as THREE.BufferAttribute;
    // AAA foliage normal smoothing: replace faceted low-poly normals with
    // smooth spherical crown normals (outward from the whole-crown center +
    // local lobe direction) so the crown shades as one lush leaf volume.
    {
      const np = g.getAttribute('normal') as THREE.BufferAttribute;
      for (let i = 0; i < p.count; i++) {
        const cx = p.getX(i), cy = p.getY(i) - 0.68, cz = p.getZ(i);
        const cLen = Math.hypot(cx, cy, cz) || 1;
        const lx = p.getX(i) - bx, ly = p.getY(i) - by, lz = p.getZ(i) - bz;
        const lLen = Math.hypot(lx, ly, lz) || 1;
        const nx = (cx / cLen) * 0.68 + (lx / lLen) * 0.22 + np.getX(i) * 0.10;
        const ny = (cy / cLen) * 0.68 + (ly / lLen) * 0.22 + np.getY(i) * 0.10;
        const nz = (cz / cLen) * 0.68 + (lz / lLen) * 0.22 + np.getZ(i) * 0.10;
        const nl = Math.hypot(nx, ny, nz) || 1;
        np.setXYZ(i, nx / nl, ny / nl, nz / nl);
      }
    }
    setVegAttrs(g, (_x, y) => {
      const t = smoothstep01(0.30, 1.00, y);
      const k = 0.42 + 0.64 * t; // deep shaded underside -> muted sunlit crown
      return [0.092 * k, 0.198 * k, 0.066 * k];
    }, TOP, true);
    parts.push(g);
  }
  return mergeParts(parts);
}

/**
 * AAA boulder: crisp flat-shaded icosahedron (detail 2) with deterministic
 * radial jitter + planar strata cuts that slice off convex chunks, strata
 * color banding in aCol, warm grey granite with a mossy greenish tint on the
 * upper facets (y > 0.55). Grounded (y >= 0) with aHeightNorm in [0, 1].
 */
export function makeRockGeometry(): THREE.BufferGeometry {
  const g = nonIndexed(new THREE.IcosahedronGeometry(0.55, 2));
  const p = g.getAttribute('position') as THREE.BufferAttribute;
  const n = p.count;

  // Planar cuts (normal + offset): every vertex outside the half-space is
  // projected back onto the plane, so the boulder grows crisp craggy facets.
  const planes: Array<[number, number, number, number]> = [
    [0.62, 0.52, 0.58, 0.44],
    [-0.72, 0.26, 0.64, 0.42],
    [0.16, -0.86, 0.48, 0.40],
    [-0.36, -0.42, -0.84, 0.43],
    [0.30, 0.88, -0.36, 0.46],
  ];
  for (const pl of planes) {
    const inv = 1 / Math.hypot(pl[0], pl[1], pl[2]);
    pl[0] *= inv;
    pl[1] *= inv;
    pl[2] *= inv;
  }

  const ys = new Float32Array(n);
  let yMin = Infinity;
  let yMax = -Infinity;
  for (let i = 0; i < n; i++) {
    const x = p.getX(i);
    const y = p.getY(i);
    const z = p.getZ(i);
    const j = 0.80 + 0.40 * hash3a(
      Math.round(x * 397), Math.round(y * 397), Math.round(z * 397), SEED + 9100,
    );
    let vx = x * j;
    let vy = y * j;
    let vz = z * j;
    for (const [nx, ny, nz, d] of planes) {
      const dp = vx * nx + vy * ny + vz * nz;
      if (dp > d) {
        const e = dp - d;
        vx -= nx * e;
        vy -= ny * e;
        vz -= nz * e;
      }
    }
    vy *= 0.88; // settle: boulders are wider than they are tall
    p.setXYZ(i, vx, vy, vz);
    ys[i] = vy;
    if (vy < yMin) yMin = vy;
    if (vy > yMax) yMax = vy;
  }

  // Ground contact: aHeightNorm 0 at the lowest facet, 1 at the top.
  const span = Math.max(yMax - yMin, 1e-6);
  const hn = new Float32Array(n);
  for (let i = 0; i < n; i++) hn[i] = clamp01((ys[i] - yMin) / span);
  g.translate(0, -yMin, 0);
  g.setAttribute('aHeightNorm', new THREE.BufferAttribute(hn, 1));
  g.computeVertexNormals(); // non-indexed -> crisp per-face normals

  const nAttr = g.getAttribute('normal') as THREE.BufferAttribute;
  const col = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const yN = hn[i];
    // Horizontal strata banding: each layer shifts tone slightly.
    const band = Math.floor(yN * 7);
    const tone = 0.86 + 0.24 * hash3a(band, 5, 13, SEED + 9200);
    const grain = 0.94 + 0.12 * hash3a(
      Math.round(p.getX(i) * 173), Math.round(p.getY(i) * 173), Math.round(p.getZ(i) * 173),
      SEED + 9300,
    );
    // Mossy greenish tint on upward-facing facets near the top.
    const moss =
      smoothstep01(0.55, 0.98, yN) * smoothstep01(0.20, 0.80, nAttr.getY(i)) * 0.60;
    const base = 0.315 * tone * grain;
    const r0 = base * 1.03;
    const g0 = base * 0.99;
    const b0 = base * 0.92;
    col[i * 3] = r0 * (1 - moss) + 0.205 * tone * moss;
    col[i * 3 + 1] = g0 * (1 - moss) + 0.295 * tone * moss;
    col[i * 3 + 2] = b0 * (1 - moss) + 0.160 * tone * moss;
  }
  g.setAttribute('aCol', new THREE.BufferAttribute(col, 3));
  g.computeBoundingSphere();
  return g;
}

/**
 * Procedural Skyscraper Tower: grounded foundation (-0.08), main glass-steel shaft,
 * stepped architectural setback crown, mechanical penthouse & slim antenna spire.
 * Unit height ~1.0; instanced at 34..150 m tall.
 */
export function makeTowerGeometry(): THREE.BufferGeometry {
  const TOP = 1.0;
  const parts: THREE.BufferGeometry[] = [];

  // Main shaft (extended -0.08 below ground so foundations never float on slight slopes)
  const shaft = new THREE.BoxGeometry(0.96, 0.78, 0.96).toNonIndexed();
  shaft.translate(0, 0.31, 0);
  shaft.computeVertexNormals();
  setVegAttrs(shaft, (_x, y) => {
    const k = 0.78 + 0.26 * clamp01(y / 0.72);
    return [0.22 * k, 0.25 * k, 0.29 * k];
  }, TOP);
  parts.push(shaft);

  // Setback upper tier
  const upper = new THREE.BoxGeometry(0.72, 0.18, 0.72).toNonIndexed();
  upper.translate(0, 0.79, 0);
  upper.computeVertexNormals();
  setVegAttrs(upper, () => [0.26, 0.29, 0.34], TOP);
  parts.push(upper);

  // Rooftop mechanical penthouse
  const pent = new THREE.BoxGeometry(0.38, 0.06, 0.38).toNonIndexed();
  pent.translate(0, 0.91, 0);
  pent.computeVertexNormals();
  setVegAttrs(pent, () => [0.20, 0.21, 0.22], TOP);
  parts.push(pent);

  // Slender aviation spire
  const spire = new THREE.CylinderGeometry(0.012, 0.032, 0.12, 5, 1, false).toNonIndexed();
  spire.translate(0, 0.98, 0);
  spire.computeVertexNormals();
  setVegAttrs(spire, () => [0.36, 0.38, 0.40], TOP);
  parts.push(spire);

  return mergeParts(parts);
}

/**
 * Procedural Urban Mid-Rise / Residential Block: grounded foundation (-0.12),
 * crisp architectural body + rooftop HVAC unit. Unit height ~1.0; instanced at 8..34 m.
 */
export function makeBlockGeometry(): THREE.BufferGeometry {
  const TOP = 1.0;
  const parts: THREE.BufferGeometry[] = [];

  const body = new THREE.BoxGeometry(0.96, 1.02, 0.84).toNonIndexed();
  body.translate(0, 0.39, 0);
  body.computeVertexNormals();
  setVegAttrs(body, (_x, y) => {
    const k = 0.80 + 0.24 * clamp01(y / 0.90);
    return [0.28 * k, 0.27 * k, 0.25 * k];
  }, TOP);
  parts.push(body);

  const hvac = new THREE.BoxGeometry(0.34, 0.10, 0.28).toNonIndexed();
  hvac.translate(0.14, 0.95, -0.10);
  hvac.computeVertexNormals();
  setVegAttrs(hvac, () => [0.19, 0.20, 0.21], TOP);
  parts.push(hvac);

  return mergeParts(parts);
}

/**
 * Default tree geometry. Kept as an exported symbol for the current
 * cubeSphereLod.ts wiring; species-specific meshes come from
 * makePineGeometry / makeBroadleafGeometry.
 */
export function makeTreeGeometry(): THREE.BufferGeometry {
  return makePineGeometry();
}
