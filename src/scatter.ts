import * as THREE from 'three';
import { hash3a, gradFbm3 } from './noise';
import { terrainHeight, terrainMoisture, SEED } from './terrain';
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
 *  - Density & LOD stratification: `cellM` defaults to 24 m for deep tiles
 *    (level >= 11) where individual trunks are visible. Coarser tiles
 *    (level 8..10) evaluate a power-of-2 STRIDE of the same global lattice
 *    (gu % stride === 0) so their cell count per tile stays capped near
 *    64x64 — a coarse tile therefore shows an exact SUBSET of the same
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

/** Default placement cell size (meters of face arc). */
const DEFAULT_CELL_M = 24;
/** Deepest levels below this evaluate a strided subset of the global lattice. */
const STRIDE_MAX_LEVEL = 11;
/** Cap on evaluated lattice cells per tile axis for coarse tiles. */
const MAX_CELLS_PER_AXIS = 64;
/** Instance world-size multipliers (geometry is ~1 unit tall). */
const TREE_M = 10;
const ROCK_M = 6;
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
} as const;

/** Deterministic [0,1) roll for global lattice cell (gu,gv) on `face`. */
const roll = (gu: number, gv: number, face: number, salt: number): number =>
  hash3a(gu, gv, face * 997 + salt * 17, SEED + salt * 7919);

const clamp01 = (x: number): number => (x < 0 ? 0 : x > 1 ? 1 : x);
const smoothstep01 = (e0: number, e1: number, x: number): number => {
  const t = clamp01((x - e0) / (e1 - e0));
  return t * t * (3 - 2 * t);
};

export interface ScatterOptions {
  /** Min quadtree level at which scattering appears. */
  minLevel?: number;
  /** Placement cell size in meters. */
  cellM?: number;
  /** Tile vertex-grid resolution (kept for API compatibility; scatter now
   *  samples full detail so heights are LOD-invariant). */
  res?: number;
  /**
   * Optional worker-friendly surface sampler. Receives the point's position
   * inside the tile as normalized tile uv (0..1 on both axes) and returns the
   * terrain height (meters) plus a 0..1 slope. When provided it replaces the
   * three `terrainHeight` calls, letting a worker sample from a prebuilt
   * height lattice instead of hitting the noise field per tree.
   */
  sampleSurface?: (uNorm: number, vNorm: number) => { h: number; slope: number };
}

/** Flat, transferable instance buffer for one species. */
export interface ScatterBucket {
  /** count * 16 column-major instance matrices. */
  matrices: Float32Array;
  /** count * 3 linear-RGB per-instance tints. */
  colors: Float32Array;
  count: number;
}

/** One tile's scatter, split by species, ready for postMessage transfer. */
export interface ScatterTransfer {
  pines: ScatterBucket;
  broadleaves: ScatterBucket;
  rocks: ScatterBucket;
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
  const minLevel = opts.minLevel ?? 8;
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
      if (sampler) {
        const s = sampler(clamp01((u - u0) / scale), clamp01((v - v0) / scale));
        h = s.h;
        slope = s.slope;
      } else {
        h = terrainHeight(_n.x, _n.y, _n.z, 0);
        if (h <= 0) continue; // ocean / lake bottoms
        // Finite-difference slope one cell away, in uv space (level-invariant).
        cubeToSphereDir(face, u + du, v, _pU);
        cubeToSphereDir(face, u, v + du, _pV);
        const hU = terrainHeight(_pU.x, _pU.y, _pU.z, 0);
        const hV = terrainHeight(_pV.x, _pV.y, _pV.z, 0);
        slope = Math.min((Math.abs(hU - h) + Math.abs(hV - h)) / (2 * cellM), 1);
      }
      if (h <= 0) continue;
      if (h < 12) continue; // beach

      // Biome gate — exact shared terrainMoisture() from terrain.ts
      const m = terrainMoisture(_n.x, _n.y, _n.z);
      const latRad = Math.asin(Math.min(Math.max(_n.y, -1), 1));
      const temp =
        Math.pow(Math.abs(latRad) / (Math.PI / 2), 1.35) * (3400 / 3000) +
        h / 6000 * 0.55 -
        m * 0.06;
      const snowH = 3400 - temp * 3000;
      if (h > snowH) continue; // snow: nothing grows

      // Medium-scale clustering: organic groves and clearings (avalanche gradient fbm).
      const cluster = gradFbm3(_n.x * 1800, _n.y * 1800, _n.z * 1800, SEED + 777, 2);
      const grove = smoothstep01(0.30, 0.72, cluster * 0.5 + 0.5);

      const rocky = h > snowH * 0.72 || slope > 0.55;
      const dry = m < -0.15;
      const wet = clamp01((m + 0.25) / 0.6);
      const cold = clamp01((temp - 0.25) / 0.55);

      const rDensity = roll(gu, gv, face, SALT.density);
      const rKind = roll(gu, gv, face, SALT.kind);

      // Per-instance linear RGB tint, 0.7..1.25 per channel.
      const tintOf = (kind: number): [number, number, number] => {
        let tr = 0.70 + 0.55 * roll(gu, gv, face, SALT.colorR);
        let tg = 0.70 + 0.55 * roll(gu, gv, face, SALT.colorG);
        let tb = 0.70 + 0.55 * roll(gu, gv, face, SALT.colorB);
        if (kind === KIND_PINE) {
          tr *= 0.92; tb *= 1.05; // cooler, bluer conifers
        } else if (kind === KIND_BROADLEAF) {
          tr *= 1.08; tg *= 1.03; // warmer, brighter broadleaf
        }
        tg *= 0.86 + 0.28 * wet;  // moisture deepens the green
        tr *= 1 - 0.12 * cold;    // cold latitudes go duller/darker
        tg *= 1 - 0.08 * cold;
        return [
          Math.min(Math.max(tr, 0.7), 1.25),
          Math.min(Math.max(tg, 0.7), 1.25),
          Math.min(Math.max(tb, 0.7), 1.25),
        ];
      };

      const rScale = roll(gu, gv, face, SALT.scale);
      const rScaleY = roll(gu, gv, face, SALT.scaleY);
      const rYaw = roll(gu, gv, face, SALT.yaw);
      const rTilt = roll(gu, gv, face, SALT.tilt);

      const emit = (kind: number, tint: [number, number, number]): void => {
        // Full 0..2PI yaw about the local up, then align up -> surface normal,
        // then a slight (<= 4 deg) tilt about a tangent axis.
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
          s = (0.6 + 0.9 * rScale) * ROCK_M;
          sy = s * (0.7 + 0.5 * rScaleY);
        } else {
          s = (0.8 + 0.9 * rScale) * TREE_M;
          sy = s * (0.9 + 0.35 * rScaleY);
        }
        _scl.set(s, sy, s);
        out.push({
          kind,
          matrix: new THREE.Matrix4().compose(_pos, _qOut, _scl),
          color: tint,
        });
      };

      if (rocky) {
        // Bare-rock band / steep slopes: sparse rocks only.
        if (rDensity < 0.10 * (0.35 + 0.65 * grove)) emit(KIND_ROCK, tintOf(KIND_ROCK));
        continue;
      }

      // Vegetated band: forest density by moisture x grove cluster.
      const forestness = (0.10 + 0.52 * wet) * grove;
      if (rDensity < forestness) {
        // Cooler / higher / drier ground favours conifers; warm wet lowlands
        // get a mixed broadleaf-dominant stand. Never all-or-nothing so the
        // transition reads as a gradient, not a hard biome line.
        const alt = clamp01(h / (snowH * 0.72 + 1));
        const pineBias = clamp01(0.35 + 0.45 * cold + 0.20 * alt - 0.10 * wet);
        const kind = rKind < pineBias ? KIND_PINE : KIND_BROADLEAF;
        emit(kind, tintOf(kind));
      } else if (rDensity < forestness + (dry ? 0.10 : 0.035)) {
        // Occasional boulder in the meadow; dry areas carry more.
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

/** Split placed instances into per-species flat buffers. */
function makeBuckets(placed: Placed[]): ScatterTransfer {
  let np = 0;
  let nb = 0;
  let nr = 0;
  for (const p of placed) {
    if (p.kind === KIND_PINE) np++;
    else if (p.kind === KIND_BROADLEAF) nb++;
    else nr++;
  }
  const pines = allocBucket(np);
  const broadleaves = allocBucket(nb);
  const rocks = allocBucket(nr);
  let ip = 0;
  let ib = 0;
  let ir = 0;
  for (const p of placed) {
    const bucket = p.kind === KIND_PINE ? pines : p.kind === KIND_BROADLEAF ? broadleaves : rocks;
    const idx = p.kind === KIND_PINE ? ip++ : p.kind === KIND_BROADLEAF ? ib++ : ir++;
    const e = p.matrix.elements;
    const mo = idx * 16;
    for (let k = 0; k < 16; k++) bucket.matrices[mo + k] = e[k];
    bucket.colors[idx * 3] = p.color[0];
    bucket.colors[idx * 3 + 1] = p.color[1];
    bucket.colors[idx * 3 + 2] = p.color[2];
  }
  return { pines, broadleaves, rocks };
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
): void {
  const p = geo.getAttribute('position') as THREE.BufferAttribute;
  const n = p.count;
  const col = new Float32Array(n * 3);
  const hn = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const x = p.getX(i);
    const y = p.getY(i);
    const z = p.getZ(i);
    const c = colorOf(x, y, z);
    col[i * 3] = c[0];
    col[i * 3 + 1] = c[1];
    col[i * 3 + 2] = c[2];
    hn[i] = topY > 0 ? clamp01(y / topY) : 0;
  }
  geo.setAttribute('aCol', new THREE.BufferAttribute(col, 3));
  geo.setAttribute('aHeightNorm', new THREE.BufferAttribute(hn, 1));
}

/** toNonIndexed without the "already non-indexed" warning (polyhedra are). */
function nonIndexed(g: THREE.BufferGeometry): THREE.BufferGeometry {
  return g.index ? g.toNonIndexed() : g;
}

/** Concatenate non-indexed parts (position/normal/aCol/aHeightNorm). */
function mergeParts(parts: THREE.BufferGeometry[]): THREE.BufferGeometry {
  let total = 0;
  for (const g of parts) total += (g.getAttribute('position') as THREE.BufferAttribute).count;
  const pos = new Float32Array(total * 3);
  const nrm = new Float32Array(total * 3);
  const col = new Float32Array(total * 3);
  const hn = new Float32Array(total);
  let o3 = 0;
  let o1 = 0;
  for (const g of parts) {
    const p = g.getAttribute('position') as THREE.BufferAttribute;
    const n = p.count;
    pos.set(p.array as Float32Array, o3);
    nrm.set((g.getAttribute('normal') as THREE.BufferAttribute).array as Float32Array, o3);
    col.set((g.getAttribute('aCol') as THREE.BufferAttribute).array as Float32Array, o3);
    hn.set((g.getAttribute('aHeightNorm') as THREE.BufferAttribute).array as Float32Array, o1);
    o3 += n * 3;
    o1 += n;
  }
  const outGeo = new THREE.BufferGeometry();
  outGeo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  outGeo.setAttribute('normal', new THREE.BufferAttribute(nrm, 3));
  outGeo.setAttribute('aCol', new THREE.BufferAttribute(col, 3));
  outGeo.setAttribute('aHeightNorm', new THREE.BufferAttribute(hn, 1));
  outGeo.computeBoundingSphere();
  for (const g of parts) g.dispose();
  return outGeo;
}

/**
 * Conifer: trunk + 3 stacked slightly-irregular cone tiers (widest at the
 * bottom, narrowest at the top) with vertex colors that darken toward the
 * lower/inner tiers. Height ~1 unit; instance matrices scale to 8-17 m.
 */
export function makePineGeometry(): THREE.BufferGeometry {
  const TOP = 0.98;
  const parts: THREE.BufferGeometry[] = [];

  const trunk = new THREE.CylinderGeometry(0.045, 0.085, 0.36, 6, 1, false).toNonIndexed();
  trunk.translate(0, 0.18, 0);
  trunk.computeVertexNormals();
  setVegAttrs(trunk, () => [0.20, 0.13, 0.07], TOP);
  parts.push(trunk);

  // yBase, height, radius, shade (0 = lowest/darkest tier)
  const tiers: Array<[number, number, number, number]> = [
    [0.24, 0.40, 0.32, 0.0],
    [0.46, 0.34, 0.25, 0.5],
    [0.66, 0.30, 0.17, 1.0],
  ];
  for (const [yb, hgt, rad, shade] of tiers) {
    const cone = new THREE.ConeGeometry(rad, hgt, 9, 1).toNonIndexed();
    const p = cone.getAttribute('position') as THREE.BufferAttribute;
    // Per-vertex radial jitter keyed on the (duplicated) vertex position, so
    // shared corners move together and the tier stays watertight.
    for (let i = 0; i < p.count; i++) {
      const x = p.getX(i);
      const y = p.getY(i);
      const z = p.getZ(i);
      const ang = Math.atan2(z, x);
      const j = 0.84 + 0.30 * hash3a(
        Math.round(ang * 131), Math.round(y * 523), Math.round(rad * 977), SEED + 2200,
      );
      p.setXYZ(i, x * j, y, z * j);
    }
    cone.translate(0, yb + hgt * 0.5, 0);
    cone.computeVertexNormals();
    const br = 0.085 + 0.045 * shade;
    const bg = 0.20 + 0.10 * shade;
    const bb = 0.075 + 0.04 * shade;
    setVegAttrs(cone, (_x, y) => {
      const t = clamp01((y - yb) / hgt);
      const k = 0.72 + 0.28 * t; // darken toward the inner/lower part
      return [br * k, bg * k, bb * k];
    }, TOP);
    parts.push(cone);
  }
  return mergeParts(parts);
}

/**
 * Broadleaf: trunk + 4 clustered, slightly-perturbed icosahedron crown blobs
 * (rounded silhouette). Upper foliage is brighter, the underside darker.
 */
export function makeBroadleafGeometry(): THREE.BufferGeometry {
  const TOP = 1.02;
  const parts: THREE.BufferGeometry[] = [];

  const trunk = new THREE.CylinderGeometry(0.055, 0.10, 0.44, 6, 1, false).toNonIndexed();
  trunk.translate(0, 0.22, 0);
  trunk.computeVertexNormals();
  setVegAttrs(trunk, () => [0.22, 0.14, 0.075], TOP);
  parts.push(trunk);

  // x, y, z, radius of each crown blob
  const blobs: Array<[number, number, number, number]> = [
    [0.0, 0.66, 0.0, 0.30],
    [0.19, 0.58, 0.06, 0.22],
    [-0.16, 0.60, -0.07, 0.21],
    [0.03, 0.82, -0.02, 0.20],
  ];
  for (const [bx, by, bz, br] of blobs) {
    const g = nonIndexed(new THREE.IcosahedronGeometry(br, 1));
    const p = g.getAttribute('position') as THREE.BufferAttribute;
    for (let i = 0; i < p.count; i++) {
      const x = p.getX(i);
      const y = p.getY(i);
      const z = p.getZ(i);
      const j = 0.86 + 0.24 * hash3a(
        Math.round(x * 311), Math.round(y * 311), Math.round(z * 311), SEED + 2300,
      );
      p.setXYZ(i, x * j, y * j, z * j);
    }
    g.translate(bx, by, bz);
    g.computeVertexNormals();
    setVegAttrs(g, (_x, y) => {
      const t = clamp01((y - 0.42) / 0.6); // brighter upper foliage
      const k = 0.62 + 0.55 * t;
      return [0.13 * k, 0.30 * k, 0.095 * k];
    }, TOP);
    parts.push(g);
  }
  return mergeParts(parts);
}

/**
 * Boulder: faceted icosahedron with hash3a vertex jitter (deterministic),
 * slightly flattened, gray-brown vertex colors and aHeightNorm.
 */
export function makeRockGeometry(): THREE.BufferGeometry {
  const g = nonIndexed(new THREE.IcosahedronGeometry(0.5, 1));
  const p = g.getAttribute('position') as THREE.BufferAttribute;
  const n = p.count;
  const col = new Float32Array(n * 3);
  const hn = new Float32Array(n);
  const ys = new Float32Array(n);
  let yMin = Infinity;
  let yMax = -Infinity;
  for (let i = 0; i < n; i++) {
    const x = p.getX(i);
    const y = p.getY(i);
    const z = p.getZ(i);
    const j = 0.78 + 0.44 * hash3a(
      Math.round(x * 311), Math.round(y * 311), Math.round(z * 311), SEED + 9100,
    );
    const yj = y * j * 0.72;
    p.setXYZ(i, x * j, yj, z * j);
    ys[i] = yj;
    if (yj < yMin) yMin = yj;
    if (yj > yMax) yMax = yj;
    const shade = 0.30 + j * 0.16;
    col[i * 3] = shade * 1.06;
    col[i * 3 + 1] = shade * 0.99;
    col[i * 3 + 2] = shade * 0.90;
  }
  // Ground contact: aHeightNorm 0 at the lowest facet, 1 at the top, and the
  // boulder sits on the ground plane like the trees do.
  const span = Math.max(yMax - yMin, 1e-6);
  for (let i = 0; i < n; i++) hn[i] = clamp01((ys[i] - yMin) / span);
  g.translate(0, -yMin, 0);
  g.setAttribute('aCol', new THREE.BufferAttribute(col, 3));
  g.setAttribute('aHeightNorm', new THREE.BufferAttribute(hn, 1));
  g.computeVertexNormals();
  g.computeBoundingSphere();
  return g;
}

/**
 * Default tree geometry. Kept as an exported symbol for the current
 * cubeSphereLod.ts wiring; species-specific meshes come from
 * makePineGeometry / makeBroadleafGeometry.
 */
export function makeTreeGeometry(): THREE.BufferGeometry {
  return makePineGeometry();
}
