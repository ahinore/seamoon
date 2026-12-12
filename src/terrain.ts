import { gradFbm3, gradRidged3 } from './noise';

/**
 * Terrain height & procedural world-feature system (Earth single source of truth).
 *
 * Generates cohesive, deterministic, LOD-anti-aliased geography across the full
 * 6,371 km sphere:
 *  - Tectonic continents, rolling hills, coastal alpine fjords & Everest-class ranges
 *  - Domain-warped meandering river valleys & tributary channels
 *  - Terraced Grand-Canyon-style gorges carved along highland & plateau rivers
 *  - Habitable coastal/riverine urban density zones (for street grids & 3D skylines)
 *  - Crisp forest-only woodland biome masks (separating dense forests from open meadows)
 */
export const SEED = 1337;

/** Max plausible elevation, used for color mapping and bounds. */
export const MAX_ELEV = 9200;

const R_E = 6_371_000; // planet radius (m) — for wavelength math only

const clamp01 = (x: number): number => (x < 0 ? 0 : x > 1 ? 1 : x);

const smoothstep = (e0: number, e1: number, x: number): number => {
  const t = Math.min(Math.max((x - e0) / (e1 - e0), 0), 1);
  return t * t * (3 - 2 * t);
};

export interface RiverCanyonSample {
  /** 0..1 continuous flowing river water surface mask (>0.45 = water). */
  river: number;
  /** 0..1 proximity to river valley (boosts cities & riparian greenery). */
  riverProx: number;
  /** 0..1 terraced canyon wall intensity. */
  canyon: number;
  /** Elevation delta (negative, meters) to carve valley/canyon/channel. */
  carveM: number;
}

export interface TerrainFeatures {
  /** 0..1 flowing river water mask. */
  river: number;
  /** 0..1 terraced canyon wall intensity. */
  canyon: number;
  /** 0..1 urban development density (0.15..0.4 suburb, 0.4..0.7 midrise, >0.7 skyscraper core). */
  urban: number;
  /** 0..1 forest biome density (3D trees ONLY grow where forest > 0.20). */
  forest: number;
}

/**
 * Shared meandering river & terraced canyon network on the unit sphere.
 * Zero-contours of domain-warped gradient noise trace continuous meandering
 * channels across continents right down to the coast.
 */
export function sampleRiverAndCanyon(
  x: number, y: number, z: number,
  land: number,
  baseElev: number,
  moisture: number,
  spacing = 0,
): RiverCanyonSample {
  if (land < 0.25 || baseElev < 2) {
    return { river: 0, riverProx: 0, canyon: 0, carveM: 0 };
  }

  // Meander domain warp (~30 km bends -> organic river loops)
  const mw = 0.0024;
  const mx = gradFbm3(x * 165 + 4.1, y * 165, z * 165, SEED + 801, 2, 2, 0.5, R_E / 165, spacing);
  const my = gradFbm3(x * 165, y * 165 + 9.3, z * 165, SEED + 802, 2, 2, 0.5, R_E / 165, spacing);
  const mz = gradFbm3(x * 165, y * 165, z * 165 + 2.7, SEED + 803, 2, 2, 0.5, R_E / 165, spacing);
  const rx = x + mx * mw;
  const ry = y + my * mw;
  const rz = z + mz * mw;

  // Primary continental river network (~120 km basin spacing)
  const rMain = gradFbm3(rx * 52, ry * 52, rz * 52, SEED + 811, 3, 2, 0.5, R_E / 52, spacing);
  const dMain = Math.abs(rMain);

  // Secondary tributary streams (~44 km spacing, moist regions & lower elevations)
  const rTrib = gradFbm3(rx * 145, ry * 145, rz * 145, SEED + 829, 2, 2, 0.5, R_E / 145, spacing);
  const dTrib = Math.abs(rTrib);

  // Regional canyon/gorge belt (plateaus & uplands carve dramatic Grand-Canyon-style gorges)
  const canyonReg = smoothstep(
    0.04, 0.36,
    gradFbm3(x * 16, y * 16, z * 16, SEED + 853, 3, 2, 0.5, R_E / 16, spacing),
  );
  const highlandGate = smoothstep(140, 520, baseElev);
  const canyonMask = canyonReg * highlandGate * smoothstep(0.45, 0.85, land);

  // Wide rivers ONLY in low, flat coastal floodplains; taper steeply to thin mountain streams on hills/slopes!
  const lowlandT = 1.0 - smoothstep(8, 120, baseElev);
  const uplandT  = 1.0 - smoothstep(100, 520, baseElev);
  const mainWaterW = 0.0014 + 0.0018 * uplandT + 0.0046 * lowlandT * lowlandT;
  const mainWater = (1.0 - smoothstep(mainWaterW * 0.35, mainWaterW, dMain)) * smoothstep(0.35, 0.72, land);

  const tribGate = smoothstep(-0.08, 0.24, moisture) * (1.0 - smoothstep(420, 1100, baseElev));
  const tribW = 0.0012 + 0.0022 * lowlandT;
  const tribWater = (1.0 - smoothstep(tribW * 0.35, tribW, dTrib)) * tribGate * smoothstep(0.45, 0.80, land);

  // Suppress water in extreme frozen alpine summits
  const altWaterFade = 1.0 - smoothstep(1350, 1950, baseElev);
  const river = clamp01(Math.max(mainWater, tribWater * 0.92) * altWaterFade);
  const riverProx = clamp01(
    Math.max(
      1.0 - smoothstep(0.010, 0.085, dMain),
      (1.0 - smoothstep(0.008, 0.045, dTrib)) * tribGate * 0.75,
    ) * altWaterFade,
  );

  // Valley & Terraced Canyon elevation carving
  const valleyOuter = 1.0 - smoothstep(mainWaterW * 0.7, 0.058, dMain);
  // Subtle normal river valley depression (12..55 m)
  const normalCarve = Math.min(baseElev - 2.2, 16 + 0.14 * baseElev) * valleyOuter * valleyOuter;

  // Dramatic Grand Canyon / River Gorge terraced walls (220..680 m deep!)
  const gorgeOuter = 1.0 - smoothstep(mainWaterW * 0.8, 0.036, dMain);
  const gorgeInner = 1.0 - smoothstep(mainWaterW * 0.6, 0.016, dMain);
  // Stepped geological strata benches along canyon walls
  const terraced = gorgeOuter + 0.085 * Math.sin(gorgeOuter * Math.PI * 8.0) * gorgeOuter * (1.0 - gorgeOuter);
  const maxGorge = Math.min(Math.max(baseElev - 14, 0), 680);
  const gorgeCarve = maxGorge * clamp01(terraced * 0.76 + gorgeInner * 0.24) * canyonMask;

  // Tributary mini-gorge carve
  const tribOuter = 1.0 - smoothstep(0.004, 0.024, dTrib);
  const tribCarve = Math.min(Math.max(baseElev - 6, 0), 140) * tribOuter * tribOuter * (0.25 * tribGate + 0.65 * canyonMask);

  // Smooth river bed channel cut
  const bedCut = Math.min(Math.max(baseElev - 2.0, 0), 18) * river;

  const carveM = -Math.max(normalCarve, gorgeCarve, tribCarve) - bedCut * 0.35;
  const canyonWall = clamp01(
    canyonMask * smoothstep(0.004, 0.012, dMain) * (1.0 - smoothstep(0.030, 0.042, dMain)) * 1.40
    + canyonMask * smoothstep(0.003, 0.009, dTrib) * (1.0 - smoothstep(0.019, 0.028, dTrib)) * 0.85,
  );

  return { river, riverProx, canyon: canyonWall, carveM };
}

/**
 * Shoreline-hugging, domain-warped coastal breakup field (added to the
 * continental fBm value `c`). Only evaluated inside the |c - 0.08| < 0.12
 * shoreline band, so it costs nothing across the open ocean or deep interior,
 * and its amplitude is small enough to keep the macro continent layout intact
 * while turning smooth blobs into peninsulas, fjords, bays and barrier islands.
 */
function coastalBreakup(
  x: number, y: number, z: number,
  c: number,
  spacing: number,
): number {
  const shoreD = Math.abs(c - 0.08);
  if (shoreD >= 0.12) return 0;

  // Taper: strongest right at the waterline, fading to zero at the band edge.
  const band = 1 - smoothstep(0.02, 0.12, shoreD);

  // Domain warp (~245 km) so the breakup follows the coastline rather than
  // the noise lattice.
  const wx = gradFbm3(x * 26 + 4.1, y * 26, z * 26, SEED + 1201, 1, 2, 0.5, R_E / 26, spacing);
  const wy = gradFbm3(x * 26, y * 26 + 9.3, z * 26, SEED + 1202, 1, 2, 0.5, R_E / 26, spacing);
  const wz = gradFbm3(x * 26, y * 26, z * 26 + 2.7, SEED + 1203, 1, 2, 0.5, R_E / 26, spacing);
  const qx = x + wx * 0.0042;
  const qy = y + wy * 0.0042;
  const qz = z + wz * 0.0042;

  // Crisp ridged breakup (~70 km, 3 octaves) plus a finer filament (~24 km)
  // for fjord fingers and barrier-island chains.
  const rCoarse = gradRidged3(qx * 90, qy * 90, qz * 90, SEED + 1211, 3, 2, 0.5, R_E / 90, spacing);
  const rFine = gradRidged3(qx * 265, qy * 265, qz * 265, SEED + 1217, 1, 2, 0.5, R_E / 265, spacing);
  const breakup = (rCoarse - 0.54) * 1.30 + (rFine - 0.55) * 0.55;

  return breakup * band * 0.038;
}

export function terrainHeight(x: number, y: number, z: number, spacing = 0): number {
  const cRaw = gradFbm3(x * 1.4, y * 1.4, z * 1.4, SEED, 4, 2, 0.5, R_E / 1.4, spacing);
  const c = cRaw + coastalBreakup(x, y, z, cRaw, spacing);
  const land = smoothstep(0.05, 0.13, c);

  const wx = gradFbm3(x * 5.5 + 11.3, y * 5.5, z * 5.5, SEED + 901, 3, 2, 0.5, R_E / 5.5, spacing);
  const wy = gradFbm3(x * 5.5, y * 5.5 + 7.7, z * 5.5, SEED + 902, 3, 2, 0.5, R_E / 5.5, spacing);
  const wz = gradFbm3(x * 5.5, y * 5.5, z * 5.5 + 3.1, SEED + 903, 3, 2, 0.5, R_E / 5.5, spacing);
  const W = 0.02;
  const px = x + wx * W;
  const py = y + wy * W;
  const pz = z + wz * W;

  const mRaw = gradRidged3(px * 18, py * 18, pz * 18, SEED + 77, 6, 2, 0.5, R_E / 18, spacing);
  const ridge = smoothstep(0.50, 0.88, mRaw);
  const m = ridge * ridge;
  const tectonic = smoothstep(0.02, 0.36, gradFbm3(px * 4.2, py * 4.2, pz * 4.2, SEED + 223, 3, 2, 0.5, R_E / 4.2, spacing));
  const coastalMargin = smoothstep(0.062, 0.20, c);
  const mountainMask = land * coastalMargin * tectonic;

  // Dramatic coastal fjords & alpine massifs (65 km massif + 20 km fjord peaks)
  const massifRaw = gradRidged3(px * 95, py * 95, pz * 95, SEED + 503, 5, 2, 0.5, R_E / 95, spacing);
  const massif = Math.pow(smoothstep(0.42, 0.88, massifRaw), 1.6);
  const fjordRaw = gradRidged3(px * 320, py * 320, pz * 320, SEED + 509, 5, 2, 0.5, R_E / 320, spacing);
  const fjordRidge = Math.pow(smoothstep(0.36, 0.86, fjordRaw), 1.5);
  const coastalAlpine = land * smoothstep(0.052, 0.12, c) * (0.25 + 0.75 * tectonic) * (0.55 * massif + 0.75 * fjordRidge);

  const d = gradFbm3(px * 140, py * 140, pz * 140, SEED + 191, 5, 2, 0.5, R_E / 140, spacing);
  const g = gradFbm3(px * 900, py * 900, pz * 900, SEED + 417, 5, 2, 0.5, R_E / 900, spacing);
  const f = gradFbm3(px * 6000, py * 6000, pz * 6000, SEED + 313, 4, 2, 0.5, R_E / 6000, spacing);
  const erosion = 1 - 0.75 * mountainMask * m;
  const u = gradFbm3(px * 48000, py * 48000, pz * 48000, SEED + 733, 4, 2, 0.5, R_E / 48000, spacing);

  const trench = gradRidged3(px * 14, py * 14, pz * 14, SEED + 611, 4, 2, 0.5, R_E / 14, spacing);
  const ocean = -900 - 2600 * smoothstep(0.0, -0.6, c) - 6500 * smoothstep(0.55, 0.95, trench);

  // Eroded alpine spurs & gullies with smooth talus foothills (Alps/Rockies
  // character): a broad apron lifts the mountain feet while signed spur noise
  // carves intervening eroded valleys instead of blobby cones. Gated so the
  // extra noise is only paid on real mountains, not across ocean/lowland.
  let talusElev = 0;
  if (mountainMask > 0.02 && m > 0.10) {
    const spurRaw = gradRidged3(px * 58, py * 58, pz * 58, SEED + 641, 3, 2, 0.5, R_E / 58, spacing);
    const spur = smoothstep(0.34, 0.82, spurRaw);
    const alpine = mountainMask * smoothstep(0.14, 0.62, m);
    talusElev = alpine * (190 + 520 * (spur - 0.45));
  }

  const baseElev =
    75 * land +
    8600 * mountainMask * m +
    3600 * coastalAlpine +
    520 * (d * 0.5 + 0.5) * land +
    280 * (g * 0.5 + 0.5) * land +
    talusElev;

  const cragBoost = 0.3 + 0.7 * smoothstep(200, 2500, baseElev);
  const crags = 45 * f * land * erosion * cragBoost;
  const rawElev = baseElev + crags;
  const micro = 6 * u * land * smoothstep(5, 60, rawElev);
  let landElev = rawElev + micro;

  // Carve meandering river valleys & terraced highland canyons
  if (land > 0.25 && landElev > 2) {
    const moist = terrainMoisture(x, y, z);
    const rc = sampleRiverAndCanyon(x, y, z, land, landElev, moist, spacing);
    landElev = Math.max(landElev + rc.carveM, 1.5);
  }

  return land * landElev + (1 - land) * ocean;
}

/**
 * Biome moisture field in [-1, 1] (dry <-> wet).
 */
export function terrainMoisture(x: number, y: number, z: number): number {
  return gradFbm3(x * 6, y * 6, z * 6, SEED + 555, 3);
}

/**
 * Evaluate cohesive procedural world features at a surface point:
 *  - river:  0..1 flowing river water surface
 *  - canyon: 0..1 terraced canyon cliff walls
 *  - urban:  0..1 city density (coasts & river valleys, gentle slopes, temperate lat)
 *  - forest: 0..1 distinct forest biome mask (3D trees ONLY grow in real forests!)
 */
export function terrainFeatures(
  x: number, y: number, z: number,
  h: number,
  slope: number,
  moisture?: number,
): TerrainFeatures {
  if (h <= 0.5) {
    return { river: 0, canyon: 0, urban: 0, forest: 0 };
  }

  const m = moisture ?? terrainMoisture(x, y, z);
  const cRaw = gradFbm3(x * 1.4, y * 1.4, z * 1.4, SEED, 4);
  const c = cRaw + coastalBreakup(x, y, z, cRaw, 0);
  const land = smoothstep(0.05, 0.13, c);
  const rc = sampleRiverAndCanyon(x, y, z, land, Math.max(h, 2), m, 0);

  const latRad = Math.asin(Math.min(Math.max(y, -1), 1));
  const latNorm = Math.abs(latRad) / (Math.PI * 0.5);
  const temp = Math.pow(latNorm, 1.35) * (3400 / 3000) + (h / 6000) * 0.55 - m * 0.06;
  const snowH = 3400 - temp * 3000;

  // ---- Procedural Cities (gentle coastal bays & river valleys, temperate latitudes) ----
  let urban = 0;
  if (h >= 3.0 && h < 520 && slope < 0.22 && latNorm < 0.72 && rc.river < 0.28 && rc.canyon < 0.20) {
    const habLat = 1.0 - smoothstep(0.56, 0.72, latNorm);
    const habSlope = 1.0 - smoothstep(0.08, 0.20, slope);
    const habElev = smoothstep(3.0, 8.0, h) * (1.0 - smoothstep(260, 520, h));
    const habMoist = smoothstep(-0.42, -0.05, m);
    const coastBonus = 0.24 * (1.0 - smoothstep(6, 95, h));
    const riverBonus = 0.28 * rc.riverProx;

    // Distinct metropolitan pockets (~12..30 km across) along coasts & river valleys
    const regPop = gradFbm3(x * 22, y * 22, z * 22, SEED + 911, 3);
    const cityBlob = gradFbm3(x * 175, y * 175, z * 175, SEED + 929, 3);
    const rawMetro = (regPop * 0.45 + cityBlob * 0.55) + coastBonus + riverBonus;
    urban = smoothstep(0.18, 0.52, rawMetro) * habLat * habSlope * habElev * habMoist;
  }

  // ---- Strict Forest-Only Biome Mask (distinct ~20% lush woodlands vs ~80% open sunlit meadows!) ----
  let forest = 0;
  if (h >= 4.0 && h < snowH * 0.72 && slope < 0.46 && rc.river < 0.25 && rc.canyon < 0.30 && urban < 0.24) {
    // Organic ~16 km forest regions + ~4 km groves & meadow glades
    const fPatch = gradFbm3(x * 360, y * 360, z * 360, SEED + 777, 3);
    const fGlade = gradFbm3(x * 1350, y * 1350, z * 1350, SEED + 787, 2);
    const woodland = smoothstep(-0.02, 0.22, fPatch * 0.72 + fGlade * 0.28);
    // Moisture gate + riparian riverside woods bonus
    const moistGate = smoothstep(-0.06, 0.22, m + rc.riverProx * 0.16);
    const slopeGate = 1.0 - smoothstep(0.30, 0.46, slope);
    const altGate = smoothstep(4.0, 12.0, h) * (1.0 - smoothstep(snowH * 0.52, snowH * 0.70, h));
    const clearOfCity = 1.0 - smoothstep(0.10, 0.22, urban);
    const clearOfRiver = 1.0 - smoothstep(0.08, 0.25, rc.river);
    forest = clamp01(woodland * moistGate * slopeGate * altGate * clearOfCity * clearOfRiver);
  }

  // Pinch rivers on any hillside/mountain slope down to a narrow stream (no wide canals climbing hills!)
  const slopePinch = smoothstep(0.03, 0.13, slope);
  const thinStream = smoothstep(0.68, 0.96, rc.river);
  const riverOut = clamp01(
    rc.river * (1.0 - slopePinch) + thinStream * slopePinch * (1.0 - smoothstep(0.30, 0.55, slope)),
  );

  return {
    river: riverOut,
    canyon: rc.canyon,
    urban: clamp01(urban),
    forest,
  };
}

type RGB = [number, number, number];

export function terrainColor(
  x: number, y: number, z: number,
  h: number,
  slope = 0,
): RGB {
  const m = terrainMoisture(x, y, z);

  if (h < 0) {
    const t = smoothstep(0, 3000, -h);
    return lerp3([0.12, 0.32, 0.42], [0.015, 0.06, 0.15], t);
  }

  const latRad = Math.asin(Math.min(Math.max(y, -1), 1));
  const temp =
    Math.pow(Math.abs(latRad) / (Math.PI / 2), 1.35) * (3400 / 3000) +
    h / 6000 * 0.55 -
    m * 0.06;
  const snowH = 3400 - temp * 3000;

  const tGrass = smoothstep(-0.35, 0.0, m);
  const tForest = smoothstep(0.0, 0.35, m);
  let col = lerp3([0.72, 0.62, 0.36], [0.5, 0.5, 0.28], tGrass);
  col = lerp3(col, [0.16, 0.36, 0.14], tForest);
  col = lerp3(col, [0.38, 0.43, 0.22], smoothstep(400, 1000, h));
  col = lerp3(col, [0.44, 0.46, 0.32], smoothstep(snowH * 0.35, snowH * 0.62, h));

  const rockW = Math.max(
    smoothstep(0.45, 0.65, slope),
    smoothstep(snowH * 0.7, snowH * 0.9, h),
  );
  col = lerp3(col, [0.45, 0.42, 0.4], rockW);
  col = lerp3(col, [0.93, 0.94, 0.96], smoothstep(snowH - 250, snowH + 250, h));
  return lerp3([0.76, 0.7, 0.5], col, smoothstep(2, 40, h));
}

const lerp3 = (a: RGB, b: RGB, t: number): RGB => {
  const k = Math.min(Math.max(t, 0), 1);
  return [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k, a[2] + (b[2] - a[2]) * k];
};
