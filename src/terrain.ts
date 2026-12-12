import { gradFbm3, gradRidged3 } from './noise';

/**
 * Terrain height function — the single source of truth for the planet surface
 * (Phase 3). CPU-only for now; the tile generator samples it directly, and
 * Phase 6 collision will use the very same function, guaranteeing
 * visual/physics agreement.
 *
 * Input: unit direction on the sphere (double).
 * Output: elevation above the sphere in meters.
 *
 * Noise: 3D GRADIENT (Perlin-style) noise on the unit sphere. The old value
 * noise showed its lattice as axis-aligned creases and blocky plateaus at
 * close range; gradient noise is C2-continuous and its crests are smooth
 * curves, so mountain flanks and coasts no longer carry grid artefacts.
 *
 * Frequency design (ground wavelength ~= R / freq): real mountain ranges
 * carry 2-4 km of relief over 10-50 km wavelengths, so the visible-slope
 * energy lives around freq 130-1300. Continents stay low-frequency (mask
 * only); the octaves that dominate what the eye sees from 1-100 km altitude
 * are the ridge + hill layers. Fine octaves (crags ~130 m, micro ~16 m)
 * give genuine relief during low-altitude flight and landing.
 *
 * Precision note: at freq 48000*2^3 the hash lattice coords reach ~2.7M —
 * still inside exact int32 hashing. Every octave fades out as its
 * wavelength approaches the mesh Nyquist limit (per-octave anti-aliasing),
 * so LOD sampling never starves and coarse tiles never alias into false
 * lakes.
 */
export const SEED = 1337;

/** Max plausible elevation, used for color mapping and bounds. */
export const MAX_ELEV = 9200;

const R_E = 6_371_000; // planet radius (m) — for wavelength math only

const smoothstep = (e0: number, e1: number, x: number): number => {
  const t = Math.min(Math.max((x - e0) / (e1 - e0), 0), 1);
  return t * t * (3 - 2 * t);
};

export function terrainHeight(x: number, y: number, z: number, spacing = 0): number {
  // continent mask: very low frequency, sharp-ish land/ocean split.
  // The blend band must stay NARROW (~160 km on the ground): a wide
  // smoothstep used to flood whole continental interiors — the composite
  // sank every land<1 region toward the ocean floor and the sea shell
  // rendered it as pale shallow "sunken lowlands".
  const c = gradFbm3(x * 1.4, y * 1.4, z * 1.4, SEED, 4, 2, 0.5, R_E / 1.4, spacing);
  const land = smoothstep(0.05, 0.13, c);

  // Domain warping: bend the input of the ridge/hill layers by a mid-frequency
  // noise field. Breaks up the radial symmetry of plain fBm and gives ranges
  // their curved, tectonic-looking sweep. Warp magnitude ~ 0.02 rad keeps
  // features inside their continent without smearing the coast mask itself.
  const wx = gradFbm3(x * 5.5 + 11.3, y * 5.5, z * 5.5, SEED + 901, 3, 2, 0.5, R_E / 5.5, spacing);
  const wy = gradFbm3(x * 5.5, y * 5.5 + 7.7, z * 5.5, SEED + 902, 3, 2, 0.5, R_E / 5.5, spacing);
  const wz = gradFbm3(x * 5.5, y * 5.5, z * 5.5 + 3.1, SEED + 903, 3, 2, 0.5, R_E / 5.5, spacing);
  const W = 0.02;
  const px = x + wx * W;
  const py = y + wy * W;
  const pz = z + wz * W;

  // mountain ranges: ridged noise, 354 km -> 11 km wavelengths.
  // Note: gradNoise3 clusters near 0 (std ~0.25), so 1 - |gradNoise3| stays
  // ~0.75 across broad plains. Remap with a sharp threshold + tectonic range
  // mask so 75%+ of continental land stays green lowlands/hills (20-800 m)
  // while narrow tectonic spines rise into dramatic snow-capped alpine ranges
  // up to ~8,500 m.
  const mRaw = gradRidged3(px * 18, py * 18, pz * 18, SEED + 77, 6, 2, 0.5, R_E / 18, spacing);
  const ridge = smoothstep(0.50, 0.88, mRaw);
  const m = ridge * ridge;
  const tectonic = smoothstep(0.02, 0.36, gradFbm3(px * 4.2, py * 4.2, pz * 4.2, SEED + 223, 3, 2, 0.5, R_E / 4.2, spacing));
  // Active tectonic subduction margins rise dramatically right off the coast (Andes / Norway / Cascades / Japan),
  // while passive margins remain broad lush plains and beaches.
  const coastalMargin = smoothstep(0.062, 0.20, c);
  const mountainMask = land * coastalMargin * tectonic;

  // Dramatic coastal fjords & alpine massifs (65 km massif + 20 km fjord peaks)
  // Visible already from mid-altitude L4 tiles AND soaring above forested bays!
  const massifRaw = gradRidged3(px * 95, py * 95, pz * 95, SEED + 503, 5, 2, 0.5, R_E / 95, spacing);
  const massif = Math.pow(smoothstep(0.42, 0.88, massifRaw), 1.6);
  const fjordRaw = gradRidged3(px * 320, py * 320, pz * 320, SEED + 509, 5, 2, 0.5, R_E / 320, spacing);
  const fjordRidge = Math.pow(smoothstep(0.36, 0.86, fjordRaw), 1.5);
  const coastalAlpine = land * smoothstep(0.052, 0.12, c) * (0.25 + 0.75 * tectonic) * (0.55 * massif + 0.75 * fjordRidge);

  // rolling hills: 45 km -> 2.8 km wavelengths, everywhere on land
  const d = gradFbm3(px * 140, py * 140, pz * 140, SEED + 191, 5, 2, 0.5, R_E / 140, spacing);

  // foothills & ridges: 7 km -> 440 m wavelengths — real ranges are mostly
  // foothills, not bare peaks; this band carries most of the visual texture
  // seen from 1-20 km altitude.
  const g = gradFbm3(px * 900, py * 900, pz * 900, SEED + 417, 5, 2, 0.5, R_E / 900, spacing);

  // local crags & gullies: 1 km -> 130 m wavelengths (matters below ~5 km
  // altitude). Slope/erosion damping: ridges are steep, and steep young
  // relief carries less fine sediment — attenuate on high ridges. Cheap
  // stand-in for real erosion until Phase 10.
  const f = gradFbm3(px * 6000, py * 6000, pz * 6000, SEED + 313, 4, 2, 0.5, R_E / 6000, spacing);
  const erosion = 1 - 0.75 * mountainMask * m;

  // micro-terrain undulation: 133 m -> 16 m wavelengths, a few metres of
  // relief for low-altitude flight and landing. Damped on flat beaches.
  const u = gradFbm3(px * 48000, py * 48000, pz * 48000, SEED + 733, 4, 2, 0.5, R_E / 48000, spacing);

  // ocean floor: gentle negative relief, with hadal trenches in the deep
  // basins (ridged noise carves long narrow trenches ~10 km deep)
  const trench = gradRidged3(px * 14, py * 14, pz * 14, SEED + 611, 4, 2, 0.5, R_E / 14, spacing);
  const ocean = -900 - 2600 * smoothstep(0.0, -0.6, c) - 6500 * smoothstep(0.55, 0.95, trench);

  const baseElev =
    75 * land +                           // coastal plains baseline (lush lowlands, gentle beaches)
    8600 * mountainMask * m +             // dramatic tectonic alpine ranges (Everest-class)
    3600 * coastalAlpine +                // dramatic coastal alpine fjord peaks rising near coasts
    520 * (d * 0.5 + 0.5) * land +        // rolling hills (0..520 m)
    280 * (g * 0.5 + 0.5) * land;         // foothills & ridges (0..280 m)

  // crags are boosted on steep/high terrain (bare rock faces) and muted on
  // low coastal plains; sign is free (±45 m) but the amplitude stays small.
  const cragBoost = 0.3 + 0.7 * smoothstep(200, 2500, baseElev);
  const crags = 45 * f * land * erosion * cragBoost;

  const rawElev = baseElev + crags;
  // micro undulation is damped on flat beaches (rawElev < ~60 m)
  const micro = 6 * u * land * smoothstep(5, 60, rawElev);
  const landElev = rawElev + micro;

  return land * landElev + (1 - land) * ocean;
}

/**
 * Biome moisture field in [-1, 1] (dry <-> wet). Shared by the vertex color
 * path and the per-vertex `aBiome` attribute consumed by fragment shaders.
 */
export function terrainMoisture(x: number, y: number, z: number): number {
  return gradFbm3(x * 6, y * 6, z * 6, SEED + 555, 3);
}

type RGB = [number, number, number];

/**
 * Biome color: latitude (temperature) + elevation + slope + moisture noise,
 * per the strategy note's Phase 4. Returns linear RGB in [0,1].
 *
 *  - temperature falls with |lat| and with altitude (6.5 K/km lapse rate);
 *    the snowline therefore DROPS toward the poles (ice caps emerge naturally)
 *  - slope (0..1, tan of the terrain gradient vs. its wavelength) pushes
 *    vegetation to bare rock: steep = rock regardless of moisture
 *  - moisture noise drives desert <-> grass <-> forest; wet coasts green up
 *  - ocean: shallow -> deep gradient, waterline exactly at h=0 (Phase 7 will
 *    replace the ocean floor rendering with a real sea surface)
 *
 * Every band boundary is a smoothstep blend, not a hard `if` threshold:
 * adjacent vertices differ by centimetres of height, and a hard cut turned
 * each biome boundary into a jagged staircase of triangles. The layers are
 * composed by successive lerps (lowland -> highland -> tundra -> rock ->
 * snow -> beach) so each transition is C1-smooth in h and slope.
 *
 * `slope` arrives precomputed by the tile builder from the same height field
 * the mesh was displaced with, so shading and geometry can never disagree.
 */
export function terrainColor(
  x: number, y: number, z: number,
  h: number,
  slope = 0,
): RGB {
  const m = terrainMoisture(x, y, z);

  if (h < 0) {
    // ocean: shallow -> deep (smooth)
    const t = smoothstep(0, 3000, -h);
    return lerp3([0.12, 0.32, 0.42], [0.015, 0.06, 0.15], t);
  }

  // temperature: 0 at tropics/sea level, 1 at poles or high altitude.
  // M10.5 retune: real-world snowlines sit at ~2.3 km (lat 38), ~1.4 km
  // (lat 60) and reach sea level near the poles, so the latitude term is a
  // power curve scaled to hit those marks:
  // snowH = 3400 - (|lat|/90)^1.35 * 3400 - h * 0.55.
  const latRad = Math.asin(Math.min(Math.max(y, -1), 1));
  const temp =
    Math.pow(Math.abs(latRad) / (Math.PI / 2), 1.35) * (3400 / 3000) + // latitude term
    h / 6000 * 0.55 -                                                  // lapse-rate term
    m * 0.06;                                                          // weather wobble
  const snowH = 3400 - temp * 3000;                           // snowline (m)

  // lowland base: desert -> grass -> forest by moisture (two smooth blends)
  const tGrass = smoothstep(-0.35, 0.0, m);
  const tForest = smoothstep(0.0, 0.35, m);
  let col = lerp3([0.72, 0.62, 0.36], [0.5, 0.5, 0.28], tGrass);
  col = lerp3(col, [0.16, 0.36, 0.14], tForest);

  // highland: green-brown blend (single muted tone keeps the band smooth)
  col = lerp3(col, [0.38, 0.43, 0.22], smoothstep(400, 1000, h));

  // tundra band just under the snowline
  col = lerp3(col, [0.44, 0.46, 0.32], smoothstep(snowH * 0.35, snowH * 0.62, h));

  // bare rock: steep slopes anywhere, or the band right below the snowline
  const rockW = Math.max(
    smoothstep(0.45, 0.65, slope),
    smoothstep(snowH * 0.7, snowH * 0.9, h),
  );
  col = lerp3(col, [0.45, 0.42, 0.4], rockW);

  // snow / ice caps
  col = lerp3(col, [0.93, 0.94, 0.96], smoothstep(snowH - 250, snowH + 250, h));

  // beach: sand at the waterline, blending into the inland palette
  return lerp3([0.76, 0.7, 0.5], col, smoothstep(2, 40, h));
}

const lerp3 = (a: RGB, b: RGB, t: number): RGB => {
  const k = Math.min(Math.max(t, 0), 1);
  return [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k, a[2] + (b[2] - a[2]) * k];
};
