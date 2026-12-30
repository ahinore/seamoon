//! Earth procedural terrain height, rivers, canyons, cities, forests & biome colors.
//! Exact deterministic port of Seamoon's terrain.ts (6,371 km sphere).

use crate::biome;
use crate::math::DVec3;
use crate::math::{clamp01, lerp3, smoothstep};
use crate::noise::{grad_fbm3, grad_ridged3};

pub const SEED: i32 = 1337;
pub const R_EARTH: f64 = 6_371_000.0;
pub const MAX_ELEV: f64 = 9200.0;

#[derive(Clone, Copy, Debug, Default)]
pub struct RiverCanyonSample {
    pub river: f64,
    pub river_prox: f64,
    pub canyon: f64,
    /// Valleys and gorges, and the bed of the water in them (m, downwards negative).
    pub carve_m: f64,
    pub bed_m: f64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct TerrainFeatures {
    pub river: f64,
    pub canyon: f64,
    pub urban: f64,
    pub forest: f64,
    /// As `biome::ground`.
    pub ground: [f64; 4],
    pub lake: Option<crate::biome::Lake>,
}

#[inline]
pub fn terrain_moisture(x: f64, y: f64, z: f64) -> f64 {
    grad_fbm3(x * 6.0, y * 6.0, z * 6.0, SEED + 555, 3, 0.0, 0.0)
}

#[inline]
pub fn sample_river_and_canyon(
    x: f64, y: f64, z: f64,
    land: f64,
    base_elev: f64,
    moisture: f64,
    spacing: f64,
) -> RiverCanyonSample {
    if land < 0.25 || base_elev < 2.0 {
        return RiverCanyonSample::default();
    }

    let mw = 0.0024;
    let mx = grad_fbm3(x * 165.0 + 4.1, y * 165.0, z * 165.0, SEED + 801, 2, R_EARTH / 165.0, spacing);
    let my = grad_fbm3(x * 165.0, y * 165.0 + 9.3, z * 165.0, SEED + 802, 2, R_EARTH / 165.0, spacing);
    let mz = grad_fbm3(x * 165.0, y * 165.0, z * 165.0 + 2.7, SEED + 803, 2, R_EARTH / 165.0, spacing);
    let rx = x + mx * mw;
    let ry = y + my * mw;
    let rz = z + mz * mw;

    let r_main = grad_fbm3(rx * 52.0, ry * 52.0, rz * 52.0, SEED + 811, 3, R_EARTH / 52.0, spacing);
    let d_main = r_main.abs();

    let r_trib = grad_fbm3(rx * 145.0, ry * 145.0, rz * 145.0, SEED + 829, 2, R_EARTH / 145.0, spacing);
    let d_trib = r_trib.abs();

    let canyon_reg = smoothstep(
        0.04, 0.36,
        grad_fbm3(x * 16.0, y * 16.0, z * 16.0, SEED + 853, 3, R_EARTH / 16.0, spacing),
    );
    let highland_gate = smoothstep(140.0, 520.0, base_elev);
    let canyon_mask = canyon_reg * highland_gate * smoothstep(0.45, 0.85, land);

    let lowland_t = 1.0 - smoothstep(8.0, 120.0, base_elev);
    let upland_t = 1.0 - smoothstep(100.0, 520.0, base_elev);
    let estuary_t = (1.0 - smoothstep(2.0, 48.0, base_elev)) * smoothstep(0.16, 0.52, land);
    let main_water_w = 0.0014 + 0.0018 * upland_t + 0.0046 * lowland_t * lowland_t + 0.0028 * estuary_t;
    let main_water = (1.0 - smoothstep(main_water_w * 0.35, main_water_w, d_main)) * smoothstep(0.18, 0.58, land);

    let trib_gate = smoothstep(-0.08, 0.24, moisture) * (1.0 - smoothstep(420.0, 1100.0, base_elev));
    let trib_w = 0.0012 + 0.0022 * lowland_t;
    let trib_water = (1.0 - smoothstep(trib_w * 0.35, trib_w, d_trib)) * trib_gate * smoothstep(0.45, 0.80, land);

    let alt_water_fade = 1.0 - smoothstep(1350.0, 1950.0, base_elev);
    let river = clamp01(main_water.max(trib_water * 0.92) * alt_water_fade);
    let river_prox = clamp01(
        (1.0 - smoothstep(0.010, 0.085, d_main))
            .max((1.0 - smoothstep(0.008, 0.045, d_trib)) * trib_gate * 0.75)
            * alt_water_fade,
    );

    let valley_outer = 1.0 - smoothstep(main_water_w * 0.7, 0.058, d_main);
    let normal_carve = (base_elev - 2.2).min(16.0 + 0.14 * base_elev) * valley_outer * valley_outer;

    let gorge_outer = 1.0 - smoothstep(main_water_w * 0.8, 0.036, d_main);
    let gorge_inner = 1.0 - smoothstep(main_water_w * 0.6, 0.016, d_main);
    let terraced = gorge_outer + 0.085 * (gorge_outer * std::f64::consts::PI * 8.0).sin() * gorge_outer * (1.0 - gorge_outer);
    let max_gorge = (base_elev - 14.0).max(0.0).min(680.0);
    let gorge_carve = max_gorge * clamp01(terraced * 0.76 + gorge_inner * 0.24) * canyon_mask;

    let trib_outer = 1.0 - smoothstep(0.004, 0.024, d_trib);
    let trib_carve = (base_elev - 6.0).max(0.0).min(140.0) * trib_outer * trib_outer * (0.25 * trib_gate + 0.65 * canyon_mask);

    let bed_cut = (base_elev - 2.0).max(0.0).min(18.0) * river;
    // Excavate coastal river mouths smoothly below sea level so the real ocean flows seamlessly into the estuary!
    let estuary_cut = (12.0 + 0.35 * base_elev.max(0.0)) * river * estuary_t;
    let carve_m = -normal_carve.max(gorge_carve).max(trib_carve);
    let bed_m = -bed_cut * 0.35 - estuary_cut;

    let canyon_wall = clamp01(
        canyon_mask * smoothstep(0.004, 0.012, d_main) * (1.0 - smoothstep(0.030, 0.042, d_main)) * 1.40
            + canyon_mask * smoothstep(0.003, 0.009, d_trib) * (1.0 - smoothstep(0.019, 0.028, d_trib)) * 0.85,
    );

    RiverCanyonSample { river, river_prox, canyon: canyon_wall, carve_m, bed_m }
}

#[inline]
fn coastal_breakup(x: f64, y: f64, z: f64, c: f64, spacing: f64) -> f64 {
    let shore_d = (c - 0.08).abs();
    if shore_d >= 0.12 {
        return 0.0;
    }
    let band = 1.0 - smoothstep(0.02, 0.12, shore_d);
    let wx = grad_fbm3(x * 26.0 + 4.1, y * 26.0, z * 26.0, SEED + 1201, 1, R_EARTH / 26.0, spacing);
    let wy = grad_fbm3(x * 26.0, y * 26.0 + 9.3, z * 26.0, SEED + 1202, 1, R_EARTH / 26.0, spacing);
    let wz = grad_fbm3(x * 26.0, y * 26.0, z * 26.0 + 2.7, SEED + 1203, 1, R_EARTH / 26.0, spacing);
    let qx = x + wx * 0.0042;
    let qy = y + wy * 0.0042;
    let qz = z + wz * 0.0042;

    let r_coarse = grad_ridged3(qx * 90.0, qy * 90.0, qz * 90.0, SEED + 1211, 3, R_EARTH / 90.0, spacing);
    let r_fine = grad_ridged3(qx * 265.0, qy * 265.0, qz * 265.0, SEED + 1217, 1, R_EARTH / 265.0, spacing);
    // Zero-mean coastal indentation around RIDGED_MEAN (0.55) so shorelines refine smoothly with distance
    // without breaking peninsulas apart or shifting macro coastlines across LOD levels!
    let breakup = (r_coarse - 0.55) * 1.05 + (r_fine - 0.55) * 0.32;
    breakup * band * 0.032
}

/// Height of the ground above the sea (m), or of the sea floor.
pub fn terrain_height(x: f64, y: f64, z: f64, spacing: f64) -> f64 {
    let d = DVec3::new(x, y, z);
    let h = dry_height(d, spacing);
    if h < 30.0 || spacing > 400.0 {
        return h;
    }
    match biome::lake_at(d, |c| dry_height(c, 60.0), |c| terrain_moisture(c.x, c.y, c.z)) {
        // Under the water the bed is drawn as the surface
        Some((_, level, _, shore)) => h + (level - h) * shore * shore * (3.0 - 2.0 * shore),
        None => h,
    }
}

/// Water standing in a marsh, 0..1. `level` is `biome::ground_if_level`. The slope is that of the country, not of the mesh
/// that is being made: were it the latter, water would come and go with the distance it is seen from.
fn marsh_water(d: DVec3, level: &[f64; 4]) -> f64 {
    if level[1] <= 0.3 {
        return 0.0;
    }
    if biome::pools(d.x, d.y, d.z, 0.0) <= 0.0 {
        return 0.0;
    }
    biome::pools(d.x, d.y, d.z, smoothstep(0.035, 0.12, country_slope(d))) * smoothstep(0.3, 0.6, level[1])
}

/// Slope over 150 m, whoever asks.
fn country_slope(d: DVec3) -> f64 {
    const LEVEL: u8 = 16;
    fn node(key: (u8, i32, i32)) -> f32 {
        crate::settlement::cached!(20_000, (u8, i32, i32), key, f32, {
            let n = (1u32 << LEVEL) as f64;
            let d = crate::tiles::cube_to_sphere_dir(key.0, key.1 as f64 / n * 2.0 - 1.0, key.2 as f64 / n * 2.0 - 1.0);
            let (e, n) = crate::settlement::hub_frame(d);
            let at = |v: DVec3, m: f64| dry_height(d.add(v.scale(m / R_EARTH)).normalize(), 60.0);
            ((at(e, 75.0) - at(e, -75.0)) / 150.0).hypot((at(n, 75.0) - at(n, -75.0)) / 150.0) as f32
        })
    }
    let (face, u, v) = crate::tiles::face_spot(d);
    let n = (1u32 << LEVEL) as f64;
    let (x, y) = ((u + 1.0) * 0.5 * n, (v + 1.0) * 0.5 * n);
    let (i, j) = (x.floor(), y.floor());
    let (fx, fy) = (x - i, y - j);
    let at = |a: i32, b: i32| node((face, i as i32 + a, j as i32 + b)) as f64;
    let (a, b) = (at(0, 0) + (at(1, 0) - at(0, 0)) * fx, at(0, 1) + (at(1, 1) - at(0, 1)) * fx);
    a + (b - a) * fy
}

/// Without lakes.
fn dry_height(d: DVec3, spacing: f64) -> f64 {
    crate::wonders::shape(d, crate::coasts::shape(d, biome::raise(d, base_height(d.x, d.y, d.z, spacing), spacing), spacing), spacing)
}

/// Continents, mountains, valleys and rivers, before anything special is put there.
pub(crate) fn base_height(x: f64, y: f64, z: f64, spacing: f64) -> f64 {
    let (mut draped, mut dry) = land_height(x, y, z, spacing);
    if let Some(b) = crate::basin::near(DVec3::new(x, y, z)).filter(|_| spacing < 6000.0) {
        let d = DVec3::new(x, y, z);
        let (w, plain) = (b.hold(d), b.ground(d, spacing));
        draped += (plain - draped) * w;
        dry += (plain - dry) * w;
    }
    if draped < -400.0 || draped > 1400.0 || spacing > 400.0 || crate::rivers::unseen() {
        return draped;
    }
    let d = DVec3::new(x, y, z);
    // Asked first: to look for a river takes ten times as long
    if crate::rivers::left_to_a_town(d) {
        return draped;
    }
    if draped == dry && !crate::rivers::near(d).iter().any(|s| s.is_some()) {
        return draped;
    }
    let share = crate::rivers::share(d);
    if share <= 0.0 {
        return draped;
    }
    draped + (crate::rivers::carve(d, dry) - draped) * share
}

/// The land twice: with water that follows the ground up and down, as it is around the towns, and with the valleys
/// only, which `rivers` then lays its water into.
pub(crate) fn land_height(x: f64, y: f64, z: f64, spacing: f64) -> (f64, f64) {
    let c_raw = grad_fbm3(x * 1.4, y * 1.4, z * 1.4, SEED, 4, R_EARTH / 1.4, spacing);
    let c = c_raw + coastal_breakup(x, y, z, c_raw, spacing);
    let land = smoothstep(0.05, 0.13, c);

    // Fast path for deep ocean: skip all highland/mountain/river noise!
    if land < 1e-4 {
        let wx = grad_fbm3(x * 5.5 + 11.3, y * 5.5, z * 5.5, SEED + 901, 3, R_EARTH / 5.5, spacing);
        let wy = grad_fbm3(x * 5.5, y * 5.5 + 7.7, z * 5.5, SEED + 902, 3, R_EARTH / 5.5, spacing);
        let wz = grad_fbm3(x * 5.5, y * 5.5, z * 5.5 + 3.1, SEED + 903, 3, R_EARTH / 5.5, spacing);
        let px = x + wx * 0.02;
        let py = y + wy * 0.02;
        let pz = z + wz * 0.02;
        let trench = grad_ridged3(px * 14.0, py * 14.0, pz * 14.0, SEED + 611, 4, R_EARTH / 14.0, spacing);
        let floor = -900.0 - 2600.0 * smoothstep(0.0, -0.6, c) - 6500.0 * smoothstep(0.55, 0.95, trench);
        return (floor, floor);
    }

    let wx = grad_fbm3(x * 5.5 + 11.3, y * 5.5, z * 5.5, SEED + 901, 3, R_EARTH / 5.5, spacing);
    let wy = grad_fbm3(x * 5.5, y * 5.5 + 7.7, z * 5.5, SEED + 902, 3, R_EARTH / 5.5, spacing);
    let wz = grad_fbm3(x * 5.5, y * 5.5, z * 5.5 + 3.1, SEED + 903, 3, R_EARTH / 5.5, spacing);
    let px = x + wx * 0.02;
    let py = y + wy * 0.02;
    let pz = z + wz * 0.02;

    let m_raw = grad_ridged3(px * 18.0, py * 18.0, pz * 18.0, SEED + 77, 6, R_EARTH / 18.0, spacing);
    let ridge = smoothstep(0.50, 0.88, m_raw);
    let m = ridge * ridge;
    let tectonic = smoothstep(
        0.02, 0.36,
        grad_fbm3(px * 4.2, py * 4.2, pz * 4.2, SEED + 223, 3, R_EARTH / 4.2, spacing),
    );
    let coastal_margin = smoothstep(0.062, 0.20, c);
    let mountain_mask = land * coastal_margin * tectonic;

    let massif_raw = grad_ridged3(px * 95.0, py * 95.0, pz * 95.0, SEED + 503, 5, R_EARTH / 95.0, spacing);
    let massif = smoothstep(0.42, 0.88, massif_raw).powf(1.6);
    let fjord_raw = grad_ridged3(px * 320.0, py * 320.0, pz * 320.0, SEED + 509, 5, R_EARTH / 320.0, spacing);
    let fjord_ridge = smoothstep(0.36, 0.86, fjord_raw).powf(1.5);
    let coastal_alpine = land * smoothstep(0.052, 0.12, c) * (0.25 + 0.75 * tectonic) * (0.55 * massif + 0.75 * fjord_ridge);

    let d = grad_fbm3(px * 140.0, py * 140.0, pz * 140.0, SEED + 191, 5, R_EARTH / 140.0, spacing);
    let g = grad_fbm3(px * 900.0, py * 900.0, pz * 900.0, SEED + 417, 5, R_EARTH / 900.0, spacing);
    let f = grad_fbm3(px * 6000.0, py * 6000.0, pz * 6000.0, SEED + 313, 4, R_EARTH / 6000.0, spacing);
    let erosion = 1.0 - 0.75 * mountain_mask * m;
    let u = grad_fbm3(px * 48000.0, py * 48000.0, pz * 48000.0, SEED + 733, 4, R_EARTH / 48000.0, spacing);

    let ocean = if land < 0.9999 {
        let trench = grad_ridged3(px * 14.0, py * 14.0, pz * 14.0, SEED + 611, 4, R_EARTH / 14.0, spacing);
        -900.0 - 2600.0 * smoothstep(0.0, -0.6, c) - 6500.0 * smoothstep(0.55, 0.95, trench)
    } else {
        0.0
    };

    let talus_elev = if mountain_mask > 0.02 && m > 0.10 {
        let spur_raw = grad_ridged3(px * 58.0, py * 58.0, pz * 58.0, SEED + 641, 3, R_EARTH / 58.0, spacing);
        let spur = smoothstep(0.34, 0.82, spur_raw);
        let alpine = mountain_mask * smoothstep(0.14, 0.62, m);
        alpine * (190.0 + 520.0 * (spur - 0.45))
    } else {
        0.0
    };

    let mut base_elev = 75.0 * land
        + 8600.0 * mountain_mask * m
        + 3600.0 * coastal_alpine
        + 520.0 * (d * 0.5 + 0.5) * land
        + 280.0 * (g * 0.5 + 0.5) * land
        + talus_elev;
    let high = crate::crest::share(base_elev);
    if high > 0.0 {
        let old = base_elev;
        base_elev += high * (crate::crest::relief(DVec3::new(x, y, z), spacing) - 2000.0 * land * (0.25 + 0.75 * tectonic) * (fjord_ridge - 0.17));
        // Valleys are cut into the mountains, not below their foot
        let floor = 700.0 + 0.30 * (old - 1000.0);
        let t = (base_elev - floor) / 260.0;
        base_elev = floor + 260.0 * if t > 1.0 { t } else if t < -1.0 { 0.0 } else { (t + 1.0) * (t + 1.0) * 0.25 };
    }

    let crag_boost = 0.3 + 0.7 * smoothstep(200.0, 2500.0, base_elev);
    let crags = 45.0 * f * land * erosion * crag_boost;
    let raw_elev = base_elev + crags;
    let micro = 6.0 * u * land * smoothstep(5.0, 60.0, raw_elev);
    let mut land_elev = raw_elev + micro;
    let dry;

    if land > 0.16 && land_elev > 0.5 {
        let moist = terrain_moisture(x, y, z);
        let (dunes, marsh, salt) = biome::regions(x, y, z, moist, mountain_mask * m + coastal_alpine);
        let flat = marsh.max(salt) * smoothstep(0.55, 0.95, land);
        if flat > 0.0 {
            // Next to no relief, but for a hand's breadth between pool and tussock
            let table = (75.0 + 520.0 * (d * 0.09 + 0.5) + 140.0) * land + 1.6 * u * marsh;
            land_elev += (table - land_elev) * flat;
        }
        if dunes > 0.0 {
            land_elev += biome::dune(x, y, z, spacing) * dunes * smoothstep(8.0, 40.0, land_elev);
        }
        let rc = sample_river_and_canyon(x, y, z, land, land_elev, moist, spacing);
        // Allow coastal river mouths to dip smoothly down to -10 m below sea level so there is ZERO
        // cliff/sandbar wall where river meets ocean!
        let min_bed = if rc.river > 0.08 && land_elev < 48.0 {
            let et = (1.0 - smoothstep(2.0, 48.0, land_elev)) * smoothstep(0.08, 0.58, rc.river);
            1.5 * (1.0 - et) - 10.0 * et
        } else {
            1.5
        };
        dry = (land_elev + rc.carve_m).max(1.5);
        land_elev = (land_elev + rc.carve_m + rc.bed_m).max(min_bed);
    } else {
        dry = land_elev;
    }

    (land * land_elev + (1.0 - land) * ocean, land * dry + (1.0 - land) * ocean)
}

/// Rivers strictly flow in lowland/valley floors and NEVER climb uphill across high mountain ridges!
fn river_surface(river: f64, h: f64, slope: f64) -> f64 {
    let elev_river_gate = 1.0 - smoothstep(210.0, 420.0, h);
    // Steep ground narrows a river to a thin stream, except in the last metres above the sea: there the bed
    // dips under the tide, and pinching the water off would leave a bar of dry sand across the mouth
    let slope_pinch = smoothstep(0.025, 0.10, slope) * smoothstep(3.0, 16.0, h);
    let thin_stream = smoothstep(0.72, 0.96, river);
    clamp01(
        (river * (1.0 - slope_pinch) + thin_stream * slope_pinch * (1.0 - smoothstep(0.11, 0.22, slope)))
            * elev_river_gate,
    )
}

/// River water around sea level, continued out over the drowned channel, so the sea can take over from the
/// river without a seam. Agrees with `terrain_features().river` above the waterline.
pub fn river_mouth(x: f64, y: f64, z: f64, h: f64) -> f64 {
    if !(-70.0..12.0).contains(&h) {
        return 0.0;
    }
    let c_raw = grad_fbm3(x * 1.4, y * 1.4, z * 1.4, SEED, 4, 0.0, 0.0);
    let land = smoothstep(0.05, 0.13, c_raw + coastal_breakup(x, y, z, c_raw, 0.0));
    let rc = sample_river_and_canyon(x, y, z, land, h.max(2.0), terrain_moisture(x, y, z), 0.0);
    // Thins out over the deepening channel, so the river never ends at a line
    let share = crate::rivers::share(DVec3::new(x, y, z));
    let water = river_surface(rc.river, h, 0.0) * (1.0 - share) + crate::rivers::water(DVec3::new(x, y, z)) * share;
    water * (1.0 - smoothstep(30.0, 70.0, -h)) * (1.0 - crate::coasts::hold(DVec3::new(x, y, z)))
}

/// Water, bare rock and how little is left of the usual rivers where the land has a shape of its own.
fn own_cover(d: DVec3) -> Option<(f64, f64, f64)> {
    crate::wonders::cover(d).or_else(|| Some(crate::coasts::hold(d)).filter(|h| *h > 0.0).map(|h| (0.0, 0.0, h)))
}

pub fn terrain_features(
    x: f64, y: f64, z: f64,
    h: f64,
    slope: f64,
    moisture: f64,
) -> TerrainFeatures {
    if h <= 0.5 {
        return TerrainFeatures::default();
    }

    let c_raw = grad_fbm3(x * 1.4, y * 1.4, z * 1.4, SEED, 4, 0.0, 0.0);
    let c = c_raw + coastal_breakup(x, y, z, c_raw, 0.0);
    let land = smoothstep(0.05, 0.13, c);
    let mut rc = sample_river_and_canyon(x, y, z, land, h.max(2.0), moisture, 0.0);
    let mut water = river_surface(rc.river, h, slope);
    let levelled = crate::rivers::water(DVec3::new(x, y, z));
    if water > 0.0 || levelled > 0.0 || rc.river > 0.0 {
        let share = crate::rivers::share(DVec3::new(x, y, z));
        water += (levelled - water) * share;
        rc.river += (levelled - rc.river) * share;
    }
    let own = own_cover(DVec3::new(x, y, z));
    if let Some((_, rock, hold)) = own {
        water *= 1.0 - hold;
        rc.river *= 1.0 - hold;
        rc.river_prox *= 1.0 - hold;
        rc.canyon = (rc.canyon * (1.0 - hold)).max(rock);
    }

    // Nothing but jungle and its river
    let basin = crate::basin::hold(DVec3::new(x, y, z));
    rc.canyon *= 1.0 - basin;

    let lat_rad = y.clamp(-1.0, 1.0).asin();
    let lat_norm = lat_rad.abs() / (std::f64::consts::PI * 0.5);
    let temp = lat_norm.powf(1.35) * (3400.0 / 3000.0) + (h / 6000.0) * 0.55 - moisture * 0.06;
    let snow_h = 3400.0 - temp * 3000.0;
    let spot = DVec3::new(x, y, z);
    let level = biome::ground_if_level(spot, h, moisture);
    let ground = biome::on_slope(level, slope);
    let lake = biome::lake_at(spot, |c| dry_height(c, 60.0), |c| terrain_moisture(c.x, c.y, c.z));
    let still = lake.map_or(0.0, |l| l.2).max(marsh_water(spot, &level));
    let still = own.map_or(still, |o| (still * (1.0 - o.2)).max(o.0));

    let mut urban = 0.0;
    // Realistic urban siting: strictly INLAND above the sandy beach band (h >= 24m),
    // on buildable flat plains & gentle valley terraces (slope < 0.13), clear of riverbeds & canyons!
    if h >= 24.0 && h < 920.0 && slope < 0.13 && lat_norm < 0.72 && rc.river.max(still) < 0.10 && rc.canyon < 0.14 && ground[2] < 0.1 {
        let hab_lat = 1.0 - smoothstep(0.56, 0.72, lat_norm);
        let hab_slope = 1.0 - smoothstep(0.045, 0.125, slope);
        let hab_elev = smoothstep(24.0, 40.0, h) * (1.0 - smoothstep(450.0, 920.0, h));
        let hab_moist = smoothstep(-0.55, -0.10, moisture);
        // Coastal-adjacent inland terrace bonus (peaks at 40..150m, strictly 0 on sandy beach < 26m!)
        let coast_bonus = 0.22 * smoothstep(26.0, 42.0, h) * (1.0 - smoothstep(75.0, 175.0, h));
        // River-valley trade bonus BESIDE rivers, strictly 0 inside riverbeds/wet banks!
        let river_bonus = 0.28 * rc.river_prox * (1.0 - smoothstep(0.02, 0.09, rc.river));

        let reg_pop = grad_fbm3(x * 22.0, y * 22.0, z * 22.0, SEED + 911, 3, 0.0, 0.0);
        let city_blob = grad_fbm3(x * 175.0, y * 175.0, z * 175.0, SEED + 929, 3, 0.0, 0.0);
        let raw_metro = (reg_pop * 0.45 + city_blob * 0.55) + coast_bonus + river_bonus;
        urban = smoothstep(0.16, 0.50, raw_metro) * hab_lat * hab_slope * hab_elev * hab_moist * (1.0 - basin);
    }

    let mut forest = 0.0;
    if h >= 4.0 && h < snow_h * 0.72 && slope < 0.46 && rc.river.max(still) < 0.25 && rc.canyon < 0.30 && urban < 0.24 && ground[2] < 0.5 {
        let f_patch = grad_fbm3(x * 360.0, y * 360.0, z * 360.0, SEED + 777, 3, 0.0, 0.0);
        let f_glade = grad_fbm3(x * 1350.0, y * 1350.0, z * 1350.0, SEED + 787, 2, 0.0, 0.0);
        // Steep shores were never cleared
        let wild = 0.24 * crate::coasts::hold(spot);
        let woodland = smoothstep(-0.02, 0.22, f_patch * 0.72 + f_glade * 0.28 + wild + 0.75 * basin);
        let moist_gate = smoothstep(-0.06, 0.22, moisture + rc.river_prox * 0.16 + 0.25 * basin);
        let slope_gate = 1.0 - smoothstep(0.30 + 0.4 * wild, 0.46, slope);
        let alt_gate = smoothstep(4.0, 12.0, h) * (1.0 - smoothstep(snow_h * 0.52, snow_h * 0.70, h)) * smoothstep(0.14, 0.22, biome::warmth(y, h));
        let clear_city = 1.0 - smoothstep(0.10, 0.22, urban);
        let clear_river = 1.0 - smoothstep(0.08, 0.25, rc.river);
        forest = clamp01(woodland * moist_gate * slope_gate * alt_gate * clear_city * clear_river);
    }

    TerrainFeatures {
        river: water.max(still),
        canyon: rc.canyon,
        urban: clamp01(urban),
        forest: forest * (1.0 - 0.75 * ground[1]),
        ground,
        lake: lake.map(|l| l.0),
    }
}

/// Water that stands at a place, of lakes, pools and the great wonders, 0..1: from about 0.4 on it is drawn.
pub fn still_water(d: DVec3, h: f64) -> f64 {
    let moist = |c: DVec3| terrain_moisture(c.x, c.y, c.z);
    let lake = biome::lake_at(d, |c| dry_height(c, 60.0), moist).map_or(0.0, |l| l.2);
    let still = lake.max(marsh_water(d, &biome::ground_if_level(d, h, moist(d))));
    own_cover(d).map_or(still, |o| (still * (1.0 - o.2)).max(o.0))
}

/// Height at which half of the ground is under snow.
pub fn snow_line(y: f64, h: f64, moisture: f64) -> f64 {
    let lat = y.clamp(-1.0, 1.0).asin().abs() / (std::f64::consts::PI * 0.5);
    3400.0 - (lat.powf(1.35) * (3400.0 / 3000.0) + (h / 6000.0) * 0.55 - moisture * 0.06) * 3000.0
}

/// Colour of the ground, snow and all.
pub fn terrain_color(x: f64, y: f64, z: f64, h: f64, slope: f64, moisture: f64) -> [f32; 3] {
    let snow_h = snow_line(y, h, moisture);
    let snow = if h > 0.0 { smoothstep(snow_h - 250.0, snow_h + 250.0, h) * (1.0 - smoothstep(0.7, 1.1, slope)) } else { 0.0 };
    lerp3(bare_color(x, y, z, h, slope, moisture), [0.93, 0.94, 0.96], snow)
}

/// Colour of the ground under the snow, which the shader lays over it.
pub fn bare_color(x: f64, y: f64, z: f64, h: f64, slope: f64, moisture: f64) -> [f32; 3] {
    if h < 0.0 {
        let t = smoothstep(0.0, 3000.0, -h);
        return lerp3([0.12, 0.32, 0.42], [0.015, 0.06, 0.15], t);
    }
    let snow_h = snow_line(y, h, moisture);

    let t_grass = smoothstep(-0.35, 0.0, moisture);
    let t_forest = smoothstep(0.0, 0.35, moisture);
    let warm = biome::warmth(y, h);
    let mut col = lerp3([0.72, 0.62, 0.36], [0.42, 0.46, 0.20], t_grass);
    // Red rock in the hot deserts, gold in the savanna, deep green in the rainforest
    col = lerp3(col, [0.62, 0.36, 0.22], smoothstep(0.42, 0.60, warm) * smoothstep(-0.12, -0.24, moisture) * 0.8);
    let gold = smoothstep(0.57, 0.68, warm) * t_grass * (1.0 - t_forest);
    col = lerp3(col, [0.56, 0.46, 0.20], gold * 0.7);
    col = lerp3(col, lerp3([0.16, 0.36, 0.14], [0.08, 0.25, 0.07], smoothstep(0.66, 0.78, warm)), t_forest);
    col = lerp3(col, [0.34, 0.31, 0.19], smoothstep(0.24, 0.12, warm) * 0.75);
    col = lerp3(col, [0.38, 0.43, 0.22], smoothstep(400.0, 1000.0, h) * (1.0 - gold));
    col = lerp3(col, [0.44, 0.46, 0.32], smoothstep(snow_h * 0.35, snow_h * 0.62, h));

    let rock_w = smoothstep(0.45, 0.65, slope).max(smoothstep(snow_h * 0.7, snow_h * 0.9, h));
    col = lerp3(col, [0.45, 0.42, 0.40], rock_w);
    let g = biome::ground(DVec3::new(x, y, z), h, slope, moisture);
    col = lerp3(col, [0.80, 0.56, 0.32], g[0]);
    col = lerp3(col, [0.23, 0.28, 0.13], g[1] * 0.8);
    col = lerp3(lerp3([0.76, 0.70, 0.50], col, smoothstep(2.0, 40.0, h)), [0.89, 0.88, 0.85], g[3]);
    lerp3(col, [0.10, 0.092, 0.09], g[2].min(1.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pools of the marshes are there whatever mesh asks, never on a hillside, and there are some.
    #[test]
    fn pools_do_not_depend_on_the_mesh() {
        let mut wet = 0;
        for i in 0..1_500_000 {
            let k = i as f64;
            let (y, a) = (1.0 - 2.0 * ((k * 0.754877666246693) % 1.0), k * 0.569840290998053 * std::f64::consts::TAU);
            let r = (1.0 - y * y).sqrt();
            let d = DVec3::new(r * a.cos(), y, r * a.sin());
            let m = terrain_moisture(d.x, d.y, d.z);
            if biome::regions(d.x, d.y, d.z, m, 0.0).1 < 0.6 || biome::pools(d.x, d.y, d.z, 0.0) < 0.8 {
                continue;
            }
            let h = terrain_height(d.x, d.y, d.z, 5.45);
            if h < 4.0 || crate::rivers::near(d).iter().any(|s| s.is_some()) || crate::wonders::near(d).is_some() || biome::lake(d).is_some() {
                continue;
            }
            let (e, n) = crate::settlement::hub_frame(d);
            let up = |v: DVec3| (dry_height(d.add(v.scale(100.0 / R_EARTH)).normalize(), 60.0) - dry_height(d.add(v.scale(-100.0 / R_EARTH)).normalize(), 60.0)) / 200.0;
            let still = still_water(d, h);
            assert!(still < 0.4 || up(e).hypot(up(n)) < 0.12, "water on a slope of {}", up(e).hypot(up(n)));
            let near = terrain_features(d.x, d.y, d.z, h, 0.0, m).river;
            for slope in [0.03, 0.08, 0.2] {
                let far = terrain_features(d.x, d.y, d.z, h, slope, m).river;
                assert!(near < 0.4 || far >= near - 1e-9, "{near} close by, {far} from afar");
            }
            wet += (still > 0.5) as u32;
        }
        assert!(wet > 500, "only {wet} pools");
    }
}
