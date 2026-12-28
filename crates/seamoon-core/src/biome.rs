//! Climates, and the landforms that give each its own ground: dunes, salt pans, marshes, lakes, volcanoes and atolls.
//!
//! Everything is a function of the place alone, so terrain, trees, plants and animals agree without talking.

use crate::math::{smoothstep, DVec3};
use crate::noise::{grad_fbm3, grad_ridged3, hash3a};
use crate::terrain::{R_EARTH, SEED};

/// 1 on a tropical coast, 0 where the year is mostly frost, less on the ice caps.
pub fn warmth(d_y: f64, h: f64) -> f64 {
    let lat = d_y.clamp(-1.0, 1.0).asin().abs() / std::f64::consts::FRAC_PI_2;
    1.0 - lat.powf(1.35) * 1.13 - h.max(0.0) / 6000.0 * 0.9
}

/// A single spot in some of the cells of a grid through the globe.
#[derive(Clone, Copy, Debug)]
pub struct Spot {
    pub dir: DVec3,
    pub dist: f64,
    pub rnd: [f64; 3],
}

/// The spot of the cell around `d`, if there is one within `reach` metres. Never misses one beyond the cell's border.
pub(crate) fn spot(d: DVec3, cell_m: f64, reach: f64, share: f64, salt: i32) -> Option<Spot> {
    let k = R_EARTH / cell_m;
    let c = [(d.x * k).floor(), (d.y * k).floor(), (d.z * k).floor()];
    let h = |n: i32| hash3a(c[0] as i32, c[1] as i32, c[2] as i32, SEED + salt + n);
    if h(0) > share {
        return None;
    }
    let q = DVec3::new(c[0] + 0.25 + 0.5 * h(1), c[1] + 0.25 + 0.5 * h(2), c[2] + 0.25 + 0.5 * h(3)).normalize();
    let edge = reach / cell_m;
    if [q.x * k - c[0], q.y * k - c[1], q.z * k - c[2]].iter().any(|v| *v < edge || *v > 1.0 - edge) {
        return None;
    }
    let dist = q.dist(d) * R_EARTH;
    (dist < reach).then(|| Spot { dir: q, dist, rnd: [h(4), h(5), h(6)] })
}

/// Broad regions that are smooth as a table: marshes where it rains, salt pans where it does not.
fn plain(x: f64, y: f64, z: f64) -> f64 {
    grad_fbm3(x * 34.0 + 3.7, y * 34.0, z * 34.0, SEED + 1301, 2, 0.0, 0.0)
}

/// Shares of `(dunes, marsh, salt pan)` of open country, before any relief is known.
pub fn regions(x: f64, y: f64, z: f64, moist: f64, rugged: f64) -> (f64, f64, f64) {
    let calm = 1.0 - smoothstep(0.02, 0.10, rugged);
    if calm <= 0.0 || (-0.16..0.10).contains(&moist) {
        return (0.0, 0.0, 0.0);
    }
    let p = plain(x, y, z);
    if moist > 0.0 {
        let warm = smoothstep(0.02, 0.16, warmth(y, 300.0));
        return (0.0, calm * warm * smoothstep(0.10, 0.17, moist) * smoothstep(0.10, 0.19, p), 0.0);
    }
    let warm = smoothstep(0.42, 0.55, warmth(y, 300.0));
    let dry = smoothstep(-0.16, -0.23, moist) * calm;
    let mild = smoothstep(0.32, 0.44, warmth(y, 300.0));
    (dry * warm * smoothstep(0.08, -0.02, p), 0.0, dry * mild * smoothstep(0.15, 0.22, p))
}

/// Height of the dunes above the sand between them (m).
pub fn dune(x: f64, y: f64, z: f64, spacing: f64) -> f64 {
    let bend = grad_fbm3(x * 5200.0, y * 5200.0, z * 5200.0, SEED + 1311, 1, 0.0, 0.0) * 1.1e-4;
    let (k, wl) = (R_EARTH / 520.0, 520.0);
    let r = grad_ridged3((x + bend) * k, (y - bend) * k * 1.6, (z + bend) * k, SEED + 1313, 2, wl, spacing);
    34.0 * smoothstep(0.30, 0.95, r).powf(1.3)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Cone {
    /// On land or out of the deep sea.
    Volcano,
    Atoll,
}

/// The volcano or atoll here: `(kind, spot, radius)`. `h` is the height without it.
pub fn cone(d: DVec3) -> Option<(Cone, Spot, f64)> {
    let s = spot(d, 420_000.0, 24_000.0, 0.62, 1401)?;
    let kind = if s.rnd[0] < 0.62 { Cone::Volcano } else { Cone::Atoll };
    let r = match kind {
        Cone::Volcano => 9_000.0 + 7_000.0 * s.rnd[1],
        Cone::Atoll => 2_200.0 + 2_600.0 * s.rnd[1],
    };
    Some((kind, s, r))
}

const CRATER_M: f64 = 520.0;

/// Is it a live one, with lava?
pub fn erupts(s: &Spot) -> bool {
    s.rnd[2] > 0.35
}

/// Raise volcanoes and atolls on the height `h`; `deep` is how far the ground around lies under the sea.
pub fn raise(d: DVec3, h: f64, spacing: f64) -> f64 {
    let Some((kind, s, r)) = cone(d) else { return h };
    if spacing > 3000.0 && kind == Cone::Atoll {
        return h;
    }
    match kind {
        Cone::Volcano => {
            let sea = smoothstep(-60.0, -900.0, h);
            // From the sea floor it takes a wider foot, but only so much shows above the water
            let r = r * (1.0 + 0.45 * sea);
            if s.dist > r {
                return h;
            }
            let t = s.dist / r;
            let gully = grad_ridged3(d.x * 5000.0, d.y * 5000.0, d.z * 5000.0, SEED + 1411, 3, R_EARTH / 5000.0, spacing) - 0.5;
            let rise = (1500.0 + 1300.0 * s.rnd[1]) * (1.0 - sea) + (900.0 + 700.0 * s.rnd[1] - h) * sea;
            let slope = (1.0 - t).powf(1.0 + 0.9 * (1.0 - sea)) * rise;
            let rim = CRATER_M / r;
            let mut y = slope + gully * 210.0 * smoothstep(0.0, 0.15, t) * smoothstep(1.0, 0.7, t);
            if t < rim * 1.4 {
                // The bowl: steep walls, flat floor
                let lip = (1.0 - rim).powf(1.0 + 0.9 * (1.0 - sea)) * rise;
                let bowl = lip - 210.0 * (1.0 - smoothstep(0.35 * rim, rim, t));
                y = y + (bowl - y) * (1.0 - smoothstep(rim, rim * 1.4, t));
            }
            // On high mountains only a small one fits
            let room = if sea > 0.0 { 1.0 } else { 1.0 - 0.85 * smoothstep(900.0, 3200.0, h) };
            h + y * room
        }
        Cone::Atoll => {
            if h > -500.0 || s.dist > r * 3.4 {
                return h;
            }
            let wob = grad_fbm3(d.x * 3200.0, d.y * 3200.0, d.z * 3200.0, SEED + 1421, 3, R_EARTH / 3200.0, spacing);
            let q = s.dist / r + wob * 0.16;
            let isle = grad_fbm3(d.x * 7800.0, d.y * 7800.0, d.z * 7800.0, SEED + 1423, 2, R_EARTH / 7800.0, spacing);
            let ring = -1.6 + 15.0 * isle.max(-0.10);
            let y = if q < 0.86 {
                // Lagoon with coral heads
                let deep = smoothstep(0.86, 0.45, q);
                -2.0 - 20.0 * deep + 7.0 * isle * deep
            } else if q < 1.06 {
                let w = smoothstep(0.86, 0.92, q) * smoothstep(1.06, 1.0, q);
                -2.0 + (ring + 2.0) * w
            } else {
                let out = (q - 1.06) * r;
                -2.0 - out * 0.045 - (out / 900.0).powi(2) * 120.0
            };
            y.max(h)
        }
    }
}

/// A body of still water inland.
#[derive(Clone, Copy, Debug)]
pub struct Lake {
    pub spot: Spot,
    pub radius: f64,
    /// Among dunes, with palms.
    pub oasis: bool,
}

/// Candidate for a lake here; whether there is one is decided by the ground around it.
pub fn lake(d: DVec3) -> Option<Lake> {
    let s = spot(d, 15_000.0, 1_500.0, 0.75, 1501)?;
    Some(Lake { spot: s, radius: 130.0 + 420.0 * s.rnd[0] * s.rnd[0], oasis: false })
}

/// The lake at `d` with its level, the share of water and the share of shore. `height` and `moist` tell the ground
/// without lakes.
pub fn lake_at(d: DVec3, height: impl Fn(DVec3) -> f64, moist: impl Fn(DVec3) -> f64) -> Option<(Lake, f64, f64, f64)> {
    let mut l = lake(d)?;
    if l.spot.dist > l.radius * 2.0 {
        return None;
    }
    let c = l.spot.dir;
    if crate::wonders::near(c).is_some() || crate::coasts::near(c).is_some() || crate::basin::near(c).is_some() {
        return None;
    }
    let m = moist(c);
    l.oasis = m < -0.16;
    if l.oasis {
        l.radius = l.radius.min(110.0 + 60.0 * l.spot.rnd[1]);
    }
    if l.spot.dist > l.radius * 2.0 {
        return None;
    }
    let h0 = height(c);
    if !(35.0..2600.0).contains(&h0) || urban_taste(c) > if l.oasis { 0.05 } else { -0.10 } {
        return None;
    }
    // On a slope it would run out
    let (e, n) = crate::settlement::hub_frame(c);
    let r = l.radius * 1.3 / R_EARTH;
    let around = [e, n, e.neg(), n.neg()].map(|v| height(c.add(v.scale(r)).normalize()));
    let (lo, hi) = around.iter().fold((h0, h0), |(a, b), v| (a.min(*v), b.max(*v)));
    if hi - lo > l.radius * 0.30 {
        return None;
    }
    let level = (lo + 0.35 * (h0 - lo)).min(h0) - 1.0;
    let wob = grad_fbm3(d.x * 26_000.0, d.y * 26_000.0, d.z * 26_000.0, SEED + 1511, 2, 0.0, 0.0);
    let q = l.spot.dist / l.radius + wob * 0.42;
    let water = 1.0 - smoothstep(0.90, 1.0, q);
    let shore = 1.0 - smoothstep(1.0, 1.7, q);
    Some((l, level, water, shore))
}

/// How much people like to settle here, as in `terrain_features`.
pub fn urban_taste(d: DVec3) -> f64 {
    let (x, y, z) = (d.x, d.y, d.z);
    let reg = grad_fbm3(x * 22.0, y * 22.0, z * 22.0, SEED + 911, 3, 0.0, 0.0);
    let blob = grad_fbm3(x * 175.0, y * 175.0, z * 175.0, SEED + 929, 3, 0.0, 0.0);
    reg * 0.45 + blob * 0.55
}

/// Pools between the tussocks of a marsh, 0..1. They shrink, keeping their winding shores, as `dry` goes from 0 to 1.
pub fn pools(x: f64, y: f64, z: f64, dry: f64) -> f64 {
    let k = R_EARTH / 170.0;
    let n = grad_fbm3(x * k, y * k, z * k, SEED + 1521, 2, 0.0, 0.0);
    smoothstep(0.01, 0.10, n - 1.2 * dry)
}

/// What the ground of dry land is made of: `[dunes, marsh, volcanic rock and (above 1) lava, salt]`.
pub fn ground(d: DVec3, h: f64, slope: f64, moist: f64) -> [f64; 4] {
    on_slope(ground_if_level(d, h, moist), slope)
}

/// What of `ground_if_level` holds on ground this steep.
pub fn on_slope(mut g: [f64; 4], slope: f64) -> [f64; 4] {
    let flat = 1.0 - smoothstep(0.05, 0.12, slope);
    // Sand slides at 34 degrees; the lee of a dune, rough as the mesh is, may measure steeper
    g[0] *= 1.0 - smoothstep(0.85, 1.20, slope);
    g[1] *= flat;
    g[3] *= flat;
    g
}

/// `ground` were it level here.
pub fn ground_if_level(d: DVec3, h: f64, moist: f64) -> [f64; 4] {
    let mut g = [0.0; 4];
    let (dunes, marsh, salt) = regions(d.x, d.y, d.z, moist, 0.0);
    g[0] = dunes * (1.0 - smoothstep(1100.0, 1500.0, h));
    g[1] = marsh * (1.0 - smoothstep(900.0, 1200.0, h));
    g[3] = salt * smoothstep(8.0, 20.0, h);
    let hilly = crate::coasts::hold(d).max(crate::basin::hold(d));
    if hilly > 0.0 {
        g = g.map(|v| v * (1.0 - hilly));
    }
    if let Some((Cone::Volcano, s, r)) = cone(d) {
        let r = if h < 1400.0 && s.dist > r * 0.9 { r * 1.2 } else { r };
        let w = 1.0 - smoothstep(0.42, 0.78, s.dist / r + 0.5 * urban_taste(d));
        g[2] = w;
        if erupts(&s) && w > 0.5 {
            let k = R_EARTH / 900.0;
            let vein = grad_fbm3(d.x * k, d.y * k, d.z * k, SEED + 1431, 2, 0.0, 0.0).abs();
            let stream = (1.0 - smoothstep(0.004, 0.022, vein)) * (1.0 - smoothstep(1_500.0, 3_400.0, s.dist));
            let pool = 1.0 - smoothstep(0.42 * CRATER_M, 0.62 * CRATER_M, s.dist);
            g[2] += pool.max(stream);
        }
        for i in [0, 1, 3] {
            g[i] *= 1.0 - w;
        }
    }
    g
}

/// Hydrothermal field on the sea floor: distance from its middle over its radius.
pub fn vents(d: DVec3) -> f64 {
    spot(d, 26_000.0, 700.0, 0.8, 1601).map_or(9.0, |s| s.dist / 420.0)
}

/// What covers the sea floor: `[reef, sea grass, hot vents, kelp]`.
pub fn seabed(d: DVec3, h: f64) -> [f64; 4] {
    let depth = -h;
    if depth > 1200.0 {
        return [0.0, 0.0, 1.0 - smoothstep(0.5, 1.0, vents(d)), 0.0];
    }
    if depth > 70.0 {
        return [0.0; 4];
    }
    let warm = warmth(d.y, 0.0);
    let k = R_EARTH / 520.0;
    let n = grad_fbm3(d.x * k, d.y * k, d.z * k, SEED + 1611, 3, 0.0, 0.0);
    let reef = smoothstep(0.62, 0.72, warm) * smoothstep(0.8, 2.6, depth) * (1.0 - smoothstep(32.0, 46.0, depth)) * smoothstep(-0.06, 0.06, n);
    let grass = smoothstep(0.34, 0.46, warm) * smoothstep(0.7, 1.8, depth) * (1.0 - smoothstep(12.0, 20.0, depth)) * smoothstep(-0.08, -0.17, n);
    let kelp = smoothstep(0.14, 0.24, warm) * (1.0 - smoothstep(0.62, 0.72, warm)) * smoothstep(3.0, 7.0, depth) * (1.0 - smoothstep(30.0, 42.0, depth)) * smoothstep(-0.02, 0.08, n);
    [reef, grass, 0.0, kelp]
}

/// Kinds of country, each with its own plants and animals.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Biome {
    Rainforest, Savanna, Dunes, Badlands, SaltPan, Steppe, Woods, Bamboo, Blossom, Autumn, Taiga, Tundra, IceCap,
    Marsh, Mangrove, Alpine, Volcanic, Beach, Oasis, Meadow, LakeShore,
    Reef, SeaGrass, Kelp, SandBed, Abyss, Vents, PackIce,
}

/// The place as plants and animals see it.
#[derive(Clone, Copy, Debug)]
pub struct Site {
    pub d: DVec3,
    /// Height of the ground (m), slope, moisture.
    pub h: f64,
    pub slope: f64,
    pub moist: f64,
    pub river: f64,
    pub canyon: f64,
    pub forest: f64,
    /// As `ground` or `seabed`.
    pub ground: [f64; 4],
    pub lake: Option<Lake>,
}

/// Parts of the world whose plants and animals have a history of their own.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Realm {
    /// Cacti, bison, capybaras, mountain goats.
    New,
    /// Baobabs, zebras, giraffes, lions.
    Old,
    /// Bamboo and pandas, yaks, camels.
    East,
    /// Termite mounds, running birds, capybaras; no bears, wolves or bison.
    South,
}

/// Latitude and longitude they spread from.
const CRADLES: [(f64, f64, Realm); 23] = [
    (40.0, 118.0, Realm::New), (10.0, 60.0, Realm::New), (-35.0, -60.0, Realm::New), (5.0, -110.0, Realm::New), (45.0, -60.0, Realm::New), (-20.0, 100.0, Realm::New),
    (22.0, 150.0, Realm::Old), (30.0, -172.0, Realm::Old), (0.0, 0.0, Realm::Old), (-15.0, -30.0, Realm::Old), (15.0, -40.0, Realm::Old), (-30.0, 170.0, Realm::Old), (-5.0, -150.0, Realm::Old),
    (45.0, 68.0, Realm::East), (55.0, -5.0, Realm::East), (30.0, 20.0, Realm::East), (60.0, -120.0, Realm::East), (-45.0, 30.0, Realm::East), (60.0, 160.0, Realm::East),
    (-50.0, -120.0, Realm::South), (-60.0, 120.0, Realm::South), (-20.0, 60.0, Realm::South), (-10.0, -80.0, Realm::South),
];

pub fn realm(d: DVec3) -> Realm {
    static AT: std::sync::OnceLock<[(DVec3, Realm); 23]> = std::sync::OnceLock::new();
    let at = AT.get_or_init(|| CRADLES.map(|(lat, lon, r)| {
        let (a, b) = (lat.to_radians(), lon.to_radians());
        (DVec3::new(a.cos() * b.cos(), a.sin(), a.cos() * b.sin()), r)
    }));
    at.iter().max_by(|a, b| d.dot(a.0).total_cmp(&d.dot(b.0))).unwrap().1
}

/// 0 where trees grow tall, 1 at the line above which none stands.
pub fn tree_line(y: f64, h: f64, moist: f64) -> f64 {
    let snow = crate::terrain::snow_line(y, h, moist);
    if snow < 40.0 { 1.0 } else { smoothstep(snow * 0.50, snow * 0.74, h) }
}

/// A wood is of one kind over several kilometres.
fn grove(d: DVec3) -> f64 {
    grad_fbm3(d.x * 610.0, d.y * 610.0, d.z * 610.0, SEED + 1701, 2, 0.0, 0.0)
}

/// Which woods grow at a place that is neither too dry nor too cold for them.
pub fn wood_of(d: DVec3, h: f64, moist: f64) -> Biome {
    let w = warmth(d.y, h);
    if w > 0.74 {
        return if moist > 0.02 { Biome::Rainforest } else { Biome::Savanna };
    }
    if w < 0.34 {
        return Biome::Taiga;
    }
    match grove(d) {
        g if g > 0.21 && w > 0.5 && matches!(realm(d), Realm::East | Realm::South) => Biome::Bamboo,
        g if (0.11..0.17).contains(&g) => Biome::Blossom,
        g if g < -0.12 => Biome::Autumn,
        _ => Biome::Woods,
    }
}

impl Site {
    /// Height over the line of lasting snow (m); below zero under it.
    pub fn over_snow(&self) -> f64 {
        self.h - crate::terrain::snow_line(self.d.y, self.h, self.moist)
    }

    pub fn biome(&self) -> Biome {
        use Biome::*;
        let (w, m, g) = (warmth(self.d.y, self.h), self.moist, self.ground);
        if self.h < -0.3 {
            return match () {
                _ if g[0] > 0.35 => Reef,
                _ if g[1] > 0.35 => SeaGrass,
                _ if g[2] > 0.05 => Vents,
                _ if g[3] > 0.35 => Kelp,
                _ if self.h > -200.0 => SandBed,
                _ => Abyss,
            };
        }
        if g[2] > 0.45 {
            return Volcanic;
        }
        if self.h < 3.2 && w > 0.70 && m > 0.03 && self.slope < 0.08 {
            return Mangrove;
        }
        if self.h < 7.0 && self.slope < 0.22 {
            return if w < 0.06 { IceCap } else { Beach };
        }
        if let Some(l) = self.lake {
            return if l.oasis && w > 0.40 { Oasis } else { LakeShore };
        }
        if w < 0.03 || self.h > crate::terrain::snow_line(self.d.y, self.h, m) - 60.0 {
            return IceCap;
        }
        if g[3] > 0.45 {
            return SaltPan;
        }
        if g[1] > 0.4 {
            return Marsh;
        }
        if g[0] > 0.4 {
            return Dunes;
        }
        if self.h > 1100.0 && w < 0.52 || self.h > 900.0 && self.over_snow() > -520.0 {
            return if w < 0.16 { Tundra } else { Alpine };
        }
        if w < 0.17 {
            return Tundra;
        }
        if m < -0.15 {
            return if w > 0.42 { Badlands } else { Steppe };
        }
        if self.forest > 0.22 {
            return wood_of(self.d, self.h, m);
        }
        if w > 0.66 && m < 0.10 {
            return Savanna;
        }
        if m < -0.02 { Steppe } else { Meadow }
    }
}

/// Everything known about a place. `h` and `slope` are given by whoever sampled the ground.
pub fn site(d: DVec3, h: f64, slope: f64) -> Site {
    let (x, y, z) = (d.x, d.y, d.z);
    let moist = crate::terrain::terrain_moisture(x, y, z);
    if h < 0.5 {
        return Site { d, h, slope, moist, river: 0.0, canyon: 0.0, forest: 0.0, ground: if h < -0.3 { seabed(d, h) } else { [0.0; 4] }, lake: None };
    }
    let f = crate::terrain::terrain_features(x, y, z, h, slope, moist);
    Site { d, h, slope, moist, river: f.river, canyon: f.canyon, forest: f.forest, ground: f.ground, lake: f.lake }
}
