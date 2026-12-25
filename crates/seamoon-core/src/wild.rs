//! Where wild plants, rocks and corals stand: small patches of ground, each planted from its place alone.

use crate::biome::{erupts, cone, site, warmth, Biome, Cone, Site};
use crate::math::DVec3;
use crate::noise::hash3a;
use crate::road_bed::FINE_M;
use crate::settlement::hub_frame;
use crate::terrain::{terrain_height, R_EARTH, SEED};
use crate::tiles::{cube_to_sphere_dir, sphere_dir_to_tile_key, TileKey};
use crate::wild_mesh::Flora;

/// Position and size, direction ahead and code, up and phase. The code is `tint + 32768 * action`.
pub const WILD_STRIDE: usize = 12;
/// Patches of what is seen close by (76 m), and of what is seen from afar (611 m).
pub const SMALL: u8 = 17;
pub const LARGE: u8 = 14;

/// Factor on the colours, 0..2 each, in 15 bits.
pub fn tint(c: [f64; 3]) -> f32 {
    let q = |v: f64| (v * 15.5).round().clamp(0.0, 31.0) as u32;
    (q(c[0]) | q(c[1]) << 5 | q(c[2]) << 10) as f32
}
pub const NO_TINT: [f64; 3] = [1.0; 3];

/// Where it stands: on the ground, on the surface of the water, or as tall as the water lets it.
#[derive(Clone, Copy, PartialEq)]
enum At { Ground, Surface, UpTo }

struct Rule {
    kind: Flora,
    /// Share of the spots it takes.
    share: f64,
    /// Smallest and largest (m).
    size: [f64; 2],
    /// Number in a clump and its radius (m).
    clump: (u32, f64),
    /// Colours to choose from.
    hues: &'static [[f64; 3]],
    at: At,
}

const fn one(kind: Flora, share: f64, size: [f64; 2]) -> Rule { Rule { kind, share, size, clump: (1, 0.0), hues: &[], at: At::Ground } }
const fn clump(kind: Flora, share: f64, size: [f64; 2], n: u32, r: f64) -> Rule { Rule { kind, share, size, clump: (n, r), hues: &[], at: At::Ground } }
const fn hued(kind: Flora, share: f64, size: [f64; 2], n: u32, r: f64, hues: &'static [[f64; 3]]) -> Rule { Rule { kind, share, size, clump: (n, r), hues, at: At::Ground } }

const BLOOM: &[[f64; 3]] = &[[1.0, 0.95, 0.9], [1.05, 0.35, 0.40], [1.05, 0.85, 0.15], [0.55, 0.45, 1.10], [1.05, 0.55, 0.85], [0.30, 0.50, 1.15]];
const ALPINE: &[[f64; 3]] = &[[1.0, 1.0, 1.0], [0.35, 0.40, 1.15], [1.0, 0.50, 0.80], [1.05, 0.95, 0.30]];
const CORAL: &[[f64; 3]] = &[[1.0, 0.95, 0.9], [1.35, 0.55, 0.65], [0.75, 0.65, 1.35], [1.35, 0.95, 0.40], [0.55, 1.15, 0.85], [0.50, 0.80, 1.45], [1.45, 0.65, 0.35]];
const BUSHES: &[[f64; 3]] = &[[1.0, 1.0, 1.0], [0.8, 0.95, 0.8], [1.25, 1.1, 0.8]];
const TROPIC: &[[f64; 3]] = &[[0.8, 1.1, 0.8], [1.0, 1.15, 0.7], [1.9, 0.55, 0.8]];
const DRY_BUSH: &[[f64; 3]] = &[[1.5, 1.05, 0.9], [1.7, 1.15, 1.2], [1.2, 0.95, 0.9]];
const SAND_ROCK: &[[f64; 3]] = &[[1.55, 1.05, 0.72], [1.40, 0.90, 0.62]];
const LAVA_ROCK: &[[f64; 3]] = &[[0.36, 0.33, 0.33], [0.55, 0.36, 0.30]];

fn small(b: Biome) -> &'static [Rule] {
    use Flora::*;
    match b {
        Biome::Rainforest => const { &[clump(Fern, 0.34, [0.7, 1.5], 3, 1.8), one(Banana, 0.12, [2.4, 4.6]), hued(Bush, 0.14, [0.8, 1.7], 1, 0.0, TROPIC), one(Log, 0.035, [3.0, 7.0]), clump(Mushrooms, 0.05, [0.12, 0.30], 2, 0.8), hued(Flowers, 0.05, [0.4, 0.8], 2, 1.2, BLOOM)] },
        Biome::Savanna => const { &[clump(GoldGrass, 0.55, [0.7, 1.5], 4, 2.0), hued(Bush, 0.05, [0.7, 1.5], 1, 0.0, DRY_BUSH), one(Skull, 0.006, [0.7, 0.9]), hued(Pebbles, 0.03, [0.8, 1.6], 1, 0.0, SAND_ROCK)] },
        Biome::Dunes => const { &[clump(BeachGrass, 0.035, [0.4, 0.8], 3, 1.6), one(Tumbleweed, 0.012, [0.5, 0.9]), one(Skull, 0.004, [0.6, 0.8])] },
        Biome::Badlands => const { &[one(BarrelCactus, 0.07, [0.4, 0.9]), one(PricklyPear, 0.10, [0.7, 1.5]), clump(Agave, 0.10, [0.6, 1.1], 2, 1.5), one(Tumbleweed, 0.04, [0.5, 1.0]), hued(Bush, 0.12, [0.5, 1.0], 1, 0.0, DRY_BUSH), hued(Pebbles, 0.16, [0.7, 2.0], 1, 0.0, SAND_ROCK), one(Skull, 0.006, [0.6, 0.8])] },
        Biome::SaltPan => const { &[one(Crystal, 0.02, [0.10, 0.35])] },
        Biome::Steppe => const { &[clump(GoldGrass, 0.34, [0.4, 0.8], 3, 1.7), one(Tumbleweed, 0.02, [0.5, 0.9]), hued(Pebbles, 0.06, [0.6, 1.6], 1, 0.0, &[]), hued(Bush, 0.05, [0.5, 1.0], 1, 0.0, DRY_BUSH), hued(Flowers, 0.05, [0.25, 0.45], 3, 1.5, BLOOM)] },
        Biome::Woods => const { &[clump(Fern, 0.22, [0.4, 0.9], 3, 1.5), hued(Bush, 0.12, [0.7, 1.4], 1, 0.0, BUSHES), clump(Mushrooms, 0.05, [0.10, 0.24], 3, 0.8), one(Log, 0.035, [2.5, 6.0]), one(Stump, 0.025, [0.4, 0.7]), hued(Flowers, 0.07, [0.25, 0.45], 3, 1.4, BLOOM), one(Pebbles, 0.03, [0.7, 1.4])] },
        Biome::Bamboo => const { &[clump(Fern, 0.16, [0.4, 0.8], 2, 1.2), one(Pebbles, 0.06, [0.7, 1.6]), clump(Mushrooms, 0.03, [0.10, 0.20], 2, 0.6)] },
        Biome::Blossom => const { &[hued(Flowers, 0.28, [0.25, 0.45], 4, 1.8, BLOOM), hued(Bush, 0.05, [0.7, 1.2], 1, 0.0, TROPIC)] },
        Biome::Autumn => const { &[clump(Fern, 0.14, [0.4, 0.8], 2, 1.3), clump(Mushrooms, 0.13, [0.10, 0.26], 3, 0.9), one(Log, 0.04, [2.5, 6.0]), one(Stump, 0.03, [0.4, 0.7]), hued(Bush, 0.10, [0.6, 1.3], 1, 0.0, DRY_BUSH)] },
        Biome::Taiga => const { &[hued(Bush, 0.12, [0.4, 0.9], 1, 0.0, BUSHES), clump(Heather, 0.10, [0.25, 0.45], 3, 1.3), one(Log, 0.05, [2.5, 6.5]), one(Stump, 0.03, [0.35, 0.6]), clump(Mushrooms, 0.05, [0.10, 0.22], 2, 0.8), one(Pebbles, 0.06, [0.8, 1.8])] },
        Biome::Tundra => const { &[clump(CottonGrass, 0.20, [0.3, 0.5], 4, 1.6), clump(Heather, 0.20, [0.15, 0.30], 4, 1.6), hued(AlpineFlower, 0.10, [0.12, 0.24], 4, 1.2, ALPINE), one(Pebbles, 0.10, [0.6, 1.8])] },
        Biome::IceCap => const { &[one(IceBlock, 0.025, [0.5, 1.4])] },
        Biome::Marsh => const { &[clump(Reed, 0.34, [1.6, 2.8], 3, 1.5), clump(Cattail, 0.18, [1.3, 2.1], 3, 1.4), clump(CottonGrass, 0.05, [0.4, 0.6], 3, 1.2), hued(Flowers, 0.06, [0.5, 0.8], 2, 1.2, BLOOM)] },
        Biome::Mangrove => const { &[clump(Reed, 0.06, [1.0, 1.8], 2, 1.2), one(Driftwood, 0.03, [1.5, 3.5]), hued(Bush, 0.05, [0.7, 1.3], 1, 0.0, TROPIC)] },
        Biome::Alpine => const { &[hued(AlpineFlower, 0.26, [0.14, 0.28], 4, 1.6, ALPINE), clump(Heather, 0.10, [0.2, 0.35], 3, 1.3), one(Pebbles, 0.16, [0.7, 2.4])] },
        Biome::Volcanic => const { &[hued(Pebbles, 0.26, [0.7, 2.4], 1, 0.0, LAVA_ROCK), one(Steam, 0.012, [1.6, 4.0])] },
        Biome::Beach => const { &[clump(BeachGrass, 0.10, [0.5, 0.9], 4, 1.8), one(Driftwood, 0.022, [1.2, 3.6]), hued(Shell, 0.05, [0.07, 0.14], 3, 1.6, CORAL), one(Pebbles, 0.03, [0.5, 1.3]), hued(Starfish, 0.012, [0.12, 0.18], 1, 0.0, CORAL)] },
        Biome::Oasis => const { &[clump(Reed, 0.28, [1.3, 2.4], 3, 1.4), clump(BeachGrass, 0.20, [0.5, 0.9], 3, 1.6), hued(Bush, 0.12, [0.8, 1.5], 1, 0.0, TROPIC), hued(Flowers, 0.08, [0.3, 0.6], 2, 1.2, BLOOM)] },
        Biome::Meadow => const { &[hued(Flowers, 0.13, [0.25, 0.5], 4, 1.9, BLOOM), hued(Bush, 0.03, [0.6, 1.3], 1, 0.0, BUSHES), one(Pebbles, 0.012, [0.6, 1.4])] },
        Biome::LakeShore => const { &[clump(Reed, 0.24, [1.4, 2.4], 3, 1.4), clump(Cattail, 0.14, [1.2, 1.9], 3, 1.3), hued(Flowers, 0.10, [0.3, 0.6], 3, 1.6, BLOOM), one(Pebbles, 0.08, [0.6, 1.6])] },
        Biome::Reef => const { &[
            hued(BrainCoral, 0.11, [0.5, 1.9], 3, 1.9, CORAL), hued(StagCoral, 0.20, [0.6, 1.5], 6, 1.9, CORAL), hued(TableCoral, 0.12, [0.9, 2.4], 3, 2.1, CORAL), hued(FanCoral, 0.09, [0.7, 1.9], 4, 1.8, CORAL),
            hued(TubeSponge, 0.07, [0.6, 1.5], 3, 1.6, CORAL), hued(Anemone, 0.07, [0.4, 0.9], 4, 1.2, CORAL), one(GiantClam, 0.03, [0.4, 0.9]), clump(Urchin, 0.05, [0.2, 0.4], 3, 1.0), hued(Starfish, 0.04, [0.14, 0.28], 2, 1.2, CORAL), hued(SoftCoral, 0.13, [0.5, 1.3], 6, 1.9, CORAL), hued(SeaRock, 0.05, [0.6, 1.4], 1, 0.0, CORAL),
        ] },
        Biome::SeaGrass => const { &[clump(SeaGrass, 0.84, [0.6, 1.4], 8, 2.6), hued(Starfish, 0.03, [0.14, 0.26], 1, 0.0, CORAL), hued(Shell, 0.03, [0.08, 0.16], 2, 1.0, CORAL), hued(Anemone, 0.02, [0.25, 0.5], 1, 0.0, CORAL)] },
        Biome::Kelp => const { &[one(SeaRock, 0.14, [0.6, 1.6]), clump(Urchin, 0.09, [0.2, 0.4], 4, 1.2), hued(Starfish, 0.06, [0.16, 0.34], 2, 1.2, CORAL), clump(SeaGrass, 0.18, [0.4, 0.9], 3, 1.5), hued(Anemone, 0.06, [0.25, 0.5], 2, 0.8, CORAL)] },
        Biome::SandBed => const { &[one(GardenEels, 0.05, [0.4, 0.7]), hued(SeaPen, 0.05, [0.4, 1.0], 2, 1.6, CORAL), hued(Shell, 0.05, [0.08, 0.18], 2, 1.4, CORAL), hued(Starfish, 0.04, [0.16, 0.30], 1, 0.0, CORAL), one(SeaRock, 0.03, [0.5, 1.4]), clump(SeaGrass, 0.03, [0.3, 0.6], 3, 1.4)] },
        Biome::Abyss => const { &[clump(GlowCoral, 0.07, [0.5, 1.4], 2, 1.6), hued(SeaPen, 0.05, [0.5, 1.4], 2, 1.6, CORAL), hued(TubeSponge, 0.03, [0.4, 1.0], 1, 0.0, &[[1.1, 1.3, 1.9]]), one(SeaRock, 0.05, [0.5, 1.6])] },
        Biome::Vents => const { &[clump(TubeWorms, 0.45, [0.9, 2.2], 3, 1.6), hued(SeaRock, 0.12, [0.6, 1.8], 1, 0.0, LAVA_ROCK), one(GlowCoral, 0.05, [0.4, 0.9]), one(Smoker, 0.10, [2.0, 5.0])] },
        Biome::PackIce => &[],
    }
}

fn large(b: Biome) -> &'static [Rule] {
    use Flora::*;
    match b {
        Biome::Savanna => const { &[one(TermiteMound, 0.12, [1.6, 4.2]), hued(Boulder, 0.04, [1.5, 6.0], 1, 0.0, SAND_ROCK)] },
        Biome::Dunes => const { &[hued(Boulder, 0.012, [1.5, 7.0], 1, 0.0, SAND_ROCK), hued(DeadTree, 0.015, [3.0, 6.0], 1, 0.0, &[])] },
        Biome::Badlands => const { &[one(Saguaro, 0.36, [4.0, 11.0]), one(Hoodoo, 0.10, [7.0, 24.0]), one(Arch, 0.025, [9.0, 24.0]), hued(Boulder, 0.14, [1.5, 7.0], 1, 0.0, SAND_ROCK), one(DeadTree, 0.03, [3.0, 6.0])] },
        Biome::Steppe => const { &[one(Boulder, 0.05, [1.2, 5.0]), hued(TermiteMound, 0.0, [1.0, 2.0], 1, 0.0, &[])] },
        Biome::Woods | Biome::Autumn | Biome::Bamboo => const { &[one(Boulder, 0.035, [1.0, 3.5])] },
        Biome::Meadow | Biome::LakeShore | Biome::Blossom => const { &[one(Boulder, 0.012, [1.0, 3.5])] },
        Biome::Taiga => const { &[one(Boulder, 0.07, [1.2, 4.5]), one(DeadTree, 0.05, [5.0, 10.0])] },
        Biome::Tundra => const { &[one(Boulder, 0.08, [1.0, 4.5])] },
        Biome::IceCap => const { &[one(IceBlock, 0.05, [2.5, 11.0])] },
        Biome::Marsh => const { &[one(DeadTree, 0.09, [4.0, 9.0])] },
        Biome::Alpine => const { &[one(Boulder, 0.16, [1.5, 9.0])] },
        Biome::Volcanic => const { &[one(Basalt, 0.10, [5.0, 18.0]), hued(Boulder, 0.16, [1.5, 7.0], 1, 0.0, LAVA_ROCK), hued(DeadTree, 0.03, [4.0, 8.0], 1, 0.0, LAVA_ROCK)] },
        Biome::Beach => const { &[one(Boulder, 0.02, [1.2, 4.0])] },
        Biome::Reef => const { &[hued(Bommie, 0.40, [2.0, 6.5], 1, 0.0, CORAL)] },
        Biome::Kelp => const { &[Rule { kind: Kelp, share: 0.95, size: [7.0, 26.0], clump: (4, 9.0), hues: &[], at: At::UpTo }] },
        Biome::SandBed => const { &[one(SeaRock, 0.03, [1.5, 5.0]), one(Wreck, 0.0030, [40.0, 95.0])] },
        Biome::SeaGrass => const { &[one(SeaRock, 0.03, [1.0, 2.5])] },
        Biome::Abyss => const { &[one(SeaRock, 0.04, [1.5, 6.0]), one(WhaleBones, 0.0030, [14.0, 26.0]), one(Wreck, 0.0010, [70.0, 130.0])] },
        Biome::Vents => const { &[one(Smoker, 0.35, [6.0, 22.0])] },
        _ => &[],
    }
}

/// How far a plant or rock of this height is drawn (m).
pub fn reach(kind: Flora, size: f32) -> f32 {
    let low = matches!(kind, Flora::Lotus | Flora::Log | Flora::Driftwood | Flora::GardenEels) as u32 as f32;
    (size * (130.0 - 70.0 * low)).clamp(22.0, if size > 1.8 { 1_500.0 } else { 150.0 })
}

/// What the towns and roads have made of the ground: is it built over, and the height and distance of the kerb.
pub trait Land {
    fn built(&self, d: DVec3) -> bool;
    fn shaped(&self, d: DVec3, raw: f64) -> (f64, f64);
}

pub struct Patch {
    pub key: TileKey,
    pub center: DVec3,
    /// Instances relative to `center`, their kinds, sorted by nothing.
    pub items: Vec<f32>,
    pub kinds: Vec<Flora>,
    /// Columns of rock and the like: relative centre, radius, top above the centre's radius.
    pub solids: Vec<(DVec3, f64)>,
}

fn sample(key: TileKey, i: f64, j: f64, n: f64) -> DVec3 {
    let k = 2.0 / (1u32 << key.level) as f64;
    cube_to_sphere_dir(key.face, -1.0 + (key.ix as f64 + i / n) * k, -1.0 + (key.iy as f64 + j / n) * k)
}

fn height(d: DVec3) -> f64 {
    terrain_height(d.x, d.y, d.z, FINE_M)
}

pub fn site_at(d: DVec3) -> Site {
    let (e, n) = hub_frame(d);
    let h = height(d);
    let r = 6.0 / R_EARTH;
    let slope = (height(d.add(e.scale(r)).normalize()) - h).hypot(height(d.add(n.scale(r)).normalize()) - h) / 6.0;
    site(d, h, slope)
}

/// Plants the patch of `key`, which is of level `SMALL` or `LARGE`.
pub fn patch(key: TileKey, land: &dyn Land) -> Patch {
    let big = key.level == LARGE;
    let mid = sample(key, 0.5, 0.5, 1.0);
    let center = mid.scale(R_EARTH + height(mid));
    let mut out = Patch { key, center, items: Vec::new(), kinds: Vec::new(), solids: Vec::new() };
    // The country is known on a coarse grid, plants are placed on a fine one
    let (coarse, fine) = if big { (7usize, 21usize) } else { (4, 16) };
    let sites: Vec<(Biome, Site)> = (0..coarse * coarse)
        .map(|k| {
            let s = site_at(sample(key, (k % coarse) as f64 + 0.5, (k / coarse) as f64 + 0.5, coarse as f64));
            (s.biome(), s)
        })
        .collect();
    let (east, north) = hub_frame(mid);
    let salt = SEED + 5201 + key.level as i32 * 7 + key.face as i32 * 131;
    let wonder = crate::wonders::near(mid).is_some();
    for k in 0..fine * fine {
        let (i, j) = (k % fine, k / fine);
        let r = |n: i32| hash3a((key.ix * fine as u32 + i as u32) as i32, (key.iy * fine as u32 + j as u32) as i32, n, salt);
        // Jitter the choice of country too, or its borders would show as squares
        let c = |v: usize, q: f64| (((v as f64 + 0.5 + (q - 0.5) * fine as f64 / coarse as f64 * 0.9) / fine as f64 * coarse as f64).max(0.0) as usize).min(coarse - 1);
        let (biome, s) = &sites[c(j, r(1)) * coarse + c(i, r(0))];
        if s.river > 0.2 && *biome != Biome::Marsh || s.canyon > 0.5 {
            continue;
        }
        let mut roll = r(2);
        let Some(rule) = (if big { large(*biome) } else { small(*biome) }).iter().find(|q| { roll -= q.share; roll < 0.0 }) else { continue };
        let d = sample(key, i as f64 + 0.1 + 0.8 * r(3), j as f64 + 0.1 + 0.8 * r(4), fine as f64);
        if wonder && crate::wonders::cover(d).is_some_and(|c| c.0 > 0.1) {
            continue;
        }
        if crate::rivers::running(d) {
            continue;
        }
        place(&mut out, rule, d, *biome, east, north, &r, land);
    }
    extras(&mut out, &sites, coarse, land);
    out
}

#[allow(clippy::too_many_arguments)]
fn place(out: &mut Patch, rule: &Rule, d: DVec3, b: Biome, east: DVec3, north: DVec3, r: &dyn Fn(i32) -> f64, land: &dyn Land) {
    let raw = height(d);
    let wet = raw < -0.3;
    if wet != (b as u8 >= Biome::Reef as u8) && b != Biome::Mangrove || land.built(d) {
        return;
    }
    let step = 3.0 / R_EARTH;
    let (gx, gz) = ((height(d.add(east.scale(step)).normalize()) - raw) / 3.0, (height(d.add(north.scale(step)).normalize()) - raw) / 3.0);
    let steep = gx.hypot(gz);
    if steep > if matches!(rule.kind, Flora::Boulder | Flora::Pebbles | Flora::SeaRock | Flora::Bommie | Flora::Basalt) { 0.9 } else { 0.55 } {
        return;
    }
    let (n, spread) = rule.clump;
    for m in 0..n as i32 {
        let q = |k: i32| r(10 + m * 8 + k);
        let (a, dist) = (q(0) * std::f64::consts::TAU, if n > 1 { spread * q(1).sqrt() } else { 0.0 });
        let (dx, dz) = (a.cos() * dist, a.sin() * dist);
        let p = d.add(east.scale(dx / R_EARTH)).add(north.scale(dz / R_EARTH)).normalize();
        let natural = if spread > 4.0 { height(p) } else { raw + gx * dx + gz * dz };
        let mut size = rule.size[0] + (rule.size[1] - rule.size[0]) * q(2) * q(3).max(0.35);
        let (h, kerb) = if wet { (natural, f64::MAX) } else { land.shaped(p, natural) };
        if kerb < size.min(8.0) * 0.6 + 0.8 {
            continue;
        }
        let y = match rule.at {
            At::Surface => 0.0,
            _ => h,
        };
        if rule.at == At::UpTo {
            size = size.min(-h - 0.6);
            if size < 3.0 {
                continue;
            }
        }
        // Corals must not break the surface
        if wet && rule.at == At::Ground && size > -h * 0.8 {
            size = -h * 0.8;
            if size < 0.08 {
                continue;
            }
        }
        let sink = size * 0.03 + steep * size.min(2.0) * 0.18;
        push(out, rule.kind, p, y - sink, size, a * 3.7, hue(rule.hues, q(4), q(5)), q(6), [gx, gz], east, north);
        if !wet && size > 1.4 {
            if let Some(w) = girth(rule.kind) {
                out.solids.push((p.scale(R_EARTH + h).sub(out.center), size * w));
            }
        }
    }
}

/// Radius over height of what stops a walker.
fn girth(k: Flora) -> Option<f64> {
    Some(match k {
        Flora::Boulder => 0.52,
        Flora::Hoodoo => 0.16,
        Flora::Saguaro => 0.06,
        Flora::TermiteMound => 0.20,
        Flora::Basalt => 0.48,
        Flora::IceBlock => 0.55,
        Flora::DeadTree => 0.05,
        _ => return None,
    })
}

fn hue(hues: &[[f64; 3]], pick: f64, shade: f64) -> [f64; 3] {
    let c = if hues.is_empty() { NO_TINT } else { hues[(pick * hues.len() as f64) as usize % hues.len()] };
    c.map(|v| v * (0.84 + 0.32 * shade))
}

#[allow(clippy::too_many_arguments)]
fn push(out: &mut Patch, kind: Flora, d: DVec3, y: f64, size: f64, yaw: f64, hue: [f64; 3], phase: f64, grad: [f64; 2], east: DVec3, north: DVec3) {
    // Low things lie on the slope, tall ones stand upright
    let lean = if matches!(kind, Flora::Log | Flora::Driftwood | Flora::Starfish | Flora::Shell | Flora::Pebbles | Flora::Steam | Flora::Wreck | Flora::WhaleBones | Flora::Skull) { 1.0 } else { 0.25 };
    let up = d.sub(east.scale(grad[0] * lean)).sub(north.scale(grad[1] * lean)).normalize();
    let a = east.scale(yaw.cos()).add(north.scale(yaw.sin()));
    let fwd = a.sub(up.scale(a.dot(up))).normalize();
    let p = d.scale(R_EARTH + y).sub(out.center);
    out.items.extend_from_slice(&[p.x as f32, p.y as f32, p.z as f32, size as f32, fwd.x as f32, fwd.y as f32, fwd.z as f32, tint(hue), up.x as f32, up.y as f32, up.z as f32, phase as f32]);
    out.kinds.push(kind);
}

/// What does not follow from the country alone: lotus on pools, rocks and ice in the sea.
fn extras(out: &mut Patch, sites: &[(Biome, Site)], coarse: usize, land: &dyn Land) {
    let key = out.key;
    let mid = sample(key, 0.5, 0.5, 1.0);
    let (east, north) = hub_frame(mid);
    let salt = SEED + 5303 + key.face as i32 * 17;
    let r = |k: i32, n: i32| hash3a((key.ix as i32) * 31 + k, key.iy as i32, n, salt);
    let warm = warmth(mid.y, 0.0);
    if key.level == SMALL {
        for (c, (b, s)) in sites.iter().enumerate() {
            if !matches!(b, Biome::Marsh | Biome::LakeShore | Biome::Oasis) || warm < 0.35 {
                continue;
            }
            let _ = s;
            for m in 0..7 {
                let k = (c * 7 + m) as i32;
                let d = sample(key, (c % coarse) as f64 + r(k, 0), (c / coarse) as f64 + r(k, 1), coarse as f64);
                let h = height(d);
                let here = site(d, h, 0.0);
                // Still water is drawn as part of the ground
                if here.river > 0.6 && !land.built(d) && !crate::rivers::running(d) {
                    push(out, Flora::Lotus, d, h + 0.03, 1.2 + 1.4 * r(k, 2), r(k, 3) * 6.3, hue(&[[1.0, 1.0, 1.0], [1.05, 0.95, 0.8]], r(k, 4), 0.5), r(k, 5), [0.0; 2], east, north);
                }
            }
        }
        return;
    }
    // Cold seas carry icebergs, warm and rocky coasts have stacks off the shore
    for m in 0..5 {
        let d = sample(key, r(m, 10), r(m, 11), 1.0);
        let h = height(d);
        if h < -25.0 && r(m, 12) < 0.9 * (1.0 - (warm + 0.02) / 0.16).clamp(0.0, 1.0) && m < 3 {
            let size = 6.0 + 38.0 * r(m, 13).powi(3);
            push(out, Flora::Iceberg, d, -0.06 * size, size, r(m, 14) * 6.3, NO_TINT, r(m, 15), [0.0; 2], east, north);
        }
        if (-16.0..-2.5).contains(&h) && warm > 0.12 && r(m, 16) < 0.16 {
            let size = 12.0 + 26.0 * r(m, 17);
            push(out, Flora::SeaStack, d, h, size - h, r(m, 18) * 6.3, hue(&[[1.0, 1.0, 1.0], [1.4, 1.25, 1.05], [0.6, 0.6, 0.65]], r(m, 19), 0.5), 0.0, [0.0; 2], east, north);
        }
    }
}

/// Patches around `d` whose nearest point is within `reach` metres.
pub fn cells_around(d: DVec3, level: u8, reach: f64) -> Vec<TileKey> {
    let (e, n) = hub_frame(d);
    // Cells are up to a fifth smaller than their size at the middle of a face
    let step = R_EARTH * std::f64::consts::FRAC_PI_2 / (1u32 << level) as f64 * 0.45;
    let k = (reach / step).ceil() as i32;
    let mut keys: Vec<(TileKey, f64)> = Vec::new();
    for j in -k..=k {
        for i in -k..=k {
            let (x, z) = (i as f64 * step, j as f64 * step);
            let dist = x.hypot(z);
            if dist > reach + step {
                continue;
            }
            let key = sphere_dir_to_tile_key(d.add(e.scale(x / R_EARTH)).add(n.scale(z / R_EARTH)).normalize(), level);
            if !keys.iter().any(|q| q.0 == key) {
                keys.push((key, dist));
            }
        }
    }
    keys.sort_by(|a, b| a.1.total_cmp(&b.1));
    keys.into_iter().map(|q| q.0).collect()
}

/// The nearest live volcano within `reach` of `d`: direction of its crater, and distance.
pub fn live_volcano(d: DVec3) -> Option<(DVec3, f64)> {
    let (kind, s, _) = cone(d)?;
    (kind == Cone::Volcano && erupts(&s)).then_some((s.dir, s.dist))
}

#[cfg(test)]
pub struct Open;
#[cfg(test)]
impl Land for Open {
    fn built(&self, _: DVec3) -> bool { false }
    fn shaped(&self, _: DVec3, raw: f64) -> (f64, f64) { (raw, f64::MAX) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir(lat: f64, lon: f64) -> DVec3 {
        let (la, lo) = (lat.to_radians(), lon.to_radians());
        DVec3::new(la.cos() * lo.sin(), la.sin(), la.cos() * lo.cos())
    }

    #[test]
    fn shares_leave_room() {
        for b in 0..=Biome::PackIce as u8 {
            // Every number up to the last is a kind of country
            let b: Biome = unsafe { std::mem::transmute(b) };
            for rules in [small(b), large(b)] {
                assert!(rules.iter().map(|r| r.share).sum::<f64>() <= 1.0, "{b:?}");
                assert!(rules.iter().all(|r| r.size[0] <= r.size[1]));
            }
        }
    }

    #[test]
    fn patches_are_the_same_every_time_and_lie_on_the_ground() {
        for level in [SMALL, LARGE] {
            let mut n = 0;
            for k in 0..60 {
                let d = dir(-70.0 + k as f64 * 2.3, k as f64 * 37.0);
                let key = sphere_dir_to_tile_key(d, level);
                let (a, b) = (patch(key, &Open), patch(key, &Open));
                assert_eq!(a.items, b.items);
                assert_eq!(a.items.len(), a.kinds.len() * WILD_STRIDE);
                n += a.kinds.len();
                for (i, kind) in a.items.chunks_exact(WILD_STRIDE).zip(&a.kinds) {
                    let p = a.center.add(DVec3::new(i[0] as f64, i[1] as f64, i[2] as f64));
                    let q = p.normalize();
                    let off = p.len() - R_EARTH - height(q);
                    let size = i[3] as f64;
                    assert!(*kind == Flora::Iceberg || off.abs() < 0.8 + size * 0.4, "{kind:?} of {size} m lies {off} m off");
                    assert!(size > 0.0 && i[7] < 32768.0);
                }
            }
            assert!(n > 300, "{n} at level {level}");
        }
    }

    #[test]
    fn cells_cover_the_neighbourhood() {
        for k in 0..40 {
            let d = dir(-80.0 + k as f64 * 4.0, k as f64 * 29.0);
            for (level, reach) in [(SMALL, 150.0), (LARGE, 1500.0)] {
                let cells = cells_around(d, level, reach);
                let (e, n) = hub_frame(d);
                for a in 0..32 {
                    for f in [0.3, 0.7, 0.95] {
                        let (s, c) = (a as f64 * 0.19635).sin_cos();
                        let q = d.add(e.scale(c * reach * f / R_EARTH)).add(n.scale(s * reach * f / R_EARTH)).normalize();
                        assert!(cells.contains(&sphere_dir_to_tile_key(q, level)));
                    }
                }
            }
        }
    }
}
