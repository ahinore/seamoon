//! Where wild plants, rocks and corals stand: small patches of ground, each planted from its place alone.

use crate::biome::{erupts, cone, site, warmth, Biome, Cone, Site};
use crate::math::DVec3;
use crate::noise::hash3a;
use crate::road_bed::FINE_M;
use crate::settlement::hub_frame;
use crate::terrain::{terrain_height, R_EARTH, SEED};
use crate::tiles::{drawn_height, cube_to_sphere_dir, sphere_dir_to_tile_key, TileKey};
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
const RUBBLE: &[[f64; 3]] = &[[1.7, 1.6, 1.4], [1.9, 1.5, 1.4], [1.3, 1.25, 1.1]];
const SHINGLE: &[[f64; 3]] = &[[1.0, 1.0, 1.0], [1.35, 1.25, 1.10], [0.70, 0.72, 0.76]];
const BUSHES: &[[f64; 3]] = &[[1.0, 1.0, 1.0], [0.8, 0.95, 0.8], [1.25, 1.1, 0.8]];
const TROPIC: &[[f64; 3]] = &[[0.8, 1.1, 0.8], [1.0, 1.15, 0.7], [1.9, 0.55, 0.8]];
const DRY_BUSH: &[[f64; 3]] = &[[1.5, 1.05, 0.9], [1.7, 1.15, 1.2], [1.2, 0.95, 0.9]];
const SAND_ROCK: &[[f64; 3]] = &[[1.55, 1.05, 0.72], [1.40, 0.90, 0.62]];
const LAVA_ROCK: &[[f64; 3]] = &[[0.36, 0.33, 0.33], [0.55, 0.36, 0.30]];

/// What lies on the gravel beside a river: near things, and large ones.
const BANK: [&[Rule]; 2] = [
    &[hued(Flora::Pebbles, 0.50, [0.35, 1.5], 3, 1.9, SHINGLE), hued(Flora::Boulder, 0.10, [0.35, 1.1], 2, 1.6, SHINGLE), one(Flora::Driftwood, 0.022, [1.0, 3.4]), clump(Flora::BeachGrass, 0.030, [0.4, 0.8], 3, 1.2), hued(Flora::Bush, 0.018, [0.5, 1.1], 1, 0.0, BUSHES)],
    &[hued(Flora::Boulder, 0.16, [1.0, 3.6], 1, 0.0, SHINGLE), one(Flora::Driftwood, 0.02, [3.0, 6.0])],
];
const SNOWY: [&[Rule]; 2] = [&[one(Flora::Boulder, 0.07, [1.2, 6.0])], &[one(Flora::Boulder, 0.022, [0.5, 1.3])]];

fn small(b: Biome) -> &'static [Rule] {
    use Flora::*;
    match b {
        Biome::Rainforest => const { &[clump(Fern, 0.34, [0.7, 1.5], 3, 1.8), one(Banana, 0.12, [2.4, 4.6]), hued(Bush, 0.14, [0.8, 1.7], 1, 0.0, TROPIC), one(Log, 0.035, [3.0, 7.0]), clump(Mushrooms, 0.05, [0.12, 0.30], 2, 0.8), hued(Flowers, 0.05, [0.4, 0.8], 2, 1.2, BLOOM), one(Litter, 0.16, [1.0, 1.9])] },
        Biome::Savanna => const { &[clump(GoldGrass, 0.55, [0.7, 1.5], 4, 2.0), hued(Bush, 0.05, [0.7, 1.5], 1, 0.0, DRY_BUSH), one(Skull, 0.006, [0.7, 0.9]), hued(Pebbles, 0.03, [0.8, 1.6], 1, 0.0, SAND_ROCK)] },
        Biome::Dunes => const { &[clump(BeachGrass, 0.035, [0.4, 0.8], 3, 1.6), one(Tumbleweed, 0.012, [0.5, 0.9]), one(Skull, 0.004, [0.6, 0.8])] },
        Biome::Badlands => const { &[one(BarrelCactus, 0.07, [0.4, 0.9]), one(PricklyPear, 0.10, [0.7, 1.5]), clump(Agave, 0.10, [0.6, 1.1], 2, 1.5), one(Tumbleweed, 0.04, [0.5, 1.0]), hued(Bush, 0.12, [0.5, 1.0], 1, 0.0, DRY_BUSH), hued(Pebbles, 0.16, [0.7, 2.0], 1, 0.0, SAND_ROCK), one(Skull, 0.006, [0.6, 0.8])] },
        Biome::SaltPan => const { &[one(Crystal, 0.02, [0.10, 0.35])] },
        Biome::Steppe => const { &[clump(GoldGrass, 0.34, [0.4, 0.8], 3, 1.7), one(Tumbleweed, 0.02, [0.5, 0.9]), hued(Pebbles, 0.06, [0.6, 1.6], 1, 0.0, &[]), hued(Bush, 0.05, [0.5, 1.0], 1, 0.0, DRY_BUSH), hued(Flowers, 0.05, [0.25, 0.45], 3, 1.5, BLOOM)] },
        Biome::Woods => const { &[clump(Fern, 0.22, [0.4, 0.9], 3, 1.5), hued(Bush, 0.12, [0.7, 1.4], 1, 0.0, BUSHES), clump(Mushrooms, 0.05, [0.10, 0.24], 3, 0.8), one(Log, 0.035, [2.5, 6.0]), one(Stump, 0.025, [0.4, 0.7]), hued(Flowers, 0.07, [0.25, 0.45], 3, 1.4, BLOOM), one(Pebbles, 0.03, [0.7, 1.4]), one(Litter, 0.30, [0.9, 1.8])] },
        Biome::Bamboo => const { &[clump(Fern, 0.16, [0.4, 0.8], 2, 1.2), one(Pebbles, 0.06, [0.7, 1.6]), clump(Mushrooms, 0.03, [0.10, 0.20], 2, 0.6), one(Litter, 0.24, [0.9, 1.6])] },
        Biome::Blossom => const { &[hued(Flowers, 0.28, [0.25, 0.45], 4, 1.8, BLOOM), hued(Bush, 0.05, [0.7, 1.2], 1, 0.0, TROPIC)] },
        Biome::Autumn => const { &[clump(Fern, 0.14, [0.4, 0.8], 2, 1.3), clump(Mushrooms, 0.13, [0.10, 0.26], 3, 0.9), one(Log, 0.04, [2.5, 6.0]), one(Stump, 0.03, [0.4, 0.7]), hued(Bush, 0.10, [0.6, 1.3], 1, 0.0, DRY_BUSH), clump(Litter, 0.42, [1.0, 2.0], 2, 1.4)] },
        Biome::Taiga => const { &[hued(Bush, 0.12, [0.4, 0.9], 1, 0.0, BUSHES), clump(Heather, 0.10, [0.25, 0.45], 3, 1.3), one(Log, 0.05, [2.5, 6.5]), one(Stump, 0.03, [0.35, 0.6]), clump(Mushrooms, 0.05, [0.10, 0.22], 2, 0.8), one(Pebbles, 0.06, [0.8, 1.8]), one(Litter, 0.12, [0.8, 1.5])] },
        Biome::Tundra => const { &[clump(CottonGrass, 0.20, [0.3, 0.5], 4, 1.6), clump(Heather, 0.20, [0.15, 0.30], 4, 1.6), hued(AlpineFlower, 0.10, [0.12, 0.24], 4, 1.2, ALPINE), one(Pebbles, 0.10, [0.6, 1.8])] },
        Biome::IceCap => const { &[one(IceBlock, 0.025, [0.5, 1.4])] },
        Biome::Marsh => const { &[clump(Reed, 0.34, [1.6, 2.8], 3, 1.5), clump(Cattail, 0.18, [1.3, 2.1], 3, 1.4), clump(CottonGrass, 0.05, [0.4, 0.6], 3, 1.2), hued(Flowers, 0.06, [0.5, 0.8], 2, 1.2, BLOOM)] },
        Biome::Mangrove => const { &[clump(Reed, 0.06, [1.0, 1.8], 2, 1.2), one(Driftwood, 0.03, [1.5, 3.5]), hued(Bush, 0.05, [0.7, 1.3], 1, 0.0, TROPIC), one(Litter, 0.10, [0.8, 1.4]), one(Wrack, 0.06, [0.9, 1.8])] },
        Biome::Alpine => const { &[hued(AlpineFlower, 0.26, [0.14, 0.28], 4, 1.6, ALPINE), clump(Heather, 0.10, [0.2, 0.35], 3, 1.3), one(Pebbles, 0.16, [0.7, 2.4])] },
        Biome::Volcanic => const { &[hued(Pebbles, 0.26, [0.7, 2.4], 1, 0.0, LAVA_ROCK), one(Steam, 0.012, [1.6, 4.0])] },
        Biome::Beach => const { &[clump(BeachGrass, 0.10, [0.5, 0.9], 4, 1.8), one(Driftwood, 0.022, [1.2, 3.6]), hued(Shell, 0.10, [0.07, 0.14], 4, 1.6, CORAL), hued(Pebbles, 0.17, [0.35, 1.3], 3, 2.0, SHINGLE), hued(Starfish, 0.012, [0.12, 0.18], 1, 0.0, CORAL)] },
        Biome::Oasis => const { &[clump(Reed, 0.28, [1.3, 2.4], 3, 1.4), clump(BeachGrass, 0.20, [0.5, 0.9], 3, 1.6), hued(Bush, 0.12, [0.8, 1.5], 1, 0.0, TROPIC), hued(Flowers, 0.08, [0.3, 0.6], 2, 1.2, BLOOM)] },
        Biome::Meadow => const { &[hued(Flowers, 0.13, [0.25, 0.5], 4, 1.9, BLOOM), hued(Bush, 0.03, [0.6, 1.3], 1, 0.0, BUSHES), one(Pebbles, 0.012, [0.6, 1.4])] },
        Biome::LakeShore => const { &[clump(Reed, 0.24, [1.4, 2.4], 3, 1.4), clump(Cattail, 0.14, [1.2, 1.9], 3, 1.3), hued(Flowers, 0.10, [0.3, 0.6], 3, 1.6, BLOOM), hued(Pebbles, 0.16, [0.5, 1.6], 2, 1.6, SHINGLE)] },
        Biome::Reef => const { &[
            hued(Pebbles, 0.10, [0.6, 1.7], 2, 1.6, RUBBLE), hued(BrainCoral, 0.10, [0.5, 1.9], 3, 1.9, CORAL), hued(StagCoral, 0.17, [0.6, 1.5], 6, 1.9, CORAL), hued(TableCoral, 0.11, [0.9, 2.4], 3, 2.1, CORAL), hued(FanCoral, 0.09, [0.7, 1.9], 4, 1.8, CORAL),
            hued(TubeSponge, 0.07, [0.6, 1.5], 3, 1.6, CORAL), hued(Anemone, 0.07, [0.4, 0.9], 4, 1.2, CORAL), one(GiantClam, 0.03, [0.4, 0.9]), clump(Urchin, 0.05, [0.2, 0.4], 3, 1.0), hued(Starfish, 0.04, [0.14, 0.28], 2, 1.2, CORAL), hued(SoftCoral, 0.11, [0.5, 1.3], 6, 1.9, CORAL), hued(SeaRock, 0.05, [0.6, 1.4], 1, 0.0, CORAL),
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
        Biome::Reef => const { &[hued(Bommie, 0.36, [2.0, 6.5], 1, 0.0, CORAL), clump(Skerry, 0.22, [3.0, 11.0], 2, 9.0)] },
        Biome::Kelp => const { &[Rule { kind: Kelp, share: 0.95, size: [7.0, 26.0], clump: (4, 9.0), hues: &[], at: At::UpTo }] },
        Biome::SandBed => const { &[one(SeaRock, 0.03, [1.5, 5.0]), one(Wreck, 0.0030, [40.0, 95.0])] },
        Biome::SeaGrass => const { &[one(SeaRock, 0.03, [1.0, 2.5])] },
        Biome::Abyss => const { &[one(SeaRock, 0.04, [1.5, 6.0]), one(WhaleBones, 0.0030, [14.0, 26.0]), one(Wreck, 0.0010, [70.0, 130.0])] },
        Biome::Vents => const { &[one(Smoker, 0.35, [6.0, 22.0])] },
        _ => &[],
    }
}

/// What grows below the snow, from the last cushions among the stones over mats of flowers down to dwarf shrubs.
fn alpine(over_snow: f64) -> &'static [Rule] {
    use Flora::*;
    match over_snow {
        o if o > -210.0 => const { &[hued(AlpineFlower, 0.05, [0.07, 0.13], 2, 0.8, ALPINE), one(Pebbles, 0.30, [0.7, 2.6]), one(Boulder, 0.05, [0.5, 1.4])] },
        o if o > -520.0 => const { &[hued(AlpineFlower, 0.26, [0.12, 0.24], 4, 1.6, ALPINE), clump(Heather, 0.06, [0.12, 0.22], 3, 1.3), one(Pebbles, 0.18, [0.7, 2.4])] },
        _ => const { &[clump(Heather, 0.24, [0.22, 0.42], 4, 1.6), hued(Bush, 0.12, [0.35, 0.9], 2, 1.4, BUSHES), hued(AlpineFlower, 0.16, [0.14, 0.28], 4, 1.6, ALPINE), one(Pebbles, 0.10, [0.7, 2.0])] },
    }
}

/// Some plants are at home in parts of the world only. What stands in their place elsewhere, if anything.
fn local(rule: &'static Rule, b: Biome, s: &Site, luck: f64) -> Option<&'static Rule> {
    use crate::biome::{realm, Realm};
    use Flora::*;
    let warm = warmth(s.d.y, s.h);
    match rule.kind {
        Saguaro | PricklyPear | BarrelCactus if realm(s.d) != Realm::New => match rule.kind {
            Saguaro if luck < 0.22 => Some(const { &one(DeadTree, 1.0, [2.5, 5.5]) }),
            Saguaro => None,
            PricklyPear => Some(const { &clump(GoldGrass, 1.0, [0.4, 0.9], 3, 1.6) }),
            _ => Some(const { &hued(Bush, 1.0, [0.6, 1.5], 1, 0.0, DRY_BUSH) }),
        },
        Agave if matches!(realm(s.d), Realm::East) => Some(const { &one(Tumbleweed, 1.0, [0.5, 1.0]) }),
        TermiteMound if !matches!(realm(s.d), Realm::Old | Realm::South) => None,
        // Reeds of the north are lower, and there are no thickets of them on the tundra
        Reed | Cattail if warm < 0.20 => Some(const { &clump(CottonGrass, 1.0, [0.3, 0.6], 4, 1.4) }),
        Skull if b == Biome::Dunes && luck < 0.5 => None,
        _ => Some(rule),
    }
}

/// How far a plant or rock of this height is drawn (m).
pub fn reach(kind: Flora, size: f32) -> f32 {
    if kind == Flora::Shingle {
        return 19.0 * size;
    }
    let low = matches!(kind, Flora::Lotus | Flora::Log | Flora::Driftwood | Flora::GardenEels | Flora::Litter | Flora::Wrack) as u32 as f32;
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

/// Cells of the Moon, about as large as those of the Earth.
pub const MOON_SMALL: u8 = SMALL - 2;
pub const MOON_LARGE: u8 = LARGE - 2;

/// Rocks of the Moon on the patch of `key`, of level `MOON_SMALL` or `MOON_LARGE`, relative to its middle.
pub fn moon_patch(key: TileKey) -> Patch {
    use crate::moon::{blocks, mare, moon_height, R_MOON};
    let big = key.level == MOON_LARGE;
    let high = |d: DVec3| moon_height(d.x, d.y, d.z, 0.0);
    let mid = sample(key, 0.5, 0.5, 1.0);
    let center = mid.scale(R_MOON + high(mid));
    let mut out = Patch { key, center, items: Vec::new(), kinds: Vec::new(), solids: Vec::new() };
    let (east, north) = hub_frame(mid);
    let salt = SEED + 7411 + key.level as i32 * 7 + key.face as i32 * 131;
    let fine = if big { 24usize } else { 18 };
    let near: Vec<_> = crate::structures::all_structures().iter().filter(|s| s.on_moon && s.center.normalize().dist(mid) * R_MOON < s.flat * 1.5 + 2_000.0).map(|s| (s.center.normalize(), s.flat.max(60.0) * 1.12)).collect();
    let sea = mare(mid.x, mid.y, mid.z);
    // Craters are known on a coarse grid
    let coarse = if big { 9usize } else { 4 };
    let strewn: Vec<f64> = (0..coarse * coarse).map(|k| blocks(sample(key, (k % coarse) as f64 + 0.5, (k / coarse) as f64 + 0.5, coarse as f64))).collect();
    for k in 0..fine * fine {
        let (i, j) = (k % fine, k / fine);
        let r = |n: i32| hash3a((key.ix * fine as u32 + i as u32) as i32, (key.iy * fine as u32 + j as u32) as i32, n, salt);
        let d = sample(key, i as f64 + r(3), j as f64 + r(4), fine as f64);
        // Not even near a crater would there be one
        if r(2) > 0.80 {
            continue;
        }
        let at = |v: usize, q: f64| (((v as f64 + q) / fine as f64 * coarse as f64 + r(12) - 0.5).max(0.0) as usize).min(coarse - 1);
        let b = strewn[at(j, r(4)) * coarse + at(i, r(3))];
        let (kind, size) = if big {
            if r(2) > 0.035 * (1.0 - 0.4 * sea) + 0.52 * b {
                continue;
            }
            let q = r(5).powi(3);
            match r(6) {
                x if x < 0.48 => (Flora::MoonRock, 1.1 + 5.5 * q + 7.0 * b * q * q),
                x if x < 0.72 => (Flora::MoonSlab, 1.2 + 4.5 * q + 5.0 * b * q * q),
                _ => (Flora::MoonRubble, 1.6 + 3.5 * q + 2.5 * b),
            }
        } else {
            if r(2) > 0.30 + 0.50 * b {
                continue;
            }
            match r(6) {
                x if x < 0.66 => (Flora::MoonStones, 0.6 + 1.7 * r(5) * r(7)),
                x if x < 0.90 => (Flora::MoonRock, 0.16 + 0.75 * r(5).powi(3)),
                _ => (Flora::MoonRubble, 0.5 + 0.9 * r(5) * r(7)),
            }
        };
        if near.iter().any(|(c, w)| c.dist(d) * R_MOON < *w) || crate::ruins::on_moon_if_known(d) == Some(true) {
            continue;
        }
        let h = high(d);
        let step = 2.5 / R_MOON;
        let g = [east, north].map(|a| (high(d.add(a.scale(step)).normalize()) - h) / 2.5);
        let steep = g[0].hypot(g[1]);
        if steep > 0.75 {
            continue;
        }
        let up = d.sub(east.scale(g[0])).sub(north.scale(g[1])).normalize();
        let (s, c) = (r(8) * std::f64::consts::TAU).sin_cos();
        let a = east.scale(c).add(north.scale(s));
        let fwd = a.sub(up.scale(a.dot(up))).normalize();
        let p = d.scale(R_MOON + h - size * (0.02 + 0.07 * r(9))).sub(center);
        let shade = (0.86 + 0.28 * r(10)) * (1.0 - 0.36 * sea);
        out.items.extend_from_slice(&[p.x as f32, p.y as f32, p.z as f32, size as f32, fwd.x as f32, fwd.y as f32, fwd.z as f32, tint([shade, shade, shade * (1.0 + 0.10 * sea)]), up.x as f32, up.y as f32, up.z as f32, r(11) as f32]);
        out.kinds.push(kind);
        if size > 1.0 {
            out.solids.push((d.scale(R_MOON + h).sub(center), size * if kind == Flora::MoonRubble { 0.62 } else { 0.56 }));
        }
    }
    out
}

fn sample(key: TileKey, i: f64, j: f64, n: f64) -> DVec3 {
    let k = 2.0 / (1u32 << key.level) as f64;
    cube_to_sphere_dir(key.face, -1.0 + (key.ix as f64 + i / n) * k, -1.0 + (key.iy as f64 + j / n) * k)
}

fn height(d: DVec3) -> f64 {
    terrain_height(d.x, d.y, d.z, FINE_M)
}

/// How far a rock of this size at `p` has to go down so that no side of it hangs over the ground. At the edge of a drop
/// it cannot lie at all.
fn seat(kind: Flora, p: DVec3, h: f64, size: f64, east: DVec3, north: DVec3) -> Option<f64> {
    if !matches!(kind, Flora::Boulder | Flora::Basalt | Flora::IceBlock | Flora::SeaRock | Flora::Bommie) {
        return Some(0.0);
    }
    let r = size.min(8.0) * 0.5 / R_EARTH;
    let low = (0..8).map(|k| (k as f64 * std::f64::consts::FRAC_PI_4).sin_cos()).map(|(s, c)| (c * r, s * r)).map(|o| drawn_height(p.add(east.scale(o.0)).add(north.scale(o.1)).normalize())).fold(h, f64::min);
    Some(h - low).filter(|v| *v < size * 0.6)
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
    let mut l = Laying::new(key);
    while !l.step(land) {}
    l.out
}

/// A patch that is being planted bit by bit, as all at once would hold up a picture or two on a phone.
pub struct Laying {
    pub out: Patch,
    sites: Vec<(Biome, Site)>,
    frame: (DVec3, DVec3),
    wonder: bool,
    beds: Option<Beds>,
    /// Bits done so far.
    at: usize,
}

impl Laying {
    pub fn new(key: TileKey) -> Self {
        let mid = sample(key, 0.5, 0.5, 1.0);
        let center = mid.scale(R_EARTH + height(mid));
        let out = Patch { key, center, items: Vec::new(), kinds: Vec::new(), solids: Vec::new() };
        Self { out, sites: Vec::new(), frame: hub_frame(mid), wonder: crate::wonders::near(mid).is_some(), beds: None, at: 0 }
    }

    /// The next bit, a fraction of a millisecond; `true` once all is done.
    pub fn step(&mut self, land: &dyn Land) -> bool {
        let key = self.out.key;
        let big = key.level == LARGE;
        // The country is known on a coarse grid, plants are placed on a fine one
        let (coarse, fine) = if big { (7usize, 21usize) } else { (4, 16) };
        let mut k = self.at;
        self.at += 1;
        if k < coarse * coarse {
            let s = site_at(sample(key, (k % coarse) as f64 + 0.5, (k / coarse) as f64 + 0.5, coarse as f64));
            self.sites.push((s.biome(), s));
            return false;
        }
        k -= coarse * coarse;
        if k < fine * fine {
            plant(&mut self.out, &self.sites, self.wonder, (coarse, fine), k, self.frame, land);
            return false;
        }
        if big {
            in_the_sea(&mut self.out, land);
            return true;
        }
        let beds = self.beds.get_or_insert_with(|| Beds::new(key));
        if !beds.done() {
            beds.step(&mut self.out, land, self.frame.0, self.frame.1);
            self.at -= 1;
            return false;
        }
        k -= fine * fine;
        if k < self.sites.len() {
            by_the_water(&mut self.out, &self.sites, coarse, k, land);
        }
        k + 1 >= self.sites.len()
    }
}

/// What grows in one of the cells of a patch.
fn plant(out: &mut Patch, sites: &[(Biome, Site)], wonder: bool, (coarse, fine): (usize, usize), k: usize, (east, north): (DVec3, DVec3), land: &dyn Land) {
    let key = out.key;
    let big = key.level == LARGE;
    let salt = SEED + 5201 + key.level as i32 * 7 + key.face as i32 * 131;
    let (i, j) = (k % fine, k / fine);
    let r = |n: i32| hash3a((key.ix * fine as u32 + i as u32) as i32, (key.iy * fine as u32 + j as u32) as i32, n, salt);
    // Jitter the choice of country too, or its borders would show as squares
    let c = |v: usize, q: f64| (((v as f64 + 0.5 + (q - 0.5) * fine as f64 / coarse as f64 * 0.9) / fine as f64 * coarse as f64).max(0.0) as usize).min(coarse - 1);
    let (biome, s) = &sites[c(j, r(1)) * coarse + c(i, r(0))];
    let d = sample(key, i as f64 + 0.1 + 0.8 * r(3), j as f64 + 0.1 + 0.8 * r(4), fine as f64);
    let bar = crate::rivers::gravel(d) > 0.15 + 0.5 * r(6);
    if !bar && s.river > 0.2 && *biome != Biome::Marsh || s.canyon > 0.5 {
        return;
    }
    let mut roll = r(2);
    // Stones look out of the snow of the mountains, no blocks of ice
    let snowy = *biome == Biome::IceCap && s.h > 160.0;
    let list = if bar { BANK[big as usize] } else { match (snowy, big) { (true, true) => SNOWY[0], (true, false) => SNOWY[1], (_, true) => large(*biome), _ if *biome == Biome::Alpine => alpine(s.over_snow()), _ => small(*biome) } };
    let Some(rule) = list.iter().find(|q| { roll -= q.share; roll < 0.0 }) else { return };
    let Some(rule) = local(rule, *biome, s, r(7)) else { return };
    if wonder && crate::wonders::cover(d).is_some_and(|c| c.0 > 0.1) {
        return;
    }
    if crate::rivers::running(d) {
        return;
    }
    // Only reeds and dead trees stand in water, and those no further out than the shallows
    if matches!(biome, Biome::Marsh | Biome::LakeShore | Biome::Oasis) {
        let most = match rule.kind {
            Flora::Reed | Flora::Cattail => 0.40 + 0.10 * r(5),
            Flora::DeadTree => 0.7,
            _ => 0.25,
        };
        if crate::terrain::still_water(d, height(d)) > most {
            return;
        }
    }
    place(out, rule, d, if snowy || bar { Biome::Alpine } else { *biome }, east, north, &r, land);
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
    if steep > if matches!(rule.kind, Flora::Boulder | Flora::Pebbles | Flora::SeaRock | Flora::Bommie | Flora::Skerry | Flora::Basalt) { 0.9 } else { 0.55 } {
        if !wet && steep < 1.7 && !matches!(b, Biome::IceCap | Biome::Dunes | Biome::SaltPan) {
            crop_out(out, rule, d, b, [gx, gz], east, north, r, land);
        }
        return;
    }
    let (n, spread) = rule.clump;
    for m in 0..n as i32 {
        let q = |k: i32| r(10 + m * 8 + k);
        let (a, dist) = (q(0) * std::f64::consts::TAU, if n > 1 { spread * q(1).sqrt() } else { 0.0 });
        let (dx, dz) = (a.cos() * dist, a.sin() * dist);
        let p = d.add(east.scale(dx / R_EARTH)).add(north.scale(dz / R_EARTH)).normalize();
        let natural = drawn_height(p);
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
        let Some(seat) = (if rule.at == At::Ground { seat(rule.kind, p, natural, size, east, north) } else { Some(0.0) }) else { continue };
        let sink = size * 0.03 + if rule.at == At::Ground { (steep * size.min(2.0) * 0.18).max(seat) } else { 0.0 };
        push(out, rule.kind, p, y - sink, size, a * 3.7, hue(rule.hues, q(4), q(5)), q(6), [gx, gz], east, north);
        if !wet && size > 1.4 {
            if let Some(w) = girth(rule.kind) {
                out.solids.push((p.scale(R_EARTH + h).sub(out.center), size * w));
            }
        }
    }
}

/// Where it is too steep for a plant the rock comes through: ribs of it deep in the ground, and pieces that have come off.
#[allow(clippy::too_many_arguments)]
fn crop_out(out: &mut Patch, rule: &Rule, d: DVec3, b: Biome, grad: [f64; 2], east: DVec3, north: DVec3, r: &dyn Fn(i32) -> f64, land: &dyn Land) {
    let big = rule.size[1] > 3.0;
    let hues: &[[f64; 3]] = match b {
        Biome::Savanna | Biome::Badlands => SAND_ROCK,
        Biome::Volcanic => LAVA_ROCK,
        _ => &[[1.0, 1.0, 1.0], [0.82, 0.86, 0.90], [1.12, 1.04, 0.92]],
    };
    for m in 0..if big { 2 } else { 3 } {
        let q = |k: i32| r(60 + m * 8 + k);
        let (a, far) = (q(0) * std::f64::consts::TAU, if big { 6.0 } else { 2.2 } * q(1).sqrt());
        let (dx, dz) = (a.cos() * far, a.sin() * far);
        let p = d.add(east.scale(dx / R_EARTH)).add(north.scale(dz / R_EARTH)).normalize();
        let natural = drawn_height(p);
        let (h, kerb) = land.shaped(p, natural);
        let rib = big || q(2) < 0.45;
        let size = if big { 1.6 + 3.6 * q(3) * q(4) } else if rib { 0.5 + 1.1 * q(3) * q(4) } else { 0.6 + 1.0 * q(3) };
        if kerb < size * 0.6 + 0.8 {
            continue;
        }
        let Some(seat) = (if rib { seat(Flora::Boulder, p, natural, size, east, north) } else { Some(0.0) }) else { continue };
        let sink = if rib { size * 0.10 + (size * (0.06 + 0.20 * grad[0].hypot(grad[1]))).max(seat) } else { size * 0.03 };
        push(out, if rib { Flora::Boulder } else { Flora::Pebbles }, p, h - sink, size, q(5) * std::f64::consts::TAU, hue(hues, q(6), q(7)), q(3), grad, east, north);
        if size > 1.4 {
            out.solids.push((p.scale(R_EARTH + h).sub(out.center), size * 0.52));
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
    let lean = if matches!(kind, Flora::Log | Flora::Driftwood | Flora::Starfish | Flora::Shell | Flora::Pebbles | Flora::Shingle | Flora::Litter | Flora::Wrack | Flora::Steam | Flora::Wreck | Flora::WhaleBones | Flora::Skull) { 1.0 } else { 0.25 };
    let up = d.sub(east.scale(grad[0] * lean)).sub(north.scale(grad[1] * lean)).normalize();
    let a = east.scale(yaw.cos()).add(north.scale(yaw.sin()));
    let fwd = a.sub(up.scale(a.dot(up))).normalize();
    let p = d.scale(R_EARTH + y).sub(out.center);
    out.items.extend_from_slice(&[p.x as f32, p.y as f32, p.z as f32, size as f32, fwd.x as f32, fwd.y as f32, fwd.z as f32, tint(hue), up.x as f32, up.y as f32, up.z as f32, phase as f32]);
    out.kinds.push(kind);
}

/// Where a river has left its stones: on the bars of the brooks, and along the waterline of the great ones.
fn stony(d: DVec3) -> f64 {
    crate::rivers::gravel(d).max(crate::math::smoothstep(0.08, 0.20, crate::rivers::water(d)) * crate::rivers::share(d))
}

/// Beds of rolled stones, side by side wherever a river has left its gravel.
struct Beds {
    /// So many cells along each side.
    n: usize,
    at: usize,
    /// Whether any have been found on the first look round.
    any: bool,
    known: crate::quick::HashMap<(usize, usize), f64>,
}

impl Beds {
    const LOOK: usize = 9;

    fn new(key: TileKey) -> Self {
        let across = |a: DVec3, b: DVec3| a.dist(b) * R_EARTH;
        let n = (across(sample(key, 0.0, 0.5, 1.0), sample(key, 1.0, 0.5, 1.0)) / 1.75).round().max(2.0) as usize;
        Self { n, at: 0, any: false, known: Default::default() }
    }

    fn done(&self) -> bool {
        let look = Self::LOOK * Self::LOOK;
        self.at >= look && (!self.any || self.at >= look + self.n * self.n)
    }

    fn step(&mut self, out: &mut Patch, land: &dyn Land, east: DVec3, north: DVec3) {
        let (key, n, at) = (out.key, self.n, self.at);
        self.at += 1;
        if at < Self::LOOK * Self::LOOK {
            // Is there any here at all?
            if stony(sample(key, (at % Self::LOOK) as f64 + 0.5, (at / Self::LOOK) as f64 + 0.5, Self::LOOK as f64)) >= 0.05 {
                (self.any, self.at) = (true, Self::LOOK * Self::LOOK);
            }
            return;
        }
        let (i, j) = ((at - Self::LOOK * Self::LOOK) % n, (at - Self::LOOK * Self::LOOK) / n);
        let salt = SEED + 5_407 + key.face as i32 * 23;
        let r = |s: i32| hash3a((key.ix * 64) as i32 + i as i32, (key.iy * 64) as i32 + j as i32, s, salt);
        let d = sample(key, i as f64 + 0.25 + 0.5 * r(0), j as f64 + 0.25 + 0.5 * r(1), n as f64);
        let g = stony(d);
        // The water sorts them: bars of large ones, and sand and fine gravel in between
        let k = R_EARTH / 17.0;
        let bar = 0.5 + 0.9 * crate::noise::grad_fbm3(d.x * k, d.y * k, d.z * k, SEED + 5_411, 2, 0.0, 0.0);
        // Thinner towards the meadow, but none out in the stream
        // Round the bars lie smaller ones by themselves, so that these do not end like a carpet
        let rim = bar < 0.36 + 0.10 * r(8);
        if rim && (bar < 0.22 || r(9) < 0.35 + 3.0 * (0.36 - bar).max(0.0)) || g < 0.22 + 0.45 * r(2) || crate::rivers::running(d) || land.built(d) {
            return;
        }
        let mut high = |i: usize, j: usize| *self.known.entry((i, j)).or_insert_with(|| drawn_height(sample(key, i as f64, j as f64, n as f64)));
        let (a, b, c) = (high(i, j), high(i + 1, j), high(i, j + 1));
        let h = drawn_height(d);
        // The slope along the edges of the cell, as one towards the east and the north
        let (o, x, z) = (sample(key, i as f64, j as f64, n as f64), sample(key, i as f64 + 1.0, j as f64, n as f64), sample(key, i as f64, j as f64 + 1.0, n as f64));
        let flat = |v: DVec3| (v.sub(o).dot(east) * R_EARTH, v.sub(o).dot(north) * R_EARTH);
        let ((xe, xn), (ze, zn)) = (flat(x), flat(z));
        let det = xe * zn - xn * ze;
        if h < 0.3 || det.abs() < 1e-6 {
            return;
        }
        let grad = [((b - a) * zn - (c - a) * xn) / det, ((c - a) * xe - (b - a) * ze) / det];
        if grad[0].hypot(grad[1]) > 0.7 {
            return;
        }
        let size = if rim { 0.65 + 0.65 * r(3) } else { 1.55 + 1.5 * ((bar - 0.36) * 1.5).clamp(0.0, 1.0) * (0.4 + 0.6 * r(3)) };
        push(out, Flora::Shingle, d, h - 0.012 * size, size, r(4) * 6.3, hue(&[[1.0, 1.0, 1.0], [1.06, 1.0, 0.92], [0.94, 0.98, 1.02]], r(5), 0.3 + 0.4 * r(6)), r(7), grad, east, north);
    }
}

/// What does not follow from the country alone: weed on the beach, gravel, lotus on pools. One of the sites at a time.
fn by_the_water(out: &mut Patch, sites: &[(Biome, Site)], coarse: usize, c: usize, land: &dyn Land) {
    let key = out.key;
    let mid = sample(key, 0.5, 0.5, 1.0);
    let (east, north) = hub_frame(mid);
    let salt = SEED + 5303 + key.face as i32 * 17;
    let r = |k: i32, n: i32| hash3a((key.ix as i32) * 31 + k, key.iy as i32, n, salt);
    let warm = warmth(mid.y, 0.0);
    // Old arms of the great rivers of the jungle lie full of lilies, larger than elsewhere
    let arms = crate::basin::hold(mid) > 0.9;
    let (b, s) = &sites[c];
    // Weed lies in a line where the highest waves have left it
    if *b == Biome::Beach && warm > 0.10 {
        for m in 0..10 {
            let k = (c * 10 + m) as i32 + 900;
            let d = sample(key, (c % coarse) as f64 + r(k, 0), (c / coarse) as f64 + r(k, 1), coarse as f64);
            let h = height(d);
            let step = 2.0 / R_EARTH;
            let grad = [east, north].map(|e| (height(d.add(e.scale(step)).normalize()) - h) / 2.0);
            let steep = grad[0].hypot(grad[1]);
            // Within a stride or two of that line, whatever the slope
            if (h - 1.05).abs() > (steep * 1.1).clamp(0.02, 0.30) || !(0.004..0.4).contains(&steep) || crate::rivers::running(d) || land.built(d) {
                continue;
            }
            let size = 1.0 + 1.3 * r(k, 2);
            push(out, Flora::Wrack, d, h - 0.004, size, grad[0].atan2(-grad[1]) + 0.3 * (r(k, 4) - 0.5), NO_TINT, r(k, 7), grad, east, north);
        }
    }
    // Gravel along rivers
    if s.river > 0.04 && !matches!(b, Biome::Marsh | Biome::LakeShore | Biome::Oasis) && (*b as u8) < Biome::Reef as u8 {
        for m in 0..9 {
            let k = (c * 9 + m) as i32 + 500;
            let d = sample(key, (c % coarse) as f64 + r(k, 0), (c / coarse) as f64 + r(k, 1), coarse as f64);
            let h = height(d);
            if !(0.10..0.62).contains(&site(d, h, 0.0).river) || h < 0.3 || crate::rivers::running(d) || land.built(d) {
                continue;
            }
            let size = 0.5 + 1.3 * r(k, 2) * r(k, 3);
            let step = 2.0 / R_EARTH;
            let grad = [east, north].map(|e| (height(d.add(e.scale(step)).normalize()) - h) / 2.0);
            if grad[0].hypot(grad[1]) < 0.7 {
                push(out, Flora::Pebbles, d, h - 0.03 * size, size, r(k, 4) * 6.3, hue(SHINGLE, r(k, 5), r(k, 6)), r(k, 7), grad, east, north);
            }
        }
    }
    if !matches!(b, Biome::Marsh | Biome::LakeShore | Biome::Oasis) && !arms || warm < 0.35 {
        return;
    }
    let _ = s;
    for m in 0..7 {
        let k = (c * 7 + m) as i32;
        let d = sample(key, (c % coarse) as f64 + r(k, 0), (c / coarse) as f64 + r(k, 1), coarse as f64);
        let h = height(d);
        let here = site(d, h, 0.0);
        // Still water is drawn as part of the ground
        if here.river > 0.6 && !land.built(d) && (!crate::rivers::running(d) || crate::basin::still(d)) {
            push(out, Flora::Lotus, d, h + 0.03, (1.2 + 1.4 * r(k, 2)) * if arms { 1.5 } else { 1.0 }, r(k, 3) * 6.3, hue(&[[1.0, 1.0, 1.0], [1.05, 0.95, 0.8]], r(k, 4), 0.5), r(k, 5), [0.0; 2], east, north);
        }
    }
}

/// Ice and rocks in the sea.
fn in_the_sea(out: &mut Patch, land: &dyn Land) {
    let key = out.key;
    let mid = sample(key, 0.5, 0.5, 1.0);
    let (east, north) = hub_frame(mid);
    let salt = SEED + 5303 + key.face as i32 * 17;
    let r = |k: i32, n: i32| hash3a((key.ix as i32) * 31 + k, key.iy as i32, n, salt);
    let warm = warmth(mid.y, 0.0);
    // Cold seas carry icebergs, warm and rocky coasts have stacks off the shore
    for m in 0..5 {
        let d = sample(key, r(m, 10), r(m, 11), 1.0);
        let h = height(d);
        if (-16.0..-2.5).contains(&h) && warm > 0.12 && r(m, 16) < 0.16 {
            let size = 12.0 + 26.0 * r(m, 17);
            push(out, Flora::SeaStack, d, h, size - h, r(m, 18) * 6.3, hue(&[[1.0, 1.0, 1.0], [1.4, 1.25, 1.05], [0.6, 0.6, 0.65]], r(m, 19), 0.5), 0.0, [0.0; 2], east, north);
        }
    }
    // The currents bring icebergs together
    let k = R_EARTH / 7_000.0;
    let drift = 0.5 + 1.1 * crate::noise::grad_fbm3(mid.x * k, mid.y * k, mid.z * k, SEED + 5_419, 2, 0.0, 0.0);
    let cold = (1.0 - (warm - 0.04) / 0.22).clamp(0.0, 1.0);
    for m in 0..6 {
        let d = sample(key, r(m, 60), r(m, 61), 1.0);
        let h = height(d);
        if h > -9.0 || r(m, 62) > cold * (drift - 0.18).clamp(0.02, 0.9) || crate::rivers::running(d) {
            continue;
        }
        let q = r(m, 63);
        let kind = if q < 0.42 { Flora::IcePeak } else if q < 0.74 { Flora::IceTable } else { Flora::Iceberg };
        // No larger than the water is deep
        let most = if kind == Flora::Iceberg { 9.0 } else { 58.0 };
        let size = ((if kind == Flora::Iceberg { 3.0 } else { 9.0 }) + most * r(m, 64).powi(2)).min(-h * 1.6);
        let shade = 0.94 + 0.08 * r(m, 65);
        let y = if kind == Flora::Iceberg { -0.06 * size } else { 0.0 };
        push(out, kind, d, y, size, r(m, 66) * 6.3, [shade, shade, shade * 1.01], r(m, 67), [0.0; 2], east, north);
        out.solids.push((d.scale(R_EARTH).sub(out.center), size * match kind { Flora::IceTable => 0.95, Flora::IcePeak => 0.62, _ => 0.70 }));
        // What has broken off it
        for i in 0..3 + (r(m, 68) * 6.0) as i32 {
            let k = |n: i32| r(m * 16 + i, 70 + n);
            let (a, far) = (k(0) * std::f64::consts::TAU, size * (1.2 + 1.6 * k(1)) + 3.0);
            let p = d.add(east.scale(a.cos() * far / R_EARTH)).add(north.scale(a.sin() * far / R_EARTH)).normalize();
            let bit = 0.7 + (0.09 * size + 1.0) * k(2) * k(2);
            if height(p) < -3.0 {
                push(out, Flora::IceBlock, p, -0.10 * bit, bit, k(3) * 6.3, [shade, shade, shade * 1.01], k(4), [0.0; 2], east, north);
            }
        }
    }
    // Reefs of rock before the shore, their tops about where the tide ends
    for m in 0..7 {
        let d = sample(key, r(m, 30), r(m, 31), 1.0);
        if !(-7.0..-1.0).contains(&height(d)) || warm < 0.05 || r(m, 32) > 0.45 {
            continue;
        }
        for q in 0..3 + (r(m, 33) * 4.0) as i32 {
            let k = |n: i32| r(m * 8 + q, 40 + n);
            let (a, far) = (k(0) * std::f64::consts::TAU, 6.0 + 26.0 * k(1));
            let p = d.add(east.scale(a.cos() * far / R_EARTH)).add(north.scale(a.sin() * far / R_EARTH)).normalize();
            let h = height(p);
            if !(-9.0..-0.6).contains(&h) || crate::rivers::running(p) || land.built(p) {
                continue;
            }
            let size = ((-h + 1.6 * k(2)) / 0.80).max(1.6);
            push(out, Flora::Skerry, p, h - 0.05 * size, size, k(3) * 6.3, hue(&[[1.0, 1.0, 1.0], [1.25, 1.12, 0.95], [0.75, 0.75, 0.80]], r(m, 34), k(4)), k(5), [0.0; 2], east, north);
        }
    }
}

/// Patches around `d` whose nearest point is within `reach` metres.
pub fn cells_around(d: DVec3, level: u8, reach: f64) -> Vec<TileKey> {
    cells_on(R_EARTH, d, level, reach)
}

/// Cells of a globe of this radius, nearest first.
pub fn cells_on(radius: f64, d: DVec3, level: u8, reach: f64) -> Vec<TileKey> {
    let (e, n) = hub_frame(d);
    // Cells are up to a fifth smaller than their size at the middle of a face
    let step = radius * std::f64::consts::FRAC_PI_2 / (1u32 << level) as f64 * 0.45;
    let k = (reach / step).ceil() as i32;
    let mut keys: Vec<(TileKey, f64)> = Vec::new();
    for j in -k..=k {
        for i in -k..=k {
            let (x, z) = (i as f64 * step, j as f64 * step);
            let dist = x.hypot(z);
            if dist > reach + step {
                continue;
            }
            let key = sphere_dir_to_tile_key(d.add(e.scale(x / radius)).add(n.scale(z / radius)).normalize(), level);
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

    /// Rocks lie everywhere, far thicker around young craters, and none is in the air.
    #[test]
    fn rocks_lie_on_the_moon() {
        use crate::moon::{blocks, moon_height, R_MOON};
        let (mut many, mut few, mut time) = (Vec::new(), Vec::new(), 0.0);
        for n in 0..40 {
            let (a, y) = (n as f64 * 2.4, (n as f64 - 19.5) / 21.0);
            let d = DVec3::new(a.cos() * (1.0 - y * y).sqrt(), y, a.sin() * (1.0 - y * y).sqrt());
            for level in [MOON_SMALL, MOON_LARGE] {
                let t = std::time::Instant::now();
                let p = moon_patch(cells_on(R_MOON, d, level, 10.0)[0]);
                time += t.elapsed().as_secs_f64();
                for i in p.items.chunks_exact(WILD_STRIDE) {
                    let q = p.center.add(DVec3::new(i[0] as f64, i[1] as f64, i[2] as f64));
                    let u = q.normalize();
                    let off = q.len() - R_MOON - moon_height(u.x, u.y, u.z, 0.0);
                    assert!(off < 0.02 && off > -0.1 * i[3] as f64 - 0.05, "{off} of {}", i[3]);
                }
                let mid = p.center.normalize();
                if level == MOON_LARGE { if blocks(mid) > 0.3 { &mut many } else { &mut few }.push(p.kinds.len()) }
            }
        }
        let mean = |v: &[usize]| v.iter().sum::<usize>() as f64 / v.len().max(1) as f64;
        println!("MOON {} by craters {:.0}, {} elsewhere {:.0}, {:.1} ms each", many.len(), mean(&many), few.len(), mean(&few), time * 1000.0 / 80.0);
        assert!(mean(&few) > 12.0);
    }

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
                    let off = p.len() - R_EARTH - drawn_height(q);
                    let size = i[3] as f64;
                    assert!(matches!(kind, Flora::Iceberg | Flora::IceTable | Flora::IcePeak | Flora::IceBlock) || (-0.8 - size * 0.9..0.8 + size * 0.4).contains(&off), "{kind:?} of {size} m lies {off} m off");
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

#[cfg(test)]
mod standing {
    use super::*;
    /// Rocks on ridges and slopes: none of them hangs in the air above the ground as it is drawn.
    #[test]
    fn rocks_lie_on_the_drawn_ground() {
        let (mut rocks, mut worst) = (0, 0.0f64);
        for (lat, lon) in [(61.72f64, -169.54f64), (62.2, -155.2), (62.8, -155.2), (44.76, -156.22)] {
            let (la, lo) = (lat.to_radians(), lon.to_radians());
            let mid = DVec3::new(la.cos() * lo.cos(), la.sin(), la.cos() * lo.sin());
            for key in cells_around(mid, LARGE, 2_500.0) {
                let p = patch(key, &Open);
                for (v, _) in p.items.chunks_exact(WILD_STRIDE).zip(&p.kinds).filter(|(_, k)| **k == Flora::Boulder) {
                    let q = DVec3::new(v[0] as f64, v[1] as f64, v[2] as f64).add(p.center);
                    let (e, n) = hub_frame(q.normalize());
                    for a in 0..8 {
                        let (s, c) = (a as f64 * std::f64::consts::FRAC_PI_4).sin_cos();
                        let foot = q.add(e.scale(c * v[3] as f64 * 0.4)).add(n.scale(s * v[3] as f64 * 0.4));
                        worst = worst.max((q.len() - R_EARTH - drawn_height(foot.normalize())) / v[3] as f64);
                    }
                    rocks += 1;
                }
            }
        }
        println!("{rocks} rocks, the worst hangs {worst:.2} of its height");
        assert!(rocks > 1_000 && worst < 0.12, "{rocks} {worst}");
    }
}
