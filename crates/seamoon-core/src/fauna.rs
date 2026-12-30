//! Wild animals. Every patch of country has its own herds and shoals; those near the player live.

use crate::quick::HashMap;

use crate::biome::{realm, warmth, Biome, Realm, Site};
use crate::creature::{facts, made, stride};
use crate::critter;
use crate::math::{DVec3, Span};
use crate::noise::hash3a;
use crate::road_bed::FINE_M;
use crate::settlement::hub_frame;
use crate::terrain::{terrain_height, R_EARTH, SEED};
use crate::tiles::TileKey;
use crate::wild::{cells_around, site_at, tint, Land, LARGE, NO_TINT, SMALL, WILD_STRIDE};
use crate::wild_mesh::Beast;

/// Way of life.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Life {
    /// Grazes and walks on dry ground.
    Land,
    /// On the edge of the water, in or out.
    Shore,
    /// Walks on the sea floor.
    Floor,
    /// Circles high up: height above the ground.
    Soar(f64),
    /// Flits about at this height.
    Flit(f64),
    /// Shoal swimming between the floor and the surface: share of the depth, size of the shoal (m).
    Shoal(f64, f64),
    /// Cruises alone or in a small group, coming up to breathe.
    Breathe,
    /// Leaps out of the water.
    Leap,
    /// Hangs in the water.
    Drift(f64),
}

struct Species {
    beast: Beast,
    size: [f64; 2],
    herd: [u32; 2],
    /// Calm and in flight (m/s).
    pace: [f64; 2],
    /// Runs from people this close (m).
    shy: f64,
    life: Life,
    hues: &'static [[f64; 3]],
}

const fn sp(beast: Beast, size: [f64; 2], herd: [u32; 2], pace: [f64; 2], shy: f64, life: Life) -> Species {
    Species { beast, size, herd, pace, shy, life, hues: &[] }
}
const fn hs(beast: Beast, size: [f64; 2], herd: [u32; 2], pace: [f64; 2], shy: f64, life: Life, hues: &'static [[f64; 3]]) -> Species {
    Species { beast, size, herd, pace, shy, life, hues }
}

const COATS: &[[f64; 3]] = &[[1.0, 1.0, 1.0], [0.45, 0.45, 0.5], [1.7, 1.6, 1.5], [1.3, 1.0, 0.8]];
const WINGS: &[[f64; 3]] = &[[1.1, 0.5, 0.08], [0.15, 0.45, 1.2], [1.1, 1.05, 0.95], [1.1, 0.95, 0.2], [0.55, 0.2, 0.9], [0.2, 0.9, 0.7]];
const FISH: &[[f64; 3]] = &[[1.0, 0.85, 0.12], [0.15, 0.35, 1.3], [1.2, 0.35, 0.25], [0.95, 0.95, 0.95], [0.25, 1.1, 0.9], [0.9, 0.35, 1.0]];
const PLUMES: &[[f64; 3]] = &[[1.0, 1.0, 1.0], [0.12, 1.9, 0.9], [0.4, 1.6, 1.9], [1.2, 1.9, 0.6]];
const JELLY: &[[f64; 3]] = &[[1.0, 1.0, 1.0], [0.7, 0.95, 1.3], [1.3, 0.8, 0.6]];

/// Those seen from afar, by country.
fn large(b: Biome) -> &'static [Species] {
    use Beast::*;
    use Life::*;
    match b {
        Biome::Savanna => const { &[
            sp(Zebra, [0.9, 1.05], [6, 13], [1.0, 11.0], 28.0, Land), sp(Giraffe, [0.85, 1.05], [2, 5], [1.1, 9.0], 24.0, Land), sp(Elephant, [0.6, 1.08], [4, 8], [1.0, 5.0], 14.0, Land), sp(Antelope, [0.85, 1.05], [8, 18], [1.0, 15.0], 40.0, Land),
            sp(Lion, [0.85, 1.05], [2, 5], [0.9, 8.0], 0.0, Land), sp(Rhino, [0.9, 1.05], [1, 2], [0.8, 7.0], 0.0, Land), sp(Deer, [0.8, 1.0], [3, 8], [1.0, 12.0], 34.0, Land), sp(Capybara, [0.85, 1.05], [4, 9], [0.7, 5.0], 14.0, Land), hs(Wolf, [0.9, 1.0], [1, 2], [1.4, 9.0], 26.0, Land, &[[1.9, 1.1, 0.6]]), sp(Ostrich, [0.85, 1.05], [3, 7], [1.3, 13.0], 35.0, Land), hs(Eagle, [1.8, 2.3], [2, 5], [9.0, 9.0], 0.0, Soar(95.0), &[[0.7, 0.65, 0.6]]),
        ] },
        Biome::Dunes => const { &[sp(Camel, [0.9, 1.05], [3, 9], [1.1, 7.0], 12.0, Land), hs(Eagle, [1.7, 2.2], [1, 3], [9.0, 9.0], 0.0, Soar(110.0), &[[0.7, 0.65, 0.6]])] },
        Biome::Badlands => const { &[sp(Eagle, [1.7, 2.3], [1, 2], [10.0, 10.0], 0.0, Soar(120.0)), sp(Ibex, [0.85, 1.05], [3, 8], [1.0, 10.0], 32.0, Land), sp(Horse, [0.9, 1.05], [3, 7], [1.2, 13.0], 30.0, Land)] },
        Biome::Steppe => const { &[hs(Horse, [0.88, 1.05], [5, 12], [1.2, 14.0], 34.0, Land, COATS), sp(Bison, [0.85, 1.08], [6, 16], [0.9, 9.0], 18.0, Land), sp(Antelope, [0.85, 1.0], [6, 12], [1.0, 15.0], 40.0, Land), sp(Wolf, [0.9, 1.05], [2, 5], [1.6, 10.0], 24.0, Land), sp(Eagle, [1.7, 2.2], [1, 2], [10.0, 10.0], 0.0, Soar(110.0))] },
        Biome::Meadow | Biome::Blossom => const { &[sp(Deer, [0.8, 1.05], [3, 8], [1.0, 12.0], 34.0, Land), hs(Horse, [0.88, 1.05], [3, 7], [1.2, 13.0], 28.0, Land, COATS), sp(Eagle, [1.5, 2.0], [1, 2], [9.0, 9.0], 0.0, Soar(90.0))] },
        Biome::Woods | Biome::Autumn => const { &[sp(Deer, [0.8, 1.05], [2, 6], [1.0, 12.0], 30.0, Land), sp(Bear, [0.85, 1.1], [1, 2], [0.9, 7.0], 0.0, Land), sp(Boar, [0.8, 1.1], [3, 7], [0.9, 8.0], 20.0, Land), sp(Wolf, [0.9, 1.05], [2, 5], [1.5, 10.0], 24.0, Land)] },
        Biome::Bamboo => const { &[hs(Bear, [0.75, 0.9], [1, 3], [0.6, 3.0], 0.0, Land, &[[1.9, 1.9, 1.9]]), sp(Deer, [0.75, 0.95], [2, 5], [1.0, 11.0], 28.0, Land)] },
        Biome::Rainforest => const { &[hs(Parrot, [0.9, 1.1], [5, 12], [8.0, 8.0], 0.0, Soar(38.0), PLUMES), sp(Capybara, [0.85, 1.05], [3, 8], [0.7, 5.0], 14.0, Land), sp(Monkey, [0.9, 1.1], [4, 9], [1.2, 6.0], 16.0, Land), sp(Elephant, [0.5, 0.85], [2, 5], [1.0, 5.0], 12.0, Land)] },
        Biome::Taiga => const { &[sp(Moose, [0.9, 1.05], [1, 3], [1.0, 9.0], 24.0, Land), sp(Wolf, [0.95, 1.1], [3, 7], [1.6, 10.0], 20.0, Land), sp(Bear, [0.95, 1.15], [1, 2], [0.9, 7.0], 0.0, Land), sp(Reindeer, [0.9, 1.0], [4, 10], [1.1, 10.0], 26.0, Land), sp(Deer, [0.85, 1.05], [2, 6], [1.0, 12.0], 30.0, Land)] },
        Biome::Tundra => const { &[sp(Reindeer, [0.9, 1.05], [8, 20], [1.1, 10.0], 28.0, Land), hs(Fox, [0.95, 1.1], [1, 2], [1.4, 8.0], 20.0, Land, &[[1.6, 3.0, 5.0]]), hs(Bison, [0.75, 0.9], [4, 9], [0.8, 7.0], 14.0, Land, &[[0.9, 0.95, 1.0]]), hs(Wolf, [0.95, 1.1], [2, 5], [1.6, 10.0], 20.0, Land, &[[1.8, 1.85, 1.95]]), sp(Penguin, [0.9, 1.1], [10, 24], [0.4, 1.4], 4.0, Land)] },
        Biome::IceCap => const { &[sp(PolarBear, [0.95, 1.2], [1, 2], [1.0, 7.0], 0.0, Land), hs(Fox, [0.95, 1.1], [1, 2], [1.4, 8.0], 20.0, Land, &[[1.6, 3.0, 5.0]]), sp(Penguin, [0.9, 1.1], [14, 34], [0.4, 1.4], 4.0, Land), sp(Seal, [0.9, 1.1], [4, 10], [0.25, 1.2], 6.0, Land)] },
        Biome::Marsh => const { &[sp(Heron, [0.9, 1.1], [2, 6], [0.6, 3.0], 16.0, Shore), sp(Crocodile, [0.7, 1.1], [1, 4], [0.4, 3.0], 0.0, Shore), sp(Hippo, [0.85, 1.05], [2, 6], [0.6, 5.0], 0.0, Shore), sp(Capybara, [0.85, 1.05], [4, 9], [0.7, 5.0], 14.0, Shore), sp(Flamingo, [0.9, 1.1], [12, 30], [0.6, 3.0], 14.0, Shore)] },
        Biome::Mangrove => const { &[sp(Crocodile, [0.7, 1.15], [1, 4], [0.4, 3.0], 0.0, Shore), sp(Heron, [0.9, 1.1], [2, 6], [0.6, 3.0], 16.0, Shore), sp(Monkey, [0.9, 1.1], [3, 8], [1.2, 6.0], 14.0, Land)] },
        Biome::Alpine => const { &[
            sp(Ibex, [0.85, 1.1], [4, 10], [1.0, 9.0], 30.0, Land), hs(Ibex, [0.9, 1.1], [2, 7], [0.9, 8.0], 26.0, Land, &[[2.2, 2.4, 2.8]]), hs(Bison, [0.8, 0.95], [4, 10], [0.7, 6.0], 14.0, Land, &[[0.45, 0.42, 0.42], [0.9, 0.9, 0.95]]),
            sp(Bear, [0.85, 1.05], [1, 2], [0.9, 7.0], 0.0, Land), sp(Deer, [0.85, 1.05], [3, 8], [1.0, 12.0], 34.0, Land), hs(Fox, [0.9, 1.05], [1, 2], [1.4, 8.0], 20.0, Land, COATS), sp(Eagle, [1.9, 2.4], [1, 3], [11.0, 11.0], 0.0, Soar(120.0))] },
        Biome::Beach => const { &[sp(Tortoise, [0.9, 1.5], [1, 4], [0.15, 0.2], 0.0, Land), sp(Penguin, [0.9, 1.1], [10, 26], [0.4, 1.4], 4.0, Land), sp(Seal, [0.8, 1.05], [3, 9], [0.25, 1.2], 7.0, Shore), sp(Heron, [0.8, 1.0], [2, 5], [0.7, 3.0], 16.0, Shore)] },
        Biome::Oasis => const { &[sp(Camel, [0.9, 1.05], [4, 9], [0.9, 7.0], 8.0, Shore), sp(Flamingo, [0.9, 1.1], [8, 20], [0.6, 3.0], 12.0, Shore), sp(Antelope, [0.85, 1.0], [4, 10], [1.0, 14.0], 30.0, Land)] },
        Biome::SaltPan => const { &[sp(Flamingo, [0.9, 1.1], [16, 34], [0.6, 3.0], 16.0, Shore), hs(Fox, [0.8, 0.95], [1, 2], [1.4, 8.0], 20.0, Land, &[[1.25, 1.9, 2.8]])] },
        Biome::LakeShore => const { &[sp(Heron, [0.9, 1.1], [2, 6], [0.6, 3.0], 16.0, Shore), sp(Deer, [0.8, 1.05], [3, 7], [1.0, 12.0], 30.0, Land), sp(Moose, [0.9, 1.0], [1, 2], [0.9, 8.0], 20.0, Shore), sp(Flamingo, [0.9, 1.1], [0, 14], [0.6, 3.0], 14.0, Shore)] },
        Biome::Volcanic => const { &[hs(Eagle, [1.8, 2.3], [1, 3], [10.0, 10.0], 0.0, Soar(120.0), &[[0.7, 0.65, 0.6]])] },
        Biome::Reef | Biome::SeaGrass => const { &[sp(Dolphin, [2.2, 3.0], [4, 9], [6.0, 8.0], 0.0, Leap), sp(Shark, [1.8, 3.2], [1, 3], [1.8, 5.0], 0.0, Shoal(0.45, 9.0)), sp(Hammerhead, [2.8, 4.0], [1, 6], [1.8, 4.0], 0.0, Shoal(0.40, 14.0)), sp(Manta, [3.5, 5.5], [1, 4], [1.8, 3.0], 0.0, Shoal(0.50, 14.0))] },
        Biome::Kelp => const { &[sp(Shark, [2.5, 4.0], [1, 2], [1.8, 4.0], 0.0, Shoal(0.5, 6.0)), sp(Orca, [6.0, 8.0], [2, 5], [4.0, 6.0], 0.0, Breathe), sp(Dolphin, [2.0, 2.6], [4, 9], [6.0, 8.0], 0.0, Leap)] },
        Biome::SandBed => const { &[sp(Humpback, [12.0, 15.0], [1, 3], [2.6, 4.0], 0.0, Breathe), sp(Dolphin, [2.2, 3.2], [5, 14], [6.5, 8.0], 0.0, Leap), sp(Tuna, [1.4, 2.4], [14, 34], [6.0, 9.0], 0.0, Shoal(0.35, 14.0)), sp(Orca, [6.0, 8.0], [3, 6], [4.0, 6.0], 0.0, Breathe), sp(Swordfish, [2.5, 4.0], [1, 3], [6.0, 9.0], 0.0, Shoal(0.3, 12.0)), sp(Manta, [4.0, 6.0], [1, 5], [2.0, 3.0], 0.0, Shoal(0.35, 16.0))] },
        Biome::Abyss | Biome::Vents => const { &[sp(SpermWhale, [13.0, 18.0], [1, 3], [2.6, 4.0], 0.0, Breathe), sp(Humpback, [12.0, 15.0], [1, 3], [2.6, 4.0], 0.0, Breathe), sp(Dolphin, [2.2, 3.2], [6, 18], [7.0, 9.0], 0.0, Leap), sp(Tuna, [1.4, 2.6], [14, 34], [6.0, 9.0], 0.0, Shoal(0.02, 14.0)), sp(Swordfish, [2.5, 4.2], [1, 3], [7.0, 9.0], 0.0, Shoal(0.012, 10.0))] },
        Biome::PackIce => &[],
    }
}

/// Small ones, seen only close by.
fn small(b: Biome) -> &'static [Species] {
    use Beast::*;
    use Life::*;
    match b {
        // Marmots, and hares that are white near the snow
        Biome::Alpine => const { &[hs(Capybara, [0.34, 0.46], [2, 6], [0.6, 4.0], 14.0, Land, &[[1.1, 1.0, 0.9], [0.8, 0.75, 0.75]]), hs(Rabbit, [0.95, 1.15], [1, 3], [1.2, 7.0], 14.0, Land, &[[1.9, 1.9, 1.9], [1.0, 1.0, 1.0]]), hs(Butterfly, [0.05, 0.08], [2, 6], [1.4, 1.4], 0.0, Flit(0.5), WINGS)] },
        Biome::Meadow | Biome::Blossom => const { &[hs(Butterfly, [0.07, 0.11], [3, 8], [1.4, 1.4], 0.0, Flit(0.9), WINGS), hs(Rabbit, [0.9, 1.1], [1, 4], [1.2, 6.0], 12.0, Land, COATS), hs(Butterfly, [0.07, 0.11], [4, 9], [1.4, 1.4], 0.0, Flit(0.8), WINGS)] },
        Biome::Woods | Biome::Autumn | Biome::Bamboo => const { &[hs(Rabbit, [0.9, 1.1], [1, 3], [1.2, 6.0], 12.0, Land, COATS), sp(Fox, [0.9, 1.05], [1, 1], [1.3, 7.0], 16.0, Land), hs(Butterfly, [0.06, 0.10], [2, 5], [1.4, 1.4], 0.0, Flit(1.0), WINGS)] },
        Biome::Rainforest => const { &[hs(Butterfly, [0.10, 0.17], [4, 9], [1.6, 1.6], 0.0, Flit(1.6), WINGS), hs(Frog, [0.08, 0.13], [2, 5], [0.4, 1.5], 3.0, Land, &[[1.0, 1.0, 1.0], [6.0, 0.4, 0.5], [0.5, 0.9, 6.0]]), sp(Lizard, [0.10, 0.22], [1, 3], [0.5, 3.0], 5.0, Land), sp(Bat, [0.5, 0.9], [4, 10], [4.0, 4.0], 0.0, Flit(9.0))] },
        Biome::Badlands | Biome::Dunes | Biome::Volcanic => const { &[sp(Lizard, [0.08, 0.20], [1, 4], [0.6, 3.5], 5.0, Land)] },
        Biome::Savanna | Biome::Steppe => const { &[sp(Lizard, [0.08, 0.18], [1, 2], [0.6, 3.0], 5.0, Land), hs(Rabbit, [0.9, 1.15], [1, 3], [1.3, 7.0], 14.0, Land, COATS), hs(Butterfly, [0.06, 0.09], [2, 4], [1.4, 1.4], 0.0, Flit(0.8), WINGS)] },
        Biome::Tundra | Biome::Taiga => const { &[hs(Rabbit, [1.0, 1.2], [1, 3], [1.2, 7.0], 14.0, Land, &[[1.9, 1.9, 1.9]]), hs(Fox, [0.95, 1.1], [1, 1], [1.3, 7.0], 16.0, Land, COATS)] },
        Biome::Marsh | Biome::LakeShore | Biome::Oasis => const { &[hs(Dragonfly, [0.10, 0.16], [4, 9], [2.6, 2.6], 0.0, Flit(1.1), &[[1.0, 1.0, 1.0], [1.8, 0.4, 0.3]]), hs(Frog, [0.07, 0.12], [2, 5], [0.4, 1.5], 3.0, Shore, &[]), hs(Butterfly, [0.07, 0.11], [2, 5], [1.4, 1.4], 0.0, Flit(1.1), WINGS)] },
        Biome::Beach | Biome::Mangrove => const { &[hs(Crab, [0.13, 0.28], [3, 9], [0.5, 1.8], 4.0, Shore, &[[1.0, 1.0, 1.0], [0.7, 1.2, 1.9], [1.2, 1.7, 1.4]])] },
        Biome::Reef => const { &[
            hs(ReefFish, [0.14, 0.32], [14, 34], [0.9, 2.5], 3.0, Shoal(0.35, 3.2), FISH), hs(AngelFish, [0.18, 0.36], [3, 8], [0.6, 2.0], 2.5, Shoal(0.30, 2.0), &[]), sp(Clownfish, [0.09, 0.14], [3, 7], [0.3, 0.8], 0.0, Shoal(0.10, 0.7)), hs(ReefFish, [0.10, 0.22], [20, 44], [1.0, 3.0], 3.5, Shoal(0.55, 3.6), FISH),
            sp(Turtle, [0.9, 1.3], [1, 2], [0.7, 1.4], 0.0, Shoal(0.45, 3.0)), sp(Octopus, [0.7, 1.2], [1, 1], [0.25, 1.4], 4.0, Floor), sp(Seahorse, [0.12, 0.2], [2, 5], [0.05, 0.1], 0.0, Drift(0.12)), sp(Lobster, [0.4, 0.7], [1, 3], [0.2, 1.0], 3.0, Floor),
        ] },
        Biome::SeaGrass => const { &[sp(Turtle, [0.9, 1.4], [1, 3], [0.7, 1.4], 0.0, Shoal(0.4, 4.0)), sp(Seahorse, [0.12, 0.2], [2, 6], [0.05, 0.1], 0.0, Drift(0.15)), hs(ReefFish, [0.10, 0.2], [10, 26], [0.9, 2.5], 3.0, Shoal(0.4, 3.0), FISH), hs(Crab, [0.2, 0.35], [1, 4], [0.4, 1.4], 3.0, Floor, &[])] },
        Biome::Kelp => const { &[sp(Sardine, [0.16, 0.24], [50, 110], [1.8, 4.0], 5.0, Shoal(0.5, 4.5)), hs(ReefFish, [0.22, 0.4], [6, 16], [0.8, 2.2], 3.0, Shoal(0.35, 4.0), &[[1.2, 0.45, 0.15]]), sp(Seal, [0.8, 1.0], [1, 3], [2.2, 4.0], 0.0, Shoal(0.55, 5.0)), sp(Octopus, [0.8, 1.5], [1, 1], [0.25, 1.4], 4.0, Floor), sp(Salmon, [0.6, 0.9], [8, 20], [1.8, 4.0], 4.0, Shoal(0.6, 4.0))] },
        Biome::SandBed => const { &[sp(Sardine, [0.16, 0.24], [60, 130], [2.0, 4.5], 5.5, Shoal(0.5, 5.0)), hs(Jellyfish, [0.4, 0.9], [4, 12], [0.1, 0.1], 0.0, Drift(0.55), JELLY), hs(Crab, [0.2, 0.45], [2, 5], [0.4, 1.4], 3.0, Floor, &[]), sp(Squid, [0.5, 0.9], [6, 14], [1.4, 4.0], 4.0, Shoal(0.45, 3.0)), sp(Lobster, [0.4, 0.7], [1, 3], [0.2, 1.0], 3.0, Floor)] },
        Biome::Abyss => const { &[sp(GlowJelly, [0.5, 1.6], [3, 9], [0.1, 0.1], 0.0, Drift(0.0)), sp(Angler, [0.5, 1.1], [1, 3], [0.25, 1.0], 0.0, Shoal(0.0, 5.0)), sp(Squid, [2.5, 8.0], [1, 2], [1.0, 3.0], 0.0, Shoal(0.0, 7.0)), sp(Oarfish, [5.0, 9.0], [1, 1], [0.6, 1.0], 0.0, Shoal(0.0, 3.0)), hs(Octopus, [0.4, 0.8], [1, 2], [0.2, 0.8], 0.0, Floor, &[[1.7, 1.3, 1.6]]), hs(Crab, [0.4, 1.4], [1, 4], [0.25, 0.9], 0.0, Floor, &[])] },
        Biome::Vents => const { &[hs(Crab, [0.2, 0.5], [6, 16], [0.3, 1.0], 0.0, Floor, &[[1.3, 3.2, 6.0]]), hs(Lobster, [0.3, 0.5], [3, 8], [0.2, 0.8], 0.0, Floor, &[[2.6, 6.0, 8.0]]), sp(GlowJelly, [0.4, 1.0], [2, 6], [0.1, 0.1], 0.0, Drift(0.0))] },
        _ => &[],
    }
}

/// Is this one at home here: in this climate, this high up, in this part of the world?
fn at_home(sp: &Species, b: Biome, s: &Site) -> bool {
    use Beast::*;
    if s.h < 0.0 {
        return true;
    }
    let (warm, r, snow) = (warmth(s.d.y, s.h), realm(s.d), s.over_snow());
    let north = s.d.y > 0.0;
    // On high mountains few go up to the snow, and only birds pass over it
    if s.h > 700.0 && snow > -120.0 {
        return match sp.beast {
            Ibex => snow < 260.0 && (sp.hues.is_empty() || r == Realm::New),
            Rabbit => snow < 60.0,
            Eagle => snow < 900.0,
            _ => false,
        };
    }
    match sp.beast {
        Zebra | Giraffe | Rhino | Lion | Hippo => r == Realm::Old && warm > 0.58,
        Elephant => matches!(r, Realm::Old | Realm::East) && warm > 0.58,
        Ostrich => matches!(r, Realm::Old | Realm::South),
        Antelope => r != Realm::South,
        Camel => matches!(r, Realm::Old | Realm::East),
        Capybara if b != Biome::Alpine => matches!(r, Realm::New | Realm::South) && warm > 0.50,
        Monkey | Parrot => warm > 0.62,
        Crocodile => warm > 0.58,
        Flamingo => warm > 0.40,
        Tortoise => warm > 0.60,
        Seal => warm < 0.42,
        Penguin => !north && warm < 0.42 && s.h < 160.0,
        PolarBear => north,
        Reindeer | Moose => north,
        Bison => matches!(r, Realm::New | Realm::East) && (b != Biome::Alpine || r == Realm::East),
        // Those of the mountains are white in one part of the world
        Ibex => sp.hues.is_empty() || r == Realm::New,
        Bear if b == Biome::Bamboo => r == Realm::East,
        Bear => matches!(r, Realm::New | Realm::East),
        Boar => matches!(r, Realm::Old | Realm::East),
        Wolf if b == Biome::Savanna => matches!(r, Realm::New | Realm::South),
        Wolf => r != Realm::South,
        Deer if b == Biome::Savanna => matches!(r, Realm::New | Realm::East),
        Frog => warm > 0.26,
        Lizard => warm > 0.40,
        Butterfly | Dragonfly => warm > 0.18,
        Bat => warm > 0.30,
        _ => true,
    }
}

/// Shares of the slots of a cell that are taken.
fn crowd(b: Biome, big: bool) -> f64 {
    match (b, big) {
        (Biome::Savanna, true) => 0.75,
        (Biome::Reef | Biome::Kelp, false) => 0.95,
        (Biome::SandBed | Biome::Abyss | Biome::SeaGrass, false) => 0.55,
        (_, false) => 0.42,
        (Biome::Dunes | Biome::SaltPan | Biome::Volcanic, _) => 0.35,
        _ => 0.5,
    }
}

struct Member {
    /// Where the feet were last known to be dry.
    dry: [f64; 2],
    /// Where it was last drawn.
    seen: Option<DVec3>,
    /// Metres east and north of the home, height above sea level.
    p: [f64; 2],
    h: f64,
    yaw: f64,
    goal: [f64; 2],
    /// Seconds until it thinks of something else.
    rest: f64,
    speed: f64,
    /// How fast it is by now, on the way to `speed`.
    going: f64,
    /// Of the legs or wings.
    phase: f64,
    pitch: f64,
    size: f64,
    hue: f32,
    rnd: [f64; 4],
    /// Bent aside by a diver, for shoals.
    push: [f64; 3],
}

struct Band {
    sp: &'static Species,
    home: DVec3,
    east: DVec3,
    north: DVec3,
    /// Of the ground at home.
    h: f64,
    /// Farthest a member goes from home.
    range: f64,
    rnd: [f64; 4],
    members: Vec<Member>,
}

#[derive(Default)]
pub struct Fauna {
    cells: HashMap<TileKey, Vec<Band>>,
    time: f64,
    /// Instances relative to the origin given to `step`, by kind.
    pub lists: Vec<Vec<f32>>,
    pub count: usize,
    /// Somebody whom the animals notice, and how much they mind (1 is usual).
    pub threat: Option<(DVec3, f64)>,
    /// Whether `creature` makes those with four legs: they are told how fast they go (m/s, in sixteenths).
    pub bodies: bool,
    rng: u32,
    /// Heights of the hips of those that `creature` makes.
    hips: Vec<Option<f64>>,
}

const BIG_REACH: f64 = 1_000.0;
const SMALL_REACH: f64 = 120.0;

fn height(d: DVec3) -> f64 {
    crate::tiles::drawn_height(d)
}

/// Whether a lake, pool or river covers the ground.
fn wet(d: DVec3) -> bool { crate::rivers::running(d) || crate::terrain::still_water(d, height(d)) > 0.25 }

fn terrain_height_of(k: &TileKey) -> f64 {
    let s = 2.0 / (1u32 << k.level) as f64;
    height(crate::tiles::cube_to_sphere_dir(k.face, -1.0 + (k.ix as f64 + 0.5) * s, -1.0 + (k.iy as f64 + 0.5) * s))
}

/// How far an animal of this size is drawn (m).
fn sight(sp: &Species, size: f64) -> f64 {
    let long = match sp.beast {
        Beast::Rabbit | Beast::Fox => 0.7,
        Beast::Penguin | Beast::Tortoise | Beast::Monkey | Beast::Capybara => 1.0 * size,
        b if (b as u8) < Beast::Crab as u8 => 1.7 * size,
        _ => size,
    };
    (long * 330.0).clamp(24.0, BIG_REACH)
}

/// Water that a jellyfish needs to hang in with all its height, below the troughs of the waves (m).
fn afloat(size: f64) -> f64 {
    size * 1.1 + 0.9
}

impl Band {
    fn new(key: TileKey, slot: i32, land: &dyn Land) -> Option<Band> {
        let big = key.level == LARGE;
        let r = |n: i32| hash3a(key.ix as i32 * 16 + slot, key.iy as i32, n, SEED + 6101 + key.face as i32 * 13 + key.level as i32);
        let k = 2.0 / (1u32 << key.level) as f64;
        let home = crate::tiles::cube_to_sphere_dir(key.face, -1.0 + (key.ix as f64 + 0.1 + 0.8 * r(0)) * k, -1.0 + (key.iy as f64 + 0.1 + 0.8 * r(1)) * k);
        let s = site_at(home);
        let mut b = s.biome();
        // Seas under pack ice belong to seals and orcas
        if s.h < -30.0 && warmth(home.y, 0.0) < 0.05 && big {
            b = Biome::Kelp;
        }
        // Snow on mountains far from the poles is for ibexes, not for penguins
        if b == Biome::IceCap && (home.y.abs() < 0.80 || s.h > 160.0) {
            b = Biome::Alpine;
        }
        if r(2) > crowd(b, big) || land.built(home) || s.slope > 0.6 || s.h > 0.0 && crate::rivers::running(home) {
            return None;
        }
        let list = if big { large(b) } else { small(b) };
        let n = list.iter().filter(|sp| at_home(sp, b, &s)).count();
        let sp = list.iter().filter(|sp| at_home(sp, b, &s)).nth((r(3) * n as f64) as usize)?;
        let depth = -s.h;
        let fits = match sp.life {
            Life::Breathe => depth > 24.0,
            Life::Leap => depth > 7.0,
            Life::Shoal(..) => depth > 1.2 + sp.size[1] * 1.5,
            Life::Drift(_) => depth > afloat(sp.size[0]),
            _ => true,
        };
        if !fits {
            return None;
        }
        let (east, north) = hub_frame(home);
        let n = sp.herd[0] + (r(4) * (sp.herd[1] - sp.herd[0] + 1) as f64) as u32;
        let range = match sp.life {
            Life::Land | Life::Shore => (6.0 + n as f64 * 2.2 + sp.pace[0] * 22.0).min(70.0),
            Life::Floor => 9.0,
            Life::Flit(_) => 9.0,
            Life::Soar(_) => 70.0 + 60.0 * r(5),
            Life::Shoal(_, w) => 14.0 + w * 3.0,
            Life::Breathe => 150.0,
            Life::Leap => 110.0,
            Life::Drift(_) => 22.0,
        };
        let mut members: Vec<Member> = (0..n as i32)
            .map(|m| {
                let q = |k: i32| r(20 + m * 9 + k);
                let (a, d) = (q(0) * std::f64::consts::TAU, range * 0.6 * q(1).sqrt());
                let hue = if sp.hues.is_empty() { NO_TINT } else { sp.hues[(q(2) * sp.hues.len() as f64) as usize % sp.hues.len()] };
                // A shoal is of one colour
                let hue = if matches!(sp.life, Life::Shoal(..)) && !sp.hues.is_empty() { sp.hues[(r(6) * sp.hues.len() as f64) as usize % sp.hues.len()] } else { hue };
                let p = [a.cos() * d, a.sin() * d];
                Member { dry: p, p, h: f64::NAN, yaw: q(3) * 6.28, goal: p, rest: q(4) * 8.0, speed: 0.0, going: 0.0, phase: q(5) * 6.28, pitch: 0.0, size: sp.size[0] + (sp.size[1] - sp.size[0]) * q(6), hue: tint(hue.map(|v| v * (0.88 + 0.24 * q(7)))), rnd: [q(0), q(1), q(5), q(7)], seen: None, push: [0.0; 3] }
            })
            .collect();
        if sp.life == Life::Land {
            members.retain(|m| !wet(home.add(east.scale(m.p[0] / R_EARTH)).add(north.scale(m.p[1] / R_EARTH)).normalize()));
        }
        if matches!(sp.life, Life::Drift(_)) {
            // The sea may be deep enough in their middle and end a few steps away: those by the shore move in, or are not there
            let deep = |p: [f64; 2], size: f64| {
                [[0.0, 0.0], [2.2, 0.0], [-2.2, 0.0], [0.0, 2.2], [0.0, -2.2]].iter().all(|o| {
                    let d = home.add(east.scale((p[0] + o[0]) / R_EARTH)).add(north.scale((p[1] + o[1]) / R_EARTH)).normalize();
                    -height(d) > afloat(size)
                })
            };
            members.retain_mut(|m| {
                (0..5).any(|_| {
                    let ok = deep(m.p, m.size);
                    if !ok {
                        m.p = m.p.map(|v| v * 0.6);
                    }
                    ok
                })
            });
        }
        if members.is_empty() {
            return None;
        }
        Some(Band { sp, home, east, north, h: s.h, range, rnd: [r(7), r(8), r(9), r(10)], members })
    }

    fn dir(&self, x: f64, z: f64) -> DVec3 {
        self.home.add(self.east.scale(x / R_EARTH)).add(self.north.scale(z / R_EARTH)).normalize()
    }

    fn may_stand(&self, h: f64) -> bool {
        match self.sp.life {
            Life::Shore => h > -0.9 * self.members[0].size.min(1.2) && h < self.h + 6.0,
            Life::Floor => h < -1.0,
            _ => h > 0.7,
        }
    }

    /// Walkers: choose, turn, step, keep the feet on the ground.
    fn walk(&mut self, dt: f64, frame: u32, me: [f64; 3], fear: Option<([f64; 3], f64)>, land: &dyn Land, hip: Option<f64>, dice: &mut impl FnMut() -> f64) {
        let sp = self.sp;
        // Within `reach` metres of a road or railway?
        let (home, east, north) = (self.home, self.east, self.north);
        let by_way = |p: [f64; 2], reach: f64| {
            let d = home.add(east.scale(p[0] / R_EARTH)).add(north.scale(p[1] / R_EARTH)).normalize();
            sp.life == Life::Land && land.shaped(d, 10.0).1 < reach
        };
        for i in 0..self.members.len() {
            let m = &self.members[i];
            let (dx, dz) = (m.p[0] - me[0], m.p[1] - me[1]);
            let away = dx.span(dz);
            // They go out of the way at a walk first and only run from what comes very near, each when it has had enough
            let (threat, bold) = fear.map_or((f64::INFINITY, 1.0), |(f, daunt)| ((m.p[0] - f[0]).span(m.p[1] - f[1]) / if f[2] < m.h + 30.0 { 1.0 } else { 0.0 }, daunt));
            let shy = sp.shy * bold * (0.75 + 0.5 * m.rnd[3]);
            let (uneasy, scared) = (threat < shy, threat < shy * 0.45);
            let (mut goal, mut rest, mut speed) = (m.goal, m.rest - dt, m.speed);
            let haste = if scared { sp.pace[1] * (0.7 + 0.4 * m.rnd[2]) } else { (sp.pace[0] * 1.5).min(sp.pace[1]) };
            if uneasy && speed < haste * 0.95 {
                let f = fear.unwrap().0;
                let a = (m.p[1] - f[1]).atan2(m.p[0] - f[0]) + (m.rnd[0] - 0.5) * 1.1;
                let far = if scared { 25.0 + 30.0 * m.rnd[1] } else { 9.0 + 9.0 * m.rnd[1] };
                let g = [m.p[0] + a.cos() * far, m.p[1] + a.sin() * far];
                let home = g[0].span(g[1]);
                let lim = self.range * 2.2 + 30.0;
                goal = if home > lim { [g[0] * lim / home, g[1] * lim / home] } else { g };
                speed = haste;
                rest = 6.0;
            } else if rest <= 0.0 || speed == 0.0 && (frame + i as u32) % 32 == 0 && by_way(m.p, 3.0) {
                // Nobody feeds on a road or between rails
                if dice() < 0.5 && !by_way(m.p, 3.0) {
                    // Stand and feed
                    goal = m.p;
                    speed = 0.0;
                    rest = 4.0 + 10.0 * dice();
                } else {
                    let (a, d) = (dice() * std::f64::consts::TAU, self.range * dice().sqrt());
                    let g = [a.cos() * d, a.sin() * d];
                    let q = self.dir(g[0], g[1]);
                    if self.may_stand(height(q)) && !land.built(q) && !(sp.life == Life::Land && wet(q)) && !by_way(g, 5.0) {
                        goal = g;
                        speed = sp.pace[0] * (0.8 + 0.4 * dice());
                        rest = 40.0;
                    } else {
                        rest = 0.3;
                    }
                }
            }
            let (gx, gz) = (goal[0] - m.p[0], goal[1] - m.p[1]);
            let left = gx.span(gz);
            if left < 0.4 + speed * 0.1 && speed > 0.0 {
                speed = 0.0;
                rest = 2.0 + 9.0 * dice();
            }
            let (mut p, mut yaw, mut phase, mut h, mut pitch) = (m.p, m.yaw, m.phase, m.h, m.pitch);
            let size = m.size;
            // Legs need a moment to bring a body up to speed, and to halt it
            let gain = (sp.pace[1] * if speed > m.going { 0.45 } else { 0.7 }).max(0.8) * dt;
            let going = m.going + (speed - m.going).clamp(-gain, gain);
            if going > 0.0 {
                let mut turn = gz.atan2(gx) - yaw;
                turn -= (turn / std::f64::consts::TAU).round() * std::f64::consts::TAU;
                yaw += turn.clamp(-2.6 * dt, 2.6 * dt) * (1.0 - 0.55 * (going / sp.pace[1].max(0.1)).min(1.0));
                let v = going * (1.0 - 0.75 * (turn.abs() / 2.0).min(1.0)) * dt;
                let q = [p[0] + yaw.cos() * v, p[1] + yaw.sin() * v];
                // Neighbours keep apart
                let near = self.members.iter().enumerate().any(|(j, o)| j != i && (o.p[0] - q[0]).span(o.p[1] - q[1]) < size * 0.9 && (o.p[0] - q[0]).span(o.p[1] - q[1]) < (o.p[0] - p[0]).span(o.p[1] - p[1]));
                if !near || scared {
                    p = q;
                    phase += match hip {
                        Some(h) => v / stride(going, h * size) * std::f64::consts::TAU,
                        None => v / (0.36 * size * long_leg(sp.beast)),
                    };
                } else {
                    yaw += 1.5 * dt;
                }
            }
            if h.is_nan() || (going > 0.0 && (away < 160.0 || (frame + i as u32) % 5 == 0)) {
                let d = self.dir(p[0], p[1]);
                // They keep out of a river as they keep out of the sea
                let raw = if crate::rivers::running(d) { height(d).min(-2.0) } else { height(d) };
                let y = if raw > 0.0 { land.shaped(d, raw).0 } else { raw };
                if !h.is_nan() && (!self.may_stand(y) && self.may_stand(h) || !scared && by_way(p, 1.0) && !by_way(self.members[i].p, 1.0)) {
                    // Water, or the other way round: turn back
                    p = self.members[i].p;
                    goal = [p[0] - yaw.cos() * 8.0, p[1] - yaw.sin() * 8.0];
                    speed = speed.max(sp.pace[0]);
                    rest = 5.0;
                } else {
                    if !h.is_nan() {
                        let run = (p[0] - self.members[i].p[0]).span(p[1] - self.members[i].p[1]);
                        if run > 1e-4 && away < 160.0 {
                            pitch += (((y - h) / run).atan().clamp(-0.7, 0.7) - pitch) * (dt * 5.0).min(1.0);
                        }
                    }
                    h = y;
                }
            }
            let mut dry = self.members[i].dry;
            if sp.life == Life::Land && going > 0.0 && (frame + i as u32) % 6 == 0 {
                // Back to the shore from a lake
                if wet(self.dir(p[0], p[1])) {
                    (goal, rest, speed) = (dry, 5.0, speed.max(sp.pace[0]));
                } else {
                    dry = p;
                }
            }
            let m = &mut self.members[i];
            m.dry = dry;
            (m.p, m.yaw, m.phase, m.h, m.pitch, m.goal, m.rest, m.speed, m.going) = (p, yaw, phase, h, pitch, goal, rest, speed, going);
        }
    }

    /// Middle of a shoal, pod or circle of birds at time `t`: east, north, height.
    fn track(&self, t: f64, floor: impl Fn(f64, f64) -> f64) -> [f64; 3] {
        let pace = self.sp.pace[0];
        let w = pace / self.range;
        let (a, b) = (t * w * (0.8 + 0.4 * self.rnd[0]) + self.rnd[1] * 6.28, self.rnd[2] * 6.28);
        let (x, z) = (self.range * a.cos() * (1.0 + 0.25 * (a * 2.0 + b).sin()), self.range * a.sin() * (0.75 + 0.25 * (a + b).cos()));
        let size = self.sp.size[1];
        let y = match self.sp.life {
            Life::Soar(up) => self.h.max(0.0) + up * (0.8 + 0.5 * self.rnd[3]) + 8.0 * (t * 0.11 + b).sin(),
            Life::Shoal(share, wide) => {
                let f = floor(x, z);
                // Near the floor in the deep, unless told how far down the shoal swims
                let y = if share == 0.0 { f + 2.5 + wide * 0.5 } else if share < 0.05 { f * 0.0 - 8.0 - 900.0 * share } else { f * (1.0 - share) };
                // Off the floor, but where it is too shallow rather below the surface
                (y + size * 0.6 * (t * 0.23 + b).sin()).max(f + size * 0.4 + 0.3).min(-size * 0.5 - 0.4)
            }
            Life::Breathe => {
                // Up for a few breaths, then down again
                let s = (t * 0.045 + b).sin();
                let f = floor(x, z);
                let deep = (f + size * 0.5).max(-26.0).min(-size * 0.35);
                -size * 0.075 + (deep + size * 0.075) * (1.0 - s).powi(2).min(1.0)
            }
            _ => -1.6,
        };
        [x, z, y]
    }

    /// Everything that swims or flies is where its time says, relative to home: `(position, ahead)`.
    fn float(&self, i: usize, t: f64) -> ([f64; 3], [f64; 3]) {
        let m = &self.members[i];
        let [r0, r1, r2, r3] = m.rnd;
        let tau = std::f64::consts::TAU;
        let floor = |x: f64, z: f64| height(self.dir(x, z));
        let at = |t: f64| -> [f64; 3] {
            match self.sp.life {
                Life::Soar(_) => {
                    let c = self.track(t + r0 * 60.0, floor);
                    [c[0], c[1], c[2] + (r1 - 0.5) * 24.0]
                }
                Life::Flit(up) => {
                    let (a, b) = (t * (0.35 + 0.25 * r0) + r1 * tau, t * (0.23 + 0.2 * r2) + r3 * tau);
                    let w = self.range * (0.3 + 0.7 * r2);
                    [m.p[0] * 0.5 + w * (a.cos() + 0.4 * (a * 3.1).sin()) * 0.6, m.p[1] * 0.5 + w * (b.sin() + 0.4 * (b * 2.7).cos()) * 0.6, up * (0.7 + 0.8 * r3) + 0.35 * (t * 2.3 + r0 * tau).sin() + 0.2 * (t * 5.1 + r1 * tau).sin()]
                }
                Life::Drift(_) => {
                    let a = t * 0.05 + r0 * tau;
                    [m.p[0] + 2.0 * a.cos(), m.p[1] + 2.0 * (a * 1.3).sin(), 0.35 * (t * 0.6 + r1 * tau).sin() + (r2 - 0.5) * 2.0]
                }
                _ => {
                    let lag = match self.sp.life { Life::Breathe => r0 * 9.0, Life::Leap => r0 * 2.2, _ => 0.0 };
                    let c = self.track(t - lag, |_, _| 0.0);
                    [c[0], c[1], c[2]]
                }
            }
        };
        match self.sp.life {
            Life::Shoal(_, wide) => {
                // Ahead of the middle of the shoal
                let c = self.track(t, floor);
                let e = self.track(t + 0.5, |_, _| c[2]);
                let l = (e[0] - c[0]).span(e[1] - c[1]).max(1e-6);
                let f = [(e[0] - c[0]) / l, (e[1] - c[1]) / l];
                let n = self.members.len() as f64;
                let w = wide * (0.35 + 0.65 * (n / self.sp.herd[1] as f64).sqrt());
                // A ball stretched along its way, its members changing places slowly
                let (a, b) = (r0 * tau + 0.23 * t * (r1 - 0.5), r1 * tau + 0.17 * t * (r2 - 0.5));
                let rad = r3.cbrt();
                let o = [rad * a.cos() * b.cos() * 1.5, rad * a.sin() * b.cos() * 0.8, rad * b.sin() * 0.55];
                let low = floor(c[0], c[1]);
                let y = (c[2] + o[2] * w).clamp(low + m.size * 0.45 + 0.12, (-m.size * 0.45 - 0.15).max(low + m.size * 0.45 + 0.13));
                ([c[0] + (f[0] * o[0] - f[1] * o[1]) * w, c[1] + (f[1] * o[0] + f[0] * o[1]) * w, y], [f[0] - 0.25 * f[1] * (t * 0.7 + r0 * 9.0).sin(), f[1] + 0.25 * f[0] * (t * 0.7 + r0 * 9.0).sin(), 0.10 * (t * 0.5 + r2 * 9.0).sin()])
            }
            Life::Breathe | Life::Leap => {
                let side = (r1 - 0.5) * if self.sp.life == Life::Leap { 13.0 } else { m.size * 2.6 };
                let pos = |t: f64| {
                    let t = t - r0 * if self.sp.life == Life::Leap { 1.6 } else { 7.0 };
                    let mut c = self.track(t, floor);
                    let k = (c[0].span(c[1])).max(1e-6);
                    c[0] += c[0] / k * side;
                    c[1] += c[1] / k * side;
                    if self.sp.life == Life::Leap {
                        // An arc through the air every few seconds, a dive between
                        let s = (t * 1.35 + r2 * tau).sin();
                        let play = 0.5 + 0.5 * (t * 0.16 + r3 * tau).sin();
                        c[2] = -m.size * 0.45 + s * m.size * (0.25 + 0.75 * play);
                    }
                    c
                };
                let (p, q) = (pos(t), pos(t + 0.12));
                (p, [q[0] - p[0], q[1] - p[1], q[2] - p[2]])
            }
            _ => {
                let (p, q) = (at(t), at(t + 0.1));
                (p, [q[0] - p[0], q[1] - p[1], q[2] - p[2]])
            }
        }
    }
}

/// Leg length over size for the gait.
fn long_leg(b: Beast) -> f64 {
    match b {
        Beast::Giraffe | Beast::Elephant => 2.6,
        Beast::Moose | Beast::Camel | Beast::Ostrich => 1.7,
        Beast::Rabbit | Beast::Penguin | Beast::Tortoise | Beast::Fox | Beast::Monkey => 0.45,
        Beast::Crab | Beast::Frog | Beast::Octopus | Beast::Lobster => 0.6,
        Beast::Seal | Beast::Crocodile | Beast::Lizard | Beast::Capybara => 0.7,
        _ => 1.1,
    }
}

impl Fauna {
    /// Let everything near `eye` live for `dt` seconds. At most one cell is settled per call.
    pub fn step(&mut self, eye: DVec3, origin: DVec3, agl: f64, dt: f64, frame: u32, scale: f64, land: &dyn Land) {
        self.time += dt;
        if self.lists.is_empty() {
            self.lists = Beast::ALL.iter().map(|_| Vec::new()).collect();
            self.hips = Beast::ALL.iter().map(|k| if made(*k) { Some(facts(*k).hip as f64) } else { critter::traits(*k).hip.map(|h| h as f64) }).collect();
        }
        self.lists.iter_mut().for_each(Vec::clear);
        self.count = 0;
        let up = eye.normalize();
        let alt = eye.len() - R_EARTH;
        if agl > 1_500.0 {
            self.cells.clear();
            return;
        }
        let mut want = cells_around(up, SMALL, if agl < 150.0 { SMALL_REACH } else { 0.0 });
        want.extend(cells_around(up, LARGE, BIG_REACH * scale));
        self.cells.retain(|k, _| want.contains(k));
        if let Some(k) = want.iter().find(|k| !self.cells.contains_key(k)).filter(|k| crate::settlement::known_around(k.middle())) {
            let slots = if k.level == LARGE { 8 } else if terrain_height_of(k) < -1.0 { 4 } else { 3 };
            self.cells.insert(*k, (0..slots).filter_map(|s| Band::new(*k, s, land)).collect());
        }
        let mut rng = self.rng.wrapping_add(frame.wrapping_mul(2_654_435_761)) | 1;
        let mut dice = || {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            rng as f64 / u32::MAX as f64
        };
        let t = self.time;
        for b in self.cells.values_mut().flatten() {
            let far = sight(b.sp, b.sp.size[1]) * scale;
            let mid = b.home.scale(R_EARTH + b.h.max(alt.min(0.0)));
            let gap = mid.dist(eye) - b.range - 20.0;
            if gap > far {
                continue;
            }
            let rel = eye.sub(b.home.scale(R_EARTH));
            let me = [rel.dot(b.east), rel.dot(b.north), alt];
            let fear = self.threat.map(|(p, daunt)| {
                let v = p.sub(b.home.scale(R_EARTH));
                ([v.dot(b.east), v.dot(b.north), p.len() - R_EARTH], daunt)
            });
            let walks = matches!(b.sp.life, Life::Land | Life::Shore | Life::Floor);
            let hip = self.hips.get(b.sp.beast as usize).copied().flatten().filter(|_| self.bodies);
            if walks {
                b.walk(dt, frame, me, fear, land, hip, &mut dice);
            }
            for i in 0..b.members.len() {
                let m = &b.members[i];
                let see = sight(b.sp, m.size) * scale;
                let (x, z, y, ahead, act, tilt);
                if walks {
                    (x, z, y) = (m.p[0], m.p[1], m.h);
                    // Crabs go sideways
                    let yaw = m.yaw + if b.sp.beast == Beast::Crab { 1.57 } else { 0.0 };
                    ahead = [yaw.cos(), yaw.sin(), if b.sp.beast == Beast::Crab { 0.0 } else { m.pitch.tan() }];
                    act = if hip.is_some() { (m.going * 16.0).min(255.0) } else { (m.going / b.sp.pace[0].max(0.1)).min(3.0) * 5.0 };
                    tilt = 0.0;
                } else {
                    if (b.home.scale(R_EARTH + b.h).dist(eye) - b.range * 1.6 - 60.0) > see && !matches!(b.sp.life, Life::Shoal(..) | Life::Breathe | Life::Drift(_)) {
                        continue;
                    }
                    let (p, f) = b.float(i, t);
                    let mut p = p;
                    match b.sp.life {
                        Life::Flit(_) => {
                            let g = height(b.dir(p[0], p[1]));
                            p[2] += g.max(0.0);
                        }
                        Life::Drift(share) => {
                            let g = height(b.dir(p[0], p[1]));
                            let base = if share == 0.0 { g + 3.0 + 9.0 * m.rnd[3] } else { g * (1.0 - share) };
                            p[2] = (p[2] + base).clamp(g + 0.1, (-m.size - 0.6).max(g + 0.11));
                        }
                        _ => {}
                    }
                    // Shoals part before a diver
                    let mut push = m.push;
                    if b.sp.shy > 0.0 {
                        let from = fear.map_or([1e6; 3], |f| f.0);
                        let d = [p[0] - from[0], p[1] - from[1], p[2] - from[2]];
                        let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(0.05);
                        let k = ((b.sp.shy - l) / l).max(0.0);
                        let ease = (dt * 4.0).min(1.0);
                        push = [0, 1, 2].map(|c| push[c] + (d[c] * k * if c == 2 { 0.4 } else { 1.0 } - push[c]) * ease);
                        p = [p[0] + push[0], p[1] + push[1], (p[2] + push[2]).clamp(b.h.min(p[2]), p[2].max(-m.size * 0.5))];
                    }
                    // Their round may lead over a beach: nobody swims there
                    if b.h < 0.0 && b.h > -40.0 && matches!(b.sp.life, Life::Shoal(..) | Life::Drift(_) | Life::Leap) {
                        let g = height(b.dir(p[0], p[1]));
                        if g > -(m.size * 0.7 + 0.3) {
                            continue;
                        }
                        // A shoal is as deep as its middle needs, which may lie in other water
                        if matches!(b.sp.life, Life::Shoal(..)) {
                            p[2] = p[2].clamp(g + m.size * 0.25, -m.size * 0.45 - 0.1);
                        }
                    }
                    (x, z, y) = (p[0], p[1], p[2]);
                    ahead = if matches!(b.sp.life, Life::Drift(_)) { [m.yaw.cos(), m.yaw.sin(), 0.0] } else { f };
                    // For the new bodies: at home in water or air
                    act = if self.bodies { 256.0 } else { 5.0 };
                    tilt = if matches!(b.sp.life, Life::Soar(_)) { 0.45 } else { 0.0 };
                    let beat = match b.sp.beast {
                        Beast::Butterfly if self.bodies => 34.0,
                        Beast::Bat if self.bodies => 42.0,
                        Beast::Parrot if self.bodies => 26.0,
                        Beast::Eagle if self.bodies => 13.0,
                        Beast::Butterfly => 15.0,
                        Beast::Dragonfly => 60.0,
                        Beast::Bat | Beast::Parrot => 11.0,
                        Beast::Eagle => 0.9,
                        Beast::Humpback | Beast::SpermWhale => 1.1,
                        Beast::Orca | Beast::Manta | Beast::Turtle => 1.8,
                        Beast::Jellyfish | Beast::GlowJelly => 1.9,
                        _ => 2.4 + 1.6 * b.sp.pace[0] / m.size.max(0.12).sqrt(),
                    };
                    let (m, sp) = (&mut b.members[i], b.sp);
                    m.push = push;
                    m.phase += dt * beat * (0.85 + 0.3 * m.rnd[1]) * if sp.shy > 0.0 && push.iter().any(|v| v.abs() > 0.3) { 1.8 } else { 1.0 };
                }
                let d = b.dir(x, z);
                let pos = d.scale(R_EARTH + y);
                if pos.dist(eye) > see {
                    continue;
                }
                b.members[i].seen = Some(pos);
                let m = &b.members[i];
                let l = ahead[0].span(ahead[1]).max(1e-6);
                let (fx, fz) = (ahead[0] / l, ahead[1] / l);
                let flat = b.east.scale(fx).add(b.north.scale(fz));
                let steep = (ahead[2] / l).clamp(-3.0, 3.0);
                let fwd = flat.add(d.scale(steep));
                let fwd = fwd.sub(d.scale(flat.dot(d))).normalize();
                // Birds lean into their circle
                let side = fwd.cross(d).normalize();
                let u = side.cross(fwd).normalize().sub(side.scale(tilt)).normalize();
                let rel = pos.sub(origin);
                self.lists[b.sp.beast as usize].extend_from_slice(&[
                    rel.x as f32, rel.y as f32, rel.z as f32, m.size as f32, fwd.x as f32, fwd.y as f32, fwd.z as f32, m.hue + 32768.0 * (act as f32).round(),
                    u.x as f32, u.y as f32, u.z as f32, (m.phase % 62.831853) as f32,
                ]);
                self.count += 1;
            }
        }
        self.rng = rng;
        debug_assert!(self.lists.iter().all(|l| l.len() % WILD_STRIDE == 0));
    }

    /// The kinds of animal that live around, for the tests and the notes on a place.
    /// Kinds of animals within earshot, and where the nearest band of each is; the closest eight.
    pub fn heard(&self, p: DVec3) -> Vec<(Beast, DVec3)> {
        self.nearest(p, 8).into_iter().map(|(k, at, _)| (k, at)).collect()
    }

    /// The nearest of each kind, where it is and its size.
    pub fn nearest(&self, p: DVec3, most: usize) -> Vec<(Beast, DVec3, f64)> {
        let mut near: Vec<(Beast, DVec3, f64)> = Vec::new();
        for (b, m) in self.cells.values().flatten().flat_map(|b| b.members.iter().map(move |m| (b, m))) {
            let h = if m.h.is_nan() { b.h } else { m.h };
            let at = m.seen.unwrap_or_else(|| b.dir(m.p[0], m.p[1]).scale(R_EARTH + h));
            match near.iter_mut().find(|n| n.0 == b.sp.beast) {
                Some(n) if n.1.dist(p) <= at.dist(p) => {}
                Some(n) => (n.1, n.2) = (at, m.size),
                None => near.push((b.sp.beast, at, m.size)),
            }
        }
        near.sort_by(|a, b| a.1.dist(p).total_cmp(&b.1.dist(p)));
        near.truncate(most);
        near
    }

    pub fn residents(&self) -> Vec<Beast> {
        let mut k: Vec<Beast> = self.cells.values().flatten().map(|b| b.sp.beast).collect();
        k.sort_by_key(|b| *b as u8);
        k.dedup();
        k
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wild::Open;

    #[test]
    fn every_animal_has_a_home() {
        let mut seen = vec![false; Beast::ALL.len()];
        for b in 0..=Biome::PackIce as u8 {
            let b: Biome = unsafe { std::mem::transmute(b) };
            for s in large(b).iter().chain(small(b)) {
                seen[s.beast as usize] = true;
                assert!(s.herd[0] <= s.herd[1] && s.size[0] <= s.size[1] && s.pace[0] > 0.0);
            }
        }
        let homeless: Vec<_> = Beast::ALL.iter().filter(|b| !seen[**b as usize]).collect();
        assert!(homeless.is_empty(), "{homeless:?}");
    }

    /// Every climate, height and part of the world gets animals that belong there.
    #[test]
    fn animals_live_where_they_belong() {
        let (mut bands, mut empty) = (HashMap::<(Realm, Biome), std::collections::HashSet<Beast>>::default(), 0);
        for k in 0..9000 {
            let (y, a) = (1.0 - 2.0 * (k as f64 * 0.7548776662466927).fract(), (k as f64 * 0.5698402909980532).fract() * std::f64::consts::TAU);
            let c = (1.0 - y * y).sqrt();
            let d = DVec3::new(c * a.cos(), y, c * a.sin());
            if terrain_height(d.x, d.y, d.z, 3000.0) < 20.0 {
                continue;
            }
            let s = site_at(d);
            let mut b = s.biome();
            if b == Biome::IceCap && (y.abs() < 0.80 || s.h > 160.0) {
                b = Biome::Alpine;
            }
            let here: Vec<_> = large(b).iter().chain(small(b)).filter(|sp| at_home(sp, b, &s)).map(|sp| sp.beast).collect();
            if s.over_snow() < -300.0 && !matches!(b, Biome::Volcanic | Biome::SaltPan) {
                empty += here.is_empty() as i32;
            }
            assert!(!(y > 0.0 && here.contains(&Beast::Penguin)) && !(y < 0.0 && here.contains(&Beast::PolarBear)));
            assert!(s.over_snow() < 900.0 || s.h < 700.0 || here.is_empty(), "{here:?} at {} m", s.h);
            bands.entry((realm(d), b)).or_default().extend(here);
        }
        assert_eq!(empty, 0);
        let mut list: Vec<_> = bands.iter().map(|(k, v)| format!("{k:?} {v:?}")).collect();
        list.sort();
        println!("{}", list.join("\n"));
        let of = |r| bands.get(&(r, Biome::Savanna)).cloned().unwrap_or_default();
        assert!(of(Realm::Old).contains(&Beast::Zebra) && !of(Realm::New).contains(&Beast::Zebra));
    }

    #[test]
    fn swimmers_keep_off_the_beach() {
        let (mut places, mut jellies, mut fish) = (0, 0, 0);
        let mut k = 0u32;
        while places < 260 {
            k += 1;
            let (la, lo) = ((-70.0 + (k as f64 * 0.7548776).fract() * 140.0).to_radians(), (k as f64 * 0.5698403).fract() * std::f64::consts::TAU);
            let d = DVec3::new(la.cos() * lo.sin(), la.sin(), la.cos() * lo.cos());
            if !(-9.0..2.0).contains(&height(d)) {
                continue;
            }
            places += 1;
            let eye = d.scale(R_EARTH + 1.6);
            let mut f = Fauna::default();
            for frame in 0..60 {
                f.step(eye, eye, 2.0, 0.5, frame, 1.0, &Open);
                if frame < 40 {
                    continue;
                }
                for (kind, list) in Beast::ALL.iter().zip(&f.lists) {
                    let jelly = matches!(kind, Beast::Jellyfish | Beast::GlowJelly);
                    if !jelly && *kind != Beast::Sardine && *kind != Beast::Squid {
                        continue;
                    }
                    for i in list.chunks_exact(WILD_STRIDE) {
                        let p = eye.add(DVec3::new(i[0] as f64, i[1] as f64, i[2] as f64));
                        let (y, g) = (p.len() - R_EARTH, height(p.normalize()));
                        // The bell reaches as high as the animal is long
                        let top = y + i[3] as f64 * if jelly { 1.0 } else { 0.0 };
                        assert!(top < -0.05 && y > g - 0.2, "{kind:?} reaches {top} m over {g}");
                        if jelly { jellies += 1 } else { fish += 1 }
                    }
                }
            }
        }
        println!("{jellies} jellyfish and {fish} fish seen off {places} shores");
        assert!(jellies > 100);
    }

    #[test]
    fn animals_stay_in_their_element() {
        let mut met = std::collections::HashSet::new();
        for k in 0..90 {
            let (la, lo) = ((-65.0 + k as f64 * 1.5f64).to_radians(), (k as f64 * 47.3f64).to_radians());
            let d = DVec3::new(la.cos() * lo.sin(), la.sin(), la.cos() * lo.cos());
            let h = height(d);
            // Fish near the surface as well as on the floor
            let eye = d.scale(R_EARTH + if h < -30.0 && k % 2 == 0 { -8.0 } else { h + 2.0 });
            let mut f = Fauna::default();
            for frame in 0..110 {
                f.step(eye, eye, 2.0, 0.05, frame, 1.0, &Open);
            }
            met.extend(f.residents());
            for (kind, list) in Beast::ALL.iter().zip(&f.lists) {
                for i in list.chunks_exact(WILD_STRIDE) {
                    assert!(i.iter().all(|v| v.is_finite()), "{kind:?}");
                    let p = eye.add(DVec3::new(i[0] as f64, i[1] as f64, i[2] as f64));
                    let (y, g) = (p.len() - R_EARTH, height(p.normalize()));
                    let fwd = DVec3::new(i[4] as f64, i[5] as f64, i[6] as f64);
                    let up = DVec3::new(i[8] as f64, i[9] as f64, i[10] as f64);
                    assert!((fwd.len() - 1.0).abs() < 1e-3 && fwd.dot(up).abs() < 0.2, "{kind:?} {}", fwd.dot(up));
                    assert!(y > g - 1.5 - i[3] as f64, "{kind:?} {} m under the ground", g - y);
                    if (Beast::Sardine as u8..=Beast::Swordfish as u8).contains(&(*kind as u8)) {
                        assert!(y < 4.0 && g < 0.5, "{kind:?} out of the water: {y} over {g}");
                        if matches!(kind, Beast::Jellyfish | Beast::GlowJelly) {
                            assert!(y < -(i[3] as f64) - 0.5 && y > g, "{kind:?} shows above the water: {y} over {g}");
                        }
                    }
                }
            }
        }
        assert!(met.len() > 22, "met only {met:?}");
    }

    #[test]
    fn herds_keep_out_of_lakes() {
        struct Bare;
        impl Land for Bare {
            fn built(&self, _: DVec3) -> bool { false }
            fn shaped(&self, _: DVec3, raw: f64) -> (f64, f64) { (raw, 0.0) }
        }
        let (lat, lon) = (44.616f64.to_radians(), 103.2397f64.to_radians());
        let d = DVec3::new(lat.cos() * lon.cos(), lat.sin(), lat.cos() * lon.sin());
        let eye = d.scale(R_EARTH + height(d) + 20.0);
        let mut f = Fauna::default();
        let (mut seen, mut bathing) = (0, 0);
        for k in 0..3600 {
            f.step(eye, eye, 20.0, 1.0 / 30.0, k, 1.0, &Bare);
            if k % 60 == 59 {
                for kind in [Beast::Deer, Beast::Horse] {
                    for i in f.lists[kind as usize].chunks_exact(WILD_STRIDE) {
                        seen += 1;
                        bathing += wet(eye.add(DVec3::new(i[0] as f64, i[1] as f64, i[2] as f64)).normalize()) as u32;
                    }
                }
            }
        }
        println!("{bathing} of {seen}");
        // A step or two into the shallows may be
        assert!(seen > 50 && bathing * 50 < seen, "{bathing} of {seen} in the water");
    }
}
