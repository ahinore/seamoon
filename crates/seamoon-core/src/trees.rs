//! Trees of other climates than the oak and the spruce of `scatter`: unit meshes of height 1, as wide as their crowns.

use crate::biome::{warmth, wood_of, Biome};
use crate::math::DVec3;
use crate::scatter::{build_broadleaf_unit_mesh, build_conifer_unit_mesh, push_branch_seg, push_foliage_card};

/// Shape of a tree; an instance holds `shape + tint / 10`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Shape { Broadleaf, Conifer, Palm, Acacia, Mangrove, Giant, Baobab, Bamboo, Birch, Cypress, Willow, Pine, TreeFern, Banyan, Acai }

pub const SHAPES: usize = 15;
/// All of them, by their numbers.
pub const ALL: [Shape; SHAPES] = {
    use Shape::*;
    [Broadleaf, Conifer, Palm, Acacia, Mangrove, Giant, Baobab, Bamboo, Birch, Cypress, Willow, Pine, TreeFern, Banyan, Acai]
};
/// Whose leaves and bark each has: only the first eight have pictures of their own. The shaders know this table too.
pub const LOOK: [u8; SHAPES] = [0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 0, 1, 2, 5, 2];

impl Shape {
    pub fn look(self) -> Shape { ALL[LOOK[self as usize] as usize] }
}

/// Colour of the leaves, as in `tree_fs`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Tint { Green, Blossom, Scarlet, Gold, Olive, Jungle, Dry, Fresh }

pub fn kind(shape: Shape, tint: Tint) -> f32 {
    shape as u8 as f32 + tint as u8 as f32 * 0.1
}

pub fn shape_index(kind: f32) -> usize {
    ((kind + 0.02) as usize).min(SHAPES - 1)
}

type Mesh = (Vec<f32>, Vec<u16>);

pub fn mesh(i: usize) -> Mesh {
    match LOOK[i] {
        0 => build_broadleaf_unit_mesh(),
        1 => build_conifer_unit_mesh(),
        2 => palm(),
        3 => acacia(),
        4 => mangrove(),
        5 => giant(),
        6 => baobab(),
        _ => bamboo(),
    }
}

/// Crossed cards of leaves around a point; `flat` presses the cluster into a plate.
fn cluster(v: &mut Vec<f32>, idx: &mut Vec<u16>, c: [f32; 3], hw: f32, hh: f32, turn: f32, ao: f32) {
    let l = (c[0] * c[0] + c[2] * c[2] + 0.12).sqrt();
    let n = [c[0] / l * 0.7, 0.75, c[2] / l * 0.7];
    for a in [turn, turn + 1.35] {
        let (s, k) = a.sin_cos();
        push_foliage_card(v, idx, c, [k, 0.10, s], [-s * 0.16, 0.98, k * 0.16], n, hw, hh, (ao - 0.14).max(0.45), ao);
    }
}

fn plate(v: &mut Vec<f32>, idx: &mut Vec<u16>, c: [f32; 3], r: f32, turn: f32, ao: f32) {
    let (s, k) = turn.sin_cos();
    push_foliage_card(v, idx, c, [k, 0.04, s], [-s, 0.05, k], [0.0, 1.0, 0.0], r, r, ao - 0.1, ao);
    push_foliage_card(v, idx, [c[0], c[1] - 0.012, c[2]], [k, 0.10, s], [-s * 0.3, 0.92, k * 0.3], [s * 0.3, 0.9, -k * 0.3], r * 0.95, r * 0.20, ao - 0.2, ao);
}

fn palm() -> Mesh {
    let (mut v, mut i) = Mesh::default();
    let bend = [[0.0f32, -0.05, 0.0], [0.04, 0.28, 0.0], [0.10, 0.58, 0.02], [0.18, 0.84, 0.03]];
    for k in 0..3 {
        push_branch_seg(&mut v, &mut i, bend[k], bend[k + 1], 0.050 - 0.008 * k as f32, 0.042 - 0.008 * k as f32, 6);
    }
    let top = bend[3];
    for ring in 0..2 {
        for k in 0..7 {
            let a = (k as f32 + ring as f32 * 0.5) * std::f32::consts::TAU / 7.0;
            let (s, c) = a.sin_cos();
            // Each frond in two pieces that arch over
            let lift = if ring == 0 { 0.10 } else { -0.02 };
            let (r0, r1) = (0.02f32, 0.27f32);
            let y1 = top[1] + lift + 0.03;
            for (ra, ya, rb, yb) in [(r0, top[1], r1, y1), (r1, y1, 0.52, y1 - 0.17 - 0.05 * ring as f32)] {
                let mid = [top[0] + c * (ra + rb) * 0.5, (ya + yb) * 0.5, top[2] + s * (ra + rb) * 0.5];
                let along = [(rb - ra) * 0.5, (yb - ya) * 0.5];
                let base = (v.len() / 9) as u16;
                for (u, w) in [(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                    // Half the card per piece, so that the leaflets run through
                    let uu = if ra == r0 { 0.25 * (u + 1.0) } else { 0.5 + 0.25 * (u + 1.0) };
                    let p = [mid[0] + c * along[0] * u - s * w * 0.085, mid[1] + along[1] * u, mid[2] + s * along[0] * u + c * w * 0.085];
                    v.extend_from_slice(&[p[0], p[1], p[2], c * 0.25, 0.95, s * 0.25, uu, 0.5 + 0.5 * w, 0.78 + 0.10 * lift * 10.0]);
                }
                i.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
            }
        }
    }
    (v, i)
}

fn acacia() -> Mesh {
    let (mut v, mut i) = Mesh::default();
    push_branch_seg(&mut v, &mut i, [0.0, -0.06, 0.0], [0.02, 0.36, 0.01], 0.040, 0.028, 5);
    let arms = [([0.30f32, 0.80f32, 0.10f32], 0.26f32), ([-0.26, 0.84, 0.16], 0.27), ([-0.06, 0.78, -0.30], 0.25), ([0.10, 0.90, 0.02], 0.30), ([0.12, 0.74, 0.33], 0.20)];
    for (k, (p, r)) in arms.iter().enumerate() {
        push_branch_seg(&mut v, &mut i, [0.02, 0.34, 0.01], [p[0] * 0.9, p[1] - 0.03, p[2] * 0.9], 0.020, 0.007, 4);
        plate(&mut v, &mut i, *p, *r, k as f32 * 1.1, 0.80 + 0.04 * k as f32);
    }
    (v, i)
}

fn mangrove() -> Mesh {
    let (mut v, mut i) = Mesh::default();
    push_branch_seg(&mut v, &mut i, [0.0, 0.26, 0.0], [0.03, 0.62, 0.02], 0.045, 0.028, 5);
    for k in 0..8 {
        // Stilt roots arch out of the trunk into the mud
        let (s, c) = (k as f32 * 0.785 + 0.2).sin_cos();
        let r = 0.24 + 0.08 * (k % 3) as f32;
        let knee = [c * r * 0.62, 0.20, s * r * 0.62];
        push_branch_seg(&mut v, &mut i, [c * 0.02, 0.30 + 0.05 * (k % 2) as f32, s * 0.02], knee, 0.014, 0.011, 4);
        push_branch_seg(&mut v, &mut i, knee, [c * r, -0.10, s * r], 0.011, 0.009, 4);
    }
    for k in 0..9 {
        let a = k as f32 * 2.4;
        let r = 0.34 * ((k as f32 + 0.3) / 9.0).sqrt();
        let c = [a.cos() * r, 0.74 + 0.14 * (1.0 - r / 0.34) + 0.03 * (k % 2) as f32, a.sin() * r];
        if k % 2 == 0 {
            push_branch_seg(&mut v, &mut i, [0.02, 0.55, 0.01], [c[0] * 0.8, c[1] - 0.04, c[2] * 0.8], 0.014, 0.006, 4);
        }
        cluster(&mut v, &mut i, c, 0.22, 0.17, a, 0.72 + 0.03 * k as f32);
    }
    (v, i)
}

/// Kapok towering over the canopy: buttressed foot, bare bole, high crown.
fn giant() -> Mesh {
    let (mut v, mut i) = Mesh::default();
    push_branch_seg(&mut v, &mut i, [0.0, -0.05, 0.0], [0.0, 0.62, 0.0], 0.060, 0.038, 7);
    for k in 0..5 {
        let (s, c) = (k as f32 * 1.2566).sin_cos();
        push_branch_seg(&mut v, &mut i, [c * 0.15, -0.05, s * 0.15], [c * 0.03, 0.20, s * 0.03], 0.018, 0.030, 4);
    }
    for k in 0..11 {
        let a = k as f32 * 2.4;
        let r = 0.36 * ((k as f32 + 0.2) / 11.0).sqrt();
        let c = [a.cos() * r, 0.80 + 0.10 * (1.0 - r / 0.36), a.sin() * r];
        if k % 2 == 1 {
            push_branch_seg(&mut v, &mut i, [0.0, 0.58, 0.0], [c[0] * 0.85, c[1] - 0.03, c[2] * 0.85], 0.022, 0.007, 4);
        }
        cluster(&mut v, &mut i, c, 0.23, 0.105, a, 0.70 + 0.025 * k as f32);
    }
    // Lianas
    for k in 0..4 {
        let (s, c) = (k as f32 * 1.7 + 0.5).sin_cos();
        push_branch_seg(&mut v, &mut i, [c * 0.24, 0.76, s * 0.24], [c * 0.20, 0.30 + 0.07 * k as f32, s * 0.20], 0.004, 0.003, 3);
    }
    (v, i)
}

fn baobab() -> Mesh {
    let (mut v, mut i) = Mesh::default();
    push_branch_seg(&mut v, &mut i, [0.0, -0.05, 0.0], [0.0, 0.30, 0.0], 0.150, 0.165, 9);
    push_branch_seg(&mut v, &mut i, [0.0, 0.30, 0.0], [0.0, 0.62, 0.0], 0.165, 0.095, 9);
    for k in 0..7 {
        let (s, c) = (k as f32 * 0.8976 + 0.3).sin_cos();
        let r = 0.26 + 0.10 * (k % 3) as f32 * 0.5;
        let tip = [c * r, 0.80 + 0.06 * (k % 2) as f32, s * r];
        push_branch_seg(&mut v, &mut i, [c * 0.05, 0.56, s * 0.05], [c * r * 0.6, 0.72, s * r * 0.6], 0.045, 0.024, 5);
        push_branch_seg(&mut v, &mut i, [c * r * 0.6, 0.72, s * r * 0.6], tip, 0.022, 0.007, 4);
        cluster(&mut v, &mut i, [tip[0], tip[1] + 0.04, tip[2]], 0.13, 0.085, k as f32, 0.80);
    }
    cluster(&mut v, &mut i, [0.0, 0.90, 0.0], 0.14, 0.09, 0.4, 0.92);
    (v, i)
}

fn bamboo() -> Mesh {
    let (mut v, mut i) = Mesh::default();
    for k in 0..9 {
        let a = k as f32 * 2.4;
        let r = 0.30 * ((k as f32 + 0.3) / 9.0).sqrt();
        let (x, z) = (a.cos() * r, a.sin() * r);
        let h = 0.80 + 0.16 * ((k * 5 % 7) as f32 / 7.0);
        let (tx, tz) = (x * 1.55, z * 1.55);
        push_branch_seg(&mut v, &mut i, [x, -0.03, z], [x * 1.1, h * 0.6, z * 1.1], 0.020, 0.016, 5);
        push_branch_seg(&mut v, &mut i, [x * 1.1, h * 0.6, z * 1.1], [tx, h, tz], 0.016, 0.004, 4);
        for (t, w) in [(0.62f32, 0.17f32), (0.82, 0.19), (0.98, 0.14)] {
            let c = [x + (tx - x) * t, h * t, z + (tz - z) * t];
            let (s, q) = (a + t * 9.0).sin_cos();
            push_foliage_card(&mut v, &mut i, c, [q, -0.22, s], [-s * 0.3, 0.94, q * 0.3], [q * 0.4, 0.85, s * 0.4], w, 0.075, 0.70 + 0.2 * t, 0.80 + 0.2 * t);
        }
    }
    (v, i)
}

/// Trees of a kind stand together: above zero in the stands of kind `salt`.
fn stand(d: DVec3, metres: f64, salt: i32) -> f64 {
    let k = crate::terrain::R_EARTH / metres;
    crate::noise::grad_fbm3(d.x * k, d.y * k, d.z * k, crate::terrain::SEED + 5600 + salt, 2, metres, 0.0)
}

/// A tree of the wood at `d`: kind, height factor and crown width over height. `r` are three numbers from 0 to 1.
pub fn forest_tree(d: DVec3, h: f64, moist: f64, first: bool, r: [f64; 3]) -> Option<(f32, f64, f64)> {
    let w = warmth(d.y, h);
    let olive = moist < 0.0 && w > 0.5;
    let birch = |p: f64| r[0] < p * crate::math::smoothstep(-0.02, 0.22, stand(d, 260.0, 1));
    let wood = wood_of(d, h, moist);
    Some(match wood {
        Biome::Rainforest => {
            // Fig trees with a wood of roots, thickets of slender palms on wet ground, tree ferns in the shade
            let wet = crate::math::smoothstep(0.0, 0.25, stand(d, 210.0, 2) + 0.5 * (moist - 0.2));
            let deep = crate::basin::hold(d) > 0.5;
            match () {
                // Crowns that touch, of giants that rise over them
                _ if first && deep && r[0] < 0.34 => (kind(Shape::Giant, Tint::Jungle), 1.70, 0.86),
                _ if first && deep && r[0] < 0.60 => (kind(Shape::Banyan, Tint::Jungle), 1.12, 1.35),
                _ if first && deep => (kind(Shape::Broadleaf, Tint::Jungle), 1.25, 1.05),
                _ if first && r[0] < 0.22 => (kind(Shape::Giant, Tint::Jungle), 1.75, 0.70),
                _ if first && r[0] < 0.36 => (kind(Shape::Banyan, Tint::Jungle), 1.10, 1.30),
                _ if !first && r[0] < 0.12 + 0.30 * wet => (kind(Shape::Acai, Tint::Jungle), 1.05, 0.60),
                _ if !first && r[0] > 0.80 => (kind(Shape::TreeFern, Tint::Jungle), 0.42, 0.95),
                _ if r[0] < 0.50 => (kind(Shape::Palm, Tint::Jungle), 0.80, 0.85),
                _ => (kind(Shape::Broadleaf, Tint::Jungle), 1.15, 0.92),
            }
        }
        Biome::Savanna if r[0] < 0.70 => (kind(Shape::Acacia, Tint::Dry), 0.55, 1.35),
        Biome::Savanna => (kind(Shape::Broadleaf, Tint::Olive), 0.55, 1.0),
        Biome::Bamboo if r[0] < 0.9 => (kind(Shape::Bamboo, Tint::Fresh), 0.75, 0.42),
        Biome::Blossom if r[0] < 0.75 => (kind(Shape::Broadleaf, Tint::Blossom), 0.62, 1.05),
        Biome::Autumn if birch(0.75) => (kind(Shape::Birch, Tint::Gold), 0.98, 0.56),
        Biome::Autumn if r[0] < 0.45 => (kind(Shape::Broadleaf, Tint::Scarlet), 0.92, 0.92),
        Biome::Autumn if r[0] < 0.80 => (kind(Shape::Broadleaf, Tint::Gold), 1.0, 0.86),
        Biome::Woods | Biome::Taiga if !olive && birch(0.80) => (kind(Shape::Birch, Tint::Fresh), 0.95, 0.56),
        // Tall pines on dry and stony ground, and along warm coasts
        Biome::Woods | Biome::Taiga if stand(d, 420.0, 3) > 0.10 - 0.25 * (0.1 - moist).max(0.0) && r[0] < 0.75 => (kind(Shape::Pine, if olive { Tint::Olive } else { Tint::Green }), 1.02, 0.66),
        _ if olive && r[0] < 0.22 => (kind(Shape::Cypress, Tint::Green), 0.80, 0.24),
        Biome::Woods | Biome::Autumn if w > 0.52 && r[0] < 0.6 * crate::math::smoothstep(0.02, 0.22, stand(d, 300.0, 4)) => (kind(Shape::Cypress, Tint::Green), 0.95, 0.24),
        _ if olive && r[0] < 0.6 => (kind(Shape::Broadleaf, Tint::Olive), 0.55, 1.0),
        _ => return None,
    })
}

/// Trees that stand alone in open country: `(kind, height m, crown width m)`.
pub fn lone_tree(b: Biome, d: DVec3, h: f64, moist: f64, r: [f64; 3]) -> Option<(f32, f64, f64)> {
    use crate::biome::Realm;
    let realm = crate::biome::realm(d);
    // Fewer and stunted towards the tree line
    let line = crate::biome::tree_line(d.y, h, moist);
    if line > 0.98 || r[1] < line * 0.7 {
        return None;
    }
    let (sort, tall, crown) = lone(b, realm, h, moist, r)?;
    let small = 1.0 - 0.62 * line;
    return Some((sort, tall * small, crown * small * (1.0 + 0.25 * line)));

    fn lone(b: Biome, realm: Realm, h: f64, moist: f64, r: [f64; 3]) -> Option<(f32, f64, f64)> {
    let pick = |p: f64, s: Shape, t: Tint, height: f64, w: f64| (r[0] < p).then_some((self::kind(s, t), height * (0.75 + 0.5 * r[1]), height * w * (0.75 + 0.5 * r[1])));
    match b {
        Biome::Badlands if realm != Realm::New && r[2] < 0.5 => pick(0.10, Shape::Acacia, Tint::Dry, 5.5, 1.35),
        Biome::Savanna if realm == Realm::New && r[2] < 0.35 => pick(0.45, Shape::Palm, Tint::Olive, 10.0, 0.75),
        Biome::Savanna if realm == Realm::New && r[2] < 0.70 => pick(0.45, Shape::Broadleaf, Tint::Olive, 7.5, 1.1),
        Biome::Savanna if r[2] < 0.10 && matches!(realm, Realm::Old | Realm::South) => pick(0.55, Shape::Baobab, Tint::Dry, 17.0, 0.85),
        Biome::Savanna => pick(0.62, Shape::Acacia, Tint::Dry, 9.5, 1.45),
        Biome::Mangrove => pick(1.0, Shape::Mangrove, Tint::Jungle, 8.0, 1.05),
        Biome::Marsh if r[2] < 0.5 => pick(0.45, Shape::Mangrove, Tint::Olive, 11.0, 0.80),
        Biome::Marsh => pick(0.30, Shape::Willow, Tint::Fresh, 9.0, 1.0),
        Biome::Beach if h > 2.2 && moist > -0.12 => pick(0.55, Shape::Palm, Tint::Green, 11.0, 0.80),
        Biome::Beach if h > 3.0 && moist > -0.2 => pick(0.12, Shape::Pine, Tint::Olive, 11.0, 0.66),
        Biome::Oasis => pick(1.0, Shape::Palm, Tint::Green, 12.0, 0.78),
        Biome::LakeShore if r[2] < 0.55 => pick(0.55, Shape::Willow, Tint::Fresh, 11.0, 1.0),
        Biome::LakeShore if r[2] < 0.75 => pick(0.55, Shape::Birch, Tint::Fresh, 12.0, 0.56),
        Biome::LakeShore => pick(0.55, Shape::Broadleaf, Tint::Fresh, 10.0, 0.95),
        Biome::Meadow => pick(0.05, Shape::Broadleaf, Tint::Green, 13.0, 0.95),
        Biome::Alpine if r[2] < 0.5 => pick(0.05, Shape::Pine, Tint::Olive, 7.0, 0.66),
        Biome::Alpine => pick(0.05, Shape::Conifer, Tint::Olive, 6.0, 0.9),
        Biome::Steppe if r[2] < 0.4 => pick(0.05, Shape::Cypress, Tint::Olive, 11.0, 0.24),
        Biome::Steppe => pick(0.02, Shape::Broadleaf, Tint::Olive, 8.0, 1.0),
        _ => None,
    }
    }
}
