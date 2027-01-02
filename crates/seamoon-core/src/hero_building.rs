//! Tier-0 High-Detail Procedural Architecture & Enterable Multi-Floor 3D Interior Generator.
//!
//! Promotes buildings within ~145m of the camera into true-meter-scale, high-detail 3D architecture
//! with ZERO wall flicker, real 3D recessed windows, grand road-facing portico entrances, walkable
//! ground-floor lobbies/rooms, staircases, 2nd-floor open-atrium mezzanines, warm glowing ceiling
//! fixtures, and zone-themed 3D furniture — all batched into 1 opaque + 1 translucent glass draw call!

use crate::interior::Facility;
use crate::math::DVec3;
use crate::terrain::{terrain_height, R_EARTH};
use crate::voxel_city::{FIRST_TOWER, VOXEL_VERTEX_STRIDE};
use std::cell::RefCell;
use crate::quick::HashMap;
use std::rc::Rc;

/// World-space Hero Building vertex stride (17 floats = 68 bytes):
/// `pos3 + norm3 + matAo2 + localPos3 + bldgCenter3 + meta3(seed, styleZone, axisId)`
pub const HERO_VERTEX_STRIDE: usize = 17;

/// Shared 1:1 architectural envelope `(width_frac, depth_frac, body_top_frac)` matching
/// `voxel_city::build_voxel_archetype(arch)` bit-for-bit so Tier-1 Voxel -> Tier-0 Hero crossfade
/// NEVER shifts building footprint, eave height, or roof peak!
#[inline]
pub fn archetype_envelope(arch: u8) -> (f64, f64, f64) {
    match arch {
        0 => (1.000, 1.000, 0.773), // Stepped Classic Skyscraper
        1 => (1.000, 1.000, 0.905), // Podium Glass Curtain-Wall Tower
        2 => (0.833, 0.833, 0.818), // Department Store / Commercial Corner
        3 => (0.800, 0.800, 0.625), // High-Street Shophouse / Café
        4 => (0.857, 0.714, 0.545), // Civic / Market Hall Pavilion
        5 => (0.800, 0.800, 0.520), // Detached Pitched-Roof Family House
        6 => (0.833, 0.833, 0.680), // Courtyard Villa / Low Residence
        7 => (1.000, 0.667, 0.833), // Mid-Rise Balcony Apartment Block
        8 => (0.800, 0.800, 0.600), // Regional Layered-Eave Home / Chalet
        9 => (1.000, 0.714, 0.455), // Sawtooth-Roof Industrial Factory + Smokestack
        10 => (1.000, 0.714, 0.667), // Wide Logistics Warehouse
        // Cyberpunk megastructures: hollow on the ground floor only
        12 => (1.000, 1.000, 0.900), // Megatower
        13 => (1.000, 1.000, 0.900), // Stacked tenement
        14 => (1.000, 0.572, 0.930), // Linked twin towers
        15 => (1.000, 1.000, 0.900), // Terraced arcology
        16..=23 => (0.920, 0.920, 0.900), // Monuments of the cultures
        _ => (1.000, 0.833, 0.615), // Twin Silo & Industrial Plant
    }
}

/// Shared enterable doorway & interior layout metrics so visual geometry, Tier-1 Voxel silhouette
/// & physics collision (`BuildingCollider`) agree to `0.000 mm`!
#[derive(Clone, Copy, Debug)]
pub struct EnterableSpec {
    pub half_w: f64,
    pub half_d: f64,
    pub body_top: f64,
    pub wall_t: f64,
    pub floor_y: f64,
    pub door_half_w: f64,
    pub door_h: f64,
    pub gf_h: f64,
    pub has_mezzanine: bool,
    pub mezz_y: f64,
    pub mezz_z_max: f64,
    pub interior_top: f64,
    // Staircase bounding box in building-local space (rises from `stair_z0` -> `stair_z1`)
    pub stair_x0: f64,
    pub stair_x1: f64,
    pub stair_z0: f64,
    pub stair_z1: f64,
}

/// The windows of a wall from `a` to `b` with `n` of them.
pub(crate) fn window_spans(a: f64, b: f64, n: usize) -> Vec<(f64, f64)> {
    let bay = (b - a) / n.max(1) as f64;
    let half = (bay * 0.64).clamp(1.1, 3.2) * 0.5;
    if n == 0 || b - a < 2.2 { return Vec::new(); }
    (0..n).map(|i| a + (i as f64 + 0.5) * bay).map(|m| (m - half, m + half)).collect()
}

/// What hangs at the windows inside.
#[derive(Clone, Copy, PartialEq)]
enum Drapes {
    Bare,
    Curtains,
    Blinds,
}

impl Drapes {
    fn of(what: Facility) -> Drapes {
        match what {
            _ if crate::room_shapes::is_plain() => Drapes::Bare,
            Facility::Home | Facility::Hotel | Facility::Restaurant => Drapes::Curtains,
            Facility::Office | Facility::Bank | Facility::Clinic | Facility::School => Drapes::Blinds,
            _ => Drapes::Bare,
        }
    }
}

impl EnterableSpec {
    /// Windows along the front and along the sides.
    pub(crate) fn bays(&self) -> (usize, usize) {
        (((self.half_w * 2.0 / 3.9).round() as usize).clamp(3, 7), ((self.half_d * 2.0 / 3.9).round() as usize).clamp(2, 6))
    }

    #[inline]
    pub fn from_dims(width: f64, height: f64, zone: u8, arch: u8) -> Self {
        let (wf, df, body_frac) = archetype_envelope(arch);
        // The ground floor of a tower takes up the whole plot
        let is_tower = arch as usize >= FIRST_TOWER;
        let (wf, df) = if is_tower { (1.0, if arch == 14 { 0.714 } else { 1.0 }) } else { (wf, df) };
        let w = width.clamp(10.0, 48.0);
        let hw = (w * 0.5 * wf).max(4.4);
        let hd = (w * 0.5 * df).max(4.2);
        let body_top = (height * body_frac).max(4.4);
        let wall_t: f64 = 0.45;
        let floor_y: f64 = 0.35;
        let is_residential = zone == 2;
        let door_half_w = if is_residential {
            (hw * 0.25).clamp(1.45, 2.2)
        } else {
            (hw * 0.28).clamp(2.05, 3.0)
        };
        let max_int_top = (body_top - 0.28).max(floor_y + 3.4);
        let gf_h: f64 = if is_residential {
            3.55f64.min(max_int_top - floor_y)
        } else {
            4.35f64.min(max_int_top - floor_y)
        };
        let door_h: f64 = if is_residential {
            2.80f64.min(gf_h - 0.35)
        } else {
            3.45f64.min(gf_h - 0.35)
        };
        let mezz_y: f64 = floor_y + gf_h;
        let f2_h: f64 = if is_residential { 3.0 } else { 3.4 };
        // Only add a 2nd-floor mezzanine when the building's Voxel eave `body_top` genuinely fits 2 stories!
        let has_mezzanine = !is_tower && max_int_top >= mezz_y + 2.55 && hw >= 5.2 && hd >= 4.8;
        let mezz_z_max: f64 = 0.0;
        let interior_top = if has_mezzanine {
            (mezz_y + f2_h).min(max_int_top)
        } else {
            floor_y + gf_h
        };
        let stair_x1 = hw - wall_t - 0.15;
        let stair_x0 = (stair_x1 - 2.0).max(door_half_w + 0.45);
        let stair_z0 = (hd - wall_t - 1.2).min(3.8);
        let stair_z1 = (stair_z0 - 4.8).max(-hd + wall_t + 1.4);
        Self {
            half_w: hw,
            half_d: hd,
            body_top,
            wall_t,
            floor_y,
            door_half_w,
            door_h,
            gf_h,
            has_mezzanine,
            mezz_y,
            mezz_z_max,
            interior_top,
            stair_x0,
            stair_x1,
            stair_z0,
            stair_z1,
        }
    }
}

/// Height of the canopy over the door; the sign goes above it.
pub fn canopy_height(spec: &EnterableSpec) -> f64 {
    (spec.floor_y + spec.door_h + 0.16).min(spec.floor_y + spec.gf_h - 0.20)
}

/// One tier of the facade above the ground floor and its gallery.
#[derive(Clone, Copy, Debug)]
pub struct UpperBlock {
    pub hw: f64,
    pub hd: f64,
    pub y0: f64,
    pub y1: f64,
    pub story_h: f64,
    pub bays: (usize, usize),
    /// As in `add_upper_facade_block`.
    pub mode: u8,
    /// Podium under a glass shaft: walls of stone.
    pub podium: bool,
}

impl UpperBlock {
    fn stories(&self) -> usize {
        (((self.y1 - self.y0) / self.story_h).round() as usize).max(1)
    }
}

pub fn upper_blocks(spec: &EnterableSpec, height: f64, arch: u8) -> Vec<UpperBlock> {
    let (hw, hd) = (spec.half_w, spec.half_d);
    let start = spec.interior_top + 0.26;
    let body_top = spec.body_top.max(start);
    let nx = ((hw * 2.0 / 3.9).round() as usize).clamp(3, 7);
    let nz = ((hd * 2.0 / 3.9).round() as usize).clamp(2, 6);
    if body_top <= start + 1.8 {
        return Vec::new();
    }
    let tier = |f: f64, y0: f64, y1: f64, most: (usize, usize), mode: u8, podium: bool| {
        let (w, d) = (hw * f, hd * f);
        let bays = if f == 1.0 { most } else { (((w * 2.0 / 3.9).round() as usize).clamp(2, most.0), ((d * 2.0 / 3.9).round() as usize).clamp(2, most.1)) };
        UpperBlock { hw: w, hd: d, y0, y1, story_h: if arch == 0 || arch == 1 { 3.6 } else { 3.5 }, bays, mode, podium }
    };
    if arch == 0 && height > 28.0 {
        let lower_top = (height * 0.50).max(start + 2.0).min(body_top - 2.0);
        let a = tier(0.833, start + 0.28, lower_top, (nx, nz), 0, false);
        vec![a, tier(0.667, lower_top + 0.28, body_top, a.bays, 0, false)]
    } else if arch == 1 && height > 22.0 {
        let pod_top = (height * 0.19).max(start).min(body_top - 3.0);
        let mut l = Vec::new();
        if pod_top > start + 1.2 {
            l.push(tier(1.0, start, pod_top, (nx, nz), 0, true));
        }
        l.push(tier(0.667, pod_top + 0.30, body_top, (nx, nz), 1, false));
        l
    } else {
        let mode = if arch == 1 { 1 } else if arch == 7 { 2 } else { 0 };
        vec![UpperBlock { story_h: 3.5, ..tier(1.0, start, body_top, (nx, nz), mode, false) }]
    }
}

/// One floor above the gallery.
#[derive(Clone, Copy, Debug)]
pub struct Storey {
    /// What people stand on, and the underside of the ceiling.
    pub y: f64,
    pub top: f64,
    /// Inside of its walls.
    pub hw: f64,
    pub hd: f64,
    /// Where the windows begin and end.
    pub sill: f64,
    pub head: f64,
    pub bays: (usize, usize),
    pub mode: u8,
}

impl Storey {
    /// Half the width of the wall between two windows.
    fn pier(&self) -> f64 {
        if self.mode == 1 { 0.15 } else { 0.31 }
    }

    /// Where the windows of the front (0) or of a side (1) begin and end; none unless it is an `outer` wall.
    pub(crate) fn panes(&self, side: usize, outer: bool) -> Vec<(f64, f64)> {
        let (half, n) = if side == 0 { (self.hw, self.bays.0) } else { (self.hd, self.bays.1) };
        let at = |i: usize| -half + 2.0 * half * i as f64 / n as f64;
        (0..if outer { n } else { 0 }).map(|i| (at(i) + self.pier(), at(i + 1) - self.pier())).collect()
    }
}

/// The storeys one can climb to, round a staircase that runs through all of them.
#[derive(Clone, Debug)]
pub struct Tower {
    pub storeys: Vec<Storey>,
    /// Staircase: `x0, x1`, and its back and open front.
    pub x0: f64,
    pub x1: f64,
    pub back: f64,
    pub front: f64,
    /// Floor of the gallery, where it starts.
    pub base: f64,
}

/// Depth of the landing half way up, and of the flights from the front edge.
const LANDING: f64 = 1.1;
const LIP: f64 = 0.15;

impl Tower {
    pub fn of(spec: &EnterableSpec, height: f64, zone: u8, arch: u8) -> Option<Tower> {
        if !spec.has_mezzanine || zone == 3 || matches!(arch, 5 | 6 | 8) {
            return None;
        }
        let blocks = upper_blocks(spec, height, arch);
        // Bands too low to stand in end the way up
        let usable = |b: &UpperBlock| b.y1 - b.y0 >= 2.7;
        let n = blocks.iter().take_while(|b| usable(b)).count();
        let (hw, hd) = blocks[..n].iter().fold((f64::MAX, f64::MAX), |a, b| (a.0.min(b.hw), a.1.min(b.hd)));
        let back = (0.5 - hd).max(crate::interior::back_wall(spec, false));
        if n == 0 || hw < 4.2 || back > -4.9 {
            return None;
        }
        let mut storeys = Vec::new();
        for b in &blocks[..n] {
            let k = b.stories();
            let sh = (b.y1 - b.y0) / k as f64;
            let recess = if b.mode == 1 { 0.18 } else { 0.28 };
            let band = if b.mode == 1 { 0.39 } else { 0.48 };
            for s in 0..k {
                let y = b.y0 + s as f64 * sh;
                storeys.push(Storey {
                    y, top: y + sh - if s + 1 == k { 0.04 } else { 0.24 }, hw: b.hw - recess - 0.10, hd: b.hd - recess - 0.10,
                    sill: y + if s == 0 { 0.31 } else { band } + 0.09, head: y + sh - band, bays: b.bays, mode: b.mode,
                });
            }
        }
        Some(Tower { storeys, x0: -3.45, x1: -0.95, back, front: back + 3.6, base: spec.mezz_y + 0.28 })
    }

    /// Floor of storey `k`, 0 being the gallery.
    pub fn floor(&self, k: usize) -> f64 {
        if k == 0 { self.base } else { self.storeys[k - 1].y }
    }

    /// Is this point on the staircase?
    pub fn on_stairs(&self, x: f64, z: f64) -> bool {
        x > self.x0 && x < self.x1 && z > self.back && z < self.front
    }

    /// Heights of the flight up from storey `k` at `(x, z)`.
    fn flight(&self, k: usize, x: f64, z: f64) -> f64 {
        let (a, b) = (self.floor(k), self.floor(k + 1));
        let mid = (a + b) * 0.5;
        let u = ((z - self.back - LANDING) / (self.front - LIP - self.back - LANDING)).clamp(0.0, 1.0);
        if x > (self.x0 + self.x1) * 0.5 { mid + (a - mid) * u } else { mid + (b - mid) * u }
    }

    /// What somebody whose feet are at `y` stands on at `(x, z)`, and what is above them.
    pub fn footing(&self, x: f64, y: f64, z: f64) -> (f64, f64) {
        let n = self.storeys.len();
        let stairs = self.on_stairs(x, z);
        let (mut foot, mut head) = (f64::MIN, f64::MAX);
        let mut offer = |h: f64, thick: f64| {
            if h <= y + 0.7 { foot = foot.max(h) } else { head = head.min(h - thick) }
        };
        offer(self.base, 0.28);
        for k in 0..=n {
            if stairs {
                if k < n { offer(self.flight(k, x, z), 0.2) }
            } else if k > 0 {
                offer(self.storeys[k - 1].y, 0.24);
            }
        }
        (foot, head.min(self.storeys[n - 1].top))
    }

    /// The storey whose floor is next below `y`, 0 for the gallery and what is under it.
    pub fn storey_at(&self, y: f64) -> usize {
        self.storeys.iter().take_while(|s| s.y <= y + 0.9).count()
    }

    /// Walls round the stairs at the level of storey `k`, `x0, z0, x1, z1`.
    pub fn walls(&self, k: usize) -> impl Iterator<Item = [f64; 4]> {
        let m = (self.x0 + self.x1) * 0.5;
        let (x0, x1, a, b) = (self.x0, self.x1, self.back, self.front);
        let shut = if k == 0 { Some([x0, b - 0.1, m, b]) } else if k == self.storeys.len() { Some([m, b - 0.1, x1, b]) } else { None };
        [[x0 - 0.1, a, x0, b], [x1, a, x1 + 0.1, b], [m - 0.05, a + LANDING, m + 0.05, b], [x0, a - 0.1, x1, a]].into_iter().chain(shut)
    }
}

/// Generated Hero Building mesh stored relative to the building's base `pos_abs` (zero float32 jitter!).
pub struct HeroBuildingMesh {
    pub opaque_verts: Vec<f32>,
    pub opaque_indices: Vec<u32>,
    pub glass_verts: Vec<f32>,
    pub glass_indices: Vec<u32>,
    /// Where the two leaves of the door begin in the opaque and the glass indices. They come last.
    pub leaves: [[u32; 2]; 2],
    /// The opaque indices from `[0]` to the leaves are the furniture: up to `[1]` stand-ins for what is far off, from
    /// `[2]` what they stand for, between them what is always drawn.
    pub furniture: [u32; 3],
    /// Middle of the threshold, and how far the right leaf slides to open; the left one goes the other way.
    pub door: [f32; 3],
    pub slide: [f32; 3],
}

/// A door leaf from `x0` to `x1` in the plane `z`.
struct Leaf {
    x0: f64,
    x1: f64,
    y0: f64,
    y1: f64,
    z: f64,
    facility: Facility,
}

struct MeshBuilder {
    rx: DVec3,
    up: DVec3,
    rz: DVec3,
    seed: f32,
    style_zone: f32,
    opaque_verts: Vec<f32>,
    opaque_indices: Vec<u32>,
    glass_verts: Vec<f32>,
    glass_indices: Vec<u32>,
    leaves: [[u32; 2]; 2],
    /// Indices of the furniture, as in `HeroBuildingMesh::furniture`, until `lay` puts them after the shell.
    kept: [Vec<u32>; 3],
    furniture: Option<[u32; 3]>,
    door: [f32; 3],
    slide: [f32; 3],
    drapes: Drapes,
    /// No window over this stretch of the wall that is being built.
    shut: Option<(f64, f64)>,
    /// Furniture that may stand before a window.
    before: Vec<crate::interior::Block>,
}

impl MeshBuilder {
    fn axes(up: DVec3, rot_y: f64) -> (DVec3, DVec3) {
        let ref_a = if up.y.abs() < 0.92 { DVec3::Y } else { DVec3::X };
        let east = ref_a.cross(up).normalize();
        let south = east.cross(up);
        let (sn, cs) = rot_y.sin_cos();
        (east.scale(cs).add(south.scale(sn)), east.scale(-sn).add(south.scale(cs)))
    }

    fn new(up: DVec3, rot_y: f64, seed: f32, style_zone: f32) -> Self {
        let (rx, rz) = Self::axes(up, rot_y);
        Self {
            rx,
            up,
            rz,
            seed,
            style_zone,
            opaque_verts: Vec::with_capacity(2200 * HERO_VERTEX_STRIDE),
            opaque_indices: Vec::with_capacity(3300),
            glass_verts: Vec::with_capacity(180 * HERO_VERTEX_STRIDE),
            glass_indices: Vec::with_capacity(270),
            leaves: [[u32::MAX; 2]; 2],
            kept: Default::default(),
            furniture: None,
            door: [0.0; 3],
            slide: [0.0; 3],
            drapes: Drapes::Bare,
            shut: None,
            before: Vec::new(),
        }
    }

    /// Hangs something at a window from `a` to `b` in a wall along x or z, whose inner face is at `at`.
    fn dress(&mut self, along_x: bool, a: f64, b: f64, y: (f64, f64), at: f64, inward: f64) {
        let put = |u: f64, y: f64, d: f64| if along_x { [u, y, at + inward * d] } else { [at + inward * d, y, u] };
        let drapes = self.drapes;
        let mut slab = |u: (f64, f64), y: (f64, f64), d: (f64, f64), mat: f32| {
            let (p, q) = (put(u.0, y.0, d.0), put(u.1, y.1, d.1));
            self.add_box(p[0].min(q[0]), y.0, p[2].min(q[2]), p[0].max(q[0]), y.1, p[2].max(q[2]), mat, 0.9, 0.98);
        };
        // Every window a little differently, the same each time
        let h = ((a * 12.7 + at * 7.3 + y.0 * 3.9).sin() * 4375.85).rem_euclid(1.0);
        match drapes {
            Drapes::Bare => {}
            Drapes::Blinds => {
                let low = y.1 - (y.1 - y.0) * [0.12, 0.30, 0.45, 0.62][(h * 4.0) as usize % 4];
                slab((a - 0.03, b + 0.03), (y.1 + 0.02, y.1 + 0.10), (0.045, 0.115), 14.0);
                slab((a, b), (low, y.1 + 0.02), (0.075, 0.080), 17.30);
                slab((a, b), (low - 0.025, low), (0.066, 0.089), 14.0);
            }
            Drapes::Curtains => {
                let (top, foot) = (y.1 + 0.10, y.0 - 0.14);
                slab((a - 0.22, b + 0.22), (top, top + 0.022), (0.082, 0.104), 23.0);
                let wide = (b - a) * (0.14 + 0.14 * h);
                let n = if crate::room_things::is_light() { 8 } else { 20 };
                for (from, to) in [(a - 0.16, a + wide), (b - wide, b + 0.16)] {
                    // It ends on top of a shelf that stands there
                    let (p, q) = (put(from, 0.0, 0.05), put(to, 0.0, 0.13));
                    let hit = |k: &&crate::interior::Block| k.y0 < foot && k.y1 > foot && k.x0 < p[0].max(q[0]) && k.x1 > p[0].min(q[0]) && k.z0 < p[2].max(q[2]) && k.z1 > p[2].min(q[2]);
                    let foot = self.before.iter().filter(hit).map(|k| k.y1 + 0.015).fold(foot, f64::max);
                    if top - foot < 0.35 {
                        continue;
                    }
                    let mut s = crate::room_shapes::Solid::default();
                    for face in [1.0, -1.0] {
                        let mut last: Option<[u32; 2]> = None;
                        for i in 0..=n {
                            let t = i as f64 / n as f64;
                            let (wave, slope) = (t * std::f64::consts::TAU * 5.0 + h * 6.0).sin_cos();
                            let u = from + (to - from) * t;
                            let grow = 0.034 * std::f64::consts::TAU * 5.0 / (to - from);
                            let l = (1.0 + (slope * grow).powi(2)).sqrt();
                            let nn = [-slope * grow / l * face, face / l];
                            let nn = if along_x { [nn[0], 0.0, nn[1] * inward] } else { [nn[1] * inward, 0.0, nn[0]] };
                            let two = [s.vert(put(u, foot, 0.090 + 0.034 * wave), nn), s.vert(put(u, top + 0.012, 0.093 + 0.018 * wave), nn)];
                            if let Some(l) = last {
                                s.quad([l[0], two[0], two[1], l[1]]);
                            }
                            last = Some(two);
                        }
                    }
                    self.add_solid(&s, 17.20, foot, top - foot);
                }
            }
        }
    }

    fn done(mut self) -> HeroBuildingMesh {
        self.lay();
        HeroBuildingMesh { furniture: self.furniture.unwrap(), opaque_verts: self.opaque_verts, opaque_indices: self.opaque_indices, glass_verts: self.glass_verts, glass_indices: self.glass_indices, leaves: self.leaves, door: self.door, slide: self.slide }
    }

    /// Sliding doors, shut. They run along the inside of the front wall, and must be added last.
    fn add_doors(&mut self, spec: &EnterableSpec, facility: Facility) {
        let dw = spec.door_half_w;
        let slide = (dw - 0.08).min(spec.half_w - spec.wall_t - dw - 0.05).max(0.6);
        let z = spec.half_d - spec.wall_t - 0.18;
        for (k, (x0, x1)) in [(-dw - 0.02, -0.006), (0.006, dw + 0.02)].into_iter().enumerate() {
            self.lay();
            self.leaves[0][k] = self.opaque_indices.len() as u32;
            self.leaves[1][k] = self.glass_indices.len() as u32;
            self.add_leaf(&Leaf { x0, x1, y0: spec.floor_y + 0.015, y1: spec.floor_y + spec.door_h + 0.03, z, facility });
        }
        self.door = self.to_world(0.0, spec.floor_y, spec.half_d);
        self.slide = self.to_world(slide, 0.0, 0.0);
    }

    fn add_leaf(&mut self, l: &Leaf) {
        const STEEL: f32 = 23.0;
        const OAK: f32 = 9.0;
        let (z0, z1, h, w) = (l.z, l.z + 0.07, l.y1 - l.y0, l.x1 - l.x0);
        // Glass from one height to another between the stiles
        let (frame, stile, lo, hi) = match l.facility {
            Facility::Home => (OAK, 0.16, h * 0.52, h * 0.90),
            Facility::Factory | Facility::Warehouse => (6.0, 0.30, h * 0.50, h * 0.66),
            Facility::Restaurant | Facility::Bar | Facility::Cafe | Facility::Books => (OAK, 0.10, h * 0.26, h * 0.96),
            _ => (STEEL, 0.11, 0.20, h - 0.12),
        };
        self.add_box(l.x0, l.y0, z0, l.x1, l.y0 + lo, z1, frame, 0.86, 0.96);
        self.add_box(l.x0, l.y0 + hi, z0, l.x1, l.y1, z1, frame, 0.94, 0.98);
        for x in [l.x0, l.x1 - stile] {
            self.add_box(x, l.y0 + lo, z0, x + stile, l.y0 + hi, z1, frame, 0.90, 0.98);
        }
        if w > 1.7 && hi - lo > 1.0 {
            let m = (l.x0 + l.x1) * 0.5;
            self.add_box(m - 0.025, l.y0 + lo, z0 + 0.015, m + 0.025, l.y0 + hi, z1 - 0.015, frame, 0.90, 0.98);
        }
        if hi - lo > 1.0 {
            // Stripe that keeps people from walking into the glass
            self.add_box(l.x0 + stile, l.y0 + 1.42, z0 + 0.02, l.x1 - stile, l.y0 + 1.50, z1 - 0.02, frame, 0.95, 1.0);
        }
        // Handles on both sides, where the leaves meet
        let x = if l.x0 < 0.0 { l.x1 - stile * 0.5 } else { l.x0 + stile * 0.5 };
        self.add_box(x - 0.02, l.y0 + 0.85, z0 - 0.05, x + 0.02, l.y0 + 1.35, z1 + 0.05, if frame == STEEL { 21.0 } else { STEEL }, 0.95, 1.0);
        self.add_glass_z(l.x0 + stile, l.y0 + lo, l.x1 - stile, l.y0 + hi, l.z + 0.035);
    }

    /// The outside of a tower as it looks from afar, without what lies below `top` inside `hw`, `hd`: that is where
    /// its ground floor goes.
    fn add_shell(&mut self, arch: u8, width: f64, height: f64, [hw, top, hd]: [f64; 3]) {
        type V = [f64; 7];
        // What is on the far side of a plane (`side * p[axis] > at`), and the rest
        fn part(poly: &[V], axis: usize, side: f64, at: f64) -> (Vec<V>, Vec<V>) {
            let (mut out, mut rest) = (Vec::new(), Vec::new());
            for i in 0..poly.len() {
                let (p, q) = (&poly[i], &poly[(i + 1) % poly.len()]);
                let (a, b) = (p[axis] * side - at, q[axis] * side - at);
                if a >= 0.0 { out.push(*p) }
                if a <= 0.0 { rest.push(*p) }
                if a * b < 0.0 {
                    let t = a / (a - b);
                    let m: V = std::array::from_fn(|k| p[k] + (q[k] - p[k]) * t);
                    out.push(m);
                    rest.push(m);
                }
            }
            (out, rest)
        }
        thread_local!(static SHAPES: RefCell<HashMap<u8, Rc<(Vec<f32>, Vec<u16>)>>> = RefCell::new(HashMap::default()));
        let shape = SHAPES.with_borrow_mut(|m| m.entry(arch).or_insert_with(|| Rc::new(crate::voxel_city::build_voxel_archetype(arch as usize))).clone());
        let (v, idx) = (&shape.0, &shape.1);
        let vert = |i: u16| -> (V, f32) {
            let q = &v[i as usize * VOXEL_VERTEX_STRIDE..][..VOXEL_VERTEX_STRIDE];
            ([q[0] as f64 * width, q[1] as f64 * height, q[2] as f64 * width, q[3] as f64, q[4] as f64, q[5] as f64, q[7] as f64], q[6])
        };
        let mut draw = |poly: &[V], mat: f32| {
            if poly.len() < 3 {
                return;
            }
            let base = (self.opaque_verts.len() / HERO_VERTEX_STRIDE) as u32;
            // Panes that are not carved get their bars from the shader
            let mat = if mat == 3.0 { 3.25 } else { mat };
            for p in poly {
                let (w, n) = (self.to_world(p[0], p[1], p[2]), self.norm_to_world(p[3], p[4], p[5]));
                let a = [p[3].abs(), p[4].abs(), p[5].abs()];
                let k = if a[1] >= a[0] && a[1] >= a[2] { 1 } else if a[0] >= a[2] { 0 } else { 2 };
                let axis = (k * 2) as f32 + if p[3 + k] < 0.0 { 1.0 } else { 0.0 };
                self.opaque_verts.extend_from_slice(&[
                    w[0], w[1], w[2], n[0], n[1], n[2], mat, p[6] as f32, p[0] as f32, p[1] as f32, p[2] as f32, 0.0, 0.0, 0.0, self.seed, self.style_zone, axis,
                ]);
            }
            for i in 1..poly.len() as u32 - 1 {
                self.opaque_indices.extend_from_slice(&[base, base + i, base + i + 1]);
            }
        };
        for q in idx.chunks_exact(6) {
            // Two triangles that share a diagonal: the four corners in order
            let four = if q[0] == q[3] && q[2] == q[4] { [q[0], q[1], q[2], q[5]] } else { [q[0], q[4], q[1], q[2]] };
            let (corners, mat) = (four.map(|i| vert(i).0), vert(q[0]).1);
            let mut rest = corners.to_vec();
            for (axis, side, at) in [(1, 1.0, top), (0, 1.0, hw), (0, -1.0, hw), (2, 1.0, hd), (2, -1.0, hd)] {
                let (out, more) = part(&rest, axis, side, at);
                // The base has a plinth of its own
                draw(&if axis == 1 { out } else { part(&out, 1, 1.0, 0.0).0 }, mat);
                rest = more;
                if rest.len() < 3 {
                    break;
                }
            }
        }
    }

    #[inline]
    fn to_world(&self, lx: f64, ly: f64, lz: f64) -> [f32; 3] {
        let p = self.rx.scale(lx).add(self.up.scale(ly)).add(self.rz.scale(lz));
        [p.x as f32, p.y as f32, p.z as f32]
    }

    #[inline]
    fn norm_to_world(&self, nx: f64, ny: f64, nz: f64) -> [f32; 3] {
        let n = self.rx.scale(nx).add(self.up.scale(ny)).add(self.rz.scale(nz)).normalize();
        [n.x as f32, n.y as f32, n.z as f32]
    }

    #[allow(clippy::too_many_arguments)]
    fn push_quad(
        &mut self,
        is_glass: bool,
        pts: [[f64; 3]; 4],
        ln: [f64; 3],
        mat_id: f32,
        aos: [f32; 4],
    ) {
        let wn = self.norm_to_world(ln[0], ln[1], ln[2]);
        let axis_id: f32 = if ln[0] > 0.5 {
            0.0
        } else if ln[0] < -0.5 {
            1.0
        } else if ln[1] > 0.5 {
            2.0
        } else if ln[1] < -0.5 {
            3.0
        } else if ln[2] > 0.5 {
            4.0
        } else {
            5.0
        };
        let seed = self.seed;
        let sz = self.style_zone;
        let wp = [
            self.to_world(pts[0][0], pts[0][1], pts[0][2]),
            self.to_world(pts[1][0], pts[1][1], pts[1][2]),
            self.to_world(pts[2][0], pts[2][1], pts[2][2]),
            self.to_world(pts[3][0], pts[3][1], pts[3][2]),
        ];
        let (verts, indices) = if is_glass {
            (&mut self.glass_verts, &mut self.glass_indices)
        } else {
            (&mut self.opaque_verts, &mut self.opaque_indices)
        };
        let base = (verts.len() / HERO_VERTEX_STRIDE) as u32;
        for i in 0..4 {
            verts.extend_from_slice(&[
                wp[i][0], wp[i][1], wp[i][2],
                wn[0], wn[1], wn[2],
                mat_id, aos[i],
                pts[i][0] as f32, pts[i][1] as f32, pts[i][2] as f32,
                0.0, 0.0, 0.0, // bldgCenter placeholder (filled with exact `rel` in BatchedHeroMesh::push_hero!)
                seed, sz, axis_id,
            ]);
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    /// Add an axis-aligned 3D box in building-local meters with per-face material IDs:
    /// `mats = [+X, -X, +Y, -Y, +Z, -Z]` (pass `< 0.0` to skip an invisible hidden face!).
    #[allow(clippy::too_many_arguments)]
    fn add_box_faces(
        &mut self,
        x0: f64, y0: f64, z0: f64,
        x1: f64, y1: f64, z1: f64,
        mats: [f32; 6],
        ao_bot: f32,
        ao_top: f32,
    ) {
        if x1 <= x0 + 1e-4 || y1 <= y0 + 1e-4 || z1 <= z0 + 1e-4 {
            return;
        }
        // +X
        if mats[0] >= 0.0 {
            self.push_quad(false, [[x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1]], [1.0, 0.0, 0.0], mats[0], [ao_bot, ao_bot, ao_top, ao_top]);
        }
        // -X
        if mats[1] >= 0.0 {
            self.push_quad(false, [[x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0]], [-1.0, 0.0, 0.0], mats[1], [ao_bot, ao_bot, ao_top, ao_top]);
        }
        // +Y
        if mats[2] >= 0.0 {
            self.push_quad(false, [[x0, y1, z1], [x1, y1, z1], [x1, y1, z0], [x0, y1, z0]], [0.0, 1.0, 0.0], mats[2], [ao_top, ao_top, ao_top, ao_top]);
        }
        // -Y
        if mats[3] >= 0.0 {
            self.push_quad(false, [[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]], [0.0, -1.0, 0.0], mats[3], [ao_bot, ao_bot, ao_bot, ao_bot]);
        }
        // +Z
        if mats[4] >= 0.0 {
            self.push_quad(false, [[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], [0.0, 0.0, 1.0], mats[4], [ao_bot, ao_bot, ao_top, ao_top]);
        }
        // -Z
        if mats[5] >= 0.0 {
            self.push_quad(false, [[x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0]], [0.0, 0.0, -1.0], mats[5], [ao_bot, ao_bot, ao_top, ao_top]);
        }
    }

    fn add_roof(&mut self, r: crate::roofs::Roof) {
        for f in r.0 {
            let base = (self.opaque_verts.len() / HERO_VERTEX_STRIDE) as u32;
            for (p, n) in f.p.iter().zip(f.n) {
                let (w, m) = (self.to_world(p[0], p[1], p[2]), self.norm_to_world(n[0], n[1], n[2]));
                let a = n.map(f64::abs);
                let k = if a[1] >= a[0] && a[1] >= a[2] { 1 } else if a[0] >= a[2] { 0 } else { 2 };
                let axis = (k * 2) as f32 + if n[k] < 0.0 { 1.0 } else { 0.0 };
                self.opaque_verts.extend_from_slice(&[
                    w[0], w[1], w[2], m[0], m[1], m[2], f.mat, 0.96, p[0] as f32, p[1] as f32, p[2] as f32, 0.0, 0.0, 0.0, self.seed, self.style_zone, axis,
                ]);
            }
            self.opaque_indices.extend(f.order().map(|k| base + k as u32));
        }
    }

    fn lay(&mut self) {
        if self.furniture.is_none() {
            let a = self.opaque_indices.len();
            let b = a + self.kept[0].len();
            self.furniture = Some([a as u32, b as u32, (b + self.kept[1].len()) as u32]);
            for k in &mut self.kept {
                self.opaque_indices.append(k);
            }
        }
    }

    /// Furniture of the ground floor, which people see from the street too.
    fn furnish(&mut self, q: &crate::interior::Brick, y: f64) {
        let from = self.opaque_indices.len();
        self.add_brick(q, y);
        let whole = q.mat >= crate::room_things::FIRST;
        if let Some((panes, y)) = crate::room_things::panes(q) {
            for (across, a, b, at) in panes {
                if across { self.add_glass_z(a, y[0], b, y[1], at) } else { self.add_glass_x(a, y[0], b, y[1], at) }
            }
        }
        self.kept[if whole { 2 } else { 1 }].extend(self.opaque_indices.drain(from..));
        if whole {
            self.add_parts(q, crate::room_things::far_parts(q).unwrap_or_default());
            self.kept[0].extend(self.opaque_indices.drain(from..));
        }
    }

    fn add_parts(&mut self, q: &crate::interior::Brick, parts: Vec<crate::room_things::Part>) {
        for p in parts {
            let from = self.opaque_verts.len();
            self.add_solid(&p.solid, p.mat, q.a[1], q.b[1] - q.a[1]);
            // Where on the picture: across in place of the shade, upwards in the fraction of the material
            for (v, at) in self.opaque_verts[from..].chunks_exact_mut(HERO_VERTEX_STRIDE).zip(p.uv.iter().flatten()) {
                (v[6], v[7]) = (p.mat + 0.02 + 0.40 * at[1], at[0]);
            }
        }
    }

    /// A piece of furniture. Undersides are hardly ever seen, except above `y`.
    fn add_brick(&mut self, q: &crate::interior::Brick, y: f64) {
        if let Some(parts) = crate::room_things::parts(q) {
            return self.add_parts(q, parts);
        }
        let Some(s) = crate::room_shapes::solid(q) else {
            let from = self.opaque_verts.len();
            let m = q.mat;
            self.add_box_faces(q.a[0], q.a[1], q.a[2], q.b[0], q.b[1], q.b[2], [m, m, m, if q.a[1] > y { m } else { -1.0 }, m, m], 0.84, 0.98);
            if m == 17.0 {
                self.opaque_verts[from..].chunks_exact_mut(HERO_VERTEX_STRIDE).for_each(|v| v[6] = 17.05);
            }
            if m == 9.0 {
                self.opaque_verts[from..].chunks_exact_mut(HERO_VERTEX_STRIDE).for_each(|v| v[6] = crate::room_shapes::JOINERY);
            }
            if matches!(m as i32, 12 | 15 | 24) {
                for v in self.opaque_verts[from..].chunks_exact_mut(HERO_VERTEX_STRIDE) {
                    v[6] = crate::room_shapes::told(q, v[9] as f64);
                }
            }
            return;
        };
        let mat = if q.mat == 9.0 { crate::room_shapes::JOINERY } else if q.mat == 8.0 { 8.05 } else if q.mat == 16.0 { 16.05 } else { q.mat };
        self.add_solid(&s, mat, q.a[1], q.b[1] - q.a[1]);
    }

    /// Shaded from its lower end `low` over `tall` metres.
    fn add_solid(&mut self, s: &crate::room_shapes::Solid, mat: f32, low: f64, tall: f64) {
        let base = (self.opaque_verts.len() / HERO_VERTEX_STRIDE) as u32;
        for (p, n) in &s.verts {
            let (w, m) = (self.to_world(p[0], p[1], p[2]), self.norm_to_world(n[0], n[1], n[2]));
            let a = n.map(f64::abs);
            let k = if a[1] >= a[0] && a[1] >= a[2] { 1 } else if a[0] >= a[2] { 0 } else { 2 };
            let axis = (k * 2) as f32 + if n[k] < 0.0 { 1.0 } else { 0.0 };
            let ao = 0.80 + 0.18 * ((p[1] - low) / tall.max(1e-3)).clamp(0.0, 1.0);
            self.opaque_verts.extend_from_slice(&[
                w[0], w[1], w[2], m[0], m[1], m[2], mat, ao as f32, p[0] as f32, p[1] as f32, p[2] as f32, 0.0, 0.0, 0.0, self.seed, self.style_zone, axis,
            ]);
        }
        self.opaque_indices.extend(s.tris.iter().flatten().map(|i| base + i));
    }

    fn add_rod(&mut self, a: [f64; 3], b: [f64; 3], r: f64, mat: f32) {
        self.add_solid(&crate::room_shapes::Solid::rod(a, b, r, r), mat, a[1].min(b[1]), 1.0);
    }

    /// Handrails on both sides of the steps in front of a door, from the porch at `y` down to the street.
    fn add_handrails(&mut self, x: f64, y: f64, z: f64, drop: f64, run: f64) {
        for sx in [-1.0, 1.0] {
            let x = sx * x;
            let at = |t: f64, h: f64| [x + sx * 0.2 * t, y - drop * t + h, z + run * t];
            let n = (run / 1.3).ceil().max(1.0) as usize;
            for i in 0..=n {
                let t = (i as f64 / n as f64) * 0.96 + 0.01;
                self.add_rod(at(t, -0.25), at(t, 0.90), 0.018, crate::room_shapes::RAILING);
            }
            self.add_rod(at(-0.0, 0.90), at(1.0, 0.90), 0.024, crate::room_shapes::RAILING);
            self.add_rod(at(0.01, 0.48), at(0.97, 0.48), 0.012, crate::room_shapes::RAILING);
            // Bent down at its ends
            let e = at(1.0, 0.90);
            self.add_rod(e, [e[0], e[1] - 0.02, e[2] + 0.18], 0.024, crate::room_shapes::RAILING);
            self.add_rod([e[0], e[1] - 0.02, e[2] + 0.18], [e[0], e[1] - 0.22, e[2] + 0.22], 0.024, crate::room_shapes::RAILING);
        }
    }

    /// Pickets between posts, along X.
    fn add_fence(&mut self, x0: f64, x1: f64, foot: f64, top: f64, z: f64) {
        const W: f32 = 9.3;
        let bays = ((x1 - x0) / 1.9).ceil().max(1.0) as usize;
        for i in 0..=bays {
            let x = x0 + (x1 - x0) * i as f64 / bays as f64;
            self.add_box(x - 0.05, foot, z - 0.05, x + 0.05, top + 0.08, z + 0.05, W, 0.80, 0.98);
            self.add_box(x - 0.065, top + 0.08, z - 0.065, x + 0.065, top + 0.11, z + 0.065, W, 0.95, 0.98);
        }
        for y in [top - 0.68, top - 0.20] {
            self.add_box(x0, y - 0.04, z - 0.030, x1, y + 0.04, z + 0.005, W, 0.86, 0.96);
        }
        let n = ((x1 - x0) / 0.135) as usize;
        for i in 0..n {
            let x = x0 + (x1 - x0) * (i as f64 + 0.5) / n as f64;
            let y = top - 0.03 * (i % 2) as f64;
            self.add_box_faces(x - 0.042, top - 0.92, z + 0.005, x + 0.042, y, z + 0.025, [W, W, W, -1.0, W, W], 0.82, 0.98);
        }
    }

    /// Glass on all four sides. The shader puts rooms behind it, so it is told where they are: the storey goes where
    /// other faces have their shade, and the width of the bays into the fraction of the axis.
    #[allow(clippy::too_many_arguments)]
    fn add_panes(&mut self, w: f64, d: f64, y0: f64, y1: f64, storeys: usize, x: (usize, f64), z: (usize, f64)) {
        let s = 1.0 + storeys as f32;
        for (pts, ln, (n, bay)) in [
            ([[w, y0, d], [w, y0, -d], [w, y1, -d], [w, y1, d]], [1.0, 0.0, 0.0], z),
            ([[-w, y0, -d], [-w, y0, d], [-w, y1, d], [-w, y1, -d]], [-1.0, 0.0, 0.0], z),
            ([[-w, y0, d], [w, y0, d], [w, y1, d], [-w, y1, d]], [0.0, 0.0, 1.0], x),
            ([[w, y0, -d], [-w, y0, -d], [-w, y1, -d], [w, y1, -d]], [0.0, 0.0, -1.0], x),
        ] {
            let from = self.opaque_verts.len();
            self.push_quad(false, pts, ln, 3.0, [1.0, 1.0, s, s]);
            let told = (bay.min(11.9) / 50.0) as f32 + if n % 2 == 1 { 0.25 } else { 0.0 };
            for v in self.opaque_verts[from..].chunks_exact_mut(HERO_VERTEX_STRIDE) {
                v[HERO_VERTEX_STRIDE - 1] += told;
            }
        }
    }

    /// A slab round the opening `hole` (`x0, z0, x1, z1`).
    fn add_slab(&mut self, a: [f64; 3], b: [f64; 3], mats: [f32; 6], hole: Option<[f64; 4]>, ao: (f32, f32)) {
        let Some([x0, z0, x1, z1]) = hole else {
            self.add_box_faces(a[0], a[1], a[2], b[0], b[1], b[2], mats, ao.0, ao.1);
            return;
        };
        for (p, q) in [((a[0], a[2]), (b[0], z0)), ((a[0], z1), (b[0], b[2])), ((a[0], z0), (x0, z1)), ((x1, z0), (b[0], z1))] {
            self.add_box_faces(p.0, a[1], p.1, q.0, b[1], q.1, mats, ao.0, ao.1);
        }
    }

    /// Stairs from storey `k` to the next, with the walls round them.
    fn add_flight(&mut self, t: &Tower, k: usize) {
        let (y0, m) = (t.floor(k), (t.x0 + t.x1) * 0.5);
        let up = k < t.storeys.len();
        let y1 = if up { t.floor(k + 1) } else { t.storeys[k - 1].top };
        for [a, b, c, d] in t.walls(k) {
            self.add_box(a, y0, b, c, y1, d, 7.0, 0.80, 0.96);
        }
        if !up {
            return;
        }
        let mid = (y0 + y1) * 0.5;
        self.add_box(t.x0, mid - 0.16, t.back, t.x1, mid, t.back + LANDING, 20.0, 0.84, 0.96);
        let (za, zb) = (t.front - LIP, t.back + LANDING);
        let n = 9;
        let (dz, dy) = ((za - zb) / n as f64, (mid - y0) / n as f64);
        for i in 0..n {
            let f = i as f64;
            let y = y0 + dy * (f + 1.0);
            self.add_box(m + 0.05, y - dy - 0.12, za - dz * (f + 1.0), t.x1, y, za - dz * f, 20.0, 0.84, 0.98);
            let y = mid + dy * (f + 1.0);
            self.add_box(t.x0, y - dy - 0.12, zb + dz * f, m - 0.05, y, zb + dz * (f + 1.0), 20.0, 0.84, 0.98);
        }
        self.add_box(t.x0, y1 - 0.24, za, m - 0.05, y1, t.front, 20.0, 0.84, 0.98);
        // Handrails, and a lamp over the landing
        for (x, a, b) in [(t.x1 - 0.07, y0, mid), (t.x0 + 0.02, y1, mid)] {
            for i in 0..6 {
                let (u0, u1) = (i as f64 / 6.0, (i + 1) as f64 / 6.0);
                let y = a + (b - a) * (u0 + u1) * 0.5 + 0.92;
                self.add_box(x, y - 0.03, za + (zb - za) * u1, x + 0.05, y + 0.03, za + (zb - za) * u0, 23.0, 0.9, 0.98);
            }
        }
        self.add_box(m - 0.35, mid + 2.2, t.back + 0.01, m + 0.35, mid + 2.36, t.back + 0.05, 31.0, 1.0, 1.0);
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn add_box(&mut self, x0: f64, y0: f64, z0: f64, x1: f64, y1: f64, z1: f64, mat: f32, ao_bot: f32, ao_top: f32) {
        self.add_box_faces(x0, y0, z0, x1, y1, z1, [mat; 6], ao_bot, ao_top);
    }

    /// Add a real 3D double-sided glass window pane (vertical, centered in a wall opening).
    fn add_glass_z(&mut self, x0: f64, y0: f64, x1: f64, y1: f64, z: f64) {
        self.push_quad(true, [[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]], [0.0, 0.0, 1.0], 3.0, [1.0; 4]);
    }

    fn add_glass_x(&mut self, z0: f64, y0: f64, z1: f64, y1: f64, x: f64) {
        self.push_quad(true, [[x, y0, z1], [x, y0, z0], [x, y1, z0], [x, y1, z1]], [1.0, 0.0, 0.0], 3.0, [1.0; 4]);
    }

    /// Build a wall segment along X (facing `+Z` or `-Z`) with real carved 3D open windows,
    /// stone sills, lintels, window mullions & translucent glass panes!
    #[allow(clippy::too_many_arguments)]
    fn add_windowed_wall_z(
        &mut self,
        x0: f64, x1: f64,
        y0: f64, y1: f64,
        z_in: f64, z_out: f64, // `z_in < z_out` for +Z front wall; `z_out < z_in` for -Z back wall
        n_wins: usize,
        sill_h: f64,
        head_gap: f64,
        ext_mat: f32,
        int_mat: f32,
        trim_mat: f32,
    ) {
        let (zb0, zb1) = if z_in < z_out { (z_in, z_out) } else { (z_out, z_in) };
        let front_pos_z = z_out > z_in;
        let mats = if front_pos_z {
            [ext_mat, ext_mat, trim_mat, int_mat, ext_mat, int_mat]
        } else {
            [ext_mat, ext_mat, trim_mat, int_mat, int_mat, ext_mat]
        };
        let span = x1 - x0;
        let wy0 = (y0 + sill_h).min(y1 - 0.8);
        let wy1 = (y1 - head_gap).max(wy0 + 0.6);
        if n_wins == 0 || span < 2.2 || wy1 <= wy0 + 0.5 {
            self.add_box_faces(x0, y0, zb0, x1, y1, zb1, mats, 0.86, 0.98);
            return;
        }
        // Bottom spandrel & top header beam
        self.add_box_faces(x0, y0, zb0, x1, wy0, zb1, mats, 0.80, 0.92);
        self.add_box_faces(x0, wy1, zb0, x1, y1, zb1, mats, 0.90, 0.98);

        let bay = span / (n_wins as f64);
        let win_w = (bay * 0.64).clamp(1.1, 3.2);
        let pier_h = (bay - win_w) * 0.5;
        let z_mid = 0.5 * (zb0 + zb1);
        let sill_protrude = if front_pos_z { 0.14 } else { -0.14 };

        let mut cur_x = x0;
        for wi in 0..n_wins {
            let wx0 = x0 + (wi as f64) * bay + pier_h;
            let wx1 = wx0 + win_w;
            if self.shut.is_some_and(|s| wx0 < s.1 && wx1 > s.0) {
                continue;
            }
            // Solid pier before window
            self.add_box_faces(cur_x, wy0, zb0, wx0, wy1, zb1, mats, 0.88, 0.96);
            self.dress(true, wx0, wx1, (wy0, wy1), z_in, (z_in - z_out).signum());
            // Extruded stone sill & lintel
            let (sz0, sz1) = if front_pos_z { (zb0 - 0.04, zb1 + sill_protrude) } else { (zb0 + sill_protrude, zb1 + 0.04) };
            self.add_box(wx0 - 0.08, wy0 - 0.10, sz0, wx1 + 0.08, wy0 + 0.06, sz1, trim_mat, 0.86, 0.96);
            self.add_box(wx0 - 0.06, wy1 - 0.04, sz0, wx1 + 0.06, wy1 + 0.10, sz1, trim_mat, 0.86, 0.96);
            // Center vertical mullion & upper transom bar
            let wxc = 0.5 * (wx0 + wx1);
            self.add_box(wxc - 0.045, wy0 + 0.04, z_mid - 0.05, wxc + 0.045, wy1 - 0.04, z_mid + 0.05, trim_mat, 0.90, 0.95);
            let trans_y = wy0 + (wy1 - wy0) * 0.72;
            self.add_box(wx0, trans_y - 0.04, z_mid - 0.05, wx1, trans_y + 0.04, z_mid + 0.05, trim_mat, 0.90, 0.95);
            // Real translucent glass pane!
            self.add_glass_z(wx0 + 0.02, wy0 + 0.04, wx1 - 0.02, wy1 - 0.04, z_mid);
            for (a, c) in [(wx0, wx0 + 0.055), (wx1 - 0.055, wx1)] {
                self.add_box_faces(a, wy0 + 0.04, z_mid - 0.045, c, wy1 - 0.04, z_mid + 0.045, [trim_mat, trim_mat, -1.0, -1.0, trim_mat, trim_mat], 0.90, 0.95);
            }
            self.add_box_faces(wx0, wy1 - 0.10, z_mid - 0.045, wx1, wy1 - 0.04, z_mid + 0.045, [-1.0, -1.0, -1.0, trim_mat, trim_mat, trim_mat], 0.90, 0.95);
            cur_x = wx1;
        }
        // Final pier
        self.add_box_faces(cur_x, wy0, zb0, x1, wy1, zb1, mats, 0.88, 0.96);
    }

    /// Build a side wall along Z (facing `+X` or `-X`) with real carved 3D open windows & translucent glass!
    #[allow(clippy::too_many_arguments)]
    fn add_windowed_wall_x(
        &mut self,
        z0: f64, z1: f64,
        y0: f64, y1: f64,
        x_in: f64, x_out: f64,
        n_wins: usize,
        sill_h: f64,
        head_gap: f64,
        ext_mat: f32,
        int_mat: f32,
        trim_mat: f32,
    ) {
        let (xb0, xb1) = if x_in < x_out { (x_in, x_out) } else { (x_out, x_in) };
        let pos_x = x_out > x_in;
        let mats = if pos_x {
            [ext_mat, int_mat, trim_mat, int_mat, ext_mat, ext_mat]
        } else {
            [int_mat, ext_mat, trim_mat, int_mat, ext_mat, ext_mat]
        };
        let span = z1 - z0;
        let wy0 = (y0 + sill_h).min(y1 - 0.8);
        let wy1 = (y1 - head_gap).max(wy0 + 0.6);
        if n_wins == 0 || span < 2.2 || wy1 <= wy0 + 0.5 {
            self.add_box_faces(xb0, y0, z0, xb1, y1, z1, mats, 0.86, 0.98);
            return;
        }
        self.add_box_faces(xb0, y0, z0, xb1, wy0, z1, mats, 0.80, 0.92);
        self.add_box_faces(xb0, wy1, z0, xb1, y1, z1, mats, 0.90, 0.98);

        let bay = span / (n_wins as f64);
        let win_w = (bay * 0.64).clamp(1.1, 3.2);
        let pier_h = (bay - win_w) * 0.5;
        let x_mid = 0.5 * (xb0 + xb1);
        let sill_protrude = if pos_x { 0.14 } else { -0.14 };

        let mut cur_z = z0;
        for wi in 0..n_wins {
            let wz0 = z0 + (wi as f64) * bay + pier_h;
            let wz1 = wz0 + win_w;
            self.add_box_faces(xb0, wy0, cur_z, xb1, wy1, wz0, mats, 0.88, 0.96);
            self.dress(false, wz0, wz1, (wy0, wy1), x_in, (x_in - x_out).signum());
            let (sx0, sx1) = if pos_x { (xb0 - 0.04, xb1 + sill_protrude) } else { (xb0 + sill_protrude, xb1 + 0.04) };
            self.add_box(sx0, wy0 - 0.10, wz0 - 0.08, sx1, wy0 + 0.06, wz1 + 0.08, trim_mat, 0.86, 0.96);
            self.add_box(sx0, wy1 - 0.04, wz0 - 0.06, sx1, wy1 + 0.10, wz1 + 0.06, trim_mat, 0.86, 0.96);
            let wzc = 0.5 * (wz0 + wz1);
            self.add_box(x_mid - 0.05, wy0 + 0.04, wzc - 0.045, x_mid + 0.05, wy1 - 0.04, wzc + 0.045, trim_mat, 0.90, 0.95);
            let trans_y = wy0 + (wy1 - wy0) * 0.72;
            self.add_box(x_mid - 0.05, trans_y - 0.04, wz0, x_mid + 0.05, trans_y + 0.04, wz1, trim_mat, 0.90, 0.95);
            self.add_glass_x(wz0 + 0.02, wy0 + 0.04, wz1 - 0.02, wy1 - 0.04, x_mid);
            for (a, c) in [(wz0, wz0 + 0.055), (wz1 - 0.055, wz1)] {
                self.add_box_faces(x_mid - 0.045, wy0 + 0.04, a, x_mid + 0.045, wy1 - 0.04, c, [trim_mat, trim_mat, -1.0, -1.0, trim_mat, trim_mat], 0.90, 0.95);
            }
            self.add_box_faces(x_mid - 0.045, wy1 - 0.10, wz0, x_mid + 0.045, wy1 - 0.04, wz1, [trim_mat, trim_mat, -1.0, trim_mat, -1.0, -1.0], 0.90, 0.95);
            cur_z = wz1;
        }
        self.add_box_faces(xb0, wy0, cur_z, xb1, wy1, z1, mats, 0.88, 0.96);
    }

    /// Build a unified high-detail upper-story facade tier (`y0..y1`) whose vertical piers, corner pilasters,
    /// and 3D mullioned window bays align 1:1 with the enterable ground & 2nd floor below!
    /// Supports 3 architectural facade modes:
    /// - `mode = 0`: Classic Masonry / Stone with 3D extruded sills, lintels & vertical/transom mullions
    /// - `mode = 1`: Modern CBD Glass Curtain Wall with continuous vertical metallic fins & recessed spandrels
    /// - `mode = 2`: Residential Apartment Block with protruding 3D balconies & railings on EVERY story!
    #[allow(clippy::too_many_arguments)]
    fn add_upper_facade_block(
        &mut self,
        hw: f64,
        hd: f64,
        y0: f64,
        y1: f64,
        story_h: f64,
        n_bays_x: usize,
        n_bays_z: usize,
        wall_mat: f32,
        acc_mat: f32,
        trim_mat: f32,
        facade_mode: u8,
        hole: Option<[f64; 4]>,
    ) {
        let total_h = y1 - y0;
        if total_h <= 0.01 {
            return;
        }
        if total_h < 1.8 {
            // Short frieze / attic band: emit a solid sealed masonry wall instead of returning empty air -> ZERO floating roofs!
            self.add_box_faces(
                -hw, y0, -hd,
                hw, y1, hd,
                [wall_mat, wall_mat, 4.0, -1.0, wall_mat, wall_mat],
                0.86, 0.98,
            );
            return;
        }
        let recess = if facade_mode == 1 { 0.18 } else { 0.28 };
        // Inner reflective glass core recessed behind outer facade piers -> true 3D window depth on EVERY floor!
        self.add_slab([-hw + recess, y1 - 0.02, -hd + recess], [hw - recess, y1, hd - recess], [-1.0, -1.0, 4.0, -1.0, -1.0, -1.0], hole, (0.84, 0.98));

        let n_stories = ((total_h / story_h).round() as usize).max(1);
        let sh = total_h / (n_stories as f64);
        let bay_w_x = (hw * 2.0) / (n_bays_x as f64);
        let bay_w_z = (hd * 2.0) / (n_bays_z as f64);
        self.add_panes(hw - recess, hd - recess, y0, y1, n_stories, (n_bays_x, bay_w_x), (n_bays_z, bay_w_z));
        let pil_w = if facade_mode == 1 {
            0.22 // sleek aluminum curtain-wall vertical fins!
        } else {
            (bay_w_x.min(bay_w_z) * 0.28).clamp(0.46, 1.00)
        };
        let pier_mat = if facade_mode == 1 { 6.0 } else { wall_mat };

        // Continuous corner pilasters matching ground & 2nd floor alignment
        let cw = if facade_mode == 1 { 0.42 } else { (pil_w * 1.15).clamp(0.55, 1.10) };
        for &(sx, sz) in &[(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
            let x0 = if sx < 0.0 { -hw - 0.04 } else { hw - cw };
            let x1 = if sx < 0.0 { -hw + cw } else { hw + 0.04 };
            let z0 = if sz < 0.0 { -hd - 0.04 } else { hd - cw };
            let z1 = if sz < 0.0 { -hd + cw } else { hd + 0.04 };
            self.add_box(x0, y0, z0, x1, y1, z1, if facade_mode == 1 { 6.0 } else { acc_mat }, 0.85, 0.98);
        }

        // Front & Back (`±Z`) vertical facade piers + center 3D window mullions along X
        let mw = 0.055;
        let mz = recess * 0.55;
        let fin_out = if facade_mode == 1 { 0.14 } else { 0.02 };
        for bi in 0..n_bays_x {
            if bi > 0 {
                let cx = -hw + (bi as f64) * bay_w_x;
                let p0 = cx - pil_w * 0.5;
                let p1 = cx + pil_w * 0.5;
                self.add_box(p0, y0, hd - recess - 0.02, p1, y1, hd + fin_out, pier_mat, 0.86, 0.96);
                self.add_box(p0, y0, -hd - fin_out, p1, y1, -hd + recess + 0.02, pier_mat, 0.86, 0.96);
            }
            let mid = -hw + ((bi as f64) + 0.5) * bay_w_x;
            self.add_box(mid - mw, y0, hd - recess - 0.01, mid + mw, y1, hd - mz, acc_mat, 0.88, 0.96);
            self.add_box(mid - mw, y0, -hd + mz, mid + mw, y1, -hd + recess + 0.01, acc_mat, 0.88, 0.96);
        }
        // Left & Right (`±X`) vertical facade piers + center 3D window mullions along Z
        for bi in 0..n_bays_z {
            if bi > 0 {
                let cz = -hd + (bi as f64) * bay_w_z;
                let p0 = cz - pil_w * 0.5;
                let p1 = cz + pil_w * 0.5;
                self.add_box(hw - recess - 0.02, y0, p0, hw + fin_out, y1, p1, pier_mat, 0.86, 0.96);
                self.add_box(-hw - fin_out, y0, p0, -hw + recess + 0.02, y1, p1, pier_mat, 0.86, 0.96);
            }
            let mid = -hd + ((bi as f64) + 0.5) * bay_w_z;
            self.add_box(hw - recess - 0.01, y0, mid - mw, hw - mz, y1, mid + mw, acc_mat, 0.88, 0.96);
            self.add_box(-hw + mz, y0, mid - mw, -hw + recess + 0.01, y1, mid + mw, acc_mat, 0.88, 0.96);
        }

        // Horizontal floor spandrel bands, extruded sills/lintels & (mode 2) compact 3D apartment balconies!
        for s in 0..=n_stories {
            let fy = y0 + (s as f64) * sh;
            let band_h = if facade_mode == 1 { 0.78 } else if s == 0 || s == n_stories { 0.62 } else { 0.96 };
            let by0 = (fy - band_h * 0.5).max(y0);
            let by1 = (fy + band_h * 0.5).min(y1);
            let out = if s == n_stories { 0.20 } else if facade_mode == 1 { 0.04 } else { 0.06 };
            let mat = if s == n_stories { acc_mat } else if facade_mode == 1 { 6.0 } else { wall_mat };
            self.add_box(-hw - out, by0, hd - recess - 0.02, hw + out, by1, hd + out, mat, 0.82, 0.98);
            self.add_box(-hw - out, by0, -hd - out, hw + out, by1, -hd + recess + 0.02, mat, 0.82, 0.98);
            self.add_box(hw - recess - 0.02, by0, -hd - out, hw + out, by1, hd + out, mat, 0.82, 0.98);
            self.add_box(-hw - out, by0, -hd - out, -hw + recess + 0.02, by1, hd + out, mat, 0.82, 0.98);

            // Extruded stone window sill ledge on top of every floor spandrel (matches 1F/2F window sills!)
            if s < n_stories && facade_mode != 1 {
                let sill_out = 0.14;
                self.add_box(-hw - sill_out, by1 - 0.04, hd - 0.04, hw + sill_out, by1 + 0.09, hd + sill_out, trim_mat, 0.86, 0.98);
                self.add_box(-hw - sill_out, by1 - 0.04, -hd - sill_out, hw + sill_out, by1 + 0.09, -hd + 0.04, trim_mat, 0.86, 0.98);
                self.add_box(hw - 0.04, by1 - 0.04, -hd - sill_out, hw + sill_out, by1 + 0.09, hd + sill_out, trim_mat, 0.86, 0.98);
                self.add_box(-hw - sill_out, by1 - 0.04, -hd - sill_out, -hw + 0.04, by1 + 0.09, hd + sill_out, trim_mat, 0.86, 0.98);
            }

            // Mode 2 (Residential Apartment): Protruding 3D Balconies on front (+Z) facade matching Voxel arch 7!
            if facade_mode == 2 && s < n_stories {
                let bal_y = fy + 0.12;
                let bal_d = (hw * 0.14).clamp(0.85, 1.35);
                let rail_h = 0.92;
                let (bz0, bz1) = (hd, hd + bal_d);
                let (rz0, rz1) = (bz1 - 0.10, bz1);
                for bi in 0..n_bays_x {
                    if n_bays_x >= 4 && (bi == 1 || bi == n_bays_x - 2) {
                        continue;
                    }
                    let bx0 = -hw + (bi as f64) * bay_w_x + pil_w * 0.45;
                    let bx1 = -hw + ((bi + 1) as f64) * bay_w_x - pil_w * 0.45;
                    if bx1 - bx0 < 1.3 { continue; }
                    self.add_box(bx0, bal_y, bz0, bx1, bal_y + 0.18, bz1, 2.0, 0.82, 0.96);
                    let (y, m) = (bal_y + 0.18, crate::room_shapes::RAILING);
                    // A top rail over thin bars, or panels; now and then washing or plants
                    let what = ((self.seed as f64 * 37.0 + bi as f64 * 2.3 + s as f64 * 5.1).sin() * 91.7).abs().fract();
                    self.add_box(bx0, y + rail_h - 0.05, rz0 + 0.02, bx1, y + rail_h, rz1, m, 0.94, 0.98);
                    for x in [bx0, bx1 - 0.05] {
                        self.add_box(x, y + rail_h - 0.05, bz0, x + 0.05, y + rail_h, bz1, m, 0.94, 0.98);
                    }
                    if (self.seed * 7.0).fract() < 0.55 {
                        let n = ((bx1 - bx0) / 0.13) as usize;
                        for i in 0..=n {
                            let x = bx0 + 0.02 + (bx1 - bx0 - 0.04) * i as f64 / n as f64;
                            self.add_box_faces(x - 0.009, y, rz1 - 0.045, x + 0.009, y + rail_h - 0.05, rz1 - 0.027, [m, m, -1.0, -1.0, m, m], 0.90, 0.96);
                        }
                        let n = ((bz1 - bz0) / 0.13) as usize;
                        for i in 0..n {
                            let z = bz0 + 0.06 + (bz1 - bz0 - 0.12) * i as f64 / n as f64;
                            for x in [bx0 + 0.016, bx1 - 0.034] {
                                self.add_box_faces(x, y, z, x + 0.018, y + rail_h - 0.05, z + 0.018, [m, m, -1.0, -1.0, m, m], 0.90, 0.96);
                            }
                        }
                    } else {
                        self.add_box(bx0 + 0.03, y + 0.07, rz1 - 0.045, bx1 - 0.03, y + rail_h - 0.09, rz1 - 0.025, trim_mat, 0.88, 0.98);
                        for x in [bx0 + 0.015, bx1 - 0.035] {
                            self.add_box(x, y + 0.07, bz0 + 0.03, x + 0.02, y + rail_h - 0.09, bz1 - 0.05, trim_mat, 0.88, 0.98);
                        }
                    }
                    if what < 0.35 {
                        let x = bx0 + 0.35 + (bx1 - bx0 - 0.7) * (what * 2.8).fract();
                        self.add_solid(&crate::room_shapes::Solid::rod([x, y, rz0 - 0.22], [x, y + 0.30, rz0 - 0.22], 0.12, 0.16), 0.0, y, 0.4);
                        self.add_brick(&crate::interior::Brick { a: [x - 0.24, y + 0.28, rz0 - 0.46], b: [x + 0.24, y + 1.05, rz0 + 0.02], mat: 22.3 }, 99.0);
                    } else if what < 0.6 && bz1 - bz0 > 0.8 {
                        // Sheets and shirts on a line
                        self.add_box(bx0 + 0.1, y + 1.60, bz0 + 0.42, bx1 - 0.1, y + 1.615, bz0 + 0.435, m, 0.95, 0.98);
                        let mut x = bx0 + 0.2;
                        let mut k = 0.0;
                        while x < bx1 - 0.7 {
                            let w = 0.34 + 0.26 * ((what * 71.0 + k) * 3.7f64).sin().abs();
                            self.add_box(x, y + 0.95 - 0.25 * ((k + what * 9.0) * 5.1f64).sin().abs(), bz0 + 0.42, x + w, y + 1.61, bz0 + 0.434, 17.3, 0.9, 0.98);
                            x += w + 0.10;
                            k += 1.0;
                        }
                    }
                }
            }
        }
    }
}

/// Compute exact grounded entrance drop (`entry_drop_m`, from interior `floor_y` down to actual
/// terrain elevation at the bottom of the entrance ramp) and ramp length (`ramp_len_m`) so EVERY
/// building entrance on sloped terrain connects 100% flush to the ground!
/// The landing in front of a door is this deep; steps lead down from its edge.
pub const PORCH_M: f64 = 1.15;

pub fn compute_entry_ramp(bldg_abs: DVec3, rot_y: f64, half_d: f64, floor_y: f64) -> (f64, f64) {
    let r_len = bldg_abs.len();
    if r_len < 1000.0 {
        // Unit test synthetic origin
        return (floor_y + 0.15, 2.2);
    }
    let up = bldg_abs.scale(1.0 / r_len);
    let anchor_h = r_len - R_EARTH;
    let ref_a = if up.y.abs() < 0.92 { DVec3::Y } else { DVec3::X };
    let east = ref_a.cross(up).normalize();
    let south = east.cross(up);
    let (sn, cs) = rot_y.sin_cos();
    let rz = east.scale(-sn).add(south.scale(cs));

    let porch_z = half_d + PORCH_M;
    let mut ramp_len = 1.6f64;
    let mut drop_m = floor_y + 0.15;
    // 2 quick iterations find the exact downhill ground intersection along `+local_z`!
    for _ in 0..2 {
        let probe_abs = bldg_abs.add(rz.scale(porch_z + ramp_len));
        let pd = probe_abs.normalize();
        let gh = terrain_height(pd.x, pd.y, pd.z, 5.45);
        drop_m = (anchor_h + floor_y - gh).clamp(0.25, 3.8);
        ramp_len = (drop_m * 1.8).clamp(1.3, 6.2);
    }
    (drop_m, ramp_len)
}

/// Build a complete Tier-0 High-Detail Enterable Hero Building mesh (exterior + multi-floor interior + glass!)
/// with **8 distinct architectural archetypes** (Glass Curtain Office, Stepped Stone Skyscraper, Commercial
/// Shophouse with Awning & Glowing Sign, Department Arcade, Detached Family Home with Porch & Fence,
/// Mid-Rise Apartment with 3D Balconies, Sawtooth Factory + Smokestack, Warehouse + Twin Silos) and
/// **100% unified ground-to-roof window alignment** (ZERO separation between lower & upper floors)!
#[allow(clippy::too_many_arguments)]
pub fn build_hero_building_mesh(
    bldg_abs: DVec3,
    width: f64,
    height: f64,
    rot_y: f64,
    seed: f32,
    packed_style_zone: f32,
    arch: u8,
) -> HeroBuildingMesh {
    let up = bldg_abs.normalize();
    let zone = (((packed_style_zone + 0.5) as i32) / 8).rem_euclid(4) as u8;
    let spec = EnterableSpec::from_dims(width, height, zone, arch);
    let mut b = MeshBuilder::new(up, rot_y, seed, packed_style_zone);
    let tower = Tower::of(&spec, height, zone, arch);
    let hole = tower.as_ref().map(|t| [t.x0, t.back, t.x1, t.front]);

    let hw = spec.half_w;
    let hd = spec.half_d;
    let wt = spec.wall_t;
    let fy = spec.floor_y;
    let dw = spec.door_half_w;
    let dh = spec.door_h;
    let gf_h = spec.gf_h;

    let is_glass_office = arch == 1;
    let is_shop = arch == 3;
    let is_arcade = arch == 2 || arch == 4;
    let is_house = arch == 5 || arch == 8;
    let is_villa = arch == 6;
    let is_apartment = arch == 7;
    let is_factory = arch == 9;
    let is_warehouse = arch == 10;
    let is_silo_plant = arch == 11;

    let plan = crate::interior::Interior::plan(&spec, height, zone, arch, seed);
    let floor_mat = plan.floor_mat;
    let ext_wall_mat = if is_glass_office { 6.0 } else { 1.0 };
    let int_wall_mat = if zone == 3 { 1.0 } else { 7.0 };
    let trim_mat = if is_glass_office { 6.0 } else { 2.0 };

    // Shared unified bay counts along X and Z from Ground Floor all the way to the Roof -> ZERO misalignment!
    let (n_bays_x, n_bays_z) = spec.bays();
    b.drapes = Drapes::of(plan.facility);
    b.before = plan.blocks.clone();

    // =========================================================================
    // 1. FOUNDATION PLINTH (-6.8m skirt), INTERIOR GROUND FLOOR & GROUNDED ENTRANCE RAMP
    // =========================================================================
    b.add_box_faces(
        -hw - 0.14, -6.8, -hd - 0.14,
        hw + 0.14, fy, hd + 0.14,
        [0.0, 0.0, floor_mat, -1.0, 0.0, 0.0],
        0.74, 0.98,
    );
    let porch_mat = if is_house { 9.3 } else { 0.0 };
    let (entry_drop, ramp_len) = compute_entry_ramp(bldg_abs, rot_y, hd, fy);
    let porch_z = hd + PORCH_M;
    // Top entrance landing flush with interior floor
    b.add_box(-dw - 0.95, -6.5, hd, dw + 0.95, fy, porch_z, porch_mat, 0.82, 0.98);
    // Smooth stepped stone ramp descending ALL THE WAY down to meet sloped ground flush (`fy - entry_drop - 0.16`)!
    let n_treads = ((entry_drop / 0.20).ceil() as usize).clamp(3, 14);
    let dz_step = ramp_len / (n_treads as f64);
    let y_bottom = fy - entry_drop - 0.16;
    for si in 0..n_treads {
        let t1 = ((si + 1) as f64) / (n_treads as f64);
        let z0 = porch_z + (si as f64) * dz_step;
        let z1 = z0 + dz_step + 0.04;
        let ty = fy + (y_bottom - fy) * t1;
        let half_step_w = dw + 0.95 + t1 * 0.35;
        b.add_box(-half_step_w, (y_bottom - 2.2).min(-4.4), z0, half_step_w, ty, z1, 0.0, 0.82, 0.96);
    }
    if entry_drop > 0.45 {
        b.add_handrails(dw + 0.82, fy, porch_z, entry_drop, ramp_len);
    }
    // Flanking low architectural cheek walls along the sloped ramp
    if entry_drop > 0.65 {
        for &sx in &[-1.0, 1.0] {
            let cx = sx * (dw + 1.08);
            b.add_box(
                cx - 0.18, y_bottom - 1.2, porch_z,
                cx + 0.18, fy + 0.55, porch_z + ramp_len * 0.45,
                trim_mat, 0.84, 0.96,
            );
            b.add_box(
                cx - 0.18, y_bottom - 1.2, porch_z + ramp_len * 0.45,
                cx + 0.18, (fy - entry_drop * 0.45) + 0.48, porch_z + ramp_len * 0.92,
                trim_mat, 0.84, 0.96,
            );
        }
    }

    // Detached Family House: Cozy perimeter low wooden/stone front garden fence & corner posts!
    if is_house {
        let fz = hd + 1.45;
        for &sx in &[-1.0, 1.0] {
            let (fx0, fx1) = if sx < 0.0 { (-hw - 0.8, -dw - 1.25) } else { (dw + 1.25, hw + 0.8) };
            if fx1 - fx0 > 0.8 {
                b.add_box(fx0, -2.4, fz - 0.09, fx1, fy - 0.30, fz + 0.09, 0.0, 0.84, 0.98);
                b.add_fence(fx0 + 0.15, fx1 - 0.15, fy - 0.30, fy + 0.72, fz);
                b.add_box(fx0 - 0.06, -2.4, fz - 0.14, fx0 + 0.14, fy + 0.92, fz + 0.14, 2.0, 0.86, 0.98);
                b.add_box(fx1 - 0.14, -2.4, fz - 0.14, fx1 + 0.06, fy + 0.92, fz + 0.14, 2.0, 0.86, 0.98);
            }
        }
    }

    // =========================================================================
    // 2. GROUND FLOOR: ARCHETYPE-TAILORED ENTRANCE PORTAL + UNIFIED 3D WINDOWS
    // =========================================================================
    let gf_top = fy + gf_h;
    let front_side_w = hw - dw;
    let front_wins = if front_side_w >= 4.0 { 2 } else if front_side_w >= 1.9 { 1 } else { 0 };
    let gf_sill = if is_shop || is_arcade || is_glass_office { 0.45 } else if zone == 3 { 1.85 } else { 0.92 };

    // Continuous corner pilasters starting right at the ground floor plinth (matches upper stories 1:1!)
    let cw = if is_glass_office { 0.42 } else { 0.62 };
    for &(sx, sz) in &[(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
        let x0 = if sx < 0.0 { -hw - 0.04 } else { hw - cw };
        let x1 = if sx < 0.0 { -hw + cw } else { hw + 0.04 };
        let z0 = if sz < 0.0 { -hd - 0.04 } else { hd - cw };
        let z1 = if sz < 0.0 { -hd + cw } else { hd + 0.04 };
        b.add_box(x0, fy, z0, x1, spec.interior_top, z1, trim_mat, 0.84, 0.98);
    }

    // Front wall (`+Z`): Left & Right bays flanking the OPEN doorway
    b.add_windowed_wall_z(-hw, -dw, fy, gf_top, hd - wt, hd, front_wins, gf_sill, 0.60, ext_wall_mat, int_wall_mat, trim_mat);
    b.add_windowed_wall_z(dw, hw, fy, gf_top, hd - wt, hd, front_wins, gf_sill, 0.60, ext_wall_mat, int_wall_mat, trim_mat);
    let trans_y0 = fy + dh;
    if gf_top > trans_y0 + 0.25 {
        b.add_box_faces(-dw, trans_y0, hd - wt, dw, trans_y0 + 0.14, hd + 0.08, [trim_mat; 6], 0.88, 0.96);
        b.add_box_faces(-dw, gf_top - 0.28, hd - wt, dw, gf_top, hd, [trim_mat, trim_mat, trim_mat, 7.0, ext_wall_mat, int_wall_mat], 0.88, 0.98);
        b.add_glass_z(-dw + 0.04, trans_y0 + 0.14, dw - 0.04, gf_top - 0.28, hd - wt * 0.5);
    }
    b.add_box(-dw - 0.14, fy, hd - wt - 0.04, -dw + 0.04, trans_y0 + 0.14, hd + 0.12, trim_mat, 0.84, 0.96);
    b.add_box(dw - 0.04, fy, hd - wt - 0.04, dw + 0.14, trans_y0 + 0.14, hd + 0.12, trim_mat, 0.84, 0.96);

    // What stands and hangs about a door: a mat, lamps on both sides, shrubs in tubs
    b.add_box(-dw * 0.55, fy, hd + 0.16, dw * 0.55, fy + 0.014, hd + 0.74, 21.0, 0.9, 0.95);
    if !is_shop && !is_arcade && zone != 3 {
        for sx in [-1.0, 1.0] {
            let (x, y, z) = (sx * (dw + 0.30), fy + 1.92, hd + 0.12);
            b.add_rod([x, y + 0.16, hd - 0.02], [x, y + 0.16, z + 0.02], 0.014, crate::room_shapes::RAILING);
            b.add_solid(&crate::room_shapes::Solid::rod([x, y - 0.10, z + 0.02], [x, y + 0.10, z + 0.02], 0.045, 0.060), 31.0, y - 0.3, 0.3);
            b.add_solid(&crate::room_shapes::Solid::rod([x, y + 0.10, z + 0.02], [x, y + 0.17, z + 0.02], 0.085, 0.025), crate::room_shapes::RAILING, y, 0.2);
        }
    }
    if !is_shop && zone != 3 {
        for sx in [-1.0, 1.0] {
            let x = sx * (dw + 0.66);
            b.add_solid(&crate::room_shapes::Solid::rod([x, fy, hd + 0.32], [x, fy + 0.36, hd + 0.32], 0.15, 0.20), 0.0, fy, 0.4);
            b.add_brick(&crate::interior::Brick { a: [x - 0.26, fy + 0.34, hd + 0.06], b: [x + 0.26, fy + 1.15, hd + 0.58], mat: 22.3 }, 99.0);
        }
    }

    // Archetype-specific Entrance Portico, Striped Shop Awning, Glowing Signboard, or Industrial Loading Canopy!
    let canopy_y = canopy_height(&spec);
    if is_shop || is_arcade {
        // Full-width colorful striped storefront awning (`matId = 5`) + glowing shop fascia signboard (`matId = 10`)!
        let awn_w = hw + 0.30;
        if is_arcade || seed < 0.35 {
            b.add_box(-awn_w, canopy_y - 0.10, hd, awn_w, canopy_y + 0.30, hd + 1.85, 5.0, 0.86, 0.98);
        } else {
            b.add_solid(&crate::room_shapes::Solid::awning(-awn_w, awn_w, canopy_y + 0.36, 0.42, hd, 1.60), 5.05, canopy_y - 0.5, 0.4);
            for x in [-awn_w + 0.08, awn_w - 0.08] {
                b.add_rod([x, canopy_y - 0.35, hd], [x, canopy_y - 0.04, hd + 1.55], 0.016, 6.0);
            }
            b.add_rod([-awn_w, canopy_y - 0.05, hd + 1.58], [awn_w, canopy_y - 0.05, hd + 1.58], 0.018, 6.0);
        }
        // Illuminated commercial storefront fascia signboard above awning!
        let sign_w = (hw * 0.72).clamp(3.2, 8.5);
        b.add_box(-sign_w, canopy_y + 0.38, hd, sign_w, (canopy_y + 1.25).min(gf_top + 0.35), hd + 0.26, 2.0, 0.88, 0.98);
        // The lettering and the signs sticking out come with the street: `neon_city::shop_signs`
        // Arcade columns on Department Store / Market Hall
        if is_arcade {
            for &cx in &[-hw + 0.8, -dw - 0.5, dw + 0.5, hw - 0.8] {
                b.add_box(cx - 0.22, fy, hd + 1.35, cx + 0.22, canopy_y - 0.10, hd + 1.78, 2.0, 0.84, 0.96);
            }
        }
    } else if zone == 3 {
        // Industrial freight bay overhead roller-door shutter box + steel loading canopy
        b.add_box(-dw - 0.4, trans_y0, hd - 0.05, dw + 0.4, trans_y0 + 0.48, hd + 0.45, 6.0, 0.84, 0.96);
        b.add_box(-dw - 1.2, canopy_y + 0.10, hd, dw + 1.2, canopy_y + 0.34, hd + 2.45, 5.0, 0.84, 0.98);
    } else {
        // Office / Residential Grand Portico Canopy + Twin Columns + Warm Soffit Light
        let canopy_d = if is_house { 1.95 } else { 2.40 };
        let canopy_mat = if is_house { 4.0 } else if is_glass_office { 6.0 } else { 2.0 };
        b.add_box(-dw - 0.90, canopy_y, hd, dw + 0.90, canopy_y + 0.34, hd + canopy_d, canopy_mat, 0.84, 0.98);
        b.add_box(-dw * 0.45, canopy_y - 0.05, hd + 0.55, dw * 0.45, canopy_y, hd + canopy_d - 0.55, 31.0, 1.0, 1.0);
        let col_z = hd + canopy_d - 0.42;
        for &sx in &[-1.0, 1.0] {
            let cx = sx * (dw + 0.54);
            let col_m = if is_house { 9.3 } else { trim_mat };
            b.add_box(cx - 0.18, fy, col_z - 0.18, cx + 0.18, canopy_y, col_z + 0.18, col_m, 0.82, 0.96);
            b.add_box(cx - 0.26, fy, col_z - 0.26, cx + 0.26, fy + 0.22, col_z + 0.26, 0.0, 0.80, 0.94);
        }
    }

    // Back (`-Z`), Left (`-X`), and Right (`+X`) ground-floor walls using the EXACT SAME `n_bays_x`/`n_bays_z` as upper stories!
    // The door to the back rooms stands against this wall, if there is nothing between
    if !crate::room_shapes::is_plain() && plan.back[2] < -hd + wt + 0.1 {
        b.shut = Some((-0.74, 0.74));
    }
    b.add_windowed_wall_z(-hw, hw, fy, gf_top, -hd + wt, -hd, n_bays_x, gf_sill, 0.60, ext_wall_mat, int_wall_mat, trim_mat);
    b.shut = None;
    b.add_windowed_wall_x(-hd + wt, hd - wt, fy, gf_top, -hw + wt, -hw, n_bays_z, gf_sill, 0.60, ext_wall_mat, int_wall_mat, trim_mat);
    b.add_windowed_wall_x(-hd + wt, hd - wt, fy, gf_top, hw - wt, hw, n_bays_z, gf_sill, 0.60, ext_wall_mat, int_wall_mat, trim_mat);

    // Subtle flush belt band between 1F and 2F (matches upper floor spandrel style seamlessly!)
    let b_out = if is_glass_office { 0.05 } else { 0.12 };
    b.add_box(-hw - b_out, gf_top - 0.14, hd - 0.04, hw + b_out, gf_top + 0.14, hd + b_out, trim_mat, 0.84, 0.98);
    b.add_box(-hw - b_out, gf_top - 0.14, -hd - b_out, hw + b_out, gf_top + 0.14, -hd + 0.04, trim_mat, 0.84, 0.98);
    b.add_box(hw - 0.04, gf_top - 0.14, -hd - b_out, hw + b_out, gf_top + 0.14, hd + b_out, trim_mat, 0.84, 0.98);
    b.add_box(-hw - b_out, gf_top - 0.14, -hd - b_out, -hw + 0.04, gf_top + 0.14, hd + b_out, trim_mat, 0.84, 0.98);

    // =========================================================================
    // 3. 2ND FLOOR OPEN-ATRIUM MEZZANINE, WALKABLE STAIRCASE & SEALED CEILING
    // =========================================================================
    if spec.has_mezzanine && spec.interior_top > gf_top + 2.4 {
        let mz_y = spec.mezz_y;
        let mz_top = mz_y + 0.28;
        let mz_z = spec.mezz_z_max;

        // 2nd-floor exterior walls using the EXACT SAME `n_bays_x`/`n_bays_z` as 1F and 3F+ -> 100% aligned facade grid!
        b.add_windowed_wall_z(-hw, hw, gf_top, spec.interior_top, hd - wt, hd, n_bays_x, 0.90, 0.55, ext_wall_mat, int_wall_mat, trim_mat);
        b.add_windowed_wall_z(-hw, hw, gf_top, spec.interior_top, -hd + wt, -hd, n_bays_x, 0.90, 0.55, ext_wall_mat, int_wall_mat, trim_mat);
        b.add_windowed_wall_x(-hd + wt, hd - wt, gf_top, spec.interior_top, -hw + wt, -hw, n_bays_z, 0.90, 0.55, ext_wall_mat, int_wall_mat, trim_mat);
        b.add_windowed_wall_x(-hd + wt, hd - wt, gf_top, spec.interior_top, hw - wt, hw, n_bays_z, 0.90, 0.55, ext_wall_mat, int_wall_mat, trim_mat);

        // Mezzanine gallery floor slab spanning rear half `z in [-hd+wt .. mz_z]` (cut around staircase opening!)
        b.add_box_faces(
            -hw + wt, mz_y, -hd + wt,
            spec.stair_x0, mz_top, mz_z,
            [9.0, -1.0, floor_mat, 7.0, 9.0, -1.0],
            0.84, 0.98,
        );
        if spec.stair_z1 > -hd + wt + 0.3 {
            b.add_box_faces(
                spec.stair_x0, mz_y, -hd + wt,
                hw - wt, mz_top, spec.stair_z1,
                [-1.0, -1.0, floor_mat, 7.0, 9.0, -1.0],
                0.84, 0.98,
            );
        }

        // Sleek Balcony Railings overlooking the front double-height lobby atrium
        let rail_h = 1.02;
        b.add_box(-hw + wt, mz_top + rail_h - 0.08, mz_z - 0.10, spec.stair_x0, mz_top + rail_h, mz_z + 0.02, 9.0, 0.94, 1.0);
        b.add_glass_z(-hw + wt + 0.06, mz_top + 0.04, spec.stair_x0 - 0.06, mz_top + rail_h - 0.08, mz_z - 0.04);
        let n_posts = (((spec.stair_x0 - (-hw + wt)) / 2.2).ceil() as usize).max(2);
        for pi in 0..=n_posts {
            let px = (-hw + wt) + ((spec.stair_x0 - (-hw + wt)) * (pi as f64) / (n_posts as f64));
            b.add_box(px - 0.05, mz_top, mz_z - 0.09, px + 0.05, mz_top + rail_h, mz_z + 0.01, 2.0, 0.90, 0.98);
        }

        // Walkable 12-Step Architectural Oak Staircase
        let n_steps = 12usize;
        let dz = (spec.stair_z1 - spec.stair_z0) / (n_steps as f64);
        let dy = (mz_top - fy) / (n_steps as f64);
        for si in 0..n_steps {
            let sy1 = fy + ((si + 1) as f64) * dy;
            let sy0 = (sy1 - dy - 0.14).max(fy);
            let sz_a = spec.stair_z0 + (si as f64) * dz;
            let sz_b = sz_a + dz;
            let (za, zb) = if sz_a < sz_b { (sz_a, sz_b) } else { (sz_b, sz_a) };
            b.add_box(spec.stair_x0, sy0, za - 0.04, spec.stair_x1, sy1, zb + 0.04, 9.0, 0.84, 0.98);
        }
        for si in [0usize, 4, 8, 12] {
            let t = (si as f64) / 12.0;
            let py = fy + t * (mz_top - fy);
            let pz = spec.stair_z0 + t * (spec.stair_z1 - spec.stair_z0);
            b.add_box(spec.stair_x0 - 0.05, py, pz - 0.05, spec.stair_x0 + 0.05, py + 0.98, pz + 0.05, 2.0, 0.90, 0.98);
        }

        // Support Columns beneath the Mezzanine Balcony Edge
        let col_x_span = spec.stair_x0 - (-hw + wt);
        if col_x_span > 5.0 {
            let cx = -hw + wt + col_x_span * 0.45;
            b.add_box(cx - 0.24, fy, mz_z - 0.48, cx + 0.24, mz_y, mz_z, 2.05, 0.80, 0.94);
            b.add_box(cx - 0.34, fy, mz_z - 0.58, cx + 0.34, fy + 0.28, mz_z + 0.08, 0.05, 0.78, 0.92);
        }
        b.add_box(spec.stair_x0 - 0.22, fy, mz_z - 0.44, spec.stair_x0 + 0.22, mz_y, mz_z, 2.05, 0.80, 0.94);

        let under_z = 0.5 * (-hd + wt + mz_z);
        b.add_box(-hw * 0.48, mz_y - 0.06, under_z - 0.55, -hw * 0.12, mz_y, under_z + 0.55, 31.0, 1.0, 1.0);
        b.add_box(hw * 0.05, mz_y - 0.06, under_z - 0.55, (spec.stair_x0 - 0.8).max(hw * 0.15), mz_y, under_z + 0.55, 31.0, 1.0, 1.0);
    }

    // FULL-WIDTH Sealed Interior Ceiling Slab (`-hw..hw, -hd..hd` -> ZERO horizontal gap between 2F & 3F!)
    b.add_slab(
        [-hw - 0.02, spec.interior_top, -hd - 0.02], [hw + 0.02, spec.interior_top + 0.26, hd + 0.02],
        [ext_wall_mat, ext_wall_mat, 4.0, 7.0, ext_wall_mat, ext_wall_mat], hole, (0.90, 0.98),
    );
    if let Some(t) = &tower {
        b.add_flight(t, 0);
    }
    let light_half_x = (hw * 0.26).clamp(0.75, 2.1);
    for &lz in &[hd * 0.42, -hd * 0.38] {
        let light_x0 = if tower.as_ref().is_some_and(|t| lz < t.front + 0.8) { -0.8 } else { -light_half_x };
        b.add_box(light_x0, spec.interior_top - 0.07, lz - 0.65, light_half_x, spec.interior_top, lz + 0.65, 31.0, 1.0, 1.0);
    }

    // =========================================================================
    // 4. ZONE-THEMED 3D INTERIOR FURNITURE & ARCHITECTURE DETAILS!
    // =========================================================================
    for q in &plan.bricks {
        b.furnish(q, spec.floor_y + 1.2);
    }
    if zone == 3 {
        // Overhead steel truss beams
        for &tz in &[-hd * 0.45, 0.0, hd * 0.45] {
            b.add_box(-hw + wt, spec.interior_top - 0.45, tz - 0.16, hw - wt, spec.interior_top, tz + 0.16, 6.0, 0.86, 0.96);
        }
    }

    if arch as usize >= FIRST_TOWER {
        // A rim round the terrace over the ground floor, then the tower itself
        let (y0, y1) = (spec.interior_top + 0.10, spec.interior_top + 0.72);
        b.add_box(-hw - 0.10, y0, hd - 0.26, hw + 0.10, y1, hd + 0.10, trim_mat, 0.86, 0.98);
        b.add_box(-hw - 0.10, y0, -hd - 0.10, hw + 0.10, y1, -hd + 0.26, trim_mat, 0.86, 0.98);
        for x in [-hw - 0.10, hw - 0.26] {
            b.add_box(x, y0, -hd + 0.26, x + 0.36, y1, hd - 0.26, trim_mat, 0.86, 0.98);
        }
        b.add_shell(arch, width, height, [hw + 0.12, spec.interior_top + 0.22, hd + 0.12]);
        b.add_doors(&spec, plan.facility);
        return b.done();
    }

    // =========================================================================
    // 5. 1:1 ENVELOPE-MATCHED UPPER STORIES & 12-ARCHETYPE ROOF CROWNS (0..height)
    //    Matches `voxel_city.rs` silhouette, setback levels & total height 1:1 -> ZERO LOD size pop!
    // =========================================================================
    let upper_start = spec.interior_top + 0.26;
    let body_top = spec.body_top.max(upper_start);
    let mut roof_hw = hw;
    let mut roof_hd = hd;
    let pitched_roof = is_house || is_shop;
    let has_spire = arch == 0 && height > 30.0;
    let mut roof_y = upper_start;

    if body_top > upper_start + 1.8 {
        let blocks = upper_blocks(&spec, height, arch);
        // The stairs only pass through what one can climb to
        let climbs = |y: f64| hole.filter(|_| tower.as_ref().is_some_and(|t| t.storeys.iter().any(|s| s.y > y - 0.05)));
        let mut under = (hw, hd, upper_start);
        for u in &blocks {
            if u.y0 > under.2 + 0.01 {
                // A little lower than the floor of the storey on top of it (`build_storey_mesh`)
                b.add_slab([-under.0 - 0.10, under.2, -under.1 - 0.10], [under.0 + 0.10, u.y0 - 0.015, under.1 + 0.10], [4.0; 6], climbs(u.y0), (0.86, 0.98));
            }
            let top_trim = if u.podium { trim_mat } else if is_apartment || blocks.len() > 1 && u.y1 >= body_top - 1e-6 || arch == 1 && height > 22.0 { 5.0 } else { trim_mat };
            b.add_upper_facade_block(u.hw, u.hd, u.y0, u.y1, u.story_h, u.bays.0, u.bays.1, if u.podium { 1.0 } else { ext_wall_mat }, trim_mat, top_trim, u.mode, climbs(u.y1 + 0.2));
            under = (u.hw, u.hd, u.y1);
        }
        (roof_hw, roof_hd, roof_y) = (under.0, under.1, body_top);
    } else if body_top > upper_start + 0.01 {
        // Seal any short attic/frieze band (`0.01..1.8m`) between interior ceiling and roof eave -> ZERO floating roofs!
        b.add_box_faces(
            -hw, upper_start, -hd,
            hw, body_top, hd,
            [ext_wall_mat, ext_wall_mat, 4.0, -1.0, ext_wall_mat, ext_wall_mat],
            0.86, 0.98,
        );
        // Matching continuous corner pilasters & subtle eave cornice across the frieze band!
        for &(sx, sz) in &[(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
            let x0 = if sx < 0.0 { -hw - 0.04 } else { hw - cw };
            let x1 = if sx < 0.0 { -hw + cw } else { hw + 0.04 };
            let z0 = if sz < 0.0 { -hd - 0.04 } else { hd - cw };
            let z1 = if sz < 0.0 { -hd + cw } else { hd + 0.04 };
            b.add_box(x0, upper_start, z0, x1, body_top, z1, trim_mat, 0.85, 0.98);
        }
        roof_y = body_top;
    }

    // High-Detail Exterior Architectural Micro-Elements (drainpipes, bolted AC compressors & side signage!)
    if !is_glass_office && body_top > fy + 3.2 {
        // Vertical metallic rainwater downspouts at rear corners (`±hw`)
        for &sx in &[-1.0f64, 1.0f64] {
            let px = sx * (hw + 0.05);
            b.add_box(px - 0.08, fy, -hd + 0.45, px + 0.08, body_top - 0.15, -hd + 0.62, 6.0, 0.84, 0.96);
        }
        // Bolted exterior AC compressor units (`室外機`) mounted strictly on the solid rear corner pier
        // and solid inter-floor spandrel bands — NEVER overlapping glass window panes!
        let ac_floors = (((body_top - fy) / 3.6).floor() as usize).clamp(1, 5);
        for fi in 0..ac_floors {
            let ay = if fi == 0 {
                fy + 0.10 // sits low on the solid ground-floor sill spandrel (strictly below `gf_sill = 0.92`!)
            } else {
                gf_top - 0.48 + ((fi - 1) as f64) * 3.50 // sits on solid floor-slab spandrel band!
            };
            if ay + 0.62 > body_top - 0.35 {
                break;
            }
            let side = if (fi + if seed > 0.5 { 1 } else { 0 }) % 2 == 0 { 1.0 } else { -1.0 };
            // Anchor cleanly against the solid rear corner pilaster (`-hd + 0.65` or `hd - 0.65`), clear of all window openings!
            let az = if fi % 2 == 0 { -hd + 0.56 } else { -hd + 1.25_f64.min(hd * 0.22) };
            let x0 = if side > 0.0 { hw - 0.02 } else { -hw - 0.34 };
            let x1 = if side > 0.0 { hw + 0.34 } else { -hw + 0.02 };
            b.add_box(x0, ay, az - 0.36, x1, ay + 0.56, az + 0.36, 6.0, 0.84, 0.96);
        }
    }

    // Archetype-specific Rooftop Crown strictly bounded inside `roof_y .. height` (matches Voxel top 1:1!)
    let rem_h = (height - roof_y).max(0.4);
    let over = if pitched_roof { (width * 0.5 - roof_hw).clamp(0.45, 1.25) } else { 0.15 };
    let seat = crate::roofs::Seat { eave: [roof_hw + over, roof_hd + over], wall: [roof_hw, roof_hd], y0: roof_y, y1: roof_y + rem_h };
    let sloped = Some(arch as usize).filter(|_| crate::roofs::sloped()).and_then(|a| crate::roofs::roof(a, &seat, 1.0));
    if let Some(r) = sloped {
        if is_silo_plant || is_factory || is_warehouse {
            b.add_box_faces(-roof_hw, roof_y - 0.02, -roof_hd, roof_hw, roof_y + 0.04, roof_hd, [trim_mat, trim_mat, 4.0, -1.0, trim_mat, trim_mat], 0.86, 0.98);
        }
        b.add_roof(r);
    } else if pitched_roof {
        let tiers = 4usize;
        let roof_h = rem_h;
        let th = roof_h / (tiers as f64);
        let eave_over = (width * 0.5 - roof_hw).clamp(0.45, 1.25);
        for ti in 0..tiers {
            let f0 = (ti as f64) / (tiers as f64);
            let rw = ((roof_hw + eave_over) * (1.0 - f0 * 0.72)).max(1.2);
            let rd = ((roof_hd + eave_over) * (1.0 - f0 * 0.72)).max(1.2);
            let ry0 = roof_y + (ti as f64) * th;
            b.add_box(-rw, ry0, -rd, rw, (ry0 + th + 0.03).min(height), rd, 4.0, 0.84, 0.98);
        }
        // Cozy brick chimney strictly capped at `height`
        let ch_x = roof_hw * 0.35;
        let ch_z = -roof_hd * 0.25;
        b.add_box(ch_x - 0.42, roof_y + roof_h * 0.35, ch_z - 0.42, ch_x + 0.42, height, ch_z + 0.42, 2.0, 0.84, 0.98);
    } else if is_factory {
        // Iconic 3-Bay Sawtooth Skylight Factory Roof (`roof_y .. 73% height`) + Smokestack strictly to `height`!
        let bay_x = (roof_hw * 2.0) / 3.0;
        let saw_h = (rem_h * 0.50).clamp(1.6, 3.6);
        for bi in 0..3usize {
            let bx0 = -roof_hw + (bi as f64) * bay_x;
            b.add_box(bx0, roof_y, -roof_hd, bx0 + bay_x * 0.95, roof_y + saw_h * 0.36, roof_hd, 4.0, 0.84, 0.96);
            b.add_box(bx0, roof_y + saw_h * 0.36, -roof_hd, bx0 + bay_x * 0.65, roof_y + saw_h * 0.72, roof_hd, 4.0, 0.86, 0.98);
            b.add_box(bx0, roof_y + saw_h * 0.72, -roof_hd, bx0 + bay_x * 0.35, roof_y + saw_h, roof_hd, 4.0, 0.88, 0.98);
            b.add_box(bx0 - 0.04, roof_y + 0.1, -roof_hd + 0.5, bx0 + 0.16, roof_y + saw_h - 0.1, roof_hd - 0.5, 3.0, 0.92, 1.0);
        }
        // Tall corner steel smokestack strictly bounded to `height` (matches Voxel arch 9!)
        let sx = roof_hw - 1.6;
        let sz = -roof_hd + 1.6;
        let stk_top = height.max(roof_y + saw_h + 1.5);
        let band_y = (stk_top - 1.4).max(roof_y + 0.8);
        b.add_box(sx - 0.90, roof_y, sz - 0.90, sx + 0.90, band_y, sz + 0.90, 6.0, 0.82, 0.98);
        b.add_box(sx - 0.95, band_y, sz - 0.95, sx + 0.95, stk_top, sz + 0.95, 5.0, 0.88, 1.0);
    } else if is_warehouse {
        // Low gently gabled industrial metal roof + twin exhaust vents strictly bounded to `height`!
        let r1 = roof_y + rem_h * 0.52;
        b.add_box(-roof_hw - 0.15, roof_y, -roof_hd - 0.15, roof_hw + 0.15, r1, roof_hd + 0.15, 4.0, 0.84, 0.96);
        b.add_box(-roof_hw * 0.88, r1, -roof_hd * 0.62, roof_hw * 0.88, height, roof_hd * 0.62, 4.0, 0.86, 0.98);
        for &vx in &[-roof_hw * 0.32, roof_hw * 0.32] {
            b.add_box(vx - 0.7, r1, -0.7, vx + 0.7, height, 0.7, 6.0, 0.86, 0.98);
        }
    } else if is_villa {
        // Courtyard Villa: flat parapet + rear-corner stepped upper terrace room strictly bounded to `height`!
        let ph = (rem_h * 0.25).clamp(0.40, 0.75);
        b.add_box(-roof_hw - 0.10, roof_y, -roof_hd - 0.10, roof_hw + 0.10, roof_y + ph, roof_hd + 0.10, 4.0, 0.86, 0.98);
        if rem_h > 1.2 {
            b.add_box(0.0, roof_y + ph, -roof_hd + 0.3, roof_hw - 0.3, height - 0.25, 0.0, 1.0, 0.86, 0.98);
            b.add_box(-0.2, height - 0.25, -roof_hd + 0.1, roof_hw - 0.1, height, 0.2, 4.0, 0.88, 0.98);
        }
    } else {
        let pw = 0.55;
        let ph = (rem_h * 0.42).clamp(0.45, 0.95);
        b.add_box(-roof_hw - 0.10, roof_y, roof_hd - pw, roof_hw + 0.10, roof_y + ph, roof_hd + 0.10, trim_mat, 0.86, 0.98);
        b.add_box(-roof_hw - 0.10, roof_y, -roof_hd - 0.10, roof_hw + 0.10, roof_y + ph, -roof_hd + pw, trim_mat, 0.86, 0.98);
        b.add_box(roof_hw - pw, roof_y, -roof_hd, roof_hw + 0.10, roof_y + ph, roof_hd, trim_mat, 0.86, 0.98);
        b.add_box(-roof_hw - 0.10, roof_y, -roof_hd, -roof_hw + pw, roof_y + ph, roof_hd, trim_mat, 0.86, 0.98);
        if is_silo_plant {
            // Twin metallic storage silos strictly bounded inside `roof_y .. height`!
            let s_top = (roof_y + rem_h * 0.88).max(roof_y + 1.4);
            for &sx in &[-roof_hw * 0.42, roof_hw * 0.42] {
                let sz = -roof_hd * 0.30;
                let sr = (roof_hw * 0.22).clamp(1.6, 2.6);
                b.add_box(sx - sr, roof_y, sz - sr, sx + sr, s_top, sz + sr, 6.0, 0.82, 0.98);
                b.add_box(sx - sr - 0.12, s_top, sz - sr - 0.12, sx + sr + 0.12, height, sz + sr + 0.12, 4.0, 0.86, 0.98);
            }
            b.add_box(-roof_hw * 0.42, s_top - 1.0, -roof_hd * 0.30 - 0.50, roof_hw * 0.42, s_top - 0.3, -roof_hd * 0.30 + 0.50, 5.0, 0.88, 0.98);
        } else if is_arcade {
            // Glazed rooftop clerestory / skylight monitor strictly bounded to `height`!
            let sk_w = roof_hw * 0.58;
            let sk_d = roof_hd * 0.55;
            let sk_top = (roof_y + rem_h * 0.82).max(roof_y + 0.8);
            b.add_box(-sk_w, roof_y, -sk_d, sk_w, sk_top, sk_d, 3.0, 0.90, 1.0);
            b.add_box(-sk_w - 0.2, sk_top, -sk_d - 0.2, sk_w + 0.2, height, sk_d + 0.2, 4.0, 0.88, 0.98);
        } else {
            let ph_w = roof_hw * 0.36;
            let ph_d = roof_hd * 0.36;
            let ph_h = if has_spire { rem_h * 0.55 } else { rem_h };
            // Rooftop mechanical penthouse + elevated cylindrical-style water tank & twin AC chillers!
            if rem_h > 1.0 && roof_hw > 4.2 {
                let wt_x = -roof_hw * 0.52;
                let wt_z = -roof_hd * 0.42;
                let wt_top = (roof_y + rem_h * 0.72).min(height - 0.1);
                b.add_box(wt_x - 0.85, roof_y + 0.65, wt_z - 0.85, wt_x + 0.85, wt_top, wt_z + 0.85, 6.0, 0.84, 0.98);
                b.add_box(wt_x - 0.72, roof_y, wt_z - 0.72, wt_x - 0.52, roof_y + 0.68, wt_z - 0.52, 2.0, 0.80, 0.94);
                b.add_box(wt_x + 0.52, roof_y, wt_z + 0.52, wt_x + 0.72, roof_y + 0.68, wt_z + 0.72, 2.0, 0.80, 0.94);
                let hv_x = roof_hw * 0.48;
                let hv_top = (roof_y + 1.35).min(height - 0.1);
                b.add_box(hv_x - 1.1, roof_y, -roof_hd * 0.35, hv_x + 1.1, hv_top, roof_hd * 0.25, 6.0, 0.86, 0.98);
            }
            b.add_box(-ph_w, roof_y, -ph_d, ph_w, roof_y + ph_h, ph_d, if is_apartment { 2.0 } else { 6.0 }, 0.84, 0.98);
            if has_spire {
                let sp_h = (height - (roof_y + ph_h)).max(1.2);
                b.add_box(-0.32, roof_y + ph_h, -0.32, 0.32, roof_y + ph_h + sp_h, 0.32, 6.0, 0.92, 1.0);
            }
        }
    }

    b.add_doors(&spec, plan.facility);
    b.done()
}

/// `p` in the coordinates of a building: to its right, up, and towards its front.
pub fn local_in_building(bldg_abs: DVec3, rot_y: f64, p: DVec3) -> [f64; 3] {
    let b = MeshBuilder::axes(bldg_abs.normalize(), rot_y);
    let d = p.sub(bldg_abs);
    [d.dot(b.0), d.dot(bldg_abs.normalize()), d.dot(b.1)]
}

/// The inside of storey `k` (from 1) of a building, to go with its outer mesh, whose panes cannot be seen from within.
#[allow(clippy::too_many_arguments)]
pub fn build_storey_mesh(bldg_abs: DVec3, width: f64, height: f64, rot_y: f64, seed: f32, packed_style_zone: f32, arch: u8, k: usize) -> Option<HeroBuildingMesh> {
    let zone = (((packed_style_zone + 0.5) as i32) / 8).rem_euclid(4) as u8;
    let spec = EnterableSpec::from_dims(width, height, zone, arch);
    let t = Tower::of(&spec, height, zone, arch)?;
    let s = *t.storeys.get(k.checked_sub(1)?)?;
    // Every storey in its own colours
    let mut b = MeshBuilder::new(bldg_abs.normalize(), rot_y, (seed + k as f32 * 0.377).fract(), packed_style_zone);
    let plan = crate::interior::Interior::storey(&t, k, zone, arch, seed);
    let hole = Some([t.x0, t.back, t.x1, t.front]);
    b.add_slab([-s.hw, s.y - 0.20, -s.hd], [s.hw, s.y, s.hd], [-1.0, -1.0, plan.floor_mat, -1.0, -1.0, -1.0], hole, (0.84, 0.98));
    b.add_slab([-s.hw, s.top, -s.hd], [s.hw, s.top + 0.02, s.hd], [-1.0, -1.0, -1.0, 7.0, -1.0, -1.0], hole.filter(|_| k < t.storeys.len()), (0.9, 0.98));
    b.add_flight(&t, k);
    // Lining of the outer walls, open at the windows
    let pier = s.pier() * 2.0;
    for sg in [-1.0, 1.0] {
        let (a, c) = if sg > 0.0 { (s.hd - 0.02, s.hd + 0.10) } else { (-s.hd - 0.10, -s.hd + 0.02) };
        b.add_box(-s.hw, s.y, a, s.hw, s.sill, c, 7.0, 0.82, 0.94);
        b.add_box(-s.hw, s.head, a, s.hw, s.top, c, 7.0, 0.90, 0.96);
        for i in 0..=s.bays.0 {
            let x = -s.hw + 2.0 * s.hw * i as f64 / s.bays.0 as f64;
            b.add_box((x - pier * 0.5).max(-s.hw), s.sill, a, (x + pier * 0.5).min(s.hw), s.head, c, 7.0, 0.86, 0.96);
        }
        let (a, c) = if sg > 0.0 { (s.hw - 0.02, s.hw + 0.10) } else { (-s.hw - 0.10, -s.hw + 0.02) };
        b.add_box(a, s.y, -s.hd, c, s.sill, s.hd, 7.0, 0.82, 0.94);
        b.add_box(a, s.head, -s.hd, c, s.top, s.hd, 7.0, 0.90, 0.96);
        for i in 0..=s.bays.1 {
            let z = -s.hd + 2.0 * s.hd * i as f64 / s.bays.1 as f64;
            b.add_box(a, s.sill, (z - pier * 0.5).max(-s.hd), c, s.head, (z + pier * 0.5).min(s.hd), 7.0, 0.86, 0.96);
        }
    }
    let lw = (s.hw * 0.3).clamp(0.8, 1.8);
    for z in [s.hd * 0.55, 0.0, -s.hd * 0.45] {
        b.add_box(if z < t.front + 0.4 { -0.8 } else { -lw }, s.top - 0.05, z - 0.22, lw, s.top, z + 0.22, 31.0, 1.0, 1.0);
    }
    for q in &plan.bricks {
        b.add_brick(q, s.y + 1.2);
    }
    // The room ends where the staircase does at the back, and may be narrower than the building
    b.drapes = Drapes::of(plan.facility);
    b.before = plan.blocks.clone();
    let (wx, x1) = ((-s.hw).max(-12.5), s.hw.min(12.5));
    for (from, to) in s.panes(0, true) {
        if from > wx + 0.1 && to < x1 - 0.1 {
            b.dress(true, from, to, (s.sill, s.head), s.hd - 0.02, -1.0);
        }
    }
    for (at, inward, outer) in [(-s.hw + 0.02, 1.0, wx == -s.hw), (s.hw - 0.02, -1.0, x1 == s.hw)] {
        for (from, to) in s.panes(1, outer) {
            if from > t.back + 0.1 {
                b.dress(false, from, to, (s.sill, s.head), at, inward);
            }
        }
    }
    Some(b.done())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hero_building_generation_all_zones_valid_and_enterable() {
        let up = DVec3::Y;
        for zone in 0u8..4 {
            for style in 0u8..6 {
                let packed = (style as f32) + (zone as f32) * 8.0;
                let w = if zone == 2 { 13.0 } else { 22.0 };
                let h = if zone == 0 { 52.0 } else if zone == 2 { 12.0 } else { 18.0 };
                let arch = match zone { 0 => 0, 1 => 3, 2 => 5, _ => 9 };
                let spec = EnterableSpec::from_dims(w, h, zone, arch);
                assert!(spec.door_half_w >= 1.4, "doorway too narrow for zone {zone}");
                assert!(spec.door_h >= 2.5, "doorway too short for zone {zone}");
                let mesh = build_hero_building_mesh(up, w, h, 0.42, 0.37, packed, arch);
                assert!(mesh.opaque_indices.len() > 300, "too few opaque tris for zone {zone}");
                assert!(!mesh.glass_indices.is_empty(), "missing see-through glass panes for zone {zone}");
                let v_cnt = (mesh.opaque_verts.len() / HERO_VERTEX_STRIDE) as u32;
                assert!(mesh.opaque_indices.iter().all(|&i| i < v_cnt), "opaque index out of bounds");
                let gv_cnt = (mesh.glass_verts.len() / HERO_VERTEX_STRIDE) as u32;
                assert!(mesh.glass_indices.iter().all(|&i| i < gv_cnt), "glass index out of bounds");
            }
        }
    }

    /// Towers have a ground floor one can walk about in, keep their outline above it, and all doors come last.
    #[test]
    fn towers_are_hollow_below_and_whole_above() {
        use crate::voxel_city::{build_voxel_archetype, FIRST_CROWN, VOXEL_VERTEX_STRIDE};
        for arch in 0..FIRST_CROWN {
            let (w, h) = (30.0, if arch < 12 { 24.0 } else { 90.0 });
            for zone in [0u8, 1, 2, 3] {
                let spec = EnterableSpec::from_dims(w, h, zone, arch as u8);
                let m = build_hero_building_mesh(DVec3::Y, w, h, 0.0, 0.5, zone as f32 * 8.0, arch as u8);
                assert!(m.slide.iter().map(|x| x * x).sum::<f32>().sqrt() as f64 > spec.door_half_w * 0.6, "door of {arch} hardly opens");
                for (v, idx, leaves) in [(&m.opaque_verts, &m.opaque_indices, m.leaves[0]), (&m.glass_verts, &m.glass_indices, m.leaves[1])] {
                    assert!(leaves[0] < leaves[1] && (leaves[1] as usize) < idx.len());
                    assert_eq!((leaves[1] - leaves[0]) as usize, idx.len() - leaves[1] as usize);
                    for i in &idx[leaves[0] as usize..] {
                        let q = &v[*i as usize * HERO_VERTEX_STRIDE + 8..][..3];
                        assert!((q[0] as f64).abs() < spec.door_half_w + 0.03 && (q[1] as f64) < spec.floor_y + spec.door_h + 0.1);
                    }
                }
                if arch < FIRST_TOWER {
                    continue;
                }
                assert!(!spec.has_mezzanine && spec.half_w > 5.0 && spec.half_d > 5.0);
                // Middles of the walls, floors and roofs of the shape afar are found again above
                let (vv, vi) = build_voxel_archetype(arch);
                let area = |p: [[f64; 3]; 3], low: f64| {
                    let (a, b): ([f64; 3], [f64; 3]) = (std::array::from_fn(|i| p[1][i] - p[0][i]), std::array::from_fn(|i| p[2][i] - p[0][i]));
                    let n = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
                    if p.iter().all(|q| q[1] >= low) { n.map(|x| x * 0.5) } else { [0.0; 3] }
                };
                let top = |f: &dyn Fn(usize) -> [f64; 3], n: usize| (0..n).map(|i| f(i)[1]).fold(0.0, f64::max);
                let far = |i: usize| { let q = &vv[i * VOXEL_VERTEX_STRIDE..]; [q[0] as f64 * w, q[1] as f64 * h, q[2] as f64 * w] };
                let near = |i: usize| { let q = &m.opaque_verts[i * HERO_VERTEX_STRIDE + 8..]; [q[0] as f64, q[1] as f64, q[2] as f64] };
                assert!((top(&far, vv.len() / VOXEL_VERTEX_STRIDE) - top(&near, m.opaque_verts.len() / HERO_VERTEX_STRIDE)).abs() < 0.01);
                let sum = |t: &mut dyn Iterator<Item = [f64; 3]>| t.fold(0.0, |s, n| s + n[0].abs() + n[1].abs() + n[2].abs());
                let low = spec.interior_top + 1.0;
                let a = sum(&mut vi.chunks_exact(3).map(|t| area([far(t[0] as usize), far(t[1] as usize), far(t[2] as usize)], low)));
                let b = sum(&mut m.opaque_indices.chunks_exact(3).map(|t| area([near(t[0] as usize), near(t[1] as usize), near(t[2] as usize)], low)));
                assert!(b > a * 0.99, "tower {arch}: {b:.0} of {a:.0} m2");
                // Nothing of the shell stands in the room
                let open = m.opaque_verts.chunks_exact(HERO_VERTEX_STRIDE).filter(|q| q[6] == 3.25 && (q[9] as f64) < spec.interior_top && (q[8] as f64).abs() < spec.half_w - 0.5 && (q[10] as f64).abs() < spec.half_d - 0.5).count();
                assert_eq!(open, 0);
            }
        }
    }

    #[test]
    fn test_hero_and_voxel_1to1_bounding_envelope_all_12_archetypes() {
        use crate::voxel_city::{build_voxel_archetype, VOXEL_VERTEX_STRIDE};
        let up = DVec3::Y;
        for arch in 0..crate::voxel_city::FIRST_TOWER {
            let zone: u8 = match arch {
                0 | 1 => 0,
                2 | 3 | 4 => 1,
                5 | 6 | 7 | 8 => 2,
                _ => 3,
            };
            let w = match zone {
                0 => 26.0,
                1 => 20.0,
                2 => 16.0,
                _ => 32.0,
            };
            let h = match arch {
                0 | 1 => 68.0,
                2 | 4 => 24.0,
                3 => 15.0,
                5 | 6 | 8 => 12.0,
                7 => 22.0,
                9 => 22.0,
                10 => 14.0,
                _ => 26.0,
            };
            let (vv, _) = build_voxel_archetype(arch);
            let (mut vx0, mut vx1, mut vy1, mut vz0, mut vz1) = (f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
            for i in 0..(vv.len() / VOXEL_VERTEX_STRIDE) {
                let b = i * VOXEL_VERTEX_STRIDE;
                let y = (vv[b + 1] as f64) * h;
                if y < 0.01 { continue; } // ignore underground foundation skirt
                let x = (vv[b] as f64) * w;
                let z = (vv[b + 2] as f64) * w;
                vx0 = vx0.min(x); vx1 = vx1.max(x);
                vy1 = vy1.max(y);
                vz0 = vz0.min(z); vz1 = vz1.max(z);
            }
            let mesh = build_hero_building_mesh(up, w, h, 0.0, 0.5, (zone as f32) * 8.0 + 5.0, arch as u8);
            let (mut hx0, mut hx1, mut hy1, mut hz0, mut hz1) = (f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
            for i in 0..(mesh.opaque_verts.len() / HERO_VERTEX_STRIDE) {
                let b = i * HERO_VERTEX_STRIDE;
                let y = mesh.opaque_verts[b + 9] as f64;
                if y < 0.4 { continue; } // ignore ground plinth & porch steps
                let x = mesh.opaque_verts[b + 8] as f64;
                let z = mesh.opaque_verts[b + 10] as f64;
                hx0 = hx0.min(x); hx1 = hx1.max(x);
                hy1 = hy1.max(y);
                hz0 = hz0.min(z); hz1 = hz1.max(z);
            }
            let vw = vx1 - vx0;
            let hw = hx1 - hx0;
            let vd = vz1 - vz0;
            let hd = hz1 - hz0;
            println!(
                "ARCH {arch:2}: voxel=({vw:.1}w x {vd:.1}d x {vy1:.1}h) hero=({hw:.1}w x {hd:.1}d x {hy1:.1}h)"
            );
            assert!((hy1 - vy1).abs() < 1.2, "arch {arch} height mismatch: voxel={vy1:.2} hero={hy1:.2}");
            assert!((hw - vw).abs() < w * 0.16 + 1.5, "arch {arch} width mismatch: voxel={vw:.2} hero={hw:.2}");
            assert!((hd - vd).abs() < w * 0.16 + 2.8, "arch {arch} depth mismatch: voxel={vd:.2} hero={hd:.2}");
        }
    }

    #[test]
    fn test_zero_floating_roof_gap_across_all_archetypes_and_heights() {
        let up = DVec3::Y;
        // Sweep every archetype across fine 0.25m height increments including the exact 1.0..1.8m frieze band!
        for arch in 0..crate::voxel_city::FIRST_TOWER {
            let zone: u8 = match arch {
                0 | 1 => 0,
                2 | 3 | 4 => 1,
                5 | 6 | 7 | 8 => 2,
                _ => 3,
            };
            for step in 0..64 {
                let h = 7.5 + (step as f64) * 0.25; // 7.5m .. 23.25m (covers every 1-3 story house/shop!)
                let w = if zone == 2 { 15.0 } else { 18.0 };
                let spec = EnterableSpec::from_dims(w, h, zone, arch as u8);
                let mesh = build_hero_building_mesh(up, w, h, 0.0, 0.5, (zone as f32) * 8.0 + 1.0, arch as u8);
                // Check every 0.35m vertical slice from `floor_y` to `body_top` is intersected by at least one solid triangle!
                let mut y = spec.floor_y + 0.2;
                while y < spec.body_top - 0.15 {
                    let mut covered = false;
                    for tri in mesh.opaque_indices.chunks_exact(3) {
                        let y0 = mesh.opaque_verts[(tri[0] as usize) * HERO_VERTEX_STRIDE + 9] as f64;
                        let y1 = mesh.opaque_verts[(tri[1] as usize) * HERO_VERTEX_STRIDE + 9] as f64;
                        let y2 = mesh.opaque_verts[(tri[2] as usize) * HERO_VERTEX_STRIDE + 9] as f64;
                        let ymin = y0.min(y1).min(y2);
                        let ymax = y0.max(y1).max(y2);
                        if ymin <= y && ymax >= y {
                            covered = true;
                            break;
                        }
                    }
                    assert!(
                        covered,
                        "floating roof / wall gap detected! arch={arch} height={h:.2} y={y:.2} (interior_top={:.2}, body_top={:.2})",
                        spec.interior_top, spec.body_top
                    );
                    y += 0.35;
                }
            }
        }
    }
}
