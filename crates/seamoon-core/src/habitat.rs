//! Where people live and travel away from the towns of the Earth: walk-in houses, the ways between them, benches,
//! stalls, lifts and the berths of the passenger ships. Stations, settlements on the Moon and spaceports all describe
//! themselves as a [`Venue`]; `space_life` fills it with people.
//!
//! Coordinates are those of the structure: `x` right, `y` up, `z` ahead.

use crate::hero_building::EnterableSpec;
use crate::interior::{Facility, Interior};
use crate::habitat_shapes as shapes;
use crate::landmarks::LmBuilder;
use crate::math::DVec3;
use crate::signs::{Place, Sign};
use crate::structures::{mat, Structure, StructureGeo};

type Rgb = [f32; 3];

pub const NONE: u32 = u32::MAX;

/// Ground floor of a house: clear height, thickness of the walls, half the width of the door and its height.
pub const ROOM_H: f64 = 3.3;
/// What stands on top of it begins here.
pub const SHELL_H: f64 = 3.55;
const WALL: f64 = 0.25;
const FLOOR: f64 = 0.06;
const DOOR: f64 = 0.95;
const DOOR_H: f64 = 2.5;

#[derive(Clone, Debug)]
pub struct Node {
    pub p: [f64; 3],
    /// Out in the vacuum, where one wears a suit.
    pub open: bool,
    pub to: Vec<u32>,
}

/// A house one can walk into. Its own coordinates are those of [`Interior`]: `z` towards the street.
#[derive(Clone, Debug)]
pub struct House {
    pub p: [f64; 3],
    pub yaw: f64,
    pub hw: f64,
    pub hd: f64,
    pub what: Facility,
    pub seed: f32,
    /// In front of the door; `NONE` if there is no way to it.
    pub node: u32,
}

impl House {
    pub fn outside(&self, l: [f64; 3]) -> [f64; 3] {
        let d = self.turn((l[0], l[2]));
        [self.p[0] + d.0, self.p[1] + l[1], self.p[2] + d.1]
    }

    pub fn inside(&self, p: [f64; 3]) -> [f64; 3] {
        let (s, c) = self.yaw.sin_cos();
        let (x, z) = (p[0] - self.p[0], p[2] - self.p[2]);
        [x * c + z * s, p[1] - self.p[1], z * c - x * s]
    }

    pub fn turn(&self, d: (f64, f64)) -> (f64, f64) {
        let (s, c) = self.yaw.sin_cos();
        (d.0 * c - d.1 * s, d.0 * s + d.1 * c)
    }

    fn spec(&self) -> EnterableSpec {
        EnterableSpec {
            half_w: self.hw, half_d: self.hd, body_top: SHELL_H, wall_t: WALL, floor_y: FLOOR, door_half_w: DOOR, door_h: DOOR_H, gf_h: ROOM_H - FLOOR,
            has_mezzanine: false, mezz_y: ROOM_H, mezz_z_max: 0.0, interior_top: ROOM_H, stair_x0: 0.0, stair_x1: 0.0, stair_z0: 0.0, stair_z1: 0.0,
        }
    }

    pub fn plan(&self) -> Interior {
        Interior::fitted(self.what, None, &self.spec(), self.seed)
    }

    /// Is this place within the walls?
    pub fn holds(&self, p: [f64; 3], pad: f64) -> bool {
        let l = self.inside(p);
        l[0].abs() < self.hw + pad && l[2].abs() < self.hd + pad && l[1] > -0.8 && l[1] < ROOM_H + pad
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Pose {
    Sit,
    Stand,
    /// Looking at what a stall has to offer.
    Browse,
    /// Behind the stall or desk.
    Serve,
}

/// A place to spend some time at in the open.
#[derive(Clone, Copy, Debug)]
pub struct Perch {
    pub p: [f64; 3],
    pub face: (f64, f64),
    pub pose: Pose,
    pub node: u32,
    /// Waiting room of the passenger ships.
    pub gate: bool,
}

/// Where a passenger ship comes down, its tail with the ramp towards the building.
#[derive(Clone, Copy, Debug)]
pub struct Berth {
    pub p: [f64; 3],
    pub yaw: f64,
    /// Behind the ramp.
    pub node: u32,
}

/// Length of the ramp's foot and head behind the middle of the ship, and the height of the head.
pub const RAMP: (f64, f64, f64) = (4.9, 2.1, 1.75);
/// Where people line up for it.
pub const RAMP_LINE: f64 = 9.0;

impl Berth {
    /// From the ship's own coordinates.
    pub fn at(&self, l: [f64; 3]) -> [f64; 3] {
        let (s, c) = self.yaw.sin_cos();
        [self.p[0] + l[0] * c - l[2] * s, self.p[1] + l[1], self.p[2] + l[0] * s + l[2] * c]
    }
}

/// Cabin of a lift, or the way down to the underground: people go in and are gone.
#[derive(Clone, Copy, Debug)]
pub struct Stop {
    /// Inside.
    pub p: [f64; 3],
    pub node: u32,
    /// Stops of the same lift lead to each other. The underground is a lift with one stop.
    pub lift: u32,
}

#[derive(Clone, Default, Debug)]
pub struct Venue {
    pub nodes: Vec<Node>,
    pub houses: Vec<House>,
    pub perches: Vec<Perch>,
    pub berths: Vec<Berth>,
    pub stops: Vec<Stop>,
}

fn dist(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

impl Venue {
    pub fn node(&mut self, p: [f64; 3], open: bool) -> u32 {
        self.nodes.push(Node { p, open, to: Vec::new() });
        self.nodes.len() as u32 - 1
    }

    pub fn link(&mut self, a: u32, b: u32) {
        if a != b && !self.nodes[a as usize].to.contains(&b) {
            self.nodes[a as usize].to.push(b);
            self.nodes[b as usize].to.push(a);
        }
    }

    fn unlink(&mut self, a: u32, b: u32) {
        self.nodes[a as usize].to.retain(|&k| k != b);
        self.nodes[b as usize].to.retain(|&k| k != a);
    }

    /// A way along `pts`; where it starts or ends at a node that is there already, it joins it.
    pub fn street(&mut self, pts: &[[f64; 3]], open: bool) -> Vec<u32> {
        let mut ids = Vec::with_capacity(pts.len());
        for &p in pts {
            let known = self.nodes.iter().position(|n| dist(n.p, p) < 0.6);
            let id = known.map_or_else(|| self.node(p, open), |k| k as u32);
            if let Some(&last) = ids.last() {
                self.link(last, id);
            }
            ids.push(id);
        }
        ids
    }

    /// The closest point of any way within `reach`: a node there, made if need be.
    pub fn join(&mut self, p: [f64; 3], reach: f64) -> Option<u32> {
        let mut best: Option<(f64, u32, u32, f64)> = None;
        for (i, n) in self.nodes.iter().enumerate() {
            if (n.p[0] - p[0]).abs() > 600.0 || (n.p[2] - p[2]).abs() > 600.0 {
                continue;
            }
            for &k in n.to.iter().filter(|&&k| k as usize > i) {
                let q = self.nodes[k as usize].p;
                let d = [q[0] - n.p[0], q[1] - n.p[1], q[2] - n.p[2]];
                let l2 = d[0] * d[0] + d[2] * d[2];
                let t = (((p[0] - n.p[0]) * d[0] + (p[2] - n.p[2]) * d[2]) / l2.max(1e-9)).clamp(0.0, 1.0);
                let c = [n.p[0] + d[0] * t, n.p[1] + d[1] * t, n.p[2] + d[2] * t];
                let e = dist(c, p);
                if e < reach && best.is_none_or(|b| e < b.0) {
                    best = Some((e, i as u32, k, t));
                }
            }
        }
        let (_, a, b, t) = best?;
        let (pa, pb) = (self.nodes[a as usize].p, self.nodes[b as usize].p);
        let l = dist(pa, pb);
        if t * l < 0.5 {
            return Some(a);
        }
        if (1.0 - t) * l < 0.5 {
            return Some(b);
        }
        let open = self.nodes[a as usize].open && self.nodes[b as usize].open;
        let m = self.node(std::array::from_fn(|i| pa[i] + (pb[i] - pa[i]) * t), open);
        self.unlink(a, b);
        self.link(a, m);
        self.link(m, b);
        Some(m)
    }

    /// Does a way come within `r` of this place?
    pub fn passes(&self, x: f64, z: f64, r: f64) -> bool {
        self.nodes.iter().any(|n| {
            let (px, pz) = (x - n.p[0], z - n.p[2]);
            px * px + pz * pz < r * r || n.to.iter().any(|&k| {
                let q = self.nodes[k as usize].p;
                let (dx, dz) = (q[0] - n.p[0], q[2] - n.p[2]);
                // Most of them are nowhere near
                if px < dx.min(0.0) - r || px > dx.max(0.0) + r || pz < dz.min(0.0) - r || pz > dz.max(0.0) + r {
                    return false;
                }
                let t = ((px * dx + pz * dz) / (dx * dx + dz * dz).max(1e-9)).clamp(0.0, 1.0);
                (px - dx * t).hypot(pz - dz * t) < r
            })
        })
    }

    /// A node at `p` with a way to the nearest street.
    pub fn attach(&mut self, p: [f64; 3], reach: f64, open: bool) -> u32 {
        let Some(k) = self.join(p, reach) else { return NONE };
        let n = self.node(p, open);
        self.link(n, k);
        n
    }

    /// Give doors, benches, berths and lifts their way to the streets, take away the ways that something stands in, and what
    /// cannot be reached any more.
    pub fn settle(&mut self, ground: &dyn Fn([f64; 3]) -> Option<f64>, blocked: &dyn Fn([f64; 3]) -> bool, open: &dyn Fn([f64; 3]) -> bool) {
        for i in 0..self.houses.len() {
            let h = &self.houses[i];
            let p = h.outside([0.0, 0.0, h.hd + 0.9]);
            self.houses[i].node = self.attach(p, 30.0, open(p));
        }
        for i in 0..self.perches.len() {
            let q = self.perches[i];
            // Not through the back of the bench
            let k = if q.pose == Pose::Serve { -0.6 } else if q.pose == Pose::Sit { 0.75 } else { -0.5 };
            let p = [q.p[0] + q.face.0 * k, q.p[1], q.p[2] + q.face.1 * k];
            if q.pose == Pose::Serve {
                // Around the end of the counter
                let at = |f: f64, s: f64| [q.p[0] + q.face.0 * f - q.face.1 * s, q.p[1], q.p[2] + q.face.1 * f + q.face.0 * s];
                let corner = self.attach(at(2.2, 2.3), 14.0, open(p));
                if corner != NONE {
                    let (a, b) = (self.node(at(-0.6, 2.3), open(p)), self.node(p, open(p)));
                    self.link(corner, a);
                    self.link(a, b);
                    self.perches[i].node = b;
                }
                continue;
            }
            self.perches[i].node = self.attach(p, 14.0, open(p));
        }
        for i in 0..self.berths.len() {
            let p = self.berths[i].at([0.0, 0.0, -RAMP_LINE]);
            self.berths[i].node = self.attach(p, 60.0, open(p));
        }
        for n in &mut self.nodes {
            if let Some(y) = ground([n.p[0], n.p[1] + 0.6, n.p[2]]).filter(|y| (y - n.p[1]).abs() < 1.6) {
                n.p[1] = y;
            }
        }
        for a in 0..self.nodes.len() as u32 {
            for b in self.nodes[a as usize].to.clone() {
                if b < a {
                    continue;
                }
                let (p, q) = (self.nodes[a as usize].p, self.nodes[b as usize].p);
                let n = (dist(p, q) / 0.7).ceil().max(1.0) as i32;
                let bad = (0..=n).any(|i| {
                    let t = i as f64 / n as f64;
                    let c: [f64; 3] = std::array::from_fn(|k| p[k] + (q[k] - p[k]) * t);
                    blocked(c) || ground([c[0], c[1] + 0.3, c[2]]).is_none_or(|y| (y - c[1]).abs() > 0.45)
                });
                if bad {
                    self.unlink(a, b);
                }
            }
        }
        // The part that hangs together with most of it; lifts join storeys
        let mut group = vec![NONE; self.nodes.len()];
        let mut best = (0, NONE);
        for start in 0..self.nodes.len() {
            if group[start] != NONE {
                continue;
            }
            let (mut open, mut size) = (vec![start as u32], 0);
            group[start] = start as u32;
            while let Some(k) = open.pop() {
                size += 1;
                let here = self.stops.iter().filter(|s| s.node == k).map(|s| s.lift).collect::<Vec<_>>();
                let lifts = self.stops.iter().filter(|s| here.contains(&s.lift)).map(|s| s.node);
                for m in self.nodes[k as usize].to.iter().copied().chain(lifts) {
                    if m != NONE && group[m as usize] == NONE {
                        group[m as usize] = start as u32;
                        open.push(m);
                    }
                }
            }
            if size > best.0 {
                best = (size, start as u32);
            }
        }
        let keep = |n: u32| if n != NONE && group[n as usize] == best.1 { n } else { NONE };
        self.houses.iter_mut().for_each(|h| h.node = keep(h.node));
        self.perches.iter_mut().for_each(|h| h.node = keep(h.node));
        self.berths.iter_mut().for_each(|h| h.node = keep(h.node));
        self.stops.iter_mut().for_each(|h| h.node = keep(h.node));
        self.perches.retain(|p| p.node != NONE);
        self.stops.retain(|p| p.node != NONE);
    }
}

// ---------------------------------------------------------------------------------------------------------
// Building them
// ---------------------------------------------------------------------------------------------------------

const STEEL: Rgb = [0.42, 0.45, 0.50];
const PALE: Rgb = [0.66, 0.67, 0.68];
const WOOD: Rgb = [0.42, 0.27, 0.15];
const WARM: Rgb = [1.0, 0.80, 0.56];

/// Something under construction at a place of a structure, with walls that hold.
pub(crate) struct Plot<'a> {
    pub s: &'a Structure,
    pub g: &'a mut StructureGeo,
    pub p: DVec3,
    pub yaw: f64,
}

impl<'a> Plot<'a> {
    pub fn new(s: &'a Structure, g: &'a mut StructureGeo, p: [f64; 3], yaw: f64) -> Plot<'a> {
        Plot { s, g, p: DVec3::new(p[0], p[1], p[2]), yaw }
    }

    pub fn build<T>(&mut self, f: impl FnOnce(&mut LmBuilder<'_>) -> T) -> T {
        let mut lights = Vec::new();
        f(&mut self.s.at(self.g, &mut lights, self.p, self.yaw))
    }

    pub fn part(&mut self, x: (f64, f64), y: (f64, f64), z: (f64, f64), col: Rgb, m: f32) {
        self.build(|b| b.add_box(x.0, x.1, y.0, y.1, z.0, z.1, col, m));
    }

    pub fn at(&self, x: f64, y: f64, z: f64) -> [f64; 3] {
        let (s, c) = self.yaw.sin_cos();
        [self.p.x + x * c - z * s, self.p.y + y, self.p.z + x * s + z * c]
    }

    pub fn dir(&self, x: f64, z: f64) -> (f64, f64) {
        let (s, c) = self.yaw.sin_cos();
        (x * c - z * s, x * s + z * c)
    }

    pub fn solid(&mut self, x: (f64, f64), y: (f64, f64), z: (f64, f64)) {
        let c = self.at((x.0 + x.1) * 0.5, 0.0, (z.0 + z.1) * 0.5);
        self.g.add_solid(c[0], c[2], (x.1 - x.0) * 0.5, (z.1 - z.0) * 0.5, self.yaw, self.p.y + y.0, self.p.y + y.1);
    }

    pub fn wall(&mut self, x: (f64, f64), y: (f64, f64), z: (f64, f64), col: Rgb, m: f32) {
        self.part(x, y, z, col, m);
        self.solid(x, y, z);
    }

    /// Flat face looking along `n` (own axes), for linings.
    fn sheet(&mut self, q: [[f64; 3]; 4], n: [f64; 3], col: Rgb, m: f32) {
        self.build(|b| {
            let v = q.map(|p| b.pt(p[0], p[1], p[2]));
            let n = b.right.scale(n[0]).add(b.up.scale(n[1])).add(b.fwd.scale(n[2]));
            b.push_quad(v[0], v[1], v[2], v[3], n, col, m);
        });
    }

    pub fn perch(&mut self, x: f64, z: f64, face: (f64, f64), pose: Pose, gate: bool) {
        let (p, face) = (self.at(x, 0.0, z), self.dir(face.0, face.1));
        self.g.venue.perches.push(Perch { p, face, pose, node: NONE, gate });
    }

    /// Bench along `x` for `n`, looking towards `+z` or `-z`.
    pub fn bench(&mut self, x: f64, z: f64, n: i32, look: f64, gate: bool) {
        let w = n as f64 * 0.36;
        if shapes::plain() {
            self.part((x - w, x + w), (0.38, 0.48), (z - 0.24, z + 0.24), WOOD, mat::PAINT);
            self.part((x - w, x + w), (0.55, 0.92), (z - look * 0.27 - 0.03, z - look * 0.27 + 0.03), WOOD, mat::PAINT);
            for u in [x - w + 0.2, x + w - 0.2] {
                self.part((u - 0.04, u + 0.04), (0.0, 0.92), (z - 0.22, z + 0.22), STEEL, mat::PAINT);
            }
        } else {
            self.build(|b| shapes::bench(b, x, w, z, look, WOOD, STEEL.map(|c| c * 0.6)));
        }
        self.solid((x - w, x + w), (0.0, 0.92), (z - 0.26, z + 0.20));
        for i in 0..n {
            self.perch(x - w + 0.36 + 0.72 * i as f64, z + look * 0.05, (0.0, look), Pose::Sit, gate);
        }
    }

    /// Market stall with its keeper; customers come from `+z`.
    pub fn stall(&mut self, col: Rgb, goods: Rgb) {
        if shapes::plain() {
            self.part((-1.5, 1.5), (0.0, 0.85), (-0.45, 0.45), WOOD, mat::PAINT);
            self.part((-1.5, 1.5), (0.85, 1.12), (-0.40, 0.40), goods, mat::GOODS);
            for (x, z) in [(-1.45, -0.95), (1.45, -0.95), (-1.45, 0.75), (1.45, 0.75)] {
                self.part((x - 0.04, x + 0.04), (0.0, 2.45), (z - 0.04, z + 0.04), STEEL, mat::PAINT);
            }
            for i in 0..6 {
                let x = -1.65 + 0.55 * i as f64;
                self.part((x, x + 0.55), (2.45, 2.55), (-1.15, 1.0), if i % 2 == 0 { col } else { [0.82, 0.80, 0.74] }, mat::PAINT);
            }
            self.part((-0.12, 0.12), (2.2, 2.4), (-0.1, 0.1), WARM, mat::GLOW);
        } else {
            let salt = (self.p.x * 3.0 + self.p.z * 7.0).abs() as usize;
            self.build(|b| shapes::stall(b, col, WOOD, STEEL.map(|c| c * 0.6), salt));
        }
        self.solid((-1.5, 1.5), (0.0, 1.1), (-0.45, 0.45));
        self.perch(0.0, -0.85, (0.0, 1.0), Pose::Serve, false);
        for x in [-0.9, 0.5] {
            self.perch(x, 0.95, (0.0, -1.0), Pose::Browse, false);
        }
    }

    /// Walk-in ground floor, street on the side of `+z`. Its roof is at `SHELL_H`. `airlock`: a curtain keeps the air in.
    pub fn house(&mut self, hw: f64, hd: f64, what: Facility, seed: f32, wall: Rgb, m: f32, tongue: u8, airlock: bool) {
        let (t, h) = (WALL, ROOM_H);
        let lining = [[0.80, 0.77, 0.70], [0.70, 0.74, 0.74], [0.78, 0.70, 0.62], [0.74, 0.75, 0.80]][(seed * 40.0) as usize % 4];
        let floor = if matches!(what, Facility::Clinic | Facility::Market | Facility::Grocery | Facility::Gallery) { [0.62, 0.62, 0.60] } else { [0.40, 0.27, 0.17] };
        // Back and sides, then the front with its door and two windows
        self.wall((-hw, hw), (-0.6, h), (-hd, -hd + t), wall, m);
        for s in [-1.0, 1.0] {
            let x = if s < 0.0 { (-hw, -hw + t) } else { (hw - t, hw) };
            self.wall(x, (-0.6, h), (-hd + t, hd), wall, m);
            let (a, b) = (DOOR + 0.22, hw - t);
            let o = |u: f64, v: f64| if s < 0.0 { (-v, -u) } else { (u, v) };
            let z = (hd - t, hd);
            self.part(o(DOOR, a), (0.0, h), z, wall, m);
            self.part(o(b - 0.3, b), (0.0, h), z, wall, m);
            self.part(o(a, b), (-0.6, 0.62), z, wall, m);
            self.part(o(a, b), (2.55, h), z, wall, m);
            let n = ((b - 0.3 - a) / 2.6).ceil().max(1.0) as i32;
            for i in 1..n {
                let u = a + (b - 0.3 - a) * i as f64 / n as f64;
                self.part(o(u - 0.06, u + 0.06), (0.62, 2.55), z, wall, m);
            }
            let (x0, x1) = o(a, b - 0.3);
            for n in [1.0, -1.0] {
                self.sheet([[x0, 0.62, hd - 0.12], [x1, 0.62, hd - 0.12], [x1, 2.55, hd - 0.12], [x0, 2.55, hd - 0.12]], [0.0, 0.0, n], [0.55, 0.72, 0.78], mat::GLASS_PLAIN);
            }
            self.solid(o(DOOR, hw), (0.0, h), z);
            let x = s * (hw - t - 0.01);
            self.sheet([[x, 0.0, -hd], [x, 0.0, hd], [x, h, hd], [x, h, -hd]], [-s, 0.0, 0.0], lining, mat::ROOM);
        }
        self.part((-DOOR, DOOR), (DOOR_H, h), (hd - t, hd), wall, m);
        self.solid((-DOOR, DOOR), (DOOR_H, h), (hd - t, hd));
        let (x, z, zi) = (hw - 0.02, hd - 0.02, -hd + t + 0.01);
        self.sheet([[-x, 0.0, zi], [x, 0.0, zi], [x, h, zi], [-x, h, zi]], [0.0, 0.0, 1.0], lining, mat::ROOM);
        let q = |y: f64| [[-x, y, -z], [x, y, -z], [x, y, z], [-x, y, z]];
        self.sheet(q(FLOOR), [0.0, 1.0, 0.0], floor, mat::ROOM_FLOOR);
        self.sheet(q(h - 0.01), [0.0, -1.0, 0.0], [0.82, 0.80, 0.76], mat::ROOM);
        self.solid((-hw, hw), (-1.0, FLOOR), (-hd, hd));
        self.wall((-hw, hw), (h, SHELL_H), (-hd, hd), wall.map(|c| c * 0.8), m);
        for i in -1..=1 {
            let (u, v) = (i as f64 * hw.min(12.0) * 0.55, hd - hd.min(9.0));
            self.part((u - 0.7, u + 0.7), (h - 0.09, h - 0.02), (v - 0.16, v + 0.16), WARM, mat::GLOW);
        }
        let neon = self.s.neon;
        self.part((-DOOR - 0.5, DOOR + 0.5), (DOOR_H + 0.02, DOOR_H + 0.12), (hd, hd + 1.0), neon.map(|c| c * 0.35 + 0.1), mat::PAINT);
        if airlock {
            for n in [1.0, -1.0] {
                self.sheet([[-DOOR, 0.0, hd - 0.1], [DOOR, 0.0, hd - 0.1], [DOOR, DOOR_H, hd - 0.1], [-DOOR, DOOR_H, hd - 0.1]], [0.0, 0.0, n], [0.35, 0.85, 1.0], mat::GLASS_PLAIN);
            }
            for x in [-DOOR - 0.12, DOOR + 0.12] {
                self.part((x - 0.05, x + 0.05), (0.0, DOOR_H), (hd, hd + 0.08), [0.30, 0.90, 1.0], mat::GLOW);
            }
        }
        if what.hours().is_some() {
            let q = |k: f64| (seed as f64 * k).fract();
            let sign = Sign::new(what, Place::Fascia, tongue, false, [q(37.1), q(71.7), q(13.3)]);
            let tall = (1.7 * hw.min(6.0) / sign.chars()).min(0.62);
            let (id, look) = sign.code(true);
            self.build(|b| b.add_panel(0.0, hd + 0.06, 2.72, 2.72 + tall, b.fwd, tall * sign.chars() * 0.5, id, look));
        }
        self.g.venue.houses.push(House { p: [self.p.x, self.p.y, self.p.z], yaw: self.yaw, hw, hd, what, seed, node: NONE });
    }

    /// Booth of a lift or of the underground, open towards `+z`.
    pub fn booth(&mut self, lift: u32, col: Rgb) {
        for s in [-1.0, 1.0] {
            let x = if s < 0.0 { (-1.9, -1.7) } else { (1.7, 1.9) };
            self.wall(x, (0.0, 2.9), (-1.9, 1.6), col, mat::PAINT);
        }
        self.wall((-1.9, 1.9), (0.0, 2.9), (-1.9, -1.7), col, mat::PAINT);
        self.wall((-2.1, 2.1), (2.9, 3.2), (-2.1, 2.0), col.map(|c| c * 0.7), mat::PAINT);
        // Doors in the back, and a lamp
        self.part((-0.8, 0.8), (0.0, 2.2), (-1.7, -1.62), [0.10, 0.11, 0.13], mat::PAINT);
        self.part((-0.02, 0.02), (0.0, 2.2), (-1.63, -1.60), STEEL, mat::PAINT);
        self.part((-0.9, 0.9), (2.72, 2.84), (-0.4, 0.2), [0.90, 0.96, 1.0], mat::GLOW);
        self.part((-1.2, 1.2), (3.2, 3.9), (1.7, 1.8), [0.20, 0.75, 1.0], mat::GLOW);
        let p = self.at(0.0, 0.0, -1.0);
        let n = self.at(0.0, 0.0, 3.0);
        let node = self.g.venue.attach(n, 60.0, false);
        self.g.venue.stops.push(Stop { p, node, lift });
    }

    /// Where a passenger ship lands, its nose along `+z`.
    pub fn berth(&mut self, x: f64, z: f64) {
        let ground = self.p;
        let c = self.at(x, 0.0, z);
        self.p = DVec3::new(c[0], c[1], c[2]);
        let neon = self.s.neon;
        self.build(|b| {
            for i in 0..24 {
                let p = |i: i32, r: f64| { let a = i as f64 * std::f64::consts::TAU / 24.0; [r * a.sin(), 0.07, r * a.cos() + 1.5] };
                let q = [p(i, 14.2), p(i + 1, 14.2), p(i + 1, 14.8), p(i, 14.8)].map(|v| b.pt(v[0], v[1], v[2]));
                let up = b.up;
                b.push_quad(q[0], q[1], q[2], q[3], up, if i % 2 == 0 { neon } else { [0.9, 0.9, 0.86] }, if i % 2 == 0 { mat::GLOW } else { mat::PAINT });
            }
            // Way to the ramp
            for s in [-1.0, 1.0] {
                b.add_box(s * 1.5 - 0.08, s * 1.5 + 0.08, 0.02, 0.08, -RAMP_LINE, -RAMP.0, [1.0, 0.78, 0.20], mat::GLOW);
            }
        });
        self.g.venue.berths.push(Berth { p: c, yaw: self.yaw, node: NONE });
        self.p = ground;
    }

    /// Wall with tall windows: across `at`, along `run` (sideways if `x`), `h` high.
    fn glazed(&mut self, x: bool, at: (f64, f64), run: (f64, f64), h: f64) {
        let put = |s: &mut Self, r: (f64, f64), y: (f64, f64)| if x { s.part(r, y, at, PALE, mat::ROOM) } else { s.part(at, y, r, PALE, mat::ROOM) };
        let (a, b) = (1.0, h - 1.7);
        put(self, run, (0.0, a));
        put(self, run, (b, h));
        let n = ((run.1 - run.0) / 3.4).round().max(1.0);
        for i in 0..=n as i32 {
            let c = run.0 + 0.3 + (run.1 - run.0 - 0.6) * i as f64 / n;
            put(self, (c - 0.3, c + 0.3), (a, b));
        }
        let m = (at.0 + at.1) * 0.5;
        for n in [1.0, -1.0] {
            if x {
                self.sheet([[run.0, a, m], [run.1, a, m], [run.1, b, m], [run.0, b, m]], [0.0, 0.0, n], [0.50, 0.75, 0.90], mat::GLASS_PLAIN);
                self.solid(run, (0.0, h), at);
            } else {
                self.sheet([[m, a, run.0], [m, a, run.1], [m, b, run.1], [m, b, run.0]], [n, 0.0, 0.0], [0.50, 0.75, 0.90], mat::GLASS_PLAIN);
                self.solid(at, (0.0, h), run);
            }
        }
    }

    /// Departure hall of a settlement on the Moon: 36 m wide, the town behind it (`-z`), ships on both sides of it.
    pub fn hall(&mut self, tongue: u8, airlock: bool) {
        let (hw, hd, h, t) = (18.0, 13.0, 7.5, 0.4);
        let neon = self.s.neon;
        self.wall((-hw, hw), (-1.0, 0.10), (-hd, hd), [0.52, 0.53, 0.54], mat::ROOM_FLOOR);
        // Front and back with a wide gate in the back, gates on both sides
        for s in [-1.0, 1.0] {
            let z = |a: f64, b: f64| if s < 0.0 { (-b, -a) } else { (a, b) };
            if s < 0.0 {
                self.glazed(true, z(hd - t, hd), (-hw, -3.0), h);
                self.glazed(true, z(hd - t, hd), (3.0, hw), h);
                self.wall((-3.0, 3.0), (3.4, h), z(hd - t, hd), PALE, mat::ROOM);
            } else {
                // Window on the runway
                self.wall((-hw, hw), (0.0, 0.8), z(hd - t, hd), PALE, mat::ROOM);
                self.wall((-hw, hw), (h - 0.8, h), z(hd - t, hd), PALE, mat::ROOM);
                self.solid((-hw, hw), (0.8, h - 0.8), z(hd - t, hd));
                for i in 0..=8 {
                    let x = -hw + 0.2 + (2.0 * hw - 0.4) * i as f64 / 8.0;
                    self.part((x - 0.2, x + 0.2), (0.8, h - 0.8), z(hd - t, hd), PALE, mat::ROOM);
                }
                for n in [1.0, -1.0] {
                    self.sheet([[-hw, 0.8, hd - 0.2], [hw, 0.8, hd - 0.2], [hw, h - 0.8, hd - 0.2], [-hw, h - 0.8, hd - 0.2]], [0.0, 0.0, n], [0.50, 0.75, 0.90], mat::GLASS_PLAIN);
                }
            }
            let x = |a: f64, b: f64| if s < 0.0 { (-b, -a) } else { (a, b) };
            self.glazed(false, x(hw - t, hw), (-hd, -1.6), h);
            self.glazed(false, x(hw - t, hw), (1.6, hd), h);
            self.wall(x(hw - t, hw), (3.0, h), (-1.6, 1.6), PALE, mat::ROOM);
            if airlock {
                let u = s * (hw - 0.2);
                for n in [1.0, -1.0] {
                    self.sheet([[u, 0.0, -1.6], [u, 0.0, 1.6], [u, 3.0, 1.6], [u, 3.0, -1.6]], [n, 0.0, 0.0], [0.35, 0.85, 1.0], mat::GLASS_PLAIN);
                }
                for z in [-1.7, 1.7] {
                    self.part(x(hw - 0.5, hw + 0.1), (0.0, 3.0), (z - 0.06, z + 0.06), [0.30, 0.90, 1.0], mat::GLOW);
                }
            }
            // Number of the gate
            self.part(x(hw - 0.55, hw - t), (3.3, 4.3), (-1.4, 1.4), [1.0, 0.72, 0.20], mat::GLOW);
            // Desks where one checks in
            for i in 0..2 {
                let u = s * (7.0 + 4.0 * i as f64);
                if shapes::plain() {
                    self.part((u - 1.3, u + 1.3), (0.0, 1.1), (-9.6, -8.9), WOOD, mat::ROOM);
                    self.part((u - 0.35, u + 0.35), (1.1, 1.5), (-9.4, -9.3), [0.25, 0.75, 1.0], mat::GLOW);
                } else {
                    self.build(|b| shapes::desk(b, (u - 1.3, u + 1.3), (-9.6, -8.9), WOOD, neon));
                }
                self.solid((u - 1.3, u + 1.3), (0.0, 1.1), (-9.6, -8.9));
                self.part((u - 1.3, u + 1.3), (2.6, 3.1), (-12.5, -12.4), neon, mat::GLOW);
                self.perch(u, -10.3, (0.0, 1.0), Pose::Serve, false);
                self.perch(u, -8.2, (0.0, -1.0), Pose::Browse, true);
            }
            for i in 0..3 {
                self.bench(s * 8.5, 3.0 + 3.0 * i as f64, 6, 1.0, true);
            }
            if shapes::plain() {
                self.part((s * 15.6 - 0.4, s * 15.6 + 0.4), (0.0, 0.7), (9.6, 10.4), STEEL, mat::ROOM);
                self.part((s * 15.6 - 0.7, s * 15.6 + 0.7), (0.7, 2.3), (9.3, 10.7), [0.08, 0.30, 0.11], mat::ROOM);
            } else {
                self.build(|b| shapes::potted(b, s * 15.6, 10.0, 2.6, [0.62, 0.60, 0.56], [0.10, 0.34, 0.12], mat::ROOM));
            }
            self.solid((s * 15.6 - 0.5, s * 15.6 + 0.5), (0.0, 2.3), (9.5, 10.5));
        }
        self.wall((-hw - 0.6, hw + 0.6), (h, h + 0.5), (-hd - 0.6, hd + 0.6), PALE, mat::HULL);
        self.sheet([[-hw, h - 0.02, -hd], [hw, h - 0.02, -hd], [hw, h - 0.02, hd], [-hw, h - 0.02, hd]], [0.0, -1.0, 0.0], [0.70, 0.71, 0.73], mat::ROOM);
        for i in 0..4 {
            let x = -13.5 + 9.0 * i as f64;
            self.part((x - 0.25, x + 0.25), (h - 0.15, h - 0.04), (-hd + 1.5, hd - 1.5), [0.95, 0.97, 1.0], mat::GLOW);
        }
        // Board with the departures, and a globe
        self.part((-4.6, 4.6), (3.9, 6.6), (-hd + t, -hd + t + 0.2), [0.03, 0.04, 0.06], mat::PAINT);
        for i in 0..6 {
            let y = 6.1 - 0.4 * i as f64;
            for (a, b, c) in [(-4.2, -2.9, [1.0, 0.75, 0.25]), (-2.5, 1.3 - 0.4 * (i % 3) as f64, [0.95, 0.95, 0.90]), (2.6, 4.0, if i < 2 { [0.30, 1.0, 0.45] } else { [1.0, 0.75, 0.25] })] {
                self.part((a, b), (y, y + 0.2), (-hd + t + 0.2, -hd + t + 0.23), c, mat::GLOW);
            }
        }
        self.part((-hw - 0.62, hw + 0.62), (h + 0.1, h + 0.35), (hd + 0.55, hd + 0.65), neon, mat::GLOW);
        let name = Sign::new(Facility::Hotel, Place::Fascia, tongue, false, [0.3, 0.0, 0.6]);
        let (id, look) = name.code(true);
        self.build(|b| b.add_panel(0.0, -hd - 0.62, 3.7, 5.1, b.fwd.neg(), 0.7 * name.chars(), id, look));
        // Ways inside, and out to the ships
        let v = |p: &Self, x: f64, z: f64| p.at(x, 0.10, z);
        let inner = [v(self, 0.0, -hd - 3.0), v(self, 0.0, -hd + 1.5), v(self, 0.0, -6.0), v(self, 0.0, 0.0)];
        self.g.venue.street(&inner, false);
        self.g.venue.street(&[v(self, -14.0, -6.5), v(self, -6.0, -6.5), v(self, 0.0, -6.0), v(self, 6.0, -6.5), v(self, 14.0, -6.5)], false);
        self.g.venue.street(&[v(self, 0.0, 0.0), v(self, 0.0, 4.5), v(self, 0.0, 7.5), v(self, 0.0, 10.5)], false);
        for s in [-1.0, 1.0] {
            for z in [4.5, 7.5, 10.5] {
                self.g.venue.street(&[v(self, 0.0, z), v(self, s * 11.8, z)], false);
            }
            self.g.venue.street(&[v(self, 0.0, 0.0), v(self, s * (hw - 1.0), 0.0)], false);
            let a = self.g.venue.street(&[v(self, s * (hw - 1.0), 0.0)], false)[0];
            let o = self.g.venue.street(&[v(self, s * (hw + 0.4), 0.0), v(self, s * (hw + 6.0), -3.0), v(self, s * 46.0, -RAMP_LINE - 3.0)], airlock);
            self.g.venue.link(a, o[0]);
            self.berth(s * 46.0, 0.0);
        }
    }
}

/// What a house is, from a random number: homes, then every kind of trade.
pub(crate) fn trade(q: f64) -> Facility {
    use Facility::*;
    const L: [Facility; 20] = [Home, Home, Home, Home, Home, Home, Restaurant, Restaurant, Cafe, Cafe, Bar, Grocery, Market, Books, Clinic, Boutique, Salon, Office, Gym, School];
    L[((q * L.len() as f64) as usize).min(L.len() - 1)]
}

/// Furniture of a house as a mesh in the vertex format of the structures, relative to the middle of the structure.
pub fn furniture(s: &Structure, h: &House, plan: &Interior) -> (Vec<f32>, Vec<u32>) {
    let mut g = StructureGeo::default();
    let mut lot = Plot::new(s, &mut g, h.p, h.yaw);
    for (i, q) in plan.bricks.iter().enumerate() {
        let n = i + (h.seed * 977.0) as usize;
        if let Some(parts) = crate::room_things::parts(q) {
            for p in parts {
                let (col, m) = crate::interior::paint(p.mat, n);
                lot.build(|b| shapes::put(b, &p.solid, [0.0; 3], col, m));
            }
            continue;
        }
        let (col, m) = crate::interior::paint(q.mat, n);
        if let Some(s) = crate::room_shapes::solid(q).filter(|_| !shapes::plain()) {
            // Wares are printed on boxes; what is round has a colour of its own
            let (col, m) = match q.mat as i32 {
                16 => (shapes::food(n), mat::ROOM),
                12 => ([[0.80, 0.78, 0.72], [0.28, 0.42, 0.50], [0.62, 0.32, 0.20]][n % 3], mat::ROOM),
                15 => crate::interior::paint(11.0, n),
                _ => (col, m),
            };
            lot.build(|b| shapes::put(b, &s, [0.0; 3], col, m));
            continue;
        }
        lot.part((q.a[0], q.b[0]), (q.a[1], q.b[1]), (q.a[2], q.b[2]), col, m);
    }
    (g.verts, g.indices)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::structures::all_structures;

    /// Every station and every settlement can be lived in: shops and homes that can be reached, with room inside, and ships.
    #[test]
    fn venues_can_be_walked() {
        for s in all_structures() {
            let t0 = std::time::Instant::now();
            let g = s.build();
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            let v = &g.venue;
            let reached = v.houses.iter().filter(|h| h.node != NONE).count();
            let homes = v.houses.iter().filter(|h| h.what == Facility::Home).count();
            let links: usize = v.nodes.iter().map(|n| n.to.len()).sum::<usize>() / 2;
            println!(
                "VENUE {} {:?}: {} verts, {} nodes {links} links, houses {reached}/{} ({homes} homes), {} perches, berths {}/{}, {} stops, {ms:.0} ms",
                s.label(), s.form, g.verts.len() / 10, v.nodes.len(), v.houses.len(), v.perches.len(), v.berths.iter().filter(|b| b.node != NONE).count(), v.berths.len(), v.stops.len()
            );
            assert!(reached >= if s.region() == 4 { 2 } else { 12 } && reached * 10 >= v.houses.len() * 8, "{}: only {reached} of {} houses", s.label(), v.houses.len());
            assert!(v.berths.len() >= 2 && v.berths.iter().all(|b| b.node != NONE), "{}: a berth nobody gets to", s.label());
            assert!(v.perches.iter().any(|p| p.gate) && v.perches.len() > 20, "{}: {} perches", s.label(), v.perches.len());
            for h in v.houses.iter().take(30) {
                let p = h.plan();
                assert!(p.spots.len() > 2, "{}: {:?} {:.1}x{:.1} has {} places", s.label(), h.what, h.hw, h.hd, p.spots.len());
            }
        }
    }
}
