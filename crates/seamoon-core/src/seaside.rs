//! Works and sights on the shore: container ports, petrochemical plants, beach resorts and marine parks.
//!
//! Each belongs to a settlement and is tied to it by a road, in towns on the railway also by a line of its own.
//! They stand on reclaimed land: a level quay that starts where the beach is as high as its deck and reaches out
//! into the sea. Where it lies depends on nothing but the terrain and the settlements, so that the railway, the
//! street plan and every cell agree on it.

use crate::city_plan::{dir_to_tangent, road_neighbours};
use crate::shore;
use crate::landmarks::{self, LmBuilder};
use crate::noise::hash3a;
use crate::road_net::{tangent_to_dir, SettlementTier};
use crate::settlement::{cached, settlements_around, CityHubInfo};
use crate::terrain::terrain_height;
use crate::tiles::TileKey;
use std::f64::consts::TAU;

/// Height of the quays above the sea.
pub const DECK_M: f64 = 3.4;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SeaKind {
    /// Container terminal.
    Port,
    /// Refinery, tank farm and power station.
    Petro,
    /// Hotels, pools and a marina.
    Resort,
    /// Aquarium, big wheel and promenade.
    Park,
    /// Ships to the stations and the Moon. What stands on it is a structure of its own (`spaceport`).
    Space,
}

impl SeaKind {
    /// Half the length along the shore, and the depth out to sea.
    pub fn size(self) -> (f64, f64) {
        match self {
            SeaKind::Port => (112.0, 112.0),
            SeaKind::Petro => (118.0, 136.0),
            SeaKind::Resort => (92.0, 74.0),
            SeaKind::Park => (92.0, 92.0),
            SeaKind::Space => (112.0, 156.0),
        }
    }

    /// How far out the quay is level. Beyond that a beach slopes down into the water.
    pub fn level(self) -> f64 {
        if self == SeaKind::Resort { 44.0 } else { self.size().1 }
    }

    /// Height above the deck, `f` metres out.
    pub fn slope(self, f: f64) -> f64 {
        let (a, b) = (self.level(), self.size().1);
        if f <= a { 0.0 } else { (a - f) / (b - a) * (DECK_M + 0.7) }
    }

    /// Where people walk about: `(r0, r1, f0, f1)`, clear of everything that stands there.
    fn walks(self) -> &'static [(f64, f64, f64, f64)] {
        match self {
            SeaKind::Port => &[(-104.0, 104.0, 49.0, 55.0), (-94.0, 94.0, 91.0, 93.6), (-16.0, 16.0, 12.0, 30.0)],
            SeaKind::Petro => &[(-15.0, 18.0, 12.0, 44.0), (-108.0, -48.0, 67.5, 71.5), (-44.0, 44.0, 76.0, 80.0)],
            SeaKind::Resort => &[(-84.0, 84.0, 51.0, 52.5), (-84.0, 84.0, 57.0, 58.5), (-88.0, 88.0, 62.5, 66.0), (-30.0, 30.0, 28.5, 32.0), (-86.0, 86.0, 38.0, 39.5), (-1.7, 1.7, 45.0, 130.0)],
            SeaKind::Park => &[(-86.0, 86.0, 83.0, 87.5), (-14.0, 14.0, 12.0, 52.0), (-40.0, 20.0, 72.5, 78.0), (82.0, 88.0, 92.0, 150.0)],
            SeaKind::Space => &[(-60.0, 60.0, 34.0, 36.0)],
        }
    }

    /// Decks over open water: `(r, f, half width, half depth)`.
    pub fn piers(self) -> &'static [(f64, f64, f64, f64)] {
        match self {
            SeaKind::Port | SeaKind::Space => &[],
            SeaKind::Petro => &[(-7.0, 162.0, 3.0, 26.0), (-7.0, 186.0, 27.0, 4.0)],
            SeaKind::Resort => &[(0.0, 87.5, 2.6, 44.5), (0.0, 143.0, 13.0, 11.0)],
            SeaKind::Park => &[(86.0, 123.0, 4.5, 31.0)],
        }
    }

    /// How many are there at any time.

    pub fn crowd(self) -> i32 {
        match self {
            SeaKind::Port => 14,
            SeaKind::Petro => 12,
            SeaKind::Resort => 52,
            SeaKind::Park => 60,
            SeaKind::Space => 0,
        }
    }

    pub fn is_industry(self) -> bool {

        matches!(self, SeaKind::Port | SeaKind::Petro)
    }
}

/// One quay in its settlement's `(east, north)` frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SeaSite {
    pub kind: SeaKind,
    /// Middle of the landward edge, where the road comes in.
    pub x: f64,
    pub z: f64,
    /// Unit vector out to sea.
    pub out: (f64, f64),
    pub seed: f64,
}

impl SeaSite {
    /// `r` to the right when looking out to sea, `f` out from the landward edge.
    pub fn at(&self, r: f64, f: f64) -> (f64, f64) {
        (self.x + self.out.1 * r + self.out.0 * f, self.z - self.out.0 * r + self.out.1 * f)
    }

    /// Cars that stand here all day, nose out to sea: place `(x, z, height)` and colour.
    pub fn parked(&self) -> Vec<([f64; 3], [f32; 3])> {
        let rnd = |k: i32| hash3a(k, 5, 23, (self.seed * 1e6) as i32);
        let row = |n: i32, r: f64, step: f64, f: f64, k: i32| (0..n).map(move |i| (r + step * i as f64, f, k + i)).collect::<Vec<_>>();
        let cars = match self.kind {
            SeaKind::Port => row(9, -42.0, 2.8, 35.0, 30),
            SeaKind::Petro => row(6, 22.0, 2.9, 34.0, 30),
            SeaKind::Resort => row(8, -22.0, 2.8, 5.0, 30),
            SeaKind::Park => row(12, 48.0, 2.9, 5.0, 80),
            SeaKind::Space => {
                let mut v = Vec::new();
                for s in [-1.0, 1.0] {
                    for j in 0..2 {
                        for i in 0..14 {
                            if rnd(i + 20 * j + if s > 0.0 { 100 } else { 60 }) < 0.7 {
                                v.push((s * (24.0 + 3.0 * i as f64), 9.0 + 15.0 * j as f64, i + 20 * j + 200));
                            }
                        }
                    }
                }
                v
            }
        };
        cars.into_iter().map(|(r, f, k)| {
            let (x, z) = self.at(r, f);
            ([x, z, DECK_M + 0.02], PAINT[(rnd(k) * 5.99) as usize])
        }).collect()
    }

    /// `(r, f)` of a point.
    pub fn local(&self, x: f64, z: f64) -> (f64, f64) {
        let (dx, dz) = (x - self.x, z - self.z);
        (dx * self.out.1 - dz * self.out.0, dx * self.out.0 + dz * self.out.1)
    }

    /// Somebody who is here all day: place `(x, z, height)`, heading, and whether they are walking.
    pub fn stroller(&self, who: i32, t: f64) -> ([f64; 3], (f64, f64), bool) {
        let walks = self.kind.walks();
        let w = walks[who as usize % walks.len()];
        let h = |n: i32, k: i32| hash3a(who, n, k, (self.seed * 1e6) as i32 + 77);
        let turn = 46.0 + 30.0 * h(0, 9);
        let t = t / turn + h(0, 8);
        let n = t.floor();
        let point = |n: i32| {
            // Nobody hurries: the next place is never far
            let c = h(0, 1) + 0.13 * (n as f64 * 1.7 + 9.0 * h(0, 2)).sin();
            let along = w.1 - w.0 > w.3 - w.2;
            let (a, b) = (c.clamp(0.0, 1.0), h(n, 3));
            let (u, v) = if along { (a, b) } else { (b, a) };
            (w.0 + (w.1 - w.0) * u, w.2 + (w.3 - w.2) * v)
        };
        let (a, b) = (point(n as i32 - 1), point(n as i32));
        let (dr, df) = (b.0 - a.0, b.1 - a.1);
        let l = dr.hypot(df).max(1e-3);
        let u = (t - n) * turn / (l / 1.1).min(turn * 0.8);
        let (r, f) = (a.0 + dr * u.min(1.0), a.1 + df * u.min(1.0));
        let (x, z) = self.at(r, f);
        let dir = ((self.out.1 * dr + self.out.0 * df) / l, (self.out.1 * df - self.out.0 * dr) / l);
        ([x, z, DECK_M + if self.kind == SeaKind::Resort && r.abs() < 2.6 { 0.03 } else { self.kind.slope(f) + 0.03 }], dir, u < 1.0)
    }

    /// Distance from the edge of the quay, negative on it.

    pub fn dist(&self, x: f64, z: f64) -> f64 {
        let ((r, f), (hw, depth)) = (self.local(x, z), self.kind.size());
        let (a, b) = (r.abs() - hw, (f - depth * 0.5).abs() - depth * 0.5);
        if a > 0.0 && b > 0.0 { a.hypot(b) } else { a.max(b) }
    }
}

fn height(hub: &CityHubInfo, x: f64, z: f64, spacing: f64) -> f64 {
    let d = tangent_to_dir(hub.dir, hub.east, hub.north, x, z);
    terrain_height(d.x, d.y, d.z, spacing)
}

/// Farthest from the centre of town that a quay may lie.
fn reach_of(hub: &CityHubInfo) -> f64 {
    hub.radius * [2.4, 2.3, 1.9, 1.7][hub.tier as usize] + 300.0
}

/// The quays of a settlement. The first is the one the railway goes to.
pub fn sites_of(hub: &CityHubInfo) -> Vec<SeaSite> {
    if !hub.is_coastal() {
        return Vec::new();
    }
    cached!(2048, (u8, i32, i32), hub.id, Vec<SeaSite>, survey(hub))
}

/// Settlements with a spaceport. Few enough to be found on the map, and all by the sea.
pub const SPACEPORTS: &[(u8, i32, i32)] = &[
    (5, 1620, 2043), (3, 1916, 1068), (4, 1660, 115), (5, 1836, 1205), (0, 1771, 1188), (2, 1964, 1027), (2, 1749, 1629), (5, 1588, 323),
    (3, 100, 1357), (4, 1292, 1508), (4, 1668, 1636), (4, 467, 1685), (2, 43, 1140), (4, 292, 1907), (1, 1699, 1621), (5, 20, 692),
];

fn survey(hub: &CityHubInfo) -> Vec<SeaSite> {
    survey_for(hub, SPACEPORTS.contains(&hub.id))
}

fn survey_for(hub: &CityHubInfo, spaceport: bool) -> Vec<SeaSite> {
    let seed = hub.seed();
    let rnd = |k: i32| hash3a(k, 17, 61, seed);
    use SeaKind::*;
    let (first, second) = (if rnd(1) < 0.5 { Port } else { Petro }, if rnd(2) < 0.5 { Resort } else { Park });
    let mut wanted: Vec<SeaKind> = match hub.tier {
        SettlementTier::Village => if rnd(0) < 0.5 { vec![Resort] } else { vec![] },
        SettlementTier::Town => vec![if rnd(0) < 0.66 { second } else { first }],
        _ => vec![first, second],
    };
    if spaceport {
        wanted.push(Space);
    }
    if wanted.is_empty() {
        return Vec::new();
    }
    let reach = reach_of(hub);
    // Other towns keep their own shore, and the roads and railways to them their way
    let key = TileKey { face: hub.id.0, level: 11, ix: hub.id.1 as u32, iy: hub.id.2 as u32 };
    let place = |o: &CityHubInfo| dir_to_tangent(hub.dir, hub.east, hub.north, o.dir);
    let rivals: Vec<(f64, f64)> = settlements_around(key, 2)
        .iter()
        .filter(|o| o.id != hub.id)
        .map(|o| { let p = place(o); let l = p.0.hypot(p.1); let k = hub.radius / (hub.radius + o.radius) / l; (p.0 * k / l, p.1 * k / l) })
        .collect();
    let roads: Vec<(f64, f64)> = road_neighbours(hub).iter().map(|o| place(o)).collect();
    // Shores in sight of the town: `(cost, x, z, out)`
    let mut shores: Vec<(f64, f64, f64, (f64, f64))> = Vec::new();
    const RAYS: usize = 56;
    for i in 0..RAYS {
        let a = i as f64 * TAU / RAYS as f64;
        let (ux, uz) = (a.cos(), a.sin());
        let step = 55.0;
        let Some(k) = (4..(reach / step) as i32).find(|&k| height(hub, ux * k as f64 * step, uz * k as f64 * step, 45.0) < 0.0) else { continue };
        let (mut lo, mut hi) = ((k - 2) as f64 * step, k as f64 * step);
        if height(hub, ux * lo, uz * lo, 5.45) < DECK_M || height(hub, ux * hi, uz * hi, 5.45) > DECK_M {
            continue;
        }
        for _ in 0..7 {
            let m = (lo + hi) * 0.5;
            if height(hub, ux * m, uz * m, 5.45) > DECK_M { lo = m } else { hi = m }
        }
        let (x, z) = (ux * lo, uz * lo);
        // The lie of the whole shore, not of one cove
        let mut g = (0.0, 0.0);
        for j in 0..16 {
            let b = j as f64 * TAU / 16.0;
            let h = height(hub, x + b.cos() * 90.0, z + b.sin() * 90.0, 20.0).clamp(-14.0, 14.0);
            g = (g.0 - b.cos() * h, g.1 - b.sin() * h);
        }
        let l = g.0.hypot(g.1).max(1e-6);
        shores.push((lo, x, z, (g.0 / l, g.1 / l)));
    }
    shores.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut out: Vec<SeaSite> = Vec::new();
    for (n, &kind) in wanted.iter().enumerate() {
        let (hw, depth) = kind.size();
        let found = shores.iter().find_map(|&(_, x, z, o)| {
            [0.0f64, 0.3, -0.3].iter().find_map(|turn| {
                let (s, c) = turn.sin_cos();
                let site = SeaSite { kind, x, z, out: (o.0 * c - o.1 * s, o.0 * s + o.1 * c), seed: rnd(20 + n as i32) };
                let h = |r: f64, f: f64| { let p = site.at(r, f); height(hub, p.0, p.1, 5.45) };
                // Neither a hill to cut away nor the deep sea to fill in
                let level = [-0.95, -0.5, 0.0, 0.5, 0.95].iter().all(|u| {
                    [0.12, 0.4, 0.7, 1.0].iter().all(|v| (-48.0..if *v < 0.3 { 8.0 } else { 4.0 }).contains(&h(hw * u, depth * v)))
                });
                let open = [-0.7, 0.0, 0.7].iter().all(|u| h(hw * u, depth + 25.0) < -2.0 && h(hw * u * 1.3, depth + 170.0) < -2.0);
                let gate = [(0.0, -16.0), (0.0, -34.0), (-14.0, -24.0), (14.0, -24.0)].iter().all(|p| (2.0..13.0).contains(&h(p.0, p.1)));
                if !(level && open && gate) {
                    return None;
                }
                let free = rivals.iter().all(|r| x * r.0 + z * r.1 < 1.0 - 0.08)
                    && roads.iter().all(|r| {
                        let l = r.0.hypot(r.1);
                        let (along, off) = ((x * r.0 + z * r.1) / l, (x * r.1 - z * r.0).abs() / l);
                        along < 0.0 || off > 170.0 + 0.05 * l
                    })
                    && out.iter().all(|s| (s.x - x).hypot(s.z - z) > 520.0);
                free.then_some(site)
            })
        });
        out.extend(found);
    }
    out
}


// ---------------------------------------------------------------------------------------------------------
// What stands on them
// ---------------------------------------------------------------------------------------------------------

/// Solid block: `(r, f, half width, half depth, top above the deck)`.
pub type Block = (f64, f64, f64, f64, f64);

struct Yard<'a, 'b> {
    b: &'a mut LmBuilder<'b>,
    solid: Vec<Block>,
    /// Fewer small things, for phones.
    rough: bool,
    /// Built in detail by `shore`.
    fine: bool,
}

const WHITE: [f32; 3] = [0.92, 0.93, 0.92];
const STEEL: [f32; 3] = [0.46, 0.49, 0.53];
const GLASS: [f32; 3] = [0.16, 0.30, 0.40];
const WARM: [f32; 3] = [1.0, 0.86, 0.58];
const PAINT: [[f32; 3]; 6] = [[0.84, 0.22, 0.18], [0.16, 0.44, 0.76], [0.94, 0.72, 0.18], [0.18, 0.60, 0.42], [0.92, 0.93, 0.92], [0.92, 0.48, 0.20]];

impl Yard<'_, '_> {
    #[allow(clippy::too_many_arguments)]
    fn part(&mut self, r: (f64, f64), y: (f64, f64), f: (f64, f64), col: [f32; 3], glow: f32) {
        self.b.add_box(r.0, r.1, y.0, y.1, f.0, f.1, col, glow);
    }

    /// A part nobody can walk or drive through.
    fn wall(&mut self, r: (f64, f64), y: (f64, f64), f: (f64, f64), col: [f32; 3]) {
        self.part(r, y, f, col, 0.0);
        self.block(r, f, y.1);
    }

    fn block(&mut self, r: (f64, f64), f: (f64, f64), top: f64) {
        self.solid.push(((r.0 + r.1) * 0.5, (f.0 + f.1) * 0.5, (r.1 - r.0) * 0.5, (f.1 - f.0) * 0.5, top));
    }

    /// Build something around another origin.
    fn at(&mut self, r: f64, y: f64, f: f64, make: impl FnOnce(&mut LmBuilder<'_>)) {
        let home = self.b.origin;
        self.b.origin = self.b.pt(r, y, f);
        make(self.b);
        self.b.origin = home;
    }

    fn mast(&mut self, r: f64, f: f64, h: f64) {
        if self.fine {
            shore::mast(self.b, r, f, h);
            return self.b.push_light(r, h - 1.0, f, 1.0);
        }
        self.part((r - 0.2, r + 0.2), (0.0, h), (f - 0.2, f + 0.2), STEEL, 0.0);
        self.part((r - 1.4, r + 1.4), (h, h + 0.5), (f - 0.5, f + 0.5), [1.0, 0.94, 0.80], 1.0);
        self.b.push_light(r, h - 1.0, f, 1.0);
    }

    fn lamp(&mut self, r: f64, f: f64) {
        if self.fine {
            shore::lamp(self.b, r, f);
            return self.b.push_light(r, 4.2, f, 1.0);
        }
        self.part((r - 0.06, r + 0.06), (0.0, 4.4), (f - 0.06, f + 0.06), [0.24, 0.27, 0.30], 0.0);
        self.part((r - 0.28, r + 0.28), (4.4, 4.75), (f - 0.28, f + 0.28), WARM, 1.0);
        self.b.push_light(r, 4.2, f, 1.0);
    }

    /// Parked nose out to sea.
    fn car(&mut self, r: f64, f: f64, col: [f32; 3]) {
        if self.fine {
            // Drawn with the traffic, see `SeaSite::parked`
            return self.block((r - 0.9, r + 0.9), (f - 2.1, f + 2.1), 1.45);
        }
        self.part((r - 0.88, r + 0.88), (0.28, 0.92), (f - 2.1, f + 2.1), col, 0.0);
        self.part((r - 0.76, r + 0.76), (0.92, 1.45), (f - 1.2, f + 0.8), [0.10, 0.12, 0.15], 0.0);
        self.part((r - 0.92, r + 0.92), (0.0, 0.5), (f - 1.5, f - 0.9), [0.05, 0.05, 0.05], 0.0);
        self.part((r - 0.92, r + 0.92), (0.0, 0.5), (f + 0.9, f + 1.5), [0.05, 0.05, 0.05], 0.0);
        self.block((r - 0.9, r + 0.9), (f - 2.1, f + 2.1), 1.45);
    }

    /// Box lorry, coach or tanker.
    fn lorry(&mut self, r: f64, f: f64, col: [f32; 3], tank: bool) {
        if self.fine {
            shore::lorry(self.b, r, f, col, tank);
            return self.block((r - 1.25, r + 1.25), (f - 6.0, f + 5.7), 3.7);
        }
        self.part((r - 1.2, r + 1.2), (0.5, 2.9), (f + 3.6, f + 5.6), col, 0.0);
        self.part((r - 1.1, r + 1.1), (1.7, 2.6), (f + 5.6, f + 5.68), [0.08, 0.10, 0.13], 0.0);
        self.part((r - 1.1, r + 1.1), (0.7, 1.0), (f - 6.0, f + 3.6), [0.16, 0.17, 0.19], 0.0);
        if tank {
            self.part((r - 1.15, r + 1.15), (1.3, 2.9), (f - 5.9, f + 3.2), [0.80, 0.82, 0.84], 0.0);
            self.part((r - 0.75, r + 0.75), (1.0, 3.25), (f - 5.9, f + 3.2), [0.86, 0.87, 0.88], 0.0);
        } else {
            self.part((r - 1.22, r + 1.22), (1.0, 3.7), (f - 6.0, f + 3.2), if col == WHITE { PAINT[1] } else { WHITE }, 0.0);
        }
        for w in [-4.6, -3.2, 4.4] {
            self.part((r - 1.24, r + 1.24), (0.0, 0.95), (f + w - 0.48, f + w + 0.48), [0.05, 0.05, 0.05], 0.0);
        }
        self.block((r - 1.25, r + 1.25), (f - 6.0, f + 5.7), 3.7);
    }

    fn palm(&mut self, r: f64, f: f64, y: f64, h: f64, turn: f64) {
        if self.fine {
            return shore::palm(self.b, r, f, y, h, turn);
        }
        let lean = (turn.cos() * 0.7, turn.sin() * 0.7);
        self.b.add_strut([r, y - 0.4, f], [r + lean.0, y + h, f + lean.1], 0.17, [0.40, 0.31, 0.21], 0.0);
        let n = if self.rough { 5 } else { 8 };
        for i in 0..n {
            let a = turn + i as f64 * TAU / n as f64;
            let (s, c) = a.sin_cos();
            let (x, z) = (r + lean.0, f + lean.1);
            let mid = [x + c * 1.7, y + h + 0.55, z + s * 1.7];
            self.b.add_strut([x, y + h, z], mid, 0.24, [0.20, 0.40, 0.13], 0.0);
            self.b.add_strut(mid, [x + c * 3.3, y + h - 0.7, z + s * 3.3], 0.17, [0.16, 0.34, 0.10], 0.0);
        }
    }

    /// Building of glazed storeys; `balconies` on the side of the sea and of the land.
    fn floors(&mut self, r: (f64, f64), f: (f64, f64), n: usize, wall: [f32; 3], balconies: bool) {
        let h = 3.4;
        if self.fine {
            if balconies {
                shore::hotel(self.b, r, f, n.max(3), wall, f.0 < 10.0, (r.0.abs() * 3.0) as i32 + n as i32);
            } else {
                shore::offices(self.b, r, f, n, wall);
            }
            return self.block(r, f, n as f64 * h + 0.9);
        }
        self.part((r.0 + 0.3, r.1 - 0.3), (0.0, n as f64 * h), (f.0 + 0.3, f.1 - 0.3), GLASS, 0.0);
        for k in 0..=n {
            let y = k as f64 * h;
            let out = if balconies && k > 0 && k < n { 1.3 } else { 0.0 };
            self.part(r, (y, y + 0.9), (f.0 - out, f.1 + out), wall, 0.0);
            // Some rooms are lit
            if k < n {
                let w = r.1 - r.0;
                for i in 0..if self.rough { 1 } else { 3 } {
                    let q = hash3a(k as i32, i, (r.0 * 3.0) as i32, 5);
                    let a = r.0 + 1.0 + (w - 6.0) * q;
                    self.part((a, a + 3.4), (y + 0.9, y + h), (f.0 + 0.2, f.1 - 0.2), WARM, 0.5);
                }
            }
        }
        for a in [r.0, (r.0 + r.1) * 0.5 - 0.5, r.1 - 1.0] {
            self.part((a, a + 1.0), (0.0, n as f64 * h + 0.9), (f.0, f.1), wall, 0.0);
        }
        self.block(r, f, n as f64 * h + 0.9);
    }

    fn shed(&mut self, r: (f64, f64), f: (f64, f64), h: f64, wall: [f32; 3], roof: [f32; 3], doors: i32) {
        if self.fine {
            shore::transit_shed(self.b, r, f, h, wall, roof, doors);
            return self.block(r, f, h);
        }
        self.wall(r, (0.0, h), f, wall);
        let mid = (f.0 + f.1) * 0.5;
        for (k, w) in [1.0, 0.66, 0.33].iter().enumerate() {
            let d = (f.1 - f.0) * 0.5 * w + 0.4;
            self.part((r.0 - 0.4, r.1 + 0.4), (h + 0.8 * k as f64, h + 0.8 * (k + 1) as f64), (mid - d, mid + d), roof, 0.0);
        }
        let w = (r.1 - r.0) / doors as f64;
        for i in 0..doors {
            let c = r.0 + w * (i as f64 + 0.5);
            self.part((c - w * 0.3, c + w * 0.3), (0.0, h * 0.55), (f.1 - 0.1, f.1 + 0.12), [0.30, 0.34, 0.38], 0.0);
            self.part((c - 0.5, c + 0.5), (h * 0.66, h * 0.72), (f.1, f.1 + 0.5), WARM, 1.0);
        }
    }
}

/// Build a quay and everything on it. The origin of `b` is the middle of the landward edge at the height of the
/// deck, `fwd` leads out to sea; `foot` is the lowest ground beneath, relative to the deck.
pub(crate) fn emit(b: &mut LmBuilder<'_>, site: &SeaSite, foot: f64, rough: bool) -> Vec<Block> {
    let ((hw, depth), kind, seed) = (site.kind.size(), site.kind, site.seed);
    let mut y = Yard { b, solid: Vec::new(), rough, fine: !rough && !crate::room_shapes::is_plain() };
    let rnd = |k: i32| hash3a(k, 5, 23, (seed * 1e6) as i32);
    let level = site.kind.level();
    let pave = match kind {
        SeaKind::Port => [0.27, 0.28, 0.29],
        SeaKind::Petro => [0.42, 0.42, 0.40],
        SeaKind::Resort => [0.72, 0.66, 0.56],
        SeaKind::Park => [0.60, 0.56, 0.50],
        SeaKind::Space => [0.44, 0.45, 0.46],
    };
    y.part((-hw, hw), (foot - 1.0, -0.12), (-0.5, level), [0.47, 0.48, 0.47], 0.0);
    // The paving is laid in strips, so that the light of the lamps has corners to fall on
    let strips = if rough { 4 } else { 8 };
    let laid = if y.fine { shore::paving(y.b, !kind.is_industry()) } else { 0.0 };
    for i in 0..strips {
        for j in 0..strips / 2 {
            let (w, d) = (2.0 * hw / strips as f64, (level + 0.5) / (strips / 2) as f64);
            let (r, f) = (-hw + w * i as f64, -0.5 + d * j as f64);
            let v = 0.95 + 0.1 * hash3a(i, j, 7, 91) as f32;
            y.part((r, r + w), (-0.13, 0.0), (f, f + d), pave.map(|c| c * v), laid);
        }
    }
    // Kerb along the water, open at the gate
    let edge = if kind.is_industry() { [0.90, 0.74, 0.14] } else { [0.80, 0.78, 0.72] };
    for s in [-1.0, 1.0] {
        let r = s * (hw - 0.3);
        y.part((r - 0.3, r + 0.3), (0.0, 0.3), (0.0, level), edge, 0.0);
    }
    if level == depth {
        y.part((-hw, hw), (0.0, 0.3), (depth - 0.6, depth), edge, 0.0);
    }
    match kind {
        SeaKind::Port => port(&mut y, depth, seed, &rnd),
        SeaKind::Petro => petro(&mut y, depth, seed, &rnd),
        SeaKind::Resort => resort(&mut y, hw, level, depth, foot, &rnd),
        SeaKind::Park => park(&mut y, hw, depth, foot, &rnd),
        SeaKind::Space => space(&mut y, &rnd),
    }
    y.solid
}

fn gate(y: &mut Yard<'_, '_>) {
    if y.fine {
        shore::gate(y.b, PAINT[1]);
        for s in [-1.0, 1.0] {
            y.block((9.0 * s - 0.5, 9.0 * s + 0.5), (5.3, 9.3), 6.4);
            y.block((11.8 * s - 1.5, 11.8 * s + 1.5), (5.0, 9.0), 3.0);
        }
        return y.b.push_light(0.0, 6.0, 7.0, 1.0);
    }
    for s in [-1.0, 1.0] {
        let r = 9.0 * s;
        y.wall((r - 0.5, r + 0.5), (0.0, 6.4), (7.0, 8.0), WHITE);
        let c = 11.8 * s;
        y.wall((c - 1.5, c + 1.5), (0.0, 3.0), (5.0, 9.0), [0.80, 0.82, 0.80]);
        y.part((c - 1.56, c + 1.56), (1.2, 2.4), (5.6, 8.4), GLASS, 0.0);
    }
    y.part((-14.0, 14.0), (6.4, 7.4), (4.6, 10.0), PAINT[1], 0.0);
    y.part((-8.0, 8.0), (6.5, 7.2), (4.4, 4.6), [0.90, 0.96, 1.0], 1.0);
    y.b.push_light(0.0, 6.0, 7.0, 1.0);
}

/// Forecourt of a spaceport: cars, coaches and palms. The rest is up to `spaceport`.
fn space(y: &mut Yard<'_, '_>, rnd: &dyn Fn(i32) -> f64) {
    gate(y);
    for s in [-1.0, 1.0] {
        for row in 0..2 {
            for i in 0..14 {
                let (r, f) = (s * (24.0 + 3.0 * i as f64), 9.0 + 15.0 * row as f64);
                y.part((r - 1.55, r - 1.45), (0.0, 0.02), (f - 2.6, f + 2.6), WHITE, 0.0);
                if rnd(i + 20 * row + if s > 0.0 { 100 } else { 60 }) < 0.7 {
                    y.car(r, f, PAINT[(rnd(i + 20 * row + 200) * 6.0) as usize % 6]);
                }
            }
        }
        for i in 0..3 {
            y.lorry(s * (76.0 + 6.0 * i as f64), 17.0, if i % 2 == 0 { WHITE } else { PAINT[1] }, false);
        }
        for i in 0..5 {
            y.lamp(s * (20.0 + 18.0 * i as f64), 17.0);
        }
    }
}

fn port(y: &mut Yard<'_, '_>, depth: f64, seed: f64, rnd: &dyn Fn(i32) -> f64) {
    gate(y);
    for (i, r) in [-54.0, 54.0].into_iter().enumerate() {
        let f = depth - 14.0;
        y.at(r, 0.12 - 3.2, f, |b| landmarks::emit_container_port(b, seed + 0.31 * i as f64));
        for row in 0..4 {
            let z = f - 28.0 + 4.4 * row as f64;
            y.block((r - 38.0, r + 35.0), (z, z + 2.5), 5.4);
        }
        for c in [-19.0, 17.0] {
            for (a, z) in [(-6.2, -3.0), (6.2, -3.0), (-6.2, 11.5), (6.2, 11.5)] {
                y.block((r + c + a - 0.75, r + c + a + 0.75), (f + z - 0.75, f + z + 0.75), 26.0);
            }
        }
        // Now and then a berth is empty
        if i == 0 || rnd(3) < 0.7 {
            y.at(r - 2.0, -DECK_M, depth + 10.5, |b| landmarks::emit_cargo_ship(b, seed + i as f64 * 0.4));
        }
    }
    y.shed((-100.0, -46.0), (16.0, 42.0), 9.5, [0.70, 0.74, 0.76], [0.24, 0.40, 0.56], 5);
    y.shed((46.0, 100.0), (16.0, 42.0), 9.5, [0.76, 0.73, 0.66], [0.52, 0.28, 0.22], 5);
    y.floors((-40.0, -22.0), (14.0, 25.0), 4, [0.84, 0.84, 0.80], false);
    for i in 0..if y.rough { 3 } else { 7 } {
        y.lorry(20.0 + 3.8 * i as f64, 22.0, PAINT[(rnd(10 + i) * 5.99) as usize], false);
    }
    for i in 0..if y.rough { 4 } else { 9 } {
        y.car(-42.0 + 2.8 * i as f64, 35.0, PAINT[(rnd(30 + i) * 5.99) as usize]);
    }
    for (r, f) in [(-108.0, 46.0), (108.0, 46.0), (0.0, 58.0), (-108.0, 6.0), (108.0, 6.0)] {
        y.mast(r, f, 21.0);
    }
}

fn petro(y: &mut Yard<'_, '_>, depth: f64, seed: f64, rnd: &dyn Fn(i32) -> f64) {
    gate(y);
    for f in [38.0, 104.0] {
        y.at(-80.0, -0.45, f, |b| landmarks::emit_refinery_tanks(b, seed));
        y.block((-110.0, -92.0), (f - 21.0, f + 20.0), 13.0);
        y.block((-87.0, -69.0), (f - 21.0, f + 18.0), 13.0);
        y.block((-65.0, -53.0), (f - 18.0, f + 23.0), 15.0);
    }
    y.at(80.0, -0.55, 106.0, |b| landmarks::emit_smokestack_plant(b, seed));
    y.block((48.0, 112.0), (84.0, 128.0), 14.0);
    // Tank farm behind its bund
    for (i, (r, f)) in [(64.0, 24.0), (96.0, 24.0), (64.0, 57.0), (96.0, 57.0)].into_iter().enumerate() {
        let h = 11.0 + 3.0 * rnd(i as i32);
        y.block((r - 11.5, r + 11.5), (f - 11.5, f + 11.5), h);
        if y.fine {
            y.at(r, -0.5, f, |b| crate::works::tank(b, (0.0, 0.0), 13.0, h, i, [0.64, 0.64, 0.61]));
            y.b.add_frustum(r, f, h * 0.8, h * 0.88, 13.05, 13.05, 40, PAINT[i % 4].map(|c| c * 0.6), 0.0, false);
            continue;
        }
        let n = if y.rough { 10 } else { 18 };
        y.b.add_frustum(r, f, 0.0, h, 13.0, 13.0, n, WHITE, 0.0, false);
        y.b.add_frustum(r, f, h, h + 1.3, 13.0, 1.0, n, [0.80, 0.82, 0.82], 0.0, true);
        y.b.add_frustum(r, f, h * 0.8, h * 0.88, 13.08, 13.08, n, PAINT[i % 4], 0.0, false);
    }
    // Columns, furnace and pipe bridges of the refinery itself
    for (i, (r, f, h, q)) in [(-30.0, 62.0, 44.0, 2.6), (-22.0, 66.0, 36.0, 2.0), (-14.0, 61.0, 52.0, 2.3), (-4.0, 66.0, 30.0, 3.0), (6.0, 62.0, 40.0, 1.9), (-26.0, 100.0, 34.0, 2.6), (-12.0, 104.0, 46.0, 2.0)].into_iter().enumerate() {
        if y.fine {
            y.at(r, -0.5, f, |b| crate::works::column(b, (0.0, 0.0), q * 0.9, h));
            y.part((r - 0.3, r + 0.3), (h - 0.6, h + 0.3), (f - 0.3, f + 0.3), [1.0, 0.14, 0.10], 8.0);
            y.block((r - q, r + q), (f - q, f + q), h);
            continue;
        }
        y.b.add_frustum(r, f, 0.0, h, q, q * 0.86, 10, [0.74, 0.77, 0.79], 0.0, true);
        for k in 1..if y.rough { 3 } else { 5 } {
            let t = h * k as f64 / 5.0;
            y.b.add_frustum(r, f, t, t + 0.35, q + 1.0, q + 1.0, 8, STEEL, 0.0, true);
            if (i + k) % 2 == 0 {
                y.part((r - 0.3, r + 0.3), (t + 1.2, t + 1.7), (f - q - 1.0, f - q - 0.6), WARM, 1.0);
            }
        }
        y.part((r - 0.3, r + 0.3), (h, h + 0.9), (f - 0.3, f + 0.3), [1.0, 0.14, 0.10], 8.0);
        y.block((r - q, r + q), (f - q, f + q), h);
    }
    y.b.push_light(-16.0, 14.0, 58.0, 1.0);
    if y.fine {
        crate::works::furnaces(y.b, (14.0, 32.0), (58.0, 72.0));
        y.block((14.0, 32.0), (58.0, 72.0), 13.0);
    } else {
        y.wall((14.0, 32.0), (0.0, 13.0), (58.0, 72.0), [0.56, 0.38, 0.28]);
    }
    for r in [18.0, 28.0] {
        if y.fine { break }
        y.b.add_frustum(r, 65.0, 13.0, 31.0, 1.5, 1.1, 8, [0.62, 0.62, 0.60], 0.0, true);
    }
    for f in [82.0, 87.0] {
        if y.fine {
            for i in 0..6 {
                let r = -44.0 + 16.0 * i as f64;
                y.block((r - 0.3, r + 0.3), (f - 0.3, f + 0.3), 7.0);
            }
            continue;
        }
        for i in 0..6 {
            let r = -44.0 + 16.0 * i as f64;
            y.wall((r - 0.3, r + 0.3), (0.0, 7.0), (f - 0.3, f + 0.3), STEEL);
        }
    }
    for (k, c) in [[0.80, 0.82, 0.84], [0.72, 0.60, 0.24], [0.66, 0.26, 0.20], [0.80, 0.82, 0.84]].into_iter().enumerate() {
        let f = 82.4 + 1.3 * k as f64;
        if y.fine {
            let r = -8.7 + 1.0 * k as f64;
            crate::works::tube(y.b, [r, 1.9, 87.0], [r, 1.9, depth + 48.0], 0.28, 12, c.map(|v| v * 0.75), 0.0);
            crate::works::tube(y.b, [r, 1.9, 87.0], [r, 7.2, 87.0], 0.28, 12, c.map(|v| v * 0.75), 0.0);
            continue;
        }
        y.part((-46.0, 46.0), (7.0, 7.7), (f, f + 0.7), c, 0.0);
        y.part((-9.0 + 1.0 * k as f64, -8.4 + 1.0 * k as f64), (1.6, 2.2), (87.0, depth + 48.0), c, 0.0);
    }
    if y.fine {
        let feet: Vec<f64> = (0..6).map(|i| -44.0 + 16.0 * i as f64).collect();
        crate::works::pipe_bridge(y.b, (-46.0, 46.0), (82.0, 87.0), &feet, 6.4);
        // Sleepers under the lines that run out to the ship
        for i in 0..((depth + 48.0 - 90.0) / 6.0) as i32 {
            let f = 90.0 + 6.0 * i as f64;
            y.part((-9.4, -5.0), (0.0, 1.6), (f - 0.2, f + 0.2), [0.42, 0.41, 0.385], 0.0);
        }
    }
    // Jetty, far enough out for a tanker
    y.part((-10.0, -4.0), (-1.2, 0.0), (depth, depth + 52.0), [0.44, 0.45, 0.45], 0.0);
    y.part((-34.0, 20.0), (-1.2, 0.0), (depth + 46.0, depth + 54.0), [0.44, 0.45, 0.45], 0.0);
    for f in [14.0, 30.0, 50.0] {
        for r in [-9.4, -4.6] {
            y.part((r - 0.5, r + 0.5), (-24.0, -1.0), (depth + f - 0.5, depth + f + 0.5), [0.36, 0.37, 0.37], 0.0);
        }
    }
    for r in [-30.0, 16.0] {
        y.part((r - 0.7, r + 0.7), (-24.0, -1.0), (depth + 49.0, depth + 50.4), [0.36, 0.37, 0.37], 0.0);
    }
    for r in [-13.0, -7.0, -1.0] {
        y.b.add_strut([r, 0.0, depth + 50.0], [r, 9.0, depth + 50.5], 0.3, PAINT[0], 0.0);
        y.b.add_strut([r, 9.0, depth + 50.5], [r, 5.0, depth + 58.0], 0.24, PAINT[0], 0.0);
    }
    y.at(-7.0, -DECK_M, depth + 65.0, tanker);
    y.mast(-7.0, depth + 47.0, 14.0);
    y.floors((22.0, 40.0), (14.0, 26.0), 3, [0.80, 0.82, 0.82], false);
    for i in 0..if y.rough { 3 } else { 6 } {
        y.lorry(-38.0 + 4.0 * i as f64, 24.0, PAINT[(rnd(10 + i) * 5.99) as usize], true);
        y.car(22.0 + 2.9 * i as f64, 34.0, PAINT[(rnd(30 + i) * 5.99) as usize]);
    }
    for (r, f) in [(-40.0, 46.0), (44.0, 46.0), (40.0, 128.0), (-40.0, 128.0)] {
        y.mast(r, f, 19.0);
    }
}

/// Product tanker, 100 m, moored along `x`; water line at `y = 0`.
fn tanker(b: &mut LmBuilder<'_>) {
    if !crate::room_shapes::is_plain() {
        return shore::tanker(b);
    }
    let (red, hull, deck) = ([0.52, 0.12, 0.10], [0.10, 0.12, 0.15], [0.48, 0.20, 0.16]);
    b.add_box(-46.0, 40.0, -5.0, 1.0, -9.0, 9.0, red, 0.0);
    b.add_box(-46.0, 41.0, 1.0, 6.0, -9.3, 9.3, hull, 0.0);
    b.add_box(41.0, 48.0, -4.0, 6.8, -6.2, 6.2, hull, 0.0);
    b.add_box(48.0, 53.0, 0.0, 7.4, -2.8, 2.8, hull, 0.0);
    b.add_box(-45.5, 47.0, 5.9, 6.1, -8.8, 8.8, deck, 0.0);
    b.add_box(-44.0, -30.0, 6.0, 19.0, -8.0, 8.0, WHITE, 0.0);
    b.add_box(-36.0, -29.4, 15.6, 17.6, -9.6, 9.6, GLASS, 0.0);
    for y in [8.0, 11.0] {
        b.add_box(-43.0, -29.9, y, y + 0.9, -7.0, 7.0, WARM, 0.7);
    }
    b.add_box(-43.5, -39.0, 19.0, 25.0, -2.0, 2.0, PAINT[1], 0.0);
    for z in [-1.6, 0.0, 1.6] {
        b.add_box(-28.0, 40.0, 7.0, 7.5, z - 0.25, z + 0.25, [0.74, 0.76, 0.76], 0.0);
    }
    for x in [-18.0, 0.0, 18.0] {
        b.add_box(x - 0.4, x + 0.4, 7.3, 7.9, -8.4, 8.4, STEEL, 0.0);
        b.add_box(x + 7.6, x + 8.4, 6.0, 9.0, -6.0, 6.0, [0.62, 0.30, 0.22], 0.0);
    }
    b.push_light(-28.0, 14.0, 0.0, 1.0);
}

fn resort(y: &mut Yard<'_, '_>, hw: f64, level: f64, depth: f64, foot: f64, rnd: &dyn Fn(i32) -> f64) {
    // Sand sloping into the sea
    let sand = [0.86, 0.77, 0.58];
    let n = 10;
    let up = y.b.up;
    for i in 0..n {
        let w = 2.0 * hw / n as f64;
        let (r0, r1) = (-hw + w * i as f64, -hw + w * (i + 1) as f64);
        let v = (0.96 + 0.08 * hash3a(i, 4, 6, 9)) as f32;
        for (a, c) in [(level, (level + depth) * 0.5), ((level + depth) * 0.5, depth)] {
            let h = |f: f64| SeaKind::Resort.slope(f) + 0.03;
            let q = [y.b.pt(r0, h(a), a), y.b.pt(r1, h(a), a), y.b.pt(r1, h(c), c), y.b.pt(r0, h(c), c)];
            y.b.push_quad(q[0], q[1], q[2], q[3], up, sand.map(|q| q * v), 0.0);
        }
    }
    y.part((-hw, hw), (foot - 1.0, SeaKind::Resort.slope(depth) - 0.1), (level, depth), sand, 0.0);
    // Groynes hold it in place
    for s in [-1.0, 1.0] {
        let r = s * (hw + 1.5);
        y.part((r - 2.0, r + 2.0), (foot - 1.0, 0.5), (level - 4.0, depth + 14.0), [0.44, 0.43, 0.41], 0.0);
    }
    // Two hotels, terraced towards the sea
    let tall = 9 + (rnd(1) * 7.0) as usize;
    for (s, n) in [(-1.0, tall), (1.0, tall - 3)] {
        let r = |a: f64, b: f64| if s < 0.0 { (-b, -a) } else { (a, b) };
        let tint = if rnd(2) < 0.5 { WHITE } else { [0.93, 0.86, 0.76] };
        y.floors(r(34.0, 86.0), (8.0, 21.0), n, tint, true);
        y.floors(r(46.0, 78.0), (22.4, 29.0), n / 2, tint, true);
        // Porch and roof terrace
        if y.fine {
            y.b.push_light(60.0 * s, 5.0, 24.0, 1.0);
            y.b.push_light(60.0 * s, 4.0, 4.0, 1.0);
            continue;
        }
        y.part(r(50.0, 66.0), (3.6, 4.2), (1.5, 7.0), PAINT[1], 0.0);
        let top = n as f64 * 3.4 + 0.9;
        y.part(r(56.0, 64.0), (top, top + 3.2), (11.0, 18.0), [0.30, 0.34, 0.40], 0.0);
        y.part(r(52.0, 68.0), (top + 0.6, top + 2.2), (7.5, 7.8), [0.40, 0.90, 1.0], 1.0);
        y.b.push_light(60.0 * s, 5.0, 24.0, 1.0);
    }
    // Pools
    for (r, f) in [((-22.0, 6.0), (13.0, 24.0)), ((10.0, 22.0), (15.0, 24.0))] {
        if y.fine {
            shore::pool(y.b, r, f);
            continue;
        }
        y.part((r.0 - 0.8, r.1 + 0.8), (0.0, 0.16), (f.0 - 0.8, f.1 + 0.8), WHITE, 0.0);
        y.part(r, (0.0, 0.2), f, [0.10, 0.56, 0.66], 0.12);
    }
    for i in 0..if y.rough { 5 } else { 11 } {
        let r = -24.0 + 4.6 * i as f64;
        if y.fine {
            shore::lounger(y.b, r, 27.2, 0.05, PAINT[(i as usize * 5 + 1) % 6].map(|c| c * 0.65));
            continue;
        }
        y.part((r - 0.35, r + 0.35), (0.3, 0.45), (26.0, 27.9), WHITE, 0.0);
        y.part((r - 0.35, r + 0.35), (0.45, 0.95), (25.8, 26.1), WHITE, 0.0);
    }
    for i in 0..if y.rough { 8 } else { 18 } {
        let r = -hw + 6.0 + (2.0 * hw - 12.0) * i as f64 / if y.rough { 7.0 } else { 17.0 };
        if r.abs() > 6.0 {
            y.palm(r, 33.5 + 2.0 * rnd(50 + i), 0.0, 6.0 + 2.6 * rnd(70 + i), rnd(90 + i) * TAU);
        }
    }
    for i in 0..6 {
        y.lamp(-75.0 + 30.0 * i as f64, 40.0);
    }
    // Parasols
    for row in 0..if y.rough { 1 } else { 3 } {
        for i in 0..14 {
            let (r, f) = (-80.0 + 12.0 * i as f64 + 3.0 * rnd(i * 7 + row), level + 4.5 + 6.0 * row as f64);
            if r.abs() < 6.0 {
                continue;
            }
            let h = SeaKind::Resort.slope(f);
            if y.fine {
                shore::parasol(y.b, r, f, h, PAINT[((i + row * 2) % 6) as usize]);
                continue;
            }
            y.part((r - 0.05, r + 0.05), (h, h + 2.2), (f - 0.05, f + 0.05), WHITE, 0.0);
            y.b.add_frustum(r, f, h + 2.0, h + 2.6, 1.6, 0.1, 8, PAINT[((i + row * 2) % 6) as usize], 0.0, true);
            for a in [-1.0, 1.0] {
                y.part((r + a - 0.32, r + a + 0.32), (h + 0.15, h + 0.4), (f - 0.9, f + 0.9), [0.90, 0.88, 0.80], 0.0);
            }
        }
    }
    // Pier with a restaurant and boats
    let end = depth + 58.0;
    if y.fine {
        shore::pier(y.b, (-2.6, 2.6), (level - 1.0, end), true);
        shore::pier(y.b, (-13.0, 13.0), (end, end + 22.0), false);
    } else {
        y.part((-2.6, 2.6), (-0.5, 0.02), (level - 1.0, end), [0.56, 0.42, 0.29], 0.0);
        y.part((-13.0, 13.0), (-0.5, 0.02), (end, end + 22.0), [0.56, 0.42, 0.29], 0.0);
    }
    for k in 0..8 {
        let f = depth - 6.0 + 11.5 * k as f64;
        let w = if f > end { 12.0 } else { 2.2 };
        for r in if y.fine { &[][..] } else { &[-1.0, 1.0][..] } {
            let r = r * w;
            y.part((r - 0.25, r + 0.25), (-16.0, 0.9), (f - 0.25, f + 0.25), [0.40, 0.31, 0.23], 0.0);
        }
        if k % 2 == 0 && f < end {
            y.lamp(2.2, f + 4.0);
        }
    }
    if y.fine {
        shore::sea_house(y.b, (0.0, end + 13.0));
        y.block((-8.7, 8.7), (end + 7.3, end + 18.7), 4.2);
        y.b.push_light(0.0, 3.0, end + 5.0, 1.0);
    } else {
        y.wall((-9.0, 9.0), (0.0, 4.2), (end + 7.0, end + 19.0), [0.90, 0.88, 0.82]);
        y.part((-9.1, 9.1), (0.8, 3.2), (end + 8.0, end + 18.0), [1.0, 0.84, 0.55], 0.6);
        y.b.add_frustum(0.0, end + 13.0, 4.2, 8.4, 14.5, 1.0, 4, [0.72, 0.30, 0.22], 0.0, true);
    }
    for i in 0..if y.rough { 3 } else { 8 } {
        let s = if i % 2 == 0 { 1.0 } else { -1.0 };
        let (r, f) = (s * 8.4, depth + 8.0 + 12.0 * (i / 2) as f64);
        y.at(r, -DECK_M, f, |b| yacht(b, s, PAINT[(i as usize * 5 + 1) % 6]));
    }
    for i in 0..if y.rough { 4 } else { 8 } {
        y.car(-22.0 + 2.8 * i as f64, 5.0, PAINT[(rnd(30 + i) * 5.99) as usize]);
    }
    y.solid.retain(|s| s.1 > 7.2 || s.0.abs() > 5.5);
}

/// Moored at right angles to the pier, its bow on side `s`.
fn yacht(b: &mut LmBuilder<'_>, s: f64, trim: [f32; 3]) {
    if !crate::room_shapes::is_plain() {
        return shore::yacht(b, s, trim);
    }
    let x = |a: f64, c: f64| if s > 0.0 { (a, c) } else { (-c, -a) };
    let (p, q, r) = (x(-4.5, 3.0), x(3.0, 5.2), x(-2.6, 1.4));
    b.add_box(p.0, p.1, -0.5, 1.0, -1.5, 1.5, WHITE, 0.0);
    b.add_box(q.0, q.1, -0.2, 1.1, -0.8, 0.8, WHITE, 0.0);
    b.add_box(p.0, p.1, 0.7, 0.85, -1.55, 1.55, trim, 0.0);
    b.add_box(r.0, r.1, 1.0, 1.8, -1.0, 1.0, GLASS, 0.0);
    b.add_box(s * 1.4 - 0.07, s * 1.4 + 0.07, 1.0, 12.5, -0.07, 0.07, STEEL, 0.0);
    b.add_box((s * 1.4).min(-s * 3.8), (s * 1.4).max(-s * 3.8), 2.4, 2.75, -0.16, 0.16, trim, 0.0);
}

fn park(y: &mut Yard<'_, '_>, hw: f64, depth: f64, foot: f64, rnd: &dyn Fn(i32) -> f64) {
    // Entrance
    if y.fine {
        shore::park_gate(y.b);
        for s in [-1.0, 1.0] {
            y.block((s * 10.0 - 1.4, s * 10.0 + 1.4), (6.6, 9.4), 11.0);
            y.block((s * 17.0 - 5.0, s * 17.0 + 5.0), (6.0, 10.0), 3.6);
        }
    }
    for s in if y.fine { &[][..] } else { &[-1.0f64, 1.0][..] } {
        y.b.add_frustum(s * 10.0, 8.0, 0.0, 11.0, 1.6, 1.2, 8, PAINT[1], 0.0, true);
        y.b.add_sphere(s * 10.0, 12.0, 8.0, 1.7, 5, 8, [1.0, 0.86, 0.40], 0.8);
        y.block((s * 10.0 - 1.4, s * 10.0 + 1.4), (6.6, 9.4), 11.0);
        y.wall((s * 17.0 - 5.0, s * 17.0 + 5.0), (0.0, 3.6), (6.0, 10.0), WHITE);
        y.part((s * 17.0 - 5.6, s * 17.0 + 5.6), (3.6, 4.1), (5.0, 11.0), PAINT[0], 0.0);
    }
    if !y.fine {
        y.part((-10.0, 10.0), (8.0, 10.4), (7.6, 8.4), PAINT[0], 0.0);
        y.part((-8.6, 8.6), (8.5, 9.9), (7.45, 7.6), [1.0, 0.95, 0.80], 1.0);
    }
    // Big wheel
    y.at(-58.0, -0.95, 58.0, landmarks::emit_ferris_wheel);
    y.block((-69.0, -47.0), (51.0, 65.0), 2.6);
    // Aquarium: a drum of glass under a roof like a wave
    let (ar, af, n) = (52.0, 56.0, if y.rough { 12 } else { 24 });
    if y.fine {
        shore::aquarium(y.b, (ar, af));
    } else {
    y.b.add_frustum(ar, af, 0.0, 1.4, 25.0, 25.0, n, [0.80, 0.82, 0.84], 0.0, true);
    y.b.add_frustum(ar, af, 1.4, 10.0, 23.6, 23.6, n, [0.10, 0.44, 0.62], 0.25, false);
    y.b.add_frustum(ar, af, 10.0, 11.2, 26.5, 25.0, n, WHITE, 0.0, true);
    y.b.add_frustum(ar, af, 11.2, 17.0, 17.0, 11.0, n, [0.22, 0.52, 0.68], 0.12, true);
    for i in 0..9 {
        let t = i as f64 / 8.0 * 2.0 - 1.0;
        let h = 18.5 + 4.5 * (1.0 - t * t);
        y.part((ar + t * 24.0 - 1.6, ar + t * 24.0 + 1.6), (h - 6.5, h - 5.7), (af - 27.0 + 3.0 * t * t, af + 27.0 - 3.0 * t * t), WHITE, 0.0);
    }
    y.part((ar - 6.0, ar + 6.0), (3.6, 4.3), (af - 31.0, af - 23.0), PAINT[1], 0.0);
    }
    y.block((ar - 23.0, ar + 23.0), (af - 14.0, af + 14.0), 12.0);
    y.block((ar - 14.0, ar + 14.0), (af - 23.0, af + 23.0), 12.0);
    y.b.push_light(ar, 4.0, af - 28.0, 1.0);
    // Show pool with its stand
    let (pr, pf) = (-58.0, 22.0);
    if y.fine {
        shore::show_pool(y.b, (pr, pf));
        y.block((pr - 13.0, pr + 13.0), (pf - 16.5, pf - 10.4), 3.5);
    } else {
        y.b.add_frustum(pr, pf, 0.0, 1.3, 9.0, 9.0, n, WHITE, 0.0, true);
        y.b.add_frustum(pr, pf, 1.3, 1.36, 8.3, 8.3, n, [0.08, 0.50, 0.62], 0.1, true);
    }
    y.block((pr - 8.0, pr + 8.0), (pf - 8.0, pf + 8.0), 1.4);
    for k in 0..if y.fine { 0 } else { 4 } {
        let (d, h) = (10.5 + 1.5 * k as f64, 0.8 + 0.8 * k as f64);
        y.wall((pr - 13.0, pr + 13.0), (0.0, h), (pf - d - 1.5, pf - d), PAINT[if k % 2 == 0 { 1 } else { 4 }]);
    }
    // Roundabout
    let mr = 0.0;
    let mf = 64.0;
    if y.fine {
        shore::carousel(y.b, (mr, mf), false);
        y.b.push_light(mr, 4.0, mf + 8.0, 1.0);
    } else {
    y.b.add_frustum(mr, mf, 0.0, 0.5, 7.0, 7.0, 14, [0.72, 0.56, 0.40], 0.0, true);
    y.b.add_frustum(mr, mf, 0.5, 5.0, 1.2, 1.2, 8, PAINT[2], 0.4, false);
    y.b.add_frustum(mr, mf, 5.0, 8.0, 7.6, 0.4, 14, PAINT[0], 0.0, true);
    y.b.add_frustum(mr, mf, 4.6, 5.0, 7.6, 7.6, 14, WARM, 0.9, false);
    for i in 0..if y.rough { 5 } else { 10 } {
        let (s, c) = (i as f64 * TAU / 10.0).sin_cos();
        let (r, f) = (mr + c * 5.4, mf + s * 5.4);
        y.part((r - 0.05, r + 0.05), (0.5, 4.8), (f - 0.05, f + 0.05), WARM, 0.0);
        y.part((r - 0.6, r + 0.6), (1.3, 2.1), (f - 0.3, f + 0.3), PAINT[i % 6], 0.0);
    }
    }
    y.block((mr - 5.4, mr + 5.4), (mf - 5.4, mf + 5.4), 5.0);
    // Stalls along the way in
    for i in 0..if y.rough { 4 } else { 8 } {
        let (r, f) = (if i % 2 == 0 { -26.0 } else { 23.0 }, 18.0 + 9.0 * (i / 2) as f64);
        if y.fine {
            shore::stall(y.b, (r, r + 3.4), (f, f + 5.0), -r.signum(), PAINT[(rnd(i) * 5.99) as usize]);
            y.block((r, r + 3.4), (f, f + 5.0), 2.6);
            continue;
        }
        y.wall((r, r + 3.4), (0.0, 2.6), (f, f + 5.0), [0.90, 0.88, 0.82]);
        y.part((r - 0.8, r + 4.2), (2.6, 3.0), (f - 0.4, f + 5.4), PAINT[(rnd(i) * 5.99) as usize], 0.0);
        y.part((r - 0.05, r + 3.45), (1.2, 2.2), (f + 0.6, f + 4.4), WARM, 0.8);
    }
    for i in 0..if y.rough { 4 } else { 10 } {
        let r = -hw + 8.0 + (2.0 * hw - 16.0) * i as f64 / if y.rough { 3.0 } else { 9.0 };
        y.palm(r, 80.0, 0.0, 6.4 + 2.0 * rnd(40 + i), rnd(60 + i) * TAU);
        if i % 2 == 0 {
            y.lamp(r + 5.0, 88.5);
        }
    }
    for i in 0..4 {
        y.lamp(if i % 2 == 0 { -15.0 } else { 15.0 }, 22.0 + 18.0 * (i / 2) as f64);
    }
    for i in 0..if y.rough { 4 } else { 12 } {
        y.car(48.0 + 2.9 * i as f64, 5.0, PAINT[(rnd(80 + i) * 5.99) as usize]);
    }
    for i in 0..3 {
        y.lorry(28.0 + 4.4 * i as f64, 9.0, PAINT[(i * 2 + 1) as usize], false);
    }
    // Mole with a lighthouse at its end
    let mole = hw - 6.0;
    y.part((mole - 4.5, mole + 4.5), (foot.min(-14.0) - 6.0, 0.0), (depth, depth + 62.0), [0.46, 0.45, 0.43], 0.0);
    y.part((mole + 3.7, mole + 4.5), (0.0, 1.0), (depth, depth + 54.0), [0.52, 0.51, 0.49], 0.0);
    y.at(mole, -1.6, depth + 66.0, landmarks::emit_coastal_lighthouse);
    y.block((mole - 3.5, mole + 3.5), (depth + 62.5, depth + 69.5), 30.0);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::city_plan::plan_of;
    use crate::math::DVec3;
    use crate::settlement::settlement;

    fn coastal(n: usize) -> Vec<CityHubInfo> {
        let mut out = Vec::new();
        for face in 0..6u8 {
            for i in 0..90 {
                for j in 0..90 {
                    out.extend(settlement((face, i * 22 + 7, j * 22 + 9)).filter(|h| h.is_coastal() && !sites_of(h).is_empty()));
                }
            }
        }
        out.sort_by_key(|h| (std::cmp::Reverse(h.tier as u8), h.id));
        let step = (out.len() / n).max(1);
        out.into_iter().step_by(step).take(n).collect()
    }

    /// No quay without a way to get there, and no way that is too steep, under water or through something.
    #[test]
    fn every_quay_is_connected() {
        let (mut quays, mut roads, mut rails, mut dropped) = (0, 0, 0, 0);
        let mut kinds = [0; 5];
        let t0 = std::time::Instant::now();
        for hub in coastal(34).into_iter().chain(crate::spaceport::ports().iter().map(|p| p.0)) {
            let p = plan_of(&hub);
            dropped += sites_of(&hub).len() - p.sites.len();
            let space = |l: &[SeaSite]| l.iter().any(|s| s.kind == SeaKind::Space);
            assert!(space(&p.sites) || !space(&sites_of(&hub)), "{}: no road to its spaceport", hub.name());
            for s in &p.sites {
                quays += 1;
                kinds[s.kind as usize] += 1;
                let gate = s.at(0.0, 0.0);
                let road = p.spurs.iter().find(|r| r.to_quay && { let e = r.pts[r.pts.len() - 1]; (e.0 - gate.0).hypot(e.1 - gate.1) < 2.0 });
                let rail = p.stations.iter().any(|q| q.seaside && s.dist(q.x, q.z) < 330.0);
                assert!(road.is_some() || rail, "{:?} of {} stands alone", s.kind, hub.name());
                roads += road.is_some() as i32;
                rails += rail as i32;
                if let Some(r) = road {
                    let deck = p.spur_deck(r);
                    let d = (deck[deck.len() - 1].deck_h - DECK_M).abs();
                    assert!(d < 0.35, "{}: road ends {d:.2} m off the quay", hub.name());
                    let mut worst = 0.0f64;
                    for w in deck.windows(2) {
                        worst = worst.max((w[1].deck_h - w[0].deck_h).abs() / (w[1].s_along - w[0].s_along));
                        assert!(w[1].deck_h > 2.0, "{}: road at {:.1} m", hub.name(), w[1].deck_h);
                    }
                    assert!(worst < 0.2, "{} {:?}: grade {worst:.2}", hub.name(), s.kind);
                    for q in &r.pts {
                        for l in &p.landmarks {
                            assert!((l.x - q.0).hypot(l.z - q.1) > l.radius + 4.0, "{}: road through a landmark", hub.name());
                        }
                    }
                }
                println!("  {} {:?} {:?} road {:.0} m, rail {rail}", hub.name(), hub.tier, s.kind, road.map_or(0.0, |r| r.pts.windows(2).map(|w| (w[1].0 - w[0].0).hypot(w[1].1 - w[0].1)).sum::<f64>()));
            }
        }
        println!("QUAYS {quays} {kinds:?}: {roads} by road, {rails} by rail, {dropped} not built, {:?}", t0.elapsed());
        assert!(quays > 24 && kinds.iter().all(|&k| k > 0) && rails > 4 && dropped * 4 < quays);
    }

    /// People stay on the deck, the beach and the piers, and out of the solid things there.
    #[test]
    fn visitors_have_room() {
        for kind in [SeaKind::Port, SeaKind::Petro, SeaKind::Resort, SeaKind::Park, SeaKind::Space] {
            for seed in [0.13, 0.47, 0.81] {
                let site = SeaSite { kind, x: 0.0, z: 0.0, out: (0.6, 0.8), seed };
                let (mut v, mut i, mut l) = (Vec::new(), Vec::new(), Vec::new());
                let (e, n) = (DVec3::X, DVec3::Z);
                let mut b = LmBuilder { verts: &mut v, indices: &mut i, lights: &mut l, origin: DVec3::ZERO, right: e, up: DVec3::Y, fwd: n };
                let solid = emit(&mut b, &site, -8.0, false);
                println!("{kind:?}: {} verts, {} solids, {} lights", v.len() / crate::street_props::PROP_VERTEX_STRIDE, solid.len(), l.len());
                let (hw, depth) = kind.size();
                for who in 0..kind.crowd() {
                    let mut last: Option<[f64; 3]> = None;
                    for k in 0..400 {
                        let (p, _, walks) = site.stroller(who, k as f64 * 0.7);
                        let (r, f) = site.local(p[0], p[1]);
                        let on_pier = kind.piers().iter().any(|q| (r - q.0).abs() <= q.2 && (f - q.1).abs() <= q.3);
                        assert!(on_pier || r.abs() < hw && f > 0.0 && f < depth, "{kind:?}: {who} walks into the sea at {r:.0},{f:.0}");
                        for q in &solid {
                            let hit = (r - q.0).abs() < q.2 + 0.2 && (f - q.1).abs() < q.3 + 0.2;
                            assert!(!hit, "{kind:?}: {who} walks through something at {r:.1},{f:.1}: {q:?}");
                        }
                        if let Some(o) = last {
                            let d = (p[0] - o[0]).hypot(p[1] - o[1]);
                            assert!(d < 2.4, "{kind:?}: {who} jumps {d:.1} m");
                            assert!(walks || d < 1.0);
                        }
                        last = Some(p);
                    }
                }
            }
        }
    }

    /// The ground under a quay is where its deck is, whichever way it is asked for.
    #[test]
    fn quays_are_level_ground() {
        let hub = coastal(6)[0];
        let p = plan_of(&hub);
        let s = p.sites[0];
        let (hw, _) = s.kind.size();
        let mid = s.at(0.0, 40.0);
        let c = p.dir_at(mid.0, mid.1);
        let key = crate::tiles::sphere_dir_to_tile_key(c, crate::scatter::SCATTER_LEVEL);
        let cell = crate::scatter::build_tile_scatter(key, false).1;
        assert!(cell.landmark_verts.len() > 1000, "nothing was built");
        let bed = &cell.collider.bed;
        assert_eq!(bed.quays.len(), p.sites.iter().filter(|q| q.dist(mid.0, mid.1) < 1500.0).count().max(1).min(bed.quays.len()));
        for (r, f) in [(0.0, 5.0), (hw * 0.8, 20.0), (-hw * 0.8, 40.0)] {
            let q = s.at(r, f);
            let d = p.dir_at(q.0, q.1).scale(crate::terrain::R_EARTH).sub(cell.collider.center);
            let g = bed.grade(d.dot(cell.collider.east), d.dot(cell.collider.north), -3.0, crate::road_bed::FINE_M);
            assert!((g.0 - DECK_M).abs() < 0.05 && g.1 < 0.0, "{g:?}");
        }
    }
}
