//! The part of a town's plan its people need: streets with heights, plots with doors, car parks, stations and
//! timetables, plus the painted map. Drawn on a worker, lives on the main thread.
//!
//! Everything is in metres in the hub's `(east, north)` plane; heights are above sea level.

use crate::lot_pad::LotPad;
use crate::city_plan::{gate_trunk, plan_of, ArmTo, LotKind, PARKING_HALF_DEPTH};
use crate::hero_building::{compute_entry_ramp, EnterableSpec, Tower};
use crate::living_city::Timetable;
use crate::station::{way_in, FLOOR_Y, LIFT_M, PLAZA_X, WAIT_X};
use crate::neon_city::{LotGrid, NeonLot};
use crate::rail_net::PlannedRoute;
use crate::road_net::{roundabout_dims, RoadKind};
use crate::rural::Rural;
use crate::seaside::SeaSite;
use crate::settlement::CityHubInfo;
use crate::road_bed::{RoadBed, FINE_M};
use crate::terrain::{terrain_height, R_EARTH};
use crate::voxel_city::UrbanZone;

pub const NONE: u32 = u32::MAX;
/// Edge length of [`TownSheet::picture`].
pub const PICTURE: usize = 512;

#[derive(Clone, Copy, Debug)]
pub struct SheetNode {
    pub x: f64,
    pub z: f64,
    pub h: f64,
    /// Its arms are `arms[first..first + count]`, sorted by angle.
    pub first: u32,
    pub count: u32,
    /// Radius of the driving circle and of the walk around it; 0 at ordinary junctions.
    pub circle: f64,
    pub walk_r: f64,
    /// Slope of the ground on a grid of 3 x 3 points, `reach` apart: the junction is raised by as much as it needs there.
    pub slope: [f32; 9],
    pub reach: f64,
}

impl SheetNode {
    /// How far the junction lies above the ground at `(x, z)`.
    pub fn lift(&self, x: f64, z: f64) -> f64 {
        let (u, v) = (((x - self.x) / self.reach + 1.0).clamp(0.0, 1.999), ((z - self.z) / self.reach + 1.0).clamp(0.0, 1.999));
        let (i, j) = (u as usize, v as usize);
        let (a, b) = (u - i as f64, v - j as f64);
        let q = |i: usize, j: usize| self.slope[j * 3 + i] as f64;
        let s = (q(i, j) * (1.0 - a) + q(i + 1, j) * a) * (1.0 - b) + (q(i, j + 1) * (1.0 - a) + q(i + 1, j + 1) * a) * b;
        crate::road_net::road_base_lift(s) + 0.015
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SheetArm {
    pub node: u32,
    pub link: u32,
    /// The link starts here (its `a` end).
    pub starts: bool,
    pub angle: f64,
    pub setback: f64,
    pub signal: Option<u8>,
}

/// A street from junction to junction, or the near half of the road to another settlement (`b == NONE`).
#[derive(Clone, Copy, Debug)]
pub struct SheetLink {
    pub a: u32,
    pub b: u32,
    pub kind: RoadKind,
    pub first: u32,
    pub count: u32,
    pub len: f64,
    pub to: Option<(u8, i32, i32)>,
}

#[derive(Clone, Copy, Debug)]
pub struct SheetLot {
    pub kind: LotKind,
    pub zone: UrbanZone,
    pub x: f64,
    pub z: f64,
    /// Where people step out of the building.
    pub door: [f64; 3],
    /// Front centre of the plot, where a car leaves the garage.
    pub front: [f64; 3],
    /// Unit vector towards the street.
    pub fwd: (f64, f64),
    pub link: u32,
    pub s: f64,
    pub side: f64,
    pub homes: u32,
    pub jobs: u32,
    /// Nothing stands between the door and the pavement.
    pub open: bool,
    /// Rest of the way from the pavement, for places off the street: `vias[first..first + count]`.
    pub via: (u32, u32),
    /// Index into `yards` for outdoor workplaces, else `NONE`.
    pub yard: u32,
    /// The building: archetype, width, height, base, and what decides on its trade.
    pub arch: u8,
    pub width: f64,
    pub height: f64,
    pub base_h: f64,
    pub seed: f32,
    /// From the door to where people are out of sight inside.
    pub hide: [[f64; 3]; 2],
    /// Index into `lawns` for parks, else `NONE`.
    pub lawn: u32,
}

impl SheetLot {
    /// Can one go in?
    pub fn walk_in(&self) -> bool {
        self.kind == LotKind::Building && (self.arch as usize) < crate::voxel_city::NUM_ENTERABLE_ARCHETYPES
    }

    pub fn interior(&self) -> crate::interior::Interior {
        crate::interior::Interior::plan(&EnterableSpec::from_dims(self.width, self.height, self.zone as u8, self.arch), self.height, self.zone as u8, self.arch, self.seed)
    }

    /// Its storeys above the gallery, if one can get there.
    pub fn tower(&self) -> Option<Tower> {
        self.walk_in().then(|| Tower::of(&EnterableSpec::from_dims(self.width, self.height, self.zone as u8, self.arch), self.height, self.zone as u8, self.arch)).flatten()
    }

    /// The trade on the ground floor.
    pub fn facility(&self) -> crate::interior::Facility {
        crate::interior::facility(self.zone as u8, self.arch, self.seed)
    }

    /// From building coordinates to the town's.
    pub fn from_inside(&self, p: [f64; 3]) -> [f64; 3] {
        let (x, z) = self.turn((p[0], p[2]));
        [self.x + x, self.z + z, self.base_h + p[1]]
    }

    pub fn to_inside(&self, p: [f64; 3]) -> [f64; 3] {
        let (x, z) = (p[0] - self.x, p[1] - self.z);
        [z * self.fwd.0 - x * self.fwd.1, p[2] - self.base_h, x * self.fwd.0 + z * self.fwd.1]
    }

    pub fn turn(&self, d: (f64, f64)) -> (f64, f64) {
        (d.1 * self.fwd.0 - d.0 * self.fwd.1, d.0 * self.fwd.0 + d.1 * self.fwd.1)
    }
}

/// Heights of a park from its middle to the gate, on a grid of 5 across and 13 along.
#[derive(Clone, Copy, Debug)]
pub struct Lawn {
    pub len: f64,
    pub h: [[f32; 13]; 5],
}

impl Lawn {
    /// Half the width people stroll on.
    pub const HALF_W: f64 = 5.0;

    /// `r` across, `f` towards the gate.
    pub fn at(&self, r: f64, f: f64) -> f64 {
        let (u, v) = (((r / Self::HALF_W + 1.0) * 2.0).clamp(0.0, 4.0), (f / self.len * 12.0).clamp(0.0, 12.0));
        let (i, j) = ((u as usize).min(3), (v as usize).min(11));
        let (a, b) = (u - i as f64, v - j as f64);
        let h = |i: usize, j: usize| self.h[i][j] as f64;
        (h(i, j) * (1.0 - a) + h(i + 1, j) * a) * (1.0 - b) + (h(i, j + 1) * (1.0 - a) + h(i + 1, j + 1) * a) * b
    }
}

/// Outdoor workplace with its ground: heights on a 5x5 grid, front left first.
#[derive(Clone, Copy, Debug)]
pub struct SheetYard {
    pub kind: Rural,
    pub lot: u32,
    pub h: [f32; 25],
}

impl SheetYard {
    pub fn height(&self, r: f64, f: f64) -> f64 {
        let w = self.kind.width();
        let (u, v) = (((r / w + 0.5) * 4.0).clamp(0.0, 3.999), ((f / w + 0.5) * 4.0).clamp(0.0, 3.999));
        let (i, j) = (u as usize, v as usize);
        let (a, b) = (u - i as f64, v - j as f64);
        let q = |i: usize, j: usize| self.h[j * 5 + i] as f64;
        (q(i, j) * (1.0 - a) + q(i + 1, j) * a) * (1.0 - b) + (q(i, j + 1) * (1.0 - a) + q(i + 1, j + 1) * a) * b
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SheetBay {
    pub x: f64,
    pub z: f64,
    pub h: f64,
    pub lot: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct SheetStation {
    pub x: f64,
    pub z: f64,
    /// Platform height.
    pub h: f64,
    pub dir: (f64, f64),
    pub half_len: f64,
    /// Plaza, and the street it hangs on.
    pub plaza: [f64; 3],
    /// The way in from the street to the platform: `vias[first..first + count]`.
    pub way: (u32, u32),
    pub link: u32,
    pub s: f64,
    pub side: f64,
}

/// A railway line calling at one or two stations of this town.
#[derive(Clone, Copy, Debug)]
pub struct SheetLine {
    pub timetable: Timetable,
    /// Station index at either end, `NONE` in another town.
    pub ends: [u32; 2],
    /// Town and station number at either end; names the line.
    pub calls: [((u8, i32, i32), u32); 2],
}

#[derive(Clone, Default, Debug)]
pub struct TownSheet {
    pub id: (u8, i32, i32),
    pub nodes: Vec<SheetNode>,
    pub arms: Vec<SheetArm>,
    pub links: Vec<SheetLink>,
    /// `x, z, deck height, arc length`
    pub pts: Vec<[f64; 4]>,
    pub lots: Vec<SheetLot>,
    pub vias: Vec<[f64; 3]>,
    pub yards: Vec<SheetYard>,
    pub lawns: Vec<Lawn>,
    pub bays: Vec<SheetBay>,
    pub stations: Vec<SheetStation>,
    /// Quays, where there are always people about.
    pub sites: Vec<SeaSite>,
    pub lines: Vec<SheetLine>,
    /// Expressways: `x, z, height, arc length`; `sky[i]` is `(first, count, closed)`.
    pub sky_pts: Vec<[f64; 4]>,
    pub sky: Vec<(u32, u32, bool)>,
    /// Half the edge of the map in metres, and the map itself (`CityPlan::picture`).
    pub extent: f64,
    pub picture: Vec<u8>,
}

impl TownSheet {
    pub fn draw(hub: &CityHubInfo) -> TownSheet {
        let p = plan_of(hub);
        let bed = RoadBed::in_plane(hub.dir, hub.east, hub.north, p.extent, FINE_M);
        let ground = |x: f64, z: f64| {
            let d = p.dir_at(x, z);
            bed.grade(x, z, terrain_height(d.x, d.y, d.z, FINE_M), FINE_M).0
        };
        let mut t = TownSheet { id: hub.id, extent: p.extent, picture: p.picture(PICTURE), sites: p.sites.clone(), ..Default::default() };

        for (i, e) in p.edges.iter().enumerate() {
            let first = t.pts.len() as u32;
            t.pts.extend(p.profile(i).iter().map(|q| [q.x, q.z, q.deck_h, q.s_along]));
            let len = t.pts.last().unwrap()[3];
            t.links.push(SheetLink { a: e.a, b: e.b, kind: e.kind, first, count: t.pts.len() as u32 - first, len, to: None });
        }
        // Each town drives the half of a country road that starts at its own gate
        let mut gate_link = vec![NONE; p.gates.len()];
        for (gi, g) in p.gates.iter().enumerate() {
            let Some(road) = gate_trunk(&p, gi) else { continue };
            let total = road.pts.last().unwrap().s_along;
            let mine = road.from.id == hub.id;
            let first = t.pts.len() as u32;
            let mut push = |q: &crate::road_net::RoadPt| {
                let s = if mine { q.s_along } else { total - q.s_along };
                if s <= total * 0.5 + 8.0 {
                    let (x, z) = p.local(q.d);
                    t.pts.push([x, z, q.deck_h, s]);
                }
            };
            if mine { road.pts.iter().for_each(&mut push) } else { road.pts.iter().rev().for_each(&mut push) }
            let count = t.pts.len() as u32 - first;
            if count < 4 {
                t.pts.truncate(first as usize);
                continue;
            }
            gate_link[gi] = t.links.len() as u32;
            t.links.push(SheetLink { a: g.node, b: NONE, kind: road.kind, first, count, len: t.pts.last().unwrap()[3], to: Some(g.to.id) });
        }
        for (ni, n) in p.nodes.iter().enumerate() {
            let first = t.arms.len() as u32;
            for a in &n.arms {
                let (link, starts) = match a.to {
                    ArmTo::Edge(e) => (e, p.edges[e as usize].a as usize == ni),
                    ArmTo::Gate(g) => (gate_link[g as usize], true),
                };
                if link != NONE {
                    t.arms.push(SheetArm { node: ni as u32, link, starts, angle: a.angle, setback: a.setback, signal: a.signal });
                }
            }
            let highway = n.arms.iter().any(|a| a.kind == RoadKind::Highway);
            let (ri, ra, rw, sb, ..) = roundabout_dims(n.arms.len(), highway);
            let grown = n.arms.first().map_or(0.0, |a| a.setback) - sb;
            let (circle, walk_r) = if n.roundabout { ((ri + ra) * 0.5 + grown, (ra + rw) * 0.5 + grown) } else { (0.0, 0.0) };
            let reach = n.arms.iter().map(|a| a.setback).fold(8.0, f64::max);
            let slope = std::array::from_fn(|k| p.ground_at(n.x + (k % 3) as f64 * reach - reach, n.z + (k / 3) as f64 * reach - reach).map_or(0.0, |g| g.slope as f32));
            t.nodes.push(SheetNode { x: n.x, z: n.z, h: p.node_height(ni), first, count: t.arms.len() as u32 - first, circle, walk_r, slope, reach });
        }

        let mut grid = LotGrid::default();
        for l in &p.lots().list {
            if !matches!(l.kind, LotKind::Park | LotKind::Parking(_) | LotKind::Rural(_)) {
                grid.push(NeonLot { x: l.x, z: l.z, width: l.width, height: l.height, rot: l.rot, base_h: 0.0, arch: l.arch, roofed: false, zone: 0, seed: 0.0, drop: 0.0 });
            }
        }
        for l in &p.lots().list {
            let (sn, cs) = l.rot.sin_cos();
            let fwd = (-sn, -cs);
            let out = |r: f64| (l.x + fwd.0 * r, l.z + fwd.1 * r);
            let half = match l.kind {
                LotKind::Building => EnterableSpec::from_dims(l.width, l.height, l.zone as u8, l.arch).half_d,
                LotKind::Mall => 4.5,
                LotKind::Yokocho => 6.0,
                LotKind::Rural(k) => k.width() * 0.5 - 1.5,
                _ => 0.0,
            };
            let walk_in = l.kind == LotKind::Building && (l.arch as usize) < crate::voxel_city::NUM_ENTERABLE_ARCHETYPES;
            let (dx, dz) = out(half + if walk_in { 0.9 } else if l.kind == LotKind::Building { 1.6 } else { 0.0 });
            // Stands like the building itself, on the highest corner of its plot
            let mut base_h = 0.0;
            let mut ramp = (0.0, 0.0, 0.0, 0.0);
            if walk_in {
                let lot = NeonLot { x: l.x, z: l.z, width: l.width, height: l.height, rot: l.rot, base_h: 0.0, arch: l.arch, roofed: false, zone: 0, seed: 0.0, drop: 0.0 };
                base_h = lot.corners(0.3).iter().map(|c| ground(c.0, c.1)).fold(ground(l.x, l.z), f64::max) + 0.06;
                let spec = EnterableSpec::from_dims(l.width, l.height, l.zone as u8, l.arch);
                let (drop, len) = compute_entry_ramp(p.dir_at(l.x, l.z).scale(R_EARTH + base_h), l.rot, spec.half_d, spec.floor_y);
                ramp = (spec.floor_y, spec.door_half_w + 1.25, drop, len);
            }
            let quarter = (l.kind == LotKind::Yokocho).then(|| crate::alley::Floor::lay(|r, f| ground(l.x + fwd.1 * r + fwd.0 * f, l.z - fwd.0 * r + fwd.1 * f)));
            // Ground, or the steps to the door
            let foot = |x: f64, z: f64| {
                let g = ground(x, z);
                if let Some(q) = &quarter {
                    let (rx, rz) = (x - l.x, z - l.z);
                    return q.under(rx * fwd.1 - rz * fwd.0, rx * fwd.0 + rz * fwd.1).unwrap_or(g);
                }
                let (rx, rz) = (x - l.x, z - l.z);
                let (r, f) = (rz * fwd.0 - rx * fwd.1, rx * fwd.0 + rz * fwd.1 - half - 1.15);
                if walk_in && r.abs() < ramp.1 && f < ramp.3 { g.max(base_h + ramp.0 - (f / ramp.3).max(0.0) * ramp.2) } else { g }
            };
            let (fx, fz) = out(l.width * 0.5);
            let link = &t.links[l.edge as usize];
            let (kx, kz, kh, tx, tz) = t.on_link(l.edge, l.s);
            let off = walk_offset(link.kind) * l.side;
            let (wx, wz) = (kx - tz * off, kz + tx * off);
            let n = ((wx - dx).hypot(wz - dz) / 3.0).ceil().max(1.0) as usize;
            let open = (l.kind != LotKind::Building && l.row < 9)
                || (0..n).all(|i| {
                    let f = i as f64 / n as f64;
                    let (x, z) = (dx + (wx - dx) * f, dz + (wz - dz) * f);
                    let me = NeonLot { x, z, width: 0.5, height: 0.0, rot: 0.0, base_h: 0.0, arch: 0, roofed: false, zone: 0, seed: 0.0, drop: 0.0 };
                    grid.near(x, z, 40.0).all(|(_, o)| (o.x == l.x && o.z == l.z) || !me.overlaps(o, 0.0))
                });
            let id = t.lots.len() as u32;
            // Up and down with the ground between the pavement and the door
            let first_via = t.vias.len() as u32;
            let door_h = if walk_in { base_h + ramp.0 } else { quarter.map_or(ground(dx, dz), |q| q.h - 0.05) + 0.06 };
            let hide = {
                let at = |r: f64, f: f64| {
                    let (x, z) = out(f);
                    [x + fwd.1 * r, z - fwd.0 * r, door_h]
                };
                match l.kind {
                    LotKind::Building if walk_in => {
                        let home = crate::interior::facility(l.zone as u8, l.arch, l.r_size as f32) == crate::interior::Facility::Home;
                        [at(0.0, crate::interior::back_wall(&EnterableSpec::from_dims(l.width, l.height, l.zone as u8, l.arch), home) - 0.3); 2]
                    }
                    LotKind::Building => [at(0.0, l.width.min(48.0) * 0.5 - 1.2); 2],
                    LotKind::Mall => [at(0.0, 0.6); 2],
                    // Off the lane into one of the bars
                    LotKind::Yokocho => { let s = if l.x.to_bits() & 1 == 0 { 1.0 } else { -1.0 }; [at(0.0, 4.2), at(3.4 * s, 4.2)] }
                    _ => [at(0.0, 0.0); 2],
                }
            };
            let mut lawn = NONE;
            if l.kind == LotKind::Park {
                let len = (dx - l.x).hypot(dz - l.z).max(6.0);
                let mut h = [[0.0f32; 13]; 5];
                for (i, row) in h.iter_mut().enumerate() {
                    for (j, q) in row.iter_mut().enumerate() {
                        let (r, f) = ((i as f64 * 0.5 - 1.0) * Lawn::HALF_W, len * j as f64 / 12.0);
                        *q = ground(l.x - r * fwd.1 + f * fwd.0, l.z + r * fwd.0 + f * fwd.1) as f32 + 0.06;
                    }
                }
                lawn = t.lawns.len() as u32;
                t.lawns.push(Lawn { len, h });
            }
            let steps = ((wx - dx).hypot(wz - dz) / 1.6).ceil() as usize;
            // The pavement lies as high as the road, whatever the ground does under it, and ends in a wall or a kerb
            let edge = link.kind.half_width();
            let grade = (t.on_link(l.edge, l.s + 2.0).2 - t.on_link(l.edge, l.s - 2.0).2) / 4.0;
            let aside = |x: f64, z: f64| ((x - kx) * -tz + (z - kz) * tx) * l.side;
            let (a0, a1) = (aside(wx, wz), aside(dx, dz));
            let mut at: Vec<f64> = (1..steps).map(|i| i as f64 / steps as f64).collect();
            if a1 > edge + 0.4 && link.kind != RoadKind::Highway {
                at.extend([edge - 0.02, edge + 0.22].map(|e| (e - a0) / (a1 - a0)).into_iter().filter(|f| *f > 0.01 && *f < 0.99));
                at.sort_by(f64::total_cmp);
            }
            for f in at {
                let (x, z) = (wx + (dx - wx) * f, wz + (dz - wz) * f);
                let paved = link.kind != RoadKind::Highway && aside(x, z).abs() < edge;
                let h = if paved { foot(x, z).max(kh + grade * ((x - kx) * tx + (z - kz) * tz) - 0.01) } else { foot(x, z) };
                t.vias.push([x, z, h + 0.05]);
            }
            if let LotKind::Parking(bays) = l.kind {
                // As painted by `add_parking_lot`
                let pad = LotPad::fit(l.x, l.z, fwd, l.width * 0.5, PARKING_HALF_DEPTH, kh, &ground);
                let n = (bays as usize).clamp(1, 10);
                for i in 0..n {
                    let r = l.width * 0.5 * (2.0 * (i as f64 + 0.5) / n as f64 - 1.0);
                    let (x, z) = pad.at(r, -0.24 * PARKING_HALF_DEPTH);
                    t.bays.push(SheetBay { x, z, h: pad.height(r, -0.24 * PARKING_HALF_DEPTH) + 0.02, lot: id });
                }
            }
            if l.kind == LotKind::Mall {
                // Eight bays in front of it, as painted by the scatter pass
                let (cx, cz) = out(10.3);
                let pad = LotPad::fit(cx, cz, fwd, 13.0, 6.8, kh, &ground);
                for i in 0..8 {
                    let r = 13.0 * (2.0 * (i as f64 + 0.5) / 8.0 - 1.0);
                    let (x, z) = pad.at(r, -1.6);
                    t.bays.push(SheetBay { x, z, h: pad.height(r, -1.6) + 0.02, lot: id });
                }
            }
            let mut via = (first_via, t.vias.len() as u32 - first_via);
            let mut yard = NONE;
            let mut open = open;
            if let LotKind::Rural(k) = l.kind {
                yard = t.yards.len() as u32;
                let w = k.width();
                let h = std::array::from_fn(|i| {
                    let (r, f) = (((i % 5) as f64 / 4.0 - 0.5) * w, ((i / 5) as f64 / 4.0 - 0.5) * w);
                    ground(l.x + fwd.1 * r + fwd.0 * f, l.z - fwd.0 * r + fwd.1 * f) as f32
                });
                t.yards.push(SheetYard { kind: k, lot: id, h });
                if let (Rural::Harbour, Some((.., spur))) = (k, p.harbour) {
                    open = true;
                    t.vias.truncate(first_via as usize);
                    for q in &p.spur_deck(&p.spurs[spur]) {
                        t.vias.push([q.x, q.z, q.deck_h + 0.04]);
                    }
                    via.1 = t.vias.len() as u32 - via.0;
                }
            }
            t.lots.push(SheetLot {
                kind: l.kind, zone: l.zone, x: l.x, z: l.z, door: [dx, dz, door_h], hide, lawn, front: [fx, fz, ground(fx, fz) + 0.05],
                fwd, link: l.edge, s: l.s, side: l.side, homes: l.homes, jobs: l.jobs, open, via, yard,
                arch: l.arch, width: l.width, height: l.height, base_h, seed: l.r_size as f32,
            });
        }

        for st in &p.stations {
            let (fx, fz) = st.forecourt();
            let near = p.street_near(fx, fz, 460.0);
            // The approach road knows which street it hangs on
            let foot = p.spurs.iter().find(|s| s.pts.last().is_some_and(|q| (q.0 - fx).hypot(q.1 - fz) < 1.0)).map(|s| s.pts[0]);
            let hang = foot.and_then(|f| p.street_near(f.0, f.1, 30.0)).or(near.filter(|n| n.0 < 60.0));
            let (link, s) = hang.map_or((NONE, 0.0), |h| (h.1, h.2));
            let side = if link == NONE {
                1.0
            } else {
                let (x, z, _, tx, tz) = t.on_link(link, s);
                if (fx - x) * -tz + (fz - z) * tx >= 0.0 { 1.0 } else { -1.0 }
            };
            // From the street along the approach road, up the steps and through the hall
            let d = p.dir_at(st.x, st.z);
            let base = terrain_height(d.x, d.y, d.z, FINE_M) + LIFT_M;
            let first = t.vias.len() as u32;
            if let Some(s) = p.spurs.iter().find(|s| s.pts.last().is_some_and(|q| (q.0 - fx).hypot(q.1 - fz) < 1.0)) {
                let deck = p.spur_deck(s);
                for w in deck.windows(2) {
                    let l = (w[1].x - w[0].x).hypot(w[1].z - w[0].z).max(1e-6);
                    // On the pavement
                    let o = s.kind.half_width() * 0.74;
                    let (ox, oz) = (-(w[1].z - w[0].z) / l * o, (w[1].x - w[0].x) / l * o);
                    t.vias.push([w[0].x + ox, w[0].z + oz, w[0].deck_h + 0.04]);
                }
            } else if link != NONE {
                let (x, z, ..) = t.on_link(link, s);
                let n = ((fx - x).hypot(fz - z) / 4.0).ceil().max(1.0);
                for i in 1..n as usize {
                    let u = i as f64 / n;
                    let (x, z) = (x + (fx - x) * u, z + (fz - z) * u);
                    t.vias.push([x, z, ground(x, z) + 0.04]);
                }
            }
            let mut x = PLAZA_X;
            while x < -WAIT_X {
                let (px, pz) = (st.x + st.dir.1 * x, st.z - st.dir.0 * x);
                let h = base + way_in(st.is_central, x);
                t.vias.push([px, pz, if h < base + FLOOR_Y { h.max(ground(px, pz)) } else { h } + 0.02]);
                // Closer together on the steps
                x += 0.72;
            }
            // Nor through a hump in between
            let rough = t.vias.split_off(first as usize);
            for (i, &q) in rough.iter().enumerate() {
                if i > 0 {
                    let o = rough[i - 1];
                    let n = ((q[0] - o[0]).hypot(q[1] - o[1]) / 3.0).ceil().max(1.0) as usize;
                    for k in 1..n {
                        let u = k as f64 / n as f64;
                        let (x, z) = (o[0] + (q[0] - o[0]) * u, o[1] + (q[1] - o[1]) * u);
                        t.vias.push([x, z, (o[2] + (q[2] - o[2]) * u).max(ground(x, z) + 0.04)]);
                    }
                }
                t.vias.push(q);
            }
            let way = (first, t.vias.len() as u32 - first);
            t.stations.push(SheetStation {
                way,
                x: st.x, z: st.z, h: base + FLOOR_Y + 0.02, dir: st.dir, half_len: if st.is_central { 24.0 } else { 18.0 },
                plaza: [fx, fz, ground(fx, fz) + 0.12], link, s, side,
            });
        }
        for r in p.rails.iter().filter(|r| !r.goods) {
            let ends = r.ends.map(|(id, i)| if id == hub.id { i as u32 } else { NONE });
            if ends != [NONE; 2] {
                t.lines.push(SheetLine { timetable: line_timetable(r), ends, calls: r.ends.map(|(id, i)| (id, i as u32)) });
            }
        }
        // The roads across are links like any other; round the ring goes through traffic
        for l in p.skyway.iter().filter(|l| l.closed) {
            let first = t.sky_pts.len() as u32;
            let mut s = 0.0;
            for (d, h, _) in l.pts.iter().chain(l.closed.then(|| &l.pts[0])) {
                let (x, z) = p.local(*d);
                if t.sky_pts.len() as u32 > first {
                    let q = t.sky_pts.last().unwrap();
                    s += (x - q[0]).hypot(z - q[1]);
                }
                t.sky_pts.push([x, z, *h, s]);
            }
            t.sky.push((first, t.sky_pts.len() as u32 - first, l.closed));
        }
        t
    }

    pub fn link_pts(&self, link: u32) -> &[[f64; 4]] {
        let l = &self.links[link as usize];
        &self.pts[l.first as usize..(l.first + l.count) as usize]
    }

    /// `(x, z, height, unit tangent)` at arc length `s` of a link.
    pub fn on_link(&self, link: u32, s: f64) -> (f64, f64, f64, f64, f64) {
        sample(self.link_pts(link), s)
    }

    pub fn node_arms(&self, node: u32) -> &[SheetArm] {
        let n = &self.nodes[node as usize];
        &self.arms[n.first as usize..(n.first + n.count) as usize]
    }
}

pub fn sample(pts: &[[f64; 4]], s: f64) -> (f64, f64, f64, f64, f64) {
    let i = pts.partition_point(|p| p[3] <= s).clamp(1, pts.len() - 1);
    let (p, q) = (pts[i - 1], pts[i]);
    let l = (q[3] - p[3]).max(1e-6);
    let t = ((s - p[3]) / l).clamp(0.0, 1.0);
    (p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t, p[2] + (q[2] - p[2]) * t, (q[0] - p[0]) / l, (q[1] - p[1]) / l)
}

/// Middle of the pavement, from the centreline.
pub fn walk_offset(kind: RoadKind) -> f64 {
    kind.half_width() * 0.5 * (kind.asphalt_frac() + 0.96)
}

/// Middle of a lane, from the centreline.
pub fn lane_offset(kind: RoadKind) -> f64 {
    kind.half_width()
        * match kind {
            RoadKind::Highway => 0.44,
            RoadKind::Arterial => 0.34,
            _ => 0.30,
        }
}

fn line_timetable(r: &PlannedRoute) -> Timetable {
    let len: f64 = r.pts.windows(2).map(|w| (w[1].0 - w[0].0).hypot(w[1].1 - w[0].1)).sum();
    Timetable::new(r.run, len + 2.0 * crate::rail_net::OVERRUN_M, false)
}

