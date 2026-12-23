//! The 2D plan of one settlement, drawn up before anything is built.
//!
//! 1. Survey the ground on a grid and let the town spread from its centre over buildable land until it covers
//!    the area its population needs: valleys give long towns, plains round ones.
//! 2. Zone it (business core, shopping, housing, parks, industry on the low side).
//! 3. Lay out railway, landmarks, streets and the gates of the roads to neighbouring towns.
//! 4. Fill the streets with lots until everybody has a home and a job.
//!
//! Scatter cells build what the plan says, terrain tiles and the surface map paint it from afar, and
//! `town_life` lets its people live in it. Plans depend on nothing but the settlement, so every thread draws
//! the same one. Coordinates are metres in the hub's `(east, north)` tangent frame.

use std::cell::{OnceCell, RefCell};
use std::collections::{BinaryHeap, HashMap};
use std::rc::Rc;

use crate::math::{smoothstep, DVec3};
use crate::neon_city::{LotGrid, NeonLot};
use crate::noise::{grad_fbm3, hash3a};
use crate::rail_net::{plan_routes, stations_of, PlannedRoute, Station};
use crate::road_net::{raise_bridges, road_base_lift, roundabout_dims, tangent_to_dir, RoadKind, RoadPt, SettlementTier};
use crate::rural::Rural;
use crate::settlement::{cached, settlement, settlements_around, CityHubInfo};
use crate::skyway::SkyLine;
use crate::terrain::{terrain_features, terrain_height, terrain_moisture, R_EARTH, SEED};
use crate::tiles::{sphere_dir_to_tile_key, TileKey};
use crate::voxel_city::{classify_region_style, pick_cyber_building, pick_voxel_building, RegionStyle, UrbanZone};

use std::f64::consts::{PI, TAU};

#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MapZone {
    None = 0,
    CommercialCore = 1,
    CommercialStrip = 2,
    InnerResidential = 3,
    OuterResidential = 4,
    Park = 5,
    Industrial = 6,
}

impl MapZone {
    pub fn to_urban_zone(self) -> Option<UrbanZone> {
        match self {
            MapZone::CommercialCore => Some(UrbanZone::CommercialCore),
            MapZone::CommercialStrip => Some(UrbanZone::CommercialStrip),
            MapZone::InnerResidential | MapZone::OuterResidential => Some(UrbanZone::Residential),
            MapZone::Industrial => Some(UrbanZone::Industrial),
            MapZone::None | MapZone::Park => None,
        }
    }
}

/// Survey point. Also the only source of slopes and rivers for road decks, so cells sharing a road agree.
#[derive(Clone, Copy, Default)]
pub struct Ground {
    pub h: f64,
    pub slope: f64,
    pub grad_x: f64,
    pub grad_z: f64,
    pub river: f64,
    pub canyon: f64,
    pub moist: f64,
}

impl Ground {
    fn buildable(&self) -> bool {
        (24.0..880.0).contains(&self.h) && self.slope < 0.115 && self.river < 0.07 && self.canyon < 0.12
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ArmTo {
    Edge(u32),
    /// Index into `CityPlan::gates`.
    Gate(u32),
}

#[derive(Clone, Copy, Debug)]
pub struct Arm {
    pub to: ArmTo,
    pub angle: f64,
    pub kind: RoadKind,
    pub setback: f64,
    /// Phase (0 or 1) of the traffic light facing cars that arrive here.
    pub signal: Option<u8>,
}

pub struct PlanNode {
    pub x: f64,
    pub z: f64,
    /// Sorted by angle.
    pub arms: Vec<Arm>,
    pub roundabout: bool,
}

pub struct PlanEdge {
    pub a: u32,
    pub b: u32,
    pub kind: RoadKind,
    /// Centreline from junction socket to junction socket, at most ~14 m between points, with arc length.
    pub pts: Vec<[f64; 3]>,
    pub len: f64,
    /// Ring (0 centre .. 1 town limit) of its midpoint.
    pub ring: f64,
    profile: OnceCell<Vec<RoadPt>>,
}

impl PlanEdge {
    /// Point and unit tangent at arc length `s`.
    pub fn at(&self, s: f64) -> (f64, f64, f64, f64) {
        let i = self.pts.partition_point(|p| p[2] <= s).clamp(1, self.pts.len() - 1);
        let (p, q) = (self.pts[i - 1], self.pts[i]);
        let l = (q[2] - p[2]).max(1e-6);
        let t = ((s - p[2]) / l).clamp(0.0, 1.0);
        (p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t, (q[0] - p[0]) / l, (q[1] - p[1]) / l)
    }
}

/// Where the road to a neighbouring settlement leaves town.
pub struct Gate {
    pub to: CityHubInfo,
    pub node: u32,
    pub angle: f64,
    pub kind: RoadKind,
}

/// Half the depth of a street-side car park; its centre lies 5.6 m behind the kerb.
pub const PARKING_HALF_DEPTH: f64 = 4.2;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LotKind {
    Building,
    /// Striped car park with this many bays.
    Parking(u8),
    Park,
    /// Lantern-lit alley quarter.
    Yokocho,
    /// Shopping mall behind its own car park.
    Mall,
    /// Field, farmyard, ranch or fishing harbour.
    Rural(Rural),
}

#[derive(Clone, Copy, Debug)]
pub struct PlanLot {
    pub kind: LotKind,
    pub x: f64,
    pub z: f64,
    pub width: f64,
    pub height: f64,
    pub rot: f64,
    pub arch: u8,
    pub zone: UrbanZone,
    pub style: RegionStyle,
    pub r_size: f64,
    /// 0 on the street front, higher behind it; 9 inside a block.
    pub row: u8,
    /// Street it belongs to: edge, arc length and side (+1 = left of a -> b in `(-tz, tx)` terms).
    pub edge: u32,
    pub s: f64,
    pub side: f64,
    pub homes: u32,
    pub jobs: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct LandmarkSite {
    pub slot: u8,
    pub x: f64,
    pub z: f64,
    pub radius: f64,
}

/// Short drive from a street to a station forecourt or landmark.
pub struct Spur {
    pub pts: Vec<(f64, f64)>,
    pub kind: RoadKind,
}

#[derive(Default)]
pub struct Lots {
    pub list: Vec<PlanLot>,
    pub homes: u32,
    pub jobs: u32,
    pub buildings: usize,
}

pub struct CityPlan {
    pub hub: CityHubInfo,
    pub extent: f64,
    step: f64,
    dim: usize,
    ground: Vec<Ground>,
    /// Travel distance from the centre over the actual terrain, 1 at the town limit. Infinite off limits.
    ring: Vec<f64>,
    zones: Vec<MapZone>,
    pub nodes: Vec<PlanNode>,
    pub edges: Vec<PlanEdge>,
    pub gates: Vec<Gate>,
    pub rails: Vec<PlannedRoute>,
    pub stations: Vec<Station>,
    pub landmarks: Vec<LandmarkSite>,
    pub spurs: Vec<Spur>,
    /// Point on the shore with the direction out to sea, and the spur that leads there.
    pub harbour: Option<(f64, f64, (f64, f64), usize)>,
    pub skyway: Vec<SkyLine>,
    roads: SegGrid,
    tracks: SegGrid,
    /// Spots where an expressway ramp hangs too low to drive under.
    low_ramps: Vec<(f64, f64)>,
    lots: OnceCell<Lots>,
}

/// Gnomonic coordinates of a direction in a tangent frame, the exact inverse of `tangent_to_dir`.
pub fn dir_to_tangent(dir: DVec3, east: DVec3, north: DVec3, d: DVec3) -> (f64, f64) {
    let k = R_EARTH / d.dot(dir);
    (d.dot(east) * k, d.dot(north) * k)
}

/// Uniform grid over street centrelines.
#[derive(Default)]
struct SegGrid {
    segs: Vec<Seg>,
    buckets: HashMap<(i32, i32), Vec<u32>>,
}

#[derive(Clone, Copy)]
struct Seg {
    a: (f64, f64),
    b: (f64, f64),
    half_w: f64,
    edge: u32,
    s0: f64,
}

fn seg_dist(a: (f64, f64), b: (f64, f64), x: f64, z: f64) -> (f64, f64) {
    let (dx, dz) = (b.0 - a.0, b.1 - a.1);
    let t = (((x - a.0) * dx + (z - a.1) * dz) / (dx * dx + dz * dz).max(1e-9)).clamp(0.0, 1.0);
    ((x - a.0 - dx * t).hypot(z - a.1 - dz * t), t)
}

impl SegGrid {
    const CELL: f64 = 48.0;

    fn push(&mut self, s: Seg) {
        let r = |v: f64| (v / Self::CELL).floor() as i32;
        for kz in r(s.a.1.min(s.b.1) - s.half_w)..=r(s.a.1.max(s.b.1) + s.half_w) {
            for kx in r(s.a.0.min(s.b.0) - s.half_w)..=r(s.a.0.max(s.b.0) + s.half_w) {
                self.buckets.entry((kx, kz)).or_default().push(self.segs.len() as u32);
            }
        }
        self.segs.push(s);
    }

    /// Is every street edge at least `margin` (< 40 m) away?
    fn clear(&self, x: f64, z: f64, margin: f64) -> bool {
        let r = |v: f64| (v / Self::CELL).floor() as i32;
        for kz in r(z - margin)..=r(z + margin) {
            for kx in r(x - margin)..=r(x + margin) {
                for &i in self.buckets.get(&(kx, kz)).map_or(&[][..], |v| v) {
                    let s = &self.segs[i as usize];
                    if seg_dist(s.a, s.b, x, z).0 < s.half_w + margin {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// `(distance to the centreline, edge, arc length)` of the nearest real street within `reach`.
    fn nearest(&self, x: f64, z: f64, reach: f64) -> Option<(f64, u32, f64)> {
        let r = |v: f64| (v / Self::CELL).floor() as i32;
        let mut best: Option<(f64, u32, f64)> = None;
        for kz in r(z - reach)..=r(z + reach) {
            for kx in r(x - reach)..=r(x + reach) {
                for &i in self.buckets.get(&(kx, kz)).map_or(&[][..], |v| v) {
                    let s = &self.segs[i as usize];
                    let (d, t) = seg_dist(s.a, s.b, x, z);
                    if s.edge != u32::MAX && d < reach && best.map_or(true, |b| d < b.0) {
                        best = Some((d, s.edge, s.s0 + t * (s.b.0 - s.a.0).hypot(s.b.1 - s.a.1)));
                    }
                }
            }
        }
        best
    }
}

fn cross_at(a: (f64, f64), b: (f64, f64), c: (f64, f64), d: (f64, f64)) -> Option<(f64, f64)> {
    let (r, s) = ((b.0 - a.0, b.1 - a.1), (d.0 - c.0, d.1 - c.1));
    let det = r.0 * s.1 - r.1 * s.0;
    if det.abs() < 1e-9 {
        return None;
    }
    let (t, u) = (((c.0 - a.0) * s.1 - (c.1 - a.1) * s.0) / det, ((c.0 - a.0) * r.1 - (c.1 - a.1) * r.0) / det);
    ((0.0..=1.0).contains(&t) && (0.0..=1.0).contains(&u)).then_some((t, u))
}

fn angle_gap(a: f64, b: f64) -> f64 {
    let d = (a - b).rem_euclid(TAU);
    d.min(TAU - d)
}

// ---------------------------------------------------------------------------------------------------------
// Roads between settlements
// ---------------------------------------------------------------------------------------------------------

/// Longest road between two settlements. Four L11 tiles around a hub always cover it.
const MAX_ROAD_M: f64 = 18_000.0;

fn tile_of(h: &CityHubInfo) -> TileKey {
    TileKey { face: h.id.0, level: 11, ix: h.id.1 as u32, iy: h.id.2 as u32 }
}

/// Settlements joined to `h` by a road: neighbours with no third settlement closer to both ends (the relative
/// neighbourhood graph, which never crosses itself), wherever the land in between is passable.
pub fn road_neighbours(h: &CityHubInfo) -> Vec<CityHubInfo> {
    cached!(2048, (u8, i32, i32), h.id, Vec<CityHubInfo>, {
        let around = settlements_around(tile_of(h), 4);
        let mut out: Vec<CityHubInfo> = around
            .iter()
            .filter(|g| {
                let d = g.dir.dist(h.dir);
                g.id != h.id
                    && d * R_EARTH < MAX_ROAD_M
                    && !around.iter().any(|k| k.id != h.id && k.id != g.id && k.dir.dist(h.dir).max(k.dir.dist(g.dir)) < d)
                    && (1..8).all(|i| {
                        // The same points from either end
                        let (a, b) = if h.id < g.id { (h, *g) } else { (*g, h) };
                        let p = a.dir.lerp(b.dir, i as f64 / 8.0).normalize();
                        (-15.0..1900.0).contains(&terrain_height(p.x, p.y, p.z, 45.0))
                    })
            })
            .copied()
            .collect();
        out.sort_by_key(|g| g.id);
        out
    })
}

fn road_kind_between(a: &CityHubInfo, b: &CityHubInfo) -> RoadKind {
    if a.tier.max(b.tier) >= SettlementTier::City && a.tier.min(b.tier) >= SettlementTier::Town {
        RoadKind::Highway
    } else {
        RoadKind::Arterial
    }
}

/// A road between two settlements, from gate to gate.
pub struct Trunk {
    pub from: CityHubInfo,
    pub to: CityHubInfo,
    pub kind: RoadKind,
    /// `x` and `z` are in the frame of `from`.
    pub pts: Vec<RoadPt>,
}

/// The road from `a` to `b` (`a.id < b.id`), if both ends could be given a gate.
pub fn trunk(a: &CityHubInfo, b: &CityHubInfo) -> Option<Rc<Trunk>> {
    cached!(512, ((u8, i32, i32), (u8, i32, i32)), (a.id, b.id), Option<Rc<Trunk>>, survey_trunk(a, b).map(Rc::new))
}

fn survey_trunk(a: &CityHubInfo, b: &CityHubInfo) -> Option<Trunk> {
    let (pa, pb) = (plan_of(a), plan_of(b));
    let ga = pa.gates.iter().find(|g| g.to.id == b.id)?;
    let gb = pb.gates.iter().find(|g| g.to.id == a.id)?;
    let end = |p: &CityPlan, g: &Gate| {
        let n = &p.nodes[g.node as usize];
        let sb = n.arms.iter().find(|q| matches!(q.to, ArmTo::Gate(i) if p.gates[i as usize].to.id == g.to.id))?.setback;
        let (c, s) = (g.angle.cos(), g.angle.sin());
        let to = |r: f64| dir_to_tangent(a.dir, a.east, a.north, p.dir_at(n.x + c * r, n.z + s * r));
        let (p0, p1) = (to(sb), to(sb + 30.0));
        let l = (p1.0 - p0.0).hypot(p1.1 - p0.1);
        Some((p0, ((p1.0 - p0.0) / l, (p1.1 - p0.1) / l)))
    };
    let ((p0, t0), (p3, t3)) = (end(&pa, ga)?, end(&pb, gb)?);
    let d = (p3.0 - p0.0).hypot(p3.1 - p0.1);
    let h = d * 0.32;
    let bow = (hash3a(a.id.1, b.id.1, 1, a.seed() ^ b.seed()) - 0.5) * 0.16 * d;
    let side = (-(p3.1 - p0.1) / d.max(1.0) * bow, (p3.0 - p0.0) / d.max(1.0) * bow);
    let (q0, q3) = ((p0.0 + t0.0 * 24.0, p0.1 + t0.1 * 24.0), (p3.0 + t3.0 * 24.0, p3.1 + t3.1 * 24.0));
    let (c1, c2) = ((q0.0 + t0.0 * h + side.0, q0.1 + t0.1 * h + side.1), (q3.0 + t3.0 * h + side.0, q3.1 + t3.1 * h + side.1));
    let bez = |t: f64| {
        let o = 1.0 - t;
        let f = |a: f64, b: f64, c: f64, d: f64| o * o * o * a + 3.0 * o * o * t * b + 3.0 * o * t * t * c + t * t * t * d;
        (f(q0.0, c1.0, c2.0, q3.0), f(q0.1, c1.1, c2.1, q3.1))
    };
    let n = ((d * 1.06 / 15.0) as usize).max(4);
    let line = std::iter::once(p0)
        .chain(std::iter::once((p0.0 + t0.0 * 12.0, p0.1 + t0.1 * 12.0)))
        .chain((0..=n).map(|i| bez(i as f64 / n as f64)))
        .chain(std::iter::once((p3.0 + t3.0 * 12.0, p3.1 + t3.1 * 12.0)))
        .chain(std::iter::once(p3));
    let kind = ga.kind;
    let mut pts: Vec<RoadPt> = Vec::with_capacity(n + 5);
    for (x, z) in line {
        let s = pts.last().map_or(0.0, |p| p.s_along + (x - p.x).hypot(z - p.z));
        let dir = tangent_to_dir(a.dir, a.east, a.north, x, z);
        let gh = terrain_height(dir.x, dir.y, dir.z, 5.45);
        // Near either town the junction there uses the survey, so the road has to as well
        let (near, far) = if s < d * 0.5 { (&pa, &pb) } else { (&pb, &pa) };
        let known = near.ground_near(dir).or_else(|| far.ground_near(dir));
        let (slope, river) = known.map_or_else(
            || {
                let e = dir.add(a.east.add(a.north).scale(8.0 / R_EARTH)).normalize();
                let sl = (terrain_height(e.x, e.y, e.z, 5.45) - gh).abs() / 11.3;
                (sl, terrain_features(dir.x, dir.y, dir.z, gh, sl, terrain_moisture(dir.x, dir.y, dir.z)).river)
            },
            |g| (g.slope, g.river),
        );
        pts.push(RoadPt::new(x, z, dir, gh, slope, river, kind, s));
    }
    raise_bridges(&mut pts, kind);
    Some(Trunk { from: *a, to: *b, kind, pts })
}

/// The road behind a gate, unless the other end found no room for it.
pub fn gate_trunk(p: &CityPlan, gate: usize) -> Option<Rc<Trunk>> {
    let to = &p.gates[gate].to;
    if p.hub.id < to.id { trunk(&p.hub, to) } else { trunk(to, &p.hub) }
}

/// Roads between settlements that may pass within `reach` of `p`.
pub fn trunks_near(p: DVec3, reach: f64) -> Vec<Rc<Trunk>> {
    let hubs = settlements_around(sphere_dir_to_tile_key(p, 11), 4);
    let mut out = Vec::new();
    for a in &hubs {
        let (ax, az) = dir_to_tangent(p, hub_e(p), hub_n(p), a.dir);
        for b in hubs.iter().filter(|b| a.id < b.id && a.dir.dist(b.dir) * R_EARTH < MAX_ROAD_M) {
            let (bx, bz) = dir_to_tangent(p, hub_e(p), hub_n(p), b.dir);
            let d = (bx - ax).hypot(bz - az);
            if seg_dist((ax, az), (bx, bz), 0.0, 0.0).0 > reach + 0.12 * d + a.radius.max(b.radius) * 1.3
                || !road_neighbours(a).iter().any(|g| g.id == b.id)
            {
                continue;
            }
            if let Some(t) = trunk(a, b) {
                if t.pts.iter().step_by(8).any(|q| q.d.dist(p) * R_EARTH < reach + 130.0) {
                    out.push(t);
                }
            }
        }
    }
    out
}

fn hub_e(p: DVec3) -> DVec3 {
    crate::settlement::hub_frame(p).0
}
fn hub_n(p: DVec3) -> DVec3 {
    crate::settlement::hub_frame(p).1
}

// ---------------------------------------------------------------------------------------------------------
// The plan
// ---------------------------------------------------------------------------------------------------------

thread_local! {
    static PLANS: RefCell<(u64, HashMap<(u8, i32, i32), (u64, Rc<CityPlan>)>)> = Default::default();
}

const MAX_PLANS: usize = 32;

/// The plan of a settlement. The last few dozen are kept.
pub fn plan_of(hub: &CityHubInfo) -> Rc<CityPlan> {
    if let Some(p) = plan_if_ready(hub) {
        return p;
    }
    let p = Rc::new(CityPlan::draw(hub));
    PLANS.with(|c| {
        let (now, map) = &mut *c.borrow_mut();
        if map.len() >= MAX_PLANS {
            let old = map.iter().min_by_key(|e| e.1 .0).map(|e| *e.0).unwrap();
            map.remove(&old);
        }
        map.insert(hub.id, (*now, p.clone()));
    });
    p
}

pub fn plan_if_ready(hub: &CityHubInfo) -> Option<Rc<CityPlan>> {
    PLANS.with(|c| {
        let (now, map) = &mut *c.borrow_mut();
        *now += 1;
        map.get_mut(&hub.id).map(|e| {
            e.0 = *now;
            e.1.clone()
        })
    })
}

/// Plans of the settlements whose surveyed ground comes within `reach` of `p`.
pub fn plans_near(p: DVec3, reach: f64) -> Vec<Rc<CityPlan>> {
    settlements_around(sphere_dir_to_tile_key(p, 11), 1)
        .iter()
        .filter(|h| h.dir.dist(p) * R_EARTH < extent_of(h) * 1.2 + reach)
        .map(plan_of)
        .collect()
}

fn extent_of(h: &CityHubInfo) -> f64 {
    h.radius * 1.42 + 140.0
}

/// Residents and jobs of one building, from its floor space.
fn capacity(arch: u8, zone: UrbanZone, width: f64, height: f64, r: f64) -> (u32, u32) {
    let floors = width * width * 0.55 * (height / 3.3).floor().max(1.0);
    match (arch, zone) {
        (5 | 6 | 8, _) => (3 + (r * 3.0) as u32, 0),
        (3, _) => (3 + (floors / 160.0) as u32, 2 + (floors / 90.0) as u32),
        (_, UrbanZone::Residential) => ((floors / 27.0) as u32, (floors / 900.0) as u32),
        // Neon towers mix flats into the upper storeys
        (12 | 13 | 14, _) => ((floors * 0.5 / 27.0) as u32, (floors * 0.5 / 24.0) as u32),
        (_, UrbanZone::Industrial) => (0, (floors / 45.0) as u32 + 6),
        _ => (0, (floors / 24.0) as u32 + 4),
    }
}

impl CityPlan {
    pub fn dir_at(&self, x: f64, z: f64) -> DVec3 {
        tangent_to_dir(self.hub.dir, self.hub.east, self.hub.north, x, z)
    }

    pub fn local(&self, d: DVec3) -> (f64, f64) {
        dir_to_tangent(self.hub.dir, self.hub.east, self.hub.north, d)
    }

    fn cell(&self, x: f64, z: f64) -> Option<usize> {
        let (i, j) = (((x + self.extent) / self.step).round(), ((z + self.extent) / self.step).round());
        let n = self.dim as f64;
        ((0.0..n).contains(&i) && (0.0..n).contains(&j)).then(|| j as usize * self.dim + i as usize)
    }

    pub fn ring_at(&self, x: f64, z: f64) -> f64 {
        self.cell(x, z).map_or(f64::INFINITY, |i| self.ring[i])
    }

    pub fn zone_at(&self, x: f64, z: f64) -> MapZone {
        self.cell(x, z).map_or(MapZone::None, |i| self.zones[i])
    }

    /// Zone with smooth outlines instead of the squares of the survey grid.
    fn zone_blended(&self, x: f64, z: f64) -> MapZone {
        let (fx, fz) = ((x + self.extent) / self.step, (z + self.extent) / self.step);
        let (i, j) = (fx.floor(), fz.floor());
        let (tx, tz) = (fx - i, fz - j);
        let mut votes = [0.0; 7];
        let mut best = MapZone::None;
        for (di, dj, w) in [(0.0, 0.0, (1.0 - tx) * (1.0 - tz)), (1.0, 0.0, tx * (1.0 - tz)), (0.0, 1.0, (1.0 - tx) * tz), (1.0, 1.0, tx * tz)] {
            let q = self.zone_at((i + di) * self.step - self.extent, (j + dj) * self.step - self.extent);
            votes[q as usize] += w;
            if votes[q as usize] > votes[best as usize] {
                best = q;
            }
        }
        best
    }

    /// Bilinear survey lookup; `None` off the sheet.
    pub fn ground_at(&self, x: f64, z: f64) -> Option<Ground> {
        let (fx, fz) = ((x + self.extent) / self.step, (z + self.extent) / self.step);
        let n = (self.dim - 1) as f64;
        if !(0.0..n).contains(&fx) || !(0.0..n).contains(&fz) {
            return None;
        }
        let (i, j) = (fx as usize, fz as usize);
        let (tx, tz) = (fx - i as f64, fz - j as f64);
        let mut g = Ground::default();
        for (di, dj, w) in [(0, 0, (1.0 - tx) * (1.0 - tz)), (1, 0, tx * (1.0 - tz)), (0, 1, (1.0 - tx) * tz), (1, 1, tx * tz)] {
            let c = &self.ground[(j + dj) * self.dim + i + di];
            g.h += c.h * w;
            g.slope += c.slope * w;
            g.grad_x += c.grad_x * w;
            g.grad_z += c.grad_z * w;
            g.river += c.river * w;
            g.canyon += c.canyon * w;
            g.moist += c.moist * w;
        }
        Some(g)
    }

    pub fn ground_near(&self, d: DVec3) -> Option<Ground> {
        if d.dist(self.hub.dir) * R_EARTH > self.extent * 1.45 {
            return None;
        }
        let (x, z) = self.local(d);
        self.ground_at(x, z)
    }

    /// Built-up density (0..1), smooth, for the ground colour and distant views.
    pub fn density(&self, d: DVec3) -> f64 {
        if d.dist(self.hub.dir) * R_EARTH > self.extent * 1.45 {
            return 0.0;
        }
        let (x, z) = self.local(d);
        let (fx, fz) = ((x + self.extent) / self.step, (z + self.extent) / self.step);
        let n = (self.dim - 1) as f64;
        if !(0.0..n).contains(&fx) || !(0.0..n).contains(&fz) {
            return 0.0;
        }
        let (i, j) = (fx as usize, fz as usize);
        let (tx, tz) = (fx - i as f64, fz - j as f64);
        let at = |i: usize, j: usize| {
            let k = j * self.dim + i;
            let base = match self.zones[k] {
                MapZone::None => 0.0,
                MapZone::CommercialCore => 1.0,
                MapZone::CommercialStrip => 0.86,
                MapZone::InnerResidential => 0.66,
                MapZone::OuterResidential => 0.44,
                MapZone::Park => 0.12,
                MapZone::Industrial => 0.62,
            };
            base * [0.55, 0.75, 0.95, 1.0][self.hub.tier as usize] * (1.0 - smoothstep(0.82, 1.04, self.ring[k]) * 0.7)
        };
        (at(i, j) * (1.0 - tx) + at(i + 1, j) * tx) * (1.0 - tz) + (at(i, j + 1) * (1.0 - tx) + at(i + 1, j + 1) * tx) * tz
    }

    /// Deck of one street, sampled where cells and vehicles need it.
    pub fn profile(&self, edge: usize) -> &[RoadPt] {
        let e = &self.edges[edge];
        e.profile.get_or_init(|| self.deck(e.pts.iter().map(|p| (p[0], p[1])), e.kind))
    }

    pub fn deck(&self, line: impl Iterator<Item = (f64, f64)>, kind: RoadKind) -> Vec<RoadPt> {
        let mut out: Vec<RoadPt> = Vec::new();
        for (x, z) in line {
            let s = out.last().map_or(0.0, |p| p.s_along + (x - p.x).hypot(z - p.z));
            let d = self.dir_at(x, z);
            let g = self.ground_at(x, z).unwrap_or_default();
            out.push(RoadPt::new(x, z, d, terrain_height(d.x, d.y, d.z, 5.45), g.slope, g.river, kind, s));
        }
        raise_bridges(&mut out, kind);
        out
    }

    /// Height of the pavement at a junction.
    pub fn node_height(&self, node: usize) -> f64 {
        let n = &self.nodes[node];
        let d = self.dir_at(n.x, n.z);
        terrain_height(d.x, d.y, d.z, 5.45) + road_base_lift(self.ground_at(n.x, n.z).map_or(0.0, |g| g.slope)) + 0.015
    }

    pub fn lots(&self) -> &Lots {
        self.lots.get_or_init(|| self.allot())
    }

    fn draw(hub: &CityHubInfo) -> CityPlan {
        let extent = extent_of(hub);
        let step = [34.0, 44.0, 52.0, 58.0][hub.tier as usize];
        let dim = (2.0 * extent / step).ceil() as usize + 1;
        let mut p = CityPlan {
            hub: *hub,
            extent,
            step,
            dim,
            ground: Vec::new(),
            ring: Vec::new(),
            zones: Vec::new(),
            nodes: Vec::new(),
            edges: Vec::new(),
            gates: Vec::new(),
            rails: Vec::new(),
            stations: Vec::new(),
            landmarks: Vec::new(),
            spurs: Vec::new(),
            harbour: None,
            skyway: Vec::new(),
            roads: SegGrid::default(),
            tracks: SegGrid::default(),
            low_ramps: Vec::new(),
            lots: OnceCell::new(),
        };
        p.survey();
        p.spread();
        p.zone();
        // The railway comes first: it bends least
        p.stations = stations_of(hub);
        let hubs = settlements_around(tile_of(hub), 3);
        p.rails = plan_routes(&hubs, hub.dir, hub.east, hub.north, extent);
        for w in p.rails.iter().flat_map(|r| r.pts.windows(2)) {
            p.tracks.push(Seg { a: w[0], b: w[1], half_w: 0.0, edge: u32::MAX, s0: 0.0 });
        }
        if hub.is_neon() {
            p.skyway = crate::skyway::skyway_lines(hub);
        }
        p.low_ramps = p.skyway.iter().flat_map(|l| l.pts.iter()).filter(|q| q.1 - q.2 < 5.6).map(|q| p.local(q.0)).collect();
        p.site_landmarks();
        p.lay_streets();
        p.connect_spurs();
        p.site_harbour();
        p.set_signals();
        p.green_gaps();
        p
    }

    /// Land no street reaches, mostly along the railway, becomes parkland; at the rim it stays country.
    fn green_gaps(&mut self) {
        for k in 0..self.zones.len() {
            let at = |i: usize| i as f64 * self.step - self.extent;
            if self.zones[k] != MapZone::None && self.roads.clear(at(k % self.dim), at(k / self.dim), 39.0) {
                self.zones[k] = if self.ring[k] > 0.84 { MapZone::None } else { MapZone::Park };
            }
        }
    }

    /// Traffic lights on main roads, at big junctions and in the shopping streets. Opposite arms share a phase.
    fn set_signals(&mut self) {
        for i in 0..self.nodes.len() {
            let n = &self.nodes[i];
            let busy = n.arms.iter().any(|a| a.kind != RoadKind::Local) || n.arms.len() >= 5
                || matches!(self.zone_at(n.x, n.z), MapZone::CommercialCore | MapZone::CommercialStrip);
            if n.roundabout || n.arms.len() < 3 || !busy {
                continue;
            }
            let axis = n.arms[0].angle;
            for a in &mut self.nodes[i].arms {
                a.signal = Some(((a.angle - axis).cos().abs() < 0.7071) as u8);
            }
        }
    }

    fn survey(&mut self) {
        let n = self.dim;
        let pos = |i: usize| -self.extent + i as f64 * self.step;
        let dirs: Vec<DVec3> = (0..n * n).map(|k| self.dir_at(pos(k % n), pos(k / n))).collect();
        let h: Vec<f64> = dirs.iter().map(|d| terrain_height(d.x, d.y, d.z, 25.0)).collect();
        self.ground = (0..n * n)
            .map(|k| {
                let (i, j) = (k % n, k / n);
                let span = |lo: usize, hi: usize, w: usize| (h[hi] - h[lo]) / (w as f64 * self.step);
                let (i0, i1) = (i.saturating_sub(1), (i + 1).min(n - 1));
                let (j0, j1) = (j.saturating_sub(1), (j + 1).min(n - 1));
                let gx = span(j * n + i0, j * n + i1, i1 - i0);
                let gz = span(j0 * n + i, j1 * n + i, j1 - j0);
                let slope = gx.abs().max(gz.abs());
                let d = dirs[k];
                let moist = terrain_moisture(d.x, d.y, d.z);
                let f = terrain_features(d.x, d.y, d.z, h[k], slope, moist);
                Ground { h: h[k], slope, grad_x: gx, grad_z: gz, river: f.river, canyon: f.canyon, moist }
            })
            .collect();
    }

    /// Spread from the centre over the cheapest ground until the town has the land it needs.
    fn spread(&mut self) {
        let n = self.dim;
        let mut cost = vec![f64::INFINITY; n * n];
        let mid = (n / 2, n / 2);
        let start = (0..n * n)
            .filter(|&k| self.ground[k].buildable())
            .min_by_key(|&k| {
                let (dx, dz) = ((k % n).abs_diff(mid.0), (k / n).abs_diff(mid.1));
                dx * dx + dz * dz
            });
        let Some(start) = start else {
            self.ring = cost;
            return;
        };
        cost[start] = 0.0;
        let mut open = BinaryHeap::from([(std::cmp::Reverse(0u64), start)]);
        while let Some((std::cmp::Reverse(c), k)) = open.pop() {
            if c as f64 * 0.01 > cost[k] + 0.02 {
                continue;
            }
            let (i, j) = ((k % n) as i32, (k / n) as i32);
            for (di, dj) in [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)] {
                let (a, b) = (i + di, j + dj);
                if a < 0 || b < 0 || a >= n as i32 || b >= n as i32 {
                    continue;
                }
                let m = b as usize * n + a as usize;
                let g = &self.ground[m];
                if g.h < 1.0 {
                    continue;
                }
                let toll = if g.buildable() { 1.0 + 5.0 * g.slope } else { 4.5 };
                let next = cost[k] + self.step * (di as f64).hypot(dj as f64) * toll;
                if next < cost[m] {
                    cost[m] = next;
                    open.push((std::cmp::Reverse((next * 100.0) as u64), m));
                }
            }
        }
        // Every cell counts by how far out it lies
        let r = self.hub.radius;
        let mut land: Vec<f64> = (0..n * n).filter(|&k| self.ground[k].buildable() && cost[k].is_finite()).map(|k| cost[k]).collect();
        land.sort_by(f64::total_cmp);
        let want = (PI * r * r * 0.92 / (self.step * self.step)) as usize;
        let limit = land[want.min(land.len()) - 1].clamp(r * 0.5, r * 1.40);
        self.ring = (0..n * n).map(|k| if self.ground[k].buildable() { cost[k] / limit } else { f64::INFINITY }).collect();
    }

    fn zone(&mut self) {
        let n = self.dim;
        let tier = self.hub.tier;
        self.zones = (0..n * n)
            .map(|k| {
                let q = self.ring[k];
                if q > 1.0 {
                    return MapZone::None;
                }
                let (x, z) = (-self.extent + (k % n) as f64 * self.step, -self.extent + (k / n) as f64 * self.step);
                let off = angle_gap(z.atan2(x), self.hub.industrial_angle);
                match tier {
                    SettlementTier::Village if q < 0.24 => MapZone::CommercialStrip,
                    SettlementTier::Village => MapZone::OuterResidential,
                    SettlementTier::Town if q < 0.36 => MapZone::CommercialStrip,
                    SettlementTier::Town if q > 0.66 && off < 0.52 => MapZone::Industrial,
                    SettlementTier::Town => MapZone::OuterResidential,
                    _ if q > 0.62 && off < 0.56 => MapZone::Industrial,
                    _ if q > 0.54 && off < 0.62 => MapZone::Park,
                    _ if q < 0.27 => MapZone::CommercialCore,
                    _ if q < 0.52 => MapZone::CommercialStrip,
                    _ if q < 0.78 => MapZone::InnerResidential,
                    _ => MapZone::OuterResidential,
                }
            })
            .collect();
    }

    fn rail_dist(&self, x: f64, z: f64) -> f64 {
        self.rails.iter().map(|r| r.dist_to(x, z)).fold(f64::MAX, f64::min)
    }

    fn site_landmarks(&mut self) {
        let (r, seed) = (self.hub.radius, self.hub.seed());
        let ia = self.hub.industrial_angle;
        let rnd = |k: i32| hash3a(k, 3, 29, seed);
        let side = if self.stations.first().map_or(true, |s| (s.z.atan2(s.x) - ia).sin() > 0.0) { 1.0 } else { -1.0 };
        // (slot, bearing, distance, radius): sight, stadium, heavy industry, outlying facility
        let mut slots: Vec<(u8, f64, f64, f64)> = Vec::new();
        match self.hub.tier {
            SettlementTier::Village => {
                if rnd(9) < 0.3 {
                    slots.push((5, ia - 0.9, r * 1.12, 38.0));
                }
            }
            SettlementTier::Town => {
                slots.push((0, ia - side * PI * (0.48 + 0.16 * rnd(0)), r * 0.42, 34.0));
                slots.push((5, ia - 0.95, r * 1.08, 38.0));
            }
            _ => {
                slots.push((0, ia - side * PI * (0.48 + 0.16 * rnd(0)), r * (0.24 + 0.08 * rnd(1)), 34.0));
                slots.push((1, ia + PI * (1.38 + 0.14 * rnd(1)), r * (0.62 + 0.12 * rnd(2)), 52.0));
                slots.push((3, ia + (rnd(0) - 0.5) * 0.3, r * 0.92, 44.0));
                slots.push((5, ia - 0.85 + (rnd(2) - 0.5) * 0.2, r * 1.06, 38.0));
            }
        }
        for (slot, ang, dist, radius) in slots {
            let spot = (0..17).find_map(|t| {
                let ta = t as f64 * 0.785 + slot as f64;
                let tr = if t == 0 { 0.0 } else { 40.0 + ((t - 1) / 8) as f64 * 50.0 };
                let (x, z) = (ang.cos() * dist + ta.cos() * tr, ang.sin() * dist + ta.sin() * tr);
                let g = self.ground_at(x, z)?;
                (g.buildable()
                    && self.rail_dist(x, z) >= radius + 12.0
                    && self.stations.iter().all(|s| (s.x - x).hypot(s.z - z) > radius + 52.0)
                    && self.landmarks.iter().all(|l| (l.x - x).hypot(l.z - z) > radius + l.radius + 110.0))
                .then_some((x, z))
            });
            if let Some((x, z)) = spot {
                self.landmarks.push(LandmarkSite { slot, x, z, radius });
            }
        }
    }

    // -------------------------------------------------------------------------------------- Streets

    fn lay_streets(&mut self) {
        let hub = self.hub;
        let seed = hub.seed();
        let gap = [68.0, 98.0, 106.0, 112.0][hub.tier as usize];
        // Streets run along and across the lie of the land; on the flat any direction will do
        let (mut gx, mut gz) = (0.0, 0.0);
        for (g, q) in self.ground.iter().zip(&self.ring) {
            if *q < 0.8 {
                gx += g.grad_x;
                gz += g.grad_z;
            }
        }
        let turn = if gx.hypot(gz) > 0.5 { gz.atan2(gx) } else { hash3a(1, 2, 3, seed) * PI };
        let (ca, sa) = (turn.cos(), turn.sin());
        let m = (self.extent / gap) as i32 + 1;
        let w = (2 * m + 1) as usize;
        let mut at: Vec<Option<usize>> = vec![None; w * w];
        let mut nodes: Vec<(f64, f64)> = Vec::new();
        for j in -m..=m {
            for i in -m..=m {
                let (u, v) = (i as f64 * gap, j as f64 * gap);
                let d = self.dir_at(u, v);
                let warp = |s: i32| grad_fbm3(d.x * 520.0, d.y * 520.0, d.z * 520.0, SEED + s, 2, 0.0, 0.0) * gap * 0.42;
                let jit = |k: i32| (hash3a(i, j, k, seed) - 0.5) * gap * 0.30;
                let (u, v) = (u + warp(3109) + jit(3), v + warp(4217) + jit(7));
                let (x, z) = (u * ca - v * sa, u * sa + v * ca);
                let ok = self.ring_at(x, z) <= 1.0
                    && self.ground_at(x, z).is_some_and(|g| g.buildable())
                    && self.tracks.clear(x, z, 24.0)
                    && self.stations.iter().all(|s| (s.x - x).hypot(s.z - z) > 52.0)
                    && self.landmarks.iter().all(|l| (l.x - x).hypot(l.z - z) > l.radius + 16.0);
                if ok {
                    at[((j + m) as usize) * w + (i + m) as usize] = Some(nodes.len());
                    nodes.push((x, z));
                }
            }
        }
        let mut edges: Vec<(usize, usize, RoadKind)> = Vec::new();
        let get = |i: i32, j: i32| if i.abs() <= m && j.abs() <= m { at[((j + m) as usize) * w + (i + m) as usize] } else { None };
        let main = |line: i32| match hub.tier {
            SettlementTier::Village => false,
            SettlementTier::Town => line == 0,
            _ => line.rem_euclid(3) == 0,
        };
        let mut incident: Vec<Vec<usize>> = vec![Vec::new(); nodes.len()];
        let mut try_add = |edges: &mut Vec<(usize, usize, RoadKind)>, a: usize, b: usize, kind: RoadKind| {
            let (p, q) = (nodes[a], nodes[b]);
            let ang = (q.1 - p.1).atan2(q.0 - p.0);
            let sharp = |n: usize, ang: f64| {
                incident[n].iter().any(|&e: &usize| {
                    let o = if edges[e].0 == n { edges[e].1 } else { edges[e].0 };
                    angle_gap(ang, (nodes[o].1 - nodes[n].1).atan2(nodes[o].0 - nodes[n].0)) < 0.76
                })
            };
            if sharp(a, ang) || sharp(b, ang + PI) || !self.street_fits(p, q, kind) {
                return;
            }
            // Only streets of the neighbouring blocks can be in the way
            let crossed = edges.iter().any(|&(c, d, _)| {
                c != a && c != b && d != a && d != b && (nodes[c].0 - p.0).abs() < 400.0 && (nodes[c].1 - p.1).abs() < 400.0
                    && cross_at(p, q, nodes[c], nodes[d]).is_some()
            });
            if !crossed {
                incident[a].push(edges.len());
                incident[b].push(edges.len());
                edges.push((a, b, kind));
            }
        };
        // Main streets first
        for want_main in [true, false] {
            for j in -m..=m {
                for i in -m..=m {
                    let Some(a) = get(i, j) else { continue };
                    for (b, line, k) in [(get(i + 1, j), j, 31), (get(i, j + 1), i, 47)] {
                        let Some(b) = b else { continue };
                        if main(line) != want_main || (!want_main && hash3a(i, j, k, seed) < 0.10) {
                            continue;
                        }
                        try_add(&mut edges, a, b, if want_main { RoadKind::Arterial } else { RoadKind::Local });
                    }
                }
            }
        }
        for j in -m..m {
            for i in -m..m {
                let r = hash3a(i, j, 67, seed);
                let pair = if r < 0.10 { (get(i, j), get(i + 1, j + 1)) } else if r > 0.90 { (get(i + 1, j), get(i, j + 1)) } else { continue };
                if let (Some(a), Some(b)) = pair {
                    try_add(&mut edges, a, b, RoadKind::Local);
                }
            }
        }
        // Keep the part of town that hangs together, without dead ends
        let n = nodes.len();
        let mut group: Vec<usize> = (0..n).collect();
        fn root(g: &mut [usize], mut i: usize) -> usize {
            while g[i] != i {
                g[i] = g[g[i]];
                i = g[i];
            }
            i
        }
        for e in &edges {
            let (a, b) = (root(&mut group, e.0), root(&mut group, e.1));
            group[a] = b;
        }
        let mut size = vec![0usize; n];
        for i in 0..n {
            let r = root(&mut group, i);
            size[r] += 1;
        }
        let Some(biggest) = (0..n).max_by_key(|&i| size[i]) else { return };
        let mut alive: Vec<bool> = edges.iter().map(|e| root(&mut group, e.0) == biggest).collect();
        loop {
            let mut deg = vec![0; n];
            for (e, _) in edges.iter().zip(&alive).filter(|e| *e.1) {
                deg[e.0] += 1;
                deg[e.1] += 1;
            }
            let mut changed = false;
            for (k, e) in edges.iter().enumerate() {
                if alive[k] && (deg[e.0] == 1 || deg[e.1] == 1) {
                    alive[k] = false;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        let kept: Vec<(usize, usize, RoadKind)> = edges.iter().zip(&alive).filter(|e| *e.1).map(|e| *e.0).collect();
        // A hamlet strung along one lane has no loop to keep
        let kept = if kept.is_empty() { edges.into_iter().filter(|e| root(&mut group, e.0) == biggest).collect() } else { kept };
        let mut index = vec![u32::MAX; n];
        for (k, &(a, b, kind)) in kept.iter().enumerate() {
            for i in [a, b] {
                if index[i] == u32::MAX {
                    index[i] = self.nodes.len() as u32;
                    self.nodes.push(PlanNode { x: nodes[i].0, z: nodes[i].1, arms: Vec::new(), roundabout: false });
                }
            }
            let (ia, ib) = (index[a], index[b]);
            let ang = (nodes[b].1 - nodes[a].1).atan2(nodes[b].0 - nodes[a].0);
            for (i, angle) in [(ia, ang), (ib, ang + PI)] {
                self.nodes[i as usize].arms.push(Arm { to: ArmTo::Edge(k as u32), angle: angle.rem_euclid(TAU), kind, setback: 0.0, signal: None });
            }
        }
        self.open_gates();
        self.shape_junctions();
        self.edges = kept
            .iter()
            .enumerate()
            .map(|(k, &(a, b, kind))| self.draw_edge(k as u32, index[a], index[b], kind))
            .collect();
        for (k, e) in self.edges.iter().enumerate() {
            for w in e.pts.windows(2) {
                self.roads.push(Seg { a: (w[0][0], w[0][1]), b: (w[1][0], w[1][1]), half_w: kind_w(e.kind), edge: k as u32, s0: w[0][2] });
            }
        }
        for n in &self.nodes {
            let r = n.arms.iter().map(|a| a.setback).fold(0.0, f64::max);
            if n.arms.len() > 2 {
                self.roads.push(Seg { a: (n.x, n.z), b: (n.x + 0.01, n.z), half_w: r + if n.roundabout { 1.0 } else { -2.0 }, edge: u32::MAX, s0: 0.0 });
            }
        }
        for g in &self.gates {
            let n = &self.nodes[g.node as usize];
            let far = (n.x + g.angle.cos() * 420.0, n.z + g.angle.sin() * 420.0);
            self.roads.push(Seg { a: (n.x, n.z), b: far, half_w: kind_w(g.kind) + 6.0, edge: u32::MAX, s0: 0.0 });
        }
    }

    /// May a street run straight from `p` to `q`?
    fn street_fits(&self, p: (f64, f64), q: (f64, f64), kind: RoadKind) -> bool {
        let l = (q.0 - p.0).hypot(q.1 - p.1);
        if !(42.0..300.0).contains(&l) {
            return false;
        }
        let k = (l / 18.0).ceil() as usize;
        for i in 1..k {
            let t = i as f64 / k as f64;
            let (x, z) = (p.0 + (q.0 - p.0) * t, p.1 + (q.1 - p.1) * t);
            let Some(g) = self.ground_at(x, z) else { return false };
            let wet = g.river > 0.06;
            // Side streets do not cross rivers; main streets get a bridge
            if g.h < if wet { 2.0 } else { 22.0 } || g.slope > 0.15 || g.canyon > 0.15 || (wet && kind == RoadKind::Local) {
                return false;
            }
            if self.landmarks.iter().any(|s| (s.x - x).hypot(s.z - z) < s.radius + kind.half_width() + 2.0)
                || self.stations.iter().any(|s| (s.x - x).hypot(s.z - z) < 38.0)
                || self.low_ramps.iter().any(|r| (r.0 - x).hypot(r.1 - z) < 17.0 + kind.half_width())
            {
                return false;
            }
        }
        // Level crossings only at a decent angle
        let (dx, dz) = ((q.0 - p.0) / l, (q.1 - p.1) / l);
        self.rails.iter().all(|r| {
            r.pts.windows(2).all(|w| match cross_at(p, q, w[0], w[1]) {
                None => true,
                Some(_) => {
                    let (rx, rz) = (w[1].0 - w[0].0, w[1].1 - w[0].1);
                    ((dx * rz - dz * rx) / rx.hypot(rz).max(1e-6)).abs() > 0.5
                }
            })
        })
    }

    /// Pick a junction on the rim for every road out of town.
    fn open_gates(&mut self) {
        let lines: Vec<((f64, f64), (f64, f64), u32, u32)> = {
            let mut ends: HashMap<u32, Vec<u32>> = HashMap::new();
            for (i, n) in self.nodes.iter().enumerate() {
                for a in &n.arms {
                    if let ArmTo::Edge(e) = a.to {
                        ends.entry(e).or_default().push(i as u32);
                    }
                }
            }
            ends.values()
                .map(|v| {
                    let p = |i: u32| (self.nodes[i as usize].x, self.nodes[i as usize].z);
                    (p(v[0]), p(v[1]), v[0], v[1])
                })
                .collect()
        };
        for to in road_neighbours(&self.hub) {
            let (tx, tz) = self.local(to.dir);
            let l = tx.hypot(tz);
            let (ux, uz) = (tx / l, tz / l);
            let kind = road_kind_between(&self.hub, &to);
            let mut order: Vec<usize> = (0..self.nodes.len()).collect();
            let worth = |i: &usize| {
                let n = &self.nodes[*i];
                n.x * ux + n.z * uz - 0.6 * (n.x * uz - n.z * ux).abs()
            };
            order.sort_by(|a, b| worth(b).total_cmp(&worth(a)));
            let gate = order.into_iter().take(24).find_map(|i| {
                let n = &self.nodes[i];
                let ang = (tz - n.z).atan2(tx - n.x);
                let far = (n.x + ang.cos() * self.hub.radius.min(700.0), n.z + ang.sin() * self.hub.radius.min(700.0));
                let ok = n.arms.len() < 6
                    && n.arms.iter().all(|a| angle_gap(a.angle, ang) > 0.86)
                    && lines.iter().all(|s| s.2 == i as u32 || s.3 == i as u32 || cross_at((n.x, n.z), far, s.0, s.1).is_none())
                    && self.stations.iter().all(|s| seg_dist((n.x, n.z), far, s.x, s.z).0 > 60.0)
                    && self.landmarks.iter().all(|s| seg_dist((n.x, n.z), far, s.x, s.z).0 > s.radius + 14.0);
                ok.then_some((i, ang))
            });
            if let Some((i, angle)) = gate {
                let id = self.gates.len() as u32;
                self.nodes[i].arms.push(Arm { to: ArmTo::Gate(id), angle: angle.rem_euclid(TAU), kind, setback: 0.0, signal: None });
                self.gates.push(Gate { to, node: i as u32, angle, kind });
            }
        }
    }

    fn shape_junctions(&mut self) {
        let seed = self.hub.seed();
        let neon = self.hub.is_neon();
        for (ni, n) in self.nodes.iter_mut().enumerate() {
            n.arms.sort_by(|a, b| a.angle.total_cmp(&b.angle));
            let m = n.arms.len();
            if m < 2 {
                continue;
            }
            if m == 2 {
                // A bend: both streets meet along the bisector
                let (a, b) = (n.arms[0], n.arms[1]);
                let t = (a.angle.sin() - b.angle.sin()).atan2(a.angle.cos() - b.angle.cos());
                n.arms[0].angle = t.rem_euclid(TAU);
                n.arms[1].angle = (t + PI).rem_euclid(TAU);
                if a.kind != b.kind {
                    n.arms[0].setback = 8.5;
                    n.arms[1].setback = 8.5;
                    n.arms.sort_by(|a, b| a.angle.total_cmp(&b.angle));
                }
                continue;
            }
            let highway = n.arms.iter().any(|a| a.kind == RoadKind::Highway);
            n.roundabout = highway || (neon && m >= 5) || (m >= 4 && hash3a(ni as i32, m as i32, 91, seed) > 0.94);
            if n.roundabout {
                let sb = roundabout_dims(m, highway).3;
                n.arms.iter_mut().for_each(|a| a.setback = sb);
                continue;
            }
            let arms = n.arms.clone();
            for (i, arm) in n.arms.iter_mut().enumerate() {
                let hw = arm.kind.half_width();
                let need = |o: &Arm, da: f64| {
                    if (da - PI).abs() < 0.30 {
                        hw * 1.35 + 2.4
                    } else {
                        ((o.kind.half_width() + hw * da.cos()) / da.sin().abs().max(0.45)).max(hw) + 4.4
                    }
                };
                let (prev, next) = (&arms[(i + m - 1) % m], &arms[(i + 1) % m]);
                let req = need(prev, (arm.angle - prev.angle).rem_euclid(TAU)).max(need(next, (next.angle - arm.angle).rem_euclid(TAU)));
                arm.setback = req.clamp(hw * 1.45 + 2.4, if m >= 5 { 24.0 } else { 17.5 });
            }
        }
    }

    fn draw_edge(&self, k: u32, a: u32, b: u32, kind: RoadKind) -> PlanEdge {
        let end = |i: u32| {
            let n = &self.nodes[i as usize];
            let arm = n.arms.iter().find(|q| q.to == ArmTo::Edge(k)).unwrap();
            let (c, s) = (arm.angle.cos(), arm.angle.sin());
            ((n.x + c * arm.setback, n.z + s * arm.setback), (c, s))
        };
        let ((p0, t0), (p3, t3)) = (end(a), end(b));
        let d = (p3.0 - p0.0).hypot(p3.1 - p0.1);
        let lead = 7.5f64.min(d * 0.2);
        let (q0, q3) = ((p0.0 + t0.0 * lead, p0.1 + t0.1 * lead), (p3.0 + t3.0 * lead, p3.1 + t3.1 * lead));
        let inner = (q3.0 - q0.0).hypot(q3.1 - q0.1);
        let h = (inner * 0.36).min(68.0);
        let (c1, c2) = ((q0.0 + t0.0 * h, q0.1 + t0.1 * h), (q3.0 + t3.0 * h, q3.1 + t3.1 * h));
        let n = ((inner / 13.0).ceil() as usize).max(3);
        let mut pts = vec![[p0.0, p0.1, 0.0]];
        let mut add = |x: f64, z: f64| {
            let l = pts[pts.len() - 1];
            let s = (x - l[0]).hypot(z - l[1]);
            if s > 0.3 {
                pts.push([x, z, l[2] + s]);
            }
        };
        for i in 0..=n {
            let (t, o) = (i as f64 / n as f64, 1.0 - i as f64 / n as f64);
            let f = |a: f64, b: f64, c: f64, d: f64| o * o * o * a + 3.0 * o * o * t * b + 3.0 * o * t * t * c + t * t * t * d;
            add(f(q0.0, c1.0, c2.0, q3.0), f(q0.1, c1.1, c2.1, q3.1));
        }
        add(p3.0, p3.1);
        let len = pts[pts.len() - 1][2];
        let (mx, mz) = ((p0.0 + p3.0) * 0.5, (p0.1 + p3.1) * 0.5);
        PlanEdge { a, b, kind, pts, len, ring: self.ring_at(mx, mz).min(1.2), profile: OnceCell::new() }
    }

    /// Nearest street to a point: `(distance to its centreline, edge, arc length)`.
    pub fn street_near(&self, x: f64, z: f64, reach: f64) -> Option<(f64, u32, f64)> {
        self.roads.nearest(x, z, reach)
    }

    /// Where the expressway ramps meet the ground.
    fn ramp_feet(&self) -> Vec<(f64, f64)> {
        self.skyway
            .iter()
            .filter(|l| !l.closed)
            .flat_map(|l| [&l.pts[0], &l.pts[l.pts.len() - 1]])
            .filter(|p| p.1 - p.2 < 0.5)
            .map(|p| self.local(p.0))
            .collect()
    }

    fn connect_spurs(&mut self) {
        let mut spurs = Vec::new();
        let ends = self
            .stations
            .iter()
            .map(|s| (s.forecourt(), RoadKind::Local))
            .chain(self.landmarks.iter().filter(|l| l.slot != 0).map(|l| ((l.x, l.z), if l.slot == 3 { RoadKind::Arterial } else { RoadKind::Local })))
            .chain(self.ramp_feet().into_iter().map(|p| (p, RoadKind::Arterial)));
        for ((x, z), kind) in ends {
            // The nearest street that can be reached without crossing the line or another plot
            let mut ways: Vec<(f64, u32, f64, f64)> = self
                .edges
                .iter()
                .enumerate()
                .flat_map(|(i, e)| {
                    [0.3, 0.5, 0.7].map(|f| {
                        let (ex, ez, ..) = e.at(e.len * f);
                        ((ex - x).hypot(ez - z), i as u32, ex, ez)
                    })
                })
                .filter(|w| w.0 < 420.0)
                .collect();
            ways.sort_by(|a, b| a.0.total_cmp(&b.0));
            let way = ways.into_iter().take(12).find(|&(d, _, ex, ez)| {
                let n = (d / 6.0).ceil() as usize;
                (1..n).all(|i| {
                    let t = i as f64 / n as f64;
                    let (px, pz) = (x + (ex - x) * t, z + (ez - z) * t);
                    self.tracks.clear(px, pz, 9.0)
                        && self.landmarks.iter().all(|l| (l.x, l.z) == (x, z) || (l.x - px).hypot(l.z - pz) > l.radius)
                        && self.ground_at(px, pz).is_some_and(|g| g.h > 12.0 && g.slope < 0.2)
                })
            });
            if let Some((d, edge, ex, ez)) = way {
                let hw = self.edges[edge as usize].kind.half_width();
                let n = (d / 13.0).ceil().max(2.0) as usize;
                // From the kerb of the street
                let t0 = (hw * 0.86 / d).min(0.4);
                let at = |t: f64| (ex + (x - ex) * t, ez + (z - ez) * t);
                spurs.push(Spur { pts: (0..=n).map(|i| at(t0 + (1.0 - t0) * i as f64 / n as f64)).collect(), kind });
            }
        }
        for s in &spurs {
            for w in s.pts.windows(2) {
                self.roads.push(Seg { a: w[0], b: w[1], half_w: s.kind.half_width(), edge: u32::MAX, s0: 0.0 });
            }
        }
        self.spurs = spurs;
    }

    /// A fishing harbour where the shore is close, gentle and within reach of a street.
    fn site_harbour(&mut self) {
        if !self.hub.is_coastal() {
            return;
        }
        let height = |x: f64, z: f64| {
            let d = self.dir_at(x, z);
            terrain_height(d.x, d.y, d.z, 5.45)
        };
        let mut shores: Vec<(f64, f64, f64, (f64, f64))> = Vec::new();
        for i in 0..72 {
            let a = i as f64 * TAU / 72.0;
            let (ux, uz) = (a.cos(), a.sin());
            // The survey finds the coast, the terrain its exact line
            let step = 20.0;
            let far = (self.extent * 1.3 / step) as i32;
            let Some(k) = (2..far).find(|&k| {
                let r = k as f64 * step;
                self.ground_at(ux * r, uz * r).map_or_else(|| height(ux * r, uz * r), |g| g.h) < -0.5
            }) else { continue };
            let (mut lo, mut hi) = ((k - 2) as f64 * step, k as f64 * step + 10.0);
            if height(ux * lo, uz * lo) < 0.8 || height(ux * hi, uz * hi) > 0.0 {
                continue;
            }
            for _ in 0..6 {
                let m = (lo + hi) * 0.5;
                if height(ux * m, uz * m) > 0.7 { lo = m } else { hi = m }
            }
            let (x, z) = (ux * lo, uz * lo);
            // Straight out to sea
            let g = (height(x + 14.0, z) - height(x - 14.0, z), height(x, z + 14.0) - height(x, z - 14.0));
            let l = g.0.hypot(g.1).max(1e-6);
            let out = (-g.0 / l, -g.1 / l);
            let at = |r: f64, f: f64| height(x + out.0 * f + out.1 * r, z + out.1 * f - out.0 * r);
            let land = [(-18.0, -10.0), (18.0, -10.0), (0.0, -20.0), (-18.0, -34.0), (18.0, -34.0), (0.0, -44.0)].map(|p| at(p.0, p.1));
            if land.iter().any(|h| !(0.3..11.0).contains(h)) || at(0.0, 30.0) > -1.0 {
                continue;
            }
            shores.push((lo, x, z, out));
        }
        shores.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (_, x, z, out) in shores.into_iter().take(12) {
            // The road ends on the landward side of the yard
            let (ex, ez) = (x - out.0 * 45.0, z - out.1 * 45.0);
            let Some((d, edge, s)) = self.street_near(ex, ez, 760.0) else { continue };
            let (sx, sz, ..) = self.edges[edge as usize].at(s);
            let n = (d / 12.0).ceil().max(2.0) as usize;
            let t0 = (self.edges[edge as usize].kind.half_width() * 0.86 / d).min(0.4);
            let at = |t: f64| (sx + (ex - sx) * t, sz + (ez - sz) * t);
            let pts: Vec<(f64, f64)> = (0..=n).map(|i| at(t0 + (1.0 - t0) * i as f64 / n as f64)).collect();
            let hs: Vec<f64> = pts.iter().map(|p| height(p.0, p.1)).collect();
            let passable = hs.iter().all(|h| *h > 0.6)
                && hs.windows(2).all(|w| (w[1] - w[0]).abs() < 12.0 * 0.19)
                && pts.iter().skip(1).all(|p| {
                    self.tracks.clear(p.0, p.1, 9.0) && self.landmarks.iter().all(|l| (l.x - p.0).hypot(l.z - p.1) > l.radius + 5.0)
                })
                && pts.iter().skip(3).all(|p| self.roads.clear(p.0, p.1, 4.0));
            if !passable {
                continue;
            }
            for w in pts.windows(2) {
                self.roads.push(Seg { a: w[0], b: w[1], half_w: RoadKind::Local.half_width(), edge: u32::MAX, s0: 0.0 });
            }
            self.harbour = Some((x, z, out, self.spurs.len()));
            self.spurs.push(Spur { pts, kind: RoadKind::Local });
            return;
        }
    }

    // -------------------------------------------------------------------------------------- Lots

    /// Does a square plot keep clear of everything already there?
    fn plot_free(&self, lot: &NeonLot, lots: &LotGrid, road_gap: f64, lot_gap: f64) -> bool {
        if lots.near(lot.x, lot.z, 56.0).any(|(_, o)| lot.overlaps(o, lot_gap)) {
            return false;
        }
        let c = lot.corners(0.0);
        let free = |x: f64, z: f64, half: f64| {
            self.roads.clear(x, z, half + road_gap) && self.tracks.clear(x, z, half + 7.4)
        };
        free(lot.x, lot.z, lot.width * 0.5)
            && (0..4).all(|i| {
                let (a, b) = (c[i], c[(i + 1) & 3]);
                free(a.0, a.1, 0.0) && free((a.0 + b.0) * 0.5, (a.1 + b.1) * 0.5, 0.0)
            })
            && c.iter().all(|p| self.ground_at(p.0, p.1).is_some_and(|g| g.h > 23.0 && g.slope < 0.125 && g.river < 0.07 && g.canyon < 0.12))
    }

    fn allot(&self) -> Lots {
        let hub = &self.hub;
        let seed = hub.seed();
        let neon = hub.is_neon();
        let mut out = Lots::default();
        if self.edges.is_empty() {
            return out;
        }
        let mut taken = LotGrid::default();
        let block = |x: f64, z: f64, w: f64| NeonLot { x, z, width: w, height: 0.0, rot: 0.0, base_h: 0.0, arch: 0 };
        for s in &self.stations {
            taken.push(block(s.x, s.z, 56.0));
        }
        for l in &self.landmarks {
            taken.push(block(l.x, l.z, l.radius.min(27.0) * 2.0));
            // Wider than one grid cell: ring the big ones
            if l.radius > 27.0 {
                for i in 0..8 {
                    let a = i as f64 * TAU / 8.0;
                    let r = l.radius - 16.0;
                    taken.push(block(l.x + a.cos() * r, l.z + a.sin() * r, 30.0));
                }
            }
        }
        for line in &self.skyway {
            for p in line.pts.iter() {
                let (x, z) = self.local(p.0);
                taken.push(block(x, z, 19.0));
            }
        }
        // Quotas: a home for everybody, work for a little over half of them
        let homes_wanted = hub.population;
        let (shop_wanted, plant_wanted) = match hub.tier {
            SettlementTier::Village => (hub.population / 5, 0),
            SettlementTier::Town => (hub.population * 38 / 100, hub.population * 14 / 100),
            _ => (hub.population * 46 / 100, hub.population * 8 / 100),
        };
        let (mut homes, mut shops, mut plants) = (0u32, 0u32, 0u32);

        let mut order: Vec<usize> = (0..self.edges.len()).collect();
        order.sort_by(|&a, &b| self.edges[a].ring.total_cmp(&self.edges[b].ring));

        // Special plots need the best frontages
        let special: &[LotKind] = match hub.tier {
            SettlementTier::Village => &[],
            SettlementTier::Town => &[LotKind::Yokocho, LotKind::Mall],
            SettlementTier::City => &[LotKind::Yokocho, LotKind::Mall, LotKind::Yokocho],
            SettlementTier::Metropolis => &[LotKind::Yokocho, LotKind::Mall, LotKind::Yokocho, LotKind::Yokocho, LotKind::Mall, LotKind::Yokocho],
        };
        for &kind in special {
            let (width, off, gap) = if kind == LotKind::Mall { (37.0, 19.8, 330.0) } else { (26.0, 15.5, 260.0) };
            'find: for &ei in &order {
                let e = &self.edges[ei];
                if e.len < width + 8.0 || e.kind == RoadKind::Highway {
                    continue;
                }
                let (cx, cz, tx, tz) = e.at(e.len * 0.5);
                if !matches!(self.zone_at(cx, cz), MapZone::CommercialCore | MapZone::CommercialStrip) {
                    continue;
                }
                for side in [1.0, -1.0] {
                    let r = (kind_w(e.kind) + off) * side;
                    let (x, z) = (cx - tz * r, cz + tx * r);
                    let lot = NeonLot { rot: lot_rot(tx, tz, side), ..block(x, z, width) };
                    let apart = out.list.iter().all(|o| o.kind != kind || (o.x - x).hypot(o.z - z) > gap);
                    if apart && self.plot_free(&lot, &taken, 0.8, 1.0) {
                        taken.push(lot);
                        let jobs = if kind == LotKind::Mall { 120 } else { 60 };
                        shops += jobs;
                        out.list.push(PlanLot {
                            kind, x, z, width, height: 14.0, rot: lot.rot, arch: 2, zone: UrbanZone::CommercialStrip, style: RegionStyle::CyberNeon,
                            r_size: 0.5, row: 0, edge: ei as u32, s: e.len * 0.5, side, homes: 0, jobs,
                        });
                        break 'find;
                    }
                }
            }
        }

        let rows = [2, 2, 3, 4][hub.tier as usize];
        for row in 0..rows {
            for &ei in &order {
                let e = &self.edges[ei];
                for side in [-1.0, 1.0] {
                    let mut s = [3.0, 8.0, 12.0, 6.0][row];
                    let mut k = 0;
                    while s < e.len - 4.0 {
                        if homes >= homes_wanted && shops >= shop_wanted && plants >= plant_wanted {
                            break;
                        }
                        k += 1;
                        let rnd = |c: i32| hash3a(ei as i32, k * 2 + (side > 0.0) as i32, c + row as i32 * 10, seed);
                        let (r_type, r_size, r_use) = (rnd(1), rnd(2), rnd(3));
                        let hw = kind_w(e.kind);
                        let depth = match (row, neon) {
                            (0, _) => 0.0,
                            (_, true) => 24.0 * row as f64 + 4.0 * r_use,
                            _ => 23.0 + 7.0 * r_use,
                        };
                        let (cx, cz, tx, tz) = e.at(s + 7.0);
                        let probe = (hw + 12.0 + depth) * side;
                        let (px, pz) = (cx - tz * probe, cz + tx * probe);
                        let ring = self.ring_at(px, pz);
                        // The outskirts thin out
                        if ring > 1.04 || (ring > 0.86 && rnd(4) < (ring - 0.86) * 3.0) {
                            s += 17.0;
                            continue;
                        }
                        let mut zone = self.zone_at(px, pz);
                        if zone == MapZone::InnerResidential && e.kind == RoadKind::Arterial && row == 0 {
                            zone = MapZone::CommercialStrip;
                        }
                        let green = zone == MapZone::Park;
                        let zone = zone.to_urban_zone();
                        let quota = |z: UrbanZone| match z {
                            UrbanZone::Residential => homes < homes_wanted,
                            UrbanZone::Industrial => plants < plant_wanted,
                            _ => shops < shop_wanted,
                        };
                        // Once there are shops enough, the rest of the high street is housing
                        let zone = zone.and_then(|z| {
                            if quota(z) {
                                Some(z)
                            } else {
                                (z != UrbanZone::Industrial && quota(UrbanZone::Residential)).then_some(UrbanZone::Residential)
                            }
                        });
                        if zone.is_none() && !green {
                            s += 17.0;
                            continue;
                        }
                        // Now and then a small park or a car park between the houses
                        let extra = match zone {
                            None => Some(LotKind::Park),
                            Some(_) if row == 0 && r_use < 0.045 => Some(LotKind::Park),
                            Some(z) if row == 0 && r_use > if z == UrbanZone::Industrial { 0.70 } else { 0.76 } => {
                                Some(LotKind::Parking(if z == UrbanZone::Residential { 3 } else { 5 }))
                            }
                            _ => None,
                        };
                        if let Some(kind) = extra {
                            let (width, off) = match kind {
                                LotKind::Parking(n) => (n as f64 * 3.1 + 0.6, 5.6),
                                _ => (14.0, 9.0),
                            };
                            let mid = s + width * 0.5;
                            s += width + 1.6;
                            if row > 0 || (kind == LotKind::Park && zone.is_none() && r_use < 0.3) {
                                continue;
                            }
                            let (cx, cz, tx, tz) = e.at(mid);
                            let r = (hw + off) * side;
                            let (x, z) = (cx - tz * r, cz + tx * r);
                            let lot = NeonLot { rot: lot_rot(tx, tz, side), ..block(x, z, width) };
                            // The driveway may touch the kerb, the far half may not touch anything
                            if mid < e.len - 3.0 - width * 0.5
                                && taken.near(x, z, 56.0).all(|(_, o)| !lot.overlaps(o, 0.8))
                                && lot.corners(-1.6).iter().all(|c| self.roads.clear(c.0, c.1, 0.1) && self.tracks.clear(c.0, c.1, 6.0))
                                && self.ground_at(x, z).is_some_and(|g| g.buildable())
                            {
                                taken.push(lot);
                                out.list.push(PlanLot {
                                    kind, x, z, width, height: 0.0, rot: lot.rot, arch: 0, zone: zone.unwrap_or(UrbanZone::Residential),
                                    style: RegionStyle::TemperateMetro, r_size, row: 0, edge: ei as u32, s: mid, side, homes: 0, jobs: 0,
                                });
                            }
                            continue;
                        }
                        let zone = zone.unwrap();
                        let inner = ring < 0.78;
                        let g = self.ground_at(px, pz).unwrap_or_default();
                        let style = if neon { RegionStyle::CyberNeon } else { self.style_at(px, pz, &g) };
                        let urban = (0.92 - 0.45 * ring).max(0.3);
                        let (arch, width, height) = if neon {
                            let (a, w, h) = pick_cyber_building(zone, inner, hub.tier == SettlementTier::Metropolis, urban, r_type, r_size);
                            (a, w, crate::scatter::skyline_height(a, w, h, self.skyline(px, pz), r_size))
                        } else if zone == UrbanZone::Industrial {
                            let (a, w, h) = pick_voxel_building(zone, style, 0.4, r_type, r_size);
                            (a, w * 0.78, h * 0.85)
                        } else if hub.tier == SettlementTier::Village {
                            if zone == UrbanZone::Residential {
                                (if r_type < 0.5 { 5 } else if r_type < 0.8 { 8 } else { 6 }, 11.0 + 4.5 * r_size, 7.8 + 4.2 * r_size)
                            } else {
                                (3, 11.5 + 4.0 * r_size, 8.5 + 4.0 * r_size)
                            }
                        } else {
                            pick_voxel_building(zone, style, 0.45, r_type, r_size)
                        };
                        let front = match (neon, zone) {
                            (true, _) => 1.4 + 1.8 * r_use,
                            (_, UrbanZone::Residential) => if hub.tier == SettlementTier::Village { 6.0 } else { 3.6 },
                            _ => 2.4,
                        };
                        let mid = s + width * 0.5;
                        s += width
                            + match (neon, zone) {
                                (true, _) => 1.0 + 1.2 * r_type,
                                (_, UrbanZone::Residential) => if hub.tier == SettlementTier::Village { 7.0 + 8.0 * r_use } else { 2.6 + 3.0 * r_use },
                                _ => 2.0 + 2.2 * r_use,
                            };
                        let (cx, cz, tx, tz) = e.at(mid.min(e.len));
                        let r = (hw + width * 0.5 + front + depth) * side;
                        let (x, z) = (cx - tz * r, cz + tx * r);
                        let lot = NeonLot { x, z, width, height, rot: lot_rot(tx, tz, side), base_h: 0.0, arch: arch as u8 };
                        if !self.plot_free(&lot, &taken, 0.9, if neon { 0.9 } else { 1.6 }) {
                            continue;
                        }
                        taken.push(lot);
                        let (h, j) = capacity(arch as u8, zone, width, height, r_size);
                        homes += h;
                        *(if zone == UrbanZone::Industrial { &mut plants } else { &mut shops }) += j;
                        out.list.push(PlanLot {
                            kind: LotKind::Building, x, z, width, height, rot: lot.rot, arch: arch as u8, zone, style, r_size,
                            row: row as u8, edge: ei as u32, s: mid.min(e.len), side, homes: h, jobs: j,
                        });
                    }
                }
            }
        }

        // Pack the block interiors of a neon city with slender tenements until everybody is housed
        if neon && homes < homes_wanted {
            let gap = 15.0;
            let n = (self.extent / gap) as i32;
            let mut slots: Vec<(f64, i32, i32)> = (-n..=n)
                .flat_map(|j| (-n..=n).map(move |i| (i, j)))
                .filter_map(|(i, j)| {
                    let q = self.ring_at(i as f64 * gap, j as f64 * gap);
                    (q < 0.98).then_some((q, i, j))
                })
                .collect();
            slots.sort_by(|a, b| a.0.total_cmp(&b.0).then((a.1, a.2).cmp(&(b.1, b.2))));
            for (_, i, j) in slots {
                if homes >= homes_wanted {
                    break;
                }
                let rnd = |k: i32| hash3a(i, j, 700 + k, seed);
                let (x, z) = (i as f64 * gap + (rnd(0) - 0.5) * 7.0, j as f64 * gap + (rnd(1) - 0.5) * 7.0);
                let zone = match self.zone_at(x, z).to_urban_zone() {
                    Some(q) if q != UrbanZone::Industrial => q,
                    _ => continue,
                };
                // Turn like the nearest tower, so blocks keep their grain
                let near = taken
                    .near(x, z, 56.0)
                    .filter(|(_, l)| l.height > 0.0)
                    .map(|(_, l)| ((l.x - x).powi(2) + (l.z - z).powi(2), l.rot))
                    .min_by(|a, b| a.0.total_cmp(&b.0));
                let Some((_, rot)) = near else { continue };
                let (r_t, r_s) = (rnd(2), rnd(3));
                let (arch, width, height) = if r_t < 0.80 {
                    let w = 10.5 + 5.0 * r_s;
                    let boost = if zone == UrbanZone::CommercialCore { 1.7 } else { 1.0 };
                    (13usize, w, crate::scatter::skyline_height(13, w, (20.0 + 30.0 * r_s) * boost, self.skyline(x, z), r_s))
                } else {
                    (3usize, 10.5 + 3.5 * r_s, 10.0 + 6.0 * r_s)
                };
                let rot = rot + (rnd(4) * 4.0).floor() * PI * 0.5;
                let lot = NeonLot { x, z, width, height, rot, base_h: 0.0, arch: arch as u8 };
                if !self.plot_free(&lot, &taken, 0.9, 0.9) {
                    continue;
                }
                let Some((_, edge, s)) = self.street_near(x, z, 120.0) else { continue };
                let (cx, cz, tx, tz) = self.edges[edge as usize].at(s);
                let side = if (x - cx) * -tz + (z - cz) * tx > 0.0 { 1.0 } else { -1.0 };
                taken.push(lot);
                let (h, j) = capacity(arch as u8, UrbanZone::Residential, width, height, r_s);
                homes += h;
                shops += j;
                out.list.push(PlanLot {
                    kind: LotKind::Building, x, z, width, height, rot, arch: arch as u8, zone, style: RegionStyle::CyberNeon, r_size: r_s,
                    row: 9, edge, s, side, homes: h, jobs: j,
                });
            }
        }
        // Farms and ranches along the outermost streets, a harbour on the shore
        let lat = hub.dir.y.clamp(-1.0, 1.0).asin().to_degrees();
        let rural = |kind: Rural, x: f64, z: f64, rot: f64, r_size: f64, edge: u32, s: f64, side: f64| {
            let (homes, jobs) = kind.people();
            PlanLot {
                kind: LotKind::Rural(kind), x, z, width: kind.width(), height: 0.0, rot, arch: 0, zone: UrbanZone::Industrial,
                style: RegionStyle::TemperateMetro, r_size, row: 9, edge, s, side, homes, jobs,
            }
        };
        if let Some((x, z, (ox, oz), spur)) = self.harbour {
            let half = Rural::Harbour.width() * 0.5;
            let foot = self.spurs[spur].pts[0];
            if let Some((_, edge, s)) = self.street_near(foot.0, foot.1, 40.0) {
                let (cx, cz, tx, tz) = self.edges[edge as usize].at(s);
                let side = if (foot.0 - cx) * -tz + (foot.1 - cz) * tx > 0.0 { 1.0 } else { -1.0 };
                // `rot` turns the front inland: `(-sin, -cos) = -out`
                let lot = rural(Rural::Harbour, x - ox * half, z - oz * half, ox.atan2(oz), 0.5, edge, s, side);
                taken.push(NeonLot { rot: lot.rot, ..block(lot.x, lot.z, 46.0) });
                out.list.push(lot);
            }
        }
        let wanted = [[2, 1], [3, 2], [3, 2], [3, 2]][hub.tier as usize];
        let mut yards: Vec<(f64, f64)> = Vec::new();
        for (kind, n) in [(Rural::Farmyard, wanted[0]), (Rural::Ranch, wanted[1])] {
            let mut left = n;
            for &ei in order.iter().rev() {
                let e = &self.edges[ei];
                if left == 0 || e.ring < 0.55 {
                    break;
                }
                let width = kind.width();
                if e.kind == RoadKind::Highway {
                    continue;
                }
                let steps = ((e.len - width * 0.5 - 8.0) / 12.0).max(1.0) as i32;
                'spot: for k in 0..steps {
                    let s = (width * 0.5 - 4.0 + 12.0 * k as f64).min(e.len - 2.0).max(2.0);
                    let (cx, cz, tx, tz) = e.at(s);
                    for side in [-1.0, 1.0] {
                        let r = (kind_w(e.kind) + 2.5 + width * 0.5) * side;
                        let (x, z) = (cx - tz * r, cz + tx * r);
                        let lot = NeonLot { rot: lot_rot(tx, tz, side), ..block(x, z, width) };
                        if self.ring_at(x, z) > 0.8 && yards.iter().all(|y| (y.0 - x).hypot(y.1 - z) > 130.0) && self.plot_free(&lot, &taken, 0.8, 1.2) {
                            taken.push(lot);
                            yards.push((x, z));
                            out.list.push(rural(kind, x, z, lot.rot, hash3a(ei as i32, k, 66, seed), ei as u32, s, side));
                            left -= 1;
                            break 'spot;
                        }
                    }
                }
            }
        }
        // Fields around the yards, all ploughed the same way
        if !yards.is_empty() {
            let turn = hash3a(3, 1, 67, seed) * PI * 0.5;
            let (sn, cs) = turn.sin_cos();
            let gap = 33.6;
            let n = (self.extent * 1.4 / gap) as i32;
            let mut spots: Vec<(f64, i32, i32, f64, f64)> = (-n..=n)
                .flat_map(|j| (-n..=n).map(move |i| (i, j)))
                .filter_map(|(i, j)| {
                    let (u, v) = (i as f64 * gap, j as f64 * gap);
                    let (x, z) = (u * cs + v * sn, -u * sn + v * cs);
                    let d = yards.iter().map(|y| (y.0 - x).hypot(y.1 - z)).fold(f64::MAX, f64::min);
                    let open = self.ring_at(x, z) > 0.9 && self.zone_at(x, z) == MapZone::None && self.ground_at(x, z).is_some_and(|g| g.buildable() && g.slope < 0.085);
                    (d < 340.0 && open).then_some((d, i, j, x, z))
                })
                .collect();
            spots.sort_by(|a, b| a.0.total_cmp(&b.0).then((a.1, a.2).cmp(&(b.1, b.2))));
            let mut left = [16, 30, 34, 34][hub.tier as usize];
            for (_, i, j, x, z) in spots {
                if left == 0 {
                    break;
                }
                let lot = NeonLot { rot: turn, ..block(x, z, 32.0) };
                if !self.plot_free(&lot, &taken, 2.0, 0.6) {
                    continue;
                }
                let Some((_, edge, s)) = self.street_near(x, z, 460.0) else { continue };
                let (cx, cz, tx, tz) = self.edges[edge as usize].at(s);
                let side = if (x - cx) * -tz + (z - cz) * tx > 0.0 { 1.0 } else { -1.0 };
                let g = self.ground_at(x, z).unwrap_or_default();
                // Neighbouring fields often carry the same crop
                let r = hash3a(i.div_euclid(2), j.div_euclid(2), 68, seed) * 0.8 + hash3a(i, j, 69, seed) * 0.2;
                taken.push(lot);
                out.list.push(rural(Rural::crop(lat, g.moist, g.slope, r), x, z, turn, hash3a(i, j, 70, seed), edge, s, side));
                left -= 1;
            }
        }
        // Whatever frontage is left between the houses serves the cars
        let bays_wanted = [90, 700, 1900, 3000][hub.tier as usize];
        let mut bays: usize = out.list.iter().map(|l| if let LotKind::Parking(n) = l.kind { n as usize } else { 0 }).sum();
        for &ei in &order {
            let e = &self.edges[ei];
            if e.kind == RoadKind::Highway || e.ring > 1.0 {
                continue;
            }
            for side in [-1.0, 1.0] {
                let mut s = 6.0;
                while s < e.len - 9.0 && bays < bays_wanted {
                    let fit = [6u8, 4, 3, 2].into_iter().find_map(|n| {
                        let width = n as f64 * 3.1 + 0.6;
                        let mid = s + width * 0.5;
                        if mid + width * 0.5 > e.len - 6.0 {
                            return None;
                        }
                        let (cx, cz, tx, tz) = e.at(mid);
                        let r = (kind_w(e.kind) + 5.6) * side;
                        let (x, z) = (cx - tz * r, cz + tx * r);
                        let lot = NeonLot { rot: lot_rot(tx, tz, side), ..block(x, z, width) };
                        // Only 8.4 m deep, however wide
                        let free = (0..=n * 2).all(|i| {
                            let a = (i as f64 / (n as f64 * 2.0) - 0.5) * width;
                            [0.0, 2.4].iter().all(|d| {
                                let (px, pz) = (x + tx * a - tz * d * side, z + tz * a + tx * d * side);
                                let me = NeonLot { rot: lot.rot, ..block(px, pz, 3.4) };
                                self.roads.clear(px, pz, 2.0)
                                    && self.tracks.clear(px, pz, 7.0)
                                    && self.ground_at(px, pz).is_some_and(|g| g.buildable())
                                    && taken.near(px, pz, 40.0).all(|(_, o)| !me.overlaps(o, 0.5))
                            })
                        });
                        free.then_some((n, width, mid, x, z, lot))
                    });
                    let Some((n, width, mid, x, z, lot)) = fit else {
                        s += 3.1;
                        continue;
                    };
                    s += width + 2.5;
                    bays += n as usize;
                    for i in 0..n {
                        let a = ((i as f64 + 0.5) / n as f64 - 0.5) * width;
                        let (_, _, tx, tz) = e.at(mid);
                        taken.push(NeonLot { rot: lot.rot, ..block(x + tx * a, z + tz * a, 8.4) });
                    }
                    out.list.push(PlanLot {
                        kind: LotKind::Parking(n), x, z, width, height: 0.0, rot: lot.rot, arch: 0, zone: UrbanZone::Residential,
                        style: RegionStyle::TemperateMetro, r_size: 0.5, row: 0, edge: ei as u32, s: mid, side, homes: 0, jobs: 0,
                    });
                }
            }
        }
        // Trees wherever a hole is left
        let gap = 21.0;
        let n = (self.extent / gap) as i32;
        for (i, j) in (-n..=n).flat_map(|j| (-n..=n).map(move |i| (i, j))) {
            let rnd = |k: i32| hash3a(i, j, 900 + k, seed);
            let (x, z) = ((i as f64 + (rnd(0) - 0.5) * 0.5) * gap, (j as f64 + (rnd(1) - 0.5) * 0.5) * gap);
            if self.ring_at(x, z) > 0.94
                || !self.roads.clear(x, z, 14.0)
                || !self.tracks.clear(x, z, 12.0)
                || taken.near(x, z, 30.0).any(|(_, l)| (l.x - x).hypot(l.z - z) < l.width * 0.7 + 11.0)
                || !self.ground_at(x, z).is_some_and(|g| g.buildable())
            {
                continue;
            }
            let Some((_, edge, s)) = self.street_near(x, z, 120.0) else { continue };
            out.list.push(PlanLot {
                kind: LotKind::Park, x, z, width: 17.0, height: 0.0, rot: rnd(2) * PI, arch: 0, zone: UrbanZone::Residential,
                style: RegionStyle::TemperateMetro, r_size: rnd(3), row: 9, edge, s, side: 1.0, homes: 0, jobs: 0,
            });
        }
        out.homes = homes;
        out.jobs = shops + plants;
        out.buildings = out.list.iter().filter(|l| l.kind == LotKind::Building).count();
        out
    }

    fn style_at(&self, x: f64, z: f64, g: &Ground) -> RegionStyle {
        let d = self.dir_at(x, z);
        classify_region_style(d.y.clamp(-1.0, 1.0).asin().to_degrees(), d.z.atan2(d.x).to_degrees(), g.h, g.moist)
    }

    fn skyline(&self, x: f64, z: f64) -> f64 {
        crate::scatter::skyline_factor(self.ring_at(x, z).min(1.05), z.atan2(x) - self.hub.industrial_angle)
    }

    // -------------------------------------------------------------------------------------- Drawing

    /// The plan as a square RGBA picture spanning `±extent`, first row = south. Alpha 0 is open country;
    /// from 64 up it also tells how brightly the spot is lit at night.
    pub fn picture(&self, size: usize) -> Vec<u8> {
        let mut px = vec![0u8; size * size * 4];
        let scale = size as f64 / (2.0 * self.extent);
        let mut put = |i: i32, j: i32, c: [u8; 4]| {
            if (0..size as i32).contains(&i) && (0..size as i32).contains(&j) {
                let k = (j as usize * size + i as usize) * 4;
                px[k..k + 4].copy_from_slice(&c);
            }
        };
        let to = |v: f64| (v + self.extent) * scale;
        for j in 0..size {
            for i in 0..size {
                let at = |k: usize| (k as f64 + 0.5) / scale - self.extent;
                let c = match self.zone_blended(at(i), at(j)) {
                    MapZone::None => continue,
                    MapZone::CommercialCore => [104, 104, 110, 96],
                    MapZone::CommercialStrip => [112, 112, 104, 84],
                    MapZone::InnerResidential => [110, 120, 88, 72],
                    MapZone::OuterResidential => [112, 130, 82, 66],
                    MapZone::Park => [92, 124, 62, 64],
                    MapZone::Industrial => [120, 116, 104, 72],
                };
                put(i as i32, j as i32, c);
            }
        }
        // Quads by scanning their bounding box
        let mut quad = |c: [(f64, f64); 4], col: [u8; 4]| {
            let q = c.map(|p| (to(p.0) - 0.5, to(p.1) - 0.5));
            let lo = |f: fn(&(f64, f64)) -> f64| q.iter().map(f).fold(f64::MAX, f64::min).round() as i32;
            let hi = |f: fn(&(f64, f64)) -> f64| q.iter().map(f).fold(f64::MIN, f64::max).round() as i32;
            for j in lo(|p| p.1)..=hi(|p| p.1) {
                for i in lo(|p| p.0)..=hi(|p| p.0) {
                    let turn = |a: (f64, f64), b: (f64, f64)| (b.0 - a.0) * (j as f64 - a.1) - (b.1 - a.1) * (i as f64 - a.0);
                    let s = [0, 1, 2, 3].map(|k| turn(q[k], q[(k + 1) & 3]));
                    if s.iter().all(|v| *v >= -0.6) || s.iter().all(|v| *v <= 0.6) {
                        put(i, j, col);
                    }
                }
            }
        };
        for l in &self.lots().list {
            let shade = (l.r_size * 46.0) as u8;
            let col = match (l.kind, l.zone) {
                (LotKind::Park, _) => [70, 108, 50, 64],
                (LotKind::Parking(_), _) => [74, 76, 80, 96],
                (LotKind::Rural(k), _) => {
                    let [r, g, b] = k.map_colour(l.r_size);
                    [r, g, b, 68]
                }
                (LotKind::Mall | LotKind::Yokocho, _) => [214, 120, 96, 255],
                (_, UrbanZone::CommercialCore) => [150 + shade, 152 + shade, 168 + shade, 235],
                (_, UrbanZone::CommercialStrip) => [168 + shade, 146 + shade, 126 + shade, 215],
                (_, UrbanZone::Industrial) => [132 + shade, 140 + shade, 148 + shade, 130],
                _ => [156 + shade, 112 + shade, 92 + shade, 150],
            };
            let n = NeonLot { x: l.x, z: l.z, width: l.width, height: l.height, rot: l.rot, base_h: 0.0, arch: l.arch };
            quad(n.corners(0.0), col);
        }
        let mut line = |a: (f64, f64), b: (f64, f64), hw: f64, col: [u8; 4]| {
            let l = (b.0 - a.0).hypot(b.1 - a.1).max(1e-6);
            let hw = hw.max(0.52 / scale);
            let (nx, nz) = (-(b.1 - a.1) / l * hw, (b.0 - a.0) / l * hw);
            quad([(a.0 + nx, a.1 + nz), (b.0 + nx, b.1 + nz), (b.0 - nx, b.1 - nz), (a.0 - nx, a.1 - nz)], col);
        };
        for e in &self.edges {
            let (hw, col) = if e.kind == RoadKind::Local { (3.6, [62, 63, 68, 170]) } else { (6.2, [50, 51, 57, 250]) };
            let p = |i: u32| (self.nodes[i as usize].x, self.nodes[i as usize].z);
            let mut last = p(e.a);
            for q in &e.pts {
                line(last, (q[0], q[1]), hw, col);
                last = (q[0], q[1]);
            }
            line(last, p(e.b), hw, col);
        }
        for r in &self.rails {
            for w in r.pts.windows(2) {
                line(w[0], w[1], 2.4, [70, 52, 44, 90]);
            }
        }
        px
    }
}

fn kind_w(k: RoadKind) -> f64 {
    k.half_width()
}

/// Rotation of a plot facing the street from `side`, in the convention of `NeonLot` and the building meshes.
fn lot_rot(tx: f64, tz: f64, side: f64) -> f64 {
    -tz.atan2(tx) + if side > 0.0 { 0.0 } else { PI }
}

/// Nearest settlement whose town limits hold `d` or come close to it.
pub fn town_at(d: DVec3) -> Option<CityHubInfo> {
    let k = sphere_dir_to_tile_key(d, 11);
    (0..9)
        .filter_map(|i| settlement((k.face, k.ix as i32 + i % 3 - 1, k.iy as i32 + i / 3 - 1)))
        .filter(|h| h.dir.dist(d) * R_EARTH < extent_of(h) * 1.15)
        .min_by(|a, b| a.dir.dist(d).total_cmp(&b.dir.dist(d)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settlement::city_near;

    fn sample() -> Vec<CityHubInfo> {
        [(35.0, 139.0), (30.7, -109.9), (0.0, -150.0)]
            .iter()
            .flat_map(|&(a, b)| settlements_around(tile_of(&city_near(a, b)), 2))
            .collect()
    }

    /// Homes match the population, jobs the workers, and nothing overlaps.
    #[test]
    fn buildings_match_the_population() {
        let (mut full, mut malls) = (0, 0);
        let hubs = sample();
        for h in &hubs {
            let p = plan_of(h);
            let l = p.lots();
            assert!(l.homes as f64 <= h.population as f64 * 1.15 + 400.0, "{}: {} homes for {}", h.name(), l.homes, h.population);
            full += (l.homes as f64 >= h.population as f64 * 0.95) as usize;
            malls += l.list.iter().filter(|q| q.kind == LotKind::Mall).count();
            if h.is_neon() {
                assert!(l.homes as f64 > h.population as f64 * 0.7, "{}: {} of {}", h.name(), l.homes, h.population);
                assert!(l.jobs as f64 > l.homes as f64 * 0.35 && l.buildings > 500);
                for z in [UrbanZone::Residential, UrbanZone::CommercialCore, UrbanZone::Industrial] {
                    assert!(l.list.iter().filter(|q| q.zone == z && q.kind == LotKind::Building).count() > 15, "{} lacks {z:?}", h.name());
                }
            }
            for q in l.list.iter().filter(|q| q.kind == LotKind::Building) {
                assert!(p.roads.clear(q.x, q.z, q.width * 0.5 + 0.8), "building on a street");
                assert!(p.rail_dist(q.x, q.z) > q.width * 0.5 + 5.0, "building on a railway");
            }
        }
        assert!(malls >= 5, "only {malls} malls");
        assert!(full * 10 >= hubs.len() * 6, "only {full} of {} towns house everybody", hubs.len());
    }

    /// Cities hang on trunk roads and railway lines, and hardly any planned road fails to find its gates.
    #[test]
    fn cities_are_connected() {
        let (mut wanted, mut built, mut no_rail, mut cities, mut no_road) = (0, 0, 0, 0, 0);
        for h in &sample() {
            let p = plan_of(h);
            let near = road_neighbours(h);
            let roads = near.iter().filter(|g| (if h.id < g.id { trunk(h, g) } else { trunk(g, h) }).is_some()).count();
            wanted += near.len();
            built += roads;
            if h.tier >= SettlementTier::City {
                cities += 1;
                no_road += (roads == 0) as usize;
                let trunk_lines = p.rails.iter().filter(|r| r.ends[0].0 != r.ends[1].0 && r.ends.iter().any(|e| e.0 == h.id)).count();
                no_rail += (trunk_lines == 0) as usize;
            }
        }
        println!("LINKS roads {built} of {wanted}, cities={cities} without road={no_road} without rail={no_rail}");
        assert!(built * 10 >= wanted * 9);
        assert!(cities > 3 && no_road == 0 && no_rail == 0);
    }

    /// Where the land allows, people farm, keep cattle and fish; fields keep off streets and houses.
    #[test]
    fn the_land_is_worked() {
        let mut n: HashMap<String, usize> = HashMap::new();
        let hubs = sample();
        let mut coastal = 0;
        for h in &hubs {
            let p = plan_of(h);
            coastal += h.is_coastal() as usize;
            for q in &p.lots().list {
                let LotKind::Rural(k) = q.kind else { continue };
                if n.insert(format!("{k:?}"), n.get(&format!("{k:?}")).unwrap_or(&0) + 1).is_none() {
                    let d = p.dir_at(q.x, q.z);
                    println!("RURAL {k:?} in {} lat={:.6} lon={:.6} h={:.0}", h.name(), d.y.asin().to_degrees(), d.z.atan2(d.x).to_degrees(), terrain_height(d.x, d.y, d.z, 5.45));
                }
                if k != Rural::Harbour {
                    assert!(p.roads.clear(q.x, q.z, q.width * 0.5), "{k:?} on a street");
                    assert!(p.rail_dist(q.x, q.z) > q.width * 0.5 + 5.0);
                }
            }
        }
        println!("RURAL {n:?} in {} towns, {coastal} on the coast", hubs.len());
        assert!(n["Farmyard"] > hubs.len() && n["Ranch"] > hubs.len() / 2 && n["Harbour"] > 0);
        let fields: usize = ["Paddy", "Wheat", "Vegetables", "Orchard"].iter().filter_map(|k| n.get(*k)).sum();
        assert!(fields > hubs.len() * 8);
    }

    /// Every street can be reached from every other, and edges start exactly at their junctions.
    #[test]
    fn streets_hang_together() {
        for h in &sample() {
            let p = plan_of(h);
            if p.nodes.is_empty() {
                continue;
            }
            let mut seen = vec![false; p.nodes.len()];
            let mut open = vec![0usize];
            seen[0] = true;
            while let Some(n) = open.pop() {
                for a in &p.nodes[n].arms {
                    if let ArmTo::Edge(e) = a.to {
                        let e = &p.edges[e as usize];
                        let o = if e.a as usize == n { e.b } else { e.a } as usize;
                        if !seen[o] {
                            seen[o] = true;
                            open.push(o);
                        }
                        let q = if e.a as usize == n { e.pts[0] } else { *e.pts.last().unwrap() };
                        assert!(((q[0] - p.nodes[n].x).hypot(q[1] - p.nodes[n].z) - a.setback).abs() < 0.31);
                    }
                }
            }
            assert!(seen.iter().all(|s| *s), "{} falls apart", h.name());
        }
    }

    /// A road between towns reaches both and never leaves a step at a gate.
    #[test]
    fn trunks_join_the_gates() {
        let mut n = 0;
        for h in &sample() {
            let p = plan_of(h);
            for g in 0..p.gates.len() {
                let Some(t) = gate_trunk(&p, g) else { continue };
                n += 1;
                let end = if t.from.id == h.id { &t.pts[0] } else { t.pts.last().unwrap() };
                let node = &p.nodes[p.gates[g].node as usize];
                let (x, z) = p.local(end.d);
                assert!((x - node.x).hypot(z - node.z) < 45.0);
                let g = p.ground_near(end.d).unwrap();
                assert!((end.deck_h - end.ground_h - road_base_lift(g.slope) - 0.015).abs() < 0.02);
                assert!(t.pts.windows(2).all(|w| (w[1].x - w[0].x).hypot(w[1].z - w[0].z) < 26.0));
            }
        }
        assert!(n > 5);
    }
}
