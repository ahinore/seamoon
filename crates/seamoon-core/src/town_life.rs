//! The people of a town. Everybody has a home and most have a job; they walk, drive or take the train to work,
//! go out for lunch and shopping, and return home. Nothing on the streets is scripted: every car and pedestrian
//! is a resident on the way from one place of the town plan to another.
//!
//! * Time: one hour of town life takes two and a half minutes, the small hours pass two and a half times as fast.
//! * People inside buildings cost nothing: they sleep in a queue until they want to leave.
//! * People under way are stepped every frame near the camera and every few frames elsewhere.
//! * Cars keep to their lane, queue behind each other, obey the signals drawn at the junctions, and stop for
//!   pedestrians and the player. Pedestrians keep to the pavement and cross at zebra crossings.
//!
//! A town of 100 000 is represented by a sample of its residents (`resident_cap`).

use std::collections::{BinaryHeap, VecDeque};
use crate::quick::HashMap;
use std::f64::consts::TAU;

use crate::cabin::{Carrier, RideId, SITTING};
use crate::station::WAIT_X;
use crate::city_plan::LotKind;
use crate::indoors::{uniform, Room};
use crate::interior::Act;
use crate::living_city::{push_actor_instance_full, ActorKind, NUM_ACTOR_KINDS};
use crate::math::{DVec3, Span};
use crate::noise::hash3a;
use crate::person::{dress, Look, INDOORS};
use crate::wheel::rolling;
use crate::road_net::{tangent_to_dir, RoadKind, SettlementTier};
use crate::rural::Rural;
use crate::settlement::CityHubInfo;
use crate::terrain::R_EARTH;
use crate::town_sheet::{lane_offset, sample, walk_offset, TownSheet, NONE};
use crate::voxel_city::UrbanZone;

pub type TownId = (u8, i32, i32);
type P2 = (f64, f64);

/// The player on the ground: `[x, z, height, radius]`. A radius below 1 is somebody on foot.
pub type Player = [f64; 4];
/// People keep this far apart (between their middles).
const ELBOW_M: f64 = 0.62;
/// Within this distance of the viewer people make way for each other.
const CROWD_M: f64 = 170.0;

/// Real seconds per hour of town life, by day.
pub const HOUR_S: f64 = 150.0;
/// How far from the player the buildings have people in them.
const ROOM_M: f64 = 38.0;
const WALK_MAX_M: f64 = 460.0;
/// Height of the hips at the wheel of a car.
const AT_WHEEL: f64 = 0.66;
/// From the middle of a vehicle to its axles, about.
const AXLE: f64 = 1.5;

type Put<'a> = dyn FnMut(ActorKind, [f64; 3], P2, f64, f64, f32, [f32; 3], f32, f32) + 'a;

/// Radius of the wheels (m).
fn tyre(kind: ActorKind) -> f64 {
    match kind {
        ActorKind::Sedan => 0.34,
        _ => 0.465,
    }
}

/// Who sits in a car or lorry at `p`: `driver`, and in some of them company.
fn crew(put: &mut Put, kind: ActorKind, (p, dir, pitch, scale): ([f64; 3], P2, f64, f64), driver: &Look, seed: u32) {
    let r = (dir.1, -dir.0);
    let mut sit = |x: f64, y: f64, z: f64, low: f64, pose: f32, look: &Look, i: u32| {
        let tall = (look.height as f64).min(low) * scale;
        let (x, y, z) = (x * scale, y * scale - SITTING.1 * tall, z * scale);
        let at = [p[0] + r.0 * x + dir.0 * z, p[1] + r.1 * x + dir.1 * z, p[2] + y + pitch * z];
        put(ActorKind::Pedestrian, at, dir, pitch, tall, (seed % 628) as f32 * 0.01 + i as f32, look.top, pose, look.code);
    };
    let company = |i: u32| dress(seed.wrapping_mul(29).wrapping_add(i).wrapping_mul(0x9e37_79b1), false, i > 1 && seed & 64 != 0);
    if kind == ActorKind::Truck {
        sit(0.52, 1.70, 2.88, 0.96, 10.0, driver, 0);
        if seed % 5 == 0 {
            sit(-0.52, 1.70, 2.88, 0.96, 2.0, &company(1), 1);
        }
        return;
    }
    sit(0.36, AT_WHEEL, -0.08, 0.86, 8.0, driver, 0);
    if seed % 5 < 2 {
        sit(-0.38, AT_WHEEL, -0.10, 0.86, 9.0, &company(1), 1);
    }
    for i in [2, 3] {
        if seed % 5 == 1 && (seed >> i) & 1 == 0 {
            sit(if i == 2 { -0.40 } else { 0.40 }, AT_WHEEL, -0.76, 0.80, 9.0, &company(i), i);
        }
    }
}
/// Colour of somebody's car, never quite the same twice: the shaders take the body shape from it as well.
fn car_paint(look: u32) -> [f32; 3] {
    let age = 0.94 + 0.12 * ((look >> 15) % 97) as f32 / 97.0;
    CAR_COLORS[(look >> 12) as usize % 8].map(|c| c * age)
}

const CAR_COLORS: [[f32; 3]; 8] = [
    [0.86, 0.20, 0.18], [0.18, 0.44, 0.84], [0.92, 0.93, 0.94], [0.64, 0.68, 0.72],
    [0.94, 0.76, 0.14], [0.16, 0.56, 0.42], [0.24, 0.26, 0.30], [0.88, 0.46, 0.14],
];

/// Residents simulated one by one.
fn resident_cap(tier: SettlementTier, mobile: bool) -> usize {
    let n = [220, 2200, 5500, 9000][tier as usize];
    if mobile { n * 2 / 5 } else { n }
}

/// Is the signal of `phase` green (or yellow, with `or_yellow`) for cars? Same cycle as the lamps in the prop shader.
pub fn car_green(phase: u8, t: f64, or_yellow: bool) -> bool {
    let c = (t / 32.0 + if phase == 0 { 0.0 } else { 0.5 }).rem_euclid(1.0);
    c < if or_yellow { 0.50 } else { 0.42 }
}

/// May people start to cross a street whose cars have `phase`?
fn walk_green(phase: u8, t: f64) -> bool {
    (0.51..0.66).contains(&(t / 32.0 + if phase == 0 { 0.0 } else { 0.5 }).rem_euclid(1.0))
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Role {
    /// Works from `start` to `end` o'clock.
    Worker { start: f64, end: f64 },
    /// Runs the errands: shops, parks, visits.
    Home,
    /// Drives a bus, lorry or taxi all day.
    Driver(ActorKind),
    /// From another town, here for this many more errands.
    Guest { errands: u8, back: Place },
    /// Gone; the entry is free.
    Nobody,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Place {
    Lot(u32),
    /// Out of town, by road (link) or rail (line).
    ByRoad(u32),
    ByRail(u32),
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum CarAt {
    None,
    Bay(u32),
    Road,
}

pub struct Resident {
    pub home: u32,
    /// Plot, or `Place::ByRoad`/`ByRail` for commuters to other towns.
    pub work: Place,
    pub role: Role,
    look: u32,
    pub at: Place,
    /// When they came there.
    since: f64,
    next: Place,
    /// The hour they move on; older entries of the queue are void.
    wake: f64,
    dress: crate::person::Look,
    /// Guests: their town and number there.
    origin: Option<(TownId, u32)>,
    /// Staying in a neighbouring town that looks after them.
    abroad: Option<TownId>,
    car: CarAt,
    trip: Option<Box<Trip>>,
}

struct Trip {
    dest: Place,
    legs: VecDeque<Leg>,
    /// Time of the last step.
    t: f64,
    waited: f64,
    /// Arm whose zebra crossing the walker is on.
    crossing: u32,
    pos: [f64; 3],
    dir: P2,
    pitch: f64,
    scale: f64,
    braking: bool,
    /// How far the car has come (m), and where its wheels point (radians to the right).
    rolled: f64,
    steer: f64,
    idle: bool,
    /// Step aside from the planned way, to pass people and posts, and how much of the usual pace is possible.
    aside: P2,
    pace: f64,
}

impl Trip {
    /// Turn the wheels by the way from `was`, and point them along the curve.
    fn roll(&mut self, (p, d): ([f64; 3], P2)) {
        let on = (self.pos[0] - p[0]) * self.dir.0 + (self.pos[1] - p[1]) * self.dir.1;
        if on.abs() > 0.004 && on.abs() < 6.0 {
            self.rolled += on;
            let bend = self.dir.0 * d.1 - self.dir.1 * d.0;
            let want = (2.7 * bend / on).atan().clamp(-0.6, 0.6);
            self.steer += (want - self.steer) * (on.abs() / 0.5).min(1.0);
        }
    }
}

enum Leg {
    Walk { path: Vec<Stop>, i: usize, d: f64, speed: f64 },
    /// Getting into (`true`) or out of the car standing in a bay.
    Board { into: bool, u: f64 },
    /// Between a bay and `lane` at `s`: nose first going in, backwards coming `out`. `crosses` the oncoming lane.
    Pull { curve: [P2; 4], h: (f64, f64), len: f64, d: f64, lane: u32, s: f64, started: bool, out: bool, crosses: bool, bay: u32 },
    Drive(Box<Drive>),
    Train { line: u32, end: usize, spot: f64, state: Rail },
}

#[derive(Clone, Copy, PartialEq)]
enum Rail {
    Waiting,
    Boarding(f64),
    Riding { left: bool },
    Alighting(f64),
}

/// Point of a walk. `gate` is 1 + the arm crossed on the way to the next point.
#[derive(Clone, Copy)]
struct Stop {
    x: f64,
    z: f64,
    h: f64,
    gate: u32,
}

struct Drive {
    /// Directed lanes: `link * 2`, `+ 1` against the direction of the link.
    route: Vec<u32>,
    i: usize,
    /// Where to turn off the last lane.
    end_s: f64,
    /// Speed there.
    end_v: f64,
    v: f64,
    turn: Option<Turn>,
    /// The junction ahead is reserved for me.
    granted: bool,
}

/// What a driver may do at the line.
#[derive(Clone, Copy, PartialEq)]
enum Go {
    Now,
    Stop,
    /// Only other cars are in the way.
    Yield,
}

/// A car seen from above: a row of circles.
#[derive(Clone, Copy)]
struct CarBody {
    p: P2,
    dir: P2,
    half: f64,
}

const CAR_HALF_W: f64 = 0.98;

impl CarBody {
    fn touches(&self, o: &CarBody, gap: f64) -> bool {
        let (dx, dz) = (o.p.0 - self.p.0, o.p.1 - self.p.1);
        let reach = self.half + o.half + gap;
        if dx * dx + dz * dz > reach * reach {
            return false;
        }
        let near = (2.0 * CAR_HALF_W + gap) * (2.0 * CAR_HALF_W + gap);
        let row = |b: &CarBody| {
            let l = b.half - CAR_HALF_W;
            let n = (l / 0.8).ceil() as i32;
            (l / n.max(1) as f64, n)
        };
        let ((ka, na), (kb, nb)) = (row(self), row(o));
        (-na..=na).any(|i| {
            let (ax, az) = (dx - self.dir.0 * ka * i as f64, dz - self.dir.1 * ka * i as f64);
            (-nb..=nb).any(|j| {
                let (x, z) = (ax + o.dir.0 * kb * j as f64, az + o.dir.1 * kb * j as f64);
                x * x + z * z < near
            })
        })
    }

    /// `self` is something round of radius `half`.
    fn round_touches(&self, car: &CarBody) -> bool {
        let (dx, dz) = (self.p.0 - car.p.0, self.p.1 - car.p.1);
        let al = (dx * car.dir.0 + dz * car.dir.1).abs() - car.half;
        let ac = (dx * car.dir.1 - dz * car.dir.0).abs() - CAR_HALF_W;
        al.max(0.0).span(ac.max(0.0)) < self.half
    }

    /// Distance from `p` to this car if it stands in the lane of somebody going in direction `dir`.
    fn ahead_of(&self, p: P2, dir: P2) -> Option<f64> {
        let (dx, dz) = (self.p.0 - p.0, self.p.1 - p.1);
        let (al, ac) = (dx * dir.0 + dz * dir.1, (dx * dir.1 - dz * dir.0).abs());
        let (c, s) = ((self.dir.0 * dir.0 + self.dir.1 * dir.1).abs(), (self.dir.0 * dir.1 - self.dir.1 * dir.0).abs());
        (al > 0.0 && ac < self.half * s + CAR_HALF_W * c + CAR_HALF_W + 0.25).then_some(al - self.half * c - CAR_HALF_W * s)
    }
}

/// Heights on the way from `a` over `m` to `b`.
fn between(a: f64, m: f64, b: f64) -> [f64; 9] {
    std::array::from_fn(|k| if k < 4 { lerp(a, m, k as f64 / 4.0) } else { lerp(m, b, k as f64 / 4.0 - 1.0) })
}

/// Way across a junction.
struct Turn {
    node: u32,
    /// Lanes it connects.
    from: u32,
    to: u32,
    u: f64,
    len: f64,
    p: [P2; 2],
    t: [P2; 2],
    /// Height of the road at even steps of the way.
    h: [f64; 9],
    /// `(centre, radius, start angle, sweep)` on roundabouts.
    circle: Option<(P2, f64, f64, f64)>,
}

#[derive(PartialEq)]
struct Wake(f64, u32);
impl Eq for Wake {}
impl PartialOrd for Wake {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Wake {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        o.0.total_cmp(&self.0).then(o.1.cmp(&self.1))
    }
}

/// Somebody going on into the next town.
pub struct Crossing {
    pub from: TownId,
    pub to: TownId,
    kind: ActorKind,
    look: u32,
    v: f64,
    /// Whom to return to where, for all but professional drivers.
    home: Option<(TownId, u32)>,
    /// By train: the line, as both of its stations.
    rail: Option<[(TownId, u32); 2]>,
}

#[derive(Default, Clone, Copy, Debug, PartialEq)]
pub struct Census {
    pub residents: usize,
    pub walking: usize,
    pub driving: usize,
    pub on_train: usize,
    pub at_home: usize,
    pub at_work: usize,
    pub away: usize,
}

pub struct TownLife {
    pub hub: CityHubInfo,
    pub sheet: TownSheet,
    /// Hours since midnight of the first day.
    pub hour: f64,
    t: f64,
    frame: u32,
    pub people: Vec<Resident>,
    /// Everybody under way.
    movers: Vec<u32>,
    queue: BinaryHeap<Wake>,
    /// Cars on each lane, first in front.
    lanes: Vec<VecDeque<u32>>,
    /// Along the lane, speed, half length: by resident, valid while driving.
    car_s: Vec<f32>,
    car_v: Vec<f32>,
    car_half: Vec<f32>,
    car_pos: Vec<[f32; 2]>,
    car_dir: Vec<P2>,
    /// How far across the junction, 0 before it.
    car_u: Vec<f32>,
    /// Cars moving in or out of bays, and people on foot, as of the last step.
    pulling: Vec<(u32, CarBody)>,
    walkers: Vec<P2>,
    /// Heights of the pavement around junctions, by place, as far as anybody has walked there.
    pavement: std::cell::RefCell<HashMap<(i32, i32), f32>>,
    conflicts: std::cell::RefCell<HashMap<(u32, u32, u32, u32), Option<(f32, f32)>>>,
    /// By junction: who has waited too long for a gap `(car, from, to, last seen, waited)`.
    claim: Vec<(u32, u32, u32, f64, f64)>,
    /// By arm: when somebody last grew tired of waiting to cross it.
    wish: Vec<f64>,
    /// When a driver who has waited very long last asked for a gap between the people on a crossing.
    plea: Vec<f64>,
    /// Lane, distance and time of drivers who have long wanted to cross it into or out of a car park.
    let_in: Vec<(u32, f64, f64)>,
    /// Per lane: who has waited very long for room on it, when they last asked, and how long they had waited.
    due: Vec<(u32, f64, f64)>,
    /// Who works at which outdoor place.
    hands: Vec<(u32, u32)>,
    /// Free entries of `people`, left by guests.
    spare: Vec<u32>,
    /// Cars on each junction, with the lanes they come from and go to.
    inside: Vec<Vec<(u32, u32, u32)>>,
    /// People on each zebra crossing.
    zebra: Vec<u8>,
    bay_of: Vec<u32>,
    /// The bays by squares of `BAY_REACH`.
    bays_at: HashMap<(i32, i32), Vec<u32>>,
    /// Those who are still to move in.
    coming: Option<Box<MovingIn>>,
    /// Arm of each lane's end (`NONE` where a road leaves the map) and start.
    lane_end: Vec<u32>,
    lane_start: Vec<u32>,
    ways: HashMap<u32, Vec<(u32, f64)>>,
    shops: Vec<u32>,
    works: Vec<(u32, u32)>,
    road_out: Vec<u32>,
    rail_out: Vec<u32>,
    pub outbox: Vec<Crossing>,
    /// Cars under way, and how many the streets can take before they clog up.
    traffic: usize,
    /// Residents already sent on their way by `settle`.
    settled: u32,
    /// Lamp posts, trees and the like near the viewer: `[x, z, radius, foot, top]`, by square of 4 m.
    posts: HashMap<(i32, i32), Vec<[f32; 5]>>,
    room: usize,
    /// The buildings around the player, with everybody inside.
    rooms: Vec<Room>,
    mobile: bool,
    rng: u32,
}

fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}
fn smooth(v: f64) -> f64 {
    let c = v.clamp(0.0, 1.0);
    c * c * (3.0 - 2.0 * c)
}
fn unit(x: f64, z: f64) -> P2 {
    let l = x.span(z).max(1e-6);
    (x / l, z / l)
}
fn bezier(c: &[P2; 4], u: f64) -> (P2, P2) {
    let o = 1.0 - u;
    let w = [o * o * o, 3.0 * o * o * u, 3.0 * o * u * u, u * u * u];
    let d = [-3.0 * o * o, 3.0 * o * (o - 2.0 * u), 3.0 * u * (2.0 * o - u), 3.0 * u * u];
    let f = |w: &[f64; 4]| (0..4).fold((0.0, 0.0), |a, i| (a.0 + c[i].0 * w[i], a.1 + c[i].1 * w[i]));
    let t = f(&d);
    (f(&w), unit(t.0, t.1))
}
fn curve_len(c: &[P2; 4]) -> f64 {
    let p: Vec<P2> = (0..=8).map(|i| bezier(c, i as f64 / 8.0).0).collect();
    p.windows(2).map(|w| (w[1].0 - w[0].0).span(w[1].1 - w[0].1)).sum::<f64>().max(0.1)
}
/// Speed from which a car still stops within `d`.
fn brake_to(d: f64) -> f64 {
    (2.0 * 3.4 * d.max(0.0)).sqrt()
}

/// Whoever lives or works somewhere leaves the car no farther from the door than this (m).
const BAY_REACH: f64 = 380.0;

fn bay_square(x: f64, z: f64) -> (i32, i32) {
    ((x / BAY_REACH).floor() as i32, (z / BAY_REACH).floor() as i32)
}

/// What is needed to go on finding homes for people.
struct MovingIn {
    /// Lots with homes, each with the number of those up to it.
    homes: Vec<(u32, u32)>,
    jobs: u32,
    cars: usize,
    left: usize,
}

impl TownLife {
    /// `hour` is the time of day the town starts at.
    pub fn new(hub: CityHubInfo, sheet: TownSheet, sim_time: f64, hour: f64, mobile: bool) -> Self {
        let mut t = Self::empty(hub, sheet, sim_time, hour, mobile);
        t.move_in(usize::MAX);
        t
    }

    /// Without its people: they move in by and by as it is stepped, since thousands at once would be felt.
    pub fn empty(hub: CityHubInfo, sheet: TownSheet, sim_time: f64, hour: f64, mobile: bool) -> Self {
        let n_lanes = sheet.links.len() * 2;
        let mut lane_end = vec![NONE; n_lanes];
        let mut lane_start = vec![NONE; n_lanes];
        for (i, a) in sheet.arms.iter().enumerate() {
            let out = (a.link * 2 + !a.starts as u32) as usize;
            lane_start[out] = i as u32;
            lane_end[out ^ 1] = i as u32;
        }
        let mut t = TownLife {
            hub,
            hour,
            t: sim_time,
            frame: 0,
            people: Vec::new(),
            movers: Vec::new(),
            queue: BinaryHeap::new(),
            lanes: vec![VecDeque::new(); n_lanes],
            car_s: Vec::new(),
            car_v: Vec::new(),
            car_half: Vec::new(),
            car_pos: Vec::new(),
            car_dir: Vec::new(),
            car_u: Vec::new(),
            pulling: Vec::new(),
            walkers: Vec::new(),
            pavement: Default::default(),
            conflicts: Default::default(),
            claim: vec![(NONE, 0, 0, -1e9, 0.0); sheet.nodes.len()],
            wish: vec![-1e9; sheet.arms.len()],
            plea: vec![-1e9; sheet.arms.len()],
            let_in: Vec::new(),
            due: vec![(NONE, -1e9, 0.0); sheet.links.len() * 2],
            spare: Vec::new(),
            hands: Vec::new(),
            inside: vec![Vec::new(); sheet.nodes.len()],
            zebra: vec![0; sheet.arms.len()],
            bay_of: vec![NONE; sheet.bays.len()],
            bays_at: Default::default(),
            coming: None,
            lane_end,
            lane_start,
            ways: HashMap::default(),
            shops: Vec::new(),
            works: Vec::new(),
            road_out: (0..sheet.links.len() as u32).filter(|&l| sheet.links[l as usize].b == NONE).collect(),
            rail_out: (0..sheet.lines.len() as u32)
                .filter(|&l| sheet.lines[l as usize].ends.iter().any(|&e| e == NONE))
                .collect(),
            outbox: Vec::new(),
            traffic: 0,
            settled: 0,
            posts: HashMap::default(),
            room: (sheet.links.iter().map(|l| if l.b == NONE { 0.0 } else { l.len }).sum::<f64>() / 112.0) as usize + 6,
            rooms: Vec::new(),
            mobile,
            rng: (hub.seed() as u32) | 1,
            sheet,
        };
        for (b, p) in t.sheet.bays.iter().enumerate() {
            t.bays_at.entry(bay_square(p.x, p.z)).or_default().push(b as u32);
        }
        t.open_up(mobile);
        t
    }

    fn rnd(&mut self) -> f64 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 17;
        self.rng ^= self.rng << 5;
        (self.rng >> 8) as f64 / (1u32 << 24) as f64
    }

    fn pick(&mut self, n: usize) -> usize {
        ((self.rnd() * n as f64) as usize).min(n.saturating_sub(1))
    }

    pub fn day_hour(&self) -> f64 {
        self.hour.rem_euclid(24.0)
    }

    // ------------------------------------------------------------------------------------------- Population

    fn open_up(&mut self, mobile: bool) {
        // Homes and jobs are drawn in proportion to what each building holds
        let mut homes: Vec<(u32, u32)> = Vec::new();
        let (mut nh, mut nj) = (0, 0);
        for (i, l) in self.sheet.lots.iter().enumerate() {
            let i = i as u32;
            if !l.open || matches!(l.kind, LotKind::Parking(_)) {
                continue;
            }
            if l.homes > 0 {
                nh += l.homes;
                homes.push((nh, i));
            }
            if l.jobs > 0 && l.yard == NONE {
                nj += l.jobs;
                self.works.push((nj, i));
            }
            let shop = matches!(l.kind, LotKind::Mall | LotKind::Yokocho | LotKind::Park)
                || (l.jobs > 0 && matches!(l.zone, UrbanZone::CommercialCore | UrbanZone::CommercialStrip));
            if shop {
                self.shops.push(i);
            }
        }
        if homes.is_empty() || self.sheet.links.is_empty() {
            return;
        }
        if self.shops.is_empty() {
            self.shops = homes.iter().map(|h| h.1).collect();
        }
        let left = resident_cap(self.hub.tier, mobile).min(self.hub.population as usize).min(nh as usize * 3);
        self.coming = Some(Box::new(MovingIn { homes, jobs: nj, cars: 0, left }));
    }

    /// The next `n` residents get a home, a job and a car.
    fn move_in(&mut self, n: usize) {
        let Some(mut coming) = self.coming.take() else { return };
        let MovingIn { homes, jobs: nj, cars, left } = &mut *coming;
        let nj = *nj;
        let now = n.min(*left);
        *left -= now;
        for _ in 0..now {
            let draw = |v: &[(u32, u32)], r: f64| {
                let k = (r * v.last().unwrap().0 as f64) as u32;
                v[v.partition_point(|e| e.0 <= k).min(v.len() - 1)].1
            };
            let r = self.rnd();
            let home = draw(homes, r);
            // Nobody keeps a car without a place for it, and some places must stay free
            let bay = if self.rnd() < 0.62 && *cars * 100 < self.sheet.bays.len() * 62 { self.free_bay(home, BAY_REACH) } else { None };
            let has_car = bay.is_some();
            let (r, q) = (self.rnd(), self.rnd());
            let mut work = Place::Lot(home);
            let mut role = Role::Home;
            if r < 0.018 {
                role = Role::Driver([ActorKind::Truck, ActorKind::Sedan, ActorKind::Bus][((q * 3.0) as usize).min(2)]);
            } else if r < 0.62 && nj > 0 {
                let j = (self.rnd() - 0.5) * 1.6;
                // Two in three work by day, the others in shifts
                let start = if q < 0.68 { 8.3 + j } else if q < 0.86 { 14.0 + j } else { 21.5 + j };
                role = Role::Worker { start, end: (start + 8.6 + self.rnd()).rem_euclid(24.0) };
                let away = self.rnd();
                work = if away < 0.07 && !self.road_out.is_empty() {
                    let k = self.pick(self.road_out.len());
                    Place::ByRoad(self.road_out[k])
                } else if away < 0.13 && !self.rail_out.is_empty() {
                    let k = self.pick(self.rail_out.len());
                    Place::ByRail(self.rail_out[k])
                } else {
                    // Of the jobs on offer people take one close to home; those without a car look harder
                    let l = &self.sheet.lots[home as usize];
                    let (x, z) = (l.x, l.z);
                    let far = |t: &Self, j: u32| (t.sheet.lots[j as usize].x - x).span(t.sheet.lots[j as usize].z - z);
                    let mut best = NONE;
                    for _ in 0..if has_car { 5 } else { 140 } {
                        let r = self.rnd();
                        let j = draw(&self.works, r);
                        if best == NONE || far(self, j) < far(self, best) {
                            best = j;
                        }
                    }
                    Place::Lot(best)
                };
            }
            let driver = matches!(role, Role::Driver(_));
            let bay = bay.filter(|_| !driver);
            if matches!(work, Place::ByRoad(_)) && bay.is_none() {
                // Works from home then
                (work, role) = (Place::Lot(home), Role::Home);
            }
            if let Some(b) = bay {
                self.bay_of[b as usize] = self.people.len() as u32;
                *cars += 1;
            }
            let has_car = bay.is_some();
            let half = match role {
                Role::Driver(ActorKind::Truck) => 3.8,
                Role::Driver(ActorKind::Bus) => 4.6,
                _ => 2.3,
            };
            // `rnd` has 24 good bits
            let look = ((self.rnd() * 65536.0) as u32) << 16 | (self.rnd() * 65536.0) as u32;
            let mut dress = crate::person::dress(look, matches!(role, Role::Worker { .. }), role == Role::Home && !has_car && look % 3 == 0);
            if let (Role::Worker { .. }, Place::Lot(w)) = (role, work) {
                let l = &self.sheet.lots[w as usize];
                if l.walk_in() {
                    dress = uniform(l.facility(), dress);
                }
            }

            self.people.push(Resident {
                home, work, role, look, dress,
                at: Place::Lot(home), since: -1e3, next: Place::Lot(home), wake: 0.0,
                car: if driver { CarAt::Road } else { bay.map_or(CarAt::None, CarAt::Bay) }, trip: None, origin: None, abroad: None,
            });
            self.new_car(half);
        }
        if *left > 0 {
            self.coming = Some(coming);
        } else {
            self.hire_hands();
        }
    }

    /// A small crew for every field, farm, ranch and harbour, from the homes close by.
    fn hire_hands(&mut self) {
        let n = self.people.len();
        for y in 0..self.sheet.yards.len() {
            let yard = self.sheet.yards[y];
            let l = self.sheet.lots[yard.lot as usize];
            if !l.open || n < 200 {
                continue;
            }
            let r = self.rnd();
            let (crew, from) = yard.kind.crew(r);
            for _ in 0..crew {
                let mut best: Option<(f64, u32)> = None;
                for _ in 0..160 {
                    let id = self.pick(n) as u32;
                    let p = &self.people[id as usize];
                    if matches!(p.role, Role::Driver(_)) || p.car != CarAt::None || matches!(p.work, Place::ByRoad(_) | Place::ByRail(_)) || self.yard_kind(p.work).is_some() && p.role != Role::Home {
                        continue;
                    }
                    let h = &self.sheet.lots[p.home as usize];
                    let d = (h.door[0] - l.door[0]).span(h.door[1] - l.door[1]);
                    if best.is_none_or(|b| d < b.0) {
                        best = Some((d, id));
                    }
                }
                let Some((_, id)) = best else { break };
                let start = from + self.rnd();
                let p = &mut self.people[id as usize];
                p.work = Place::Lot(yard.lot);
                p.role = Role::Worker { start, end: start + 9.5 };
                p.dress = crate::person::work_clothes(p.dress, yard.kind == Rural::Harbour);
                self.hands.push((yard.lot, id));
            }
        }
    }

    fn new_car(&mut self, half: f32) {
        self.car_s.push(0.0);
        self.car_v.push(0.0);
        self.car_u.push(0.0);
        self.car_half.push(half);
        self.car_pos.push([0.0; 2]);
        self.car_dir.push((1.0, 0.0));
    }

    /// Send the next `n` residents where they belong at this hour. Spread over the first second or so, because
    /// planning thousands of trips at once would be felt.
    pub fn settle(&mut self, n: usize) {
        for id in (self.settled as usize)..(self.settled as usize + n).min(self.people.len()) {
            self.settle_in(id as u32);
            self.settled = id as u32 + 1;
        }
    }

    /// Put a resident where the time of day would have them, many of them half way.
    fn settle_in(&mut self, id: u32) {
        let (home, work, role) = (self.people[id as usize].home, self.people[id as usize].work, self.people[id as usize].role);
        let r = self.rnd();
        let h = self.day_hour();
        let half_way = match role {
            Role::Worker { start, .. } => {
                if self.on_shift(role) {
                    self.people[id as usize].at = work;
                    if let CarAt::Bay(b) = self.people[id as usize].car {
                        let far = |t: &Self, w: u32| (t.sheet.lots[w as usize].x - t.sheet.lots[home as usize].x).span(t.sheet.lots[w as usize].z - t.sheet.lots[home as usize].z);
                        match work {
                            Place::Lot(w) if far(self, w) > WALK_MAX_M => if let Some(n) = self.free_bay(w, BAY_REACH) {
                                self.bay_of[b as usize] = NONE;
                                self.bay_of[n as usize] = id;
                                self.people[id as usize].car = CarAt::Bay(n);
                            },
                            Place::ByRoad(_) => {
                                self.bay_of[b as usize] = NONE;
                                self.people[id as usize].car = CarAt::Road;
                            }
                            _ => {}
                        }
                    }
                }
                let to_start = (start - h).rem_euclid(24.0);
                if !(0.9..23.6).contains(&to_start) { r < 0.6 } else { r < 0.08 }
            }
            Role::Home => r < if (7.0..22.0).contains(&h) { 0.55 } else { 0.05 },
            Role::Driver(_) => {
                // Somewhere on their round
                for _ in 0..12 {
                    let lane = self.pick(self.lanes.len()) as u32;
                    let link = self.sheet.links[lane as usize / 2];
                    let s = self.rnd() * link.len;
                    if link.b == NONE || self.car_half[id as usize] > 3.0 && link.kind == RoadKind::Local || !self.gap_at(lane, s, 12.0, 12.0) {
                        continue;
                    }
                    let Some((dest, route)) = self.next_errand(id, lane) else { continue };
                    let p = self.on_lane(lane, s);
                    self.people[id as usize].trip = Some(Box::new(Trip {
                        dest, legs: VecDeque::from([Leg::Drive(Box::new(Drive { route, i: 0, end_s: f64::INFINITY, end_v: 3.0, v: 5.0, turn: None, granted: false }))]),
                        t: self.t, waited: 0.0, crossing: NONE, pos: [p.0, p.1, p.2], dir: p.3, pitch: 0.0, scale: 1.0, braking: false, rolled: 0.0, steer: 0.0, idle: false, aside: (0.0, 0.0), pace: 1.0,
                    }));
                    self.movers.push(id);
                    self.enter_lane(id, lane, s);
                    self.car_pos[id as usize] = [p.0 as f32, p.1 as f32];
                    self.car_dir[id as usize] = p.3;
                    return;
                }
                if !self.road_out.is_empty() {
                    let k = self.pick(self.road_out.len());
                    self.people[id as usize].at = Place::ByRoad(self.road_out[k]);
                }
                false
            }
            Role::Guest { .. } | Role::Nobody => return,
        };
        if half_way {
            let dest = match role {
                Role::Worker { .. } if self.people[id as usize].at == Place::Lot(home) => work,
                Role::Worker { .. } => self.shop_near(work),
                Role::Home => self.shop_near(Place::Lot(home)),
                _ => return,
            };
            let f = self.rnd();
            if self.set_out(id, dest) && self.skip_ahead(id, f) {
                return;
            }
            self.abandon(id);
        }
        self.plan_next(id, true);
    }

    fn on_shift(&self, role: Role) -> bool {
        match role {
            Role::Worker { start, end } => (self.day_hour() - start).rem_euclid(24.0) < (end - start).rem_euclid(24.0),
            _ => false,
        }
    }

    // ------------------------------------------------------------------------------------------- Daily routine

    /// Decide where to go next and when.
    fn plan_next(&mut self, id: u32, first: bool) {
        let me = &self.people[id as usize];
        let (home, at, work, role, look) = (Place::Lot(me.home), me.at, me.work, me.role, me.look);
        let h = self.day_hour();
        let until = |to: f64| (to - h).rem_euclid(24.0);
        let car = me.car;
        let (r, q) = (self.rnd(), self.rnd());
        let (next, stay) = match role {
            Role::Worker { start, end } => {
                if at == work && self.on_shift(role) {
                    let left = until(end);
                    let lunch = (start + 3.4 + r).rem_euclid(24.0);
                    if q < 0.55 && matches!(at, Place::Lot(_)) && until(lunch) < left - 1.5 {
                        (self.shop_near(at), until(lunch))
                    } else {
                        let after = if r < 0.4 { self.shop_near(home) } else { home };
                        (after, left + 0.3 * q)
                    }
                } else if at == home {
                    // Leave in time
                    let (a, b) = (self.spot(home), self.spot(work));
                    let d = (a.0 - b.0).span(a.1 - b.1) * 1.3;
                    let lead = if d < WALK_MAX_M * 1.3 || car == CarAt::None { d / 1.35 } else { d / 7.0 + 25.0 } / HOUR_S;
                    let mut early = until(start - lead - 0.4 * r);
                    if early > 23.0 - lead {
                        // Late already
                        early = 0.0;
                    }
                    if early > 4.0 && q < 0.45 && (7.0..20.5).contains(&h) {
                        (self.shop_near(home), 0.3 + r)
                    } else {
                        (work, early)
                    }
                } else if self.on_shift(role) && until(end) > 0.8 {
                    (work, 0.1 + 0.4 * r)
                } else {
                    (home, 0.15 + 0.8 * r)
                }
            }
            // Seeing somebody in the next town
            _ if !matches!(at, Place::Lot(_)) && !matches!(role, Role::Driver(_) | Role::Guest { .. }) => (home, 0.8 + 2.0 * r),
            Role::Home if at == home && q > 0.93 && (6.6..19.0).contains(&h) => (self.out_of_town(id).unwrap_or(home), 0.1 + r),
            Role::Home => {
                let owl = look % 5 == 0;
                let awake = if owl { !(4.0..10.0).contains(&h) } else { (6.6..21.8).contains(&h) };
                if at != home {
                    if awake && q < 0.55 { (self.shop_near(at), 0.05 + 0.35 * r) } else { (home, 0.05 + 0.3 * r) }
                } else if awake {
                    (self.shop_near(home), 0.15 + 1.2 * r)
                } else {
                    (self.shop_near(home), until(if owl { 10.0 } else { 6.6 }) + 1.6 * r)
                }
            }
            Role::Driver(_) => (self.round_trip(id), 0.02 + 0.10 * r),
            Role::Guest { errands, back } => {
                if errands == 0 {
                    (back, 0.1 + 0.5 * r)
                } else {
                    self.people[id as usize].role = Role::Guest { errands: errands - 1, back };
                    (self.shop_near(at), 0.15 + 0.7 * r)
                }
            }
            Role::Nobody => return,
        };
        self.people[id as usize].next = next;
        // Arriving in the middle of things, not everybody has just come in
        let stay = if first && stay < 3.0 && at != work { stay * q } else { stay };
        self.wake(id, self.hour + stay.max(0.01));
    }

    fn wake(&mut self, id: u32, hour: f64) {
        self.people[id as usize].wake = hour;
        self.queue.push(Wake(hour, id));
    }

    /// Somewhere in another town: by car if there is one, else by train.
    fn out_of_town(&mut self, id: u32) -> Option<Place> {
        if self.people[id as usize].car != CarAt::None && !self.road_out.is_empty() {
            let k = self.pick(self.road_out.len());
            return Some(Place::ByRoad(self.road_out[k]));
        }
        if self.rail_out.is_empty() {
            return None;
        }
        let k = self.pick(self.rail_out.len());
        Some(Place::ByRail(self.rail_out[k]))
    }

    fn spot(&self, p: Place) -> P2 {
        match p {
            Place::Lot(l) => (self.sheet.lots[l as usize].x, self.sheet.lots[l as usize].z),
            Place::ByRoad(l) => {
                let n = &self.sheet.nodes[self.sheet.links[l as usize].a as usize];
                (n.x, n.z)
            }
            Place::ByRail(l) => self.home_end(l).map_or((0.0, 0.0), |(_, s)| (self.sheet.stations[s].x, self.sheet.stations[s].z)),
        }
    }

    /// The end of a line that lies in this town, and its station.
    fn home_end(&self, line: u32) -> Option<(usize, usize)> {
        let e = self.sheet.lines[line as usize].ends;
        (0..2).find(|&i| e[i] != NONE).map(|i| (i, e[i] as usize))
    }

    /// The closest of a few shops that come to mind.
    fn shop_near(&mut self, p: Place) -> Place {
        let (x, z) = self.spot(p);
        let ideas: [u32; 7] = std::array::from_fn(|_| {
            let k = self.pick(self.shops.len());
            self.shops[k]
        });
        let best = ideas
            .into_iter()
            .filter(|&s| Place::Lot(s) != p)
            .min_by(|&a, &b| {
                let d = |l: u32| (self.sheet.lots[l as usize].x - x).span(self.sheet.lots[l as usize].z - z);
                d(a).total_cmp(&d(b))
            });
        Place::Lot(best.unwrap_or(self.shops[0]))
    }

    /// Next stop of a professional driver.
    fn round_trip(&mut self, _id: u32) -> Place {
        if self.rnd() < 0.24 && !self.road_out.is_empty() {
            let k = self.pick(self.road_out.len());
            return Place::ByRoad(self.road_out[k]);
        }
        if self.works.is_empty() {
            let k = self.pick(self.shops.len());
            return Place::Lot(self.shops[k]);
        }
        let k = self.pick(self.works.len());
        Place::Lot(self.works[k].1)
    }

    /// The nearest one within `reach`.
    fn free_bay(&self, lot: u32, reach: f64) -> Option<u32> {
        let l = &self.sheet.lots[lot as usize];
        let (i, j) = bay_square(l.x, l.z);
        let (squares, all) = if reach <= BAY_REACH { (9, 0) } else { (0, self.sheet.bays.len() as u32) };
        (0..squares)
            .filter_map(|k| self.bays_at.get(&(i + k % 3 - 1, j + k / 3 - 1)))
            .flatten()
            .copied()
            .chain(0..all)
            .filter(|&b| self.bay_of[b as usize] == NONE)
            .map(|b| (b, (self.sheet.bays[b as usize].x - l.x).span(self.sheet.bays[b as usize].z - l.z)))
            .filter(|b| b.1 < reach)
            .min_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)))
            .map(|b| b.0)
    }

    // ------------------------------------------------------------------------------------------- Routes

    /// For every junction the arm to take towards `goal`, and the distance.
    fn ways_to(&mut self, goal: u32) -> &Vec<(u32, f64)> {
        self.ways_for(goal, false)
    }

    /// Nobody walks on an expressway.
    fn ways_for(&mut self, goal: u32, on_foot: bool) -> &Vec<(u32, f64)> {
        let sheet = &self.sheet;
        self.ways.entry(goal * 2 + on_foot as u32).or_insert_with(|| {
            let mut out = vec![(NONE, f64::INFINITY); sheet.nodes.len()];
            out[goal as usize].1 = 0.0;
            let mut heap = BinaryHeap::from([Wake(0.0, goal)]);
            while let Some(Wake(d, n)) = heap.pop() {
                if d > out[n as usize].1 {
                    continue;
                }
                for a in sheet.node_arms(n) {
                    let l = &sheet.links[a.link as usize];
                    if l.b == NONE || (on_foot && l.kind == RoadKind::Highway) {
                        continue;
                    }
                    let other = if a.starts { l.b } else { l.a };
                    let cost = d + l.len / match l.kind { RoadKind::Local => 0.72, RoadKind::Highway => 1.7, _ => 1.0 } + 22.0;
                    if cost < out[other as usize].1 {
                        // Arm at the far end of this link
                        let far = sheet.nodes[other as usize].first as usize;
                        let k = sheet.node_arms(other).iter().position(|b| b.link == a.link && b.starts != a.starts).unwrap();
                        out[other as usize] = ((far + k) as u32, cost);
                        heap.push(Wake(cost, other));
                    }
                }
            }
            out
        })
    }

    /// `(junction the lane leads to, distance to it)` when leaving `(link, s)` along the lane.
    fn lane_goal(&self, lane: u32, s: f64) -> (u32, f64) {
        let l = &self.sheet.links[lane as usize / 2];
        if lane & 1 == 0 { (l.b, l.len - s) } else { (l.a, s) }
    }

    /// Lanes from one kerb to another, never turning back on the spot unless there is no other way.
    fn drive_route(&mut self, from: (u32, f64, f64), to: (u32, f64, f64)) -> Option<Vec<u32>> {
        let (l0, s0, side0) = from;
        let (l1, s1, side1) = to;
        if l0 == l1 && (s1 - s0).abs() > 26.0 {
            return Some(vec![l0 * 2 + (s1 < s0) as u32]);
        }
        let mut best: Option<(f64, u32, u32)> = None;
        for out in 0..2 {
            let (n0, d0) = self.lane_goal(l0 * 2 + out, s0);
            for inn in 0..2 {
                // Coming in along `inn` means starting from the junction behind that lane
                let (n1, d1) = self.lane_goal((l1 * 2 + inn) ^ 1, s1);
                if n0 == NONE || n1 == NONE {
                    continue;
                }
                let (hop, d) = self.ways_to(n1)[n0 as usize];
                let turns_back = if n0 == n1 { l0 == l1 } else { hop != NONE && self.sheet.arms[hop as usize].link == l0 };
                let last_back = n0 != n1 && self.last_link(n0, n1) == l1;
                let far_side = |lane: u32, side: f64| if (lane & 1 == 0) == (side > 0.0) { 0.0 } else { 18.0 };
                let c = d0 + d + d1 + far_side(out, side0) + far_side(inn, side1)
                    + if turns_back { 900.0 } else { 0.0 } + if last_back { 900.0 } else { 0.0 };
                if c.is_finite() && best.map_or(true, |b| c < b.0) {
                    best = Some((c, out, inn));
                }
            }
        }
        let (_, out, inn) = best?;
        let mut route = vec![l0 * 2 + out];
        let mut n = self.lane_goal(l0 * 2 + out, s0).0;
        let goal = self.lane_goal((l1 * 2 + inn) ^ 1, s1).0;
        while n != goal {
            let hop = self.ways_to(goal)[n as usize].0;
            let a = self.sheet.arms.get(hop as usize)?;
            route.push(a.link * 2 + !a.starts as u32);
            n = self.lane_goal(*route.last()?, 0.0).0;
            if route.len() > 200 {
                return None;
            }
        }
        route.push(l1 * 2 + inn);
        Some(route)
    }

    /// From a lane on past its end and back to the same spot, and where to stop there.
    fn round_the_block(&mut self, lane: u32, s: f64) -> Option<(Vec<u32>, f64)> {
        let link = self.sheet.links[lane as usize / 2];
        let n0 = if lane & 1 == 0 { link.b } else { link.a };
        if n0 == NONE {
            return None;
        }
        let firsts: Vec<u32> = self.sheet.node_arms(n0).iter().filter(|a| a.link != lane / 2).map(|a| a.link * 2 + !a.starts as u32).collect();
        let mut best: Option<(f64, Vec<u32>, f64)> = None;
        for inn in [lane, lane ^ 1] {
            let goal = if inn & 1 == 0 { link.a } else { link.b };
            let end_s = if inn == lane { s } else { (link.len - s - 11.0).max(1.0) };
            for &first in &firsts {
                let mut route = vec![lane, first];
                let mut n = self.lane_goal(first, 0.0).0;
                let mut cost = self.sheet.links[first as usize / 2].len + end_s;
                while n != goal && n != NONE && route.len() < 60 {
                    let hop = self.ways_to(goal)[n as usize].0;
                    let Some(a) = self.sheet.arms.get(hop as usize) else { break };
                    route.push(a.link * 2 + !a.starts as u32);
                    cost += self.sheet.links[a.link as usize].len;
                    n = self.lane_goal(*route.last().unwrap(), 0.0).0;
                }
                route.push(inn);
                if n == goal && !route.windows(2).any(|w| w[0] / 2 == w[1] / 2) && best.as_ref().is_none_or(|b| cost < b.0) {
                    best = Some((cost, route, end_s));
                }
            }
        }
        best.map(|b| (b.1, b.2))
    }

    fn last_link(&mut self, mut n: u32, goal: u32) -> u32 {
        let ways = self.ways_to(goal).clone();
        let mut last = NONE;
        for _ in 0..200 {
            if n == goal {
                break;
            }
            let Some(a) = self.sheet.arms.get(ways[n as usize].0 as usize) else { break };
            last = a.link;
            let l = &self.sheet.links[a.link as usize];
            n = if a.starts { l.b } else { l.a };
        }
        last
    }

    /// Way on foot between two kerbs, given as `(link, s, side)`. `sway` shifts people off the middle of the pavement.
    fn walk_route(&mut self, from: (u32, f64, f64), to: (u32, f64, f64), sway: f64, path: &mut Vec<Stop>) -> bool {
        let (l0, s0, side0) = from;
        let (l1, s1, side1) = to;
        if l0 == l1 && side0 == side1 {
            self.along(l0, side0, s0, s1, sway, path);
            return true;
        }
        let mut best: Option<(f64, u32, u32)> = None;
        for out in 0..2 {
            let (n0, d0) = self.lane_goal(l0 * 2 + out, s0);
            for inn in 0..2 {
                let (n1, d1) = self.lane_goal((l1 * 2 + inn) ^ 1, s1);
                if n0 != NONE && n1 != NONE {
                    let c = d0 + d1 + self.ways_for(n1, true)[n0 as usize].1;
                    if c.is_finite() && best.map_or(true, |b| c < b.0) {
                        best = Some((c, out, inn));
                    }
                }
            }
        }
        let Some((_, out, inn)) = best else { return false };
        let goal = self.lane_goal((l1 * 2 + inn) ^ 1, s1).0;
        let (mut lane, mut s, mut side) = (l0 * 2 + out, s0, side0);
        for _ in 0..200 {
            let len = self.sheet.links[lane as usize / 2].len;
            let end = if lane & 1 == 0 { len } else { 0.0 };
            self.along(lane / 2, side, s, end, sway, path);
            let arm_in = self.lane_end[lane as usize];
            let n = self.sheet.arms[arm_in as usize].node;
            let (arm_out, want) = if n == goal {
                (self.lane_start[(l1 * 2 + inn) as usize], Some(side1))
            } else {
                (self.ways_for(goal, true)[n as usize].0, None)
            };
            if arm_out == NONE {
                return false;
            }
            side = self.round_corner(arm_in, arm_out, side, want, sway, path);
            let a = self.sheet.arms[arm_out as usize];
            lane = a.link * 2 + !a.starts as u32;
            s = if a.starts { 0.0 } else { self.sheet.links[a.link as usize].len };
            if n == goal {
                self.along(l1, side, s, s1, sway, path);
                return side == side1;
            }
        }
        false
    }

    fn along(&self, link: u32, side: f64, s0: f64, s1: f64, sway: f64, path: &mut Vec<Stop>) {
        let kind = self.sheet.links[link as usize].kind;
        let off = (walk_offset(kind) + sway * kind.half_width() * 0.07) * side;
        let mut put = |s: f64| {
            let (x, z, h, tx, tz) = self.sheet.on_link(link, s);
            path.push(Stop { x: x - tz * off, z: z + tx * off, h: h + 0.04, gate: 0 });
        };
        put(s0);
        let pts = self.sheet.link_pts(link);
        if s0 < s1 {
            pts.iter().filter(|p| p[3] > s0 + 1.0 && p[3] < s1 - 1.0).for_each(|p| put(p[3]));
        } else {
            pts.iter().rev().filter(|p| p[3] < s0 - 1.0 && p[3] > s1 + 1.0).for_each(|p| put(p[3]));
        }
        put(s1);
    }

    /// Junctions follow the ground, and their pavements with them: how high one stands at a corner.
    fn corner_height(&self, node: &crate::town_sheet::SheetNode, x: f64, z: f64) -> f64 {
        // Everybody who comes by within 40 cm
        let key = ((x * 2.5).round() as i32, (z * 2.5).round() as i32);
        *self.pavement.borrow_mut().entry(key).or_insert_with(|| {
            let (x, z) = (key.0 as f64 / 2.5, key.1 as f64 / 2.5);
            let d = tangent_to_dir(self.hub.dir, self.hub.east, self.hub.north, x, z);
            (crate::terrain::terrain_height(d.x, d.y, d.z, crate::road_bed::FINE_M) + node.lift(x, z)) as f32
        }) as f64
    }

    /// Walk around a junction from one arm to another, over as few zebra crossings as possible. Returns the
    /// side of the new link one ends up on.
    fn round_corner(&self, from: u32, to: u32, side: f64, want: Option<f64>, sway: f64, path: &mut Vec<Stop>) -> f64 {
        let node = &self.sheet.nodes[self.sheet.arms[from as usize].node as usize];
        let n = node.count as i32;
        let (i, j) = ((from - node.first) as i32, (to - node.first) as i32);
        let arm = |k: i32| (node.first as i32 + k.rem_euclid(n)) as u32;
        // `ccw` side of an arm: to the left when looking away from the junction
        let ccw_of = |a: u32, side: f64| (side > 0.0) == self.sheet.arms[a as usize].starts;
        let side_of = |a: u32, ccw: bool| if ccw == self.sheet.arms[a as usize].starts { 1.0 } else { -1.0 };
        let corner = |a: u32, ccw: bool, gate: u32| {
            let q = &self.sheet.arms[a as usize];
            let kind = self.sheet.links[q.link as usize].kind;
            let off = (walk_offset(kind) + sway * kind.half_width() * 0.07) * if ccw { 1.0 } else { -1.0 };
            let (dx, dz) = (q.angle.cos(), q.angle.sin());
            let p = self.sheet.link_pts(q.link);
            let h = if q.starts { p[0][2] } else { p[p.len() - 1][2] };
            // Zebra crossings lie just inside the socket
            let r = (q.setback - 1.6).max(0.0);
            let (x, z) = (node.x + dx * r - dz * off, node.z + dz * r + dx * off);
            // From the level end of the street to the slope of the junction
            let next = &self.sheet.arms[arm((a - node.first) as i32 + if ccw { 1 } else { -1 }) as usize];
            let gap = (if ccw { next.angle - q.angle } else { q.angle - next.angle }).rem_euclid(TAU);
            let straight = (gap - TAU * 0.5).abs() < 0.30;
            let k = (q.setback - r) / ((q.setback - if straight { 0.0 } else { kind.half_width() }) * 0.34).max(1.2);
            Stop { x, z, h: lerp(h, self.corner_height(node, x, z), k.min(1.0)) + 0.04, gate }
        };
        let start = ccw_of(from, side);
        let gap = (j - i).rem_euclid(n);
        let wanted = want.map(|w| ccw_of(to, w));
        if gap == 0 {
            let end = wanted.unwrap_or(start);
            if end != start {
                path.push(corner(from, start, from + 1));
                path.push(corner(from, end, 0));
            }
            return side_of(to, end);
        }
        let extra = |arrive: bool| wanted.is_some_and(|w| w != arrive) as i32;
        let ccw_cost = !start as i32 + gap - 1 + extra(false);
        let cw_cost = start as i32 + n - gap - 1 + extra(true);
        let ccw = ccw_cost <= cw_cost;
        let (step, steps) = if ccw { (1, gap) } else { (-1, n - gap) };
        let mut on = start;
        let mut k = i;
        for hop in 0..=steps {
            let a = arm(k);
            // Leave each arm from the side facing the direction of travel
            let need = if hop == steps { wanted.unwrap_or(on) } else { ccw };
            if on != need {
                path.push(corner(a, on, a + 1));
                on = need;
            }
            path.push(corner(a, on, 0));
            if hop < steps {
                let b = arm(k + step);
                let next = corner(b, !ccw, 0);
                self.fillet(node, a, b, *path.last().unwrap(), next, ccw, path);
                k += step;
                on = !ccw;
            }
        }
        side_of(to, on)
    }

    /// The bend of the pavement between two neighbouring arms.
    #[allow(clippy::too_many_arguments)]
    fn fillet(&self, node: &crate::town_sheet::SheetNode, a: u32, b: u32, p: Stop, q: Stop, ccw: bool, path: &mut Vec<Stop>) {
        if node.walk_r > 0.0 {
            let ang = |s: &Stop| (s.z - node.z).atan2(s.x - node.x);
            let sweep = if ccw { (ang(&q) - ang(&p)).rem_euclid(TAU) } else { -(ang(&p) - ang(&q)).rem_euclid(TAU) };
            let m = (sweep.abs() / 0.35).ceil() as i32;
            for i in 0..=m {
                let t = ang(&p) + sweep * i as f64 / m.max(1) as f64;
                let (x, z) = (node.x + t.cos() * node.walk_r, node.z + t.sin() * node.walk_r);
                path.push(Stop { x, z, h: self.corner_height(node, x, z) + 0.04, gate: 0 });
            }
            return;
        }
        let d = |k: u32| (self.sheet.arms[k as usize].angle.cos(), self.sheet.arms[k as usize].angle.sin());
        let (da, db) = (d(a), d(b));
        let det = da.0 * db.1 - da.1 * db.0;
        // Where the two pavement lines would meet
        let c = if det.abs() > 0.3 {
            let t = ((q.x - p.x) * db.1 - (q.z - p.z) * db.0) / det;
            (p.x + da.0 * t, p.z + da.1 * t)
        } else {
            ((p.x + q.x) * 0.5, (p.z + q.z) * 0.5)
        };
        for t in [0.15, 0.3, 0.5, 0.7, 0.85] {
            let o = 1.0 - t;
            let f = |a: f64, m: f64, b: f64| o * o * a + 2.0 * o * t * m + t * t * b;
            let (x, z) = (f(p.x, c.0, q.x), f(p.z, c.1, q.z));
            path.push(Stop { x, z, h: self.corner_height(node, x, z) + 0.04, gate: 0 });
        }
    }

    // ------------------------------------------------------------------------------------------- Trips

    fn kerb(&self, lot: u32) -> (u32, f64, f64) {
        let l = &self.sheet.lots[lot as usize];
        (l.link, l.s, l.side)
    }

    /// `(x, z, h, direction, half width left)` on a lane.
    fn on_lane(&self, lane: u32, s: f64) -> (f64, f64, f64, P2, f64) {
        let l = &self.sheet.links[lane as usize / 2];
        let fwd = lane & 1 == 0;
        let at = if fwd { s } else { l.len - s };
        let pts = self.sheet.link_pts(lane / 2);
        let (x, z, h, tx, tz) = sample(pts, at);
        let (tx, tz) = if fwd { (tx, tz) } else { (-tx, -tz) };
        let off = lane_offset(l.kind);
        // On all four wheels, also over a crest or through a dip
        let (d0, d1) = (at.clamp(0.0, AXLE), (l.len - at).clamp(0.0, AXLE));
        let (h0, h1) = (sample(pts, at - d0).2, sample(pts, at + d1).2);
        let rise = (h1 - h0) / (d0 + d1).max(0.1);
        let h = if d0 + d1 > 0.1 { h0 + rise * d0 } else { h };
        (x - tz * off, z + tx * off, h + 0.05, (tx, tz), if fwd { rise } else { -rise })
    }

    fn lane_s(&self, lane: u32, s: f64) -> f64 {
        if lane & 1 == 0 { s } else { self.sheet.links[lane as usize / 2].len - s }
    }

    fn walk_leg(&self, id: u32, path: Vec<Stop>) -> Leg {
        Leg::Walk { path, i: 0, d: 0.0, speed: 1.15 + 0.5 * ((self.people[id as usize].look >> 8 & 255) as f64 / 255.0) }
    }

    fn sway(&self, id: u32) -> f64 {
        (self.people[id as usize].look & 255) as f64 / 127.5 - 1.0
    }

    /// Door of a plot, as the start or end of a walk.
    fn door(&self, lot: u32) -> Stop {
        let d = self.sheet.lots[lot as usize].door;
        Stop { x: d[0], z: d[1], h: d[2], gate: 0 }
    }

    fn yard_kind(&self, p: Place) -> Option<Rural> {
        let Place::Lot(l) = p else { return None };
        let y = self.sheet.lots[l as usize].yard;
        (y != NONE).then(|| self.sheet.yards[y as usize].kind)
    }

    /// `(r, f)` of a yard in town coordinates.
    fn in_yard(&self, yard: u32, r: f64, f: f64) -> [f64; 3] {
        let y = &self.sheet.yards[yard as usize];
        let l = &self.sheet.lots[y.lot as usize];
        [l.x + l.fwd.1 * r + l.fwd.0 * f, l.z - l.fwd.0 * r + l.fwd.1 * f, y.height(r, f) + 0.17]
    }

    /// Height of a park's ground.
    fn lawn(&self, lot: u32, x: f64, z: f64) -> f64 {
        let l = &self.sheet.lots[lot as usize];
        let q = l.to_inside([x, z, 0.0]);
        self.sheet.lawns[l.lawn as usize].at(q[0], q[2])
    }

    /// Somebody at work outdoors, or strolling in a park: position, heading, and whether they are walking.
    fn at_work_outdoors(&self, id: u32, lot: u32) -> ([f64; 3], P2, bool) {
        let l = &self.sheet.lots[lot as usize];
        let turn_s = if l.yard != NONE { 38.0 } else { 17.0 };
        let kind = (l.yard != NONE).then(|| self.sheet.yards[l.yard as usize].kind);
        let me = &self.people[id as usize];
        // Everybody at their own rhythm
        let turn_s = turn_s / (0.8 + 0.4 * (me.look & 255) as f64 / 255.0);
        let t = ((self.t - me.since) / turn_s).max(0.0);
        let n = t.floor();
        let point = |k: i32| {
            if k < 0 {
                // In through the gate
                self.sheet.lots[lot as usize].door
            } else if let Some(kind) = kind {
                let (r, f) = kind.work_point(id, k);
                self.in_yard(l.yard, r, f)
            } else {
                // Under the trees, on the side towards the street
                let h = |s: i32| hash3a(id as i32, k, s, 77);
                l.from_inside([9.0 * (h(1) - 0.5), 0.0, 5.5 * h(2)])
            }
        };
        let (a, b) = (point(n as i32 - 1), point(n as i32));
        // At an ordinary pace, then they stay there; a little faster where it is far
        let walk_s = ((b[0] - a[0]).span(b[1] - a[1]) / 1.15).clamp(0.01, turn_s * 0.8);
        let u = ((t - n) * turn_s / walk_s).min(1.0);
        let d = unit(b[0] - a[0] + 1e-4, b[1] - a[1]);
        let (x, z) = (lerp(a[0], b[0], u), lerp(a[1], b[1], u));
        ([x, z, if kind.is_some() { lerp(a[2], b[2], u) } else { self.lawn(lot, x, z) }], d, u < 1.0)
    }

    /// From where somebody is on a plot to the pavement.
    fn step_out(&self, id: u32, lot: u32, path: &mut Vec<Stop>) {
        let l = &self.sheet.lots[lot as usize];
        let here = self.people[id as usize].at == Place::Lot(lot);
        if here && self.outdoors(lot) {
            let p = self.at_work_outdoors(id, lot).0;
            path.push(Stop { x: p[0], z: p[1], h: p[2], gate: 0 });
            if l.kind == LotKind::Park {
                // Over the grass, up and down with it
                let n = ((l.door[0] - p[0]).span(l.door[1] - p[1]) / 1.5).ceil() as i32;
                path.extend((1..n).map(|i| {
                    let u = i as f64 / n as f64;
                    let (x, z) = (lerp(p[0], l.door[0], u), lerp(p[1], l.door[1], u));
                    Stop { x, z, h: self.lawn(lot, x, z), gate: 0 }
                }));
            }
        }
        if let (Some(r), true) = (self.rooms.iter().find(|r| r.lot == lot && r.storey == 0), here) {
            path.extend(r.way_out(id).0.into_iter().map(|p| {
                let q = l.from_inside(p);
                Stop { x: q[0], z: q[1], h: q[2], gate: 0 }
            }));
        } else if !self.outdoors(lot) {
            path.extend(l.hide.iter().rev().map(|q| Stop { x: q[0], z: q[1], h: q[2], gate: 0 }));
        }
        path.push(self.door(lot));
        path.extend(self.vias(lot).iter().rev().map(|q| Stop { x: q[0], z: q[1], h: q[2], gate: 0 }));
    }

    fn step_in(&self, lot: u32, path: &mut Vec<Stop>) {
        path.extend(self.vias(lot).iter().map(|q| Stop { x: q[0], z: q[1], h: q[2], gate: 0 }));
        path.push(self.door(lot));
        if !self.outdoors(lot) {
            path.extend(self.sheet.lots[lot as usize].hide.iter().map(|q| Stop { x: q[0], z: q[1], h: q[2], gate: 0 }));
        }
    }

    /// Whoever is there stays in sight: fields, harbours and parks.
    fn outdoors(&self, lot: u32) -> bool {
        let l = &self.sheet.lots[lot as usize];
        l.yard != NONE || l.kind == LotKind::Park
    }

    fn vias(&self, lot: u32) -> &[[f64; 3]] {
        let v = self.sheet.lots[lot as usize].via;
        &self.sheet.vias[v.0 as usize..(v.0 + v.1) as usize]
    }

    fn walk_between(&mut self, id: u32, from: Place, to: Place) -> Option<Leg> {
        let sway = self.sway(id);
        let mut path = Vec::new();
        let kerb = |t: &Self, p: Place| match p {
            Place::Lot(l) => Some(t.kerb(l)),
            Place::ByRail(l) => t.home_end(l).and_then(|(_, s)| {
                let s = &t.sheet.stations[s];
                (s.link != NONE).then_some((s.link, s.s, s.side))
            }),
            _ => None,
        };
        let (a, b) = (kerb(self, from)?, kerb(self, to)?);
        if let Place::Lot(l) = from {
            self.step_out(id, l, &mut path);
        }
        if !self.walk_route(a, b, sway, &mut path) {
            return None;
        }
        if let Place::Lot(l) = to {
            self.step_in(l, &mut path);
        }
        Some(self.walk_leg(id, path))
    }

    /// From the street through the station to a waiting spot, or back.
    fn platform_walk(&self, id: u32, station: usize, spot: f64, arriving: bool) -> Leg {
        let s = &self.sheet.stations[station];
        let (d, r) = (s.dir, (s.dir.1, -s.dir.0));
        let vias = &self.sheet.vias[s.way.0 as usize..(s.way.0 + s.way.1) as usize];
        // Not all in one line
        let aside = spot / 13.0 * 0.42;
        let mut path: Vec<Stop> = vias.iter().map(|q| Stop { x: q[0] + d.0 * aside, z: q[1] + d.1 * aside, h: q[2], gate: 0 }).collect();
        path.push(Stop { x: s.x - r.0 * WAIT_X + d.0 * spot, z: s.z - r.1 * WAIT_X + d.1 * spot, h: s.h, gate: 0 });
        if !arriving {
            path.reverse();
        }
        self.walk_leg(id, path)
    }

    /// Plan the way from where somebody is to `dest` and send them off.
    fn set_out(&mut self, id: u32, dest: Place) -> bool {
        let at = self.people[id as usize].at;
        if at == dest {
            return false;
        }
        let Some(legs) = self.legs(id, at, dest) else { return false };
        // From where they are, looking and stepping aside as they do
        let (mut p, mut dir, mut aside) = ([0.0; 3], (1.0, 0.0), (0.0, 0.0));
        if let Place::Lot(l) = at {
            let lot = &self.sheet.lots[l as usize];
            p = lot.hide[1];
            dir = lot.fwd;
            if let Some(Leg::Walk { path, .. }) = legs.front() {
                p = [path[0].x, path[0].z, path[0].h];
            }
            if self.outdoors(l) {
                dir = self.at_work_outdoors(id, l).1;
            } else if let Some(r) = self.rooms.iter().find(|r| r.lot == l && r.storey == 0) {
                let (_, d, a) = r.way_out(id);
                (dir, aside) = (lot.turn(d), lot.turn(a));
            }
        }
        let scale = matches!(at, Place::Lot(_)) as u32 as f64;
        self.people[id as usize].trip = Some(Box::new(Trip {
            dest, legs, t: self.t, waited: 0.0, crossing: NONE, pos: p, dir, pitch: 0.0, scale, braking: false, rolled: 0.0, steer: 0.0, idle: true, aside, pace: 1.0,
        }));
        self.movers.push(id);
        for r in self.rooms.iter_mut().filter(|r| Place::Lot(r.lot) == at) {
            r.leave(id);
        }
        true
    }

    fn legs(&mut self, id: u32, at: Place, dest: Place) -> Option<VecDeque<Leg>> {
        let mut legs = VecDeque::new();
        let spot = (self.people[id as usize].look >> 16 & 255) as f64 / 255.0 * 26.0 - 13.0;
        // Coming home by train
        if let Place::ByRail(line) = at {
            let (end, st) = self.home_end(line)?;
            legs.push_back(Leg::Train { line, end: 1 - end, spot, state: Rail::Riding { left: false } });
            legs.push_back(self.platform_walk(id, st, spot, false));
            legs.push_back(self.walk_between(id, at, dest)?);
            return Some(legs);
        }
        if let Place::ByRail(line) = dest {
            let (end, st) = self.home_end(line)?;
            if matches!(at, Place::Lot(_)) {
                legs.push_back(self.walk_between(id, at, dest)?);
            }
            legs.push_back(self.platform_walk(id, st, spot, true));
            legs.push_back(Leg::Train { line, end, spot, state: Rail::Waiting });
            return Some(legs);
        }
        let (a, b) = (self.spot(at), self.spot(dest));
        let far = (a.0 - b.0).span(a.1 - b.1);
        let me = &self.people[id as usize];
        let (car, driver) = (me.car, matches!(me.role, Role::Driver(_)));
        let abroad = matches!(at, Place::ByRoad(_)) || matches!(dest, Place::ByRoad(_));
        if !abroad && !driver {
            if let Some(l) = self.by_train(id, at, dest, far, spot) {
                return Some(l);
            }
        }
        let car_near = match car {
            CarAt::None | CarAt::Road => false,
            CarAt::Bay(b) => {
                let q = &self.sheet.bays[b as usize];
                (q.x - a.0).span(q.z - a.1) < 420.0
            }
        } || matches!(at, Place::ByRoad(_));
        if (far > WALK_MAX_M && car_near) || driver || abroad {
            if let Some(l) = self.by_car(id, at, dest) {
                return Some(l);
            }
            if driver || abroad {
                return None;
            }
        }
        legs.push_back(self.walk_between(id, at, dest)?);
        Some(legs)
    }

    /// Two stations of the same line, one near each end of the trip.
    fn by_train(&mut self, id: u32, at: Place, dest: Place, far: f64, spot: f64) -> Option<VecDeque<Leg>> {
        if far < 420.0 {
            return None;
        }
        let (a, b) = (self.spot(at), self.spot(dest));
        let near = |s: u32, p: P2| {
            let s = &self.sheet.stations[s as usize];
            (s.link != NONE).then(|| (s.x - p.0).span(s.z - p.1))
        };
        let (_, line, end) = (0..self.sheet.lines.len())
            .flat_map(|l| [(l, 0), (l, 1)])
            .filter_map(|(l, e)| {
                let ends = self.sheet.lines[l].ends;
                if ends[0] == NONE || ends[1] == NONE {
                    return None;
                }
                let d = near(ends[e], a)? + near(ends[1 - e], b)?;
                (d < far * 0.75 && d < 620.0).then_some((d, l, e))
            })
            .min_by(|p, q| p.0.total_cmp(&q.0))?;
        let ends = self.sheet.lines[line].ends;
        let (s0, s1) = (ends[end] as usize, ends[1 - end] as usize);
        let sway = self.sway(id);
        let (Place::Lot(l0), Place::Lot(l1)) = (at, dest) else { return None };
        let hang = |s: &crate::town_sheet::SheetStation| (s.link, s.s, s.side);
        let mut to = Vec::new();
        self.step_out(id, l0, &mut to);
        let mut from = Vec::new();
        let (k0, k1, h0, h1) = (self.kerb(l0), self.kerb(l1), hang(&self.sheet.stations[s0]), hang(&self.sheet.stations[s1]));
        if !self.walk_route(k0, h0, sway, &mut to) || !self.walk_route(h1, k1, sway, &mut from) {
            return None;
        }
        self.step_in(l1, &mut from);
        Some(VecDeque::from([
            self.walk_leg(id, to),
            self.platform_walk(id, s0, spot, true),
            Leg::Train { line: line as u32, end, spot, state: Rail::Waiting },
            self.platform_walk(id, s1, spot, false),
            self.walk_leg(id, from),
        ]))
    }

    /// Curve between a bay (`dir` points to the street) and a lane, from the bay to the lane if `out`; with its
    /// length and whether it crosses the other lane.
    fn pull_leg(&self, p: [f64; 3], dir: P2, lane: u32, s: f64, out: bool, bay: u32) -> Leg {
        let (x, z, h, t, _) = self.on_lane(lane, s);
        let d = (x - p[0]).span(z - p[1]) * 0.46;
        // Backing out, the tail swings against the direction of the lane; driving in, the nose comes along it
        let mut curve = [(p[0], p[1]), (p[0] + dir.0 * d, p[1] + dir.1 * d), (x + t.0 * d, z + t.1 * d), (x, z)];
        let mut h = (p[2], h);
        if !out {
            curve.reverse();
            h = (h.1, h.0);
        }
        // `t` turned right points to the kerb of an oncoming lane
        let crosses = (p[0] - x) * t.1 - (p[1] - z) * t.0 > 0.0;
        Leg::Pull { curve, h, len: curve_len(&curve), d: 0.0, lane, s, started: false, out, crosses, bay }
    }

    fn by_car(&mut self, id: u32, at: Place, dest: Place) -> Option<VecDeque<Leg>> {
        let mut legs = VecDeque::new();
        let car = self.people[id as usize].car;
        let driver = matches!(self.people[id as usize].role, Role::Driver(_));
        // Where a car stands: kerb, position, heading
        let bay_kerb = |t: &Self, b: u32| {
            let q = t.sheet.bays[b as usize];
            let l = &t.sheet.lots[q.lot as usize];
            // Along the street, level with the bay
            let (.., tx, tz) = t.sheet.on_link(l.link, l.s);
            let s = (l.s + (q.x - l.x) * tx + (q.z - l.z) * tz).clamp(1.0, t.sheet.links[l.link as usize].len - 1.0);
            ((l.link, s, l.side), [q.x, q.z, q.h], l.fwd)
        };
        let len = |t: &Self, lane: u32| t.sheet.links[lane as usize / 2].len;
        let start = match (at, car) {
            (Place::ByRoad(_), _) => None,
            (Place::Lot(_), CarAt::Bay(b)) => Some(bay_kerb(self, b)),
            _ => return None,
        };
        let bay = match dest {
            // A free bay, but not one that is hardly closer than the start
            Place::Lot(l) if !driver => {
                let (a, b) = (self.spot(at), self.spot(dest));
                Some(self.free_bay(l, if start.is_some() { ((a.0 - b.0).span(a.1 - b.1) * 0.6).min(420.0) } else { 1e9 })?)
            }
            _ => None,
        };
        let stop = bay.map(|b| bay_kerb(self, b));
        let from = match (at, &start) {
            (Place::ByRoad(l), _) => (l, len(self, l * 2), 1.0),
            (_, Some(k)) => k.0,
            _ => return None,
        };
        let to = match (dest, &stop) {
            (Place::ByRoad(l), _) => (l, len(self, l * 2), 1.0),
            (_, Some(k)) => k.0,
            (Place::Lot(l), None) => self.kerb(l),
            _ => return None,
        };
        let route = self.drive_route(from, to)?;
        let (first, last) = (route[0], *route.last()?);
        let mut s0 = 0.0;
        if let (Some((k, p, dir)), Place::Lot(l)) = (start, at) {
            let mut path = Vec::new();
            self.step_out(id, l, &mut path);
            if !self.walk_route(self.kerb(l), k, self.sway(id), &mut path) {
                return None;
            }
            path.push(Stop { x: p[0] - dir.1 * 1.32, z: p[1] + dir.0 * 1.32, h: p[2], gate: 0 });
            legs.push_back(self.walk_leg(id, path));
            legs.push_back(Leg::Board { into: true, u: 0.0 });
            // Backs into the lane a little further back
            s0 = (self.lane_s(first, from.1) - 5.0).clamp(2.6, (len(self, first) - 6.0).max(2.7));
            legs.push_back(self.pull_leg(p, dir, first, s0, true, match car { CarAt::Bay(b) => b, _ => NONE }));
        }
        let mut end_s = f64::INFINITY;
        if stop.is_some() {
            end_s = (self.lane_s(last, to.1) - 5.5).max(1.0);
            if route.len() == 1 {
                end_s = end_s.max(s0 + 1.0);
            }
        }
        legs.push_back(Leg::Drive(Box::new(Drive { route, i: 0, end_s, end_v: if stop.is_some() { 1.5 } else { 3.0 }, v: 0.0, turn: None, granted: false })));
        if let (Some((k, p, dir)), Some(b), Place::Lot(l)) = (stop, bay, dest) {
            legs.push_back(self.pull_leg(p, dir, last, end_s, false, b));
            legs.push_back(Leg::Board { into: false, u: 0.0 });
            let mut path = vec![Stop { x: p[0] - dir.1 * 1.32, z: p[1] + dir.0 * 1.32, h: p[2], gate: 0 }];
            if !self.walk_route(k, self.kerb(l), self.sway(id), &mut path) {
                return None;
            }
            self.step_in(l, &mut path);
            legs.push_back(self.walk_leg(id, path));
            self.bay_of[b as usize] = id;
        }
        Some(legs)
    }

    /// Drop a trip that has not touched the road yet.
    fn abandon(&mut self, id: u32) {
        self.people[id as usize].trip = None;
        self.movers.retain(|&m| m != id);
        // A bay reserved for the arrival, unless the car stands in it
        let mine = self.people[id as usize].car;
        for b in 0..self.bay_of.len() {
            if self.bay_of[b] == id && mine != CarAt::Bay(b as u32) {
                self.bay_of[b] = NONE;
            }
        }
    }

    /// Start a trip somewhere along the way.
    fn skip_ahead(&mut self, id: u32, f: f64) -> bool {
        let mut trip = self.people[id as usize].trip.take().unwrap();
        // The longest leg
        let size = |l: &Leg| match l {
            Leg::Walk { path, speed, .. } => path.windows(2).map(|w| (w[1].x - w[0].x).span(w[1].z - w[0].z)).sum::<f64>() / speed,
            Leg::Drive(d) => d.route.iter().map(|&l| self.sheet.links[l as usize / 2].len).sum::<f64>() / 9.0,
            _ => 0.0,
        };
        let k = (0..trip.legs.len()).max_by(|&a, &b| size(&trip.legs[a]).total_cmp(&size(&trip.legs[b]))).unwrap_or(0);
        trip.legs.drain(..k);
        let mut ok = true;
        match &mut trip.legs[0] {
            Leg::Walk { path, i, d, .. } => {
                let mut rem = f * path.windows(2).map(|w| (w[1].x - w[0].x).span(w[1].z - w[0].z)).sum::<f64>();
                while *i + 2 < path.len() {
                    let l = (path[*i + 1].x - path[*i].x).span(path[*i + 1].z - path[*i].z);
                    if rem < l {
                        break;
                    }
                    rem -= l;
                    *i += 1;
                }
                *d = rem;
                let (a, b) = (path[*i], path[*i + 1]);
                let k = (rem / (b.x - a.x).span(b.z - a.z).max(1e-3)).min(1.0);
                trip.pos = [lerp(a.x, b.x, k), lerp(a.z, b.z, k), lerp(a.h, b.h, k)];
                trip.dir = unit(b.x - a.x, b.z - a.z);
                trip.scale = 1.0;
                trip.idle = false;
            }
            Leg::Drive(dr) => {
                dr.i = ((f * dr.route.len() as f64) as usize).min(dr.route.len() - 1);
                let lane = dr.route[dr.i];
                let len = self.sheet.links[lane as usize / 2].len;
                let max = if dr.i + 1 == dr.route.len() { dr.end_s } else { len };
                let s = self.rng as f64 / u32::MAX as f64 * max;
                ok = self.gap_at(lane, s, 9.0, 9.0);
                if ok {
                    self.leave_bay(id);
                    self.enter_lane(id, lane, s);
                    dr.v = 5.0;
                    let p = self.on_lane(lane, s);
                    trip.pos = [p.0, p.1, p.2];
                    trip.dir = p.3;
                    trip.scale = 1.0;
                    self.people[id as usize].car = CarAt::Road;
                }
            }
            _ => ok = false,
        }
        self.people[id as usize].trip = Some(trip);
        ok
    }

    fn leave_bay(&mut self, id: u32) {
        if let CarAt::Bay(b) = self.people[id as usize].car {
            self.bay_of[b as usize] = NONE;
        }
    }

    // ------------------------------------------------------------------------------------------- Lanes

    fn gap_at(&self, lane: u32, s: f64, behind: f64, ahead: f64) -> bool {
        self.lanes[lane as usize].iter().all(|&o| {
            let d = self.car_s[o as usize] as f64 - s;
            let pad = self.car_half[o as usize] as f64;
            if d >= 0.0 { d > ahead + pad } else { -d > behind + pad + self.car_v[o as usize] as f64 * 1.4 }
        })
    }

    fn enter_lane(&mut self, id: u32, lane: u32, s: f64) {
        self.car_s[id as usize] = s as f32;
        let q = &mut self.lanes[lane as usize];
        let at = q.iter().position(|&o| self.car_s[o as usize] < s as f32).unwrap_or(q.len());
        q.insert(at, id);
    }

    fn quit_lane(&mut self, id: u32, lane: u32) {
        self.lanes[lane as usize].retain(|&o| o != id);
    }

    /// Streets that simply go on in another direction, without a junction in between.
    fn just_a_bend(&self, lane: u32) -> bool {
        let arm = &self.sheet.arms[self.lane_end[lane as usize] as usize];
        arm.setback < 1.0
    }

    /// The way across for a car whose nose is at the line.
    fn turn_from(&self, lane: u32, next: u32, half: f64) -> Turn {
        let mut t = self.turn(lane, next);
        let len = self.sheet.links[lane as usize / 2].len;
        let (x, z, h, dir, _) = self.on_lane(lane, (len - half).max(0.0));
        t.len = if t.circle.is_none() { curve_len(&turn_curve([(x, z), t.p[1]], [dir, t.t[1]])) } else { t.len + half };
        t.p[0] = (x, z);
        t.t[0] = dir;
        t.h = between(h, t.h[4], t.h[8]);
        t
    }

    /// The same with the road under it as it is: junctions follow the ground.
    fn on_the_ground(&self, mut t: Turn) -> Turn {
        let hub = &self.hub;
        let ground = |p: P2| { let d = tangent_to_dir(hub.dir, hub.east, hub.north, p.0, p.1); crate::terrain::terrain_height(d.x, d.y, d.z, 5.45) };
        let g: [f64; 9] = std::array::from_fn(|k| ground(t.at(k as f64 / 8.0).0));
        let (e0, e1) = (t.h[0] - g[0], t.h[8] - g[8]);
        t.h = std::array::from_fn(|k| g[k] + lerp(e0, e1, k as f64 / 8.0));
        t
    }

    fn turn(&self, lane: u32, next: u32) -> Turn {
        let arm = &self.sheet.arms[self.lane_end[lane as usize] as usize];
        let node = &self.sheet.nodes[arm.node as usize];
        let (x0, z0, h0, t0, _) = self.on_lane(lane, self.sheet.links[lane as usize / 2].len);
        let (x1, z1, h1, t1, _) = self.on_lane(next, 0.0);
        let mut circle = None;
        let mut len = curve_len(&turn_curve([(x0, z0), (x1, z1)], [t0, t1]));
        if node.circle > 0.0 {
            // Keep left, so clockwise seen from above; `east x north` turns the plan's angles the same way
            let a0 = (z0 - node.z).atan2(x0 - node.x);
            let a1 = (z1 - node.z).atan2(x1 - node.x);
            let mut sweep = -(a0 - a1).rem_euclid(TAU);
            if sweep > -0.5 {
                sweep -= TAU;
            }
            circle = Some(((node.x, node.z), node.circle, a0, sweep));
            len = (x0 - node.x).span(z0 - node.z) - node.circle + (x1 - node.x).span(z1 - node.z) - node.circle + sweep.abs() * node.circle;
        }
        Turn { node: arm.node, from: lane, to: next, u: 0.0, len, p: [(x0, z0), (x1, z1)], t: [t0, t1], h: between(h0, node.h + 0.05, h1), circle }
    }

    // ------------------------------------------------------------------------------------------- Stepping

    /// Advance to `sim_time`. `eye` and `player` are in town coordinates; the player's car is an obstacle.
    pub fn step(&mut self, sim_time: f64, eye: P2, player: Option<Player>) {
        let dt = (sim_time - self.t).clamp(0.0, 0.5);
        self.t = sim_time;
        self.frame = self.frame.wrapping_add(1);
        let night = !(5.0..23.0).contains(&self.day_hour());
        self.hour += dt / HOUR_S * if night { 2.5 } else { 1.0 };

        if self.coming.is_some() {
            self.move_in(if self.mobile { 40 } else { 120 });
            return;
        }
        self.settle(if self.mobile { 30 } else { 120 });
        // Planning a way takes a while: on a phone the others leave a few frames later
        let mut leaving = if self.mobile { 2 } else { 12 };
        for _ in 0..40 {
            if leaving == 0 {
                break;
            }
            if self.queue.peek().is_none_or(|w| w.0 > self.hour) {
                break;
            }
            let Wake(due, id) = self.queue.pop().unwrap();
            if due != self.people[id as usize].wake {
                continue;
            }
            let next = self.people[id as usize].next;
            // Heard on the radio that the streets are full: leave a little later
            if self.people[id as usize].trip.is_some() || self.people[id as usize].role == Role::Nobody || self.people[id as usize].abroad.is_some() {
                continue;
            }
            if let Some(later) = self.held(id) {
                self.wake(id, self.hour + later);
                continue;
            }
            let drives = self.people[id as usize].car != CarAt::None;
            if drives && self.traffic >= self.room {
                let later = 0.05 + 0.15 * self.rnd();
                self.wake(id, self.hour + later);
                continue;
            }
            leaving -= 1;
            if !self.set_out(id, next) {
                // No way there, or already there: think again
                self.people[id as usize].next = Place::Lot(self.people[id as usize].home);
                self.plan_next(id, false);
            }
        }

        self.traffic = 0;
        self.zebra.iter_mut().for_each(|z| *z = 0);
        for &m in &self.movers {
            let trip = self.people[m as usize].trip.as_ref().unwrap();
            self.traffic += trip.legs.iter().any(|l| matches!(l, Leg::Drive(_))) as usize;
            let c = trip.crossing;
            if c != NONE {
                self.zebra[c as usize] = self.zebra[c as usize].saturating_add(1);
            }
        }
        self.let_in.retain(|q| sim_time - q.2 < 3.5);
        self.pulling.clear();
        self.walkers.clear();
        for &m in &self.movers {
            let trip = self.people[m as usize].trip.as_ref().unwrap();
            match trip.legs.front() {
                Some(Leg::Pull { started: true, .. }) => self.pulling.push((m, self.body(m, (trip.pos[0], trip.pos[1]), trip.dir))),
                Some(Leg::Walk { .. }) if (trip.pos[0] - eye.0).span(trip.pos[1] - eye.1) < CROWD_M => {
                    self.walkers.push((trip.pos[0] + trip.aside.0, trip.pos[1] + trip.aside.1));
                }
                _ => {}
            }
        }
        let mut k = 0;
        while k < self.movers.len() {
            let id = self.movers[k];
            let trip = self.people[id as usize].trip.as_ref().unwrap();
            let away = (trip.pos[0] - eye.0).span(trip.pos[1] - eye.1);
            let near = away < if self.mobile { 240.0 } else { 420.0 };
            if !near && (id.wrapping_add(self.frame)) % 6 != 0 {
                k += 1;
                continue;
            }
            let mut trip = self.people[id as usize].trip.take().unwrap();
            let step = (self.t - trip.t).clamp(0.0, 1.0);
            trip.t = self.t;
            let was = (trip.pos, trip.dir);
            let mut done = step > 0.0 && self.advance(id, &mut trip, step, player);
            trip.roll(was);
            // Nobody watches a jam far away: spare them the rest of it
            if !done && trip.waited > 60.0 && away > 600.0 && !matches!(self.people[id as usize].role, Role::Driver(_)) && matches!(trip.dest, Place::Lot(_)) && matches!(trip.legs.front(), Some(Leg::Drive(_))) {
                self.park_now(id, &trip);
                done = true;
            }
            if done {
                self.people[id as usize].at = trip.dest;
                self.people[id as usize].since = self.t;
                if let Place::Lot(l) = trip.dest {
                    let above = self.lives_above(id, l);
                    let (dress, hour) = (self.people[id as usize].dress, self.day_hour());
                    let staff = self.people[id as usize].work == trip.dest;
                    let lot = &self.sheet.lots[l as usize];
                    if let Some(r) = self.rooms.iter_mut().find(|r| r.lot == l && r.storey == 0) {
                        // `turn` is its own inverse but for the sides
                        let back = |d: P2| (d.1 * lot.fwd.0 - d.0 * lot.fwd.1, d.0 * lot.fwd.0 + d.1 * lot.fwd.1);
                        r.enter(id, dress, staff, above, hour, lot.to_inside(trip.pos), back(trip.aside), back(trip.dir));
                    }
                }
                self.movers.swap_remove(k);
                if matches!(self.people[id as usize].role, Role::Guest { .. }) && !matches!(trip.dest, Place::Lot(_)) {
                    // Back in their own town
                    self.people[id as usize].role = Role::Nobody;
                    self.people[id as usize].car = CarAt::None;
                    self.spare.push(id);
                    continue;
                }
                self.plan_next(id, false);
            } else {
                self.people[id as usize].trip = Some(trip);
                k += 1;
            }
        }
        self.make_way(dt, eye, player);
    }

    /// The buildings one can look into from `eye` at height `h`, with the people in them.
    pub fn look_inside(&mut self, eye: P2, h: f64, dt: f64, player: Option<Player>) {
        let mobile = self.mobile;
        let far = |l: &crate::town_sheet::SheetLot| ((l.x - eye.0).span(l.z - eye.1) - l.width * 0.5).max(0.0) + (h - l.base_h - 9.0).max(0.0);
        // The storey the viewer is on, if they are inside
        let mine = self.sheet.lots.iter().position(|l| {
            let q = l.to_inside([eye.0, eye.1, h - 1.4]);
            q[0].abs().max(q[2].abs()) < l.width * 0.5 && q[1] > 6.0 && q[1] < l.height && l.walk_in()
        });
        let up = mine.and_then(|i| {
            let k = self.sheet.lots[i].tower()?.storey_at(h - 1.4 - self.sheet.lots[i].base_h);
            (k > 0).then_some((i as u32, k))
        });
        self.rooms.retain(|r| if r.storey == 0 { far(&self.sheet.lots[r.lot as usize]) < ROOM_M + 14.0 } else { up == Some((r.lot, r.storey)) });
        if self.coming.is_some() || (self.settled as usize) < self.people.len() {
            return;
        }
        let most = if mobile { 12 } else { 24 };
        let want = match up {
            Some(u) if !self.rooms.iter().any(|r| (r.lot, r.storey) == u) => Some(u),
            _ if self.rooms.len() < if mobile { 3 } else { 6 } => {
                let lots = &self.sheet.lots;
                (0..lots.len() as u32)
                    .filter(|&i| lots[i as usize].walk_in() && !self.rooms.iter().any(|r| r.lot == i && r.storey == 0))
                    .map(|i| (far(&lots[i as usize]), i))
                    .filter(|q| q.0 < ROOM_M)
                    .min_by(|a, b| a.0.total_cmp(&b.0))
                    .map(|q| (q.1, 0))
            }
            _ => None,
        };
        if let Some((lot, k)) = want {
            let l = &self.sheet.lots[lot as usize];
            let plan = if k == 0 { l.interior() } else { crate::interior::Interior::storey(&l.tower().unwrap(), k, l.zone as u8, l.arch, l.seed) };
            self.open_room(Room::new(lot, k, plan, most));
        }
        let (t, hour) = (self.t, self.day_hour());
        for r in &mut self.rooms {
            let l = &self.sheet.lots[r.lot as usize];
            r.step(dt, t, hour, player.filter(|p| p[3] < 1.0).map(|p| l.to_inside([p[0], p[1], p[2]])));
        }
        self.come_and_go();
    }

    /// Whoever is there when the player comes near, and those one would expect at this hour.
    fn open_room(&mut self, mut room: Room) {
        let (lot, hour) = (room.lot, self.day_hour());
        let seen = |id: u32| self.rooms.iter().any(|r| r.lot == lot && r.folk.iter().any(|f| f.id == id));
        let inside: Vec<_> = (0..self.people.len() as u32)
            .filter(|&i| {
                let p = &self.people[i as usize];
                p.at == Place::Lot(lot) && p.trip.is_none() && p.abroad.is_none() && p.role != Role::Nobody && self.lives_above(i, lot) == (room.storey > 0) && !seen(i)
            })
            .map(|i| (i, self.people[i as usize].dress, self.people[i as usize].work == Place::Lot(lot)))
            .collect();
        room.fill(inside.into_iter(), hour, self.t);
        let (staff, others) = room.missing(hour);
        let mut more = Vec::new();
        for staff in std::iter::repeat_n(true, staff).chain(std::iter::repeat_n(false, others)) {
            let Some(id) = self.find_somebody(lot, staff, false) else { continue };
            self.people[id as usize].at = Place::Lot(lot);
            self.people[id as usize].since = self.t;
            self.engage(id, lot, staff, room.plan.facility);
            self.plan_next(id, true);
            more.push((id, self.people[id as usize].dress, staff));
        }
        room.fill(more.into_iter(), hour, self.t);
        self.rooms.push(room);
    }

    fn engage(&mut self, id: u32, lot: u32, staff: bool, at: crate::interior::Facility) {
        if staff {
            let p = &mut self.people[id as usize];
            p.work = Place::Lot(lot);
            p.dress = uniform(at, crate::person::dress(p.look, true, false));
        }
    }

    /// Somebody who is out of sight and has time for a visit to `lot`, or could work there. `near`: within a walk.
    fn find_somebody(&mut self, lot: u32, staff: bool, near: bool) -> Option<u32> {
        let (x, z) = self.spot(Place::Lot(lot));
        let n = self.people.len();
        let first = self.pick(n);
        let hour = self.day_hour();
        (0..n).map(|k| ((first + k * 7) % n) as u32).take(if near { n } else { 4000 }).find(|&id| {
            let p = &self.people[id as usize];
            let Place::Lot(at) = p.at else { return false };
            if p.trip.is_some() || p.abroad.is_some() || at == lot || p.home == lot || self.outdoors(at) || self.rooms.iter().any(|r| r.lot == at) {
                return false;
            }
            let fits = match p.role {
                Role::Worker { start, end } if staff => self.on_shift(p.role) && p.at == p.work && p.car == CarAt::None && (end - hour).rem_euclid(24.0) > 0.7 && (start - hour).rem_euclid(24.0) > 1.0,
                Role::Worker { start, .. } => !staff && !self.on_shift(p.role) && (start - hour).rem_euclid(24.0) > 2.0,
                Role::Home => !staff,
                _ => false,
            };
            fits && (!near || {
                let q = self.spot(p.at);
                (45.0..240.0).contains(&(q.0 - x).span(q.1 - z))
            })
        })
    }

    /// Must somebody stay where they are? Then for how long, in hours.
    fn held(&mut self, id: u32) -> Option<f64> {
        let hour = self.day_hour();
        for r in &mut self.rooms {
            if self.people[id as usize].at != Place::Lot(r.lot) {
                continue;
            }
            if r.busy(id, hour) {
                return Some(0.08);
            }
            // Down with the lift first
            if r.storey > 0 && r.to_lift(id) {
                return Some(0.03);
            }
        }
        None
    }

    /// Customers who are done go on their way; others are asked in from the houses around.
    fn come_and_go(&mut self) {
        let hour = self.day_hour();
        for k in 0..self.rooms.len() {
            let (lot, storey) = (self.rooms[k].lot, self.rooms[k].storey);
            if let Some(&id) = self.rooms[k].ready.first() {
                if storey > 0 {
                    self.rooms[k].ready.remove(0);
                    self.rooms[k].to_lift(id);
                    self.wake(id, self.hour + 0.1);
                } else {
                    let next = self.people[id as usize].next;
                    let home = Place::Lot(self.people[id as usize].home);
                    if !self.set_out(id, next) && !self.set_out(id, home) {
                        self.rooms[k].stay(id, self.t);
                    }
                }
            }
            let dest = Place::Lot(lot);
            let coming = if storey > 0 { 0 } else {
                self.movers.iter().filter(|&&m| self.people[m as usize].trip.as_ref().is_some_and(|t| t.dest == dest)).count()
            };
            let Some(staff) = self.rooms[k].calls(coming, hour, self.t) else { continue };
            // A storey up they step out of the lift
            let Some(id) = self.find_somebody(lot, staff, storey == 0) else { continue };
            let what = self.rooms[k].plan.facility;
            if storey > 0 {
                self.engage(id, lot, staff, what);
                self.people[id as usize].at = dest;
                self.people[id as usize].since = self.t;
                self.plan_next(id, false);
                let dress = self.people[id as usize].dress;
                self.rooms[k].emerge(id, dress, staff, hour);
            } else if self.set_out(id, dest) {
                self.engage(id, lot, staff, what);
            }
        }
    }

    /// Is this point, in the town's coordinates, in one of those buildings?
    fn under_roof(&self, p: &[f64; 3]) -> bool {
        self.rooms.iter().filter(|r| r.storey == 0).any(|r| self.in_room(r, p))
    }

    /// In the building of this room, on whatever storey.
    fn in_room(&self, r: &Room, p: &[f64; 3]) -> bool {
        let (q, half) = (self.sheet.lots[r.lot as usize].to_inside(*p), r.plan.half());
        q[0].abs() < half.0 && q[2].abs() < half.1 && (-0.5..90.0).contains(&q[1])
    }

    /// At home in a building whose ground floor is something else.
    fn lives_above(&self, id: u32, lot: u32) -> bool {
        let p = &self.people[id as usize];
        p.home == lot && p.work != Place::Lot(lot) && !matches!(self.sheet.lots[lot as usize].arch, 5 | 6 | 8)
    }

    /// Things people have to walk round, `[x, z, radius, foot, top]`.
    pub fn set_posts(&mut self, posts: impl Iterator<Item = [f32; 5]>) {
        self.posts.clear();
        for p in posts {
            self.posts.entry(((p[0] / 4.0).floor() as i32, (p[1] / 4.0).floor() as i32)).or_default().push(p);
        }
    }

    /// People near the viewer step aside for oncoming and standing people, posts and the player, queue behind
    /// slower ones, and never share the same spot.
    fn make_way(&mut self, dt: f64, eye: P2, player: Option<Player>) {
        struct Body {
            id: u32,
            base: [f64; 3],
            dir: P2,
            off: P2,
            speed: f64,
        }
        let mut all: Vec<Body> = Vec::new();
        for &m in &self.movers {
            let trip = self.people[m as usize].trip.as_mut().unwrap();
            let speed = match trip.legs.front() {
                Some(Leg::Walk { speed, .. }) if trip.scale > 0.3 => if trip.idle { 0.0 } else { *speed },
                Some(Leg::Train { state: Rail::Waiting, .. }) => 0.0,
                _ => {
                    let k = (-6.0 * dt).exp();
                    trip.aside = (trip.aside.0 * k, trip.aside.1 * k);
                    trip.pace = 1.0;
                    continue;
                }
            };
            if (trip.pos[0] - eye.0).span(trip.pos[1] - eye.1) > CROWD_M {
                trip.aside = (0.0, 0.0);
                trip.pace = 1.0;
                continue;
            }
            all.push(Body { id: m, base: trip.pos, dir: trip.dir, off: trip.aside, speed });
        }
        all.sort_by(|a, b| a.base[0].total_cmp(&b.base[0]));
        const SEE: f64 = 2.8;
        let at = |b: &Body| (b.base[0] + b.off.0, b.base[1] + b.off.1);
        // Neighbours, by index into `all`
        let mut pairs: Vec<(usize, usize)> = Vec::new();
        for i in 0..all.len() {
            for j in i + 1..all.len() {
                let (a, b) = (&all[i], &all[j]);
                if b.base[0] - a.base[0] > SEE + 2.0 {
                    break;
                }
                if (b.base[1] - a.base[1]).abs() < SEE + 2.0 && (b.base[2] - a.base[2]).abs() < 1.6 {
                    pairs.push((i, j));
                }
            }
        }
        // How far left (negative) and right each has to step, and the pace behind somebody slower
        let mut want = vec![(0.0f64, 0.0f64, 1.0f64); all.len()];
        // `clear` metres are needed between me and something at `q`; `share` of the way is mine to go
        let dodge = |w: &mut (f64, f64, f64), me: &Body, q: P2, clear: f64, share: f64| {
            let (dx, dz) = (q.0 - me.base[0], q.1 - me.base[1]);
            let r = (me.dir.1, -me.dir.0);
            let ahead = dx * me.dir.0 + dz * me.dir.1;
            if ahead < -clear || ahead > SEE {
                return;
            }
            let ease = smooth((SEE - ahead) / 1.6) * share;
            let side = dx * r.0 + dz * r.1;
            // Pass on the nearer side; head on, everybody keeps left
            let now = side - me.off.0 * r.0 - me.off.1 * r.1;
            if now > -0.12 {
                w.0 = w.0.min((side - clear) * ease);
            } else {
                w.1 = w.1.max((side + clear) * ease);
            }
        };
        for &(i, j) in &pairs {
            for (i, j) in [(i, j), (j, i)] {
                let (me, o) = (&all[i], &all[j]);
                if me.speed == 0.0 {
                    continue;
                }
                let same = me.dir.0 * o.dir.0 + me.dir.1 * o.dir.1;
                if o.speed > 0.0 && same > 0.5 {
                    let (p, q) = (at(me), at(o));
                    let (dx, dz) = (q.0 - p.0, q.1 - p.1);
                    let (al, ac) = (dx * me.dir.0 + dz * me.dir.1, (dx * me.dir.1 - dz * me.dir.0).abs());
                    if al > 0.0 && al < 1.3 && ac < 0.5 && o.speed < me.speed {
                        want[i].2 = want[i].2.min(o.speed / me.speed);
                    }
                } else {
                    dodge(&mut want[i], me, at(o), ELBOW_M + 0.04, if o.speed > 0.0 { 0.55 } else { 1.0 });
                }
            }
        }
        let posts_near = |x: f64, z: f64| {
            let (i, j) = ((x / 4.0).floor() as i32, (z / 4.0).floor() as i32);
            (i - 1..=i + 1).flat_map(move |i| (j - 1..=j + 1).map(move |j| (i, j))).filter_map(|c| self.posts.get(&c)).flatten()
        };
        for (me, w) in all.iter().zip(&mut want) {
            if me.speed == 0.0 {
                continue;
            }
            for p in posts_near(me.base[0], me.base[1]) {
                if me.base[2] > p[3] as f64 - 0.5 && me.base[2] < p[4] as f64 {
                    dodge(w, me, (p[0] as f64, p[1] as f64), p[2] as f64 + 0.32, 1.0);
                }
            }
            if let Some(p) = player.filter(|p| p[3] < 1.0 && (p[2] - me.base[2]).abs() < 1.6) {
                dodge(w, me, (p[0], p[1]), p[3] + 0.42, 1.0);
            }
        }
        for (b, w) in all.iter_mut().zip(&want) {
            if b.speed > 0.0 {
                let x = (w.0 + w.1).clamp(-0.85, 0.85);
                let goal = (b.dir.1 * x, -b.dir.0 * x);
                let (gx, gz) = (goal.0 - b.off.0, goal.1 - b.off.1);
                let k = (1.0 - (-5.0 * dt).exp()).min(1.3 * dt / gx.span(gz).max(1e-6));
                b.off = (b.off.0 + gx * k, b.off.1 + gz * k);
            }
        }
        for _ in 0..3 {
            for &(i, j) in &pairs {
                let (p, q) = (at(&all[i]), at(&all[j]));
                let (mut dx, mut dz) = (q.0 - p.0, q.1 - p.1);
                let d = dx.span(dz);
                if d >= ELBOW_M {
                    continue;
                }
                if d < 0.02 {
                    let a = (all[i].id ^ all[j].id) as f64;
                    (dx, dz) = (a.cos(), a.sin());
                } else {
                    (dx, dz) = (dx / d, dz / d);
                }
                let push = ((ELBOW_M - d) * 0.5).min(2.5 * dt.max(0.01));
                all[i].off = (all[i].off.0 - dx * push, all[i].off.1 - dz * push);
                all[j].off = (all[j].off.0 + dx * push, all[j].off.1 + dz * push);
            }
        }
        for (b, w) in all.iter().zip(&want) {
            let mut off = b.off;
            let mut cap: f64 = if b.speed > 0.0 { 1.0 } else { 1.9 };
            if b.speed == 0.0 {
                // Not off the kerb or the platform
                let over = off.0 * b.dir.0 + off.1 * b.dir.1 - 0.15;
                if over > 0.0 {
                    off = (off.0 - b.dir.0 * over, off.1 - b.dir.1 * over);
                }
            }
            // Out of the way of the player
            if let Some(p) = player.filter(|p| (p[2] - b.base[2]).abs() < 2.0) {
                let (dx, dz) = (b.base[0] + off.0 - p[0], b.base[1] + off.1 - p[1]);
                let (d, need) = (dx.span(dz), p[3] + 0.34);
                if d < need {
                    let u = unit(dx + 1e-4, dz);
                    let push = (need - d).min(4.0 * dt);
                    off = (off.0 + u.0 * push, off.1 + u.1 * push);
                    cap = 2.8;
                }
            }
            let l = off.0.span(off.1);
            if l > cap {
                off = (off.0 * cap / l, off.1 * cap / l);
            }
            let trip = self.people[b.id as usize].trip.as_mut().unwrap();
            trip.aside = off;
            trip.pace = w.2;
        }
    }

    /// End a car trip at its destination without driving the rest of the way.
    fn park_now(&mut self, id: u32, trip: &Trip) {
        if let Some(Leg::Drive(d)) = trip.legs.front() {
            self.quit_lane(id, d.route[d.i]);
            if let Some(t) = &d.turn {
                self.inside[t.node as usize].retain(|q| q.0 != id);
            }
        }
        let bay = (0..self.bay_of.len()).find(|&b| self.bay_of[b] == id);
        self.people[id as usize].car = match (bay, trip.dest) {
            (Some(b), _) => CarAt::Bay(b as u32),
            _ => CarAt::Road,
        };
    }

    fn advance(&mut self, id: u32, trip: &mut Trip, dt: f64, player: Option<Player>) -> bool {
        let Some(mut leg) = trip.legs.pop_front() else { return true };
        // Behind the door the room takes over, if there is one to be seen
        let last = trip.legs.is_empty() && matches!(leg, Leg::Walk { .. }) && self.rooms.iter().any(|r| r.storey == 0 && Place::Lot(r.lot) == trip.dest);
        // No way into the bay for a long time, perhaps because somebody opposite wants to turn as well
        if let Leg::Pull { started: false, out: false, lane, s, bay, .. } = leg {
            if trip.waited > 35.0 + (id % 16) as f64 {
                if let Some((route, end_s)) = self.round_the_block(lane, s) {
                    let b = self.sheet.bays[bay as usize];
                    let dir = self.sheet.lots[b.lot as usize].fwd;
                    trip.legs.push_front(self.pull_leg([b.x, b.z, b.h], dir, *route.last().unwrap(), end_s, false, bay));
                    leg = Leg::Drive(Box::new(Drive { route, i: 0, end_s, end_v: 1.5, v: 0.0, turn: None, granted: false }));
                    trip.waited = 0.0;
                }
            }
        }
        let done = match &mut leg {
            Leg::Walk { path, i, d, speed } => self.walk(trip, path, i, d, *speed, last, dt, player),
            Leg::Board { into, u } => {
                *u += dt / 1.8;
                trip.idle = true;
                trip.crossing = NONE;
                if *into && *u >= 1.0 {
                    self.people[id as usize].car = CarAt::Road;
                }
                *u >= 1.0
            }
            Leg::Pull { curve, h, len, d, lane, s, started, out, crosses, bay } => {
                let (lane, s, len) = (*lane, *s, *len);
                let other = self.sheet.links[lane as usize / 2].len - s;
                if !*started {
                    trip.waited += dt;
                    let tired = trip.waited > 25.0;
                    let (back, front) = if trip.waited > 70.0 { (2.0, 1.5) } else if tired { (4.0, 3.0) } else { (13.0, 6.0) };
                    let way = |u: f64| bezier(curve, u).0;
                    // Somebody may be about to come round the corner
                    let corner = |lane: u32, s: f64| s < 16.0 && {
                        let arm = self.lane_start[lane as usize];
                        arm != NONE && self.inside[self.sheet.arms[arm as usize].node as usize].iter().any(|q| q.2 == lane)
                    };
                    let clear = (!*out || !corner(lane, s) && self.gap_at(lane, s, back, front))
                        && (!*crosses || !corner(lane ^ 1, other))
                        && (!*crosses || self.gap_at(lane ^ 1, other, back, front))
                        && self.pulling.iter().all(|o| o.0 == id || (0..=4).all(|i| {
                            let p = way(i as f64 / 4.0);
                            (p.0 - o.1.p.0).span(p.1 - o.1.p.1) > 7.0
                        }));
                    // Only for a while, and only if nothing else is in the way: the street must not wait for ever
                    let ready = !*out || self.gap_at(lane, s, back, front);
                    if !clear && *crosses && ready && trip.waited > 18.0 && (trip.waited - 18.0) % 40.0 < if *out { 12.0 } else if trip.waited > 60.0 { 40.0 } else { 28.0 } {
                        let ask = (lane ^ 1, other, self.t);
                        match self.let_in.iter_mut().find(|q| q.0 == ask.0 && (q.1 - ask.1).abs() < 1.0) {
                            Some(q) => *q = ask,
                            None => self.let_in.push(ask),
                        }
                    }
                    if clear {
                        *started = true;
                        trip.waited = 0.0;
                        self.people[id as usize].car = CarAt::Road;
                        if *out {
                            self.enter_lane(id, lane, s);
                        }
                        self.car_v[id as usize] = 0.0;
                    }
                }
                // Backing out, the car looks the other way
                let sign = if *out { -1.0 } else { 1.0 };
                if *started {
                    let u = (*d / len).min(1.0);
                    let ahead = |m: f64| {
                        let (p, t) = bezier(curve, (u + m / len).min(1.0));
                        CarBody { p, dir: t, half: 2.5 }
                    };
                    let someone = |x: f64, z: f64, r: f64| {
                        let q = CarBody { p: (x, z), dir: (1.0, 0.0), half: r };
                        !q.round_touches(&ahead(0.0)) && (q.round_touches(&ahead(0.9)) || q.round_touches(&ahead(1.9)))
                    };
                    let blocked = player.is_some_and(|p| (p[2] - trip.pos[2]).abs() < 3.0 && someone(p[0], p[1], p[3] + 0.3))
                        || trip.waited < 8.0 && self.walkers.iter().any(|w| (w.0 - trip.pos[0]).abs() < 7.0 && (w.1 - trip.pos[1]).abs() < 7.0 && someone(w.0, w.1, 0.35));
                    if blocked {
                        trip.waited += dt;
                    } else {
                        *d += if *out { 2.4 } else { 3.2 } * dt;
                    }
                    trip.braking = blocked;
                }
                let u = (*d / len).min(1.0);
                let (p, t) = bezier(curve, u);
                if *started || *out {
                    trip.pos = [p.0, p.1, lerp(h.0, h.1, u)];
                    trip.dir = (t.0 * sign, t.1 * sign);
                }
                trip.pitch += ((h.1 - h.0) / len.max(1.0) * sign - trip.pitch) * (3.0 * dt).min(1.0);
                trip.scale = 1.0;
                self.car_pos[id as usize] = [trip.pos[0] as f32, trip.pos[1] as f32];
                self.car_dir[id as usize] = trip.dir;
                let done = *started && *d >= len;
                if done && *out {
                    self.bay_of[*bay as usize] = NONE;
                }
                if done && !*out {
                    self.quit_lane(id, lane);
                    self.people[id as usize].car = CarAt::Bay(*bay);
                }
                done
            }
            Leg::Drive(dr) => self.drive(id, trip, dr, dt, player),
            Leg::Train { line, end, spot, state } => {
                let done = self.ride(trip, *line, *end, *spot, state, dt);
                let l = self.sheet.lines[*line as usize];
                if done && l.ends[1 - *end] == NONE {
                    let me = &self.people[id as usize];
                    self.outbox.push(Crossing {
                        from: self.sheet.id, to: l.calls[1 - *end].0, kind: ActorKind::Pedestrian, look: me.look, v: 0.0,
                        home: me.origin.or(Some((self.sheet.id, id))), rail: Some(l.calls),
                    });
                }
                done
            }
        };
        if done {
            trip.waited = 0.0;
            trip.idle = matches!(leg, Leg::Board { .. });
            return trip.legs.is_empty();
        }
        trip.legs.push_front(leg);
        false
    }

    /// Room to the player's vehicle, if it is in the way.
    fn ahead_of(&self, trip: &Trip, player: Option<Player>) -> Option<f64> {
        let p = player?;
        let (dx, dz) = (p[0] - trip.pos[0], p[1] - trip.pos[1]);
        let along = dx * trip.dir.0 + dz * trip.dir.1;
        let across = (dx * trip.dir.1 - dz * trip.dir.0).abs();
        (along > 0.0 && along < 24.0 && across < 1.1 + p[3].min(1.2) && (p[2] - trip.pos[2]).abs() < 4.0).then_some(along - 3.0 - p[3])
    }

    #[allow(clippy::too_many_arguments)]
    fn walk(&mut self, trip: &mut Trip, path: &[Stop], i: &mut usize, d: &mut f64, speed: f64, last: bool, dt: f64, player: Option<Player>) -> bool {
        trip.idle = false;
        let mut go = speed * trip.pace * dt;
        // Let the player's vehicle pass
        if let Some(p) = player.filter(|p| p[3] > 1.0) {
            if (p[0] - trip.pos[0]).span(p[1] - trip.pos[1]) < 3.4 && (p[2] - trip.pos[2]).abs() < 3.0 {
                go = 0.0;
                trip.idle = true;
            }
        }
        while *i + 1 < path.len() {
            if last && *i + 3 >= path.len() {
                return true;
            }
            let (a, b) = (path[*i], path[*i + 1]);
            let l = (b.x - a.x).span(b.z - a.z);
            if a.gate != 0 && *d <= 0.0 {
                let arm = a.gate - 1;
                trip.waited += dt;
                let clear = match self.sheet.arms[arm as usize].signal {
                    Some(p) => walk_green(p, self.t),
                    None => trip.waited > 7.0 || !self.car_coming(arm),
                } && !self.arm_busy(arm) && self.t - self.plea[arm as usize] > 1.5;
                if !clear {
                    if trip.waited > 5.0 {
                        self.wish[arm as usize] = self.t;
                    }
                    trip.idle = true;
                    trip.crossing = NONE;
                    trip.pos = [a.x, a.z, a.h];
                    // Face the crossing
                    let (tx, tz) = unit(b.x - a.x, b.z - a.z);
                    let k = (dt * 4.0).min(1.0);
                    trip.dir = unit(lerp(trip.dir.0, tx, k) + 1e-5, lerp(trip.dir.1, tz, k));
                    return false;
                }
                trip.crossing = arm;
                trip.waited = 0.0;
                *d = 1e-6;
            }
            if a.gate != 0 {
                // Briskly
                go *= 1.35;
            }
            if *d + go < l {
                *d += go;
                let f = *d / l;
                trip.pos = [lerp(a.x, b.x, f), lerp(a.z, b.z, f), lerp(a.h, b.h, f)];
                let (tx, tz) = unit(b.x - a.x, b.z - a.z);
                let k = (dt * 7.0).min(1.0);
                trip.dir = unit(lerp(trip.dir.0, tx, k) + 1e-5, lerp(trip.dir.1, tz, k));
                trip.scale = (trip.scale + dt * 2.0).min(1.0);
                return false;
            }
            go -= l - *d;
            *d = 0.0;
            *i += 1;
            trip.crossing = NONE;
        }
        true
    }

    /// Is a car about to use this arm of the junction?
    fn arm_busy(&self, arm: u32) -> bool {
        self.inside[self.sheet.arms[arm as usize].node as usize]
            .iter()
            .any(|&(o, l, n)| self.lane_end[l as usize] == arm && self.car_u[o as usize] < 0.4 || self.lane_start[n as usize] == arm)
    }

    fn car_coming(&self, arm: u32) -> bool {
        let a = &self.sheet.arms[arm as usize];
        let lane = (a.link * 2 + a.starts as u32) as usize;
        let len = self.sheet.links[a.link as usize].len;
        !self.inside[a.node as usize].is_empty()
            || self.lanes[lane].front().is_some_and(|&c| {
                let left = len - self.car_s[c as usize] as f64;
                self.car_v[c as usize] > 1.5 && left < 5.0 + self.car_v[c as usize] as f64 * 3.0
            })
    }

    /// Outline of a car, for "would these two touch?".
    fn body(&self, id: u32, p: P2, dir: P2) -> CarBody {
        CarBody { p, dir, half: self.car_half[id as usize] as f64 }
    }

    /// The part of its way across the junction in which a car on `b` is in the way of one on `a`; both are
    /// `(from, to, long vehicle)`.
    fn conflict(&self, a: (u32, u32, bool), b: (u32, u32, bool)) -> Option<(f32, f32)> {
        let key = (a.0 * 2 + a.2 as u32, a.1, b.0 * 2 + b.2 as u32, b.1);
        if let Some(&hit) = self.conflicts.borrow().get(&key) {
            return hit;
        }
        let along = |q: (u32, u32, bool)| -> Vec<CarBody> {
            let half = if q.2 { 4.6 } else { 2.3 };
            let t = self.turn_from(q.0, q.1, half);
            let n = (t.len / 0.9).ceil().max(4.0) as i32;
            // Until the tail is out
            (0..=n + 3).map(|i| {
                let u = i as f64 / n as f64;
                let (p, dir) = t.at(u.min(1.0));
                let over = (u - 1.0).max(0.0) * t.len;
                CarBody { p: (p.0 + dir.0 * over, p.1 + dir.1 * over), dir, half }
            }).collect()
        };
        let (pa, pb) = (along(a), along(b));
        let n = pb.len() as f32 - 4.0;
        let mut hit: Option<(f32, f32)> = None;
        for (i, q) in pb.iter().enumerate() {
            if pa.iter().any(|p| p.touches(q, 0.45)) {
                let u = i as f32 / n;
                hit = Some(hit.map_or((u, u), |h| (h.0, u)));
            }
        }
        self.conflicts.borrow_mut().insert(key, hit);
        hit
    }

    /// May a car enter the junction at the end of `lane` and go on into `next`?
    fn may_enter(&self, id: u32, lane: u32, next: u32, v: f64, waited: f64) -> Go {
        let (in_arm, out_arm) = (self.lane_end[lane as usize], self.lane_start[next as usize]);
        let arm_in = &self.sheet.arms[in_arm as usize];
        let node = &self.sheet.nodes[arm_in.node as usize];
        if let Some(p) = arm_in.signal {
            if !car_green(p, self.t, v > 5.0) {
                return Go::Stop;
            }
        }
        // A full street: whoever has waited very long for room on it goes first
        let due = self.due[next as usize];
        if due.0 != id && self.t - due.1 < 3.0 && waited < due.2 {
            return Go::Stop;
        }
        // Never block the junction
        let half = self.car_half[id as usize] as f64;
        let inside = &self.inside[arm_in.node as usize];
        if let Some(&o) = self.lanes[next as usize].back() {
            let coming: f64 = inside.iter().filter(|q| q.2 == next).map(|q| self.car_half[q.0 as usize] as f64 * 2.0 + 2.0).sum();
            if (self.car_s[o as usize] - self.car_half[o as usize]) as f64 <= half * 2.0 + 1.5 + coming {
                return Go::Stop;
            }
        }
        for arm in [in_arm, out_arm] {
            // People on the crossing, or tired of waiting for one
            if self.zebra[arm as usize] > 0 || arm_in.signal.is_none() && self.t - self.wish[arm as usize] < 1.5 && waited < 9.0 {
                return Go::Stop;
            }
        }
        let c = self.claim[arm_in.node as usize];
        let claimed = c.0 != id && self.t - c.3 < 1.5 && c.1 != lane && waited < c.4;
        if node.circle > 0.0 {
            if claimed {
                return Go::Stop;
            }
            let turn = self.turn(lane, next);
            let clear = inside.len() < 5
                && inside.iter().all(|&(o, l, _)| {
                    let q = self.car_pos[o as usize];
                    l == lane || (q[0] as f64 - turn.p[0].0).span(q[1] as f64 - turn.p[0].1) > 12.0 + half + self.car_half[o as usize] as f64
                });
            return if clear { Go::Now } else { Go::Yield };
        }
        let me = (lane, next, half > 3.0);
        let clear = |o: u32, l: u32, n: u32| {
            l == lane || self.conflict(me, (l, n, self.car_half[o as usize] > 3.0)).is_none_or(|c| self.car_u[o as usize] > c.1 + 0.04)
        };
        if !inside.iter().all(|&(o, l, n)| clear(o, l, n)) {
            return Go::Yield;
        }
        // Somebody has waited long for a gap: leave them one
        if claimed && self.conflict(me, (c.1, c.2, true)).is_some() {
            return Go::Stop;
        }
        Go::Now
    }

    /// Room ahead of a car that follows `path` (a pose for every distance), up to `far` metres.
    fn room_along(&self, id: u32, far: f64, path: &dyn Fn(f64) -> (P2, P2), others: &[CarBody]) -> f64 {
        let (p, d) = path(0.0);
        let here = self.body(id, p, d);
        // Whoever touches already would only lock up with me
        let near: Vec<&CarBody> = others
            .iter()
            .filter(|o| (o.p.0 - p.0).span(o.p.1 - p.1) < far + o.half + here.half + 2.0 && !o.touches(&here, 0.0))
            .collect();
        if near.is_empty() {
            return far;
        }
        let n = (far / 0.7).ceil() as usize;
        for i in 1..=n {
            let s = i as f64 * 0.7;
            let (p, d) = path(s);
            let me = self.body(id, p, d);
            if near.iter().any(|o| o.touches(&me, 0.25)) {
                return s - 0.7;
            }
        }
        far
    }

    fn drive(&mut self, id: u32, trip: &mut Trip, dr: &mut Drive, dt: f64, player: Option<Player>) -> bool {
        let me = id as usize;
        let half = self.car_half[me] as f64;
        let heavy = half > 3.0;
        trip.crossing = NONE;
        let mut cap = f64::INFINITY;
        if let Some(gap) = self.ahead_of(trip, player) {
            cap = brake_to(gap - half + 2.3);
        }
        // Cars moving in or out of a bay
        for o in &self.pulling {
            if o.0 != id && (o.1.p.0 - trip.pos[0]).span(o.1.p.1 - trip.pos[1]) < 32.0 {
                if let Some(gap) = o.1.ahead_of((trip.pos[0], trip.pos[1]), trip.dir) {
                    if gap > half * 0.5 {
                        cap = cap.min(brake_to(gap - half - 1.2));
                    }
                }
            }
        }
        // Lorries, buses and taxis are on the road all day: think of the next errand in time
        if matches!(self.people[me].role, Role::Driver(_)) && dr.i + 1 == dr.route.len() && dr.turn.is_none() {
            let lane = dr.route[dr.i];
            if self.sheet.links[lane as usize / 2].b != NONE || lane & 1 == 1 {
                if let Some((dest, r)) = self.next_errand(id, lane) {
                    trip.dest = dest;
                    dr.route = r;
                    dr.i = 0;
                    dr.end_s = f64::INFINITY;
                }
            }
        }
        let accel = if heavy { 1.5 } else { 2.4 };
        let mut done = false;
        if let Some(turn) = &mut dr.turn {
            // Across the junction, not into anybody there or into the queue behind it
            let node = turn.node as usize;
            let far = dr.v * dr.v / 6.8 + 3.5;
            let mut others: Vec<CarBody> = Vec::new();
            for &(o, l, n) in &self.inside[node] {
                if o == id || (self.car_u[o as usize] <= 0.0 && self.lanes[l as usize].contains(&o)) {
                    continue;
                }
                let q = CarBody { p: (self.car_pos[o as usize][0] as f64, self.car_pos[o as usize][1] as f64), dir: self.car_dir[o as usize], half: self.car_half[o as usize] as f64 };
                // Two that came from one lane and part, or go one behind the other: only the one behind looks
                let behind = l == turn.from && n == turn.to && self.car_u[o as usize] < self.car_u[me];
                // Round an island, whoever is behind gives way
                let behind = behind || turn.circle.is_some_and(|(c, ..)| {
                    let ang = |x: f64, z: f64| (z - c.1).atan2(x - c.0);
                    (ang(trip.pos[0], trip.pos[1]) - ang(q.p.0, q.p.1)).rem_euclid(TAU) > std::f64::consts::PI
                });
                if !behind {
                    others.push(q);
                }
            }
            for lane in [turn.to, turn.to ^ 1] {
                let q = &self.lanes[lane as usize];
                if let Some(&o) = if lane == turn.to { q.back() } else { q.front() } {
                    others.push(CarBody { p: (self.car_pos[o as usize][0] as f64, self.car_pos[o as usize][1] as f64), dir: self.car_dir[o as usize], half: self.car_half[o as usize] as f64 });
                }
            }
            if trip.waited < 14.0 {
                let (u0, len) = (turn.u, turn.len.max(0.5));
                let t: &Turn = turn;
                let path = |s: f64| {
                    let u = u0 + s / len;
                    let (p, d) = t.at(u.min(1.0));
                    let over = (u - 1.0).max(0.0) * len;
                    ((p.0 + d.0 * over, p.1 + d.1 * over), d)
                };
                let room = self.room_along(id, far, &path, &others);
                if room < far {
                    cap = cap.min(brake_to(room - 0.5));
                }
            }
            let bend = (turn.t[0].0 * turn.t[1].1 - turn.t[0].1 * turn.t[1].0).abs();
            let limit = if turn.circle.is_some() { 6.5 } else { lerp(10.0, 5.0, bend) };
            let v = (dr.v + accel * dt).min(limit).min(cap).max(0.0);
            // Once somebody has squeezed past they keep going, or they would block the junction all day
            let past = (14.0..18.0).contains(&trip.waited);
            trip.waited = if v < 0.3 || past { trip.waited + dt } else { 0.0 };
            trip.braking = v < dr.v - 0.02 || v < 0.1;
            dr.v = v;
            turn.u += v * dt / turn.len.max(0.5);
            let u = turn.u.min(1.0);
            self.car_u[me] = u as f32;
            let (p, t) = turn.at(u);
            let road = |u: f64| { let k = (u * 8.0).floor().clamp(0.0, 7.0); lerp(turn.h[k as usize], turn.h[k as usize + 1], u * 8.0 - k) };
            let w = AXLE / turn.len.max(2.0 * AXLE);
            let (h0, h1) = (road(u - w), road(u + w));
            trip.pos = [p.0, p.1, 0.5 * (h0 + h1)];
            trip.dir = t;
            trip.pitch = (h1 - h0) / (2.0 * w * turn.len.max(2.0 * AXLE));
            if turn.u >= 1.0 {
                self.inside[node].retain(|q| q.0 != id);
                let over = (turn.u - 1.0) * turn.len;
                dr.turn = None;
                dr.i += 1;
                dr.granted = false;
                self.enter_lane(id, dr.route[dr.i], over.min(1.0));
            }
        } else {
            let lane = dr.route[dr.i];
            let link = self.sheet.links[lane as usize / 2];
            let len = link.len;
            let mut s = self.car_s[me] as f64;
            let limit = match link.kind {
                RoadKind::Highway => 21.0,
                RoadKind::Arterial => 13.0,
                _ => 8.6,
            } * if heavy { 0.85 } else { 0.92 + 0.16 * (self.people[me].look >> 24) as f64 / 255.0 };
            if !self.lanes[lane as usize].contains(&id) {
                // Back from out of town: wait for a gap at the edge of the map
                trip.scale = 0.0;
                if self.gap_at(lane, 0.0, 1.0, 6.0) {
                    self.enter_lane(id, lane, 0.0);
                    dr.v = limit * 0.7;
                    (trip.pos, trip.dir) = { let p = self.on_lane(lane, 0.0); ([p.0, p.1, p.2], p.3) };
                }
                return false;
            }
            let q = &self.lanes[lane as usize];
            let at = q.iter().position(|&o| o == id).unwrap_or(0);
            let on_last = dr.i + 1 == dr.route.len();
            let follow = |gap: f64, vo: f64| (vo * vo * 0.8 + 2.0 * 3.4 * gap.max(0.0)).sqrt().min(gap.max(0.0) / dt.max(0.02));
            let mut tail = f64::INFINITY;
            if at > 0 {
                let o = q[at - 1] as usize;
                tail = follow(self.car_s[o] as f64 - s - self.car_half[o] as f64 - half - 1.8, self.car_v[o] as f64);
            } else if !on_last {
                let next = dr.route[dr.i + 1];
                if self.just_a_bend(lane) {
                    if let Some(&o) = self.lanes[next as usize].back() {
                        let o = o as usize;
                        tail = follow(len - s + self.car_s[o] as f64 - self.car_half[o] as f64 - half - 1.8, self.car_v[o] as f64);
                    }
                } else {
                    // The one in front may still be leaving the lane
                    for &(o, l, _) in &self.inside[self.sheet.arms[self.lane_end[lane as usize] as usize].node as usize] {
                        if l == lane && o != id {
                            let o = o as usize;
                            let (dx, dz) = (self.car_pos[o][0] as f64 - trip.pos[0], self.car_pos[o][1] as f64 - trip.pos[1]);
                            if dx * trip.dir.0 + dz * trip.dir.1 > 0.0 {
                                tail = tail.min(follow(dx.span(dz) - self.car_half[o] as f64 - half - 1.4, self.car_v[o] as f64));
                            }
                        }
                    }
                }
            }
            cap = cap.min(tail);
            // Leave a gap for somebody who has long wanted to cross
            for q in self.let_in.iter().filter(|q| q.0 == lane && self.t - q.2 < 3.0) {
                let room = q.1 - s - half - 4.5;
                if room > 0.0 && room < 30.0 {
                    cap = cap.min(brake_to(room)).min(room * 0.9 / dt.max(0.02));
                }
            }
            if on_last {
                if link.b != NONE || lane & 1 == 1 {
                    cap = cap.min((dr.end_v * dr.end_v + 2.0 * 3.0 * (dr.end_s - s).max(0.0)).sqrt());
                }
            } else if !dr.granted && !self.just_a_bend(lane) {
                let next = dr.route[dr.i + 1];
                let left = len - s - half;
                let node = self.sheet.arms[self.lane_end[lane as usize] as usize].node as usize;
                // Ask when the way to the line is free
                let first = at == 0 || self.inside[node].iter().any(|e| e.0 == q[at - 1]);
                if left < dr.v * dr.v / 5.0 + 3.0 {
                    let go = if first { self.may_enter(id, lane, next, dr.v, trip.waited) } else { Go::Stop };
                    if go == Go::Now {
                        // From now on the others leave the way across to me
                        dr.granted = true;
                        self.car_u[me] = 0.0;
                        self.inside[node].push((id, lane, next));
                        if self.claim[node].0 == id {
                            self.claim[node] = (NONE, 0, 0, -1e9, 0.0);
                        }
                    } else {
                        cap = cap.min(brake_to(left - 0.4));
                        if first && trip.waited > 50.0 {
                            let due = self.due[next as usize];
                            if due.0 == id || self.t - due.1 > 3.0 || trip.waited > due.2 {
                                self.due[next as usize] = (id, self.t, trip.waited);
                            }
                        }
                        // In turns: if the street beyond is full, the people must not wait with me
                        if first && trip.waited > 35.0 && (trip.waited - 35.0) % 24.0 < 9.0 {
                            for arm in [self.lane_end[lane as usize], self.lane_start[next as usize]] {
                                self.plea[arm as usize] = self.t;
                            }
                        }
                        let c = self.claim[node];
                        if go == Go::Yield && trip.waited > 6.0 && (c.0 == id || self.t - c.3 > 1.5 || trip.waited > c.4 + 3.0) {
                            self.claim[node] = (id, lane, next, self.t, trip.waited);
                        }
                    }
                }
            }
            let v = (dr.v + accel * dt).min(limit).min(cap).max(0.0).max(dr.v - 9.0 * dt).min(tail);
            trip.waited = if v < 0.3 { trip.waited + dt } else { 0.0 };
            trip.braking = v < dr.v - 0.02 || v < 0.1;
            dr.v = v;
            s += v * dt;
            if on_last {
                done = s >= dr.end_s.min(len);
                s = s.min(len);
            } else if self.just_a_bend(lane) {
                if s >= len - 0.01 {
                    let next = dr.route[dr.i + 1];
                    self.quit_lane(id, lane);
                    dr.i += 1;
                    self.enter_lane(id, next, (s - len).max(0.0));
                    self.car_v[me] = v as f32;
                    return false;
                }
            } else if s + half >= len && dr.granted {
                let next = dr.route[dr.i + 1];
                let t = self.on_the_ground(self.turn_from(lane, next, half));
                self.quit_lane(id, lane);
                self.car_u[me] = 1e-4;
                dr.turn = Some(t);
            } else if !dr.granted && s + half > len - 0.02 {
                // At the line
                s = s.min((len - half - 0.02).max(self.car_s[me] as f64));
                dr.v = 0.0;
            }
            self.car_s[me] = s as f32;
            let (x, z, h, dir, pitch) = self.on_lane(lane, s);
            trip.pos = [x, z, h];
            trip.dir = dir;
            trip.pitch = pitch;
            trip.scale = 1.0;
            if done && link.b == NONE && lane & 1 == 0 {
                self.quit_lane(id, lane);
                let home = self.people[me].origin.or((!matches!(self.people[me].role, Role::Driver(_))).then_some((self.sheet.id, id)));
                self.outbox.push(Crossing { from: self.sheet.id, to: link.to.unwrap(), kind: self.vehicle(id), look: self.people[me].look, v, home, rail: None });
            }
        }
        self.car_pos[me] = [trip.pos[0] as f32, trip.pos[1] as f32];
        self.car_dir[me] = trip.dir;
        self.car_v[me] = dr.v as f32;
        done
    }

    /// Where a professional driver on `lane` goes next, and how.
    fn next_errand(&mut self, id: u32, lane: u32) -> Option<(Place, Vec<u32>)> {
        let len = self.sheet.links[lane as usize / 2].len;
        let n0 = self.lane_goal(lane, if lane & 1 == 0 { len } else { 0.0 }).0;
        if n0 == NONE {
            return None;
        }
        let mut fallback = None;
        for _ in 0..8 {
            let dest = self.round_trip(id);
            let (l1, ends) = match dest {
                Place::ByRoad(l) => (l, [l * 2, l * 2]),
                Place::Lot(l) => { let l = self.kerb(l).0; (l, [l * 2, l * 2 + 1]) }
                _ => continue,
            };
            if l1 == lane / 2 {
                continue;
            }
            // Come in over whichever end is nearer
            let start = |t: &Self, inn: u32| { let l = &t.sheet.links[inn as usize / 2]; if inn & 1 == 0 { l.a } else { l.b } };
            let mut best: Option<(f64, u32)> = None;
            for inn in ends {
                let n1 = start(self, inn);
                let c = self.ways_to(n1)[n0 as usize].1;
                if c.is_finite() && best.is_none_or(|b| c < b.0) {
                    best = Some((c, inn));
                }
            }
            let Some((_, inn)) = best else { continue };
            let goal = start(self, inn);
            let (mut n, mut route) = (n0, vec![lane]);
            while n != goal && route.len() < 200 {
                let hop = self.ways_to(goal)[n as usize].0;
                let Some(a) = self.sheet.arms.get(hop as usize) else { break };
                let next = a.link * 2 + !a.starts as u32;
                route.push(next);
                n = self.lane_goal(next, 0.0).0;
            }
            route.push(inn);
            let turns_back = route.windows(2).any(|w| w[0] / 2 == w[1] / 2);
            if n == goal && !turns_back {
                return Some((dest, route));
            }
            if n == goal && fallback.is_none() {
                fallback = Some((dest, route));
            }
        }
        fallback
    }

    fn vehicle(&self, id: u32) -> ActorKind {
        match self.people[id as usize].role {
            Role::Driver(k) => k,
            _ => ActorKind::Sedan,
        }
    }

    fn ride(&self, trip: &mut Trip, line: u32, end: usize, spot: f64, state: &mut Rail, dt: f64) -> bool {
        let l = &self.sheet.lines[line as usize];
        let (_, stop, left) = l.timetable.stop(self.t);
        let side = |e: usize, across: f64| {
            let s = &self.sheet.stations[l.ends[e] as usize];
            ([s.x + s.dir.0 * spot - s.dir.1 * across, s.z + s.dir.1 * spot + s.dir.0 * across, s.h], (-s.dir.1, s.dir.0))
        };
        trip.idle = true;
        trip.crossing = NONE;
        match *state {
            Rail::Waiting => {
                let (p, out) = side(end, WAIT_X);
                trip.pos = p;
                trip.dir = (-out.0, -out.1);
                trip.scale = 1.0;
                if stop == Some(end) && left > 1.6 {
                    *state = Rail::Boarding(0.0);
                }
                false
            }
            Rail::Boarding(u) => {
                let u = u + dt / 1.5;
                trip.pos = side(end, lerp(WAIT_X, 1.5, u.min(1.0))).0;
                trip.scale = (4.0 * (1.0 - u)).clamp(0.0, 1.0);
                trip.idle = false;
                *state = if u >= 1.0 { Rail::Riding { left: false } } else { Rail::Boarding(u) };
                false
            }
            Rail::Riding { left: gone } => {
                trip.scale = 0.0;
                let gone = gone || stop != Some(end);
                *state = Rail::Riding { left: gone };
                if gone && stop == Some(1 - end) && left > 1.0 {
                    if l.ends[1 - end] == NONE {
                        return true;
                    }
                    *state = Rail::Alighting(0.0);
                }
                false
            }
            Rail::Alighting(u) => {
                let u = u + dt / 1.5;
                let (p, out) = side(1 - end, lerp(1.5, WAIT_X, u.min(1.0)));
                trip.pos = p;
                trip.dir = out;
                trip.scale = (4.0 * u).clamp(0.0, 1.0);
                trip.idle = false;
                *state = Rail::Alighting(u);
                u >= 1.0
            }
        }
    }

    /// Somebody from the next town arrives, by train or half way along the road: one of ours on the way home, or a
    /// guest who will look around and return. False if they could not be taken in.
    pub fn arrive(&mut self, c: &Crossing) -> bool {
        let away = match c.rail {
            Some(calls) => (0..self.sheet.lines.len() as u32).find(|&l| self.sheet.lines[l as usize].calls == calls).map(Place::ByRail),
            None => self.road_out.iter().copied().find(|&l| self.sheet.links[l as usize].to == Some(c.from)).map(Place::ByRoad),
        };
        let Some(away) = away else { return false };
        if self.shops.is_empty() || self.coming.is_some() {
            return false;
        }
        let gate = match away {
            Place::ByRoad(l) => Some(l * 2 + 1),
            _ => None,
        };
        let id = match c.home {
            Some((town, id)) if town == self.sheet.id => {
                self.people[id as usize].abroad = None;
                id
            }
            Some(_) => {
                let k = self.pick(self.shops.len());
                let first = self.shops[k];
                let id = self.spare.pop().unwrap_or_else(|| {
                    self.new_car(2.3);
                    self.people.len() as u32
                });
                let who = Resident {
                    home: first, work: Place::Lot(first), role: Role::Guest { errands: (c.look >> 5) as u8 % 3, back: away }, look: c.look,
                    dress: crate::person::dress(c.look, false, false), origin: c.home, abroad: None, at: away, since: self.t, next: Place::Lot(first), wake: 0.0,
                    car: if gate.is_some() { CarAt::Road } else { CarAt::None }, trip: None,
                };
                if id as usize == self.people.len() { self.people.push(who) } else { self.people[id as usize] = who }
                id
            }
            None => {
                let ours = |p: &Resident| p.trip.is_none() && p.at == away && matches!(p.role, Role::Driver(k) if k == c.kind);
                let Some(id) = self.people.iter().position(ours) else { return false };
                id as u32
            }
        };
        self.people[id as usize].at = away;
        let dest = match self.people[id as usize].role {
            Role::Guest { .. } => self.people[id as usize].next,
            Role::Driver(_) => self.round_trip(id),
            _ => Place::Lot(self.people[id as usize].home),
        };
        if !self.set_out(id, dest) {
            if let Some((town, _)) = c.home.filter(|h| h.0 != self.sheet.id) {
                debug_assert!(town != self.sheet.id);
                self.people[id as usize].role = Role::Nobody;
                self.spare.push(id);
                return false;
            }
            self.plan_next(id, false);
            return true;
        }
        let gap = gate.is_some_and(|g| self.gap_at(g, 0.0, 1.0, 4.0));
        match (self.people[id as usize].trip.as_mut().and_then(|t| t.legs.front_mut()), gate) {
            (Some(Leg::Drive(d)), Some(g)) if gap => {
                d.v = c.v;
                self.enter_lane(id, g, 0.0);
            }
            (Some(Leg::Train { state, .. }), _) => *state = Rail::Riding { left: true },
            _ => {}
        }
        true
    }

    /// Residents staying in a town that is no longer simulated come home on their own.
    fn call_back(&mut self, alive: &[TownId]) {
        for id in 0..self.people.len() {
            if self.people[id].abroad.is_some_and(|a| !alive.contains(&a)) {
                self.people[id].abroad = None;
                self.plan_next(id as u32, false);
            }
        }
    }

    pub fn census(&self) -> Census {
        let mut c = Census { residents: self.people.len(), ..Default::default() };
        for p in &self.people {
            match (&p.trip, p.at) {
                (Some(t), _) => match t.legs.front() {
                    Some(Leg::Walk { .. } | Leg::Board { .. }) => c.walking += 1,
                    Some(Leg::Train { .. }) => c.on_train += 1,
                    _ => c.driving += 1,
                },
                (None, Place::Lot(l)) if l == p.home => c.at_home += 1,
                (None, Place::Lot(_)) => c.at_work += 1,
                _ => c.away += 1,
            }
        }
        c
    }

    // ------------------------------------------------------------------------------------------- Drawing

    /// Add everything near the camera to the instance buckets.
    /// `view`: direction of the camera; what is far behind it is left out.
    pub fn emit(&self, cam_abs: DVec3, view: DVec3, origin: DVec3, mobile: bool, out: &mut [Vec<f32>; NUM_ACTOR_KINDS]) {
        let (car_d, ped_d) = if mobile { (290.0, 145.0) } else { (540.0, 260.0) };
        let hub = &self.hub;
        let eye = crate::city_plan::dir_to_tangent(hub.dir, hub.east, hub.north, cam_abs.normalize());
        let up_h = cam_abs.len() - R_EARTH;
        let v = (view.dot(hub.east), view.dot(hub.north), view.dot(cam_abs.normalize()));
        let near = |p: &[f64; 3], r: f64| {
            let (dx, dz, dh) = (p[0] - eye.0, p[1] - eye.1, p[2] - up_h);
            let d2 = dx * dx + dz * dz + dh * dh;
            d2 < r * r && (d2 < 45.0 * 45.0 || dx * v.0 + dz * v.1 + dh * v.2 > 0.3 * d2.sqrt())
        };
        let mut put = |kind: ActorKind, p: [f64; 3], dir: P2, pitch: f64, scale: f64, phase: f32, tint: [f32; 3], pose: f32, code: f32| {
            let up = tangent_to_dir(hub.dir, hub.east, hub.north, p[0], p[1]);
            let f = hub.east.scale(dir.0).add(hub.north.scale(dir.1));
            let f = f.sub(up.scale(f.dot(up))).normalize().add(up.scale(pitch)).normalize();
            push_actor_instance_full(&mut out[kind as usize], up.scale(R_EARTH + p[2]).sub(origin), scale as f32, f, phase, up, code, tint, pose);
        };
        for &m in &self.movers {
            let me = &self.people[m as usize];
            let trip = me.trip.as_ref().unwrap();
            let (coat, code, tall) = (me.dress.top, me.dress.code, me.dress.height as f64);
            let paint = car_paint(me.look);
            let phase = (me.look % 628) as f32 * 0.01;
            match trip.legs.front() {
                Some(Leg::Board { into, u }) => {
                    let u = if *into { *u } else { 1.0 - *u };
                    let CarAt::Bay(b) = me.car else { continue };
                    let q = &self.sheet.bays[b as usize];
                    if !near(&[q.x, q.z, q.h], ped_d) {
                        continue;
                    }
                    let dir = self.parked_dir(b, m);
                    let r = (dir.1, -dir.0);
                    let door = if u < 0.25 { smooth(u * 4.0) } else if u < 0.7 { 1.0 } else { 1.0 - smooth((u - 0.7) / 0.3) };
                    let sit = smooth((u - 0.25) / 0.45);
                    let lat = lerp(1.32, 0.36, sit);
                    put(ActorKind::Sedan, [q.x, q.z, q.h], dir, 0.0, 1.0, 0.0, paint, door as f32, 0.0);
                    let face = unit(lerp(-r.0, dir.0, sit), lerp(-r.1, dir.1, sit));
                    put(ActorKind::Pedestrian, [q.x + r.0 * lat + trip.aside.0, q.z + r.1 * lat + trip.aside.1, lerp(q.h + 0.04, q.h + AT_WHEEL - SITTING.1 * tall.min(0.86), sit)], face, 0.0, lerp(tall, tall.min(0.86), sit), phase, coat, if sit > 0.02 { 7.0 + sit as f32 } else { -1.0 }, code);
                }
                Some(Leg::Walk { .. } | Leg::Train { .. }) => {
                    if trip.scale > 0.05 && near(&trip.pos, ped_d) {
                        let p = [trip.pos[0] + trip.aside.0, trip.pos[1] + trip.aside.1, trip.pos[2]];
                        let code = if self.under_roof(&trip.pos) { code + INDOORS } else { code };
                        put(ActorKind::Pedestrian, p, trip.dir, 0.0, trip.scale * tall, phase, coat, if trip.idle { -1.0 } else { 0.0 }, code);
                    }
                }
                Some(Leg::Drive(_) | Leg::Pull { .. }) => {
                    if trip.scale < 0.05 || !near(&trip.pos, car_d) {
                        continue;
                    }
                    let kind = self.vehicle(m);
                    put(kind, trip.pos, trip.dir, trip.pitch, trip.scale, trip.braking as u32 as f32, paint, rolling(trip.rolled, tyre(kind), trip.steer), 0.0);
                    if kind != ActorKind::Bus && near(&trip.pos, if mobile { 45.0 } else { 90.0 }) {
                        crew(&mut put, kind, (trip.pos, trip.dir, trip.pitch, trip.scale), &me.dress, me.look);
                    }
                    // Who drives a bus, and who rides in it
                    if kind == ActorKind::Bus && trip.scale > 0.95 && near(&trip.pos, if mobile { 45.0 } else { 90.0 }) {
                        let r = (trip.dir.1, -trip.dir.0);
                        let on = |x: f64, y: f64, z: f64| [trip.pos[0] + r.0 * x + trip.dir.0 * z, trip.pos[1] + r.1 * x + trip.dir.1 * z, trip.pos[2] + y + trip.pitch * z];
                        let short = tall.min(0.96);
                        put(ActorKind::Pedestrian, on(-0.62, 1.19 - SITTING.1 * short, 3.46), trip.dir, trip.pitch, short, phase, [0.10, 0.14, 0.24], 3.0, code + INDOORS);
                        for (i, s) in crate::cabin::cabin(kind).unwrap().seats.iter().enumerate() {
                            if crate::cabin::seat_taken(m as u64, crate::cabin::BUS_CAR, i) {
                                let look = dress(me.look.wrapping_mul(31).wrapping_add(i as u32).wrapping_mul(0x9e37_79b1), i % 3 != 0, false);
                                let tall = look.height.min(1.0) as f64;
                                put(ActorKind::Pedestrian, on(s.at[0], s.at[1] + SITTING.0 - SITTING.1 * tall, s.at[2]), trip.dir, trip.pitch, tall, i as f32 * 0.7, look.top, 2.0, look.code + INDOORS);
                            }
                        }
                    }
                }
                None => {}
            }
        }
        // In the buildings
        for r in &self.rooms {
            let l = &self.sheet.lots[r.lot as usize];
            for f in &r.folk {
                let mut p = l.from_inside([f.p[0] + f.aside.0, f.p[1], f.p[2] + f.aside.1]);
                if !near(&p, ped_d) {
                    continue;
                }
                let act = r.act(f);
                let tall = f.dress.height as f64;
                let phase = f.dress.code.rem_euclid(628.0) * 0.01;
                let (mut pitch, mut pose, mut dir) = (0.0, 0.0, l.turn(f.dir));
                if !f.walking() {
                    pose = match act {
                        Act::Type => 3.0,
                        Act::Eat => 4.0,
                        Act::Meet | Act::Rest => 2.0,
                        Act::Serve | Act::Cook | Act::Operate | Act::Pay => 5.0,
                        Act::Browse => 6.0,
                        Act::Run => 0.0,
                        Act::Sleep | Act::Lift => -1.0,
                    };
                    if act.seated() {
                        // Hips on the seat
                        p[2] += 0.52 - 0.78 * tall;
                    } else if act == Act::Sleep {
                        // On the back, head on the pillow
                        p[2] += 0.68;
                        pitch = 9.0;
                        dir = l.turn((0.0, 1.0));
                    }
                }
                put(ActorKind::Pedestrian, p, dir, pitch, tall, phase, f.dress.top, pose, f.dress.code + INDOORS);
            }
        }
        // In the parks
        for (id, me) in self.people.iter().enumerate() {
            let Place::Lot(lot) = me.at else { continue };
            let l = &self.sheet.lots[lot as usize];
            if l.kind == LotKind::Park && me.trip.is_none() && me.abroad.is_none() && me.role != Role::Nobody && near(&l.door, ped_d) {
                let (p, dir, walking) = self.at_work_outdoors(id as u32, lot);
                put(ActorKind::Pedestrian, p, dir, 0.0, me.dress.height as f64, (me.look % 628) as f32 * 0.01, me.dress.top, if walking { 0.0 } else { -1.0 }, me.dress.code);
            }
        }
        // At work in the open
        for &(lot, id) in &self.hands {
            let me = &self.people[id as usize];
            if me.at == Place::Lot(lot) && me.trip.is_none() {
                let (p, dir, walking) = self.at_work_outdoors(id, lot);
                if near(&p, ped_d) {
                    put(ActorKind::Pedestrian, p, dir, 0.0, me.dress.height as f64, (me.look % 628) as f32 * 0.01, me.dress.top, if walking { 0.0 } else { -1.0 }, me.dress.code);
                }
            }
        }
        // On the quays: some work there round the clock, others are on holiday
        for site in &self.sheet.sites {
            if !near(&[site.x, site.z, crate::seaside::DECK_M], car_d + 100.0) {
                continue;
            }
            if !mobile && !crate::room_shapes::is_plain() {
                for (p, col) in site.parked() {
                    if near(&p, car_d) {
                        put(ActorKind::Sedan, p, site.out, 0.0, 1.0, 0.0, col, 0.0, 0.0);
                    }
                }
            }
            let crowd = if mobile { site.kind.crowd() / 2 } else { site.kind.crowd() };
            for k in 0..crowd {
                let (p, dir, walking) = site.stroller(k, self.t);
                if near(&p, ped_d) {
                    let look = crate::person::dress((k as u32).wrapping_mul(2_654_435_761) ^ (site.seed * 1e9) as u32, site.kind.is_industry(), !site.kind.is_industry() && k % 7 == 3);
                    let look = if site.kind.is_industry() { crate::person::work_clothes(look, true) } else { look };
                    put(ActorKind::Pedestrian, p, dir, 0.0, look.height as f64, k as f32 * 0.7, look.top, if walking { 0.0 } else { -1.0 }, look.code);
                }
            }
        }
        for (y, yard) in self.sheet.yards.iter().enumerate() {
            let l = &self.sheet.lots[yard.lot as usize];
            if !matches!(yard.kind, Rural::Ranch | Rural::Harbour) || !near(&[l.x, l.z, yard.h[12] as f64], car_d + 150.0) {
                continue;
            }
            if yard.kind == Rural::Ranch {
                for k in 0..if mobile { 5 } else { 9 } {
                    // Grazing: long stops, short walks
                    let t = self.t / 47.0 + hash3a(k, 1, 90, y as i32) as f64 * 9.0;
                    let n = t.floor();
                    let at = |n: i32| {
                        let h = |s: i32| hash3a(k, n, s, y as i32 + 500) * 2.0 - 1.0;
                        // Each cow has its own patch of the pasture
                        let (c, d) = ((k % 3) as f64 * 12.0 - 12.0, (k / 3) as f64 * 8.0 - 3.0);
                        self.in_yard(y as u32, c + 3.6 * h(1), d + 2.2 * h(2))
                    };
                    let (a, b) = (at(n as i32 - 1), at(n as i32));
                    let u = smooth((t - n) / 0.3);
                    let p = [lerp(a[0], b[0], u), lerp(a[1], b[1], u), lerp(a[2], b[2], u)];
                    let c = at(n as i32 - 2);
                    let w = smooth((t - n) / 0.08);
                    let (d0, d1) = (unit(a[0] - c[0] + 1e-3, a[1] - c[1]), unit(b[0] - a[0] + 1e-3, b[1] - a[1]));
                    put(ActorKind::Cow, p, unit(lerp(d0.0, d1.0, w) + 1e-4, lerp(d0.1, d1.1, w)), 0.0, 0.92 + 0.16 * hash3a(k, 2, 90, y as i32), 0.0, [1.0; 3], 0.0, 0.0);
                }
            } else {
                // Boats at the pier, and by day some out at sea
                for k in 0..if mobile { 4 } else { 8 } {
                    let h = hash3a(k, 3, 90, y as i32);
                    let bob = 0.10 * (self.t * 0.9 + k as f64 * 1.7).sin();
                    let local = |r: f64, f: f64| (l.x + l.fwd.1 * r + l.fwd.0 * f, l.z - l.fwd.0 * r + l.fwd.1 * f);
                    let (x, z, dir) = if k < 5 {
                        let (r, f) = (if k % 2 == 0 { 3.6 } else { -3.6 }, -37.0 - 10.0 * (k / 2) as f64);
                        let (x, z) = local(r, f);
                        (x, z, (-l.fwd.0, -l.fwd.1))
                    } else {
                        let a = self.t * 0.018 * if k % 2 == 0 { 1.0 } else { -1.0 } + h as f64 * TAU;
                        let (c, d) = (local(90.0 * a.cos(), -165.0 + 55.0 * a.sin()), local(90.0 * (a + 0.02).cos(), -165.0 + 55.0 * (a + 0.02).sin()));
                        let s = if k % 2 == 0 { 1.0 } else { -1.0 };
                        (c.0, c.1, unit((d.0 - c.0) * s, (d.1 - c.1) * s))
                    };
                    put(ActorKind::FishingBoat, [x, z, bob], dir, 0.02 * (self.t * 0.7 + k as f64).sin(), 1.0, 0.0, [1.0; 3], 0.0, 0.0);
                }
            }
        }
        // Parked cars
        for (b, &id) in self.bay_of.iter().enumerate() {
            if id == NONE || self.people[id as usize].car != CarAt::Bay(b as u32) {
                continue;
            }
            let boarding = self.people[id as usize].trip.as_ref().is_some_and(|t| matches!(t.legs.front(), Some(Leg::Board { .. })));
            let q = &self.sheet.bays[b];
            if !boarding && near(&[q.x, q.z, q.h], car_d) {
                let paint = car_paint(self.people[id as usize].look);
                put(ActorKind::Sedan, [q.x, q.z, q.h], self.parked_dir(b as u32, id), 0.0, 1.0, 0.0, paint, 0.0, 0.0);
            }
        }
        // Through traffic on the expressways: busy by day, thin at night
        let h = self.day_hour();
        let busy = if (6.5..21.0).contains(&h) { 0.8 } else { 0.35 };
        for (li, &(first, count, closed)) in self.sheet.sky.iter().enumerate() {
            let pts = &self.sheet.sky_pts[first as usize..(first + count) as usize];
            let len = pts[pts.len() - 1][3];
            let n = (len / 62.0) as i32;
            for lane in 0..2 {
                let v = 17.0 + 4.0 * hash3a(li as i32, lane, 3, hub.seed());
                for i in 0..n {
                    let r = hash3a(li as i32 * 2 + lane, i, 5, hub.seed());
                    if r > busy {
                        continue;
                    }
                    let u = ((i as f64 + 0.5 * r) / n as f64 * len + self.t * v).rem_euclid(len);
                    let s = if lane == 0 { u } else { len - u };
                    let (x, z, y, tx, tz) = sample(pts, s);
                    let sg = if lane == 0 { 1.0 } else { -1.0 };
                    let p = [x - tz * 3.1 * sg, z + tx * 3.1 * sg, y + 0.06];
                    if near(&p, car_d) {
                        let ahead = sample(pts, s + 6.0 * sg).2;
                        let k = if r < 0.12 { ActorKind::Truck } else { ActorKind::Sedan };
                        // Ramps end in the streets below
                        let edge = if closed { 99.0 } else { s.min(len - s) };
                        let (dir, pitch, scale, look) = ((tx * sg, tz * sg), (ahead - y) / 6.0, (edge / 10.0).clamp(0.0, 1.0), (r * 4.0e6) as u32);
                        put(k, p, dir, pitch, scale, 0.0, car_paint(look), rolling(u, tyre(k), 0.0), 0.0);
                        if scale > 0.05 && near(&p, if mobile { 45.0 } else { 90.0 }) {
                            crew(&mut put, k, (p, dir, pitch, scale), &dress(look, false, false), look);
                        }
                    }
                }
            }
        }
    }

    /// The vehicle of somebody of this town, parked or on the way.
    pub fn vehicle_of(&self, id: u32) -> Option<Carrier> {
        let me = self.people.get(id as usize)?;
        let hub = &self.hub;
        let front = me.trip.as_ref().and_then(|t| t.legs.front().map(|l| (t, l)));
        let (kind, p, dir, pitch) = match (front, me.car) {
            (Some((t, Leg::Drive(_) | Leg::Pull { .. })), _) if t.scale > 0.6 => (self.vehicle(id), t.pos, t.dir, t.pitch),
            (Some((_, Leg::Drive(_) | Leg::Pull { .. })), _) => return None,
            (_, CarAt::Bay(b)) => {
                let q = &self.sheet.bays[b as usize];
                (ActorKind::Sedan, [q.x, q.z, q.h], self.parked_dir(b, id), 0.0)
            }
            _ => return None,
        };
        let up = tangent_to_dir(hub.dir, hub.east, hub.north, p[0], p[1]);
        let f = hub.east.scale(dir.0).add(hub.north.scale(dir.1));
        let fwd = f.sub(up.scale(f.dot(up))).normalize().add(up.scale(pitch)).normalize();
        Some(Carrier { id: RideId::Car { town: hub.id, person: id }, kind, pos: up.scale(R_EARTH + p[2]), fwd, up, open: 0.0 })
    }

    /// The vehicle closest to somebody on foot, within `reach` of its body.
    fn vehicle_near(&self, p: DVec3, reach: f64) -> Option<(f64, Carrier)> {
        let hub = &self.hub;
        let (x, z) = crate::city_plan::dir_to_tangent(hub.dir, hub.east, hub.north, p.normalize());
        let close = |q: (f64, f64)| (q.0 - x).abs() < 9.0 && (q.1 - z).abs() < 9.0;
        let driving = self.movers.iter().copied().filter(|&m| self.people[m as usize].trip.as_ref().is_some_and(|t| close((t.pos[0], t.pos[1]))));
        let parked = self.bay_of.iter().enumerate().filter(|(b, id)| **id != NONE && close((self.sheet.bays[*b].x, self.sheet.bays[*b].z))).map(|(_, id)| *id);
        driving
            .chain(parked)
            .filter_map(|id| self.vehicle_of(id))
            .map(|c| (c.gap(p), c))
            .filter(|c| c.0 < reach)
            .min_by(|a, b| a.0.total_cmp(&b.0))
    }

    /// Cars stand nose in, whoever parks them.
    fn parked_dir(&self, bay: u32, _id: u32) -> P2 {
        let f = self.sheet.lots[self.sheet.bays[bay as usize].lot as usize].fwd;
        (-f.0, -f.1)
    }
}

fn turn_curve(p: [P2; 2], t: [P2; 2]) -> [P2; 4] {
    let k = (p[1].0 - p[0].0).span(p[1].1 - p[0].1) * 0.38;
    [p[0], (p[0].0 + t[0].0 * k, p[0].1 + t[0].1 * k), (p[1].0 - t[1].0 * k, p[1].1 - t[1].1 * k), p[1]]
}

impl Turn {
    fn at(&self, u: f64) -> (P2, P2) {
        let Some((c, r, a0, sweep)) = self.circle else { return bezier(&turn_curve(self.p, self.t), u) };
        // In along the arm, round the island, out along the other arm, blended
        let on = |v: f64| {
            let a = a0 + sweep * v;
            (c.0 + a.cos() * r, c.1 + a.sin() * r)
        };
        let raw = |u: f64| {
            let w = smooth(u / 0.2) * smooth((1.0 - u) / 0.2);
            let q = on(((u - 0.12) / 0.76).clamp(0.0, 1.0));
            let e = if u < 0.5 { self.p[0] } else { self.p[1] };
            (lerp(e.0, q.0, w), lerp(e.1, q.1, w))
        };
        let (p, a, b) = (raw(u), raw((u - 0.02).max(0.0)), raw((u + 0.02).min(1.0)));
        (p, unit(b.0 - a.0, b.1 - a.1))
    }
}

/// The towns around the player.
#[derive(Default)]
pub struct TownLives {
    pub towns: Vec<TownLife>,
    now: f64,
}

/// Farther out nobody can be made out any more.
fn reach(h: &CityHubInfo) -> f64 {
    h.radius + 1500.0
}

/// Each town runs its half of the roads to the next ones, so half way along both must be alive.
fn near_enough(h: &CityHubInfo, sheet: &TownSheet, d: DVec3, slack: f64) -> bool {
    let far = h.dir.dist(d) * R_EARTH;
    if far < reach(h) + slack {
        return true;
    }
    far < 12_000.0 && {
        let (x, z) = crate::city_plan::dir_to_tangent(h.dir, h.east, h.north, d);
        let r = 650.0 + slack * 0.25;
        sheet.links.iter().filter(|l| l.b == NONE).any(|l| {
            sheet.pts[l.first as usize..(l.first + l.count) as usize].iter().any(|p| (p[0] - x).span(p[1] - z) < r)
        })
    }
}

/// The lift of a building with upper storeys.
pub struct Lift {
    town: usize,
    lot: usize,
    /// Number and trade of each floor; `*` marks the one it is on.
    pub floors: Vec<String>,
    heights: Vec<f64>,
    /// Where its doors are, up to the gallery and above.
    back: [f64; 2],
}

impl TownLives {
    /// Is the player close enough to see the people of this town, or its cars on the country roads?
    pub fn in_reach(h: &CityHubInfo, sheet: &TownSheet, cam_abs: DVec3) -> bool {
        near_enough(h, sheet, cam_abs.normalize(), 0.0)
    }

    /// Bring a town to life. The sun (sine of its elevation) decides what time it is when the player arrives;
    /// neighbouring towns share one clock.
    pub fn add(&mut self, hub: CityHubInfo, sheet: TownSheet, sim_time: f64, sun: f64, mobile: bool) {
        let by_sun = if sun < -0.05 { 18.6 } else if sun < 0.42 { 7.7 } else { 11.9 };
        let hour = self.towns.first().map_or(by_sun, |t| t.day_hour());
        self.towns.push(TownLife::empty(hub, sheet, sim_time, hour, mobile));
    }

    /// The town the player is in, or the nearest one.
    pub fn here(&self, cam_abs: DVec3) -> Option<&TownLife> {
        let d = cam_abs.normalize();
        self.towns.iter().min_by(|a, b| a.hub.dir.dist(d).total_cmp(&b.hub.dir.dist(d)))
    }

    /// People within a stone's throw, cars within 150 m, and the four nearest of those that move:
    /// `(person, place, speed, kind)`.
    pub fn heard(&self, p: DVec3) -> (usize, usize, Vec<(u32, DVec3, f64, ActorKind)>) {
        let (mut folk, mut traffic, mut near) = (0, 0, Vec::new());
        for t in &self.towns {
            let h = &t.hub;
            let (x, z) = crate::city_plan::dir_to_tangent(h.dir, h.east, h.north, p.normalize());
            let y = p.len() - R_EARTH;
            for &m in &t.movers {
                let Some(trip) = t.people[m as usize].trip.as_ref() else { continue };
                let q = trip.pos;
                let d = (q[0] - x).span(q[1] - z).span(q[2] - y);
                match trip.legs.front() {
                    Some(Leg::Walk { .. }) if d < 28.0 => folk += 1,
                    Some(Leg::Drive(c)) if d < 150.0 && trip.scale > 0.5 => {
                        traffic += 1;
                        near.push((d, m, tangent_to_dir(h.dir, h.east, h.north, q[0], q[1]).scale(R_EARTH + q[2]), c.v, t.vehicle(m)));
                    }
                    _ => {}
                }
            }
        }
        near.sort_by(|a, b| a.0.total_cmp(&b.0));
        (folk, traffic, near.into_iter().take(4).map(|(_, m, p, v, k)| (m, p, v, k)).collect())
    }

    /// The trade of the room somebody is in, and how many people are there.
    pub fn room_at(&self, p: DVec3) -> Option<(crate::interior::Facility, usize)> {
        self.towns.iter().find_map(|t| {
            let (x, z) = crate::city_plan::dir_to_tangent(t.hub.dir, t.hub.east, t.hub.north, p.normalize());
            let at = [x, z, p.len() - R_EARTH];
            // The storey whose floor is closest below
            t.rooms.iter().filter(|r| t.in_room(r, &at)).max_by_key(|r| r.storey).map(|r| (r.plan.facility, r.folk.len()))
        })
    }

    /// Is the player in a lit room?
    pub fn indoors(&self, p: DVec3) -> bool {
        self.towns.iter().any(|t| {
            let (x, z) = crate::city_plan::dir_to_tangent(t.hub.dir, t.hub.east, t.hub.north, p.normalize());
            t.under_roof(&[x, z, p.len() - R_EARTH])
        })
    }

    pub fn vehicle_of(&self, town: TownId, person: u32) -> Option<Carrier> {
        self.towns.iter().find(|t| t.hub.id == town)?.vehicle_of(person)
    }

    /// The lift somebody at `p` stands in front of.
    pub fn lift_near(&self, p: DVec3) -> Option<Lift> {
        self.towns.iter().enumerate().find_map(|(town, t)| {
            let (x, z) = crate::city_plan::dir_to_tangent(t.hub.dir, t.hub.east, t.hub.north, p.normalize());
            let h = p.len() - R_EARTH;
            t.sheet.lots.iter().enumerate().find_map(|(lot, l)| {
                if (l.x - x).abs().max((l.z - z).abs()) > 30.0 || !l.walk_in() || h < l.base_h - 1.0 || h > l.base_h + l.height {
                    return None;
                }
                let q = l.to_inside([x, z, h]);
                let tower = l.tower()?;
                let spec = crate::hero_building::EnterableSpec::from_dims(l.width, l.height, l.zone as u8, l.arch);
                let here = if q[1] < tower.base - 0.8 { 0 } else { 1 + tower.storey_at(q[1]) };
                // Towers that step back have it nearer to the front higher up
                let below = crate::interior::back_wall(&spec, l.facility() == crate::interior::Facility::Home);
                let back = |k: usize| if k < 2 { below } else { tower.back };
                if q[0].abs() > 1.1 || !(back(here) - 0.2..back(here) + 1.7).contains(&q[2]) {
                    return None;
                }
                let floors = (0..tower.storeys.len() + 2)
                    .map(|k| {
                        let what = if k < 2 { l.facility() } else { crate::interior::tenant(l.zone as u8, l.arch, l.seed, k - 1) };
                        format!("{}{}階 {}", if k == here { "*" } else { "" }, k + 1, what.label())
                    })
                    .collect();
                let heights = [spec.floor_y, tower.base].into_iter().chain(tower.storeys.iter().map(|s| s.y)).collect();
                Some(Lift { town, lot, floors, heights, back: [below, tower.back] })
            })
        })
    }

    /// Where one steps out of it, and which way one looks then.
    pub fn lift_exit(&self, lift: &Lift, floor: usize) -> Option<(DVec3, DVec3)> {
        let t = self.towns.get(lift.town)?;
        let l = &t.sheet.lots[lift.lot];
        let at = |z: f64| {
            let q = l.from_inside([0.0, *lift.heights.get(floor)? + 0.1, z]);
            Some(tangent_to_dir(t.hub.dir, t.hub.east, t.hub.north, q[0], q[1]).scale(R_EARTH + q[2]))
        };
        let back = lift.back[(floor > 1) as usize];
        let (a, b) = (at(back + 0.75)?, at(back + 1.75)?);
        Some((a, b.sub(a).normalize()))
    }

    pub fn vehicle_near(&self, p: DVec3, reach: f64) -> Option<Carrier> {
        self.towns.iter().filter_map(|t| t.vehicle_near(p, reach)).min_by(|a, b| a.0.total_cmp(&b.0)).map(|c| c.1)
    }

    pub fn has(&self, id: TownId) -> bool {
        self.towns.iter().any(|t| t.hub.id == id)
    }

    /// `player`: position and radius of the player on the ground.
    pub fn step(&mut self, cam_abs: DVec3, sim_time: f64, player: Option<(DVec3, f64)>) {
        // Already done for whoever rides along
        if sim_time == self.now {
            return;
        }
        self.now = sim_time;
        let d = cam_abs.normalize();
        self.towns.retain(|t| near_enough(&t.hub, &t.sheet, d, 1200.0));
        for t in &mut self.towns {
            let h = t.hub;
            let local = |p: DVec3| crate::city_plan::dir_to_tangent(h.dir, h.east, h.north, p.normalize());
            let p = player.map(|(p, r)| {
                let (x, z) = local(p);
                [x, z, p.len() - R_EARTH, r]
            });
            let dt = (sim_time - t.t).clamp(0.0, 0.5);
            t.step(sim_time, local(d), p);
            // From where the player stands: the camera behind them may be outside
            let (eye, h) = p.filter(|p| p[3] < 1.0).map_or((local(d), cam_abs.len() - R_EARTH), |p| ((p[0], p[1]), p[2] + 1.4));
            t.look_inside(eye, h, dt, p);
        }
        let gone: Vec<Crossing> = self.towns.iter_mut().flat_map(|t| t.outbox.drain(..)).collect();
        for c in &gone {
            let taken = self.towns.iter_mut().find(|t| t.hub.id == c.to).is_some_and(|t| t.arrive(c));
            // Whoever is looked after there comes back from there
            if let (true, Some((town, id))) = (taken, c.home) {
                if town == c.from {
                    if let Some(t) = self.towns.iter_mut().find(|t| t.hub.id == town) {
                        t.people[id as usize].abroad = Some(c.to);
                    }
                }
            }
        }
        let alive: Vec<TownId> = self.towns.iter().map(|t| t.hub.id).collect();
        for t in &mut self.towns {
            t.call_back(&alive);
        }
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::settlement::city_near;

    fn town(lat: f64, lon: f64) -> TownLife {
        let hub = city_near(lat, lon);
        let mut t = TownLife::new(hub, TownSheet::draw(&hub), 1000.0, 7.7, false);
        t.settle(usize::MAX / 2);
        t
    }

    /// People commute: they leave home, get to their job by car, train and on foot, and come back.
    #[test]
    fn people_go_to_work_and_return() {
        let mut t = town(30.7, -109.9);
        let c0 = t.census();
        println!("TOWN {} {:?}", t.hub.name(), c0);
        assert!(c0.residents > 3000 && c0.walking > 200 && c0.driving > 100, "{c0:?}");
        let n = t.people.len();
        let (mut worked, mut back, mut rode) = (vec![false; n], vec![false; n], 0);
        let (mut now, dt) = (1000.0, 0.15);
        let start = t.hour;
        let mut peak = Census::default();
        let mut stuck = 0.0f64;
        // A day, and time for the night shift to get home; trains wait for their turn at the stations
        while t.hour < start + 29.0 {
            now += dt;
            t.step(now, (9000.0, 0.0), None);
            for (i, p) in t.people.iter().enumerate() {
                if p.trip.is_none() && matches!(p.role, Role::Worker { .. }) {
                    worked[i] |= p.at == p.work;
                    back[i] |= worked[i] && p.at == Place::Lot(p.home);
                }
                if let Some(q) = &p.trip {
                    if matches!(q.legs.front(), Some(Leg::Drive(_))) {
                        stuck = stuck.max(q.waited);
                    }
                }
            }
            let c = t.census();
            rode = rode.max(c.on_train);
            peak.driving = peak.driving.max(c.driving);
            peak.walking = peak.walking.max(c.walking);
        }
        let workers = t.people.iter().filter(|p| matches!(p.role, Role::Worker { .. })).count();
        let (w, b) = (worked.iter().filter(|x| **x).count(), back.iter().filter(|x| **x).count());
        println!("DAY workers={workers} worked={w} back={b} peak={peak:?} on_train={rode} longest_wait={stuck:.0}s end={:?}", t.census());
        assert!(w * 100 > workers * 95, "{w} of {workers} got to work");
        assert!(b * 100 > workers * 95, "{b} of {workers} came home");
        assert!(rode > 0, "nobody takes the train");
        assert!(stuck < 240.0, "a car stood for {stuck} s");
    }

    /// Distance to the middle of the nearest street.
    fn p_near(t: &TownSheet, x: f64, z: f64) -> f64 {
        (0..t.links.len()).flat_map(|l| t.link_pts(l as u32).windows(2)).map(|w| {
            let (dx, dz) = (w[1][0] - w[0][0], w[1][1] - w[0][1]);
            let u = (((x - w[0][0]) * dx + (z - w[0][1]) * dz) / (dx * dx + dz * dz).max(1e-9)).clamp(0.0, 1.0);
            (x - w[0][0] - dx * u).span(z - w[0][1] - dz * u)
        }).fold(f64::MAX, f64::min)
    }

    /// Feet stay on the ground, wherever people go: neither in it nor above it.
    #[test]
    fn nobody_wades_through_the_ground() {
        let spots = [(30.7, -109.9), (44.365, -120.595), (35.0, 139.0), (30.0434, -107.00781)];
        let all: Vec<_> = std::thread::scope(|s| {
            let jobs: Vec<_> = spots.iter().map(|&(lat, lon)| s.spawn(move || {
                let mut out = Vec::new();
                let c = city_near(lat, lon);
                let k = crate::tiles::TileKey { face: c.id.0, level: 11, ix: c.id.1 as u32, iy: c.id.2 as u32 };
                let mut hubs = crate::settlement::settlements_around(k, 3);
                hubs.sort_by(|a, b| b.population.cmp(&a.population));
                for hub in hubs.into_iter().take(5) {
                    let mut t = TownLife::new(hub, TownSheet::draw(&hub), 1000.0, 7.7, false);
                    t.settle(usize::MAX / 2);
                    let bed = crate::road_bed::RoadBed::in_plane(hub.dir, hub.east, hub.north, t.sheet.extent, crate::road_bed::FINE_M);
                    let (mut n, mut bad) = (0, Vec::new());
                    for k in 0..1200 {
                        t.step(1000.0 + k as f64 * 0.25, (9000.0, 0.0), None);
                        if k % 30 != 0 {
                            continue;
                        }
                        for &m in &t.movers {
                            let trip = t.people[m as usize].trip.as_ref().unwrap();
                            if !matches!(trip.legs.front(), Some(Leg::Walk { .. })) || trip.scale < 0.9 {
                                continue;
                            }
                            // Behind the front of a building they are out of sight
                            let Some(Leg::Walk { path, i, .. }) = trip.legs.front() else { continue };
                            let houses = |p: Place| matches!(p, Place::Lot(l) if !t.outdoors(l));
                            if *i < 2 && houses(t.people[m as usize].at) || trip.legs.len() == 1 && *i + 3 >= path.len() && houses(trip.dest) {
                                continue;
                            }
                            let q = trip.pos;
                            let d = tangent_to_dir(hub.dir, hub.east, hub.north, q[0], q[1]);
                            let g = bed.grade(q[0], q[1], crate::terrain::terrain_height(d.x, d.y, d.z, crate::road_bed::FINE_M), crate::road_bed::FINE_M).0;
                            n += 1;
                            if q[2] < g - 0.22 {
                                let Some(Leg::Walk { path, i, .. }) = trip.legs.front() else { continue };
                                let (u, v) = (path[*i], path[(*i + 1).min(path.len() - 1)]);
                                let kind = t.sheet.links.get(t.sheet.lots.get(match trip.dest { Place::Lot(l) => l as usize, _ => 0 }).map_or(0, |l| l.link as usize)).map(|l| l.kind);
                                let st = p_near(&t.sheet, q[0], q[1]);
                                bad.push((g - q[2], format!("seg {i}/{} long {:.1} h {:.2}->{:.2} g {g:.2} street {st:.1} {kind:?} {:?}->{:?} at {:.0},{:.0} = {:.6},{:.6}", path.len(), (u.x - v.x).span(u.z - v.z), u.h, v.h, t.people[m as usize].at, trip.dest, q[0], q[1], d.y.asin().to_degrees(), d.z.atan2(d.x).to_degrees())));
                            }
                        }
                    }
                    bad.sort_by(|a, b| b.0.total_cmp(&a.0));
                    out.push((hub.name(), n, bad));
                }
                out
            })).collect();
            jobs.into_iter().flat_map(|j| j.join().unwrap()).collect()
        });
        for (name, n, bad) in &all {
            println!("WADE {name}: {} of {n} below the ground", bad.len());
            bad.iter().step_by((bad.len() / 6).max(1)).take(6).for_each(|b| println!("   {:.2} m {}", b.0, b.1));
        }
        assert!(all.iter().all(|a| a.2.len() * 5000 <= a.1), "people walk through the ground");
    }

    /// Around the corners of the junctions, also on a slope, feet are on the pavement that is drawn there.
    #[test]
    fn feet_are_on_the_pavement_at_corners() {
        let spots = [(30.7, -109.9), (44.365, -120.595), (35.0, 139.0), (30.0434, -107.00781), (54.18, 1.04)];
        let all: Vec<(String, usize, Vec<(f64, String)>)> = std::thread::scope(|s| {
            let jobs: Vec<_> = spots.iter().map(|&(lat, lon)| s.spawn(move || {
                let c = city_near(lat, lon);
                let k = crate::tiles::TileKey { face: c.id.0, level: 11, ix: c.id.1 as u32, iy: c.id.2 as u32 };
                let mut out = Vec::new();
                for hub in crate::settlement::settlements_around(k, 3).into_iter().take(12) {
                    let t = TownLife::new(hub, TownSheet::draw(&hub), 1000.0, 7.7, false);
                    // Triangles of the pavement, in the plane of the town, by squares of 8 m
                    let mut grid: HashMap<(i32, i32), Vec<[[f64; 3]; 3]>> = HashMap::default();
                    let mut keys = std::collections::HashSet::new();
                    let near: Vec<_> = t.sheet.nodes.iter().filter(|n| n.x.span(n.z) < 260.0 && n.count >= 2).collect();
                    for n in &near {
                        for (dx, dz) in [(0.0, 0.0), (45.0, 0.0), (-45.0, 0.0), (0.0, 45.0), (0.0, -45.0)] {
                            keys.insert(crate::tiles::sphere_dir_to_tile_key(tangent_to_dir(hub.dir, hub.east, hub.north, n.x + dx, n.z + dz), 13));
                        }
                    }
                    for key in keys {
                        let dir = key.middle();
                        let center = dir.scale(R_EARTH);
                        let (net, _) = crate::road_net::build_cell_road_network(key, dir, center);
                        let v = |i: u32| {
                            let q = &net.verts[i as usize * crate::road_net::ROAD_VERTEX_STRIDE..];
                            let p = center.add(DVec3::new(q[0] as f64, q[1] as f64, q[2] as f64));
                            let (x, z) = crate::city_plan::dir_to_tangent(hub.dir, hub.east, hub.north, p.normalize());
                            ([x, z, p.len() - R_EARTH], q[8])
                        };
                        for i in net.indices.chunks(3) {
                            let q = [v(i[0]), v(i[1]), v(i[2])];
                            let p = q.map(|q| q.0);
                            let area = (p[1][0] - p[0][0]) * (p[2][1] - p[0][1]) - (p[1][1] - p[0][1]) * (p[2][0] - p[0][0]);
                            if q[0].1 != 3.0 || area.abs() < 0.02 { continue }
                            // Not the skirts at its edges
                            let n = [1, 2].map(|k| DVec3::new(p[k][0] - p[0][0], p[k][2] - p[0][2], p[k][1] - p[0][1]));
                            if n[0].cross(n[1]).normalize().y.abs() < 0.75 { continue }
                            let (lo, hi) = (|a: usize| p.iter().map(|q| q[a]).fold(f64::MAX, f64::min), |a: usize| p.iter().map(|q| q[a]).fold(f64::MIN, f64::max));
                            for gx in (lo(0) / 8.0).floor() as i32..=(hi(0) / 8.0).floor() as i32 {
                                for gz in (lo(1) / 8.0).floor() as i32..=(hi(1) / 8.0).floor() as i32 { grid.entry((gx, gz)).or_default().push(p) }
                            }
                        }
                    }
                    let on = |x: f64, z: f64| grid.get(&((x / 8.0).floor() as i32, (z / 8.0).floor() as i32)).into_iter().flatten().filter_map(|p| {
                        let e = |a: usize, b: usize| (p[b][0] - p[a][0]) * (z - p[a][1]) - (p[b][1] - p[a][1]) * (x - p[a][0]);
                        let (u, v, w) = (e(1, 2), e(2, 0), e(0, 1));
                        let s = u + v + w;
                        (u / s >= 0.0 && v / s >= 0.0 && w / s >= 0.0).then(|| (p[0][2] * u + p[1][2] * v + p[2][2] * w) / s)
                    }).reduce(f64::max);
                    let (mut n, mut off) = (0, Vec::new());
                    for node in &near {
                        for i in 0..node.count {
                            for sway in [-0.7, 0.7] {
                                let (a, b) = (node.first + i, node.first + (i + 1) % node.count);
                                let side = if t.sheet.arms[a as usize].starts { 1.0 } else { -1.0 };
                                let mut path = Vec::new();
                                t.round_corner(a, b, side, None, sway, &mut path);
                                for w in path.windows(2).filter(|w| w[0].gate == 0) {
                                    for f in [0.0, 0.5] {
                                        let (x, z, h) = (lerp(w[0].x, w[1].x, f), lerp(w[0].z, w[1].z, f), lerp(w[0].h, w[1].h, f));
                                        let Some(g) = on(x, z) else { continue };
                                        n += 1;
                                        let d = tangent_to_dir(hub.dir, hub.east, hub.north, x, z);
                                        if (h - g - 0.04).abs() > 0.10 {
                                            off.push((h - g - 0.04, format!("round {:.0} of {} gap {:.2} set {:.0} f {f} at {:.6},{:.6}", node.walk_r, node.count, (t.sheet.arms[b as usize].angle - t.sheet.arms[a as usize].angle).rem_euclid(TAU), t.sheet.arms[a as usize].setback, d.y.asin().to_degrees(), d.z.atan2(d.x).to_degrees())));
                                        }
                                    }
                                }
                            }
                        }
                    }
                    off.sort_by(|a, b| b.0.abs().total_cmp(&a.0.abs()));
                    out.push((hub.name(), n, off));
                }
                out
            })).collect();
            jobs.into_iter().flat_map(|j| j.join().unwrap()).collect()
        });
        for (name, n, off) in &all {
            println!("CORNER {name}: {} of {n} off the pavement", off.len());
            off.iter().take(3).for_each(|b| println!("   {:+.2} m {}", b.0, b.1));
        }
        let (n, off) = (all.iter().map(|a| a.1).sum::<usize>(), all.iter().map(|a| a.2.len()).sum::<usize>());
        println!("CORNERS {off} of {n}, at most {:.2} m", all.iter().filter_map(|a| a.2.first()).map(|b| b.0.abs()).fold(0.0, f64::max));
        assert!(n > 1000 && off * 100 <= n, "feet are not on the pavement");
    }

    /// Residents go in by the door, do something inside, and come out again the way they went.
    #[test]
    fn people_are_seen_indoors() {
        let mut t = town(44.365, -120.595);
        t.settle(usize::MAX / 2);
        // In front of the busiest shop one can enter
        let at = |t: &TownLife, l: u32| t.people.iter().filter(|p| p.at == Place::Lot(l) || p.next == Place::Lot(l)).count();
        let lots: Vec<u32> = (0..t.sheet.lots.len() as u32).filter(|&l| t.sheet.lots[l as usize].walk_in()).collect();
        let shop = *lots.iter().filter(|&&l| t.sheet.lots[l as usize].arch == 3).max_by_key(|&&l| at(&t, l)).unwrap();
        println!("INDOORS {} of {} plots can be entered", lots.len(), t.sheet.lots.len());
        let l = t.sheet.lots[shop as usize];
        let (mut seen, mut most, mut jump) = (std::collections::HashSet::new(), 0, 0.0f64);
        let (mut popped, mut in_out) = (Vec::new(), 0);
        let (mut open, mut rooms) = (false, Vec::new());
        let mut was: HashMap<u32, [f64; 3]> = HashMap::default();
        for k in 0..6000 {
            t.step(1000.0 + k as f64 * 0.05, (l.front[0], l.front[1]), None);
            t.look_inside((l.front[0], l.front[1]), l.base_h + 2.0, 0.05, None);
            most = most.max(t.rooms.len());
            let Some(r) = t.rooms.iter().find(|r| r.lot == shop && r.storey == 0) else { continue };
            r.check();
            let mut now = HashMap::default();
            seen.extend(r.folk.iter().map(|f| f.id));
            for r in t.rooms.iter().filter(|r| r.storey == 0) {
                now.extend(r.folk.iter().map(|f| (f.id, t.sheet.lots[r.lot as usize].from_inside(f.p))));
            }
            // Rooms come into being and go with everybody in them
            let shown: Vec<u32> = t.rooms.iter().map(|r| r.lot).collect();
            if shown != rooms {
                (rooms, open) = (shown, false);
            }
            for &m in &t.movers {
                let q = t.people[m as usize].trip.as_ref().unwrap();
                if matches!(q.legs.front(), Some(Leg::Walk { .. })) && (q.pos[0] - l.x).span(q.pos[1] - l.z) < 40.0 {
                    now.insert(m, q.pos);
                }
            }
            // Nobody comes from nowhere or goes there, but in the back rooms or at the edge of view
            if open {
                for (a, b, how) in [(&now, &was, "appears"), (&was, &now, "vanishes")] {
                    for (id, p) in a.iter().filter(|q| !b.contains_key(q.0)) {
                        in_out += 1;
                        let q = l.to_inside(*p);
                        let edge = (p[0] - l.x).span(p[1] - l.z) > 38.0;
                        let hidden = |r: &crate::town_sheet::SheetLot| r.hide.iter().any(|h| (h[0] - p[0]).span(h[1] - p[1]) < 0.7);
                        let own_door = t.sheet.lots.iter().any(|r| (r.x - p[0]).span(r.z - p[1]) < 40.0 && hidden(r));
                        let car = t.people[*id as usize].trip.as_ref().is_some_and(|t| !matches!(t.legs.front(), Some(Leg::Walk { .. }))) || t.people[*id as usize].car != CarAt::None;
                        if !edge && !own_door && !car && q[2] > crate::interior::back_wall(&crate::hero_building::EnterableSpec::from_dims(l.width, l.height, l.zone as u8, l.arch), false) {
                            popped.push((how, *id, *p, t.people[*id as usize].at, t.people[*id as usize].role));
                        }
                    }
                }
            }
            open = true;
            // Nobody leaps when they pass from the street to the room or back
            for (id, p) in &now {
                if let Some(q) = was.get(id) {
                    jump = jump.max((p[0] - q[0]).span(p[1] - q[1])).max((p[2] - q[2]).abs());
                }
            }
            was = now;
        }
        println!("INDOORS {} residents seen in the shop, {most} rooms, longest step {jump:.2} m", seen.len());
        assert!(seen.len() >= 3 && most >= 3);
        assert!(jump < 0.6, "somebody leaps {jump:.2} m");
        println!("INDOORS {in_out} came into view or left it, {} of them in the open", popped.len());
        assert!(in_out > 0 && popped.is_empty(), "{:?}", &popped[..popped.len().min(8)]);
    }

    /// From the lift one gets to every floor, and on foot from the gallery up the stairs to the storey above and
    /// down again, by the same surfaces and walls as in the game.
    #[test]
    fn upper_storeys_can_be_reached() {
        let c = city_near(35.0, 139.0);
        let t = TownLife::new(c, TownSheet::draw(&c), 1000.0, 9.0, false);
        let at = t.sheet.lots.iter().filter(|l| l.tower().is_some_and(|t| t.storeys.len() > 2)).step_by(50).take(6).copied().collect::<Vec<_>>();
        let mut lives = TownLives::default();
        lives.towns.push(t);
        let (mut tried, mut climbed) = (0, 0);
        for l in at {
            let h = lives.towns[0].hub;
            let abs = |q: [f64; 3]| {
                let q = l.from_inside(q);
                tangent_to_dir(h.dir, h.east, h.north, q[0], q[1]).scale(R_EARTH + q[2])
            };
            let tower = l.tower().unwrap();
            let lift = lives.lift_near(abs([0.0, tower.base, crate::interior::back_wall(&crate::hero_building::EnterableSpec::from_dims(l.width, l.height, l.zone as u8, l.arch), false) + 0.8])).expect("no lift on the gallery");
            assert_eq!(lift.floors.len(), tower.storeys.len() + 2);
            assert!(lift.floors[1].starts_with('*') && lift.floors.iter().filter(|f| f.starts_with('*')).count() == 1);
            let d = abs([0.0; 3]).normalize();
            let cell = crate::scatter::build_tile_scatter(crate::tiles::sphere_dir_to_tile_key(d, crate::scatter::SCATTER_LEVEL), false).1;
            let k = &cell.collider;
            let local = |p: DVec3| crate::city_plan::dir_to_tangent(k.up, k.east, k.north, p.normalize());
            let (bx, bz) = local(abs([0.0; 3]));
            if !k.buildings.iter().any(|b| (b.x as f64 - bx).span(b.z as f64 - bz) < 0.5) {
                continue;
            }
            tried += 1;
            for f in 0..lift.floors.len() {
                let p = lives.lift_exit(&lift, f).unwrap().0;
                let hit = k.query_road_deck(p, p.len() - R_EARTH).0.expect("nothing to stand on").0;
                let want = l.base_h + lift.heights[f];
                assert!((hit - want).abs() < 0.12, "floor {f}: {hit:.2} instead of {want:.2}");
                assert!(lives.lift_near(p).unwrap().floors[f].starts_with('*'), "floor {f} takes itself for another");
            }
            // Up the right flight, round the landing, up the left one
            let m = (tower.x0 + tower.x1) * 0.5;
            let (r, s) = ((m + tower.x1) * 0.5, (m + tower.x0) * 0.5);
            let way = [(r, tower.front + 0.5), (r, tower.back + 0.55), (s, tower.back + 0.55), (s, tower.front + 0.5)];
            let mut y = tower.base;
            let walk = |a: (f64, f64), b: (f64, f64), y: &mut f64| {
                for i in 1..=40 {
                    let f = i as f64 / 40.0;
                    let p = abs([a.0 + (b.0 - a.0) * f, *y, a.1 + (b.1 - a.1) * f]);
                    let alt = l.base_h + *y;
                    let off = k.resolve_obstacles(p, alt, crate::walker::BODY_R, false).map_or(0.0, |q| q.0.len());
                    assert!(off < 0.15, "pushed {off:.2} m on the stairs at {:.2}", *y);
                    *y = k.query_road_deck(p, alt).0.expect("nothing to stand on").0 - l.base_h;
                }
            };
            for w in way.windows(2) {
                walk(w[0], w[1], &mut y);
            }
            assert!((y - tower.storeys[0].y).abs() < 0.05, "ended at {y:.2} instead of {:.2}", tower.storeys[0].y);
            for w in way.windows(2).rev() {
                walk(w[1], w[0], &mut y);
            }
            assert!((y - tower.base).abs() < 0.05, "came down to {y:.2}");
            climbed += 1;
        }
        println!("UP {climbed} of {tried} staircases climbed");
        assert!(tried >= 3);
    }

    /// The people's idea of a building agrees with the one that is drawn.
    #[test]
    fn floors_agree_with_the_buildings() {
        let c = city_near(35.0, 139.0);
        let t = TownLife::new(c, TownSheet::draw(&c), 1000.0, 9.0, false);
        let (mut n, mut worst) = (0, 0.0f64);
        for l in t.sheet.lots.iter().filter(|l| l.walk_in()).step_by(40).take(6) {
            let d = tangent_to_dir(c.dir, c.east, c.north, l.x, l.z);
            let cell = crate::scatter::build_tile_scatter(crate::tiles::sphere_dir_to_tile_key(d, crate::scatter::SCATTER_LEVEL), false).1;
            let k = &cell.collider;
            let (x, z) = crate::city_plan::dir_to_tangent(k.up, k.east, k.north, d);
            if let Some(b) = k.buildings.iter().find(|b| (b.x as f64 - x).span(b.z as f64 - z) < 0.5) {
                n += 1;
                worst = worst.max((b.base_h as f64 - l.base_h).abs());
                assert_eq!((b.arch, b.seed), (l.arch, l.seed));
            }
        }
        println!("FLOORS {n} buildings, off by up to {worst:.3} m");
        assert!(n >= 3 && worst < 0.05);
    }

    /// Half way between two towns both are alive, and people drive over and come home again.
    #[test]
    fn people_travel_between_towns() {
        let a = city_near(30.7, -109.9);
        let p = crate::city_plan::plan_of(&a);
        let sheet = TownSheet::draw(&a);
        let link = sheet.links.iter().filter(|l| l.b == NONE).max_by(|x, y| x.len.total_cmp(&y.len)).unwrap();
        let end = sheet.pts[(link.first + link.count - 1) as usize];
        let mid = p.dir_at(end[0], end[1]);
        let b = crate::settlement::settlement(link.to.unwrap()).unwrap();
        let mut lives = TownLives::default();
        for h in [a, b] {
            let s = TownSheet::draw(&h);
            assert!(TownLives::in_reach(&h, &s, mid.scale(R_EARTH + 300.0)), "{} is asleep at the half-way point", h.name());
            lives.add(h, s, 1000.0, 0.3, true);
        }
        let (mut now, mut seen, mut guests, mut home) = (1000.0, 0, 0, 0);
        for k in 0..9000 {
            now += 0.15;
            lives.step(mid.scale(R_EARTH + 300.0), now, None);
            assert!(lives.towns.len() == 2);
            let away = lives.towns.iter().map(|t| t.people.iter().filter(|p| p.abroad.is_some()).count()).sum::<usize>();
            home += (away < seen) as usize;
            seen = away;
            guests = guests.max(lives.towns.iter().map(|t| t.people.iter().filter(|p| p.origin.is_some() && !matches!(p.role, Role::Nobody)).count()).sum());
            if k == 0 { println!("BETWEEN {} and {}, half way {:.0} m", a.name(), b.name(), link.len); }
        }
        println!("BETWEEN guests at once={guests} returns={home} abroad now={seen}");
        assert!(guests > 3 && home > 3);
    }

    /// Cars keep their distance and stay on the asphalt; nobody jumps.
    #[test]
    fn traffic_is_orderly() {
        let mut t = town(35.0, 139.0);
        let eye = { let n = &t.sheet.nodes[0]; (n.x, n.z) };
        let (mut touching, mut seen, mut jumps, mut turning) = (0, 0, 0, 0);
        let mut last: HashMap<u32, [f64; 3]> = HashMap::default();
        for k in 0..2400 {
            t.step(1000.0 + k as f64 / 30.0, eye, None);
            for q in &t.lanes {
                for w in q.iter().zip(q.iter().skip(1)) {
                    let (a, b) = (*w.0 as usize, *w.1 as usize);
                    seen += 1;
                    touching += ((t.car_s[a] - t.car_s[b]) < t.car_half[a] + t.car_half[b] - 0.6) as usize;
                }
            }
            for &m in &t.movers {
                let q = t.people[m as usize].trip.as_ref().unwrap();
                let driving = matches!(q.legs.front(), Some(Leg::Drive(_)));
                if let (Some(o), true) = (last.get(&m), driving) {
                    let near = (q.pos[0] - eye.0).span(q.pos[1] - eye.1) < 380.0;
                    jumps += (near && o[0] != 0.0 && q.scale > 0.0 && (q.pos[0] - o[0]).span(q.pos[1] - o[1]) > 2.5) as usize;
                }
                if driving { last.insert(m, q.pos); } else { last.remove(&m); }
                if let Some(Leg::Drive(d)) = q.legs.front() {
                    turning += d.turn.is_some() as usize;
                }
            }
        }
        println!("TRAFFIC pairs={seen} touching={touching} jumps={jumps} crossings={turning}");
        assert!(seen > 10_000 && turning > 1000);
        assert!(touching * 500 < seen, "{touching} of {seen} pairs overlap");
        assert_eq!(jumps, 0);
    }

    /// Cars never drive through each other, and every one of them stands in a bay when it is not on the road.
    #[test]
    fn cars_do_not_collide() {
        for (lat, lon) in [(30.7, -109.9), (35.0, 139.0)] {
            let mut t = town(lat, lon);
            let n = t.sheet.nodes.iter().min_by(|a, b| a.x.span(a.z).total_cmp(&b.x.span(b.z))).unwrap();
            let eye = (n.x, n.z);
            let owners = t.people.iter().filter(|p| matches!(p.car, CarAt::Bay(_))).count();
            println!("CARS bays={} parked={owners} links={} people={}", t.sheet.bays.len(), t.sheet.links.len(), t.people.len());
            let mut hits: HashMap<(u32, u32), (usize, String)> = HashMap::default();
            let (mut seen, mut moving, mut lost, mut stood) = (0usize, 0.0, 0, 0.0f64);
            let mut last: HashMap<u32, P2> = HashMap::default();
            for k in 0..5400 {
                t.step(1000.0 + k as f64 / 30.0, eye, None);
                if k % 3 != 0 {
                    continue;
                }
                let mut cars: Vec<(u32, CarBody, char)> = Vec::new();
                for &m in &t.movers {
                    let q = t.people[m as usize].trip.as_ref().unwrap();
                    let how = match q.legs.front() {
                        Some(Leg::Drive(d)) => if d.turn.is_some() { 'x' } else { 'l' },
                        Some(Leg::Pull { out, .. }) => if *out { 'o' } else { 'i' },
                        _ => continue,
                    };
                    if q.scale > 0.0 && (q.pos[0] - eye.0).span(q.pos[1] - eye.1) < 400.0 {
                        cars.push((m, t.body(m, (q.pos[0], q.pos[1]), q.dir), how));
                        stood = stood.max(q.waited);
                    }
                }
                for (b, &id) in t.bay_of.iter().enumerate() {
                    if id != NONE && t.people[id as usize].car == CarAt::Bay(b as u32) {
                        let q = &t.sheet.bays[b];
                        if (q.x - eye.0).span(q.z - eye.1) < 400.0 {
                            cars.push((id, CarBody { p: (q.x, q.z), dir: t.parked_dir(b as u32, id), half: 2.3 }, 'p'));
                        }
                    }
                }
                let now: HashMap<u32, P2> = cars.iter().map(|c| (c.0, c.1.p)).collect();
                for (id, p) in &last {
                    // Cars that vanish in the middle of the town
                    lost += (!now.contains_key(id) && (p.0 - eye.0).span(p.1 - eye.1) < 380.0) as usize;
                    lost += now.get(id).is_some_and(|q| (q.0 - p.0).span(q.1 - p.1) > 5.0) as usize;
                }
                last = now;
                cars.sort_by(|a, b| a.1.p.0.total_cmp(&b.1.p.0));
                for (i, a) in cars.iter().enumerate() {
                    seen += 1;
                    moving += (a.2 != 'p') as usize as f64;
                    for b in cars[i + 1..].iter().take_while(|b| b.1.p.0 - a.1.p.0 < 9.5) {
                        if (a.2, b.2) != ('p', 'p') && a.1.touches(&b.1, -0.25) {
                            let mut w = [a.2, b.2];
                            w.sort();
                            hits.entry((a.0.min(b.0), a.0.max(b.0))).or_insert((0, w.iter().collect())).0 += 1;
                        }
                    }
                }
            }
            let mut by: HashMap<&str, (usize, usize)> = HashMap::default();
            for (n, w) in hits.values() {
                let e = by.entry(w).or_default();
                *e = (e.0 + 1, e.1 + n);
            }
            let total: usize = hits.values().map(|h| h.0).sum();
            println!("CARS seen={seen} moving={:.0} touching={total} encounters={} {by:?} lost={lost} longest_stop={stood:.0}s {:?}", moving / 1800.0, hits.len(), t.census());
            assert!(total * 1000 < seen, "{total} of {seen}");
            assert!(lost < 4, "{lost} cars vanished");
            // Four rounds of the lights
            assert!(stood < 130.0);
        }
    }

    /// The fields, pastures and boats have people at them, and nobody pops in or out on the way.
    #[test]
    fn people_work_the_land() {
        let mut t = town(30.7, -109.9);
        let yards = t.sheet.yards.len();
        let mut last: HashMap<u32, [f64; 3]> = HashMap::default();
        let (mut busy, mut jumps) = (0, 0);
        for k in 0..6000 {
            t.step(1000.0 + k as f64 / 15.0, (0.0, 0.0), None);
            let mut now = HashMap::default();
            for &(lot, id) in &t.hands {
                let p = &t.people[id as usize];
                let pos = match &p.trip {
                    None if p.at == Place::Lot(lot) => { busy += 1; t.at_work_outdoors(id, lot).0 }
                    Some(q) if matches!(q.legs.front(), Some(Leg::Walk { .. })) && q.scale > 0.9 => q.pos,
                    _ => continue,
                };
                if let Some(o) = last.get(&id) {
                    jumps += ((o[0] - pos[0]).span(o[1] - pos[1]) > 2.0) as usize;
                }
                now.insert(id, pos);
            }
            last = now;
        }
        println!("LAND yards={yards} hands={} busy={} jumps={jumps}", t.hands.len(), busy / 6000);
        assert!(yards > 10 && t.hands.len() > 15 && busy > 6000 * 4);
        assert!(jumps < 5);
    }

    /// Whoever moves their legs gets on: in the streets, in parks and fields, and in the buildings.
    #[test]
    fn nobody_walks_on_the_spot() {
        for (lat, lon) in [(30.7, -109.9), (44.365, -120.595)] {
            let mut t = town(lat, lon);
            t.settle(usize::MAX / 2);
            let park = t.sheet.lots.iter().find(|l| l.kind == LotKind::Park).unwrap();
            let (eye, h) = ((park.x, park.z), park.door[2] + 1.0);
            // Way made since they began to walk, and for how long
            let mut legs: HashMap<(u8, u32), ([f64; 2], f64, f64)> = HashMap::default();
            let (mut walks, mut stuck) = ([0; 3], Vec::new());
            const DT: f64 = 1.0 / 20.0;
            for k in 0..4000 {
                t.step(1000.0 + k as f64 * DT, eye, None);
                t.look_inside(eye, h, DT, None);
                let mut now: Vec<((u8, u32), [f64; 2])> = Vec::new();
                for &m in &t.movers {
                    let q = t.people[m as usize].trip.as_ref().unwrap();
                    if matches!(q.legs.front(), Some(Leg::Walk { .. } | Leg::Train { .. })) && q.scale > 0.9 && !q.idle {
                        now.push(((0, m), [q.pos[0] + q.aside.0, q.pos[1] + q.aside.1]));
                    }
                }
                for (i, p) in t.people.iter().enumerate() {
                    if let (Place::Lot(l), true) = (p.at, p.trip.is_none() && p.abroad.is_none()) {
                        if t.outdoors(l) {
                            let (q, _, walking) = t.at_work_outdoors(i as u32, l);
                            if walking {
                                now.push(((1, i as u32), [q[0], q[1]]));
                            }
                        }
                    }
                }
                for r in &t.rooms {
                    let l = &t.sheet.lots[r.lot as usize];
                    for f in r.folk.iter().filter(|f| f.walking()) {
                        let q = l.from_inside([f.p[0] + f.aside.0, f.p[1], f.p[2] + f.aside.1]);
                        now.push(((2, f.id), [q[0], q[1]]));
                    }
                }
                let mut next = HashMap::default();
                for (id, p) in now {
                    let (from, way, s) = legs.get(&id).copied().unwrap_or((p, 0.0, 0.0));
                    let (mut way, mut s) = (way + (p[0] - from[0]).span(p[1] - from[1]), s + DT);
                    if s >= 2.0 {
                        walks[id.0 as usize] += 1;
                        if way < 0.7 {
                            stuck.push((id, way, p));
                        }
                        (way, s) = (0.0, 0.0);
                    }
                    next.insert(id, (p, way, s));
                }
                legs = next;
            }
            println!("ON THE SPOT {} of {walks:?} (street, open air, indoors) {:?}", stuck.len(), &stuck[..stuck.len().min(12)]);
            assert!(walks[0] > 1000 && walks[1] > 20);
            assert!(stuck.is_empty(), "{} walk on the spot", stuck.len());
        }
    }

    /// Nobody walks through anybody else, a lamp post or the player.
    #[test]
    fn people_make_way() {
        let mut t = town(30.7, -109.9);
        let n = t.sheet.nodes.iter().min_by(|a, b| a.x.span(a.z).total_cmp(&b.x.span(b.z))).unwrap();
        let eye = (n.x, n.z);
        let (mut close, mut pairs, mut jumps, mut posts_hit, mut met) = (0, 0, 0, 0, 0);
        let mut last: HashMap<u32, P2> = HashMap::default();
        // Lamp posts at the outer edge of the pavements
        let mut posts = Vec::new();
        for (l, link) in t.sheet.links.iter().enumerate() {
            let mut s = 12.0;
            while s < link.len - 10.0 {
                for side in [-1.0, 1.0] {
                    let (x, z, h, tx, tz) = t.sheet.on_link(l as u32, s);
                    let off = (link.kind.half_width() - 0.5) * side;
                    posts.push([(x - tz * off) as f32, (z + tx * off) as f32, 0.2, h as f32 - 1.5, h as f32 + 6.0]);
                }
                s += 40.0;
            }
        }
        t.set_posts(posts.iter().copied());
        for k in 0..1800 {
            t.step(1000.0 + k as f64 / 30.0, eye, None);
            if k < 90 {
                continue;
            }
            let who: Vec<(u32, P2, bool)> = t.movers.iter().filter_map(|&m| {
                let q = t.people[m as usize].trip.as_ref().unwrap();
                let on = matches!(q.legs.front(), Some(Leg::Walk { .. })) && q.scale > 0.95;
                (on && (q.pos[0] - eye.0).span(q.pos[1] - eye.1) < 150.0).then_some((m, (q.pos[0] + q.aside.0, q.pos[1] + q.aside.1), q.idle))
            }).collect();
            for (i, a) in who.iter().enumerate() {
                if let Some(o) = last.get(&a.0) {
                    jumps += ((a.1 .0 - o.0).span(a.1 .1 - o.1) > 0.35) as usize;
                }
                for b in &who[i + 1..] {
                    let d = (a.1 .0 - b.1 .0).span(a.1 .1 - b.1 .1);
                    pairs += (d < 3.0) as usize;
                    close += (d < 0.42) as usize;
                }
                for p in &posts {
                    let d = (a.1 .0 - p[0] as f64).span(a.1 .1 - p[1] as f64);
                    met += (d < 1.5) as usize;
                    posts_hit += (d < 0.3) as usize;
                }
            }
            last = who.iter().map(|a| (a.0, a.1)).collect();
        }
        println!("CROWD pairs within 3 m={pairs} overlapping={close} jumps={jumps} near posts={met} in posts={posts_hit}");
        assert!(pairs > 5000 && met > 500);
        assert!(close * 100 < pairs, "{close} of {pairs} overlap");
        assert!(posts_hit * 50 < met);
        assert!(jumps < 20);
    }

    /// The same town stepped with another frame rate or seen from elsewhere stays populated.
    #[test]
    fn streets_are_busy_around_the_player() {
        let t = town(30.7, -109.9);
        let cam = t.hub.dir.scale(R_EARTH + t.sheet.nodes[0].h + 10.0);
        let mut out: [Vec<f32>; NUM_ACTOR_KINDS] = std::array::from_fn(|_| Vec::new());
        // What is behind the camera is left out, what is before it is not
        t.emit(cam, t.hub.east, cam, false, &mut out);
        let ahead: usize = out.iter().map(|o| o.len()).sum();
        t.emit(cam, t.hub.east.neg(), cam, false, &mut out);
        assert!(ahead > 0 && ahead < out.iter().map(|o| o.len()).sum());
        let n = |k: ActorKind| out[k as usize].len() / crate::living_city::ACTOR_INSTANCE_STRIDE;
        println!("AROUND cars={} people={}", n(ActorKind::Sedan), n(ActorKind::Pedestrian));
        assert!(n(ActorKind::Sedan) > 40 && n(ActorKind::Pedestrian) > 40);
        assert!(out.iter().flatten().all(|v| v.is_finite()));
    }
}
