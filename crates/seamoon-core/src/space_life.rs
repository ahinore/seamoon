//! The people of the space stations, the settlements on the Moon and the spaceports, and the ships that take them from
//! one to the other. Only the place around the player is alive: those who live there walk along the ways of its
//! `Venue` between houses, benches, stalls, lifts and the berths of the liners.

use crate::habitat::{Berth, House, Pose, Venue, NONE, RAMP, RAMP_LINE};
use crate::indoors::{uniform, Room};
use crate::interior::Act;
use crate::living_city::{push_actor_instance_full, ActorKind, NUM_ACTOR_KINDS};
use crate::math::{smoothstep, DVec3};
use crate::noise::hash3a;
use crate::person::{dress, Look, INDOORS, SUIT};
use crate::structures::{all_structures, Structure, StructureGeo, StructureKind, StructureWorld};
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::f64::consts::{PI, TAU};
use std::rc::Rc;

type P3 = [f64; 3];

fn dist(a: P3, b: P3) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

// ---------------------------------------------------------------------------------------------------------
// The ships
// ---------------------------------------------------------------------------------------------------------

/// Height of the origin of the mesh over the ground.
pub const LINER_Y: f64 = 2.37;
const T_IN: f64 = 32.0;
const T_STAND: f64 = 74.0;
const T_OUT: f64 = 26.0;
const FAR: f64 = 2600.0;
/// Seconds from touching down to the ramp being open, and from its closing to lifting off.
const RAMP_S: f64 = 4.0;

/// A liner at a berth or on its way to or from it.
#[derive(Clone, Copy, Debug)]
pub struct Liner {
    /// Between the feet of its legs, in the coordinates of the structure.
    pub p: P3,
    pub yaw: f64,
    pub ramp: f64,
    pub legs: f64,
    pub glow: f64,
    pub scale: f64,
    /// On the ground.
    pub down: bool,
    /// Seconds since the ramp opened and until it closes, while it is open.
    pub open: Option<(f64, f64)>,
    /// Which of its calls this is.
    pub call: i64,
}

/// Number of the next call at berth `b`, or of the one under way, and seconds until its ramp opens (negative once it has).
fn next_call(s: &Structure, b: usize, t: f64) -> (i64, f64) {
    let h = |k: i32| hash3a(b as i32, k, 401, s.seed);
    let period = T_IN + T_STAND + T_OUT + 14.0 + 46.0 * h(1);
    let u = t / period + h(2);
    let (call, u) = (u.floor() as i64, u.fract() * period);
    let to = T_IN + RAMP_S - u;
    if u > T_IN + T_STAND { (call + 1, to + period) } else { (call, to) }
}

/// The timetable: what is at berth `b` of `s` at time `t`. Everybody who asks gets the same answer.
pub fn liner(s: &Structure, b: usize, q: &Berth, t: f64) -> Option<Liner> {
    let h = |k: i32| hash3a(b as i32, k, 401, s.seed);
    let period = T_IN + T_STAND + T_OUT + 14.0 + 46.0 * h(1);
    let u = t / period + h(2);
    let (call, u) = (u.floor() as i64, u.fract() * period);
    let port = s.kind == StructureKind::Spaceport;
    // Those at the hall of a spaceport pass high over the ones in front of them
    let hover = if port && q.p[2] < 0.0 { 36.0 } else { 12.0 };
    let (y, z, turn, legs, glow) = if u < T_IN {
        let a = u / T_IN;
        let z = FAR * (1.0 - (a / 0.72).min(1.0)).powf(2.4);
        let low = 1.0 - smoothstep(0.80, 1.0, a);
        (hover * low + 0.10 * z, z, PI * (1.0 - smoothstep(0.62, 0.84, a)), smoothstep(0.55, 0.75, a), 0.35 + 0.4 * low)
    } else if u < T_IN + T_STAND {
        (0.0, 0.0, 0.0, 1.0, 0.0)
    } else if u < T_IN + T_STAND + T_OUT {
        let a = (u - T_IN - T_STAND) / T_OUT;
        let z = FAR * ((a - 0.24) / 0.76).max(0.0).powf(2.4);
        (hover * smoothstep(0.0, 0.30, a) + 0.10 * z, z, 0.0, 1.0 - smoothstep(0.2, 0.4, a), 0.5 + 0.9 * smoothstep(0.1, 0.4, a))
    } else {
        return None;
    };
    let mut p = q.at([0.0, y, z]);
    if !port {
        // Along the middle of the runway farther out
        let lane = if s.kind == StructureKind::Terminal { 15.0 + 0.4 * (q.p[2].abs() - s.bay_half_len - 42.0).max(0.0) } else { 15.0 };
        p[0] += (lane * q.p[0].signum() - q.p[0]) * smoothstep(20.0, 150.0, z);
    } else {
        p[0] += q.p[0].signum() * 0.10 * z;
    }
    let w = u - T_IN;
    let open = (w > RAMP_S && w < T_STAND - RAMP_S).then(|| (w - RAMP_S, T_STAND - RAMP_S - w));
    let ramp = if w > 0.0 && w < T_STAND { smoothstep(0.5, RAMP_S, w) * (1.0 - smoothstep(T_STAND - RAMP_S, T_STAND - 0.5, w)) } else { 0.0 };
    Some(Liner { p, yaw: q.yaw + turn, ramp, legs, glow, scale: 1.0 - smoothstep(FAR * 0.86, FAR, z), down: y == 0.0 && u >= T_IN, open, call })
}

/// Where the ships of a berth go.
pub fn destination(site: usize, b: usize) -> usize {
    let list = all_structures();
    let s = &list[site];
    let q = |k: i32| hash3a(b as i32, k, 409, s.seed);
    let any = |ok: &dyn Fn(&Structure) -> bool, k: i32| {
        let l: Vec<usize> = (0..list.len()).filter(|&i| i != site && ok(&list[i])).collect();
        l[((q(k) * l.len() as f64) as usize).min(l.len() - 1)]
    };
    let region = s.region();
    match (region, b % 3) {
        // From the Earth: the terminal, a town on the Moon, a station
        (4, 0) => any(&|o| o.kind == StructureKind::Terminal, 1),
        (4, 1) => any(&|o| o.region() == 0, 2),
        (4, _) => any(&|o| o.region() == 1, 3),
        // From the Moon and around it: down to the Earth, and to each other
        (0 | 3, 0) => any(&|o| o.region() == 4, 4),
        (0, _) => any(&|o| o.region() == 3 || o.region() == 0, 5),
        (3, _) => any(&|o| o.region() == 0, 6),
        (_, 0) => any(&|o| o.region() == 0, 7),
        (_, 1) => any(&|o| o.region() == 4, 8),
        _ => any(&|o| o.region() == region || o.region() == 3, 9),
    }
}

// ---------------------------------------------------------------------------------------------------------
// The people
// ---------------------------------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Debug)]
enum Goal {
    House(usize, bool),
    Perch(usize),
    Ship(usize),
    /// Up or down with a lift, and on from there.
    Stroll,
}

#[derive(Clone, Copy, Debug)]
struct Pt {
    p: P3,
    /// There is room to step aside on the way here.
    wide: bool,
    open: bool,
    /// With the lift from the point before.
    jump: bool,
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum At {
    /// Aboard or away; can turn up anywhere out of sight.
    Gone,
    Walk,
    Perch(usize),
    House(usize),
}

struct Person {
    look: Look,
    at: At,
    goal: Goal,
    path: Vec<Pt>,
    i: usize,
    /// Setting out in so many seconds, not to be seen before that.
    wait: f64,
    p: P3,
    dir: (f64, f64),
    aside: (f64, f64),
    until: f64,
    pace: f64,
    /// Seconds stuck behind somebody.
    stuck: f64,
    /// Lives or works here, and is not on a journey.
    staff: bool,
    /// Berth of the ship that has been called; sets out for it at `until`.
    call: Option<usize>,
}

/// Structure around the player with everybody in it.
pub struct SpaceLife {
    pub site: Option<usize>,
    geo: Option<Rc<StructureGeo>>,
    people: Vec<Person>,
    taken: Vec<bool>,
    rooms: Vec<(usize, Room)>,
    /// Goes up whenever `rooms` change, for the furniture on the graphics card.
    pub version: u32,
    /// Call of each berth whose passengers have got off, and whose have been called aboard.
    landed: Vec<(i64, i64)>,
    /// Berths where the ramp is down.
    open: Vec<bool>,
    down: u32,
    wide: std::collections::HashSet<(u32, u32)>,
    t: f64,
    rooms_due: f64,
    hour: f64,
    rng: u32,
    mobile: bool,
}

/// Distance at which people are drawn, and how much farther they are around in a town in a shaft, where one looks across
/// from one wall to the other.
const SEEN: f64 = 260.0;
fn wider(v: &Venue) -> f64 {
    let (lo, hi) = v.stops.iter().fold((f64::MAX, f64::MIN), |(l, h), b| (l.min(b.p[1]), h.max(b.p[1])));
    if hi - lo > 60.0 { 110.0 } else { 0.0 }
}
const ROOM_IN: f64 = 40.0;
const ROOM_OUT: f64 = 60.0;

impl SpaceLife {
    pub fn new(mobile: bool) -> SpaceLife {
        SpaceLife {
            site: None, geo: None, people: Vec::new(), taken: Vec::new(), rooms: Vec::new(), version: 0, landed: Vec::new(), open: Vec::new(), down: 0,
            wide: Default::default(), t: 0.0, rooms_due: 0.0, hour: 12.0, rng: 0x1234_5677, mobile,
        }
    }

    fn rnd(&mut self) -> f64 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 17;
        self.rng ^= self.rng << 5;
        self.rng as f64 / u32::MAX as f64
    }

    fn clear(&mut self) {
        self.version += !self.rooms.is_empty() as u32;
        self.people.clear();
        self.rooms.clear();
        self.wide.clear();
        (self.site, self.geo, self.down) = (None, None, 0);
    }

    pub fn structure(&self) -> Option<&'static Structure> {
        self.site.map(|i| &all_structures()[i])
    }

    /// Settle at the structure around the eye, or leave it. `player`: feet of somebody on foot.
    pub fn step(&mut self, world: &StructureWorld, eye: DVec3, view: DVec3, moon: DVec3, t: f64, player: Option<DVec3>) {
        let list = all_structures();
        let gap = |i: usize| eye.dist(list[i].center_abs(moon)) - list[i].radius;
        if self.site.is_some_and(|i| gap(i) > 900.0 || world.geo(i).is_none()) {
            self.clear();
        }
        if self.site.is_none() {
            let near = (0..list.len()).filter(|&i| gap(i) < 700.0).min_by(|&a, &b| gap(a).total_cmp(&gap(b)));
            let Some((i, g)) = near.and_then(|i| world.geo(i).map(|g| (i, g))) else { return };
            self.taken = vec![false; g.venue.perches.len()];
            self.landed = vec![(-1, -1); g.venue.berths.len()];
            self.open = vec![false; g.venue.berths.len()];
            self.wide = g.wide_ways();
            self.rng = (list[i].seed as u32).wrapping_mul(0x9e37_79b9) | 1;
            (self.site, self.geo, self.t, self.rooms_due) = (Some(i), Some(g), t, 0.0);
        }
        let (Some(site), Some(g)) = (self.site, self.geo.clone()) else { return };
        let s = &list[site];
        let c = s.center_abs(moon);
        let local = |p: DVec3| { let l = s.to_local(p.sub(c)); [l.x, l.y, l.z] };
        let (eye, look) = (local(eye), s.to_local(view));
        let player = player.map(local);
        let dt = (t - self.t).clamp(0.0, 0.1);
        self.t = t;
        self.hour = 13.5 + 5.5 * (t / 700.0).sin();
        let v = &g.venue;
        let fresh = self.people.is_empty();
        if fresh {
            self.populate(s, v, eye);
        }
        self.keep_near(v, eye, look, fresh);
        self.furnish(world, site, s, v, eye);
        self.ships(s, v, eye);
        let mut plans = if fresh { 1000 } else { 4 };
        for k in 0..self.people.len() {
            self.act(k, dt, v, player, &mut plans);
        }
        for r in 0..self.rooms.len() {
            self.run_room(r, dt, v, eye, player);
        }
    }

    fn populate(&mut self, s: &Structure, v: &Venue, eye: P3) {
        let near = |p: P3| dist(p, eye) < 230.0 + wider(v);
        let n = 4 * v.houses.iter().filter(|h| near(h.p)).count() + v.perches.iter().filter(|p| near(p.p)).count() * 2 / 5;
        let n = if self.mobile { (n / 2).clamp(24, 80) } else { n.clamp(if s.kind == StructureKind::MoonCity { 90 } else { 40 }, 180) };
        for i in 0..n {
            let seed = (s.seed as u32).wrapping_mul(7919) + i as u32 * 104_729;
            let pace = 1.05 + 0.4 * self.rnd();
            self.people.push(Person {
                look: dress(seed, i % 3 == 0, i % 11 == 7), at: At::Gone, goal: Goal::Stroll, path: Vec::new(), i: 0, wait: 0.0, p: [0.0; 3], dir: (0.0, 1.0),
                aside: (0.0, 0.0), until: 0.0, pace, stuck: 0.0, staff: false, call: None,
            });
        }
    }

    /// People far behind the player turn up again ahead of them, where nobody looks.
    fn keep_near(&mut self, v: &Venue, eye: P3, look: DVec3, fresh: bool) {
        let unseen = |p: P3| {
            let d = dist(p, eye);
            fresh || d > 170.0 || d > 12.0 && ((p[0] - eye[0]) * look.x + (p[1] - eye[1]) * look.y + (p[2] - eye[2]) * look.z) / d < 0.25
        };
        let (mut moved, more) = (0, wider(v));
        let reach = 210.0 + more;
        for k in 0..self.people.len() {
            let q = &self.people[k];
            if q.at != At::Gone && (dist(q.p, eye) < SEEN + 40.0 + more || q.wait > 0.0) {
                continue;
            }
            if moved > 3 && !fresh {
                break;
            }
            moved += 1;
            self.free(k);
            self.people[k].at = At::Gone;
            // Some at home or in the shops, some on a bench, the rest on their way
            let (kind, i) = (self.rnd(), self.rnd());
            let around = |p: P3| { let d = dist(p, eye); d < reach && (p[1] - eye[1]).abs() < 60.0 + more && unseen(p) };
            let pick = |l: Vec<usize>| l.get((i * l.len() as f64) as usize).copied();
            // There is always somebody waiting for the ships
            let gate = |b: usize| v.perches[b].gate && v.perches[b].pose != Pose::Serve;
            if (0..v.perches.len()).filter(|&b| gate(b) && self.taken[b] && dist(v.perches[b].p, eye) < reach).count() < 9 {
                if let Some(b) = pick((0..v.perches.len()).filter(|&b| gate(b) && !self.taken[b] && around(v.perches[b].p)).collect()) {
                    self.sit(k, b, v);
                    continue;
                }
            }
            if kind < 0.42 {
                if let Some(h) = pick((0..v.houses.len()).filter(|&h| v.houses[h].node != NONE && dist(v.houses[h].p, eye) < reach && self.rooms.iter().all(|r| r.0 != h)).collect()) {
                    let until = self.t + 10.0 + 150.0 * self.rnd();
                    let q = &mut self.people[k];
                    (q.at, q.until, q.p, q.staff) = (At::House(h), until, v.houses[h].p, false);
                    continue;
                }
            }
            if kind < 0.76 {
                let serve = kind < 0.58;
                if let Some(b) = pick((0..v.perches.len()).filter(|&b| !self.taken[b] && (v.perches[b].pose == Pose::Serve) == serve && around(v.perches[b].p)).collect()) {
                    self.sit(k, b, v);
                    continue;
                }
            }
            if let Some(n) = pick((0..v.nodes.len()).filter(|&n| !v.nodes[n].to.is_empty() && around(v.nodes[n].p)).collect()) {
                let q = &mut self.people[k];
                (q.at, q.p, q.path, q.until, q.goal, q.aside) = (At::Walk, v.nodes[n].p, vec![], 0.0, Goal::Stroll, (0.0, 0.0));
            }
        }
    }

    fn sit(&mut self, k: usize, b: usize, v: &Venue) {
        self.taken[b] = true;
        let serve = v.perches[b].pose == Pose::Serve;
        let long = if serve { 300.0 + 300.0 * self.rnd() } else if v.perches[b].pose == Pose::Browse { 8.0 + 16.0 * self.rnd() } else { 25.0 + 70.0 * self.rnd() };
        let q = &mut self.people[k];
        if q.at == At::Gone {
            (q.p, q.dir) = (v.perches[b].p, v.perches[b].face);
        }
        (q.at, q.until, q.staff) = (At::Perch(b), self.t + long, serve);
    }

    fn free(&mut self, k: usize) {
        match self.people[k].at {
            At::Perch(b) => self.taken[b] = false,
            At::Walk => {
                if let Goal::Perch(b) = self.people[k].goal {
                    self.taken[b] = false;
                }
            }
            _ => {}
        }
        self.people[k].goal = Goal::Stroll;
        self.people[k].call = None;
    }

    /// Shortest way between two nodes, lifts included.
    fn route(&self, v: &Venue, from: u32, to: u32) -> Option<Vec<Pt>> {
        if from == NONE || to == NONE {
            return None;
        }
        let mut best: std::collections::HashMap<u32, (f64, u32, bool)> = std::collections::HashMap::new();
        let mut heap = BinaryHeap::new();
        let end = v.nodes[to as usize].p;
        let key = |d: f64| Reverse((d * 16.0) as u64);
        best.insert(from, (0.0, NONE, false));
        heap.push((key(0.0), from));
        while let Some((_, k)) = heap.pop() {
            if k == to {
                break;
            }
            let d0 = best[&k].0;
            if d0 > 900.0 || best.len() > 2600 {
                return None;
            }
            let here = v.nodes[k as usize].p;
            let walk = v.nodes[k as usize].to.iter().map(|&m| (m, dist(here, v.nodes[m as usize].p), false));
            let ride = v.stops.iter().filter(|s| s.node == k).flat_map(|a| v.stops.iter().filter(move |b| b.lift == a.lift && b.node != a.node)).map(|b| (b.node, 40.0, true));
            for (m, w, lift) in walk.chain(ride) {
                let d = d0 + w;
                if best.get(&m).is_none_or(|b| d < b.0 - 1e-6) {
                    best.insert(m, (d, k, lift));
                    let p = v.nodes[m as usize].p;
                    heap.push((key(d + (p[0] - end[0]).hypot(p[2] - end[2]) * if v.stops.is_empty() { 1.0 } else { 0.0 }), m));
                }
            }
        }
        best.get(&to)?;
        let mut out = Vec::new();
        let mut k = to;
        loop {
            let (_, back, lift) = best[&k];
            let n = &v.nodes[k as usize];
            let wide = back != NONE && self.wide.contains(&(k.min(back), k.max(back)));
            out.push(Pt { p: n.p, wide: wide && !lift, open: n.open, jump: false });
            if back == NONE {
                break;
            }
            if lift {
                let at = |n: u32| v.stops.iter().find(|s| s.node == n).unwrap().p;
                out.push(Pt { p: at(k), wide: false, open: false, jump: true });
                out.push(Pt { p: at(back), wide: false, open: false, jump: false });
            }
            k = back;
        }
        out.reverse();
        Some(out)
    }

    /// Node of the place where somebody is, and the first steps there.
    fn way_from(&self, k: usize, v: &Venue) -> (Vec<Pt>, u32) {
        let q = &self.people[k];
        let pt = |p: P3| Pt { p, wide: false, open: false, jump: false };
        match q.at {
            At::Perch(b) => (vec![pt(q.p)], v.perches[b].node),
            At::House(h) => {
                let house = &v.houses[h];
                let mut l = vec![];
                if let Some((_, r)) = self.rooms.iter().find(|r| r.0 == h) {
                    l.extend(r.way_out(k as u32).0.into_iter().map(|p| pt(house.outside(p))));
                } else {
                    l.push(pt(house.outside([0.0, 0.06, house.hd - 1.2])));
                }
                l.push(pt(house.outside([0.0, 0.03, house.hd])));
                (l, house.node)
            }
            _ => {
                let n = (0..v.nodes.len()).filter(|&n| !v.nodes[n].to.is_empty()).min_by(|&a, &b| dist(v.nodes[a].p, q.p).total_cmp(&dist(v.nodes[b].p, q.p)));
                (vec![pt(q.p)], n.map_or(NONE, |n| n as u32))
            }
        }
    }

    /// Send somebody off. False if there is no way.
    fn send(&mut self, k: usize, goal: Goal, v: &Venue) -> bool {
        let to = match goal {
            Goal::House(h, _) => v.houses[h].node,
            Goal::Perch(b) => v.perches[b].node,
            Goal::Ship(b) => v.berths[b].node,
            Goal::Stroll => return false,
        };
        let (mut path, from) = self.way_from(k, v);
        let Some(way) = self.route(v, from, to) else { return false };
        path.extend(way);
        let pt = |p: P3| Pt { p, wide: false, open: false, jump: false };
        match goal {
            Goal::Perch(b) => path.push(Pt { p: v.perches[b].p, open: v.nodes[to as usize].open, wide: false, jump: false }),
            Goal::Ship(b) => {
                let q = &v.berths[b];
                path.push(Pt { open: v.nodes[to as usize].open, ..pt(q.at([0.0, 0.0, -RAMP.0])) });
                path.push(pt(q.at([0.0, RAMP.2, -RAMP.1])));
                // Up in the lobby through one of the doors to the cabin
                path.push(pt(q.at([0.0, RAMP.2, -0.95])));
                path.push(pt(q.at([if k % 2 == 0 { 1.5 } else { -1.5 }, RAMP.2, -0.95])));
            }
            _ => {}
        }
        if let At::House(h) = self.people[k].at {
            if let Some((_, r)) = self.rooms.iter_mut().find(|r| r.0 == h) {
                let (_, dir, aside) = r.way_out(k as u32);
                r.leave(k as u32);
                (self.people[k].dir, self.people[k].aside) = (v.houses[h].turn(dir), v.houses[h].turn(aside));
            } else {
                (self.people[k].dir, self.people[k].aside) = (v.houses[h].turn((0.0, 1.0)), (0.0, 0.0));
            }
            self.people[k].p = path[0].p;
        }
        self.free(k);
        if let Goal::Perch(b) = goal {
            self.taken[b] = true;
        }
        let q = &mut self.people[k];
        (q.at, q.goal, q.path, q.i, q.wait, q.stuck) = (At::Walk, goal, path, 0, 0.0, 0.0);
        true
    }

    /// Somewhere else to go to.
    fn wish(&mut self, k: usize, v: &Venue) -> Goal {
        let p = self.people[k].p;
        let far = if self.rnd() < 0.12 && !v.stops.is_empty() { 400.0 } else if self.rnd() < 0.7 { 90.0 } else { 190.0 };
        // An empty stall comes first
        let empty = (0..v.perches.len()).filter(|&b| v.perches[b].pose == Pose::Serve && !self.taken[b] && dist(v.perches[b].p, p) < 80.0).min_by(|&a, &b| dist(v.perches[a].p, p).total_cmp(&dist(v.perches[b].p, p)));
        if let Some(b) = empty.filter(|_| self.rnd() < 0.4) {
            return Goal::Perch(b);
        }
        let near = |q: P3| dist(q, p) < far && dist(q, p) > 4.0;
        let (kind, i) = (self.rnd(), self.rnd());
        let pick = |l: Vec<usize>| l.get((i * l.len() as f64) as usize).copied();
        if kind < 0.5 {
            if let Some(h) = pick((0..v.houses.len()).filter(|&h| v.houses[h].node != NONE && near(v.houses[h].p) && self.people[k].at != At::House(h)).collect()) {
                return Goal::House(h, false);
            }
        }
        // Travellers for the next ship
        let gates = |q: &(usize, &crate::habitat::Perch)| q.1.gate && q.1.pose != Pose::Serve && dist(q.1.p, p) < 170.0;
        if !v.perches.is_empty() && self.rnd() < 0.30 {
            let l: Vec<usize> = v.perches.iter().enumerate().filter(gates).map(|q| q.0).collect();
            let free: Vec<usize> = l.iter().copied().filter(|&b| !self.taken[b]).collect();
            if l.len() - free.len() < 14 && !free.is_empty() {
                return Goal::Perch(free[((i * free.len() as f64) as usize).min(free.len() - 1)]);
            }
        }
        let gate = kind > 0.8;
        pick((0..v.perches.len()).filter(|&b| !self.taken[b] && v.perches[b].pose != Pose::Serve && (!gate || v.perches[b].gate) && near(v.perches[b].p)).collect()).map_or(Goal::Stroll, Goal::Perch)
    }

    fn act(&mut self, k: usize, dt: f64, v: &Venue, player: Option<P3>, plans: &mut i32) {
        match self.people[k].at {
            At::Gone => {}
            At::Walk if self.people[k].path.is_empty() => {
                if *plans > 0 && self.t >= self.people[k].until {
                    *plans -= 1;
                    let g = self.wish(k, v);
                    if !self.send(k, g, v) {
                        self.people[k].until = self.t + 2.0;
                    }
                }
            }
            At::Walk => self.walk(k, dt, v, player),
            At::Perch(b) => {
                let q = &mut self.people[k];
                let f = v.perches[b].face;
                turn(&mut q.dir, f, dt * 6.0);
                q.aside = (q.aside.0 * (1.0 - 4.0 * dt), q.aside.1 * (1.0 - 4.0 * dt));
                if self.t > q.until && *plans > 0 {
                    *plans -= 1;
                    let called = q.call.map(Goal::Ship);
                    let g = called.unwrap_or_else(|| self.wish(k, v));
                    if !self.send(k, g, v) {
                        self.people[k].until = self.t + 8.0;
                    }
                }
            }
            At::House(h) => {
                // Whoever is in a room that can be seen is called by it
                let seen = self.rooms.iter().any(|r| r.0 == h && r.1.folk.iter().any(|f| f.id == k as u32));
                if !seen && self.t > self.people[k].until && *plans > 0 {
                    *plans -= 1;
                    let g = self.wish(k, v);
                    if !self.send(k, g, v) {
                        self.people[k].until = self.t + 12.0;
                    }
                }
            }
        }
    }

    fn walk(&mut self, k: usize, dt: f64, v: &Venue, player: Option<P3>) {
        let q = &self.people[k];
        if q.wait > 0.0 {
            self.people[k].wait -= dt;
            return;
        }
        let (me, dir, i) = ([q.p[0] + q.aside.0, q.p[1], q.p[2] + q.aside.1], q.dir, q.i);
        let next = q.path.get(i + 1).copied();
        // The ramp is still up
        if let Goal::Ship(b) = q.goal {
            if i + 4 == q.path.len() && !self.open[b] {
                self.people[k].stuck = 0.3;
                return;
            }
        }
        let wide = next.is_some_and(|n| n.wide);
        // Around others and the player: to the side they are on already, else to the right
        let right = (dir.1, -dir.0);
        let mut want = if wide { 0.42 } else { 0.0 };
        let mut slow: f64 = 1.0;
        let others = self.people.iter().enumerate().filter(|(j, o)| *j != k && o.wait <= 0.0 && matches!(o.at, At::Walk | At::Perch(_)));
        let others = others.map(|(j, o)| ([o.p[0] + o.aside.0, o.p[1], o.p[2] + o.aside.1], if o.at == At::Walk && !o.path.is_empty() { Some((o.dir, j)) } else { None }, 0.62));
        for (p, moving, reach) in others.chain(player.map(|p| (p, None, 0.85))) {
            let (x, z) = (p[0] - me[0], p[2] - me[2]);
            if x.abs() > 2.6 || z.abs() > 2.6 || (p[1] - me[1]).abs() > 1.4 {
                continue;
            }
            let (ahead, side) = (x * dir.0 + z * dir.1, x * right.0 + z * right.1);
            if ahead < -0.3 || side.abs() > reach + 0.1 {
                continue;
            }
            let same = moving.is_some_and(|(d, _)| d.0 * dir.0 + d.1 * dir.1 > 0.5);
            if same && ahead > 0.0 && ahead < 1.1 {
                // Not on their heels
                slow = slow.min(((ahead - 0.45) / 0.65).clamp(0.0, 1.0));
            } else if wide && ahead < 2.4 && !same {
                want += (reach - side.abs()).max(0.0) * if side > 0.02 { -1.0 } else { 1.0 };
            } else if !wide && moving.is_none() && ahead > 0.0 && ahead < 0.75 {
                slow = 0.0;
            } else if !wide && ahead > 0.0 && ahead < 0.8 && moving.is_some_and(|(_, j)| j < k) {
                slow = slow.min(0.15);
            }
        }
        let q = &mut self.people[k];
        q.stuck = if slow < 0.1 { q.stuck + dt } else { (q.stuck - dt).max(0.0) };
        if q.stuck > 3.0 {
            // Enough waiting: squeeze past
            slow = 0.6;
        }
        let want = want.clamp(-0.75, 0.85);
        let a = (dt * 2.6).min(1.0);
        q.aside = (q.aside.0 + (right.0 * want - q.aside.0) * a, q.aside.1 + (right.1 * want - q.aside.1) * a);
        let mut go = q.pace * dt * slow;
        while go > 0.0 && q.i + 1 < q.path.len() {
            let n = q.path[q.i + 1];
            if n.jump {
                (q.p, q.i, q.aside) = (n.p, q.i + 1, (0.0, 0.0));
                q.wait = 4.0;
                q.dir = (-q.dir.0, -q.dir.1);
                return;
            }
            let d = [n.p[0] - q.p[0], n.p[1] - q.p[1], n.p[2] - q.p[2]];
            let l = dist(n.p, q.p);
            let flat = d[0].hypot(d[2]);
            if flat > 0.02 {
                turn(&mut q.dir, (d[0] / flat, d[2] / flat), dt * 7.0);
            }
            if l > go {
                q.p = std::array::from_fn(|j| q.p[j] + d[j] / l * go);
                break;
            }
            q.p = n.p;
            q.i += 1;
            go -= l;
        }
        if q.i + 1 < q.path.len() {
            return;
        }
        let (goal, look, staff) = (q.goal, q.look, q.staff);
        q.path.clear();
        match goal {
            Goal::Perch(b) => self.sit(k, b, v),
            Goal::House(h, works) => {
                let until = self.t + 40.0 + 160.0 * self.rnd();
                let q = &mut self.people[k];
                (q.at, q.until, q.staff, q.goal) = (At::House(h), until, works, Goal::Stroll);
                if let Some((_, r)) = self.rooms.iter_mut().find(|r| r.0 == h) {
                    let house = &v.houses[h];
                    let back = |d: (f64, f64)| { let (s, c) = house.yaw.sin_cos(); (d.0 * c + d.1 * s, d.1 * c - d.0 * s) };
                    let at = house.inside(q.p);
                    let dress = if works { uniform(house.what, look) } else { look };
                    r.enter(k as u32, dress, works, false, hour_in(house.what, self.hour), [at[0], 0.06, at[2]], back(q.aside), back(q.dir));
                } else {
                    q.p = v.houses[h].p;
                }
            }
            Goal::Ship(_) => self.people[k].at = At::Gone,
            Goal::Stroll => {}
        }
        let _ = staff;
    }

    /// Rooms close by get their furniture and the people that are in them.
    fn furnish(&mut self, world: &StructureWorld, site: usize, s: &Structure, v: &Venue, eye: P3) {
        let mut down = 0u32;
        for (b, q) in v.berths.iter().enumerate().take(32) {
            if dist(q.p, eye) < 160.0 && liner(s, b, q, self.t).is_some_and(|l| l.p[1] - q.p[1] < 1.5) {
                down |= 1 << b;
            }
        }
        let mut changed = down != self.down;
        self.down = down;
        if self.t >= self.rooms_due || self.rooms_due > self.t + 5.0 {
            self.rooms_due = self.t + 0.4;
            let gap = |h: usize| { let q = &v.houses[h]; dist(q.outside([0.0, 1.0, q.hd]), eye) };
            let n = self.rooms.len();
            self.rooms.retain(|r| gap(r.0) < ROOM_OUT);
            if self.rooms.len() != n {
                changed = true;
                self.version += 1;
            }
            let most = if self.mobile { 2 } else { 4 };
            let new = (0..v.houses.len()).filter(|&h| gap(h) < ROOM_IN && self.rooms.iter().all(|r| r.0 != h)).min_by(|&a, &b| gap(a).total_cmp(&gap(b)));
            if let Some(h) = new {
                if self.rooms.len() >= most {
                    let far = (0..self.rooms.len()).max_by(|&a, &b| gap(self.rooms[a].0).total_cmp(&gap(self.rooms[b].0))).unwrap();
                    if gap(self.rooms[far].0) > gap(h) + 8.0 {
                        self.rooms.swap_remove(far);
                    }
                }
                if self.rooms.len() < most {
                    self.open_room(h, v);
                    changed = true;
                    self.version += 1;
                }
            }
        }
        if changed {
            let mut solids = Vec::new();
            for (h, r) in &self.rooms {
                let q = &v.houses[*h];
                for b in &r.plan.blocks {
                    let c = q.outside([(b.x0 + b.x1) * 0.5, 0.0, (b.z0 + b.z1) * 0.5]);
                    solids.push([c[0], c[2], (b.x1 - b.x0) * 0.5, (b.z1 - b.z0) * 0.5, q.yaw, c[1] + b.y0, c[1] + b.y1]);
                }
            }
            for (b, q) in v.berths.iter().enumerate().take(32) {
                if down >> b & 1 == 1 {
                    for (z, hz, y) in [(-8.2, 3.2, 3.0), (5.0, 9.0, 1.85)] {
                        let c = q.at([0.0, 0.0, z]);
                        solids.push([c[0], c[2], 2.9, hz, q.yaw, c[1] + y, c[1] + 6.0]);
                    }
                }
            }
            world.furnish(site, &solids);
        }
    }

    fn open_room(&mut self, h: usize, v: &Venue) {
        let house = &v.houses[h];
        let most = if self.mobile { 8 } else { 13 };
        let mut r = Room::new(h as u32, 0, house.plan(), most);
        let hour = hour_in(house.what, self.hour);
        let inside: Vec<usize> = (0..self.people.len()).filter(|&k| self.people[k].at == At::House(h)).collect();
        let (staff, guests) = if house.what.hours().is_some() { r.missing(hour) } else { (0, 2 + (house.seed * 100.0) as usize % 3) };
        // Whoever is missing has been here all along
        let mut spare = (0..self.people.len()).filter(|&k| matches!(self.people[k].at, At::Gone | At::House(_)) && !inside.contains(&k) && self.rooms.iter().all(|r| self.people[k].at != At::House(r.0))).collect::<Vec<_>>();
        spare.truncate((staff + guests).saturating_sub(inside.len()));
        let all: Vec<usize> = inside.into_iter().chain(spare).collect();
        for (n, &k) in all.iter().enumerate() {
            let q = &mut self.people[k];
            (q.at, q.p, q.staff, q.wait) = (At::House(h), house.p, n < staff, 0.0);
            q.until = q.until.max(self.t + 20.0);
        }
        let people = &self.people;
        r.fill(all.iter().map(|&k| (k as u32, if people[k].staff { uniform(house.what, people[k].look) } else { people[k].look }, people[k].staff)), hour, self.t);
        self.rooms.push((h, r));
    }

    fn run_room(&mut self, i: usize, dt: f64, v: &Venue, eye: P3, player: Option<P3>) {
        let h = self.rooms[i].0;
        let house = &v.houses[h];
        let hour = hour_in(house.what, self.hour);
        let feet = player.filter(|p| house.holds(*p, 0.5)).map(|p| house.inside(p));
        let t = self.t;
        self.rooms[i].1.step(dt, t, hour, feet);
        if let Some(&id) = self.rooms[i].1.ready.first() {
            // One at a time through the door
            let k = id as usize;
            let door = house.outside([0.0, 0.0, house.hd]);
            let busy = self.people.iter().any(|q| q.at == At::Walk && dist(q.p, door) < 1.2);
            let g = if busy { Goal::Stroll } else { self.wish(k, v) };
            if !self.send(k, g, v) {
                self.rooms[i].1.stay(id, t - 13.0);
            }
        }
        // Whom does the place want?
        if house.what.hours().is_some() && house.node != NONE {
            let coming = self.people.iter().filter(|q| matches!(q.goal, Goal::House(x, _) if x == h)).count();
            if let Some(staff) = self.rooms[i].1.calls(coming, hour, t) {
                let near = (0..self.people.len()).filter(|&k| matches!(self.people[k].at, At::Perch(b) if v.perches[b].pose != Pose::Serve) && dist(self.people[k].p, house.p) < 90.0 && dist(self.people[k].p, eye) > 5.0);
                if let Some(k) = near.min_by(|&a, &b| dist(self.people[a].p, house.p).total_cmp(&dist(self.people[b].p, house.p))) {
                    self.send(k, Goal::House(h, staff), v);
                }
            }
        }
    }

    /// The ship at `b` opens its ramp in so many seconds: those in the waiting room set out in time for it.
    fn call(&mut self, b: usize, opens: f64, v: &Venue) {
        let q = &v.berths[b];
        let mut go: Vec<(f64, usize)> = Vec::new();
        for k in 0..self.people.len() {
            let me = &self.people[k];
            let At::Perch(p) = me.at else { continue };
            if !v.perches[p].gate || v.perches[p].pose == Pose::Serve || me.call.is_some() || dist(me.p, q.p) > 110.0 {
                continue;
            }
            let Some(way) = self.route(v, v.perches[p].node, q.node) else { continue };
            let l: f64 = way.windows(2).map(|w| if w[1].jump { 5.0 } else { dist(w[0].p, w[1].p) }).sum();
            let need = (l + 3.0) / me.pace;
            if need < opens + 44.0 {
                go.push((need, k));
            }
        }
        go.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (i, (need, k)) in go.into_iter().take(9).enumerate() {
            // After those who get off
            let me = &mut self.people[k];
            (me.call, me.until) = (Some(b), self.t + (opens + 14.0 + 1.6 * i as f64 - need).max(0.4 * i as f64));
        }
    }

    /// Passengers get off, and others are called aboard.
    fn ships(&mut self, s: &Structure, v: &Venue, eye: P3) {
        for (b, q) in v.berths.iter().enumerate() {
            if dist(q.p, eye) > 240.0 || q.node == NONE {
                continue;
            }
            let l = liner(s, b, q, self.t);
            self.open[b] = l.is_some_and(|l| l.open.is_some_and(|o| o.1 > 5.0));
            let (call, opens) = next_call(s, b, self.t);
            if self.landed[b].1 != call && opens < 62.0 {
                self.landed[b].1 = call;
                self.call(b, opens, v);
            }
            let Some((l, (since, left))) = l.and_then(|l| l.open.map(|o| (l, o))) else { continue };
            if self.landed[b].0 != l.call && since < 8.0 {
                self.landed[b].0 = l.call;
                let n = if self.mobile { 4 } else { 7 };
                let mut off: Vec<usize> = (0..self.people.len()).filter(|&k| self.people[k].at == At::Gone || dist(self.people[k].p, eye) > 150.0 && !self.people[k].staff && self.people[k].wait <= 0.0).collect();
                off.sort_by(|&a, &b| dist(self.people[b].p, eye).total_cmp(&dist(self.people[a].p, eye)));
                for (i, k) in off.into_iter().take(n).enumerate() {
                    self.free(k);
                    self.people[k].at = At::Walk;
                    self.people[k].p = v.nodes[q.node as usize].p;
                    let g = self.wish(k, v);
                    if !self.send(k, g, v) {
                        self.people[k].path.clear();
                        self.people[k].at = At::Gone;
                        continue;
                    }
                    let open = v.nodes[q.node as usize].open;
                    let pt = |p: P3| Pt { p, wide: false, open, jump: false };
                    let me = &mut self.people[k];
                    let mut path = vec![pt(q.at([if i % 2 == 0 { 1.5 } else { -1.5 }, RAMP.2, -0.95])), pt(q.at([0.0, RAMP.2, -0.95])), pt(q.at([0.0, RAMP.2, -RAMP.1])), pt(q.at([0.0, 0.0, -RAMP.0]))];
                    path.append(&mut me.path);
                    (me.p, me.path, me.i, me.wait, me.aside, me.staff) = (path[0].p, path, 0, 0.3 + 1.7 * i as f64, (0.0, 0.0), false);
                    me.dir = q.at([0.0, 0.0, -1.0]).iter().zip(q.p).step_by(2).map(|(a, b)| a - b).fold((0.0, 0.0), |d, x| (d.1, x));
                }
            }
            // Too late: back to the waiting room
            if left < 1.5 {
                for k in 0..self.people.len() {
                    let me = &self.people[k];
                    if me.at == At::Walk && me.goal == Goal::Ship(b) && dist(me.p, q.p) > RAMP.0 {
                        let g = self.wish(k, v);
                        if !self.send(k, g, v) {
                            let me = &mut self.people[k];
                            (me.goal, me.until) = (Goal::Stroll, self.t + 1.0);
                            me.path.clear();
                        }
                    }
                }
            }
        }
    }

    /// The berth whose open ramp the player stands at: where it leads to.
    pub fn ramp_near(&self, feet: DVec3, moon: DVec3) -> Option<(usize, usize)> {
        let (s, g, site) = (self.structure()?, self.geo.as_ref()?, self.site?);
        let l = s.to_local(feet.sub(s.center_abs(moon)));
        let p = [l.x, l.y, l.z];
        g.venue.berths.iter().enumerate().find(|(b, q)| {
            dist(q.at([0.0, 0.5, -RAMP.0]), p) < 4.6 && liner(s, *b, q, self.t).is_some_and(|l| l.open.is_some())
        }).map(|(b, _)| (site, b))
    }

    /// Lift in front of the player: its stops from the top down, and which of them this is.
    pub fn lift_near(&self, feet: DVec3, moon: DVec3) -> Option<(Vec<usize>, usize)> {
        let (s, g) = (self.structure()?, self.geo.as_ref()?);
        let l = s.to_local(feet.sub(s.center_abs(moon)));
        let v = &g.venue;
        let here = v.stops.iter().position(|q| (q.p[0] - l.x).hypot(q.p[2] - l.z) < 1.9 && (q.p[1] - l.y).abs() < 1.6)?;
        let mut all: Vec<usize> = (0..v.stops.len()).filter(|&i| v.stops[i].lift == v.stops[here].lift && v.stops[i].node != NONE).collect();
        all.sort_by(|&a, &b| v.stops[b].p[1].total_cmp(&v.stops[a].p[1]));
        all.dedup_by(|a, b| (v.stops[*a].p[1] - v.stops[*b].p[1]).abs() < 1.0 && *a != here && *b != here);
        let at = all.iter().position(|&i| i == here)?;
        (all.len() > 1).then_some((all, at))
    }

    pub fn lift_floors(&self, feet: DVec3, moon: DVec3) -> Option<Vec<String>> {
        let (all, at) = self.lift_near(feet, moon)?;
        let under = self.structure()?.kind == StructureKind::MoonCity;
        let n = all.len();
        let name = |k: usize| if under { if k == 0 { "地表".to_string() } else { format!("地下 第{k}層") } } else { format!("{}階", n - k) };
        Some((0..n).map(|k| if k == at { format!("*{}", name(k)) } else { name(k) }).collect())
    }

    /// Out of the lift on another floor: where one stands, and the way one looks.
    pub fn lift_exit(&self, feet: DVec3, moon: DVec3, floor: usize) -> Option<(DVec3, DVec3)> {
        let (all, _) = self.lift_near(feet, moon)?;
        let (s, g) = (self.structure()?, self.geo.as_ref()?);
        let q = &g.venue.stops[*all.get(floor)?];
        let n = g.venue.nodes[q.node as usize].p;
        let look = s.to_world(DVec3::new(n[0] - q.p[0], 0.0, n[2] - q.p[2])).normalize();
        Some((s.center_abs(moon).add(s.to_world(DVec3::new(q.p[0], q.p[1] + 0.05, q.p[2]))), look))
    }

    /// Out of the way of somebody: how far, and in which direction.
    pub fn push_out(&self, feet: DVec3, moon: DVec3, r: f64) -> Option<(DVec3, DVec3)> {
        let (s, g) = (self.structure()?, self.geo.as_ref()?);
        let l = s.to_local(feet.sub(s.center_abs(moon)));
        let mut out: Option<(DVec3, DVec3)> = None;
        let folk = self.rooms.iter().flat_map(|(h, room)| {
            let house = &g.venue.houses[*h];
            room.folk.iter().map(move |f| house.outside([f.p[0] + f.aside.0, f.p[1], f.p[2] + f.aside.1]))
        });
        let about = self.people.iter().filter(|q| q.wait <= 0.0 && matches!(q.at, At::Walk | At::Perch(_))).map(|q| [q.p[0] + q.aside.0, q.p[1], q.p[2] + q.aside.1]);
        for p in about.chain(folk) {
            let (x, z) = (l.x - p[0], l.z - p[2]);
            let d = x.hypot(z);
            if d < r + 0.2 && d > 1e-3 && (p[1] - l.y).abs() < 1.6 {
                let n = s.to_world(DVec3::new(x / d, 0.0, z / d));
                let push = n.scale(r + 0.2 - d);
                out = Some(out.map_or((push, n), |o| (o.0.add(push), n)));
            }
        }
        out
    }

    /// Rooms with furniture in them, and the house of each.
    pub fn furnished(&self) -> impl Iterator<Item = (usize, &House, &Room)> {
        self.rooms.iter().filter_map(|(h, r)| self.geo.as_ref().map(|g| (*h, &g.venue.houses[*h], r)))
    }

    /// Is this place in a lit room, or under the roof of a station?
    fn lit(&self, s: &Structure, v: &Venue, p: P3) -> bool {
        match s.kind {
            StructureKind::Terminal | StructureKind::Station => true,
            StructureKind::Spaceport => p[0].abs() < 18.0 && (p[2] + 24.0).abs() < 13.0 || v.houses.iter().any(|h| h.holds(p, 0.0)),
            StructureKind::MoonCity | StructureKind::Ruin => true,
        }
    }

    pub fn indoors(&self, feet: DVec3, moon: DVec3) -> bool {
        let (Some(s), Some(g)) = (self.structure(), self.geo.as_ref()) else { return false };
        let l = s.to_local(feet.sub(s.center_abs(moon)));
        l.len() < s.radius && match s.kind {
            StructureKind::MoonCity => !self.vacuum(feet, moon),
            _ => self.lit(s, &g.venue, [l.x, l.y, l.z]),
        }
    }

    /// Does one need a suit here?
    pub fn vacuum(&self, feet: DVec3, moon: DVec3) -> bool {
        let (Some(s), Some(g)) = (self.structure(), self.geo.as_ref()) else { return true };
        if s.kind != StructureKind::MoonCity {
            return false;
        }
        let l = s.to_local(feet.sub(s.center_abs(moon)));
        let p = [l.x, l.y, l.z];
        !g.airy(p) && !g.venue.houses.iter().any(|h| h.holds(p, 0.1))
    }

    pub fn emit(&self, eye: DVec3, view: DVec3, origin: DVec3, moon: DVec3, out: &mut [Vec<f32>; NUM_ACTOR_KINDS]) {
        let (Some(s), Some(g)) = (self.structure(), self.geo.as_ref()) else { return };
        let v = &g.venue;
        let c = s.center_abs(moon);
        let up = s.axes().1;
        let e = s.to_local(eye.sub(c));
        let e = [e.x, e.y, e.z];
        let world = |p: P3| c.add(s.to_world(DVec3::new(p[0], p[1], p[2])));
        let seen = SEEN + wider(v);
        let ahead = |d: (f64, f64)| s.to_world(DVec3::new(d.0, 0.0, d.1));
        let mut person = |p: P3, dir: (f64, f64), pitch: f64, look: &Look, phase: f64, pose: f32, extra: f32| {
            let w = world(p);
            let to = w.sub(eye);
            let d = to.len();
            // Nobody right in front of the camera
            let below = -to.dot(up);
            if (0.0..2.1).contains(&below) && d * d - below * below < 0.8 {
                return;
            }
            if d > seen || d > 9.0 && to.dot(view) < d * 0.2 {
                return;
            }
            let f = ahead(dir);
            let (f, u) = if pitch == 0.0 { (f, up) } else { (up.scale(pitch.signum()), f.neg()) };
            push_actor_instance_full(&mut out[ActorKind::Pedestrian as usize], w.sub(origin), look.height, f, phase as f32, u, look.code + extra, look.top, pose);
        };
        let moon_town = s.kind == StructureKind::MoonCity;
        for (k, q) in self.people.iter().enumerate() {
            if q.wait > 0.0 || matches!(q.at, At::Gone | At::House(_)) {
                continue;
            }
            let mut p = [q.p[0] + q.aside.0, q.p[1], q.p[2] + q.aside.1];
            if dist(p, e) > seen {
                continue;
            }
            let suit = moon_town && !g.airy(p) && !v.houses.iter().any(|h| h.holds(p, 0.0));
            let extra = if suit { SUIT } else if self.lit(s, v, p) { INDOORS } else { 0.0 };
            let tall = q.look.height as f64;
            let pose = match q.at {
                At::Perch(b) => match v.perches[b].pose {
                    Pose::Sit => {
                        p[1] += 0.48 - 0.78 * tall;
                        2.0
                    }
                    Pose::Stand => -1.0,
                    Pose::Browse => 6.0,
                    Pose::Serve => 5.0,
                },
                _ if q.path.is_empty() || q.stuck > 0.25 => -1.0,
                _ => 0.0,
            };
            person(p, q.dir, 0.0, &q.look, (k % 63) as f64 * 0.1, pose, extra);
        }
        for (h, r) in &self.rooms {
            let house = &v.houses[*h];
            for f in &r.folk {
                let mut p = house.outside([f.p[0] + f.aside.0, f.p[1], f.p[2] + f.aside.1]);
                let act = r.act(f);
                let tall = f.dress.height as f64;
                let (mut pitch, mut pose, mut dir) = (0.0, 0.0, house.turn(f.dir));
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
                        p[1] += 0.52 - 0.78 * tall;
                    } else if act == Act::Sleep {
                        p[1] += 0.68;
                        pitch = 1.0;
                        dir = house.turn((0.0, 1.0));
                    }
                }
                let (dir, pitch) = if pitch != 0.0 { (dir, 1.0) } else { (dir, 0.0) };
                person(p, dir, pitch, &f.dress, f.dress.code.rem_euclid(628.0) as f64 * 0.01, pose, INDOORS);
            }
        }
        // Liners
        const LIVERY: [[f32; 3]; 5] = [[0.10, 0.34, 0.62], [0.72, 0.18, 0.12], [0.10, 0.48, 0.42], [0.86, 0.56, 0.12], [0.36, 0.22, 0.56]];
        let reach = if self.mobile { 1400.0 } else { 3200.0 };
        for (b, q) in v.berths.iter().enumerate() {
            let Some(l) = liner(s, b, q, self.t) else { continue };
            let w = world([l.p[0], l.p[1] + LINER_Y, l.p[2]]);
            if w.dist(eye) > reach || l.scale < 0.02 {
                continue;
            }
            let pack = (l.ramp * 100.0).round() + 128.0 * (l.legs * 100.0).round();
            push_actor_instance_full(
                &mut out[ActorKind::Liner as usize], w.sub(origin), l.scale as f32, ahead((-l.yaw.sin(), l.yaw.cos())), l.glow as f32, up,
                // Under the lamps of the pad
                if dist(l.p, q.p) < 90.0 { -8.0 } else { 0.0 },
                LIVERY[(s.seed as usize + b) % 5], pack as f32,
            );
        }
        // Small craft on their rounds
        let n = if s.kind == StructureKind::Spaceport { 2 } else if self.mobile { 4 } else { 8 };
        for i in 0..n {
            let h = |k: i32| hash3a(i, k, 421, s.seed);
            let (r, y) = match s.kind {
                StructureKind::Spaceport => (420.0 + 200.0 * h(1), 130.0 + 90.0 * h(2)),
                StructureKind::MoonCity => (s.flat * (0.35 + 0.6 * h(1)), 210.0 + 260.0 * h(2)),
                _ => (s.radius * (1.04 + 0.35 * h(1)), s.radius * 0.7 * (h(2) - 0.5)),
            };
            let turn = if h(3) < 0.5 { 1.0 } else { -1.0 };
            let a = h(4) * TAU + turn * self.t * (38.0 + 40.0 * h(5)) / r;
            let tilt = 0.12 * (a * 2.0 + h(6) * 6.0).sin();
            let p = [r * a.sin(), y + r * tilt * 0.5, r * a.cos()];
            let w = world(p);
            if w.dist(eye) > reach {
                continue;
            }
            let f = ahead((turn * a.cos(), -turn * a.sin()));
            let bank = up.add(ahead((-a.sin(), -a.cos())).scale(0.28)).normalize();
            let f = f.sub(bank.scale(f.dot(bank))).normalize();
            push_actor_instance_full(&mut out[ActorKind::PlayerSpaceship as usize], w.sub(origin), 1.0, f, 0.8, bank, 0.0, LIVERY[i as usize % 5], 0.0);
        }
    }

    /// People that can be seen, those in rooms, liners standing: for tests and tuning.
    pub fn census(&self) -> (usize, usize, usize, usize) {
        let walking = self.people.iter().filter(|q| q.at == At::Walk && q.wait <= 0.0).count();
        let sitting = self.people.iter().filter(|q| matches!(q.at, At::Perch(_))).count();
        (walking, sitting, self.rooms.iter().map(|r| r.1.folk.len()).sum(), self.down.count_ones() as usize)
    }
}

/// The places keep their hours, but somewhere on board it is always the right time for them.
fn hour_in(what: crate::interior::Facility, hour: f64) -> f64 {
    what.hours().map_or(hour, |(a, b)| hour.clamp(a + 0.6, (b - 0.6).min(22.0)))
}

fn turn(d: &mut (f64, f64), to: (f64, f64), a: f64) {
    let a = a.min(1.0);
    let (x, z) = (d.0 + (to.0 - d.0) * a, d.1 + (to.1 - d.1) * a);
    let n = x.hypot(z);
    *d = if n > 0.05 { (x / n, z / n) } else { (to.1, -to.0) };
}

/// Where a passenger gets off at time `t`, next to a ship that has just come if there is one (else at berth `b`), in the coordinates of the structure, and the way they look.
pub fn arrival(s: &Structure, g: &StructureGeo, b: usize, t: f64) -> Option<(P3, DVec3)> {
    let l = &g.venue.berths;
    let come = l.iter().enumerate().filter(|(i, q)| liner(s, *i, q, t).is_some_and(|l| l.open.is_some_and(|o| o.1 > 12.0)));
    let q = come.map(|e| e.1).next().or(l.get(b)).or(l.first())?;
    let (a, z) = (q.at([0.0, 0.0, -RAMP_LINE - 0.5]), q.at([0.0, 0.0, -RAMP_LINE - 5.0]));
    Some((a, DVec3::new(z[0] - a[0], 0.0, z[2] - a[2]).normalize()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The ships come and go without a jump, and not through each other.
    #[test]
    fn liners_keep_to_the_timetable() {
        let list = all_structures();
        for i in [0, 2, 26, 27, 40, list.len() - 1] {
            let s = &list[i];
            let g = s.build();
            let mut last: Vec<Option<Liner>> = vec![None; g.venue.berths.len()];
            let mut calls = 0;
            for k in 0..6000 {
                let t = k as f64 * 0.1;
                for (b, q) in g.venue.berths.iter().enumerate() {
                    let l = liner(s, b, q, t);
                    if let (Some(a), Some(c)) = (&last[b], &l) {
                        let d = dist(a.p, c.p);
                        assert!(d < 40.0 && (a.ramp - c.ramp).abs() < 0.08, "{}: {d:.1} m in 0.1 s", s.label());
                        calls += (c.down && !a.down) as i32;
                        assert!(c.open.is_none() || c.down && c.ramp > 0.9);
                    } else if let Some(c) = l.as_ref().or(last[b].as_ref()) {
                        assert!(k == 0 || c.scale < 0.2, "{}: appears at {:?}", s.label(), c.p);
                    }
                    last[b] = l;
                }
                for a in 0..last.len() {
                    for b in a + 1..last.len() {
                        if let (Some(p), Some(q)) = (&last[a], &last[b]) {
                            assert!(dist(p.p, q.p) > 11.0 || p.scale.min(q.scale) < 0.3, "{}: ships {a} and {b} meet at {t:.0} s: {:?}", s.label(), p.p);
                        }
                    }
                }
                let (d, n) = (destination(i, k % 6), list.len());
                assert!(d < n && d != i);
            }
            assert!(calls >= 2 * g.venue.berths.len() as i32, "{calls}");
        }
    }

    /// A few minutes in every kind of place: people keep to the ways, on the ground, out of the walls, and always move.
    #[test]
    fn a_while_in_space() {
        let list = all_structures();
        let mut kinds: Vec<_> = Vec::new();
        for (i, s) in list.iter().enumerate() {
            if kinds.contains(&s.form) {
                continue;
            }
            kinds.push(s.form);
            let world = StructureWorld::default();
            world.expect(i);
            let g = world.geo(i).unwrap();
            let at = |p: P3| s.center.add(s.to_world(DVec3::new(p[0], p[1], p[2])));
            // Next to a shop
            let h = g.venue.houses.iter().filter(|h| h.node != NONE).min_by(|a, b| dist(a.p, g.venue.berths[0].p).total_cmp(&dist(b.p, g.venue.berths[0].p))).unwrap();
            let eye = at(h.outside([0.0, 1.7, h.hd + 6.0]));
            let mut life = SpaceLife::new(false);
            let (mut seen, mut most, mut moved, mut boarded) = (0, 0.0f64, 0.0, 0);
            let mut last: Vec<(At, P3, f64)> = Vec::new();
            let t0 = std::time::Instant::now();
            let steps = 60 * 200;
            let (mut meet, mut looks) = (0, 0);
            for k in 0..steps {
                life.step(&world, eye, s.to_world(DVec3::new(0.0, 0.0, 1.0)), DVec3::ZERO, k as f64 / 60.0, None);
                for (j, q) in life.people.iter().enumerate() {
                    if q.wait > 0.0 {
                        continue;
                    }
                    if let Some((a, p, w)) = last.get(j).filter(|l| l.0 == At::Walk && q.at == At::Walk && l.2 <= 0.0 && dist(q.p, s_local(s, eye)) < 160.0) {
                        let _ = (a, w);
                        let d = dist(*p, q.p);
                        moved += d;
                        most = most.max(if d < 5.0 { d } else { 0.0 });
                    }
                    boarded += (q.at == At::Gone && last.get(j).is_some_and(|l| l.0 == At::Walk)) as i32;
                    if k % 30 == 0 && q.at == At::Walk && k > 60 {
                        let p = [q.p[0] + q.aside.0, q.p[1], q.p[2] + q.aside.1];
                        looks += 1;
                        let ramp = g.venue.berths.iter().any(|b| dist(b.p, p) < 9.0);
                        let l = DVec3::new(p[0], p[1] + 0.95, p[2]);
                        if !ramp && !g.venue.houses.iter().any(|h| h.holds(p, 0.6)) {
                            assert!(g.push_out(l, 0.12, false).is_none(), "{}: {j} is in a wall at {p:.1?} (aside {:.2?})", s.label(), q.aside);
                            let y = g.ground(p);
                            assert!(y.is_some_and(|y| (y - p[1]).abs() < 0.4), "{}: {j} at {p:.1?}, ground {y:.1?}", s.label());
                        }
                        meet += life.people.iter().enumerate().filter(|(i, o)| *i > j && o.wait <= 0.0 && o.at == At::Walk && dist([o.p[0] + o.aside.0, o.p[1], o.p[2] + o.aside.1], p) < 0.28).count();
                    }
                }
                last = life.people.iter().map(|q| (q.at, q.p, q.wait)).collect();
                seen += life.census().0;
            }
            let ms = t0.elapsed().as_secs_f64() * 1e3 / steps as f64;
            let c = life.census();
            println!(
                "SPACE LIFE {}: {} people, now {c:?}, on average {} walking, {:.1} m a step at most, {boarded} left, {meet} of {looks} overlap, {ms:.3} ms a step",
                s.label(), life.people.len(), seen / steps, most
            );
            assert!(life.people.len() >= 40 && seen / steps > 5 && moved > 500.0, "{}: nobody about", s.label());
            assert!(!life.rooms.is_empty() && c.2 > 1, "{}: empty rooms", s.label());
            assert!(most < 0.2 && meet * 50 < looks, "{}: {most} {meet} {looks}", s.label());
        }
    }

    fn s_local(s: &Structure, p: DVec3) -> P3 {
        let l = s.to_local(p.sub(s.center));
        [l.x, l.y, l.z]
    }
}
