//! Automatic flight from wherever the player is to a town, a settlement on the Moon or a space station. It is made of
//! legs that melt into each other: arcs over the Earth or the Moon, on which the height changes by the same factor
//! every moment, and straight lines out of and into the bay of a station.

use crate::bodies::bodies;
use crate::satellites::satellites;
use crate::math::{smoothstep, DQuat, DVec3};
use crate::ruins::{self, RuinId};
use crate::moon::{moon_height, R_MOON};
use crate::settlement::CityHubInfo;
use crate::sights::SIGHTS;
use crate::structures::all_structures;
use crate::terrain::{terrain_height, R_EARTH};

#[derive(Clone, Copy, Debug)]
pub enum Goal {
    Town(CityHubInfo),
    /// Number in [`all_structures`].
    Site(usize),
    /// Number in [`SIGHTS`].
    Sight(usize),
    /// Number in [`bodies`], after them those of the [`satellites`] that have a name.
    Body(usize),
    /// Has to be one that exists, see [`ruins::get`].
    Ruin(RuinId),
}

impl Goal {
    pub fn name(&self) -> String {
        match self {
            Goal::Town(h) => h.name(),
            Goal::Site(i) => all_structures()[*i].label(),
            Goal::Sight(i) => SIGHTS[*i].name.into(),
            Goal::Body(i) => bodies().get(*i).map_or_else(|| satellites()[*i - bodies().len()].name, |b| b.name).into(),
            Goal::Ruin(id) => ruins::get(*id).map_or(String::new(), |r| r.name()),
        }
    }

    fn on_moon(&self) -> bool {
        match self {
            Goal::Site(i) => all_structures()[*i].on_moon,
            Goal::Ruin(id) => id.moon,
            Goal::Town(_) | Goal::Sight(_) | Goal::Body(_) => false,
        }
    }
}

const LEGS: usize = 64;

/// Below this height one has an hour of the day; farther up the sun is just somewhere.
pub const LOCAL_HOUR_M: f64 = 100_000.0;

fn radius(moon: bool) -> f64 {
    if moon { R_MOON } else { R_EARTH }
}

fn ground(moon: bool, d: DVec3) -> f64 {
    if moon { moon_height(d.x, d.y, d.z, 0.0) } else { terrain_height(d.x, d.y, d.z, 0.0).max(0.0) }
}

fn look(fwd: DVec3, up: DVec3) -> DQuat {
    let f = fwd.normalize();
    let mut r = f.cross(up);
    if r.len_sq() < 1e-9 {
        r = f.cross(if f.y.abs() < 0.9 { DVec3::Y } else { DVec3::X });
    }
    let r = r.normalize();
    DQuat::from_basis(r, r.cross(f).normalize(), f.neg())
}

/// From 0 to 1, gently off the mark but still under way at the end.
fn launch(x: f64) -> f64 {
    let x2 = x.clamp(0.0, 1.0).powi(2);
    x2 * (1.5 - 0.5 * x2)
}

/// Around the Earth or the Moon, from one direction and height to another.
#[derive(Clone, Copy, Debug)]
struct Arc {
    moon: bool,
    from: DVec3,
    axis: DVec3,
    /// Angle to cover around `axis`.
    ang: f64,
    /// Ground at both ends, and heights above it there and in between.
    g0: f64,
    g1: f64,
    h0: f64,
    h1: f64,
    peak: f64,
    /// One end is where another leg takes over at full speed.
    through: bool,
    /// When the highest point is reached, 0..1.
    top: f64,
    /// Share of the way covered at every `1 / LEGS` of the time.
    way: [f64; LEGS + 1],
}

impl Arc {
    /// `a` and `b` are relative to the centre of the body. With `through` one end is far out in space, on the way from
    /// or to the other body, and there is no need to climb first.
    fn new(moon: bool, a: DVec3, b: DVec3, through: bool) -> Arc {
        let (from, to, r) = (a.normalize(), b.normalize(), radius(moon));
        let (g0, g1) = (ground(moon, from), ground(moon, to));
        let mut axis = from.cross(to);
        if axis.len() < 1e-9 {
            axis = from.cross(if from.y.abs() < 0.9 { DVec3::Y } else { DVec3::X });
        }
        let ang = from.cross(to).len().atan2(from.dot(to));
        let (h0, h1) = ((a.len() - r - g0).max(1.0), (b.len() - r - g1).max(1.0));
        let (steep, most) = if moon || h0.max(h1) > 2e4 { (0.6, 0.8) } else { (0.28, 0.235) };
        let climb = if through { 0.0 } else { (ang * r * steep).clamp(700.0, most * r).max(h1 + if h1 < 2e4 { 500.0 } else { 0.0 }) };
        let peak = climb.max(h0).max(h1);
        let mut arc = Arc { moon, from, axis: axis.normalize(), ang, g0, g1, h0, h1, peak, through, top: 0.5, way: [0.0; LEGS + 1] };
        let (up, down) = arc.folds();
        if up + down > 1e-6 {
            arc.top = up / (up + down);
        }
        // The higher the faster: the ground always seems to pass at about the same pace
        const FINE: usize = 16;
        for i in 0..LEGS {
            let part: f64 = (0..FINE).map(|k| arc.pace((i as f64 + (k as f64 + 0.5) / FINE as f64) / LEGS as f64)).sum();
            arc.way[i + 1] = arc.way[i] + part / (FINE * LEGS) as f64;
        }
        arc
    }

    /// By how many times e the height grows, and shrinks again.
    fn folds(&self) -> (f64, f64) {
        let f = |h: f64| ((self.peak + 150.0) / (h + 150.0)).ln();
        (f(self.h0), f(self.h1))
    }

    /// Height above the ground at the ends, before any mountain. It changes by the same factor every moment, which looks
    /// steady from the ground up to orbit and beyond.
    fn height(&self, u: f64) -> f64 {
        let m = self.top;
        let rising = u < m;
        let end = if rising { self.h0 } else { self.h1 } + 150.0;
        let v = if self.through {
            if rising { launch(u / m.max(1e-9)) } else { launch((1.0 - u) / (1.0 - m).max(1e-9)) }
        } else if rising { smoothstep(0.0, (m * 0.94).max(1e-9), u) } else { 1.0 - smoothstep(m + 0.06 * (1.0 - m), 1.0 + 1e-9, u) };
        (end.ln() + ((self.peak + 150.0).ln() - end.ln()) * v).exp() - 150.0
    }

    /// Speed over ground, and next to none between the houses or where the arc ends in space.
    fn pace(&self, u: f64) -> f64 {
        let h = self.height(u).max(0.0);
        let mut v = h * h / (h + 500.0);
        // Get going, and stop, before the height has changed much
        let (a, b) = self.folds();
        let ease = (1.2 / (a + b + 1e-9)).clamp(0.06, 0.3);
        if self.h0 > 2e4 {
            v *= smoothstep(0.0, ease, u);
        }
        if self.h1 > 2e4 {
            v *= 1.0 - smoothstep(1.0 - ease, 1.0, u);
        }
        v
    }

    fn share(&self, u: f64) -> f64 {
        let i = ((u * LEGS as f64) as usize).min(LEGS - 1);
        let x = u * LEGS as f64 - i as f64;
        let (a, b) = (self.way[i], self.way[i + 1]);
        let slope = |i: usize| self.pace(i as f64 / LEGS as f64) / LEGS as f64;
        let (x2, x3) = (x * x, x * x * x);
        let y = a * (2.0 * x3 - 3.0 * x2 + 1.0) + slope(i) * (x3 - 2.0 * x2 + x) + b * (3.0 * x2 - 2.0 * x3) + slope(i + 1) * (x3 - x2);
        y / self.way[LEGS].max(1e-12)
    }

    /// Place relative to the centre of the body.
    fn at(&self, u: f64) -> DVec3 {
        let dir = DQuat::from_axis_angle(self.axis, self.ang * self.share(u)).rotate_vec(self.from).normalize();
        let h = self.height(u) + self.g0 + (self.g1 - self.g0) * smoothstep(0.2, 0.8, u);
        if h > 40_000.0 {
            return dir.scale(radius(self.moon) + h);
        }
        // Never through a mountain
        // and by the end no higher above the ground than where one stops
        let spare = 90.0 + ((self.h1 * 0.6).min(90.0) - 90.0) * smoothstep(0.45, 0.97, u);
        let floor = ground(self.moon, dir) + spare * smoothstep(0.0, 0.12, u);
        let w = 40.0;
        let h = if u >= 1.0 {
            self.g1 + self.h1
        } else {
            0.5 * (h + floor + ((h - floor).powi(2) + w * w * smoothstep(0.0, 0.1, u) * (1.0 - smoothstep(0.9, 1.0, u))).sqrt())
        };
        dir.scale(radius(self.moon) + h)
    }

    /// Where one looks on the way, and which way is up.
    fn heading(&self, u: f64, rel: DVec3) -> (DVec3, DVec3) {
        let dir = rel.normalize();
        let high = smoothstep(0.0, 0.32, u) * (1.0 - smoothstep(0.55, 0.92, u));
        let pitch = -(6.0 + 34.0 * high).to_radians();
        (self.axis.cross(dir).normalize().scale(pitch.cos()).add(dir.scale(pitch.sin())), dir)
    }
}

/// Straight from a point beside a station out into space, or the other way.
#[derive(Clone, Copy, Debug)]
struct Line {
    /// Middle of the station, relative to the body it belongs to, and which way is up there.
    centre: DVec3,
    up: DVec3,
    moon: bool,
    /// Point near the station, relative to its centre.
    near: DVec3,
    dir: DVec3,
    far: f64,
    inbound: bool,
}

/// Distances from a station grow by factors from this one on.
const LINE_M: f64 = 160.0;

impl Line {
    fn at(&self, u: f64) -> DVec3 {
        let x = launch(if self.inbound { 1.0 - u } else { u });
        let d = LINE_M * (((self.far + LINE_M) / LINE_M).ln() * x).exp() - LINE_M;
        self.near.add(self.dir.scale(d))
    }

    fn end(&self) -> DVec3 {
        self.near.add(self.dir.scale(self.far))
    }
}

#[derive(Clone, Copy, Debug)]
enum Way {
    Arc(Arc),
    Line(Line),
}

#[derive(Clone, Copy, Debug)]
struct Leg {
    way: Way,
    /// Seconds from the start of the flight. The next leg begins before this one ends.
    t0: f64,
    t1: f64,
}

#[derive(Clone, Debug)]
pub struct Hop {
    pub goal: Goal,
    legs: Vec<Leg>,
    /// See [`arrival`].
    end: (DVec3, DVec3, DVec3),
    quat: DQuat,
    /// Between which times the eyes turn to the goal.
    turn: (f64, f64),
    /// How deep to go down into the sea at the end (m), and for how long.
    dive: (f64, f64),
    /// How deep under the sea it begins.
    sunk: f64,
    /// Direction of the sun at the start and at the end. Without it the hour of the day comes along.
    sun: Option<(DVec3, DVec3)>,
    t: f64,
    pub duration: f64,
    /// Whether the place to go to is built. Until then the flight lingers up high, see `HOLD_MAX_S`.
    pub ready: bool,
    hold: f64,
    rate: f64,
    waited: f64,
}

/// Nobody is kept waiting longer than this.
const HOLD_MAX_S: f64 = 20.0;

/// Time taken to come to rest at the end.
const SETTLE_S: f64 = 4.0;

/// The view at the end of a flight, relative to the centre of the body it is on.
#[derive(Clone, Copy, Debug)]
pub struct Outlook {
    pub moon: bool,
    pub place: DVec3,
    pub fwd: DVec3,
    pub right: DVec3,
    pub up: DVec3,
    pub town: Option<CityHubInfo>,
}

/// How things are at the moment of departure.
pub struct Start {
    pub cam: DVec3,
    pub quat: DQuat,
    pub moon: DVec3,
    pub sun: DVec3,
    /// Hour of the day to find on Earth: height of the sun and its bearing.
    pub sun_elev: f64,
    pub sun_bearing: f64,
}

/// `(place, what one looks at, up there)`, relative to the body the goal belongs to.
fn arrival(goal: &Goal, from: DVec3) -> (DVec3, DVec3, DVec3) {
    match goal {
        Goal::Town(hub) => {
            let c = hub.dir;
            // Come to rest short of the town, on the side one arrives from
            let mut back = from.sub(c.scale(from.dot(c)));
            if back.len() * R_EARTH < 150.0 || from.dot(c) < -0.9999 {
                back = hub.east.add(hub.north).scale(-1.0);
            }
            let short = (hub.radius * 0.75 + 700.0) / R_EARTH;
            let to = c.scale(short.cos()).add(back.normalize().scale(short.sin())).normalize();
            let (base, g1) = (ground(false, c), ground(false, to));
            let h1 = (base - g1 + (80.0 + hub.radius * 0.22).clamp(110.0, 260.0)).max(120.0);
            (to.scale(R_EARTH + g1 + h1), c.scale(R_EARTH + base + (30.0 + hub.radius * 0.1).min(110.0)), to)
        }
        Goal::Sight(i) => {
            // Under water things begin just above the waves
            let (s, d) = (&SIGHTS[*i], SIGHTS[*i].dir());
            let raw = terrain_height(d.x, d.y, d.z, 0.0);
            let place = d.scale(R_EARTH + raw.max(0.0) + if raw < 0.0 && s.realm == 5 { 5.0 } else { s.high });
            (place, place.add(s.view().scale(200.0)), d)
        }
        Goal::Body(i) => bodies().get(*i).map_or_else(|| satellites()[*i - bodies().len()].approach(), |b| b.approach()),
        Goal::Ruin(id) => {
            let r = ruins::get(*id).expect("a ruin that exists");
            let (p, look) = r.approach();
            let up = p.normalize();
            // Down to those in the sea from just above the waves
            let place = if r.sunken { up.scale(R_EARTH + 5.0) } else { p };
            (place, place.add(look.sub(p)), up)
        }
        Goal::Site(i) => {
            let s = &all_structures()[*i];
            let (p, look) = s.approach();
            if s.afloat() && from.sub(s.up).dot(s.fwd) > 0.0 {
                // The bay is open at both ends
                let p = p.add(s.fwd.scale(2.0 * (s.radius + 350.0)));
                return (p, p.sub(look.scale(s.center.dist(p))), s.up);
            }
            (p, p.add(look.scale(s.center.dist(p))), s.up)
        }
    }
}

impl Hop {
    pub fn new(s: &Start, goal: Goal) -> Hop {
        let list = all_structures();
        let on_moon = s.cam.dist(s.moon) < 6.0e7;
        let to_moon = goal.on_moon();
        let centre = |moon: bool| if moon { s.moon } else { DVec3::ZERO };
        let same = on_moon == to_moon;
        let here = s.cam.sub(centre(on_moon));
        // Far out one needs a longer run
        let run = |p: DVec3, moon: bool| ((p.len() - radius(moon)) * 0.12).clamp(4.0e4, 4.0e6);

        let mut ways = Vec::new();
        // Out of a station
        let mut a = here;
        let beside = list.iter().position(|q| q.afloat() && q.on_moon == on_moon && q.center.dist(here) < q.radius + 400.0);
        if let Some(site) = beside {
            let q = &list[site];
            let near = here.sub(q.center);
            let fwd = DQuat::rotate_vec(s.quat, DVec3::new(0.0, 0.0, -1.0));
            let axis = q.fwd.scale(if fwd.dot(q.fwd) < 0.0 { -1.0 } else { 1.0 });
            let along = near.dot(q.fwd);
            let inside = near.sub(q.fwd.scale(along)).len() < 95.0;
            let dir = if inside && (along.abs() < q.bay_half_len + 260.0 || along * axis.dot(q.fwd) > 0.0) {
                axis
            } else {
                near.sub(if inside { DVec3::ZERO } else { q.fwd.scale(along * 0.5) }).normalize()
            };
            let line = Line { centre: q.center, up: q.up, moon: q.on_moon, near, dir, far: run(q.center, on_moon), inbound: false };
            a = q.center.add(line.end());
            ways.push(Way::Line(line));
        }
        // Into a station, or down to a town
        let (place, aim, up) = arrival(&goal, if same { here.normalize() } else { centre(on_moon).sub(centre(to_moon)).normalize() });
        let last = match goal {
            Goal::Site(site) if list[site].afloat() => {
                let q = &list[site];
                Some(Line { centre: q.center, up: q.up, moon: q.on_moon, near: place.sub(q.center), dir: place.sub(aim).normalize(), far: run(q.center, to_moon), inbound: true })
            }
            Goal::Body(i) => {
                let c = aim;
                Some(Line { centre: c, up, moon: false, near: place.sub(c), dir: place.sub(aim).normalize(), far: if i < bodies().len() { 4.0e6 } else { run(c, false).min(4.0e6) }, inbound: true })
            }
            _ => None,
        };
        let b = last.map_or(place, |l| l.centre.add(l.end()));
        if same {
            ways.push(Way::Arc(Arc::new(on_moon, a, b, false)));
        } else {
            // A point between the two worlds
            let (a_abs, b_abs) = (a.add(centre(on_moon)), b.add(centre(to_moon)));
            let earthly = if on_moon { b_abs } else { a_abs };
            let half = if earthly.len() < 1.0e8 { s.moon.scale(0.5) } else { earthly.add(s.moon).scale(0.5) };
            ways.push(Way::Arc(Arc::new(on_moon, a, half.sub(centre(on_moon)), true)));
            ways.push(Way::Arc(Arc::new(to_moon, half.sub(centre(to_moon)), b, true)));
        }
        ways.extend(last.map(Way::Line));

        let mut legs: Vec<Leg> = Vec::new();
        for way in ways {
            let long = match &way {
                Way::Arc(a) if same && beside.is_none() && last.is_none() => 6.0 + 2.2 * (1.0 + a.ang * radius(a.moon) * 1e-3).log10(),
                Way::Arc(a) => 3.0 + 0.62 * (a.folds().0 + a.folds().1) + 1.9 * a.ang,
                Way::Line(l) => 1.8 + 0.62 * ((l.far + LINE_M) / LINE_M).ln(),
            };
            // Short enough not to come much nearer meanwhile
            let t0 = legs.last().map_or(0.0, |l: &Leg| l.t1 - 0.4f64.min(0.3 * long).min(0.3 * (l.t1 - l.t0)));
            legs.push(Leg { way, t0, t1: t0 + long });
        }
        let duration = legs[legs.len() - 1].t1;
        let turn = if legs.len() == 1 { (0.60 * duration, 0.94 * duration) } else {
            // As soon as the ground is left behind
            let first = legs.iter().find(|l| matches!(l.way, Way::Arc(_))).unwrap();
            (first.t0 + 0.40 * (first.t1 - first.t0), first.t0 + 0.95 * (first.t1 - first.t0))
        };
        let ahead = aim.sub(place);
        let level = ahead.sub(up.scale(ahead.dot(up))).normalize();
        let sun = match goal {
            Goal::Site(i) if same && !on_moon && !list[i].afloat() && here.len() < R_EARTH + LOCAL_HOUR_M => None,
            Goal::Town(_) | Goal::Sight(_) | Goal::Ruin(RuinId { moon: false, .. }) if same && here.len() < R_EARTH + LOCAL_HOUR_M => None,
            // Long shadows across the dust
            Goal::Ruin(id) if id.moon => {
                let side = if id.c[0] & 1 == 0 { 1.0 } else { -1.0 };
                Some(up.scale(0.42).add(level.scale(-0.45)).add(level.cross(up).scale(0.80 * side)))
            }
            Goal::Town(_) | Goal::Sight(_) | Goal::Ruin(_) => {
                let east = if up.y.abs() < 0.96 { DVec3::Y } else { DVec3::X }.cross(up).normalize();
                let (el, az) = (s.sun_elev.to_radians(), s.sun_bearing.to_radians());
                Some(up.scale(el.sin()).add(up.cross(east).scale(az.cos()).add(east.scale(az.sin())).scale(el.cos())))
            }
            // Half lit, and the tail of a comet across the view
            Goal::Body(i) => {
                let side = if i % 2 == 0 { 1.0 } else { -1.0 };
                Some(level.scale(-0.45).add(level.cross(up).scale(0.86 * side)).add(up.scale(0.30)))
            }
            // Low light from the side for a town on the Moon, from behind for a station
            Goal::Site(i) => {
                let q = &list[i];
                let side = if q.seed % 2 == 0 { 1.0 } else { -1.0 };
                let (high, back, across) = if !q.afloat() {
                    ((8.0 + 5.0 * (q.seed % 6) as f64).to_radians().tan(), -0.35, 0.94 * side)
                } else {
                    (0.55, -0.62, 0.56 * side)
                };
                Some(up.scale(high).add(level.scale(back)).add(level.cross(up).scale(across)))
            }
        };
        // Where to wait: at the top, before the way down
        let hold = legs.iter().rev().find_map(|l| match &l.way {
            Way::Arc(a) => Some(l.t0 + (a.top + 0.06).clamp(0.2, 0.7) * (l.t1 - l.t0)),
            _ => None,
        }).unwrap_or(duration);
        let dive = match goal {
            Goal::Sight(i) => {
                let deep = if SIGHTS[i].realm == 5 { -terrain_height(up.x, up.y, up.z, 0.0) - SIGHTS[i].high } else { 0.0 };
                if deep > 0.0 { (deep + 5.0, 3.0 + 1.1 * (1.0 + deep / 8.0).ln()) } else { (0.0, 0.0) }
            }
            Goal::Ruin(id) => match ruins::get(id).filter(|r| r.sunken) {
                Some(r) => {
                    let deep = R_EARTH - r.approach().0.len();
                    (deep + 5.0, 3.0 + 1.1 * (1.0 + deep / 8.0).ln())
                }
                None => (0.0, 0.0),
            },
            _ => (0.0, 0.0),
        };
        let sunk = if on_moon { 0.0 } else { (R_EARTH + 1.0 - here.len()).max(0.0) };
        Hop { dive, sunk, ready: true, hold, rate: 1.0, waited: 0.0, goal, legs, end: (place, aim, up), quat: s.quat, turn, sun: sun.map(|e| (s.sun, e.normalize())), t: 0.0, duration }
    }

    /// Sun direction for this moment, unless the hour of the day comes along.
    pub fn sun(&self) -> Option<DVec3> {
        let (a, b) = self.sun?;
        let k = smoothstep(0.22, 0.78, self.t / self.duration);
        let axis = a.cross(b);
        if axis.len() < 1e-6 {
            return Some(if a.dot(b) > 0.0 || k > 0.5 { b } else { a });
        }
        Some(DQuat::from_axis_angle(axis.normalize(), axis.len().atan2(a.dot(b)) * k).rotate_vec(a).normalize())
    }

    /// Next pose of the camera, and whether it has arrived. `cur` is the pose it has now.
    pub fn step(&mut self, dt: f64, cur: DQuat, moon: DVec3) -> (DVec3, DQuat, bool) {
        let wait = !self.ready && self.waited < HOLD_MAX_S;
        let want = if wait { ((self.hold - self.t) / 1.6).clamp(0.04, 1.0) } else { 1.0 };
        self.rate = want.min(self.rate + 0.9 * dt);
        if wait && self.rate < 0.3 {
            self.waited += dt;
        }
        // The last metres go by ever more slowly
        let left = self.duration - self.t;
        let soft = if left > 0.0 { (left / (0.5 * SETTLE_S)).sqrt().clamp(0.05, 1.0) } else { 1.0 };
        self.t += dt * self.rate * soft;
        let t = self.t.min(self.duration);
        let centre = |m: bool| if m { moon } else { DVec3::ZERO };
        let (mut pos, mut ahead, mut up) = (DVec3::ZERO, DVec3::ZERO, DVec3::Y);
        for (i, l) in self.legs.iter().enumerate() {
            if t < l.t0 {
                break;
            }
            let u = ((t - l.t0) / (l.t1 - l.t0)).min(1.0);
            let w = if i == 0 { 1.0 } else { let x = ((t - l.t0) / (self.legs[i - 1].t1 - l.t0)).min(1.0); x * x * x * (x * (x * 6.0 - 15.0) + 10.0) };
            if i + 1 < self.legs.len() && t >= l.t1 {
                continue;
            }
            let (p, f, n) = match &l.way {
                Way::Arc(a) => {
                    let rel = a.at(u);
                    let (f, n) = a.heading(u, rel);
                    (rel.add(centre(a.moon)), f, n)
                }
                Way::Line(k) => {
                    (k.centre.add(centre(k.moon)).add(k.at(u)), if k.inbound { k.dir.neg() } else { k.dir }, k.up)
                }
            };
            (pos, ahead, up) = (pos.scale(1.0 - w).add(p.scale(w)), ahead.scale(1.0 - w).add(f.scale(w)), up.scale(1.0 - w).add(n.scale(w)));
        }
        if self.sunk > 0.0 {
            // Up to the surface first
            pos = pos.sub(pos.normalize().scale(self.sunk * (1.0 - smoothstep(0.0, 2.0 + 0.8 * (1.0 + self.sunk / 8.0).ln(), self.t))));
        }
        let to_moon = self.goal.on_moon();
        let (place, aim, goal_up) = self.end;
        let total = self.duration + self.dive.1;
        if self.t > self.duration && self.dive.1 > 0.0 {
            pos = pos.sub(goal_up.scale(self.dive.0 * smoothstep(self.duration, total, self.t)));
        }
        let level = aim.sub(place);
        let level = level.sub(goal_up.scale(level.dot(goal_up))).normalize();
        // Upright at the end, and well defined when looking straight down from above
        let hint = goal_up.add(level);
        let first = self.legs[0].t1;
        let q = self.quat.slerp(look(ahead, up), smoothstep(0.02 * first, 0.34 * first, t));
        let q = q.slerp(look(aim.add(centre(to_moon)).sub(if self.dive.1 > 0.0 { place } else { pos }), hint), smoothstep(self.turn.0, self.turn.1, t));
        // Without a jerk
        let ang = 2.0 * (cur.x * q.x + cur.y * q.y + cur.z * q.z + cur.w * q.w).abs().min(1.0).acos();
        let step = (ang * (1.0 - (-dt * 9.0).exp())).min(1.8 * dt);
        let q = if ang > 1e-7 { cur.slerp(q, step / ang) } else { q };
        // The eyes come to rest a moment after the feet
        (pos, q, self.t >= total && (ang < 0.006 || self.t > total + 1.0))
    }

    /// What there will be to see, unless that is a station in space.
    pub fn outlook(&self) -> Option<Outlook> {
        let (moon, town) = match self.goal {
            Goal::Town(h) => (false, Some(h)),
            Goal::Site(i) if !all_structures()[i].afloat() => (all_structures()[i].on_moon, None),
            Goal::Site(_) | Goal::Body(_) => return None,
            Goal::Sight(_) => (false, None),
            Goal::Ruin(id) => (id.moon, None),
        };
        let (place, aim, up) = self.end;
        let fwd = aim.sub(place).normalize();
        let right = fwd.cross(up).normalize();
        Some(Outlook { moon, place, fwd, right, up: right.cross(fwd), town })
    }

    pub fn label(&self) -> String {
        if !self.ready && self.rate < 0.5 {
            return format!("{}を準備中", self.goal.name());
        }
        let u = self.t / self.duration;
        let space = matches!(self.goal, Goal::Site(_) | Goal::Body(_));
        let what = if u >= 1.0 && self.dive.1 > 0.0 { "潜水中" } else if u < 0.35 { "上昇中" } else if u < 0.62 { "飛行中" } else if space { "接近中" } else { "降下中" };
        format!("{}へ{what}", self.goal.name())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// While the goal is not built the flight lingers up high, and goes on without a jerk.
    #[test]
    fn waits_for_the_goal() {
        let mut sim = FlightSim::new();
        let t0 = {
            sim.travel(Goal::Town(city_near(30.7, -109.9)));
            ride(&mut sim, "ready")
        };
        for (delay, most) in [(14.0f64, 40.0), (1e9, 60.0)] {
            sim.travel(Goal::Town(city_near(-20.0, 30.0)));
            let (mut t, mut low) = (0.0, f64::MAX);
            while sim.mode == FlightMode::Hop {
                sim.set_hop_ready(t > delay);
                sim.step(1.0 / 60.0, &InputState::default());
                t += 1.0 / 60.0;
                if t > 6.0 && t < delay.min(18.0) {
                    low = low.min(height(&sim));
                }
                assert!(t < most, "still not there after {t} s");
            }
            println!("WAIT {delay}: {t:.1} s, usually {t0:.1}, lowest meanwhile {low:.0} m");
            assert!(low > 3000.0 && sim.arrived);
            sim.travel(Goal::Town(city_near(30.7, -109.9)));
            ride(&mut sim, "back");
        }
    }
    use crate::flight::{FlightMode, FlightSim, InputState};
    use crate::settlement::city_near;

    /// Places close to the ground: gently down to them, also on the very last step, and no jump on taking over.
    #[test]
    fn settles_softly_at_every_sight() {
        let mut sim = FlightSim::new();
        for (i, s) in SIGHTS.iter().enumerate() {
            sim.teleport_earth(s.lat + if i % 2 == 0 { 3.0 } else { -14.0 }, s.lon + 4.0, 400.0, 90.0, -8.0);
            sim.travel(Goal::Sight(i));
            let (mut p, mut v, mut worst) = (sim.cam_abs, DVec3::ZERO, 0.0f64);
            let (mut after, mut steps) = (0, 0);
            while after < 30 {
                sim.step(1.0 / 60.0, &InputState::default());
                let now = sim.cam_abs.sub(p);
                steps += 1;
                // On the way down, not at the start
                if steps > 300 && height(&sim) < s.high + 60.0 {
                    worst = worst.max(now.sub(v).len());
                }
                (p, v) = (sim.cam_abs, now);
                after += (sim.mode == FlightMode::Free) as i32;
            }
            assert!(worst < 0.2, "{}: jolts by {worst:.2} m", s.name);
            assert!(sim.altitude_m < 0.0 || (height(&sim) - s.high).abs() < 5.0, "{} ends at {:.0} m", s.name, height(&sim));
        }
    }

    /// Height above the ground of the nearer body.
    fn height(sim: &FlightSim) -> f64 {
        let m = sim.cam_abs.sub(sim.moon_center);
        let (moon, rel) = if m.len() - R_MOON < sim.cam_abs.len() - R_EARTH { (true, m) } else { (false, sim.cam_abs) };
        rel.len() - radius(moon) - ground(moon, rel.normalize())
    }

    /// Fly to the end. Returns the seconds it took.
    fn ride(sim: &mut FlightSim, what: &str) -> f64 {
        let (mut last, mut fwd, mut n) = (sim.cam_abs.sub(sim.moon_center), sim.cam_fwd(), 0);
        let mut sun = sim.sun_dir();
        let mut pace = 0.0;
        let ends: Vec<usize> = std::iter::once(sim.nearest_structure().0).chain(sim.expected_structure()).collect();
        while sim.mode == FlightMode::Hop {
            sim.step(1.0 / 60.0, &InputState::default());
            n += 1;
            let h = height(sim);
            assert!(h > 1.0, "{what}: under ground at step {n}");
            // Others are only passed by, and at this distance a station is a dot
            let room = ends.iter().map(|&i| all_structures()[i].center_abs(sim.moon_center).dist(sim.cam_abs)).filter(|d| *d < 2.0e5).fold(h, f64::min);
            let turn = sim.cam_fwd().dot(fwd).clamp(-1.0, 1.0).acos().to_degrees();
            assert!(turn < 2.0, "{what}: turned {turn} degrees at step {n}");
            // In the frame of the Moon, which moves a kilometre a second itself
            let gone = sim.cam_abs.sub(sim.moon_center).dist(last);
            assert!(gone < 40.0 + room * 0.25, "{what}: {gone} m with {room} m around, step {n}");
            assert!((gone - pace) < 25.0 + room * 0.035, "{what}: from {pace} to {gone} m a step at {n}, {room} m around");
            assert!(sim.sun_dir().dot(sun) > 0.9985, "{what}: the light jumps at step {n}");
            (last, fwd, sun, pace) = (sim.cam_abs.sub(sim.moon_center), sim.cam_fwd(), sim.sun_dir(), gone);
            assert!(n < 60 * 45, "{what} takes too long");
        }
        assert!(sim.arrived && sim.mode == FlightMode::Free);
        n as f64 / 60.0
    }

    /// To ruins on land, in the sea and on the Moon.
    #[test]
    fn flies_to_the_ruins() {
        let mut sim = FlightSim::new();
        sim.teleport_earth(44.3622, -120.5789, 320.0, 110.0, -8.0);
        let all = |moon: bool, d: DVec3, reach: f64| ruins::cells_around(moon, d, reach).into_iter().filter_map(ruins::get).collect::<Vec<_>>();
        let coast = sim.cam_abs.normalize();
        let deep = DVec3::new(0.3, 0.4, -0.86).normalize();
        let mut goals: Vec<_> = all(false, coast, 60_000.0).into_iter().take(4).collect();
        goals.extend(all(true, deep, 40_000.0).into_iter().take(4));
        let sea = (0..900).map(|i| DVec3::new((i as f64 * 2.4).cos(), i as f64 * 0.0018 - 0.8, (i as f64 * 2.4).sin()).normalize()).filter(|d| (-200.0..-25.0).contains(&terrain_height(d.x, d.y, d.z, 0.0)));
        goals.extend(sea.flat_map(|d| all(false, d, 60_000.0)).filter(|r| r.sunken).take(2));
        println!("GOALS {:?}", goals.iter().map(|r| r.name()).collect::<Vec<_>>());
        assert!(goals.len() >= 9);
        for r in goals.iter().step_by(3).chain(goals.iter().skip(1).step_by(3)).chain(goals.iter().skip(2).step_by(3)) {
            sim.travel(Goal::Ruin(r.id));
            let sunk = sim.altitude_m < 0.0;
            if sunk {
                let was = sim.altitude_m;
                sim.step(1.0 / 60.0, &InputState::default());
                assert!((sim.altitude_m - was).abs() < 1.0, "leaps out of the sea by {:.0} m", sim.altitude_m - was);
            }
            if r.sunken || sunk {
                while sim.mode == FlightMode::Hop {
                    sim.step(1.0 / 60.0, &InputState::default());
                }
            } else {
                ride(&mut sim, &r.name());
            }
            let (p, look) = r.approach();
            let here = sim.cam_abs.sub(if r.id.moon { sim.moon_center } else { DVec3::ZERO });
            assert!(here.dist(p) < 5.0, "{} missed by {:.1}", r.name(), here.dist(p));
            assert!(look.sub(p).normalize().dot(sim.cam_fwd()) > 0.99, "{} looks away", r.name());
        }
    }

    /// Out to the asteroids and comets, from one to another, and back.
    #[test]
    fn flies_to_the_small_bodies() {
        let mut sim = FlightSim::new();
        sim.teleport_earth(30.0, 20.0, 400.0, 90.0, -8.0);
        for i in [0, 3, 6, 5, 1, 7] {
            sim.travel(Goal::Body(i));
            let took = ride(&mut sim, bodies()[i].name);
            let d = sim.cam_abs.dist(bodies()[i].pos) / bodies()[i].radius;
            println!("BODY {}: {took:.1} s, {d:.1} radii away", bodies()[i].name);
            assert!((3.0..8.0).contains(&d));
        }
        for i in 0..crate::satellites::num_named() {
            let s = &satellites()[i];
            sim.travel(Goal::Body(bodies().len() + i));
            let took = ride(&mut sim, s.name);
            let d = sim.cam_abs.dist(s.center) / s.radius;
            println!("SATELLITE {}: {took:.1} s, {d:.1} radii away", s.name);
            assert!((1.0..3.0).contains(&d));
        }
        let city = all_structures().iter().position(|s| s.on_moon).unwrap();
        sim.travel(Goal::Site(city));
        ride(&mut sim, "to the Moon");
        sim.travel(Goal::Body(2));
        ride(&mut sim, "from the Moon");
        sim.travel(Goal::Town(city_near(30.7, -109.9)));
        ride(&mut sim, "home");
    }

    /// Ground, orbit, the way to the Moon, its orbit and its ground: from each to each.
    #[test]
    fn flies_smoothly_between_the_worlds() {
        let list = all_structures();
        let mut stops: Vec<usize> = (0..7).collect();
        for region in [1, 2, 3] {
            stops.extend((0..list.len()).filter(|&i| list[i].region() == region).step_by(3));
        }
        let towns = [city_near(30.7, -109.9), city_near(-20.0, 30.0)];
        let mut sim = FlightSim::new();
        sim.teleport_earth(44.3622, -120.5789, 320.0, 110.0, -8.0);
        let (mut longest, mut k) = (0.0f64, 0);
        for step in [5, 7, 3] {
            for j in 0..stops.len() {
                let i = stops[(j * step + step) % stops.len()];
                let from = list[sim.nearest_structure().0].label();
                sim.travel(Goal::Site(i));
                let took = ride(&mut sim, &format!("{from} -> {}", list[i].label()));
                longest = longest.max(took);
                let (p, look) = list[i].approach();
                let mut there = p.sub(list[i].center);
                let mut look = look;
                if list[i].afloat() && sim.cam_fwd().dot(look) < 0.0 {
                    there = there.sub(list[i].fwd.scale(2.0 * there.dot(list[i].fwd)));
                    look = look.neg();
                }
                let off = sim.cam_abs.dist(list[i].center_abs(sim.moon_center).add(there));
                assert!(off < 5.0, "{} missed by {off}", list[i].label());
                assert!(sim.cam_fwd().dot(look) > 0.998, "{}: looks {:.3} away", list[i].label(), sim.cam_fwd().dot(look));
                assert!(sim.cam_up().dot(list[i].up) > 0.6);
                assert_eq!(sim.on_moon, list[i].on_moon);
                // Every now and then home again, also from inside a bay
                if j % 4 == 1 {
                    if list[i].afloat() {
                        sim.cam_abs = list[i].center_abs(sim.moon_center).add(list[i].up.scale(5.0));
                    }
                    let h = towns[k % 2];
                    k += 1;
                    sim.travel(Goal::Town(h));
                    longest = longest.max(ride(&mut sim, &format!("{} -> {}", list[i].label(), h.name())));
                    assert!(!sim.on_moon && sim.cam_abs.dist(h.dir.scale(R_EARTH)) < h.radius + 2500.0);
                    assert!((sim.sun_dir().dot(sim.local_up()).asin().to_degrees() - sim.sun_elev_deg).abs() < 2.0);
                }
            }
        }
        println!("TRAVEL {} flights, the longest takes {longest:.1} s", stops.len() * 3 + k);
    }

    /// Up, over and down to the next town and to the other side of the globe, without a jolt or a mountain in the way.
    #[test]
    fn flies_smoothly_to_any_town() {
        for (lat, lon) in [(30.7, -109.9), (32.5, 137.7), (44.36, -120.58), (-20.0, 30.0)] {
            let hub = city_near(lat, lon);
            let mut sim = FlightSim::new();
            sim.teleport_earth(44.3622, -120.5789, 320.0, 110.0, -8.0);
            let start = sim.cam_abs;
            let sun = sim.sun_dir().dot(sim.local_up());
            sim.travel(Goal::Town(hub));
            let (mut top, mut n) = (0.0f64, 0);
            let (mut last, mut fwd) = (sim.cam_abs, sim.cam_fwd());
            while sim.mode == FlightMode::Hop {
                sim.step(1.0 / 60.0, &InputState::default());
                n += 1;
                let h = sim.cam_abs.len() - R_EARTH;
                assert!(h > ground(false, sim.cam_abs.normalize()) + 1.0, "under ground at step {n}");
                top = top.max(h);
                let turn = sim.cam_fwd().dot(fwd).clamp(-1.0, 1.0).acos().to_degrees();
                // Straight up first
                if h < ground(false, start.normalize()) + 90.0 && n < 200 {
                    assert!(sim.cam_abs.normalize().dist(start.normalize()) * R_EARTH < 25.0, "drifts away at step {n}");
                }
                assert!(turn < 2.5, "turned {turn} degrees at step {n}");
                // Distances grow with the height one looks from
                let gone = sim.cam_abs.dist(last);
                assert!(gone < 12.0 + h * 0.18, "{gone} m at height {h}, step {n}");
                (last, fwd) = (sim.cam_abs, sim.cam_fwd());
                assert!(n < 60 * 25);
            }
            let to = hub.dir.scale(R_EARTH + ground(false, hub.dir) + 60.0).sub(sim.cam_abs);
            println!("HOP {} {:.1} s, top {:.0} km, ends {:.0} m away", hub.name(), n as f64 / 60.0, top * 1e-3, to.len());
            assert!(sim.mode == FlightMode::Free && to.len() < hub.radius + 1200.0);
            assert!(to.normalize().dot(sim.cam_fwd()) > 0.97);
            assert!((sim.sun_dir().dot(sim.local_up()) - sun).abs() < 0.02, "the time of day changed");
        }
    }
}
