//! The player's vehicles: getting from one into another, calling one, getting in and out, and those left standing around.

use crate::flight::{FlightMode, FlightSim, InputState};
use crate::hull::{bed, Around, SHIP_DEPTH, SUB_DEPTH};
use crate::math::{DQuat, DVec3};
use crate::moon::R_MOON;
use crate::road_net::SurfaceHit;
use crate::terrain::R_EARTH;
use crate::walker::BODY_R;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Craft {
    Buggy,
    Plane,
    Ship,
    Sub,
    Space,
}
use Craft::*;

/// Time to change shape.
const SHIFT_S: f64 = 1.15;
/// Someone this close to a vehicle may get in.
const REACH_M: f64 = 4.5;
/// Farther than this the player walks up to a called vehicle themself.
const FAR_M: f64 = 32.0;
const DOOR_S: f64 = 0.45;

/// Blocks a person cannot walk through but can stand on, `[x0, x1, y0, y1, z0, z1]` from the origin of the vehicle.
type Blocks = &'static [[f64; 6]];

impl Craft {
    pub const ALL: [Craft; 5] = [Buggy, Plane, Ship, Sub, Space];

    pub fn mode(self) -> FlightMode {
        match self {
            Buggy => FlightMode::Buggy,
            Plane => FlightMode::Cruise,
            Ship => FlightMode::Ship,
            Sub => FlightMode::Sub,
            Space => FlightMode::Space,
        }
    }

    pub fn of(mode: FlightMode) -> Option<Craft> {
        Craft::ALL.into_iter().find(|c| c.mode() == mode)
    }

    pub fn name(self) -> &'static str {
        match self {
            Buggy => "車",
            Plane => "飛行機",
            Ship => "船",
            Sub => "潜水艦",
            Space => "宇宙船",
        }
    }

    /// What it is called there: on the Moon the car is a rover.
    pub fn title(self, on_moon: bool) -> &'static str { if on_moon && self == Buggy { "月面探査車" } else { self.name() } }

    /// Height of the middle of the body over the origin.
    pub fn mid(self) -> f64 { if self == Buggy { 0.82 } else { 0.0 } }

    /// Height of the origin over the ground, or over calm water, at rest.
    pub fn rest(self) -> f64 {
        match self {
            Buggy => 0.0,
            Plane => 1.15,
            Ship => 0.0,
            Sub => -0.35,
            Space => 2.4,
        }
    }

    pub fn swims(self) -> bool { matches!(self, Ship | Sub) }

    fn depth(self) -> f64 { if self == Sub { SUB_DEPTH } else { SHIP_DEPTH } }

    /// Half length and half width of the ground it stands on.
    fn foot(self, on_moon: bool) -> (f64, f64) {
        match self {
            Buggy if on_moon => (3.3, 1.55),
            Buggy => (2.4, 1.15),
            Plane => (5.8, 6.2),
            Ship => (8.6, 2.5),
            Sub => (8.8, 2.4),
            Space => (7.6, 5.4),
        }
    }

    fn blocks(self, on_moon: bool) -> Blocks {
        match self {
            Buggy if on_moon => &[
                [-1.05, 1.05, 0.0, 1.0, -3.2, 2.2], [-1.0, 1.0, 0.9, 1.84, -3.1, 0.9],
                [-1.52, -1.0, 0.0, 1.0, 1.25, 2.25], [1.0, 1.52, 0.0, 1.0, 1.25, 2.25], [-1.52, -1.0, 0.0, 1.0, -3.3, -1.22], [1.0, 1.52, 0.0, 1.0, -3.3, -1.22],
            ],
            Buggy => &[[-1.05, 1.05, 0.0, 0.98, -2.3, 2.3], [-0.85, 0.85, 0.9, 1.56, -1.2, 0.64]],
            Plane => &[[-0.8, 0.8, -1.15, 0.68, -5.6, 5.6], [-2.6, 2.6, -0.25, 0.05, -1.7, 1.0], [-6.2, 6.2, -0.1, 0.25, -2.5, 0.2]],
            Ship => &[[-2.15, 2.15, -0.8, 1.1, -7.0, 5.2], [-1.3, 1.3, -0.6, 1.1, 5.2, 7.6], [-1.45, 1.45, 1.1, 3.35, -1.7, 3.4], [-1.9, 1.9, -0.4, 0.5, -8.3, -7.0]],
            Sub => &[[-0.95, 0.95, -1.6, 1.72, -6.2, 6.4], [-0.62, 0.62, 1.7, 3.4, -0.5, 2.5]],
            Space => &[[-2.1, 2.1, -0.55, 1.5, -5.6, 6.6], [-5.3, -3.0, -0.7, 0.9, -5.4, 1.6], [3.0, 5.3, -0.7, 0.9, -5.4, 1.6]],
        }
    }

    /// The way from beside the vehicle to its seat; `side` is that of the person, -1 left, 1 right.
    fn way_in(self, side: f64) -> Vec<[f64; 3]> {
        let s = side;
        match self {
            Buggy => vec![[1.95, 0.0, -0.05], [1.30, 0.05, -0.05], [0.40, 0.12, -0.22]],
            Plane => vec![[-1.75, -1.15, 2.4], [-1.05, -0.25, 2.2], [-0.60, 0.45, 2.0], [0.0, -0.12, 1.72]],
            Ship => vec![[s * 3.1, -0.6, -4.2], [s * 2.35, 0.5, -4.2], [s * 1.55, 1.1, -4.0], [0.0, 1.1, -2.7], [0.0, 1.1, -0.7]],
            Sub => vec![[s * 2.7, -0.4, -2.4], [s * 1.45, 0.9, -2.4], [s * 0.35, 1.72, -2.2], [0.0, 1.72, -0.95], [0.0, 3.42, -0.45], [0.0, 3.42, 0.7], [0.0, 1.2, 0.95]],
            Space => vec![[0.0, -2.4, -6.7], [0.0, -2.4, -4.9], [0.0, -0.62, -1.9], [0.0, -0.60, -0.2]],
        }
    }

    /// Sits down at the end of it, in sight.
    fn sits(self) -> bool { matches!(self, Buggy | Plane) }

    fn arrives_in(self) -> f64 {
        match self {
            Buggy => 2.6,
            Plane => 4.2,
            Ship => 3.6,
            Sub => 3.8,
            Space => 4.2,
        }
    }
}

pub fn level(v: DVec3, up: DVec3) -> DVec3 {
    let h = v.sub(up.scale(v.dot(up)));
    if h.len_sq() > 1e-9 { h.normalize() } else { (if up.y.abs() < 0.92 { DVec3::Y } else { DVec3::X }).cross(up).normalize() }
}

/// A vehicle without its driver.
#[derive(Clone, Copy, Debug)]
pub struct Parked {
    pub craft: Craft,
    pub on_moon: bool,
    /// From the centre of the Earth or the Moon.
    pub rel: DVec3,
    pub fwd: DVec3,
    pub up: DVec3,
    /// Still coming down or drifting.
    vel: DVec3,
    settled: bool,
    pub door: f64,
    pub legs: f64,
    spin: f64,
    /// Seconds since it was called, until it has arrived.
    coming: Option<f64>,
}

impl Parked {
    pub fn pos(&self, moon_center: DVec3) -> DVec3 {
        if self.on_moon { moon_center.add(self.rel) } else { self.rel }
    }

    fn right(&self) -> DVec3 { self.fwd.cross(self.up).normalize() }

    fn local(&self, p: DVec3, mc: DVec3) -> [f64; 3] {
        let d = p.sub(self.pos(mc));
        [d.dot(self.right()), d.dot(self.up), d.dot(self.fwd)]
    }

    fn world(&self, l: [f64; 3], mc: DVec3) -> DVec3 {
        self.pos(mc).add(self.right().scale(l[0])).add(self.up.scale(l[1])).add(self.fwd.scale(l[2]))
    }

    /// Height of the deck or roof under somebody with their feet at `p`, relative to those.
    pub fn deck(&self, p: DVec3, mc: DVec3) -> Option<f64> {
        if self.coming.is_some() {
            return None;
        }
        let l = self.local(p, mc);
        let b = self.craft.blocks(self.on_moon).iter().filter(|b| l[0] > b[0] && l[0] < b[1] && l[2] > b[4] && l[2] < b[5] && l[1] > b[3] - 0.80);
        b.map(|b| b[3] - l[1]).max_by(|a, b| a.total_cmp(b))
    }

    /// Out of its sides, for somebody of radius `r` with the feet at `p`.
    pub fn push_out(&self, p: DVec3, r: f64, mc: DVec3) -> Option<(DVec3, DVec3)> {
        if self.coming.is_some() || self.pos(mc).dist(p) > 12.0 + r {
            return None;
        }
        let l = self.local(p, mc);
        for b in self.craft.blocks(self.on_moon) {
            if l[1] > b[3] - 0.60 || l[1] + 1.7 < b[2] {
                continue;
            }
            let c = [l[0].clamp(b[0], b[1]), l[2].clamp(b[4], b[5])];
            let d = [l[0] - c[0], l[2] - c[1]];
            let gap = d[0].hypot(d[1]);
            if gap >= r {
                continue;
            }
            let (n, by) = if gap > 1e-6 {
                ([d[0] / gap, d[1] / gap], r - gap)
            } else {
                // Inside: out by the nearest side
                let out = [(l[0] - b[0], [-1.0, 0.0]), (b[1] - l[0], [1.0, 0.0]), (l[2] - b[4], [0.0, -1.0]), (b[5] - l[2], [0.0, 1.0])];
                let o = out.into_iter().min_by(|a, b| a.0.total_cmp(&b.0)).unwrap();
                (o.1, o.0 + r)
            };
            let n = self.right().scale(n[0]).add(self.fwd.scale(n[1]));
            return Some((n.scale(by), n));
        }
        None
    }

    fn gap(&self, p: DVec3, mc: DVec3) -> f64 {
        let l = self.local(p, mc);
        let out = |v: f64, a: f64, b: f64| (a - v).max(v - b).max(0.0);
        self.craft.blocks(self.on_moon).iter().map(|b| out(l[0], b[0], b[1]).hypot(out(l[2], b[4], b[5])).hypot(out(l[1] + 0.9, b[2] - 0.9, b[3] + 0.9))).fold(f64::MAX, f64::min)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Phase {
    /// The vehicle is on its way.
    Come,
    /// To the place in front of the door.
    Walk,
    /// Doors open.
    Open,
    /// Along the way in or out.
    Climb,
    /// Doors shut.
    Close,
}

/// Somebody getting in or out.
#[derive(Clone, Copy, Debug)]
pub struct Boarding {
    pub craft: Craft,
    pub leaving: bool,
    phase: Phase,
    t: f64,
    /// Distance gone along the way in, from the ground.
    gone: f64,
    side: f64,
    /// Where they set out from, seen from the vehicle.
    start: [f64; 3],
    pub sitting: bool,
}

impl Boarding {
    /// The body is where the vehicle is, so that this must not block the view.
    pub fn inside(&self) -> bool { matches!(self.phase, Phase::Open | Phase::Climb | Phase::Close) }

    fn way(&self) -> Vec<[f64; 3]> {
        let mut w = self.craft.way_in(self.side);
        w[0] = self.start;
        w
    }
}

/// A smooth change of the camera from one way of following to another.
#[derive(Clone, Copy, Debug)]
pub struct Ease {
    rel: DVec3,
    quat: DQuat,
    t: f64,
    over: f64,
}

/// A vehicle as the renderer draws it.
#[derive(Clone, Copy, Debug)]
pub struct Shown {
    pub craft: Craft,
    pub pos: DVec3,
    pub fwd: DVec3,
    pub up: DVec3,
    /// 1 as it is, towards 0 folded up into the body all of them share.
    pub open: f64,
    /// Engines or brake lights.
    pub glow: f64,
    pub door: f64,
    pub legs: f64,
    pub spin: f64,
}

fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    (0..3).map(|i| (a[i] - b[i]).powi(2)).sum::<f64>().sqrt()
}

/// Does the way from `a` to `b` miss the rectangle of half sizes `h`?
fn clear(a: [f64; 2], b: [f64; 2], h: [f64; 2]) -> bool {
    let (mut t0, mut t1) = (0.0f64, 1.0f64);
    for i in 0..2 {
        let d = b[i] - a[i];
        if d.abs() < 1e-9 {
            if a[i].abs() >= h[i] {
                return true;
            }
            continue;
        }
        let (u, v) = ((-h[i] - a[i]) / d, (h[i] - a[i]) / d);
        t0 = t0.max(u.min(v));
        t1 = t1.min(u.max(v));
    }
    t0 >= t1
}

/// Next point on the way from `a` to `b` around a rectangle.
fn around(a: [f64; 2], b: [f64; 2], h: [f64; 2]) -> [f64; 2] {
    if clear(a, b, h) {
        return b;
    }
    let far = [h[0] + 0.25, h[1] + 0.25];
    let corners = [[far[0], far[1]], [far[0], -far[1]], [-far[0], -far[1]], [-far[0], far[1]]];
    let d = |p: [f64; 2], q: [f64; 2]| (p[0] - q[0]).hypot(p[1] - q[1]);
    let rest = |i: usize| {
        let c = corners[i];
        if clear(c, b, h) { d(c, b) } else { [(i + 1) % 4, (i + 3) % 4].into_iter().map(|j| d(c, corners[j]) + d(corners[j], b)).fold(f64::MAX, f64::min) }
    };
    (0..4)
        .filter(|&i| d(a, corners[i]) > 0.10 && clear(a, corners[i], h))
        .min_by(|&i, &j| (d(a, corners[i]) + rest(i)).total_cmp(&(d(a, corners[j]) + rest(j))))
        .map_or(b, |i| corners[i])
}

impl FlightSim {
    pub fn craft(&self) -> Option<Craft> { Craft::of(self.mode) }

    fn body(&self) -> (DVec3, f64) {
        if self.on_moon { (self.moon_center, R_MOON) } else { (DVec3::ZERO, R_EARTH) }
    }

    pub fn notify(&mut self, s: impl Into<String>) {
        self.notice = Some((s.into(), self.sim_time + 4.5));
    }

    /// Something the player should know.
    pub fn notice(&self) -> &str {
        self.notice.as_ref().filter(|n| n.1 > self.sim_time).map_or("", |n| &n.0)
    }

    /// Is one vehicle just turning into another?
    pub fn changing_shape(&self) -> bool { self.shift.is_some() }

    /// `(middle of the body, velocity, ahead, up)` of the vehicle in use.
    pub fn motion(&self) -> Option<(DVec3, DVec3, DVec3, DVec3)> {
        let (c, _) = self.body();
        Some(match self.craft()? {
            Buggy => {
                let v = &self.vehicle;
                let up = v.pos_abs.sub(c).normalize();
                (v.pos_abs.add(v.body_up.scale(Buggy.mid())), v.vel_horiz.add(up.scale(v.vel_up)), v.body_fwd, v.body_up)
            }
            Plane => (self.aero.pos_abs, self.aero.vel, self.aero.body_fwd(), self.aero.body_up()),
            _ => (self.hull.pos_abs, self.hull.vel, self.hull.fwd(), self.hull.up_shown()),
        })
    }

    /// Blend the camera from where it is now into the way it is going to follow.
    pub(crate) fn ease_camera(&mut self, over: f64) {
        self.ease = Some(Ease { rel: self.cam_abs.sub(self.player_pos()), quat: self.quat, t: 0.0, over });
    }

    pub(crate) fn step_ease(&mut self, dt: f64) {
        let Some(mut e) = self.ease else { return };
        e.t += dt;
        if e.t >= e.over {
            self.ease = None;
            return;
        }
        let x = e.t / e.over;
        let s = x * x * (3.0 - 2.0 * x);
        let p = self.player_pos();
        self.cam_abs = p.add(e.rel.lerp(self.cam_abs.sub(p), s));
        self.quat = e.quat.slerp(self.quat, s);
        self.ease = Some(e);
    }

    /// Is there water for `k` at `p`?
    fn floats(&self, k: Craft, p: DVec3) -> bool {
        !self.on_moon && bed(p) < -k.depth()
    }

    /// Would `k` standing at `p` stay clear of the other vehicles there?
    fn apart(&self, k: Craft, p: DVec3, fwd: DVec3) -> bool {
        let (l, w) = k.foot(self.on_moon);
        let up = p.sub(self.body().0).normalize();
        let right = fwd.cross(up).normalize();
        self.parked.iter().filter(|q| q.craft != k && q.on_moon == self.on_moon).all(|q| {
            let (ql, qw) = q.craft.foot(q.on_moon);
            let d = q.pos(self.moon_center).sub(p);
            let (qf, qr) = (level(q.fwd, up), q.right());
            // Two rectangles: some side of one of them has the other beyond it
            [fwd, right, qf, qr].into_iter().any(|a| {
                let half = l * fwd.dot(a).abs() + w * right.dot(a).abs() + ql * qf.dot(a).abs() + qw * qr.dot(a).abs();
                d.dot(a).abs() > half + 1.0
            })
        })
    }

    /// Closest place to `from` where `k` has water along its whole length: `(sea level point, heading)`.
    fn find_water<FS: Fn(DVec3, f64) -> SurfaceHit>(&self, k: Craft, from: DVec3, near: f64, surface: &FS) -> Option<(DVec3, DVec3)> {
        if self.on_moon {
            return None;
        }
        let up = from.normalize();
        let a0 = level(self.cam_fwd(), up);
        let mut d = near;
        while d < 170.0 {
            let n = if d < 1.0 { 1 } else { 16 };
            for i in 0..n {
                // Ahead first, then alternately to both sides
                let turn = (i as f64 / 2.0).ceil() * if i % 2 == 0 { 1.0 } else { -1.0 } * std::f64::consts::TAU / 16.0;
                let out = DQuat::from_axis_angle(up, turn).rotate_vec(a0);
                let p = from.add(out.scale(d)).normalize().scale(R_EARTH);
                // Its side to the shore, or whichever way there is room
                let side = out.cross(up).normalize();
                for f in [side, side.neg(), out, out.neg()] {
                    let l = k.foot(self.on_moon).0;
                    let wet = |s: f64| {
                        let q = p.add(f.scale(s));
                        self.floats(k, q) && surface(q, 1.0).height_m.abs() < 0.3
                    };
                    if [0.0, l, -l].into_iter().all(wet) && (d < 1.0 || [-22.0, -12.0].into_iter().all(wet)) && self.apart(k, p, f) {
                        return Some((p, f));
                    }
                }
            }
            d += 4.0 + d * 0.06;
        }
        None
    }

    /// Room on dry ground without steps near the walker: `(ground point, heading, upwards from the ground)`.
    fn find_room<FS, FO>(&self, k: Craft, surface: &FS, obstacle: &FO) -> Option<(DVec3, DVec3, DVec3)>
    where
        FS: Fn(DVec3, f64) -> SurfaceHit,
        FO: Fn(DVec3, f64, f64, bool) -> Option<(DVec3, DVec3)>,
    {
        let (c, r) = self.body();
        let (feet, alt0) = (self.walker.pos_abs, self.walker.alt);
        let up = feet.sub(c).normalize();
        let a0 = level(self.walker.heading, up);
        let (hl, hw) = k.foot(self.on_moon);
        let slack = if k == Buggy { 0.45 } else { 0.9 };
        // Where the door is, so that the way there is short: that point goes nearest to the walker
        let door = k.way_in(1.0)[0];
        for ring in 0..7 {
            let d = 2.2 + ring as f64 * 3.5;
            for i in 0..12 {
                let turn = (i as f64 / 2.0).ceil() * if i % 2 == 0 { 1.0 } else { -1.0 } * std::f64::consts::TAU / 12.0;
                let out = DQuat::from_axis_angle(up, turn).rotate_vec(a0);
                let at_door = feet.add(out.scale(d));
                // Seen from the vehicle the walker is on the side of the door
                let (fwd, right) = match k {
                    Buggy => (out.cross(up).neg(), out.neg()),
                    Plane => (out.cross(up), out),
                    _ => (out, out.cross(up)),
                };
                let mid = at_door.sub(right.scale(door[0])).sub(fwd.scale(door[2]));
                if !self.apart(k, mid, fwd) {
                    continue;
                }
                let ok = |q: DVec3| {
                    let h = surface(q, alt0 + 0.5);
                    ((h.height_m - alt0).abs() < 0.9 + 0.34 * q.dist(feet) && h.ceiling_m.is_none()).then_some(h.height_m)
                };
                let spots = [(0.0, 0.0), (hl, 0.0), (-hl, 0.0), (hl * 0.6, hw), (hl * 0.6, -hw), (-hl * 0.6, hw), (-hl * 0.6, -hw)];
                let mut h = Vec::with_capacity(8);
                for (a, b) in spots {
                    let q = mid.add(fwd.scale(a)).add(right.scale(b));
                    let Some(y) = ok(q) else { break };
                    if obstacle(q, y, if k == Buggy { 0.9 } else { 1.6 }, false).is_some() {
                        break;
                    }
                    h.push(y);
                }
                if h.len() < spots.len() {
                    continue;
                }
                // It stands on the slope as that is, but not over a step
                let (gf, gr) = ((h[1] - h[2]) / (2.0 * hl), (h[3] + h[5] - h[4] - h[6]) / (4.0 * hw));
                let mean = h.iter().sum::<f64>() / h.len() as f64;
                if gf.hypot(gr) > 0.30 || spots.iter().zip(&h).any(|(s, y)| (y - mean - gf * s.0 - gr * s.1).abs() > slack) {
                    continue;
                }
                // Nothing in the way of the walker
                let steps = (d / 0.8).ceil() as i32;
                if (1..=steps).any(|j| {
                    let q = feet.add(out.scale(d * j as f64 / steps as f64));
                    ok(q).is_none_or(|y| obstacle(q, y, BODY_R, false).is_some())
                }) {
                    continue;
                }
                let lean = up.sub(fwd.scale(gf)).sub(right.scale(gr)).normalize();
                return Some((mid.sub(c).normalize().scale(r + h[0].max(mean)).add(c), fwd, lean));
            }
        }
        None
    }

    fn park(&mut self, p: Parked) {
        self.parked.retain(|q| q.craft != p.craft);
        self.parked.push(p);
    }

    /// Leave the vehicle in use where it is.
    fn abandon(&mut self) {
        let Some(k) = self.craft() else { return };
        let Some((mid, vel, fwd, up)) = self.motion() else { return };
        let (c, _) = self.body();
        self.shift = None;
        self.stopping = None;
        self.park(Parked {
            craft: k, on_moon: self.on_moon, rel: mid.sub(up.scale(k.mid())).sub(c), fwd, up, vel, settled: false, door: 0.0,
            legs: if k == Space { self.hull.legs } else { 1.0 }, spin: 0.0, coming: None,
        });
    }

    /// Wish for a mode: get in, get out, change shape or let go of everything, whatever leads there.
    pub fn request<FS, FO>(&mut self, want: FlightMode, surface: &FS, obstacle: &FO)
    where
        FS: Fn(DVec3, f64) -> SurfaceHit,
        FO: Fn(DVec3, f64, f64, bool) -> Option<(DVec3, DVec3)>,
    {
        let (world, on_moon, mc) = (self.load_structures(), self.on_moon, self.moon_center);
        let surface = &|p: DVec3, alt: f64| world.surface(p, alt, on_moon, mc).unwrap_or_else(|| surface(p, alt));
        let obstacle = &|p: DVec3, alt: f64, r: f64, br: bool| {
            let up = p.sub(if on_moon { mc } else { DVec3::ZERO }).normalize();
            world.push_out(p.add(up.scale(0.9)), r, false, mc).or_else(|| obstacle(p, alt, r, br))
        };
        let into = Craft::of(want);
        if let Some(b) = self.boarding {
            // Changed their mind, as long as they are still outside
            if !b.inside() {
                self.boarding = None;
                if into == Some(b.craft) || want == FlightMode::Walk {
                    return;
                }
            } else {
                return;
            }
        }
        if self.stopping.take().is_some() && want == FlightMode::Walk || self.mode == want {
            return;
        }
        match (self.craft(), into) {
            (Some(_), Some(k)) => self.morph_into(k, surface),
            (Some(_), None) if want == FlightMode::Walk => self.stopping = Some(0.0),
            (Some(_), None) => {
                self.abandon();
                self.set_mode(want);
            }
            (None, Some(k)) if self.mode == FlightMode::Walk => {
                if self.ride.is_some() {
                    self.notify("先に今の乗り物から降りてください");
                } else {
                    self.call(k, surface, obstacle);
                }
            }
            (None, Some(k)) => {
                let cam = (self.cam_abs, self.quat);
                self.take_over(k, surface);
                let rel = cam.0.sub(self.player_pos());
                // From close by the camera glides to its place
                if self.mode == want && rel.len() < 400.0 {
                    self.ease = Some(Ease { rel, quat: cam.1, t: 0.0, over: 1.2 });
                }
            }
            (None, None) if want == FlightMode::Walk => {
                // Beside a space station there is nothing to stand on: onto its quay
                let (i, _, d) = self.nearest_structure();
                let s = &crate::structures::all_structures()[i];
                let deck = world.surface(self.cam_abs, self.altitude_m, on_moon, mc).is_some_and(|h| self.altitude_m - h.height_m < 60.0);
                if s.afloat() && d < s.radius + 3000.0 && !deck {
                    self.disembark(i, 0);
                }
                if self.mode != FlightMode::Walk {
                    self.enter_walk_with_surface(surface);
                }
            }
            (None, None) => self.set_mode(want),
        }
    }

    /// Out of free flight straight to the controls.
    fn take_over<FS: Fn(DVec3, f64) -> SurfaceHit>(&mut self, k: Craft, surface: &FS) {
        let (c, r) = self.body();
        let up = self.local_up();
        let fwd = self.cam_fwd();
        match k {
            Buggy => self.enter_buggy_with_surface(surface),
            Plane => self.enter_cruise_with_surface(surface),
            Space => {
                let h = surface(self.cam_abs, self.altitude_m).height_m;
                let p = c.add(up.scale(r + self.altitude_m.max(h + k.rest())));
                self.take_hull(k, p, DVec3::ZERO, level(fwd, up), up, surface);
            }
            _ => {
                let Some((p, f)) = self.find_water(k, self.cam_abs, 0.0, surface) else { return self.no_water() };
                let straight = p.dist(up.scale(R_EARTH)) < 1.0;
                // Under water already: from there
                let down = if k == Sub && straight { self.altitude_m.min(k.rest()) } else { k.rest() };
                let p = p.normalize().scale(R_EARTH + down.max(bed(p) + 2.6));
                self.take_hull(k, p, DVec3::ZERO, if straight && k == Sub { level(fwd, up) } else { f }, up, surface);
            }
        }
        self.parked.retain(|q| q.craft != k);
    }

    fn no_water(&mut self) {
        self.notify(if self.on_moon { "月には海がないので、船と潜水艦は使えません" } else { "近くに十分な深さの海がありません。海辺や海の上で使ってください" });
    }

    fn take_hull<FS: Fn(DVec3, f64) -> SurfaceHit>(&mut self, k: Craft, p: DVec3, vel: DVec3, fwd: DVec3, up: DVec3, surface: &FS) {
        self.voyage = None;
        self.mode = k.mode();
        self.hull.enter(k, p, vel, fwd, up, self.on_moon, self.moon_center);
        let ground = surface(p, self.hull.alt).height_m;
        self.hull.above = self.hull.alt - ground;
        if k == Space && self.hull.above < 40.0 {
            self.hull.legs = 1.0;
        }
        self.follow_hull(0.0, surface);
        self.refresh_altitude();
    }

    /// Change the vehicle in use into another one on the move.
    fn morph_into<FS: Fn(DVec3, f64) -> SurfaceHit>(&mut self, k: Craft, surface: &FS) {
        let (Some(from), Some((mid, vel, fwd, up))) = (self.craft(), self.motion()) else { return };
        if self.shift.is_some() {
            return;
        }
        if k.swims() && !self.floats(k, mid) {
            self.notify(format!("{}になるには、十分な深さの海の上か中にいる必要があります", k.title(self.on_moon)));
            return;
        }
        self.parked.retain(|q| q.craft != k);
        if matches!((from, k), (Buggy, Plane) | (Plane, Buggy)) {
            self.transform_craft(surface);
            return;
        }
        let seen = self.cam_abs;
        self.ease_camera(1.1);
        let (c, _) = self.body();
        let zenith = mid.sub(c).normalize();
        let capped = |top: f64| if vel.len() > top { vel.scale(top / vel.len()) } else { vel };
        self.voyage = None;
        match k {
            Buggy => {
                let p = mid.sub(zenith.scale(Buggy.mid() - 0.82));
                self.vehicle.enter_from_inertia(p, capped(75.0), fwd, self.on_moon, self.moon_center, surface);
                self.mode = FlightMode::Buggy;
                (self.transform_morph, self.transform_target) = (0.0, 0.0);
                let (a, l, u, v) = self.buggy_chase_anchor(0.0);
                self.chase_spring.reset(a, l, u, v);
            }
            Plane => {
                let mut v = capped(260.0);
                let gap = self.altitude_m.max(0.0) - surface(mid, self.altitude_m).height_m;
                if gap > 14.0 && v.len() < 75.0 {
                    // Enough to stay up
                    v = level(fwd, zenith).scale(75.0);
                }
                let throttle = if v.len() > 1.5 { 0.72 } else { 0.10 };
                self.aero.enter_from_inertia(mid, v, fwd, up, throttle, false, self.on_moon, self.moon_center, surface);
                self.mode = FlightMode::Cruise;
                (self.transform_morph, self.transform_target) = (1.0, 1.0);
                let (a, l, u, v) = self.aero_chase_anchor(1.0);
                self.chase_spring.reset(a, l, u, v);
            }
            _ => {
                let v = capped(if k == Space { 4000.0 } else { 70.0 });
                self.take_hull(k, mid, v, fwd, up, surface);
                if k == Space {
                    // Keep going at that speed
                    let top = (self.hull.above.min(self.clearance_m.max(110.0)) * 0.6).clamp(60.0, 2.8e7);
                    let on = v.dot(self.hull.fwd()) / top;
                    self.hull.lever = if on > 0.04 { on.min(1.0) } else { 0.0 };
                }
            }
        }
        let at = self.player_pos();
        if let Some(e) = &mut self.ease {
            e.rel = seen.sub(at);
        }
        self.shift = Some((from, 0.0));
        self.refresh_altitude();
    }

    /// Get into a vehicle standing near, or have one come.
    pub fn call<FS, FO>(&mut self, k: Craft, surface: &FS, obstacle: &FO)
    where
        FS: Fn(DVec3, f64) -> SurfaceHit,
        FO: Fn(DVec3, f64, f64, bool) -> Option<(DVec3, DVec3)>,
    {
        let (c, _) = self.body();
        let feet = self.walker.pos_abs;
        if let Some(p) = self.parked.iter().find(|p| p.craft == k && p.on_moon == self.on_moon && p.settled) {
            if p.gap(feet, self.moon_center) < 14.0 {
                return self.board(k);
            }
        }
        let on_deck = self.parked.iter().any(|p| p.on_moon == self.on_moon && p.deck(feet, self.moon_center).is_some_and(|d| d > -0.4));
        let spot = if k.swims() { self.find_water(k, feet, if on_deck { 13.0 } else { 6.0 }, surface).map(|(p, f)| (p, f, p.normalize())) } else { self.find_room(k, surface, obstacle) };
        let Some((p, fwd, up)) = spot else {
            if k.swims() { self.no_water() } else { self.notify(format!("ここは{}を呼ぶには狭すぎます。もっと広い場所で呼んでください", k.title(self.on_moon))) }
            return;
        };
        let p = p.add(up.scale(k.rest()));
        self.park(Parked {
            craft: k, on_moon: self.on_moon, rel: p.sub(c), fwd: level(fwd, up), up, vel: DVec3::ZERO, settled: false, door: 0.0,
            legs: 0.0, spin: 0.0, coming: Some(0.0),
        });
        self.boarding = Some(Boarding { craft: k, leaving: false, phase: Phase::Come, t: 0.0, gone: 0.0, side: 1.0, start: [0.0; 3], sitting: false });
    }

    /// The vehicle within reach of somebody on foot.
    pub fn craft_near(&self) -> Option<Craft> {
        if self.mode != FlightMode::Walk || self.ride.is_some() || self.boarding.is_some() {
            return None;
        }
        self.parked
            .iter()
            .filter(|p| p.on_moon == self.on_moon && p.coming.is_none())
            .map(|p| (p.gap(self.walker.pos_abs, self.moon_center), p.craft))
            .filter(|g| g.0 < REACH_M)
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map(|g| g.1)
    }

    /// Walk to a vehicle that stands there and get in.
    pub fn board(&mut self, k: Craft) {
        if self.mode == FlightMode::Walk && self.ride.is_none() && self.parked.iter().any(|p| p.craft == k) {
            self.boarding = Some(Boarding { craft: k, leaving: false, phase: Phase::Walk, t: 0.0, gone: 0.0, side: 0.0, start: [0.0; 3], sitting: false });
        }
    }

    /// Getting in or out: what the player sees, and how far along.
    pub fn boarding(&self) -> Option<&Boarding> { self.boarding.as_ref() }

    /// The driver leaves; the vehicle stays behind.
    fn get_out(&mut self) {
        let Some(k) = self.craft() else { return };
        self.ease_camera(1.0);
        self.abandon();
        let p = self.parked.last_mut().unwrap();
        p.settled = true;
        p.vel = DVec3::ZERO;
        let p = *p;
        // By the side where the camera looks, if there are two
        let side = if self.cam_abs.sub(p.pos(self.moon_center)).dot(p.right()) < 0.0 { -1.0 } else { 1.0 };
        let mut b = Boarding { craft: k, leaving: true, phase: Phase::Open, t: 0.0, gone: 0.0, side, start: [0.0; 3], sitting: k.sits() };
        b.start = k.way_in(side)[0];
        if k.swims() {
            // Onto the deck: whether to swim is up to them
            b.start = k.way_in(side)[2];
        }
        b.gone = self.length(&b);
        self.mode = FlightMode::Walk;
        self.ride = None;
        self.walker = Default::default();
        self.walker.heading = level(p.fwd, p.up);
        self.walker.cam_dist = 6.0;
        self.boarding = Some(b);
        self.place_on_way(0.0);
        // The easing started from the vehicle, not from its seat
        if let Some(e) = &mut self.ease {
            e.rel = self.cam_abs.sub(self.walker.pos_abs);
        }
    }

    fn length(&self, b: &Boarding) -> f64 {
        Self::path(b).windows(2).map(|w| dist3(w[0], w[1])).sum()
    }

    fn path(b: &Boarding) -> Vec<[f64; 3]> {
        let w = b.way();
        // Leaving a ship ends on its deck
        if b.leaving && b.craft.swims() { [&[b.start], &w[3..]].concat() } else { w }
    }

    /// Put the walker where they are on the way in, `dt` later.
    fn place_on_way(&mut self, dt: f64) {
        let Some(mut b) = self.boarding else { return };
        let Some(p) = self.parked.iter().find(|p| p.craft == b.craft).copied() else { return };
        let way = Self::path(&b);
        let mut left = b.gone;
        let mut at = way[way.len() - 1];
        let mut dir = [0.0; 3];
        let mut last = false;
        for (i, w) in way.windows(2).enumerate() {
            let l = dist3(w[0], w[1]).max(1e-6);
            last = i + 2 == way.len();
            dir = std::array::from_fn(|j| (w[1][j] - w[0][j]) / l);
            if left <= l {
                at = std::array::from_fn(|j| w[0][j] + dir[j] * left);
                break;
            }
            left -= l;
        }
        b.sitting = b.craft.sits() && last && b.gone > self.length(&b) - 0.45;
        let (c, r) = self.body();
        let pos = p.world(at, self.moon_center);
        let w = &mut self.walker;
        let moved = if dt > 0.0 { pos.dist(w.pos_abs) } else { 0.0 };
        w.pos_abs = pos;
        w.alt = pos.dist(c) - r;
        w.vel = DVec3::ZERO;
        w.vel_up = 0.0;
        w.grounded = true;
        w.swimming = false;
        let back = if b.leaving { -1.0 } else { 1.0 };
        let face = p.right().scale(dir[0] * back).add(p.fwd.scale(dir[2] * back));
        let up = pos.sub(c).normalize();
        let face = if b.sitting || face.len() < 0.35 { p.fwd } else { face };
        w.face = level(level(w.face, up).lerp(level(face, up), 1.0 - (-9.0 * dt.max(0.001)).exp()), up);
        w.stride = (w.stride + moved * 3.9).rem_euclid(std::f64::consts::TAU);
        w.swing += (if dt > 0.0 && moved > 0.001 { 0.5 } else { 0.0 } - w.swing) * (1.0 - (-10.0 * dt).exp());
        self.boarding = Some(b);
    }

    /// One step of getting in or out. False if the player walks freely.
    pub(crate) fn step_boarding<FS, FO>(&mut self, dt: f64, inp: &InputState, surface: &FS, obstacle: &FO) -> bool
    where
        FS: Fn(DVec3, f64) -> SurfaceHit,
        FO: Fn(DVec3, f64, f64, bool) -> Option<(DVec3, DVec3)>,
    {
        let Some(mut b) = self.boarding else { return false };
        let mc = self.moon_center;
        let Some(i) = self.parked.iter().position(|p| p.craft == b.craft) else {
            self.boarding = None;
            return false;
        };
        b.t += dt;
        // Look around meanwhile
        let (c, _) = self.body();
        let up = self.walker.pos_abs.sub(c).normalize();
        self.walker.heading = level(DQuat::from_axis_angle(up, -inp.look_dx).rotate_vec(self.walker.heading), up);
        self.walker.pitch = (self.walker.pitch - inp.look_dy).clamp(-1.35, 1.25);
        let p = self.parked[i];
        if matches!(b.phase, Phase::Come | Phase::Walk) && inp.look_dx.abs() + inp.look_dy.abs() < 1e-6 {
            // The camera goes round to where the vehicle does not hide the player
            let (h, to) = (self.walker.heading, p.pos(mc).sub(self.walker.pos_abs));
            if to.sub(up.scale(to.dot(up))).len() > 1.5 {
                let to = level(to, up);
                let a = h.cross(to).dot(up).atan2(h.dot(to));
                let turn = (a * 2.0).clamp(-1.3, 1.3) * dt;
                self.walker.heading = level(DQuat::from_axis_angle(up, turn).rotate_vec(h), up);
            }
        }
        match b.phase {
            Phase::Come => {
                // Watch it come, and stand still
                self.walker.step(dt, &Default::default(), true, self.on_moon, mc, surface, obstacle);
                let to = level(p.pos(mc).sub(self.walker.pos_abs), up);
                self.walker.face = level(self.walker.face.lerp(to, 1.0 - (-3.0 * dt).exp()), up);
                if p.coming.is_none() {
                    b.phase = Phase::Walk;
                    b.t = 0.0;
                    if p.gap(self.walker.pos_abs, mc) > FAR_M {
                        self.notify(format!("{}が近くに来ました。そばまで行くと乗れます", b.craft.name()));
                        self.boarding = None;
                        return true;
                    }
                }
            }
            Phase::Walk => {
                let l = p.local(self.walker.pos_abs, mc);
                if b.side == 0.0 || b.t <= dt * 1.5 {
                    b.side = if l[0] < 0.0 { -1.0 } else { 1.0 };
                }
                // On deck already
                let way = b.craft.way_in(b.side);
                if b.craft.swims() && p.deck(self.walker.pos_abs, mc).is_some_and(|d| d > -0.3) {
                    b.start = l;
                    b.phase = Phase::Open;
                    b.t = 0.0;
                    self.boarding = Some(b);
                    return true;
                }
                let goal = [way[0][0], way[0][2]];
                let foot = b.craft.blocks(self.on_moon)[0];
                let half = [foot[1] + BODY_R + 0.05, foot[5].max(-foot[4]) + BODY_R + 0.05];
                // The way to the wheel of the car starts right beside it
                let half = [half[0].min(goal[0].abs().max(1.0) - 0.05), half[1]];
                let half = if b.craft == Space { [0.01, 0.01] } else { half };
                let next = around([l[0], l[2]], goal, half);
                let d = p.right().scale(next[0] - l[0]).add(p.fwd.scale(next[1] - l[2]));
                let dist = (goal[0] - l[0]).hypot(goal[1] - l[2]);
                if dist < 0.45 || b.t > 5.0 + b.gone {
                    b.start = l;
                    b.phase = Phase::Open;
                    b.t = 0.0;
                } else {
                    if b.gone == 0.0 {
                        b.gone = dist * 0.8;
                    }
                    let (h, r) = (self.walker.heading, self.walker.heading.cross(up).normalize());
                    let d = level(d, up);
                    let w = crate::walker::WalkInput { forward: d.dot(h), strafe: d.dot(r), run: dist > 5.0, ..Default::default() };
                    self.walker.step(dt, &w, true, self.on_moon, mc, surface, obstacle);
                }
                if b.phase == Phase::Open {
                    b.gone = 0.0;
                }
            }
            Phase::Open => {
                b.gone = if b.leaving { self.length(&b) } else { 0.0 };
                self.parked[i].door = (p.door + dt / DOOR_S).min(1.0);
                self.boarding = Some(b);
                self.place_on_way(dt);
                b = self.boarding.unwrap();
                if self.parked[i].door >= 1.0 {
                    b.phase = Phase::Climb;
                    b.t = 0.0;
                }
            }
            Phase::Climb => {
                let whole = self.length(&b);
                let step = dt * if b.craft.sits() { 1.5 } else { 2.3 };
                b.gone = (b.gone + if b.leaving { -step } else { step }).clamp(0.0, whole);
                self.boarding = Some(b);
                self.place_on_way(dt);
                b = self.boarding.unwrap();
                if b.gone == if b.leaving { 0.0 } else { whole } {
                    b.phase = Phase::Close;
                    b.t = 0.0;
                    if b.leaving {
                        // Free to go while the door shuts by itself. From now on the camera keeps clear of the vehicle
                        self.ease_camera(0.8);
                        self.boarding = None;
                        self.walker.step(dt, &Default::default(), true, self.on_moon, mc, surface, obstacle);
                        return true;
                    }
                }
            }
            Phase::Close => {
                self.boarding = Some(b);
                self.place_on_way(dt);
                self.parked[i].door = (p.door - dt / DOOR_S).max(0.0);
                if self.parked[i].door <= 0.0 {
                    self.drive_off(b.craft, surface);
                    return true;
                }
            }
        }
        self.boarding = Some(b);
        true
    }

    /// Take the controls of the vehicle one sits in.
    fn drive_off<FS: Fn(DVec3, f64) -> SurfaceHit>(&mut self, k: Craft, surface: &FS) {
        self.boarding = None;
        let Some(i) = self.parked.iter().position(|p| p.craft == k) else { return };
        let p = self.parked.remove(i);
        let pos = p.pos(self.moon_center);
        self.ease_camera(1.0);
        if let Some(e) = &mut self.ease {
            e.rel = self.cam_abs.sub(pos);
        }
        match k {
            Buggy => {
                self.vehicle.reset_at(pos.add(p.up.scale(0.3)), p.fwd, self.on_moon, self.moon_center, surface);
                self.mode = FlightMode::Buggy;
                (self.transform_morph, self.transform_target) = (0.0, 0.0);
                let (a, l, u, v) = self.buggy_chase_anchor(0.0);
                self.chase_spring.reset(a, l, u, v);
            }
            Plane => {
                self.aero.enter_from_inertia(pos, DVec3::ZERO, p.fwd, p.up, 0.0, false, self.on_moon, self.moon_center, surface);
                self.mode = FlightMode::Cruise;
                (self.transform_morph, self.transform_target) = (1.0, 1.0);
                let (a, l, u, v) = self.aero_chase_anchor(1.0);
                self.chase_spring.reset(a, l, u, v);
            }
            _ => {
                let cam = (self.cam_abs, self.quat);
                self.take_hull(k, pos, DVec3::ZERO, p.fwd, p.up, surface);
                self.hull.grounded = k == Space;
                (self.cam_abs, self.quat) = cam;
            }
        }
        self.ride = None;
    }

    /// Bring the vehicle to a halt for somebody who wants to get out. Returns the controls to use meanwhile.
    pub(crate) fn step_stopping(&mut self, dt: f64, inp: &InputState) -> InputState {
        let Some(t) = self.stopping else { return *inp };
        let t = t + dt;
        self.stopping = Some(t);
        let look = InputState { look_dx: inp.look_dx, look_dy: inp.look_dy, ..Default::default() };
        let k = self.craft().unwrap_or(Buggy);
        // Out in mid-air there is only one way: down
        let (ready, falls) = match k {
            Buggy => (self.vehicle.speed_mps < 0.8, !self.vehicle.grounded && t > 0.4),
            Plane => (self.aero.on_ground && self.aero.airspeed_mps < 1.5, !self.aero.on_ground),
            Space => (self.hull.grounded && self.hull.speed_mps < 0.6 && self.hull.legs > 0.95, self.hull.above > 60.0),
            Ship => (self.hull.afloat && self.hull.speed_mps.abs() < 1.0, !self.hull.afloat && self.hull.alt > 8.0),
            Sub => (self.hull.afloat && self.hull.alt > -0.9 && self.hull.speed_mps.abs() < 1.0, !self.hull.afloat && self.hull.alt > 8.0),
        };
        if falls {
            self.stopping = None;
            self.bail_out();
            return look;
        }
        if ready || t > 25.0 {
            self.get_out();
            return look;
        }
        match k {
            Buggy => {
                self.vehicle.vel_horiz = self.vehicle.vel_horiz.scale((-0.9 * dt).exp());
                InputState { handbrake: true, ..look }
            }
            Plane => {
                self.aero.vel = self.aero.vel.scale((-0.8 * dt).exp());
                InputState { vertical: -1.0, ..look }
            }
            Ship => InputState { handbrake: true, ..look },
            Sub => InputState { handbrake: true, vertical: 1.0, ..look },
            Space => InputState { handbrake: true, vertical: -1.0, ..look },
        }
    }

    /// Jump out; the vehicle comes down by itself.
    fn bail_out(&mut self) {
        let Some((mid, vel, fwd, up)) = self.motion() else { return };
        self.ease_camera(1.0);
        let (on_moon, mc) = (self.on_moon, self.moon_center);
        let (c, r) = self.body();
        self.abandon();
        let zenith = mid.sub(c).normalize();
        let side = fwd.cross(up).normalize();
        let p = mid.add(side.scale(7.0)).add(zenith.scale(1.0));
        self.mode = FlightMode::Walk;
        self.ride = None;
        self.walker = Default::default();
        self.walker.reset_at(p, fwd, on_moon, mc, &|_: DVec3, _: f64| SurfaceHit { height_m: -1e9, is_road: true, is_bridge: false, ceiling_m: None, grip_mu: 1.0 });
        self.walker.pos_abs = p;
        self.walker.alt = p.dist(c) - r;
        self.walker.vel = vel.sub(zenith.scale(vel.dot(zenith))).scale(0.2);
        self.walker.vel_up = 3.0;
        self.walker.cam_dist = 6.0;
    }

    /// The vehicles without a driver come to rest, bob on the waves, or arrive.
    pub(crate) fn step_parked<FS: Fn(DVec3, f64) -> SurfaceHit>(&mut self, dt: f64, surface: &FS) {
        if let Some((_, t)) = &mut self.shift {
            *t += dt / SHIFT_S;
            if *t >= 1.0 {
                self.shift = None;
            }
        }
        if self.mode != FlightMode::Walk {
            self.boarding = None;
        }
        let in_door = self.boarding.filter(|b| b.inside()).map(|b| b.craft);
        let near = self.player_pos();
        for p in &mut self.parked {
            let (c, r) = if p.on_moon { (self.moon_center, R_MOON) } else { (DVec3::ZERO, R_EARTH) };
            if p.on_moon != self.on_moon || p.pos(self.moon_center).dist(near) > 2500.0 {
                continue;
            }
            if let Some(t) = p.coming {
                p.coming = (t + dt < p.craft.arrives_in()).then_some(t + dt);
                p.settled = p.coming.is_none();
                let far = if t < 1.2 { 0.0 } else { 1.0 };
                p.legs += (far - p.legs).clamp(-dt, dt / 1.2);
                if p.craft.swims() || p.craft == Buggy {
                    p.spin = (p.spin + dt * 2.0 * (1.0 - t / p.craft.arrives_in())).rem_euclid(1.0);
                }
                continue;
            }
            p.legs = (p.legs + dt / 1.2).min(1.0);
            if in_door != Some(p.craft) {
                p.door = (p.door - dt / DOOR_S).max(0.0);
            }
            let up = p.rel.normalize();
            let mut alt = p.rel.len() - r;
            let k = p.craft;
            if k.swims() && !p.on_moon {
                let depth = -bed(p.rel);
                if depth > 0.3 {
                    let sea = |q: DVec3| self.sea.lift(q, self.sim_time, depth);
                    let float = sea(p.rel) + k.rest();
                    alt = if alt > float + 0.8 { alt - (12.0 * dt).min(alt - float) } else { alt + (float - alt) * (1.0 - (-4.0 * dt).exp()) };
                    let f = level(p.fwd, up);
                    let s = f.cross(up).normalize();
                    let slope = |d: DVec3, l: f64| (sea(p.rel.add(d.scale(l))) - sea(p.rel.sub(d.scale(l)))) / (2.0 * l);
                    let to_up = up.sub(f.scale(slope(f, 6.0))).sub(s.scale(slope(s, 2.2) * 0.8)).normalize();
                    p.up = p.up.lerp(to_up, 1.0 - (-3.0 * dt).exp()).normalize();
                    p.fwd = f.sub(p.up.scale(f.dot(p.up))).normalize();
                    p.settled = true;
                    p.rel = up.scale(r + alt);
                    continue;
                }
            }
            if p.settled {
                continue;
            }
            // Glides down and stops
            let flat = p.vel.sub(up.scale(p.vel.dot(up))).scale((-0.8 * dt).exp());
            let pos = c.add(p.rel).add(flat.scale(dt));
            let floor = surface(pos, alt).height_m + k.rest();
            let gap = alt - floor;
            alt = if gap > 0.0 { alt - ((gap * 0.55).clamp(2.0, 400.0) * dt).min(gap) } else { alt + (-gap).min(12.0 * dt) };
            p.vel = flat;
            let up = pos.sub(c).normalize();
            p.rel = up.scale(r + alt);
            p.up = p.up.lerp(up, 1.0 - (-2.0 * dt).exp()).normalize();
            let f = level(p.fwd, up);
            p.fwd = f.sub(p.up.scale(f.dot(p.up))).normalize();
            p.settled = (alt - floor).abs() < 0.03 && flat.len() < 0.3;
        }
    }

    /// Where a vehicle that was called is on its way, `(position, ahead, up, speed 0..1)`.
    fn arrival<FS: Fn(DVec3, f64) -> SurfaceHit>(&self, p: &Parked, surface: &FS) -> (DVec3, DVec3, DVec3, f64) {
        let pos = p.pos(self.moon_center);
        let Some(t) = p.coming else { return (pos, p.fwd, p.up, 0.0) };
        let (c, r) = self.body();
        let u = (t / p.craft.arrives_in()).clamp(0.0, 1.0);
        let left = (1.0 - u) * (1.0 - u);
        let nod = |q: DVec3, a: f64| {
            let up = q.sub(c).normalize();
            let f = level(p.fwd, up);
            let top = up.scale(a.cos()).sub(f.scale(a.sin())).lerp(p.up, u * u).normalize();
            let f = f.scale(a.cos()).add(up.scale(a.sin()));
            (q, level(f, top), top, 1.0 - u)
        };
        match p.craft {
            Buggy => {
                let q = pos.sub(p.fwd.scale(34.0 * left));
                let h = surface(q, pos.dist(c) - r + 1.0).height_m;
                let base = pos.dist(c) - r;
                // Never through a wall of earth, rather over it
                let h = if (h - base).abs() < 12.0 { h } else { base };
                nod(c.add(q.sub(c).normalize().scale(r + h)), 0.0)
            }
            Plane => nod(pos.sub(p.fwd.scale(150.0 * left)).add(p.up.scale(46.0 * left * left + 6.0 * left)), 0.10 * (u * std::f64::consts::PI).sin()),
            Ship => nod(pos.sub(p.fwd.scale(70.0 * left)), 0.05 * (1.0 - u)),
            Sub => nod(pos.sub(p.fwd.scale(24.0 * left)).sub(p.up.scale((bed(pos).abs() * 0.75).min(9.0) * left * (1.0 - u))), 0.22 * (1.0 - u)),
            Space => nod(pos.sub(p.fwd.scale(70.0 * left)).add(p.up.scale(95.0 * left)), -0.10 * (1.0 - u)),
        }
    }

    /// Every vehicle of the player that is to be drawn.
    pub fn crafts_shown<FS: Fn(DVec3, f64) -> SurfaceHit>(&self, surface: &FS) -> Vec<Shown> {
        let mut out = Vec::new();
        for p in self.parked.iter().filter(|p| p.on_moon == self.on_moon) {
            let (pos, fwd, up, way) = self.arrival(p, surface);
            if pos.dist(self.cam_abs) < 3000.0 {
                out.push(Shown { craft: p.craft, pos, fwd, up, open: 1.0, glow: way * 1.3, door: p.door, legs: p.legs, spin: p.spin });
            }
        }
        // The cockpit of the car and the bridge of the ship are seen from inside
        let Some(k) = self.craft().filter(|k| self.third_person || self.ease.is_some() || matches!(k, Buggy | Ship)) else { return out };
        let Some((mid, _, fwd, up)) = self.motion() else { return out };
        let glow = match k {
            Buggy => (self.vehicle.brake).max(if self.vehicle.handbrake { 1.0 } else { 0.0 }),
            Plane => self.aero.throttle + if self.aero.afterburner { 0.9 } else { 0.0 },
            Space => 0.25 + self.hull.lever.abs() + if self.hull.boost { 0.7 } else { 0.0 },
            _ => (self.hull.speed_mps.abs() / 30.0).min(1.0),
        };
        let one = |craft: Craft, open: f64| Shown {
            craft, pos: mid.sub(up.scale(craft.mid())), fwd, up, open, glow, door: 0.0,
            legs: match (craft, k) {
                (Space, Space) => self.hull.legs,
                // Down below 60 m unless it is fast
                (Plane, Plane) => ((60.0 - self.aero.above) / 25.0).clamp(0.0, 1.0) * ((150.0 - self.aero.airspeed_mps) / 30.0).clamp(0.0, 1.0),
                _ => 0.0,
            }, spin: self.hull.spin,
        };
        match self.shift {
            Some((from, t)) => {
                let (shut, open) = (1.0 - t / 0.58, (t - 0.36) / 0.64);
                if shut > 0.0 {
                    out.push(one(from, shut));
                }
                if open > 0.0 {
                    out.push(one(k, open.min(1.0)));
                }
            }
            None => out.push(one(k, 1.0)),
        }
        out
    }

    /// One step at the helm of a ship, submarine or spaceship.
    pub(crate) fn step_hull<FS, FO>(&mut self, dt: f64, inp: &InputState, surface: &FS, obstacle: &FO)
    where
        FS: Fn(DVec3, f64) -> SurfaceHit,
        FO: Fn(DVec3, f64, f64, bool) -> Option<(DVec3, DVec3)>,
    {
        let was = self.hull.pos_abs;
        // Whichever of the two is closer, or at speed one would fly right through the Moon
        let other = if self.on_moon { was.len() - R_EARTH } else { was.dist(self.moon_center) - R_MOON };
        let w = Around {
            on_moon: self.on_moon, moon_center: self.moon_center, time: self.sim_time, sea: &self.sea,
            room: self.hull.above.max(3.0).min(self.clearance_m).min(other.abs().max(100.0)), auto_level: self.auto_level, surface, obstacle,
        };
        if self.hull.kind == Space { self.hull.fly(dt, inp, &w) } else { self.hull.sail(dt, inp, &w) }
        self.chase_spring.shift_origin(self.hull.pos_abs.sub(was));
        self.follow_hull(dt, surface);
    }

    /// Camera of the hull. The spring moves along with it, so that no speed can stretch it.
    pub(crate) fn follow_hull<FS: Fn(DVec3, f64) -> SurfaceHit>(&mut self, dt: f64, surface: &FS) {
        if !self.third_person {
            (self.cam_abs, self.quat) = self.hull.eye();
            return;
        }
        let (c, r) = self.body();
        let h = self.hull;
        let up = h.pos_abs.sub(c).normalize();
        let k = self.cam_scale();
        let (at, look, top) = h.chase(k, up);
        if dt <= 0.0 {
            self.chase_spring.reset(at, look, top, DVec3::ZERO);
        }
        let deep = h.kind == Sub;
        let floor = |p: DVec3, alt: f64| {
            let mut hit = surface(p, alt);
            if deep && !self.on_moon && hit.height_m.abs() < 0.3 {
                hit.height_m = bed(p);
            }
            hit
        };
        let (mut p, q) = self.chase_spring.step(dt.max(0.0001), at, look, top, DVec3::ZERO, h.pos_abs, self.on_moon, self.moon_center, &floor);
        if deep && !self.on_moon {
            // Either above the water or under it, never with the lens half in
            let alt = p.dist(c) - r;
            let (dry, wet) = (alt.max(1.5), alt.min(-1.3));
            let s = h.cam_dip * h.cam_dip * (3.0 - 2.0 * h.cam_dip);
            p = c.add(p.sub(c).normalize().scale(r + dry + (wet - dry) * s));
        }
        self.cam_abs = p;
        self.quat = q;
    }

    /// The controls of the vehicle under way and what goes with it, `(gap to the bed or ground)`.
    pub fn under_keel(&self) -> f64 { self.hull.above }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DT: f64 = 1.0 / 60.0;

    struct Run {
        sim: FlightSim,
        /// Farthest the camera went in one step beyond what the player's own speed explains.
        jerk: f64,
        last: DVec3,
    }

    impl Run {
        fn at(lat: f64, lon: f64, high: f64) -> Run {
            let mut sim = FlightSim::new();
            sim.teleport_earth(lat, lon, high, 40.0, -5.0);
            let d = sim.cam_abs.normalize();
            let h = crate::terrain::terrain_height(d.x, d.y, d.z, 5.45).max(0.0);
            sim.teleport_earth(lat, lon, h + high, 40.0, -5.0);
            Run { last: sim.cam_abs, sim, jerk: 0.0 }
        }

        fn ask(&mut self, m: FlightMode) {
            let (moon, mc) = (self.sim.on_moon, self.sim.moon_center);
            self.sim.request(m, &move |p, _| FlightSim::default_surface_hit(p, moon, mc), &|_, _, _, _| None);
        }

        fn go(&mut self, secs: f64, inp: InputState) {
            for _ in 0..(secs / DT) as usize {
                let (cam, mc) = (self.last, self.sim.moon_center);
                let v0 = self.speed();
                self.sim.step(DT, &inp);
                self.last = self.sim.cam_abs;
                let drift = if self.sim.on_moon { self.sim.moon_center.sub(mc) } else { DVec3::ZERO };
                let j = self.sim.cam_abs.sub(cam).sub(drift).len() - v0.max(self.speed()) * DT;
                self.jerk = self.jerk.max(j);
                assert!(self.sim.cam_abs.len().is_finite());
            }
        }

        fn speed(&self) -> f64 { self.sim.motion().map_or(8.0, |m| m.1.len()) }

        fn until(&mut self, most: f64, done: impl Fn(&FlightSim) -> bool) -> f64 {
            let mut t = 0.0;
            while !done(&self.sim) {
                self.go(DT * 1.01, InputState::default());
                t += DT;
                assert!(t < most, "not done after {t:.0} s: {:?} boarding {:?} notice {:?}", self.sim.mode, self.sim.boarding, self.sim.notice);
            }
            t
        }
    }

    fn keys(forward: f64, strafe: f64, vertical: f64) -> InputState { InputState { forward, strafe, vertical, ..Default::default() } }

    const SEA: (f64, f64) = (30.014, -169.788);
    const LAND: (f64, f64) = (26.776, 141.847);

    #[test]
    fn ship_floats_and_turns_back_at_the_shore() {
        let mut r = Run::at(SEA.0, SEA.1, 30.0);
        r.ask(FlightMode::Ship);
        r.go(8.0, keys(0.0, 0.0, 0.0));
        assert!(r.sim.hull.afloat && r.sim.hull.alt.abs() < 3.0, "{:?}", r.sim.hull);
        r.go(20.0, keys(1.0, 0.0, 0.0));
        assert!((20.0..26.0).contains(&r.sim.hull.speed_mps));
        let h = r.sim.hull.fwd();
        r.go(5.0, keys(1.0, 1.0, 0.0));
        assert!(h.cross(r.sim.hull.fwd()).dot(r.sim.hull.up()) < -0.5, "D turns to the right");
        // At full speed along every heading: always water under the keel
        for k in 0..12 {
            r.go(4.0, keys(1.0, 0.5, 0.0));
            for _ in 0..30 {
                r.go(1.0, InputState { boost: true, ..keys(1.0, 0.0, 0.0) });
                assert!(bed(r.sim.hull.pos_abs) < -0.8, "aground on heading {k}: {:.1}", bed(r.sim.hull.pos_abs));
                assert!(r.sim.hull.alt.abs() < 6.0);
            }
        }
        assert!(r.jerk < 1.0, "camera jumps {:.2} m", r.jerk);
    }

    #[test]
    fn submarine_dives_and_comes_up() {
        let mut r = Run::at(SEA.0 - 0.3, SEA.1 + 0.3, 20.0);
        r.ask(FlightMode::Sub);
        r.go(8.0, keys(0.0, 0.0, 0.0));
        assert!(r.sim.hull.afloat && r.sim.hull.alt > -3.0);
        r.jerk = 0.0;
        for _ in 0..60 {
            r.go(1.0, keys(1.0, 0.1, -1.0));
            let over = r.sim.hull.alt - bed(r.sim.hull.pos_abs);
            assert!(over > 1.0, "into the bottom: {over:.2}");
        }
        assert!(r.sim.hull.alt < -4.0, "stays up at {:.1}", r.sim.hull.alt);
        let deep = r.sim.hull.alt;
        r.go(3.0, keys(0.0, 0.0, 0.0));
        assert!((r.sim.hull.alt - deep).abs() < 6.0, "holds its depth");
        r.until(200.0, |s| s.hull.alt < 0.0);
        for _ in 0..200 {
            r.go(1.0, keys(0.0, 0.0, 1.0));
        }
        assert!(r.sim.hull.alt > -3.0 && r.sim.hull.alt < 3.0);
        assert!(r.jerk < 1.0, "camera jumps {:.2} m", r.jerk);
    }

    #[test]
    fn spaceship_starts_and_lands() {
        let mut r = Run::at(LAND.0, LAND.1, 60.0);
        r.ask(FlightMode::Space);
        r.go(2.0, keys(0.0, 0.0, 0.0));
        for _ in 0..60 {
            r.go(1.0, keys(0.0, 0.0, -1.0));
        }
        assert!(r.sim.hull.grounded && (r.sim.hull.above - Space.rest()).abs() < 0.1 && r.sim.hull.legs > 0.95, "{:?}", r.sim.hull);
        r.go(10.0, keys(0.0, 0.0, 1.0));
        assert!(r.sim.hull.above > 60.0);
        r.go(4.0, InputState { look_dy: -0.004, ..keys(1.0, 0.0, 0.0) });
        for _ in 0..90 {
            r.go(1.0, InputState { boost: true, ..keys(1.0, 0.0, 0.0) });
        }
        assert!(r.sim.hull.alt > 80_000.0, "only {:.0} m", r.sim.hull.alt);
        // Straight back at the Earth: brakes, and never gets into it
        let down = r.sim.hull.pos_abs.normalize().neg();
        let p = down.scale(-1.0e8);
        r.last = p;
        r.sim.hull.enter(Space, p, DVec3::ZERO, down, level(DVec3::Y, down), false, r.sim.moon_center);
        for _ in 0..240 {
            r.go(1.0, InputState { boost: true, ..keys(1.0, 0.0, 0.0) });
            assert!(r.sim.hull.above > 1.0, "through the ground: {:.1}", r.sim.hull.above);
        }
        assert!(r.sim.hull.above < 3000.0, "still at {:.0}", r.sim.hull.above);
    }

    /// Every vehicle can be called, boarded, left and boarded again; the camera never jumps.
    #[test]
    fn call_board_leave_and_board_again() {
        for k in Craft::ALL {
            let mut r = if k.swims() { shore() } else { Run::at(LAND.0, LAND.1, 2.0) };
            r.ask(FlightMode::Walk);
            r.go(3.0, keys(0.0, 0.0, 0.0));
            assert_eq!(r.sim.mode, FlightMode::Walk);
            r.jerk = 0.0;
            r.ask(k.mode());
            assert!(r.sim.boarding.is_some(), "{k:?} does not come: {}", r.sim.notice());
            let t = r.until(25.0, |s| s.mode == k.mode() && s.boarding.is_none());
            r.go(1.5, keys(0.0, 0.0, 0.0));
            assert!(r.sim.parked.is_empty(), "{k:?} is there twice");
            r.ask(FlightMode::Walk);
            let u = r.until(25.0, |s| s.mode == FlightMode::Walk && s.boarding.is_none());
            r.go(1.0, keys(0.0, 0.0, 0.0));
            assert_eq!(r.sim.parked.len(), 1, "{k:?} is left standing");
            assert_eq!(r.sim.craft_near(), Some(k), "{k:?} is not in reach");
            r.sim.board(k);
            let v = r.until(25.0, |s| s.mode == k.mode() && s.boarding.is_none());
            println!("{k:?}: called and in {t:.1} s, out {u:.1} s, in again {v:.1} s, jerk {:.2} m", r.jerk);
            assert!(r.jerk < 0.8, "{k:?}: camera jumps {:.2} m", r.jerk);
        }
    }

    /// Somewhere on dry land close to the sea.
    fn shore() -> Run {
        for (lat, lon) in [(8.932, -138.895), (-7.814, 73.209), (30.014, -169.788), (-17.085, 54.587), (38.113, 108.358), (1.7, 140.099), (50.371, -173.494), (62.241, -155.234), (24.0, 60.0), (-33.0, 20.0)] {
            let d0 = { let (a, b) = (f64::to_radians(lat), f64::to_radians(lon)); DVec3::new(a.cos() * b.cos(), a.sin(), a.cos() * b.sin()) };
            let (e, n) = crate::settlement::hub_frame(d0);
            for a in 0..32 {
                let a = a as f64 * 0.1963;
                for i in 1..1600 {
                    let d = d0.add(e.scale(a.cos()).add(n.scale(a.sin())).scale(i as f64 * 20.0 / R_EARTH)).normalize();
                    let h = |m: f64| bed(d.sub(e.scale(a.cos()).add(n.scale(a.sin())).scale(m / R_EARTH)).normalize());
                    if (0.3..3.5).contains(&h(0.0)) && h(18.0) < -4.5 && h(30.0) < -5.0 {
                        return Run::at(d.y.asin().to_degrees(), d.z.atan2(d.x).to_degrees(), 2.0);
                    }
                }
            }
        }
        panic!("no beach");
    }

    /// All of them called to the same place stand beside each other.
    #[test]
    fn called_vehicles_keep_apart() {
        let mut r = shore();
        r.ask(FlightMode::Walk);
        r.go(2.0, keys(0.0, 0.0, 0.0));
        for k in [Ship, Sub] {
            r.ask(k.mode());
            r.until(8.0, |s| s.parked.iter().any(|p| p.craft == k && p.coming.is_none()));
            r.sim.boarding = None;
        }
        let p = r.sim.parked[0];
        assert!(r.sim.parked.len() == 2 && r.sim.apart(Sub, r.sim.parked[1].rel, r.sim.parked[1].fwd), "{:?} {p:?}", r.sim.parked[1]);
    }

    #[test]
    fn changes_shape_between_all_vehicles() {
        let mut r = Run::at(SEA.0, SEA.1, 120.0);
        r.ask(FlightMode::Space);
        r.go(3.0, keys(0.0, 0.0, 0.0));
        r.jerk = 0.0;
        for k in [Ship, Sub, Space, Sub, Ship, Plane, Ship, Space, Plane, Space] {
            let from = r.sim.mode;
            r.ask(k.mode());
            r.until(20.0, |s| s.mode == k.mode() && s.shift.is_none());
            r.go(6.0, keys(0.3, 0.0, 0.0));
            assert!(r.sim.parked.is_empty());
            println!("{from:?} to {k:?}: jerk {:.2}", r.jerk);
            assert!(r.jerk < 1.5, "{from:?} to {k:?}: camera jumps {:.2} m", r.jerk);
        }
        let mut r = Run::at(LAND.0, LAND.1, 5.0);
        r.ask(FlightMode::Buggy);
        r.go(3.0, keys(0.0, 0.0, 0.0));
        r.ask(FlightMode::Space);
        r.go(5.0, keys(0.0, 0.0, 0.0));
        assert_eq!(r.sim.mode, FlightMode::Space);
        r.ask(FlightMode::Ship);
        r.go(2.0, keys(0.0, 0.0, 0.0));
        assert!(r.sim.mode == FlightMode::Space && !r.sim.notice().is_empty(), "no ship on dry land");
    }
}
