//! Ship, submarine and spaceship: how they move, and where the camera goes.

use crate::craft::{level, Craft};
use crate::flight::InputState;
use crate::math::{DQuat, DVec3};
use crate::moon::R_MOON;
use crate::road_net::SurfaceHit;
use crate::terrain::{terrain_height, R_EARTH};
use crate::waves;

/// Water a ship and a submarine need under them.
pub const SHIP_DEPTH: f64 = 1.1;
pub const SUB_DEPTH: f64 = 3.4;
/// The submarine keeps this far off the bottom.
const KEEL: f64 = 2.5;

/// Height of the sea bed (or land) at `p`.
pub fn bed(p: DVec3) -> f64 {
    let d = p.normalize();
    terrain_height(d.x, d.y, d.z, 5.45)
}

/// The world as a hull meets it.
pub struct Around<'a, FS, FO> {
    pub on_moon: bool,
    pub moon_center: DVec3,
    pub time: f64,
    /// Zenith the swell is reckoned from: that of the camera.
    pub sea_up: DVec3,
    /// Room to manoeuvre: distance to the nearest ground, station or planet.
    pub room: f64,
    pub auto_level: bool,
    pub surface: &'a FS,
    pub obstacle: &'a FO,
}

impl<FS, FO> Around<'_, FS, FO> {
    fn body(&self) -> (DVec3, f64) {
        if self.on_moon { (self.moon_center, R_MOON) } else { (DVec3::ZERO, R_EARTH) }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct HullState {
    pub kind: Craft,
    pub pos_abs: DVec3,
    pub vel: DVec3,
    /// +X right, +Y up, -Z ahead; without `lean`.
    pub quat: DQuat,
    /// Thrust setting of the spaceship, -0.25..1.
    pub lever: f64,
    lever_stop: bool,
    /// Rate of turn to the right, rad/s.
    pub turn: f64,
    /// Heel to the right for show.
    pub lean: f64,
    pub alt: f64,
    pub v_up: f64,
    /// Ahead (below 0: astern).
    pub speed_mps: f64,
    /// Above the ground or the sea bed.
    pub above: f64,
    pub grounded: bool,
    /// On or in the water, as against falling into it.
    pub afloat: bool,
    /// Landing legs out, 0..1.
    pub legs: f64,
    /// Turns of the propeller.
    pub spin: f64,
    pub boost: bool,
    /// Speed of hitting the water, for one frame.
    pub splash: f64,
    pub cam_yaw: f64,
    pub cam_pitch: f64,
    cam_idle: f64,
    /// Camera of the submarine below the surface, 0..1.
    pub cam_dip: f64,
    pub cam_back: f64,
}

impl Default for HullState {
    fn default() -> Self {
        HullState {
            kind: Craft::Ship, pos_abs: DVec3::ZERO, vel: DVec3::ZERO, quat: DQuat::IDENTITY, lever: 0.0, lever_stop: false, turn: 0.0,
            lean: 0.0, alt: 0.0, v_up: 0.0, speed_mps: 0.0, above: 0.0, grounded: false, afloat: false, legs: 0.0, spin: 0.0,
            boost: false, splash: 0.0, cam_yaw: 0.0, cam_pitch: 0.0, cam_idle: 9.0, cam_dip: 0.0, cam_back: 0.0,
        }
    }
}

fn toward(v: f64, to: f64, rate: f64, dt: f64) -> f64 {
    v + (to - v) * (1.0 - (-rate * dt).exp())
}

fn attitude(fwd: DVec3, up: DVec3) -> DQuat {
    let right = fwd.cross(up).normalize();
    DQuat::from_basis(right, right.cross(fwd).normalize(), fwd.neg())
}

impl HullState {
    pub fn fwd(&self) -> DVec3 { self.quat.rotate_vec(DVec3::Z.neg()).normalize() }
    pub fn right(&self) -> DVec3 { self.quat.rotate_vec(DVec3::X).normalize() }
    pub fn up(&self) -> DVec3 { self.quat.rotate_vec(DVec3::Y).normalize() }

    /// Upwards as drawn, leaning into the turn.
    pub fn up_shown(&self) -> DVec3 {
        self.up().scale(self.lean.cos()).add(self.right().scale(self.lean.sin()))
    }

    pub fn enter(&mut self, kind: Craft, pos: DVec3, vel: DVec3, fwd: DVec3, up: DVec3, on_moon: bool, moon_center: DVec3) {
        let (c, r) = if on_moon { (moon_center, R_MOON) } else { (DVec3::ZERO, R_EARTH) };
        let zenith = pos.sub(c).normalize();
        let alt = pos.dist(c) - r;
        let quat = if kind == Craft::Space && fwd.cross(up).len_sq() > 1e-4 {
            attitude(fwd.normalize(), up)
        } else {
            attitude(level(fwd, zenith), zenith)
        };
        *self = HullState {
            kind, pos_abs: pos, vel, quat, alt, v_up: vel.dot(zenith), speed_mps: vel.dot(quat.rotate_vec(DVec3::Z.neg())),
            afloat: !on_moon && alt < 0.6, ..Default::default()
        };
    }

    fn orbit(&mut self, dt: f64, inp: &InputState) {
        if inp.look_dx.abs() + inp.look_dy.abs() > 1e-6 {
            self.cam_idle = 0.0;
        }
        self.cam_idle += dt;
        self.cam_yaw = (self.cam_yaw - inp.look_dx + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU) - std::f64::consts::PI;
        self.cam_pitch = (self.cam_pitch - inp.look_dy).clamp(-0.9, 0.55);
        if self.cam_idle > 2.5 && self.speed_mps.abs() > 2.0 {
            self.cam_yaw = toward(self.cam_yaw, 0.0, 0.9, dt);
            self.cam_pitch = toward(self.cam_pitch, 0.0, 0.9, dt);
        }
    }

    /// One step of a ship or a submarine.
    pub fn sail<FS, FO>(&mut self, dt: f64, inp: &InputState, w: &Around<FS, FO>)
    where
        FS: Fn(DVec3, f64) -> SurfaceHit,
        FO: Fn(DVec3, f64, f64, bool) -> Option<(DVec3, DVec3)>,
    {
        self.orbit(dt, inp);
        let dives = self.kind == Craft::Sub;
        let (c, r) = w.body();
        let up = self.pos_abs.sub(c).normalize();
        let mut head = level(self.fwd(), up);
        self.boost = inp.boost && inp.forward > 0.05;
        self.splash = 0.0;

        // Rudder: bites only with way on
        let u0 = self.speed_mps;
        let bite = if dives { 0.42 } else { 0.62 } * (u0.abs() / 6.0).min(1.0) * (1.0 - 0.40 * (u0.abs() / 45.0).min(1.0));
        // A little turning on the spot with the thrusters
        let rate = inp.strafe * if u0 < -0.5 { -bite } else { bite.max(0.16) };
        self.turn = toward(self.turn, rate, 2.4, dt);
        head = level(DQuat::from_axis_angle(up, -self.turn * dt).rotate_vec(head), up);
        let side = head.cross(up).normalize();

        let (ahead, turbo, astern) = if dives { (13.0, 30.0, 5.0) } else { (24.0, 43.0, 6.5) };
        let goal = if inp.forward >= 0.0 { inp.forward * if self.boost { turbo } else { ahead } } else { inp.forward * astern };
        let grip = if inp.handbrake { 1.7 } else if inp.forward.abs() > 0.05 { 0.55 } else { 0.32 };
        let mut u = self.vel.dot(head);
        let mut v = self.vel.dot(side);
        if self.afloat {
            u = toward(u, if inp.handbrake { 0.0 } else { goal }, grip, dt);
            v = toward(v, 0.0, 2.2, dt);
        }

        // Too shallow, or a quay
        let mut p = self.pos_abs.add(head.scale(u * dt)).add(side.scale(v * dt));
        let need = if dives { SUB_DEPTH } else { SHIP_DEPTH };
        if !w.on_moon {
            let long = if u < 0.0 { -6.0 } else { 6.5 };
            let nose = p.add(head.scale(long));
            let (there, here) = (-bed(nose), -bed(self.pos_abs));
            let quay = self.alt > -7.0 && (w.surface)(nose, self.alt.max(0.0) + 1.0).height_m > 0.4;
            if there < need && there < here + 0.02 || quay && self.afloat {
                p = self.pos_abs;
                u *= -0.22;
                v = 0.0;
            }
        }
        if let Some((push, n)) = (w.obstacle)(p, self.alt, 2.3, false) {
            let push = push.sub(up.scale(push.dot(up)));
            p = p.add(push.scale((1.5 / push.len().max(1e-9)).min(1.0)));
            let (nu, nv) = (n.dot(head), n.dot(side));
            let into = u * nu + v * nv;
            if into < 0.0 {
                u -= into * nu;
                v -= into * nv;
            }
        }

        let bed_h = if w.on_moon { (w.surface)(p, self.alt).height_m } else { bed(p) };
        let trains = waves::trains(w.sea_up);
        let sea = |q: DVec3| waves::lift(&trains, q, w.time, -bed_h);
        let water = if bed_h < 0.0 && !w.on_moon { sea(p) } else { (w.surface)(p, self.alt).height_m };
        let float = water + self.kind.rest();
        let was_up = self.v_up;
        if self.alt > float + if self.afloat { 0.9 } else { 0.0 } {
            // Off a crest, or out of the sky
            self.afloat = false;
            self.v_up -= if w.on_moon { 1.62 } else { 9.81 } * dt;
            self.alt += self.v_up * dt;
            if self.alt <= float {
                self.splash = -self.v_up;
                self.v_up = if dives { self.v_up.max(-9.0) } else { 0.0 };
                self.afloat = true;
            }
        } else if dives {
            self.afloat = true;
            let climb = inp.vertical * if inp.boost { 11.0 } else { 5.5 };
            let climb = if climb > 0.0 { climb.max(inp.vertical * -self.alt * 0.12) } else { climb };
            self.v_up = toward(self.v_up, climb, 1.6, dt);
            self.alt += self.v_up * dt;
            // The bottom rises ahead: rise with it
            let floor = bed_h.max(bed(p.add(head.scale(u.signum() * 9.0)))) + KEEL;
            if self.alt < floor {
                self.alt = toward(self.alt, floor, 3.0, dt).max(bed_h + KEEL * 0.6);
                self.v_up = self.v_up.max(0.0);
            }
            if self.alt > float - 0.5 && self.v_up >= -0.2 {
                // Breaks surface and rides the swell
                self.alt = toward(self.alt, float, 3.5, dt).min(float + 0.5);
                self.v_up = self.v_up.min(1.0);
            }
        } else {
            self.afloat = true;
            self.v_up = 0.0;
            self.alt = if self.alt < float - 1.0 { self.alt + 7.0 * dt } else { toward(self.alt, float, 5.0, dt) };
        }

        // Pitch and roll with the waves, less of them deeper down
        let feel = if w.on_moon { 0.0 } else { (self.alt.min(0.0) / 5.0).exp() };
        let slope = |d: DVec3, l: f64| ((sea(p.add(d.scale(l))) - sea(p.sub(d.scale(l)))) / (2.0 * l)).atan() * feel;
        let trim = if dives { (self.v_up / (u.abs() + 7.0)).clamp(-0.5, 0.5) * 0.8 } else { 0.075 * (u / turbo).clamp(-0.3, 1.0) };
        let trim = if self.afloat { trim + slope(head, 6.0) } else { (self.v_up / (u.abs() + 12.0)).atan() * 0.5 };
        let fwd0 = self.fwd();
        let pitch = toward(fwd0.dot(up).clamp(-1.0, 1.0).asin(), trim, 3.2, dt);
        self.lean = toward(self.lean, -slope(side, 2.2) + self.turn * if dives { 0.35 } else { 0.40 } * (u.abs() / 20.0).min(1.0), 3.0, dt);

        let up = p.sub(c).normalize();
        let head = level(head, up);
        self.pos_abs = c.add(up.scale(r + self.alt));
        self.quat = attitude(head.scale(pitch.cos()).add(up.scale(pitch.sin())), up);
        self.speed_mps = u;
        self.above = self.alt - bed_h;
        self.vel = head.scale(u).add(head.cross(up).normalize().scale(v)).add(up.scale(self.v_up));
        self.spin = (self.spin + (0.15 + u.abs() * 0.12 + inp.forward.abs()) * u.signum() * dt).rem_euclid(1.0);
        let under = if dives { if self.alt < -3.4 { 1.0 } else if self.alt > -2.6 { 0.0 } else { self.cam_dip.round() } } else { 0.0 };
        self.cam_dip += (under - self.cam_dip).clamp(-dt / 0.35, dt / 0.35);
        self.cam_back = toward(self.cam_back, if self.boost { 1.0 } else { 0.0 }, 2.0, dt);
    }

    /// One step of the spaceship. It holds the speed set by its lever, and stands still in the air when that is at 0.
    pub fn fly<FS, FO>(&mut self, dt: f64, inp: &InputState, w: &Around<FS, FO>)
    where
        FS: Fn(DVec3, f64) -> SurfaceHit,
        FO: Fn(DVec3, f64, f64, bool) -> Option<(DVec3, DVec3)>,
    {
        let (c, r) = w.body();
        let up = self.pos_abs.sub(c).normalize();
        let rest = Craft::Space.rest();
        self.boost = inp.boost;
        self.splash = 0.0;

        // Lever, with a stop at 0 on the way back
        let f = inp.forward;
        if f.abs() < 0.05 {
            self.lever_stop = false;
        } else if !self.lever_stop {
            let was = self.lever;
            self.lever = (was + f * 0.75 * dt).clamp(-0.25, 1.0);
            if was * self.lever < 0.0 || was != 0.0 && self.lever == 0.0 {
                self.lever = 0.0;
                self.lever_stop = true;
            }
        }
        if inp.handbrake {
            self.lever = toward(self.lever, 0.0, 6.0, dt);
            if self.lever.abs() < 0.01 { self.lever = 0.0; }
        }

        // Attitude: by mouse and keys, around the zenith near the ground
        let low = w.auto_level && self.alt < 25_000.0;
        let about = if low && self.fwd().dot(up).abs() < 0.9 { up } else { self.up() };
        self.turn = toward(self.turn, inp.strafe * 0.85, 3.0, dt);
        let mut q = DQuat::from_axis_angle(about, -self.turn * dt - inp.look_dx).mul(self.quat).normalize();
        let right = q.rotate_vec(DVec3::X);
        let nod = DQuat::from_axis_angle(right, -inp.look_dy).mul(q).normalize();
        let steep = nod.rotate_vec(DVec3::Z.neg()).dot(up).abs();
        if !low || steep < 0.985 || steep < self.fwd().dot(up).abs() {
            q = nod;
        }
        let ahead = q.rotate_vec(DVec3::Z.neg());
        if inp.roll_in.abs() > 1e-6 {
            q = DQuat::from_axis_angle(ahead, inp.roll_in * 1.5 * dt).mul(q).normalize();
        } else if low {
            let flat = ahead.cross(up);
            if flat.len_sq() > 1e-3 {
                let (flat, cr) = (flat.normalize(), q.rotate_vec(DVec3::X));
                let err = cr.cross(flat).dot(ahead).atan2(cr.dot(flat));
                q = DQuat::from_axis_angle(ahead, err * (1.0 - (-2.6 * dt).exp())).mul(q).normalize();
            }
        }
        // Level out to land
        if self.above < rest + 25.0 && self.lever.abs() < 0.05 && inp.look_dy.abs() < 1e-6 {
            let slow = 1.0 - (-if self.grounded { 6.0 } else { 0.9 } * dt).exp();
            q = q.slerp(attitude(level(q.rotate_vec(DVec3::Z.neg()), up), up), slow).normalize();
        }
        self.quat = q;
        let (ahead, right) = (self.fwd(), self.right());
        let twist = (inp.look_dx / dt.max(0.001)).clamp(-1.5, 1.5) * 0.25;
        self.lean = toward(self.lean, if self.grounded { 0.0 } else { (self.turn * 0.55 + twist).clamp(-0.6, 0.6) }, 3.5, dt);

        // The more room, the faster
        let boost = if inp.boost { 4.0 } else { 1.0 };
        let top = ((w.room * 0.6).clamp(60.0, 2.8e7) * boost).min(4.0e7);
        let lift_axis = if low { up } else { self.up() };
        let climb = inp.vertical * (top * 0.35).max(9.0);
        let mut goal = ahead.scale(self.lever * top).add(lift_axis.scale(climb));
        let gap = self.above - rest;
        if gap < 4.0 && self.lever.abs() > 0.02 && inp.vertical > -0.1 {
            goal = goal.add(up.scale(6.0));
        }
        self.vel = self.vel.lerp(goal, 1.0 - (-if inp.handbrake { 4.0 } else { 1.7 } * dt).exp());
        let fast = self.vel.len();
        // The planet comes up faster than the engines could brake
        if fast > top * 1.2 && self.above > 200.0 {
            self.vel = self.vel.scale(top * 1.2 / fast);
        }
        let sink = self.vel.dot(up);
        let safe = -(gap.max(0.0) * 1.1).max(1.3);
        if gap < 120.0 && sink < safe {
            self.vel = self.vel.add(up.scale(safe - sink));
        }
        let mut p = self.pos_abs.add(self.vel.scale(dt));
        if self.above < 900.0 || w.room < 900.0 {
            if let Some((push, n)) = (w.obstacle)(p, p.dist(c) - r, 2.8, false) {
                p = p.add(push.scale((4.0 / push.len().max(1e-9)).min(1.0)));
                let into = self.vel.dot(n);
                if into < 0.0 {
                    self.vel = self.vel.sub(n.scale(into * 1.1));
                }
            }
        }
        let up = p.sub(c).normalize();
        let mut alt = p.dist(c) - r;
        let ground = (w.surface)(p, alt).height_m;
        self.grounded = false;
        if alt < ground + rest + 0.02 {
            // Out of the water or a slope in no single jerk
            alt = if alt < ground + rest - 1.0 { alt + 30.0 * dt } else { ground + rest };
            self.grounded = self.lever <= 0.02 && inp.vertical < 0.1 && alt >= ground + rest - 0.02;
            self.vel = self.vel.sub(up.scale(self.vel.dot(up).min(0.0)));
            if self.grounded {
                self.vel = self.vel.scale((-4.0 * dt).exp());
            }
        }
        self.pos_abs = c.add(up.scale(r + alt));
        self.alt = alt;
        self.above = alt - ground;
        self.v_up = self.vel.dot(up);
        self.speed_mps = self.vel.len();
        let out = if self.above < 45.0 && self.speed_mps < 90.0 { 1.0 } else { 0.0 };
        self.legs += (out - self.legs).clamp(-dt / 0.9, dt / 0.9);
        self.cam_back = toward(self.cam_back, self.lever.max(0.0) * 0.5 + if inp.boost && self.lever > 0.05 { 1.0 } else { 0.0 }, 1.8, dt);
    }

    /// `(camera, looks at, up)` behind the hull, `k` times as far as usual.
    pub fn chase(&self, k: f64, zenith: DVec3) -> (DVec3, DVec3, DVec3) {
        if self.kind == Craft::Space {
            let (f, u) = (self.fwd(), self.up());
            let d = 21.0 + 7.0 * self.cam_back;
            let at = self.pos_abs.sub(f.scale(d * k)).add(u.scale(5.6 * k));
            return (at, self.pos_abs.add(f.scale(16.0)).add(u.scale(1.5)), u);
        }
        let (d, h, tilt) = if self.kind == Craft::Sub { (17.0, 1.4, 0.22) } else { (17.5, 2.0, 0.24) };
        let back = DQuat::from_axis_angle(zenith, self.cam_yaw).rotate_vec(level(self.fwd(), zenith)).neg();
        let a = tilt - self.cam_pitch;
        let d = (d + 4.0 * self.cam_back) * k;
        let look = self.pos_abs.add(zenith.scale(h));
        (look.add(back.scale(d * a.cos())).add(zenith.scale(d * a.sin())), look.sub(back.scale(4.0)), zenith)
    }

    /// `(eye, attitude)` of whoever steers.
    pub fn eye(&self) -> (DVec3, DQuat) {
        let e = match self.kind {
            Craft::Ship => [0.0, 2.85, 3.5],
            Craft::Sub => [0.0, 0.5, 8.6],
            _ => [0.0, 0.75, 7.4],
        };
        let (f, r) = (self.fwd(), self.right());
        let u = self.up();
        let look = DQuat::from_axis_angle(u, self.cam_yaw).mul(DQuat::from_axis_angle(r, self.cam_pitch));
        (self.pos_abs.add(r.scale(e[0])).add(u.scale(e[1])).add(f.scale(e[2])), look.mul(self.quat).normalize())
    }
}
