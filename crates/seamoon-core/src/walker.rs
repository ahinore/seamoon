//! The player on foot: walks, runs, jumps, wades and climbs stairs, with a camera that never leaves the open.

use crate::math::{DQuat, DVec3};
use crate::moon::R_MOON;
use crate::road_net::SurfaceHit;
use crate::terrain::{terrain_height, R_EARTH};

/// Half the shoulder width.
pub const BODY_R: f64 = 0.32;
const EYE_M: f64 = 1.60;
const WALK: f64 = 2.0;
const RUN: f64 = 6.2;
/// Highest step taken without jumping.
const STEP_M: f64 = 0.62;
/// Highest edge to climb onto out of a jump.
const CLIMB_M: f64 = 0.75;
/// Take-off speed: 1.6 m high on Earth, 3.7 m on the Moon.
const JUMP: (f64, f64) = (5.6, 3.45);
const CAM_M: f64 = 3.6;

#[derive(Clone, Copy, Debug, Default)]
pub struct WalkInput {
    pub forward: f64,
    pub strafe: f64,
    /// Turn by keyboard, -1..1.
    pub turn: f64,
    pub run: bool,
    pub jump: bool,
    pub look_dx: f64,
    pub look_dy: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct WalkerState {
    /// Between the feet.
    pub pos_abs: DVec3,
    /// Where the body faces, and where the player looks (both level).
    pub face: DVec3,
    pub heading: DVec3,
    pub pitch: f64,
    pub vel: DVec3,
    pub vel_up: f64,
    pub alt: f64,
    pub grounded: bool,
    pub swimming: bool,
    /// Phase and reach of the stride, for the animation.
    pub stride: f64,
    pub swing: f64,
    pub cam_dist: f64,
    pub(crate) on_bridge: bool,
    jump_held: bool,
}

impl Default for WalkerState {
    fn default() -> Self {
        WalkerState {
            pos_abs: DVec3::ZERO, face: DVec3::X, heading: DVec3::X, pitch: -0.12, vel: DVec3::ZERO, vel_up: 0.0, alt: 0.0,
            grounded: true, swimming: false, stride: 0.0, swing: 0.0, cam_dist: CAM_M, on_bridge: false, jump_held: true,
        }
    }
}

fn level(v: DVec3, up: DVec3) -> DVec3 {
    let h = v.sub(up.scale(v.dot(up)));
    if h.len_sq() > 1e-9 { h.normalize() } else { (if up.y.abs() < 0.92 { DVec3::Y } else { DVec3::X }).cross(up).normalize() }
}

/// Height of the ground under a walker, and whether they swim. Off the beach people wade until they float.
fn footing<F: Fn(DVec3, f64) -> SurfaceHit>(p: DVec3, alt: f64, on_moon: bool, surface: &F) -> (SurfaceHit, bool) {
    let mut hit = surface(p, alt + 0.3);
    if !on_moon && !hit.is_road && hit.height_m.abs() < 0.05 {
        let d = p.normalize();
        let bed = terrain_height(d.x, d.y, d.z, 5.45);
        if bed < 0.0 {
            hit.height_m = bed.max(-1.15);
            return (hit, bed < -0.8);
        }
    }
    (hit, false)
}

impl WalkerState {
    /// Start with the feet at `pos`; high above the ground that means falling.
    pub fn reset_at<F: Fn(DVec3, f64) -> SurfaceHit>(&mut self, pos: DVec3, fwd: DVec3, on_moon: bool, center: DVec3, surface: &F) {
        let c = if on_moon { center } else { DVec3::ZERO };
        let r = if on_moon { R_MOON } else { R_EARTH };
        let up = pos.sub(c).normalize();
        let (hit, swimming) = footing(pos, pos.dist(c) - r, on_moon, surface);
        *self = WalkerState {
            pos_abs: c.add(up.scale(r + hit.height_m)), face: level(fwd, up), heading: level(fwd, up), alt: hit.height_m,
            on_bridge: hit.is_bridge, swimming, ..Default::default()
        };
        let alt = pos.dist(c) - r;
        if alt > hit.height_m + 1.0 {
            self.pos_abs = pos;
            self.alt = alt;
            self.grounded = false;
            self.on_bridge = false;
            self.swimming = false;
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step<FS, FO>(&mut self, dt: f64, inp: &WalkInput, third_person: bool, on_moon: bool, center: DVec3, surface: &FS, obstacle: &FO)
    where
        FS: Fn(DVec3, f64) -> SurfaceHit,
        FO: Fn(DVec3, f64, f64, bool) -> Option<(DVec3, DVec3)>,
    {
        let (c, r) = if on_moon { (center, R_MOON) } else { (DVec3::ZERO, R_EARTH) };
        let up = self.pos_abs.sub(c).normalize();
        self.heading = level(DQuat::from_axis_angle(up, -inp.look_dx - inp.turn * 2.0 * dt).rotate_vec(level(self.heading, up)), up);
        self.pitch = (self.pitch - inp.look_dy).clamp(-1.35, 1.25);
        let right = self.heading.cross(up).normalize();

        let mut wish = self.heading.scale(inp.forward).add(right.scale(inp.strafe));
        if wish.len() > 1.0 {
            wish = wish.normalize();
        }
        let pace = if self.swimming { 1.3 } else if inp.run { RUN } else { WALK };
        let grip = if self.grounded { 11.0 } else { 4.0 };
        self.vel = self.vel.sub(up.scale(self.vel.dot(up))).lerp(wish.scale(pace), 1.0 - (-grip * dt).exp());

        if inp.jump && !self.jump_held && self.grounded && !self.swimming {
            self.vel_up = if on_moon { JUMP.1 } else { JUMP.0 };
            self.grounded = false;
        }
        self.jump_held = inp.jump;

        let mut p = self.pos_abs.add(self.vel.scale(dt));
        // Twice, for corners
        for _ in 0..2 {
            let Some((push, n)) = obstacle(p, self.alt, BODY_R, self.on_bridge) else { break };
            let push = push.sub(up.scale(push.dot(up)));
            p = p.add(push.scale((0.8 / push.len().max(1e-9)).min(1.0)));
            let into = self.vel.dot(n);
            if into < 0.0 {
                self.vel = self.vel.sub(n.scale(into));
            }
        }
        let (mut hit, mut swimming) = footing(p, self.alt, on_moon, surface);
        if hit.height_m - self.alt > if self.grounded { STEP_M } else { CLIMB_M } {
            // A wall or a ledge
            p = self.pos_abs;
            self.vel = DVec3::ZERO;
            (hit, swimming) = footing(p, self.alt, on_moon, surface);
        }
        self.swimming = swimming;
        self.on_bridge = hit.is_bridge;
        let ground = hit.height_m;
        if self.grounded {
            if self.alt - ground > STEP_M {
                self.grounded = false;
                self.vel_up = 0.0;
            } else {
                self.alt += (ground - self.alt) * (1.0 - (-20.0 * dt).exp());
            }
        }
        if !self.grounded {
            let was = self.alt;
            self.vel_up -= if on_moon { 1.62 } else { 9.81 } * dt;
            if !on_moon {
                // Air resistance, less of it higher up
                self.vel_up = self.vel_up.max(-55.0 * (self.alt.max(0.0) / 17_000.0).min(6.0).exp());
            }
            self.alt += self.vel_up * dt;
            if let Some(top) = hit.ceiling_m.filter(|t| self.alt + 1.8 > *t && self.vel_up > 0.0) {
                self.alt = (top - 1.8).max(ground);
                self.vel_up = 0.0;
            }
            if self.alt <= ground {
                // From below an edge: pull up onto it, not in one jerk
                self.alt = if was < ground { was } else { ground };
                self.vel_up = 0.0;
                self.grounded = true;
            }
        }
        let up = p.sub(c).normalize();
        self.pos_abs = c.add(up.scale(r + self.alt));

        let speed = self.vel.len();
        let aim = if !third_person { self.heading } else if speed > 0.25 { self.vel.scale(1.0 / speed) } else { self.face };
        let turned = level(self.face, up).lerp(level(aim, up), 1.0 - (-12.0 * dt).exp());
        // Exactly about face: start turning to one side
        self.face = level(if turned.len() < 0.05 { right } else { turned }, up);
        self.stride = (self.stride + speed * dt * if speed > 3.5 { 2.3 } else { 3.9 }).rem_euclid(std::f64::consts::TAU);
        let reach = if self.grounded { (speed / WALK).min(1.0) * 0.5 + ((speed - WALK) / RUN).clamp(0.0, 1.0) * 0.6 } else { 0.7 };
        self.swing += (reach - self.swing) * (1.0 - (-10.0 * dt).exp());
    }

    /// `(position, view direction, up)`. The camera behind the walker moves in where something is in its way.
    /// `back`: seen from behind, at this many times the usual distance.
    #[allow(clippy::too_many_arguments)]
    pub fn camera<FS, FO>(&mut self, dt: f64, back: Option<f64>, on_moon: bool, center: DVec3, surface: &FS, obstacle: &FO) -> (DVec3, DVec3, DVec3)
    where
        FS: Fn(DVec3, f64) -> SurfaceHit,
        FO: Fn(DVec3, f64, f64, bool) -> Option<(DVec3, DVec3)>,
    {
        let (c, r) = if on_moon { (center, R_MOON) } else { (DVec3::ZERO, R_EARTH) };
        let up = self.pos_abs.sub(c).normalize();
        let view = self.heading.scale(self.pitch.cos()).add(up.scale(self.pitch.sin()));
        let Some(back) = back else {
            return (self.pos_abs.add(up.scale(EYE_M)).add(self.heading.scale(0.08)), view, up);
        };
        let far = CAM_M * back;
        let head = self.pos_abs.add(up.scale(1.52));
        let mut free = 0.3;
        // Coming closer takes a moment as well
        let reach = far.max(self.cam_dist);
        while free < reach {
            let d = (free + if free < 6.0 { 0.3 } else { 0.5 }).min(reach);
            let q = head.sub(view.scale(d));
            let alt = q.dist(c) - r;
            let hit = surface(q, alt);
            let blocked = alt < hit.height_m + 0.2
                || hit.ceiling_m.is_some_and(|t| alt > t - 0.15)
                || obstacle(q.sub(up.scale(0.9)), alt - 0.9, 0.15, false).is_some();
            if blocked {
                break;
            }
            free = d;
        }
        let d = self.cam_dist;
        self.cam_dist = free.min(if d > far { far + (d - far) * (-3.0 * dt).exp() } else { far.min(d + (4.0 + 2.0 * d) * dt) });
        (head.sub(view.scale(self.cam_dist)), view, up)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ground(h: impl Fn(f64) -> f64) -> impl Fn(DVec3, f64) -> SurfaceHit {
        move |p, _| SurfaceHit { height_m: h(p.x), is_road: true, is_bridge: false, ceiling_m: None, grip_mu: 1.0 }
    }

    #[test]
    fn walks_climbs_steps_and_stops_at_walls() {
        let none = |_: DVec3, _: f64, _: f64, _: bool| None;
        // A kerb at 3 m, a cliff at 8 m
        let g = ground(|x| 50.0 + if x > 3.0 { 0.2 } else { 0.0 } + if x > 8.0 { 3.0 } else { 0.0 });
        let mut w = WalkerState::default();
        w.reset_at(DVec3::Y.scale(R_EARTH + 50.5), DVec3::X, false, DVec3::ZERO, &g);
        assert!((w.alt - 50.0).abs() < 1e-6);
        let go = WalkInput { forward: 1.0, ..Default::default() };
        for _ in 0..180 {
            w.step(1.0 / 60.0, &go, true, false, DVec3::ZERO, &g, &none);
        }
        assert!((4.5..6.5).contains(&w.pos_abs.x) && (w.alt - 50.2).abs() < 0.01, "{:?}", w.pos_abs.x);
        for _ in 0..240 {
            w.step(1.0 / 60.0, &go, true, false, DVec3::ZERO, &g, &none);
        }
        assert!((7.5..8.01).contains(&w.pos_abs.x), "stopped at {}", w.pos_abs.x);
        // Jump about 1.6 m high and land again
        let mut top: f64 = 0.0;
        for k in 0..90 {
            w.step(1.0 / 60.0, &WalkInput { jump: k > 2, ..Default::default() }, true, false, DVec3::ZERO, &g, &none);
            top = top.max(w.alt - 50.2);
        }
        assert!((1.45..1.75).contains(&top) && w.grounded, "jumped {top} m");
        // From the track onto a platform, 1.6 m, only with a jump
        let g2 = move |p: DVec3, alt: f64| {
            let top = if p.x > 3.0 && alt > 51.6 - 0.65 { 51.6 } else { 50.0 };
            SurfaceHit { height_m: top, is_road: true, is_bridge: false, ceiling_m: None, grip_mu: 1.0 }
        };
        let wall = |p: DVec3, alt: f64, r: f64, _: bool| (p.x > 3.0 - r && alt < 51.6 - 0.55).then(|| (DVec3::X.scale(3.0 - r - p.x), DVec3::X.scale(-1.0)));
        for jump in [false, true] {
            let mut j = WalkerState::default();
            j.reset_at(DVec3::Y.scale(R_EARTH + 50.0), DVec3::X, false, DVec3::ZERO, &g2);
            for k in 0..300 {
                j.step(1.0 / 60.0, &WalkInput { forward: 1.0, jump: jump && k % 80 == 60, ..Default::default() }, true, false, DVec3::ZERO, &g2, &wall);
            }
            assert_eq!(j.pos_abs.x > 3.0 && (j.alt - 51.6).abs() < 0.05, jump, "x {} alt {}", j.pos_abs.x, j.alt);
        }
        // Let go in the air: fall, faster and faster, and land
        let mut f = WalkerState::default();
        f.reset_at(DVec3::Y.scale(R_EARTH + 1050.0), DVec3::X, false, DVec3::ZERO, &g);
        assert!(!f.grounded && (f.alt - 1050.0).abs() < 1e-3);
        let mut secs = 0.0;
        while !f.grounded && secs < 60.0 {
            f.step(1.0 / 60.0, &WalkInput::default(), true, false, DVec3::ZERO, &g, &none);
            secs += 1.0 / 60.0;
        }
        assert!((f.alt - 50.0).abs() < 1e-6 && (18.0..25.0).contains(&secs), "fell for {secs} s to {}", f.alt);
        let (cam, view, _) = w.camera(1.0, Some(1.0), false, DVec3::ZERO, &g, &none);
        assert!(cam.x < w.pos_abs.x - 3.0 && view.x > 0.9);
    }
}
