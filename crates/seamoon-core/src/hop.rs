//! Flight from wherever the player is to a town: straight up first, a quick arc over the globe, and down to a
//! place from which the town lies ahead.

use crate::math::{smoothstep, DQuat, DVec3};
use crate::settlement::CityHubInfo;
use crate::terrain::{terrain_height, R_EARTH};

#[derive(Clone, Copy, Debug)]
pub struct Hop {
    pub hub: CityHubInfo,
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
    quat: DQuat,
    aim: DVec3,
    /// Share of the way covered at every `1 / LEGS` of the time.
    way: [f64; LEGS + 1],
    t: f64,
    pub duration: f64,
}

const LEGS: usize = 64;

fn ground(d: DVec3) -> f64 {
    terrain_height(d.x, d.y, d.z, 0.0).max(0.0)
}

fn look(fwd: DVec3, up: DVec3) -> DQuat {
    let f = fwd.normalize();
    let r = f.cross(up).normalize();
    DQuat::from_basis(r, r.cross(f).normalize(), f.neg())
}

impl Hop {
    pub fn new(cam: DVec3, quat: DQuat, hub: CityHubInfo) -> Hop {
        let from = cam.normalize();
        let c = hub.dir;
        // Come to rest short of the town, on the side one arrives from
        let mut back = from.sub(c.scale(from.dot(c)));
        if back.len() * R_EARTH < 150.0 || from.dot(c) < -0.9999 {
            back = hub.east.add(hub.north).scale(-1.0);
        }
        let short = (hub.radius * 0.75 + 700.0) / R_EARTH;
        let to = c.scale(short.cos()).add(back.normalize().scale(short.sin())).normalize();
        let base = ground(c);
        let (g0, g1) = (ground(from), ground(to));
        let h1 = (base - g1 + (80.0 + hub.radius * 0.22).clamp(110.0, 260.0)).max(120.0);
        let mut axis = from.cross(to);
        if axis.len() < 1e-9 {
            axis = from.cross(hub.north);
        }
        let ang = from.cross(to).len().atan2(from.dot(to));
        let far = ang * R_EARTH;
        let h0 = (cam.len() - R_EARTH - g0).max(1.0);
        let mut hop = Hop {
            hub, from, axis: axis.normalize(), ang, g0, g1, h0, h1,
            peak: (far * 0.28).clamp(700.0, 1.5e6).max(h0).max(h1 + 500.0),
            way: [0.0; LEGS + 1], quat, aim: c.scale(R_EARTH + base + (30.0 + hub.radius * 0.1).min(110.0)), t: 0.0,
            duration: 6.0 + 2.2 * (1.0 + far * 1e-3).log10(),
        };
        // The higher the faster: the ground always seems to pass at about the same pace
        const FINE: usize = 16;
        for i in 0..LEGS {
            let part: f64 = (0..FINE).map(|k| hop.pace((i as f64 + (k as f64 + 0.5) / FINE as f64) / LEGS as f64)).sum();
            hop.way[i + 1] = hop.way[i] + part / (FINE * LEGS) as f64;
        }
        hop
    }

    /// Height above the ground at the ends, before any mountain. It changes by the same factor every moment, which looks
    /// steady from the ground up to orbit.
    fn height(&self, u: f64) -> f64 {
        let end = if u < 0.5 { self.h0 } else { self.h1 } + 150.0;
        let v = if u < 0.5 { smoothstep(0.0, 0.47, u) } else { 1.0 - smoothstep(0.53, 1.0, u) };
        (end.ln() + (self.peak.ln() - end.ln()) * v).exp() - 150.0
    }

    /// Speed over ground, and next to none between the houses.
    fn pace(&self, u: f64) -> f64 {
        let h = self.height(u).max(0.0);
        h * h / (h + 500.0)
    }

    fn share(&self, u: f64) -> f64 {
        let i = ((u * LEGS as f64) as usize).min(LEGS - 1);
        let x = u * LEGS as f64 - i as f64;
        let (a, b) = (self.way[i], self.way[i + 1]);
        let slope = |i: usize| self.pace(i as f64 / LEGS as f64) / LEGS as f64;
        let (x2, x3) = (x * x, x * x * x);
        let y = a * (2.0 * x3 - 3.0 * x2 + 1.0) + slope(i) * (x3 - 2.0 * x2 + x) + b * (3.0 * x2 - 2.0 * x3) + slope(i + 1) * (x3 - x2);
        y / self.way[LEGS]
    }

    /// Next pose of the camera, and whether it has arrived.
    pub fn step(&mut self, dt: f64) -> (DVec3, DQuat, bool) {
        self.t += dt;
        let u = (self.t / self.duration).min(1.0);
        let dir = DQuat::from_axis_angle(self.axis, self.ang * self.share(u)).rotate_vec(self.from).normalize();
        let h = self.height(u) + self.g0 + (self.g1 - self.g0) * smoothstep(0.2, 0.8, u);
        // Never through a mountain
        let floor = ground(dir) + 90.0 * smoothstep(0.0, 0.12, u);
        let w = 40.0;
        let h = if u >= 1.0 { self.g1 + self.h1 } else { 0.5 * (h + floor + ((h - floor).powi(2) + w * w * smoothstep(0.0, 0.1, u) * (1.0 - smoothstep(0.9, 1.0, u))).sqrt()) };
        let pos = dir.scale(R_EARTH + h);
        let high = smoothstep(0.0, 0.32, u) * (1.0 - smoothstep(0.55, 0.92, u));
        let pitch = -(6.0 + 34.0 * high).to_radians();
        let ahead = self.axis.cross(dir).normalize();
        let cruise = look(ahead.scale(pitch.cos()).add(dir.scale(pitch.sin())), dir);
        let q = self.quat.slerp(cruise, smoothstep(0.02, 0.34, u));
        let q = q.slerp(look(self.aim.sub(pos), dir), smoothstep(0.60, 0.94, u));
        (pos, q, u >= 1.0)
    }

    pub fn label(&self) -> String {
        let u = self.t / self.duration;
        let what = if u < 0.35 { "上昇中" } else if u < 0.62 { "飛行中" } else { "降下中" };
        format!("{}へ{what}", self.hub.name())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flight::{FlightMode, FlightSim, InputState};
    use crate::settlement::city_near;

    /// Up, over and down to the next town and to the other side of the globe, without a jolt or a mountain in the way.
    #[test]
    fn flies_smoothly_to_any_town() {
        for (lat, lon) in [(30.7, -109.9), (32.5, 137.7), (44.36, -120.58), (-20.0, 30.0)] {
            let hub = city_near(lat, lon);
            let mut sim = FlightSim::new();
            sim.teleport_earth(44.3622, -120.5789, 320.0, 110.0, -8.0);
            let start = sim.cam_abs;
            let sun = sim.sun_dir().dot(sim.local_up());
            sim.fly_to(hub);
            let (mut top, mut n) = (0.0f64, 0);
            let (mut last, mut fwd) = (sim.cam_abs, sim.cam_fwd());
            while sim.mode == FlightMode::Hop {
                sim.step(1.0 / 60.0, &InputState::default());
                n += 1;
                let h = sim.cam_abs.len() - R_EARTH;
                assert!(h > ground(sim.cam_abs.normalize()) + 1.0, "under ground at step {n}");
                top = top.max(h);
                let turn = sim.cam_fwd().dot(fwd).clamp(-1.0, 1.0).acos().to_degrees();
                // Straight up first
                if h < ground(start.normalize()) + 90.0 && n < 200 {
                    assert!(sim.cam_abs.normalize().dist(start.normalize()) * R_EARTH < 25.0, "drifts away at step {n}");
                }
                assert!(turn < 2.5, "turned {turn} degrees at step {n}");
                // Distances grow with the height one looks from
                let gone = sim.cam_abs.dist(last);
                assert!(gone < 12.0 + h * 0.18, "{gone} m at height {h}, step {n}");
                (last, fwd) = (sim.cam_abs, sim.cam_fwd());
                assert!(n < 60 * 25);
            }
            let to = hub.dir.scale(R_EARTH + ground(hub.dir) + 60.0).sub(sim.cam_abs);
            println!("HOP {} {:.1} s, top {:.0} km, ends {:.0} m away", hub.name(), n as f64 / 60.0, top * 1e-3, to.len());
            assert!(sim.mode == FlightMode::Free && to.len() < hub.radius + 1200.0);
            assert!(to.normalize().dot(sim.cam_fwd()) > 0.97);
            assert!((sim.sun_dir().dot(sim.local_up()) - sun).abs() < 0.02, "the time of day changed");
        }
    }
}
