//! 3D Reynolds Boids Migratory Bird Flock Simulation (Earth Sky & Coastal Flocks).
//!
//! Simulates multiple independent flocks of migratory birds / coastal seagulls soaring across
//! the player's sky with authentic emergent Boids intelligence:
//! - **Separation**: smooth repulsion preventing mid-air bird collisions
//! - **Alignment**: synchronized flock heading & coordinated banked turns
//! - **Cohesion + Migratory Stream**: cohesive V-ribbon flight along sweeping sky corridors
//! - **Terrain & Ocean Floor Avoidance**: guaranteed safe altitude above hills, cities & sea
//! - **Dynamic Aircraft/Buggy Evasion**: flocks scatter gracefully if the player approaches
//! - **Climb-Coupled Wing Flap Phase**: faster wingbeats while climbing, gliding poise while descending!

use crate::math::DVec3;
use crate::terrain::{terrain_height, R_EARTH};

const NUM_FLOCKS: usize = 4;
const BIRDS_PER_FLOCK: usize = 18;
pub const TOTAL_BOID_BIRDS: usize = NUM_FLOCKS * BIRDS_PER_FLOCK;

#[derive(Clone, Copy, Debug)]
pub struct BoidBird {
    pub pos_abs: DVec3,
    pub vel: DVec3,
    pub up: DVec3,
    pub flock_id: u8,
    pub flap_phase: f32,
    pub scale: f32,
    pub tint: [f32; 3],
    /// Height of the land or sea below, as it was a moment ago.
    ground: f64,
}

#[derive(Clone, Copy, Debug)]
struct FlockAnchor {
    dir: DVec3,
    alt_m: f64,
    orbit_ang: f64,
    orbit_speed: f64,
    orbit_radius_m: f64,
    coastal: bool,
}

pub struct BirdFlockSim {
    pub birds: Vec<BoidBird>,
    flocks: [FlockAnchor; NUM_FLOCKS],
    initialized: bool,
    rng: u64,
    /// Who looks down next.
    turn: usize,
}

/// So many birds a step look how high they are over the land: everyone comes round within half a second.
const LOOK_DOWN: usize = 3;

fn land_below(d: DVec3) -> f64 {
    crate::settlement::roughly(|| terrain_height(d.x, d.y, d.z, 25.0)).max(0.0)
}

impl Default for BirdFlockSim {
    fn default() -> Self {
        Self::new()
    }
}

impl BirdFlockSim {
    pub fn new() -> Self {
        let dummy = FlockAnchor {
            dir: DVec3::Y,
            alt_m: 120.0,
            orbit_ang: 0.0,
            orbit_speed: 0.05,
            orbit_radius_m: 180.0,
            coastal: false,
        };
        Self {
            birds: Vec::with_capacity(TOTAL_BOID_BIRDS),
            flocks: [dummy; NUM_FLOCKS],
            initialized: false,
            rng: 0x517c_c1b7_2722_0a95,
            turn: 0,
        }
    }

    #[inline]
    fn rand01(&mut self) -> f64 {
        let mut x = self.rng;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng = x;
        ((x >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    fn respawn_flock(&mut self, fi: usize, cam_abs: DVec3, cam_fwd: DVec3) {
        let up = cam_abs.normalize();
        let ref_a = if up.y.abs() < 0.94 { DVec3::Y } else { DVec3::X };
        let east = ref_a.cross(up).normalize();
        let north = up.cross(east).normalize();

        // Place flock ahead & around the player's viewing hemisphere (`75..320 m` away, visible in sky!)
        let mut h_fwd = cam_fwd.sub(up.scale(cam_fwd.dot(up)));
        if h_fwd.len_sq() < 1e-4 {
            h_fwd = north;
        } else {
            h_fwd = h_fwd.normalize();
        }
        let h_right = h_fwd.cross(up).normalize();

        let spread_ang = (fi as f64 - 1.5) * 0.62 + (self.rand01() - 0.5) * 0.45;
        let dist_m = 70.0 + (fi as f64) * 58.0 + self.rand01() * 55.0;
        let off = h_fwd
            .scale(spread_ang.cos() * dist_m)
            .add(h_right.scale(spread_ang.sin() * dist_m));
        let f_dir = up.add(off.scale(1.0 / R_EARTH)).normalize();
        let gh = land_below(f_dir);
        let coastal = gh < 25.0;
        let base_alt = gh.max(0.0) + 34.0 + (fi as f64) * 24.0 + self.rand01() * 35.0;

        let orbit_ang = self.rand01() * std::f64::consts::TAU;
        let orbit_dir = if fi % 2 == 0 { 1.0 } else { -1.0 };
        self.flocks[fi] = FlockAnchor {
            dir: f_dir,
            alt_m: base_alt,
            orbit_ang,
            orbit_speed: orbit_dir * (0.055 + 0.025 * self.rand01()),
            orbit_radius_m: 115.0 + 45.0 * (fi as f64) + 35.0 * self.rand01(),
            coastal,
        };

        let center = f_dir.scale(R_EARTH + base_alt);
        let tangent = h_fwd
            .scale(orbit_ang.cos())
            .add(h_right.scale(orbit_ang.sin()))
            .normalize();
        let side_v = tangent.cross(f_dir).normalize();

        let start = fi * BIRDS_PER_FLOCK;
        for bi in 0..BIRDS_PER_FLOCK {
            // Subtle V-formation initial seed with organic jitter
            let rank = (bi / 2) as f64;
            let wing_side = if bi % 2 == 0 { 1.0 } else { -1.0 };
            let px = center
                .sub(tangent.scale(rank * 4.2 + self.rand01() * 5.0))
                .add(side_v.scale(wing_side * (rank * 3.6 + 2.0 + self.rand01() * 4.0)))
                .add(f_dir.scale((self.rand01() - 0.5) * 8.0));
            let spd = 15.5 + self.rand01() * 3.0;
            let vel = tangent
                .scale(spd)
                .add(side_v.scale((self.rand01() - 0.5) * 2.0));
            let tint = if coastal {
                [0.95, 0.96, 0.98] // crisp white coastal seagulls
            } else if fi % 2 == 0 {
                [0.94, 0.93, 0.90] // migratory snow geese / swans
            } else {
                [0.44, 0.40, 0.36] // wild migratory geese / cranes
            };
            let bird = BoidBird {
                pos_abs: px,
                vel,
                up: f_dir,
                flock_id: fi as u8,
                flap_phase: (self.rand01() * std::f64::consts::TAU) as f32,
                scale: (0.85 + self.rand01() * 0.35) as f32,
                tint,
                ground: gh.max(0.0),
            };
            if start + bi < self.birds.len() {
                self.birds[start + bi] = bird;
            } else {
                self.birds.push(bird);
            }
        }
    }

    /// Step all 3D Boids migratory flocks forward by `dt` seconds.
    pub fn step(&mut self, dt: f64, cam_abs: DVec3, cam_fwd: DVec3, craft_pos: DVec3, on_moon: bool) {
        let alt_m = cam_abs.len() - R_EARTH;
        if on_moon || alt_m > 3_200.0 {
            return;
        }
        if !self.initialized || self.birds.len() != TOTAL_BOID_BIRDS {
            self.birds.clear();
            for fi in 0..NUM_FLOCKS {
                self.respawn_flock(fi, cam_abs, cam_fwd);
            }
            self.initialized = true;
        }

        let dt_c = dt.clamp(0.001, 0.05);

        // 1. Advance each flock's migratory soaring waypoint & recycle distant flocks smoothly ahead of player!
        for fi in 0..NUM_FLOCKS {
            let anchor_pos = self.flocks[fi].dir.scale(R_EARTH + self.flocks[fi].alt_m);
            if anchor_pos.dist(cam_abs) > 780.0 {
                self.respawn_flock(fi, cam_abs, cam_fwd);
                continue;
            }
            self.flocks[fi].orbit_ang =
                (self.flocks[fi].orbit_ang + self.flocks[fi].orbit_speed * dt_c).rem_euclid(std::f64::consts::TAU);
        }

        // To know the land takes long, and it hardly changes on the few metres they fly meanwhile
        for _ in 0..LOOK_DOWN {
            let b = &mut self.birds[self.turn];
            let u = b.pos_abs.normalize();
            b.ground = land_below(u);
            self.turn = (self.turn + 1) % TOTAL_BOID_BIRDS;
        }

        // Snapshot positions & velocities for clean simultaneous Reynolds Boids evaluation
        let prev = self.birds.clone();

        for fi in 0..NUM_FLOCKS {
            let f = self.flocks[fi];
            let f_up = f.dir;
            let ref_a = if f_up.y.abs() < 0.94 { DVec3::Y } else { DVec3::X };
            let f_east = ref_a.cross(f_up).normalize();
            let f_north = f_up.cross(f_east).normalize();
            // Sweeping figure-8 / elliptical migratory soaring target
            let ang = f.orbit_ang;
            let off_e = ang.cos() * f.orbit_radius_m;
            let off_n = (ang.sin() * 0.75 + (ang * 2.0).sin() * 0.25) * f.orbit_radius_m;
            let target_dir = f_up
                .add(f_east.scale(off_e / R_EARTH))
                .add(f_north.scale(off_n / R_EARTH))
                .normalize();
            let start = fi * BIRDS_PER_FLOCK;
            let target_gh = self.birds[start..start + BIRDS_PER_FLOCK].iter().map(|b| b.ground).fold(0.0, f64::max);
            let target_alt = (target_gh + 38.0 + (fi as f64) * 22.0 + (ang * 1.5).sin() * 14.0).max(f.alt_m * 0.3 + target_gh + 25.0);
            let flock_target = target_dir.scale(R_EARTH + target_alt);

            for bi in 0..BIRDS_PER_FLOCK {
                let idx = start + bi;
                let me = prev[idx];
                let up = me.pos_abs.normalize();

                let mut sep = DVec3::ZERO;
                let mut ali = DVec3::ZERO;
                let mut coh = DVec3::ZERO;
                let mut n_ali = 0.0;
                let mut n_coh = 0.0;

                for bj in 0..BIRDS_PER_FLOCK {
                    if bi == bj {
                        continue;
                    }
                    let other = prev[start + bj];
                    let diff = me.pos_abs.sub(other.pos_abs);
                    let d2 = diff.len_sq();
                    if d2 < 1e-4 {
                        continue;
                    }
                    // Separation radius: 8.5 m
                    if d2 < 8.5 * 8.5 {
                        let d = d2.sqrt();
                        sep = sep.add(diff.scale((8.5 - d) / (d * 8.5)));
                    }
                    // Alignment & Cohesion radius: 36 m
                    if d2 < 36.0 * 36.0 {
                        ali = ali.add(other.vel);
                        coh = coh.add(other.pos_abs);
                        n_ali += 1.0;
                        n_coh += 1.0;
                    }
                }

                let mut steer = sep.scale(26.0);
                if n_ali > 0.0 {
                    let avg_v = ali.scale(1.0 / n_ali);
                    steer = steer.add(avg_v.sub(me.vel).scale(1.15));
                }
                if n_coh > 0.0 {
                    let avg_p = coh.scale(1.0 / n_coh);
                    steer = steer.add(avg_p.sub(me.pos_abs).scale(0.32));
                }

                // Migratory goal attraction (keeps flock soaring gracefully through sky!)
                let to_goal = flock_target.sub(me.pos_abs);
                let g_dist = to_goal.len();
                if g_dist > 1.0 {
                    let goal_w = (g_dist / 120.0).clamp(0.4, 2.2) * 5.2;
                    steer = steer.add(to_goal.scale(goal_w / g_dist));
                }

                // Evasive scatter if player aircraft / buggy flies close (< 42 m)!
                let from_craft = me.pos_abs.sub(craft_pos);
                let c_dist = from_craft.len();
                if c_dist > 0.5 && c_dist < 42.0 {
                    let flee = ((42.0 - c_dist) / 42.0) * 32.0;
                    steer = steer.add(from_craft.scale(flee / c_dist)).add(up.scale(flee * 0.45));
                }

                // Soft terrain / sea floor clearance (`>= gh + 22 m`) + ceiling (`<= gh + 220 m`)
                let my_alt = me.pos_abs.len() - R_EARTH;
                let my_gh = me.ground;
                let agl = my_alt - my_gh;
                if agl < 24.0 {
                    steer = steer.add(up.scale((24.0 - agl) * 3.8));
                } else if agl > 220.0 {
                    steer = steer.sub(up.scale((agl - 220.0) * 0.45));
                }

                // Integrate velocity with realistic bird airspeed envelope (`13..23 m/s`)
                let mut new_vel = me.vel.add(steer.scale(dt_c));
                let spd = new_vel.len().max(0.1);
                let clamped_spd = spd.clamp(13.0, 23.0);
                new_vel = new_vel.scale(clamped_spd / spd);
                let mut new_pos = me.pos_abs.add(new_vel.scale(dt_c));
                // Hard safety floor above terrain/sea
                let new_up = new_pos.normalize();
                let min_r = R_EARTH + my_gh + 14.0;
                if new_pos.len() < min_r {
                    new_pos = new_up.scale(min_r);
                    let vn = new_vel.dot(new_up);
                    if vn < 0.0 {
                        new_vel = new_vel.sub(new_up.scale(vn));
                    }
                }

                // Natural coordinated banking into turns!
                let fwd = new_vel.normalize();
                let right0 = fwd.cross(new_up).normalize();
                let lat_acc = steer.dot(right0);
                let bank_ang = (lat_acc * 0.032).clamp(-0.62, 0.62);
                let banked_up = new_up
                    .scale(bank_ang.cos())
                    .sub(right0.scale(bank_ang.sin()))
                    .normalize();

                // Climb-coupled wingbeat cadence (energetic flapping climbing, graceful soaring glide descending!)
                let climb = new_vel.dot(new_up);
                let flap_hz = if climb > 0.6 {
                    11.5
                } else if climb < -1.2 {
                    2.6 // soaring glide!
                } else {
                    8.2
                };
                let new_phase = (me.flap_phase + (flap_hz * dt_c) as f32).rem_euclid(std::f32::consts::TAU);

                self.birds[idx] = BoidBird {
                    pos_abs: new_pos,
                    vel: new_vel,
                    up: banked_up,
                    flock_id: me.flock_id,
                    flap_phase: new_phase,
                    scale: me.scale,
                    tint: me.tint,
                    ground: me.ground,
                };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_boids_flocks_cohere_separate_and_stay_above_terrain() {
        let lat = 44.365f64.to_radians();
        let lon = (-120.595f64).to_radians();
        let dir = DVec3::new(lat.cos() * lon.cos(), lat.sin(), lat.cos() * lon.sin()).normalize();
        let gh = terrain_height(dir.x, dir.y, dir.z, 25.0).max(0.0);
        let cam = dir.scale(R_EARTH + gh + 80.0);
        let fwd = DVec3::Y.cross(dir).normalize();

        let mut sim = BirdFlockSim::new();
        for _ in 0..180 {
            sim.step(1.0 / 60.0, cam, fwd, cam, false);
        }
        assert_eq!(sim.birds.len(), TOTAL_BOID_BIRDS);
        let mut min_pair_d = f64::INFINITY;
        for (i, b) in sim.birds.iter().enumerate() {
            assert!(b.pos_abs.len().is_finite() && b.vel.len() >= 12.5 && b.vel.len() <= 23.5);
            let bu = b.pos_abs.normalize();
            let bgh = terrain_height(bu.x, bu.y, bu.z, 25.0).max(0.0);
            let agl = b.pos_abs.len() - R_EARTH - bgh;
            assert!(agl >= 12.0, "bird {i} clipped near ground: agl={agl:.1}m");
            for other in &sim.birds[(i + 1)..] {
                if other.flock_id == b.flock_id {
                    min_pair_d = min_pair_d.min(b.pos_abs.dist(other.pos_abs));
                }
            }
        }
        assert!(min_pair_d > 1.0, "birds collapsed onto each other: min_pair_d={min_pair_d:.2}m");
    }
}
