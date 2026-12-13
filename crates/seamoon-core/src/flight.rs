//! Real-scale Earth–Moon Camera, Floating Origin, Free Flight, Cruise Mode,
//! Ground Buggy / Lunar Rover, and Seamless 5-Stage Earth ⇄ Moon Automated Voyage.

use crate::math::{DQuat, DVec3};
use crate::moon::{moon_height, R_MOON};
use crate::moon_orbit::moon_position;
use crate::terrain::{terrain_height, R_EARTH};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlightMode {
    Free = 0,
    Cruise = 1,
    Buggy = 2,
    Voyage = 3,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct InputState {
    pub forward: f64,   // -1..+1 (W/S or left stick Y)
    pub strafe: f64,    // -1..+1 (D/A or left stick X)
    pub vertical: f64,  // -1..+1 (E/Q or touch up/down)
    pub boost: bool,
    pub look_dx: f64,   // accumulated mouse/touch yaw delta (radians)
    pub look_dy: f64,   // accumulated mouse/touch pitch delta (radians)
    pub roll_in: f64,   // -1..+1 optional manual roll
}

#[derive(Clone, Copy, Debug)]
struct VoyageState {
    to_moon: bool,
    stage: u8,          // 0=level climb, 1=planet showcase, 2=transfer, 3=descent, 4=settled
    stage_t: f64,
    start_pos: DVec3,
    target_pos: DVec3,
    target_dir: DVec3,
    coast_dir: DVec3,
}

pub struct FlightSim {
    /// Absolute world position of the camera in double precision (Earth center = 0,0,0).
    pub cam_abs: DVec3,
    /// Floating origin (absolute meters). Rebased whenever |cam_abs - origin| > 5000 m.
    pub origin: DVec3,
    /// Camera orientation quaternion (transforms local +X=right, +Y=up, -Z=forward -> world).
    pub quat: DQuat,
    /// Active simulation clock (seconds).
    pub sim_time: f64,
    /// Moon center at current frame (absolute meters).
    pub moon_center: DVec3,
    /// Previous frame Moon center (for SOI co-moving lock).
    prev_moon_center: DVec3,
    /// Sun direction unit vector (user-adjustable with `[` / `]` or Time button).
    pub sun_azimuth_deg: f64,
    pub sun_elev_deg: f64,

    pub mode: FlightMode,
    pub auto_level: bool,
    pub speed_mult: f64,
    pub cruise_speed_mps: f64,
    pub cruise_bank_rad: f64,
    pub cruise_yaw_rate: f64,
    pub cruise_pitch_rad: f64,
    pub buggy_speed_mps: f64,
    pub buggy_heading_rad: f64,
    pub cur_speed_mps: f64,
    pub altitude_m: f64,
    pub agl_m: f64,
    pub on_moon: bool,
    pub near_plane: f64,
    pub far_plane: f64,

    voyage: Option<VoyageState>,
}

impl FlightSim {
    pub fn new() -> Self {
        let moon_c = moon_position(0.0);
        let mut s = Self {
            cam_abs: DVec3::ZERO,
            origin: DVec3::ZERO,
            quat: DQuat::IDENTITY,
            sim_time: 0.0,
            moon_center: moon_c,
            prev_moon_center: moon_c,
            sun_azimuth_deg: 215.0,
            sun_elev_deg: 26.0,
            mode: FlightMode::Free,
            auto_level: true,
            speed_mult: 1.0,
            cruise_speed_mps: 95.0,
            cruise_bank_rad: 0.0,
            cruise_yaw_rate: 0.0,
            cruise_pitch_rad: -0.04,
            buggy_speed_mps: 0.0,
            buggy_heading_rad: 0.0,
            cur_speed_mps: 0.0,
            altitude_m: 350.0,
            agl_m: 300.0,
            on_moon: false,
            near_plane: 1.0,
            far_plane: 6.0e8,
            voyage: None,
        };
        // Default spawn: Earth forested coastal ridge (lat 61.70, lon 190.65) looking up at the Moon!
        s.spawn_earth_looking_at_moon(61.70, 190.65, 360.0);
        s
    }

    pub fn sun_dir(&self) -> DVec3 {
        // Compute Sun direction in local tangent frame of current/spawn anchor so sun_elev_deg
        // ALWAYS represents true local Sun altitude above the horizon at any latitude/longitude!
        let up = if self.on_moon {
            self.cam_abs.sub(self.moon_center).normalize()
        } else {
            self.cam_abs.normalize()
        };
        let ref_a = if up.y.abs() < 0.96 { DVec3::Y } else { DVec3::X };
        let east = ref_a.cross(up).normalize();
        let north = up.cross(east).normalize();
        let az = self.sun_azimuth_deg.to_radians();
        let el = self.sun_elev_deg.to_radians();
        let ce = el.cos();
        let horiz = north.scale(az.cos()).add(east.scale(az.sin()));
        horiz.scale(ce).add(up.scale(el.sin())).normalize()
    }

    /// Position camera at Earth `(lat_deg, lon_deg, alt_m)` looking upward toward the Moon.
    pub fn spawn_earth_looking_at_moon(&mut self, lat_deg: f64, lon_deg: f64, alt_agl: f64) {
        let lat = lat_deg.to_radians();
        let lon = lon_deg.to_radians();
        let dir = DVec3::new(lat.cos() * lon.cos(), lat.sin(), lat.cos() * lon.sin()).normalize();
        let ground_h = terrain_height(dir.x, dir.y, dir.z, 0.0).max(0.0);
        self.cam_abs = dir.scale(R_EARTH + ground_h + alt_agl);
        self.origin = self.cam_abs;
        self.mode = FlightMode::Free;
        self.voyage = None;

        // Point toward the Moon if above horizon, otherwise gentle scenic horizon pitch
        let to_moon = self.moon_center.sub(self.cam_abs).normalize();
        let up = dir;
        let look = if to_moon.dot(up) > -0.05 {
            let horiz = to_moon.sub(up.scale(to_moon.dot(up))).normalize();
            horiz.scale(0.97).add(up.scale(0.24)).normalize()
        } else {
            let east = DVec3::Y.cross(up).normalize();
            east.scale(0.95).add(up.scale(0.18)).normalize()
        };
        self.look_along(look, up);
        self.refresh_altitude();
        // Side-light Earth & Moon at ~90 deg phase so the Moon appears half-lit (half-moon) in the sky!
        self.aim_sun_half_lit(to_moon, 22.0);
    }

    /// Position camera on the Earth-facing lunar limb so Earth rises ~15° above the lunar horizon (Apollo Earthrise!).
    pub fn spawn_moon_looking_at_earth(&mut self) {
        let to_e = self.moon_center.neg().normalize();
        let side = DVec3::Y.cross(to_e).normalize();
        // ~15 deg elevation of Earth above local lunar horizon: dot(dir, to_e) ~ sin(15°) = 0.26
        let dir = to_e.scale(0.26).add(DVec3::Y.scale(0.90)).add(side.scale(0.35)).normalize();
        let mh = moon_height(dir.x, dir.y, dir.z, 0.0);
        self.cam_abs = self.moon_center.add(dir.scale(R_MOON + mh + 65.0));
        self.origin = self.cam_abs;
        self.mode = FlightMode::Free;
        self.voyage = None;
        let to_earth = self.cam_abs.neg().normalize();
        // Aim ~8° above horizon toward Earth so BOTH lunar craters AND half-lit Earth fill the frame together!
        let horiz = to_earth.sub(dir.scale(to_earth.dot(dir))).normalize();
        let look = horiz.scale(0.99).add(dir.scale(0.14)).normalize();
        self.look_along(look, dir);
        self.refresh_altitude();
        // Side-light Earth at ~90 deg solar phase so half of Earth is brightly lit (Half-Earth)!
        self.aim_sun_half_lit(to_earth, 20.0);
    }

    /// Set sun_azimuth_deg & sun_elev_deg so the Sun sits ~90° perpendicular to `target_dir`
    /// -> renders the target world (Earth or Moon) cleanly HALF-LIT with crisp day/night terminator!
    pub fn aim_sun_half_lit(&mut self, target_dir: DVec3, elev_deg: f64) {
        let up = self.local_up();
        let ref_a = if up.y.abs() < 0.96 { DVec3::Y } else { DVec3::X };
        let east = ref_a.cross(up).normalize();
        let north = up.cross(east).normalize();
        let mut side = up.cross(target_dir);
        if side.len_sq() < 1e-8 {
            side = east;
        }
        side = side.normalize();
        let az = side.dot(east).atan2(side.dot(north)).to_degrees().rem_euclid(360.0);
        self.sun_azimuth_deg = az;
        self.sun_elev_deg = elev_deg;
    }

    /// Returns true when horizon auto-leveling is actively engaged (enabled by user AND < 25 km altitude).
    #[inline]
    pub fn is_auto_level_active(&self) -> bool {
        self.auto_level && self.altitude_m < 25_000.0
    }

    /// Position camera at explicit Earth `(lat, lon, alt_m)` with `(hdg_deg, pitch_deg)`.
    pub fn teleport_earth(&mut self, lat_deg: f64, lon_deg: f64, alt_m: f64, hdg_deg: f64, pitch_deg: f64) {
        let lat = lat_deg.to_radians();
        let lon = lon_deg.to_radians();
        let up = DVec3::new(lat.cos() * lon.cos(), lat.sin(), lat.cos() * lon.sin()).normalize();
        let ground_h = terrain_height(up.x, up.y, up.z, 0.0).max(0.0);
        let r = R_EARTH + (ground_h + 2.0).max(alt_m);
        self.cam_abs = up.scale(r);
        self.origin = self.cam_abs;

        let ref_a = if up.y.abs() < 0.98 { DVec3::Y } else { DVec3::X };
        let east = ref_a.cross(up).normalize();
        let north = up.cross(east).normalize();
        let hdg = hdg_deg.to_radians();
        let pitch = pitch_deg.to_radians();
        let horiz = north.scale(hdg.cos()).add(east.scale(hdg.sin())).normalize();
        let fwd = horiz.scale(pitch.cos()).add(up.scale(pitch.sin())).normalize();
        self.look_along(fwd, up);
        self.refresh_altitude();
    }

    pub fn look_along(&mut self, fwd: DVec3, up_hint: DVec3) {
        let f = fwd.normalize();
        let mut r = f.cross(up_hint);
        if r.len_sq() < 1e-10 {
            r = f.cross(DVec3::X);
        }
        let right = r.normalize();
        let up = right.cross(f).normalize();
        self.quat = DQuat::from_basis(right, up, f.neg());
    }

    #[inline]
    pub fn cam_right(&self) -> DVec3 { self.quat.rotate_vec(DVec3::X).normalize() }
    #[inline]
    pub fn cam_up(&self) -> DVec3 { self.quat.rotate_vec(DVec3::Y).normalize() }
    #[inline]
    pub fn cam_fwd(&self) -> DVec3 { self.quat.rotate_vec(DVec3::Z.neg()).normalize() }

    #[inline]
    pub fn cam_rel(&self) -> DVec3 { self.cam_abs.sub(self.origin) }

    #[inline]
    pub fn local_up(&self) -> DVec3 {
        if self.on_moon {
            self.cam_abs.sub(self.moon_center).normalize()
        } else {
            self.cam_abs.normalize()
        }
    }

    pub fn set_mode(&mut self, next: FlightMode) {
        if self.mode == next {
            return;
        }
        self.mode = next;
        self.voyage = None;
        match next {
            FlightMode::Cruise => {
                self.cruise_bank_rad = 0.0;
                self.cruise_yaw_rate = 0.0;
                self.cruise_speed_mps = self.cruise_speed_mps.clamp(55.0, 420.0);
                let up = self.local_up();
                self.cruise_pitch_rad = self.cam_fwd().dot(up).clamp(-0.6, 0.6).asin();
                if self.agl_m < 35.0 {
                    self.cam_abs = self.cam_abs.add(up.scale(35.0 - self.agl_m));
                }
            }
            FlightMode::Buggy => {
                self.buggy_speed_mps = 0.0;
                let up = self.local_up();
                let fwd = self.cam_fwd();
                let horiz = fwd.sub(up.scale(fwd.dot(up)));
                if horiz.len_sq() > 1e-6 {
                    self.look_along(horiz.normalize(), up);
                }
                self.snap_to_ground(2.2);
            }
            FlightMode::Voyage => {
                self.start_voyage();
            }
            FlightMode::Free => {}
        }
    }

    pub fn toggle_mode(&mut self, target: FlightMode) {
        if self.mode == target {
            self.set_mode(FlightMode::Free);
        } else {
            self.set_mode(target);
        }
    }

    pub fn start_voyage(&mut self) {
        let to_moon = !self.on_moon;
        let up = self.local_up();
        let fwd = self.cam_fwd();
        let mut coast = fwd.sub(up.scale(fwd.dot(up)));
        if coast.len_sq() < 1e-6 {
            coast = DVec3::Y.cross(up);
        }
        coast = coast.normalize();

        let target_dir = if to_moon {
            // Land near Earth-facing lunar limb so Earth hangs ~15° above the lunar horizon (Apollo Earthrise!)
            let to_e = self.moon_center.neg().normalize();
            let side = DVec3::Y.cross(to_e).normalize();
            to_e.scale(0.26).add(DVec3::Y.scale(0.90)).add(side.scale(0.35)).normalize()
        } else {
            // Return to Earth coastal ridge where the Moon rises ~18° above the local horizon!
            let m_dir = self.moon_center.normalize();
            let side = DVec3::Y.cross(m_dir).normalize();
            // Pick a coastal-adjacent spot at ~18° lunar elevation (dot(dir, m_dir) ~ 0.31)
            m_dir.scale(0.32).add(DVec3::Y.scale(0.86)).add(side.scale(0.39)).normalize()
        };

        let target_pos = if to_moon {
            let mh = moon_height(target_dir.x, target_dir.y, target_dir.z, 0.0);
            self.moon_center.add(target_dir.scale(R_MOON + mh + 65.0))
        } else {
            let eh = terrain_height(target_dir.x, target_dir.y, target_dir.z, 0.0).max(0.0);
            target_dir.scale(R_EARTH + eh + 220.0)
        };

        self.mode = FlightMode::Voyage;
        self.voyage = Some(VoyageState {
            to_moon,
            stage: 0,
            stage_t: 0.0,
            start_pos: self.cam_abs,
            target_pos,
            target_dir,
            coast_dir: coast,
        });
    }

    pub fn cycle_sun_time(&mut self) {
        // Cycle Morning -> Noon -> Golden Sunset -> Dusk -> Morning
        let presets = [(215.0, 26.0), (165.0, 56.0), (265.0, 7.5), (285.0, 1.5), (120.0, 14.0)];
        let mut best = 0usize;
        let mut best_d = f64::INFINITY;
        for (i, &(_, el)) in presets.iter().enumerate() {
            let d = (self.sun_elev_deg - el).abs();
            if d < best_d {
                best_d = d;
                best = i;
            }
        }
        let next = presets[(best + 1) % presets.len()];
        self.sun_azimuth_deg = next.0;
        self.sun_elev_deg = next.1;
    }

    pub fn step(&mut self, dt_raw: f64, inp: &InputState) {
        let dt = dt_raw.clamp(0.0005, 0.05);
        self.sim_time += dt;

        // 1. Update Moon orbit & apply co-moving SOI lock so lunar surface NEVER drifts!
        let new_moon = moon_position(self.sim_time);
        let moon_delta = new_moon.sub(self.prev_moon_center);
        self.prev_moon_center = new_moon;
        self.moon_center = new_moon;

        let d_moon = self.cam_abs.dist(self.moon_center) - R_MOON;
        if d_moon < 66.0e6 {
            let capture = if d_moon <= 12.0e6 {
                1.0
            } else {
                1.0 - ((d_moon - 12.0e6) / 54.0e6).clamp(0.0, 1.0)
            };
            self.cam_abs = self.cam_abs.add(moon_delta.scale(capture));
            self.origin = self.origin.add(moon_delta.scale(capture));
        }

        let prev_pos = self.cam_abs;

        match self.mode {
            FlightMode::Free => self.step_free(dt, inp),
            FlightMode::Cruise => self.step_cruise(dt, inp),
            FlightMode::Buggy => self.step_buggy(dt, inp),
            FlightMode::Voyage => self.step_voyage(dt),
        }

        self.cur_speed_mps = self.cam_abs.dist(prev_pos) / dt;

        // Floating-origin rebase (keeps GPU float32 coords within ±5 km -> zero vertex jitter!)
        if self.cam_abs.dist(self.origin) > 5_000.0 {
            self.origin = self.cam_abs;
        }

        self.refresh_altitude();
    }

    fn step_free(&mut self, dt: f64, inp: &InputState) {
        let up = self.local_up();
        let level_active = self.is_auto_level_active();

        if level_active {
            // Surface horizon-locked look (yaw around planet zenith, clamped pitch, smooth horizon level)
            if inp.look_dx.abs() > 1e-9 {
                let q_yaw = DQuat::from_axis_angle(up, -inp.look_dx);
                self.quat = q_yaw.mul(self.quat).normalize();
            }
            if inp.look_dy.abs() > 1e-9 {
                let right = self.cam_right();
                let q_pitch = DQuat::from_axis_angle(right, -inp.look_dy);
                let cand = q_pitch.mul(self.quat).normalize();
                let new_fwd = cand.rotate_vec(DVec3::Z.neg());
                if new_fwd.dot(up).abs() < 0.992 {
                    self.quat = cand;
                }
            }
            let fwd = self.cam_fwd();
            if fwd.dot(up).abs() < 0.96 {
                let desired_right = fwd.cross(up).normalize();
                let desired_up = desired_right.cross(fwd).normalize();
                let target_q = DQuat::from_basis(desired_right, desired_up, fwd.neg());
                self.quat = self.quat.slerp(target_q, (dt * 4.0).min(1.0));
            }
        } else {
            // Unrestricted 6-DOF free space camera (automatic above 25 km OR when user toggles auto-level OFF!)
            if inp.look_dx.abs() > 1e-9 {
                let cam_u = self.cam_up();
                let q_yaw = DQuat::from_axis_angle(cam_u, -inp.look_dx);
                self.quat = q_yaw.mul(self.quat).normalize();
            }
            if inp.look_dy.abs() > 1e-9 {
                let cam_r = self.cam_right();
                let q_pitch = DQuat::from_axis_angle(cam_r, -inp.look_dy);
                self.quat = q_pitch.mul(self.quat).normalize();
            }
            if inp.roll_in.abs() > 1e-6 {
                let cam_f = self.cam_fwd();
                let q_roll = DQuat::from_axis_angle(cam_f, inp.roll_in * 1.6 * dt);
                self.quat = q_roll.mul(self.quat).normalize();
            }
        }

        // Altitude-adaptive flight speed (comfortable 20 m/s on beach -> 80,000 km/s in cislunar space!)
        let alt_scale = (self.agl_m.abs().max(25.0) * 0.45).clamp(18.0, 2.8e7);
        let boost_k = if inp.boost { 5.0 } else { 1.0 };
        let speed = alt_scale * self.speed_mult * boost_k;

        let fwd = self.cam_fwd();
        let right = self.cam_right();
        let vert_axis = if level_active { up } else { self.cam_up() };
        let move_vec = fwd.scale(inp.forward)
            .add(right.scale(inp.strafe))
            .add(vert_axis.scale(inp.vertical));
        self.cam_abs = self.cam_abs.add(move_vec.scale(speed * dt));

        // Gentle terrain floor collision (allow diving underwater down to seabed + 1.5 m!)
        let min_clear = 1.6;
        if !self.on_moon {
            let dir = self.cam_abs.normalize();
            let gh = terrain_height(dir.x, dir.y, dir.z, 0.0);
            let min_r = R_EARTH + gh + min_clear;
            if self.cam_abs.len() < min_r {
                self.cam_abs = dir.scale(min_r);
            }
        } else {
            let rel = self.cam_abs.sub(self.moon_center);
            let dir = rel.normalize();
            let mh = moon_height(dir.x, dir.y, dir.z, 0.0);
            let min_r = R_MOON + mh + min_clear;
            if rel.len() < min_r {
                self.cam_abs = self.moon_center.add(dir.scale(min_r));
            }
        }
    }

    fn step_cruise(&mut self, dt: f64, inp: &InputState) {
        let up = self.local_up();

        // Throttle control via vertical or forward/boost
        let thr = inp.vertical;
        if thr.abs() > 0.05 {
            self.cruise_speed_mps = (self.cruise_speed_mps + thr * 140.0 * dt).clamp(45.0, 850.0);
        }
        let eff_speed = self.cruise_speed_mps * if inp.boost { 2.4 } else { 1.0 };

        // Left stick X / A-D / drag X controls bank & coordinated yaw turn
        // Positive +Z roll = left wing down (left turn!) — matching our verified fix!
        let turn_cmd = (inp.strafe + inp.look_dx * 16.0).clamp(-1.0, 1.0);
        let pitch_cmd = (-inp.forward * 0.65 - inp.look_dy * 14.0).clamp(-1.0, 1.0);

        let target_bank = -turn_cmd * 0.62; // left turn (turn_cmd < 0) => +bank (+Z left wing down!)
        let bank_lerp = 1.0 - (-dt * 4.5).exp();
        self.cruise_bank_rad += (target_bank - self.cruise_bank_rad) * bank_lerp;

        // Aerodynamic coordinated turn from bank angle
        let target_yaw_rate = self.cruise_bank_rad * 0.85;
        let yaw_lerp = 1.0 - (-dt * 5.2).exp();
        self.cruise_yaw_rate += (target_yaw_rate - self.cruise_yaw_rate) * yaw_lerp;

        self.cruise_pitch_rad = (self.cruise_pitch_rad + pitch_cmd * 0.9 * dt).clamp(-0.75, 0.75);

        // Update horizontal heading around local up
        let cur_fwd = self.cam_fwd();
        let mut horiz = cur_fwd.sub(up.scale(cur_fwd.dot(up)));
        if horiz.len_sq() < 1e-6 {
            horiz = DVec3::Y.cross(up);
        }
        horiz = horiz.normalize();
        let q_turn = DQuat::from_axis_angle(up, self.cruise_yaw_rate * dt);
        let new_horiz = q_turn.rotate_vec(horiz).normalize();
        let new_fwd = new_horiz.scale(self.cruise_pitch_rad.cos())
            .add(up.scale(self.cruise_pitch_rad.sin()))
            .normalize();

        // Build leveled basis then apply +Z roll (`cruise_bank_rad`: >0 rolls left wing down!)
        let base_right = new_fwd.cross(up).normalize();
        let base_up = base_right.cross(new_fwd).normalize();
        let base_q = DQuat::from_basis(base_right, base_up, new_fwd.neg());
        let roll_axis = new_fwd.neg(); // +Z in camera space
        let q_bank = DQuat::from_axis_angle(roll_axis, self.cruise_bank_rad);
        self.quat = q_bank.mul(base_q).normalize();

        self.cam_abs = self.cam_abs.add(new_fwd.scale(eff_speed * dt));

        // Safety terrain clearance in cruise (auto-lift above hills & sea)
        let dir = if self.on_moon { self.cam_abs.sub(self.moon_center).normalize() } else { self.cam_abs.normalize() };
        let ground = if self.on_moon {
            R_MOON + moon_height(dir.x, dir.y, dir.z, 0.0)
        } else {
            R_EARTH + terrain_height(dir.x, dir.y, dir.z, 0.0).max(0.0)
        };
        let cur_r = if self.on_moon { self.cam_abs.sub(self.moon_center).len() } else { self.cam_abs.len() };
        if cur_r < ground + 12.0 {
            if self.on_moon {
                self.cam_abs = self.moon_center.add(dir.scale(ground + 12.0));
            } else {
                self.cam_abs = dir.scale(ground + 12.0);
            }
            if self.cruise_pitch_rad < 0.05 {
                self.cruise_pitch_rad = 0.05;
            }
        }
    }

    fn step_buggy(&mut self, dt: f64, inp: &InputState) {
        let up = self.local_up();
        let max_v = if inp.boost { 55.0 } else { 26.0 };
        let accel = inp.forward * 28.0;
        self.buggy_speed_mps += accel * dt;
        self.buggy_speed_mps *= 1.0 - (dt * 1.4).min(0.9);
        self.buggy_speed_mps = self.buggy_speed_mps.clamp(-14.0, max_v);

        let steer = -(inp.strafe * 1.55 + inp.look_dx * 2.5);
        let q_steer = DQuat::from_axis_angle(up, steer * dt);
        let fwd0 = self.cam_fwd();
        let mut horiz = fwd0.sub(up.scale(fwd0.dot(up)));
        if horiz.len_sq() < 1e-6 {
            horiz = DVec3::Y.cross(up);
        }
        horiz = q_steer.rotate_vec(horiz.normalize()).normalize();

        self.cam_abs = self.cam_abs.add(horiz.scale(self.buggy_speed_mps * dt));
        self.snap_to_ground(2.4);

        // Estimate local terrain slope forward/right for realistic buggy tilt!
        let new_up = self.local_up();
        let right_h = horiz.cross(new_up).normalize();
        let sample_h = |p: DVec3| -> f64 {
            if self.on_moon {
                let d = p.sub(self.moon_center).normalize();
                moon_height(d.x, d.y, d.z, 0.0)
            } else {
                let d = p.normalize();
                terrain_height(d.x, d.y, d.z, 0.0).max(0.0)
            }
        };
        let h_f = sample_h(self.cam_abs.add(horiz.scale(3.0)));
        let h_b = sample_h(self.cam_abs.sub(horiz.scale(3.0)));
        let h_r = sample_h(self.cam_abs.add(right_h.scale(2.0)));
        let h_l = sample_h(self.cam_abs.sub(right_h.scale(2.0)));
        let slope_f = ((h_f - h_b) / 6.0).clamp(-0.6, 0.6);
        let slope_r = ((h_r - h_l) / 4.0).clamp(-0.6, 0.6);

        let tilt_fwd = horiz.add(new_up.scale(slope_f)).normalize();
        let tilt_up = new_up.sub(horiz.scale(slope_f)).sub(right_h.scale(slope_r)).normalize();
        let target_right = tilt_fwd.cross(tilt_up).normalize();
        let target_up = target_right.cross(tilt_fwd).normalize();
        let target_q = DQuat::from_basis(target_right, target_up, tilt_fwd.neg());
        self.quat = self.quat.slerp(target_q, (dt * 8.0).min(1.0));
    }

    fn snap_to_ground(&mut self, eye_h: f64) {
        if self.on_moon {
            let dir = self.cam_abs.sub(self.moon_center).normalize();
            let h = moon_height(dir.x, dir.y, dir.z, 0.0);
            self.cam_abs = self.moon_center.add(dir.scale(R_MOON + h + eye_h));
        } else {
            let dir = self.cam_abs.normalize();
            let h = terrain_height(dir.x, dir.y, dir.z, 0.0).max(0.0);
            self.cam_abs = dir.scale(R_EARTH + h + eye_h);
        }
    }

    fn step_voyage(&mut self, dt: f64) {
        let Some(mut v) = self.voyage else {
            self.mode = FlightMode::Free;
            return;
        };
        v.stage_t += dt;

        // Recompute live target position (Moon moves slowly!)
        let target_body_center = if v.to_moon { self.moon_center } else { DVec3::ZERO };
        let origin_body_center = if v.to_moon { DVec3::ZERO } else { self.moon_center };
        let origin_r = if v.to_moon { R_EARTH } else { R_MOON };
        let target_r = if v.to_moon { R_MOON } else { R_EARTH };

        v.target_pos = if v.to_moon {
            let mh = moon_height(v.target_dir.x, v.target_dir.y, v.target_dir.z, 0.0);
            target_body_center.add(v.target_dir.scale(R_MOON + mh + 65.0))
        } else {
            let eh = terrain_height(v.target_dir.x, v.target_dir.y, v.target_dir.z, 0.0).max(0.0);
            v.target_dir.scale(R_EARTH + eh + 220.0)
        };

        let smooth = |t: f64| {
            let x = t.clamp(0.0, 1.0);
            x * x * (3.0 - 2.0 * x)
        };

        match v.stage {
            // Stage 0 (5.5s): Level flight over surface while smoothly climbing into upper atmosphere
            0 => {
                let dur = 5.5;
                let t = (v.stage_t / dur).clamp(0.0, 1.0);
                let up = self.cam_abs.sub(origin_body_center).normalize();
                let horiz_speed = if v.to_moon { 350.0 + t * 28_000.0 } else { 180.0 + t * 12_000.0 };
                let climb_speed = if v.to_moon { 120.0 + t * t * 180_000.0 } else { 80.0 + t * t * 90_000.0 };
                let tangent = v.coast_dir.sub(up.scale(v.coast_dir.dot(up))).normalize();
                self.cam_abs = self.cam_abs.add(tangent.scale(horiz_speed * dt)).add(up.scale(climb_speed * dt));
                let look_dir = tangent.scale(1.0 - t * 0.35).sub(up.scale(0.10 + t * 0.28)).normalize();
                let target_right = look_dir.cross(up).normalize();
                let target_up = target_right.cross(look_dir).normalize();
                self.quat = self.quat.slerp(DQuat::from_basis(target_right, target_up, look_dir.neg()), (dt * 3.0).min(1.0));
                if t >= 1.0 {
                    v.stage = 1;
                    v.stage_t = 0.0;
                    v.start_pos = self.cam_abs;
                }
            }
            // Stage 1 (5.0s): Pull back to full-globe showcase of departure world!
            1 => {
                let dur = 5.0;
                let t = smooth(v.stage_t / dur);
                let depart_dir = v.start_pos.sub(origin_body_center).normalize();
                let showcase_dist = origin_r * 3.4;
                let showcase_pos = origin_body_center.add(depart_dir.scale(showcase_dist));
                self.cam_abs = v.start_pos.lerp(showcase_pos, t);
                // Look back at full departure planet/Moon
                let to_origin = origin_body_center.sub(self.cam_abs).normalize();
                let target_right = to_origin.cross(DVec3::Y).normalize();
                let target_up = target_right.cross(to_origin).normalize();
                self.quat = self.quat.slerp(DQuat::from_basis(target_right, target_up, to_origin.neg()), (dt * 3.5).min(1.0));
                if v.stage_t >= dur {
                    v.stage = 2;
                    v.stage_t = 0.0;
                    v.start_pos = self.cam_abs;
                }
            }
            // Stage 2 (9.0s): High-speed cislunar transfer toward destination globe!
            2 => {
                let dur = 9.0;
                let t = smooth(v.stage_t / dur);
                let approach_pos = target_body_center.add(v.target_dir.scale(target_r * 2.2));
                self.cam_abs = v.start_pos.lerp(approach_pos, t);
                let to_dest = target_body_center.sub(self.cam_abs).normalize();
                let target_right = to_dest.cross(DVec3::Y).normalize();
                let target_up = target_right.cross(to_dest).normalize();
                self.quat = self.quat.slerp(DQuat::from_basis(target_right, target_up, to_dest.neg()), (dt * 3.0).min(1.0));
                if v.stage_t >= dur {
                    v.stage = 3;
                    v.stage_t = 0.0;
                    v.start_pos = self.cam_abs;
                }
            }
            // Stage 3 (6.5s): Smooth exponential descent to target surface, rotating to look up at origin world!
            3 => {
                let dur = 6.5;
                let u = (v.stage_t / dur).clamp(0.0, 1.0);
                // Exponential altitude convergence (smooth slow approach near ground)
                let k = 1.0 - (1.0 - u).powf(3.2);
                self.cam_abs = v.start_pos.lerp(v.target_pos, k);
                let local_up = self.cam_abs.sub(target_body_center).normalize();
                let to_origin = origin_body_center.sub(self.cam_abs).normalize();
                let to_ground = v.target_pos.sub(self.cam_abs);
                let look_dir = if u < 0.55 && to_ground.len() > 200.0 {
                    to_ground.normalize()
                } else {
                    // Tilt ~8° above horizon toward the world we came from so BOTH surface & Earth/Moon are visible!
                    let horiz = to_origin.sub(local_up.scale(to_origin.dot(local_up))).normalize();
                    horiz.scale(0.985).add(local_up.scale(0.16)).normalize()
                };
                let target_right = look_dir.cross(local_up).normalize();
                let target_up = target_right.cross(look_dir).normalize();
                self.quat = self.quat.slerp(DQuat::from_basis(target_right, target_up, look_dir.neg()), (dt * 4.0).min(1.0));
                if u >= 1.0 {
                    self.cam_abs = v.target_pos;
                    self.origin = self.cam_abs;
                    self.mode = FlightMode::Free;
                    self.voyage = None;
                    self.refresh_altitude();
                    // Position the Sun at ~90° phase so the origin world (Earth or Moon) appears HALF-LIT!
                    let to_orig = origin_body_center.sub(self.cam_abs).normalize();
                    self.aim_sun_half_lit(to_orig, if v.to_moon { 20.0 } else { 22.0 });
                    return;
                }
            }
            _ => {
                self.mode = FlightMode::Free;
                self.voyage = None;
                return;
            }
        }
        self.voyage = Some(v);
    }

    pub fn voyage_stage_label(&self) -> &'static str {
        match self.voyage {
            None => "",
            Some(v) => match (v.to_moon, v.stage) {
                (true, 0) => "地球離陸・上昇中",
                (true, 1) => "地球全体像ビュー",
                (true, 2) => "月へ宇宙航行中",
                (true, 3) => "月面へ着陸中",
                (false, 0) => "月面離陸・上昇中",
                (false, 1) => "月全体像ビュー",
                (false, 2) => "地球へ帰還航行中",
                (false, 3) => "地球へ降下中",
                _ => "到着",
            },
        }
    }

    fn refresh_altitude(&mut self) {
        let d_earth = self.cam_abs.len() - R_EARTH;
        let d_moon = self.cam_abs.dist(self.moon_center) - R_MOON;
        self.on_moon = d_moon < d_earth && d_moon < 50.0e6;

        if self.on_moon {
            let dir = self.cam_abs.sub(self.moon_center).normalize();
            let mh = moon_height(dir.x, dir.y, dir.z, 0.0);
            self.altitude_m = d_moon;
            self.agl_m = (d_moon - mh).max(0.1);
        } else {
            let dir = self.cam_abs.normalize();
            let eh = terrain_height(dir.x, dir.y, dir.z, 0.0);
            self.altitude_m = d_earth;
            self.agl_m = if d_earth < 0.0 {
                (d_earth - eh).max(0.1)
            } else {
                (d_earth - eh.max(0.0)).max(0.1)
            };
        }

        // True AGL near plane (as close as 0.18 m to ground without clipping, scaling cleanly to space!)
        let eff_agl = self.agl_m.abs();
        self.near_plane = (eff_agl * 0.08).clamp(0.18, 50_000.0);
        self.far_plane = 6.0e8;
    }
}
