//! Authentic Automotive Vehicle Physics for Seamoon Buggy / Lunar Rover Mode. On the Moon the car is a six-wheeled
//! rover: claws on its wheels and thrusters that press it down make up for the weak gravity.
//!
//! Features:
//! - Dynamic bicycle + longitudinal/lateral weight-transfer & Pacejka-style tire grip model
//! - Separate Accelerator, Foot Brake, Automatic Reverse, 6-Speed Gearbox & Engine RPM
//! - Handbrake (`Space`) & Power-Oversteer Drift mechanics with natural counter-steer stability
//! - 4-Wheel surface sampling conforming to terrain slopes, asphalt roads & elevated viaduct bridges
//! - Spring-damper suspension, dynamic squat/dive pitch & cornering roll, real Earth/Moon gravity jumps
//! - Solid guardrail containment on elevated viaducts & smooth slide-along-wall building collisions

use crate::math::{smoothstep, DQuat, DVec3};
use crate::moon::R_MOON;
use crate::road_net::SurfaceHit;
use crate::terrain::R_EARTH;

#[derive(Clone, Copy, Debug)]
pub struct VehicleInput {
    /// `-1..+1`: positive = accelerator (or brake if reversing), negative = foot brake / reverse.
    pub throttle_brake: f64,
    /// `-1..+1`: negative = steer left (`A`), positive = steer right (`D`).
    pub steer: f64,
    /// `Space` / touch Drift button: handbrake (cuts rear lateral grip to initiate/hold drift).
    pub handbrake: bool,
    /// `Shift` / touch Boost button: turbo power boost.
    pub boost: bool,
    /// Optional mouse/touch free-look deltas (radians).
    pub look_dx: f64,
    pub look_dy: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct VehicleState {
    /// Physical vehicle world center-of-mass position (at tire ground contact).
    pub pos_abs: DVec3,
    /// 3D chassis pitched/rolled forward unit vector (for rendering 3rd-person voxel car!).
    pub body_fwd: DVec3,
    /// 3D chassis pitched/rolled up unit vector (for rendering 3rd-person voxel car!).
    pub body_up: DVec3,
    /// Tangent horizontal heading unit vector (always orthogonal to local planet up).
    pub fwd: DVec3,
    /// Tangent horizontal velocity in world space (m/s) — differs from `fwd` during drifts!
    pub vel_horiz: DVec3,
    /// Vertical radial velocity along local up (m/s) for crests, jumps & landings.
    pub vel_up: f64,
    /// Altitude of bottom of tires above planet datum (`R_EARTH` or `R_MOON`), in meters.
    pub chassis_alt: f64,
    /// Clockwise yaw angular velocity around planet surface normal (rad/s; >0 = turning right).
    pub yaw_rate: f64,
    /// Which way round a rock it goes, and for how many seconds it will remember.
    around: f64,
    /// Current front-wheel steering angle (rad; >0 = steered right).
    pub steer_angle: f64,
    /// Accumulated rolling wheel rotation angle (rad, `[0, 2π)`) for animated 3D spinning tires!
    pub wheel_spin_rad: f64,
    /// Instantaneous tire slip / wheelspin intensity (`0.0` = clean grip cruise, `0.2..1.0` = peeling out / drifting / hard braking)!
    pub wheel_slip: f64,

    // Powertrain & telemetry
    pub throttle: f64,
    pub brake: f64,
    pub handbrake: bool,
    pub turbo: bool,
    /// Gear: `-1` = Reverse (`R`), `0` = Neutral (`N`), `1..=6` = Forward gears.
    pub gear: i8,
    pub rpm: f64,
    pub speed_mps: f64,
    /// Forward/reverse speed component along `fwd` (m/s).
    pub v_long: f64,
    /// Sideways slip velocity along `right` (m/s).
    pub v_lat: f64,
    /// Slip / drift angle in degrees (`0..90`).
    pub drift_deg: f64,
    pub is_drifting: bool,

    // Surface & suspension state
    pub grounded: bool,
    pub on_road: bool,
    pub on_bridge: bool,
    pub grip_mu: f64,
    pub susp_comp: f64,
    pub susp_vel: f64,
    pub body_pitch: f64,
    pub body_roll: f64,
    pub ground_pitch: f64,
    pub ground_roll: f64,

    // Camera look-around offset & drift-apex smoothing
    pub cam_look_yaw: f64,
    pub cam_look_pitch: f64,
    pub cam_slip_yaw: f64,
}

impl Default for VehicleState {
    fn default() -> Self {
        Self {
            pos_abs: DVec3::ZERO,
            body_fwd: DVec3::new(0.0, 0.0, -1.0),
            body_up: DVec3::Y,
            fwd: DVec3::new(0.0, 0.0, -1.0),
            vel_horiz: DVec3::ZERO,
            vel_up: 0.0,
            chassis_alt: 0.0,
            yaw_rate: 0.0,
            around: 0.0,
            steer_angle: 0.0,
            wheel_spin_rad: 0.0,
            wheel_slip: 0.0,
            throttle: 0.0,
            brake: 0.0,
            handbrake: false,
            turbo: false,
            gear: 1,
            rpm: 950.0,
            speed_mps: 0.0,
            v_long: 0.0,
            v_lat: 0.0,
            drift_deg: 0.0,
            is_drifting: false,
            grounded: true,
            on_road: false,
            on_bridge: false,
            grip_mu: 1.0,
            susp_comp: 0.0,
            susp_vel: 0.0,
            body_pitch: 0.0,
            body_roll: 0.0,
            ground_pitch: 0.0,
            ground_roll: 0.0,
            cam_look_yaw: 0.0,
            cam_look_pitch: -0.05,
            cam_slip_yaw: 0.0,
        }
    }
}

/// The claws of the rover hold in the dust of the Moon almost like tires on a road.
const ROVER_GRIP: f64 = 0.95;

/// Pacejka Magic Formula-inspired normalized lateral tire force curve (`-1..+1`).
/// Produces realistic linear grip up to peak slip (~9-11 deg), then smooth controllable breakaway for drifting!
#[inline]
fn pacejka_norm(slip_rad: f64, b: f64, c: f64, e: f64) -> f64 {
    let bx = b * slip_rad;
    (c * (bx - e * (bx - bx.atan())).atan()).sin()
}

impl VehicleState {
    /// Driver eye height above tire contact patch when suspension is at rest (meters).
    pub const EYE_HEIGHT_M: f64 = 1.92;
    /// Effective horizontal collision radius of the vehicle (meters).
    pub const CAR_RADIUS_M: f64 = 1.45;

    /// Initialize vehicle cleanly on the ground or viaduct deck directly beneath `pos_abs`.
    pub fn reset_at<F>(
        &mut self,
        pos_abs: DVec3,
        fwd_hint: DVec3,
        on_moon: bool,
        moon_center: DVec3,
        surface_fn: &F,
    ) -> (DVec3, DQuat)
    where
        F: Fn(DVec3, f64) -> SurfaceHit,
    {
        *self = Self::default();
        let body_center = if on_moon { moon_center } else { DVec3::ZERO };
        let planet_r = if on_moon { R_MOON } else { R_EARTH };
        let rel = pos_abs.sub(body_center);
        let up = rel.normalize();
        let cur_alt = rel.len() - planet_r;

        let mut h_fwd = fwd_hint.sub(up.scale(fwd_hint.dot(up)));
        if h_fwd.len_sq() < 1e-6 {
            let ref_a = if up.y.abs() < 0.92 { DVec3::Y } else { DVec3::X };
            h_fwd = ref_a.cross(up);
        }
        self.fwd = h_fwd.normalize();

        let hit = surface_fn(pos_abs, cur_alt);
        self.chassis_alt = hit.height_m;
        self.on_road = hit.is_road;
        self.on_bridge = hit.is_bridge;
        self.grip_mu = hit.grip_mu;
        self.grounded = true;
        self.pos_abs = body_center.add(up.scale(planet_r + self.chassis_alt));
        self.body_fwd = self.fwd;
        self.body_up = up;

        let new_cam_abs = body_center.add(up.scale(planet_r + self.chassis_alt + Self::EYE_HEIGHT_M));
        let right = self.fwd.cross(up).normalize();
        let q = DQuat::from_basis(right, up, self.fwd.neg());
        (new_cam_abs, q)
    }

    /// Transform seamlessly from Airplane (in-flight or on-ground) into Buggy preserving EXACT 3D position & velocity!
    /// When airborne, enters a true ballistic gravity arc until the tires touch down on suspension springs!
    pub fn enter_from_inertia<F>(
        &mut self,
        pos_abs: DVec3,
        vel_world: DVec3,
        fwd_hint: DVec3,
        on_moon: bool,
        moon_center: DVec3,
        surface_fn: &F,
    ) where
        F: Fn(DVec3, f64) -> SurfaceHit,
    {
        *self = Self::default();
        let body_center = if on_moon { moon_center } else { DVec3::ZERO };
        let planet_r = if on_moon { R_MOON } else { R_EARTH };
        let rel = pos_abs.sub(body_center);
        let up = rel.normalize();
        let cur_alt = rel.len() - planet_r;

        // Offset -0.82m from airplane fuselage center to buggy tire-contact bottom
        let desired_alt = cur_alt - 0.82;
        let hit = surface_fn(pos_abs, desired_alt.max(cur_alt));
        self.chassis_alt = desired_alt.max(hit.height_m);
        self.on_road = hit.is_road;
        self.on_bridge = hit.is_bridge;
        self.grip_mu = if on_moon { ROVER_GRIP } else { hit.grip_mu };

        // Preserve EXACT 3D inertial velocity split into radial vertical + tangent horizontal components!
        self.vel_up = vel_world.dot(up);
        self.vel_horiz = vel_world.sub(up.scale(self.vel_up));
        self.speed_mps = self.vel_horiz.len();

        let mut h_fwd = fwd_hint.sub(up.scale(fwd_hint.dot(up)));
        if h_fwd.len_sq() < 1e-6 {
            h_fwd = self.vel_horiz;
        }
        if h_fwd.len_sq() < 1e-6 {
            let ref_a = if up.y.abs() < 0.92 { DVec3::Y } else { DVec3::X };
            h_fwd = ref_a.cross(up);
        }
        self.fwd = h_fwd.normalize();
        let right = self.fwd.cross(up).normalize();
        self.v_long = self.vel_horiz.dot(self.fwd);
        self.v_lat = self.vel_horiz.dot(right);
        self.grounded = (self.chassis_alt <= hit.height_m + 0.42) && (self.vel_up <= 1.2);
        if self.grounded && self.vel_up < 0.0 {
            self.vel_up = 0.0;
        }

        // Pre-select matching gear for inherited speed so high-speed touchdown doesn't slam gear 1!
        self.gear = if self.v_long < -0.5 {
            -1
        } else if self.v_long > 42.0 {
            6
        } else if self.v_long > 31.0 {
            5
        } else if self.v_long > 22.0 {
            4
        } else if self.v_long > 14.0 {
            3
        } else if self.v_long > 7.0 {
            2
        } else {
            1
        };
        self.rpm = (1400.0 + self.speed_mps * 95.0).clamp(950.0, 6600.0);

        // Align airborne chassis pitch smoothly with velocity trajectory
        self.ground_pitch = if self.grounded {
            0.0
        } else {
            (self.vel_up / self.speed_mps.max(8.0)).atan().clamp(-0.4, 0.4)
        };
        self.pos_abs = body_center.add(up.scale(planet_r + self.chassis_alt));
        self.body_fwd = self
            .fwd
            .scale(self.ground_pitch.cos())
            .add(up.scale(self.ground_pitch.sin()))
            .normalize();
        self.body_up = right.cross(self.body_fwd).normalize();
    }

    /// Step authentic automotive physics with fixed sub-stepping (`<= 1/120 s`) and return updated `(cam_abs, quat)`.
    pub fn step<FS, FO>(
        &mut self,
        dt: f64,
        cam_abs: DVec3,
        on_moon: bool,
        moon_center: DVec3,
        inp: &VehicleInput,
        surface_fn: &FS,
        obstacle_fn: &FO,
    ) -> (DVec3, DQuat)
    where
        FS: Fn(DVec3, f64) -> SurfaceHit,
        FO: Fn(DVec3, f64, f64, bool) -> Option<(DVec3, DVec3)>,
    {
        let body_center = if on_moon { moon_center } else { DVec3::ZERO };
        let planet_r = if on_moon { R_MOON } else { R_EARTH };
        let g = if on_moon { 1.62 } else { 9.81 };
        // What presses the tires to the ground
        let load_g = if on_moon { 7.4 } else { g };

        // Vehicle physical constants (sporty AWD/RWD-biased rally buggy / GT coupe)
        const MASS: f64 = 1280.0;
        const I_Z: f64 = 1920.0;
        const CG_HEIGHT: f64 = 0.54;
        // From the centre of gravity to the front and the rear axle (m), and half the track
        #[allow(non_snake_case)]
        let (HALF_WB_F, HALF_WB_R, HALF_TRACK, WHEEL_R) = if on_moon { (1.75, 2.26, 1.30, 0.50) } else { (1.26, 1.42, 0.88, 0.38) };
        #[allow(non_snake_case)]
        let WHEELBASE: f64 = HALF_WB_F + HALF_WB_R;
        const GEAR_RATIOS: [f64; 6] = [4.10, 2.65, 1.85, 1.38, 1.08, 0.86];
        const FINAL_DRIVE: f64 = 3.90;

        // Free-look camera offset (mouse / touch drag), gently re-centers when driving forward
        self.cam_look_yaw = (self.cam_look_yaw - inp.look_dx).clamp(-1.85, 1.85);
        self.cam_look_pitch = (self.cam_look_pitch - inp.look_dy).clamp(-0.55, 0.72);
        if self.speed_mps > 3.5 && inp.look_dx.abs() < 1e-5 {
            let recenter = 1.0 - (-dt * 1.4).exp();
            self.cam_look_yaw *= 1.0 - recenter;
        }
        if self.speed_mps > 3.5 && inp.look_dy.abs() < 1e-5 {
            let recenter_p = 1.0 - (-dt * 1.1).exp();
            self.cam_look_pitch += (-0.045 - self.cam_look_pitch) * recenter_p;
        }

        // Start from current vehicle horizontal surface anchor
        let rel0 = cam_abs.sub(body_center);
        let mut up = rel0.normalize();
        // Keep `fwd` and `vel_horiz` strictly tangent to the curved planet surface
        self.fwd = self.fwd.sub(up.scale(self.fwd.dot(up)));
        if self.fwd.len_sq() < 1e-8 {
            let ref_a = if up.y.abs() < 0.92 { DVec3::Y } else { DVec3::X };
            self.fwd = ref_a.cross(up).normalize();
        } else {
            self.fwd = self.fwd.normalize();
        }
        self.vel_horiz = self.vel_horiz.sub(up.scale(self.vel_horiz.dot(up)));

        // Reconstruct current tire-base position on planet
        let mut pos_base = body_center.add(up.scale(planet_r + self.chassis_alt));

        // Fixed substeps (<= 1/120 s) for rock-solid Pacejka tires & suspension at any FPS!
        let n_sub = ((dt / 0.0083).ceil() as usize).clamp(1, 6);
        let hdt = dt / (n_sub as f64);

        let mut last_accel_long = 0.0f64;
        let mut last_accel_lat = 0.0f64;

        for _ in 0..n_sub {
            up = pos_base.sub(body_center).normalize();
            self.fwd = self.fwd.sub(up.scale(self.fwd.dot(up))).normalize();
            let right = self.fwd.cross(up).normalize();
            self.vel_horiz = self.vel_horiz.sub(up.scale(self.vel_horiz.dot(up)));

            let v_long = self.vel_horiz.dot(self.fwd);
            let v_lat = self.vel_horiz.dot(right);
            let speed = v_long.hypot(v_lat);

            // -----------------------------------------------------------------
            // 1. 4-Wheel Terrain & Viaduct Bridge Surface Sampling
            // -----------------------------------------------------------------
            let p_fl = pos_base.add(self.fwd.scale(HALF_WB_F)).sub(right.scale(HALF_TRACK));
            let p_fr = pos_base.add(self.fwd.scale(HALF_WB_F)).add(right.scale(HALF_TRACK));
            let p_rl = pos_base.sub(self.fwd.scale(HALF_WB_R)).sub(right.scale(HALF_TRACK));
            let p_rr = pos_base.sub(self.fwd.scale(HALF_WB_R)).add(right.scale(HALF_TRACK));

            let s_c = surface_fn(pos_base, self.chassis_alt);
            let s_fl = surface_fn(p_fl, self.chassis_alt);
            let s_fr = surface_fn(p_fr, self.chassis_alt);
            let s_rl = surface_fn(p_rl, self.chassis_alt);
            let s_rr = surface_fn(p_rr, self.chassis_alt);

            let avg_4w = 0.25 * (s_fl.height_m + s_fr.height_m + s_rl.height_m + s_rr.height_m);
            let surf_h = avg_4w.max(s_c.height_m - 0.15);
            let h_front = 0.5 * (s_fl.height_m + s_fr.height_m);
            let h_rear = 0.5 * (s_rl.height_m + s_rr.height_m);
            let h_right = 0.5 * (s_fr.height_m + s_rr.height_m);
            let h_left = 0.5 * (s_fl.height_m + s_rl.height_m);

            let g_pitch = ((h_front - h_rear) / WHEELBASE).atan().clamp(-0.65, 0.65);
            let g_roll = ((h_right - h_left) / (2.0 * HALF_TRACK)).atan().clamp(-0.55, 0.55);

            self.on_road = s_c.is_road || (s_fl.is_road && s_fr.is_road);
            self.on_bridge = s_c.is_bridge || s_fl.is_bridge || s_fr.is_bridge || s_rl.is_bridge || s_rr.is_bridge;
            self.grip_mu = if on_moon { ROVER_GRIP } else { s_c.grip_mu };

            // -----------------------------------------------------------------
            // 2. Vertical Dynamics, Crest Launches, Gravity & Spring Suspension
            // -----------------------------------------------------------------
            // Use smooth geometric slope vertical speed (NEVER finite-difference step jumps over curbs!)
            let slope_v_up = (v_long * self.ground_pitch.tan()).clamp(if on_moon { -24.0 } else { -10.0 }, if on_moon { 4.5 } else { 12.0 });
            let gap = self.chassis_alt - surf_h;
            let was_grounded = self.grounded;

            if gap <= (if on_moon { 0.9 } else { 0.42 }) && self.vel_up <= slope_v_up + 2.4 {
                if !was_grounded && self.vel_up < -1.2 {
                    // Absorb landing shock into suspension spring!
                    self.susp_vel += (-self.vel_up * 0.42).min(4.0);
                }
                self.grounded = true;
                // Smooth suspension-filtered road tracking (ZERO abrupt upward snap teleports over minor joints!)
                let follow = 1.0 - (-hdt * if self.on_road { 16.0 } else { 22.0 }).exp();
                let step_delta = surf_h - self.chassis_alt;
                if step_delta > 0.16 {
                    // Noticeable curb or bump compresses the shock absorber softly
                    self.susp_vel += ((step_delta - 0.16) * 2.0).min(1.5);
                }
                self.chassis_alt += step_delta * follow;
                // Allow up to 0.18m of tire/shock compression below nominal surf_h (prevents sudden vertical pops!)
                let min_alt = surf_h - 0.18;
                if self.chassis_alt < min_alt {
                    self.chassis_alt = min_alt;
                }
                // Carry smooth geometric slope velocity -> natural hill crest jumps, ZERO curb/segment hops!
                self.vel_up = slope_v_up;
            } else {
                // Airborne ballistic arc under planet gravity!
                self.grounded = false;
                // Over the Moon the thrusters bring the rover down again, gently from high up
                self.vel_up -= if on_moon { g + 5.2 * smoothstep(9.0, 2.0, gap) } else { g } * hdt;
                if on_moon {
                    self.vel_up = self.vel_up.max(-24.0);
                }
                self.chassis_alt += self.vel_up * hdt;
                // Check bridge underside ceiling if jumping underneath an elevated viaduct
                if let Some(ceil_h) = s_c.ceiling_m {
                    let top_alt = self.chassis_alt + Self::EYE_HEIGHT_M + 0.3;
                    if top_alt > ceil_h && self.vel_up > 0.0 {
                        self.chassis_alt = ceil_h - Self::EYE_HEIGHT_M - 0.3;
                        self.vel_up = -self.vel_up * 0.25;
                    }
                }
                if self.chassis_alt <= surf_h {
                    self.susp_vel += (-self.vel_up * 0.45).min(4.5);
                    self.chassis_alt = surf_h;
                    self.vel_up = slope_v_up.min(0.0);
                    self.grounded = true;
                }
            }

            // Damped harmonic suspension spring (natural freq ~10.5 rad/s, zeta ~0.72)
            let susp_acc = -110.0 * self.susp_comp - 15.2 * self.susp_vel;
            self.susp_vel += susp_acc * hdt;
            self.susp_comp = (self.susp_comp + self.susp_vel * hdt).clamp(-0.24, 0.32);

            // Smooth ground pitch/roll tracking (eliminates high-frequency pitch chatter over 25m road joints!)
            let g_lerp = 1.0 - (-hdt * if self.grounded { if self.on_road { 8.5 } else { 11.5 } } else { 2.0 }).exp();
            let target_gp = if self.grounded { g_pitch } else { (self.vel_up / speed.max(8.0)).atan().clamp(-0.4, 0.4) };
            let target_gr = if self.grounded { g_roll } else { 0.0 };
            self.ground_pitch += (target_gp - self.ground_pitch) * g_lerp;
            self.ground_roll += (target_gr - self.ground_roll) * g_lerp;

            // -----------------------------------------------------------------
            // 3. Pedals, 6-Speed Automatic Gearbox, Handbrake & Steering Actuator
            // -----------------------------------------------------------------
            let tb = inp.throttle_brake.clamp(-1.0, 1.0);
            let mut throttle = 0.0f64;
            let mut brake = 0.0f64;
            let mut reverse_thr = 0.0f64;

            if tb > 0.03 {
                if v_long < -0.7 {
                    brake = tb;
                } else {
                    throttle = tb;
                }
            } else if tb < -0.03 {
                if v_long > 0.85 {
                    brake = -tb;
                } else {
                    reverse_thr = -tb;
                }
            }

            self.throttle = throttle.max(reverse_thr);
            self.brake = brake;
            self.handbrake = inp.handbrake;
            self.turbo = inp.boost && (throttle > 0.1 || reverse_thr > 0.1);

            // Automatic 6-speed gear selection + RPM
            if reverse_thr > 0.05 || v_long < -0.4 {
                self.gear = -1;
                let rev_rpm = 1000.0 + (v_long.abs() / WHEEL_R) * 3.4 * FINAL_DRIVE * (60.0 / std::f64::consts::TAU);
                self.rpm += (rev_rpm.clamp(950.0, 6200.0) - self.rpm) * (1.0 - (-hdt * 12.0).exp());
            } else if speed < 0.35 && throttle < 0.05 {
                self.gear = 1;
                self.rpm += (950.0 - self.rpm) * (1.0 - (-hdt * 10.0).exp());
            } else {
                if self.gear < 1 {
                    self.gear = 1;
                }
                let gi = (self.gear - 1) as usize;
                let wheel_rpm = (v_long.max(0.0) / WHEEL_R) * (60.0 / std::f64::consts::TAU);
                let target_rpm = (wheel_rpm * GEAR_RATIOS[gi] * FINAL_DRIVE).max(1050.0 + throttle * 1600.0);
                if target_rpm > 6100.0 && self.gear < 6 {
                    self.gear += 1;
                } else if target_rpm < 2450.0 && self.gear > 1 {
                    self.gear -= 1;
                }
                let gi2 = (self.gear - 1) as usize;
                let rpm_now = (wheel_rpm * GEAR_RATIOS[gi2] * FINAL_DRIVE)
                    .max(950.0 + throttle * 1850.0)
                    .clamp(950.0, 7450.0);
                self.rpm += (rpm_now - self.rpm) * (1.0 - (-hdt * 14.0).exp());
            }

            // Speed-sensitive progressive front-wheel steering actuator
            let max_steer = (0.58 / (1.0 + 0.024 * speed)).clamp(0.16, 0.58);
            let target_steer = inp.steer.clamp(-1.0, 1.0) * max_steer;
            let steer_speed = if target_steer.abs() > self.steer_angle.abs() { 3.6 } else { 5.4 };
            let max_step = steer_speed * hdt;
            let ds = (target_steer - self.steer_angle).clamp(-max_step, max_step);
            self.steer_angle += ds;

            // -----------------------------------------------------------------
            // 4. Longitudinal & Lateral Tire Physics (Pacejka + Weight Transfer + Drift!)
            // -----------------------------------------------------------------
            let mut ax_local;
            let ay_local;
            let mut yaw_acc = 0.0f64;

            if self.grounded {
                // Aerodynamic drag (zero in lunar vacuum!) + rolling resistance + gravity slope
                let rho_air = if on_moon { 0.0 } else { 1.225 };
                let f_aero_x = -0.5 * rho_air * 0.34 * 2.15 * v_long * v_long.abs();
                let c_rr = if on_moon { 0.055 } else if self.on_road { 0.014 } else { 0.036 };
                let f_roll_x = if v_long.abs() > 0.05 { -c_rr * MASS * g * v_long.signum() } else { 0.0 };
                let f_slope_x = -MASS * g * self.ground_pitch.sin();
                // Right side higher (`ground_roll > 0`) => gravity pulls downhill toward `-right`!
                let f_slope_y = -MASS * g * self.ground_roll.sin();

                // Engine drive force (bell-shaped torque curve × gear ratio × turbo)
                let rpm_n = ((self.rpm - 950.0) / 6400.0).clamp(0.0, 1.0);
                let torque_curve = 0.68 + 0.32 * (1.0 - (rpm_n - 0.58).powi(2) * 2.2).max(0.2);
                let turbo_mult = if self.turbo { 1.55 } else { 1.0 };
                let top_v = if on_moon { if self.turbo { 44.0 } else { 26.0 } } else if self.turbo { 66.0 } else { 45.5 }; // ~238 km/h turbo, ~164 km/h normal
                let f_drive = if throttle > 0.0 && v_long < top_v {
                    let gi = (self.gear.max(1) - 1) as usize;
                    let base_t = 340.0 * torque_curve * GEAR_RATIOS[gi] * FINAL_DRIVE / WHEEL_R;
                    // Smooth traction ceiling so launch feels punchy without absurd wheelspin
                    let max_launch = MASS * (if self.turbo { 11.8 } else { 8.4 }) * self.grip_mu.min(1.25);
                    (base_t * throttle * turbo_mult).min(max_launch)
                } else if reverse_thr > 0.0 && v_long > -14.5 {
                    -MASS * 5.8 * reverse_thr
                } else if v_long.abs() > 0.3 {
                    // Natural engine braking when coasting off-throttle
                    -MASS * 0.72 * v_long.signum()
                } else {
                    0.0
                };

                // Foot brake & handbrake longitudinal braking force
                let f_brake = if brake > 0.0 && v_long.abs() > 0.08 {
                    -MASS * 15.2 * self.grip_mu.clamp(0.55, 1.25) * brake * v_long.signum()
                } else {
                    0.0
                };
                let f_hbrake = if inp.handbrake && v_long.abs() > 0.3 {
                    -MASS * 5.2 * self.grip_mu.clamp(0.55, 1.2) * v_long.signum()
                } else {
                    0.0
                };

                let f_long_total = f_drive + f_brake + f_hbrake + f_aero_x + f_roll_x + f_slope_x;
                ax_local = f_long_total / MASS;

                // Longitudinal weight transfer: braking loads front tires (sharp turn-in), accel loads rear!
                let transfer = (MASS * ax_local * CG_HEIGHT / WHEELBASE).clamp(-0.32 * MASS * load_g, 0.32 * MASS * load_g);
                let fz_front = (MASS * load_g * (HALF_WB_R / WHEELBASE) - transfer).max(MASS * load_g * 0.18);
                let fz_rear = (MASS * load_g * (HALF_WB_F / WHEELBASE) + transfer).max(MASS * load_g * 0.18);

                // Slip angle of whole chassis (positive when nose points right of velocity -> right-hand drift!)
                let chassis_slip = if speed > 2.5 {
                    (-v_lat).atan2(v_long.abs().max(1.0))
                } else {
                    0.0
                };

                // Blend kinematic Ackermann steering at very low speed (< 2.8 m/s) into full Pacejka tire dynamics!
                if speed < 2.2 {
                    // Clean low-speed parking / U-turn kinematics with zero slip jitter
                    let kin_yaw = (v_long / WHEELBASE) * self.steer_angle.tan();
                    self.yaw_rate += (kin_yaw - self.yaw_rate) * (1.0 - (-hdt * 18.0).exp());
                    // Strong lateral tire scrub when rolling slowly
                    ay_local = -v_lat * 14.0 + f_slope_y / MASS;
                    // Clean dead-stop hold when pedals released & nearly stopped
                    if throttle < 0.02 && reverse_thr < 0.02 && (brake > 0.05 || speed < 0.35) {
                        if v_long.abs() < 0.45 && f_slope_x.abs() < MASS * 2.2 {
                            ax_local = -v_long * 12.0;
                        }
                    }
                } else {
                    // Gentle counter-steer stability assist when sliding sideways so keyboard/touch drifts feel heroic!
                    let assist_steer = if chassis_slip.abs() > 0.12 && v_long > 5.0 {
                        // Gently counter-steers into the skid if player isn't actively spinning deeper
                        let counter = -chassis_slip * 0.34;
                        (self.steer_angle + counter).clamp(-0.62, 0.62)
                    } else {
                        self.steer_angle
                    };

                    let vx_eff = v_long.abs().max(2.2);
                    let dir_s = if v_long >= 0.0 { 1.0 } else { -1.0 };

                    // Front & Rear lateral tire slip angles
                    let alpha_f = (v_lat + HALF_WB_F * self.yaw_rate).atan2(vx_eff) - assist_steer * dir_s;
                    let alpha_r = (v_lat - HALF_WB_R * self.yaw_rate).atan2(vx_eff);

                    // Friction-circle rear grip reduction under hard power-oversteer OR handbrake drift!
                    let power_slip = if throttle > 0.65 && speed > 11.0 && (self.steer_angle.abs() > 0.10 || chassis_slip.abs() > 0.14) {
                        if self.turbo { 0.56 } else { 0.72 }
                    } else {
                        1.0
                    };
                    let rear_grip_k = if inp.handbrake {
                        0.26 // handbrake breaks rear traction cleanly into a sweeping drift!
                    } else {
                        power_slip
                    };

                    // Pacejka lateral tire forces (asphalt: crisp peak; off-road: progressive rally slide)
                    let stiffness = if self.on_road { 6.8 } else { 5.2 };
                    let fy_front = -self.grip_mu * fz_front * pacejka_norm(alpha_f, stiffness, 1.38, 0.35);
                    let fy_rear = -self.grip_mu * rear_grip_k * fz_rear * pacejka_norm(alpha_r, stiffness * 0.92, 1.32, 0.40);

                    // Slight drift-initiation yaw impulse when tapping handbrake while steering at speed
                    let drift_kick = if inp.handbrake && v_long > 7.0 && self.steer_angle.abs() > 0.06 {
                        self.steer_angle.signum() * 2400.0 * (1.0 - (chassis_slip.abs() / 0.58).min(1.0))
                    } else {
                        0.0
                    };

                    // Yaw damping prevents uncontrollable high-speed spinouts while preserving 20-45 deg drifts
                    let yaw_damp = -self.yaw_rate * (420.0 + 38.0 * speed);
                    let torque_z = HALF_WB_F * fy_front - HALF_WB_R * fy_rear + drift_kick + yaw_damp;

                    ay_local = (fy_front + fy_rear + f_slope_y) / MASS;
                    yaw_acc = torque_z / I_Z;
                }
            } else {
                // Airborne: only light air drag & gentle yaw damping
                let rho_air = if on_moon { 0.0 } else { 1.225 };
                ax_local = -0.5 * rho_air * 0.34 * 2.15 * v_long * v_long.abs() / MASS;
                ay_local = -0.5 * rho_air * 0.45 * 2.15 * v_lat * v_lat.abs() / MASS;
                yaw_acc = -self.yaw_rate * 1.4 + if on_moon { 2.6 * self.steer_angle } else { 0.0 };
            }

            // Integrate chassis velocity in local frame, then map back to world tangent vector!
            let new_v_long = v_long + (ax_local + v_lat * self.yaw_rate) * hdt;
            let new_v_lat = v_lat + (ay_local - v_long * self.yaw_rate) * hdt;
            self.yaw_rate = (self.yaw_rate + yaw_acc * hdt).clamp(-2.6, 2.6);

            // Prevent brake from reversing velocity across zero in one substep
            let new_v_long = if brake > 0.1 && (v_long * new_v_long) < 0.0 {
                0.0
            } else {
                new_v_long
            };

            // Rotate heading `fwd` around planet `up` by `-yaw_rate * hdt` (positive yaw_rate = RIGHT!)
            let q_yaw = DQuat::from_axis_angle(up, -self.yaw_rate * hdt);
            self.fwd = q_yaw.rotate_vec(self.fwd);
            self.fwd = self.fwd.sub(up.scale(self.fwd.dot(up))).normalize();
            let new_right = self.fwd.cross(up).normalize();

            self.vel_horiz = self.fwd.scale(new_v_long).add(new_right.scale(new_v_lat));

            self.around -= self.around.signum() * hdt.min(self.around.abs());
            // Advance horizontal position along the sphere surface
            pos_base = pos_base.add(self.vel_horiz.scale(hdt));

            // -----------------------------------------------------------------
            // 5. Solid Obstacle Deflection (Buildings & Elevated Bridge Guardrails!)
            // -----------------------------------------------------------------
            if let Some((push_vec, hit_nrm)) = obstacle_fn(pos_base, self.chassis_alt, Self::CAR_RADIUS_M, self.on_bridge) {
                pos_base = pos_base.add(push_vec);
                let vn = self.vel_horiz.dot(hit_nrm);
                if vn < 0.0 {
                    // Slide along the wall: mild bounce, and friction in proportion to how hard the car hits it
                    let v_norm = hit_nrm.scale(vn);
                    let v_tang = self.vel_horiz.sub(v_norm);
                    self.vel_horiz = v_tang.scale(1.0 - (0.35 * -vn / v_tang.len().max(1e-6)).min(0.5)).sub(v_norm.scale(0.24));
                    self.yaw_rate *= 0.65;
                }
                // Rocks lie everywhere on the Moon: the rover feels its way around them
                if on_moon && throttle > 0.2 && self.fwd.dot(hit_nrm) < -0.05 {
                    let up = pos_base.sub(body_center).normalize();
                    let side = up.cross(hit_nrm).normalize();
                    // Once begun to one hand it keeps to it, or it would never come out between two rocks
                    if self.around == 0.0 {
                        self.around = if side.dot(self.fwd) < 0.0 { -1.0 } else { 1.0 };
                    }
                    let side = side.scale(self.around.signum());
                    self.around = self.around.signum() * 2.5;
                    self.fwd = self.fwd.add(side.scale(2.2 * hdt)).normalize();
                    self.vel_horiz = self.vel_horiz.add(side.scale(5.0 * throttle * hdt));
                }
            }

            // Re-project `pos_base` cleanly onto exact planet radius + `chassis_alt`
            let new_up = pos_base.sub(body_center).normalize();
            pos_base = body_center.add(new_up.scale(planet_r + self.chassis_alt));

            // Advance animated 3D tire spin angle (`omega = v_long / WHEEL_R`, boosted during wheelspin launch,
            // slowed slightly on locked hard braking / handbrake!)
            let launch_spin = self.grounded
                && throttle > 0.72
                && ((self.turbo && speed < 48.0) || (speed < 18.0 && self.gear <= 2));
            let spin_mult = if launch_spin {
                1.55
            } else if brake > 0.55 && speed > 6.5 {
                0.35
            } else {
                1.0
            };
            let wheel_omega = (v_long / WHEEL_R) * spin_mult;
            self.wheel_spin_rad = (self.wheel_spin_rad + wheel_omega * hdt).rem_euclid(std::f64::consts::TAU);

            last_accel_long = ax_local;
            last_accel_lat = ay_local;
        }

        // ---------------------------------------------------------------------
        // 6. Dynamic Body Pitch (Squat/Dive), Cornering Roll & Drift Telemetry
        // ---------------------------------------------------------------------
        let up = pos_base.sub(body_center).normalize();
        self.fwd = self.fwd.sub(up.scale(self.fwd.dot(up))).normalize();
        let right = self.fwd.cross(up).normalize();
        self.vel_horiz = self.vel_horiz.sub(up.scale(self.vel_horiz.dot(up)));

        self.v_long = self.vel_horiz.dot(self.fwd);
        self.v_lat = self.vel_horiz.dot(right);
        self.speed_mps = self.v_long.hypot(self.v_lat);

        let slip_rad = if self.speed_mps > 4.5 && self.v_long > 1.5 {
            (-self.v_lat).atan2(self.v_long)
        } else {
            0.0
        };
        self.drift_deg = slip_rad.abs().to_degrees();
        self.is_drifting = self.grounded && self.speed_mps > 7.5 && self.drift_deg > 10.0;

        // Compute physical tire slip / wheelspin intensity (`0.0` during normal steady driving!):
        // Smoke & dust emit ONLY during actual tire slip: drift, handbrake slide, hard launch/turbo peel-out, or hard braking!
        let mut slip_amt = 0.0f64;
        if self.grounded {
            if self.is_drifting {
                slip_amt = slip_amt.max(((self.drift_deg - 8.0) / 26.0).clamp(0.32, 1.0));
            }
            if self.handbrake && self.speed_mps > 3.2 {
                slip_amt = slip_amt.max((self.speed_mps / 14.0).clamp(0.38, 1.0));
            }
            // Hard launch / turbo wheelspin (high throttle + strong forward accel or low-gear peel-out!)
            if self.throttle > 0.72 && self.speed_mps > 0.6 {
                if self.turbo && (last_accel_long > 4.2 || self.speed_mps < 26.0) {
                    slip_amt = slip_amt.max((0.55 + (last_accel_long / 14.0).clamp(0.0, 0.45)).min(1.0));
                } else if self.gear <= 2 && last_accel_long > 5.0 && self.speed_mps < 16.0 {
                    slip_amt = slip_amt.max(((last_accel_long - 4.5) / 5.5).clamp(0.28, 0.85));
                }
            }
            // Hard braking tire lock-up
            if self.brake > 0.55 && self.speed_mps > 6.5 {
                slip_amt = slip_amt.max(((self.brake - 0.50) * 1.6 * (self.speed_mps / 18.0).min(1.0)).clamp(0.30, 0.92));
            }
        }
        self.wheel_slip = slip_amt;

        // Dynamic body pitch (nose up on hard accel, nose dive on hard braking) & outward corner roll
        let target_bp = (last_accel_long * 0.0068).clamp(-0.068, 0.055);
        let target_br = (last_accel_lat * 0.0085).clamp(-0.095, 0.095);
        let dyn_lerp = 1.0 - (-dt * 8.5).exp();
        self.body_pitch += (target_bp - self.body_pitch) * dyn_lerp;
        self.body_roll += (target_br - self.body_roll) * dyn_lerp;

        // Smooth camera look-into-travel-direction offset during drifts (positive slip_rad = right drift -> travel is +left around +up!)
        let target_slip_cam = if self.speed_mps > 6.0 && self.v_long > 1.0 {
            (slip_rad * 0.36).clamp(-0.30, 0.30)
        } else {
            0.0
        };
        self.cam_slip_yaw += (target_slip_cam - self.cam_slip_yaw) * (1.0 - (-dt * 6.5).exp());

        // Save exact physical chassis world pose for 3rd-person Voxel Buggy rendering!
        self.pos_abs = body_center.add(up.scale(planet_r + (self.chassis_alt - self.susp_comp * 0.45)));
        let b_pitch = (self.ground_pitch + self.body_pitch).clamp(-0.65, 0.65);
        let b_roll = (self.ground_roll + self.body_roll).clamp(-0.42, 0.42);
        let b_right0 = self.fwd.cross(up).normalize();
        let bf = self.fwd.scale(b_pitch.cos()).add(up.scale(b_pitch.sin())).normalize();
        let qb_roll = DQuat::from_axis_angle(bf, -b_roll);
        let br = qb_roll.rotate_vec(b_right0).normalize();
        self.body_fwd = bf;
        self.body_up = br.cross(bf).normalize();

        // ---------------------------------------------------------------------
        // 7. Build Driver's-Eye Camera Transform (`cam_abs`, `quat`)
        // ---------------------------------------------------------------------
        let total_pitch = (self.ground_pitch + self.body_pitch + self.cam_look_pitch).clamp(-0.75, 0.78);
        let total_roll = (self.ground_roll + self.body_roll).clamp(-0.45, 0.45);
        let total_yaw_off = self.cam_look_yaw + self.cam_slip_yaw;

        // Rotate horizontal heading by camera yaw offset
        let q_cam_yaw = DQuat::from_axis_angle(up, total_yaw_off);
        let cam_horiz = q_cam_yaw.rotate_vec(self.fwd).normalize();
        let cam_right0 = cam_horiz.cross(up).normalize();

        // Apply pitch around `cam_right0` and roll around `cam_fwd` (`-total_roll` raises right side when `total_roll > 0`!)
        let cam_fwd = cam_horiz.scale(total_pitch.cos()).add(up.scale(total_pitch.sin())).normalize();
        let q_roll = DQuat::from_axis_angle(cam_fwd, -total_roll);
        let cam_right = q_roll.rotate_vec(cam_right0).normalize();
        let cam_up = cam_right.cross(cam_fwd).normalize();

        let quat = DQuat::from_basis(cam_right, cam_up, cam_fwd.neg());
        let eye_alt = self.chassis_alt + Self::EYE_HEIGHT_M - self.susp_comp;
        let new_cam_abs = body_center.add(up.scale(planet_r + eye_alt));

        (new_cam_abs, quat)
    }

    /// Compute smooth Third-Person Chase Camera transform orbiting behind the voxel car!
    pub fn chase_camera<F>(
        &self,
        on_moon: bool,
        moon_center: DVec3,
        surface_fn: &F,
    ) -> (DVec3, DQuat)
    where
        F: Fn(DVec3, f64) -> SurfaceHit,
    {
        let body_center = if on_moon { moon_center } else { DVec3::ZERO };
        let planet_r = if on_moon { R_MOON } else { R_EARTH };
        let up = self.pos_abs.sub(body_center).normalize();

        let yaw_off = self.cam_look_yaw + self.cam_slip_yaw * 0.75;
        let q_yaw = DQuat::from_axis_angle(up, yaw_off);
        let trail_dir = q_yaw.rotate_vec(self.fwd).normalize();
        let pitch_add = (-self.cam_look_pitch * 0.65).clamp(-0.22, 0.45);
        let chase_dist = 9.2 + (self.speed_mps * 0.055).min(2.8);
        let chase_h = 3.35 + pitch_add * 4.5;

        let mut cam_p = self
            .pos_abs
            .sub(trail_dir.scale(chase_dist))
            .add(up.scale(chase_h));

        // Clamp chase camera safely above terrain/roads so it never clips underground on hills!
        let c_up = cam_p.sub(body_center).normalize();
        let c_hit = surface_fn(cam_p, self.chassis_alt + 2.5);
        let min_r = planet_r + c_hit.height_m + 1.15;
        if cam_p.sub(body_center).len() < min_r {
            cam_p = body_center.add(c_up.scale(min_r));
        }

        let target = self.pos_abs.add(up.scale(1.55)).add(self.fwd.scale(2.2));
        let look_fwd = target.sub(cam_p).normalize();
        let look_right = look_fwd.cross(up).normalize();
        let look_up = look_right.cross(look_fwd).normalize();
        let q = DQuat::from_basis(look_right, look_up, look_fwd.neg());
        (cam_p, q)
    }

    /// Compact gear label (`R`, `N`, `1`..`6`).
    pub fn gear_label(&self) -> &'static str {
        match self.gear {
            -1 => "R",
            0 => "N",
            1 => "1",
            2 => "2",
            3 => "3",
            4 => "4",
            5 => "5",
            _ => "6",
        }
    }

    /// Surface label in Japanese for the Driving HUD.
    pub fn surface_label(&self, on_moon: bool) -> &'static str {
        if !self.grounded {
            "空中"
        } else if on_moon {
            "月面"
        } else if self.on_bridge {
            "高架橋"
        } else if self.on_road {
            "舗装路"
        } else {
            "オフロード"
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// On the Moon: on its wheels nearly all the time, up and down craters, and it goes where it is steered.
    #[test]
    fn the_rover_drives_on_the_moon() {
        let mc = DVec3::new(3.8e8, 0.0, 0.0);
        let surf = |p: DVec3, _: f64| crate::flight::FlightSim::default_surface_hit(p, true, mc);
        let none = |_: DVec3, _: f64, _: f64, _: bool| None;
        let (mut air, mut steps, mut stuck) = (0, 0, 0);
        for k in 0..16 {
            let (a, y) = (k as f64 * 2.4, (k as f64 - 7.5) / 9.0);
            let d = DVec3::new(a.cos() * (1.0 - y * y).sqrt(), y, a.sin() * (1.0 - y * y).sqrt());
            let mut v = VehicleState::default();
            let h = crate::moon::moon_height(d.x, d.y, d.z, 0.0);
            let (mut cam, _) = v.reset_at(mc.add(d.scale(R_MOON + h + 1.0)), d.cross(DVec3::Y).normalize(), true, mc, &surf);
            let start = v.pos_abs;
            let mut drive = |v: &mut VehicleState, s: f64, n: i32| for _ in 0..n {
                let i = VehicleInput { throttle_brake: 1.0, steer: s, handbrake: false, boost: false, look_dx: 0.0, look_dy: 0.0 };
                cam = v.step(1.0 / 60.0, cam, true, mc, &i, &surf, &none).0;
                steps += 1;
                air += !v.grounded as i32;
            };
            drive(&mut v, 0.0, 900);
            let gone = v.pos_abs.dist(start);
            let (f0, mut turn, mut f) = (v.fwd, 0.0, v.fwd);
            for _ in 0..30 {
                drive(&mut v, 1.0, 10);
                turn += f.dot(v.fwd).clamp(-1.0, 1.0).acos().to_degrees();
                f = v.fwd;
            }
            println!("ROVER {k}: {gone:.0} m in 15 s, turns {turn:.0} deg in 5 s (net {:.0}), {:.0} m/s", f0.dot(f).clamp(-1.0, 1.0).acos().to_degrees(), v.speed_mps);
            stuck += (gone < 120.0) as i32;
            assert!(turn > 60.0, "{k} hardly turns: {turn}");
        }
        // Down the wall of a crater with a city in it, and across its floor
        for s in crate::structures::all_structures().iter().filter(|s| s.on_moon && s.flat > 0.0).step_by(4) {
            let mut v = VehicleState::default();
            let c = s.center.normalize();
            let d = c.add(s.right.scale(1.45 * s.flat / R_MOON)).normalize();
            let h = crate::moon::moon_height(d.x, d.y, d.z, 0.0);
            let (mut cam, _) = v.reset_at(mc.add(d.scale(R_MOON + h + 1.0)), s.right.neg(), true, mc, &surf);
            let (mut up, mut high) = (0, 0.0f64);
            for _ in 0..1500 {
                let i = VehicleInput { throttle_brake: 1.0, steer: 0.0, handbrake: false, boost: false, look_dx: 0.0, look_dy: 0.0 };
                cam = v.step(1.0 / 60.0, cam, true, mc, &i, &surf, &none).0;
                up += !v.grounded as i32;
                high = high.max(v.chassis_alt - surf(v.pos_abs, 0.0).height_m);
            }
            println!("ROVER at {}: {:.0} m lower, {:.0} % in the air, up to {high:.1} m, {:.0} m/s", s.label(), h - v.chassis_alt, up as f64 / 15.0, v.speed_mps);
            assert!(up < 500 && high < 14.0);
        }
        // Straight at a rock: around it and on
        let d = DVec3::new(0.6, 0.3, 0.7).normalize();
        let h = crate::moon::moon_height(d.x, d.y, d.z, 0.0);
        let mut v = VehicleState::default();
        let ahead = d.cross(DVec3::Y).normalize();
        let (mut cam, _) = v.reset_at(mc.add(d.scale(R_MOON + h + 1.0)), ahead, true, mc, &surf);
        let (start, rock) = (v.pos_abs, v.pos_abs.add(v.fwd.scale(40.0)));
        let across = v.fwd.cross(d).normalize();
        // Three in a row, with gaps that are too narrow
        let rocks = [-1.0, 0.0, 1.0].map(|k| rock.add(across.scale(k * 6.0)));
        let block = |p: DVec3, _: f64, r: f64, _: bool| rocks.iter().find_map(|rock| {
            let off = p.sub(*rock);
            let up = p.sub(mc).normalize();
            let flat = off.sub(up.scale(off.dot(up)));
            (flat.len() < 2.5 + r).then(|| { let n = flat.normalize(); (n.scale(2.5 + r - flat.len()), n) })
        });
        for _ in 0..900 {
            let i = VehicleInput { throttle_brake: 1.0, steer: 0.0, handbrake: false, boost: false, look_dx: 0.0, look_dy: 0.0 };
            cam = v.step(1.0 / 60.0, cam, true, mc, &i, &surf, &block).0;
        }
        println!("ROVER {:.0} m from the start after a rock", v.pos_abs.dist(start));
        assert!(v.pos_abs.dist(start) > 110.0);
        println!("ROVER {:.0} % in the air, {stuck} stuck", 100.0 * air as f64 / steps as f64);
        assert!(air * 5 < steps && stuck <= 2);
    }
    use crate::road_net::{CellRoadCollider, RoadKind, RoadSegment};

    #[test]
    fn test_accel_brake_reverse_drift_and_viaduct_collision() {
        let up = DVec3::new(0.0, 1.0, 0.0);
        let east = DVec3::new(1.0, 0.0, 0.0);
        let north = DVec3::new(0.0, 0.0, -1.0);
        let center = up.scale(R_EARTH);

        // Build a synthetic elevated viaduct bridge along +north from z=-20..+220 at deck_h=45m over river at 30m
        let collider = CellRoadCollider {
            center,
            east,
            north,
            up,
            segments: vec![RoadSegment {
                x0: 0.0,
                z0: -20.0,
                x1: 0.0,
                z1: 220.0,
                h0: 45.0,
                h1: 45.0,
                half_w: 9.5,
                kind: RoadKind::Highway,
                is_bridge: true,
            }],
            junction_pads: Vec::new(), lot_pads: Vec::new(),
            buildings: Vec::new(),
            ..Default::default()
        };

        let surf = |pos_abs: DVec3, ref_alt: f64| -> SurfaceHit {
            let (deck, ceil) = collider.query_road_deck(pos_abs, ref_alt);
            if let Some((dh, is_br, _)) = deck {
                SurfaceHit { height_m: dh, is_road: true, is_bridge: is_br, ceiling_m: ceil, grip_mu: 1.18 }
            } else {
                SurfaceHit { height_m: 30.0, is_road: false, is_bridge: false, ceiling_m: ceil, grip_mu: 0.88 }
            }
        };
        let obs = |pos_abs: DVec3, alt: f64, rad: f64, on_br: bool| -> Option<(DVec3, DVec3)> {
            collider.resolve_obstacles(pos_abs, alt, rad, on_br)
        };

        // 1. Spawn above viaduct -> must land ON deck (45m), NOT fall through to river (30m)!
        let mut v = VehicleState::default();
        let spawn = up.scale(R_EARTH + 55.0);
        let (mut cam, _) = v.reset_at(spawn, north, false, DVec3::ZERO, &surf);
        assert!((v.chassis_alt - 45.0).abs() < 0.1, "expected deck_h=45m, got {}", v.chassis_alt);
        assert!(v.on_bridge, "must detect viaduct bridge deck");

        // 2. Accelerate straight for 3.5s on viaduct -> speed rises, gear upshifts, stays on deck!
        let gas = VehicleInput { throttle_brake: 1.0, steer: 0.0, handbrake: false, boost: false, look_dx: 0.0, look_dy: 0.0 };
        for _ in 0..210 {
            let (c, _) = v.step(1.0 / 60.0, cam, false, DVec3::ZERO, &gas, &surf, &obs);
            cam = c;
        }
        assert!(v.speed_mps > 20.0, "expected >20 m/s after 3.5s accel, got {}", v.speed_mps);
        assert!(v.gear >= 2, "expected upshift to gear >= 2, got {}", v.gear);
        assert!((v.chassis_alt - 45.0).abs() < 0.25, "must stay on viaduct deck, got {}", v.chassis_alt);

        // 2b. Leaning on the parapet at a shallow angle scrapes along it instead of sticking to it
        let side = v.fwd.cross(cam.normalize()).normalize();
        v.fwd = v.fwd.scale(0.95).add(side.scale(0.31)).normalize();
        v.vel_horiz = v.fwd.scale(0.5);
        for _ in 0..90 {
            let (c, _) = v.step(1.0 / 60.0, cam, false, DVec3::ZERO, &gas, &surf, &obs);
            cam = c;
        }
        assert!(v.speed_mps > 4.0, "stuck to the parapet at {} m/s", v.speed_mps);

        // 3. Initiate Handbrake Drift (steer right + handbrake on flat open asphalt)
        let flat_asphalt = |_p: DVec3, _alt: f64| SurfaceHit {
            height_m: 45.0, is_road: true, is_bridge: false, ceiling_m: None, grip_mu: 1.18,
        };
        let no_obs = |_p: DVec3, _alt: f64, _r: f64, _b: bool| None;
        let drift_inp = VehicleInput { throttle_brake: 0.8, steer: 1.0, handbrake: true, boost: false, look_dx: 0.0, look_dy: 0.0 };
        let mut max_drift = 0.0f64;
        for _ in 0..45 {
            let (c, _) = v.step(1.0 / 60.0, cam, false, DVec3::ZERO, &drift_inp, &flat_asphalt, &no_obs);
            cam = c;
            max_drift = max_drift.max(v.drift_deg);
        }
        assert!(max_drift > 14.0, "expected handbrake drift > 14 deg, got {}", max_drift);

        // 4. Full foot brake -> stop -> continue holding S -> engage Reverse!
        let brake_inp = VehicleInput { throttle_brake: -1.0, steer: 0.0, handbrake: false, boost: false, look_dx: 0.0, look_dy: 0.0 };
        for _ in 0..240 {
            let (c, _) = v.step(1.0 / 60.0, cam, false, DVec3::ZERO, &brake_inp, &flat_asphalt, &no_obs);
            cam = c;
        }
        assert_eq!(v.gear, -1, "expected reverse gear R");
        assert!(v.v_long < -3.0, "expected reversing velocity < -3 m/s, got {}", v.v_long);

        // 5. Driving UNDERNEATH viaduct (starting at ground 30m) must stay at 30m with ceiling!
        let under_hit = surf(up.scale(R_EARTH + 30.0), 30.0);
        assert!((under_hit.height_m - 30.0).abs() < 0.1, "under-bridge must stay at ground 30m");
        assert!(under_hit.ceiling_m.is_some(), "under-bridge should report underside ceiling");
    }

    #[test]
    fn test_real_procedural_earth_viaduct_drivable() {
        use crate::scatter::{build_tile_scatter, SCATTER_LEVEL};
        use crate::terrain::terrain_height;
        use crate::tiles::sphere_dir_to_tile_key;

        let lat0 = 44.365f64.to_radians();
        let lon0 = (-120.595f64).to_radians();
        let d0 = DVec3::new(lat0.cos() * lon0.cos(), lat0.sin(), lat0.cos() * lon0.sin()).normalize();
        let ck0 = sphere_dir_to_tile_key(d0, SCATTER_LEVEL);

        let mut found = None;
        for dy in -3i32..=3 {
            for dx in -3i32..=3 {
                let ck = crate::tiles::TileKey {
                    face: ck0.face,
                    level: SCATTER_LEVEL,
                    ix: (ck0.ix as i32 + dx) as u32,
                    iy: (ck0.iy as i32 + dy) as u32,
                };
                let (center, data) = build_tile_scatter(ck, false);
                let col = &data.collider;
                for seg in &col.segments {
                    if seg.is_bridge && seg.kind == RoadKind::Highway {
                        let mx = 0.5 * (seg.x0 + seg.x1);
                        let mz = 0.5 * (seg.z0 + seg.z1);
                        let mh = 0.5 * (seg.h0 + seg.h1);
                        let p = center.add(col.east.scale(mx)).add(col.north.scale(mz));
                        let pd = p.normalize();
                        let gh = terrain_height(pd.x, pd.y, pd.z, 5.45);
                        if mh - gh > 4.0 {
                            let lat = pd.y.asin().to_degrees();
                            let lon = pd.z.atan2(pd.x).to_degrees();
                            let seg_dir = col.east.scale(seg.x1 - seg.x0).add(col.north.scale(seg.z1 - seg.z0)).normalize();
                            let ref_a = if pd.y.abs() < 0.96 { DVec3::Y } else { DVec3::X };
                            let e_loc = ref_a.cross(pd).normalize();
                            let n_loc = pd.cross(e_loc).normalize();
                            let hdg = seg_dir.dot(e_loc).atan2(seg_dir.dot(n_loc)).to_degrees().rem_euclid(360.0);
                            println!("REAL_VIADUCT lat={:.6} lon={:.6} deck_h={:.2} ground_h={:.2} hdg={:.1}", lat, lon, mh, gh, hdg);
                            found = Some((col.query_road_deck(p, mh + 5.0), mh, gh));
                            break;
                        }
                    }
                }
                if found.is_some() {
                    break;
                }
            }
            if found.is_some() {
                break;
            }
        }
        let ((deck_opt, _), mh, gh) = found.expect("expected a real highway viaduct near city");
        let (dh, is_br, _) = deck_opt.expect("query_road_deck must hit real viaduct deck");
        assert!(is_br && (dh - mh).abs() < 0.5 && dh > gh + 3.5);
    }

    #[test]
    fn test_zero_staircase_bumps_on_sloped_road_and_zero_cross_cell_building_road_overlap() {
        use crate::scatter::{build_tile_scatter, SCATTER_LEVEL};
        use crate::tiles::sphere_dir_to_tile_key;

        // 1. Verify ZERO staircase bumps on a 5% sloped multi-segment highway (10 segments x 22m = 220m)!
        let up = DVec3::new(0.0, 1.0, 0.0);
        let east = DVec3::new(1.0, 0.0, 0.0);
        let north = DVec3::new(0.0, 0.0, -1.0);
        let center = up.scale(R_EARTH);
        let mut segs = Vec::new();
        for i in 0..10 {
            let z0 = (i as f64) * 22.0;
            let z1 = ((i + 1) as f64) * 22.0;
            let h0 = 100.0 + z0 * 0.05;
            let h1 = 100.0 + z1 * 0.05;
            segs.push(RoadSegment {
                x0: 0.0, z0, x1: 0.0, z1, h0, h1,
                half_w: 9.5, kind: RoadKind::Highway, is_bridge: false,
            });
        }
        let col = CellRoadCollider {
            center, east, north, up, segments: segs,
            junction_pads: Vec::new(), lot_pads: Vec::new(), buildings: Vec::new(),
            ..Default::default()
        };
        let mut prev_h = 100.0f64;
        let mut max_step_err = 0.0f64;
        for step in 1..200 {
            let z = (step as f64) * 1.0;
            let p = center.add(north.scale(z));
            let (deck, _) = col.query_road_deck(p, prev_h + 0.2);
            let (dh, _, _) = deck.expect("must hit sloped road");
            let expected = 100.0 + z * 0.05;
            max_step_err = max_step_err.max((dh - expected).abs());
            prev_h = dh;
        }
        assert!(max_step_err < 0.005, "sloped multi-segment road had staircase jump error {:.4}m!", max_step_err);

        // 2. Verify ZERO buildings overlap ANY road across ALL 5x5 = 25 L13 cells around (44.365, -120.595)
        //    (including cross-cell neighbors!)
        let lat0 = 44.365f64.to_radians();
        let lon0 = (-120.595f64).to_radians();
        let d0 = DVec3::new(lat0.cos() * lon0.cos(), lat0.sin(), lat0.cos() * lon0.sin()).normalize();
        let ck0 = sphere_dir_to_tile_key(d0, SCATTER_LEVEL);

        let mut built_cells = Vec::new();
        for dy in -2i32..=2 {
            for dx in -2i32..=2 {
                let ck = crate::tiles::TileKey {
                    face: ck0.face,
                    level: SCATTER_LEVEL,
                    ix: (ck0.ix as i32 + dx) as u32,
                    iy: (ck0.iy as i32 + dy) as u32,
                };
                built_cells.push(build_tile_scatter(ck, false));
            }
        }
        let mut total_bldgs = 0usize;
        let mut overlaps = 0usize;
        for (bi, (c_b, sc_b)) in built_cells.iter().enumerate() {
            let col_b = &sc_b.collider;
            for b in &col_b.buildings {
                total_bldgs += 1;
                let b_abs = c_b.add(col_b.east.scale(b.x as f64)).add(col_b.north.scale(b.z as f64));
                for (ri, (c_r, sc_r)) in built_cells.iter().enumerate() {
                    if c_r.dist(b_abs) > 1500.0 {
                        continue;
                    }
                    let col_r = &sc_r.collider;
                    let rel = b_abs.sub(*c_r);
                    let px = rel.dot(col_r.east);
                    let pz = rel.dot(col_r.north);
                    for seg in &col_r.segments {
                        if seg.kind == RoadKind::Alley {
                            // Residential alleys intentionally terminate right at a set-back building's front doorway!
                            continue;
                        }
                        let d = seg.dist_to_point(px, pz);
                        let b_rad = (b.width as f64) * 0.54;
                        if d < seg.half_w + b_rad * 0.85 {
                            if overlaps < 10 {
                                println!(
                                    "OVERLAP same_cell={} kind={} d={:.1} hw={:.1} brad={:.1} bx={:.0} bz={:.0} rx={:.0} rz={:.0}",
                                    bi == ri, seg.kind as u8, d, seg.half_w, b_rad, b.x, b.z, px, pz
                                );
                            }
                            overlaps += 1;
                            break;
                        }
                    }
                }
            }
        }
        println!("CROSS_CELL_CHECK total_bldgs={} overlaps={}", total_bldgs, overlaps);
        assert!(total_bldgs > 200, "expected city buildings in 5x5 patch");
        assert_eq!(overlaps, 0, "found {} building-on-road overlaps across 25 L13 cells!", overlaps);
    }

    #[test]
    fn test_aero_to_buggy_midair_transform_preserves_inertia_and_lands() {
        let flat_road = |_p: DVec3, _alt: f64| SurfaceHit {
            height_m: 100.0,
            is_road: true,
            is_bridge: false,
            ceiling_m: None,
            grip_mu: 1.18,
        };
        let no_obs = |_p: DVec3, _alt: f64, _r: f64, _b: bool| None;
        let mut v = VehicleState::default();
        let air_pos = DVec3::new(0.0, R_EARTH + 135.82, 0.0); // 35m above road!
        let air_vel = DVec3::new(62.0, 4.0, 0.0); // climbing slightly at 223 km/h!
        v.enter_from_inertia(air_pos, air_vel, DVec3::X, false, DVec3::ZERO, &flat_road);

        // 1. Exact midair position & 3D velocity preserved (NO instant ground snap!)
        assert!(!v.grounded, "midair transform must start airborne");
        assert!((v.chassis_alt - 135.0).abs() < 0.05, "expected alt=135m, got {}", v.chassis_alt);
        assert!((v.speed_mps - 62.0).abs() < 0.05, "expected horizontal speed=62 m/s, got {}", v.speed_mps);
        assert!((v.vel_up - 4.0).abs() < 0.05, "expected vel_up=+4 m/s, got {}", v.vel_up);

        // 2. Coast under gravity -> arcs up slightly, falls ballistically, touches down & keeps rolling!
        let coast = VehicleInput {
            throttle_brake: 0.0,
            steer: 0.0,
            handbrake: false,
            boost: false,
            look_dx: 0.0,
            look_dy: 0.0,
        };
        let mut peaked_higher = false;
        let mut landed = false;
        for _ in 0..300 {
            let p = v.pos_abs;
            let _ = v.step(1.0 / 60.0, p, false, DVec3::ZERO, &coast, &flat_road, &no_obs);
            if v.chassis_alt > 135.5 {
                peaked_higher = true;
            }
            if v.grounded {
                landed = true;
                break;
            }
        }
        assert!(peaked_higher, "expected upward ballistic arc from +4 m/s initial climb");
        assert!(landed, "expected buggy to fall under gravity and touch down on road");
        assert!(v.speed_mps > 40.0, "expected inertial horizontal roll preserved on landing, got {}", v.speed_mps);
    }

    #[test]
    fn test_buggy_collides_with_trees_rails_stations_and_passes_under_rail_overpass() {
        use crate::road_net::{CylinderCollider, OrientedBoxCollider, RailBarrierCollider};
        use crate::scatter::{build_tile_scatter, SCATTER_LEVEL};
        use crate::tiles::sphere_dir_to_tile_key;

        let up = DVec3::new(0.0, 1.0, 0.0);
        let east = DVec3::new(1.0, 0.0, 0.0);
        let north = DVec3::new(0.0, 0.0, -1.0);
        let center = up.scale(R_EARTH);

        let col = CellRoadCollider {
            center,
            east,
            north,
            up,
            cylinders: vec![CylinderCollider {
                x: 0.0,
                z: 18.0,
                radius: 0.9,
                base_h: 98.0,
                top_h: 120.0,
            }],
            oriented_boxes: vec![OrientedBoxCollider {
                x: 20.0,
                z: 0.0,
                half_w: 4.5,
                half_d: 12.0,
                cos_r: 1.0,
                sin_r: 0.0,
                base_h: 98.0,
                top_h: 112.0,
            }],
            rail_barriers: vec![
                // Surface railway track along East-West at z = 35m (height 100.35m)
                RailBarrierCollider {
                    x0: -40.0, z0: 35.0, x1: 40.0, z1: 35.0,
                    h0: 100.35, h1: 100.35, half_w: 2.05, is_elevated: false,
                },
                // Elevated railway viaduct at z = -20m (height 106.5m -> 6.5m headroom above ground 100m!)
                RailBarrierCollider {
                    x0: -40.0, z0: -20.0, x1: 40.0, z1: -20.0,
                    h0: 106.5, h1: 106.5, half_w: 2.45, is_elevated: true,
                },
            ],
            ..Default::default()
        };

        // 1. Driving straight into a Tree at (0, 18) MUST push the Buggy back!
        let p_tree = center.add(north.scale(16.5));
        assert!(
            col.resolve_obstacles(p_tree, 100.0, VehicleState::CAR_RADIUS_M, false).is_some(),
            "expected solid collision with tree trunk"
        );

        // 2. Driving straight into a Surface Railway Track at z = 35m MUST block the Buggy!
        let p_rail = center.add(north.scale(32.5));
        assert!(
            col.resolve_obstacles(p_rail, 100.0, VehicleState::CAR_RADIUS_M, false).is_some(),
            "expected solid collision with ground railway track"
        );

        // 3. Driving UNDERNEATH the Elevated Railway Overpass at z = -20m (alt 100m vs rail 106.5m) MUST pass freely!
        let p_under = center.add(north.scale(-20.0));
        assert!(
            col.resolve_obstacles(p_under, 100.0, VehicleState::CAR_RADIUS_M, false).is_none(),
            "buggy must pass cleanly underneath elevated railway overpass!"
        );
        // ...while hitting the viaduct deck if airborne at bridge height (alt 105.5m)!
        assert!(
            col.resolve_obstacles(p_under, 105.5, VehicleState::CAR_RADIUS_M, false).is_some(),
            "airborne buggy at bridge height must collide with railway viaduct deck!"
        );

        // 4. Driving into Train Station box at (20, 0) MUST block the Buggy!
        let p_station = center.add(east.scale(15.0));
        assert!(
            col.resolve_obstacles(p_station, 100.0, VehicleState::CAR_RADIUS_M, false).is_some(),
            "expected solid collision with train station"
        );

        // 5. Real procedural 3x3 city + forest patch MUST populate tree/landmark/prop cylinders, station boxes & rail barriers!
        let lat0 = 44.365f64.to_radians();
        let lon0 = (-120.595f64).to_radians();
        let d0 = DVec3::new(lat0.cos() * lon0.cos(), lat0.sin(), lat0.cos() * lon0.sin()).normalize();
        let ck0 = sphere_dir_to_tile_key(d0, SCATTER_LEVEL);
        let mut cyl_cnt = 0usize;
        let mut rail_cnt = 0usize;
        let mut station_cnt = 0usize;
        for dy in -1i32..=1 {
            for dx in -1i32..=1 {
                let k = crate::tiles::TileKey {
                    face: ck0.face,
                    level: SCATTER_LEVEL,
                    ix: (ck0.ix as i32 + dx) as u32,
                    iy: (ck0.iy as i32 + dy) as u32,
                };
                let (_, sc) = build_tile_scatter(k, false);
                cyl_cnt += sc.collider.cylinders.len();
                rail_cnt += sc.collider.rail_barriers.len();
                station_cnt += sc.collider.oriented_boxes.len();
            }
        }
        assert!(cyl_cnt > 20, "expected tree/landmark/prop cylinder colliders in 3x3 city patch, got {cyl_cnt}");
        assert!(rail_cnt > 5, "expected railway track barrier colliders in 3x3 city patch, got {rail_cnt}");
        assert!(station_cnt >= 3, "expected train station oriented-box colliders in 3x3 city patch, got {station_cnt}");
    }
}
