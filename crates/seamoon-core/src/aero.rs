//! Realistic 6-DOF Fixed-Wing Aerodynamic Flight Physics for Seamoon Cruise Mode.
//!
//! Computes real physical aerodynamic forces & rotational dynamics in body frame:
//! - Barometric air density `rho(h) = 1.225 * exp(-h / 8500 m)` (plus smooth high-altitude RCS continuity)
//! - Angle of attack (`alpha`) & sideslip (`beta`) from 3D velocity vector vs aircraft attitude
//! - Wing Lift `L = 0.5 * rho * v^2 * S * C_L(alpha)` with realistic stall drop & nose-down stall recovery
//! - Parasitic + Induced Drag `D = 0.5 * rho * v^2 * S * (C_D0 + C_L^2 / (pi * e * AR))`
//! - Vertical-tail weathercock sideslip stability (`Y`) & aerodynamic angular damping
//! - Smooth jet thrust + afterburner (`Shift`) & true radial planetary gravity (`9.80665 m/s^2` Earth / `1.62 m/s^2` Moon)
//! - Natural coordinated banking (`A` banks left wing down -> left turn!) & 1st/3rd-person chase camera!

use crate::math::{DQuat, DVec3};
use crate::moon::{moon_height, R_MOON};
use crate::road_net::SurfaceHit;
use crate::terrain::{terrain_height, R_EARTH};

#[derive(Clone, Copy, Debug)]
pub struct AeroInput {
    /// `-1..+1`: pitch elevator (`W` = pitch down / dive or stick forward, `S` = pull up / climb)
    pub pitch: f64,
    /// `-1..+1`: aileron roll (`A < 0` = bank LEFT, `D > 0` = bank RIGHT!)
    pub roll: f64,
    /// `-1..+1`: rudder yaw (`Z` / `X`)
    pub yaw: f64,
    /// `-1..+1`: throttle adjustment (`E` increase, `Q` decrease)
    pub throttle_delta: f64,
    /// `Shift`: jet afterburner boost
    pub afterburner: bool,
    /// Mouse free-look / control deltas (radians)
    pub look_dx: f64,
    pub look_dy: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct AeroAircraftState {
    /// Physical center-of-mass absolute world position (Earth center = 0,0,0).
    pub pos_abs: DVec3,
    /// 3D world velocity vector (m/s).
    pub vel: DVec3,
    /// Aircraft body orientation quaternion (`+X = right wing`, `+Y = canopy up`, `-Z = nose forward`).
    pub quat: DQuat,
    /// Body-frame angular velocities `(pitch_rate, yaw_rate, roll_rate)` in rad/s.
    pub omega_pitch: f64,
    pub omega_yaw: f64,
    pub omega_roll: f64,

    // Powerplant & aerodynamic telemetry
    pub throttle: f64,      // 0.08..1.0
    pub afterburner: bool,
    pub airspeed_mps: f64,
    pub vertical_speed_mps: f64,
    pub aoa_deg: f64,       // Angle of attack (degrees)
    pub sideslip_deg: f64,  // Sideslip angle (degrees)
    pub bank_deg: f64,      // Bank angle (+ = right wing down, - = left wing down)
    pub pitch_deg: f64,     // Nose pitch above horizon (degrees)
    pub g_load: f64,        // Normal load factor (1.0 G in level flight)
    pub is_stalling: bool,
    /// Height of the wheels over the ground (m).
    pub above: f64,
    pub on_ground: bool,    // True while rolling on road/runway/terrain before liftoff!

    // Smooth 3rd-person chase camera state
    chase_fwd: DVec3,
    chase_up: DVec3,
    pub cam_orbit_yaw: f64,
    pub cam_orbit_pitch: f64,
}

impl Default for AeroAircraftState {
    fn default() -> Self {
        Self {
            pos_abs: DVec3::ZERO,
            vel: DVec3::ZERO,
            quat: DQuat::IDENTITY,
            omega_pitch: 0.0,
            omega_yaw: 0.0,
            omega_roll: 0.0,
            throttle: 0.62,
            afterburner: false,
            airspeed_mps: 95.0,
            vertical_speed_mps: 0.0,
            aoa_deg: 2.0,
            sideslip_deg: 0.0,
            bank_deg: 0.0,
            pitch_deg: 0.0,
            g_load: 1.0,
            is_stalling: false,
            above: 1.0e3,
            on_ground: false,
            chase_fwd: DVec3::new(0.0, 0.0, -1.0),
            chase_up: DVec3::Y,
            cam_orbit_yaw: 0.0,
            cam_orbit_pitch: 0.0,
        }
    }
}

impl AeroAircraftState {
    // Sleek twin-jet sport cruiser aerodynamic constants
    const MASS_KG: f64 = 4_200.0;
    const WING_AREA_M2: f64 = 24.0;
    const ASPECT_RATIO: f64 = 7.2;
    const OSWALD_E: f64 = 0.82;
    const CL_0: f64 = 0.24;
    const CL_ALPHA: f64 = 4.6; // /rad
    const CD_0: f64 = 0.022;
    const MAX_DRY_THRUST_N: f64 = 38_000.0;
    const AFTERBURNER_THRUST_N: f64 = 78_000.0;

    #[inline]
    pub fn body_right(&self) -> DVec3 {
        self.quat.rotate_vec(DVec3::X)
    }

    #[inline]
    pub fn body_up(&self) -> DVec3 {
        self.quat.rotate_vec(DVec3::Y)
    }

    #[inline]
    pub fn body_fwd(&self) -> DVec3 {
        self.quat.rotate_vec(DVec3::new(0.0, 0.0, -1.0))
    }

    /// Initialize aircraft in trimmed level cruise at `pos_abs` heading along `fwd_hint`.
    pub fn reset_at(&mut self, pos_abs: DVec3, fwd_hint: DVec3, on_moon: bool, moon_center: DVec3) {
        let body_center = if on_moon { moon_center } else { DVec3::ZERO };
        let planet_r = if on_moon { R_MOON } else { R_EARTH };
        let up = pos_abs.sub(body_center).normalize();
        let gh = if on_moon {
            moon_height(up.x, up.y, up.z, 0.0)
        } else {
            terrain_height(up.x, up.y, up.z, 5.45).max(0.0)
        };
        let cur_alt = pos_abs.sub(body_center).len() - planet_r;
        let safe_alt = cur_alt.max(gh + 45.0);
        self.pos_abs = body_center.add(up.scale(planet_r + safe_alt));

        let mut fwd = fwd_hint.sub(up.scale(fwd_hint.dot(up)));
        if fwd.len_sq() < 1e-6 {
            fwd = DVec3::Y.cross(up);
        }
        fwd = fwd.normalize();
        let right = fwd.cross(up).normalize();
        let true_up = right.cross(fwd).normalize();
        self.quat = DQuat::from_basis(right, true_up, fwd.neg());

        // Start cleanly in trimmed level cruise (`105 m/s ≈ 378 km/h`)
        self.airspeed_mps = 105.0;
        self.vel = fwd.scale(self.airspeed_mps);
        self.throttle = 0.58;
        self.afterburner = false;
        self.omega_pitch = 0.0;
        self.omega_yaw = 0.0;
        self.omega_roll = 0.0;
        self.aoa_deg = 1.8;
        self.sideslip_deg = 0.0;
        self.bank_deg = 0.0;
        self.pitch_deg = 0.0;
        self.g_load = 1.0;
        self.is_stalling = false;
        self.on_ground = false;
        self.chase_fwd = fwd;
        self.chase_up = true_up;
        self.cam_orbit_yaw = 0.0;
        self.cam_orbit_pitch = 0.0;
    }

    /// Transform seamlessly from Buggy (or moving state) into Aircraft preserving EXACT 3D position & velocity!
    /// Never teleports upward or snaps speed; supports realistic ground-roll acceleration & runway liftoff!
    #[allow(clippy::too_many_arguments)]
    pub fn enter_from_inertia<F>(
        &mut self,
        pos_abs: DVec3,
        vel: DVec3,
        fwd_hint: DVec3,
        up_hint: DVec3,
        init_throttle: f64,
        afterburner: bool,
        on_moon: bool,
        moon_center: DVec3,
        surface_fn: &F,
    ) where
        F: Fn(DVec3, f64) -> SurfaceHit,
    {
        let body_center = if on_moon { moon_center } else { DVec3::ZERO };
        let planet_r = if on_moon { R_MOON } else { R_EARTH };
        let rel = pos_abs.sub(body_center);
        let up_p = rel.normalize();
        let cur_alt = rel.len() - planet_r;
        let hit = surface_fn(pos_abs, cur_alt);
        let min_alt = hit.height_m + 1.15;
        let clamped_alt = cur_alt.max(min_alt);
        self.above = clamped_alt - min_alt;
        self.pos_abs = body_center.add(up_p.scale(planet_r + clamped_alt));

        // Build clean orthonormal aircraft attitude aligned with previous chassis heading & up
        let mut fwd = fwd_hint;
        if fwd.len_sq() < 1e-6 {
            fwd = vel.sub(up_p.scale(vel.dot(up_p)));
        }
        if fwd.len_sq() < 1e-6 {
            let ref_a = if up_p.y.abs() < 0.92 { DVec3::Y } else { DVec3::X };
            fwd = ref_a.cross(up_p);
        }
        fwd = fwd.normalize();
        let u_ref = if up_hint.len_sq() > 1e-6 && fwd.cross(up_hint).len_sq() > 1e-4 {
            up_hint.normalize()
        } else {
            up_p
        };
        let right = fwd.cross(u_ref).normalize();
        let true_up = right.cross(fwd).normalize();
        self.quat = DQuat::from_basis(right, true_up, fwd.neg());

        // Preserve EXACT 3D inertial velocity vector (zero artificial speed boost or stop!)
        self.vel = vel;
        self.airspeed_mps = vel.len();
        self.vertical_speed_mps = vel.dot(up_p);
        self.throttle = init_throttle.clamp(0.08, 1.0);
        self.afterburner = afterburner;
        self.omega_pitch = 0.0;
        self.omega_yaw = 0.0;
        self.omega_roll = 0.0;
        self.aoa_deg = 0.0;
        self.sideslip_deg = 0.0;
        self.pitch_deg = fwd.dot(up_p).clamp(-1.0, 1.0).asin().to_degrees();
        self.bank_deg = (-right.dot(up_p)).atan2(true_up.dot(up_p)).to_degrees();
        self.g_load = 1.0;
        self.is_stalling = false;
        self.on_ground = (clamped_alt <= min_alt + 0.45) && (self.vertical_speed_mps <= 1.2);
        self.chase_fwd = fwd;
        self.chase_up = true_up;
        self.cam_orbit_yaw = 0.0;
        self.cam_orbit_pitch = 0.0;
    }

    /// Exponential barometric air density `rho(h)` in kg/m³.
    #[inline]
    pub fn air_density(alt_m: f64, on_moon: bool) -> f64 {
        if on_moon {
            return 0.0;
        }
        1.225 * (-(alt_m.max(0.0)) / 8_500.0).exp()
    }

    /// Evaluate lift coefficient `C_L(alpha)` with realistic stall peak at `~16.5°` and smooth post-stall drop.
    #[inline]
    pub fn cl_curve(alpha_rad: f64) -> (f64, bool) {
        let stall_rad = 16.5f64.to_radians();
        let cl_lin = Self::CL_0 + Self::CL_ALPHA * alpha_rad;
        if alpha_rad.abs() <= stall_rad {
            (cl_lin.clamp(-1.45, 1.65), false)
        } else {
            let excess = (alpha_rad.abs() - stall_rad).min(0.8);
            let sgn = if cl_lin >= 0.0 { 1.0 } else { -1.0 };
            let peak = if sgn > 0.0 { 1.62 } else { -1.35 };
            // Realistic stall drop + deep-stall sinusoid (`sin(2*alpha)`)
            let drop = (1.0 - (excess / 0.35).min(0.58)) * peak + 0.45 * (2.0 * alpha_rad).sin();
            (drop.clamp(-1.35, 1.65), true)
        }
    }

    /// Advance 6-DOF aerodynamic flight physics using default planet terrain surface.
    pub fn step(
        &mut self,
        dt: f64,
        on_moon: bool,
        moon_center: DVec3,
        inp: &AeroInput,
    ) {
        let default_surf = |p: DVec3, _alt: f64| {
            let body_center = if on_moon { moon_center } else { DVec3::ZERO };
            let up = p.sub(body_center).normalize();
            let h = if on_moon {
                moon_height(up.x, up.y, up.z, 0.0)
            } else {
                terrain_height(up.x, up.y, up.z, 5.45).max(0.0)
            };
            SurfaceHit {
                height_m: h,
                is_road: false,
                is_bridge: false,
                ceiling_m: None,
                grip_mu: 0.9,
            }
        };
        self.step_with_surface(dt, on_moon, moon_center, inp, &default_surf);
    }

    /// Advance 6-DOF aerodynamic flight physics (including runway/road ground-roll & natural liftoff!)
    /// using 4× fixed-size substeps for numerical stability.
    pub fn step_with_surface<F>(
        &mut self,
        dt: f64,
        on_moon: bool,
        moon_center: DVec3,
        inp: &AeroInput,
        surface_fn: &F,
    ) where
        F: Fn(DVec3, f64) -> SurfaceHit,
    {
        let body_center = if on_moon { moon_center } else { DVec3::ZERO };
        let planet_r = if on_moon { R_MOON } else { R_EARTH };
        let gravity = if on_moon { 1.62 } else { 9.80665 };

        // Throttle & afterburner controls (`E`/`Q` adjust throttle smoothly; `Shift` engages afterburner!)
        if inp.throttle_delta.abs() > 0.02 {
            self.throttle = (self.throttle + inp.throttle_delta * 0.55 * dt).clamp(0.05, 1.0);
        }
        self.afterburner = inp.afterburner;

        // Control inputs:
        // - Roll (`A` < 0 -> LEFT WING DOWN; `D` > 0 -> RIGHT WING DOWN!)
        // - Pitch (`W` > 0 -> nose down, `S` < 0 -> pull nose up, matching intuitive aircraft stick!)
        // - Mouse drag also smoothly flies or adjusts look
        let roll_cmd = (inp.roll + inp.look_dx * 9.5).clamp(-1.0, 1.0);
        let pitch_cmd = (-inp.pitch - inp.look_dy * 9.5).clamp(-1.0, 1.0);
        let yaw_cmd = (-inp.yaw).clamp(-1.0, 1.0);

        let substeps = 4usize;
        let hdt = dt / (substeps as f64);

        let mut last_g = 1.0;
        let mut last_alpha = 0.0;
        let mut last_beta = 0.0;
        let mut last_stall = false;

        for _ in 0..substeps {
            let up_p = self.pos_abs.sub(body_center).normalize();
            let alt_m = self.pos_abs.sub(body_center).len() - planet_r;
            let rho = Self::air_density(alt_m, on_moon);

            let right = self.body_right();
            let b_up = self.body_up();
            let fwd = self.body_fwd();

            // Express velocity in body coordinates: `vx = fwd`, `vy = right`, `vz = b_up`
            let v_fwd = self.vel.dot(fwd);
            let v_right = self.vel.dot(right);
            let v_up = self.vel.dot(b_up);
            let speed = self.vel.len();
            let q_dyn = 0.5 * rho * speed * speed; // Dynamic pressure (Pa)

            // Angle of Attack `alpha` (positive when airflow comes from below the wing -> nose pitched above velocity!)
            let alpha = if speed > 6.0 {
                (-v_up).atan2(v_fwd.max(2.0)).clamp(-0.78, 0.78)
            } else {
                0.0
            };
            let beta = if speed > 6.0 {
                v_right.atan2(v_fwd.max(2.0)).clamp(-0.65, 0.65)
            } else {
                0.0
            };

            let (cl, stalling) = Self::cl_curve(alpha);
            let induced_cd = (cl * cl) / (std::f64::consts::PI * Self::OSWALD_E * Self::ASPECT_RATIO);
            let stall_cd = if stalling && !self.on_ground {
                0.35 * (alpha.abs() - 0.28).max(0.0)
            } else {
                0.0
            };
            let cd = Self::CD_0 + induced_cd + stall_cd;

            // Aerodynamic force vectors relative to the relative wind (`v_dir`)!
            let (f_lift, f_drag, f_side) = if speed > 4.0 && rho > 1e-4 {
                let v_dir = self.vel.scale(1.0 / speed);
                // Lift acts strictly perpendicular to velocity vector in the wing-symmetry plane!
                let lift_raw = b_up.sub(v_dir.scale(b_up.dot(v_dir)));
                let lift_dir = if lift_raw.len_sq() > 1e-6 { lift_raw.normalize() } else { b_up };
                let lift_n = q_dyn * Self::WING_AREA_M2 * cl;
                let drag_n = q_dyn * Self::WING_AREA_M2 * cd;
                // Weathercock side force from vertical stabilizer restoring sideslip `beta -> 0`
                let side_n = -q_dyn * Self::WING_AREA_M2 * (1.85 * beta);
                (
                    lift_dir.scale(lift_n),
                    v_dir.scale(-drag_n),
                    right.scale(side_n),
                )
            } else {
                (DVec3::ZERO, DVec3::ZERO, DVec3::ZERO)
            };

            // Jet Engine Thrust (scales gently with air density + spaceflight rocket fallback above 25 km!)
            let air_ratio = (rho / 1.225).powf(0.55).max(0.28);
            let base_thrust = if self.afterburner {
                Self::AFTERBURNER_THRUST_N
            } else {
                Self::MAX_DRY_THRUST_N * self.throttle
            };
            let f_thrust = fwd.scale(base_thrust * air_ratio);

            // Radial planetary gravity
            let f_grav = up_p.scale(-Self::MASS_KG * gravity);

            // Ground-roll tire friction & lateral alignment when landing gear is on road/runway!
            let mut f_ground = DVec3::ZERO;
            if self.on_ground {
                let v_horiz = self.vel.sub(up_p.scale(self.vel.dot(up_p)));
                let vh_len = v_horiz.len();
                if vh_len > 0.15 {
                    let c_rr = if self.throttle < 0.12 && inp.throttle_delta < -0.1 {
                        // Wheel brakes when cutting throttle on ground; station decks add magnetic grip
                        if rho < 0.02 { 1.3 } else { 0.42 }
                    } else {
                        0.016 // smooth aircraft tire rolling resistance
                    };
                    f_ground = f_ground.add(v_horiz.scale(-c_rr * Self::MASS_KG * gravity / vh_len));
                }
                // Tire lateral grip aligns horizontal velocity smoothly with fuselage nose during ground turns!
                let h_right = right.sub(up_p.scale(right.dot(up_p)));
                if h_right.len_sq() > 1e-5 {
                    let hr = h_right.normalize();
                    let v_lat_g = self.vel.dot(hr);
                    f_ground = f_ground.add(hr.scale(-v_lat_g * Self::MASS_KG * 3.8));
                }
            }

            // Out of the atmosphere wings are useless: thrusters hold altitude and pull the flight path onto
            // the nose, with the throttle setting speed. Cutting it lets the craft settle onto a deck.
            let space_w = 1.0 - crate::math::smoothstep(0.02, 0.10, rho / 1.225);
            let hover = space_w * crate::math::smoothstep(0.06, 0.16, self.throttle);
            let (f_thrust, f_grav) = if hover > 0.0 {
                let v_t = if self.afterburner { 420.0 } else { 150.0 * self.throttle };
                let rcs = fwd.scale(v_t).sub(self.vel).scale(Self::MASS_KG * 1.3);
                (f_thrust.scale(1.0 - hover).add(rcs.scale(hover)), f_grav.scale(1.0 - hover))
            } else {
                (f_thrust.scale(1.0 - space_w), f_grav)
            };

            let total_f = f_lift.add(f_drag).add(f_side).add(f_thrust).add(f_grav).add(f_ground);
            let accel = total_f.scale(1.0 / Self::MASS_KG);
            self.vel = self.vel.add(accel.scale(hdt));
            self.pos_abs = self.pos_abs.add(self.vel.scale(hdt));

            // Normal G-load factor felt by pilot (`(L + T_up) / mg`, 1.0G while supported by landing gear)
            last_g = if self.on_ground {
                1.0
            } else {
                (f_lift.add(f_side).dot(b_up) / (Self::MASS_KG * 9.80665)).clamp(-4.5, 9.0)
            };
            last_alpha = alpha;
            last_beta = beta;
            last_stall = stalling && !self.on_ground;

            // Control-surface authority scales cleanly with dynamic pressure (with min RCS authority at high alt)
            let q_auth = (q_dyn / 3_800.0).clamp(0.28, 1.35);

            // Rotational Dynamics (airborne 6-DOF vs runway ground-roll takeoff rotation!):
            let cur_bank = right.dot(up_p).atan2(b_up.dot(up_p)); // > 0 when LEFT wing is down!
            let cur_pitch = fwd.dot(up_p).clamp(-1.0, 1.0).asin();

            if self.on_ground {
                // Ground roll: keep wings strictly level, nose-wheel steering with A/D (roll_cmd) & Z/X,
                // and allow smooth takeoff pitch rotation (`0°..+16°`) when pulling back (`S`) at speed!
                let rot_auth = (speed / 26.0).clamp(0.15, 1.0);
                let desired_pitch = if pitch_cmd > 0.05 {
                    (pitch_cmd * 0.28 * rot_auth).clamp(0.0, 0.28) // up to +16 deg rotation!
                } else {
                    0.02 // gentle 1 deg positive runway stance
                };
                let target_p = (desired_pitch - cur_pitch) * 4.5;
                self.omega_pitch += (target_p - self.omega_pitch) * (1.0 - (-hdt * 8.0).exp());

                // Keep wings level on landing gear
                let target_r = -cur_bank * 5.5;
                self.omega_roll += (target_r - self.omega_roll) * (1.0 - (-hdt * 9.0).exp());

                // Nose-wheel steering (`A` < 0 turns LEFT = +yaw around `b_up`, `D` > 0 turns RIGHT = -yaw)
                let steer_rate = (-roll_cmd * 0.72 + yaw_cmd * 0.55) * (speed / 12.0).clamp(0.0, 1.0);
                self.omega_yaw += (steer_rate - self.omega_yaw) * (1.0 - (-hdt * 7.5).exp());
            } else {
                // Full 6-DOF aerodynamic flight!
                let turn_pull = (1.0 / cur_bank.cos().clamp(0.42, 1.0) - 1.0).min(0.65) * 0.24 * q_auth.min(1.0);
                let stall_nose_drop = if stalling { -alpha.signum() * 1.15 } else { 0.0 };
                let target_p = pitch_cmd * 1.35 * q_auth + turn_pull + stall_nose_drop - alpha * 0.42 * q_auth;
                self.omega_pitch += (target_p - self.omega_pitch) * (1.0 - (-hdt * 6.5).exp());

                // Fly-by-wire bank envelope (`±62°`) + dihedral stability
                let target_bank = -roll_cmd * 1.08;
                let bank_err = (target_bank - cur_bank).clamp(-1.2, 1.2);
                let target_r = if roll_cmd.abs() > 0.04 {
                    bank_err * 2.8 * q_auth.min(1.15)
                } else {
                    -cur_bank * 1.15
                };
                self.omega_roll += (target_r - self.omega_roll) * (1.0 - (-hdt * 7.5).exp());

                // Coordinated banked-turn yaw rate `g * tan(bank) / v` + weathercock sideslip damping
                let bank_tan = cur_bank.clamp(-1.12, 1.12).tan();
                let coord_yaw = if speed > 22.0 {
                    (gravity * bank_tan / speed.max(45.0)).clamp(-0.95, 0.95)
                } else {
                    0.0
                };
                let target_y = yaw_cmd * 0.85 * q_auth + coord_yaw - beta * 1.25 * q_auth;
                self.omega_yaw += (target_y - self.omega_yaw) * (1.0 - (-hdt * 5.8).exp());
            }

            // Integrate body orientation quaternion cleanly in body frame!
            let dq_pitch = DQuat::from_axis_angle(right, self.omega_pitch * hdt);
            let dq_yaw = DQuat::from_axis_angle(b_up, self.omega_yaw * hdt);
            let dq_roll = DQuat::from_axis_angle(fwd.neg(), self.omega_roll * hdt);
            self.quat = dq_yaw.mul(dq_pitch).mul(dq_roll).mul(self.quat).normalize();

            // Landing-Gear Terrain / Road / Viaduct Contact (preserves EXACT inertial speed; zero teleport!)
            let new_rel = self.pos_abs.sub(body_center);
            let new_up = new_rel.normalize();
            let new_alt = new_rel.len() - planet_r;
            let hit = surface_fn(self.pos_abs, new_alt);
            let min_r = planet_r + hit.height_m + 1.15;
            let cur_r = new_rel.len();
            let vn = self.vel.dot(new_up);

            if cur_r <= min_r + 0.08 && vn <= 0.45 {
                self.on_ground = true;
                if cur_r < min_r {
                    self.pos_abs = body_center.add(new_up.scale(min_r));
                }
                if vn < 0.0 {
                    // Absorb vertical touchdown cleanly without altering horizontal inertial speed!
                    self.vel = self.vel.sub(new_up.scale(vn));
                }
            } else if cur_r > min_r + 0.35 || vn > 0.65 {
                self.on_ground = false;
            }
        }

        // Update telemetry
        let up_p = self.pos_abs.sub(body_center).normalize();
        let fwd = self.body_fwd();
        let right = self.body_right();
        let b_up = self.body_up();
        self.airspeed_mps = self.vel.len();
        self.vertical_speed_mps = self.vel.dot(up_p);
        self.aoa_deg = last_alpha.to_degrees();
        self.sideslip_deg = last_beta.to_degrees();
        self.pitch_deg = fwd.dot(up_p).clamp(-1.0, 1.0).asin().to_degrees();
        self.bank_deg = (-right.dot(up_p)).atan2(b_up.dot(up_p)).to_degrees();
        self.g_load = last_g;
        self.is_stalling = last_stall;

        // Smooth exponential spring-follow vectors for cinematic 3rd-person chase camera!
        let chase_k = 1.0 - (-dt * 5.8).exp();
        let up_k = 1.0 - (-dt * 3.8).exp();
        self.chase_fwd = self.chase_fwd.scale(1.0 - chase_k).add(fwd.scale(chase_k)).normalize();
        // Blend between aircraft's banked up & planet up so the player feels the bank while horizon stays readable!
        let target_cup = b_up.scale(0.55).add(up_p.scale(0.45)).normalize();
        self.chase_up = self.chase_up.scale(1.0 - up_k).add(target_cup.scale(up_k)).normalize();
    }

    /// Compute camera `(cam_abs, cam_quat)` in either **Third-Person Chase View** or **First-Person Cockpit View**!
    pub fn camera_transform(&self, third_person: bool, on_moon: bool, moon_center: DVec3) -> (DVec3, DQuat) {
        if !third_person {
            // Cockpit view slightly ahead of canopy
            let cam_p = self.pos_abs.add(self.body_up().scale(1.25)).add(self.body_fwd().scale(1.4));
            return (cam_p, self.quat);
        }
        let body_center = if on_moon { moon_center } else { DVec3::ZERO };
        let planet_r = if on_moon { R_MOON } else { R_EARTH };
        let up_p = self.pos_abs.sub(body_center).normalize();

        let trail_dist = if self.afterburner { 21.0 } else { 18.0 };
        let lift_h = 4.8;
        let mut cam_p = self
            .pos_abs
            .sub(self.chase_fwd.scale(trail_dist))
            .add(self.chase_up.scale(lift_h));

        // Keep 3rd-person camera safely above terrain/ocean!
        let c_up = cam_p.sub(body_center).normalize();
        let c_gh = if on_moon {
            moon_height(c_up.x, c_up.y, c_up.z, 0.0)
        } else {
            terrain_height(c_up.x, c_up.y, c_up.z, 5.45).max(0.0)
        };
        let min_r = planet_r + c_gh + 2.5;
        if cam_p.sub(body_center).len() < min_r {
            cam_p = body_center.add(c_up.scale(min_r));
        }

        let target = self.pos_abs.add(self.body_fwd().scale(14.0)).add(up_p.scale(1.2));
        let look_fwd = target.sub(cam_p).normalize();
        let look_right = look_fwd.cross(self.chase_up).normalize();
        let look_up = look_right.cross(look_fwd).normalize();
        let q = DQuat::from_basis(look_right, look_up, look_fwd.neg());
        (cam_p, q)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_aero_cruise_sustains_level_flight_and_banks_left_on_left_input() {
        let mut ac = AeroAircraftState::default();
        let spawn = DVec3::new(0.0, R_EARTH + 800.0, 0.0);
        ac.reset_at(spawn, DVec3::X, false, DVec3::ZERO);

        // 1. Trimmed level flight for 3 seconds: lift should sustain altitude (no free-fall crash!)
        let neutral = AeroInput {
            pitch: 0.0,
            roll: 0.0,
            yaw: 0.0,
            throttle_delta: 0.0,
            afterburner: false,
            look_dx: 0.0,
            look_dy: 0.0,
        };
        let alt0 = ac.pos_abs.len() - R_EARTH;
        for _ in 0..180 {
            ac.step(1.0 / 60.0, false, DVec3::ZERO, &neutral);
        }
        let alt1 = ac.pos_abs.len() - R_EARTH;
        assert!(
            (alt1 - alt0).abs() < 80.0 && ac.airspeed_mps > 70.0,
            "expected sustained aerodynamic flight: alt0={alt0:.1}, alt1={alt1:.1}, v={:.1}",
            ac.airspeed_mps
        );

        // 2. Pressing LEFT (`roll = -1.0`) MUST bank left wing down (`bank_deg < -10°`) and curve LEFT!
        let left_turn = AeroInput {
            roll: -1.0,
            ..neutral
        };
        let fwd_before = ac.body_fwd();
        let right_before = ac.body_right();
        for _ in 0..90 {
            ac.step(1.0 / 60.0, false, DVec3::ZERO, &left_turn);
        }
        assert!(
            ac.bank_deg < -10.0,
            "expected left input to bank left wing down (< -10 deg), got {:.1}",
            ac.bank_deg
        );
        let fwd_after = ac.body_fwd();
        assert!(
            fwd_after.dot(right_before) < -0.05,
            "expected left bank to turn left (dot right < 0), got {:.3} (fwd_before={:?})",
            fwd_after.dot(right_before),
            fwd_before
        );
    }

    #[test]
    fn test_buggy_to_aero_transform_preserves_inertia_and_takes_off() {
        let flat_road = |_p: DVec3, _alt: f64| SurfaceHit {
            height_m: 120.0,
            is_road: true,
            is_bridge: false,
            ceiling_m: None,
            grip_mu: 1.18,
        };
        let mut ac = AeroAircraftState::default();
        let spawn = DVec3::new(0.0, R_EARTH + 120.85, 0.0);
        let init_vel = DVec3::new(28.0, 0.0, 0.0); // 100.8 km/h driving speed!
        ac.enter_from_inertia(spawn, init_vel, DVec3::X, DVec3::Y, 0.85, false, false, DVec3::ZERO, &flat_road);

        // 1. Exact velocity & ground-contact preservation at transform instant (ZERO speed/alt snap!)
        assert!((ac.airspeed_mps - 28.0).abs() < 1e-6, "expected exact 28.0 m/s inertia, got {}", ac.airspeed_mps);
        assert!(ac.on_ground, "expected aircraft to start rolling on ground");

        // 2. Accelerate down road + pull back (`pitch = -0.85`) -> builds speed & lifts off naturally!
        let takeoff = AeroInput {
            pitch: -0.85, // S key = pull nose up!
            roll: 0.0,
            yaw: 0.0,
            throttle_delta: 0.0,
            afterburner: true,
            look_dx: 0.0,
            look_dy: 0.0,
        };
        for _ in 0..240 {
            ac.step_with_surface(1.0 / 60.0, false, DVec3::ZERO, &takeoff, &flat_road);
        }
        let alt = ac.pos_abs.len() - R_EARTH;
        assert!(
            !ac.on_ground && alt > 135.0 && ac.airspeed_mps > 50.0,
            "expected natural runway liftoff: on_ground={}, alt={:.1}, v={:.1}",
            ac.on_ground, alt, ac.airspeed_mps
        );
    }
}
