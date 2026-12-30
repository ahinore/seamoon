//! Real-scale Earth–Moon Camera, Floating Origin, Free Flight, Cruise Mode,
//! Ground Buggy / Lunar Rover, and Seamless 5-Stage Earth ⇄ Moon Automated Voyage.

use crate::aero::{AeroAircraftState, AeroInput};
use crate::boids::BirdFlockSim;
use crate::math::{DQuat, DVec3};
use crate::moon::{moon_height, R_MOON};
use crate::moon_orbit::moon_position;
use crate::road_net::SurfaceHit;
use crate::hop::{Goal, Hop, Start, LOCAL_HOUR_M};
use crate::structures::{all_structures, Form, StructureWorld};
use crate::terrain::{terrain_height, R_EARTH};
use crate::vehicle::{VehicleInput, VehicleState};
use crate::waves::Sea;
use crate::cabin::{Carrier, Ride, BUGGY_EYE};
use crate::craft::{Boarding, Craft, Ease, Parked};
use crate::hull::HullState;
use crate::walker::{WalkInput, WalkerState};
use std::rc::Rc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlightMode {
    Free = 0,
    Cruise = 1,
    Buggy = 2,
    Voyage = 3,
    Walk = 4,
    /// On the way to a town.
    Hop = 5,
    Ship = 6,
    Sub = 7,
    Space = 8,
}

impl FlightMode {
    /// Somebody or something is there for the camera to follow.
    pub fn followed(self) -> bool {
        !matches!(self, FlightMode::Free | FlightMode::Voyage | FlightMode::Hop)
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct InputState {
    pub forward: f64,   // -1..+1 (W/S or left stick Y)
    pub strafe: f64,    // -1..+1 (D/A or left stick X)
    pub vertical: f64,  // -1..+1 (E/Q or touch up/down)
    pub boost: bool,
    pub handbrake: bool,
    pub look_dx: f64,   // accumulated mouse/touch yaw delta (radians)
    pub look_dy: f64,   // accumulated mouse/touch pitch delta (radians)
    pub roll_in: f64,   // -1..+1 optional manual roll
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct VoyageState {
    to_moon: bool,
    stage: u8,          // 0=level climb, 1=planet showcase, 2=transfer, 3=descent, 4=settled
    stage_t: f64,
    start_pos: DVec3,
    target_pos: DVec3,
    target_dir: DVec3,
    coast_dir: DVec3,
}

/// 2nd-Order Spring-Damper 3rd-Person Chase Camera shared seamlessly across Buggy, Airplane,
/// and mid-motion Buggy ⇄ Airplane transformations!
///
/// Uses co-moving relative velocity damping (`a = k*(anchor - pos) - c*(vel - craft_vel_ema)`) so:
/// - Steady-state flight at any speed (`10..300 m/s`) tracks smoothly without runaway drift;
/// - Hard acceleration, turbo/afterburner, braking, drifting, and banking produce organic elastic lag!
#[derive(Clone, Copy, Debug)]
pub struct ChaseCameraSpring {
    pub pos: DVec3,
    pub vel: DVec3,
    pub look: DVec3,
    pub look_vel: DVec3,
    pub up: DVec3,
    pub craft_vel_ema: DVec3,
    pub initialized: bool,
    /// How much higher than usual, to see the craft over the ground in between.
    lift: f64,
}

impl Default for ChaseCameraSpring {
    fn default() -> Self {
        Self {
            pos: DVec3::ZERO,
            vel: DVec3::ZERO,
            look: DVec3::ZERO,
            look_vel: DVec3::ZERO,
            up: DVec3::Y,
            craft_vel_ema: DVec3::ZERO,
            initialized: false,
            lift: 0.0,
        }
    }
}

impl ChaseCameraSpring {
    pub fn reset(&mut self, cam_pos: DVec3, look_pos: DVec3, up: DVec3, craft_vel: DVec3) {
        self.pos = cam_pos;
        self.vel = craft_vel;
        self.look = look_pos;
        self.look_vel = craft_vel;
        self.up = if up.len_sq() > 1e-6 { up.normalize() } else { DVec3::Y };
        self.craft_vel_ema = craft_vel;
        self.initialized = true;
    }

    #[inline]
    pub fn shift_origin(&mut self, delta: DVec3) {
        if self.initialized {
            self.pos = self.pos.add(delta);
            self.look = self.look.add(delta);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step<F>(
        &mut self,
        dt: f64,
        anchor_pos: DVec3,
        target_look: DVec3,
        target_up: DVec3,
        craft_vel: DVec3,
        craft_pos: DVec3,
        on_moon: bool,
        moon_center: DVec3,
        surface_fn: &F,
    ) -> (DVec3, DQuat)
    where
        F: Fn(DVec3, f64) -> SurfaceHit,
    {
        if !self.initialized || self.pos.dist(anchor_pos) > 120.0 {
            self.reset(anchor_pos, target_look, target_up, craft_vel);
        }

        let body_center = if on_moon { moon_center } else { DVec3::ZERO };
        let planet_r = if on_moon { R_MOON } else { R_EARTH };

        // 4 fixed substeps for unconditional spring-damper stability at any frame rate!
        let substeps = 4usize;
        let hdt = dt / (substeps as f64);

        // Position spring: natural freq ~4.69 rad/s, damping ratio zeta ~0.84 (silky elastic lag, zero bounce!)
        const K_POS: f64 = 22.0;
        const C_POS: f64 = 7.88;
        // Look-target spring: slightly stiffer so the craft stays centered while turns feel fluid
        const K_LOOK: f64 = 42.0;
        const C_LOOK: f64 = 11.67;

        for _ in 0..substeps {
            // Lagged craft velocity EMA (`tau = 0.16 s`) creates authentic accel/brake/turn spring stretch!
            let ema_a = 1.0 - (-hdt / 0.16).exp();
            self.craft_vel_ema = self.craft_vel_ema.lerp(craft_vel, ema_a);

            let acc_pos = anchor_pos
                .sub(self.pos)
                .scale(K_POS)
                .sub(self.vel.sub(self.craft_vel_ema).scale(C_POS));
            self.vel = self.vel.add(acc_pos.scale(hdt));
            self.pos = self.pos.add(self.vel.scale(hdt));

            let acc_look = target_look
                .sub(self.look)
                .scale(K_LOOK)
                .sub(self.look_vel.sub(self.craft_vel_ema).scale(C_LOOK));
            self.look_vel = self.look_vel.add(acc_look.scale(hdt));
            self.look = self.look.add(self.look_vel.scale(hdt));
        }

        // Prevent excessive stretch on extreme impulses so the craft never leaves the viewport
        let err = self.pos.sub(anchor_pos);
        let max_stretch = 11.5;
        let err_len = err.len();
        if err_len > max_stretch {
            let dir = err.scale(1.0 / err_len);
            self.pos = anchor_pos.add(dir.scale(max_stretch));
            let v_out = self.vel.sub(craft_vel).dot(dir);
            if v_out > 0.0 {
                self.vel = self.vel.sub(dir.scale(v_out));
            }
        }

        // Keep spring camera strictly above terrain, ocean, roads & viaduct decks!
        let c_rel = self.pos.sub(body_center);
        let c_up = c_rel.normalize();
        let craft_alt = craft_pos.sub(body_center).len() - planet_r;
        let c_hit = surface_fn(self.pos, craft_alt + 2.5);
        let min_r = planet_r + c_hit.height_m + 1.20;
        if c_rel.len() < min_r {
            self.pos = body_center.add(c_up.scale(min_r));
            let vn = self.vel.dot(c_up);
            if vn < 0.0 {
                self.vel = self.vel.sub(c_up.scale(vn));
            }
        }

        // Over the edge of a crater the ground behind the craft would hide it
        if on_moon {
            let target = craft_pos.add(c_up.scale(1.4));
            let need = [0.15, 0.3, 0.45, 0.6, 0.75, 0.88].iter().fold(0.0f64, |m, &t| {
                let p = self.pos.lerp(target, t);
                let over = planet_r + surface_fn(p, craft_alt + 2.5).height_m + 0.8 * (1.0 - t) - p.sub(body_center).len();
                m.max(over / (1.0 - t))
            });
            let need = need.min(26.0);
            self.lift += (need - self.lift) * (1.0 - (-dt * if need > self.lift { 9.0 } else { 2.2 }).exp());
        } else {
            self.lift = 0.0;
        }
        let eye = self.pos.add(c_up.scale(self.lift));

        // Smooth camera roll/up alignment
        let up_k = 1.0 - (-dt * 6.5).exp();
        let tup = if target_up.len_sq() > 1e-6 { target_up.normalize() } else { c_up };
        self.up = self.up.scale(1.0 - up_k).add(tup.scale(up_k)).normalize();

        let mut look_fwd = self.look.sub(eye);
        if look_fwd.len_sq() < 1e-6 {
            look_fwd = craft_pos.sub(eye);
        }
        look_fwd = look_fwd.normalize();
        let mut look_right = look_fwd.cross(self.up);
        if look_right.len_sq() < 1e-6 {
            look_right = look_fwd.cross(c_up);
        }
        look_right = look_right.normalize();
        let look_up = look_right.cross(look_fwd).normalize();
        let q = DQuat::from_basis(look_right, look_up, look_fwd.neg());
        (eye, q)
    }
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
    /// Fixed inertial 3D Sun direction in world space (NEVER flips when crossing Earth/Moon SOI!).
    sun_dir_world: DVec3,
    pub sun_azimuth_deg: f64,
    pub sun_elev_deg: f64,

    pub mode: FlightMode,
    pub auto_level: bool,
    pub speed_mult: f64,
    pub cruise_speed_mps: f64,
    pub cruise_bank_rad: f64,
    pub cruise_yaw_rate: f64,
    pub cruise_pitch_rad: f64,
    pub vehicle: VehicleState,
    pub walker: WalkerState,
    /// Aboard a train, bus or car, while walking.
    pub ride: Option<Ride>,
    pub aero: AeroAircraftState,
    pub third_person: bool,
    /// How far behind the camera follows, as set by the player (1 = the usual distance).
    pub cam_zoom: f64,
    /// Width of the picture over its height; narrow ones need more distance.
    pub aspect: f64,
    /// Smooth Buggy (`0.0`) ⇄ Airplane (`1.0`) 3D mechanical transformation morph factor!
    pub transform_morph: f64,
    pub(crate) transform_target: f64,
    /// Persistent 2nd-order spring-damper 3rd-person chase camera!
    pub chase_spring: ChaseCameraSpring,
    /// Real-time 3D Reynolds Boids migratory bird flocks soaring across Earth's sky!
    pub boids: BirdFlockSim,
    pub cur_speed_mps: f64,
    pub altitude_m: f64,
    pub agl_m: f64,
    /// Distance to the closest thing worth slowing down for: terrain or a station / city.
    pub clearance_m: f64,
    pub structures: Rc<StructureWorld>,
    pub on_moon: bool,
    pub near_plane: f64,
    pub far_plane: f64,

    /// Previous forward direction & EMA angular velocity (rad/s) for `mote`-style 0.25s look-ahead LOD!
    prev_fwd: DVec3,
    turn_axis_vel: DVec3,

    /// Ship, submarine or spaceship, whichever is in use.
    pub hull: HullState,
    /// The waves near the camera, and how bad the weather is there (0..1).
    pub sea: Sea,
    pub gale: f64,
    /// Vehicles left standing, one of each kind at most.
    pub parked: Vec<Parked>,
    pub(crate) boarding: Option<Boarding>,
    /// Seconds since the driver wished to get out.
    pub(crate) stopping: Option<f64>,
    /// The vehicle that is turning into the one in use, and how far that has got, 0..1.
    pub(crate) shift: Option<(Craft, f64)>,
    pub(crate) ease: Option<Ease>,
    pub(crate) notice: Option<(String, f64)>,
    pub(crate) voyage: Option<VoyageState>,
    hop: Option<Hop>,
    /// The last automatic flight reached its end.
    pub arrived: bool,
    /// Berth to get off at, when the flight under way was one with a passenger ship.
    passage: Option<usize>,
}

fn walk_input(inp: &InputState) -> WalkInput {
    WalkInput {
        forward: inp.forward, strafe: inp.strafe, turn: inp.vertical, run: inp.boost, jump: inp.handbrake,
        look_dx: inp.look_dx, look_dy: inp.look_dy,
    }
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
            sun_dir_world: DVec3::new(0.12, 0.34, 0.93).normalize(),
            sun_azimuth_deg: 215.0,
            sun_elev_deg: 26.0,
            mode: FlightMode::Free,
            auto_level: true,
            speed_mult: 1.0,
            cruise_speed_mps: 95.0,
            cruise_bank_rad: 0.0,
            cruise_yaw_rate: 0.0,
            cruise_pitch_rad: -0.04,
            vehicle: VehicleState::default(),
            walker: WalkerState::default(),
            ride: None,
            aero: AeroAircraftState::default(),
            third_person: true,
            cam_zoom: 1.0,
            aspect: 1.6,
            transform_morph: 0.0,
            transform_target: 0.0,
            chase_spring: ChaseCameraSpring::default(),
            boids: BirdFlockSim::new(),
            cur_speed_mps: 0.0,
            altitude_m: 350.0,
            agl_m: 300.0,
            clearance_m: 300.0,
            structures: Rc::default(),
            on_moon: false,
            near_plane: 1.0,
            far_plane: 6.0e8,
            prev_fwd: DVec3::new(0.0, 0.0, -1.0),
            turn_axis_vel: DVec3::ZERO,
            hull: HullState::default(),
            sea: Sea::new(DVec3::Z),
            gale: 0.0,
            parked: Vec::new(),
            boarding: None,
            stopping: None,
            shift: None,
            ease: None,
            notice: None,
            voyage: None,
            hop: None,
            arrived: false,
            passage: None,
        };
        // Default spawn: Earth forested coastal ridge (lat 61.70, lon 190.65) looking up at the Moon!
        s.spawn_earth_looking_at_moon(61.70, 190.65, 360.0);
        s.prev_fwd = s.cam_fwd();
        s
    }

    /// Predict camera `(right, up, fwd)` ~0.25s ahead along current turning angular velocity (`mote`'s `lookingSoon`).
    pub fn look_soon_basis(&self) -> (DVec3, DVec3, DVec3) {
        let rate = self.turn_axis_vel.len();
        if rate < 0.04 {
            return (self.cam_right(), self.cam_up(), self.cam_fwd());
        }
        let ang = (rate * 0.25).min(0.60); // cap look-ahead at ~34 deg
        let q_ahead = DQuat::from_axis_angle(self.turn_axis_vel.scale(1.0 / rate), ang).mul(self.quat).normalize();
        (
            q_ahead.rotate_vec(DVec3::X),
            q_ahead.rotate_vec(DVec3::Y),
            q_ahead.rotate_vec(DVec3::new(0.0, 0.0, -1.0)),
        )
    }

    #[inline]
    pub fn sun_dir(&self) -> DVec3 {
        self.sun_dir_world
    }

    /// Recompute inertial `sun_dir_world` from `(sun_azimuth_deg, sun_elev_deg)` in the CURRENT local tangent frame.
    fn sync_world_sun_from_local(&mut self) {
        let up = self.local_up();
        let ref_a = if up.y.abs() < 0.96 { DVec3::Y } else { DVec3::X };
        let east = ref_a.cross(up).normalize();
        let north = up.cross(east).normalize();
        let az = self.sun_azimuth_deg.to_radians();
        let el = self.sun_elev_deg.to_radians();
        let ce = el.cos();
        let horiz = north.scale(az.cos()).add(east.scale(az.sin()));
        self.sun_dir_world = horiz.scale(ce).add(up.scale(el.sin())).normalize();
    }

    pub fn set_local_sun_elev(&mut self, deg: f64) {
        self.sun_elev_deg = deg.clamp(-30.0, 85.0);
        self.sync_world_sun_from_local();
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

    /// Canonical fixed inertial Sun direction strictly perpendicular (~90°) to the Earth–Moon axis,
    /// keeping the same side hemisphere as the current Sun so lighting NEVER flips mid-voyage!
    fn canonical_voyage_sun(&self) -> DVec3 {
        let em_axis = self.moon_center.normalize();
        let ref_a = if em_axis.y.abs() < 0.92 { DVec3::Y } else { DVec3::X };
        let side = ref_a.cross(em_axis).normalize();
        // Pick whichever hemisphere is already closer to `sun_dir_world` (never flips!)
        let s_hemi = if side.dot(self.sun_dir_world) >= 0.0 { side } else { side.neg() };
        // Combine with slight +Y tilt while staying strictly orthogonal to `em_axis`
        let raw = s_hemi.scale(0.88).add(DVec3::Y.scale(0.47)).normalize();
        raw.sub(em_axis.scale(raw.dot(em_axis))).normalize()
    }

    /// Compute a bright sunlit landing site normal on the destination globe (`to_moon`) such that:
    /// 1. The landing site is brightly illuminated by `sun_dir` (dot(dir, sun_dir) > 0.85 -> daytime!).
    /// 2. The origin world (`to_orig`) sits ~16° above the local horizon.
    /// 3. Looking toward `to_orig` with camera up = `dir`, the bright sunlit half of `to_orig` is
    ///    strictly on the TOP side ("上側") of the sphere!
    /// For Earth landings (`!to_moon`), searches nearby angles within ±14° to guarantee dry land/coast.
    fn compute_bright_top_landing_dir(&self, to_moon: bool, sun_dir: DVec3) -> DVec3 {
        let to_orig = if to_moon {
            self.moon_center.neg().normalize()
        } else {
            self.moon_center.normalize()
        };
        let mut s_perp = sun_dir.sub(to_orig.scale(sun_dir.dot(to_orig)));
        if s_perp.len_sq() < 1e-6 {
            let ref_a = if to_orig.y.abs() < 0.92 { DVec3::Y } else { DVec3::X };
            s_perp = ref_a.cross(to_orig);
        }
        s_perp = s_perp.normalize();
        let lateral = to_orig.cross(s_perp).normalize();

        // Ideal normal: ~16° elevation of origin world (0.28) + strongly sunlit (+0.96 * s_perp)
        // -> bright sunlit ground + origin world's bright half points STRAIGHT UP!
        let base_dir = to_orig.scale(0.28).add(s_perp.scale(0.96)).normalize();
        if to_moon {
            // Arrive on the rim of a nearby crater city, looking across it towards Earth
            let city = all_structures()
                .iter()
                .filter(|s| s.form == Form::Crater && s.up.dot(base_dir) > 0.97)
                .max_by(|a, b| a.up.dot(base_dir).total_cmp(&b.up.dot(base_dir)));
            if let Some(c) = city {
                let ahead = to_orig.sub(c.up.scale(to_orig.dot(c.up))).normalize();
                return c.up.sub(ahead.scale(1.27 * c.flat / R_MOON)).normalize();
            }
            return base_dir;
        }

        // On Earth, search a compact bright-top patch around `base_dir` to pick scenic dry land/coast!
        let mut best_dir = base_dir;
        let mut best_score = f64::NEG_INFINITY;
        for ei in 0..5 {
            // Origin elevation component in [0.22, 0.36] (~13°..21° above horizon)
            let w_orig = 0.22 + (ei as f64) * 0.035;
            for li in -6..=6 {
                // Small lateral offset keeps sunlit hemisphere cleanly on top (|tilt| <= ~12°)
                let w_lat = (li as f64) * 0.035;
                let w_sun = (1.0 - w_orig * w_orig - w_lat * w_lat).max(0.1).sqrt();
                let cand = to_orig.scale(w_orig).add(s_perp.scale(w_sun)).add(lateral.scale(w_lat)).normalize();
                let h = terrain_height(cand.x, cand.y, cand.z, 0.0);
                // Prefer scenic dry land (15..750 m) as close as possible to dead-center top-lit (w_lat = 0)
                let land_bonus = if h >= 15.0 && h <= 850.0 {
                    200.0 - (h - 140.0).abs() * 0.12
                } else if h > 0.0 {
                    80.0 - (h - 850.0).abs() * 0.03
                } else {
                    -500.0 + h * 0.01
                };
                let score = land_bonus - w_lat.abs() * 60.0 - (w_orig - 0.28).abs() * 80.0;
                if score > best_score {
                    best_score = score;
                    best_dir = cand;
                }
            }
        }
        best_dir
    }

    /// Position camera on the bright sunlit lunar surface looking at half-lit Earth with bright side on TOP!
    pub fn spawn_moon_looking_at_earth(&mut self) {
        self.sun_dir_world = self.canonical_voyage_sun();
        let dir = self.compute_bright_top_landing_dir(true, self.sun_dir_world);
        let mh = moon_height(dir.x, dir.y, dir.z, 0.0);
        self.cam_abs = self.moon_center.add(dir.scale(R_MOON + mh + 65.0));
        self.origin = self.cam_abs;
        self.mode = FlightMode::Free;
        self.voyage = None;
        let to_earth = self.cam_abs.neg().normalize();
        // Aim ~9° above horizon toward Earth so BOTH bright lunar craters AND top-lit Earth fill the frame!
        let horiz = to_earth.sub(dir.scale(to_earth.dot(dir))).normalize();
        let look = horiz.scale(0.985).add(dir.scale(0.16)).normalize();
        self.look_along(look, dir);
        self.refresh_altitude();
    }

    /// Set fixed inertial `sun_dir_world` ~90° perpendicular to `target_dir` at `elev_deg` above local horizon
    /// -> renders BOTH the target world AND departure world cleanly HALF-LIT with ZERO mid-flight flipping!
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
        self.sync_world_sun_from_local();
    }

    /// Position camera at explicit Earth `(lat_deg, lon_deg, alt_m)` with `(hdg_deg, pitch_deg)`.
    pub fn teleport_earth(&mut self, lat_deg: f64, lon_deg: f64, alt_m: f64, hdg_deg: f64, pitch_deg: f64) {
        let lat = lat_deg.to_radians();
        let lon = lon_deg.to_radians();
        let up = DVec3::new(lat.cos() * lon.cos(), lat.sin(), lat.cos() * lon.sin()).normalize();
        // A height below zero is a dive
        let ground_h = terrain_height(up.x, up.y, up.z, 0.0).max(if alt_m < 0.0 { -12_000.0 } else { 0.0 });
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
        self.sync_world_sun_from_local();
    }

    /// The same on the Moon, `agl_m` above its ground.
    pub fn teleport_moon(&mut self, lat_deg: f64, lon_deg: f64, agl_m: f64, hdg_deg: f64, pitch_deg: f64) {
        let ((sa, ca), (so, co)) = (lat_deg.to_radians().sin_cos(), lon_deg.to_radians().sin_cos());
        let up = DVec3::new(ca * co, sa, ca * so);
        self.cam_abs = self.moon_center.add(up.scale(R_MOON + moon_height(up.x, up.y, up.z, 0.0) + agl_m.max(1.0)));
        self.origin = self.cam_abs;
        self.mode = FlightMode::Free;
        self.voyage = None;
        let (east, north) = crate::settlement::hub_frame(up);
        let ((sh, ch), (sp, cp)) = (hdg_deg.to_radians().sin_cos(), pitch_deg.to_radians().sin_cos());
        self.look_along(north.scale(ch * cp).add(east.scale(sh * cp)).add(up.scale(sp)), up);
        self.refresh_altitude();
        self.sync_world_sun_from_local();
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
                self.enter_cruise();
            }
            FlightMode::Buggy => {
                let on_moon = self.on_moon;
                let mc = self.moon_center;
                let default_surf = |p: DVec3, _alt: f64| Self::default_surface_hit(p, on_moon, mc);
                self.enter_buggy_with_surface(&default_surf);
            }
            FlightMode::Voyage => {
                self.start_voyage();
            }
            FlightMode::Walk => {
                let (on_moon, mc) = (self.on_moon, self.moon_center);
                self.enter_walk_with_surface(&|p: DVec3, _alt: f64| Self::default_surface_hit(p, on_moon, mc));
            }
            _ => {}
        }
    }

    /// Rise and fly over to a town, a city on the Moon or a station, wherever that is.
    pub fn travel(&mut self, goal: Goal) {
        // The hour of the day comes along
        if !self.on_moon && self.altitude_m < LOCAL_HOUR_M {
            let up = self.local_up();
            let east = if up.y.abs() < 0.96 { DVec3::Y } else { DVec3::X }.cross(up).normalize();
            let sun = self.sun_dir_world;
            self.sun_elev_deg = sun.dot(up).clamp(-1.0, 1.0).asin().to_degrees();
            self.sun_azimuth_deg = sun.dot(east).atan2(sun.dot(up.cross(east))).to_degrees().rem_euclid(360.0);
        }
        self.voyage = None;
        self.ride = None;
        self.passage = None;
        self.mode = FlightMode::Hop;
        self.arrived = false;
        if let Goal::Site(i) = goal {
            // Better now than in the middle of the approach
            self.structures.expect(i);
        }
        let start = Start {
            cam: self.cam_abs, quat: self.quat, moon: self.moon_center, sun: self.sun_dir_world,
            sun_elev: self.sun_elev_deg, sun_bearing: self.sun_azimuth_deg,
        };
        self.hop = Some(Hop::new(&start, goal));
    }

    /// With a passenger ship to another structure, there to walk down the ramp of one of its berths.
    pub fn board_liner(&mut self, site: usize, berth: usize) {
        self.travel(Goal::Site(site));
        self.passage = Some(berth);
    }

    pub fn is_passenger(&self) -> bool {
        self.passage.is_some() && self.mode == FlightMode::Hop
    }

    pub fn structure_world(&self) -> &StructureWorld {
        &self.structures
    }

    /// Off the ship at the end of the flight.
    pub(crate) fn disembark(&mut self, site: usize, berth: usize) {
        let s = &all_structures()[site];
        self.structures.expect(site);
        let Some(g) = self.structures.geo(site) else { return };
        let Some((p, look)) = crate::space_life::arrival(s, &g, berth, self.sim_time) else { return };
        let (cam, quat) = (self.cam_abs, self.quat);
        let up = s.axes().1;
        self.cam_abs = s.center_abs(self.moon_center).add(s.to_world(DVec3::new(p[0], p[1] + 1.8, p[2])));
        self.look_along(s.to_world(look), up);
        self.refresh_altitude();
        let (on_moon, mc) = (self.on_moon, self.moon_center);
        self.enter_walk_with_surface(&|p: DVec3, _: f64| Self::default_surface_hit(p, on_moon, mc));
        (self.cam_abs, self.quat) = (cam, quat);
        self.ease_camera(3.0);
    }

    /// Structure that an automatic flight is heading for.
    pub fn expected_structure(&self) -> Option<usize> {
        match self.hop.as_ref().filter(|_| self.mode == FlightMode::Hop)?.goal {
            Goal::Site(i) => Some(i),
            Goal::Town(_) | Goal::Sight(_) | Goal::Body(_) | Goal::Ruin(_) => None,
        }
    }

    /// The same for a ruin.
    pub fn expected_ruin(&self) -> Option<crate::ruins::RuinId> {
        match self.hop.as_ref().filter(|_| self.mode == FlightMode::Hop)?.goal {
            Goal::Ruin(id) => Some(id),
            _ => None,
        }
    }

    /// Camera from the centre of the Earth or the Moon, whichever it is at.
    pub fn cam_over(&self) -> DVec3 {
        self.cam_abs.sub(if self.on_moon { self.moon_center } else { DVec3::ZERO })
    }

    fn step_hop(&mut self, dt: f64) {
        let Some(hop) = &mut self.hop else {
            self.mode = FlightMode::Free;
            return;
        };
        let (pos, q, done) = hop.step(dt, self.quat, self.moon_center);
        let sun = hop.sun();
        self.cam_abs = pos;
        self.quat = q;
        match sun {
            Some(s) => self.sun_dir_world = s,
            None => self.sync_world_sun_from_local(),
        }
        self.arrived = done;
        if done {
            let goal = self.hop.take().map(|h| h.goal);
            self.mode = FlightMode::Free;
            if let (Some(Goal::Site(i)), Some(b)) = (goal, self.passage.take()) {
                self.refresh_altitude();
                self.disembark(i, b);
            }
        }
    }

    /// The renderer says whether the goal of the flight is built.
    pub fn set_hop_ready(&mut self, ready: bool) {
        if let Some(h) = &mut self.hop {
            h.ready = ready;
        }
    }

    /// What there will be to see at the end of the flight under way.
    pub fn outlook(&self) -> Option<crate::hop::Outlook> {
        self.hop.as_ref().filter(|_| self.mode == FlightMode::Hop)?.outlook()
    }

    pub fn hop_label(&self) -> Option<String> {
        self.hop.as_ref().filter(|_| self.mode == FlightMode::Hop).map(|h| h.label())
    }

    /// Where the player is: the vehicle, the walker or the camera itself.
    pub fn player_pos(&self) -> DVec3 {
        match self.mode {
            FlightMode::Buggy if self.vehicle.pos_abs.len_sq() > 1.0 => self.vehicle.pos_abs,
            FlightMode::Cruise if self.aero.pos_abs.len_sq() > 1.0 => self.aero.pos_abs,
            FlightMode::Walk => self.walker.pos_abs,
            FlightMode::Ship | FlightMode::Sub | FlightMode::Space => self.hull.pos_abs,
            _ => self.cam_abs,
        }
    }

    /// Go on foot from here; out of the buggy by the door on the right.
    pub fn enter_walk_with_surface<F>(&mut self, surface_fn: &F)
    where
        F: Fn(DVec3, f64) -> SurfaceHit,
    {
        let (world, on_moon, mc) = (self.load_structures(), self.on_moon, self.moon_center);
        let surface_fn = &|p: DVec3, alt: f64| world.surface(p, alt, on_moon, mc).unwrap_or_else(|| surface_fn(p, alt));
        let up = self.local_up();
        let mut from = self.player_pos();
        let mut fwd = self.cam_fwd();
        if !matches!(self.mode, FlightMode::Buggy | FlightMode::Cruise) {
            // The eyes stay where the camera is
            from = from.sub(up.scale(1.6));
        }
        if self.mode == FlightMode::Buggy {
            fwd = self.vehicle.fwd;
            from = from.add(fwd.cross(up).normalize().scale(1.9)).add(up.scale(0.4));
        }
        self.mode = FlightMode::Walk;
        self.ride = None;
        self.voyage = None;
        self.walker.reset_at(from, fwd, on_moon, mc, surface_fn);
        let (pos, view, up) = self.walker.camera(1.0, self.third_person.then(|| self.cam_scale_on_foot()), on_moon, mc, surface_fn, &|_: DVec3, _: f64, _: f64, _: bool| None);
        self.cam_abs = pos;
        self.look_along(view, up);
        self.refresh_altitude();
    }

    fn step_walk<FS, FO, FG, FC>(&mut self, dt: f64, inp: &InputState, surface_fn: &FS, obstacle_fn: &FO, open: (&FG, &FC))
    where
        FG: Fn(DVec3, f64) -> SurfaceHit,
        FC: Fn(DVec3, f64, f64, bool) -> Option<(DVec3, DVec3)>,
        FS: Fn(DVec3, f64) -> SurfaceHit,
        FO: Fn(DVec3, f64, f64, bool) -> Option<(DVec3, DVec3)>,
    {
        if self.ride.is_some() {
            // `ride_along` follows once the vehicle has moved
            return;
        }
        if self.step_boarding(dt, inp, surface_fn, obstacle_fn) {
            if self.mode == FlightMode::Walk {
                // From a little farther off, to see the vehicle as well
                let back = self.third_person.then(|| self.cam_scale_on_foot() * 2.1);
                let (pos, view, up) = self.walker.camera(dt, back, self.on_moon, self.moon_center, open.0, open.1);
                self.cam_abs = pos;
                self.look_along(view, up);
            }
            return;
        }
        let w = walk_input(inp);
        let (third, on_moon, mc) = (self.third_person, self.on_moon, self.moon_center);
        let back = third.then(|| self.cam_scale_on_foot());
        self.walker.step(dt, &w, third, on_moon, mc, surface_fn, obstacle_fn);
        let (pos, view, up) = self.walker.camera(dt, back, on_moon, mc, surface_fn, obstacle_fn);
        self.cam_abs = pos;
        self.look_along(view, up);
    }

    /// Which way somebody on foot wants to go.
    pub fn walk_wish(&self, inp: &InputState) -> DVec3 {
        let h = self.walker.heading;
        h.scale(inp.forward).add(h.cross(self.local_up()).normalize().scale(inp.strafe))
    }

    pub fn get_on(&mut self, ride: Ride, c: &Carrier) {
        self.ride = Some(ride);
        self.ride_along(0.0, &InputState::default(), c);
    }

    /// Put the player where the vehicle has taken them. False once they have stepped off.
    pub fn ride_along(&mut self, dt: f64, inp: &InputState, c: &Carrier) -> bool {
        let Some(mut ride) = self.ride else { return false };
        let dt = dt.clamp(0.0, 0.05);
        let off = ride.step(dt, &walk_input(inp), c.open);
        if dt > 0.0 {
            ride.speed += (c.pos.dist(ride.last) / dt.max(0.0005) - ride.speed) * (dt * 5.0).min(1.0);
        }
        ride.last = c.pos;
        let (r, _, f) = c.axes();
        let way = |a: f64| r.scale(a.sin()).add(f.scale(a.cos()));
        let far = self.cam_scale();
        let floor = crate::cabin::cabin(ride.kind).map_or(0.0, |k| k.floor);
        let w = &mut self.walker;
        w.pos_abs = c.world([ride.at[0], floor + ride.at[1], ride.at[2]]);
        w.alt = w.pos_abs.len() - R_EARTH;
        w.heading = way(ride.yaw);
        w.face = way(ride.face);
        w.pitch = ride.pitch;
        w.vel = DVec3::ZERO;
        w.vel_up = 0.0;
        let v = ride.walking();
        w.stride = (w.stride + v * dt * 3.9).rem_euclid(std::f64::consts::TAU);
        w.swing += ((v / 1.7).min(1.2) * 0.5 - w.swing) * (1.0 - (-10.0 * dt).exp());
        let (pos, view, up, back) = ride.camera(c, self.third_person, far);
        w.cam_dist = back;
        self.cam_abs = pos;
        self.look_along(view, up);
        self.cur_speed_mps = ride.speed;
        self.ride = Some(ride);
        self.refresh_altitude();
        !off
    }

    /// Out of the vehicle, which may be gone already.
    /// Step out somewhere else, as from a lift.
    pub fn appear_at<F: Fn(DVec3, f64) -> SurfaceHit>(&mut self, p: DVec3, look: DVec3, surface_fn: &F) {
        self.walker.reset_at(p, look, self.on_moon, self.moon_center, surface_fn);
        self.walker.cam_dist = 0.6;
    }

    pub fn get_off<F>(&mut self, c: Option<&Carrier>, surface_fn: &F)
    where
        F: Fn(DVec3, f64) -> SurfaceHit,
    {
        let Some(ride) = self.ride.take() else { return };
        let from = c.map_or(self.walker.pos_abs, |c| ride.exit(c));
        let (look, pitch, stride) = (self.walker.heading, self.walker.pitch, self.walker.stride);
        self.walker.reset_at(from.add(from.normalize().scale(0.15)), look, false, self.moon_center, surface_fn);
        self.walker.pitch = pitch;
        self.walker.stride = stride;
        self.walker.cam_dist = 0.6;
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

        let voyage_sun = self.canonical_voyage_sun();
        let target_dir = self.compute_bright_top_landing_dir(to_moon, voyage_sun);

        let target_pos = if to_moon {
            let mh = moon_height(target_dir.x, target_dir.y, target_dir.z, 0.0);
            self.moon_center.add(target_dir.scale(R_MOON + mh + 65.0))
        } else {
            let eh = terrain_height(target_dir.x, target_dir.y, target_dir.z, 0.0).max(0.0);
            target_dir.scale(R_EARTH + eh + 220.0)
        };

        self.mode = FlightMode::Voyage;
        self.arrived = false;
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
        self.sync_world_sun_from_local();
    }

    /// Returns true when horizon auto-leveling is actively engaged (enabled by user AND < 25 km altitude).
    #[inline]
    pub fn is_auto_level_active(&self) -> bool {
        self.auto_level && self.altitude_m < 25_000.0
    }

    /// Smoothly rotate `self.quat` toward `target_q` with a strict angular speed cap (`max_rad_s`),
    /// preventing any abrupt camera whip or sudden visual jump during automated voyages!
    fn rotate_toward_smooth(&mut self, target_q: DQuat, max_rad_s: f64, dt: f64) {
        let dot = (self.quat.x * target_q.x
            + self.quat.y * target_q.y
            + self.quat.z * target_q.z
            + self.quat.w * target_q.w)
            .abs()
            .clamp(0.0, 1.0);
        let ang = 2.0 * dot.acos();
        if ang < 1e-6 {
            return;
        }
        // Gentle exponential ease-in-out bounded strictly by `max_rad_s * dt`
        let exp_step = ang * (1.0 - (-dt * 1.45).exp());
        let step = exp_step.min(max_rad_s * dt);
        let t = (step / ang).clamp(0.0, 1.0);
        self.quat = self.quat.slerp(target_q, t);
    }

    pub fn default_surface_hit(pos_abs: DVec3, on_moon: bool, moon_center: DVec3) -> SurfaceHit {
        if on_moon {
            let dir = pos_abs.sub(moon_center).normalize();
            let h = moon_height(dir.x, dir.y, dir.z, 0.0);
            SurfaceHit {
                height_m: h,
                is_road: false,
                is_bridge: false,
                ceiling_m: None,
                grip_mu: 0.58,
            }
        } else {
            let dir = pos_abs.normalize();
            let h_raw = terrain_height(dir.x, dir.y, dir.z, 5.45);
            SurfaceHit {
                height_m: h_raw.max(0.0),
                is_road: false,
                is_bridge: false,
                ceiling_m: None,
                grip_mu: if h_raw < 14.0 { 0.68 } else { 0.88 },
            }
        }
    }

    /// Enter Buggy mode using an explicit 3D road/viaduct surface sampler (so pressing `B` over a viaduct lands on the deck!).
    pub fn enter_buggy_with_surface<F>(&mut self, surface_fn: &F)
    where
        F: Fn(DVec3, f64) -> SurfaceHit,
    {
        let (world, on_moon, mc) = (self.load_structures(), self.on_moon, self.moon_center);
        let surface_fn = &|p: DVec3, alt: f64| world.surface(p, alt, on_moon, mc).unwrap_or_else(|| surface_fn(p, alt));
        if self.mode == FlightMode::Walk {
            self.cam_abs = self.walker.pos_abs.add(self.local_up().scale(0.5));
            self.look_along(self.walker.heading, self.local_up());
        }
        self.mode = FlightMode::Buggy;
        self.voyage = None;
        self.transform_morph = 0.0;
        self.transform_target = 0.0;
        let fwd = self.cam_fwd();
        let (eye_cam, eye_q) = self.vehicle.reset_at(self.cam_abs, fwd, self.on_moon, self.moon_center, surface_fn);
        let (anchor, look, up, vel) = self.buggy_chase_anchor(0.0);
        self.chase_spring.reset(anchor, look, up, vel);
        if self.third_person {
            let (cp, cq) = self.chase_spring.step(
                0.0001,
                anchor,
                look,
                up,
                vel,
                self.vehicle.pos_abs,
                self.on_moon,
                self.moon_center,
                surface_fn,
            );
            self.cam_abs = cp;
            self.quat = cq;
        } else {
            self.cam_abs = eye_cam;
            self.quat = eye_q;
        }
        self.refresh_altitude();
    }

    /// Enter aerodynamic Cruise flight mode cleanly at current position & heading.
    pub fn enter_cruise(&mut self) {
        let on_moon = self.on_moon;
        let mc = self.moon_center;
        let default_surf = |p: DVec3, _alt: f64| Self::default_surface_hit(p, on_moon, mc);
        self.enter_cruise_with_surface(&default_surf);
    }

    /// Enter aerodynamic Cruise flight mode using an explicit surface sampler for chase-camera floor safety.
    pub fn enter_cruise_with_surface<F>(&mut self, surface_fn: &F)
    where
        F: Fn(DVec3, f64) -> SurfaceHit,
    {
        let (world, on_moon, mc) = (self.load_structures(), self.on_moon, self.moon_center);
        let surface_fn = &|p: DVec3, alt: f64| world.surface(p, alt, on_moon, mc).unwrap_or_else(|| surface_fn(p, alt));
        self.mode = FlightMode::Cruise;
        self.voyage = None;
        self.transform_morph = 1.0;
        self.transform_target = 1.0;
        let fwd = self.cam_fwd();
        self.aero.reset_at(self.cam_abs, fwd, self.on_moon, self.moon_center);
        let (anchor, look, up, vel) = self.aero_chase_anchor(1.0);
        self.chase_spring.reset(anchor, look, up, vel);
        if self.third_person {
            let (cp, cq) = self.chase_spring.step(
                0.0001,
                anchor,
                look,
                up,
                vel,
                self.aero.pos_abs,
                self.on_moon,
                self.moon_center,
                surface_fn,
            );
            self.cam_abs = cp;
            self.quat = cq;
        } else {
            let (cp, cq) = self.aero.camera_transform(false, self.on_moon, self.moon_center);
            self.cam_abs = cp;
            self.quat = cq;
        }
        self.refresh_altitude();
    }

    /// Mutually transform Buggy ⇄ Airplane while preserving EXACT 3D position, inertial velocity,
    /// and continuous spring-damper chase camera motion (zero teleport or camera snap)!
    pub fn transform_craft<F>(&mut self, surface_fn: &F) -> FlightMode
    where
        F: Fn(DVec3, f64) -> SurfaceHit,
    {
        let (world, on_moon, mc) = (self.load_structures(), self.on_moon, self.moon_center);
        let surface_fn = &|p: DVec3, alt: f64| world.surface(p, alt, on_moon, mc).unwrap_or_else(|| surface_fn(p, alt));
        let body_center = if self.on_moon { self.moon_center } else { DVec3::ZERO };
        match self.mode {
            FlightMode::Buggy => {
                // Buggy -> Airplane with EXACT 3D inertial velocity!
                let up = self.vehicle.pos_abs.sub(body_center).normalize();
                let vel_3d = self.vehicle.vel_horiz.add(up.scale(self.vehicle.vel_up));
                let aero_pos = self.vehicle.pos_abs.add(up.scale(0.82));
                let init_throttle = if vel_3d.len() >= 1.5 || self.vehicle.throttle > 0.15 {
                    0.72
                } else {
                    0.45
                };
                self.aero.enter_from_inertia(
                    aero_pos,
                    vel_3d,
                    self.vehicle.body_fwd,
                    self.vehicle.body_up,
                    init_throttle,
                    self.vehicle.turbo,
                    self.on_moon,
                    self.moon_center,
                    surface_fn,
                );
                self.mode = FlightMode::Cruise;
                self.voyage = None;
                self.transform_target = 1.0;
                // Keep `transform_morph` & `chase_spring` continuous so wings unfold & camera springs back smoothly!
                if !self.chase_spring.initialized {
                    let (a, l, u, v) = self.aero_chase_anchor(self.transform_morph_eased());
                    self.chase_spring.reset(a, l, u, v);
                }
            }
            FlightMode::Cruise => {
                // Airplane -> Buggy with EXACT 3D inertial velocity (midair ballistic arc or smooth runway roll)!
                self.vehicle.enter_from_inertia(
                    self.aero.pos_abs,
                    self.aero.vel,
                    self.aero.body_fwd(),
                    self.on_moon,
                    self.moon_center,
                    surface_fn,
                );
                self.mode = FlightMode::Buggy;
                self.voyage = None;
                self.transform_target = 0.0;
                if !self.chase_spring.initialized {
                    let (a, l, u, v) = self.buggy_chase_anchor(self.transform_morph_eased());
                    self.chase_spring.reset(a, l, u, v);
                }
            }
            _ => {
                self.enter_buggy_with_surface(surface_fn);
            }
        }
        self.refresh_altitude();
        self.mode
    }

    #[inline]
    pub fn is_transforming(&self) -> bool {
        (self.transform_morph - self.transform_target).abs() > 0.002
    }

    #[inline]
    pub fn transform_morph_eased(&self) -> f64 {
        let x = self.transform_morph.clamp(0.0, 1.0);
        x * x * (3.0 - 2.0 * x)
    }

    /// Distance of the camera behind a vehicle relative to its usual one: on a tall screen the same craft would
    /// fill the whole width.
    pub fn cam_scale(&self) -> f64 {
        self.cam_zoom * (1.3 / self.aspect.clamp(0.35, 1.3)).powf(0.9)
    }

    /// The same for somebody on foot, who is slim.
    pub fn cam_scale_on_foot(&self) -> f64 {
        self.cam_zoom * (1.3 / self.aspect.clamp(0.35, 1.3)).powf(0.75)
    }

    pub(crate) fn buggy_chase_anchor(&self, morph_eased: f64) -> (DVec3, DVec3, DVec3, DVec3) {
        let body_center = if self.on_moon { self.moon_center } else { DVec3::ZERO };
        let up = self.vehicle.pos_abs.sub(body_center).normalize();
        let yaw_off = self.vehicle.cam_look_yaw + self.vehicle.cam_slip_yaw * 0.75;
        let q_yaw = DQuat::from_axis_angle(up, yaw_off);
        let trail_dir = q_yaw.rotate_vec(self.vehicle.fwd).normalize();
        let pitch_add = (-self.vehicle.cam_look_pitch * 0.65).clamp(-0.22, 0.45);
        // The rover is bigger
        let (far, high) = if self.on_moon { (11.6, 4.3) } else { (9.2, 3.35) };
        let buggy_dist = far + (self.vehicle.speed_mps * 0.055).min(2.8);
        let buggy_lift = high + pitch_add * 4.5;
        let dist = buggy_dist + (18.0 - buggy_dist) * morph_eased;
        let lift = buggy_lift + (4.8 - buggy_lift) * morph_eased;
        let look_ahead = 2.2 + (12.0 - 2.2) * morph_eased;
        let k = self.cam_scale();
        let anchor = self.vehicle.pos_abs.sub(trail_dir.scale(dist * k)).add(up.scale(lift * k));
        let look = self.vehicle.pos_abs.add(up.scale(1.55)).add(self.vehicle.fwd.scale(look_ahead));
        let vel_3d = self.vehicle.vel_horiz.add(up.scale(self.vehicle.vel_up));
        (anchor, look, up, vel_3d)
    }

    pub(crate) fn aero_chase_anchor(&self, morph_eased: f64) -> (DVec3, DVec3, DVec3, DVec3) {
        let body_center = if self.on_moon { self.moon_center } else { DVec3::ZERO };
        let up_p = self.aero.pos_abs.sub(body_center).normalize();
        let fwd = self.aero.body_fwd();
        let b_up = self.aero.body_up();
        let bank_w = 0.55 * morph_eased;
        let target_up = b_up.scale(bank_w).add(up_p.scale(1.0 - bank_w)).normalize();
        let aero_dist = if self.aero.afterburner { 21.0 } else { 18.0 };
        let buggy_dist = 9.2 + (self.aero.airspeed_mps * 0.055).min(2.8);
        let dist = buggy_dist + (aero_dist - buggy_dist) * morph_eased;
        let lift = 3.35 + (4.8 - 3.35) * morph_eased;
        let look_ahead = 2.2 + (14.0 - 2.2) * morph_eased;
        let k = self.cam_scale();
        let anchor = self.aero.pos_abs.sub(fwd.scale(dist * k)).add(target_up.scale(lift * k));
        let look = self.aero.pos_abs.add(fwd.scale(look_ahead)).add(up_p.scale(1.2));
        (anchor, look, target_up, self.aero.vel)
    }

    pub fn toggle_third_person(&mut self) -> bool {
        self.third_person = !self.third_person;
        if self.mode == FlightMode::Cruise {
            if self.third_person {
                let (a, l, u, v) = self.aero_chase_anchor(self.transform_morph_eased());
                self.chase_spring.reset(a, l, u, v);
                self.cam_abs = a;
                self.look_along(l.sub(a), u);
            } else {
                let (cp, cq) = self.aero.camera_transform(false, self.on_moon, self.moon_center);
                self.cam_abs = cp;
                self.quat = cq;
            }
        } else if self.mode == FlightMode::Buggy && self.third_person {
            let (a, l, u, v) = self.buggy_chase_anchor(self.transform_morph_eased());
            self.chase_spring.reset(a, l, u, v);
            self.cam_abs = a;
            self.look_along(l.sub(a), u);
        }
        if self.craft().is_some_and(|k| !matches!(k, Craft::Buggy | Craft::Plane)) {
            let (on_moon, mc) = (self.on_moon, self.moon_center);
            self.follow_hull(0.0, &|p: DVec3, _: f64| Self::default_surface_hit(p, on_moon, mc));
        }
        self.third_person
    }

    pub fn step(&mut self, dt_raw: f64, inp: &InputState) {
        let on_moon = self.on_moon;
        let mc = self.moon_center;
        let default_surf = |p: DVec3, _alt: f64| Self::default_surface_hit(p, on_moon, mc);
        let no_obs = |_p: DVec3, _alt: f64, _r: f64, _br: bool| -> Option<(DVec3, DVec3)> { None };
        self.step_with_surface(dt_raw, inp, &default_surf, &no_obs);
    }

    pub fn step_with_surface<FS, FO>(
        &mut self,
        dt_raw: f64,
        inp: &InputState,
        surface_fn: &FS,
        obstacle_fn: &FO,
    )
    where
        FS: Fn(DVec3, f64) -> SurfaceHit,
        FO: Fn(DVec3, f64, f64, bool) -> Option<(DVec3, DVec3)>,
    {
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
            let shift = moon_delta.scale(capture);
            self.cam_abs = self.cam_abs.add(shift);
            self.origin = self.origin.add(shift);
            self.vehicle.pos_abs = self.vehicle.pos_abs.add(shift);
            self.walker.pos_abs = self.walker.pos_abs.add(shift);
            self.aero.pos_abs = self.aero.pos_abs.add(shift);
            self.hull.pos_abs = self.hull.pos_abs.add(shift);
            self.chase_spring.shift_origin(shift);
        }

        if !self.on_moon {
            self.sea.step(dt, self.cam_abs, self.gale);
        }
        let prev_pos = self.cam_abs;
        let (world, mc) = (self.load_structures(), self.moon_center);
        let on_moon = self.on_moon;
        // What is given from outside still sees the Moon where it was a moment ago, some 17 m away
        let gone = if on_moon { moon_delta } else { DVec3::ZERO };
        let surface_fn = &|p: DVec3, alt: f64| world.surface(p, alt, on_moon, mc).unwrap_or_else(|| surface_fn(p.sub(gone), alt));
        let obstacle_fn = &|p: DVec3, alt: f64, r: f64, br: bool| {
            let up = p.sub(if on_moon { mc } else { DVec3::ZERO }).normalize();
            world.push_out(p.add(up.scale(0.9)), r, false, mc).or_else(|| obstacle_fn(p.sub(gone), alt, r, br))
        };

        // The vehicles standing around are solid, and can be stood on
        let inside = self.boarding.filter(|b| b.inside()).map(|b| b.craft);
        let parked: Vec<Parked> = self.parked.iter().filter(|p| p.on_moon == on_moon && Some(p.craft) != inside).copied().collect();
        let on_foot = self.mode == FlightMode::Walk;
        let open_ground = surface_fn;
        let surface_fn = &|p: DVec3, alt: f64| {
            let mut hit = open_ground(p, alt);
            if on_foot {
                if let Some(d) = parked.iter().filter_map(|k| k.deck(p, mc)).max_by(|a, b| a.total_cmp(b)) {
                    let c = if on_moon { mc } else { DVec3::ZERO };
                    let top = p.dist(c) - if on_moon { R_MOON } else { R_EARTH } + d;
                    if top > hit.height_m {
                        hit = SurfaceHit { height_m: top, is_road: true, is_bridge: false, ceiling_m: hit.ceiling_m, grip_mu: 1.0 };
                    }
                }
            }
            hit
        };
        let open_obstacle = obstacle_fn;
        let obstacle_fn = &|p: DVec3, alt: f64, r: f64, br: bool| parked.iter().find_map(|k| k.push_out(p, r, mc)).or_else(|| obstacle_fn(p, alt, r, br));
        let inp = &self.step_stopping(dt, inp);

        match self.mode {
            FlightMode::Free => self.step_free(dt, inp),
            FlightMode::Cruise => self.step_cruise(dt, inp, surface_fn),
            FlightMode::Buggy => self.step_buggy(dt, inp, surface_fn, obstacle_fn),
            FlightMode::Voyage => self.step_voyage(dt),
            FlightMode::Hop => self.step_hop(dt),
            FlightMode::Walk => self.step_walk(dt, inp, surface_fn, obstacle_fn, (open_ground, open_obstacle)),
            FlightMode::Ship | FlightMode::Sub | FlightMode::Space => self.step_hull(dt, inp, surface_fn, obstacle_fn),
        }
        self.step_parked(dt, open_ground);
        self.step_ease(dt);

        self.cur_speed_mps = if self.mode == FlightMode::Buggy {
            self.vehicle.speed_mps
        } else if self.mode == FlightMode::Cruise {
            self.aero.airspeed_mps
        } else if self.mode == FlightMode::Walk {
            self.ride.map_or(self.walker.vel.len(), |r| r.speed)
        } else if self.craft().is_some() {
            self.hull.speed_mps.abs()
        } else {
            self.cam_abs.dist(prev_pos) / dt
        };

        // Track smooth angular turn rate for 0.25s look-ahead LOD (`lookingSoon`)
        let cur_fwd = self.cam_fwd();
        let turn_cross = self.prev_fwd.cross(cur_fwd);
        let sin_a = turn_cross.len();
        let inst_vel = if sin_a > 1e-6 && sin_a < 0.7 {
            let ang = sin_a.min(1.0).asin();
            turn_cross.scale(ang / (sin_a * dt))
        } else {
            DVec3::ZERO
        };
        let ema = (dt * 10.0).min(1.0);
        self.turn_axis_vel = self.turn_axis_vel.scale(1.0 - ema).add(inst_vel.scale(ema));
        self.prev_fwd = cur_fwd;

        // Floating-origin rebase (keeps GPU float32 coords within ±5 km -> zero vertex jitter!)
        if self.cam_abs.dist(self.origin) > 5_000.0 {
            self.origin = self.cam_abs;
        }

        self.refresh_altitude();

        // Advance real-time 3D Boids migratory bird flocks in Earth's sky (< 0.04 ms!)
        let craft_pos = self.player_pos();
        self.boids.step(dt, self.cam_abs, self.cam_fwd(), craft_pos, self.on_moon);
    }

    fn step_free(&mut self, dt: f64, inp: &InputState) {
        let up = self.local_up();
        let fwd0 = self.cam_fwd();

        // Smooth altitude ramp (0.0 above 24 km -> 1.0 below 5 km) AND smooth zenith/nadir fade
        // (0.0 when looking steeper than ~62° up/down -> 1.0 near horizon) so approaching Earth or Moon
        // looking straight down NEVER hits a pole singularity or shakes the view!
        let alt_w = 1.0 - crate::math::smoothstep(5_000.0, 24_000.0, self.altitude_m);
        let pitch_w = 1.0 - crate::math::smoothstep(0.62, 0.88, fwd0.dot(up).abs());
        let level_w = if self.auto_level { alt_w * pitch_w } else { 0.0 };

        if level_w > 0.35 {
            // Surface horizon-aligned look (yaw around planet zenith, pitch around camera right)
            if inp.look_dx.abs() > 1e-9 {
                let q_yaw = DQuat::from_axis_angle(up, -inp.look_dx);
                self.quat = q_yaw.mul(self.quat).normalize();
            }
            if inp.look_dy.abs() > 1e-9 {
                let right = self.cam_right();
                let q_pitch = DQuat::from_axis_angle(right, -inp.look_dy);
                let cand = q_pitch.mul(self.quat).normalize();
                let new_fwd = cand.rotate_vec(DVec3::Z.neg());
                // Only prevent crossing exact zenith/nadir while near horizon mode
                if new_fwd.dot(up).abs() < 0.992 || new_fwd.dot(up).abs() < fwd0.dot(up).abs() {
                    self.quat = cand;
                }
            }
        } else {
            // Unrestricted 6-DOF free space camera (automatic above 24 km, when diving steeply, or L OFF!)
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

        // Pure shortest-arc ROLL-ONLY auto-level around `fwd` (NEVER alters pitch/yaw, NEVER shakes near nadir!)
        if level_w > 0.005 {
            let fwd = self.cam_fwd();
            let right_ref = fwd.cross(up);
            if right_ref.len_sq() > 1e-4 {
                let rr = right_ref.normalize();
                let cr = self.cam_right();
                let roll_err = cr.cross(rr).dot(fwd).atan2(cr.dot(rr));
                let step = roll_err * (1.0 - (-dt * 2.8 * level_w).exp());
                let q_roll = DQuat::from_axis_angle(fwd, step);
                self.quat = q_roll.mul(self.quat).normalize();
            }
        }

        // Altitude-adaptive flight speed (gentle 5.5 m/s indoor/walk exploration pace -> 80,000 km/s in space!)
        let room = self.clearance_m.min(self.agl_m.abs());
        let alt_scale = if room < 14.0 {
            let t = (room / 14.0).clamp(0.0, 1.0);
            5.5 + t * t * 12.5
        } else {
            (room.max(25.0) * 0.45).clamp(18.0, 2.8e7)
        };
        let boost_k = if inp.boost { 5.0 } else { 1.0 };
        let speed = alt_scale * self.speed_mult * boost_k;

        let fwd = self.cam_fwd();
        let right = self.cam_right();
        let vert_axis = if level_w > 0.35 { up } else { self.cam_up() };
        let move_vec = fwd.scale(inp.forward)
            .add(right.scale(inp.strafe))
            .add(vert_axis.scale(inp.vertical));
        self.cam_abs = self.cam_abs.add(move_vec.scale(speed * dt));

        if let Some((push, _)) = self.structures.push_out(self.cam_abs, 1.35, true, self.moon_center) {
            self.cam_abs = self.cam_abs.add(push);
        }

        // Gentle terrain floor collision (allow walking indoors at ~1.4m eye level & diving underwater!)
        let min_clear = 1.35;
        if !self.on_moon {
            let dir = self.cam_abs.normalize();
            let gh = terrain_height(dir.x, dir.y, dir.z, 5.45);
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

    fn step_cruise<FS>(&mut self, dt: f64, inp: &InputState, surface_fn: &FS)
    where
        FS: Fn(DVec3, f64) -> SurfaceHit,
    {
        // Advance 0.85s mechanical transformation morph (`0.0 -> 1.0`)
        let diff = self.transform_target - self.transform_morph;
        let max_step = dt / 0.85;
        self.transform_morph = (self.transform_morph + diff.clamp(-max_step, max_step)).clamp(0.0, 1.0);

        let ainp = AeroInput {
            pitch: inp.forward,
            roll: inp.strafe,
            yaw: inp.roll_in,
            throttle_delta: inp.vertical,
            afterburner: inp.boost,
            look_dx: inp.look_dx,
            look_dy: inp.look_dy,
        };
        self.aero.step_with_surface(dt, self.on_moon, self.moon_center, &ainp, surface_fn);
        // Scrape along station walls and towers instead of passing through them
        if let Some((push, n)) = self.structures.push_out(self.aero.pos_abs, 2.6, false, self.moon_center) {
            self.aero.pos_abs = self.aero.pos_abs.add(push);
            let vn = self.aero.vel.dot(n);
            if vn < 0.0 {
                self.aero.vel = self.aero.vel.sub(n.scale(vn * 1.25)).scale(0.985);
            }
        }
        if self.third_person {
            let (anchor, look, up, vel) = self.aero_chase_anchor(self.transform_morph_eased());
            let (new_cam, new_q) = self.chase_spring.step(
                dt,
                anchor,
                look,
                up,
                vel,
                self.aero.pos_abs,
                self.on_moon,
                self.moon_center,
                surface_fn,
            );
            self.cam_abs = new_cam;
            self.quat = new_q;
        } else {
            let (new_cam, new_q) = self.aero.camera_transform(false, self.on_moon, self.moon_center);
            self.cam_abs = new_cam;
            self.quat = new_q;
        }
        self.cruise_speed_mps = self.aero.airspeed_mps;
        self.cruise_bank_rad = self.aero.bank_deg.to_radians();
        self.cruise_pitch_rad = self.aero.pitch_deg.to_radians();
    }

    fn step_buggy<FS, FO>(
        &mut self,
        dt: f64,
        inp: &InputState,
        surface_fn: &FS,
        obstacle_fn: &FO,
    )
    where
        FS: Fn(DVec3, f64) -> SurfaceHit,
        FO: Fn(DVec3, f64, f64, bool) -> Option<(DVec3, DVec3)>,
    {
        // Advance 0.85s mechanical transformation morph (`1.0 -> 0.0`)
        let diff = self.transform_target - self.transform_morph;
        let max_step = dt / 0.85;
        self.transform_morph = (self.transform_morph + diff.clamp(-max_step, max_step)).clamp(0.0, 1.0);

        let vinp = VehicleInput {
            throttle_brake: inp.forward,
            steer: inp.strafe,
            handbrake: inp.handbrake,
            boost: inp.boost,
            look_dx: inp.look_dx,
            look_dy: inp.look_dy,
        };
        let phys_pos = if self.vehicle.pos_abs.len_sq() > 1.0 {
            self.vehicle.pos_abs
        } else {
            self.cam_abs
        };
        let (eye_cam, eye_q) = self.vehicle.step(
            dt,
            phys_pos,
            self.on_moon,
            self.moon_center,
            &vinp,
            surface_fn,
            obstacle_fn,
        );
        if self.third_person {
            let (anchor, look, up, vel) = self.buggy_chase_anchor(self.transform_morph_eased());
            let (cp, cq) = self.chase_spring.step(
                dt,
                anchor,
                look,
                up,
                vel,
                self.vehicle.pos_abs,
                self.on_moon,
                self.moon_center,
                surface_fn,
            );
            self.cam_abs = cp;
            self.quat = cq;
        } else {
            self.cam_abs = eye_cam;
            self.quat = eye_q;
            if self.transform_morph < 0.01 && self.vehicle.pos_abs.len_sq() > 1.0 {
                // At the wheel, inside the cockpit
                let (f, u) = (self.vehicle.body_fwd, self.vehicle.body_up);
                let r = f.cross(u).normalize();
                self.cam_abs = self.vehicle.pos_abs.add(r.scale(BUGGY_EYE[0])).add(u.scale(BUGGY_EYE[1])).add(f.scale(BUGGY_EYE[2]));
            }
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

        // Gently align inertial Sun strictly perpendicular to Earth-Moon axis over the voyage (ultra-slow, ZERO flip!)
        // Matches `compute_bright_top_landing_dir` so arrival is brightly sunlit & origin world's bright half is on TOP!
        let ideal_sun = self.canonical_voyage_sun();
        let sun_dot = self.sun_dir_world.dot(ideal_sun).clamp(-1.0, 1.0);
        if sun_dot < 0.9999 {
            let max_sun_turn = 0.05 * dt; // <= 2.8 deg/sec: imperceptible smooth alignment!
            self.sun_dir_world = self.sun_dir_world.lerp(ideal_sun, max_sun_turn).normalize();
        }

        // Helper to build a continuous camera quaternion that preserves current roll/up as much as possible
        let continuous_q = |look: DVec3, up_hint: DVec3, cur_up: DVec3| -> DQuat {
            let f = look.normalize();
            let u_ref = if f.cross(up_hint).len_sq() > 0.02 { up_hint } else { cur_up };
            let r = f.cross(u_ref).normalize();
            let u = r.cross(f).normalize();
            DQuat::from_basis(r, u, f.neg())
        };
        let cur_up = self.cam_up();

        // Compute exact landing horizon frame so Stage 2 pre-aligns roll BEFORE descent
        // and Stage 3 glides forward along `+arrival_horiz` (Earth/Moon dead-center ahead, zero sideways roll!).
        let landing_up = v.target_dir;
        let to_orig_land = origin_body_center.sub(v.target_pos).normalize();
        let arrival_horiz = to_orig_land
            .sub(landing_up.scale(to_orig_land.dot(landing_up)))
            .normalize();
        // Curved glideslope entry point: 24 deg behind landing site along `-arrival_horiz`, altitude 0.45 * R
        // (keeps approach strictly on the sunlit noon side of Moon/Earth with zero U-turn!)
        let entry_ang = 24.0f64.to_radians();
        let approach_dir = landing_up
            .scale(entry_ang.cos())
            .sub(arrival_horiz.scale(entry_ang.sin()))
            .normalize();
        let approach_pos = target_body_center.add(approach_dir.scale(target_r * 1.45));

        match v.stage {
            // Stage 0 (6.0s): Level coastal flight while smoothly climbing into upper atmosphere
            0 => {
                let dur = 6.0;
                let t = (v.stage_t / dur).clamp(0.0, 1.0);
                let up = self.cam_abs.sub(origin_body_center).normalize();
                let horiz_speed = if v.to_moon { 320.0 + t * 24_000.0 } else { 160.0 + t * 11_000.0 };
                let climb_speed = if v.to_moon { 110.0 + t * t * 165_000.0 } else { 75.0 + t * t * 85_000.0 };
                let tangent = v.coast_dir.sub(up.scale(v.coast_dir.dot(up))).normalize();
                self.cam_abs = self.cam_abs.add(tangent.scale(horiz_speed * dt)).add(up.scale(climb_speed * dt));
                let look_dir = tangent.scale(1.0 - t * 0.35).sub(up.scale(0.08 + t * 0.32)).normalize();
                let tq = continuous_q(look_dir, up, cur_up);
                self.rotate_toward_smooth(tq, 0.34, dt);
                if t >= 1.0 {
                    v.stage = 1;
                    v.stage_t = 0.0;
                    v.start_pos = self.cam_abs;
                }
            }
            // Stage 1 (6.5s): Pull back slowly to full-globe showcase of departure world!
            1 => {
                let dur = 6.5;
                let t = smooth(v.stage_t / dur);
                let depart_dir = v.start_pos.sub(origin_body_center).normalize();
                let showcase_dist = origin_r * 3.4;
                let showcase_pos = origin_body_center.add(depart_dir.scale(showcase_dist));
                self.cam_abs = v.start_pos.lerp(showcase_pos, t);
                let to_origin = origin_body_center.sub(self.cam_abs).normalize();
                let tq = continuous_q(to_origin, cur_up, DVec3::Y);
                self.rotate_toward_smooth(tq, 0.38, dt);
                if v.stage_t >= dur {
                    v.stage = 2;
                    v.stage_t = 0.0;
                    v.start_pos = self.cam_abs;
                }
            }
            // Stage 2 (12.0s): Curved Bezier cislunar transfer onto sunlit glideslope entry, pre-aligning roll to 0 deg!
            2 => {
                let dur = 12.0;
                let u = (v.stage_t / dur).clamp(0.0, 1.0);
                let s = smooth(u);
                // Quadratic Bezier via high sunlit control point above `approach_dir` so we arrive
                // gliding smoothly onto the sunlit hemisphere with zero U-turn and Moon/Earth always in view!
                let ctrl_pos = target_body_center.add(approach_dir.scale(target_r * 18.0));
                let omt = 1.0 - s;
                self.cam_abs = v.start_pos
                    .scale(omt * omt)
                    .add(ctrl_pos.scale(2.0 * omt * s))
                    .add(approach_pos.scale(s * s));
                let to_site = v.target_pos.sub(self.cam_abs).normalize();
                // Pre-align camera UP directly to `approach_dir` via smooth speed-capped slerp so roll hits
                // exact 0 deg WELL before Stage 3 entry and Earth/Moon's bright half is already straight UP!
                let tq = continuous_q(to_site, approach_dir, cur_up);
                let turn_rate = 0.30 + 0.38 * s;
                self.rotate_toward_smooth(tq, turn_rate, dt);
                if v.stage_t >= dur {
                    v.stage = 3;
                    v.stage_t = 0.0;
                    v.start_pos = self.cam_abs;
                }
            }
            // Stage 3 (10.0s): Curved Apollo glideslope descent — always horizontally level along `+arrival_horiz`,
            // smoothly flaring pitch from -52.8° (matching Stage 2 exit seamlessly!) -> +9.5° so Earth/Moon rises DEAD-CENTER!
            3 => {
                let dur = 10.0;
                let u = (v.stage_t / dur).clamp(0.0, 1.0);
                let start_rel = v.start_pos.sub(target_body_center);
                let start_dir = start_rel.normalize();
                let start_alt = (start_rel.len() - target_r).max(100.0);
                let end_alt = v.target_pos.sub(target_body_center).len() - target_r;

                // Spherical horizontal glide + smooth exponential altitude flare (guaranteed above terrain!)
                let cur_dir = start_dir.lerp(v.target_dir, smooth(u)).normalize();
                let cur_alt = end_alt + (start_alt - end_alt) * (1.0 - u).powf(3.2);
                self.cam_abs = target_body_center.add(cur_dir.scale(target_r + cur_alt));

                let local_up = cur_dir;
                let to_origin = origin_body_center.sub(self.cam_abs).normalize();
                let horiz_orig = to_origin.sub(local_up.scale(to_origin.dot(local_up))).normalize();

                // Continuous smooth pitch-up flare: -52.8° (exact match to Stage 2 end) -> +9.5° (Earth/Moon dead-center!)
                let pitch_rad = (-52.8 + 62.3 * smooth(u)).to_radians();
                let look_dir = horiz_orig
                    .scale(pitch_rad.cos())
                    .add(local_up.scale(pitch_rad.sin()))
                    .normalize();
                let tq = continuous_q(look_dir, local_up, cur_up);
                self.rotate_toward_smooth(tq, 0.65, dt);

                if u >= 1.0 {
                    self.cam_abs = v.target_pos;
                    self.origin = self.cam_abs;
                    self.look_along(look_dir, local_up);
                    self.mode = FlightMode::Free;
                    self.voyage = None;
                    self.arrived = true;
                    self.refresh_altitude();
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

    /// Load colliders around the player and note how close the nearest structure is.
    pub(crate) fn load_structures(&mut self) -> Rc<StructureWorld> {
        let d = self.structures.update(self.cam_abs, self.moon_center);
        // Inside the bounding sphere keep a brisk indoor pace rather than slowing to a crawl
        self.clearance_m = if d > 0.0 { d.max(110.0) } else { 110.0 };
        self.structures.clone()
    }

    /// Jump to structure `idx` (see [`all_structures`]): lined up with a landing bay, or over a city rim.
    pub fn goto_structure(&mut self, idx: usize) {
        let list = all_structures();
        let s = &list[idx % list.len()];
        let (p, look) = s.approach();
        self.cam_abs = if s.on_moon { self.moon_center.add(p) } else { p };
        self.origin = self.cam_abs;
        self.mode = FlightMode::Free;
        self.voyage = None;
        self.look_along(look, s.up);
        self.refresh_altitude();
        self.load_structures();
        self.refresh_altitude();
    }

    /// Hover off the edge of the city centred at unit direction `c`, looking in over its towers.
    pub fn goto_city(&mut self, c: DVec3) {
        let ground = |d: DVec3| terrain_height(d.x, d.y, d.z, 0.0).max(0.0);
        let east = if c.y.abs() < 0.98 { DVec3::Y } else { DVec3::X }.cross(c).normalize();
        let north = c.cross(east).normalize();
        // Diagonal approach: the main streets run along the axes
        let up = c.add(east.scale(-850.0 / R_EARTH)).add(north.scale(-1000.0 / R_EARTH)).normalize();
        let base = ground(c);
        self.cam_abs = up.scale(R_EARTH + (base + 260.0).max(ground(up) + 120.0));
        self.origin = self.cam_abs;
        self.mode = FlightMode::Free;
        self.voyage = None;
        self.look_along(c.scale(R_EARTH + base + 110.0).sub(self.cam_abs), up);
        self.refresh_altitude();
        self.sync_world_sun_from_local();
    }

    /// Closest structure: `(index, absolute centre, distance)`.
    pub fn nearest_structure(&self) -> (usize, DVec3, f64) {
        all_structures()
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let c = s.center_abs(self.moon_center);
                (i, c, c.dist(self.cam_abs))
            })
            .min_by(|a, b| a.2.total_cmp(&b.2))
            .unwrap()
    }

    pub fn refresh_altitude(&mut self) {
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
            let eh = crate::settlement::roughly(|| terrain_height(dir.x, dir.y, dir.z, 0.0));
            self.altitude_m = d_earth;
            self.agl_m = if d_earth < 0.0 {
                (d_earth - eh).max(0.1)
            } else {
                (d_earth - eh.max(0.0)).max(0.1)
            };
        }

        // True AGL near plane — when flying/driving our 3rd-person Voxel Airplane or Buggy
        // (~8..22m ahead of chase camera!), cap near_plane <= 1.2m at ALL altitudes so the
        // player craft is NEVER clipped in high-altitude flight or stratospheric climbs!
        let has_3p_craft = self.third_person && self.mode.followed();
        let eff_agl = if self.mode == FlightMode::Buggy {
            (self.altitude_m - self.vehicle.chassis_alt).abs().min(self.agl_m.abs())
        } else if self.mode == FlightMode::Walk || self.mode == FlightMode::Cruise && self.aero.on_ground {
            2.0
        } else if !self.on_moon && self.altitude_m < 0.0 {
            // In the water things are close on all sides, however deep it is
            self.agl_m.abs().min(5.0)
        } else {
            // Station hulls count as ground too, or they would vanish behind a kilometre-scale near plane
            let structure = if self.clearance_m > 110.0 { self.clearance_m } else { 8.0 };
            self.agl_m.abs().min(structure)
        };
        let max_near = if has_3p_craft { 1.2 } else { 50_000.0 };
        self.near_plane = (eff_agl * 0.06).clamp(0.12, max_near);
        self.far_plane = 6.0e8;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The Moon moves 17 m a frame: whoever stands on it has to stand on the slope as it is now.
    #[test]
    fn stands_on_the_slopes_of_the_moon() {
        for mode in [FlightMode::Buggy, FlightMode::Walk] {
            let mut s = FlightSim::new();
            s.spawn_moon_looking_at_earth();
            if mode == FlightMode::Walk {
                let mc = s.moon_center;
                s.enter_walk_with_surface(&|p: DVec3, _: f64| FlightSim::default_surface_hit(p, true, mc));
            } else {
                s.set_mode(mode);
            }
            for _ in 0..1200 {
                s.step(1.0 / 60.0, &InputState::default());
            }
            let rel = s.player_pos().sub(s.moon_center);
            let d = rel.normalize();
            let over = rel.len() - R_MOON - moon_height(d.x, d.y, d.z, 0.0);
            assert!((-0.35..0.6).contains(&over), "{mode:?}: {over:.2} m over the ground");
        }
    }

    use crate::structures::StructureKind;

    /// Fly the plane into the terminal, stop on its deck, turn into a buggy, and take off again.
    /// Who wants to walk beside a station stands on its quay, and stays there.
    #[test]
    fn walking_beside_a_station_begins_on_its_quay() {
        for i in (0..all_structures().len()).filter(|&i| all_structures()[i].afloat()).step_by(9) {
            let mut sim = FlightSim::new();
            sim.goto_structure(i);
            let air = |p: DVec3, _: f64| FlightSim::default_surface_hit(p, false, DVec3::ZERO);
            sim.request(FlightMode::Walk, &air, &|_, _, _, _| None);
            assert!(sim.mode == FlightMode::Walk);
            let s = &all_structures()[i];
            let y = s.to_local(sim.walker.pos_abs.sub(s.center_abs(sim.moon_center))).y;
            assert!(y > -0.5 && y < 3.0, "{} at {y}", s.label());
        }
    }

    #[test]
    fn plane_lands_in_orbital_terminal_and_takes_off_again() {
        let mut sim = FlightSim::new();
        let idx = all_structures().iter().position(|s| s.kind == StructureKind::Terminal).unwrap();
        let st = &all_structures()[idx];
        sim.goto_structure(idx);
        sim.enter_cruise();
        let height = |sim: &FlightSim| sim.aero.pos_abs.sub(st.center).dot(st.up);
        let along = |sim: &FlightSim| sim.aero.pos_abs.sub(st.center).dot(st.fwd);

        let mut t = 0;
        while along(&sim) < -430.0 && t < 6000 {
            sim.step(1.0 / 60.0, &InputState::default());
            t += 1;
        }
        assert!(height(&sim) > 5.0, "sank to {:.1} m on approach", height(&sim));
        // Cut the throttle: settle onto the deck and brake
        let brake = InputState { vertical: -1.0, ..Default::default() };
        for _ in 0..900 {
            sim.step(1.0 / 60.0, &brake);
        }
        assert!(sim.aero.on_ground, "height {:.1}", height(&sim));
        assert!((height(&sim) - crate::craft::Craft::Plane.rest()).abs() < 0.2, "height {:.2}", height(&sim));
        assert!(along(&sim).abs() < st.bay_half_len + 240.0, "overran to {:.0}", along(&sim));
        assert!(sim.aero.airspeed_mps < 3.0, "still doing {:.1} m/s", sim.aero.airspeed_mps);

        // The buggy drives on the same deck
        let (oc, mc) = (sim.on_moon, sim.moon_center);
        sim.transform_craft(&|p: DVec3, _| FlightSim::default_surface_hit(p, oc, mc));
        for _ in 0..120 {
            sim.step(1.0 / 60.0, &InputState { forward: 0.4, ..Default::default() });
        }
        let y = sim.vehicle.pos_abs.sub(st.center).dot(st.up);
        assert!(y > -0.5 && y < 2.0 && sim.vehicle.speed_mps > 1.0, "buggy y={y:.2} v={:.1}", sim.vehicle.speed_mps);

        // Take off again out of the far end
        sim.transform_craft(&|p: DVec3, _| FlightSim::default_surface_hit(p, oc, mc));
        for _ in 0..600 {
            sim.step(1.0 / 60.0, &InputState { vertical: 1.0, forward: -0.12, ..Default::default() });
        }
        assert!(!sim.aero.on_ground && height(&sim) > 3.0, "height {:.1}", height(&sim));
    }

    #[test]
    fn test_spring_chase_camera_lags_smoothly_and_converges() {
        let flat_road = |_p: DVec3, _alt: f64| SurfaceHit {
            height_m: 100.0,
            is_road: true,
            is_bridge: false,
            ceiling_m: None,
            grip_mu: 1.18,
        };
        let no_obs = |_p: DVec3, _alt: f64, _r: f64, _b: bool| None;
        let mut sim = FlightSim::new();
        sim.cam_abs = DVec3::new(0.0, R_EARTH + 105.0, 0.0);
        sim.look_along(DVec3::X, DVec3::Y);
        sim.enter_buggy_with_surface(&flat_road);

        // Hard turbo acceleration -> spring camera must lag behind ideal anchor slightly, then stay smooth!
        let gas = InputState { forward: 1.0, boost: true, ..Default::default() };
        let mut max_lag = 0.0f64;
        for _ in 0..120 {
            sim.step_with_surface(1.0 / 60.0, &gas, &flat_road, &no_obs);
            let (anchor, _, _, _) = sim.buggy_chase_anchor(sim.transform_morph_eased());
            let lag = sim.chase_spring.pos.dist(anchor);
            max_lag = max_lag.max(lag);
        }
        assert!(max_lag > 0.15 && max_lag < 10.0, "expected organic elastic spring lag (0.15..10 m), got {:.3}", max_lag);

        // Transform Buggy -> Airplane while moving!
        let v_before = sim.vehicle.speed_mps;
        let cam_before = sim.cam_abs;
        sim.transform_craft(&flat_road);
        assert_eq!(sim.mode, FlightMode::Cruise);
        assert!(sim.is_transforming(), "transform must animate over 0.85s");
        assert!((sim.aero.airspeed_mps - v_before).abs() < 0.05, "inertia mismatch: before={v_before:.2}, after={:.2}", sim.aero.airspeed_mps);

        // Step 1 frame -> spring camera MUST NOT teleport/snap!
        let neutral = InputState::default();
        sim.step_with_surface(1.0 / 60.0, &neutral, &flat_road, &no_obs);
        let jump_1f = sim.cam_abs.dist(cam_before);
        assert!(jump_1f < 2.5, "camera snapped on transform! 1-frame jump={:.2}m", jump_1f);

        // Step 60 frames (~1.0s) -> morph finishes cleanly to 1.0!
        for _ in 0..60 {
            sim.step_with_surface(1.0 / 60.0, &neutral, &flat_road, &no_obs);
        }
        assert!(!sim.is_transforming() && (sim.transform_morph - 1.0).abs() < 1e-6);

        // Transform Airplane -> Buggy -> preserves inertia & starts morphing back 1.0 -> 0.0!
        let v_aero = sim.aero.airspeed_mps;
        sim.transform_craft(&flat_road);
        assert_eq!(sim.mode, FlightMode::Buggy);
        assert!(sim.is_transforming());
        assert!((sim.vehicle.speed_mps - v_aero).abs() < 0.15, "airplane->buggy inertia mismatch");

        // High-altitude 3rd-person Cruise (e.g. 20 km stratosphere) MUST keep near_plane <= 1.2m so aircraft is NEVER clipped!
        sim.cam_abs = DVec3::new(0.0, R_EARTH + 20_000.0, 0.0);
        sim.enter_cruise();
        assert!(sim.near_plane <= 1.25, "high-alt 3rd-person Cruise near_plane={} would clip aircraft!", sim.near_plane);
    }
}
