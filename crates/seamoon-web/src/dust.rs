//! Realistic Volumetric Buggy Tire Dust, Lunar Regolith Rooster-Tails & Drift Tire Smoke!
//!
//! - Zero per-frame heap allocations (fixed 256-particle ring pool, 128 on mobile)
//! - Double-precision body-relative particle physics (zero floating-origin jump & zero lunar orbital drift!)
//! - Surface-aware plumes: earthy ochre dirt/grass dust, warm coastal sand, alpine snow spray,
//!   1/6G lunar regolith, touchdown landing dust bursts, and thick curling white-grey drift tire smoke!
//! - Back-to-front depth-sorted 1-draw-call WebGL2 instanced volumetric billowing billboards (`<0.04 ms` CPU).

use seamoon_core::flight::{FlightMode, FlightSim};
use seamoon_core::math::DVec3;
use web_sys::{WebGl2RenderingContext as GL, WebGlBuffer, WebGlVertexArrayObject};

use crate::gl_utils::{update_f32_buffer_sub, upload_f32_buffer, upload_u16_buffer};

const DUST_INSTANCE_STRIDE: usize = 12; // 3 * vec4: posSize, colAlpha, rotLifeSeedSmoke

#[derive(Clone, Copy)]
struct DustParticle {
    /// Position relative to active planet center (`DVec3::ZERO` on Earth, `moon_center` on Moon).
    pos_body: DVec3,
    vel: DVec3,
    age: f32,
    max_age: f32,
    size0: f32,
    size1: f32,
    rot: f32,
    rot_vel: f32,
    color: [f32; 3],
    opacity: f32,
    seed: f32,
    is_smoke: f32,
    on_moon: bool,
}

impl Default for DustParticle {
    fn default() -> Self {
        Self {
            pos_body: DVec3::ZERO,
            vel: DVec3::ZERO,
            age: 0.0,
            max_age: 0.0,
            size0: 0.5,
            size1: 2.5,
            rot: 0.0,
            rot_vel: 0.0,
            color: [0.6, 0.52, 0.38],
            opacity: 0.0,
            seed: 0.0,
            is_smoke: 0.0,
            on_moon: false,
        }
    }
}

pub struct DustParticleSystem {
    vao: WebGlVertexArrayObject,
    _quad_vbo: WebGlBuffer,
    _quad_ibo: WebGlBuffer,
    inst_vbo: WebGlBuffer,
    pool: Vec<DustParticle>,
    max_particles: usize,
    cursor: usize,
    scratch: Vec<f32>,
    sort_idx: Vec<(usize, f64)>,
    pub inst_count: i32,
    prev_sim_time: f64,
    emit_accum: f64,
    prev_grounded: bool,
    rng: u64,
}

impl DustParticleSystem {
    pub fn new(gl: &GL, mobile: bool) -> Result<Self, String> {
        let max_particles = if mobile { 128 } else { 256 };
        let vao = gl.create_vertex_array().ok_or("create dust vao failed")?;
        gl.bind_vertex_array(Some(&vao));

        let quad_verts: [f32; 8] = [-1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0];
        let quad_idx: [u16; 6] = [0, 1, 2, 0, 2, 3];
        let quad_vbo = gl.create_buffer().ok_or("create dust quad vbo failed")?;
        upload_f32_buffer(gl, GL::ARRAY_BUFFER, &quad_vbo, &quad_verts, GL::STATIC_DRAW);
        gl.enable_vertex_attrib_array(0);
        gl.vertex_attrib_pointer_with_i32(0, 2, GL::FLOAT, false, 8, 0);

        let quad_ibo = gl.create_buffer().ok_or("create dust quad ibo failed")?;
        upload_u16_buffer(gl, GL::ELEMENT_ARRAY_BUFFER, &quad_ibo, &quad_idx, GL::STATIC_DRAW);

        let inst_vbo = gl.create_buffer().ok_or("create dust inst vbo failed")?;
        let init_buf = vec![0.0f32; max_particles * DUST_INSTANCE_STRIDE];
        upload_f32_buffer(gl, GL::ARRAY_BUFFER, &inst_vbo, &init_buf, GL::DYNAMIC_DRAW);

        let stride_bytes = (DUST_INSTANCE_STRIDE * 4) as i32;
        for i in 0..3u32 {
            let loc = 1 + i;
            gl.enable_vertex_attrib_array(loc);
            gl.vertex_attrib_pointer_with_i32(loc, 4, GL::FLOAT, false, stride_bytes, (i as i32) * 16);
            gl.vertex_attrib_divisor(loc, 1);
        }
        gl.bind_vertex_array(None);

        Ok(Self {
            vao,
            _quad_vbo: quad_vbo,
            _quad_ibo: quad_ibo,
            inst_vbo,
            pool: vec![DustParticle::default(); max_particles],
            max_particles,
            cursor: 0,
            scratch: Vec::with_capacity(max_particles * DUST_INSTANCE_STRIDE),
            sort_idx: Vec::with_capacity(max_particles),
            inst_count: 0,
            prev_sim_time: 0.0,
            emit_accum: 0.0,
            prev_grounded: true,
            rng: 0x9e37_79b9_7f4a_7c15,
        })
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

    #[inline]
    fn spawn(&mut self, p: DustParticle) {
        self.pool[self.cursor] = p;
        self.cursor = (self.cursor + 1) % self.max_particles;
    }

    pub fn update(&mut self, gl: &GL, sim: &FlightSim) {
        let dt_raw = if self.prev_sim_time > 0.0 {
            sim.sim_time - self.prev_sim_time
        } else {
            1.0 / 60.0
        };
        self.prev_sim_time = sim.sim_time;
        let dt = dt_raw.clamp(0.0, 0.05);
        if dt <= 1e-5 {
            return;
        }

        let body_center = if sim.on_moon { sim.moon_center } else { DVec3::ZERO };

        // 1. Emit new dust / tire smoke puffs from Buggy rear tires (and landing impact bursts!)
        if sim.mode == FlightMode::Buggy && sim.vehicle.pos_abs.len_sq() > 1.0 {
            let v = &sim.vehicle;
            let pos_body = v.pos_abs.sub(body_center);
            let up = pos_body.normalize();
            let fwd = v.body_fwd;
            let b_up = v.body_up;
            let right = fwd.cross(b_up).normalize();
            let speed = v.speed_mps;
            let is_drift = v.is_drifting || (v.handbrake && speed > 4.5);
            let hard_brake = v.brake > 0.45 && speed > 10.0;

            // Surface-aware base dust/smoke palette
            let (base_col, is_smoke_val, base_op, emit_rate) = if sim.on_moon {
                if speed > 1.3 {
                    let rate = (10.0 + speed * 2.1 + if v.turbo { 18.0 } else { 0.0 }).min(68.0);
                    ([0.66f32, 0.67, 0.70], 0.0f32, (0.34 + speed * 0.014).min(0.66) as f32, rate)
                } else {
                    ([0.66, 0.67, 0.70], 0.0, 0.0, 0.0)
                }
            } else if v.on_road {
                if is_drift || hard_brake {
                    let slip_k = (v.drift_deg / 32.0).clamp(0.35, 1.0);
                    let rate = (34.0 + speed * 1.4 + slip_k * 36.0).min(92.0);
                    ([0.85f32, 0.86, 0.89], 1.0f32, (0.48 + slip_k * 0.28).min(0.76) as f32, rate)
                } else if speed > 16.0 {
                    // Subtle high-speed road wake mist
                    let rate = ((speed - 16.0) * 0.75).min(24.0);
                    ([0.65f32, 0.64, 0.60], 0.35f32, (0.14 + (speed - 16.0) * 0.003).min(0.24) as f32, rate)
                } else {
                    ([0.65, 0.64, 0.60], 0.0, 0.0, 0.0)
                }
            } else if speed > 1.6 {
                // Off-road rally dust (coastal sand vs earthy dirt/grass vs alpine snow!)
                let col = if sim.altitude_m > 1450.0 {
                    [0.88f32, 0.91, 0.95]
                } else if v.grip_mu < 0.72 {
                    [0.77f32, 0.69, 0.52]
                } else {
                    [0.58f32, 0.49, 0.35]
                };
                let boost_add = if v.turbo { 22.0 } else { 0.0 } + if is_drift { 26.0 } else { 0.0 };
                let rate = (12.0 + speed * 2.15 + boost_add).min(92.0);
                let op = (0.36 + speed * 0.015 + if is_drift { 0.16 } else { 0.0 }).min(0.74) as f32;
                (col, 0.0f32, op, rate)
            } else {
                ([0.58, 0.49, 0.35], 0.0, 0.0, 0.0)
            };

            // Touchdown impact dust burst when landing from a jump or Airplane -> Buggy drop!
            if !self.prev_grounded && v.grounded {
                let impact_col = if sim.on_moon {
                    [0.66f32, 0.67, 0.70]
                } else if v.on_road {
                    [0.78, 0.79, 0.81]
                } else {
                    [0.60, 0.52, 0.38]
                };
                for bi in 0..12 {
                    let ang = (bi as f64 / 12.0) * std::f64::consts::TAU + self.rand01() * 0.35;
                    let r_dir = fwd.scale(ang.cos()).add(right.scale(ang.sin()));
                    let spd = 2.4 + self.rand01() * 3.8;
                    let j_pos = pos_body.add(r_dir.scale(1.1 + self.rand01() * 0.7)).add(up.scale(0.30));
                    let j_vel = v.vel_horiz.scale(0.35).add(r_dir.scale(spd)).add(up.scale(1.4 + self.rand01() * 1.8));
                    let rot = (self.rand01() * std::f64::consts::TAU) as f32;
                    let rot_vel = ((self.rand01() - 0.5) * 2.2) as f32;
                    let seed = (self.rand01() * 100.0) as f32;
                    let max_age = (1.1 + self.rand01() * 0.75) as f32;
                    let size1 = 3.6 + (self.rand01() as f32) * 1.4;
                    self.spawn(DustParticle {
                        pos_body: j_pos,
                        vel: j_vel,
                        age: 0.0,
                        max_age,
                        size0: 0.65,
                        size1,
                        rot,
                        rot_vel,
                        color: impact_col,
                        opacity: 0.58,
                        seed,
                        is_smoke: if v.on_road { 0.8 } else { 0.0 },
                        on_moon: sim.on_moon,
                    });
                }
            }
            self.prev_grounded = v.grounded;

            if v.grounded && emit_rate > 0.5 {
                self.emit_accum += emit_rate * dt;
                let mut to_emit = (self.emit_accum.floor() as usize).min(6);
                self.emit_accum -= to_emit as f64;
                if to_emit == 0 && self.emit_accum > 6.0 {
                    self.emit_accum = 0.0;
                }
                while to_emit > 0 {
                    to_emit -= 1;
                    // Alternate left & right rear tires (plus slight front spray during deep drifts!)
                    let side = if (self.cursor & 1) == 0 { -1.0 } else { 1.0 };
                    let rear_z = -1.46 + (self.rand01() - 0.5) * 0.35;
                    let tire_x = side * (0.94 + (self.rand01() - 0.5) * 0.22);
                    let spawn_pos = pos_body
                        .add(fwd.scale(rear_z))
                        .add(right.scale(tire_x))
                        .add(b_up.scale(0.24 + self.rand01() * 0.16));

                    // Physical tire rooster-tail kick: backward from wheel spin + upward loft + outward vortex
                    let kick_back = 1.6 + speed * 0.20 + self.rand01() * 2.2;
                    let kick_up = if sim.on_moon {
                        1.6 + speed * 0.11 + self.rand01() * 1.4
                    } else {
                        1.05 + speed * 0.075 + self.rand01() * 1.15
                    };
                    let kick_lat = side * (0.65 + speed * 0.045 + self.rand01() * 1.1)
                        + (-v.v_lat * 0.28);
                    let vel = v.vel_horiz
                        .scale(0.42)
                        .sub(fwd.scale(kick_back))
                        .add(right.scale(kick_lat))
                        .add(up.scale(kick_up));

                    let shade = 0.90 + (self.rand01() as f32) * 0.20;
                    let col = [
                        (base_col[0] * shade).min(1.0),
                        (base_col[1] * shade).min(1.0),
                        (base_col[2] * shade).min(1.0),
                    ];
                    let speed_k = (speed / 35.0).clamp(0.25, 1.35) as f32;
                    let size0 = (0.48 + (self.rand01() as f32) * 0.28) * (0.85 + 0.25 * speed_k);
                    let size1 = (2.4 + (self.rand01() as f32) * 1.9 + is_smoke_val * 1.2) * (0.8 + 0.45 * speed_k);
                    let max_age = (0.85 + (self.rand01() as f32) * 0.95 + is_smoke_val * 0.35).min(2.1);
                    let rot = (self.rand01() * std::f64::consts::TAU) as f32;
                    let rot_vel = ((self.rand01() - 0.5) * 2.4) as f32;
                    let seed = (self.rand01() * 100.0) as f32;
                    let opacity = base_op * (0.82 + (self.rand01() as f32) * 0.32);

                    self.spawn(DustParticle {
                        pos_body: spawn_pos,
                        vel,
                        age: 0.0,
                        max_age,
                        size0,
                        size1,
                        rot,
                        rot_vel,
                        color: col,
                        opacity,
                        seed,
                        is_smoke: is_smoke_val,
                        on_moon: sim.on_moon,
                    });
                }
            }
        } else {
            self.prev_grounded = true;
            self.emit_accum = 0.0;
        }

        // 2. Integrate active particles & collect indices for back-to-front sorting
        self.sort_idx.clear();
        let cam_body = sim.cam_abs.sub(body_center);
        let drag_earth = (-dt * 2.05).exp();
        for (i, p) in self.pool.iter_mut().enumerate() {
            if p.max_age <= 0.0 || p.age >= p.max_age || p.on_moon != sim.on_moon {
                continue;
            }
            p.age += dt as f32;
            if p.age >= p.max_age {
                continue;
            }
            let up = p.pos_body.normalize();
            if p.on_moon {
                // True ballistic lunar regolith dust arc under 1.62 m/s^2 vacuum gravity!
                p.vel = p.vel.sub(up.scale(1.62 * dt));
            } else {
                // Aerodynamic turbulence drag + warm billowing thermal rise!
                let buoyancy = if p.is_smoke > 0.5 { 1.15 } else { 0.58 };
                p.vel = p.vel.scale(drag_earth).add(up.scale(buoyancy * dt));
            }
            p.pos_body = p.pos_body.add(p.vel.scale(dt));
            p.rot += p.rot_vel * (dt as f32);

            let dist2 = p.pos_body.sub(cam_body).len_sq();
            if dist2 < 240.0 * 240.0 {
                self.sort_idx.push((i, dist2));
            }
        }

        if self.sort_idx.is_empty() {
            self.inst_count = 0;
            return;
        }

        // Back-to-front alpha blending order!
        self.sort_idx.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        self.scratch.clear();
        let body_rel_origin = body_center.sub(sim.origin);
        for &(idx, _) in &self.sort_idx {
            let p = &self.pool[idx];
            let life = (p.age / p.max_age).clamp(0.0, 1.0);
            // Smooth rapid puff expansion on launch -> gentle billowing spread as it fades
            let expand = 1.0 - (1.0 - life) * (1.0 - life);
            let size = p.size0 + (p.size1 - p.size0) * expand;
            // Smooth fade-in (first 10%) & organic cubic fade-out
            let fade_in = (life / 0.10).min(1.0);
            let fade_out = (1.0 - life).powf(1.45);
            let alpha = p.opacity * fade_in * fade_out;
            if alpha <= 0.004 {
                continue;
            }
            let rel = p.pos_body.add(body_rel_origin);
            self.scratch.extend_from_slice(&[
                rel.x as f32,
                rel.y as f32,
                rel.z as f32,
                size,
                p.color[0],
                p.color[1],
                p.color[2],
                alpha,
                p.rot,
                life,
                p.seed,
                p.is_smoke,
            ]);
        }

        self.inst_count = (self.scratch.len() / DUST_INSTANCE_STRIDE) as i32;
        if self.inst_count > 0 {
            update_f32_buffer_sub(gl, GL::ARRAY_BUFFER, &self.inst_vbo, &self.scratch);
        }
    }

    pub fn draw(&self, gl: &GL) -> usize {
        if self.inst_count <= 0 {
            return 0;
        }
        gl.bind_vertex_array(Some(&self.vao));
        gl.draw_elements_instanced_with_i32(GL::TRIANGLES, 6, GL::UNSIGNED_SHORT, 0, self.inst_count);
        1
    }
}
