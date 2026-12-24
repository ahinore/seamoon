//! What is out there besides the Earth and the Moon (`seamoon_core::bodies`): the belt of asteroids, first as specks in the
//! sky and then as rocks, comets with their tails, planets and shooting stars.

use seamoon_core::bodies::{belt_at, bodies, body_mesh, model, plumes, rocks_near, Plume, Rock, BELT_H, BELT_W, CELL, MODELS};
use seamoon_core::flight::FlightSim;
use seamoon_core::math::{smoothstep, DVec3};
use seamoon_core::noise::hash3a;
use web_sys::{WebGl2RenderingContext as GL, WebGlBuffer, WebGlProgram, WebGlUniformLocation, WebGlVertexArrayObject};

use crate::gl_utils::{link_program, upload_f32_buffer, upload_u32_buffer};
use crate::gpu_scatter::ViewCull;
use crate::shaders::{plume_fs, plume_vs, rock_fs, rock_vs, speck_fs, speck_vs};

const ROCK_STRIDE: usize = 12;
const PLUME_STRIDE: usize = 16;
/// Pieces a ribbon is made of; the shader knows the same number.
const PLUME_VERTS: i32 = 2 * 41;
/// From here on a body with a name has a mesh; farther off it is smaller than a pixel.
const BODY_DIST: f64 = 1.2e7;

struct RockMesh {
    vao: WebGlVertexArrayObject,
    vbo: WebGlBuffer,
    ibo: WebGlBuffer,
    inst: WebGlBuffer,
    count: i32,
    list: Vec<f32>,
}

impl RockMesh {
    fn new(gl: &GL, mesh: (Vec<f32>, Vec<u32>)) -> Result<Self, String> {
        let vao = gl.create_vertex_array().ok_or("rock vao")?;
        let buffer = || gl.create_buffer().ok_or("rock buffer");
        let (vbo, ibo, inst) = (buffer()?, buffer()?, buffer()?);
        gl.bind_vertex_array(Some(&vao));
        upload_f32_buffer(gl, GL::ARRAY_BUFFER, &vbo, &mesh.0, GL::STATIC_DRAW);
        upload_u32_buffer(gl, GL::ELEMENT_ARRAY_BUFFER, &ibo, &mesh.1, GL::STATIC_DRAW);
        for loc in 0..2 {
            gl.enable_vertex_attrib_array(loc);
            gl.vertex_attrib_pointer_with_i32(loc, 3, GL::FLOAT, false, 24, loc as i32 * 12);
        }
        instanced(gl, &inst, 2, ROCK_STRIDE / 4);
        gl.bind_vertex_array(None);
        Ok(Self { vao, vbo, ibo, inst, count: mesh.1.len() as i32, list: Vec::new() })
    }

    fn draw(&self, gl: &GL) -> usize {
        if self.list.is_empty() {
            return 0;
        }
        gl.bind_vertex_array(Some(&self.vao));
        upload_f32_buffer(gl, GL::ARRAY_BUFFER, &self.inst, &self.list, GL::DYNAMIC_DRAW);
        gl.draw_elements_instanced_with_i32(GL::TRIANGLES, self.count, GL::UNSIGNED_INT, 0, (self.list.len() / ROCK_STRIDE) as i32);
        1
    }

    fn dispose(&self, gl: &GL) {
        gl.delete_vertex_array(Some(&self.vao));
        for b in [&self.vbo, &self.ibo, &self.inst] {
            gl.delete_buffer(Some(b));
        }
    }
}

/// `n` attributes of four numbers each, one set for each instance.
fn instanced(gl: &GL, buf: &WebGlBuffer, first: u32, n: usize) {
    gl.bind_buffer(GL::ARRAY_BUFFER, Some(buf));
    for k in 0..n as u32 {
        gl.enable_vertex_attrib_array(first + k);
        gl.vertex_attrib_pointer_with_i32(first + k, 4, GL::FLOAT, false, n as i32 * 16, k as i32 * 16);
        gl.vertex_attrib_divisor(first + k, 1);
    }
}

pub struct GpuSpace {
    rock_prog: WebGlProgram,
    plume_prog: WebGlProgram,
    speck_prog: WebGlProgram,
    u_plume_show: Option<WebGlUniformLocation>,
    u_speck_show: Option<WebGlUniformLocation>,
    u_speck_off: Option<WebGlUniformLocation>,
    /// Coarse and fine mesh of every model, made when the belt is first entered.
    models: Vec<[RockMesh; 2]>,
    named: Option<(usize, RockMesh)>,
    rocks: Vec<Rock>,
    cell: Option<[i32; 3]>,
    plumes: Vec<Plume>,
    plume_vao: WebGlVertexArrayObject,
    plume_buf: WebGlBuffer,
    plume_data: Vec<f32>,
    speck_vao: WebGlVertexArrayObject,
    specks: i32,
    reach: i32,
}

impl GpuSpace {
    pub fn new(gl: &GL, mobile: bool) -> Result<Self, String> {
        let rock_prog = link_program(gl, &rock_vs(), &rock_fs(), "rock")?;
        let plume_prog = link_program(gl, &plume_vs(), &plume_fs(), "plume")?;
        let speck_prog = link_program(gl, &speck_vs(), &speck_fs(), "speck")?;
        let vao = || gl.create_vertex_array().ok_or("space vao");
        let (plume_vao, speck_vao) = (vao()?, vao()?);
        let (plume_buf, speck_buf) = (gl.create_buffer().ok_or("plume buffer")?, gl.create_buffer().ok_or("speck buffer")?);
        gl.bind_vertex_array(Some(&plume_vao));
        instanced(gl, &plume_buf, 0, PLUME_STRIDE / 4);
        let specks = if mobile { 2600 } else { 5200 };
        let mut data: Vec<f32> = Vec::with_capacity(specks as usize * 4);
        for i in 0..specks {
            let h = |k: i32| hash3a(i, k, 61, 5);
            // Bell-shaped across the belt
            let bell = |k: i32| (h(k) + h(k + 1) + h(k + 2) - 1.5) * 1.5;
            let p = belt_at(std::f64::consts::TAU * h(0), bell(1) * BELT_W, bell(4) * BELT_H);
            data.extend([p.x as f32, p.y as f32, p.z as f32, (0.25 + 1.5 * h(7).powi(5)) as f32]);
        }
        gl.bind_vertex_array(Some(&speck_vao));
        upload_f32_buffer(gl, GL::ARRAY_BUFFER, &speck_buf, &data, GL::STATIC_DRAW);
        gl.enable_vertex_attrib_array(0);
        gl.vertex_attrib_pointer_with_i32(0, 4, GL::FLOAT, false, 16, 0);
        gl.bind_vertex_array(None);
        let u = |p: &WebGlProgram, n: &str| gl.get_uniform_location(p, n);
        Ok(Self {
            u_plume_show: u(&plume_prog, "uShow"), u_speck_show: u(&speck_prog, "uShow"), u_speck_off: u(&speck_prog, "uOff"),
            rock_prog, plume_prog, speck_prog, models: Vec::new(), named: None, rocks: Vec::new(), cell: None, plumes: Vec::new(),
            plume_vao, plume_buf, plume_data: Vec::new(), speck_vao, specks, reach: if mobile { 6 } else { 9 },
        })
    }

    pub fn programs(&self) -> [&WebGlProgram; 3] {
        [&self.rock_prog, &self.plume_prog, &self.speck_prog]
    }

    /// Everything that glows, on top of the stars and behind all the rest.
    pub fn draw_sky(&mut self, gl: &GL, sim: &FlightSim) -> usize {
        let up = sim.cam_abs.normalize();
        let alt = sim.altitude_m;
        let dark = smoothstep(0.04, -0.14, up.dot(sim.sun_dir()));
        let high = if sim.on_moon { 1.0 } else { smoothstep(30_000.0, 90_000.0, alt) };
        let show = dark + (1.0 - dark) * high;
        if show < 0.01 || !sim.on_moon && alt < -2.0 {
            return 0;
        }
        plumes(sim.cam_abs, up, sim.sun_dir(), !sim.on_moon && alt < 60_000.0, sim.sim_time, &mut self.plumes);
        self.plume_data.clear();
        for p in &self.plumes {
            let h = p.head.sub(sim.origin).to_f32();
            let (d, b, c) = (p.dir.to_f32(), p.bend.to_f32(), p.colour);
            self.plume_data.extend([h[0], h[1], h[2], p.len as f32, d[0], d[1], d[2], p.w0 as f32, b[0], b[1], b[2], p.w1 as f32, c[0], c[1], c[2], p.kind]);
        }
        gl.enable(GL::BLEND);
        gl.blend_func(GL::ONE, GL::ONE);
        gl.use_program(Some(&self.speck_prog));
        let o = sim.origin.neg().to_f32();
        gl.uniform3f(self.u_speck_off.as_ref(), o[0], o[1], o[2]);
        gl.uniform1f(self.u_speck_show.as_ref(), (show * (0.45 + 0.55 * high)) as f32);
        gl.bind_vertex_array(Some(&self.speck_vao));
        gl.draw_arrays(GL::POINTS, 0, self.specks);
        gl.use_program(Some(&self.plume_prog));
        gl.uniform1f(self.u_plume_show.as_ref(), show as f32);
        gl.bind_vertex_array(Some(&self.plume_vao));
        upload_f32_buffer(gl, GL::ARRAY_BUFFER, &self.plume_buf, &self.plume_data, GL::DYNAMIC_DRAW);
        gl.draw_arrays_instanced(GL::TRIANGLE_STRIP, 0, PLUME_VERTS, self.plumes.len() as i32);
        gl.bind_vertex_array(None);
        gl.disable(GL::BLEND);
        2
    }

    /// Rocks and nuclei. `px`: pixels a metre covers at a distance of one metre.
    pub fn draw_rocks(&mut self, gl: &GL, sim: &FlightSim, view: &ViewCull, px: f64) -> Result<usize, String> {
        let eye = sim.cam_abs;
        let t = sim.sim_time;
        let near = bodies().iter().enumerate().find(|(_, b)| eye.dist(b.pos) < BODY_DIST).map(|b| b.0);
        if self.named.as_ref().map(|n| n.0) != near {
            if let Some((_, m)) = self.named.take() {
                m.dispose(gl);
            }
            if let Some(i) = near {
                let b = &bodies()[i];
                self.named = Some((i, RockMesh::new(gl, body_mesh(b.shape, b.seed, 84))?));
            }
        }
        let cell = [eye.x, eye.y, eye.z].map(|v| (v / CELL).floor() as i32);
        if self.cell != Some(cell) {
            self.cell = Some(cell);
            rocks_near(eye, self.reach, &mut self.rocks);
        }
        if self.named.is_none() && self.rocks.is_empty() {
            return Ok(0);
        }
        let rel = |p: DVec3| p.sub(sim.origin);
        if let Some((i, m)) = &mut self.named {
            let b = &bodies()[*i];
            m.list.clear();
            let p = rel(b.pos);
            if view.sees(p, b.radius * 1.8) {
                let (p, c) = (p.to_f32(), b.colour);
                m.list.extend([p[0], p[1], p[2], b.radius as f32, 0.0, 1.0, 0.0, 0.0, c[0], c[1], c[2], if b.is_comet() { -1.0 } else { b.gloss }]);
            }
        }
        if !self.rocks.is_empty() && self.models.is_empty() {
            for i in 0..MODELS {
                let (shape, seed) = model(i);
                self.models.push([RockMesh::new(gl, body_mesh(shape, seed, 5))?, RockMesh::new(gl, body_mesh(shape, seed, 22))?]);
            }
        }
        self.models.iter_mut().flatten().for_each(|m| m.list.clear());
        let far = (self.reach - 1) as f64 * CELL;
        for r in &self.rocks {
            let (p, d) = (rel(r.pos), eye.dist(r.pos));
            let size = r.radius * smoothstep(far, far * 0.75, d);
            if size * px < 0.5 * d || !view.sees(p, r.radius * 1.6) {
                continue;
            }
            let fine = r.radius * px > 70.0 * d;
            let turn = ((r.phase + r.spin * t).fract() * std::f64::consts::TAU) as f32;
            let (p, a, s) = (p.to_f32(), r.axis.to_f32(), r.shade);
            let warm = (s * 7.0).fract();
            let k = 0.17 + 0.22 * s;
            self.models[r.model][fine as usize].list.extend([p[0], p[1], p[2], size as f32, a[0], a[1], a[2], turn, k * (1.0 + 0.25 * warm), k, k * (1.0 - 0.22 * warm), if s > 0.93 { 0.8 } else { 0.05 }]);
        }
        gl.use_program(Some(&self.rock_prog));
        let n = self.models.iter().flatten().map(|m| m.draw(gl)).sum::<usize>() + self.named.as_ref().map_or(0, |n| n.1.draw(gl));
        gl.bind_vertex_array(None);
        Ok(n)
    }
}
