//! GPU meshes for space stations and lunar cities (`seamoon_core::structures`), one draw call each.

use seamoon_core::flight::{FlightMode, FlightSim};
use seamoon_core::math::DVec3;
use seamoon_core::moon::R_MOON;
use seamoon_core::street_props::PROP_VERTEX_STRIDE;
use seamoon_core::structures::{all_structures, StructureKind};
use seamoon_core::terrain::R_EARTH;
use web_sys::{WebGl2RenderingContext as GL, WebGlProgram, WebGlUniformLocation};

use crate::gpu_scatter::{MeshLayout, StaticMesh};
use seamoon_core::jobs::pack_mesh;

/// A kilometre-sized station is about a pixel across at this range.
const DRAW_DIST: f64 = 900_000.0;
const MAX_LOADED: usize = 3;

pub struct GpuStructures {
    prog: WebGlProgram,
    u_offset: Option<WebGlUniformLocation>,
    u_axes: Option<WebGlUniformLocation>,
    u_struct: Option<WebGlUniformLocation>,
    u_neon: Option<WebGlUniformLocation>,
    loaded: Vec<(usize, StaticMesh)>,
}

/// Fraction of the solar disc visible from `p` past a sphere at `c`.
fn sun_visibility(p: DVec3, sun: DVec3, c: DVec3, r: f64) -> f64 {
    let to = c.sub(p);
    let along = to.dot(sun);
    if along <= 0.0 {
        return 1.0;
    }
    let miss = to.sub(sun.scale(along)).len();
    ((miss - r) / (along * 0.0093).max(1.0) + 0.5).clamp(0.0, 1.0)
}

impl GpuStructures {
    pub fn new(gl: &GL, prog: WebGlProgram) -> Self {
        let u = |n: &str| gl.get_uniform_location(&prog, n);
        let (u_offset, u_axes, u_struct, u_neon) = (u("uCellOffset"), u("uAxes"), u("uStruct"), u("uNeon"));
        Self { prog, u_offset, u_axes, u_struct, u_neon, loaded: Vec::new() }
    }

    /// Build at most one newly approached mesh and drop those left behind.
    pub fn update(&mut self, gl: &GL, sim: &FlightSim) {
        let list = all_structures();
        let dist = |i: usize| list[i].center_abs(sim.moon_center).dist(sim.cam_abs);
        self.loaded.retain(|(i, m)| {
            let keep = dist(*i) < DRAW_DIST * 1.2 || sim.expected_structure() == Some(*i);
            if !keep {
                m.dispose(gl);
            }
            keep
        });
        // On an automatic flight its goal is built at the start, and nothing else while underway
        let goal = sim.expected_structure();
        let next = if let Some(g) = goal {
            Some((g, 0.0)).filter(|e| self.loaded.iter().all(|l| l.0 != e.0))
        } else if sim.mode == FlightMode::Hop {
            None
        } else {
            (0..list.len())
                .filter(|i| self.loaded.iter().all(|e| e.0 != *i))
                .map(|i| (i, dist(i)))
                .filter(|e| e.1 < DRAW_DIST)
                .min_by(|a, b| a.1.total_cmp(&b.1))
        };
        let Some((i, d)) = next else { return };
        if self.loaded.len() >= MAX_LOADED {
            // Swap out the farthest only for something clearly closer
            let (k, far) = self.loaded.iter().enumerate().map(|(k, e)| (k, dist(e.0))).max_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
            if d > far * 0.8 {
                return;
            }
            self.loaded.swap_remove(k).1.dispose(gl);
        }
        let g = list[i].build();
        if let Some(m) = StaticMesh::upload(gl, &pack_mesh(g.verts, g.indices, PROP_VERTEX_STRIDE), MeshLayout::Prop) {
            self.loaded.push((i, m));
        }
    }

    fn offset(i: usize, sim: &FlightSim) -> [f32; 3] {
        all_structures()[i].center_abs(sim.moon_center).sub(sim.origin).to_f32()
    }

    pub fn draw(&self, gl: &GL, sim: &FlightSim) -> usize {
        if self.loaded.is_empty() {
            return 0;
        }
        gl.use_program(Some(&self.prog));
        for (i, m) in &self.loaded {
            let s = &all_structures()[*i];
            let c = s.center_abs(sim.moon_center);
            if c.dist(sim.cam_abs) > DRAW_DIST * 1.2 {
                continue;
            }
            let sun = sim.sun_dir();
            let city = s.kind == StructureKind::MoonCity;
            let (lit, night) = if city {
                let h = s.up.dot(sun);
                (1.0, 1.0 - seamoon_core::math::smoothstep(-0.02, 0.14, h))
            } else {
                let v = sun_visibility(c, sun, DVec3::ZERO, R_EARTH) * sun_visibility(c, sun, sim.moon_center, R_MOON);
                (v, 1.0 - v)
            };
            // Sunlit globe below lights the undersides
            let body = if s.on_moon { sim.moon_center } else { DVec3::ZERO };
            let ratio = (if s.on_moon { R_MOON } else { R_EARTH }) / c.dist(body);
            let shine = if city { 0.0 } else { 0.42 * ratio * ratio * s.up.dot(sun).max(0.0) };
            let o = Self::offset(*i, sim);
            gl.uniform3f(self.u_offset.as_ref(), o[0], o[1], o[2]);
            let (r, u, f) = (s.right.to_f32(), s.up.to_f32(), s.fwd.to_f32());
            gl.uniform_matrix3fv_with_f32_array(self.u_axes.as_ref(), false, &[r, u, f].concat());
            gl.uniform4f(self.u_struct.as_ref(), city as u8 as f32, (s.bay_half_len + s.flat) as f32, lit as f32, night as f32);
            gl.uniform4f(self.u_neon.as_ref(), s.neon[0], s.neon[1], s.neon[2], shine as f32);
            m.draw(gl);
        }
        self.loaded.len()
    }

    /// Cast city shadows into the current cascade (`u_offset` belongs to the bound shadow program).
    pub fn draw_shadow(&self, gl: &GL, sim: &FlightSim, u_offset: Option<&WebGlUniformLocation>) -> usize {
        let mut n = 0;
        for (i, m) in &self.loaded {
            let s = &all_structures()[*i];
            if s.kind == StructureKind::MoonCity && s.center_abs(sim.moon_center).dist(sim.cam_abs) < 16_000.0 {
                let o = Self::offset(*i, sim);
                gl.uniform3f(u_offset, o[0], o[1], o[2]);
                m.draw(gl);
                n += 1;
            }
        }
        n
    }
}
