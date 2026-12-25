//! The water of a great waterfall: one sheet over the edge, for the falls whose country the camera is in.

use seamoon_core::flight::FlightSim;
use seamoon_core::math::DVec3;
use seamoon_core::terrain::R_EARTH;
use seamoon_core::wonders::{near, Kind};
use web_sys::{WebGl2RenderingContext as GL, WebGlBuffer, WebGlProgram, WebGlUniformLocation, WebGlVertexArrayObject};

use crate::gl_utils::{link_program, upload_f32_buffer, upload_u16_buffer};
use crate::shaders::{drops_fs, drops_vs, falls_fs, falls_vs};

pub struct Falls {
    prog: WebGlProgram,
    u_rel: Option<WebGlUniformLocation>,
    vao: WebGlVertexArrayObject,
    vbo: WebGlBuffer,
    ibo: WebGlBuffer,
    count: i32,
    drops: WebGlProgram,
    u_drops: Option<WebGlUniformLocation>,
    drops_vao: WebGlVertexArrayObject,
    drops_vbo: WebGlBuffer,
    /// How many to lay out, and how many there are.
    drops_max: usize,
    drops_count: i32,
    /// Middle of the falls on hand, at the height of the river above.
    at: Option<DVec3>,
    /// Where spray rises.
    pub spray: Vec<DVec3>,
}

impl Falls {
    pub fn new(gl: &GL, drops_max: usize) -> Result<Self, String> {
        let prog = link_program(gl, &falls_vs(), &falls_fs(), "falls")?;
        let vao = gl.create_vertex_array().ok_or("falls vao")?;
        let (vbo, ibo) = (gl.create_buffer().ok_or("falls vbo")?, gl.create_buffer().ok_or("falls ibo")?);
        gl.bind_vertex_array(Some(&vao));
        gl.bind_buffer(GL::ARRAY_BUFFER, Some(&vbo));
        gl.bind_buffer(GL::ELEMENT_ARRAY_BUFFER, Some(&ibo));
        for loc in 0..3 {
            gl.enable_vertex_attrib_array(loc);
            gl.vertex_attrib_pointer_with_i32(loc, 3, GL::FLOAT, false, 36, loc as i32 * 12);
        }
        let drops = link_program(gl, &drops_vs(), &drops_fs(), "falls_drops")?;
        let drops_vao = gl.create_vertex_array().ok_or("drops vao")?;
        let drops_vbo = gl.create_buffer().ok_or("drops vbo")?;
        gl.bind_vertex_array(Some(&drops_vao));
        gl.bind_buffer(GL::ARRAY_BUFFER, Some(&drops_vbo));
        for loc in 0..2 {
            gl.enable_vertex_attrib_array(loc);
            gl.vertex_attrib_pointer_with_i32(loc, 4, GL::FLOAT, false, 32, loc as i32 * 16);
            gl.vertex_attrib_divisor(loc, 1);
        }
        gl.bind_vertex_array(None);
        Ok(Self {
            u_drops: gl.get_uniform_location(&drops, "uRel"), drops, drops_vao, drops_vbo, drops_max, drops_count: 0,
            u_rel: gl.get_uniform_location(&prog, "uRel"), prog, vao, vbo, ibo, count: 0, at: None, spray: Vec::new(),
        })
    }

    pub fn program(&self) -> &WebGlProgram { &self.prog }

    pub fn drops_program(&self) -> &WebGlProgram { &self.drops }

    /// Only the sheet, as before.
    pub fn without_drops(&mut self) { self.drops_max = 0; }

    pub fn update(&mut self, gl: &GL, sim: &FlightSim) {
        let w = if sim.on_moon || sim.altitude_m > 30_000.0 { None } else { near(sim.cam_abs.normalize()).filter(|w| w.kind == Kind::Falls) };
        let at = w.map(|w| w.dir.scale(R_EARTH + w.h0));
        if at == self.at {
            return;
        }
        self.at = at;
        self.spray.clear();
        let Some(w) = w else { return };
        self.spray.extend(w.spray());
        let (v, i) = w.curtain();
        let i: Vec<u16> = i.into_iter().map(|i| i as u16).collect();
        gl.bind_vertex_array(Some(&self.vao));
        upload_f32_buffer(gl, GL::ARRAY_BUFFER, &self.vbo, &v, GL::STATIC_DRAW);
        upload_u16_buffer(gl, GL::ELEMENT_ARRAY_BUFFER, &self.ibo, &i, GL::STATIC_DRAW);
        gl.bind_vertex_array(None);
        self.count = i.len() as i32;
        let d = w.drops(self.drops_max);
        upload_f32_buffer(gl, GL::ARRAY_BUFFER, &self.drops_vbo, &d, GL::STATIC_DRAW);
        self.drops_count = (d.len() / 8) as i32;
    }

    /// Seen from both sides, so without culling.
    pub fn draw(&self, gl: &GL, sim: &FlightSim) -> usize {
        let Some(at) = self.at else { return 0 };
        let r = at.sub(sim.origin).to_f32();
        gl.use_program(Some(&self.prog));
        gl.uniform3f(self.u_rel.as_ref(), r[0], r[1], r[2]);
        gl.bind_vertex_array(Some(&self.vao));
        gl.disable(GL::CULL_FACE);
        gl.draw_elements_with_i32(GL::TRIANGLES, self.count, GL::UNSIGNED_SHORT, 0);
        let close = self.drops_count > 0 && sim.cam_abs.dist(at) < 2600.0;
        if close {
            gl.use_program(Some(&self.drops));
            gl.uniform3f(self.u_drops.as_ref(), r[0], r[1], r[2]);
            gl.bind_vertex_array(Some(&self.drops_vao));
            gl.draw_arrays_instanced(GL::TRIANGLE_STRIP, 0, 4, self.drops_count);
        }
        gl.enable(GL::CULL_FACE);
        1 + close as usize
    }
}
