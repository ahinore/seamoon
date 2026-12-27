//! The night sky: the Milky Way out of Gaussians (`seamoon_core::galaxy`), laid over each other from the farthest to the
//! nearest on a small picture of its own, for they are soft; and the single stars, sharp, straight onto the scene.

use seamoon_core::flight::FlightSim;
use seamoon_core::galaxy::{splats, stars, SPLAT_STRIDE, STAR_STRIDE};
use seamoon_core::math::smoothstep;
use web_sys::{WebGl2RenderingContext as GL, WebGlBuffer, WebGlProgram, WebGlUniformLocation, WebGlVertexArrayObject};

use crate::gl_utils::{bind_ubo_block, link_program, upload_f32_buffer, FloatCaps, RgbaRenderTarget};
use crate::shaders::{glow_fs, glow_vs, star_fs, star_vs};

struct Lot {
    vao: WebGlVertexArrayObject,
    buf: WebGlBuffer,
    count: i32,
}

impl Lot {
    fn new(gl: &GL, data: &[f32], stride: usize) -> Result<Self, String> {
        let (vao, buf) = (gl.create_vertex_array().ok_or("star vao")?, gl.create_buffer().ok_or("star buffer")?);
        gl.bind_vertex_array(Some(&vao));
        upload_f32_buffer(gl, GL::ARRAY_BUFFER, &buf, data, GL::STATIC_DRAW);
        for k in 0..stride as u32 / 4 {
            gl.enable_vertex_attrib_array(k);
            gl.vertex_attrib_pointer_with_i32(k, 4, GL::FLOAT, false, stride as i32 * 4, k as i32 * 16);
            gl.vertex_attrib_divisor(k, 1);
        }
        gl.bind_vertex_array(None);
        Ok(Self { vao, buf, count: (data.len() / stride) as i32 })
    }
}

pub struct GpuStars {
    glow_prog: WebGlProgram,
    star_prog: WebGlProgram,
    u_glow: Option<WebGlUniformLocation>,
    u_star: Option<WebGlUniformLocation>,
    /// Made when night first falls, and again when the quality changes.
    lots: Option<(bool, [Lot; 2])>,
    pub picture: Option<RgbaRenderTarget>,
    caps: FloatCaps,
    pub off: bool,
}

impl GpuStars {
    pub fn new(gl: &GL, caps: FloatCaps) -> Result<Self, String> {
        let glow_prog = link_program(gl, &glow_vs(), glow_fs(), "glow")?;
        let star_prog = link_program(gl, &star_vs(), star_fs(), "stars")?;
        for p in [&glow_prog, &star_prog] {
            bind_ubo_block(gl, p, "FrameUBO", 0);
        }
        Ok(Self {
            u_glow: gl.get_uniform_location(&glow_prog, "uShow"), u_star: gl.get_uniform_location(&star_prog, "uShow"),
            glow_prog, star_prog, lots: None, picture: None, caps, off: false,
        })
    }

    /// How much of the stars there is to see: by night, or above the air.
    fn show(sim: &FlightSim) -> (f64, f64) {
        if !sim.on_moon && sim.altitude_m < -2.0 {
            return (0.0, 0.0);
        }
        let dark = smoothstep(0.04, -0.14, sim.cam_abs.normalize().dot(sim.sun_dir()));
        let high = if sim.on_moon { 1.0 } else { smoothstep(30_000.0, 90_000.0, sim.altitude_m) };
        (dark + (1.0 - dark) * high, high)
    }

    /// Paint the band on its own picture. Says whether there is one.
    pub fn paint(&mut self, gl: &GL, sim: &FlightSim, size: (i32, i32), light: bool, town: f64) -> Result<bool, String> {
        let (show, high) = Self::show(sim);
        if self.off || show < 0.01 {
            return Ok(false);
        }
        if self.lots.as_ref().is_none_or(|l| l.0 != light) {
            if let Some((_, old)) = self.lots.take() {
                for l in old {
                    gl.delete_vertex_array(Some(&l.vao));
                    gl.delete_buffer(Some(&l.buf));
                }
            }
            let (thin, most) = if light { (3, 7_000) } else { (1, 42_000) };
            self.lots = Some((light, [Lot::new(gl, &splats(thin), SPLAT_STRIDE)?, Lot::new(gl, &stars(most), STAR_STRIDE)?]));
        }
        let k = if light { 6 } else { 4 };
        let (w, h) = ((size.0 / k).max(1), (size.1 / k).max(1));
        if self.picture.as_ref().is_none_or(|p| p.width != w || p.height != h) {
            if let Some(p) = self.picture.take() {
                p.dispose(gl);
            }
            self.picture = Some(RgbaRenderTarget::new(gl, w, h, &self.caps)?);
        }
        let (p, lot) = (self.picture.as_ref().unwrap(), &self.lots.as_ref().unwrap().1[0]);
        gl.bind_framebuffer(GL::FRAMEBUFFER, Some(&p.fbo));
        gl.viewport(0, 0, w, h);
        gl.clear_color(0.0, 0.0, 0.0, 0.0);
        gl.clear(GL::COLOR_BUFFER_BIT);
        gl.disable(GL::DEPTH_TEST);
        gl.disable(GL::CULL_FACE);
        gl.enable(GL::BLEND);
        gl.blend_func(GL::ONE, GL::ONE_MINUS_SRC_ALPHA);
        gl.use_program(Some(&self.glow_prog));
        // Lamps drown the faintest light
        gl.uniform1f(self.u_glow.as_ref(), (show * (1.0 - 0.72 * town * (1.0 - high))) as f32);
        gl.bind_vertex_array(Some(&lot.vao));
        gl.draw_arrays_instanced(GL::TRIANGLE_STRIP, 0, 4, lot.count);
        gl.disable(GL::BLEND);
        gl.bind_vertex_array(None);
        Ok(true)
    }

    /// The single stars, onto the scene.
    pub fn draw(&self, gl: &GL, sim: &FlightSim, town: f64) -> usize {
        let Some((_, [_, lot])) = &self.lots else { return 0 };
        let (show, high) = Self::show(sim);
        gl.enable(GL::BLEND);
        gl.blend_func(GL::ONE, GL::ONE);
        gl.use_program(Some(&self.star_prog));
        gl.uniform2f(self.u_star.as_ref(), (show * (1.0 - 0.5 * town * (1.0 - high))) as f32, (1.0 - high) as f32);
        gl.bind_vertex_array(Some(&lot.vao));
        gl.draw_arrays_instanced(GL::TRIANGLE_STRIP, 0, 4, lot.count);
        gl.bind_vertex_array(None);
        gl.disable(GL::BLEND);
        2
    }
}
