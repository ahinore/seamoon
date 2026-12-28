//! Clouds on the graphics card: the box of air that a worker keeps moving (`seamoon_core::convection`), where it lies over
//! the land, the map of light that clouds let through, and the picture of them, gathered over several frames.

use seamoon_core::convection::{DX, GRAIN, N, SHOWN, STEP_S};
use seamoon_core::flight::FlightSim;
use seamoon_core::math::DVec3;
use seamoon_core::terrain::R_EARTH;
use seamoon_core::wind;
use web_sys::{WebGl2RenderingContext as GL, WebGlFramebuffer, WebGlProgram, WebGlTexture, WebGlUniformLocation, WebGlVertexArrayObject};

use crate::cloud_shaders::{cloud_blend_fs, cloud_map_fs, cloud_march_fs, cloud_wet_fs, light_net_glsl, LIGHT_ROUNDS_GLSL};
use crate::gl_utils::{bind_ubo_block, link_program, FloatCaps, RgbaRenderTarget, CLOUD_AIR_UNIT, CLOUD_GRAIN_UNIT, CLOUD_MAP_UNIT, CLOUD_WET_UNIT};
use crate::shaders::{old_cloud_map_fs, FULLSCREEN_TRI_VS};

const MAP_SIZE: i32 = 224;
const WET_SIZE: i32 = 256;
/// How much faster than the clock the air moves. At twice the speed clouds seemed to writhe while one flew past them.
const HASTE: f64 = 1.0;
/// Units that are free while the clouds are drawn: the scene's colour, history and blooms are bound anew after them.
const NEW_UNIT: i32 = 3;
const FAR_UNIT: i32 = 5;
const OLD_UNIT: i32 = 7;

/// Where the box lies: level axes at the eye that roll along with it, and the eye's place on the box in metres.
struct Lie {
    up: DVec3,
    x: DVec3,
    z: DVec3,
    at: (f64, f64),
}

impl Lie {
    fn new(up: DVec3) -> Self {
        let (x, z) = wind::axes(up);
        // Every region has its own part of the box
        let part = |k: f64| (seamoon_core::noise::hash3((up.x * 90.0) as i32, (up.y * 90.0) as i32, (up.z * 90.0) as i32, k as i32)) * N as f64 * DX;
        Self { up, x, z, at: (part(1.0), part(2.0)) }
    }

    fn follow(&mut self, up: DVec3) {
        let way = up.sub(self.up).scale(R_EARTH);
        if way.dot(way) > 1.0e10 {
            *self = Self::new(up);
            return;
        }
        self.at.0 += way.dot(self.x);
        self.at.1 += way.dot(self.z);
        self.x = self.x.sub(up.scale(self.x.dot(up))).normalize();
        self.z = up.cross(self.x).scale(up.cross(self.x).dot(self.z).signum()).normalize();
        self.up = up;
    }
}

struct Picture {
    fbo: WebGlFramebuffer,
    new: WebGlTexture,
    far: WebGlTexture,
    kept: [RgbaRenderTarget; 2],
    size: (i32, i32),
}

pub struct Clouds {
    /// The clouds of the time before air was simulated.
    pub old: bool,
    states: [Vec<u8>; 2],
    /// A state that came before the last one was reached.
    next: Option<Vec<u8>>,
    asked: bool,
    share: f64,
    grown: f64,
    climb: f64,
    lie: Option<Lie>,
    time: f64,
    map: (WebGlProgram, WebGlFramebuffer, WebGlTexture),
    /// How much water the weather brings, over the land around the eye.
    wet: (WebGlProgram, RgbaRenderTarget),
    /// With the quick sum of light and, made when it is first wanted, with the network.
    march: [Option<(WebGlProgram, Option<WebGlUniformLocation>)>; 2],
    blend: WebGlProgram,
    u_blend: [Option<WebGlUniformLocation>; 3],
    picture: Option<Picture>,
    flip: usize,
    frame: u32,
    fresh: bool,
    /// Air and wind stand still, to compare pictures from different places.
    pub held: bool,
}

fn volume(gl: &GL, unit: i32, format: u32, size: [i32; 3], tall: u32) -> Result<WebGlTexture, String> {
    let tex = gl.create_texture().ok_or("cloud volume failed")?;
    gl.active_texture(GL::TEXTURE0 + unit as u32);
    gl.bind_texture(GL::TEXTURE_3D, Some(&tex));
    gl.tex_storage_3d(GL::TEXTURE_3D, 5, format, size[0], size[1], size[2]);
    for (k, v) in [
        (GL::TEXTURE_MIN_FILTER, GL::LINEAR_MIPMAP_LINEAR), (GL::TEXTURE_MAG_FILTER, GL::LINEAR), (GL::TEXTURE_WRAP_S, GL::REPEAT), (GL::TEXTURE_WRAP_T, GL::REPEAT), (GL::TEXTURE_WRAP_R, tall),
    ] {
        gl.tex_parameteri(GL::TEXTURE_3D, k, v as i32);
    }
    gl.active_texture(GL::TEXTURE0);
    Ok(tex)
}

fn fill(gl: &GL, unit: i32, size: [i32; 3], bytes: &[u8]) {
    gl.active_texture(GL::TEXTURE0 + unit as u32);
    let _ = gl.tex_sub_image_3d_with_opt_u8_array(GL::TEXTURE_3D, 0, 0, 0, 0, size[0], size[1], size[2], GL::RG, GL::UNSIGNED_BYTE, Some(bytes));
    gl.generate_mipmap(GL::TEXTURE_3D);
    gl.active_texture(GL::TEXTURE0);
}

const BOX: [i32; 3] = [N as i32, N as i32, SHOWN as i32];

fn program(gl: &GL, fs: &str, name: &str, samplers: &[(&str, i32)]) -> Result<WebGlProgram, String> {
    let p = link_program(gl, FULLSCREEN_TRI_VS, fs, name)?;
    bind_ubo_block(gl, &p, "FrameUBO", 0);
    gl.use_program(Some(&p));
    for (s, unit) in samplers {
        gl.uniform1i(gl.get_uniform_location(&p, s).as_ref(), *unit);
    }
    Ok(p)
}

impl Clouds {
    pub fn new(gl: &GL, caps: &FloatCaps) -> Result<Self, String> {
        volume(gl, CLOUD_AIR_UNIT, GL::RG8, BOX, GL::CLAMP_TO_EDGE)?;
        volume(gl, CLOUD_GRAIN_UNIT, GL::RG8, [GRAIN as i32; 3], GL::REPEAT)?;
        let tex = gl.create_texture().ok_or("cloud map failed")?;
        gl.active_texture(GL::TEXTURE0 + CLOUD_MAP_UNIT as u32);
        gl.bind_texture(GL::TEXTURE_2D, Some(&tex));
        gl.tex_storage_2d(GL::TEXTURE_2D, 4, GL::RGBA8, MAP_SIZE, MAP_SIZE);
        for (k, v) in [(GL::TEXTURE_MIN_FILTER, GL::LINEAR_MIPMAP_LINEAR), (GL::TEXTURE_MAG_FILTER, GL::LINEAR), (GL::TEXTURE_WRAP_S, GL::CLAMP_TO_EDGE), (GL::TEXTURE_WRAP_T, GL::CLAMP_TO_EDGE)] {
            gl.tex_parameteri(GL::TEXTURE_2D, k, v as i32);
        }
        let fbo = gl.create_framebuffer().ok_or("cloud map failed")?;
        gl.bind_framebuffer(GL::FRAMEBUFFER, Some(&fbo));
        gl.framebuffer_texture_2d(GL::FRAMEBUFFER, GL::COLOR_ATTACHMENT0, GL::TEXTURE_2D, Some(&tex), 0);
        gl.bind_framebuffer(GL::FRAMEBUFFER, None);
        gl.active_texture(GL::TEXTURE0 + CLOUD_WET_UNIT as u32);
        let wet = RgbaRenderTarget::new(gl, WET_SIZE, WET_SIZE, caps)?;
        gl.active_texture(GL::TEXTURE0);
        let blend = program(gl, &cloud_blend_fs(), "cloud_blend", &[("uNew", NEW_UNIT), ("uFar", FAR_UNIT), ("uOld", OLD_UNIT)])?;
        Ok(Self {
            old: false, states: [Vec::new(), Vec::new()], next: None, asked: false, share: 1.0, grown: 0.0, climb: 0.0, lie: None, time: 0.0,
            wet: (program(gl, &cloud_wet_fs(), "cloud_wet", &[])?, wet),
            map: (program(gl, &cloud_map_fs(), "cloud_map", &[])?, fbo, tex),
            u_blend: ["uPrevViewProj", "uDeltaOrigin", "uFresh"].map(|n| gl.get_uniform_location(&blend, n)),
            march: [None, None], blend, picture: None, flip: 0, frame: 0, fresh: true, held: false,
        })
    }

    /// Back to the clouds made of noise.
    pub fn simple(&mut self, gl: &GL) -> Result<(), String> {
        if !self.old {
            self.map.0 = program(gl, &old_cloud_map_fs(), "old_cloud_map", &[])?;
            self.old = true;
        }
        Ok(())
    }

    /// Whether the worker should move the air on.
    pub fn wants_air(&mut self) -> bool {
        let ask = !self.old && !self.asked && self.next.is_none();
        self.asked |= ask;
        ask
    }

    pub fn accept(&mut self, gl: &GL, bytes: Vec<u8>) {
        self.asked = false;
        let size = N * N * SHOWN;
        if bytes.len() > size {
            fill(gl, CLOUD_GRAIN_UNIT, [GRAIN as i32; 3], &bytes[size..]);
        }
        let mut state = bytes;
        state.truncate(size);
        if self.states[1].is_empty() {
            self.states[1] = state.clone();
        }
        self.next = Some(state);
    }

    /// Moves the box with the eye and the wind; `damp` is more or less water in g/kg. What it returns belongs into the
    /// frame's uniforms.
    pub fn update(&mut self, gl: &GL, sim: &FlightSim, damp: f64) -> [f32; 12] {
        let up = sim.cam_abs.normalize();
        let dt = if self.held { 0.0 } else { (sim.sim_time - self.time).clamp(0.0, 0.1) };
        self.time = sim.sim_time;
        let lie = self.lie.get_or_insert_with(|| Lie::new(up));
        lie.follow(up);
        let (along, _) = wind::axes(up);
        let speed = wind::speed(up, sim.gale) * 1.3 * HASTE;
        lie.at.0 -= along.dot(lie.x) * speed * dt;
        lie.at.1 -= along.dot(lie.z) * speed * dt;
        let side = N as f64 * DX;
        lie.at = (lie.at.0.rem_euclid(side), lie.at.1.rem_euclid(side));
        self.climb = (self.climb + dt * 0.0005 * HASTE) % (N as f64 * DX * 0.001);

        self.share += dt * HASTE / STEP_S;
        if self.share >= 1.0 {
            self.share = 1.0;
            if let Some(next) = self.next.take() {
                self.states.swap(0, 1);
                self.states[1] = next;
                let mut both = vec![0u8; N * N * SHOWN * 2];
                for ((o, a), b) in both.chunks_exact_mut(2).zip(&self.states[0]).zip(&self.states[1]) {
                    o[0] = *a;
                    o[1] = *b;
                }
                fill(gl, CLOUD_AIR_UNIT, BOX, &both);
                self.share = 0.0;
            }
        }
        if !self.states[0].is_empty() {
            self.grown = (self.grown + dt / 3.0).min(1.0);
        }
        let grow = if self.old { 0.0 } else { -2.4 * (1.0 - self.grown).powi(2) };
        let (x, z) = (lie.x, lie.z);
        [
            x.x as f32, x.y as f32, x.z as f32, (lie.at.0 * 0.001) as f32,
            z.x as f32, z.y as f32, z.z as f32, (lie.at.1 * 0.001) as f32,
            self.share as f32, (damp + grow) as f32, self.climb as f32, damp as f32,
        ]
    }

    /// Draws the water that the weather brings for this frame. Goes before the map of light and the clouds.
    pub fn draw_wet(&self, gl: &GL, vao: &WebGlVertexArrayObject) {
        if self.old {
            return;
        }
        let (prog, to) = &self.wet;
        gl.active_texture(GL::TEXTURE0 + CLOUD_WET_UNIT as u32);
        gl.bind_texture(GL::TEXTURE_2D, None);
        gl.bind_framebuffer(GL::FRAMEBUFFER, Some(&to.fbo));
        gl.viewport(0, 0, WET_SIZE, WET_SIZE);
        gl.disable(GL::DEPTH_TEST);
        gl.disable(GL::CULL_FACE);
        gl.disable(GL::BLEND);
        gl.use_program(Some(prog));
        gl.bind_vertex_array(Some(vao));
        gl.draw_arrays(GL::TRIANGLES, 0, 3);
        gl.bind_framebuffer(GL::FRAMEBUFFER, None);
        gl.bind_texture(GL::TEXTURE_2D, Some(&to.color_tex));
        gl.active_texture(GL::TEXTURE0);
        gl.enable(GL::DEPTH_TEST);
        gl.enable(GL::CULL_FACE);
    }

    /// Draws the map of light for this frame.
    pub fn draw_map(&self, gl: &GL, vao: &WebGlVertexArrayObject) {
        let (prog, fbo, tex) = &self.map;
        gl.active_texture(GL::TEXTURE0 + CLOUD_MAP_UNIT as u32);
        gl.bind_texture(GL::TEXTURE_2D, None);
        gl.bind_framebuffer(GL::FRAMEBUFFER, Some(fbo));
        gl.viewport(0, 0, MAP_SIZE, MAP_SIZE);
        gl.disable(GL::DEPTH_TEST);
        gl.disable(GL::CULL_FACE);
        gl.disable(GL::BLEND);
        gl.use_program(Some(prog));
        gl.bind_vertex_array(Some(vao));
        gl.draw_arrays(GL::TRIANGLES, 0, 3);
        gl.bind_framebuffer(GL::FRAMEBUFFER, None);
        gl.bind_texture(GL::TEXTURE_2D, Some(tex));
        gl.generate_mipmap(GL::TEXTURE_2D);
        gl.active_texture(GL::TEXTURE0);
        gl.enable(GL::DEPTH_TEST);
        gl.enable(GL::CULL_FACE);
    }

    fn resize(&mut self, gl: &GL, caps: &FloatCaps, w: i32, h: i32) -> Result<(), String> {
        if self.picture.as_ref().is_some_and(|p| p.size == (w, h)) {
            return Ok(());
        }
        if let Some(p) = self.picture.take() {
            p.kept.iter().for_each(|k| k.dispose(gl));
            gl.delete_texture(Some(&p.new));
            gl.delete_texture(Some(&p.far));
            gl.delete_framebuffer(Some(&p.fbo));
        }
        // A new texture stays bound where it was made, and must not be drawn to and read at once
        gl.active_texture(GL::TEXTURE0 + OLD_UNIT as u32);
        let kept = [RgbaRenderTarget::new(gl, w, h, caps)?, RgbaRenderTarget::new(gl, w, h, caps)?];
        let (new, far) = (RgbaRenderTarget::new(gl, w, h, caps)?, RgbaRenderTarget::new(gl, w, h, caps)?);
        gl.bind_framebuffer(GL::FRAMEBUFFER, Some(&new.fbo));
        gl.framebuffer_texture_2d(GL::FRAMEBUFFER, GL::COLOR_ATTACHMENT1, GL::TEXTURE_2D, Some(&far.color_tex), 0);
        gl.draw_buffers(&js_sys::Array::of2(&GL::COLOR_ATTACHMENT0.into(), &GL::COLOR_ATTACHMENT1.into()));
        gl.delete_framebuffer(Some(&far.fbo));
        gl.bind_texture(GL::TEXTURE_2D, None);
        self.picture = Some(Picture { fbo: new.fbo, new: new.color_tex, far: far.color_tex, kept, size: (w, h) });
        self.fresh = true;
        Ok(())
    }

    /// Draws the clouds in up to `look.0` steps, with fine billows, with the network; `was` is the view of the frame before and how far the origin has moved since, unless the eye has
    /// jumped.
    pub fn draw(&mut self, gl: &GL, caps: &FloatCaps, vao: &WebGlVertexArrayObject, size: (i32, i32), look: (f32, bool, bool), was: Option<(&[f32], DVec3)>) -> Result<(), String> {
        self.resize(gl, caps, size.0, size.1)?;
        let march = &mut self.march[look.2 as usize];
        if march.is_none() {
            let light = if look.2 { light_net_glsl() } else { LIGHT_ROUNDS_GLSL.to_string() };
            let p = program(gl, &cloud_march_fs(&light), "cloud_march", &[("uTransmittanceLut", 0), ("uMultiScatterLut", 1), ("uDepthTex", 4), ("uAerialTex", 10)])?;
            let u = gl.get_uniform_location(&p, "uMarch");
            *march = Some((p, u));
        }
        let Some((march, u_march)) = march else { return Ok(()) };
        let Some(p) = &self.picture else { return Ok(()) };
        self.frame = (self.frame + 1) % 4096;
        gl.bind_vertex_array(Some(vao));
        gl.viewport(0, 0, size.0, size.1);
        gl.bind_framebuffer(GL::FRAMEBUFFER, Some(&p.fbo));
        gl.use_program(Some(march));
        gl.uniform4f(u_march.as_ref(), look.0, (self.frame % 64) as f32, look.1 as u8 as f32, 0.0);
        gl.draw_arrays(GL::TRIANGLES, 0, 3);

        let to = 1 - self.flip;
        gl.bind_framebuffer(GL::FRAMEBUFFER, Some(&p.kept[to].fbo));
        gl.use_program(Some(&self.blend));
        for (unit, tex) in [(NEW_UNIT, &p.new), (FAR_UNIT, &p.far), (OLD_UNIT, &p.kept[self.flip].color_tex)] {
            gl.active_texture(GL::TEXTURE0 + unit as u32);
            gl.bind_texture(GL::TEXTURE_2D, Some(tex));
        }
        if let Some((view, way)) = was {
            gl.uniform_matrix4fv_with_f32_array(self.u_blend[0].as_ref(), false, view);
            gl.uniform3f(self.u_blend[1].as_ref(), way.x as f32, way.y as f32, way.z as f32);
        }
        gl.uniform1f(self.u_blend[2].as_ref(), (was.is_none() || self.fresh) as u8 as f32);
        gl.draw_arrays(GL::TRIANGLES, 0, 3);
        self.flip = to;
        self.fresh = false;
        for unit in [NEW_UNIT, FAR_UNIT, OLD_UNIT] {
            gl.active_texture(GL::TEXTURE0 + unit as u32);
            gl.bind_texture(GL::TEXTURE_2D, None);
        }
        Ok(())
    }

    /// No picture of the frame before is of use next time.
    pub fn skip(&mut self) {
        self.fresh = true;
    }

    pub fn picture(&self) -> Option<&WebGlTexture> {
        self.picture.as_ref().map(|p| &p.kept[self.flip].color_tex)
    }
}
