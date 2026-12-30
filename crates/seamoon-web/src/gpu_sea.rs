//! The waves of the sea on the graphics card: `waves.rs` says how high and how fast each one is, and every frame a Fourier
//! transform adds them all up, some forty thousand of them, into three square tiles that repeat over the water.
//!
//! What comes out is, for each point of the water at rest, the way it has moved and the slope there, with mipmaps. Where the
//! water folds over itself the crest breaks: foam is left behind and dies away in the seconds that follow.

use js_sys::Float32Array;
use seamoon_core::flight::FlightSim;
use seamoon_core::waves::{self, CASCADES, CHOP, PERIOD_S, TILE_M};
use web_sys::{WebGl2RenderingContext as GL, WebGlFramebuffer, WebGlProgram, WebGlTexture, WebGlUniformLocation, WebGlVertexArrayObject};

use crate::gl_utils::link_program;
use crate::shaders::FULLSCREEN_TRI_VS;

/// Units that nothing else keeps a texture in: way of the water, and slopes.
pub const WAY_UNIT: i32 = 14;
pub const SLOPE_UNIT: i32 = 15;
/// Units for the inputs of the passes, which the scene sets anew.
const IN: [u32; 3] = [GL::TEXTURE3, GL::TEXTURE4, GL::TEXTURE5];

/// Waves at this moment, as four complex fields of which each holds two real ones.
const EVOLVE_FS: &str = r#"#version 300 es
precision highp float;
precision highp int;
uniform highp sampler2D uSpectrum;
uniform highp sampler2D uSpectrumWas;
uniform float uWindShare;
uniform float uPart;
uniform vec3 uTileM;
layout(location = 0) out vec4 oA;
layout(location = 1) out vec4 oB;
void main() {
  ivec2 px = ivec2(gl_FragCoord.xy);
  int c = px.x / SIZE;
  ivec2 i = ivec2(px.x - c * SIZE, px.y);
  vec2 n = vec2(i - ivec2(greaterThanEqual(i, ivec2(SIZE / 2))) * SIZE);
  vec4 h0 = mix(texelFetch(uSpectrumWas, px, 0), texelFetch(uSpectrum, px, 0), uWindShare);
  float l = length(n);
  if (l < 0.5) { oA = vec4(0.0); oB = vec4(0.0); return; }
  vec2 k = n * (6.28318531 / uTileM[c]);
  float kl = length(k);
  // Whole turns in the period, so that the sea starts over without a jump
  float turns = floor(sqrt(9.81 * kl) * (PERIOD / 6.28318531) + 0.5);
  float ph = 6.28318531 * fract(turns * uPart);
  float cs = cos(ph), sn = sin(ph);
  vec2 h = vec2(h0.x * cs + h0.y * sn + h0.z * cs - h0.w * sn, h0.y * cs - h0.x * sn + h0.w * cs + h0.z * sn);
  vec2 ih = vec2(-h.y, h.x);
  vec2 u = k / kl;
  // Height + i sway x | sway z + i slope x | slope z + i d(sway x)/dx | d(sway z)/dz + i d(sway x)/dz
  vec2 sx = ih * u.x, sz = ih * u.y, px_ = ih * k.x, pz = ih * k.y;
  vec2 dxx = -h * (k.x * u.x), dzz = -h * (k.y * u.y), dxz = -h * (k.x * u.y);
  oA = vec4(h + vec2(-sx.y, sx.x), sz + vec2(-px_.y, px_.x));
  oB = vec4(pz + vec2(-dxx.y, dxx.x), dzz + vec2(-dxz.y, dxz.x));
}
"#;

/// Two stages of the transform (Stockham) at once, over rows or columns; or only one.
const FFT_FS: &str = r#"#version 300 es
precision highp float;
precision highp int;
uniform highp sampler2D uFieldA;
uniform highp sampler2D uFieldB;
uniform int uStage;
uniform int uRows;
uniform int uPair;
layout(location = 0) out vec4 oA;
layout(location = 1) out vec4 oB;
vec4 turn(vec2 w, vec4 v) { return vec4(w.x * v.x - w.y * v.y, w.x * v.y + w.y * v.x, w.x * v.z - w.y * v.w, w.x * v.w + w.y * v.z); }
ivec2 px, corner;
ivec2 at(int i) { return uRows == 1 ? ivec2(corner.x + i, px.y) : ivec2(px.x, i); }
vec2 unit(int i, int n) { float an = 6.28318531 * float(i & (n - 1)) / float(n); return vec2(cos(an), sin(an)); }
int from(int x, int stage) { return ((x >> (stage + 1)) << stage) + (x & ((1 << stage) - 1)); }
void main() {
  px = ivec2(gl_FragCoord.xy);
  corner = ivec2((px.x / SIZE) * SIZE, 0);
  int x = uRows == 1 ? px.x - corner.x : px.y;
  if (uPair == 0) {
    int i = from(x, uStage);
    vec2 w = unit(x, 2 << uStage);
    ivec2 p = at(i), q = at(i + SIZE / 2);
    oA = texelFetch(uFieldA, p, 0) + turn(w, texelFetch(uFieldA, q, 0));
    oB = texelFetch(uFieldB, p, 0) + turn(w, texelFetch(uFieldB, q, 0));
    return;
  }
  int j0 = from(x, uStage + 1);
  vec2 w = unit(x, 4 << uStage), v = unit(j0, 2 << uStage);
  ivec2 p = at(from(j0, uStage)), q = at(from(j0, uStage) + SIZE / 2);
  ivec2 r = at(from(j0 + SIZE / 2, uStage)), s = at(from(j0 + SIZE / 2, uStage) + SIZE / 2);
  oA = texelFetch(uFieldA, p, 0) + turn(v, texelFetch(uFieldA, q, 0)) + turn(w, texelFetch(uFieldA, r, 0) + turn(v, texelFetch(uFieldA, s, 0)));
  oB = texelFetch(uFieldB, p, 0) + turn(v, texelFetch(uFieldB, q, 0)) + turn(w, texelFetch(uFieldB, r, 0) + turn(v, texelFetch(uFieldB, s, 0)));
}
"#;

/// One tile out of the fields, with foam where the water folds.
const RESOLVE_FS: &str = r#"#version 300 es
precision highp float;
precision highp int;
precision highp sampler2DArray;
uniform highp sampler2D uFieldA;
uniform highp sampler2D uFieldB;
uniform sampler2DArray uBefore;
uniform int uTile;
uniform vec4 uFoam; // folds from, to; share that stays; share that spreads
layout(location = 0) out vec4 oWay;
layout(location = 1) out vec4 oSlope;
void main() {
  ivec2 px = ivec2(gl_FragCoord.xy), at = px + ivec2(uTile * SIZE, 0);
  vec4 a = texelFetch(uFieldA, at, 0), b = texelFetch(uFieldB, at, 0);
  float xx = 1.0 + CHOP * b.y, zz = 1.0 + CHOP * b.z, xz = CHOP * b.w;
  float fold = xx * zz - xz * xz;
  vec2 s = vec2(a.w / max(xx, 0.45), b.x / max(zz, 0.45));
  ivec2 e = ivec2(1, 0);
  int w = SIZE - 1;
  float was = texelFetch(uBefore, ivec3(px, uTile), 0).w;
  float near = 0.25 * (texelFetch(uBefore, ivec3((px + e) & w, uTile), 0).w + texelFetch(uBefore, ivec3((px - e) & w, uTile), 0).w
    + texelFetch(uBefore, ivec3((px + e.yx) & w, uTile), 0).w + texelFetch(uBefore, ivec3((px - e.yx) & w, uTile), 0).w);
  float foam = max(mix(was, near, uFoam.w) * uFoam.z, smoothstep(uFoam.x, uFoam.y, fold));
  oWay = vec4(a.y * CHOP, a.x, a.z * CHOP, fold);
  oSlope = vec4(s, dot(s, s), foam);
}
"#;

struct Pass {
    prog: WebGlProgram,
    at: [Option<WebGlUniformLocation>; 4],
}

/// The fields while they are worked out: tiles side by side, two textures.
struct Fields {
    tex: [WebGlTexture; 2],
    fbo: WebGlFramebuffer,
}

pub struct GpuSea {
    size: i32,
    evolve: Pass,
    fft: Pass,
    resolve: Pass,
    fields: [Fields; 2],
    way: WebGlTexture,
    /// The last one and the one before, which the foam grows out of.
    slope: [WebGlTexture; 2],
    out: Vec<[WebGlFramebuffer; 2]>,
    /// Waves of the wind there is, and of the one before, with the steepness of each tile.
    spectra: [(f64, WebGlTexture, [f64; CASCADES]); 2],
    /// Frames until the next one.
    rest: u32,
    /// On a phone that shall be fast.
    pub light: bool,
    turn: usize,
    /// Time worked out last.
    clock: f64,
}

fn texture(gl: &GL, target: u32) -> Result<WebGlTexture, String> {
    let t = gl.create_texture().ok_or("sea texture failed")?;
    gl.bind_texture(target, Some(&t));
    for k in [GL::TEXTURE_MIN_FILTER, GL::TEXTURE_MAG_FILTER] {
        gl.tex_parameteri(target, k, GL::NEAREST as i32);
    }
    Ok(t)
}

fn framebuffer(gl: &GL, attach: impl Fn(u32, usize)) -> Result<WebGlFramebuffer, String> {
    let f = gl.create_framebuffer().ok_or("sea framebuffer failed")?;
    gl.bind_framebuffer(GL::FRAMEBUFFER, Some(&f));
    let points = [GL::COLOR_ATTACHMENT0, GL::COLOR_ATTACHMENT1];
    for (i, p) in points.iter().enumerate() {
        attach(*p, i);
    }
    gl.draw_buffers(&points.iter().map(|&p| wasm_bindgen::JsValue::from(p)).collect::<js_sys::Array>());
    let ok = gl.check_framebuffer_status(GL::FRAMEBUFFER) == GL::FRAMEBUFFER_COMPLETE;
    gl.bind_framebuffer(GL::FRAMEBUFFER, None);
    if ok { Ok(f) } else { Err("sea framebuffer incomplete".into()) }
}

fn pass(gl: &GL, size: i32, fs: &str, name: &str, uniforms: [&str; 4], units: &[&str]) -> Result<Pass, String> {
    let numbers = format!("precision highp int;\nconst float CHOP = {CHOP:?};\nconst float PERIOD = {PERIOD_S:?};\nconst int SIZE = {size};\n");
    let prog = link_program(gl, FULLSCREEN_TRI_VS, &fs.replacen("precision highp int;\n", &numbers, 1), name)?;
    gl.use_program(Some(&prog));
    for (i, u) in units.iter().enumerate() {
        gl.uniform1i(gl.get_uniform_location(&prog, u).as_ref(), 3 + i as i32);
    }
    let at = uniforms.map(|u| gl.get_uniform_location(&prog, u));
    Ok(Pass { prog, at })
}

impl GpuSea {
    /// `size`: points along the edge of a tile, a power of two.
    pub fn new(gl: &GL, size: i32) -> Result<Self, String> {
        let evolve = pass(gl, size, EVOLVE_FS, "sea_evolve", ["uWindShare", "uPart", "", "uTileM"], &["uSpectrum", "uSpectrumWas"])?;
        gl.uniform3f(evolve.at[3].as_ref(), TILE_M[0] as f32, TILE_M[1] as f32, TILE_M[2] as f32);
        let fft = pass(gl, size, FFT_FS, "sea_fft", ["uStage", "uRows", "uPair", ""], &["uFieldA", "uFieldB"])?;
        let resolve = pass(gl, size, RESOLVE_FS, "sea_resolve", ["uTile", "uFoam", "", ""], &["uFieldA", "uFieldB", "uBefore"])?;

        gl.active_texture(IN[0]);
        let wide = size * CASCADES as i32;
        let field = || -> Result<Fields, String> {
            let mut make = || {
                let t = texture(gl, GL::TEXTURE_2D)?;
                gl.tex_storage_2d(GL::TEXTURE_2D, 1, GL::RGBA16F, wide, size);
                Ok::<_, String>(t)
            };
            let tex = [make()?, make()?];
            let fbo = framebuffer(gl, |p, i| gl.framebuffer_texture_2d(GL::FRAMEBUFFER, p, GL::TEXTURE_2D, Some(&tex[i]), 0))?;
            Ok(Fields { tex, fbo })
        };
        let fields = [field()?, field()?];
        let fine = gl.get_extension("EXT_texture_filter_anisotropic").ok().flatten().is_some();
        let tiles = |sharp: bool| -> Result<WebGlTexture, String> {
            let t = texture(gl, GL::TEXTURE_2D_ARRAY)?;
            gl.tex_storage_3d(GL::TEXTURE_2D_ARRAY, size.ilog2() as i32 + 1, GL::RGBA16F, size, size, CASCADES as i32);
            for (k, v) in [
                (GL::TEXTURE_MIN_FILTER, GL::LINEAR_MIPMAP_LINEAR), (GL::TEXTURE_MAG_FILTER, GL::LINEAR),
                (GL::TEXTURE_WRAP_S, GL::REPEAT), (GL::TEXTURE_WRAP_T, GL::REPEAT),
            ] {
                gl.tex_parameteri(GL::TEXTURE_2D_ARRAY, k, v as i32);
            }
            if sharp && fine {
                gl.tex_parameteri(GL::TEXTURE_2D_ARRAY, 0x84FE, 4);
            }
            Ok(t)
        };
        let (way, slope) = (tiles(false)?, [tiles(true)?, tiles(true)?]);
        let mut out = Vec::new();
        for c in 0..CASCADES as i32 {
            let one = |s: &WebGlTexture| {
                framebuffer(gl, |p, i| gl.framebuffer_texture_layer(GL::FRAMEBUFFER, p, Some(if i == 0 { &way } else { s }), 0, c))
            };
            out.push([one(&slope[0])?, one(&slope[1])?]);
        }
        let blank = || Ok::<_, String>((f64::NAN, texture(gl, GL::TEXTURE_2D)?, [0.0; CASCADES]));
        let spectra = [blank()?, blank()?];
        gl.bind_texture(GL::TEXTURE_2D, None);
        gl.bind_texture(GL::TEXTURE_2D_ARRAY, None);
        Ok(Self { size, evolve, fft, resolve, fields, way, slope, out, spectra, rest: 0, light: false, turn: 0, clock: f64::NAN })
    }

    /// Waves of `wind` into the texture `which`, side by side.
    fn raise(&mut self, gl: &GL, which: usize, wind: f64) {
        if self.spectra[which].0 == wind {
            return;
        }
        // The new waves have become the old ones
        if self.spectra[1 - which].0 == wind {
            self.spectra.swap(0, 1);
            return;
        }
        let n = self.size as usize;
        let mut all = vec![0.0f32; n * n * 4 * CASCADES];
        for c in 0..CASCADES {
            let spectrum = waves::spectrum(c, n, wind);
            self.spectra[which].2[c] = waves::steepness(c, n, &spectrum);
            for (j, row) in spectrum.chunks_exact(n * 4).enumerate() {
                let at = (j * CASCADES + c) * n * 4;
                all[at..at + n * 4].copy_from_slice(row);
            }
        }
        gl.active_texture(IN[0]);
        gl.bind_texture(GL::TEXTURE_2D, Some(&self.spectra[which].1));
        let data = Float32Array::from(all.as_slice());
        let _ = gl.tex_image_2d_with_i32_and_i32_and_i32_and_format_and_type_and_opt_array_buffer_view(
            GL::TEXTURE_2D, 0, GL::RGBA32F as i32, (n * CASCADES) as i32, n as i32, 0, GL::RGBA, GL::FLOAT, Some(&data),
        );
        self.spectra[which].0 = wind;
    }

    /// Works out the sea of this moment.
    pub fn update(&mut self, gl: &GL, sim: &FlightSim, vao: &WebGlVertexArrayObject) {
        let sea = &sim.sea;
        let dt = sim.sim_time - self.clock;
        // From high up the waves crawl: every other frame will do
        self.rest = self.rest.saturating_sub(1);
        if dt == 0.0 || self.rest > 0 {
            return;
        }
        self.rest = if sim.altitude_m > 1500.0 { 3 } else if sim.altitude_m > if self.light { 40.0 } else { 300.0 } { 2 } else { 1 };
        let dt = if dt.is_nan() { 0.0 } else { dt.clamp(0.0, 1.0) };
        self.clock = sim.sim_time;
        if sea.wind_share < 1.0 {
            self.raise(gl, 1, sea.wind_was);
        }
        self.raise(gl, 0, sea.wind);

        let input = |i: usize, t: &WebGlTexture| {
            gl.active_texture(IN[i]);
            gl.bind_texture(GL::TEXTURE_2D, Some(t));
        };
        gl.disable(GL::DEPTH_TEST);
        gl.disable(GL::CULL_FACE);
        gl.disable(GL::BLEND);
        gl.bind_vertex_array(Some(vao));
        gl.viewport(0, 0, self.size * CASCADES as i32, self.size);
        // An empty texture would count as incomplete
        input(0, &self.spectra[0].1);
        input(1, &self.spectra[usize::from(sea.wind_share < 1.0)].1);
        gl.use_program(Some(&self.evolve.prog));
        gl.uniform1f(self.evolve.at[0].as_ref(), sea.wind_share as f32);
        gl.uniform1f(self.evolve.at[1].as_ref(), (sim.sim_time / PERIOD_S).rem_euclid(1.0) as f32);
        gl.bind_framebuffer(GL::FRAMEBUFFER, Some(&self.fields[0].fbo));
        gl.draw_arrays(GL::TRIANGLES, 0, 3);

        gl.use_program(Some(&self.fft.prog));
        let mut from = 0;
        for rows in [1, 0] {
            gl.uniform1i(self.fft.at[1].as_ref(), rows);
            let stages = self.size.ilog2() as i32;
            for stage in (0..stages).step_by(2) {
                gl.uniform1i(self.fft.at[0].as_ref(), stage);
                gl.uniform1i(self.fft.at[2].as_ref(), i32::from(stage + 1 < stages));
                input(0, &self.fields[from].tex[0]);
                input(1, &self.fields[from].tex[1]);
                gl.bind_framebuffer(GL::FRAMEBUFFER, Some(&self.fields[1 - from].fbo));
                gl.draw_arrays(GL::TRIANGLES, 0, 3);
                from = 1 - from;
            }
        }

        let (was, now) = (self.turn, 1 - self.turn);
        self.turn = now;
        gl.use_program(Some(&self.resolve.prog));
        input(0, &self.fields[from].tex[0]);
        input(1, &self.fields[from].tex[1]);
        gl.active_texture(IN[2]);
        gl.bind_texture(GL::TEXTURE_2D_ARRAY, Some(&self.slope[was]));
        gl.viewport(0, 0, self.size, self.size);
        // Long waves leave broad patches that last, short ones a sprinkle
        const LASTS_S: [f32; CASCADES] = [5.0, 2.2, 0.8];
        const PART: [f64; CASCADES] = [0.22, 1.0, 0.1];
        let mix = |a: f64, b: f64| a * (1.0 - sea.wind_share) + b * sea.wind_share;
        let white = if sea.wind_share < 1.0 { mix(waves::whitecaps(sea.wind_was), waves::whitecaps(sea.wind)) } else { waves::whitecaps(sea.wind) };
        for c in 0..CASCADES {
            gl.uniform1i(self.resolve.at[0].as_ref(), c as i32);
            let dt = dt as f32;
            // As much water folds as makes the known share of the sea white
            let steep = if sea.wind_share < 1.0 { mix(self.spectra[1].2[c], self.spectra[0].2[c]) } else { self.spectra[0].2[c] };
            let (spread, z) = (CHOP * steep.sqrt(), waves::rare(white * PART[c]));
            gl.uniform4f(self.resolve.at[1].as_ref(), (1.0 - spread * z) as f32, (1.0 - spread * (z + 0.9)) as f32, (-dt / LASTS_S[c]).exp(), (dt * 6.0).min(0.6));
            gl.bind_framebuffer(GL::FRAMEBUFFER, Some(&self.out[c][now]));
            gl.draw_arrays(GL::TRIANGLES, 0, 3);
        }
        gl.bind_framebuffer(GL::FRAMEBUFFER, None);
        gl.bind_texture(GL::TEXTURE_2D_ARRAY, None);
        for (unit, t) in [(WAY_UNIT, &self.way), (SLOPE_UNIT, &self.slope[now])] {
            gl.active_texture(GL::TEXTURE0 + unit as u32);
            gl.bind_texture(GL::TEXTURE_2D_ARRAY, Some(t));
            gl.generate_mipmap(GL::TEXTURE_2D_ARRAY);
        }
        gl.enable(GL::DEPTH_TEST);
        gl.enable(GL::CULL_FACE);
    }

    /// Nothing worked out yet: what the textures hold means nothing.
    pub fn untouched(&self) -> bool {
        self.clock.is_nan()
    }

    /// Where the tiles lie, for `uSeaPlane` and `uSeaAt`: the two axes of each plane with its share in between, and the
    /// place of the origin on each tile.
    pub fn planes(sim: &FlightSim) -> ([f32; 16], [f32; 12]) {
        let sea = &sim.sea;
        let (mut plane, mut at) = ([0.0f32; 16], [0.0f32; 12]);
        plane[15] = sim.gale as f32;
        for (i, (p, share)) in [Some((&sea.now, sea.share)), sea.before.as_ref().map(|b| (b, 1.0 - sea.share))].into_iter().enumerate().filter_map(|(i, p)| p.map(|p| (i, p))) {
            plane[i * 8..i * 8 + 3].copy_from_slice(&p.along.to_f32());
            plane[i * 8 + 3] = share as f32;
            plane[i * 8 + 4..i * 8 + 7].copy_from_slice(&p.right.to_f32());
            plane[i * 8 + 7] = [sea.blows(), sim.gale][i] as f32;
            let (x, z) = p.spot(sim.origin);
            for (c, m) in TILE_M.iter().enumerate() {
                at[(i * CASCADES + c) * 2] = (x / m).rem_euclid(1.0) as f32;
                at[(i * CASCADES + c) * 2 + 1] = (z / m).rem_euclid(1.0) as f32;
            }
        }
        (plane, at)
    }
}
