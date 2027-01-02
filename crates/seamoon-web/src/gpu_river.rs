//! Water that runs: around the eye the shallow water equations are solved on a square of the ground, half a kilometre
//! wide, so that rivers part around boulders, pile up before them and trail foam, and the sea runs up its beaches.
//!
//! The square is a tile that repeats: as the eye moves on, what falls off one side is laid anew on the other. How deep
//! the water stands at rest and which way it runs is known beforehand (`rivers::bed`); only what differs from that is
//! worked out, so that no river ever runs dry or floods.

use js_sys::Float32Array;
use seamoon_core::flight::FlightSim;
use seamoon_core::math::DVec3;
use seamoon_core::rivers::{self, Stone};
use seamoon_core::terrain::R_EARTH;
use web_sys::{WebGl2RenderingContext as GL, WebGlBuffer, WebGlFramebuffer, WebGlProgram, WebGlTexture, WebGlUniformLocation, WebGlVertexArrayObject};

use crate::gl_utils::{bind_ubo_block, link_program, upload_f32_buffer, upload_u16_buffer};
use crate::gpu_sea::{GpuSea, SLOPE_UNIT, WAY_UNIT};
use crate::shaders::{stone_vs, wild_fs, FULLSCREEN_TRI_VS, SEA_TILES_GLSL};

/// Units that nothing else keeps a texture in: ripples, the water as it is drawn, and its state.
pub const RIPPLE_UNIT: i32 = 16;
pub const WATER_UNIT: i32 = 17;
pub const STATE_UNIT: i32 = 18;
const IN: u32 = 19;

/// Metres between the places the ground is asked at.
const COARSE_M: i32 = 8;
/// Highest above the ground that the water is worked out from (m).
const HIGH_M: f64 = 190.0;

/// Ripples as a picture that repeats: slope, height, and the lace of foam.
const RIPPLE_FS: &str = r#"#version 300 es
precision highp float;
in vec2 vUv;
out vec4 fragColor;
float h2(vec2 p) { p = fract(p * vec2(0.1031, 0.1030)); p += dot(p, p.yx + 33.33); return fract((p.x + p.y) * p.x * 7.13 + p.y); }
vec3 vn(vec2 p, float n, float s) {
  vec2 i = floor(p), f = p - i, u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0), du = 30.0 * f * f * (f * (f - 2.0) + 1.0);
  float a = h2(mod(i, n) + s), b = h2(mod(i + vec2(1, 0), n) + s), c = h2(mod(i + vec2(0, 1), n) + s), d = h2(mod(i + 1.0, n) + s);
  return vec3(a + (b - a) * u.x + (c - a) * u.y + (a - b - c + d) * u.x * u.y, du * (vec2(b - a, c - a) + (a - b - c + d) * u.yx));
}
// High along the seams between bubbles
float lace(vec2 uv, float n) {
  vec2 p = uv * n + (vn(uv * 9.0, 9.0, 7.0).yz) * 0.12, i = floor(p), f = p - i;
  float a = 9.0, b = 9.0;
  for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
    vec2 o = vec2(float(x), float(y)), q = mod(i + o, n);
    float d = length(o + vec2(h2(q + 11.0), h2(q + 47.0)) - f);
    if (d < a) { b = a; a = d; } else b = min(b, d);
  }
  return 1.0 - smoothstep(0.0, 0.42, b - a);
}
void main() {
  vec3 sum = vec3(0.0);
  float amp = 0.5, n = 6.0;
  for (int o = 0; o < 5; o++) {
    vec3 v = vn(vUv * n, n, float(o) * 17.0 + 3.0);
    sum += vec3(v.x - 0.5, v.yz * n / 24.0) * amp;
    amp *= 0.56; n *= 2.0;
  }
  float blot = lace(vUv, 13.0) * 0.6 + lace(vUv + 0.37, 29.0) * 0.4;
  fragColor = vec4(sum.yz * 0.5 + 0.5, clamp(sum.x * 0.9 + 0.5, 0.0, 1.0), blot);
}
"#;

const HEAD: &str = r#"#version 300 es
precision highp float;
precision highp int;
uniform highp sampler2D uA;
uniform highp sampler2D uB;
uniform highp sampler2D uC;
uniform vec4 uMid;  // cell in the middle of the square; seconds to go; time
int wrap(int i) { return i & (SIZE - 1); }
ivec2 at(ivec2 i) { return ivec2(wrap(i.x), wrap(i.y)); }
vec4 A(ivec2 i) { return texelFetch(uA, at(i), 0); }
vec4 B(ivec2 i) { return texelFetch(uB, at(i), 0); }
// Cells from the middle
vec2 fromMid(ivec2 i) { return mod(vec2(i) + 0.5 - uMid.xy + float(SIZE / 2), float(SIZE)) - float(SIZE / 2); }
float h21(vec2 p) { p = fract(p * vec2(0.1031, 0.1030)); p += dot(p, p.yx + 33.33); return fract((p.x + p.y) * p.x * 7.13 + p.y); }
float bumps(vec2 p, float n) {
  vec2 i = floor(p), f = p - i;
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(h21(mod(i, n)), h21(mod(i + vec2(1, 0), n)), f.x), mix(h21(mod(i + vec2(0, 1), n)), h21(mod(i + 1.0, n)), f.x), f.y);
}
"#;

/// Depth at rest over the uneven bed, steady current, rapids; then what the steady current piles up by itself.
const BED_FS: &str = r#"
layout(location = 0) out vec4 oBed;
layout(location = 1) out vec4 oPile;
void main() {
  vec2 px = gl_FragCoord.xy, uv = px / float(SIZE);
  float e = 1.0 / float(SIZE);
  vec4 c = texture(uA, uv), l = texture(uA, uv - vec2(e, 0)), r = texture(uA, uv + vec2(e, 0)), d = texture(uA, uv - vec2(0, e)), u = texture(uA, uv + vec2(0, e));
  float white = fract(abs(c.w)), sea = step(1.0, c.w);
  float n = float(SIZE);
  float rough = (bumps(px / 8.0, n / 8.0) - 0.5) * 1.1 + (bumps(px / 4.0, n / 4.0) - 0.5) * 0.55 + (bumps(px / 2.0, n / 2.0) - 0.5) * 0.3;
  oBed = vec4(c.x + rough * mix(0.75, 0.10, sea) * smoothstep(-1.2, 0.3, c.x), c.yz, white);
  float pile = (max(r.x, 0.0) * r.y - max(l.x, 0.0) * l.y + max(u.x, 0.0) * u.z - max(d.x, 0.0) * d.z) * 0.5;
  oPile = vec4(pile, sea, 0.0, 0.0);
}
"#;

/// Boulders pressed into the bed.
const PRESS_VS: &str = r#"#version 300 es
precision highp float;
layout(location = 0) in vec4 aStone; // cell, radius, height above the water
uniform vec2 uShift;
out vec2 vQ;
out vec2 vHigh;
void main() {
  vQ = vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2.0 - 1.0;
  float reach = aStone.z * 1.25 + 1.0;
  vHigh = vec2(aStone.w, reach / aStone.z);
  gl_Position = vec4((aStone.xy + uShift + vQ * reach) / float(SIZE) * 2.0 - 1.0, 0.0, 1.0);
}
"#;
const PRESS_FS: &str = r#"#version 300 es
precision highp float;
in vec2 vQ;
in vec2 vHigh;
layout(location = 0) out vec4 oBed;
layout(location = 1) out vec4 oPile;
void main() {
  float r = length(vQ) * vHigh.y;
  oBed = vec4(-(vHigh.x + 2.6) * smoothstep(1.02, 0.45, r), 0.0, 0.0, 0.0);
  oPile = vec4(0.0);
}
"#;

/// The current: carried along by itself, pushed from high water to low, and drawn to its steady course.
const RUN_FS: &str = r#"
out vec4 fragColor;
float surface(vec4 s, vec4 b) { return max(s.x, 0.0) - b.x; }
void main() {
  ivec2 i = ivec2(gl_FragCoord.xy), X = ivec2(1, 0), Z = ivec2(0, 1);
  float dt = uMid.z;
  vec4 c = A(i), r = A(i + X), t = A(i + Z), bc = B(i), br = B(i + X), bt = B(i + Z);
  vec2 here = vec2(c.y + A(i - X).y, c.z + A(i - Z).z) * 0.5;
  float n = float(SIZE);
  // Where the water at each side of the cell comes from
  vec2 onX = vec2(c.y, 0.25 * (c.z + r.z + A(i - Z).z + A(i + X - Z).z)), onZ = vec2(0.25 * (c.y + t.y + A(i - X).y + A(i - X + Z).y), c.z);
  vec2 uv = gl_FragCoord.xy / n;
  float vx = texture(uA, uv - onX * dt / n).y, vz = texture(uA, uv - onZ * dt / n).z;
  float foam = texture(uA, uv - here * dt / n).w;
  float ec = surface(c, bc), er = surface(r, br), et = surface(t, bt);
  vx -= 9.81 * dt * (er - ec);
  vz -= 9.81 * dt * (et - ec);
  // Gusts of current, that wander down the river and set its eddies going
  vec2 q = vec2(i) - bc.yz * uMid.w;
  float g1 = bumps(q / 16.0, n / 16.0) - 0.5, g2 = bumps(q / 8.0 + 5.0, n / 8.0) - 0.5, g3 = bumps(q / 8.0 + 11.0, n / 8.0) - 0.5;
  float fast = length(bc.yz);
  vec2 want = bc.yz * (1.0 + 0.9 * g1) + vec2(g2, g3) * fast * 0.9;
  float hold = (0.12 + 0.30 * bc.w) * dt;
  vx += (want.x - vx) * hold;
  vz += (want.y - vz) * hold;
  float hx = max(c.x, r.x), hz = max(c.x, t.x);
  vx /= 1.0 + dt * 0.012 * abs(vx) / max(hx, 0.04);
  vz /= 1.0 + dt * 0.012 * abs(vz) / max(hz, 0.04);
  // No water flows out of dry ground, nor up a bank
  const float DRY = 0.012;
  if ((c.x <= DRY && (r.x <= DRY || ec >= er)) || (r.x <= DRY && er >= ec)) vx = 0.0;
  if ((c.x <= DRY && (t.x <= DRY || ec >= et)) || (t.x <= DRY && et >= ec)) vz = 0.0;
  float most = 0.42 / dt;
  fragColor = vec4(c.x, clamp(vx, -most, most), clamp(vz, -most, most), foam);
}
"#;

/// How much water each cell has now, and its foam.
const FILL_FS: &str = r#"
uniform vec3 uAxisX;
uniform vec3 uAxisZ;
uniform vec4 uAt;
out vec4 fragColor;
void main() {
  ivec2 i = ivec2(gl_FragCoord.xy), X = ivec2(1, 0), Z = ivec2(0, 1);
  float dt = uMid.z;
  vec4 c = A(i), l = A(i - X), r = A(i + X), d = A(i - Z), t = A(i + Z), b = B(i), p = texelFetch(uC, i, 0);
  if (dt < 0.0) { fragColor = vec4(max(b.x, 0.0), b.yz, b.w * 0.4); return; }
  float out_ = c.y * (c.y > 0.0 ? c.x : r.x), in_ = l.y * (l.y > 0.0 ? l.x : c.x);
  float up = c.z * (c.z > 0.0 ? c.x : t.x), dn = d.z * (d.z > 0.0 ? d.x : c.x);
  float h = c.x - dt * (out_ - in_ + up - dn - p.x);
  float eta = h - b.x;
  if (h > 0.02) {
    h -= eta * dt * mix(0.22, 0.03, p.y);
#ifdef SEA_TILES
    // Out where it is deep the waves of the open sea come in
    float open = p.y * smoothstep(1.6, 3.6, b.x);
    if (open > 0.0) {
      vec2 cell = uMid.xy + fromMid(i) - uAt.xy;
      vec3 q = uAxisX * cell.x + uAxisZ * cell.y;
      vec3 grown = seaGrown(b.x, 0.0);
      float lift = 0.0;
      for (int k = 0; k < 2; k++) {
        float share = uSeaPlane[k * 2].w;
        if (share > 0.0) lift += share * (textureLod(uSeaWay, seaSpot(k, 0, q), 0.0).y * grown.x + textureLod(uSeaWay, seaSpot(k, 1, q), 2.0).y * grown.y);
      }
      // The swell turns towards the shore as it feels the bottom: its crests follow the lines of equal depth
      vec2 px = vec2(i);
      float n = float(SIZE), set = bumps(px / 64.0, n / 64.0) * 7.0 + bumps(px / 16.0, n / 16.0) * 0.9, wind = uSeaPlane[1].w;
      float ph = uMid.w * 0.73631 + sqrt(b.x) * 5.0 + set, tall = min(0.05 * wind, 0.75) * (0.55 + 0.9 * bumps(px / 32.0 + 3.0, n / 32.0));
      lift = lift * 0.9 + tall * (exp(1.6 * (sin(ph) - 1.0)) * 2.0 - 0.75);
      h += (lift - (h - b.x)) * min(dt * 3.0 * open, 1.0);
    }
#endif
  }
  h = max(h, 0.0);
  vec2 v = vec2(c.y + l.y, c.z + d.z) * 0.5;
  float speed = length(v);
  // Foam: where water runs together, where it is faster than its own waves, and all along the rapids
  float meet = -((c.y - l.y) + (c.z - d.z));
  float shear = abs((t.y - d.y) - (r.z - l.z)) * 0.5;
  float shoot = speed / sqrt(9.81 * max(h, 0.05));
  float made = max(meet - mix(0.30, 0.16, p.y), 0.0) * mix(2.4, 7.0, p.y) + max(shear - 0.65, 0.0) * 0.9 + smoothstep(0.95, 1.7, shoot) * smoothstep(0.8, 2.2, speed) * 0.7
    + b.w * max(bumps(vec2(i) / 4.0 + uMid.w * 0.7, float(SIZE / 4)) - 0.56, 0.0) * 3.0;
  float foam = min(c.w * exp(-dt / mix(1.5, 4.2, p.y)) + made * dt * smoothstep(0.02, 0.12, h), 0.95);
  // Beyond the edge it lies as it does at rest
  vec2 m = abs(fromMid(i));
  if (max(m.x, m.y) > float(SIZE / 2) - 14.0) { h = max(b.x, 0.0); fragColor = vec4(h, b.yz, b.w * 0.4); return; }
  fragColor = vec4(h, c.yz, foam);
}
"#;

/// The surface as it is drawn: slope, foam, depth; then how high it stands above rest, and the current.
const SHOW_FS: &str = r#"
layout(location = 0) out vec4 oWater;
layout(location = 1) out vec4 oLift;
const float WET = 0.02;
float top(ivec2 i, float mine) { vec4 s = A(i); return s.x > WET ? s.x - B(i).x : mine; }
void main() {
  ivec2 i = ivec2(gl_FragCoord.xy), X = ivec2(1, 0), Z = ivec2(0, 1);
  vec4 c = A(i);
  float e = c.x - B(i).x;
  if (c.x <= WET) {
    // The surface goes on into the bank
    vec2 sum = vec2(-0.3, 1.0) * 0.05;
    if (B(i).x > -2.5) for (int far = 1; far < 8 && sum.y < 1.0; far += far) {
      for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
        ivec2 o = i + ivec2(x, y) * far;
        vec4 s = A(o);
        if (s.x > WET) sum += vec2(s.x - B(o).x, 1.0);
      }
    }
    e = min(sum.x / sum.y, e - 0.05);
  }
  vec2 g = c.x > WET ? 0.5 * vec2(top(i + X, e) - top(i - X, e), top(i + Z, e) - top(i - Z, e)) : vec2(0.0);
  oWater = vec4(g, c.w, c.x);
  oLift = vec4(e, c.yz, texelFetch(uC, i, 0).y);
}
"#;

struct Pass {
    prog: WebGlProgram,
    mid: Option<WebGlUniformLocation>,
}

fn pass(gl: &GL, size: i32, body: &str, name: &str) -> Result<Pass, String> {
    let src = format!("{HEAD}{body}").replacen("precision highp int;\n", &format!("precision highp int;\nconst int SIZE = {size};\n"), 1);
    let prog = link_program(gl, FULLSCREEN_TRI_VS, &src, name)?;
    gl.use_program(Some(&prog));
    for (i, u) in ["uA", "uB", "uC"].iter().enumerate() {
        gl.uniform1i(gl.get_uniform_location(&prog, u).as_ref(), IN as i32 + i as i32);
    }
    Ok(Pass { mid: gl.get_uniform_location(&prog, "uMid"), prog })
}

fn texture(gl: &GL, format: u32, size: i32, mips: bool) -> Result<WebGlTexture, String> {
    let t = gl.create_texture().ok_or("river texture failed")?;
    gl.active_texture(GL::TEXTURE0 + IN);
    gl.bind_texture(GL::TEXTURE_2D, Some(&t));
    gl.tex_storage_2d(GL::TEXTURE_2D, if mips { size.ilog2() as i32 + 1 } else { 1 }, format, size, size);
    for (k, v) in [
        (GL::TEXTURE_MIN_FILTER, if mips { GL::LINEAR_MIPMAP_LINEAR } else { GL::LINEAR }), (GL::TEXTURE_MAG_FILTER, GL::LINEAR),
        (GL::TEXTURE_WRAP_S, GL::REPEAT), (GL::TEXTURE_WRAP_T, GL::REPEAT),
    ] {
        gl.tex_parameteri(GL::TEXTURE_2D, k, v as i32);
    }
    Ok(t)
}

fn target(gl: &GL, tex: &[&WebGlTexture]) -> Result<WebGlFramebuffer, String> {
    let f = gl.create_framebuffer().ok_or("river framebuffer failed")?;
    gl.bind_framebuffer(GL::FRAMEBUFFER, Some(&f));
    let points = [GL::COLOR_ATTACHMENT0, GL::COLOR_ATTACHMENT1];
    for (t, p) in tex.iter().zip(points) {
        gl.framebuffer_texture_2d(GL::FRAMEBUFFER, p, GL::TEXTURE_2D, Some(t), 0);
    }
    gl.draw_buffers(&points[..tex.len()].iter().map(|&p| wasm_bindgen::JsValue::from(p)).collect::<js_sys::Array>());
    let ok = gl.check_framebuffer_status(GL::FRAMEBUFFER) == GL::FRAMEBUFFER_COMPLETE;
    gl.bind_framebuffer(GL::FRAMEBUFFER, None);
    if ok { Ok(f) } else { Err("river framebuffer incomplete".into()) }
}

/// Square of ground that the tile is laid on.
struct Frame {
    at: DVec3,
    x: DVec3,
    z: DVec3,
}

impl Frame {
    fn new(d: DVec3) -> Self {
        let (x, z) = seamoon_core::settlement::hub_frame(d);
        Self { at: d, x, z }
    }

    /// Metres on it (one to a cell).
    fn spot(&self, p: DVec3) -> (f64, f64) {
        let q = p.sub(self.at.scale(R_EARTH));
        (q.dot(self.x), q.dot(self.z))
    }

    fn dir(&self, x: f64, z: f64) -> DVec3 {
        self.at.add(self.x.scale(x / R_EARTH)).add(self.z.scale(z / R_EARTH)).normalize()
    }
}

struct Simulation {
    size: i32,
    bed: Pass,
    run: Pass,
    fill: Pass,
    fill_axes: [Option<WebGlUniformLocation>; 5],
    show: Pass,
    press: WebGlProgram,
    press_shift: Option<WebGlUniformLocation>,
    press_vao: WebGlVertexArrayObject,
    press_vbo: WebGlBuffer,
    coarse_tex: WebGlTexture,
    bed_tex: [WebGlTexture; 2],
    bed_fbo: WebGlFramebuffer,
    state: [(WebGlTexture, WebGlFramebuffer); 2],
    shown: [WebGlTexture; 2],
    show_fbo: WebGlFramebuffer,
    turn: usize,
    frame: Frame,
    /// Ground asked for: which place each coarse cell holds, and what is there.
    known: Vec<Option<(i32, i32)>>,
    data: Vec<f32>,
    /// Coarse cells of the square, nearest first.
    order: Vec<(i32, i32)>,
    clock: f64,
    fresh: bool,
}

pub struct GpuRiver {
    sim: Option<Simulation>,
    /// Turned off to compare, and for weak cards.
    pub plain: bool,
    /// How far the square is shown, 0..1.
    on: f32,
    wet: bool,
    mid: (f64, f64),
    stone_prog: WebGlProgram,
    stone_vao: WebGlVertexArrayObject,
    stone_vbo: WebGlBuffer,
    stone_count: i32,
    stone_index: i32,
    stones: Vec<Stone>,
    stones_at: DVec3,
    /// For the next place, a little in every frame.
    search: Option<rivers::StoneSearch>,
    /// What the boulders are measured from.
    base: DVec3,
    u_base: Option<WebGlUniformLocation>,
}

impl GpuRiver {
    /// `size`: cells along the edge, a power of two; None if the card cannot work it out.
    pub fn new(gl: &GL, size: Option<i32>, sea: bool, vao: &WebGlVertexArrayObject) -> Result<Self, String> {
        // Ripples
        let ripple = texture(gl, GL::RGBA8, 256, true)?;
        let fbo = target(gl, &[&ripple])?;
        let prog = link_program(gl, FULLSCREEN_TRI_VS, RIPPLE_FS, "ripples")?;
        gl.disable(GL::DEPTH_TEST);
        gl.disable(GL::CULL_FACE);
        gl.disable(GL::BLEND);
        gl.bind_framebuffer(GL::FRAMEBUFFER, Some(&fbo));
        gl.viewport(0, 0, 256, 256);
        gl.use_program(Some(&prog));
        gl.bind_vertex_array(Some(vao));
        gl.draw_arrays(GL::TRIANGLES, 0, 3);
        gl.bind_framebuffer(GL::FRAMEBUFFER, None);
        gl.delete_framebuffer(Some(&fbo));
        gl.active_texture(GL::TEXTURE0 + RIPPLE_UNIT as u32);
        gl.bind_texture(GL::TEXTURE_2D, Some(&ripple));
        gl.generate_mipmap(GL::TEXTURE_2D);
        if gl.get_extension("EXT_texture_filter_anisotropic").ok().flatten().is_some() {
            gl.tex_parameteri(GL::TEXTURE_2D, 0x84FE, 4);
        }

        let sim = match size {
            Some(n) => match Simulation::new(gl, n, sea) {
                Ok(s) => Some(s),
                Err(e) => {
                    web_sys::console::warn_1(&format!("running water: {e}").into());
                    None
                }
            },
            None => None,
        };
        for unit in [WATER_UNIT, STATE_UNIT] {
            gl.active_texture(GL::TEXTURE0 + unit as u32);
            gl.bind_texture(GL::TEXTURE_2D, Some(sim.as_ref().map_or(&ripple, |s| if unit == WATER_UNIT { &s.shown[0] } else { &s.shown[1] })));
        }

        let stone_prog = link_program(gl, &stone_vs(), &wild_fs(), "river_stones")?;
        let stone_vao = gl.create_vertex_array().ok_or("stones vao")?;
        let [mesh, ibo, stone_vbo] = [(); 3].map(|_| gl.create_buffer());
        let (mesh, ibo, stone_vbo) = (mesh.ok_or("stones")?, ibo.ok_or("stones")?, stone_vbo.ok_or("stones")?);
        let (v, idx) = ball(3);
        gl.bind_vertex_array(Some(&stone_vao));
        upload_f32_buffer(gl, GL::ARRAY_BUFFER, &mesh, &v, GL::STATIC_DRAW);
        upload_u16_buffer(gl, GL::ELEMENT_ARRAY_BUFFER, &ibo, &idx, GL::STATIC_DRAW);
        gl.enable_vertex_attrib_array(0);
        gl.vertex_attrib_pointer_with_i32(0, 3, GL::FLOAT, false, 12, 0);
        gl.bind_buffer(GL::ARRAY_BUFFER, Some(&stone_vbo));
        for loc in 1..3 {
            gl.enable_vertex_attrib_array(loc);
            gl.vertex_attrib_pointer_with_i32(loc, 4, GL::FLOAT, false, 32, (loc as i32 - 1) * 16);
            gl.vertex_attrib_divisor(loc, 1);
        }
        gl.bind_vertex_array(None);
        Ok(Self {
            sim, plain: false, on: 0.0, wet: false, mid: (0.0, 0.0), u_base: gl.get_uniform_location(&stone_prog, "uBase"), stone_prog, stone_vao, stone_vbo,
            stone_count: 0, stone_index: idx.len() as i32, stones: Vec::new(), stones_at: DVec3::ZERO, search: None, base: DVec3::ZERO,
        })
    }

    pub fn stone_program(&self) -> &WebGlProgram { &self.stone_prog }

    /// Works out the water of this moment.
    pub fn update(&mut self, gl: &GL, sim: &FlightSim, sea: Option<&GpuSea>, vao: &WebGlVertexArrayObject, dt: f32) {
        let d = sim.cam_abs.normalize();
        let near = !sim.on_moon && sim.agl_m < HIGH_M * 1.6 && sim.altitude_m < 6000.0 && seamoon_core::settlement::known_around(d);
        let mut again = false;
        if near && (self.search.is_some() || self.stones_at.dist(d) * R_EARTH > 60.0) {
            let search = self.search.get_or_insert_with(|| rivers::StoneSearch::new(d, 330.0));
            let until = js_sys::Date::now() + 2.0;
            let mut done = false;
            while !done && js_sys::Date::now() < until {
                done = (0..16).any(|_| search.step());
            }
            if let Some(s) = self.search.take_if(|_| done) {
                (self.stones_at, self.stones, again) = (s.around, s.found, true);
                self.lay_stones(gl, s.around);
            }
        } else if !near && (!self.stones.is_empty() || self.search.is_some()) {
            self.stones.clear();
            self.search = None;
            self.stone_count = 0;
            self.stones_at = DVec3::ZERO;
        }
        let Some(s) = &mut self.sim else { return };
        let ready = near && !self.plain && s.look_around(gl, d, &self.stones, again, vao);
        self.wet = near && s.wet();
        let want = ready && self.wet && sim.agl_m < HIGH_M && !self.plain;
        self.on = (self.on + if want { dt * 1.5 } else { -dt * 3.0 }).clamp(0.0, 1.0);
        if want || self.on > 0.0 {
            self.mid = s.step(gl, sim, sea, vao, d);
        } else {
            s.fresh = true;
            s.clock = sim.sim_time;
        }
    }

    fn lay_stones(&mut self, gl: &GL, d: DVec3) {
        self.base = d.scale(R_EARTH);
        let all: Vec<f32> = self.stones.iter().flat_map(|s| {
            let p = s.at.sub(self.base).to_f32();
            [p[0], p[1], p[2], s.radius, s.out, s.turn, s.hue, 0.0]
        }).collect();
        self.stone_count = self.stones.len() as i32;
        upload_f32_buffer(gl, GL::ARRAY_BUFFER, &self.stone_vbo, &all, GL::DYNAMIC_DRAW);
    }

    pub fn draw_stones(&self, gl: &GL, sim: &FlightSim) -> usize {
        if self.stone_count == 0 {
            return 0;
        }
        gl.use_program(Some(&self.stone_prog));
        let r = self.base.sub(sim.origin).to_f32();
        gl.uniform3f(self.u_base.as_ref(), r[0], r[1], r[2]);
        gl.bind_vertex_array(Some(&self.stone_vao));
        gl.draw_elements_instanced_with_i32(GL::TRIANGLES, self.stone_index, GL::UNSIGNED_SHORT, 0, self.stone_count);
        1
    }

    /// For `uPatch`: axes with the place of the origin on the tile, then the middle of the square, how far it is shown,
    /// and how far it reaches.
    pub fn patch(&self, sim: &FlightSim) -> [f32; 12] {
        let mut out = [0.0; 12];
        let Some(s) = &self.sim else { return out };
        let (x, z) = s.frame.spot(sim.origin);
        out[..3].copy_from_slice(&s.frame.x.to_f32());
        out[3] = (x / s.size as f64).rem_euclid(1.0) as f32;
        out[4..7].copy_from_slice(&s.frame.z.to_f32());
        out[7] = (z / s.size as f64).rem_euclid(1.0) as f32;
        out[8] = (self.mid.0 - x) as f32;
        out[9] = (self.mid.1 - z) as f32;
        out[10] = self.on * self.on * (3.0 - 2.0 * self.on);
        out[11] = s.size as f32;
        out
    }

}

impl Simulation {
    fn new(gl: &GL, size: i32, sea: bool) -> Result<Self, String> {
        let bed = pass(gl, size, BED_FS, "river_bed")?;
        let run = pass(gl, size, RUN_FS, "river_run")?;
        let fill_src = if sea { format!("#define SEA_TILES\n{SEA_TILES_GLSL}\n{FILL_FS}") } else { FILL_FS.to_string() };
        let fill = pass(gl, size, &fill_src, "river_fill")?;
        gl.uniform1i(gl.get_uniform_location(&fill.prog, "uSeaWay").as_ref(), WAY_UNIT);
        gl.uniform1i(gl.get_uniform_location(&fill.prog, "uSeaSlope").as_ref(), SLOPE_UNIT);
        let fill_axes = ["uAxisX", "uAxisZ", "uAt", "uSeaPlane", "uSeaAt"].map(|n| gl.get_uniform_location(&fill.prog, n));
        let show = pass(gl, size, SHOW_FS, "river_show")?;
        let press = link_program(gl, &PRESS_VS.replacen("precision highp float;\n", &format!("precision highp float;\nconst int SIZE = {size};\n"), 1), PRESS_FS, "river_press")?;
        let press_vao = gl.create_vertex_array().ok_or("press vao")?;
        let press_vbo = gl.create_buffer().ok_or("press vbo")?;
        gl.bind_vertex_array(Some(&press_vao));
        gl.bind_buffer(GL::ARRAY_BUFFER, Some(&press_vbo));
        gl.enable_vertex_attrib_array(0);
        gl.vertex_attrib_pointer_with_i32(0, 4, GL::FLOAT, false, 16, 0);
        gl.vertex_attrib_divisor(0, 1);
        gl.bind_vertex_array(None);

        let n = size / COARSE_M;
        let coarse_tex = texture(gl, GL::RGBA16F, n, false)?;
        let bed_tex = [texture(gl, GL::RGBA16F, size, false)?, texture(gl, GL::RGBA16F, size, false)?];
        let bed_fbo = target(gl, &[&bed_tex[0], &bed_tex[1]])?;
        let mut state = || -> Result<(WebGlTexture, WebGlFramebuffer), String> {
            let t = texture(gl, GL::RGBA16F, size, false)?;
            let f = target(gl, &[&t])?;
            Ok((t, f))
        };
        let state = [state()?, state()?];
        let shown = [texture(gl, GL::RGBA16F, size, true)?, texture(gl, GL::RGBA16F, size, false)?];
        let show_fbo = target(gl, &[&shown[0], &shown[1]])?;
        let mut order: Vec<(i32, i32)> = (-n / 2..n / 2).flat_map(|a| (-n / 2..n / 2).map(move |b| (a, b))).collect();
        order.sort_by_key(|&(a, b)| (2 * a + 1).pow(2) + (2 * b + 1).pow(2));
        Ok(Self {
            size, bed, run, fill, fill_axes, show, press_shift: gl.get_uniform_location(&press, "uShift"), press, press_vao, press_vbo,
            coarse_tex, bed_tex, bed_fbo, state, shown, show_fbo, turn: 0, frame: Frame::new(DVec3::Y),
            known: vec![None; (n * n) as usize], data: vec![0.0; (n * n * 4) as usize], order, clock: 0.0, fresh: true,
        })
    }

    fn mid_cell(&self, d: DVec3) -> (i32, i32) {
        let (x, z) = self.frame.spot(d.scale(R_EARTH));
        ((x / COARSE_M as f64).floor() as i32, (z / COARSE_M as f64).floor() as i32)
    }

    /// Asks for the ground of the square, some of it each frame. True once all that is shown is known.
    fn look_around(&mut self, gl: &GL, d: DVec3, stones: &[Stone], again: bool, vao: &WebGlVertexArrayObject) -> bool {
        if self.frame.at.dist(d) * R_EARTH > 12_000.0 {
            self.frame = Frame::new(d);
            self.known.fill(None);
            self.fresh = true;
        }
        let n = self.size / COARSE_M;
        let mid = self.mid_cell(d);
        let (mut budget, mut missing, mut news) = (if self.fresh { 260 } else { 90 }, false, again);
        for i in 0..self.order.len() {
            let (a, b) = self.order[i];
            let c = (mid.0 + a, mid.1 + b);
            let slot = (c.1.rem_euclid(n) * n + c.0.rem_euclid(n)) as usize;
            if self.known[slot] == Some(c) {
                continue;
            }
            if budget == 0 {
                // The rim is out of sight
                missing = a * a + b * b < (n / 2 - 3).pow(2);
                break;
            }
            budget -= 1;
            let p = rivers::bed(self.frame.dir((c.0 as f64 + 0.5) * COARSE_M as f64, (c.1 as f64 + 0.5) * COARSE_M as f64));
            self.known[slot] = Some(c);
            self.data[slot * 4..slot * 4 + 4].copy_from_slice(&[
                p.deep, p.way.dot(self.frame.x) as f32, p.way.dot(self.frame.z) as f32, p.white.min(0.99) + if p.sea > 0.5 { 1.0 } else { 0.0 },
            ]);
            news = true;
        }
        if news {
            gl.active_texture(GL::TEXTURE0 + IN);
            gl.bind_texture(GL::TEXTURE_2D, Some(&self.coarse_tex));
            let data = Float32Array::from(self.data.as_slice());
            let _ = gl.tex_sub_image_2d_with_i32_and_i32_and_u32_and_type_and_opt_array_buffer_view(GL::TEXTURE_2D, 0, 0, 0, n, n, GL::RGBA, GL::FLOAT, Some(&data));
            if !missing {
                self.lay_bed(gl, stones, vao);
            }
        }
        !missing
    }

    /// Is there any water worth the trouble?
    fn wet(&self) -> bool {
        self.data.chunks_exact(4).filter(|c| c[0] > 0.1 && (c[0] < 3.5 || c[3] < 1.0)).count() > 6
    }

    fn lay_bed(&self, gl: &GL, stones: &[Stone], vao: &WebGlVertexArrayObject) {
        gl.disable(GL::DEPTH_TEST);
        gl.disable(GL::CULL_FACE);
        gl.disable(GL::BLEND);
        gl.bind_framebuffer(GL::FRAMEBUFFER, Some(&self.bed_fbo));
        gl.viewport(0, 0, self.size, self.size);
        gl.use_program(Some(&self.bed.prog));
        gl.bind_vertex_array(Some(vao));
        gl.draw_arrays(GL::TRIANGLES, 0, 3);
        if !stones.is_empty() {
            let n = self.size as f64;
            let all: Vec<f32> = stones.iter().flat_map(|s| {
                let (x, z) = self.frame.spot(s.at);
                [x.rem_euclid(n) as f32, z.rem_euclid(n) as f32, s.radius, s.out]
            }).collect();
            gl.use_program(Some(&self.press));
            gl.bind_vertex_array(Some(&self.press_vao));
            upload_f32_buffer(gl, GL::ARRAY_BUFFER, &self.press_vbo, &all, GL::DYNAMIC_DRAW);
            gl.enable(GL::BLEND);
            gl.blend_func(GL::ONE, GL::ONE);
            // Those on the seam show on both sides of it
            for (x, z) in [(0.0, 0.0), (-n, 0.0), (0.0, -n), (-n, -n)] {
                gl.uniform2f(self.press_shift.as_ref(), x as f32, z as f32);
                gl.draw_arrays_instanced(GL::TRIANGLE_STRIP, 0, 4, stones.len() as i32);
            }
            gl.disable(GL::BLEND);
        }
        gl.bind_framebuffer(GL::FRAMEBUFFER, None);
        gl.enable(GL::DEPTH_TEST);
        gl.enable(GL::CULL_FACE);
    }

    /// Runs the water up to now. Returns the middle of the square.
    fn step(&mut self, gl: &GL, sim: &FlightSim, sea: Option<&GpuSea>, vao: &WebGlVertexArrayObject, d: DVec3) -> (f64, f64) {
        let c = self.mid_cell(d);
        let mid = ((c.0 * COARSE_M) as f64, (c.1 * COARSE_M) as f64);
        let dt = (sim.sim_time - self.clock).clamp(0.0, 0.1);
        self.clock = sim.sim_time;
        if dt == 0.0 && !self.fresh {
            return mid;
        }
        let n = self.size as f64;
        let steps = if self.fresh { 90 } else { (dt / 0.021).ceil().max(1.0) as i32 };
        let one = if self.fresh { 0.02 } else { (dt / steps as f64) as f32 };
        let (mx, mz) = (mid.0.rem_euclid(n) as f32, mid.1.rem_euclid(n) as f32);
        // Whole turns of the gusts would show; a long while without one will do
        let time = (sim.sim_time.rem_euclid(4096.0)) as f32;

        gl.disable(GL::DEPTH_TEST);
        gl.disable(GL::CULL_FACE);
        gl.disable(GL::BLEND);
        gl.bind_vertex_array(Some(vao));
        gl.viewport(0, 0, self.size, self.size);
        for (i, t) in self.bed_tex.iter().enumerate() {
            gl.active_texture(GL::TEXTURE0 + IN + 1 + i as u32);
            gl.bind_texture(GL::TEXTURE_2D, Some(t));
        }
        gl.use_program(Some(&self.fill.prog));
        let (x, z) = self.frame.spot(sim.origin);
        let [ax, az, at, plane, tile] = &self.fill_axes;
        let (ex, ez) = (self.frame.x.to_f32(), self.frame.z.to_f32());
        gl.uniform3f(ax.as_ref(), ex[0], ex[1], ex[2]);
        gl.uniform3f(az.as_ref(), ez[0], ez[1], ez[2]);
        gl.uniform4f(at.as_ref(), (x - mid.0) as f32 + mx, (z - mid.1) as f32 + mz, 0.0, 0.0);
        if sea.is_some() {
            let (p, a) = GpuSea::planes(sim);
            gl.uniform4fv_with_f32_array(plane.as_ref(), &p);
            gl.uniform2fv_with_f32_array(tile.as_ref(), &a);
        }
        gl.active_texture(GL::TEXTURE0 + IN);
        if self.fresh {
            self.fresh = false;
            gl.uniform4f(self.fill.mid.as_ref(), mx, mz, -1.0, time);
            gl.bind_texture(GL::TEXTURE_2D, Some(&self.state[1 - self.turn].0));
            gl.bind_framebuffer(GL::FRAMEBUFFER, Some(&self.state[self.turn].1));
            gl.draw_arrays(GL::TRIANGLES, 0, 3);
        }
        for k in 0..steps {
            let t = time - one * (steps - 1 - k) as f32;
            for p in [&self.run, &self.fill] {
                gl.use_program(Some(&p.prog));
                gl.uniform4f(p.mid.as_ref(), mx, mz, one, t);
                gl.bind_texture(GL::TEXTURE_2D, Some(&self.state[self.turn].0));
                self.turn = 1 - self.turn;
                gl.bind_framebuffer(GL::FRAMEBUFFER, Some(&self.state[self.turn].1));
                gl.draw_arrays(GL::TRIANGLES, 0, 3);
            }
        }
        gl.use_program(Some(&self.show.prog));
        gl.bind_texture(GL::TEXTURE_2D, Some(&self.state[self.turn].0));
        gl.bind_framebuffer(GL::FRAMEBUFFER, Some(&self.show_fbo));
        gl.draw_arrays(GL::TRIANGLES, 0, 3);
        gl.bind_framebuffer(GL::FRAMEBUFFER, None);
        gl.bind_texture(GL::TEXTURE_2D, None);
        gl.active_texture(GL::TEXTURE0 + STATE_UNIT as u32);
        gl.bind_texture(GL::TEXTURE_2D, Some(&self.shown[1]));
        gl.active_texture(GL::TEXTURE0 + WATER_UNIT as u32);
        gl.bind_texture(GL::TEXTURE_2D, Some(&self.shown[0]));
        gl.generate_mipmap(GL::TEXTURE_2D);
        gl.enable(GL::DEPTH_TEST);
        gl.enable(GL::CULL_FACE);
        mid
    }
}

/// A round stone to be dented in the shader: places on a unit ball.
fn ball(fine: usize) -> (Vec<f32>, Vec<u16>) {
    let t = (1.0 + 5f64.sqrt()) / 2.0;
    let mut v: Vec<DVec3> = [
        (-1.0, t, 0.0), (1.0, t, 0.0), (-1.0, -t, 0.0), (1.0, -t, 0.0), (0.0, -1.0, t), (0.0, 1.0, t),
        (0.0, -1.0, -t), (0.0, 1.0, -t), (t, 0.0, -1.0), (t, 0.0, 1.0), (-t, 0.0, -1.0), (-t, 0.0, 1.0),
    ].iter().map(|p| DVec3::new(p.0, p.1, p.2).normalize()).collect();
    let mut f: Vec<[usize; 3]> = vec![
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ];
    for _ in 1..fine {
        let mut mids = seamoon_core::quick::HashMap::default();
        let mut next = Vec::new();
        for [a, b, c] in f {
            let mut mid = |p: usize, q: usize| *mids.entry((p.min(q), p.max(q))).or_insert_with(|| { v.push(v[p].add(v[q]).normalize()); v.len() - 1 });
            let (x, y, z) = (mid(a, b), mid(b, c), mid(c, a));
            next.extend([[a, x, z], [b, y, x], [c, z, y], [x, y, z]]);
        }
        f = next;
    }
    (v.iter().flat_map(|p| p.to_f32()).collect(), f.iter().flatten().map(|&i| i as u16).collect())
}

/// Samplers and blocks of a program that draws water.
pub fn set_samplers(gl: &GL, prog: &WebGlProgram) {
    gl.use_program(Some(prog));
    for (name, unit) in [("uRipple", RIPPLE_UNIT), ("uPatchWater", WATER_UNIT), ("uPatchState", STATE_UNIT)] {
        if let Some(l) = gl.get_uniform_location(prog, name) {
            gl.uniform1i(Some(&l), unit);
        }
    }
}

/// Blocks of the boulders' program.
pub fn bind_blocks(gl: &GL, prog: &WebGlProgram) {
    for (name, slot) in [("FrameUBO", 0), ("ShadowUBO", 1), ("CityLightUBO", 2)] {
        bind_ubo_block(gl, prog, name, slot);
    }
}
