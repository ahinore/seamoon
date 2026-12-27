//! Trees near the eye as splats, where the renderer runs on WebGPU (`web/gpu/forest.ts`). This side decides which plants
//! are drawn, asks the workers for their models, and lights what comes back.

use seamoon_core::math::DVec3;
use seamoon_core::scatter::INSTANCE_STRIDE_FLOATS;
use seamoon_core::sway;
use seamoon_core::tiles::TileKey;
use seamoon_core::tree_growth::{ASPECT, VARIANTS};
use seamoon_core::trees::{LOOK, SHAPES};
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;
use web_sys::{WebGl2RenderingContext as GL, WebGlProgram, WebGlTexture, WebGlUniformLocation, WebGlVertexArrayObject};

use crate::gl_utils::{bind_ubo_block, link_program};
use crate::gpu_scatter::GpuScatterSystem;
use crate::grass::{GpuGrassField, PATCH, PATCH_BAND};
use crate::gpu_trees::Trees;
use seamoon_core::splats::{PHOTO, PHOTO_ELEVATIONS_DEG, PHOTO_SIDES};
use crate::gpu_wild::{Wild, SHRUBS, SPLATTED};
use seamoon_core::splat_things::{KINDS, THINGS};
use seamoon_core::wild_mesh::Flora;
use seamoon_core::wild::WILD_STRIDE;
use crate::shadows::{LeafBox, LEAF_SIZE};
use crate::jobs::{splats, JobKind, JobQueue};

#[wasm_bindgen]
extern "C" {
    /// What `GpuGl` can do beyond WebGL2.
    type Card;
    #[wasm_bindgen(method, getter, js_name = isGpu)]
    fn is_gpu(this: &Card) -> Option<bool>;
    #[wasm_bindgen(method, js_name = canSplat)]
    fn can_splat(this: &Card) -> bool;
    #[wasm_bindgen(method, js_name = softSplats)]
    fn soft_splats(this: &Card) -> bool;
    #[wasm_bindgen(method, js_name = splatSway)]
    fn splat_sway(this: &Card, table: &[f32]);
    #[wasm_bindgen(method, js_name = splatModel)]
    fn splat_model(this: &Card, at: u32, words: js_sys::Uint32Array, grain: f32, reach: f32);
    #[wasm_bindgen(method, js_name = splatPlants)]
    fn splat_plants(this: &Card, data: js_sys::Float32Array, count: u32, low: bool);
    #[wasm_bindgen(method, js_name = splatDraw)]
    fn splat_draw(this: &Card, frame: js_sys::Float32Array, a: &WebGlTexture, b: &WebGlTexture, c: &WebGlTexture, d: &WebGlTexture, shade: &WebGlTexture, fresh: bool) -> bool;
    #[wasm_bindgen(method, js_name = splatEnd)]
    fn splat_end(this: &Card);
}

const TREES: usize = SHAPES * VARIANTS;
/// Two meadows and two floors of forests come after the trees.
const LOW: usize = 4;
/// Then those of `SPLATTED`: shrubs with one model each, things with `KINDS`.
const FIRST_THING: usize = TREES + LOW + SHRUBS;
const ALL: usize = FIRST_THING + THINGS.len() * KINDS;

/// Models of the `k`th of `SPLATTED`.
fn models(k: usize) -> std::ops::Range<usize> {
    if k < SHRUBS { TREES + LOW + k..TREES + LOW + k + 1 } else { FIRST_THING + (k - SHRUBS) * KINDS..FIRST_THING + (k - SHRUBS + 1) * KINDS }
}

/// How far the top of a thing swings in the swell, in shares of its height as a mesh does.
fn swing(k: Flora) -> f32 {
    match k {
        Flora::SeaGrass => 1.5,
        Flora::Kelp | Flora::TubeWorms | Flora::SoftCoral | Flora::SeaPen | Flora::GlowCoral => 0.8,
        Flora::FanCoral | Flora::Anemone => 0.6,
        _ => 0.0,
    }
}
/// Units that nothing else keeps a texture in while the scene is drawn.
// Beyond the 32 that WebGL2 has and the rest of the renderer shares: only the layer over WebGPU has these
const UNITS: [i32; 4] = [32, 33, 34, 35];
pub const LEAF_SHADE_UNIT: i32 = 28;
const PLANT: usize = 16;
/// Words of the block `Frame` in forest.wgsl up to its sizes.
const FRAME: usize = 64;
/// How far a crown reaches from the middle of the tree, in heights.
const REACH: [f32; SHAPES] = [0.64, 0.60, 0.72, 0.84, 0.70, 0.64, 0.66, 0.58, 0.58, 0.58, 0.70, 0.60, 0.70, 0.78, 0.60];

/// Where the eye is and what it sees, in the floating origin of this frame.
pub struct Eye {
    pub abs: DVec3,
    pub origin: DVec3,
    /// The same seen from the globe one is on: the Moon moves under the eye.
    pub own: DVec3,
    pub right: DVec3,
    pub up: DVec3,
    pub fwd: DVec3,
    pub zenith: DVec3,
    /// Tangent of half the height of view.
    pub tan: f64,
    pub jitter: [f32; 2],
    pub origin_mod: [f32; 3],
    pub time: f32,
    pub on_moon: bool,
}

pub struct Splats {
    prog: WebGlProgram,
    vao: WebGlVertexArrayObject,
    u_lens: Option<WebGlUniformLocation>,
    u_near_end: Option<WebGlUniformLocation>,
    u_moon: Option<WebGlUniformLocation>,
    pictures: Option<(i32, i32, [WebGlTexture; 4])>,
    shade: WebGlTexture,
    pub ready: [bool; ALL],
    was: Option<(DVec3, [f32; 16])>,
    packed: (u32, u32, u32),
    drawn: bool,
    soft: bool,
}

fn card(gl: &GL) -> &Card {
    gl.unchecked_ref()
}

fn picture(gl: &GL, unit: i32, format: u32, w: i32, h: i32) -> Result<WebGlTexture, String> {
    let t = gl.create_texture().ok_or("splat texture failed")?;
    gl.active_texture(GL::TEXTURE0 + unit as u32);
    gl.bind_texture(GL::TEXTURE_2D, Some(&t));
    gl.tex_storage_2d(GL::TEXTURE_2D, 1, format, w, h);
    for (k, v) in [(GL::TEXTURE_MIN_FILTER, GL::NEAREST), (GL::TEXTURE_MAG_FILTER, GL::NEAREST), (GL::TEXTURE_WRAP_S, GL::CLAMP_TO_EDGE), (GL::TEXTURE_WRAP_T, GL::CLAMP_TO_EDGE)] {
        gl.tex_parameteri(GL::TEXTURE_2D, k, v as i32);
    }
    gl.active_texture(GL::TEXTURE0);
    Ok(t)
}

impl Splats {
    /// `None` where only WebGL2 is there, or the card cannot do it.
    pub fn new(gl: &GL) -> Result<Option<Self>, String> {
        if card(gl).is_gpu() != Some(true) || !card(gl).can_splat() {
            return Ok(None);
        }
        let prog = link_program(gl, &crate::shaders::splat_light_vs(), &crate::shaders::splat_light_fs(), "splats")?;
        bind_ubo_block(gl, &prog, "FrameUBO", 0);
        bind_ubo_block(gl, &prog, "ShadowUBO", 1);
        crate::gpu_trees::set_samplers(gl, &prog);
        for (name, unit) in ["uSplatSurface", "uSplatFaces", "uSplatMore", "uSplatNear"].iter().zip(UNITS) {
            gl.uniform1i(gl.get_uniform_location(&prog, name).as_ref(), unit);
        }
        card(gl).splat_sway(&sway::table());
        Ok(Some(Self {
            u_lens: gl.get_uniform_location(&prog, "uLens"),
            u_near_end: gl.get_uniform_location(&prog, "uNearEnd"),
            u_moon: gl.get_uniform_location(&prog, "uMoonUp"),
            vao: crate::gl_utils::create_empty_vao(gl)?,
            prog,
            pictures: None,
            shade: picture(gl, LEAF_SHADE_UNIT, GL::R32F, LEAF_SIZE as i32, LEAF_SIZE as i32)?,
            ready: [false; ALL],
            was: None,
            packed: (u32::MAX, u32::MAX, u32::MAX),
            drawn: false,
            soft: card(gl).soft_splats(),
        }))
    }

    pub fn accept(&mut self, gl: &GL, key: TileKey, bytes: &[u8], trees: &Trees) {
        let photos = if (key.ix as usize) < SHAPES { PHOTO * PHOTO * PHOTO_SIDES * PHOTO_ELEVATIONS_DEG.len() * 8 } else { 0 };
        if bytes.len() < photos {
            return;
        }
        let (bytes, photos) = bytes.split_at(bytes.len() - photos);
        let i = key.ix as usize * VARIANTS + key.iy as usize;
        let words: Vec<u32> = bytes.chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        if i >= ALL || self.ready[i] || words.len() < 5 {
            return;
        }
        card(gl).splat_model(i as u32, js_sys::Uint32Array::from(&words[1..]), f32::from_bits(words[0]), REACH.get(key.ix as usize).copied().unwrap_or(if i < FIRST_THING { 1.15 } else { seamoon_core::splat_things::REACH }));
        if !photos.is_empty() {
            trees.hang(gl, key.ix as usize, key.iy as usize, photos);
        }
        self.ready[i] = true;
        self.packed = (u32::MAX, u32::MAX, u32::MAX);
    }

    /// Whether all trees near by are drawn, so that their leaves can throw the shadows too.
    pub fn whole(&self, scatter: &GpuScatterSystem) -> bool {
        self.drawn && scatter.trees.iter().zip(&self.ready).all(|(t, r)| *r || t.inst_count == 0)
    }

    /// Whether Gaussians are in the picture, which only many frames together show as they are.
    pub fn soft(&self) -> bool {
        self.drawn && self.soft
    }

    /// Whether undergrowth is drawn here and tufts of grass keep away.
    pub fn low(&self) -> bool {
        self.drawn && self.ready[TREES..TREES + LOW].iter().all(|r| *r)
    }

    /// Which of `SPLATTED` are drawn here near by.
    pub fn shrubs(&self) -> [bool; SPLATTED.len()] {
        std::array::from_fn(|k| self.drawn && models(k).all(|i| self.ready[i]))
    }

    /// Asks for one missing model of a tree that stands near.
    fn fetch(&mut self, gl: &GL, scatter: &GpuScatterSystem, grass: &GpuGrassField, wild: &Wild, trees: &Trees, jobs: &mut JobQueue) {
        let kind = |i: usize| if i < FIRST_THING { i - TREES - LOW } else { SHRUBS + (i - FIRST_THING) / KINDS };
        let wanted = |i: usize| if i < TREES { scatter.trees[i].inst_count } else if i >= TREES + LOW { (wild.near[kind(i)].len() / WILD_STRIDE) as i32 } else { grass.patches.as_ref().map_or(0, |p| p.len() as i32) };
        let Some(i) = (0..ALL).filter(|&i| !self.ready[i] && wanted(i) > 0).max_by_key(|&i| wanted(i)) else { return };
        let key = TileKey { face: 0, level: 0, ix: (i / VARIANTS).min(SHAPES) as u32, iy: if i < TREES { i % VARIANTS } else { i - TREES } as u32 };
        if jobs.is_async() {
            jobs.request(JobKind::Splats, key, 0);
        } else {
            self.accept(gl, key, &splats(key), trees);
        }
    }

    /// `low`: the patches of undergrowth, else all that stands by itself.
    fn pack(&mut self, low: bool, gl: &GL, scatter: &GpuScatterSystem, grass: &GpuGrassField, wild: &Wild, eye: [f32; 3], east: DVec3, zenith: DVec3) {
        const SOFT: [f32; SHAPES] = [1.0, 0.7, 1.7, 0.8, 0.6, 0.45, 0.12, 2.6, 1.5, 0.9, 1.4, 0.8, 0.8, 0.35, 2.0];
        let mut found: Vec<(f32, usize, &[f32])> = Vec::new();
        for (i, t) in scatter.trees.iter().enumerate().filter(|(i, _)| !low && self.ready[*i]) {
            found.extend(t.instances().chunks_exact(INSTANCE_STRIDE_FLOATS).map(|c| ((0..3).map(|k| (c[k] - eye[k]).powi(2)).sum::<f32>(), i, c)));
        }
        for p in grass.patches.iter().flatten().filter(|_| low && self.ready[TREES..TREES + LOW].iter().all(|r| *r)) {
            found.push(((0..3).map(|k| (p[k] - eye[k]).powi(2)).sum::<f32>(), TREES + p[11] as usize * 2 + (p[8].fract() > 0.5) as usize, p));
        }
        for (k, list) in wild.near.iter().enumerate().filter(|(k, _)| !low && models(*k).all(|i| self.ready[i])) {
            let m = models(k);
            found.extend(list.chunks_exact(WILD_STRIDE).map(|c| ((0..3).map(|k| (c[k] - eye[k]).powi(2)).sum::<f32>(), m.start + ((c[3] * 777.7).fract().abs() * m.len() as f32) as usize, c)));
        }
        // Near ones first: what they hide is then never filled
        found.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let up = scatter.zenith();
        let mut data = Vec::with_capacity(found.len() * PLANT);
        for &(_, i, c) in &found {
            if i >= FIRST_THING {
                let k = THINGS[(i - FIRST_THING) / KINDS];
                // Turned as its mesh: to the right of where it looks
                let v = |a: usize| DVec3::new(c[a] as f64, c[a + 1] as f64, c[a + 2] as f64);
                let right = v(4).cross(v(8)).normalize();
                let shut = matches!(k, Flora::Boulder | Flora::Pebbles | Flora::BrainCoral | Flora::Skerry | Flora::MoonRock | Flora::MoonSlab | Flora::MoonRubble | Flora::MoonStones | Flora::Shingle) as u32;
                let code = c[7].rem_euclid(32768.0) as u32 | shut << 15 | ((k == Flora::Stump) as u32) << 16;
                data.extend_from_slice(&[c[0], c[1], c[2], c[3], right.dot(east) as f32, right.dot(east.cross(zenith)) as f32, (c[3] * 377.7 + c[11]).fract().abs(), 1.0]);
                data.extend_from_slice(&[c[8], c[9], c[10], swing(k), f32::from_bits(i as u32), f32::from_bits(code), f32::from_bits(1), seamoon_core::wild::reach(k, c[3]) * wild.reach]);
                continue;
            }
            if i >= TREES + LOW {
                let k = c[7].rem_euclid(32768.0) as u32;
                let (red, green) = ((k & 31) as f32 / 15.5, (k >> 5 & 31) as f32 / 15.5);
                let blue = (k >> 10 & 31) as f32 / 15.5;
                let kind = i - TREES - LOW;
                // Colours as `lowLight` numbers them: of leaves, of what has fallen, or of petals
                let (hue, moist): (u32, u32) = match kind {
                    // Red leaves, dry ones, or a green between dark and light
                    0 => (if red > 2.0 * green { 6 } else if red > 1.2 * green { 7 } else { 0 }, if red < 0.9 { 7 } else if red < 1.1 { 5 } else { 3 }),
                    3 => (5, 2),
                    4 => (0, 1),
                    5 => (2, 4),
                    6 => (1, 5),
                    7 => (if red > 0.9 && green > 0.9 { 0 } else if red > 0.9 && green > 0.7 { 1 } else if red > 0.9 && blue > 0.7 { 3 } else if red > 0.9 { 5 } else if red > 0.45 { 2 } else { 4 }, 5),
                    _ => (0, 6),
                };
                let seed = (c[3] * 777.7).fract().abs();
                let (s, k) = (seed * std::f32::consts::TAU).sin_cos();
                data.extend_from_slice(&[c[0], c[1], c[2], c[3], k, s, seed, 1.0]);
                data.extend_from_slice(&[c[8], c[9], c[10], [5.0, 9.0, 4.0, 13.0, 11.0, 8.0, 7.0, 9.0][kind], f32::from_bits(i as u32), f32::from_bits(hue | moist << 3), f32::from_bits(1), seamoon_core::wild::reach(SPLATTED[kind], c[3]) * wild.reach]);
                continue;
            }
            if i >= TREES {
                let (s, k) = c[7].sin_cos();
                let code = c[8] as u32 | ((c[9] * 7.0 + 0.5) as u32) << 3;
                let seed = c[8].fract();
                data.extend_from_slice(&[c[0], c[1], c[2], PATCH * (c[10].abs() - 1.0), k, s, seed, (c[10].abs() - 1.0).recip()]);
                data.extend_from_slice(&[c[4], c[5], c[6], 105.0, f32::from_bits(i as u32), f32::from_bits(code), f32::from_bits((c[10] > 0.0) as u32), c[3]]);
                continue;
            }
            let shape = i / VARIANTS;
            let tint = ((c[7] - shape as f32) * 10.0 + 0.5).max(0.0) as u32;
            let (s, k) = c[5].sin_cos();
            data.extend_from_slice(&[c[0], c[1], c[2], c[4], k, s, c[6], c[3] / (ASPECT[shape] * c[4])]);
            data.extend_from_slice(&[up[0], up[1], up[2], SOFT[shape], f32::from_bits(i as u32), f32::from_bits(LOOK[shape] as u32 | tint << 3 | (shape as u32) << 8), 0.0, 1.0]);
        }
        card(gl).splat_plants(js_sys::Float32Array::from(data.as_slice()), found.len() as u32, low);
    }

    fn make_pictures(&mut self, gl: &GL, w: i32, h: i32) -> Result<(), String> {
        if self.pictures.as_ref().is_some_and(|p| (p.0, p.1) == (w, h)) {
            return Ok(());
        }
        if let Some((_, _, old)) = self.pictures.take() {
            old.iter().for_each(|t| gl.delete_texture(Some(t)));
        }
        let mut made = Vec::new();
        for (unit, format) in UNITS.into_iter().zip([GL::RGBA8, GL::RGBA8, GL::RGBA8, GL::R32F]) {
            made.push(picture(gl, unit, format, w, h)?);
        }
        self.pictures = Some((w, h, made.try_into().map_err(|_| "splat textures failed")?));
        Ok(())
    }

    /// Finds the nearest splat of every pixel. Before anything of the scene is drawn.
    pub fn find(&mut self, gl: &GL, eye: &Eye, scatter: &GpuScatterSystem, grass: &GpuGrassField, wild: &Wild, trees: &Trees, jobs: &mut JobQueue, band: [f32; 2], (w, h): (i32, i32), leaf: Option<&LeafBox>) -> Result<(), String> {
        self.fetch(gl, scatter, grass, wild, trees, jobs);
        self.make_pictures(gl, w, h)?;
        let f3 = |v: DVec3| [v.x as f32, v.y as f32, v.z as f32];
        let at = f3(eye.abs.sub(eye.origin));
        let up = eye.zenith;
        let east = (if up.y.abs() < 0.92 { DVec3::new(0.0, 1.0, 0.0) } else { DVec3::new(1.0, 0.0, 0.0) }).cross(up).normalize();
        let now = (scatter.packs, grass.builds, wild.changes);
        if (self.packed.0, self.packed.2) != (now.0, now.2) {
            self.pack(false, gl, scatter, grass, wild, at, east, up);
        }
        if self.packed.1 != now.1 {
            self.pack(true, gl, scatter, grass, wild, at, east, up);
        }
        self.packed = now;
        let focal = (h as f64 * 0.5 / eye.tan) as f32;
        let mid = [w as f32 * 0.5 - eye.jitter[0], h as f32 * 0.5 - eye.jitter[1]];
        let four = |v: [f32; 3], w: f32| [v[0], v[1], v[2], w];
        let mut now = [0.0f32; 16];
        for (k, v) in [four(at, 0.0), four(f3(eye.right), mid[0]), four(f3(eye.up), mid[1]), four(f3(eye.fwd), focal)].iter().enumerate() {
            now[k * 4..k * 4 + 4].copy_from_slice(v);
        }
        let mut f = Vec::with_capacity(FRAME);
        f.extend_from_slice(&now);
        f[3] = eye.time;
        f.extend(four(f3(up), 1.6));
        f.extend(four(f3(east), self.was.is_some() as u8 as f32));
        f.extend(scatter.wind);
        let mut was = self.was.map_or(now, |w| w.1);
        if let Some((p, _)) = self.was {
            was[..3].copy_from_slice(&f3(p.sub(eye.own)));
        }
        f.extend(was);
        f.extend(four(eye.origin_mod, 0.0));
        f.extend([band[0], band[1], PATCH_BAND[0], PATCH_BAND[1]]);
        f.extend(leaf.map_or([0.0; 12], |l| l.axes(eye.origin)));
        debug_assert_eq!(f.len(), FRAME);
        self.was = Some((eye.abs.sub(eye.origin).add(eye.own), now));
        let (_, _, p) = self.pictures.as_ref().unwrap();
        self.drawn = card(gl).splat_draw(js_sys::Float32Array::from(f.as_slice()), &p[0], &p[1], &p[2], &p[3], &self.shade, leaf.is_some_and(|l| l.fresh));
        if !self.drawn {
            self.was = None;
        }
        if self.drawn {
            gl.use_program(Some(&self.prog));
            gl.uniform4f(self.u_lens.as_ref(), mid[0], mid[1], 1.0 / focal, 0.0);
            gl.uniform1f(self.u_near_end.as_ref(), band[0]);
            let m = if eye.on_moon { up } else { DVec3::ZERO };
            gl.uniform3f(self.u_moon.as_ref(), m.x as f32, m.y as f32, m.z as f32);
        }
        Ok(())
    }

    /// Lights them, in the pass of the scene.
    pub fn draw(&self, gl: &GL) -> usize {
        let Some((_, _, pictures)) = self.pictures.as_ref().filter(|_| self.drawn) else { return 0 };
        for (t, unit) in pictures.iter().zip(UNITS) {
            gl.active_texture(GL::TEXTURE0 + unit as u32);
            gl.bind_texture(GL::TEXTURE_2D, Some(t));
        }
        gl.active_texture(GL::TEXTURE0);
        gl.disable(GL::CULL_FACE);
        gl.use_program(Some(&self.prog));
        gl.bind_vertex_array(Some(&self.vao));
        gl.draw_arrays(GL::TRIANGLES, 0, 3);
        gl.enable(GL::CULL_FACE);
        1
    }

    pub fn end(&self, gl: &GL) {
        card(gl).splat_end();
    }
}
