//! Grass beyond the undergrowth at one's feet, out to the next hill. The land is laid out in squares that are planted once
//! and then kept, so that moving on costs little; within a square the tufts are in the order in which they come into
//! sight, so that a distant one is drawn from its first few alone.

use crate::gl_utils::{upload_f32_buffer, upload_u16_buffer};
use crate::gpu_scatter::{GpuScatterSystem, ViewCull};
use crate::grass::{build_grass_tuft_mesh, cover_of, g_hash2, undergrowth};
use crate::towns::Towns;
use seamoon_core::biome::{site, Biome};
use seamoon_core::math::{smoothstep, DVec3};
use seamoon_core::terrain::{terrain_moisture, R_EARTH};
use seamoon_core::quick::HashMap;
use web_sys::{WebGl2RenderingContext as GL, WebGlBuffer, WebGlUniformLocation, WebGlVertexArrayObject};

/// Side of a square, and between two points where the country is looked at (m).
const SIDE: f64 = 40.0;
const STEP: f64 = 10.0;
const N: usize = 5;
/// Between tufts.
const TUFT: f64 = 1.55;
/// The first tufts to go are seen this far.
const LEAST: f64 = 70.0;

struct Square {
    mid: DVec3,
    vao: WebGlVertexArrayObject,
    vbo: WebGlBuffer,
    /// The tufts once more for `GpuGrassField::draw_fine`, with the fall of the ground instead of the distance.
    tufts: Vec<[f32; 8]>,
    /// How far each eighth of the tufts reaches, and how many there are.
    reach: [f32; 8],
    count: usize,
    /// What was known of roads and towns.
    mark: u64,
}

pub struct FarGrass {
    mesh: (WebGlBuffer, WebGlBuffer, i32),
    at: Option<[DVec3; 3]>,
    squares: HashMap<(i32, i32), Option<Square>>,
    want: Vec<(i32, i32)>,
    here: (i32, i32),
    pub max_m: f64,
    /// Grows with every square planted.
    pub grown: u32,
    frame: usize,
}

impl FarGrass {
    pub fn new(gl: &GL) -> Result<Self, String> {
        let (verts, indices) = build_grass_tuft_mesh();
        let (vbo, ibo) = (gl.create_buffer().ok_or("grass_far: buffer")?, gl.create_buffer().ok_or("grass_far: buffer")?);
        gl.bind_vertex_array(None);
        upload_f32_buffer(gl, GL::ARRAY_BUFFER, &vbo, &verts, GL::STATIC_DRAW);
        upload_u16_buffer(gl, GL::ELEMENT_ARRAY_BUFFER, &ibo, &indices, GL::STATIC_DRAW);
        Ok(Self { mesh: (vbo, ibo, indices.len() as i32), at: None, squares: HashMap::default(), want: Vec::new(), here: (i32::MAX, 0), max_m: 0.0, grown: 0, frame: 0 })
    }

    fn drop(gl: &GL, s: Option<Square>) {
        if let Some(s) = s {
            gl.delete_vertex_array(Some(&s.vao));
            gl.delete_buffer(Some(&s.vbo));
        }
    }

    /// `reach`: how far grass shall be seen, 0 for none.
    pub fn update(&mut self, gl: &GL, cam: DVec3, agl: f64, reach: f64, towns: &Towns, scatter: &GpuScatterSystem) {
        self.frame += 1;
        let up = cam.normalize();
        let lost = self.at.is_none_or(|a| a[0].dist(up) * R_EARTH > 6_000.0);
        if reach <= 0.0 || agl > reach || agl < -2.0 || lost || reach != self.max_m {
            self.squares.drain().for_each(|(_, s)| Self::drop(gl, s));
            self.here.0 = i32::MAX;
            self.max_m = reach;
            let a = if up.y.abs() < 0.92 { DVec3::new(0.0, 1.0, 0.0) } else { DVec3::new(1.0, 0.0, 0.0) };
            let east = a.cross(up).normalize();
            self.at = Some([up, east, up.cross(east).normalize()]);
            if reach <= 0.0 || agl > reach || agl < -2.0 {
                self.want.clear();
                return;
            }
        }
        let [mid, east, north] = self.at.unwrap();
        let rel = up.sub(mid).scale(R_EARTH);
        let (x, z) = (rel.dot(east), rel.dot(north));
        let here = ((x / SIDE).floor() as i32, (z / SIDE).floor() as i32);
        if here != self.here {
            self.here = here;
            let r = (reach / SIDE).ceil() as i32 + 1;
            let away = |k: &(i32, i32)| ((k.0 - here.0) as f64).hypot((k.1 - here.1) as f64) * SIDE;
            self.want = (-r..=r).flat_map(|i| (-r..=r).map(move |j| (here.0 + i, here.1 + j))).filter(|k| away(k) < reach + SIDE * 0.7).collect();
            self.want.sort_by(|a, b| away(a).total_cmp(&away(b)));
            let gone: Vec<_> = self.squares.keys().filter(|k| away(k) > reach + SIDE * 2.5).copied().collect();
            for k in gone {
                Self::drop(gl, self.squares.remove(&k).flatten());
            }
        }
        let place = |k: (i32, i32)| mid.add(east.scale((k.0 as f64 + 0.5) * SIDE / R_EARTH)).add(north.scale((k.1 as f64 + 0.5) * SIDE / R_EARTH)).normalize();
        let mark = |d: DVec3| (scatter.ground_known(d) as u64) << 32 | towns.revision as u64;
        // What lies near and has been overtaken by a street comes first
        let stale = |k: &(i32, i32)| self.squares.get(k).is_some_and(|s| s.as_ref().is_some_and(|s| s.mark != mark(place(*k))));
        let mut todo: Vec<_> = self.want.iter().take(32).filter(|k| stale(k)).take(2).copied().collect();
        todo.extend(self.want.iter().filter(|k| !self.squares.contains_key(k)).take(3).copied());
        if todo.is_empty() && self.frame % 2 == 0 && !self.want.is_empty() {
            let from = self.frame / 2 * 12;
            todo.extend((0..12).map(|i| self.want[(from + i) % self.want.len()]).find(|k| self.squares[k].as_ref().is_some_and(|s| s.mark != mark(place(*k)))));
        }
        let t0 = js_sys::Date::now();
        for k in todo {
            let d = place(k);
            let made = self.plant(gl, k, d, mark(d), reach, towns, scatter);
            Self::drop(gl, self.squares.insert(k, made).flatten());
            self.grown = self.grown.wrapping_add(1);
            if js_sys::Date::now() - t0 >= 2.0 {
                break;
            }
        }
    }

    fn plant(&self, gl: &GL, k: (i32, i32), middle: DVec3, mark: u64, reach: f64, towns: &Towns, scatter: &GpuScatterSystem) -> Option<Square> {
        let [mid, east, north] = self.at.unwrap();
        let (x0, z0) = (k.0 as f64 * SIDE, k.1 as f64 * SIDE);
        let dir = |x: f64, z: f64| mid.add(east.scale(x / R_EARTH)).add(north.scale(z / R_EARTH)).normalize();
        #[derive(Clone, Copy, Default)]
        struct Spot {
            raw: f64,
            h: f64,
            road: bool,
            cover: f64,
            river: f64,
            moist: f64,
            wood: f64,
            biome: Option<Biome>,
        }
        // One more all around for the slopes
        const M: usize = N + 2;
        let mut g = [[Spot::default(); M]; M];
        for (j, row) in g.iter_mut().enumerate() {
            for (i, c) in row.iter_mut().enumerate() {
                let d = dir(x0 + (i as f64 - 1.0) * STEP, z0 + (j as f64 - 1.0) * STEP);
                c.raw = seamoon_core::tiles::drawn_height(d);
                let (h, kerb) = scatter.ground_by_road(d, c.raw);
                (c.h, c.road) = (h, kerb < 30.0);
            }
        }
        if g.iter().flatten().all(|c| c.h < 1.2) {
            return None;
        }
        for j in 1..=N {
            for i in 1..=N {
                let h = g[j][i].h;
                let d = dir(x0 + (i as f64 - 1.0) * STEP, z0 + (j as f64 - 1.0) * STEP);
                let slope = ((g[j][i + 1].h - g[j][i - 1].h) / (2.0 * STEP)).hypot((g[j + 1][i].h - g[j - 1][i].h) / (2.0 * STEP));
                if h < 1.2 || slope > 0.6 || towns.within(d) || towns.built(d) || towns.tended(d) || seamoon_core::ruins::covered_if_known(d) {
                    continue;
                }
                let s = site(d, h, slope);
                let c = &mut g[j][i];
                c.moist = terrain_moisture(d.x, d.y, d.z);
                c.cover = cover_of(&s, d, h, slope, c.moist);
                (c.river, c.wood, c.biome) = (s.river, s.forest, Some(s.biome()));
            }
        }
        if g.iter().flatten().all(|c| c.cover < 0.1) {
            return None;
        }
        let n = (SIDE / TUFT) as i32;
        let step = SIDE / n as f64;
        let mut tufts: Vec<([f32; 8], f32)> = Vec::with_capacity((n * n) as usize);
        let base = middle.scale(R_EARTH + g[M / 2][M / 2].h);
        for iz in 0..n {
            for ix in 0..n {
                let rnd = |s: u32| g_hash2(k.0 * n + ix, k.1 * n + iz, 5_003 + s * 29);
                let (x, z) = ((ix as f64 + 0.5 + (rnd(0) - 0.5) * 0.95) * step, (iz as f64 + 0.5 + (rnd(1) - 0.5) * 0.95) * step);
                let (fx, fz) = ((x / STEP + 1.0).min(N as f64 - 1e-6), (z / STEP + 1.0).min(N as f64 - 1e-6));
                let (i, j) = (fx as usize, fz as usize);
                let (tx, tz) = (fx - i as f64, fz - j as f64);
                let c = [&g[j][i], &g[j][i + 1], &g[j + 1][i], &g[j + 1][i + 1]];
                let w = [(1.0 - tx) * (1.0 - tz), tx * (1.0 - tz), (1.0 - tx) * tz, tx * tz];
                let mix = |f: &dyn Fn(&Spot) -> f64| c.iter().zip(w).map(|(c, w)| f(c) * w).sum::<f64>();
                let pick = c[(tx > rnd(2)) as usize + 2 * (tz > rnd(3)) as usize];
                let wood = mix(&|c| c.wood);
                let Some((full, tall, _, hue, floor, _)) = pick.biome.and_then(|b| undergrowth(b, wood)) else { continue };
                let (wx, wz) = (x0 + x, z0 + z);
                let swell = (wx * 0.31 + (wz * 0.17).sin() * 2.0).sin() * (wz * 0.27 + (wx * 0.13).sin() * 2.0).sin();
                let cover = mix(&|c| c.cover);
                if cover < 0.25 || rnd(4) > full * cover * (1.0 - 0.8 * floor) * (0.92 + 0.3 * swell) {
                    continue;
                }
                let d = dir(wx, wz);
                // By the water it is asked exactly, as near the eye; along pools it grows down to the edge
                let wet = c.iter().map(|c| c.river).fold(0.0, f64::max);
                if wet > 0.02 && (seamoon_core::rivers::washed(d) || seamoon_core::terrain::still_water(d, mix(&|c| c.raw)) > 0.30 + 0.08 * rnd(9)) {
                    continue;
                }
                let mut h = mix(&|c| c.h);
                if c.iter().any(|c| c.road) {
                    let (ground, kerb) = scatter.ground_by_road(d, mix(&|c| c.raw));
                    if kerb < 1.5 {
                        continue;
                    }
                    h = ground;
                }
                let p = d.scale(R_EARTH + h + 0.02).sub(base);
                let see = LEAST + (reach - LEAST) * (1.0 - rnd(5)).powf(1.35);
                let moist = mix(&|c| c.moist);
                // Straw and sparse turf have colours of their own, told by whole numbers
                let tone = match hue {
                    5 => 2.0 + 0.4 * ((moist + 0.35) / 0.85).clamp(0.0, 1.0),
                    7 => 4.0 + 0.5 * rnd(6),
                    _ => ((moist + 0.35) / 0.85).clamp(0.0, 1.0),
                };
                let height = (0.34 + 0.46 * rnd(7) * rnd(7)) * tall * (0.75 + 0.35 * cover);
                let (sx, sz) = (((c[1].h - c[0].h) * (1.0 - tz) + (c[3].h - c[2].h) * tz) / STEP, ((c[2].h - c[0].h) * (1.0 - tx) + (c[3].h - c[1].h) * tx) / STEP);
                tufts.push(([p.x as f32, p.y as f32, p.z as f32, height as f32, (rnd(8) * std::f64::consts::TAU) as f32, see as f32, tone as f32, 0.0], crate::grass::pack_slope(sx, sz)));
            }
        }
        if tufts.is_empty() {
            return None;
        }
        tufts.sort_unstable_by(|a, b| b.0[5].total_cmp(&a.0[5]));
        let count = tufts.len();
        let far = std::array::from_fn(|i| tufts[i * count / 8].0[5]);
        let list: Vec<[f32; 8]> = tufts.iter().map(|t| t.0).collect();
        let tufts = tufts.iter().map(|(t, s)| [t[0], t[1], t[2], t[3], t[4], *s, t[6], t[7]]).collect();
        let (vao, vbo) = (gl.create_vertex_array()?, gl.create_buffer()?);
        gl.bind_vertex_array(Some(&vao));
        gl.bind_buffer(GL::ELEMENT_ARRAY_BUFFER, Some(&self.mesh.1));
        gl.bind_buffer(GL::ARRAY_BUFFER, Some(&self.mesh.0));
        gl.enable_vertex_attrib_array(0);
        gl.vertex_attrib_pointer_with_i32(0, 4, GL::FLOAT, false, 16, 0);
        upload_f32_buffer(gl, GL::ARRAY_BUFFER, &vbo, list.as_flattened(), GL::STATIC_DRAW);
        for (at, from) in [(1, 0), (2, 16)] {
            gl.enable_vertex_attrib_array(at);
            gl.vertex_attrib_pointer_with_i32(at, 4, GL::FLOAT, false, 32, from);
            gl.vertex_attrib_divisor(at, 1);
        }
        gl.bind_vertex_array(None);
        Some(Square { mid: base, vao, vbo, tufts, reach: far, count, mark })
    }

    /// Tufts within `far` of the eye, placed from `origin`.
    pub fn close(&self, cam: DVec3, origin: DVec3, far: f64, mut take: impl FnMut([f32; 8])) {
        for s in self.squares.values().flatten().filter(|s| s.mid.dist(cam) < far + SIDE * 0.8) {
            let m = s.mid.sub(origin).to_f32();
            s.tufts.iter().for_each(|t| take([t[0] + m[0], t[1] + m[1], t[2] + m[2], t[3], t[4], t[5], t[6], t[7]]));
        }
    }

    pub fn is_empty(&self) -> bool {
        self.squares.values().all(Option::is_none)
    }

    /// Draws with the program for grass, which is in use.
    pub fn draw(&self, gl: &GL, cam: DVec3, origin: DVec3, view: &ViewCull, u_shift: Option<&WebGlUniformLocation>) -> usize {
        let mut calls = 0;
        for s in self.squares.values().flatten() {
            let p = s.mid.sub(origin).to_f32();
            let near = (s.mid.dist(cam) - SIDE * 0.8).max(0.0) as f32;
            // An eighth is left out if not even its first tuft can be seen
            let parts = s.reach.iter().filter(|r| **r * 1.02 > near).count();
            if parts == 0 || !view.visible(p, SIDE as f32 * 0.8 + 6.0, f32::MAX) {
                continue;
            }
            gl.uniform3f(u_shift, p[0], p[1], p[2]);
            gl.bind_vertex_array(Some(&s.vao));
            gl.draw_elements_instanced_with_i32(GL::TRIANGLES, self.mesh.2, GL::UNSIGNED_SHORT, 0, (s.count * parts / 8) as i32);
            calls += 1;
        }
        gl.uniform3f(u_shift, 0.0, 0.0, 0.0);
        calls
    }
}
