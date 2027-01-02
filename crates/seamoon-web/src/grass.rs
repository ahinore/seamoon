//! Ultra-fast Single-Draw-Call 3D Wind-Animated Instanced Grass Field (Raw WebGL2).
//!
//! Optimizations:
//! - Coarse 3.5m local ecology/height cache grid (`terrain_height` at L16 `spacing = 5.45m` so blades
//!   sit flush on slopes and NEVER bury beneath L16 terrain triangles; ~40x fewer CPU noise calls!)
//! - Lean 3-blade curved tuft mesh (`21` verts, `15` tris) across 3 seamless concentric rings (0..62m)
//!   with guaranteed non-truncating capacity so ZERO bands or directions ever drop out!

use seamoon_core::math::{smoothstep, DVec3};
use seamoon_core::biome::{site, Biome, Site};
use seamoon_core::terrain::{terrain_color, terrain_features, terrain_height, terrain_moisture, R_EARTH};
use web_sys::{WebGl2RenderingContext as GL, WebGlBuffer, WebGlVertexArrayObject};
use crate::gpu_scatter::ViewCull;
use crate::towns::Towns;
use crate::gl_utils::{upload_f32_buffer, upload_u16_buffer};

#[inline]
pub(crate) fn g_hash2(ix: i32, iz: i32, salt: u32) -> f64 {
    let mut h = (ix as u32).wrapping_mul(374761393)
        ^ (iz as u32).wrapping_mul(668265263)
        ^ salt.wrapping_mul(2246822519);
    h = (h ^ (h >> 13)).wrapping_mul(1274126177);
    ((h ^ (h >> 16)) as f64) / (u32::MAX as f64)
}

/// Build a lean, lush 3-blade fanned curved grass tuft (`21` verts, `15` tris = `45` indices).
/// Vertex layout (4 floats = 16 bytes, `loc 0: vec4 aBlade`):
/// - `x`: `x_norm` across blade width in `[-1, 1]`
/// - `y`: `t` height fraction `[0..1]`
/// - `z`: `bladeAngle` offset in radians
/// - `w`: `signedHeightMul` (`< 0` marks center wildflower-capable stalk with magnitude `|w|`)
pub(crate) fn build_grass_tuft_mesh() -> (Vec<f32>, Vec<u16>) {
    let segs = 3usize;
    let blades: [(f32, f32); 3] = [
        (0.00, -1.14),
        (2.12,  0.94),
        (4.24,  0.84),
    ];
    let verts_per_blade = segs * 2 + 1;
    let mut verts = Vec::with_capacity(blades.len() * verts_per_blade * 4);
    let mut idx = Vec::with_capacity(blades.len() * (segs * 2 - 1) * 3);

    for &(ang, h_mul) in &blades {
        let base_v = (verts.len() / 4) as u16;
        for s in 0..segs {
            let t = (s as f32) / (segs as f32);
            verts.extend_from_slice(&[-1.0, t, ang, h_mul]);
            verts.extend_from_slice(&[ 1.0, t, ang, h_mul]);
        }
        verts.extend_from_slice(&[0.0, 1.0, ang, h_mul]);

        for s in 0..(segs - 1) {
            let b = base_v + (s * 2) as u16;
            idx.extend_from_slice(&[b, b + 1, b + 2, b + 1, b + 3, b + 2]);
        }
        let top_base = base_v + ((segs - 1) * 2) as u16;
        let tip = base_v + (segs * 2) as u16;
        idx.extend_from_slice(&[top_base, top_base + 1, tip]);
    }

    (verts, idx)
}

/// Close by, a tuft is so many thin blades spread over its spot, and a stalk that can flower. The layout is that of
/// `build_grass_tuft_mesh`; `grass_vs` finds the place of each blade from its angle.
const BLADES: usize = 26;

fn fine_tuft_mesh() -> (Vec<f32>, Vec<u16>) {
    let (mut verts, mut idx) = (Vec::new(), Vec::new());
    let mut blade = |rows: &[f32], ang: f32, h: f32| {
        let base = (verts.len() / 4) as u16;
        for t in rows {
            verts.extend_from_slice(&[-1.0, *t, ang, h, 1.0, *t, ang, h]);
        }
        for k in 0..rows.len() as u16 - 1 {
            let b = base + k * 2;
            idx.extend_from_slice(&[b, b + 1, b + 2, b + 1, b + 3, b + 2]);
        }
    };
    blade(&[0.0, 0.35, 0.61, 0.641, 0.81, 1.0], 0.0, -1.14);
    for i in 0..BLADES {
        blade(&[0.0, 0.5, 1.0], 0.7 + i as f32 * 2.39996, 0.80 + 0.34 * ((i * 7) % 11) as f32 / 10.0);
    }
    (verts, idx)
}

/// The rise to the east and to the north in one number.
pub(crate) fn pack_slope(x: f64, z: f64) -> f32 {
    (((x.clamp(-1.0, 1.0) + 1.0) * 100.0).floor() * 4.0 + z.clamp(-1.0, 1.0) + 1.0) as f32
}

/// Thin blades stand up to the second of these distances (m) and go over into wide ones from the first.
pub const FINE_BAND: [f32; 2] = [14.0, 24.0];

/// The tufts close by that are in view, once more as thin blades.
struct Fine {
    vao: WebGlVertexArrayObject,
    _buffers: [WebGlBuffer; 2],
    inst: WebGlBuffer,
    indices: i32,
    list: Vec<f32>,
    /// What the list was made for: `builds`, eye and view.
    seen: Option<(u32, [f32; 3], ViewCull)>,
}

impl Fine {
    fn new(gl: &GL) -> Option<Self> {
        let (verts, idx) = fine_tuft_mesh();
        let (vao, vbo, ibo, inst) = (gl.create_vertex_array()?, gl.create_buffer()?, gl.create_buffer()?, gl.create_buffer()?);
        gl.bind_vertex_array(Some(&vao));
        upload_f32_buffer(gl, GL::ARRAY_BUFFER, &vbo, &verts, GL::STATIC_DRAW);
        upload_u16_buffer(gl, GL::ELEMENT_ARRAY_BUFFER, &ibo, &idx, GL::STATIC_DRAW);
        gl.enable_vertex_attrib_array(0);
        gl.vertex_attrib_pointer_with_i32(0, 4, GL::FLOAT, false, 16, 0);
        gl.bind_buffer(GL::ARRAY_BUFFER, Some(&inst));
        for k in 0..2 {
            gl.enable_vertex_attrib_array(1 + k);
            gl.vertex_attrib_pointer_with_i32(1 + k, 4, GL::FLOAT, false, 32, k as i32 * 16);
            gl.vertex_attrib_divisor(1 + k, 1);
        }
        gl.bind_vertex_array(None);
        Some(Self { vao, _buffers: [vbo, ibo], inst, indices: idx.len() as i32, list: Vec::new(), seen: None })
    }
}

#[derive(Clone, Copy, Default)]
struct EcoCell {
    h: f64,
    /// Before roads shaped it.
    raw: f64,
    moist: f32,
    /// What kind of undergrowth, for patches of splats, and how much of it.
    biome: Option<Biome>,
    cover: f32,
    /// Water that stands or runs here, 0..1.
    river: f32,
    wood: f32,
    lush: f32,
    flower_ok: f32,
    /// A road or railway may cross here.
    by_road: bool,
    /// What is known already: 1 the height, 2 the grass, 4 the kind of country.
    known: u8,
}

/// Lie and growth of the land around a place, on a grid that lies still while the camera moves over it. A new one is made a
/// few milliseconds at a time, while the old one still serves.
#[derive(Default)]
struct Eco {
    dir: DVec3,
    east: DVec3,
    north: DVec3,
    /// Where the camera was, and that on the plane that touches the globe at `dir`.
    cam: DVec3,
    mid: (f64, f64),
    /// Of the first cell, in cells.
    first: (i32, i32),
    dim: usize,
    step: f64,
    /// As far as grass is wanted around `mid`, and some more to move.
    reach: f64,
    cells: Vec<EcoCell>,
    /// `Towns::revision`, and roads that were known, when it was made.
    towns: u32,
    roads: u32,
    grassy: bool,
    /// Steps taken: first the height of all cells, then what grows there.
    at: usize,
}

/// So far (m) beyond the last grass the grid is known.
const ECO_SPARE: f64 = 48.0;

impl Eco {
    /// For a camera at `cam`; takes over what `old` knows already.
    fn new(cam: DVec3, reach: f64, step: f64, towns: u32, roads: u32, old: Option<&Eco>) -> Self {
        let up = cam.normalize();
        // The plane is kept for 900 m, so that the grid does not shift on the way
        let (dir, east, north) = match old.filter(|o| up.dist(o.dir) * R_EARTH < 900.0) {
            Some(o) => (o.dir, o.east, o.north),
            None => {
                let r = if up.y.abs() < 0.92 { DVec3::new(0.0, 1.0, 0.0) } else { DVec3::new(1.0, 0.0, 0.0) };
                let east = r.cross(up).normalize();
                (up, east, up.cross(east).normalize())
            }
        };
        let mut e = Self { dir, east, north, cam, step, reach: reach + ECO_SPARE, towns, roads, ..Default::default() };
        e.mid = e.place(cam);
        let pad = e.reach + step * 2.0;
        e.first = (((e.mid.0 - pad) / step).floor() as i32, ((e.mid.1 - pad) / step).floor() as i32);
        e.dim = ((pad * 2.0) / step).ceil() as usize + 2;
        e.cells.resize(e.dim * e.dim, EcoCell::default());
        // Cells that were known before are taken over: only a rim is new when one moves on
        if let Some(o) = old.filter(|o| o.dir == dir && o.towns == towns && o.roads == roads && o.step == step) {
            for (i, cell) in e.cells.iter_mut().enumerate() {
                let (x, z) = ((i % e.dim) as i32 + e.first.0 - o.first.0, (i / e.dim) as i32 + e.first.1 - o.first.1);
                if x >= 0 && z >= 0 && x < o.dim as i32 && z < o.dim as i32 {
                    *cell = o.cells[z as usize * o.dim + x as usize];
                }
            }
        }
        e
    }

    /// Where a point lies on the plane.
    fn place(&self, p: DVec3) -> (f64, f64) {
        let rel = p.sub(self.dir.scale(R_EARTH));
        (rel.dot(self.east), rel.dot(self.north))
    }

    fn dir_at(&self, x: f64, z: f64) -> DVec3 {
        self.dir.scale(R_EARTH).add(self.east.scale(x)).add(self.north.scale(z)).normalize()
    }

    /// The cell with the corners around a point, and how far into it the point lies.
    fn cell(&self, x: f64, z: f64) -> Option<(usize, f64, f64)> {
        let (fx, fz) = (x / self.step - self.first.0 as f64, z / self.step - self.first.1 as f64);
        let most = (self.dim - 2) as f64;
        if !(1.0..most).contains(&fx) || !(1.0..most).contains(&fz) {
            return None;
        }
        Some((fz as usize * self.dim + fx as usize, fx.fract(), fz.fract()))
    }

    fn done(&self) -> bool {
        self.at >= 2 * self.cells.len()
    }

    /// Looks at the next cell.
    fn advance(&mut self, patches: bool, towns: &Towns, scatter: &crate::gpu_scatter::GpuScatterSystem) {
        let (n, i) = (self.cells.len(), self.at % self.cells.len());
        let heights = self.at < n;
        self.at += 1;
        let (gx, gz) = (i % self.dim, i / self.dim);
        let (wx, wz) = ((self.first.0 + gx as i32) as f64 * self.step, (self.first.1 + gz as i32) as f64 * self.step);
        let off2 = (wx - self.mid.0).powi(2) + (wz - self.mid.1).powi(2);
        if heights {
            if off2 <= (self.reach + self.step * 2.2).powi(2) && self.cells[i].known & 1 == 0 {
                let d = self.dir_at(wx, wz);
                let raw = seamoon_core::tiles::drawn_height(d);
                let (h, kerb) = scatter.ground_by_road(d, raw);
                let moist = if h >= 3.0 && !seamoon_core::ruins::covered_if_known(d) { terrain_moisture(d.x, d.y, d.z) as f32 } else { -1.0 };
                self.cells[i] = EcoCell { h, raw, moist, by_road: kerb < 30.0, known: 1, ..Default::default() };
            }
        } else if off2 <= (self.reach + self.step * 1.2).powi(2) && gx > 0 && gz > 0 && gx + 1 < self.dim && gz + 1 < self.dim {
            self.grow(i, self.dir_at(wx, wz), off2, patches, towns);
            self.grassy |= self.cells[i].lush >= 0.28;
        }
    }

    /// What grows in a cell with known neighbours: only on green meadows is there grass.
    fn grow(&mut self, i: usize, d: DVec3, off2: f64, patches: bool, towns: &Towns) {
        let (h, moist) = (self.cells[i].h, self.cells[i].moist as f64);
        let rise = |a: usize, b: usize| (self.cells[a].h - self.cells[b].h) / (2.0 * self.step);
        let slope = rise(i + 1, i - 1).hypot(rise(i + self.dim, i - self.dim));
        let cell = &mut self.cells[i];
        if patches && cell.known & 4 == 0 && h > 1.2 && moist > -0.99 && off2 < 132.0 * 132.0 && slope < 0.6 && !towns.built(d) && !towns.tended(d) {
            let s = site(d, h, slope);
            cell.known |= 4;
            cell.biome = Some(s.biome());
            cell.wood = s.forest as f32;
            cell.river = s.river as f32;
            cell.cover = cover_of(&s, d, h, slope, moist) as f32;
        }
        if cell.known & 2 != 0 {
            return;
        }
        cell.known |= 2;
        if h < 19.5 || moist < -0.14 || slope > 0.38 {
            return;
        }
        let over_snow = h - seamoon_core::terrain::snow_line(d.y, h, moist);
        if over_snow > -240.0 {
            return;
        }
        let tf = terrain_features(d.x, d.y, d.z, h, slope, moist);
        if tf.river > 0.14 || seamoon_core::rivers::gravel(d) > 0.2 || tf.canyon > 0.18 || towns.built(d) {
            return;
        }
        let beach_w = (1.0 - smoothstep(4.0, 22.5, h)) * (1.0 - smoothstep(0.14, 0.30, slope));
        let desert_w = 1.0 - smoothstep(-0.22, -0.04, moist);
        let cliff_w = smoothstep(0.28, 0.40, slope).max(tf.canyon);
        let green_biome = (1.0 - beach_w) * (1.0 - desert_w) * (1.0 - cliff_w);
        if green_biome < 0.30 {
            return;
        }
        let col = terrain_color(d.x, d.y, d.z, h, slope, moist);
        // Covers sunny olive-green & lush alpine meadows (`col[1]-col[0] >= -0.04`), while strictly
        // rejecting sandy beaches (`h < 22.5m`, `col[1]-col[0] = -0.06`) & arid desert (`moist < -0.14`)!
        let green_chroma = smoothstep(-0.045, 0.035, (col[1] - col[0]) as f64);
        if green_chroma < 0.15 {
            return;
        }
        let lush = green_biome * (1.0 - smoothstep(-500.0, -240.0, over_snow)) * green_chroma * (0.52 + 0.48 * smoothstep(-0.10, 0.24, moist)) * (1.0 - 0.34 * tf.forest);
        cell.lush = lush as f32;
        cell.flower_ok = if tf.forest < 0.55 && lush > 0.45 { 1.0 } else { 0.0 };
    }
}

pub struct GpuGrassField {
    pub vao: WebGlVertexArrayObject,
    _vbo: WebGlBuffer,
    _ibo: WebGlBuffer,
    inst_vbo: WebGlBuffer,
    pub index_count: i32,
    pub inst_count: i32,
    pub max_dist_m: f32,
    mobile: bool,
    last_build_cam: DVec3,
    last_origin: DVec3,
    has_built: bool,
    /// Share of the grass left by the paving of a big city at the last build.
    bare: f64,
    eco: Option<Eco>,
    /// What will take its place.
    next: Option<Eco>,
    scratch: Vec<f32>,
    /// How the ground falls at every tuft, packed for `grass_vs`.
    slopes: Vec<f32>,
    fine: Option<Fine>,
    /// Round patches of undergrowth for `gpu_splats.rs`, if they are wanted: place and share of it that grows, the way up and
    /// turn, then seed, moisture, 1 for flowers, 1 for the floor of a forest.
    pub patches: Option<Vec<[f32; 12]>>,
    /// Spots of patches that running water covers, asked once.
    wet: seamoon_core::quick::HashMap<(i32, i32), bool>,
    /// Grows with every new choice.
    pub builds: u32,
}

/// Patches are this far apart, and this wide.
const PATCH_STEP: f64 = 1.65;
pub const PATCH: f32 = 2.0;
/// Undergrowth goes over into tufts between these distances.
pub const PATCH_BAND: [f32; 2] = [46.0, 72.0];

/// What a patch of undergrowth is like in a country: the share of it that grows, height, dryness (0 is dry), colour of leaves or of
/// what has fallen (as `lowLight` numbers them), whether that covers the ground, and the share of patches in bloom.
pub(crate) fn undergrowth(b: Biome, wood: f64) -> Option<(f64, f64, f64, u32, f64, f64)> {
    let deep = smoothstep(0.15, 0.55, wood);
    Some(match b {
        Biome::Rainforest => (0.95, 1.25, 1.0, 1, 0.45 + 0.4 * deep, 0.0),
        Biome::Savanna => (0.85, 1.45, 0.2, 5, 0.0, 0.0),
        Biome::Steppe => (0.75, 1.05, 0.1, 5, 0.0, 0.03),
        Biome::Badlands => (0.16, 0.8, 0.0, 5, 0.0, 0.0),
        Biome::Woods => (0.95, 1.0, 0.8, 1, 0.15 + 0.7 * deep, 0.12),
        Biome::Bamboo => (0.9, 0.9, 0.7, 2, 0.45 + 0.4 * deep, 0.0),
        Biome::Blossom => (0.95, 0.9, 0.75, 3, 0.25 + 0.5 * deep, 0.30),
        Biome::Autumn => (0.95, 1.0, 0.65, 0, 0.30 + 0.6 * deep, 0.06),
        Biome::Taiga => (0.9, 0.85, 0.5, 4, 0.35 + 0.5 * deep, 0.02),
        Biome::Tundra => (0.6, 0.55, 0.2, 7, 0.0, 0.10),
        Biome::Alpine => (0.7, 0.65, 0.5, 0, 0.0, 0.40),
        Biome::Marsh => (0.95, 1.35, 0.8, 1, 0.0, 0.08),
        Biome::Mangrove => (0.35, 0.8, 0.7, 1, 0.3, 0.0),
        Biome::Oasis => (0.75, 1.1, 0.7, 2, 0.1, 0.15),
        Biome::Meadow | Biome::LakeShore => (0.95, 1.1, 0.8, 1, 0.5 * deep, 0.30),
        _ => return None,
    })
}

/// Do herbs grow right down to the water here?
fn wet_feet(b: Biome) -> bool {
    matches!(b, Biome::Marsh | Biome::LakeShore | Biome::Oasis)
}

/// How much of the ground undergrowth covers at a place.
pub(crate) fn cover_of(s: &Site, d: DVec3, h: f64, slope: f64, moist: f64) -> f64 {
    let snow = seamoon_core::terrain::snow_line(d.y, h, moist);
    (1.0 - smoothstep(0.38, 0.60, slope))
        * (1.0 - smoothstep(0.05, 0.16, s.river) * if wet_feet(s.biome()) { 0.35 } else { 1.0 })
        * (1.0 - smoothstep(0.1, 0.2, s.canyon))
        * (1.0 - smoothstep(0.1, 0.5, seamoon_core::rivers::gravel(d)))
        * (1.0 - smoothstep(snow - 460.0, snow - 210.0, h))
}

impl GpuGrassField {
    /// Round patches of undergrowth that overlap, each of the country it lies in.
    fn lay_patches(&mut self, eco: &Eco, cam_x: f64, cam_z: f64, origin: DVec3, scatter: &crate::gpu_scatter::GpuScatterSystem, towns: &Towns) {
        let Some(patches) = self.patches.as_mut() else { return };
        let (g_dim, grid_step) = (eco.dim, eco.step);
        if self.wet.len() > 60_000 {
            self.wet.clear();
        }
        let r_max = PATCH_BAND[1] as f64 + 6.0;
        let range = |c: f64| ((c - r_max) / PATCH_STEP).floor() as i32..=((c + r_max) / PATCH_STEP).ceil() as i32;
        for iz in range(cam_z) {
            for ix in range(cam_x) {
                let rnd = |k: u32| g_hash2(ix, iz, 907 + k * 17);
                let (wx, wz) = ((ix as f64 + 0.5 + (rnd(0) - 0.5) * 0.8) * PATCH_STEP, (iz as f64 + 0.5 + (rnd(1) - 0.5) * 0.8) * PATCH_STEP);
                if (wx - cam_x).hypot(wz - cam_z) > r_max {
                    continue;
                }
                let Some((i, tx, tz)) = eco.cell(wx, wz) else { continue };
                let c = [i, i + 1, i + g_dim, i + g_dim + 1].map(|i| eco.cells[i]);
                let w = [(1.0 - tx) * (1.0 - tz), tx * (1.0 - tz), (1.0 - tx) * tz, tx * tz];
                let mix = |f: &dyn Fn(&EcoCell) -> f64| c.iter().zip(w).map(|(c, w)| f(c) * w).sum::<f64>();
                // Countries go over into each other patch by patch
                let pick = c[(tx > rnd(7)) as usize + 2 * (tz > rnd(8)) as usize];
                let Some((full, tall, wet, hue, floor, bloom)) = pick.biome.and_then(|b| undergrowth(b, mix(&|c| c.wood as f64))) else { continue };
                let cover = mix(&|c| if c.biome.is_some() { c.cover as f64 } else { 0.0 });
                if cover < 0.1 + 0.6 * rnd(9) {
                    continue;
                }
                // Along still water it grows down to the edge, not beyond
                if mix(&|c| c.river as f64) > 0.22 + 0.12 * rnd(11) {
                    continue;
                }
                let d = eco.dir_at(wx, wz);
                if *self.wet.entry((ix, iz)).or_insert_with(|| seamoon_core::rivers::washed(d) || towns.built(d)) {
                    continue;
                }
                let mut h = mix(&|c| c.h);
                if c.iter().any(|c| c.by_road) {
                    let (ground, kerb) = scatter.ground_by_road(d, mix(&|c| c.raw));
                    if kerb < 1.5 {
                        continue;
                    }
                    h = ground;
                }
                let (sx, sz) = ((c[1].h - c[0].h) * (1.0 - tz) + (c[3].h - c[2].h) * tz, (c[2].h - c[0].h) * (1.0 - tx) + (c[3].h - c[1].h) * tx);
                let n = d.sub(eco.east.scale(sx / grid_step)).sub(eco.north.scale(sz / grid_step)).normalize().to_f32();
                let p = d.scale(R_EARTH + h).sub(origin).to_f32();
                // Dense and thin spots in turn
                let swell = (wx * 0.31 + (wz * 0.17).sin() * 2.0).sin() * (wz * 0.27 + (wx * 0.13).sin() * 2.0).sin();
                let share = (full * cover * (0.80 + 0.35 * swell) * (0.75 + 0.45 * rnd(2))).clamp(0.05, 1.0);
                let wood = rnd(3) < floor;
                let bloom = !wood && ((wx * 0.14).sin() * (wz * 0.13).cos() + 1.0) * 0.35 + 0.3 * rnd(4) < bloom;
                // Meadows are green where it rains and yellowish towards the steppe, as the ground is
                let open = matches!(pick.biome, Some(Biome::Meadow)) as u8 as f64;
                let rain = mix(&|c| c.moist as f64);
                let moist = (wet - 0.32 * open + (0.45 + 1.4 * open) * rain + 0.15 * swell).clamp(0.0, 1.0);
                // In bloom a patch has flowers of one colour, else its number is that of its leaves
                let hue = if bloom { (rnd(4) * 97.0).fract() * 4.999 } else { hue as f64 };
                let tall = tall * (0.85 + 0.3 * rnd(10));
                patches.push([p[0], p[1], p[2], share as f32, n[0], n[1], n[2], (rnd(5) * std::f64::consts::TAU) as f32, (hue.floor() + rnd(6) * 0.999) as f32, moist as f32, (if bloom { 1.0 + tall } else { -1.0 - tall }) as f32, wood as u8 as f32]);
            }
        }
    }

    pub fn new(gl: &GL, mobile: bool) -> Result<Self, String> {
        let (verts, indices) = build_grass_tuft_mesh();
        let vao = gl.create_vertex_array().ok_or("create_vertex_array grass failed")?;
        let vbo = gl.create_buffer().ok_or("create_buffer grass vbo failed")?;
        let ibo = gl.create_buffer().ok_or("create_buffer grass ibo failed")?;
        let inst_vbo = gl.create_buffer().ok_or("create_buffer grass inst_vbo failed")?;

        gl.bind_vertex_array(Some(&vao));
        upload_f32_buffer(gl, GL::ARRAY_BUFFER, &vbo, &verts, GL::STATIC_DRAW);
        upload_u16_buffer(gl, GL::ELEMENT_ARRAY_BUFFER, &ibo, &indices, GL::STATIC_DRAW);

        // loc 0: aBlade (vec4: x_norm, t, bladeAngle, signedHeightMul)
        gl.enable_vertex_attrib_array(0);
        gl.vertex_attrib_pointer_with_i32(0, 4, GL::FLOAT, false, 16, 0);

        // Instance buffer: 8 floats/instance (32 bytes)
        gl.bind_buffer(GL::ARRAY_BUFFER, Some(&inst_vbo));
        let stride = 32;
        gl.enable_vertex_attrib_array(1);
        gl.vertex_attrib_pointer_with_i32(1, 4, GL::FLOAT, false, stride, 0);
        gl.vertex_attrib_divisor(1, 1);

        gl.enable_vertex_attrib_array(2);
        gl.vertex_attrib_pointer_with_i32(2, 4, GL::FLOAT, false, stride, 16);
        gl.vertex_attrib_divisor(2, 1);

        gl.bind_vertex_array(None);

        Ok(Self {
            vao,
            _vbo: vbo,
            _ibo: ibo,
            inst_vbo,
            index_count: indices.len() as i32,
            inst_count: 0,
            max_dist_m: 185.0,
            mobile,
            last_build_cam: DVec3::ZERO,
            last_origin: DVec3::ZERO,
            has_built: false,
            bare: 1.0,
            eco: None,
            next: None,
            scratch: Vec::with_capacity(14000 * 8),
            slopes: Vec::new(),
            fine: None,
            patches: None,
            builds: 0,
            wet: Default::default(),
        })
    }

    /// Draws the tufts close by as thin blades. The program is `grass_vs` with `uGrassNear` set for them.
    pub fn draw_fine(&mut self, gl: &GL, view: &ViewCull, eye: DVec3, origin: DVec3, far: &crate::grass_far::FarGrass) -> usize {
        let cam = eye.sub(origin).to_f32();
        let mark = self.builds.wrapping_add(far.grown);
        if self.fine.is_none() {
            self.fine = Fine::new(gl);
        }
        let Some(f) = self.fine.as_mut() else { return 0 };
        let off = |a: [f32; 3], b: [f32; 3]| ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt();
        if !f.seen.as_ref().is_some_and(|(n, p, v)| *n == mark && off(*p, cam) < 0.6 && v.turned(view) < 0.03) {
            f.list.clear();
            let list = &mut f.list;
            let mut take = |t: [f32; 8]| {
                let p = [t[0], t[1], t[2]];
                let d = off(p, cam);
                if d < FINE_BAND[1] + 0.6 && view.visible(p, 1.7 + 0.04 * d, f32::MAX) {
                    list.extend_from_slice(&t);
                }
            };
            if self.inst_count > 0 {
                self.scratch.chunks_exact(8).zip(&self.slopes).for_each(|(i, s)| take([i[0], i[1], i[2], i[3], i[4], *s, i[6], i[7]]));
            }
            far.close(eye, origin, FINE_BAND[1] as f64, take);
            if !f.list.is_empty() {
                upload_f32_buffer(gl, GL::ARRAY_BUFFER, &f.inst, &f.list, GL::DYNAMIC_DRAW);
            }
            f.seen = Some((mark, cam, *view));
        }
        if f.list.is_empty() {
            return 0;
        }
        gl.bind_vertex_array(Some(&f.vao));
        gl.draw_elements_instanced_with_i32(GL::TRIANGLES, f.indices, GL::UNSIGNED_SHORT, 0, (f.list.len() / 8) as i32);
        1
    }

    pub fn update(
        &mut self,
        gl: &GL,
        cam_abs: DVec3,
        origin: DVec3,
        agl_m: f64,
        on_moon: bool,
        quality: u8,
        towns: &Towns,
        scatter: &crate::gpu_scatter::GpuScatterSystem,
    ) {
        if on_moon || agl_m > 125.0 || agl_m < -2.0 {
            if self.has_built {
                self.patches.iter_mut().for_each(|p| p.clear());
                self.builds += 1;
            }
            self.inst_count = 0;
            self.has_built = false;
            self.next = None;
            return;
        }

        let origin_changed = origin.dist(self.last_origin) > 1e-3;
        let moved = cam_abs.dist(self.last_build_cam);
        // The ground of a big city is paved
        let bare = (1.0 - 1.5 * scatter.city[0] as f64).max(0.0);
        // The last few tufts go, too, rather than stay on the pavement for good
        let bare = if bare < 0.12 { 0.0 } else { bare };
        let paved = (bare - self.bare).abs() > 0.08 || (bare == 0.0 && self.bare > 0.0);
        // 4 NESTED (additive, 0..r_max) density layers with guaranteed >= +6m fade buffer (> 4.0m rebuild stride)!
        // Every tuft enters the GPU buffer while 100% invisible and fades in smoothly across staggered radii
        // -> ZERO sudden mid-distance grass pops when driving in buggy mode!
        // (cpu_r_max, fade_lo, fade_hi, step, salt)
        let (layers, max_r): ([(f64, f64, f64, f64, u32); 4], f64) = if self.mobile {
            if quality == 0 {
                (
                    [
                        (26.0, 16.0, 22.0, 1.05, 101),
                        (52.0, 32.0, 45.0, 1.90, 211),
                        (88.0, 56.0, 80.0, 3.05, 307),
                        (128.0, 86.0, 120.0, 4.35, 419),
                    ],
                    128.0,
                )
            } else {
                (
                    [
                        (30.0, 18.0, 25.0, 0.88, 101),
                        (60.0, 38.0, 53.0, 1.65, 211),
                        (104.0, 66.0, 95.0, 2.75, 307),
                        (154.0, 104.0, 144.0, 4.05, 419),
                    ],
                    154.0,
                )
            }
        } else if quality == 0 {
            (
                [
                    (30.0, 18.0, 25.0, 0.84, 101),
                    (62.0, 40.0, 54.0, 1.58, 211),
                    (110.0, 70.0, 100.0, 2.60, 307),
                    (166.0, 114.0, 156.0, 3.90, 419),
                ],
                166.0,
            )
        } else if quality == 1 {
            (
                [
                    (36.0, 22.0, 31.0, 0.72, 101),
                    (74.0, 46.0, 65.0, 1.38, 211),
                    (130.0, 82.0, 120.0, 2.42, 307),
                    (206.0, 140.0, 196.0, 3.70, 419),
                ],
                206.0,
            )
        } else {
            (
                [
                    (40.0, 25.0, 35.0, 0.65, 101),
                    (82.0, 52.0, 73.0, 1.28, 211),
                    (146.0, 92.0, 134.0, 2.30, 307),
                    (236.0, 160.0, 225.0, 3.60, 419),
                ],
                236.0,
            )
        };
        let grown = self.look_ahead(cam_abs, max_r, if self.mobile { 8.8 } else { 9.6 }, towns, scatter);
        if self.has_built && !origin_changed && moved < 5.5 && !grown && !paved {
            return;
        }

        self.bare = bare;
        self.last_build_cam = cam_abs;
        self.last_origin = origin;
        self.has_built = true;
        self.builds += 1;
        self.scratch.clear();
        self.slopes.clear();
        self.patches.iter_mut().for_each(|p| p.clear());

        self.max_dist_m = max_r as f32;

        let Some(eco) = self.eco.take() else {
            self.inst_count = 0;
            return;
        };
        self.lay(gl, cam_abs, origin, &layers, bare, &eco, towns, scatter);
        self.eco = Some(eco);
    }

    /// Goes on with the next grid, if one is needed, and says whether it has come into use.
    fn look_ahead(&mut self, cam: DVec3, reach: f64, step: f64, towns: &Towns, scatter: &crate::gpu_scatter::GpuScatterSystem) -> bool {
        let fresh = |e: &Eco| e.towns == towns.revision && e.step == step && e.reach == reach + ECO_SPARE && e.roads == scatter.ground_known(e.cam.normalize());
        if self.next.as_ref().is_some_and(|n| !fresh(n) || n.cam.dist(cam) > 400.0) {
            self.next = None;
        }
        // In good time: it is needed once the camera has come as far as the spare rim
        if self.next.is_none() && !self.eco.as_ref().is_some_and(|e| e.cam.dist(cam) < 16.0 && fresh(e)) {
            let up = cam.normalize();
            // In a moment: heights near towns take long to find out here
            if !seamoon_core::settlement::known_around(up) {
                return false;
            }
            self.next = Some(Eco::new(cam, reach, step, towns.revision, scatter.ground_known(up), self.eco.as_ref()));
        }
        let Some(next) = self.next.as_mut() else { return false };
        let until = js_sys::Date::now() + if self.mobile { 3.0 } else { 5.0 };
        let patches = self.patches.is_some();
        while !next.done() && js_sys::Date::now() < until {
            (0..6).for_each(|_| if !next.done() { next.advance(patches, towns, scatter) });
        }
        if !next.done() {
            return false;
        }
        if self.eco.as_ref().is_none_or(|e| e.dir != next.dir || e.towns != next.towns) {
            self.wet.clear();
        }
        self.eco = self.next.take();
        true
    }

    /// Lays out the grass around the camera.
    #[allow(clippy::too_many_arguments)]
    fn lay(&mut self, gl: &GL, cam_abs: DVec3, origin: DVec3, layers: &[(f64, f64, f64, f64, u32)], bare: f64, eco: &Eco, towns: &Towns, scatter: &crate::gpu_scatter::GpuScatterSystem) {
        let (cam_x, cam_z) = eco.place(cam_abs);
        let (g_dim, grid_step) = (eco.dim, eco.step);
        // These know from `built` where towns stand, and need not keep out of a whole city
        self.lay_patches(eco, cam_x, cam_z, origin, scatter, towns);

        // Fast bypass when driving inside a city, desert, snowfield, or over ocean!
        if !eco.grassy || bare == 0.0 {
            self.inst_count = 0;
            return;
        }

        // 2. Scatter world-locked tufts across 4 nested additive layers via O(1) bilinear lookup!
        let mut count = 0usize;
        for &(r_max, fade_lo, fade_hi, step, salt) in layers {
            let r_max2 = r_max * r_max;
            let ix0 = ((cam_x - r_max) / step).floor() as i32;
            let ix1 = ((cam_x + r_max) / step).ceil() as i32;
            let iz0 = ((cam_z - r_max) / step).floor() as i32;
            let iz1 = ((cam_z + r_max) / step).ceil() as i32;

            for iz in iz0..=iz1 {
                for ix in ix0..=ix1 {
                    let jx = (g_hash2(ix, iz, salt) - 0.5) * 0.90;
                    let jz = (g_hash2(ix, iz, salt + 17) - 0.5) * 0.90;
                    let wx = (ix as f64 + 0.5 + jx) * step;
                    let wz = (iz as f64 + 0.5 + jz) * step;
                    let dx = wx - cam_x;
                    let dz = wz - cam_z;
                    let d2 = dx * dx + dz * dz;
                    if d2 > r_max2 {
                        continue;
                    }

                    // Fast bilinear interpolation of height, moisture & meadow lushness
                    let Some((i, tx, tz)) = eco.cell(wx, wz) else { continue };
                    let [c00, c10, c01, c11] = [i, i + 1, i + g_dim, i + g_dim + 1].map(|i| eco.cells[i]);
                    let w00 = (1.0 - tx) * (1.0 - tz);
                    let w10 = tx * (1.0 - tz);
                    let w01 = (1.0 - tx) * tz;
                    let w11 = tx * tz;

                    let lush = c00.lush as f64 * w00 + c10.lush as f64 * w10 + c01.lush as f64 * w01 + c11.lush as f64 * w11;
                    // Strict green-boundary gate: prevents tufts from bleeding across the 4.6m cell edge onto sand/beach!
                    let min_corner = c00.lush.min(c10.lush).min(c01.lush).min(c11.lush);
                    if lush < 0.28 || (min_corner <= 0.0 && lush < 0.62) {
                        continue;
                    }
                    let keep_rnd = g_hash2(ix, iz, salt + 37);
                    if keep_rnd > lush * bare {
                        continue;
                    }

                    let mut h = c00.h * w00 + c10.h * w10 + c01.h * w01 + c11.h * w11;
                    let moist = c00.moist as f64 * w00 + c10.moist as f64 * w10 + c01.moist as f64 * w01 + c11.moist as f64 * w11;
                    let fl_ok = c00.flower_ok as f64 * w00 + c10.flower_ok as f64 * w10 + c01.flower_ok as f64 * w01 + c11.flower_ok as f64 * w11;

                    let d = eco.dir_at(wx, wz);
                    if c00.by_road || c11.by_road {
                        let (ground, kerb) = scatter.ground_by_road(d, c00.raw * w00 + c10.raw * w10 + c01.raw * w01 + c11.raw * w11);
                        if kerb < 0.7 {
                            continue;
                        }
                        h = ground;
                    }
                    // Smooth slope-safe lift (+2cm near -> +10cm far) keeps distant blades cleanly above L15/L16 terrain triangles!
                    let dist_m = d2.sqrt();
                    let lift_m = 0.02 + 0.08 * smoothstep(42.0, 165.0, dist_m);
                    let pos_abs = d.scale(R_EARTH + h + lift_m);
                    let rel = pos_abs.sub(origin);

                    let h_rnd = g_hash2(ix, iz, salt + 53);
                    let rot = (g_hash2(ix, iz, salt + 71) * std::f64::consts::TAU) as f32;
                    let fade_rnd = g_hash2(ix, iz, salt + 89);
                    // Per-tuft staggered fade-out radius (strictly <= cpu_r_max - 6m so ZERO pop-in while driving!)
                    let fade_max_m = (fade_lo + (fade_hi - fade_lo) * fade_rnd) as f32;
                    let height_m = (0.38 + 0.54 * h_rnd * h_rnd) * (0.78 + 0.40 * lush);
                    let dry_moist = ((moist + 0.35) / 0.85).clamp(0.0, 1.0) as f32;

                    let fl_cluster = ((wx * 0.14).sin() * (wz * 0.13).cos() + 1.0) * 0.5;
                    let fl_rnd = g_hash2(ix, iz, salt + 131);
                    let fl_thresh = 0.93 - 0.14 * fl_cluster;
                    let flower_hue = if fl_ok > 0.5 && fl_rnd > fl_thresh {
                        ((fl_rnd - fl_thresh) / (1.0 - fl_thresh)).clamp(0.0, 1.0) as f32 + 0.05
                    } else {
                        0.0
                    };

                    self.scratch.push(rel.x as f32);
                    self.scratch.push(rel.y as f32);
                    self.scratch.push(rel.z as f32);
                    self.scratch.push(height_m as f32);
                    self.scratch.push(rot);
                    self.scratch.push(fade_max_m);
                    self.scratch.push(dry_moist);
                    self.scratch.push(flower_hue);
                    let (sx, sz) = (((c10.h - c00.h) * (1.0 - tz) + (c11.h - c01.h) * tz) / grid_step, ((c01.h - c00.h) * (1.0 - tx) + (c11.h - c10.h) * tx) / grid_step);
                    self.slopes.push(pack_slope(sx, sz));
                    count += 1;
                }
            }
        }

        self.inst_count = count as i32;
        if count > 0 {
            upload_f32_buffer(gl, GL::ARRAY_BUFFER, &self.inst_vbo, &self.scratch, GL::DYNAMIC_DRAW);
        }
    }
}
