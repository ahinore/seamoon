//! Cyberpunk megacity layer: footprint packing + facade-mounted megastructures.
//!
//! `scatter.rs` places the towers; this module (1) provides the oriented-box overlap test that lets
//! towers stand wall-to-wall (bounding circles waste ~half of every block) and (2) hangs the vertical
//! detail on them: storey-high blade signs, animated billboards, rooftop sign frames, pipework,
//! and multi-level skybridges between neighbouring towers.

use crate::hero_building::archetype_envelope;
use crate::landmarks::LmBuilder;
use crate::math::DVec3;
use crate::noise::hash3a;
use crate::road_net::tangent_to_dir;
use crate::terrain::R_EARTH;

/// One placed tower in cell-tangent coordinates (`x` = east, `z` = north, metres).
#[derive(Clone, Copy, Debug)]
pub struct NeonLot {
    pub x: f64,
    pub z: f64,
    pub width: f64,
    pub height: f64,
    pub rot: f64,
    pub base_h: f64,
    pub arch: u8,
    /// Carries the roof of its culture, so there is no room for a sign up there.
    pub roofed: bool,
}

impl NeonLot {
    /// Local `+x` / `+z` axes in `(east, north)`; matches the instance frame in `voxel_bldg_vs`.
    #[inline]
    pub fn axes(&self) -> ([f64; 2], [f64; 2]) {
        let (s, c) = self.rot.sin_cos();
        ([c, -s], [-s, -c])
    }

    pub fn corners(&self, grow: f64) -> [(f64, f64); 4] {
        let h = self.width * 0.5 + grow;
        let (ax, az) = self.axes();
        [(-h, -h), (h, -h), (h, h), (-h, h)]
            .map(|(u, v)| (self.x + ax[0] * u + az[0] * v, self.z + ax[1] * u + az[1] * v))
    }

    /// Separating-axis test between two square footprints kept `pad` metres apart.
    pub fn overlaps(&self, o: &NeonLot, pad: f64) -> bool {
        let (dx, dz) = (o.x - self.x, o.z - self.z);
        let (ha, hb) = (self.width * 0.5, o.width * 0.5);
        let reach = (ha + hb) * std::f64::consts::SQRT_2 + pad;
        if dx * dx + dz * dz > reach * reach {
            return false;
        }
        let (a0, a1) = self.axes();
        let (b0, b1) = o.axes();
        [a0, a1, b0, b1].iter().all(|ax| {
            let ext = |h: f64, p: [f64; 2], q: [f64; 2]| {
                h * ((p[0] * ax[0] + p[1] * ax[1]).abs() + (q[0] * ax[0] + q[1] * ax[1]).abs())
            };
            (dx * ax[0] + dz * ax[1]).abs() < ext(ha, a0, a1) + ext(hb, b0, b1) + pad
        })
    }

    /// Does the square footprint come within `r` metres of a point?
    pub fn hits_circle(&self, x: f64, z: f64, r: f64) -> bool {
        let (ax, az) = self.axes();
        let (dx, dz) = (x - self.x, z - self.z);
        let h = self.width * 0.5;
        let u = ((dx * ax[0] + dz * ax[1]).abs() - h).max(0.0);
        let v = ((dx * az[0] + dz * az[1]).abs() - h).max(0.0);
        u * u + v * v < r * r
    }
}

/// Raised pavement along one street chord: end points `[x, z, street height]`, offset of the deck
/// centreline from the street axis, and whether a footbridge crosses at mid-block.
#[derive(Clone, Copy, Debug)]
pub struct WalkDeck {
    pub a: [f64; 3],
    pub b: [f64; 3],
    pub off: f64,
    pub crossing: bool,
}

const WALK_H: f64 = 6.6;

/// Uniform bucket grid over placed towers, so packing ~1000 of them per cell stays linear.
#[derive(Default)]
pub struct LotGrid {
    pub lots: Vec<NeonLot>,
    pub walks: Vec<WalkDeck>,
    /// Culture of the city, which has its favourite colours.
    pub culture: u8,
    buckets: std::collections::HashMap<(i32, i32), Vec<u32>>,
}

impl LotGrid {
    /// At least the widest tower's diagonal, so overlap queries only need the 3x3 neighbourhood.
    const CELL: f64 = 56.0;

    fn key(x: f64, z: f64) -> (i32, i32) {
        ((x / Self::CELL).floor() as i32, (z / Self::CELL).floor() as i32)
    }

    pub fn push(&mut self, lot: NeonLot) {
        self.buckets.entry(Self::key(lot.x, lot.z)).or_default().push(self.lots.len() as u32);
        self.lots.push(lot);
    }

    /// Towers whose centres lie within `reach` metres (conservatively: whole buckets).
    pub fn near(&self, x: f64, z: f64, reach: f64) -> impl Iterator<Item = (usize, &NeonLot)> + '_ {
        let (cx, cz) = Self::key(x, z);
        let r = (reach / Self::CELL).ceil() as i32;
        (-r..=r)
            .flat_map(move |dz| (-r..=r).map(move |dx| (cx + dx, cz + dz)))
            .filter_map(|k| self.buckets.get(&k))
            .flatten()
            .map(|&i| (i as usize, &self.lots[i as usize]))
    }
}

/// Flat facade band usable for mounting: `(half_x, half_z, y0, y1)` as fractions of width / height.
/// Matches the shaft voxels of each archetype so nothing floats or sinks into a setback.
fn facade_band(arch: u8) -> Option<(f64, f64, f64, f64)> {
    match arch {
        0 => Some((0.417, 0.417, 0.16, 0.47)),
        1 => Some((0.333, 0.333, 0.24, 0.86)),
        2 => Some((0.417, 0.417, 0.30, 0.76)),
        3 => Some((0.400, 0.400, 0.32, 0.60)),
        7 => Some((0.500, 0.333, 0.20, 0.80)),
        12 => Some((0.357, 0.357, 0.22, 0.60)),
        13 => Some((0.417, 0.417, 0.10, 0.84)),
        15 => Some((0.500, 0.500, 0.08, 0.26)),
        // Monuments with a plain shaft
        19 => Some((0.460, 0.460, 0.05, 0.28)),
        21 => Some((0.476, 0.476, 0.05, 0.32)),
        _ => None,
    }
}

const NEON: [[f32; 3]; 6] = [
    [1.00, 0.08, 0.52], // hot magenta
    [0.05, 0.78, 1.00], // electric cyan
    [0.52, 0.16, 1.00], // ultraviolet
    [1.00, 0.46, 0.07], // sodium amber
    [0.12, 1.00, 0.58], // acid jade
    [1.00, 0.12, 0.12], // signal red
];

/// Emission ids understood by `prop_fs`.
/// Two colours dominate in every culture, the others are accents.
const NEON_TASTE: [[usize; 10]; 8] = [
    [0, 5, 0, 1, 5, 3, 0, 1, 4, 5],
    [3, 1, 3, 1, 3, 1, 2, 3, 4, 3],
    [4, 3, 4, 3, 5, 4, 3, 0, 4, 1],
    [1, 2, 1, 2, 1, 2, 1, 0, 2, 5],
    [3, 0, 3, 0, 5, 3, 0, 2, 3, 0],
    [0, 1, 0, 1, 2, 3, 0, 1, 4, 5],
    [3, 5, 3, 5, 3, 4, 5, 3, 0, 4],
    [4, 1, 4, 1, 1, 4, 2, 4, 1, 0],
];
const EMIS_TUBE: f32 = 9.0;
const EMIS_BEACON: f32 = 8.0;
const EMIS_SCREEN: f32 = 15.0;
const EMIS_TEXT: f32 = 16.0;

/// Shop names lettered into the runtime sign atlas (one word per atlas row, at most 8 characters).
pub const SIGN_WORDS: [&str; 16] = [
    "ネオン酒場", "ラーメン", "電脳街", "カラオケ", "ホテル月海", "薬局", "サイバー", "居酒屋",
    "質屋", "義体修理", "銭湯", "麻雀荘", "シームーン", "寿司", "夜市", "量子通信",
];
/// `id = palette + 10 * word + 1000 * horizontal`, decoded by `prop_fs`.
fn sign_id(pal: usize, word: usize, horizontal: bool) -> f32 {
    (pal + 10 * word + if horizontal { 1000 } else { 0 }) as f32
}

#[derive(Default)]
pub struct NeonMesh {
    pub verts: Vec<f32>,
    pub indices: Vec<u32>,
    pub lights: Vec<[f32; 4]>,
    pub bridges: usize,
}

/// Build all facade megastructures for one L13 cell. `max_verts` bounds memory on phones.
pub fn build_neon_megastructures(
    grid: &LotGrid,
    cell_dir: DVec3,
    cell_center: DVec3,
    east: DVec3,
    north: DVec3,
    seed: i32,
    max_verts: usize,
) -> NeonMesh {
    let mut out = NeonMesh::default();
    let lots = &grid.lots;
    let stride = crate::street_props::PROP_VERTEX_STRIDE;
    let steel = [0.10, 0.11, 0.14];
    let rust = [0.21, 0.14, 0.11];

    let frame = |x: f64, z: f64, h: f64, f: [f64; 2]| {
        let up = tangent_to_dir(cell_dir, east, north, x, z);
        let fwd = east.scale(f[0]).add(north.scale(f[1]));
        let fwd = fwd.sub(up.scale(fwd.dot(up))).normalize();
        (up.scale(R_EARTH + h).sub(cell_center), fwd.cross(up).normalize(), up, fwd)
    };

    // 0. Pedestrian decks: slab, lit edge, parapet and columns, following the street gradient.
    for (i, w) in grid.walks.iter().enumerate() {
        if out.verts.len() / stride + 700 > max_verts / 3 {
            break;
        }
        let (dx, dz) = (w.b[0] - w.a[0], w.b[1] - w.a[1]);
        let len = dx.hypot(dz);
        let mid_h = (w.a[2] + w.b[2]) * 0.5;
        let (o, right, up, fwd) = frame((w.a[0] + w.b[0]) * 0.5, (w.a[1] + w.b[1]) * 0.5, mid_h, [dx / len, dz / len]);
        let mut m = LmBuilder { verts: &mut out.verts, indices: &mut out.indices, lights: &mut out.lights, origin: o, right, up, fwd };
        let (half, grade) = (len * 0.5 - 2.5, (w.b[2] - w.a[2]) / len);
        let col = NEON[i % 2];
        for side in [-1.0, 1.0] {
            let quad = |m: &mut LmBuilder, a: [f64; 2], b: [f64; 2], n: DVec3, c: [f32; 3], e: f32| {
                let p = |q: [f64; 2], z: f64| m.pt(side * (w.off + q[0]), WALK_H + q[1] + grade * z, z);
                let (p0, p1, p2, p3) = (p(a, -half), p(b, -half), p(b, half), p(a, half));
                m.push_quad(p0, p1, p2, p3, n, c, e);
            };
            let out_n = right.scale(side);
            quad(&mut m, [-1.7, 0.0], [1.6, 0.0], up, [0.20, 0.21, 0.24], 0.0);
            quad(&mut m, [-1.7, -0.45], [1.6, -0.45], up.neg(), [0.10, 0.11, 0.13], 0.0);
            quad(&mut m, [-1.7, -0.45], [-1.7, 1.0], out_n.neg(), steel, 0.0);
            quad(&mut m, [-1.66, 0.0], [-1.66, 1.0], out_n, steel, 0.0);
            quad(&mut m, [-1.74, -0.32], [-1.74, -0.12], out_n.neg(), col, EMIS_TUBE);
            quad(&mut m, [1.6, -0.45], [1.6, 0.0], out_n, steel, 0.0);
            let n = (len / 15.0).ceil() as i32;
            for k in 0..=n {
                let z = -half + 2.0 * half * k as f64 / n as f64;
                let (x, y) = (side * w.off, grade * z);
                m.add_box(x - 0.22, x + 0.22, y - 1.0, y + WALK_H - 0.4, z - 0.22, z + 0.22, steel, 0.0);
            }
        }
        if w.crossing {
            m.add_box(-w.off, w.off, WALK_H - 0.45, WALK_H - 0.02, -1.5, 1.5, [0.18, 0.19, 0.22], 0.0);
            for z in [-1.5, 1.5] {
                m.add_box(-w.off + 1.6, w.off - 1.6, WALK_H, WALK_H + 1.0, z - 0.05, z + 0.05, steel, 0.0);
                m.add_box(-w.off + 1.6, w.off - 1.6, WALK_H - 0.34, WALK_H - 0.14, z - 0.09, z + 0.09, NEON[1 - i % 2], EMIS_TUBE);
            }
            m.push_light(0.0, WALK_H - 1.2, 0.0, 3.0 + if i % 2 == 0 { 1.0 } else { 4.0 });
        }
    }

    // 1. Skybridges first (they define the skyline connectivity and must never be starved of budget).
    for i in 0..lots.len() {
        let a = &lots[i];
        if a.height < 34.0 || facade_band(a.arch).is_none() {
            continue;
        }
        let mut links = 0;
        for (j, b) in grid.near(a.x, a.z, 74.0).filter(|&(j, _)| j > i) {
            if links >= 2 || out.verts.len() / stride + 600 > max_verts {
                break;
            }
            if b.height < 34.0 || facade_band(b.arch).is_none() {
                continue;
            }
            let (dx, dz) = (b.x - a.x, b.z - a.z);
            let d = dx.hypot(dz);
            let gap = d - (a.width + b.width) * 0.42;
            if !(4.0..34.0).contains(&gap) {
                continue;
            }
            let r = hash3a(i as i32, j as i32, 7, seed);
            if r > 0.42 {
                continue;
            }
            // A bridge may only cross open air: reject if a third tower stands in the corridor.
            let blocked = grid.near(a.x + dx * 0.5, a.z + dz * 0.5, 74.0).any(|(k, c)| {
                if k == i || k == j {
                    return false;
                }
                let t = (((c.x - a.x) * dx + (c.z - a.z) * dz) / (d * d)).clamp(0.0, 1.0);
                (a.x + dx * t - c.x).hypot(a.z + dz * t - c.z) < c.width * 0.72 + 2.5
            });
            if blocked {
                continue;
            }
            let low_top = |l: &NeonLot| l.base_h + l.height * facade_band(l.arch).map_or(0.0, |f| f.3);
            let lo = a.base_h.max(b.base_h) + 13.0;
            let hi = low_top(a).min(low_top(b)) - 5.0;
            if hi <= lo {
                continue;
            }
            let (o, right, up, fwd) = frame(a.x + dx * 0.5, a.z + dz * 0.5, 0.0, [dx / d, dz / d]);
            let mut m = LmBuilder { verts: &mut out.verts, indices: &mut out.indices, lights: &mut out.lights, origin: o, right, up, fwd };
            let levels = 1 + ((hi - lo) / 26.0).min(2.0) as usize;
            let half = d * 0.5;
            for l in 0..levels {
                let y = lo + (hi - lo) * ((l as f64 + 0.15 + 0.5 * r) / levels as f64);
                let col = NEON[(i + j + l) % NEON.len()];
                m.add_box(-1.9, 1.9, y, y + 0.55, -half, half, steel, 0.0);
                m.add_box(-1.75, 1.75, y + 3.1, y + 3.4, -half, half, steel, 0.0);
                m.add_box(-1.6, 1.6, y + 0.9, y + 2.7, -half, half, [0.15, 0.24, 0.36], 0.45);
                m.add_box(-2.0, -1.86, y + 0.12, y + 0.34, -half, half, col, EMIS_TUBE);
                m.add_box(1.86, 2.0, y + 0.12, y + 0.34, -half, half, col, EMIS_TUBE);
                if l == 0 && y - lo < 22.0 {
                    m.push_light(0.0, y - 1.0, 0.0, 3.0 + ((i + j) % 6) as f32);
                }
            }
            links += 1;
            out.bridges += 1;
        }
    }

    // 2. Per-tower dressing: signs for every tower first, then clutter with whatever budget is left.
    for (pass, (i, lot)) in (0..2).flat_map(|p| lots.iter().enumerate().map(move |l| (p, l))) {
        if out.verts.len() / stride + 300 > max_verts {
            break;
        }
        let Some((fx, fz, f0, f1)) = facade_band(lot.arch) else { continue };
        let rnd = |k: i32| hash3a(i as i32, k, 31, seed);
        let (hx, hz) = (lot.width * fx, lot.width * fz);
        let (y0, y1) = ((lot.height * f0).max(8.5), lot.height * f1);
        let span = y1 - y0;
        let (_, az) = lot.axes();
        let (o, right, up, fwd) = frame(lot.x, lot.z, lot.base_h, az);
        let mut m = LmBuilder { verts: &mut out.verts, indices: &mut out.indices, lights: &mut out.lights, origin: o, right, up, fwd };
        let pick = |v: f64| NEON_TASTE[grid.culture as usize % 8][(v * 10.0) as usize % 10];
        let (pal, pal2) = (pick(rnd(1)), pick(rnd(2)));

        if pass == 1 {
            for k in 0..2 {
                let px = hx * (rnd(40 + k) * 1.7 - 0.85);
                m.add_box(px - 0.18, px + 0.18, 0.0, y1, -hz - 0.42, -hz, rust, 0.0);
            }
            for k in 0..3 {
                let ay = y0 + span * rnd(50 + k);
                let zc = hz * (rnd(60 + k) * 1.5 - 0.75);
                let (x0, x1) = if k % 2 == 0 { (hx, hx + 0.9) } else { (-hx - 0.9, -hx) };
                m.add_box(x0, x1, ay, ay + 0.95, zc - 0.7, zc + 0.7, [0.40, 0.42, 0.43], 0.0);
            }
            continue;
        }

        // Storey-high blade signs projecting over the street from the front corners. Length follows the
        // lettering, so characters stay square whatever the tower height.
        if span > 4.0 {
            for (side, k) in [(-1.0, 3), (1.0, 4), (-1.0, 5), (1.0, 6)] {
                if rnd(k + 100) > 0.74 {
                    continue;
                }
                let word = (rnd(k + 30) * 16.0) as usize % 16;
                let chars = SIGN_WORDS[word].chars().count() as f64;
                let w = (1.5 + 1.9 * rnd(k + 10) * (span / 40.0).min(1.0)).min(span * 0.92 / chars);
                let len = w * chars * 1.04;
                // Bias towards street level, where people actually read them
                let b = y0 + (span - len) * rnd(k + 20).powi(2) * 0.85;
                let x = side * if k >= 5 { hx * 0.32 } else { hx - 0.4 };
                let zc = hz + 0.35 + w * 0.5;
                m.add_box(x - 0.13, x + 0.13, b + len, b + len + 0.16, hz, zc + w * 0.5 + 0.08, steel, 0.0);
                let id = sign_id(if k == 3 { pal } else { pal2 }, word, false);
                for s in [-1.0, 1.0] {
                    m.add_panel(x + s * 0.17, zc, b, b + len, right.scale(s), w * 0.5, id, EMIS_TEXT);
                }
                if b < 26.0 {
                    // Palette index -> matching light kind in `collect_nearest_city_lights`
                    let light = [4.0f32, 1.0, 4.0, 2.0, 3.0, 0.0][if k == 3 { pal } else { pal2 }];
                    m.push_light(x, b + 1.0, zc + w * 0.5 + 1.0, 3.0 + light);
                }
            }
        }
        // Garden terraces ringing the shaft part-way up
        if lot.height > 44.0 && span > 14.0 {
            for k in 0..if lot.height > 95.0 { 3 } else { 1 } {
                if rnd(80 + k) > 0.6 {
                    continue;
                }
                let y = y0 + span * (0.25 + 0.27 * k as f64 + 0.2 * rnd(84 + k));
                let (tx, tz) = (hx + 2.0 + 1.4 * rnd(88 + k), hz + 2.0 + 1.4 * rnd(88 + k));
                m.add_box(-tx, tx, y, y + 0.55, -tz, tz, [0.15, 0.16, 0.19], 0.0);
                m.add_box(-tx - 0.06, tx + 0.06, y + 0.16, y + 0.36, -tz - 0.06, tz + 0.06, NEON[pal2], EMIS_TUBE);
                for (sx, sz) in [(-1.0, 1.0), (1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)] {
                    let (cx, cz) = (sx * (tx - 1.0), sz * (tz - 1.0));
                    m.add_box(cx - 0.8, cx + 0.8, y + 0.5, y + 1.7 + rnd(92 + k), cz - 0.8, cz + 0.8, [0.05, 0.17, 0.07], 0.0);
                }
            }
        }
        // Animated billboard screens on the front and one flank
        if span > 10.0 && rnd(6) < 0.58 {
            let bw = hx * (0.55 + 0.35 * rnd(7));
            let bh = (bw * (1.0 + 1.3 * rnd(8))).min(span * 0.8);
            let b = y0 + (span - bh) * (0.25 + 0.6 * rnd(9));
            let id = sign_id(pal2, (rnd(16) * 16.0) as usize % 16, false);
            m.add_box(-bw - 0.3, bw + 0.3, b - 0.3, b + bh + 0.3, hz - 0.1, hz + 0.45, steel, 0.0);
            m.add_panel(0.0, hz + 0.5, b, b + bh, fwd, bw, id, EMIS_SCREEN);
            if rnd(12) < 0.55 {
                let s = if rnd(13) < 0.5 { -1.0 } else { 1.0 };
                let id = sign_id(pal, (rnd(17) * 16.0) as usize % 16, false);
                m.add_panel(s * (hx + 0.35), 0.0, b, b + bh, right.scale(s), hz * 0.6, id, EMIS_SCREEN);
            }
        }
        // Shopfront fascia at street level
        if rnd(18) < 0.6 {
            let word = (rnd(19) * 16.0) as usize % 16;
            let w = (hx * 0.8).min(1.05 * SIGN_WORDS[word].chars().count() as f64 * 0.5);
            m.add_panel(0.0, lot.width * 0.5 + 0.12, 3.6, 4.7, fwd, w, sign_id(pal, word, true), EMIS_TEXT);
        }
        // Sagging service cables to the nearest tower across the gap
        if let Some(o) = grid.near(lot.x, lot.z, 74.0).filter(|&(j, _)| j > i).map(|(_, o)| o).find(|o| (10.0..46.0).contains(&((o.x - lot.x).hypot(o.z - lot.z) - 0.4 * (o.width + lot.width)))) {
            let (rx, rz) = ((o.x - lot.x), (o.z - lot.z));
            let (ax, _) = lot.axes();
            // `right` = fwd x up points along -local x in the east/north frame
            let to = [-(rx * ax[0] + rz * ax[1]), rx * az[0] + rz * az[1]];
            if rnd(70) < 0.55 {
                let ha = 8.0 + 9.0 * rnd(71);
                let hb = ha + (o.base_h - lot.base_h) + 5.0 * (rnd(72) - 0.5);
                let at = |t: f64| [to[0] * t, ha + (hb - ha) * t - 7.0 * t * (1.0 - t), to[1] * t];
                for s in 0..5 {
                    m.add_ribbon(at(s as f64 / 5.0), at((s + 1) as f64 / 5.0), 0.05, [0.02, 0.02, 0.025]);
                }
            }
        }
        // Rooftop: sign frame on mid-rises, mast + beacon on towers
        let top = lot.height * archetype_envelope(lot.arch).2;
        if lot.height > 90.0 {
            let mast = 9.0 + lot.height * 0.09;
            m.add_box(-0.22, 0.22, lot.height * 0.97, lot.height + mast, -0.22, 0.22, steel, 0.0);
            m.add_box(-0.5, 0.5, lot.height + mast, lot.height + mast + 1.0, -0.5, 0.5, [1.0, 0.08, 0.05], EMIS_BEACON);
        } else if !lot.roofed && matches!(lot.arch, 2 | 3 | 7 | 13) && rnd(14) < 0.5 {
            let sh = 2.6 + 2.8 * rnd(15);
            let sw = hx * 0.8;
            for x in [-sw, 0.0, sw] {
                m.add_box(x - 0.12, x + 0.12, top - 0.6, top + sh + 1.2, hz - 1.0, hz - 0.76, steel, 0.0);
            }
            let word = [2usize, 0, 7, 9, 15, 14][(rnd(21) * 6.0) as usize % 6];
            let tw = (sh * 0.5 * SIGN_WORDS[word].chars().count() as f64).min(sw * 1.2);
            m.add_box(-tw - 0.2, tw + 0.2, top + 1.0, top + 1.4 + sh, hz - 0.74, hz - 0.5, steel, 0.0);
            m.add_panel(0.0, hz - 0.44, top + 1.2, top + 1.2 + sh, fwd, tw, sign_id(pal, word, true), EMIS_TEXT);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lot(x: f64, z: f64, width: f64, rot: f64) -> NeonLot {
        NeonLot { x, z, width, height: 80.0, rot, base_h: 40.0, arch: 13, roofed: false }
    }

    #[test]
    fn test_footprint_overlap_packs_wall_to_wall_but_never_intersects() {
        let a = lot(0.0, 0.0, 20.0, 0.0);
        assert!(!a.overlaps(&lot(21.0, 0.0, 20.0, 0.0), 0.8)); // 1 m alley is legal...
        assert!(a.overlaps(&lot(20.5, 0.0, 20.0, 0.0), 0.8)); // ...0.5 m is not
        assert!(a.overlaps(&lot(21.0, 0.0, 20.0, 0.785), 0.8)); // rotated corner pokes in
        assert!(a.hits_circle(12.0, 0.0, 2.5) && !a.hits_circle(12.0, 12.0, 2.5));
    }

    #[test]
    fn test_megastructures_bridge_neighbours_and_respect_budget() {
        let mut lots = LotGrid::default();
        (0..36).for_each(|i| lots.push(lot((i % 6) as f64 * 34.0, (i / 6) as f64 * 34.0, 20.0, 0.0)));
        let e = DVec3::new(1.0, 0.0, 0.0);
        let n = DVec3::new(0.0, 0.0, -1.0);
        let m = build_neon_megastructures(&lots, DVec3::Y, DVec3::Y.scale(R_EARTH), e, n, 5, 9_000);
        assert!(m.bridges >= 3, "only {} skybridges", m.bridges);
        assert!(m.verts.len() / crate::street_props::PROP_VERTEX_STRIDE <= 9_000);
        assert!(m.verts.iter().all(|v| v.is_finite()) && !m.lights.is_empty());
        assert!(SIGN_WORDS.iter().all(|w| (1..=8).contains(&w.chars().count())));
    }
}
