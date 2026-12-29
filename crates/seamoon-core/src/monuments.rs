//! The great building of a town, in the manner of its culture: pagoda, domed mosque, stepped pyramid, stave church,
//! temple tower, cathedral, earthen mosque or long house; besides triumphal arches and clock towers.
//! Origin of the builder: the middle of the plan on the ground, `fwd` towards the front.

use crate::alley::{ASHLAR, BOARDS, BRICK};
use crate::landmarks::LmBuilder;
use crate::math::DVec3;
use crate::noise::hash3a;
use crate::street_props::PROP_VERTEX_STRIDE;

type Rgb = [f32; 3];

/// Leaded panes, drawn by `prop_fs`; the colour carries the place on the window in metres and a seed.
const LEADED: f32 = 0.76;
const GOLD: Rgb = [0.72, 0.50, 0.16];
const SLATE: Rgb = [0.13, 0.145, 0.17];
const PLINTH: Rgb = [0.38, 0.37, 0.35];
const DARK: Rgb = [0.035, 0.032, 0.030];
const OAK: Rgb = [0.17, 0.095, 0.050];

pub(crate) fn mul(c: Rgb, k: f32) -> Rgb { c.map(|v| v * k) }

/// An upright plane: `a` metres to its right, `d` out of it.
#[derive(Clone, Copy)]
pub(crate) struct Face {
    pub x: f64,
    pub z: f64,
    pub nx: f64,
    pub nz: f64,
}

impl Face {
    /// The side `k` (front, right, back, left) of a block around `c`, `half` wide and deep.
    pub fn of(c: (f64, f64), half: (f64, f64), k: usize) -> Face {
        let (nx, nz) = [(0.0, 1.0), (1.0, 0.0), (0.0, -1.0), (-1.0, 0.0)][k & 3];
        Face { x: c.0 + nx * half.0, z: c.1 + nz * half.1, nx, nz }
    }
    pub fn around(c: (f64, f64), r: f64, angle: f64) -> Face {
        let (nx, nz) = angle.sin_cos();
        Face { x: c.0 + nx * r, z: c.1 + nz * r, nx, nz }
    }
    pub fn at(&self, a: f64, d: f64) -> (f64, f64) { (self.x + self.nz * a + self.nx * d, self.z - self.nx * a + self.nz * d) }
    pub fn pt(&self, b: &LmBuilder, a: f64, y: f64, d: f64) -> DVec3 {
        let (x, z) = self.at(a, d);
        b.pt(x, y, z)
    }
    pub fn out(&self, b: &LmBuilder) -> DVec3 { b.right.scale(self.nx).add(b.fwd.scale(self.nz)) }
    fn along(&self, b: &LmBuilder) -> DVec3 { b.right.scale(self.nz).sub(b.fwd.scale(self.nx)) }
    /// Only for planes square to the plan.
    pub fn slab(&self, b: &mut LmBuilder, a: (f64, f64), y: (f64, f64), d: (f64, f64), col: Rgb, mark: f32) {
        let (p, q) = (self.at(a.0, d.0), self.at(a.1, d.1));
        b.add_box(p.0.min(q.0), p.0.max(q.0), y.0, y.1, p.1.min(q.1), p.1.max(q.1), col, mark);
    }
    pub fn strut(&self, b: &mut LmBuilder, p: [f64; 3], q: [f64; 3], r: f64, col: Rgb) {
        let (u, v) = (self.at(p[0], p[2]), self.at(q[0], q[2]));
        b.add_strut([u.0, p[1], u.1], [v.0, q[1], v.1], r, col, 0.0);
    }
}

/// A flat piece looking towards `out`.
pub(crate) fn sheet(b: &mut LmBuilder, p: [DVec3; 4], out: DVec3, col: Rgb, mark: f32) {
    let n = p[2].sub(p[0]).cross(p[3].sub(p[1]));
    let n = if n.len_sq() < 1e-9 { out } else { n.normalize() };
    b.push_quad(p[0], p[1], p[2], p[3], if n.dot(out) < 0.0 { n.neg() } else { n }, col, mark);
}

/// Turned on a lathe, round and smooth: rings `(height, radius)`; `ribs`: how many round it and how deep.
pub(crate) fn lathe(b: &mut LmBuilder, c: (f64, f64), rings: &[(f64, f64)], segs: usize, ribs: (f64, f64), col: Rgb, emis: f32) {
    let base = (b.verts.len() / PROP_VERTEX_STRIDE) as u32;
    let m = rings.len();
    for i in 0..m {
        let (lo, hi) = (rings[i.saturating_sub(1)], rings[(i + 1).min(m - 1)]);
        let (dy, dr) = (hi.0 - lo.0, hi.1 - lo.1);
        for k in 0..=segs {
            let a = k as f64 / segs as f64 * std::f64::consts::TAU;
            let (s, cs) = a.sin_cos();
            let (rs, rc) = (ribs.0 * a).sin_cos();
            let r = rings[i].1 * (1.0 + ribs.1 * (rc - 1.0));
            let p = b.pt(c.0 + cs * r, rings[i].0, c.1 + s * r);
            let (e, t) = (b.right.scale(cs).add(b.fwd.scale(s)), b.fwd.scale(cs).sub(b.right.scale(s)));
            let n = e.add(t.scale(ribs.0 * ribs.1 * rs)).scale(dy).sub(b.up.scale(dr));
            let n = if n.len_sq() < 1e-9 { b.up } else { n.normalize() };
            b.verts.extend_from_slice(&[p.x as f32, p.y as f32, p.z as f32, n.x as f32, n.y as f32, n.z as f32, col[0], col[1], col[2], emis]);
        }
    }
    // Which way round is outside
    let flip = b.fwd.cross(b.up).dot(b.right) > 0.0;
    let w = segs as u32 + 1;
    for i in 0..m as u32 - 1 {
        for k in 0..segs as u32 {
            let (p, q, r, s) = (base + i * w + k, base + i * w + k + 1, base + (i + 1) * w + k + 1, base + (i + 1) * w + k);
            if flip { b.indices.extend_from_slice(&[p, q, r, p, r, s]) } else { b.indices.extend_from_slice(&[p, r, q, p, s, r]) }
        }
    }
}

/// Pitched roof along `d` of the face, with its gable walls.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gable(b: &mut LmBuilder, f: Face, half: f64, d: (f64, f64), y: (f64, f64), over: f64, roof: Rgb, wall: Rgb, mark: f32) {
    let drop = (y.1 - y.0) / half * over;
    for s in [-1.0, 1.0] {
        let p = |b: &LmBuilder, a: f64, y: f64, d: f64| f.pt(b, s * a, y, d);
        let (e, l, h) = (half + over, y.0 - drop, 0.22);
        let (d0, d1) = (d.0 - over * 0.6, d.1 + over * 0.6);
        let out = b.up.scale(half).add(f.along(b).scale(s * (y.1 - y.0)));
        let q = [p(b, 0.0, y.1 + h, d0), p(b, 0.0, y.1 + h, d1), p(b, e, l + h, d1), p(b, e, l + h, d0)];
        sheet(b, q, out, roof, BOARDS);
        let q = [p(b, 0.0, y.1, d0), p(b, 0.0, y.1, d1), p(b, e, l, d1), p(b, e, l, d0)];
        sheet(b, q, out.neg(), mul(roof, 0.8), 0.0);
        let q = [p(b, e, l, d0), p(b, e, l, d1), p(b, e, l + h, d1), p(b, e, l + h, d0)];
        let side = f.along(b).scale(s);
        sheet(b, q, side, mul(roof, 0.7), 0.0);
        for (d, o) in [(d0, -1.0), (d1, 1.0)] {
            let q = [p(b, 0.0, y.1, d), p(b, e, l, d), p(b, e, l + h, d), p(b, 0.0, y.1 + h, d)];
            let n = f.out(b).scale(o);
            sheet(b, q, n, mul(roof, 0.7), 0.0);
        }
        for (d, o) in [(d.0, -1.0), (d.1, 1.0)] {
            let q = [p(b, 0.0, y.0, d), p(b, half, y.0, d), p(b, 0.0, y.1, d), p(b, 0.0, y.1, d)];
            let n = f.out(b).scale(o);
            sheet(b, q, n, wall, mark);
        }
    }
}

/// Hipped roof that sweeps out to lifted corners, from a block `inner` at `y.0` to eaves `outer` at `y.1`.
fn swept(b: &mut LmBuilder, c: (f64, f64), inner: f64, outer: f64, y: (f64, f64), lift: f64, tile: Rgb, soffit: Rgb) {
    const ROWS: usize = 4;
    const COLS: usize = 10;
    let point = |s: f64, t: f64| {
        let half = inner + (outer - inner) * s;
        (half * t, y.0 + (y.1 - y.0) * (1.0 - (1.0 - s).powf(1.75)) + lift * s * s * t.abs().powi(4), half)
    };
    for k in 0..4 {
        let f = Face::of(c, (0.0, 0.0), k);
        let out = b.up.scale(2.0).add(f.out(b));
        let p = |b: &LmBuilder, i: usize, j: usize, down: f64| {
            let q = point(i as f64 / ROWS as f64, 2.0 * j as f64 / COLS as f64 - 1.0);
            f.pt(b, q.0, q.1 - down, q.2)
        };
        for j in 0..COLS {
            for i in 0..ROWS {
                let q = [p(b, i, j, 0.0), p(b, i, j + 1, 0.0), p(b, i + 1, j + 1, 0.0), p(b, i + 1, j, 0.0)];
                sheet(b, q, out, tile, BOARDS);
            }
            let q = [p(b, ROWS, j, 0.0), p(b, ROWS, j + 1, 0.0), p(b, ROWS, j + 1, 0.26), p(b, ROWS, j, 0.26)];
            let n = f.out(b);
            sheet(b, q, n, mul(tile, 1.4), 0.0);
            // Rafters under the eaves
            let t = |j: usize| 2.0 * j as f64 / COLS as f64 - 1.0;
            let low = y.1 + 0.42 * (y.0 - y.1);
            let q = [f.pt(b, inner * t(j), low, inner), f.pt(b, inner * t(j + 1), low, inner), p(b, ROWS, j + 1, 0.26), p(b, ROWS, j, 0.26)];
            sheet(b, q, b.up.neg(), soffit, BOARDS);
        }
        // Ridge down to the corner
        for i in 0..ROWS {
            let (u, v) = (point(i as f64 / ROWS as f64, 1.0), point((i + 1) as f64 / ROWS as f64, 1.0));
            f.strut(b, [u.0, u.1 + 0.08, u.2], [v.0, v.1 + 0.08, v.2], 0.13, mul(tile, 1.25));
        }
    }
}

enum Fill {
    Glass(f64),
    Door,
    Dark,
}

/// Outline of an arched opening from its lower left corner to the right one. `point`: 0 round, 1 steep.
fn outline(half: f64, y0: f64, h: f64, point: f64) -> Vec<(f64, f64)> {
    let (rad, rise) = ((1.0 + point) * half, (1.0 + 2.0 * point).sqrt() * half);
    let (spring, end) = (y0 + h - rise, (-point / (1.0 + point)).acos());
    let mut v = vec![(-half, y0)];
    for k in 0..=5 {
        let a = std::f64::consts::PI + (end - std::f64::consts::PI) * k as f64 / 5.0;
        v.push((point * half + rad * a.cos(), spring + rad * a.sin()));
    }
    v.extend(v.clone().iter().rev().skip(1).map(|p| (-p.0, p.1)));
    v
}

/// A surround standing `e` out of the wall, `wide` broad, and what fills it.
#[allow(clippy::too_many_arguments)]
fn opening(b: &mut LmBuilder, f: Face, a: f64, y0: f64, half: f64, h: f64, point: f64, (wide, e): (f64, f64), col: Rgb, fill: Fill) {
    let v = outline(half, y0, h, point);
    let n = f.out(b);
    let m = v.len();
    for i in 0..m / 2 {
        let (l0, l1, r1, r0) = (v[i], v[i + 1], v[m - 2 - i], v[m - 1 - i]);
        let base = (b.verts.len() / PROP_VERTEX_STRIDE) as u32;
        let ps = [l0, r0, r1, l1].map(|q| (q, f.pt(b, a + q.0, q.1, 0.03)));
        match fill {
            Fill::Glass(seed) => {
                for (q, p) in ps {
                    b.verts.extend_from_slice(&[p.x as f32, p.y as f32, p.z as f32, n.x as f32, n.y as f32, n.z as f32, q.0 as f32, (q.1 - y0) as f32, seed as f32, LEADED]);
                }
                let up = ps[1].1.sub(ps[0].1).cross(ps[2].1.sub(ps[0].1)).dot(n) > 0.0;
                b.indices.extend_from_slice(&if up { [base, base + 1, base + 2, base, base + 2, base + 3] } else { [base, base + 2, base + 1, base, base + 3, base + 2] });
            }
            Fill::Door => sheet(b, ps.map(|p| p.1), n, OAK, BOARDS),
            Fill::Dark => sheet(b, ps.map(|p| p.1), n, DARK, 0.0),
        }
    }
    let side = |i: usize| {
        let (p, q) = (v[i.saturating_sub(1)], v[(i + 1).min(m - 1)]);
        let l = (q.0 - p.0).hypot(q.1 - p.1).max(1e-6);
        if i == 0 { (-1.0, 0.0) } else if i == m - 1 { (1.0, 0.0) } else { (-(q.1 - p.1) / l, (q.0 - p.0) / l) }
    };
    for i in 0..m - 1 {
        let (p, q, s, t) = (v[i], v[i + 1], side(i), side(i + 1));
        let (po, qo) = ((p.0 + s.0 * wide, p.1 + s.1 * wide), (q.0 + t.0 * wide, q.1 + t.1 * wide));
        let at = |b: &LmBuilder, q: (f64, f64), d: f64| f.pt(b, a + q.0, q.1, d);
        let away = f.along(b).scale(s.0 + t.0).add(b.up.scale(s.1 + t.1));
        let k = [at(b, p, e), at(b, q, e), at(b, qo, e), at(b, po, e)];
        sheet(b, k, n, col, 0.0);
        let k = [at(b, p, e), at(b, q, e), at(b, q, 0.03), at(b, p, 0.03)];
        sheet(b, k, away.neg(), mul(col, 0.85), 0.0);
        let k = [at(b, po, e), at(b, qo, e), at(b, qo, 0.0), at(b, po, 0.0)];
        sheet(b, k, away, col, 0.0);
    }
}

/// A round window with tracery.
fn rose(b: &mut LmBuilder, f: Face, a: f64, y: f64, r: f64, col: Rgb, seed: f64) {
    const N: usize = 20;
    let n = f.out(b);
    let on = |b: &LmBuilder, k: usize, r: f64, d: f64| {
        let (s, c) = (k as f64 / N as f64 * std::f64::consts::TAU).sin_cos();
        f.pt(b, a + c * r, y + s * r, d)
    };
    for k in (0..N).step_by(2) {
        let base = (b.verts.len() / PROP_VERTEX_STRIDE) as u32;
        let ps = [f.pt(b, a, y, 0.03), on(b, k, r, 0.03), on(b, k + 1, r, 0.03), on(b, k + 2, r, 0.03)];
        for p in ps {
            let d = p.sub(f.pt(b, a, y, 0.03));
            let (u, v) = (d.dot(f.along(b)), d.dot(b.up));
            b.verts.extend_from_slice(&[p.x as f32, p.y as f32, p.z as f32, n.x as f32, n.y as f32, n.z as f32, u as f32, (v + 0.8) as f32, seed as f32, LEADED]);
        }
        let up = ps[1].sub(ps[0]).cross(ps[2].sub(ps[0])).dot(n) > 0.0;
        b.indices.extend_from_slice(&if up { [base, base + 1, base + 2, base, base + 2, base + 3] } else { [base, base + 2, base + 1, base, base + 3, base + 2] });
    }
    for (r0, r1, e) in [(r, r + 0.55, 0.42), (r * 0.60, r * 0.66, 0.16), (r * 0.22, r * 0.29, 0.18)] {
        for k in 0..N {
            let q = [on(b, k, r0, e), on(b, k + 1, r0, e), on(b, k + 1, r1, e), on(b, k, r1, e)];
            sheet(b, q, n, col, 0.0);
            let mid = f.pt(b, a, y, 0.0).sub(on(b, k, r, 0.0));
            let q = [on(b, k, r0, e), on(b, k + 1, r0, e), on(b, k + 1, r0, 0.0), on(b, k, r0, 0.0)];
            sheet(b, q, mid, mul(col, 0.85), 0.0);
            let q = [on(b, k, r1, e), on(b, k + 1, r1, e), on(b, k + 1, r1, 0.0), on(b, k, r1, 0.0)];
            sheet(b, q, mid.neg(), col, 0.0);
        }
    }
    for k in 0..12 {
        let (s, c) = (k as f64 / 12.0 * std::f64::consts::TAU).sin_cos();
        f.strut(b, [a + c * r * 0.27, y + s * r * 0.27, 0.10], [a + c * r, y + s * r, 0.10], 0.055, col);
    }
}

/// Steps up to `y1` in front of a platform.
fn steps(b: &mut LmBuilder, f: Face, half: f64, y: (f64, f64), rise: f64, run: f64, col: Rgb) {
    let n = ((y.1 - y.0) / rise).round().max(1.0) as i32;
    for i in 0..n {
        let top = y.1 - (y.1 - y.0) * (i + 1) as f64 / (n + 1) as f64;
        f.slab(b, (-half, half), (y.0 - 3.0, top), (run * i as f64, run * (i + 1) as f64), col, 0.0);
    }
}

fn pinnacle(b: &mut LmBuilder, x: f64, z: f64, y: f64, r: f64, h: f64, col: Rgb) {
    b.add_box(x - r, x + r, y, y + h * 0.35, z - r, z + r, col, 0.0);
    b.add_frustum(x, z, y + h * 0.35, y + h, r * 1.45, 0.03, 4, col, 0.0, false);
}

/// `culture` as in `regional::Culture`.
pub(crate) fn sanctuary(b: &mut LmBuilder, culture: u8, seed: i32) {
    match culture {
        0 => pagoda(b, seed),
        1 => mosque(b, seed),
        2 => pyramid(b, seed),
        3 => stave_church(b, seed),
        4 => temple_tower(b, seed),
        6 => earthen(b, seed),
        7 => long_house(b, seed),
        _ => cathedral(b, seed),
    }
    b.push_light(0.0, 7.0, 22.0, 0.0);
}

fn luck(seed: i32, k: i32) -> f64 { hash3a(k, seed, 61, 5077) }

fn cathedral(b: &mut LmBuilder, seed: i32) {
    let stone = [[0.56, 0.52, 0.44], [0.50, 0.49, 0.46], [0.52, 0.42, 0.33], [0.62, 0.59, 0.52]][(luck(seed, 0) * 4.0) as usize & 3];
    let (trim, dark) = (mul(stone, 1.14), mul(stone, 0.80));
    let roof = if luck(seed, 1) < 0.35 { [0.20, 0.33, 0.27] } else { SLATE };
    const F: f64 = 1.2;
    b.add_box(-14.0, 14.0, -4.5, F, -23.0, 21.6, PLINTH, ASHLAR);
    let front = Face::of((0.0, 0.0), (0.0, 21.6), 0);
    steps(b, front, 10.0, (0.0, F), 0.17, 0.42, PLINTH);
    // Nave, aisles and choir
    b.add_box(-5.6, 5.6, F, 17.0, -16.0, 18.0, stone, ASHLAR);
    gable(b, Face::of((0.0, 0.0), (0.0, 0.0), 0), 5.6, (-16.0, 18.0), (17.0, 25.0), 0.45, roof, stone, ASHLAR);
    b.add_box(-5.85, 5.85, 16.6, 17.0, -16.2, 17.0, trim, 0.0);
    for k in [1usize, 3] {
        let f = Face::of((0.0, 0.0), (5.6, 0.0), k);
        let up = f.out(b).scale(0.5).add(b.up);
        f.slab(b, (-14.5, 14.5), (F, 8.4), (0.0, 5.0), stone, ASHLAR);
        f.slab(b, (-14.7, 14.7), (8.1, 8.5), (0.0, 5.25), trim, 0.0);
        let q = [f.pt(b, -14.7, 8.5, 5.25), f.pt(b, 14.7, 8.5, 5.25), f.pt(b, 14.7, 11.3, 0.0), f.pt(b, -14.7, 11.3, 0.0)];
        sheet(b, q, up, roof, BOARDS);
        for s in [-14.6, 14.6] {
            let q = [f.pt(b, s, 8.4, 0.0), f.pt(b, s, 8.4, 5.1), f.pt(b, s, 11.2, 0.0), f.pt(b, s, 11.2, 0.0)];
            let n = f.along(b).scale(s);
            sheet(b, q, n, stone, ASHLAR);
        }
        let aisle = Face { x: f.x + f.nx * 5.0, ..f };
        let bay = 29.0 / 6.0;
        for i in 0..=6 {
            let a = -14.5 + bay * i as f64;
            if (a + if k == 1 { -2.0 } else { 2.0 }).abs() < 5.4 { continue }
            // Buttress, its pinnacle, and the arch that flies over the aisle
            aisle.slab(b, (a - 0.5, a + 0.5), (F, 5.4), (0.0, 1.9), stone, ASHLAR);
            aisle.slab(b, (a - 0.5, a + 0.5), (5.4, 10.8), (0.0, 1.3), stone, ASHLAR);
            aisle.slab(b, (a - 0.58, a + 0.58), (5.4, 5.65), (0.0, 1.98), trim, 0.0);
            let (px, pz) = aisle.at(a, 0.65);
            pinnacle(b, px, pz, 10.8, 0.5, 4.2, trim);
            for j in 0..4 {
                let c = |j: f64| [a, 10.6 + 5.0 * (j / 4.0 * std::f64::consts::FRAC_PI_2).sin(), 5.4 - 5.4 * j / 4.0];
                f.strut(b, c(j as f64), c(j as f64 + 1.0), 0.30, trim);
            }
        }
        for i in 0..6 {
            let a = -14.5 + bay * (i as f64 + 0.5);
            if (a + if k == 1 { -2.0 } else { 2.0 }).abs() < 6.6 { continue }
            opening(b, aisle, a, 3.0, 0.95, 4.6, 1.0, (0.28, 0.24), trim, Fill::Glass(luck(seed, 20 + i) * 0.45));
            aisle.strut(b, [a, 3.0, 0.08], [a, 7.0, 0.08], 0.05, trim);
            opening(b, f, a, 11.8, 0.95, 4.2, 1.0, (0.24, 0.24), trim, Fill::Glass(luck(seed, 30 + i) * 0.45));
            f.strut(b, [a, 11.8, 0.08], [a, 15.4, 0.08], 0.05, trim);
        }
        // Transept
        let arm = Face::of((0.0, -2.0), (0.0, 0.0), k);
        arm.slab(b, (-4.6, 4.6), (F, 17.0), (4.0, 13.4), stone, ASHLAR);
        gable(b, arm, 4.6, (0.0, 13.4), (17.0, 24.0), 0.4, roof, stone, ASHLAR);
        let end = Face::of((0.0, -2.0), (13.4, 0.0), k);
        rose(b, end, 0.0, 13.6, 2.2, trim, luck(seed, 5) * 0.45);
        for a in [-2.7, 0.0, 2.7] {
            opening(b, end, a, 5.8, 0.75, 4.2, 1.0, (0.24, 0.24), trim, Fill::Glass(luck(seed, 6) * 0.45));
        }
        opening(b, end, 0.0, F, 1.15, 3.6, 1.0, (0.4, 0.5), trim, Fill::Door);
        for a in [-4.6, 4.6] {
            end.slab(b, (a - 0.6, a + 0.6), (F, 18.0), (-0.7, 0.7), stone, ASHLAR);
            let (px, pz) = end.at(a, 0.0);
            pinnacle(b, px, pz, 18.0, 0.55, 4.6, trim);
        }
    }
    // Choir end
    b.add_frustum(0.0, -16.0, F, 17.0, 5.6, 5.6, 10, stone, ASHLAR, false);
    b.add_frustum(0.0, -16.0, 16.6, 17.1, 5.95, 5.95, 10, trim, 0.0, false);
    b.add_frustum(0.0, -16.0, 17.1, 24.6, 6.1, 0.1, 10, roof, BOARDS, false);
    for i in -2..=2 {
        let t = std::f64::consts::PI + i as f64 * std::f64::consts::TAU / 10.0;
        // Middle of a facet lies a little further in
        let f = Face::around((0.0, -16.0), 5.6 * (std::f64::consts::PI / 10.0).cos(), t + if i == 9 { 1.0 } else { 0.0 });
        opening(b, f, 0.0, 5.0, 0.85, 9.5, 1.0, (0.25, 0.22), trim, Fill::Glass(luck(seed, 40 + i) * 0.45));
    }
    // Crossing spire
    b.add_frustum(0.0, -2.0, 23.0, 27.0, 1.5, 1.4, 8, roof, 0.0, false);
    b.add_frustum(0.0, -2.0, 27.0, 41.0, 1.6, 0.05, 8, roof, BOARDS, false);
    // West front
    let west = Face::of((0.0, 0.0), (0.0, 18.0), 0);
    west.slab(b, (-5.0, 5.0), (F, 18.2), (0.0, 0.8), stone, ASHLAR);
    let west = Face { z: 18.8, ..west };
    for (w, h, e) in [(2.55, 7.6, 1.30), (2.15, 7.0, 0.95), (1.75, 6.4, 0.60), (1.40, 5.8, 0.30)] {
        opening(b, west, 0.0, F, w, h, 1.0, (0.42, e), if w > 2.2 { trim } else { stone }, Fill::Door);
    }
    west.slab(b, (-5.0, 5.0), (9.5, 9.9), (0.0, 0.35), trim, 0.0);
    rose(b, west, 0.0, 14.0, 2.9, trim, luck(seed, 7) * 0.45);
    west.slab(b, (-5.0, 5.0), (18.2, 18.6), (-0.8, 0.35), trim, 0.0);
    let gable_front = Face { z: 18.0, ..west };
    opening(b, gable_front, 0.0, 19.0, 0.6, 3.0, 1.0, (0.22, 0.2), trim, Fill::Dark);
    let spires = luck(seed, 2) < 0.7;
    for (i, x) in [-8.3f64, 8.3].into_iter().enumerate() {
        let c = (x, 17.4);
        for (y0, y1, h) in [(F, 11.0, 3.45), (11.0, 22.0, 3.30), (22.0, 34.0, 3.10)] {
            b.add_box(x - h, x + h, y0, y1, c.1 - h, c.1 + h, stone, ASHLAR);
            b.add_box(x - h - 0.25, x + h + 0.25, y1 - 0.4, y1, c.1 - h - 0.25, c.1 + h + 0.25, trim, 0.0);
            for (sx, sz) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                let (u, v) = (x + sx * h, c.1 + sz * h);
                b.add_box(u - 0.6, u + 0.6, y0, y1 - 1.0, v - 0.6, v + 0.6, stone, ASHLAR);
                b.add_frustum(u, v, y1 - 1.0, y1 + 0.2, 0.84, 0.3, 4, trim, 0.0, false);
            }
        }
        for k in 0..4 {
            let f = Face::of(c, (3.30, 3.30), k);
            opening(b, f, 0.0, 13.0, 0.85, 6.4, 1.0, (0.3, 0.26), trim, Fill::Glass(0.2));
            let f = Face::of(c, (3.10, 3.10), k);
            for a in [-1.15, 1.15] {
                opening(b, f, a, 24.0, 0.72, 7.6, 1.0, (0.24, 0.28), trim, Fill::Dark);
                for j in 0..7 {
                    f.slab(b, (a - 0.72, a + 0.72), (24.4 + 0.85 * j as f64, 24.62 + 0.85 * j as f64), (0.03, 0.20), dark, 0.0);
                }
            }
        }
        let f = Face::of(c, (3.45, 3.45), 0);
        opening(b, f, 0.0, F, 1.45, 5.2, 1.0, (0.40, 0.75), trim, Fill::Door);
        opening(b, f, 0.0, F, 1.05, 4.5, 1.0, (0.40, 0.40), stone, Fill::Door);
        for (sx, sz) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            pinnacle(b, x + sx * 2.8, c.1 + sz * 2.8, 34.0, 0.5, 5.2, trim);
        }
        if spires {
            let h = 55.0 + 4.0 * luck(seed, 8 + i as i32 * 0);
            b.add_frustum(x, c.1, 34.0, h, 2.9, 0.06, 8, roof, BOARDS, false);
            b.add_strut([x, h - 0.4, c.1], [x, h + 2.0, c.1], 0.07, GOLD, 0.0);
            b.add_strut([x - 0.6, h + 1.3, c.1], [x + 0.6, h + 1.3, c.1], 0.07, GOLD, 0.0);
        } else {
            for k in 0..4 {
                let f = Face::of(c, (3.1, 3.1), k);
                for j in -2..=2 {
                    f.slab(b, (1.1 * j as f64 - 0.3, 1.1 * j as f64 + 0.3), (34.0, 35.3), (-0.35, 0.05), trim, 0.0);
                }
            }
        }
    }
}

fn pagoda(b: &mut LmBuilder, seed: i32) {
    let tiers = if luck(seed, 0) < 0.6 { 5 } else { 3 };
    let painted = luck(seed, 1) < 0.6;
    let wood = if painted { [0.42, 0.075, 0.045] } else { [0.16, 0.095, 0.055] };
    let (plaster, tile) = ([0.66, 0.63, 0.55], if luck(seed, 2) < 0.75 { [0.10, 0.11, 0.125] } else { [0.09, 0.20, 0.17] });
    b.add_box(-12.5, 12.5, -4.5, 1.1, -12.5, 12.5, PLINTH, ASHLAR);
    b.add_box(-9.6, 9.6, 1.1, 2.4, -9.6, 9.6, [0.46, 0.45, 0.42], ASHLAR);
    b.add_box(-9.8, 9.8, 2.25, 2.45, -9.8, 9.8, [0.52, 0.51, 0.47], 0.0);
    for k in 0..4 {
        steps(b, Face::of((0.0, 0.0), (12.5, 12.5), k), 2.6, (0.0, 1.1), 0.18, 0.36, PLINTH);
        steps(b, Face::of((0.0, 0.0), (9.6, 9.6), k), 2.2, (1.1, 2.45), 0.19, 0.34, [0.46, 0.45, 0.42]);
        // Stone lanterns
        let (x, z) = Face::of((0.0, 0.0), (11.0, 11.0), k).at(4.6, 0.0);
        lathe(b, (x, z), &[(1.1, 0.42), (1.35, 0.40), (1.4, 0.17), (2.3, 0.15), (2.4, 0.36), (2.6, 0.38)], 8, (0.0, 0.0), PLINTH, 0.0);
        b.add_box(x - 0.24, x + 0.24, 2.6, 3.1, z - 0.24, z + 0.24, [1.0, 0.78, 0.44], 0.55);
        lathe(b, (x, z), &[(3.08, 0.62), (3.25, 0.40), (3.42, 0.12), (3.6, 0.13), (3.75, 0.02)], 8, (0.0, 0.0), PLINTH, 0.0);
    }
    let mut y = 2.45;
    let scale = if tiers == 3 { 1.12 } else { 1.0 };
    for t in 0..tiers {
        let s = scale * (1.0 - t as f64 * 0.105);
        let (w, h) = (6.2 * s, if t == 0 { 5.2 } else { 3.9 });
        let eave = w + 3.5 * s;
        b.add_box(-w + 0.15, w - 0.15, y, y + h, -w + 0.15, w - 0.15, plaster, 0.0);
        for k in 0..4 {
            let f = Face::of((0.0, 0.0), (w - 0.15, w - 0.15), k);
            // Posts and beams between them, a door in the middle, lattice windows beside it
            for i in 0..4 {
                let (x, z) = f.at(-w + 0.15 + (2.0 * w - 0.3) * i as f64 / 3.0, 0.0);
                b.add_frustum(x, z, y, y + h - 0.7, 0.27, 0.25, 8, wood, 0.0, false);
            }
            for (e, g) in [(0.05, 0.35), (h - 1.25, h - 0.95), (h - 0.72, h - 0.42)] {
                f.slab(b, (-w, w), (y + e, y + g), (0.0, 0.24), wood, 0.0);
            }
            let bay = (2.0 * w - 0.3) / 3.0;
            f.slab(b, (-bay * 0.5 + 0.3, bay * 0.5 - 0.3), (y + 0.35, y + h - 1.25), (0.0, 0.10), mul(wood, 0.72), BOARDS);
            f.slab(b, (-0.03, 0.03), (y + 0.35, y + h - 1.25), (0.1, 0.13), DARK, 0.0);
            for a in [-bay, bay] {
                f.slab(b, (a - bay * 0.32, a + bay * 0.32), (y + 1.15, y + h - 1.5), (0.0, 0.05), [0.95, 0.72, 0.40], 0.22);
                for j in 0..8 {
                    let x = a + bay * 0.32 * (j as f64 / 3.5 - 1.0);
                    f.slab(b, (x - 0.045, x + 0.045), (y + 1.1, y + h - 1.45), (0.05, 0.13), [0.10, 0.17, 0.12], 0.0);
                }
                f.slab(b, (a - bay * 0.36, a + bay * 0.36), (y + 0.98, y + 1.15), (0.0, 0.17), wood, 0.0);
            }
            // Brackets carry the eaves
            for i in 0..7 {
                let a = (w - 0.1) * (i as f64 / 3.0 - 1.0);
                f.slab(b, (a - 0.16, a + 0.16), (y + h - 0.42, y + h - 0.12), (0.0, 0.62 * s), wood, 0.0);
                f.slab(b, (a - 0.42, a + 0.42), (y + h - 0.12, y + h + 0.12), (0.30, 0.56 * s + 0.2), wood, 0.0);
                f.slab(b, (a - 0.13, a + 0.13), (y + h + 0.12, y + h + 0.36), (0.0, 1.35 * s), wood, 0.0);
            }
            f.slab(b, (-w - 1.1 * s, w + 1.1 * s), (y + h + 0.36, y + h + 0.58), (1.05 * s, 1.25 * s), wood, 0.0);
            if t > 0 {
                // Gallery
                let g = w + 0.95 * s;
                f.slab(b, (-g, g), (y - 0.16, y + 0.03), (0.0, 0.95 * s + 0.15), wood, 0.0);
                for e in [0.32, 0.62, 0.92] {
                    f.slab(b, (-g - 0.2, g + 0.2), (y + e, y + e + 0.07), (0.95 * s, 0.95 * s + 0.08), wood, 0.0);
                }
                for i in 0..=8 {
                    let a = g * (i as f64 / 4.0 - 1.0);
                    f.slab(b, (a - 0.05, a + 0.05), (y, y + 0.98), (0.95 * s, 0.95 * s + 0.09), wood, 0.0);
                }
            }
        }
        let last = t + 1 == tiers;
        let next = if last { 0.55 } else { 6.2 * scale * (1.0 - (t + 1) as f64 * 0.105) + 0.3 };
        let top = y + h + if last { 3.6 } else { 2.0 };
        swept(b, (0.0, 0.0), next, eave, (top, y + h + 0.42), 0.75 * s, tile, mul(wood, 0.75));
        // Bells at the corners
        for (sx, sz) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            let e = (eave - 0.15) * 1.0;
            lathe(b, (sx * e, sz * e), &[(y + h + 0.30, 0.17), (y + h + 0.62, 0.10), (y + h + 0.70, 0.02), (y + h + 0.95, 0.02)], 6, (0.0, 0.0), GOLD, 0.0);
        }
        y = top + if last { 0.0 } else { 0.10 };
    }
    // The mast with its nine rings
    b.add_box(-0.75, 0.75, y - 0.1, y + 0.7, -0.75, 0.75, GOLD, 0.0);
    lathe(b, (0.0, 0.0), &[(y + 0.7, 0.70), (y + 1.1, 0.62), (y + 1.4, 0.30), (y + 1.6, 0.55), (y + 1.7, 0.12), (y + 10.0, 0.08)], 12, (0.0, 0.0), GOLD, 0.0);
    for i in 0..9 {
        let (h, r) = (y + 2.3 + 0.72 * i as f64, 0.78 - 0.045 * i as f64);
        lathe(b, (0.0, 0.0), &[(h, r * 0.8), (h + 0.05, r), (h + 0.15, r), (h + 0.2, r * 0.8), (h + 0.1, r * 0.72), (h, r * 0.8)], 14, (0.0, 0.0), GOLD, 0.0);
    }
    lathe(b, (0.0, 0.0), &[(y + 9.6, 0.05), (y + 9.85, 0.26), (y + 10.1, 0.28), (y + 10.4, 0.10), (y + 10.7, 0.01)], 10, (0.0, 0.0), GOLD, 0.0);
}

/// Profile of a dome over a drum of radius 1, 1.35 high; bulging and drawn up to a point.
const ONION: [(f64, f64); 12] = [(0.0, 0.96), (0.08, 1.03), (0.20, 1.09), (0.36, 1.12), (0.52, 1.09), (0.68, 1.00), (0.84, 0.85), (0.98, 0.66), (1.10, 0.45), (1.20, 0.26), (1.30, 0.10), (1.42, 0.02)];

fn dome(b: &mut LmBuilder, c: (f64, f64), y: f64, r: f64, ribs: f64, col: Rgb) {
    let rings: Vec<_> = ONION.iter().map(|p| (y + p.0 * r, p.1 * r)).collect();
    lathe(b, c, &rings, if ribs > 0.0 { ribs as usize * 4 } else { 24 }, (ribs, if ribs > 0.0 { 0.022 } else { 0.0 }), col, 0.0);
    let t = y + 1.38 * r;
    let k = 0.05 * r + 0.05;
    lathe(b, c, &[(t, k * 0.5), (t + k * 2.0, k * 0.4), (t + k * 3.0, k * 1.3), (t + k * 4.0, k * 0.4), (t + k * 5.0, k * 0.9), (t + k * 6.0, k * 0.3), (t + k * 10.0, 0.01)], 8, (0.0, 0.0), GOLD, 0.0);
}

fn mosque(b: &mut LmBuilder, seed: i32) {
    let stone = [[0.62, 0.52, 0.38], [0.68, 0.64, 0.55], [0.55, 0.40, 0.28]][(luck(seed, 0) * 3.0) as usize % 3];
    let glaze = [[0.045, 0.27, 0.30], [0.05, 0.14, 0.32], [0.62, 0.60, 0.54], [0.10, 0.30, 0.20]][(luck(seed, 1) * 4.0) as usize & 3];
    let (trim, blue) = (mul(stone, 1.15), [0.05, 0.16, 0.30]);
    const F: f64 = 1.3;
    b.add_box(-23.0, 23.0, -4.5, F, -21.0, 21.0, PLINTH, ASHLAR);
    steps(b, Face::of((0.0, 0.0), (0.0, 21.0), 0), 9.0, (0.0, F), 0.17, 0.40, PLINTH);
    b.add_box(-15.0, 15.0, F, 11.5, -17.0, 12.0, stone, ASHLAR);
    b.add_box(-15.3, 15.3, 10.9, 11.4, -17.3, 12.3, trim, 0.0);
    b.add_box(-10.2, 10.2, 11.5, 15.0, -12.6, 7.6, stone, ASHLAR);
    b.add_box(-10.5, 10.5, 14.5, 15.0, -12.9, 7.9, trim, 0.0);
    let c = (0.0, -2.5);
    for k in 0..4 {
        let w = [15.0, 14.5, 15.0, 14.5][k & 3];
        let f = Face::of(c, (15.0, 14.5), k);
        // Merlons
        for i in 0..19 {
            let a = w * (i as f64 / 9.0 - 1.0) * 0.98;
            if k == 0 && a.abs() < 6.4 { continue }
            f.slab(b, (a - 0.42, a + 0.42), (11.4, 12.0), (-0.45, 0.0), stone, 0.0);
            f.slab(b, (a - 0.20, a + 0.20), (12.0, 12.5), (-0.45, 0.0), stone, 0.0);
        }
        for i in 0..5 {
            let a = (i as f64 - 2.0) * 5.6;
            if k == 0 && a.abs() < 6.0 { continue }
            opening(b, f, a, F, 1.75, 6.9, 0.45, (0.35, 0.40), trim, Fill::Glass(0.75));
            f.slab(b, (a - 2.3, a + 2.3), (8.5, 8.9), (0.0, 0.16), blue, 0.0);
        }
        let f = Face::of(c, (10.2, 10.1), k);
        for i in -2..=2 {
            opening(b, f, i as f64 * 3.4, 12.0, 0.65, 2.0, 0.45, (0.2, 0.16), trim, Fill::Glass(0.65));
        }
    }
    // The great porch
    let f = Face::of((0.0, 12.0), (0.0, 0.0), 0);
    f.slab(b, (-6.4, -4.4), (F, 17.0), (-1.0, 3.0), stone, ASHLAR);
    f.slab(b, (4.4, 6.4), (F, 17.0), (-1.0, 3.0), stone, ASHLAR);
    f.slab(b, (-6.4, 6.4), (14.5, 17.0), (-1.0, 3.0), stone, ASHLAR);
    let porch = Face { z: 15.0, ..f };
    porch.slab(b, (-6.6, 6.6), (17.0, 17.45), (-4.1, 0.2), trim, 0.0);
    // Spandrels fill the corners over the arch, and the vault runs back to the door
    let v = outline(4.4, F, 13.2, 0.45);
    for w in v.windows(2) {
        let (p, q) = (w[0], w[1]);
        if p.1 > 5.0 || q.1 > 5.0 {
            let k = [porch.pt(b, p.0, p.1, 0.0), porch.pt(b, q.0, q.1, 0.0), porch.pt(b, q.0, 14.6, 0.0), porch.pt(b, p.0, 14.6, 0.0)];
            let n = porch.out(b);
            sheet(b, k, n, blue, 0.0);
        }
        let k = [porch.pt(b, p.0, p.1, 0.0), porch.pt(b, q.0, q.1, 0.0), porch.pt(b, q.0, q.1, -3.0), porch.pt(b, p.0, p.1, -3.0)];
        let mid = b.up.scale(6.0 - 0.5 * (p.1 + q.1)).sub(porch.along(b).scale(p.0 + q.0));
        sheet(b, k, mid, glaze, 0.0);
    }
    for a in [-6.1, -4.7, 4.7, 6.1] {
        porch.slab(b, (a - 0.12, a + 0.12), (F, 16.6), (0.0, 0.10), blue, 0.0);
    }
    porch.slab(b, (-6.2, 6.2), (15.2, 16.6), (0.0, 0.10), blue, 0.0);
    f.slab(b, (-4.4, 4.4), (F, 14.6), (-0.02, 0.0), mul(stone, 1.05), ASHLAR);
    opening(b, f, 0.0, F, 1.6, 4.6, 0.45, (0.35, 0.35), trim, Fill::Door);
    opening(b, f, 0.0, 7.2, 2.3, 4.6, 0.45, (0.30, 0.30), trim, Fill::Glass(0.85));
    // Domes
    lathe(b, c, &[(15.0, 8.0), (15.6, 8.0), (15.7, 7.5), (19.4, 7.5), (19.5, 7.9), (20.0, 7.9), (20.05, 7.3)], 24, (0.0, 0.0), stone, 0.0);
    for i in 0..16 {
        let f = Face::around(c, 7.5, i as f64 * std::f64::consts::TAU / 16.0);
        opening(b, f, 0.0, 16.2, 0.62, 2.7, 0.45, (0.18, 0.20), trim, Fill::Glass(0.7));
    }
    dome(b, c, 20.0, 7.4, 20.0, glaze);
    for (x, z) in [(-12.6, -14.4), (12.6, -14.4), (12.6, 9.4), (-12.6, 9.4)] {
        lathe(b, (x, z), &[(11.4, 2.0), (13.0, 2.0), (13.1, 2.15), (13.4, 2.15), (13.45, 1.95)], 16, (0.0, 0.0), stone, 0.0);
        dome(b, (x, z), 13.4, 1.95, 0.0, glaze);
    }
    // Minarets
    let two = luck(seed, 2) < 0.4;
    for (x, z) in [(-19.5, 17.0), (19.5, 17.0), (19.5, -17.0), (-19.5, -17.0)] {
        if two && z < 0.0 { continue }
        b.add_box(x - 2.1, x + 2.1, F, 8.0, z - 2.1, z + 2.1, stone, ASHLAR);
        b.add_box(x - 2.3, x + 2.3, 7.6, 8.0, z - 2.3, z + 2.3, trim, 0.0);
        b.add_frustum(x, z, 8.0, 21.0, 1.75, 1.55, 8, stone, ASHLAR, false);
        for (y, r) in [(21.0, 1.55), (31.5, 1.15)] {
            // Balcony on corbels, with a railing
            lathe(b, (x, z), &[(y - 1.1, r), (y - 0.6, r + 0.25), (y - 0.3, r + 0.7), (y, r + 0.95), (y + 0.2, r + 0.95), (y + 0.2, r * 0.8)], 16, (0.0, 0.0), trim, 0.0);
            lathe(b, (x, z), &[(y + 0.2, r + 0.9), (y + 1.1, r + 0.9), (y + 1.1, r + 0.78), (y + 0.2, r + 0.78)], 16, (0.0, 0.0), stone, 0.0);
        }
        lathe(b, (x, z), &[(21.2, 1.18), (31.0, 1.05)], 16, (8.0, 0.03), stone, 0.0);
        for y in [24.0, 27.5] {
            lathe(b, (x, z), &[(y, 1.16), (y + 0.1, 1.24), (y + 0.6, 1.24), (y + 0.7, 1.16)], 16, (0.0, 0.0), blue, 0.0);
        }
        for i in 0..8 {
            let (s, cs) = (i as f64 * std::f64::consts::FRAC_PI_4).sin_cos();
            b.add_frustum(x + cs * 0.85, z + s * 0.85, 31.6, 34.6, 0.12, 0.12, 5, trim, 0.0, false);
        }
        lathe(b, (x, z), &[(31.6, 0.45), (34.6, 0.45), (34.6, 1.15), (34.95, 1.15), (35.0, 0.95)], 12, (0.0, 0.0), stone, 0.0);
        dome(b, (x, z), 34.95, 0.95, 0.0, glaze);
    }
}

fn pyramid(b: &mut LmBuilder, seed: i32) {
    let stone = [[0.46, 0.42, 0.34], [0.52, 0.47, 0.37], [0.42, 0.33, 0.25]][(luck(seed, 0) * 3.0) as usize % 3];
    let (trim, red) = (mul(stone, 1.15), [0.42, 0.12, 0.07]);
    let n = 7 + (luck(seed, 1) * 3.0) as usize;
    let (base, top) = (22.0, 6.4);
    let h = 24.0 / n as f64;
    b.add_box(-24.0, 24.0, -4.5, 0.5, -24.0, 24.0, PLINTH, ASHLAR);
    for i in 0..n {
        let w = base + (top - base) * i as f64 / (n - 1) as f64;
        let y = 0.5 + h * i as f64;
        // Leaning wall, a sunk band, and a moulding that stands out
        for k in 0..4 {
            let f = Face::of((0.0, 0.0), (0.0, 0.0), k);
            for (y0, y1, a, c, col) in [(y, y + h * 0.62, w, w - 0.35, stone), (y + h * 0.62, y + h * 0.88, w - 0.10, w - 0.10, trim), (y + h * 0.88, y + h, w, w, trim)] {
                let q = [f.pt(b, -a, y0, a), f.pt(b, a, y0, a), f.pt(b, c, y1, c), f.pt(b, -c, y1, c)];
                let out = f.out(b);
                sheet(b, q, out, col, ASHLAR);
            }
        }
        b.add_box(-w, w, y + h - 0.02, y + h, -w, w, mul(stone, 0.9), 0.0);
    }
    let crown = 0.5 + h * n as f64;
    // Stairs up the four sides, between balustrades that end in heads
    let all = luck(seed, 2) < 0.55;
    for k in 0..4 {
        if !all && k != 0 { continue }
        let f = Face::of((0.0, 0.0), (0.0, 0.0), k);
        let run = base + 2.6 - (top - 0.3);
        let steps = (crown / 0.42).round() as i32;
        for i in 0..steps {
            let (y0, y1) = (crown * i as f64 / steps as f64, crown * (i + 1) as f64 / steps as f64);
            let (d0, d1) = (base + 2.6 - run * i as f64 / steps as f64, base + 2.6 - run * (i + 1) as f64 / steps as f64);
            let q = [f.pt(b, -2.9, y0, d0), f.pt(b, 2.9, y0, d0), f.pt(b, 2.9, y1, d0), f.pt(b, -2.9, y1, d0)];
            let n = f.out(b);
            sheet(b, q, n, trim, 0.0);
            let q = [f.pt(b, -2.9, y1, d0), f.pt(b, 2.9, y1, d0), f.pt(b, 2.9, y1, d1), f.pt(b, -2.9, y1, d1)];
            sheet(b, q, b.up, trim, 0.0);
        }
        for s in [-1.0, 1.0] {
            let (a0, a1) = (s * 2.9, s * 3.7);
            let (lo, hi) = ((0.0, base + 3.0), (crown + 0.55, top - 0.3));
            let q = [f.pt(b, a0, lo.0 + 0.6, lo.1), f.pt(b, a1, lo.0 + 0.6, lo.1), f.pt(b, a1, hi.0, hi.1), f.pt(b, a0, hi.0, hi.1)];
            let out = f.out(b).add(b.up);
            sheet(b, q, out, trim, ASHLAR);
            for (a, o) in [(a0, -s), (a1, s)] {
                let q = [f.pt(b, a, lo.0 + 0.6, lo.1), f.pt(b, a, hi.0, hi.1), f.pt(b, a, hi.0 - 2.5, hi.1), f.pt(b, a, -1.0, lo.1)];
                let n = f.along(b).scale(o);
                sheet(b, q, n, stone, ASHLAR);
            }
            // Heads of serpents
            let m = 0.5 * (a0 + a1);
            f.slab(b, (m - 0.62, m + 0.62), (-0.5, 1.5), (base + 2.8, base + 4.1), trim, 0.0);
            f.slab(b, (m - 0.50, m + 0.50), (0.35, 0.75), (base + 4.1, base + 5.0), trim, 0.0);
            f.slab(b, (m - 0.55, m + 0.55), (0.95, 1.4), (base + 4.1, base + 5.1), trim, 0.0);
            for e in [-0.3, 0.3] { f.slab(b, (m + e - 0.10, m + e + 0.10), (0.75, 0.95), (base + 4.75, base + 4.95), [0.66, 0.63, 0.55], 0.0); }
        }
    }
    // The temple on top
    let c = (0.0, -0.8);
    b.add_box(-5.2, 5.2, crown, crown + 0.5, -5.2, 4.6, trim, ASHLAR);
    let y = crown + 0.5;
    b.add_box(-4.4, 4.4, y, y + 4.4, c.1 - 3.6, c.1 + 3.4, stone, ASHLAR);
    for k in 0..4 {
        let f = Face::of(c, (4.4, if k == 0 { 3.4 } else { 3.6 }), k);
        let w = if k % 2 == 0 { 4.4 } else { 3.5 };
        f.slab(b, (-w - 0.25, w + 0.25), (y + 3.1, y + 3.45), (0.0, 0.25), trim, 0.0);
        f.slab(b, (-w - 0.05, w + 0.05), (y + 3.45, y + 4.0), (0.0, 0.06), red, 0.0);
        // A frieze of steps and keys
        for i in 0..8 {
            let a = w * (i as f64 / 3.5 - 1.0) * 0.88;
            f.slab(b, (a - 0.28, a + 0.28), (y + 3.52, y + 3.72), (0.06, 0.16), trim, 0.0);
            f.slab(b, (a - 0.12, a + 0.12), (y + 3.72, y + 3.92), (0.06, 0.16), trim, 0.0);
        }
        f.slab(b, (-w - 0.35, w + 0.35), (y + 4.0, y + 4.5), (-0.4, 0.35), trim, 0.0);
    }
    let f = Face::of(c, (4.4, 3.4), 0);
    for a in [-2.6, 0.0, 2.6] {
        f.slab(b, (a - 0.75, a + 0.75), (y, y + 2.6), (0.0, 0.04), DARK, 0.0);
        f.slab(b, (a - 1.0, a - 0.75), (y, y + 2.8), (0.0, 0.22), red, 0.0);
        f.slab(b, (a + 0.75, a + 1.0), (y, y + 2.8), (0.0, 0.22), red, 0.0);
        f.slab(b, (a - 1.0, a + 1.0), (y + 2.6, y + 2.85), (0.0, 0.25), red, 0.0);
    }
    // Roof comb, pierced
    for i in 0..4 {
        let (w, e) = (3.6 - 0.55 * i as f64, y + 4.5 + 1.25 * i as f64);
        b.add_box(-w, w, e, e + 0.40, -2.1, -1.0, trim, 0.0);
        let m = 5 - i;
        for j in 0..=m {
            let x = (w - 0.3) * (2.0 * j as f64 / m as f64 - 1.0);
            b.add_box(x - 0.3, x + 0.3, e + 0.40, e + 1.25, -1.95, -1.15, if j % 2 == 0 { stone } else { red }, 0.0);
        }
    }
    b.push_light(0.0, crown + 3.0, 6.5, 0.0);
    // Braziers
    for s in [-4.4, 4.4] {
        lathe(b, (s, 4.0), &[(y, 0.35), (y + 0.9, 0.22), (y + 1.3, 0.60), (y + 1.5, 0.60), (y + 1.45, 0.3)], 10, (0.0, 0.0), PLINTH, 0.0);
        lathe(b, (s, 4.0), &[(y + 1.4, 0.40), (y + 1.7, 0.36), (y + 2.2, 0.03)], 8, (0.0, 0.0), [1.0, 0.45, 0.12], 0.6);
    }
}

fn stave_church(b: &mut LmBuilder, seed: i32) {
    let wood = [[0.13, 0.075, 0.042], [0.20, 0.11, 0.055], [0.30, 0.075, 0.045]][(luck(seed, 0) * 3.0) as usize % 3];
    let (roof, trim) = ([0.085, 0.075, 0.068], mul(wood, 1.5));
    const F: f64 = 1.0;
    b.add_box(-12.0, 12.0, -4.5, F, -16.0, 15.0, PLINTH, ASHLAR);
    steps(b, Face::of((0.0, 0.0), (0.0, 15.0), 0), 2.6, (0.0, F), 0.17, 0.4, PLINTH);
    let ahead = Face::of((0.0, 0.0), (0.0, 0.0), 0);
    let dragon = |b: &mut LmBuilder, x: f64, y: f64, z: f64, s: f64| {
        // Neck, head and tongue at the end of a ridge
        let p = [[0.0, 0.0], [0.45, 0.75], [1.05, 1.35], [1.75, 1.55], [2.25, 1.25]];
        for (i, w) in p.windows(2).enumerate() {
            b.add_strut([x, y + w[0][1], z + s * w[0][0]], [x, y + w[1][1], z + s * w[1][0]], 0.17 - 0.03 * i as f64, trim, 0.0);
        }
    };
    // Gallery round the foot, with arches between its posts
    for k in 0..4 {
        let f = Face::of((0.0, -0.5), (9.4, 12.6), k);
        let (w, m) = if k % 2 == 0 { (9.4, 8) } else { (12.6, 10) };
        f.slab(b, (-w, w), (F, F + 1.15), (-0.12, 0.0), wood, BOARDS);
        f.slab(b, (-w, w), (3.35, 3.6), (-0.14, 0.04), trim, 0.0);
        for i in 0..=m {
            let a = w * (2.0 * i as f64 / m as f64 - 1.0);
            let (x, z) = f.at(a, -0.06);
            b.add_frustum(x, z, F, 3.4, 0.13, 0.12, 7, trim, 0.0, false);
            if i < m {
                let st = 2.0 * w / m as f64;
                for j in 0..4 {
                    let c = |j: f64| [a + st * j / 4.0, 2.55 + 0.75 * (std::f64::consts::PI * j / 4.0).sin(), -0.06];
                    f.strut(b, c(j as f64), c(j as f64 + 1.0), 0.05, trim);
                }
            }
        }
        // Lean-to over it
        let (w2, inner) = (w + 0.6, w - 2.4);
        let q = [f.pt(b, -w2, 3.35, 0.6), f.pt(b, w2, 3.35, 0.6), f.pt(b, inner, 5.7, -2.4), f.pt(b, -inner, 5.7, -2.4)];
        let out = f.out(b).add(b.up);
        sheet(b, q, out, roof, BOARDS);
        sheet(b, q.map(|p| p.sub(b.up.scale(0.1))), out.neg(), wood, 0.0);
    }
    b.add_box(-7.0, 7.0, F, 7.2, -10.7, 9.7, wood, BOARDS);
    // Two storeys of steep roofs along the nave, then across, then the turret
    for (half, z0, z1, y0, y1) in [(7.0, -10.7, 9.7, 7.2, 14.6), (4.3, -8.4, 7.6, 13.6, 20.4)] {
        b.add_box(-half, half, y0 - 2.0, y0, z0, z1, wood, BOARDS);
        gable(b, ahead, half, (z0, z1), (y0, y1), 0.7, roof, wood, BOARDS);
        for (z, s) in [(z0 - 0.4, -1.0), (z1 + 0.4, 1.0)] {
            dragon(b, 0.0, y1 + 0.1, z, s);
        }
        for i in 0..10 {
            let z = z0 + (z1 - z0) * (i as f64 + 0.5) / 10.0;
            b.add_box(-0.05, 0.05, y1 + 0.2, y1 + 0.75, z - 0.35, z + 0.35, trim, 0.0);
        }
    }
    for k in [1usize, 3] {
        let f = Face::of((0.0, -0.5), (0.0, 0.0), k);
        f.slab(b, (-2.6, 2.6), (F, 8.2), (6.0, 8.4), wood, BOARDS);
        gable(b, f, 2.6, (0.0, 8.4), (8.2, 13.2), 0.5, roof, wood, BOARDS);
        let e = Face::of((0.0, -0.5), (8.4, 0.0), k);
        opening(b, e, 0.0, 6.0, 0.55, 2.0, 0.0, (0.16, 0.14), trim, Fill::Glass(0.9));
        let side = Face::of((0.0, -0.5), (7.0, 0.0), k);
        for a in [-8.0, -5.4, 5.4, 8.0] {
            opening(b, side, a, 5.75, 0.36, 1.1, 0.0, (0.12, 0.12), trim, Fill::Glass(0.9));
        }
        let high = Face::of((0.0, -0.4), (4.3, 0.0), k);
        for i in 0..6 { opening(b, high, -6.5 + 2.6 * i as f64, 12.3, 0.28, 0.9, 0.0, (0.1, 0.1), trim, Fill::Glass(0.9)); }
    }
    for (w, y0, y1, e) in [(1.9, 19.0, 23.0, 26.5), (1.25, 25.5, 28.0, 36.5)] {
        b.add_box(-w, w, y0, y1, -0.4 - w, -0.4 + w, wood, BOARDS);
        for k in 0..4 {
            let f = Face::of((0.0, -0.4), (w, w), k);
            opening(b, f, 0.0, y1 - 1.7, 0.4, 1.3, 0.0, (0.12, 0.12), trim, Fill::Dark);
        }
        swept(b, (0.0, -0.4), if e > 30.0 { 0.06 } else { 1.25 }, w + 0.75, (e, y1), 0.15, roof, wood);
    }
    b.add_strut([0.0, 36.3, -0.4], [0.0, 38.4, -0.4], 0.06, GOLD, 0.0);
    // Round choir with its cone
    lathe(b, (0.0, -10.7), &[(F, 3.4), (7.0, 3.4)], 14, (0.0, 0.0), wood, BOARDS);
    b.add_frustum(0.0, -10.7, 6.8, 12.4, 4.0, 0.05, 14, roof, BOARDS, false);
    // Porch with a carved door
    let porch = Face::of((0.0, 0.0), (0.0, 12.1), 0);
    porch.slab(b, (-1.9, 1.9), (F, 4.6), (-2.4, 0.9), wood, BOARDS);
    gable(b, ahead, 1.9, (9.0, 13.0), (4.6, 8.4), 0.6, roof, wood, BOARDS);
    dragon(b, 0.0, 8.5, 13.3, 1.0);
    let door = Face { z: 13.0, ..porch };
    opening(b, door, 0.0, F, 1.05, 3.1, 0.0, (0.40, 0.22), trim, Fill::Door);
    opening(b, door, 0.0, 4.9, 0.4, 1.3, 0.0, (0.14, 0.14), trim, Fill::Glass(0.9));
    b.push_light(0.0, 3.0, 15.0, 0.0);
}

fn temple_tower(b: &mut LmBuilder, seed: i32) {
    let stone = [[0.50, 0.38, 0.26], [0.44, 0.27, 0.19], [0.56, 0.51, 0.42]][(luck(seed, 0) * 3.0) as usize % 3];
    let trim = mul(stone, 1.15);
    // Two platforms
    b.add_box(-15.0, 15.0, -4.5, 1.4, -22.0, 21.0, PLINTH, ASHLAR);
    b.add_box(-12.0, 12.0, 1.4, 3.2, -19.5, 16.0, stone, ASHLAR);
    b.add_box(-12.25, 12.25, 2.9, 3.2, -19.75, 16.25, trim, 0.0);
    steps(b, Face::of((0.0, 0.0), (0.0, 21.0), 0), 4.0, (0.0, 1.4), 0.18, 0.38, PLINTH);
    steps(b, Face::of((0.0, 0.0), (0.0, 16.0), 0), 3.0, (1.4, 3.2), 0.18, 0.36, trim);
    const F: f64 = 3.2;
    // The tower stands on a star of offsets and leans in as it climbs
    let spire = |b: &mut LmBuilder, c: (f64, f64), y0: f64, w: f64, h: f64, wall: f64| {
        let plan = [(1.0, 0.34), (0.88, 0.62), (0.74, 0.74), (0.62, 0.88), (0.34, 1.0)];
        for &(px, pz) in &plan {
            b.add_box(c.0 - w * px, c.0 + w * px, y0, y0 + wall, c.1 - w * pz, c.1 + w * pz, stone, ASHLAR);
        }
        for i in 0..4 {
            let y = y0 + wall * (0.12 + 0.26 * i as f64);
            for &(px, pz) in &plan {
                b.add_box(c.0 - w * px - 0.14, c.0 + w * px + 0.14, y, y + 0.22, c.1 - w * pz - 0.14, c.1 + w * pz + 0.14, trim, 0.0);
            }
        }
        let n = if w > 5.0 { 16 } else { 9 };
        for i in 0..n {
            let (t0, t1) = (i as f64 / n as f64, (i + 1) as f64 / n as f64);
            let r = |t: f64| w * (1.0 - 0.66 * t.powf(2.1));
            let (y, y1) = (y0 + wall + h * t0, y0 + wall + h * t1);
            for (j, &(px, pz)) in plan.iter().enumerate() {
                let (a, c1) = (r(t0) * 1.02, r(t0));
                let (m, col) = (y + (y1 - y) * 0.66, if j == 0 || j == 4 { trim } else { stone });
                b.add_box(c.0 - c1 * px * 0.96, c.0 + c1 * px * 0.96, y, m, c.1 - c1 * pz * 0.96, c.1 + c1 * pz * 0.96, stone, 0.0);
                b.add_box(c.0 - a * px, c.0 + a * px, m, y1, c.1 - a * pz, c.1 + a * pz, col, 0.0);
            }
        }
        let (t, r) = (y0 + wall + h, w * 0.34);
        lathe(b, c, &[(t, r * 0.9), (t + r * 0.5, r * 0.9)], 16, (0.0, 0.0), stone, 0.0);
        lathe(b, c, &[(t + r * 0.45, r * 0.9), (t + r * 0.55, r * 1.35), (t + r * 0.85, r * 1.55), (t + r * 1.15, r * 1.35), (t + r * 1.3, r * 0.6), (t + r * 1.32, 0.02)], 72, (24.0, 0.05), trim, 0.0);
        let t = t + r * 1.3;
        lathe(b, c, &[(t, r * 0.35), (t + r * 0.2, r * 0.25), (t + r * 0.5, r * 0.55), (t + r * 0.85, r * 0.5), (t + r * 1.05, r * 0.16), (t + r * 1.25, r * 0.24), (t + r * 1.8, 0.01)], 14, (0.0, 0.0), GOLD, 0.0);
        t + r * 1.8
    };
    let c = (0.0, -10.0);
    spire(b, c, F, 6.4, 22.0, 8.0);
    for (dx, dz) in [(-1.0, 0.0), (1.0, 0.0), (0.0, -1.0)] {
        spire(b, (dx * 6.0, c.1 + dz * 6.0), F, 2.5, 8.0, 7.0);
    }
    for (x, z) in [(-12.8, -20.0), (12.8, -20.0), (12.8, 18.4), (-12.8, 18.4)] { spire(b, (x, z), 1.4, 1.35, 4.2, 2.4); }
    for k in [1usize, 2, 3] {
        let f = Face::of(c, (8.55, 8.55), k);
        opening(b, f, 0.0, F + 1.0, 0.7, 3.0, 0.45, (0.3, 0.25), trim, Fill::Dark);
    }
    // Halls before it, under stepped roofs
    for (z, w, wall, n) in [(-0.6, 6.8, 6.0, 9), (9.8, 4.6, 5.0, 7)] {
        let open = z > 5.0;
        let d = if open { 4.2 } else { 5.8 };
        if open {
            b.add_box(-w, w, F, F + 0.5, z - d, z + d, trim, 0.0);
            for (i, j) in (0..4).flat_map(|i| (0..4).map(move |j| (i, j))) {
                if i % 3 != 0 && j % 3 != 0 { continue }
                let (x, y) = (w * 0.86 * (i as f64 / 1.5 - 1.0), F + 0.5);
                let q = (x, z + d * 0.86 * (j as f64 / 1.5 - 1.0));
                lathe(b, q, &[(y, 0.52), (y + 0.35, 0.52), (y + 0.45, 0.34), (y + 1.5, 0.36), (y + 1.6, 0.46), (y + 1.8, 0.46), (y + 1.9, 0.33), (y + 3.3, 0.30), (y + 3.5, 0.50), (y + 3.8, 0.42), (y + 4.0, 0.68), (y + 4.5, 0.70)], 12, (0.0, 0.0), trim, 0.0);
            }
        } else {
            b.add_box(-w, w, F, F + wall, z - d, z + d, stone, ASHLAR);
            for k in [1usize, 3] {
                let f = Face::of((0.0, z), (w, d), k);
                for a in [-3.4, 0.0, 3.4] { opening(b, f, a, F + 1.3, 0.9, 3.2, 0.45, (0.28, 0.3), trim, Fill::Glass(0.8)); }
                for a in [-1.7, 1.7, -5.2, 5.2] { f.slab(b, (a - 0.3, a + 0.3), (F, F + wall), (0.0, 0.35), trim, 0.0); }
            }
        }
        for i in 0..n {
            let s = 1.0 - 0.88 * i as f64 / n as f64;
            let y = F + wall + 0.72 * i as f64;
            b.add_box(-w * s - 0.55, w * s + 0.55, y, y + 0.34, z - d * s - 0.55, z + d * s + 0.55, trim, 0.0);
            b.add_box(-w * s, w * s, y + 0.34, y + 0.72, z - d * s, z + d * s, stone, 0.0);
        }
        let y = F + wall + 0.72 * n as f64;
        lathe(b, (0.0, z), &[(y, 0.7), (y + 0.3, 0.95), (y + 0.6, 0.6), (y + 0.8, 0.3), (y + 1.2, 0.45), (y + 1.9, 0.02)], 14, (0.0, 0.0), GOLD, 0.0);
    }
    b.push_light(0.0, 6.5, 9.8, 0.0);
}

fn earthen(b: &mut LmBuilder, seed: i32) {
    let mud = [[0.46, 0.30, 0.17], [0.52, 0.37, 0.23], [0.42, 0.24, 0.14]][(luck(seed, 0) * 3.0) as usize % 3];
    let (pale, pole) = (mul(mud, 1.10), [0.16, 0.10, 0.06]);
    b.add_box(-21.0, 21.0, -4.5, 1.6, -18.0, 17.0, mul(mud, 0.85), 0.0);
    steps(b, Face::of((0.0, 0.0), (0.0, 17.0), 0), 4.5, (0.0, 1.6), 0.18, 0.42, mul(mud, 0.9));
    const F: f64 = 1.6;
    // Rounded by many hands: a block that leans in, `cut` corners
    let lump = |b: &mut LmBuilder, x: f64, z: f64, w: f64, d: f64, y0: f64, y1: f64, lean: f64| {
        let o = b.origin;
        b.origin = b.pt(x, 0.0, z);
        let rings: Vec<_> = (0..=4).map(|i| {
            let t = i as f64 / 4.0;
            let k = 1.0 - lean * t;
            (y0 + (y1 - y0) * t, w * k, d * k, (w.min(d) * 0.30).min(0.7))
        }).collect();
        b.add_post(&rings, mud);
        let (w, d, c) = (w * (1.0 - lean), d * (1.0 - lean), (w.min(d) * 0.30).min(0.7));
        b.add_box(-w + c, w - c, y1 - 0.3, y1, -d + 0.02, d - 0.02, pale, 0.0);
        b.add_box(-w + 0.02, w - 0.02, y1 - 0.3, y1 - 0.01, -d + c, d - c, pale, 0.0);
        b.origin = o;
    };
    let cone = |b: &mut LmBuilder, x: f64, z: f64, y: f64, r: f64, h: f64| {
        lathe(b, (x, z), &[(y - 0.3, r), (y + h * 0.35, r * 0.92), (y + h * 0.7, r * 0.55), (y + h * 0.93, r * 0.20), (y + h, 0.02)], 9, (0.0, 0.0), pale, 0.0);
    };
    lump(b, 0.0, -2.5, 17.0, 13.0, F, 11.0, 0.035);
    // Half round piers all along the walls, each with its horn
    for k in 0..4 {
        let f = Face::of((0.0, -2.5), (16.8, 12.8), k);
        let (w, n) = if k % 2 == 0 { (15.6, 13) } else { (11.8, 10) };
        for i in 0..n {
            let a = w * (2.0 * i as f64 / (n - 1) as f64 - 1.0);
            if k == 0 && [-9.5f64, 0.0, 9.5].iter().any(|t| (a - t).abs() < 2.6) { continue }
            let (x, z) = f.at(a, 0.0);
            lathe(b, (x, z), &[(F, 0.85), (F + 4.0, 0.72), (11.0, 0.56), (11.6, 0.55)], 10, (0.0, 0.0), mud, 0.0);
            cone(b, x, z, 11.6, 0.55, 1.7);
            if i % 2 == 0 {
                for y in [7.0, 9.4] {
                    for e in [-0.28, 0.28] {
                        f.strut(b, [a + e, y, 0.3], [a + e, y + 0.05, 1.75], 0.065, pole);
                    }
                }
            } else if i + 1 < n {
                let m = a + w / (n - 1) as f64;
                f.slab(b, (m - 0.42, m + 0.42), (F + 3.4, F + 4.9), (-0.2, 0.05), DARK, 0.0);
            }
        }
    }
    // Three towers on the front
    for (x, w, h) in [(-9.5, 2.3, 17.0), (0.0, 2.9, 21.5), (9.5, 2.3, 17.0)] {
        lump(b, x, 10.4, w, 2.2, F, h, 0.26);
        let f = Face::of((x, 10.4), (w, 2.2), 0);
        let rows = ((h - 6.0) / 2.3) as i32;
        for j in 0..rows {
            let y = 6.2 + 2.3 * j as f64;
            let t = (y - F) / (h - F) * 0.26;
            for k in 0..4 {
                if k == 2 && y < 11.5 { continue }
                let f = Face::of((x, 10.4), (w * (1.0 - t), 2.2 * (1.0 - t)), k);
                for i in 0..4 {
                    let a = (i as f64 - 1.5) * 0.36 * w * (1.0 - t);
                    f.strut(b, [a, y, -0.2], [a, y + 0.06, 1.25], 0.075, pole);
                }
            }
        }
        for s in [-1.0, 1.0] {
            // Ribs up the front
            for i in 0..5 {
                let (y0, y1) = (F + (h - F) * i as f64 / 5.0, F + (h - F) * (i + 1) as f64 / 5.0);
                let e = |y: f64| [s * w * 0.62 * (1.0 - 0.26 * (y - F) / (h - F)), y, 0.12 - 2.2 * 0.26 * (y - F) / (h - F)];
                f.strut(b, e(y0), e(y1), 0.30, pale);
            }
        }
        cone(b, x, 10.4, h, w * 0.62, 3.6);
        lathe(b, (x, 10.4), &[(h + 3.4, 0.05), (h + 3.7, 0.24), (h + 4.05, 0.20), (h + 4.25, 0.02)], 8, (0.0, 0.0), [0.74, 0.71, 0.62], 0.0);
        for (sx, sz) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] { cone(b, x + sx * w * 0.62, 10.4 + sz * 1.35, h, 0.38, 1.6); }
        opening(b, Face { z: f.z + 0.02, ..f }, 0.0, F, 0.95, 3.3, 0.45, (0.5, 0.35), pale, Fill::Door);
    }
    // Vents on the roof
    for (i, j) in (0..5).flat_map(|i| (0..3).map(move |j| (i, j))) {
        let (x, z) = (-12.0 + 6.0 * i as f64, -11.0 + 5.0 * j as f64);
        lathe(b, (x, z), &[(10.8, 0.45), (11.5, 0.42), (11.75, 0.30), (11.85, 0.02)], 8, (0.0, 0.0), pale, 0.0);
    }
}

fn long_house(b: &mut LmBuilder, seed: i32) {
    let thatch = [[0.27, 0.205, 0.125], [0.33, 0.26, 0.17], [0.22, 0.17, 0.12]][(luck(seed, 0) * 3.0) as usize % 3];
    let (wood, red, pale) = ([0.20, 0.115, 0.060], [0.36, 0.070, 0.045], [0.66, 0.62, 0.52]);
    // Platforms of coral blocks
    b.add_box(-15.0, 15.0, -4.5, 1.1, -23.0, 22.0, [0.44, 0.42, 0.37], ASHLAR);
    b.add_box(-11.5, 11.5, 1.1, 2.2, -20.5, 15.5, [0.52, 0.49, 0.43], ASHLAR);
    steps(b, Face::of((0.0, 0.0), (0.0, 22.0), 0), 4.0, (0.0, 1.1), 0.18, 0.4, [0.44, 0.42, 0.37]);
    steps(b, Face::of((0.0, 0.0), (0.0, 15.5), 0), 3.2, (1.1, 2.2), 0.18, 0.4, [0.52, 0.49, 0.43]);
    const F: f64 = 2.2;
    b.add_box(-7.2, 7.2, F, 6.6, -17.0, 9.5, wood, BOARDS);
    // The ridge sags in the middle and rises to horns at both ends
    const N: usize = 16;
    let (z0, z1) = (-21.0, 14.5);
    let ring = |i: usize| {
        let t = 2.0 * i as f64 / N as f64 - 1.0;
        let m = 0.5 * (z0 + z1) + 0.5 * (z1 - z0) * t;
        (m, 17.5 + 7.5 * t.powi(4) + 2.0 * t * t, 5.3 + 0.9 * t * t, 8.9)
    };
    for i in 0..N {
        let (p, q) = (ring(i), ring(i + 1));
        // Gables lean out: the ridge reaches further than the eaves
        let lean = |r: (f64, f64, f64, f64), h: f64| r.0 + 0.16 * (r.0 + 3.0) * h * h;
        for s in [-1.0, 1.0] {
            const M: usize = 5;
            let at = |b: &LmBuilder, r: (f64, f64, f64, f64), j: usize, under: f64| {
                let h = j as f64 / M as f64;
                // Hollow slope
                b.pt(s * (r.3 * (1.0 - h) - 1.7 * (std::f64::consts::PI * h).sin()).max(0.0) - s * under, r.2 + (r.1 - r.2) * h - under, lean(r, h))
            };
            for j in 0..M {
                let k = [at(b, p, j, 0.0), at(b, q, j, 0.0), at(b, q, j + 1, 0.0), at(b, p, j + 1, 0.0)];
                let out = b.up.add(b.right.scale(s));
                sheet(b, k, out, mul(thatch, 0.88 + 0.12 * (j % 2) as f32), BOARDS);
                let k = [at(b, p, j, 0.28), at(b, q, j, 0.28), at(b, q, j + 1, 0.28), at(b, p, j + 1, 0.28)];
                sheet(b, k, out.neg(), mul(thatch, 0.55), 0.0);
                if i == 0 || i == N - 1 {
                    let r = if i == 0 { p } else { q };
                    let g = if i == 0 { -1.0 } else { 1.0 };
                    // Carved boards along the gable
                    let (u, v) = (at(b, r, j, 0.1), at(b, r, j + 1, 0.1));
                    let (u, v) = (u.add(b.fwd.scale(0.12 * g)), v.add(b.fwd.scale(0.12 * g)));
                    let w = b.up.scale(0.38);
                    for (k, c) in [(0.0, red), (0.14, pale)] {
                        let o = b.fwd.scale(k * g);
                        let w = w.scale(if k > 0.0 { 0.35 } else { 1.0 });
                        let n = b.fwd.scale(g);
                        sheet(b, [u.sub(w).add(o), v.sub(w).add(o), v.add(w).add(o), u.add(w).add(o)], n, c, 0.0);
                    }
                    let n = b.fwd.scale(-g);
                    sheet(b, [u.sub(w), v.sub(w), v.add(w), u.add(w)], n, wood, 0.0);
                }
            }
        }
        b.add_strut([0.0, p.1 + 0.05, lean(p, 1.0)], [0.0, q.1 + 0.05, lean(q, 1.0)], 0.24, mul(thatch, 0.7), 0.0);
        if i % 2 == 0 {
            for s in [-1.0, 1.0] {
                // Posts under the eaves, banded
                let x = s * 8.0;
                lathe(b, (x, p.0.clamp(-19.0, 13.0)), &[(F, 0.30), (F + 1.0, 0.27), (F + 1.05, 0.33), (F + 1.4, 0.33), (F + 1.45, 0.26), (6.4, 0.24)], 9, (0.0, 0.0), if i % 4 == 0 { red } else { wood }, 0.0);
            }
        }
    }
    // Front wall under the gable, painted in bands of teeth
    let f = Face::of((0.0, 0.0), (0.0, 9.5), 0);
    for j in 0..6 {
        let y = 6.6 + 1.55 * j as f64;
        let w = 7.0 * (1.0 - j as f64 / 6.4);
        f.slab(b, (-w, w), (y, y + 1.55), (-0.3, 0.0), wood, BOARDS);
        let n = ((w / 0.62) as i32).max(1);
        for i in -n..n {
            let a = (i as f64 + 0.5) * w / n as f64;
            let h = 0.45 * w / n as f64;
            let q = [f.pt(b, a - h, y + 0.2, 0.05), f.pt(b, a + h, y + 0.2, 0.05), f.pt(b, a, y + 1.1, 0.05), f.pt(b, a, y + 1.1, 0.05)];
            let o = f.out(b);
            sheet(b, q, o, if (i + j) & 1 == 0 { red } else { pale }, 0.0);
        }
    }
    opening(b, f, 0.0, F, 1.15, 3.6, 0.0, (0.45, 0.30), red, Fill::Door);
    for a in [-4.4, 4.4] {
        f.slab(b, (a - 0.9, a + 0.9), (F + 1.2, F + 3.0), (0.0, 0.05), [0.95, 0.66, 0.34], 0.20);
        for i in 0..5 { f.slab(b, (a - 0.8 + 0.4 * i as f64 - 0.05, a - 0.8 + 0.4 * i as f64 + 0.05), (F + 1.1, F + 3.1), (0.05, 0.14), wood, 0.0); }
    }
    // Ancestors carved in posts beside the way
    for (x, z) in [(-5.4, 17.6), (5.4, 17.6), (-5.4, 20.4), (5.4, 20.4)] {
        let tone = if z > 18.0 { red } else { wood };
        lathe(b, (x, z), &[(1.1, 0.42), (1.9, 0.44), (2.0, 0.30), (2.5, 0.46), (3.3, 0.48), (3.5, 0.26), (3.7, 0.40), (4.5, 0.44), (4.7, 0.30), (4.9, 0.52), (5.1, 0.50), (5.4, 0.12)], 10, (0.0, 0.0), tone, 0.0);
        for s in [-1.0, 1.0] {
            b.add_strut([x + s * 0.42, 3.2, z], [x + s * 0.22, 2.4, z + 0.42], 0.10, tone, 0.0);
            b.add_box(x + s * 0.17 - 0.07, x + s * 0.17 + 0.07, 4.05, 4.2, z + 0.36, z + 0.45, pale, 0.0);
        }
        b.add_box(x - 0.2, x + 0.2, 3.72, 3.82, z + 0.33, z + 0.43, pale, 0.0);
    }
    // The great post that carries the ridge
    lathe(b, (0.0, 13.0), &[(F, 0.42), (F + 1.2, 0.36), (F + 1.3, 0.46), (F + 1.9, 0.46), (F + 2.0, 0.34), (16.0, 0.28), (22.6, 0.22)], 10, (0.0, 0.0), red, 0.0);
}

/// A triumphal arch one can look through both ways along the street.
pub(crate) fn arch(b: &mut LmBuilder, seed: i32) {
    let stone = [[0.60, 0.56, 0.47], [0.55, 0.53, 0.49], [0.64, 0.60, 0.54]][(luck(seed, 0) * 3.0) as usize % 3];
    let (trim, deep) = (mul(stone, 1.12), mul(stone, 0.80));
    b.add_box(-16.5, 16.5, -4.5, 0.5, -10.0, 10.0, PLINTH, ASHLAR);
    b.add_box(-14.6, 14.6, 0.5, 0.9, -7.6, 7.6, trim, 0.0);
    const F: f64 = 0.9;
    const D: f64 = 5.2;
    let half = 4.6;
    let v = outline(half, F, 16.4, 0.0);
    for s in [-1.0f64, 1.0] {
        let x = |a: f64, c: f64| ((s * a).min(s * c), (s * a).max(s * c));
        let (x0, x1) = x(half, 12.6);
        b.add_box(x0, x1, F, 18.6, -D, D, stone, ASHLAR);
        let (x0, x1) = x(half - 0.15, 12.9);
        b.add_box(x0, x1, F, 2.9, -D - 0.3, D + 0.3, trim, 0.0);
        b.add_box(x0, x1, 12.0, 12.6, -D - 0.22, D + 0.22, trim, 0.0);
        // Side: a small arch and a panel over it
        let f = Face::of((0.0, 0.0), (12.6, 0.0), if s > 0.0 { 1 } else { 3 });
        opening(b, f, 0.0, F, 1.9, 8.6, 0.0, (0.55, 0.40), trim, Fill::Dark);
        f.slab(b, (-3.0, 3.0), (13.6, 17.2), (0.0, 0.18), deep, 0.0);
    }
    for k in [0usize, 2] {
        let f = Face::of((0.0, 0.0), (0.0, D), k);
        let n = f.out(b);
        for w in v.windows(2) {
            let (p, q) = (w[0], w[1]);
            if p.1 < 5.0 && q.1 < 5.0 { continue }
            let t = [f.pt(b, p.0, p.1, 0.0), f.pt(b, q.0, q.1, 0.0), f.pt(b, q.0, 18.6, 0.0), f.pt(b, p.0, 18.6, 0.0)];
            if (p.0 - q.0).abs() > 1e-3 { sheet(b, t, n, stone, ASHLAR); }
        }
        // Mouldings of the arch, keystone
        let m = v.len();
        for (grow, wide, e) in [(0.0, 0.55, 0.35), (0.55, 0.30, 0.55)] {
            for i in 1..m - 2 {
                let g = |q: (f64, f64), r: f64| {
                    let c = F + 16.4 - half;
                    let l = q.0.hypot((q.1 - c).max(0.0)).max(1e-6);
                    (q.0 * (1.0 + r / l), if q.1 > c { c + (q.1 - c) * (1.0 + r / l) } else { q.1 })
                };
                let (p, q, r, t) = (g(v[i], grow), g(v[i + 1], grow), g(v[i + 1], grow + wide), g(v[i], grow + wide));
                let k4 = [f.pt(b, p.0, p.1, e), f.pt(b, q.0, q.1, e), f.pt(b, r.0, r.1, e), f.pt(b, t.0, t.1, e)];
                sheet(b, k4, n, trim, 0.0);
                let up = f.along(b).scale(p.0 + q.0).add(b.up.scale(p.1 + q.1 - 24.0));
                let k4 = [f.pt(b, r.0, r.1, e), f.pt(b, t.0, t.1, e), f.pt(b, t.0, t.1, 0.0), f.pt(b, r.0, r.1, 0.0)];
                sheet(b, k4, up, trim, 0.0);
                let k4 = [f.pt(b, p.0, p.1, e), f.pt(b, q.0, q.1, e), f.pt(b, q.0, q.1, 0.0), f.pt(b, p.0, p.1, 0.0)];
                sheet(b, k4, up.neg(), deep, 0.0);
            }
        }
        f.slab(b, (-0.6, 0.6), (16.9, 18.6), (0.0, 0.85), trim, 0.0);
        // Columns before the piers, with a relief between them
        for s in [-1.0, 1.0] {
            for a in [5.9, 11.4] {
                let c = f.at(s * a, 0.75);
                f.slab(b, (s * a - 0.85, s * a + 0.85), (F, 3.3), (0.0, 1.6), trim, 0.0);
                lathe(b, c, &[(3.3, 0.70), (3.55, 0.70), (3.65, 0.56), (4.0, 0.55), (9.0, 0.53), (15.4, 0.46)], 48, (12.0, 0.035), trim, 0.0);
                lathe(b, c, &[(15.4, 0.47), (15.7, 0.58), (15.75, 0.50), (16.6, 0.80), (17.0, 0.85)], 12, (0.0, 0.0), trim, 0.0);
                f.slab(b, (s * a - 0.85, s * a + 0.85), (17.0, 18.6), (0.0, 1.6), trim, 0.0);
            }
            let (a, c) = ((s * 7.0).min(s * 10.3), (s * 7.0).max(s * 10.3));
            for (y0, y1) in [(4.2, 10.8), (13.3, 16.6)] {
                f.slab(b, (a - 0.2, c + 0.2), (y0 - 0.2, y1 + 0.2), (0.0, 0.14), trim, 0.0);
                f.slab(b, (a, c), (y0, y1), (0.14, 0.16), deep, 0.0);
                // Figures standing in it
                let n = 4;
                for i in 0..n {
                    let x = a + (c - a) * (i as f64 + 0.5) / n as f64;
                    let h = (y1 - y0) * (0.62 + 0.16 * luck(seed, 50 + i));
                    let (y, r) = (y0, h * 0.115);
                    f.slab(b, (x - r, x + r), (y, y + h * 0.55), (0.16, 0.32), stone, 0.0);
                    f.slab(b, (x - r * 1.25, x + r * 1.25), (y + h * 0.5, y + h * 0.84), (0.16, 0.40), stone, 0.0);
                    f.slab(b, (x - r * 0.55, x + r * 0.55), (y + h * 0.86, y + h), (0.16, 0.38), stone, 0.0);
                    f.strut(b, [x + r, y + h * 0.78, 0.3], [x + r * 2.0, y + h * (0.55 + 0.4 * luck(seed, 60 + i)), 0.34], r * 0.36, stone);
                }
            }
        }
        f.slab(b, (-13.4, 13.4), (18.6, 19.4), (-0.2, 0.9), trim, 0.0);
        f.slab(b, (-13.0, 13.0), (19.4, 20.8), (-0.2, 0.45), deep, 0.0);
        for i in 0..23 {
            let a = 12.4 * (i as f64 / 11.0 - 1.0);
            f.slab(b, (a - 0.17, a + 0.17), (19.5, 20.7), (0.45, 0.58), trim, 0.0);
            f.slab(b, (a - 0.28, a + 0.28), (21.0, 21.35), (0.4, 1.15), trim, 0.0);
        }
        f.slab(b, (-13.9, 13.9), (21.35, 21.9), (-0.2, 1.4), trim, 0.0);
        f.slab(b, (-7.5, 7.5), (23.0, 26.2), (-0.2, 0.18), trim, 0.0);
        f.slab(b, (-7.1, 7.1), (23.3, 25.9), (0.18, 0.2), deep, 0.0);
        f.slab(b, (-13.3, 13.3), (26.9, 27.6), (-0.4, 0.5), trim, 0.0);
    }
    // The vault, coffered
    for w in v.windows(2) {
        let (p, q) = (w[0], w[1]);
        let q4 = [b.pt(p.0, p.1, -D), b.pt(q.0, q.1, -D), b.pt(q.0, q.1, D), b.pt(p.0, p.1, D)];
        let inward = b.right.scale(-(p.0 + q.0)).add(b.up.scale(20.0 - p.1 - q.1));
        sheet(b, q4, inward, stone, ASHLAR);
        if p.1.min(q.1) > 11.0 {
            for i in 0..=5 {
                let z = D * (i as f64 / 2.5 - 1.0) * 0.95;
                b.add_strut([p.0, p.1 - 0.05, z], [q.0, q.1 - 0.05, z], 0.14, trim, 0.0);
            }
            b.add_strut([q.0, q.1 - 0.05, -D], [q.0, q.1 - 0.05, D], 0.14, trim, 0.0);
        }
    }
    b.add_box(-12.9, 12.9, 18.6, 27.4, -D, D, stone, ASHLAR);
    b.push_light(0.0, 9.0, 8.0, 0.0);
}

/// A clock tower with dials on its four sides.
pub(crate) fn clock_tower(b: &mut LmBuilder, seed: i32) {
    let brick = luck(seed, 0) < 0.5;
    let wall = if brick { [0.36, 0.17, 0.11] } else { [0.54, 0.49, 0.39] };
    let mark = if brick { BRICK } else { ASHLAR };
    let trim = [0.60, 0.56, 0.48];
    let roof = if luck(seed, 1) < 0.4 { [0.17, 0.30, 0.25] } else { SLATE };
    b.add_box(-10.0, 10.0, -4.5, 0.6, -10.0, 10.0, PLINTH, ASHLAR);
    b.add_box(-6.4, 6.4, 0.6, 2.2, -6.4, 6.4, trim, ASHLAR);
    b.add_box(-4.9, 4.9, 0.6, 34.0, -4.9, 4.9, wall, mark);
    for (y, w) in [(8.6, 5.3), (17.4, 5.25), (26.2, 5.25), (33.6, 5.7), (34.1, 6.0)] { b.add_box(-w, w, y, y + 0.5, -w, w, trim, 0.0); }
    b.add_box(-5.6, 5.6, 34.6, 44.0, -5.6, 5.6, wall, mark);
    for (y, w) in [(43.6, 5.95), (44.1, 6.25)] { b.add_box(-w, w, y, y + 0.5, -w, w, trim, 0.0); }
    let (hour, minute) = (luck(seed, 3) * std::f64::consts::TAU, luck(seed, 4) * std::f64::consts::TAU);
    for k in 0..4 {
        let f = Face::of((0.0, 0.0), (4.9, 4.9), k);
        if k == 0 { opening(b, f, 0.0, 0.6, 1.3, 4.8, 1.0, (0.5, 1.6), trim, Fill::Door); }
        for a in [-4.9, 4.9] { f.slab(b, (a - 0.7, a + 0.7), (0.6, 34.0), (-0.75, 0.35), trim, ASHLAR); }
        for y in [10.2, 18.9, 27.4] {
            for a in [-1.9, 0.0, 1.9] {
                opening(b, f, a, y, 0.55, 5.6, 1.0, (0.22, 0.24), trim, Fill::Glass(0.8));
                f.slab(b, (a - 0.55, a + 0.55), (y + 2.6, y + 2.8), (0.03, 0.16), trim, 0.0);
            }
            for a in [-0.95, 0.95, -2.95, 2.95] { f.slab(b, (a - 0.13, a + 0.13), (y - 1.0, y + 5.8), (0.0, 0.34), trim, 0.0); }
        }
        let f = Face::of((0.0, 0.0), (5.6, 5.6), k);
        for a in [-5.6, 5.6] { f.slab(b, (a - 0.6, a + 0.6), (34.6, 46.0), (-0.65, 0.3), trim, ASHLAR); }
        // The dial
        let n = f.out(b);
        const N: usize = 36;
        let on = |b: &LmBuilder, t: f64, r: f64, d: f64| f.pt(b, r * t.sin(), 39.2 + r * t.cos(), d);
        for i in 0..N {
            let (t0, t1) = (i as f64 / N as f64 * std::f64::consts::TAU, (i + 1) as f64 / N as f64 * std::f64::consts::TAU);
            let q = [on(b, t0, 0.0, 0.12), on(b, t0, 3.6, 0.12), on(b, t1, 3.6, 0.12), on(b, t1, 0.0, 0.12)];
            b.push_quad(q[0], q[1], q[2], q[3], n, [0.88, 0.84, 0.70], 0.42);
            for (r0, r1, d, col) in [(3.55, 4.15, 0.40, GOLD), (2.62, 2.70, 0.14, DARK), (3.38, 3.44, 0.14, DARK)] {
                let q = [on(b, t0, r0, d), on(b, t0, r1, d), on(b, t1, r1, d), on(b, t1, r0, d)];
                sheet(b, q, n, col, 0.0);
            }
            let q = [on(b, t0, 4.15, 0.40), on(b, t1, 4.15, 0.40), on(b, t1, 4.15, 0.0), on(b, t0, 4.15, 0.0)];
            let out = on(b, t0, 1.0, 0.0).sub(on(b, t0, 0.0, 0.0));
            sheet(b, q, out, GOLD, 0.0);
        }
        for i in 0..12 {
            let t = i as f64 / 12.0 * std::f64::consts::TAU;
            let (s, c) = t.sin_cos();
            f.strut(b, [s * 2.78, 39.2 + c * 2.78, 0.14], [s * 3.32, 39.2 + c * 3.32, 0.14], if i % 3 == 0 { 0.10 } else { 0.055 }, DARK);
        }
        for (t, l, r, d) in [(hour, 1.9, 0.13, 0.22), (minute, 2.95, 0.08, 0.28)] {
            let (s, c) = t.sin_cos();
            f.strut(b, [-s * 0.5, 39.2 - c * 0.5, d], [s * l, 39.2 + c * l, d], r, DARK);
        }
        // Gilded spandrels
        for (a, y) in [(-4.0, 35.5), (4.0, 35.5), (-4.0, 42.9), (4.0, 42.9)] { f.slab(b, (a - 0.6, a + 0.6), (y - 0.5, y + 0.5), (0.0, 0.10), GOLD, 0.0); }
        // Belfry over it
        let f = Face::of((0.0, 0.0), (4.3, 4.3), k);
        for a in [-2.6, 0.0, 2.6] {
            opening(b, f, a, 45.2, 0.95, 4.6, 1.0, (0.28, 0.24), trim, Fill::Dark);
            for j in 0..4 { f.slab(b, (a - 0.95, a + 0.95), (45.6 + 0.8 * j as f64, 45.75 + 0.8 * j as f64), (0.03, 0.18), mul(trim, 0.7), 0.0); }
        }
        // Dormers in the spire
        let d = Face::of((0.0, 0.0), (3.1, 3.1), k);
        d.slab(b, (-0.7, 0.7), (52.6, 54.4), (-1.0, 0.25), trim, 0.0);
        gable(b, Face::of((0.0, 0.0), (0.0, 0.0), k), 0.7, (1.5, 3.4), (54.4, 55.9), 0.2, roof, trim, 0.0);
        opening(b, Face::of((0.0, 0.0), (3.35, 3.35), k), 0.0, 52.8, 0.35, 1.4, 1.0, (0.12, 0.1), trim, Fill::Dark);
    }
    b.add_box(-4.3, 4.3, 44.6, 50.6, -4.3, 4.3, wall, mark);
    b.add_box(-4.75, 4.75, 50.4, 50.9, -4.75, 4.75, trim, 0.0);
    for (x, z) in [(-5.6, -5.6), (5.6, -5.6), (5.6, 5.6), (-5.6, 5.6)] { pinnacle(b, x, z, 46.0, 0.6, 5.6, trim); }
    swept(b, (0.0, 0.0), 0.5, 4.9, (64.0, 50.9), 0.0, roof, trim);
    lathe(b, (0.0, 0.0), &[(63.8, 0.55), (64.4, 0.62), (64.5, 0.25), (65.2, 0.16), (65.5, 0.42), (65.9, 0.36), (66.2, 0.08), (68.4, 0.02)], 10, (0.0, 0.0), GOLD, 0.0);
    b.push_light(0.0, 4.0, 9.0, 0.0);
}
