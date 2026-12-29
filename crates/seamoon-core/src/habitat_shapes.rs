//! Things that stand about in the stations and in the towns of the Moon: trees with leaves, beds with a kerb,
//! benches of slats, stalls with crates of fruit, lanterns.

use crate::interior::Brick;
use crate::landmarks::LmBuilder;
use crate::room_shapes::Solid;
use crate::structures::mat;
use crate::works::tube;
use std::f64::consts::TAU;
use std::sync::atomic::{AtomicBool, Ordering};

type Rgb = [f32; 3];

static LEAN: AtomicBool = AtomicBool::new(false);

/// Phones keep the few corners of before. Takes effect on what is built from now on.
pub fn set_lean(on: bool) { LEAN.store(on, Ordering::Relaxed); }

/// Boxes only, as before.
pub(crate) fn plain() -> bool { crate::room_shapes::is_plain() || LEAN.load(Ordering::Relaxed) }

fn luck(i: usize, salt: usize) -> f64 {
    let mut h = (i as u32).wrapping_mul(0x9E37_79B1) ^ (salt as u32).wrapping_mul(0x85EB_CA6B);
    h = (h ^ (h >> 15)).wrapping_mul(0x2C1B_3C6D);
    h = (h ^ (h >> 12)).wrapping_mul(0x297A_2D39);
    (h ^ (h >> 15)) as f64 / u32::MAX as f64
}

/// Add a solid of the rooms, moved by `at`.
pub(crate) fn put(b: &mut LmBuilder, s: &Solid, at: [f64; 3], col: Rgb, m: f32) {
    let base = (b.verts.len() / 10) as u32;
    for (p, n) in &s.verts {
        let p = b.pt(p[0] + at[0], p[1] + at[1], p[2] + at[2]);
        let n = b.right.scale(n[0]).add(b.up.scale(n[1])).add(b.fwd.scale(n[2])).normalize();
        b.verts.extend_from_slice(&[p.x as f32, p.y as f32, p.z as f32, n.x as f32, n.y as f32, n.z as f32, col[0], col[1], col[2], m]);
    }
    // The axes of the builder are left-handed, those of the rooms are not
    b.indices.extend(s.tris.iter().flat_map(|t| [t[0], t[2], t[1]]).map(|i| base + i));
}

/// Box with round edges.
#[allow(clippy::too_many_arguments)]
pub(crate) fn soft(b: &mut LmBuilder, x: (f64, f64), y: (f64, f64), z: (f64, f64), r: f64, col: Rgb, m: f32) {
    let q = Brick { a: [x.0, y.0, z.0], b: [x.1, y.1, z.1], mat: 0.0 };
    let least = (x.1 - x.0).min(y.1 - y.0).min(z.1 - z.0);
    put(b, &Solid::soft(&q, r.min(least * 0.45)), [0.0; 3], col, m);
}

/// Leaf, seen from both sides; `n` is the way the foliage bulges there.
fn leaf(b: &mut LmBuilder, p: [f64; 3], d: [f64; 3], w: [f64; 3], n: [f64; 3], col: Rgb, m: f32) {
    let base = (b.verts.len() / 10) as u32;
    let n = b.right.scale(n[0]).add(b.up.scale(n[1])).add(b.fwd.scale(n[2])).normalize();
    for (u, v) in [(0.0, 0.0), (0.45, 1.0), (1.0, 0.0), (0.45, -1.0)] {
        let q: [f64; 3] = std::array::from_fn(|k| p[k] + d[k] * u + w[k] * v);
        let q = b.pt(q[0], q[1], q[2]);
        b.verts.extend_from_slice(&[q.x as f32, q.y as f32, q.z as f32, n.x as f32, n.y as f32, n.z as f32, col[0], col[1], col[2], m]);
    }
    for t in [[0, 1, 2], [0, 2, 3], [0, 2, 1], [0, 3, 2]] {
        b.indices.extend(t.map(|i| base + i));
    }
}

/// Leaves all over a ball of the radii `r`, each about `size` long.
#[allow(clippy::too_many_arguments)]
fn crown(b: &mut LmBuilder, c: [f64; 3], r: [f64; 3], n: usize, size: f64, col: Rgb, m: f32, salt: usize) {
    for i in 0..n {
        // Evenly round the ball, some of them further in
        let y = 1.0 - 2.0 * (i as f64 + 0.5) / n as f64;
        let a = i as f64 * 2.399963 + luck(i, salt);
        let (s, cs) = a.sin_cos();
        let q = (1.0 - y * y).sqrt();
        let o = [q * cs, y, q * s];
        let k = 0.70 + 0.34 * luck(i, salt + 1);
        let p = [c[0] + o[0] * r[0] * k, c[1] + o[1] * r[1] * k, c[2] + o[2] * r[2] * k];
        let t = luck(i, salt + 2) * TAU;
        let l = size * (0.75 + 0.5 * luck(i, salt + 3));
        // Hangs outwards and down
        let side = [-s, 0.0, cs];
        let rise = [-o[1] * cs, q, -o[1] * s];
        let d = [0, 1, 2].map(|j| (side[j] * t.cos() + rise[j] * t.sin() + o[j] * 0.45) * l - if j == 1 { 0.18 * l } else { 0.0 });
        let w = [0, 1, 2].map(|j| (rise[j] * t.cos() - side[j] * t.sin()) * l * 0.36);
        let tone = (0.62 + 0.5 * (o[1] * 0.5 + 0.5) + 0.30 * (luck(i, salt + 4) - 0.5)) as f32 * if k < 0.8 { 0.72 } else { 1.0 };
        let warm = (0.10 * luck(i, salt + 5)) as f32;
        leaf(b, p, d, w, o, [col[0] * tone + warm * tone * 0.5, col[1] * tone, col[2] * tone], m);
    }
}

/// Sheet seen from both sides, `u` and `v` from its middle to its edges; `n` is the way the foliage bulges there.
fn spray(b: &mut LmBuilder, c: [f64; 3], u: [f64; 3], v: [f64; 3], n: [f64; 3], col: Rgb, m: f32) {
    let base = (b.verts.len() / 10) as u32;
    let n = b.right.scale(n[0]).add(b.up.scale(n[1])).add(b.fwd.scale(n[2])).normalize();
    // The red carries how far out it is, for the leaves to thin out towards the edge; the shader takes red from the green
    let mut put = |s: f64, t: f64, rim: f32| {
        let q: [f64; 3] = std::array::from_fn(|k| c[k] + u[k] * s + v[k] * t);
        let q = b.pt(q[0], q[1], q[2]);
        b.verts.extend_from_slice(&[q.x as f32, q.y as f32, q.z as f32, n.x as f32, n.y as f32, n.z as f32, rim, col[1], col[2], m]);
    };
    put(0.0, 0.0, 0.0);
    for k in 0..6 {
        let (s, t) = (k as f64 / 6.0 * TAU).sin_cos();
        put(s * 1.12, t * 1.12, 1.0);
    }
    for k in 0..6 {
        let (p, q) = (base + 1 + k, base + 1 + (k + 1) % 6);
        b.indices.extend_from_slice(&[base, p, q, base, q, p]);
    }
}

/// Crown of `n` sheets out of which the leaves are cut, over a ball of the radii `r`.
fn sprays(b: &mut LmBuilder, c: [f64; 3], r: [f64; 3], n: usize, size: f64, col: Rgb, salt: usize) {
    for i in 0..n {
        let y = 1.0 - 2.0 * (i as f64 + 0.5) / n as f64;
        let a = i as f64 * 2.399963 + luck(i, salt);
        let (s, cs) = a.sin_cos();
        let q = (1.0 - y * y).sqrt();
        let o = [q * cs, y, q * s];
        let k = 0.50 + 0.30 * luck(i, salt + 1);
        let p: [f64; 3] = std::array::from_fn(|j| c[j] + o[j] * r[j] * k);
        // Lies across the way out, tilted a good deal
        let (side, rise) = ([-s, 0.0, cs], [-o[1] * cs, q, -o[1] * s]);
        let (t, w) = (luck(i, salt + 2) * TAU, 0.9 * (luck(i, salt + 6) - 0.5) * 2.0);
        let l = size * (0.8 + 0.4 * luck(i, salt + 3));
        let u = [0, 1, 2].map(|j| (side[j] * t.cos() + rise[j] * t.sin()) * l);
        let v = [0, 1, 2].map(|j| ((rise[j] * t.cos() - side[j] * t.sin()) * w.cos() + o[j] * w.sin()) * l);
        let tone = (0.66 + 0.42 * (o[1] * 0.5 + 0.5) + 0.16 * (luck(i, salt + 4) - 0.5)) as f32;
        spray(b, p, u, v, [o[0], o[1] + 0.25, o[2]], col.map(|c| c * tone), mat::LEAF);
    }
}

/// Tree `h` tall with a crown of the radius `r`; its leaves are cut out by the shader where there are `many`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn tree(b: &mut LmBuilder, x: f64, y: f64, z: f64, h: f64, r: f64, fir: bool, many: bool, col: Rgb, m: f32) {
    let salt = ((x * 13.7).abs() + (z * 7.3).abs() * 31.0 + h * 101.0) as usize;
    let bark: Rgb = [0.17, 0.12, 0.085];
    let w = 0.018 * h + 0.03;
    if fir {
        b.add_frustum(x, z, y, y + h * 0.92, w, 0.02, 7, bark, m, false);
        // Whorls of boughs, each bough a row of sprays
        if many {
            for k in 0..7 {
                let t = k as f64 / 7.0;
                let (yy, rr) = (y + h * (0.15 + 0.82 * t), r * (1.0 - t).powf(0.85) * 0.92 + 0.10 * r);
                let n = 6 - k / 3;
                for i in 0..n {
                    let a = (i as f64 + 0.7 * luck(i, salt + k)) / n as f64 * TAU + k as f64;
                    let (s, c) = a.sin_cos();
                    let l = rr * (0.86 + 0.28 * luck(i, salt + 20 + k));
                    let tone = 0.70 + 0.35 * luck(i, salt + 40 + k) as f32;
                    // A bough sags outwards; a second sheet hangs under it
                    let (mid, u) = ([x + c * l * 0.5, yy - 0.16 * l, z + s * l * 0.5], [c * l * 0.5, -0.17 * l, s * l * 0.5]);
                    let e = 0.46 * l;
                    let v = [-s * e, 0.10 * e, c * e];
                    spray(b, mid, u, v, [c * 0.7, 0.75, s * 0.7], col.map(|v| v * tone), mat::NEEDLE);
                    if k > 3 { continue }
                    spray(b, [mid[0], mid[1] - 0.10 * l, mid[2]], u, [-s * e * 0.3, 0.16 * l, c * e * 0.3], [c * 0.8, 0.3, s * 0.8], col.map(|v| v * tone * 0.8), mat::NEEDLE);
                }
            }
            return;
        }
        let rows = 9;
        for k in 0..rows {
            let t = k as f64 / rows as f64;
            let (yy, rr) = (y + h * (0.16 + 0.80 * t), r * (1.0 - t).powf(0.85) + 0.12 * r);
            let n = 9 - k / 2;
            for i in 0..n {
                let a = (i as f64 + luck(i, salt + k)) / n as f64 * TAU + k as f64;
                let (s, c) = a.sin_cos();
                for j in 0..2 {
                    let (u, l) = (0.10 + 0.42 * j as f64, rr * 0.62);
                    let p = [x + c * rr * u, yy - 0.10 * rr * u, z + s * rr * u];
                    let tone = 0.62 + 0.5 * luck(i + j * 16, salt + 40 + k) as f32 * 0.6 + 0.16 * j as f32;
                    leaf(b, p, [c * l, -0.30 * l, s * l], [-s * l * 0.38, 0.02, c * l * 0.38], [c * 0.6, 0.8, s * 0.6], col.map(|v| v * tone), m);
                }
            }
        }
        return;
    }
    let fork = y + h * 0.36;
    b.add_frustum(x, z, y, y + h * 0.05, w * 1.5, w, 8, bark, m, false);
    b.add_frustum(x, z, y + h * 0.05, fork, w, w * 0.8, 8, bark, m, false);
    let n = if many { 3 } else { 4 };
    for i in 0..n {
        let a = (i as f64 + 0.5 * luck(i, salt)) / n as f64 * TAU;
        let (s, c) = a.sin_cos();
        let top = [x + c * r * 0.52, y + h * (0.60 + 0.10 * luck(i, salt + 9)), z + s * r * 0.52];
        tube(b, [x, fork - 0.1, z], top, w * 0.42, if many { 3 } else { 5 }, bark, m);
        if many {
            sprays(b, top, [r * 0.64, h * 0.19, r * 0.64], 9, r * 0.39, col, salt + 10 * i);
        } else {
            crown(b, top, [r * 0.60, h * 0.18, r * 0.60], 46, r * 0.30, col, m, salt + 10 * i);
        }
    }
    tube(b, [x, fork - 0.1, z], [x, y + h * 0.74, z], w * 0.5, 5, bark, m);
    if many {
        sprays(b, [x, y + h * 0.77, z], [r * 0.70, h * 0.23, r * 0.70], 13, r * 0.41, col.map(|v| v * 1.08), salt + 77);
        return;
    }
    crown(b, [x, y + h * 0.78, z], [r * 0.66, h * 0.22, r * 0.66], 69, r * 0.32, col.map(|v| v * 1.08), m, salt + 77);
}

/// Bed with a kerb of stone, soil and low plants between `x` and `z`, `h` high.
pub(crate) fn bed(b: &mut LmBuilder, x: (f64, f64), h: f64, z: (f64, f64), stone: Rgb, green: Rgb, m: f32) {
    let t = 0.22;
    for s in [(x.0, x.0 + t), (x.1 - t, x.1)] {
        soft(b, s, (0.0, h), z, 0.035, stone, m);
        soft(b, (s.0 - 0.04, s.1 + 0.04), (h - 0.08, h), (z.0 - 0.04, z.1 + 0.04), 0.025, stone.map(|c| c * 1.15), m);
    }
    for s in [(z.0, z.0 + t), (z.1 - t, z.1)] {
        soft(b, (x.0 + t, x.1 - t), (0.0, h), s, 0.035, stone, m);
        soft(b, (x.0 + t, x.1 - t), (h - 0.08, h), (s.0 - 0.04, s.1 + 0.04), 0.025, stone.map(|c| c * 1.15), m);
    }
    b.add_box(x.0 + t, x.1 - t, 0.0, h - 0.10, z.0 + t, z.1 - t, [0.10, 0.07, 0.045], m);
    let (w, d) = (x.1 - x.0 - 2.0 * t, z.1 - z.0 - 2.0 * t);
    let n = ((w * d * 1.1) as usize).clamp(4, 60);
    let salt = (x.0.abs() * 17.0 + z.0.abs() * 29.0) as usize;
    for i in 0..n {
        let c = [x.0 + t + w * (0.06 + 0.88 * luck(i, salt)), h - 0.10, z.0 + t + d * (0.06 + 0.88 * luck(i, salt + 1))];
        let bloom = luck(i, salt + 2) < 0.4;
        let petal: Rgb = [[0.80, 0.16, 0.20], [0.88, 0.66, 0.14], [0.86, 0.84, 0.80], [0.52, 0.28, 0.66]][(luck(i / 5, salt + 3) * 4.0) as usize % 4];
        for k in 0..7 {
            let a = (k as f64 + luck(k, i)) / 7.0 * TAU;
            let (s, cs) = a.sin_cos();
            let l = 0.24 + 0.18 * luck(k + 9 * i, salt + 4);
            leaf(b, c, [cs * l * 0.7, l, s * l * 0.7], [-s * 0.05, 0.0, cs * 0.05], [cs * 0.5, 0.9, s * 0.5], green.map(|v| v * (0.8 + 0.5 * luck(k, i + 3) as f32)), m);
            if bloom && k < 4 {
                let p = [c[0] + cs * l * 0.4, c[1] + l * 1.05, c[2] + s * l * 0.4];
                for j in 0..3 {
                    let (sj, cj) = (j as f64 / 3.0 * TAU + a).sin_cos();
                    leaf(b, p, [cj * 0.09, 0.03, sj * 0.09], [-sj * 0.045, 0.0, cj * 0.045], [0.0, 1.0, 0.0], petal, m);
                }
            }
        }
    }
}

/// Bench along `x`, half its length `w`, looking towards `look`.
pub(crate) fn bench(b: &mut LmBuilder, x: f64, w: f64, z: f64, look: f64, wood: Rgb, iron: Rgb) {
    let m = mat::PAINT;
    for (i, d) in [0.20, 0.07, -0.06, -0.19].into_iter().enumerate() {
        soft(b, (x - w, x + w), (0.435 - 0.012 * i as f64, 0.475 - 0.012 * i as f64), (z + look * d - 0.055, z + look * d + 0.055), 0.012, wood.map(|c| c * (1.0 - 0.06 * (i % 2) as f32)), m);
    }
    for (i, h) in [0.58, 0.70, 0.82].into_iter().enumerate() {
        let u = z - look * (0.265 + 0.035 * i as f64);
        soft(b, (x - w, x + w), (h, h + 0.095), (u - 0.018, u + 0.018), 0.012, wood.map(|c| c * (1.0 - 0.05 * (i % 2) as f32)), m);
    }
    let n = (w / 0.9).ceil().max(1.0) as i32;
    for i in 0..=n {
        let u = x - w + 0.16 + (2.0 * w - 0.32) * i as f64 / n as f64;
        let p = |y: f64, d: f64| [u, y, z + look * d];
        for v in [[p(0.0, 0.24), p(0.42, 0.18)], [p(0.42, 0.22), p(0.40, -0.24)], [p(0.0, -0.30), p(0.40, -0.24)], [p(0.40, -0.24), p(0.92, -0.37)]] {
            tube(b, v[0], v[1], 0.022, 6, iron, m);
        }
        if i == 0 || i == n {
            tube(b, p(0.42, 0.18), p(0.66, 0.20), 0.018, 6, iron, m);
            tube(b, p(0.66, 0.22), p(0.67, -0.30), 0.024, 6, wood, m);
        }
    }
}

const FRUIT: [Rgb; 7] = [[0.72, 0.10, 0.07], [0.86, 0.42, 0.06], [0.84, 0.68, 0.12], [0.30, 0.52, 0.12], [0.36, 0.10, 0.28], [0.74, 0.30, 0.20], [0.62, 0.56, 0.36]];

/// What lies on plates and in bowls.
pub(crate) fn food(i: usize) -> Rgb {
    [[0.62, 0.30, 0.12], [0.78, 0.62, 0.34], [0.30, 0.46, 0.14], [0.66, 0.16, 0.08], [0.82, 0.74, 0.58], [0.44, 0.24, 0.13]][i * 5 % 6]
}

/// Market stall with crates of fruit, open towards `+z`.
pub(crate) fn stall(b: &mut LmBuilder, col: Rgb, wood: Rgb, iron: Rgb, salt: usize) {
    let m = mat::PAINT;
    // Counter of boards on a frame
    for i in 0..5 {
        let y = 0.06 + 0.15 * i as f64;
        soft(b, (-1.5, 1.5), (y, y + 0.142), (0.40, 0.44), 0.008, wood.map(|c| c * (0.88 + 0.10 * (i % 3) as f32)), m);
        for s in [-1.0, 1.0] {
            soft(b, (s * 1.48 - 0.02, s * 1.48 + 0.02), (y, y + 0.142), (-0.42, 0.40), 0.008, wood.map(|c| c * (0.84 + 0.10 * (i % 2) as f32)), m);
        }
    }
    soft(b, (-1.56, 1.56), (0.82, 0.87), (-0.48, 0.50), 0.012, wood.map(|c| c * 1.15), m);
    // Crates tipped towards the customer
    for i in 0..5 {
        let x = -1.2 + 0.6 * i as f64;
        let (x0, x1) = (x - 0.27, x + 0.27);
        let slat = wood.map(|c| c * 1.35);
        for (z, y) in [(0.42, 0.98), (-0.12, 1.16)] {
            for k in 0..2 {
                let y = y - 0.10 + 0.075 * k as f64;
                soft(b, (x0, x1), (y - 0.02, y + 0.04), (z - 0.008, z + 0.008), 0.004, slat, m);
            }
        }
        for u in [x0, x1] {
            let v = [b.pt(u, 0.87, 0.42), b.pt(u, 0.87, -0.12), b.pt(u, 1.16, -0.12), b.pt(u, 0.98, 0.42)];
            for s in [-1.0, 1.0] {
                let n = b.right.scale(s);
                b.push_quad(v[0], v[1], v[2], v[3], n, slat, m);
            }
        }
        let ripe = FRUIT[(luck(i, salt) * 7.0) as usize % 7];
        for k in 0..12 {
            let (c, r) = (k % 4, k / 4);
            let (u, t) = (x0 + 0.075 + 0.13 * c as f64 + 0.01 * luck(k, i), r as f64 / 2.0);
            let tone = 0.80 + 0.35 * luck(k + 20 * i, salt + 3) as f32;
            let (y, z) = (0.91 + 0.17 * (1.0 - t) + 0.02 * luck(k, salt), -0.03 + 0.37 * t);
            let q = Brick { a: [u - 0.068, y, z - 0.068], b: [u + 0.068, y + 0.09, z + 0.068], mat: 0.0 };
            put(b, &Solid::heap(&q), [0.0; 3], ripe.map(|c| c * tone), m);
        }
    }
    for (x, z) in [(-1.45, -0.95), (1.45, -0.95), (-1.45, 0.75), (1.45, 0.75)] {
        tube(b, [x, 0.0, z], [x, if z < 0.0 { 2.62 } else { 2.34 }, z], 0.028, 8, iron, m);
        b.add_frustum(x, z, 0.0, 0.03, 0.07, 0.06, 8, iron, m, true);
    }
    for z in [-0.95, 0.75] {
        let y = if z < 0.0 { 2.60 } else { 2.32 };
        tube(b, [-1.62, y, z], [1.62, y, z], 0.022, 6, iron, m);
    }
    // Cloth that sags a little, with a scalloped edge
    for i in 0..11 {
        let (x0, x1) = (-1.65 + 0.30 * i as f64, -1.35 + 0.30 * i as f64);
        let c = if i % 2 == 0 { col } else { [0.82, 0.80, 0.74] };
        let y = |t: f64| 2.68 - 0.36 * t - 0.05 * (t * 3.1416).sin();
        let z = |t: f64| -1.15 + 2.15 * t;
        for k in 0..5 {
            let (t0, t1) = (k as f64 / 5.0, (k + 1) as f64 / 5.0);
            for s in [1.0, -1.0] {
                let v = [b.pt(x0, y(t0), z(t0)), b.pt(x1, y(t0), z(t0)), b.pt(x1, y(t1), z(t1)), b.pt(x0, y(t1), z(t1))];
                let n = b.up.scale(s).add(b.fwd.scale(0.2 * s)).normalize();
                b.push_quad(v[0], v[1], v[2], v[3], n, if s > 0.0 { c } else { c.map(|v| v * 0.75) }, m);
            }
        }
        let xm = (x0 + x1) * 0.5;
        for (a, d, p, q) in [(x0, 0.13, xm, 0.20), (xm, 0.20, x1, 0.13)] {
            for s in [1.0, -1.0] {
                let v = [b.pt(a, y(1.0), z(1.0)), b.pt(p, y(1.0), z(1.0)), b.pt(p, y(1.0) - q, z(1.0) + 0.02), b.pt(a, y(1.0) - d, z(1.0) + 0.02)];
                let n = b.fwd.scale(s);
                b.push_quad(v[0], v[1], v[2], v[3], n, c, m);
            }
        }
    }
    // Lamp with its shade
    tube(b, [0.0, 2.46, -0.1], [0.0, 2.20, -0.1], 0.008, 5, iron, m);
    b.add_frustum(0.0, -0.1, 2.08, 2.22, 0.17, 0.04, 12, iron, m, false);
    b.add_sphere(0.0, 2.07, -0.1, 0.06, 5, 10, [1.0, 0.82, 0.56], mat::GLOW);
}

/// Street lamp, 3.6 m.
pub(crate) fn lantern(b: &mut LmBuilder, iron: Rgb) {
    let m = mat::PAINT;
    for (y0, y1, r0, r1) in [(0.0, 0.10, 0.17, 0.16), (0.10, 0.55, 0.10, 0.065), (0.55, 0.60, 0.085, 0.085), (0.60, 3.18, 0.045, 0.035), (3.18, 3.24, 0.09, 0.11)] {
        b.add_frustum(0.0, 0.0, y0, y1, r0, r1, 10, iron, m, true);
    }
    b.add_frustum(0.0, 0.0, 3.25, 3.52, 0.12, 0.17, 6, [1.0, 0.84, 0.58], mat::GLOW, false);
    for k in 0..6 {
        let (s, c) = (k as f64 / 6.0 * TAU).sin_cos();
        tube(b, [c * 0.125, 3.24, s * 0.125], [c * 0.178, 3.53, s * 0.178], 0.010, 4, iron, m);
    }
    b.add_frustum(0.0, 0.0, 3.52, 3.66, 0.21, 0.05, 6, iron, m, true);
    b.add_sphere(0.0, 3.69, 0.0, 0.035, 4, 8, iron, m);
}

/// Desk with a rounded top, panels in front and a screen, from `x0` to `x1`; people stand on both sides of it.
pub(crate) fn desk(b: &mut LmBuilder, x: (f64, f64), z: (f64, f64), wood: Rgb, trim: Rgb) {
    let m = mat::ROOM;
    soft(b, x, (0.0, 0.08), (z.0 + 0.06, z.1 - 0.06), 0.01, [0.10, 0.10, 0.11], m);
    soft(b, x, (0.08, 1.04), z, 0.05, wood, m);
    let n = 4;
    for i in 0..n {
        let w = (x.1 - x.0 - 0.10) / n as f64;
        let a = x.0 + 0.05 + w * i as f64;
        soft(b, (a + 0.03, a + w - 0.03), (0.16, 0.92), (z.1 - 0.01, z.1 + 0.022), 0.012, wood.map(|c| c * 1.14), m);
    }
    soft(b, (x.0 - 0.06, x.1 + 0.06), (1.04, 1.10), (z.0 - 0.06, z.1 + 0.10), 0.025, [0.82, 0.81, 0.78], m);
    b.add_box(x.0 + 0.04, x.1 - 0.04, 0.96, 0.985, z.1, z.1 + 0.012, trim, mat::GLOW);
    // Screen on its foot, keyboard
    let c = (x.0 + x.1) * 0.5;
    soft(b, (c - 0.36, c + 0.36), (1.20, 1.62), (z.0 + 0.20, z.0 + 0.235), 0.012, [0.07, 0.07, 0.08], m);
    b.add_box(c - 0.335, c + 0.335, 1.225, 1.595, z.0 + 0.192, z.0 + 0.20, [0.25, 0.62, 0.86], mat::GLOW);
    tube(b, [c, 1.10, z.0 + 0.24], [c, 1.30, z.0 + 0.24], 0.022, 8, [0.45, 0.46, 0.48], m);
    b.add_frustum(c, z.0 + 0.24, 1.10, 1.115, 0.12, 0.11, 14, [0.45, 0.46, 0.48], m, true);
    soft(b, (c - 0.22, c + 0.22), (1.10, 1.118), (z.0 - 0.02, z.0 + 0.13), 0.006, [0.12, 0.12, 0.13], m);
}

/// Round pot with a palm.
pub(crate) fn potted(b: &mut LmBuilder, x: f64, z: f64, h: f64, pot: Rgb, green: Rgb, m: f32) {
    for (y0, y1, r0, r1) in [(0.0, 0.52, 0.30, 0.42), (0.52, 0.60, 0.46, 0.46)] {
        b.add_frustum(x, z, y0, y1, r0, r1, 20, pot, m, false);
    }
    b.add_frustum(x, z, 0.50, 0.55, 0.40, 0.40, 14, [0.10, 0.07, 0.045], m, true);
    for k in 0..4 {
        let (s, c) = (k as f64 * 1.7).sin_cos();
        tube(b, [x + c * 0.08, 0.5, z + s * 0.08], [x + c * 0.16, h * (0.42 + 0.06 * k as f64), z + s * 0.16], 0.022, 6, [0.20, 0.17, 0.09], m);
        for i in 0..8 {
            let a = i as f64 / 8.0 * TAU + k as f64;
            let (s2, c2) = a.sin_cos();
            let p = [x + c * 0.16, h * (0.42 + 0.06 * k as f64), z + s * 0.16];
            let up = 0.75 - 0.25 * (i % 3) as f64;
            // Fronds bend over: two leaflets of the length one after the other
            let l = h * 0.24;
            let q = [p[0] + c2 * l * 0.7, p[1] + l * up, p[2] + s2 * l * 0.7];
            let col = green.map(|v| v * (0.8 + 0.4 * luck(i, k) as f32));
            leaf(b, p, [c2 * l * 0.9, l * up * 1.25, s2 * l * 0.9], [-s2 * 0.09, 0.0, c2 * 0.09], [c2 * 0.4, 0.9, s2 * 0.4], col, m);
            leaf(b, q, [c2 * l * 0.8, -l * 0.35, s2 * l * 0.8], [-s2 * 0.08, 0.0, c2 * 0.08], [c2 * 0.7, 0.7, s2 * 0.7], col, m);
        }
    }
}
