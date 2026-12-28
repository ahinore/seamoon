//! The bricks of `interior.rs` as solids one would find in a room: upholstery with round edges, turned legs, plates,
//! lampshades and plants with leaves. Everything else stays a box.

use crate::interior::Brick;
use std::f64::consts::TAU;
use std::sync::atomic::{AtomicBool, Ordering};

static PLAIN: AtomicBool = AtomicBool::new(false);

/// Boxes only, as before.
pub fn set_plain(on: bool) {
    PLAIN.store(on, Ordering::Relaxed);
}

/// Wood of furniture rather than of a floor.
pub const JOINERY: f32 = 9.05;

/// Corners with their normals, and triangles.
#[derive(Default)]
pub struct Solid {
    pub verts: Vec<([f64; 3], [f64; 3])>,
    pub tris: Vec<[u32; 3]>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Form {
    Box,
    /// Round edges of this radius.
    Soft(f64),
    /// Round about an axis; the ends are so wide compared with the middle: at the bottom, at the top.
    Turned(usize, f64, f64),
    /// The upper half of a ball, pressed flat.
    Heap,
    Plant,
}

fn form(q: &Brick) -> Form {
    let d: [f64; 3] = std::array::from_fn(|k| q.b[k] - q.a[k]);
    let least = d[0].min(d[1]).min(d[2]);
    let square = (d[0] - d[2]).abs() < 0.02;
    let slim = d.iter().filter(|w| **w <= 0.125).count();
    let long = (0..3).max_by(|a, b| d[*a].total_cmp(&d[*b])).unwrap_or(1);
    match q.mat as i32 {
        22 if d[1] > 0.5 => Form::Plant,
        22 => Form::Soft(least * 0.4),
        // Curtains hang flat
        17 if least < 0.04 => Form::Box,
        // Covers of beds and seats, cushions
        11 if square && d[0] < 0.36 => Form::Turned(1, 0.92, 1.0),
        11 | 17 if least > 0.04 => Form::Soft((least * 0.42).min(0.075)),
        15 if d[1] < 0.6 && least > 0.08 && d[0].max(d[2]) < 2.3 => Form::Soft((least * 0.45).min(0.08)),
        // Lampshades
        31 if square && d[1] > 0.12 => Form::Turned(1, 1.0, 0.45),
        // Food and fruit in a bowl
        16 if square && d[0] < 0.2 => Form::Heap,
        // Plates, cups, pots, planters
        12 | 14 | 21 | 23 if square && d[0] < 0.46 && d[1] < 0.5 && d[0] > 0.05 => Form::Turned(1, if d[0] > 0.3 { 0.72 } else if d[1] < 0.04 { 0.62 } else { 0.94 }, 1.0),
        // Legs, rails and rods
        7..=9 | 14 | 21 | 23 if slim == 2 && d[long] > 0.24 && d.iter().filter(|w| **w <= 0.125).all(|w| *w > 0.015) && (d[(long + 1) % 3] - d[(long + 2) % 3]).abs() < 0.03 => Form::Turned(long, 1.0, 1.0),
        // Table tops
        8 | 9 if d[1] < 0.09 && d[0].min(d[2]) > 0.3 => Form::Soft(d[1] * 0.3),
        14 | 21 | 23 if least > 0.05 && d.iter().all(|w| *w < 1.4) => Form::Soft(least.min(0.2) * 0.08),
        _ => Form::Box,
    }
}

impl Solid {
    fn vert(&mut self, p: [f64; 3], n: [f64; 3]) -> u32 {
        self.verts.push((p, n));
        self.verts.len() as u32 - 1
    }

    /// Two triangles over four corners in a row round them, turned so as to face the way of their normals.
    fn quad(&mut self, q: [u32; 4]) {
        self.tri([q[0], q[1], q[2]]);
        self.tri([q[0], q[2], q[3]]);
    }

    fn tri(&mut self, t: [u32; 3]) {
        let [a, b, c] = t.map(|i| self.verts[i as usize]);
        let (u, v): ([f64; 3], [f64; 3]) = (std::array::from_fn(|k| b.0[k] - a.0[k]), std::array::from_fn(|k| c.0[k] - a.0[k]));
        let n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
        let way: f64 = (0..3).map(|k| n[k] * (a.1[k] + b.1[k] + c.1[k])).sum();
        if n.iter().map(|x| x * x).sum::<f64>() > 1e-16 {
            self.tris.push(if way >= 0.0 { t } else { [t[0], t[2], t[1]] });
        }
    }

    fn soft(q: &Brick, r: f64) -> Solid {
        let mut s = Solid::default();
        // Each corner three times, once for every face that meets there
        let mut at = [[0u32; 3]; 8];
        for (i, c) in at.iter_mut().enumerate() {
            for (k, id) in c.iter_mut().enumerate() {
                let up = |j: usize| i >> j & 1 == 1;
                let p = std::array::from_fn(|j| {
                    let inset = if j == k { 0.0 } else { r };
                    if up(j) { q.b[j] - inset } else { q.a[j] + inset }
                });
                *id = s.vert(p, std::array::from_fn(|j| if j != k { 0.0 } else if up(j) { 1.0 } else { -1.0 }));
            }
        }
        for k in 0..3 {
            let (u, v) = (1 << ((k + 1) % 3), 1 << ((k + 2) % 3));
            for side in 0..2 {
                let o = side << k;
                s.quad([at[o][k], at[o | u][k], at[o | u | v][k], at[o | v][k]]);
            }
            // The edges that run along `k`
            let (a, b) = ((k + 1) % 3, (k + 2) % 3);
            for e in 0..4 {
                let o = (e & 1) * u | (e >> 1) * v;
                s.quad([at[o][a], at[o][b], at[o | 1 << k][b], at[o | 1 << k][a]]);
            }
        }
        for c in at {
            s.tri(c);
        }
        s
    }

    fn turned(q: &Brick, axis: usize, low: f64, high: f64) -> Solid {
        let mut s = Solid::default();
        let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
        let mid = |k: usize| (q.a[k] + q.b[k]) * 0.5;
        let half = |k: usize| (q.b[k] - q.a[k]) * 0.5;
        let n = if half(u).max(half(v)) > 0.1 { 14 } else { 8 };
        let lean = (low - high) * half(u) / (half(axis) * 2.0);
        let mut ring = |end: usize, cap: bool| -> Vec<u32> {
            let k = if end == 0 { low } else { high };
            (0..n).map(|i| {
                let (sn, cs) = (TAU * i as f64 / n as f64).sin_cos();
                let (mut p, mut m) = ([0.0; 3], [0.0; 3]);
                p[axis] = if end == 0 { q.a[axis] } else { q.b[axis] };
                p[u] = mid(u) + half(u) * cs * k;
                p[v] = mid(v) + half(v) * sn * k;
                if cap {
                    m[axis] = if end == 0 { -1.0 } else { 1.0 };
                } else {
                    let l = (1.0 + lean * lean).sqrt();
                    (m[u], m[v], m[axis]) = (cs / l, sn / l, lean / l);
                }
                s.vert(p, m)
            }).collect()
        };
        let (a, b, c, d) = (ring(0, false), ring(1, false), ring(1, true), ring(0, true));
        for i in 0..n {
            let j = (i + 1) % n;
            s.quad([a[i], a[j], b[j], b[i]]);
        }
        for i in 1..n - 1 {
            s.tri([c[0], c[i], c[i + 1]]);
            if axis != 1 || q.a[1] > 0.6 {
                s.tri([d[0], d[i], d[i + 1]]);
            }
        }
        s
    }

    fn heap(q: &Brick) -> Solid {
        let mut s = Solid::default();
        let c = [(q.a[0] + q.b[0]) * 0.5, q.a[1], (q.a[2] + q.b[2]) * 0.5];
        let r = [(q.b[0] - q.a[0]) * 0.5, q.b[1] - q.a[1], (q.b[2] - q.a[2]) * 0.5];
        let n = 8;
        let rows: Vec<Vec<u32>> = (0..3).map(|k| {
            let (up, out) = (k as f64 * TAU / 12.0).sin_cos();
            (0..n).map(|i| {
                let (sn, cs) = (TAU * i as f64 / n as f64).sin_cos();
                s.vert([c[0] + r[0] * cs * out, c[1] + r[1] * up, c[2] + r[2] * sn * out], [cs * out, up, sn * out])
            }).collect()
        }).collect();
        let top = s.vert([c[0], c[1] + r[1], c[2]], [0.0, 1.0, 0.0]);
        for i in 0..n {
            let j = (i + 1) % n;
            s.quad([rows[0][i], rows[0][j], rows[1][j], rows[1][i]]);
            s.quad([rows[1][i], rows[1][j], rows[2][j], rows[2][i]]);
            s.tri([rows[2][i], rows[2][j], top]);
        }
        s
    }

    /// Long leaves that rise from the middle of the pot and bend over, seen from both sides.
    fn plant(q: &Brick) -> Solid {
        let mut s = Solid::default();
        let (cx, cz) = ((q.a[0] + q.b[0]) * 0.5, (q.a[2] + q.b[2]) * 0.5);
        let (reach, tall) = ((q.b[0] - q.a[0]) * 0.5, q.b[1] - q.a[1]);
        let hash = |k: f64| (k * 91.7 + cx * 13.1 + cz * 7.7).sin().abs().fract();
        let n = 15;
        for i in 0..n {
            let f = i as f64;
            let turn = f * 2.399 + hash(f) * 0.5;
            let rise = f / n as f64;
            let (sn, cs) = turn.sin_cos();
            // Outer leaves lie lower and reach farther
            let (far, high) = (reach * (1.0 - 0.55 * rise), tall * (0.45 + 0.55 * rise));
            let wide = 0.035 + 0.030 * hash(f + 5.0);
            let mut last: Option<[u32; 4]> = None;
            for k in 0..=5 {
                let t = k as f64 / 5.0;
                let out = far * t.powf(1.35);
                let y = q.a[1] + high * (1.0 - (1.0 - t).powf(1.8)) - high * 0.38 * (1.0 - rise) * t * t * t;
                let w = wide * (t * 3.0 + 0.25).min(1.0) * (1.0 - t.powi(3)).max(0.04);
                let p = |side: f64| [cx + cs * out - sn * w * side, y, cz + sn * out + cs * w * side];
                let slant = 0.35 + 0.6 * t;
                let m = |side: f64, up: f64| {
                    let v = [(-cs * (1.0 - t) * 0.8 - sn * side * slant * 0.6) * up, up, (-sn * (1.0 - t) * 0.8 + cs * side * slant * 0.6) * up];
                    let l = v.iter().map(|x| x * x).sum::<f64>().sqrt();
                    v.map(|x| x / l)
                };
                let row = [s.vert(p(-1.0), m(-1.0, 1.0)), s.vert(p(1.0), m(1.0, 1.0)), s.vert(p(-1.0), m(-1.0, -1.0)), s.vert(p(1.0), m(1.0, -1.0))];
                if let Some(l) = last {
                    s.quad([l[0], l[1], row[1], row[0]]);
                    s.quad([l[2], l[3], row[3], row[2]]);
                }
                last = Some(row);
            }
        }
        s
    }
}

/// None where a box will do.
pub fn solid(q: &Brick) -> Option<Solid> {
    if PLAIN.load(Ordering::Relaxed) {
        return None;
    }
    match form(q) {
        Form::Box => None,
        Form::Soft(r) => Some(Solid::soft(q, r)),
        Form::Turned(k, low, high) => Some(Solid::turned(q, k, low, high)),
        Form::Heap => Some(Solid::heap(q)),
        Form::Plant => Some(Solid::plant(q)),
    }
}

/// What the shader is told besides the material: how tall the thing is and how high up on it one is, for goods in rows.
pub fn told(q: &Brick, y: f64) -> f32 {
    let h = q.b[1] - q.a[1];
    let class = if h > 0.6 { 0.10 } else if h > 0.15 { 0.20 } else { 0.30 };
    q.mat + (class + 0.092 * ((y - q.a[1]) / h).clamp(0.0, 1.0)) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn furniture_stays_in_its_place_and_faces_outwards() {
        for (mat, d) in [(11.0, [0.9, 0.3, 0.7]), (23.0, [0.04, 0.9, 0.04]), (23.0, [1.5, 0.04, 0.04]), (14.0, [0.24, 0.025, 0.24]), (16.0, [0.14, 0.05, 0.14]), (31.0, [0.34, 0.2, 0.34]), (22.0, [0.6, 1.1, 0.6]), (9.0, [1.5, 0.05, 0.8])] {
            let q = Brick { a: [2.0, 1.0, -3.0], b: [2.0 + d[0], 1.0 + d[1], -3.0 + d[2]], mat };
            let s = solid(&q).unwrap_or_else(|| panic!("{mat} {d:?} stays a box"));
            for (p, n) in &s.verts {
                assert!((0..3).all(|k| p[k] > q.a[k] - 0.08 && p[k] < q.b[k] + 0.08), "{mat}: {p:?} outside");
                assert!((n.iter().map(|x| x * x).sum::<f64>() - 1.0).abs() < 1e-6, "{mat}: normal {n:?}");
            }
            assert!(s.tris.len() > 8 && s.tris.iter().flatten().all(|i| (*i as usize) < s.verts.len()));
        }
    }
}
