//! Street furniture for whoever stands next to it: round poles, bevelled edges, leaves and petals.
//!
//! `furniture` has the same things as plain blocks, which are drawn from some way off; sizes and places of the
//! parts agree, so that the change is hardly seen. Axes: x right, y up, z ahead.

use crate::furniture::{Item, ItemMeshes};
use std::f32::consts::{PI, TAU};

type V = [f32; 3];
type Rgb = [f32; 3];

const fn tint(k: f32) -> Rgb { [-k, 0.0, 0.0] }
const DARK: Rgb = [0.11, 0.12, 0.13];
const RUBBER: Rgb = [0.05, 0.05, 0.055];
const STEEL: Rgb = [0.58, 0.60, 0.62];
const POLE: Rgb = [0.21, 0.24, 0.27];
const CONCRETE: Rgb = [0.52, 0.51, 0.48];
const GALV: Rgb = [0.36, 0.38, 0.41];
const GIRDER: Rgb = [0.13, 0.14, 0.17];
const WHITE: Rgb = [0.86, 0.87, 0.86];
const WOOD: Rgb = [0.44, 0.28, 0.15];
const LEAF: Rgb = [0.10, 0.21, 0.055];
const LEAF_LIGHT: Rgb = [0.19, 0.33, 0.09];
const SOIL: Rgb = [0.13, 0.085, 0.055];

fn add(a: V, b: V) -> V { [a[0] + b[0], a[1] + b[1], a[2] + b[2]] }
fn sub(a: V, b: V) -> V { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
fn mul(a: V, k: f32) -> V { a.map(|x| x * k) }
fn dot(a: V, b: V) -> f32 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
fn cross(a: V, b: V) -> V { [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]] }
fn unit(a: V) -> V { mul(a, 1.0 / dot(a, a).sqrt().max(1e-9)) }
/// A number of 0..1 for each `i`.
fn rnd(i: usize, salt: usize) -> f32 {
    let mut h = (i as u32).wrapping_mul(0x9E37_79B1) ^ (salt as u32).wrapping_mul(0x85EB_CA6B);
    h = (h ^ (h >> 15)).wrapping_mul(0x2C1B_3C6D);
    h = (h ^ (h >> 12)).wrapping_mul(0x297A_2D39);
    (h ^ (h >> 15)) as f32 / u32::MAX as f32
}

/// Mesh of one item, its indices counted from its own first vertex.
#[derive(Default)]
struct Shape {
    v: Vec<f32>,
    i: Vec<u16>,
}

impl Shape {
    fn vert(&mut self, p: V, n: V, c: Rgb, e: f32) -> u16 {
        let k = self.v.len() / 10;
        self.v.extend_from_slice(&[p[0], p[1], p[2], n[0], n[1], n[2], c[0], c[1], c[2], e]);
        k as u16
    }

    /// Triangle facing the way its normals point.
    fn tri(&mut self, a: u16, b: u16, c: u16) {
        let g = |k: u16, o: usize| -> V { [0, 1, 2].map(|j| self.v[k as usize * 10 + o + j]) };
        let x = cross(sub(g(b, 0), g(a, 0)), sub(g(c, 0), g(a, 0)));
        if dot(x, x) < 1e-16 {
            return;
        }
        let n = add(add(g(a, 3), g(b, 3)), g(c, 3));
        self.i.extend(if dot(x, n) <= 0.0 { [a, b, c] } else { [a, c, b] });
    }

    fn quad(&mut self, p: [V; 4], n: V, c: Rgb, e: f32) {
        let k = p.map(|q| self.vert(q, n, c, e));
        self.tri(k[0], k[1], k[2]);
        self.tri(k[0], k[2], k[3]);
    }

    /// Box with its edges rounded off by `r`.
    fn rbox(&mut self, a: V, b: V, r: f32, c: Rgb, e: f32) {
        let r = (0..3).fold(r, |r, k| r.min((b[k] - a[k]) * 0.45));
        let mut at = [[0u16; 3]; 8];
        for (k, corner) in at.iter_mut().enumerate() {
            for (axis, id) in corner.iter_mut().enumerate() {
                let s = [0, 1, 2].map(|j| if k >> j & 1 == 1 { 1.0f32 } else { -1.0 });
                let p = [0, 1, 2].map(|j| (if s[j] > 0.0 { b[j] } else { a[j] }) - if j == axis { 0.0 } else { s[j] * r });
                let mut n = [0.0; 3];
                n[axis] = s[axis];
                *id = self.vert(p, n, c, e);
            }
        }
        for axis in 0..3 {
            let (u, w) = (1 << ((axis + 1) % 3), 1 << ((axis + 2) % 3));
            for side in [0, 1 << axis] {
                let q = [side, side | u, side | u | w, side | w].map(|k| at[k][axis]);
                self.tri(q[0], q[1], q[2]);
                self.tri(q[0], q[2], q[3]);
            }
            // Edges along this axis
            let (o1, o2) = ((axis + 1) % 3, (axis + 2) % 3);
            for k in [0, u, w, u | w] {
                let q = [at[k][o1], at[k | 1 << axis][o1], at[k | 1 << axis][o2], at[k][o2]];
                self.tri(q[0], q[1], q[2]);
                self.tri(q[0], q[2], q[3]);
            }
        }
        for c in at {
            self.tri(c[0], c[1], c[2]);
        }
    }

    /// Turned body around `axis` through `o`: radius and place along the axis, from the foot up. Closed where it ends wide.
    fn lathe(&mut self, o: V, axis: usize, line: &[(f32, f32)], n: usize, c: Rgb, e: f32) {
        let (u, w) = ((axis + 1) % 3, (axis + 2) % 3);
        let slope: Vec<(f32, f32)> = line.windows(2).map(|s| {
            let (dr, dy) = (s[1].0 - s[0].0, s[1].1 - s[0].1);
            let l = dr.hypot(dy).max(1e-6);
            if dy < 0.0 && dr.abs() < 1e-6 { (-1.0, 0.0) } else { (dy / l, -dr / l) }
        }).collect();
        for (k, s) in line.windows(2).enumerate() {
            // Smooth over gentle bends, sharp at others
            let joined = |i: Option<usize>| match i.and_then(|i| slope.get(i)) {
                Some(t) if t.0 * slope[k].0 + t.1 * slope[k].1 > 0.75 => {
                    let m = (t.0 + slope[k].0, t.1 + slope[k].1);
                    let l = m.0.hypot(m.1);
                    (m.0 / l, m.1 / l)
                }
                _ => slope[k],
            };
            let ends = [joined(k.checked_sub(1)), joined(Some(k + 1))];
            let first = (self.v.len() / 10) as u16;
            for i in 0..=n {
                let (sn, cs) = (i as f32 / n as f32 * TAU).sin_cos();
                for j in 0..2 {
                    let (mut p, mut m) = (o, [0.0; 3]);
                    p[axis] += s[j].1;
                    p[u] += cs * s[j].0;
                    p[w] += sn * s[j].0;
                    m[axis] = ends[j].1;
                    m[u] = cs * ends[j].0;
                    m[w] = sn * ends[j].0;
                    self.vert(p, m, c, e);
                }
            }
            for i in 0..n as u16 {
                let q = first + i * 2;
                self.tri(q, q + 1, q + 3);
                self.tri(q, q + 3, q + 2);
            }
        }
        let (a, b) = (line[0], line[line.len() - 1]);
        for (p, s) in [(a, if a.1 <= b.1 { -1.0 } else { 1.0 }), (b, if a.1 <= b.1 { 1.0 } else { -1.0 })] {
            if p.0 > 0.004 {
                self.disc(o, axis, p.0, p.1, s, n, c, e);
            }
        }
    }

    fn disc(&mut self, o: V, axis: usize, r: f32, y: f32, s: f32, n: usize, c: Rgb, e: f32) {
        let (u, w) = ((axis + 1) % 3, (axis + 2) % 3);
        let mut m = [0.0; 3];
        m[axis] = s;
        let mut p = o;
        p[axis] += y;
        let mid = self.vert(p, m, c, e);
        for i in 0..=n {
            let (sn, cs) = (i as f32 / n as f32 * TAU).sin_cos();
            let mut q = p;
            q[u] += cs * r;
            q[w] += sn * r;
            self.vert(q, m, c, e);
            if i > 0 {
                self.tri(mid, mid + i as u16, mid + i as u16 + 1);
            }
        }
    }

    /// Bent round bar through `line`, thinner towards the end by `taper`.
    fn tube(&mut self, line: &[V], r: f32, taper: f32, n: usize, c: Rgb, e: f32) {
        let last = line.len() - 1;
        let way = |k: usize| unit(sub(line[(k + 1).min(last)], line[k.saturating_sub(1)]));
        let t0 = way(0);
        let mut side = unit(cross(t0, if t0[1].abs() < 0.8 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] }));
        let first = (self.v.len() / 10) as u16;
        for (k, p) in line.iter().enumerate() {
            let t = way(k);
            let kept = sub(side, mul(t, dot(side, t)));
            side = if dot(kept, kept) > 0.02 { unit(kept) } else { unit(cross(t, if t[1].abs() < 0.8 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] })) };
            let up = cross(t, side);
            let rad = r * (1.0 + (taper - 1.0) * k as f32 / last as f32);
            for i in 0..n {
                let (s, c_) = (i as f32 / n as f32 * TAU).sin_cos();
                let m = add(mul(side, c_), mul(up, s));
                self.vert(add(*p, mul(m, rad)), m, c, e);
            }
        }
        let n = n as u16;
        for k in 0..last as u16 {
            for i in 0..n {
                let (a, b) = (first + k * n + i, first + k * n + (i + 1) % n);
                self.tri(a, b, b + n);
                self.tri(a, b + n, a + n);
            }
        }
        for (k, s) in [(0, -1.0), (last, 1.0)] {
            let m = mul(way(k), s);
            let mid = self.vert(line[k], m, c, e);
            let ring: Vec<u16> = (0..n).map(|i| {
                let f = (first + k as u16 * n + i) as usize * 10;
                let p = [self.v[f], self.v[f + 1], self.v[f + 2]];
                self.vert(p, m, c, e)
            }).collect();
            for i in 0..n as usize {
                self.tri(mid, ring[i], ring[(i + 1) % n as usize]);
            }
        }
    }

    fn bar(&mut self, a: V, b: V, r: f32, c: Rgb) {
        self.tube(&[a, b], r, 1.0, 6, c, 0.0);
    }

    /// Ring around the x axis.
    fn ring(&mut self, o: V, rad: f32, r: f32, axis: usize, n: usize, m: usize, c: Rgb) {
        let (u, w) = ((axis + 1) % 3, (axis + 2) % 3);
        let first = (self.v.len() / 10) as u16;
        for i in 0..=n {
            let (s, k) = (i as f32 / n as f32 * TAU).sin_cos();
            for j in 0..m {
                let (sj, cj) = (j as f32 / m as f32 * TAU).sin_cos();
                let (mut p, mut q) = (o, [0.0; 3]);
                q[axis] = sj;
                q[u] = k * cj;
                q[w] = s * cj;
                p[u] += k * rad;
                p[w] += s * rad;
                self.vert(add(p, mul(q, r)), q, c, 0.0);
            }
        }
        let m = m as u16;
        for i in 0..n as u16 {
            for j in 0..m {
                let (a, b) = (first + i * m + j, first + i * m + (j + 1) % m);
                self.tri(a, b, b + m);
                self.tri(a, b + m, a + m);
            }
        }
    }

    /// One leaf or petal from `p` along `d`, seen from both sides; lit as if it looked towards `n`.
    fn leaf(&mut self, p: V, d: V, wide: V, n: V, c: Rgb) {
        let tip = self.vert(add(p, d), n, c, 0.0);
        let (l, r) = (add(add(p, mul(d, 0.45)), wide), sub(add(p, mul(d, 0.45)), wide));
        let k = [self.vert(p, n, mul(c, if c[0] < 0.0 { 1.0 } else { 0.8 }), 0.0), self.vert(l, n, c, 0.0), self.vert(r, n, c, 0.0)];
        self.i.extend([k[0], k[1], tip, k[0], tip, k[2], k[0], tip, k[1], k[0], k[2], tip]);
    }

    /// Bush: a dark heart and `n` leaves around it. `z` squeezes the leaves of things that get stretched.
    fn bush(&mut self, o: V, r: V, n: usize, size: f32, z: f32, salt: usize) {
        let first = (self.v.len() / 10) as u16;
        let (rows, cols) = (5usize, 8usize);
        for i in 0..=rows {
            let (s, c) = (i as f32 / rows as f32 * PI).sin_cos();
            for j in 0..=cols {
                let (sj, cj) = (j as f32 / cols as f32 * TAU).sin_cos();
                let m = [s * cj, c, s * sj];
                let k = 0.66 + 0.14 * rnd(i * 9 + j % cols, salt + 5);
                self.vert([o[0] + m[0] * r[0] * k, o[1] + m[1] * r[1] * k, o[2] + m[2] * r[2] * k], m, mul(LEAF, 0.55), 0.0);
            }
        }
        for i in 0..rows as u16 {
            for j in 0..cols as u16 {
                let a = first + i * (cols as u16 + 1) + j;
                let b = a + cols as u16 + 1;
                self.tri(a, a + 1, b + 1);
                self.tri(a, b + 1, b);
            }
        }
        for i in 0..n {
            // None under the ground
            let y = 1.0 - (1.0 + (o[1] / r[1]).min(0.75)) * (i as f32 + 0.5) / n as f32;
            let (s, c) = (i as f32 * 2.399_963 + rnd(i, salt)).sin_cos();
            let m = [(1.0 - y * y).max(0.0).sqrt() * c, y, (1.0 - y * y).max(0.0).sqrt() * s];
            self.sprig(add(o, [m[0] * r[0], m[1] * r[1], m[2] * r[2]]), m, i, size, z, salt);
        }
    }

    fn sprig(&mut self, at: V, out: V, i: usize, size: f32, z: f32, salt: usize) {
        let q = |k: usize| rnd(i, salt * 7 + k) - 0.5;
        let p = add(at, mul(out, size * (q(1) * 1.4 - 0.45)));
        let d = unit(add(out, [q(2) * 2.2, q(3) * 1.6 + 0.25, q(4) * 2.2]));
        let w = unit(cross(d, unit([q(5), q(6) + 0.2, q(7)])));
        let s = size * (0.75 + 0.7 * (q(8) + 0.5));
        let t = (q(9) + 0.5) * (0.55 + 0.45 * (out[1] * 0.5 + 0.5));
        let c = [0, 1, 2].map(|k| LEAF[k] + (LEAF_LIGHT[k] - LEAF[k]) * t);
        self.leaf(p, [d[0] * s, d[1] * s, d[2] * s * z], [w[0] * s * 0.30, w[1] * s * 0.30, w[2] * s * 0.30 * z], unit(add(out, mul(d, 0.35))), c);
    }

    /// Flower on a stalk with `n` petals.
    fn flower(&mut self, p: V, h: f32, r: f32, c: Rgb, i: usize) {
        let lean = [(rnd(i, 61) - 0.5) * 0.3, 1.0, (rnd(i, 62) - 0.5) * 0.3];
        let top = add(p, mul(lean, h));
        self.tube(&[p, top], 0.006, 0.7, 3, LEAF, 0.0);
        for k in 0..2 {
            let (s, co) = (rnd(i, 63 + k) * TAU).sin_cos();
            self.leaf(add(p, mul(lean, h * (0.25 + 0.3 * k as f32))), [co * 0.09, 0.05, s * 0.09], [-s * 0.022, 0.0, co * 0.022], [0.0, 1.0, 0.0], LEAF_LIGHT);
        }
        for k in 0..6 {
            let (s, co) = (k as f32 / 6.0 * TAU + rnd(i, 66)).sin_cos();
            self.leaf(top, [co * r, r * 0.35, s * r], [-s * r * 0.42, 0.0, co * r * 0.42], unit([co * 0.5, 1.0, s * 0.5]), c);
        }
        self.lathe(add(top, [0.0, 0.004, 0.0]), 1, &[(r * 0.24, 0.0), (r * 0.16, r * 0.16), (0.0, r * 0.22)], 6, [0.62, 0.42, 0.08], 0.0);
    }

    fn bolts(&mut self, half: f32, y: f32) {
        for (x, z) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
            self.lathe([x * half, y, z * half], 1, &[(0.018, 0.0), (0.018, 0.03), (0.0, 0.034)], 6, STEEL, 0.0);
        }
    }

    fn lamp(&mut self, h: f32) {
        let arm = if h > 7.2 { 2.15 } else { 1.55 };
        self.rbox([-0.19, -0.55, -0.19], [0.19, 0.05, 0.19], 0.02, CONCRETE, 0.0);
        self.rbox([-0.15, 0.05, -0.15], [0.15, 0.075, 0.15], 0.006, POLE, 0.0);
        self.bolts(0.12, 0.075);
        self.lathe([0.0; 3], 1, &[(0.115, 0.07), (0.110, 0.75), (0.092, 0.82), (0.060, h - 0.55)], 14, POLE, 0.0);
        self.rbox([0.085, 0.38, -0.045], [0.117, 0.68, 0.045], 0.008, mul(POLE, 0.8), 0.0);
        let bend: Vec<V> = (0..=10).map(|k| {
            let t = k as f32 / 10.0;
            let (s, c) = (t * PI * 0.5).sin_cos();
            [-arm * (0.10 * (1.0 - c) * 5.0 + 0.5 * t * t).min(0.94), h - 0.60 + 0.53 * s, 0.0]
        }).collect();
        self.tube(&bend, 0.058, 0.6, 10, POLE, 0.0);
        // Head: a flat shell, cooling ribs above, lens below
        self.rbox([-arm - 0.24, h - 0.16, -0.15], [-arm + 0.42, h - 0.05, 0.15], 0.045, [0.27, 0.29, 0.31], 0.0);
        self.rbox([-arm + 0.38, h - 0.135, -0.055], [-arm + 0.60, h - 0.045, 0.055], 0.03, POLE, 0.0);
        for k in 0..6 {
            let x = -arm - 0.10 + k as f32 * 0.075;
            self.rbox([x, h - 0.06, -0.11], [x + 0.02, h - 0.02, 0.11], 0.004, [0.24, 0.26, 0.28], 0.0);
        }
        self.rbox([-arm - 0.18, h - 0.185, -0.11], [-arm + 0.34, h - 0.15, 0.11], 0.015, [1.0, 0.92, 0.72], 1.0);
    }

    /// Lamp of a signal, looking along `axis` (+z or -x), under its hood.
    fn lens(&mut self, o: V, axis: usize, s: f32, r: f32, c: Rgb, e: f32) {
        self.lathe(o, axis, &[(r * 1.18, 0.0), (r * 1.18, 0.03 * s), (r, 0.035 * s)], 16, DARK, 0.0);
        self.lathe(o, axis, &[(r, 0.03 * s), (r * 0.85, 0.05 * s), (r * 0.45, 0.066 * s), (0.0, 0.07 * s)], 16, c, e);
        let (u, w) = ((axis + 1) % 3, (axis + 2) % 3);
        let first = (self.v.len() / 10) as u16;
        for i in 0..=10 {
            let a = -0.15 * PI + 1.3 * PI * i as f32 / 10.0;
            // Highest where y is
            let (y, x) = a.sin_cos();
            for (d, m) in [(0.0, 1.0), (0.17, 1.0), (0.0, -1.0), (0.17, -1.0)] {
                let (mut p, mut n) = (o, [0.0; 3]);
                let (py, px) = (y * r * (1.16 + 0.03 * m), x * r * (1.16 + 0.03 * m));
                p[axis] += d * s * (0.55 + 0.45 * y.max(0.0));
                if u == 1 { p[u] += py; p[w] += px; n[u] = y * m; n[w] = x * m; } else { p[w] += py; p[u] += px; n[w] = y * m; n[u] = x * m; }
                self.vert(p, n, DARK, 0.0);
            }
        }
        for i in 0..10u16 {
            for j in [0, 2] {
                let a = first + i * 4 + j;
                self.tri(a, a + 1, a + 5);
                self.tri(a, a + 5, a + 4);
            }
        }
    }

    fn signal(&mut self, phase: f32) {
        let (red, yellow, green) = ([1.0, 0.14, 0.10], [1.0, 0.80, 0.08], [0.10, 0.98, 0.52]);
        self.rbox([-0.24, -0.55, -0.24], [0.24, 0.08, 0.24], 0.02, CONCRETE, 0.0);
        self.lathe([0.0; 3], 1, &[(0.20, 0.08), (0.20, 0.11), (0.13, 0.13), (0.125, 1.0), (0.095, 5.80), (0.07, 5.86), (0.0, 5.88)], 16, STEEL, 0.0);
        self.bolts(0.16, 0.08);
        self.rbox([0.09, 1.05, -0.13], [0.30, 1.72, 0.13], 0.02, [0.44, 0.46, 0.47], 0.0);
        self.tube(&[[0.0, 5.10, 0.0], [-0.35, 5.22, 0.0], [-1.2, 5.36, 0.0], [-3.65, 5.46, 0.0]], 0.075, 0.6, 12, STEEL, 0.0);
        self.lathe([0.0, 5.10, 0.0], 1, &[(0.125, -0.12), (0.125, 0.12)], 16, mul(STEEL, 0.8), 0.0);
        self.rbox([-3.28, 4.80, -0.13], [-1.72, 5.34, 0.16], 0.10, DARK, 0.0);
        for x in [-2.9, -2.1] {
            self.rbox([x - 0.03, 5.32, -0.06], [x + 0.03, 5.46, 0.06], 0.01, STEEL, 0.0);
        }
        for (x, c, e) in [(-2.98, green, 4.0), (-2.50, yellow, 3.0), (-2.02, red, 2.0)] {
            self.lens([x, 5.07, 0.155], 2, 1.0, 0.17, c, e + phase);
        }
        self.rbox([-0.32, 2.42, -0.18], [-0.09, 3.28, 0.18], 0.03, [0.20, 0.22, 0.24], 0.0);
        self.lens([-0.32, 3.03, 0.0], 0, -1.0, 0.12, red, 2.0 + phase);
        self.lens([-0.32, 2.67, 0.0], 0, -1.0, 0.12, green, 4.0 + phase);
        // Button for people on foot
        self.rbox([-0.21, 1.02, -0.06], [-0.11, 1.24, 0.06], 0.02, [0.70, 0.55, 0.10], 0.0);
        self.lathe([-0.21, 1.12, 0.0], 0, &[(0.028, 0.0), (0.024, -0.02), (0.0, -0.022)], 10, red, 0.0);
    }

    fn guide(&mut self, board: Rgb) {
        self.lathe([0.0; 3], 1, &[(0.18, -0.4), (0.18, 0.03), (0.11, 0.05), (0.10, 4.80), (0.0, 4.86)], 14, STEEL, 0.0);
        for y in [3.32, 4.17] {
            self.bar([0.1, y, -0.03], [-2.95, y, -0.03], 0.05, STEEL);
            self.lathe([0.0, y, 0.0], 1, &[(0.125, -0.07), (0.125, 0.07)], 14, mul(STEEL, 0.8), 0.0);
        }
        self.rbox([-3.00, 3.12, 0.02], [-0.28, 4.44, 0.06], 0.012, WHITE, 0.0);
        self.rbox([-2.96, 3.16, 0.04], [-0.32, 4.40, 0.068], 0.004, board, 0.0);
        let white = [0.92, 0.93, 0.92];
        for (a, b) in [([-1.68, 3.28], [-1.58, 3.98]), ([-2.40, 3.63], [-0.90, 3.73]), ([-2.75, 4.10], [-2.05, 4.22]), ([-1.95, 4.16], [-1.25, 4.28]), ([-1.05, 4.10], [-0.50, 4.22])] {
            self.rbox([a[0], a[1], 0.064], [b[0], b[1], 0.072], 0.002, white, 0.0);
        }
        // Arrow heads
        for (p, q, r) in [([-1.80, 3.95], [-1.46, 3.95], [-1.63, 4.08]), ([-2.38, 3.55], [-2.38, 3.81], [-2.56, 3.68]), ([-0.92, 3.55], [-0.92, 3.81], [-0.74, 3.68])] {
            let k = [p, q, r].map(|s: [f32; 2]| self.vert([s[0], s[1], 0.0725], [0.0, 0.0, 1.0], white, 0.0));
            self.tri(k[0], k[1], k[2]);
        }
    }

    fn chair(&mut self, z: f32) {
        let s = z.signum();
        for x in [-0.18, 0.18] {
            self.tube(&[[x, -0.05, z - 0.20 * s], [x, 0.43, z - 0.17 * s], [x, 0.44, z + 0.15 * s]], 0.012, 1.0, 6, DARK, 0.0);
            self.tube(&[[x, -0.05, z + 0.24 * s], [x, 0.42, z + 0.16 * s], [x, 0.68, z + 0.20 * s], [x, 0.90, z + 0.25 * s]], 0.012, 1.0, 6, DARK, 0.0);
        }
        for k in 0..5 {
            let q = z + (k as f32 - 2.0) * 0.075;
            self.rbox([-0.21, 0.445, q - 0.031], [0.21, 0.465, q + 0.031], 0.006, WOOD, 0.0);
        }
        for k in 0..3 {
            let (y, q) = (0.62 + k as f32 * 0.09, z + s * (0.185 + k as f32 * 0.018));
            self.rbox([-0.21, y, q - 0.012], [0.21, y + 0.065, q + 0.012], 0.006, WOOD, 0.0);
        }
    }

    fn crate_(&mut self, a: V, b: V, c: Rgb) {
        let inner = mul(if c[0] < 0.0 { [0.3, 0.2, 0.1] } else { c }, 0.35);
        self.rbox(add(a, [0.03, 0.0, 0.03]), sub(b, [0.03, 0.05, 0.03]), 0.0, inner, 0.0);
        let rows = (((b[1] - a[1].max(0.0)) / 0.13) as usize).max(2);
        let h = (b[1] - a[1].max(0.0)) / rows as f32;
        for k in 0..rows {
            let (y0, y1) = (a[1].max(0.0) + k as f32 * h + 0.012, a[1].max(0.0) + (k + 1) as f32 * h - 0.012);
            for (p, q) in [([a[0], y0, a[2]], [a[0] + 0.02, y1, b[2]]), ([b[0] - 0.02, y0, a[2]], [b[0], y1, b[2]]), ([a[0], y0, a[2]], [b[0], y1, a[2] + 0.02]), ([a[0], y0, b[2] - 0.02], [b[0], y1, b[2]])] {
                self.rbox(p, q, 0.004, c, 0.0);
            }
        }
        for (x, z) in [(a[0] - 0.012, a[2] - 0.012), (b[0] - 0.04, a[2] - 0.012), (a[0] - 0.012, b[2] - 0.04), (b[0] - 0.04, b[2] - 0.04)] {
            self.rbox([x, a[1], z], [x + 0.052, b[1], z + 0.052], 0.005, c, 0.0);
        }
    }

    /// Fan in a round frame, looking up or along x.
    fn fan(&mut self, o: V, axis: usize, s: f32, r: f32) {
        self.disc(o, axis, r, 0.004 * s, s, 18, [0.04, 0.042, 0.045], 0.0);
        self.ring(add(o, { let mut k = [0.0; 3]; k[axis] = 0.015 * s; k }), r, 0.022, axis, 18, 5, [0.46, 0.47, 0.47]);
        let (u, w) = ((axis + 1) % 3, (axis + 2) % 3);
        for k in 0..5 {
            let at = |a: f32, q: f32, d: f32| {
                let mut p = o;
                p[u] += (k as f32 / 5.0 * TAU + a).cos() * q;
                p[w] += (k as f32 / 5.0 * TAU + a).sin() * q;
                p[axis] += d * s;
                p
            };
            let mut n = [0.0; 3];
            n[axis] = s;
            self.quad([at(-0.10, r * 0.15, 0.02), at(-0.30, r * 0.92, 0.012), at(0.45, r * 0.92, 0.04), at(0.55, r * 0.15, 0.034)], n, [0.24, 0.25, 0.26], 0.0);
        }
        for q in [0.40, 0.70] {
            self.ring(add(o, { let mut k = [0.0; 3]; k[axis] = 0.055 * s; k }), r * q, 0.005, axis, 16, 3, STEEL);
        }
        for k in 0..4 {
            let (sn, c) = (k as f32 * PI / 4.0 + 0.2).sin_cos();
            let (mut a, mut b) = (o, o);
            for (p, m) in [(&mut a, -1.0), (&mut b, 1.0)] {
                p[u] += c * r * m;
                p[w] += sn * r * m;
                p[axis] += 0.052 * s;
            }
            self.tube(&[a, b], 0.006, 1.0, 3, STEEL, 0.0);
        }
        self.lathe(o, axis, &[(r * 0.17, 0.02 * s), (r * 0.17, 0.062 * s), (0.0, 0.068 * s)], 10, [0.30, 0.31, 0.32], 0.0);
    }

    fn build(&mut self, it: Item) {
        use Item::*;
        match it {
            TallLamp => self.lamp(7.6),
            StreetLamp => self.lamp(6.0),
            ParkLamp => {
                self.lathe([0.0; 3], 1, &[(0.18, -0.4), (0.18, 0.06), (0.15, 0.10), (0.13, 0.30), (0.09, 0.38), (0.10, 0.44), (0.055, 0.52), (0.045, 2.70), (0.075, 2.76), (0.05, 2.82), (0.13, 2.92)], 14, DARK, 0.0);
                self.lathe([0.0; 3], 1, &[(0.12, 2.92), (0.19, 3.10), (0.205, 3.28)], 14, [1.0, 0.90, 0.68], 1.0);
                for k in 0..4 {
                    let (s, c) = (k as f32 * PI * 0.5).sin_cos();
                    self.tube(&[[c * 0.13, 2.91, s * 0.13], [c * 0.20, 3.10, s * 0.20], [c * 0.215, 3.30, s * 0.215]], 0.010, 1.0, 5, DARK, 0.0);
                }
                self.lathe([0.0; 3], 1, &[(0.25, 3.28), (0.26, 3.31), (0.16, 3.42), (0.05, 3.48), (0.03, 3.53), (0.0, 3.57)], 14, DARK, 0.0);
            }
            SignalA => self.signal(0.0),
            SignalB => self.signal(3.0),
            StopSign => {
                self.lathe([0.0; 3], 1, &[(0.032, -0.5), (0.032, 2.80), (0.0, 2.81)], 10, STEEL, 0.0);
                self.lathe([0.0, 2.47, 0.0], 2, &[(0.42, 0.036), (0.42, 0.048)], 8, STEEL, 0.0);
                self.disc([0.0, 2.47, 0.0], 2, 0.415, 0.050, 1.0, 8, WHITE, 0.0);
                self.disc([0.0, 2.47, 0.0], 2, 0.375, 0.053, 1.0, 8, [0.62, 0.05, 0.05], 0.0);
                self.rbox([-0.24, 2.43, 0.05], [0.24, 2.51, 0.057], 0.002, WHITE, 0.0);
                for y in [2.25, 2.68] {
                    self.rbox([-0.05, y - 0.02, -0.036], [0.05, y + 0.02, 0.040], 0.006, mul(STEEL, 0.8), 0.0);
                }
            }
            GuideBlue => self.guide([0.05, 0.17, 0.46]),
            GuideGreen => self.guide([0.04, 0.27, 0.14]),
            Guardrail => {
                // Stretched along z about three times
                for z in [0.01, 0.99] {
                    self.rbox([-0.045, -0.4, z - 0.014], [0.045, 0.93, z + 0.014], 0.010, [0.70, 0.72, 0.74], 0.0);
                }
                for y in [0.46, 0.84] {
                    self.tube(&[[0.0, y, 0.0], [0.0, y, 1.0]], 0.042, 1.0, 10, WHITE, 0.0);
                    for z in [0.02, 0.98] {
                        self.tube(&[[0.0, y, z - 0.012], [0.0, y, z + 0.012]], 0.056, 1.0, 10, STEEL, 0.0);
                    }
                }
            }
            Vending => {
                self.rbox([-0.32, -0.45, -0.55], [0.33, 0.12, 0.55], 0.01, DARK, 0.0);
                self.rbox([-0.34, 0.10, -0.58], [0.34, 1.92, 0.58], 0.035, tint(1.0), 0.0);
                self.rbox([-0.362, 0.84, -0.52], [-0.33, 1.80, 0.52], 0.012, [0.62, 0.64, 0.66], 0.0);
                self.rbox([-0.372, 0.88, -0.48], [-0.35, 1.76, 0.48], 0.004, [0.92, 0.97, 1.0], 14.0);
                for y in [1.17, 1.46] {
                    self.rbox([-0.380, y - 0.03, -0.48], [-0.36, y, 0.48], 0.004, [0.70, 0.72, 0.74], 0.0);
                    for k in 0..8 {
                        self.rbox([-0.386, y - 0.026, -0.43 + k as f32 * 0.115], [-0.372, y - 0.006, -0.38 + k as f32 * 0.115], 0.004, [0.24, 0.46, 0.80], 0.0);
                    }
                }
                self.rbox([-0.355, 0.24, -0.44], [-0.33, 0.56, 0.44], 0.02, [0.30, 0.31, 0.33], 0.0);
                self.rbox([-0.360, 0.28, -0.40], [-0.345, 0.52, 0.40], 0.01, RUBBER, 0.0);
                self.rbox([-0.360, 0.62, 0.18], [-0.335, 0.80, 0.46], 0.01, STEEL, 0.0);
                self.rbox([-0.368, 0.68, 0.24], [-0.35, 0.695, 0.32], 0.0, RUBBER, 0.0);
                self.lathe([-0.36, 0.72, 0.40], 0, &[(0.022, 0.0), (0.018, -0.018), (0.0, -0.02)], 10, [0.72, 0.60, 0.20], 0.0);
                self.rbox([-0.356, 0.64, -0.44], [-0.335, 0.78, 0.12], 0.006, [0.22, 0.76, 1.0], 1.0);
                for k in 0..6 {
                    self.rbox([0.335, 0.5 + k as f32 * 0.06, -0.4], [0.35, 0.53 + k as f32 * 0.06, 0.4], 0.004, DARK, 0.0);
                }
            }
            Bench => {
                for z in [-0.74, 0.74] {
                    self.tube(&[[-0.27, 0.0, z], [-0.24, 0.22, z], [-0.27, 0.43, z], [0.12, 0.42, z], [0.21, 0.55, z], [0.27, 0.93, z]], 0.022, 1.0, 8, DARK, 0.0);
                    self.tube(&[[0.28, 0.0, z], [0.20, 0.24, z], [0.10, 0.42, z]], 0.022, 1.0, 8, DARK, 0.0);
                    self.tube(&[[-0.27, 0.43, z], [-0.29, 0.58, z], [-0.22, 0.67, z], [0.02, 0.67, z], [0.23, 0.66, z]], 0.018, 1.0, 8, DARK, 0.0);
                    for x in [-0.27, 0.28] {
                        self.rbox([x - 0.05, -0.3, z - 0.04], [x + 0.05, 0.02, z + 0.04], 0.01, DARK, 0.0);
                    }
                }
                for k in 0..6 {
                    let x = -0.29 + k as f32 * 0.077;
                    let y = 0.448 - 0.012 * (k as f32 - 2.0).max(0.0) * 0.8;
                    self.rbox([x, y, -0.92], [x + 0.062, y + 0.03, 0.92], 0.009, WOOD, 0.0);
                }
                for k in 0..4 {
                    let (x, y) = (0.175 + k as f32 * 0.019, 0.55 + k as f32 * 0.097);
                    self.rbox([x, y, -0.92], [x + 0.026, y + 0.075, 0.92], 0.009, WOOD, 0.0);
                }
            }
            Hydrant => {
                let red = [0.56, 0.055, 0.045];
                self.lathe([0.0; 3], 1, &[(0.19, -0.35), (0.19, 0.04), (0.17, 0.07), (0.125, 0.09), (0.118, 0.50), (0.16, 0.52), (0.16, 0.56), (0.125, 0.58), (0.128, 0.70), (0.155, 0.72), (0.155, 0.75), (0.135, 0.80), (0.09, 0.87), (0.035, 0.90), (0.032, 0.95), (0.0, 0.96)], 18, red, 0.0);
                for (axis, s, r) in [(0usize, -1.0, 0.062), (0, 1.0, 0.062), (2, -1.0, 0.078)] {
                    self.lathe([0.0, 0.62, 0.0], axis, &[(r, 0.10 * s), (r, 0.17 * s), (r * 1.18, 0.175 * s), (r * 1.18, 0.205 * s), (r * 0.7, 0.215 * s), (r * 0.35, 0.22 * s), (r * 0.35, 0.245 * s)], 12, if r > 0.07 { red } else { [0.62, 0.50, 0.14] }, 0.0);
                }
                for k in 0..8 {
                    let (s, c) = (k as f32 / 8.0 * TAU).sin_cos();
                    self.lathe([c * 0.142, 0.56, s * 0.142], 1, &[(0.012, 0.0), (0.012, 0.015)], 6, DARK, 0.0);
                }
            }
            Postbox => {
                let red = [0.60, 0.045, 0.035];
                self.lathe([0.0; 3], 1, &[(0.27, -0.35), (0.27, 0.06), (0.25, 0.10)], 24, DARK, 0.0);
                self.lathe([0.0; 3], 1, &[(0.245, 0.10), (0.245, 1.27), (0.285, 1.30), (0.29, 1.35), (0.25, 1.40), (0.14, 1.45), (0.0, 1.47)], 24, red, 0.0);
                self.rbox([-0.275, 1.00, -0.15], [-0.20, 1.14, 0.15], 0.02, red, 0.0);
                self.rbox([-0.281, 1.045, -0.12], [-0.25, 1.075, 0.12], 0.006, RUBBER, 0.0);
                self.rbox([-0.262, 0.62, -0.09], [-0.20, 0.86, 0.09], 0.008, WHITE, 0.0);
                self.rbox([-0.252, 0.20, -0.12], [-0.20, 0.56, 0.12], 0.012, mul(red, 0.85), 0.0);
                self.lathe([-0.252, 0.42, 0.08], 0, &[(0.014, 0.0), (0.012, -0.012)], 8, STEEL, 0.0);
            }
            Bins => {
                for (z, c) in [(-0.34, [0.10, 0.22, 0.13]), (0.34, [0.10, 0.17, 0.29])] {
                    self.rbox([-0.26, 0.04, z - 0.28], [0.26, 0.90, z + 0.28], 0.05, c, 0.0);
                    self.rbox([-0.23, -0.3, z - 0.25], [0.23, 0.06, z + 0.25], 0.01, DARK, 0.0);
                    self.rbox([-0.285, 0.88, z - 0.305], [0.285, 0.99, z + 0.305], 0.045, DARK, 0.0);
                    self.lathe([-0.262, 0.70, z], 0, &[(0.125, 0.0), (0.125, -0.02), (0.10, -0.022)], 18, STEEL, 0.0);
                    self.disc([-0.262, 0.70, z], 0, 0.10, -0.024, -1.0, 18, RUBBER, 0.0);
                    self.rbox([-0.268, 0.36, z - 0.10], [-0.25, 0.50, z + 0.10], 0.004, WHITE, 0.0);
                    for y in [0.14, 0.22] {
                        self.rbox([-0.268, y, z - 0.20], [-0.25, y + 0.03, z + 0.20], 0.006, mul(c, 0.7), 0.0);
                    }
                }
            }
            Bicycle => {
                let f = tint(0.85);
                for z in [-0.52, 0.52] {
                    let o = [0.0, 0.33, z];
                    self.ring(o, 0.31, 0.020, 0, 28, 6, RUBBER);
                    self.ring(o, 0.285, 0.011, 0, 28, 4, STEEL);
                    self.lathe(o, 0, &[(0.022, -0.05), (0.022, 0.05)], 8, STEEL, 0.0);
                    for k in 0..14 {
                        let (s, c) = (k as f32 / 14.0 * TAU).sin_cos();
                        let x = if k % 2 == 0 { 0.03 } else { -0.03 };
                        self.tube(&[[x, 0.33 + s * 0.02, z + c * 0.02], [0.0, 0.33 + s * 0.28, z + c * 0.28]], 0.0022, 1.0, 3, STEEL, 0.0);
                    }
                    let guard: Vec<V> = (0..=8).map(|k| {
                        let (s, c) = (PI * (0.10 + 0.75 * k as f32 / 8.0) + if z > 0.0 { 0.1 } else { 0.35 }).sin_cos();
                        [0.0, 0.33 + s * 0.345, z + c * 0.345]
                    }).collect();
                    self.tube(&guard, 0.017, 1.0, 5, f, 0.0);
                }
                let (crank, seat, head) = ([0.0, 0.29, -0.06], [0.0, 0.80, -0.21], [0.0, 0.78, 0.35]);
                for (a, b, r) in [(crank, seat, 0.015), (crank, [0.0, 0.66, 0.38], 0.018), ([0.0, 0.74, -0.19], head, 0.015), ([0.0, 0.62, 0.395], [0.0, 0.86, 0.325], 0.020)] {
                    self.bar(a, b, r, f);
                }
                for x in [-0.055, 0.055] {
                    self.bar([x, 0.33, -0.52], [x * 0.3, 0.29, -0.06], 0.009, f);
                    self.bar([x, 0.33, -0.52], [x * 0.3, 0.74, -0.19], 0.008, f);
                    self.tube(&[[x * 0.6, 0.64, 0.39], [x, 0.50, 0.43], [x, 0.33, 0.52]], 0.010, 0.8, 6, f, 0.0);
                }
                self.bar(seat, [0.0, 0.90, -0.24], 0.012, STEEL);
                self.rbox([-0.075, 0.90, -0.38], [0.075, 0.955, -0.20], 0.025, RUBBER, 0.0);
                self.rbox([-0.028, 0.905, -0.22], [0.028, 0.95, -0.07], 0.018, RUBBER, 0.0);
                self.bar([0.0, 0.85, 0.33], [0.0, 1.0, 0.30], 0.012, STEEL);
                self.tube(&[[-0.28, 0.98, 0.14], [-0.27, 1.0, 0.24], [-0.14, 1.01, 0.32], [0.0, 1.0, 0.31], [0.14, 1.01, 0.32], [0.27, 1.0, 0.24], [0.28, 0.98, 0.14]], 0.011, 1.0, 6, STEEL, 0.0);
                for x in [-0.28, 0.28] {
                    self.bar([x, 0.98, 0.21], [x, 0.978, 0.10], 0.017, RUBBER);
                }
                self.lathe([0.03, 0.29, -0.06], 0, &[(0.09, 0.0), (0.09, 0.006)], 16, STEEL, 0.0);
                self.bar([0.05, 0.29, -0.06], [0.06, 0.14, 0.01], 0.008, STEEL);
                self.bar([-0.05, 0.29, -0.06], [-0.06, 0.44, -0.13], 0.008, STEEL);
                self.rbox([0.06, 0.125, -0.03], [0.15, 0.15, 0.05], 0.006, RUBBER, 0.0);
                self.rbox([-0.15, 0.43, -0.17], [-0.06, 0.455, -0.09], 0.006, RUBBER, 0.0);
                self.bar([0.035, 0.375, -0.06], [0.035, 0.36, -0.52], 0.004, DARK);
                self.bar([0.035, 0.20, -0.06], [0.035, 0.30, -0.52], 0.004, DARK);
                // Wire basket, lamp and stand
                for y in [0.74, 0.83, 0.92] {
                    let k = 0.115 + (y - 0.74) * 0.22;
                    self.tube(&[[-k, y, 0.47], [k, y, 0.47], [k, y, 0.70], [-k, y, 0.70], [-k, y, 0.47]], 0.004, 1.0, 3, STEEL, 0.0);
                }
                for k in 0..6 {
                    let x = -0.115 + k as f32 * 0.046;
                    self.tube(&[[x * 1.3, 0.92, 0.47], [x, 0.74, 0.47], [x, 0.74, 0.70], [x * 1.3, 0.92, 0.70]], 0.003, 1.0, 3, STEEL, 0.0);
                }
                self.lathe([0.0, 0.68, 0.44], 2, &[(0.022, 0.0), (0.034, 0.05)], 10, STEEL, 0.0);
                self.bar([-0.04, 0.32, -0.46], [-0.15, 0.0, -0.44], 0.008, STEEL);
            }
            Planter => {
                self.rbox([-0.36, -0.35, -0.72], [0.36, 0.44, 0.72], 0.02, CONCRETE, 0.0);
                self.rbox([-0.41, 0.40, -0.77], [0.41, 0.49, 0.77], 0.022, [0.58, 0.57, 0.54], 0.0);
                self.quad([[-0.34, 0.494, -0.70], [0.34, 0.494, -0.70], [0.34, 0.494, 0.70], [-0.34, 0.494, 0.70]], [0.0, 1.0, 0.0], SOIL, 0.0);
                self.bush([0.0, 0.66, -0.36], [0.31, 0.40, 0.31], 210, 0.085, 1.0, 1);
                self.bush([0.03, 0.63, 0.30], [0.32, 0.32, 0.32], 210, 0.085, 1.0, 2);
                for k in 0..13 {
                    let (x, z) = if k < 9 { ((if k % 2 == 0 { -0.29 } else { 0.28 }) + (rnd(k, 3) - 0.5) * 0.08, -0.62 + k as f32 * 0.155) } else { ((rnd(k, 4) - 0.5) * 0.5, -0.05 + (rnd(k, 5) - 0.5) * 0.08) };
                    self.flower([x, 0.49, z], 0.10 + 0.09 * rnd(k, 6), 0.055, tint(1.0), k);
                }
            }
            BusStop => {
                self.rbox([-0.80, -0.4, -1.9], [0.80, 0.06, 1.9], 0.02, CONCRETE, 0.0);
                for (x, z) in [(0.70, -1.8), (0.70, 1.8), (-0.62, -1.8), (-0.62, 1.8), (0.70, 0.62)] {
                    self.lathe([x, 0.06, z], 1, &[(0.075, 0.0), (0.075, 0.015), (0.038, 0.02), (0.038, 2.40)], 12, DARK, 0.0);
                }
                self.rbox([-0.95, 2.47, -2.0], [0.85, 2.56, 2.0], 0.035, [0.17, 0.20, 0.24], 0.0);
                for z in [-1.8, -0.6, 0.62, 1.8] {
                    self.rbox([-0.90, 2.40, z - 0.03], [0.80, 2.48, z + 0.03], 0.01, DARK, 0.0);
                }
                self.rbox([-0.30, 2.42, -1.2], [-0.10, 2.468, 1.2], 0.01, [1.0, 0.95, 0.84], 0.5);
                for (a, b) in [(-1.76, -0.62), (-0.58, 0.58)] {
                    self.rbox([0.690, 0.35, a], [0.712, 2.2, b], 0.003, [0.40, 0.54, 0.62], 0.0);
                    for y in [0.36, 2.19] {
                        self.rbox([0.675, y - 0.02, a], [0.725, y + 0.02, b], 0.006, STEEL, 0.0);
                    }
                }
                self.rbox([0.64, 0.30, 0.68], [0.76, 2.25, 1.74], 0.02, DARK, 0.0);
                self.rbox([0.630, 0.37, 0.74], [0.65, 2.18, 1.68], 0.003, tint(1.0), 0.45);
                for k in 0..4 {
                    let x = 0.22 + k as f32 * 0.10;
                    self.rbox([x, 0.46, -1.6], [x + 0.085, 0.49, 0.5], 0.008, WOOD, 0.0);
                }
                for z in [-1.4, 0.3] {
                    self.tube(&[[0.30, 0.06, z], [0.30, 0.44, z], [0.60, 0.44, z], [0.60, 0.06, z]], 0.018, 1.0, 8, DARK, 0.0);
                }
                self.lathe([-0.72, 0.0, 2.35], 1, &[(0.14, -0.3), (0.14, 0.04), (0.03, 0.06), (0.03, 2.72)], 12, STEEL, 0.0);
                self.lathe([-0.72, 2.45, 2.35], 2, &[(0.27, -0.018), (0.27, 0.018)], 24, WHITE, 0.0);
                for s in [-1.0, 1.0] {
                    self.disc([-0.72, 2.45, 2.35], 2, 0.24, 0.021 * s, s, 24, tint(1.0), 0.0);
                    self.rbox([-0.86, 2.39, 2.35 + 0.022 * s - 0.004], [-0.58, 2.51, 2.35 + 0.022 * s + 0.004], 0.002, WHITE, 0.0);
                }
                self.rbox([-0.94, 1.28, 2.325], [-0.50, 2.02, 2.375], 0.01, STEEL, 0.0);
                self.rbox([-0.91, 1.31, 2.318], [-0.53, 1.99, 2.382], 0.003, WHITE, 0.0);
                for k in 0..7 {
                    self.rbox([-0.88, 1.38 + k as f32 * 0.075, 2.314], [-0.88 + 0.18 + 0.13 * rnd(k, 8), 1.40 + k as f32 * 0.075, 2.386], 0.0, [0.30, 0.32, 0.36], 0.0);
                }
            }
            Kiosk => {
                self.rbox([-0.95, -0.4, -1.15], [0.95, 0.93, 1.15], 0.02, tint(0.8), 0.0);
                for k in 0..7 {
                    let z = -1.02 + k as f32 * 0.31;
                    self.rbox([-0.965, 0.10, z], [-0.94, 0.86, z + 0.20], 0.012, tint(0.68), 0.0);
                }
                self.rbox([0.05, 0.95, -1.05], [0.95, 2.35, 1.05], 0.01, [0.95, 0.82, 0.56], 0.4);
                for (x, z) in [(-0.9, -1.1), (-0.9, 1.1), (0.9, -1.1), (0.9, 1.1)] {
                    self.lathe([x, 0.0, z], 1, &[(0.045, 0.9), (0.045, 2.42)], 10, DARK, 0.0);
                }
                self.rbox([-1.12, 0.92, -1.22], [0.10, 0.975, 1.22], 0.018, WOOD, 0.0);
                for i in 0..22 {
                    let (z, x) = (-1.05 + (i % 11) as f32 * 0.19, -1.02 + (i / 11) as f32 * 0.22);
                    let c = [[0.46, 0.12, 0.08], [0.55, 0.40, 0.12], [0.16, 0.28, 0.40], [0.60, 0.58, 0.52], [0.20, 0.30, 0.14]][(rnd(i, 9) * 4.99) as usize];
                    let h = 0.10 + 0.12 * rnd(i, 10);
                    if i % 3 == 0 {
                        self.lathe([x + 0.08, 0.975, z + 0.07], 1, &[(0.045, 0.0), (0.045, h), (0.018, h + 0.03), (0.018, h + 0.06)], 10, c, 0.0);
                    } else {
                        self.rbox([x, 0.975, z], [x + 0.16, 0.975 + h, z + 0.15], 0.01, c, 0.0);
                    }
                }
                for y in [1.45, 1.85] {
                    self.rbox([-0.10, y, -1.0], [0.06, y + 0.025, 1.0], 0.004, WOOD, 0.0);
                    for i in 0..9 {
                        let (z, h) = (-0.92 + i as f32 * 0.21, 0.14 + 0.10 * rnd(i, 12));
                        self.rbox([-0.06, y + 0.025, z], [0.05, y + 0.025 + h, z + 0.15], 0.008, [[0.42, 0.14, 0.10], [0.52, 0.42, 0.20], [0.20, 0.30, 0.38], [0.56, 0.54, 0.48]][(rnd(i, 13) * 3.99) as usize], 0.0);
                    }
                }
                self.rbox([-0.98, 2.38, -1.25], [1.05, 2.52, 1.25], 0.03, DARK, 0.0);
                // Striped awning
                for k in 0..10 {
                    let (z, c) = (-1.35 + k as f32 * 0.27, if k % 2 == 0 { tint(1.0) } else { WHITE });
                    let n = unit([-0.42, 0.9, 0.0]);
                    let (a, b) = ([-0.90, 2.52], [-1.55, 2.22]);
                    self.quad([[a[0], a[1], z], [b[0], b[1], z], [b[0], b[1], z + 0.27], [a[0], a[1], z + 0.27]], n, c, 0.0);
                    self.quad([[a[0], a[1] - 0.012, z], [b[0], b[1] - 0.012, z], [b[0], b[1] - 0.012, z + 0.27], [a[0], a[1] - 0.012, z + 0.27]], mul(n, -1.0), c, 0.0);
                    for s in [-1.0, 1.0] {
                        self.quad([[b[0] + 0.003 * s, b[1], z], [b[0] + 0.003 * s, b[1] - 0.13, z + 0.03], [b[0] + 0.003 * s, b[1] - 0.13, z + 0.24], [b[0] + 0.003 * s, b[1], z + 0.27]], [s, 0.0, 0.0], c, 0.0);
                    }
                }
            }
            CafeSet => {
                self.lathe([0.0; 3], 1, &[(0.30, -0.1), (0.30, 0.03), (0.24, 0.06), (0.05, 0.09), (0.035, 0.12), (0.035, 0.68)], 20, DARK, 0.0);
                self.lathe([0.0; 3], 1, &[(0.018, 0.68), (0.018, 2.42), (0.0, 2.50)], 10, [0.60, 0.58, 0.54], 0.0);
                self.lathe([0.0; 3], 1, &[(0.40, 0.705), (0.42, 0.712), (0.42, 0.735), (0.41, 0.742)], 28, [0.66, 0.65, 0.62], 0.0);
                // Canopy: eight cloths that hang through between the ribs
                for k in 0..8 {
                    let at = |a: f32, r: f32, y: f32| {
                        let (s, c) = ((k as f32 + a) / 8.0 * TAU).sin_cos();
                        [c * r, y, s * r]
                    };
                    let sag = |t: f32, a: f32| 2.44 - 0.42 * t.powf(1.25) - 0.035 * (a * PI).sin() * t;
                    let rad = |t: f32, a: f32| 1.27 * t * (1.0 - 0.045 * (a * PI).sin());
                    for s in [1.0f32, -1.0] {
                        let first = (self.v.len() / 10) as u16;
                        for i in 0..=4 {
                            for j in 0..=3 {
                                let (t, a) = ((i as f32 / 4.0).max(0.02), j as f32 / 3.0);
                                let d = at(a, 1.0, 0.0);
                                let n = unit([d[0] * 0.40, 1.0, d[2] * 0.40]);
                                let mut p = at(a, rad(t, a), sag(t, a));
                                p[1] -= if s < 0.0 { 0.006 } else { 0.0 };
                                self.vert(p, mul(n, s), if s > 0.0 { tint(1.0) } else { tint(0.7) }, 0.0);
                            }
                        }
                        for i in 0..4u16 {
                            for j in 0..3u16 {
                                let q = first + i * 4 + j;
                                self.tri(q, q + 1, q + 5);
                                self.tri(q, q + 5, q + 4);
                            }
                        }
                        for j in 0..3 {
                            let (a, b) = (j as f32 / 3.0, (j + 1) as f32 / 3.0);
                            let (p, q) = (at(a, rad(1.0, a), sag(1.0, a)), at(b, rad(1.0, b), sag(1.0, b)));
                            let d = at((a + b) * 0.5, s, 0.0);
                            self.quad([p, q, sub(q, [0.0, 0.10, 0.0]), sub(p, [0.0, 0.10, 0.0])], d, tint(0.85), 0.0);
                        }
                    }
                    self.tube(&[[0.0, 2.38, 0.0], at(0.0, 1.24, sag(1.0, 0.0) - 0.012)], 0.007, 1.0, 4, [0.60, 0.58, 0.54], 0.0);
                }
                for (x, z) in [(-0.14, 0.18), (0.16, -0.15)] {
                    self.lathe([x, 0.742, z], 1, &[(0.05, 0.0), (0.07, 0.012), (0.0, 0.008)], 14, WHITE, 0.0);
                    self.lathe([x, 0.752, z], 1, &[(0.022, 0.0), (0.036, 0.035), (0.038, 0.06), (0.034, 0.056), (0.0, 0.05)], 14, WHITE, 0.0);
                }
                self.chair(-0.80);
                self.chair(0.80);
            }
            Crates => {
                self.crate_([-0.45, -0.3, -0.70], [0.35, 0.55, 0.05], [0.46, 0.32, 0.18]);
                self.crate_([-0.35, 0.55, -0.60], [0.25, 1.05, -0.05], [0.52, 0.38, 0.23]);
                self.crate_([-0.40, -0.3, 0.14], [0.30, 0.42, 0.78], tint(0.75));
                self.crate_([-0.38, 0.42, 0.18], [0.24, 0.72, 0.70], [0.50, 0.36, 0.22]);
                for i in 0..14 {
                    let (x, z) = (-0.30 + (i % 4) as f32 * 0.14, 0.26 + (i / 4) as f32 * 0.115);
                    let c = [[0.50, 0.12, 0.05], [0.58, 0.30, 0.05], [0.30, 0.38, 0.08]][i % 7 % 3];
                    self.lathe([x, 0.66, z], 1, &[(0.03, 0.0), (0.056, 0.03), (0.056, 0.06), (0.03, 0.09), (0.0, 0.085)], 9, c, 0.0);
                }
            }
            Dumpster => {
                self.rbox([-0.60, 0.14, -0.93], [0.60, 1.10, 0.93], 0.03, tint(0.65), 0.0);
                for z in [-0.84, -0.42, 0.0, 0.42, 0.84] {
                    for x in [-0.63, 0.60] {
                        self.rbox([x, 0.20, z - 0.04], [x + 0.03, 1.04, z + 0.04], 0.01, tint(0.58), 0.0);
                    }
                }
                self.rbox([-0.65, 1.04, -0.97], [0.65, 1.12, 0.97], 0.02, tint(0.6), 0.0);
                for z in [-0.99, 0.02] {
                    self.rbox([-0.67, 1.12, z], [0.67, 1.20, z + 0.97], 0.035, DARK, 0.0);
                    for k in 0..3 {
                        self.rbox([-0.60, 1.19, z + 0.18 + k as f32 * 0.27], [0.60, 1.225, z + 0.24 + k as f32 * 0.27], 0.012, DARK, 0.0);
                    }
                    self.tube(&[[-0.66, 1.16, z + 0.36], [-0.73, 1.16, z + 0.38], [-0.73, 1.16, z + 0.60], [-0.66, 1.16, z + 0.62]], 0.012, 1.0, 6, STEEL, 0.0);
                }
                for z in [-0.97, 0.97f32] {
                    self.rbox([-0.42, 0.72, z - 0.04], [0.42, 0.82, z + 0.04], 0.012, tint(0.5), 0.0);
                }
                for (x, z) in [(-0.46, -0.78), (0.46, -0.78), (-0.46, 0.78), (0.46, 0.78)] {
                    self.lathe([x, 0.08, z], 0, &[(0.08, -0.025), (0.08, 0.025)], 14, RUBBER, 0.0);
                    self.rbox([x - 0.045, 0.08, z - 0.03], [x + 0.045, 0.15, z + 0.03], 0.006, STEEL, 0.0);
                }
            }
            Cone => {
                let o = [0.78, 0.20, 0.03];
                self.rbox([-0.20, -0.02, -0.20], [0.20, 0.035, 0.20], 0.02, RUBBER, 0.0);
                self.lathe([0.0; 3], 1, &[(0.165, 0.03), (0.15, 0.05), (0.106, 0.30)], 18, o, 0.0);
                self.lathe([0.0; 3], 1, &[(0.107, 0.30), (0.075, 0.48)], 18, WHITE, 0.0);
                self.lathe([0.0; 3], 1, &[(0.074, 0.48), (0.036, 0.69), (0.028, 0.70), (0.022, 0.66)], 18, o, 0.0);
            }
            Pole => {
                self.lathe([0.0; 3], 1, &[(0.17, -0.6), (0.112, 8.55), (0.095, 8.60), (0.0, 8.62)], 14, [0.44, 0.43, 0.40], 0.0);
                for y in [7.45, 8.15] {
                    self.rbox([-0.95, y, -0.17], [0.95, y + 0.09, -0.09], 0.01, [0.36, 0.36, 0.35], 0.0);
                    self.bar([-0.55, y + 0.02, -0.13], [0.0, y - 0.42, -0.12], 0.014, STEEL);
                    self.bar([0.55, y + 0.02, -0.13], [0.0, y - 0.42, -0.12], 0.014, STEEL);
                    self.ring([0.0, y + 0.04, 0.0], 0.125, 0.016, 1, 14, 4, STEEL);
                    for x in [-0.85, 0.0, 0.85] {
                        self.lathe([x, y + 0.09, -0.13 * (x != 0.0) as u8 as f32], 1, &[(0.014, 0.0), (0.03, 0.03), (0.055, 0.045), (0.03, 0.07), (0.05, 0.09), (0.028, 0.11), (0.038, 0.13), (0.02, 0.16), (0.0, 0.17)], 10, [0.72, 0.72, 0.68], 0.0);
                    }
                }
                self.lathe([0.42, 0.0, 0.0], 1, &[(0.20, 5.88), (0.245, 5.93), (0.245, 6.84), (0.255, 6.85), (0.255, 6.89), (0.10, 6.95), (0.0, 6.95)], 18, [0.52, 0.54, 0.55], 0.0);
                for k in 0..7 {
                    let a = -0.9 + k as f32 * 0.3;
                    let (s, c) = a.sin_cos();
                    self.rbox([0.42 + c * 0.24, 6.02, s * 0.25 - 0.008], [0.42 + c * 0.24 + 0.05, 6.74, s * 0.25 + 0.008], 0.003, [0.50, 0.52, 0.53], 0.0);
                }
                for z in [-0.10, 0.10] {
                    self.lathe([0.42, 6.93, z], 1, &[(0.03, 0.0), (0.045, 0.05), (0.025, 0.08), (0.035, 0.12), (0.0, 0.17)], 8, [0.42, 0.24, 0.16], 0.0);
                }
                for y in [6.1, 6.7] {
                    self.rbox([0.05, y, -0.05], [0.22, y + 0.06, 0.05], 0.008, STEEL, 0.0);
                }
                // Steps for the fitter, a cable down the side, stripes for drivers
                for k in 0..9 {
                    let (y, s) = (2.4 + k as f32 * 0.42, if k % 2 == 0 { 1.0 } else { -1.0 });
                    self.bar([0.0, y, 0.12 * s], [0.0, y + 0.015, 0.27 * s], 0.009, STEEL);
                }
                self.tube(&[[-0.15, -0.3, 0.05], [-0.145, 2.6, 0.04]], 0.03, 1.0, 8, [0.46, 0.47, 0.47], 0.0);
                self.tube(&[[-0.142, 2.6, 0.04], [-0.12, 6.4, 0.03], [0.10, 6.9, 0.10]], 0.012, 1.0, 5, RUBBER, 0.0);
                for k in 0..5 {
                    let y = 0.6 + k as f32 * 0.16;
                    self.lathe([0.0; 3], 1, &[(0.169, y), (0.168, y + 0.16)], 14, if k % 2 == 0 { [0.66, 0.48, 0.05] } else { RUBBER }, 0.0);
                }
                self.rbox([-0.09, 1.75, -0.175], [0.09, 1.98, -0.14], 0.006, WHITE, 0.0);
            }
            Wires => {
                for (x, y, sag, r) in [(-0.85, 8.40, 0.55, 0.011), (0.0, 8.40, 0.62, 0.011), (0.85, 8.40, 0.55, 0.011), (-0.5, 7.70, 0.85, 0.016), (0.2, 6.65, 0.95, 0.022)] {
                    let line: Vec<V> = (0..=14).map(|i| {
                        let t = i as f32 / 14.0;
                        [x, y - sag * 4.0 * t * (1.0 - t), t]
                    }).collect();
                    self.tube(&line, r, 1.0, 5, RUBBER, 0.0);
                }
            }
            Hedge => {
                // Three to four times as long as here
                self.rbox([-0.25, -0.4, 0.0], [0.25, 0.94, 1.0], 0.08, mul(LEAF, 0.55), 0.0);
                for i in 0..720 {
                    let (z, q) = (rnd(i, 21), rnd(i, 22) * 2.5);
                    let j = rnd(i, 23);
                    let (p, n) = if q < 1.0 { ([-0.28, j * 0.98, z], [-1.0, 0.15, 0.0]) } else if q < 2.0 { ([0.28, j * 0.98, z], [1.0, 0.15, 0.0]) } else { ([(j - 0.5) * 0.56, 0.99, z], [(j - 0.5) * 0.8, 1.0, 0.0]) };
                    self.sprig(p, unit(n), i, 0.105, 0.30, 24);
                }
            }
            Fence => {
                for k in 0..10 {
                    let (z0, z1) = (k as f32 * 0.1 + 0.022, k as f32 * 0.1 + 0.078);
                    self.rbox([-0.022, 0.06, z0], [0.0, 0.86, z1], 0.004, tint(1.0), 0.0);
                    // Pointed top
                    for (x, s) in [(-0.022, -1.0), (0.0, 1.0)] {
                        let q = [[x, 0.858, z0], [x, 0.858, z1], [x, 0.93, (z0 + z1) * 0.5]].map(|p| self.vert(p, [s, 0.0, 0.0], tint(1.0), 0.0));
                        self.tri(q[0], q[1], q[2]);
                    }
                    for (z, s) in [(z0, -1.0), (z1, 1.0)] {
                        self.quad([[-0.022, 0.858, z], [0.0, 0.858, z], [0.0, 0.93, (z0 + z1) * 0.5], [-0.022, 0.93, (z0 + z1) * 0.5]], unit([0.0, 0.5, s]), tint(1.0), 0.0);
                    }
                }
                for y in [0.22, 0.66] {
                    self.rbox([0.0, y, 0.0], [0.035, y + 0.08, 1.0], 0.006, tint(0.85), 0.0);
                }
                self.rbox([0.0, -0.4, -0.02], [0.08, 0.96, 0.02], 0.008, tint(0.9), 0.0);
            }
            GardenWall => {
                self.rbox([-0.085, -0.5, 0.0], [0.085, 0.78, 1.0], 0.0, [0.26, 0.25, 0.23], 0.0);
                for row in 0..5 {
                    let (y, n) = (-0.02 + row as f32 * 0.16, 5);
                    for k in 0..n {
                        let shift = if row % 2 == 0 { 0.0 } else { 0.5 };
                        let (z0, z1) = (((k as f32 - shift) / n as f32).max(0.0), ((k as f32 + 1.0 - shift) / n as f32).min(1.0));
                        let out = 0.098 + 0.012 * rnd(row * 7 + k, 31);
                        self.rbox([-out, y + 0.006, z0 + 0.002], [out, y + 0.154, z1 - 0.002], 0.012, tint(0.80 + 0.22 * rnd(row * 7 + k, 32)), 0.0);
                    }
                    if row % 2 == 1 {
                        self.rbox([-0.1, y + 0.006, 0.902], [0.1, y + 0.154, 0.998], 0.012, tint(0.88), 0.0);
                    }
                }
                self.rbox([-0.15, 0.78, 0.0], [0.15, 0.86, 0.499], 0.018, CONCRETE, 0.0);
                self.rbox([-0.15, 0.78, 0.501], [0.15, 0.86, 1.0], 0.018, mul(CONCRETE, 0.94), 0.0);
            }
            Shrub => {
                // A heap of earth around the foot
                self.lathe([0.02, 0.0, 0.05], 1, &[(0.74, -0.16), (0.68, 0.015), (0.50, 0.06), (0.0, 0.08)], 14, SOIL, 0.0);
                // Widest near the ground, where the lowest twigs lie on it
                self.bush([0.0, 0.20, 0.0], [0.48, 0.66, 0.48], 360, 0.10, 1.0, 41);
                self.bush([0.30, 0.10, 0.28], [0.33, 0.42, 0.33], 130, 0.09, 1.0, 42);
                self.bush([-0.30, 0.08, 0.20], [0.27, 0.34, 0.27], 90, 0.09, 1.0, 43);
            }
            Flowers => {
                for (a, b) in [([-0.45, -0.75], [0.45, -0.67]), ([-0.45, 0.67], [0.45, 0.75]), ([-0.45, -0.67], [-0.37, 0.0]), ([-0.45, 0.0], [-0.37, 0.67]), ([0.37, -0.67], [0.45, 0.0]), ([0.37, 0.0], [0.45, 0.67])] {
                    self.rbox([a[0], -0.3, a[1] + 0.004], [b[0], 0.13, b[1] - 0.004], 0.02, [0.46, 0.43, 0.39], 0.0);
                }
                self.quad([[-0.38, 0.09, -0.68], [0.38, 0.09, -0.68], [0.38, 0.09, 0.68], [-0.38, 0.09, 0.68]], [0.0, 1.0, 0.0], SOIL, 0.0);
                for k in 0..34 {
                    let (x, z) = (-0.30 + (k % 5) as f32 * 0.15 + (rnd(k, 51) - 0.5) * 0.09, -0.58 + (k / 5) as f32 * 0.19 + (rnd(k, 52) - 0.5) * 0.10);
                    let c = if rnd(k, 53) < 0.25 { [0.62, 0.50, 0.14] } else if rnd(k, 53) < 0.4 { [0.70, 0.68, 0.62] } else { tint(1.0) };
                    self.flower([x, 0.09, z], 0.12 + 0.12 * rnd(k, 54), 0.050, c, k + 40);
                }
                for i in 0..90 {
                    let p = [(rnd(i, 55) - 0.5) * 0.72, 0.10, (rnd(i, 56) - 0.5) * 1.30];
                    self.sprig(p, [0.0, 1.0, 0.0], i, 0.11, 1.0, 57);
                }
            }
            Mailbox => {
                self.rbox([-0.045, -0.4, -0.045], [0.045, 0.94, 0.045], 0.008, WOOD, 0.0);
                self.rbox([-0.10, 0.90, -0.09], [0.10, 0.935, 0.09], 0.006, WOOD, 0.0);
                self.rbox([-0.24, 0.93, -0.105], [0.24, 1.08, 0.105], 0.01, tint(1.0), 0.0);
                self.lathe([0.0, 1.07, 0.0], 0, &[(0.105, -0.24), (0.105, 0.24)], 20, tint(1.0), 0.0);
                self.lathe([0.0, 1.07, 0.0], 0, &[(0.098, -0.24), (0.098, -0.248), (0.0, -0.252)], 20, tint(0.8), 0.0);
                self.rbox([-0.262, 1.06, -0.03], [-0.24, 1.075, 0.03], 0.004, STEEL, 0.0);
                self.rbox([-0.06, 1.04, 0.105], [-0.04, 1.26, 0.115], 0.002, [0.60, 0.06, 0.04], 0.0);
                self.rbox([-0.06, 1.20, 0.105], [0.04, 1.26, 0.115], 0.002, [0.60, 0.06, 0.04], 0.0);
            }
            Aircon => {
                for z in [-0.32, 0.32] {
                    self.rbox([-0.17, -0.3, z - 0.06], [0.17, 0.08, z + 0.06], 0.012, CONCRETE, 0.0);
                }
                self.rbox([-0.17, 0.08, -0.44], [0.17, 0.82, 0.44], 0.018, [0.70, 0.70, 0.67], 0.0);
                for s in [-1.0, 1.0] {
                    self.fan([0.170 * s, 0.45, -0.10], 0, s, 0.27);
                    for k in 0..8 {
                        let y = 0.24 + k as f32 * 0.055;
                        self.rbox([0.170 * s - 0.006, y, 0.24], [0.170 * s + 0.006, y + 0.025, 0.40], 0.003, [0.52, 0.52, 0.50], 0.0);
                    }
                }
                self.tube(&[[0.10, 0.25, 0.44], [0.10, 0.25, 0.50], [0.10, 0.10, 0.52], [0.10, -0.3, 0.52]], 0.022, 1.0, 8, [0.66, 0.65, 0.61], 0.0);
            }
            Shed => {
                self.rbox([-0.92, -0.4, -1.17], [0.92, 1.80, 1.17], 0.0, mul([0.30, 0.24, 0.18], 0.6), 0.0);
                for k in 0..16 {
                    let z = -1.2 + k as f32 * 0.15;
                    for (x0, x1) in [(-0.95, -0.915), (0.915, 0.95)] {
                        self.rbox([x0, -0.3, z + 0.003], [x1, 1.86, z + 0.147], 0.006, tint(0.74 + 0.12 * rnd(k, 71)), 0.0);
                    }
                }
                for k in 0..12 {
                    let x = -0.95 + k as f32 * 1.9 / 12.0;
                    let top = 1.86 + 0.30 * (1.0 - ((x + 0.08) / 0.95).abs()).max(0.0);
                    for (z0, z1) in [(-1.2, -1.165), (1.165, 1.2)] {
                        self.rbox([x + 0.003, -0.3, z0], [x + 0.155, top, z1], 0.006, tint(0.74 + 0.12 * rnd(k, 72)), 0.0);
                    }
                }
                // Gable roof along z
                for s in [-1.0, 1.0f32] {
                    let n = unit([0.33 * s, 1.0, 0.0]);
                    let (e, r) = ([1.10 * s, 1.80], [0.0, 2.20]);
                    for k in 0..6 {
                        let (z0, z1) = (-1.35 + k as f32 * 0.45, -1.35 + (k + 1) as f32 * 0.45 - 0.004);
                        self.quad([[r[0], r[1], z0], [e[0], e[1], z0], [e[0], e[1], z1], [r[0], r[1], z1]], n, mul(DARK, 0.9 + 0.3 * rnd(k, 73)), 0.0);
                    }
                    self.quad([[r[0], r[1] - 0.05, -1.35], [e[0], e[1] - 0.05, -1.35], [e[0], e[1] - 0.05, 1.35], [r[0], r[1] - 0.05, 1.35]], mul(n, -1.0), WOOD, 0.0);
                    self.quad([[e[0], e[1], -1.35], [e[0], e[1] - 0.05, -1.35], [e[0], e[1] - 0.05, 1.35], [e[0], e[1], 1.35]], [s, 0.0, 0.0], WOOD, 0.0);
                    for z in [-1.35, 1.35f32] {
                        self.quad([[r[0], r[1], z], [e[0], e[1], z], [e[0], e[1] - 0.05, z], [r[0], r[1] - 0.05, z]], [0.0, 0.0, z.signum()], WOOD, 0.0);
                    }
                }
                self.rbox([-0.975, -0.05, -0.55], [-0.945, 1.72, 0.55], 0.008, WOOD, 0.0);
                for y in [0.2, 1.4] {
                    self.rbox([-0.99, y, -0.50], [-0.97, y + 0.10, 0.50], 0.006, mul(WOOD, 0.8), 0.0);
                }
                self.lathe([-0.985, 0.9, 0.42], 0, &[(0.02, 0.0), (0.028, -0.03), (0.0, -0.05)], 8, STEEL, 0.0);
            }
            Fountain => {
                let stone = [0.52, 0.50, 0.46];
                let water = [0.10, 0.25, 0.29];
                self.lathe([0.0; 3], 1, &[(2.05, -0.5), (2.05, 0.02), (1.96, 0.06), (1.93, 0.32), (2.06, 0.38), (2.08, 0.45), (2.02, 0.48), (1.80, 0.48), (1.77, 0.44), (1.77, 0.20)], 40, stone, 0.0);
                self.disc([0.0; 3], 1, 1.78, 0.38, 1.0, 40, water, 0.0);
                self.lathe([0.0; 3], 1, &[(0.42, 0.2), (0.40, 0.46), (0.28, 0.52), (0.18, 0.62), (0.15, 0.78), (0.21, 0.90), (0.16, 1.02), (0.24, 1.08), (0.60, 1.16), (0.84, 1.28), (0.86, 1.33), (0.80, 1.335), (0.76, 1.29)], 28, stone, 0.0);
                self.disc([0.0; 3], 1, 0.79, 1.30, 1.0, 28, water, 0.0);
                self.lathe([0.0; 3], 1, &[(0.10, 1.28), (0.07, 1.42), (0.09, 1.50), (0.03, 1.56)], 14, stone, 0.0);
                let spray = [0.62, 0.72, 0.76];
                for k in 0..14 {
                    let (s, c) = (k as f32 / 14.0 * TAU).sin_cos();
                    let jet: Vec<V> = (0..=7).map(|i| { let t = i as f32 / 7.0; [c * 0.60 * t, 1.56 + 0.85 * t - 1.10 * t * t, s * 0.60 * t] }).collect();
                    self.tube(&jet, 0.012, 0.5, 4, spray, 0.0);
                    let fall: Vec<V> = (0..=6).map(|i| { let t = i as f32 / 6.0; let r = 0.86 + 0.22 * t; [c * r, 1.33 - 0.94 * t * t, s * r] }).collect();
                    self.tube(&fall, 0.016, 0.45, 4, spray, 0.0);
                }
            }
            Swing => {
                let f = tint(1.0);
                for z in [-1.5, 1.5] {
                    self.tube(&[[-0.80, -0.3, z], [-0.06, 2.16, z], [0.06, 2.16, z], [0.80, -0.3, z]], 0.042, 1.0, 10, f, 0.0);
                    self.bar([-0.40, 1.0, z], [0.40, 1.0, z], 0.028, f);
                }
                self.tube(&[[0.0, 2.22, -1.58], [0.0, 2.22, 1.58]], 0.05, 1.0, 12, f, 0.0);
                for (z, lean) in [(-0.7, 0.25), (0.7, -0.1)] {
                    for o in [-0.22, 0.22] {
                        self.ring([0.0, 2.22, z + o], 0.062, 0.012, 2, 12, 5, STEEL);
                        self.tube(&[[0.0, 2.16, z + o], [lean, 0.49, z + o]], 0.009, 1.0, 5, STEEL, 0.0);
                    }
                    self.rbox([lean - 0.10, 0.455, z - 0.26], [lean + 0.10, 0.49, z + 0.26], 0.014, RUBBER, 0.0);
                }
            }
            Slide => {
                let (f, y) = (tint(1.0), [0.70, 0.50, 0.07]);
                for (x, z) in [(-0.42, -1.42), (0.42, -1.42), (-0.42, -0.58), (0.42, -0.58)] {
                    self.lathe([x, 0.0, z], 1, &[(0.045, -0.3), (0.045, 2.22), (0.0, 2.26)], 12, f, 0.0);
                }
                self.rbox([-0.45, 1.37, -1.45], [0.45, 1.44, -0.55], 0.015, y, 0.0);
                self.lathe([0.0, 0.0, -1.0], 1, &[(0.80, 2.12), (0.80, 2.16), (0.02, 2.55)], 4, y, 0.0);
                for x in [-0.42, 0.42] {
                    for h in [1.75, 2.0] {
                        self.bar([x, h, -1.42], [x, h, -0.58], 0.018, y);
                    }
                    self.tube(&[[x * 0.85, 0.0, -2.0], [x * 0.85, 1.44, -1.45], [x * 0.85, 2.0, -1.42]], 0.022, 1.0, 8, f, 0.0);
                }
                for i in 0..5 {
                    let h = 0.24 + i as f32 * 0.25;
                    self.rbox([-0.35, h, -1.96 + i as f32 * 0.095], [0.35, h + 0.03, -1.82 + i as f32 * 0.095], 0.01, STEEL, 0.0);
                }
                // The chute: steep, then running out flat, with rolled edges
                let way = |t: f32| [1.44 - 1.24 * (t * t * (3.0 - 2.0 * t)), -0.58 + 2.10 * t];
                for s in [1.0f32, -1.0] {
                    let first = (self.v.len() / 10) as u16;
                    for i in 0..=12 {
                        let t = i as f32 / 12.0;
                        let (a, b) = (way((t - 0.04).max(0.0)), way((t + 0.04).min(1.0)));
                        let n = unit([0.0, b[1] - a[1], a[0] - b[0]]);
                        for j in 0..=6 {
                            let q = (j as f32 / 3.0 - 1.0) * 0.32;
                            let lift = 0.16 * (q / 0.32).abs().powi(4) - if s < 0.0 { 0.012 } else { 0.0 };
                            let m = unit(add(n, [-2.0 * q.signum() * (q / 0.32).abs().powi(3), 0.0, 0.0]));
                            let p = way(t);
                            self.vert([q, p[0] + n[1] * lift, p[1] + n[2] * lift], mul(m, s), if s > 0.0 { STEEL } else { y }, 0.0);
                        }
                    }
                    for i in 0..12u16 {
                        for j in 0..6u16 {
                            let q = first + i * 7 + j;
                            self.tri(q, q + 1, q + 8);
                            self.tri(q, q + 8, q + 7);
                        }
                    }
                }
                for x in [-0.32, 0.32] {
                    let edge: Vec<V> = (0..=12).map(|i| { let p = way(i as f32 / 12.0); [x, p[0] + 0.16, p[1]] }).collect();
                    self.tube(&edge, 0.022, 1.0, 8, y, 0.0);
                }
                self.bar([-0.25, -0.2, 1.35], [-0.25, 0.22, 1.35], 0.03, f);
                self.bar([0.25, -0.2, 1.35], [0.25, 0.22, 1.35], 0.03, f);
            }
            Gazebo => {
                self.lathe([0.0; 3], 1, &[(1.95, -0.5), (1.95, 0.08), (1.88, 0.09), (1.88, 0.18)], 8, CONCRETE, 0.0);
                for i in 0..8 {
                    let at = |k: f32, r: f32, y: f32| {
                        let (s, c) = ((k + 0.5) * TAU / 8.0).sin_cos();
                        [c * r, y, s * r]
                    };
                    let (a, b) = (i as f32, i as f32 + 1.0);
                    self.lathe(at(a, 1.6, 0.0), 1, &[(0.085, 0.18), (0.085, 0.30), (0.06, 0.33), (0.055, 2.20), (0.085, 2.26), (0.085, 2.34)], 10, WOOD, 0.0);
                    if i != 3 && i != 7 {
                        self.bar(at(a, 1.6, 0.95), at(b, 1.6, 0.95), 0.035, WOOD);
                        self.bar(at(a, 1.6, 0.34), at(b, 1.6, 0.34), 0.025, WOOD);
                        for k in 1..8 {
                            let t = k as f32 / 8.0;
                            let (p, q) = (at(a, 1.6, 0.34), at(b, 1.6, 0.34));
                            let m = add(p, mul(sub(q, p), t));
                            self.tube(&[m, [m[0], 0.95, m[2]]], 0.013, 1.0, 5, WOOD, 0.0);
                        }
                    }
                    self.tube(&[at(a, 1.58, 1.85), at(a + 0.12, 1.50, 2.10), at(a + 0.30, 1.52, 2.30)], 0.028, 1.0, 6, WOOD, 0.0);
                    self.tube(&[at(a, 2.18, 2.42), at(a, 0.12, 3.34)], 0.035, 0.7, 6, mul(WOOD, 0.8), 0.0);
                }
                self.lathe([0.0; 3], 1, &[(1.66, 2.32), (1.66, 2.44)], 16, WOOD, 0.0);
                for k in 0..7 {
                    // Roof in courses that overlap, seen from below as boards
                    let (t0, t1) = (k as f32 / 7.0, (k + 1) as f32 / 7.0 + 0.02);
                    self.lathe([0.0; 3], 1, &[(2.25 - 2.15 * t0, 2.43 + 0.92 * t0), (2.25 - 2.15 * t0, 2.455 + 0.92 * t0), (2.25 - 2.15 * t1, 2.455 + 0.92 * t1)], 8, tint(0.88 + 0.16 * rnd(k, 81)), 0.0);
                }
                self.lathe([0.0; 3], 1, &[(0.12, 3.34), (0.06, 3.42), (0.09, 3.50), (0.0, 3.62)], 10, DARK, 0.0);
                self.lathe([0.0; 3], 1, &[(0.42, 0.76), (0.44, 0.78), (0.44, 0.82), (0.42, 0.84)], 24, WOOD, 0.0);
                self.lathe([0.0; 3], 1, &[(0.22, 0.18), (0.20, 0.22), (0.06, 0.28), (0.06, 0.76)], 14, DARK, 0.0);
                for i in 0..4 {
                    let (s, c) = (i as f32 * PI * 0.5 + 0.4).sin_cos();
                    self.lathe([c * 0.85, 0.0, s * 0.85], 1, &[(0.10, 0.18), (0.05, 0.22), (0.05, 0.56), (0.19, 0.58), (0.19, 0.62)], 14, WOOD, 0.0);
                }
            }
            Clock => {
                self.lathe([0.0; 3], 1, &[(0.20, -0.4), (0.20, 0.08), (0.17, 0.12), (0.14, 0.36), (0.09, 0.44), (0.10, 0.50), (0.052, 0.58), (0.042, 2.80), (0.07, 2.86), (0.05, 2.92), (0.06, 3.0)], 16, DARK, 0.0);
                self.lathe([0.0, 3.27, 0.0], 0, &[(0.33, -0.12), (0.35, -0.09), (0.35, 0.09), (0.33, 0.12)], 28, DARK, 0.0);
                self.lathe([0.0; 3], 1, &[(0.05, 3.60), (0.07, 3.64), (0.0, 3.76)], 10, DARK, 0.0);
                for s in [-1.0f32, 1.0] {
                    self.disc([0.0, 3.27, 0.0], 0, 0.30, 0.123 * s, s, 28, [0.92, 0.90, 0.83], 0.4);
                    let x = 0.127 * s;
                    for k in 0..12 {
                        let (sn, c) = (k as f32 / 12.0 * TAU).sin_cos();
                        let r0 = if k % 3 == 0 { 0.22 } else { 0.25 };
                        self.tube(&[[x, 3.27 + c * r0, sn * r0], [x, 3.27 + c * 0.28, sn * 0.28]], if k % 3 == 0 { 0.010 } else { 0.006 }, 1.0, 4, DARK, 0.0);
                    }
                    self.tube(&[[x, 3.27, 0.0], [x, 3.47, 0.03]], 0.009, 0.5, 4, DARK, 0.0);
                    self.tube(&[[x, 3.27, 0.0], [x, 3.25, 0.15]], 0.012, 0.5, 4, DARK, 0.0);
                }
            }
            RoofUnit => {
                for z in [-1.0, 1.0] {
                    self.rbox([-0.95, 0.0, z - 0.09], [0.95, 0.25, z + 0.09], 0.01, DARK, 0.0);
                }
                self.rbox([-0.90, 0.25, -1.25], [0.90, 1.48, 1.25], 0.03, [0.60, 0.61, 0.60], 0.0);
                for z in [-0.62, 0.62] {
                    self.lathe([0.0, 1.48, z], 1, &[(0.60, 0.0), (0.54, 0.10), (0.54, 0.14), (0.50, 0.14), (0.50, 0.02)], 24, [0.36, 0.37, 0.38], 0.0);
                    self.fan([0.0, 1.55, z], 1, 1.0, 0.50);
                    for x in [-0.905, 0.89] {
                        for k in 0..11 {
                            self.rbox([x, 0.36 + k as f32 * 0.09, z - 0.50], [x + 0.015, 0.41 + k as f32 * 0.09, z + 0.50], 0.004, [0.34, 0.35, 0.36], 0.0);
                        }
                    }
                }
                self.rbox([-0.30, 0.40, 1.245], [0.55, 1.34, 1.265], 0.006, [0.54, 0.55, 0.54], 0.0);
                self.tube(&[[0.6, 0.5, 1.25], [0.6, 0.5, 1.42], [0.6, 0.0, 1.48]], 0.05, 1.0, 10, [0.62, 0.61, 0.57], 0.0);
            }
            WaterTank => {
                for (x, z) in [(-0.8, -0.8), (0.8, -0.8), (-0.8, 0.8), (0.8, 0.8)] {
                    self.rbox([x - 0.06, 0.0, z - 0.06], [x + 0.06, 0.98, z + 0.06], 0.008, STEEL, 0.0);
                    self.rbox([x - 0.14, 0.0, z - 0.14], [x + 0.14, 0.04, z + 0.14], 0.008, STEEL, 0.0);
                }
                for s in [-0.8f32, 0.8] {
                    for (a, b) in [(-0.8, 0.8), (0.8, -0.8)] {
                        self.bar([a, 0.08, s], [b, 0.90, s], 0.018, STEEL);
                        self.bar([s, 0.08, a], [s, 0.90, b], 0.018, STEEL);
                    }
                }
                self.rbox([-1.0, 0.95, -1.0], [1.0, 1.05, 1.0], 0.01, STEEL, 0.0);
                // Staves
                for k in 0..26 {
                    let (a0, a1) = (k as f32 / 26.0 * TAU, (k as f32 + 0.94) / 26.0 * TAU);
                    let m = (a0 + a1) * 0.5;
                    self.quad([[a0.cos() * 1.1, 1.05, a0.sin() * 1.1], [a1.cos() * 1.1, 1.05, a1.sin() * 1.1], [a1.cos() * 1.06, 2.92, a1.sin() * 1.06], [a0.cos() * 1.06, 2.92, a0.sin() * 1.06]], [m.cos(), 0.0, m.sin()], tint(0.80 + 0.22 * rnd(k, 91)), 0.0);
                }
                self.lathe([0.0; 3], 1, &[(1.075, 1.05), (1.04, 2.92)], 26, [0.10, 0.08, 0.06], 0.0);
                for y in [1.18, 1.50, 1.85, 2.25, 2.70] {
                    self.ring([0.0, y, 0.0], 1.105 - (y - 1.05) * 0.0215, 0.014, 1, 26, 4, DARK);
                }
                self.lathe([0.0; 3], 1, &[(1.20, 2.88), (1.20, 2.91), (0.70, 3.15), (0.14, 3.40), (0.10, 3.46), (0.0, 3.47)], 20, tint(0.75), 0.0);
                for z in [-0.16, 0.16] {
                    self.bar([1.17, 0.0, z], [1.17, 3.0, z], 0.016, DARK);
                }
                for k in 0..10 {
                    self.bar([1.17, 0.22 + k as f32 * 0.29, -0.16], [1.17, 0.22 + k as f32 * 0.29, 0.16], 0.011, DARK);
                }
                self.tube(&[[0.0, 1.0, 0.0], [0.0, 0.45, 0.0], [0.45, 0.30, 0.0], [0.45, 0.0, 0.0]], 0.05, 1.0, 10, STEEL, 0.0);
            }
            Vent => {
                self.lathe([0.0; 3], 1, &[(0.30, 0.0), (0.22, 0.05), (0.18, 0.07), (0.18, 0.95), (0.21, 0.98), (0.21, 1.02)], 16, STEEL, 0.0);
                // Turning cowl
                for k in 0..14 {
                    let p = |t: f32, o: f32| {
                        let r = 0.17 + 0.14 * (t * PI).sin();
                        let (s, c) = (k as f32 / 14.0 * TAU + o + t * 0.5).sin_cos();
                        [c * r, 1.02 + t * 0.34, s * r]
                    };
                    for i in 0..4 {
                        let (a, b) = (i as f32 / 4.0, (i + 1) as f32 / 4.0);
                        let m = p((a + b) * 0.5, 0.35);
                        self.quad([p(a, 0.0), p(a, 0.40), p(b, 0.40), p(b, 0.0)], unit([m[0], 0.25 * (a - 0.4), m[2]]), if k % 2 == 0 { STEEL } else { mul(STEEL, 0.78) }, 0.0);
                    }
                }
                self.lathe([0.0; 3], 1, &[(0.13, 1.0), (0.15, 1.20), (0.12, 1.34), (0.17, 1.36), (0.0, 1.41)], 14, mul(STEEL, 0.4), 0.0);
                self.tube(&[[0.6, 0.0, 0.0], [0.6, 0.42, 0.0], [0.6, 0.54, 0.06], [0.6, 0.56, 0.18], [0.6, 0.48, 0.28]], 0.085, 1.0, 12, [0.50, 0.51, 0.51], 0.0);
                self.rbox([0.42, 0.0, -0.18], [0.78, 0.05, 0.18], 0.01, [0.50, 0.51, 0.51], 0.0);
            }
            Aerial => {
                self.lathe([0.0; 3], 1, &[(0.10, 0.0), (0.10, 0.02), (0.028, 0.04), (0.022, 4.5)], 8, STEEL, 0.0);
                for (y, w) in [(4.2, 0.5), (3.9, 0.65), (3.6, 0.8), (3.0, 0.45)] {
                    self.bar([-w, y, 0.0], [w, y, 0.0], 0.010, STEEL);
                    self.rbox([-0.03, y - 0.03, -0.03], [0.03, y + 0.03, 0.03], 0.006, DARK, 0.0);
                }
                self.bar([0.0, 3.62, -0.5], [0.0, 3.62, 0.5], 0.010, STEEL);
                for k in 0..5 {
                    self.bar([-0.22 + k as f32 * 0.015, 3.62, -0.45 + k as f32 * 0.22], [0.22 - k as f32 * 0.015, 3.62, -0.45 + k as f32 * 0.22], 0.006, STEEL);
                }
                for k in 0..3 {
                    let (s, c) = (k as f32 / 3.0 * TAU).sin_cos();
                    self.tube(&[[c * 0.02, 2.4, s * 0.02], [c * 0.9, 0.02, s * 0.9]], 0.005, 1.0, 3, STEEL, 0.0);
                }
            }
            Solar => {
                let (n, d) = ([0.0, 0.8779, 0.4788], [0.0, -0.4788, 0.8779]);
                for z in [-1.0, 0.45] {
                    let at = |x: f32, t: f32, o: f32| add([x, 0.85, z], add(mul(d, t * 1.253), mul(n, o)));
                    for (x0, x1) in [(-1.2, -0.41), (-0.395, 0.395), (0.41, 1.2)] {
                        self.quad([at(x0, 0.0, 0.0), at(x1, 0.0, 0.0), at(x1, 1.0, 0.0), at(x0, 1.0, 0.0)], n, [0.50, 0.52, 0.54], 0.0);
                        self.quad([at(x0, 0.0, -0.04), at(x1, 0.0, -0.04), at(x1, 1.0, -0.04), at(x0, 1.0, -0.04)], mul(n, -1.0), [0.55, 0.55, 0.54], 0.0);
                        self.quad([at(x0, 1.0, 0.0), at(x1, 1.0, 0.0), at(x1, 1.0, -0.04), at(x0, 1.0, -0.04)], d, STEEL, 0.0);
                        self.quad([at(x0, 0.0, 0.0), at(x1, 0.0, 0.0), at(x1, 0.0, -0.04), at(x0, 0.0, -0.04)], mul(d, -1.0), STEEL, 0.0);
                        for (x, s) in [(x0, -1.0), (x1, 1.0)] {
                            self.quad([at(x, 0.0, 0.0), at(x, 1.0, 0.0), at(x, 1.0, -0.04), at(x, 0.0, -0.04)], [s, 0.0, 0.0], STEEL, 0.0);
                        }
                        // Cells, with the light joints of the frame between them
                        for i in 0..4 {
                            for j in 0..6 {
                                let (w, h) = ((x1 - x0 - 0.05) / 4.0, 0.955 / 6.0);
                                let (a, b) = (x0 + 0.025 + i as f32 * w, 0.0225 + j as f32 * h);
                                self.quad([at(a + 0.004, b + 0.003, 0.003), at(a + w - 0.004, b + 0.003, 0.003), at(a + w - 0.004, b + h - 0.003, 0.003), at(a + 0.004, b + h - 0.003, 0.003)], n, [0.022, 0.040, 0.095], 0.0);
                            }
                        }
                    }
                    for x in [-1.05, 0.0, 1.05] {
                        self.bar([x, 0.0, z + 0.06], [x, 0.79, z + 0.06], 0.02, STEEL);
                        self.bar([x, 0.0, z + 1.0], [x, 0.27, z + 1.0], 0.02, STEEL);
                        self.bar([x, 0.76, z + 0.06], [x, 0.22, z + 1.04], 0.018, STEEL);
                    }
                }
            }
            StairHut => {
                let wall = [0.50, 0.49, 0.46];
                self.rbox([-1.4, 0.0, -1.6], [1.4, 2.5, 1.6], 0.015, wall, 0.0);
                self.rbox([-1.55, 2.5, -1.75], [1.55, 2.62, 1.75], 0.02, CONCRETE, 0.0);
                self.rbox([-1.50, 2.62, -1.70], [1.50, 2.68, 1.70], 0.01, mul(CONCRETE, 0.8), 0.0);
                self.rbox([-0.54, 0.0, 1.58], [0.54, 2.10, 1.66], 0.012, mul(wall, 0.75), 0.0);
                self.rbox([-0.46, 0.04, 1.60], [0.46, 2.02, 1.672], 0.008, [0.18, 0.24, 0.27], 0.0);
                for k in 0..6 {
                    self.rbox([-0.28, 0.22 + k as f32 * 0.055, 1.668], [0.28, 0.25 + k as f32 * 0.055, 1.682], 0.003, [0.13, 0.17, 0.19], 0.0);
                }
                self.rbox([-0.18, 1.35, 1.668], [0.18, 1.80, 1.678], 0.006, [0.06, 0.08, 0.09], 0.0);
                self.tube(&[[0.36, 0.98, 1.67], [0.36, 0.98, 1.73], [0.24, 0.98, 1.73]], 0.013, 1.0, 6, STEEL, 0.0);
                self.rbox([-0.70, 2.30, 1.60], [0.70, 2.36, 2.05], 0.012, mul(CONCRETE, 0.85), 0.0);
                self.lathe([0.0, 2.20, 1.62], 2, &[(0.09, 0.0), (0.09, 0.04), (0.05, 0.09), (0.0, 0.10)], 14, [1.0, 0.90, 0.70], 1.0);
                self.rbox([-1.42, 1.3, -0.5], [-1.38, 1.9, 0.5], 0.008, [0.32, 0.33, 0.34], 0.0);
                self.tube(&[[1.44, 0.0, -1.2], [1.44, 2.45, -1.2], [1.38, 2.52, -1.2]], 0.045, 1.0, 10, [0.62, 0.61, 0.57], 0.0);
                for y in [0.6, 1.8] {
                    self.ring([1.44, y, -1.2], 0.05, 0.010, 1, 12, 4, STEEL);
                }
            }
            // What is one long gets stretched ahead: there its parts are as thin as they become thick
            Item::DeckPost => {
                self.lathe([0.0; 3], 1, &[(0.34, -2.0), (0.32, 0.17), (0.28, 0.22), (0.0, 0.22)], 20, CONCRETE, 0.0);
                self.rbox([-0.24, 0.21, -0.24], [0.24, 0.25, 0.24], 0.008, GALV, 0.0);
                for (x, z) in [(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)] {
                    self.lathe([x * 0.19, 0.0, z * 0.19], 1, &[(0.028, 0.25), (0.028, 0.285), (0.012, 0.29), (0.012, 0.32), (0.0, 0.32)], 6, STEEL, 0.0);
                    // Stiffeners of the foot
                    self.bar([x * 0.10, 0.52, z * 0.10], [x * 0.20, 0.25, z * 0.20], 0.012, GIRDER);
                }
                self.lathe([0.0; 3], 1, &[(0.155, 0.25), (0.155, 4.80), (0.19, 4.81), (0.19, 4.95), (0.155, 4.96), (0.155, 5.78)], 20, GIRDER, 0.0);
                for (x, z) in [(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)] {
                    self.bar([x * 0.12, 4.88, z * 0.12], [x * 0.42, 5.76, z * 0.42], 0.045, GIRDER);
                }
                self.rbox([-0.5, 5.76, -0.5], [0.5, 5.84, 0.5], 0.012, GIRDER, 0.0);
                // Down pipe with its clamps
                self.tube(&[[0.21, 0.24, 0.0], [0.21, 5.5, 0.0], [0.30, 5.76, 0.0]], 0.035, 1.0, 10, GALV, 0.0);
                for y in [1.4, 3.2] {
                    self.rbox([0.13, y, -0.045], [0.255, y + 0.04, 0.045], 0.006, STEEL, 0.0);
                }
            }
            Item::Edging => {
                for k in 0..2 {
                    let z = 0.5 * k as f32;
                    let t = 0.95 + 0.08 * rnd(k, 71);
                    self.rbox([-0.075, -0.10, z + 0.003], [0.075, 0.13, z + 0.497], 0.014, [-t, 0.0, 0.0], 0.0);
                }
            }
            Item::WheelStop => {
                self.rbox([-0.085, 0.0, 0.0], [0.085, 0.12, 1.0], 0.022, tint(1.0), 0.0);
                for z in [0.10, 0.45, 0.80] {
                    self.rbox([-0.087, 0.035, z], [0.087, 0.095, z + 0.10], 0.004, [0.62, 0.45, 0.05], 0.0);
                }
                for z in [0.04, 0.96] {
                    self.rbox([-0.018, 0.115, z - 0.006], [0.018, 0.126, z + 0.006], 0.003, STEEL, 0.0);
                }
            }
            Item::TrackBay => {
                for k in 0..4 {
                    let z = (k as f32 + 0.5) * 0.25;
                    let t = 0.94 + 0.12 * rnd(k, 61);
                    self.rbox([-1.28 + 0.03 * rnd(k, 62), 0.0, z - 0.05], [1.28 - 0.03 * rnd(k, 63), 0.205, z + 0.05], 0.008, [-t, 0.0, 0.0], 0.0);
                    for x in [-0.75f32, 0.75] {
                        // Base plate, two clips over the foot of the rail, screws
                        self.rbox([x - 0.17, 0.2, z - 0.032], [x + 0.17, 0.217, z + 0.032], 0.003, [0.15, 0.10, 0.075], 0.0);
                        for s in [-1.0f32, 1.0] {
                            self.rbox([x + s * 0.092 - 0.03, 0.215, z - 0.014], [x + s * 0.092 + 0.03, 0.238, z + 0.014], 0.004, [0.10, 0.075, 0.06], 0.0);
                            self.rbox([x + s * 0.13 - 0.018, 0.215, z - 0.0075], [x + s * 0.13 + 0.018, 0.250, z + 0.0075], 0.004, [0.17, 0.13, 0.10], 0.0);
                        }
                    }
                }
            }
            Item::Catenary | Item::CatenaryLow => {
                let y = |t: f32| if it == Item::CatenaryLow { 5.08 } else { 6.03 - 0.72 * 4.0 * t * (1.0 - t) };
                let wire = [0.085, 0.065, 0.055];
                let line: Vec<V> = (0..=16).map(|i| [0.0, y(i as f32 / 16.0), i as f32 / 16.0]).collect();
                self.tube(&line, 0.010, 1.0, 5, wire, 0.0);
                self.tube(&[[0.0, 4.90, 0.0], [0.0, 4.90, 1.0]], 0.009, 1.0, 6, [0.24, 0.13, 0.07], 0.0);
                for k in 0..7 {
                    let t = (k as f32 + 0.5) / 7.0;
                    self.rbox([-0.004, 4.90, t - 0.0001], [0.004, y(t), t + 0.0001], 0.0005, wire, 0.0);
                }
            }
            Item::DeckRail => {
                self.tube(&[[0.0, 1.08, 0.0], [0.0, 1.08, 1.0]], 0.034, 1.0, 12, GALV, 0.0);
                for y in [0.22, 0.38, 0.54, 0.70, 0.86] {
                    self.tube(&[[0.0, y, 0.0], [0.0, y, 1.0]], 0.009, 1.0, 6, STEEL, 0.0);
                }
                for z in [0.0, 0.5] {
                    self.rbox([-0.03, 0.02, z], [0.03, 1.05, z + 0.003], 0.001, GALV, 0.0);
                    self.rbox([-0.06, 0.0, z - 0.012], [0.06, 0.022, z + 0.015], 0.002, GALV, 0.0);
                }
            }
            Item::DeckRibs => {
                for x in [-1.25, 1.15] {
                    self.rbox([x - 0.012, -0.80, 0.0], [x + 0.012, -0.44, 1.0], 0.002, GIRDER, 0.0);
                    self.rbox([x - 0.12, -0.82, 0.0], [x + 0.12, -0.79, 1.0], 0.005, GIRDER, 0.0);
                    for z in [0.0, 0.25, 0.5, 0.75] {
                        self.rbox([x - 0.11, -0.79, z], [x + 0.11, -0.45, z + 0.003], 0.001, GIRDER, 0.0);
                    }
                }
                for z in [0.0, 0.5] {
                    self.rbox([-1.6, -0.62, z + 0.004], [1.52, -0.45, z + 0.008], 0.001, GIRDER, 0.0);
                    self.rbox([-1.6, -0.635, z - 0.012], [1.52, -0.615, z + 0.024], 0.002, GIRDER, 0.0);
                }
                // Conduit and a small light
                self.tube(&[[-0.3, -0.66, 0.0], [-0.3, -0.66, 1.0]], 0.025, 1.0, 8, STEEL, 0.0);
                self.rbox([0.10, -0.55, 0.24], [0.22, -0.47, 0.42], 0.01, WHITE, 0.0);
                self.rbox([0.115, -0.565, 0.25], [0.205, -0.545, 0.41], 0.004, [1.0, 0.93, 0.78], 1.0);
            }
            Item::BridgeBay => {
                for x in [-1.72f32, 1.72] {
                    let s = x.signum();
                    self.rbox([x - 0.07, 0.5, 0.0], [x + 0.07, 3.15, 0.045], 0.01, GALV, 0.0);
                    for (a, b) in [([x, 0.62, 0.03], [x, 3.0, 0.5]), ([x, 3.0, 0.5], [x, 0.62, 1.0])] {
                        self.tube(&[a, b], 0.038, 1.0, 10, GIRDER, 0.0);
                    }
                    // Plates at the nodes
                    self.rbox([x + s * 0.03 - 0.012, 2.84, 0.43], [x + s * 0.03 + 0.012, 3.12, 0.57], 0.003, GIRDER, 0.0);
                    self.rbox([x + s * 0.075 - 0.012, 0.52, 0.0], [x + s * 0.075 + 0.012, 0.82, 0.10], 0.003, GIRDER, 0.0);
                    self.tube(&[[x, 1.8, 0.0], [x, 1.8, 1.0]], 0.024, 1.0, 10, GALV, 0.0);
                }
                self.rbox([-1.75, -0.16, 0.0], [1.75, 0.01, 0.01], 0.002, GIRDER, 0.0);
                self.rbox([-1.75, -0.18, -0.02], [1.75, -0.155, 0.03], 0.004, GIRDER, 0.0);
                self.tube(&[[0.7, -0.20, 0.0], [0.7, -0.20, 1.0]], 0.09, 1.0, 16, GALV, 0.0);
                self.rbox([0.59, -0.31, 0.0], [0.81, -0.09, 0.015], 0.003, STEEL, 0.0);
                self.tube(&[[0.42, -0.21, 0.0], [0.42, -0.21, 1.0]], 0.035, 1.0, 10, STEEL, 0.0);
            }
            Item::Mast => {
                let w = |y: f32| 0.75 - 0.5 * y / 12.6;
                let c = [(1.0f32, 1.0f32), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)];
                for i in 0..9 {
                    let (a, b) = (i as f32 * 1.4, (i + 1) as f32 * 1.4);
                    for j in 0..4 {
                        let (p, q) = (c[j], c[(j + 1) % 4]);
                        let at = |p: (f32, f32), y: f32| [p.0 * w(y), y, p.1 * w(y)];
                        self.bar(at(p, a), at(p, b), 0.05, GALV);
                        self.bar(at(p, a), at(q, b), 0.024, GALV);
                        self.bar(at(p, b), at(q, a), 0.024, GALV);
                        self.bar(at(p, b), at(q, b), 0.028, GALV);
                    }
                }
                // Ladder inside, dishes and drums, pole with rods
                for x in [-0.16, 0.16] {
                    self.bar([x, 0.0, 0.0], [x, 12.6, 0.0], 0.015, STEEL);
                }
                for k in 0..36 {
                    self.bar([-0.16, 0.3 + 0.34 * k as f32, 0.0], [0.16, 0.3 + 0.34 * k as f32, 0.0], 0.01, STEEL);
                }
                for (y, r, s) in [(5.4f32, 0.42f32, 1.0f32), (7.6, 0.34, -1.0), (9.6, 0.28, 1.0)] {
                    self.lathe([0.0, y, s * (w(y) + 0.10)], 2, &if s > 0.0 { [(0.0, 0.0), (r, 0.05), (r, 0.30), (r - 0.03, 0.31), (0.0, 0.34)] } else { [(0.0, -0.34), (r - 0.03, -0.31), (r, -0.30), (r, -0.05), (0.0, 0.0)] }, 20, WHITE, 0.0);
                    self.bar([0.0, y, s * w(y) * 0.9], [0.0, y, s * (w(y) + 0.12)], 0.05, GALV);
                }
                self.lathe([0.0; 3], 1, &[(0.11, 12.0), (0.11, 15.0), (0.08, 15.05), (0.08, 18.0), (0.045, 18.05), (0.045, 20.0), (0.0, 20.0)], 12, GALV, 0.0);
                for (y, x) in [(14.4f32, 0.55f32), (15.8, 0.75), (17.2, 0.9)] {
                    self.bar([-x, y, 0.0], [x, y, 0.0], 0.026, GALV);
                    for e in [-x, x] {
                        self.lathe([e, 0.0, 0.0], 1, &[(0.0, y - 0.5), (0.032, y - 0.49), (0.032, y + 0.68), (0.0, y + 0.70)], 10, WHITE, 0.0);
                    }
                }
            }
        }
    }
}

/// Meshes of all kinds, and the first vertex of each: the indices of a kind count from there.
pub fn close() -> (ItemMeshes, Vec<i32>) {
    let (mut m, mut bases) = (ItemMeshes::default(), Vec::new());
    for &it in Item::ALL {
        let mut s = Shape::default();
        s.build(it);
        debug_assert!(s.v.len() / 10 <= u16::MAX as usize);
        bases.push((m.verts.len() / 10) as i32);
        m.parts.push((m.indices.len() as i32, s.i.len() as i32));
        m.verts.extend(s.v);
        m.indices.extend(s.i);
    }
    (m, bases)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn close_shapes_match_the_plain_ones() {
        let (m, bases) = close();
        let plain = ItemMeshes::all();
        println!("CLOSE {} verts, {} triangles", m.verts.len() / 10, m.indices.len() / 3);
        for (k, &it) in Item::ALL.iter().enumerate() {
            let size = |v: &[f32], i: &[u16], base: usize| {
                let mut b = [[f32::MAX; 3], [f32::MIN; 3]];
                for &q in i {
                    for a in 0..3 {
                        let x = v[(base + q as usize) * 10 + a];
                        assert!(x.is_finite());
                        b[0][a] = b[0][a].min(x);
                        b[1][a] = b[1][a].max(x);
                    }
                }
                b
            };
            let part = |m: &ItemMeshes| m.indices[m.parts[k].0 as usize..(m.parts[k].0 + m.parts[k].1) as usize].to_vec();
            let (a, b) = (size(&m.verts, &part(&m), bases[k] as usize), size(&plain.verts, &part(&plain), 0));
            println!("{it:?} {} triangles, {} before", part(&m).len() / 3, part(&plain).len() / 3);
            for s in 0..2 {
                for x in [0, 2] {
                    assert!((a[s][x] - b[s][x]).abs() < 0.34, "{it:?}: {a:?} against {b:?}");
                }
            }
            assert!((a[1][1] - b[1][1]).abs() < 0.32, "{it:?}: height {} against {}", a[1][1], b[1][1]);
            for t in part(&m).chunks(3) {
                let g = |q: u16, o: usize| -> V { [0, 1, 2].map(|j| m.verts[(bases[k] as usize + q as usize) * 10 + o + j]) };
                for &q in t {
                    let n = g(q, 3);
                    assert!((dot(n, n) - 1.0).abs() < 0.02, "{it:?}: normal {n:?}");
                }
            }
            if let Ok(dir) = std::env::var("MESH_DUMP") {
                let bytes: Vec<u8> = part(&m).iter().flat_map(|&q| m.verts[(bases[k] as usize + q as usize) * 10..][..10].iter().flat_map(|f| f.to_le_bytes())).collect();
                std::fs::write(format!("{dir}/i{k}.bin"), bytes).unwrap();
            }
        }
    }
}
