//! What stands on the quays of a town by the sea, built in detail: hotels, gates, sheds, parked cars and lorries,
//! palms, lamps, a tanker, yachts, the aquarium, a carousel, stalls and parasols. The plain ones are in `seaside`.
//! Everything takes the frame of the quay: `r` to the right, `y` over the deck, `f` out to sea.

use crate::alley::{BOARDS, FLAT, OFFICE, SHOP};
use crate::landmarks::LmBuilder;
use crate::math::DVec3;
use crate::monuments::{gable, lathe, mul, sheet, Face};
use crate::noise::hash3a;
use crate::works::{hull, rail, ship_house, tube, turned, windows};

type Rgb = [f32; 3];

const TAU: f64 = std::f64::consts::TAU;
const PI: f64 = std::f64::consts::PI;
const NONE: (f64, f64) = (0.0, 0.0);
const WHITE: Rgb = [0.72, 0.72, 0.70];
const STEEL: Rgb = [0.33, 0.34, 0.35];
const DARK: Rgb = [0.045, 0.045, 0.05];
const GLASS: Rgb = [0.10, 0.19, 0.27];
const TYRE: Rgb = [0.028, 0.028, 0.030];
const LAMP: Rgb = [1.0, 0.90, 0.70];
const TIMBER: Rgb = [0.33, 0.235, 0.15];

/// Side of a block: 0 right, 1 towards the sea, 2 left, 3 towards the land.
fn side_of(c: (f64, f64), half: (f64, f64), k: usize) -> Face { Face::of(c, half, [1, 0, 3, 2][k & 3]) }

fn luck(k: i32, seed: i32) -> f64 { hash3a(k, seed, 71, 3307) }

fn wheel(b: &mut LmBuilder, x: f64, f: f64, r: f64, half: f64) {
    tube(b, [x - half, r, f], [x + half, r, f], r, 16, TYRE, 0.0);
    for s in [-1.0, 1.0] {
        let g = Face { x: x + s * half, z: f, nx: s, nz: 0.0 };
        let n = g.out(b);
        for (q, col, d) in [(r, TYRE, 0.0), (r * 0.62, [0.45, 0.46, 0.47], 0.01), (r * 0.2, STEEL, 0.02)] {
            let p: Vec<DVec3> = (0..12).map(|k| { let (s, c) = (k as f64 / 12.0 * TAU).sin_cos(); g.pt(b, q * c, r + q * s, d) }).collect();
            for k in (1..11).step_by(2) { sheet(b, [p[0], p[k], p[k + 1], p[(k + 2).min(11)]], n, col, 0.0); }
        }
    }
}

/// Sheet over a grid of points; normals run on from one patch to the next.
fn skin(b: &mut LmBuilder, us: &[f64], vs: &[f64], at: &dyn Fn(f64, f64) -> [f64; 3], out: &dyn Fn(f64, f64) -> [f64; 3], col: Rgb, mark: f32) {
    for u in us.windows(2) {
        for v in vs.windows(2) {
            let q = [(u[0], v[0]), (u[1], v[0]), (u[1], v[1]), (u[0], v[1])].map(|c| { let p = at(c.0, c.1); b.pt(p[0], p[1], p[2]) });
            let o = out(0.5 * (u[0] + u[1]), 0.5 * (v[0] + v[1]));
            let o = b.right.scale(o[0]).add(b.up.scale(o[1])).add(b.fwd.scale(o[2]));
            sheet(b, q, o, col, mark);
        }
    }
}

/// Parked nose out to sea.
pub(crate) fn car(b: &mut LmBuilder, r: f64, f: f64, col: Rgb) {
    let col = mul(col, 0.62);
    let estate = luck((r * 7.0) as i32, (f * 3.0) as i32) < 0.4;
    turned(b, [r, 0.0, f], 0.0, 0.0, |b| {
        let zs = [-2.15, -2.05, -1.72, -1.32, -0.92, -0.3, 0.35, 0.92, 1.32, 1.72, 2.02, 2.15];
        let top = |z: f64| if z > 0.8 { 0.95 - 0.16 * ((z - 0.8) / 1.35).powf(1.6) } else { 0.95 - 0.03 * ((0.8 - z) / 2.95).powi(2) };
        let wide = |z: f64| 0.89 - 0.12 * (z.abs() / 2.15).powi(6);
        let sill = |z: f64| if (z.abs() - 1.32).abs() < 0.05 { 0.70 } else if (z.abs() - 1.32).abs() < 0.42 { 0.42 } else { 0.26 };
        for m in [-1.0, 1.0] {
            let at = |z: f64, v: f64| { let y = sill(z) + (top(z) - sill(z)) * v; [m * wide(z) * (1.0 - 0.07 * (2.0 * v - 1.1).powi(2)), y, z] };
            skin(b, &zs, &[0.0, 0.4, 0.75, 1.0], &at, &|_, _| [m, 0.1, 0.0], col, 0.0);
            for z in [-1.32, 1.32] { b.add_box(m * 0.82 - 0.05, m * 0.82 + 0.02, 0.2, 0.72, z - 0.42, z + 0.42, DARK, 0.0); wheel(b, m * 0.77, z, 0.32, 0.11); }
            b.add_box(m * 0.98 - 0.09, m * 0.98 + 0.09, 0.93, 1.05, 0.62, 0.72, col, 0.0);
            for z in [-0.92, 0.0, 0.8] { b.add_box(m * 0.882 - 0.006, m * 0.882 + 0.006, 0.42, 0.9, z - 0.008, z + 0.008, DARK, 0.0); }
        }
        // Bonnet, boot, front and back
        skin(b, &zs, &[-1.0, -0.5, 0.0, 0.5, 1.0], &|z, u| [u * wide(z) * 0.944, top(z) + 0.035 * (1.0 - u * u), z], &|_, _| [0.0, 1.0, 0.0], col, 0.0);
        for (z, s) in [(-2.15, -1.0), (2.15, 1.0)] {
            skin(b, &[-1.0, 0.0, 1.0], &[0.0, 0.5, 1.0], &|u, v| [u * wide(z) * 0.93, 0.26 + (top(z) - 0.26) * v, z + s * 0.05 * (1.0 - u * u)], &|_, _| [0.0, 0.0, s], col, 0.0);
            b.add_box(-0.5, 0.5, 0.36, 0.52, z + s * 0.03 - 0.03, z + s * 0.05 + 0.03, DARK, 0.0);
            for m in [-0.62, 0.62] { b.add_box(m - 0.16, m + 0.16, 0.60, 0.72, z - 0.03, z + 0.03 + s * 0.02, if s > 0.0 { [0.80, 0.82, 0.84] } else { [0.45, 0.03, 0.02] }, 0.0); }
        }
        // Cabin: glass all round under a painted roof
        let back = if estate { -2.0 } else { -1.45 };
        let ring = |t: f64, u: f64| -> [f64; 3] {
            let (z0, z1, w) = (back + (if estate { 0.22 } else { 0.62 }) * t, 0.98 - 0.72 * t, 0.83 - 0.20 * t);
            let y = 0.93 + 0.47 * t;
            match u as i32 { 0 => [-w, y, z1], 1 => [w, y, z1], 2 => [w, y, z0], 3 => [-w, y, z0], _ => [-w, y, z1] }
        };
        for k in 0..4 {
            let k = k as f64;
            let o = [[0.0, 0.3, 1.0], [1.0, 0.2, 0.0], [0.0, 0.3, -1.0], [-1.0, 0.2, 0.0]][k as usize];
            skin(b, &[k, k + 1.0], &[0.0, 1.0], &|u, t| ring(t, u), &|_, _| o, [0.055, 0.075, 0.09], 0.0);
            let (p, q) = (ring(0.0, k), ring(1.0, k));
            b.add_strut(p, q, 0.035, col, 0.0);
        }
        let (p, q) = (ring(1.0, 0.0), ring(1.0, 2.0));
        skin(b, &[p[2], 0.5 * (p[2] + q[2]), q[2]], &[-1.0, -0.5, 0.0, 0.5, 1.0], &|z, u| [u * 0.66, 1.40 + 0.06 * (1.0 - u * u), z], &|_, _| [0.0, 1.0, 0.0], col, 0.0);
        for m in [-0.82, 0.82] { b.add_strut([m, 0.94, -0.15], [m * 0.76, 1.40, -0.15], 0.03, DARK, 0.0); }
    });
}

/// Box lorry or tanker, nose out to sea.
pub(crate) fn lorry(b: &mut LmBuilder, r: f64, f: f64, col: Rgb, tank: bool) {
    let col = mul(col, 0.62);
    turned(b, [r, 0.0, f], 0.0, 0.0, |b| {
        // Cab with raked screen
        let side = [[3.55, 0.55], [5.60, 0.55], [5.68, 1.55], [5.35, 2.80], [4.9, 2.98], [3.55, 2.98]];
        for m in [-1.0, 1.0] {
            let p: Vec<DVec3> = side.iter().map(|q| b.pt(m * 1.2, q[1], q[0])).collect();
            let n = b.right.scale(m);
            sheet(b, [p[0], p[1], p[2], p[5]], n, col, 0.0);
            sheet(b, [p[5], p[2], p[3], p[4]], n, col, 0.0);
            b.add_box(m * 1.215 - 0.01, m * 1.215 + 0.01, 1.62, 2.5, 4.05, 5.15, [0.055, 0.075, 0.09], 0.0);
            b.add_box(m * 1.5 - 0.1, m * 1.5 + 0.1, 1.7, 2.4, 5.35, 5.45, DARK, 0.0);
            b.add_strut([m * 1.2, 2.4, 5.3], [m * 1.5, 2.3, 5.4], 0.03, DARK, 0.0);
            b.add_box(m * 0.9 - 0.18, m * 0.9 + 0.18, 0.72, 0.95, 5.60, 5.68, [0.80, 0.82, 0.84], 0.0);
            b.add_box(m * 1.1 - 0.12, m * 1.1 + 0.12, 0.55, 0.9, 4.0, 4.3, DARK, 0.0);
        }
        for w in side.windows(2) {
            let q = [b.pt(-1.2, w[0][1], w[0][0]), b.pt(1.2, w[0][1], w[0][0]), b.pt(1.2, w[1][1], w[1][0]), b.pt(-1.2, w[1][1], w[1][0])];
            let out = b.up.scale(w[0][0] - w[1][0]).add(b.fwd.scale(w[1][1] - w[0][1]));
            let screen = w[0][1] == 1.55;
            sheet(b, q, out, if screen { [0.055, 0.075, 0.09] } else { col }, 0.0);
        }
        b.add_box(-0.9, 0.9, 0.95, 1.4, 5.62, 5.69, DARK, 0.0);
        b.add_box(-1.22, 1.22, 0.42, 0.72, 5.5, 5.78, DARK, 0.0);
        // Frame, wheels, guards
        for m in [-0.45, 0.45] { b.add_box(m - 0.07, m + 0.07, 0.72, 1.0, -5.9, 3.6, STEEL, 0.0); }
        for z in [-4.6, -3.45, 4.5] { for m in [-1.0, 1.0] { wheel(b, m * 1.02, z, 0.5, 0.17); } }
        for m in [-1.0, 1.0] { b.add_box(m * 1.02 - 0.2, m * 1.02 + 0.2, 1.05, 1.1, -5.2, -2.85, DARK, 0.0); for y in [0.6, 0.85] { b.add_box(m * 1.17 - 0.02, m * 1.17 + 0.02, y, y + 0.1, -2.6, 3.0, STEEL, 0.0); } }
        b.add_box(-1.2, 1.2, 0.55, 0.7, -6.05, -5.95, STEEL, 0.0);
        for m in [-0.95, 0.95] { b.add_box(m - 0.18, m + 0.18, 0.78, 0.92, -6.08, -5.98, [0.45, 0.03, 0.02], 0.0); }
        if tank {
            let n = 20;
            for (z0, z1, k0, k1) in [(-5.85, -5.6, 0.75, 1.0), (-5.6, 2.8, 1.0, 1.0), (2.8, 3.1, 1.0, 0.75)] {
                skin(b, &(0..=n).map(|i| i as f64 / n as f64 * TAU).collect::<Vec<_>>(), &[0.0, 1.0], &|a, t| { let k = k0 + (k1 - k0) * t; [1.18 * k * a.cos(), 2.12 + 0.98 * k * a.sin(), z0 + (z1 - z0) * t] }, &|a, _| [a.cos(), a.sin(), 0.0], [0.62, 0.63, 0.63], 0.0);
            }
            for (z, s) in [(-5.85, -1.0), (3.1, 1.0)] { skin(b, &(0..=n).map(|i| i as f64 / n as f64 * TAU).collect::<Vec<_>>(), &[0.001, 0.75], &|a, t| [1.18 * t * a.cos(), 2.12 + 0.98 * t * a.sin(), z], &|_, _| [0.0, 0.0, s], [0.62, 0.63, 0.63], 0.0); }
            for z in [-4.2, -1.4, 1.4] { lathe(b, (0.0, z), &[(3.05, 0.35), (3.25, 0.35), (3.27, 0.02)], 12, NONE, STEEL, 0.0); }
            b.add_box(-0.3, 0.3, 3.10, 3.14, -5.4, 2.6, STEEL, 0.0);
        } else {
            let body = if col[0] > 0.5 && col[2] > 0.5 { [0.10, 0.27, 0.46] } else { WHITE };
            b.add_box(-1.22, 1.22, 1.05, 3.72, -6.0, 3.3, body, 0.0);
            let edge = mul(body, 0.75);
            for m in [-1.23, 1.23] {
                for y in [1.05, 3.62] { b.add_box(m - 0.02, m + 0.02, y, y + 0.1, -6.0, 3.3, edge, 0.0); }
                for i in 0..=8 { let z = -6.0 + 9.24 * i as f64 / 8.0; b.add_box(m - 0.015, m + 0.015, 1.1, 3.7, z, z + 0.06, edge, 0.0); }
            }
            for x in [-1.1, -0.35, -0.03, 0.29, 1.04] { b.add_box(x, x + 0.06, 1.1, 3.65, -6.05, -6.0, STEEL, 0.0); }
        }
    });
}

pub(crate) fn lamp(b: &mut LmBuilder, r: f64, f: f64) {
    lathe(b, (r, f), &[(0.0, 0.17), (0.12, 0.17), (0.16, 0.11), (0.9, 0.09), (0.95, 0.06), (4.1, 0.045), (4.12, 0.10), (4.18, 0.10)], 10, NONE, [0.07, 0.085, 0.085], 0.0);
    lathe(b, (r, f), &[(4.18, 0.13), (4.6, 0.19)], 10, NONE, LAMP, 1.0);
    lathe(b, (r, f), &[(4.6, 0.26), (4.64, 0.26), (4.82, 0.08), (4.95, 0.02)], 10, NONE, [0.07, 0.085, 0.085], 0.0);
}

/// Tall mast with a ring of flood lights.
pub(crate) fn mast(b: &mut LmBuilder, r: f64, f: f64, h: f64) {
    lathe(b, (r, f), &[(0.0, 0.5), (0.4, 0.5), (0.42, 0.26), (h, 0.13)], 12, NONE, [0.48, 0.49, 0.49], 0.0);
    lathe(b, (r, f), &[(h - 0.2, 0.2), (h - 0.15, 1.2), (h, 1.2), (h + 0.05, 0.2)], 14, NONE, STEEL, 0.0);
    for k in 0..6 { let (s, c) = (k as f64 / 6.0 * TAU).sin_cos(); b.add_box(r + c * 1.1 - 0.3, r + c * 1.1 + 0.3, h - 0.55, h - 0.18, f + s * 1.1 - 0.3, f + s * 1.1 + 0.3, LAMP, 1.0); }
}

pub(crate) fn palm(b: &mut LmBuilder, r: f64, f: f64, y: f64, h: f64, turn: f64) {
    let own = (turn * 1000.0) as i32;
    let (ls, lc) = turn.sin_cos();
    let at = |t: f64| [r + lc * 0.9 * t.powf(1.7), y - 0.3 + (h + 0.3) * t, f + ls * 0.9 * t.powf(1.7)];
    // Trunk, ringed by the scars of old leaves
    for i in 0..12 {
        let (t0, t1) = (i as f64 / 12.0, (i + 1) as f64 / 12.0);
        let w = 0.15 + 0.13 * (-t0 * 9.0).exp();
        tube(b, at(t0), at(t1), w, 9, if i % 2 == 0 { [0.27, 0.225, 0.17] } else { [0.235, 0.19, 0.14] }, 0.0);
    }
    let top = at(1.0);
    for k in 0..5 { let (s, c) = (k as f64 * 1.257).sin_cos(); b.add_box(top[0] + c * 0.24 - 0.10, top[0] + c * 0.24 + 0.10, top[1] - 0.28, top[1] - 0.06, top[2] + s * 0.24 - 0.10, top[2] + s * 0.24 + 0.10, [0.20, 0.155, 0.05], 0.0); }
    for k in 0..19 {
        let age = k as f64 / 18.0;
        let a = k as f64 * 2.399 + turn;
        let (s, c) = a.sin_cos();
        let l = 2.9 + 0.9 * luck(k, own);
        let mut tilt = 1.30 - 1.55 * age;
        let green = [0.075 + 0.05 * age as f32, 0.165 - 0.02 * age as f32, 0.032];
        let mut p = top;
        const N: usize = 6;
        for j in 0..N {
            let q = [p[0] + c * tilt.cos() * l / N as f64, p[1] + tilt.sin() * l / N as f64, p[2] + s * tilt.cos() * l / N as f64];
            b.add_strut(p, q, 0.022, [0.20, 0.20, 0.07], 0.0);
            // Leaflets hang on both sides of the rib
            let u = (j as f64 + 0.5) / N as f64;
            let w = 0.75 * (PI * (0.12 + 0.86 * u)).sin().powf(0.6);
            for m in [-1.0, 1.0] {
                for e in 0..2 {
                    let t = e as f64 * 0.5;
                    let g = |t: f64| [0, 1, 2].map(|i| p[i] + (q[i] - p[i]) * t);
                    let (g0, g1) = (g(t), g(t + 0.36));
                    let tip = [g1[0] - s * m * w + c * 0.22, g1[1] - 0.55 * w, g1[2] + c * m * w + s * 0.22];
                    let v = [b.pt(g0[0], g0[1], g0[2]), b.pt(g1[0], g1[1], g1[2]), b.pt(tip[0], tip[1], tip[2])];
                    let up = b.up;
                    for o in [up, up.neg()] { sheet(b, [v[0], v[1], v[2], v[2]], o, green, 0.0); }
                }
            }
            p = q;
            tilt = (tilt - 0.20 - 0.10 * luck(k + 40, own)).max(-1.4);
        }
    }
}

/// Offices: storeys of framed windows with rooms behind them, a door on the side of the land.
pub(crate) fn offices(b: &mut LmBuilder, r: (f64, f64), f: (f64, f64), n: usize, wall: Rgb) {
    let wall = mul(wall, 0.66);
    let (c, half) = ((0.5 * (r.0 + r.1), 0.5 * (f.0 + f.1)), (0.5 * (r.1 - r.0), 0.5 * (f.1 - f.0)));
    let top = 3.4 * n as f64 + 0.9;
    b.add_box(r.0, r.1, 0.0, top, f.0, f.1, wall, 0.0);
    b.add_box(r.0 - 0.12, r.1 + 0.12, top, top + 0.14, f.0 - 0.12, f.1 + 0.12, STEEL, 0.0);
    b.add_box(r.0 - 0.05, r.1 + 0.05, 0.0, 0.5, f.0 - 0.05, f.1 + 0.05, [0.25, 0.25, 0.24], 0.0);
    for k in 0..4 {
        let g = side_of(c, half, k);
        let w = if k % 2 == 0 { half.1 } else { half.0 };
        for i in 0..n {
            let y = 3.4 * i as f64 + 0.1;
            if i == 0 && k == 3 { windows(b, g, (-w + 0.8, -1.8), (y + 0.9, y + 2.8), y, (w * 0.5) as i32, OFFICE, k as i32); windows(b, g, (1.8, w - 0.8), (y + 0.9, y + 2.8), y, (w * 0.5) as i32, OFFICE, 9); continue }
            windows(b, g, (-w + 0.8, w - 0.8), (y + 0.9, y + 2.8), y, (w * 1.1) as i32, OFFICE, (i * 5 + k) as i32);
        }
    }
    let g = side_of(c, half, 3);
    windows(b, g, (-1.4, 1.4), (0.1, 2.6), 0.0, 2, SHOP, 21);
    g.slab(b, (-2.2, 2.2), (2.85, 3.05), (0.0, 1.9), STEEL, 0.0);
    for x in [-2.0, 2.0] { g.strut(b, [x, 0.0, 1.7], [x, 2.9, 1.7], 0.05, STEEL); }
    b.add_box(c.0 - 2.0, c.0 + 2.0, top, top + 1.5, c.1 - 1.4, c.1 + 1.4, STEEL, BOARDS);
    for i in 0..3 { let x = r.0 + 1.6 + 2.2 * i as f64; b.add_box(x, x + 1.3, top, top + 1.0, f.1 - 2.6, f.1 - 1.4, [0.52, 0.53, 0.52], 0.0); lathe(b, (x + 0.65, f.1 - 2.0), &[(top + 1.0, 0.45), (top + 1.06, 0.45), (top + 1.07, 0.02)], 14, NONE, DARK, 0.0); }
}

/// Transit shed with roller doors, a canopy over the bays and light panels in the roof.
pub(crate) fn transit_shed(b: &mut LmBuilder, r: (f64, f64), f: (f64, f64), h: f64, wall: Rgb, roof: Rgb, doors: i32) {
    let (wall, roof) = (mul(wall, 0.62), mul(roof, 0.55));
    let (c, half) = ((0.5 * (r.0 + r.1), 0.5 * (f.0 + f.1)), (0.5 * (r.1 - r.0), 0.5 * (f.1 - f.0)));
    b.add_box(r.0 - 0.08, r.1 + 0.08, 0.0, 1.1, f.0 - 0.08, f.1 + 0.08, [0.36, 0.355, 0.34], 0.0);
    b.add_box(r.0, r.1, 0.0, h, f.0, f.1, wall, BOARDS);
    gable(b, Face { x: c.0, z: c.1, nx: 1.0, nz: 0.0 }, half.1, (-half.0, half.0), (h, h + 3.0), 0.5, roof, wall, BOARDS);
    let w = 2.0 * half.0 / doors as f64;
    for (k, s) in [(1usize, 1.0), (3, -1.0)] {
        let g = side_of(c, half, k);
        for i in 0..doors {
            let a = -half.0 + w * (i as f64 + 0.5);
            let q = w * 0.27;
            // Slats, frame, bumpers, number light
            let open = luck(i, k as i32 + r.0 as i32) < 0.35;
            g.slab(b, (a - q, a + q), (0.0, h * 0.56), (0.0, 0.05), if open { [0.02, 0.02, 0.022] } else { [0.34, 0.37, 0.39] }, if open { 0.0 } else { BOARDS });
            if !open { for j in 0..9 { let y = h * 0.56 * j as f64 / 9.0; g.slab(b, (a - q, a + q), (y, y + 0.05), (0.05, 0.08), [0.24, 0.26, 0.28], 0.0); } } else { g.slab(b, (a - q, a + q), (h * 0.47, h * 0.56), (0.05, 0.12), [0.34, 0.37, 0.39], BOARDS); }
            for e in [a - q - 0.15, a + q + 0.15] { g.slab(b, (e - 0.15, e + 0.15), (0.0, h * 0.58), (0.0, 0.16), [0.55, 0.38, 0.05], 0.0); }
            g.slab(b, (a - q - 0.3, a + q + 0.3), (h * 0.56, h * 0.60), (0.0, 0.20), STEEL, 0.0);
            g.slab(b, (a - 0.35, a + 0.35), (h * 0.70, h * 0.73), (0.0, 0.5), STEEL, 0.0);
            g.slab(b, (a - 0.3, a + 0.3), (h * 0.69, h * 0.70), (0.1, 0.45), LAMP, 1.0);
            let e = a + w * 0.5 - 0.1;
            if i + 1 < doors { g.slab(b, (e, e + 0.2), (0.0, h), (0.0, 0.12), mul(wall, 0.8), 0.0); }
        }
        g.slab(b, (-half.0, half.0), (h * 0.62, h * 0.65), (0.0, 2.4), mul(roof, 0.9), 0.0);
        for i in 0..=doors { let a = -half.0 + w * i as f64; g.strut(b, [a, h * 0.63, 2.3], [a, h * 0.85, 0.0], 0.05, STEEL); }
        // Gutter and down pipes
        g.slab(b, (-half.0 - 0.4, half.0 + 0.4), (h - 0.1, h + 0.12), (0.45, 0.65), STEEL, 0.0);
        let _ = s;
    }
    for i in 0..5 {
        let x = r.0 + 5.0 + (2.0 * half.0 - 10.0) * i as f64 / 4.0;
        lathe(b, (x, c.1), &[(h + 2.7, 0.55), (h + 3.7, 0.55), (h + 3.75, 0.8), (h + 4.0, 0.75), (h + 4.2, 0.02)], 12, NONE, STEEL, 0.0);
    }
}

/// Way into a works: a roof on round columns, booths, barriers.
pub(crate) fn gate(b: &mut LmBuilder, paint: Rgb) {
    let paint = mul(paint, 0.6);
    for s in [-1.0, 1.0] {
        for f in [5.8, 8.8] { lathe(b, (s * 9.0, f), &[(0.0, 0.5), (0.5, 0.5), (0.52, 0.28), (6.2, 0.28), (6.4, 0.42)], 14, NONE, WHITE, 0.0); }
        let (c, h) = (11.8 * s, 3.0);
        b.add_box(c - 1.5, c + 1.5, 0.0, 1.0, 5.0, 9.0, [0.42, 0.42, 0.40], 0.0);
        b.add_box(c - 1.4, c + 1.4, 1.0, h, 5.1, 8.9, [0.12, 0.13, 0.14], 0.0);
        for k in 0..4 { let q = if k % 2 == 0 { 1.8 } else { 1.3 }; windows(b, side_of((c, 7.0), (1.4, 1.9), k), (-q, q), (1.05, 2.4), 0.0, 2, OFFICE, 40 + k as i32); }
        b.add_box(c - 1.7, c + 1.7, h - 0.25, h, 4.8, 9.2, WHITE, 0.0);
        // Barrier
        b.add_box(s * 8.0 - 0.25, s * 8.0 + 0.25, 0.0, 1.1, 5.6, 6.1, [0.55, 0.38, 0.05], 0.0);
        for i in 0..8 {
            let (a, e) = (0.86 * i as f64, 0.86 * (i + 1) as f64);
            let lift = |d: f64| [s * (8.0 - d * 0.30), 1.0 + d * 0.954, 5.85];
            b.add_strut(lift(a), lift(e), 0.05, if i % 2 == 0 { [0.52, 0.06, 0.045] } else { WHITE }, 0.0);
        }
        b.add_box(s * 5.4 - 0.35, s * 5.4 + 0.35, 0.0, 0.22, 3.0, 12.0, [0.50, 0.50, 0.48], 0.0);
    }
    b.add_box(-14.0, 14.0, 6.4, 7.2, 4.6, 10.0, WHITE, 0.0);
    b.add_box(-14.1, 14.1, 6.55, 7.05, 4.5, 10.1, paint, 0.0);
    b.add_box(-14.0, 14.0, 7.2, 7.32, 4.8, 9.8, STEEL, 0.0);
    for i in 0..6 { let r = -12.0 + 4.8 * i as f64; b.add_box(r - 0.6, r + 0.6, 6.34, 6.41, 7.0, 7.3, LAMP, 1.0); }
    for i in 0..4 { let r = -6.0 + 4.0 * i as f64; b.add_box(r - 1.2, r + 1.2, 6.62, 6.98, 4.46, 4.52, [0.80, 0.86, 0.90], 0.55); }
}

/// Hotel: rooms behind balconies on the side of the sea and of the land, a glazed ground floor.
pub(crate) fn hotel(b: &mut LmBuilder, r: (f64, f64), f: (f64, f64), n: usize, wall: Rgb, lobby: bool, own: i32) {
    let wall = mul(wall, 0.74);
    let (h, base) = (3.3, 4.6);
    let (c, half) = ((0.5 * (r.0 + r.1), 0.5 * (f.0 + f.1)), (0.5 * (r.1 - r.0), 0.5 * (f.1 - f.0)));
    let top = base + h * (n as f64 - 1.0);
    let accent = [[0.10, 0.27, 0.34], [0.42, 0.20, 0.12], [0.36, 0.30, 0.20], [0.14, 0.26, 0.20]][own as usize & 3];
    // Core and end walls
    b.add_box(r.0 + 0.4, r.1 - 0.4, base, top, f.0 + 1.5, f.1 - 1.5, wall, 0.0);
    b.add_box(r.0 + 1.0, r.1 - 1.0, 0.0, base, f.0 + 1.6, f.1 - 1.6, [0.20, 0.18, 0.16], 0.0);
    for x in [r.0, r.1 - 0.45] { b.add_box(x, x + 0.45, 0.0, top + 1.1, f.0, f.1, wall, 0.0); }
    for (k, s) in [(0usize, 1.0), (2, -1.0)] {
        // A strip of glass for the stairs in each end wall
        let g = side_of(c, half, k);
        let _ = s;
        for i in 0..n { let y = if i == 0 { 1.0 } else { base + h * (i as f64 - 1.0) + 0.5 }; g.slab(b, (-0.8, 0.8), (y, y + h - 0.7), (0.0, 0.03), GLASS, if luck(i as i32, own + k as i32) < 0.5 { 0.14 } else { 0.0 }); g.slab(b, (-0.95, 0.95), (y + h - 0.7, y + h - 0.55), (0.0, 0.10), wall, 0.0); }
    }
    let bays = (2.0 * half.0 / 4.1).round() as i32;
    let w = (2.0 * half.0 - 0.9) / bays as f64;
    for (k, side) in [(1usize, 0), (3, 1)] {
        let g = side_of(c, half, k);
        for i in 0..n - 1 {
            let y = base + h * i as f64;
            // Balcony: slab with a lip, partitions, rail
            g.slab(b, (-half.0, half.0), (y - 0.24, y), (-1.5, 0.35), wall, 0.0);
            for z in [1.0, 0.62, 0.30] { g.slab(b, (-half.0 + 0.4, half.0 - 0.4), (y + z, y + z + if z == 1.0 { 0.06 } else { 0.03 }), (0.24, if z == 1.0 { 0.32 } else { 0.27 }), if z == 1.0 { TIMBER } else { [0.55, 0.56, 0.55] }, 0.0); }
            for j in 0..bays {
                let (a0, a1) = (-half.0 + 0.45 + w * j as f64, -half.0 + 0.45 + w * (j + 1) as f64);
                let q = j + i as i32 * 32 + side * 1024;
                let (l, e) = (g.pt(b, a0 + 0.55, y, -1.46), g.pt(b, a1 - 0.55, y, -1.46));
                let out = g.out(b);
                b.add_pane(l, e, out, (0.12, 0.88), (0.0, 2.55), w.min(7.9), luck(q, own), FLAT);
                for x in [a0 + 0.55, 0.5 * (a0 + a1), a1 - 0.55] { g.slab(b, (x - 0.035, x + 0.035), (y, y + 2.6), (-1.5, -1.40), DARK, 0.0); }
                g.slab(b, (a0 + 0.5, a1 - 0.5), (y + 2.53, y + 2.62), (-1.5, -1.40), DARK, 0.0);
                if j > 0 { g.slab(b, (a0 - 0.08, a0 + 0.08), (y, y + h - 0.24), (-1.5, 0.12), if (j / 2 + i as i32 / 3) % 4 == 0 { accent } else { wall }, 0.0); }
                g.slab(b, (0.5 * (a0 + a1) - 0.02, 0.5 * (a0 + a1) + 0.02), (y, y + 1.0), (0.24, 0.28), [0.55, 0.56, 0.55], 0.0);
                // A towel over the rail, a table and two chairs
                if luck(q, own + 1) < 0.16 { g.slab(b, (a0 + 0.7, a0 + 1.4), (y + 0.35, y + 1.07), (0.32, 0.34), [[0.62, 0.62, 0.58], [0.10, 0.30, 0.44], [0.55, 0.30, 0.08]][(luck(q, own + 2) * 3.0) as usize % 3], 0.0); }
                if luck(q, own + 3) < 0.5 {
                    g.slab(b, (a1 - 1.3, a1 - 0.8), (y + 0.66, y + 0.70), (-0.75, -0.25), WHITE, 0.0);
                    g.slab(b, (a1 - 1.08, a1 - 1.02), (y, y + 0.66), (-0.53, -0.47), WHITE, 0.0);
                    g.slab(b, (a1 - 2.0, a1 - 1.55), (y + 0.40, y + 0.45), (-0.75, -0.30), TIMBER, 0.0);
                    g.slab(b, (a1 - 2.04, a1 - 1.99), (y, y + 0.90), (-0.75, -0.30), TIMBER, 0.0);
                }
            }
        }
        g.slab(b, (-half.0, half.0), (top - 0.24, top), (-1.5, 0.35), wall, 0.0);
        // Ground floor: tall panes between round columns
        for j in 0..bays {
            let (a0, a1) = (-half.0 + 0.45 + w * j as f64, -half.0 + 0.45 + w * (j + 1) as f64);
            let (l, e) = (g.pt(b, a0 + 0.1, 0.1, -1.56), g.pt(b, a1 - 0.1, 0.1, -1.56));
            let out = g.out(b);
            b.add_pane(l, e, out, (0.0, 1.0), (0.0, 3.6), w.min(7.9), luck(j + 90, own + side), if j % 4 == 1 { crate::alley::BAR } else { SHOP });
            g.slab(b, (a0 - 0.05, a0 + 0.05), (0.0, 3.8), (-1.6, -1.45), DARK, 0.0);
            g.slab(b, (a0, a1), (3.7, 3.85), (-1.6, -1.45), DARK, 0.0);
            let p = g.at(a0, -0.25);
            if j > 0 { lathe(b, p, &[(0.0, 0.34), (0.15, 0.34), (0.16, 0.26), (base - 0.3, 0.26)], 14, NONE, wall, 0.0); }
            g.slab(b, (0.5 * (a0 + a1) - 0.12, 0.5 * (a0 + a1) + 0.12), (base - 0.29, base - 0.24), (-0.9, -0.66), LAMP, 1.0);
        }
    }
    // Roof: parapet, plant, terrace
    b.add_box(r.0, r.1, top - 0.1, top + 0.05, f.0, f.1, [0.38, 0.37, 0.35], 0.0);
    for z in [f.0, f.1 - 0.25] { b.add_box(r.0, r.1, top, top + 1.1, z, z + 0.25, wall, 0.0); }
    if lobby {
        b.add_box(c.0 - 6.0, c.0 + 6.0, top, top + 3.2, c.1 - 3.0, c.1 + 3.0, wall, 0.0);
        for k in [1usize, 3] { windows(b, side_of(c, (6.0, 3.0), k), (-5.4, 5.4), (top + 0.3, top + 2.6), top, 5, crate::alley::BAR, 50 + k as i32); }
        b.add_box(c.0 - 7.2, c.0 + 7.2, top + 3.2, top + 3.45, c.1 - 4.4, c.1 + 4.4, accent, 0.0);
        for i in 0..3 { let x = r.0 + 4.0 + 2.6 * i as f64; b.add_box(x, x + 2.0, top, top + 1.6, c.1 - 1.2, c.1 + 1.2, [0.50, 0.51, 0.50], 0.0); lathe(b, (x + 1.0, c.1), &[(top + 1.6, 0.75), (top + 1.75, 0.75), (top + 1.7, 0.6), (top + 1.65, 0.02)], 16, NONE, DARK, 0.0); }
        // Porch over the drive
        let g = side_of(c, half, 3);
        g.slab(b, (-7.0, 7.0), (4.3, 4.75), (-0.2, 6.4), accent, 0.0);
        g.slab(b, (-6.8, 6.8), (4.24, 4.31), (0.0, 6.2), WHITE, 0.0);
        for (x, z) in [(-6.2, 5.8), (6.2, 5.8), (-2.2, 5.8), (2.2, 5.8)] { let p = g.at(x, z); lathe(b, p, &[(0.0, 0.32), (0.2, 0.32), (0.22, 0.2), (4.3, 0.2)], 12, NONE, WHITE, 0.0); }
        for i in 0..6 { let x = -5.5 + 2.2 * i as f64; g.slab(b, (x - 0.15, x + 0.15), (4.20, 4.25), (3.0, 3.3), LAMP, 1.0); }
        g.slab(b, (-2.6, 2.6), (0.0, 0.03), (-1.4, 6.2), [0.30, 0.05, 0.04], 0.0);
    }
}

/// Product tanker, 100 m, moored along `x`; water line at `y = 0`.
pub(crate) fn tanker(b: &mut LmBuilder) {
    let ribs = [(-46.0, 7.0, 3.6, 6.6), (-43.0, 8.6, 6.4, 6.3), (-34.0, 9.3, 9.0, 6.1), (30.0, 9.3, 9.2, 6.0), (38.0, 8.4, 6.6, 6.3), (45.0, 5.8, 2.6, 7.2), (50.0, 2.8, 0.6, 8.0), (53.0, 0.25, 0.05, 8.5)];
    hull(b, &ribs, [0.055, 0.065, 0.08], [0.26, 0.075, 0.05]);
    turned(b, [-12.8, -1.7, 0.0], 0.0, 0.0, |b| ship_house(b, 4, [0.10, 0.27, 0.46], 5));
    // Cargo lines, manifold with its crane, hatches, cat walk
    for (z, w) in [(-1.7, 0.22), (-0.9, 0.22), (0.9, 0.22), (1.7, 0.22), (2.4, 0.12)] { tube(b, [-28.0, 7.1, z], [38.0, 7.1, z], w, 10, [0.50, 0.14, 0.09], 0.0); }
    for i in 0..14 { let x = -27.0 + 4.9 * i as f64; b.add_box(x - 0.12, x + 0.12, 6.0, 7.0, -2.2, 2.6, [0.40, 0.11, 0.08], 0.0); }
    for x in [2.0, 3.2, 4.4, 5.6] {
        tube(b, [x, 7.5, -7.6], [x, 7.5, 7.6], 0.24, 10, [0.52, 0.52, 0.50], 0.0);
        for s in [-1.0, 1.0] { tube(b, [x, 7.5, s * 7.6 - 0.1], [x, 7.5, s * 7.6 + 0.1], 0.42, 12, STEEL, 0.0); }
    }
    for s in [-1.0, 1.0] { b.add_box(1.0, 6.6, 6.0, 6.5, s * 7.4 - 0.9, s * 7.4 + 0.9, STEEL, 0.0); }
    lathe(b, (9.0, 0.0), &[(6.0, 0.9), (12.0, 0.8), (12.1, 1.1), (12.8, 1.1), (12.9, 0.02)], 14, NONE, WHITE, 0.0);
    b.add_strut([9.0, 12.6, 0.0], [21.0, 14.0, 0.0], 0.30, WHITE, 0.0);
    b.add_strut([9.0, 14.6, 0.0], [21.0, 14.0, 0.0], 0.05, DARK, 0.0);
    b.add_strut([9.0, 12.6, 0.0], [9.0, 14.6, 0.0], 0.14, WHITE, 0.0);
    for i in 0..5 { for s in [-1.0, 1.0] {
        let p = (-22.0 + 13.0 * i as f64, s * 5.2);
        lathe(b, p, &[(6.0, 0.8), (6.9, 0.8), (6.95, 0.95), (7.1, 0.95), (7.12, 0.02)], 14, NONE, [0.40, 0.11, 0.08], 0.0);
        lathe(b, (p.0 + 3.0, p.1), &[(6.0, 0.14), (8.4, 0.14), (8.45, 0.3), (8.8, 0.3), (8.9, 0.02)], 8, NONE, WHITE, 0.0);
    } }
    b.add_box(-28.0, 40.0, 8.2, 8.3, -0.5, 0.5, STEEL, 0.0);
    for z in [-0.5, 0.5] { rail(b, [-28.0, 8.3, z], [40.0, 8.3, z], [0.55, 0.38, 0.05]); }
    for i in 0..12 { let x = -26.0 + 5.8 * i as f64; b.add_strut([x, 6.0, 0.0], [x, 8.2, 0.0], 0.08, STEEL, 0.0); }
    b.add_box(41.0, 44.0, 6.8, 8.0, -2.4, 2.4, [0.20, 0.26, 0.24], 0.0);
    for z in [-1.4, 1.4] { tube(b, [42.5, 8.0, z - 0.6], [42.5, 8.0, z + 0.6], 0.55, 12, STEEL, 0.0); }
    b.add_strut([47.0, 7.4, 0.0], [47.0, 15.0, 0.0], 0.15, WHITE, 0.0);
    b.push_light(-28.0, 14.0, 0.0, 1.0);
}

/// Sailing yacht moored at right angles to the pier, its bow on side `s`.
pub(crate) fn yacht(b: &mut LmBuilder, s: f64, trim: Rgb) {
    let trim = mul(trim, 0.6);
    turned(b, [0.0, 0.0, 0.0], if s > 0.0 { 0.0 } else { PI }, 0.0, |b| {
        let beam = |x: f64| 1.62 * (1.0 - ((x + 1.2) / 6.5).abs().powf(2.3)).max(0.0).powf(0.62);
        let sheer = |x: f64| 0.92 + 0.012 * (x + 1.0) * (x + 1.0);
        let xs = [-4.7, -4.0, -3.0, -1.5, 0.0, 1.5, 2.8, 3.8, 4.6, 5.1, 5.29];
        for m in [-1.0, 1.0] {
            let at = |x: f64, v: f64| { let y = -0.35 + (sheer(x) + 0.35) * v; [x - 0.30 * (1.0 - v) * (x / 5.3).max(0.0).powi(3), y, m * beam(x) * (0.55 + 0.45 * (v * PI * 0.5).sin().powf(0.7))] };
            for (vs, col) in [(vec![0.0, 0.25], mul(trim, 0.7)), (vec![0.25, 0.5, 0.8], WHITE), (vec![0.8, 0.88], trim), (vec![0.88, 1.0], WHITE)] { skin(b, &xs, &vs, &at, &|_, v| [0.0, v - 0.6, m], col, 0.0); }
        }
        skin(b, &xs, &[-1.0, 0.0, 1.0], &|x, u| [x, sheer(x) + 0.05 * (1.0 - u * u), u * beam(x)], &|_, _| [0.0, 1.0, 0.0], [0.42, 0.32, 0.21], BOARDS);
        skin(b, &[-1.0, 0.0, 1.0], &[0.0, 0.5, 1.0], &|u, v| [-4.7, -0.35 + (sheer(-4.7) + 0.35) * v, u * beam(-4.7) * (0.55 + 0.45 * (v * PI * 0.5).sin().powf(0.7))], &|_, _| [-1.0, 0.0, 0.0], WHITE, 0.0);
        // Coach roof with ports, cockpit with wheel
        for m in [-1.0, 1.0] {
            skin(b, &[-1.6, 0.0, 1.6, 2.6], &[0.0, 1.0], &|x, v| [x - 0.35 * v * (x > 2.0) as i32 as f64, 0.95 + (0.50 - 0.12 * (x > 2.0) as i32 as f64) * v, m * (0.95 - 0.14 * v - 0.32 * ((x - 0.5) / 2.1).max(0.0))], &|_, _| [0.0, 0.2, m], WHITE, 0.0);
            for x in [-1.1, -0.2, 0.7] { b.add_box(x, x + 0.62, 1.10, 1.30, m * 0.885 - 0.03, m * 0.885 + 0.03, GLASS, 0.0); }
            for x in [-4.4, -3.0, -1.4, 0.4, 2.2, 3.8] { b.add_strut([x, sheer(x), m * (beam(x) - 0.06)], [x, sheer(x) + 0.6, m * (beam(x) - 0.06)], 0.014, STEEL, 0.0); }
            for x in [-4.4f64, -3.0, -1.4, 0.4, 2.2].windows(2) { b.add_strut([x[0], sheer(x[0]) + 0.6, m * (beam(x[0]) - 0.06)], [x[1], sheer(x[1]) + 0.6, m * (beam(x[1]) - 0.06)], 0.008, STEEL, 0.0); }
            b.add_box(-4.1, -1.9, 0.96, 1.25, m * 0.86 - 0.22, m * 0.86 + 0.22, WHITE, 0.0);
            for x in [-3.4, 0.0, 2.6] { tube(b, [x - 0.3, 0.45, m * (beam(x) + 0.12)], [x + 0.3, 0.45, m * (beam(x) + 0.12)], 0.12, 8, [0.60, 0.61, 0.62], 0.0); }
        }
        skin(b, &[-1.6, 0.0, 1.4, 2.25], &[-1.0, -0.4, 0.4, 1.0], &|x, u| [x, 1.45 + 0.06 * (1.0 - u * u) - 0.10 * (x > 2.0) as i32 as f64, u * (0.81 - 0.32 * ((x - 0.5) / 2.1).max(0.0))], &|_, _| [0.0, 1.0, 0.0], WHITE, 0.0);
        b.add_box(2.2, 2.35, 0.95, 1.36, -0.55, 0.55, WHITE, 0.0);
        b.add_box(-1.66, -1.58, 0.95, 1.45, -0.80, 0.80, TIMBER, 0.0);
        b.add_strut([-3.2, 0.95, 0.0], [-3.2, 1.7, 0.0], 0.06, WHITE, 0.0);
        for k in 0..12 { let p = |k: i32| { let (s, c) = (k as f64 / 12.0 * TAU).sin_cos(); [-3.28, 1.65 + 0.36 * s, 0.36 * c] }; b.add_strut(p(k), p(k + 1), 0.018, STEEL, 0.0); if k % 2 == 0 { b.add_strut([-3.25, 1.65, 0.0], p(k), 0.01, STEEL, 0.0); } }
        // Rig, with the sail stowed on its boom
        tube(b, [1.2, 0.9, 0.0], [1.15, 13.2, 0.0], 0.075, 8, [0.60, 0.61, 0.62], 0.0);
        tube(b, [1.1, 2.3, 0.0], [-3.6, 2.35, 0.0], 0.06, 8, [0.60, 0.61, 0.62], 0.0);
        tube(b, [0.95, 2.52, 0.0], [-3.4, 2.47, 0.0], 0.15, 8, trim, 0.0);
        for (y, z) in [(5.4, 0.75), (9.2, 0.55)] { for m in [-1.0, 1.0] { b.add_strut([1.17, y, 0.0], [1.05, y + 0.05, m * z], 0.025, [0.60, 0.61, 0.62], 0.0); } }
        for m in [-1.0, 1.0] { for (p, q) in [([1.0, 1.0, m * 1.45], [1.05, 5.45, m * 0.75]), ([1.05, 5.45, m * 0.75], [1.05, 9.25, m * 0.55]), ([1.05, 9.25, m * 0.55], [1.15, 13.0, 0.0])] { b.add_strut(p, q, 0.009, STEEL, 0.0); } }
        tube(b, [5.1, 1.35, 0.0], [1.2, 12.6, 0.0], 0.05, 6, WHITE, 0.0);
        b.add_strut([-4.6, 1.1, 0.0], [1.15, 13.1, 0.0], 0.009, STEEL, 0.0);
        // Mooring lines to the pier
        for m in [-1.0, 1.0] { b.add_strut([-4.5, 1.05, m * 0.9], [-6.2, 3.0, m * 1.4], 0.018, [0.55, 0.52, 0.42], 0.0); }
    });
}

/// Entrance of the pleasure ground: two towers, an arch of lamps, ticket booths under striped roofs.
pub(crate) fn park_gate(b: &mut LmBuilder) {
    let (blue, red, gold) = ([0.075, 0.22, 0.38], [0.48, 0.09, 0.07], [0.62, 0.42, 0.09]);
    for s in [-1.0, 1.0] {
        let c = (s * 10.0, 8.0);
        lathe(b, c, &[(0.0, 1.9), (0.8, 1.9), (0.85, 1.55), (8.6, 1.35), (8.7, 1.75), (9.2, 1.8), (9.25, 1.35), (10.8, 1.35), (10.9, 1.75), (11.1, 1.75)], 20, NONE, blue, 0.0);
        for k in 0..8 { let (n, q) = (k as f64 / 8.0 * TAU).sin_cos(); b.add_strut([c.0 + q * 1.5, 0.8, c.1 + n * 1.5], [c.0 + q * 1.36, 8.6, c.1 + n * 1.36], 0.06, gold, 0.0); let g = Face::around(c, 1.37, (k as f64 + 0.5) / 8.0 * TAU); g.slab(b, (-0.3, 0.3), (9.5, 10.6), (-0.1, 0.03), LAMP, 0.9); }
        lathe(b, c, &[(11.1, 1.85), (11.6, 1.75), (12.9, 1.0), (13.9, 0.45), (15.6, 0.10), (17.0, 0.03)], 20, NONE, red, 0.0);
        b.add_strut([c.0, 16.8, c.1], [c.0, 18.6, c.1], 0.03, STEEL, 0.0);
        let q = [b.pt(c.0, 18.6, c.1), b.pt(c.0, 17.8, c.1), b.pt(c.0 + 1.5, 18.1, c.1 + 0.2), b.pt(c.0 + 1.5, 18.3, c.1 + 0.2)];
        for n in [b.fwd, b.fwd.neg()] { sheet(b, q, n, gold, 0.0); }
        // Booths
        let x = s * 17.0;
        b.add_box(x - 5.0, x + 5.0, 0.0, 1.1, 6.0, 10.0, [0.45, 0.42, 0.37], 0.0);
        b.add_box(x - 4.9, x + 4.9, 1.1, 3.4, 6.1, 9.9, [0.50, 0.47, 0.41], BOARDS);
        for k in [1usize, 3] { windows(b, side_of((x, 8.0), (4.9, 1.9), k), (-4.4, 4.4), (1.2, 2.8), 0.2, 4, SHOP, 60 + k as i32); }
        striped(b, (x - 5.8, x + 5.8), (4.9, 11.1), (3.35, 5.0), red);
    }
    // Arch
    for i in 0..18 {
        let p = |i: i32, l: f64| { let t = i as f64 / 9.0 - 1.0; [8.6 * t, 7.4 + 3.0 * (1.0 - t * t) + l, 8.0] };
        let (l0, l1) = (p(i, 0.0), p(i + 1, 0.0));
        for z in [-0.45, 0.45] { let (a, c) = ([l0[0], l0[1], 8.0 + z], [l1[0], l1[1], 8.0 + z]); b.add_strut(a, c, 0.09, gold, 0.0); let (a, c) = ([l0[0], l0[1] + 1.7, 8.0 + z], [l1[0], l1[1] + 1.7, 8.0 + z]); b.add_strut(a, c, 0.09, gold, 0.0); }
        for z in [-0.40, 0.40] { let q = [b.pt(l0[0], l0[1], 8.0 + z), b.pt(l1[0], l1[1], 8.0 + z), b.pt(l1[0], l1[1] + 1.7, 8.0 + z), b.pt(l0[0], l0[1] + 1.7, 8.0 + z)]; let n = b.fwd.scale(z); sheet(b, q, n, red, 0.0); }
        for l in [0.0, 1.7] { let a = p(i, l); b.add_box(a[0] - 0.09, a[0] + 0.09, a[1] - 0.09, a[1] + 0.09, 7.35, 7.5, LAMP, 1.0); }
        if i % 2 == 1 && (3..15).contains(&i) { let a = p(i, 0.85); b.add_box(a[0] - 0.34, a[0] + 0.34, a[1] - 0.5, a[1] + 0.5, 7.5, 7.56, [0.95, 0.85, 0.60], 0.7); }
    }
}

/// Hipped awning in stripes, with a scalloped edge.
fn striped(b: &mut LmBuilder, r: (f64, f64), f: (f64, f64), y: (f64, f64), col: Rgb) {
    let m = 0.5 * (f.0 + f.1);
    let n = ((r.1 - r.0) / 0.62).round() as i32;
    let w = (r.1 - r.0) / n as f64;
    let inset = ((f.1 - f.0) * 0.5).min((r.1 - r.0) * 0.3);
    let ridge = |x: f64| x.clamp(r.0 + inset, r.1 - inset);
    for i in 0..n {
        let c = if i % 2 == 0 { col } else { WHITE };
        let (x0, x1) = (r.0 + w * i as f64, r.0 + w * (i + 1) as f64);
        for (z, s) in [(f.0, -1.0), (f.1, 1.0)] {
            let q = [b.pt(x0, y.0, z), b.pt(x1, y.0, z), b.pt(ridge(x1), y.1, m), b.pt(ridge(x0), y.1, m)];
            let out = b.up.add(b.fwd.scale(s));
            sheet(b, q, out, c, 0.0);
            sheet(b, q.map(|p| p.sub(b.up.scale(0.03))), out.neg(), mul(c, 0.7), 0.0);
            let q = [b.pt(x0, y.0, z), b.pt(x1, y.0, z), b.pt(x1 - w * 0.25, y.0 - 0.28, z), b.pt(x0 + w * 0.25, y.0 - 0.28, z)];
            for o in [1.0, -1.0] { let n = b.fwd.scale(s * o); sheet(b, q, n, c, 0.0); }
        }
    }
    for (x, e, s) in [(r.0, r.0 + inset, -1.0), (r.1, r.1 - inset, 1.0)] {
        let k = ((f.1 - f.0) / 0.62).round() as i32;
        let w = (f.1 - f.0) / k as f64;
        for i in 0..k {
            let c = if i % 2 == 0 { col } else { WHITE };
            let (z0, z1) = (f.0 + w * i as f64, f.0 + w * (i + 1) as f64);
            let q = [b.pt(x, y.0, z0), b.pt(x, y.0, z1), b.pt(e, y.1, m), b.pt(e, y.1, m)];
            let out = b.up.add(b.right.scale(s));
            sheet(b, q, out, c, 0.0);
            let q = [b.pt(x, y.0, z0), b.pt(x, y.0, z1), b.pt(x, y.0 - 0.28, z1 - w * 0.25), b.pt(x, y.0 - 0.28, z0 + w * 0.25)];
            for o in [1.0, -1.0] { let n = b.right.scale(s * o); sheet(b, q, n, c, 0.0); }
        }
    }
}

/// Drum of glass under a shell like a wave; the middle is at `c`.
pub(crate) fn aquarium(b: &mut LmBuilder, c: (f64, f64)) {
    lathe(b, c, &[(0.0, 25.6), (0.18, 25.6), (0.2, 25.0), (0.36, 25.0), (0.38, 24.4), (0.54, 24.4), (0.56, 0.02)], 64, NONE, [0.48, 0.47, 0.44], 0.0);
    const N: i32 = 48;
    lathe(b, c, &[(0.5, 22.2), (10.4, 22.2)], N as usize, NONE, [0.07, 0.09, 0.10], 0.0);
    for k in 0..N {
        let a = (k as f64 + 0.5) / N as f64 * TAU;
        let g = Face::around(c, 23.0 * (PI / N as f64).cos(), a);
        let w = 23.0 * (PI / N as f64).sin();
        let out = g.out(b);
        // Way in on the side of the land
        let door = (a - 0.5 * TAU).abs() < 0.24;
        for (y0, y1, kind) in [(0.6, 4.6, SHOP), (5.0, 9.8, 0.0)] {
            if kind > 0.0 {
                let (l, r) = (g.pt(b, -w + 0.06, y0, 0.0), g.pt(b, w - 0.06, y0, 0.0));
                b.add_pane(l, r, out, (0.0, 1.0), (0.0, 4.0), 2.0 * w, luck(k, 8), kind);
            } else {
                // Tanks: blue water lit from above
                let deep = luck(k / 6, 4);
                for j in 0..4 {
                    let (h0, h1) = (y0 + 1.2 * j as f64, y0 + 1.2 * (j + 1) as f64);
                    let t = j as f32 / 3.0;
                    g.slab(b, (-w + 0.06, w - 0.06), (h0, h1), (-0.1, 0.0), [0.012 + 0.03 * t, 0.06 + 0.13 * t, 0.12 + 0.13 * t + 0.03 * deep as f32], 0.85);
                }
            }
            g.slab(b, (-w, w), (y1, y1 + 0.4), (-0.2, 0.25), WHITE, 0.0);
        }
        g.slab(b, (w - 0.07, w + 0.07), (0.5, 10.2), (-0.1, 0.16), [0.55, 0.56, 0.56], 0.0);
        if door { g.slab(b, (-w, w), (3.6, 3.75), (0.0, 0.2), DARK, 0.0); }
        if k % 4 == 0 { let (s, q) = (k as f64 / N as f64 * TAU).sin_cos(); b.add_strut([c.0 + q * 25.2, 0.5, c.1 + s * 25.2], [c.0 + q * 26.2, 11.4, c.1 + s * 26.2], 0.22, WHITE, 0.0); }
    }
    // Shell: it rises and falls round its edge, and opens in the middle
    let y = |a: f64, r: f64| { let t = r / 28.0; 17.2 - 5.6 * t * t + 1.25 * (5.0 * a + 0.6).sin() * t.powi(3) + 0.5 * (a - 1.2).cos() * t };
    let us: Vec<f64> = (0..=80).map(|k| k as f64 / 80.0 * TAU).collect();
    for (rs, col, mark) in [(vec![9.0, 12.0, 15.0, 18.0, 21.0, 24.0, 26.5, 28.0], WHITE, 0.0)] {
        let at = |a: f64, r: f64, d: f64| [c.0 + a.cos() * r, y(a, r) + d, c.1 + a.sin() * r];
        skin(b, &us, &rs, &|a, r| at(a, r, 0.0), &|_, _| [0.0, 1.0, 0.0], col, mark);
        skin(b, &us, &rs, &|a, r| at(a, r, -0.5), &|_, _| [0.0, -1.0, 0.0], mul(col, 0.8), mark);
        skin(b, &us, &[0.0, 1.0], &|a, t| at(a, 28.0, -0.5 * t), &|a, _| [a.cos(), 0.0, a.sin()], col, mark);
    }
    for k in 0..40 {
        let a = k as f64 / 40.0 * TAU;
        for r in [9.0f64, 13.0, 18.0, 23.0, 28.0].windows(2) { let p = |r: f64| [c.0 + a.cos() * r, y(a, r) + 0.06, c.1 + a.sin() * r]; b.add_strut(p(r[0]), p(r[1]), 0.05, [0.52, 0.53, 0.52], 0.0); }
        // Glazed eye
        let e = (k + 1) as f64 / 40.0 * TAU;
        let q = [(a, 9.0, 0.1), (e, 9.0, 0.1), (e, 3.0, 2.0), (a, 3.0, 2.0)].map(|v| b.pt(c.0 + v.0.cos() * v.1, y(v.0, v.1) + v.2, c.1 + v.0.sin() * v.1));
        let up = b.up;
        sheet(b, q, up, [0.09, 0.22, 0.30], 0.13);
        b.add_strut([c.0 + a.cos() * 9.0, y(a, 9.0) + 0.15, c.1 + a.sin() * 9.0], [c.0 + a.cos() * 3.0, y(a, 3.0) + 2.05, c.1 + a.sin() * 3.0], 0.07, WHITE, 0.0);
    }
    lathe(b, c, &[(18.9, 3.2), (19.4, 3.2), (19.8, 2.4), (20.0, 0.02)], 24, NONE, WHITE, 0.0);
    // Canopy of the entrance
    b.add_box(c.0 - 6.0, c.0 + 6.0, 4.4, 4.75, c.1 - 31.0, c.1 - 22.8, WHITE, 0.0);
    for x in [-5.4, 5.4] { lathe(b, (c.0 + x, c.1 - 30.2), &[(0.0, 0.3), (0.3, 0.3), (0.32, 0.16), (4.4, 0.16)], 10, NONE, STEEL, 0.0); }
    for i in 0..5 { let x = c.0 - 4.4 + 2.2 * i as f64; b.add_box(x - 0.2, x + 0.2, 4.34, 4.41, c.1 - 28.0, c.1 - 27.6, LAMP, 1.0); }
}

/// Pool of the sea lions with a stand on the side of the land.
pub(crate) fn show_pool(b: &mut LmBuilder, c: (f64, f64)) {
    lathe(b, c, &[(0.0, 9.2), (1.3, 9.0), (1.35, 9.15), (1.5, 9.15), (1.5, 8.5), (1.22, 8.5), (1.21, 0.02)], 48, NONE, WHITE, 0.0);
    lathe(b, c, &[(1.30, 8.5), (1.32, 0.02)], 48, NONE, [0.035, 0.25, 0.32], 0.08);
    lathe(b, (c.0, c.1 + 6.4), &[(1.2, 2.6), (1.9, 2.6), (1.92, 0.02)], 24, NONE, [0.44, 0.43, 0.40], 0.0);
    for s in [-1.0, 1.0] { b.add_strut([c.0 + s * 7.0, 0.0, c.1 + 7.6], [c.0 + s * 6.0, 7.5, c.1 + 7.0], 0.10, STEEL, 0.0); }
    b.add_strut([c.0 - 6.0, 7.5, c.1 + 7.0], [c.0 + 6.0, 7.5, c.1 + 7.0], 0.08, STEEL, 0.0);
    for x in [-3.0, 0.0, 3.0] { b.add_strut([c.0 + x, 7.5, c.1 + 7.0], [c.0 + x, 5.0, c.1 + 6.4], 0.015, STEEL, 0.0); lathe(b, (c.0 + x, c.1 + 6.4), &[(4.3, 0.05), (4.45, 0.3), (4.7, 0.36), (4.95, 0.28), (5.05, 0.03)], 12, NONE, [0.52, 0.09, 0.07], 0.0); }
    for k in 0..7 {
        let (d, h) = (10.4 + 0.86 * k as f64, 0.5 + 0.5 * k as f64);
        b.add_box(c.0 - 13.0, c.0 + 13.0, 0.0, h, c.1 - d - 0.86, c.1 - d, [0.42, 0.41, 0.385], 0.0);
        for j in 0..4 { let x = c.0 - 12.8 + 6.6 * j as f64; b.add_box(x, x + 5.8, h + 0.30, h + 0.36, c.1 - d - 0.75, c.1 - d - 0.35, [0.09, 0.27, 0.42], 0.0); for e in [0.4, 2.9, 5.4] { b.add_box(x + e - 0.04, x + e + 0.04, h, h + 0.3, c.1 - d - 0.6, c.1 - d - 0.5, STEEL, 0.0); } }
    }
    rail(b, [c.0 - 13.0, 3.5, c.1 - 16.4], [c.0 + 13.0, 3.5, c.1 - 16.4], STEEL);
    for s in [-13.0, 13.0] { rail(b, [c.0 + s, 0.4, c.1 - 10.4], [c.0 + s, 3.5, c.1 - 16.4], STEEL); }
}

fn wooden_horse(b: &mut LmBuilder, coat: Rgb, gear: Rgb) {
    // Barrel, chest and haunch, neck, head, legs at a gallop, mane and tail
    turned(b, [0.0, 1.62, 0.0], 0.0, PI * 0.5, |b| lathe(b, NONE, &[(-0.68, 0.05), (-0.60, 0.20), (-0.36, 0.26), (0.0, 0.225), (0.34, 0.25), (0.54, 0.18), (0.62, 0.04)], 12, NONE, coat, 0.0));
    tube(b, [0.0, 1.70, 0.42], [0.0, 2.20, 0.78], 0.115, 8, coat, 0.0);
    tube(b, [0.0, 2.24, 0.72], [0.0, 2.02, 1.12], 0.085, 8, coat, 0.0);
    b.add_strut([0.0, 1.86, 0.36], [0.0, 2.34, 0.66], 0.045, gear, 0.0);
    for x in [-0.05, 0.05] { b.add_strut([x, 2.28, 0.72], [x * 1.4, 2.42, 0.70], 0.022, coat, 0.0); }
    b.add_strut([0.0, 1.72, -0.62], [0.0, 1.30, -0.95], 0.05, gear, 0.0);
    for (x, z, k, e) in [(-0.13, 0.42, 0.42, -0.10), (0.13, 0.46, 0.50, 0.12), (-0.13, -0.44, -0.22, -0.40), (0.13, -0.40, -0.34, -0.55)] {
        tube(b, [x, 1.50, z], [x, 1.18, z + k * 0.7], 0.065, 7, coat, 0.0);
        tube(b, [x, 1.18, z + k * 0.7], [x, 0.90, z + k * 0.7 + e * 0.6], 0.04, 7, coat, 0.0);
        b.add_box(x - 0.05, x + 0.05, 0.84, 0.91, z + k * 0.7 + e * 0.6 - 0.06, z + k * 0.7 + e * 0.6 + 0.06, DARK, 0.0);
    }
    b.add_box(-0.24, 0.24, 1.76, 1.90, -0.22, 0.18, gear, 0.0);
    b.add_box(-0.10, 0.10, 1.88, 2.02, -0.24, -0.16, gear, 0.0);
    b.add_box(-0.27, 0.27, 1.50, 1.80, -0.05, 0.02, gear, 0.0);
}

/// Carousel, 15 m across.
pub(crate) fn carousel(b: &mut LmBuilder, c: (f64, f64), rough: bool) {
    let (red, gold, cream) = ([0.48, 0.07, 0.06], [0.60, 0.41, 0.10], [0.68, 0.62, 0.50]);
    lathe(b, c, &[(0.0, 7.3), (0.2, 7.3), (0.22, 7.0), (0.5, 7.0), (0.52, 0.02)], 40, NONE, [0.36, 0.24, 0.14], 0.0);
    lathe(b, c, &[(0.25, 7.04), (0.42, 7.04)], 40, NONE, gold, 0.0);
    // Heart with mirrors
    lathe(b, c, &[(0.5, 1.7), (1.0, 1.7), (1.05, 1.5), (4.4, 1.5), (4.6, 2.1)], 16, NONE, cream, 0.0);
    for k in 0..8 {
        let g = Face::around(c, 1.49, (k as f64 + 0.5) / 8.0 * TAU);
        g.slab(b, (-0.42, 0.42), (1.4, 3.8), (0.0, 0.03), [0.30, 0.38, 0.42], 0.10);
        for x in [-0.48, 0.48] { g.slab(b, (x - 0.05, x + 0.05), (1.3, 3.9), (0.0, 0.08), gold, 0.0); }
        g.slab(b, (-0.5, 0.5), (3.9, 4.1), (0.0, 0.10), red, 0.0);
    }
    // Roof in gores, with a frieze and lamps
    for k in 0..24 {
        let p = |k: i32, r: f64, y: f64| { let (s, q) = (k as f64 / 24.0 * TAU).sin_cos(); b_pt(c, q * r, y, s * r) };
        let col = if k % 2 == 0 { red } else { cream };
        for (r0, y0, r1, y1) in [(7.7, 5.5, 5.0, 6.5), (5.0, 6.5, 2.2, 8.0), (2.2, 8.0, 0.05, 9.4)] {
            let q = [p(k, r0, y0), p(k + 1, r0, y0), p(k + 1, r1, y1), p(k, r1, y1)].map(|v| b.pt(v[0], v[1], v[2]));
            let up = b.up;
            sheet(b, q, up, col, 0.0);
        }
        let g = Face::around(c, 7.63, (k as f64 + 0.5) / 24.0 * TAU);
        g.slab(b, (-1.02, 1.02), (4.75, 5.55), (-0.06, 0.0), if k % 2 == 0 { cream } else { red }, 0.0);
        g.slab(b, (-1.02, 1.02), (5.50, 5.62), (-0.08, 0.06), gold, 0.0);
        g.slab(b, (-0.55, 0.55), (4.92, 5.34), (0.0, 0.02), if k % 2 == 0 { [0.08, 0.24, 0.36] } else { gold }, 0.0);
        for x in [-0.7, 0.0, 0.7] { g.slab(b, (x - 0.06, x + 0.06), (4.62, 4.74), (-0.04, 0.05), LAMP, 1.0); }
        let q = [p(k, 7.6, 4.8), p(k + 1, 7.6, 4.8), p(k + 1, 2.0, 4.7), p(k, 2.0, 4.7)].map(|v| b.pt(v[0], v[1], v[2]));
        let down = b.up.neg();
        sheet(b, q, down, mul(cream, 0.8), 0.0);
        if k % 2 == 0 { b.add_strut(p(k, 7.4, 4.66), p(k, 2.2, 4.62), 0.05, LAMP, 0.6); }
    }
    lathe(b, c, &[(9.3, 0.25), (9.5, 0.4), (9.8, 0.3), (10.0, 0.1), (10.8, 0.02)], 12, NONE, gold, 0.0);
    // Horses, two abreast
    let coats = [[0.68, 0.66, 0.62], [0.10, 0.075, 0.06], [0.36, 0.17, 0.08], [0.58, 0.46, 0.30]];
    let gear = [red, [0.07, 0.24, 0.40], [0.08, 0.30, 0.18], gold];
    let n = if rough { 6 } else { 12 };
    for ring in 0..2 {
        for k in 0..n {
            let a = (k as f64 + 0.5 * ring as f64) / n as f64 * TAU;
            let r = 6.0 - 2.0 * ring as f64;
            let (s, q) = a.sin_cos();
            let p = [c.0 + q * r, 0.28 * (k as f64 * 2.4 + ring as f64).sin() + 0.02, c.1 + s * r];
            b.add_strut([p[0], 0.5, p[2]], [p[0], 4.7, p[2]], 0.035, gold, 0.0);
            turned(b, p, -a, 0.0, |b| wooden_horse(b, coats[(k as usize * 3 + ring) % 4], gear[(k as usize + ring * 2) % 4]));
        }
    }
}

fn b_pt(c: (f64, f64), x: f64, y: f64, z: f64) -> [f64; 3] { [c.0 + x, y, c.1 + z] }

/// Kiosk; it opens to the side `s` (along `r`).
pub(crate) fn stall(b: &mut LmBuilder, r: (f64, f64), f: (f64, f64), s: f64, col: Rgb) {
    let (c, half) = ((0.5 * (r.0 + r.1), 0.5 * (f.0 + f.1)), (0.5 * (r.1 - r.0), 0.5 * (f.1 - f.0)));
    b.add_box(r.0, r.1, 0.0, 2.75, f.0, f.1, [0.50, 0.47, 0.40], BOARDS);
    let g = side_of(c, half, if s > 0.0 { 0 } else { 2 });
    windows(b, g, (-half.1 + 0.3, half.1 - 0.3), (1.0, 2.5), 0.1, 2, SHOP, f.0 as i32);
    g.slab(b, (-half.1 + 0.1, half.1 - 0.1), (0.94, 1.0), (0.0, 0.55), TIMBER, 0.0);
    for i in 0..4 { let a = -half.1 + 0.8 + i as f64 * 1.1; let p = g.at(a, 1.15); lathe(b, p, &[(0.0, 0.18), (0.03, 0.18), (0.05, 0.03), (0.66, 0.03), (0.68, 0.17), (0.74, 0.17), (0.75, 0.02)], 10, NONE, STEEL, 0.0); }
    striped(b, (r.0 - 1.0, r.1 + 1.0), (f.0 - 0.5, f.1 + 0.5), (2.75, 3.9), mul(col, 0.6));
    g.slab(b, (-1.0, 1.0), (4.0, 4.6), (-half.0 - 0.05, -half.0 + 0.05), [0.95, 0.80, 0.50], 0.7);
}

/// Sun shade with two loungers.
pub(crate) fn parasol(b: &mut LmBuilder, r: f64, f: f64, y: f64, col: Rgb) {
    let col = mul(col, 0.7);
    tube(b, [r, y - 0.3, f], [r, y + 2.55, f], 0.028, 6, WHITE, 0.0);
    for k in 0..8 {
        let p = |k: i32, q: f64, h: f64| { let (s, c) = (k as f64 / 8.0 * TAU).sin_cos(); [r + c * q, y + h, f + s * q] };
        let c = if k % 2 == 0 { col } else { WHITE };
        for (r0, h0, r1, h1) in [(1.55, 1.98, 0.85, 2.36), (0.85, 2.36, 0.02, 2.52)] {
            let q = [p(k, r0, h0), p(k + 1, r0, h0), p(k + 1, r1, h1), p(k, r1, h1)].map(|v| b.pt(v[0], v[1], v[2]));
            let up = b.up;
            sheet(b, q, up, c, 0.0);
            sheet(b, q.map(|p| p.sub(up.scale(0.01))), up.neg(), mul(c, 0.7), 0.0);
        }
        let (v0, v1) = (p(k, 1.55, 1.98), p(k + 1, 1.55, 1.98));
        let q = [b.pt(v0[0], v0[1], v0[2]), b.pt(v1[0], v1[1], v1[2]), b.pt(v1[0], v1[1] - 0.16, v1[2]), b.pt(v0[0], v0[1] - 0.16, v0[2])];
        let out = b.right.scale(v0[0] + v1[0] - 2.0 * r).add(b.fwd.scale(v0[2] + v1[2] - 2.0 * f));
        for o in [out, out.neg()] { sheet(b, q, o, c, 0.0); }
        b.add_strut([r, y + 2.42, f], p(k, 1.5, 1.98), 0.010, STEEL, 0.0);
    }
    for a in [-1.0, 1.0] { lounger(b, r + a, f, y, if a > 0.0 { col } else { WHITE }); }
}

pub(crate) fn lounger(b: &mut LmBuilder, r: f64, f: f64, y: f64, towel: Rgb) {
    let w = 0.33;
    b.add_box(r - w, r + w, y + 0.28, y + 0.34, f - 0.45, f + 1.0, TIMBER, 0.0);
    for x in [-w + 0.04, w - 0.04] { for z in [-0.35, 0.85] { b.add_box(r + x - 0.03, r + x + 0.03, y - 0.15, y + 0.28, f + z - 0.03, f + z + 0.03, TIMBER, 0.0); } }
    let q = [b.pt(r - w, y + 0.34, f - 0.45), b.pt(r + w, y + 0.34, f - 0.45), b.pt(r + w, y + 0.86, f - 0.98), b.pt(r - w, y + 0.86, f - 0.98)];
    let n = b.up.add(b.fwd);
    sheet(b, q, n, WHITE, 0.0);
    sheet(b, q, n.neg(), TIMBER, 0.0);
    b.add_box(r - w + 0.04, r + w - 0.04, y + 0.34, y + 0.41, f - 0.42, f + 0.97, towel, 0.0);
}

/// Swimming pool with a tiled edge, steps and a ladder.
pub(crate) fn pool(b: &mut LmBuilder, r: (f64, f64), f: (f64, f64)) {
    b.add_box(r.0 - 2.4, r.1 + 2.4, 0.0, 0.05, f.0 - 1.6, f.1 + 1.6, [0.40, 0.29, 0.19], BOARDS);
    for (x0, x1, z0, z1) in [(r.0 - 0.45, r.1 + 0.45, f.0 - 0.45, f.0), (r.0 - 0.45, r.1 + 0.45, f.1, f.1 + 0.45), (r.0 - 0.45, r.0, f.0, f.1), (r.1, r.1 + 0.45, f.0, f.1)] { b.add_box(x0, x1, 0.0, 0.22, z0, z1, [0.66, 0.65, 0.60], 0.0); }
    let n = 6;
    for i in 0..n {
        let (x0, x1) = (r.0 + (r.1 - r.0) * i as f64 / n as f64, r.0 + (r.1 - r.0) * (i + 1) as f64 / n as f64);
        let t = i as f32 / (n - 1) as f32;
        b.add_box(x0, x1, 0.0, 0.14, f.0, f.1, [0.10 - 0.07 * t, 0.42 - 0.12 * t, 0.48 - 0.08 * t], 0.10);
    }
    for i in 1..4 { let z = f.0 + (f.1 - f.0) * i as f64 / 4.0; b.add_box(r.0 + 0.5, r.1 - 0.5, 0.14, 0.145, z - 0.06, z + 0.06, [0.06, 0.24, 0.36], 0.08); }
    for z in [-0.3, 0.3] { let m = 0.5 * (f.0 + f.1) + z; for (p, q) in [([r.1 - 0.15, 0.1, m], [r.1 - 0.15, 0.95, m]), ([r.1 - 0.15, 0.95, m], [r.1 + 0.4, 0.95, m]), ([r.1 + 0.4, 0.95, m], [r.1 + 0.4, 0.2, m])] { tube(b, p, q, 0.025, 6, [0.62, 0.63, 0.64], 0.0); } }
}

/// Timber deck on piles between `r` and `f`, with a rope along both sides.
pub(crate) fn pier(b: &mut LmBuilder, r: (f64, f64), f: (f64, f64), roped: bool) {
    b.add_box(r.0, r.1, -0.18, 0.02, f.0, f.1, [0.36, 0.27, 0.18], BOARDS);
    for x in [r.0 + 0.4, r.1 - 0.4] { b.add_box(x - 0.14, x + 0.14, -0.55, -0.18, f.0, f.1, mul(TIMBER, 0.7), 0.0); }
    let n = ((f.1 - f.0) / 5.6).round().max(1.0) as i32;
    for i in 0..=n {
        let z = f.0 + (f.1 - f.0) * i as f64 / n as f64;
        b.add_box(r.0 - 0.1, r.1 + 0.1, -0.85, -0.55, z - 0.14, z + 0.14, mul(TIMBER, 0.7), 0.0);
        for x in [r.0, r.1] {
            lathe(b, (x, z), &[(-16.0, 0.19), (-3.4, 0.19)], 9, NONE, [0.09, 0.10, 0.07], 0.0);
            lathe(b, (x, z), &[(-3.4, 0.19), (if roped { 1.05 } else { 0.35 }, 0.17), (if roped { 1.12 } else { 0.4 }, 0.02)], 9, NONE, mul(TIMBER, 0.85), 0.0);
            if roped && i < n {
                let e = f.0 + (f.1 - f.0) * (i + 1) as f64 / n as f64;
                for j in 0..6 { let p = |j: i32| { let t = j as f64 / 6.0; [x, 0.92 - 1.0 * t * (1.0 - t), z + (e - z) * t] }; b.add_strut(p(j), p(j + 1), 0.022, [0.50, 0.44, 0.31], 0.0); }
            }
        }
    }
}

/// Restaurant at the end of a pier, open to the sea on all sides under a tiled roof.
pub(crate) fn sea_house(b: &mut LmBuilder, c: (f64, f64)) {
    let half = (9.0, 6.0);
    b.add_box(c.0 - 8.6, c.0 + 8.6, 0.0, 3.9, c.1 - 5.6, c.1 + 5.6, [0.15, 0.13, 0.11], 0.0);
    for k in 0..4 {
        let g = side_of(c, (8.7, 5.7), k);
        let w = if k % 2 == 0 { 5.7 } else { 8.7 };
        windows(b, g, (-w + 0.1, w - 0.1), (0.55, 3.0), 0.0, (w * 0.9) as i32, crate::alley::BAR, 70 + k as i32);
        g.slab(b, (-w, w), (0.0, 0.45), (0.0, 0.10), [0.56, 0.54, 0.48], BOARDS);
        g.slab(b, (-w, w), (3.12, 3.9), (0.0, 0.08), [0.56, 0.54, 0.48], BOARDS);
        for i in 0..=5 { let a = -w - 1.6 + (2.0 * w + 3.2) * i as f64 / 5.0; let p = g.at(a, 1.8); b.add_box(p.0 - 0.09, p.0 + 0.09, 0.0, 3.7, p.1 - 0.09, p.1 + 0.09, TIMBER, 0.0); }
    }
    // Hipped roof
    let e = (half.0 + 2.6, half.1 + 2.6);
    let (y0, y1, ridge) = (3.6, 7.6, 4.0);
    let tile = [0.36, 0.115, 0.065];
    let p = [(-e.0, y0, -e.1), (e.0, y0, -e.1), (e.0, y0, e.1), (-e.0, y0, e.1), (-ridge, y1, 0.0), (ridge, y1, 0.0)].map(|v| b.pt(c.0 + v.0, v.1, c.1 + v.2));
    for (q, o) in [([p[0], p[1], p[5], p[4]], [0.0, -1.0]), ([p[2], p[3], p[4], p[5]], [0.0, 1.0]), ([p[1], p[2], p[5], p[5]], [1.0, 0.0]), ([p[3], p[0], p[4], p[4]], [-1.0, 0.0])] {
        let out = b.up.add(b.right.scale(o[0])).add(b.fwd.scale(o[1]));
        sheet(b, q, out, tile, BOARDS);
        sheet(b, q.map(|p| p.sub(b.up.scale(0.12))), out.neg(), TIMBER, 0.0);
    }
    for (s, t) in [((-e.0, y0, -e.1), (-ridge, y1, 0.0)), ((e.0, y0, -e.1), (ridge, y1, 0.0)), ((e.0, y0, e.1), (ridge, y1, 0.0)), ((-e.0, y0, e.1), (-ridge, y1, 0.0)), ((-ridge, y1, 0.0), (ridge, y1, 0.0))] { b.add_strut([c.0 + s.0, s.1, c.1 + s.2], [c.0 + t.0, t.1, c.1 + t.2], 0.13, mul(tile, 0.8), 0.0); }
    for i in 0..10 { let x = c.0 - 9.9 + 2.2 * i as f64; for s in [-1.0, 1.0] { b.add_box(x - 0.1, x + 0.1, 3.2, 3.42, c.1 + s * 8.0 - 0.1, c.1 + s * 8.0 + 0.1, LAMP, 1.0); } }
    // Tables outside
    for i in 0..6 { for s in [-1.0, 1.0] {
        if s < 0.0 && (2..4).contains(&i) { continue }
        let (x, z) = (c.0 - 7.5 + 3.0 * i as f64, c.1 + s * 7.0);
        lathe(b, (x, z), &[(0.0, 0.25), (0.03, 0.25), (0.05, 0.04), (0.70, 0.04), (0.71, 0.42), (0.75, 0.42), (0.76, 0.02)], 14, NONE, WHITE, 0.0);
        for m in [-0.75, 0.75] { b.add_box(x + m - 0.2, x + m + 0.2, 0.42, 0.47, z - 0.2, z + 0.2, TIMBER, 0.0); b.add_box(x + m * 1.25 - 0.02, x + m * 1.25 + 0.02, 0.0, 0.9, z - 0.2, z + 0.2, TIMBER, 0.0); }
    } }
}
