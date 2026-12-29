//! The works of a mine on the Moon: headframe over the shaft, silos, smelter, reactor, belts under cover, a bucket-wheel
//! excavator, spoil heaps and the rail that throws loads into orbit. Outlines are those of the plain ones in `moon_city`.

use crate::habitat_shapes::soft;
use crate::landmarks::LmBuilder;
use crate::math::DVec3;
use crate::monuments::{lathe, sheet};
use crate::moon_shapes::shed;
use crate::noise::hash3a;
use crate::structures::mat;
use crate::works::{rail_ring, tube, turned, winding};
use std::f64::consts::{PI, TAU};

type Rgb = [f32; 3];

const PALE: Rgb = [0.62, 0.64, 0.68];
const STEEL: Rgb = [0.42, 0.45, 0.50];
const DARK: Rgb = [0.10, 0.11, 0.13];
const GOLD: Rgb = [0.72, 0.50, 0.20];
const WARM: Rgb = [1.0, 0.72, 0.38];
const LAMP: Rgb = [1.0, 0.95, 0.85];
const RED: Rgb = [1.0, 0.08, 0.05];
const YELLOW: Rgb = [0.78, 0.55, 0.08];
const MELT: Rgb = [1.0, 0.36, 0.06];
const HOT: Rgb = [1.0, 0.48, 0.10];
const BASE: Rgb = [0.36, 0.36, 0.37];
const ORE: Rgb = [0.20, 0.195, 0.19];
const NONE: (f64, f64) = (0.0, 0.0);

fn luck(i: usize, salt: usize) -> f64 {
    hash3a(i as i32, salt as i32, 73, 6143)
}

fn mix(p: [f64; 3], q: [f64; 3], t: f64) -> [f64; 3] {
    std::array::from_fn(|k| p[k] + (q[k] - p[k]) * t)
}

/// Girder of four bars with its bracing, along `z`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn truss(b: &mut LmBuilder, x: (f64, f64), y: (f64, f64), z: (f64, f64), n: usize, r: f64, col: Rgb) {
    let c = |i: usize, k: usize| {
        let (u, v) = [(x.0, y.0), (x.1, y.0), (x.1, y.1), (x.0, y.1)][k % 4];
        [u, v, z.0 + (z.1 - z.0) * i as f64 / n as f64]
    };
    for k in 0..4 {
        tube(b, c(0, k), c(n, k), r, 6, col, mat::PAINT);
        for i in 0..=n {
            b.add_strut(c(i, k), c(i, k + 1), r * 0.6, col, mat::PAINT);
            if i < n {
                let (p, q) = if (i + k) % 2 == 0 { (c(i, k), c(i + 1, k + 1)) } else { (c(i, k + 1), c(i + 1, k)) };
                b.add_strut(p, q, r * 0.5, col, mat::PAINT);
            }
        }
    }
}

/// Ring about the upright: `r` its middle, `w` its half height and `t` its half thickness.
pub(crate) fn hoop(b: &mut LmBuilder, r: f64, w: f64, t: f64, segs: usize, col: Rgb, m: f32) {
    let e = w.min(t) * 0.35;
    let (i, o) = (r - t, r + t);
    lathe(b, (0.0, 0.0), &[(-w, i + e), (-w, o - e), (-w + e, o), (w - e, o), (w, o - e), (w, i + e), (w - e, i), (-w + e, i), (-w, i + e)], segs, NONE, col, m);
}

/// Stairs to and fro between landings, along `x` from `at`, up to `top`.
fn stairs(b: &mut LmBuilder, at: [f64; 3], top: f64) {
    let (run, w) = (6.0, 1.3);
    let n = ((top - at[1]) / 4.2).ceil() as usize;
    let h = (top - at[1]) / n as f64;
    for i in 0..n {
        let (y0, y1) = (at[1] + h * i as f64, at[1] + h * (i + 1) as f64);
        let (a, c) = if i % 2 == 0 { (at[0], at[0] + run) } else { (at[0] + run, at[0]) };
        let z = at[2] + if i % 2 == 0 { 0.0 } else { w + 0.2 };
        for e in [0.0, w] {
            b.add_strut([a, y0, z + e], [c, y1, z + e], 0.12, YELLOW, mat::PAINT);
            tube(b, [a, y0 + 1.1, z + e], [c, y1 + 1.1, z + e], 0.04, 4, YELLOW, mat::PAINT);
        }
        for k in 0..12 {
            let t = (k as f64 + 0.5) / 12.0;
            let (x, y) = (a + (c - a) * t, y0 + h * t);
            b.add_box(x - 0.2, x + 0.2, y - 0.03, y + 0.03, z, z + w, STEEL, mat::PAINT);
        }
        let (p, q) = if c > a { (c, c + 1.4) } else { (c - 1.4, c) };
        b.add_box(p, q, y1 - 0.08, y1, at[2] - 0.1, at[2] + 2.0 * w + 0.3, STEEL, mat::PAINT);
    }
    for x in [at[0] - 1.3, at[0] + run + 1.3] {
        for z in [at[2], at[2] + 2.0 * w + 0.2] { b.add_strut([x, at[1] - 1.0, z], [x, top + 1.1, z], 0.14, STEEL, mat::PAINT); }
    }
}

/// Lamp on a wall or a post.
fn lamp(b: &mut LmBuilder, p: [f64; 3]) {
    soft(b, (p[0] - 0.5, p[0] + 0.5), (p[1] - 0.18, p[1] + 0.18), (p[2] - 0.3, p[2] + 0.3), 0.1, LAMP, mat::GLOW);
}

fn beacon(b: &mut LmBuilder, x: f64, y: f64, z: f64) {
    tube(b, [x, y, z], [x, y + 2.2, z], 0.08, 5, STEEL, mat::PAINT);
    soft(b, (x - 0.5, x + 0.5), (y + 2.2, y + 3.2), (z - 0.5, z + 0.5), 0.15, RED, mat::BEACON);
}

/// Reactor under its dome, with steam vessels around and fins that give the heat off into space.
pub(crate) fn reactor(b: &mut LmBuilder, w: f64, h: f64, neon: Rgb) {
    let c = (0.0, 0.0);
    lathe(b, c, &[(-1.0, w), (1.6, w), (1.7, w - 0.2), (1.7, w * 0.6)], 48, NONE, BASE, mat::HULL);
    let (r, y1, top) = (w * 0.62, h * 0.42, h * 0.80);
    let mut p = vec![(1.6, r + 0.8), (3.4, r + 0.8), (3.6, r)];
    p.extend((0..=5).map(|i| (3.6 + (y1 - 3.6) * i as f64 / 5.0, r)));
    p.extend((1..=14).map(|i| { let (s, cs) = (i as f64 / 14.0 * PI * 0.5).sin_cos(); (y1 + (top - y1) * s, (r * cs).max(0.02)) }));
    lathe(b, c, &p, 56, NONE, PALE, mat::HULL);
    // Ribs that hold the dome down, and rings round it
    for k in 0..12 {
        let (s, cs) = (k as f64 / 12.0 * TAU).sin_cos();
        let line: Vec<[f64; 3]> = p[2..].iter().step_by(2).map(|q| [(q.1 + 0.25) * cs, q.0, (q.1 + 0.25) * s]).collect();
        for q in line.windows(2) { tube(b, q[0], q[1], 0.55, 6, STEEL, mat::PAINT); }
    }
    for t in [0.33, 0.66, 1.0] {
        let y = 3.6 + (y1 - 3.6) * t;
        lathe(b, c, &[(y - 0.6, r), (y - 0.5, r + 0.9), (y + 0.5, r + 0.9), (y + 0.6, r)], 56, NONE, STEEL, mat::PAINT);
    }
    lathe(b, c, &[(y1 + 0.5, r + 1.9), (y1 + 0.6, r + 1.9), (y1 + 0.6, r)], 56, NONE, STEEL, mat::PAINT);
    rail_ring(b, c, y1 + 0.6, r + 1.8, 40, YELLOW);
    lathe(b, c, &[(y1 - 2.4, r + 0.12), (y1 - 1.5, r + 0.12)], 56, NONE, neon, mat::GLOW);
    // Windows of the gallery below
    for k in 0..36 {
        if k % 3 == 2 || luck(k, 1) < 0.25 { continue }
        turned(b, [0.0, 3.6 + (y1 - 3.6) * 0.45, 0.0], k as f64 / 36.0 * TAU, 0.0, |b| b.add_box(-0.9, 0.9, 0.0, 1.5, r, r + 0.12, WARM, mat::GLOW));
    }
    // Vessels, each with the pipes to the dome
    for k in 0..6 {
        let a = 0.6 + k as f64 * 0.75;
        turned(b, [0.0; 3], a, 0.0, |b| {
            let (z, q) = (w * 0.83, w * 0.085);
            let t = h * 0.26;
            lathe(b, (0.0, z), &[(1.6, q * 1.15), (2.4, q * 1.15), (2.5, q), (t, q), (t + q * 0.6, q * 0.8), (t + q, 0.02)], 20, NONE, if k % 2 == 0 { PALE } else { GOLD }, if k % 2 == 0 { mat::PAINT } else { mat::FOIL });
            for y in [0.35, 0.7] { lathe(b, (0.0, z), &[(t * y, q), (t * y + 0.05, q + 0.15), (t * y + 0.4, q + 0.15), (t * y + 0.45, q)], 20, NONE, STEEL, mat::PAINT); }
            tube(b, [0.0, t + q * 0.8, z], [0.0, t + q + 3.0, z], 0.6, 8, GOLD, mat::FOIL);
            tube(b, [0.0, t + q + 3.0, z + 0.5], [0.0, t + q + 3.0, r - 0.5], 0.6, 8, GOLD, mat::FOIL);
            tube(b, [q * 0.5, 2.6, z], [q * 0.5, 2.6, r - 0.5], 0.45, 8, STEEL, mat::PAINT);
        });
    }
    // Fins
    for k in 0..9 {
        turned(b, [0.0; 3], 5.05 + k as f64 * 0.115, 0.0, |b| {
            b.add_box(-0.16, 0.16, 2.6, h * 0.34, w * 0.70, w * 0.97, [0.80, 0.80, 0.80], mat::PAINT);
            for y in [2.6, h * 0.34] { tube(b, [0.0, y, w * 0.69], [0.0, y, w * 0.98], 0.3, 6, STEEL, mat::PAINT); }
        });
    }
    // The way in
    soft(b, (-5.0, 5.0), (0.0, 7.0), (r - 2.0, r + 8.0), 0.8, PALE, mat::PAINT);
    b.add_box(-3.0, 3.0, 1.7, 5.4, r + 8.0, r + 8.12, DARK, mat::PAINT);
    for s in [-1.0, 1.0] { b.add_box(s * 1.5 - 1.35, s * 1.5 + 1.35, 1.8, 5.2, r + 8.12, r + 8.2, YELLOW, mat::CORRUGATED); }
    lamp(b, [0.0, 6.1, r + 8.2]);
    lathe(b, c, &[(top - 0.4, 2.4), (top + 1.6, 2.2), (top + 1.8, 0.02)], 16, NONE, STEEL, mat::PAINT);
    beacon(b, 0.0, top + 1.8, 0.0);
}

/// Four silos round a lift, with the gallery that fills them on top.
pub(crate) fn silos(b: &mut LmBuilder, w: f64, h: f64, col: Rgb, neon: Rgb) {
    let r = w * 0.42;
    b.add_box(-w * 0.97, w * 0.97, -1.0, 0.8, -w * 0.97, w * 0.97, BASE, mat::HULL);
    for (k, (sx, sz)) in [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)].into_iter().enumerate() {
        let c = (sx * w, sz * w);
        // On a skirt with openings for the lorries, a funnel inside
        lathe(b, c, &[(6.0, 2.0), (h * 0.12 + 4.0, r * 0.98)], 32, NONE, STEEL, mat::PAINT);
        for j in 0..10 {
            let (s, cs) = (j as f64 / 10.0 * TAU).sin_cos();
            let (x, z) = (c.0 + cs * r * 0.97, c.1 + s * r * 0.97);
            tube(b, [x, 0.6, z], [x, h * 0.12 + 4.0, z], 0.55, 8, STEEL, mat::PAINT);
        }
        let y0 = h * 0.12 + 3.4;
        lathe(b, c, &[(y0, r - 0.4), (y0, r + 0.3), (y0 + 1.2, r + 0.3), (y0 + 1.3, r)], 40, NONE, STEEL, mat::PAINT);
        lathe(b, c, &[(y0 + 1.2, r), (h, r), (h + 0.1, r + 0.25), (h + 0.7, r + 0.25), (h + 0.8, r), (h * 1.10, r * 0.24), (h * 1.10 + 0.6, r * 0.24), (h * 1.10 + 0.7, 0.02)], 40, NONE, col, mat::HULL);
        let n = ((h - y0) / 6.5) as usize;
        for j in 1..n {
            let y = y0 + (h - y0) * j as f64 / n as f64;
            lathe(b, c, &[(y - 0.25, r), (y - 0.2, r + 0.22), (y + 0.2, r + 0.22), (y + 0.25, r)], 40, NONE, STEEL, mat::PAINT);
        }
        lathe(b, c, &[(h * 0.86, r + 0.06), (h * 0.86 + 1.0, r + 0.06)], 40, NONE, neon, mat::GLOW);
        rail_ring(b, c, h + 0.8, r - 0.3, 26, YELLOW);
        if k == 2 { winding(b, c, r + 0.1, (0.8, h + 0.8), (0.0, TAU * (h / 34.0)), STEEL); }
        // Spout over the way of the lorries
        lathe(b, c, &[(4.6, 1.2), (6.2, 2.1)], 14, NONE, YELLOW, mat::PAINT);
    }
    // Lift between them, and the gallery
    let e = w * 0.17;
    b.add_box(-e, e, 0.8, h * 1.12, -e, e, PALE, mat::CORRUGATED);
    for (x, z) in [(-e, -e), (e, -e), (e, e), (-e, e)] { b.add_strut([x, 0.8, z], [x, h * 1.12, z], 0.4, STEEL, mat::PAINT); }
    let y = h * 1.12;
    truss(b, (-w * 0.95, w * 0.95), (y - 0.4, y + 0.4), (-e, e), 1, 0.3, STEEL);
    b.add_box(-w * 0.93, w * 0.93, y, y + 4.6, -e * 0.8, e * 0.8, PALE, mat::CORRUGATED);
    b.add_box(-w * 0.95, w * 0.95, y + 4.6, y + 5.1, -e * 0.9, e * 0.9, STEEL, mat::PAINT);
    for i in 0..10 {
        let x = -w * 0.84 + w * 1.68 * i as f64 / 9.0;
        for s in [-1.0, 1.0] { b.add_box(x - 1.1, x + 1.1, y + 2.0, y + 3.4, s * e * 0.8 - 0.08, s * e * 0.8 + 0.08, WARM, mat::GLOW); }
    }
    for (sx, sz) in [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)] {
        tube(b, [sx * w, y + 1.4, sz * e], [sx * w, h * 1.10, sz * w], 0.9, 8, YELLOW, mat::PAINT);
    }
    beacon(b, 0.0, y + 5.1, 0.0);
}

/// Smelter: a hall in its frame of steel, the pour in front, stacks, and dust collectors behind.
pub(crate) fn smelter(b: &mut LmBuilder, w: f64, h: f64, col: Rgb, neon: Rgb) {
    let (d, top) = (w * 0.6, h * 0.6);
    let eave = top * 0.70;
    b.add_box(-w - 0.5, w + 0.5, -1.0, 1.4, -d - 0.5, d + 0.5, BASE, mat::HULL);
    b.add_box(-w + 0.6, w - 0.6, 1.4, eave, -d + 0.6, d - 0.6, col, mat::CORRUGATED);
    b.add_box(-w + 0.6, w - 0.6, eave, top, -d * 0.52, d * 0.52, col, mat::CORRUGATED);
    b.add_box(-w - 0.2, w + 0.2, eave, eave + 0.9, -d - 0.2, d + 0.2, STEEL, mat::PAINT);
    b.add_box(-w - 0.2, w + 0.2, top, top + 0.8, -d * 0.54, d * 0.54, STEEL, mat::PAINT);
    // Frame seen outside, rows of windows between
    let mouth = w * 0.36;
    let n = (2.0 * w / 7.0).round() as usize;
    let rows = (eave / 9.0) as usize;
    for s in [-1.0, 1.0] {
        for i in 0..=n {
            let x = -w + 0.5 + (2.0 * w - 1.0) * i as f64 / n as f64;
            if s < 0.0 || x.abs() > mouth { b.add_box(x - 0.4, x + 0.4, 0.8, eave, s * d - 0.55, s * d + 0.55, STEEL, mat::PAINT); }
            b.add_box(x - 0.3, x + 0.3, eave, top, s * d * 0.52 - 0.35, s * d * 0.52 + 0.35, STEEL, mat::PAINT);
            b.add_strut([x, eave + 0.9, s * d], [x, eave + (top - eave) * 0.55, s * d * 0.53], 0.28, STEEL, mat::PAINT);
            if i == n { continue }
            let (a, c) = (x + 1.3, x + (2.0 * w - 1.0) / n as f64 - 1.3);
            for j in 1..=rows {
                let y = 1.4 + (eave - 1.4) * j as f64 / (rows + 1) as f64;
                if (s > 0.0 && x.abs().min((x + 7.0).abs()) < mouth + 1.0 && y < h * 0.30) || luck(i + 40 * j, s as i32 as usize & 7) < 0.3 { continue }
                b.add_box(a, c, y - 0.9, y + 0.9, s * (d - 0.6) - 0.1, s * (d - 0.6) + 0.1, WARM, mat::GLOW);
            }
            b.add_box(a, c, top - 2.6, top - 1.2, s * d * 0.52 - 0.1, s * d * 0.52 + 0.1, WARM, mat::GLOW);
        }
        for j in 1..=rows {
            let y = 1.4 + (eave - 1.4) * j as f64 / (rows + 1) as f64 - 1.5;
            if s < 0.0 || y > h * 0.26 { b.add_box(-w, w, y - 0.25, y + 0.25, s * d - 0.4, s * d + 0.3, STEEL, mat::PAINT); }
            b.add_box(s * w - 0.4, s * w + 0.4, y - 0.25, y + 0.25, -d, d, STEEL, mat::PAINT);
        }
        for i in 0..=6 {
            let z = -d + 2.0 * d * i as f64 / 6.0;
            b.add_box(s * w - 0.55, s * w + 0.55, 0.8, if z.abs() < d * 0.52 { top } else { eave }, z - 0.4, z + 0.4, STEEL, mat::PAINT);
        }
    }
    // Lanterns across the ridge that let the heat out
    for i in 0..5 {
        let x = w * (-0.72 + 0.36 * i as f64);
        b.add_box(x - 2.6, x + 2.6, top + 0.8, top + 3.0, -d * 0.44, d * 0.44, STEEL, mat::CORRUGATED);
        for s in [-1.0, 1.0] { b.add_box(x + s * 2.6 - 0.08, x + s * 2.6 + 0.08, top + 1.4, top + 2.3, -d * 0.42, d * 0.42, MELT, mat::GLOW); }
        b.add_box(x - 3.2, x + 3.2, top + 3.0, top + 3.4, -d * 0.46, d * 0.46, PALE, mat::PAINT);
    }
    // The pour: a deep portal, the runner from the furnace, a ladle on its car
    let (my, z) = (h * 0.24, d);
    b.add_box(-mouth, mouth, 1.4, my, z - 0.7, z - 0.45, [0.03, 0.025, 0.025], mat::INTERIOR);
    for s in [-1.0, 1.0] { b.add_box(s * mouth - 1.4, s * mouth + 1.4, 0.0, my + 2.0, z - 0.6, z + 4.4, PALE, mat::HULL); }
    b.add_box(-mouth - 1.4, mouth + 1.4, my, my + 3.0, z - 0.6, z + 4.6, PALE, mat::HULL);
    b.add_box(-mouth, mouth, my - 0.5, my - 0.2, z + 3.6, z + 4.7, neon, mat::GLOW);
    let y = my * 0.72;
    lathe(b, (0.0, z - 1.0), &[(1.4, 7.0), (y, 6.0), (y + 1.0, 4.0), (y + 1.2, 0.02)], 24, NONE, [0.20, 0.16, 0.15], mat::HULL);
    for k in 1..4 { lathe(b, (0.0, z - 1.0), &[(y * 0.25 * k as f64, 7.1), (y * 0.25 * k as f64 + 0.6, 7.0)], 24, NONE, STEEL, mat::PAINT); }
    // Out of the tap, down an open gutter, and over its lip in a bow
    let (tap, lip) = ([0.0, y * 0.55 + 1.6, z + 5.2], [0.0, 8.6, z + 9.0]);
    turned(b, tap, 0.0, PI * 0.5, |b| {
        lathe(b, (0.0, 0.0), &[(-0.4, 1.9), (0.3, 1.8), (0.4, 1.0)], 20, NONE, [0.30, 0.26, 0.25], mat::PAINT);
        lathe(b, (0.0, 0.0), &[(0.32, 1.1), (0.34, 0.02)], 20, NONE, HOT, mat::GLOW);
    });
    let gutter = |b: &mut LmBuilder, x: f64, h: f64, r: f64, col: Rgb, m: f32| b.add_strut([x, tap[1] + h, tap[2] - 0.2], [x, lip[1] + h, lip[2]], r, col, m);
    gutter(b, 0.0, -0.75, 0.5, [0.24, 0.20, 0.19], mat::HULL);
    for x in [-0.85, 0.85] { gutter(b, x, -0.35, 0.28, [0.24, 0.20, 0.19], mat::HULL); }
    for x in [-0.32, 0.0, 0.32] { gutter(b, x, -0.38, 0.2, HOT, mat::GLOW); }
    let fall = |k: usize| { let t = k as f64 / 7.0; [0.0, lip[1] - 0.35 - 3.2 * t * t - 0.4 * t, lip[2] - 0.1 + 2.1 * t] };
    for k in 0..7 { tube(b, fall(k), fall(k + 1), 0.46 - 0.03 * k as f64, 10, HOT, mat::GLOW); }
    for s in [-1.0, 1.0] { b.add_box(-mouth - 6.0, mouth + 6.0, 0.0, 0.35, z + 11.0 + s * 1.6 - 0.2, z + 11.0 + s * 1.6 + 0.2, STEEL, mat::PAINT); }
    for x in [0.0, -mouth * 0.8, mouth * 0.8] {
        b.add_box(x - 3.6, x + 3.6, 1.0, 1.8, z + 8.9, z + 13.1, YELLOW, mat::PAINT);
        for e in [-2.4, 2.4] { for s in [-1.6, 1.6] { turned(b, [x + e, 0.9, z + 11.0 + s], 0.0, PI * 0.5, |b| lathe(b, (0.0, 0.0), &[(-0.25, 0.02), (-0.25, 0.62), (0.25, 0.62), (0.25, 0.02)], 14, NONE, DARK, mat::PAINT)); } }
        lathe(b, (x, z + 11.0), &[(1.8, 2.0), (5.4, 2.5), (5.5, 2.7), (5.9, 2.7), (5.9, 2.3), (5.2, 2.2)], 22, NONE, [0.24, 0.20, 0.19], mat::HULL);
        if x <= 0.0 { lathe(b, (x, z + 11.0), &[(5.55, 2.25), (5.62, 0.02)], 22, NONE, HOT, mat::GLOW); }
    }
    // Stacks with bands, platforms and the ducts that lead to them
    for s in [-0.6, 0.0, 0.6] {
        let (c, t) = ((s * w, 0.0), h * 1.5);
        let r = |y: f64| 5.0 - 1.5 * ((y - top) / (t - top)).clamp(0.0, 1.0);
        lathe(b, c, &[(top + 0.6, 6.4), (top + 3.0, 6.4), (top + 5.0, r(top + 5.0))], 28, NONE, STEEL, mat::PAINT);
        let k = 8;
        for i in 0..k {
            let (a, e) = (top + 5.0 + (t - top - 5.0) * i as f64 / k as f64, top + 5.0 + (t - top - 5.0) * (i + 1) as f64 / k as f64);
            let paint = if i >= k - 3 { [[0.60, 0.10, 0.07], PALE][i % 2] } else { [0.44, 0.45, 0.47] };
            lathe(b, c, &[(a, r(a)), (e, r(e))], 28, NONE, paint, mat::HULL);
            lathe(b, c, &[(e - 0.3, r(e)), (e - 0.25, r(e) + 0.25), (e + 0.25, r(e) + 0.25), (e + 0.3, r(e))], 28, NONE, STEEL, mat::PAINT);
        }
        lathe(b, c, &[(t, r(t)), (t + 0.8, r(t) + 0.3), (t + 0.8, r(t) - 0.5), (t - 2.0, r(t) - 0.6), (t - 2.0, 0.02)], 28, NONE, DARK, mat::PAINT);
        for y in [top + (t - top) * 0.45, t - 4.0] {
            lathe(b, c, &[(y - 0.1, r(y)), (y - 0.1, r(y) + 1.6), (y + 0.05, r(y) + 1.6), (y + 0.05, r(y))], 28, NONE, STEEL, mat::PAINT);
            rail_ring(b, c, y, r(y) + 1.5, 18, YELLOW);
        }
        for e in [-0.35, 0.35] { tube(b, [c.0 + e, top + 1.0, 6.6], [c.0 + e, t - 3.0, r(t) + 0.4], 0.07, 5, YELLOW, mat::PAINT); }
        beacon(b, c.0, t + 0.6, r(t));
    }
    // Collectors behind, on legs, below the duct that joins them
    let k = (w / 6.5) as usize;
    let (z, y) = (-d - 5.5, eave * 0.62);
    for i in 0..k {
        let x = -w * 0.86 + 1.72 * w * i as f64 / (k - 1) as f64;
        lathe(b, (x, z), &[(y * 0.24, 0.5), (y * 0.52, 2.5), (y * 0.86, 2.5), (y * 0.92, 1.3), (y, 1.2)], 18, NONE, if i % 2 == 0 { PALE } else { GOLD }, if i % 2 == 0 { mat::PAINT } else { mat::FOIL });
        for (sx, sz) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] { b.add_strut([x + 2.2 * sx, -0.5, z + 2.2 * sz], [x + 1.9 * sx, y * 0.6, z + 1.9 * sz], 0.2, STEEL, mat::PAINT); }
        tube(b, [x, y, z], [x, y + 1.2, z], 1.2, 10, STEEL, mat::PAINT);
    }
    tube(b, [-w * 0.92, y + 2.4, z], [w * 0.92, y + 2.4, z], 1.7, 14, STEEL, mat::PAINT);
    for s in [-0.6, 0.0, 0.6] { tube(b, [s * w, y + 2.4, z], [s * w, y + 2.4, -d + 0.4], 1.5, 12, STEEL, mat::PAINT); }
    for j in 0..3 { tube(b, [-w * 0.95, 3.0 + 1.3 * j as f64, -d - 1.2], [w * 0.95, 3.0 + 1.3 * j as f64, -d - 1.2], 0.35, 8, [GOLD, PALE, STEEL][j], if j == 0 { mat::FOIL } else { mat::PAINT }); }
    stairs(b, [w * 0.55, 1.4, d + 0.8], eave);
}

/// Headframe over the shaft with its two winding wheels, the hall at its foot and the house of the hoist.
pub(crate) fn headframe(b: &mut LmBuilder, w: f64, h: f64, col: Rgb, neon: Rgb) {
    let top = h * 1.7;
    let r = 0.45 + top * 0.0035;
    let e = |t: f64| w * 0.66 * (1.0 - t) + 6.0 * t;
    let c = |t: f64, k: usize| { let (x, z) = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)][k % 4]; [x * e(t), top * t, z * e(t)] };
    let n = (top / 15.0).round().max(4.0) as usize;
    // Shorter fields towards the top
    let t = |i: usize| 1.0 - (1.0 - i as f64 / n as f64).powf(1.35);
    for k in 0..4 {
        let f = c(0.0, k);
        soft(b, (f[0] - 2.2, f[0] + 2.2), (-1.0, 1.2), (f[2] - 2.2, f[2] + 2.2), 0.3, BASE, mat::PAINT);
        tube(b, c(0.0, k), c(1.0, k), r * 1.5, 10, YELLOW, mat::PAINT);
        for i in 0..n {
            let (p, q, u, v) = (c(t(i), k), c(t(i), k + 1), c(t(i + 1), k + 1), c(t(i + 1), k));
            b.add_strut(p, u, r * 0.55, YELLOW, mat::PAINT);
            b.add_strut(q, v, r * 0.55, YELLOW, mat::PAINT);
            b.add_strut(v, u, r * 0.7, YELLOW, mat::PAINT);
            if i + 1 == n { continue }
            soft(b, (v[0] - r * 2.2, v[0] + r * 2.2), (v[1] - r * 2.2, v[1] + r * 2.2), (v[2] - r * 2.2, v[2] + r * 2.2), r * 0.6, YELLOW, mat::PAINT);
        }
    }
    // Guides of the cage in the middle
    for (x, z) in [(-2.4, -2.4), (2.4, -2.4), (2.4, 2.4), (-2.4, 2.4)] { b.add_strut([x, 6.0, z], [x, top, z], 0.22, STEEL, mat::PAINT); }
    for i in 1..n {
        let y = top * t(i);
        for s in [-1.0, 1.0] {
            b.add_strut([s * 2.4, y, -e(t(i))], [s * 2.4, y, e(t(i))], 0.25, STEEL, mat::PAINT);
            b.add_strut([-2.4, y, s * 2.4], [2.4, y, s * 2.4], 0.2, STEEL, mat::PAINT);
        }
        if i % 2 == 0 {
            let q = e(t(i)) + 0.8;
            for s in [-1.0, 1.0] {
                b.add_box(-q, q, y, y + 0.12, (s * q).min(s * (q - 1.6)), (s * q).max(s * (q - 1.6)), STEEL, mat::PAINT);
                crate::works::rail(b, [-q, y + 0.1, s * q], [q, y + 0.1, s * q], YELLOW);
                lamp(b, [s * q, y - 0.4, s * q]);
            }
        }
    }
    soft(b, (-2.1, 2.1), (top * 0.36, top * 0.36 + 5.0), (-2.1, 2.1), 0.3, PALE, mat::PAINT);
    // Deck with the wheels, a roof over them
    b.add_box(-8.0, 8.0, top, top + 0.6, -9.0, 9.0, STEEL, mat::PAINT);
    for s in [-1.0, 1.0] {
        crate::works::rail(b, [-8.0, top + 0.6, s * 9.0], [8.0, top + 0.6, s * 9.0], YELLOW);
        crate::works::rail(b, [s * 8.0, top + 0.6, -9.0], [s * 8.0, top + 0.6, 9.0], YELLOW);
        let y = top + 6.6;
        turned(b, [s * 2.4, y, 0.0], PI * 0.5, PI * 0.5, |b| {
            hoop(b, 5.0, 0.42, 0.36, 40, [0.62, 0.12, 0.08], mat::PAINT);
            lathe(b, (0.0, 0.0), &[(-1.3, 0.02), (-1.3, 0.6), (1.3, 0.6), (1.3, 0.02)], 16, NONE, DARK, mat::PAINT);
            for k in 0..10 { let (s, cs) = (k as f64 / 10.0 * TAU).sin_cos(); tube(b, [0.5 * cs, 0.0, 0.5 * s], [4.8 * cs, 0.0, 4.8 * s], 0.14, 6, [0.62, 0.12, 0.08], mat::PAINT); }
        });
        for z in [-1.0, 1.0] { for x in [-1.2, 1.2] { b.add_strut([s * 2.4 + x, top + 0.6, z * 4.0], [s * 2.4 + x, y, 0.0], 0.28, YELLOW, mat::PAINT); } }
        // Ropes: down the shaft, and to the hoist
        tube(b, [s * 2.4, y, 5.0], [s * 1.2, top * 0.36 + 5.0, 1.0], 0.09, 5, DARK, mat::PAINT);
        tube(b, [s * 2.4, y + 3.6, -3.6], [s * 2.4, 10.0, -w * 0.84], 0.09, 5, DARK, mat::PAINT);
        // Stays that take the pull
        tube(b, [s * 5.0, top, -6.0], [s * w * 0.42, 0.0, -w * 0.97], r * 1.4, 10, YELLOW, mat::PAINT);
        for (x, z) in [(s * 7.4, -8.4), (s * 7.4, 8.4)] { b.add_strut([x, top + 0.6, z], [x, top + 14.0, z], 0.25, STEEL, mat::PAINT); }
    }
    b.add_box(-8.6, 8.6, top + 14.0, top + 14.6, -9.6, 9.6, col, mat::CORRUGATED);
    beacon(b, 0.0, top + 14.6, 0.0);
    // Halls
    let (hx, hz) = (w * 0.42, w * 0.34);
    shed(b, hx, hz, 11.0, col, neon);
    turned(b, [0.0, 0.0, -w * 0.84], 0.0, 0.0, |b| {
        b.add_box(-7.0, 7.0, -0.8, 0.8, -5.6, 5.6, BASE, mat::HULL);
        b.add_box(-6.4, 6.4, 0.8, 9.0, -5.0, 5.0, PALE, mat::CORRUGATED);
        b.add_box(-6.9, 6.9, 9.0, 9.6, -5.5, 5.5, STEEL, mat::PAINT);
        for x in [-4.0, 0.0, 4.0] { b.add_box(x - 1.2, x + 1.2, 5.0, 6.8, -5.1, -5.0, WARM, mat::GLOW); }
        soft(b, (-4.4, 4.4), (9.6, 12.0), (-2.0, 3.0), 0.3, STEEL, mat::PAINT);
    });
}

/// Belt under its cover, from the origin over `len` metres ahead, rising from `y0` to `y1` on legs that stand on the
/// ground at `g0` and `g1`.
pub(crate) fn gallery(b: &mut LmBuilder, len: f64, y0: f64, y1: f64, (g0, g1): (f64, f64), neon: Rgb) {
    let rise = ((y1 - y0) / len).atan();
    let l = len.hypot(y1 - y0);
    turned(b, [0.0, y0, 0.0], 0.0, -rise, |b| {
        let n = (l / 4.5).round().max(2.0) as usize;
        truss(b, (-1.9, 1.9), (0.0, 3.2), (0.0, l), n, 0.16, STEEL);
        b.add_box(-1.85, 1.85, -0.05, 0.05, 0.0, l, STEEL, mat::CORRUGATED);
        for s in [-1.0, 1.0] { b.add_box((s * 1.95f64).min(s * 2.03), (s * 1.95f64).max(s * 2.03), 0.0, 1.35, 0.0, l, PALE, mat::CORRUGATED); }
        // Round roof
        let arc = |k: usize| { let (s, c) = (k as f64 / 6.0 * PI).sin_cos(); (-2.2 * c, 3.1 + 0.95 * s) };
        for k in 0..6 {
            let (p, q) = (arc(k), arc(k + 1));
            let out = b.right.scale(p.0 + q.0).add(b.up.scale(p.1 + q.1 - 6.0));
            let v = [b.pt(p.0, p.1, -0.4), b.pt(q.0, q.1, -0.4), b.pt(q.0, q.1, l), b.pt(p.0, p.1, l)];
            sheet(b, v, out, PALE, mat::CORRUGATED);
            sheet(b, v, out.neg(), STEEL, mat::PAINT);
        }
        // The belt with its load on rollers, a walkway beside it
        b.add_box(-1.2, 0.4, 0.95, 1.02, 0.0, l, DARK, mat::PAINT);
        let m = (l / 3.0) as usize;
        for i in 0..m {
            let z = l * (i as f64 + 0.5) / m as f64;
            tube(b, [-1.3, 0.85, z], [0.5, 0.85, z], 0.09, 5, YELLOW, mat::PAINT);
            let q = 0.10 * luck(i, 5);
            b.add_strut([-0.4, 1.02 + q, z - 1.4], [-0.4, 1.02 + 0.10 * luck(i + 1, 5), z + 1.5], 0.36 + 0.10 * luck(i, 6), ORE, mat::SPOIL);
        }
        for i in 0..(l / 18.0) as usize {
            b.add_box(-0.7, 0.7, 3.0, 3.08, 6.0 + 18.0 * i as f64, 7.6 + 18.0 * i as f64, LAMP, mat::GLOW);
        }
        b.add_box(-2.0, 2.0, 3.35, 3.55, l - 0.1, l + 0.1, neon, mat::GLOW);
    });
    let n = (len / 27.0).ceil() as usize;
    for i in 1..=n {
        let f = (i as f64 - 0.35) / n as f64;
        let (z, y, g) = (len * f, y0 + (y1 - y0) * f - 0.1, g0 + (g1 - g0) * f);
        let tall = y - g;
        if tall < 2.5 { continue }
        let foot = 1.9 + 0.13 * tall;
        let p = |s: f64, e: f64, t: f64| [s * (foot + (1.9 - foot) * t), g + tall * t, z + e * (0.6 + tall * 0.03) * (1.0 - t)];
        for s in [-1.0, 1.0] {
            soft(b, (s * foot - 1.0, s * foot + 1.0), (g - 0.8, g + 0.4), (z - 1.6 - tall * 0.03, z + 1.6 + tall * 0.03), 0.15, BASE, mat::PAINT);
            for e in [-1.0, 1.0] { tube(b, p(s, e, 0.0), p(s, e, 1.0), 0.22, 7, STEEL, mat::PAINT); }
        }
        let k = (tall / 7.0).ceil() as usize;
        for j in 0..k {
            let (a, c) = (j as f64 / k as f64, (j + 1) as f64 / k as f64);
            for e in [-1.0, 1.0] {
                b.add_strut(p(-1.0, e, a), p(1.0, e, c), 0.10, STEEL, mat::PAINT);
                b.add_strut(p(1.0, e, a), p(-1.0, e, c), 0.10, STEEL, mat::PAINT);
                b.add_strut(p(-1.0, e, c), p(1.0, e, c), 0.13, STEEL, mat::PAINT);
            }
        }
    }
    // Hopper it starts from
    let g = g0;
    lathe(b, (0.0, -1.0), &[(y0 + 0.9, 1.0), (y0 + 3.4, 3.2), (y0 + 3.9, 3.2), (y0 + 3.9, 2.9), (y0 + 2.6, 1.6), (y0 + 2.6, 0.02)], 4, NONE, YELLOW, mat::PAINT);
    for (x, z) in [(-2.4, -3.4), (2.4, -3.4), (2.4, 1.4), (-2.4, 1.4)] { b.add_strut([x, g - 0.6, z], [x, y0 + 3.5, z], 0.22, STEEL, mat::PAINT); }
}

/// Excavator with a wheel of buckets, on crawlers; the wheel ahead.
pub(crate) fn excavator(b: &mut LmBuilder) {
    for (x, z) in [(-8.0, -7.0), (8.0, -7.0), (0.0, 9.0)] {
        for s in [-1.0, 1.0] {
            let x = x + s * 2.6;
            // Track: links round a long oval
            let (r, l) = (1.7, 5.4);
            let at = |k: usize| {
                let u = k as f64 / 40.0 * (4.0 * l + TAU * r);
                let (a, c) = (2.0 * l, 2.0 * l + PI * r);
                if u < a { (r * 2.0, -l + u) } else if u < c { let t = (u - a) / r; (r + r * t.cos(), l + r * t.sin()) } else if u < c + a { (0.0, l - (u - c)) } else { let t = (u - c - a) / r; (r - r * t.cos(), -l - r * t.sin()) }
            };
            for k in 0..40 {
                let (p, q) = (at(k), at(k + 1));
                let o = b.up.scale(p.0 + q.0 - 2.0 * r).add(b.fwd.scale(if (p.1 + q.1).abs() > 2.0 * l { (p.1 + q.1) * 0.5 - l * p.1.signum() } else { 0.0 }));
                let v = [b.pt(x - 1.7, p.0, z + p.1), b.pt(x + 1.7, p.0, z + p.1), b.pt(x + 1.7, q.0, z + q.1), b.pt(x - 1.7, q.0, z + q.1)];
                let c = if k % 2 == 0 { [0.20, 0.20, 0.21] } else { DARK };
                sheet(b, v, o, c, mat::PAINT);
                // Its thickness, seen from the side
                let inner = |p: (f64, f64)| {
                    let (dy, dz) = (p.0 - r, (p.1.abs() - l).max(0.0) * p.1.signum());
                    let k = 1.0 - 0.36 / dy.hypot(dz).max(0.5);
                    (r + dy * k, p.1 - dz * (1.0 - k))
                };
                let (pi, qi) = (inner(p), inner(q));
                for e in [-1.7, 1.7] {
                    let v = [b.pt(x + e, p.0, z + p.1), b.pt(x + e, q.0, z + q.1), b.pt(x + e, qi.0, z + qi.1), b.pt(x + e, pi.0, z + pi.1)];
                    let o = b.right.scale(e);
                    sheet(b, v, o, c, mat::PAINT);
                }
            }
            for e in [-1.0, 1.0] {
                for j in 0..5 {
                    let c = [x + e * 1.45, r, z - l + l * 0.5 * j as f64];
                    turned(b, c, e * PI * 0.5, PI * 0.5, |b| lathe(b, (0.0, 0.0), &[(-0.6, 1.3), (0.12, 1.3), (0.17, 1.12), (0.1, 0.5), (0.25, 0.4), (0.26, 0.02)], 18, NONE, YELLOW, mat::PAINT));
                }
            }
            b.add_box(x - 1.2, x + 1.2, 1.2, 2.2, z - l, z + l, YELLOW, mat::PAINT);
        }
        soft(b, (x - 2.4, x + 2.4), (2.0, 5.0), (z - 2.2, z + 2.2), 0.3, YELLOW, mat::PAINT);
        b.add_strut([x, 4.2, z], [0.0, 6.4, 0.0], 0.9, YELLOW, mat::PAINT);
    }
    lathe(b, (0.0, 0.0), &[(5.0, 5.4), (6.4, 5.8), (7.4, 5.8), (7.5, 5.2), (8.6, 5.2), (8.7, 6.4), (9.4, 6.4), (9.5, 0.02)], 36, NONE, STEEL, mat::PAINT);
    b.add_box(-6.0, 6.0, 9.4, 10.4, -12.0, 8.0, YELLOW, mat::PAINT);
    soft(b, (-5.2, 5.2), (10.4, 16.0), (-10.0, -1.0), 0.4, PALE, mat::PAINT);
    for s in [-1.0, 1.0] { for i in 0..4 { let z = -8.8 + 2.2 * i as f64; b.add_box((s * 5.18f64).min(s * 5.26), (s * 5.18f64).max(s * 5.26), 12.6, 14.2, z, z + 1.4, WARM, mat::GLOW); } }
    // Mast and its ropes
    let head = [0.0, 40.0, -3.0];
    for s in [-1.0, 1.0] {
        tube(b, [s * 4.6, 10.4, 3.0], [s * 1.2, head[1], head[2]], 0.42, 8, YELLOW, mat::PAINT);
        tube(b, [s * 4.6, 10.4, -10.5], [s * 1.2, head[1], head[2]], 0.34, 8, YELLOW, mat::PAINT);
        for i in 1..6 {
            let t = i as f64 / 6.0;
            b.add_strut(mix([s * 4.6, 10.4, 3.0], [s * 1.2, 40.0, -3.0], t), mix([s * 4.6, 10.4, -10.5], [s * 1.2, 40.0, -3.0], t), 0.16, YELLOW, mat::PAINT);
            if s > 0.0 { b.add_strut(mix([4.6, 10.4, 3.0], [1.2, 40.0, -3.0], t), mix([-4.6, 10.4, 3.0], [-1.2, 40.0, -3.0], t), 0.16, YELLOW, mat::PAINT); }
        }
        for (z, y) in [(52.0, 14.4), (32.0, 15.4)] { tube(b, [s * 1.2, head[1], head[2]], [s * 1.8, y, z], 0.10, 5, DARK, mat::PAINT); }
        tube(b, [s * 1.2, head[1], head[2]], [s * 2.6, 17.0, -40.0], 0.12, 5, DARK, mat::PAINT);
    }
    b.add_box(-1.8, 1.8, 39.6, 40.8, -4.2, -1.8, YELLOW, mat::PAINT);
    beacon(b, 0.0, 40.8, -3.0);
    // Boom to the wheel, dipping a little; the belt runs in it
    turned(b, [0.0, 13.0, 4.0], 0.0, 0.055, |b| {
        truss(b, (-2.0, 2.0), (0.0, 3.6), (0.0, 50.0), 14, 0.24, YELLOW);
        b.add_box(-1.0, 1.0, 1.0, 1.1, -3.0, 48.0, DARK, mat::PAINT);
        for i in 0..24 { b.add_strut([0.0, 1.2, -2.0 + 2.0 * i as f64], [0.0, 1.2, 0.05 + 2.0 * i as f64], 0.35 + 0.15 * luck(i, 8), ORE, mat::SPOIL); }
        b.add_box(2.2, 3.3, 0.0, 0.1, 0.0, 46.0, STEEL, mat::PAINT);
        crate::works::rail(b, [3.3, 0.1, 0.0], [3.3, 0.1, 46.0], YELLOW);
        // Cabin of the one who digs
        soft(b, (-6.0, -2.4), (0.6, 4.2), (36.0, 41.0), 0.4, PALE, mat::PAINT);
        soft(b, (-5.7, -2.7), (1.8, 3.7), (40.7, 41.15), 0.15, WARM, mat::GLOW);
        soft(b, (-6.1, -5.8), (1.8, 3.7), (37.2, 40.2), 0.1, WARM, mat::GLOW);
        lamp(b, [-2.0, 4.2, 47.0]);
        lamp(b, [2.0, 4.2, 47.0]);
    });
    turned(b, [0.6, 9.2, 57.0], PI * 0.5, PI * 0.5, |b| {
        for y in [-1.3, 1.3] { turned(b, [0.0, y, 0.0], 0.0, 0.0, |b| hoop(b, 7.2, 0.22, 0.6, 48, YELLOW, mat::PAINT)); }
        lathe(b, (0.0, 0.0), &[(-2.4, 0.02), (-2.4, 1.3), (2.0, 1.3), (2.0, 0.02)], 20, NONE, STEEL, mat::PAINT);
        for k in 0..12 {
            let a = k as f64 / 12.0 * TAU;
            turned(b, [0.0; 3], a, 0.0, |b| {
                for y in [-1.3, 1.3] { b.add_strut([0.0, y * 0.8, 1.1], [0.0, y, 6.8], 0.22, YELLOW, mat::PAINT); }
                // Bucket with its teeth
                soft(b, (-1.2, 0.9), (-1.6, 1.6), (6.9, 9.0), 0.3, [0.34, 0.33, 0.32], mat::PAINT);
                b.add_box(-1.26, -1.18, -1.35, 1.35, 7.3, 8.7, [0.03, 0.03, 0.03], mat::INTERIOR);
                for j in 0..4 { b.add_strut([-1.0, -1.2 + 0.8 * j as f64, 8.8], [-1.9, -1.2 + 0.8 * j as f64, 9.2], 0.14, STEEL, mat::PAINT); }
            });
        }
    });
    // Ballast behind, and the boom that throws the soil aside
    turned(b, [0.0, 11.0, -11.0], PI, -0.09, |b| {
        truss(b, (-2.6, 2.6), (0.0, 3.4), (0.0, 30.0), 8, 0.24, YELLOW);
        b.add_box(-4.4, 4.4, -2.6, 4.0, 24.0, 32.0, [0.34, 0.34, 0.35], mat::HULL);
        for s in [-1.0, 1.0] { b.add_box((s * 4.4f64).min(s * 4.46), (s * 4.4f64).max(s * 4.46), 0.0, 1.0, 24.4, 31.6, RED.map(|c| c * 0.6), mat::PAINT); }
    });
    turned(b, [6.0, 8.0, -4.0], PI * 0.62, -0.10, |b| {
        truss(b, (-1.4, 1.4), (0.0, 2.4), (0.0, 38.0), 11, 0.17, YELLOW);
        b.add_box(-0.9, 0.9, 0.8, 0.9, 0.0, 38.5, DARK, mat::PAINT);
        lamp(b, [0.0, 2.7, 37.5]);
    });
}

/// Heap of spoil, `w` its radius: slopes at rest, furrowed, its foot run out over the ground.
pub(crate) fn heap(b: &mut LmBuilder, w: f64, salt: usize) {
    let (n, m) = (56usize, 14usize);
    let bump = |a: f64, k: f64, o: usize| (a * k + luck(o, salt) * TAU).sin();
    let at = |i: f64, j: f64| {
        let (a, t) = (j / n as f64 * TAU, i / m as f64);
        let wide = w * (1.0 + 0.07 * bump(a, 2.0, 1) + 0.05 * bump(a, 3.0, 2) + 0.025 * bump(a, 7.0, 3));
        // Straight slope, soft at the top and the foot
        let s = 1.0 - t;
        let y = w * 0.56 * ((s * s + 0.004).sqrt() - 0.063).max(0.0).min(0.83 + 0.10 * (s - 0.83).max(0.0)) * (1.0 + 0.05 * bump(a, 5.0, 4) * t);
        let y = y - w * 0.012 * (0.5 + 0.5 * bump(a, 23.0, 5)) * (t * (1.0 - t) * 4.0) - 0.4 * t.powi(8) * 2.0;
        [wide * t * a.cos(), y, wide * t * a.sin()]
    };
    let base = (b.verts.len() / 10) as u32;
    for i in 0..=m {
        for j in 0..=n {
            let (u, v) = (i as f64, j as f64);
            let e = |p: [f64; 3]| b.pt(p[0], p[1], p[2]);
            let (p, d1, d2) = (e(at(u, v)), e(at((u + 0.2).min(m as f64), v)).sub(e(at((u - 0.2).max(0.0), v))), e(at(u.max(0.2), v + 0.2)).sub(e(at(u.max(0.2), v - 0.2))));
            let k = d1.cross(d2);
            let k: DVec3 = if k.dot(b.up) < 0.0 { k.neg() } else { k };
            let k = if k.len_sq() < 1e-12 { b.up } else { k.normalize() };
            let c = 0.27 + 0.05 * luck(i * 60 + j % n, salt + 9) as f32;
            b.verts.extend_from_slice(&[p.x as f32, p.y as f32, p.z as f32, k.x as f32, k.y as f32, k.z as f32, c, c * 0.98, c * 0.95, mat::SPOIL]);
        }
    }
    let flip = b.fwd.cross(b.up).dot(b.right) > 0.0;
    let s = n as u32 + 1;
    for i in 0..m as u32 {
        for j in 0..n as u32 {
            let q = [base + i * s + j, base + i * s + j + 1, base + (i + 1) * s + j + 1, base + (i + 1) * s + j];
            if flip { b.indices.extend_from_slice(&[q[0], q[2], q[1], q[0], q[3], q[2]]) } else { b.indices.extend_from_slice(&[q[0], q[1], q[2], q[0], q[2], q[3]]) }
        }
    }
}

/// The rail that throws loads into orbit: a track through coils on trestles; `y` its height along `0..=1`.
pub(crate) fn launch_rail(b: &mut LmBuilder, len: f64, y: &dyn Fn(f64) -> f64, neon: Rgb) {
    let n = 44;
    let at = |x: f64, up: f64, t: f64| [x, y(t) + up, t * len];
    for i in 0..n {
        let (t0, t1) = (i as f64 / n as f64, (i + 1) as f64 / n as f64);
        let tm = 0.5 * (t0 + t1);
        for s in [-1.0, 1.0] {
            // Rail on its girder
            b.add_strut(at(s * 4.2, 0.0, t0), at(s * 4.2, 0.0, t1), 0.55, PALE, mat::PAINT);
            tube(b, at(s * 4.2, 0.85, t0), at(s * 4.2, 0.85, t1), 0.22, 6, STEEL, mat::PAINT);
            tube(b, at(s * 4.2, -4.6, t0), at(s * 4.2, -4.6, t1), 0.45, 8, STEEL, mat::PAINT);
            for k in 0..4 {
                let (a, c) = (t0 + (t1 - t0) * k as f64 / 4.0, t0 + (t1 - t0) * (k + 1) as f64 / 4.0);
                let (p, q) = if k % 2 == 0 { (at(s * 4.2, 0.0, a), at(s * 4.2, -4.6, c)) } else { (at(s * 4.2, -4.6, a), at(s * 4.2, 0.0, c)) };
                b.add_strut(p, q, 0.20, STEEL, mat::PAINT);
                b.add_strut(at(s * 4.2, 0.0, a), at(s * 4.2, -4.6, a), 0.18, STEEL, mat::PAINT);
                if s > 0.0 { b.add_strut(at(-4.2, -0.2, a), at(4.2, -0.2, a), 0.28, STEEL, mat::PAINT); }
            }
        }
        // Walkway
        b.add_strut(at(6.0, -0.4, t0), at(6.0, -0.4, t1), 0.10, STEEL, mat::PAINT);
        b.add_strut(at(7.0, -0.4, t0), at(7.0, -0.4, t1), 0.10, STEEL, mat::PAINT);
        let q = [at(5.0, -0.3, t0), at(7.0, -0.3, t0), at(7.0, -0.3, t1), at(5.0, -0.3, t1)].map(|p| b.pt(p[0], p[1], p[2]));
        let up = b.up;
        sheet(b, q, up, STEEL, mat::CORRUGATED);
        sheet(b, q, up.neg(), DARK, mat::PAINT);
        tube(b, at(7.0, 0.8, t0), at(7.0, 0.8, t1), 0.05, 4, YELLOW, mat::PAINT);
        for k in 0..4 { let t = t0 + (t1 - t0) * k as f64 / 4.0; b.add_strut(at(7.0, -0.4, t), at(7.0, 0.8, t), 0.05, YELLOW, mat::PAINT); }
        // Coil, square to the track
        let e = 1e-3;
        let slope = ((y(t0 + e) - y((t0 - e).max(0.0))) / ((t0 + e - (t0 - e).max(0.0)) * len)).atan();
        turned(b, at(0.0, 3.0, t0), 0.0, PI * 0.5 - slope, |b| {
            hoop(b, 13.0, 1.5, 1.3, 40, PALE, mat::HULL);
            for s in [-1.0, 1.0] { turned(b, [0.0, s * 1.7, 0.0], 0.0, 0.0, |b| hoop(b, 13.0, 0.3, 0.8, 40, GOLD, mat::FOIL)); }
            if i % 4 == 0 { hoop(b, 11.72, 0.35, 0.10, 40, neon, mat::GLOW); }
            for k in 0..8 {
                turned(b, [0.0; 3], (k as f64 + 0.5) / 8.0 * TAU, 0.0, |b| {
                    soft(b, (-1.5, 1.5), (-1.9, 1.9), (13.6, 15.4), 0.25, if k % 2 == 0 { STEEL } else { DARK }, mat::PAINT);
                });
            }
        });
        // Trestle under every other field
        if i % 2 != 0 { continue }
        let tall = y(tm) - 4.6 + 1.0;
        let spread = 3.0 + 0.06 * tall;
        let foot = 6.0 + 0.16 * tall;
        let p = |s: f64, e: f64, u: f64| [s * (foot + (4.2 - foot) * u), -1.0 + tall * u, tm * len + e * spread * (1.0 - u * 0.7)];
        let k = (tall / 13.0).ceil().max(1.0) as usize;
        for s in [-1.0, 1.0] {
            soft(b, (s * foot - 2.0, s * foot + 2.0), (-1.4, 0.9), (tm * len - spread - 1.6, tm * len + spread + 1.6), 0.3, BASE, mat::PAINT);
            for e in [-1.0, 1.0] { tube(b, p(s, e, 0.0), p(s, e, 1.0), 0.42 + 0.002 * tall, 8, STEEL, mat::PAINT); }
        }
        for j in 0..k {
            let (a, c) = (j as f64 / k as f64, (j + 1) as f64 / k as f64);
            for o in [-1.0, 1.0] {
                for (p0, p1, q0, q1) in [(p(o, -1.0, a), p(o, 1.0, c), p(o, 1.0, a), p(o, -1.0, c)), (p(-1.0, o, a), p(1.0, o, c), p(1.0, o, a), p(-1.0, o, c))] {
                    b.add_strut(p0, p1, 0.18, STEEL, mat::PAINT);
                    b.add_strut(q0, q1, 0.18, STEEL, mat::PAINT);
                    b.add_strut(p1, q1, 0.24, STEEL, mat::PAINT);
                }
            }
        }
        // Banks of current beside the track
        if i % 4 == 0 {
            let x = foot + 9.0;
            for z in [-7.0, 0.0, 7.0] {
                soft(b, (x - 3.0, x + 3.0), (-0.4, 4.8), (tm * len + z - 2.6, tm * len + z + 2.6), 0.25, PALE, mat::PAINT);
                b.add_box(x - 3.06, x - 2.98, 3.2, 3.7, tm * len + z - 2.0, tm * len + z + 2.0, neon, mat::GLOW);
                for e in [-1.0, 1.0] { lathe(b, (x + e, tm * len + z), &[(4.8, 0.4), (5.2, 0.7), (5.6, 0.4), (6.0, 0.7), (6.4, 0.4), (6.8, 0.2), (6.9, 0.02)], 10, NONE, [0.42, 0.22, 0.14], mat::PAINT); }
            }
            tube(b, [x - 2.0, 6.8, tm * len], [6.0, y(tm) - 3.0, tm * len], 0.16, 6, DARK, mat::PAINT);
        }
    }
    beacon(b, 0.0, y(1.0) + 17.0, len - len / n as f64);
    // A load on its sled, and the hall it came from
    turned(b, [0.0, y(0.03) + 1.0, 0.03 * len], 0.0, 0.0, |b| {
        b.add_box(-4.8, 4.8, 0.0, 0.9, -7.0, 7.0, YELLOW, mat::PAINT);
        lathe(b, (0.0, 0.0), &[(0.9, 3.0), (1.1, 3.4), (4.6, 3.4), (5.4, 2.6), (5.6, 0.02)], 28, NONE, PALE, mat::PAINT);
        lathe(b, (0.0, 0.0), &[(2.4, 3.46), (3.0, 3.46)], 28, NONE, neon, mat::GLOW);
    });
    turned(b, [0.0, 0.0, -34.0], 0.0, 0.0, |b| shed(b, 22.0, 14.0, 24.0, PALE, neon));
}
