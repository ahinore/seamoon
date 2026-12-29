//! Railway stations as they look. Floors, stairs, walls that stop people, and everything about the ways through them
//! are those of `station`; this draws the building on them in the manner of the town.

use crate::alley::{ASHLAR, BOARDS, BRICK, OFFICE};
use crate::landmarks::LmBuilder;
use crate::monuments::{gable, lathe, mul, sheet, Face};
use crate::station::FLOOR_Y;
use crate::works::{rail, tube, windows};

type Rgb = [f32; 3];

const TAU: f64 = std::f64::consts::TAU;
const NONE: (f64, f64) = (0.0, 0.0);
const WHITE: Rgb = [0.70, 0.70, 0.68];
const STEEL: Rgb = [0.22, 0.24, 0.26];
const CONCRETE: Rgb = [0.40, 0.395, 0.375];
const LAMP: Rgb = [1.0, 0.92, 0.76];
const TIMBER: Rgb = [0.31, 0.21, 0.13];

/// Wall, its material, trim, roof.
fn manner(culture: usize) -> (Rgb, f32, Rgb, Rgb) {
    match culture {
        0 => ([0.60, 0.57, 0.50], 0.0, [0.20, 0.13, 0.085], [0.13, 0.145, 0.155]),
        1 => ([0.58, 0.46, 0.31], ASHLAR, [0.64, 0.56, 0.42], [0.08, 0.27, 0.29]),
        2 => ([0.52, 0.34, 0.22], ASHLAR, [0.60, 0.50, 0.36], [0.36, 0.13, 0.08]),
        3 => ([0.34, 0.12, 0.085], BRICK, [0.62, 0.59, 0.52], [0.11, 0.12, 0.13]),
        4 => ([0.62, 0.45, 0.21], 0.0, [0.66, 0.62, 0.52], [0.38, 0.12, 0.065]),
        5 => ([0.39, 0.165, 0.11], BRICK, [0.56, 0.51, 0.42], [0.10, 0.20, 0.17]),
        6 => ([0.50, 0.33, 0.20], 0.0, [0.27, 0.17, 0.10], [0.36, 0.28, 0.17]),
        _ => ([0.66, 0.66, 0.62], BOARDS, [0.12, 0.25, 0.32], [0.17, 0.30, 0.33]),
    }
}

pub(crate) fn build(b: &mut LmBuilder, central: bool, culture: usize, (half_l, x0, bz, ceil): (f64, f64, f64, f64), name: f64) {
    let (wall, mark, trim, roof) = manner(culture);
    let x1 = -6.43;
    platforms(b, half_l, trim);
    bridge(b, roof);
    let f = FLOOR_Y;
    let mid = 0.5 * (x0 + x1);
    let deep = 0.5 * (x1 - x0);
    // Plinth, floor of flags, tactile line
    b.add_box(x0, x1, -3.5, f - 0.02, -bz, bz, [0.36, 0.345, 0.31], ASHLAR);
    b.add_box(x0 - 0.08, x1, f - 0.22, f, -bz - 0.08, bz + 0.08, CONCRETE, 0.0);
    let n = (bz / 0.75).round() as i32;
    let up = b.up;
    for i in 0..n * 2 {
        for j in 0..(deep / 0.75) as i32 * 2 {
            let (w, d) = (bz / n as f64, deep / ((deep / 0.75) as i32) as f64);
            let (z, x) = (-bz + w * i as f64, x0 + d * j as f64);
            let q = [b.pt(x + 0.01, f + 0.012, z + 0.01), b.pt(x + d - 0.01, f + 0.012, z + 0.01), b.pt(x + d - 0.01, f + 0.012, z + w - 0.01), b.pt(x + 0.01, f + 0.012, z + w - 0.01)];
            sheet(b, q, up, if (i + j) % 2 == 0 { [0.50, 0.47, 0.41] } else { [0.44, 0.41, 0.355] }, 0.0);
        }
    }
    b.add_box(x0 - 0.2, x1, f, f + 0.02, -0.16, 0.16, [0.55, 0.39, 0.05], 0.0);
    // End walls, plastered inside
    for m in [-1.0, 1.0] {
        let g = Face { x: mid, z: m * bz, nx: 0.0, nz: m };
        g.slab(b, (-deep, deep), (f, ceil), (-0.3, 0.0), wall, mark);
        g.slab(b, (-deep + 0.3, deep - 0.3), (f, ceil), (-0.32, -0.3), [0.62, 0.59, 0.52], 0.0);
        g.slab(b, (-deep + 0.3, deep - 0.3), (f, f + 1.1), (-0.36, -0.32), TIMBER, BOARDS);
        g.slab(b, (-deep - 0.05, deep + 0.05), (f, f + 0.5), (0.0, 0.07), trim, 0.0);
        // False windows with a frame: a room of the staff behind them
        for a in if central { &[-3.0, 0.0, 3.0][..] } else { &[-1.7, 1.7][..] } { frame(b, g, *a, 1.6, (f + 1.0, f + 3.0), f, trim, *a as i32 + 5); }
    }
    // Long walls: piers and arched bays to see through
    let top = f + 3.1;
    for (a, d, door) in [(x0, -1.0, 2.6), (x1, 1.0, 2.2)] {
        let g = Face { x: a, z: 0.0, nx: d, nz: 0.0 };
        g.slab(b, (-bz, bz), (top, ceil), (-0.3, 0.0), wall, mark);
        g.slab(b, (-bz - 0.1, bz + 0.1), (top + 0.55, top + 0.7), (0.0, 0.12), trim, 0.0);
        for m in [-1.0, 1.0] {
            let span = |p: f64, q: f64| if m < 0.0 { (-q, -p) } else { (p, q) };
            g.slab(b, span(door, bz), (f, f + 0.85), (-0.3, 0.0), wall, mark);
            g.slab(b, span(door, bz), (f + 0.85, f + 0.95), (-0.36, 0.08), trim, 0.0);
            let n = ((bz - door) / 2.6).round().max(1.0) as i32;
            let w = (bz - door - 0.36) / n as f64;
            for k in 0..=n {
                let c = door + w * k as f64;
                g.slab(b, span(c, c + 0.36), (f, top + 0.55), (-0.33, 0.06), wall, mark);
                g.slab(b, span(c - 0.05, c + 0.41), (top - 0.35, top - 0.20), (-0.36, 0.11), trim, 0.0);
                g.slab(b, span(c - 0.05, c + 0.41), (f, f + 0.35), (-0.36, 0.11), trim, 0.0);
                if k < n {
                    // Spandrels make the head of the bay round; bars
                    let (p, q) = (c + 0.36, c + w);
                    let (e, r) = (0.5 * (p + q), 0.5 * (q - p));
                    for i in 0..10 {
                        let t = |i: i32| { let u = i as f64 / 10.0 * std::f64::consts::PI; (e - r * u.cos(), top - 0.62 + 0.62 * u.sin()) };
                        let (s, v) = (t(i), t(i + 1));
                        for o in [0.0, -0.3] {
                            let q = [g.pt(b, m * s.0, s.1, o), g.pt(b, m * v.0, v.1, o), g.pt(b, m * v.0, top, o), g.pt(b, m * s.0, top, o)];
                            let out = g.out(b).scale(if o < 0.0 { -1.0 } else { 1.0 });
                            sheet(b, q, out, wall, mark);
                        }
                        let q = [g.pt(b, m * s.0, s.1, 0.0), g.pt(b, m * v.0, v.1, 0.0), g.pt(b, m * v.0, v.1, -0.3), g.pt(b, m * s.0, s.1, -0.3)];
                        sheet(b, q, up.neg(), trim, 0.0);
                        g.strut(b, [m * s.0, s.1, 0.03], [m * v.0, v.1, 0.03], 0.055, trim);
                    }
                    for u in [0.0, r * 0.62, -r * 0.62] { g.slab(b, (m * (e + u) - 0.022, m * (e + u) + 0.022), (f + 0.95, top - 0.62 + 0.62 * (1.0 - (u / r).powi(2)).sqrt()), (-0.18, -0.12), STEEL, 0.0); }
                    g.slab(b, span(p, q), (top - 0.66, top - 0.61), (-0.18, -0.12), STEEL, 0.0);
                }
            }
        }
        // Lanterns beside the way in
        for z in [-door - 0.18, door + 0.18] {
            g.slab(b, (z - 0.03, z + 0.03), (top - 0.62, top - 0.56), (0.0, 0.36), STEEL, 0.0);
            let p = g.at(z, 0.34);
            lathe(b, p, &[(top - 1.02, 0.07), (top - 0.66, 0.11)], 8, NONE, LAMP, 1.0);
            lathe(b, p, &[(top - 0.66, 0.16), (top - 0.54, 0.03)], 8, NONE, STEEL, 0.0);
        }
    }
    // Ceiling with beams
    b.add_box(x0 + 0.05, x1 - 0.05, ceil, ceil + 0.2, -bz + 0.05, bz - 0.05, [0.60, 0.57, 0.50], 0.0);
    let k = (bz / 1.6).round() as i32;
    for i in 1..2 * k { let z = -bz + bz / k as f64 * i as f64; if (z / 3.2 - ((-bz + 2.2) / 3.2)).fract().abs() > 0.12 { b.add_box(x0 + 0.3, x1 - 0.3, ceil - 0.22, ceil, z - 0.08, z + 0.08, TIMBER, 0.0); } }
    // Canopy over the steps, hung from rods
    let g = Face { x: x0, z: 0.0, nx: -1.0, nz: 0.0 };
    let y = f + 4.22;
    let q = [g.pt(b, -3.7, y + 0.35, 0.0), g.pt(b, 3.7, y + 0.35, 0.0), g.pt(b, 3.7, y, 3.4), g.pt(b, -3.7, y, 3.4)];
    sheet(b, q, up, roof, BOARDS);
    sheet(b, q.map(|p| p.sub(up.scale(0.12))), up.neg(), WHITE, 0.0);
    g.slab(b, (-3.75, 3.75), (y - 0.2, y + 0.06), (3.36, 3.46), trim, 0.0);
    for a in [-3.7, -1.25, 1.25, 3.7] { g.strut(b, [a, y + 0.32 - 0.12, 0.0], [a, y - 0.08, 3.4], 0.05, STEEL); }
    for a in [-3.4, 3.4] { g.strut(b, [a, y + 0.02, 3.2], [a, y + 1.7, 0.02], 0.025, STEEL); }
    for a in [-2.0, 0.0, 2.0] { g.slab(b, (a - 0.2, a + 0.2), (y + 0.02, y + 0.07), (1.6, 2.0), LAMP, 1.0); }
    // Rails down the steps
    for z in [-3.45, 3.45] {
        let slope = 0.2 / 0.36;
        rail(b, [x0, f, z], [x0 - 4.6, f - 4.6 * slope, z], STEEL);
        b.add_box(x0 - 0.16, x0, f - 2.4, f + 1.1, z - 0.08, z + 0.08, trim, 0.0);
    }
    if central { upper(b, x0, x1, bz, ceil, (wall, mark, trim, roof), culture, name * 0.5) } else {
        // Country station: a gable roof with wide eaves and a clock
        b.add_box(x0, x1, ceil, ceil + 0.7, -bz, bz, wall, mark);
        for m in [-1.0, 1.0] { b.add_box(x0 - 0.04, x1 + 0.04, ceil + 0.05, ceil + 0.2, m * bz - 0.05, m * bz + 0.05, trim, 0.0); }
        gable(b, Face { x: mid, z: 0.0, nx: 0.0, nz: 1.0 }, deep, (-bz, bz), (ceil + 0.7, ceil + 3.3), 0.95, roof, wall, mark);
        for i in 0..=8 { let z = -bz + bz * i as f64 / 4.0; for (x, s) in [(x0, -1.0), (x1, 1.0)] { b.add_strut([x, ceil + 0.05, z], [x + s * 0.85, ceil + 0.38, z], 0.045, trim, 0.0); } }
        b.add_box(mid - 1.6, mid - 0.9, ceil + 1.6, ceil + 4.3, -bz * 0.55, -bz * 0.55 + 0.7, [0.36, 0.17, 0.12], BRICK);
        b.add_box(mid - 1.7, mid - 0.8, ceil + 4.3, ceil + 4.45, -bz * 0.55 - 0.1, -bz * 0.55 + 0.8, trim, 0.0);
        clock(b, Face { x: mid, z: bz + 0.02, nx: 0.0, nz: 1.0 }, ceil + 1.5, 0.55, trim);
        clock(b, Face { x: mid, z: -bz - 0.02, nx: 0.0, nz: -1.0 }, ceil + 1.5, 0.55, trim);
    }
}

/// Window in a moulded frame.
#[allow(clippy::too_many_arguments)]
fn frame(b: &mut LmBuilder, g: Face, a: f64, w: f64, y: (f64, f64), floor: f64, trim: Rgb, seed: i32) {
    windows(b, g, (a - w * 0.5, a + w * 0.5), y, floor, 2, OFFICE, seed);
    for e in [a - w * 0.5 - 0.1, a + w * 0.5 + 0.1] { g.slab(b, (e - 0.1, e + 0.1), (y.0 - 0.1, y.1 + 0.1), (0.0, 0.10), trim, 0.0); }
    g.slab(b, (a - w * 0.5 - 0.3, a + w * 0.5 + 0.3), (y.1 + 0.1, y.1 + 0.32), (0.0, 0.18), trim, 0.0);
    g.slab(b, (a - w * 0.5 - 0.25, a + w * 0.5 + 0.25), (y.0 - 0.22, y.0 - 0.1), (0.0, 0.2), trim, 0.0);
}

fn clock(b: &mut LmBuilder, g: Face, y: f64, r: f64, rim: Rgb) {
    let n = g.out(b);
    let p = |k: f64, r: f64| { let (s, c) = (k / 24.0 * TAU).sin_cos(); (r * s, y + r * c) };
    for k in 0..24 {
        for (r0, r1, col, e, d) in [(0.0, r, [0.92, 0.89, 0.80], 0.55, 0.05), (r, r * 1.14, rim, 0.0, 0.09)] {
            let q = [p(k as f64, r0), p(k as f64 + 1.0, r0), p(k as f64 + 1.0, r1), p(k as f64, r1)].map(|v| g.pt(b, v.0, v.1, d));
            sheet(b, q, n, col, e);
        }
        if k % 2 == 0 { let (u, v) = (p(k as f64, r * 0.80), p(k as f64, r * 0.94)); g.strut(b, [u.0, u.1, 0.06], [v.0, v.1, 0.06], r * if k % 6 == 0 { 0.035 } else { 0.018 }, [0.03, 0.03, 0.03]); }
    }
    for (k, l, w) in [(20.3, 0.52, 0.045), (4.0, 0.78, 0.03)] { let v = p(k, r * l); g.strut(b, [0.0, y, 0.07], [v.0, v.1, 0.07], r * w, [0.03, 0.03, 0.03]); }
}

/// Storey, pediment and roof over the hall of a main station.
fn upper(b: &mut LmBuilder, x0: f64, x1: f64, bz: f64, ceil: f64, (wall, mark, trim, roof): (Rgb, f32, Rgb, Rgb), culture: usize, name: f64) {
    let (mid, deep) = (0.5 * (x0 + x1), 0.5 * (x1 - x0));
    let eave = 11.2;
    b.add_box(x0 + 0.02, x1 - 0.02, ceil + 0.2, eave, -bz + 0.02, bz - 0.02, wall, mark);
    for (g, w, n) in [(Face { x: x0, z: 0.0, nx: -1.0, nz: 0.0 }, bz, 9), (Face { x: x1, z: 0.0, nx: 1.0, nz: 0.0 }, bz, 9), (Face { x: mid, z: bz, nx: 0.0, nz: 1.0 }, deep, 3), (Face { x: mid, z: -bz, nx: 0.0, nz: -1.0 }, deep, 3)] {
        // String course, cornice on brackets
        for (y0, y1, d) in [(ceil + 0.15, ceil + 0.35, 0.16), (ceil + 0.35, ceil + 0.45, 0.24), (eave - 0.45, eave - 0.30, 0.18), (eave - 0.12, eave, 0.55), (eave - 0.22, eave - 0.12, 0.42)] { g.slab(b, (-w - d, w + d), (y0, y1), (-0.05, d), trim, 0.0); }
        let p = 2.0 * w / n as f64;
        for i in 0..n {
            let a = -w + p * (i as f64 + 0.5);
            frame(b, g, a, p * 0.52, (ceil + 1.15, eave - 1.35), ceil + 0.5, trim, i * 3 + n);
            // Round head over each window
            for k in 0..8 {
                let q = |k: i32| { let t = k as f64 / 8.0 * std::f64::consts::PI; (a - p * 0.33 * t.cos(), eave - 1.03 + 0.42 * t.sin()) };
                let (u, v) = (q(k), q(k + 1));
                g.strut(b, [u.0, u.1, 0.06], [v.0, v.1, 0.06], 0.07, trim);
            }
        }
        for i in 0..=n {
            let a = (-w + p * i as f64).clamp(-w + 0.3, w - 0.3);
            g.slab(b, (a - 0.3, a + 0.3), (ceil + 0.45, eave - 0.45), (0.0, 0.14), if mark == BRICK { wall } else { mul(wall, 1.05) }, mark);
            g.slab(b, (a - 0.38, a + 0.38), (eave - 0.75, eave - 0.45), (0.0, 0.22), trim, 0.0);
            g.slab(b, (a - 0.38, a + 0.38), (ceil + 0.45, ceil + 0.75), (0.0, 0.20), trim, 0.0);
        }
        let m = (w / 0.45) as i32;
        for i in -m..=m { let a = i as f64 * 0.45; g.slab(b, (a - 0.08, a + 0.08), (eave - 0.30, eave - 0.14), (0.0, 0.36), trim, 0.0); }
    }
    // Hipped roof, broken halfway like a mansard in the north and west
    let step = if matches!(culture, 3 | 5) { [(0.0, 0.0, 0.6), (2.6, 1.3, 0.0), (3.6, 3.6, 0.0)] } else { [(0.0, 0.0, 0.6), (1.3, 1.9, 0.0), (2.9, 4.4, 0.0)] };
    let at = |i: usize| { let (h, inset, over) = step[i]; (deep + over - inset, bz + over - inset, eave + h) };
    for i in 0..2 {
        let (p, q) = (at(i), at(i + 1));
        for (sx, sz) in [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)] {
            let c = |r: (f64, f64, f64), e: f64| if sx != 0.0 { b.pt(mid + sx * r.0, r.2, e * r.1) } else { b.pt(mid + e * r.0, r.2, sz * r.1) };
            let k = [c(p, -1.0), c(p, 1.0), c(q, 1.0), c(q, -1.0)];
            let out = b.up.scale(1.2).add(b.right.scale(sx)).add(b.fwd.scale(sz));
            sheet(b, k, out, roof, BOARDS);
        }
        for (e, f) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] { b.add_strut([mid + e * p.0, p.2, f * p.1], [mid + e * q.0, q.2, f * q.1], 0.09, mul(trim, 0.8), 0.0); }
    }
    let t = at(2);
    b.add_box(mid - t.0, mid + t.0, t.2 - 0.2, t.2 + 0.05, -t.1, t.1, mul(roof, 0.8), 0.0);
    rail(b, [mid - t.0, t.2, -t.1], [mid - t.0, t.2, t.1], STEEL);
    rail(b, [mid + t.0, t.2, -t.1], [mid + t.0, t.2, t.1], STEEL);
    // Middle bay that rises in front: name of the station, clock
    let g = Face { x: x0 - 0.28, z: 0.0, nx: -1.0, nz: 0.0 };
    g.slab(b, (-4.4, 4.4), (eave - 0.1, eave + 3.9), (-2.4, 0.0), wall, mark);
    for a in [-4.1, 4.1] { g.slab(b, (a - 0.35, a + 0.35), (eave, eave + 3.9), (0.0, 0.16), trim, 0.0); lathe(b, g.at(a, -0.3), &[(eave + 4.1, 0.40), (eave + 4.4, 0.28), (eave + 4.8, 0.36), (eave + 5.2, 0.24), (eave + 5.6, 0.03)], 12, NONE, trim, 0.0); }
    g.slab(b, (-4.7, 4.7), (eave + 3.85, eave + 4.1), (-2.5, 0.36), trim, 0.0);
    // Segmental gable
    for k in 0..12 {
        let q = |k: i32| { let u = k as f64 / 6.0 - 1.0; (3.7 * u, eave + 4.1 + 2.7 * (1.0 - u * u).max(0.0).sqrt()) };
        let (u, v) = (q(k), q(k + 1));
        for (o, s) in [(0.0, 1.0), (-1.6, -1.0)] { let c = [g.pt(b, u.0, eave + 4.1, o), g.pt(b, v.0, eave + 4.1, o), g.pt(b, v.0, v.1, o), g.pt(b, u.0, u.1, o)]; let n = g.out(b).scale(s); sheet(b, c, n, wall, mark); }
        let c = [g.pt(b, u.0, u.1, 0.18), g.pt(b, v.0, v.1, 0.18), g.pt(b, v.0, v.1, -1.7), g.pt(b, u.0, u.1, -1.7)];
        let up = b.up.add(b.fwd.scale(-(u.0 + v.0) * 0.15));
        sheet(b, c, up, roof, 0.0);
        g.strut(b, [u.0, u.1, 0.08], [v.0, v.1, 0.08], 0.13, trim);
    }
    clock(b, g, eave + 5.25, 1.0, trim);
    // Board behind the lettering of `station`
    let g = Face { x: x0, z: 0.0, nx: -1.0, nz: 0.0 };
    g.slab(b, (-name - 0.25, name + 0.25), (12.55, 14.65), (0.2, 0.62), trim, 0.0);
    g.slab(b, (-name - 0.1, name + 0.1), (12.72, 14.48), (0.6, 0.98), [0.92, 0.86, 0.68], 0.8);
}

fn platforms(b: &mut LmBuilder, half_l: f64, trim: Rgb) {
    let f = FLOOR_Y;
    let up = b.up;
    for m in [-1.0, 1.0] {
        let x = |a: f64, c: f64| if m < 0.0 { (-c, -a) } else { (a, c) };
        let mut put = |a: f64, c: f64, y0: f64, y1: f64, z0: f64, z1: f64, col: Rgb, e: f32| { let (p, q) = x(a, c); b.add_box(p, q, y0, y1, z0, z1, col, e) };
        put(1.74, 6.43, -3.5, f - 0.002, -half_l, half_l, [0.36, 0.355, 0.335], ASHLAR);
        put(1.62, 2.05, f - 0.16, f, -half_l, half_l, [0.55, 0.545, 0.52], 0.0);
        put(1.62, 1.72, f, f + 0.006, -half_l, half_l, WHITE, 0.0);
        // Paving, studs of the warning line
        let n = (half_l / 0.6) as i32;
        for i in 0..2 * n {
            let w = half_l / n as f64;
            let z = -half_l + w * i as f64;
            for j in 0..7 {
                let a = 2.55 + 0.55 * j as f64;
                let (p, q) = x(a + 0.006, a + 0.544);
                let c = [b.pt(p, f + 0.004, z + 0.006), b.pt(q, f + 0.004, z + 0.006), b.pt(q, f + 0.004, z + w - 0.006), b.pt(p, f + 0.004, z + w - 0.006)];
                let v = 0.94 + 0.12 * crate::noise::hash3a(i, j, m as i32, 77) as f32;
                sheet(b, c, up, [0.42 * v, 0.41 * v, 0.385 * v], 0.0);
            }
            let (p, q) = x(2.08, 2.5);
            let c = [b.pt(p, f + 0.012, z + 0.02), b.pt(q, f + 0.012, z + 0.02), b.pt(q, f + 0.012, z + w - 0.02), b.pt(p, f + 0.012, z + w - 0.02)];
            sheet(b, c, up, [0.56, 0.39, 0.045], 0.0);
            for s in [2.16, 2.29, 2.42] { let p = m * s; b.add_box(p - 0.025, p + 0.025, f + 0.012, f + 0.022, z + 0.05, z + w - 0.05, [0.60, 0.43, 0.06], 0.0); }
        }
        // Roof like open wings: high at both edges, a gutter over the columns
        for (z0, z1, wide) in [(-half_l + 1.0, -2.0, 6.75), (3.4, 10.4, 4.95), (10.4, half_l - 1.0, 6.75)] {
            let line = [(1.85, 5.85), (3.1, 5.52), (4.4, 5.36), (5.6, 5.52), (6.75, 5.84)];
            for w in line.windows(2) {
                if w[1].0 > wide + 0.7 { continue }
                let (a, c) = (w[0], w[1]);
                let q = |d: f64| [b.pt(m * a.0, a.1 + d, z0), b.pt(m * c.0, c.1 + d, z0), b.pt(m * c.0, c.1 + d, z1), b.pt(m * a.0, a.1 + d, z1)];
                let (hi, lo) = (q(0.10), q(0.0));
                sheet(b, hi, up, [0.34, 0.36, 0.37], BOARDS);
                sheet(b, lo, up.neg(), [0.58, 0.58, 0.56], BOARDS);
                for (z, s) in [(0usize, -1.0), (3, 1.0)] { let k = [lo[z], lo[if z == 0 { 1 } else { 2 }], hi[if z == 0 { 1 } else { 2 }], hi[z]]; let n = b.fwd.scale(s); sheet(b, k, n, trim, 0.0); }
                let k = ((z1 - z0) / 1.9).round().max(1.0) as i32;
                for i in 0..=k { let z = z0 + (z1 - z0) * i as f64 / k as f64; b.add_strut([m * a.0, a.1 - 0.06, z], [m * c.0, c.1 - 0.06, z], 0.045, STEEL, 0.0); }
            }
            b.add_box(m * 1.86 - 0.04, m * 1.86 + 0.04, 5.72, 5.98, z0, z1, trim, 0.0);
            if wide > 6.0 { b.add_box(m * 6.75 - 0.04, m * 6.75 + 0.04, 5.72, 5.96, z0, z1, trim, 0.0); }
            tube(b, [m * 4.4, 5.24, z0], [m * 4.4, 5.24, z1], 0.09, 8, STEEL, 0.0);
            let k = ((z1 - z0) / 3.4).round().max(1.0) as i32;
            for i in 0..k { let z = z0 + (z1 - z0) * (i as f64 + 0.5) / k as f64; b.add_box(m * 3.4 - 0.07, m * 3.4 + 0.07, 5.22, 5.30, z - 0.65, z + 0.65, LAMP, 1.0); for e in [-0.5, 0.5] { b.add_strut([m * 3.4, 5.3, z + e], [m * 3.4, 5.5, z + e], 0.012, STEEL, 0.0); } }
        }
        for z in [-half_l * 0.72, -half_l * 0.26, half_l * 0.72] {
            let c = (m * 4.4, z);
            lathe(b, c, &[(f, 0.24), (f + 0.16, 0.24), (f + 0.2, 0.15), (f + 0.9, 0.13), (f + 0.94, 0.17), (f + 1.0, 0.12), (4.4, 0.105), (4.5, 0.17), (4.6, 0.12), (5.25, 0.12)], 16, (8.0, 0.02), trim, 0.0);
            for s in [-1.0, 1.0] {
                // Curved brackets
                for i in 0..5 { let p = |i: i32| { let t = i as f64 / 5.0; [c.0 + s * 1.5 * t, 4.35 + 1.05 * (1.0 - (1.0 - t).powi(2)), z] }; b.add_strut(p(i), p(i + 1), 0.05, trim, 0.0); let q = |i: i32| { let t = i as f64 / 5.0; [c.0, 4.35 + 0.9 * (1.0 - (1.0 - t).powi(2)), z + s * 1.3 * t] }; b.add_strut(q(i), q(i + 1), 0.045, trim, 0.0); }
            }
        }
        // Benches of slats
        for z in [-half_l * 0.60, half_l * 0.80] {
            for k in 0..4 { let a = m * (5.58 + 0.12 * k as f64); b.add_box(a - 0.045, a + 0.045, f + 0.43, f + 0.46, z - 1.1, z + 1.1, TIMBER, 0.0); }
            for k in 0..4 { let a = m * (6.02 + 0.022 * k as f64); b.add_box(a - 0.02, a + 0.02, f + 0.52 + 0.12 * k as f64, f + 0.61 + 0.12 * k as f64, z - 1.1, z + 1.1, TIMBER, 0.0); }
            for l in [-0.95, 0.0, 0.95] { b.add_strut([m * 5.6, f, z + l], [m * 5.58, f + 0.42, z + l], 0.025, STEEL, 0.0); b.add_strut([m * 5.55, f + 0.41, z + l], [m * 6.0, f + 0.41, z + l], 0.022, STEEL, 0.0); b.add_strut([m * 6.02, f, z + l], [m * 6.1, f + 0.98, z + l], 0.025, STEEL, 0.0); }
        }
        // Drinks
        for (k, col) in [[0.50, 0.045, 0.035], [0.05, 0.13, 0.36]].into_iter().enumerate() {
            let z = half_l * 0.80 + 1.75 + k as f64 * 1.1;
            let (p, q) = x(5.62, 6.35);
            b.add_box(p, q, f + 0.06, f + 1.85, z - 0.5, z + 0.5, col, 0.0);
            let g = Face { x: m * 5.62, z, nx: -m, nz: 0.0 };
            g.slab(b, (-0.44, 0.44), (f + 0.88, f + 1.76), (0.0, 0.02), [0.92, 0.97, 1.0], 14.0);
            g.slab(b, (-0.36, 0.36), (f + 0.22, f + 0.46), (0.0, 0.03), [0.03, 0.03, 0.035], 0.0);
            g.slab(b, (0.18, 0.40), (f + 0.56, f + 0.80), (0.0, 0.03), [0.45, 0.46, 0.47], 0.0);
            // Rows of buttons, rim of the display
            for y in [1.15, 1.44] {
                g.slab(b, (-0.44, 0.44), (f + y - 0.035, f + y), (0.0, 0.03), [0.60, 0.61, 0.62], 0.0);
                for i in 0..7 { let a = -0.40 + 0.12 * i as f64; g.slab(b, (a, a + 0.05), (f + y - 0.028, f + y - 0.008), (0.03, 0.036), [0.20, 0.42, 0.72], 0.0); }
            }
            for a in [-0.47, 0.47] { g.slab(b, (a - 0.03, a + 0.03), (f + 0.10, f + 1.82), (0.0, 0.035), col.map(|c| c * 0.72), 0.0); }
            // Behind: a sheet of steel with slots for the cooling, its lead, the feet
            let h = Face { x: m * 6.35, z, nx: m, nz: 0.0 };
            h.slab(b, (-0.46, 0.46), (f + 0.12, f + 1.80), (0.0, 0.012), [0.33, 0.34, 0.35], 0.0);
            h.slab(b, (-0.47, 0.47), (f + 0.92, f + 0.935), (0.012, 0.018), [0.16, 0.165, 0.17], 0.0);
            for i in 0..9 { let y = f + 0.24 + 0.065 * i as f64; h.slab(b, (-0.36, 0.36), (y, y + 0.032), (0.012, 0.02), [0.055, 0.055, 0.06], 0.0); }
            h.slab(b, (0.12, 0.38), (f + 1.42, f + 1.62), (0.012, 0.018), [0.62, 0.62, 0.58], 0.0);
            h.strut(b, [-0.38, f + 0.30, 0.03], [-0.38, f, 0.05], 0.014, [0.04, 0.04, 0.045]);
            for a in [-0.42, 0.42] { h.slab(b, (a - 0.05, a + 0.05), (f, f + 0.07), (-0.68, -0.05), [0.12, 0.12, 0.125], 0.0); }
        }
        // Stairs to the bridge: handrails on posts, closed string
        let (lo, hi) = ([10.0, f], [3.4, 5.5]);
        for a in [5.05, 6.40] {
            let p = |t: f64, h: f64| [m * a, lo[1] + (hi[1] - lo[1]) * t + h, lo[0] + (hi[0] - lo[0]) * t];
            for h in [0.95, 0.55] { b.add_strut(p(0.0, h), p(1.0, h), if h > 0.9 { 0.04 } else { 0.02 }, STEEL, 0.0); }
            for i in 0..=6 { let t = i as f64 / 6.0; b.add_strut(p(t, 0.0), p(t, 0.95), 0.025, STEEL, 0.0); }
            b.add_strut(p(0.0, 0.0), p(1.0, 0.0), 0.12, trim, 0.0);
        }
    }
}

/// Covered bridge over the track: girders, panels, bars, a curved roof.
fn bridge(b: &mut LmBuilder, roof: Rgb) {
    let (z0, z1, y) = (-1.2, 3.4, 5.5);
    b.add_box(-6.6, 6.6, y - 0.12, y, z0, z1, [0.42, 0.41, 0.39], 0.0);
    for z in [z0 + 0.06, z1 - 0.06] {
        b.add_box(-6.6, 6.6, y - 0.62, y - 0.12, z - 0.04, z + 0.04, STEEL, 0.0);
        for e in [y - 0.64, y - 0.14] { b.add_box(-6.6, 6.6, e, e + 0.05, z - 0.13, z + 0.13, STEEL, 0.0); }
        for i in 0..12 { let x = -6.4 + 12.8 * i as f64 / 11.0; b.add_box(x - 0.03, x + 0.03, y - 0.6, y - 0.14, z - 0.12, z + 0.12, STEEL, 0.0); }
    }
    let ends = [Face { x: -6.52, z: 1.1, nx: -1.0, nz: 0.0 }, Face { x: 6.52, z: 1.1, nx: 1.0, nz: 0.0 }];
    let sides = [(Face { x: 0.0, z: z0 + 0.08, nx: 0.0, nz: -1.0 }, 6.6), (Face { x: 0.0, z: z1 - 0.08, nx: 0.0, nz: 1.0 }, 5.05), (ends[0], 2.3), (ends[1], 2.3)];
    for (g, w) in sides {
        g.slab(b, (-w, w), (y, 6.5), (-0.04, 0.04), [0.52, 0.53, 0.52], BOARDS);
        g.slab(b, (-w, w), (6.5, 6.6), (-0.07, 0.07), STEEL, 0.0);
        g.slab(b, (-w, w), (7.75, 8.2), (-0.05, 0.05), [0.52, 0.53, 0.52], BOARDS);
        g.slab(b, (-w, w), (7.17, 7.21), (-0.02, 0.02), STEEL, 0.0);
        let n = (w * 2.0 / 1.1).round() as i32;
        for i in 0..=n { let a = -w + 0.05 + (2.0 * w - 0.1) * i as f64 / n as f64; let t = if i % 2 == 0 { 0.05 } else { 0.02 }; g.slab(b, (a - t, a + t), (6.55, 7.78), (-t, t), STEEL, 0.0); }
    }
    let up = b.up;
    for i in 0..10 {
        let p = |i: i32| { let t = i as f64 / 5.0 - 1.0; (1.1 + 2.7 * t, 8.2 + 0.75 * (1.0 - t * t)) };
        let (u, v) = (p(i), p(i + 1));
        let q = [b.pt(-6.9, u.1, u.0), b.pt(6.9, u.1, u.0), b.pt(6.9, v.1, v.0), b.pt(-6.9, v.1, v.0)];
        let out = up.add(b.fwd.scale((u.0 + v.0 - 2.2) * 0.1));
        sheet(b, q, out, roof, BOARDS);
        sheet(b, q.map(|p| p.sub(up.scale(0.08))), out.neg(), WHITE, 0.0);
        for (x, s) in [(-6.9, -1.0), (6.9, 1.0)] { let q = [b.pt(x, 8.15, u.0), b.pt(x, 8.15, v.0), b.pt(x, v.1, v.0), b.pt(x, u.1, u.0)]; for o in [1.0, -1.0] { let n = b.right.scale(s * o); sheet(b, q, n, mul(roof, 0.8), 0.0); } }
    }
    for x in [-4.5, 0.0, 4.5] { b.add_box(x - 0.7, x + 0.7, 8.44, 8.52, 1.0, 1.2, LAMP, 1.0); }
}
