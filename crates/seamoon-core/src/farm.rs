//! Farm buildings and gear in detail: barns, silos, tunnels, tractor, bales, fish market, crops. The plain ones are
//! in `rural`, whose frame and outlines these keep.

use crate::alley::{ASHLAR, BOARDS, BRICK, FLAT, OFFICE};
use crate::landmarks::LmBuilder;
use crate::monuments::{gable, lathe, mul, sheet, Face};
use crate::noise::hash3a;
use crate::works::{rail, tube, windows};

type Rgb = [f32; 3];
type Ground<'a> = &'a dyn Fn(f64, f64) -> f64;

const TAU: f64 = std::f64::consts::TAU;
const PI: f64 = std::f64::consts::PI;
const NONE: (f64, f64) = (0.0, 0.0);
const WHITE: Rgb = [0.66, 0.65, 0.62];
const STEEL: Rgb = [0.36, 0.37, 0.38];
const DARK: Rgb = [0.05, 0.05, 0.05];
const STONE: Rgb = [0.38, 0.36, 0.32];
const TIMBER: Rgb = [0.29, 0.205, 0.13];
const LAMP: Rgb = [1.0, 0.88, 0.66];

fn luck(k: i32, s: i32) -> f64 { hash3a(k, s, 41, 5519) }

/// Lowest and highest ground under a block.
fn bed((r, f, hr, hf): (f64, f64, f64, f64), ground: Ground) -> (f64, f64) {
    let ys = [(-hr, -hf), (hr, -hf), (-hr, hf), (hr, hf), (0.0, 0.0)].map(|c| ground(r + c.0, f + c.1));
    (ys.iter().copied().fold(f64::MAX, f64::min), ys.iter().copied().fold(f64::MIN, f64::max))
}

/// Barn clad in boards; big ones have a broken roof, a hay loft and cross-braced doors, others are dwellings.
pub(crate) fn barn(b: &mut LmBuilder, (r, f, hr, hf, h): (f64, f64, f64, f64, f64), wall: Rgb, roof: Rgb, doors: bool, ground: Ground) {
    let (wall, roof) = (mul(wall, 0.74), mul(roof, 0.62));
    let (lo, hi) = bed((r, f, hr, hf), ground);
    let along = hr > hf;
    let (half, long) = if along { (hf, hr) } else { (hr, hf) };
    let ridge = if along { Face { x: r, z: f, nx: 1.0, nz: 0.0 } } else { Face { x: r, z: f, nx: 0.0, nz: 1.0 } };
    let eave = hi + h * if doors { 0.50 } else { 0.62 };
    b.add_box(r - hr - 0.08, r + hr + 0.08, lo - 0.6, hi + 0.35, f - hf - 0.08, f + hf + 0.08, STONE, ASHLAR);
    b.add_box(r - hr, r + hr, hi, eave, f - hf, f + hf, wall, if doors { BOARDS } else { 0.0 });
    if doors {
        // Broken roof
        let k = (half * 0.58, eave + (h - h * 0.5) * 0.66);
        let top = hi + h + 0.4;
        for s in [-1.0, 1.0] {
            let p = |b: &LmBuilder, a: f64, y: f64, d: f64| ridge.pt(b, s * a, y, d);
            for (a, c) in [((half + 0.5, eave - 0.45), k), (k, (0.0, top))] {
                let e = long + 0.55;
                let q = [p(b, a.0, a.1, -e), p(b, a.0, a.1, e), p(b, c.0, c.1, e), p(b, c.0, c.1, -e)];
                let out = b.up.scale(a.0 - c.0).add(q[0].sub(p(b, 0.0, a.1, -e)).normalize().scale(c.1 - a.1));
                sheet(b, q.map(|v| v.add(out.normalize().scale(0.14))), out, roof, BOARDS);
                sheet(b, q, out.neg(), TIMBER, BOARDS);
                for d in [-e, e] {
                    let (u, v) = (ridge.at(s * a.0, d), ridge.at(s * c.0, d));
                    b.add_strut([u.0, a.1 + 0.04, u.1], [v.0, c.1 + 0.04, v.1], 0.12, WHITE, 0.0);
                }
            }
            for (d, o) in [(-long, -1.0), (long, 1.0)] {
                let n = ridge.out(b).scale(o);
                let q = [p(b, 0.0, eave, d), p(b, half, eave, d), p(b, k.0, k.1, d), p(b, 0.0, k.1, d)];
                sheet(b, q, n, wall, BOARDS);
                let q = [p(b, 0.0, k.1, d), p(b, k.0, k.1, d), p(b, 0.0, top, d), p(b, 0.0, top, d)];
                sheet(b, q, n, wall, BOARDS);
            }
        }
        // Vents on the ridge
        for d in [-long * 0.45, long * 0.45] {
            let c = ridge.at(0.0, d);
            b.add_box(c.0 - 0.5, c.0 + 0.5, top - 0.3, top + 0.8, c.1 - 0.5, c.1 + 0.5, WHITE, BOARDS);
            for (y, w) in [(0.80, 0.75), (0.95, 0.52), (1.1, 0.28)] { b.add_box(c.0 - w, c.0 + w, top + y, top + y + 0.16, c.1 - w, c.1 + w, roof, 0.0); }
        }
        // Corner boards, doors on the front and in the gables
        for (x, z) in [(-hr, -hf), (hr, -hf), (hr, hf), (-hr, hf)] { b.add_box(r + x - 0.1, r + x + 0.1, hi, eave, f + z - 0.1, f + z + 0.1, WHITE, 0.0); }
        for (g, tall) in [(Face { x: r, z: f + hf, nx: 0.0, nz: 1.0 }, !along), (Face { x: r, z: f - hf, nx: 0.0, nz: -1.0 }, !along), (Face { x: r + hr, z: f, nx: 1.0, nz: 0.0 }, along), (Face { x: r - hr, z: f, nx: -1.0, nz: 0.0 }, along)] {
            let w = if g.nx == 0.0 { hr } else { hf };
            let (dw, dh) = (1.7, (eave - hi - 0.2).min(3.1));
            for m in [-1.0, 1.0] {
                let e = |a: f64, c: f64| if m < 0.0 { (-c, -a) } else { (a, c) };
                g.slab(b, e(0.02, dw), (hi, hi + dh), (0.02, 0.10), mul(wall, 0.72), BOARDS);
                for (y0, y1) in [(0.0, 0.16), (dh * 0.5 - 0.08, dh * 0.5 + 0.08), (dh - 0.16, dh)] { g.slab(b, e(0.02, dw), (hi + y0, hi + y1), (0.10, 0.14), WHITE, 0.0); }
                for a in [0.09, dw - 0.08] { g.slab(b, (m * a - 0.075, m * a + 0.075), (hi, hi + dh), (0.10, 0.14), WHITE, 0.0); }
                for q in [0.0, 0.5] { g.strut(b, [m * 0.1, hi + dh * q + 0.08, 0.12], [m * (dw - 0.1), hi + dh * (q + 0.5) - 0.08, 0.12], 0.05, WHITE); }
                g.slab(b, (m * (dw + 0.1) - 0.09, m * (dw + 0.1) + 0.09), (hi, hi + dh + 0.1), (0.0, 0.10), WHITE, 0.0);
            }
            g.slab(b, (-dw - 0.6, dw + 0.6), (hi + dh + 0.05, hi + dh + 0.2), (0.0, 0.18), WHITE, 0.0);
            if tall {
                // Hay door with its beam
                let y = eave + 0.5;
                g.slab(b, (-0.75, 0.75), (y, y + 1.3), (0.02, 0.09), mul(wall, 0.72), BOARDS);
                for (p, q) in [([-0.8, y], [0.8, y]), ([-0.8, y + 1.3], [0.8, y + 1.3]), ([-0.8, y], [-0.8, y + 1.3]), ([0.8, y], [0.8, y + 1.3]), ([-0.8, y], [0.8, y + 1.3]), ([0.8, y], [-0.8, y + 1.3])] { g.strut(b, [p[0], p[1], 0.10], [q[0], q[1], 0.10], 0.055, WHITE); }
                g.strut(b, [0.0, top - 0.55, 0.0], [0.0, top - 0.55, 1.3], 0.08, TIMBER);
            }
            let n = ((w - 2.4) / 2.2) as i32;
            for i in 0..n { for m in [-1.0, 1.0] { let a = m * (3.1 + 2.2 * i as f64); windows(b, g, (a - 0.5, a + 0.5), (hi + 1.3, hi + 2.2), hi, 2, OFFICE, i * 2 + m as i32); for e in [a - 0.56, a + 0.56] { g.slab(b, (e - 0.06, e + 0.06), (hi + 1.2, hi + 2.3), (0.0, 0.08), WHITE, 0.0); } } }
            g.slab(b, (dw + 0.7, dw + 0.9), (hi + 2.9, hi + 3.1), (0.0, 0.35), LAMP, 1.0);
        }
    } else {
        gable(b, ridge, half, (-long, long), (eave, hi + h), 0.6, roof, wall, 0.0);
        for (k, w) in [(0usize, hr), (1, hf), (2, hr), (3, hf)] {
            let g = Face::of((r, f), (hr, hf), k);
            let n = ((2.0 * w - 1.0) / 2.6) as i32;
            for i in 0..n {
                let a = (i as f64 - 0.5 * (n - 1) as f64) * 2.6;
                if k == 0 && a.abs() < 1.2 { continue }
                windows(b, g, (a - 0.55, a + 0.55), (hi + 1.1, hi + 2.4), hi + 0.3, 2, FLAT, i + 7 * k as i32);
                for s in [-1.0, 1.0] { g.slab(b, (a + s * 0.85 - 0.24, a + s * 0.85 + 0.24), (hi + 1.05, hi + 2.45), (0.0, 0.06), mul(roof, 1.3), BOARDS); }
            }
        }
        let g = Face { x: r, z: f + hf, nx: 0.0, nz: 1.0 };
        g.slab(b, (-0.5, 0.5), (hi + 0.2, hi + 2.3), (0.0, 0.07), [0.12, 0.19, 0.15], BOARDS);
        for a in [-0.58, 0.58] { g.slab(b, (a - 0.08, a + 0.08), (hi + 0.2, hi + 2.4), (0.0, 0.10), WHITE, 0.0); }
        // Porch
        g.slab(b, (-1.6, 1.6), (hi - 0.6, hi + 0.2), (0.0, 1.5), STONE, 0.0);
        let q = [g.pt(b, -1.8, hi + 3.0, 0.0), g.pt(b, 1.8, hi + 3.0, 0.0), g.pt(b, 1.8, hi + 2.6, 1.75), g.pt(b, -1.8, hi + 2.6, 1.75)];
        let up = b.up;
        sheet(b, q, up, roof, BOARDS);
        sheet(b, q.map(|p| p.sub(up.scale(0.06))), up.neg(), WHITE, 0.0);
        for a in [-1.5, 1.5] { g.strut(b, [a, hi + 0.2, 1.4], [a, hi + 2.62, 1.4], 0.06, WHITE); }
        g.slab(b, (0.8, 0.95), (hi + 2.1, hi + 2.3), (0.0, 0.2), LAMP, 1.0);
        let c = ridge.at(half * 0.3, -long * 0.5);
        b.add_box(c.0 - 0.35, c.0 + 0.35, eave, hi + h + 0.8, c.1 - 0.35, c.1 + 0.35, [0.34, 0.15, 0.10], BRICK);
        b.add_box(c.0 - 0.42, c.0 + 0.42, hi + h + 0.8, hi + h + 0.95, c.1 - 0.42, c.1 + 0.42, STONE, 0.0);
    }
    b.push_light(r, hi + 3.0, f + hf + 1.0, 1.0);
}

/// Silo of hooped steel with a dome, ladder and a pipe.
pub(crate) fn silo(b: &mut LmBuilder, r: f64, f: f64, h: f64, col: Rgb, ground: Ground) {
    let col = mul(col, 0.8);
    let y = ground(r, f);
    let c = (r, f);
    lathe(b, c, &[(y - 1.0, 2.2), (y + 0.3, 2.2), (y + 0.32, 2.0)], 28, NONE, STONE, 0.0);
    let n = 9;
    for i in 0..n {
        let (a, e) = (y + 0.3 + h * i as f64 / n as f64, y + 0.3 + h * (i + 1) as f64 / n as f64);
        lathe(b, c, &[(a, 2.0), (e - 0.07, 2.0), (e - 0.05, 2.045), (e, 2.045)], 28, NONE, mul(col, 0.95 + 0.07 * (i % 2) as f32), 0.0);
    }
    let t = y + 0.3 + h;
    lathe(b, c, &[(t, 2.12), (t + 0.45, 1.95), (t + 0.95, 1.45), (t + 1.3, 0.75), (t + 1.42, 0.35), (t + 1.7, 0.33), (t + 1.75, 0.02)], 28, (14.0, 0.012), mul(col, 0.8), 0.0);
    for x in [-0.2, 0.2] { b.add_strut([r + x, y + 1.6, f + 2.12], [r + x, t + 0.3, f + 2.12], 0.025, STEEL, 0.0); }
    for i in 0..(h / 0.45) as i32 { let q = y + 1.7 + 0.45 * i as f64; if q < t { b.add_strut([r - 0.2, q, f + 2.12], [r + 0.2, q, f + 2.12], 0.018, STEEL, 0.0); } }
    tube(b, [r + 2.15, y + 0.4, f], [r + 2.15, t + 0.8, f], 0.13, 8, STEEL, 0.0);
    tube(b, [r + 2.15, t + 0.8, f], [r + 0.5, t + 1.5, f], 0.13, 8, STEEL, 0.0);
}

/// Greenhouse of film on hoops.
pub(crate) fn tunnel(b: &mut LmBuilder, r: f64, f: f64, hw: f64, hl: f64, ground: Ground) {
    let y = [-hl, 0.0, hl].iter().map(|d| ground(r, f + d)).fold(f64::MIN, f64::max) - 0.1;
    let film = [0.56, 0.62, 0.60];
    let n = 12;
    let at = |i: i32, k: f64| { let a = PI * i as f64 / n as f64; (r - hw * k * a.cos(), y + hw * 0.95 * k * a.sin().powf(0.85)) };
    let bays = (hl / 0.9).round() as i32 * 2;
    for i in 0..n {
        let (p, q) = (at(i, 1.0), at(i + 1, 1.0));
        let out = b.right.scale(p.0 + q.0 - 2.0 * r).add(b.up.scale(p.1 + q.1 - 2.0 * y));
        // The film sags a little between the hoops
        for j in 0..bays {
            let z = |j: i32| f - hl + 2.0 * hl * j as f64 / bays as f64;
            let (u, v) = (at(i, 0.988), at(i + 1, 0.988));
            let m = 0.5 * (z(j) + z(j + 1));
            for (z0, a0, c0, z1, a1, c1) in [(z(j), p, q, m, u, v), (m, u, v, z(j + 1), p, q)] {
                let k = [b.pt(a0.0, a0.1, z0), b.pt(c0.0, c0.1, z0), b.pt(c1.0, c1.1, z1), b.pt(a1.0, a1.1, z1)];
                sheet(b, k, out, if i < 2 || i >= n - 2 { mul(film, 0.92) } else { film }, 0.0);
            }
            b.add_strut([p.0, p.1, z(j)], [q.0, q.1, z(j)], 0.03, STEEL, 0.0);
        }
        for s in [-1.0, 1.0] {
            let z = f + hl * s;
            let k = [b.pt(p.0, y, z), b.pt(q.0, y, z), b.pt(q.0, q.1, z), b.pt(p.0, p.1, z)];
            let out = b.fwd.scale(s);
            sheet(b, k, out, mul(film, 0.9), 0.0);
            b.add_strut([p.0, p.1, z], [q.0, q.1, z], 0.05, STEEL, 0.0);
        }
    }
    for s in [-1.0, 1.0] {
        let g = Face { x: r, z: f + hl * s, nx: 0.0, nz: s };
        g.slab(b, (-0.85, 0.85), (y, y + 2.0_f64.min(hw * 0.75)), (0.0, 0.05), [0.40, 0.47, 0.46], 0.0);
        for a in [-0.88, 0.0, 0.88] { g.slab(b, (a - 0.035, a + 0.035), (y, y + 2.05_f64.min(hw * 0.77)), (0.04, 0.09), STEEL, 0.0); }
        b.add_box(r + s * hw - 0.06, r + s * hw + 0.06, y - 0.5, y + 0.25, f - hl, f + hl, TIMBER, 0.0);
    }
}

/// Round bale lying on its side.
pub(crate) fn bale(b: &mut LmBuilder, r: f64, f: f64, ground: Ground) {
    let y = ground(r, f) + 0.72;
    let straw = [0.50, 0.38, 0.155];
    let w = 0.62;
    for (k0, k1, x0, x1) in [(1.0, 1.0, -w, w), (0.93, 1.0, -w - 0.03, -w), (1.0, 0.93, w, w + 0.03)] {
        for i in 0..20 {
            let p = |i: i32, k: f64, x: f64| { let (s, c) = (i as f64 / 20.0 * TAU).sin_cos(); b.pt(r + x, y + 0.75 * k * s, f + 0.75 * k * c) };
            let q = [p(i, k0, x0), p(i + 1, k0, x0), p(i + 1, k1, x1), p(i, k1, x1)];
            let m = b.pt(r, y, f);
            let out = q[0].add(q[2]).scale(0.5).sub(m);
            sheet(b, q, out, mul(straw, 0.94 + 0.12 * luck(i, 3) as f32), 0.0);
        }
    }
    for s in [-1.0, 1.0] {
        // Rolled layers on the faces
        for k in 0..5 {
            let (r0, r1) = (0.14 * k as f64, 0.14 * (k + 1) as f64);
            for i in 0..16 {
                let p = |i: i32, q: f64| { let (n, c) = (i as f64 / 16.0 * TAU).sin_cos(); b.pt(r + s * (w + 0.03), y + q * n, f + q * c) };
                let q = [p(i, r0), p(i + 1, r0), p(i + 1, r1), p(i, r1)];
                let out = b.right.scale(s);
                sheet(b, q, out, mul(straw, if k % 2 == 0 { 1.15 } else { 0.85 }), 0.0);
            }
        }
    }
    for x in [-0.4, -0.13, 0.13, 0.4] { for i in 0..20 { let p = |i: i32| { let (s, c) = (i as f64 / 20.0 * TAU).sin_cos(); [r + x, y + 0.753 * s, f + 0.753 * c] }; b.add_strut(p(i), p(i + 1), 0.007, [0.62, 0.60, 0.50], 0.0); } }
}

fn wheel(b: &mut LmBuilder, x: f64, y: f64, f: f64, r: f64, half: f64, rim: Rgb) {
    tube(b, [x - half, y, f], [x + half, y, f], r * 0.94, 20, DARK, 0.0);
    for i in 0..18 {
        // Lugs run aslant
        let (s, c) = (i as f64 / 18.0 * TAU).sin_cos();
        let (s2, c2) = ((i as f64 + 0.7) / 18.0 * TAU).sin_cos();
        for m in [-1.0, 1.0] { b.add_strut([x + m * half, y + r * 0.95 * s, f + r * 0.95 * c], [x, y + r * 0.97 * s2, f + r * 0.97 * c2], r * 0.045, DARK, 0.0); }
    }
    for s in [-1.0, 1.0] {
        let g = Face { x: x + s * half, z: f, nx: s, nz: 0.0 };
        let n = g.out(b);
        for (r0, r1, d0, d1, col) in [(r * 0.58, r * 0.94, -0.02, 0.0, DARK), (r * 0.2, r * 0.58, -0.06, 0.0, rim), (0.0, r * 0.2, 0.0, 0.0, STEEL)] {
            for k in 0..16 { let p = |k: i32, q: f64, d: f64| { let (s, c) = (k as f64 / 16.0 * TAU).sin_cos(); g.pt(b, q * c, y + q * s, d) }; let q = [p(k, r0, d0), p(k + 1, r0, d0), p(k + 1, r1, d1), p(k, r1, d1)]; sheet(b, q, n, col, 0.0); }
        }
    }
}

pub(crate) fn tractor(b: &mut LmBuilder, r: f64, f: f64, ground: Ground) {
    let y = ground(r, f) + 0.12;
    let (paint, rim) = ([0.05, 0.21, 0.065], [0.55, 0.40, 0.05]);
    // Bonnet, rounded, with a grille
    for w in [[(0.46, 0.80), (0.46, 1.30)], [(0.46, 1.30), (0.38, 1.50)], [(0.38, 1.50), (0.0, 1.55)]] {
        for s in [-1.0, 1.0] {
            let q = [b.pt(r + s * w[0].0, y + w[0].1, f - 0.1), b.pt(r + s * w[0].0 * 0.88, y + w[0].1 - 0.02, f + 2.0), b.pt(r + s * w[1].0 * 0.88, y + w[1].1 - 0.10, f + 2.0), b.pt(r + s * w[1].0, y + w[1].1, f - 0.1)];
            let out = b.right.scale(s * (w[1].1 - w[0].1 + 0.01)).add(b.up.scale(w[0].0 - w[1].0));
            sheet(b, q, out, paint, 0.0);
        }
    }
    b.add_box(r - 0.40, r + 0.40, y + 0.72, y + 1.38, f + 1.96, f + 2.03, DARK, 0.0);
    for i in 0..5 { b.add_box(r - 0.36, r + 0.36, y + 0.8 + 0.1 * i as f64, y + 0.83 + 0.1 * i as f64, f + 2.02, f + 2.05, STEEL, 0.0); }
    for s in [-1.0, 1.0] { b.add_box(r + s * 0.27 - 0.08, r + s * 0.27 + 0.08, y + 1.22, y + 1.34, f + 2.02, f + 2.06, [0.80, 0.80, 0.74], 0.0); }
    b.add_box(r - 0.30, r + 0.30, y + 0.55, y + 0.85, f - 1.4, f + 2.1, DARK, 0.0);
    tube(b, [r + 0.40, y + 1.3, f + 0.9], [r + 0.40, y + 2.3, f + 0.9], 0.045, 8, DARK, 0.0);
    // Cab of glass on slim posts
    let (z0, z1, w, t) = (f - 1.35, f + 0.05, 0.68, y + 2.55);
    for (x, z) in [(-w, z0), (w, z0), (w, z1), (-w, z1)] { b.add_strut([r + x, y + 1.15, z], [r + x * 0.92, t, z * 1.0], 0.04, DARK, 0.0); }
    b.add_box(r - 0.62, r + 0.62, y + 1.35, t - 0.05, z0 + 0.04, z1 - 0.04, [0.085, 0.125, 0.14], 0.0);
    b.add_box(r - 0.70, r + 0.70, y + 0.85, y + 1.36, z0, z1, paint, 0.0);
    b.add_box(r - 0.80, r + 0.80, t, t + 0.10, z0 - 0.12, z1 + 0.14, paint, 0.0);
    lathe(b, (r + 0.5, z0 + 0.1), &[(t + 0.1, 0.06), (t + 0.24, 0.05), (t + 0.26, 0.01)], 8, NONE, [0.80, 0.35, 0.03], 0.0);
    for s in [-1.0, 1.0] {
        wheel(b, r + s * 0.98, y + 0.78, f - 0.85, 0.82, 0.21, rim);
        wheel(b, r + s * 0.76, y + 0.46, f + 1.55, 0.48, 0.14, rim);
        // Mudguard
        for i in 0..6 { let p = |i: i32| { let a = 0.4 + 2.3 * i as f64 / 6.0; (y + 0.78 + 0.92 * a.sin(), f - 0.85 + 0.92 * a.cos()) }; let (u, v) = (p(i), p(i + 1)); let q = [b.pt(r + s * 0.70, u.0, u.1), b.pt(r + s * 1.22, u.0, u.1), b.pt(r + s * 1.22, v.0, v.1), b.pt(r + s * 0.70, v.0, v.1)]; let up = b.up.add(b.fwd.scale(0.5 * (u.1 + v.1) - f + 0.85)); for o in [up, up.neg()] { sheet(b, q, o, paint, 0.0); } }
        for k in 0..2 { b.add_box(r + s * 0.78 - 0.14, r + s * 0.78 + 0.14, y + 0.4 + 0.32 * k as f64, y + 0.44 + 0.32 * k as f64, f - 0.02, f + 0.24, STEEL, 0.0); }
    }
    for s in [-0.4, 0.4] { b.add_strut([r + s, y + 0.6, f - 1.35], [r + s, y + 0.45, f - 2.2], 0.04, DARK, 0.0); }
}

/// Row of plants along `f`: heads of leaves, tufts of rice, or corn in ear over a dense body.
#[allow(clippy::too_many_arguments)]
pub(crate) fn row(b: &mut LmBuilder, r: f64, half: f64, tall: f64, hf: f64, col: Rgb, ground: Ground, upright: bool, seed: i32) {
    let col = mul(col, 0.70);
    let own = (r * 10.0) as i32 + seed;
    let corn = upright && tall > 0.68;
    if corn {
        // The body the ears stand on
        let n = 14;
        let p = |b: &LmBuilder, j: i32, a: f64, h: f64| { let z = hf * (2.0 * j as f64 / n as f64 - 1.0); b.pt(r + a, ground(r, z) + 0.12 + h, z) };
        for j in 0..n {
            for s in [-1.0, 1.0] {
                let q = [p(b, j, s * half * 1.07, 0.0), p(b, j + 1, s * half * 1.07, 0.0), p(b, j + 1, s * half * 1.06, tall * 0.70), p(b, j, s * half * 1.06, tall * 0.70)];
                let out = b.right.scale(s).add(b.up.scale(0.5));
                sheet(b, q, out, mul(col, 0.68), 0.0);
            }
            let q = [p(b, j, -half * 1.06, tall * 0.70), p(b, j + 1, -half * 1.06, tall * 0.70), p(b, j + 1, half * 1.06, tall * 0.70), p(b, j, half * 1.06, tall * 0.70)];
            let up = b.up;
            sheet(b, q, up, mul(col, 0.62), 0.0);
            if j == 0 || j == n - 1 {
                let e = if j == 0 { 0 } else { n };
                let q = [p(b, e, -half * 1.07, 0.0), p(b, e, half * 1.07, 0.0), p(b, e, half * 1.06, tall * 0.70), p(b, e, -half * 1.06, tall * 0.70)];
                let out = b.fwd.scale(if j == 0 { -1.0 } else { 1.0 });
                sheet(b, q, out, mul(col, 0.62), 0.0);
            }
        }
    }
    let gap = if corn { 0.19 } else if upright { 0.62 } else { 0.82 };
    let n = (2.0 * hf / gap) as i32;
    for j in 0..n {
        let u = |k: i32| luck(j * 16 + k, own);
        let z = -hf + gap * (j as f64 + 0.5 + 0.35 * (u(0) - 0.5));
        let x = r + (u(1) - 0.5) * if corn { half * 2.1 } else { 0.22 };
        let y = ground(x, z) + 0.10;
        let v = 0.80 + 0.40 * u(2) as f32;
        let turn = u(3) * TAU;
        if upright {
            // Each sheet is two blades that part from one root
            let (base, h, wide) = if corn { (tall * 0.45, tall * (0.92 + 0.30 * u(4)), 0.17) } else { (0.0, tall * (0.85 + 0.4 * u(4)), 0.34) };
            for k in 0..if corn { 1 } else { 3 } {
                let (s, c) = (turn + PI * k as f64 / if corn { 2.0 } else { 3.0 }).sin_cos();
                let at = |b: &LmBuilder, a: f64, h: f64, d: f64| b.pt(x + a * c - d * s, y + h, z + a * s + d * c);
                let q = [at(b, 0.0, base, 0.0), at(b, wide, h, 0.05), at(b, 0.02, base + (h - base) * 0.40, 0.0), at(b, -wide * 0.8, h * 0.94, -0.05)];
                let side = b.right.scale(-s).add(b.fwd.scale(c));
                for m in [0.7, -0.7] {
                    let n = b.up.add(side.scale(m)).normalize();
                    // Both faces of the sheet, lit from above
                    let q = if m > 0.0 { q } else { [q[0], q[3], q[2], q[1]] };
                    b.push_quad(q[0], q[1], q[2], q[3], n, mul(col, v), 0.0);
                }
            }
        } else {
            let size = half * (0.80 + 0.35 * u(4));
            let outer = [0.20 * col[0] + 0.045, 0.40 * col[1] + 0.13, 0.25 * col[2] + 0.045];
            for k in 0..7 {
                let a = turn + TAU * k as f64 / 7.0;
                let (up, reach) = if k % 2 == 0 { (0.62, 1.15) } else { (1.0, 0.86) };
                let at = |b: &LmBuilder, a: f64, d: f64, h: f64| { let (s, c) = a.sin_cos(); b.pt(x + d * size * c, y + h * tall, z + d * size * s) };
                let q = [at(b, a, 0.06, 0.10), at(b, a - 0.52, 0.80 * reach, up * 0.80), at(b, a, reach, up), at(b, a + 0.52, 0.80 * reach, up * 0.80)];
                let (s, c) = a.sin_cos();
                let out = b.up.add(b.right.scale(-0.3 * c)).add(b.fwd.scale(-0.3 * s));
                sheet(b, q, out, mul(outer, v * if k % 2 == 0 { 0.85 } else { 1.05 }), 0.0);
            }
            // Heart
            for k in 0..5 {
                let (a, e) = (TAU * k as f64 / 5.0, TAU * (k + 1) as f64 / 5.0);
                let at = |b: &LmBuilder, a: f64, d: f64, h: f64| { let (s, c) = a.sin_cos(); b.pt(x + d * size * c, y + h * tall, z + d * size * s) };
                let q = [at(b, a, 0.36, 0.30), at(b, e, 0.36, 0.30), at(b, e, 0.27, 0.72), at(b, a, 0.27, 0.72)];
                let (s, c) = (0.5 * (a + e)).sin_cos();
                let out = b.up.scale(0.6).add(b.right.scale(c)).add(b.fwd.scale(s));
                sheet(b, q, out, mul(col, v * 1.05), 0.0);
                let q = [q[3], q[2], at(b, 0.0, 0.0, 0.86), at(b, 0.0, 0.0, 0.86)];
                let up = b.up;
                sheet(b, q, up, mul(col, v * 1.25), 0.0);
            }
        }
    }
}

/// Earth bank along the edge of a paddy, that follows the ground.
pub(crate) fn dyke(b: &mut LmBuilder, a: (f64, f64), c: (f64, f64), ground: Ground) {
    let n = 14;
    let l = (c.0 - a.0).hypot(c.1 - a.1);
    let side = ((c.1 - a.1) / l, -(c.0 - a.0) / l);
    let at = |i: i32| { let t = i as f64 / n as f64; (a.0 + (c.0 - a.0) * t, a.1 + (c.1 - a.1) * t) };
    let line = [(-0.75, -0.3), (-0.34, 0.40), (0.0, 0.46), (0.34, 0.40), (0.75, -0.3)];
    for i in 0..n {
        let (p, q) = (at(i), at(i + 1));
        let (yp, yq) = (ground(p.0, p.1), ground(q.0, q.1));
        for w in line.windows(2) {
            let v = |o: (f64, f64), y: f64, e: (f64, f64)| b.pt(o.0 + side.0 * e.0, y + e.1, o.1 + side.1 * e.0);
            let k = [v(p, yp, w[0]), v(q, yq, w[0]), v(q, yq, w[1]), v(p, yp, w[1])];
            let m = 0.5 * (w[0].0 + w[1].0);
            let out = b.up.add(b.right.scale(side.0 * m * 2.0)).add(b.fwd.scale(side.1 * m * 2.0));
            sheet(b, k, out, if m.abs() < 0.3 { [0.23, 0.215, 0.10] } else { [0.13, 0.19, 0.055] }, 0.0);
        }
    }
}

/// Market hall, ice house, quay and pier of a fishing harbour; the sea is `sea` below the origin.
pub(crate) fn harbour(b: &mut LmBuilder, hall: (f64, f64, f64, f64, f64), hw: f64, sea: f64, ground: Ground) {
    let (r, f, hr, hf, h) = hall;
    let (lo, hi) = bed((r, f, hr, hf), ground);
    let (blue, clad) = ([0.055, 0.17, 0.29], [0.56, 0.57, 0.56]);
    b.add_box(r - hr - 0.1, r + hr + 0.1, lo - 0.6, hi + 0.25, f - hf - 0.1, f + hf + 0.1, STONE, 0.0);
    let eave = hi + h * 0.66;
    b.add_box(r - hr, r + hr, hi, eave, f - hf, f + hf, clad, BOARDS);
    gable(b, Face { x: r, z: f, nx: 1.0, nz: 0.0 }, hf, (-hr, hr), (eave, hi + h), 0.7, blue, clad, BOARDS);
    for (g, w) in [(Face { x: r, z: f - hf, nx: 0.0, nz: -1.0 }, hr), (Face { x: r, z: f + hf, nx: 0.0, nz: 1.0 }, hr)] {
        // Open bays with rolled up shutters, stalls of ice behind
        for i in 0..4 {
            let a = -w + w * (i as f64 + 0.5) * 0.5;
            let open = i != 3;
            g.slab(b, (a - 2.3, a + 2.3), (hi, hi + 3.2), (0.0, 0.04), if open { [0.035, 0.035, 0.04] } else { [0.36, 0.40, 0.43] }, if open { 0.0 } else { BOARDS });
            g.slab(b, (a - 2.4, a + 2.4), (hi + 3.1, hi + 3.5), (0.0, 0.32), [0.36, 0.40, 0.43], 0.0);
            for e in [a - 2.4, a + 2.4] { g.slab(b, (e - 0.12, e + 0.12), (hi, hi + 3.5), (0.0, 0.14), blue, 0.0); }
            if open {
                g.slab(b, (a - 1.9, a + 1.9), (hi, hi + 0.8), (0.3, 1.3), [0.40, 0.41, 0.41], 0.0);
                for k in 0..4 { let e = a - 1.45 + 0.95 * k as f64; g.slab(b, (e - 0.42, e + 0.42), (hi + 0.8, hi + 0.95), (0.35, 1.25), WHITE, 0.0); for j in 0..3 { let y = hi + 0.98; let z = 0.5 + 0.25 * j as f64; let (p, q) = (g.at(e - 0.28, z), g.at(e + 0.25, z)); tube(b, [p.0, y, p.1], [q.0, y, q.1], 0.055, 6, [[0.30, 0.35, 0.40], [0.50, 0.17, 0.12], [0.22, 0.30, 0.34]][(k + j) % 3], 0.0); } }
                g.slab(b, (a - 0.8, a + 0.8), (hi + 2.9, hi + 2.97), (0.6, 0.8), LAMP, 1.0);
            }
        }
        let q = [g.pt(b, -w - 0.3, hi + 4.1, 0.0), g.pt(b, w + 0.3, hi + 4.1, 0.0), g.pt(b, w + 0.3, hi + 3.6, 2.4), g.pt(b, -w - 0.3, hi + 3.6, 2.4)];
        let up = b.up;
        sheet(b, q, up, blue, BOARDS);
        sheet(b, q.map(|p| p.sub(up.scale(0.06))), up.neg(), clad, 0.0);
    }
    // Ice house with a chute
    let y = ground(14.0, 9.5);
    b.add_box(10.6, 17.4, y - 2.0, y + 8.0, 6.1, 12.9, [0.50, 0.54, 0.56], BOARDS);
    b.add_box(10.4, 17.6, y + 8.0, y + 8.4, 5.9, 13.1, blue, 0.0);
    b.add_box(10.56, 17.44, y + 4.4, y + 6.2, 6.06, 12.94, blue, 0.0);
    for x in [12.4, 14.0, 15.6] { b.add_strut([x - 0.6, y + 5.3, 6.0], [x + 0.6, y + 5.3, 6.0], 0.05, WHITE, 0.0); for s in [-1.0, 1.0] { b.add_strut([x - 0.3, y + 5.3 - s * 0.52, 6.0], [x + 0.3, y + 5.3 + s * 0.52, 6.0], 0.05, WHITE, 0.0); } }
    tube(b, [14.0, y + 7.2, 6.1], [14.0, y + 4.0, 1.6], 0.32, 12, STEEL, 0.0);
    tube(b, [14.0, y + 4.0, 1.6], [14.0, y + 2.6, 1.5], 0.28, 12, STEEL, 0.0);
    for s in [-0.8, 0.8] { b.add_strut([14.0 + s, y - 0.4, 2.2], [14.0, y + 4.2, 2.2], 0.07, STEEL, 0.0); }
    b.add_box(12.2, 13.4, y, y + 2.3, 6.02, 6.12, STEEL, 0.0);
    for i in 0..3 { let x = 11.4 + 1.9 * i as f64; b.add_box(x, x + 1.4, y + 8.4, y + 9.4, 9.0, 11.0, STEEL, 0.0); lathe(b, (x + 0.7, 10.0), &[(y + 9.4, 0.5), (y + 9.48, 0.5), (y + 9.46, 0.02)], 14, NONE, DARK, 0.0); }
    // Quay with coping, tyres, bollards; ladder
    let q = -hw;
    b.add_box(-hw, hw, sea - 4.0, sea + 1.1, q - 2.4, q + 1.5, [0.36, 0.355, 0.33], ASHLAR);
    b.add_box(-hw - 0.05, hw + 0.05, sea + 1.0, sea + 1.25, q - 2.5, q - 1.7, [0.48, 0.47, 0.44], 0.0);
    b.add_box(-hw, hw, sea + 1.0, sea + 1.24, q - 1.7, q + 1.5, [0.40, 0.395, 0.375], crate::shore::paving(b, false));
    for i in 0..8 {
        let x = -hw + 2.0 + (2.0 * hw - 4.0) * i as f64 / 7.0;
        if x.abs() < 2.6 { continue }
        lathe(b, (x, q - 1.9), &[(sea + 1.24, 0.24), (sea + 1.3, 0.15), (sea + 1.55, 0.14), (sea + 1.6, 0.25), (sea + 1.72, 0.22), (sea + 1.75, 0.02)], 12, NONE, DARK, 0.0);
        for j in 0..12 { let p = |j: i32| { let (s, c) = (j as f64 / 12.0 * TAU).sin_cos(); [x + 1.3 + 0.36 * c, sea + 0.55 + 0.36 * s, q - 2.52] }; b.add_strut(p(j), p(j + 1), 0.11, DARK, 0.0); }
    }
    pier(b, q - 2.4, q - 36.0, sea);
}

fn pier(b: &mut LmBuilder, f0: f64, f1: f64, sea: f64) {
    b.add_box(-2.0, 2.0, sea + 1.10, sea + 1.25, f1, f0, [0.30, 0.235, 0.165], BOARDS);
    for x in [-1.5, 1.5] { b.add_box(x - 0.12, x + 0.12, sea + 0.8, sea + 1.1, f1, f0, TIMBER, 0.0); }
    for k in 0..7 {
        let f = f0 - 2.6 - 5.0 * k as f64;
        b.add_box(-2.1, 2.1, sea + 0.55, sea + 0.8, f - 0.13, f + 0.13, TIMBER, 0.0);
        for r in [-1.8, 1.8] {
            lathe(b, (r, f), &[(sea - 4.0, 0.17), (sea + 0.3, 0.17)], 9, NONE, [0.09, 0.10, 0.07], 0.0);
            lathe(b, (r, f), &[(sea + 0.3, 0.17), (sea + 1.7, 0.16), (sea + 1.75, 0.02)], 9, NONE, TIMBER, 0.0);
            // Tyre on the pile, rope round its head
            for j in 0..10 { let p = |j: i32| { let (s, c) = (j as f64 / 10.0 * TAU).sin_cos(); [r + r.signum() * 0.24, sea + 0.75 + 0.3 * s, f + 0.3 * c] }; b.add_strut(p(j), p(j + 1), 0.08, DARK, 0.0); }
            lathe(b, (r, f), &[(sea + 1.38, 0.2), (sea + 1.5, 0.2)], 9, NONE, [0.46, 0.41, 0.28], 0.0);
        }
        b.add_strut([-1.8, sea - 1.0, f], [1.8, sea + 0.6, f], 0.07, TIMBER, 0.0);
    }
    for k in 0..3 {
        let f = f0 - 5.6 - 12.0 * k as f64;
        b.push_light(0.0, sea + 5.0, f, 1.0);
        lathe(b, (1.72, f), &[(sea + 1.2, 0.10), (sea + 1.4, 0.06), (sea + 5.0, 0.045)], 8, NONE, STEEL, 0.0);
        b.add_strut([1.72, sea + 5.0, f], [0.7, sea + 5.15, f], 0.035, STEEL, 0.0);
        lathe(b, (0.65, f), &[(sea + 4.95, 0.13), (sea + 5.05, 0.13)], 8, NONE, LAMP, 1.0);
        lathe(b, (0.65, f), &[(sea + 5.05, 0.24), (sea + 5.2, 0.04)], 8, NONE, DARK, 0.0);
    }
    let _ = rail;
}

/// Stack of fish boxes, open above.
pub(crate) fn crates(b: &mut LmBuilder, r: f64, f: f64, y: f64, n: i32, col: Rgb) {
    let col = mul(col, 0.66);
    for k in 0..n {
        let (y, dx) = (y + 0.42 * k as f64, 0.05 * ((k * 7 + (r * 3.0) as i32) % 3 - 1) as f64);
        for (x0, x1, z0, z1) in [(-0.6, 0.6, -0.4, -0.36), (-0.6, 0.6, 0.36, 0.4), (-0.6, -0.56, -0.36, 0.36), (0.56, 0.6, -0.36, 0.36)] { b.add_box(r + dx + x0, r + dx + x1, y, y + 0.40, f + z0, f + z1, col, 0.0); }
        b.add_box(r + dx - 0.63, r + dx + 0.63, y + 0.34, y + 0.40, f - 0.43, f - 0.36, col, 0.0);
        b.add_box(r + dx - 0.63, r + dx + 0.63, y + 0.34, y + 0.40, f + 0.36, f + 0.43, col, 0.0);
        b.add_box(r + dx - 0.56, r + dx + 0.56, y, y + 0.28, f - 0.36, f + 0.36, if k == n - 1 { [0.52, 0.56, 0.58] } else { DARK }, 0.0);
    }
}

/// Net hung to dry between two poles.
pub(crate) fn net(b: &mut LmBuilder, r: f64, y: (f64, f64)) {
    for (x, y) in [(r, y.0), (r + 5.0, y.1)] { tube(b, [x, y - 0.3, 0.0], [x, y + 2.6, 0.0], 0.06, 7, TIMBER, 0.0); }
    let top = |t: f64| y.0 + (y.1 - y.0) * t + 2.45 - 0.5 * (4.0 * t * (1.0 - t));
    let low = |t: f64| y.0 + (y.1 - y.0) * t + 0.45 + 0.18 * (t * 14.0).sin();
    let col = [0.045, 0.16, 0.14];
    for i in 0..26 { let (t, u) = (i as f64 / 25.0, ((i + 2) as f64 / 25.0).min(1.0)); b.add_strut([r + 5.0 * t, top(t), 0.0], [r + 5.0 * u, low(u), 0.12 * (t * 9.0).sin()], 0.010, col, 0.0); b.add_strut([r + 5.0 * u, top(u), 0.0], [r + 5.0 * t, low(t), 0.12 * (t * 9.0).sin()], 0.010, col, 0.0); }
    for i in 0..10 {
        let (t, u) = (i as f64 / 10.0, (i + 1) as f64 / 10.0);
        for k in 0..8 { let s = k as f64 / 7.0; let p = |t: f64| [r + 5.0 * t, top(t) + (low(t) - top(t)) * s, 0.10 * s * (t * 9.0).sin()]; b.add_strut(p(t), p(u), if k == 0 { 0.022 } else { 0.009 }, col, 0.0); }
        let p = [r + 5.0 * (t + 0.05), top(t + 0.05), 0.0];
        tube(b, [p[0] - 0.08, p[1], 0.0], [p[0] + 0.08, p[1], 0.0], 0.05, 7, [0.60, 0.20, 0.03], 0.0);
    }
}
