//! What stands in the middle of the crater cities of the Moon: the stepped tower, the three towers holding rings,
//! the needle with its saucers; and the light masts along the foot of the crater wall.

use crate::habitat_shapes::tree;
use crate::landmarks::LmBuilder;
use crate::monuments::lathe;
use crate::moon_shapes::mast;
use crate::structures::mat;
use crate::works::{rail_ring, tube, turned};

type Rgb = [f32; 3];
const TAU: f64 = std::f64::consts::TAU;
const PALE: Rgb = [0.62, 0.64, 0.68];
const STEEL: Rgb = [0.42, 0.45, 0.50];
const DARK: Rgb = [0.10, 0.11, 0.13];
const WALL: Rgb = [0.42, 0.46, 0.54];
const WARM: Rgb = [1.0, 0.72, 0.38];
const LAMP: Rgb = [1.0, 0.95, 0.85];
const GREEN: Rgb = [0.09, 0.32, 0.11];
const NONE: (f64, f64) = (0.0, 0.0);

/// Flat panels around `(x, z)` between two `(y, radius)`, seen from outside or from within.
#[allow(clippy::too_many_arguments)]
fn band(b: &mut LmBuilder, (x, z): (f64, f64), lo: (f64, f64), hi: (f64, f64), n: usize, within: bool, col: Rgb, m: f32) {
    for i in 0..n {
        let c = |k: usize| (k as f64 * TAU / n as f64).sin_cos();
        let (p, q) = (c(i), c(i + 1));
        let v = [(p, lo), (q, lo), (q, hi), (p, hi)].map(|((s, c), (y, r))| b.pt(x + c * r, y, z + s * r));
        let (s, c) = ((i as f64 + 0.5) * TAU / n as f64).sin_cos();
        let out = b.right.scale(c).add(b.fwd.scale(s)).add(b.up.scale((lo.1 - hi.1) / (hi.0 - lo.0))).normalize();
        b.push_quad(v[0], v[1], v[2], v[3], if within { out.scale(-1.0) } else { out }, col, m);
    }
}

/// One length of a round tower: panes between fins, and the parapet of the roof that is left free above it.
#[allow(clippy::too_many_arguments)]
fn length(b: &mut LmBuilder, at: (f64, f64), y: (f64, f64), r: (f64, f64), n: usize, fin: f64, line: Rgb) {
    let (x, z) = at;
    b.add_frustum(x, z, y.0, y.1, r.0, r.1, n, WALL, mat::FACADE, true);
    for i in 0..n {
        let (s, c) = (i as f64 * TAU / n as f64).sin_cos();
        let e = |y: f64, r: f64| [x + (r + fin * 0.6) * c, y, z + (r + fin * 0.6) * s];
        b.add_strut(e(y.0, r.0), e(y.1 + 1.2, r.1), fin, PALE, mat::PAINT);
    }
    // A floor for the machines halfway up, dark behind its edge
    let (ym, rm) = ((y.0 + y.1) * 0.5, (r.0 + r.1) * 0.5);
    lathe(b, at, &[(ym - 1.9, rm + 0.05), (ym - 1.8, rm + fin * 0.8), (ym + 1.8, rm + fin * 0.8), (ym + 1.9, rm + 0.05)], n * 2, NONE, DARK, mat::PAINT);
    let q = r.1;
    lathe(b, at, &[(y.1 - 1.6, q), (y.1 - 0.9, q + fin * 1.7), (y.1 + 1.2, q + fin * 1.7), (y.1 + 1.3, q + fin * 1.5), (y.1 + 1.3, q + 0.1), (y.1, q - 0.1)], n * 2, NONE, PALE, mat::PAINT);
    lathe(b, at, &[(y.1 - 0.3, q + fin * 1.7 + 0.04), (y.1 + 0.05, q + fin * 1.7 + 0.04)], n * 2, NONE, line, mat::GLOW);
}

/// Pointed end of a tower from `y`, `r` wide: blades around a lantern, and a mast.
fn crown(b: &mut LmBuilder, (x, z): (f64, f64), y: f64, r: f64, h: f64, line: Rgb) {
    lathe(b, (x, z), &[(y, r * 0.72), (y + h * 0.10, r * 0.70), (y + h * 0.22, r * 0.52), (y + h * 0.36, r * 0.28), (y + h * 0.70, r * 0.12), (y + h * 0.71, 0.02)], 24, NONE, PALE, mat::HULL);
    lathe(b, (x, z), &[(y + h * 0.045, r * 0.725), (y + h * 0.07, r * 0.72)], 24, NONE, line, mat::GLOW);
    for i in 0..8 {
        turned(b, [x, y, z], i as f64 / 8.0 * TAU, 0.0, |b| {
            let p = |t: f64| [0.0, h * 0.42 * t, r * (0.98 - 0.72 * t * t)];
            for k in 0..5 { b.add_strut(p(k as f64 / 5.0), p((k + 1) as f64 / 5.0), r * (0.075 - 0.010 * k as f64), PALE, mat::PAINT); }
        });
    }
    turned(b, [x, y + h * 0.70, z], 0.0, 0.0, |b| mast(b, h * 0.30));
}

/// Hall at the foot of a round tower `r` wide: a canopy all around, and doors under it on `n` sides.
fn entrance(b: &mut LmBuilder, at: (f64, f64), r: f64, n: usize, line: Rgb) {
    lathe(b, at, &[(7.0, r), (7.2, r + 9.0), (7.5, r + 9.4), (8.0, r + 9.4), (8.3, r + 9.0), (9.4, r)], 72, NONE, PALE, mat::PAINT);
    lathe(b, at, &[(7.62, r + 9.44), (7.88, r + 9.44)], 72, NONE, line, mat::GLOW);
    lathe(b, at, &[(0.0, r + 0.5), (6.9, r + 0.5)], 72, NONE, [0.05, 0.08, 0.11], mat::GLASS);
    for i in 0..n {
        turned(b, [at.0, 0.0, at.1], (i as f64 + 0.5) / n as f64 * TAU, 0.0, |b| {
            for s in [-1.0, 1.0] {
                tube(b, [s * 7.0, 0.0, r + 7.8], [s * 7.0, 7.3, r + 7.8], 0.45, 10, PALE, mat::PAINT);
                b.add_box((s * 4.2f64).min(s * 5.0), (s * 4.2f64).max(s * 5.0), 0.0, 5.4, r - 1.0, r + 2.6, PALE, mat::PAINT);
            }
            b.add_box(-5.0, 5.0, 5.0, 5.8, r - 1.0, r + 2.6, PALE, mat::PAINT);
            b.add_box(-4.2, 4.2, 0.3, 5.0, r - 0.5, r + 0.7, WARM, mat::GLOW);
            for k in 0..5 { let x = -4.2 + 2.1 * k as f64; b.add_box(x - 0.10, x + 0.10, 0.0, 5.0, r + 0.7, r + 0.85, DARK, mat::PAINT); }
            b.add_box(-4.2, 4.2, 2.7, 2.85, r + 0.7, r + 0.85, DARK, mat::PAINT);
        });
    }
}

/// Tower in nine steps with gardens on the lower ones.
pub(crate) fn stepped(b: &mut LmBuilder, k: f64, neon: Rgb, other: Rgb) {
    let (mut y, mut r) = (0.0, 92.0);
    entrance(b, (0.0, 0.0), r, 8, neon);
    for i in 0..9 {
        let h = (74.0 - 3.0 * i as f64) * k;
        let r1 = r * 0.90;
        length(b, (0.0, 0.0), (y, y + h), (r, r1), if i < 3 { 32 } else if i < 6 { 24 } else { 16 }, 0.9 - 0.05 * i as f64, if i % 2 == 0 { neon } else { other });
        y += h;
        r = r1 * 0.877;
        if i < 4 {
            // Between the parapet and the next step
            let mid = (r1 + r) * 0.5 + 0.8;
            let n = 9 - i;
            for j in 0..n {
                let (s, c) = ((j as f64 + 0.3 + 0.1 * (j % 3) as f64) / n as f64 * TAU).sin_cos();
                lathe(b, (mid * c, mid * s), &[(y, 1.7), (y + 1.0, 1.8), (y + 1.05, 0.02)], 10, NONE, STEEL, mat::PAINT);
                tree(b, mid * c, y + 1.0, mid * s, 6.0 + (j % 4) as f64, 2.4, j % 5 == 2, true, GREEN, mat::PAINT);
            }
            rail_ring(b, (0.0, 0.0), y + 1.3, r1 + 0.6, 48, STEEL);
        }
    }
    crown(b, (0.0, 0.0), y, r, 150.0, neon);
}

/// Three towers with two rings of streets in the air between them.
pub(crate) fn three_towers(b: &mut LmBuilder, k: f64, neon: Rgb, other: Rgb) {
    let h = 470.0 * k;
    for i in 0..3 {
        let a = i as f64 * TAU / 3.0 + 0.5;
        let at = (78.0 * a.sin(), 78.0 * a.cos());
        entrance(b, at, 34.0, 4, neon);
        length(b, at, (0.0, h * 0.5), (34.0, 28.0), 20, 0.7, neon);
        length(b, at, (h * 0.5, h * 0.85), (25.0, 20.5), 20, 0.6, other);
        length(b, at, (h * 0.85, h), (17.0, 13.0), 16, 0.5, neon);
        crown(b, at, h, 12.0, 96.0, if i == 0 { neon } else { other });
    }
    for (f, r, line) in [(0.34, 104.0, neon), (0.62, 98.0, other)] {
        let (y, c) = (h * f, (0.0, 0.0));
        let q = r - 30.0;
        // Keel, two floors behind panes on either side, and the street on the roof
        lathe(b, c, &[(y + 1.0, q), (y - 1.5, q + 2.0), (y - 6.0, q + 9.0), (y - 7.5, q + 15.0), (y - 6.0, r - 9.0), (y - 1.5, r - 1.0), (y + 1.0, r + 1.4), (y + 1.6, r + 1.4), (y + 1.7, r)], 96, NONE, PALE, mat::HULL);
        lathe(b, c, &[(y + 1.1, r + 1.45), (y + 1.5, r + 1.45)], 96, NONE, line, mat::GLOW);
        band(b, c, (y + 1.6, r), (y + 13.0, r + 2.0), 48, false, WALL, mat::FACADE);
        band(b, c, (y + 1.0, q), (y + 13.0, q - 1.0), 40, true, WALL, mat::FACADE);
        for i in 0..48 {
            let (s, e) = (i as f64 / 48.0 * TAU).sin_cos();
            b.add_strut([(r + 0.2) * e, y + 1.6, (r + 0.2) * s], [(r + 2.2) * e, y + 13.0, (r + 2.2) * s], 0.35, PALE, mat::PAINT);
        }
        lathe(b, c, &[(y + 12.6, r + 1.8), (y + 12.8, r + 3.2), (y + 14.0, r + 3.2), (y + 14.1, r + 2.4), (y + 13.2, r + 2.2), (y + 13.2, q - 1.2), (y + 14.1, q - 1.4), (y + 14.0, q - 2.2), (y + 12.8, q - 2.2), (y + 12.6, q - 0.8)], 96, NONE, PALE, mat::PAINT);
        rail_ring(b, c, y + 14.1, r + 2.7, 72, STEEL);
        for i in 0..14 {
            let a = (i as f64 + 0.35 * (i % 3) as f64) / 14.0 * TAU;
            let near = (0..3).any(|j| { let t = j as f64 * TAU / 3.0 + 0.5; (a.cos() - t.sin()).hypot(a.sin() - t.cos()) < 0.42 });
            if near { continue }
            let m = r - 9.0;
            lathe(b, (m * a.cos(), m * a.sin()), &[(y + 13.2, 2.2), (y + 14.2, 2.3), (y + 14.25, 0.02)], 12, NONE, STEEL, mat::PAINT);
            tree(b, m * a.cos(), y + 14.1, m * a.sin(), 8.0, 2.9, i % 4 == 1, true, GREEN, mat::PAINT);
        }
        // Struts from the towers down under the ring
        for i in 0..3 {
            let a = i as f64 * TAU / 3.0 + 0.5;
            for s in [-1.0, 1.0] {
                let e = |q: f64, d: f64, y: f64| [q * (a + d * s).sin(), y, q * (a + d * s).cos()];
                tube(b, e(82.0, 0.28, y - 44.0), e(r - 14.0, 0.62, y - 6.6), 1.2, 10, PALE, mat::PAINT);
            }
        }
    }
    // Garden between the feet
    for i in 0..9 {
        let (s, c) = (i as f64 / 9.0 * TAU).sin_cos();
        let q = 14.0 + 9.0 * (i % 2) as f64;
        tree(b, q * c, 0.4, q * s, 9.0 + (i % 3) as f64, 3.2, i % 4 == 3, true, GREEN, mat::PAINT);
    }
    lathe(b, (0.0, 0.0), &[(0.0, 33.0), (0.9, 32.8), (0.9, 32.0), (0.45, 31.8), (0.46, 0.02)], 48, NONE, [0.30, 0.27, 0.22], mat::PAINT);
}

/// Needle on a wide foot with three saucers of rooms.
pub(crate) fn needle(b: &mut LmBuilder, k: f64, neon: Rgb, other: Rgb) {
    let (h, c) = (640.0 * k, (0.0, 0.0));
    let at = |y: f64| 22.0 - 13.0 * ((y - 60.0) / (h - 60.0)).clamp(0.0, 1.0);
    // Foot: hall under a shell drawn up into the shaft
    entrance(b, c, 74.0, 10, neon);
    lathe(b, c, &[(9.0, 76.0), (12.0, 75.0), (17.0, 66.0), (24.0, 52.0), (34.0, 40.0), (50.0, 30.0), (74.0, 24.0), (104.0, at(104.0) + 0.6)], 72, NONE, PALE, mat::HULL);
    for i in 0..10 {
        let (s, e) = (i as f64 / 10.0 * TAU).sin_cos();
        let q = [(0.0, 90.0), (16.0, 74.0), (30.0, 52.0), (48.0, 36.0), (76.0, 26.0), (120.0, 21.0)];
        for w in q.windows(2) {
            tube(b, [w[0].1 * e, w[0].0, w[0].1 * s], [w[1].1 * e, w[1].0, w[1].1 * s], 1.5, 8, PALE, mat::PAINT);
        }
    }
    let rings: Vec<(f64, f64)> = (0..=10).map(|i| { let y = 70.0 + (h - 70.0) * i as f64 / 10.0; (y, at(y)) }).collect();
    lathe(b, c, &rings, 64, (8.0, 0.10), [0.56, 0.58, 0.61], mat::PAINT);
    // Lifts on three sides, with their cars
    for i in 0..3 {
        let a = i as f64 / 3.0 * TAU + 0.4;
        let e = |y: f64| { let q = at(y) + 1.6; [q * a.cos(), y, q * a.sin()] };
        tube(b, e(90.0), e(h * 0.83), 1.7, 12, [0.05, 0.08, 0.11], mat::GLASS);
        for t in [0.22, 0.5, 0.74] {
            let y = h * (t + 0.03 * i as f64);
            let p = e(y);
            lathe(b, (p[0], p[2]), &[(y, 0.02), (y, 2.0), (y + 3.4, 2.0), (y + 3.5, 0.02)], 12, NONE, WARM, mat::GLOW);
        }
    }
    for (i, (f, r)) in [(0.42, 70.0), (0.66, 92.0), (0.84, 50.0)].into_iter().enumerate() {
        let (y, w) = (h * f, at(h * f));
        let line = if i == 1 { other } else { neon };
        lathe(b, c, &[(y - 26.0, w - 1.0), (y - 20.0, w + 2.0), (y - 13.0, w + (r - w) * 0.22), (y - 7.0, r * 0.66), (y - 2.6, r * 0.93), (y - 1.0, r + 0.8), (y, r + 1.0), (y + 0.2, r)], 80, NONE, PALE, mat::HULL);
        for q in [0.55, 0.80] {
            let yy = if q < 0.6 { y - 9.4 } else { y - 5.0 };
            lathe(b, c, &[(yy - 0.5, r * q), (yy + 0.1, r * (q + 0.02))], 80, NONE, line, mat::GLOW);
        }
        // Two floors of rooms, the upper one set back behind a walk
        band(b, c, (y + 0.2, r), (y + 5.2, r + 1.2), 48, false, WALL, mat::FACADE);
        lathe(b, c, &[(y + 5.0, r + 1.0), (y + 5.2, r + 2.4), (y + 6.0, r + 2.4), (y + 6.1, r + 1.6), (y + 6.0, r - 7.0)], 80, NONE, PALE, mat::PAINT);
        lathe(b, c, &[(y + 5.45, r + 2.44), (y + 5.75, r + 2.44)], 80, NONE, line, mat::GLOW);
        rail_ring(b, c, y + 6.1, r + 1.9, 64, STEEL);
        band(b, c, (y + 6.0, r - 6.0), (y + 11.0, r - 6.0), 40, false, WALL, mat::FACADE);
        for j in 0..40 {
            let (s, e) = (j as f64 / 40.0 * TAU).sin_cos();
            b.add_strut([(r - 5.7) * e, y + 6.0, (r - 5.7) * s], [(r - 5.7) * e, y + 11.0, (r - 5.7) * s], 0.22, STEEL, mat::PAINT);
        }
        lathe(b, c, &[(y + 10.9, r - 6.0), (y + 11.0, r - 3.4), (y + 11.7, r - 3.4), (y + 14.0, r * 0.72), (y + 17.0, r * 0.45), (y + 22.0, w + 4.0), (y + 30.0, w + 0.4)], 80, NONE, PALE, mat::HULL);
        // Machines on the roof
        for j in 0..7 {
            turned(b, [0.0; 3], (j as f64 + 0.2 * (j % 3) as f64) / 7.0 * TAU, 0.0, |b| {
                let q = r * 0.66;
                b.add_box(-2.6, 2.6, y + 13.0, y + 17.2, q - 1.8, q + 1.8, STEEL, mat::PAINT);
                b.add_box(-2.2, 2.2, y + 17.2, y + 17.6, q - 1.4, q + 1.4, DARK, mat::PAINT);
            });
        }
    }
    lathe(b, c, &[(h - 1.0, at(h)), (h + 2.0, 11.0), (h + 5.0, 11.2), (h + 6.0, 10.4), (h + 20.0, 4.0), (h + 78.0, 1.6), (h + 78.2, 0.02)], 32, NONE, PALE, mat::HULL);
    lathe(b, c, &[(h + 3.0, 11.25), (h + 3.6, 11.27)], 32, NONE, neon, mat::GLOW);
    turned(b, [0.0, h + 78.0, 0.0], 0.0, 0.0, |b| mast(b, 42.0));
}

/// Light mast of 96 m at the foot of the crater wall; its lamps look back, towards the city.
pub(crate) fn light_mast(b: &mut LmBuilder, neon: Rgb) {
    lathe(b, (0.0, 0.0), &[(-1.8, 9.0), (1.6, 9.0), (2.0, 8.4), (5.0, 5.2), (12.0, 4.0), (90.0, 1.9)], 18, NONE, [0.50, 0.51, 0.53], mat::PAINT);
    for y in [30.0, 62.0] {
        let r = 4.1 - y * 0.025;
        lathe(b, (0.0, 0.0), &[(y, r), (y + 0.1, r + 1.6), (y + 0.6, r + 1.6), (y + 0.7, r)], 18, NONE, STEEL, mat::PAINT);
        lathe(b, (0.0, 0.0), &[(y + 0.2, r + 1.63), (y + 0.5, r + 1.63)], 18, NONE, neon, mat::GLOW);
    }
    turned(b, [0.0, 90.0, 0.0], TAU * 0.5, 0.0, |b| {
        for y in [0.0, 5.0] { b.add_box(-11.0, 11.0, y, y + 0.6, -1.0, 1.4, STEEL, mat::PAINT); }
        for i in 0..5 { let x = -10.0 + 5.0 * i as f64; b.add_box(x - 0.25, x + 0.25, 0.0, 5.0, -0.6, 0.0, STEEL, mat::PAINT); }
        for i in 0..8 {
            let (x, y) = (-9.0 + 6.0 * (i % 4) as f64, 1.0 + 5.0 * (i / 4) as f64);
            turned(b, [x, y + 1.4, 1.2], 0.0, 0.45, |b| {
                b.add_box(-2.0, 2.0, -1.2, 1.2, -0.7, 0.6, DARK, mat::PAINT);
                b.add_box(-1.8, 1.8, -1.0, 1.0, 0.6, 0.66, LAMP, mat::GLOW);
            });
        }
    });
    b.add_box(-0.4, 0.4, 97.6, 98.6, -0.4, 0.4, [1.0, 0.08, 0.05], mat::BEACON);
}
