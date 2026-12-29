//! The shopping centre of a town: two wings of shops with piers, fascias and awnings either side of a glazed hall.

use crate::interior::Facility;
use crate::landmarks::LmBuilder;
use crate::math::DVec3;
use crate::neon_city::letter;
use crate::noise::hash3a;
use crate::signs::{Place, Sign};

type Rgb = [f32; 3];

const STONE: Rgb = [0.50, 0.48, 0.44];
const FRAME: Rgb = [0.13, 0.13, 0.14];
const STEEL: Rgb = [0.55, 0.56, 0.57];
const ROOF: Rgb = [0.40, 0.40, 0.39];
/// Known to `prop_fs`: a lit shop, and dark glass with a room behind it.
const LIT: Rgb = [1.00, 0.88, 0.64];
const GLASS: Rgb = [0.22, 0.42, 0.60];
const WALLS: [Rgb; 6] = [[0.47, 0.25, 0.18], [0.66, 0.61, 0.52], [0.55, 0.42, 0.30], [0.42, 0.43, 0.43], [0.70, 0.68, 0.63], [0.38, 0.22, 0.17]];
const CLOTH: [Rgb; 6] = [[0.42, 0.08, 0.07], [0.08, 0.20, 0.16], [0.10, 0.16, 0.30], [0.62, 0.42, 0.12], [0.34, 0.16, 0.24], [0.55, 0.52, 0.45]];
const SHOPS: [Facility; 9] = [
    Facility::Boutique, Facility::Cafe, Facility::Books, Facility::Grocery, Facility::Salon, Facility::Restaurant, Facility::Boutique, Facility::Clinic, Facility::Arcade,
];

/// Origin of `b`: the middle of the plan on the ground, `fwd` towards the car park.
pub(crate) fn build(b: &mut LmBuilder, culture: u8, neon: bool, seed: i32) {
    let r = |k: i32| hash3a(k, seed, 77, 4021);
    let pick = |k: i32, n: usize| ((r(k) * n as f64) as usize).min(n - 1);
    let wall = WALLS[pick(0, WALLS.len())];
    // Red walls are of brick, the others of stone
    let stuff = if wall[0] > wall[1] * 1.4 { crate::alley::BRICK } else { crate::alley::ASHLAR };
    let trim = if pick(1, 3) == 0 { [0.30, 0.29, 0.28] } else { [0.62, 0.59, 0.53] };
    let (fwd, back, right) = (b.fwd, b.fwd.neg(), b.right);

    // Down into a slope, and a step all round
    b.add_box(-17.4, 17.4, -3.5, 0.25, -9.4, 9.4, STONE, 0.0);
    // The bodies stand back behind their piers
    const FACE: f64 = 8.20;
    for s in [-1.0f64, 1.0] {
        let x = |a: f64, c: f64| ((s * a).min(s * c), (s * a).max(s * c));
        let (x0, x1) = x(5.8, 16.75);
        b.add_box(x0, x1, 0.25, 10.5, -8.75, FACE, wall, stuff);
        const BAYS: usize = 4;
        let wide = (17.0 - 6.0) / BAYS as f64;
        for k in 0..=BAYS {
            let c = 6.0 + wide * k as f64;
            let half = if k == BAYS { 0.40 } else { 0.27 };
            let c = if k == BAYS { c - 0.40 } else { c };
            let (p, q) = x(c - half, c + half);
            b.add_box(p, q, 0.25, 0.95, FACE, 8.72, STONE, 0.0);
            b.add_box(p, q, 0.95, 10.1, FACE, 8.62, wall, stuff);
            b.add_box(p - 0.05, q + 0.05, 9.65, 9.90, FACE, 8.70, trim, 0.0);
        }
        for k in 0..BAYS {
            let n = k as i32 + if s > 0.0 { 20 } else { 40 };
            let (a, c) = (6.0 + wide * k as f64 + 0.27, 6.0 + wide * (k + 1) as f64 - if k + 1 == BAYS { 0.80 } else { 0.27 });
            let (p, q) = x(a, c);
            let m = 0.5 * (p + q);
            // Shop: a low wall, the pane, its frame, the fascia with a name
            let own = if pick(n, 4) == 0 { [0.15, 0.17, 0.19] } else { CLOTH[pick(n + 100, CLOTH.len())].map(|v| v * 0.8) };
            b.add_box(p, q, 0.25, 0.70, FACE, 8.40, own, 0.0);
            let pane = |b: &mut LmBuilder, y: (f64, f64), floor: f64, seed: f64, kind: f32| {
                let (l, r) = (b.pt(p, y.0, FACE + 0.08), b.pt(q, y.0, FACE + 0.08));
                b.add_pane(l, r, fwd, (0.0, 1.0), (y.0 - floor, y.1 - floor), q - p, seed, kind);
            };
            pane(b, (0.70, 3.55), 0.25, r(n + 700), crate::alley::SHOP);
            for x in [p + 0.05, m, q - 0.05] {
                b.add_box(x - 0.045, x + 0.045, 0.70, 3.55, FACE + 0.08, FACE + 0.20, FRAME, 0.0);
            }
            b.add_box(p, q, 2.78, 2.86, FACE + 0.08, FACE + 0.19, FRAME, 0.0);
            b.add_box(p, q, 3.55, 4.35, FACE, 8.52, own, 0.0);
            b.add_box(p, q, 4.35, 4.47, FACE, 8.62, trim, 0.0);
            let sign = Sign::new(SHOPS[pick(n + 200, SHOPS.len())], Place::Fascia, culture, neon, [r(n + 300), r(n + 400), r(n + 500)]);
            let h = (0.52f64).min((q - p - 0.3) / sign.chars());
            letter(b, &sign, true, m, 8.545, 3.95 - 0.5 * h, h, fwd);
            if r(n + 600) < 0.5 {
                // An awning rolled out on two arms
                let cloth = CLOTH[pick(n + 100, CLOTH.len())];
                let (hi, lo) = ((3.50, 8.53), (2.95, 9.75));
                let at = |b: &LmBuilder, x: f64, e: (f64, f64)| b.pt(x, e.0, e.1);
                let quad = [at(b, p + 0.05, hi), at(b, q - 0.05, hi), at(b, q - 0.05, lo), at(b, p + 0.05, lo)];
                let up = b.up.scale(1.22).add(fwd.scale(0.55)).normalize();
                b.push_quad(quad[0], quad[1], quad[2], quad[3], up, cloth, 0.0);
                b.push_quad(quad[0], quad[1], quad[2], quad[3], up.neg(), cloth.map(|v| v * 0.8), 0.0);
                b.add_box(p + 0.05, q - 0.05, 2.72, 2.96, 9.73, 9.755, cloth, 0.0);
            }
            // Upstairs: a parapet of panels, two windows with a sill between posts, a string course
            b.add_box(p, q, 4.47, 5.70, FACE, 8.42, wall, stuff);
            b.add_box(p, q, 5.70, 5.82, FACE, 8.60, trim, 0.0);
            pane(b, (5.82, 8.75), 5.0, r(n + 800), if r(n + 900) < 0.5 { crate::alley::SHOP } else { crate::alley::OFFICE });
            for x in [p + 0.04, m, q - 0.04] {
                b.add_box(x - 0.04, x + 0.04, 5.82, 8.75, FACE + 0.08, FACE + 0.17, FRAME, 0.0);
            }
            b.add_box(p, q, 7.90, 7.97, FACE + 0.08, FACE + 0.16, FRAME, 0.0);
            b.add_box(p, q, 8.75, 9.00, FACE, 8.50, trim, 0.0);
            b.add_box(p, q, 9.00, 10.1, FACE, 8.42, wall, stuff);
        }
        // Cornice and the edge of the roof
        let (p, q) = x(6.0, 17.25);
        b.add_box(p, q, 10.1, 10.32, 8.0, 8.86, trim, 0.0);
        b.add_box(p, q, 10.32, 10.5, 8.0, 9.02, trim, 0.0);
        let (p, q) = x(6.0, 17.0);
        for (z0, z1) in [(8.40, 8.72), (-9.0, -8.68)] {
            b.add_box(p, q, 10.5, 11.25, z0, z1, wall, stuff);
            b.add_box(p, q, 11.25, 11.35, z0 - 0.06, z1 + 0.06, trim, 0.0);
        }
        let (p, q) = x(16.68, 17.0);
        b.add_box(p, q, 10.5, 11.25, -8.68, 8.40, wall, stuff);
        b.add_box(p - 0.06, q + 0.06, 11.25, 11.35, -9.06, 8.78, trim, 0.0);
        let (p, q) = x(6.0, 16.68);
        b.add_box(p, q, 10.5, 10.56, -8.68, 8.40, ROOF, 0.0);

        // The flank: piers, windows upstairs, blind panels below, a pipe for the rain
        let n = 5;
        let deep = 17.0 / n as f64;
        let (w0, w1) = x(16.75, 17.0);
        for k in 0..=n {
            let z = (-8.70 + deep * k as f64).min(8.0);
            b.add_box(w0, w1, 0.25, 10.1, z, z + 0.45, wall, stuff);
        }
        for (y0, y1, o) in [(0.25, 0.95, 17.10), (4.35, 4.60, 17.06), (10.1, 10.32, 17.14), (10.32, 10.5, 17.28)] {
            let (p, q) = x(16.75, o);
            b.add_box(p, q, y0, y1, -8.9, 8.62, if y0 < 1.0 { STONE } else { trim }, 0.0);
        }
        for k in 0..n {
            let (z0, z1) = (-8.70 + deep * k as f64 + 0.95, -8.70 + deep * (k + 1) as f64 - 0.5);
            let (p, q) = x(16.75, 16.83);
            b.add_box(p, q, 5.82, 8.75, z0, z1, GLASS, 0.12);
            let (p, q) = x(16.75, 16.92);
            for z in [z0, 0.5 * (z0 + z1), z1] {
                b.add_box(p, q, 5.82, 8.75, z - 0.045, z + 0.045, FRAME, 0.0);
            }
            b.add_box(p, q, 8.75, 8.90, z0 - 0.05, z1 + 0.05, trim, 0.0);
            let (p, q) = x(16.75, 17.02);
            b.add_box(p, q, 5.68, 5.82, z0 - 0.08, z1 + 0.08, trim, 0.0);
        }
        b.add_frustum(s * 17.08, -7.6, 0.3, 10.2, 0.06, 0.06, 6, [0.36, 0.36, 0.35], 0.0, false);

        // Plant on the roof: cooling units with louvres and fans, ducts between
        for k in 0..2 {
            let z = -5.6 + 4.6 * k as f64;
            let (p, q) = x(10.2, 13.1);
            b.add_box(p, q, 10.70, 12.10, z - 1.0, z + 1.0, STEEL, 0.0);
            for j in 0..5 {
                let y = 10.95 + 0.20 * j as f64;
                b.add_box(p + 0.15, q - 0.15, y, y + 0.09, z + 1.0, z + 1.03, FRAME, 0.0);
            }
            for f in [p + 0.75, q - 0.75] {
                b.add_frustum(f, z, 12.10, 12.28, 0.55, 0.52, 10, FRAME, 0.0, true);
            }
        }
        let (p, q) = x(11.3, 12.0);
        b.add_box(p, q, 10.75, 11.25, -3.7, -1.9, STEEL, 0.0);
    }

    // Behind: gates for the lorries on a ramp of concrete, a door, vents
    for (k, x) in [-13.2f64, -9.0, 9.0, 13.2].into_iter().enumerate() {
        b.add_box(x - 1.6, x + 1.6, 0.25, 3.5, -8.83, -8.75, [0.44, 0.45, 0.45], 0.0);
        for j in 0..7 {
            let y = 0.60 + 0.42 * j as f64;
            b.add_box(x - 1.6, x + 1.6, y, y + 0.05, -8.86, -8.83, [0.30, 0.31, 0.31], 0.0);
        }
        for q in [x - 1.75, x + 1.75] {
            b.add_box(q - 0.12, q + 0.12, 0.25, 3.6, -9.0, -8.75, if k % 2 == 0 { [0.62, 0.46, 0.10] } else { trim }, 0.0);
        }
        b.add_box(x - 2.0, x + 2.0, 3.6, 3.75, -9.7, -8.75, STEEL, 0.0);
        b.add_box(x - 1.1, x + 1.1, 7.0, 8.2, -8.80, -8.75, FRAME, 0.0);
    }
    b.add_box(-17.0, 17.0, 4.35, 4.60, -8.85, -8.75, trim, 0.0);

    // The hall between the wings, behind a tall frame of stone
    b.add_box(-6.0, 6.0, 0.25, 12.4, -9.0, 8.60, trim.map(|v| v * 0.9), 0.0);
    for s in [-1.0f64, 1.0] {
        b.add_box((s * 5.25).min(s * 6.15), (s * 5.25).max(s * 6.15), 0.25, 12.7, 8.60, 9.45, trim, 0.0);
    }
    b.add_box(-5.25, 5.25, 10.5, 12.7, 8.60, 9.45, trim, 0.0);
    b.add_box(-6.35, 6.35, 12.7, 12.95, 8.45, 9.62, trim.map(|v| v * 0.85), 0.0);
    b.add_box(-5.25, 5.25, 0.30, 10.5, 8.60, 8.68, LIT, 0.45);
    for k in 0..=7 {
        let x = -5.25 + 1.5 * k as f64;
        // Room for the doors in the middle
        let from = if (k == 3) || (k == 4) { 3.0 } else { 0.30 };
        b.add_box(x - 0.05, x + 0.05, from, 10.5, 8.68, 8.92, FRAME, 0.0);
    }
    for y in [2.95f64, 5.0, 6.8, 8.6] {
        b.add_box(-5.25, 5.25, y, y + if y == 5.0 { 0.35 } else { 0.09 }, 8.68, 8.88, FRAME, 0.0);
    }
    for x in [-1.62f64, 0.0, 1.62] {
        b.add_box(x - 0.06, x + 0.06, 0.30, 2.95, 8.68, 8.86, STEEL, 0.0);
    }
    b.add_box(-1.6, 1.6, 0.25, 0.27, 8.9, 10.1, [0.10, 0.10, 0.10], 0.0);
    // Canopy on slender columns, with lamps in its ceiling
    b.add_box(-6.6, 6.6, 3.55, 3.70, 8.9, 10.15, [0.75, 0.73, 0.68], 0.0);
    b.add_box(-6.7, 6.7, 3.70, 3.98, 8.9, 10.25, FRAME, 0.0);
    for x in [-4.8f64, -1.6, 1.6, 4.8] {
        b.add_box(x - 0.16, x + 0.16, 3.53, 3.55, 9.35, 9.67, [1.0, 0.90, 0.72], 0.8);
    }
    for x in [-6.2f64, 6.2] {
        b.add_frustum(x, 9.85, 0.0, 3.6, 0.11, 0.09, 8, STEEL, 0.0, false);
    }
    let name = Sign::new(Facility::Market, Place::Roof, culture, neon, [r(3), 0.2 + 0.6 * r(4), r(5)]);
    let h = (1.25f64).min(9.2 / name.chars());
    letter(b, &name, true, 0.0, 9.48, 11.6 - 0.5 * h, h, fwd);
    if r(6) < 0.5 {
        letter(b, &name, true, 0.0, -9.04, 9.0, h * 0.8, back);
    }

    // A glass roof over the hall, in ribs
    let ridge = 14.0;
    for s in [-1.0f64, 1.0] {
        let q = [b.pt(s * 4.6, 12.75, -6.6), b.pt(s * 4.6, 12.75, 6.6), b.pt(0.0, ridge, 6.6), b.pt(0.0, ridge, -6.6)];
        b.push_quad(q[0], q[1], q[2], q[3], b.up.scale(4.6).add(right.scale(s * 1.25)).normalize(), [0.13, 0.17, 0.20], 0.0);
        b.add_box((s * 4.5).min(s * 4.75), (s * 4.5).max(s * 4.75), 12.4, 12.85, -6.7, 6.7, FRAME, 0.0);
        for k in 0..=6 {
            let z = -6.6 + 2.2 * k as f64;
            b.add_strut([s * 4.6, 12.80, z], [0.0, ridge + 0.05, z], 0.05, STEEL, 0.0);
        }
        // Gables
        let g = [b.pt(-4.6, 12.75, s * 6.6), b.pt(4.6, 12.75, s * 6.6), b.pt(0.0, ridge, s * 6.6)];
        b.push_quad(g[0], g[1], g[2], g[2], fwd.scale(s), GLASS, 0.15);
    }

    b.push_light(0.0, 3.3, 10.6, 1.0);
    b.push_light(-10.0, 4.2, 10.6, 4.0);
    b.push_light(10.0, 4.2, 10.6, 3.0);
}

