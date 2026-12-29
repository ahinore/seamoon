//! Works and sights of a town that are made of steel and concrete: stadium, lattice tower, big wheel, control tower and
//! hangar, radio telescope, power station, refinery, wind turbines, solar field, container quay, cargo ship, lighthouse.
//! Origins and outlines are those of the plain ones in `landmarks`.

use crate::alley::{ASHLAR, BOARDS, BRICK, OFFICE, SHOP};
use crate::landmarks::LmBuilder;
use crate::math::DVec3;
use crate::monuments::{gable, lathe, mul, sheet, Face};
use crate::noise::hash3a;
use crate::street_props::PROP_VERTEX_STRIDE;

type Rgb = [f32; 3];

const TAU: f64 = std::f64::consts::TAU;
const PI: f64 = std::f64::consts::PI;
const CONCRETE: Rgb = [0.42, 0.41, 0.385];
const PAVED: Rgb = [0.27, 0.27, 0.26];
const STEEL: Rgb = [0.33, 0.34, 0.35];
const DARK: Rgb = [0.05, 0.05, 0.055];
const WHITE: Rgb = [0.70, 0.70, 0.68];
const RED: Rgb = [0.52, 0.060, 0.045];
const SAFETY: Rgb = [0.62, 0.42, 0.04];
const LAMP: Rgb = [1.0, 0.95, 0.84];
const BEACON: Rgb = [1.0, 0.14, 0.10];
const NONE: (f64, f64) = (0.0, 0.0);

fn luck(k: i32, seed: i32) -> f64 { hash3a(k, seed, 67, 6091) }

/// Round bar between two points.
pub(crate) fn tube(b: &mut LmBuilder, p: [f64; 3], q: [f64; 3], r: f64, segs: usize, col: Rgb, emis: f32) {
    let (a, c) = (b.pt(p[0], p[1], p[2]), b.pt(q[0], q[1], q[2]));
    let d = c.sub(a);
    if d.len_sq() < 1e-6 { return }
    let d = d.normalize();
    let u = (if d.dot(b.up).abs() < 0.9 { b.up } else { b.right }).cross(d).normalize();
    let v = d.cross(u);
    let base = (b.verts.len() / PROP_VERTEX_STRIDE) as u32;
    for k in 0..=segs {
        let (s, cs) = (k as f64 / segs as f64 * TAU).sin_cos();
        let n = u.scale(cs).add(v.scale(s));
        for e in [a, c] {
            let p = e.add(n.scale(r));
            b.verts.extend_from_slice(&[p.x as f32, p.y as f32, p.z as f32, n.x as f32, n.y as f32, n.z as f32, col[0], col[1], col[2], emis]);
        }
    }
    for k in 0..segs as u32 {
        let i = base + 2 * k;
        b.indices.extend_from_slice(&[i, i + 2, i + 3, i, i + 3, i + 1]);
    }
}

/// Bars through all the points.
fn run(b: &mut LmBuilder, p: &[[f64; 3]], r: f64, segs: usize, col: Rgb) {
    for w in p.windows(2) { tube(b, w[0], w[1], r, segs, col, 0.0); }
}

/// Work in a frame that stands at `at`, turned by `yaw` about the upright and tipped forwards by `tip`.
pub(crate) fn turned(b: &mut LmBuilder, at: [f64; 3], yaw: f64, tip: f64, make: impl FnOnce(&mut LmBuilder)) {
    let origin = b.pt(at[0], at[1], at[2]);
    let (s, c) = yaw.sin_cos();
    let (right, fwd) = (b.right.scale(c).sub(b.fwd.scale(s)), b.fwd.scale(c).add(b.right.scale(s)));
    let (ts, tc) = tip.sin_cos();
    let (up, fwd) = (b.up.scale(tc).add(fwd.scale(ts)), fwd.scale(tc).sub(b.up.scale(ts)));
    make(&mut LmBuilder { verts: &mut *b.verts, indices: &mut *b.indices, lights: &mut *b.lights, origin, right, up, fwd });
}

/// Round railing: posts and two rails.
pub(crate) fn rail_ring(b: &mut LmBuilder, c: (f64, f64), y: f64, r: f64, n: usize, col: Rgb) {
    for k in 0..n {
        let p = |k: usize| { let (s, cs) = (k as f64 / n as f64 * TAU).sin_cos(); (c.0 + cs * r, c.1 + s * r) };
        let (u, v) = (p(k), p(k + 1));
        for h in [0.55, 1.05] { b.add_strut([u.0, y + h, u.1], [v.0, y + h, v.1], 0.03, col, 0.0); }
        b.add_strut([u.0, y, u.1], [u.0, y + 1.05, u.1], 0.03, col, 0.0);
    }
}

pub(crate) fn rail(b: &mut LmBuilder, p: [f64; 3], q: [f64; 3], col: Rgb) {
    let l = ((q[0] - p[0]).powi(2) + (q[1] - p[1]).powi(2) + (q[2] - p[2]).powi(2)).sqrt();
    let n = (l / 1.8).ceil().max(1.0) as i32;
    for h in [0.55, 1.05] { b.add_strut([p[0], p[1] + h, p[2]], [q[0], q[1] + h, q[2]], 0.03, col, 0.0); }
    for i in 0..=n {
        let t = i as f64 / n as f64;
        let at = [0, 1, 2].map(|k| p[k] + (q[k] - p[k]) * t);
        b.add_strut(at, [at[0], at[1] + 1.05, at[2]], 0.03, col, 0.0);
    }
}

/// Stair that winds round a tank, or a tower.
pub(crate) fn winding(b: &mut LmBuilder, c: (f64, f64), r: f64, y: (f64, f64), turn: (f64, f64), col: Rgb) {
    let n = ((y.1 - y.0) / 0.55).ceil() as i32;
    let at = |t: f64, r: f64| { let (s, cs) = (turn.0 + (turn.1 - turn.0) * t).sin_cos(); (c.0 + cs * r, c.1 + s * r) };
    for i in 0..n {
        let (t0, t1) = (i as f64 / n as f64, (i + 1) as f64 / n as f64);
        let h = y.0 + (y.1 - y.0) * t1;
        let (p, q, s, t) = (at(t0, r), at(t0, r + 0.9), at(t1, r + 0.9), at(t1, r));
        let k = [b.pt(p.0, h, p.1), b.pt(q.0, h, q.1), b.pt(s.0, h, s.1), b.pt(t.0, h, t.1)];
        sheet(b, k, b.up, col, 0.0);
        sheet(b, k.map(|p| p.sub(b.up.scale(0.05))), b.up.neg(), col, 0.0);
        let g = h - (y.1 - y.0) / n as f64;
        b.add_strut([q.0, g + 1.0, q.1], [s.0, h + 1.0, s.1], 0.03, col, 0.0);
        if i % 2 == 0 { b.add_strut([q.0, g, q.1], [q.0, g + 1.0, q.1], 0.025, col, 0.0); }
    }
}

/// Row of windows with their bars; rooms behind.
#[allow(clippy::too_many_arguments)]
pub(crate) fn windows(b: &mut LmBuilder, f: Face, a: (f64, f64), y: (f64, f64), floor: f64, n: i32, kind: f32, seed: i32) {
    let w = (a.1 - a.0) / n as f64;
    let out = f.out(b);
    for i in 0..n {
        let (p, q) = (a.0 + w * i as f64 + 0.05, a.0 + w * (i + 1) as f64 - 0.05);
        let (l, r) = (f.pt(b, p, y.0, 0.03), f.pt(b, q, y.0, 0.03));
        b.add_pane(l, r, out, (0.0, 1.0), (y.0 - floor, y.1 - floor), (q - p).min(7.9), luck(i, seed), kind);
    }
    for i in 0..=n {
        let x = a.0 + w * i as f64;
        f.slab(b, (x - 0.05, x + 0.05), y, (0.0, 0.10), DARK, 0.0);
    }
    f.slab(b, (a.0 - 0.1, a.1 + 0.1), (y.1, y.1 + 0.12), (0.0, 0.14), DARK, 0.0);
    f.slab(b, (a.0 - 0.1, a.1 + 0.1), (y.0 - 0.10, y.0), (0.0, 0.18), CONCRETE, 0.0);
}

/// A shed clad in ribbed sheet, with a plinth and a low gable roof; `(x, z)` its middle, ridge along z.
fn shed(b: &mut LmBuilder, c: (f64, f64), half: (f64, f64), y: (f64, f64), rise: f64, wall: Rgb, roof: Rgb) {
    b.add_box(c.0 - half.0 - 0.06, c.0 + half.0 + 0.06, y.0, y.0 + 0.9, c.1 - half.1 - 0.06, c.1 + half.1 + 0.06, CONCRETE, 0.0);
    b.add_box(c.0 - half.0, c.0 + half.0, y.0, y.1, c.1 - half.1, c.1 + half.1, wall, BOARDS);
    let f = Face { x: c.0, z: c.1, nx: 0.0, nz: 1.0 };
    gable(b, f, half.0, (-half.1, half.1), (y.1, y.1 + rise), 0.35, roof, wall, BOARDS);
}

fn aviation(b: &mut LmBuilder, x: f64, y: f64, z: f64) { b.add_box(x - 0.22, x + 0.22, y, y + 0.55, z - 0.22, z + 0.22, BEACON, 8.0); }

/// Mast of four chords with bracing.
fn lattice(b: &mut LmBuilder, c: (f64, f64), y: (f64, f64), w: (f64, f64), n: usize, hw: f64, col: Rgb) {
    for i in 0..n {
        let (t0, t1) = (i as f64 / n as f64, (i + 1) as f64 / n as f64);
        let (y0, y1) = (y.0 + (y.1 - y.0) * t0, y.0 + (y.1 - y.0) * t1);
        let (r0, r1) = (w.0 + (w.1 - w.0) * t0, w.0 + (w.1 - w.0) * t1);
        let s = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)];
        for k in 0..4 {
            let (p, q) = (s[k], s[(k + 1) & 3]);
            let at = |p: (f64, f64), r: f64, y: f64| [c.0 + p.0 * r, y, c.1 + p.1 * r];
            b.add_strut(at(p, r0, y0), at(p, r1, y1), hw, col, 0.0);
            b.add_strut(at(p, r1, y1), at(q, r1, y1), hw * 0.55, col, 0.0);
            if (i + k) & 1 == 0 { b.add_strut(at(p, r0, y0), at(q, r1, y1), hw * 0.5, col, 0.0) } else { b.add_strut(at(q, r0, y0), at(p, r1, y1), hw * 0.5, col, 0.0) }
        }
    }
}

pub(crate) fn stadium(b: &mut LmBuilder) {
    const N: usize = 64;
    // Rounded oblong: `r` 0 at the pitch, 1 at the outer wall
    let at = |k: f64, r: f64| {
        let (s, c) = (k / N as f64 * TAU).sin_cos();
        let e = 0.58 + 0.10 * r;
        ((27.0 + 16.0 * r) * c.signum() * c.abs().powf(e), (18.0 + 15.0 * r) * s.signum() * s.abs().powf(e))
    };
    let pt = |b: &LmBuilder, k: f64, r: f64, y: f64| { let p = at(k, r); b.pt(p.0, y, p.1) };
    let club = [[0.36, 0.045, 0.05], [0.04, 0.10, 0.30], [0.03, 0.20, 0.10], [0.50, 0.30, 0.03]][(luck(1, (b.origin.x * 0.1) as i32) * 4.0) as usize & 3];
    b.add_box(-34.0, 34.0, -5.0, 0.35, -24.0, 24.0, PAVED, 0.0);
    // Pitch
    for i in 0..12 {
        let x = -24.0 + 4.0 * i as f64;
        b.add_box(x, x + 4.0, 0.3, 0.42, -14.6, 14.6, if i % 2 == 0 { [0.075, 0.20, 0.045] } else { [0.10, 0.25, 0.06] }, 0.0);
    }
    let chalk = [0.76, 0.77, 0.75];
    let mut line = |x0: f64, x1: f64, z0: f64, z1: f64| b.add_box(x0 - 0.06, x1 + 0.06, 0.4, 0.44, z0 - 0.06, z1 + 0.06, chalk, 0.0);
    for s in [-1.0f64, 1.0] {
        line(-22.0, 22.0, s * 13.6, s * 13.6);
        line(s * 22.0, s * 22.0, -13.6, 13.6);
        for (d, w) in [(6.8, 8.2), (2.4, 3.8)] {
            line(s * (22.0 - d), s * (22.0 - d), -w, w);
            for e in [-w, w] { line((s * 22.0).min(s * (22.0 - d)), (s * 22.0).max(s * (22.0 - d)), e, e); }
        }
    }
    line(0.0, 0.0, -13.6, 13.6);
    for i in 0..24 {
        let p = |i: i32| { let (s, c) = (i as f64 / 24.0 * TAU).sin_cos(); [c * 3.9, 0.43, s * 3.9] };
        b.add_strut(p(i), p(i + 1), 0.06, chalk, 0.0);
    }
    for s in [-1.0, 1.0] {
        let x = s * 22.0;
        run(b, &[[x, 0.4, -1.9], [x, 2.1, -1.9], [x, 2.1, 1.9], [x, 0.4, 1.9]], 0.06, 6, WHITE);
        for i in 0..=8 {
            let z = -1.9 + 0.475 * i as f64;
            b.add_ribbon([x, 2.1, z], [x + s * 1.1, 1.9, z], 0.012, WHITE);
            b.add_strut([x + s * 1.1, 1.9, z], [x + s * 1.5, 0.4, z], 0.012, WHITE, 0.0);
        }
        // Benches under a roof
        b.add_box(s * 6.0 - 2.4, s * 6.0 + 2.4, 0.4, 2.0, -16.6, -16.4, club, 0.0);
        b.add_box(s * 6.0 - 2.4, s * 6.0 + 2.4, 1.95, 2.05, -16.6, -15.3, club, 0.0);
        b.add_box(s * 6.0 - 2.3, s * 6.0 + 2.3, 0.4, 0.85, -16.3, -15.8, WHITE, 0.0);
    }
    // Stands: a lower and an upper tier in rows, with gangways
    let strip = |b: &mut LmBuilder, k: usize, a: (f64, f64), c: (f64, f64), col: Rgb, mark: f32, out: DVec3| {
        let q = [pt(b, k as f64, a.0, a.1), pt(b, k as f64 + 1.0, a.0, a.1), pt(b, k as f64 + 1.0, c.0, c.1), pt(b, k as f64, c.0, c.1)];
        sheet(b, q, out, col, mark);
    };
    for k in 0..N {
        let m = at(k as f64 + 0.5, 0.5);
        let inward = b.right.scale(-m.0).sub(b.fwd.scale(m.1)).normalize();
        let up = b.up;
        let gang = k % 8 == 0;
        for (r0, r1, y0, y1, rows) in [(0.04, 0.42, 1.5, 6.4, 9usize), (0.47, 0.94, 9.4, 17.4, 11)] {
            for i in 0..rows {
                let (t0, t1) = (i as f64 / rows as f64, (i + 1) as f64 / rows as f64);
                let (a, c) = (r0 + (r1 - r0) * t0, r0 + (r1 - r0) * t1);
                let (h0, h1) = (y0 + (y1 - y0) * t0, y0 + (y1 - y0) * t1);
                strip(b, k, (a, h0), (a, h1), CONCRETE, 0.0, inward);
                strip(b, k, (a, h1), (c, h1), CONCRETE, 0.0, up);
                if !gang {
                    // Seats: the back of each row over its tread
                    let col = if (k / 8 + i / 6) % 5 == 0 { WHITE } else { mul(club, 1.15) };
                    let e = a + (c - a) * 0.62;
                    strip(b, k, (e - 0.012, h1 + 0.36), (e, h1 + 0.78), col, 0.0, inward);
                    strip(b, k, (e - 0.03, h1 + 0.34), (e - 0.008, h1 + 0.38), col, 0.0, up);
                }
            }
            let low = if r0 < 0.1 { 0.3 } else { y0 - 0.35 };
            strip(b, k, (r0 - 0.012, low), (r0 - 0.012, y0 + 0.95), if r0 < 0.1 { club } else { CONCRETE }, 0.0, inward);
            strip(b, k, (r0 - 0.004, y0 + 0.95), (r0 - 0.004, y0), CONCRETE, 0.0, inward.neg());
            strip(b, k, (r0 - 0.012, y0 + 0.95), (r0 - 0.004, y0 + 0.95), WHITE, 0.0, up);
        }
        // Concourse between the tiers, glazed, and the floor of the upper one
        strip(b, k, (0.42, 6.4), (0.47, 6.4), CONCRETE, 0.0, up);
        strip(b, k, (0.47, 9.4), (0.47, 6.4), if k % 4 == 2 { DARK } else { [0.13, 0.14, 0.15] }, 0.0, inward);
        // Rakers seen from outside, floors of the ring, and the wall that stands back
        let outw = inward.neg();
        strip(b, k, (0.47, 9.0), (0.94, 16.9), mul(CONCRETE, 0.7), 0.0, up.neg());
        for y in [5.2, 10.4, 15.8] {
            strip(b, k, (0.62, y), (1.0, y), CONCRETE, 0.0, up);
            strip(b, k, (0.62, y - 0.45), (1.0, y - 0.45), mul(CONCRETE, 0.8), 0.0, up.neg());
            strip(b, k, (1.0, y - 0.45), (1.0, y), CONCRETE, 0.0, outw);
            // Parapet of the walk
            strip(b, k, (0.995, y), (0.995, y + 1.05), if y > 15.0 { club } else { [0.50, 0.50, 0.48] }, 0.0, outw);
            strip(b, k, (0.98, y), (0.98, y + 1.05), [0.50, 0.50, 0.48], 0.0, inward);
        }
        strip(b, k, (0.80, 0.0), (0.80, 15.4), [0.20, 0.20, 0.20], 0.0, outw);
        strip(b, k, (1.0, -5.0), (1.0, 0.35), PAVED, 0.0, outw);
        strip(b, k, (0.8, 0.35), (1.0, 0.35), PAVED, 0.0, up);
        // Shops and gates on the ground
        let (p, q) = (pt(b, k as f64 + 0.06, 0.81, 0.5), pt(b, k as f64 + 0.94, 0.81, 0.5));
        let wide = q.sub(p).len();
        let n = q.sub(p).cross(b.up).normalize();
        let n = if n.dot(outw) < 0.0 { n.neg() } else { n };
        if k % 4 != 0 { b.add_pane(p, q, n, (0.0, 1.0), (0.2, 3.9), wide.min(7.9), luck(k as i32, 3), SHOP); }
        // Leaning columns outside
        if k % 2 == 0 {
            let (g, h) = (at(k as f64, 1.0), at(k as f64, 1.10));
            b.add_strut([g.0, 0.0, g.1], [h.0, 20.4, h.1], 0.34, [0.52, 0.51, 0.49], 0.0);
        }
        // Roof: ribbed sheet on trusses, a gutter and a lit lip
        strip(b, k, (0.36, 24.0), (1.14, 20.6), [0.56, 0.57, 0.57], BOARDS, up);
        strip(b, k, (0.36, 23.7), (1.14, 20.2), [0.42, 0.43, 0.43], 0.0, up.neg());
        strip(b, k, (0.36, 23.4), (0.36, 24.1), WHITE, 0.0, inward);
        strip(b, k, (1.14, 20.0), (1.14, 20.75), WHITE, 0.0, outw);
        if k % 4 == 0 {
            let v = |r: f64, y: f64| { let p = at(k as f64, r); [p.0, y, p.1] };
            b.add_strut(v(1.02, 20.8), v(0.98, 29.0), 0.26, WHITE, 0.0);
            b.add_strut(v(0.98, 29.0), v(0.42, 24.0), 0.12, WHITE, 0.0);
            b.add_strut(v(0.98, 29.0), v(0.70, 22.7), 0.10, WHITE, 0.0);
            b.add_strut(v(0.98, 29.0), v(1.13, 20.7), 0.12, WHITE, 0.0);
        }
        if k % 2 == 1 {
            let p = at(k as f64 + 0.5, 0.40);
            b.add_box(p.0 - 0.6, p.0 + 0.6, 22.9, 23.4, p.1 - 0.35, p.1 + 0.35, LAMP, 1.0);
        }
    }
    // Score boards behind the goals
    for s in [-1.0f64, 1.0] {
        let f = Face { x: s * 36.5, z: 0.0, nx: -s, nz: 0.0 };
        f.slab(b, (-5.6, 5.6), (17.8, 22.0), (-0.5, 0.0), DARK, 0.0);
        f.slab(b, (-5.3, 5.3), (18.1, 21.7), (0.0, 0.04), [0.02, 0.035, 0.06], 0.0);
        for (a, col) in [(-3.0, [1.0, 0.72, 0.2]), (3.0, [1.0, 0.72, 0.2])] {
            // Figures of seven bars
            let on = [0b1110111u8, 0b0100100, 0b1011101, 0b1101101, 0b0101110][(luck(if a > 0.0 { 5 } else { 6 }, 9) * 5.0) as usize % 5];
            for (i, r) in [(-0.7, 0.7, 21.1, 21.35), (-0.9, -0.65, 20.0, 21.1), (0.65, 0.9, 20.0, 21.1), (-0.7, 0.7, 19.8, 20.05), (-0.9, -0.65, 18.7, 19.8), (0.65, 0.9, 18.7, 19.8), (-0.7, 0.7, 18.45, 18.7)].into_iter().enumerate() {
                if on >> (6 - i) & 1 == 1 { f.slab(b, (a + r.0, a + r.1), (r.2, r.3), (0.04, 0.07), col, 0.55); }
            }
        }
    }
    b.push_light(0.0, 20.0, 0.0, 1.0);
    for s in [-1.0, 1.0] { b.push_light(s * 18.0, 17.0, 0.0, 1.0); }
}

pub(crate) fn lattice_tower(b: &mut LmBuilder, banded: bool) {
    let paint = |y: f64| -> Rgb {
        if !banded { return [0.20, 0.145, 0.10] }
        if ((y / 16.0) as i32) % 2 == 0 { [0.62, 0.10, 0.045] } else { [0.72, 0.71, 0.68] }
    };
    // Outer half width of the tower and width of a leg
    let half = |y: f64| 2.0 + 20.0 * (-(y / 34.0)).exp() * (1.0 - y / 210.0);
    let stone = [0.44, 0.41, 0.35];
    for (sx, sz) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
        let (x, z) = (sx * 20.0, sz * 20.0);
        for (r, y0, y1) in [(4.4, -4.5, 1.2), (3.9, 1.2, 2.6), (3.4, 2.6, 3.2)] { b.add_box(x - r, x + r, y0, y1, z - r, z + r, stone, ASHLAR); }
        // One leg: four chords, braced on its four sides
        let n = 8;
        let corner = |y: f64, i: usize| {
            let (o, w) = (half(y), 4.4 - 2.4 * (y / 62.0));
            let k = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)][i & 3];
            [sx * (o - k.0 * w), y, sz * (o - k.1 * w)]
        };
        for i in 0..n {
            let (y0, y1) = (3.0 + 59.0 * (i as f64 / n as f64).powf(1.05), 3.0 + 59.0 * ((i + 1) as f64 / n as f64).powf(1.05));
            let col = paint(0.5 * (y0 + y1));
            for k in 0..4 {
                b.add_strut(corner(y0, k), corner(y1, k), 0.30 - 0.012 * i as f64, col, 0.0);
                b.add_strut(corner(y1, k), corner(y1, k + 1), 0.13, col, 0.0);
                b.add_strut(corner(y0, k), corner(y1, k + 1), 0.10, col, 0.0);
                b.add_strut(corner(y0, k + 1), corner(y1, k), 0.10, col, 0.0);
            }
        }
    }
    // Arches between the legs
    for k in 0..4 {
        let f = Face::of(NONE, NONE, k);
        let col = paint(8.0);
        for i in 0..14 {
            let p = |i: i32, r: f64| {
                let a = PI * i as f64 / 14.0;
                let y = 9.0 + r * 1.02 * a.sin();
                (-(r + 1.5) * a.cos(), y, half(y) - 0.3)
            };
            for (r, w) in [(13.0, 0.18), (14.6, 0.14)] { f.strut(b, to(p(i, r)), to(p(i + 1, r)), w, col); }
            f.strut(b, to(p(i, 13.0)), to(p(i + 1, 14.6)), 0.07, col);
            f.strut(b, to(p(i, 14.6)), to(p(i + 1, 13.0)), 0.07, col);
        }
        // Girder under the first floor
        for i in 0..12 {
            let a = |i: i32| -11.0 + 22.0 * i as f64 / 12.0;
            f.strut(b, [a(i), 25.2, 10.8], [a(i + 1), 28.0, 11.0], 0.09, col);
            f.strut(b, [a(i + 1), 25.2, 10.8], [a(i), 28.0, 11.0], 0.09, col);
        }
        f.strut(b, [-11.0, 25.2, 10.8], [11.0, 25.2, 10.8], 0.16, col);
    }
    // Over the second floor the legs have come together
    let n = 11;
    for i in 0..n {
        let (y0, y1) = (62.0 + 52.0 * i as f64 / n as f64, 62.0 + 52.0 * (i + 1) as f64 / n as f64);
        let col = paint(0.5 * (y0 + y1));
        for k in 0..4 {
            let f = Face::of(NONE, NONE, k);
            let (a, c) = (half(y0), half(y1));
            f.strut(b, [a, y0, a], [c, y1, c], 0.24, col);
            f.strut(b, [-c, y1, c], [c, y1, c], 0.11, col);
            f.strut(b, [-a, y0, a], [c, y1, c], 0.09, col);
            f.strut(b, [a, y0, a], [-c, y1, c], 0.09, col);
        }
    }
    // Lift shaft
    for (sx, sz) in [(-0.9, -0.9), (0.9, -0.9), (0.9, 0.9), (-0.9, 0.9)] { b.add_strut([sx, 29.0, sz], [sx, 114.0, sz], 0.07, STEEL, 0.0); }
    b.add_box(-0.8, 0.8, 47.0, 49.6, -0.8, 0.8, [0.95, 0.80, 0.5], 0.5);
    // Floors: deck, glazed gallery, roof, railing
    for (y, r, g, h) in [(28.4, 13.4, 9.6, 4.4), (62.0, 7.4, 4.8, 3.8), (112.6, 3.7, 2.6, 3.2)] {
        let col = paint(y);
        b.add_box(-r, r, y, y + 0.5, -r, r, mul(col, 0.9), 0.0);
        b.add_box(-r - 0.12, r + 0.12, y - 0.35, y + 0.62, r - 0.05, r + 0.12, col, 0.0);
        b.add_box(-r - 0.12, r + 0.12, y - 0.35, y + 0.62, -r - 0.12, -r + 0.05, col, 0.0);
        b.add_box(-r - 0.12, -r + 0.05, y - 0.35, y + 0.62, -r, r, col, 0.0);
        b.add_box(r - 0.05, r + 0.12, y - 0.35, y + 0.62, -r, r, col, 0.0);
        let top = y + 0.5;
        b.add_box(-g + 0.1, g - 0.1, top, top + h, -g + 0.1, g - 0.1, [0.16, 0.14, 0.12], 0.0);
        b.add_box(-g - 0.7, g + 0.7, top + h, top + h + 0.35, -g - 0.7, g + 0.7, col, 0.0);
        for k in 0..4 {
            let f = Face::of(NONE, (g - 0.1, g - 0.1), k);
            windows(b, f, (-g + 0.4, g - 0.4), (top + 0.5, top + h - 0.4), top, (g / 1.5) as i32 + 1, SHOP, k as i32 + y as i32);
            let e = Face::of(NONE, (r, r), k);
            let (p, q) = (e.at(-r, -0.05), e.at(r, -0.05));
            rail(b, [p.0, top, p.1], [q.0, top, q.1], col);
            for a in [-r + 0.8, 0.0, r - 0.8] { e.slab(b, (a - 0.14, a + 0.14), (top + 1.05, top + 1.25), (-0.2, 0.1), [1.0, 0.82, 0.46], 1.0); }
        }
    }
    let c = (0.0, 0.0);
    lathe(b, c, &[(116.6, 2.2), (117.6, 1.9), (118.6, 1.1), (119.2, 0.7)], 16, NONE, paint(117.0), 0.0);
    lattice(b, c, (119.0, 128.0), (0.55, 0.32), 7, 0.06, WHITE);
    lathe(b, c, &[(128.0, 0.20), (137.0, 0.09), (137.1, 0.01)], 8, NONE, WHITE, 0.0);
    for y in [121.0, 123.5, 126.0] {
        for a in 0..4 { let (s, k) = (a as f64 * PI * 0.5).sin_cos(); b.add_box(s * 0.75 - 0.16, s * 0.75 + 0.16, y, y + 1.3, k * 0.75 - 0.16, k * 0.75 + 0.16, WHITE, 0.0); }
    }
    aviation(b, 0.0, 137.0, 0.0);
    // Ticket halls between the feet
    for s in [-1.0, 1.0] {
        let x = s * 20.0;
        b.add_box(x - 2.6, x + 2.6, -3.0, 0.3, -4.6, 4.6, PAVED, 0.0);
        b.add_box(x - 2.2, x + 2.2, 0.3, 3.4, -4.0, 4.0, [0.24, 0.20, 0.17], 0.0);
        b.add_box(x - 2.8, x + 2.8, 3.4, 3.7, -4.6, 4.6, paint(1.0), 0.0);
        for k in [1usize, 3] { windows(b, Face::of((x, 0.0), (2.2, 4.0), k), (-3.6, 3.6), (0.9, 3.0), 0.3, 4, SHOP, 11 + k as i32); }
    }
    b.push_light(0.0, 14.0, 0.0, 0.0);
    b.push_light(0.0, 32.0, 0.0, 1.0);
}

fn to(p: (f64, f64, f64)) -> [f64; 3] { [p.0, p.1, p.2] }

pub(crate) fn big_wheel(b: &mut LmBuilder) {
    const N: usize = 28;
    let (hub, r) = (35.5, 28.5);
    let cols = [[0.55, 0.07, 0.06], [0.62, 0.40, 0.05], [0.05, 0.30, 0.17], [0.05, 0.20, 0.44], [0.42, 0.08, 0.30], [0.66, 0.65, 0.62], [0.60, 0.22, 0.04]];
    b.add_box(-18.0, 18.0, -4.5, 0.6, -12.0, 12.0, PAVED, 0.0);
    // Legs of tube, tied together, on concrete feet
    for sz in [-1.0, 1.0] {
        for sx in [-1.0, 1.0] {
            let foot = [sx * 14.0, 0.8, sz * 8.6];
            tube(b, foot, [sx * 0.6, hub, sz * 4.2], 0.62, 14, WHITE, 0.0);
            b.add_box(foot[0] - 1.5, foot[0] + 1.5, 0.5, 1.4, foot[2] - 1.5, foot[2] + 1.5, CONCRETE, 0.0);
            tube(b, [sx * 7.6, 17.0, sz * 6.55], [sx * 7.6, 17.0, -sz * 6.55], 0.20, 8, WHITE, 0.0);
        }
        for t in [0.30, 0.62] { let x = 14.0 - 13.4 * t; let (y, z) = (0.8 + (hub - 0.8) * t, sz * (8.6 - 4.4 * t)); tube(b, [-x, y, z], [x, y, z], 0.24, 10, WHITE, 0.0); }
    }
    // Axle
    tube(b, [0.0, hub, -5.0], [0.0, hub, 5.0], 1.15, 20, STEEL, 0.0);
    for z in [-2.5, 2.5] { tube(b, [0.0, hub, z - 0.25], [0.0, hub, z + 0.25], 2.1, 24, WHITE, 0.0); }
    for s in [-1.0, 1.0] {
        let f = Face { x: 0.0, z: s * 5.0, nx: 0.0, nz: s };
        for k in 0..24 {
            let p = |k: i32, r: f64| { let (a, c) = (k as f64 / 24.0 * TAU).sin_cos(); (r * a, hub + r * c) };
            for (r0, r1, col, e) in [(0.0, 1.25, WHITE, 0.0), (1.25, 1.55, [0.95, 0.35, 0.62], 9.0)] {
                let (p0, p1, q1, q0) = (p(k, r0), p(k + 1, r0), p(k + 1, r1), p(k, r1));
                let q = [p0, p1, q1, q0].map(|v| f.pt(b, v.0, v.1, 0.02));
                let n = f.out(b);
                sheet(b, q, n, col, e);
            }
        }
    }
    // Rims, lattice between them, and thin spokes
    let at = |k: f64, r: f64, z: f64| { let (s, c) = (k / N as f64 * TAU).sin_cos(); [c * r, hub + s * r, z] };
    for k in 0..N {
        let k = k as f64;
        for z in [-2.1, 2.1] {
            for h in [0.0, 0.5] { tube(b, at(k + h, r - 1.0, z), at(k + h + 0.5, r - 1.0, z), 0.17, 7, WHITE, 0.0); }
            tube(b, at(k, r - 1.35, z * 1.08), at(k + 1.0, r - 1.35, z * 1.08), 0.05, 4, [0.35, 0.80, 1.0], 9.0);
            b.add_strut([0.0, hub, z], at(k, r - 1.0, z), 0.045, STEEL, 0.0);
            b.add_strut([0.0, hub, -z], at(k + 0.5, r - 1.0, z), 0.035, STEEL, 0.0);
        }
        for h in [0.0, 0.5] { tube(b, at(k + h, r - 2.6, 0.0), at(k + h + 0.5, r - 2.6, 0.0), 0.13, 6, WHITE, 0.0); }
        for z in [-2.1, 2.1] {
            b.add_strut(at(k, r - 1.0, z), at(k + 0.5, r - 2.6, 0.0), 0.06, WHITE, 0.0);
            b.add_strut(at(k + 1.0, r - 1.0, z), at(k + 0.5, r - 2.6, 0.0), 0.06, WHITE, 0.0);
        }
        tube(b, at(k, r - 1.0, -2.1), at(k, r - 1.0, 2.1), 0.10, 6, WHITE, 0.0);
        // Cabin: a round pod with glass all about it
        let p = at(k, r - 1.0, 0.0);
        let col = cols[k as usize % cols.len()];
        turned(b, [p[0], p[1] - 0.2, 0.0], 0.0, 0.0, |b| {
            let c = (0.0, 0.0);
            lathe(b, c, &[(-2.75, 0.35), (-2.70, 0.95), (-2.45, 1.18), (-1.75, 1.24)], 16, NONE, col, 0.0);
            lathe(b, c, &[(-1.75, 1.21), (-0.75, 1.15)], 16, NONE, [0.10, 0.19, 0.27], 0.12);
            lathe(b, c, &[(-0.75, 1.20), (-0.55, 1.18), (-0.28, 0.80), (-0.18, 0.02)], 16, NONE, mul(WHITE, 0.95), 0.0);
            for i in 0..8 { let (s, c) = ((i as f64 + 0.5) / 8.0 * TAU).sin_cos(); b.add_strut([c * 1.22, -1.78, s * 1.22], [c * 1.17, -0.72, s * 1.17], 0.04, col, 0.0); }
            b.add_strut([0.0, -0.2, 0.0], [0.0, 0.25, 0.0], 0.08, STEEL, 0.0);
            b.add_box(-0.25, 0.25, -0.86, -0.78, -0.25, 0.25, [1.0, 0.85, 0.6], 0.9);
        });
    }
    // Boarding platform with a canopy, a booth and steps
    b.add_box(-9.0, 9.0, 0.6, 3.1, -4.6, 4.6, [0.36, 0.36, 0.35], 0.0);
    for s in [-1.0, 1.0] {
        rail(b, [-9.0, 3.1, s * 4.5], [-2.6, 3.1, s * 4.5], WHITE);
        rail(b, [2.6, 3.1, s * 4.5], [9.0, 3.1, s * 4.5], WHITE);
        let f = Face { x: s * 9.0, z: 0.0, nx: s, nz: 0.0 };
        for i in 0..14 { f.slab(b, (-1.8, 1.8), (-1.0, 3.1 - 0.178 * (i + 1) as f64), (0.32 * i as f64, 0.32 * (i + 1) as f64), CONCRETE, 0.0); }
        for a in [-1.8, 1.8] { let (p, q) = (f.at(a, 0.0), f.at(a, 4.4)); rail(b, [p.0, 3.1, p.1], [q.0, 0.7, q.1], WHITE); }
        b.add_box(s * 7.0 - 1.3, s * 7.0 + 1.3, 3.1, 5.6, -4.2, -1.9, [0.14, 0.16, 0.19], 0.0);
        windows(b, Face { x: s * 7.0, z: -1.9, nx: 0.0, nz: 1.0 }, (-1.1, 1.1), (4.0, 5.3), 3.1, 1, SHOP, 5);
        b.add_box(s * 7.0 - 1.6, s * 7.0 + 1.6, 5.6, 5.8, -4.5, -1.4, cols[3], 0.0);
    }
    b.push_light(0.0, 12.0, 0.0, 4.0);
    b.push_light(0.0, hub, 0.0, 7.0);
}

pub(crate) fn airfield(b: &mut LmBuilder) {
    b.add_box(-28.0, 28.0, -4.5, 0.6, -20.0, 20.0, PAVED, 0.0);
    for x in [-26.8, 26.8] { b.add_box(x - 0.08, x + 0.08, 0.58, 0.62, -19.0, 19.0, SAFETY, 0.0); }
    b.add_box(2.0, 20.0, 0.58, 0.62, 14.9, 15.1, SAFETY, 0.0);
    b.add_box(10.9, 11.1, 0.58, 0.62, 11.5, 19.0, SAFETY, 0.0);
    // Tower: a fluted shaft that opens like a flower under the cab
    let c = (-14.0, 0.0);
    lathe(b, c, &[(0.6, 3.6), (2.0, 3.3), (8.0, 2.75), (18.0, 2.45), (24.0, 2.5), (27.0, 2.9), (29.4, 3.9), (31.2, 5.2)], 64, (16.0, 0.035), [0.54, 0.53, 0.50], 0.0);
    for i in 0..8 { b.add_box(c.0 - 0.35, c.0 + 0.35, 4.0 + 2.9 * i as f64, 5.3 + 2.9 * i as f64, 2.3, 3.02, DARK, 0.0); }
    lathe(b, c, &[(31.2, 5.2), (31.25, 5.7), (31.7, 5.7), (31.7, 4.2)], 32, NONE, WHITE, 0.0);
    rail_ring(b, c, 31.7, 5.55, 24, STEEL);
    // Cab of leaning glass
    lathe(b, c, &[(31.7, 4.15), (32.7, 4.3)], 16, NONE, [0.20, 0.21, 0.22], 0.0);
    for i in 0..16 {
        let p = |i: usize, r: f64, y: f64| { let (s, k) = (i as f64 / 16.0 * TAU).sin_cos(); [c.0 + k * r, y, c.1 + s * r] };
        let q = [p(i, 4.3, 32.7), p(i + 1, 4.3, 32.7), p(i + 1, 5.0, 35.4), p(i, 5.0, 35.4)].map(|v| b.pt(v[0], v[1], v[2]));
        let (s, k) = ((i as f64 + 0.5) / 16.0 * TAU).sin_cos();
        let out = b.right.scale(k).add(b.fwd.scale(s));
        sheet(b, q, out, [0.10, 0.20, 0.27], 0.14);
        b.add_strut(p(i, 4.32, 32.7), p(i, 5.02, 35.4), 0.055, DARK, 0.0);
    }
    lathe(b, c, &[(35.3, 4.9), (35.35, 5.6), (35.8, 5.6), (36.3, 4.4), (36.5, 0.02)], 32, NONE, [0.30, 0.31, 0.32], 0.0);
    lathe(b, c, &[(36.4, 0.9), (37.4, 0.8), (37.5, 0.45), (38.6, 0.4)], 16, NONE, STEEL, 0.0);
    // Turning radar, aerials
    turned(b, [c.0, 38.7, 0.0], 0.7, -0.12, |b| {
        for i in 0..7 { let x = -2.4 + 0.8 * i as f64; b.add_strut([x, 0.0, 0.16 * (x / 1.2).powi(2)], [x, 1.1, 0.16 * (x / 1.2).powi(2) - 0.1], 0.05, RED, 0.0); }
        for y in [0.05, 0.4, 0.75, 1.1] { for i in 0..6 { let x = |i: i32| -2.4 + 0.8 * i as f64; let z = |x: f64| 0.16 * (x / 1.2).powi(2) - 0.09 * y; b.add_strut([x(i), y, z(x(i))], [x(i + 1), y, z(x(i + 1))], 0.045, RED, 0.0); } }
    });
    for (x, z, h) in [(2.8, 1.0, 3.6), (-2.6, 1.8, 2.8), (1.2, -3.0, 4.4), (-1.4, -2.9, 2.2)] { b.add_strut([c.0 + x, 36.0, z], [c.0 + x, 36.0 + h, z], 0.04, WHITE, 0.0); }
    aviation(b, c.0 + 1.2, 40.4, -3.0);
    // Offices at its foot
    b.add_box(-24.0, -6.5, 0.6, 7.4, -15.0, -5.0, [0.50, 0.49, 0.46], 0.0);
    b.add_box(-24.3, -6.2, 7.4, 7.9, -15.3, -4.7, [0.32, 0.33, 0.34], 0.0);
    for (k, w) in [(0usize, 8.3), (1, 4.6), (2, 8.3), (3, 4.6)] {
        let f = Face::of((-15.25, -10.0), (8.75, 5.0), k);
        for y in [0.6, 4.0] { windows(b, f, (-w, w), (y + 0.9, y + 2.8), y, (w * 0.75) as i32, OFFICE, k as i32 + (y * 3.0) as i32); }
    }
    b.add_box(-20.0, -17.4, 7.9, 9.3, -12.5, -9.5, STEEL, BOARDS);
    // Hangar: a barrel of ribbed sheet with great sliding doors, half open
    let (x0, x1, z0, z1) = (-2.0f64, 24.0f64, -11.0, 11.0);
    let m = 0.5 * (x0 + x1);
    let arch = |i: usize, g: f64| { let a = PI * i as f64 / 18.0; (m - (13.0 + g) * a.cos(), 5.2 + (9.4 + g) * a.sin().powf(0.85)) };
    let skin = [0.42, 0.45, 0.46];
    for i in 0..18 {
        let (p, q) = (arch(i, 0.0), arch(i + 1, 0.0));
        let out = b.right.scale(p.0 + q.0 - 2.0 * m).add(b.up.scale(p.1 + q.1 - 8.0));
        let k = [b.pt(p.0, p.1, z0), b.pt(q.0, q.1, z0), b.pt(q.0, q.1, z1), b.pt(p.0, p.1, z1)];
        sheet(b, k, out, if i == 8 || i == 9 { [0.50, 0.55, 0.56] } else { skin }, BOARDS);
        sheet(b, k.map(|v| v.sub(b.up.scale(0.2))), out.neg(), [0.24, 0.25, 0.26], 0.0);
        for (z, s) in [(z0, -1.0), (z1, 1.0)] {
            // Ends over the doors, and the rib round them
            let lift = if s > 0.0 { 9.6 } else { 0.6 };
            let k = [b.pt(p.0, p.1.min(lift), z), b.pt(q.0, q.1.min(lift), z), b.pt(q.0, q.1, z), b.pt(p.0, p.1, z)];
            let n = b.fwd.scale(s);
            sheet(b, k, n, skin, BOARDS);
            sheet(b, k, n.neg(), [0.24, 0.25, 0.26], 0.0);
            b.add_strut([p.0, p.1, z + s * 0.1], [q.0, q.1, z + s * 0.1], 0.22, WHITE, 0.0);
        }
    }
    for x in [x0, x1] { b.add_box(x - 0.15, x + 0.15, 0.6, 5.3, z0, z1, skin, BOARDS); }
    b.add_box(x0, x1, 0.6, 5.2, z0 - 0.1, z0 + 0.1, skin, BOARDS);
    b.add_box(x0, x1, 9.3, 9.9, z1 - 0.1, z1 + 0.7, STEEL, 0.0);
    for (a, c, z) in [(x0, x0 + 4.2, 0.3), (x0 + 2.4, x0 + 6.4, 0.05), (x1 - 4.2, x1, 0.3), (x1 - 6.4, x1 - 2.4, 0.05)] {
        b.add_box(a, c, 0.6, 9.3, z1 + z, z1 + z + 0.18, [0.52, 0.52, 0.50], BOARDS);
        b.add_box(a + 0.5, c - 0.5, 6.6, 7.6, z1 + z + 0.18, z1 + z + 0.2, DARK, 0.0);
    }
    b.add_box(x0 + 0.2, x1 - 0.2, 0.6, 0.66, z0, z1, [0.34, 0.35, 0.35], 0.0);
    for i in 0..4 {
        let z = z0 + 3.5 + 5.0 * i as f64;
        for j in 0..18 { let (p, q) = (arch(j, -0.4), arch(j + 1, -0.4)); b.add_strut([p.0, p.1, z], [q.0, q.1, z], 0.10, STEEL, 0.0); }
        b.add_box(m - 1.0, m + 1.0, 13.0, 13.2, z - 0.3, z + 0.3, LAMP, 0.9);
    }
    // A small aeroplane inside
    let w = WHITE;
    turned(b, [m, 0.6, -1.0], 0.0, 0.0, |b| {
        turned(b, [0.0, 1.75, 0.0], 0.0, PI * 0.5, |b| lathe(b, (0.0, 0.0), &[(-6.0, 0.12), (-4.0, 0.35), (-1.0, 0.72), (1.6, 0.76), (3.0, 0.55), (3.7, 0.40), (4.0, 0.06)], 16, NONE, w, 0.0));
        b.add_box(-6.4, 6.4, 2.42, 2.58, 0.0, 1.6, w, 0.0);
        b.add_box(-1.9, 1.9, 1.9, 1.98, -6.0, -5.0, w, 0.0);
        b.add_box(-0.05, 0.05, 1.9, 3.6, -6.1, -5.0, RED, 0.0);
        b.add_box(-0.74, 0.74, 2.0, 2.4, 0.6, 1.9, [0.10, 0.19, 0.27], 0.12);
        for (x, z) in [(-1.3, 0.2), (1.3, 0.2), (0.0, 3.0)] { tube(b, [x - 0.1, 0.32, z], [x + 0.1, 0.32, z], 0.32, 12, DARK, 0.0); b.add_strut([x, 0.32, z], [x * 0.4, 1.3, z], 0.05, STEEL, 0.0); }
        b.add_box(-1.0, 1.0, 1.70, 1.80, 4.0, 4.06, DARK, 0.0);
    });
    b.push_light(m, 9.0, 14.0, 1.0);
    b.push_light(m, 8.0, 0.0, 1.0);
}

pub(crate) fn telescope(b: &mut LmBuilder) {
    b.add_box(-20.0, 20.0, -4.5, 0.6, -16.0, 16.0, PAVED, 0.0);
    let c = (-4.0, 0.0);
    lathe(b, c, &[(0.6, 6.4), (1.2, 6.4), (1.25, 5.4), (5.2, 5.2), (5.3, 5.7), (5.7, 5.7), (5.75, 4.4)], 32, NONE, [0.52, 0.51, 0.48], 0.0);
    windows(b, Face { x: c.0, z: 5.25, nx: 0.0, nz: 1.0 }, (-1.4, 1.4), (1.6, 3.9), 0.9, 2, OFFICE, 3);
    rail_ring(b, c, 5.7, 5.5, 20, STEEL);
    let (yaw, tip) = (0.6 + luck(1, (b.origin.z * 0.1) as i32) * 1.2, 0.55);
    turned(b, [c.0, 5.7, 0.0], yaw, 0.0, |b| {
        lathe(b, (0.0, 0.0), &[(0.0, 4.2), (0.9, 4.0), (1.0, 3.4), (1.3, 3.4)], 28, NONE, STEEL, 0.0);
        // Fork that carries the dish
        for s in [-1.0, 1.0] {
            b.add_strut([s * 3.2, 1.0, 2.2], [s * 2.6, 10.2, 0.0], 0.30, WHITE, 0.0);
            b.add_strut([s * 3.2, 1.0, -2.2], [s * 2.6, 10.2, 0.0], 0.30, WHITE, 0.0);
            b.add_strut([s * 3.0, 4.2, 1.4], [s * 3.0, 4.2, -1.4], 0.16, WHITE, 0.0);
            b.add_strut([s * 3.2, 1.0, 2.2], [-s * 2.9, 5.6, 1.1], 0.12, WHITE, 0.0);
            tube(b, [s * 2.0, 10.4, 0.0], [s * 3.2, 10.4, 0.0], 0.7, 16, STEEL, 0.0);
        }
        b.add_box(-1.8, 1.8, 1.2, 3.8, -1.4, 1.4, WHITE, 0.0);
        turned(b, [0.0, 10.4, 0.0], 0.0, tip, |b| {
            const R: f64 = 12.0;
            let dish = |r: f64| 2.0 + 4.4 * (r / R).powi(2);
            let rim: Vec<_> = (0..=9).map(|i| { let r = R * i as f64 / 9.0; (dish(r), r.max(0.02)) }).collect();
            // Inside, outside, rim
            for flip in [true, false] {
                let base = b.verts.len();
                let first = b.indices.len();
                lathe(b, (0.0, 0.0), &rim, 48, NONE, if flip { [0.74, 0.74, 0.73] } else { [0.50, 0.51, 0.51] }, 0.0);
                if flip {
                    for v in b.verts[base..].chunks_mut(PROP_VERTEX_STRIDE) { for n in &mut v[3..6] { *n = -*n } }
                    for t in b.indices[first..].chunks_mut(3) { t.swap(1, 2) }
                } else {
                    for v in b.verts[base..].chunks_mut(PROP_VERTEX_STRIDE) { for k in 0..3 { v[k] += v[3 + k] * 0.06 } }
                }
            }
            for k in 0..24 {
                let (s, c) = (k as f64 / 24.0 * TAU).sin_cos();
                let p = |r: f64, d: f64| [c * r, dish(r) - d, s * r];
                b.add_strut(p(2.0, 1.9), p(R - 0.2, 0.25), 0.06, WHITE, 0.0);
                b.add_strut(p(7.0, 1.15), p(7.0, 0.1), 0.05, WHITE, 0.0);
                b.add_strut(p(4.5, 1.55), p(7.0, 0.1), 0.05, WHITE, 0.0);
                b.add_strut(p(7.0, 1.15), p(9.6, 0.1), 0.05, WHITE, 0.0);
                let (s2, c2) = ((k + 1) as f64 / 24.0 * TAU).sin_cos();
                for (r, d, w) in [(R, 0.0, 0.09), (7.0, 1.15, 0.06), (3.6, 1.7, 0.08)] { b.add_strut([c * r, dish(r) - d, s * r], [c2 * r, dish(r) - d, s2 * r], w, WHITE, 0.0); }
            }
            lathe(b, (0.0, 0.0), &[(-0.6, 1.9), (0.6, 2.2), (2.1, 2.0)], 20, NONE, WHITE, 0.0);
            // Legs to the receiver
            for k in 0..4 {
                let (s, c) = ((k as f64 + 0.5) / 4.0 * TAU).sin_cos();
                b.add_strut([c * 7.4, dish(7.4), s * 7.4], [c * 0.5, 12.6, s * 0.5], 0.11, WHITE, 0.0);
            }
            lathe(b, (0.0, 0.0), &[(12.0, 0.3), (12.2, 0.95), (12.9, 0.95), (13.1, 0.6), (13.8, 0.55), (13.9, 0.02)], 16, NONE, [0.60, 0.60, 0.58], 0.0);
            lathe(b, (0.0, 0.0), &[(2.0, 0.8), (3.6, 0.5), (4.2, 0.55), (4.25, 0.02)], 14, NONE, [0.60, 0.60, 0.58], 0.0);
            // Balance weights
            for s in [-1.0, 1.0] { b.add_strut([s * 1.6, 0.0, 0.0], [s * 1.6, -3.4, 0.0], 0.2, WHITE, 0.0); }
            b.add_box(-2.0, 2.0, -4.3, -3.0, -0.7, 0.7, STEEL, 0.0);
        });
    });
    // Observatory with its slit
    let d = (12.0, 4.0);
    lathe(b, d, &[(0.6, 5.2), (5.8, 5.2), (5.9, 5.6), (6.5, 5.6), (6.55, 5.3)], 32, NONE, [0.56, 0.55, 0.52], 0.0);
    let half: Vec<_> = (0..=9).map(|i| { let a = PI * 0.5 * i as f64 / 9.0; (6.5 + 5.4 * a.sin(), (5.4 * a.cos()).max(0.02)) }).collect();
    lathe(b, d, &half, 36, NONE, [0.70, 0.70, 0.68], 0.0);
    for i in 0..9 {
        let p = |i: usize, x: f64, g: f64| { let a = 0.05 + (PI * 0.5 + 0.2) * i as f64 / 9.0; [d.0 + x, 6.5 + (5.4 + g) * a.sin(), d.1 + (5.4 + g) * a.cos()] };
        let q = [p(i, -0.85, 0.06), p(i, 0.85, 0.06), p(i + 1, 0.85, 0.06), p(i + 1, -0.85, 0.06)].map(|v| b.pt(v[0], v[1], v[2]));
        let out = b.up.add(b.fwd);
        sheet(b, q, out, DARK, 0.0);
        for x in [-0.95, 0.95] { b.add_strut(p(i, x, 0.10), p(i + 1, x, 0.10), 0.12, WHITE, 0.0); }
    }
    let f = Face { x: d.0, z: d.1 + 5.15, nx: 0.0, nz: 1.0 };
    f.slab(b, (-0.8, 0.8), (0.6, 2.9), (0.0, 0.12), [0.14, 0.18, 0.22], 0.0);
    f.slab(b, (-1.2, 1.2), (3.0, 3.15), (0.0, 1.2), STEEL, 0.0);
    // Control house
    b.add_box(6.0, 17.0, 0.6, 4.2, -13.0, -6.5, [0.44, 0.23, 0.16], BRICK);
    b.add_box(5.6, 17.4, 4.2, 4.6, -13.4, -6.1, STEEL, 0.0);
    windows(b, Face { x: 11.5, z: -6.5, nx: 0.0, nz: 1.0 }, (-4.8, 1.8), (1.5, 3.5), 0.7, 4, OFFICE, 8);
    Face { x: 11.5, z: -6.5, nx: 0.0, nz: 1.0 }.slab(b, (3.0, 4.2), (0.6, 2.9), (0.0, 0.1), [0.14, 0.18, 0.22], 0.0);
    b.push_light(4.0, 10.0, 8.0, 1.0);
}

pub(crate) fn power_station(b: &mut LmBuilder, seed: f64) {
    b.add_box(-34.0, 34.0, -4.5, 0.6, -24.0, 24.0, PAVED, 0.0);
    // Boiler house, turbine hall and bunkers between them
    let (clad, band) = ([0.40, 0.42, 0.43], [0.10, 0.20, 0.30]);
    b.add_box(-28.0, -12.0, 0.6, 21.0, -15.0, 3.0, clad, BOARDS);
    b.add_box(-28.3, -11.7, 21.0, 21.6, -15.3, 3.3, band, 0.0);
    b.add_box(-28.06, -11.94, 15.0, 17.2, -15.06, 3.06, band, 0.0);
    shed(b, (-3.5, -6.0), (8.5, 9.0), (0.6, 12.0), 2.0, [0.46, 0.46, 0.44], [0.33, 0.34, 0.35]);
    for (f, w) in [(Face::of((-20.0, -6.0), (8.0, 9.0), 0), 7.0), (Face::of((-20.0, -6.0), (8.0, 9.0), 3), 8.0), (Face::of((-20.0, -6.0), (8.0, 9.0), 2), 7.0)] {
        for y in [4.6, 10.6] { windows(b, f, (-w, w), (y, y + 1.9), y - 1.0, 6, OFFICE, y as i32); }
    }
    let hall = Face::of((-3.5, -6.0), (8.5, 9.0), 0);
    windows(b, hall, (-7.4, 7.4), (7.2, 10.4), 5.6, 6, OFFICE, 4);
    hall.slab(b, (-2.2, 2.2), (0.6, 5.0), (0.0, 0.14), [0.20, 0.27, 0.30], BOARDS);
    let hall = Face::of((-3.5, -6.0), (8.5, 9.0), 1);
    windows(b, hall, (-8.0, 8.0), (7.2, 10.4), 5.6, 6, OFFICE, 6);
    for i in 0..4 {
        lathe(b, (-3.5, -12.0 + 4.0 * i as f64), &[(13.6, 0.9), (14.8, 0.9), (14.9, 1.2), (15.3, 1.1), (15.5, 0.02)], 14, NONE, STEEL, 0.0);
        b.add_box(-26.0 + 3.6 * i as f64, -24.0 + 3.6 * i as f64, 21.6, 23.2, -9.0, -5.0, STEEL, BOARDS);
    }
    // Outside stair of the boiler house
    for i in 0..6 {
        let (y0, y1) = (0.6 + 3.4 * i as f64, 4.0 + 3.4 * i as f64);
        let (a, c) = if i % 2 == 0 { (-13.0, -5.5) } else { (-5.5, -13.0) };
        b.add_strut([-28.8, y0, a], [-28.8, y1, c], 0.12, SAFETY, 0.0);
        rail(b, [-29.3, y0, a], [-29.3, y1, c], SAFETY);
        b.add_box(-29.4, -28.0, y1 - 0.1, y1, c - 0.9, c + 0.9, STEEL, 0.0);
    }
    // Chimneys
    for (x, h) in [(-18.0, 66.0 + seed * 8.0), (-2.0, 56.0 + seed * 6.0)] {
        let c = (x, 15.0);
        let r = |y: f64| 1.55 + 1.75 * (1.0 - y / h).powf(1.6);
        lathe(b, c, &[(0.6, 4.0), (3.4, 4.0), (3.5, r(3.5))], 28, NONE, CONCRETE, 0.0);
        let n = 9;
        for i in 0..n {
            let (y0, y1) = (3.5 + (h - 3.5) * i as f64 / n as f64, 3.5 + (h - 3.5) * (i + 1) as f64 / n as f64);
            let col = if i < 4 { CONCRETE } else if i % 2 == 0 { RED } else { WHITE };
            lathe(b, c, &[(y0, r(y0)), (y1, r(y1))], 28, NONE, col, 0.0);
        }
        lathe(b, c, &[(h - 0.2, 1.75), (h + 0.3, 1.75), (h + 0.3, 1.2), (h - 2.0, 1.15)], 28, NONE, DARK, 0.0);
        for y in [h * 0.52, h * 0.78, h - 2.5] {
            let q = r(y);
            lathe(b, c, &[(y - 0.15, q), (y - 0.1, q + 1.1), (y, q + 1.1), (y, q)], 24, NONE, STEEL, 0.0);
            rail_ring(b, c, y, q + 1.05, 14, STEEL);
            for s in [-1.0, 1.0] { aviation(b, x + s * (q + 0.9), y + 0.2, 15.0); }
        }
        // Ladder in its cage
        for s in [-0.25, 0.25] { b.add_strut([x + s, 3.0, 15.0 - r(3.0) - 0.2], [x + s, h, 15.0 - r(h) - 0.2], 0.035, STEEL, 0.0); }
        // Flue, with an expansion joint
        b.add_box(x - 1.5, x + 1.5, 6.6, 10.2, 3.0, 13.2, [0.36, 0.36, 0.35], 0.0);
        for z in [5.0, 7.5, 10.0] { b.add_box(x - 1.65, x + 1.65, 6.45, 10.35, z, z + 0.3, STEEL, 0.0); }
        for z in [4.4, 11.0] { b.add_box(x - 1.3, x - 1.0, 0.6, 6.6, z, z + 0.3, STEEL, 0.0); b.add_box(x + 1.0, x + 1.3, 0.6, 6.6, z, z + 0.3, STEEL, 0.0); }
        b.push_light(x, h * 0.45, 10.0, 1.0);
    }
    // Cooling tower on slanting legs, open at the top
    let c = (20.0, -2.0);
    let r = |t: f64| 7.6 + 5.6 * ((t - 0.74) / 0.74).powi(2);
    let rings: Vec<_> = (0..=14).map(|i| { let t = i as f64 / 14.0; (4.2 + 38.4 * t, r(t)) }).collect();
    lathe(b, c, &rings, 96, (48.0, 0.004), [0.48, 0.47, 0.44], 0.0);
    let base = b.verts.len();
    let first = b.indices.len();
    lathe(b, c, &rings.iter().map(|p| (p.0, p.1 - 0.35)).collect::<Vec<_>>(), 40, NONE, [0.24, 0.24, 0.23], 0.0);
    for v in b.verts[base..].chunks_mut(PROP_VERTEX_STRIDE) { for n in &mut v[3..6] { *n = -*n } }
    for t in b.indices[first..].chunks_mut(3) { t.swap(1, 2) }
    lathe(b, c, &[(42.2, r(1.0)), (42.3, r(1.0) + 0.35), (42.8, r(1.0) + 0.35), (42.8, r(1.0) - 0.4)], 40, NONE, CONCRETE, 0.0);
    lathe(b, c, &[(3.9, r(0.0) - 0.4), (3.9, r(0.0) + 0.2), (4.5, r(0.0) + 0.2)], 40, NONE, CONCRETE, 0.0);
    for i in 0..32 {
        let p = |k: f64, r: f64, y: f64| { let (s, q) = (k / 32.0 * TAU).sin_cos(); [c.0 + q * r, y, c.1 + s * r] };
        for e in [-0.5, 0.5] { b.add_strut(p(i as f64, r(0.0) + 0.7, 0.6), p(i as f64 + e, r(0.0) - 0.05, 4.0), 0.17, CONCRETE, 0.0); }
    }
    lathe(b, c, &[(0.5, r(0.0) + 1.5), (1.3, r(0.0) + 1.5), (1.3, r(0.0) + 1.1), (0.9, r(0.0) + 1.1), (0.88, 0.02)], 40, NONE, [0.20, 0.24, 0.24], 0.0);
    // Switch yard
    for i in 0..3 {
        let x = 10.0 + 7.5 * i as f64;
        b.add_box(x - 1.6, x + 1.6, 0.6, 3.6, 17.0, 20.0, [0.30, 0.35, 0.33], 0.0);
        for j in 0..7 { b.add_box(x - 1.5 + 0.45 * j as f64, x - 1.35 + 0.45 * j as f64, 0.9, 3.3, 20.0, 20.7, [0.26, 0.31, 0.29], 0.0); }
        for j in 0..3 { lathe(b, (x - 1.0 + j as f64, 18.0), &[(3.6, 0.16), (3.8, 0.26), (3.95, 0.12), (4.1, 0.24), (4.25, 0.11), (4.4, 0.22), (4.55, 0.10), (5.2, 0.05)], 8, NONE, [0.30, 0.13, 0.08], 0.0); }
        lattice(b, (x - 3.6, 21.6), (0.6, 10.0), (0.6, 0.3), 5, 0.06, STEEL);
    }
    lattice(b, (28.9, 21.6), (0.6, 10.0), (0.6, 0.3), 5, 0.06, STEEL);
    for z in [21.2, 22.0] { b.add_strut([6.0, 10.0, z], [29.0, 10.0, z], 0.09, STEEL, 0.0); }
    for i in 0..9 { let x = 8.0 + 2.5 * i as f64; b.add_strut([x, 10.0, 21.6], [x, 8.6, 21.6], 0.09, [0.30, 0.13, 0.08], 0.0); }
    for z in [20.9, 21.6, 22.3] { b.add_ribbon([6.0, 8.5, z], [29.0, 8.5, z], 0.025, DARK); }
    // Conveyor up to the bunkers
    b.add_strut([-32.0, 3.0, 20.0], [-24.0, 20.0, 1.0], 1.0, [0.38, 0.40, 0.40], BOARDS);
    for t in [0.3, 0.6] { let p = [-32.0 + 8.0 * t, 3.0 + 17.0 * t, 20.0 - 19.0 * t]; for s in [-1.2, 1.2] { b.add_strut([p[0] + s, 0.6, p[2]], [p[0], p[1] - 0.8, p[2]], 0.14, STEEL, 0.0); } }
    b.push_light(0.0, 14.0, -18.0, 0.0);
}

/// Oil tank of courses of plate, half a metre above `y = 0`; every other one has a floating roof.
pub(crate) fn tank(b: &mut LmBuilder, c: (f64, f64), r: f64, h: f64, i: usize, col: Rgb) {
    let (x, z) = c;
    lathe(b, c, &[(0.4, r + 0.5), (0.7, r + 0.5), (0.72, r)], 40, NONE, CONCRETE, 0.0);
    // Courses of plate
    for j in 0..5 {
        let (y0, y1) = (0.7 + h * j as f64 / 5.0, 0.7 + h * (j + 1) as f64 / 5.0);
        lathe(b, c, &[(y0, r), (y1 - 0.06, r), (y1 - 0.04, r + 0.03), (y1, r + 0.03)], 40, NONE, mul(col, 0.97 + 0.03 * (j % 2) as f32), 0.0);
    }
    let top = 0.7 + h;
    if i % 2 == 0 {
        lathe(b, c, &[(top, r + 0.05), (top + 0.12, r + 0.12), (top + 0.9, r * 0.5), (top + 1.2, 0.02)], 40, NONE, col, 0.0);
        rail_ring(b, c, top + 0.1, r, 32, STEEL);
        for k in 0..3 { let (s, q) = (k as f64 * 2.1).sin_cos(); lathe(b, (x + q * r * 0.6, z + s * r * 0.6), &[(top + 0.5, 0.22), (top + 1.6, 0.22), (top + 1.65, 0.4), (top + 1.9, 0.02)], 10, NONE, STEEL, 0.0); }
    } else {
        // Roof that floats on the oil
        lathe(b, c, &[(top, r), (top + 0.05, r + 0.25), (top + 0.05, r - 0.1), (top - 2.4, r - 0.1), (top - 2.4, r - 0.8), (top - 2.7, r - 0.9), (top - 2.6, 0.02)], 40, NONE, col, 0.0);
        rail_ring(b, c, top, r + 0.15, 32, STEEL);
        b.add_strut([x + r, top, z], [x + r * 0.15, top - 2.4, z], 0.16, SAFETY, 0.0);
    }
    lathe(b, c, &[(top - 1.1, r + 0.05), (top - 1.05, r + 0.6), (top - 1.0, r + 0.05)], 40, NONE, STEEL, 0.0);
    winding(b, c, r + 0.08, (0.7, top), (0.4 + i as f64, 0.4 + i as f64 + (h * 1.15 / r)), SAFETY);
    tube(b, [x + r * 0.7, 1.3, z], [x + r + 2.0, 1.3, z], 0.28, 10, STEEL, 0.0);
    tube(b, [x + r + 0.7, 1.3, z - 0.02], [x + r + 0.95, 1.3, z - 0.02], 0.55, 12, RED, 0.0);
}

/// Column of a refinery with its platforms, down pipe and ladder.
pub(crate) fn column(b: &mut LmBuilder, c: (f64, f64), r: f64, h: f64) {
    let (x, z) = c;
    let skin = [0.62, 0.63, 0.62];
    lathe(b, c, &[(0.5, r * 1.25), (2.2, r), (h * 0.62, r), (h * 0.65, r * 0.82), (h - r, r * 0.82), (h - r * 0.4, r * 0.66), (h, 0.02)], 22, NONE, skin, 0.0);
    for j in 1..5 {
        let y = h * (0.2 * j as f64 + 0.05);
        let q = if y > h * 0.62 { r * 0.82 } else { r };
        lathe(b, c, &[(y - 0.12, q), (y - 0.1, q + 0.95), (y, q + 0.95), (y, q)], 18, NONE, STEEL, 0.0);
        rail_ring(b, c, y, q + 0.9, 12, SAFETY);
        b.add_box(x + q + 0.75, x + q + 0.95, y + 1.1, y + 1.35, z - 0.1, z + 0.1, LAMP, 1.0);
    }
    run(b, &[[x, h - 0.2, z], [x, h + 0.8, z], [x + r + 0.6, h + 0.8, z + 0.6], [x + r + 0.6, 6.6, z + 0.6]], 0.17, 8, skin);
    for s in [-0.2, 0.2] { b.add_strut([x + s, 1.0, z - r - 0.15], [x + s, h - 1.0, z - r - 0.05], 0.03, SAFETY, 0.0); }
}

/// Two furnaces side by side between `x` and `z`, each a cased box on legs with a stack.
pub(crate) fn furnaces(b: &mut LmBuilder, x: (f64, f64), z: (f64, f64)) {
    let case: Rgb = [0.47, 0.46, 0.43];
    let w = (x.1 - x.0) * 0.5;
    let (z0, z1) = (z.0 + 1.6, z.1 - 1.6);
    b.add_box(x.0, x.1, 0.0, 0.25, z.0, z.1, CONCRETE, 0.0);
    for i in 0..2 {
        let (x0, x1) = (x.0 + w * i as f64 + 0.9, x.0 + w * (i + 1) as f64 - 0.9);
        let c = 0.5 * (x0 + x1);
        // Legs, floor with its burners
        for u in [x0 + 0.2, c, x1 - 0.2] { for v in [z0 + 0.2, 0.5 * (z0 + z1), z1 - 0.2] { b.add_box(u - 0.18, u + 0.18, 0.25, 2.6, v - 0.18, v + 0.18, STEEL, 0.0); } }
        for k in 0..8 {
            let v = z0 + 0.9 + (z1 - z0 - 1.8) * k as f64 / 7.0;
            for u in [c - 1.6, c + 1.6] { lathe(b, (u, v), &[(1.7, 0.16), (1.9, 0.30), (2.6, 0.30)], 10, NONE, DARK, 0.0); tube(b, [u, 1.75, v], [c, 1.5, v], 0.05, 6, SAFETY, 0.0); }
        }
        tube(b, [c, 1.5, z0 - 1.0], [c, 1.5, z1], 0.16, 10, SAFETY, 0.0);
        // Casing with its stiffeners, shoulders, the part with the coils
        b.add_box(x0, x1, 2.6, 8.4, z0, z1, case, 0.0);
        let n = 9;
        for k in 0..=n { let v = z0 + (z1 - z0) * k as f64 / n as f64; for s in [x0 - 0.12, x1] { b.add_box(s, s + 0.12, 2.6, 8.4, v - 0.07, v + 0.07, STEEL, 0.0); } }
        for k in 0..=5 { let u = x0 + (x1 - x0) * k as f64 / 5.0; for s in [z0 - 0.12, z1] { b.add_box(u - 0.07, u + 0.07, 2.6, 8.4, s, s + 0.12, STEEL, 0.0); } }
        for y in [2.6, 5.4, 8.3] { b.add_box(x0 - 0.14, x1 + 0.14, y, y + 0.16, z0 - 0.14, z1 + 0.14, STEEL, 0.0); }
        // Peepholes glow
        for k in 0..5 { let v = z0 + (z1 - z0) * (k as f64 + 0.5) / 5.0; for s in [x0 - 0.06, x1 + 0.02] { b.add_box(s, s + 0.04, 4.0, 4.3, v - 0.13, v + 0.13, [1.0, 0.45, 0.12], 0.85); } }
        let (a0, a1, d0, d1) = (c - 1.7, c + 1.7, z0 + 1.4, z1 - 1.4);
        let low = [[x0, z0], [x1, z0], [x1, z1], [x0, z1]];
        let high = [[a0, d0], [a1, d0], [a1, d1], [a0, d1]];
        for k in 0..4 {
            let m = (k + 1) % 4;
            let q = [b.pt(low[k][0], 8.45, low[k][1]), b.pt(low[m][0], 8.45, low[m][1]), b.pt(high[m][0], 10.0, high[m][1]), b.pt(high[k][0], 10.0, high[k][1])];
            let o = [[0.0, -1.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]][k];
            let out = b.right.scale(o[0]).add(b.fwd.scale(o[1])).add(b.up.scale(0.8)).normalize();
            sheet(b, q, out, case, 0.0);
        }
        b.add_box(a0, a1, 9.95, 13.4, d0, d1, mul(case, 0.92), 0.0);
        for j in 0..5 { let y = 10.4 + 0.62 * j as f64; for s in [d0, d1] { tube(b, [a0 + 0.3, y, s], [a1 - 0.3, y, s], 0.12, 8, STEEL, 0.0); } }
        let mid = 0.5 * (d0 + d1);
        lathe(b, (c, mid), &[(13.4, 1.65), (14.6, 1.05), (31.0, 0.92), (31.0, 1.02), (31.3, 1.02), (31.3, 0.8), (30.0, 0.78)], 20, NONE, mul(case, 0.95), 0.0);
        for y in [18.0, 23.5, 29.0] { lathe(b, (c, mid), &[(y, 0.95), (y + 0.02, 1.12), (y + 0.16, 1.12), (y + 0.18, 0.95)], 20, NONE, STEEL, 0.0); }
        // Gallery round the shoulder with a ladder
        let (g0, g1, h0, h1) = (x0 - 0.9, x1 + 0.9, z0 - 0.9, z1 + 0.9);
        for (p, q) in [((g0, h0), (g1, h0)), ((g1, h0), (g1, h1)), ((g1, h1), (g0, h1)), ((g0, h1), (g0, h0))] { rail(b, [p.0, 8.4, p.1], [q.0, 8.4, q.1], SAFETY); }
        for (u0, u1, v0, v1) in [(g0, g1, h0, z0), (g0, g1, z1, h1), (g0, x0, z0, z1), (x1, g1, z0, z1)] { b.add_box(u0, u1, 8.32, 8.4, v0, v1, STEEL, 0.0); }
        for s in [-0.22, 0.22] { b.add_strut([c + s, 0.25, h0 - 0.05], [c + s, 9.4, h0 - 0.05], 0.03, SAFETY, 0.0); }
        for j in 0..27 { let y = 0.5 + 0.3 * j as f64; b.add_strut([c - 0.22, y, h0 - 0.05], [c + 0.22, y, h0 - 0.05], 0.02, SAFETY, 0.0); }
        b.add_box(c - 0.12, c + 0.12, 9.6, 9.8, h0 - 0.05, h0 + 0.12, LAMP, 1.0);
    }
}

/// Bridge of pipes along `x`, three levels of them between `x`, its feet at `z`.
pub(crate) fn pipe_bridge(b: &mut LmBuilder, x: (f64, f64), z: (f64, f64), feet: &[f64], h: f64) {
    for &u in feet {
        for w in [z.0, z.1] {
            b.add_box(u - 0.16, u + 0.16, 0.0, h + 2.2, w - 0.16, w + 0.16, STEEL, 0.0);
            for s in [-1.0, 1.0] { b.add_box(u + s * 0.15 - 0.03, u + s * 0.15 + 0.03, 0.0, h + 2.2, w - 0.22, w + 0.22, STEEL, 0.0); }
            lathe(b, (u, w), &[(0.0, 0.55), (0.3, 0.55), (0.32, 0.02)], 8, NONE, CONCRETE, 0.0);
        }
        for y in [h, h + 1.9] { b.add_box(u - 0.14, u + 0.14, y - 0.28, y, z.0 - 0.4, z.1 + 0.4, STEEL, 0.0); }
        b.add_strut([u, 0.4, z.0], [u, h - 0.3, z.1], 0.06, STEEL, 0.0);
        b.add_strut([u, 0.4, z.1], [u, h - 0.3, z.0], 0.06, STEEL, 0.0);
    }
    for w in feet.windows(2) {
        for (v, s) in [(z.0, 0.0), (z.1, 1.0)] {
            let m = 0.5 * (w[0] + w[1]);
            for y in [h - 0.14, h + 1.76] { b.add_strut([w[0], y, v], [w[1], y, v], 0.09, STEEL, 0.0); }
            let (p, q) = (if s > 0.0 { w[0] } else { w[1] }, if s > 0.0 { w[1] } else { w[0] });
            b.add_strut([p, h, v], [m, h + 1.7, v], 0.05, STEEL, 0.0);
            b.add_strut([m, h + 1.7, v], [q, h, v], 0.05, STEEL, 0.0);
        }
    }
    let wide = z.1 - z.0;
    let cols = [[0.55, 0.56, 0.56], [0.50, 0.42, 0.08], [0.60, 0.60, 0.58], [0.10, 0.25, 0.32], [0.42, 0.12, 0.08]];
    for (y, n) in [(h, 7), (h + 1.9, 5)] {
        for k in 0..n {
            let r = 0.15 + 0.16 * luck(k, n);
            let v = z.0 + 0.5 + (wide - 1.0) * k as f64 / (n - 1) as f64;
            tube(b, [x.0, y + r, v], [x.1, y + r, v], r, 10, cols[(k as usize * 3 + n as usize) % 5], 0.0);
            // Flanges and, now and then, a valve with its wheel
            for j in 0..((x.1 - x.0) / 12.0) as i32 {
                let u = x.0 + 6.0 + 12.0 * j as f64 + 3.0 * luck(k, j);
                tube(b, [u - 0.06, y + r, v], [u + 0.06, y + r, v], r + 0.10, 10, STEEL, 0.0);
                if luck(k + 9, j) < 0.35 {
                    tube(b, [u + 0.4, y + r, v], [u + 0.4, y + 2.0 * r + 0.45, v], 0.05, 6, STEEL, 0.0);
                    lathe(b, (u + 0.4, v), &[(y + 2.0 * r + 0.42, 0.24), (y + 2.0 * r + 0.47, 0.24), (y + 2.0 * r + 0.48, 0.17)], 10, NONE, RED, 0.0);
                }
            }
        }
    }
}

pub(crate) fn refinery(b: &mut LmBuilder) {
    b.add_box(-34.0, 34.0, -4.5, 0.5, -26.0, 26.0, PAVED, 0.0);
    // Tanks in their dykes
    for (i, (x, z, r, h)) in [(-20.0, -12.0, 9.2, 13.0), (-20.0, 11.0, 8.6, 12.0), (2.0, -13.0, 8.4, 12.5), (2.0, 11.5, 7.6, 11.2)].into_iter().enumerate() {
        let c = (x, z);
        let col = if i == 2 { [0.50, 0.53, 0.50] } else { [0.64, 0.64, 0.61] };
        tank(b, c, r, h, i, col);
    }
    b.add_box(-32.0, 11.6, 0.5, 1.5, -24.2, -23.9, CONCRETE, 0.0);
    b.add_box(-32.0, 11.6, 0.5, 1.5, 23.9, 24.2, CONCRETE, 0.0);
    b.add_box(-32.2, -31.9, 0.5, 1.5, -24.0, 24.0, CONCRETE, 0.0);
    // Balls for gas
    for (x, z, r) in [(22.0, -12.0, 6.0), (22.0, 4.0, 6.0), (22.0, 18.2, 5.2)] {
        let cy = 0.5 + r + 2.8;
        let ball: Vec<_> = (0..=14).map(|i| { let a = PI * (i as f64 / 14.0 - 0.5); (cy + r * a.sin(), (r * a.cos()).max(0.02)) }).collect();
        lathe(b, (x, z), &ball, 32, NONE, [0.70, 0.70, 0.67], 0.0);
        lathe(b, (x, z), &[(cy - 0.12, r), (cy - 0.1, r + 0.10), (cy + 0.1, r + 0.10), (cy + 0.12, r)], 32, NONE, STEEL, 0.0);
        let leg = |k: f64| { let (s, c) = (k / 10.0 * TAU).sin_cos(); (x + c * r * 0.99, z + s * r * 0.99) };
        for k in 0..10 {
            let (p, q) = (leg(k as f64), leg(k as f64 + 1.0));
            tube(b, [p.0, 0.5, p.1], [p.0, cy, p.1], 0.26, 10, [0.62, 0.62, 0.60], 0.0);
            b.add_strut([p.0, 0.9, p.1], [q.0, cy - 1.6, q.1], 0.045, STEEL, 0.0);
            b.add_strut([q.0, 0.9, q.1], [p.0, cy - 1.6, p.1], 0.045, STEEL, 0.0);
        }
        winding(b, (x, z), r + 0.25, (0.5, cy + 0.2), (2.2, 2.2 + 1.9), SAFETY);
        lathe(b, (x, z), &[(cy + r * 0.955, r * 0.30), (cy + r * 0.955 + 0.1, r * 0.34), (cy + r * 0.955 + 0.12, 0.02)], 16, NONE, STEEL, 0.0);
        rail_ring(b, (x, z), cy + r * 0.955 + 0.1, r * 0.32, 10, SAFETY);
        lathe(b, (x, z), &[(cy + r, 0.25), (cy + r + 1.2, 0.22), (cy + r + 1.25, 0.02)], 10, NONE, STEEL, 0.0);
    }
    // Pipe rack
    for i in 0..9 {
        let x = -28.0 + 5.6 * i as f64;
        if (x + 5.0).abs() < 5.0 { continue }
        for z in [-1.7, 1.7] { b.add_box(x - 0.16, x + 0.16, 0.5, 7.2, z - 0.16, z + 0.16, STEEL, 0.0); }
        for y in [4.4, 6.6] { b.add_box(x - 0.14, x + 0.14, y, y + 0.28, -2.1, 2.1, STEEL, 0.0); }
    }
    for (y, z, r, col) in [(4.95, -1.4, 0.26, [0.55, 0.56, 0.56]), (4.95, -0.7, 0.20, [0.50, 0.42, 0.08]), (4.90, -0.1, 0.20, [0.55, 0.56, 0.56]), (5.0, 0.7, 0.32, [0.60, 0.60, 0.58]), (4.9, 1.5, 0.18, [0.10, 0.25, 0.32]), (7.15, -1.1, 0.30, [0.60, 0.60, 0.58]), (7.05, -0.2, 0.18, [0.42, 0.12, 0.08]), (7.15, 0.7, 0.30, [0.52, 0.53, 0.53]), (7.05, 1.5, 0.18, [0.55, 0.56, 0.56])] {
        tube(b, [-29.0, y, z], [16.0, y, z], r, 10, col, 0.0);
    }
    // Columns with their platforms and down pipes
    for (x, z, r, h) in [(-8.5, 0.0, 1.5, 33.0), (-5.0, 0.2, 1.1, 27.0), (-2.0, -0.1, 0.9, 19.0)] {
        column(b, (x, z), r, h);
    }
    // Furnace and drums
    b.add_box(9.8, 14.4, 1.8, 8.0, 5.0, 10.0, [0.40, 0.38, 0.35], 0.0);
    for (x, z) in [(10.0, 5.2), (14.2, 5.2), (14.2, 9.8), (10.0, 9.8)] { b.add_box(x - 0.2, x + 0.2, 0.5, 8.4, z - 0.2, z + 0.2, STEEL, 0.0); }
    lathe(b, (12.1, 7.5), &[(8.0, 2.4), (10.4, 0.9), (22.0, 0.75), (22.0, 0.6)], 18, NONE, [0.46, 0.45, 0.43], 0.0);
    for z in [-6.2, -3.9] {
        turned(b, [12.4, 2.6, z], 0.0, 0.0, |b| {
            tube(b, [-2.8, 0.0, 0.0], [2.8, 0.0, 0.0], 0.95, 18, [0.62, 0.63, 0.62], 0.0);
            for s in [-1.0, 1.0] { for (d, r) in [(0.25, 0.86), (0.5, 0.62), (0.64, 0.30)] { tube(b, [s * 2.8, 0.0, 0.0], [s * (2.8 + d), 0.0, 0.0], r, 16, [0.62, 0.63, 0.62], 0.0); } b.add_box(s * 1.8 - 0.2, s * 1.8 + 0.2, -2.1, -0.8, -0.7, 0.7, CONCRETE, 0.0); }
        });
    }
    // Flare
    lattice(b, (13.0, -22.0), (0.5, 40.0), (2.0, 0.55), 14, 0.08, WHITE);
    lathe(b, (13.0, -22.0), &[(0.5, 0.42), (45.0, 0.36), (45.2, 0.55), (46.6, 0.55), (46.6, 0.4)], 14, NONE, STEEL, 0.0);
    lathe(b, (13.0, -22.0), &[(46.5, 0.45), (47.3, 0.85), (48.4, 0.70), (49.8, 0.30), (50.8, 0.02)], 12, NONE, [1.0, 0.50, 0.12], 9.0);
    aviation(b, 13.6, 40.0, -22.0);
    b.push_light(13.0, 45.0, -22.0, 0.0);
    b.push_light(-6.0, 16.0, 0.0, 1.0);
}

pub(crate) fn turbines(b: &mut LmBuilder, seed: f64) {
    let white = [0.74, 0.74, 0.73];
    for (i, (x, z, h)) in [(0.0, 0.0, 62.0), (42.0, -18.0, 56.0)].into_iter().enumerate() {
        let c = (x, z);
        lathe(b, c, &[(-5.0, 4.6), (0.5, 4.4), (0.9, 3.0), (1.0, 2.2)], 28, NONE, CONCRETE, 0.0);
        lathe(b, c, &[(1.0, 2.05), (1.3, 1.95), (h * 0.5, 1.5), (h - 1.2, 1.05)], 28, NONE, white, 0.0);
        for t in [0.33, 0.66] { let (y, r) = (h * t, 1.95 - 0.9 * t); lathe(b, c, &[(y - 0.05, r + 0.0), (y, r + 0.05), (y + 0.05, r)], 28, NONE, mul(white, 0.8), 0.0); }
        // Door up a few steps
        let f = Face { x, z: z + 1.92, nx: 0.0, nz: 1.0 };
        f.slab(b, (-0.5, 0.5), (2.2, 4.4), (-0.2, 0.08), [0.30, 0.33, 0.34], 0.0);
        f.slab(b, (-0.8, 0.8), (2.0, 2.15), (0.0, 1.3), STEEL, 0.0);
        for s in 0..6 { f.slab(b, (-0.6, 0.6), (1.75 - 0.25 * s as f64, 1.82 - 0.25 * s as f64), (1.3 + 0.28 * s as f64, 1.6 + 0.28 * s as f64), STEEL, 0.0); }
        turned(b, [x, h, z], 0.0, 0.0, |b| {
            // Nacelle, rounded and drawn in behind
            turned(b, [0.0, 0.5, 0.0], 0.0, PI * 0.5, |b| {
                b.add_post(&[(-5.2, 0.75, 0.80, 0.35), (-4.6, 1.15, 1.25, 0.45), (0.0, 1.45, 1.55, 0.5), (2.2, 1.35, 1.45, 0.5), (2.9, 1.0, 1.1, 0.5)], white);
            });
            b.add_box(-0.7, 0.7, 1.2, 1.4, -4.9, -4.6, white, 0.0);
            b.add_box(-0.9, 0.9, 1.9, 2.5, -3.6, -2.2, mul(white, 0.9), 0.0);
            b.add_strut([0.5, 2.0, -4.0], [0.5, 3.6, -4.0], 0.04, STEEL, 0.0);
            aviation(b, -0.6, 2.4, -3.0);
            turned(b, [0.0, 0.5, 3.9], 0.0, PI * 0.5, |b| lathe(b, (0.0, 0.0), &[(-1.1, 1.15), (0.0, 1.35), (0.9, 1.15), (1.6, 0.7), (1.95, 0.02)], 20, NONE, white, 0.0));
            let phase = seed * TAU + i as f64 * 1.1;
            for k in 0..3 {
                // Blade: a round root, then a wing that narrows and twists
                let a = phase + k as f64 * TAU / 3.0;
                let (s, c) = a.sin_cos();
                const N: usize = 13;
                let ring = |j: usize| {
                    let t = j as f64 / N as f64;
                    let r = 0.9 + 26.0 * t;
                    let (chord, thick) = if t < 0.05 { (0.95, 0.95) } else { let u = ((t - 0.05) / 0.16).min(1.0); let u = u * u * (3.0 - 2.0 * u); (0.95 + u * (2.55 * (1.0 - t).powf(0.8) + 0.12 - 0.95), 0.95 + u * (0.52 * (1.0 - t) + 0.05 - 0.95)) };
                    let twist = 0.30 * (1.0 - t).powi(2) + 0.03;
                    let bend = 0.9 * t * t;
                    (r, chord, thick, twist, bend)
                };
                let on = |b: &LmBuilder, j: usize, m: usize| {
                    let (r, chord, thick, twist, bend) = ring(j);
                    let q = m as f64 / 10.0 * TAU;
                    let round = (1.0 - j as f64 / 2.0).max(0.0);
                    let u = chord * (0.5 * q.cos() + 0.18 * (1.0 - round));
                    let v = thick * 0.5 * q.sin() * (1.0 - (1.0 - round) * 0.45 * (1.0 - q.cos()) * 0.5);
                    let (ts, tc) = twist.sin_cos();
                    let (across, along) = (u * tc - v * ts, u * ts + v * tc);
                    b.pt(c * r - s * across, 0.5 + s * r + c * across, 4.0 + along + bend)
                };
                let base = (b.verts.len() / PROP_VERTEX_STRIDE) as u32;
                for j in 0..=N {
                    for m in 0..=10 {
                        let p = on(b, j, m);
                        let e = on(b, j, (m + 1) % 10).sub(on(b, j, (m + 9) % 10));
                        let l = on(b, (j + 1).min(N), m).sub(on(b, j.saturating_sub(1), m));
                        let n = l.cross(e).normalize();
                        let mid = b.pt(c * ring(j).0, 0.5 + s * ring(j).0, 4.0 + ring(j).4);
                        let n = if n.dot(p.sub(mid)) < 0.0 { n.neg() } else { n };
                        let col = if j == N - 1 { RED } else { white };
                        b.verts.extend_from_slice(&[p.x as f32, p.y as f32, p.z as f32, n.x as f32, n.y as f32, n.z as f32, col[0], col[1], col[2], 0.0]);
                    }
                }
                let test = on(b, 5, 1).sub(on(b, 5, 0)).cross(on(b, 6, 0).sub(on(b, 5, 0)));
                let mid = b.pt(c * ring(5).0, 0.5 + s * ring(5).0, 4.0 + ring(5).4);
                let flip = test.dot(on(b, 5, 0).sub(mid)) < 0.0;
                for j in 0..N as u32 { for m in 0..10u32 {
                    let (p, q, r, t) = (base + j * 11 + m, base + j * 11 + m + 1, base + (j + 1) * 11 + m + 1, base + (j + 1) * 11 + m);
                    b.indices.extend_from_slice(&if flip { [p, r, q, p, t, r] } else { [p, q, r, p, r, t] });
                } }
            }
        });
    }
}

pub(crate) fn solar_field(b: &mut LmBuilder) {
    b.add_box(-28.0, 28.0, -4.0, 0.3, -22.0, 22.0, [0.30, 0.285, 0.25], 0.0);
    let cell: Rgb = [0.016, 0.026, 0.055];
    for row in 0..5 {
        let z = -14.5 + 7.6 * row as f64;
        for t in 0..3 {
            let x0 = -26.0 + 17.6 * t as f64;
            if row == 0 && t == 0 { continue }
            // A table of two rows of modules, on driven posts
            let at = |b: &LmBuilder, a: f64, s: f64, up: f64| b.pt(x0 + a, 1.0 + 1.9 * s + up * 0.91, z + 1.9 - 3.9 * s + up * 0.42);
            let n = b.up.scale(0.91).add(b.fwd.scale(0.42)).normalize();
            const W: usize = 14;
            let w = 16.4 / W as f64;
            for i in 0..W {
                for j in 0..2 {
                    let (a0, a1) = (i as f64 * w + 0.02, (i + 1) as f64 * w - 0.02);
                    let (s0, s1) = (0.5 * j as f64 + 0.004, 0.5 * j as f64 + 0.494);
                    let q = [at(b, a0, s0, 0.05), at(b, a1, s0, 0.05), at(b, a1, s1, 0.05), at(b, a0, s1, 0.05)];
                    sheet(b, q, n, STEEL, 0.0);
                    let (a0, a1, s0, s1) = (a0 + 0.035, a1 - 0.035, s0 + 0.009, s1 - 0.009);
                    let q = [at(b, a0, s0, 0.06), at(b, a1, s0, 0.06), at(b, a1, s1, 0.06), at(b, a0, s1, 0.06)];
                    sheet(b, q, n, mul(cell, 0.85 + 0.3 * luck(i as i32 + 20 * j, row * 3 + t) as f32), 0.0);
                    // Bus bars
                    for v in [0.25, 0.5, 0.75] {
                        let s = s0 + (s1 - s0) * v;
                        let q = [at(b, a0, s - 0.002, 0.065), at(b, a1, s - 0.002, 0.065), at(b, a1, s + 0.002, 0.065), at(b, a0, s + 0.002, 0.065)];
                        sheet(b, q, n, [0.20, 0.21, 0.23], 0.0);
                    }
                }
            }
            let q = [at(b, 0.0, 0.0, 0.0), at(b, 16.4, 0.0, 0.0), at(b, 16.4, 1.0, 0.0), at(b, 0.0, 1.0, 0.0)];
            sheet(b, q, n.neg(), [0.42, 0.42, 0.41], 0.0);
            for i in 0..5 {
                let x = x0 + 1.0 + 3.6 * i as f64;
                for (s, h) in [(0.18, 1.0 + 1.9 * 0.18), (0.82, 1.0 + 1.9 * 0.82)] { b.add_box(x - 0.06, x + 0.06, 0.2, h, z + 1.9 - 3.9 * s - 0.06, z + 1.9 - 3.9 * s + 0.06, STEEL, 0.0); }
                b.add_strut([x, 0.92, z + 1.8], [x, 2.78, z - 1.95], 0.05, STEEL, 0.0);
                b.add_strut([x, 0.9, z - 1.25], [x, 1.95, z + 0.1], 0.035, STEEL, 0.0);
            }
        }
    }
    // Inverters in a container, and the transformer beside it
    b.add_box(-26.0, -16.0, 0.3, 3.2, -18.0, -15.4, [0.60, 0.61, 0.59], BOARDS);
    b.add_box(-26.1, -15.9, 3.2, 3.35, -18.1, -15.3, STEEL, 0.0);
    let f = Face { x: -21.0, z: -15.4, nx: 0.0, nz: 1.0 };
    for a in [-3.6, -0.6, 2.4] {
        f.slab(b, (a - 0.95, a + 0.95), (0.5, 2.9), (0.0, 0.06), [0.52, 0.53, 0.51], 0.0);
        for j in 0..7 { f.slab(b, (a - 0.7, a + 0.7), (1.7 + 0.15 * j as f64, 1.78 + 0.15 * j as f64), (0.06, 0.10), DARK, 0.0); }
    }
    f.slab(b, (4.1, 4.3), (2.4, 2.55), (0.0, 0.08), [0.2, 0.9, 0.4], 0.9);
    b.add_box(-13.8, -11.4, 0.3, 2.3, -17.8, -15.6, [0.24, 0.32, 0.27], 0.0);
    for j in 0..6 { b.add_box(-13.6 + 0.38 * j as f64, -13.45 + 0.38 * j as f64, 0.5, 2.1, -15.6, -15.1, [0.22, 0.29, 0.25], 0.0); }
    // Fence
    for k in 0..4 {
        let f = Face::of(NONE, (27.6, 21.6), k);
        let (w, n) = if k % 2 == 0 { (27.6, 22) } else { (21.6, 18) };
        for i in 0..=n { let a = w * (2.0 * i as f64 / n as f64 - 1.0); f.slab(b, (a - 0.03, a + 0.03), (0.3, 2.2), (-0.03, 0.03), STEEL, 0.0); }
        for y in [0.5, 1.2, 1.7, 2.15] { let (p, q) = (f.at(-w, 0.0), f.at(w, 0.0)); b.add_ribbon([p.0, y, p.1], [q.0, y, q.1], 0.012, STEEL); }
    }
}

/// One container, 12.2 long, 2.44 wide, 2.6 high; its corner at the origin given.
fn container(b: &mut LmBuilder, x: f64, y: f64, z: f64, long: f64, col: Rgb) {
    let (w, h) = (2.44, 2.55);
    b.add_box(x + 0.06, x + long - 0.06, y + 0.12, y + h - 0.05, z + 0.05, z + w - 0.05, col, BOARDS);
    let edge = mul(col, 0.82);
    for (sx, sz) in [(0.0, 0.0), (long - 0.16, 0.0), (0.0, w - 0.16), (long - 0.16, w - 0.16)] { b.add_box(x + sx, x + sx + 0.16, y, y + h, z + sz, z + sz + 0.16, edge, 0.0); }
    for (yy, t) in [(y, 0.15), (y + h - 0.1, 0.1)] { for sz in [0.0, w - 0.08] { b.add_box(x, x + long, yy, yy + t, z + sz, z + sz + 0.08, edge, 0.0); } }
    // Doors with their bars
    for sz in [0.35, 0.95, 1.45, 2.05] { b.add_box(x + long - 0.06, x + long + 0.02, y + 0.15, y + h - 0.12, z + sz - 0.025, z + sz + 0.025, STEEL, 0.0); }
}

const BOXES: [Rgb; 7] = [[0.42, 0.075, 0.055], [0.050, 0.14, 0.30], [0.045, 0.22, 0.13], [0.50, 0.19, 0.035], [0.34, 0.35, 0.36], [0.12, 0.27, 0.32], [0.55, 0.53, 0.48]];

pub(crate) fn container_port(b: &mut LmBuilder, seed: f64) {
    let own = (seed * 1000.0) as i32;
    b.add_box(-44.0, 44.0, -12.0, 3.0, -32.0, 14.0, CONCRETE, 0.0);
    b.add_box(-42.5, 42.5, 2.95, 3.20, -30.5, 13.0, PAVED, 0.0);
    b.add_box(-43.0, 43.0, 3.15, 3.42, 13.3, 13.8, SAFETY, 0.0);
    for i in 0..9 {
        let x = -38.0 + 9.4 * i as f64;
        for y in [0.6, 1.8] { tube(b, [x - 1.1, y, 14.45], [x + 1.1, y, 14.45], 0.45, 12, DARK, 0.0); }
        lathe(b, (x + 4.2, 12.9), &[(3.2, 0.42), (3.3, 0.28), (3.7, 0.24), (3.8, 0.42), (3.95, 0.40), (4.0, 0.02)], 12, NONE, DARK, 0.0);
    }
    for z in [-3.0, 11.5] { for e in [-0.12, 0.12] { b.add_box(-42.0, 42.0, 3.18, 3.26, z + e - 0.04, z + e + 0.04, STEEL, 0.0); } }
    for z in [-28.2, -23.8, -19.4, -15.0, -10.6] { b.add_box(-40.0, 36.0, 3.19, 3.215, z - 0.06, z + 0.06, WHITE, 0.0); }
    // Cranes
    for (i, cx) in [-19.0f64, 17.0].into_iter().enumerate() {
        let paint = if (own + i as i32) % 3 == 0 { [0.07, 0.17, 0.33] } else { RED };
        let (y0, deck, top) = (3.2, 26.5, 43.0);
        let (zb, zf) = (-3.0, 11.5);
        for x in [cx - 6.2, cx + 6.2] {
            for z in [zb, zf] {
                b.add_box(x - 0.55, x + 0.55, y0 + 1.6, deck, z - 0.6, z + 0.6, paint, 0.0);
                // Bogies
                b.add_box(x - 2.4, x + 2.4, y0 + 1.0, y0 + 1.6, z - 0.35, z + 0.35, paint, 0.0);
                for w in 0..6 { let u = x - 2.1 + 0.84 * w as f64; tube(b, [u, y0 + 0.45, z - 0.2], [u, y0 + 0.45, z + 0.2], 0.38, 12, DARK, 0.0); }
                b.add_box(x - 2.6, x - 2.3, y0 + 0.5, y0 + 1.1, z - 0.3, z + 0.3, SAFETY, 0.0);
            }
            b.add_box(x - 0.45, x + 0.45, y0 + 8.4, y0 + 9.6, zb, zf, paint, 0.0);
            tube(b, [x, y0 + 9.4, zb], [x, deck - 0.6, zf], 0.28, 10, paint, 0.0);
            b.add_strut([x, deck, zb], [x * 0.55 + cx * 0.45, top, 5.5], 0.36, paint, 0.0);
            b.add_strut([x, deck, zf], [x * 0.55 + cx * 0.45, top, 5.5], 0.36, paint, 0.0);
            b.add_box(x - 0.5, x + 0.5, deck - 0.9, deck + 0.4, zb - 1.0, zf + 1.0, paint, 0.0);
        }
        for z in [zb, zf] { b.add_box(cx - 6.7, cx + 6.7, deck - 0.9, deck + 0.4, z - 0.5, z + 0.5, paint, 0.0); b.add_box(cx - 6.7, cx + 6.7, y0 + 8.4, y0 + 9.6, z - 0.4, z + 0.4, paint, 0.0); }
        // Boom of two girders with ties, a walk and its railing
        for s in [-1.0, 1.0] {
            b.add_box(cx + s * 2.1 - 0.35, cx + s * 2.1 + 0.35, deck + 0.4, deck + 2.0, -16.0, 35.0, paint, 0.0);
            rail(b, [cx + s * 3.3, deck + 0.7, -15.5], [cx + s * 3.3, deck + 0.7, 34.5], SAFETY);
            b.add_box(cx + s * 2.4 - 0.05 + (s - 1.0) * 0.45, cx + s * 2.4 + 0.05 + (s + 1.0) * 0.45, deck + 0.6, deck + 0.7, -15.5, 34.5, STEEL, 0.0);
            for z in [33.0, 20.0, -14.5] { b.add_strut([cx + s * 3.2, top, 5.5], [cx + s * 2.1, deck + 2.0, z], 0.11, STEEL, 0.0); }
        }
        for j in 0..17 { let z = -15.6 + 3.15 * j as f64; b.add_box(cx - 2.0, cx + 2.0, deck + 0.6, deck + 0.9, z - 0.15, z + 0.15, paint, 0.0); }
        b.add_box(cx - 3.8, cx + 3.8, top - 0.5, top + 0.5, 5.0, 6.0, paint, 0.0);
        // Machine house
        b.add_box(cx - 2.6, cx + 2.6, deck + 2.1, deck + 5.4, -14.0, -5.5, WHITE, BOARDS);
        b.add_box(cx - 2.8, cx + 2.8, deck + 5.4, deck + 5.6, -14.2, -5.3, STEEL, 0.0);
        // Trolley, cab, ropes and a box on the spreader
        let z = if i == 0 { 19.0 } else { 6.0 };
        b.add_box(cx - 2.4, cx + 2.4, deck - 0.1, deck + 0.4, z - 1.8, z + 1.8, STEEL, 0.0);
        b.add_box(cx + 1.0, cx + 2.9, deck - 2.6, deck - 0.1, z - 3.8, z - 1.9, WHITE, 0.0);
        b.add_box(cx + 0.95, cx + 2.95, deck - 2.2, deck - 0.8, z - 3.85, z - 1.85, [0.10, 0.20, 0.27], 0.14);
        let low = deck - 9.0 - 6.0 * luck(i as i32, own);
        for (sx, sz) in [(-2.2, -0.8), (2.2, -0.8), (2.2, 0.8), (-2.2, 0.8)] { b.add_strut([cx + sx, deck, z + sz], [cx + sx, low + 0.6, z + sz], 0.025, DARK, 0.0); }
        b.add_box(cx - 6.0, cx + 6.0, low + 0.1, low + 0.5, z - 0.35, z + 0.35, SAFETY, 0.0);
        for e in [-6.0, 5.7] { b.add_box(cx + e, cx + e + 0.3, low, low + 0.4, z - 1.2, z + 1.2, SAFETY, 0.0); }
        container(b, cx - 6.1, low - 2.55, z - 1.22, 12.2, BOXES[(luck(40 + i as i32, own) * 7.0) as usize % 7]);
        winding(b, (cx + 6.2, zb), 0.9, (y0 + 1.6, deck), (0.0, 26.0), STEEL);
        aviation(b, cx, top + 0.5, 5.5);
        for z in [-10.0, 2.0, 14.0, 28.0] { b.add_box(cx - 0.5, cx + 0.5, deck + 0.2, deck + 0.4, z - 0.3, z + 0.3, LAMP, 1.0); }
        b.push_light(cx, deck - 4.0, 8.0, 1.0);
    }
    // Yard
    for row in 0..4 {
        for col in 0..5 {
            let n = (luck(row * 7 + col, own) * 4.6) as i32;
            let (x, z) = (-38.0 + col as f64 * 15.2, -28.0 + row as f64 * 4.4);
            for st in 0..n {
                let c = BOXES[(luck(row * 31 + col * 7 + st, own + 3) * 7.0) as usize % 7];
                let y = 3.2 + 2.56 * st as f64;
                if luck(row + col * 9 + st, own + 5) < 0.25 {
                    container(b, x, y, z, 6.05, c);
                    container(b, x + 6.15, y, z, 6.05, BOXES[(luck(row + col + st, own + 9) * 7.0) as usize % 7]);
                } else { container(b, x + 0.12 * (luck(st, own + row) - 0.5), y, z, 12.2, c); }
            }
        }
    }
    // Reach stacker waiting between the rows
    turned(b, [32.0, 3.2, -4.6], 0.4, 0.0, |b| {
        b.add_box(-1.6, 1.6, 0.9, 2.1, -3.6, 2.6, SAFETY, 0.0);
        b.add_box(-1.5, 1.5, 2.1, 2.9, -3.6, -1.6, SAFETY, 0.0);
        b.add_box(-0.8, 0.8, 2.1, 3.9, -0.6, 1.0, [0.10, 0.20, 0.27], 0.12);
        b.add_box(-0.9, 0.9, 3.9, 4.05, -0.7, 1.1, SAFETY, 0.0);
        for (x, z) in [(-1.5, 2.0), (1.5, 2.0), (-1.4, -2.6), (1.4, -2.6)] { tube(b, [x - 0.4, 0.85, z], [x + 0.4, 0.85, z], 0.85, 18, DARK, 0.0); tube(b, [x - 0.43, 0.85, z], [x + 0.43, 0.85, z], 0.4, 12, SAFETY, 0.0); }
        b.add_strut([0.0, 3.4, -3.0], [0.0, 6.8, 5.0], 0.38, SAFETY, 0.0);
        b.add_strut([0.0, 6.8, 5.0], [0.0, 5.4, 5.0], 0.2, STEEL, 0.0);
        b.add_box(-3.0, 3.0, 5.1, 5.5, 4.7, 5.3, STEEL, 0.0);
    });
    for x in [-41.0, 41.0] {
        lathe(b, (x, -29.0), &[(3.2, 0.42), (3.9, 0.40), (4.0, 0.26), (24.0, 0.15)], 12, NONE, STEEL, 0.0);
        lathe(b, (x, -29.0), &[(23.4, 0.2), (23.5, 1.1), (23.8, 1.1), (23.8, 0.2)], 12, NONE, STEEL, 0.0);
        for k in 0..6 { let (s, c) = (k as f64 / 6.0 * TAU).sin_cos(); b.add_box(x + c - 0.28, x + c + 0.28, 22.9, 23.4, -29.0 + s - 0.28, -29.0 + s + 0.28, LAMP, 1.0); }
    }
    b.push_light(-36.0, 20.0, -22.0, 1.0);
}

/// Hull from ribs: place, half beam at the deck and at the water, height of the deck.
pub(crate) fn hull(b: &mut LmBuilder, ribs: &[(f64, f64, f64, f64)], side: Rgb, deck: Rgb) {
    let bow = ribs[ribs.len() - 1].0 - 11.5;
    for w in ribs.windows(2) {
        let (p, q) = (w[0], w[1]);
        for s in [-1.0, 1.0] {
            // Bow and stern lean out over the water
            let rake = |r: (f64, f64, f64, f64), t: f64| if r.0 > bow { r.0 - (1.0 - t) * (r.0 - bow) * 0.36 } else if r.0 < ribs[0].0 + 2.9 { r.0 + (1.0 - t) * 2.0 } else { r.0 };
            for (a, c, col) in [(-0.45, 0.13, [0.26, 0.045, 0.04]), (0.13, 0.17, [0.62, 0.61, 0.58]), (0.17, 1.0, side)] {
                let at = |b: &LmBuilder, r: (f64, f64, f64, f64), t: f64| {
                    let u = t.max(0.0);
                    let half = (r.2 + (r.1 - r.2) * u.powf(1.4)) * if t < 0.0 { 1.0 + 0.5 * t } else { 1.0 };
                    b.pt(rake(r, u), r.3 * t, s * half)
                };
                let k = [at(b, p, a), at(b, q, a), at(b, q, c), at(b, p, c)];
                let out = b.fwd.scale(s);
                sheet(b, k, out, col, 0.0);
            }
            // Bulwark and rail
            let k = [b.pt(p.0, p.3, s * p.1), b.pt(q.0, q.3, s * q.1), b.pt(q.0, q.3 + if q.0 > bow - 5.0 { 1.0 } else { 0.0 }, s * q.1), b.pt(p.0, p.3 + if p.0 > bow - 5.0 { 1.0 } else { 0.0 }, s * p.1)];
            for o in [1.0, -1.0] { let out = b.fwd.scale(s * o); sheet(b, k, out, side, 0.0); }
            if q.0 < bow - 1.0 { rail(b, [p.0, p.3, s * (p.1 - 0.15)], [q.0, q.3, s * (q.1 - 0.15)], WHITE); }
        }
        let k = [b.pt(p.0, p.3, -p.1), b.pt(p.0, p.3, p.1), b.pt(q.0, q.3, q.1), b.pt(q.0, q.3, -q.1)];
        sheet(b, k, b.up, deck, 0.0);
    }
    let (x, half, low, high) = ribs[0];
    let q = [b.pt(x + 2.0, 0.0, -low), b.pt(x + 2.0, 0.0, low), b.pt(x, high, half), b.pt(x, high, -half)];
    let aft = b.right.neg();
    sheet(b, q, aft, side, 0.0);
}

/// Deckhouse of a ship with bridge, funnel, masts and boats, for a hull whose stern is at -35 and whose deck lies at 7.8.
pub(crate) fn ship_house(b: &mut LmBuilder, floors: i32, side: Rgb, own: i32) {
    // House with its decks, bridge and wings
    for i in 0..floors {
        let (y, w) = (7.8 + 2.8 * i as f64, 7.0 - 0.25 * i as f64);
        b.add_box(-30.5 + 0.5 * i as f64, -20.0, y, y + 2.8, -w, w, WHITE, 0.0);
        b.add_box(-31.2 + 0.5 * i as f64, -19.6, y + 2.65, y + 2.85, -w - 0.9, w + 0.9, [0.60, 0.60, 0.58], 0.0);
        for s in [-1.0, 1.0] {
            rail(b, [-31.0 + 0.5 * i as f64, y + 2.85, s * (w + 0.8)], [-19.8, y + 2.85, s * (w + 0.8)], WHITE);
            let f = Face { x: -25.0, z: s * w, nx: 0.0, nz: s };
            for j in 0..5 { let a = -4.0 + 2.0 * j as f64; f.slab(b, (a - 0.35, a + 0.35), (y + 1.2, y + 1.9), (0.0, 0.05), [0.95, 0.78, 0.46], if luck(j + i * 5, own) < 0.6 { 0.4 } else { 0.1 }); }
        }
        let f = Face { x: -20.0, z: 0.0, nx: 1.0, nz: 0.0 };
        for j in 0..7 { let a = -5.4 + 1.8 * j as f64; f.slab(b, (a - 0.35, a + 0.35), (y + 1.2, y + 1.9), (0.0, 0.05), [0.95, 0.78, 0.46], if luck(j + i * 7, own + 1) < 0.6 { 0.4 } else { 0.1 }); }
    }
    b.add_box(-27.0, -20.5, 19.0, 21.8, -9.6, 9.6, WHITE, 0.0);
    b.add_box(-27.05, -20.4, 20.1, 21.3, -9.65, 9.65, [0.10, 0.20, 0.27], 0.14);
    for j in 0..14 { let z = -9.4 + 18.8 * j as f64 / 13.0; b.add_box(-20.5, -20.34, 20.05, 21.35, z - 0.06, z + 0.06, WHITE, 0.0); }
    b.add_box(-27.5, -20.0, 21.8, 22.05, -10.0, 10.0, [0.60, 0.60, 0.58], 0.0);

    turned(b, [-30.6, 16.0, 0.0], 0.0, 0.0, |b| {
        b.add_post(&[(0.0, 1.9, 2.3, 0.8), (7.0, 1.7, 2.1, 0.8)], [0.62, 0.61, 0.58]);
        b.add_post(&[(7.0, 1.7, 2.1, 0.8), (9.0, 1.66, 2.05, 0.8)], side);
        b.add_post(&[(9.0, 1.66, 2.05, 0.8), (10.2, 1.62, 2.0, 0.8)], DARK);
        for z in [-0.9, 0.0, 0.9] { lathe(b, (0.0, z), &[(10.0, 0.3), (11.4, 0.3), (11.4, 0.2)], 10, NONE, DARK, 0.0); }
    });
    lattice(b, (-24.0, 0.0), (22.0, 29.0), (0.6, 0.3), 5, 0.05, WHITE);
    for (y, w) in [(25.0, 1.8), (27.6, 1.2)] { b.add_box(-24.15, -23.85, y, y + 0.22, -w, w, WHITE, 0.0); }
    lathe(b, (-22.6, 3.4), &[(22.0, 0.3), (22.6, 0.3), (22.9, 0.8), (23.5, 0.9), (24.1, 0.55), (24.3, 0.02)], 14, NONE, WHITE, 0.0);
    aviation(b, -24.0, 29.0, 0.0);
    // Boats in their davits
    for s in [-1.0, 1.0] {
        turned(b, [-28.0, 12.0, s * 8.4], 0.0, 0.0, |b| {
            b.add_post(&[(-0.8, 1.6, 0.4, 0.3), (-0.2, 2.5, 0.95, 0.6), (0.4, 2.6, 1.0, 0.7), (1.0, 2.0, 0.75, 0.6), (1.3, 1.2, 0.4, 0.35)], [0.62, 0.20, 0.03]);
            for x in [-1.8, 1.8] { b.add_strut([x, -1.4, -s * 1.0], [x, 2.0, 0.0], 0.10, WHITE, 0.0); }
        });
    }
}

pub(crate) fn cargo_ship(b: &mut LmBuilder, seed: f64) {
    let own = (seed * 1000.0) as i32;
    let side = [[0.035, 0.060, 0.11], [0.045, 0.13, 0.10], [0.30, 0.045, 0.04], [0.06, 0.065, 0.07]][(luck(1, own) * 4.0) as usize & 3];
    // Hull from ribs: place, half beam at deck and at the water, height of the deck
    let ribs = [(-35.0, 6.4, 3.4, 8.2), (-33.0, 7.6, 5.6, 8.0), (-28.0, 8.4, 7.8, 7.8), (-18.0, 8.6, 8.5, 7.7), (10.0, 8.6, 8.5, 7.7), (20.0, 8.4, 7.4, 7.9), (28.0, 7.2, 4.6, 8.6), (34.0, 5.0, 2.0, 9.6), (38.5, 2.6, 0.5, 10.6), (41.5, 0.25, 0.05, 11.2)];
    hull(b, &ribs, side, [0.24, 0.10, 0.075]);
    ship_house(b, 4, side, own);
    // Hatches, lashing bridges and boxes
    for bay in 0..3 {
        let x = -15.0 + 13.6 * bay as f64;
        b.add_box(x - 0.3, x + 12.6, 7.7, 8.6, -7.6, 7.6, [0.26, 0.27, 0.27], 0.0);
        for lane in 0..6 {
            let n = 2 + (luck(bay * 9 + lane, own + 2) * 3.2) as i32;
            for st in 0..n { container(b, x, 8.6 + 2.56 * st as f64, -7.5 + 2.5 * lane as f64, 12.2, BOXES[(luck(bay * 40 + lane * 6 + st, own + 4) * 7.0) as usize % 7]); }
        }
        for z in [-7.7, -2.55, 2.55, 7.7] { b.add_box(x - 0.95, x - 0.6, 7.7, 13.4, z - 0.15, z + 0.15, STEEL, 0.0); }
        for y in [10.8, 13.3] { b.add_box(x - 1.1, x - 0.45, y, y + 0.12, -7.8, 7.8, STEEL, 0.0); rail(b, [x - 1.05, y + 0.1, -7.8], [x - 1.05, y + 0.1, 7.8], SAFETY); }
    }
    // Windlass, foremast, anchors, mooring ropes
    b.add_box(30.6, 33.0, 9.3, 10.4, -2.2, 2.2, [0.20, 0.26, 0.24], 0.0);
    for z in [-1.4, 1.4] { tube(b, [31.8, 10.4, z - 0.6], [31.8, 10.4, z + 0.6], 0.55, 12, STEEL, 0.0); }
    b.add_strut([35.0, 10.0, 0.0], [35.0, 17.0, 0.0], 0.16, WHITE, 0.0);
    b.add_box(34.7, 35.3, 16.2, 16.5, -0.9, 0.9, WHITE, 0.0);
    for s in [-1.0, 1.0] {
        b.add_box(32.6, 33.0, 5.6, 7.0, s * 4.5 - 0.25, s * 4.5 + 0.25, DARK, 0.0);
        b.add_box(32.2, 33.4, 5.3, 5.7, s * 4.4 - 0.3, s * 4.4 + 0.3, DARK, 0.0);
    }
    b.push_light(-20.0, 23.0, 0.0, 1.0);
}

pub(crate) fn lighthouse(b: &mut LmBuilder) {
    let c = (0.0, 0.0);
    lathe(b, c, &[(-6.0, 7.6), (0.0, 6.9), (1.9, 6.6), (2.0, 6.9), (2.3, 6.9), (2.35, 0.02)], 28, NONE, [0.42, 0.40, 0.36], 0.0);
    rail_ring(b, c, 2.3, 6.6, 24, WHITE);
    // Tower in bands, with small windows that climb it
    let r = |y: f64| 2.15 + 1.75 * (1.0 - (y - 2.3) / 26.7).powf(1.5);
    for i in 0..5 {
        let (y0, y1) = (2.3 + 26.7 * i as f64 / 5.0, 2.3 + 26.7 * (i + 1) as f64 / 5.0);
        let rings: Vec<_> = (0..=3).map(|k| { let y = y0 + (y1 - y0) * k as f64 / 3.0; (y, r(y)) }).collect();
        lathe(b, c, &rings, 32, NONE, if i % 2 == 0 { [0.74, 0.73, 0.70] } else { RED }, 0.0);
    }
    for i in 0..5 {
        let y = 7.0 + 4.6 * i as f64;
        let f = Face::around(c, r(y) - 0.12, 0.4 + 1.3 * i as f64);
        let k = |a: f64, h: f64, d: f64, b: &LmBuilder| f.pt(b, a, y + h, d);
        let n = f.out(b);
        let q = [k(-0.32, 0.0, 0.16, b), k(0.32, 0.0, 0.16, b), k(0.32, 1.2, 0.16, b), k(-0.32, 1.2, 0.16, b)];
        sheet(b, q, n, [0.95, 0.78, 0.45], 0.3);
        for (p, s) in [([-0.42, 0.0], [-0.42, 1.25]), ([0.42, 0.0], [0.42, 1.25]), ([-0.5, 1.3], [0.5, 1.3]), ([-0.5, -0.06], [0.5, -0.06])] { f.strut(b, [p[0], y + p[1], 0.15], [s[0], y + s[1], 0.15], 0.09, WHITE); }
    }
    let f = Face { x: 0.0, z: r(3.0), nx: 0.0, nz: 1.0 };
    f.slab(b, (-0.75, 0.75), (2.3, 4.9), (-0.4, 0.12), WHITE, 0.0);
    f.slab(b, (-0.5, 0.5), (2.3, 4.5), (0.0, 0.16), [0.10, 0.20, 0.18], BOARDS);
    // Gallery on corbels
    lathe(b, c, &[(27.4, 2.2), (28.2, 2.6), (28.8, 3.4), (29.0, 3.5), (29.25, 3.5), (29.3, 1.8)], 32, NONE, WHITE, 0.0);
    rail_ring(b, c, 29.3, 3.35, 24, DARK);
    lathe(b, c, &[(29.3, 1.95), (30.2, 1.95), (30.25, 2.05), (30.4, 2.05)], 20, NONE, RED, 0.0);
    // Lens behind the glass and its bars
    lathe(b, c, &[(30.4, 0.5), (30.9, 0.85), (31.6, 1.0), (32.3, 0.85), (32.8, 0.5)], 20, NONE, [1.0, 0.95, 0.80], 9.0);
    for i in 0..12 {
        let p = |i: f64, y: f64| { let (s, k) = (i / 12.0 * TAU).sin_cos(); [k * 1.95, y, s * 1.95] };
        b.add_strut(p(i as f64, 30.4), p(i as f64 + 1.0, 33.2), 0.035, DARK, 0.0);
        b.add_strut(p(i as f64 + 1.0, 30.4), p(i as f64, 33.2), 0.035, DARK, 0.0);
    }
    lathe(b, c, &[(33.2, 2.05), (33.3, 2.35), (33.5, 2.35), (34.1, 1.75), (34.7, 0.9), (35.0, 0.35), (35.1, 0.42), (35.5, 0.40), (35.7, 0.08), (37.4, 0.03)], 24, NONE, RED, 0.0);
    // Keeper's house
    b.add_box(-15.0, -5.0, -5.0, 0.7, -4.6, 4.6, [0.42, 0.40, 0.36], ASHLAR);
    b.add_box(-14.4, -6.6, 0.7, 4.0, -3.6, 3.6, [0.72, 0.71, 0.67], 0.0);
    gable(b, Face { x: -10.5, z: 0.0, nx: 1.0, nz: 0.0 }, 3.6, (-3.9, 3.9), (4.0, 6.6), 0.4, [0.36, 0.10, 0.06], [0.72, 0.71, 0.67], 0.0);
    b.add_box(-13.4, -12.6, 5.0, 7.8, -0.4, 0.4, [0.40, 0.19, 0.13], BRICK);
    for s in [-1.0, 1.0] {
        let f = Face { x: -10.5, z: s * 3.6, nx: 0.0, nz: s };
        windows(b, f, (-3.0, -1.4), (1.7, 3.1), 0.7, 1, crate::alley::FLAT, 3);
        windows(b, f, (1.4, 3.0), (1.7, 3.1), 0.7, 1, crate::alley::FLAT, 4);
        f.slab(b, (-0.5, 0.5), (0.7, 2.9), (0.0, 0.08), [0.10, 0.20, 0.18], BOARDS);
    }
    b.push_light(0.0, 32.0, 0.0, 1.0);
}
