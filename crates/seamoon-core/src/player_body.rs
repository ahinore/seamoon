//! The player's rally car and jet, and the yachts at sea, as curved sheets. +Z is ahead, +Y up.
//!
//! Panels that move with a door carry 0.2 behind the point of the door's flag if they are painted, and 0.4 if they are
//! glass, so that they shine like the rest of the body.

use crate::cabin::{HEAD, PAINT, STEEL, TAIL};
use crate::living_city::VoxelActorBuilder;
use crate::vehicle_body::{all, cross, dot, lower_edge, plate, ramp, sheet, stations, steps, sub, unit, wheel_house, Look, V3};

type Mesh = (Vec<f32>, Vec<u16>);

const GLASS: V3 = [0.10, 0.15, 0.20];
const BLACK: V3 = [0.035, 0.037, 0.042];
const CARBON: V3 = [0.075, 0.080, 0.090];
const WHITE: V3 = [0.90, 0.91, 0.92];
const DOOR: f32 = -16.2;
const DOOR_GLASS: f32 = -16.4;
const HOOD_GLASS: f32 = -17.4;

/// The surface `f` over the grid `us` x `vs`, everywhere facing away from `mid`.
fn wrap(b: &mut VoxelActorBuilder, f: &dyn Fn(f32, f32) -> V3, us: &[f32], vs: &[f32], mid: &dyn Fn(f32, f32) -> V3, (col, flag, off): Look, skip: &dyn Fn(f32, f32) -> bool) {
    let e = 0.002;
    let at = |u: f32, v: f32| {
        let p = f(u, v);
        let n = unit(cross(sub(f(u + e, v), f(u - e, v)), sub(f(u, v + e), f(u, v - e))));
        let n = if dot(n, sub(p, mid(u, v))) < 0.0 { [-n[0], -n[1], -n[2]] } else { n };
        ([p[0] + n[0] * off, p[1] + n[1] * off, p[2] + n[2] * off], n)
    };
    for u in us.windows(2) {
        for v in vs.windows(2) {
            if skip(0.5 * (u[0] + u[1]), 0.5 * (v[0] + v[1])) {
                continue;
            }
            let c = [at(u[0], v[0]), at(u[1], v[0]), at(u[1], v[1]), at(u[0], v[1])];
            b.push_smooth(c.map(|c| c.0), c.map(|c| c.1), col, flag);
        }
    }
}

/// `t[i][k]` between the rows whose first entry is around `x`, along a smooth curve.
fn row<const N: usize>(t: &[[f32; N]], x: f32) -> [f32; N] {
    let n = t.len();
    let up = t[n - 1][0] > t[0][0];
    let i = (1..n - 1).find(|&i| if up { x < t[i][0] } else { x > t[i][0] }).unwrap_or(n - 1);
    let (a, c) = (t[i - 1], t[i]);
    let (p, q) = (t[i.saturating_sub(2)], t[(i + 1).min(n - 1)]);
    let w = c[0] - a[0];
    let s = ((x - a[0]) / w).clamp(0.0, 1.0);
    std::array::from_fn(|k| {
        let slope = |l: [f32; N], r: [f32; N]| if (r[0] - l[0]).abs() < 1e-6 { 0.0 } else { (r[k] - l[k]) / (r[0] - l[0]) };
        // No overshoot: flat where the curve turns round
        let own = slope(a, c);
        let lim = |m: f32| if m * own <= 0.0 { 0.0 } else { m.abs().min(2.5 * own.abs()) * own.signum() };
        let (m0, m1) = (if i > 1 { lim(slope(p, c)) } else { own }, if i < n - 1 { lim(slope(a, q)) } else { own });
        let (s2, s3) = (s * s, s * s * s);
        a[k] * (2.0 * s3 - 3.0 * s2 + 1.0) + m0 * w * (s3 - 2.0 * s2 + s) + c[k] * (3.0 * s2 - 2.0 * s3) + m1 * w * (s3 - s2)
    })
}

/// A round bar.
fn bar(b: &mut VoxelActorBuilder, a: V3, c: V3, r: f32, sides: usize, col: V3, flag: f32) {
    let d = unit(sub(c, a));
    let x = unit(cross(d, if d[1].abs() < 0.8 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] }));
    let y = cross(d, x);
    let n = |k: usize| {
        let (s, c) = (k as f32 * std::f32::consts::TAU / sides as f32).sin_cos();
        [x[0] * c + y[0] * s, x[1] * c + y[1] * s, x[2] * c + y[2] * s]
    };
    for k in 0..sides {
        let (p, q) = (n(k), n(k + 1));
        let off = |o: V3, n: V3| [o[0] + n[0] * r, o[1] + n[1] * r, o[2] + n[2] * r];
        b.push_smooth([off(a, p), off(a, q), off(c, q), off(c, p)], [p, q, q, p], col, flag);
    }
    let face = |o: V3| (0..sides).map(|k| { let n = n(k); [o[0] + n[0] * r, o[1] + n[1] * r, o[2] + n[2] * r] }).collect::<Vec<_>>();
    plate(b, &face(c), d, col, flag);
    plate(b, &face(a), [-d[0], -d[1], -d[2]], col, flag);
}

/// A turned shape along +Z around `(cx, cy)`, through `(z, radius)`.
fn turned(b: &mut VoxelActorBuilder, (cx, cy): (f32, f32), prof: &[[f32; 2]], sides: usize, col: V3, flag: f32, inwards: bool) {
    for w in prof.windows(2) {
        let (dz, dr) = (w[1][0] - w[0][0], w[1][1] - w[0][1]);
        let l = dz.hypot(dr).max(1e-6) * if inwards { -1.0 } else { 1.0 };
        for k in 0..sides {
            let at = |k: usize| (k as f32 * std::f32::consts::TAU / sides as f32).sin_cos();
            let ((s0, c0), (s1, c1)) = (at(k), at(k + 1));
            let p = |q: [f32; 2], s: f32, c: f32| [cx + q[1] * c, cy + q[1] * s, q[0]];
            let n = |s: f32, c: f32| [c * dz.abs() / l, s * dz.abs() / l, -dr * dz.signum() / l];
            b.push_smooth([p(w[0], s0, c0), p(w[1], s0, c0), p(w[1], s1, c1), p(w[0], s1, c1)], [n(s0, c0), n(s0, c0), n(s1, c1), n(s1, c1)], col, flag);
        }
    }
}

fn disc(b: &mut VoxelActorBuilder, (cx, cy, z): (f32, f32, f32), r: f32, ahead: f32, col: V3, flag: f32) {
    let p: Vec<V3> = (0..16).map(|k| { let (s, c) = (k as f32 * std::f32::consts::TAU / 16.0).sin_cos(); [cx + c * r, cy + s * r, z] }).collect();
    plate(b, &p, [0.0, 0.0, ahead], col, flag);
}

/// Dashboard, dials and steering wheel, seen from the seat at `dx`. `y` is the top of the board, `z` its middle.
fn cockpit(b: &mut VoxelActorBuilder, hw: f32, dx: f32, y: f32, z: f32) {
    use std::f32::consts::{PI, TAU};
    let suede = [0.050, 0.050, 0.055];
    let back = [0.0, 0.0, -1.0];
    // The board: from the windscreen over a rounded edge down to the knees
    let edge: [[f32; 3]; 9] = [[0.0, 0.12, -0.03], [1.0, 0.02, -0.005], [2.0, -0.08, -0.012], [3.0, -0.125, -0.035], [4.0, -0.140, -0.070], [5.0, -0.125, -0.120], [6.0, -0.105, -0.19], [7.0, -0.09, -0.28], [8.0, -0.02, -0.36]];
    let board = |x: f32, t: f32| { let [_, dz, dy] = row(&edge, t); [x, y + dy, z + dz + 0.05 * (x / hw).powi(2)] };
    wrap(b, &board, &steps(-hw, hw, 8), &steps(0.0, 8.0, 14), &|x, _| [x, y - 0.20, z + 0.10], (suede, 0.0, 0.0), &all);
    wrap(b, &board, &steps(-hw, hw, 8), &[4.75, 5.0, 5.25], &|x, _| [x, y - 0.20, z + 0.10], ([0.42, 0.05, 0.04], 0.0, 0.002), &all);
    let face = z - 0.118;
    // A hood over the dials
    let hood = |a: f32, v: f32| { let (s, c) = a.sin_cos(); [dx + 0.215 * c, y - 0.020 + (0.122 + 0.012 * v) * s.max(0.0).powf(0.6), z - 0.155 + 0.16 * v] };
    wrap(b, &hood, &steps(0.0, PI, 14), &[0.0, 0.5, 1.0], &|_, v| [dx, y - 0.05, z - 0.155 + 0.16 * v], (suede, 0.0, 0.0), &all);
    let under = |a: f32, v: f32| { let p = hood(a, v); [dx + (p[0] - dx) * 0.965, p[1] - 0.006, p[2]] };
    for w in steps(0.0, PI, 14).windows(2) {
        let q = [under(w[0], 0.0), under(w[0], 0.9), under(w[1], 0.9), under(w[1], 0.0)];
        plate(b, &q, [-(0.5 * (w[0] + w[1])).cos(), -(0.5 * (w[0] + w[1])).sin(), 0.0], BLACK, 0.0);
        plate(b, &[under(w[0], 0.0), hood(w[0], 0.0), hood(w[1], 0.0), under(w[1], 0.0)], back, [0.09, 0.09, 0.10], 0.0);
    }
    let zd = z - 0.03;
    plate(b, &steps(0.0, PI, 14).iter().map(|&a| { let p = under(a, 0.8); [p[0], p[1], zd] }).collect::<Vec<_>>(), back, BLACK, 0.0);
    // Dials: ring, marks, needle
    for (cx, r, turn, n) in [(dx - 0.090f32, 0.052f32, 2.3f32, 10usize), (dx + 0.090, 0.052, 3.1, 12), (dx, 0.030, 1.2, 6)] {
        let cy = y + if r < 0.04 { 0.058 } else { 0.036 };
        turned(b, (cx, cy), &[[zd - 0.010, r], [zd - 0.012, r + 0.004], [zd, r + 0.005]], 18, STEEL, 0.0, false);
        disc(b, (cx, cy, zd - 0.004), r, -1.0, [0.020, 0.022, 0.026], 0.0);
        for k in 0..=n {
            let a = -0.7 + (PI + 1.4) * k as f32 / n as f32;
            let (s, c) = a.sin_cos();
            let hot = k + 2 > n;
            let at = |q: f32, w: f32| [cx + c * q - s * w, cy + s * q + c * w, zd - 0.007];
            let w = if k % 2 == 0 { 0.0016 } else { 0.0009 };
            plate(b, &[at(r * 0.78, -w), at(r * 0.94, -w), at(r * 0.94, w), at(r * 0.78, w)], back, if hot { [1.0, 0.12, 0.06] } else { [0.85, 0.88, 0.92] }, 1.0);
        }
        let (s, c) = turn.sin_cos();
        let at = |q: f32, w: f32| [cx + c * q - s * w, cy + s * q + c * w, zd - 0.010];
        plate(b, &[at(-0.008, -0.002), at(r * 0.82, -0.0007), at(r * 0.82, 0.0007), at(-0.008, 0.002)], back, [1.0, 0.24, 0.05], 1.0);
        turned(b, (cx, cy), &[[zd - 0.014, 0.0], [zd - 0.013, 0.006], [zd - 0.006, 0.007]], 8, BLACK, 0.0, false);
    }
    // Middle: a screen with the way ahead, switches under covers, knobs
    b.add_box(-0.125, 0.125, y - 0.150, y + 0.022, face - 0.030, face + 0.06, [0.045, 0.046, 0.050], 0.0);
    b.add_box(-0.112, 0.112, y - 0.138, y + 0.010, face - 0.033, face - 0.028, [0.030, 0.075, 0.065], 1.0);
    let line = |b: &mut VoxelActorBuilder, p: &[[f32; 2]], w: f32, col: V3| {
        for q in p.windows(2) {
            let (dx, dy) = (q[1][0] - q[0][0], q[1][1] - q[0][1]);
            let l = dx.hypot(dy);
            let (nx, ny) = (-dy / l * w, dx / l * w);
            let at = |p: [f32; 2], s: f32| [p[0] + nx * s, y + p[1] + ny * s, face - 0.0345];
            plate(b, &[at(q[0], -1.0), at(q[1], -1.0), at(q[1], 1.0), at(q[0], 1.0)], back, col, 1.0);
        }
    };
    line(b, &[[-0.108, -0.09], [-0.02, -0.075], [0.03, -0.02], [0.105, -0.005]], 0.0022, [0.18, 0.34, 0.32]);
    line(b, &[[-0.07, 0.006], [-0.055, -0.05], [-0.075, -0.135]], 0.0022, [0.18, 0.34, 0.32]);
    line(b, &[[0.0, -0.134], [0.002, -0.095], [0.03, -0.055], [0.03, -0.02], [0.05, 0.006]], 0.0036, [0.98, 0.70, 0.16]);
    line(b, &[[-0.007, -0.124], [0.0, -0.106], [0.007, -0.124]], 0.0024, [0.95, 0.97, 1.0]);
    b.add_box(-0.17, 0.17, y - 0.30, y - 0.170, face - 0.008, face + 0.06, [0.10, 0.105, 0.112], 0.0);
    for k in 0..6 {
        let x = -0.135 + 0.054 * k as f32;
        b.add_box(x - 0.016, x + 0.016, y - 0.215, y - 0.190, face - 0.012, face, BLACK, 0.0);
        bar(b, [x, y - 0.203, face - 0.010], [x, y - 0.193, face - 0.036], 0.0045, 6, STEEL, 0.0);
        disc(b, (x, y - 0.180, face - 0.009), 0.004, -1.0, if k % 3 == 0 { [0.2, 1.0, 0.4] } else { [1.0, 0.5, 0.1] }, 1.0);
    }
    for k in 0..3 {
        let x = -0.10 + 0.10 * k as f32;
        turned(b, (x, y - 0.262), &[[face - 0.036, 0.0], [face - 0.035, 0.015], [face - 0.008, 0.018]], 12, [0.16, 0.165, 0.175], 0.0, false);
    }
    // Vents
    for x in [-hw + 0.13, -0.24, 0.0f32.max(dx - 0.30) + 0.02, hw - 0.12] {
        let zq = z - 0.128 + 0.05 * (x / hw).powi(2);
        turned(b, (x, y - 0.110), &[[zq - 0.014, 0.036], [zq - 0.018, 0.042], [zq + 0.02, 0.046]], 16, [0.42, 0.43, 0.45], 0.0, false);
        disc(b, (x, y - 0.110, zq - 0.008), 0.037, -1.0, BLACK, 0.0);
        for k in 0..3 {
            let q = -0.016 + 0.016 * k as f32;
            b.add_box(x - 0.032, x + 0.032, y - 0.111 + q, y - 0.108 + q, zq - 0.013, zq - 0.006, [0.14, 0.145, 0.15], 0.0);
        }
    }
    // The wheel leans away at the top; its rim is a ring with grips
    let (wy, wz, tilt) = (y - 0.095, z - 0.25, 0.42f32);
    let lay = |r: f32, a: f32, out: f32| [dx + r * a.cos(), wy + r * a.sin() * tilt.cos() + out * tilt.sin(), wz + r * a.sin() * tilt.sin() - out * tilt.cos()];
    let radius = 0.172f32;
    let rim = |a: f32, q: f32| {
        let grip = 0.0145 + 0.0030 * (1.0 - ramp(0.10, 0.42, ((a - 0.30).sin().abs() - 0.05).abs()));
        // Flat at the bottom
        let r = radius.min(0.140 / (-a.sin()).max(0.01)) + grip * q.cos();
        lay(r, a, grip * q.sin())
    };
    let core = |a: f32, _: f32| lay(radius.min(0.140 / (-a.sin()).max(0.01)), a, 0.0);
    wrap(b, &rim, &steps(0.0, TAU, 36), &steps(0.0, TAU, 8), &core, ([0.060, 0.058, 0.058], 0.0, 0.0), &all);
    wrap(b, &rim, &[0.5 * PI - 0.07, 0.5 * PI, 0.5 * PI + 0.07], &steps(0.0, TAU, 8), &core, ([0.95, 0.72, 0.08], 0.0, 0.0012), &all);
    for (a, w) in [(0.10f32, 0.018f32), (PI - 0.10, 0.018), (1.5 * PI, 0.022)] {
        let (s, c) = a.sin_cos();
        let at = |r: f32, k: f32, out: f32| {
            let (px, py) = (r * c - s * k, r * s + c * k);
            [dx + px, wy + py * tilt.cos() + out * tilt.sin(), wz + py * tilt.sin() - out * tilt.cos()]
        };
        let far = if s < -0.5 { 0.136 } else { 0.166 };
        plate(b, &[at(0.03, -w * 1.5, 0.004), at(far, -w, 0.004), at(far, w, 0.004), at(0.03, w * 1.5, 0.004)], back, [0.30, 0.31, 0.33], 0.0);
        for q in [0.075f32, 0.11] {
            plate(b, &(0..8).map(|k| { let t = k as f32 * TAU / 8.0; at(q + 0.007 * t.cos(), 0.007 * t.sin(), 0.006) }).collect::<Vec<_>>(), back, if q < 0.1 { BLACK } else { [0.65, 0.10, 0.06] }, 0.0);
        }
    }
    let hub = |a: f32, v: f32| lay(0.046 * (1.0 - v * v).max(0.0).sqrt(), a, 0.004 + 0.022 * v);
    wrap(b, &hub, &steps(0.0, TAU, 14), &[0.0, 0.5, 0.8, 0.99], &|_, _| lay(0.0, 0.0, -0.03), ([0.055, 0.055, 0.060], 0.0, 0.0), &all);
    plate(b, &(0..10).map(|k| lay(0.014, k as f32 * TAU / 10.0, 0.0268)).collect::<Vec<_>>(), back, [0.80, 0.62, 0.20], 0.0);
    bar(b, lay(0.0, 0.0, 0.0), [dx, y - 0.13, z + 0.02], 0.030, 10, BLACK, 0.0);
    for m in [-1.0f32, 1.0] {
        bar(b, lay(0.02, if m > 0.0 { 0.0 } else { PI }, -0.045), lay(0.150, if m > 0.0 { 0.22 } else { PI - 0.22 }, -0.040), 0.0065, 6, [0.10, 0.10, 0.11], 0.0);
    }
}

/// A rally car, 4.6 m long, with blistered arches and a wing on struts. Hubs, door and seats are where `CRAFT_GLSL` and
/// the camera expect them.
pub(crate) fn rally() -> Mesh {
    let mut b = VoxelActorBuilder::new();
    let gold = [0.88, 0.74, 0.22];
    let (z0, z1) = (-2.20f32, 2.22f32);
    let wheels = [(-1.38f32, 0.40f32, 0.475f32), (1.38, 0.40, 0.475)];
    let (d0, d1) = (-0.86f32, 0.62f32);

    let top = |z: f32| 0.985 - 0.17 * ramp(1.00, 2.25, z).powf(1.6) - 0.03 * ramp(1.5, 2.2, -z);
    let wide = |z: f32| 0.965 - 0.13 * ramp(1.55, 2.25, z).powf(2.0) - 0.08 * ramp(1.65, 2.2, -z).powf(2.0);
    let bow = |v: f32| if v < 0.62 { 1.0 - 0.055 * (1.0 - v / 0.62).powi(2) } else { 1.0 - 0.05 * ((v - 0.62) / 0.38).powi(2) };
    // How far the arches stand out
    let blister = |z: f32, y: f32| {
        let s = wheels.iter().map(|w| 1.0 - ramp(0.44, 0.74, (z - w.0).abs())).fold(0.0, f32::max);
        let t = 1.0 - ramp(0.78, 0.97, y).powi(2);
        0.185 * s * s * (3.0 - 2.0 * s) * t
    };
    let skin = |m: f32| move |z: f32, y: f32| [m * (wide(z) * bow(((y - 0.25) / (top(z) - 0.25)).max(0.0)) + blister(z, y)), y, z];
    // The flank between the arches and the belt; its slope is that of the whole skin
    let flank = |b: &mut VoxelActorBuilder, m: f32, zs: &[f32], vs: &[f32], flag: f32, skip: &dyn Fn(f32) -> bool| {
        let at = |z: f32, v: f32| {
            let y0 = lower_edge(z, 0.27, &wheels);
            let y = y0 + (top(z) - y0) * v;
            let n = unit(cross(sub(skin(m)(z + 0.01, y), skin(m)(z - 0.01, y)), sub(skin(m)(z, y + 0.01), skin(m)(z, y - 0.01))));
            (skin(m)(z, y), if n[0] * m < 0.0 { [-n[0], -n[1], -n[2]] } else { n })
        };
        for z in zs.windows(2).filter(|z| !skip(0.5 * (z[0] + z[1]))) {
            for v in vs.windows(2) {
                let c = [at(z[0], v[0]), at(z[1], v[0]), at(z[1], v[1]), at(z[0], v[1])];
                b.push_smooth(c.map(|c| c.0), c.map(|c| c.1), PAINT, flag);
            }
        }
    };
    let zs = stations(z0, z1, &wheels, &[d0, d1, -0.72, 0.74, 0.0, -2.06, 2.08], 14, 10);
    let vs = [0.0, 0.16, 0.34, 0.52, 0.66, 0.78, 0.88, 0.95, 1.0];
    for m in [-1.0f32, 1.0] {
        let out = [m, 0.0, 0.0];
        flank(&mut b, m, &zs, &vs, -1.0, &|z| m > 0.0 && z > d0 && z < d1);
        let (skirt, paint) = if m > 0.0 { (-16.0, DOOR) } else { (0.0, -1.0) };
        if m > 0.0 {
            flank(&mut b, m, &[d0 + 0.01, -0.70, -0.45, -0.1, 0.25, 0.46, d1 - 0.01], &vs, paint, &|_| false);
        }
        // Black lips around the arches
        for w in wheels {
            let lip = |t: f32, v: f32| {
                let (s, c) = t.sin_cos();
                let r = w.2 - 0.004 + 0.045 * v;
                let (z, y) = (w.0 + r * c, w.1 + r * s);
                let p = skin(m)(z.clamp(z0, z1), y.max(0.27));
                [p[0] + m * 0.012, y, z]
            };
            sheet(&mut b, &lip, &steps(-0.12, std::f32::consts::PI + 0.12, 14), &[0.0, 1.0], out, (CARBON, 0.0, 0.0), &all);
            wheel_house(&mut b, w, m * 0.58, m * 1.08);
        }
        // Skirts, mud flaps, stripes, a white field for the number, seams and handle
        sheet(&mut b, &skin(m), &[-0.84, -0.4, 0.1, 0.84], &[0.27, 0.36], out, (CARBON, 0.0, 0.010), &all);
        b.add_box(m.min(m * 1.13), m.max(m * 1.13), 0.14, 0.44, -1.94, -1.92, [0.62, 0.05, 0.05], 0.0);
        b.add_box(m.min(m * 1.13), m.max(m * 1.13), 0.16, 0.42, 0.84, 0.86, [0.62, 0.05, 0.05], 0.0);
        for (y, h) in [(0.455f32, 0.055f32), (0.545, 0.022)] {
            sheet(&mut b, &skin(m), &[d0 + 0.02, -0.5, -0.1, 0.3, d1 - 0.02], &[y, y + h], out, (WHITE, skirt, 0.004), &all);
        }
        let badge = |a: f32, r: f32| skin(m)(-0.12 + 0.155 * r * a.cos(), 0.745 + 0.135 * r * a.sin());
        sheet(&mut b, &badge, &steps(0.0, std::f32::consts::TAU, 18), &[0.02, 1.0], out, (WHITE, skirt, 0.005), &all);
        for (y0, y1, za, zc) in [(0.80f32, 0.83f32, -0.17f32, -0.07f32), (0.73, 0.76, -0.17, -0.07), (0.66, 0.69, -0.17, -0.07), (0.66, 0.83, -0.08, -0.05), (0.73, 0.83, -0.19, -0.16)] {
            sheet(&mut b, &skin(m), &[za, zc], &[y0, y1], out, (BLACK, skirt, 0.008), &all);
        }
        for z in [d0, d1] {
            sheet(&mut b, &skin(m), &[z - 0.007, z + 0.007], &[0.37, 0.55, 0.75, 0.97], out, (BLACK, 0.0, 0.003), &all);
        }
        let x = m * 0.94;
        b.add_box(x - 0.03, x + 0.03, 0.865, 0.892, -0.74, -0.58, CARBON, skirt);
        // Vent behind the front wheel, lamps seen from the side
        for k in 0..3 {
            let z = 0.72 + 0.045 * k as f32;
            sheet(&mut b, &skin(m), &[z, z + 0.022], &[0.62, 0.76], out, (BLACK, 0.0, 0.006), &all);
        }
        sheet(&mut b, &skin(m), &[2.02, 2.12, 2.21], &[0.64, 0.75], out, (HEAD, 1.0, 0.006), &all);
        sheet(&mut b, &skin(m), &[-2.19, -2.10, -2.0], &[0.70, 0.84], out, (TAIL, 2.0, 0.006), &all);
        // Mirror
        bar(&mut b, [m * 0.90, 0.99, 0.50], [m * 1.02, 1.05, 0.50], 0.018, 6, CARBON, skirt);
        turned(&mut b, (m * 1.07, 1.07), &[[0.45, 0.085], [0.50, 0.080], [0.56, 0.045], [0.575, 0.0]], 10, PAINT, paint, false);
        disc(&mut b, (m * 1.07, 1.07, 0.451), 0.082, -1.0, GLASS, if m > 0.0 { DOOR_GLASS } else { 0.0 });
    }

    // Bonnet with scoop and stripes, tail
    let lid = |u: f32, z: f32| [u * wide(z) * bow(1.0), top(z) + 0.060 * (1.0 - u.powi(4)), z];
    let us = [-1.0f32, -0.93, -0.80, -0.5, 0.0, 0.5, 0.80, 0.93, 1.0];
    let upw = [0.0, 1.0, 0.0];
    sheet(&mut b, &lid, &us, &steps(0.86, z1, 7), upw, (PAINT, -1.0, 0.0), &all);
    sheet(&mut b, &lid, &us, &steps(z0, -1.72, 3), upw, (PAINT, -1.0, 0.0), &all);
    // Below its near edge nobody looks through to the road
    let cowl = |u: f32, v: f32| { let p = lid(u, 0.87); [p[0], 0.94 + (p[1] - 0.94) * v, 0.87] };
    sheet(&mut b, &cowl, &us, &[0.0, 1.0], [0.0, 0.0, -1.0], (BLACK, 0.0, 0.0), &all);
    for u in [-0.80f32, 0.80] {
        sheet(&mut b, &lid, &[u - 0.006, u + 0.006], &steps(1.06, 2.15, 5), upw, (BLACK, 0.0, 0.003), &all);
    }
    for m in [-1.0f32, 1.0] {
        let (a, c) = if m > 0.0 { (0.10f32, 0.27f32) } else { (-0.27, -0.10) };
        sheet(&mut b, &lid, &[a, c], &steps(1.02, z1, 6), upw, (WHITE, 0.0, 0.004), &all);
        sheet(&mut b, &lid, &[a, c], &steps(z0, -1.95, 2), upw, (WHITE, 0.0, 0.004), &all);
        // Slats and pins
        for k in 0..4 {
            let z = 1.50 + 0.07 * k as f32;
            let (a, c) = if m > 0.0 { (0.40f32, 0.66f32) } else { (-0.66, -0.40) };
            sheet(&mut b, &lid, &[a, c], &[z, z + 0.035], upw, (BLACK, 0.0, 0.005), &all);
        }
        b.add_box(m * 0.62 - 0.03, m * 0.62 + 0.03, 0.88, 0.918, 2.02, 2.08, STEEL, 0.0);
    }
    let hump = |u: f32, z: f32| [0.33 * u, top(z) + 0.045 + (0.105 * ramp(1.02, 1.42, z)) * (1.0 - u.powi(6)), z];
    sheet(&mut b, &hump, &[-1.0, -0.92, -0.75, 0.0, 0.75, 0.92, 1.0], &steps(1.02, 1.44, 4), upw, (PAINT, -1.0, 0.0), &all);
    let mouth = |u: f32, v: f32| [0.33 * u, top(1.44) + 0.045 + 0.105 * v * (1.0 - u.powi(6)), 1.44];
    sheet(&mut b, &mouth, &[-0.98, -0.8, 0.0, 0.8, 0.98], &[0.0, 1.0], [0.0, 0.0, 1.0], (BLACK, 0.0, 0.0), &all);

    // Front and back
    for m in [1.0f32, -1.0] {
        let zq = if m > 0.0 { z1 } else { z0 };
        let nose = move |u: f32, v: f32| {
            let t = top(zq) + 0.060 * (1.0 - u.powi(4));
            [u * (wide(zq) * bow(v) + blister(zq, 0.25 + 0.6 * v)), 0.27 + (t - 0.27) * v, zq + m * 0.15 * (1.0 - u.powi(4)) * (1.0 - (2.0 * v - 1.0).powi(4))]
        };
        let out = [0.0, 0.0, m];
        sheet(&mut b, &nose, &[-1.0, -0.96, -0.88, -0.74, -0.5, -0.2, 0.2, 0.5, 0.74, 0.88, 0.96, 1.0], &[0.0, 0.05, 0.14, 0.32, 0.5, 0.68, 0.86, 0.95, 1.0], out, (PAINT, -1.0, 0.0), &all);
        if m > 0.0 {
            // Wide mouth with a mesh, brake ducts, thin upper grille
            sheet(&mut b, &nose, &steps(-0.52, 0.52, 6), &[0.13, 0.26, 0.42], out, (BLACK, 0.0, 0.006), &all);
            for v in [0.19f32, 0.26, 0.33, 0.385] {
                sheet(&mut b, &nose, &steps(-0.50, 0.50, 6), &[v - 0.006, v + 0.006], out, ([0.16, 0.17, 0.18], 0.0, 0.012), &all);
            }
            sheet(&mut b, &nose, &steps(-0.50, 0.50, 6), &[0.68, 0.80], out, (BLACK, 0.0, 0.006), &all);
            sheet(&mut b, &nose, &steps(-0.48, 0.48, 6), &[0.733, 0.747], out, (STEEL, 0.0, 0.012), &all);
            for s in [-1.0f32, 1.0] {
                let u = |a: f32, c: f32, n: usize| if s > 0.0 { steps(a, c, n) } else { steps(-c, -a, n) };
                sheet(&mut b, &nose, &u(0.64, 0.86, 3), &[0.15, 0.36], out, (BLACK, 0.0, 0.006), &all);
                sheet(&mut b, &nose, &u(0.56, 0.995, 5), &[0.64, 0.75, 0.86], out, (BLACK, 0.0, 0.004), &all);
                sheet(&mut b, &nose, &u(0.61, 0.75, 2), &[0.68, 0.82], out, (HEAD, 1.0, 0.010), &all);
                sheet(&mut b, &nose, &u(0.80, 0.94, 2), &[0.69, 0.82], out, (HEAD, 1.0, 0.010), &all);
            }
            // Four round lamps on a bar
            bar(&mut b, [-0.62, 0.70, 2.42], [0.62, 0.70, 2.42], 0.016, 6, CARBON, 0.0);
            for x in [-0.48f32, -0.17, 0.17, 0.48] {
                turned(&mut b, (x, 0.80), &[[2.40, 0.03], [2.42, 0.075], [2.47, 0.112], [2.52, 0.118]], 14, CARBON, 0.0, false);
                disc(&mut b, (x, 0.80, 2.515), 0.105, 1.0, HEAD, 1.0);
                b.add_box(x - 0.014, x + 0.014, 0.69, 0.76, 2.41, 2.44, CARBON, 0.0);
            }
            bar(&mut b, [0.62, 0.40, 2.30], [0.62, 0.40, 2.45], 0.03, 8, [0.80, 0.06, 0.05], 0.0);
        } else {
            sheet(&mut b, &nose, &steps(-0.78, 0.78, 7), &[0.03, 0.12, 0.24], out, (CARBON, 0.0, 0.006), &all);
            sheet(&mut b, &nose, &steps(-0.24, 0.24, 2), &[0.38, 0.54], out, ([0.84, 0.85, 0.82], 0.0, 0.012), &all);
            sheet(&mut b, &nose, &steps(-0.56, 0.56, 6), &[0.755, 0.800], out, (BLACK, 0.0, 0.006), &all);
            for s in [-1.0f32, 1.0] {
                let u = |a: f32, c: f32, n: usize| if s > 0.0 { steps(a, c, n) } else { steps(-c, -a, n) };
                sheet(&mut b, &nose, &u(0.56, 0.995, 5), &[0.62, 0.74, 0.86], out, (BLACK, 0.0, 0.004), &all);
                sheet(&mut b, &nose, &u(0.60, 0.97, 4), &[0.65, 0.83], out, (TAIL, 2.0, 0.010), &all);
                let x = s * 0.40;
                turned(&mut b, (x, 0.33), &[[-2.46, 0.062], [-2.44, 0.068], [-2.2, 0.066]], 12, STEEL, 0.0, false);
                disc(&mut b, (x, 0.33, -2.452), 0.060, -1.0, BLACK, 0.0);
                // Fins under the bumper
                for f in [0.12f32, 0.62] {
                    b.add_box(s * f - 0.012, s * f + 0.012, 0.18, 0.36, -2.42, -2.05, CARBON, 0.0);
                }
            }
            b.add_box(-0.80, 0.80, 0.24, 0.27, -2.32, -1.95, CARBON, 0.0);
        }
    }
    // Splitter
    let lip = |u: f32, v: f32| [u * (0.98 - 0.05 * v), 0.225, 2.02 + v * (0.46 - 0.16 * u.powi(4))];
    sheet(&mut b, &lip, &steps(-1.0, 1.0, 10), &[0.0, 1.0], upw, (CARBON, 0.0, 0.0), &all);
    let edge = |u: f32, v: f32| [u * 0.93, 0.19 + 0.036 * v, 2.48 - 0.16 * u.powi(4)];
    sheet(&mut b, &edge, &steps(-1.0, 1.0, 10), &[0.0, 1.0], [0.0, 0.0, 1.0], (CARBON, 0.0, 0.0), &all);

    // Wing: two blades between end plates, on swan necks
    let blade = |b: &mut VoxelActorBuilder, z: f32, y: f32, chord: f32, tilt: f32| {
        let f = |x: f32, t: f32| {
            // Around the profile, from the back edge over the upper side
            let s = (1.0 - (t * std::f32::consts::PI).cos()) * 0.5;
            let c = if t <= 1.0 { s } else { (1.0 - ((2.0 - t) * std::f32::consts::PI).cos()) * 0.5 };
            let th = 0.075 * (1.48 * c.max(0.0).sqrt() - 0.63 * c - 1.76 * c * c + 1.42 * c.powi(3) - 0.51 * c.powi(4)).max(0.0);
            let (lz, ly) = (chord * (0.5 - c), chord * (if t <= 1.0 { th } else { -th } * 1.4 - 0.10 * (c * (1.0 - c))));
            [x, y + ly * tilt.cos() - lz * tilt.sin(), z + lz * tilt.cos() + ly * tilt.sin()]
        };
        wrap(b, &f, &[-1.04, 0.0, 1.04], &steps(0.004, 1.996, 14), &|_, _| [0.0, y, z], (CARBON, 0.0, 0.0), &all);
    };
    blade(&mut b, -2.00, 1.50, 0.34, 0.12);
    blade(&mut b, -2.20, 1.575, 0.16, 0.42);
    for m in [-1.0f32, 1.0] {
        let x = m * 1.05;
        for (w, col, flag) in [(m, PAINT, -1.0), (-m, CARBON, 0.0)] {
            plate(&mut b, &[[x + w * 0.008, 1.36, -1.86], [x + w * 0.008, 1.52, -1.78], [x + w * 0.008, 1.64, -2.10], [x + w * 0.008, 1.64, -2.32], [x + w * 0.008, 1.38, -2.26]], [w, 0.0, 0.0], col, flag);
        }
        for q in [[1.0f32, -1.98f32, 1.24, -2.06], [1.24, -2.06, 1.47, -2.02]] {
            bar(&mut b, [m * 0.58, q[0], q[1]], [m * 0.58, q[2], q[3]], 0.024, 6, CARBON, 0.0);
        }
    }

    // Upper half
    let (belt, roof) = (0.975f32, 1.495f32);
    let part = |y: f32| (y - belt) / (roof - belt);
    let lean = |y: f32| 0.905 - 0.175 * part(y);
    let zf = |y: f32| 1.02 - 0.66 * part(y);
    let zb = |y: f32| -1.92 + 0.44 * part(y);
    for m in [-1.0f32, 1.0] {
        let at = |z: f32, y: f32, off: f32| [m * (lean(y) + off), y, z];
        let out = [m, 0.0, 0.0];
        let (g0, g1) = (belt + 0.03, roof - 0.045);
        let ahead = if m > 0.0 { d0 } else { zf(belt) };
        plate(&mut b, &[at(zb(belt), belt, 0.0), at(ahead, belt, 0.0), at(if m > 0.0 { d0 } else { zf(roof) }, roof, 0.0), at(zb(roof), roof, 0.0)], out, PAINT, -1.0);
        plate(&mut b, &[at(zb(g0) + 0.36, g0, 0.004), at(d0 - 0.05, g0, 0.004), at(d0 - 0.05, g1, 0.004), at(zb(g1) + 0.20, g1, 0.004)], out, GLASS, 0.0);
        let y6 = belt + (1.02 - d1) / 0.66 * (roof - belt);
        let (frame, pane) = if m > 0.0 { (-16.0, DOOR_GLASS) } else { (0.0, 0.0) };
        if m > 0.0 {
            plate(&mut b, &[at(d0 + 0.01, belt, 0.0), at(d1, belt, 0.0), at(d1, y6, 0.0), at(zf(roof), roof, 0.0), at(d0 + 0.01, roof, 0.0)], out, BLACK, frame);
            plate(&mut b, &[at(d1, belt, 0.0), at(zf(belt), belt, 0.0), at(d1, y6, 0.0)], out, PAINT, -1.0);
        }
        plate(&mut b, &[at(d0 + 0.05, g0, 0.005), at(d1 - 0.04, g0, 0.005), at(d1 - 0.04, y6 - 0.05, 0.005), at(zf(g1) - 0.06, g1, 0.005), at(d0 + 0.05, g1, 0.005)], out, GLASS, pane);
        // Roll cage, linings
        for (a, c) in [([0.72, 0.42, -0.72], [0.66, 1.44, -0.66]), ([0.66, 1.44, -0.66], [0.66, 1.42, 0.28]), ([0.66, 1.42, 0.28], [0.80, 0.98, 0.72]), ([0.66, 1.44, -0.66], [0.62, 0.60, -1.55]), ([0.70, 0.50, -0.68], [0.72, 0.80, 0.42])] {
            bar(&mut b, [m * a[0], a[1], a[2]], [m * c[0], c[1], c[2]], 0.019, 8, [0.42, 0.43, 0.45], 0.0);
        }
        let (x0, x1) = if m > 0.0 { (0.80, 0.84) } else { (-0.84, -0.80) };
        b.add_box(x0, x1, 0.40, 0.955, -0.84, 0.60, CARBON, if m > 0.0 { -16.0 } else { 0.0 });
        b.add_box(x0, x1, 0.40, 0.955, -1.80, -0.87, CARBON, 0.0);
        let inner = |z: f32, y: f32, d: f32| [m * (lean(y) - 0.02 - d), y, z];
        for (a, c) in [(0.98f32, 0.35f32), (d0 + 0.03, d0 + 0.03)] {
            plate(&mut b, &[inner(a, belt, 0.0), inner(a - 0.06, belt, 0.0), inner(c - 0.06, roof, 0.0), inner(c, roof, 0.0)], [-m, 0.0, 0.0], CARBON, 0.0);
            plate(&mut b, &[inner(a - 0.06, belt, -0.02), inner(a - 0.06, belt, 0.05), inner(c - 0.06, roof, 0.05), inner(c - 0.06, roof, -0.02)], [0.0, 0.0, -1.0], CARBON, 0.0);
        }
    }
    for (z, m, bulge) in [(&zf as &dyn Fn(f32) -> f32, 1.0f32, 0.09f32), (&zb, -1.0, 0.05)] {
        let f = |u: f32, y: f32| [u * lean(y), y, z(y) + m * bulge * (1.0 - u * u)];
        let out = [0.0, 0.3, m];
        sheet(&mut b, &f, &steps(-1.0, 1.0, 8), &[belt - 0.02, 0.5 * (belt + roof), roof], out, (if m > 0.0 { BLACK } else { PAINT }, if m > 0.0 { 0.0 } else { -1.0 }, 0.0), &all);
        let (a, c) = (belt + if m > 0.0 { 0.0 } else { 0.05 }, roof - 0.04);
        sheet(&mut b, &f, &steps(-0.92, 0.92, 8), &[a, 0.5 * (a + c), c], out, (GLASS, 0.0, 0.005), &all);
        if m > 0.0 {
            // Strip against the sun
            sheet(&mut b, &f, &steps(-0.94, 0.94, 8), &[roof - 0.10, roof - 0.01], out, (WHITE, 0.0, 0.008), &all);
        }
    }
    let g = |u: f32, v: f32| {
        let (a, c) = (zb(roof) - 0.05 * (1.0 - u * u), zf(roof) + 0.09 * (1.0 - u * u));
        let q = a + (c - a) * v;
        let rise = ((q - a).min(c - q) / 0.35).clamp(0.0, 1.0);
        [u * lean(roof), roof + 0.055 * (1.0 - u.powi(4)) * rise * (2.0 - rise), q]
    };
    let vs = [0.0, 0.06, 0.13, 0.22, 0.5, 0.72, 0.84, 0.92, 1.0];
    sheet(&mut b, &g, &[-1.0, -0.94, -0.82, -0.5, 0.0, 0.5, 0.82, 0.94, 1.0], &vs, upw, (PAINT, -1.0, 0.0), &all);
    for (a, c) in [(0.10f32, 0.27f32), (-0.27, -0.10)] {
        sheet(&mut b, &g, &[a, c], &vs, upw, (WHITE, 0.0, 0.004), &all);
    }
    // Air for the crew: a scoop on the roof, with aerials behind it
    let duct = |u: f32, z: f32| [0.15 * u, roof + 0.045 + 0.075 * ramp(-0.42, -0.02, z) * (1.0 - u.powi(6)), z];
    sheet(&mut b, &duct, &[-1.0, -0.85, 0.0, 0.85, 1.0], &steps(-0.42, 0.0, 3), upw, (CARBON, 0.0, 0.0), &all);
    let throat = |u: f32, v: f32| [0.15 * u, roof + 0.045 + 0.075 * v * (1.0 - u.powi(6)), 0.0];
    sheet(&mut b, &throat, &[-0.97, -0.8, 0.0, 0.8, 0.97], &[0.0, 1.0], [0.0, 0.0, 1.0], (BLACK, 0.0, 0.0), &all);
    bar(&mut b, [0.34, roof + 0.03, -0.80], [0.30, roof + 0.52, -1.02], 0.006, 5, BLACK, 0.0);
    bar(&mut b, [-0.34, roof + 0.03, -0.80], [-0.32, roof + 0.34, -0.92], 0.006, 5, BLACK, 0.0);
    for x in [-0.60f32, 0.08] {
        plate(&mut b, &[[x, 1.01, 1.085], [x + 0.50, 1.06, 1.03], [x + 0.50, 1.075, 1.015], [x, 1.025, 1.07]], [0.0, 0.5, 1.0], BLACK, 0.0);
    }

    // Inside
    b.add_box(-0.58, 0.58, 0.24, 0.72, 0.72, 2.05, BLACK, 0.0);
    b.add_box(-0.58, 0.58, 0.24, 0.72, -2.10, -0.95, BLACK, 0.0);
    b.add_box(-0.90, 0.90, 0.25, 0.42, -0.92, 0.80, CARBON, 0.0);
    b.add_box(-0.84, 0.84, 0.42, 0.965, 0.60, 0.72, BLACK, 0.0);
    plate(&mut b, &[[-0.88, 0.972, 0.5], [0.88, 0.972, 0.5], [0.88, 0.972, 1.06], [-0.88, 0.972, 1.06]], upw, BLACK, 0.0);
    plate(&mut b, &[[-0.84, 0.74, -1.95], [0.84, 0.74, -1.95], [0.84, 0.74, -0.95], [-0.84, 0.74, -0.95]], upw, BLACK, 0.0);
    plate(&mut b, &[[-0.72, 1.475, -1.45], [0.72, 1.475, -1.45], [0.72, 1.475, 0.44], [-0.72, 1.475, 0.44]], [0.0, -1.0, 0.0], CARBON, 0.0);
    bar(&mut b, [-0.66, 1.44, -0.66], [0.66, 1.44, -0.66], 0.019, 8, [0.42, 0.43, 0.45], 0.0);
    bar(&mut b, [-0.66, 1.42, 0.28], [0.66, 1.42, 0.28], 0.019, 8, [0.42, 0.43, 0.45], 0.0);
    bar(&mut b, [-0.66, 1.42, -0.67], [0.68, 0.50, -0.70], 0.018, 8, [0.42, 0.43, 0.45], 0.0);
    cockpit(&mut b, 0.84, 0.38, 0.985, 0.54);
    for x in [-0.38, 0.38] {
        crate::vehicle_body::car_seat(&mut b, x, 0.64, -0.10, [0.62, 0.12, 0.11]);
        for s in [-0.13, 0.09] {
            b.add_box(x + s, x + s + 0.05, 0.66, 1.12, -0.22, -0.205, [0.12, 0.34, 0.72], 0.0);
        }
    }
    b.add_box(-0.09, 0.09, 0.42, 0.64, -0.50, 0.40, CARBON, 0.0);
    bar(&mut b, [0.0, 0.64, 0.12], [0.02, 0.84, 0.08], 0.014, 6, STEEL, 0.0);
    turned(&mut b, (0.02, 0.86), &[[0.045, 0.0], [0.055, 0.025], [0.08, 0.034], [0.105, 0.025], [0.115, 0.0]], 8, gold, 0.0, false);
    let glass = |a: f32, v: f32| { let (s, c) = a.sin_cos(); [0.12 * c.signum() * c.abs().powf(0.6) * v, 1.385 + 0.034 * s.signum() * s.abs().powf(0.6) * v, 0.40 + 0.03 * (1.0 - v)] };
    wrap(&mut b, &|a, v| { let p = glass(a, 1.0 + 0.0 * v); [p[0] * (1.0 - 0.25 * v), 1.385 + (p[1] - 1.385) * (1.0 - 0.3 * v), 0.40 + 0.035 * v] }, &steps(0.0, std::f32::consts::TAU, 20), &[0.0, 0.5, 1.0], &|_, _| [0.0, 1.385, 0.41], (BLACK, 0.0, 0.0), &all);
    plate(&mut b, &(0..20).map(|k| glass(k as f32 * std::f32::consts::TAU / 20.0, 1.0)).collect::<Vec<_>>(), [0.0, 0.0, -1.0], [0.42, 0.50, 0.56], 0.0);
    bar(&mut b, [0.0, 1.40, 0.42], [0.0, 1.47, 0.40], 0.008, 6, BLACK, 0.0);
    for (x, z, out, flag) in [(-0.98f32, 1.38f32, -1.0f32, -4.0f32), (0.98, 1.38, 1.0, -5.0), (-0.98, -1.38, -1.0, -6.0), (0.98, -1.38, 1.0, -7.0)] {
        crate::wheel::wheel_with(&mut b, [x, 0.38, z], flag, 0.39, 0.27, 0.155, out, crate::wheel::Rim::Ten, gold);
    }
    b.finish()
}

/// A small jet for two, 11.6 m long and 12.4 m wide. Its legs (-14) are out when it is near the ground.
pub(crate) fn jet() -> Mesh {
    use std::f32::consts::{PI, TAU};
    let mut b = VoxelActorBuilder::new();
    let grey = [0.30, 0.32, 0.35];
    let glow = [1.0, 0.62, 0.20];
    // Fuselage: place, half width, top, bottom
    let form: [[f32; 4]; 11] = [
        [-5.70, 0.10, 0.34, 0.10], [-5.20, 0.24, 0.44, -0.04], [-4.20, 0.46, 0.58, -0.24], [-2.80, 0.66, 0.70, -0.42], [-1.00, 0.76, 0.76, -0.52],
        [0.60, 0.78, 0.72, -0.54], [2.40, 0.72, 0.64, -0.50], [3.60, 0.58, 0.47, -0.42], [4.70, 0.38, 0.26, -0.31], [5.50, 0.17, 0.06, -0.20], [5.82, 0.05, -0.04, -0.13],
    ];
    let hull = |z: f32, a: f32| {
        let [_, w, t, u] = row(&form, z);
        let (s, c) = a.sin_cos();
        // Slightly square, widest below the middle
        let q = |x: f32| x.signum() * x.abs().powf(0.88);
        let mid = u + (t - u) * 0.46;
        [w * q(s), if c > 0.0 { mid + (t - mid) * q(c) } else { mid + (mid - u) * q(c) }, z]
    };
    let core = |z: f32, _: f32| { let [_, _, t, u] = row(&form, z); [0.0, 0.5 * (t + u), z] };
    let along: Vec<f32> = [steps(-5.70, -4.2, 4), steps(-4.2, 0.3, 7), steps(0.3, 2.8, 5), steps(2.8, 5.5, 8), vec![5.5, 5.70, 5.82]].concat();
    let along = { let mut v = along; v.dedup_by(|a, b| (*a - *b).abs() < 0.01); v };
    let round = steps(0.0, TAU, 24);
    let well = |z: f32, a: f32| z > 0.35 && z < 2.75 && (a < 0.52 || a > TAU - 0.52);
    let belly = |a: f32| (a - PI).abs() < 0.92;
    wrap(&mut b, &hull, &along, &round, &core, (WHITE, 0.0, 0.0), &|z, a| well(z, a) || belly(a));
    wrap(&mut b, &hull, &along, &steps(PI - 0.92, PI + 0.92, 6), &core, (PAINT, -1.0, 0.0), &all);
    for z in [-5.70f32, 5.82] {
        let ring: Vec<V3> = round[..24].iter().map(|&a| hull(z, a)).collect();
        plate(&mut b, &ring, [0.0, 0.0, z.signum()], if z > 0.0 { STEEL } else { BLACK }, 0.0);
    }
    for m in [-1.0f32, 1.0] {
        let side = |a: f32, c: f32| if m > 0.0 { steps(a, c, 2) } else { steps(TAU - c, TAU - a, 2) };
        // A line along the flank, thin ones around at the joints of the panels, black in front of the canopy
        wrap(&mut b, &hull, &along[2..], &side(1.98, 2.10), &core, (WHITE, 0.0, 0.004), &all);
        wrap(&mut b, &hull, &along[1..], &side(1.30, 1.36), &core, (PAINT, -1.0, 0.004), &all);
        for z in [-3.9f32, -2.2, 3.35, 4.55] {
            let a = if m > 0.0 { steps(0.0, PI - 0.92, 8) } else { steps(PI + 0.92, TAU, 8) };
            wrap(&mut b, &hull, &[z, z + 0.012], &a, &core, ([0.42, 0.43, 0.45], 0.0, 0.003), &all);
        }
        wrap(&mut b, &hull, &steps(2.78, 4.5, 5), &if m > 0.0 { steps(0.0, 0.42, 3) } else { steps(TAU - 0.42, TAU, 3) }, &core, (BLACK, 0.0, 0.004), &all);
    }

    // Cockpit under the canopy
    let rim = |z: f32| row(&form, z);
    b.add_box(-0.42, 0.42, 0.20, 0.24, 0.35, 2.75, BLACK, 0.0);
    for m in [-1.0f32, 1.0] {
        b.add_box((m * 0.42).min(m * 0.46), (m * 0.42).max(m * 0.46), 0.20, 0.64, 0.35, 2.75, grey, 0.0);
    }
    b.add_box(-0.44, 0.44, 0.20, 0.72, 0.33, 0.40, grey, 0.0);
    b.add_box(-0.44, 0.44, 0.20, 0.62, 2.62, 2.75, BLACK, 0.0);
    for z in [0.88f32, 1.68] {
        b.add_box(-0.23, 0.23, 0.30, 0.42, z, z + 0.46, [0.16, 0.15, 0.13], 0.0);
        b.add_box(-0.21, 0.21, 0.40, 0.92, z - 0.10, z + 0.02, [0.16, 0.15, 0.13], 0.0);
        b.add_box(-0.12, 0.12, 0.94, 1.04, z - 0.10, z, [0.24, 0.22, 0.19], 0.0);
        b.add_box(-0.34, 0.34, 0.40, 0.72, z + 0.72, z + 0.82, BLACK, 0.0);
        b.add_box(-0.26, -0.03, 0.50, 0.70, z + 0.71, z + 0.72, [0.20, 0.52, 0.40], 1.0);
        b.add_box(0.03, 0.26, 0.50, 0.70, z + 0.71, z + 0.72, [0.95, 0.55, 0.25], 1.0);
        bar(&mut b, [0.0, 0.24, z + 0.62], [0.0, 0.56, z + 0.56], 0.016, 6, BLACK, 0.0);
    }
    let bubble = |u: f32, a: f32| {
        let z = 0.28 + 2.56 * u;
        let h = (u.max(0.0) / 0.42).min(1.0).powf(0.55).min(((1.0 - u) / 0.58).clamp(0.0, 1.0).powf(0.72));
        let base = rim(z)[2] - 0.10;
        [(0.40 + 0.05 * h) * a.sin(), base + (0.03 + 0.62 * h) * a.cos().max(0.0).powf(0.85), z]
    };
    let us = [0.0f32, 0.03, 0.08, 0.16, 0.27, 0.40, 0.55, 0.70, 0.82, 0.91, 0.97, 1.0];
    let shell = steps(-0.5 * PI + 0.05, 0.5 * PI - 0.05, 12);
    let below = |u: f32, _: f32| [0.0, rim(0.28 + 2.56 * u)[2] - 0.6, 1.56];
    wrap(&mut b, &bubble, &us, &shell, &below, (GLASS, HOOD_GLASS, 0.0), &all);
    for u in [0.03f32, 0.50, 0.66] {
        wrap(&mut b, &bubble, &[u, u + 0.018], &shell, &below, (WHITE, -17.0, 0.006), &all);
    }
    for m in [-1.0f32, 1.0] {
        wrap(&mut b, &bubble, &us, &[m * 0.5 * PI - m * 0.05, m * 0.5 * PI - m * 0.16], &below, (WHITE, -17.0, 0.006), &all);
    }

    // Wings and tail: `t` gives along the span the place of the leading edge, chord, thickness, and which way up is
    let profile = |c: f32| 5.0 * (0.2969 * c.max(0.0).sqrt() - 0.126 * c - 0.3516 * c * c + 0.2843 * c.powi(3) - 0.1036 * c.powi(4)).max(0.0);
    // Round the section: 0..1 above from the back to the front, 1..2 below
    let round_it = |t: f32| if t <= 1.0 { ((1.0 + (t * PI).cos()) * 0.5, 1.0f32) } else { ((1.0 - ((t - 1.0) * PI).cos()) * 0.5, -1.0) };
    let aero = |rows: &'static [[f32; 7]], m: f32| move |s: f32, t: f32| {
        // span, x, y, leading edge, chord, thickness, lean of the upper side
        let [_, x, y, z, c, th, tilt] = row(rows, s);
        let (k, up) = round_it(t.clamp(0.0, 2.0));
        let h = up * profile(k) * th * c;
        [m * (x - h * tilt.sin()), y + h * tilt.cos(), z - k * c]
    };
    const WING: &[[f32; 7]] = &[
        [0.0, 0.40, -0.22, 1.55, 3.05, 0.130, 0.0], [0.12, 1.15, -0.18, 1.02, 2.38, 0.125, 0.05], [0.55, 3.70, -0.04, -0.22, 1.72, 0.105, 0.06], [0.88, 5.72, 0.10, -1.22, 1.20, 0.095, 0.10],
        [0.94, 6.02, 0.20, -1.42, 1.06, 0.090, 0.70], [0.97, 6.14, 0.42, -1.66, 0.88, 0.085, 1.25], [1.0, 6.22, 0.98, -2.14, 0.46, 0.080, 1.42],
    ];
    const TAILPLANE: &[[f32; 7]] = &[[0.0, 0.10, 0.22, -4.05, 1.35, 0.10, 0.0], [0.94, 2.45, 0.30, -4.86, 0.78, 0.09, 0.0], [1.0, 2.60, 0.31, -5.02, 0.56, 0.05, 0.0]];
    const FIN: &[[f32; 7]] = &[[0.0, 0.0, 0.36, -3.10, 2.40, 0.09, 1.5708], [0.2, 0.0, 0.80, -3.66, 1.78, 0.09, 1.5708], [0.94, 0.0, 2.30, -4.72, 0.96, 0.085, 1.5708], [1.0, 0.0, 2.42, -4.90, 0.72, 0.05, 1.5708]];
    let around = steps(0.0, 2.0, 20);
    let spine = |rows: &'static [[f32; 7]], m: f32| move |s: f32, _: f32| { let [_, x, y, z, c, ..] = row(rows, s); [m * x, y, z - 0.42 * c] };
    let tip = |b: &mut VoxelActorBuilder, f: &dyn Fn(f32, f32) -> V3, out: V3, col: V3, flag: f32| {
        let p: Vec<V3> = around[..20].iter().map(|&t| f(1.0, t)).collect();
        plate(b, &p, out, col, flag);
    };
    for m in [-1.0f32, 1.0] {
        let w = aero(WING, m);
        let mid = spine(WING, m);
        let span = [0.0, 0.05, 0.12, 0.30, 0.55, 0.80];
        wrap(&mut b, &w, &span, &around, &mid, (WHITE, 0.0, 0.0), &all);
        wrap(&mut b, &w, &[0.80, 0.86, 0.90, 0.92, 0.94, 0.955, 0.97, 0.985, 1.0], &around, &mid, (PAINT, -1.0, 0.0), &all);
        tip(&mut b, &w, [m, 0.6, 0.0], PAINT, -1.0);
        // Bright leading edge, gaps of flap and aileron, a black walkway
        wrap(&mut b, &w, &[0.12, 0.30, 0.55, 0.80, 0.88], &steps(0.86, 1.14, 4), &mid, (STEEL, 0.0, 0.003), &all);
        for (a, c) in [(0.14f32, 0.50f32), (0.54, 0.84)] {
            for t in [0.335f32, 1.66] {
                wrap(&mut b, &w, &[a, 0.5 * (a + c), c], &[t, t + 0.012], &mid, (grey, 0.0, 0.004), &all);
            }
            for s in [a, c] {
                wrap(&mut b, &w, &[s, s + 0.003], &[0.02, 0.18, 0.335], &mid, (grey, 0.0, 0.004), &all);
            }
        }
        wrap(&mut b, &w, &[0.07, 0.12, 0.16], &steps(0.40, 0.70, 3), &mid, (BLACK, 0.0, 0.004), &all);
        let lamp = if m < 0.0 { [1.0, 0.14, 0.10] } else { [0.12, 0.98, 0.44] };
        wrap(&mut b, &w, &[0.90, 0.92, 0.94], &steps(0.90, 1.10, 3), &mid, (lamp, 1.0, 0.010), &all);
        let t = aero(TAILPLANE, m);
        let mid = spine(TAILPLANE, m);
        wrap(&mut b, &t, &[0.0, 0.5, 0.94, 1.0], &around, &mid, (WHITE, 0.0, 0.0), &all);
        wrap(&mut b, &t, &[0.14, 0.5, 0.92], &[0.36, 0.375], &mid, (grey, 0.0, 0.004), &all);
        tip(&mut b, &t, [m, 0.0, 0.0], WHITE, 0.0);

        // Engine under the wing: pylon, cowling, lip, fan, exhaust
        let (x, y) = (m * 1.65, -0.48);
        let cowl = [[-1.95f32, 0.235f32], [-1.60, 0.315], [-1.0, 0.365], [-0.2, 0.375], [0.45, 0.345], [0.62, 0.315]];
        turned(&mut b, (x, y), &cowl, 20, WHITE, 0.0, false);
        turned(&mut b, (x, y), &[[-0.62, 0.380], [-0.40, 0.383], [-0.18, 0.380]], 20, PAINT, -1.0, false);
        turned(&mut b, (x, y), &[[0.60, 0.322], [0.68, 0.302], [0.70, 0.280], [0.66, 0.262]], 20, STEEL, 0.0, false);
        turned(&mut b, (x, y), &[[0.30, 0.255], [0.67, 0.265]], 20, grey, 0.0, true);
        disc(&mut b, (x, y, 0.30), 0.26, 1.0, BLACK, 0.0);
        for k in 0..12 {
            let a = k as f32 * TAU / 12.0;
            let at = |r: f32, a: f32, z: f32| [x + r * a.cos(), y + r * a.sin(), z];
            plate(&mut b, &[at(0.06, a, 0.315), at(0.25, a - 0.06, 0.315), at(0.25, a + 0.20, 0.335), at(0.06, a + 0.4, 0.335)], [0.0, 0.0, 1.0], [0.34, 0.35, 0.37], 0.0);
        }
        turned(&mut b, (x, y), &[[0.31, 0.075], [0.40, 0.055], [0.47, 0.0]], 10, grey, 0.0, false);
        turned(&mut b, (x, y), &[[-2.30, 0.165], [-1.90, 0.225]], 16, grey, 0.0, false);
        disc(&mut b, (x, y, -1.95), 0.235, -1.0, BLACK, 0.0);
        disc(&mut b, (x, y, -2.29), 0.150, -1.0, glow, 3.0);
        for (s, n) in [(0.045f32, 1.0f32), (-0.045, -1.0)] {
            plate(&mut b, &[[x + s, -0.15, 0.35], [x + s, -0.12, -1.30], [x + s, -0.34, -1.55], [x + s, -0.16, -1.6], [x + s, -0.20, 0.30]], [n, 0.0, 0.0], WHITE, 0.0);
        }
        b.add_box(x - 0.045, x + 0.045, -0.24, -0.10, -1.30, 0.32, WHITE, 0.0);
    }
    let f = aero(FIN, 1.0);
    let mid = spine(FIN, 1.0);
    wrap(&mut b, &f, &[0.0, 0.1, 0.2, 0.5, 0.94, 1.0], &around, &mid, (PAINT, -1.0, 0.0), &all);
    for (a, c) in [(0.60f32, 0.70f32), (0.75, 0.78)] {
        wrap(&mut b, &f, &[a, c], &around, &mid, (WHITE, 0.0, 0.004), &all);
    }
    for t in [0.36f32, 1.63] {
        wrap(&mut b, &f, &[0.12, 0.5, 0.92], &[t, t + 0.014], &mid, (BLACK, 0.0, 0.004), &all);
    }
    turned(&mut b, (0.0, 2.43), &[[-5.66, 0.0], [-5.50, 0.05], [-5.1, 0.055], [-4.95, 0.0]], 10, WHITE, 0.0, false);
    turned(&mut b, (0.0, 2.43), &[[-5.74, 0.0], [-5.70, 0.035], [-5.60, 0.045]], 8, [1.0, 0.96, 0.86], 1.0, false);
    // Beacons, aerials, a tube for the airspeed
    turned(&mut b, (0.0, 0.78), &[[-1.46, 0.0], [-1.42, 0.05], [-1.34, 0.05], [-1.30, 0.0]], 8, [1.0, 0.16, 0.10], 1.0, false);
    plate(&mut b, &[[0.006, 0.74, -2.0], [0.006, 1.02, -2.22], [0.006, 1.02, -2.36], [0.006, 0.72, -2.34]], [1.0, 0.0, 0.0], WHITE, 0.0);
    plate(&mut b, &[[-0.006, 0.74, -2.0], [-0.006, 1.02, -2.22], [-0.006, 1.02, -2.36], [-0.006, 0.72, -2.34]], [-1.0, 0.0, 0.0], WHITE, 0.0);
    bar(&mut b, [0.0, -0.085, 5.80], [0.0, -0.085, 6.25], 0.014, 6, STEEL, 0.0);
    b.add_box(-0.10, 0.10, -0.36, -0.30, 4.34, 4.52, [1.0, 0.96, 0.86], 1.0);

    // Legs: nose wheel ahead, two behind under the wings
    for (x, y, z, r) in [(0.0f32, -0.30f32, 3.55f32, 0.17f32), (-0.98, -0.26, -0.55, 0.22), (0.98, -0.26, -0.55, 0.22)] {
        let hub = -1.15 + r;
        bar(&mut b, [x, y, z], [x, hub + 0.24, z], 0.050, 8, [0.80, 0.81, 0.82], -14.0);
        bar(&mut b, [x, hub + 0.26, z], [x, hub, z], 0.032, 8, STEEL, -14.0);
        bar(&mut b, [x, y, z - 0.36], [x, hub + 0.32, z], 0.022, 6, STEEL, -14.0);
        bar(&mut b, [x - 0.09, hub, z], [x + 0.09, hub, z], 0.03, 8, STEEL, -14.0);
        let tyre: Vec<f32> = steps(0.0, TAU, 16);
        let ring = |a: f32, v: f32| { let (s, c) = v.sin_cos(); let q = r - 0.055 + 0.055 * c; [x + 0.055 * s, hub + q * a.sin(), z + q * a.cos()] };
        let heart = |a: f32, _: f32| [x, hub + (r - 0.055) * a.sin(), z + (r - 0.055) * a.cos()];
        wrap(&mut b, &ring, &tyre, &steps(-0.5 * PI, 0.5 * PI, 5), &heart, (BLACK, -14.0, 0.0), &all);
        for s in [-1.0f32, 1.0] {
            let p: Vec<V3> = tyre[..16].iter().map(|a| [x + s * 0.045, hub + (r - 0.05) * a.sin(), z + (r - 0.05) * a.cos()]).collect();
            plate(&mut b, &p, [s, 0.0, 0.0], STEEL, -14.0);
            plate(&mut b, &[[x + s * 0.12, y, z + 0.30], [x + s * 0.12, y, z - 0.30], [x + s * 0.12, y - 0.24, z - 0.24], [x + s * 0.12, y - 0.24, z + 0.24]], [s, 0.0, 0.0], WHITE, -14.0);
            plate(&mut b, &[[x + s * 0.118, y, z + 0.30], [x + s * 0.118, y, z - 0.30], [x + s * 0.118, y - 0.24, z - 0.24], [x + s * 0.118, y - 0.24, z + 0.24]], [-s, 0.0, 0.0], grey, -14.0);
        }
    }
    b.finish()
}

/// A cruising yacht, 9.4 m long, under full sail. The origin is on the water line.
pub(crate) fn yacht() -> Mesh {
    use std::f32::consts::PI;
    let mut b = VoxelActorBuilder::new();
    let teak = [0.50, 0.35, 0.21];
    let alu = [0.70, 0.72, 0.75];
    let cloth = [0.88, 0.87, 0.83];
    // Place, half width of the deck, height of the deck, depth
    let form: [[f32; 4]; 7] = [[-4.2, 1.12, 0.98, -0.04], [-3.0, 1.34, 0.93, -0.30], [-1.0, 1.50, 0.90, -0.52], [1.0, 1.42, 0.93, -0.52], [3.0, 0.98, 1.02, -0.40], [4.4, 0.44, 1.12, -0.18], [5.2, 0.05, 1.20, 0.10]];
    let hull = |z: f32, v: f32| {
        // 0 at the keel, 1 at the edge of the deck
        let [_, w, t, k] = row(&form, z);
        let a = v.abs().min(1.0) * 0.5 * PI;
        [v.signum() * w * a.sin().powf(0.72), t + (k - t) * a.cos().max(0.0).powf(0.9), z]
    };
    let mid = |z: f32, _: f32| [0.0, row(&form, z)[2] + 0.4, z];
    let zs: Vec<f32> = [steps(-4.2, 3.0, 8), steps(3.4, 5.2, 5)].concat();
    let deck = |z: f32| row(&form, z);
    for m in [-1.0f32, 1.0] {
        let v = |a: f32, c: f32, n: usize| if m > 0.0 { steps(a, c, n) } else { steps(-c, -a, n) };
        wrap(&mut b, &hull, &zs, &v(0.002, 0.42, 4), &mid, ([0.30, 0.07, 0.06], 0.0, 0.0), &all);
        wrap(&mut b, &hull, &zs, &v(0.42, 1.0, 6), &mid, (PAINT, -1.0, 0.0), &all);
        wrap(&mut b, &hull, &zs, &v(0.43, 0.47, 1), &mid, (WHITE, 0.0, 0.004), &all);
        wrap(&mut b, &hull, &zs, &v(0.86, 0.89, 1), &mid, ([0.80, 0.66, 0.32], 0.0, 0.004), &all);
        // Rail along the edge of the deck
        let edge = |z: f32, q: f32| { let [_, w, t, _] = deck(z); [m * (w - 0.03 + 0.03 * q.cos()), t + 0.045 * q.sin(), z] };
        wrap(&mut b, &edge, &zs, &steps(0.0, PI, 3), &|z, _| { let [_, w, t, _] = deck(z); [m * (w - 0.03), t - 0.05, z] }, (teak, 0.0, 0.0), &all);
        // Posts and lifelines
        let post = |z: f32| { let [_, w, t, _] = deck(z); ([m * (w - 0.07), t, z], [m * (w - 0.07), t + 0.62, z]) };
        let at = [-4.05f32, -2.6, -1.2, 0.2, 1.6, 2.9, 3.9, 4.7];
        for w in at.windows(2) {
            let ((a, c), (_, d)) = (post(w[0]), post(w[1]));
            bar(&mut b, a, c, 0.014, 5, alu, 0.0);
            bar(&mut b, c, d, 0.007, 4, alu, 0.0);
            bar(&mut b, [c[0], c[1] - 0.30, c[2]], [d[0], d[1] - 0.30, d[2]], 0.006, 4, alu, 0.0);
        }
        let (a, c) = post(4.7);
        bar(&mut b, a, c, 0.016, 5, alu, 0.0);
        bar(&mut b, c, [0.0, 1.85, 5.15], 0.016, 5, alu, 0.0);
        // Shrouds, spreaders
        bar(&mut b, [m * 1.36, 0.95, 0.15], [m * 0.62, 5.4, 0.32], 0.007, 4, alu, 0.0);
        bar(&mut b, [m * 0.62, 5.4, 0.32], [0.0, 9.6, 0.34], 0.007, 4, alu, 0.0);
        bar(&mut b, [0.0, 5.4, 0.34], [m * 0.62, 5.4, 0.32], 0.022, 6, alu, 0.0);
        b.add_box(m * 1.02 - 0.07, m * 1.02 + 0.07, 1.20, 1.36, -2.55, -2.41, alu, 0.0);
        // Benches of the cockpit
        let (x0, x1) = if m > 0.0 { (0.52, 1.12) } else { (-1.12, -0.52) };
        b.add_box(x0, x1, 0.92, 1.16, -3.7, -2.0, WHITE, 0.0);
        b.add_box(x0 + 0.03, x1 - 0.08, 1.16, 1.20, -3.66, -2.04, [0.13, 0.22, 0.38], 0.0);
    }
    let stern: Vec<V3> = steps(-1.0, 1.0, 14).iter().map(|&v| hull(-4.2, if v.abs() < 0.01 { 0.002 } else { v })).collect();
    plate(&mut b, &stern, [0.0, 0.0, -1.0], PAINT, -1.0);
    let stem: Vec<V3> = steps(-1.0, 1.0, 14).iter().map(|&v| hull(5.2, if v.abs() < 0.01 { 0.002 } else { v })).collect();
    plate(&mut b, &stem, [0.0, 0.0, 1.0], PAINT, -1.0);
    let floor = |z: f32, u: f32| { let [_, w, t, _] = deck(z); [u * (w - 0.02), t + 0.05 * (1.0 - u * u), z] };
    sheet(&mut b, &floor, &zs, &[-1.0, -0.6, 0.0, 0.6, 1.0], [0.0, 1.0, 0.0], (teak, 0.0, 0.0), &all);
    for k in 0..9 {
        let u = -0.88 + 0.22 * k as f32;
        sheet(&mut b, &floor, &zs, &[u - 0.004, u + 0.004], [0.0, 1.0, 0.0], ([0.20, 0.14, 0.09], 0.0, 0.004), &all);
    }
    // Coach roof with long windows, a hatch and the way down
    let roof = |z: f32, a: f32| {
        let u = ramp(-1.95, 2.6, z);
        let h = 0.62 * (1.0 - (2.0 * u - 0.86).max(0.0).powf(2.2) * 0.80).max(0.02);
        let w = (deck(z)[1] - 0.36).min(1.0);
        let (s, c) = a.sin_cos();
        [w * s.signum() * s.abs().powf(0.55), 0.90 + h * c.max(0.0).powf(0.42), z]
    };
    let low = |z: f32, _: f32| [0.0, 0.6, z];
    let arch = [-0.5 * PI + 0.001, -1.40, -1.1, -0.8, -0.5, -0.2, 0.0, 0.2, 0.5, 0.8, 1.1, 1.40, 0.5 * PI - 0.001];
    wrap(&mut b, &roof, &steps(-1.95, 2.6, 10), &arch, &low, (WHITE, 0.0, 0.0), &all);
    let back: Vec<V3> = arch.iter().map(|&a| roof(-1.95, a)).collect();
    plate(&mut b, &back, [0.0, 0.0, -1.0], WHITE, 0.0);
    for m in [-1.0f32, 1.0] {
        for (a, c) in [(-1.55f32, -0.55f32), (-0.42, 0.50), (0.62, 1.30)] {
            let side = if m > 0.0 { [1.20f32, 1.38] } else { [-1.38, -1.20] };
            wrap(&mut b, &roof, &steps(a, c, 3), &side, &low, (GLASS, 0.0, 0.008), &all);
        }
    }
    b.add_box(-0.32, 0.32, 0.95, 1.46, -1.99, -1.955, [0.16, 0.10, 0.06], 0.0);
    b.add_box(-0.30, 0.30, 1.50, 1.56, 0.75, 1.30, GLASS, 0.0);
    b.add_box(-0.36, 0.36, 1.50, 1.56, -1.95, -1.0, teak, 0.0);
    b.add_box(-0.50, 0.50, 0.93, 0.955, -3.7, -2.0, [0.30, 0.22, 0.14], 0.0);
    // Wheel on its pedestal
    bar(&mut b, [0.0, 0.93, -3.05], [0.0, 1.70, -3.05], 0.06, 8, WHITE, 0.0);
    let rim = |a: f32, q: f32| { let r = 0.40 + 0.018 * q.cos(); [r * a.cos(), 1.68 + r * a.sin(), -3.16 + 0.018 * q.sin()] };
    wrap(&mut b, &rim, &steps(0.0, 2.0 * PI, 18), &steps(0.0, 2.0 * PI, 5), &|a, _| [0.40 * a.cos(), 1.68 + 0.40 * a.sin(), -3.16], (alu, 0.0, 0.0), &all);
    for k in 0..3 {
        let (s, c) = (k as f32 * PI / 3.0).sin_cos();
        bar(&mut b, [-0.4 * c, 1.68 - 0.4 * s, -3.16], [0.4 * c, 1.68 + 0.4 * s, -3.16], 0.010, 4, alu, 0.0);
    }
    // Mast, boom, stays, lamps
    bar(&mut b, [0.0, 1.3, 0.34], [0.0, 9.75, 0.34], 0.075, 10, alu, 0.0);
    bar(&mut b, [0.0, 2.20, 0.30], [0.0, 2.28, -3.35], 0.055, 8, alu, 0.0);
    bar(&mut b, [0.0, 9.7, 0.34], [0.0, 1.05, -4.15], 0.007, 4, alu, 0.0);
    bar(&mut b, [0.0, 9.1, 0.36], [0.0, 1.25, 5.12], 0.010, 5, alu, 0.0);
    bar(&mut b, [0.0, 2.24, -2.7], [0.0, 1.20, -2.9], 0.012, 4, cloth, 0.0);
    turned(&mut b, (0.0, 9.85), &[[0.26, 0.0], [0.28, 0.06], [0.40, 0.06], [0.42, 0.0]], 8, [1.0, 0.95, 0.78], 1.0, false);
    b.add_box(-0.29, -0.23, 1.76, 1.86, 4.66, 4.74, [1.0, 0.12, 0.08], 1.0);
    b.add_box(0.23, 0.29, 1.76, 1.86, 4.66, 4.74, [0.12, 0.98, 0.44], 1.0);
    // Sails stand full to leeward
    let mainsail = |u: f32, v: f32| {
        let (z0, z1) = (0.24, 0.24 - 3.45 * (1.0 - v).powf(0.86) - 0.12);
        let belly = 0.42 * (u * PI).sin() * (1.0 - u * 0.35) * (1.0 - 0.5 * v) * (0.35 + 0.65 * (v * 6.0).min(1.0));
        [belly + 0.30 * u * v, 2.36 + 7.0 * v, z0 + (z1 - z0) * u]
    };
    let jib = |u: f32, v: f32| {
        // From the forestay to the leech
        let (y, z) = (1.55 + 7.0 * v, 5.0 - 4.25 * v);
        let (yl, zl) = (1.95 + 6.60 * v, -0.30 + 1.02 * v);
        let belly = 0.55 * (u * PI).sin() * (1.0 - u * 0.4) * (1.0 - 0.6 * v);
        [belly + 0.85 * u * (1.0 - v), y + (yl - y) * u, z + (zl - z) * u]
    };
    for (f, us, seams) in [(&mainsail as &dyn Fn(f32, f32) -> V3, 6usize, 6usize), (&jib, 6, 5)] {
        for m in [-1.0f32, 1.0] {
            sheet(&mut b, f, &steps(0.0, 1.0, us), &steps(0.0, 1.0, 9), [m, 0.0, 0.0], (cloth, 0.0, 0.0), &all);
            for k in 1..seams {
                let v = k as f32 / seams as f32;
                sheet(&mut b, f, &steps(0.0, 1.0, us), &[v, v + 0.003], [m, 0.0, 0.0], ([0.62, 0.62, 0.60], 0.0, 0.004), &all);
            }
            sheet(&mut b, f, &[0.955, 1.0], &steps(0.0, 1.0, 9), [m, 0.0, 0.0], (PAINT, -1.0, 0.004), &all);
        }
    }
    b.finish()
}
