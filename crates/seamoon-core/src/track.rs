//! What a railway line is made of close by: a bed of broken stone, rails with a head and a foot, masts that hold
//! the wire. Sleepers and wires are items (`furniture::Item::TrackBay`, `Item::Catenary`).

use crate::furniture::{placed, Item, Placed};
use crate::landmarks::LmBuilder;
use crate::math::DVec3;
use crate::monuments::lathe;
use crate::works::tube;

type Rgb = [f32; 3];
const NONE: (f64, f64) = (0.0, 0.0);
const RUST: Rgb = [0.165, 0.098, 0.068];
const BRIGHT: Rgb = [0.50, 0.51, 0.52];
const STONE: Rgb = [0.27, 0.255, 0.235];
const CONCRETE: Rgb = [0.42, 0.41, 0.385];
const GALV: Rgb = [0.40, 0.42, 0.43];
const BROWN: Rgb = [0.23, 0.10, 0.06];
/// Mark of broken stone.
const BALLAST: f32 = 0.0126;
/// Top of the stones; that of the rails is 0.32.
const TOP: f64 = 0.14;
/// Distance between two masts.
pub(crate) const SPAN: f64 = 46.0;

/// Sheet along the track through the points `(x, y)` of a cross section, facing left of the way through them.
/// The ends are cut on the mitre `cut`.
fn along(b: &mut LmBuilder, line: &[(f64, f64)], len: (f64, f64), cut: (f64, f64), col: Rgb, mark: f32) {
    for w in line.windows(2) {
        let ((x0, y0), (x1, y1)) = (w[0], w[1]);
        let n = b.right.scale(y0 - y1).add(b.up.scale(x1 - x0)).normalize();
        let (p, q) = (|x: f64| len.0 + x * cut.0, |x: f64| len.1 + x * cut.1);
        let q = [b.pt(x0, y0, p(x0)), b.pt(x1, y1, p(x1)), b.pt(x1, y1, q(x1)), b.pt(x0, y0, q(x0))];
        b.push_quad(q[0], q[1], q[2], q[3], n, col, mark);
    }
}

/// Bed and rails of a straight piece between `z`; on the boards of a crossing the stones lie lower.
pub(crate) fn piece(b: &mut LmBuilder, z: (f64, f64), cut: (f64, f64), bridge: bool, sunk: bool) {
    let l = z.1 - z.0;
    if bridge {
        // Stones between the parapets of a trough; ribs along its sides
        along(b, &[(-2.16, TOP), (2.16, TOP)], z, cut, STONE, BALLAST);
        b.add_box(-2.45, 2.45, -1.0, TOP - 0.06, z.0, z.1, CONCRETE, 0.0);
        b.add_box(-1.5, 1.5, -1.35, -1.0, z.0, z.1, CONCRETE, 0.0);
        for s in [-1.0, 1.0] {
            let x = s * 2.30;
            b.add_box(x - 0.13, x + 0.13, TOP - 0.1, 0.98, z.0, z.1, CONCRETE, 0.0);
            b.add_box(x - 0.18, x + 0.18, 0.98, 1.10, z.0, z.1, CONCRETE.map(|c| c * 1.12), 0.0);
            let n = (l / 3.0).round().max(1.0);
            for k in 0..n as i32 {
                let u = z.0 + l * (k as f64 + 0.5) / n;
                let x = s * 2.50;
                b.add_box(x - 0.07, x + 0.07, -0.95, 0.98, u - 0.14, u + 0.14, CONCRETE, 0.0);
            }
        }
    } else {
        let top = if sunk { -0.25 } else { TOP };
        along(b, &[(-2.95, -1.9), (-2.9, -0.62), (-1.78, top), (1.78, top), (2.9, -0.62), (2.95, -1.9)], z, cut, STONE, BALLAST);
    }
    for s in [-0.75, 0.75] {
        let side = |m: f64| [(s + m * 0.075, TOP + 0.015), (s + m * 0.012, TOP + 0.035), (s + m * 0.012, 0.265), (s + m * 0.036, 0.28), (s + m * 0.036, 0.315)];
        along(b, &side(-1.0), z, cut, RUST, 0.0);
        let mut right = side(1.0);
        right.reverse();
        along(b, &right, z, cut, RUST, 0.0);
        along(b, &[(s - 0.036, 0.315), (s + 0.036, 0.315)], z, cut, BRIGHT, 0.0);
    }
}

/// Stop at the end of a line: a frame of old rails with a beam and two buffers, facing `look` along the track.
pub(crate) fn buffer(b: &mut LmBuilder, z: f64, look: f64) {
    const RED: Rgb = [0.52, 0.06, 0.045];
    const WHITE: Rgb = [0.66, 0.66, 0.63];
    for x in [-0.75, 0.75] {
        tube(b, [x, 0.1, z], [x, 1.25, z], 0.07, 6, RUST, 0.0);
        tube(b, [x, 1.15, z], [x, 0.25, z - look * 2.0], 0.06, 6, RUST, 0.0);
        tube(b, [x, 0.95, z], [x, 0.30, z + look * 0.9], 0.05, 6, RUST, 0.0);
        tube(b, [x * 1.1, 1.05, z + look * 0.14], [x * 1.1, 1.05, z + look * 0.46], 0.09, 12, GALV, 0.0);
        tube(b, [x * 1.1, 1.05, z + look * 0.46], [x * 1.1, 1.05, z + look * 0.50], 0.22, 16, [0.10, 0.10, 0.11], 0.0);
    }
    for k in 0..7 {
        let (x0, x1) = (-1.4 + 0.4 * k as f64, -1.0 + 0.4 * k as f64);
        b.add_box(x0, x1, 0.90, 1.22, z - 0.14, z + 0.14, if k % 2 == 0 { RED } else { WHITE }, 0.0);
    }
    b.add_box(-0.16, 0.16, 1.30, 1.62, z - 0.05, z + 0.05, [0.10, 0.10, 0.11], 0.0);
    b.add_box(-0.10, 0.10, 1.36, 1.56, z + look * 0.055 - 0.01, z + look * 0.055 + 0.01, [1.0, 0.12, 0.08], 1.0);
}

/// Signal mast, warning cross, lamps and barrier of a level crossing, for those who come along the road from
/// `side`; `mx`, `mz`: the foot of the mast, `hw` half the width of the road.
pub(crate) fn crossing_gear(b: &mut LmBuilder, side: f64, mx: f64, mz: f64, hw: f64) {
    const YELLOW: Rgb = [0.78, 0.52, 0.03];
    const BLACK: Rgb = [0.035, 0.035, 0.04];
    let striped = |b: &mut LmBuilder, p: [f64; 3], q: [f64; 3], r: f64, n: usize| {
        for k in 0..n {
            let at = |t: f64| [0, 1, 2].map(|i| p[i] + (q[i] - p[i]) * t);
            tube(b, at(k as f64 / n as f64), at((k + 1) as f64 / n as f64), r, 12, if k % 2 == 0 { YELLOW } else { BLACK }, 0.0);
        }
    };
    lathe(b, (mx, mz), &[(-0.9, 0.32), (0.22, 0.32), (0.25, 0.29), (0.25, 0.02)], 14, NONE, CONCRETE, 0.0);
    lathe(b, (mx, mz), &[(0.25, 0.15), (0.28, 0.15), (0.29, 0.07)], 12, NONE, GALV, 0.0);
    striped(b, [mx, 0.28, mz], [mx, 3.98, mz], 0.055, 9);
    lathe(b, (mx, mz), &[(3.98, 0.075), (4.05, 0.05), (4.07, 0.01)], 10, NONE, BLACK, 0.0);
    // Cross of two boards, black with a yellow face
    for m in [-1.0, 1.0] {
        let z = mz + side * (0.075 + 0.012 * m);
        let (u, v) = ((0.80, 0.52 * m), (-0.055 * m, 0.085));
        let slat = |k: f64, z: f64| [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)].map(|(s, t)| [mx + u.0 * s * k + v.0 * t * k, 3.34 + u.1 * s * k + v.1 * t * k, z]);
        for (k, dz, c) in [(1.0, 0.0, BLACK), (0.965, 0.004, YELLOW), (0.80, 0.006, BLACK), (0.765, 0.008, YELLOW)] {
            let q = slat(k, z + side * dz).map(|p| b.pt(p[0], p[1], p[2]));
            let n = b.fwd.scale(side);
            b.push_quad(q[0], q[1], q[2], q[3], n, c, 0.0);
        }
        let q = slat(1.0, z - side * 0.012).map(|p| b.pt(p[0], p[1], p[2]));
        let n = b.fwd.scale(-side);
        b.push_quad(q[0], q[1], q[2], q[3], n, GALV, 0.0);
    }
    // Two lamps on black discs under their hoods, seen from both sides
    tube(b, [mx - 0.42, 2.34, mz], [mx + 0.42, 2.34, mz], 0.03, 8, BLACK, 0.0);
    for face in [side, -side] {
        for (x, flag) in [(-0.42, 10.0), (0.42, 11.0)] {
            let z = |d: f64| mz + face * d;
            tube(b, [mx + x, 2.34, z(0.03)], [mx + x, 2.34, z(0.10)], 0.23, 20, BLACK, 0.0);
            tube(b, [mx + x, 2.34, z(0.10)], [mx + x, 2.34, z(0.13)], 0.105, 16, [1.0, 0.10, 0.07], flag);
            for k in 0..7 {
                let a = |k: i32| { let (s, c) = (0.25 + (std::f64::consts::PI - 0.5) * k as f64 / 7.0).sin_cos(); (c * 0.135, s * 0.135) };
                let (p, q) = (a(k), a(k + 1));
                let v = [b.pt(mx + x + p.0, 2.34 + p.1, z(0.10)), b.pt(mx + x + q.0, 2.34 + q.1, z(0.10)), b.pt(mx + x + q.0, 2.34 + q.1, z(0.30)), b.pt(mx + x + p.0, 2.34 + p.1, z(0.30))];
                let n = b.right.scale(p.0 + q.0).add(b.up.scale(p.1 + q.1)).normalize();
                b.push_quad(v[0], v[1], v[2], v[3], n, BLACK, 0.0);
                b.push_quad(v[0], v[1], v[2], v[3], n.neg(), BLACK, 0.0);
            }
        }
    }
    // Sign that says from where a train comes, bell on top of its box
    b.add_box(mx - 0.30, mx + 0.30, 1.62, 1.86, mz - 0.05, mz + 0.05, BLACK, 0.0);
    // Drive of the barrier, and the raised boom with its weight
    let gx = mx - side * 0.55;
    b.add_box(gx - 0.24, gx + 0.24, -0.5, 0.12, mz - 0.26, mz + 0.26, CONCRETE, 0.0);
    b.add_box(gx - 0.19, gx + 0.19, 0.12, 1.02, mz - 0.17, mz + 0.17, YELLOW, 0.0);
    b.add_box(gx - 0.21, gx + 0.21, 1.02, 1.06, mz - 0.19, mz + 0.19, BLACK, 0.0);
    b.add_box(gx - 0.13, gx + 0.13, 0.25, 0.80, mz + side * 0.175 - 0.008, mz + side * 0.175 + 0.008, [0.62, 0.41, 0.03], 0.0);
    let l = (hw * 0.85).clamp(3.2, 5.2);
    let tip = [gx - side * l * 0.30, 1.0 + l * 0.95, mz + side * 0.26];
    tube(b, [gx, 1.0, mz], [gx, 1.0, mz + side * 0.30], 0.07, 12, GALV, 0.0);
    striped(b, [gx, 1.0, mz + side * 0.26], tip, 0.032, 8);
    let w = [gx + side * 0.16, 0.50, mz + side * 0.26];
    tube(b, [gx, 1.0, mz + side * 0.26], w, 0.028, 8, BLACK, 0.0);
    b.add_box(w[0] - 0.13, w[0] + 0.13, w[1] - 0.17, w[1] + 0.08, w[2] - 0.05, w[2] + 0.05, BLACK, 0.0);
    // Lanterns that hang on the boom
    for t in [0.55, 0.95] {
        let p = [0, 1, 2].map(|i| [gx, 1.0, mz + side * 0.26][i] * (1.0 - t) + tip[i] * t);
        tube(b, [p[0], p[1], p[2] - 0.05], [p[0], p[1], p[2] + 0.05], 0.06, 10, [0.9, 0.08, 0.05], 0.0);
    }
}

/// Pillar under the middle of a bridge.
pub(crate) fn pier(b: &mut LmBuilder, z: f64) {
    lathe(b, (0.0, z), &[(-18.0, 1.0), (-2.6, 1.0)], 20, NONE, CONCRETE, 0.0);
    // Head, wider across the track
    let (p, q) = ([(-0.95, -0.95), (0.95, -0.95), (0.95, 0.95), (-0.95, 0.95)], [(-1.9, -1.0), (1.9, -1.0), (1.9, 1.0), (-1.9, 1.0)]);
    for k in 0..4 {
        let m = (k + 1) % 4;
        let at = |b: &LmBuilder, c: (f64, f64), y: f64| b.pt(c.0, y, z + c.1);
        let v = [at(b, p[k], -2.9), at(b, p[m], -2.9), at(b, q[m], -1.75), at(b, q[k], -1.75)];
        let o = [(0.0, -1.0), (1.0, 0.0), (0.0, 1.0), (-1.0, 0.0)][k];
        let n = b.right.scale(o.0).add(b.fwd.scale(o.1)).add(b.up.scale(-0.3)).normalize();
        b.push_quad(v[0], v[1], v[2], v[3], n, CONCRETE, 0.0);
    }
    b.add_box(-1.9, 1.9, -1.75, -1.35, z - 1.0, z + 1.0, CONCRETE, 0.0);
}

/// Mast on the right of the track with the arm that holds the wire.
pub(crate) fn mast(b: &mut LmBuilder, z: f64, bridge: bool) {
    let x = if bridge { 2.72 } else { 3.05 };
    lathe(b, (x, z), &[(-2.0, 0.34), (if bridge { -0.2 } else { -0.35 }, 0.34), (if bridge { -0.18 } else { -0.33 }, 0.02)], 10, NONE, CONCRETE, 0.0);
    lathe(b, (x, z), &[(-0.5, 0.125), (6.9, 0.09), (6.95, 0.02)], 10, NONE, GALV, 0.0);
    // Two insulators, the tube they carry, its stay, and the arm that keeps the wire over the track
    for y in [5.35, 6.35] {
        tube(b, [x - 0.08, y, z], [x - 0.22, y, z], 0.03, 6, GALV, 0.0);
        for k in 0..4 {
            let u = x - 0.24 - 0.07 * k as f64;
            tube(b, [u, y, z], [u - 0.03, y, z], 0.075, 8, BROWN, 0.0);
        }
    }
    let a = x - 0.52;
    tube(b, [x - 0.24, 5.35, z], [a, 5.35, z], 0.035, 6, BROWN, 0.0);
    tube(b, [x - 0.24, 6.35, z], [a, 6.35, z], 0.035, 6, BROWN, 0.0);
    tube(b, [a, 5.35, z], [0.0, 6.02, z], 0.03, 6, GALV, 0.0);
    tube(b, [a, 6.35, z], [0.0, 6.05, z], 0.018, 5, GALV, 0.0);
    tube(b, [a - 0.75, 5.55, z], [a - 0.75, 5.12, z], 0.018, 5, GALV, 0.0);
    tube(b, [a - 0.75, 5.12, z], [0.0, 4.90, z], 0.016, 5, GALV, 0.0);
    b.add_box(x - 0.13, x - 0.12, 1.7, 1.95, z - 0.09, z + 0.09, [0.66, 0.66, 0.64], 0.0);
}

/// Sleepers of a straight piece from `p` to `q`, except where `road` holds.
pub(crate) fn sleepers(out: &mut Vec<Placed>, p: DVec3, q: DVec3, bridge: bool, road: impl Fn(f64) -> bool) {
    let v = q.sub(p);
    let n = (v.len() / 2.4).round().max(1.0);
    let wood = if bridge { [0.50, 0.49, 0.46] } else { [0.17, 0.12, 0.085] };
    for k in 0..n as i32 {
        let t = k as f64 / n;
        if !road(t + 0.5 / n) {
            out.push(placed(Item::TrackBay, p.add(v.scale(t)), 1.0, v.scale(1.0 / n), wood));
        }
    }
}

/// Wires from one mast to the next, lower under the bridge of a station.
pub(crate) fn wires(out: &mut Vec<Placed>, p: DVec3, q: DVec3, low: bool) {
    out.push(placed(if low { Item::CatenaryLow } else { Item::Catenary }, p, 1.0, q.sub(p), [0.1; 3]));
}
