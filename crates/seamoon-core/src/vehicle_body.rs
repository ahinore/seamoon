//! Bodies of cars, buses and trucks as curved sheets around the rooms of `cabin`.
//!
//! A sheet faces outwards only, so whoever sits inside looks through it: what they should see is lined with boxes.
//! Glass lies on the sheet, a few millimetres further out. Parts with 0.2 behind the point of their flag belong to
//! saloons only, those with 0.4 to estate cars (`carPart` in the shaders); panes with 0.3 show a lit row of seats.

use crate::cabin::{bus_inside, dashboard, DARK, HEAD, PAINT, STEEL, TAIL, WARM};
use crate::living_city::VoxelActorBuilder;
use crate::wheel::{wheel, Rim};

pub(crate) type V3 = [f32; 3];
type Mesh = (Vec<f32>, Vec<u16>);

const GLASS: V3 = [0.10, 0.15, 0.20];
/// The same where one can look through it from close by; told apart by its blue alone.
const PANE: V3 = [0.10, 0.15, 0.2005];
const BLACK: V3 = [0.035, 0.037, 0.042];
const RUBBER: V3 = [0.055, 0.056, 0.060];
const SALOON: f32 = 0.2;
const ESTATE: f32 = 0.4;
/// Panes with a lit room full of seats behind them: buses, trains.
pub const SEATS_BUS: f32 = 1.30;
pub const SEATS_TRAIN: f32 = 1.33;
/// What the lamps in a bus or train shine on.
pub const INSIDE: f32 = 0.06;

/// Can one look through a face with so much blue and this flag, when close?
pub fn clear_pane(blue: f32, flag: f32) -> bool {
    blue == PANE[2] || (1.28..1.35).contains(&flag) || (flag + 11.3).abs() < 0.04 || (flag + 12.3).abs() < 0.04
}

/// Mark what is inside of a room `half` wide, from `lo` to `hi` and `end` long either way, as lit by its lamps.
pub(crate) fn light_inside(m: &mut Mesh, half: f32, lo: f32, hi: f32, end: f32) {
    for v in m.0.chunks_exact_mut(crate::living_city::ACTOR_VERTEX_STRIDE) {
        if v[9] == 0.0 && v[0].abs() <= half && (lo..=hi).contains(&v[1]) && v[2].abs() <= end {
            v[9] = INSIDE;
        }
    }
}

pub(crate) fn sub(a: V3, b: V3) -> V3 { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
pub(crate) fn dot(a: V3, b: V3) -> f32 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
pub(crate) fn unit(a: V3) -> V3 {
    let l = dot(a, a).sqrt().max(1e-9);
    [a[0] / l, a[1] / l, a[2] / l]
}
pub(crate) fn cross(a: V3, b: V3) -> V3 { [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]] }
pub(crate) fn ramp(a: f32, b: f32, x: f32) -> f32 { ((x - a) / (b - a)).clamp(0.0, 1.0) }

/// `n + 1` places from `a` to `b`.
pub(crate) fn steps(a: f32, b: f32, n: usize) -> Vec<f32> {
    (0..=n).map(|k| a + (b - a) * k as f32 / n as f32).collect()
}

/// Look of a sheet: colour, flag, how far it lies above the surface.
pub(crate) type Look = (V3, f32, f32);

/// The surface `f` over the grid `us` x `vs`, facing `out`, without the cells for which `skip` holds.
pub(crate) fn sheet(b: &mut VoxelActorBuilder, f: &dyn Fn(f32, f32) -> V3, us: &[f32], vs: &[f32], out: V3, look: Look, skip: &dyn Fn(f32, f32) -> bool) {
    sheet_on(b, f, None, us, vs, out, look, skip);
}

/// The same for a surface that has been cut: `whole` is what it is part of, by `u` and height, and tells the slope.
#[allow(clippy::too_many_arguments)]
fn sheet_on(b: &mut VoxelActorBuilder, f: &dyn Fn(f32, f32) -> V3, whole: Option<&dyn Fn(f32, f32) -> V3>, us: &[f32], vs: &[f32], out: V3, (col, flag, off): Look, skip: &dyn Fn(f32, f32) -> bool) {
    let at = |u: f32, v: f32| {
        // Towards the middle of the sheet, so that the slope at the rim is that of the sheet
        let (mu, mv) = (0.5 * (us[0] + us[us.len() - 1]), 0.5 * (vs[0] + vs[vs.len() - 1]));
        let (du, dv) = (if u > mu { -0.004 } else { 0.004 }, if v > mv { -0.004 } else { 0.004 });
        let p = f(u, v);
        let n = match whole {
            Some(g) => unit(cross(sub(g(u + du, p[1]), p), sub(g(u, p[1] + dv), p))),
            None => unit(cross(sub(f(u + du, v), p), sub(f(u, v + dv), p))),
        };
        let n = if dot(n, out) < 0.0 { [-n[0], -n[1], -n[2]] } else { n };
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

pub(crate) fn all(_: f32, _: f32) -> bool { false }

/// A flat outline, fanned from its first corner.
pub(crate) fn plate(b: &mut VoxelActorBuilder, p: &[V3], out: V3, col: V3, flag: f32) {
    let n = unit(cross(sub(p[1], p[0]), sub(p[2], p[0])));
    let n = if dot(n, out) < 0.0 { [-n[0], -n[1], -n[2]] } else { n };
    for k in 1..p.len() - 1 {
        b.push_smooth([p[0], p[k], p[k + 1], p[k + 1]], [n; 4], col, flag);
    }
}

/// What is left of the flat outline `p` around an opening with as many corners.
fn frame(b: &mut VoxelActorBuilder, p: &[V3], hole: &[V3], out: V3, col: V3, flag: f32) {
    for k in 0..p.len() {
        let j = (k + 1) % p.len();
        plate(b, &[p[k], p[j], hole[j], hole[k]], out, col, flag);
    }
}

/// Lower edge of a flank: `sill`, or the arch of a wheel at one of `wheels` (place, height of the hub, radius).
pub(crate) fn lower_edge(z: f32, sill: f32, wheels: &[(f32, f32, f32)]) -> f32 {
    wheels.iter().fold(sill, |y, &(wz, hub, r)| {
        let d = r * r - (z - wz) * (z - wz);
        if d > 1e-4 { y.max(hub + d.sqrt()) } else { y }
    })
}

/// Places along a flank, close together over the wheels (`arc` steps), with those in `cuts` among them.
pub(crate) fn stations(z0: f32, z1: f32, wheels: &[(f32, f32, f32)], cuts: &[f32], n: usize, arc: usize) -> Vec<f32> {
    let mut z = steps(z0, z1, n);
    z.retain(|z| wheels.iter().all(|w| (z - w.0).abs() > w.2 + 0.05) && cuts.iter().all(|c| (z - c).abs() > 0.06 || *z == z0 || *z == z1));
    for w in wheels {
        z.extend((0..=arc).map(|k| w.0 - w.2 * (k as f32 * std::f32::consts::PI / arc as f32).cos()));
    }
    z.extend(cuts);
    z.sort_by(f32::total_cmp);
    z.dedup_by(|a, b| (*a - *b).abs() < 0.004);
    z
}

/// The dark room a wheel stands in, open below, between `x0` and `x1`.
pub(crate) fn wheel_house(b: &mut VoxelActorBuilder, (wz, hub, r): (f32, f32, f32), x0: f32, x1: f32) {
    let a = steps(0.0, std::f32::consts::PI, 14);
    let f = move |t: f32, x: f32| [x, hub + r * t.sin(), wz + r * t.cos()];
    for k in a.windows(2) {
        let m = 0.5 * (k[0] + k[1]);
        plate(b, &[f(k[0], x0), f(k[1], x0), f(k[1], x1), f(k[0], x1)], [0.0, -m.sin(), -m.cos()], RUBBER, 0.0);
        let mid = [x0, hub, wz];
        let out = if x1 > x0 { 1.0 } else { -1.0 };
        plate(b, &[mid, f(k[0], x0), f(k[1], x0)], [out, 0.0, 0.0], RUBBER, 0.0);
    }
    let out = if x1 > x0 { 1.0 } else { -1.0 };
    plate(b, &[[x0, hub, wz - r], [x0, hub, wz + r], [x0, hub - 0.08, wz + r], [x0, hub - 0.08, wz - r]], [out, 0.0, 0.0], RUBBER, 0.0);
}

/// Rounded lip along the arch of a wheel, on the flank `skin` (by place along and height).
fn arch_lip(b: &mut VoxelActorBuilder, skin: &dyn Fn(f32, f32) -> V3, (wz, hub, r): (f32, f32, f32), wide: f32, high: f32, m: f32, look: (V3, f32)) {
    let line = [(-0.006f32, -0.012f32), (0.0, high), (0.35 * wide, high * 1.1), (0.8 * wide, high * 0.5), (wide, 0.001)];
    let f = |t: f32, v: f32| {
        let k = (v as usize).min(line.len() - 2);
        let u = v - k as f32;
        let (d, h) = (line[k].0 + (line[k + 1].0 - line[k].0) * u, line[k].1 + (line[k + 1].1 - line[k].1) * u);
        let p = skin(wz + (r + d) * t.cos(), hub + (r + d) * t.sin());
        [p[0] + m * h, p[1], p[2]]
    };
    sheet(b, &f, &steps(0.0, std::f32::consts::PI, 18), &steps(0.0, 4.0, 4), [m, 0.0, 0.0], (look.0, look.1, 0.0), &all);
}

/// A lens in a bright cup on the surface `f`; `r` is its radius in the two measures of the surface.
fn lens(b: &mut VoxelActorBuilder, f: &dyn Fn(f32, f32) -> V3, (u, v): (f32, f32), r: (f32, f32), dz: f32, (col, flag): (V3, f32)) {
    let rim = [0.42 * col[0] + 0.2, 0.42 * col[1] + 0.2, 0.42 * col[2] + 0.22];
    let m = dz.signum();
    for (k, col, flag, d) in [(1.0f32, rim, 0.0, 0.0f32), (0.80, [0.20, 0.21, 0.23], 0.0, 0.002), (0.62, col, flag, 0.005)] {
        let ring: Vec<V3> = (0..16).map(|i| {
            let (y, x) = (i as f32 / 16.0 * std::f32::consts::TAU).sin_cos();
            let p = f(u + x * r.0 * k, v + y * r.1 * k);
            [p[0], p[1], p[2] + dz + m * d]
        }).collect();
        plate(b, &ring, [0.0, 0.0, m], col, flag);
    }
}

/// Mirror on a door: a smooth shell, and the glass towards the driver.
fn mirror(b: &mut VoxelActorBuilder, c: V3, half: V3, flag: f32) {
    let round = |a: f32| { let (s, k) = a.sin_cos(); (k.signum() * k.abs().powf(0.6), s.signum() * s.abs().powf(0.6)) };
    let shell = |a: f32, v: f32| {
        let (x, y) = round(a);
        let w = (1.0 - v.powf(2.4)).max(0.0).powf(0.45);
        [c[0] + half[0] * x * w, c[1] + half[1] * y * w, c[2] + half[2] * v]
    };
    let turn = steps(0.0, std::f32::consts::TAU, 20);
    sheet(b, &shell, &turn, &[0.08, 0.3, 0.55, 0.75, 0.9, 0.98, 1.0], [0.0, 0.0, 1.0], (BLACK, flag, 0.0), &all);
    for (k, col, dz) in [(1.0f32, BLACK, 0.08 * half[2]), (0.88, GLASS, 0.08 * half[2] - 0.003)] {
        let rim: Vec<V3> = turn[..20].iter().map(|&a| { let (x, y) = round(a); [c[0] + half[0] * x * k, c[1] + half[1] * y * k, c[2] + dz] }).collect();
        plate(b, &rim, [0.0, 0.0, -1.0], col, flag);
    }
}

pub(crate) fn sedan() -> Mesh {
    let mut b = VoxelActorBuilder::new();
    let trim = [0.30, 0.29, 0.28];
    let seat = [0.30, 0.25, 0.21];
    let (z0, z1) = (-2.15f32, 2.15f32);
    let wheels = [(-1.32f32, 0.34f32, 0.405f32), (1.32, 0.34, 0.405)];

    // Shape of the body: height of the belt, half width
    let top = |z: f32| 0.95 - 0.19 * ramp(0.95, 2.20, z).powf(1.7) - 0.05 * ramp(1.35, 2.20, -z).powi(2);
    // Round at the corners, seen from above
    let corner = |a: f32, b: f32, x: f32| 1.0 - (1.0 - ramp(a, b, x).powi(2)).max(0.0).sqrt();
    let ends_z = [2.12f32, 2.08, 2.02, 1.95, 1.88];
    let wide = |z: f32| 0.905 - 0.13 * ramp(1.45, 2.20, z).powf(2.2) - 0.09 * ramp(1.55, 2.20, -z).powf(2.2) - 0.17 * corner(1.86, 2.155, z) - 0.13 * corner(1.94, 2.155, -z);
    // A crease runs along below the belt, a softer one above the sill
    let ridge = |v: f32, at: f32, w: f32| { let d = (v - at) / w; if d > 0.0 { (-d * d * 2.0).exp() } else { (-d * d * 0.35).exp() } };
    let bow = |v: f32| (if v < 0.62 { 1.0 - 0.075 * (1.0 - v / 0.62).powi(2) } else { 1.0 - 0.055 * ((v - 0.62) / 0.38).powi(2) }) + 0.016 * ridge(v, 0.80, 0.09);
    // Another one low on the doors, gone before the wheels
    let low = |z: f32, y: f32| 0.012 * ridge((y - 0.25) / (top(z) - 0.25), 0.22, 0.10) * ramp(0.90, 0.62, z.abs());
    let flank = |m: f32| move |z: f32, v: f32| {
        let y0 = lower_edge(z, 0.25, &wheels);
        // Level above the wheels, whatever is cut out below
        let knee = 0.25 + (top(z) - 0.25) * 0.76;
        let y = if v < 0.76 { y0 + (knee - y0) * v / 0.76 } else { 0.25 + (top(z) - 0.25) * v };
        [m * wide(z) * (bow((y - 0.25) / (top(z) - 0.25)) + low(z, y)), y, z]
    };
    // The same by height, for what lies on it
    let skin = |m: f32| move |z: f32, y: f32| [m * wide(z) * (bow((y - 0.25) / (top(z) - 0.25)) + low(z, y)), y, z];
    let zs = stations(z0, z1, &wheels, &[-0.29, 0.62, 0.76, -2.12, -2.08, -2.02, -1.95, -1.88, 2.12, 2.08, 2.02, 1.95, 1.88], 16, 14);
    let along = |a: f32, c: f32, n: usize| { let mut z = steps(a, c, n); z.retain(|z| z.abs() < 1.86); z.extend(ends_z.iter().map(|z| if a > 0.0 { *z } else { -*z })); z.push(if a > 0.0 { c } else { a }); z.sort_by(f32::total_cmp); z };
    let vs = [0.0, 0.10, 0.18, 0.22, 0.26, 0.32, 0.42, 0.55, 0.66, 0.76, 0.79, 0.81, 0.85, 0.90, 0.95, 1.0];
    for m in [-1.0f32, 1.0] {
        let out = [m, 0.0, 0.0];
        let door = move |z: f32, _: f32| m > 0.0 && z > -0.29 && z < 0.62;
        sheet_on(&mut b, &flank(m), Some(&skin(m)), &zs, &vs, out, (PAINT, -1.0, 0.0), &door);
        if m > 0.0 {
            sheet(&mut b, &flank(m), &[-0.28, 0.02, 0.32, 0.61], &vs, out, (PAINT, -10.0, 0.0), &all);
        }
        // Sill, seams of the doors, handles
        sheet(&mut b, &skin(m), &[-0.90, -0.29, 0.62, 0.90], &[0.25, 0.34], out, (BLACK, 0.0, 0.006), &door);
        let tall: Vec<f32> = vs.iter().map(|v| 0.25 + 0.695 * v).filter(|y| *y > 0.34).collect();
        for z in [-1.02f32, -0.285, 0.615] {
            sheet(&mut b, &skin(m), &[z - 0.004, z + 0.004], &tall, out, (BLACK, 0.0, 0.002), &all);
        }
        for (z, flag) in [(-0.92f32, 0.0), (-0.20, if m > 0.0 { -10.0 } else { 0.0 })] {
            let x = m * 0.905;
            b.add_box(x - 0.022, x + 0.022, 0.795, 0.822, z, z + 0.15, STEEL, flag);
        }
        // Lamps at the corners seen from the side
        sheet(&mut b, &skin(m), &[1.93, 1.95, 2.02, 2.08, 2.12, 2.148], &[0.605, 0.65, 0.70], out, (GLASS, 0.0, 0.006), &all);
        sheet(&mut b, &skin(m), &[1.96, 2.02, 2.08, 2.12, 2.148], &[0.612, 0.624], out, (HEAD, 1.0, 0.009), &all);
        sheet(&mut b, &skin(m), &[1.95, 2.02, 2.06], &[0.655, 0.690], out, ([1.0, 0.50, 0.08], 0.0, 0.009), &all);
        sheet(&mut b, &skin(m), &[-2.148, -2.12, -2.08, -2.02, -1.95], &[0.66, 0.80], out, (TAIL, 2.0, 0.006), &all);
        for y in [0.70f32, 0.75] {
            sheet(&mut b, &skin(m), &[-2.148, -2.12, -2.08, -2.02, -1.95], &[y - 0.004, y + 0.004], out, ([0.16, 0.012, 0.012], 0.0, 0.009), &all);
        }
        for w in wheels {
            wheel_house(&mut b, w, m * 0.52, m * 0.86);
            arch_lip(&mut b, &skin(m), w, 0.032, 0.009, m, (PAINT, -1.0));
        }
        // Where the bumpers begin; the flap over the filler
        for (z, y0, y1) in [(1.80f32, 0.27f32, 0.585f32), (-1.80, 0.27, 0.585)] {
            sheet(&mut b, &skin(m), &[z - 0.004, z + 0.004], &steps(y0, y1, 5), out, (BLACK, 0.0, 0.002), &all);
            let (a, c) = if z > 0.0 { (z, 2.148) } else { (-2.148, z) };
            sheet(&mut b, &skin(m), &steps(a, c, 9), &[y1 - 0.004, y1 + 0.004], out, (BLACK, 0.0, 0.002), &all);
        }
        if m < 0.0 {
            for (a, c, p, q) in [(-1.70f32, -1.55f32, 0.785f32, 0.790f32), (-1.70, -1.55, 0.900, 0.905), (-1.703, -1.697, 0.785, 0.905), (-1.553, -1.547, 0.785, 0.905)] {
                sheet(&mut b, &skin(m), &[a, c], &[p, 0.5 * (p + q), q], out, (BLACK, 0.0, 0.002), &all);
            }
        }
        // Mirror
        let flag = if m > 0.0 { -10.0 } else { 0.0 };
        b.add_box(m * 0.90 - 0.05, m * 0.90 + 0.05, 0.955, 0.985, 0.47, 0.52, BLACK, flag);
        mirror(&mut b, [m * 0.968, 1.025, 0.455], [0.076, 0.062, 0.085], flag);
    }

    // Bonnet and boot lid
    let lid = |u: f32, z: f32| [u * wide(z) * bow(1.0), top(z) + 0.055 * (1.0 - u.powi(4)), z];
    let us = [-1.0f32, -0.93, -0.80, -0.5, 0.0, 0.5, 0.80, 0.93, 1.0];
    sheet(&mut b, &lid, &us, &along(0.90, z1, 6), [0.0, 1.0, 0.0], (PAINT, -1.0, 0.0), &all);
    sheet(&mut b, &lid, &us, &along(z0, -1.30, 5), [0.0, 1.0, 0.0], (PAINT, -1.0, 0.0), &all);
    for u in [-0.86f32, 0.86] {
        sheet(&mut b, &lid, &[u - 0.004, u, u + 0.004], &along(0.96, z1, 6), [0.0, 1.0, 0.0], (BLACK, 0.0, 0.004), &all);
    }
    // Front and back
    for m in [1.0f32, -1.0] {
        let zq = m * 2.15;
        let nose = move |u: f32, v: f32| {
            let (w, t) = (wide(zq), top(zq) + 0.055 * (1.0 - u.powi(4)));
            [u * w * bow(v), 0.25 + (t - 0.25) * v, zq + m * 0.13 * (1.0 - u.powi(4)) * (1.0 - (2.0 * v - 1.0).powi(4))]
        };
        let out = [0.0, 0.0, m];
        sheet(&mut b, &nose, &[-1.0, -0.96, -0.88, -0.74, -0.5, -0.2, 0.2, 0.5, 0.74, 0.88, 0.96, 1.0], &[0.0, 0.05, 0.14, 0.32, 0.5, 0.68, 0.86, 0.95, 1.0], out, (PAINT, -1.0, 0.0), &all);
        sheet(&mut b, &nose, &steps(-0.92, 0.92, 8), &[0.02, 0.10, 0.17], out, (BLACK, 0.0, 0.008), &all);
        sheet(&mut b, &nose, &steps(-0.26, 0.26, 2), &[0.40, 0.56], out, ([0.84, 0.85, 0.82], 0.0, 0.014), &all);
        if m > 0.0 {
            sheet(&mut b, &nose, &steps(-0.50, 0.50, 6), &[0.60, 0.70, 0.80], out, (BLACK, 0.0, 0.006), &all);
            for v in [0.635f32, 0.70, 0.765] {
                sheet(&mut b, &nose, &steps(-0.48, 0.48, 6), &[v - 0.010, v + 0.010], out, ([0.60, 0.61, 0.63], 0.0, 0.012), &all);
            }
            sheet(&mut b, &nose, &steps(-0.62, 0.62, 6), &[0.20, 0.34], out, (BLACK, 0.0, 0.006), &all);
        } else {
            sheet(&mut b, &nose, &steps(-0.58, 0.58, 6), &[0.745, 0.765], out, (STEEL, 0.0, 0.008), &all);
            for x in [-0.51f32, 0.51] {
                drum(&mut b, [x, 0.262, -2.22], 2, 0.034, 0.07, 14, STEEL, 0.0);
                drum(&mut b, [x, 0.262, -2.222], 2, 0.027, 0.07, 12, BLACK, 0.0);
            }
        }
        for s in [-1.0f32, 1.0] {
            let u = |a: f32, c: f32, n: usize| if s > 0.0 { steps(a, c, n) } else { steps(-c, -a, n) };
            let (lo, hi) = if m > 0.0 { (0.60, 0.82) } else { (0.62, 0.84) };
            sheet(&mut b, &nose, &u(0.55, 0.995, 5), &[lo, 0.5 * (lo + hi), hi], out, (BLACK, 0.0, 0.004), &all);
            if m > 0.0 {
                // Two lenses in bright cups behind clear glass, and a thin line of light under them
                sheet(&mut b, &nose, &u(0.57, 0.985, 5), &[lo + 0.02, 0.5 * (lo + hi), hi - 0.02], out, (GLASS, 0.0, 0.008), &all);
                sheet(&mut b, &nose, &u(0.58, 0.985, 6), &[lo + 0.028, lo + 0.050], out, (HEAD, 1.0, 0.012), &all);
                for (c, r) in [(0.665f32, 0.047f32), (0.835, 0.043)] {
                    lens(&mut b, &nose, (s * c, 0.5 * (lo + hi) + 0.022), (r / 0.70, r / 0.565), 0.011, (HEAD, 1.0));
                }
            } else {
                sheet(&mut b, &nose, &u(0.58, 0.985, 4), &[lo + 0.02, hi - 0.02], out, (TAIL, 2.0, 0.010), &all);
                // Ribs of the glass, and the white of the reversing lamp
                for v in [lo + 0.085, lo + 0.150] {
                    sheet(&mut b, &nose, &u(0.58, 0.985, 4), &[v - 0.006, v + 0.006], out, ([0.16, 0.012, 0.012], 0.0, 0.013), &all);
                }
                sheet(&mut b, &nose, &u(0.60, 0.70, 2), &[lo + 0.095, lo + 0.140], out, ([0.78, 0.78, 0.76], 0.0, 0.015), &all);
            }
        }
    }

    // The upper half: side walls lean in, and both ends slope
    let (belt, roof) = (0.945f32, 1.425f32);
    let lean = |y: f32| 0.852 - 0.155 * (y - belt) / (roof - belt);
    let zf = |y: f32| 0.98 - 0.62 * (y - belt) / (roof - belt);
    let slope = |y: f32| -1.45 + 0.50 * (y - belt) / (roof - belt);
    let tail = |y: f32| -2.04 + 0.22 * (y - belt) / (roof - belt);
    for m in [-1.0f32, 1.0] {
        let at = |z: f32, y: f32, off: f32| [m * (lean(y) + off), y, z];
        let out = [m, 0.0, 0.0];
        let (g0, g1) = (belt + 0.035, roof - 0.045);
        // The door leaves a gap ahead of the pillar between the seats
        let split = -0.29;
        for (kind, rear) in [(SALOON, &slope as &dyn Fn(f32) -> f32), (ESTATE, &tail)] {
            let hole = [at(rear(g0) + 0.13, g0, 0.0), at(-0.36, g0, 0.0), at(-0.36, g1, 0.0), at(rear(g1) + 0.12, g1, 0.0)];
            frame(&mut b, &[at(rear(belt), belt, 0.0), at(split, belt, 0.0), at(split, roof, 0.0), at(rear(roof), roof, 0.0)], &hole, out, PAINT, -1.0 + kind);
            plate(&mut b, &hole, out, PANE, kind);
        }
        for z in [-1.02f32, -0.33] {
            plate(&mut b, &[at(z - 0.035, belt, 0.007), at(z + 0.035, belt, 0.007), at(z + 0.035, g1 + 0.01, 0.007), at(z - 0.035, g1 + 0.01, 0.007)], out, BLACK, if z < -1.0 { ESTATE } else { 0.0 });
        }
        let y6 = belt + (0.98 - 0.62) / 0.62 * (roof - belt);
        let flag = if m > 0.0 { -10.0 } else { 0.0 };
        let pane = [at(-0.25, g0, 0.0), at(0.57, g0, 0.0), at(0.57, y6 - 0.05, 0.0), at(zf(g1) - 0.06, g1, 0.0), at(-0.25, g1, 0.0)];
        if m > 0.0 {
            frame(&mut b, &[at(-0.28, belt, 0.0), at(0.61, belt, 0.0), at(0.61, y6, 0.0), at(zf(roof), roof, 0.0), at(-0.28, roof, 0.0)], &pane, out, BLACK, flag);
            plate(&mut b, &[at(0.62, belt, 0.0), at(zf(belt), belt, 0.0), at(0.62, y6, 0.0)], out, PAINT, -1.0);
        } else {
            frame(&mut b, &[at(split, belt, 0.0), at(zf(belt), belt, 0.0), at(zf(y6 - 0.05), y6 - 0.05, 0.0), at(zf(roof), roof, 0.0), at(split, roof, 0.0)], &pane, out, PAINT, -1.0);
        }
        plate(&mut b, &pane, out, PANE, flag);
        // Bright line along the belt
        plate(&mut b, &[at(-1.36, belt - 0.004, 0.008), at(-0.29, belt - 0.004, 0.008), at(-0.29, belt + 0.012, 0.008), at(-1.36, belt + 0.012, 0.008)], out, STEEL, 0.0);
        // Rails on the roof of the estate car
        let x = m * 0.60;
        b.add_box(x - 0.018, x + 0.018, 1.49, 1.515, -1.66, 0.10, STEEL, ESTATE);
        for z in [-1.62f32, 0.04] {
            b.add_box(x - 0.015, x + 0.015, 1.44, 1.50, z, z + 0.06, STEEL, ESTATE);
        }
        // From inside: linings, pillars
        let (x0, x1) = if m > 0.0 { (0.77, 0.80) } else { (-0.80, -0.77) };
        b.add_box(x0, x1, 0.44, 0.93, -1.00, if m > 0.0 { -0.32 } else { 0.60 }, trim, 0.0);
        if m > 0.0 {
            b.add_box(0.78, 0.81, 0.48, 0.93, -0.26, 0.58, trim, -10.0);
            b.add_box(0.71, 0.78, 0.70, 0.75, -0.20, 0.24, DARK, -10.0);
        } else {
            b.add_box(-0.77, -0.70, 0.70, 0.75, -0.30, 0.30, DARK, 0.0);
            b.add_box(-0.77, -0.75, 0.82, 0.85, 0.12, 0.28, STEEL, 0.0);
        }
        let inner = |z: f32, y: f32, d: f32| [m * (lean(y) - 0.02 - d), y, z];
        for (a, c) in [(0.93f32, 0.31f32), (-0.36, -0.36), (-1.36, -0.92)] {
            plate(&mut b, &[inner(a, belt, 0.0), inner(a - 0.06, belt, 0.0), inner(c - 0.06, roof, 0.0), inner(c, roof, 0.0)], [-m, 0.0, 0.0], trim, 0.0);
            plate(&mut b, &[inner(a - 0.06, belt, -0.02), inner(a - 0.06, belt, 0.05), inner(c - 0.06, roof, 0.05), inner(c - 0.06, roof, -0.02)], [0.0, 0.0, -1.0], trim, 0.0);
        }
    }
    let ends: [(&dyn Fn(f32) -> f32, f32, f32, f32); 3] = [(&zf, 1.0, 0.09, 0.0), (&slope, -1.0, 0.08, SALOON), (&tail, -1.0, 0.05, ESTATE)];
    for (z, m, bulge, kind) in ends {
        let f = |u: f32, y: f32| [u * lean(y), y, z(y) + m * bulge * (1.0 - u * u)];
        let (a, c) = if kind == ESTATE { (belt + 0.05, roof - 0.07) } else { (belt, roof - 0.03) };
        let mut us = steps(-0.92, 0.92, 8);
        us.insert(0, -1.0);
        us.push(1.0);
        let ys = [belt - 0.02, a, 0.5 * (a + c), c, roof];
        let open = |u: f32, y: f32| u.abs() < 0.92 && y > a && y < c;
        let out = [0.0, 0.3, m];
        sheet(&mut b, &f, &us, &ys, out, (if m > 0.0 { BLACK } else { PAINT }, if m > 0.0 { 0.0 } else { -1.0 + kind }, 0.0), &open);
        sheet(&mut b, &f, &steps(-0.92, 0.92, 8), &[a, 0.5 * (a + c), c], out, (PANE, kind, 0.0), &all);
        // Roof between the ends
        if m < 0.0 {
            let g = |u: f32, v: f32| {
                let (a, c) = (z(roof) - bulge * (1.0 - u * u), zf(roof) + 0.09 * (1.0 - u * u));
                let q = a + (c - a) * v;
                let rise = ((q - a).min(c - q) / 0.35).clamp(0.0, 1.0);
                [u * lean(roof), roof + 0.058 * (1.0 - u.powi(4)) * rise * (2.0 - rise), q]
            };
            sheet(&mut b, &g, &[-1.0, -0.94, -0.82, -0.5, 0.0, 0.5, 0.82, 0.94, 1.0], &[0.0, 0.06, 0.13, 0.22, 0.5, 0.72, 0.84, 0.92, 1.0], [0.0, 1.0, 0.0], (PAINT, -1.0 + kind, 0.0), &all);
        }
    }
    // Wipers and the aerial
    for x in [-0.55f32, 0.10] {
        plate(&mut b, &[[x, 0.985, 1.045], [x + 0.46, 1.03, 1.0], [x + 0.46, 1.045, 0.985], [x, 1.0, 1.03]], [0.0, 0.5, 1.0], BLACK, 0.0);
    }
    b.add_box(-0.02, 0.02, 1.47, 1.53, -0.86, -0.74, BLACK, 0.0);

    // Inside
    b.add_box(-0.60, 0.60, 0.22, 0.72, 0.66, 2.05, RUBBER, 0.0);
    b.add_box(-0.60, 0.60, 0.22, 0.72, -2.05, -1.04, RUBBER, 0.0);
    b.add_box(-0.84, 0.84, 0.24, 0.42, -1.04, 0.66, DARK, 0.0);
    b.add_box(-0.80, 0.80, 0.42, 0.95, 0.60, 0.70, DARK, 0.0);
    plate(&mut b, &[[-0.83, 0.947, 0.5], [0.83, 0.947, 0.5], [0.83, 0.947, 1.0], [-0.83, 0.947, 1.0]], [0.0, 1.0, 0.0], BLACK, 0.0);
    plate(&mut b, &[[-0.80, 0.94, -1.9], [0.80, 0.94, -1.9], [0.80, 0.94, -1.0], [-0.80, 0.94, -1.0]], [0.0, 1.0, 0.0], DARK, 0.0);
    plate(&mut b, &[[-0.69, 1.405, -0.95], [0.69, 1.405, -0.95], [0.69, 1.405, 0.34], [-0.69, 1.405, 0.34]], [0.0, -1.0, 0.0], [0.62, 0.60, 0.56], 0.0);
    dashboard(&mut b, 0.78, 0.36, 0.95, 0.52);
    b.add_box(-0.09, 0.09, 0.42, 0.62, -0.42, 0.40, DARK, 0.0);
    b.add_box(-0.03, 0.03, 0.62, 0.74, 0.12, 0.18, STEEL, 0.0);
    b.add_box(-0.06, 0.06, 0.62, 0.70, -0.36, -0.10, trim, 0.0);
    for x in [-0.38, 0.38] {
        car_seat(&mut b, x, 0.60, -0.08, seat);
        b.add_box(x - 0.18, x + 0.18, 1.375, 1.395, 0.12, 0.30, trim, 0.0);
    }
    bench(&mut b, -0.74, 0.74, 0.60, -1.0, 3, seat);
    b.add_box(-0.12, 0.12, 1.29, 1.35, 0.42, 0.45, DARK, 0.0);
    b.add_box(-0.10, 0.10, 1.388, 1.40, -0.12, 0.04, WARM, 1.0);
    for out in [-1.0f32, 1.0] {
        for at in 0..4 {
            wheel(&mut b, out * 0.775, at, 0.34, 0.225, 0.110, out, if at < 2 { Rim::Twin } else { Rim::Ten }, if at < 2 { [0.62, 0.64, 0.66] } else { [0.40, 0.41, 0.43] });
        }
    }
    b.finish()
}

/// Cross section of a box with rounded shoulders: half width at a height.
pub(crate) fn shoulder(y: f32, half: f32, from: f32, to: f32, in_: f32) -> f32 {
    let t = ramp(from, to, y);
    half - in_ * (1.0 - (1.0 - t * t).max(0.0).sqrt())
}

/// A cushion of the outline `side` (height, place along the vehicle; convex) from `x0` to `x1`, soft at its edges.
fn cushion(b: &mut VoxelActorBuilder, x0: f32, x1: f32, side: &[(f32, f32)], round: f32, col: V3) {
    let n = side.len();
    let mid = side.iter().fold((0.0, 0.0), |a, p| (a.0 + p.0 / n as f32, a.1 + p.1 / n as f32));
    let small: Vec<(f32, f32)> = side.iter().map(|p| {
        let d = (p.0 - mid.0, p.1 - mid.1);
        let l = d.0.hypot(d.1);
        (p.0 - d.0 / l * round, p.1 - d.1 / l * round)
    }).collect();
    // Outwards from the face after corner `k`, and at a corner of it: soft, but not round a sharp edge
    let face = |k: usize| {
        let (a, c) = (side[k % n], side[(k + 1) % n]);
        let (dy, dz) = (c.0 - a.0, c.1 - a.1);
        let s = if (a.0 - mid.0) * dz - (a.1 - mid.1) * dy < 0.0 { -1.0 } else { 1.0 };
        unit([0.0, dz * s, -dy * s])
    };
    let corner = |k: usize, other: usize| {
        let (f, g) = (face(k), face(other));
        if dot(f, g) > 0.3 { unit([0.0, f[1] + g[1], f[2] + g[2]]) } else { f }
    };
    for k in 0..n {
        let j = (k + 1) % n;
        let (nk, nj) = (corner(k, k + n - 1), corner(k, k + 1));
        b.push_smooth([[x0 + round, side[k].0, side[k].1], [x1 - round, side[k].0, side[k].1], [x1 - round, side[j].0, side[j].1], [x0 + round, side[j].0, side[j].1]], [nk, nk, nj, nj], col, 0.0);
        for (x, xi, m) in [(x0, x0 + round, -1.0f32), (x1, x1 - round, 1.0)] {
            let end = [m, 0.0, 0.0];
            let tip = |v: V3| unit([m, v[1] * 0.5, v[2] * 0.5]);
            b.push_smooth([[xi, side[k].0, side[k].1], [xi, side[j].0, side[j].1], [x, small[j].0, small[j].1], [x, small[k].0, small[k].1]], [nk, nj, tip(nj), tip(nk)], col, 0.0);
            let c = [x, mid.0, mid.1];
            b.push_smooth([c, [x, small[k].0, small[k].1], [x, small[j].0, small[j].1], [x, small[j].0, small[j].1]], [end; 4], col, 0.0);
        }
    }
}

/// The front seat of a car, its cushion at the height `y`: sides that hold one, and a head rest on two rods.
pub(crate) fn car_seat(b: &mut VoxelActorBuilder, x: f32, y: f32, z: f32, col: V3) {
    let edge = [col[0] * 0.62, col[1] * 0.62, col[2] * 0.62];
    cushion(b, x - 0.20, x + 0.20, &[(y - 0.15, z - 0.20), (y - 0.14, z + 0.24), (y - 0.04, z + 0.29), (y + 0.02, z + 0.26), (y - 0.01, z - 0.18)], 0.03, col);
    cushion(b, x - 0.18, x + 0.18, &[(y - 0.08, z - 0.20), (y - 0.06, z - 0.32), (y + 0.46, z - 0.40), (y + 0.54, z - 0.38), (y + 0.52, z - 0.31), (y + 0.16, z - 0.17)], 0.03, col);
    for m in [-1.0f32, 1.0] {
        let side = |a: f32, c: f32| if m < 0.0 { (x - c, x - a) } else { (x + a, x + c) };
        let (p, q) = side(0.175, 0.262);
        cushion(b, p, q, &[(y - 0.15, z - 0.20), (y - 0.13, z + 0.20), (y + 0.03, z + 0.24), (y + 0.06, z + 0.12), (y + 0.06, z - 0.16)], 0.03, edge);
        let (p, q) = side(0.155, 0.240);
        cushion(b, p, q, &[(y - 0.06, z - 0.18), (y - 0.04, z - 0.33), (y + 0.42, z - 0.40), (y + 0.48, z - 0.36), (y + 0.36, z - 0.23), (y + 0.12, z - 0.11)], 0.03, edge);
        b.add_box(x + m * 0.06 - 0.007, x + m * 0.06 + 0.007, y + 0.50, y + 0.62, z - 0.375, z - 0.361, STEEL, 0.0);
    }
    cushion(b, x - 0.13, x + 0.13, &[(y + 0.57, z - 0.33), (y + 0.57, z - 0.40), (y + 0.68, z - 0.42), (y + 0.75, z - 0.39), (y + 0.73, z - 0.33), (y + 0.65, z - 0.30)], 0.03, col);
}

/// The bench behind them from `x0` to `x1`, with room for `n`.
fn bench(b: &mut VoxelActorBuilder, x0: f32, x1: f32, y: f32, z: f32, n: usize, col: V3) {
    for k in 0..n {
        let at = |k: usize| x0 + (x1 - x0) * k as f32 / n as f32;
        let (p, q) = (at(k) + 0.004, at(k + 1) - 0.004);
        cushion(b, p, q, &[(y - 0.17, z), (y - 0.17, z + 0.44), (y - 0.04, z + 0.48), (y + 0.01, z + 0.44), (y - 0.02, z + 0.06)], 0.025, col);
        cushion(b, p, q, &[(y - 0.10, z + 0.10), (y - 0.10, z - 0.02), (y + 0.46, z - 0.11), (y + 0.49, z - 0.07), (y + 0.46, z - 0.02), (y + 0.14, z + 0.08)], 0.025, col);
        let m = 0.5 * (p + q);
        cushion(b, m - 0.12, m + 0.12, &[(y + 0.47, z - 0.04), (y + 0.47, z - 0.11), (y + 0.60, z - 0.13), (y + 0.63, z - 0.09), (y + 0.58, z - 0.04)], 0.025, col);
    }
}

/// One seat of a bus with its shell, back at `z`, on a foot.
pub(crate) fn bus_seat(b: &mut VoxelActorBuilder, x: f32, floor: f32, z: f32, cloth: V3) {
    let shell = [0.36, 0.38, 0.41];
    let y = floor + 0.44;
    b.add_box(x - 0.05, x + 0.05, floor, y - 0.13, z + 0.14, z + 0.30, [0.20, 0.21, 0.23], 0.0);
    cushion(b, x - 0.185, x + 0.185, &[(y - 0.15, z + 0.02), (y - 0.13, z + 0.42), (y - 0.08, z + 0.45), (y - 0.06, z), (y - 0.09, z - 0.02)], 0.012, shell);
    cushion(b, x - 0.175, x + 0.175, &[(y - 0.08, z + 0.03), (y - 0.09, z + 0.43), (y - 0.05, z + 0.46), (y - 0.01, z + 0.45), (y + 0.005, z + 0.38), (y - 0.01, z + 0.04)], 0.022, cloth);
    // Back: shell behind, cloth ahead, leaning a little
    cushion(b, x - 0.19, x + 0.19, &[(y - 0.10, z + 0.02), (y - 0.10, z - 0.02), (y + 0.30, z - 0.075), (y + 0.60, z - 0.105), (y + 0.645, z - 0.09), (y + 0.645, z - 0.06), (y + 0.30, z - 0.02)], 0.014, shell);
    cushion(b, x - 0.17, x + 0.17, &[(y - 0.01, z + 0.05), (y - 0.02, z), (y + 0.60, z - 0.075), (y + 0.625, z - 0.055), (y + 0.60, z - 0.03), (y + 0.22, z + 0.035)], 0.024, cloth);
}

pub(crate) fn bus() -> Mesh {
    let mut b = VoxelActorBuilder::new();
    let cream = [0.86, 0.86, 0.83];
    let lining = [0.80, 0.80, 0.76];
    let (z0, z1) = (-4.68f32, 4.62f32);
    // The front wheels stand behind the door, as on any town bus
    const FRONT: f32 = 1.72;
    let wheels = [(-2.85f32, 0.46f32, 0.56f32), (FRONT, 0.46, 0.56)];
    let (sill, half, shoulder0, top) = (0.34f32, 1.23f32, 2.66f32, 3.02f32);
    let plan = |z: f32| 1.0 - 0.075 * ramp(3.95, 4.62, z).powf(2.4) - 0.05 * ramp(4.2, 4.68, -z).powf(2.4);
    let (d0, d1) = (2.45f32, 3.85f32);

    b.add_box(-1.12, 1.12, 0.36, 0.60, -2.26, 1.14, DARK, 0.0);
    b.add_box(-0.62, 0.62, 0.36, 0.60, z0 + 0.1, z1 - 0.1, DARK, 0.0);
    for (x, a, c) in [(1.10f32, z0 + 0.1, -3.43f32), (0.82, -3.43, -2.27), (1.10, -2.27, 1.14), (0.82, 1.14, 2.30), (1.10, 2.30, z1 - 0.1)] {
        b.add_box(-x, x, 0.60, 0.62, a, c, [0.38, 0.40, 0.43], 0.0);
    }
    b.add_box(-0.30, 0.30, 0.62, 0.628, z0 + 0.5, 2.3, [0.52, 0.54, 0.56], 0.0);
    b.add_box(-1.10, 1.10, 2.62, 2.66, z0 + 0.1, z1 - 0.1, cream, 0.0);
    for m in [-1.0f32, 1.0] {
        let arches = wheels;
        let used = 2;
        let out = [m, 0.0, 0.0];
        let side = move |z: f32, y: f32| [m * plan(z) * shoulder(y, half, shoulder0, top, 0.40), y, z];
        let low = move |z: f32, v: f32| {
            let y0 = lower_edge(z, sill, &arches[..used]);
            side(z, y0 + (1.36 - y0) * v)
        };
        let door = move |z: f32, _: f32| m > 0.0 && z > d0 && z < d1;
        let zs = stations(z0, z1, &arches[..used], &[d0, d1, 4.0, 4.2, 4.4, 4.54], 12, 14);
        let few: Vec<f32> = stations(z0, z1, &[], &[d0, d1, 4.0, 4.2, 4.4, 4.54], 8, 14);
        sheet(&mut b, &low, &zs, &[0.0, 0.5, 1.0], out, (PAINT, -1.0, 0.0), &door);
        // A dark band holds the windows; above it the shoulder of the roof
        sheet(&mut b, &side, &few, &[1.36, 1.42], out, (cream, 0.0, 0.0), &door);
        // Panes from about 1.45 m to the next, with the wall between them
        let (a, c) = if m < 0.0 { (z0, 4.1) } else { (z0, d0 - 0.05) };
        let n = ((c - a) / 1.45f32).round();
        let panes: Vec<(f32, f32)> = (0..n as usize).map(|k| (a + (c - a) * k as f32 / n + 0.05, a + (c - a) * (k + 1) as f32 / n - 0.05)).collect();
        let mut at = few.clone();
        at.extend(panes.iter().flat_map(|p| [p.0, p.1]));
        at.sort_by(f32::total_cmp);
        at.dedup_by(|a, b| (*a - *b).abs() < 0.004);
        let holes = panes.clone();
        let open = move |z: f32, y: f32| door(z, y) || y > 1.50 && y < 2.48 && holes.iter().any(|p| z > p.0 && z < p.1);
        sheet(&mut b, &side, &at, &[1.42, 1.50, 2.48, 2.54], out, (BLACK, 0.0, 0.0), &open);
        sheet(&mut b, &side, &few, &[2.54, 2.66, 2.78, 2.89, 2.97, 3.013], [m, 0.4, 0.0], (cream, 0.0, 0.0), &all);
        for &(p, q) in &panes {
            sheet(&mut b, &side, &[p, q], &[1.50, 2.48], out, (WARM, SEATS_BUS, 0.0), &all);
            // The upper part tilts
            sheet(&mut b, &side, &[p, q], &[2.17, 2.20], out, (BLACK, 0.0, 0.006), &all);
            let (i0, i1) = if m < 0.0 { (-1.20, -1.17) } else { (1.17, 1.20) };
            b.add_box(i0, i1, 2.17, 2.20, p, q, BLACK, 0.0);
        }
        // Panels, reflectors, a flap for the fuel
        for z in [-3.9f32, -1.7, -0.6, 0.5] {
            sheet(&mut b, &side, &[z - 0.005, z + 0.005], &[0.36, 1.34], out, (BLACK, 0.0, 0.003), &all);
        }
        for z in [-4.3f32, -1.15, 0.85] {
            sheet(&mut b, &side, &[z, z + 0.09], &[0.52, 0.56], out, ([0.95, 0.45, 0.08], 0.0, 0.008), &all);
        }
        for w in &arches[..used] {
            wheel_house(&mut b, *w, m * 0.68, m * 1.16);
            arch_lip(&mut b, &side, *w, 0.045, 0.014, m, (BLACK, 0.0));
        }
        // Inside
        let x = |a: f32, c: f32| if m < 0.0 { (-c, -a) } else { (a, c) };
        for (a, c) in if m < 0.0 { vec![(z0 + 0.1, 4.55)] } else { vec![(z0 + 0.1, d0), (d1, 4.55)] } {
            let (i0, i1) = x(1.09, 1.12);
            b.add_box(i0, i1, 1.04, 1.50, a, c, lining, 0.0);
            // Lower down not in the arches of the wheels
            let mut from = a;
            for w in wheels.iter().filter(|w| w.0 > a && w.0 < c) {
                b.add_box(i0, i1, 0.62, 1.04, from, w.0 - 0.58, lining, 0.0);
                from = w.0 + 0.58;
            }
            b.add_box(i0, i1, 0.62, 1.04, from, c, lining, 0.0);
            b.add_box(i0, i1, 2.48, 2.64, a, c, lining, 0.0);
        }
        let (i0, i1) = x(1.09, 1.20);
        let (w0, w1) = (panes[0].0, panes[panes.len() - 1].1);
        for (y0, y1) in [(1.44, 1.50), (2.48, 2.54)] {
            b.add_box(i0, i1, y0, y1, w0, w1, lining, 0.0);
        }
        b.add_box(i0, i1, 1.50, 2.48, z0 + 0.02, w0, lining, 0.0);
        for w in panes.windows(2) {
            b.add_box(i0, i1, 1.50, 2.48, w[0].1, w[1].0, lining, 0.0);
        }
        for (a, c) in if m < 0.0 { vec![(w1, 4.55)] } else { vec![(w1, d0), (d1, 4.55)] } {
            b.add_box(i0, i1.min(1.12).max(i0 + 0.03), 1.50, 2.48, a, c, lining, 0.0);
        }
        // Over the wheels
        for w in wheels {
            let (p, q) = x(0.82, 1.10);
            let (grey, a, c) = ([0.42, 0.43, 0.45], w.0 - 0.58, w.0 + 0.58);
            b.add_pane([-m, 0.0, 0.0], [p, q, 0.60, 1.04, a, c], grey, 0.0);
            b.add_pane([0.0, 0.0, -1.0], [p, q, 0.60, 1.04, a, c], grey, 0.0);
            b.add_pane([0.0, 0.0, 1.0], [p, q, 0.60, 1.04, a, c], grey, 0.0);
            plate(&mut b, &[[p, 1.04, a], [q, 1.04, a], [q, 1.04, c], [p, 1.04, c]], [0.0, 1.0, 0.0], grey, 0.0);
        }
        // Corners at both ends
        let (p, q) = x(0.98, 1.12);
        b.add_box(p, q, 0.62, 2.64, z0 + 0.02, z0 + 0.08, lining, 0.0);
        b.add_box(p, q, 1.18, 2.64, 4.56, 4.60, lining, 0.0);
        // Mirrors on arms
        let (p, q) = x(1.05, 1.36);
        b.add_box(p, q, 2.47, 2.50, 4.67, 4.70, BLACK, 0.0);
        mirror(&mut b, [m * 1.35, 2.27, 4.64], [0.105, 0.20, 0.09], 0.0);
        mirror(&mut b, [m * 1.35, 1.96, 4.64], [0.095, 0.09, 0.08], 0.0);
    }
    // Sliding door: two tall leaves of glass
    b.add_box(1.10, 1.18, 0.40, 0.62, d0, d1, PAINT, -11.0);
    for z in [d0, 0.5 * (d0 + d1) - 0.03, d1 - 0.06] {
        b.add_box(1.14, 1.225, 0.62, 2.54, z, z + 0.06, BLACK, -11.0);
    }
    for y in [0.62f32, 2.46] {
        b.add_box(1.14, 1.225, y, y + 0.08, d0, d1, BLACK, -11.0);
    }
    b.add_pane([1.0, 0.0, 0.0], [1.215, 1.215, 0.66, 2.50, d0, d1], GLASS, -11.3);
    for (y0, y1, a, c) in [(0.62, 1.55, z0 + 0.02, z0 + 0.08), (2.38, 2.64, z0 + 0.02, z0 + 0.08), (2.46, 2.64, 4.50, 4.54)] {
        b.add_box(-1.0, 1.0, y0, y1, a, c, lining, 0.0);
    }
    b.add_box(1.12, 1.20, 2.54, 2.64, d0, d1, cream, 0.0);

    // Roof with the box of the air conditioning
    let us = [-1.0f32, -0.5, 0.0, 0.5, 1.0];
    let roof = |u: f32, z: f32| [u * plan(z) * shoulder(3.013, half, shoulder0, top, 0.40), 3.013 + 0.03 * (1.0 - u * u), z];
    sheet(&mut b, &roof, &us, &[z0, -1.5, 1.5, 4.0, 4.2, 4.4, 4.54, z1], [0.0, 1.0, 0.0], (cream, 0.0, 0.0), &all);
    b.add_box(-0.72, 0.72, 3.0, 3.20, -2.4, 0.4, [0.72, 0.73, 0.73], 0.0);
    for z in [-2.0f32, -1.1, -0.2] {
        b.add_box(-0.5, 0.5, 3.20, 3.215, z - 0.25, z + 0.25, BLACK, 0.0);
    }
    b.add_box(-0.35, 0.35, 3.0, 3.09, 1.6, 2.3, [0.60, 0.61, 0.62], 0.0);

    for m in [1.0f32, -1.0] {
        let zq = if m > 0.0 { z1 } else { z0 };
        let face = move |u: f32, y: f32| {
            let e = 1.0 - (2.0 * ramp(sill, top, y) - 1.0).powi(8);
            let lean = if m > 0.0 { -0.10 * ramp(1.35, 3.0, y).powf(1.5) } else { 0.0 };
            [u * plan(zq) * shoulder(y, half, shoulder0, top, 0.40), y, zq + m * ((if m > 0.0 { 0.17 } else { 0.07 }) * (1.0 - u.powi(4)) + lean * (1.0 - u.powi(4))) * e]
        };
        let out = [0.0, 0.0, m];
        let us = [-1.0f32, -0.95, -0.85, -0.68, -0.35, 0.0, 0.35, 0.68, 0.85, 0.95, 1.0];
        sheet(&mut b, &face, &us, &[sill, 0.42, 0.70, 1.0, 1.36], out, (PAINT, -1.0, 0.0), &all);
        // Room for the pane
        let (lo, hi) = if m > 0.0 { (1.40, 2.46) } else { (1.55, 2.38) };
        let open = move |u: f32, y: f32| u.abs() < 0.85 && y > lo && y < hi;
        sheet(&mut b, &face, &us, &[1.36, lo, 0.5 * (lo + hi), hi, 2.66, 2.78, 2.89, 2.97, 3.013], out, (cream, 0.0, 0.0), &open);
        sheet(&mut b, &face, &us[1..10], &[sill + 0.02, 0.44, 0.52], out, (BLACK, 0.0, 0.008), &all);
        sheet(&mut b, &face, &steps(-0.20, 0.20, 2), &[0.56, 0.68], out, ([0.84, 0.85, 0.82], 0.0, 0.012), &all);
        if m > 0.0 {
            sheet(&mut b, &face, &us[1..10], &[1.24, 1.36, lo, 0.5 * (lo + hi), hi, 2.66, 2.78, 2.89], out, (BLACK, 0.0, 0.008), &open);
            sheet(&mut b, &face, &us[2..9], &[lo, 0.5 * (lo + hi), hi], out, (WARM, SEATS_BUS, 0.004), &all);
            sheet(&mut b, &face, &steps(-0.62, 0.62, 6), &[2.60, 2.66, 2.78, 2.86], out, ([1.0, 0.58, 0.12], 1.0, 0.018), &all);
        } else {
            sheet(&mut b, &face, &us[2..9], &[lo, 0.5 * (lo + hi), hi], out, (WARM, SEATS_BUS, 0.004), &all);
            sheet(&mut b, &face, &steps(-0.45, 0.45, 2), &[2.56, 2.76], out, ([1.0, 0.58, 0.12], 1.0, 0.012), &all);
            for k in 0..6 {
                let y = 0.78 + 0.075 * k as f32;
                sheet(&mut b, &face, &steps(-0.55, 0.55, 4), &[y, y + 0.045], out, (BLACK, 0.0, 0.006), &all);
            }
        }
        for s in [-1.0f32, 1.0] {
            let u = |a: f32, c: f32| if s > 0.0 { steps(a, c, 3) } else { steps(-c, -a, 3) };
            if m > 0.0 {
                sheet(&mut b, &face, &u(0.52, 0.97), &[0.62, 0.88], out, (BLACK, 0.0, 0.008), &all);
                sheet(&mut b, &face, &u(0.535, 0.955), &[0.635, 0.75, 0.865], out, (GLASS, 0.0, 0.012), &all);
                lens(&mut b, &face, (s * 0.625, 0.765), (0.062, 0.072), 0.016, (HEAD, 1.0));
                lens(&mut b, &face, (s * 0.765, 0.765), (0.062, 0.072), 0.016, (HEAD, 1.0));
                lens(&mut b, &face, (s * 0.890, 0.765), (0.045, 0.052), 0.016, ([1.0, 0.50, 0.08], 0.0));
                sheet(&mut b, &face, &u(0.55, 0.94), &[0.650, 0.668], out, (HEAD, 1.0, 0.016), &all);
                // Marks of the outline at the top
                sheet(&mut b, &face, &u(0.80, 0.88), &[2.80, 2.835], out, (WARM, 1.0, 0.018), &all);
            } else {
                sheet(&mut b, &face, &u(0.80, 0.95), &[0.66, 1.16], out, (BLACK, 0.0, 0.008), &all);
                for (y, look) in [(0.735f32, ([0.78, 0.78, 0.76], 0.0)), (0.85, ([1.0, 0.50, 0.08], 0.0)), (0.965, (TAIL, 2.0)), (1.08, (TAIL, 2.0))] {
                    lens(&mut b, &face, (s * 0.875, y), (0.050, 0.054), -0.012, look);
                }
                sheet(&mut b, &face, &u(0.80, 0.88), &[2.80, 2.835], out, (TAIL, 2.0, 0.012), &all);
            }
        }
    }
    for (x, tilt) in [(-0.80f32, 0.5f32), (0.12, 0.5)] {
        plate(&mut b, &[[x, 1.33, 4.80], [x + 0.03, 1.33, 4.80], [x + 0.03 + tilt, 1.72, 4.795], [x + tilt, 1.74, 4.795]], [0.0, 0.0, 1.0], BLACK, 0.0);
    }
    bus_inside(&mut b, false);
    for out in [-1.0f32, 1.0] {
        wheel(&mut b, out * 1.02, 4, 0.46, 0.29, 0.14, out, Rim::Steel { hollow: false }, [0.60, 0.62, 0.64]);
        wheel(&mut b, out * 0.93, 5, 0.46, 0.29, 0.24, out, Rim::Steel { hollow: true }, [0.60, 0.62, 0.64]);
    }
    let mut m = b.finish();
    light_inside(&mut m, 1.205, 0.615, 2.665, 4.61);
    m
}

pub(crate) fn truck() -> Mesh {
    let mut b = VoxelActorBuilder::new();
    let chassis = [0.10, 0.105, 0.115];
    let (z0, z1) = (1.62f32, 3.92f32);
    let (sill, half, s0, top) = (0.62f32, 1.16f32, 2.50f32, 2.80f32);
    let arch = [(2.75f32, 0.47f32, 0.58f32)];
    let plan = |z: f32| 1.0 - 0.10 * ramp(3.50, 3.92, z).powf(2.4);

    b.add_box(-0.45, 0.45, 0.50, 0.84, -4.0, 3.7, chassis, 0.0);
    for m in [-1.0f32, 1.0] {
        let out = [m, 0.0, 0.0];
        let side = move |z: f32, y: f32| [m * plan(z) * shoulder(y, half, s0, top, 0.26), y, z];
        let low = move |z: f32, v: f32| {
            let y0 = lower_edge(z, sill, &arch);
            side(z, y0 + (1.62 - y0) * v)
        };
        let zs = stations(z0, z1, &arch, &[3.60, 3.75, 3.85], 6, 14);
        sheet(&mut b, &low, &zs, &[0.0, 0.5, 1.0], out, (PAINT, -1.0, 0.0), &all);
        let open = |z: f32, y: f32| z > 2.25 && z < 3.57 && y > 1.69 && y < 2.40;
        sheet(&mut b, &side, &[z0, 2.25, 3.4, 3.57, 3.75, 3.85, z1], &[1.62, 1.69, 2.40, 2.5, 2.60, 2.68, 2.75, 2.793], [m, 0.3, 0.0], (PAINT, -1.0, 0.0), &open);
        sheet(&mut b, &side, &[2.20, 2.25, 3.4, 3.57, 3.62], &[1.64, 1.69, 2.40, 2.44], out, (BLACK, 0.0, 0.004), &open);
        sheet(&mut b, &side, &[2.25, 3.4, 3.57], &[1.69, 2.40], out, (PANE, 0.0, 0.002), &all);
        for z in [2.14f32, 3.68] {
            sheet(&mut b, &side, &[z - 0.006, z + 0.006], &[1.10, 1.62, 2.50], out, (BLACK, 0.0, 0.003), &all);
        }
        let x = |a: f32, c: f32| if m < 0.0 { (-c, -a) } else { (a, c) };
        let (p, q) = x(1.15, 1.19);
        b.add_box(p, q, 1.46, 1.50, 2.24, 2.44, BLACK, 0.0);
        let (p, q) = x(1.12, 1.40);
        for y in [2.37f32, 1.70] {
            b.add_box(p, q, y, y + 0.025, 3.74, 3.765, BLACK, 0.0);
        }
        let (p, q) = x(1.375, 1.40);
        b.add_box(p, q, 1.70, 2.395, 3.74, 3.765, BLACK, 0.0);
        mirror(&mut b, [m * 1.34, 2.15, 3.69], [0.105, 0.20, 0.09], 0.0);
        mirror(&mut b, [m * 1.34, 1.83, 3.69], [0.095, 0.09, 0.08], 0.0);
        wheel_house(&mut b, arch[0], m * 0.60, m * 1.12);
        // Tank and box of tools, guard rails, mudguards
        let (p, q) = x(0.52, 1.05);
        b.add_box(p, q, 0.42, 0.82, 0.35, 1.45, if m > 0.0 { [0.62, 0.64, 0.66] } else { [0.20, 0.21, 0.23] }, 0.0);
        let (p, q) = x(1.16, 1.20);
        for y in [0.48f32, 0.70] {
            b.add_box(p, q, y, y + 0.09, -1.20, 0.25, [0.60, 0.61, 0.62], 0.0);
        }
        let (p, q) = x(0.72, 1.20);
        b.add_box(p, q, 0.16, 0.60, -3.66, -3.64, RUBBER, 0.0);
        // Inside
        let (p, q) = x(1.05, 1.08);
        b.add_box(p, q, 1.0, 1.66, 1.70, 3.80, DARK, 0.0);
        for (a, c) in [(1.70f32, 2.20f32), (3.66, 3.80)] {
            b.add_box(p, q, 1.66, 2.48, a, c, DARK, 0.0);
        }
        car_seat(&mut b, m * 0.52, 1.62, 2.90, [0.30, 0.33, 0.40]);
        b.add_box(m * 0.52 - 0.2, m * 0.52 + 0.2, 1.22, 1.46, 2.71, 3.09, DARK, 0.0);
    }
    let us = [-1.0f32, -0.95, -0.90, -0.5, 0.0, 0.5, 0.90, 0.95, 1.0];
    let bulge = |u: f32| 0.13 * (1.0 - u.powi(4));
    let face = |u: f32, y: f32| [u * plan(z1) * shoulder(y, half, s0, top, 0.26), y, z1 + bulge(u) * (1.0 - ramp(1.7, 2.80, y).powf(1.6)) * ramp(0.60, 0.72, y).sqrt()];
    let out = [0.0, 0.0, 1.0];
    let open = |u: f32, y: f32| u.abs() < 0.90 && y > 1.67 && y < 2.45;
    sheet(&mut b, &face, &us, &[sill, 0.68, 0.8, 1.2, 1.62, 1.67, 1.9, 2.2, 2.45, 2.5, 2.60, 2.68, 2.75, 2.793], out, (PAINT, -1.0, 0.0), &open);
    sheet(&mut b, &face, &us[1..8], &[1.62, 1.67, 1.9, 2.2, 2.45, 2.50], out, (BLACK, 0.0, 0.006), &open);
    sheet(&mut b, &face, &us[2..7], &[1.67, 1.9, 2.2, 2.45], out, (PANE, 0.0, 0.003), &all);
    sheet(&mut b, &face, &us[2..7], &[1.10, 1.46], out, (BLACK, 0.0, 0.006), &all);
    for y in [1.17f32, 1.26, 1.35] {
        sheet(&mut b, &face, &steps(-0.76, 0.76, 6), &[y, y + 0.025], out, ([0.55, 0.56, 0.58], 0.0, 0.014), &all);
    }
    sheet(&mut b, &face, &us, &[sill, 0.68, 0.8, 0.98], out, ([0.16, 0.17, 0.18], 0.0, 0.010), &all);
    sheet(&mut b, &face, &steps(-0.20, 0.20, 2), &[0.72, 0.85], out, ([0.84, 0.85, 0.82], 0.0, 0.018), &all);
    for s in [-1.0f32, 1.0] {
        let u = if s > 0.0 { steps(0.62, 0.93, 3) } else { steps(-0.93, -0.62, 3) };
        sheet(&mut b, &face, &u, &[0.715, 0.83, 0.945], out, (GLASS, 0.0, 0.016), &all);
        for (c, r, look) in [(0.695f32, 0.066f32, (HEAD, 1.0)), (0.832, 0.056, (HEAD, 1.0))] {
            lens(&mut b, &face, (s * c, 0.845), (r / 1.1, r), 0.020, look);
        }
        let turn = if s > 0.0 { steps(0.895, 0.925, 1) } else { steps(-0.925, -0.895, 1) };
        sheet(&mut b, &face, &turn, &[0.77, 0.93], out, ([1.0, 0.50, 0.08], 0.0, 0.020), &all);
        let line = if s > 0.0 { steps(0.63, 0.92, 3) } else { steps(-0.92, -0.63, 3) };
        sheet(&mut b, &face, &line, &[0.730, 0.748], out, (HEAD, 1.0, 0.020), &all);
        // Marks of the outline over the windscreen
        let mark = if s > 0.0 { steps(0.66, 0.74, 1) } else { steps(-0.74, -0.66, 1) };
        sheet(&mut b, &face, &mark, &[2.60, 2.632], out, (WARM, 1.0, 0.010), &all);
        let x = s * 0.62;
        plate(&mut b, &[[x - 0.3, 1.68, 4.02], [x + 0.25, 1.80, 4.02], [x + 0.25, 1.82, 4.02], [x - 0.3, 1.71, 4.02]], out, BLACK, 0.0);
    }
    let roof = |u: f32, z: f32| [u * plan(z) * shoulder(2.793, half, s0, top, 0.26), 2.793 + 0.03 * (1.0 - u * u), z];
    sheet(&mut b, &roof, &us, &[z0, 2.6, 3.6, 3.75, 3.85, z1], [0.0, 1.0, 0.0], (PAINT, -1.0, 0.0), &all);
    let back = |u: f32, y: f32| [u * shoulder(y, half, s0, top, 0.26), y, z0];
    sheet(&mut b, &back, &us, &[sill, 1.6, 2.5, 2.60, 2.68, 2.75, 2.793], [0.0, 0.0, -1.0], (PAINT, -1.0, 0.0), &all);
    // Deflector towards the box
    plate(&mut b, &[[-0.95, 2.80, 3.1], [0.95, 2.80, 3.1], [1.05, 3.28, 1.75], [-1.05, 3.28, 1.75]], [0.0, 1.0, 0.5], PAINT, -1.0);
    for m in [-1.0f32, 1.0] {
        plate(&mut b, &[[m * 0.95, 2.80, 3.1], [m * 1.05, 3.28, 1.75], [m * 1.05, 2.80, 1.75]], [m, 0.0, 0.0], PAINT, -1.0);
    }
    b.add_box(-1.06, 1.06, 1.02, 1.22, 1.70, 3.80, DARK, 0.0);
    b.add_box(-1.06, 1.06, 1.22, 1.66, 3.70, 3.84, DARK, 0.0);
    b.add_box(-1.06, 1.06, 2.46, 2.50, 1.70, 3.70, [0.62, 0.60, 0.56], 0.0);
    b.add_box(-1.06, 1.06, 1.22, 2.48, 1.66, 1.70, DARK, 0.0);
    dashboard(&mut b, 1.04, 0.52, 1.86, 3.60);
    b.add_box(-0.16, 0.16, 1.22, 1.60, 2.50, 3.30, DARK, 0.0);
    // A bunk behind the seats, with a blanket
    b.add_box(-1.04, 1.04, 1.22, 1.62, 1.72, 2.36, [0.20, 0.21, 0.24], 0.0);
    b.add_box(-1.04, 1.04, 1.62, 1.72, 1.72, 2.34, [0.52, 0.42, 0.34], 0.0);
    b.add_box(0.70, 1.02, 1.72, 1.82, 1.76, 2.26, [0.80, 0.79, 0.75], 0.0);
    b.add_box(-0.12, 0.12, 2.44, 2.46, 2.7, 2.9, WARM, 1.0);

    // Box of ribbed sheets with rails at its edges and doors at the back
    let white = [0.82, 0.83, 0.83];
    let rail = [0.58, 0.60, 0.62];
    let (bz0, bz1, by0, by1) = (-4.05f32, 1.45f32, 0.92f32, 3.36f32);
    b.add_box(-1.21, 1.21, by0, by1, bz0 + 0.02, bz1 - 0.02, white, 0.0);
    for y in [by0, by1 - 0.09] {
        b.add_box(-1.25, 1.25, y, y + 0.09, bz0, bz1, rail, 0.0);
    }
    for x in [-1.25f32, 1.17] {
        for z in [bz0, bz1 - 0.08] {
            b.add_box(x, x + 0.08, by0, by1, z, z + 0.08, rail, 0.0);
        }
    }
    for m in [-1.0f32, 1.0] {
        let n = 10;
        for k in 1..n {
            let z = bz0 + (bz1 - bz0) * k as f32 / n as f32;
            let (p, q) = if m < 0.0 { (-1.225, -1.21) } else { (1.21, 1.225) };
            b.add_box(p, q, by0 + 0.09, by1 - 0.09, z - 0.02, z + 0.02, white, 0.0);
        }
        // Livery: a band that rises towards the front
        let x = m * 1.229;
        plate(&mut b, &[[x, 1.30, -3.95], [x, 1.65, 1.35], [x, 2.75, 1.35], [x, 1.80, -3.95]], [m, 0.0, 0.0], PAINT, -1.0);
        plate(&mut b, &[[x, 1.86, -3.95], [x, 2.83, 1.35], [x, 2.92, 1.35], [x, 1.95, -3.95]], [m, 0.0, 0.0], [0.20, 0.21, 0.23], 0.0);
        // Bars and hinges of the doors
        for x in [0.30f32, 0.85] {
            b.add_box(m * x - 0.014, m * x + 0.014, by0 + 0.05, by1 - 0.06, bz0 - 0.03, bz0, STEEL, 0.0);
            b.add_box(m * x - 0.10, m * x + 0.04, 1.62, 1.66, bz0 - 0.05, bz0 - 0.02, STEEL, 0.0);
        }
        b.add_box(m * 0.92 - 0.24, m * 0.92 + 0.24, 0.59, 0.77, -4.09, -4.02, BLACK, 0.0);
        for (dx, look) in [(0.16f32, (TAIL, 2.0)), (0.0, ([1.0, 0.50, 0.08], 0.0)), (-0.16, ([0.78, 0.78, 0.76], 0.0))] {
            lens(&mut b, &|x, y| [x, y, -4.09], (m * (0.92 + dx), 0.68), (0.07, 0.07), -0.004, look);
        }
        b.add_box(m * 1.10 - 0.05, m * 1.10 + 0.05, by1 - 0.065, by1 - 0.03, bz0 - 0.012, bz0, TAIL, 2.0);
    }
    b.add_box(-0.008, 0.008, by0 + 0.09, by1 - 0.09, bz0 - 0.004, bz0 + 0.03, BLACK, 0.0);
    b.add_box(-1.18, 1.18, 0.44, 0.58, -4.08, -3.98, [0.60, 0.61, 0.62], 0.0);
    b.add_box(-0.26, 0.26, 0.60, 0.72, -4.10, -4.04, [0.84, 0.85, 0.82], 0.0);
    for m in [-1.0f32, 1.0] {
        wheel(&mut b, m * 0.98, 6, 0.47, 0.28, 0.14, m, Rim::Steel { hollow: false }, [0.62, 0.63, 0.64]);
        for at in [7, 9] {
            wheel(&mut b, m * 0.96, at, 0.47, 0.28, 0.24, m, Rim::Steel { hollow: true }, [0.62, 0.63, 0.64]);
        }
    }
    b.finish()
}

/// Fractions of the flags of a train car: parts of an end that is free, of one with another car behind it, and the
/// pantograph (`carPart` in the shaders).
const FREE: f32 = 0.1;
const JOINED: f32 = -0.1;
const PANTOGRAPH: f32 = -0.2;

/// Drum with its axis along `axis` (0 to the side, 2 ahead).
pub(crate) fn drum(b: &mut VoxelActorBuilder, c: V3, axis: usize, r: f32, half: f32, n: usize, col: V3, flag: f32) {
    let at = |i: usize, r: f32, d: f32| {
        let (s, k) = (i as f32 / n as f32 * std::f32::consts::TAU).sin_cos();
        let dir = if axis == 0 { [0.0, s, k] } else { [k, s, 0.0] };
        let mut p = [0, 1, 2].map(|j| c[j] + dir[j] * r);
        p[axis] += d;
        (p, dir)
    };
    let mut out = [0.0; 3];
    out[axis] = 1.0;
    for i in 0..n {
        let q = [at(i, r, -half), at(i + 1, r, -half), at(i + 1, r, half), at(i, r, half)];
        b.push_smooth(q.map(|q| q.0), q.map(|q| q.1), col, flag);
    }
    for s in [-1.0f32, 1.0] {
        let rim: Vec<V3> = (0..n).map(|i| at(i, r, s * half).0).collect();
        plate(b, &rim, out.map(|v| v * s), col, flag);
    }
}

/// Square bar between two points.
pub(crate) fn strut(b: &mut VoxelActorBuilder, p: V3, q: V3, r: f32, col: V3, flag: f32) {
    let d = unit(sub(q, p));
    let u = unit(cross(d, if d[0].abs() < 0.8 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] }));
    let w = cross(d, u);
    for (a, c) in [(u, w), (w, u)] {
        for s in [-1.0f32, 1.0] {
            let at = |p: V3, t: f32| [0, 1, 2].map(|k| p[k] + (a[k] * s + c[k] * t) * r);
            b.push_smooth([at(p, -1.0), at(q, -1.0), at(q, 1.0), at(p, 1.0)], [a.map(|v| v * s); 4], col, flag);
        }
    }
}

/// The ends of a train car from `r` on: a rounded cab where the train ends, a flat wall with a bellows where the next
/// car follows.
pub(crate) fn train_ends(b: &mut VoxelActorBuilder, r: f32, body: V3) {
    use std::f32::consts::FRAC_PI_2;
    const HALF: f32 = 1.39;
    const EAVES: f32 = 3.42;
    let reach = |y: f32| -> f32 {
        let line = [(0.42, 1.02), (1.0, 1.16), (1.75, 1.20), (2.95, 0.97), (EAVES, 0.80)];
        let k = (1..line.len() - 1).find(|&k| y < line[k].0).unwrap_or(line.len() - 1);
        let ((y0, a), (y1, c)) = (line[k - 1], line[k]);
        a + (c - a) * ramp(y0, y1, y)
    };
    // `v` is the height up to the eaves, from there on the angle over the roof
    let nose = |u: f32, v: f32| -> V3 {
        let (half, y, deep) = if v <= EAVES { (HALF, v, reach(v)) } else {
            let t = v - EAVES;
            (HALF * t.cos().max(0.0).powf(0.55), EAVES + 0.32 * t.sin().powf(0.75), 0.80 * t.cos().max(0.0).powf(0.5))
        };
        [half * u.sin().signum() * u.sin().abs().powf(0.45), y, r + deep * u.cos().max(0.0).powf(0.55)]
    };
    let mut us: Vec<f32> = [3.0f32, 8.0, 16.0, 28.0, 42.0, 52.0, 66.0, 80.0, 90.0].iter().map(|d| d.to_radians()).collect();
    us = us.iter().rev().map(|u| -u).chain([0.0]).chain(us.iter().copied()).collect();
    us[0] = -FRAC_PI_2;
    let vs = [0.42, 0.72, 1.03, 1.25, 1.72, 1.92, 2.30, 2.62, 2.88, 3.14, EAVES, EAVES + 0.25, EAVES + 0.6, EAVES + 1.0, EAVES + 1.35, EAVES + 1.55];
    let (skirt, mask, roof): (V3, V3, V3) = ([0.12, 0.125, 0.135], [0.020, 0.024, 0.032], [0.52, 0.54, 0.56]);
    let part = |u: f32, v: f32| -> usize {
        let u = u.abs().to_degrees();
        if v < 1.03 { 0 } else if (1.25..1.72).contains(&v) { 1 } else if (1.92..3.14).contains(&v) && u < 42.0 { 2 }
        else if (1.92..2.88).contains(&v) && (52.0..80.0).contains(&u) { 3 } else if v > EAVES + 0.25 { 4 } else { 5 }
    };
    for m in [-1.0f32, 1.0] {
        let f = |u: f32, v: f32| { let p = nose(u, v); [p[0], p[1], p[2] * m] };
        for (k, col, flag) in [(0, skirt, FREE), (1, [1.0; 3], -1.0 + FREE), (2, mask, FREE), (3, GLASS, FREE), (4, roof, FREE), (5, body, FREE)] {
            sheet(b, &f, &us, &vs, [0.0, 0.3, m], (col, flag, 0.0), &|u, v| part(u, v) != k);
        }
        // Place on the front at `x`, `y`
        let face = |x: f32, y: f32| { let s = (x.abs() / HALF).powf(1.0 / 0.45); m * (r + reach(y) * (1.0 - s * s).sqrt().powf(0.55)) };
        for s in [-1.0f32, 1.0] {
            // Lamps in a dark frame: white ahead, red behind, and the other pair unlit beside them
            let z = face(0.95, 1.49);
            b.add_box(s * 0.84 - 0.24, s * 0.84 + 0.24, 1.37, 1.61, z.min(z - m * 0.10), z.max(z - m * 0.10) + 0.012, mask, FREE);
            let (lit, flag) = if m > 0.0 { ([1.0, 0.96, 0.82], 1.0) } else { ([1.0, 0.14, 0.10], 2.0) };
            drum(b, [s * 0.95, 1.49, z + m * 0.012], 2, 0.088, 0.02, 14, lit, flag + FREE);
            drum(b, [s * 0.72, 1.49, z + m * 0.012], 2, 0.070, 0.02, 14, if m > 0.0 { [0.30, 0.03, 0.03] } else { [0.45, 0.46, 0.48] }, FREE);
            // Wiper, handrail beside the door, mirror
            strut(b, [s * 0.16, 1.95, face(0.16, 1.95) + m * 0.02], [s * 0.62, 2.55, face(0.62, 2.55) + m * 0.02], 0.012, BLACK, FREE);
            strut(b, [s * 1.415, 1.15, m * (r + 0.13)], [s * 1.415, 2.5, m * (r + 0.13)], 0.014, [0.62, 0.64, 0.66], FREE);
            b.add_box(s * 1.36 - 0.012, s * 1.36 + 0.012, 0.52, 1.02, (m * (r + 0.05)).min(m * (r + 0.45)), (m * (r + 0.05)).max(m * (r + 0.45)), [0.05; 3], FREE);
        }
        // Where the train goes, and its number
        let z = face(0.0, 3.02) + m * 0.004;
        plate(b, &[[-0.46, 2.94, z + m * 0.02], [0.46, 2.94, z + m * 0.02], [0.46, 3.08, z], [-0.46, 3.08, z]], [0.0, 0.0, m], [1.0, 0.56, 0.12], 1.0 + FREE);
        // Coupler under a flap
        let z = |a: f32, c: f32| ((m * a).min(m * c), (m * a).max(m * c));
        let (p, q) = z(r + 0.9, r + 1.30);
        b.add_box(-0.10, 0.10, 0.70, 0.90, p, q, [0.17, 0.17, 0.18], FREE);
        let (p, q) = z(r + 1.22, r + 1.36);
        b.add_box(-0.17, 0.17, 0.64, 0.96, p, q, [0.24, 0.24, 0.25], FREE);

        // The joined end
        let (e0, e1) = z(r, 5.34);
        b.add_box(-1.38, 1.38, 1.03, EAVES, e0, e1, body, JOINED);
        b.add_box(-1.41, 1.41, 1.25, 1.72, e0, e1, [1.0; 3], -1.0 + JOINED);
        b.add_box(-1.38, 1.38, 0.86, 1.03, e0, e1, [0.18, 0.20, 0.23], JOINED);
        for s in [-1.0f32, 1.0] {
            let (p, q) = z(4.52, 5.12);
            b.add_pane([s, 0.0, 0.0], [s * 1.386, s * 1.386, 1.92, 2.74, p, q], GLASS, JOINED);
            for (a, c) in [(4.48, 4.52), (5.12, 5.16)] {
                let (p, q) = z(a, c);
                b.add_box(s * 1.38 - 0.012, s * 1.38 + 0.012, 1.88, 2.78, p, q, BLACK, JOINED);
            }
            // Ladder and hoses
            strut(b, [s * 0.92, 0.95, m * 5.40], [s * 0.92, 3.3, m * 5.40], 0.014, [0.5, 0.5, 0.52], JOINED);
            strut(b, [s * 1.20, 0.95, m * 5.40], [s * 1.20, 3.3, m * 5.40], 0.014, [0.5, 0.5, 0.52], JOINED);
            for k in 0..8 {
                let y = 1.1 + 0.28 * k as f32;
                strut(b, [s * 0.92, y, m * 5.40], [s * 1.20, y, m * 5.40], 0.011, [0.5, 0.5, 0.52], JOINED);
            }
            strut(b, [s * 0.55, 0.92, m * 5.33], [s * 0.45, 0.68, m * 5.70], 0.025, BLACK, JOINED);
        }
        // Folds, up to the middle between the cars
        for k in 0..5 {
            let (w, h) = if k % 2 == 0 { (0.60, 3.10) } else { (0.54, 3.03) };
            let (p, q) = z(5.34 + 0.072 * k as f32, 5.34 + 0.072 * (k + 1) as f32);
            b.add_box(-w, w, 1.03, h, p, q, if k % 2 == 0 { [0.075, 0.077, 0.082] } else { [0.03; 3] }, JOINED);
        }
        let (p, q) = z(4.9, 5.70);
        b.add_box(-0.11, 0.11, 0.68, 0.90, p, q, [0.17, 0.17, 0.18], JOINED);
        train_top(b, 1.40, EAVES, 3.74, (r * m, 5.36 * m), JOINED);
    }
    train_top(b, 1.40, EAVES, 3.74, (-r, r), 0.0);
}

/// Bent roof between two places along the car.
fn train_top(b: &mut VoxelActorBuilder, half: f32, y0: f32, y1: f32, (z0, z1): (f32, f32), flag: f32) {
    let col = [0.52, 0.54, 0.56];
    let f = move |t: f32, z: f32| [half * t.cos().signum() * t.cos().abs().powf(0.55), y0 + (y1 - y0) * t.sin().max(0.0).powf(0.75), z];
    let ts = steps(0.0, std::f32::consts::PI, 14);
    sheet(b, &f, &ts, &[z0, 0.5 * (z0 + z1), z1], [0.0, 1.0, 0.0], (col, flag, 0.0), &all);
    if flag != 0.0 {
        for t in ts.windows(2) {
            plate(b, &[[0.0, y0, z1], f(t[0], z1), f(t[1], z1)], [0.0, 0.0, z1.signum()], col, flag);
        }
    }
}

/// What hangs under a train car and stands on it: bogies on the rails, chests, coolers, pantograph.
pub(crate) fn train_gear(b: &mut VoxelActorBuilder, r: f32) {
    let (iron, frame, tread, chest): (V3, V3, V3, V3) = ([0.075, 0.076, 0.082], [0.16, 0.165, 0.175], [0.40, 0.39, 0.38], [0.20, 0.21, 0.225]);
    b.add_box(-1.30, 1.30, 0.86, 1.03, -r, r, frame, 0.0);
    for bz in [-3.45f32, 3.45] {
        for z in [bz - 0.95, bz + 0.95] {
            for m in [-1.0f32, 1.0] {
                // The rails lie a little above the foot of the car
                drum(b, [m * 0.75, 0.55, z], 0, 0.39, 0.055, 18, tread, 0.0);
                drum(b, [m * 0.815, 0.55, z], 0, 0.27, 0.012, 14, iron, 0.0);
                drum(b, [m * 1.02, 0.55, z], 0, 0.13, 0.09, 10, frame, 0.0);
                // Coil springs beside the axle box
                for k in [-0.21f32, 0.21] {
                    b.add_box(m * 1.0 - 0.06, m * 1.0 + 0.06, 0.52, 0.74, z + k - 0.05, z + k + 0.05, iron, 0.0);
                }
            }
            drum(b, [0.0, 0.55, z], 0, 0.07, 0.72, 8, iron, 0.0);
        }
        for m in [-1.0f32, 1.0] {
            // Side frame that is bent down between the wheels, air spring, brake
            let line = [(-1.28f32, 0.74f32, 0.09f32), (-0.62, 0.74, 0.09), (-0.34, 0.60, 0.11), (0.34, 0.60, 0.11), (0.62, 0.74, 0.09), (1.28, 0.74, 0.09)];
            for w in line.windows(2) {
                let at = |(z, y, h): (f32, f32, f32), s: f32, x: f32| [m * x, y + s * h, bz + z];
                for (x, n) in [(1.10f32, m), (0.94, -m)] {
                    b.push_smooth([at(w[0], -1.0, x), at(w[1], -1.0, x), at(w[1], 1.0, x), at(w[0], 1.0, x)], [[n, 0.0, 0.0]; 4], frame, 0.0);
                }
                for s in [-1.0f32, 1.0] {
                    b.push_smooth([at(w[0], s, 0.94), at(w[1], s, 0.94), at(w[1], s, 1.10), at(w[0], s, 1.10)], [[0.0, s, 0.0]; 4], frame, 0.0);
                }
            }
            b.add_box(m * 1.02 - 0.17, m * 1.02 + 0.17, 0.70, 0.88, bz - 0.20, bz + 0.20, iron, 0.0);
            strut(b, [m * 1.13, 0.62, bz - 0.45], [m * 1.13, 0.88, bz - 0.15], 0.022, [0.52, 0.42, 0.08], 0.0);
        }
        b.add_box(-0.94, 0.94, 0.52, 0.80, bz - 0.24, bz + 0.24, frame, 0.0);
        b.add_box(-0.55, 0.55, 0.40, 0.74, bz - 0.68, bz - 0.36, iron, 0.0);
    }
    for m in [-1.0f32, 1.0] {
        for (z0, z1, y0) in [(-2.02f32, -1.22f32, 0.40f32), (-1.10, 0.18, 0.34), (0.30, 0.86, 0.44), (0.98, 2.02, 0.38)] {
            // Seen from outside both sides differ
            let (z0, z1) = if m > 0.0 { (z0, z1) } else { (-z1, -z0) };
            let (p, q) = if m > 0.0 { (0.50, 1.24) } else { (-1.24, -0.50) };
            b.add_box(p, q, y0, 0.86, z0, z1, chest, 0.0);
            let n = ((z1 - z0) / 0.42).round().max(1.0) as usize;
            for k in 0..n {
                let (a, c) = (z0 + (z1 - z0) * k as f32 / n as f32 + 0.03, z0 + (z1 - z0) * (k + 1) as f32 / n as f32 - 0.03);
                b.add_box(m * 1.245 - 0.008, m * 1.245 + 0.008, y0 + 0.04, 0.82, a, c, chest.map(|v| v * 1.25), 0.0);
                if k % 2 == 0 {
                    for j in 0..4 {
                        let y = y0 + 0.10 + 0.075 * j as f32;
                        b.add_box(m * 1.255 - 0.006, m * 1.255 + 0.006, y, y + 0.03, a + 0.05, c - 0.05, iron, 0.0);
                    }
                }
            }
        }
        // Rain gutters and seams of the skin
        for z in [-3.15f32, -1.65, 1.65, 3.15] {
            b.add_box(m * 1.384 - 0.006, m * 1.384 + 0.006, 1.04, 3.40, z - 0.008, z + 0.008, [0.30, 0.31, 0.32], 0.0);
        }
        b.add_box(m * 1.395 - 0.015, m * 1.395 + 0.015, 3.38, 3.42, -r, r, [0.42, 0.43, 0.45], 0.0);
        drum(b, [m * 0.30, 0.58, 0.0], 2, 0.15, 0.75, 12, iron, 0.0);
    }
    // Coolers with grilles and fans, ribs of the roof
    for z in [-1.25f32, 1.35] {
        let (w, top) = (0.80, 3.98);
        b.add_box(-w, w, 3.62, top - 0.05, z - 0.95, z + 0.95, [0.60, 0.62, 0.63], 0.0);
        b.add_box(-w + 0.07, w - 0.07, top - 0.05, top, z - 0.88, z + 0.88, [0.64, 0.66, 0.67], 0.0);
        for f in [-0.45f32, 0.45] {
            let rim: Vec<V3> = (0..16).map(|k| { let (s, c) = (k as f32 / 16.0 * std::f32::consts::TAU).sin_cos(); [0.33 * c, top + 0.006, z + f + 0.33 * s] }).collect();
            plate(b, &rim, [0.0, 1.0, 0.0], [0.05, 0.05, 0.055], 0.0);
            for k in 0..3 {
                let (s, c) = (k as f32 * std::f32::consts::PI / 3.0).sin_cos();
                strut(b, [-0.33 * c, top + 0.012, z + f - 0.33 * s], [0.33 * c, top + 0.012, z + f + 0.33 * s], 0.012, [0.46, 0.47, 0.48], 0.0);
            }
        }
        for m in [-1.0f32, 1.0] {
            for k in 0..9 {
                let u = z - 0.82 + 0.19 * k as f32;
                b.add_box(m * w - 0.008, m * w + 0.008, 3.72, 3.90, u, u + 0.11, [0.10, 0.10, 0.11], 0.0);
            }
        }
    }
    // Pantograph: four insulators, frame, lower and upper arm, head with two strips under the wire at 4.74
    let (flag, bar, z): (f32, V3, f32) = (PANTOGRAPH, [0.33, 0.34, 0.36], -3.35);
    for (x, w) in [(-0.52f32, -0.62f32), (0.52, -0.62), (-0.52, 0.62), (0.52, 0.62)] {
        for k in 0..3 {
            drum(b, [x, 3.70 + 0.07 * k as f32, z + w], 0, 0.045, 0.045, 8, [0.24, 0.10, 0.06], flag);
        }
    }
    let y = 3.93;
    for x in [-0.52f32, 0.52] { strut(b, [x, y, z - 0.72], [x, y, z + 0.72], 0.028, bar, flag); }
    for w in [-0.62f32, 0.10, 0.62] { strut(b, [-0.52, y, z + w], [0.52, y, z + w], 0.026, bar, flag); }
    let (foot, knee, head): (V3, V3, V3) = ([0.0, y + 0.04, z + 0.50], [0.0, 4.34, z - 0.62], [0.0, 4.66, z + 0.10]);
    strut(b, foot, knee, 0.040, bar, flag);
    strut(b, [0.10, y + 0.04, z + 0.30], [0.05, 4.29, z - 0.60], 0.014, bar, flag);
    for s in [-1.0f32, 1.0] { strut(b, [s * 0.06, knee[1], knee[2]], [s * 0.34, head[1], head[2]], 0.018, bar, flag); }
    strut(b, [-0.38, head[1], head[2]], [0.38, head[1], head[2]], 0.018, bar, flag);
    for w in [-0.16f32, 0.16] {
        let line = [[-0.92, 4.52, head[2] + w], [-0.72, 4.70, head[2] + w], [-0.5, 4.728, head[2] + w], [0.5, 4.728, head[2] + w], [0.72, 4.70, head[2] + w], [0.92, 4.52, head[2] + w]];
        for (k, q) in line.windows(2).enumerate() {
            strut(b, q[0], q[1], if k == 2 { 0.022 } else { 0.012 }, if k == 2 { [0.07; 3] } else { bar }, flag);
        }
    }
    for s in [-1.0f32, 1.0] { strut(b, [s * 0.38, head[1], head[2] - 0.16], [s * 0.38, head[1] + 0.04, head[2] + 0.16], 0.014, bar, flag); }
}
