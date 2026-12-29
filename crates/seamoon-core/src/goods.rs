//! Goods trains: an electric locomotive at either end, and wagons for boxes, liquids, coal and timber between them.
//! All of them share one mesh; the code of a car says which parts of it are shown (`carPart` in the shaders).

use crate::living_city::VoxelActorBuilder;
use crate::vehicle_body::{all, drum, plate, ramp, sheet, shoulder, steps, strut, V3};

type Mesh = (Vec<f32>, Vec<u16>);

/// What a car is: the code is this times 8, less than -8 in all.
pub const LOCOMOTIVE: u32 = 1;
pub const BOXES: u32 = 2;
pub const TANK: u32 = 3;
pub const COAL: u32 = 4;
pub const TIMBER: u32 = 5;

/// Behind the point of the flags of the parts of each, in this order, and of the frame below all the wagons.
const MARKS: [f32; 5] = [0.22, 0.42, 0.32, -0.42, 0.12];
const FRAME: f32 = -0.32;

const BLACK: V3 = [0.035, 0.037, 0.042];
const IRON: V3 = [0.075, 0.075, 0.08];
const GREY: V3 = [0.36, 0.37, 0.39];
const LIGHT: V3 = [0.66, 0.67, 0.68];
const GLASS: V3 = [0.10, 0.15, 0.20];
const PAINT: V3 = [1.0; 3];
const AMBER: V3 = [0.80, 0.52, 0.04];

pub(crate) fn cars() -> Mesh {
    let mut all = (Vec::new(), Vec::new());
    let parts = [
        (crate::herd::undercarriage(true), FRAME), (locomotive(), MARKS[0]), (crate::herd::boxes(), MARKS[1]),
        (tank(), MARKS[2]), (coal(), MARKS[3]), (timber(), MARKS[4]),
    ];
    for ((mut v, idx), mark) in parts {
        let base = all.0.len() / 10;
        assert!(base + v.len() / 10 <= u16::MAX as usize, "too many corners");
        v.iter_mut().skip(9).step_by(10).for_each(|f| *f += mark);
        all.0.extend(v);
        all.1.extend(idx.iter().map(|i| i + base as u16));
    }
    all
}

/// Upright round body between two heights.
fn upright(b: &mut VoxelActorBuilder, (x, z): (f32, f32), r: f32, y0: f32, y1: f32, n: usize, col: V3) {
    let ring = |a: f32| { let (s, c) = a.sin_cos(); (s, c) };
    let rim: Vec<V3> = steps(0.0, std::f32::consts::TAU, n).iter().map(|&a| { let (s, c) = ring(a); [x + s * r, y1, z + c * r] }).take(n).collect();
    for w in steps(0.0, std::f32::consts::TAU, n).windows(2) {
        let (p, q) = (ring(w[0]), ring(w[1]));
        b.push_smooth(
            [[x + p.0 * r, y0, z + p.1 * r], [x + q.0 * r, y0, z + q.1 * r], [x + q.0 * r, y1, z + q.1 * r], [x + p.0 * r, y1, z + p.1 * r]],
            [[p.0, 0.0, p.1], [q.0, 0.0, q.1], [q.0, 0.0, q.1], [p.0, 0.0, p.1]], col, 0.0,
        );
    }
    plate(b, &rim, [0.0, 1.0, 0.0], col, 0.0);
}

fn locomotive() -> Mesh {
    let (mut verts, mut idx) = crate::herd::undercarriage(false);
    let mut b = VoxelActorBuilder::new();
    let half = |y: f32| shoulder(y, 1.42, 3.02, 3.62, 0.55);
    // The ends are upright up to the windows and lean back from there
    let end = |y: f32| 5.22 - 0.60 * ramp(1.95, 3.10, y) - 0.38 * ramp(3.10, 3.62, y).powi(2);
    let plan = |t: f32| 1.0 - 0.06 * ramp(0.90, 1.0, t.abs()).powi(2);
    let ys = [1.02, 1.30, 1.62, 1.95, 2.12, 2.80, 3.02, 3.20, 3.36, 3.48, 3.56, 3.605, 3.62];
    let ts = [-1.0, -0.975, -0.95, -0.92, -0.86, -0.5, 0.0, 0.5, 0.86, 0.92, 0.95, 0.975, 1.0];
    let colour = |y: f32| if (1.30..1.62).contains(&y) { 1 } else if y > 3.36 { 2 } else { 0 };
    let looks = [(PAINT, -1.0, 0.0), (LIGHT, 0.0, 0.0), (GREY, 0.0, 0.0)];
    for m in [-1.0f32, 1.0] {
        let out = [m, 0.25, 0.0];
        let side = move |t: f32, y: f32| [m * half(y) * plan(t), y, t * end(y)];
        for (k, look) in looks.into_iter().enumerate() {
            sheet(&mut b, &side, &ts, &ys, out, look, &|_, y| colour(y) != k);
        }
        // Along the side by metres
        let skin = move |z: f32, y: f32| side(z / end(y), y);
        // Grilles of the engine room
        for k in 0..4 {
            let z = -3.02 + 1.55 * k as f32;
            sheet(&mut b, &skin, &[z, z + 1.36], &[2.06, 2.90], out, (BLACK, 0.0, 0.004), &all);
            for j in 0..9 {
                let y = 2.09 + 0.09 * j as f32;
                sheet(&mut b, &skin, &[z + 0.03, z + 1.33], &[y, y + 0.055], out, (GREY, 0.0, 0.016), &all);
            }
        }
        // At either end the window of the cab, its door with handrails and steps
        for e in [-1.0f32, 1.0] {
            let zs = |a: f32, c: f32| if e > 0.0 { steps(a, c, 4) } else { steps(-c, -a, 4) };
            sheet(&mut b, &skin, &zs(4.02, 4.60), &[2.08, 2.45, 2.82], out, (BLACK, 0.0, 0.008), &all);
            sheet(&mut b, &skin, &zs(4.07, 4.55), &[2.13, 2.45, 2.77], out, (GLASS, 0.0, 0.016), &all);
            for z in [3.32f32, 3.92] {
                sheet(&mut b, &skin, &zs(z - 0.007, z + 0.007), &[1.04, 2.0, 3.0], out, (BLACK, 0.0, 0.003), &all);
                strut(&mut b, [m * 1.47, 1.10, e * (z + if z < 3.5 { -0.07 } else { 0.07 })], [m * 1.47, 2.35, e * (z + if z < 3.5 { -0.07 } else { 0.07 })], 0.014, LIGHT, 0.0);
            }
            sheet(&mut b, &skin, &zs(3.42, 3.82), &[2.13, 2.77], out, (GLASS, 0.0, 0.006), &all);
            for y in [0.42f32, 0.72] {
                let (z0, z1) = (e * 3.40, e * 3.84);
                b.add_box(m * 1.30 - 0.12, m * 1.30 + 0.12, y, y + 0.035, z0.min(z1), z0.max(z1), AMBER, 0.0);
            }
            strut(&mut b, [m * 1.40, 0.40, e * 3.38], [m * 1.40, 1.02, e * 3.38], 0.018, IRON, 0.0);
            strut(&mut b, [m * 1.40, 0.40, e * 3.86], [m * 1.40, 1.02, e * 3.86], 0.018, IRON, 0.0);
        }
        // Boxes below, between the wheels
        for (z0, z1, y) in [(-1.75f32, -0.65f32, 0.42f32), (-0.55, 0.55, 0.36), (0.65, 1.75, 0.46)] {
            b.add_box(m * 1.12 - 0.22, m * 1.12 + 0.22, y, 1.02, z0, z1, [0.15, 0.155, 0.165], 0.0);
            for k in 0..3 {
                let y = y + 0.12 + 0.14 * k as f32;
                b.add_box(m * 1.345 - 0.008, m * 1.345 + 0.008, y, y + 0.05, z0 + 0.12, z1 - 0.12, IRON, 0.0);
            }
        }
        b.add_box(m * 1.36 - 0.05, m * 1.36 + 0.05, 0.92, 1.03, -5.15, 5.15, IRON, 0.0);
    }
    b.add_box(-1.30, 1.30, 0.86, 1.03, -5.15, 5.15, IRON, 0.0);
    // Roof between the two edges
    let us = [-1.0f32, -0.97, -0.90, -0.72, -0.4, 0.0, 0.4, 0.72, 0.90, 0.97, 1.0];
    sheet(&mut b, &|u: f32, t: f32| [u * half(3.62) * plan(t), 3.62 + 0.05 * (1.0 - u * u) * (1.0 - ramp(0.95, 1.0, t.abs())), t * end(3.62) + t.signum() * 0.16 * (1.0 - u.powi(4)) * ramp(0.95, 1.0, t.abs())], &us, &[-1.0, -0.95, 0.0, 0.95, 1.0], [0.0, 1.0, 0.0], (GREY, 0.0, 0.0), &all);
    b.add_box(-0.62, 0.62, 3.60, 3.90, -1.55, 1.55, [0.45, 0.46, 0.48], 0.0);
    for k in 0..9 {
        let z = -1.40 + 0.35 * k as f32;
        b.add_box(-0.66, 0.66, 3.64, 3.86, z - 0.03, z + 0.03, GREY, 0.0);
    }
    for z in [-0.75f32, 0.75] {
        upright(&mut b, (0.0, z), 0.42, 3.88, 3.95, 18, BLACK);
    }

    for m in [-1.0f32, 1.0] {
        let face = move |u: f32, y: f32| [u * half(y) * plan(1.0), y, m * (end(y) + 0.16 * (1.0 - u.powi(4)))];
        let out = [0.0, 0.2, m];
        let us = [-1.0f32, -0.97, -0.90, -0.72, -0.4, 0.0, 0.4, 0.72, 0.90, 0.97, 1.0];
        for (k, look) in looks.into_iter().enumerate() {
            sheet(&mut b, &face, &us, &ys, out, look, &|_, y| colour(y) != k);
        }
        for s in [-1.0f32, 1.0] {
            let u = |a: f32, c: f32| if s > 0.0 { steps(a, c, 4) } else { steps(-c, -a, 4) };
            sheet(&mut b, &face, &u(0.03, 0.90), &[2.08, 2.45, 2.82], out, (BLACK, 0.0, 0.005), &all);
            sheet(&mut b, &face, &u(0.07, 0.85), &[2.14, 2.45, 2.76], out, (GLASS, 0.0, 0.011), &all);
            let p = |u: f32, y: f32| { let p = face(u, y); [p[0], p[1], p[2] + m * 0.03] };
            strut(&mut b, p(s * 0.20, 2.02), p(s * 0.56, 2.60), 0.012, BLACK, 0.0);
            // Lamps: a white one over a red one
            let z = face(0.72, 1.46)[2];
            b.add_box(s * 0.98 - 0.26, s * 0.98 + 0.26, 1.33, 1.59, z.min(z - m * 0.1), z.max(z - m * 0.1) + 0.012 * m.max(0.0), BLACK, 0.0);
            drum(&mut b, [s * 1.08, 1.46, z + m * 0.015], 2, 0.095, 0.02, 16, [1.0, 0.96, 0.82], 1.0);
            drum(&mut b, [s * 0.85, 1.46, z + m * 0.015], 2, 0.070, 0.02, 14, [0.34, 0.03, 0.03], 0.0);
            // Rail for whoever cleans the windows, buffers
            strut(&mut b, p(s * 0.12, 1.99), p(s * 0.88, 1.99), 0.014, LIGHT, 0.0);
            drum(&mut b, [s * 0.86, 0.98, m * 5.42], 2, 0.09, 0.14, 12, IRON, 0.0);
            drum(&mut b, [s * 0.86, 0.98, m * 5.56], 2, 0.20, 0.03, 18, GREY, 0.0);
            strut(&mut b, [s * 0.32, 0.80, m * 5.36], [s * 0.36, 0.44, m * 5.44], 0.022, BLACK, 0.0);
        }
        let (z0, z1) = (m * 4.95, m * 5.36);
        b.add_box(-1.28, 1.28, 0.74, 1.06, z0.min(z1), z0.max(z1), [0.42, 0.05, 0.035], 0.0);
        // Snow plough, lamp in the brow, number
        plate(&mut b, &[[-1.15, 0.24, m * 5.10], [1.15, 0.24, m * 5.10], [1.20, 0.72, m * 5.34], [-1.20, 0.72, m * 5.34]], [0.0, 0.0, m], AMBER, 0.0);
        let z = face(0.0, 2.93)[2];
        b.add_box(-0.24, 0.24, 2.86, 3.04, z.min(z + m * 0.05), z.max(z + m * 0.05), BLACK, 0.0);
        for x in [-0.11f32, 0.11] {
            drum(&mut b, [x, 2.95, z + m * 0.055], 2, 0.075, 0.015, 14, [1.0, 0.96, 0.82], 1.0);
        }
        sheet(&mut b, &face, &steps(-0.22, 0.22, 2), &[1.72, 1.86], out, (LIGHT, 0.0, 0.012), &all);
    }
    // One arm up at the wire, the other one folded
    for (m, up) in [(-1.0f32, true), (1.0, false)] {
        let at = m * 2.75;
        for (x, z) in [(-0.5f32, -0.5f32), (0.5, -0.5), (-0.5, 0.5), (0.5, 0.5)] {
            for k in 0..3 {
                let y = 3.64 + 0.06 * k as f32;
                upright(&mut b, (x, at + z), 0.085, y, y + 0.035, 10, [0.32, 0.12, 0.06]);
            }
        }
        for x in [-0.5f32, 0.5] {
            strut(&mut b, [x, 3.84, at - 0.6], [x, 3.84, at + 0.6], 0.028, GREY, 0.0);
        }
        for z in [-0.5f32, 0.5] {
            strut(&mut b, [-0.5, 3.84, at + z], [0.5, 3.84, at + z], 0.028, GREY, 0.0);
        }
        let (knee, head) = if up { ([0.0, 4.22, at + m * 0.95], [0.0, 4.70, at - m * 0.25]) } else { ([0.0, 3.98, at + m * 1.0], [0.0, 4.02, at - m * 0.55]) };
        strut(&mut b, [0.0, 3.86, at - m * 0.5], knee, 0.036, GREY, 0.0);
        strut(&mut b, knee, head, 0.024, GREY, 0.0);
        for z in [-0.16f32, 0.16] {
            strut(&mut b, [-0.62, head[1] + 0.02, head[2] + z], [0.62, head[1] + 0.02, head[2] + z], 0.018, IRON, 0.0);
            for s in [-1.0f32, 1.0] {
                strut(&mut b, [s * 0.62, head[1] + 0.02, head[2] + z], [s * 0.86, head[1] - 0.12, head[2] + z], 0.014, IRON, 0.0);
            }
        }
        strut(&mut b, [0.0, head[1], head[2] - 0.16], [0.0, head[1], head[2] + 0.16], 0.018, IRON, 0.0);
    }
    let (v, i) = b.finish();
    let base = (verts.len() / 10) as u16;
    verts.extend(v);
    idx.extend(i.iter().map(|k| k + base));
    (verts, idx)
}

/// A long barrel with domed ends in saddles, a manhole on top with a grating to stand on.
fn tank() -> Mesh {
    let mut b = VoxelActorBuilder::new();
    let (y, r, l) = (2.38f32, 1.17f32, 4.95f32);
    let dome = |z: f32| (1.0 - ramp(l - 0.62, l, z.abs()).powi(2)).max(0.0).sqrt();
    let skin = |z: f32, a: f32| { let (s, c) = a.sin_cos(); [r * dome(z) * s, y + r * dome(z) * c, z] };
    let zs = [-l, -l + 0.02, -l + 0.08, -l + 0.20, -l + 0.38, -l + 0.62, -2.4, -0.9, 0.9, 2.4, l - 0.62, l - 0.38, l - 0.20, l - 0.08, l - 0.02, l];
    // Each strip faces its own way
    let at = steps(0.0, std::f32::consts::TAU, 28);
    for (w, z) in at.windows(2).flat_map(|w| zs.windows(2).map(move |z| (w, z))) {
        let c = [(z[0], w[0]), (z[1], w[0]), (z[1], w[1]), (z[0], w[1])];
        let n = c.map(|(z, a)| {
            let k = ramp(l - 0.62, l, z.abs());
            let (s, c) = a.sin_cos();
            crate::vehicle_body::unit([s * dome(z), c * dome(z), z.signum() * k * 1.2])
        });
        let band = z[0].abs() < 1.0 && z[1].abs() < 1.0;
        b.push_smooth(c.map(|(z, a)| skin(z, a)), n, if band { PAINT } else { [0.70, 0.71, 0.72] }, if band { -1.0 } else { 0.0 });
    }
    for z in [-3.5f32, 3.5] {
        // Straps and saddles
        for w in at.windows(2) {
            let p = |a: f32, z: f32| { let (s, c) = a.sin_cos(); [(r + 0.014) * s, y + (r + 0.014) * c, z] };
            let n = |a: f32| [a.sin(), a.cos(), 0.0];
            b.push_smooth([p(w[0], z - 0.06), p(w[0], z + 0.06), p(w[1], z + 0.06), p(w[1], z - 0.06)], [n(w[0]), n(w[0]), n(w[1]), n(w[1])], GREY, 0.0);
        }
        b.add_box(-1.12, 1.12, 1.08, 1.62, z - 0.16, z + 0.16, IRON, 0.0);
    }
    upright(&mut b, (0.0, 0.0), 0.34, 3.50, 3.74, 20, LIGHT);
    upright(&mut b, (0.0, 0.0), 0.39, 3.74, 3.79, 20, GREY);
    for z in [-0.95f32, 0.95] {
        upright(&mut b, (0.0, z), 0.10, 3.50, 3.72, 12, [0.50, 0.06, 0.04]);
    }
    for m in [-1.0f32, 1.0] {
        b.add_box(m * 0.66 - 0.20, m * 0.66 + 0.20, 3.50, 3.53, -1.5, 1.5, GREY, 0.0);
        for z in [-1.5f32, 0.0, 1.5] {
            strut(&mut b, [m * 0.86, 3.40, z], [m * 0.86, 4.12, z], 0.014, AMBER, 0.0);
        }
        for y in [3.82f32, 4.12] {
            strut(&mut b, [m * 0.86, y, -1.5], [m * 0.86, y, 1.5], 0.014, AMBER, 0.0);
        }
        // Ladder over the flank, plate with the warning, valve
        for z in [-0.22f32, 0.22] {
            strut(&mut b, [m * 1.27, 1.05, z], [m * 1.24, 2.60, z], 0.016, AMBER, 0.0);
            strut(&mut b, [m * 1.24, 2.60, z], [m * 0.86, 3.52, z], 0.016, AMBER, 0.0);
        }
        for k in 0..8 {
            let y = 1.20 + 0.30 * k as f32;
            let x = if y < 2.60 { 1.265 - 0.02 * (y - 1.05) } else { 1.24 - 0.413 * (y - 2.60) };
            strut(&mut b, [m * x, y, -0.22], [m * x, y, 0.22], 0.012, AMBER, 0.0);
        }
        plate(&mut b, &[[m * 1.186, 2.20, 2.2], [m * 1.186, 2.20, 2.75], [m * 1.186, 2.55, 2.75], [m * 1.186, 2.55, 2.2]], [m, 0.0, 0.0], [0.86, 0.42, 0.04], 0.0);
        drum(&mut b, [m * 0.85, 0.98, 0.0], 0, 0.09, 0.40, 12, GREY, 0.0);
        drum(&mut b, [m * 1.27, 0.98, 0.0], 0, 0.13, 0.03, 14, [0.50, 0.06, 0.04], 0.0);
    }
    b.finish()
}

/// Open wagon with ribs of steel, full of coal.
fn coal() -> Mesh {
    let mut b = VoxelActorBuilder::new();
    let rust: V3 = [0.27, 0.135, 0.085];
    let (w, l, y0, y1) = (1.32f32, 5.05f32, 1.12f32, 2.72f32);
    for m in [-1.0f32, 1.0] {
        b.add_box(m * w - 0.03, m * w + 0.03, y0, y1, -l, l, rust, 0.0);
        b.add_box(m * w - 0.07, m * w + 0.07, y1 - 0.02, y1 + 0.08, -l - 0.04, l + 0.04, rust.map(|c| c * 1.2), 0.0);
        b.add_box(m * w - 0.02, m * w + 0.06, y0 - 0.02, y0 + 0.12, -l, l, rust.map(|c| c * 0.8), 0.0);
        for k in 0..11 {
            let z = -l + 0.06 + (2.0 * l - 0.12) * k as f32 / 10.0;
            let x = m * (w + 0.055);
            b.add_box(x - 0.045, x + 0.045, y0, y1, z - 0.05, z + 0.05, rust.map(|c| c * 0.86), 0.0);
        }
        plate(&mut b, &[[m * (w + 0.034), 1.75, -0.40], [m * (w + 0.034), 1.75, 0.40], [m * (w + 0.034), 2.15, 0.40], [m * (w + 0.034), 2.15, -0.40]], [m, 0.0, 0.0], [0.70, 0.69, 0.64], 0.0);
        // Ends, each with a ladder
        b.add_box(-w, w, y0, y1, m * l - 0.03, m * l + 0.03, rust, 0.0);
        b.add_box(-w, w, y1 - 0.02, y1 + 0.08, m * l - 0.07, m * l + 0.07, rust.map(|c| c * 1.2), 0.0);
        for x in [-0.45f32, 0.45] {
            b.add_box(x - 0.05, x + 0.05, y0, y1, m * (l + 0.055) - 0.045, m * (l + 0.055) + 0.045, rust.map(|c| c * 0.86), 0.0);
        }
        for x in [0.78f32, 1.12] {
            strut(&mut b, [x, 0.95, m * (l + 0.09)], [x, y1, m * (l + 0.09)], 0.014, LIGHT, 0.0);
        }
        for k in 0..6 {
            let y = 1.10 + 0.27 * k as f32;
            strut(&mut b, [0.78, y, m * (l + 0.09)], [1.12, y, m * (l + 0.09)], 0.012, LIGHT, 0.0);
        }
    }
    // Two heaps as they fell, of lumps of every size
    let lump = |x: f32, z: f32, f: f32, p: f32| ((x * f + p).sin() * (z * f * 0.83 - p).cos() + (x * f * 1.7 - z * f * 1.3 + p * 2.0).sin() * 0.6) / 1.6;
    let heap = |x: f32, z: f32| {
        let far = (z.abs() - 2.5).abs();
        let top = 0.62 - 0.52 * (x * x + 0.30 * far * far).sqrt().min(1.25);
        let rough = 0.055 * lump(x, z, 9.0, 1.3) + 0.04 * lump(x, z, 21.0, 0.4) + 0.03 * lump(x, z, 43.0, 2.2);
        [x, 2.52 + top.max(-0.02) + rough, z]
    };
    let (nx, nz) = (16, 64);
    let p = |i: usize, k: usize| heap(-w + 0.03 + (2.0 * w - 0.06) * i as f32 / nx as f32, -l + 0.03 + (2.0 * l - 0.06) * k as f32 / nz as f32);
    for i in 0..nx {
        for k in 0..nz {
            let q = [p(i, k), p(i + 1, k), p(i + 1, k + 1), p(i, k + 1)];
            let c = 0.022 + 0.030 * ((i * 7 + k * 13) % 5) as f32 / 4.0;
            plate(&mut b, &q[..3], [0.0, 1.0, 0.0], [c, c, c * 1.08], 0.0);
            plate(&mut b, &[q[0], q[2], q[3]], [0.0, 1.0, 0.0], [c * 1.3, c * 1.3, c * 1.42], 0.0);
        }
    }
    b.finish()
}

/// Two stacks of logs between stakes, tied down.
fn timber() -> Mesh {
    let mut b = VoxelActorBuilder::new();
    b.add_box(-1.30, 1.30, 1.10, 1.17, -5.2, 5.2, [0.16, 0.12, 0.09], 0.0);
    for (s, (z0, z1)) in [(-5.0f32, -0.12f32), (0.12, 5.0)].into_iter().enumerate() {
        for z in [z0 + 0.8, z0 + 2.4, z1 - 0.8] {
            b.add_box(-1.34, 1.34, 1.17, 1.27, z - 0.07, z + 0.07, IRON, 0.0);
            for m in [-1.0f32, 1.0] {
                b.add_box(m * 1.36 - 0.05, m * 1.36 + 0.05, 1.05, 3.15, z - 0.06, z + 0.06, GREY, 0.0);
            }
        }
        let mut y = 1.27;
        for row in 0..7usize {
            let n = if row % 2 == 0 { 6 } else { 5 } - if row == 6 { 2 } else { 0 };
            let r = 1.28 / 6.0;
            for k in 0..n {
                let luck = |salt: usize| { let h = (s * 977 + row * 131 + k * 17 + salt * 7919) as u32; (h.wrapping_mul(0x9E37_79B1) >> 8 & 1023) as f32 / 1023.0 };
                let r1 = r * (0.86 + 0.13 * luck(1));
                let x = (k as f32 - 0.5 * (n as f32 - 1.0)) * 2.0 * r;
                let (a, c) = (z0 + 0.22 * luck(2), z1 - 0.22 * luck(3));
                let bark = [0.23 + 0.10 * luck(4), 0.155 + 0.06 * luck(4), 0.105 + 0.035 * luck(4)];
                let turn = |i: usize| { let (s, c) = (i as f32 / 9.0 * std::f32::consts::TAU + luck(5)).sin_cos(); [c, s, 0.0] };
                for i in 0..9 {
                    let (n0, n1) = (turn(i), turn(i + 1));
                    let p = |n: V3, z: f32| [x + n[0] * r1, y + r + n[1] * r1, z];
                    b.push_smooth([p(n0, a), p(n1, a), p(n1, c), p(n0, c)], [n0, n1, n1, n0], bark, 0.0);
                }
                for (e, z) in [(-1.0f32, a), (1.0, c)] {
                    for (part, off, col) in [(1.0, 0.0, bark), (0.90, 0.006, [0.66, 0.48, 0.28]), (0.42, 0.012, [0.52, 0.33, 0.17])] {
                        let rim: Vec<V3> = (0..9).map(|i| { let n = turn(i); [x + n[0] * r1 * part, y + r + n[1] * r1 * part, z + e * off] }).collect();
                        plate(&mut b, &rim, [0.0, 0.0, e], col, 0.0);
                    }
                }
            }
            y += r * 1.74;
        }
        for z in [z0 + 1.6, z1 - 1.6] {
            let line = [[-1.30, 1.2, z], [-1.30, 3.3, z], [-0.92, y + 0.10, z], [0.92, y + 0.10, z], [1.30, 3.3, z], [1.30, 1.2, z]];
            for w in line.windows(2) {
                strut(&mut b, w[0], w[1], 0.022, [0.78, 0.40, 0.04], 0.0);
            }
        }
    }
    b.finish()
}
