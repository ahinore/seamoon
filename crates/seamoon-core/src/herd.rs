//! Cattle, fishing boat and goods wagon as actor meshes with curved skins.

use crate::living_city::VoxelActorBuilder;

use crate::vehicle_body::{all, sheet, unit, cross, sub, V3};

type Mesh = (Vec<f32>, Vec<u16>);
const TAU: f32 = std::f32::consts::TAU;

/// A round limb along a path of `(centre, half width, half height)`; colour by place and direction of the skin.
fn limb(b: &mut VoxelActorBuilder, path: &[(V3, f32, f32)], segs: usize, col: &dyn Fn(V3, V3) -> V3) { limb_as(b, path, segs, col, 0.0) }

fn limb_as(b: &mut VoxelActorBuilder, path: &[(V3, f32, f32)], segs: usize, col: &dyn Fn(V3, V3) -> V3, flag: f32) {
    let n = path.len();
    let ring = |i: usize, k: usize| -> (V3, V3) {
        let (p, w, h) = path[i];
        let t = unit(sub(path[(i + 1).min(n - 1)].0, path[i.saturating_sub(1)].0));
        let side = [1.0, 0.0, 0.0];
        let up = unit(cross(t, side));
        let (s, c) = (k as f32 / segs as f32 * TAU).sin_cos();
        let q = [0, 1, 2].map(|j| p[j] + side[j] * c * w + up[j] * s * h);
        (q, unit([0, 1, 2].map(|j| side[j] * c / w.max(1e-3) + up[j] * s / h.max(1e-3))))
    };
    // Slope along the limb as well
    let round = |i: usize, k: usize| -> (V3, V3) {
        let (p, o) = ring(i, k);
        let along = sub(ring((i + 1).min(n - 1), k).0, ring(i.saturating_sub(1), k).0);
        let about = sub(ring(i, k + 1).0, ring(i, k + segs - 1).0);
        let m = cross(along, about);
        if m.iter().all(|v| v.abs() < 1e-7) { return (p, o) }
        let m = unit(m);
        (p, if m[0] * o[0] + m[1] * o[1] + m[2] * o[2] < 0.0 { m.map(|v| -v) } else { m })
    };
    for i in 0..n - 1 {
        for k in 0..segs {
            let q = [round(i, k), round(i, k + 1), round(i + 1, k + 1), round(i + 1, k)];
            tinted(b, q, q.map(|q| col(q.0, q.1)), flag);
        }
    }
}

/// A facet; slopes that turn away from it are laid flat.
pub(crate) fn face(b: &mut VoxelActorBuilder, q: [(V3, V3); 4], col: V3, flag: f32) { tinted(b, q, [col; 4], flag) }

fn tinted(b: &mut VoxelActorBuilder, q: [(V3, V3); 4], col: [V3; 4], flag: f32) {
    let dot = |a: V3, b: V3| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let sum = [0, 1, 2].map(|j| q.iter().map(|q| q.1[j]).sum::<f32>());
    // Four corners in one piece, if they agree with both halves
    let half = |t: [usize; 3]| cross(sub(q[t[1]].0, q[t[0]].0), sub(q[t[2]].0, q[t[0]].0));
    let whole = [[0usize, 1, 2], [0, 2, 3]].into_iter().all(|t| {
        let x = half(t);
        let l = dot(x, x).sqrt();
        let s = if dot(half([0, 1, 2]), sum) < 0.0 { -1.0 } else { 1.0 };
        l > 1e-6 && t.iter().all(|&k| dot(q[k].1, x) * s > 0.08 * l)
    });
    if whole {
        return b.push_tinted(q.map(|q| q.0), q.map(|q| q.1), col, flag);
    }
    for t in [[0usize, 1, 2], [0, 2, 3]] {
        let x = cross(sub(q[t[1]].0, q[t[0]].0), sub(q[t[2]].0, q[t[0]].0));
        if dot(x, x) < 1e-12 { continue }
        let x = unit(x);
        let x = if dot(x, sum) < 0.0 { x.map(|v| -v) } else { x };
        let n = t.map(|k| if dot(q[k].1, x) < 0.08 { x } else { q[k].1 });
        b.push_tinted([q[t[0]].0, q[t[1]].0, q[t[2]].0, q[t[2]].0], [n[0], n[1], n[2], n[2]], [col[t[0]], col[t[1]], col[t[2]], col[t[2]]], flag);
    }
}

/// Bird of passage, 2.6 m across: the body and the inner wings take the colour of its kind, the flight feathers are dark.
/// The wings beat about `(±0.16, 0.10, 0.05)`.
pub(crate) fn bird() -> Mesh {
    let mut b = VoxelActorBuilder::new();
    let shade = |lo: f32| move |_: V3, n: V3| { let v = lo + (1.0 - lo) * (0.5 - 0.5 * n[1]); [v, v, v] };
    // Breast, neck and head; paler below
    let body = [(-0.62, 0.085, 0.030, 0.026), (-0.50, 0.080, 0.085, 0.070), (-0.30, 0.060, 0.135, 0.115), (-0.05, 0.045, 0.165, 0.145), (0.18, 0.045, 0.160, 0.145), (0.38, 0.065, 0.115, 0.110), (0.54, 0.090, 0.070, 0.070), (0.70, 0.105, 0.052, 0.054), (0.80, 0.118, 0.058, 0.060), (0.90, 0.120, 0.060, 0.060), (0.985, 0.112, 0.040, 0.040), (1.02, 0.106, 0.012, 0.012)].map(|(z, y, w, h): (f32, f32, f32, f32)| ([0.0, y, z], w, h));
    limb_as(&mut b, &body, 14, &shade(0.72), -1.0);
    limb(&mut b, &[([0.0, 0.106, 0.99], 0.024, 0.020), ([0.0, 0.098, 1.08], 0.015, 0.012), ([0.0, 0.088, 1.15], 0.002, 0.002)], 8, &|_, _| [0.86, 0.52, 0.10]);
    for e in [-1.0f32, 1.0] {
        limb(&mut b, &[([e * 0.050, 0.135, 0.925], 0.001, 0.001), ([e * 0.052, 0.135, 0.935], 0.010, 0.010), ([e * 0.050, 0.135, 0.945], 0.001, 0.001)], 6, &|_, _| [0.012, 0.010, 0.010]);
        // Feet laid back under the tail
        limb(&mut b, &[([e * 0.050, -0.055, -0.22], 0.012, 0.012), ([e * 0.045, -0.015, -0.60], 0.008, 0.008), ([e * 0.045, 0.000, -0.70], 0.022, 0.004)], 5, &|_, _| [0.60, 0.34, 0.10]);
    }
    // A feather or strip of wing seen from both sides
    let mut vane = |q: [V3; 4], c: [V3; 4], flag: f32| {
        let n = unit(cross(sub(q[1], q[0]), sub(q[3], q[0])));
        let n = if n[1] < 0.0 { n.map(|v| -v) } else { n };
        tinted(&mut b, q.map(|p| (p, n)), c, flag);
        let under = q.map(|p| [p[0] - n[0] * 0.004, p[1] - n[1] * 0.004, p[2] - n[2] * 0.004]);
        tinted(&mut b, under.map(|p| (p, n.map(|v| -v))), c.map(|c| c.map(|v| v * 0.86)), flag);
    };
    for k in 0..9 {
        let a = (k as f32 - 4.0) * 0.105;
        let (s, c) = a.sin_cos();
        let l = 0.43 - 0.012 * (k as f32 - 4.0).powi(2);
        let at = |d: f32, w: f32| [s * d + c * w, 0.082 - 0.004 * (k as f32 - 4.0).abs(), -0.52 - c * d + s * w];
        let (base, tip) = ([0.86; 3], if k % 8 == 0 { [0.95; 3] } else { [0.52; 3] });
        vane([at(0.0, -0.016), at(0.0, 0.016), at(l, 0.036), at(l, -0.036)], [base, base, tip, tip], -1.0);
    }
    for e in [-1.0f32, 1.0] {
        let flag = if e < 0.0 { -8.0 } else { -9.0 };
        // Arm: leading edge, trailing edge and camber at stations outwards
        let st = [(0.10f32, 0.27f32, -0.20f32, 0.030f32), (0.30, 0.33, -0.25, 0.040), (0.50, 0.37, -0.25, 0.036), (0.70, 0.36, -0.23, 0.028), (0.84, 0.31, -0.19, 0.020)];
        let y = |x: f32| 0.105 + 0.06 * (x * 2.0).sin() * x.min(0.6);
        for w in st.windows(2) {
            let row = |s: (f32, f32, f32, f32), t: f32, up: f32| [e * s.0, y(s.0) + up * s.3 * (t * 3.1416).sin().max(0.0).powf(0.6) + 0.004 * up, s.1 + (s.2 - s.1) * t];
            for j in 0..6 {
                let (t0, t1) = (j as f32 / 6.0, (j + 1) as f32 / 6.0);
                for up in [1.0f32, -0.25] {
                    let q = [row(w[0], t0, up), row(w[1], t0, up), row(w[1], t1, up), row(w[0], t1, up)];
                    let n = unit(cross(sub(q[1], q[0]), sub(q[3], q[0])));
                    let n = if n[1] * up < 0.0 { n.map(|v| -v) } else { n };
                    let c = if up > 0.0 { [0.98, 0.90, 0.96, 0.84, 0.92, 0.74][j] } else { 0.95 };
                    face(&mut b, q.map(|p| (p, n)), [c; 3], flag);
                }
            }
        }
        let mut vane = |q: [V3; 4], c: [V3; 4]| {
            let n = [0.0, 1.0, 0.0];
            tinted(&mut b, q.map(|p| (p, n)), c, flag);
            tinted(&mut b, q.map(|p| ([p[0], p[1] - 0.005, p[2]], [0.0, -1.0, 0.0])), c.map(|c| c.map(|v| v * 0.86)), flag);
        };
        // Secondaries along the trailing edge
        for k in 0..11 {
            let x = 0.13 + 0.066 * k as f32;
            let (z, l) = (-0.19 - 0.05 * (x * 3.0).sin(), 0.13);
            let at = |dx: f32, d: f32| [e * (x + dx + d * 0.18), y(x) - 0.004 - 0.002 * (k % 2) as f32 - 0.05 * d, z + 0.05 - d];
            vane([at(-0.036, 0.0), at(0.036, 0.0), at(0.030, l), at(-0.030, l)], [[0.70; 3], [0.70; 3], [0.46; 3], [0.46; 3]]);
        }
        // Primaries fan out at the hand, apart at their tips
        for k in 0..9 {
            let t = k as f32 / 8.0;
            let a = 0.12 + 1.36 * t;
            let (s, c) = a.sin_cos();
            let root = [0.83 - 0.01 * t, 0.05 + 0.20 * t];
            let l = 0.36 + 0.24 * (t * 2.6).sin();
            // From straight back to nearly straight out
            let at = |d: f32, w: f32| [e * (root[0] + s * d + c * w), y(0.84) + 0.002 * k as f32 + 0.05 * d * d + 0.03 * t * d, root[1] - c * d + s * w];
            let (dark, mid) = ([0.040, 0.042, 0.050], [0.16, 0.165, 0.18]);
            vane([at(0.0, -0.030), at(0.0, 0.030), at(l * 0.62, 0.034), at(l * 0.62, -0.034)], [mid, mid, dark, dark]);
            vane([at(l * 0.62, -0.034), at(l * 0.62, 0.034), at(l, 0.010), at(l, -0.014)], [dark; 4]);
        }
    }
    b.finish()
}

/// Black and white cow, 1.45 m at the shoulder.
pub(crate) fn cow() -> Mesh {
    let mut b = VoxelActorBuilder::new();
    let (white, black, pink) = ([0.74, 0.72, 0.67], [0.035, 0.032, 0.032], [0.62, 0.38, 0.34]);
    // Patches: a few round fields, their edge broken a little
    let coat = move |p: V3, _: V3| {
        let near = |c: V3, r: f32| ((p[0] - c[0]).powi(2) * 0.6 + (p[1] - c[1]).powi(2) + (p[2] - c[2]).powi(2)).sqrt() < r + 0.05 * (17.0 * p[2] + 9.0 * p[1]).sin() + 0.03 * (31.0 * p[1] + 5.0 * p[0]).sin();
        if near([0.32, 1.22, 0.42], 0.36) || near([-0.36, 1.12, -0.42], 0.40) || near([0.34, 1.20, -0.72], 0.24) || near([-0.30, 1.38, 0.55], 0.24) || near([0.0, 1.46, -0.10], 0.17) || p[2] > 1.02 && p[1] > 1.12 && !(p[0].abs() < 0.045 && p[1] > 1.30) { black } else { white }
    };
    let body: Vec<(V3, f32, f32)> = [
        (-1.04, 1.16, 0.06, 0.10), (-1.00, 1.15, 0.17, 0.22), (-0.90, 1.12, 0.25, 0.30), (-0.74, 1.09, 0.30, 0.35), (-0.55, 1.06, 0.33, 0.38), (-0.30, 1.03, 0.36, 0.41), (-0.05, 1.02, 0.375, 0.42),
        (0.20, 1.03, 0.36, 0.415), (0.42, 1.05, 0.325, 0.41), (0.62, 1.07, 0.285, 0.39), (0.80, 1.10, 0.225, 0.33), (0.92, 1.13, 0.155, 0.25), (1.00, 1.16, 0.06, 0.12),
    ].map(|r| ([0.0, r.1, r.0], r.2, r.3)).to_vec();
    let body: Vec<(V3, f32, f32)> = (0..body.len() - 1).flat_map(|i| {
        let (p, q) = (body[i], body[i + 1]);
        let n = if i < 2 || i + 3 > body.len() { 1 } else { 4 };
        let (o, e) = (body[i.saturating_sub(1)], body[(i + 2).min(body.len() - 1)]);
        (0..n).map(move |k| {
            let t = k as f32 / n as f32;
            let g = |a: f32, b: f32, c: f32, d: f32| b + 0.5 * t * (c - a + t * (2.0 * a - 5.0 * b + 4.0 * c - d + t * (3.0 * (b - c) + d - a)));
            ([0.0, g(o.0[1], p.0[1], q.0[1], e.0[1]), g(o.0[2], p.0[2], q.0[2], e.0[2])], g(o.1, p.1, q.1, e.1), g(o.2, p.2, q.2, e.2))
        })
    }).chain([body[body.len() - 1]]).collect();
    limb(&mut b, &body, 36, &coat);
    limb(&mut b, &[([0.0, 1.14, 0.68], 0.17, 0.30), ([0.0, 1.24, 0.90], 0.135, 0.235), ([0.0, 1.34, 1.08], 0.105, 0.175), ([0.0, 1.41, 1.22], 0.095, 0.14)], 14, &coat);
    // Head with a white blaze and a pale muzzle
    let mask = move |p: V3, n: V3| if p[2] > 1.62 { pink } else { coat(p, n) };
    limb(&mut b, &[([0.0, 1.47, 1.15], 0.03, 0.03), ([0.0, 1.455, 1.19], 0.10, 0.10), ([0.0, 1.43, 1.28], 0.122, 0.13), ([0.0, 1.38, 1.40], 0.108, 0.118), ([0.0, 1.31, 1.52], 0.082, 0.095), ([0.0, 1.245, 1.63], 0.080, 0.080), ([0.0, 1.20, 1.70], 0.088, 0.072), ([0.0, 1.17, 1.75], 0.066, 0.052), ([0.0, 1.16, 1.77], 0.01, 0.01)], 14, &mask);
    for m in [-1.0f32, 1.0] {
        let d = move |_: V3, _: V3| black;
        // Ears, eyes, nostrils, horns
        limb(&mut b, &[([m * 0.11, 1.49, 1.20], 0.02, 0.02), ([m * 0.17, 1.485, 1.18], 0.045, 0.055), ([m * 0.25, 1.46, 1.16], 0.04, 0.045), ([m * 0.31, 1.44, 1.15], 0.008, 0.01)], 8, &d);
        limb(&mut b, &[([m * 0.112, 1.44, 1.305], 0.004, 0.004), ([m * 0.116, 1.435, 1.32], 0.012, 0.020), ([m * 0.112, 1.43, 1.335], 0.004, 0.004)], 6, &|_, _| [0.01, 0.008, 0.008]);
        limb(&mut b, &[([m * 0.036, 1.215, 1.735], 0.010, 0.014), ([m * 0.038, 1.205, 1.765], 0.010, 0.014)], 6, &|_, _| [0.10, 0.04, 0.04]);
        limb(&mut b, &[([m * 0.07, 1.54, 1.20], 0.020, 0.020), ([m * 0.12, 1.60, 1.20], 0.016, 0.016), ([m * 0.135, 1.68, 1.215], 0.004, 0.004)], 7, &|_, _| [0.52, 0.46, 0.34]);
        let shank = move |p: V3, n: V3| if p[1] < 0.075 { [0.05, 0.042, 0.038] } else if p[1] < 0.62 { white } else { coat(p, n) };
        // Fore leg, hind leg
        limb(&mut b, &[([m * 0.17, 1.12, 0.60], 0.07, 0.17), ([m * 0.195, 0.90, 0.62], 0.082, 0.135), ([m * 0.20, 0.72, 0.62], 0.068, 0.085), ([m * 0.20, 0.52, 0.625], 0.052, 0.058), ([m * 0.20, 0.45, 0.63], 0.055, 0.060), ([m * 0.20, 0.38, 0.62], 0.040, 0.044), ([m * 0.20, 0.17, 0.62], 0.036, 0.040), ([m * 0.20, 0.10, 0.63], 0.046, 0.052), ([m * 0.20, 0.07, 0.64], 0.050, 0.062), ([m * 0.20, 0.0, 0.65], 0.058, 0.074)], 10, &shank);
        limb(&mut b, &[([m * 0.17, 1.16, -0.72], 0.09, 0.22), ([m * 0.20, 0.95, -0.70], 0.115, 0.20), ([m * 0.205, 0.78, -0.70], 0.090, 0.145), ([m * 0.20, 0.62, -0.76], 0.056, 0.085), ([m * 0.20, 0.52, -0.82], 0.046, 0.066), ([m * 0.20, 0.42, -0.81], 0.040, 0.050), ([m * 0.20, 0.18, -0.77], 0.037, 0.042), ([m * 0.20, 0.10, -0.76], 0.046, 0.052), ([m * 0.20, 0.07, -0.75], 0.050, 0.062), ([m * 0.20, 0.0, -0.74], 0.058, 0.074)], 10, &shank);
        // Udder with teats
        limb(&mut b, &[([m * 0.07, 0.74, -0.62], 0.05, 0.05), ([m * 0.08, 0.66, -0.52], 0.10, 0.10), ([m * 0.08, 0.66, -0.36], 0.09, 0.09), ([m * 0.07, 0.72, -0.24], 0.04, 0.04)], 10, &|_, _| pink);
        for z in [-0.52, -0.38] { limb(&mut b, &[([m * 0.09, 0.59, z], 0.018, 0.018), ([m * 0.09, 0.53, z], 0.013, 0.013)], 6, &|_, _| pink); }
    }
    // Tail with its tassel
    limb(&mut b, &[([0.0, 1.38, -0.98], 0.035, 0.035), ([0.0, 1.33, -1.06], 0.028, 0.028), ([0.0, 1.05, -1.09], 0.020, 0.020), ([0.0, 0.75, -1.07], 0.017, 0.017), ([0.0, 0.66, -1.07], 0.045, 0.040), ([0.0, 0.50, -1.07], 0.035, 0.032), ([0.0, 0.42, -1.07], 0.005, 0.005)], 8, &|p, _| if p[1] < 0.72 { black } else { white });
    b.finish()
}

/// Small fishing boat, 9 m, with squid lamps; the water line is at `y = 0`.
pub(crate) fn fishing_boat() -> Mesh {
    let mut b = VoxelActorBuilder::new();
    let (hull, trim, wood, steel) = ([0.70, 0.71, 0.70], [0.055, 0.19, 0.34], [0.30, 0.215, 0.135], [0.42, 0.43, 0.44]);
    let beam = |z: f32| 1.32 * (1.0 - ((z + 1.3) / 6.1).max(0.0).powf(2.4)).max(0.0).powf(0.75) * (1.0 - 0.10 * ((-z - 2.0) / 2.3).max(0.0).powi(2));
    let rim = |z: f32| 0.76 + 0.016 * (z + 1.5).max(0.0).powi(2);
    let zs = [-4.3, -3.4, -2.2, -1.0, 0.2, 1.3, 2.3, 3.1, 3.8, 4.3, 4.62, 4.77];
    for m in [-1.0f32, 1.0] {
        let side = move |z: f32, v: f32| { let y = -0.5 + (rim(z) + 0.5) * v; [m * beam(z) * (0.42 + 0.58 * (v * 1.571).sin().powf(0.75)), y, z - 0.35 * (1.0 - v) * (z / 4.7).max(0.0).powi(3)] };
        for (vs, col) in [(&[0.0f32, 0.36][..], [0.27, 0.07, 0.05]), (&[0.36, 0.41], hull), (&[0.41, 0.6, 0.86], hull), (&[0.86, 1.0], trim)] { sheet(&mut b, &side, &zs, vs, [m, 0.1, 0.0], (col, 0.0, 0.0), &all); }
        let inner = move |z: f32, v: f32| [m * (beam(z) - 0.07).max(0.0), 0.42 + (rim(z) - 0.42) * v, z.min(4.5)];
        sheet(&mut b, &inner, &zs[..10], &[0.0, 1.0], [-m, 0.0, 0.0], (hull, 0.0, 0.0), &all);
        let cap = move |z: f32, u: f32| [m * (beam(z) - 0.09 + 0.14 * u).max(0.0), rim(z) + 0.012, z];
        sheet(&mut b, &cap, &zs, &[0.0, 1.0], [0.0, 1.0, 0.0], (wood, 0.0, 0.0), &all);
        // Tyres for fenders, rails on the bow
        for z in [-3.0f32, -0.8, 1.4] { ring(&mut b, [m * (beam(z) + 0.07), 0.38, z], 0.20, 0.07, [1.0, 0.0, 0.0], [0.04, 0.04, 0.042]); }
        for z in [1.6f32, 2.6, 3.6] { limb(&mut b, &[([m * (beam(z) - 0.05), rim(z), z], 0.018, 0.018), ([m * (beam(z) - 0.05), rim(z) + 0.5, z], 0.018, 0.018)], 6, &|_, _| steel); }
        for w in [1.6f32, 2.6, 3.6, 4.4].windows(2) { let p = |z: f32| ([m * (beam(z) - 0.05).max(0.02), rim(z) + 0.5, z], 0.016, 0.016); limb(&mut b, &[p(w[0]), p(w[1])], 6, &|_, _| steel); }
    }
    sheet(&mut b, &|z, u| [u * (beam(z) - 0.06).max(0.0), 0.43 + if z > 2.2 { 0.28 } else { 0.0 }, z], &[-4.25, -2.0, 0.0, 2.2, 2.21, 3.2, 4.0, 4.5], &[-1.0, 0.0, 1.0], [0.0, 1.0, 0.0], (wood, 0.0, 0.0), &all);
    sheet(&mut b, &|u, v| { let y = -0.5 + (rim(-4.3) + 0.5) * v; [u * beam(-4.3) * (0.42 + 0.58 * (v * 1.571).sin().powf(0.75)), y, -4.3] }, &[-1.0, 0.0, 1.0], &[0.0, 0.36, 0.7, 1.0], [0.0, 0.0, -1.0], (hull, 0.0, 0.0), &all);
    // Wheelhouse with leaning panes
    let house = |u: f32, v: f32| -> V3 {
        let (w, z0, z1) = (0.84 - 0.05 * v, -1.5 + 0.05 * v, 0.80 + 0.16 * v);
        let y = 0.43 + 2.02 * v;
        match u as i32 { 0 => [-w, y, z1], 1 => [w, y, z1], 2 => [w, y, z0], 3 => [-w, y, z0], _ => [-w, y, z1] }
    };
    let faces: [V3; 4] = [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]];
    for (k, out) in faces.into_iter().enumerate() {
        let k = k as f32;
        let f = move |u: f32, v: f32| { let (p, q) = (house(k, v), house(k + 1.0, v)); [0, 1, 2].map(|i| p[i] + (q[i] - p[i]) * u) };
        sheet(&mut b, &f, &[0.0, 1.0], &[0.0, 1.0], out, (hull, 0.0, 0.0), &all);
        sheet(&mut b, &f, &[0.0, 1.0], &[0.02, 0.10], out, (trim, 0.0, 0.004), &all);
        for (a, c) in if k == 2.0 { vec![(0.55, 0.92)] } else { vec![(0.07, 0.34), (0.38, 0.62), (0.66, 0.93)] } { sheet(&mut b, &f, &[a, c], &[0.60, 0.88], out, ([0.045, 0.07, 0.09], 0.0, 0.008), &all); }
        if k == 2.0 { sheet(&mut b, &f, &[0.12, 0.46], &[0.05, 0.90], out, (wood, 0.0, 0.008), &all); }
    }
    b.add_box(-0.98, 0.98, 2.45, 2.52, -1.72, 1.18, trim, 0.0);
    b.add_box(-0.92, 0.92, 2.52, 2.56, -1.64, 1.10, hull, 0.0);
    // Mast, radar, stay with lamps, winch, net, floats, boxes
    limb(&mut b, &[([0.0, 2.5, -0.5], 0.05, 0.05), ([0.0, 5.0, -0.55], 0.03, 0.03)], 8, &|_, _| steel);
    limb(&mut b, &[([0.0, 2.55, 0.5], 0.05, 0.05), ([0.0, 2.85, 0.5], 0.05, 0.05)], 8, &|_, _| steel);
    b.add_box(-0.42, 0.42, 2.85, 2.95, 0.42, 0.58, hull, 0.0);
    limb(&mut b, &[([0.0, 0.8, -4.1], 0.035, 0.035), ([0.0, 3.35, -4.0], 0.03, 0.03)], 8, &|_, _| steel);
    limb(&mut b, &[([0.0, 1.0, 4.0], 0.035, 0.035), ([0.0, 3.35, 3.7], 0.03, 0.03)], 8, &|_, _| steel);
    limb(&mut b, &[([0.0, 3.35, -4.0], 0.014, 0.014), ([0.0, 3.30, 3.7], 0.014, 0.014)], 5, &|_, _| steel);
    limb(&mut b, &[([0.0, 5.0, -0.55], 0.008, 0.008), ([0.0, 3.35, 3.7], 0.008, 0.008)], 4, &|_, _| steel);
    limb(&mut b, &[([0.0, 5.0, -0.55], 0.008, 0.008), ([0.0, 3.35, -4.0], 0.008, 0.008)], 4, &|_, _| steel);
    for k in 0..7 {
        let z = -3.6 + 1.15 * k as f32;
        limb(&mut b, &[([0.0, 3.32, z], 0.05, 0.05), ([0.0, 3.22, z], 0.05, 0.05)], 7, &|_, _| steel);
        let base = |y: f32, r: f32| ([0.0, y, z], r, r);
        for w in [base(3.22, 0.05), base(3.13, 0.095), base(3.04, 0.08), base(2.98, 0.01)].windows(2) {
            for i in 0..8 {
                let p = |i: i32, c: (V3, f32, f32)| { let (s, k) = (i as f32 / 8.0 * TAU).sin_cos(); ([c.0[0] + c.1 * k, c.0[1], c.0[2] + c.1 * s], [k, 0.0, s]) };
                let q = [p(i, w[0]), p(i + 1, w[0]), p(i + 1, w[1]), p(i, w[1])];
                face(&mut b, q, [1.0, 0.95, 0.78], 1.0);
            }
        }
    }
    for x in [-0.55f32, 0.55] { b.add_box(x - 0.05, x + 0.05, 0.43, 0.85, -2.35, -1.95, trim, 0.0); }
    limb(&mut b, &[([-0.55, 0.78, -2.15], 0.16, 0.16), ([0.55, 0.78, -2.15], 0.16, 0.16)], 4, &|_, _| steel);
    for i in 0..10 {
        let a = i as f32 * 2.4;
        let r = 0.34 * (i as f32 / 10.0).sqrt();
        let c = [-0.45 + r * a.cos(), 0.50 + 0.10 * (1.0 - r / 0.34), -3.2 + 1.5 * r * a.sin()];
        limb(&mut b, &[([c[0], c[1], c[2] - 0.26], 0.05, 0.05), ([c[0], c[1] + 0.05, c[2]], 0.17, 0.14), ([c[0], c[1], c[2] + 0.26], 0.05, 0.05)], 7, &|_, _| [0.055, 0.18, 0.16]);
        if i % 3 == 0 { limb(&mut b, &[([c[0] + 0.1, c[1] + 0.12, c[2] - 0.07], 0.02, 0.02), ([c[0] + 0.1, c[1] + 0.13, c[2]], 0.07, 0.07), ([c[0] + 0.1, c[1] + 0.12, c[2] + 0.07], 0.02, 0.02)], 8, &|_, _| [0.66, 0.24, 0.04]); }
    }
    for (x, z, n, c) in [(0.62f32, -3.6f32, 2, [0.62, 0.27, 0.05]), (0.62, -2.9, 1, [0.07, 0.24, 0.42]), (0.55, 1.6, 2, [0.62, 0.62, 0.58])] {
        for k in 0..n {
            let y = 0.43 + 0.27 * k as f32;
            for (x0, x1, z0, z1) in [(x - 0.36, x + 0.36, z - 0.27, z - 0.24), (x - 0.36, x + 0.36, z + 0.24, z + 0.27), (x - 0.36, x - 0.33, z - 0.24, z + 0.24), (x + 0.33, x + 0.36, z - 0.24, z + 0.24)] { b.add_box(x0, x1, y, y + 0.25, z0, z1, c, 0.0); }
            b.add_box(x - 0.33, x + 0.33, y, y + 0.15, z - 0.24, z + 0.24, [0.36, 0.40, 0.43], 0.0);
        }
    }
    b.finish()
}

/// A tyre: a ring about `axis` (x or z).
fn ring(b: &mut VoxelActorBuilder, c: V3, big: f32, small: f32, axis: V3, col: V3) {
    let u = if axis[0] > 0.5 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
    let at = |i: usize, j: usize| {
        let ((s, k), (t, q)) = ((i as f32 / 12.0 * TAU).sin_cos(), (j as f32 / 6.0 * TAU).sin_cos());
        let r = [0, 1, 2].map(|n| u[n] * k + if n == 1 { s } else { 0.0 });
        let n = [0, 1, 2].map(|n| r[n] * q + axis[n] * t);
        ([0, 1, 2].map(|m| c[m] + r[m] * big + n[m] * small), n)
    };
    for i in 0..12 { for j in 0..6 { let q = [at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)]; face(b, q, col, 0.0); } }
}

/// Container wagon, 10.7 m: frame on two bogies, two boxes with ribbed sides.
/// Wheels, springs and brakes of a wagon, and below a `wagon` its underframe too.
pub(crate) fn undercarriage(wagon: bool) -> Mesh {
    let mut b = VoxelActorBuilder::new();
    let (iron, frame, tread) = ([0.055, 0.055, 0.06], [0.15, 0.15, 0.155], [0.36, 0.35, 0.34]);
    // Wheels, axle boxes, springs
    for bz in [-3.5f32, 3.5] {
        for z in [bz - 0.9, bz + 0.9] {
            for m in [-1.0f32, 1.0] {
                let x = m * 0.72;
                disc(&mut b, [x * 1.04, 0.56, z], 0.40, 0.06, tread, iron);
                b.add_box(m * 0.98 - 0.11, m * 0.98 + 0.11, 0.34, 0.60, z - 0.16, z + 0.16, iron, 0.0);
                for k in 0..3 { b.add_box(m * 0.98 - 0.07, m * 0.98 + 0.07, 0.62 + 0.07 * k as f32, 0.66 + 0.07 * k as f32, z - 0.13, z + 0.13, frame, 0.0); }
            }
            b.add_box(-0.70, 0.70, 0.40, 0.52, z - 0.06, z + 0.06, iron, 0.0);
        }
        for m in [-1.0f32, 1.0] { b.add_box(m * 0.98 - 0.06, m * 0.98 + 0.06, 0.58, 0.84, bz - 1.25, bz + 1.25, frame, 0.0); }
        b.add_box(-1.0, 1.0, 0.62, 0.90, bz - 0.22, bz + 0.22, frame, 0.0);
    }
    if !wagon { return b.finish() }
    // Underframe: sills that are deep in the middle, cross members, buffers, brake wheel
    for m in [-1.0f32, 1.0] {
        b.add_box(m * 1.26 - 0.06, m * 1.26 + 0.06, 0.86, 1.10, -5.3, 5.3, frame, 0.0);
        b.add_box(m * 1.24 - 0.05, m * 1.24 + 0.05, 0.62, 0.86, -2.1, 2.1, frame, 0.0);
        for z in [-5.42f32, 5.42] { disc_z(&mut b, [m * 0.86, 1.0, z], 0.17, 0.05, iron); b.add_box(m * 0.86 - 0.06, m * 0.86 + 0.06, 0.94, 1.06, z.signum() * 5.28 - 0.1, z.signum() * 5.28 + 0.1, iron, 0.0); }
        for z in [-4.9f32, -0.25, 0.25, 4.9] { b.add_box(m * 1.2 - 0.09, m * 1.2 + 0.09, 1.08, 1.17, z - 0.09, z + 0.09, [0.50, 0.34, 0.05], 0.0); }
    }
    for k in 0..12 { let z = -5.2 + 0.945 * k as f32; b.add_box(-1.2, 1.2, 0.92, 1.06, z - 0.05, z + 0.05, frame, 0.0); }
    b.add_box(-0.22, 0.22, 0.78, 1.08, -5.3, 5.3, frame, 0.0);
    b.finish()
}

/// Two containers, one of them in the colour of the wagon.
pub(crate) fn boxes() -> Mesh {
    let mut b = VoxelActorBuilder::new();
    let (iron, tread) = ([0.055, 0.055, 0.06], [0.36, 0.35, 0.34]);
    for (z0, z1, col, flag) in [(-4.95f32, -0.20f32, [1.0f32, 1.0, 1.0], -1.0f32), (0.20, 4.95, [0.30, 0.095, 0.05], 0.0)] {
        let (y0, y1, w) = (1.15, 3.68, 1.22);
        let n = 34;
        for m in [-1.0f32, 1.0] {
            for k in 0..n {
                let z = |k: usize| z0 + 0.12 + (z1 - z0 - 0.24) * k as f32 / n as f32;
                let d = |k: usize| if (k / 2) % 2 == 0 { w - 0.012 } else { w - 0.05 };
                let q = [[m * d(k), y0 + 0.12, z(k)], [m * d(k + 1), y0 + 0.12, z(k + 1)], [m * d(k + 1), y1 - 0.10, z(k + 1)], [m * d(k), y1 - 0.10, z(k)]];
                b.push_quad_auto(q, unit([m, 0.0, -(d(k + 1) - d(k)) / (z(k + 1) - z(k))]), col, flag);
            }
            for (a, c) in [(y0, y0 + 0.14), (y1 - 0.12, y1)] { b.add_box(m * w - 0.05, m * w + 0.02, a, c, z0, z1, col, flag); }
            for z in [z0, z1 - 0.14] { b.add_box(m * w - 0.10, m * w + 0.02, y0, y1, z, z + 0.14, col, flag); }
        }
        b.add_box(-w + 0.04, w - 0.04, y1 - 0.06, y1 - 0.02, z0 + 0.05, z1 - 0.05, col, flag);
        for (z, s) in [(z0 + 0.05, -1.0f32), (z1 - 0.05, 1.0)] {
            b.add_box(-w + 0.05, w - 0.05, y0 + 0.05, y1 - 0.05, z - 0.02, z + 0.02, col, flag);
            for x in [-0.9f32, -0.32, 0.32, 0.9] { b.add_box(x - 0.02, x + 0.02, y0 + 0.1, y1 - 0.1, z + s * 0.03 - 0.02, z + s * 0.03 + 0.02, tread, 0.0); }
            b.add_box(-0.01, 0.01, y0 + 0.1, y1 - 0.1, z + s * 0.03 - 0.01, z + s * 0.03 + 0.01, iron, 0.0);
        }
    }
    b.finish()
}

/// Railway wheel about `x`.
fn disc(b: &mut VoxelActorBuilder, c: V3, r: f32, half: f32, tread: V3, web: V3) {
    for i in 0..20 {
        let p = |i: i32, r: f32, x: f32| { let (s, k) = (i as f32 / 20.0 * TAU).sin_cos(); ([c[0] + x, c[1] + r * s, c[2] + r * k], [0.0, s, k]) };
        let q = [p(i, r, -half), p(i + 1, r, -half), p(i + 1, r, half), p(i, r, half)];
        face(b, q, tread, 0.0);
        for s in [-1.0f32, 1.0] {
            for (r0, r1, x0, x1, col) in [(r * 0.84, r, half, half, tread), (r * 0.3, r * 0.84, half * 0.3, half * 0.5, web), (0.0, r * 0.3, half * 1.2, half * 1.2, web)] {
                let q = [p(i, r0, s * x0).0, p(i + 1, r0, s * x0).0, p(i + 1, r1, s * x1).0, p(i, r1, s * x1).0];
                b.push_smooth(q, [[s, 0.0, 0.0]; 4], col, 0.0);
            }
        }
    }
}

fn disc_z(b: &mut VoxelActorBuilder, c: V3, r: f32, half: f32, col: V3) {
    for i in 0..14 {
        let p = |i: i32, r: f32, z: f32| { let (s, k) = (i as f32 / 14.0 * TAU).sin_cos(); ([c[0] + r * k, c[1] + r * s, c[2] + z], [k, s, 0.0]) };
        let q = [p(i, r, -half), p(i + 1, r, -half), p(i + 1, r, half), p(i, r, half)];
        face(b, q, col, 0.0);
        for s in [-1.0f32, 1.0] { b.push_smooth([c.map(|v| v), p(i, r, s * half).0, p(i + 1, r, s * half).0, p(i + 1, r, s * half).0].map(|v| [v[0], v[1], c[2] + s * half]), [[0.0, 0.0, s]; 4], col, 0.0); }
    }
}
