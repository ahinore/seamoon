//! What stands about around the towns of the Moon and on its landing fields, in more than boxes: ships on their legs,
//! haulers, containers, tanks, sheds, masts of lattice, dwellings under a bank of soil, solar arrays, rockets.
//! Like all of `structures`: nose or front along local `+z`, metres.

use crate::habitat_shapes::soft;
use crate::landmarks::LmBuilder;
use crate::monuments::lathe;
use crate::structures::mat;
use crate::works::{tube, turned};
use std::f64::consts::{PI, TAU};

type Rgb = [f32; 3];

const PALE: Rgb = [0.62, 0.64, 0.68];
const STEEL: Rgb = [0.42, 0.45, 0.50];
const DARK: Rgb = [0.10, 0.11, 0.13];
const GOLD: Rgb = [0.72, 0.50, 0.20];
const WARM: Rgb = [1.0, 0.72, 0.38];
const LAMP: Rgb = [1.0, 0.95, 0.85];
const RED: Rgb = [1.0, 0.08, 0.05];
const YELLOW: Rgb = [0.78, 0.55, 0.08];
const SOIL: Rgb = [0.27, 0.265, 0.26];
pub(crate) const NONE: (f64, f64) = (0.0, 0.0);

fn luck(i: usize, salt: usize) -> f64 {
    crate::noise::hash3a(i as i32, salt as i32, 71, 5077)
}

/// A mesh of the ships that fly (`craft_mesh`), standing on its legs, `k` times as large.
fn stand(b: &mut LmBuilder, mesh: &(Vec<f32>, Vec<u16>), k: f64, col: Rgb) {
    // Doors, wheels and legs as they are drawn, the lowest of them on the ground
    let foot = mesh.0.chunks_exact(10).map(|v| v[1]).fold(f32::MAX, f32::min) as f64;
    // Corners that are the same are kept once
    let mut known = crate::quick::HashMap::default();
    let mut own = Vec::with_capacity(mesh.0.len() / 10);
    for v in mesh.0.chunks_exact(10) {
        let key: [i32; 10] = std::array::from_fn(|i| (v[i] * if i < 3 { 2000.0 } else { 60.0 }).round() as i32);
        let next = (b.verts.len() / 10) as u32;
        let id = *known.entry(key).or_insert(next);
        own.push(id);
        if id != next {
            continue;
        }
        let p = b.pt(v[0] as f64 * k, (v[1] as f64 - foot) * k, v[2] as f64 * k);
        let n = b.right.scale(v[3] as f64).add(b.up.scale(v[4] as f64)).add(b.fwd.scale(v[5] as f64)).normalize();
        let (c, m) = match v[9].round() as i32 {
            -1 => (col, mat::PAINT),
            1 | 2 => ([v[6], v[7], v[8]], mat::GLOW),
            3 => (DARK, mat::PAINT),
            _ => ([v[6], v[7], v[8]].map(|c| c * 0.86), mat::PAINT),
        };
        b.verts.extend_from_slice(&[p.x as f32, p.y as f32, p.z as f32, n.x as f32, n.y as f32, n.z as f32, c[0], c[1], c[2], m]);
    }
    for t in mesh.1.chunks_exact(3) {
        let t = [t[0], t[1], t[2]].map(|i| own[i as usize]);
        push_facing(b, t);
    }
}

/// A triangle turned so as to face the way of the normal at its first corner.
pub(crate) fn push_facing(b: &mut LmBuilder, t: [u32; 3]) {
    let at = |i: u32, o: usize| -> [f32; 3] { std::array::from_fn(|k| b.verts[i as usize * 10 + o + k]) };
    let (p, q, r, n) = (at(t[0], 0), at(t[1], 0), at(t[2], 0), at(t[0], 3));
    let (u, v): ([f32; 3], [f32; 3]) = (std::array::from_fn(|k| q[k] - p[k]), std::array::from_fn(|k| r[k] - p[k]));
    let c = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    let out = c[0] * n[0] + c[1] * n[1] + c[2] * n[2] >= 0.0;
    b.indices.extend_from_slice(&if out { t } else { [t[0], t[2], t[1]] });
}

/// Rover left at the side of a street.
pub(crate) fn rover(b: &mut LmBuilder, col: Rgb) {
    stand(b, &crate::craft_mesh::build_rover(false), 1.0, col);
}

/// Lamp of a street in the open: a bent post with a flat head towards local `+z`.
pub(crate) fn street_lamp(b: &mut LmBuilder, neon: Rgb) {
    lathe(b, (0.0, 0.0), &[(0.0, 0.34), (0.5, 0.30), (0.55, 0.15), (7.6, 0.09)], 8, NONE, STEEL, mat::PAINT);
    lathe(b, (0.0, 0.0), &[(1.5, 0.16), (1.62, 0.16)], 8, NONE, neon, mat::GLOW);
    tube(b, [0.0, 7.5, 0.0], [0.0, 8.3, 1.0], 0.08, 6, STEEL, mat::PAINT);
    tube(b, [0.0, 8.3, 1.0], [0.0, 8.5, 2.6], 0.07, 6, STEEL, mat::PAINT);
    soft(b, (-0.28, 0.28), (8.42, 8.58), (2.2, 3.9), 0.06, STEEL, mat::PAINT);
    b.add_box(-0.22, 0.22, 8.39, 8.42, 2.4, 3.8, LAMP, mat::GLOW);
}

/// Small ship; `shape` picks the kind.
pub(crate) fn ship(b: &mut LmBuilder, k: f64, col: Rgb, neon: Rgb, shape: f64) {
    if k > 1.5 {
        // On the large pads: every other one carries freight
        if shape < 0.5 {
            hauler(b, k * 0.62, col, neon);
        } else {
            stand(b, &crate::craft_mesh::build_liner(true), k * 0.52, col);
        }
        return;
    }
    if shape > 0.72 {
        hauler(b, k * 0.36, col, neon);
    } else {
        stand(b, &crate::craft_mesh::build_spaceship(true), k, col);
    }
}

/// Freight ship of about 46 m: a spine of lattice with containers on it, tanks and engines behind, the cabin in front.
pub(crate) fn hauler(b: &mut LmBuilder, k: f64, col: Rgb, neon: Rgb) {
    let (o, r, u, f) = (b.origin, b.right, b.up, b.fwd);
    let mut b = LmBuilder { verts: &mut *b.verts, indices: &mut *b.indices, lights: &mut *b.lights, origin: o, right: r.scale(k), up: u.scale(k), fwd: f.scale(k) };
    let b = &mut b;
    // Thickness is not part of the frame
    let tube = |b: &mut LmBuilder, p: [f64; 3], q: [f64; 3], r: f64, n: usize, c: Rgb, m: f32| tube(b, p, q, r * k, n, c, m);
    let y = 7.0;
    let first = b.verts.len();
    // Spine: four beams with diagonals
    let c = [[-1.6, y - 1.3], [1.6, y - 1.3], [1.6, y + 1.3], [-1.6, y + 1.3]];
    for e in c { tube(b, [e[0], e[1], -14.0], [e[0], e[1], 13.0], 0.17, 8, STEEL, mat::PAINT); }
    for i in 0..9 {
        let (z0, z1) = (-14.0 + 3.0 * i as f64, -11.0 + 3.0 * i as f64);
        for j in 0..4 {
            let (p, q) = (c[j], c[(j + 1) % 4]);
            tube(b, [p[0], p[1], z0], [q[0], q[1], z0], 0.09, 5, STEEL, mat::PAINT);
            tube(b, [p[0], p[1], z0], [q[0], q[1], z1], 0.07, 5, STEEL, mat::PAINT);
        }
    }
    tube(b, [0.5, y, -14.0], [0.5, y, 13.0], 0.28, 8, [0.60, 0.58, 0.52], mat::PAINT);
    tube(b, [-0.5, y + 0.3, -14.0], [-0.5, y + 0.3, 13.0], 0.18, 8, GOLD, mat::FOIL);
    // Freight on both sides and on top
    let goods: [Rgb; 5] = [[0.62, 0.26, 0.10], [0.16, 0.36, 0.52], [0.56, 0.54, 0.50], [0.20, 0.40, 0.24], [0.66, 0.50, 0.12]];
    for i in 0..4 {
        for (j, (x, h)) in [(-5.0, y - 1.5), (1.9, y - 1.5), (-1.55, y + 1.6)].into_iter().enumerate() {
            if luck(i * 3 + j, (col[0] * 900.0) as usize) < 0.86 {
                container(b, [x, h, -13.0 + 6.4 * i as f64], [3.1, 2.9, 6.1], goods[(luck(i * 3 + j, 5) * 5.0) as usize % 5]);
            }
        }
    }
    // Cabin: a drum lying down with a glazed front, the way in below
    turned(b, [0.0, y + 0.3, 13.0], 0.0, PI * 0.5, |b| {
        lathe(b, (0.0, 0.0), &[(0.0, 2.6), (0.25, 3.1), (5.2, 3.1), (5.25, 3.0), (7.0, 2.35), (8.4, 1.1), (8.7, 0.02)], 28, NONE, col, mat::PAINT);
        for h in [0.9, 4.6] { lathe(b, (0.0, 0.0), &[(h - 0.10, 3.1), (h - 0.08, 3.17), (h + 0.08, 3.17), (h + 0.10, 3.1)], 28, NONE, STEEL, mat::PAINT); }
        lathe(b, (0.0, 0.0), &[(2.0, 3.12), (2.9, 3.12)], 28, NONE, [0.85, 0.86, 0.88], mat::PAINT);
        lathe(b, (0.0, 0.0), &[(-0.9, 1.4), (0.0, 2.6)], 20, NONE, DARK, mat::PAINT);
    });
    for i in 0..7 {
        // Panes around the upper half of the nose
        let a = (i as f64 - 3.0) * 0.36;
        let p = |a: f64, r: f64, z: f64| b.pt(r * a.sin(), y + 0.3 + r * a.cos(), z);
        let q = [p(a - 0.15, 3.0, 18.45), p(a + 0.15, 3.0, 18.45), p(a + 0.15, 2.45, 19.95), p(a - 0.15, 2.45, 19.95)];
        let n = q[1].sub(q[0]).cross(q[3].sub(q[0])).normalize();
        let n = if n.dot(b.up) + n.dot(b.fwd) < 0.0 { n.neg() } else { n };
        let q = q.map(|v| v.add(n.scale(0.10 * k)));
        b.push_quad(q[0], q[1], q[2], q[3], n, if i % 3 == 0 { [0.50, 0.36, 0.20] } else { [0.05, 0.09, 0.13] }, if i % 3 == 0 { mat::GLOW } else { mat::PAINT });
    }
    for s in [-1.0, 1.0] {
        // Round windows of the crew, lamps
        for z in [14.6, 16.6] {
            turned(b, [s * 3.02, y + 0.9, z], s * PI * 0.5, PI * 0.5, |b| {
                lathe(b, (0.0, 0.0), &[(0.0, 0.46), (0.12, 0.46), (0.14, 0.36), (0.08, 0.34)], 14, NONE, STEEL, mat::PAINT);
                lathe(b, (0.0, 0.0), &[(0.08, 0.34), (0.081, 0.01)], 14, NONE, [0.80, 0.62, 0.38], mat::GLOW);
            });
        }
        soft(b, (s * 1.5 - 0.35, s * 1.5 + 0.35), (y - 2.7, y - 2.3), (18.0, 18.5), 0.08, LAMP, mat::GLOW);
        // Tanks and the engines behind them
        for (x, h) in [(s * 3.4, y + 1.9), (s * 3.4, y - 1.9)] {
            turned(b, [x, h, -21.5], 0.0, PI * 0.5, |b| {
                lathe(b, (0.0, 0.0), &[(0.0, 0.02), (0.25, 0.9), (0.9, 1.65), (1.6, 1.8), (5.9, 1.8), (6.6, 1.65), (7.2, 0.9), (7.5, 0.02)], 20, NONE, GOLD, mat::FOIL);
                for t in [1.9, 5.6] { lathe(b, (0.0, 0.0), &[(t - 0.12, 1.8), (t - 0.10, 1.88), (t + 0.10, 1.88), (t + 0.12, 1.8)], 20, NONE, STEEL, mat::PAINT); }
            });
            tube(b, [x, h, -14.6], [s * 1.6, y + (h - y) * 0.6, -13.0], 0.12, 6, STEEL, mat::PAINT);
        }
        for h in [y - 1.5, y + 1.5] {
            turned(b, [s * 1.6, h, -19.0], 0.0, -PI * 0.5, |b| {
                lathe(b, (0.0, 0.0), &[(-0.4, 0.9), (1.4, 0.75), (1.8, 0.42), (2.3, 0.55), (3.2, 1.02), (4.3, 1.38), (4.32, 1.30), (3.2, 0.92), (2.2, 0.35), (2.19, 0.01)], 20, NONE, [0.20, 0.20, 0.22], mat::PAINT);
                lathe(b, (0.0, 0.0), &[(2.6, 0.84), (2.65, 0.90), (2.8, 0.90), (2.85, 0.84)], 20, NONE, STEEL, mat::PAINT);
            });
        }
        // Panels that shed the heat
        for z in [-12.5, -9.0] {
            tube(b, [s * 1.6, y + 1.3, z], [s * 6.4, y + 5.2, z], 0.12, 6, STEEL, mat::PAINT);
            let q = [b.pt(s * 2.8, y + 2.6, z - 1.5), b.pt(s * 2.8, y + 2.6, z + 1.5), b.pt(s * 7.8, y + 6.6, z + 1.5), b.pt(s * 7.8, y + 6.6, z - 1.5)];
            let n = b.up.scale(5.0).sub(b.right.scale(s * 4.0)).normalize();
            b.push_quad(q[0], q[1], q[2], q[3], n, [0.72, 0.73, 0.74], mat::CORRUGATED);
            b.push_quad(q[0], q[1], q[2], q[3], n.neg(), [0.60, 0.61, 0.62], mat::CORRUGATED);
        }
        // Legs
        for z in [-14.5, 11.5] {
            let (hip, foot) = ([s * 1.7, y - 1.2, z], [s * 6.2, 0.45, z]);
            tube(b, hip, foot, 0.34, 10, PALE, mat::PAINT);
            tube(b, [s * 4.0, y - 4.0, z], foot, 0.20, 8, STEEL, mat::PAINT);
            for e in [-3.0, 3.0] { tube(b, [s * 1.6, y - 1.3, z + e], [foot[0] * 0.92, 1.1, z], 0.13, 7, STEEL, mat::PAINT); }
            lathe(b, (foot[0], z), &[(0.0, 1.25), (0.14, 1.25), (0.26, 1.0), (0.50, 0.32), (0.72, 0.26)], 18, NONE, STEEL, mat::PAINT);
            soft(b, (s * 1.9 - 0.12, s * 1.9 + 0.12), (y - 1.6, y - 1.35), (z - 0.12, z + 0.12), 0.04, neon, mat::GLOW);
        }
    }
    // Way up to the cabin
    for s in [-0.45, 0.45] { tube(b, [s, 0.0, 17.2], [s, y - 2.6, 15.6], 0.07, 6, YELLOW, mat::PAINT); }
    for i in 0..11 { let t = (i as f64 + 0.5) / 11.0; tube(b, [-0.45, (y - 2.6) * t, 17.2 - 1.6 * t], [0.45, (y - 2.6) * t, 17.2 - 1.6 * t], 0.045, 5, YELLOW, mat::PAINT); }
    tube(b, [0.0, y + 3.3, 15.5], [0.0, y + 6.2, 15.5], 0.05, 5, STEEL, mat::PAINT);
    // The frame was stretched, the normals must not be
    for v in b.verts[first..].chunks_exact_mut(10) {
        let l = (v[3] * v[3] + v[4] * v[4] + v[5] * v[5]).sqrt().max(1e-6);
        for n in &mut v[3..6] { *n /= l; }
    }
}

/// Box for freight at the corner `p`, of the size `d` with its doors at the far end of `z`.
pub(crate) fn container(b: &mut LmBuilder, p: [f64; 3], d: [f64; 3], col: Rgb) {
    let (x0, y0, z0) = (p[0], p[1], p[2]);
    let (x1, y1, z1) = (x0 + d[0], y0 + d[1], z0 + d[2]);
    let e = 0.05;
    let edge = col.map(|c| c * 0.72);
    b.add_box(x0 + e, x1 - e, y0 + 0.12, y1 - e, z0 + e, z1 - e, col, mat::CORRUGATED);
    let h = 0.08;
    for x in [x0 + h, x1 - h] {
        for z in [z0 + h, z1 - h] { b.add_strut([x, y0, z], [x, y1, z], h, edge, mat::PAINT); }
        for y in [y0 + h, y1 - h] { b.add_strut([x, y, z0], [x, y, z1], h, edge, mat::PAINT); }
    }
    let w = x1 - x0;
    for t in [0.22, 0.42, 0.58, 0.78] { b.add_strut([x0 + w * t, y0 + 0.2, z1 + 0.02], [x0 + w * t, y1 - 0.2, z1 + 0.02], 0.03, PALE, mat::PAINT); }
}

/// Two standing tanks with their pipes, ladders and rails.
pub(crate) fn tanks(b: &mut LmBuilder, neon: Rgb) {
    for (i, s) in [-9.5, 9.5].into_iter().enumerate() {
        let skin = if i == 0 { PALE } else { [0.66, 0.62, 0.55] };
        lathe(b, (s, 0.0), &[(0.0, 8.4), (0.5, 8.4), (0.55, 8.0), (13.0, 8.0), (15.4, 6.3), (16.8, 3.2), (17.2, 0.02)], 32, NONE, skin, mat::PAINT);
        for y in [3.4, 6.6, 9.8, 13.0] { lathe(b, (s, 0.0), &[(y - 0.16, 8.0), (y - 0.13, 8.14), (y + 0.13, 8.14), (y + 0.16, 8.0)], 32, NONE, STEEL, mat::PAINT); }
        lathe(b, (s, 0.0), &[(9.0, 8.04), (9.35, 8.04)], 32, NONE, neon, mat::GLOW);
        // Ladder in its cage, rail and hatch on top
        for e in [-0.3, 0.3] { tube(b, [s + e, 0.2, 8.35], [s + e, 14.4, 8.35], 0.05, 5, YELLOW, mat::PAINT); }
        for j in 0..24 { tube(b, [s - 0.3, 0.6 + 0.58 * j as f64, 8.35], [s + 0.3, 0.6 + 0.58 * j as f64, 8.35], 0.03, 4, YELLOW, mat::PAINT); }
        lathe(b, (s, 0.0), &[(16.9, 1.3), (17.7, 1.3), (17.8, 1.1), (17.85, 0.02)], 14, NONE, STEEL, mat::PAINT);
        for j in 0..12 {
            let q = |k: usize| { let a = k as f64 * TAU / 12.0; [s + 5.9 * a.cos(), 15.6, 5.9 * a.sin()] };
            let (p, r) = (q(j), q(j + 1));
            tube(b, p, [p[0], 16.7, p[2]], 0.04, 4, YELLOW, mat::PAINT);
            tube(b, [p[0], 16.7, p[2]], [r[0], 16.7, r[2]], 0.04, 4, YELLOW, mat::PAINT);
        }
    }
    // Pumps and pipes between them
    for (z, y, r) in [(-2.0, 1.2, 0.35), (-0.9, 1.2, 0.22), (0.6, 2.4, 0.28)] { tube(b, [-2.4, y, z], [2.4, y, z], r, 10, GOLD, mat::FOIL); }
    tube(b, [0.0, 1.2, -2.0], [0.0, 1.2, 8.6], 0.35, 10, GOLD, mat::FOIL);
    soft(b, (-1.3, 1.3), (0.0, 1.9), (3.0, 5.4), 0.2, YELLOW, mat::PAINT);
    lathe(b, (0.0, 6.4), &[(0.0, 0.7), (1.9, 0.7), (2.1, 0.4), (2.2, 0.02)], 14, NONE, STEEL, mat::PAINT);
}

/// Shed with roller doors in front, `h` high.
pub(crate) fn shed(b: &mut LmBuilder, hx: f64, hz: f64, h: f64, col: Rgb, neon: Rgb) {
    b.add_box(-hx, hx, -0.5, 0.7, -hz, hz, [0.36, 0.36, 0.37], mat::HULL);
    b.add_box(-hx + 0.3, hx - 0.3, 0.7, h, -hz + 0.3, hz - 0.3, col, mat::CORRUGATED);
    // Frame that carries it, seen outside
    let n = (hx / 3.2).round() as i32;
    for i in 0..=n {
        let x = -hx + 0.35 + (2.0 * hx - 0.7) * i as f64 / n as f64;
        for s in [-1.0, 1.0] {
            b.add_box(x - 0.22, x + 0.22, 0.0, h + 0.2, (s * hz - 0.35).min(s * hz + 0.15), (s * hz - 0.35).max(s * hz + 0.15), STEEL, mat::PAINT);
        }
        b.add_box(x - 0.18, x + 0.18, h, h + 0.5, -hz, hz, STEEL, mat::PAINT);
    }
    for s in [-1.0, 1.0] {
        b.add_box(-hx - 0.1, hx + 0.1, h - 0.1, h + 0.8, s * hz - 0.2, s * hz + 0.2, PALE, mat::PAINT);
        b.add_box(s * hx - 0.2, s * hx + 0.2, h - 0.1, h + 0.8, -hz, hz, PALE, mat::PAINT);
        // Strip of windows high up in the end walls
        for i in 0..4 {
            let z = -hz + 2.0 + (2.0 * hz - 4.0) * (i as f64 + 0.5) / 4.0;
            let (x0, x1) = ((s * (hx - 0.3)).min(s * (hx - 0.18)), (s * (hx - 0.3)).max(s * (hx - 0.18)));
            b.add_box(x0, x1, h - 2.6, h - 1.4, z - 1.7, z + 1.7, WARM, mat::GLOW);
        }
    }
    // Doors
    for i in 0..3 {
        let x = hx * (i as f64 - 1.0) * 0.62;
        let up = if i == 1 { 0.55 } else { 0.0 };
        let z = hz - 0.28;
        b.add_box(x - 3.0, x + 3.0, 0.7, h * 0.68, z, z + 0.10, [0.05, 0.05, 0.06], mat::PAINT);
        b.add_box(x - 2.7, x + 2.7, 0.7 + h * 0.62 * up, h * 0.66, z + 0.10, z + 0.18, [0.60, 0.60, 0.58], mat::CORRUGATED);
        for s in [-1.0, 1.0] { b.add_box(x + s * 2.95 - 0.18, x + s * 2.95 + 0.18, 0.7, h * 0.70, z, z + 0.42, YELLOW, mat::PAINT); }
        b.add_box(x - 3.1, x + 3.1, h * 0.68, h * 0.68 + 0.4, z, z + 0.5, YELLOW, mat::PAINT);
        soft(b, (x - 0.5, x + 0.5), (h * 0.76, h * 0.76 + 0.3), (z, z + 0.5), 0.08, LAMP, mat::GLOW);
        let q = [b.pt(x - 2.7, 0.72, hz), b.pt(x + 2.7, 0.72, hz), b.pt(x + 2.7, 0.02, hz + 3.6), b.pt(x - 2.7, 0.02, hz + 3.6)];
        let n = b.up;
        b.push_quad(q[0], q[1], q[2], q[3], n, [0.30, 0.30, 0.31], mat::PAINT);
    }
    b.add_box(-hx + 2.0, hx - 2.0, h * 0.86, h * 0.86 + 0.25, hz + 0.12, hz + 0.2, neon, mat::GLOW);
    // Plant on the roof
    for i in 0..3 {
        let x = -hx * 0.6 + hx * 0.6 * i as f64;
        soft(b, (x - 2.2, x + 2.2), (h + 0.5, h + 2.3), (-hz * 0.5, -hz * 0.5 + 3.2), 0.15, PALE, mat::PAINT);
        for e in [-1.0, 1.0] { lathe(b, (x + e, -hz * 0.5 + 1.6), &[(h + 2.3, 0.8), (h + 2.65, 0.8), (h + 2.66, 0.66), (h + 2.5, 0.62), (h + 2.5, 0.02)], 14, NONE, STEEL, mat::PAINT); }
    }
    tube(b, [-hx * 0.8, h + 0.9, hz * 0.4], [hx * 0.8, h + 0.9, hz * 0.4], 0.3, 10, GOLD, mat::FOIL);
}

/// Mast of lattice with floodlights, `h` high.
pub(crate) fn mast(b: &mut LmBuilder, h: f64) {
    let w = |y: f64| 1.1 - 0.75 * y / h;
    soft(b, (-1.6, 1.6), (-0.3, 0.5), (-1.6, 1.6), 0.1, [0.36, 0.36, 0.37], mat::PAINT);
    let c = |j: usize, y: f64| { let a = j as f64 * TAU / 3.0; [w(y) * a.sin(), y, w(y) * a.cos()] };
    for j in 0..3 { tube(b, c(j, 0.4), c(j, h), 0.09, 6, STEEL, mat::PAINT); }
    let n = (h / 2.6) as usize;
    for i in 0..n {
        let (y0, y1) = (0.5 + (h - 0.5) * i as f64 / n as f64, 0.5 + (h - 0.5) * (i + 1) as f64 / n as f64);
        for j in 0..3 {
            tube(b, c(j, y0), c((j + 1) % 3, y1), 0.045, 4, STEEL, mat::PAINT);
            tube(b, c(j, y1), c((j + 1) % 3, y1), 0.045, 4, STEEL, mat::PAINT);
        }
    }
    lathe(b, (0.0, 0.0), &[(h - 0.1, 0.4), (h, 2.0), (h + 0.12, 2.0), (h + 0.14, 0.02)], 16, NONE, STEEL, mat::PAINT);
    for j in 0..6 {
        let a = j as f64 * TAU / 6.0;
        turned(b, [1.9 * a.sin(), h + 0.6, 1.9 * a.cos()], a, 0.5, |b| {
            soft(b, (-0.5, 0.5), (-0.35, 0.35), (-0.3, 0.1), 0.06, DARK, mat::PAINT);
            b.add_box(-0.42, 0.42, -0.28, 0.28, 0.1, 0.13, LAMP, mat::GLOW);
        });
    }
    tube(b, [0.0, h, 0.0], [0.0, h + 2.4, 0.0], 0.05, 5, STEEL, mat::PAINT);
    soft(b, (-0.16, 0.16), (h + 2.4, h + 2.75), (-0.16, 0.16), 0.05, RED, mat::BEACON);
}

/// Arch over `±r` from `z0` to `z1`, smooth, with closed ends.
fn arch(b: &mut LmBuilder, r: f64, z0: f64, z1: f64, col: Rgb, m: f32) {
    const N: u32 = 18;
    let base = (b.verts.len() / 10) as u32;
    let put = |b: &mut LmBuilder, p: [f64; 3], n: [f64; 3]| {
        let p = b.pt(p[0], p[1], p[2]);
        let n = b.right.scale(n[0]).add(b.up.scale(n[1])).add(b.fwd.scale(n[2])).normalize();
        b.verts.extend_from_slice(&[p.x as f32, p.y as f32, p.z as f32, n.x as f32, n.y as f32, n.z as f32, col[0], col[1], col[2], m]);
    };
    for i in 0..=N {
        let (s, c) = (i as f64 / N as f64 * PI).sin_cos();
        for z in [z0, z1] { put(b, [-r * c, r * s, z], [-c, s, 0.0]); }
        for (z, e) in [(z0, -1.0), (z1, 1.0)] { put(b, [-r * c, r * s, z], [0.0, 0.0, e]); }
    }
    for i in 0..N {
        let (p, q) = (base + 4 * i, base + 4 * i + 4);
        for t in [[p, p + 1, q + 1], [p, q + 1, q]] { push_facing(b, t); }
        if i > 0 {
            for e in [2, 3] { push_facing(b, [base + e, p + e, q + e]); }
        }
    }
}

/// Dwelling in a barrel, banked up with soil against rays and stones; its way in at `z1`.
pub(crate) fn shelter(b: &mut LmBuilder, r: f64, z0: f64, z1: f64, col: Rgb, neon: Rgb) {
    arch(b, r, z0, z1, col, mat::PAINT);
    let n = ((z1 - z0) / 4.4).round() as i32;
    for i in 0..=n {
        let z = z0 + (z1 - z0) * i as f64 / n as f64;
        arch(b, r + 0.22, z - 0.18, z + 0.18, STEEL, mat::PAINT);
    }
    // The bank: a rough slope on both sides and behind
    const M: usize = 14;
    let steps = [(0.0, 1.62), (0.26, 1.34), (0.52, 1.12), (0.72, 0.86)];
    for s in [-1.0, 1.0] {
        let p = |j: usize, k: usize| {
            let (h, w) = steps[k];
            let e = 0.10 * r * (luck(j * 7 + k, (s + 3.0) as usize + (r * 10.0) as usize) - 0.5) * if k == 0 { 2.2 } else { 1.0 };
            [s * (r * w + e), if k == 0 { -0.2 } else { r * h + e * 0.5 }, z0 - 0.4 * r * (1.0 - h) + (z1 - 1.2 - z0 + 0.4 * r * (1.0 - h)) * j as f64 / M as f64]
        };
        for j in 0..M {
            for k in 0..3 {
                let q = [p(j, k), p(j + 1, k), p(j + 1, k + 1), p(j, k + 1)].map(|v| b.pt(v[0], v[1], v[2]));
                let n = q[2].sub(q[0]).cross(q[3].sub(q[1])).normalize();
                let n = if n.dot(b.up) < 0.0 { n.neg() } else { n };
                b.push_quad(q[0], q[1], q[2], q[3], n, SOIL, mat::SPOIL);
            }
        }
        // Skylights over the bank
        for i in 0..n {
            let z = z0 + (z1 - z0) * (i as f64 + 0.5) / n as f64;
            let a = 0.80f64;
            turned(b, [s * r * a.cos(), r * a.sin(), z], s * PI * 0.5, PI * 0.5 - a, |b| {
                soft(b, (-1.2, 1.2), (-0.15, 0.20), (-0.75, 0.75), 0.08, STEEL, mat::PAINT);
                b.add_box(-1.0, 1.0, 0.20, 0.23, -0.55, 0.55, WARM, mat::GLOW);
            });
        }
    }
    // Lock in front, its door and lamps
    let w = (r * 0.42).min(2.4);
    soft(b, (-w, w), (0.0, w * 1.6), (z1 - 0.1, z1 + 2.8), 0.35, PALE, mat::PAINT);
    soft(b, (-w * 0.55, w * 0.55), (0.15, w * 1.25), (z1 + 2.7, z1 + 2.95), 0.15, STEEL, mat::PAINT);
    lathe_z(b, [0.0, w * 0.86, z1 + 2.95], &[(0.0, 0.34), (0.06, 0.34), (0.07, 0.24)], STEEL, mat::PAINT);
    lathe_z(b, [0.0, w * 0.86, z1 + 2.96], &[(0.02, 0.24), (0.021, 0.01)], WARM, mat::GLOW);
    b.add_box(-w * 0.6, w * 0.6, w * 1.36, w * 1.44, z1 + 2.8, z1 + 2.9, neon, mat::GLOW);
    for s in [-1.0, 1.0] {
        lathe_z(b, [s * (w + (r - w) * 0.45), r * 0.42, z1], &[(0.0, 0.62), (0.18, 0.62), (0.20, 0.46), (0.10, 0.44)], STEEL, mat::PAINT);
        lathe_z(b, [s * (w + (r - w) * 0.45), r * 0.42, z1], &[(0.10, 0.44), (0.101, 0.01)], WARM, mat::GLOW);
    }
    // Vent and aerial on the ridge
    let z = z0 + (z1 - z0) * 0.3;
    lathe(b, (0.0, z), &[(r - 0.1, 0.45), (r + 0.9, 0.45), (r + 0.95, 0.75), (r + 1.2, 0.75), (r + 1.3, 0.02)], 12, NONE, STEEL, mat::PAINT);
    tube(b, [0.0, r, z + 3.0], [0.0, r + 3.6, z + 3.0], 0.05, 5, STEEL, mat::PAINT);
}

/// Covered way from a terminal to a ship: a ribbed barrel on legs from `z0` to `z1`, its floor at the height `y`.
pub(crate) fn arm(b: &mut LmBuilder, y: f64, z0: f64, z1: f64, ground: f64, neon: Rgb) {
    let r = 2.5;
    let c = y + 1.7;
    turned(b, [0.0, c, z0], 0.0, PI * 0.5, |b| {
        let l = z1 - z0;
        lathe(b, (0.0, 0.0), &[(0.0, r), (l - 5.0, r), (l - 4.9, r + 0.5), (l - 2.0, r + 0.5), (l - 1.9, r + 0.2), (l, r + 0.2), (l + 0.01, r - 0.4), (l - 0.5, r - 0.5), (l - 0.5, 0.02)], 24, NONE, PALE, mat::PAINT);
        let n = (l / 4.0) as i32;
        for i in 1..n {
            let t = l * i as f64 / n as f64;
            lathe(b, (0.0, 0.0), &[(t - 0.16, r), (t - 0.12, r + 0.18), (t + 0.12, r + 0.18), (t + 0.16, r)], 24, NONE, STEEL, mat::PAINT);
        }
        lathe(b, (0.0, 0.0), &[(l - 3.7, r + 0.53), (l - 3.4, r + 0.53)], 24, NONE, neon, mat::GLOW);
    });
    let n = ((z1 - z0) / 4.0) as i32;
    for i in 0..n - 1 {
        let z = z0 + (z1 - z0) * (i as f64 + 0.5) / n as f64;
        for s in [-1.0, 1.0] {
            soft(b, (s * r - 0.08, s * r + 0.10), (c - 0.25, c + 0.85), (z - 1.35, z + 1.35), 0.05, DARK, mat::PAINT);
            b.add_box((s * (r + 0.10)).min(s * (r + 0.13)), (s * (r + 0.10)).max(s * (r + 0.13)), c - 0.15, c + 0.75, z - 1.25, z + 1.25, [0.85, 0.66, 0.42], mat::GLOW);
        }
    }
    for t in [0.36, 0.86] {
        let z = z0 + (z1 - z0) * t;
        lathe(b, (0.0, z), &[(ground - 0.2, 1.5), (ground + 0.4, 1.5), (ground + 0.5, 0.55), (c - r - 0.5, 0.55), (c - r + 0.2, 1.3)], 16, NONE, STEEL, mat::PAINT);
        b.add_box(-2.2, 2.2, c - r - 0.6, c - r + 0.3, z - 0.5, z + 0.5, STEEL, mat::PAINT);
    }
    tube(b, [1.6, c - r - 0.3, z0], [1.6, c - r - 0.3, z1 - 3.0], 0.22, 8, GOLD, mat::FOIL);
}

/// Outside of a piece of the terminal, `half` wide and `h` high with its wall at `z`: ledges against the sun, fins, a foot.
pub(crate) fn terrace_front(b: &mut LmBuilder, half: f64, h: f64, z: f64, neon: Rgb) {
    let s = z.signum();
    let span = |a: f64, c: f64| ((z + s * a).min(z + s * c), (z + s * a).max(z + s * c));
    let mut y = 8.0;
    while y < h - 3.0 {
        let (z0, z1) = span(0.0, 1.5);
        b.add_box(-half, half, y - 0.14, y + 0.14, z0, z1, PALE, mat::PAINT);
        y += 8.0;
    }
    for x in [-half + 0.4, 0.0] {
        let (z0, z1) = span(0.0, 1.9);
        b.add_box(x - 0.4, x + 0.4, 0.0, h, z0, z1, [0.70, 0.71, 0.73], mat::HULL);
    }
    let (z0, z1) = span(0.0, 3.4);
    b.add_box(-half, half, 4.2, 4.7, z0, z1, PALE, mat::PAINT);
    let (z0, z1) = span(3.35, 3.5);
    b.add_box(-half, half, 4.35, 4.5, z0, z1, neon, mat::GLOW);
    for i in 0..4 {
        let x = -half + half * 2.0 * (i as f64 + 0.5) / 4.0;
        let (z0, z1) = span(1.4, 2.0);
        b.add_box(x - 0.8, x + 0.8, 4.12, 4.2, z0, z1, LAMP, mat::GLOW);
        tube(b, [x, 0.0, z + s * 3.1], [x, 4.2, z + s * 3.1], 0.16, 8, STEEL, mat::PAINT);
    }
}

/// Basin of the radius `q` on a square, with jets that rise high and fall slowly, as they do here, and a tall lamp in it.
pub(crate) fn fountain(b: &mut LmBuilder, q: f64, h: f64, neon: Rgb) {
    let stone = [0.58, 0.55, 0.50];
    lathe(b, (0.0, 0.0), &[(0.2, q + 1.1), (0.45, q + 1.1), (0.46, q + 0.55), (0.95, q + 0.45), (1.0, q + 0.55), (1.15, q + 0.55), (1.16, q - 0.05), (0.6, q - 0.1)], 56, NONE, stone, mat::PAINT);
    let up = b.up;
    for i in 0..56 {
        let p = |b: &LmBuilder, r: f64, i: i32| { let a = i as f64 * TAU / 56.0; b.pt(r * a.cos(), 0.92, r * a.sin()) };
        let v = [p(b, 0.0, i), p(b, q, i), p(b, q, i + 1), p(b, 0.0, i + 1)];
        b.push_quad(v[0], v[1], v[2], v[3], up, [0.05, 0.24, 0.30], mat::POND);
    }
    // Two bowls, water running over their lips
    lathe(b, (0.0, 0.0), &[(0.6, 1.5), (1.0, 1.1), (1.8, 0.8), (2.2, 0.9), (2.5, 2.4), (2.75, 2.9), (2.85, 2.9), (2.80, 2.7), (2.65, 0.7), (3.6, 0.45), (3.9, 0.6), (4.1, 1.3), (4.25, 1.5), (4.32, 1.5), (4.28, 1.35), (4.15, 0.4)], 32, NONE, stone, mat::PAINT);
    for (r0, y0, r1, y1) in [(2.92, 2.84, 3.25, 0.92), (1.52, 4.30, 1.85, 2.80)] {
        lathe(b, (0.0, 0.0), &[(y1, r1), (y1 + (y0 - y1) * 0.7, r0 + (r1 - r0) * 0.55), (y0, r0)], 32, (16.0, 0.02), [0.70, 0.82, 0.88], mat::GLASS_PLAIN);
    }
    for i in 0..10 {
        let a = i as f64 * TAU / 10.0;
        let p = |t: f64| { let r = q * (0.88 - 0.66 * t); [r * a.cos(), 0.92 + 14.0 * t * (1.0 - t) * (q / 9.0).clamp(0.6, 1.4), r * a.sin()] };
        for k in 0..12 {
            let (t0, t1) = (k as f64 / 12.0, (k + 1) as f64 / 12.0);
            tube(b, p(t0), p(t1), 0.05 + 0.07 * t0, 6, [0.75, 0.86, 0.92], mat::GLASS_PLAIN);
        }
        lathe(b, (q * 0.88 * a.cos(), q * 0.88 * a.sin()), &[(0.6, 0.18), (1.05, 0.14), (1.06, 0.02)], 8, NONE, STEEL, mat::PAINT);
    }
    // The lamp
    lathe(b, (0.0, 0.0), &[(4.2, 0.42), (h * 0.5, 0.30), (h, 0.18)], 16, (8.0, 0.05), PALE, mat::PAINT);
    for t in [0.45, 0.62, 0.79] {
        let y = h * t;
        lathe(b, (0.0, 0.0), &[(y - 0.12, 1.5 - t), (y, 1.62 - t), (y + 0.12, 1.5 - t)], 24, NONE, neon, mat::GLOW);
        for j in 0..3 { let a = j as f64 * TAU / 3.0; b.add_strut([0.0, y, 0.0], [(1.5 - t) * a.cos(), y, (1.5 - t) * a.sin()], 0.04, STEEL, mat::PAINT); }
    }
    let rings: Vec<(f64, f64)> = (0..=8).map(|i| { let a = PI * (i as f64 / 8.0 - 0.5); (h + 1.3 + 1.4 * a.sin(), (1.4 * a.cos()).max(0.02)) }).collect();
    lathe(b, (0.0, 0.0), &rings, 20, NONE, [0.90, 0.74, 0.50], mat::GLOW);
}

/// Turned about an axis that points forwards.
fn lathe_z(b: &mut LmBuilder, at: [f64; 3], rings: &[(f64, f64)], col: Rgb, m: f32) {
    turned(b, at, 0.0, PI * 0.5, |b| lathe(b, (0.0, 0.0), rings, 16, NONE, col, m));
}

/// Array of solar cells on a post, tipped towards the front.
pub(crate) fn array(b: &mut LmBuilder) {
    lathe(b, (0.0, 0.0), &[(-0.4, 1.7), (0.35, 1.7), (0.4, 0.5), (8.4, 0.42)], 14, NONE, STEEL, mat::PAINT);
    soft(b, (-1.0, 1.0), (0.4, 2.2), (-1.5, -0.4), 0.12, PALE, mat::PAINT);
    turned(b, [0.0, 9.0, 0.0], 0.0, 0.643, |b| {
        tube(b, [-15.0, -0.45, 0.0], [15.0, -0.45, 0.0], 0.32, 10, STEEL, mat::PAINT);
        for i in 0..6 {
            let x = -12.5 + 5.0 * i as f64;
            b.add_box(x - 0.09, x + 0.09, -0.32, -0.06, -9.6, 9.6, STEEL, mat::PAINT);
            // Two rows of panels with a gap along the beam
            for (z0, z1) in [(-9.9, -0.25), (0.25, 9.9)] {
                b.add_box(x - 2.42, x + 2.42, -0.06, 0.02, z0, z1, [0.50, 0.52, 0.54], mat::PAINT);
                let up = b.up;
                let q = [b.pt(x - 2.36, 0.03, z0 + 0.06), b.pt(x + 2.36, 0.03, z0 + 0.06), b.pt(x + 2.36, 0.03, z1 - 0.06), b.pt(x - 2.36, 0.03, z1 - 0.06)];
                b.push_quad(q[0], q[1], q[2], q[3], up, [0.03, 0.06, 0.16], mat::CELLS);
            }
        }
    });
}

/// Rocket on its pad, 60 to 90 m tall.
pub(crate) fn rocket(b: &mut LmBuilder, k: f64, col: Rgb, glow: Rgb) {
    let q = |l: &[(f64, f64)]| l.iter().map(|p| (p.0 * k, p.1 * k)).collect::<Vec<_>>();
    // Tank below, rings where its courses meet, dark band between the stages, shroud
    lathe(b, (0.0, 0.0), &q(&[(6.6, 4.2), (7.0, 4.6), (30.0, 4.6)]), 32, NONE, col, mat::HULL);
    lathe(b, (0.0, 0.0), &q(&[(30.0, 4.6), (30.05, 4.5), (33.0, 4.5), (33.05, 4.6)]), 32, NONE, DARK, mat::PAINT);
    lathe(b, (0.0, 0.0), &q(&[(33.0, 4.6), (44.0, 4.6)]), 32, NONE, PALE, mat::HULL);
    lathe(b, (0.0, 0.0), &q(&[(44.0, 4.6), (45.5, 5.1), (53.0, 5.1), (56.5, 4.4), (59.5, 3.1), (61.6, 1.5), (62.5, 0.02)]), 32, NONE, [0.78, 0.78, 0.76], mat::PAINT);
    for y in [12.0, 18.0, 24.0, 38.5, 47.0] { lathe(b, (0.0, 0.0), &q(&[(y - 0.12, 4.6), (y - 0.1, 4.72), (y + 0.1, 4.72), (y + 0.12, 4.6)]), 32, NONE, STEEL, mat::PAINT); }
    lathe(b, (0.0, 0.0), &q(&[(27.0, 4.66), (27.5, 4.66)]), 32, NONE, glow, mat::GLOW);
    for i in 0..5 {
        // Engines
        let (x, z) = if i == 4 { (0.0, 0.0) } else { let a = (i as f64 + 0.5) * TAU / 4.0; (2.7 * k * a.cos(), 2.7 * k * a.sin()) };
        lathe(b, (x, z), &q(&[(3.2, 1.25), (4.4, 1.0), (5.6, 0.55), (6.0, 0.5), (6.8, 0.9)]), 18, NONE, [0.22, 0.21, 0.21], mat::PAINT);
        lathe(b, (x, z), &q(&[(4.5, 1.0), (4.55, 1.06), (4.7, 1.06), (4.75, 0.96)]), 18, NONE, STEEL, mat::PAINT);
    }
    lathe(b, (0.0, 0.0), &q(&[(6.55, 0.02), (6.6, 4.2)]), 32, NONE, DARK, mat::PAINT);
    for i in 0..4 {
        // Legs, folded struts and fins for steering
        let a = i as f64 * TAU / 4.0;
        let (s, c) = a.sin_cos();
        let p = |r: f64, y: f64| [r * k * c, y * k, r * k * s];
        tube(b, p(4.6, 13.0), p(9.6, 0.5), 0.34 * k, 10, PALE, mat::PAINT);
        tube(b, p(4.5, 7.6), p(8.8, 1.8), 0.20 * k, 8, STEEL, mat::PAINT);
        lathe(b, (9.6 * k * c, 9.6 * k * s), &q(&[(0.0, 1.3), (0.2, 1.3), (0.4, 0.9), (0.8, 0.3)]), 14, NONE, STEEL, mat::PAINT);
        turned(b, p(5.4, 29.0), PI * 0.5 - a, 0.0, |b| b.add_box(-1.1 * k, 1.1 * k, -0.9 * k, 0.9 * k, -0.8 * k, 1.2 * k, STEEL, mat::CORRUGATED));
        tube(b, p(4.75, 7.2), p(4.75, 43.6), 0.09 * k, 6, STEEL, mat::PAINT);
    }
}

/// Tower with lift and arms beside a rocket of the size `k`.
pub(crate) fn gantry(b: &mut LmBuilder, k: f64) {
    let h = 58.0 * k;
    let (x0, x1, w) = (12.0 * k, 20.0 * k, 4.0);
    let c = [[x0, -w], [x1, -w], [x1, w], [x0, w]];
    let red = [0.56, 0.17, 0.09];
    for e in c { b.add_strut([e[0], 0.0, e[1]], [e[0], h, e[1]], 0.38, red, mat::PAINT); }
    let n = 10;
    for l in 0..n {
        let (y0, y1) = (h * l as f64 / n as f64, h * (l + 1) as f64 / n as f64);
        for j in 0..4 {
            let (p, q) = (c[j], c[(j + 1) % 4]);
            tube(b, [p[0], y1, p[1]], [q[0], y1, q[1]], 0.18, 6, red, mat::PAINT);
            let (p, q) = if l % 2 == 0 { (p, q) } else { (q, p) };
            tube(b, [p[0], y0, p[1]], [q[0], y1, q[1]], 0.12, 5, red, mat::PAINT);
            tube(b, [p[0], y1 + 1.1, p[1]], [q[0], y1 + 1.1, q[1]], 0.05, 4, YELLOW, mat::PAINT);
        }
        b.add_box(x0, x1, y1 - 0.12, y1, -w, w, STEEL, mat::PAINT);
        soft(b, (x0 - 0.4, x0 + 0.1), (y1 + 0.3, y1 + 0.6), (w - 0.6, w - 0.1), 0.08, LAMP, mat::GLOW);
        if l % 3 == 2 {
            // Arm with its hoses, and the soft collar at the end
            for s in [-1.1, 1.1] { b.add_strut([5.6 * k, y1 + 0.9, s], [x0, y1 + 0.9, s], 0.14, red, mat::PAINT); b.add_strut([5.6 * k, y1 - 0.9, s], [x0, y1 - 0.9, s], 0.14, red, mat::PAINT); }
            b.add_box(5.4 * k, x0, y1 - 1.0, y1 - 0.9, -1.1, 1.1, STEEL, mat::PAINT);
            tube(b, [4.6 * k, y1 - 0.4, 0.5], [x0, y1 - 0.4, 0.5], 0.24, 8, GOLD, mat::FOIL);
            b.add_box(4.7 * k, 5.6 * k, y1 - 1.2, y1 + 1.4, -1.4, 1.4, [0.32, 0.33, 0.35], mat::CORRUGATED);
        }
    }
    b.add_box(15.0 * k, 17.6 * k, h * 0.34, h * 0.34 + 3.0, -1.4, 1.4, YELLOW, mat::PAINT);
    tube(b, [16.0 * k, h, 0.0], [16.0 * k, h + 9.0, 0.0], 0.12, 6, STEEL, mat::PAINT);
    soft(b, (16.0 * k - 0.5, 16.0 * k + 0.5), (h + 9.0, h + 10.0), (-0.5, 0.5), 0.15, RED, mat::BEACON);
}

/// Tipper that carries soil.
pub(crate) fn lorry(b: &mut LmBuilder) {
    b.add_box(-1.5, 1.5, 1.9, 2.5, -7.4, 7.6, DARK, mat::PAINT);
    for s in [-1.0, 1.0] {
        for z in [-5.4, -1.6, 5.4] {
            turned(b, [s * 2.0, 1.75, z], s * PI * 0.5, PI * 0.5, |b| {
                lathe(b, (0.0, 0.0), &[(0.0, 1.2), (0.1, 1.72), (1.2, 1.72), (1.3, 1.2), (1.2, 0.9), (1.05, 0.02)], 22, (22.0, 0.012), [0.24, 0.24, 0.25], mat::PAINT);
                lathe(b, (0.0, 0.0), &[(1.06, 0.5), (1.3, 0.42), (1.34, 0.02)], 12, NONE, YELLOW, mat::PAINT);
            });
        }
        // Sides of the tub, ribbed
        let q = |x: f64, y: f64, z: f64| b.pt(s * x, y, z);
        let v = [q(2.6, 2.7, -7.2), q(2.6, 2.7, 3.2), q(3.5, 6.2, 3.6), q(3.5, 6.2, -8.0)];
        let n = b.right.scale(s * 3.5).sub(b.up.scale(0.9)).normalize();
        b.push_quad(v[0], v[1], v[2], v[3], n, YELLOW, mat::PAINT);
        b.push_quad(v[0], v[1], v[2], v[3], n.neg(), YELLOW.map(|c| c * 0.6), mat::PAINT);
        for i in 0..5 { let z = -7.0 + 2.5 * i as f64; b.add_strut([s * 2.75, 2.7, z], [s * 3.62, 6.2, z], 0.12, YELLOW, mat::PAINT); }
        tube(b, [s * 3.5, 6.2, -8.0], [s * 3.5, 6.2, 3.6], 0.14, 6, YELLOW, mat::PAINT);
        soft(b, (s * 1.8 - 0.35, s * 1.8 + 0.35), (2.9, 3.4), (8.1, 8.3), 0.06, LAMP, mat::GLOW);
        soft(b, (s * 1.8 - 0.3, s * 1.8 + 0.3), (2.1, 2.4), (-7.5, -7.35), 0.04, RED, mat::GLOW);
    }
    b.add_box(-2.6, 2.6, 2.5, 2.8, -7.2, 3.2, YELLOW, mat::PAINT);
    b.add_box(-3.4, 3.4, 2.7, 7.0, 3.2, 3.5, YELLOW, mat::CORRUGATED);
    // Its load
    lathe(b, (0.0, -2.2), &[(4.6, 3.2), (5.8, 2.6), (6.9, 1.2), (7.2, 0.02)], 12, (5.0, 0.06), SOIL, mat::SPOIL);
    // Cabin under pressure: round, glazed in front
    soft(b, (-2.4, 2.4), (2.4, 5.9), (4.2, 8.0), 0.55, PALE, mat::PAINT);
    soft(b, (-1.9, 1.9), (3.9, 5.3), (7.7, 8.12), 0.20, [0.04, 0.07, 0.10], mat::PAINT);
    for s in [-1.0, 1.0] { soft(b, (s * 2.25 - 0.22, s * 2.25 + 0.22), (3.9, 5.2), (5.4, 7.2), 0.15, [0.04, 0.07, 0.10], mat::PAINT); }
    soft(b, (-1.7, 1.7), (5.8, 6.7), (4.4, 5.6), 0.15, GOLD, mat::FOIL);
    soft(b, (-1.4, 1.4), (6.0, 6.3), (7.0, 7.4), 0.08, LAMP, mat::GLOW);
}

/// Covered bridge ahead from `z0` to `z1`, its deck at the level of the origin; hung from the tower it starts at.
pub(crate) fn bridge(b: &mut LmBuilder, z0: f64, z1: f64, core: f64, neon: Rgb) {
    use crate::mine_shapes::truss;
    let l = z1 - z0;
    b.add_box(-4.5, 4.5, -0.7, 0.0, z0, z1, [0.34, 0.35, 0.38], mat::INTERIOR);
    truss(b, (-3.4, 3.4), (-4.6, -0.9), (z0, z1), (l / 9.0).round().max(2.0) as usize, 0.26, STEEL);
    for s in [-1.0, 1.0] {
        b.add_box((s * 4.3f64).min(s * 4.7), (s * 4.3f64).max(s * 4.7), -1.0, 0.9, z0, z1, PALE, mat::PAINT);
        b.add_box((s * 4.7f64).min(s * 4.76), (s * 4.7f64).max(s * 4.76), -0.4, -0.1, z0, z1, neon, mat::GLOW);
        tube(b, [s * 4.35, 1.25, z0], [s * 4.35, 1.25, z1], 0.06, 5, STEEL, mat::PAINT);
    }
    // Ribs, with panes between them
    let arc = |k: usize| { let (s, c) = (k as f64 / 8.0 * PI).sin_cos(); (-4.5 * c, 0.9 + 4.3 * s) };
    let n = (l / 7.0).round().max(2.0) as usize;
    for i in 0..=n {
        let z = z0 + l * i as f64 / n as f64;
        for k in 0..8 { let (p, q) = (arc(k), arc(k + 1)); tube(b, [p.0, p.1, z], [q.0, q.1, z], 0.16, 6, PALE, mat::PAINT); }
        if i % 2 == 1 { soft(b, (-0.6, 0.6), (4.85, 5.0), (z - 0.4, z + 0.4), 0.05, WARM, mat::GLOW); }
    }
    for k in 0..8 {
        let (p, q) = (arc(k), arc(k + 1));
        let out = b.right.scale(p.0 + q.0).add(b.up.scale(p.1 + q.1 - 1.8)).normalize();
        let v = [b.pt(p.0, p.1, z0), b.pt(q.0, q.1, z0), b.pt(q.0, q.1, z1), b.pt(p.0, p.1, z1)];
        b.push_quad(v[0], v[1], v[2], v[3], out, [0.45, 0.75, 0.95], mat::GLASS_PLAIN);
        if k > 0 { tube(b, [p.0, p.1, z0], [p.0, p.1, z1], 0.09, 5, PALE, mat::PAINT); }
    }
    // Stays
    for s in [-1.0, 1.0] {
        for t in [0.30, 0.55, 0.80] {
            let z = core + (z1 - core) * t;
            tube(b, [s * 2.0, 10.0 + 26.0 * t, core * 0.92], [s * 4.5, 0.2, z], 0.14, 6, STEEL, mat::PAINT);
        }
    }
    // Portal at the terrace
    for s in [-1.0, 1.0] { soft(b, (s * 5.3 - 0.7, s * 5.3 + 0.7), (-1.0, 6.2), (z1 - 2.2, z1 - 0.6), 0.15, PALE, mat::PAINT); }
    soft(b, (-6.0, 6.0), (5.4, 6.8), (z1 - 2.3, z1 - 0.5), 0.15, PALE, mat::PAINT);
    b.add_box(-3.0, 3.0, 5.9, 6.3, z1 - 0.5, z1 - 0.42, neon, mat::GLOW);
}

/// Column of lifts from `y0` to `top` with a landing at each of the `decks`, the look-out on its head.
pub(crate) fn lift_column(b: &mut LmBuilder, y0: f64, top: f64, r: f64, decks: &[f64], neon: Rgb) {
    const N: usize = 20;
    let at = |y: f64| r * (1.0 - 0.2 * (y - y0) / (top - y0));
    b.add_frustum(0.0, 0.0, y0, top, r, r * 0.8, N, [0.50, 0.54, 0.62], mat::FACADE, true);
    lathe(b, (0.0, 0.0), &[(y0 - 0.5, r * 1.5), (y0 + 1.0, r * 1.5), (y0 + 1.6, r * 1.42), (y0 + 9.0, r * 1.06), (y0 + 14.0, r * 1.02)], 40, NONE, PALE, mat::HULL);
    // Fins on the edges, and between some of them the lifts in tubes of glass
    for k in 0..N {
        let (s, c) = (k as f64 / N as f64 * TAU).sin_cos();
        let e = |y: f64, d: f64| [(at(y) + d) * c, y, (at(y) + d) * s];
        b.add_strut(e(y0 + 8.0, 0.25), e(top, 0.25), 0.45, PALE, mat::PAINT);
    }
    for k in 0..4 {
        let (s, c) = ((k as f64 + 0.5) / 4.0 * TAU + 0.157).sin_cos();
        let e = |y: f64| [(at(y) + 2.4) * c, y, (at(y) + 2.4) * s];
        for d in [-1.0, 1.0] {
            let f = |y: f64| { let p = e(y); [p[0] - s * 1.9 * d, p[1], p[2] + c * 1.9 * d] };
            tube(b, f(y0 + 2.0), f(top), 0.22, 6, STEEL, mat::PAINT);
        }
        tube(b, e(y0 + 2.0), e(top), 1.75, 12, [0.05, 0.08, 0.11], mat::GLASS_PLAIN);
        for i in 0..3 {
            let y = y0 + (top - y0) * (0.08 + 0.28 * i as f64 + 0.2 * luck(k * 3 + i, 31));
            let p = e(y);
            lathe(b, (p[0], p[2]), &[(y, 0.02), (y, 2.0), (y + 0.5, 2.05), (y + 0.5, 1.95), (y + 3.0, 1.95), (y + 3.0, 2.05), (y + 3.5, 2.0), (y + 3.6, 0.02)], 16, NONE, WARM, mat::GLOW);
        }
    }
    for (i, &y) in decks.iter().enumerate() {
        let q = at(y);
        lathe(b, (0.0, 0.0), &[(y - 3.4, q), (y - 1.2, q + 6.6), (y - 0.9, q + 7.0), (y - 0.1, q + 7.0), (y, q + 6.8), (y, q)], 48, NONE, PALE, mat::PAINT);
        lathe(b, (0.0, 0.0), &[(y - 0.75, q + 7.04), (y - 0.35, q + 7.04)], 48, NONE, if i % 2 == 0 { neon } else { WARM }, mat::GLOW);
        crate::works::rail_ring(b, (0.0, 0.0), y, q + 6.7, 40, STEEL);
        // Rooms of the landing
        lathe(b, (0.0, 0.0), &[(y, q + 2.2), (y + 0.9, q + 2.2), (y + 0.9, q + 2.1), (y + 3.4, q + 2.1), (y + 3.4, q + 3.4), (y + 4.0, q + 3.4), (y + 4.2, q)], 48, NONE, STEEL, mat::PAINT);
        for k in 0..24 { turned(b, [0.0; 3], (k as f64 + 0.5) / 24.0 * TAU, 0.0, |b| b.add_box(-1.6, 1.6, y + 1.0, y + 3.2, q + 2.1, q + 2.2, WARM, mat::GLOW)); }
    }
    // Head: a dish of three storeys under a shallow roof
    let (h, w) = (top, r * 2.0);
    lathe(b, (0.0, 0.0), &[(h - 10.0, r * 0.82), (h - 2.0, r * 0.95), (h + 6.0, w * 0.72), (h + 11.0, w * 0.95), (h + 12.0, w), (h + 12.6, w)], 56, NONE, PALE, mat::HULL);
    b.add_frustum(0.0, 0.0, h + 12.6, h + 21.0, w * 0.985, w * 0.985, 40, [0.5, 0.54, 0.6], mat::FACADE, false);
    for y in [16.6, 21.0] { lathe(b, (0.0, 0.0), &[(h + y, w * 0.98), (h + y, w + 1.0), (h + y + 0.7, w + 1.0), (h + y + 0.7, w * 0.98)], 56, NONE, PALE, mat::PAINT); }
    lathe(b, (0.0, 0.0), &[(h + 11.2, w * 0.965), (h + 11.8, w * 0.995)], 56, NONE, neon, mat::GLOW);
    lathe(b, (0.0, 0.0), &[(h + 21.7, w), (h + 24.0, w * 0.72), (h + 24.6, w * 0.40), (h + 30.0, w * 0.34), (h + 31.5, w * 0.24), (h + 31.6, 0.02)], 56, NONE, PALE, mat::HULL);
    crate::works::rail_ring(b, (0.0, 0.0), h + 21.7, w + 0.8, 64, STEEL);
    turned(b, [0.0, h + 31.4, 0.0], 0.0, 0.0, |b| mast(b, 60.0));
    for k in 0..3 {
        turned(b, [0.0, h + 24.4, 0.0], k as f64 / 3.0 * TAU, 0.0, |b| {
            tube(b, [0.0, 0.0, w * 0.56], [0.0, 4.6, w * 0.56], 0.35, 8, STEEL, mat::PAINT);
            turned(b, [0.0, 6.0, w * 0.56], 0.0, 0.9, |b| lathe(b, (0.0, 0.0), &[(-0.4, 0.02), (0.0, 1.6), (1.2, 3.6), (1.35, 3.6), (0.25, 1.5), (-0.1, 0.02)], 24, NONE, PALE, mat::PAINT));
        });
    }
}

/// Tree in the open, where there is no air: a bell of glass over its tub, with the machine that keeps it alive.
pub(crate) fn glass_tree(b: &mut LmBuilder, h: f64, fir: bool, neon: Rgb) {
    let r = 1.7 + 0.19 * h;
    lathe(b, (0.0, 0.0), &[(0.0, r + 0.5), (0.42, r + 0.5), (0.5, r + 0.42), (0.5, r + 0.1), (0.9, r + 0.05), (0.98, r - 0.05), (0.98, 0.02)], 32, NONE, [0.36, 0.36, 0.37], mat::PAINT);
    lathe(b, (0.0, 0.0), &[(0.985, r - 0.25), (1.10, 0.02)], 24, NONE, [0.10, 0.075, 0.05], mat::PAINT);
    lathe(b, (0.0, 0.0), &[(0.60, r + 0.09), (0.66, r + 0.09)], 32, NONE, neon, mat::GLOW);
    for i in 0..9 {
        let (s, c) = (i as f64 * 2.4).sin_cos();
        let q = (r - 0.55) * (0.45 + 0.55 * ((i * 5 % 9) as f64 / 9.0));
        lathe(b, (q * c, q * s), &[(1.02, 0.10), (1.18, 0.30), (1.34, 0.22), (1.42, 0.03)], 7, NONE, [0.10, 0.26 + 0.02 * (i % 4) as f32, 0.08], mat::PAINT);
    }
    crate::habitat_shapes::tree(b, 0.0, 1.0, 0.0, h, (r - 0.4).min(1.0 + 0.2 * h), fir, true, [0.09, 0.32, 0.11], mat::PAINT);
    let top = 1.0 + h + 1.0;
    let bell = |t: f64| { let a = t * PI * 0.5; (1.0 + (top - 1.0) * a.sin(), ((r - 0.02) * a.cos().powf(0.62)).max(0.04)) };
    let line: Vec<_> = (0..=10).map(|i| bell(i as f64 / 10.0)).collect();
    lathe(b, (0.0, 0.0), &line, 20, NONE, [0.72, 0.88, 0.95], mat::GLASS_PLAIN);
    let bars: Vec<_> = line.iter().step_by(2).collect();
    for i in 0..5 {
        let (s, c) = (i as f64 / 5.0 * TAU).sin_cos();
        for w in bars.windows(2) { b.add_strut([w[0].1 * c, w[0].0, w[0].1 * s], [w[1].1 * c, w[1].0, w[1].1 * s], 0.035, STEEL, mat::PAINT); }
    }
    lathe(b, (0.0, 0.0), &[(top - 0.10, 0.36), (top + 0.05, 0.34), (top + 0.16, 0.12), (top + 0.5, 0.02)], 12, NONE, STEEL, mat::PAINT);
    // The machine
    turned(b, [0.0; 3], 0.6, 0.0, |b| {
        soft(b, (-0.55, 0.55), (0.0, 1.15), (r + 0.35, r + 0.95), 0.06, [0.62, 0.62, 0.60], mat::PAINT);
        for k in 0..4 { b.add_box(-0.42, 0.42, 0.25 + 0.14 * k as f64, 0.31 + 0.14 * k as f64, r + 0.95, r + 0.97, [0.08, 0.08, 0.09], mat::PAINT); }
        b.add_box(0.22, 0.42, 0.90, 1.0, r + 0.95, r + 0.97, neon, mat::GLOW);
        tube(b, [0.3, 1.1, r + 0.6], [0.3, 1.3, r - 0.1], 0.07, 8, STEEL, mat::PAINT);
    });
}

/// What the first ones came with, kept on a round stage behind a rope.
pub(crate) fn old_lander(b: &mut LmBuilder, neon: Rgb) {
    let stone = [0.33, 0.33, 0.34];
    lathe(b, (0.0, 0.0), &[(0.0, 10.4), (0.16, 10.4), (0.16, 9.7), (0.32, 9.7), (0.32, 9.0), (0.48, 9.0), (0.48, 0.02)], 48, NONE, stone, mat::PAINT_LIT);
    lathe(b, (0.0, 0.0), &[(0.06, 10.42), (0.11, 10.42)], 48, NONE, neon, mat::GLOW);
    // The dust it stands in was left as it was
    lathe(b, (0.0, 0.0), &[(0.485, 7.6), (0.60, 6.8), (0.62, 0.02)], 40, NONE, [0.24, 0.235, 0.23], mat::PAINT_LIT);
    for i in 0..20 {
        let p = |i: usize| { let (s, c) = (i as f64 / 20.0 * TAU).sin_cos(); [8.4 * c, 0.48, 8.4 * s] };
        let (p, q) = (p(i), p(i + 1));
        lathe(b, (p[0], p[2]), &[(0.48, 0.16), (0.52, 0.15), (0.54, 0.035), (1.42, 0.035), (1.48, 0.06), (1.54, 0.01)], 8, NONE, [0.60, 0.48, 0.22], mat::PAINT_LIT);
        if i % 20 != 4 {
            let at = |t: f64| [p[0] + (q[0] - p[0]) * t, 1.40 - 0.9 * t * (1.0 - t), p[2] + (q[2] - p[2]) * t];
            for k in 0..5 { tube(b, at(k as f64 / 5.0), at((k + 1) as f64 / 5.0), 0.025, 5, [0.42, 0.06, 0.07], mat::PAINT_LIT); }
        }
    }
    for i in 0..5 {
        // Floodlights at its feet
        turned(b, [0.0; 3], (i as f64 + 0.5) / 5.0 * TAU, 0.0, |b| {
            tube(b, [0.0, 0.48, 7.5], [0.0, 0.78, 7.5], 0.05, 6, STEEL, mat::PAINT);
            turned(b, [0.0, 0.9, 7.5], TAU * 0.5, 0.95, |b| {
                lathe(b, (0.0, 0.0), &[(-0.22, 0.02), (-0.20, 0.12), (0.12, 0.22), (0.12, 0.19)], 12, NONE, [0.10, 0.10, 0.11], mat::PAINT);
                lathe(b, (0.0, 0.0), &[(0.09, 0.19), (0.10, 0.02)], 12, NONE, LAMP, mat::GLOW);
            });
        });
    }
    let gold = [0.62, 0.44, 0.14];
    // Lower half: eight-sided box in foil on four legs
    b.add_frustum(0.0, 0.0, 2.1, 3.75, 2.25, 2.25, 8, gold, mat::FOIL_LIT, true);
    b.add_frustum(0.0, 0.0, 2.02, 2.1, 2.05, 2.25, 8, [0.12, 0.12, 0.13], mat::PAINT_LIT, false);
    lathe(b, (0.0, 0.0), &[(1.15, 0.78), (1.5, 0.62), (2.05, 0.28)], 20, NONE, [0.16, 0.15, 0.15], mat::PAINT_LIT);
    for i in 0..4 {
        turned(b, [0.0; 3], i as f64 * TAU / 4.0, 0.0, |b| {
            let foot = [0.0, 0.70, 4.3];
            tube(b, [0.0, 3.55, 2.1], foot, 0.10, 10, gold, mat::FOIL_LIT);
            for s in [-1.0, 1.0] {
                tube(b, [s * 0.85, 2.2, 1.95], [0.0, 1.55, 3.45], 0.055, 8, gold, mat::FOIL_LIT);
                tube(b, [s * 0.85, 3.5, 1.95], [0.0, 2.1, 3.1], 0.045, 8, STEEL, mat::PAINT_LIT);
            }
            lathe(b, (0.0, 4.3), &[(0.60, 0.46), (0.64, 0.50), (0.74, 0.30), (0.80, 0.08)], 16, NONE, gold, mat::FOIL_LIT);
            if i == 0 {
                // Ladder
                for s in [-0.2, 0.2] { tube(b, [s, 3.6, 2.28], [s, 1.25, 3.9], 0.022, 6, STEEL, mat::PAINT_LIT); }
                for k in 0..9 { let t = k as f64 / 8.0; tube(b, [-0.2, 3.55 - 2.25 * t, 2.31 + 1.55 * t], [0.2, 3.55 - 2.25 * t, 2.31 + 1.55 * t], 0.016, 6, STEEL, mat::PAINT_LIT); }
                b.add_box(-0.45, 0.45, 3.62, 3.68, 1.9, 2.75, STEEL, mat::PAINT_LIT);
            }
        });
    }
    // Upper half: the cabin, its two windows, the hatch, tanks on either side
    let grey = [0.56, 0.56, 0.55];
    turned(b, [0.0, 4.9, 0.0], 0.0, TAU / 4.0, |b| lathe(b, (0.0, 0.0), &[(-1.45, 0.02), (-1.45, 1.05), (-1.35, 1.18), (1.25, 1.18), (1.62, 0.85), (1.62, 0.02)], 24, NONE, grey, mat::PAINT_LIT));
    soft(b, (-1.55, 1.55), (3.76, 5.3), (-1.5, 0.7), 0.28, [0.40, 0.40, 0.41], mat::PAINT_LIT);
    for s in [-1.0, 1.0] {
        lathe(b, (s * 1.75, -0.4), &[(3.85, 0.05), (4.0, 0.42), (4.4, 0.58), (4.8, 0.42), (4.95, 0.05)], 16, NONE, gold, mat::FOIL_LIT);
        turned(b, [s * 0.52, 5.25, 1.52], 0.0, 0.0, |b| b.add_box(-0.26, 0.26, -0.20, 0.24, 0.0, 0.05, [0.03, 0.04, 0.06], mat::PAINT_LIT));
        for z in [-1.4, 0.9] {
            tube(b, [s * 1.3, 4.7, z], [s * 2.05, 4.85, z], 0.05, 6, STEEL, mat::PAINT_LIT);
            for d in [[0.0, 0.28, 0.0], [0.0, -0.28, 0.0], [s * 0.28, 0.0, 0.0]] { tube(b, [s * 2.05, 4.85, z], [s * 2.05 + d[0], 4.85 + d[1], z], 0.075, 8, [0.16, 0.15, 0.15], mat::PAINT_LIT); }
        }
    }
    b.add_box(-0.42, 0.42, 3.86, 4.68, 1.60, 1.68, [0.44, 0.44, 0.45], mat::PAINT_LIT);
    turned(b, [0.55, 6.2, -0.3], 0.5, 0.9, |b| lathe(b, (0.0, 0.0), &[(0.0, 0.04), (0.12, 0.34), (0.26, 0.48)], 18, NONE, [0.72, 0.72, 0.70], mat::PAINT_LIT));
    tube(b, [0.55, 5.7, -0.3], [0.55, 6.2, -0.3], 0.03, 6, STEEL, mat::PAINT_LIT);
    tube(b, [-0.7, 5.9, -0.6], [-0.7, 7.6, -0.6], 0.012, 5, STEEL, mat::PAINT_LIT);
    // A desk to read from
    turned(b, [0.0; 3], 0.0, 0.0, |b| {
        tube(b, [0.0, 0.48, 9.2], [0.0, 1.35, 9.2], 0.09, 8, STEEL, mat::PAINT_LIT);
        turned(b, [0.0, 1.45, 9.2], 0.0, 0.55, |b| { soft(b, (-0.75, 0.75), (-0.04, 0.04), (-0.42, 0.42), 0.02, [0.20, 0.21, 0.23], mat::PAINT_LIT); b.add_box(-0.66, 0.66, 0.045, 0.05, -0.34, 0.34, [0.55, 0.52, 0.42], mat::GLOW); });
    });
}

/// Tub with a tree in it.
pub(crate) fn tub(b: &mut LmBuilder, h: f64, fir: bool) {
    lathe(b, (0.0, 0.0), &[(0.0, 1.25), (0.1, 1.3), (1.1, 1.6), (1.35, 1.72), (1.45, 1.72), (1.45, 1.5), (1.15, 1.45), (1.15, 0.02)], 20, NONE, [0.40, 0.40, 0.41], mat::PAINT);
    lathe(b, (0.0, 0.0), &[(1.16, 1.45), (1.24, 0.02)], 16, NONE, [0.10, 0.07, 0.045], mat::PAINT);
    crate::habitat_shapes::tree(b, 0.0, 1.1, 0.0, h, 1.2 + 0.20 * h, fir, true, [0.09, 0.32, 0.11], mat::PAINT);
}

/// Half a pipe along local z, seen from outside or from within.
fn shell(b: &mut LmBuilder, r: f64, z: &[f64], within: bool, col: Rgb, m: f32) {
    const N: usize = 36;
    let e = if within { -1.0 } else { 1.0 };
    for w in z.windows(2) {
        let base = (b.verts.len() / 10) as u32;
        for i in 0..=N {
            let (s, c) = (i as f64 / N as f64 * PI).sin_cos();
            let n = b.up.scale(s * e).sub(b.right.scale(c * e));
            for z in w {
                let p = b.pt(-r * c, r * s, *z);
                b.verts.extend_from_slice(&[p.x as f32, p.y as f32, p.z as f32, n.x as f32, n.y as f32, n.z as f32, col[0], col[1], col[2], m]);
            }
        }
        for i in 0..N as u32 {
            let p = base + 2 * i;
            for t in [[p, p + 1, p + 3], [p, p + 3, p + 2]] { push_facing(b, t); }
        }
    }
}

/// Hangar over local z from -70 to 70, `w` wide to either side and as high, its gate in front half open.
pub(crate) fn hangar(b: &mut LmBuilder, w: f64, col: Rgb, neon: Rgb, salt: usize) {
    let on = |x: f64, r: f64| (r * r - x * x).max(0.0).sqrt();
    shell(b, w, &[-70.0, 70.0], false, col, mat::HULL);
    shell(b, w - 1.6, &[-69.5, 70.0], true, [0.36, 0.37, 0.39], mat::ROOM);
    // Ribs outside, heavier ones around the gate and the back
    const N: usize = 28;
    for k in 0..=10 {
        let z = -70.0 + 14.0 * k as f64;
        let (hw, r) = if k % 10 == 0 { (1.5, w + 0.5) } else { (0.55, w + 0.4) };
        for i in 0..N {
            let p = |i: usize| { let (s, c) = (i as f64 / N as f64 * PI).sin_cos(); [-r * c, r * s, z] };
            b.add_strut(p(i), p(i + 1), hw, if k % 10 == 0 { PALE } else { STEEL }, mat::PAINT);
        }
    }
    // Long roof lights and the vents between them
    for a in [0.36, 0.44, 0.56, 0.64] {
        let (s, c) = (a * PI).sin_cos();
        for k in 0..10 {
            if k == 0 || k == 9 { continue }
            let z = -70.0 + 14.0 * k as f64;
            let at = |r: f64, z: f64| [-r * c, r * s, z];
            b.add_strut(at(w + 0.1, z + 2.0), at(w + 0.1, z + 12.0), 1.0, STEEL, mat::PAINT);
            b.add_strut(at(w + 0.45, z + 2.4), at(w + 0.45, z + 11.6), 0.72, [0.05, 0.08, 0.11], mat::GLASS);
        }
    }
    for k in 0..4 {
        let z = -49.0 + 28.0 * k as f64 + 7.0;
        lathe(b, (0.0, z), &[(w - 0.5, 1.7), (w + 2.6, 1.6), (w + 2.7, 2.5), (w + 3.3, 2.5), (w + 4.1, 1.4), (w + 4.2, 0.02)], 18, NONE, STEEL, mat::PAINT);
    }
    b.add_box(-0.4, 0.4, w + 1.9, w + 3.0, 69.6, 70.4, RED, mat::BEACON);
    // Footings along the sides, with lockers, pipes and lamps
    for s in [-1.0, 1.0] {
        let x = |p: f64, q: f64| ((s * p).min(s * q), (s * p).max(s * q));
        let e = x(w - 2.0, w + 3.0);
        b.add_box(e.0, e.1, -1.0, 4.2, -71.0, 71.0, [0.44, 0.44, 0.45], mat::PAINT);
        for y in [1.4, 2.4] { tube(b, [s * (w + 3.5), y, -68.0], [s * (w + 3.5), y, 68.0], 0.28, 8, if y < 2.0 { STEEL } else { GOLD }, mat::PAINT); }
        for k in 0..9 {
            let z = -62.0 + 15.5 * k as f64;
            let e = x(w + 3.0, w + 3.9);
            b.add_box(e.0, e.1, 1.0, 2.9, z - 0.2, z + 0.2, DARK, mat::PAINT);
            if luck(salt * 9 + k, 71) < 0.45 {
                let e = x(w + 3.0, w + 5.6);
                b.add_box(e.0, e.1, 0.0, 3.2, z + 3.0, z + 9.0, PALE, mat::CORRUGATED);
            }
            let e = x(w + 2.9, w + 3.1);
            b.add_box(e.0, e.1, 3.4, 3.8, z + 6.0, z + 7.6, WARM, mat::GLOW);
        }
    }
    // Back: a wall under the arch, piers, rows of windows, a door for people and one for lorries
    let up = b.fwd.neg();
    for i in 0..N {
        let p = |i: usize| { let (s, c) = (i as f64 / N as f64 * PI).sin_cos(); (-w * c, w * s) };
        let (p, q) = (p(i), p(i + 1));
        let v = [b.pt(p.0, 0.0, -70.0), b.pt(q.0, 0.0, -70.0), b.pt(q.0, q.1, -70.0), b.pt(p.0, p.1, -70.0)];
        b.push_quad(v[0], v[1], v[2], v[3], up, [0.50, 0.52, 0.55], mat::CORRUGATED);
    }
    for i in -5i32..=5 {
        let x = i as f64 * w * 0.165;
        b.add_box(x - 0.8, x + 0.8, 0.0, on(x, w - 0.6), -71.6, -70.0, PALE, mat::PAINT);
    }
    for (j, y) in [0.30, 0.42, 0.54, 0.72].into_iter().enumerate() {
        let h = w * y;
        let e = on(h, w - 2.5);
        b.add_box(-e, e, h - 0.7, h, -71.0, -70.0, STEEL, mat::PAINT);
        for i in -14i32..14 {
            let x = (i as f64 + 0.5) * w * 0.066;
            // Not where a pier stands
            let pier = (x / (w * 0.165)).round() * w * 0.165;
            if j == 3 || x.abs() + 2.4 > e || (x - pier).abs() < 3.0 || on(x.abs() + 2.4, w - 2.5) < h + 4.4 { continue }
            b.add_box(x - 2.3, x + 2.3, h + 0.6, h + 4.0, -70.35, -70.0, DARK, mat::PAINT);
            let lit = luck(salt * 131 + j * 31 + (i + 14) as usize, 73) < 0.4;
            b.add_box(x - 2.0, x + 2.0, h + 0.9, h + 3.7, -70.42, -70.35, if lit { WARM } else { [0.05, 0.08, 0.11] }, if lit { mat::GLOW } else { mat::GLASS });
        }
    }
    b.add_box(-w * 0.62, w * 0.62, w * 0.72 + 1.0, w * 0.72 + 1.5, -70.5, -70.0, neon, mat::GLOW);
    let g = w * 0.0825;
    for s in [-1.0, 1.0] {
        let c = s * g;
        soft(b, (c - 5.6, c + 5.6), (0.0, 9.6), (-71.2, -70.0), 0.2, STEEL, mat::PAINT);
        for k in 0..7 { b.add_box(c - 4.8, c + 4.8, 0.2 + 1.25 * k as f64, 1.35 + 1.25 * k as f64, -71.4, -71.2, if s > 0.0 { YELLOW } else { PALE }, mat::PAINT); }
        soft(b, (c - 6.2, c + 6.2), (10.0, 10.5), (-74.0, -70.0), 0.12, PALE, mat::PAINT);
        b.add_box(c - 2.0, c + 2.0, 9.75, 9.95, -73.0, -72.6, LAMP, mat::GLOW);
    }
    // Gate: leaves pushed to the sides, one behind the other, on a rail in the ground
    b.add_box(-w - 2.0, w + 2.0, 0.0, 0.12, 64.0, 69.0, [0.20, 0.20, 0.21], mat::PAINT);
    for s in [-1.0, 1.0] {
        for (j, (x0, x1)) in [(0.80, 0.985), (0.64, 0.83)].into_iter().enumerate() {
            let z = 67.6 - 2.0 * j as f64;
            for k in 0..5 {
                let x = |k: usize| w * (x0 + (x1 - x0) * k as f64 / 5.0);
                let (p, q) = (x(k), x(k + 1));
                let (hp, hq) = (on(p, w - 1.8), on(q, w - 1.8));
                for (z, n) in [(z, b.fwd), (z - 1.2, b.fwd.neg())] {
                    let v = [b.pt(s * p, 0.1, z), b.pt(s * q, 0.1, z), b.pt(s * q, hq, z), b.pt(s * p, hp, z)];
                    b.push_quad(v[0], v[1], v[2], v[3], n, PALE, mat::CORRUGATED);
                }
                let e = ((s * (p - 0.35)).min(s * (p + 0.35)), (s * (p - 0.35)).max(s * (p + 0.35)));
                b.add_box(e.0, e.1, 0.1, hp - 0.3, z - 1.4, z + 0.35, STEEL, mat::PAINT);
            }
            let e = ((s * w * x0).min(s * w * x1), (s * w * x0).max(s * w * x1));
            b.add_box(e.0, e.1, 0.3, 2.4, z, z + 0.12, YELLOW, mat::PAINT);
            for k in 0..3 { let x = s * w * (x0 + (x1 - x0) * (0.2 + 0.3 * k as f64)); b.add_box(x - 0.9, x + 0.9, 0.3, 2.4, z + 0.12, z + 0.16, DARK, mat::PAINT); }
        }
    }
    // Lamps along the edge of the gate
    for i in 1..12 {
        let (s, c) = (i as f64 / 12.0 * PI).sin_cos();
        let p = |r: f64, z: f64| [-r * c, r * s, z];
        b.add_strut(p(w - 1.2, 71.4), p(w - 1.2, 72.0), 0.7, DARK, mat::PAINT);
        b.add_strut(p(w - 1.35, 72.0), p(w - 1.35, 72.08), 0.55, LAMP, mat::GLOW);
    }
}

/// Launch pad 3 m high: rounded edge, scorched middle, painted circles, lamps around it and steps up.
pub(crate) fn pad(b: &mut LmBuilder, neon: Rgb) {
    let grey = [0.34, 0.34, 0.35];
    lathe(b, (0.0, 0.0), &[(-1.0, 50.5), (0.4, 50.2), (2.6, 47.0), (3.0, 46.2), (3.0, 34.0), (3.0, 16.0)], 72, NONE, grey, mat::PAINT);
    lathe(b, (0.0, 0.0), &[(3.0, 16.0), (2.94, 15.6), (2.92, 0.02)], 48, NONE, [0.11, 0.11, 0.115], mat::PAINT);
    for (q, w, col) in [(37.0, 0.7, [0.70, 0.70, 0.68]), (24.0, 0.35, [0.70, 0.70, 0.68]), (16.6, 0.6, YELLOW)] {
        lathe(b, (0.0, 0.0), &[(3.02, q + w), (3.02, q)], 72, NONE, col, mat::PAINT);
    }
    for i in 0..24 {
        turned(b, [0.0; 3], i as f64 / 24.0 * TAU, 0.0, |b| {
            b.add_box(-0.55, 0.55, 3.0, 3.35, 42.4, 43.6, DARK, mat::PAINT);
            b.add_box(-0.4, 0.4, 3.35, 3.42, 42.6, 43.4, if i % 6 == 0 { LAMP } else { neon }, mat::GLOW);
            if i % 2 == 0 { b.add_box(-0.06, 0.06, 3.0, 3.03, 17.4, 42.0, [0.20, 0.20, 0.21], mat::PAINT); }
            if i % 6 == 3 {
                for k in 0..8 { let y = 0.375 * k as f64; b.add_box(-2.4, 2.4, y - 0.3, y + 0.375, 52.6 - 0.8 * k as f64, 53.4 - 0.8 * k as f64, PALE, mat::PAINT); }
            }
        });
    }
}

/// What stands on the flat roof of a tower: few corners, there are thousands of them.
pub(crate) fn roof(b: &mut LmBuilder, hx: f64, hz: f64, y: f64, s: f64, tall: bool) {
    let e = 0.45;
    // Parapet: the inner sides catch the light
    let up = b.up;
    let (x, z) = (hx + 0.12, hz + 0.12);
    for (i, (p, q)) in [((-x, -z), (x, -z)), ((x, -z), (x, z)), ((x, z), (-x, z)), ((-x, z), (-x, -z))].into_iter().enumerate() {
        let n = [b.fwd, b.right.neg(), b.fwd.neg(), b.right][i];
        let t = |v: (f64, f64)| (v.0 - v.0.signum() * e, v.1 - v.1.signum() * e);
        let (a, c) = (t(p), t(q));
        let v = [b.pt(p.0, y + 1.1, p.1), b.pt(q.0, y + 1.1, q.1), b.pt(c.0, y + 1.1, c.1), b.pt(a.0, y + 1.1, a.1)];
        b.push_quad(v[0], v[1], v[2], v[3], up, PALE, mat::PAINT);
        let v = [b.pt(a.0, y, a.1), b.pt(c.0, y, c.1), v[2], v[3]];
        b.push_quad(v[0], v[1], v[2], v[3], n, STEEL, mat::PAINT);
        let v = [b.pt(p.0, y - 0.3, p.1), b.pt(q.0, y - 0.3, q.1), b.pt(q.0, y + 1.1, q.1), b.pt(p.0, y + 1.1, p.1)];
        b.push_quad(v[0], v[1], v[2], v[3], n.neg(), PALE, mat::PAINT);
    }
    let (w, d) = (hx * (0.28 + 0.2 * s), hz * 0.34);
    let c = hx * (0.35 * (s * 7.0).fract() - 0.17);
    crate::structures::tower_plain(b, (c - w, c + w), (-hz * 0.45 - d * 0.5, -hz * 0.45 + d), y, y + 2.6 + 1.6 * s, [0.50, 0.52, 0.55], mat::CORRUGATED);
    if tall {
        crate::structures::tower_plain(b, (-hx * 0.5, -hx * 0.5 + 2.4), (hz * 0.3, hz * 0.3 + 3.4), y, y + 1.7, PALE, mat::PAINT);
        b.add_strut([hx * 0.6, y, hz * 0.6], [hx * 0.6, y + 7.0 + 8.0 * s, hz * 0.6], 0.09, STEEL, mat::PAINT);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::DVec3;

    /// Every shape is closed towards the outside: normals of length one, triangles that face the way of them.
    #[test]
    fn shapes_of_the_moon_are_sound() {
        let all: Vec<(&str, Box<dyn Fn(&mut LmBuilder)>)> = vec![
            ("shuttle", Box::new(|b| ship(b, 1.0, PALE, RED, 0.2))),
            ("liner", Box::new(|b| ship(b, 2.4, PALE, RED, 0.8))),
            ("hauler", Box::new(|b| ship(b, 2.4, PALE, RED, 0.2))),
            ("container", Box::new(|b| container(b, [0.0; 3], [6.4, 2.9, 12.0], PALE))),
            ("tanks", Box::new(|b| tanks(b, RED))),
            ("shed", Box::new(|b| shed(b, 19.0, 11.0, 9.0, PALE, RED))),
            ("mast", Box::new(|b| mast(b, 34.0))),
            ("shelter", Box::new(|b| shelter(b, 5.5, -13.0, 13.0, PALE, RED))),
            ("array", Box::new(array)),
            ("rocket", Box::new(|b| rocket(b, 1.0, PALE, RED))),
            ("gantry", Box::new(|b| gantry(b, 1.0))),
            ("lorry", Box::new(lorry)),
            ("rover", Box::new(|b| rover(b, PALE))),
            ("street lamp", Box::new(|b| street_lamp(b, RED))),
            ("fountain", Box::new(|b| fountain(b, 9.0, 50.0, RED))),
            ("arm", Box::new(|b| arm(b, 5.4, 26.0, 78.0, 0.0, RED))),
            ("front", Box::new(|b| terrace_front(b, 18.0, 40.0, 26.0, RED))),
            ("hangar", Box::new(|b| hangar(b, 86.0, PALE, RED, 3))),
            ("pad", Box::new(|b| pad(b, RED))),
            ("bridge", Box::new(|b| bridge(b, 30.0, 300.0, 42.0, RED))),
            ("lift column", Box::new(|b| lift_column(b, 0.0, 500.0, 42.0, &[50.0, 100.0, 150.0], RED))),
            ("tub", Box::new(|b| tub(b, 7.0, false))),
            ("tub with a fir", Box::new(|b| tub(b, 7.0, true))),
            ("reactor", Box::new(|b| crate::mine_shapes::reactor(b, 40.0, 90.0, RED))),
            ("silos", Box::new(|b| crate::mine_shapes::silos(b, 40.0, 90.0, PALE, RED))),
            ("smelter", Box::new(|b| crate::mine_shapes::smelter(b, 40.0, 90.0, PALE, RED))),
            ("headframe", Box::new(|b| crate::mine_shapes::headframe(b, 40.0, 90.0, PALE, RED))),
            ("gallery", Box::new(|b| crate::mine_shapes::gallery(b, 180.0, 3.0, 45.0, (0.0, 0.0), RED))),
            ("excavator", Box::new(crate::mine_shapes::excavator)),
            ("heap", Box::new(|b| crate::mine_shapes::heap(b, 50.0, 3))),
            ("launch rail", Box::new(|b| crate::mine_shapes::launch_rail(b, 1800.0, &|t| 10.0 + 170.0 * t * t * t, RED))),
            ("stepped tower", Box::new(|b| crate::spire_shapes::stepped(b, 1.0, RED, WARM))),
            ("three towers", Box::new(|b| crate::spire_shapes::three_towers(b, 1.0, RED, WARM))),
            ("needle", Box::new(|b| crate::spire_shapes::needle(b, 1.0, RED, WARM))),
            ("light mast", Box::new(|b| crate::spire_shapes::light_mast(b, RED))),
            ("roof", Box::new(|b| roof(b, 12.0, 14.0, 30.0, 0.5, true))),
        ];
        for (name, make) in all {
            let (mut verts, mut indices, mut lights) = (Vec::new(), Vec::new(), Vec::new());
            // Left-handed, like the frames of the structures
            make(&mut LmBuilder { verts: &mut verts, indices: &mut indices, lights: &mut lights, origin: DVec3::ZERO, right: DVec3::new(-1.0, 0.0, 0.0), up: DVec3::Y, fwd: DVec3::new(0.0, 0.0, 1.0) });
            println!("SHAPE {name}: {} verts", verts.len() / 10);
            assert!(verts.len() / 10 < if name == "launch rail" { 220_000 } else if name.contains("tower") { 60_000 } else { 34_000 }, "{name}");
            assert!(verts.iter().all(|v| v.is_finite()), "{name}");
            let low = verts.chunks(10).map(|v| v[1]).fold(f32::MAX, f32::min);
            assert!((-1.9..0.8).contains(&low) || ["roof", "bridge"].contains(&name), "{name} stands at {low}");
            let at = |i: u32, o: usize| { let k = i as usize * 10 + o; DVec3::new(verts[k] as f64, verts[k + 1] as f64, verts[k + 2] as f64) };
            for v in verts.chunks(10) {
                assert!(((v[3] * v[3] + v[4] * v[4] + v[5] * v[5]).sqrt() - 1.0).abs() < 0.02, "{name}: normal {:?}", &v[3..6]);
            }
            // Foliage is seen from both sides
            let leaf = |i: u32| { let m = verts[i as usize * 10 + 9]; m == mat::LEAF || m == mat::NEEDLE };
            let wrong = indices.chunks(3).filter(|t| !leaf(t[0])).filter(|t| {
                let (p, q, r) = (at(t[0], 0), at(t[1], 0), at(t[2], 0));
                let n = at(t[0], 3).add(at(t[1], 3)).add(at(t[2], 3));
                let c = q.sub(p).cross(r.sub(p));
                c.len() > 1e-7 && c.normalize().dot(n) < -0.05
            }).count();
            assert!(wrong * 100 <= indices.len() / 3, "{name}: {wrong} of {} triangles face inwards", indices.len() / 3);
        }
    }
}
