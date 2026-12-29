//! Space stations as harbours of a sea of stars.
//!
//! Every station is built around the same quay: a runway between two canals, moored boats and a row of town houses,
//! all under a glass roof on painted ribs, standing on the hull of a ship. Buoys mark the fairway, red to starboard
//! and green to port. What grows around the quay gives the station its shape: a jellyfish, a nautilus, a lighthouse
//! on its anchor chain, a junk under sail, a coral, an island under glass, or the crescent of the terminal.
//!
//! The way in (`x` within the quay, above the deck, beyond both ends) stays open in all of them.

use std::f64::consts::{PI, TAU};

use crate::interior::Facility;
use crate::habitat::{trade, Plot, Pose, SHELL_H};
use crate::landmarks::LmBuilder;
use crate::math::DVec3;
use crate::monuments::lathe;
use crate::moon_shapes::NONE;
use crate::noise::fbm3;
use crate::signs::{Place, Sign};
use crate::structures::{mat, tower, Form, Rng, Structure, StructureGeo, StructureKind, BAY_H, BAY_HALF_W};

type Rgb = [f32; 3];
type P = [f64; 3];

const CREAM: Rgb = [0.80, 0.76, 0.66];
const INDIGO: Rgb = [0.08, 0.13, 0.32];
const VERMILION: Rgb = [0.70, 0.15, 0.07];
const COPPER: Rgb = [0.15, 0.42, 0.36];
const MUSTARD: Rgb = [0.74, 0.50, 0.13];
const CORAL: Rgb = [0.80, 0.34, 0.30];
const SLATE: Rgb = [0.22, 0.26, 0.32];
const WOOD: Rgb = [0.38, 0.24, 0.13];
const LEAF: Rgb = [0.08, 0.27, 0.10];
const SAND: Rgb = [0.52, 0.44, 0.30];
const WATER: Rgb = [0.01, 0.17, 0.21];
const WARM: Rgb = [1.0, 0.68, 0.34];
const RED: Rgb = [1.0, 0.10, 0.05];
const GREEN: Rgb = [0.05, 1.0, 0.35];
/// Hull and trim of a station.
const PAINTS: [(Rgb, Rgb); 6] = [(CREAM, VERMILION), (CREAM, COPPER), (INDIGO, MUSTARD), (COPPER, CREAM), (SLATE, CORAL), (CREAM, INDIGO)];
/// Fronts of the houses on the quay.
const FRONTS: [Rgb; 7] = [[0.78, 0.70, 0.56], [0.70, 0.36, 0.26], [0.36, 0.52, 0.56], [0.76, 0.56, 0.24], [0.62, 0.62, 0.58], [0.44, 0.54, 0.38], [0.74, 0.50, 0.46]];
/// Light of the lanterns, which also tints the quay.
pub(crate) const LAMPS: [Rgb; 5] = [[1.0, 0.62, 0.28], [1.0, 0.78, 0.48], [0.50, 0.95, 0.80], [1.0, 0.42, 0.26], [0.58, 0.78, 1.0]];

/// The glass roof springs from walls of this height and rises by so much.
const SPRING: f64 = 14.0;
const RISE: f64 = 56.0;
const HOUSE_X: f64 = 51.0;
/// Centre of the structures around the quay.
const YC: f64 = BAY_H * 0.5;

fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

/// Roof of the quay from side to side.
fn arch(t: f64) -> (f64, f64) {
    let a = PI * t;
    (-BAY_HALF_W * a.cos(), SPRING + RISE * a.sin())
}

/// Is `p` where ships come in?
fn in_fairway(p: P) -> bool {
    p[0].abs() < 95.0 && p[1] > -28.0 && p[1] < 105.0
}

/// Quad facing away from `from`, seen from both sides if `both`.
fn face(b: &mut LmBuilder, q: [P; 4], from: P, col: Rgb, m: f32, both: bool) {
    let v = q.map(|p| b.pt(p[0], p[1], p[2]));
    let mid = v[0].add(v[1]).add(v[2]).add(v[3]).scale(0.25).sub(b.pt(from[0], from[1], from[2]));
    let n = v[2].sub(v[0]).cross(v[3].sub(v[1]));
    if n.len() < 1e-9 {
        return;
    }
    let n = if n.dot(mid) < 0.0 { n.normalize().neg() } else { n.normalize() };
    b.push_quad(v[0], v[1], v[2], v[3], n, col, m);
    if both {
        b.push_quad(v[0], v[1], v[2], v[3], n.neg(), col, m);
    }
}

/// Limb through all of `p` without a gap at its bends; `look` paints the pieces.
fn vine(b: &mut LmBuilder, p: &[P], rad: impl Fn(usize) -> f64, n: usize, look: impl Fn(usize) -> Rgb, m: f32) {
    if crate::habitat_shapes::plain() {
        for i in 0..p.len() - 1 {
            limb(b, p[i], p[i + 1], rad(i), rad(i + 1), n, look(i), m);
        }
        return;
    }
    let n = n.max(12);
    let v: Vec<DVec3> = p.iter().map(|a| DVec3::new(a[0], a[1], a[2])).collect();
    let last = v.len() - 1;
    let way = |i: usize| v[(i + 1).min(last)].sub(v[i.saturating_sub(1)]).normalize();
    let mut u = if way(0).y.abs() < 0.9 { DVec3::Y } else { DVec3::X }.cross(way(0)).normalize();
    // One smooth skin; a ring is there twice where the colour changes
    let mut before: Option<(u32, Rgb)> = None;
    for i in 0..=last {
        // The frame is carried along, so nothing twists
        let d = way(i);
        u = u.sub(d.scale(u.dot(d))).normalize();
        let w = d.cross(u);
        let ring = |b: &mut LmBuilder, col: Rgb| {
            let base = (b.verts.len() / 10) as u32;
            // Thinner ahead: the skin leans that way
            let lean = d.scale((rad(i.saturating_sub(1)) - rad((i + 1).min(last))) / v[(i + 1).min(last)].dist(v[i.saturating_sub(1)]).max(1e-6));
            for k in 0..n {
                let (s, c) = (k as f64 * TAU / n as f64).sin_cos();
                let o = u.scale(c).add(w.scale(s));
                let (p, o) = (v[i].add(o.scale(rad(i))), o.add(lean));
                let p = b.pt(p.x, p.y, p.z);
                let o = b.right.scale(o.x).add(b.up.scale(o.y)).add(b.fwd.scale(o.z)).normalize();
                b.verts.extend_from_slice(&[p.x as f32, p.y as f32, p.z as f32, o.x as f32, o.y as f32, o.z as f32, col[0], col[1], col[2], m]);
            }
            base
        };
        if let Some((old, col)) = before {
            let new = ring(b, col);
            for k in 0..n as u32 {
                let q = (k + 1) % n as u32;
                crate::moon_shapes::push_facing(b, [old + k, old + q, new + q]);
                crate::moon_shapes::push_facing(b, [old + k, new + q, new + k]);
            }
            before = Some((new, col));
        }
        if i < last && before.is_none_or(|q| q.1 != look(i)) {
            let col = look(i);
            before = Some((ring(b, col), col));
        }
    }
}

fn lathe_at(b: &mut LmBuilder, p: P, line: &[(f64, f64)], n: usize, col: Rgb, m: f32) {
    crate::works::turned(b, p, 0.0, 0.0, |b| lathe(b, (0.0, 0.0), line, n, NONE, col, m));
}

/// Home at the end of a branch: a garden with a round hut and a tree under a ball of glass, `s` across half of it.
fn pod(b: &mut LmBuilder, p: P, s: f64, tip: Rgb, light: Rgb, luck: [f64; 3]) {
    crate::works::turned(b, p, luck[0] * TAU, 0.0, |b| {
        let c = s * 0.62;
        let ball = |from: f64, to: f64, k: usize| -> Vec<(f64, f64)> { (0..=k).map(|i| { let a = PI * lerp(from, to, i as f64 / k as f64); (c - s * a.cos(), (s * a.sin()).max(0.04)) }).collect() };
        lathe(b, (0.0, 0.0), &ball(0.0, 0.36, 4), 14, NONE, tip, mat::PAINT);
        lathe(b, (0.0, 0.0), &ball(0.36, 1.0, 6), 14, NONE, [0.70, 0.90, 0.95], mat::GLASS_PLAIN);
        // Rim and floor
        let (y, q) = (c - s * (PI * 0.36).cos(), s * (PI * 0.36).sin());
        lathe(b, (0.0, 0.0), &[(y - 0.5, q), (y - 0.4, q + 0.55), (y + 0.3, q + 0.55), (y + 0.4, q)], 14, NONE, CREAM, mat::PAINT);
        lathe(b, (0.0, 0.0), &[(y, q * 0.98), (y + 0.02, 0.05)], 14, NONE, [0.12, 0.27, 0.08], mat::ROCK);
        for i in 0..3 {
            // Ribs of the glass
            let a = i as f64 / 3.0 * PI;
            let at = |e: f64, side: f64| [side * s * e.sin() * a.sin(), c - s * e.cos(), side * s * e.sin() * a.cos()];
            for side in [-1.0, 1.0] { for k in 0..4 { let e = |k: usize| PI * lerp(0.36, 1.0, k as f64 / 4.0); b.add_strut(at(e(k), side), at(e(k + 1), side), 0.10, CREAM, mat::PAINT); } }
        }
        let (r, h) = (s * (0.26 + 0.08 * luck[1]), s * 0.34);
        lathe(b, (-s * 0.28, 0.0), &[(y, r), (y + h * 0.35, r)], 10, NONE, CREAM, mat::PAINT);
        lathe(b, (-s * 0.28, 0.0), &[(y + h * 0.35, r * 0.97), (y + h * 0.8, r * 0.97)], 10, NONE, light, mat::GLOW);
        lathe(b, (-s * 0.28, 0.0), &[(y + h * 0.8, r), (y + h, r * 1.25), (y + h * 1.7, 0.05)], 10, NONE, if luck[2] < 0.5 { VERMILION } else { SLATE }, mat::PAINT);
        let t = s * (0.55 + 0.25 * luck[2]);
        lathe(b, (s * 0.34, s * 0.12), &[(y, t * 0.05), (y + t * 0.3, t * 0.04), (y + t * 0.32, t * 0.22), (y + t * 0.6, t * 0.30), (y + t, 0.05)], 8, NONE, [0.09, 0.24, 0.07], mat::ROCK);
    });
}

/// Round limb from `p` to `q` with `n` sides.
fn limb(b: &mut LmBuilder, p: P, q: P, r0: f64, r1: f64, n: usize, col: Rgb, m: f32) {
    let n = if crate::habitat_shapes::plain() || r0 < 1.2 { n } else { n.max(10) };
    let v = |a: P| DVec3::new(a[0], a[1], a[2]);
    let d = v(q).sub(v(p)).normalize();
    let u = if d.y.abs() < 0.9 { DVec3::Y } else { DVec3::X }.cross(d).normalize();
    let w = d.cross(u);
    let at = |c: P, r: f64, i: usize| {
        let a = (i % n) as f64 * TAU / n as f64;
        let o = u.scale(r * a.cos()).add(w.scale(r * a.sin()));
        [c[0] + o.x, c[1] + o.y, c[2] + o.z]
    };
    let mid = [(p[0] + q[0]) * 0.5, (p[1] + q[1]) * 0.5, (p[2] + q[2]) * 0.5];
    for i in 0..n {
        face(b, [at(p, r0, i), at(p, r0, i + 1), at(q, r1, i + 1), at(q, r1, i)], mid, col, m, false);
    }
}

/// Body of revolution about the upright axis through `c`: `(radius, y)` with the outside on the right hand, so walls run
/// upwards and floors inwards.
fn turned(b: &mut LmBuilder, c: P, line: &[(f64, f64)], n: usize, both: bool, look: impl Fn(usize, usize) -> Option<(Rgb, f32)>) {
    // Each side in several, so that round things look it
    let fine = if crate::habitat_shapes::plain() { 1 } else { (72 / n).clamp(1, 4) };
    let sides = n * fine;
    let at = |i: usize, (r, y): (f64, f64)| {
        let a = i as f64 * TAU / sides as f64;
        [c[0] + r * a.sin(), c[1] + y, c[2] + r * a.cos()]
    };
    for (k, w) in line.windows(2).enumerate() {
        let (dr, dy) = (w[1].0 - w[0].0, w[1].1 - w[0].1);
        let len = dr.hypot(dy).max(1e-9);
        let (nr, ny) = (dy / len, -dr / len);
        for i in 0..sides {
            let Some((col, m)) = look(k, i / fine) else { continue };
            let q = [at(i, w[0]), at(i + 1, w[0]), at(i + 1, w[1]), at(i, w[1])];
            let a = (i as f64 + 0.5) * TAU / sides as f64;
            let from: P = std::array::from_fn(|j| (q[0][j] + q[1][j] + q[2][j] + q[3][j]) * 0.25 - [nr * a.sin(), ny, nr * a.cos()][j]);
            face(b, q, from, col, m, both);
        }
    }
}

/// Hull with elliptic sections `(z, x, y, rx, ry)`.
fn loft(b: &mut LmBuilder, s: &[[f64; 5]], n: usize, look: impl Fn(usize, usize) -> (Rgb, f32)) {
    let fine = if crate::habitat_shapes::plain() { 1 } else { (36 / n).clamp(1, 3) };
    let at = |s: &[f64; 5], i: usize| {
        let a = (i as f64 / fine as f64 + 0.5) * TAU / n as f64;
        [s[1] + s[3] * a.sin(), s[2] - s[4] * a.cos(), s[0]]
    };
    for (k, w) in s.windows(2).enumerate() {
        let c = [(w[0][1] + w[1][1]) * 0.5, (w[0][2] + w[1][2]) * 0.5, (w[0][0] + w[1][0]) * 0.5];
        for i in 0..n * fine {
            let (col, m) = look(k, i / fine);
            face(b, [at(&w[0], i), at(&w[0], i + 1), at(&w[1], i + 1), at(&w[1], i)], c, col, m, false);
        }
    }
}

/// Buoy of the fairway, 14 m tall: float with a rubber belt, cage with its lantern, reflector, and the mark of its side
/// on top. A cone to starboard, a can to port.
fn buoy(b: &mut LmBuilder, x: f64, z: f64, cone: bool, paint: Rgb, light: Rgb) {
    let c = (x, z);
    let dark = [0.05, 0.05, 0.06];
    lathe(b, c, &[(-6.2, 0.02), (-6.1, 0.7), (-3.6, 1.2), (-2.6, 2.6), (-1.7, 3.5), (-1.5, 3.55)], 18, NONE, SLATE, mat::PAINT);
    lathe(b, c, &[(-1.5, 3.55), (-1.4, 3.85), (-0.7, 3.85), (-0.6, 3.55)], 18, NONE, dark, mat::PAINT);
    lathe(b, c, &[(-0.6, 3.55), (0.2, 3.5), (0.7, 3.1), (0.8, 2.6), (0.8, 0.02)], 18, NONE, paint, mat::PAINT);
    for k in 0..4 {
        let (s, co) = ((k as f64 + 0.5) * TAU / 4.0).sin_cos();
        let (sn, cn) = ((k as f64 + 1.5) * TAU / 4.0).sin_cos();
        let at = |s: f64, c: f64, y: f64| { let q = lerp(2.3, 1.15, (y - 0.8) / 5.2); [x + s * q, y, z + c * q] };
        b.add_strut(at(s, co, 0.8), at(s, co, 6.0), 0.13, paint, mat::PAINT);
        for (y0, y1) in [(1.2, 3.4), (3.4, 5.8)] {
            b.add_strut(at(s, co, y0), at(sn, cn, y1), 0.055, paint, mat::PAINT);
            b.add_strut(at(s, co, y1), at(sn, cn, y1), 0.07, paint, mat::PAINT);
        }
        // Lifting eyes, and solar panels leaning on the cage
        let (se, ce) = (k as f64 * TAU / 4.0).sin_cos();
        b.add_strut([x + se * 2.9, 0.8, z + ce * 2.9], [x + se * 2.9, 1.3, z + ce * 2.9], 0.14, SLATE, mat::PAINT);
        let p = |u: f64, q: f64, y: f64| [x + se * q + ce * u, y, z + ce * q - se * u];
        face(b, [p(-0.75, 1.95, 1.7), p(0.75, 1.95, 1.7), p(0.62, 1.42, 3.2), p(-0.62, 1.42, 3.2)], [x, 2.4, z], [0.05, 0.08, 0.20], mat::SOLAR, true);
    }
    lathe(b, c, &[(5.95, 0.02), (5.95, 1.5), (6.15, 1.5), (6.15, 0.75)], 12, NONE, SLATE, mat::PAINT);
    lathe(b, c, &[(6.15, 0.72), (6.45, 0.95), (7.65, 0.95), (7.95, 0.72)], 12, NONE, light, mat::GLOW);
    for y in [6.75, 7.3] { lathe(b, c, &[(y - 0.05, 0.97), (y - 0.05, 1.05), (y + 0.05, 1.05), (y + 0.05, 0.97)], 12, NONE, SLATE, mat::PAINT); }
    lathe(b, c, &[(7.95, 0.95), (8.1, 1.05), (8.45, 0.35), (8.5, 0.09), (9.4, 0.09)], 12, NONE, paint, mat::PAINT);
    if cone {
        lathe(b, c, &[(9.4, 0.02), (9.4, 0.85), (11.0, 0.03)], 12, NONE, paint, mat::PAINT);
    } else {
        lathe(b, c, &[(9.4, 0.02), (9.4, 0.7), (10.7, 0.7), (10.7, 0.02)], 12, NONE, paint, mat::PAINT);
    }
}

fn lamp(b: &mut LmBuilder, p: P, r: f64, col: Rgb) {
    if r >= 0.6 && !crate::habitat_shapes::plain() {
        // Drum of glass between two caps
        let (n, y) = (if r > 2.0 { 16 } else { 10 }, p[1]);
        lathe(b, (p[0], p[2]), &[(y - r * 0.95, r * 0.55), (y - r * 0.6, r * 0.92), (y + r * 0.6, r * 0.92), (y + r * 0.95, r * 0.55)], n, NONE, col, mat::GLOW);
        lathe(b, (p[0], p[2]), &[(y - r * 1.25, 0.02), (y - r * 1.2, r * 0.45), (y - r * 0.9, r * 0.66)], n, NONE, SLATE, mat::PAINT);
        lathe(b, (p[0], p[2]), &[(y + r * 0.82, r * 0.80), (y + r * 0.95, r * 0.86), (y + r * 1.25, r * 0.3), (y + r * 1.45, 0.02)], n, NONE, SLATE, mat::PAINT);
        return;
    }
    b.add_box(p[0] - r, p[0] + r, p[1] - r, p[1] + r, p[2] - r, p[2] + r, col, mat::GLOW);
}

/// Lamp post on the quay, `h` tall.
fn post(b: &mut LmBuilder, x: f64, z: f64, h: f64) {
    let k = h / 5.0;
    lathe(b, (x, z), &[(0.0, 0.26 * k), (0.12 * k, 0.25 * k), (0.2 * k, 0.15 * k), (0.8 * k, 0.11 * k), (0.86 * k, 0.07 * k), (h - 0.1, 0.05 * k), (h, 0.2 * k)], 12, NONE, SLATE, mat::PAINT);
    lathe(b, (x, z), &[(h, 0.15 * k), (h + 0.5 * k, 0.24 * k)], 12, NONE, WARM, mat::GLOW);
    lathe(b, (x, z), &[(h + 0.5 * k, 0.24 * k), (h + 0.52 * k, 0.31 * k), (h + 0.66 * k, 0.12 * k), (h + 0.78 * k, 0.02)], 12, NONE, SLATE, mat::PAINT);
}

fn beacon(b: &mut LmBuilder, p: P, r: f64) {
    if !crate::habitat_shapes::plain() {
        let y = p[1];
        return lathe(b, (p[0], p[2]), &[(y - r, r * 0.8), (y - r * 0.2, r), (y + r * 0.5, r * 0.8), (y + r, 0.02)], 12, NONE, RED, mat::BEACON);
    }
    b.add_box(p[0] - r, p[0] + r, p[1] - r, p[1] + r, p[2] - r, p[2] + r, RED, mat::BEACON);
}

/// House with a pitched roof standing at `(x, z)`, its ridge along `x` or `z`.
#[allow(clippy::too_many_arguments)]
fn cottage(b: &mut LmBuilder, x: f64, y: f64, z: f64, hx: f64, hz: f64, h: f64, along_z: bool, wall: Rgb, tiles: Rgb, m: f32) {
    let mut t = LmBuilder { verts: b.verts, indices: b.indices, lights: b.lights, origin: b.origin.add(b.right.scale(x)).add(b.up.scale(y)).add(b.fwd.scale(z)), right: b.right, up: b.up, fwd: b.fwd };
    tower(&mut t, hx, hz, 0.0, h, wall, m);
    let (ex, ez) = (hx + 0.6, hz + 0.6);
    let rise = 0.75 * if along_z { hx } else { hz };
    let c = [[-ex, h, -ez], [ex, h, -ez], [ex, h, ez], [-ex, h, ez]];
    let (p, q) = if along_z { ([0.0, h + rise, -ez], [0.0, h + rise, ez]) } else { ([-ex, h + rise, 0.0], [ex, h + rise, 0.0]) };
    let from = [0.0, h - 1.0, 0.0];
    let sides = if along_z { [[c[0], c[3], q, p], [c[1], c[2], q, p]] } else { [[c[0], c[1], q, p], [c[3], c[2], q, p]] };
    for s in sides {
        face(&mut t, s, from, tiles, mat::PAINT, false);
    }
    let gables = if along_z { [[c[0], c[1], p, p], [c[2], c[3], q, q]] } else { [[c[0], c[3], p, p], [c[1], c[2], q, q]] };
    for s in gables {
        face(&mut t, s, from, wall, mat::PAINT, false);
    }
}

fn tree(b: &mut LmBuilder, x: f64, y: f64, z: f64, k: f64, fir: bool) {
    if !crate::habitat_shapes::plain() {
        return crate::habitat_shapes::tree(b, x, y, z, if fir { 7.0 } else { 5.6 } * k, 2.1 * k, fir, false, LEAF.map(|c| c * 1.35), mat::PAINT);
    }
    b.add_frustum(x, z, y, y + 2.0 * k, 0.35 * k, 0.28 * k, 4, WOOD, mat::PAINT, false);
    if fir {
        b.add_frustum(x, z, y + 1.4 * k, y + 7.0 * k, 2.0 * k, 0.05, 6, LEAF, mat::PAINT, false);
    } else {
        b.add_frustum(x, z, y + 1.7 * k, y + 3.4 * k, 1.1 * k, 2.3 * k, 6, LEAF, mat::PAINT, false);
        b.add_frustum(x, z, y + 3.4 * k, y + 5.4 * k, 2.3 * k, 0.9 * k, 6, LEAF.map(|c| c * 1.3), mat::PAINT, true);
    }
}

/// Small spaceship built like a boat, bow along local `+fwd`; `kind` in `0..1`.
fn moored_boat(b: &mut LmBuilder, k: f64, hull: Rgb, trim: Rgb, kind: f64) {
    let s = |z: f64, y: f64, rx: f64, ry: f64| [z * k, 0.0, y * k, rx * k, ry * k];
    let long = if kind < 0.5 { 1.0 } else { 1.3 };
    let body = [s(-8.0 * long, 3.4, 0.4, 0.5), s(-6.5 * long, 3.0, 2.1, 1.5), s(-1.0, 2.7, 2.7, 1.9), s(4.0 * long, 2.9, 2.1, 1.7), s(7.6 * long, 3.8, 0.3, 0.4)];
    loft(b, &body, 8, |_, i| if (2..6).contains(&i) { (hull, mat::PAINT) } else { (trim, mat::PAINT) });
    // Wheelhouse with windows all round, a mast with its lamp
    let mut bx = |x0: f64, x1: f64, y0: f64, y1: f64, z0: f64, z1: f64, c: Rgb, m: f32| b.add_box(x0 * k, x1 * k, y0 * k, y1 * k, z0 * k, z1 * k, c, m);
    let z = if kind < 0.5 { -1.5 } else { -5.0 };
    bx(-1.3, 1.3, 4.0, 5.0, z - 1.8, z + 1.8, CREAM, mat::PAINT);
    bx(-1.2, 1.2, 5.0, 5.7, z - 1.7, z + 1.7, [0.55, 0.42, 0.24], mat::GLOW);
    bx(-1.5, 1.5, 5.7, 5.95, z - 2.0, z + 2.0, trim, mat::PAINT);
    bx(-0.12, 0.12, 5.9, 9.0, z - 0.12, z + 0.12, WOOD, mat::PAINT);
    bx(-0.3, 0.3, 9.0, 9.6, z - 0.3, z + 0.3, WARM, mat::GLOW);
    for x in [-2.6f64, 2.6] {
        bx(x - 0.5, x + 0.5, 2.2, 3.2, -6.8, -3.2, SLATE, mat::PAINT);
        bx(x - 0.35, x + 0.35, 2.35, 3.05, -6.95, -6.8, [0.6, 0.85, 1.0], mat::GLOW);
        bx(x * 0.7 - 0.2, x * 0.7 + 0.2, 0.0, 1.6, -3.5, 3.5, SLATE, mat::PAINT);
    }
    if kind > 0.5 {
        for i in 0..3 {
            let z = -1.2 + 2.6 * i as f64;
            bx(-1.2, 1.2, 4.2, 5.8, z, z + 2.2, [VERMILION, MUSTARD, COPPER][i], mat::PAINT);
        }
    }
}

impl Structure {
    pub(crate) fn build_station(&self, g: &mut StructureGeo) {
        let r = Rng(self.seed);
        let terminal = self.kind == StructureKind::Terminal;
        let (hull, trim) = if terminal { (CREAM, INDIGO) } else { PAINTS[(r.at(1, 1) * 6.0) as usize % 6] };
        self.quay(g, r, hull, trim, if terminal { 240.0 } else { 80.0 });
        // What reaches out from the quay starts at this distance
        let inr = 70.0;
        match self.form {
            Form::Terminal => self.crescent(g, r, hull, trim),
            Form::Jellyfish => self.jellyfish(g, r, trim),
            Form::Nautilus => self.nautilus(g, r, trim),
            Form::Lighthouse => self.lighthouse(g, r, trim),
            Form::Sailer => self.sailer(g, r, hull, trim),
            Form::Coral => self.coral(g, r),
            Form::Isle => self.isle(g, r, trim),
            Form::Wheel => self.wheel(g, r, hull, inr),
            Form::Cylinders => self.cylinders(g, r, hull, inr),
            Form::Asteroid if crate::habitat_shapes::plain() => self.asteroid(g, r, 106.0),
            Form::Asteroid => crate::rock_station::build(&mut self.at(g, &mut Vec::new(), DVec3::ZERO, 0.0), self.seed, self.bay_half_len, hull, self.neon),
            Form::Yard => self.yard(g, r, hull, inr),
            Form::Petals => self.petals(g, r, hull, inr),
            _ => unreachable!("not a station"),
        }
    }

    /// The runway and all that lies along it, with piers sticking out at both ends.
    fn quay(&self, g: &mut StructureGeo, r: Rng, hull: Rgb, trim: Rgb, apron: f64) {
        let (w, l) = (BAY_HALF_W, self.bay_half_len);
        let end = l + apron;
        let terminal = self.kind == StructureKind::Terminal;
        let tongue = (r.at(1, 7) * 8.0) as u8;
        let white = [0.78, 0.78, 0.74];
        let mut lights = Vec::new();
        let mut berths: Vec<(f64, f64, f64)> = Vec::new();
        let mut houses: Vec<(f64, f64, f64, f64, Facility, f64, Rgb)> = Vec::new();
        let mut benches: Vec<(f64, f64)> = Vec::new();
        {
            let mut b = self.at(g, &mut lights, DVec3::ZERO, 0.0);
            // Planks, runway, and a canal on either side of it
            b.add_box(-w, w, -7.0, 0.0, -end, end, WOOD, mat::INTERIOR);
            b.add_box(-17.0, 17.0, 0.0, 0.05, -end + 1.0, end - 1.0, [0.12, 0.13, 0.15], mat::INTERIOR);
            for s in [-1.0f64, 1.0] {
                let (x0, x1) = (s * 18.6, s * 22.6);
                b.add_box(x0.min(x1), x0.max(x1), 0.0, 0.06, -l, l, WATER, mat::INTERIOR);
                let (x0, x1) = (s * w, s * (w + 1.6));
                b.add_box(x0.min(x1), x0.max(x1), 0.0, SPRING, -l, l, hull, mat::INTERIOR);
                b.add_box(s * (w + 1.0) - 1.3, s * (w + 1.0) + 1.3, SPRING - 1.0, SPRING + 1.0, -l, l, trim, mat::PAINT);
            }
            let m = (end / 12.0) as i32;
            for i in -m..=m {
                let z = i as f64 * 12.0;
                for x in [-17.8, 17.8] {
                    b.add_box(x - 0.25, x + 0.25, 0.0, 0.3, z - 0.25, z + 0.25, WARM, mat::GLOW);
                }
                if i % 2 == 0 {
                    b.add_box(-0.4, 0.4, 0.05, 0.08, z - 3.5, z + 3.5, white, mat::INTERIOR);
                }
            }

            // Roof: ribs, panes and lanterns
            let bays = (2.0 * l / 20.0).round() as i32;
            let step = 2.0 * l / bays as f64;
            let fine = if crate::habitat_shapes::plain() { 1usize } else { 2 };
            let n = 12 * fine;
            let lantern = self.neon;
            for i in 0..=bays {
                let z = -l + step * i as f64;
                let big = i % 4 == 0 || i == bays;
                let hw = if big { 1.3 } else { 0.6 };
                for s in [-1.0, 1.0] {
                    b.add_box(s * (w - 0.6) - hw, s * (w - 0.6) + hw, 0.0, SPRING, z - hw, z + hw, trim, mat::PAINT);
                }
                for k in 0..n {
                    let (p, q) = (arch(k as f64 / n as f64), arch((k + 1) as f64 / n as f64));
                    let k = k / fine;
                    b.add_strut([p.0, p.1, z], [q.0, q.1, z], hw, if big { trim } else { CREAM }, mat::PAINT);
                    if i < bays {
                        // Clear glass, with a few coloured panes near the walls
                        let tint = if (k < 3 || k > 8) && r.at(30 + i, k as i32) < 0.35 { [VERMILION, MUSTARD, COPPER, INDIGO][(r.at(31 + i, k as i32) * 4.0) as usize % 4].map(|c| c * 1.6) } else { [0.55, 0.72, 0.78] };
                        face(&mut b, [[p.0, p.1, z], [q.0, q.1, z], [q.0, q.1, z + step], [p.0, p.1, z + step]], [0.0, 10.0, z], tint, mat::GLASS_PLAIN, true);
                    }
                }
                if i % 2 == 1 {
                    for x in [-24.0f64, 0.0, 24.0] {
                        let top = SPRING + RISE * (1.0 - (x / w).powi(2)).sqrt();
                        let y = top - 12.0 - 3.0 * r.at(40 + i, x as i32);
                        b.add_strut([x, y, z], [x, top, z], 0.08, SLATE, mat::PAINT);
                        for (y0, y1, r0, r1, c) in [(-2.4, -1.4, 0.9, 1.7, lantern), (-1.4, 0.8, 1.7, 1.7, lantern), (0.8, 1.6, 1.7, 0.7, lantern), (1.6, 2.0, 0.8, 0.8, trim)] {
                            b.add_frustum(x, z, y + y0, y + y1, r0, r1, if crate::habitat_shapes::plain() { 6 } else { 14 }, c, if c == trim { mat::PAINT } else { mat::GLOW }, false);
                        }
                    }
                }
            }
            for k in [3, 6, 9] {
                let p = arch(k as f64 / 12.0);
                b.add_strut([p.0, p.1, -l], [p.0, p.1, l], 0.7, trim, mat::PAINT);
            }

            // The town along the walls: narrow fronts and small gardens
            for s in [-1.0f64, 1.0] {
                let out = b.right.scale(-s);
                let mut z = -l + 6.0;
                let mut i = 0;
                while z < l - 14.0 {
                    let key = 200 + i * 2 + (s > 0.0) as i32;
                    let q = |j: i32| r.at(key, j);
                    let hz = 4.5 + 2.4 * q(0);
                    let zc = z + hz;
                    z += 2.0 * hz + 0.4;
                    i += 1;
                    if q(1) < 0.2 {
                        if crate::habitat_shapes::plain() {
                            b.add_box(s * 56.0 - 4.0, s * 56.0 + 4.0, 0.0, 0.9, zc - hz + 0.6, zc + hz - 0.6, SLATE, mat::PAINT);
                        } else {
                            crate::habitat_shapes::bed(&mut b, (s * 56.0 - 4.0, s * 56.0 + 4.0), 0.9, (zc - hz + 0.6, zc + hz - 0.6), SLATE, LEAF.map(|c| c * 1.3), mat::PAINT);
                        }
                        for t in [-0.5, 0.5] {
                            tree(&mut b, s * (56.0 + 1.4 * q(3)), 0.8, zc + t * hz, 0.9 + 0.5 * q(4), q(5) < 0.4);
                        }
                        benches.push((s, zc));
                        continue;
                    }
                    let storeys = 2 + (q(6) * 2.4) as i32;
                    let h = 3.4 * storeys as f64;
                    let wall = FRONTS[(q(7) * 7.0) as usize % 7];
                    let tiles = [VERMILION, SLATE, COPPER, [0.44, 0.22, 0.14]][(q(8) * 4.0) as usize % 4];
                    cottage(&mut b, s * (HOUSE_X + 5.0), SHELL_H, zc, 5.0, hz, h - SHELL_H, q(9) < 0.5, wall, tiles, mat::INTERIOR);
                    houses.push((s, zc, hz, h, trade(q(11)), q(12), wall));
                    let x = s * (HOUSE_X - 0.08);
                    let mut pane = |z0: f64, z1: f64, y0: f64, y1: f64, c: Rgb, m: f32| {
                        let v = [b.pt(x, y0, z0), b.pt(x, y0, z1), b.pt(x, y1, z1), b.pt(x, y1, z0)];
                        b.push_quad(v[0], v[1], v[2], v[3], out, c, m);
                    };
                    for f in 1..storeys {
                        for t in [-0.66, 0.0, 0.66] {
                            let c = zc + t * hz;
                            let on = r.at(260 + i * 4 + f, (t * 3.0) as i32 + 3 * s as i32) < 0.7;
                            let y = 3.4 * f as f64 + 1.0;
                            pane(c - 0.75, c + 0.75, y, y + 1.6, if on { [1.0, 0.72, 0.42] } else { [0.05, 0.08, 0.10] }, if on { mat::GLOW } else { mat::PAINT });
                        }
                    }
                }
            }
            for i in 0..(l / 20.0) as i32 {
                let z = -l + 40.0 * i as f64 + 20.0;
                berths.extend([-1.0, 1.0].map(|s| (s * 35.0, z, r.at(500 + i, s as i32))));
            }

            // Gates at both ends, and what leads there
            for s in [-1.0f64, 1.0] {
                let z = s * l;
                for k in 0..24 {
                    let (p, q) = (arch(k as f64 / 24.0), arch((k + 1) as f64 / 24.0));
                    b.add_strut([p.0 * 1.04, p.1 * 1.02, z], [q.0 * 1.04, q.1 * 1.02, z], 2.6, if k / 3 % 2 == 0 { trim } else { CREAM }, mat::PAINT);
                    lamp(&mut b, [p.0 * 1.04, p.1 * 1.02, z + s * 3.0], 0.7, WARM);
                }
                let name = Sign::new(Facility::Market, Place::Screen, tongue, true, [r.at(3, 1) * 0.6, 0.0, r.at(3, 2)]);
                let (id, _) = name.code(true);
                // Gold letters on a painted board
                let look = Sign { form: crate::signs::Form::Bulbs, ..name }.code(true).1;
                let half = 4.5 * name.chars();
                // In front of the rock, above its gate
                let (y, zb) = if self.form == Form::Asteroid && !crate::habitat_shapes::plain() { (87.0, z + s * 16.0) } else { (73.0, z) };
                if y > 80.0 {
                    for x in [-0.7, 0.7] {
                        b.add_strut([x * half, y - 6.0, z + s * 12.0], [x * half, y + 8.0, zb], 0.8, SLATE, mat::PAINT);
                        b.add_strut([x * half, y + 8.0, zb - s * 1.0], [x * half, y + 10.0, z - s * 6.0], 0.5, SLATE, mat::PAINT);
                    }
                }
                b.add_box(-half - 1.0, half + 1.0, y, y + 11.0, zb - 0.6, zb + 0.6, trim, mat::PAINT);
                b.add_panel(0.0, zb + s * 0.8, y + 1.0, y + 10.0, b.fwd.scale(s), half, id, look);
                // Harbour lights: green to port, red to starboard for those who come in
                for x in [-1.0f64, 1.0] {
                    let c = if x * s < 0.0 { RED } else { GREEN };
                    let (cx, cz) = (x * (w + 7.0), z - s * 4.0);
                    let sides = if crate::habitat_shapes::plain() { 8 } else { 24 };
                    b.add_frustum(cx, cz, -7.0, 9.0, 4.2, 3.4, sides, CREAM, mat::PAINT, false);
                    b.add_frustum(cx, cz, 9.0, 18.0, 3.4, 2.8, sides, if c == RED { VERMILION } else { COPPER }, mat::PAINT, false);
                    b.add_frustum(cx, cz, 18.0, 27.0, 2.8, 2.4, sides, CREAM, mat::PAINT, true);
                    b.add_frustum(cx, cz, 27.0, 31.0, 1.9, 1.9, sides, c, mat::GLOW, false);
                    b.add_frustum(cx, cz, 31.0, 34.0, 2.9, 0.1, sides, SLATE, mat::PAINT, false);
                    // Buoys on the way in
                    for k in 1..=5 {
                        let zb = s * (end + 20.0 + 105.0 * k as f64);
                        if !crate::habitat_shapes::plain() {
                            // Not on the island itself
                            if self.form == Form::Isle && zb.abs() < 540.0 {
                                continue;
                            }
                            buoy(&mut b, x * 58.0, zb, c == RED, if c == RED { VERMILION } else { COPPER }, c);
                            continue;
                        }
                        b.add_frustum(x * 58.0, zb, -5.0, -1.0, 0.8, 3.6, 8, SLATE, mat::PAINT, true);
                        b.add_frustum(x * 58.0, zb, -1.0, 6.0, 2.4, 0.9, 8, if c == RED { VERMILION } else { COPPER }, mat::PAINT, true);
                        lamp(&mut b, [x * 58.0, 7.2, zb], 1.1, c);
                    }
                }
                // Piers on piles, with lamp posts and bollards
                b.add_box(-w, w, -1.2, 0.35, s * end - 0.8, s * end + 0.8, trim, mat::PAINT);
                for k in 0..=(apron / 20.0) as i32 {
                    let z = s * (end - 4.0 - 20.0 * k as f64);
                    for x in [-w + 1.5, w - 1.5] {
                        b.add_strut([x, -20.0 - 8.0 * r.at(60 + k, x as i32), z], [x, -7.0, z], 1.1, WOOD, mat::PAINT);
                        let old = crate::habitat_shapes::plain();
                        if !terminal && !old {
                            post(&mut b, x, z, 5.0);
                        } else if !terminal {
                            b.add_box(x - 0.15, x + 0.15, 0.0, 5.0, z - 0.15, z + 0.15, SLATE, mat::PAINT);
                            lamp(&mut b, [x, 5.4, z], 0.5, WARM);
                        }
                        if old {
                            b.add_box(x * 0.93 - 0.5, x * 0.93 + 0.5, 0.0, 1.0, z + 8.0, z + 9.0, SLATE, mat::PAINT);
                        } else {
                            // Bollard
                            lathe(&mut b, (x * 0.93, z + 8.5), &[(0.0, 0.46), (0.07, 0.45), (0.1, 0.24), (0.55, 0.21), (0.68, 0.38), (0.82, 0.38), (0.9, 0.24), (0.92, 0.02)], 16, NONE, SLATE, mat::PAINT);
                        }
                    }
                }
                if terminal {
                    let (z0, z1) = if s > 0.0 { (l + 14.0, end) } else { (-end, -l - 14.0) };
                    for x in [-1.0f64, 1.0] {
                        let (x0, x1) = if x > 0.0 { (w, 170.0) } else { (-170.0, -w) };
                        b.add_box(x0, x1, -7.0, 0.0, z0, z1, WOOD, mat::INTERIOR);
                        b.add_box(x * 170.0 - 0.6, x * 170.0 + 0.6, -1.2, 0.35, z0, z1, trim, mat::PAINT);
                        for k in 0..4 {
                            let z = lerp(z0, z1, (k as f64 + 0.1) / 3.2);
                            for x in [x * 74.0, x * 166.0] {
                                if crate::habitat_shapes::plain() {
                                    b.add_box(x - 0.2, x + 0.2, 0.0, 9.0, z - 0.2, z + 0.2, SLATE, mat::PAINT);
                                    lamp(&mut b, [x, 9.6, z], 0.8, WARM);
                                } else {
                                    post(&mut b, x, z, 9.0);
                                }
                            }
                            b.add_strut([x * 164.0, -34.0, z], [x * 164.0, -7.0, z], 1.6, WOOD, mat::PAINT);
                        }
                        berths.extend((0..3).map(|k| (x * 118.0, s * (l + 60.0 + 66.0 * k as f64), r.at(600 + k, (s * 2.0 + x) as i32))));
                    }
                }
            }

            // The ship it all stands on
            if self.form != Form::Isle {
                let depth = |t: f64| 50.0 * (1.0 - t.abs().powi(3) * 0.72);
                let at = |k: usize, i: usize| {
                    let t = k as f64 / 12.0 * 2.0 - 1.0;
                    let a = PI * i as f64 / 12.0;
                    [(w + 2.0) * a.cos(), -5.0 - depth(t) * a.sin().powf(0.8), t * (l + 2.0)]
                };
                for k in 0..12 {
                    let c = [0.0, 0.0, at(k, 0)[2]];
                    for i in 0..12 {
                        // Red below the water line
                        let (col, m) = match i { 0 | 11 => (trim, mat::PAINT), 1 | 2 | 9 | 10 => (hull, mat::HULL), _ => (VERMILION.map(|c| c * 0.75), mat::PAINT) };
                        face(&mut b, [at(k, i), at(k, i + 1), at(k + 1, i + 1), at(k + 1, i)], c, col, m, false);
                    }
                }
                for k in [0, 12] {
                    for i in 0..12 {
                        let p = at(k, i);
                        face(&mut b, [p, at(k, i + 1), [0.0, -5.0, p[2]], [0.0, -5.0, p[2]]], [0.0, -5.0, 0.0], hull, mat::PAINT, false);
                    }
                }
                b.add_box(-2.0, 2.0, -66.0, -50.0, -l * 0.7, l * 0.7, trim, mat::PAINT);
            }
            for &(x, z, _) in &berths {
                for (a, c) in [(12.0, 0.45)] {
                    for s in [-1.0, 1.0] {
                        b.add_box(x - a, x + a, 0.0, 0.07, z + s * a - c, z + s * a + c, white, mat::INTERIOR);
                        b.add_box(x + s * a - c, x + s * a + c, 0.0, 0.07, z - a, z + a, if s > 0.0 { MUSTARD } else { white }, mat::INTERIOR);
                    }
                }
            }
        }
        g.add_solid(0.0, 0.0, w, end, 0.0, -7.0, 0.0);
        for s in [-1.0, 1.0] {
            g.add_solid(s * (w + 1.5), 0.0, 1.5, l, 0.0, -7.0, SPRING + 14.0);
            if terminal {
                g.add_solid(0.0, s * (l + 0.5 * apron + 7.0), 170.0, 0.5 * apron - 7.0, 0.0, -7.0, 0.0);
            }
        }
        for k in 1..11 {
            let (p, q) = (arch(k as f64 / 12.0), arch((k + 1) as f64 / 12.0));
            g.add_solid((p.0 + q.0) * 0.5, 0.0, (q.0 - p.0).abs() * 0.5, l, 0.0, p.1.min(q.1), p.1.max(q.1) + 4.0);
        }
        for (s, z, hz, h, what, seed, wall) in houses {
            Plot::new(self, g, [s * (HOUSE_X + 5.0), 0.0, z], s * PI * 0.5).house(hz, 5.0, what, seed as f32, wall, mat::INTERIOR, tongue, false);
            g.add_solid(s * (HOUSE_X + 5.0), z, 5.0, hz, 0.0, SHELL_H, h);
        }
        for (s, z) in benches {
            Plot::new(self, g, [s * 50.7, 0.0, z], s * PI * 0.5).bench(0.0, 0.0, 4, 1.0, false);
        }
        self.promenade(g, l, terminal);
        for (i, &(x, z, q)) in berths.iter().enumerate() {
            if q < 0.55 {
                let (hull, trim) = PAINTS[(r.at(703, i as i32) * 6.0) as usize % 6];
                let yaw = if x > 0.0 { TAU * 0.25 } else { -TAU * 0.25 } + (r.at(700, i as i32) - 0.5) * 0.3;
                let k = 0.78 + 0.22 * r.at(701, i as i32);
                let mut b = self.at(g, &mut lights, DVec3::new(x, 0.0, z), yaw);
                moored_boat(&mut b, k, hull, trim, r.at(702, i as i32));
                g.add_solid(x, z, 3.0 * k, 9.0 * k, yaw, 0.0, 5.5 * k);
            } else if x.abs() < 60.0 {
                // Where no boat lies there is a market, or a place to sit and look at those that come in
                let s = x.signum();
                for (k, dz) in [-6.0, 0.0, 6.0].into_iter().enumerate() {
                    let n = |j: i32| r.at(710 + j, (i * 4 + k) as i32);
                    if q > 0.76 {
                        let mut lot = Plot::new(self, g, [s * 38.0, 0.0, z + dz], -s * PI * 0.5);
                        lot.stall([VERMILION, MUSTARD, COPPER, INDIGO][(n(0) * 4.0) as usize % 4], [[0.7, 0.4, 0.2], [0.3, 0.6, 0.3], [0.7, 0.65, 0.5]][(n(1) * 3.0) as usize % 3]);
                    } else {
                        Plot::new(self, g, [s * 30.0, 0.0, z + dz], s * PI * 0.5).bench(0.0, 0.0, 4, 1.0, false);
                    }
                }
            }
        }
    }

    /// Ways along the houses and across the runway, and the piers of the passenger ships at both ends.
    fn promenade(&self, g: &mut StructureGeo, l: f64, terminal: bool) {
        let n = ((2.0 * l + 60.0) / 10.0) as i32;
        for s in [-1.0, 1.0] {
            let way: Vec<P> = (0..=n).map(|i| [s * 48.0, 0.0, -l - 30.0 + (2.0 * l + 60.0) * i as f64 / n as f64]).collect();
            g.venue.street(&way, false);
        }
        for i in 1..(l / 20.0) as i32 {
            let z = -l + 40.0 * i as f64;
            let ends = [-1.0, 1.0].map(|s| g.venue.join([s * 48.0, 0.0, z], 2.0).unwrap());
            let mid: Vec<u32> = [-36.0, -25.5, 0.0, 25.5, 36.0].iter().map(|&x| g.venue.node([x, 0.0, z], false)).collect();
            g.venue.link(ends[0], mid[0]);
            g.venue.link(mid[4], ends[1]);
            mid.windows(2).for_each(|w| g.venue.link(w[0], w[1]));
            let mut lot = Plot::new(self, g, [0.0, 0.0, z], 0.0);
            for k in 0..8 {
                let x = -14.0 + 4.0 * k as f64;
                lot.part((x - 0.9, x + 0.9), (0.05, 0.075), (-1.8, 1.8), [0.80, 0.80, 0.76], mat::INTERIOR);
            }
            for s in [-1.0f64, 1.0] {
                let x = |a: f64, b: f64| if s < 0.0 { (-b, -a) } else { (a, b) };
                lot.part(x(18.2, 23.0), (0.0, 0.10), (-2.0, 2.0), WOOD, mat::INTERIOR);
                for z in [-2.0, 2.0] {
                    lot.part(x(18.2, 23.0), (0.9, 1.0), (z - 0.06, z + 0.06), WOOD, mat::PAINT);
                    lot.solid(x(18.2, 23.0), (0.0, 1.0), (z - 0.08, z + 0.08));
                    for u in [18.3, 20.6, 22.9] {
                        lot.part(x(u - 0.05, u + 0.05), (0.0, 0.95), (z - 0.05, z + 0.05), WOOD, mat::PAINT);
                    }
                }
                // Somebody always looks at the water, or has met a friend
                lot.perch(s * 24.6, 3.2, (-s, 0.0), Pose::Stand, false);
                lot.perch(s * 40.0, 3.0, (0.2, 1.0), Pose::Stand, false);
                lot.perch(s * 40.2, 4.1, (-0.2, -1.0), Pose::Stand, false);
            }
        }
        for s in [-1.0f64, 1.0] {
            let yaw = if s > 0.0 { 0.0 } else { PI };
            for x in [-1.0f64, 1.0] {
                // Shelter with benches, facing the ships
                let mut lot = Plot::new(self, g, [x * 35.0, 0.0, s * (l + 13.0)], yaw);
                for z in [0.0, 3.0] {
                    lot.bench(-3.6, z, 8, 1.0, true);
                    lot.bench(3.6, z, 8, 1.0, true);
                }
                for (u, v) in [(-7.6, -1.4), (7.6, -1.4), (-7.6, 4.6), (7.6, 4.6)] {
                    if crate::habitat_shapes::plain() {
                        lot.part((u - 0.12, u + 0.12), (0.0, 3.4), (v - 0.12, v + 0.12), SLATE, mat::PAINT);
                    } else {
                        lot.build(|b| {
                            for (y0, y1, r0, r1) in [(0.0, 0.14, 0.24, 0.22), (0.14, 3.0, 0.115, 0.10), (3.0, 3.4, 0.10, 0.26)] {
                                b.add_frustum(u, v, y0, y1, r0, r1, 14, SLATE, mat::PAINT, true);
                            }
                        });
                    }
                    lot.solid((u - 0.12, u + 0.12), (0.0, 3.4), (v - 0.12, v + 0.12));
                }
                for k in 0..8 {
                    let u = -8.0 + 2.0 * k as f64;
                    lot.part((u, u + 2.0), (3.4, 3.55), (-2.0, 5.2), if k % 2 == 0 { VERMILION } else { CREAM }, mat::PAINT);
                }
                lot.part((-7.4, 7.4), (3.25, 3.35), (1.4, 1.6), WARM, mat::GLOW);
                lot.part((-3.4, 3.4), (2.3, 3.2), (-1.5, -1.35), [0.03, 0.04, 0.06], mat::PAINT);
                for k in 0..2 {
                    let y = 2.85 - 0.35 * k as f64;
                    lot.part((-3.1, -1.9), (y, y + 0.17), (-1.35, -1.32), [1.0, 0.75, 0.25], mat::GLOW);
                    lot.part((-1.5, 1.4), (y, y + 0.17), (-1.35, -1.32), [0.95, 0.95, 0.90], mat::GLOW);
                    lot.part((2.0, 3.0), (y, y + 0.17), (-1.35, -1.32), [0.30, 1.0, 0.45], mat::GLOW);
                }
                // A ticket desk on the way there
                let u = x * s * 10.6;
                if crate::habitat_shapes::plain() {
                    lot.part((u - 0.7, u + 0.7), (0.0, 1.1), (-0.4, 0.4), WOOD, mat::PAINT);
                } else {
                    lot.build(|b| crate::habitat_shapes::desk(b, (u - 0.7, u + 0.7), (-0.4, 0.4), WOOD.map(|c| c * 1.3), WARM));
                }
                lot.solid((u - 0.7, u + 0.7), (0.0, 1.1), (-0.4, 0.4));
                lot.perch(u, -1.0, (0.0, 1.0), Pose::Serve, false);
                Plot::new(self, g, [0.0, 0.0, s * (l + 42.0)], yaw).berth(x * 38.0, 0.0);
                if terminal {
                    let k = g.venue.join([x * 48.0, 0.0, s * (l + 24.0)], 2.0).unwrap();
                    let ids = g.venue.street(&[[x * 50.0, 0.0, s * (l + 24.0)], [x * 66.0, 0.0, s * (l + 24.0)], [x * 66.0, 0.0, s * (l + 90.0)], [x * 66.0, 0.0, s * (l + 160.0)]], false);
                    g.venue.link(k, ids[0]);
                    for k in 0..2 {
                        Plot::new(self, g, [x * 88.0, 0.0, s * (l + 84.0 + 70.0 * k as f64)], yaw).berth(0.0, 0.0);
                    }
                }
            }
        }
    }

    /// A round piece of land with houses and trees around `c`; `keep` says where nothing may stand.
    fn hamlet(&self, b: &mut LmBuilder, r: Rng, c: P, rad: f64, n: i32, k: f64, keep: impl Fn(f64, f64) -> bool) -> Vec<[f64; 5]> {
        let mut built = Vec::new();
        let old = crate::habitat_shapes::plain();
        // Lanes both ways, the houses along them
        let (pitch, lane) = (44.0 * k, 2.1 * k);
        let near_lane = |u: f64| (u / pitch).round() * pitch;
        if !old {
            let m = (rad / pitch) as i32;
            for i in -m..=m {
                let u = i as f64 * pitch;
                let cells = (2.0 * rad / (11.0 * k)) as i32;
                for (along_z, y) in [(true, 0.12), (false, 0.17)] {
                    for j in 0..cells {
                        let (v0, v1) = (-rad + 11.0 * k * j as f64, -rad + 11.0 * k * (j + 1) as f64);
                        let far = u.hypot(v0.abs().max(v1.abs())) > rad * 0.955;
                        let at = |u: f64, v: f64| if along_z { (c[0] + u, c[2] + v) } else { (c[0] + v, c[2] + u) };
                        if far || [v0, v1].iter().any(|v| { let p = at(u, *v); keep(p.0, p.1) }) {
                            continue;
                        }
                        let q = [at(u - lane, v0), at(u + lane, v0), at(u + lane, v1), at(u - lane, v1)].map(|p| [p.0, c[1] + y, p.1]);
                        face(b, q, [c[0], c[1] - 1e4, c[2]], [0.36, 0.33, 0.29], mat::PAINT, false);
                        if along_z && j % 4 == 1 {
                            let p = at(u + lane + 0.8 * k, v0);
                            b.add_box(p.0 - 0.12 * k, p.0 + 0.12 * k, c[1], c[1] + 4.2 * k, p.1 - 0.12 * k, p.1 + 0.12 * k, SLATE, mat::PAINT);
                            lamp(b, [p.0, c[1] + 4.6 * k, p.1], 0.42 * k, WARM);
                        }
                    }
                }
            }
        }
        for i in 0..n * if old { 3 } else { 5 } {
            let q = |j: i32| r.at(900 + i, j);
            let (a, d) = (q(0) * TAU, rad * (0.10 + 0.86 * q(1).sqrt()));
            let (x, z) = (c[0] + d * a.sin(), c[2] + d * a.cos());
            let (hx, hz) = ((3.6 + 3.0 * q(2)) * k, (3.6 + 4.0 * q(3)) * k);
            let home = if old { i % 3 == 0 } else { i % 5 < 3 };
            let (x, z) = if old {
                (x, z)
            } else if home {
                let (ux, uz) = (x - c[0], z - c[2]);
                let row = near_lane(ux);
                if (uz - near_lane(uz)).abs() < lane + hz + 1.0 * k { continue }
                (c[0] + row + (lane + 1.6 * k + hx) * if ux < row { -1.0 } else { 1.0 }, z)
            } else {
                if [x - c[0], z - c[2]].iter().any(|u| (u - near_lane(*u)).abs() < lane + 1.8 * k) { continue }
                (x, z)
            };
            if (x - c[0]).hypot(z - c[2]) + hx.max(hz) > rad { continue }
            if keep(x, z) || built.iter().any(|b: &[f64; 5]| (b[0] - x).abs() < b[2] + hx + 1.5 * k && (b[1] - z).abs() < b[3] + hz + 1.5 * k) {
                continue;
            }
            if home {
                let h = k * (5.0 + 7.0 * q(4) + 26.0 * q(9).powi(6));
                let tiles = [VERMILION, SLATE, COPPER, [0.44, 0.22, 0.14]][(q(5) * 4.0) as usize % 4];
                cottage(b, x, c[1], z, hx, hz, h, q(6) < 0.5, FRONTS[(q(7) * 7.0) as usize % 7], tiles, mat::FACADE);
                built.push([x, z, hx, hz, h]);
            } else {
                tree(b, x, c[1], z, k * (1.1 + 0.9 * q(4)), q(8) < 0.5);
            }
        }
        built
    }

    /// A bell of tinted glass over a village, four glowing rings in its crown, lantern strings trailing far below.
    fn jellyfish(&self, g: &mut StructureGeo, r: Rng, trim: Rgb) {
        let mut lights = Vec::new();
        let mut b = self.at(g, &mut lights, DVec3::ZERO, 0.0);
        let rad = 390.0 + 120.0 * r.at(80, 0);
        let (y0, h) = (200.0, rad * (0.62 + 0.25 * r.at(80, 1)));
        let glass = [[0.95, 0.55, 0.75], [0.45, 0.75, 1.0], [0.55, 0.95, 0.85], [0.75, 0.62, 1.0]][(r.at(80, 2) * 4.0) as usize % 4];
        const N: usize = 48;
        let bell: Vec<(f64, f64)> = (0..=10).map(|k| {
            let a = k as f64 / 10.0 * PI * 0.5;
            (rad * a.cos().max(0.0).powf(0.72), y0 + h * a.sin())
        }).collect();
        turned(&mut b, [0.0; 3], &bell, N, true, |k, i| Some(if i % 6 == 0 && k < 9 { (CREAM, mat::PAINT) } else { (glass, mat::GLASS_PLAIN) }));
        let at = |i: usize, q: f64, y: f64| {
            let a = i as f64 * TAU / N as f64;
            [q * a.sin(), y, q * a.cos()]
        };
        // Scalloped hem
        for i in 0..N {
            let hem = |i: usize| y0 - 26.0 * ((i % 6) as f64 / 6.0 * PI).sin();
            face(&mut b, [at(i, rad, y0), at(i + 1, rad, y0), at(i + 1, rad * 1.01, hem(i + 1)), at(i, rad * 1.01, hem(i))], [0.0, y0, 0.0], trim, mat::PAINT, true);
            b.add_strut(at(i, rad * 1.01, hem(i)), at(i + 1, rad * 1.01, hem(i + 1)), 1.6, glass, mat::GLOW);
        }
        // The village on its dish
        let dish = rad * 0.60;
        let floor = y0 + 26.0;
        turned(&mut b, [0.0; 3], &[(12.0, floor - 62.0), (dish * 0.55, floor - 46.0), (dish, floor - 8.0), (dish + 3.0, floor + 1.5)], 24, false, |k, _| Some((if k == 2 { trim } else { CREAM }, mat::HULL)));
        turned(&mut b, [0.0; 3], &[(dish + 3.0, floor), (dish * 0.4, floor), (0.0, floor)], 24, false, |k, _| Some((if k == 0 { LEAF } else { SAND }, mat::ROCK)));
        self.hamlet(&mut b, r, [0.0, floor, 0.0], dish, 60, 1.7, |_, _| false);
        for i in 0..4 {
            // Where a moon jelly carries its four leaves
            let a = (i as f64 + 0.5) * TAU / 4.0;
            let c = [rad * 0.27 * a.sin(), y0 + h * 0.66, rad * 0.27 * a.cos()];
            let ring = |n: f64| {
                move |k: usize| {
                    let t = a + (k as f64 / n - 0.5) * TAU * 0.86;
                    [c[0] + rad * 0.17 * t.sin(), c[1], c[2] + rad * 0.17 * t.cos()]
                }
            };
            let glow = glass.map(|c| 0.3 + 0.7 * c);
            if crate::habitat_shapes::plain() {
                for k in 0..14 { limb(&mut b, ring(14.0)(k), ring(14.0)(k + 1), 7.0, 7.0, 5, glow, mat::GLOW); }
            } else {
                let line: Vec<P> = (0..=32).map(ring(32.0)).collect();
                vine(&mut b, &line, |k| 7.5 * (1.0 - ((k as f64 / 16.0 - 1.0).abs()).powi(6)).max(0.02).sqrt(), 12, |_| glow, mat::GLOW);
            }
            // Arms down to the quay
            {
                let p = |s: usize| {
                    let t = s as f64 / 24.0;
                    let sway = 14.0 * (t * 9.0 + i as f64).sin() * (t * PI).sin();
                    [lerp(48.0, dish * 0.4, t) * a.sin().signum() + sway, lerp(42.0, floor - 44.0, t), lerp(self.bay_half_len * 0.45, dish * 0.4, t) * a.cos().signum() - sway]
                };
                let line: Vec<P> = (0..=24).map(p).collect();
                vine(&mut b, &line, |s| 9.5 + 4.0 * (s as f64 * 0.27).sin().abs(), 6, |_| CREAM, mat::PAINT);
            }
        }
        // Tentacles
        for i in 0..32 {
            let a = (i as f64 + 0.5) * TAU / 32.0;
            let long = 330.0 + 330.0 * r.at(83, i);
            let p = |k: usize| {
                let t = k as f64 / 11.0;
                let q = rad * (0.99 - 0.10 * t) + 26.0 * (t * 8.0 + r.at(84, i) * 6.0).sin() * t;
                let a = a + 0.05 * (t * 6.0 + r.at(85, i) * 6.0).sin() * t;
                [q * a.sin(), y0 - 14.0 - long * t, q * a.cos()]
            };
            if (0..=11).any(|k| p(k)[0].abs() < 110.0) {
                continue;
            }
            let line: Vec<P> = (0..=11).map(p).collect();
            if !crate::habitat_shapes::plain() {
                vine(&mut b, &line, |k| 2.7 - 0.19 * k as f64, 12, |_| CREAM, mat::PAINT);
            }
            for k in 0..11 {
                if crate::habitat_shapes::plain() {
                    b.add_strut(p(k), p(k + 1), 2.6 - 0.17 * k as f64, CREAM, mat::PAINT);
                }
                if k % 2 == 1 {
                    lamp(&mut b, p(k + 1), 4.2 - 0.2 * k as f64, if k % 4 == 1 { self.neon } else { glass });
                }
            }
        }
    }

    /// A striped shell wound around the quay, chamber after chamber, with a glazed hall at its mouth.
    fn nautilus(&self, g: &mut StructureGeo, r: Rng, trim: Rgb) {
        let mut lights = Vec::new();
        let mut b = self.at(g, &mut lights, DVec3::ZERO, 0.0);
        let stripe = [[0.52, 0.20, 0.09], INDIGO, COPPER, [0.42, 0.10, 0.16]][(r.at(80, 0) * 4.0) as usize % 4];
        let hand = if r.at(80, 1) < 0.5 { 1.0 } else { -1.0 };
        let from = r.at(80, 2) * TAU;
        const TURN: usize = 44;
        const N: usize = 14;
        let steps = TURN * 7 / 4 + (r.at(80, 3) * 16.0) as usize;
        // Whorls touch: each turn is 1.86 times as wide
        let ring = |k: f64| {
            let th = k / TURN as f64;
            let q = 152.0 * 1.86f64.powf(th);
            let a = from + hand * th * TAU;
            (q, q * 0.30, a)
        };
        let spot = |k: f64, i: f64, grow: f64| {
            let (q, t, a) = ring(k);
            let v = i * TAU / N as f64;
            let d = q + t * grow * v.cos();
            [d * a.sin(), YC + d * a.cos(), 0.86 * t * grow * v.sin()]
        };
        let at = |k: usize, i: usize, grow: f64| spot(k as f64, i as f64, grow);
        let fine = if crate::habitat_shapes::plain() { 1 } else { 2 };
        let mid = |k: usize| {
            let (q, _, a) = ring(k as f64);
            [q * a.sin(), YC + q * a.cos(), 0.0]
        };
        for k in 0..steps {
            for i in 0..N {
                // Flames of colour run in from the back of the shell
                let v = (i as f64 + 0.5) / N as f64;
                let back = 1.0 - 2.0 * (v - 0.5).abs();
                let flame = 1.0 - back + 0.20 * r.at(300 + k as i32 / 3, i as i32);
                let col = if k % 6 < 3 && flame > 0.46 && k + 10 < steps { stripe } else { CREAM };
                // Portholes along the keel of the shell and on its shoulders
                let m = if col == CREAM && matches!(i, 0 | 13 | 4 | 9) { mat::HULL } else { mat::PAINT };
                let col = col.map(|c| c * (0.9 + 0.15 * r.at(301 + k as i32, i as i32) as f32));
                for (x, y) in (0..fine).flat_map(|x| (0..fine).map(move |y| (x, y))) {
                    let p = |x: i32, y: i32| spot(k as f64 + x as f64 / fine as f64, i as f64 + y as f64 / fine as f64, 1.0);
                    face(&mut b, [p(x, y), p(x, y + 1), p(x + 1, y + 1), p(x + 1, y)], mid(k), col, m, false);
                }
                if k % 6 == 0 && k > 0 {
                    let lit = k % 12 == 0;
                    b.add_strut(at(k, i, 1.02), at(k, i + 1, 1.02), 0.9 + 0.012 * k as f64, if lit { self.neon } else { trim }, if lit { mat::GLOW } else { mat::PAINT });
                }
            }
        }
        // The mouth: lit galleries behind a bulging window
        let (q, t, a) = ring(steps as f64);
        let along = [hand * a.cos(), -hand * a.sin(), 0.0];
        let c = mid(steps);
        let out = |i: usize, k: f64, d: f64| {
            let p = at(steps, i, k);
            [p[0] + along[0] * d, p[1] + along[1] * d, p[2]]
        };
        for i in 0..N {
            face(&mut b, [out(i, 1.0, -6.0), out(i + 1, 1.0, -6.0), out(i + 1, 0.0, -30.0), out(i, 0.0, -30.0)], [c[0] - along[0] * 90.0, c[1] - along[1] * 90.0, 0.0], [0.55, 0.40, 0.24], mat::FACADE, false);
            for (k0, d0, k1, d1) in [(1.0, 0.0, 0.8, t * 0.5), (0.8, t * 0.5, 0.45, t * 0.82), (0.45, t * 0.82, 0.0, t * 0.92)] {
                face(&mut b, [out(i, k0, d0), out(i + 1, k0, d0), out(i + 1, k1, d1), out(i, k1, d1)], c, [0.55, 0.85, 0.95], mat::GLASS_PLAIN, true);
                b.add_strut(out(i, k0, d0), out(i, k1, d1), 1.4, trim, mat::PAINT);
            }
            b.add_strut(out(i, 1.03, 0.0), out(i + 1, 1.03, 0.0), 5.0, trim, mat::PAINT);
            for k in [0.35, 0.7] {
                b.add_strut(out(i, k, -10.0), out(i + 1, k, -10.0), 1.8, WARM, mat::GLOW);
            }
            // Feelers with lamps
            if i % 2 == 0 {
                let f = |s: usize| {
                    let s = s as f64 / 6.0;
                    out(i, 0.95 + 0.5 * s + 0.16 * (s * 7.0 + i as f64).sin() * s, t * 1.7 * s)
                };
                let line: Vec<P> = (0..=6).map(f).collect();
                vine(&mut b, &line, |s| 5.0 - 0.7 * s as f64, 5, |_| CREAM, mat::PAINT);
                lamp(&mut b, f(6), 4.0, self.neon);
            }
        }
        // Held by struts all round the first turn
        for i in 0..10 {
            let a = (i as f64 + 0.5) * TAU / 10.0;
            let p = |d: f64, z: f64| [d * a.sin(), YC + d * a.cos(), z];
            for z in [-0.35, 0.35] {
                limb(&mut b, p(58.0, z * self.bay_half_len * 1.6), p(150.0, z * 40.0), 4.0, 6.5, 6, if i % 2 == 0 { trim } else { CREAM }, mat::PAINT);
            }
        }
        beacon(&mut b, [(q + t) * a.sin(), YC + (q + t) * a.cos() + 3.0, 0.0], 3.0);
    }

    /// A banded tower over the quay and an anchor on its chain below.
    fn lighthouse(&self, g: &mut StructureGeo, r: Rng, trim: Rgb) {
        let mut lights = Vec::new();
        let mut b = self.at(g, &mut lights, DVec3::ZERO, 0.0);
        let band = if trim == CREAM { VERMILION } else { trim };
        const N: usize = 20;
        let tall = 440.0 + 220.0 * r.at(80, 0);
        let (r0, r1) = (112.0, 50.0 + 12.0 * r.at(80, 1));
        // Terrace on legs beside the glass roof
        turned(&mut b, [0.0; 3], &[(120.0, 74.0), (168.0, 80.0), (168.0, 87.0)], 28, false, |_, _| Some((CREAM, mat::HULL)));
        turned(&mut b, [0.0; 3], &[(168.0, 87.0), (100.0, 87.0)], 28, false, |_, _| Some((LEAF, mat::ROCK)));
        turned(&mut b, [0.0; 3], &[(120.0, 74.0), (0.0, 74.0)], 28, false, |_, _| None);
        for (x, z) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            limb(&mut b, [x * 76.0, -36.0, z * 74.0], [x * 96.0, 78.0, z * 92.0], 8.0, 11.0, 8, band, mat::PAINT);
        }
        for i in 0..28 {
            let a = i as f64 * TAU / 28.0;
            let (x, z) = (152.0 * a.sin(), 152.0 * a.cos());
            if i % 2 == 0 { tree(&mut b, x, 87.0, z, 2.2, i % 4 == 0) } else { cottage(&mut b, x, 87.0, z, 6.0, 6.0, 10.0, i % 4 == 1, FRONTS[i % 7], VERMILION, mat::FACADE) }
        }
        // Tower, curving in towards the top
        let bands = 9 + 2 * (r.at(80, 2) * 2.0) as usize;
        let at = |t: f64| (r1 + (r0 - r1) * (1.0 - t).powf(1.6), 87.0 + tall * t);
        let line: Vec<_> = (0..=bands * 2).map(|k| at(k as f64 / (bands * 2) as f64)).collect();
        let spiral = r.at(80, 3) < 0.4;
        turned(&mut b, [0.0; 3], &line, N, false, |k, i| {
            let on = if spiral { (k * 2 + i) % 10 < 5 } else { k / 2 % 2 == 0 };
            Some(if on { (band, mat::PAINT) } else { (CREAM, mat::HULL) })
        });
        // Galleries, lantern and its dome
        let top = 87.0 + tall;
        for (y, q) in [(87.0 + tall * 0.55, at(0.55).0 + 16.0), (top, r1 + 26.0)] {
            turned(&mut b, [0.0; 3], &[(q - 18.0, y - 14.0), (q, y - 3.0), (q, y)], N, false, |_, _| Some((CREAM, mat::PAINT)));
            turned(&mut b, [0.0; 3], &[(q, y), (q - 24.0, y)], N, false, |_, _| Some((WOOD, mat::PAINT)));
            for i in 0..N {
                let p = |i: usize, y: f64| { let a = i as f64 * TAU / N as f64; [q * a.sin(), y, q * a.cos()] };
                b.add_strut(p(i, y), p(i, y + 7.0), 0.5, band, mat::PAINT);
                b.add_strut(p(i, y + 7.0), p(i + 1, y + 7.0), 0.6, band, mat::PAINT);
                lamp(&mut b, p(i, y + 8.5), 1.3, WARM);
            }
        }
        let lh = 74.0;
        turned(&mut b, [0.0; 3], &[(r1, top), (r1, top + lh)], N, true, |_, i| Some(if i % 5 == 0 { (band, mat::PAINT) } else { ([0.9, 0.85, 0.6], mat::GLASS_PLAIN) }));
        turned(&mut b, [0.0; 3], &[(4.0, top + 6.0), (24.0, top + 22.0), (28.0, top + 37.0), (24.0, top + 52.0), (4.0, top + 68.0)], 12, false, |_, _| Some(([1.0, 0.86, 0.55], mat::GLOW)));
        turned(&mut b, [0.0; 3], &[(r1 + 9.0, top + lh), (r1 * 0.92, top + lh + 24.0), (r1 * 0.55, top + lh + 46.0), (5.0, top + lh + 60.0), (3.0, top + lh + 86.0), (0.0, top + lh + 88.0)], N, false, |_, _| Some((COPPER, mat::PAINT)));
        beacon(&mut b, [0.0, top + lh + 92.0, 0.0], 3.5);
        // Its beam
        let a = 0.6 + r.at(80, 4) * 2.0;
        for s in [-1.0, 1.0] {
            let p = |d: f64| [s * d * a.sin(), top + 37.0, s * d * a.cos()];
            limb(&mut b, p(r1 + 4.0), p(r1 + 480.0), 16.0, 44.0, 12, [3.4, 2.7, 1.4], mat::GLASS_PLAIN);
        }
        // Chain and anchor
        let mut y = -58.0;
        for i in 0..9 {
            let p = |k: usize| {
                let a = k as f64 * TAU / 10.0;
                let (u, v) = (13.0 * a.sin(), 25.0 * a.cos());
                if i % 2 == 0 { [u, y - 20.0 + v, 0.0] } else { [0.0, y - 20.0 + v, u] }
            };
            let line: Vec<P> = (0..=10).map(p).collect();
            vine(&mut b, &line, |_| 4.2, 5, |_| SLATE, mat::PAINT);
            y -= 38.0;
        }
        limb(&mut b, [0.0, y, 0.0], [0.0, y - 210.0, 0.0], 9.0, 13.0, 8, SLATE, mat::PAINT);
        limb(&mut b, [0.0, y - 34.0, -78.0], [0.0, y - 34.0, 78.0], 6.0, 6.0, 8, WOOD, mat::PAINT);
        for s in [-1.0f64, 1.0] {
            let p = |k: usize| { let a = k as f64 / 7.0 * 1.25; [s * 125.0 * a.sin(), y - 85.0 - 125.0 * a.cos(), 0.0] };
            let line: Vec<P> = (0..=7).map(p).collect();
            vine(&mut b, &line, |k| 13.0 - k as f64, 8, |_| SLATE, mat::PAINT);
            let e = p(7);
            for z in [-1.0, 1.0] {
                face(&mut b, [[e[0] + s * 6.0, e[1] + 46.0, 0.0], [e[0] - s * 40.0, e[1] + 14.0, z * 26.0], [e[0], e[1] - 14.0, 0.0], [e[0] + s * 22.0, e[1] + 6.0, z * 14.0]], [e[0], e[1], -z * 40.0], band, mat::PAINT, true);
            }
            lamp(&mut b, [s * 4.0, y - 214.0, 0.0], 5.0, self.neon);
        }
    }

    /// A junk with three hulls, battened sails set to the sun.
    fn sailer(&self, g: &mut StructureGeo, r: Rng, hull: Rgb, trim: Rgb) {
        let l = self.bay_half_len;
        let mut lights = Vec::new();
        let mut b = self.at(g, &mut lights, DVec3::ZERO, 0.0);
        let cloth = [VERMILION, [0.72, 0.58, 0.36], INDIGO, [0.60, 0.24, 0.12], CREAM][(r.at(80, 0) * 5.0) as usize % 5];
        let mark = if cloth == CREAM { VERMILION } else { CREAM };
        let far = 250.0 + 60.0 * r.at(80, 1);
        for s in [-1.0f64, 1.0] {
            // Outrigger with houses on deck, high at the stern
            let k = 330.0 + 90.0 * r.at(80, 2);
            let x = s * far;
            let secs = [[-k, x, 34.0, 5.0, 10.0], [-k * 0.82, x, 14.0, 34.0, 32.0], [-k * 0.3, x, 0.0, 42.0, 36.0], [k * 0.35, x, 2.0, 38.0, 34.0], [k * 0.78, x, 18.0, 20.0, 22.0], [k, x, 40.0, 2.0, 5.0]];
            loft(&mut b, &secs, 12, |_, i| match i { 3 | 8 => (trim, mat::PAINT), 4..=7 => (WOOD, mat::PAINT), _ => (hull, mat::HULL) });
            for i in 0..7 {
                let z = lerp(-k * 0.62, k * 0.22, i as f64 / 6.0);
                let y = 30.0 + if i < 2 { 9.0 } else { 0.0 };
                cottage(&mut b, x, y, z, 15.0, 19.0, 12.0 + 10.0 * r.at(90, i + s as i32 * 9), true, FRONTS[(r.at(91, i) * 7.0) as usize % 7], if i % 2 == 0 { trim } else { SLATE }, mat::FACADE);
            }
            for z in [-0.6, 0.0, 0.6] {
                // Arched beams to the quay
                let p = |t: f64| [s * lerp(62.0, far - 20.0, t), 16.0 + 46.0 * (t * PI).sin() * 0.7, z * l];
                let line: Vec<P> = (0..=18).map(|i| p(i as f64 / 18.0)).collect();
                vine(&mut b, &line, |_| 8.0, 6, |i| if i / 3 % 2 == 0 { trim } else { CREAM }, mat::PAINT);
            }
        }
        // Masts: `(x, z, foot, height)`
        let masts = [(0.0, -l * 0.74, 68.0, 500.0), (0.0, 0.0, 68.0, 680.0), (0.0, l * 0.74, 68.0, 430.0), (-far, 90.0, 32.0, 330.0), (far, 90.0, 32.0, 330.0)];
        for (i, &(x, z, y0, tall)) in masts.iter().enumerate() {
            limb(&mut b, [x, y0, z], [x, y0 + tall, z], 7.5, 3.0, 8, WOOD, mat::PAINT);
            beacon(&mut b, [x, y0 + tall + 4.0, z], 2.6);
            let turn = 0.30 + 0.25 * r.at(95, i as i32);
            let (cs, sn) = (turn.cos(), turn.sin());
            let wide = tall * 0.56;
            let foot = y0 + 40.0;
            // `u` across the sail, `v` up it; the free edge is cut round
            let p = |u: f64, v: f64| {
                let w = wide * (1.0 - 0.18 * v - 0.42 * v.powi(4));
                let d = lerp(-0.34, 0.66, u) * w;
                let belly = 0.13 * wide * (1.0 - (2.0 * u - 1.0).powi(2)) + 9.0;
                [x + d * cs - belly * sn, foot + (tall - 66.0) * (v + 0.10 * u * (1.0 - v * 0.4)) / 1.08, z + d * sn + belly * cs]
            };
            const V: usize = 8;
            const U: usize = 8;
            for v in 0..V {
                let (v0, v1) = (v as f64 / V as f64, (v + 1) as f64 / V as f64);
                for u in 0..U {
                    let (u0, u1) = (u as f64 / U as f64, (u + 1) as f64 / U as f64);
                    let tone = 0.86 + 0.22 * r.at(400 + i as i32 * 8 + v as i32, 1) as f32;
                    let q = [p(u0, v0), p(u1, v0), p(u1, v1), p(u0, v1)];
                    face(&mut b, q, [q[0][0], q[0][1], q[0][2] - 50.0], cloth.map(|c| c * tone), mat::PAINT, true);
                    b.add_strut(p(u0, v0), p(u1, v0), 1.5, WOOD, mat::PAINT);
                    if v == V - 1 {
                        b.add_strut(p(u0, 1.0), p(u1, 1.0), 2.4, WOOD, mat::PAINT);
                    }
                }
            }
            // A crescent moon painted on the sails of the main hull
            if i < 3 {
                let (cu, cv, k) = (0.52, 0.52, 0.21);
                for side in [-1.5, 1.5] {
                    for a in 0..16 {
                        let q = |a: usize, inner: bool| {
                            let t = (a as f64 / 16.0 - 0.5) * 1.5 * PI;
                            let (mut du, mut dv) = (k * t.cos(), k * t.sin());
                            if inner {
                                du = du * 0.55 + k * 0.02;
                                dv *= 0.96;
                            }
                            let o = p(cu + du, cv + dv * wide / (tall - 66.0) * 0.9);
                            [o[0] - sn * side, o[1], o[2] + cs * side]
                        };
                        let v = [q(a, false), q(a + 1, false), q(a + 1, true), q(a, true)];
                        face(&mut b, v, [v[0][0], v[0][1], v[0][2] - side * 50.0], mark, mat::PAINT, true);
                    }
                }
            }
            for s in [-1.0, 1.0] {
                b.add_ribbon([x, y0 + tall * 0.96, z], [x + s * 40.0, y0 - 4.0, z - 60.0], 0.5, SLATE);
                b.add_ribbon([x, y0 + tall * 0.96, z], [x + s * 40.0, y0 - 4.0, z + 60.0], 0.5, SLATE);
            }
            // Lantern at the end of every other batten
            for v in 0..V / 2 {
                lamp(&mut b, p(1.0, v as f64 * 2.0 / V as f64), 2.6, self.neon);
            }
        }
    }

    /// Branches growing out of the hull, with a bubble to live in at every tip.
    fn coral(&self, g: &mut StructureGeo, r: Rng) {
        let l = self.bay_half_len;
        let mut lights = Vec::new();
        let mut b = self.at(g, &mut lights, DVec3::ZERO, 0.0);
        let (stem, tip) = [(CORAL, CREAM), ([0.72, 0.62, 0.70], [0.42, 0.20, 0.52]), (MUSTARD, VERMILION), ([0.62, 0.30, 0.46], [0.95, 0.72, 0.62]), (COPPER, [0.70, 0.86, 0.66])][(r.at(80, 0) * 5.0) as usize % 5];
        struct Bud {
            p: P,
            d: DVec3,
            long: f64,
            rad: f64,
            depth: u32,
        }
        let mut buds = Vec::new();
        for i in 0..10 {
            let s = if i % 2 == 0 { 1.0 } else { -1.0 };
            let z = (r.at(81, i) - 0.5) * 1.5 * l;
            let (p, d) = match i {
                0..=5 => ([s * 58.0, -14.0, z], DVec3::new(s, 0.9 * r.at(82, i) - 0.25, 0.8 * (r.at(83, i) - 0.5))),
                6 | 7 => ([s * 40.0, 50.0, z], DVec3::new(s * 0.55, 1.0, 0.7 * (r.at(83, i) - 0.5))),
                _ => ([s * 16.0, -46.0, z], DVec3::new(s * 0.35, -1.0, 0.8 * (r.at(83, i) - 0.5))),
            };
            buds.push(Bud { p, d: d.normalize(), long: 150.0 + 60.0 * r.at(84, i), rad: 19.0, depth: 0 });
        }
        let mut n = 0;
        while let Some(k) = buds.pop() {
            n += 1;
            let q = |j: i32| r.at(1000 + n, j);
            let col: Rgb = std::array::from_fn(|c| lerp(stem[c] as f64, tip[c] as f64, k.depth as f64 / 5.0) as f32);
            let (mut p, mut d, mut rad) = (k.p, k.d, k.rad);
            let mut line = vec![p];
            // Two bent pieces to a branch
            for j in 0..2 {
                d = d.add(DVec3::new(q(j) - 0.5, q(j + 2) - 0.4, q(j + 4) - 0.5).scale(0.5)).normalize();
                let e = [p[0] + d.x * k.long * 0.5, p[1] + d.y * k.long * 0.5, p[2] + d.z * k.long * 0.5];
                if in_fairway(e) && e[2].abs() > l - 30.0 {
                    d = DVec3::new(d.x, d.y, -d.z);
                }
                let e = [p[0] + d.x * k.long * 0.5, p[1] + d.y * k.long * 0.5, p[2] + d.z * k.long * 0.5];
                (p, rad) = (e, rad * 0.86);
                line.push(p);
            }
            if crate::habitat_shapes::plain() {
                vine(&mut b, &line, |i| k.rad * 0.86f64.powi(i as i32), [8, 7, 5, 4, 3][k.depth as usize], |_| col, mat::PAINT);
            } else {
                // Bent smoothly, a knot where the branches part
                let bow = |t: f64| -> P { std::array::from_fn(|c| (1.0 - t) * (1.0 - t) * line[0][c] + 2.0 * t * (1.0 - t) * (2.0 * line[1][c] - 0.5 * (line[0][c] + line[2][c])) + t * t * line[2][c]) };
                let cuts = if k.depth < 3 { 6 } else { 4 };
                let curve: Vec<P> = (0..=cuts).map(|i| bow(i as f64 / cuts as f64)).collect();
                vine(&mut b, &curve, |i| { let t = i as f64 / cuts as f64; k.rad * lerp(1.0, 0.74, t) * (1.0 + 0.16 * (2.0 * t - 1.0).powi(4)) }, 10, |_| col, mat::PAINT);
            }
            if in_fairway(p) && p[2].abs() > l {
                continue;
            }
            if k.depth == 4 || k.depth > 1 && q(9) < 0.12 {
                // A bubble with a lit room in it
                let s = 9.0 + 9.0 * q(10);
                if !crate::habitat_shapes::plain() {
                    pod(&mut b, p, s, tip, if q(11) < 0.7 { WARM } else { self.neon }, [q(14), q(15), q(16)]);
                    continue;
                }
                let line: Vec<_> = (0..=4).map(|i| { let a = i as f64 / 4.0 * PI; (s * a.sin(), s * 0.6 - s * a.cos()) }).collect();
                turned(&mut b, p, &line, 6, false, |i, _| Some(if i == 0 { (tip, mat::PAINT) } else { ([0.70, 0.90, 0.95], mat::GLASS_PLAIN) }));
                b.add_box(p[0] - s * 0.35, p[0] + s * 0.35, p[1], p[1] + s * 0.7, p[2] - s * 0.35, p[2] + s * 0.35, if q(11) < 0.7 { WARM } else { self.neon }, mat::GLOW);
                continue;
            }
            if !crate::habitat_shapes::plain() {
                // The knot they part from
                let s = k.rad * 0.92;
                lathe_at(&mut b, p, &[(-s, 0.05), (-s * 0.7, s * 0.71), (0.0, s), (s * 0.7, s * 0.71), (s, 0.05)], 12, col, mat::PAINT);
            }
            for c in 0..2 + (q(12) < 0.25) as i32 {
                let a = q(13) * TAU + c as f64 * TAU * 0.5;
                let u = if d.y.abs() < 0.9 { DVec3::Y } else { DVec3::X }.cross(d).normalize();
                let o = u.scale(a.cos()).add(d.cross(u).scale(a.sin()));
                buds.push(Bud { p, d: d.add(o.scale(0.55 + 0.4 * q(20 + c))).normalize(), long: k.long * (0.70 + 0.16 * q(24 + c)), rad: rad * 0.74, depth: k.depth + 1 });
            }
        }
    }

    /// Green land on a cone of rock, with a village around the quay and a cage of glass over it all.
    fn isle(&self, g: &mut StructureGeo, r: Rng, trim: Rgb) {
        let mut lights = Vec::new();
        let rad = 400.0 + 90.0 * r.at(80, 0);
        const GROUND: f64 = -9.0;
        let mut built = Vec::new();
        {
            let mut b = self.at(g, &mut lights, DVec3::ZERO, 0.0);
            const N: usize = 48;
            let fine = if crate::habitat_shapes::plain() { 1usize } else { 4 };
            let seed = self.seed;
            let at = |i: usize, k: usize| {
                let a = (i % (N * fine)) as f64 * TAU / (N * fine) as f64;
                let (s, c) = a.sin_cos();
                // Beach, then the cliffs below
                let t = k as f64 / (9 * fine) as f64;
                if k == 9 * fine {
                    return [rad * 0.05, GROUND - 400.0, rad * 0.03];
                }
                let mut n = fbm3(s * 1.7, t * 2.6, c * 1.7, seed, 4);
                if fine > 1 && k > 0 {
                    // Buttresses with gullies between them, and ledges where the harder beds stick out
                    let rib = 1.0 - 2.2 * fbm3(s * 5.0, t * 1.1, c * 5.0, seed + 7, 3).abs();
                    let beds = t * 17.0 + 1.2 * fbm3(s * 3.0, t * 3.0, c * 3.0, seed + 9, 2);
                    let step = beds - beds.floor();
                    n += (0.16 * rib + 0.10 * (step * (1.0 - step) * 4.0 - 0.5) + 0.12 * fbm3(s * 14.0, t * 12.0, c * 14.0, seed + 11, 3)) * (t * 12.0).min(1.0);
                    // The land does not hang over at the top
                    n = n.min(0.10 + 0.9 * t) * (t * 7.0).min(1.0);
                }
                let q = rad * if k == 0 { 1.0 } else { (1.03 - t.powf(0.72)).max(0.0) * (1.0 + 0.55 * n) };
                [q * s, GROUND - (330.0 + 90.0 * r.at(80, 1)) * t * (1.0 + 0.3 * n), q * c]
            };
            for i in 0..N * fine {
                for k in 0..9 * fine {
                    let tone = if fine > 1 { 0.86 + 0.28 * ((k as f64 * 0.9 + 2.0 * fbm3(i as f64 * 0.06, k as f64 * 0.1, 0.0, seed, 2)).sin() * 0.5 + 0.5) as f32 } else { 0.85 + 0.3 * r.at(300 + k as i32, i as i32) as f32 };
                    let col = if k == 0 { [0.34, 0.28, 0.20] } else { [0.30, 0.26, 0.23] };
                    face(&mut b, [at(i, k), at(i + 1, k), at(i + 1, k + 1), at(i, k + 1)], [0.0, GROUND - 60.0, 0.0], col.map(|c| c * tone), mat::ROCK, false);
                }
            }
            turned(&mut b, [0.0, GROUND, 0.0], &[(rad, 0.0), (rad * 0.94, 0.0), (rad * 0.6, 0.0), (0.0, 0.0)], N, false, |k, i| {
                Some((if k == 0 { SAND } else if r.at(310 + k as i32, i as i32 / 3) < 0.3 { [0.20, 0.30, 0.10] } else { [0.10, 0.27, 0.09] }, mat::ROCK))
            });
            // Ponds
            let mut ponds = Vec::new();
            for i in 0..5 {
                let (a, d) = (r.at(320, i) * TAU, rad * (0.45 + 0.35 * r.at(321, i)));
                let (x, z, q) = (d * a.sin(), d * a.cos(), 22.0 + 26.0 * r.at(322, i));
                if x.abs() > 100.0 + q {
                    b.add_frustum(x, z, GROUND, GROUND + 0.5, q + 3.0, q + 2.0, 14, SAND, mat::ROCK, true);
                    b.add_frustum(x, z, GROUND + 0.5, GROUND + 0.7, q, q, 14, WATER, mat::INTERIOR, true);
                    ponds.push((x, z, q + 6.0));
                }
            }
            built.extend(self.hamlet(&mut b, r, [0.0, GROUND, 0.0], rad * 0.92, 120, 1.5, |x, z| x.abs() < 82.0 || ponds.iter().any(|p| (x - p.0).hypot(z - p.1) < p.2)));
            // The cage: open where the ships come in
            let more = if crate::habitat_shapes::plain() { 1 } else { 2 };
            let m = 24 * more;
            let dome = |i: usize, k: usize| {
                let (a, e) = (i as f64 * TAU / m as f64, k as f64 / (10 * more) as f64 * PI * 0.5);
                [rad * 1.02 * e.cos() * a.sin(), GROUND + 340.0 * e.sin(), rad * 1.02 * e.cos() * a.cos()]
            };
            for i in 0..m {
                for k in 0..10 * more {
                    let q = [dome(i, k), dome(i + 1, k), dome(i + 1, k + 1), dome(i, k + 1)];
                    if q.iter().any(|&p| in_fairway(p)) || (q[0][0] * q[1][0] < 0.0 && q[0][1] < 105.0) {
                        continue;
                    }
                    face(&mut b, q, [0.0, GROUND, 0.0], [0.60, 0.82, 0.90], mat::GLASS_PLAIN, true);
                    if i % more == 0 {
                        let big = i / more % 4 == 2;
                        b.add_strut(q[0], q[3], if big { 2.4 } else { 0.9 }, if big { trim } else { CREAM }, mat::PAINT);
                    }
                    if k % (3 * more) == 0 {
                        b.add_strut(q[0], q[1], if more > 1 { 0.9 } else { 1.4 }, CREAM, mat::PAINT);
                    }
                }
            }
            b.add_frustum(0.0, 0.0, GROUND + 338.0, GROUND + 362.0, 18.0, 3.0, 10, trim, mat::PAINT, true);
            beacon(&mut b, [0.0, GROUND + 366.0, 0.0], 3.0);
            // Lamps hanging from the cliffs
            for i in 0..26 {
                let p = at((r.at(330, i) * N as f64) as usize * fine, (1 + (r.at(331, i) * 7.0) as usize) * fine);
                let long = 14.0 + 40.0 * r.at(332, i);
                b.add_strut([p[0], p[1] - long, p[2]], p, 0.5, SLATE, mat::PAINT);
                lamp(&mut b, [p[0], p[1] - long - 2.0, p[2]], 3.0, if i % 3 == 0 { self.neon } else { WARM });
            }
        }
        for yaw in [0.0, PI / 6.0, PI / 3.0] {
            g.add_solid(0.0, 0.0, rad * 0.70, rad * 0.70, yaw, GROUND - 30.0, GROUND);
        }
        for h in built {
            g.add_solid(h[0], h[1], h[2], h[3], 0.0, GROUND, GROUND + h[4]);
        }
    }

    /// The terminal: a crescent holding a lantern moon, between two gardens under glass.
    fn crescent(&self, g: &mut StructureGeo, r: Rng, hull: Rgb, trim: Rgb) {
        let mut lights = Vec::new();
        let mut b = self.at(g, &mut lights, DVec3::ZERO, 0.0);
        let (rad, cy) = (380.0, 452.0);
        const N: usize = 56;
        // Between two circles that meet at the horns
        let spot = |k: f64, i: f64| {
            let t = k / N as f64;
            let a = PI + (t - 0.5) * TAU * 0.86;
            let fat = 78.0 * (t * PI).sin().max(0.0).powf(0.8) + 1.5;
            let q = rad - fat;
            let v = i * TAU / 10.0;
            let d = q + fat * v.cos();
            [d * a.sin(), cy + d * a.cos(), 0.62 * fat * v.sin()]
        };
        let at = |k: usize, i: usize| spot(k as f64, i as f64);
        let fine = if crate::habitat_shapes::plain() { 1 } else { 3 };
        for k in 0..N {
            let (p, q) = (at(k, 0), at(k, 5));
            let c = [(p[0] + q[0]) * 0.5, (p[1] + q[1]) * 0.5, 0.0];
            for i in 0..10 {
                let edge = i == 0 || i == 9;
                for (x, y) in (0..fine).flat_map(|x| (0..fine).map(move |y| (x, y))) {
                    let p = |x: i32, y: i32| spot(k as f64 + x as f64 / fine as f64, i as f64 + y as f64 / fine as f64);
                    face(&mut b, [p(x, y), p(x, y + 1), p(x + 1, y + 1), p(x + 1, y)], c, if edge { trim } else { hull }, if edge { mat::PAINT } else { mat::HULL }, false);
                }
            }
            b.add_strut(at(k, 5), at(k + 1, 5), 2.0, WARM, mat::GLOW);
        }
        for k in [0, N] {
            beacon(&mut b, at(k, 0), 3.0);
        }
        // Moon lantern on its cord
        let moon: Vec<_> = (0..=8).map(|i| { let a = i as f64 / 8.0 * PI; (96.0 * a.sin(), -96.0 * a.cos()) }).collect();
        let my = cy + 60.0;
        turned(&mut b, [0.0, my, 0.0], &moon, 20, false, |k, i| {
            let sea = r.at(340 + k as i32, i as i32 / 2) < 0.3;
            Some((if sea { [0.62, 0.56, 0.44] } else { [0.95, 0.88, 0.70] }, mat::GLOW))
        });
        for s in [-1.0f64, 1.0] {
            limb(&mut b, [s * 60.0, my + 74.0, 0.0], at(if s > 0.0 { 6 } else { N - 6 }, 5), 1.6, 1.6, 5, SLATE, mat::PAINT);
            limb(&mut b, [s * 50.0, my - 80.0, 0.0], [s * 120.0, cy - 226.0, 0.0], 2.6, 2.6, 5, trim, mat::PAINT);
            // Legs astride the quay
            for z in [-1.0, 1.0] {
                limb(&mut b, [s * 74.0, -30.0, z * 90.0], [s * 110.0, 160.0, z * 14.0], 10.0, 13.0, 8, trim, mat::PAINT);
            }
            // Garden
            let (x, q) = (s * 440.0, 230.0);
            turned(&mut b, [x, 0.0, 0.0], &[(4.0, -150.0), (40.0, -96.0), (150.0, -46.0), (q, -14.0), (q + 6.0, 4.0)], 28, false, |k, _| Some(if k == 3 { (trim, mat::PAINT) } else { (hull, mat::HULL) }));
            turned(&mut b, [x, 0.0, 0.0], &[(q + 6.0, 0.0), (q * 0.9, 0.0), (0.0, 0.0)], 28, false, |k, _| Some((if k == 0 { SAND } else { [0.10, 0.27, 0.09] }, mat::ROCK)));
            self.hamlet(&mut b, Rng(self.seed + 50 + s as i32), [x, 0.0, 0.0], q * 0.9, 70, 1.6, |_, _| false);
            let bends = if crate::habitat_shapes::plain() { 7 } else { 16 };
            let dome: Vec<_> = (0..=bends).map(|i| { let a = i as f64 / bends as f64 * PI * 0.5; (q * a.cos(), 170.0 * a.sin()) }).collect();
            turned(&mut b, [x, 0.0, 0.0], &dome, 28, true, |_, _| Some(([0.60, 0.82, 0.90], mat::GLASS_PLAIN)));
            for i in 0..14 {
                let a = i as f64 * TAU / 14.0;
                for w in dome.windows(2) {
                    let p = |(d, y): (f64, f64)| [x + d * a.sin(), y, d * a.cos()];
                    b.add_strut(p(w[0]), p(w[1]), 1.6, if i % 7 == 0 { trim } else { CREAM }, mat::PAINT);
                }
            }
            // Bridge to the quay
            for i in 0..8 {
                let p = |i: usize| { let t = i as f64 / 8.0; [s * lerp(64.0, 214.0, t), 2.0 + 14.0 * (t * PI).sin(), 0.0] };
                b.add_strut(p(i), p(i + 1), 7.0, if i % 2 == 0 { trim } else { CREAM }, mat::PAINT);
            }
            beacon(&mut b, [x, 176.0, 0.0], 2.6);
        }
    }
}
