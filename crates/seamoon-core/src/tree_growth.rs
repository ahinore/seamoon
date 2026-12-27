//! Trees that grow: twigs reach for free light in the space of the crown, and wood thickens with all that it carries.
//!
//! Points are strewn over the room the crown may fill. Every step each point pulls at the nearest twig, twigs with a pull
//! grow towards it, and points that have been reached are gone (space colonisation, Runions et al. 2007). The cross
//! sections of a limb's branches add up to its own (da Vinci's rule). Out of one tree come two meshes: a close one with
//! every twig and sprig, and a light one for further off, whose cards hold a whole clump of leaves.
//!
//! Vertices: place 3, normal 3, texture 2, leaf (0 wood, else openness to the sky), then for the wind: phase and give of
//! the limb, give of the sprig, and 1 for clumps. Unit height, and unit width whatever the shape.

use std::f32::consts::TAU;

use crate::trees::{Shape, SHAPES};

pub const STRIDE: usize = 13;
/// Trees of each shape that differ in growth.
pub const VARIANTS: usize = 3;
/// Crown width per height, as the shaders have it.
pub const ASPECT: [f32; SHAPES] = [0.90, 0.58, 0.85, 1.35, 1.05, 0.90, 0.95, 0.55, 0.56, 0.24, 1.00, 0.66, 0.95, 1.30, 0.60];
/// Repeats of the bark over the height of a tree.
const BARK: f32 = 16.0;

type V3 = [f32; 3];
fn add(a: V3, b: V3) -> V3 { [a[0] + b[0], a[1] + b[1], a[2] + b[2]] }
fn sub(a: V3, b: V3) -> V3 { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
fn mul(a: V3, k: f32) -> V3 { [a[0] * k, a[1] * k, a[2] * k] }
fn dot(a: V3, b: V3) -> f32 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
fn len(a: V3) -> f32 { dot(a, a).sqrt() }
fn unit(a: V3) -> V3 { mul(a, 1.0 / len(a).max(1e-6)) }
fn cross(a: V3, b: V3) -> V3 { [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]] }
fn lerp(a: V3, b: V3, t: f32) -> V3 { add(mul(a, 1.0 - t), mul(b, t)) }

struct Rng(u32);
impl Rng {
    fn f(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
        let x = ((self.0 >> ((self.0 >> 28) + 4)) ^ self.0).wrapping_mul(277_803_737);
        ((x >> 22) ^ x) as f32 / u32::MAX as f32
    }
    fn s(&mut self) -> f32 { self.f() * 2.0 - 1.0 }
    fn way(&mut self) -> V3 { unit([self.s(), self.s(), self.s()]) }
}

#[derive(Clone, Copy)]
struct Node {
    p: V3,
    from: usize,
    r: f32,
    /// Number of the limb that left the trunk, 0 for the trunk itself, and the way from there.
    limb: usize,
    run: f32,
}

/// How a kind of tree grows.
struct Habit {
    /// Height of the bare bole, its lean, and thickness of wood at the foot and in twigs.
    bole: f32,
    lean: f32,
    foot: f32,
    twig: f32,
    /// Middle and half axes of the crown, and what share of it stays empty inside.
    mid: V3,
    half: V3,
    hollow: f32,
    points: usize,
    step: f32,
    /// Pull upwards, and crookedness.
    rise: f32,
    crook: f32,
    /// Length of a sprig, and how many at a twig's end.
    sprig: f32,
    each: usize,
    /// Share of the wood's thickness up to which it bears leaves.
    green: f32,
    /// Do sprigs lie level, like plates?
    level: f32,
}

fn grow(h: &Habit, rng: &mut Rng) -> Vec<Node> {
    let mut n = vec![Node { p: [0.0; 3], from: 0, r: 0.0, limb: 0, run: 0.0 }];
    let (la, lk) = (rng.f() * TAU, h.lean);
    let up = (h.bole / h.step).ceil() as usize;
    for i in 1..=up {
        let t = i as f32 / up as f32;
        let q = [la.cos() * lk * t * t + rng.s() * 0.004, h.bole * t, la.sin() * lk * t * t + rng.s() * 0.004];
        n.push(Node { p: q, from: i - 1, ..n[0] });
    }
    // Crowns are made of billows, with gaps between them
    let lumps: Vec<V3> = (0..8).map(|_| rng.way()).collect();
    let mut light: Vec<V3> = Vec::new();
    while light.len() < h.points {
        let q = [rng.s(), rng.s(), rng.s()];
        let l = len(q);
        let edge = 0.66 + 0.34 * lumps.iter().map(|b| dot(unit(q), *b)).fold(0.0, f32::max).powi(5);
        if l > edge || l < h.hollow * rng.f().sqrt() {
            continue;
        }
        light.push([h.mid[0] + q[0] * h.half[0], h.mid[1] + q[1] * h.half[1], h.mid[2] + q[2] * h.half[2]]);
    }
    let mut near: Vec<(f32, usize)> = light.iter().map(|q| {
        n.iter().enumerate().map(|(i, m)| (len(sub(m.p, *q)), i)).fold((9.0, 0), |a, b| if b.0 < a.0 { b } else { a })
    }).collect();
    for _ in 0..70 {
        if light.is_empty() || n.len() > 1500 {
            break;
        }
        let mut pull = vec![[0.0f32; 3]; n.len()];
        for (q, (_, i)) in light.iter().zip(&near) {
            pull[*i] = add(pull[*i], unit(sub(*q, n[*i].p)));
        }
        let old = n.len();
        for (i, p) in pull.iter().enumerate() {
            if len(*p) < 1e-3 {
                continue;
            }
            let here = n[i].p;
            let on = if i > 0 { unit(sub(here, n[n[i].from].p)) } else { [0.0, 1.0, 0.0] };
            let w = unit(add(add(unit(*p), mul(on, 0.45)), add([0.0, h.rise, 0.0], mul(rng.way(), h.crook))));
            let q = add(here, mul(w, h.step));
            if n.iter().any(|m| m.from == i && len(sub(m.p, q)) < h.step * 0.45) {
                continue;
            }
            n.push(Node { p: q, from: i, ..n[0] });
        }
        if n.len() == old {
            break;
        }
        for (q, a) in light.iter().zip(near.iter_mut()) {
            for (i, m) in n.iter().enumerate().skip(old) {
                let d = len(sub(m.p, *q));
                if d < a.0 {
                    *a = (d, i);
                }
            }
        }
        let keep: Vec<bool> = near.iter().map(|a| a.0 > h.step * 1.25).collect();
        let mut k = keep.iter();
        light.retain(|_| *k.next().unwrap());
        let mut k = keep.iter();
        near.retain(|_| *k.next().unwrap());
    }
    thicken(&mut n, h.foot, h.twig);
    n
}

/// Thickness from the tips down, then which limb everything belongs to.
fn thicken(n: &mut [Node], foot: f32, twig: f32) {
    let mut tips = vec![0.0f32; n.len()];
    for i in (1..n.len()).rev() {
        tips[i] = f32::max(tips[i], 1.0);
        let t = tips[i];
        tips[n[i].from] += t;
    }
    // The power that makes the foot as thick as it should be: 1/2 is da Vinci's
    let e = (foot / twig).ln() / tips[0].max(2.0).ln();
    let mut heir = vec![0usize; n.len()];
    for i in 1..n.len() {
        let f = n[i].from;
        if heir[f] == 0 || tips[i] > tips[heir[f]] {
            heir[f] = i;
        }
    }
    let mut limbs = 0;
    for i in 0..n.len() {
        n[i].r = twig * tips[i].max(1.0).powf(e);
        if i == 0 {
            continue;
        }
        let f = n[i].from;
        if n[f].limb == 0 && (heir[f] != i || n[i].r < foot * 0.40) {
            limbs += 1;
            n[i].limb = limbs;
        } else {
            n[i].limb = n[f].limb;
        }
        n[i].run = if n[i].limb == 0 { 0.0 } else { n[f].run + len(sub(n[i].p, n[f].p)) };
    }
}

#[derive(Default)]
pub struct Mesh {
    pub verts: Vec<f32>,
    pub indices: Vec<u16>,
}

/// Give of a limb at `run` heights from the trunk.
fn give(run: f32) -> f32 { (run * 2.6).min(1.3).powf(1.5) }
fn phase(limb: usize) -> f32 { (limb as f32 * 0.618_034).fract() }

impl Mesh {
    #[allow(clippy::too_many_arguments)]
    fn v(&mut self, p: V3, n: V3, u: f32, v: f32, leaf: f32, wind: [f32; 4]) {
        self.verts.extend([p[0], p[1], p[2], n[0], n[1], n[2], u, v, leaf, wind[0], wind[1], wind[2], wind[3]]);
    }
    fn count(&self) -> u16 { (self.verts.len() / STRIDE) as u16 }

    /// Wood along `path`: place, thickness, phase and give.
    fn tube(&mut self, path: &[(V3, f32, f32, f32)], sides: usize) {
        if path.len() < 2 {
            return;
        }
        let base = self.count();
        let turns = (TAU * path[0].1 * BARK).round().max(1.0);
        let mut side = unit(cross(sub(path[1].0, path[0].0), [0.31, 0.12, 0.94]));
        let mut way = 0.0;
        for (i, &(p, r, ph, gv)) in path.iter().enumerate() {
            let a = if i > 0 { p } else { path[1].0 };
            let b = if i > 0 { path[i - 1].0 } else { p };
            let mut axis = unit(sub(a, b));
            if i > 0 && i + 1 < path.len() {
                axis = unit(add(axis, unit(sub(path[i + 1].0, p))));
            }
            if i > 0 {
                way += len(sub(p, path[i - 1].0));
            }
            side = unit(sub(side, mul(axis, dot(side, axis))));
            let other = cross(axis, side);
            for k in 0..=sides {
                let (s, c) = (k as f32 / sides as f32 * TAU).sin_cos();
                let n = add(mul(side, c), mul(other, s));
                self.v(add(p, mul(n, r)), n, k as f32 / sides as f32 * turns, way * BARK, 0.0, [ph, gv, 0.0, 0.0]);
            }
        }
        let w = sides as u16 + 1;
        for i in 0..path.len() as u16 - 1 {
            for k in 0..sides as u16 {
                let a = base + i * w + k;
                self.indices.extend([a, a + 1, a + w, a + w, a + 1, a + w + 1]);
            }
        }
    }

    /// A card from `p` along `along` (its length), as wide to each side as `wide`; the picture runs from the stem outwards.
    #[allow(clippy::too_many_arguments)]
    fn sprig(&mut self, p: V3, along: V3, wide: V3, n: V3, open: f32, ph: f32, gv: f32, v: (f32, f32)) {
        let b = self.count();
        for (a, w) in [(0.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (0.0, 1.0)] {
            let q = add(p, add(mul(along, a), mul(wide, w)));
            self.v(q, n, a, if w < 0.0 { v.0 } else { v.1 }, open, [ph, gv, a, 0.0]);
        }
        self.indices.extend([b, b + 1, b + 2, b, b + 2, b + 3]);
    }

    /// A card with a clump of leaves around `p`.
    #[allow(clippy::too_many_arguments)]
    fn clump(&mut self, p: V3, x: V3, y: V3, n: V3, open: f32, ph: f32, gv: f32) {
        let b = self.count();
        for (a, w) in [(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            self.v(add(p, add(mul(x, a), mul(y, w))), n, a * 0.5 + 0.5, w * 0.5 + 0.5, open, [ph, gv, 0.5, 1.0]);
        }
        self.indices.extend([b, b + 1, b + 2, b, b + 2, b + 3]);
    }

    /// The wood of a grown tree, down to a thickness of `least`.
    fn wood(&mut self, n: &[Node], least: f32, close: bool) {
        let mut heir = vec![0usize; n.len()];
        for i in 1..n.len() {
            let f = n[i].from;
            if heir[f] == 0 || n[i].r > n[heir[f]].r {
                heir[f] = i;
            }
        }
        for i in 0..n.len() {
            if i > 0 && heir[n[i].from] == i || n[i].r < least {
                continue;
            }
            let mut path = Vec::new();
            if i == 0 {
                // Roots spread at the foot
                let r = n[0].r;
                for (y, k) in [(-0.05, 1.75), (0.0, 1.42), (0.018, 1.14)] {
                    path.push(([0.0, y, 0.0], r * k, 0.0, 0.0));
                }
            } else {
                let f = n[n[i].from];
                path.push((f.p, n[i].r.min(f.r * 0.8), phase(n[i].limb), give(f.run)));
            }
            let mut j = if i == 0 { heir[0] } else { i };
            let mut skipped = 0;
            while j != 0 {
                let m = n[j];
                let next = heir[j];
                let last = next == 0 || n[next].r < least;
                let most = if m.r > n[0].r * 0.3 { 0 } else if close { 1 } else { 3 };
                if last || skipped >= most {
                    path.push((m.p, if next == 0 { m.r * 0.5 } else { m.r }, phase(m.limb), give(m.run)));
                    skipped = 0;
                } else {
                    skipped += 1;
                }
                if last {
                    break;
                }
                j = next;
            }
            let r = path[0].1;
            let sides = match (close, r) { (true, r) if r > 0.022 => 10, (true, r) if r > 0.008 => 6, (true, _) => 3, (false, r) if r > 0.022 => 6, _ => 3 };
            self.tube(&path, sides);
        }
    }

    /// Leaves of a grown tree: sprigs on all thin wood, or `clumps` cards that stand for them.
    fn leaves(&mut self, n: &[Node], h: &Habit, rng: &mut Rng, clumps: usize) {
        let most = h.twig * h.green;
        let green: Vec<usize> = (1..n.len()).filter(|&i| n[i].r <= most && n[i].p[1] > h.mid[1] - h.half[1] * 1.15).collect();
        let open = |p: V3| {
            let q = sub(p, h.mid);
            let l = len([q[0] / h.half[0], q[1] / h.half[1], q[2] / h.half[2]]).min(1.1);
            (0.42 + 0.40 * l * l + 0.16 * (q[1] / h.half[1])).clamp(0.30, 1.0)
        };
        let outward = |p: V3| {
            let q = sub(p, h.mid);
            unit([q[0] / h.half[0], q[1] / h.half[1] + 0.35, q[2] / h.half[2]])
        };
        if clumps == 0 {
            for &i in &green {
                let m = n[i];
                let on = unit(sub(m.p, n[m.from].p));
                let tip = !n.iter().skip(i + 1).any(|c| c.from == i);
                for k in 0..if tip { h.each + 1 } else { h.each } {
                    let w = if tip && k == 0 { rng.way() } else { unit(add(rng.way(), mul(outward(m.p), 0.9))) };
                    let mut along = unit(add(mul(on, if tip && k == 0 { 2.2 } else { 0.7 }), w));
                    along[1] *= 1.0 - h.level * 0.85;
                    let along = unit(along);
                    // Leaves turn their faces up
                    let mut wide = unit(add(cross(along, [0.0, 1.0, 0.0]), mul(rng.way(), 0.55 * (1.0 - h.level))));
                    wide = unit(sub(wide, mul(along, dot(wide, along))));
                    let l = h.sprig * (0.75 + 0.5 * rng.f());
                    let face = cross(wide, along);
                    let face = if face[1] < 0.0 { mul(face, -1.0) } else { face };
                    let q = add(m.p, mul(along, -0.06 * l));
                    self.sprig(q, mul(along, l), mul(wide, l * 0.5), unit(lerp(face, outward(m.p), 0.6)), open(add(m.p, mul(along, l * 0.5))), phase(m.limb), give(m.run), (0.0, 1.0));
                }
            }
            return;
        }
        // Gather twigs into clumps: a few rounds of nearest middles
        let mut mid: Vec<V3> = (0..clumps).map(|k| n[green[(k * green.len() / clumps + k * 7) % green.len()]].p).collect();
        let mut own = vec![0usize; green.len()];
        for _ in 0..5 {
            let mut sum = vec![([0.0f32; 3], 0.0f32); mid.len()];
            for (o, &i) in own.iter_mut().zip(&green) {
                *o = (0..mid.len()).min_by(|&a, &b| len(sub(mid[a], n[i].p)).total_cmp(&len(sub(mid[b], n[i].p)))).unwrap();
                sum[*o] = (add(sum[*o].0, n[i].p), sum[*o].1 + 1.0);
            }
            for (m, s) in mid.iter_mut().zip(&sum) {
                if s.1 > 0.0 {
                    *m = mul(s.0, 1.0 / s.1);
                }
            }
        }
        for (k, m) in mid.iter().enumerate() {
            let of: Vec<usize> = green.iter().zip(&own).filter(|(_, o)| **o == k).map(|(i, _)| *i).collect();
            let Some(&first) = of.first() else { continue };
            let spread = |j: usize| (of.iter().map(|&i| (n[i].p[j] - m[j]).powi(2)).sum::<f32>() / of.len() as f32).sqrt();
            let wide = 1.45 * spread(0).hypot(spread(2)) + h.sprig * 0.95;
            let high = 1.7 * spread(1) + h.sprig * (0.85 - 0.45 * h.level);
            let (ph, gv, out, o) = (phase(n[first].limb), give(n[first].run), outward(*m), open(*m));
            let a = rng.f() * TAU;
            for t in [a, a + 1.4 + 0.3 * rng.f()] {
                let (s, c) = t.sin_cos();
                self.clump(*m, mul([c, 0.12 * rng.s(), s], wide), mul(unit([-s * 0.25, 1.0, c * 0.25]), high), out, o, ph, gv);
            }
            // Seen from above
            self.clump(add(*m, [0.0, high * 0.15, 0.0]), mul([a.cos(), 0.1, a.sin()], wide * 0.9), mul([-a.sin(), 0.1, a.cos()], wide * 0.9), out, o, ph, gv);
        }
    }

    /// Twigs of a willow hang down almost to the ground, all around it.
    fn curtains(&mut self, n: &[Node], h: &Habit, rng: &mut Rng, close: bool) {
        let ends: Vec<usize> = (1..n.len()).filter(|&i| n[i].r <= h.twig * h.green && n[i].p[1] > 0.5).collect();
        let (strands, parts) = if close { (300, 4) } else { (62, 2) };
        for k in 0..strands {
            let m = n[ends[(k * 53 + 7) % ends.len()]];
            let far = m.p[0].hypot(m.p[2]).max(1e-3);
            let out = [m.p[0] / far, 0.0, m.p[2] / far];
            let edge = smooth((far - 0.10) / 0.25);
            let long = (m.p[1] - 0.10) * (0.30 + 0.62 * rng.f()) * (0.45 + 0.55 * edge);
            let ph = phase(m.limb);
            let (mut p, a) = (m.p, rng.f() * TAU);
            let open = 0.50 + 0.45 * edge;
            for j in 0..parts {
                let t = j as f32 / parts as f32;
                // Arches over, then falls straight
                let bow = 0.75 * (1.0 - t).powi(2) * edge;
                let along = mul(unit([out[0] * bow + 0.05 * rng.s(), -1.0 + 0.7 * bow * (j == 0) as i32 as f32, out[2] * bow + 0.05 * rng.s()]), long / parts as f32);
                let wide = if close { 0.034 } else { 0.085 };
                let b = a + 0.5 * rng.s();
                self.sprig(p, mul(along, 1.08), mul([b.cos(), 0.0, b.sin()], wide), unit([out[0], 0.45, out[2]]), open, ph, give(m.run) * 0.6 + 0.5 * t, (0.0, 1.0));
                p = add(p, along);
            }
        }
        // The crown above them
        self.leaves(n, h, rng, if close { 0 } else { 10 });
    }

    /// Measures so far are in heights; a mesh is one wide.
    fn done(mut self, shape: usize) -> Mesh {
        let k = 1.0 / ASPECT[shape];
        for v in self.verts.chunks_exact_mut(STRIDE) {
            v[0] *= k;
            v[2] *= k;
            let n = unit([v[3], v[4], v[5]]);
            v[3..6].copy_from_slice(&n);
        }
        self
    }
}

/// The meshes of a shape: close by, and further off.
pub fn meshes(shape: Shape, variant: usize) -> [Mesh; 2] {
    let i = shape as usize;
    let seed = 977 + i as u32 * 131 + variant as u32 * 7919;
    let v = variant as f32 * 0.7;
    let habit = match shape {
        Shape::Broadleaf => Habit {
            bole: 0.24 + 0.05 * v, lean: 0.02 + 0.03 * v, foot: 0.030, twig: 0.0022, mid: [0.0, 0.63, 0.0], half: [0.47 - 0.03 * v, 0.38, 0.45], hollow: 0.55,
            points: 420, step: 0.042, rise: 0.22, crook: 0.38, sprig: 0.092, each: 1, green: 1.75, level: 0.15,
        },
        Shape::Acacia => Habit {
            bole: 0.26 + 0.06 * v, lean: 0.07, foot: 0.024, twig: 0.0022, mid: [0.0, 0.86, 0.0], half: [0.64, 0.11, 0.64], hollow: 0.2,
            points: 300, step: 0.05, rise: 0.05, crook: 0.40, sprig: 0.10, each: 1, green: 1.8, level: 0.85,
        },
        Shape::Mangrove => Habit {
            bole: 0.50, lean: 0.05, foot: 0.030, twig: 0.0024, mid: [0.0, 0.76, 0.0], half: [0.48, 0.23, 0.48], hollow: 0.4,
            points: 260, step: 0.05, rise: 0.08, crook: 0.45, sprig: 0.10, each: 1, green: 1.8, level: 0.3,
        },
        Shape::Giant => Habit {
            bole: 0.62, lean: 0.02, foot: 0.034, twig: 0.0017, mid: [0.0, 0.84, 0.0], half: [0.43, 0.15, 0.43], hollow: 0.35,
            points: 360, step: 0.040, rise: 0.02, crook: 0.35, sprig: 0.070, each: 2, green: 1.8, level: 0.4,
        },
        Shape::Birch => Habit {
            bole: 0.26 + 0.06 * v, lean: 0.03, foot: 0.0155, twig: 0.0016, mid: [0.0, 0.62, 0.0], half: [0.215, 0.37, 0.215], hollow: 0.30,
            points: 340, step: 0.040, rise: 0.42, crook: 0.30, sprig: 0.078, each: 2, green: 2.1, level: 0.0,
        },
        Shape::Willow => Habit {
            bole: 0.20, lean: 0.05 + 0.03 * v, foot: 0.040, twig: 0.0024, mid: [0.0, 0.74, 0.0], half: [0.40, 0.22, 0.40], hollow: 0.5,
            points: 240, step: 0.050, rise: 0.10, crook: 0.42, sprig: 0.075, each: 1, green: 1.6, level: 0.0,
        },
        Shape::Pine => Habit {
            bole: 0.50 + 0.10 * v, lean: 0.06, foot: 0.021, twig: 0.0030, mid: [0.0, 0.79 + 0.02 * v, 0.0], half: [0.30, 0.20 - 0.03 * v, 0.30], hollow: 0.35,
            points: 300, step: 0.044, rise: 0.12, crook: 0.42, sprig: 0.098, each: 3, green: 1.9, level: 0.35,
        },
        Shape::Banyan => Habit {
            bole: 0.24, lean: 0.03, foot: 0.055, twig: 0.0024, mid: [0.0, 0.72, 0.0], half: [0.60, 0.26, 0.60], hollow: 0.45,
            points: 420, step: 0.052, rise: 0.06, crook: 0.42, sprig: 0.090, each: 1, green: 1.75, level: 0.35,
        },
        _ => Habit {
            bole: 0.62, lean: 0.0, foot: 0.050, twig: 0.0040, mid: [0.0, 0.82, 0.0], half: [0.44, 0.17, 0.44], hollow: 0.5,
            points: 110, step: 0.055, rise: 0.10, crook: 0.65, sprig: 0.085, each: 1, green: 1.35, level: 0.3,
        },
    };
    let mut out = [Mesh::default(), Mesh::default()];
    match shape {
        Shape::Conifer => return [spruce(seed, true, v).done(i), spruce(seed, false, v).done(i)],
        Shape::Palm => return [palm(seed, true, v).done(i), palm(seed, false, v).done(i)],
        Shape::Cypress => return [cypress(seed, true, v).done(i), cypress(seed, false, v).done(i)],
        Shape::TreeFern => return [tree_fern(seed, true, v).done(i), tree_fern(seed, false, v).done(i)],
        Shape::Acai => return [acai(seed, true, v).done(i), acai(seed, false, v).done(i)],
        Shape::Bamboo => return [bamboo(seed, true).done(i), bamboo(seed, false).done(i)],
        _ => {}
    }
    let tree = grow(&habit, &mut Rng(seed));
    for (far, m) in out.iter_mut().enumerate() {
        let close = far == 0;
        let mut rng = Rng(seed + 5);
        let sides = if close { 7 } else { 3 };
        match shape {
            Shape::Mangrove => {
                for k in 0..if close { 13 } else { 7 } {
                    // Stilt roots arch out of the trunk into the mud
                    let (s, c) = (k as f32 * 2.4 + 0.3 * rng.f()).sin_cos();
                    let (r, y) = (0.16 + 0.17 * rng.f(), 0.18 + 0.20 * rng.f());
                    let at = |q: f32| [c * (0.012 + r * q), y * (1.0 - q.powf(2.2)) - 0.08 * q.powi(6), s * (0.012 + r * q)];
                    let path: Vec<_> = (0..=if close { 6 } else { 3 }).map(|j| (at(j as f32 / if close { 6.0 } else { 3.0 }), 0.011 - 0.002 * j as f32 / 6.0, 0.0, 0.0)).collect();
                    m.tube(&path, if close { 5 } else { 3 });
                }
            }
            Shape::Giant => {
                for k in 0..6 {
                    // Buttresses
                    let (s, c) = (k as f32 * TAU / 6.0 + 0.4 * rng.f()).sin_cos();
                    let path = [(0.15, -0.05, 0.012), (0.085, 0.045, 0.016), (0.045, 0.12, 0.016), (0.018, 0.23, 0.012)].map(|(r, y, w)| ([c * r, y, s * r], w, 0.0, 0.0));
                    m.tube(&path, sides.min(5));
                }
                for k in 0..if close { 7 } else { 2 } {
                    let (s, c) = (k as f32 * 2.1 + 0.5).sin_cos();
                    let r = 0.12 + 0.20 * rng.f();
                    let low = 0.25 + 0.3 * rng.f();
                    m.tube(&[([c * r, 0.80, s * r], 0.0022, 0.3, 0.3), ([c * r * 1.05, (0.8 + low) * 0.5, s * r], 0.0018, 0.3, 0.5), ([c * r * 0.95, low, s * r], 0.0014, 0.3, 0.8)], 3);
                }
            }
            Shape::Banyan => {
                // Roots let down from the limbs have become pillars
                let limbs: Vec<usize> = (1..tree.len()).filter(|&k| tree[k].limb > 0 && tree[k].r > habit.twig * 2.2 && tree[k].p[1] < 0.80 && tree[k].p[0].hypot(tree[k].p[2]) > 0.10).collect();
                for k in 0..if close { 26 } else { 6 } {
                    let p = tree[limbs[(k * 37 + 11) % limbs.len()]].p;
                    let w = 0.0035 + 0.010 * rng.f() * rng.f();
                    let free = k % 4 == 3;
                    let low = if free { p[1] * (0.35 + 0.3 * rng.f()) } else { -0.04 };
                    let (dx, dz) = (0.02 * rng.s(), 0.02 * rng.s());
                    let ph = phase(k);
                    let end = if free { w * 0.3 } else { w * 1.5 };
                    m.tube(&[(p, w * 0.8, ph, 0.05), ([p[0] + dx, (p[1] + low) * 0.5, p[2] + dz], w, ph, 0.03), ([p[0] + dx * 1.3, low, p[2] + dz * 1.3], end, ph, if free { 0.3 } else { 0.0 })], if close { 5 } else { 3 });
                }
                for k in 0..7 {
                    let (s, c) = (k as f32 * TAU / 7.0 + 0.5 * rng.f()).sin_cos();
                    let path = [(0.20, -0.04, 0.010), (0.11, 0.03, 0.018), (0.055, 0.10, 0.022), (0.02, 0.21, 0.018)].map(|(r, y, w)| ([c * r, y, s * r], w, 0.0, 0.0));
                    m.tube(&path, if close { 5 } else { 3 });
                }
            }
            Shape::Baobab => {
                let path = [(-0.05, 0.165), (0.0, 0.150), (0.05, 0.140), (0.18, 0.142), (0.33, 0.150), (0.46, 0.136), (0.56, 0.105), (0.625, 0.062)].map(|(y, r)| ([0.0, y, 0.0], r, 0.0, 0.0));
                m.tube(&path, if close { 16 } else { 8 });
            }
            _ => {}
        }
        let least = if close { 0.0 } else { f32::max(habit.twig * 3.4, 0.0075) };
        m.wood(&tree, least, close);
        let clumps = match shape { Shape::Broadleaf => 30, Shape::Giant => 24, Shape::Acacia => 24, Shape::Mangrove => 15, Shape::Banyan => 30, Shape::Birch => 22, _ => 16 };
        if shape == Shape::Willow {
            m.curtains(&tree, &habit, &mut rng, close);
            continue;
        }
        m.leaves(&tree, &habit, &mut rng, if close { 0 } else { clumps });
    }
    out.map(|m| m.done(i))
}

/// Branches in whorls that are shorter and steeper towards the top, sag under their weight and lift at the tips.
fn spruce(seed: u32, close: bool, v: f32) -> Mesh {
    let (mut m, mut rng) = (Mesh::default(), Rng(seed));
    let foot = 0.021;
    let trunk = |y: f32| foot * (1.0 - 0.95 * y.max(0.0)).powf(0.9) * (1.0 + 0.7 * (-y.max(0.0) * 45.0).exp());
    let steps = if close { 12 } else { 5 };
    let path: Vec<_> = [-0.05, 0.0, 0.025].into_iter().chain((1..=steps).map(|k| k as f32 / steps as f32)).map(|y: f32| ([0.004 * (y * 9.0).sin(), y, 0.004 * (y * 7.0).cos() - 0.004], trunk(y), 0.0, 0.0)).collect();
    m.tube(&path, if close { 9 } else { 5 });
    let rows = if close { 25 } else { 12 };
    let low = 0.10 + 0.06 * v;
    for k in 0..rows {
        let t = k as f32 / (rows - 1) as f32;
        let y0 = low + (0.975 - low) * t.powf(0.92);
        let count = if close { 6 } else { 5 } - (t > 0.8) as usize;
        for j in 0..count {
            let a = j as f32 / count as f32 * TAU + k as f32 * 2.4 + 0.35 * rng.s();
            let y = y0 + 0.012 * rng.s();
            let full = (0.285 - 0.035 * v) * (1.0 - y).powf(0.80) * smooth((y - low + 0.10) / 0.16) + 0.012;
            let l = full * (0.72 + 0.40 * rng.f());
            let (s, c) = a.sin_cos();
            let rise = -0.42 + 0.95 * y.powf(1.6);
            let at = |q: f32| [c * l * q, y + l * (rise * q + 0.30 * (q * q - 0.35 * q)), s * l * q];
            let gv = give(l) * 0.5;
            let ph = phase(k * 7 + j);
            if close && l > 0.05 {
                m.tube(&[(at(0.0), 0.0028 + 0.008 * l, ph, 0.0), (at(0.5), 0.0016 + 0.0035 * l, ph, gv * 0.4), (at(0.95), 0.0006, ph, gv)], 3);
            }
            let open = (0.42 + 0.35 * t + 0.2 * rng.f()).min(1.0);
            let wide0 = l * (0.40 + 0.10 * rng.f()) + 0.012;
            let rolls: &[f32] = if close { &[0.35, -0.45, 1.25] } else { &[0.30, -0.9] };
            let pieces = if close && l > 0.06 { 2 } else { 1 };
            for &roll in rolls {
                let roll = roll + 0.2 * rng.s();
                for q in 0..pieces {
                    let (q0, q1) = (q as f32 / pieces as f32 * 0.97 + 0.03, (q + 1) as f32 / pieces as f32 * 1.08);
                    let (p0, p1) = (at(q0), at(q1));
                    let flat = [-s, 0.0, c];
                    let face = unit(cross(sub(p1, p0), flat));
                    let (rs, rc) = roll.sin_cos();
                    let wide = mul(add(mul(flat, rc), mul(face, rs)), wide0);
                    let n = unit([c * 0.75, 0.62, s * 0.75]);
                    let b = m.count();
                    for (p, u, g) in [(p0, q0 / 1.08, gv * q0), (p1, q1 / 1.08, gv * q1)] {
                        m.v(sub(p, wide), n, u, 0.0, open, [ph, g, u, 0.0]);
                        m.v(add(p, wide), n, u, 1.0, open, [ph, g, u, 0.0]);
                    }
                    m.indices.extend([b, b + 1, b + 2, b + 2, b + 1, b + 3]);
                }
            }
        }
    }
    for k in 0..3 {
        let (s, c) = (k as f32 * TAU / 3.0).sin_cos();
        m.sprig([0.0, 0.93, 0.0], [0.0, 0.10, 0.0], [c * 0.022, 0.0, s * 0.022], unit([s, 0.8, -c]), 1.0, 0.0, 0.0, (0.0, 1.0));
    }
    m
}

fn smooth(x: f32) -> f32 { let t = x.clamp(0.0, 1.0); t * t * (3.0 - 2.0 * t) }

/// Feathers that rise from the heart of the crown, arch over and hang when they are old.
fn palm(seed: u32, close: bool, v: f32) -> Mesh {
    let (mut m, mut rng) = (Mesh::default(), Rng(seed));
    let bend = 0.10 + 0.08 * v;
    let steps = if close { 10 } else { 4 };
    let top = 0.72;
    let path: Vec<_> = [-0.05f32, 0.0].into_iter().chain((1..=steps).map(|k| k as f32 / steps as f32 * top)).map(|y| {
        let t = (y / top).max(0.0);
        ([bend * t.powf(1.7), y, 0.0], 0.0135 + 0.012 * (-t * 14.0).exp() + 0.004 * smooth((t - 0.93) / 0.07), 0.0, 0.0)
    }).collect();
    let head = path.last().unwrap().0;
    m.tube(&path, if close { 10 } else { 5 });
    let fronds = if close { 30 } else { 21 };
    let parts = if close { 7 } else { 3 };
    for k in 0..fronds {
        let age = k as f32 / (fronds - 1) as f32;
        let a = k as f32 * 2.399 + 0.25 * rng.s();
        let (s, c) = a.sin_cos();
        let l = 0.43 * (0.82 + 0.22 * rng.f()) * (1.0 - 0.25 * (1.0 - age).powi(3));
        let mut tilt = 1.35 - 1.75 * age + 0.15 * rng.s();
        let droop = (0.9 + 0.7 * rng.f()) / parts as f32;
        let mut p = head;
        let mut line = vec![(p, tilt)];
        for _ in 0..parts {
            p = add(p, mul([c * tilt.cos(), tilt.sin(), s * tilt.cos()], l / parts as f32));
            tilt = (tilt - droop).max(-1.45);
            line.push((p, tilt));
        }
        let (ph, open) = (phase(k), 0.95 - 0.45 * age);
        for half in [-1.0f32, 1.0] {
            let b = m.count();
            for (j, (p, tilt)) in line.iter().enumerate() {
                let u = j as f32 / parts as f32;
                let up = [-c * tilt.sin(), tilt.cos(), -s * tilt.sin()];
                // Leaflets hang from the rib
                let w = mul(unit(add(mul([-s, 0.0, c], half), mul(up, -0.55))), 0.088);
                let n = unit(add(up, mul([-s, 0.0, c], half * 0.55)));
                let g = give(l) * u * 0.55;
                m.v(*p, n, u, 0.5, open, [ph, g, 0.0, 0.0]);
                m.v(add(*p, w), n, u, 0.5 + 0.5 * half, open, [ph, g, 1.0, 0.0]);
            }
            for j in 0..parts as u16 {
                let a = b + j * 2;
                m.indices.extend([a, a + 1, a + 2, a + 2, a + 1, a + 3]);
            }
        }
    }
    m
}

/// A slender column: short shoots all around, pressed upwards.
fn cypress(seed: u32, close: bool, v: f32) -> Mesh {
    let (mut m, mut rng) = (Mesh::default(), Rng(seed));
    let steps = if close { 8 } else { 3 };
    let path: Vec<_> = std::iter::once(-0.05).chain((0..=steps).map(|k| k as f32 / steps as f32 * 0.95)).map(|y: f32| ([0.0, y, 0.0], 0.014 * (1.0 - 0.93 * y.max(0.0)), 0.0, 0.0)).collect();
    m.tube(&path, if close { 8 } else { 4 });
    let count = if close { 420 } else { 72 };
    let wide = 0.098 - 0.020 * v;
    for k in 0..count {
        let t = (k as f32 + 0.5) / count as f32;
        let y = 0.045 + 0.90 * t;
        let a = k as f32 * 2.399 + 0.3 * rng.s();
        let (s, c) = a.sin_cos();
        // Full below the middle, a point above, and a little lumpy
        let r = wide * (smooth(t / 0.10) * 0.55 + 0.45) * (1.0 - t.powf(2.2)).powf(0.75) * (0.82 + 0.26 * noise1(a * 1.3 + y * 17.0));
        let l = (0.050 + 0.030 * rng.f()) * if close { 1.0 } else { 1.7 };
        let foot = [c * r * 0.62, y - 0.012, s * r * 0.62].map(|x| if close { x } else { x * 0.94 });
        let along = mul(unit([c * 0.42, 1.0, s * 0.42]), l);
        let ph = phase(k % 9);
        for roll in if close { [0.0f32, 1.4] } else { [0.0, 1.5] } {
            let side = unit(add(mul([-s, 0.0, c], roll.cos()), mul([c, -0.42, s], roll.sin())));
            m.sprig(foot, along, mul(side, l * if close { 0.40 } else { 0.36 }), unit([c, 0.35, s]), 0.55 + 0.40 * t, ph, 0.05, (0.0, 1.0));
        }
    }
    for k in 0..3 {
        let (s, c) = (k as f32 * TAU / 3.0).sin_cos();
        m.sprig([0.0, 0.92, 0.0], [0.0, 0.085, 0.0], [c * 0.016, 0.0, s * 0.016], unit([s, 0.8, -c]), 1.0, 0.0, 0.0, (0.0, 1.0));
    }
    m
}
fn noise1(x: f32) -> f32 { (0.5 + 0.5 * x.sin()) * 0.6 + (0.5 + 0.5 * (x * 2.7 + 1.0).sin()) * 0.4 }

/// One feather of a crown, bending under its weight: where it starts, its heading, length, first slope and bend.
#[allow(clippy::too_many_arguments)]
fn feather(m: &mut Mesh, foot: V3, a: f32, l: f32, tilt: f32, bend: f32, parts: usize, wide: f32, open: f32, ph: f32) {
    let (s, c) = a.sin_cos();
    let (mut p, mut tilt) = (foot, tilt);
    let mut line = vec![(p, tilt)];
    for _ in 0..parts {
        p = add(p, mul([c * tilt.cos(), tilt.sin(), s * tilt.cos()], l / parts as f32));
        tilt = (tilt - bend / parts as f32).max(-1.45);
        line.push((p, tilt));
    }
    for half in [-1.0f32, 1.0] {
        let b = m.count();
        for (j, (p, tilt)) in line.iter().enumerate() {
            let u = j as f32 / parts as f32;
            let up = [-c * tilt.sin(), tilt.cos(), -s * tilt.sin()];
            let w = mul(unit(add(mul([-s, 0.0, c], half), mul(up, -0.30))), wide);
            let n = unit(add(up, mul([-s, 0.0, c], half * 0.40)));
            let g = give(l) * u * 0.55;
            m.v(*p, n, u, 0.5, open, [ph, g, 0.0, 0.0]);
            m.v(add(*p, w), n, u, 0.5 + 0.5 * half, open, [ph, g, 1.0, 0.0]);
        }
        for j in 0..parts as u16 {
            let a = b + j * 2;
            m.indices.extend([a, a + 1, a + 2, a + 2, a + 1, a + 3]);
        }
    }
}

/// A shaggy trunk under a wide umbrella of ferns.
fn tree_fern(seed: u32, close: bool, v: f32) -> Mesh {
    let (mut m, mut rng) = (Mesh::default(), Rng(seed));
    let top = 0.68 + 0.04 * v;
    let lean = 0.05 * v;
    let path: Vec<_> = [-0.05f32, 0.0, 0.12, 0.35, 0.6, 0.85, 1.0].iter().map(|t| ([lean * t.max(0.0).powi(2), t * top, 0.0], 0.030 + 0.020 * (-t.max(0.0) * 9.0).exp() + 0.006 * t.max(0.0), 0.0, 0.0)).collect();
    let head = path.last().unwrap().0;
    m.tube(&path, if close { 10 } else { 5 });
    let count = if close { 30 } else { 16 };
    for k in 0..count {
        let age = k as f32 / (count - 1) as f32;
        let a = k as f32 * 2.399 + 0.2 * rng.s();
        // Young ones stand up, those of last year hang around the trunk
        let (l, tilt, bend) = if age > 0.86 { (0.30, -0.75, 0.7) } else { (0.47 * (0.85 + 0.2 * rng.f()), 1.12 - 0.85 * age, 1.05 + 0.35 * rng.f()) };
        feather(&mut m, head, a, l, tilt, bend, if close { 7 } else { 3 }, 0.105, 0.95 - 0.45 * age, phase(k));
    }
    m
}

/// Slender palms out of one root, their heads apart.
fn acai(seed: u32, close: bool, v: f32) -> Mesh {
    let (mut m, mut rng) = (Mesh::default(), Rng(seed));
    let stems = if close { 6 } else { 4 };
    for k in 0..stems {
        let a = k as f32 * 2.4 + 0.5 * v;
        let (s, c) = a.sin_cos();
        let top = 0.86 * (1.0 - 0.085 * k as f32) * (0.96 + 0.06 * rng.f());
        let out = 0.035 + 0.10 * (k as f32 / stems as f32).sqrt() + 0.03 * rng.f();
        let ph = phase(k);
        let steps = if close { 7 } else { 3 };
        let path: Vec<_> = (0..=steps).map(|j| {
            let t = j as f32 / steps as f32;
            let r = 0.022 + out * t.powf(1.6);
            ([c * r, -0.03 + (top + 0.03) * t, s * r], 0.0072 - 0.0022 * t, ph, 0.25 * t * t)
        }).collect();
        let head = path.last().unwrap().0;
        m.tube(&path, if close { 7 } else { 4 });
        let count = if close { 13 } else { 7 };
        for j in 0..count {
            let age = j as f32 / (count - 1) as f32;
            feather(&mut m, head, j as f32 * 2.399 + k as f32, 0.215 * (0.85 + 0.25 * rng.f()), 1.20 - 1.05 * age, 1.35, if close { 5 } else { 2 }, 0.056, 0.95 - 0.35 * age, ph);
        }
    }
    m
}

fn bamboo(seed: u32, close: bool) -> Mesh {
    let (mut m, mut rng) = (Mesh::default(), Rng(seed));
    for k in 0..if close { 15 } else { 9 } {
        let a = k as f32 * 2.4;
        let r = 0.125 * ((k as f32 + 0.4) / if close { 15.0 } else { 9.0 }).sqrt();
        let (s, c) = a.sin_cos();
        let h = 0.74 + 0.24 * rng.f();
        let lean = 0.05 + 0.08 * rng.f();
        let ph = phase(k);
        let at = |t: f32| [c * (r + lean * t.powi(3)), h * (t - 0.05 * t.powi(6)), s * (r + lean * t.powi(3))];
        let n = if close { 8 } else { 4 };
        let path: Vec<_> = (0..=n).map(|j| j as f32 / n as f32).map(|t| (if t == 0.0 { [c * r, -0.03, s * r] } else { at(t) }, 0.0058 * (1.0 - 0.80 * t * t), ph, 0.35 * t * t)).collect();
        m.tube(&path, if close { 7 } else { 4 });
        let sprays = if close { 13 } else { 5 };
        for j in 0..sprays {
            let t = 0.40 + 0.60 * (j as f32 + rng.f() * 0.6) / sprays as f32;
            let (ws, wc) = (rng.f() * TAU).sin_cos();
            let l = if close { 0.13 } else { 0.20 } * (1.15 - 0.45 * t);
            let along = mul(unit([wc, 0.25 - 0.5 * rng.f(), ws]), l);
            for roll in [0.4f32, 1.8] {
                let wide = mul(unit([-ws * roll.cos(), roll.sin(), wc * roll.cos()]), l * 0.42);
                m.sprig(at(t.min(1.0)), along, wide, unit([wc * 0.5, 0.8, ws * 0.5]), 0.60 + 0.4 * t, ph, 0.35 * t * t, (0.0, 1.0));
            }
        }
    }
    m
}

/// Vertices without wind, as the meshes of `scatter` have them, in this format.
pub fn widen(v: &[f32]) -> Vec<f32> {
    v.chunks_exact(9).flat_map(|c| c.iter().copied().chain([0.0; 4])).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::trees::ALL;

    /// Every tree is whole, fits its photograph, and is not heavier than can be drawn.
    #[test]
    fn trees_fit_their_measure() {
        for s in ALL {
            for v in 0..VARIANTS {
                let [near, far] = meshes(s, v);
                println!("{s:?} {v}: {} and {} triangles", near.indices.len() / 3, far.indices.len() / 3);
                for (m, most) in [(&near, 5200), (&far, 720)] {
                    let n = m.verts.len() / STRIDE;
                    assert!(m.indices.len() / 3 <= most && n < 65_000 && m.indices.iter().all(|i| (*i as usize) < n), "{s:?}");
                    assert!(m.verts.iter().all(|x| x.is_finite()));
                    let (mut high, mut wide) = (0.0f32, 0.0f32);
                    for c in m.verts.chunks_exact(STRIDE) {
                        high = high.max(c[1]);
                        wide = wide.max(c[0].hypot(c[2]));
                        assert!((len([c[3], c[4], c[5]]) - 1.0).abs() < 0.01);
                    }
                    assert!((0.85..1.12).contains(&high), "{s:?} {v} is {high} high");
                    assert!((0.35..0.72).contains(&wide), "{s:?} {v} is {wide} wide");
                }
                assert!(near.indices.len() > far.indices.len() * 5 / 2);
            }
        }
    }

    /// Wood is thinner than what it grows from, and every limb hangs on the trunk.
    #[test]
    fn wood_tapers() {
        let h = Habit {
            bole: 0.24, lean: 0.02, foot: 0.03, twig: 0.0022, mid: [0.0, 0.63, 0.0], half: [0.43, 0.38, 0.43], hollow: 0.55, points: 330, step: 0.045,
            rise: 0.22, crook: 0.35, sprig: 0.1, each: 1, green: 1.7, level: 0.1,
        };
        let n = grow(&h, &mut Rng(3));
        assert!(n.len() > 200 && (n[0].r - 0.03).abs() < 1e-3, "{} {}", n.len(), n[0].r);
        assert!(n.iter().skip(1).all(|m| m.r <= n[m.from].r + 1e-6 && (m.limb == 0) == (m.run == 0.0)));
        assert!(n.iter().map(|m| m.limb).max().unwrap() >= 4);
    }
}
