//! Trees and meadow as clouds of small flat ellipses ("splats"), made from the grown shapes and not from photographs.
//!
//! Every leaf gets a place and a face of its own around the card that stood for its sprig. The splats of a model are
//! ordered so that any first part of them is spread evenly over the whole: far away a few, drawn larger, are enough.
//!
//! A splat is four words: x and y; z and half length; normal, turn around it, half width per length; and shade (of wood:
//! where around the limb it sits on the picture of the bark),
//! openness to the sky with the kind (0 wood, 1 leaf, 2 litter), phase and give in the wind.

use std::f32::consts::TAU;

use crate::tree_growth::{meshes, ASPECT, STRIDE};
use crate::trees::Shape;

/// Places run over `-REACH..REACH`, half lengths over `0..LONGEST`, both in heights of the model.
pub const REACH: f32 = 1.6;
pub const LONGEST: f32 = 0.1;

pub(crate) type V3 = [f32; 3];
pub(crate) fn add(a: V3, b: V3) -> V3 { [a[0] + b[0], a[1] + b[1], a[2] + b[2]] }
pub(crate) fn sub(a: V3, b: V3) -> V3 { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
pub(crate) fn mul(a: V3, k: f32) -> V3 { [a[0] * k, a[1] * k, a[2] * k] }
pub(crate) fn dot(a: V3, b: V3) -> f32 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
pub(crate) fn len(a: V3) -> f32 { dot(a, a).sqrt() }
pub(crate) fn unit(a: V3) -> V3 { mul(a, 1.0 / len(a).max(1e-9)) }
pub(crate) fn cross(a: V3, b: V3) -> V3 { [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]] }

pub(crate) struct Rng(pub u32);
impl Rng {
    pub fn f(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
        let w = ((self.0 >> ((self.0 >> 28) + 4)) ^ self.0).wrapping_mul(277_803_737);
        ((w >> 22) ^ w) as f32 / u32::MAX as f32
    }
    pub fn s(&mut self) -> f32 { self.f() * 2.0 - 1.0 }
}

#[derive(Clone, Copy)]
pub struct Splat {
    pub p: V3,
    pub n: V3,
    /// Way of the longer axis.
    pub t: V3,
    pub long: f32,
    pub short: f32,
    pub shade: f32,
    pub open: f32,
    pub kind: u32,
    pub phase: f32,
    pub give: f32,
}

/// Two axes that every normal has, the same in the shader (Duff et al. 2017).
fn axes(n: V3) -> (V3, V3) {
    let s = if n[2] >= 0.0 { 1.0 } else { -1.0 };
    let a = -1.0 / (s + n[2]);
    let b = n[0] * n[1] * a;
    ([1.0 + s * n[0] * n[0] * a, s * b, -s * n[0]], [b, s + n[1] * n[1] * a, -n[1]])
}

impl Splat {
    fn pack(&self) -> [u32; 4] {
        let i16 = |x: f32| ((x / REACH).clamp(-1.0, 1.0) * 32767.0).round() as i32 as u32 & 0xffff;
        let u8 = |x: f32| (x.clamp(0.0, 1.0) * 255.0).round() as u32;
        // The normal, folded onto an octahedron
        let n = mul(self.n, 1.0 / (self.n[0].abs() + self.n[1].abs() + self.n[2].abs()));
        let sg = |x: f32| if x >= 0.0 { 1.0 } else { -1.0 };
        let (ox, oy) = if n[2] >= 0.0 { (n[0], n[1]) } else { ((1.0 - n[1].abs()) * sg(n[0]), (1.0 - n[0].abs()) * sg(n[1])) };
        let (x, y) = (u8(ox * 0.5 + 0.5), u8(oy * 0.5 + 0.5));
        // Turn is measured from the axes of the normal as it will be read
        let (qx, qy) = (x as f32 / 127.5 - 1.0, y as f32 / 127.5 - 1.0);
        let z = 1.0 - qx.abs() - qy.abs();
        let m = if z >= 0.0 { [qx, qy, z] } else { [(1.0 - qy.abs()) * sg(qx), (1.0 - qx.abs()) * sg(qy), z] };
        let (a, b) = axes(unit(m));
        let turn = dot(self.t, b).atan2(dot(self.t, a)).rem_euclid(std::f32::consts::PI) / std::f32::consts::PI;
        [
            i16(self.p[0]) | i16(self.p[1]) << 16,
            i16(self.p[2]) | (((self.long / LONGEST).clamp(0.0, 1.0) * 65535.0) as u32) << 16,
            x | y << 8 | u8(turn) << 16 | u8(self.short / self.long.max(1e-9)) << 24,
            u8(self.shade) | ((self.open.clamp(0.0, 1.0) * 63.0) as u32) << 8 | self.kind << 14 | u8(self.phase.fract()) << 16 | u8(self.give / 1.5) << 24,
        ]
    }
}

/// Neighbours in space next to each other, then taken in the order of reversed bits: evenly strewn from the first on.
pub(crate) fn order(mut all: Vec<Splat>) -> Vec<Splat> {
    let spread = |x: f32| -> u64 {
        let v = ((x / REACH * 0.5 + 0.5).clamp(0.0, 1.0) * 1023.0) as u64;
        (0..10).map(|b| (v >> b & 1) << (3 * b)).sum()
    };
    all.sort_by_key(|s| spread(s.p[0]) | spread(s.p[1]) << 1 | spread(s.p[2]) << 2);
    let bits = usize::BITS - all.len().max(2).saturating_sub(1).leading_zeros();
    (0..1usize << bits).map(|i| i.reverse_bits() >> (usize::BITS - bits)).filter(|i| *i < all.len()).map(|i| all[i]).collect()
}

/// How leaves sit on a sprig, like what `tree_leaves_fs` paints, but smaller and more of them: side twigs, leaves on each, length of a twig, length and
/// half width of a leaf, how far it stands off.
fn sprig(shape: Shape) -> (usize, usize, f32, f32, f32, f32) {
    match shape {
        Shape::Acacia => (14, 7, 0.40, 0.056, 0.26, 1.15),
        Shape::Mangrove => (8, 4, 0.32, 0.135, 0.25, 0.75),
        Shape::Giant => (9, 4, 0.36, 0.130, 0.25, 0.80),
        Shape::Baobab => (8, 3, 0.32, 0.135, 0.22, 0.90),
        Shape::Bamboo => (5, 2, 0.22, 0.380, 0.065, 0.45),
        Shape::Birch => (10, 4, 0.42, 0.095, 0.34, 0.85),
        Shape::Willow => (11, 2, 0.42, 0.170, 0.115, 0.50),
        Shape::Banyan => (9, 4, 0.36, 0.125, 0.29, 0.80),
        _ => (12, 5, 0.40, 0.098, 0.29, 0.90),
    }
}

pub fn tree(shape: Shape, variant: usize) -> Vec<Splat> {
    let [mesh, _] = meshes(shape, variant);
    let k = ASPECT[shape as usize];
    let at = |i: u16| -> &[f32] { &mesh.verts[i as usize * STRIDE..][..STRIDE] };
    let place = |v: &[f32]| [v[0] * k, v[1], v[2] * k];
    let mut rng = Rng(4111 + shape as u32 * 97 + variant as u32);
    let mut out = Vec::new();

    for tri in mesh.indices.chunks_exact(3) {
        let v = [at(tri[0]), at(tri[1]), at(tri[2])];
        if v[0][8] > 0.15 {
            continue;
        }
        // Wood: evenly strewn over the bark, long along the stem
        let p = v.map(place);
        let (e1, e2) = (sub(p[1], p[0]), sub(p[2], p[0]));
        let area = len(cross(e1, e2)) * 0.5;
        let across = len(e1).min(len(sub(p[2], p[1]))).min(len(e2));
        // Canes are smooth
        let cane = matches!(shape, Shape::Bamboo);
        let short = (across * if cane { 0.45 } else { 0.55 }).clamp(0.0007, 0.0026);
        let long = short * if cane { 6.0 } else { 3.0 };
        let want = area / (std::f32::consts::PI * short * long) * 2.7;
        let count = want as usize + (rng.f() < want.fract()) as usize;
        // Bark runs along the texture's second axis
        let (du1, du2) = ([v[1][6] - v[0][6], v[1][7] - v[0][7]], [v[2][6] - v[0][6], v[2][7] - v[0][7]]);
        let det = du1[0] * du2[1] - du1[1] * du2[0];
        let stem = unit(mul(sub(mul(e2, du1[0]), mul(e1, du2[0])), det.signum()));
        for _ in 0..count {
            let (mut a, mut b) = (rng.f(), rng.f());
            if a + b > 1.0 {
                (a, b) = (1.0 - a, 1.0 - b);
            }
            let mix = |j: usize| v[0][j] + (v[1][j] - v[0][j]) * a + (v[2][j] - v[0][j]) * b;
            let q = add(p[0], add(mul(e1, a), mul(e2, b)));
            let n = unit([mix(3), mix(4), mix(5)]);
            // Plates with furrows between them
            let (u, w) = (mix(6) * 9.0, mix(7) * 5.0);
            let furrow = ((u + (w * 1.3).sin() * 0.5).fract() - 0.5).abs() * 2.0;
            let shade = if cane { 1.0 } else { 1.0 - (furrow - 0.35).max(0.0) * 1.3 };
            let q = add(q, mul(n, -0.0016 * (1.0 - shade)));
            let rough = if cane { 0.0 } else { 0.09 };
            let n = unit(add(n, [rng.s() * rough, rng.s() * rough, rng.s() * rough]));
            out.push(Splat {
                p: q, n, t: unit(sub(stem, mul(n, dot(stem, n)))), long, short, shade: mix(6).rem_euclid(1.0),
                open: 0.75, kind: 0, phase: mix(9), give: mix(10),
            });
        }
    }

    // Leaves: the cards come as two triangles each
    for six in mesh.indices.chunks_exact(6) {
        let v = [at(six[0]), at(six[1]), at(six[2])];
        if v[0][8] <= 0.15 {
            continue;
        }
        let uv = v.map(|v| [v[6], v[7]]);
        let p = v.map(place);
        let (d1, d2) = ([uv[1][0] - uv[0][0], uv[1][1] - uv[0][1]], [uv[2][0] - uv[0][0], uv[2][1] - uv[0][1]]);
        let det = d1[0] * d2[1] - d1[1] * d2[0];
        if det.abs() < 1e-9 {
            continue;
        }
        let (e1, e2) = (sub(p[1], p[0]), sub(p[2], p[0]));
        let x = mul(sub(mul(e1, d2[1]), mul(e2, d1[1])), 1.0 / det);
        let y = mul(sub(mul(e2, d1[0]), mul(e1, d2[0])), 1.0 / det);
        let on = |q: [f32; 2]| add(p[0], add(mul(x, q[0] - uv[0][0]), mul(y, q[1] - uv[0][1])));
        let (lo, hi) = (uv.iter().fold(9.0f32, |a, b| a.min(b[0])), uv.iter().fold(-9.0f32, |a, b| a.max(b[0])));
        let face = unit(cross(x, y));
        let face = if dot(face, [v[0][3], v[0][4], v[0][5]]) < 0.0 { mul(face, -1.0) } else { face };
        let size = len(x);
        // How far the card gives way to the wind at its stem and at its end
        let (g0, g1) = if uv[2][0] > uv[0][0] { (v[0][10], v[2][10]) } else { (v[2][10], v[0][10]) };
        let give = |u: f32| (g0 + (g1 - g0) * (u - lo) / (hi - lo).max(1e-3)).max(0.0);
        // A leaf that sits with its foot on `base`, moved by `off` with the twig that bears it
        let leaf = |out: &mut Vec<Splat>, rng: &mut Rng, base: [f32; 2], off: V3, ang: f32, l: f32, wide: f32, lift: f32, shade: f32| {
            let (s, c) = ang.sin_cos();
            let way = add(mul(x, c * l), mul(y, s * l));
            let long = len(way) * 0.5;
            let hang = unit(add(unit(way), mul(face, lift + 0.35 * rng.s())));
            let n = unit(add(face, add(mul(unit(x), 0.55 * rng.s()), mul(unit(y), 0.55 * rng.s()))));
            let n = unit(sub(n, mul(hang, dot(n, hang))));
            let q = add(add(on(base), mul(hang, long * 0.96)), off);
            out.push(Splat {
                p: q, n, t: hang, long, short: long * 2.0 * wide, shade: (0.24 + 0.52 * rng.f() + shade).clamp(0.05, 1.0),
                open: v[0][8], kind: 1, phase: v[0][9], give: give(base[0]),
            });
        };
        // The twig itself, from one place to another
        let twig = |out: &mut Vec<Splat>, a: V3, b: V3, thick: f32, u: f32| {
            let t = unit(sub(b, a));
            let n = unit(sub(face, mul(t, dot(face, t))));
            out.push(Splat { p: mul(add(a, b), 0.5), n, t, long: len(sub(b, a)) * 0.60, short: thick, shade: 0.35, open: 0.75, kind: 0, phase: v[0][9], give: give(u) });
        };
        if shape.look() == Shape::Palm {
            // Leaflets off both sides of the rib, bent down at half their length
            let half = uv.iter().map(|b| b[1] - 0.5).fold(0.0f32, |a, b| if b.abs() > a.abs() { b } else { a }).signum();
            let ease = |a: f32, b: f32, x: f32| { let t = ((x - a) / (b - a)).clamp(0.0, 1.0); t * t * (3.0 - 2.0 * t) };
            let count = ((hi - lo) * 60.0).round() as usize;
            for k in 0..count {
                let u = lo + (hi - lo) * (k as f32 + 0.6 * rng.f()) / count as f32;
                let tip = ease(-0.02, 0.16, u) * (1.0 - 0.80 * ease(0.50, 1.02, u)) * (0.78 + 0.22 * rng.f());
                let a = on([u, 0.5]);
                let far = sub(on([u + 0.16 * tip, 0.5 + half * 0.5 * tip]), a);
                let l = len(far);
                let hang = [0.0, -l * (0.16 + 0.16 * rng.f()), 0.0];
                let bend = add(a, mul(far, 0.52));
                let end = add(add(a, far), hang);
                let shade = 0.30 + 0.42 * rng.f();
                let side = rng.s() * 0.5;
                for (p, q, wide, s) in [(a, bend, 0.0019, 0.0), (bend, end, 0.0014, 0.12)] {
                    let t = unit(sub(q, p));
                    let n = add(face, mul(unit(cross(face, t)), side));
                    let n = unit(sub(n, mul(t, dot(n, t))));
                    out.push(Splat {
                        p: mul(add(p, q), 0.5), n, t, long: len(sub(q, p)) * 0.56, short: wide, shade: shade + s,
                        open: v[0][8], kind: 1, phase: v[0][9], give: v[0][10].max(v[2][10]),
                    });
                }
                if half > 0.0 {
                    let q = on([u + (hi - lo) / count as f32 * 1.4, 0.5]);
                    let t = unit(sub(q, a));
                    let n = unit(sub(face, mul(t, dot(face, t))));
                    out.push(Splat { p: a, n, t, long: len(sub(q, a)), short: 0.0022 * (1.15 - u), shade: 0.95, open: v[0][8], kind: 1, phase: v[0][9], give: v[0][10].max(v[2][10]) });
                }
            }
            continue;
        }
        if shape.look() == Shape::Conifer {
            // Twigs leave the branch on both sides, shorter towards its end. They are tufts of needles foot to tip, and bear
            // shoots; all bend off the card together, so that nothing hangs in the air.
            let branch = shape == Shape::Conifer;
            for k in 0..10 {
                for side in [-1.0f32, 1.0] {
                    let a0 = 0.02 + 0.093 * k as f32 + if side > 0.0 { 0.0 } else { 0.046 };
                    if a0 < lo - 0.001 || a0 >= hi {
                        continue;
                    }
                    let l = 0.50 * (1.0 - a0).max(0.0).powf(0.85) * (0.80 + 0.30 * rng.f()) + 0.04;
                    let steps = (l / 0.125).ceil() as usize;
                    let step = l / steps as f32;
                    let bend = mul(face, size * 0.30 * l * rng.s());
                    let off = |s: f32| mul(bend, (s / l).powf(1.5));
                    let at = |s: f32| [a0 + 0.70 * s, 0.5 + side * 0.714 * s];
                    let on = |s: f32| add(on(at(s)), off(s));
                    twig(&mut out, on(0.0), on(l * 0.5), 0.00045, a0);
                    for j in 0..steps {
                        let s = step * j as f32;
                        let tone = 0.25 * s / l - 0.05;
                        let (p, q) = (on(s), on(s + step * 1.12));
                        let t = unit(sub(q, p));
                        let n = unit(add(face, add(mul(unit(x), 0.5 * rng.s()), mul(unit(y), 0.5 * rng.s()))));
                        let n = unit(sub(n, mul(t, dot(n, t))));
                        let long = len(sub(q, p)) * 0.5;
                        out.push(Splat {
                            p: mul(add(p, q), 0.5), n, t, long, short: size * 0.0125, shade: (0.24 + 0.40 * rng.f() + tone).clamp(0.05, 1.0),
                            open: v[0][8], kind: 1, phase: v[0][9], give: give(a0),
                        });
                        let u = s + step * (0.3 + 0.5 * rng.f());
                        let way = if j & 1 == 0 { 1.0 } else { -1.0 };
                        let long = 0.115 * (0.75 + 0.35 * rng.f()) * (1.15 - 0.4 * u / l);
                        let turn = side * 0.795 + way * (0.55 + 0.2 * rng.f());
                        leaf(&mut out, &mut rng, at(u), off(u), turn, long, 0.11, 0.05, tone + 0.04);
                    }
                }
            }
            // The branch is clothed as well, down to its foot where it is but a twig
            let from = if branch { 0.42 } else { 0.0 };
            for j in 0..11 {
                let u = 0.96 * (j as f32 + 0.5) / 11.0;
                if u < from || u < lo || u >= hi {
                    continue;
                }
                let way = if j & 1 == 0 { 1.0 } else { -1.0 };
                let turn = way * (0.30 + 0.25 * rng.f()) * (1.0 - u * u * 0.7);
                leaf(&mut out, &mut rng, [u, 0.5], [0.0; 3], turn, 0.13, 0.10, 0.10, 0.12 * u);
            }
            if !branch {
                twig(&mut out, on([0.0, 0.5]), on([0.5, 0.5]), 0.0009, 0.0);
                twig(&mut out, on([0.5, 0.5]), on([0.97, 0.5]), 0.0006, 0.5);
            }
            continue;
        }
        let (twigs, leaves, reach, l, wide, spread) = sprig(shape);
        // The stem of the sprig bends a little to one side, and each of its twigs too
        let bow = mul(face, size * 0.14 * rng.s());
        let stem = |u: f32| mul(bow, u * u);
        for j in 0..3 {
            let (a, b) = (j as f32 * 0.29, (j + 1) as f32 * 0.29);
            twig(&mut out, add(on([a, 0.5]), stem(a)), add(on([b, 0.5]), stem(b)), 0.0009 - 0.0002 * j as f32, a);
        }
        for k in 0..twigs {
            let t = (k as f32 + 0.5) / twigs as f32;
            let side = if k & 1 == 0 { 1.0 } else { -1.0 };
            let a = side * (0.95 - 0.60 * t) + 0.15 * rng.s();
            let r = reach * (1.0 - 0.62 * t) * (0.55 + 0.45 * (t * 4.0).min(1.0));
            let (s, c) = a.sin_cos();
            let b = [0.03 + 0.80 * t, 0.5];
            let bend = mul(face, size * 0.15 * rng.s());
            let off = |u: f32| add(stem(b[0]), mul(bend, (u / r).powf(1.4)));
            twig(&mut out, add(on(b), off(0.0)), add(on([b[0] + c * r, b[1] + s * r]), off(r)), 0.0005, b[0]);
            for j in 0..leaves {
                let u = (j as f32 + 0.8) / leaves as f32 * r;
                for q in [-1.0f32, 1.0] {
                    let turn = a + q * spread + 0.25 * rng.s();
                    let l = l * (0.75 + 0.4 * rng.f());
                    leaf(&mut out, &mut rng, [b[0] + c * u, b[1] + s * u], off(u), turn, l, wide, 0.0, 0.0);
                }
            }
            leaf(&mut out, &mut rng, [b[0] + c * r, b[1] + s * r], off(r), a, l, wide, 0.0, 0.08);
        }
    }
    order(out)
}

/// A square of meadow and forest floor, as wide as it is counted high: blades, broad leaves, and fallen ones.
pub fn meadow(variant: usize) -> Vec<Splat> {
    let mut rng = Rng(77 + variant as u32 * 31);
    let mut out = Vec::new();
    let tufts: Vec<(f32, f32, f32)> = (0..60).map(|_| (rng.s() * 0.5, rng.s() * 0.5, rng.f())).collect();
    for i in 0..5200 {
        let (tx, tz, tall) = tufts[i % tufts.len()];
        let r = 0.13 * rng.f().sqrt();
        let (s, c) = (rng.f() * TAU).sin_cos();
        let wrap = |x: f32| (x + 1.5).rem_euclid(1.0) - 0.5;
        let mut p = [wrap(tx + r * c), 0.0, wrap(tz + r * s)];
        let h = (0.030 + 0.075 * tall) * (0.5 + 0.6 * rng.f());
        let (bs, bc) = (rng.f() * TAU).sin_cos();
        let mut lean = 0.10 + 0.25 * rng.f();
        let shade = 0.25 + 0.55 * rng.f();
        for j in 0..3 {
            let way = [bc * lean.sin(), lean.cos(), bs * lean.sin()];
            let next = add(p, mul(way, h / 3.0));
            let n = unit([bc * lean.cos(), -lean.sin(), bs * lean.cos()]);
            out.push(Splat {
                p: mul(add(p, next), 0.5), n: mul(n, -1.0), t: way, long: h / 6.0 * 1.25, short: 0.0011 * (1.25 - 0.35 * j as f32),
                shade: (shade + 0.14 * j as f32).min(1.0), open: 0.45 + 0.25 * j as f32, kind: 1, phase: tall, give: 0.25 * (j as f32 + 0.5) / 2.5,
            });
            p = next;
            lean += 0.30 + 0.35 * rng.f();
        }
    }
    for i in 0..6400 {
        let fallen = i % 4 != 0;
        let a = rng.f() * TAU;
        let l = if fallen { 0.0085 + 0.0075 * rng.f() } else { 0.006 + 0.005 * rng.f() };
        let n = unit([0.55 * rng.s(), 1.0, 0.55 * rng.s()]);
        let t = [a.cos(), 0.0, a.sin()];
        out.push(Splat {
            p: [rng.s() * 0.5, if fallen { 0.002 + 0.004 * rng.f() } else { 0.012 + 0.03 * rng.f() }, rng.s() * 0.5],
            n, t: unit(sub(t, mul(n, dot(t, n)))), long: l, short: l * 0.55, shade: rng.f(), open: if fallen { 0.55 } else { 0.8 },
            kind: if fallen { 2 } else { 1 }, phase: rng.f(), give: 0.0,
        });
    }
    order(out)
}

/// Arches out of `mid`: a rib with leaflets on both sides that get shorter towards the tip and leave light between them.
#[allow(clippy::too_many_arguments)]
fn frond(out: &mut Vec<Splat>, rng: &mut Rng, mid: V3, yaw: f32, l: f32, lift: f32, count: usize, fill: f32, tone: f32, give: f32) {
    let (s, c) = yaw.sin_cos();
    let at = |u: f32| add(mid, [c * l * u, l * lift * (u - 0.95 * u * u) + 0.004, s * l * u]);
    let step = 1.0 / (count + 1) as f32;
    let tone = tone + 0.12 * rng.s();
    for j in 0..count {
        let u = (j + 1) as f32 * step;
        let (p, along) = (at(u), unit(sub(at(u + 0.05), at(u))));
        out.push(Splat { p, n: unit(cross(along, [-s, 0.0, c])), t: along, long: l * step * 0.75, short: 0.006 * l * (1.2 - u), shade: 0.05, open: 0.6, kind: 1, phase: 0.6, give: give * u });
        let reach = if fill > 1.0 { 0.128 } else { 0.104 } * l * ((u * 3.4).min(1.0) * (1.0 - 0.94 * u)).powf(0.75);
        for side in [-1.0f32, 1.0] {
            let way = unit(add(add(mul([-s, 0.0, c], side), mul(along, 0.35 + 0.1 * rng.s())), [0.0, -0.22 + 0.12 * rng.s(), 0.0]));
            let n = unit(cross(along, way));
            let n = if n[1] < 0.0 { mul(n, -1.0) } else { n };
            out.push(Splat { p: add(p, mul(way, reach)), n, t: way, long: reach, short: (l * step * fill).min(reach * if fill > 1.0 { 0.9 } else { 0.45 }), shade: (tone + 0.28 * (u - 0.4) + 0.14 * rng.s()).clamp(0.0, 1.0), open: 0.45 + 0.5 * u, kind: 1, phase: 0.6, give: give * u });
        }
    }
}

/// A fern that stands by itself, about as wide as it is said to be high.
pub fn fern() -> Vec<Splat> {
    let mut rng = Rng(977);
    let mut out = Vec::new();
    for k in 0..13 {
        let inner = k >= 9;
        let yaw = k as f32 * 2.39996 + 0.3 * rng.s();
        let l = if inner { 0.50 } else { 0.80 } * (0.85 + 0.3 * rng.f());
        let lift = if inner { 2.9 } else { 1.7 } + 0.4 * rng.s();
        frond(&mut out, &mut rng, [0.0; 3], yaw, l, lift, 25, 0.40, 0.42, 0.25);
    }
    order(out)
}

/// A blade from `foot` that bends over in `pieces`; tells where it ends.
#[allow(clippy::too_many_arguments)]
fn stalk(out: &mut Vec<Splat>, rng: &mut Rng, foot: V3, yaw: f32, h: f32, wide: f32, lean0: f32, bend: f32, pieces: usize, shade: f32, taper: f32) -> V3 {
    let (s, c) = yaw.sin_cos();
    let (mut p, mut lean, phase, twist) = (foot, lean0, rng.f(), 0.5 * rng.s());
    for j in 0..pieces {
        let q = (j as f32 + 0.5) / pieces as f32;
        let way = [c * lean.sin(), lean.cos(), s * lean.sin()];
        let next = add(p, mul(way, h / pieces as f32));
        let n = add([-c * lean.cos(), lean.sin(), -s * lean.cos()], mul([-s, 0.0, c], twist));
        let n = unit(sub(n, mul(way, dot(n, way))));
        out.push(Splat { p: mul(add(p, next), 0.5), n, t: way, long: h / pieces as f32 * 0.62, short: wide * (1.05 - taper * q * q), shade: (shade + 0.15 * q).min(1.0), open: 0.35 + 0.65 * q, kind: 1, phase, give: 0.25 * q });
        p = next;
        lean = (lean + bend / pieces as f32 * (0.5 + q)).min(2.5);
    }
    p
}

/// The kinds of `gpu_wild::SPLATTED` in turn, of unit height: shrub, fern, banana, gold grass, beach grass, reed, cattail, flowers.
pub fn wild(kind: usize) -> Vec<Splat> {
    let mut rng = Rng(1811 + kind as u32 * 97);
    let mut out = Vec::new();
    let round = |rng: &mut Rng, wide: f32| {
        let (s, c) = (rng.f() * TAU).sin_cos();
        let r = wide * rng.f().sqrt();
        [r * c, 0.0, r * s]
    };
    match kind {
        0 => return bush(),
        1 => return fern(),
        2 => {
            for k in 0..40 {
                let (s, c) = (k as f32 * 2.39996).sin_cos();
                let y = 0.54 * (k as f32 + 0.5) / 40.0;
                out.push(Splat { p: [0.036 * c, y, 0.036 * s], n: [c, 0.0, s], t: [0.0, 1.0, 0.0], long: 0.075, short: 0.024, shade: 0.12 + 0.3 * rng.f(), open: 0.6, kind: 1, phase: 0.2, give: 0.02 });
            }
            for k in 0..10 {
                let yaw = k as f32 * 2.39996 + 0.3 * rng.s();
                let young = k as f32 / 10.0;
                let (l, lift) = (0.74 - 0.16 * young + 0.05 * rng.s(), 1.1 + 1.9 * young);
                frond(&mut out, &mut rng, [0.0, 0.50 + 0.05 * young, 0.0], yaw, l, lift, 42, 1.05, 0.50 + 0.2 * young, 0.22);
            }
        }
        3 | 4 => {
            for _ in 0..110 {
                let foot = round(&mut rng, 0.17);
                let yaw = foot[2].atan2(foot[0]) + 0.8 * rng.s();
                let (h, lean, bend) = (0.55 + 0.55 * rng.f(), 0.05 + 1.4 * foot[0].hypot(foot[2]) + 0.15 * rng.f(), 0.3 + 0.9 * rng.f());
                let (wide, shade) = (0.0035 + 0.0025 * rng.f(), 0.25 + 0.45 * rng.f());
                let top = stalk(&mut out, &mut rng, foot, yaw, h, wide, lean, bend, 7, shade, 0.8);
                if kind == 3 && rng.f() < 0.35 {
                    for j in 0..6 {
                        let a = j as f32 * 2.4;
                        out.push(Splat { p: add(top, [0.008 * a.cos(), -0.016 * j as f32, 0.008 * a.sin()]), n: unit([a.cos(), 0.4, a.sin()]), t: unit(sub([0.3 * a.cos(), 1.0, 0.3 * a.sin()], mul(unit([a.cos(), 0.4, a.sin()]), dot([0.3 * a.cos(), 1.0, 0.3 * a.sin()], unit([a.cos(), 0.4, a.sin()]))))), long: 0.017, short: 0.0045, shade: 0.95, open: 1.0, kind: 1, phase: 0.5, give: 0.25 });
                    }
                }
            }
        }
        5 | 6 => {
            for k in 0..26 {
                let foot = round(&mut rng, 0.30);
                let yaw = rng.f() * TAU;
                let h = 0.70 + 0.30 * rng.f();
                let shade = 0.30 + 0.3 * rng.f();
                let top = stalk(&mut out, &mut rng, foot, yaw, h, 0.0035, 0.05, 0.12, 7, shade, 0.3);
                for j in 0..5 {
                    let at = add(foot, mul(sub(top, foot), 0.12 + 0.15 * j as f32));
                    let l = 0.30 + 0.16 * rng.f();
                    let bend = 1.0 + 0.8 * rng.f();
                    stalk(&mut out, &mut rng, at, yaw + j as f32 * 2.6, l, 0.0060, 0.28, bend, 5, shade, 0.85);
                }
                if kind == 5 {
                    // A plume that hangs to one side
                    for j in 0..26 {
                        let u = j as f32 / 26.0;
                        let (a, w) = (j as f32 * 2.4, 0.030 * (1.0 - u) + 0.006);
                        let p = add(top, [yaw.cos() * 0.05 * u + w * a.cos(), 0.16 * u - 0.05, yaw.sin() * 0.05 * u + w * a.sin()]);
                        let n = unit([a.cos(), 0.3, a.sin()]);
                        let t = [0.3 * a.cos(), 1.0, 0.3 * a.sin()];
                        out.push(Splat { p, n, t: unit(sub(t, mul(n, dot(t, n)))), long: 0.022, short: 0.0055, shade: 0.2 + 0.2 * rng.f(), open: 1.0, kind: 2, phase: 0.5, give: 0.25 });
                    }
                } else if k % 2 == 0 {
                    for j in 0..18 {
                        let (s, c) = (j as f32 * 2.4).sin_cos();
                        out.push(Splat { p: add(top, [0.010 * c, -0.13 + 0.11 * j as f32 / 18.0, 0.010 * s]), n: [c, 0.0, s], t: [0.0, 1.0, 0.0], long: 0.018, short: 0.009, shade: 0.05, open: 1.0, kind: 2, phase: 0.5, give: 0.25 });
                    }
                }
            }
        }
        _ => {
            for _ in 0..34 {
                let foot = round(&mut rng, 0.60);
                let (yaw, h, shade) = (rng.f() * TAU, 0.55 + 0.45 * rng.f(), 0.3 + 0.3 * rng.f());
                let top = stalk(&mut out, &mut rng, foot, yaw, h, 0.0045, 0.06, 0.25, 7, shade, 0.3);
                for j in 0..7 {
                    let at = add(foot, mul(sub(top, foot), 0.04 + 0.11 * j as f32));
                    let l = 0.20 - 0.018 * j as f32;
                    stalk(&mut out, &mut rng, at, yaw + j as f32 * 2.4, l, 0.012, 0.55, 0.9, 2, shade, 0.9);
                }
                let (r, tone, tilt) = (0.042 + 0.022 * rng.f(), 0.60 + 0.35 * rng.f(), [0.35 * rng.s(), 1.0, 0.35 * rng.s()]);
                let up = unit(tilt);
                let e = unit(cross(up, [0.0, 0.1, 1.0]));
                for j in 0..14 {
                    let inner = j >= 8;
                    let (s, c) = (if inner { (j - 8) as f32 * TAU / 6.0 + 0.4 } else { j as f32 * TAU / 8.0 }).sin_cos();
                    let way = add(mul(e, c), mul(cross(up, e), s));
                    let (r, cup) = if inner { (r * 0.62, 0.75) } else { (r, 0.28) };
                    let t = unit(add(way, mul(up, cup)));
                    out.push(Splat { p: add(top, mul(t, r)), n: unit(sub(up, mul(t, dot(up, t)))), t, long: r, short: r * 0.42, shade: (tone + 0.05 * rng.s()).clamp(0.57, 1.0), open: 1.0, kind: 2, phase: 0.5, give: 0.25 });
                }
                out.push(Splat { p: add(top, mul(up, 0.006)), n: up, t: e, long: r * 0.26, short: r * 0.26, shade: 0.52, open: 1.0, kind: 2, phase: 0.5, give: 0.25 });
            }
        }
    }
    order(out)
}

/// A shrub of unit height: many stems from one root, and leaves on twigs all around them.
pub fn bush() -> Vec<Splat> {
    let mut rng = Rng(1361);
    let mut out = Vec::new();
    for k in 0..14 {
        let yaw = k as f32 * 2.39996 + 0.4 * rng.s();
        let (s, c) = yaw.sin_cos();
        let mut lean = 0.12 + 0.95 * ((k as f32 + 0.5) / 14.0).sqrt() + 0.1 * rng.s();
        let l = (0.98 - 0.32 * lean) * (0.82 + 0.25 * rng.f());
        let mut p = [0.05 * c, 0.0, 0.05 * s];
        let phase = rng.f();
        for j in 0..7 {
            let u = (j as f32 + 0.5) / 7.0;
            let way = unit([c * lean.sin() + 0.14 * rng.s(), lean.cos(), s * lean.sin() + 0.14 * rng.s()]);
            let next = add(p, mul(way, l / 7.0));
            let mid = mul(add(p, next), 0.5);
            for q in 0..3 {
                let (sq, cq) = (q as f32 * TAU / 3.0).sin_cos();
                let side = unit(cross(way, [s, 0.05, -c]));
                let n = unit(add(mul(side, cq), mul(cross(way, side), sq)));
                let w = 0.011 * (1.25 - u);
                out.push(Splat { p: add(mid, mul(n, w * 0.6)), n, t: way, long: l / 7.0 * 0.6, short: w, shade: q as f32 / 3.0, open: 0.5, kind: 0, phase, give: 0.3 * u });
            }
            lean *= 0.94;
            p = next;
            if j < 1 {
                continue;
            }
            for _ in 0..3 {
                let a = rng.f() * TAU;
                let twig = unit(add([a.cos(), 0.35 + 0.4 * rng.s(), a.sin()], mul(way, 0.5)));
                let len_ = 0.13 + 0.09 * rng.f();
                for m in 0..12 {
                    let v = (m as f32 + 1.0) / 12.0;
                    let b = m as f32 * 2.4;
                    let side = unit(cross(twig, [0.3, 1.0, 0.2]));
                    let off = add(mul(side, b.cos()), mul(cross(twig, side), b.sin()));
                    let dir = unit(add(mul(twig, 0.7), off));
                    let long = 0.026 + 0.012 * rng.f();
                    let at = add(add(mid, mul(twig, len_ * v)), mul(dir, long));
                    let at = [at[0], at[1].max(0.03), at[2]];
                    let from = sub(at, [0.0, 0.35, 0.0]);
                    let n = unit(add(add(mul(unit(from), 0.8), [0.0, 0.55, 0.0]), [0.5 * rng.s(), 0.4 * rng.s(), 0.5 * rng.s()]));
                    let t = unit(sub(dir, mul(n, dot(n, dir))));
                    let far = (len(from) / 0.62).min(1.0);
                    out.push(Splat { p: at, n, t, long, short: long * 0.46, shade: 0.25 + 0.55 * rng.f(), open: 0.15 + 0.85 * far * far, kind: 1, phase, give: 0.3 * u + 0.1 * v });
                }
            }
        }
    }
    order(out)
}

/// A round patch of what grows low, one wide and denser in the middle, so that patches laid over each other show no seams.
/// 0 and 1 are meadows, 2 and 3 the floor of a forest. Of kind 2 is what has fallen, and from shade 0.5 on petals.
pub fn undergrowth(variant: usize) -> Vec<Splat> {
    let mut rng = Rng(531 + variant as u32 * 77);
    let mut out: Vec<Splat> = Vec::new();
    let spot = |rng: &mut Rng, wide: f32| {
        let (s, c) = (rng.f() * TAU).sin_cos();
        let r = wide * rng.f().powf(0.62);
        [r * c, 0.0, r * s]
    };
    let one = |p: V3, n: V3, t: V3, long: f32, short: f32, shade: f32, open: f32, kind: u32, phase: f32, give: f32| {
        Splat { p, n, t: unit(sub(t, mul(n, dot(t, n)))), long, short, shade, open, kind, phase, give }
    };
    // Bent over in as many pieces as it takes
    let blade = |out: &mut Vec<Splat>, rng: &mut Rng, foot: V3, h: f32, wide: f32, lean0: f32, bend: f32, pieces: usize, shade: f32| {
        let (s, c) = (rng.f() * TAU).sin_cos();
        let (mut p, mut lean, phase) = (foot, lean0, rng.f());
        let twist = 0.6 * rng.s();
        for j in 0..pieces {
            let q = (j as f32 + 0.5) / pieces as f32;
            let way = [c * lean.sin(), lean.cos(), s * lean.sin()];
            let next = add(p, mul(way, h / pieces as f32));
            let n = add([-c * lean.cos(), lean.sin(), -s * lean.cos()], mul([-s, 0.0, c], twist));
            let n = unit(sub(n, mul(way, dot(n, way))));
            out.push(one(mul(add(p, next), 0.5), n, way, h / pieces as f32 * 0.62, wide * (1.1 - 0.75 * q * q), (shade + 0.12 * q).min(1.0), 0.4 + 0.6 * q, 1, phase, 0.030 * q));
            p = next;
            lean = (lean + bend / pieces as f32 * (0.6 + 0.8 * q)).min(2.4);
        }
        p
    };
    let (tufts, blades, tall) = [(95, 13, 0.21), (80, 11, 0.15), (26, 8, 0.10), (16, 7, 0.09)][variant];
    for _ in 0..tufts {
        let mid = spot(&mut rng, 0.72);
        let h = tall * (0.55 + 0.75 * rng.f());
        let tone = 0.20 + 0.45 * rng.f();
        for _ in 0..blades {
            let foot = add(mid, mul(spot(&mut rng, 0.055), 1.0));
            let (lean, bend) = (0.08 + 0.32 * rng.f(), 0.4 + 1.1 * rng.f());
            let h = h * (0.5 + 0.6 * rng.f());
            let (wide, shade) = (0.0012 + 0.0011 * rng.f(), tone + 0.2 * rng.f());
            blade(&mut out, &mut rng, foot, h, wide, lean, bend, 3, shade);
        }
    }
    // Stalks that bear seeds
    for _ in 0..[26, 34, 0, 0][variant] {
        let foot = spot(&mut rng, 0.7);
        let h = 0.20 + 0.12 * rng.f();
        let bend = 0.25 + 0.3 * rng.f();
        let top = blade(&mut out, &mut rng, foot, h, 0.0006, 0.10, bend, 3, 0.75);
        for k in 0..7 {
            let a = k as f32 * 2.4;
            let n = unit([a.cos(), 0.4, a.sin()]);
            out.push(one(add(top, [0.004 * a.cos(), -0.007 * k as f32, 0.004 * a.sin()]), n, [0.3 * a.cos(), 1.0, 0.3 * a.sin()], 0.0065, 0.0019, 0.95, 1.0, 1, 0.5, 0.030));
        }
    }
    // Low herbs: rosettes of three to seven leaves
    for _ in 0..[95, 170, 120, 190][variant] {
        let mid = spot(&mut rng, 0.75);
        let (count, l, y) = (3 + (rng.f() * 4.9) as usize, 0.010 + 0.013 * rng.f(), 0.012 + 0.045 * rng.f());
        let (turn, tone) = (rng.f() * TAU, 0.10 + 0.50 * rng.f());
        for k in 0..count {
            let (s, c) = (turn + k as f32 * TAU / count as f32 + 0.3 * rng.s()).sin_cos();
            let n = unit([-0.35 * c + 0.2 * rng.s(), 1.0, -0.35 * s + 0.2 * rng.s()]);
            out.push(one(add(mid, [c * l, y, s * l]), n, [c, 0.35, s], l, l * 0.52, tone + 0.12 * rng.f(), 0.7, 1, 0.3, 0.002));
        }
    }
    // Ferns: fronds that arch out of one heart, leaflets getting shorter towards the tip
    for _ in 0..[0, 0, 4, 2][variant] {
        let mid = spot(&mut rng, 0.55);
        let (size, tone) = (0.16 + 0.10 * rng.f(), 0.25 + 0.25 * rng.f());
        for k in 0..8 {
            let yaw = k as f32 * TAU / 8.0 + 0.35 * rng.s();
            let (l, lift) = (size * (0.8 + 0.35 * rng.f()), 1.15 + 0.35 * rng.s());
            frond(&mut out, &mut rng, mid, yaw, l, lift, 19, 0.40, tone, 0.10);
        }
    }
    // Seedlings of the trees above
    for _ in 0..[0, 1, 4, 5][variant] {
        let foot = spot(&mut rng, 0.6);
        let h = 0.10 + 0.16 * rng.f();
        let tone = 0.35 + 0.3 * rng.f();
        blade(&mut out, &mut rng, foot, h, 0.0012, 0.05, 0.15, 3, 0.05);
        for k in 0..14 {
            let (s, c) = (k as f32 * 2.4).sin_cos();
            let u = 0.35 + 0.65 * k as f32 / 13.0;
            let r = 0.030 * (1.35 - u);
            let n = unit([0.3 * c + 0.3 * rng.s(), 1.0, 0.3 * s + 0.3 * rng.s()]);
            out.push(one(add(foot, [c * r * 1.4, h * u, s * r * 1.4]), n, [c, 0.1, s], r, r * 0.45, tone + 0.2 * rng.f(), 0.9, 1, 0.4, 0.020 * u));
        }
    }
    for _ in 0..[13, 20, 0, 3][variant] {
        let foot = spot(&mut rng, 0.68);
        let h = 0.09 + 0.13 * rng.f();
        let top = blade(&mut out, &mut rng, foot, h, 0.0007, 0.06, 0.25, 3, 0.4);
        let (r, shade) = (0.0048 + 0.0030 * rng.f(), 0.62 + 0.36 * rng.f());
        for k in 0..6 {
            let (s, c) = (k as f32 * TAU / 6.0).sin_cos();
            out.push(one(add(top, [c * r, 0.0, s * r]), unit([-0.35 * c, 1.0, -0.35 * s]), [c, 0.35, s], r, r * 0.55, shade, 1.0, 2, 0.5, 0.030));
        }
        out.push(one(add(top, [0.0, 0.0012, 0.0]), [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], r * 0.42, r * 0.42, 0.52, 1.0, 2, 0.5, 0.030));
    }
    for _ in 0..[0, 0, 1500, 1700][variant] {
        let p = spot(&mut rng, 0.78);
        let a = rng.f() * TAU;
        let l = 0.012 + 0.014 * rng.f();
        let n = unit([0.45 * rng.s(), 1.0, 0.45 * rng.s()]);
        out.push(one(add(p, [0.0, 0.003 + 0.006 * rng.f(), 0.0]), n, [a.cos(), 0.0, a.sin()], l, l * (0.35 + 0.25 * rng.f()), 0.49 * rng.f(), 0.55, 2, rng.f(), 0.0));
    }
    order(out)
}

/// All that a drawing needs of a model: its mean size, then the packed splats.
pub fn bytes(splats: &[Splat]) -> Vec<u8> {
    std::iter::once(grain(splats).to_bits()).chain(pack(splats)).flat_map(u32::to_le_bytes).collect()
}

pub fn pack(splats: &[Splat]) -> Vec<u32> {
    splats.iter().flat_map(|s| s.pack()).collect()
}

/// Mean half length and half width, for choosing how many splats a distance needs.
pub fn grain(splats: &[Splat]) -> f32 {
    (splats.iter().map(|s| s.long * s.short).sum::<f32>() / splats.len().max(1) as f32).sqrt()
}

/// Texels across a photograph of a tree, sides it is taken from and heights of the camera (degrees), as `tree_impostors.rs` lays them out.
pub const PHOTO: usize = 128;
pub const PHOTO_SIDES: usize = 4;
pub const PHOTO_ELEVATIONS_DEG: [f32; 4] = [0.0, 25.0, 50.0, 80.0];
/// Half of the width of a photograph, in heights of the tree.
const PHOTO_HALF: f32 = 0.75;

/// Photographs of a tree for the far distance, two pictures of four bytes a texel: shade, openness, leaf or bark, coverage; and
/// the normal of the crown in the frame of the card with the height. All multiplied by the coverage.
pub fn photographs(all: &[Splat]) -> Vec<u8> {
    const FINE: usize = 3;
    let n = PHOTO * FINE;
    let wide = PHOTO * PHOTO_SIDES;
    let mut out = vec![0u8; wide * PHOTO * PHOTO_ELEVATIONS_DEG.len() * 8];
    let half = out.len() / 2;
    let k = n as f32 * 0.5 / PHOTO_HALF;
    for (row, elevation) in PHOTO_ELEVATIONS_DEG.iter().enumerate() {
        let (se, ce) = elevation.to_radians().sin_cos();
        for side in 0..PHOTO_SIDES {
            let (sa, ca) = (side as f32 * TAU / 4.0 + 0.4).sin_cos();
            // Across the card, up it, and towards the camera
            let seen = |v: V3| {
                let (x, z) = (ca * v[0] - sa * v[2], sa * v[0] + ca * v[2]);
                [x, v[1] * ce - z * se, v[1] * se + z * ce]
            };
            let mut found = vec![(f32::MIN, u32::MAX); n * n];
            // Twigs are too thin for a photograph, and would only pale the leaves (`isTwig` in forest.wgsl)
            for (i, s) in all.iter().enumerate().filter(|(_, s)| s.kind != 0 || s.long <= 8.0 * s.short) {
                let q = seen(sub(s.p, [0.0, 0.5, 0.0]));
                let (c, a, b) = ([q[0] * k + n as f32 * 0.5, q[1] * k + n as f32 * 0.5], mul(seen(s.t), s.long * k), mul(seen(cross(s.n, s.t)), s.short * k));
                let (xx, yy, xy) = (a[0] * a[0] + b[0] * b[0] + 0.12, a[1] * a[1] + b[1] * b[1] + 0.12, a[0] * a[1] + b[0] * b[1]);
                let det = xx * yy - xy * xy;
                let (rx, ry) = (xx.sqrt(), yy.sqrt());
                let range = |c: f32, r: f32| ((c - r - 0.5).ceil().max(0.0) as usize, ((c + r - 0.5).floor() as i32).min(n as i32 - 1));
                let ((x0, x1), (y0, y1)) = (range(c[0], rx), range(c[1], ry));
                for y in y0 as i32..=y1 {
                    for x in x0 as i32..=x1 {
                        let (dx, dy) = (x as f32 + 0.5 - c[0], y as f32 + 0.5 - c[1]);
                        let at = &mut found[y as usize * n + x as usize];
                        if q[2] > at.0 && dx * dx * yy + dy * dy * xx - 2.0 * dx * dy * xy <= det {
                            *at = (q[2], i as u32);
                        }
                    }
                }
            }
            // What lies deeper than its surroundings is darker: averaged leaves would look like a smooth ball
            let mut table = vec![(0.0f32, 0.0f32); (n + 1) * (n + 1)];
            for y in 0..n {
                let mut line = (0.0, 0.0);
                for x in 0..n {
                    let q = found[y * n + x];
                    if q.1 != u32::MAX {
                        line = (line.0 + q.0, line.1 + 1.0);
                    }
                    let above = table[y * (n + 1) + x + 1];
                    table[(y + 1) * (n + 1) + x + 1] = (above.0 + line.0, above.1 + line.1);
                }
            }
            let around = |x: usize, y: usize| {
                let r = 13;
                let (x0, y0, x1, y1) = (x.saturating_sub(r), y.saturating_sub(r), (x + r).min(n), (y + r).min(n));
                let [a, b, c, d] = [(x1, y1), (x0, y1), (x1, y0), (x0, y0)].map(|(x, y)| table[y * (n + 1) + x]);
                (a.0 - b.0 - c.0 + d.0) / (a.1 - b.1 - c.1 + d.1).max(1.0)
            };
            for y in 0..PHOTO {
                for x in 0..PHOTO {
                    let mut sum = [0.0f32; 8];
                    for j in 0..FINE * FINE {
                        let (fx, fy) = (x * FINE + j % FINE, y * FINE + j / FINE);
                        let (deep, i) = found[fy * n + fx];
                        let Some(s) = all.get(i as usize) else { continue };
                        let face = seen(s.n);
                        let face = if face[2] < 0.0 { mul(face, -1.0) } else { face };
                        let leaf = s.kind == 1;
                        let pit = (1.0 + (deep - around(fx, fy)) * 11.0).clamp(0.2, 1.4);
                        // As `tell` in forest.wgsl has it
                        let crown = if leaf { unit(add(seen(add(unit(sub(s.p, [0.0, 0.48, 0.0])), [0.0, 0.35, 0.0])), mul(face, 0.35))) } else { face };
                        let (shade, open) = if leaf { ((s.shade * pit).min(1.0), (s.open * (0.62 + 0.70 * s.shade) * pit.min(1.0)).min(1.0)) } else { (0.55, 1.0) };
                        for (o, v) in sum.iter_mut().zip([shade, open, leaf as u8 as f32, 1.0, crown[0] * 0.5 + 0.5, crown[1] * 0.5 + 0.5, crown[2] * 0.5 + 0.5, s.p[1].clamp(0.0, 1.0)]) {
                            *o += v;
                        }
                    }
                    let at = ((row * PHOTO + y) * wide + side * PHOTO + x) * 4;
                    for (j, v) in sum.iter().enumerate() {
                        out[at + j % 4 + j / 4 * half] = (v / (FINE * FINE) as f32 * 255.0).round() as u8;
                    }
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shrubs_and_ferns_hold_together() {
        for (name, all) in (0..8).map(|k| (["bush", "fern", "banana", "gold", "beach", "reed", "cattail", "flowers"][k], wild(k))) {
            println!("{name}: {} splats, grain {:.5}", all.len(), grain(&all));
            assert!((700..6500).contains(&all.len()), "{name}: {}", all.len());
            for s in &all {
                assert!(s.p[1] > -0.12 && s.p[1] < 1.25 && s.p[0].hypot(s.p[2]) < 1.15, "{name}: a splat at {:?}", s.p);
                assert!((len(s.n) - 1.0).abs() < 1e-3 && (len(s.t) - 1.0).abs() < 1e-3 && s.short > 0.0 && s.short <= s.long * 1.001 && s.long <= 0.1);
            }
        }
    }

    #[test]
    fn photographs_show_the_tree() {
        let now = std::time::Instant::now();
        let p = photographs(&tree(Shape::Broadleaf, 0));
        let (surf, norm) = p.split_at(p.len() / 2);
        assert_eq!(surf.len(), PHOTO * 4 * PHOTO * 4 * 4);
        let covered = surf.chunks_exact(4).filter(|c| c[3] > 92).count() as f32 / (surf.len() / 4) as f32;
        println!("covered {covered:.3}, {:?}", now.elapsed());
        assert!((0.15..0.7).contains(&covered));
        // Premultiplied, and the foot of the trunk in the lowest rows of the first photograph
        assert!(surf.chunks_exact(4).zip(norm.chunks_exact(4)).all(|(a, b)| a[..3].iter().chain(b).all(|v| *v <= a[3])));
        let row = |y: usize| surf[y * PHOTO * 4 * 4..][..PHOTO * 4].chunks_exact(4).filter(|c| c[3] > 92).count();
        assert!(row(8) == 0 && (1..40).contains(&row(26)) && row(80) > 40, "{} {} {}", row(8), row(26), row(80));
    }

    #[test]
    fn undergrowth_stays_low() {
        for v in 0..4 {
            let all = undergrowth(v);
            println!("{v}: {} splats, grain {:.5}", all.len(), grain(&all));
            assert!((2500..9000).contains(&all.len()));
            for s in &all {
                assert!(s.p[1] > -0.01 && s.p[1] < 0.45 && s.p[0].hypot(s.p[2]) < 1.0, "{v}: a splat at {:?}", s.p);
                assert!((len(s.n) - 1.0).abs() < 1e-3 && (len(s.t) - 1.0).abs() < 1e-3 && s.short > 0.0 && s.short <= s.long * 1.001);
            }
        }
    }

    #[test]
    fn all_shapes_have_splats() {
        use crate::trees::{ALL, SHAPES};
        let mut sum = 0;
        for s in ALL {
            for v in 0..crate::tree_growth::VARIANTS {
                let t = std::time::Instant::now();
                let all = tree(s, v);
                let reach = all.iter().map(|s| (s.p[0].powi(2) + (s.p[1] - 0.5).powi(2) + s.p[2].powi(2)).sqrt()).fold(0.0, f32::max);
                let wood = all.iter().filter(|s| s.kind == 0).count();
                println!("{s:?} {v}: {} splats, {wood} of wood, reach {reach:.2}, {:?}", all.len(), t.elapsed());
                assert!(wood > 300 && all.len() - wood > 1500, "{s:?} {v}: {wood} of wood, {} leaves", all.len() - wood);
                assert!(reach < 1.3);
                sum += all.len();
            }
        }
        println!("{sum} splats in {} models", SHAPES * crate::tree_growth::VARIANTS);
    }

    #[test]
    fn any_first_part_is_spread_over_the_whole() {
        for (name, all) in [("broadleaf", tree(Shape::Broadleaf, 0)), ("conifer", tree(Shape::Conifer, 1)), ("meadow", meadow(0))] {
            println!("{name}: {} splats, {} of wood, grain {:.5}", all.len(), all.iter().filter(|s| s.kind == 0).count(), grain(&all));
            assert!((15_000..110_000).contains(&all.len()), "{name}: {}", all.len());
            assert!(all.iter().all(|s| s.p.iter().chain(&s.n).chain(&s.t).all(|x| x.is_finite()) && s.long > 0.0 && dot(s.n, s.t).abs() < 0.05));
            let middle = |part: &[Splat]| (0..3).map(|k| part.iter().map(|s| s.p[k]).sum::<f32>() / part.len() as f32).collect::<Vec<_>>();
            let whole = middle(&all);
            for part in [64, 1024] {
                for (a, b) in middle(&all[..part]).iter().zip(&whole) {
                    assert!((a - b).abs() < 0.05, "{name}: the first {part} lie at {a}, all at {b}");
                }
            }
        }
    }
}
