//! Trees and meadow as clouds of small flat ellipses ("splats"), made from the grown shapes and not from photographs.
//!
//! Every leaf gets a place and a face of its own around the card that stood for its sprig. The splats of a model are
//! ordered so that any first part of them is spread evenly over the whole: far away a few, drawn larger, are enough.
//!
//! A splat is four words: x and y; z and half length; normal, turn around it, half width per length; and shade,
//! openness to the sky with the kind (0 wood, 1 leaf, 2 litter), phase and give in the wind.

use std::f32::consts::TAU;

use crate::tree_growth::{meshes, ASPECT, STRIDE};
use crate::trees::Shape;

/// Places run over `-REACH..REACH`, half lengths over `0..LONGEST`, both in heights of the model.
pub const REACH: f32 = 1.6;
pub const LONGEST: f32 = 0.1;

type V3 = [f32; 3];
fn add(a: V3, b: V3) -> V3 { [a[0] + b[0], a[1] + b[1], a[2] + b[2]] }
fn sub(a: V3, b: V3) -> V3 { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
fn mul(a: V3, k: f32) -> V3 { [a[0] * k, a[1] * k, a[2] * k] }
fn dot(a: V3, b: V3) -> f32 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
fn len(a: V3) -> f32 { dot(a, a).sqrt() }
fn unit(a: V3) -> V3 { mul(a, 1.0 / len(a).max(1e-9)) }
fn cross(a: V3, b: V3) -> V3 { [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]] }

struct Rng(u32);
impl Rng {
    fn f(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
        let w = ((self.0 >> ((self.0 >> 28) + 4)) ^ self.0).wrapping_mul(277_803_737);
        ((w >> 22) ^ w) as f32 / u32::MAX as f32
    }
    fn s(&mut self) -> f32 { self.f() * 2.0 - 1.0 }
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
fn order(mut all: Vec<Splat>) -> Vec<Splat> {
    let spread = |x: f32| -> u64 {
        let v = ((x / REACH * 0.5 + 0.5).clamp(0.0, 1.0) * 1023.0) as u64;
        (0..10).map(|b| (v >> b & 1) << (3 * b)).sum()
    };
    all.sort_by_key(|s| spread(s.p[0]) | spread(s.p[1]) << 1 | spread(s.p[2]) << 2);
    let bits = usize::BITS - all.len().max(2).saturating_sub(1).leading_zeros();
    (0..1usize << bits).map(|i| i.reverse_bits() >> (usize::BITS - bits)).filter(|i| *i < all.len()).map(|i| all[i]).collect()
}

/// How leaves sit on a sprig, as `tree_leaves_fs` paints them: side twigs, leaves on each, length of a twig, length and
/// half width of a leaf, how far it stands off.
fn sprig(shape: Shape) -> (usize, usize, f32, f32, f32, f32) {
    match shape {
        Shape::Acacia => (11, 6, 0.40, 0.070, 0.26, 1.15),
        Shape::Mangrove => (5, 3, 0.30, 0.200, 0.24, 0.75),
        Shape::Giant => (6, 3, 0.34, 0.190, 0.23, 0.80),
        Shape::Baobab => (5, 2, 0.30, 0.200, 0.20, 0.90),
        Shape::Bamboo => (5, 2, 0.22, 0.380, 0.065, 0.45),
        _ => (8, 3, 0.38, 0.135, 0.27, 0.90),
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
        let short = (across * 0.55).clamp(0.0009, 0.0026);
        let long = short * 3.0;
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
            let shade = 1.0 - (furrow - 0.35).max(0.0) * 1.3;
            let q = add(q, mul(n, -0.0016 * (1.0 - shade)));
            let n = unit(add(n, [rng.s() * 0.09, rng.s() * 0.09, rng.s() * 0.09]));
            out.push(Splat {
                p: q, n, t: unit(sub(stem, mul(n, dot(stem, n)))), long, short, shade: shade * (0.90 + 0.10 * rng.f()),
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
        let mut leaf = |rng: &mut Rng, base: [f32; 2], ang: f32, l: f32, wide: f32, lift: f32, shade: f32| {
            if base[0] < lo - 0.001 || base[0] > hi {
                return;
            }
            let (s, c) = ang.sin_cos();
            let way = add(mul(x, c * l), mul(y, s * l));
            let long = len(way) * 0.5;
            let hang = unit(add(unit(way), mul(face, lift + 0.35 * rng.s())));
            let n = unit(add(face, add(mul(unit(x), 0.55 * rng.s()), mul(unit(y), 0.55 * rng.s()))));
            let n = unit(sub(n, mul(hang, dot(n, hang))));
            // Leaves fill the room around the card
            let stand = mul(face, size * 0.16 * rng.s() * (0.3 + base[0]));
            let q = add(add(on(base), mul(hang, long)), stand);
            out.push(Splat {
                p: q, n, t: hang, long, short: long * 2.0 * wide, shade: (0.24 + 0.52 * rng.f() + shade).clamp(0.05, 1.0),
                open: v[0][8], kind: 1, phase: v[0][9], give: v[0][10].max(v[2][10]),
            });
        };
        if shape == Shape::Conifer {
            for k in 0..10 {
                for side in [-1.0f32, 1.0] {
                    let a0 = 0.02 + 0.093 * k as f32 + if side > 0.0 { 0.0 } else { 0.046 };
                    let l = 0.50 * (1.0 - a0).max(0.0).powf(0.85) * (0.80 + 0.30 * rng.f()) + 0.04;
                    let steps = (l / 0.105).ceil() as usize;
                    for j in 0..steps {
                        let s = l * (j as f32 + rng.f()) / steps as f32;
                        let base = [a0 + 0.70 * s, 0.5 + side * 0.714 * s];
                        // A tuft of needles, combed forwards
                        let turn = side * 0.795 + 0.5 * rng.s();
                        leaf(&mut rng, base, turn, 0.115, 0.10, 0.10, 0.25 * s / l - 0.05);
                    }
                }
            }
            continue;
        }
        let (twigs, leaves, reach, l, wide, spread) = sprig(shape);
        for k in 0..twigs {
            let t = (k as f32 + 0.5) / twigs as f32;
            let side = if k & 1 == 0 { 1.0 } else { -1.0 };
            let a = side * (0.95 - 0.60 * t) + 0.15 * rng.s();
            let r = reach * (1.0 - 0.62 * t) * (0.55 + 0.45 * (t * 4.0).min(1.0));
            let (s, c) = a.sin_cos();
            let b = [0.03 + 0.80 * t, 0.5];
            for j in 0..leaves {
                let u = (j as f32 + 0.8) / leaves as f32 * r;
                for q in [-1.0f32, 1.0] {
                    let turn = a + q * spread + 0.25 * rng.s();
                    let l = l * (0.75 + 0.4 * rng.f());
                    leaf(&mut rng, [b[0] + c * u, b[1] + s * u], turn, l, wide, 0.0, 0.0);
                }
            }
            leaf(&mut rng, [b[0] + c * r, b[1] + s * r], a, l, wide, 0.0, 0.08);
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

pub fn pack(splats: &[Splat]) -> Vec<u32> {
    splats.iter().flat_map(|s| s.pack()).collect()
}

/// Mean half length and half width, for choosing how many splats a distance needs.
pub fn grain(splats: &[Splat]) -> f32 {
    (splats.iter().map(|s| s.long * s.short).sum::<f32>() / splats.len().max(1) as f32).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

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
