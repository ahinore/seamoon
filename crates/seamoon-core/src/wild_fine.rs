//! Wild plants, rocks and corals as they look from close by. The plain shapes of `wild_mesh` stand for them farther off,
//! so each keeps the size, the place and the motion of its plain one.

use crate::noise::grad_noise3;
use crate::wild_mesh::{add, cross, mix, mul, rnd, sub, unit, Flora, Move, Rgb, Shapes, VERTEX_FLOATS};

type P = [f32; 3];

const TAU: f32 = std::f32::consts::TAU;
const PI: f32 = std::f32::consts::PI;
const GREEN: Rgb = [0.075, 0.205, 0.040];
const LIGHT: Rgb = [0.175, 0.310, 0.066];
const ROCK: Rgb = [0.215, 0.200, 0.186];
const ROCK_HI: Rgb = [0.445, 0.425, 0.395];

fn n3(p: P, f: f32, seed: u32) -> f32 { grad_noise3((p[0] * f) as f64, (p[1] * f) as f64, (p[2] * f) as f64, seed as i32) as f32 }
/// Three octaves.
fn fbm(p: P, f: f32, seed: u32) -> f32 { n3(p, f, seed) * 0.55 + n3(p, f * 2.1, seed + 1) * 0.3 + n3(p, f * 4.3, seed + 2) * 0.15 }
fn step(a: f32, b: f32, x: f32) -> f32 { let t = ((x - a) / (b - a)).clamp(0.0, 1.0); t * t * (3.0 - 2.0 * t) }
fn dot(a: P, b: P) -> f32 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }

impl Shapes {
    /// Surface over `(u, v)`, both 0..1: `u` runs round from x to z, `v` upwards.
    fn grid(&mut self, (nu, nv): (usize, usize), f: impl Fn(f32, f32) -> P, paint: impl Fn(P, P) -> Rgb, m: Move) {
        let net: Vec<P> = (0..=nv).flat_map(|j| (0..=nu).map(move |i| (i, j))).map(|(i, j)| f(i as f32 / nu as f32, j as f32 / nv as f32)).collect();
        let at = |i: usize, j: usize| net[j * (nu + 1) + i];
        let round = dot(sub(at(0, nv / 2), at(nu, nv / 2)), sub(at(0, nv / 2), at(nu, nv / 2))) < 1e-8;
        let mid = mul(net.iter().fold([0.0; 3], |a, p| add(a, *p)), 1.0 / net.len() as f32);
        let base = (self.verts.len() / VERTEX_FLOATS) as u32;
        for j in 0..=nv {
            for i in 0..=nu {
                let (l, r) = if round { ((i + nu - 1) % nu, (i + 1) % nu) } else { (i.max(1) - 1, (i + 1).min(nu)) };
                let n = cross(sub(at(i, (j + 1).min(nv)), at(i, j.max(1) - 1)), sub(at(r, j), at(l, j)));
                let n = if dot(n, n) < 1e-14 { unit(sub(at(i, j), mid)) } else { unit(n) };
                self.vert(at(i, j), n, paint(at(i, j), n).map(|c| c.clamp(0.0, 1.2)), m);
            }
        }
        for j in 0..nv as u32 {
            for i in 0..nu as u32 {
                let a = base + j * (nu as u32 + 1) + i;
                let b = a + nu as u32 + 1;
                self.indices.extend([a, a + 1, b, a + 1, b + 1, b]);
            }
        }
    }

    /// Weathered stone: a lump broken along planes, then roughened.
    #[allow(clippy::too_many_arguments)]
    fn stone(&mut self, c: P, r: P, seed: u32, size: (usize, usize), cuts: u32, rough: f32, paint: &dyn Fn(P, P) -> Rgb) {
        let planes: Vec<(P, f32)> = (0..cuts).map(|k| {
            let (a, y) = (rnd(seed * 31 + k) * TAU, rnd(seed * 37 + k) * 1.7 - 0.7);
            let q = (1.0 - y * y).max(0.0).sqrt();
            ([a.cos() * q, y, a.sin() * q], 0.70 + 0.24 * rnd(seed * 41 + k))
        }).collect();
        self.grid(size, |u, v| {
            let ((s, co), (sy, cy)) = ((u * TAU).sin_cos(), ((v - 0.5) * PI).sin_cos());
            let d = [co * cy, sy, s * cy];
            let cut = planes.iter().fold(1.0f32, |a, (n, o)| { let k = dot(*n, d); if k > 0.05 { a.min(o / k) } else { a } });
            let q = cut * (1.0 + rough * (1.6 * fbm(d, 1.7, seed) + 0.5 * n3(d, 9.0, seed + 5)));
            [c[0] + d[0] * r[0] * q, c[1] + d[1] * r[1] * q, c[2] + d[2] * r[2] * q]
        }, |p, n| paint(p, n), Move::Still);
    }

    /// Body round a line from below to above; `ring(v)` is its middle and width, `out(d, y, v)` how far it bulges.
    fn pillar(&mut self, size: (usize, usize), ring: impl Fn(f32) -> (P, f32, f32), out: impl Fn(P, f32) -> f32, paint: &dyn Fn(P, P) -> Rgb, m: Move) {
        self.grid(size, |u, v| {
            let (s, co) = (u * TAU).sin_cos();
            let (c, rx, rz) = ring(v);
            let q = out([co, c[1], s], v);
            [c[0] + co * rx * q, c[1], c[2] + s * rz * q]
        }, |p, n| paint(p, n), m);
    }

    /// Pipe along a path with a bulge of its own round it.
    fn pipe(&mut self, path: &[(P, f32)], size: (usize, usize), out: impl Fn(f32, f32) -> f32, paint: &dyn Fn(P, P) -> Rgb, m: Move) {
        let last = path.len() - 1;
        let at = |v: f32| -> (P, f32) {
            let t = v.clamp(0.0, 1.0) * last as f32;
            let i = (t as usize).min(last - 1);
            let (k, g) = (t - i as f32, |j: isize| path[j.clamp(0, last as isize) as usize]);
            let (a, b, c, d) = (g(i as isize - 1), g(i as isize), g(i as isize + 1), g(i as isize + 2));
            let curve = |a: f32, b: f32, c: f32, d: f32| b + 0.5 * k * (c - a + k * (2.0 * a - 5.0 * b + 4.0 * c - d + k * (3.0 * (b - c) + d - a)));
            (std::array::from_fn(|q| curve(a.0[q], b.0[q], c.0[q], d.0[q])), curve(a.1, b.1, c.1, d.1).max(0.0))
        };
        let whole = unit(sub(path[last].0, path[0].0));
        let side = if whole[1].abs() > 0.75 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
        self.grid(size, |u, v| {
            let (p, r) = at(v);
            let d = unit(sub(at(v + 0.02).0, at(v - 0.02).0));
            let x = unit(sub(side, mul(d, dot(side, d))));
            let z = cross(x, d);
            let (s, c) = (u * TAU).sin_cos();
            add(p, mul(add(mul(x, c), mul(z, s)), r * out(u, v)))
        }, |p, n| paint(p, n), m);
    }

    /// Leaves over the shell of a crown, lit as if they were its surface.
    #[allow(clippy::too_many_arguments)]
    fn leaves(&mut self, c: P, r: P, n: usize, (len, wide): (f32, f32), seed: u32, lo: Rgb, hi: Rgb, m: Move) {
        for i in 0..n as u32 {
            let y = 1.0 - (i as f32 + 0.5) / n as f32 * 1.75;
            let (s, co) = (i as f32 * 2.39996 + rnd(seed + i) * 0.7).sin_cos();
            let q = (1.0 - y * y).max(0.0).sqrt();
            let d = [co * q, y, s * q];
            let k = 0.80 + 0.26 * rnd(seed * 7 + i);
            let p = [c[0] + d[0] * r[0] * k, c[1] + d[1] * r[1] * k, c[2] + d[2] * r[2] * k];
            // Outwards, with a will of its own
            let way = unit([d[0] + 1.3 * (rnd(seed * 11 + i) - 0.5), d[1] + 0.25 + 1.1 * (rnd(seed * 13 + i) - 0.5), d[2] + 1.3 * (rnd(seed * 17 + i) - 0.5)]);
            let side = unit(cross(way, unit(add(d, [0.13, 0.29, 0.07]))));
            let l = len * (0.70 + 0.6 * rnd(seed * 19 + i));
            let w = wide * l / len * 0.5;
            let face = cross(way, side);
            let face = if dot(face, d) < 0.0 { mul(face, -1.0) } else { face };
            let nn = unit(add(add(d, mul(face, 0.8)), [0.0, 0.25, 0.0]));
            let col = mul(mix(lo, hi, 0.36 + 0.42 * d[1] + 2.0 * (k - 0.92)), 0.72 + 0.56 * rnd(seed * 23 + i));
            let bend = mul(cross(side, way), -l * 0.10);
            let v = [p, add(add(p, mul(way, l * 0.5)), add(mul(side, w), bend)), add(p, mul(way, l)), add(add(p, mul(way, l * 0.5)), sub(bend, mul(side, w)))];
            let at = v.map(|v| self.vert(v, nn, col, m));
            self.indices.extend([at[0], at[1], at[2], at[0], at[2], at[3]]);
        }
    }

    /// Long leaf with a keel: rises by `rise` and hangs by `droop` at its tip.
    #[allow(clippy::too_many_arguments)]
    fn blade(&mut self, p: P, yaw: f32, len: f32, w: f32, rise: f32, droop: f32, fold: f32, shape: &dyn Fn(f32) -> f32, paint: &dyn Fn(f32, f32) -> Rgb, m: Move) {
        let (s, c) = yaw.sin_cos();
        let at = |t: f32| add(p, [c * len * t, rise * t * (2.0 - t) - droop * t * t, s * len * t]);
        self.grid((4, 8), |u, v| {
            let e = u * 2.0 - 1.0;
            let d = unit(sub(at(v + 0.04), at(v - 0.04)));
            let up = cross([-s, 0.0, c], d);
            let up = if up[1] < 0.0 { mul(up, -1.0) } else { up };
            let hw = w * 0.5 * shape(v);
            add(at(v), add(mul([-s, 0.0, c], -e * hw), mul(up, e.abs() * hw * fold)))
        }, |_, _| [1.0; 3], m);
        // Colours follow the leaf and not the point
        let first = self.verts.len() - 45 * VERTEX_FLOATS;
        for (k, v) in self.verts[first..].chunks_exact_mut(VERTEX_FLOATS).enumerate() {
            let c = paint((k % 5) as f32 / 2.0 - 1.0, (k / 5) as f32 / 8.0);
            v[6..9].copy_from_slice(&c);
            if v[4] < 0.0 { for a in &mut v[3..6] { *a = -*a } }
        }
    }

    /// A bough that forks on.
    #[allow(clippy::too_many_arguments)]
    fn bough(&mut self, p: P, way: P, len: f32, r: f32, forks: u32, seed: u32, (lift, spread): (f32, f32), c0: Rgb, c1: Rgb, m: Move) {
        let turn = |k: u32| [rnd(seed * 5 + k) - 0.5, rnd(seed * 7 + k) - 0.5, rnd(seed * 11 + k) - 0.5];
        let mid = add(p, mul(unit(add(way, mul(turn(1), 0.35))), len * 0.5));
        let tip = add(mid, mul(unit(add(add(way, mul(turn(2), 0.45)), [0.0, lift, 0.0])), len * 0.5));
        let thin = if forks == 0 { 0.25 } else { 0.68 };
        self.tube(&[(p, r), (mid, r * (1.0 + thin) * 0.5), (tip, r * thin)], if r > 0.022 { 8 } else if r > 0.008 { 5 } else { 3 }, c0, if forks == 0 { c1 } else { mix(c0, c1, 0.35) }, m);
        if forks > 0 {
            let on = unit(sub(tip, mid));
            let x = unit(cross(on, if on[1].abs() > 0.8 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] }));
            let z = cross(on, x);
            let n = 2 + (rnd(seed * 3 + 1) > 0.45) as u32;
            for k in 0..n {
                let (s, c) = ((k as f32 / n as f32 + rnd(seed)) * TAU).sin_cos();
                let to = unit(add(add(on, mul(x, c * spread)), add(mul(z, s * spread), [0.0, lift, 0.0])));
                let from = if k == 2 { mid } else { tip };
                self.bough(from, to, len * (0.62 + 0.25 * rnd(seed + k)), r * thin * 0.94, forks - 1, seed * 3 + k + 17, (lift, spread), mix(c0, c1, 0.25), c1, m);
            }
        }
    }

    /// Needles of a cactus round a point.
    fn spines(&mut self, p: P, out: P, l: f32, seed: u32) {
        for k in 0..3 {
            let d = unit(add(out, [1.3 * (rnd(seed * 3 + k) - 0.5), 1.1 * (rnd(seed * 5 + k) - 0.3), 1.3 * (rnd(seed * 7 + k) - 0.5)]));
            let w = mul(unit(cross(d, [0.2, 0.9, 0.3])), l * 0.045);
            let c = [0.72, 0.62, 0.44];
            let v = [add(p, w), sub(p, w), add(p, mul(d, l))].map(|q| self.vert(q, out, c, Move::Still));
            self.indices.extend(v);
        }
    }
}

/// Bare rock with darker hollows, pale tops and some lichen.
fn grey(seed: u32, lo: Rgb, hi: Rgb, lichen: f32) -> impl Fn(P, P) -> Rgb {
    move |p, n| {
        let c = mix(lo, hi, 0.42 + 0.34 * n[1] + 1.1 * fbm(p, 5.0, seed) + 0.4 * n3(p, 27.0, seed + 3));
        let l = step(0.18, 0.34, fbm(p, 3.4, seed + 9)) * step(-0.2, 0.4, n[1]) * lichen;
        mix(c, if n3(p, 2.0, seed + 11) > 0.0 { [0.40, 0.40, 0.27] } else { [0.52, 0.52, 0.47] }, l * 0.6)
    }
}

/// Layers of rock: darker and paler beds that wave a little.
fn beds(seed: u32, f: f32, a: Rgb, b: Rgb) -> impl Fn(P, P) -> Rgb {
    move |p, n| {
        let y = p[1] + 0.018 * n3(p, 6.0, seed);
        let t = 0.5 + 0.8 * n3([3.1, y, 7.7], f, seed + 1) + 0.45 * n3([1.3, y, 2.9], f * 3.7, seed + 2);
        mul(mix(a, b, t), 0.86 + 0.16 * n[1] + 0.5 * n3(p, 19.0, seed + 4))
    }
}

/// An iceberg about its waterline, as fine as `net` says: a slab off the edge of the shelf, or one that has turned over
/// and split into pinnacles.
pub(crate) fn berg(s: &mut Shapes, k: Flora, (nu, nv): (usize, usize)) {
    let snow = [0.90, 0.925, 0.945];
    let below = |p: P, n: P| mix(mix([0.16, 0.50, 0.62], [0.66, 0.90, 0.95], 0.80 + 0.9 * p[1] + 0.25 * n[1]), [0.95, 1.0, 1.0], 0.5 * step(0.1, 0.4, n3(p, 5.0, 60)));
    if k == Flora::IceTable {
        // Straight breaks between corners, each with bites taken out of it
        let edge = |a: f32| {
            let r = (0..9u32).map(|i| {
                let (s, c) = (i as f32 * TAU / 9.0 + 0.5 * rnd(i + 3)).sin_cos();
                (0.80 + 0.38 * rnd(i + 21)) / (a.cos() * c + a.sin() * s * 1.35).max(0.05)
            }).fold(1.5f32, f32::min);
            let q = [a.cos() * r, 0.0, a.sin() * r];
            r * (1.0 - 0.05 * step(0.05, 0.4, n3(q, 5.0, 3)) - 0.022 * step(0.0, 0.3, n3(q, 15.0, 4)))
        };
        let top = |x: f32, z: f32| {
            let crack = |f: f32, seed: u32| 1.0 - step(0.0, 0.045, n3([x, 0.0, z * 0.45], f, seed).abs());
            0.300 + 0.030 * x - 0.018 * z + 0.012 * n3([x, 0.0, z], 2.2, 8) - 0.045 * crack(2.3, 9) * step(0.2, 0.9, x.hypot(z))
        };
        let shape = |u: f32, v: f32| -> P {
            let (sn, c) = (u * TAU).sin_cos();
            let r = edge(u * TAU);
            // From the foot below over the wall to the middle of the top
            if v < 0.62 {
                let t = v / 0.62;
                let q = [c * r, 0.0, sn * r];
                let h = top(q[0], q[2]);
                let y = -0.55 + (h + 0.55) * t.powf(0.85);
                // The waves have eaten a notch, above it the wall leans out a little and has flaked
                let notch = 0.035 * (-((y - 0.012) / 0.022).powi(2)).exp();
                let flake = 0.020 * n3([q[0] * 7.0, y * 1.6, q[2] * 7.0], 1.0, 12) * step(0.02, 0.06, y);
                let foot = 0.10 * step(-0.02, -0.30, y);
                let w = 1.0 - notch + flake + foot;
                [q[0] * w, y, q[2] * w]
            } else {
                let t = (1.0 - (v - 0.62) / 0.38).powf(0.8);
                let (x, z) = (c * r * t * 0.997, sn * r * t * 0.997);
                [x, top(x, z), z]
            }
        };
        s.grid((nu, nv), shape, |p, n| {
            if p[1] < -0.004 { return below(p, n) }
            let layer = 0.5 + 0.5 * n3([p[0] * 0.25, p[1] * 11.0, p[2] * 0.25], 4.0, 30);
            let wall = mix([0.42, 0.66, 0.78], [0.80, 0.885, 0.925], 0.25 + 0.55 * layer + 1.1 * (p[1] - 0.05));
            let blue = step(0.22, 0.42, n3([p[0], p[1] * 0.35, p[2]], 6.5, 31));
            let wall = mix(wall, [0.17, 0.47, 0.66], 0.55 * blue);
            let wet = 1.0 - step(0.010, 0.030, p[1]);
            let c = mix(wall, snow, step(0.45, 0.80, n[1]));
            mix(c, [0.20, 0.50, 0.60], 0.75 * wet)
        }, Move::Still);
        return;
    }
    // Blocks that lean against each other: each a tilted top between steep walls; `(x, z, top, tilt along x and z, reach)`
    let blocks: [([f32; 2], f32, [f32; 2], f32); 7] = [
        ([-0.16, 0.05], 0.60, [0.62, 0.22], 0.30), ([-0.02, -0.04], 0.46, [-0.75, 0.30], 0.34), ([0.34, 0.12], 0.34, [0.55, -0.42], 0.26),
        ([-0.48, 0.10], 0.24, [-0.35, 0.55], 0.27), ([0.08, -0.38], 0.22, [0.20, 0.62], 0.30), ([0.58, -0.10], 0.13, [-0.45, -0.20], 0.24), ([0.14, 0.42], 0.10, [0.10, -0.30], 0.30),
    ];
    let height = |x: f32, z: f32| {
        let (dx, dz) = (0.050 * n3([x, 0.0, z], 3.4, 40) + 0.016 * n3([x, 0.0, z], 11.0, 42), 0.050 * n3([x, 0.0, z], 3.4, 41) + 0.016 * n3([x, 0.0, z], 11.0, 43));
        let (x, z) = (x + dx, z + dz);
        let mut h = 0.02 - 1.10 * (x.hypot(z * 1.15)).powi(4);
        for (i, (c, top, tilt, wide)) in blocks.into_iter().enumerate() {
            let (dx, dz) = (x - c[0], z - c[1]);
            let lid = top + tilt[0] * dx + tilt[1] * dz + 0.35 * tilt[0].abs() * wide;
            let wall = (0..6u32).map(|k| {
                let (s, c) = (k as f32 * TAU / 6.0 + 0.9 * rnd(i as u32 * 9 + k)).sin_cos();
                let steep = 2.2 + 5.0 * rnd(i as u32 * 13 + k + 50);
                (wide * (0.75 + 0.5 * rnd(i as u32 * 7 + k + 90)) - dx * c - dz * s) * steep
            }).fold(f32::MAX, f32::min);
            h = h.max(lid.min(wall));
        }
        // Gullies where the melt runs down
        h - 0.022 * step(0.10, 0.34, n3([x * 1.4, h * 0.4, z], 8.0, 49)) * step(0.02, 0.12, h) + 0.016 * fbm([x, h, z], 7.0, 44)
    };
    s.grid((nu, nv), |u, v| {
        let (sn, c) = (u * TAU).sin_cos();
        let r = 1.12 * (1.0 - v).powf(0.8) * (1.0 + 0.12 * n3([c, 0.0, sn], 1.3, 46));
        let (x, z) = (c * r - 0.10 * v, sn * r * 0.86 + 0.02 * v);
        [x, height(x, z).max(-0.75), z]
    }, |p, n| {
        if p[1] < -0.004 { return below(p, n) }
        let n = [n[0], n[1] + 0.25 * n3(p, 13.0, 50), n[2]];
        let tilt = n3([p[0] * 0.5, p[1] + 0.35 * p[0], p[2] * 0.5], 7.0, 47);
        let blue = step(0.16, 0.30, tilt);
        let wall = mix([0.44, 0.69, 0.81], [0.84, 0.91, 0.945], 0.35 + 0.8 * p[1] + 0.8 * fbm(p, 4.0, 48));
        let c = mix(mix(wall, [0.13, 0.44, 0.66], 0.62 * blue), snow, step(0.42, 0.72, n[1]));
        mix(c, [0.20, 0.50, 0.60], 0.75 * (1.0 - step(0.010, 0.045, p[1])))
    }, Move::Still);
}

/// Everything that has a finer shape; the others keep their plain one.
pub fn flora() -> Shapes {
    let mut s = Shapes::default();
    for k in Flora::ALL {
        let first = s.verts.len();
        s.part(|s| plant(s, *k));
        use Flora::*;
        if matches!(k, Log | Driftwood | Stump | Pebbles | Boulder | Hoodoo | Arch | TermiteMound | SeaStack | DeadTree | SeaRock | Skerry | Smoker | TableCoral | Bommie | Basalt | Skull | WhaleBones | MoonRock | MoonSlab | MoonRubble | MoonStones) {
            s.verts[first..].chunks_exact_mut(VERTEX_FLOATS).filter(|v| v[9] == 0.0).for_each(|v| v[9] = GRAINY);
        }
        if matches!(k, IceTable | IcePeak | IceBlock | Iceberg) {
            s.verts[first..].chunks_exact_mut(VERTEX_FLOATS).filter(|v| v[9] == 0.0).for_each(|v| v[9] = ICY);
        }
    }
    s
}

/// A glow too weak to see: `wild_fs` takes it as the sign of stone, earth or bark and roughens the surface.
const GRAINY: f32 = 0.002;
/// Likewise for ice, which light enters and leaves blue.
const ICY: f32 = 0.007;

fn plant(s: &mut Shapes, k: Flora) {
    use Flora::*;
    let wind = Move::Wind(1.0);
    match k {
        Fern => {
            for i in 0..11u32 {
                let (yaw, len) = (i as f32 * 2.4 + 0.4 * rnd(i), 0.62 + 0.34 * rnd(i + 5));
                let (rise, droop) = (0.95 - 0.25 * rnd(i + 9), 0.62);
                let (sn, c) = yaw.sin_cos();
                let at = |t: f32| [c * len * t, rise * t * (2.0 - t) - droop * t * t, sn * len * t];
                s.tube(&[(at(0.0), 0.012), (at(0.35), 0.009), (at(0.7), 0.006), (at(1.0), 0.002)], 3, [0.16, 0.14, 0.06], GREEN, wind);
                for j in 0..15 {
                    let t = 0.16 + 0.84 * j as f32 / 15.0;
                    let l = 0.21 * (1.0 - t).powf(0.75) * step(0.05, 0.42, t) + 0.018;
                    for e in [-1.0f32, 1.0] {
                        let (a, w) = (at(t), 0.021 + 0.10 * l);
                        let out = [-sn * e * 0.94 + c * 0.34, -0.12, c * e * 0.94 + sn * 0.34];
                        let on = [c * w, 0.02, sn * w];
                        let tip = add(a, mul(out, l));
                        let col = mul(mix(GREEN, LIGHT, 0.15 + 0.75 * t), 0.85 + 0.3 * rnd(i * 40 + j));
                        let n = unit([0.25 * out[0], 1.0, 0.25 * out[2]]);
                        let v = [sub(a, on), add(sub(a, mul(on, 0.4)), mul(out, l * 0.6)), tip, add(add(a, on), mul(out, l * 0.5))].map(|p| s.vert(p, n, col, wind));
                        s.indices.extend([v[0], v[1], v[2], v[0], v[2], v[3]]);
                    }
                }
            }
        }
        Lotus => {
            for i in 0..6u32 {
                let (a, r) = (i as f32 * 1.05 + 0.6 * rnd(i), 0.17 + 0.32 * rnd(i + 2));
                let (cx, cz, q) = (a.cos() * r, a.sin() * r, 0.11 + 0.08 * rnd(i));
                let high = 0.010 + 0.004 * i as f32;
                let tone = 0.8 + 0.4 * rnd(i + 20);
                s.grid((26, 5), |u, v| {
                    let t = a + 0.10 + u * (TAU - 0.20);
                    let v = v.max(0.02);
                    let wave = 0.006 * (t * 5.0 + i as f32).sin() * v * v;
                    [cx + t.cos() * q * v, high + wave + 0.016 * v.powi(8), cz + t.sin() * q * v]
                }, |p, _| {
                    let (x, z) = (p[0] - cx, p[2] - cz);
                    let vein = (z.atan2(x) * 9.0).cos().abs().powi(12) * 0.35;
                    let edge = step(0.86, 1.0, x.hypot(z) / q);
                    mul(mix(mix([0.055, 0.200, 0.050], [0.185, 0.360, 0.100], vein + 0.3 * n3(p, 14.0, i)), [0.30, 0.20, 0.08], edge * 0.6), tone)
                }, Move::Still);
            }
            for (ring, n, len, rise) in [(0, 10, 0.105, 0.030f32), (1, 9, 0.090, 0.075), (2, 7, 0.062, 0.095)] {
                for i in 0..n {
                    let yaw = (i as f32 + 0.5 * ring as f32) / n as f32 * TAU;
                    s.blade([0.05, 0.022, 0.02], yaw, len, 0.046, rise, 0.0, 0.5, &|t| (PI * (0.10 + 0.90 * t).powf(0.8)).sin().max(0.04) * 1.1, &|_, t| mix([0.96, 0.90, 0.88], [0.88, 0.34, 0.52], t * t), Move::Still);
                }
            }
            s.ball([0.05, 0.050, 0.02], [0.016, 0.018, 0.016], 0.0, 1, [0.70, 0.55, 0.10], [0.92, 0.78, 0.22], Move::Still);
        }
        BarrelCactus => {
            let ribs = 17.0;
            let wide = |v: f32| 0.05 + 0.40 * (PI * (0.10 + 0.88 * v)).sin().max(0.0).powf(0.62);
            s.pillar((68, 14), |v| ([0.0, 0.98 * v - 0.05 * step(0.86, 1.0, v), 0.0], wide(v), wide(v)), |d, _| 1.0 + 0.12 * (d[2].atan2(d[0]) * ribs).cos(), &|p, _| {
                let a = (p[2].atan2(p[0]) * ribs).cos();
                mix([0.060, 0.130, 0.045], [0.250, 0.370, 0.140], 0.5 + 0.45 * a + 0.5 * n3(p, 6.0, 2))
            }, Move::Still);
            for i in 0..17 {
                let (sn, c) = (i as f32 / ribs * TAU).sin_cos();
                for j in 0..7u32 {
                    let v = 0.10 + 0.13 * j as f32;
                    let r = wide(v) * 1.12;
                    s.spines([c * r, 0.98 * v, sn * r], unit([c, 0.2, sn]), 0.085, i as u32 * 9 + j);
                }
            }
            for i in 0..7 {
                let a = i as f32 * 0.9;
                for j in 0..7 {
                    s.leaf([a.cos() * 0.11, 0.93, a.sin() * 0.11], a + j as f32 * TAU / 7.0, 0.052, 0.030, 0.065, 0.0, [0.75, 0.22, 0.06], [0.96, 0.66, 0.14], Move::Still);
                }
            }
        }
        PricklyPear => {
            let pads = [([0.0, 0.24, 0.0], 0.25, 0.2f32, 0.0f32), ([0.20, 0.58, 0.05], 0.20, 0.7, 0.3), ([-0.21, 0.56, -0.04], 0.21, -0.4, -0.35), ([0.30, 0.86, 0.12], 0.15, 1.0, 0.2), ([-0.10, 0.86, 0.02], 0.16, 0.1, 0.1), ([-0.40, 0.80, -0.05], 0.14, -0.8, -0.4), ([0.10, 0.50, 0.20], 0.15, 1.7, 0.2)];
            for (i, (c, r, yaw, lean)) in pads.into_iter().enumerate() {
                let ((sy, cy), (sl, cl)) = (yaw.sin_cos(), lean.sin_cos());
                let put = |x: f32, y: f32, z: f32| { let (x, y) = (x * cl + y * sl, y * cl - x * sl); [c[0] + x * cy - z * sy, c[1] + y, c[2] + x * sy + z * cy] };
                let turn = |n: P| sub(put(n[0], n[1], n[2]), c);
                let shape = |a: f32, b: f32| { let (sb, cb) = b.sin_cos(); let w = 0.80 + 0.16 * sb; (a.cos() * cb * r * w, sb * r * 1.08, a.sin() * cb * r * 0.17) };
                s.grid((18, 10), |u, v| { let (x, y, z) = shape(u * TAU, (v - 0.5) * PI); put(x, y, z) }, |p, n| mix([0.085, 0.190, 0.070], [0.290, 0.430, 0.180], 0.45 + 0.3 * n[1] + 0.8 * n3(p, 9.0, i as u32)), Move::Still);
                for k in 0..22u32 {
                    let b = -1.0 + 2.2 * rnd(k + i as u32 * 31);
                    let a = if k % 2 == 0 { PI * 0.5 } else { PI * 1.5 } + 2.4 * (rnd(k * 3 + i as u32 * 17) - 0.5);
                    let (x, y, z) = shape(a, b);
                    s.spines(put(x, y, z), unit(turn([x * 0.4, y * 0.3, z * 5.0])), 0.055, k + i as u32 * 40);
                }
                if i > 2 && i < 6 {
                    for j in 0..5 {
                        let b = 0.75 + 0.26 * j as f32 + 0.05;
                        let (x, y) = (b.cos() * r * 0.92, b.sin() * r * 1.09);
                        let (p, q) = (put(x, y, 0.0), put(x * 1.24, y * 1.24, 0.0));
                        s.tube(&[(p, 0.016), (mul(add(p, q), 0.5), 0.026), (q, 0.018)], 7, [0.42, 0.10, 0.16], [0.80, 0.14, 0.24], Move::Still);
                    }
                }
            }
        }
        Agave => {
            for i in 0..34u32 {
                let t = i as f32 / 34.0;
                let paint = |e: f32, v: f32| { let c = mix([0.120, 0.215, 0.165], [0.360, 0.470, 0.360], 0.25 + 0.5 * v + 0.18 * e.abs()); if v > 0.95 { [0.14, 0.07, 0.04] } else if e.abs() > 0.9 { mix(c, [0.42, 0.34, 0.20], 0.6) } else { c } };
                s.blade([0.0, 0.02 + 0.10 * t, 0.0], i as f32 * 2.39996, 0.74 - 0.52 * t, 0.125, 0.34 + 0.62 * t, 0.04, 0.42, &|v| (0.72 + 1.1 * v) * (1.0 - v).powf(0.62) + 0.02, &paint, Move::Still);
            }
        }
        Tumbleweed => {
            for i in 0..9u32 {
                let (sn, c) = (i as f32 * 2.4).sin_cos();
                let y = 0.9 - i as f32 * 0.2;
                s.bough([0.0, 0.42, 0.0], unit([c, y, sn]), 0.27, 0.011, 3, i + 3, (0.02, 0.85), [0.32, 0.22, 0.11], [0.56, 0.44, 0.25], Move::Still);
            }
        }
        Bush => {
            let m = Move::Wind(1.4);
            let (lo, hi) = ([0.030, 0.078, 0.020], [0.150, 0.255, 0.066]);
            for (i, (p, r)) in [([0.0, 0.42, 0.0], 0.42f32), ([0.36, 0.32, 0.12], 0.31), ([-0.32, 0.34, 0.18], 0.32), ([0.05, 0.30, -0.36], 0.31), ([0.02, 0.72, 0.05], 0.27)].into_iter().enumerate() {
                let i = i as u32;
                s.ball(p, [r * 0.62, r * 0.56, r * 0.62], 0.10, i, mul(lo, 0.35), mul(lo, 0.6), m);
                s.leaves(p, [r, r * 0.92, r], (1350.0 * r) as usize, (0.092, 0.050), i * 50 + 3, lo, hi, m);
            }
            for i in 0..7u32 {
                let (sn, c) = (i as f32 * 2.4).sin_cos();
                s.tube(&[([c * 0.03, 0.0, sn * 0.03], 0.018), ([c * 0.20, 0.30, sn * 0.20], 0.010)], 4, [0.13, 0.09, 0.055], [0.17, 0.12, 0.075], m);
            }
        }
        Mushrooms => {
            for (i, (x, z, h, tilt)) in [(0.0f32, 0.0f32, 0.9f32, 0.04f32), (0.32, 0.12, 0.55, 0.10), (-0.24, 0.26, 0.62, -0.08), (0.08, -0.34, 0.45, 0.05), (-0.34, -0.16, 0.36, -0.10)].into_iter().enumerate() {
                let i = i as u32;
                let top = [x + tilt, h * 0.74, z];
                s.pipe(&[([x, -0.02, z], 0.105 * h), ([x + tilt * 0.3, h * 0.12, z], 0.080 * h), ([x + tilt * 0.6, h * 0.45, z], 0.058 * h), (top, 0.055 * h)], (12, 9), |_, _| 1.0, &|p, _| mix([0.60, 0.54, 0.42], [0.88, 0.84, 0.74], 0.6 + 0.8 * n3(p, 12.0, i)), Move::Still);
                // Ring on the stem, gills, then the cap
                s.pillar((16, 2), |v| ([x + tilt * 0.75, h * (0.54 - 0.06 * v), z], h * (0.058 + 0.055 * v), h * (0.058 + 0.055 * v)), |d, _| 1.0 + 0.08 * (d[2].atan2(d[0]) * 7.0).sin(), &|_, _| [0.86, 0.82, 0.72], Move::Still);
                let edge = 0.285 * h;
                s.pillar((40, 1), |v| ([top[0], h * (0.735 + 0.025 * v), z], 0.05 * h + (edge - 0.05 * h) * (1.0 - v) * 0.985, 0.05 * h + (edge - 0.05 * h) * (1.0 - v) * 0.985), |_, _| 1.0, &|p, _| if ((p[2] - z).atan2(p[0] - top[0]) * 20.0 + 0.3).sin() > 0.0 { [0.80, 0.74, 0.62] } else { [0.52, 0.45, 0.35] }, Move::Still);
                s.pillar((28, 9), |v| { let b = v * PI * 0.5; ([top[0], h * (0.73 + 0.225 * b.sin().powf(0.9)), z], edge * b.cos().max(0.004).powf(0.72), edge * b.cos().max(0.004).powf(0.72)) }, |_, _| 1.0, &|p, _| {
                    let e = (p[0] - top[0]).hypot(p[2] - z) / edge;
                    mix([0.70, 0.085, 0.035], [0.60, 0.21, 0.09], step(0.70, 1.0, e) + 0.6 * n3(p, 10.0, i))
                }, Move::Still);
                for j in 0..if i == 0 { 14u32 } else { 6 } {
                    let e = ((j as f32 + 0.4) / if i == 0 { 14.0 } else { 6.0 }).sqrt() * 0.92;
                    let (sn, c) = (j as f32 * 2.4 + i as f32).sin_cos();
                    let y = 0.73 + 0.225 * (1.0 - (e * e).powf(1.39)).max(0.0).powf(0.45);
                    let q = h * (0.020 + 0.016 * rnd(j + i * 20));
                    s.ball([top[0] + c * edge * e, h * y, z + sn * edge * e], [q, q * 0.5, q], 0.12, j, [0.80, 0.75, 0.64], [0.94, 0.91, 0.82], Move::Still);
                }
            }
        }
        Log | Driftwood => {
            let log = k == Log;
            let (c0, c1) = if log { ([0.085, 0.060, 0.040], [0.265, 0.195, 0.130]) } else { ([0.30, 0.27, 0.235], [0.64, 0.60, 0.54]) };
            let bark = |p: P, n: P| {
                let ridge = n3([p[0] * 5.0, p[1] * 5.0, p[2] * 0.8], 6.0, 3);
                let c = mix(c0, c1, 0.45 + 1.2 * ridge + 0.3 * n[1]);
                if log { mix(c, [0.125, 0.235, 0.045], step(0.35, 0.75, n[1] + 0.9 * fbm(p, 4.5, 8)) * 0.9) } else { c }
            };
            let path = [([0.0, 0.072, -0.5], 0.092), ([0.015, 0.085, -0.2], 0.086), ([0.01, 0.078, 0.15], 0.078), ([-0.02, 0.090, 0.5], if log { 0.064 } else { 0.030 })];
            s.pipe(&path, (30, 22), |u, v| 1.0 + 0.10 * n3([(u * TAU).cos() * 2.2, (u * TAU).sin() * 2.2, v * if log { 2.0 } else { 1.0 }], 2.6, 5) + 0.05 * (u * TAU * 11.0 + 5.0 * n3([v * 4.0, 0.0, 0.0], 1.0, 4)).sin(), &bark, Move::Still);
            // The sawn or broken ends with their years
            for (c, r, e) in [(path[0].0, 0.090, -1.0f32), (path[3].0, path[3].1 * 0.98, 1.0)] {
                s.grid((22, 7), |u, v| { let (sn, co) = (u * TAU * -e).sin_cos(); [c[0] + co * r * v.max(0.02), c[1] + sn * r * v.max(0.02), c[2] + e * 0.004] }, |p, _| {
                    let d = (p[0] - c[0]).hypot(p[1] - c[1]) / r;
                    if d > 0.93 { c0 } else { mix([0.30, 0.20, 0.11], [0.58, 0.43, 0.27], 0.5 + 0.45 * (d * 40.0).sin()) }
                }, Move::Still);
            }
            for (p, q, r) in [([0.02, 0.12, 0.1], [0.19, 0.23, 0.25], 0.030f32), ([0.0, 0.11, -0.2], [-0.17, 0.20, -0.31], 0.026), ([0.01, 0.13, 0.30], [0.05, 0.27, 0.36], 0.018)] {
                let mid = add(mul(add(p, q), 0.5), [0.0, 0.03, 0.0]);
                s.pipe(&[(p, r * 1.5), (mid, r * 0.8), (q, r * 0.25)], (9, 6), |u, _| 1.0 + 0.10 * (u * TAU * 3.0).sin(), &bark, Move::Still);
            }
        }
        Stump => {
            let bark = |p: P, n: P| {
                let a = p[2].atan2(p[0]);
                let c = mix([0.075, 0.053, 0.036], [0.275, 0.200, 0.130], 0.45 + 1.0 * n3([a.cos() * 3.0, p[1] * 0.7, a.sin() * 3.0], 3.0, 3) + 0.25 * n3(p, 20.0, 1));
                mix(c, [0.120, 0.225, 0.045], step(0.1, 0.5, 0.35 - p[1] + 0.6 * fbm(p, 3.0, 8) + 0.3 * n[1]) * 0.8)
            };
            s.pillar((44, 12), |v| { let r = 0.40 + 0.26 * (1.0 - v).powi(5); ([0.0, 0.9 * v - 0.02, 0.0], r, r) }, |d, v| {
                let a = d[2].atan2(d[0]);
                1.0 + (0.05 + 0.24 * (1.0 - v).powi(3)) * (a * 5.0 + 0.7).sin() + 0.030 * (a * 23.0 + 3.0 * n3([d[0], v * 2.0, d[2]], 2.0, 6)).sin()
            }, &bark, Move::Still);
            s.grid((30, 12), |u, v| { let (sn, c) = (-u * TAU).sin_cos(); let r = 0.40 * v.max(0.01); [c * r, 0.885 + 0.012 * n3([c * r, 0.0, sn * r], 7.0, 2), sn * r] }, |p, _| {
                let d = p[0].hypot(p[2]) + 0.012 * n3(p, 6.0, 3);
                let crack = step(0.90, 0.99, (p[2].atan2(p[0]) * 2.5 + 0.6).sin()) * step(0.05, 0.2, d);
                mul(if d > 0.375 { [0.13, 0.09, 0.06] } else { mix([0.34, 0.235, 0.135], [0.60, 0.455, 0.285], 0.5 + 0.42 * (d * 125.0).sin()) }, 1.0 - 0.55 * crack)
            }, Move::Still);
        }
        Banana => {
            s.pipe(&[([0.0, -0.02, 0.0], 0.075), ([0.0, 0.10, 0.0], 0.056), ([0.01, 0.35, 0.0], 0.046), ([0.01, 0.55, 0.0], 0.030)], (12, 8), |u, v| 1.0 + 0.06 * (u * TAU * 2.0 + v * 9.0).sin(), &|p, _| mix([0.15, 0.105, 0.050], [0.27, 0.36, 0.11], p[1] * 1.7 + 0.9 * n3([p[0] * 3.0, p[1], p[2] * 3.0], 7.0, 4)), Move::Still);
            for i in 0..10u32 {
                let (yaw, len) = (i as f32 * 2.39996, 0.46 + 0.16 * rnd(i));
                let m = Move::Wind(1.2);
                // Torn between the veins
                for (e, side) in [(-1.0f32, 0), (1.0, 1)] {
                    let _ = side;
                    let (sn, c) = yaw.sin_cos();
                    let (rise, droop) = (0.50 - 0.02 * i as f32, 0.28 + 0.10 * rnd(i + 7));
                    let at = |t: f32| [0.01 + c * len * t, 0.52 + rise * t * (2.0 - t) - droop * t * t, sn * len * t];
                    for j in 0..12u32 {
                        let (t0, t1) = (0.10 + 0.90 * j as f32 / 12.0, 0.10 + 0.90 * (j + 1) as f32 / 12.0);
                        let w = |t: f32| 0.090 * (PI * (0.10 + 0.88 * t)).sin().max(0.05).powf(0.6);
                        let tear = if rnd(i * 30 + j * 2 + side) > 0.55 { 0.022 } else { 0.0 };
                        let hang = -0.35 - 0.35 * rnd(i * 17 + j + side * 90);
                        let edge = |t: f32, back: f32| { let p = at(t); let q = w(t); [p[0] - sn * e * q + c * (0.03 - back), p[1] + hang * q, p[2] + c * e * q + sn * (0.03 - back)] };
                        let col = mul(mix([0.075, 0.225, 0.040], [0.180, 0.340, 0.070], 0.3 + 0.5 * t0), 0.86 + 0.28 * rnd(i * 13 + j));
                        let n = unit([-sn * e * 0.35, 1.0, c * e * 0.35]);
                        let v = [(at(t0), mul(col, 1.35)), (edge(t0, 0.0), col), (edge(t1, tear), col), (at(t1), mul(col, 1.35))].map(|(p, c)| s.vert(p, n, c, m));
                        s.indices.extend([v[0], v[1], v[2], v[0], v[2], v[3]]);
                    }
                }
            }
        }
        Pebbles => {
            for i in 0..9u32 {
                let (a, r) = (i as f32 * 2.4, 0.44 * (i as f32 / 9.0).sqrt());
                let q = 0.07 + 0.15 * rnd(i + 3);
                let t = 0.75 + 0.5 * rnd(i + 30);
                s.stone([a.cos() * r, q * 0.4, a.sin() * r], [q * 1.25, q * 0.85, q * 1.1], i + 1, (12, 7), 5, 0.10, &grey(i, mul(ROCK, t), mul(ROCK_HI, t), 0.2));
            }
        }
        Boulder => {
            s.stone([0.0, 0.36, 0.0], [0.70, 0.66, 0.60], 3, (40, 24), 13, 0.13, &grey(3, ROCK, ROCK_HI, 1.0));
            s.stone([0.55, 0.10, 0.30], [0.30, 0.25, 0.28], 7, (20, 12), 8, 0.13, &grey(7, ROCK, ROCK_HI, 0.8));
            s.stone([-0.5, 0.06, -0.36], [0.24, 0.19, 0.26], 9, (18, 11), 8, 0.13, &grey(9, ROCK, ROCK_HI, 0.8));
        }
        Saguaro => {
            let paint = |p: P, n: P| { let _ = n; mix([0.080, 0.165, 0.065], [0.235, 0.365, 0.150], 0.5 + 0.9 * n3([p[0] * 2.0, p[1] * 0.4, p[2] * 2.0], 9.0, 2)) };
            let rib = |k: f32| move |u: f32, v: f32| (1.0 + 0.10 * (u * TAU * k).cos()) * (1.0 - step(0.93, 1.0, v) * 0.35 * v);
            let trunk = [([0.0, -0.01, 0.0], 0.046f32), ([0.0, 0.25, 0.0], 0.058), ([0.0, 0.55, 0.0], 0.059), ([0.0, 0.85, 0.0], 0.054), ([0.0, 0.96, 0.0], 0.040), ([0.0, 0.995, 0.0], 0.004)];
            s.pipe(&trunk, (42, 26), rib(14.0), &paint, Move::Still);
            let mut needles = |p: P, r: f32, k: u32, n: u32| for i in 0..n { let (sn, c) = (i as f32 / n as f32 * TAU).sin_cos(); s.spines([p[0] + c * r, p[1], p[2] + sn * r], [c, 0.1, sn], 0.020, i + k * 20); };
            for j in 0..15 { needles([0.0, 0.06 + 0.06 * j as f32, 0.0], 0.062, j, 14); }
            for (x, z, y, t) in [(1.0f32, 0.2f32, 0.40f32, 0.80f32), (-0.9, -0.3, 0.50, 0.90), (0.2, -1.0, 0.34, 0.60)] {
                let p = |r: f32, h: f32| [x * r, h, z * r];
                s.pipe(&[(p(0.03, y), 0.030), (p(0.11, y + 0.005), 0.036), (p(0.17, y + 0.05), 0.039), (p(0.18, y + 0.14), 0.040), (p(0.18, t - 0.05), 0.037), (p(0.18, t - 0.01), 0.022), (p(0.18, t), 0.003)], (30, 22), rib(10.0), &paint, Move::Still);
            }
        }
        Hoodoo => {
            let paint = beds(5, 9.0, [0.36, 0.145, 0.075], [0.80, 0.55, 0.36]);
            let width = |v: f32| 0.105 + 0.17 * (1.0 - v).powi(4) + 0.035 * n3([0.0, v, 0.0], 7.0, 3) + 0.03 * n3([5.0, v, 0.0], 17.0, 4);
            s.pillar((44, 46), |v| ([0.02 * (v * 5.0).sin(), v * 0.84 - 0.03, 0.015 * (v * 4.0).cos()], width(v), width(v) * 0.92), |d, v| 1.0 + 0.30 * fbm([d[0], v * 1.4, d[2]], 1.5, 9) + 0.10 * n3([d[0] * 1.4, v * 3.0, d[2] * 1.4], 5.0, 2), &paint, Move::Still);
            // Cap of harder rock
            s.stone([0.02, 0.90, 0.0], [0.215, 0.105, 0.19], 12, (36, 16), 9, 0.12, &beds(8, 12.0, [0.27, 0.115, 0.070], [0.52, 0.27, 0.16]));
            for i in 0..5u32 { let (sn, c) = (i as f32 * 1.7).sin_cos(); let q = 0.03 + 0.04 * rnd(i); s.stone([c * 0.30, 0.01, sn * 0.28], [q, q * 0.7, q], i + 60, (10, 6), 5, 0.12, &paint); }
        }
        Arch => {
            let paint = beds(21, 7.0, [0.38, 0.150, 0.075], [0.74, 0.44, 0.26]);
            let path: Vec<(P, f32)> = (0..13).map(|i| {
                let a = PI * (1.0 - i as f32 / 12.0);
                ([a.cos() * 0.68, a.sin() * 0.80 - if i == 0 || i == 12 { 0.10 } else { 0.0 }, 0.04 * (i as f32 * 1.3).sin()], 0.155 + 0.13 * a.cos().abs().powi(3) + 0.02 * n3([i as f32, 0.0, 0.0], 0.7, 4))
            }).collect();
            s.pipe(&path, (34, 72), |u, v| {
                let (sn, c) = (u * TAU).sin_cos();
                let a = PI * (1.0 - v);
                let p = [a.cos() * 0.68 + 0.2 * c * a.cos(), a.sin() * 0.8 + 0.2 * c * a.sin(), 0.2 * sn];
                let bed = n3([0.0, p[1], 0.0], 11.0, 8);
                1.0 + 0.42 * fbm(p, 2.6, 5) + 0.09 * bed
            }, &paint, Move::Still);
            for i in 0..9u32 { let e = if i % 2 == 0 { 0.68 } else { -0.68 }; let (sn, c) = (i as f32 * 2.1).sin_cos(); let q = 0.05 + 0.07 * rnd(i); s.stone([e + c * 0.27, 0.01, sn * 0.30], [q, q * 0.7, q], i + 70, (12, 7), 7, 0.12, &paint); }
        }
        TermiteMound => {
            let clay = |p: P, n: P| mix([0.300, 0.150, 0.078], [0.640, 0.385, 0.230], 0.45 + 0.9 * fbm(p, 5.0, 3) + 0.35 * n3(p, 30.0, 6) + 0.2 * n[1]);
            for i in 0..6u32 {
                let (sn, c) = (i as f32 * 1.26).sin_cos();
                let (r, h) = if i == 0 { (0.0, 1.0) } else { (0.17, 0.42 + 0.40 * rnd(i)) };
                s.pillar((30, 20), |v| { let w = (0.045 + 0.20 * (1.0 - v).powf(0.8)) * (1.0 - step(0.90, 1.0, v) * 0.85) * if i == 0 { 1.0 } else { 0.72 }; ([c * r * (1.0 - 0.3 * v) + 0.05 * n3([v, i as f32, 0.0], 2.5, 1), h * v - 0.03, sn * r * (1.0 - 0.3 * v)], w, w) }, |d, v| 1.0 + 0.22 * ((d[2].atan2(d[0])) * 5.0 + 3.0 * v + i as f32).sin() * (1.0 - v) + 0.40 * fbm([d[0], v * 2.6, d[2]], 2.0, i + 9), &clay, Move::Still);
            }
        }
        Steam => {
            // A hot spring: blue where it is deepest, bands of what lives in cooler water, crusts of sinter round it
            let edge = |a: f32| 0.36 * (1.0 + 0.16 * (a * 2.0 + 0.7).sin() + 0.08 * (a * 5.0).cos());
            s.grid((48, 14), |u, v| { let a = -u * TAU; let r = v.max(0.01) * 1.55; let (sn, c) = a.sin_cos(); let e = edge(a); let rim = (-((r - 1.05) / 0.10).powi(2)).exp(); [c * r * e, 0.012 + 0.030 * rim + 0.012 * step(1.0, 1.2, r) * n3([c * r * 4.0, 0.0, sn * r * 4.0], 2.0, 3) - 0.02 * step(1.3, 1.55, r), sn * r * e] }, |p, _| {
                let r = p[0].hypot(p[2]) / edge(-p[2].atan2(p[0]).abs() * if p[2] > 0.0 { -1.0 } else { 1.0 }) + 0.07 * n3(p, 13.0, 2);
                let stops = [(0.0, [0.010, 0.13, 0.30]), (0.45, [0.030, 0.36, 0.50]), (0.70, [0.16, 0.50, 0.36]), (0.84, [0.62, 0.56, 0.12]), (0.97, [0.66, 0.30, 0.06]), (1.12, [0.60, 0.42, 0.24]), (1.6, [0.62, 0.58, 0.50])];
                let i = stops.windows(2).position(|w| r < w[1].0).unwrap_or(5);
                mix(stops[i].1, stops[i + 1].1, (r - stops[i].0) / (stops[i + 1].0 - stops[i].0))
            }, Move::Still);
            for i in 0..11u32 { let (sn, c) = (i as f32 * 2.1).sin_cos(); let q = 0.02 + 0.035 * rnd(i); let r = 0.44 + 0.09 * rnd(i + 9); s.stone([c * r, 0.01, sn * r], [q * 1.3, q * 0.7, q], i + 40, (10, 6), 5, 0.12, &grey(i, [0.48, 0.42, 0.33], [0.78, 0.74, 0.64], 0.0)); }
        }
        IceTable | IcePeak => berg(s, k, (120, 60)),
        IceBlock | Iceberg => {
            let ice = |p: P, n: P| {
                let band = step(0.10, 0.22, n3([p[0] * 0.3, p[1] + p[0] * 0.25, p[2] * 0.3], 6.0, 4));
                let c = mix([0.36, 0.62, 0.75], [0.90, 0.945, 0.97], 0.42 + 0.55 * n[1] + 0.6 * fbm(p, 4.0, 2));
                mix(c, [0.16, 0.48, 0.66], band * 0.35 * (1.0 - n[1].max(0.0)))
            };
            s.stone([0.0, 0.20, 0.0], [0.70, 0.72, 0.56], 5, (44, 26), 15, 0.045, &ice);
            s.stone([0.36, 0.05, 0.22], [0.44, 0.46, 0.40], 15, (28, 16), 11, 0.045, &ice);
            s.stone([-0.40, 0.0, -0.16], [0.40, 0.40, 0.42], 25, (28, 16), 11, 0.045, &ice);
            for i in 0..6u32 { let (sn, c) = (i as f32 * 1.1 + 0.4).sin_cos(); let q = 0.05 + 0.06 * rnd(i); s.stone([c * 0.78, 0.0, sn * 0.66], [q, q * 0.8, q], i + 80, (12, 7), 7, 0.05, &ice); }
            if k == Iceberg {
                s.stone([0.05, -0.5, 0.0], [1.0, 0.74, 0.86], 35, (30, 16), 10, 0.10, &|p, n| mix([0.045, 0.21, 0.33], [0.24, 0.54, 0.66], 0.5 + 0.4 * n[1] + 0.6 * fbm(p, 3.0, 5)));
            }
        }
        SeaStack => {
            let bed = beds(51, 8.0, [0.145, 0.128, 0.115], [0.440, 0.390, 0.330]);
            let paint = |p: P, n: P| {
                let wet = 1.0 - 0.55 * (1.0 - step(0.0, 0.10, p[1] + 0.03 * n3(p, 9.0, 2)));
                // Turf on every ledge, white from the birds below
                let turf = step(0.45, 0.70, n[1] + 0.3 * n3(p, 8.0, 6)) * step(0.30, 0.55, p[1]);
                let c = mix(mul(bed(p, n), wet), [0.60, 0.59, 0.54], step(0.16, 0.34, n3([p[0] * 5.0, p[1], p[2] * 5.0], 3.0, 7)) * step(0.45, 0.6, p[1]) * 0.4);
                mix(c, mix([0.11, 0.20, 0.05], [0.27, 0.38, 0.12], 0.5 + n3(p, 14.0, 3)), turf)
            };
            let width = |v: f32| 0.155 + 0.20 * (1.0 - v).powf(1.8) + 0.018 * n3([0.0, v, 0.0], 9.0, 5) - 0.13 * step(0.93, 1.0, v);
            s.pillar((56, 54), |v| ([0.10 * v, 1.32 * v - 0.36, 0.02], width(v), width(v) * 0.86), |d, v| 1.0 + 0.52 * fbm([d[0], v * 1.8, d[2]], 1.6, 31) + 0.10 * n3([d[0], v * 9.0, d[2]], 1.6, 8) + 0.06 * n3([d[0] * 3.0, v * 6.0, d[2] * 3.0], 3.0, 9), &paint, Move::Still);
            for i in 0..5u32 { let (sn, c) = (i as f32 * 1.4 + 0.5).sin_cos(); let q = 0.07 + 0.08 * rnd(i); s.stone([c * 0.40, -0.02, sn * 0.38], [q, q, q], i + 90, (16, 9), 8, 0.14, &paint); }
        }
        DeadTree => {
            let (c0, c1) = ([0.230, 0.195, 0.160], [0.520, 0.470, 0.405]);
            s.pipe(&[([0.0, -0.02, 0.0], 0.085), ([0.0, 0.05, 0.0], 0.058), ([0.03, 0.30, 0.01], 0.043), ([0.0, 0.58, 0.03], 0.029)], (22, 14), |u, v| 1.0 + (0.08 + 0.20 * (1.0 - v).powi(6)) * (u * TAU * 5.0 + 4.0 * v).sin() + 0.04 * (u * TAU * 13.0).sin(), &|p, _| mix(c0, c1, 0.45 + 1.1 * n3([p[0] * 5.0, p[1] * 0.6, p[2] * 5.0], 6.0, 3)), Move::Still);
            s.bough([0.0, 0.57, 0.03], [0.12, 1.0, -0.05], 0.20, 0.028, 3, 4, (0.12, 0.62), c0, c1, Move::Still);
            for i in 0..6u32 {
                let (sn, c) = (i as f32 * 2.2).sin_cos();
                let y = 0.26 + 0.06 * i as f32;
                s.bough([0.02 * (1.0 - y), y, 0.015], unit([c, 0.55, sn]), 0.19 - 0.012 * i as f32, 0.018, 2, i + 11, (0.10, 0.7), c0, c1, Move::Still);
            }
        }
        Crystal => {
            for i in 0..11u32 {
                let (a, big) = (i as f32 * 2.4, i < 5);
                let h = if big { 0.55 + 0.45 * rnd(i + 60) } else { 0.20 + 0.25 * rnd(i + 60) };
                let lean = if big { 0.32 } else { 0.95 };
                let (sn, c) = a.sin_cos();
                let up = unit([c * lean, 1.0, sn * lean]);
                let base = [c * 0.10 * lean, -0.05, sn * 0.10 * lean];
                let x = unit(cross(up, [0.3, 0.1, 0.9]));
                let z = cross(up, x);
                let r = h * (0.095 + 0.03 * rnd(i + 5));
                let at = |k: usize, y: f32, q: f32| { let (s, c) = (k as f32 / 6.0 * TAU).sin_cos(); let q = q * if k % 2 == 0 { 1.0 } else { 0.9 }; add(add(base, mul(up, y)), add(mul(x, c * q), mul(z, s * q))) };
                let tip = add(add(base, mul(up, h)), mul(x, r * 0.15));
                for k in 0..6 {
                    let t = 0.55 + 0.40 * rnd(i * 7 + k as u32);
                    // The faces end at different heights
                    let (e0, e1) = (h * (0.72 + 0.08 * rnd(i * 6 + k as u32)), h * (0.72 + 0.08 * rnd(i * 6 + (k as u32 + 1) % 6)));
                    s.flat(&[at(k, 0.0, r * 0.92), at(k + 1, 0.0, r * 0.92), at(k + 1, e1, r), at(k, e0, r)], [t, t * 0.97, t * 0.95], Move::Still);
                    s.flat(&[at(k, e0, r), at(k + 1, e1, r), tip], [0.98 * t + 0.08; 3], Move::Still);
                }
            }
            for i in 0..6u32 { let (sn, c) = (i as f32 * 1.1).sin_cos(); let q = 0.10 + 0.07 * rnd(i); s.stone([c * 0.17, 0.0, sn * 0.17], [q, q * 0.6, q], i + 20, (12, 7), 6, 0.12, &grey(i, ROCK, ROCK_HI, 0.0)); }
        }
        BrainCoral => {
            let maze = |d: P| { let p = add(d, mul([n3(d, 3.0, 1), n3(d, 3.0, 2), n3(d, 3.0, 3)], 0.22)); (n3(p, 5.2, 7) * 13.0).sin() };
            s.pillar((84, 44), |v| { let b = (v * 0.62 - 0.12) * PI; ([0.0, 0.30 + b.sin() * 0.66, 0.0], 0.72 * b.cos().max(0.002), 0.68 * b.cos().max(0.002)) }, |d, v| { let b = (v * 0.62 - 0.12) * PI; let q = b.cos(); 1.0 + 0.030 * maze([d[0] * q, b.sin(), d[2] * q]) + 0.06 * n3([d[0], v, d[2]], 1.6, 4) }, &|p, _| { let d = unit(sub(p, [0.0, 0.30, 0.0])); mix([0.22, 0.17, 0.085], [0.80, 0.62, 0.36], 0.55 + 0.45 * maze(d)) }, Move::Still);
        }
        StagCoral => {
            for i in 0..9u32 {
                let (sn, c) = (i as f32 * 2.4).sin_cos();
                s.bough([c * 0.06, -0.02, sn * 0.06], unit([c * 0.75, 0.9, sn * 0.75]), 0.40, 0.042, 2, i + 3, (0.38, 0.65), [0.42, 0.27, 0.21], [0.96, 0.84, 0.78], Move::Still);
            }
        }
        TableCoral => {
            s.pillar((20, 8), |v| ([0.0, 0.80 * v, 0.0], 0.20 - 0.24 * v + 0.30 * v * v * v, 0.20 - 0.24 * v + 0.30 * v * v * v), |d, v| 1.0 + 0.2 * fbm([d[0], v * 2.0, d[2]], 2.0, 3), &|p, _| mix([0.24, 0.17, 0.14], [0.46, 0.34, 0.27], 0.5 + n3(p, 9.0, 1)), Move::Still);
            for (c, r, seed) in [([0.0f32, 0.84f32, 0.0f32], 0.98f32, 6u32), ([0.24, 0.58, 0.18], 0.62, 8), ([-0.30, 0.46, -0.16], 0.45, 10)] {
                for e in [1.0f32, -1.0] {
                    s.grid((40, 10), |u, v| { let (sn, co) = (-u * TAU * e).sin_cos(); let q = v.max(0.01) * r * (1.0 + 0.16 * n3([co, sn, seed as f32], 1.7, seed)); let bump = if e > 0.0 { 0.022 * (n3([co * q, 0.0, sn * q], 13.0, 2) + 1.0) } else { -0.05 * (1.0 - v) }; [c[0] + co * q, c[1] + 0.07 * v * v + bump, c[2] + sn * q] }, |p, _| {
                        let rim = step(0.80, 1.02, (p[0] - c[0]).hypot(p[2] - c[2]) / r);
                        let base = mix([0.30, 0.215, 0.13], [0.68, 0.55, 0.36], 0.4 + 0.9 * n3([p[0], 0.0, p[2]], 13.0, 2));
                        mul(mix(base, [0.86, 0.80, 0.70], rim * 0.7), if e > 0.0 { 1.0 } else { 0.5 })
                    }, Move::Still);
                }
            }
        }
        TubeSponge => {
            for i in 0..9u32 {
                let (a, r) = (i as f32 * 2.4, 0.11 * (i as f32).sqrt());
                let h = 0.42 + 0.58 * rnd(i + 70);
                let (sn, c) = a.sin_cos();
                let at = |v: f32| [c * r * (1.0 + 0.55 * v), h * v, sn * r * (1.0 + 0.55 * v)];
                // Up the outside, over the lip and down inside
                s.grid((18, 16), |u, v| {
                    let (su, cu) = (u * TAU).sin_cos();
                    let (y, w) = if v < 0.72 { let t = v / 0.72; (t, 0.058 + 0.040 * (t * 2.6).sin().max(0.0) + 0.012 * n3([cu, t * 5.0, su], 1.8, i)) } else { let t = (v - 0.72) / 0.28; (1.0 + 0.02 * (t * PI).sin() - 0.55 * t * t, 0.074 - 0.030 * t.sqrt()) };
                    let p = at(y);
                    [p[0] + cu * w, p[1], p[2] + su * w]
                }, |p, n| { let q = at(p[1] / h); let inside = dot(n, [p[0] - q[0], 0.0, p[2] - q[2]]) < 0.0; mul(mix([0.50, 0.32, 0.07], [0.95, 0.74, 0.24], 0.25 + 0.6 * p[1] / h + 0.8 * n3(p, 14.0, i)), if inside { 0.28 } else { 1.0 }) }, Move::Still);
            }
        }
        GiantClam => {
            for e in [-1.0f32, 1.0] {
                let fold = |u: f32| (u * 5.0 * TAU).cos();
                // Half a shell with five folds, then the mantle inside
                s.grid((50, 10), |u, v| {
                    let u = if e > 0.0 { u } else { 1.0 - u };
                    let x = (u * 2.0 - 1.0) * (0.45 + 0.45 * v.powf(0.6));
                    let y = 0.02 + 0.66 * v.powf(0.75) * (1.0 - 0.32 * (u * 2.0 - 1.0).powi(2)) + 0.07 * v * fold(u);
                    [x, y, e * (0.10 + 0.30 * (v * PI * 0.80).sin() + 0.05 * v * fold(u))]
                }, |p, _| mix([0.34, 0.31, 0.26], [0.82, 0.78, 0.70], 0.5 + 0.35 * (p[1] * 42.0).sin() + 0.5 * n3(p, 9.0, 3)), Move::Still);
                s.grid((50, 6), |u, v| {
                    let u = if e > 0.0 { u } else { 1.0 - u };
                    let x = (u * 2.0 - 1.0) * 0.84 * (1.0 - 0.10 * v);
                    [x, (0.60 - 0.18 * (u * 2.0 - 1.0).powi(2)) + 0.075 * (1.0 - v) * fold(u) + 0.05 * (v * PI).sin(), e * (0.25 * (1.0 - v) + 0.045 * (1.0 - v) * fold(u) + 0.02)]
                }, |p, _| mix([0.015, 0.10, 0.34], [0.10, 0.62, 0.74], 0.5 + 1.2 * n3(p, 11.0, 5) + 0.4 * n3(p, 34.0, 6)), Move::Still);
            }
        }
        Urchin => {
            s.ball([0.0, 0.35, 0.0], [0.28; 3], 0.0, 1, [0.02, 0.012, 0.02], [0.10, 0.035, 0.11], Move::Still);
            for i in 0..170u32 {
                let (y, a) = (1.0 - i as f32 / 170.0 * 1.55, i as f32 * 2.39996);
                let r = (1.0 - y * y).max(0.0).sqrt();
                let d = unit([a.cos() * r + 0.2 * (rnd(i) - 0.5), y + 0.2 * (rnd(i + 200) - 0.5), a.sin() * r + 0.2 * (rnd(i + 400) - 0.5)]);
                let c = [0.0, 0.35, 0.0];
                s.tube(&[(add(c, mul(d, 0.25)), 0.012), (add(c, mul(d, 0.55 + 0.22 * rnd(i + 600))), 0.002)], 3, [0.055, 0.02, 0.07], [0.30, 0.14, 0.34], Move::Still);
            }
        }
        SoftCoral => {
            let m = Move::Tide(1.1);
            for i in 0..7u32 {
                let (sn, c) = (i as f32 * 0.95).sin_cos();
                let h = 0.6 + 0.4 * rnd(i + 80);
                s.pipe(&[([0.0, -0.02, 0.0], 0.075), ([c * 0.12, h * 0.4, sn * 0.12], 0.052), ([c * 0.27, h * 0.85, sn * 0.27], 0.030)], (9, 7), |_, _| 1.0, &|p, _| mix([0.70, 0.52, 0.58], [0.93, 0.80, 0.84], 0.5 + n3(p, 12.0, i)), m);
                for j in 0..8u32 {
                    let t = 0.45 + 0.42 * j as f32 / 8.0;
                    let (sj, cj) = (j as f32 * 2.4 + i as f32).sin_cos();
                    let from = [c * 0.30 * t, h * t, sn * 0.30 * t];
                    let to = add(from, [cj * 0.105, 0.075, sj * 0.105]);
                    s.tube(&[(from, 0.016), (to, 0.010)], 4, [0.90, 0.70, 0.76], [0.92, 0.55, 0.68], m);
                    s.leaves(to, [0.050, 0.045, 0.050], 22, (0.036, 0.026), i * 90 + j * 7, [0.62, 0.15, 0.32], [0.98, 0.58, 0.72], m);
                }
            }
        }
        SeaRock => {
            let grown = |p: P, n: P| {
                let c = grey(61, [0.105, 0.095, 0.100], [0.370, 0.330, 0.300], 0.0)(p, n);
                let q = n3(p, 4.0, 13);
                mix(c, if q > 0.0 { [0.62, 0.24, 0.28] } else { [0.24, 0.34, 0.13] }, step(0.10, 0.30, q.abs()) * step(-0.3, 0.3, n[1]) * 0.75)
            };
            s.stone([0.0, 0.25, 0.0], [0.76, 0.64, 0.66], 61, (40, 24), 10, 0.24, &grown);
            for i in 0..5u32 { let (sn, c) = (i as f32 * 1.7).sin_cos(); s.stone([c * 0.62, 0.06, sn * 0.56], [0.17, 0.13, 0.16], i + 5, (14, 8), 6, 0.2, &grown); }
        }
        Skerry => {
            let paint = |p: P, n: P| {
                let c = beds(131, 9.0, [0.085, 0.078, 0.072], [0.370, 0.335, 0.295])([p[0] * 0.3, p[1] * 0.4 + p[0] * 0.9, p[2] * 0.3], n);
                mix(mul(c, 0.62 + 0.38 * step(0.02, 0.25, p[1])), [0.10, 0.12, 0.05], step(0.1, 0.3, 0.16 - p[1] + 0.3 * n3(p, 7.0, 2)) * 0.7)
            };
            for i in 0..9u32 {
                let (x, z) = (-0.72 + 0.18 * i as f32, 0.34 * (rnd(i + 3) - 0.5));
                let h = (1.0 - (x * 0.95).powi(2)) * (0.42 + 0.34 * rnd(i + 11));
                s.stone([x, h * 0.22, z], [0.19, h * 0.84, 0.34 + 0.26 * rnd(i + 17)], i + 131, (26, 18), 12, 0.22, &paint);
            }
        }
        Smoker => {
            for (i, (x, z, h)) in [(0.0f32, 0.0f32, 1.0f32), (0.22, 0.10, 0.62), (-0.18, 0.16, 0.74), (0.02, -0.24, 0.45), (0.16, -0.14, 0.34)].into_iter().enumerate() {
                let i = i as u32;
                s.pillar((26, 28), |v| { let w = h * (0.055 + 0.115 * (1.0 - v).powf(1.4)); ([x + 0.025 * (v * 6.0 + i as f32).sin(), h * v - 0.02, z], w, w) }, |d, v| 1.0 + 0.75 * fbm([d[0], v * 3.4, d[2]], 1.9, i * 7 + 2) + 0.22 * n3([d[0] * 2.0, v * 9.0, d[2] * 2.0], 2.0, i), &|p, _| {
                    let o = n3(p, 5.0, 21);
                    mix(mix([0.030, 0.027, 0.030], [0.20, 0.155, 0.115], 0.4 + 1.1 * n3(p, 16.0, 4)), if o > 0.0 { [0.46, 0.20, 0.05] } else { [0.52, 0.47, 0.32] }, step(0.14, 0.30, o.abs()) * 0.75)
                }, Move::Still);
                s.ball([x + 0.025 * (6.0 + i as f32).sin(), h * 0.985, z], [0.036 * h, 0.010, 0.036 * h], 0.0, 1, [0.9, 0.20, 0.03], [1.0, 0.36, 0.06], Move::Glow(1.2));
            }
        }
        Reed | Cattail => {
            let ribbon = |s: &mut Shapes, p: P, yaw: f32, len: f32, up: f32, w: f32, seed: u32| {
                let (sn, c) = yaw.sin_cos();
                let at = |v: f32| [p[0] + c * len * v * v, p[1] + up * (v * 1.35 - 0.55 * v * v), p[2] + sn * len * v * v];
                let n = unit([-c * 0.5, 0.9, -sn * 0.5]);
                let rows: Vec<[u32; 2]> = (0..5).map(|j| { let v = j as f32 / 4.0; let q = w * (0.55 + 1.5 * v) * (1.0 - v.powi(2)) + 0.0006; let col = mul(mix(GREEN, [0.250, 0.345, 0.100], v), 0.8 + 0.4 * rnd(seed)); [-1.0f32, 1.0].map(|e| s.vert(add(at(v), [-sn * q * e, 0.0, c * q * e]), n, col, wind)) }).collect();
                for p in rows.windows(2) { s.indices.extend([p[0][0], p[0][1], p[1][0], p[0][1], p[1][1], p[1][0]]); }
            };
            let n = if k == Reed { 15u32 } else { 9 };
            for i in 0..n {
                let (a, r) = (i as f32 * 2.39996, 0.29 * ((i as f32 + 0.3) / n as f32).sqrt());
                let (sn, c) = a.sin_cos();
                let h = 0.70 + 0.30 * rnd(i);
                let lean = 0.05 + 0.05 * rnd(i + 60);
                let at = |v: f32| [c * (r + lean * v * v), h * v, sn * (r + lean * v * v)];
                s.tube(&[(at(0.0), 0.0040), (at(0.5), 0.0034), (at(0.82), 0.0024), (at(1.0), 0.0012)], 4, [0.21, 0.25, 0.085], [0.46, 0.41, 0.19], wind);
                if k == Reed {
                    for j in 0..5u32 { let v = 0.22 + 0.13 * j as f32; ribbon(s, at(v), a + 2.6 * j as f32 + rnd(i * 9 + j), 0.13 + 0.05 * rnd(i * 5 + j), 0.10, 0.0052, i * 9 + j); }
                    // The plume hangs to one side
                    for j in 0..38u32 {
                        let v = 0.80 + 0.20 * j as f32 / 38.0;
                        let b = a + 2.2 * (rnd(i * 50 + j) - 0.5);
                        let l = 0.055 * (1.25 - 2.6 * (v - 0.88).abs() * 3.0).clamp(0.25, 1.0);
                        s.leaf(at(v), b, l, 0.0060, 0.030, 0.045, [0.36, 0.26, 0.17], mul([0.66, 0.54, 0.38], 0.8 + 0.4 * rnd(j)), wind);
                    }
                } else {
                    for j in 0..3u32 { ribbon(s, [c * r, 0.0, sn * r], a + 2.1 * j as f32 + rnd(i * 9 + j), 0.08 + 0.12 * rnd(i * 5 + j), 0.62 + 0.32 * rnd(i * 7 + j), 0.0060, i * 9 + j); }
                    if i % 3 != 1 {
                        let rows: Vec<(P, f32)> = [(0.770f32, 0.003f32), (0.776, 0.0105), (0.80, 0.0128), (0.88, 0.0128), (0.904, 0.0105), (0.910, 0.003)].iter().map(|(v, q)| (at(*v), *q)).collect();
                        s.tube(&rows, 8, [0.150, 0.075, 0.036], [0.235, 0.120, 0.058], wind);
                    }
                }
            }
        }
        Flowers | AlpineFlower => {
            let col = if k == AlpineFlower { [1.0; 3] } else { [0.90, 0.86, 0.80] };
            for i in 0..14u32 {
                let (a, r) = (i as f32 * 2.39996, 0.62 * ((i as f32 + 0.4) / 14.0).sqrt());
                let (sn, c) = a.sin_cos();
                let h = 0.50 + 0.50 * rnd(i);
                let q = [c * r * 1.08, h, sn * r * 1.08];
                s.tube(&[([c * r, 0.0, sn * r], 0.0090), ([c * r * 1.02, h * 0.5, sn * r * 1.02], 0.0075), (q, 0.0055)], 4, GREEN, LIGHT, wind);
                for j in 0..5u32 { s.leaf([c * r, 0.0, sn * r], a + 1.3 * j as f32, 0.13 + 0.10 * rnd(i * 7 + j), 0.035, 0.12 + 0.14 * rnd(i * 5 + j), 0.07, GREEN, mul(LIGHT, 0.9), wind); }
                for j in 0..2u32 { let v = 0.35 + 0.25 * j as f32; s.leaf([c * r * (1.0 + 0.08 * v), h * v, sn * r * (1.0 + 0.08 * v)], a + 3.0 * j as f32, 0.09, 0.022, 0.07, 0.03, GREEN, LIGHT, wind); }
                // Green cup, two rings of petals and the yellow middle
                s.tube(&[([q[0], q[1] - 0.022, q[2]], 0.005), ([q[0], q[1] - 0.004, q[2]], 0.017)], 5, GREEN, LIGHT, wind);
                for (ring, m, l, w, rise) in [(0u32, 8, 0.098f32, 0.040f32, 0.022f32), (1, 6, 0.066, 0.034, 0.040)] {
                    for j in 0..m { s.leaf([q[0], q[1] + 0.004 * ring as f32, q[2]], (j as f32 + 0.5 * ring as f32) * TAU / m as f32 + rnd(i), l * (0.9 + 0.2 * rnd(i * 20 + j)), w, rise, 0.018, mul(col, 0.62), mul(col, 0.92 + 0.08 * rnd(j)), wind); }
                }
                s.ball([q[0], q[1] + 0.014, q[2]], [0.021, 0.013, 0.021], 0.15, i, [0.62, 0.38, 0.05], [0.95, 0.74, 0.16], wind);
            }
        }
        GoldGrass | BeachGrass | SeaGrass => {
            let (c0, c1) = match k {
                GoldGrass => ([0.24, 0.21, 0.075], [0.62, 0.49, 0.23]),
                BeachGrass => ([0.13, 0.20, 0.075], [0.43, 0.47, 0.23]),
                _ => ([0.035, 0.13, 0.035], [0.13, 0.35, 0.09]),
            };
            let m = if k == SeaGrass { Move::Tide(1.0) } else { wind };
            for i in 0..46u32 {
                let (a, r) = (i as f32 * 2.39996, 0.17 * (i as f32 / 46.0).sqrt());
                let (sn, c) = a.sin_cos();
                let (h, out, w) = (0.45 + 0.60 * rnd(i + 3), 0.10 + 0.40 * rnd(i), 0.011 + 0.008 * rnd(i + 90));
                let t = 0.75 + 0.5 * rnd(i + 50);
                let at = |v: f32| [c * (r + out * v * v), h * (v * 1.25 - 0.25 * v.powi(3)) - 0.02, sn * (r + out * v * v)];
                let n = unit([c * 0.6, 0.8, sn * 0.6]);
                let rows: Vec<[u32; 2]> = (0..4).map(|j| { let v = j as f32 / 3.0; let q = w * (1.0 - v * v) + 0.0012; let col = mul(mix(c0, c1, v * 1.1), t); [-1.0f32, 1.0].map(|e| s.vert(add(at(v), [-sn * q * e, 0.0, c * q * e]), n, col, m)) }).collect();
                for p in rows.windows(2) { s.indices.extend([p[0][0], p[0][1], p[1][0], p[0][1], p[1][1], p[1][0]]); }
                // Ears of the ripe ones
                if k == GoldGrass && i % 4 == 0 {
                    for j in 0..6 { let p = at(0.80 + 0.04 * j as f32); let e = if j % 2 == 0 { 1.0 } else { -1.0 }; s.leaf([p[0] - sn * 0.004 * e, p[1], p[2] + c * 0.004 * e], a + 1.2 * e, 0.030, 0.014, 0.045, 0.0, [0.55, 0.42, 0.19], [0.78, 0.65, 0.38], m); }
                }
            }
        }
        Heather => {
            for i in 0..20u32 {
                let (a, r) = (i as f32 * 2.39996, 0.40 * (i as f32 / 20.0).sqrt());
                let (sn, c) = a.sin_cos();
                let h = 0.50 + 0.50 * rnd(i + 4);
                let at = |v: f32| [c * (r + 0.16 * v), h * v, sn * (r + 0.16 * v)];
                s.tube(&[(at(0.0), 0.012), (at(0.5), 0.009), (at(1.0), 0.004)], 3, [0.16, 0.10, 0.055], [0.15, 0.20, 0.07], wind);
                for j in 0..34u32 {
                    let v = 0.14 + 0.86 * j as f32 / 34.0;
                    let bloom = j > 15;
                    let (sj, cj) = (j as f32 * 2.4 + a).sin_cos();
                    let way = unit([cj, if bloom { 0.1 } else { 0.8 }, sj]);
                    let l = if bloom { 0.070 * (1.25 - v) + 0.030 } else { 0.060 };
                    let (p, side) = (at(v), mul([-sj, 0.0, cj], if bloom { 0.030 } else { 0.007 }));
                    let col = mul(if bloom { mix([0.42, 0.15, 0.36], [0.80, 0.46, 0.74], rnd(i * 40 + j)) } else { mix(GREEN, LIGHT, rnd(i * 40 + j)) }, 0.9);
                    let q = add(p, mul(way, l * 0.6));
                    let at = [p, add(q, side), add(p, mul(way, l)), sub(q, side)].map(|p| s.vert(p, unit(add(way, [0.0, 0.7, 0.0])), col, wind));
                    s.indices.extend([at[0], at[1], at[2], at[0], at[2], at[3]]);
                }
            }
        }
        Skull => {
            let bone = |p: P, _: P| mix([0.52, 0.46, 0.35], [0.88, 0.84, 0.74], 0.62 + 0.9 * fbm(p, 6.0, 3));
            // Long muzzle, brow and the back of the head
            s.pipe(&[([0.0, 0.10, 0.56], 0.030), ([0.0, 0.12, 0.50], 0.070), ([0.0, 0.16, 0.30], 0.088), ([0.0, 0.24, 0.06], 0.140), ([0.0, 0.29, -0.12], 0.168), ([0.0, 0.27, -0.24], 0.110), ([0.0, 0.25, -0.29], 0.010)], (34, 28), |u, v| {
                let (sn, c) = (u * TAU).sin_cos();
                // Sockets on both sides, the hollow of the nose, a flat brow
                let e = ((v - 0.56) / 0.075).powi(2) + ((c.abs() - 0.92) / 0.20).powi(2) + ((sn - 0.10) / 0.42).powi(2);
                let nose = ((v - 0.17) / 0.07).powi(2) + (c / 0.38).powi(2) + ((sn - 1.0) / 0.4).powi(2);
                (1.0 - 0.16 * sn.max(0.0).powi(2)) * (1.0 - 0.42 * (-e).exp() - 0.45 * (-nose).exp())
            }, &|p, n| { let e = ((p[2] - 0.055) / 0.055).powi(2) + ((p[1] - 0.265) / 0.050).powi(2); mix(bone(p, n), [0.035, 0.028, 0.022], (-e).exp() * step(0.05, 0.10, p[0].abs()) * 1.3) }, Move::Still);
            for e in [-1.0f32, 1.0] {
                s.pipe(&[([e * 0.08, 0.35, -0.16], 0.055), ([e * 0.24, 0.40, -0.17], 0.046), ([e * 0.44, 0.45, -0.13], 0.036), ([e * 0.58, 0.60, -0.06], 0.022), ([e * 0.60, 0.74, 0.0], 0.003)], (14, 18), |u, v| 1.0 + 0.05 * (v * 90.0).sin() * (1.0 - v) + 0.03 * (u * TAU * 4.0).sin(), &|p, _| mix([0.50, 0.42, 0.30], [0.15, 0.125, 0.10], (p[0].abs() - 0.12) * 2.2 + 0.4 * n3(p, 14.0, 4)), Move::Still);
                for j in 0..5 { let z = 0.18 + 0.055 * j as f32; s.ball([e * 0.052, 0.075 + 0.012 * (5 - j) as f32, z], [0.016, 0.026, 0.024], 0.05, 1, [0.55, 0.50, 0.38], [0.86, 0.82, 0.70], Move::Still); }
            }
        }
        Starfish => {
            let wide = |a: f32| { let k = 0.5 + 0.5 * (a * 5.0).cos(); 0.27 + 0.73 * k.powf(2.6) };
            s.grid((70, 14), |u, v| {
                let a = -u * TAU;
                let (sn, c) = a.sin_cos();
                let q = v.max(0.01);
                let r = q * wide(a);
                let bump = 0.014 * (n3([c * r, 0.0, sn * r], 26.0, 4) + 0.4);
                [c * r, 0.17 * (1.0 - q.powf(2.4)).max(0.0).sqrt() * (1.0 - 0.45 * r) + bump, sn * r]
            }, |p, _| mix(mix([0.62, 0.18, 0.06], [0.95, 0.52, 0.22], 0.45 + 1.1 * n3(p, 9.0, 2)), [0.97, 0.86, 0.66], step(0.24, 0.38, n3(p, 26.0, 4))), Move::Still);
        }
        Shell => {
            let ribs = 15.0;
            s.grid((90, 14), |u, v| {
                let a = (u - 0.5) * 2.5;
                let r = v * (0.98 - 0.14 * (a * 1.05).powi(2)) + 0.012 * v * (a * ribs * 2.5).cos();
                [a.sin() * r, 0.04 + 0.30 * (v * PI * 0.94).sin().max(0.0).powf(0.8) * (1.0 - 0.28 * a * a) + 0.022 * v * (a * ribs * 2.5).cos(), a.cos() * r - 0.45]
            }, |p, _| { let r = p[0].hypot(p[2] + 0.45); let a = p[0].atan2(p[2] + 0.45); mix([0.68, 0.36, 0.30], [0.96, 0.87, 0.78], 0.55 + 0.30 * (r * 34.0).sin() + 0.25 * (a * ribs * 2.5).cos()) }, Move::Still);
            for e in [-1.0f32, 1.0] { s.flat(&[[0.0, 0.05, -0.50], [e * 0.26, 0.05, -0.50], [e * 0.23, 0.10, -0.32], [0.0, 0.14, -0.34]], [0.86, 0.70, 0.62], Move::Still); }
        }
        CottonGrass => {
            for i in 0..11u32 {
                let (a, r) = (i as f32 * 2.39996, 0.24 * (i as f32 / 11.0).sqrt());
                let (sn, c) = a.sin_cos();
                let h = 0.72 + 0.28 * rnd(i + 8);
                let top = [c * (r + 0.10), h, sn * (r + 0.10)];
                s.tube(&[([c * r, 0.0, sn * r], 0.007), ([c * (r + 0.03), h * 0.5, sn * (r + 0.03)], 0.006), (top, 0.004)], 3, [0.15, 0.20, 0.07], [0.34, 0.33, 0.15], wind);
                s.ball(top, [0.026, 0.030, 0.026], 0.2, i, [0.74, 0.73, 0.68], [0.96, 0.96, 0.93], wind);
                s.leaves([top[0], top[1] - 0.012, top[2]], [0.036, 0.040, 0.036], 46, (0.055, 0.012), i * 80, [0.70, 0.69, 0.64], [1.0, 1.0, 0.98], wind);
                for j in 0..3 { s.leaf([c * r, 0.0, sn * r], a + 1.3 * j as f32, 0.12, 0.016, 0.34 + 0.12 * rnd(i * 3 + j), 0.05, GREEN, [0.32, 0.36, 0.12], wind); }
            }
        }
        Anemone => {
            s.pillar((26, 9), |v| ([0.0, 0.40 * v - 0.02, 0.0], 0.33 - 0.09 * (v * PI).sin() - 0.02 * v, 0.33 - 0.09 * (v * PI).sin() - 0.02 * v), |d, v| 1.0 + 0.05 * (d[2].atan2(d[0]) * 13.0).sin() * (1.0 - v), &|p, _| mix([0.36, 0.13, 0.17], [0.70, 0.36, 0.38], 0.4 + 0.9 * p[1] + 0.8 * n3(p, 11.0, 2)), Move::Still);
            s.ball([0.0, 0.37, 0.0], [0.28, 0.05, 0.28], 0.0, 1, [0.40, 0.17, 0.18], [0.62, 0.34, 0.32], Move::Still);
            for i in 0..84u32 {
                let (a, q) = (i as f32 * 2.39996, ((i as f32 + 2.0) / 86.0).sqrt());
                let (sn, c) = a.sin_cos();
                let (r, l) = (0.27 * q, 0.42 + 0.20 * rnd(i));
                let at = |v: f32| { let o = r + l * (0.95 * q) * v + 0.03 * (v * 7.0 + i as f32).sin() * v; [c * o, 0.38 + l * (1.15 - 0.45 * q) * v - l * 0.55 * q * v * v, sn * o] };
                s.tube(&[(at(0.0), 0.019), (at(0.35), 0.017), (at(0.7), 0.014), (at(0.93), 0.012), (at(0.99), 0.018), (at(1.05), 0.004)], 5, [0.55, 0.36, 0.30], [0.96, 0.84, 0.66], Move::Tide(0.8));
            }
        }
        FanCoral => {
            // A flat lace of twigs that all keep to one plane
            fn twig(s: &mut Shapes, p: P, a: f32, len: f32, r: f32, left: u32, seed: u32) {
                let b = a + 0.35 * (rnd(seed) - 0.5);
                let z = 0.05 * (rnd(seed + 5) - 0.5);
                let q = [p[0] + b.sin() * len, p[1] + b.cos() * len, p[2] + z * len * 2.0];
                let t = left as f32 / 7.0;
                s.tube(&[(p, r), (q, r * 0.78)], if r > 0.012 { 6 } else { 3 }, mix([0.92, 0.60, 0.74], [0.44, 0.20, 0.34], t), mix([0.95, 0.66, 0.80], [0.44, 0.20, 0.34], (t - 0.14).max(0.0)), Move::Tide(1.3));
                if left > 0 {
                    let w = 0.30 + 0.24 * rnd(seed + 9);
                    for (k, e) in [-1.0f32, 1.0].into_iter().enumerate() {
                        let to = (a * 0.6 + b * 0.4 + e * w).clamp(-1.35, 1.35);
                        twig(s, q, to, len * (0.80 + 0.16 * rnd(seed + 3 + k as u32)), r * 0.72, left - 1, seed * 2 + 1 + k as u32);
                    }
                }
            }
            for (i, a) in [-0.62f32, 0.05, 0.66].into_iter().enumerate() { twig(s, [0.0, 0.0, 0.0], a, 0.215, 0.026, 6, 11 + i as u32 * 400); }
        }
        Bommie => {
            let rock = |p: P, n: P| {
                let q = fbm(p, 2.6, 13);
                let crust = if q > 0.0 { [0.66, 0.30, 0.42] } else { [0.52, 0.44, 0.20] };
                mix(grey(12, [0.135, 0.115, 0.120], [0.42, 0.36, 0.31], 0.0)(p, n), crust, step(0.10, 0.24, q.abs()) * step(-0.3, 0.3, n[1]) * 0.75)
            };
            s.stone([0.0, 0.22, 0.0], [0.90, 0.72, 0.84], 12, (54, 34), 9, 0.19, &rock);
            // Where a ray from the middle leaves the rock
            let net: Vec<(P, P)> = s.verts[s.verts.len() - 55 * 35 * VERTEX_FLOATS..].chunks_exact(VERTEX_FLOATS).map(|v| ([v[0], v[1], v[2]], [v[3], v[4], v[5]])).collect();
            let hue = [[0.86, 0.34, 0.40], [0.90, 0.66, 0.24], [0.52, 0.34, 0.76], [0.34, 0.66, 0.50], [0.92, 0.58, 0.44], [0.36, 0.52, 0.86]];
            for i in 0..46u32 {
                let row = 15 + (rnd(i * 5 + 2) * 19.0) as usize;
                let (p, n) = net[row.min(33) * 55 + (rnd(i * 7 + 1) * 54.0) as usize];
                let c = hue[(rnd(i + 300) * 5.99) as usize];
                let up = unit(add(n, [0.0, 0.6, 0.0]));
                let q = 0.06 + 0.08 * rnd(i + 70);
                match i % 4 {
                    0 => for j in 0..5u32 { let b = j as f32 * 1.26 + i as f32; s.bough(p, unit(add(up, [0.7 * b.cos(), 0.0, 0.7 * b.sin()])), q * 1.0, 0.014, 1, i * 9 + j, (0.3, 0.7), mul(c, 0.55), mix(c, [1.0; 3], 0.25), Move::Still) },
                    1 => { s.ball(p, [q * 1.0, q * 0.8, q], 0.12, i, mul(c, 0.45), c, Move::Still); }
                    2 => {
                        let c = mix(c, [0.5, 0.4, 0.3], 0.4);
                        for l in 0..3 { let at = add(p, mul(n, 0.02 + q * 0.3 * l as f32)); let at = [at[0], at[1] + 0.035 * l as f32, at[2]]; s.pillar((16, 3), |v| ([at[0] + n[0] * q * 0.5, at[1] + 0.02 * v, at[2] + n[2] * q * 0.5], (1.55 - 0.3 * l as f32) * q * (0.25 + 0.75 * (v * 2.4).sin().max(0.0)), (1.55 - 0.3 * l as f32) * q * (0.25 + 0.75 * (v * 2.4).sin().max(0.0))), |d, _| 1.0 + 0.2 * n3([d[0], d[2], l as f32], 1.9, i), &|_, n| mix(mul(c, 0.4), c, 0.6 + 0.4 * n[1]), Move::Still); }
                    }
                    _ => s.leaves(add(p, mul(n, 0.02)), [q, q * 0.8, q], 34, (q * 0.55, q * 0.32), i * 60, mul(c, 0.4), c, Move::Tide(0.8)),
                }
            }
        }
        MoonRock | MoonSlab | MoonRubble | MoonStones => {
            for b in crate::splat_things::moon_blocks(k, 0) {
                let (n, rows) = if b.r[0] > 0.3 { (30, 20) } else if b.r[0] > 0.12 { (18, 11) } else { (9, 5) };
                s.crag(&b, n, rows, [0.27, 0.265, 0.255], [0.47, 0.46, 0.44]);
            }
        }
        _ => crate::wild_mesh::plant(s, k),
    }
}
