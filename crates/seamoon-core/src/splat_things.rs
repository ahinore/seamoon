//! Rocks, wood that lies about, corals and sea plants as clouds of splats. Unlike the leaves of `splats.rs` every splat
//! has a colour of its own here, and says what it is made of; the shader adds the grain that is finer than a splat.
//!
//! Solid bodies are given by a distance (`skin`), what branches by its limbs (`limb`), what is thin by a surface (`sheet`).
//! In a packed splat the kind tells how it moves, see `STIFF` and the others, and the bits of phase and give hold the colour.

use crate::splats::{add, cross, dot, len, mul, order, sub, unit, Rng, Splat, LONGEST, V3};
use crate::wild_mesh::Flora;

/// Kinds that have models here, each in `KINDS` versions.
pub const THINGS: [Flora; 34] = [
    Flora::Boulder, Flora::Pebbles, Flora::Log, Flora::Stump, Flora::Driftwood, Flora::Mushrooms, Flora::Shell, Flora::Starfish,
    Flora::SeaRock, Flora::Bommie, Flora::BrainCoral, Flora::StagCoral, Flora::TableCoral, Flora::FanCoral, Flora::TubeSponge, Flora::Anemone,
    Flora::GiantClam, Flora::Urchin, Flora::SoftCoral, Flora::SeaGrass, Flora::Kelp, Flora::SeaPen, Flora::GlowCoral, Flora::TubeWorms,
    Flora::SeaStack, Flora::Skerry, Flora::Litter, Flora::Wrack, Flora::TermiteMound,
    Flora::MoonRock, Flora::MoonSlab, Flora::MoonRubble, Flora::MoonStones,
    Flora::Shingle,
];
pub const KINDS: usize = 2;

const TAU: f32 = std::f32::consts::TAU;

/// How a splat moves and lets light through: not at all; with the water; a light of its own; a thin leaf in the water.
const STIFF: u32 = 0;
const SOFT: u32 = 1;
const GLOW: u32 = 2;
const LEAF: u32 = 3;

/// What it is made of; the numbers are read by `thingLight`.
const STONE: u8 = 0;
/// Stone at the edge of the sea, with bands of what grows between the tides.
const SHORE: u8 = 1;
const CORAL: u8 = 2;
const WOOD: u8 = 3;
/// Moist and smooth.
const FLESH: u8 = 4;
/// Turf of algae and moss.
const TURF: u8 = 5;

#[derive(Clone, Copy)]
struct Paint {
    c: V3,
    of: u8,
    kind: u32,
}
const fn paint(c: V3, of: u8, kind: u32) -> Paint {
    Paint { c, of, kind }
}

fn mix(a: V3, b: V3, t: f32) -> V3 {
    add(mul(a, 1.0 - t.clamp(0.0, 1.0)), mul(b, t.clamp(0.0, 1.0)))
}
fn ease(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn hash(x: i32, y: i32, z: i32, s: u32) -> f32 {
    let mut h = (x as u32).wrapping_mul(0x8da6_b343) ^ (y as u32).wrapping_mul(0xd816_3841) ^ (z as u32).wrapping_mul(0xcb1a_b31f) ^ s.wrapping_mul(0x9e37_79b9);
    h = (h ^ (h >> 15)).wrapping_mul(0x2c1b_3c6d);
    h = (h ^ (h >> 12)).wrapping_mul(0x297a_2d39);
    ((h ^ (h >> 15)) & 0xff_ffff) as f32 / 16_777_215.0
}

/// Smooth noise, -1..1.
fn noise(p: V3, s: u32) -> f32 {
    let i = p.map(f32::floor);
    let f = [0, 1, 2].map(|k| { let t = p[k] - i[k]; t * t * (3.0 - 2.0 * t) });
    let at = |a: i32, b: i32, c: i32| hash(i[0] as i32 + a, i[1] as i32 + b, i[2] as i32 + c, s);
    let l = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let row = |b: i32, c: i32| l(at(0, b, c), at(1, b, c), f[0]);
    l(l(row(0, 0), row(1, 0), f[1]), l(row(0, 1), row(1, 1), f[1]), f[2]) * 2.0 - 1.0
}
fn fbm(p: V3, s: u32, octaves: u32) -> f32 {
    let (mut q, mut a, mut out) = (p, 0.55, 0.0);
    for k in 0..octaves {
        out += a * noise(q, s + k);
        // Turned a little each time, or the lattice shows
        q = [2.03 * (0.8 * q[0] + 0.6 * q[2]) + 7.1, 2.03 * q[1] + 3.7, 2.03 * (0.8 * q[2] - 0.6 * q[0]) + 1.9];
        a *= 0.5;
    }
    out
}

fn put(out: &mut Vec<Splat>, p: V3, n: V3, t: V3, long: f32, short: f32, open: f32, paint: Paint) {
    // 5, 6 and 5 bits of the root of each colour
    let q = |x: f32, m: f32| (x.clamp(0.0, 1.0).sqrt() * m).round() as u32;
    let word = q(paint.c[0], 31.0) | q(paint.c[1], 63.0) << 5 | q(paint.c[2], 31.0) << 11;
    let long = long.min(LONGEST);
    let t = unit(sub(t, mul(n, dot(n, t))));
    out.push(Splat { p, n, t, long, short: short.clamp(long * 0.02, long), shade: paint.of as f32 / 255.0, open, kind: paint.kind, phase: (word & 255) as f32 / 255.0, give: (word >> 8) as f32 / 255.0 * 1.5 });
}

fn some_way(rng: &mut Rng) -> V3 {
    let y = rng.s();
    let (s, c) = (rng.f() * TAU).sin_cos();
    let r = (1.0 - y * y).sqrt();
    [r * c, y, r * s]
}
fn across(n: V3) -> V3 {
    unit(if n[1].abs() < 0.9 { cross(n, [0.0, 1.0, 0.0]) } else { cross(n, [1.0, 0.0, 0.0]) })
}

/// Covers the surface where `f` (about the distance to it) is zero with splats `gap` apart, none closer. From a few points that
/// `start` gives near the surface it spreads over all that hangs together, so that no hole is left. `lowest`: nothing below it is ever seen.
fn skin(out: &mut Vec<Splat>, rng: &mut Rng, gap: f32, seeds: usize, lowest: f32, f: &dyn Fn(V3) -> f32, start: &dyn Fn(&mut Rng) -> V3, colour: &dyn Fn(V3, V3) -> Paint) {
    const MOST: usize = 120_000;
    let cell = |p: V3| p.map(|v| (v / gap).floor() as i32);
    let mut taken: std::collections::HashMap<[i32; 3], Vec<V3>> = std::collections::HashMap::new();
    let room = |taken: &std::collections::HashMap<[i32; 3], Vec<V3>>, p: V3, far: f32| {
        let c = cell(p);
        !(-1..=1).flat_map(|x| (-1..=1).flat_map(move |y| (-1..=1).map(move |z| [c[0] + x, c[1] + y, c[2] + z]))).filter_map(|k| taken.get(&k)).flatten().any(|q| len(sub(*q, p)) < far)
    };
    let slope = |p: V3, e: f32| {
        let (a, b, c, d) = (f([p[0] + e, p[1] - e, p[2] - e]), f([p[0] - e, p[1] - e, p[2] + e]), f([p[0] - e, p[1] + e, p[2] - e]), f([p[0] + e, p[1] + e, p[2] + e]));
        mul([a - b - c + d, -a - b + c + d, -a + b - c + d], 0.25 / e)
    };
    // Moves a point on to the surface
    let settle = |mut p: V3, e: f32| {
        for _ in 0..5 {
            let g = slope(p, e);
            let left = f(p);
            if left.abs() < gap * 0.06 {
                return Some((p, unit(g)));
            }
            p = sub(p, mul(unit(g), (left / len(g).max(0.25)).clamp(-0.12, 0.12)));
        }
        (f(p).abs() < gap * 0.5).then(|| (p, unit(slope(p, e))))
    };
    let mut found: Vec<(V3, V3)> = Vec::new();
    let mut next = 0;
    let mut tried = 0;
    while found.len() < MOST {
        let p = if tried < seeds {
            tried += 1;
            start(rng)
        } else if next < found.len() * 8 {
            // Around one that is there already
            let (p, n) = found[next / 8];
            let (s, c) = (((next % 8) as f32 + rng.f()) / 8.0 * TAU).sin_cos();
            next += 1;
            let x = across(n);
            add(p, mul(add(mul(x, c), mul(cross(n, x), s)), gap * (1.03 + 0.30 * rng.f())))
        } else {
            break;
        };
        if tried == seeds && !room(&taken, p, gap * 0.93) {
            continue;
        }
        let Some((p, n)) = settle(p, gap * 0.6) else { continue };
        if p[1] < lowest || len(sub(p, [0.0, 0.5, 0.0])) > REACH * 0.94 || !room(&taken, p, gap) {
            continue;
        }
        taken.entry(cell(p)).or_default().push(p);
        found.push((p, n));
    }
    // How far the rim of a splat stands off the body
    let off = |p: V3, n: V3, r: f32| {
        let (x, y) = (across(n), cross(n, across(n)));
        (0..6).map(|i| { let (s, c) = (i as f32 / 6.0 * TAU).sin_cos(); f(add(p, mul(add(mul(x, c), mul(y, s)), r))) }).fold(0.0, f32::max)
    };
    let mut all: Vec<(V3, V3, f32)> = Vec::with_capacity(found.len());
    for (p, n) in found {
        let high = off(p, n, gap * 1.25);
        if high < gap * 0.42 {
            all.push((p, n, 1.0));
            continue;
        }
        // One that would stand off lies deeper, and closes what is left between the small ones. In the wall of a crack it would
        // look out of the rock even so: there it is smaller, or there is none
        let deep = sub(p, mul(n, high));
        if let Some(k) = [1.0, 0.6, 0.36].into_iter().find(|k| off(deep, n, gap * 1.5 * k) < gap * 0.10) {
            all.push((deep, n, k));
        }
        // At an edge small ones follow it round
        let (x, y) = (across(n), cross(n, across(n)));
        for i in 0..7 {
            let (s, c) = (i as f32 / 6.0 * TAU).sin_cos();
            let q = if i == 6 { p } else { add(p, mul(add(mul(x, c), mul(y, s)), gap * 0.62)) };
            if let Some((q, n)) = settle(q, gap * 0.25) {
                if let Some(k) = [0.48, 0.27, 0.17].into_iter().find(|k| off(q, n, gap * 1.4 * k) < gap * 0.16) {
                    all.push((q, n, k));
                }
            }
        }
    }
    for (p, n, k) in all {
        // How much of the sky the hollows leave
        let open = [0.04f32, 0.10, 0.22].iter().map(|d| (f(add(p, mul(n, *d))) / d).clamp(0.0, 1.0)).sum::<f32>() / 3.0;
        let t = add(across(n), mul(cross(n, across(n)), rng.s()));
        put(out, p, n, t, gap * 1.38 * k, gap * 1.22 * k, open, colour(p, n));
    }
}

/// A limb along `path` (points and radii): rings of splats that lie along it.
fn limb(out: &mut Vec<Splat>, rng: &mut Rng, path: &[(V3, f32)], step: f32, colour: &mut dyn FnMut(f32, f32, &mut Rng) -> Paint) {
    let whole: f32 = path.windows(2).map(|w| len(sub(w[1].0, w[0].0))).sum();
    let mut done = 0.0;
    for w in path.windows(2) {
        let ((a, ra), (b, rb)) = (w[0], w[1]);
        let l = len(sub(b, a));
        if l < 1e-5 {
            continue;
        }
        let way = mul(sub(b, a), 1.0 / l);
        let (x, r) = (across(way), ra.max(rb));
        let y = cross(way, x);
        let (rows, round) = ((l / step).ceil().max(1.0) as usize, ((TAU * r / (step * 0.62)).ceil() as usize).max(3));
        for j in 0..rows {
            let u = (j as f32 + 0.5) / rows as f32;
            let r = ra + (rb - ra) * u;
            for i in 0..round {
                let (s, c) = ((i as f32 + 0.5 * (j % 2) as f32 + 0.25 * rng.s()) / round as f32 * TAU).sin_cos();
                let n = add(mul(x, c), mul(y, s));
                let p = add(add(a, mul(way, u * l)), mul(n, r * 0.94));
                let paint = colour((done + u * l) / whole, i as f32 / round as f32, rng);
                put(out, p, n, way, (l / rows as f32) * 0.78, (r * (std::f32::consts::PI / round as f32).tan() * 1.35).min(step).min(r * 1.25), 0.75, paint);
            }
        }
        done += l;
    }
}
/// The rounded end of a limb.
fn cap(out: &mut Vec<Splat>, p: V3, way: V3, r: f32, paint: Paint) {
    put(out, add(p, mul(way, r * 0.25)), way, across(way), r * 1.05, r * 1.05, 1.0, paint);
}

/// A surface over `u` and `v` in 0..1.
fn sheet(out: &mut Vec<Splat>, rng: &mut Rng, (nu, nv): (usize, usize), at: &dyn Fn(f32, f32) -> V3, colour: &mut dyn FnMut(f32, f32, V3, &mut Rng) -> Option<Paint>) {
    for i in 0..nu {
        for j in 0..nv {
            let (u, v) = ((i as f32 + 0.5 + 0.3 * rng.s()) / nu as f32, (j as f32 + 0.5 + 0.3 * rng.s()) / nv as f32);
            let e = 0.004;
            let (du, dv) = (mul(sub(at(u + e, v), at(u - e, v)), 0.5 / e / nu as f32), mul(sub(at(u, v + e), at(u, v - e)), 0.5 / e / nv as f32));
            let n = cross(du, dv);
            if len(n) < 1e-9 {
                continue;
            }
            let p = at(u, v);
            let Some(paint) = colour(u, v, p, rng) else { continue };
            let (a, b) = (len(du), len(dv));
            let n = unit(n);
            if a > b { put(out, p, n, du, a * 0.80, b * 0.80, 0.8, paint) } else { put(out, p, n, dv, b * 0.80, a * 0.80, 0.8, paint) }
        }
    }
}

/// Another model set down here, smaller and turned, growing along `up`.
fn set(out: &mut Vec<Splat>, model: &[Splat], at: V3, up: V3, size: f32, yaw: f32, hue: V3) {
    let (s, c) = yaw.sin_cos();
    let x0 = across(up);
    let x = add(mul(x0, c), mul(cross(up, x0), s));
    let z = cross(x, up);
    let turn = |v: V3| add(add(mul(x, v[0]), mul(up, v[1])), mul(z, v[2]));
    for m in model {
        let mut q = *m;
        (q.p, q.n, q.t) = (add(at, mul(turn(m.p), size)), turn(m.n), turn(m.t));
        (q.long, q.short) = ((m.long * size).min(LONGEST), m.short * size);
        if hue != [1.0; 3] {
            let c = colour_of(m);
            let mut one = Vec::with_capacity(1);
            put(&mut one, q.p, q.n, q.t, q.long, q.short, q.open, Paint { c: [c[0] * hue[0], c[1] * hue[1], c[2] * hue[2]], of: (q.shade * 255.0).round() as u8, kind: q.kind });
            q = one[0];
        }
        out.push(q);
    }
}

/// Colour of a splat of this module.
pub fn colour_of(s: &Splat) -> V3 {
    let w = (s.phase * 255.0).round() as u32 | ((s.give / 1.5 * 255.0).round() as u32) << 8;
    [(w & 31) as f32 / 31.0, (w >> 5 & 63) as f32 / 63.0, (w >> 11 & 31) as f32 / 31.0].map(|v| v * v)
}

/// A stone broken along planes, then worn: about 1 where it is `r` wide.
fn stone(p: V3, c: V3, r: V3, seed: u32, sharp: f32) -> f32 {
    let q = [(p[0] - c[0]) / r[0], (p[1] - c[1]) / r[1], (p[2] - c[2]) / r[2]];
    let small = r[0].min(r[1]).min(r[2]);
    let mut d = len(q) - 1.0;
    let mut rng = Rng(seed * 7919 + 13);
    for _ in 0..11 {
        let n = some_way(&mut rng);
        let k = dot(q, n) - (0.74 + 0.14 * rng.f());
        // Edges are worn round
        let h = (0.5 + 0.5 * (k - d) / 0.07).clamp(0.0, 1.0);
        d = d + (k - d) * h + 0.07 * h * (1.0 - h);
    }
    let g = mul(p, 1.0 / small);
    let crack = noise(add(mul(g, 1.7), [0.0, 0.8 * noise(mul(g, 3.0), seed), 0.0]), seed + 5).abs();
    d * small + small * (0.075 * sharp * fbm(mul(g, 3.1), seed + 1, 3) - 0.045 * sharp * fbm(mul(g, 9.0), seed + 9, 2).abs() + 0.050 * sharp * (1.0 - ease(0.0, 0.11, crack)))
}
fn stone_colour(p: V3, n: V3, open: f32, lo: V3, hi: V3, seed: u32) -> V3 {
    // Beds of the rock, stains, and light tops where the weather has been
    let bed = noise([p[0] * 0.8, p[1] * 9.0 + 1.6 * noise(mul(p, 2.0), seed + 3), p[2] * 0.8], seed + 2);
    let t = 0.44 + 0.20 * bed + 0.34 * fbm(mul(p, 6.0), seed + 4, 3) + 0.16 * n[1];
    mul(mix(lo, hi, t), 0.62 + 0.45 * open)
}
const ROCK: V3 = [0.165, 0.155, 0.145];
const ROCK_HI: V3 = [0.440, 0.420, 0.385];

/// One piece of the broken rock of the Moon.
pub struct Block {
    pub c: V3,
    pub r: V3,
    pub seed: u32,
    pub tone: f32,
}

/// What lies together: a boulder with chips, one that has split, a heap at the rim of a crater, stones half in the dust.
/// Versions differ in their faces only, since both throw the shadow of one mesh.
pub fn moon_blocks(kind: Flora, version: usize) -> Vec<Block> {
    let mut rng = Rng(kind as u32 * 911 + 5);
    let mut all = Vec::new();
    let mut lay = |c: V3, r: V3, tone: f32| {
        let seed = 401 + all.len() as u32 * 3 + kind as u32 * 71 + version as u32 * 1000;
        all.push(Block { c, r, seed, tone });
    };
    match kind {
        Flora::MoonRock => {
            lay([0.0, 0.34, 0.0], [0.62, 0.70, 0.54], 1.0);
            lay([0.66, 0.05, 0.30], [0.21, 0.17, 0.17], 1.05);
            lay([-0.60, 0.03, -0.40], [0.14, 0.12, 0.17], 0.95);
        }
        Flora::MoonSlab => {
            lay([-0.33, 0.26, 0.02], [0.37, 0.58, 0.55], 1.0);
            lay([0.40, 0.17, 0.07], [0.33, 0.47, 0.50], 1.0);
            lay([0.10, 0.03, 0.66], [0.17, 0.12, 0.13], 1.06);
        }
        Flora::MoonRubble => {
            for (c, r) in [([0.0, 0.17, 0.05], [0.36, 0.34, 0.30]), ([0.48, 0.10, -0.20], [0.26, 0.24, 0.22]), ([-0.46, 0.11, 0.22], [0.25, 0.25, 0.29]), ([-0.20, 0.09, -0.48], [0.24, 0.20, 0.21])] {
                lay(c, r, 0.9 + 0.2 * rng.f());
            }
        }
        _ => {}
    }
    let (count, wide, least, most) = match kind {
        Flora::MoonRock | Flora::MoonSlab => (5, 0.95, 0.03, 0.05),
        Flora::MoonRubble => (15, 1.05, 0.045, 0.10),
        _ => (17, 0.62, 0.028, 0.115),
    };
    for i in 0..count {
        let a = i as f32 * 2.4 + 0.5 * rng.f();
        let far = wide * if kind == Flora::MoonStones { ((i as f32 + 0.5) / count as f32).sqrt() } else { 0.65 + 0.35 * rng.f() };
        let q = least + most * rng.f() * rng.f();
        lay([a.cos() * far, q * (0.05 + 0.4 * rng.f()), a.sin() * far], [q * (1.0 + 0.5 * rng.f()), q * (0.7 + 0.4 * rng.f()), q * (0.8 + 0.4 * rng.f())], 0.82 + 0.36 * rng.f());
    }
    all
}

/// Stones of the bed of a river, thrown on to a round of one unit until hardly any more fits: large ones first, small ones
/// between them.
pub fn shingle(version: usize) -> Vec<Block> {
    let mut rng = Rng(9_173 + version as u32 * 311);
    let mut all: Vec<Block> = Vec::new();
    for i in 0..2_600u32 {
        let q = 0.085 * (1.0 - i as f32 / 2_600.0).powf(1.7) * (0.75 + 0.5 * rng.f()) + 0.013;
        let (a, far) = (rng.f() * TAU, 0.56 * rng.f().sqrt());
        let at = [a.cos() * far, 0.0, a.sin() * far];
        // They lean on each other: a little may overlap
        if all.iter().any(|b| (b.c[0] - at[0]).hypot(b.c[2] - at[2]) < (b.r[0].max(b.r[2]) + q) * 0.88) {
            continue;
        }
        let flat = 0.50 + 0.32 * rng.f();
        let r = [q * (0.95 + 0.30 * rng.f()), q * flat, q * (0.70 + 0.25 * rng.f())];
        all.push(Block { c: [at[0], r[1] * (0.30 + 0.45 * rng.f()), at[2]], r, seed: 400 + i + version as u32 * 5_000, tone: 0.55 + 0.80 * rng.f() });
    }
    all
}

/// About the distance to a stone that the water has worn round.
fn cobble(p: V3, b: &Block) -> f32 {
    let (s, c) = (b.seed as f32 * 1.7).sin_cos();
    let v = sub(p, b.c);
    let q = [(v[0] * c + v[2] * s) / b.r[0], v[1] / b.r[1], (v[2] * c - v[0] * s) / b.r[2]];
    let small = b.r[1].min(b.r[2]);
    let l = len(q);
    if l > 2.0 {
        return (l - 1.0) * small;
    }
    // Between a ball and a box, uneven, with a dent or two
    let box_ = (q[0].abs().powi(3) + q[1].abs().powi(3) + q[2].abs().powi(3)).cbrt();
    (0.55 * l + 0.45 * box_ * 1.10 - 1.0) * small + small * (0.11 * noise(add(mul(q, 1.3), [b.seed as f32 * 0.37, 0.0, 0.0]), b.seed) + 0.010 * noise(mul(q, 5.0), b.seed + 1))
}

/// About the distance to such a piece: it has been broken, and only dust and tiny strikes have worn it since.
pub fn crag(p: V3, b: &Block) -> f32 {
    let q = [0, 1, 2].map(|k| (p[k] - b.c[k]) / b.r[k]);
    let small = b.r[0].min(b.r[1]).min(b.r[2]);
    let mut d = len(q) - 1.0;
    let mut rng = Rng(b.seed * 7919 + 13);
    for _ in 0..13 {
        let n = some_way(&mut rng);
        let k = dot(q, n) - (0.58 + 0.27 * rng.f());
        let h = (0.5 + 0.5 * (k - d) / 0.045).clamp(0.0, 1.0);
        d = d + (k - d) * h + 0.045 * h * (1.0 - h);
    }
    if d.abs() > 0.5 {
        return d * small;
    }
    d * small + small * (0.060 * fbm(mul(q, 2.6), b.seed + 1, 3) - 0.040 * fbm(mul(q, 8.0), b.seed + 9, 2).abs())
}

/// Around a middle, `r` away from it.
fn about(c: V3, r: V3) -> impl Fn(&mut Rng) -> V3 {
    move |rng| {
        let w = some_way(rng);
        let k = 0.95 + 0.15 * rng.s();
        [c[0] + w[0] * r[0] * k, c[1] + w[1] * r[1] * k, c[2] + w[2] * r[2] * k]
    }
}

/// The model of a kind in one of its versions, of the same size and place as its mesh.
pub fn thing(kind: Flora, version: usize) -> Vec<Splat> {
    use Flora::*;
    let mut rng = Rng(kind as u32 * 7793 + version as u32 * 131 + 17);
    let mut out = Vec::new();
    let v = version as u32;
    match kind {
        Boulder => {
            let parts: &[(V3, V3)] = if v == 0 {
                &[([0.0, 0.36, 0.0], [0.64, 0.64, 0.56]), ([0.55, 0.12, 0.30], [0.28, 0.24, 0.26]), ([-0.5, 0.08, -0.36], [0.22, 0.18, 0.24])]
            } else {
                &[([-0.05, 0.38, 0.05], [0.66, 0.58, 0.58]), ([0.46, 0.14, -0.34], [0.34, 0.27, 0.28]), ([-0.52, 0.06, 0.34], [0.20, 0.16, 0.22]), ([0.20, 0.05, 0.62], [0.15, 0.12, 0.14])]
            };
            for (i, (c, r)) in parts.iter().enumerate() {
                let seed = 31 + v * 50 + i as u32 * 7;
                let f = |p: V3| stone(p, *c, *r, seed, 1.0);
                let gap = if i == 0 { 0.0095 } else { 0.0085 };
                skin(&mut out, &mut rng, gap, 400, -0.10, &f, &about(*c, *r), &|p, n| {
                    let open = (f(add(p, mul(n, 0.07))) / 0.07).clamp(0.0, 1.0);
                    paint(stone_colour(p, n, open, ROCK, ROCK_HI, seed), STONE, STIFF)
                });
            }
        }
        MoonRock | MoonSlab | MoonRubble | MoonStones => {
            for b in moon_blocks(kind, version) {
                let small = b.r[0].min(b.r[1]).min(b.r[2]);
                let gap = if small > 0.4 { 0.0092 } else if small > 0.2 { 0.0085 } else { (small * 0.10).clamp(0.0050, 0.0085) };
                let f = |p: V3| crag(p, &b);
                skin(&mut out, &mut rng, gap, 300, -0.06, &f, &about(b.c, mul(b.r, 0.92)), &|p, n| {
                    let (lo, hi) = ([0.205, 0.200, 0.190], [0.470, 0.460, 0.435]);
                    let t = 0.46 + 0.42 * fbm(mul(p, 5.0 / small.max(0.2)), b.seed + 4, 3) + 0.12 * n[1];
                    // Clasts, light and dark, baked together
                    let bit = noise(mul(p, 34.0), b.seed + 6);
                    let c = mix(mix(lo, hi, t), if bit > 0.0 { [0.62, 0.61, 0.58] } else { [0.12, 0.118, 0.115] }, 0.55 * ease(0.52, 0.72, bit.abs()));
                    // Dust lies on what is level, and against the foot
                    let lies = ease(0.50, 0.90, n[1] + 0.22 * noise(mul(p, 9.0), b.seed + 7)).max(ease(0.05, -0.01, p[1] + 0.03 * noise(mul(p, 7.0), 3)));
                    paint(mul(mix(c, [0.425, 0.418, 0.400], lies * 0.75), b.tone), STONE, STIFF)
                });
            }
            // Behind a dark side lies bright ground, that would shine through the least gap
            for s in &mut out {
                (s.long, s.short) = ((s.long * 1.32).min(LONGEST), (s.short * 1.32).min(LONGEST));
            }
        }
        Shingle => {
            for b in shingle(version) {
                let small = b.r[1];
                let kind = hash(b.seed as i32, 3, 7, 1);
                // Grey, buff, dark, reddish and white ones, as rivers bring them from everywhere
                let (lo, hi) = if kind < 0.42 { ([0.185, 0.180, 0.170], [0.385, 0.375, 0.350]) } else if kind < 0.68 { ([0.235, 0.195, 0.145], [0.450, 0.390, 0.300]) } else if kind < 0.86 { ([0.085, 0.088, 0.092], [0.200, 0.205, 0.210]) } else if kind < 0.94 { ([0.200, 0.115, 0.080], [0.400, 0.255, 0.185]) } else { ([0.430, 0.415, 0.385], [0.680, 0.665, 0.625]) };
                let vein = hash(b.seed as i32, 5, 1, 2) > 0.72;
                skin(&mut out, &mut rng, (small * 0.14).clamp(0.0036, 0.0075), 60, -0.004, &|p| cobble(p, &b), &about(b.c, b.r), &|p, n| {
                    let q = mul(p, 1.0 / small);
                    let speck = noise(mul(p, 260.0), b.seed + 4);
                    let t = 0.46 + 0.30 * fbm(mul(q, 1.4), b.seed + 2, 3) + 0.16 * speck + 0.10 * n[1];
                    let line = if vein { ease(0.10, 0.0, noise(add(mul(q, 0.8), [3.1, 0.0, b.seed as f32]), b.seed + 8).abs()) } else { 0.0 };
                    let c = mix(mul(mix(lo, hi, t), 0.75 + 0.35 * b.tone), [0.66, 0.64, 0.60], line * 0.75);
                    // Silt and damp round the foot, where they lie on each other
                    paint(mul(c, 0.42 + 0.58 * ease(-0.2, 0.75, p[1] / b.r[1] * 0.6)), STONE, STIFF)
                });
            }
        }
        Pebbles => {
            for i in 0..15u32 {
                let (a, r) = (i as f32 * 2.4 + v as f32, 0.50 * (i as f32 / 15.0).sqrt());
                let q = 0.055 + 0.125 * rng.f() * rng.f() + if i % 5 == 0 { 0.055 } else { 0.0 };
                let c = [a.cos() * r, q * 0.38, a.sin() * r];
                let e = [q * (1.0 + 0.4 * rng.f()), q * (0.6 + 0.3 * rng.f()), q * (0.85 + 0.3 * rng.f())];
                let tone = 0.55 + 0.75 * rng.f();
                let warm = rng.f();
                let seed = 211 + i + v * 40;
                let f = |p: V3| stone(p, c, e, seed, 0.45);
                skin(&mut out, &mut rng, (q * 0.08).max(0.006), 200, -0.03, &f, &about(c, e), &|p, n| {
                    let vein = ease(0.05, 0.0, noise(mul(p, 11.0), seed + 8).abs()) * (warm > 0.6) as u32 as f32;
                    let c = stone_colour(mul(p, 3.0), n, 0.9, ROCK, ROCK_HI, seed);
                    paint(mix(mul([c[0] * (1.0 + 0.16 * warm), c[1], c[2] * (1.06 - 0.20 * warm)], tone), [0.62, 0.60, 0.56], vein * 0.7), STONE, STIFF)
                });
            }
        }
        Log | Driftwood => {
            let log = kind == Log;
            let (lo, hi) = if log { ([0.060, 0.042, 0.030], [0.235, 0.170, 0.115]) } else { ([0.20, 0.175, 0.150], [0.60, 0.55, 0.48]) };
            let bend = if log { 0.02 } else { 0.055 };
            let mid = |z: f32| [bend * (z * 5.0 + v as f32 * 2.0).sin(), 0.075 + if log { 0.0 } else { 0.03 * (z * 4.0).cos() }, z];
            let wide = |z: f32| (0.088 - 0.026 * (z + 0.5)) * if log { 1.0 } else { 0.78 + 0.25 * (z * 9.0).sin() * (z * 4.0).cos() };
            let bark = |z: f32, a: f32| {
                // Furrows that run along it and part
                let q = noise([a.cos() * 5.0, a.sin() * 5.0, z * if log { 9.0 } else { 3.5 }], 401 + v) + 0.5 * noise([a.cos() * 13.0, a.sin() * 13.0, z * 18.0], 407 + v);
                0.5 + 0.5 * q
            };
            let at = |u: f32, w: f32| {
                let (z, a) = (u - 0.5, w * TAU);
                let r = wide(z) * (0.90 + if log { 0.16 } else { 0.12 } * bark(z, a));
                let m = mid(z);
                [m[0] + r * a.cos(), m[1] + r * a.sin(), z]
            };
            sheet(&mut out, &mut rng, (118, 44), &at, &mut |u, w, p, rng| {
                let a = w * TAU;
                let b = bark(u - 0.5, a);
                let mut c = mix(lo, hi, 0.15 + 0.75 * b + 0.12 * rng.s());
                let moss = ease(0.35, 0.85, a.sin() + 0.8 * fbm(mul(p, 9.0), 415 + v, 2));
                if log && moss > 0.3 {
                    c = mix([0.045, 0.085, 0.018], [0.150, 0.220, 0.050], 0.5 + 0.5 * noise(mul(p, 40.0), 3) + 0.2 * rng.s());
                    return Some(paint(c, TURF, STIFF));
                }
                Some(paint(c, WOOD, STIFF))
            });
            // Both ends sawn or broken: rings of the years
            for e in [-0.5f32, 0.5] {
                let (m, r) = (mid(e), wide(e) * 0.98);
                for _ in 0..190 {
                    let (q, a) = (rng.f().sqrt(), rng.f() * TAU);
                    let ring = 0.5 + 0.5 * (q * 46.0 + 2.0 * noise([a.cos(), a.sin(), 1.0], 9)).sin();
                    let c = mix(mul(hi, 0.9), mul(hi, 1.9), ring * 0.7 + 0.2 * rng.f());
                    put(&mut out, [m[0] + q * r * a.cos(), m[1] + q * r * a.sin(), e + 0.006 * rng.s()], [0.0, 0.0, e.signum()], [-a.sin(), a.cos(), 0.0], r * 0.13, r * 0.09, 0.8, paint(c, WOOD, STIFF));
                }
            }
            for k in 0..if log { 4 } else { 6 } {
                let z = -0.36 + 0.17 * k as f32 + 0.05 * rng.s();
                let a = 0.5 + 2.2 * rng.f();
                let m = mid(z);
                let l = if log { 0.05 + 0.13 * rng.f() } else { 0.08 + 0.22 * rng.f() };
                let way = unit([a.cos(), a.sin(), 0.6 * rng.s()]);
                let foot = add(m, mul([a.cos(), a.sin(), 0.0], wide(z) * 0.8));
                let kink = add(foot, mul(way, l * 0.55));
                let tip = add(kink, mul(unit(add(way, [0.5 * rng.s(), 0.5 * rng.f(), 0.5 * rng.s()])), l * 0.5));
                limb(&mut out, &mut rng, &[(foot, 0.024), (kink, 0.016), (tip, 0.007)], 0.022, &mut |_, _, rng| paint(mix(lo, hi, 0.3 + 0.5 * rng.f()), WOOD, STIFF));
            }
        }
        Stump => {
            let roots = 5.0 + v as f32;
            let r_at = |y: f32, a: f32| 0.36 + 0.30 * (-y * 6.0).exp() * (0.35 + 0.65 * (0.5 + 0.5 * (a * roots).sin()).powi(2)) + 0.035 * noise([a.cos() * 4.0, y * 2.0, a.sin() * 4.0], 500 + v);
            let bark = |y: f32, a: f32| 0.5 + 0.5 * noise([a.cos() * 11.0, y * 3.5, a.sin() * 11.0], 510 + v);
            let top = |a: f32| 0.86 + 0.07 * noise([a.cos() * 2.0, 1.0, a.sin() * 2.0], 515 + v);
            sheet(&mut out, &mut rng, (44, 130), &|u, w| {
                let a = w * TAU;
                let y = u * top(a) - 0.04;
                let r = r_at(y.max(0.0), a) * (0.94 + 0.09 * bark(y, a));
                [r * a.cos(), y, r * a.sin()]
            }, &mut |u, w, p, rng| {
                let b = bark(p[1], w * TAU);
                let moss = ease(0.2, 0.7, fbm(mul(p, 4.0), 520 + v, 3) + 0.35 - u * 0.7);
                Some(if moss > 0.35 + 0.2 * rng.f() { paint(mix([0.05, 0.09, 0.02], [0.16, 0.23, 0.055], rng.f()), TURF, STIFF) } else { paint(mix([0.055, 0.040, 0.030], [0.250, 0.185, 0.130], 0.1 + 0.8 * b + 0.15 * rng.s()), WOOD, STIFF) })
            });
            for _ in 0..1500 {
                let (q, a) = (rng.f().sqrt(), rng.f() * TAU);
                let ring = 0.5 + 0.5 * (q * 62.0 + 2.5 * noise([a.cos() * 1.5, a.sin() * 1.5, 1.0], 9)).sin();
                let crack = ease(0.06, 0.0, (noise([a.cos() * 3.0, a.sin() * 3.0, 4.0], 11) + 0.1 * q).abs());
                let c = mul(mix([0.30, 0.205, 0.115], [0.56, 0.42, 0.27], ring * 0.7 + 0.3 * rng.f()), 1.0 - 0.65 * crack);
                put(&mut out, [q * 0.35 * a.cos(), top(a) - 0.05 + 0.008 * rng.s(), q * 0.35 * a.sin()], unit([0.1 * rng.s(), 1.0, 0.1 * rng.s()]), [-a.sin(), 0.0, a.cos()], 0.020, 0.012, 1.0 - 0.5 * crack, paint(c, WOOD, STIFF));
            }
        }
        Mushrooms => {
            for (i, (x, z, h)) in [(0.0f32, 0.0f32, 0.9f32), (0.32, 0.12, 0.55), (-0.24, 0.26, 0.62), (0.08, -0.34, 0.45), (-0.34, -0.16, 0.36)].into_iter().enumerate() {
                let lean = [0.08 * rng.s(), 1.0, 0.08 * rng.s()];
                let top = [x + lean[0] * h, h * 0.75, z + lean[2] * h];
                limb(&mut out, &mut rng, &[([x, -0.02, z], 0.10 * h), ([x + lean[0] * h * 0.4, h * 0.3, z + lean[2] * h * 0.4], 0.07 * h), (top, 0.062 * h)], 0.035 * h.max(0.5), &mut |u, _, rng| paint(mix([0.62, 0.54, 0.42], [0.82, 0.77, 0.67], u + 0.2 * rng.s()), FLESH, STIFF));
                let (wide, tall) = (0.31 * h, 0.24 * h);
                let cap_at = |u: f32, w: f32| { let (a, b) = (w * TAU, u * 1.65); [top[0] + wide * b.sin() * a.cos(), top[1] + tall * (b.cos() - 0.05), top[2] + wide * b.sin() * a.sin()] };
                sheet(&mut out, &mut rng, (22, 52), &cap_at, &mut |u, _, p, rng| {
                    let dot = noise(mul(p, 15.0 / h), 610 + i as u32) > 0.50;
                    let c = if dot && v == 0 { [0.80, 0.76, 0.68] } else if v == 0 { mix([0.60, 0.085, 0.035], [0.42, 0.045, 0.025], u + 0.3 * rng.s()) } else { mix([0.33, 0.19, 0.085], [0.52, 0.36, 0.19], u * 0.9 + 0.25 * rng.s()) };
                    Some(paint(c, FLESH, STIFF))
                });
                // Gills
                for k in 0..46 {
                    let (s, c) = (k as f32 / 46.0 * TAU).sin_cos();
                    put(&mut out, [top[0] + c * wide * 0.58, top[1] - 0.015 * h, top[2] + s * wide * 0.58], [-s, 0.0, c], [c, 0.12, s], wide * 0.42, tall * 0.12, 0.25, paint([0.60, 0.52, 0.40], FLESH, STIFF));
                }
            }
        }
        Shell => {
            // A scallop, ribbed like a fan
            let ribs = 13.0 + v as f32 * 4.0;
            sheet(&mut out, &mut rng, (54, 90), &|u, w| {
                let a = (w - 0.5) * 2.7;
                let r = u * 0.95 * (1.0 - 0.10 * (a * 0.9).powi(2)) * (1.0 + 0.02 * (w * ribs * TAU).cos() * u);
                [a.sin() * r * 0.62, 0.04 + 0.26 * (u * 3.0).sin().max(0.0) * (1.0 - 0.35 * a.abs()) + 0.022 * (w * ribs * TAU).cos() * u, -0.42 + a.cos() * r]
            }, &mut |u, w, _, rng| {
                let band = 0.5 + 0.5 * (u * 24.0 + 1.3 * noise([w * 5.0, u * 3.0, 0.0], 700 + v)).sin();
                let c = mix([0.80, 0.62, 0.50], [0.92, 0.86, 0.78], band);
                Some(paint(mul(mix(c, [0.68, 0.28, 0.20], (0.55 - u) * 0.8 + 0.1 * rng.s()), 0.85 + 0.15 * (w * ribs * TAU).cos()), CORAL, STIFF))
            });
        }
        Starfish => {
            let f = |p: V3| {
                let a = p[2].atan2(p[0]);
                let k = (a / TAU * 5.0).round() * TAU / 5.0;
                let (s, c) = k.sin_cos();
                let (x, z) = (p[0] * c + p[2] * s, -p[0] * s + p[2] * c);
                let r = (0.215 - 0.165 * x.max(0.0)).max(0.03);
                let x0 = x.clamp(0.0, 1.0);
                let bump = noise(mul(p, 26.0), 730 + v).max(0.0);
                ((x - x0).powi(2) + (z * 0.95).powi(2) + (p[1] * 1.55).powi(2)).sqrt() - r - 0.014 * bump
            };
            skin(&mut out, &mut rng, 0.024, 24_000, -0.02, &f, &|rng| { let (a, r) = ((rng.0 % 5) as f32 * TAU / 5.0 + 0.3 * rng.s(), rng.f()); [a.cos() * r, 0.16, a.sin() * r] }, &|p, _| {
                let bump = ease(0.15, 0.5, noise(mul(p, 26.0), 730 + v));
                let far = p[0].hypot(p[2]);
                paint(mix(mix([0.72, 0.20, 0.06], [0.60, 0.11, 0.07], far + 0.3 * noise(mul(p, 5.0), 3)), [0.95, 0.70, 0.42], bump * 0.8), CORAL, STIFF)
            });
        }
        Litter => {
            let leaves: &[(V3, V3)] = if v == 0 { &[([0.20, 0.105, 0.040], [0.42, 0.25, 0.09]), ([0.30, 0.17, 0.06], [0.50, 0.36, 0.14]), ([0.13, 0.075, 0.040], [0.26, 0.17, 0.09])] } else { &[([0.24, 0.085, 0.030], [0.50, 0.19, 0.05]), ([0.34, 0.20, 0.05], [0.60, 0.42, 0.11]), ([0.14, 0.080, 0.040], [0.28, 0.18, 0.09])] };
            for i in 0..190u32 {
                let (a, q) = (rng.f() * TAU, 0.55 * rng.f().powf(0.62));
                let at = [a.cos() * q, 0.004 + 0.022 * rng.f() * (1.0 - q), a.sin() * q];
                let (sy, cy) = (rng.f() * TAU).sin_cos();
                let n = unit([0.42 * rng.s(), 1.0, 0.42 * rng.s()]);
                let along = unit(sub([cy, 0.0, sy], mul(n, dot([cy, 0.0, sy], n))));
                let side = cross(n, along);
                let (l, curl) = (0.026 + 0.022 * rng.f(), 0.5 * rng.f());
                let (lo, hi) = leaves[i as usize % 3];
                let base = mix(lo, hi, rng.f());
                // The blade in pairs beside its rib, curled at the edge
                for k in 0..4 {
                    let u = (k as f32 + 0.5) / 4.0;
                    let wide = l * 0.42 * (u * std::f32::consts::PI).sin().max(0.25);
                    for e in [-1.0f32, 1.0] {
                        let p = add(add(at, mul(along, (u - 0.5) * 2.0 * l)), add(mul(side, e * wide * 0.52), mul(n, curl * wide * 0.5)));
                        put(&mut out, p, unit(sub(n, mul(side, e * curl))), along, l * 0.34, wide * 0.62, 0.35 + 0.65 * q.min(0.5) + 0.2 * rng.f(), paint(mul(base, 0.82 + 0.30 * rng.f()), WOOD, STIFF));
                    }
                }
            }
            for _ in 0..7 {
                let (a, q, t) = (rng.f() * TAU, 0.42 * rng.f(), rng.f() * TAU);
                let m = [a.cos() * q, 0.022, a.sin() * q];
                let l = 0.08 + 0.16 * rng.f();
                let w = [t.cos() * l, 0.012 * rng.s(), t.sin() * l];
                let kink = add(m, [0.014 * rng.s(), 0.008 * rng.f(), 0.014 * rng.s()]);
                limb(&mut out, &mut rng, &[(sub(m, w), 0.0065), (kink, 0.0055), (add(m, w), 0.0030)], 0.014, &mut |_, _, rng| paint(mix([0.075, 0.052, 0.036], [0.25, 0.19, 0.13], rng.f()), WOOD, STIFF));
            }
        }
        // A band along x: weed, some of it dried, straws and bits of shell
        Wrack => {
            for i in 0..210u32 {
                let x = 1.15 * (rng.f() - 0.5);
                let z = 0.09 * (x * 5.0 + v as f32).sin() + 0.13 * rng.s() * rng.f();
                let mut p = [x, 0.006 + 0.045 * rng.f() * (1.0 - z.abs() * 3.0).max(0.0), z];
                let mut a = rng.s() * 1.1 + if i % 2 == 0 { 0.0 } else { std::f32::consts::PI };
                let dry = rng.f();
                let base = if dry > 0.78 { [0.36, 0.29, 0.17] } else if i % 5 == 0 { [0.085, 0.135, 0.030] } else { mix([0.045, 0.034, 0.016], [0.150, 0.095, 0.034], rng.f()) };
                let (step, wide) = (0.024 + 0.010 * rng.f(), if dry > 0.78 { 0.0035 } else { 0.006 + 0.009 * rng.f() });
                for _ in 0..7 {
                    a += 0.55 * rng.s();
                    let way = [a.cos(), 0.12 * rng.s(), a.sin()];
                    let n = unit([0.5 * rng.s(), 1.0, 0.5 * rng.s()]);
                    p = add(p, mul(way, step));
                    p[1] = p[1].max(0.004);
                    put(&mut out, p, n, way, step * 0.72, wide, 0.45 + 0.4 * rng.f(), paint(mul(base, 0.75 + 0.5 * rng.f()), FLESH, STIFF));
                }
            }
            for _ in 0..60 {
                let x = 1.1 * (rng.f() - 0.5);
                put(&mut out, [x, 0.03 * rng.f(), 0.09 * (x * 5.0 + v as f32).sin() + 0.15 * rng.s()], unit([rng.s(), 1.2, rng.s()]), [1.0, 0.0, 0.3], 0.008 + 0.008 * rng.f(), 0.007, 0.9, paint(mix([0.70, 0.60, 0.50], [0.90, 0.87, 0.80], rng.f()), CORAL, STIFF));
            }
        }
        TermiteMound => {
            // Buttressed towers grown together, washed by rain into runnels
            let tops: &[(f32, f32, f32, f32)] = if v == 0 { &[(0.0, 0.0, 1.0, 0.20), (0.17, 0.05, 0.66, 0.15), (-0.13, 0.12, 0.56, 0.15), (-0.03, -0.17, 0.44, 0.14)] } else { &[(0.0, 0.0, 0.98, 0.25), (0.13, -0.13, 0.60, 0.15), (-0.18, -0.02, 0.38, 0.14)] };
            let f = |p: V3| {
                let mut d = f32::MAX;
                for (i, (x, z, h, w)) in tops.iter().enumerate() {
                    let y = (p[1] / h).clamp(0.0, 1.0);
                    let (dx, dz) = (p[0] - x - 0.05 * y * (i as f32 * 2.1).cos(), p[2] - z - 0.05 * y * (i as f32 * 2.1).sin());
                    let r = w * ((1.0 - y).powf(0.62) * 0.92 + 0.10) + 0.10 * (-p[1].max(0.0) * 9.0).exp();
                    let a = dz.atan2(dx);
                    let e = (dx.hypot(dz) - r * (1.0 + 0.10 * noise([a.cos() * 2.4, p[1] * 1.6, a.sin() * 2.4], 840 + v * 9 + i as u32))).max(p[1] - h) ;
                    let k = (0.5 + 0.5 * (d - e) / 0.06).clamp(0.0, 1.0);
                    d = d + (e - d) * k - 0.06 * k * (1.0 - k);
                    if i == 0 { d = e; }
                }
                d * 0.85 + 0.020 * fbm(mul(p, 8.0), 850 + v, 3) + 0.012 * noise(mul(p, 30.0), 853 + v)
            };
            skin(&mut out, &mut rng, 0.0085, 600, -0.04, &f, &|rng| { let (a, y) = (rng.f() * TAU, rng.f() * 1.02); let r = 0.03 + 0.32 * (1.0 - y); [a.cos() * r, y, a.sin() * r] }, &|p, n| {
                let open = (f(add(p, mul(n, 0.05))) / 0.05).clamp(0.0, 1.0);
                let t = 0.45 + 0.35 * fbm(mul(p, 7.0), 856 + v, 3) + 0.15 * n[1] + 0.12 * p[1];
                paint(mul(mix([0.235, 0.115, 0.060], [0.560, 0.330, 0.190], t), 0.60 + 0.45 * open), STONE, STIFF)
            });
        }
        SeaRock => {
            let (c, r) = ([0.0, 0.24, 0.0], [0.70, 0.60, 0.62]);
            let seed = 801 + v * 30;
            let f = |p: V3| cavernous(stone(p, c, r, seed, 1.5), p, 2.6, 0.13, seed);
            skin(&mut out, &mut rng, 0.0150, 1_500, -0.08, &f, &|rng| { let q = about(c, r)(rng); let k = 1.0 - 0.45 * rng.f() * rng.f(); [q[0] * k, (q[1] - 0.24) * k + 0.24, q[2] * k] }, &|p, n| grown(p, n, &f, seed));
            let sponge = thing(TubeSponge, v as usize);
            let few: Vec<Splat> = sponge.into_iter().step_by(4).map(|mut s| { s.long = (s.long * 1.9).min(LONGEST); s.short *= 1.9; s }).collect();
            on(&mut out, &mut rng, 3, &f, c, r, |out, _, p, n, rng| set(out, &few, p, unit(add(n, [0.0, 0.6, 0.0])), 0.16 + 0.10 * rng.f(), rng.f() * TAU, [0.9, 0.45, 0.35]));
        }
        Bommie => {
            let (c, r) = ([0.0, 0.28, 0.0], [0.80, 0.64, 0.74]);
            let seed = 861 + v * 30;
            // A reef head: ledges, and caves right through it
            let f = |p: V3| cavernous(stone(p, c, r, seed, 1.7) + 0.045 * (p[1] * 17.0 + 3.0 * noise(mul(p, 2.0), seed)).sin(), p, 2.1, 0.17, seed);
            skin(&mut out, &mut rng, 0.0175, 2_000, -0.06, &f, &|rng| { let q = about(c, r)(rng); let k = 1.0 - 0.5 * rng.f() * rng.f(); [q[0] * k, (q[1] - 0.28) * k + 0.28, q[2] * k] }, &|p, n| grown(p, n, &f, seed));
            // Whole colonies on it, each made of fewer splats than one that stands alone
            let thin = |k: Flora, by: usize| fewer(k, version, by);
            let guests = [thin(StagCoral, 5), thin(BrainCoral, 23), thin(TableCoral, 5), thin(SoftCoral, 4), thin(FanCoral, 4), thin(TubeSponge, 5)];
            let hues = [[1.0, 1.0, 1.0], [1.25, 0.60, 0.70], [1.15, 0.85, 0.35], [0.65, 0.55, 1.30], [0.60, 1.05, 0.75], [1.35, 0.70, 0.35]];
            on(&mut out, &mut rng, 19, &f, c, r, |out, i, p, n, rng| {
                let k = [0usize, 1, 0, 2, 3, 4, 1, 5][i % 8];
                let size = [0.24, 0.15, 0.20, 0.20, 0.26, 0.19][k] * (0.7 + 0.6 * rng.f());
                set(out, &guests[k], sub(p, mul(n, size * 0.06)), unit(add(n, [0.0, 0.75, 0.0])), size, rng.f() * TAU, hues[(rng.f() * 5.99) as usize]);
            });
        }
        BrainCoral => {
            let (c, r) = ([0.0, 0.28, 0.0], [0.72, 0.68, 0.68]);
            let maze = |p: V3| {
                let q = mul(p, 5.2);
                let w = [noise(q, 901 + v), noise(add(q, [9.0, 3.0, 5.0]), 902 + v), noise(add(q, [2.0, 8.0, 1.0]), 903 + v)];
                (6.5 * noise(add(q, mul(w, 0.9)), 905 + v)).sin()
            };
            let f = |p: V3| {
                let q = [p[0] / r[0], (p[1] - c[1]) / r[1], p[2] / r[2]];
                (len(q) - 1.0) * 0.68 + 0.05 * noise(mul(p, 2.2), 907 + v) - 0.020 * ease(-0.35, 0.45, maze(p))
            };
            skin(&mut out, &mut rng, 0.0105, 400, -0.05, &f, &about(c, r), &|p, n| {
                let ridge = ease(-0.35, 0.45, maze(p));
                let low = ease(0.35, 0.0, p[1]);
                paint(mul(mix(mix([0.17, 0.15, 0.055], [0.62, 0.46, 0.24], ridge), [0.30, 0.22, 0.19], low * 0.6), 0.78 + 0.22 * n[1].max(0.0)), CORAL, STIFF)
            });
        }
        StagCoral => {
            for i in 0..9 {
                let a = i as f32 * 2.4 + 0.5 * rng.s();
                let out_ = 0.25 + 0.85 * rng.f();
                let way = unit([a.cos() * out_, 1.0, a.sin() * out_]);
                let l = 0.40 + 0.10 * rng.f();
                staghorn(&mut out, &mut rng, [a.cos() * 0.10, -0.03, a.sin() * 0.10], way, l, 0.042, 3);
            }
        }
        TableCoral => {
            limb(&mut out, &mut rng, &[([0.0, -0.04, 0.0], 0.20), ([0.02, 0.35, 0.0], 0.10), ([0.0, 0.74, 0.0], 0.20)], 0.035, &mut |u, _, rng| paint(mix([0.16, 0.12, 0.10], [0.36, 0.27, 0.21], u * 0.6 + 0.4 * rng.f()), CORAL, STIFF));
            for (m, y, r) in [([0.0, 0.0f32], 0.80f32, 0.98f32), ([0.22, 0.16], 0.55, 0.62)].into_iter().take(1 + (v == 0) as usize) {
                let edge = |a: f32| r * (0.88 + 0.14 * noise([a.cos() * 2.0, y * 9.0, a.sin() * 2.0], 930 + v) + 0.04 * noise([a.cos() * 9.0, y, a.sin() * 9.0], 931));
                let high = |q: f32, a: f32| y + 0.06 * q * q + 0.035 * noise([q * a.cos() * 3.0, y, q * a.sin() * 3.0], 935 + v);
                // Branches that have grown into a plate, then the fingers that stand on it
                for under in [false, true] {
                    sheet(&mut out, &mut rng, (if under { 14 } else { 24 }, if under { 80 } else { 110 }), &|u, w| {
                        let a = w * TAU;
                        let q = u.max(0.01).sqrt();
                        [m[0] + a.cos() * q * edge(a), high(q, a) - if under { 0.05 * (1.1 - q) + 0.012 } else { 0.0 }, m[1] + a.sin() * q * edge(a)]
                    }, &mut |u, _, _, rng| Some(paint(mul(mix([0.24, 0.17, 0.10], [0.46, 0.36, 0.20], u + 0.25 * rng.s()), if under { 0.5 } else { 1.0 }), CORAL, STIFF)));
                }
                for _ in 0..(1500.0 * r * r) as usize {
                    let (q, a) = (rng.f().sqrt() * 0.98, rng.f() * TAU);
                    let p = [m[0] + a.cos() * q * edge(a), high(q, a), m[1] + a.sin() * q * edge(a)];
                    let l = 0.022 + 0.030 * rng.f();
                    let way = unit([a.cos() * q * 0.7 + 0.2 * rng.s(), 1.0, a.sin() * q * 0.7 + 0.2 * rng.s()]);
                    let c = mix([0.42, 0.32, 0.17], [0.66, 0.55, 0.34], rng.f());
                    let side = unit([rng.s(), 0.1, rng.s()]);
                    for k in 0..2 {
                        let n = if k == 0 { side } else { mul(side, -1.0) };
                        let n = unit(sub(n, mul(way, dot(n, way))));
                        put(&mut out, add(p, add(mul(way, l * 0.7), mul(n, 0.006))), n, way, l, 0.0095, 0.8, paint(c, CORAL, STIFF));
                    }
                    put(&mut out, add(p, mul(way, l * 1.6)), way, side, 0.0095, 0.0095, 1.0, paint(mix(c, [0.88, 0.82, 0.74], 0.65), CORAL, STIFF));
                }
            }
        }
        FanCoral => {
            // One flat net that stands across the current
            let mut ends: Vec<(V3, f32, f32, u32)> = vec![([0.0, -0.03, 0.0], 0.0, 0.026, 0)];
            while let Some((p, a, r, depth)) = ends.pop() {
                let l = [0.20, 0.17, 0.14, 0.12, 0.10, 0.085, 0.07][depth as usize] * (0.85 + 0.3 * rng.f());
                let way = [a.sin(), a.cos(), 0.10 * rng.s()];
                let q = add(p, mul(unit(way), l));
                if q[1] > 1.02 || q[0].abs() > 0.92 {
                    continue;
                }
                let tone = 0.5 + 0.5 * rng.f();
                limb(&mut out, &mut rng, &[(p, r), (q, r * 0.78)], 0.026, &mut |_, _, rng| paint(mix([0.34, 0.085, 0.20], [0.78, 0.33, 0.50], tone * 0.7 + 0.3 * rng.f()), CORAL, SOFT));
                if depth >= 6 {
                    cap(&mut out, q, unit(way), 0.007, paint([0.92, 0.68, 0.74], CORAL, SOFT));
                    continue;
                }
                let open = 0.42 - 0.03 * depth as f32;
                for s in if depth == 0 { &[-1.3f32, 0.0, 1.3][..] } else { &[-1.0f32, 1.0][..] } {
                    let b = (a + s * open * (0.7 + 0.5 * rng.f())).clamp(-1.55, 1.55);
                    ends.push((q, b, (r * 0.76).max(0.0042), depth + 1));
                }
            }
        }
        TubeSponge => {
            for i in 0..8 {
                let (a, r) = (i as f32 * 2.4 + v as f32, 0.105 * (i as f32).sqrt());
                let h = 0.42 + 0.58 * rng.f();
                let (p, w) = ([a.cos() * r, -0.03, a.sin() * r], 0.075 + 0.030 * rng.f());
                let lean = [p[0] * 0.55 + 0.05 * rng.s(), 0.0, p[2] * 0.55 + 0.05 * rng.s()];
                let tube = |u: f32, t: f32, k: f32| {
                    let b = t * TAU;
                    let bulge = w * k * (0.72 + 0.42 * (u * 2.6).sin() + 0.13 * noise([b.cos() * 2.0, u * 5.0, b.sin() * 2.0], 960 + i + v * 9)) * (1.0 + 0.05 * (u * 40.0).sin());
                    [p[0] + lean[0] * u + bulge * b.cos(), p[1] + h * u, p[2] + lean[2] * u + bulge * b.sin()]
                };
                sheet(&mut out, &mut rng, ((h * 42.0) as usize, 26), &|u, t| tube(u, t, 1.0), &mut |u, _, p, rng| {
                    let pit = ease(0.25, 0.6, noise(mul(p, 34.0), 970));
                    Some(paint(mul(mix([0.42, 0.24, 0.045], [0.88, 0.62, 0.17], 0.25 + 0.6 * u + 0.2 * rng.s()), 1.0 - 0.5 * pit), CORAL, STIFF))
                });
                // The hollow, dark further down
                sheet(&mut out, &mut rng, (9, 20), &|u, t| tube(1.0 - 0.34 * u, 1.0 - t, 0.74), &mut |u, _, _, _| Some(paint(mix([0.34, 0.20, 0.05], [0.020, 0.012, 0.006], u * 1.5), CORAL, STIFF)));
                let top = [p[0] + lean[0] * 0.66, p[1] + h * 0.66, p[2] + lean[2] * 0.66];
                put(&mut out, top, [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], w * 0.85, w * 0.85, 0.0, paint([0.012, 0.008, 0.005], CORAL, STIFF));
            }
        }
        Anemone => {
            limb(&mut out, &mut rng, &[([0.0, -0.03, 0.0], 0.36), ([0.0, 0.16, 0.0], 0.27), ([0.0, 0.36, 0.0], 0.30)], 0.045, &mut |u, w, rng| paint(mix([0.32, 0.09, 0.11], [0.58, 0.27, 0.28], 0.5 + 0.4 * (w * 60.0).sin() + 0.3 * u + 0.15 * rng.s()), FLESH, STIFF));
            for _ in 0..240 {
                let (q, a) = (rng.f().sqrt(), rng.f() * TAU);
                put(&mut out, [q * 0.29 * a.cos(), 0.36 + 0.04 * (1.0 - q), q * 0.29 * a.sin()], [0.0, 1.0, 0.0], [a.cos(), 0.0, a.sin()], 0.045, 0.03, 0.4, paint(mix([0.42, 0.20, 0.14], [0.62, 0.42, 0.26], q), FLESH, STIFF));
            }
            for i in 0..150 {
                let q = ((i as f32 + 0.5) / 150.0).sqrt();
                let a = i as f32 * 2.39996;
                let (s, c) = a.sin_cos();
                let (l, curl) = (0.34 + 0.22 * rng.f(), 0.5 * rng.s());
                let foot = [c * q * 0.28, 0.36, s * q * 0.28];
                let path: Vec<(V3, f32)> = (0..6).map(|k| {
                    let u = k as f32 / 5.0;
                    let far = l * u * (0.25 + 1.0 * q) ;
                    let (s, c) = (a + curl * u * u).sin_cos();
                    ([foot[0] + c * far, foot[1] + l * (u * (1.25 - 0.55 * q) - 0.35 * q * u * u), foot[2] + s * far], 0.0165 * (1.0 - 0.35 * u))
                }).collect();
                let tone = rng.f();
                limb(&mut out, &mut rng, &path, 0.046, &mut |u, _, _| paint(mix(mix([0.44, 0.27, 0.16], [0.62, 0.45, 0.26], tone), [0.86, 0.74, 0.50], u * u), FLESH, SOFT));
                let tip = path[5].0;
                put(&mut out, tip, unit(sub(tip, path[4].0)), across(unit(sub(tip, path[4].0))), 0.020, 0.019, 1.0, paint(if v == 0 { [0.62, 0.22, 0.58] } else { [0.60, 0.86, 0.46] }, FLESH, SOFT));
            }
        }
        GiantClam => {
            // Two shells whose folds fit into each other, and the mantle between their lips
            let lip = |x: f32| 0.085 * (x * 9.5).cos() * (1.0 - 0.45 * x * x);
            for e in [-1.0f32, 1.0] {
                let at = |u: f32, w: f32| {
                    let x = (w - 0.5) * 2.0;
                    let tall = 0.66 * (1.0 - 0.42 * x * x);
                    let fold = 0.055 * (x * 9.5).cos() * u;
                    [x * 0.86 * (0.55 + 0.45 * (u * 1.5).sin()), u * tall, e * (0.42 * (u * 2.75).sin().max(0.0) * (1.0 - 0.55 * x * x) + 0.05) * (1.0 - 0.35 * u) + e * fold * 0.6 + lip(x) * u * u]
                };
                sheet(&mut out, &mut rng, (34, 88), &at, &mut |u, w, _, rng| {
                    let grow = 0.5 + 0.5 * (u * 60.0 + 2.0 * noise([w * 7.0, u, e], 990)).sin();
                    let c = mix([0.34, 0.30, 0.235], [0.74, 0.69, 0.58], 0.25 + 0.45 * grow + 0.3 * u + 0.12 * rng.s());
                    Some(paint(mix(c, [0.36, 0.30, 0.16], ease(0.45, 0.8, 0.5 + 0.5 * noise([w * 9.0, u * 5.0, e], 995)) * 0.8), CORAL, STIFF))
                });
                sheet(&mut out, &mut rng, (12, 96), &|u, w| {
                    let x = (w - 0.5) * 1.86;
                    let y = 0.66 * (1.0 - 0.42 * x * x) - 0.035 + 0.045 * (u * 3.1).sin();
                    [x * 0.80, y, lip(x) + e * u * 0.17 * (1.0 - 0.6 * x * x)]
                }, &mut |u, _, p, rng| {
                    let spot = ease(0.25, 0.45, noise(mul(p, 24.0), 997 + v));
                    let deep = if v == 0 { [0.012, 0.075, 0.30] } else { [0.05, 0.16, 0.10] };
                    Some(paint(mix(mix(deep, [0.03, 0.34, 0.50], u + 0.2 * rng.s()), [0.32, 0.86, 0.80], spot * 0.85), FLESH, STIFF))
                });
            }
        }
        Urchin => {
            for _ in 0..500 {
                let n = some_way(&mut rng);
                put(&mut out, add([0.0, 0.33, 0.0], mul(n, 0.27)), n, across(n), 0.040, 0.034, 0.5, paint(mix([0.018, 0.010, 0.022], [0.085, 0.030, 0.080], rng.f()), CORAL, STIFF));
            }
            for i in 0..330 {
                let y = 1.0 - (i as f32 + 0.5) / 330.0 * 1.55;
                let a = i as f32 * 2.39996;
                let r = (1.0 - y * y).max(0.0).sqrt();
                let d = unit([a.cos() * r + 0.12 * rng.s(), y + 0.12 * rng.s(), a.sin() * r + 0.12 * rng.s()]);
                let l = 0.30 + 0.24 * rng.f();
                let tone = rng.f();
                for k in 0..4 {
                    let u = (k as f32 + 0.5) / 4.0;
                    let side = cross(d, across(d));
                    let c = if v == 0 { mix([0.040, 0.016, 0.055], [0.20, 0.075, 0.22], tone * 0.6 + 0.4 * u) } else { mix([0.10, 0.020, 0.016], [0.42, 0.13, 0.085], tone * 0.6 + 0.4 * u) };
                    put(&mut out, add([0.0, 0.33, 0.0], mul(d, 0.25 + l * u)), side, d, l * 0.16, 0.0085 * (1.15 - u), 0.6 + 0.4 * u, paint(c, CORAL, STIFF));
                }
            }
        }
        SoftCoral => {
            for i in 0..6 {
                let a = i as f32 * 1.05 + 0.3 * rng.s();
                let way = unit([a.cos() * 0.45, 1.0, a.sin() * 0.45]);
                let l = 0.34 + 0.12 * rng.f();
                bushy(&mut out, &mut rng, [a.cos() * 0.03, -0.03, a.sin() * 0.03], way, l, 0.050, 3);
            }
        }
        SeaGrass => {
            for _ in 0..34 {
                let (a, r) = (rng.f() * TAU, 0.30 * rng.f().sqrt());
                let h = 0.55 + 0.50 * rng.f();
                ribbon(&mut out, &mut rng, [a.cos() * r, -0.02, a.sin() * r], h, 0.0125, 13);
            }
        }
        Kelp => {
            for i in 0..5 {
                let (a, r) = (i as f32 * 1.4 + v as f32, 0.012 + 0.020 * rng.f());
                let h = 0.72 + 0.27 * rng.f();
                let lean = 1.0 + 1.2 * rng.f();
                let at = |u: f32| [a.cos() * r * (1.0 + lean * u) + 0.008 * (u * 11.0 + a).sin(), h * u, a.sin() * r * (1.0 + lean * u) + 0.008 * (u * 9.0 + a).cos()];
                let path: Vec<(V3, f32)> = (0..15).map(|k| (at(k as f32 / 14.0), 0.0016)).collect();
                limb(&mut out, &mut rng, &path, 0.030, &mut |_, _, rng| paint(mix([0.11, 0.075, 0.016], [0.24, 0.17, 0.045], rng.f()), FLESH, SOFT));
                let leaves = 46;
                for k in 0..leaves {
                    let u = 0.06 + 0.94 * (k as f32 + rng.f()) / leaves as f32;
                    let b = k as f32 * 2.4 + a;
                    let (s, c) = b.sin_cos();
                    let p = at(u);
                    // Each blade hangs from a float
                    put(&mut out, add(p, [c * 0.0042, 0.001, s * 0.0042]), [c, 0.0, s], [0.0, 1.0, 0.0], 0.0050, 0.0036, 0.8, paint([0.34, 0.25, 0.06], FLESH, SOFT));
                    let l = (0.055 + 0.050 * rng.f()) * (1.0 + 0.5 * u);
                    let (tone, droop, wave) = (rng.f(), 0.25 + 0.5 * rng.f(), rng.f() * TAU);
                    for j in 0..9 {
                        let w = (j as f32 + 0.5) / 9.0;
                        let q = add(p, [c * l * w + 0.004 * (w * 9.0 + wave).sin() * s, l * (0.55 * w - droop * w * w), s * l * w - 0.004 * (w * 9.0 + wave).sin() * c]);
                        let along = unit([c, 0.55 - 2.0 * droop * w, s]);
                        let side = unit(add([-s, 0.0, c], [0.0, 0.7 * (w * 8.0 + wave).sin(), 0.0]));
                        let n = unit(cross(along, side));
                        put(&mut out, q, n, along, l / 9.0 * 1.25, 0.0066 * (0.35 + 2.2 * w * (1.0 - w) + 0.15 * (1.0 - w)), 0.55 + 0.45 * u, paint(mix([0.080, 0.066, 0.014], [0.290, 0.225, 0.048], tone * 0.50 + 0.30 * u + 0.20 * w), FLESH, LEAF));
                    }
                }
            }
        }
        SeaPen => {
            let path: Vec<(V3, f32)> = (0..9).map(|k| { let u = k as f32 / 8.0; ([0.05 * u * u, 0.98 * u - 0.03, 0.0], 0.030 - 0.018 * u) }).collect();
            limb(&mut out, &mut rng, &path, 0.030, &mut |_, _, rng| paint(mix([0.52, 0.27, 0.15], [0.80, 0.52, 0.32], rng.f()), FLESH, SOFT));
            for k in 0..44 {
                let u = 0.22 + 0.76 * k as f32 / 44.0;
                let side = if k % 2 == 0 { 1.0f32 } else { -1.0 };
                let l = 0.27 * ((u - 0.18) * 5.0).min(1.0) * (1.05 - u * 0.75);
                for j in 0..9 {
                    let w = (j as f32 + 0.5) / 9.0;
                    let p = [0.05 * u * u + 0.03 * (w * 2.0).sin() * l * 4.0 * 0.2, 0.98 * u + 0.45 * l * w, side * l * w];
                    let along = unit([0.1, 0.45, side]);
                    put(&mut out, p, unit(cross(along, [1.0, 0.0, 0.25 * side])), along, l / 9.0 * 0.9, 0.013 * (1.1 - 0.5 * w), 0.8, paint(mix([0.70, 0.24, 0.10], [0.94, 0.62, 0.38], w + 0.15 * rng.s()), FLESH, LEAF));
                    put(&mut out, add(p, [0.0, 0.014, 0.0]), [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], 0.010, 0.004, 1.0, paint([0.96, 0.86, 0.72], FLESH, SOFT));
                }
            }
        }
        GlowCoral => {
            for i in 0..8 {
                let a = i as f32 * 2.4 + v as f32;
                let mut p = [a.cos() * 0.03, -0.03, a.sin() * 0.03];
                let (h, far) = (0.55 + 0.45 * rng.f(), 0.25 + 0.30 * rng.f());
                let mut path = vec![(p, 0.030)];
                for k in 1..8 {
                    let u = k as f32 / 7.0;
                    p = [a.cos() * far * u + 0.03 * rng.s(), h * u - 0.03, a.sin() * far * u + 0.03 * rng.s()];
                    path.push((p, 0.030 - 0.018 * u));
                }
                limb(&mut out, &mut rng, &path, 0.030, &mut |u, _, rng| paint(mix([0.045, 0.060, 0.120], [0.10, 0.24, 0.36], u + 0.3 * rng.s()), CORAL, SOFT));
                for w in path.iter().skip(2) {
                    for _ in 0..7 {
                        let n = some_way(&mut rng);
                        put(&mut out, add(w.0, mul(n, w.1 * 1.35)), n, across(n), 0.0125, 0.012, 1.0, paint(mix([0.05, 0.50, 0.85], [0.18, 0.95, 0.80], rng.f()), FLESH, GLOW));
                    }
                }
            }
        }
        TubeWorms => {
            for i in 0..22 {
                let (a, r) = (i as f32 * 2.4 + v as f32, 0.085 * (i as f32).sqrt());
                let h = 0.50 + 0.45 * rng.f();
                let p = [a.cos() * r, -0.04, a.sin() * r];
                let path: Vec<(V3, f32)> = (0..6).map(|k| { let u = k as f32 / 5.0; ([p[0] * (1.0 + 0.4 * u) + 0.03 * (u * 5.0 + a).sin(), h * u - 0.04, p[2] * (1.0 + 0.4 * u) + 0.03 * (u * 4.0 + a).cos()], 0.027 + 0.008 * u) }).collect();
                limb(&mut out, &mut rng, &path, 0.040, &mut |u, _, rng| { let ring = 0.5 + 0.5 * (u * 70.0).sin(); paint(mix([0.40, 0.36, 0.28], [0.86, 0.83, 0.74], 0.35 + 0.35 * ring + 0.3 * rng.f()), CORAL, SOFT) });
                let q = path[5].0;
                for k in 0..26 {
                    let u = k as f32 / 26.0;
                    let (s, c) = (k as f32 * 2.4).sin_cos();
                    let n = unit([c, 0.25, s]);
                    put(&mut out, add(q, [c * 0.030 * (1.0 - 0.7 * u), 0.15 * u, s * 0.030 * (1.0 - 0.7 * u)]), n, [0.2 * c, 1.0, 0.2 * s], 0.022, 0.008, 0.9, paint(mix([0.42, 0.012, 0.010], [0.90, 0.10, 0.045], 0.3 + 0.7 * rng.f()), FLESH, SOFT));
                }
            }
        }
        SeaStack | Skerry => {
            let stack = kind == SeaStack;
            let seed = 1101 + v * 40 + stack as u32 * 7;
            let bulk = move |p: V3| {
                if stack {
                    // Worn thin by the waves at its foot, capped by harder beds
                    let y = p[1].clamp(-0.4, 1.0);
                    let r = 0.27 - 0.10 * y + 0.10 * ease(0.15, -0.35, y) + 0.030 * (y * 23.0 + 2.0 * noise(mul(p, 3.0), seed)).sin();
                    let d = (p[0] - 0.03 * (y * 4.0).sin()).hypot(p[2] * 1.18) - r;
                    d.max(p[1] - 0.93 - 0.05 * noise([p[0] * 7.0, 0.0, p[2] * 7.0], seed + 2)) + 0.075 * fbm(mul(p, 5.0), seed + 3, 4) - 0.030 * ease(0.10, 0.0, noise([p[0] * 5.0, p[1] * 1.3, p[2] * 5.0], seed + 4).abs())
                } else {
                    // A reef of leaning blades with gullies between them
                    let x = p[0] + 0.45 * p[1];
                    let blade = (0.5 + 0.5 * (x * 8.5 + 1.8 * noise(mul(p, 2.2), seed)).sin()).powf(0.7);
                    let far = (p[0] / 1.05).hypot(p[2] / 0.72);
                    let top = (1.0 - far * far) * (0.36 + 0.50 * blade) * (0.75 + 0.55 * noise([p[0] * 2.7, 0.0, p[2] * 2.7], seed + 5)) + 0.06 * fbm(mul(p, 6.0), seed + 6, 3) - 0.04;
                    (p[1] - top) * 0.42
                }
            };
            let f = move |p: V3| cavernous(bulk(p), p, if stack { 2.6 } else { 3.4 }, if stack { -0.10 } else { 0.10 }, seed);
            let (gap, count) = if stack { (0.0085, 1_500) } else { (0.0165, 2_000) };
            skin(&mut out, &mut rng, gap, count, -0.30, &f, &|rng| {
                let (a, r) = (rng.f() * TAU, rng.f().sqrt());
                if stack { [a.cos() * 0.26, -0.30 + 1.3 * rng.f(), a.sin() * 0.22] } else { [a.cos() * r * 1.05, 0.9 * rng.f() - 0.1, a.sin() * r * 0.72] }
            }, &|p, n| {
                let open = (f(add(p, mul(n, 0.05))) / 0.05).clamp(0.0, 1.0);
                let mut c = stone_colour(mul(p, 1.4), n, open, [0.095, 0.088, 0.082], [0.345, 0.315, 0.275], seed);
                if !stack {
                    // What has grown on it; above the water the shader takes the colour away
                    c = mix(c, grown(p, n, &f, seed).c, 0.75);
                }
                paint(c, SHORE, STIFF)
            });
            if !stack {
                let guests: Vec<Vec<Splat>> = [(SoftCoral, 6), (TubeSponge, 7), (Anemone, 9), (FanCoral, 6)].iter().map(|(k, by)| fewer(*k, version, *by)).collect();
                let hues = [[1.0, 1.0, 1.0], [1.25, 0.60, 0.70], [1.15, 0.85, 0.35], [0.65, 0.55, 1.30], [1.35, 0.70, 0.35]];
                on(&mut out, &mut rng, 46, &f, [0.0, 0.0, 0.0], [1.05, 0.75, 0.74], |out, i, p, n, rng| {
                    if p[1] < 0.40 {
                        set(out, &guests[i % 4], p, unit(add(n, [0.0, 0.9, 0.0])), 0.07 + 0.07 * rng.f(), rng.f() * TAU, hues[(rng.f() * 4.99) as usize]);
                    }
                });
            }
        }
        _ => {}
    }
    // The meshes count z ahead, the shader behind
    for s in &mut out {
        (s.p[2], s.n[2], s.t[2]) = (-s.p[2], -s.n[2], -s.t[2]);
    }
    order(out)
}

/// A model with one of `by` splats left, each larger.
fn fewer(k: Flora, version: usize, by: usize) -> Vec<Splat> {
    let w = (by as f32).sqrt();
    thing(k, version).into_iter().step_by(by).map(|mut s| { s.long = (s.long * w).min(LONGEST); s.short = (s.short * w).min(s.long); s }).collect()
}

/// `d` with winding caves in it: `wide` of them, `k` turns to a unit.
fn cavernous(d: f32, p: V3, k: f32, wide: f32, seed: u32) -> f32 {
    if d.abs() > 0.45 {
        return d;
    }
    let q = mul(p, k);
    let (a, b) = (noise(q, seed + 21), noise(add(q, [5.2, 1.3, 7.7]), seed + 22));
    let cave = wide - (a * a + b * b).sqrt() * 0.55;
    // Smoothly taken out
    let h = (0.5 + 0.5 * (cave - d) / 0.05).clamp(0.0, 1.0);
    d + (cave - d) * h + 0.05 * h * (1.0 - h)
}

/// Rock under water: crusts of coralline algae, turf, sponges, bare dark stone in the hollows.
fn grown(p: V3, n: V3, f: &dyn Fn(V3) -> f32, seed: u32) -> Paint {
    let open = (f(add(p, mul(n, 0.08))) / 0.08).clamp(0.0, 1.0);
    let (a, b) = (fbm(mul(p, 3.3), seed + 31, 3), fbm(mul(p, 5.1), seed + 37, 3));
    let fine = 0.5 + 0.5 * noise(mul(p, 32.0), seed + 41);
    let bare = mix([0.075, 0.066, 0.062], [0.30, 0.265, 0.225], 0.3 + 0.5 * fine + 0.3 * n[1]);
    let of = if n[1] > 0.10 && a > -0.02 {
        (mix([0.070, 0.085, 0.022], [0.225, 0.215, 0.075], fine), TURF)
    } else if b > 0.10 {
        (mix([0.26, 0.085, 0.125], [0.55, 0.27, 0.31], fine), CORAL)
    } else if b < -0.24 {
        (mix([0.44, 0.13, 0.030], [0.74, 0.33, 0.080], fine), CORAL)
    } else {
        (bare, STONE)
    };
    paint(mul(of.0, 0.45 + 0.60 * open), of.1, STIFF)
}

/// `count` spots on the upper side of a body around `c`.
fn on(out: &mut Vec<Splat>, rng: &mut Rng, count: usize, f: &dyn Fn(V3) -> f32, c: V3, r: V3, mut put: impl FnMut(&mut Vec<Splat>, usize, V3, V3, &mut Rng)) {
    for i in 0..count {
        let y = 0.96 - 0.90 * (i as f32 + 0.5) / count as f32;
        let (s, k) = (i as f32 * 2.39996).sin_cos();
        let q = (1.0 - y * y).sqrt();
        let way = [q * k, y, q * s];
        // From outside inwards until there is ground
        let mut t = 1.5;
        let mut p = c;
        while t > 0.1 {
            p = [c[0] + way[0] * r[0] * t, c[1] + way[1] * r[1] * t, c[2] + way[2] * r[2] * t];
            if f(p) < 0.004 {
                break;
            }
            t -= 0.012;
        }
        if t > 0.35 && p[1] > 0.02 {
            put(out, i, p, unit([way[0] / r[0], way[1] / r[1], way[2] / r[2]]), rng);
        }
    }
}

fn staghorn(out: &mut Vec<Splat>, rng: &mut Rng, foot: V3, way: V3, l: f32, r: f32, left: u32) {
    let bend = unit(add(way, [0.35 * rng.s(), 0.35, 0.35 * rng.s()]));
    let (mid, tip) = (add(foot, mul(way, l * 0.5)), add(add(foot, mul(way, l * 0.5)), mul(bend, l * 0.5)));
    let end = left == 0;
    let r1 = if end { r * 0.55 } else { r * 0.80 };
    limb(out, rng, &[(foot, r), (mid, r * 0.92), (tip, r1)], 0.026, &mut |u, _, rng| {
        let pale = if end { ease(0.35, 1.0, u) } else { 0.0 };
        paint(mix(mix([0.40, 0.24, 0.13], [0.66, 0.44, 0.27], 0.25 + 0.6 * rng.f()), [0.93, 0.89, 0.83], pale), CORAL, STIFF)
    });
    if end {
        cap(out, tip, bend, r1, paint([0.95, 0.92, 0.88], CORAL, STIFF));
        return;
    }
    for k in 0..if left == 3 { 3 } else { 2 } {
        let a = k as f32 * 2.4 + rng.f() * 2.0;
        let x = across(bend);
        let side = add(mul(x, a.cos()), mul(cross(bend, x), a.sin()));
        let from = if k == 2 { mid } else { tip };
        let next = unit(add(add(mul(bend, 1.0), mul(side, 0.70)), [0.0, 0.25, 0.0]));
        let l = l * (0.60 + 0.16 * rng.f());
        staghorn(out, rng, from, next, l, r1 * 0.88, left - 1);
    }
}

fn bushy(out: &mut Vec<Splat>, rng: &mut Rng, foot: V3, way: V3, l: f32, r: f32, left: u32) {
    let tip = add(foot, mul(way, l));
    limb(out, rng, &[(foot, r), (tip, r * 0.62)], 0.034, &mut |u, _, rng| paint(mix([0.58, 0.40, 0.44], [0.84, 0.62, 0.68], u + 0.3 * rng.s()), FLESH, SOFT));
    if left == 0 {
        // Polyps, each a tuft of small lobes
        let tone = rng.f();
        for _ in 0..15 {
            let n = some_way(rng);
            let n = unit(add(n, mul(way, 0.5)));
            let c = mix([0.52, 0.085, 0.20], [0.92, 0.42, 0.56], tone * 0.5 + 0.5 * rng.f());
            put(out, add(tip, mul(n, 0.030 + 0.022 * rng.f())), n, across(n), 0.0155, 0.0135, 0.5 + 0.5 * n[1].max(0.0), paint(c, FLESH, SOFT));
        }
        return;
    }
    for k in 0..3 {
        let a = k as f32 * 2.1 + rng.f();
        let x = across(way);
        let side = add(mul(x, a.cos()), mul(cross(way, x), a.sin()));
        bushy(out, rng, add(foot, mul(way, l * (0.55 + 0.45 * k as f32 / 2.0))), unit(add(add(way, mul(side, 0.85)), [0.0, 0.2, 0.0])), l * 0.56, r * 0.60, left - 1);
    }
}

/// A flat blade that winds upwards.
fn ribbon(out: &mut Vec<Splat>, rng: &mut Rng, foot: V3, h: f32, wide: f32, pieces: usize) {
    let (yaw, lean, wave, tone) = (rng.f() * TAU, 0.10 + 0.35 * rng.f(), rng.f() * TAU, rng.f());
    let (s, c) = yaw.sin_cos();
    let at = |u: f32| add(foot, [c * h * lean * u * u + 0.022 * (u * 6.0 + wave).sin(), h * u, s * h * lean * u * u + 0.022 * (u * 5.0 + wave).cos()]);
    for j in 0..pieces {
        let u = (j as f32 + 0.5) / pieces as f32;
        let along = unit(sub(at(u + 0.03), at(u - 0.03)));
        let (s, c) = (yaw + 1.5 + 0.9 * (u * 3.0 + wave).sin()).sin_cos();
        let n = unit(sub([c, 0.0, s], mul(along, dot([c, 0.0, s], along))));
        // Old tips are brown and crusted
        let old = ease(0.62, 1.0, u) * ease(0.35, 0.8, tone);
        let green = mix([0.030, 0.105, 0.016], [0.120, 0.270, 0.045], 0.15 + 0.5 * u + 0.35 * tone);
        put(out, at(u), n, along, h / pieces as f32 * 0.74, wide * (1.0 - 0.45 * u * u), 0.30 + 0.70 * u, paint(mix(green, mix([0.20, 0.15, 0.06], [0.46, 0.42, 0.30], rng.f()), old), FLESH, LEAF));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn things_are_whole_and_not_too_many() {
        let mut sum = 0;
        for k in THINGS {
            for v in 0..KINDS {
                let t = std::time::Instant::now();
                let all = thing(k, v);
                let reach = all.iter().map(|s| len(sub(s.p, [0.0, 0.5, 0.0]))).fold(0.0, f32::max);
                println!("{k:?} {v}: {} splats, reach {reach:.2}, grain {:.4}, {:?}", all.len(), crate::splats::grain(&all), t.elapsed());
                assert!((400..150_000).contains(&all.len()), "{k:?} {v}: {}", all.len());
                assert!(reach < REACH && all.iter().all(|s| s.p.iter().chain(&s.n).chain(&s.t).all(|x| x.is_finite())), "{k:?} {v}: {reach}");
                assert!(all.iter().all(|s| (len(s.n) - 1.0).abs() < 1e-3 && dot(s.n, s.t).abs() < 1e-3 && s.short <= s.long && s.long <= LONGEST));
                sum += all.len();
            }
        }
        println!("{sum} in all");
    }

    #[test]
    fn colours_come_through() {
        for c in [[0.0, 0.5, 1.0], [0.3, 0.2, 0.1], [0.9, 0.05, 0.4]] {
            let mut out = Vec::new();
            put(&mut out, [0.0; 3], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], 0.01, 0.01, 1.0, paint(c, STONE, STIFF));
            assert!(colour_of(&out[0]).iter().zip(c).all(|(a, b)| (a - b).abs() < 0.04));
        }
    }
}

/// How far any of these models reaches from half its height.
pub const REACH: f32 = 1.35;
