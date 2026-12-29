//! Small bodies: a belt of asteroids around the Earth, outside the orbit of the Moon, the larger ones in it that have a
//! name, comets with their tails, and shooting stars.

use crate::math::{smoothstep, DVec3};
use crate::noise::{fbm3, hash3a, value_noise3};
use std::f64::consts::TAU;
use std::sync::OnceLock;

/// The belt: distance of its middle from the centre of the Earth, and how far it spreads (m).
pub const BELT_R: f64 = 5.6e8;
pub const BELT_W: f64 = 1.3e7;
pub const BELT_H: f64 = 7.0e6;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Shape {
    Lumpy,
    /// Two that have grown together.
    Twin,
    /// Spun into a ridge around the middle.
    Top,
    Comet,
}

pub struct Body {
    pub name: &'static str,
    pub what: &'static str,
    /// Relative to the centre of the Earth (m).
    pub pos: DVec3,
    pub radius: f64,
    pub shape: Shape,
    pub seed: i32,
    pub colour: [f32; 3],
    /// Metal shines.
    pub gloss: f32,
}

impl Body {
    pub fn is_comet(&self) -> bool {
        self.shape == Shape::Comet
    }

    /// Where one comes to rest, relative to the Earth, what one looks at and which way is up.
    pub fn approach(&self) -> (DVec3, DVec3, DVec3) {
        let up = belt_up();
        let side = self.pos.normalize().cross(up).normalize();
        let back = self.pos.normalize().neg().scale(0.72).add(side.scale(0.62)).add(up.scale(0.32)).normalize();
        (self.pos.add(back.scale(self.radius * if self.is_comet() { 7.0 } else { 3.6 })), self.pos, up)
    }

    /// Distance of the ground from the middle, in the direction `d`.
    pub fn surface(&self, d: DVec3) -> f64 {
        self.radius * relief(self.shape, self.seed, d)
    }
}

/// North of the belt; it is tilted a little against the orbit of the Moon.
pub fn belt_up() -> DVec3 {
    DVec3::new(0.10, 0.985, -0.14).normalize()
}

/// Place in the belt at `a` around it, `u` outwards and `v` upwards.
pub fn belt_at(a: f64, u: f64, v: f64) -> DVec3 {
    let up = belt_up();
    let e = up.cross(DVec3::Z).normalize();
    e.scale(a.cos()).add(up.cross(e).scale(a.sin())).scale(BELT_R + u).add(up.scale(v))
}

/// How crowded the belt is at `p`, 0..1.
pub fn belt_density(p: DVec3) -> f64 {
    let v = p.dot(belt_up());
    let u = p.sub(belt_up().scale(v)).len() - BELT_R;
    let q = (u / BELT_W).powi(2) + (v / BELT_H).powi(2);
    if q > 6.0 { 0.0 } else { (-q).exp() }
}

pub fn bodies() -> &'static [Body] {
    static LIST: OnceLock<Vec<Body>> = OnceLock::new();
    LIST.get_or_init(|| {
        let rock = |name, what, a: f64, radius, shape, seed, colour, gloss| Body { name, what, pos: belt_at(a, 0.0, 0.0), radius, shape, seed, colour, gloss };
        let ice = |name, what, dir: DVec3, d: f64, radius, seed| Body { name, what, pos: dir.normalize().scale(d), radius, shape: Shape::Comet, seed, colour: [0.20, 0.19, 0.19], gloss: 0.1 };
        vec![
            rock("小惑星 黒曜", "炭素質の小惑星", 0.4, 6_200.0, Shape::Lumpy, 11, [0.15, 0.14, 0.14], 0.05),
            rock("小惑星 ふたつ岩", "二つがくっついた小惑星", 1.7, 4_100.0, Shape::Twin, 23, [0.42, 0.33, 0.25], 0.05),
            rock("小惑星 独楽", "こま形の小惑星", 2.9, 2_600.0, Shape::Top, 37, [0.24, 0.23, 0.24], 0.05),
            rock("小惑星 銀鉄", "金属質の小惑星", 4.1, 8_400.0, Shape::Lumpy, 53, [0.52, 0.49, 0.45], 0.9),
            rock("小惑星 赤錆", "岩石質の小惑星", 5.3, 5_200.0, Shape::Lumpy, 71, [0.45, 0.25, 0.16], 0.05),
            ice("シラサギ彗星", "長い尾の彗星", DVec3::new(0.55, 0.62, 0.56), 4.6e8, 5_400.0, 101),
            ice("カムイ彗星", "青い尾の彗星", DVec3::new(-0.70, 0.48, 0.52), 6.6e8, 3_800.0, 131),
            ice("ホノオ彗星", "明るい彗星", DVec3::new(0.12, -0.55, -0.83), 5.2e8, 7_000.0, 151),
        ]
    })
}

/// Ground of a small body as a share of its mean radius.
pub fn relief(shape: Shape, seed: i32, d: DVec3) -> f64 {
    let h = |k: i32| hash3a(k, 3, 7, seed);
    // Longer one way than the other
    let q = DVec3::new(d.x / (1.12 + 0.18 * h(1)), d.y / (0.82 + 0.12 * h(2)), d.z / (0.90 + 0.12 * h(3)));
    let mut r = match shape {
        Shape::Twin | Shape::Comet => {
            // Two balls, one behind the other
            let ball = |c: f64, r: f64| {
                let b = d.x * c;
                let q = b * b - c * c + r * r;
                if q > 0.0 { b + q.sqrt() } else { 0.0 }
            };
            let (a, b) = (ball(-0.42, 0.74), ball(0.62, 0.56));
            let k = 0.16;
            let m = (0.5 + 0.5 * (a - b) / k).clamp(0.0, 1.0);
            b + (a - b) * m + k * m * (1.0 - m)
        }
        Shape::Top => 1.02 - 0.22 * d.y.abs().powf(1.3) + 0.07 * (-(d.y / 0.10).powi(2)).exp(),
        Shape::Lumpy => 1.0 / q.len(),
    };
    let s = 1.7;
    r += 0.26 * (fbm3(d.x * s, d.y * s, d.z * s, seed, 3) - 0.5) * if shape == Shape::Top { 0.4 } else { 1.0 };
    r += 0.055 * (fbm3(d.x * 7.0, d.y * 7.0, d.z * 7.0, seed + 5, 4) - 0.5);
    // Craters, a few of them large
    for i in 0..22 {
        let c = |k: i32| hash3a(i, k, 29, seed);
        let (y, a) = (2.0 * c(1) - 1.0, c(2) * TAU);
        let w = (1.0 - y * y).sqrt();
        let size = 0.05 + 0.34 * c(3).powi(4);
        let x = d.dist(DVec3::new(w * a.cos(), y, w * a.sin())) / size;
        if x < 1.7 {
            let bowl = if x < 1.0 { x * x - 1.0 } else { 0.0 };
            r += size * (0.24 * bowl + 0.05 * (-((x - 1.0) / 0.22).powi(2)).exp());
        }
    }
    r.max(0.3)
}

/// Mesh `[position, normal]*` of a body of radius 1, from a cube of `n` by `n` squares a side.
pub fn body_mesh(shape: Shape, seed: i32, n: usize) -> (Vec<f32>, Vec<u32>) {
    let at = |d: DVec3| d.scale(relief(shape, seed, d));
    let (mut v, mut ix) = (Vec::with_capacity(6 * (n + 1) * (n + 1) * 6), Vec::with_capacity(36 * n * n));
    for f in 0..6 {
        let s = if f % 2 == 0 { 1.0 } else { -1.0 };
        let axis = |k: usize| match k % 3 { 0 => DVec3::X, 1 => DVec3::Y, _ => DVec3::Z };
        let (w, a, b) = (axis(f / 2).scale(s), axis(f / 2 + 1), axis(f / 2 + 2).scale(s));
        let base = (v.len() / 6) as u32;
        let dir = |i: f64, j: f64| {
            let t = |k: f64| ((2.0 * k / n as f64 - 1.0) * std::f64::consts::FRAC_PI_4).tan();
            w.add(a.scale(t(i))).add(b.scale(t(j))).normalize()
        };
        // One ring more than drawn, so that light runs on across the edges of the cube
        let m = n + 3;
        let p: Vec<DVec3> = (0..m * m).map(|k| at(dir((k % m) as f64 - 1.0, (k / m) as f64 - 1.0))).collect();
        for j in 0..=n {
            for i in 0..=n {
                let k = (j + 1) * m + i + 1;
                let nrm = p[k + 1].sub(p[k - 1]).cross(p[k + m].sub(p[k - m])).normalize();
                v.extend([p[k].x, p[k].y, p[k].z, nrm.x, nrm.y, nrm.z].map(|x| x as f32));
                if i < n && j < n {
                    let c = base + (j * (n + 1) + i) as u32;
                    let r = (n + 1) as u32;
                    ix.extend([c, c + 1, c + r + 1, c, c + r + 1, c + r]);
                }
            }
        }
    }
    (v, ix)
}

/// One of the nameless rocks of the belt.
#[derive(Clone, Copy, Debug)]
pub struct Rock {
    pub pos: DVec3,
    pub radius: f64,
    pub axis: DVec3,
    /// Turns per second, and where it is at second 0.
    pub spin: f64,
    pub phase: f64,
    pub model: usize,
    pub shade: f32,
}

pub const MODELS: usize = 4;
pub const CELL: f64 = 5_000.0;

/// Shape and seed of the meshes the nameless rocks share.
pub fn model(i: usize) -> (Shape, i32) {
    [(Shape::Lumpy, 201), (Shape::Lumpy, 233), (Shape::Twin, 257), (Shape::Top, 281)][i % MODELS]
}

fn cell_of(p: DVec3) -> [i32; 3] {
    [p.x, p.y, p.z].map(|v| (v / CELL).floor() as i32)
}

fn rock_in(c: [i32; 3], density: f64) -> Option<Rock> {
    let h = |k: i32| hash3a(c[0], c[1], c[2], 7000 + k);
    // They keep to swarms
    let swarm = smoothstep(0.30, 0.62, value_noise3(c[0] as f64 * 0.11, c[1] as f64 * 0.11, c[2] as f64 * 0.11, 77));
    if h(0) > density * (0.05 + 0.42 * swarm) {
        return None;
    }
    let radius = 24.0 + 520.0 * h(1).powi(6) + 60.0 * h(2);
    let free = CELL - 2.2 * radius;
    let o = |i: usize| c[i] as f64 * CELL + 1.1 * radius + free * h(3 + i as i32);
    let pos = DVec3::new(o(0), o(1), o(2));
    if bodies().iter().any(|b| b.pos.dist(pos) < b.radius * 2.4 + radius) {
        return None;
    }
    let (y, a) = (2.0 * h(6) - 1.0, TAU * h(7));
    let w = (1.0 - y * y).sqrt();
    Some(Rock {
        pos, radius, axis: DVec3::new(w * a.cos(), y, w * a.sin()), spin: (0.002 + 0.012 * h(8)) * (60.0 / radius).sqrt().min(1.0), phase: h(9),
        model: (h(10) * MODELS as f64) as usize % MODELS, shade: h(11) as f32,
    })
}

/// Rocks within `n` cells of `p`.
pub fn rocks_near(p: DVec3, n: i32, out: &mut Vec<Rock>) {
    out.clear();
    let density = belt_density(p);
    if density < 0.004 {
        return;
    }
    let c = cell_of(p);
    for x in -n..=n {
        for y in -n..=n {
            for z in -n..=n {
                if x * x + y * y + z * z <= n * n {
                    out.extend(rock_in([c[0] + x, c[1] + y, c[2] + z], density));
                }
            }
        }
    }
}

/// Room around `p` (m) before the next rock or body, if there are any within reach.
pub fn room(p: DVec3) -> f64 {
    let named = bodies().iter().map(|b| (p.dist(b.pos), b)).min_by(|a, b| a.0.total_cmp(&b.0));
    let mut best = named.map_or(f64::INFINITY, |(d, b)| if d < b.radius * 3.0 { d - b.surface(p.sub(b.pos).normalize()) } else { d - b.radius * 1.2 }).max(8.0);
    if belt_density(p) > 0.004 {
        let mut l = Vec::new();
        rocks_near(p, 2, &mut l);
        let d = l.iter().map(|r| p.dist(r.pos) - r.radius).fold(f64::INFINITY, f64::min).max(8.0);
        // Faster where there is nothing for a while
        best = best.min(d + 32_000.0 * smoothstep(5_000.0, 10_000.0, d));
    }
    best
}

/// Keep a ball of radius `r` out of the rocks: `(push, normal)`.
pub fn push_out(p: DVec3, r: f64) -> Option<(DVec3, DVec3)> {
    let hit = |c: DVec3, ground: f64| {
        let (n, d) = (p.sub(c).normalize(), p.dist(c));
        (d < ground + r && d > 1.0).then(|| (n.scale(ground + r - d), n))
    };
    if let Some(b) = bodies().iter().find(|b| p.dist(b.pos) < b.radius * 2.0) {
        return hit(b.pos, b.surface(p.sub(b.pos).normalize()));
    }
    if belt_density(p) < 0.004 {
        return None;
    }
    let mut l = Vec::new();
    rocks_near(p, 1, &mut l);
    l.iter().find_map(|q| hit(q.pos, q.radius * 1.05))
}

/// Something that glows in the sky: a ribbon from its head on, or a ball if `len` is 0.
#[derive(Clone, Copy, Debug)]
pub struct Plume {
    pub head: DVec3,
    pub len: f64,
    pub dir: DVec3,
    /// Half its width at the head and at the end; for a ball how sharp it is, and its radius.
    pub w0: f64,
    pub w1: f64,
    /// How far the end lies off the straight line.
    pub bend: DVec3,
    pub colour: [f32; 3],
    /// 0 a smooth ribbon, 1 with rays that stream along it, 2 a ball, 3 a shooting star.
    pub kind: f32,
}

/// Tails, comas and jets of the comets, the planets, and shooting stars for somebody at `eye`.
pub fn plumes(eye: DVec3, up: DVec3, sun: DVec3, low: bool, t: f64, out: &mut Vec<Plume>) {
    out.clear();
    let ball = |head, w1, sharp, colour| Plume { head, len: 0.0, dir: DVec3::Y, w0: sharp, w1, bend: DVec3::ZERO, colour, kind: 2.0 };
    for (i, c) in bodies().iter().filter(|b| b.is_comet()).enumerate() {
        let d = eye.dist(c.pos);
        let away = sun.neg();
        let side = away.cross(belt_up()).normalize();
        let blue = [[0.30, 0.55, 1.0], [0.16, 0.50, 1.0], [0.42, 0.50, 0.95]][i % 3];
        let dust = [[1.0, 0.86, 0.62], [0.75, 0.84, 0.92], [1.0, 0.70, 0.40]][i % 3];
        let gas = [[0.45, 0.95, 0.72], [0.30, 0.80, 1.0], [0.80, 0.95, 0.60]][i % 3];
        let dim = |c: [f32; 3], k: f64| c.map(|v| v * k as f32);
        let long = [1.9e8, 1.4e8, 1.6e8][i % 3];
        // From far off a wide fan, close up rays that start at the ground
        let near = 1.0 - smoothstep(2.0e5, 2.0e7, d);
        out.push(Plume { head: c.pos, len: long, dir: away, w0: c.radius * 0.8 + 1.2e6 * (1.0 - near), w1: 8.0e6 - 6.6e6 * near, bend: DVec3::ZERO, colour: dim(blue, 0.62 - 0.34 * near), kind: 1.0 });
        out.push(Plume { head: c.pos, len: long * 0.72, dir: away, w0: c.radius * 1.2 + 1.8e6 * (1.0 - near), w1: 2.6e7 - 2.2e7 * near, bend: side.scale(-0.30 * long), colour: dim(dust, 0.42 - 0.26 * near), kind: 0.0 });
        out.push(ball(c.pos, 9.0e6, 2.4, dim(gas, 0.75 * smoothstep(3.0e6, 3.0e7, d))));
        out.push(ball(c.pos, 2.2e6, 3.0, dim([1.0, 0.97, 0.88], 1.8 * smoothstep(8.0e5, 8.0e6, d))));
        // What lights up around the nucleus itself
        out.push(ball(c.pos, c.radius * 9.0, 1.6, dim(gas, 0.06 * near)));
        for k in 0..6 {
            let h = |m: i32| hash3a(k, m, 5, c.seed);
            let (a, w) = (TAU * h(1), 0.25 + 0.55 * h(2));
            let q = sun.scale(1.0).add(side.scale(w * a.cos())).add(side.cross(sun).scale(w * a.sin())).normalize();
            if near > 0.01 {
                let puff = 0.75 + 0.25 * (t * (0.3 + 0.4 * h(4)) + 9.0 * h(5)).sin();
                out.push(Plume {
                    head: c.pos.add(q.scale(c.surface(q) * 0.96)), len: c.radius * (3.0 + 3.0 * h(3)), dir: q, w0: c.radius * 0.04, w1: c.radius * 0.8,
                    bend: away.scale(c.radius * 2.6), colour: dim([0.80, 0.90, 1.0], 0.40 * near * puff), kind: 1.0,
                });
            }
        }
    }
    // The planets one sees with the naked eye, all near the path of the sun
    let path = belt_up();
    let e = path.cross(DVec3::Z).normalize();
    for (a, b, size, col) in [(0.9, 0.03, 0.0011, [1.6, 1.5, 1.3]), (2.2, -0.02, 0.0008, [1.3, 0.55, 0.30]), (3.6, 0.02, 0.0011, [1.4, 1.2, 0.95]), (5.1, -0.04, 0.0008, [1.1, 0.95, 0.65])] {
        let d = e.scale(f64::cos(a)).add(path.cross(e).scale(f64::sin(a))).add(path.scale(b)).normalize();
        out.push(ball(eye.add(d.scale(1.0e9)), size * 1.0e9, 3.0, col));
    }
    if low {
        shooting_stars(eye, up, t, out);
    }
    let mut lights = Vec::new();
    crate::satellites::passing(eye, sun, t, &mut lights);
    out.extend(lights.into_iter().map(|(p, k)| ball(p, p.dist(eye) * 0.0042, 2.2, [6.0 * k, 5.8 * k, 5.2 * k])));
}

/// Every few seconds one, and now and then a whole shower out of one corner of the sky.
fn shooting_stars(eye: DVec3, up: DVec3, t: f64, out: &mut Vec<Plume>) {
    const SLOT: f64 = 2.5;
    let east = if up.y.abs() < 0.96 { DVec3::Y } else { DVec3::X }.cross(up).normalize();
    let north = up.cross(east);
    let level = |a: f64| east.scale(a.cos()).add(north.scale(a.sin()));
    let shower = (t / 420.0).fract() > 0.82;
    let few = if shower { 5 } else { 1 };
    let now = (t / SLOT).floor() as i32;
    for (slot, k) in [now - 1, now].into_iter().flat_map(|s| (0..few).map(move |k| (s, k))) {
        let h = |m: i32| hash3a(slot, k, m, 911);
        if h(0) > if shower { 0.85 } else { 0.70 } {
            continue;
        }
        let life = 0.5 + 0.9 * h(1);
        let age = t - (slot as f64 + h(2)) * SLOT;
        if !(0.0..life).contains(&age) {
            continue;
        }
        let from = eye.add(level(TAU * h(3)).scale(40_000.0 + 130_000.0 * h(4))).add(up.scale(80_000.0 + 25_000.0 * h(5)));
        let from_a = if shower { (t / 420.0).floor() * 2.4 } else { TAU * h(6) };
        let dir = level(from_a).add(up.scale(-0.35 - 0.5 * h(7))).normalize();
        let x = age / life;
        let bright = (4.0 * x * (1.0 - x)).sqrt() * (0.5 + 1.6 * h(8).powi(3));
        let tint = if h(9) < 0.3 { [0.55, 1.0, 0.75] } else if h(9) < 0.5 { [1.0, 0.80, 0.55] } else { [0.85, 0.92, 1.0] };
        out.push(Plume {
            head: from.add(dir.scale(42_000.0 * age)), len: 12_000.0 + 20_000.0 * h(8), dir: dir.neg(), w0: 170.0, w1: 20.0, bend: DVec3::ZERO,
            colour: tint.map(|c: f32| c * 6.0 * bright as f32), kind: 3.0,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_bodies_are_whole_and_solid() {
        for b in bodies() {
            let (v, ix) = body_mesh(b.shape, b.seed, 48);
            assert!(v.iter().all(|x| x.is_finite()) && ix.iter().all(|&i| (i as usize) < v.len() / 6));
            // Every normal points outwards, more or less, and the winding agrees
            let p = |i: u32| DVec3::new(v[i as usize * 6] as f64, v[i as usize * 6 + 1] as f64, v[i as usize * 6 + 2] as f64);
            let bad = ix.chunks(3).filter(|t| p(t[1]).sub(p(t[0])).cross(p(t[2]).sub(p(t[0]))).dot(p(t[0])) < 0.0).count();
            assert!(bad * 25 < ix.len() / 3, "{}: {bad} of {} faces inside out", b.name, ix.len() / 3);
            let (place, aim, _) = b.approach();
            assert!(push_out(place, 5.0).is_none() && place.dist(aim) > b.radius * 2.0);
            let d = DVec3::new(0.3, 0.8, -0.5).normalize();
            let (push, _) = push_out(b.pos.add(d.scale(b.radius * 0.2)), 2.0).unwrap();
            assert!((b.radius * 0.2 + push.len() - 2.0 - b.surface(d)).abs() < 1.0);
            // Clear of the Moon and of the Earth
            assert!(b.pos.len() > 4.2e8);
        }
    }

    #[test]
    fn the_belt_is_full_of_rocks() {
        let mut l = Vec::new();
        let t = std::time::Instant::now();
        let mut n = Vec::new();
        for i in 0..24 {
            let p = belt_at(i as f64 * 0.26, 0.0, 0.0);
            rocks_near(p, 9, &mut l);
            n.push(l.len());
            for (i, a) in l.iter().enumerate() {
                assert!(l[..i].iter().all(|b| a.pos.dist(b.pos) > a.radius + b.radius), "two rocks in one another");
                if let Some((push, _)) = push_out(a.pos.add(a.axis.scale(a.radius * 0.8)), 1.0) {
                    assert!(push.len() < a.radius * 2.0);
                } else {
                    panic!("fell into a rock");
                }
            }
        }
        println!("BELT rocks within 45 km: {n:?}, {:.2} ms each", t.elapsed().as_secs_f64() * 1e3 / 24.0);
        assert!(n.iter().sum::<usize>() > 24 * 120 && n.iter().all(|&k| k < 2200), "{n:?}");
        rocks_near(DVec3::new(7.0e6, 0.0, 0.0), 9, &mut l);
        assert!(l.is_empty() && room(DVec3::new(7.0e6, 0.0, 0.0)) > 1e8);
    }

    #[test]
    fn plumes_are_finite() {
        let mut l = Vec::new();
        let mut stars = 0;
        for i in 0..2000 {
            plumes(DVec3::new(0.0, 6.4e6, 0.0), DVec3::Y, DVec3::new(0.0, -0.6, 0.8), true, i as f64 * 0.4, &mut l);
            assert!(l.iter().all(|p| p.colour.iter().all(|c| c.is_finite()) && p.head.len().is_finite()) && l.len() < 90);
            stars += l.iter().filter(|p| p.kind == 3.0).count();
        }
        assert!(stars > 50, "{stars}");
    }
}
