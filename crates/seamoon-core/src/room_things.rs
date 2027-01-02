//! Whole things in a room that are more than a few bricks: game cabinets, cranes full of soft toys, fruit in crates.
//! `interior.rs` keeps one brick for each, whose material says what it is and which way it looks.

use crate::interior::Brick;
use crate::room_shapes::Solid;
use std::sync::atomic::{AtomicBool, Ordering};

/// The first of the materials that stand for a whole thing.
pub const FIRST: f32 = 40.0;
/// Coloured plastic, plush, fruit: which one is in the fraction.
pub const LACQUER: f32 = 32.0;
pub const PLUSH: f32 = 33.0;
pub const FRUITS: f32 = 34.0;
const BLACK: f32 = 21.0;
const STEEL: f32 = 23.0;
const OAK: f32 = 9.05;
const LAMP: f32 = 31.0;
const WHITE: f32 = 14.0;
const GAME: f32 = 30.0;
const SCREEN: f32 = 13.0;
const FABRIC: f32 = 11.0;
const CLOTHES: f32 = 15.0;
const LINEN: f32 = 17.0;
/// Cloth that hangs in folds which are there to be touched.
const FOLDS: f32 = 17.10;
pub const ART: f32 = 25.0;

/// A picture that looks the way `q` of a frame of `interior.rs`. Set 0 is for homes, 1 posters, 2 paintings.
pub fn art(set: u8, q: u8) -> f32 {
    ART + 0.1 * q as f32 + 0.02 + 0.03 * set as f32
}

/// Of plastic and plush, as the shader has them.
pub const COLOURS: [[f32; 3]; 12] = [
    [0.018, 0.018, 0.022], [0.72, 0.70, 0.66], [0.52, 0.030, 0.028], [0.72, 0.20, 0.025], [0.76, 0.50, 0.04], [0.08, 0.34, 0.09],
    [0.03, 0.34, 0.36], [0.03, 0.14, 0.48], [0.025, 0.045, 0.16], [0.20, 0.06, 0.38], [0.70, 0.18, 0.34], [0.34, 0.19, 0.09],
];
/// Of apples, oranges, green apples, lemons, plums, tomatoes, potatoes and lettuce.
pub const SKINS: [[f32; 3]; 8] = [
    [0.42, 0.035, 0.025], [0.78, 0.27, 0.02], [0.27, 0.42, 0.06], [0.80, 0.58, 0.05], [0.10, 0.025, 0.10], [0.60, 0.05, 0.02], [0.36, 0.24, 0.12], [0.16, 0.34, 0.07],
];

static LIGHT: AtomicBool = AtomicBool::new(false);

/// Fewer pieces, for phones.
pub fn set_light(on: bool) {
    LIGHT.store(on, Ordering::Relaxed);
}

pub fn is_light() -> bool {
    LIGHT.load(Ordering::Relaxed)
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Thing {
    Cabinet,
    Crane,
    Fruit,
    Television,
    /// On a plinth in a gallery.
    Sculpture,
    /// For somebody to sleep in.
    Bed,
    /// A doctor's, and the curtain on a stand beside it.
    Couch,
    Screen,
}

const ALL: [Thing; 8] = [Thing::Cabinet, Thing::Crane, Thing::Fruit, Thing::Television, Thing::Sculpture, Thing::Bed, Thing::Couch, Thing::Screen];

/// The material of a brick that stands for `t`, turned as a frame of `interior.rs`.
pub fn code(t: Thing, q: u8) -> f32 {
    FIRST + t as u8 as f32 + q as f32 * 0.1
}

pub struct Part {
    pub solid: Solid,
    pub mat: f32,
    /// Where on a picture each corner is. The whole part before the first is the number of the picture.
    pub uv: Option<Vec<[f32; 2]>>,
}

/// Which colour of a table the shader has.
fn tone(base: f32, k: usize) -> f32 {
    base + 0.01 + 0.035 * (k % 12) as f32
}

struct Maker {
    x: f64,
    y: f64,
    z: f64,
    q: u8,
    parts: Vec<Part>,
    seed: f64,
}

type P = [f64; 3];

impl Maker {
    fn turn(&self, d: P) -> P {
        match self.q {
            0 => d,
            1 => [d[2], d[1], -d[0]],
            2 => [-d[0], d[1], -d[2]],
            _ => [-d[2], d[1], d[0]],
        }
    }

    fn roll(&self, k: usize) -> f64 {
        ((self.seed + k as f64 * 7.137).sin() * 4375.85).rem_euclid(1.0)
    }

    /// Things of one material go into one solid.
    fn add(&mut self, s: Solid, mat: f32) {
        let i = match self.parts.iter().position(|p| p.mat == mat && p.uv.is_none()) {
            Some(i) => i,
            None => {
                self.parts.push(Part { solid: Solid::default(), mat, uv: None });
                self.parts.len() - 1
            }
        };
        let o = [self.x, self.y, self.z];
        let turned: Vec<_> = s.verts.iter().map(|(p, n)| (self.turn(*p), self.turn(*n))).collect();
        let to = &mut self.parts[i].solid;
        let base = to.verts.len() as u32;
        to.verts.extend(turned.into_iter().map(|(p, n)| (std::array::from_fn(|k| p[k] + o[k]), n)));
        to.tris.extend(s.tris.iter().map(|t| t.map(|i| i + base)));
    }

    fn rod(&mut self, a: P, b: P, r: f64, mat: f32) {
        self.add(Solid::rod(a, b, r, r), mat);
    }

    fn block(&mut self, a: P, b: P, r: f64, mat: f32) {
        self.add(Solid::soft(&Brick { a, b, mat }, r), mat);
    }

    fn face(&mut self, q: [P; 4], mat: f32) {
        self.add(face(q), mat);
    }

    /// A face with picture `id` on it: corners from the lower left as one looks at it, anticlockwise.
    fn picture(&mut self, q: [P; 4], mat: f32, id: usize) {
        let mut s = face(q);
        let o = [self.x, self.y, self.z];
        for (p, n) in &mut s.verts {
            let t = self.turn(*p);
            (*p, *n) = (std::array::from_fn(|k| t[k] + o[k]), self.turn(*n));
        }
        let i = id as f32;
        self.parts.push(Part { solid: s, mat, uv: Some(vec![[i + 0.01, 0.0], [i + 0.99, 0.0], [i + 0.99, 1.0], [i + 0.01, 1.0]]) });
    }

    fn ball(&mut self, c: P, r: P, mat: f32) {
        self.add(ball(c, r, 7, -1), mat);
    }
}

/// Flat, facing the side from which its corners go round anticlockwise.
fn face(q: [P; 4]) -> Solid {
    let (u, v): (P, P) = (std::array::from_fn(|k| q[1][k] - q[0][k]), std::array::from_fn(|k| q[3][k] - q[0][k]));
    let n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    let l = n.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
    Solid { verts: q.map(|p| (p, n.map(|x| x / l))).to_vec(), tris: vec![[0, 1, 2], [0, 2, 3]] }
}

/// A ball of `n` slices, from row `low` (-1: from near its foot, 0: only the upper half).
fn ball(c: P, r: P, n: usize, low: i32) -> Solid {
    let mut s = Solid::default();
    let ring = |s: &mut Solid, k: i32| -> Vec<u32> {
        let (up, out) = (k as f64 * 0.62).sin_cos();
        (0..n).map(|i| {
            let (sn, cs) = (std::f64::consts::TAU * i as f64 / n as f64).sin_cos();
            s.vert([c[0] + r[0] * cs * out, c[1] + r[1] * up, c[2] + r[2] * sn * out], [cs * out, up, sn * out])
        }).collect()
    };
    let rows: Vec<Vec<u32>> = (low..2).map(|k| ring(&mut s, k)).collect();
    let top = s.vert([c[0], c[1] + r[1], c[2]], [0.0, 1.0, 0.0]);
    for i in 0..n {
        let j = (i + 1) % n;
        for w in rows.windows(2) {
            s.quad([w[0][i], w[0][j], w[1][j], w[1][i]]);
        }
        let l = rows.last().unwrap();
        s.tri([l[i], l[j], top]);
    }
    s
}

/// A smooth skin: `f` gives the point at `u` around and `v` along, and the middle of the body there.
fn skin(nu: usize, nv: usize, f: impl Fn(f64, f64) -> (P, P)) -> Solid {
    let mut s = Solid::default();
    let e = 1e-3;
    for j in 0..=nv {
        for i in 0..=nu {
            let (u, v) = (i as f64 / nu as f64, (j as f64 / nv as f64).clamp(e, 1.0 - e));
            let (p, mid) = f(u, v);
            let d = |a: P, b: P| -> P { std::array::from_fn(|k| a[k] - b[k]) };
            let (a, b) = (d(f(u + e, v).0, f(u - e, v).0), d(f(u, v + e).0, f(u, v - e).0));
            let n = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
            let l = n.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-15) * if (0..3).map(|k| n[k] * (p[k] - mid[k])).sum::<f64>() < 0.0 { -1.0 } else { 1.0 };
            s.vert(p, n.map(|x| x / l));
        }
    }
    let w = nu as u32 + 1;
    for j in 0..nv as u32 {
        for i in 0..nu as u32 {
            s.quad([j * w + i, j * w + i + 1, (j + 1) * w + i + 1, (j + 1) * w + i]);
        }
    }
    s
}

/// A vase, balanced stones, a ring, a twisted column or a flame, of stone, bronze or glaze.
fn sculpture(m: &mut Maker, coarse: bool) {
    use std::f64::consts::{PI, TAU};
    let (kind, k) = ((m.roll(1) * 4.99) as usize, if coarse { 1 } else { 2 });
    let (stone, bronze) = (if m.roll(2) < 0.6 { 8.05 } else { tone(LACQUER, 1) }, tone(LACQUER, 11));
    let mat = if m.roll(3) < 0.5 { stone } else { bronze };
    let (a, b) = (m.roll(4), m.roll(5));
    match kind {
        0 => {
            // Foot, belly, neck and lip
            let line = [(0.0, 0.085), (0.03, 0.080), (0.06, 0.055), (0.20, 0.13 + 0.04 * a), (0.38, 0.17 + 0.03 * a), (0.52, 0.13), (0.62, 0.055 + 0.02 * b), (0.72, 0.055), (0.78, 0.085), (0.785, 0.070), (0.74, 0.045)];
            let at = move |v: f64| {
                let t = v * (line.len() - 1) as f64;
                let i = (t as usize).min(line.len() - 2);
                let (p, q, r, s) = (line[i.max(1) - 1], line[i], line[i + 1], line[(i + 2).min(line.len() - 1)]);
                let f = t - i as f64;
                let c = |p: f64, q: f64, r: f64, s: f64| q + 0.5 * f * (r - p + f * (2.0 * p - 5.0 * q + 4.0 * r - s + f * (3.0 * (q - r) + s - p)));
                (c(p.0, q.0, r.0, s.0), c(p.1, q.1, r.1, s.1))
            };
            let glaze = [tone(LACQUER, 8), tone(LACQUER, 11), tone(LACQUER, 1), tone(LACQUER, 6)][(b * 3.99) as usize];
            m.add(skin(12 * k, 10 * k, |u, v| {
                let ((y, r), (s, c)) = (at(v), (u * TAU).sin_cos());
                ([r * c, y.max(0.0), r * s], [0.0, if v > 0.95 { y + 0.1 } else { y }, 0.0])
            }), glaze);
            if a > 0.45 && !coarse {
                for s in [-1.0, 1.0] {
                    m.add(skin(6, 6 * k, |u, v| {
                        let (t, (sn, cs)) = (v * PI, (u * TAU).sin_cos());
                        let c = [s * (0.065 + 0.10 * t.sin()), 0.72 - 0.24 * v, 0.0];
                        let w = [s * (t.sin() * 0.9 + 0.1), 0.6 * t.cos(), 0.0];
                        ([c[0] + 0.013 * cs * w[0], c[1] + 0.013 * cs * w[1], 0.013 * sn], c)
                    }), glaze);
                }
            }
        }
        1 => {
            let mut y = 0.0;
            for (i, r) in [0.20, 0.145, 0.10].into_iter().enumerate() {
                let (c, flat) = ([0.05 * (a - 0.5) * i as f64, y + r * 0.72, 0.05 * (b - 0.5) * i as f64], 0.72);
                m.add(skin(10 * k, 6 * k, |u, v| {
                    let ((su, cu), (sv, cv)) = ((u * TAU).sin_cos(), (v * PI).sin_cos());
                    let l = r * (1.0 + 0.05 * (3.0 * u * TAU + i as f64).sin() * sv);
                    ([c[0] + l * sv * cu, c[1] - l * flat * cv, c[2] + l * sv * su], c)
                }), if i == 1 { bronze } else { stone });
                y += 2.0 * r * flat - 0.012;
            }
        }
        2 => {
            m.block([-0.13, 0.0, -0.07], [0.13, 0.05, 0.07], 0.004, tone(LACQUER, 0));
            m.add(skin(18 * k, 6 * k, |u, v| {
                // Flat in cross-section, turning once on its way round
                let ((s, c), (sv, cv), (st, ct)) = ((u * TAU).sin_cos(), (v * TAU).sin_cos(), (u * PI + a * 3.0).sin_cos());
                let (p, q) = (0.075 * cv, 0.030 * sv);
                let (out, side) = (p * ct - q * st, p * st + q * ct);
                let mid = [0.24 * c, 0.335 + 0.24 * s, 0.0];
                ([(0.24 + out) * c, 0.335 + (0.24 + out) * s, side], mid)
            }), mat);
        }
        3 => {
            let n = 3.0 + (b * 2.99).floor();
            m.add(skin(16 * k, 12 * k, |u, v| {
                let t = u * TAU;
                let r = (0.155 - 0.075 * v) * (1.0 + 0.22 * (n * (t + (1.6 + a) * v)).cos());
                ([r * t.cos(), 0.88 * v, r * t.sin()], [0.0, 0.88 * v, 0.0])
            }), mat);
        }
        _ => {
            m.add(skin(12 * k, 14 * k, |u, v| {
                let (t, w) = (u * TAU, (PI * v.powf(0.7)).sin().max(0.0));
                let (cx, cz) = (0.10 * (v * 5.0 + a * 6.0).sin() * v, 0.07 * (v * 4.0 + b * 6.0).cos() * v);
                let turn = v * 2.4;
                let (x, z) = ((0.03 + 0.19 * w) * t.cos(), (0.02 + 0.075 * w) * t.sin());
                ([cx + x * turn.cos() - z * turn.sin(), 0.88 * v, cz + x * turn.sin() + z * turn.cos()], [cx, 0.88 * v, cz])
            }), mat);
        }
    }
}

/// Full in the middle and thin at the seam, with its corners drawn out.
fn pillow(m: &mut Maker, c: P, half: P) {
    use std::f64::consts::{PI, TAU};
    let (nu, nv) = if is_light() { (12, 5) } else { (20, 8) };
    let p = |x: f64| x.signum() * x.abs().powf(0.55);
    m.add(skin(nu, nv, |u, v| {
        let ((su, cu), (sv, cv)) = ((u * TAU).sin_cos(), (v * PI).sin_cos());
        let r = sv.max(0.0).powf(0.45);
        ([c[0] + half[0] * r * p(cu), c[1] - half[1] * cv, c[2] + half[2] * r * p(su)], c)
    }), LINEN);
}

/// A cover over a mattress as wide as `hw` and as high as `top`, from `z0` to `z1`, hanging down at the sides and, if it is the
/// end of the bed, at the foot.
fn cover(m: &mut Maker, hw: f64, top: f64, (z0, z1): (f64, f64), end: bool, mat: f32) {
    const HANG: f64 = 0.17;
    const ROUND: f64 = 0.045;
    // Along the cloth past the edge: how far out, and how far down
    let over = |s: f64| if s <= -ROUND { (s, 0.0) } else {
        let t = ((s + ROUND) / (ROUND * std::f64::consts::FRAC_PI_2)).min(1.0) * std::f64::consts::FRAC_PI_2;
        (-ROUND + ROUND * t.sin(), ROUND * (1.0 - t.cos()) + (s + ROUND - ROUND * std::f64::consts::FRAC_PI_2).max(0.0))
    };
    let (a, b) = (m.roll(7) * 6.0, m.roll(8) * 6.0);
    let n = if is_light() { 1 } else { 2 };
    let long = (z1 - z0) + if end { HANG } else { 0.0 };
    m.add(skin(10 * n, if end { 8 * n } else { 2 }, |u, v| {
        let s = (u * 2.0 - 1.0) * (hw + HANG);
        let (ox, dx) = over(s.abs() - hw);
        let (oz, dz) = if end { over(v * long - (z1 - z0)) } else { (v * long - (z1 - z0), 0.0) };
        // It falls a little outwards, and in one round fold at the corners
        let (x, z) = (s.signum() * (hw + ox + 0.06 * dx), z1 + oz + 0.06 * dz);
        let down = (dx.powi(4) + dz.powi(4)).sqrt().sqrt();
        // Not drawn tight: it swells and lies in creases that run askew
        let swell = 0.010 * (5.0 * x + a).sin() * (4.0 * z + b).sin() + 0.007 * (17.0 * x + 9.0 * z + a + 1.6 * (6.0 * z + b).sin()).sin();
        let out = 1.0 + 0.012 * (26.0 * z + a).sin() * (down / HANG).min(1.0);
        ([x * out, top - down + swell * (1.0 - down / HANG).max(0.0), z], [x * 0.4, top - 0.35, z.min(z1 - 0.3)])
    }), mat);
}

/// Its head is at the back.
fn bed(m: &mut Maker, hw: f64) {
    let light = is_light();
    m.block([-hw + 0.02, 0.14, -0.98], [hw - 0.02, 0.31, 1.00], 0.012, OAK);
    for (x, z) in [(-hw + 0.07, -0.92), (hw - 0.07, -0.92), (-hw + 0.07, 0.94), (hw - 0.07, 0.94)] {
        m.block([x - 0.03, 0.0, z - 0.03], [x + 0.03, 0.15, z + 0.03], 0.006, OAK);
    }
    match (m.roll(1) * 3.0) as usize {
        0 => {
            m.block([-hw, 0.20, -1.05], [hw, 1.0, -1.0], 0.012, OAK);
            let n = if hw > 0.6 { 3 } else { 2 };
            for i in 0..n {
                let (x0, x1) = (-hw + 0.05 + (2.0 * hw - 0.06) * i as f64 / n as f64, -hw + 0.01 + (2.0 * hw - 0.06) * (i + 1) as f64 / n as f64);
                m.block([x0, 0.56, -1.005], [x1, 0.95, -0.985], 0.008, OAK);
            }
        }
        1 => {
            for x in [-hw + 0.03, hw - 0.03] {
                m.block([x - 0.03, 0.0, -1.05], [x + 0.03, 1.0, -0.99], 0.008, OAK);
            }
            for (y0, y1) in [(0.90, 0.97), (0.48, 0.54)] {
                m.block([-hw + 0.06, y0, -1.035], [hw - 0.06, y1, -1.005], 0.006, OAK);
            }
            let n = (hw * if light { 7.0 } else { 15.0 }) as usize;
            for i in 0..n {
                let x = (hw - 0.06) * (2.0 * (i as f64 + 0.5) / n as f64 - 1.0);
                m.rod([x, 0.53, -1.02], [x, 0.91, -1.02], 0.011, OAK);
            }
        }
        _ => {
            // Upholstered, in fields
            let n = if hw > 0.6 { 4 } else { 3 };
            for i in 0..n {
                let at = |i: usize| -hw + 2.0 * hw * i as f64 / n as f64;
                m.block([at(i) + 0.002, 0.18, -1.05], [at(i + 1) - 0.002, 1.0, -0.975], 0.022, FABRIC);
            }
        }
    }
    m.block([-hw + 0.03, 0.30, -0.97], [hw - 0.03, 0.50, 1.00], 0.045, LINEN);
    cover(m, hw - 0.02, 0.525, (0.06, 1.01), true, CLOTHES);
    // The sheet, turned down over it
    cover(m, hw - 0.015, 0.535, (-0.08, 0.14), false, LINEN);
    for i in 0..if hw > 0.6 { 2 } else { 1 } {
        let x = if hw > 0.6 { -0.36 + 0.72 * i as f64 } else { 0.0 };
        pillow(m, [x, 0.555, -0.74], [0.29, 0.070, 0.20]);
    }
}

fn couch(m: &mut Maker) {
    let pad = tone(LACQUER, [6, 1, 8, 11][(m.roll(1) * 3.99) as usize]);
    for (x, z) in [(-0.34, -0.88), (0.34, -0.88), (-0.34, 0.88), (0.34, 0.88)] {
        m.rod([x, 0.03, z], [x, 0.40, z], 0.017, STEEL);
        m.rod([x, 0.0, z], [x, 0.035, z], 0.024, BLACK);
    }
    for x in [-0.34, 0.34] {
        m.rod([x, 0.385, -0.90], [x, 0.385, 0.90], 0.014, STEEL);
    }
    // Drawers, which open to either side
    m.block([-0.31, 0.12, -0.70], [0.31, 0.39, 0.70], 0.006, WHITE);
    for s in [-1.0, 1.0] {
        for i in 0..3 {
            let z = -0.465 + 0.465 * i as f64;
            let (a, b): (f64, f64) = (0.305 * s, 0.325 * s);
            m.block([a.min(b), 0.135, z - 0.222], [a.max(b), 0.375, z + 0.222], 0.005, WHITE);
            if !is_light() {
                m.rod([0.340 * s, 0.325, z - 0.07], [0.340 * s, 0.325, z + 0.07], 0.006, STEEL);
            }
        }
    }
    // Two cushions, a strip of paper over them, and the roll it comes from
    m.block([-0.39, 0.40, -0.98], [0.39, 0.495, -0.43], 0.030, pad);
    m.block([-0.39, 0.40, -0.425], [0.39, 0.495, 0.98], 0.030, pad);
    m.block([-0.27, 0.490, -0.95], [0.27, 0.499, 0.955], 0.002, WHITE);
    m.block([-0.27, 0.33, 0.976], [0.27, 0.480, 0.984], 0.002, WHITE);
    m.rod([-0.28, 0.44, -0.982], [0.28, 0.44, -0.982], 0.040, WHITE);
    pillow(m, [0.0, 0.545, -0.74], [0.27, 0.052, 0.19]);
}

/// The curtain runs along `v`.
fn screen(m: &mut Maker) {
    use std::f64::consts::TAU;
    for z in [-0.97, 0.95] {
        m.rod([0.0, 0.05, z], [0.0, 2.06, z], 0.013, STEEL);
        m.rod([-0.17, 0.05, z], [0.17, 0.05, z], 0.012, STEEL);
        for x in [-0.16, 0.16] {
            m.ball([x, 0.022, z], [0.022; 3], BLACK);
        }
    }
    m.rod([0.0, 2.05, -0.97], [0.0, 2.05, 0.95], 0.011, STEEL);
    let (n, folds, h) = if is_light() { (30, 7.0, m.roll(1) * 6.0) } else { (84, 14.0, m.roll(1) * 6.0) };
    let mut s = Solid::default();
    for side in [1.0, -1.0] {
        let mut last: Option<[u32; 2]> = None;
        for i in 0..=n {
            let t = i as f64 / n as f64;
            // Now close together, now further apart
            let phase = t * TAU * folds + 1.3 * (t * TAU * 2.0 + h).sin();
            let rate = TAU * folds + 1.3 * TAU * 2.0 * (t * TAU * 2.0 + h).cos();
            let (w, c) = phase.sin_cos();
            let grow = 0.030 * c * rate / 1.86;
            let l = (1.0 + grow * grow).sqrt() * side;
            let nn = [1.0 / l, 0.0, -grow / l];
            let z = -0.94 + 1.86 * t;
            let two = [s.vert([0.030 * w, 0.34 + 0.006 * (phase * 0.5).sin(), z], nn), s.vert([0.016 * w, 2.03, z], nn)];
            if let Some(l) = last {
                s.quad([l[0], two[0], two[1], l[1]]);
            }
            last = Some(two);
        }
    }
    m.add(s, FOLDS);
}

fn cabinet(m: &mut Maker) {
    let (hue, id) = ((m.roll(1) * 9.99) as usize + 2, (m.roll(2) * 9.99) as usize);
    let (skin, edge, dark) = (tone(LACQUER, if m.roll(3) < 0.4 { 0 } else { hue }), tone(LACQUER, hue + 3), tone(LACQUER, 0));
    // The outline of the cheeks: `(v, y)`, from the foot at the back up and round
    let o = [(-0.34, 0.0), (-0.34, 1.70), (-0.12, 1.79), (0.12, 1.78), (0.09, 1.54), (0.01, 1.47), (0.05, 1.05), (0.31, 0.92), (0.33, 0.80), (0.24, 0.70), (0.24, 0.05), (0.21, 0.0)];
    let hub = (-0.12, 0.92);
    for s in [-1.0, 1.0] {
        let (out, inn) = (0.37 * s, 0.34 * s);
        for (x, way) in [(out, s), (inn, -s)] {
            let mut p = Solid::default();
            let c = p.vert([x, hub.1, hub.0], [way, 0.0, 0.0]);
            let r: Vec<u32> = o.iter().map(|(v, y)| p.vert([x, *y, *v], [way, 0.0, 0.0])).collect();
            for i in 0..r.len() {
                p.tri([c, r[i], r[(i + 1) % r.len()]]);
            }
            m.add(p, skin);
        }
        // Moulding along the edge that shows
        for (i, w) in o[..11].windows(2).enumerate() {
            let edge = if i == 0 { skin } else { edge };
            let (a, b) = (w[0], w[1]);
            m.face(if s > 0.0 { [[inn, a.1, a.0], [inn, b.1, b.0], [out, b.1, b.0], [out, a.1, a.0]] } else { [[out, a.1, a.0], [out, b.1, b.0], [inn, b.1, b.0], [inn, a.1, a.0]] }, edge);
        }
    }
    let w = 0.34;
    let across = |a: (f64, f64), b: (f64, f64), w: f64| -> [P; 4] { [[-w, a.1, a.0], [w, a.1, a.0], [w, b.1, b.0], [-w, b.1, b.0]] };
    // From the kick plate up: front, desk, bezel, speakers, sign, lid
    m.face(across((0.20, 0.0), (0.21, 0.76), w), dark);
    m.face(across((0.21, 0.76), (0.30, 0.86), w), dark);
    m.face(across((0.30, 0.86), (0.03, 0.99), w), edge);
    m.face(across((0.03, 0.99), (-0.05, 1.49), w), BLACK);
    m.face(across((-0.05, 1.49), (0.07, 1.55), w), BLACK);
    m.face(across((0.07, 1.55), (0.10, 1.77), w), dark);
    m.face(across((0.10, 1.77), (-0.12, 1.78), w), dark);
    m.face(across((-0.12, 1.78), (-0.33, 1.69), w), dark);
    m.face([[w, 0.0, -0.33], [-w, 0.0, -0.33], [-w, 1.69, -0.33], [w, 1.69, -0.33]], dark);
    m.picture(across((0.028, 1.045), (-0.034, 1.44), 0.27), GAME, id);
    m.picture(across((0.076, 1.565), (0.102, 1.755), 0.33), GAME, id + 16);
    // Coin door
    m.block([-0.13, 0.28, 0.20], [0.13, 0.60, 0.222], 0.004, STEEL);
    for x in [-0.05, 0.05] {
        m.block([x - 0.022, 0.46, 0.22], [x + 0.022, 0.53, 0.230], 0.003, BLACK);
    }
    // Stick and buttons on the slope of the desk
    let desk = |u: f64, t: f64, up: f64| -> P { [u, 0.86 + 0.13 * t + 0.90 * up, 0.30 - 0.27 * t + 0.43 * up] };
    m.rod(desk(-0.17, 0.5, 0.0), desk(-0.165, 0.5, 0.075), 0.007, STEEL);
    let knob = desk(-0.165, 0.5, 0.088);
    m.ball(knob, [0.020; 3], tone(LACQUER, 2));
    for i in 0..if LIGHT.load(Ordering::Relaxed) { 3 } else { 6 } {
        let (u, t) = (0.03 + 0.075 * (i % 3) as f64, 0.62 - 0.30 * (i / 3) as f64 + 0.05 * (i % 3) as f64);
        m.rod(desk(u, t, -0.002), desk(u, t, 0.010), 0.017, tone(LACQUER, [2, 4, 7, 5, 1, 10][i]));
    }
}

/// Soft toys: a body, a head and two ears.
fn toy(m: &mut Maker, c: P, r: f64, k: usize) {
    let mat = tone(PLUSH, 1 + (m.roll(k + 300) * 10.99) as usize);
    let (sn, cs) = (m.roll(k + 200) * 6.28).sin_cos();
    m.add(ball(c, [r, r * 0.92, r], 6, -1), mat);
    let h = [c[0] + sn * r * 0.45, c[1] + r * 1.15, c[2] + cs * r * 0.45];
    m.add(ball(h, [r * 0.72; 3], 6, -1), mat);
    let long = if m.roll(k + 400) < 0.35 { 2.6 } else { 1.0 };
    for s in [-1.0, 1.0] {
        let e = [h[0] + cs * s * r * 0.45, h[1] + r * (0.38 + 0.26 * long), h[2] - sn * s * r * 0.45];
        m.add(ball(e, [r * 0.24, r * 0.30 * long, r * 0.24], 5, -1), mat);
    }
    // Snout and eyes
    let n = [h[0] + sn * r * 0.62, h[1] - r * 0.12, h[2] + cs * r * 0.62];
    m.add(ball(n, [r * 0.28, r * 0.22, r * 0.28], 5, 0), tone(PLUSH, 1));
    for s in [-1.0, 1.0] {
        let e = [h[0] + sn * r * 0.62 + cs * s * r * 0.28, h[1] + r * 0.18, h[2] + cs * r * 0.62 - sn * s * r * 0.28];
        m.add(ball(e, [r * 0.09; 3], 4, 0), BLACK);
    }
}

fn crane(m: &mut Maker) {
    let hue = (m.roll(1) * 8.99) as usize + 2;
    let (skin, pale) = (tone(LACQUER, hue), tone(LACQUER, 1));
    m.block([-0.42, 0.0, -0.42], [0.42, 0.07, 0.34], 0.01, BLACK);
    m.block([-0.44, 0.06, -0.44], [0.44, 0.80, 0.38], 0.03, skin);
    // Where the prize comes out, and the desk
    m.block([-0.34, 0.16, 0.37], [0.02, 0.50, 0.395], 0.008, BLACK);
    m.block([-0.31, 0.19, 0.39], [-0.01, 0.40, 0.402], 0.004, STEEL);
    m.block([0.12, 0.30, 0.37], [0.30, 0.56, 0.392], 0.006, STEEL);
    m.block([-0.44, 0.70, 0.36], [0.44, 0.82, 0.45], 0.02, pale);
    m.rod([-0.12, 0.81, 0.41], [-0.12, 0.89, 0.41], 0.007, STEEL);
    m.ball([-0.12, 0.90, 0.41], [0.02; 3], tone(LACQUER, 2));
    m.rod([0.10, 0.815, 0.41], [0.10, 0.835, 0.41], 0.026, tone(LACQUER, 4));
    // Corner posts, back wall, the head with its sign
    for (x, z) in [(-0.42, -0.42), (0.42, -0.42), (-0.42, 0.36), (0.42, 0.36)] {
        m.rod([x, 0.80, z], [x, 1.72, z], 0.017, STEEL);
    }
    m.face([[-0.41, 0.80, -0.41], [0.41, 0.80, -0.41], [0.41, 1.70, -0.41], [-0.41, 1.70, -0.41]], pale);
    m.block([-0.44, 1.70, -0.44], [0.44, 1.95, 0.40], 0.03, skin);
    m.block([-0.36, 1.692, -0.34], [0.36, 1.70, -0.28], 0.002, LAMP);
    let id = (m.roll(2) * 9.99) as usize + 16;
    m.picture([[-0.39, 1.73, 0.402], [0.39, 1.73, 0.402], [0.39, 1.92, 0.402], [-0.39, 1.92, 0.402]], GAME, id);
    // Rails, the carriage and the claw
    let (cx, cz, drop) = (-0.20 + 0.4 * m.roll(4), -0.18 + 0.3 * m.roll(5), 1.36 + 0.10 * m.roll(6));
    for z in [-0.30, 0.26] {
        m.rod([-0.40, 1.66, z], [0.40, 1.66, z], 0.009, STEEL);
    }
    m.rod([cx, 1.64, -0.30], [cx, 1.64, 0.26], 0.012, STEEL);
    m.block([cx - 0.05, 1.58, cz - 0.05], [cx + 0.05, 1.66, cz + 0.05], 0.008, BLACK);
    m.rod([cx, drop, cz], [cx, 1.60, cz], 0.004, BLACK);
    m.rod([cx, drop - 0.06, cz], [cx, drop, cz], 0.030, pale);
    for i in 0..3 {
        let (sn, cs) = (0.5 + i as f64 * std::f64::consts::TAU / 3.0).sin_cos();
        let at = |r: f64, y: f64| [cx + cs * r, drop + y, cz + sn * r];
        m.rod(at(0.02, -0.05), at(0.085, -0.10), 0.006, STEEL);
        m.rod(at(0.085, -0.10), at(0.030, -0.19), 0.006, STEEL);
    }
    // A layer of toys and some on top of them; the chute in the corner at the front stays empty
    let mut k = 0;
    let light = LIGHT.load(Ordering::Relaxed);
    for (y, n, r) in [(0.86, 4usize, 0.088), (0.985, 3, 0.080)] {
        if light && y > 0.9 {
            continue;
        }
        for i in 0..n * n {
            let at = |j: usize, s: usize| (j as f64 + 0.5) / n as f64 * 0.74 - 0.37 + 0.05 * (m.roll(k + s) - 0.5);
            let (x, z) = (at(i % n, 20), at(i / n, 60) - 0.03);
            k += 1;
            if x < -0.16 && z > 0.10 || y > 0.9 && m.roll(k + 90) < 0.25 {
                continue;
            }
            toy(m, [x, y + 0.02 * m.roll(k + 120), z], r, k);
        }
    }
}

/// Crates on two steps, tilted towards whoever chooses.
fn fruit(m: &mut Maker, w: f64) {
    m.block([-w, 0.0, -0.43], [w, 0.50, 0.40], 0.008, OAK);
    m.block([-w, 0.50, -0.43], [w, 0.74, -0.03], 0.008, OAK);
    let n = (w * 2.0 / 0.46).round().max(1.0) as usize;
    let each = w * 2.0 / n as f64;
    let light = LIGHT.load(Ordering::Relaxed);
    for tier in 0..2 {
        // Its bottom, from the front edge to the back edge: `(v, y)`
        let (f, b) = if tier == 0 { ((0.42, 0.52), (0.02, 0.64)) } else { ((-0.03, 0.76), (-0.42, 0.90)) };
        for i in 0..n {
            let (x0, x1) = (-w + each * i as f64 + 0.012, -w + each * (i + 1) as f64 - 0.012);
            let at = |x: f64, t: f64, up: f64| -> P { [x, f.1 + (b.1 - f.1) * t + up * 0.95, f.0 + (b.0 - f.0) * t + up * 0.29] };
            m.face([at(x0, 0.0, 0.0), at(x1, 0.0, 0.0), at(x1, 1.0, 0.0), at(x0, 1.0, 0.0)], OAK);
            for (p, q) in [((x0, 0.0), (x1, 0.0)), ((x1, 0.0), (x1, 1.0)), ((x1, 1.0), (x0, 1.0)), ((x0, 1.0), (x0, 0.0))] {
                // Both faces and the rim of the board
                let (a, c) = (at(p.0, p.1, -0.03), at(q.0, q.1, -0.03));
                let (d, e) = (at(q.0, q.1, 0.075), at(p.0, p.1, 0.075));
                m.face([a, c, d, e], OAK);
                m.face([c, a, e, d], OAK);
            }
            let kind = (m.roll(tier * 20 + i) * 7.99) as usize;
            let mat = tone(FRUITS, kind);
            let (r, tall) = match kind { 7 => (0.082, 0.85), 6 => (0.047, 0.72), 4 => (0.040, 1.0), 3 => (0.040, 0.86), _ => (0.045, 0.94) };
            let (nx, nz) = (((x1 - x0 - 0.02) / (r * 2.0)) as usize, (0.39 / (r * 1.8)) as usize);
            let (nx, nz) = (nx.max(1), nz.max(1));
            for j in 0..nx * nz {
                let k = tier * 4000 + i * 400 + j;
                let (cx, cz) = ((j % nx) as f64, (j / nx) as f64);
                let odd = 0.35 * ((j / nx) % 2) as f64;
                let x = x0 + 0.01 + (x1 - x0 - 0.02) * (cx + 0.32 + odd + 0.10 * m.roll(k)) / (nx as f64 + 0.02);
                let t = (cz + 0.5 + 0.12 * (m.roll(k + 7) - 0.5)) / nz as f64;
                // Heaped up in the middle
                let heap = 0.035 * (1.0 - (2.0 * t - 1.0).powi(2)) * (1.0 - ((cx + 0.5) / nx as f64 * 2.0 - 1.0).powi(2)).max(0.0);
                let c = at(x.clamp(x0 + r * 0.8, x1 - r * 0.8), t, 0.030 + heap + 0.010 * m.roll(k + 3));
                m.add(ball(c, [r * 1.13, r * tall * 1.10, r * 1.13], if light { 5 } else { 7 }, 0), mat);
            }
            // The price
            let x = 0.5 * (x0 + x1);
            let (lo, hi) = (at(0.0, 0.0, 0.078), at(0.0, 0.0, 0.135));
            m.face([[x - 0.05, lo[1], lo[2] + 0.012], [x + 0.05, lo[1], lo[2] + 0.012], [x + 0.05, hi[1], hi[2] - 0.004], [x - 0.05, hi[1], hi[2] - 0.004]], WHITE);
        }
    }
}

/// The same from across the street: a few boxes.
fn from_afar(m: &mut Maker, t: Thing, w: f64) {
    let hue = (m.roll(1) * if t == Thing::Cabinet { 9.99 } else { 8.99 }) as usize + 2;
    let boxed = |m: &mut Maker, a: P, b: P, mat: f32| {
        m.face([[a[0], a[1], b[2]], [b[0], a[1], b[2]], [b[0], b[1], b[2]], [a[0], b[1], b[2]]], mat);
        m.face([[b[0], a[1], a[2]], [a[0], a[1], a[2]], [a[0], b[1], a[2]], [b[0], b[1], a[2]]], mat);
        m.face([[b[0], a[1], b[2]], [b[0], a[1], a[2]], [b[0], b[1], a[2]], [b[0], b[1], b[2]]], mat);
        m.face([[a[0], a[1], a[2]], [a[0], a[1], b[2]], [a[0], b[1], b[2]], [a[0], b[1], a[2]]], mat);
        m.face([[a[0], b[1], b[2]], [b[0], b[1], b[2]], [b[0], b[1], a[2]], [a[0], b[1], a[2]]], mat);
    };
    match t {
        Thing::Cabinet => {
            let (skin, id) = (tone(LACQUER, if m.roll(3) < 0.4 { 0 } else { hue }), (m.roll(2) * 9.99) as usize);
            boxed(m, [-0.37, 0.0, -0.34], [0.37, 0.90, 0.28], skin);
            boxed(m, [-0.37, 0.90, -0.34], [0.37, 1.78, 0.0], skin);
            for (y0, y1, id) in [(1.045, 1.44, id), (1.565, 1.755, id + 16)] {
                m.picture([[-0.30, y0, 0.01], [0.30, y0, 0.01], [0.30, y1, 0.01], [-0.30, y1, 0.01]], GAME, id);
            }
        }
        Thing::Crane => {
            let skin = tone(LACQUER, hue);
            boxed(m, [-0.44, 0.0, -0.44], [0.44, 0.80, 0.40], skin);
            boxed(m, [-0.44, 1.70, -0.44], [0.44, 1.95, 0.40], skin);
            boxed(m, [-0.42, 0.80, -0.42], [0.42, 1.70, -0.38], tone(LACQUER, 1));
            for k in 0..4 {
                let x = -0.36 + 0.18 * k as f64;
                boxed(m, [x, 0.80, -0.36], [x + 0.17, 1.06, 0.22], tone(PLUSH, 1 + (m.roll(k + 301) * 10.99) as usize));
            }
        }
        Thing::Fruit => {
            boxed(m, [-w, 0.0, -0.43], [w, 0.55, 0.40], OAK);
            boxed(m, [-w, 0.55, -0.43], [w, 0.80, -0.03], OAK);
            let n = (w * 2.0 / 0.46).round().max(1.0) as usize;
            let each = w * 2.0 / n as f64;
            for tier in 0..2 {
                let (f, b) = if tier == 0 { ((0.42, 0.57), (0.02, 0.69)) } else { ((-0.03, 0.82), (-0.42, 0.95)) };
                for i in 0..n {
                    let (x0, x1) = (-w + each * i as f64 + 0.03, -w + each * (i + 1) as f64 - 0.03);
                    let kind = (m.roll(tier * 20 + i) * 7.99) as usize;
                    m.face([[x0, f.1, f.0], [x1, f.1, f.0], [x1, b.1, b.0], [x0, b.1, b.0]], tone(FRUITS, kind));
                }
            }
        }
        Thing::Bed => {
            boxed(m, [-w, 0.0, -1.05], [w, 1.0, -0.98], OAK);
            boxed(m, [-w, 0.14, -0.98], [w, 0.50, 1.02], LINEN);
            boxed(m, [-w - 0.01, 0.34, 0.0], [w + 0.01, 0.53, 1.03], CLOTHES);
        }
        Thing::Couch => {
            boxed(m, [-0.31, 0.0, -0.70], [0.31, 0.40, 0.70], WHITE);
            boxed(m, [-0.39, 0.40, -0.98], [0.39, 0.50, 0.98], tone(LACQUER, [6, 1, 8, 11][(m.roll(1) * 3.99) as usize]));
            boxed(m, [-0.27, 0.49, -0.95], [0.27, 0.51, 0.97], WHITE);
        }
        Thing::Screen => boxed(m, [-0.015, 0.34, -0.97], [0.015, 2.05, 0.95], FOLDS),
        Thing::Television | Thing::Sculpture => {}
    }
}

/// Glass of a crane: `(across x, from, to, where)`, between its base and its head.
pub fn panes(q: &Brick) -> Option<([(bool, f64, f64, f64); 3], [f64; 2])> {
    if (q.mat - FIRST + 0.02) as i32 != Thing::Crane as i32 {
        return None;
    }
    let turn = ((q.mat - FIRST + 0.02).fract() * 10.0) as u8;
    let (x, z) = ((q.a[0] + q.b[0]) * 0.5, (q.a[2] + q.b[2]) * 0.5);
    let s = if turn < 2 { 1.0 } else { -1.0 };
    let (front, side) = if turn % 2 == 0 { (z, x) } else { (x, z) };
    let (p, r) = (front - 0.41 * s, front + 0.36 * s);
    let along = turn % 2 == 0;
    Some(([(along, side - 0.41, side + 0.41, r), (!along, p.min(r), p.max(r), side - 0.42), (!along, p.min(r), p.max(r), side + 0.42)], [q.a[1] + 0.81, q.a[1] + 1.70]))
}

/// The thing a brick stands for, if it does.
pub fn parts(q: &Brick) -> Option<Vec<Part>> {
    drawn(q, false)
}

/// As it is drawn where nobody is near.
pub fn far_parts(q: &Brick) -> Option<Vec<Part>> {
    drawn(q, true)
}

/// In a frame that stands out over it.
fn hang(q: &Brick) -> Vec<Part> {
    let told = (q.mat - ART) * 10.0;
    let (turn, set) = (told as u8, ((told.fract() - 0.2) / 0.3 + 0.5) as usize);
    let (x, z) = ((q.a[0] + q.b[0]) * 0.5, (q.a[2] + q.b[2]) * 0.5);
    let mut m = Maker { x, y: q.a[1], z, q: turn, parts: Vec::new(), seed: x * 12.9 + z * 78.2 + q.a[1] * 3.1 };
    let (dx, h, dz) = (q.b[0] - q.a[0], q.b[1] - q.a[1], q.b[2] - q.a[2]);
    let (w, t) = if turn % 2 == 0 { (dx * 0.5, dz * 0.5) } else { (dz * 0.5, dx * 0.5) };
    let edge = [0.030, 0.012, 0.045][set.min(2)];
    let wood = match (m.roll(4) * 5.0) as usize {
        _ if set == 1 => tone(LACQUER, 0),
        0 => tone(LACQUER, 0),
        1 => tone(LACQUER, 1),
        2 => tone(LACQUER, 11),
        _ => OAK,
    };
    let (o, i, deep) = ([[-w, 0.0], [w, 0.0], [w, h], [-w, h]], [[edge - w, edge], [w - edge, edge], [w - edge, h - edge], [edge - w, h - edge]], t - 0.014);
    for k in 0..4 {
        let j = (k + 1) % 4;
        let p = |c: [f64; 2], v: f64| [c[0], c[1], v];
        m.face([p(o[k], -t), p(o[j], -t), p(o[j], t), p(o[k], t)], wood);
        m.face([p(o[k], t), p(o[j], t), p(i[j], t), p(i[k], t)], wood);
        m.face([p(i[k], t), p(i[j], t), p(i[j], deep), p(i[k], deep)], wood);
    }
    let asp = w * 2.0 / h;
    let shape = if asp < 1.0 { 1 } else if asp < 1.62 { 0 } else { 2 };
    let kinds: &[usize] = [&[0, 1, 3, 4, 6, 7, 2][..], &[5, 6, 5, 2, 1], &[0, 1, 2, 4, 6, 7, 0]][set.min(2)];
    let kind = kinds[(m.roll(5) * kinds.len() as f64) as usize % kinds.len()];
    m.picture(i.map(|c| [c[0], c[1], deep]), ART, 1 + kind * 3 + shape + 30 * ((m.roll(6) * 7.99) as usize));
    m.parts
}

fn drawn(q: &Brick, far: bool) -> Option<Vec<Part>> {
    if q.mat >= ART + 0.01 && q.mat < ART + 0.5 && !crate::room_shapes::is_plain() {
        return Some(hang(q));
    }
    if q.mat < FIRST {
        return None;
    }
    let thing = *ALL.get((q.mat - FIRST + 0.02) as usize)?;
    let turn = ((q.mat - FIRST + 0.02).fract() * 10.0) as u8;
    let (x, z) = ((q.a[0] + q.b[0]) * 0.5, (q.a[2] + q.b[2]) * 0.5);
    let mut m = Maker { x, y: q.a[1], z, q: turn, parts: Vec::new(), seed: x * 12.9 + z * 78.2 + q.a[1] * 3.1 };
    let half = 0.5 * if turn % 2 == 0 { q.b[0] - q.a[0] } else { q.b[2] - q.a[2] };
    match thing {
        t if far && !matches!(t, Thing::Television | Thing::Sculpture) => from_afar(&mut m, t, half),
        Thing::Cabinet => cabinet(&mut m),
        Thing::Crane => crane(&mut m),
        Thing::Fruit => fruit(&mut m, half),
        Thing::Sculpture => sculpture(&mut m, far || is_light()),
        Thing::Bed => bed(&mut m, half),
        Thing::Couch => couch(&mut m),
        Thing::Screen => screen(&mut m),
        Thing::Television => {
            let (hw, h) = (half, q.b[1] - q.a[1]);
            let id = (m.roll(1) * 7.99) as usize;
            m.picture([[-hw, 0.0, 0.0], [hw, 0.0, 0.0], [hw, h, 0.0], [-hw, h, 0.0]], SCREEN, id);
        }
    }
    Some(m.parts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pictures_face_the_room() {
        for q in 0..4u8 {
            for set in 0..3 {
                let d = if q % 2 == 0 { [1.0, 0.7, 0.07] } else { [0.07, 0.7, 1.0] };
                let b = Brick { a: [2.0, 1.0, -3.0], b: [2.0 + d[0], 1.0 + d[1], -3.0 + d[2]], mat: art(set, q) };
                let parts = parts(&b).unwrap();
                let p = parts.iter().find(|p| p.uv.is_some()).unwrap();
                let way = [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]][q as usize];
                for (v, n) in &p.solid.verts {
                    assert!((0..3).all(|k| (n[k] - way[k]).abs() < 1e-9), "{q}: {n:?}");
                    assert!((0..3).all(|k| v[k] > b.a[k] - 1e-6 && v[k] < b.b[k] + 1e-6));
                }
            }
        }
    }

    #[test]
    fn things_keep_to_their_place_and_face_outwards() {
        for (t, d) in [(Thing::Cabinet, [0.76, 1.8, 0.72]), (Thing::Crane, [0.9, 1.95, 0.9]), (Thing::Fruit, [1.9, 1.05, 0.9]), (Thing::Television, [1.26, 0.72, 0.01]), (Thing::Sculpture, [0.6, 0.9, 0.6]), (Thing::Bed, [1.45, 1.0, 2.1]), (Thing::Bed, [0.95, 1.0, 2.1]), (Thing::Couch, [0.8, 0.6, 1.96]), (Thing::Screen, [0.30, 2.06, 1.94])] {
            for q in 0..if t == Thing::Sculpture { 40 } else { 4u8 } {
                let (o, q) = (q as f64 * 0.37, q % 4);
                let d = if q % 2 == 0 { d } else { [d[2], d[1], d[0]] };
                let b = Brick { a: [2.0 + o, 1.0, -3.0], b: [2.0 + o + d[0], 1.0 + d[1], -3.0 + d[2]], mat: code(t, q) };
                for parts in [parts(&b).unwrap(), far_parts(&b).unwrap()] {
                let (mut verts, mut tris) = (0, 0);
                for p in &parts {
                    verts += p.solid.verts.len();
                    tris += p.solid.tris.len();
                    for (v, n) in &p.solid.verts {
                        assert!((0..3).all(|k| v[k] > b.a[k] - 0.05 && v[k] < b.b[k] + 0.05), "{t:?} {q}: {v:?} outside, {}", p.mat);
                        assert!((n.iter().map(|x| x * x).sum::<f64>() - 1.0).abs() < 1e-6, "{t:?}: normal {n:?}");
                    }
                    assert!(p.mat < FIRST && p.uv.as_ref().is_none_or(|u| u.len() == p.solid.verts.len()));
                    assert!(p.solid.tris.iter().flatten().all(|i| (*i as usize) < p.solid.verts.len()));
                }
                if q == 0 {
                    println!("THING {t:?}: {} parts, {verts} corners, {tris} triangles", parts.len());
                }
                assert!(verts < 6_000);
                }
            }
        }
    }
}
