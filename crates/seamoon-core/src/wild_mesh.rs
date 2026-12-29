//! Shapes of wild plants, rocks and animals, all in metres and made of a few round pieces.
//!
//! Vertex: position, normal, colour, motion. x is right, y up, z ahead. The motion number tells `wild_vs` how the
//! vertex moves: see `Move`. Positive motion is light of its own (from 5 on only at night).

pub type Rgb = [f32; 3];
type P = [f32; 3];
pub const VERTEX_FLOATS: usize = 10;

/// How a piece moves; the numbers are read by `wildMove` in the shaders.
#[derive(Clone, Copy)]
pub(crate) enum Move {
    Still,
    /// Bends in the wind, most at this height.
    Wind(f32),
    /// Bends in the current.
    Tide(f32),
    /// Leg 1..4 swinging about a hip at this height.
    Leg(u8, f32),
    /// Wing beating about a hinge at this distance from the middle.
    Wing(f32),
    /// Body of length 1 swimming with its tail from side to side.
    Swim,
    /// The same up and down.
    Porpoise,
    /// Head lowered to graze about `(y, z)`.
    Head(f32, f32),
    /// Bell of a jellyfish.
    Pulse,
    Glow(f32),
}

#[derive(Default)]
pub struct Shapes {
    pub verts: Vec<f32>,
    pub indices: Vec<u32>,
    /// First index and number of indices of each kind.
    pub parts: Vec<(i32, i32)>,
}

pub(crate) fn add(a: P, b: P) -> P { [a[0] + b[0], a[1] + b[1], a[2] + b[2]] }
pub(crate) fn sub(a: P, b: P) -> P { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
pub(crate) fn mul(a: P, k: f32) -> P { [a[0] * k, a[1] * k, a[2] * k] }
pub(crate) fn cross(a: P, b: P) -> P { [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]] }
pub(crate) fn unit(a: P) -> P { mul(a, 1.0 / (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt().max(1e-12)) }
pub(crate) fn mix(a: Rgb, b: Rgb, t: f32) -> Rgb { [0, 1, 2].map(|k| a[k] + (b[k] - a[k]) * t.clamp(0.0, 1.0)) }
pub(crate) fn rnd(n: u32) -> f32 {
    let mut h = n.wrapping_mul(374761393) ^ 0x5bd1e995;
    h = (h ^ (h >> 13)).wrapping_mul(1274126177);
    ((h ^ (h >> 16)) & 0xffff) as f32 / 65535.0
}
const TAU: f32 = std::f32::consts::TAU;

/// Ring of a body: `z`, height of its middle, half width, half height.
type Ring = [f32; 4];

impl Shapes {
    pub(crate) fn vert(&mut self, p: P, n: P, c: Rgb, m: Move) -> u32 {
        let w = match m {
            Move::Still => 0.0,
            Move::Wind(h) => -1.0 - (p[1] / h).clamp(0.0, 1.0).powf(1.5) * 0.99,
            Move::Tide(h) => -3.0 - (p[1] / h).clamp(0.0, 1.0).powf(1.2) * 0.99,
            Move::Leg(k, hip) => -(k as f32 * 10.0 + hip.clamp(0.0, 9.9)),
            Move::Wing(x) => -50.0 - x.clamp(0.0, 9.9),
            Move::Swim => -60.0,
            Move::Porpoise => -70.0,
            Move::Pulse => -90.0,
            Move::Head(y, z) => -1000.0 - (y * 20.0).round() - (z / 4.0).clamp(0.0, 0.99),
            Move::Glow(g) => g,
        };
        self.verts.extend_from_slice(&[p[0], p[1], p[2], n[0], n[1], n[2], c[0], c[1], c[2], w]);
        (self.verts.len() / VERTEX_FLOATS - 1) as u32
    }

    /// Flat polygon, seen from both sides.
    pub(crate) fn flat(&mut self, pts: &[P], c: Rgb, m: Move) {
        let n = unit(cross(sub(pts[1], pts[0]), sub(pts[2], pts[0])));
        let base = self.vert(pts[0], n, c, m);
        for p in &pts[1..] {
            self.vert(*p, n, c, m);
        }
        for k in 1..pts.len() as u32 - 1 {
            self.indices.extend([base, base + k, base + k + 1]);
        }
    }

    /// Round tube through points of given radius, colour running from `c0` to `c1`.
    pub(crate) fn tube(&mut self, path: &[(P, f32)], n: usize, c0: Rgb, c1: Rgb, m: Move) {
        let last = path.len() - 1;
        let start = (self.verts.len() / VERTEX_FLOATS) as u32;
        for (k, (p, r)) in path.iter().enumerate() {
            let d = unit(sub(path[(k + 1).min(last)].0, path[k.max(1) - 1].0));
            let u = unit(cross(d, if d[1].abs() > 0.8 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] }));
            let v = cross(d, u);
            for i in 0..n {
                let (s, c) = (i as f32 / n as f32 * TAU).sin_cos();
                let o = add(mul(u, c), mul(v, s));
                self.vert(add(*p, mul(o, *r)), o, mix(c0, c1, k as f32 / last as f32), m);
            }
        }
        for k in 0..last as u32 {
            for i in 0..n as u32 {
                let (a, b) = (start + k * n as u32 + i, start + k * n as u32 + (i + 1) % n as u32);
                self.indices.extend([a, b, a + n as u32, b, b + n as u32, a + n as u32]);
            }
        }
        // Close the far end
        let (p, r) = path[last];
        if r > 0.004 {
            let d = unit(sub(p, path[last - 1].0));
            let tip = self.vert(add(p, mul(d, r * 0.5)), d, c1, m);
            let ring = start + (last * n) as u32;
            for i in 0..n as u32 {
                self.indices.extend([ring + i, ring + (i + 1) % n as u32, tip]);
            }
        }
    }

    /// Lumpy ball: `lo` below, `hi` on top. `rough` is the size of the lumps relative to it.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ball(&mut self, c: P, r: P, rough: f32, seed: u32, lo: Rgb, hi: Rgb, m: Move) {
        let (n, rows) = (if rough > 0.0 { 9 } else { 8 }, 5);
        let start = (self.verts.len() / VERTEX_FLOATS) as u32;
        for j in 0..=rows {
            let (sy, cy) = ((j as f32 / rows as f32 - 0.5) * std::f32::consts::PI).sin_cos();
            for i in 0..n {
                let (s, k) = ((i as f32 + 0.5 * (j % 2) as f32) / n as f32 * TAU).sin_cos();
                let o = [k * cy, sy, s * cy];
                let lump = if j == 0 || j == rows { 1.0 } else { 1.0 + (rnd(seed * 977 + (j * n + i) as u32) - 0.5) * 2.0 * rough };
                let p = [c[0] + o[0] * r[0] * lump, c[1] + o[1] * r[1] * lump, c[2] + o[2] * r[2] * lump];
                let nn = unit([o[0] / r[0].max(1e-3), o[1] / r[1].max(1e-3), o[2] / r[2].max(1e-3)]);
                self.vert(p, nn, mix(lo, hi, 0.5 + 0.5 * o[1] + (lump - 1.0)), m);
            }
        }
        let n = n as u32;
        for j in 0..rows as u32 {
            for i in 0..n {
                let (a, b) = (start + j * n + i, start + j * n + (i + 1) % n);
                self.indices.extend([a, b, a + n, b, b + n, a + n]);
            }
        }
    }

    /// Rock with flat faces.
    fn rock(&mut self, c: P, r: P, rough: f32, seed: u32, lo: Rgb, hi: Rgb) {
        let (n, rows) = (7usize, 4usize);
        let at = |i: usize, j: usize| -> P {
            let (sy, cy) = ((j as f32 / rows as f32 - 0.5) * 2.9).sin_cos();
            let (s, k) = ((i % n) as f32 / n as f32 * TAU).sin_cos();
            let q = 1.0 + (rnd(seed * 131 + (j * n + i % n) as u32) - 0.5) * 2.0 * rough;
            [c[0] + k * cy * r[0] * q, c[1] + sy * r[1] * (0.7 + 0.3 * q), c[2] + s * cy * r[2] * q]
        };
        for j in 0..rows {
            for i in 0..n {
                let col = mix(lo, hi, (j as f32 + 0.3 + rnd(seed + (j * n + i) as u32 * 7) * 0.8) / rows as f32);
                let (a, b, d, e) = (at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1));
                let mid = mul(add(add(a, b), add(d, e)), 0.25);
                for t in [[a, b, d], [a, d, e]] {
                    let mut nn = unit(cross(sub(t[1], t[0]), sub(t[2], t[0])));
                    let out = sub(mid, c);
                    if nn[0] * out[0] + nn[1] * out[1] + nn[2] * out[2] < 0.0 {
                        nn = mul(nn, -1.0);
                    }
                    let base = self.vert(t[0], nn, col, Move::Still);
                    self.vert(t[1], nn, col, Move::Still);
                    self.vert(t[2], nn, col, Move::Still);
                    self.indices.extend([base, base + 1, base + 2]);
                }
            }
        }
        let top: Vec<P> = (0..n).map(|i| at(i, rows)).collect();
        self.flat(&top, hi, Move::Still);
    }

    /// Broken rock of the Moon, a little smaller than its splats so that it throws their shadow and not one on them.
    pub(crate) fn crag(&mut self, b: &crate::splat_things::Block, n: usize, rows: usize, lo: Rgb, hi: Rgb) {
        let at = |i: usize, j: usize| -> P {
            let (sy, cy) = ((j as f32 / rows as f32 - 0.5) * 3.0).sin_cos();
            let (s, k) = ((i % n) as f32 / n as f32 * TAU).sin_cos();
            let p = |t: f32| [b.c[0] + k * cy * b.r[0] * t, b.c[1] + sy * b.r[1] * t, b.c[2] + s * cy * b.r[2] * t];
            let (mut a, mut z) = (0.2f32, 1.4f32);
            for _ in 0..9 {
                let m = (a + z) * 0.5;
                if crate::splat_things::crag(p(m), b) < 0.0 { a = m } else { z = m }
            }
            p(a * 0.94)
        };
        for j in 0..rows {
            for i in 0..n {
                let (a, b1, d, e) = (at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1));
                let mid = mul(add(add(a, b1), add(d, e)), 0.25);
                for t in [[a, b1, d], [a, d, e]] {
                    let mut nn = unit(cross(sub(t[1], t[0]), sub(t[2], t[0])));
                    let out = sub(mid, b.c);
                    if nn[0] * out[0] + nn[1] * out[1] + nn[2] * out[2] < 0.0 {
                        nn = mul(nn, -1.0);
                    }
                    let col = mul(mix(lo, hi, 0.45 + 0.55 * nn[1]), b.tone);
                    let base = self.vert(t[0], nn, col, Move::Still);
                    self.vert(t[1], nn, col, Move::Still);
                    self.vert(t[2], nn, col, Move::Still);
                    self.indices.extend([base, base + 1, base + 2]);
                }
            }
        }
        let top: Vec<P> = (0..n).map(|i| at(i, rows)).collect();
        self.flat(&top, mul(hi, b.tone), Move::Still);
    }

    /// Arching leaf from `p` towards `yaw`: rises by `rise` and hangs by `droop` at the tip.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn leaf(&mut self, p: P, yaw: f32, len: f32, w: f32, rise: f32, droop: f32, c0: Rgb, c1: Rgb, m: Move) {
        let (s, c) = yaw.sin_cos();
        let at = |t: f32| add(p, [c * len * t, rise * t * (2.0 - t) - droop * t * t, s * len * t]);
        let start = (self.verts.len() / VERTEX_FLOATS) as u32;
        for k in 0..4 {
            let t = k as f32 / 3.0;
            let q = at(t);
            let d = unit(sub(at(t + 0.05), at(t - 0.05)));
            let side = [-s, 0.0, c];
            let n = cross(side, d);
            let hw = w * 0.5 * [0.55, 1.0, 0.8, 0.06][k];
            for e in [-1.0f32, 1.0] {
                self.vert(add(q, mul(side, e * hw)), n, mix(c0, c1, t), m);
            }
        }
        for k in 0..3u32 {
            let a = start + k * 2;
            self.indices.extend([a, a + 1, a + 2, a + 1, a + 3, a + 2]);
        }
    }

    /// Body around the z axis; `paint` gets the ring, the side and how far it faces up.
    fn body(&mut self, rings: &[Ring], n: usize, m: Move, paint: impl Fn(usize, usize, f32) -> Rgb) {
        let at = |k: usize, i: usize| -> (P, P) {
            let [z, y, rx, ry] = rings[k];
            let (s, c) = ((i as f32 + 0.5) / n as f32 * TAU).sin_cos();
            let (a, b) = (rings[k.max(1) - 1], rings[(k + 1).min(rings.len() - 1)]);
            let taper = -((b[2] + b[3]) - (a[2] + a[3])) * 0.5 / (b[0] - a[0]).abs().max(1e-3) * (b[0] - a[0]).signum();
            ([c * rx, y + s * ry, z], unit([c * ry.max(1e-4), s * rx.max(1e-4), taper * rx.max(ry)]))
        };
        for k in 0..rings.len() - 1 {
            for i in 0..n {
                let up = ((i as f32 + 1.0) / n as f32 * TAU).sin();
                let c = paint(k, i, up);
                let v = [(k, i), (k, i + 1), (k + 1, i + 1), (k + 1, i)].map(|(a, b)| {
                    let (p, nn) = at(a, b % n);
                    self.vert(p, nn, c, m)
                });
                self.indices.extend([v[0], v[1], v[2], v[0], v[2], v[3]]);
            }
        }
    }

    fn eyes(&mut self, x: f32, y: f32, z: f32, r: f32, m: Move) {
        for s in [-1.0, 1.0] {
            let k = [s * x, y, z];
            let c = [0.012, 0.012, 0.014];
            self.flat(&[add(k, [0.0, -r, -r]), add(k, [0.0, r, -r]), add(k, [0.0, r, r]), add(k, [0.0, -r, r])], c, m);
        }
    }

    pub(crate) fn part(&mut self, f: impl FnOnce(&mut Self)) {
        let first = self.indices.len();
        f(self);
        self.parts.push((first as i32, (self.indices.len() - first) as i32));
    }
}

// ---------------------------------------------------------------------------------------------------- plants, rocks

macro_rules! kinds {
    ($(#[$d:meta])* $name:ident { $($k:ident),* $(,)? }) => {
        $(#[$d])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        #[repr(u8)]
        pub enum $name { $($k),* }
        impl $name { pub const ALL: &'static [$name] = &[$($name::$k),*]; }
    };
}

kinds!(
    /// What grows or lies around, of unit height unless told otherwise.
    Flora {
        Fern, GoldGrass, Reed, Cattail, Lotus, BarrelCactus, PricklyPear, Agave, Tumbleweed, Bush, Flowers, Mushrooms,
        Log, Stump, CottonGrass, AlpineFlower, Heather, Banana, Driftwood, Shell, BeachGrass, Skull, Pebbles,
        Saguaro, Boulder, Hoodoo, Arch, TermiteMound, Basalt, Steam, IceBlock, SeaStack, Iceberg, DeadTree, Crystal,
        BrainCoral, StagCoral, TableCoral, FanCoral, TubeSponge, Anemone, GiantClam, Urchin, Starfish, SeaGrass,
        SoftCoral, SeaRock, GlowCoral, TubeWorms, SeaPen, GardenEels, Bommie, Kelp, Smoker, Wreck, WhaleBones, Skerry, Litter, Wrack,
        MoonRock, MoonSlab, MoonRubble, MoonStones, Shingle, IceTable, IcePeak,
    }
);

const GREEN: Rgb = [0.085, 0.235, 0.045];
const LIGHT: Rgb = [0.210, 0.390, 0.080];
const STRAW: Rgb = [0.560, 0.430, 0.170];
const BARK: Rgb = [0.150, 0.105, 0.070];
const ROCK: Rgb = [0.230, 0.215, 0.200];
const ROCK_HI: Rgb = [0.420, 0.400, 0.370];
const RED_ROCK: Rgb = [0.400, 0.170, 0.090];
const RED_HI: Rgb = [0.690, 0.400, 0.240];
const WHITE: Rgb = [0.880, 0.880, 0.860];
const BLACK: Rgb = [0.030, 0.030, 0.034];

pub fn flora() -> Shapes {
    let mut s = Shapes::default();
    for k in Flora::ALL {
        s.part(|s| plant(s, *k));
    }
    s
}

pub(crate) fn plant(s: &mut Shapes, k: Flora) {
    use Flora::*;
    let ring = |n: usize, i: usize| (i as f32 / n as f32 * TAU) + 0.7 * rnd(i as u32 + 5);
    match k {
        Fern => {
            for i in 0..11 {
                let far = 0.55 + 0.45 * rnd(i as u32);
                s.leaf([0.0; 3], ring(11, i), far, 0.24, 0.95, 0.70, GREEN, LIGHT, Move::Wind(1.0));
            }
        }
        GoldGrass | BeachGrass | SeaGrass => {
            let (c0, c1, n) = match k {
                GoldGrass => ([0.30, 0.25, 0.08], [0.66, 0.50, 0.22], 13),
                BeachGrass => ([0.16, 0.24, 0.09], [0.46, 0.50, 0.24], 11),
                _ => ([0.04, 0.15, 0.04], [0.13, 0.36, 0.09], 14),
            };
            let m = if k == SeaGrass { Move::Tide(1.0) } else { Move::Wind(1.0) };
            for i in 0..n {
                let (a, r) = (ring(n, i), 0.26 * rnd(i as u32 + 31));
                s.leaf([a.cos() * r, 0.0, a.sin() * r], a, 0.12 + 0.34 * rnd(i as u32), 0.045, 0.75 + 0.35 * rnd(i as u32 + 3), 0.12, c0, c1, m);
            }
        }
        Reed | Cattail => {
            for i in 0..9 {
                let (a, r) = (ring(9, i), 0.05 + 0.24 * rnd(i as u32 + 9));
                let (p, h) = ([a.cos() * r, 0.0, a.sin() * r], 0.7 + 0.3 * rnd(i as u32));
                let tip = add(p, [a.cos() * 0.06, h, a.sin() * 0.06]);
                s.tube(&[(p, 0.010), (tip, 0.005)], 3, GREEN, [0.32, 0.34, 0.12], Move::Wind(1.0));
                if k == Cattail && i % 2 == 0 {
                    s.tube(&[(add(tip, [0.0, -0.13, 0.0]), 0.018), (add(tip, [0.0, -0.01, 0.0]), 0.018)], 5, [0.16, 0.08, 0.04], [0.20, 0.10, 0.05], Move::Wind(1.0));
                } else if k == Reed {
                    s.leaf(add(tip, [0.0, -0.06, 0.0]), a + 0.6, 0.16, 0.05, 0.14, 0.13, [0.50, 0.42, 0.28], [0.66, 0.58, 0.42], Move::Wind(1.0));
                }
                s.leaf([p[0], 0.05, p[2]], a + 1.7, 0.24, 0.035, 0.60 * h, 0.10, GREEN, LIGHT, Move::Wind(1.0));
            }
        }
        // Lies on the water; one unit across
        Lotus => {
            for i in 0..5 {
                let (a, r) = (ring(5, i), 0.15 + 0.38 * rnd(i as u32 + 2));
                let (cx, cz, q) = (a.cos() * r, a.sin() * r, 0.13 + 0.09 * rnd(i as u32));
                let pts: Vec<P> = (0..9).map(|j| { let t = a + 0.25 + j as f32 / 8.0 * (TAU - 0.5); [cx + t.cos() * q, 0.012 + 0.004 * i as f32, cz + t.sin() * q] }).collect();
                let mut fan = vec![[cx, 0.010 + 0.004 * i as f32, cz]];
                fan.extend(pts);
                s.flat(&fan, mix([0.07, 0.24, 0.07], [0.17, 0.36, 0.10], rnd(i as u32 + 8)), Move::Still);
            }
            for i in 0..9 {
                let a = i as f32 / 9.0 * TAU;
                s.leaf([0.05, 0.02, 0.02], a, 0.09, 0.05, 0.05 + 0.05 * (i % 2) as f32, 0.01, [0.82, 0.36, 0.52], [0.95, 0.74, 0.82], Move::Still);
            }
            s.ball([0.05, 0.05, 0.02], [0.02, 0.02, 0.02], 0.0, 1, [0.8, 0.6, 0.1], [0.9, 0.7, 0.2], Move::Still);
        }
        BarrelCactus => {
            for i in 0..12 {
                let a = i as f32 / 12.0 * TAU;
                let (c, z) = (a.cos(), a.sin());
                let rib = |r: f32, y: f32, w: f32| ([c * r, y, z * r], w);
                s.tube(&[rib(0.26, 0.0, 0.08), rib(0.40, 0.35, 0.11), rib(0.36, 0.75, 0.10), rib(0.12, 0.98, 0.05)], 4, [0.10, 0.20, 0.07], [0.24, 0.36, 0.13], Move::Still);
            }
            for i in 0..6 {
                s.leaf([0.0, 0.98, 0.0], i as f32, 0.14, 0.08, 0.12, 0.0, [0.8, 0.3, 0.1], [0.95, 0.6, 0.1], Move::Still);
            }
        }
        PricklyPear => {
            for (i, (p, r, yaw)) in [([0.0, 0.24, 0.0], 0.25, 0.2f32), ([0.20, 0.58, 0.05], 0.20, 0.7), ([-0.21, 0.56, -0.04], 0.21, -0.4), ([0.30, 0.86, 0.12], 0.15, 1.0), ([-0.10, 0.86, 0.02], 0.16, 0.1), ([-0.40, 0.80, -0.05], 0.14, -0.8)].iter().enumerate() {
                let t = yaw.cos().abs() * 0.85 + 0.15;
                s.ball(*p, [r * t, *r, r * (1.15 - t)], 0.0, i as u32, [0.12, 0.25, 0.09], [0.26, 0.42, 0.16], Move::Still);
                if i > 2 {
                    s.ball(add(*p, [0.0, *r, 0.0]), [0.035, 0.05, 0.035], 0.0, 1, [0.55, 0.05, 0.16], [0.80, 0.16, 0.24], Move::Still);
                }
            }
        }
        Agave => {
            for i in 0..22 {
                let t = (i % 11) as f32 / 11.0;
                let inner = i >= 11;
                s.leaf([0.0; 3], t * TAU + if inner { 0.3 } else { 0.0 }, if inner { 0.42 } else { 0.72 }, 0.15, if inner { 0.95 } else { 0.55 }, 0.05, [0.12, 0.23, 0.17], [0.34, 0.45, 0.33], Move::Still);
            }
        }
        Tumbleweed => {
            for i in 0..16 {
                let (a, b) = (rnd(i) * TAU, rnd(i + 50) * 2.4 - 1.2);
                let p = |t: f32| [0.48 * (a + t).cos() * (b + t * 0.4).cos(), 0.5 + 0.48 * (b + t * 0.4).sin(), 0.48 * (a + t).sin() * (b + t * 0.4).cos()];
                s.tube(&[(p(0.0), 0.012), (p(0.7), 0.012), (p(1.4), 0.010), (p(2.1), 0.007)], 3, [0.34, 0.24, 0.12], [0.52, 0.40, 0.22], Move::Still);
            }
        }
        Bush => {
            for (i, (p, r)) in [([0.0, 0.42, 0.0], 0.44), ([0.36, 0.32, 0.12], 0.32), ([-0.32, 0.34, 0.18], 0.33), ([0.05, 0.30, -0.36], 0.32), ([0.02, 0.72, 0.05], 0.28)].iter().enumerate() {
                s.ball(*p, [*r, r * 0.92, *r], 0.16, i as u32, [0.045, 0.125, 0.030], [0.190, 0.340, 0.085], Move::Wind(1.4));
            }
        }
        Flowers | AlpineFlower | Heather => {
            for i in 0..12 {
                let (a, r) = (i as f32 * 2.4, 0.62 * ((i as f32 + 0.4) / 12.0).sqrt());
                let h = 0.55 + 0.45 * rnd(i as u32);
                let (p, q) = ([a.cos() * r, 0.0, a.sin() * r], [a.cos() * r * 1.08, h, a.sin() * r * 1.08]);
                s.tube(&[(p, 0.014), (q, 0.009)], 3, GREEN, LIGHT, Move::Wind(1.0));
                s.leaf(p, a + 2.0, 0.22, 0.09, 0.22, 0.05, GREEN, LIGHT, Move::Wind(1.0));
                if k == Heather {
                    for j in 0..3 {
                        s.ball(add(q, [0.0, -0.10 * j as f32, 0.0]), [0.05, 0.05, 0.05], 0.0, 1, [0.32, 0.10, 0.32], [0.62, 0.30, 0.60], Move::Wind(1.0));
                    }
                    continue;
                }
                // Petals keep white; the instance gives the colour
                let col = if k == AlpineFlower { WHITE } else { [0.90, 0.86, 0.80] };
                for j in 0..5 {
                    s.leaf(q, j as f32 * TAU / 5.0, 0.11, 0.09, 0.04, 0.03, mul(col, 0.8), col, Move::Wind(1.0));
                }
                s.ball(add(q, [0.0, 0.02, 0.0]), [0.028; 3], 0.0, 1, [0.8, 0.5, 0.06], [0.95, 0.72, 0.12], Move::Wind(1.0));
            }
        }
        Mushrooms => {
            for (i, (x, z, h)) in [(0.0f32, 0.0f32, 0.9f32), (0.32, 0.12, 0.55), (-0.24, 0.26, 0.62), (0.08, -0.34, 0.45), (-0.34, -0.16, 0.36)].iter().enumerate() {
                s.tube(&[([*x, 0.0, *z], 0.09 * h), ([*x, h * 0.75, *z], 0.065 * h)], 6, [0.72, 0.66, 0.55], [0.85, 0.80, 0.70], Move::Still);
                s.ball([*x, h * 0.78, *z], [0.30 * h, 0.22 * h, 0.30 * h], 0.0, i as u32, [0.80, 0.74, 0.64], [0.62, 0.10, 0.05], Move::Still);
                for j in 0..5 {
                    let a = j as f32 * 1.3 + i as f32;
                    s.ball([x + a.cos() * 0.17 * h, h * 0.94, z + a.sin() * 0.17 * h], [0.03 * h, 0.015 * h, 0.03 * h], 0.0, 1, WHITE, WHITE, Move::Still);
                }
            }
        }
        // Lies along z, one unit long
        Log | Driftwood => {
            let (c0, c1) = if k == Log { (BARK, [0.23, 0.17, 0.11]) } else { ([0.42, 0.38, 0.33], [0.60, 0.56, 0.50]) };
            s.tube(&[([0.0, 0.07, -0.5], 0.095), ([0.02, 0.08, 0.0], 0.085), ([-0.02, 0.09, 0.5], 0.060)], 7, c0, c1, Move::Still);
            s.tube(&[([0.02, 0.10, 0.1], 0.035), ([0.18, 0.22, 0.24], 0.012)], 4, c0, c1, Move::Still);
            s.tube(&[([0.0, 0.10, -0.2], 0.030), ([-0.16, 0.20, -0.30], 0.010)], 4, c0, c1, Move::Still);
            if k == Log {
                for i in 0..4 {
                    s.ball([0.03 * (i % 2) as f32, 0.145, -0.38 + i as f32 * 0.22], [0.075, 0.03, 0.11], 0.2, i, [0.07, 0.16, 0.03], [0.16, 0.30, 0.06], Move::Still);
                }
            }
        }
        Stump => {
            s.tube(&[([0.0, 0.0, 0.0], 0.62), ([0.0, 0.25, 0.0], 0.44), ([0.0, 0.9, 0.0], 0.40)], 9, BARK, [0.22, 0.16, 0.10], Move::Still);
            s.ball([0.0, 0.93, 0.0], [0.36, 0.03, 0.36], 0.0, 1, [0.44, 0.31, 0.18], [0.52, 0.38, 0.23], Move::Still);
        }
        CottonGrass => {
            for i in 0..10 {
                let (a, r) = (i as f32 * 2.4, 0.10 * (i as f32).sqrt());
                let p = [a.cos() * r, 0.0, a.sin() * r];
                let q = [p[0] * 1.3, 0.7 + 0.3 * rnd(i), p[2] * 1.3];
                s.tube(&[(p, 0.010), (q, 0.006)], 3, [0.18, 0.22, 0.08], [0.36, 0.34, 0.16], Move::Wind(1.0));
                s.ball(q, [0.05, 0.065, 0.05], 0.2, i, [0.74, 0.74, 0.70], [0.95, 0.95, 0.92], Move::Wind(1.0));
            }
        }
        Banana => {
            s.tube(&[([0.0; 3], 0.060), ([0.01, 0.55, 0.0], 0.042)], 6, [0.24, 0.27, 0.10], [0.20, 0.34, 0.09], Move::Still);
            for i in 0..8 {
                s.leaf([0.01, 0.52, 0.0], ring(8, i), 0.50 + 0.12 * rnd(i as u32), 0.17, 0.52, 0.34, [0.07, 0.24, 0.04], [0.20, 0.42, 0.08], Move::Wind(1.2));
            }
        }
        Shell => {
            for i in 0..9 {
                let a = (i as f32 - 4.0) * 0.30;
                s.tube(&[([0.0, 0.05, -0.4], 0.02), ([a.sin() * 0.30, 0.20, -0.4 + a.cos() * 0.45], 0.075), ([a.sin() * 0.50, 0.08, -0.4 + a.cos() * 0.85], 0.080)], 4, [0.88, 0.72, 0.62], [0.95, 0.88, 0.80], Move::Still);
            }
        }
        Skull => {
            s.body(&[[0.50, 0.12, 0.05, 0.05], [0.30, 0.17, 0.10, 0.09], [0.05, 0.26, 0.17, 0.15], [-0.18, 0.30, 0.15, 0.14], [-0.28, 0.28, 0.05, 0.05]], 8, Move::Still, |_, _, _| [0.80, 0.76, 0.66]);
            s.eyes(0.165, 0.28, 0.0, 0.05, Move::Still);
            for e in [-1.0, 1.0] {
                s.tube(&[([e * 0.12, 0.36, -0.12], 0.045), ([e * 0.42, 0.44, -0.14], 0.035), ([e * 0.60, 0.72, -0.05], 0.008)], 5, [0.50, 0.44, 0.34], [0.26, 0.22, 0.17], Move::Still);
            }
        }
        Pebbles => {
            for i in 0..7u32 {
                let (a, r) = (i as f32 * 2.4, 0.42 * (i as f32 / 7.0).sqrt());
                let q = 0.10 + 0.16 * rnd(i + 3);
                s.rock([a.cos() * r, q * 0.4, a.sin() * r], [q * 1.2, q, q * 1.1], 0.24, i + 1, ROCK, ROCK_HI);
            }
        }
        // A bed of stones that the water has rolled, one unit across
        Shingle => {
            for (i, b) in crate::splat_things::shingle(0).iter().filter(|b| b.r[0] > 0.036).enumerate() {
                let t = b.tone;
                s.rock(b.c, b.r, 0.10, i as u32 + 1, ROCK.map(|v| v * t), ROCK_HI.map(|v| v * t));
            }
        }
        Saguaro => {
            let (c0, c1) = ([0.10, 0.20, 0.08], [0.20, 0.33, 0.13]);
            s.tube(&[([0.0; 3], 0.048), ([0.0, 0.3, 0.0], 0.058), ([0.0, 0.85, 0.0], 0.055), ([0.0, 0.98, 0.0], 0.032)], 9, c0, c1, Move::Still);
            for (x, z, y, t) in [(1.0f32, 0.2f32, 0.40f32, 0.80f32), (-0.9, -0.3, 0.50, 0.90), (0.2, -1.0, 0.34, 0.60)] {
                let p = |r: f32, h: f32| [x * r, h, z * r];
                s.tube(&[(p(0.03, y), 0.034), (p(0.13, y + 0.02), 0.038), (p(0.18, y + 0.10), 0.040), (p(0.18, t - 0.04), 0.038), (p(0.18, t), 0.022)], 7, c0, c1, Move::Still);
            }
        }
        MoonRock | MoonSlab | MoonRubble | MoonStones => {
            for b in crate::splat_things::moon_blocks(k, 0) {
                let (n, rows) = if b.r[0] > 0.3 { (12, 8) } else if b.r[0] > 0.12 { (8, 5) } else { (6, 3) };
                s.crag(&b, n, rows, [0.27, 0.265, 0.255], [0.47, 0.46, 0.44]);
            }
        }
        Boulder => {
            s.rock([0.0, 0.36, 0.0], [0.62, 0.62, 0.54], 0.18, 3, ROCK, ROCK_HI);
            s.rock([0.55, 0.12, 0.30], [0.28, 0.24, 0.26], 0.2, 7, ROCK, ROCK_HI);
            s.rock([-0.5, 0.08, -0.36], [0.22, 0.18, 0.24], 0.2, 9, ROCK, ROCK_HI);
        }
        Hoodoo => {
            for (i, (y, r, h)) in [(0.08f32, 0.24f32, 0.16f32), (0.24, 0.17, 0.12), (0.38, 0.13, 0.11), (0.52, 0.11, 0.11), (0.66, 0.13, 0.09), (0.78, 0.10, 0.07), (0.91, 0.21, 0.10)].iter().enumerate() {
                let t = i % 2;
                s.rock([0.012 * i as f32, *y, 0.0], [*r, *h, r * 0.9], 0.12, i as u32 + 11, if t == 0 { RED_ROCK } else { [0.55, 0.33, 0.20] }, if t == 0 { RED_HI } else { [0.80, 0.60, 0.42] });
            }
        }
        // One unit high, 1.7 wide, along x
        Arch => {
            for i in 0..11 {
                let a = i as f32 / 10.0 * std::f32::consts::PI;
                let q = 0.17 + 0.10 * (a.cos().abs()).powi(2);
                s.rock([a.cos() * 0.68, a.sin() * 0.82 + 0.02, 0.03 * (i % 3) as f32], [q * 1.05, q, q * 0.95], 0.14, i + 21, RED_ROCK, RED_HI);
            }
        }
        // Fallen leaves and twigs, or weed the sea has thrown up; flat, one unit across
        Litter | Wrack => {
            let (c0, c1) = if k == Litter { ([0.20, 0.115, 0.045], [0.40, 0.25, 0.10]) } else { ([0.050, 0.050, 0.022], [0.130, 0.105, 0.040]) };
            for i in 0..12u32 {
                let (a, r) = (i as f32 * 2.4, 0.44 * (i as f32 / 12.0).sqrt());
                s.leaf([a.cos() * r, 0.01, a.sin() * r], a * 3.1, 0.13, 0.07, 0.03, 0.03, c0, c1, Move::Still);
            }
        }
        TermiteMound => {
            for i in 0..5 {
                let (a, r) = (i as f32 * 1.26, if i == 0 { 0.0 } else { 0.18 });
                let h = if i == 0 { 1.0 } else { 0.45 + 0.35 * rnd(i) };
                let p = [a.cos() * r, 0.0, a.sin() * r];
                s.tube(&[(p, 0.24), (add(p, [0.0, h * 0.4, 0.0]), 0.17), (add(p, [0.02, h * 0.8, 0.0]), 0.09), (add(p, [0.03, h, 0.01]), 0.02)], 7, [0.42, 0.22, 0.12], [0.58, 0.34, 0.20], Move::Still);
            }
        }
        // Six-sided columns
        Basalt => {
            for j in -3i32..=3 {
                for i in -3i32..=3 {
                    let (x, z) = (i as f32 * 0.21 + (j & 1) as f32 * 0.105, j as f32 * 0.182);
                    let r = (x * x + z * z).sqrt();
                    if r > 0.62 {
                        continue;
                    }
                    let h = (1.0 - r * 1.1) * (0.8 + 0.4 * rnd((i * 7 + j * 31 + 200) as u32));
                    let hex: Vec<P> = (0..6).map(|q| { let a = (q as f32 + 0.5) * TAU / 6.0; [x + a.cos() * 0.117, h, z + a.sin() * 0.117] }).collect();
                    let c = mix([0.055, 0.055, 0.062], [0.120, 0.115, 0.115], rnd((i * 3 + j * 17 + 90) as u32));
                    s.flat(&hex, mul(c, 1.5), Move::Still);
                    for q in 0..6 {
                        let (a, b) = (hex[q], hex[(q + 1) % 6]);
                        if r > 0.18 || h > 0.8 {
                            s.flat(&[a, b, [b[0], -0.15, b[2]], [a[0], -0.15, a[2]]], c, Move::Still);
                        }
                    }
                }
            }
        }
        // Vent with a pool; the steam itself is made of `Glow`-less soft balls that sway
        Steam => {
            s.tube(&[([0.0; 3], 0.30), ([0.0, 0.05, 0.0], 0.20), ([0.0, 0.09, 0.0], 0.10)], 9, [0.60, 0.52, 0.22], [0.80, 0.76, 0.62], Move::Still);
            s.ball([0.0, 0.015, 0.0], [0.44, 0.02, 0.40], 0.1, 2, [0.10, 0.40, 0.46], [0.16, 0.62, 0.62], Move::Still);
            for i in 0..5 {
                s.rock([(i as f32 * 1.3).cos() * 0.45, 0.02, (i as f32 * 1.3).sin() * 0.42], [0.09, 0.05, 0.08], 0.2, i + 40, [0.62, 0.44, 0.10], [0.80, 0.66, 0.24]);
            }
        }
        IceTable | IcePeak => crate::wild_fine::berg(s, k, (30, 14)),
        IceBlock | Iceberg => {
            let (lo, hi) = ([0.30, 0.58, 0.72], [0.88, 0.93, 0.96]);
            s.rock([0.0, 0.18, 0.0], [0.62, 0.62, 0.50], 0.22, 5, lo, hi);
            s.rock([0.34, 0.05, 0.22], [0.40, 0.42, 0.36], 0.24, 15, lo, hi);
            s.rock([-0.38, 0.0, -0.16], [0.36, 0.36, 0.38], 0.24, 25, lo, hi);
            if k == Iceberg {
                s.rock([0.05, -0.5, 0.0], [0.95, 0.70, 0.80], 0.18, 35, [0.05, 0.22, 0.34], [0.22, 0.50, 0.62]);
            }
        }
        SeaStack => {
            for (i, (y, r, h)) in [(-0.25f32, 0.34f32, 0.30f32), (0.12, 0.25, 0.24), (0.42, 0.20, 0.22), (0.70, 0.17, 0.20), (0.90, 0.13, 0.09)].iter().enumerate() {
                let green = i == 4;
                s.rock([0.03 * i as f32, *y, 0.02], [*r, *h, r * 0.85], 0.16, i as u32 + 51, if green { [0.12, 0.22, 0.06] } else { [0.17, 0.15, 0.14] }, if green { [0.26, 0.40, 0.12] } else { [0.42, 0.37, 0.32] });
            }
        }
        DeadTree => {
            let (c0, c1) = ([0.26, 0.22, 0.18], [0.44, 0.39, 0.33]);
            s.tube(&[([0.0; 3], 0.060), ([0.03, 0.30, 0.01], 0.042), ([0.0, 0.62, 0.03], 0.026), ([0.07, 0.98, 0.0], 0.006)], 6, c0, c1, Move::Still);
            for i in 0..6 {
                let (a, y) = (i as f32 * 2.2, 0.32 + 0.10 * i as f32);
                let (c, z, l) = (a.cos(), a.sin(), 0.36 - 0.035 * i as f32);
                s.tube(&[([0.01, y, 0.02], 0.020), ([c * l * 0.6, y + 0.10, z * l * 0.6], 0.012), ([c * l, y + 0.24, z * l * 0.9], 0.004)], 4, c0, c1, Move::Still);
            }
        }
        Crystal => {
            for i in 0..6 {
                let (a, h) = (i as f32 * 1.1, 0.4 + 0.6 * rnd(i + 60));
                let d = [a.cos() * 0.35, 1.0, a.sin() * 0.35];
                s.tube(&[(mul(d, -0.05), 0.10 * h), (mul(d, h * 0.8), 0.09 * h), (mul(d, h), 0.004)], 6, [0.70, 0.66, 0.62], [0.95, 0.93, 0.90], Move::Still);
            }
        }
        BrainCoral => {
            s.ball([0.0, 0.30, 0.0], [0.72, 0.66, 0.68], 0.05, 4, [0.30, 0.17, 0.16], [0.86, 0.66, 0.44], Move::Still);
            for i in 0..11 {
                let a = i as f32 / 11.0 * TAU;
                let p = |t: f32, w: f32| { let b = 1.5 - t * 1.4; ([(a + w).cos() * b.cos() * 0.75, 0.30 + b.sin() * 0.69, (a + w).sin() * b.cos() * 0.71], 0.028) };
                s.tube(&[p(0.1, 0.0), p(0.4, 0.25), p(0.7, -0.05), p(1.0, 0.2)], 3, [0.60, 0.34, 0.26], [0.46, 0.24, 0.20], Move::Still);
            }
        }
        StagCoral => {
            for i in 0..11 {
                let (a, r) = (i as f32 * 2.4, 0.18 + 0.36 * rnd(i + 3));
                let (c, z) = (a.cos(), a.sin());
                let (k1, tip) = ([c * r * 0.6, 0.36, z * r * 0.6], [c * r * 1.4, 0.70 + 0.30 * rnd(i), z * r * 1.4]);
                s.tube(&[([c * 0.05, 0.0, z * 0.05], 0.055), (k1, 0.045), (tip, 0.022)], 5, [0.55, 0.36, 0.30], [0.95, 0.80, 0.74], Move::Still);
                s.tube(&[(k1, 0.035), (add(k1, [z * 0.20, 0.26, -c * 0.20]), 0.018)], 4, [0.60, 0.42, 0.36], [0.95, 0.82, 0.76], Move::Still);
            }
        }
        TableCoral => {
            s.tube(&[([0.0; 3], 0.16), ([0.0, 0.55, 0.0], 0.10), ([0.0, 0.80, 0.0], 0.24)], 7, [0.36, 0.26, 0.22], [0.50, 0.38, 0.30], Move::Still);
            s.ball([0.0, 0.84, 0.0], [1.0, 0.09, 0.90], 0.09, 6, [0.30, 0.22, 0.18], [0.72, 0.62, 0.44], Move::Still);
            s.ball([0.24, 0.58, 0.18], [0.62, 0.06, 0.60], 0.10, 8, [0.28, 0.20, 0.17], [0.66, 0.55, 0.38], Move::Still);
        }
        FanCoral => {
            for i in 0..9 {
                let a = (i as f32 - 4.0) * 0.24;
                let (x, y) = (a.sin(), a.cos());
                s.tube(&[([0.0; 3], 0.030), ([x * 0.42, y * 0.48, 0.02], 0.020), ([x * 0.86, y * 0.95, 0.0], 0.007)], 4, [0.55, 0.30, 0.45], [0.92, 0.60, 0.74], Move::Tide(1.3));
            }
            for r in [0.40f32, 0.58, 0.76, 0.92] {
                let pts: Vec<(P, f32)> = (0..8).map(|i| { let a = (i as f32 / 7.0 - 0.5) * 1.95; ([a.sin() * r * 0.9, a.cos() * r, 0.0], 0.010) }).collect();
                s.tube(&pts, 3, [0.80, 0.45, 0.62], [0.80, 0.45, 0.62], Move::Tide(1.3));
            }
        }
        TubeSponge => {
            for i in 0..7 {
                let (a, r) = (i as f32 * 2.4, 0.11 * (i as f32).sqrt());
                let h = 0.45 + 0.55 * rnd(i + 70);
                let p = [a.cos() * r, 0.0, a.sin() * r];
                let q = [p[0] * 1.5, h, p[2] * 1.5];
                s.tube(&[(p, 0.07), (add(mul(add(p, q), 0.5), [0.01, 0.0, 0.0]), 0.095), (q, 0.085)], 7, [0.50, 0.34, 0.10], [0.92, 0.72, 0.26], Move::Still);
                s.ball(add(q, [0.0, 0.045, 0.0]), [0.055, 0.012, 0.055], 0.0, 1, BLACK, [0.10, 0.06, 0.03], Move::Still);
            }
        }
        Anemone => {
            s.tube(&[([0.0; 3], 0.34), ([0.0, 0.35, 0.0], 0.26)], 9, [0.45, 0.20, 0.24], [0.62, 0.34, 0.36], Move::Still);
            for i in 0..30 {
                let (a, r) = (i as f32 * 2.4, 0.26 * ((i as f32 + 0.5) / 30.0).sqrt());
                let (c, z) = (a.cos(), a.sin());
                s.tube(&[([c * r, 0.36, z * r], 0.035), ([c * r * 1.8, 0.70, z * r * 1.8], 0.030), ([c * r * 2.5, 0.92 - r * 0.5, z * r * 2.5], 0.028)], 4, [0.66, 0.44, 0.38], [0.95, 0.86, 0.66], Move::Tide(0.8));
            }
        }
        GiantClam => {
            for e in [-1.0f32, 1.0] {
                for i in 0..5 {
                    let x = (i as f32 - 2.0) * 0.36;
                    s.ball([x, 0.36, e * 0.22], [0.24, 0.40 - 0.05 * (i as f32 - 2.0).abs(), 0.20], 0.0, i, [0.40, 0.37, 0.32], [0.76, 0.72, 0.64], Move::Still);
                }
            }
            for i in 0..5 {
                let x = (i as f32 - 2.0) * 0.33;
                s.ball([x, 0.66, 0.0], [0.22, 0.07, 0.19], 0.12, i + 5, [0.04, 0.22, 0.50], [0.12, 0.50, 0.72], Move::Still);
            }
        }
        Urchin => {
            s.ball([0.0, 0.35, 0.0], [0.30; 3], 0.0, 1, BLACK, [0.09, 0.03, 0.10], Move::Still);
            for i in 0..34 {
                let (y, a) = (1.0 - i as f32 / 34.0 * 1.5, i as f32 * 2.4);
                let r = (1.0 - y * y).max(0.0).sqrt();
                let d = [a.cos() * r, y, a.sin() * r];
                s.tube(&[(add([0.0, 0.35, 0.0], mul(d, 0.25)), 0.022), (add([0.0, 0.35, 0.0], mul(d, 0.72)), 0.003)], 3, [0.10, 0.04, 0.12], [0.24, 0.10, 0.26], Move::Still);
            }
        }
        Starfish => {
            for i in 0..5 {
                let a = i as f32 / 5.0 * TAU;
                s.tube(&[([0.0, 0.09, 0.0], 0.15), ([a.cos() * 0.45, 0.06, a.sin() * 0.45], 0.10), ([a.cos(), 0.02, a.sin()], 0.025)], 5, [0.86, 0.36, 0.14], [0.95, 0.56, 0.28], Move::Still);
            }
        }
        SoftCoral => {
            for i in 0..6 {
                let a = i as f32 * 1.05;
                let (c, z, h) = (a.cos(), a.sin(), 0.6 + 0.4 * rnd(i + 80));
                let tip = [c * 0.30, h, z * 0.30];
                s.tube(&[([0.0; 3], 0.07), ([c * 0.14, h * 0.5, z * 0.14], 0.05), (tip, 0.03)], 5, [0.75, 0.62, 0.66], [0.90, 0.70, 0.76], Move::Tide(1.1));
                for j in 0..4 {
                    let b = j as f32 * 1.6;
                    s.ball(add(tip, [b.cos() * 0.08, 0.05 - 0.07 * j as f32, b.sin() * 0.08]), [0.07; 3], 0.2, i * 5 + j, [0.70, 0.24, 0.40], [0.96, 0.56, 0.70], Move::Tide(1.1));
                }
            }
        }
        SeaRock => {
            s.rock([0.0, 0.25, 0.0], [0.70, 0.60, 0.60], 0.2, 61, [0.12, 0.11, 0.12], [0.36, 0.32, 0.30]);
            for i in 0..4 {
                s.ball([(i as f32 * 1.7).cos() * 0.42, 0.52, (i as f32 * 1.7).sin() * 0.36], [0.15, 0.09, 0.14], 0.2, i, [0.40, 0.14, 0.18], [0.70, 0.36, 0.32], Move::Still);
            }
        }
        GlowCoral => {
            for i in 0..8 {
                let (a, h) = (i as f32 * 0.8, 0.5 + 0.5 * rnd(i + 90));
                let (c, z) = (a.cos(), a.sin());
                let tip = [c * 0.45, h, z * 0.45];
                s.tube(&[([0.0; 3], 0.045), ([c * 0.20, h * 0.6, z * 0.20], 0.030), (tip, 0.015)], 4, [0.10, 0.12, 0.20], [0.12, 0.30, 0.42], Move::Tide(1.1));
                s.ball(tip, [0.05; 3], 0.0, 1, [0.08, 0.60, 0.90], [0.20, 0.95, 0.90], Move::Glow(1.4));
            }
        }
        TubeWorms => {
            for i in 0..16 {
                let (a, r) = (i as f32 * 2.4, 0.10 * (i as f32).sqrt());
                let h = 0.55 + 0.45 * rnd(i + 100);
                let p = [a.cos() * r, 0.0, a.sin() * r];
                let q = [p[0] * 1.35, h, p[2] * 1.35];
                s.tube(&[(p, 0.034), (q, 0.040)], 5, [0.66, 0.62, 0.54], [0.90, 0.88, 0.80], Move::Tide(1.6));
                s.tube(&[(q, 0.032), (add(q, [p[0] * 0.2, 0.15, p[2] * 0.2]), 0.012)], 5, [0.80, 0.05, 0.03], [0.95, 0.16, 0.08], Move::Tide(1.6));
            }
        }
        SeaPen => {
            s.tube(&[([0.0; 3], 0.045), ([0.0, 0.95, 0.0], 0.015)], 5, [0.75, 0.55, 0.40], [0.92, 0.70, 0.52], Move::Tide(1.0));
            for i in 0..18 {
                let t = i as f32 / 18.0;
                s.leaf([0.0, 0.25 + 0.68 * t, 0.0], (i % 2) as f32 * 3.14 + 0.2 * t, 0.26 * (1.0 - t * 0.7), 0.09, 0.14, 0.02, [0.85, 0.42, 0.24], [0.95, 0.66, 0.42], Move::Tide(1.0));
            }
        }
        GardenEels => {
            for i in 0..7 {
                let (a, r) = (i as f32 * 2.4, 0.42 * (i as f32).sqrt());
                let p = [a.cos() * r, 0.0, a.sin() * r];
                let h = 0.6 + 0.4 * rnd(i + 110);
                s.tube(&[(add(p, [0.0, -0.1, 0.0]), 0.022), (add(p, [0.02, h * 0.6, 0.0]), 0.022), (add(p, [0.05, h * 0.92, 0.0]), 0.024), (add(p, [0.13, h, 0.0]), 0.014)], 5, [0.70, 0.66, 0.54], [0.86, 0.80, 0.64], Move::Tide(1.0));
            }
        }
        // Reef head: rock overgrown with everything
        Bommie => {
            s.ball([0.0, 0.25, 0.0], [0.80, 0.62, 0.74], 0.15, 12, [0.16, 0.13, 0.16], [0.46, 0.36, 0.32], Move::Still);
            for i in 0..16u32 {
                let (a, y) = (i as f32 * 2.4, 0.95 - i as f32 / 16.0 * 0.8);
                let r = (1.0 - y * y).sqrt();
                let p = [a.cos() * r * 0.78, 0.25 + y * 0.60, a.sin() * r * 0.72];
                let c = [[0.80, 0.30, 0.36], [0.86, 0.62, 0.22], [0.42, 0.28, 0.62], [0.30, 0.56, 0.42], [0.88, 0.56, 0.42]][(i % 5) as usize];
                if i % 3 == 0 {
                    for j in 0..4 {
                        let b = j as f32 * 1.57 + a;
                        s.tube(&[(p, 0.022), (add(p, [b.cos() * 0.10 + a.cos() * 0.04, 0.17, b.sin() * 0.10]), 0.010)], 4, mul(c, 0.7), c, Move::Still);
                    }
                } else {
                    s.ball(p, [0.16, 0.08, 0.15], 0.15, i, mul(c, 0.5), c, Move::Still);
                }
            }
        }
        Kelp => {
            for i in 0..4 {
                let (a, r) = (i as f32 * 1.9, 0.035);
                let (x, z) = (a.cos() * r, a.sin() * r);
                let h = 0.78 + 0.22 * rnd(i + 120);
                let path: Vec<(P, f32)> = (0..6).map(|q| { let t = q as f32 / 5.0; ([x * (1.0 + t), h * t, z * (1.0 + t)], 0.0035) }).collect();
                s.tube(&path, 3, [0.20, 0.16, 0.05], [0.34, 0.30, 0.09], Move::Tide(1.0));
                for j in 0..13 {
                    let t = 0.08 + 0.90 * j as f32 / 12.0;
                    s.leaf([x * (1.0 + t), h * t, z * (1.0 + t)], j as f32 * 2.4 + a, 0.095, 0.017, 0.030, 0.045, [0.19, 0.17, 0.05], [0.42, 0.36, 0.10], Move::Tide(1.0));
                }
            }
        }
        Smoker => {
            for (i, (x, z, h)) in [(0.0f32, 0.0f32, 1.0f32), (0.22, 0.10, 0.62), (-0.18, 0.16, 0.74), (0.02, -0.24, 0.45)].iter().enumerate() {
                for j in 0..5 {
                    let t = j as f32 / 5.0;
                    let q = 0.15 * h * (1.0 - 0.62 * t);
                    s.rock([x + 0.02 * (j % 2) as f32, h * (t + 0.08), *z], [q, h * 0.14, q * 0.95], 0.24, (i * 9 + j) as u32 + 70, [0.045, 0.042, 0.045], [0.24, 0.17, 0.10]);
                }
                s.ball([*x, h * 0.97, *z], [0.035 * h, 0.012, 0.035 * h], 0.0, 1, [0.9, 0.20, 0.03], [1.0, 0.36, 0.06], Move::Glow(1.2));
            }
        }
        // Reef of leaning blades that the tide runs through: one unit high, two wide
        Skerry => {
            for i in 0..9u32 {
                let (x, z) = (-0.72 + 0.18 * i as f32, 0.34 * (rnd(i + 3) - 0.5));
                let h = (1.0 - (x * 0.95).powi(2)) * (0.42 + 0.34 * rnd(i + 11));
                s.rock([x, h * 0.22, z], [0.17, h * 0.78, 0.30 + 0.26 * rnd(i + 17)], 0.26, i + 131, [0.095, 0.088, 0.082], [0.330, 0.300, 0.265]);
            }
        }
        // Old steamer on its side: one unit long
        Wreck => {
            let rust = |n: u32| mix([0.13, 0.07, 0.045], [0.34, 0.17, 0.09], rnd(n));
            let rib = |z: f32| 0.13 * (1.0 - (z * 2.0).abs().powi(4)).max(0.05).sqrt();
            for k in 0..12 {
                let (z0, z1) = (-0.5 + k as f32 / 12.0, -0.5 + (k + 1) as f32 / 12.0);
                for i in 0..6 {
                    if rnd(k * 17 + i) < 0.18 {
                        continue; // plates have fallen off
                    }
                    let p = |z: f32, q: u32| { let a = -0.35 + q as f32 / 6.0 * 3.5; let r = rib(z); [a.cos() * r + 0.02, 0.11 - a.sin() * r * 0.85, z] };
                    s.flat(&[p(z0, i), p(z0, i + 1), p(z1, i + 1), p(z1, i)], rust(k * 7 + i), Move::Still);
                }
                let a: Vec<(P, f32)> = (0..7).map(|q| { let a = -0.35 + q as f32 / 6.0 * 3.5; let r = rib(z0) * 0.97; ([a.cos() * r + 0.02, 0.11 - a.sin() * r * 0.85, z0], 0.005) }).collect();
                s.tube(&a, 3, rust(k), rust(k + 40), Move::Still);
            }
            for (z, h) in [(0.12f32, 0.30f32), (-0.22, 0.26)] {
                s.tube(&[([0.03, 0.10, z], 0.008), ([0.16, h, z + 0.02], 0.004)], 4, rust(3), rust(9), Move::Still);
            }
            s.rock([0.04, 0.17, -0.06], [0.07, 0.05, 0.09], 0.12, 77, rust(4), rust(8));
            s.tube(&[([0.06, 0.18, -0.02], 0.024), ([0.12, 0.27, -0.01], 0.024)], 8, rust(5), rust(6), Move::Still);
            for i in 0..9 {
                let c = [[0.70, 0.26, 0.30], [0.80, 0.58, 0.20], [0.40, 0.28, 0.60]][i as usize % 3];
                s.ball([0.05 - 0.02 * i as f32 * rnd(i), 0.20 - 0.09 * rnd(i + 7), -0.42 + i as f32 * 0.1], [0.022, 0.014, 0.024], 0.2, i, mul(c, 0.5), c, Move::Still);
            }
        }
        // Skeleton along z, one unit long
        WhaleBones => {
            let c = [0.74, 0.70, 0.60];
            s.tube(&[([0.0, 0.07, -0.5], 0.008), ([0.0, 0.10, -0.1], 0.016), ([0.0, 0.10, 0.26], 0.018)], 5, c, c, Move::Still);
            for i in 0..11 {
                let z = -0.14 + i as f32 * 0.036;
                let r = 0.12 * (1.0 - ((i as f32 - 5.0) / 7.5).powi(2)).sqrt();
                for e in [-1.0f32, 1.0] {
                    s.tube(&[([0.0, 0.10, z], 0.007), ([e * r, 0.09, z], 0.006), ([e * r * 1.1, 0.0, z + 0.01], 0.004)], 4, c, c, Move::Still);
                }
            }
            s.body(&[[0.27, 0.08, 0.05, 0.05], [0.33, 0.08, 0.07, 0.055], [0.42, 0.05, 0.035, 0.03], [0.52, 0.03, 0.008, 0.01]], 7, Move::Still, |_, _, _| [0.78, 0.74, 0.64]);
            for e in [-1.0f32, 1.0] {
                s.tube(&[([e * 0.06, 0.03, 0.30], 0.008), ([e * 0.08, 0.02, 0.40], 0.008), ([0.0, 0.015, 0.54], 0.006)], 4, c, c, Move::Still);
            }
        }
    }
}

// ----------------------------------------------------------------------------------------------------------- animals

kinds!(
    /// Land animals are in metres; what swims is one unit long, what flies one unit across.
    Beast {
        Zebra, Giraffe, Elephant, Lion, Antelope, Rhino, Hippo, Camel, Bison, Horse, Deer, Moose, Reindeer, Rabbit, Fox,
        Wolf, Bear, PolarBear, Boar, Ibex, Capybara, Crocodile, Tortoise, Penguin, Seal, Ostrich, Flamingo, Heron, Crab,
        Lizard, Frog, Monkey,
        Eagle, Parrot, Butterfly, Dragonfly, Bat,
        Sardine, ReefFish, AngelFish, Clownfish, Tuna, Shark, Hammerhead, Manta, Turtle, Dolphin, Orca, Humpback, SpermWhale,
        Jellyfish, GlowJelly, Octopus, Squid, Angler, Seahorse, Lobster, Oarfish, Salmon, Swordfish,
    }
);

pub fn beasts() -> Shapes {
    let mut s = Shapes::default();
    for k in Beast::ALL {
        s.part(|s| beast(s, *k));
    }
    s
}

/// Measures of a four-legged animal (m).
struct Four {
    len: f32,
    /// Height of the back.
    tall: f32,
    /// Half width and half height of the trunk.
    wide: f32,
    deep: f32,
    leg: f32,
    /// Tip of the neck from its root: ahead, up; thickness at both ends.
    neck: [f32; 4],
    /// Length and radius of the head.
    head: [f32; 2],
    ear: f32,
    tail: [f32; 2],
    coat: Rgb,
    belly: Rgb,
    sock: Rgb,
    /// Lowers its head to feed.
    grazes: bool,
}

const FOUR: Four = Four {
    len: 1.6, tall: 1.4, wide: 0.27, deep: 0.33, leg: 0.075, neck: [0.45, 0.55, 0.20, 0.13], head: [0.48, 0.12], ear: 0.14,
    tail: [0.55, 0.03], coat: [0.30, 0.17, 0.08], belly: [0.36, 0.24, 0.14], sock: [0.08, 0.05, 0.035], grazes: true,
};

impl Shapes {
    /// Returns where the head sits, for horns and the like, and how it moves.
    fn four(&mut self, f: &Four, paint: impl Fn(f32, f32, usize) -> Rgb) -> (P, Move) {
        let (l, mid) = (f.len * 0.5, f.tall - f.deep);
        let mut rings: Vec<Ring> = vec![[-l, mid + f.deep * 0.25, 0.02, 0.02]];
        for i in 0..11 {
            let t = i as f32 / 10.0;
            // Rump, waist, chest
            let q = 1.0 - (2.0 * t - 1.0).abs().powi(6) * 0.42 - 0.10 * (-(t - 0.36).powi(2) * 30.0).exp();
            rings.push([(-0.97 + 1.94 * t) * l, mid + f.deep * 0.04 * (t * 6.0).sin(), f.wide * q, f.deep * q]);
        }
        rings.push([l, mid + f.deep * 0.15, 0.02, 0.02]);
        self.body(&rings, 10, Move::Still, |k, i, up| paint(k as f32 / 12.0, up, i));
        let hip = f.tall - f.deep * 1.1;
        for (k, (sx, z)) in [(-1.0, 0.72), (1.0, 0.72), (-1.0, -0.74), (1.0, -0.74)].iter().enumerate() {
            let (x, z) = (sx * f.wide * 0.58, z * l);
            let back = if z < 0.0 { -1.0 } else { 0.25 };
            let knee = [x, hip * 0.50, z + back * f.leg * 0.9];
            let m = Move::Leg(k as u8 + 1, hip);
            let up = paint(if z < 0.0 { 0.15 } else { 0.85 }, 0.0, k * 3);
            self.tube(&[([x * 0.95, hip + f.deep * 0.35, z], f.leg * 2.0), ([x, hip * 0.86, z], f.leg * 1.55), (knee, f.leg * 0.85)], 6, up, mix(up, f.sock, 0.45), m);
            self.tube(&[(knee, f.leg * 0.85), ([x, 0.07 * f.tall, z], f.leg * 0.62), ([x, 0.0, z + f.leg * 0.4], f.leg * 0.95)], 6, mix(up, f.sock, 0.45), f.sock, m);
        }
        let root = [0.0, mid + f.deep * 0.30, l * 0.80];
        let m = if f.grazes { Move::Head(root[1], root[2]) } else { Move::Still };
        let top = [0.0, root[1] + f.neck[1], root[2] + f.neck[0]];
        let half = add(mul(add(root, top), 0.5), [0.0, -0.05 * f.neck[1], 0.02]);
        for (a, b, r0, r1, t) in [(root, half, f.neck[2], (f.neck[2] + f.neck[3]) * 0.5, 0.0), (half, top, (f.neck[2] + f.neck[3]) * 0.5, f.neck[3], 1.0)] {
            self.tube(&[(a, r0), (mul(add(a, b), 0.5), (r0 + r1) * 0.5), (b, r1)], 8, paint(0.92 + 0.02 * t, 0.4, 1), paint(0.95 + 0.02 * t, 0.4, 2), m);
        }
        // Head pointing ahead and a little down
        let (hl, r) = (f.head[0], f.head[1]);
        let y = |t: f32| top[1] + 0.02 - t * hl * 0.30;
        let z = |t: f32| top[2] - 0.25 * hl + t * hl;
        self.body(
            &[[z(-0.05), y(0.0), r * 0.4, r * 0.4], [z(0.08), y(0.08), r * 0.95, r * 1.08], [z(0.35), y(0.35), r * 0.86, r * 0.98], [z(0.65), y(0.65), r * 0.56, r * 0.64], [z(0.93), y(0.93), r * 0.50, r * 0.54], [z(1.0), y(1.0), r * 0.20, r * 0.25]],
            8, m, |k, i, up| if k >= 4 { f.sock } else { paint(1.0, up, i) },
        );
        self.eyes(r * 0.88, y(0.32) + r * 0.32, z(0.32), r * 0.13, m);
        for e in [-1.0f32, 1.0] {
            let b = [e * r * 0.6, y(0.05) + r * 0.7, z(0.05)];
            self.flat(&[b, add(b, [e * f.ear * 0.55, f.ear * 0.55, 0.02]), add(b, [e * f.ear * 0.45, f.ear, 0.0]), add(b, [e * f.ear * 0.05, f.ear * 0.5, -0.02])], paint(1.0, 0.8, 0), m);
        }
        let t0 = [0.0, mid + f.deep * 0.55, -l * 0.98];
        if f.tail[0] > 0.0 {
            self.tube(&[(t0, f.tail[1] * 1.3), (add(t0, [0.0, -f.tail[0] * 0.45, -f.tail[0] * 0.30]), f.tail[1]), (add(t0, [0.0, -f.tail[0], -f.tail[0] * 0.28]), f.tail[1] * 1.2)], 5, f.coat, f.sock, Move::Still);
        }
        ([0.0, y(0.08) + r * 0.85, z(0.08)], m)
    }

    fn plain(&mut self, f: Four) -> (P, Move) {
        let (c, b) = (f.coat, f.belly);
        self.four(&f, move |_, up, _| mix(b, c, up * 1.4 + 0.75))
    }

    fn horns(&mut self, h: P, m: Move, path: &[P], r: f32, c0: Rgb, c1: Rgb) {
        for e in [-1.0f32, 1.0] {
            let n = path.len() as f32;
            let p: Vec<(P, f32)> = path.iter().enumerate().map(|(i, q)| (add(h, [e * q[0], q[1], q[2]]), r * (1.0 - 0.8 * i as f32 / (n - 1.0)))).collect();
            self.tube(&p, 5, c0, c1, m);
        }
    }

    /// Body on two legs: trunk around `y`, length `l`.
    #[allow(clippy::too_many_arguments)]
    fn bird(&mut self, y: f32, l: f32, w: f32, leg: f32, neck: &[(P, f32)], bill: f32, coat: Rgb, wing: Rgb, neck_c: Rgb, bill_c: Rgb, leg_c: Rgb) {
        self.body(&[[-l * 0.62, y + l * 0.04, 0.01, 0.01], [-l * 0.34, y, w * 0.55, w * 0.6], [0.0, y, w, w * 1.05], [l * 0.28, y + 0.03 * l, w * 0.72, w * 0.8], [l * 0.42, y + 0.10 * l, 0.02, 0.02]], 9, Move::Still, |_, _, up| if up > 0.35 { wing } else { coat });
        for (k, e) in [(1u8, -1.0f32), (2, 1.0)] {
            let x = e * w * 0.45;
            let hip = y - w * 0.4;
            let m = Move::Leg(k, hip);
            self.tube(&[([x, hip, 0.0], leg * 2.2), ([x, hip * 0.55, -0.02], leg), ([x, 0.02, 0.0], leg * 0.9)], 5, leg_c, leg_c, m);
            self.flat(&[[x, 0.015, -leg * 2.0], [x - leg * 2.6, 0.01, leg * 6.0], [x + leg * 2.6, 0.01, leg * 6.0]], leg_c, m);
        }
        let root = neck[0].0;
        let m = Move::Head(root[1], root[2].max(0.0));
        self.tube(neck, 7, neck_c, neck_c, m);
        let (p, r) = neck[neck.len() - 1];
        self.ball(add(p, [0.0, r * 0.3, r * 0.4]), [r * 1.35, r * 1.35, r * 1.8], 0.0, 1, neck_c, neck_c, m);
        self.tube(&[(add(p, [0.0, r * 0.2, r * 1.6]), r * 0.7), (add(p, [0.0, -r * 0.1 - bill * 0.12, r * 1.6 + bill]), r * 0.12)], 5, bill_c, mul(bill_c, 0.5), m);
        self.eyes(r * 1.3, p[1] + r * 0.6, p[2] + r * 0.8, r * 0.28, m);
    }

    /// Fish of length 1: `deep` and `wide` are half measures; `paint` gets how far back and how far up.
    fn fish(&mut self, deep: f32, wide: f32, tail: f32, m: Move, fin: Rgb, paint: impl Fn(f32, f32) -> Rgb) {
        let shape = [(0.50, 0.04), (0.44, 0.42), (0.34, 0.78), (0.18, 1.0), (0.0, 0.94), (-0.16, 0.70), (-0.28, 0.42), (-0.37, 0.20), (-0.41, 0.16)];
        let rings: Vec<Ring> = shape.iter().map(|(z, q)| [*z, 0.0, wide * q, deep * q]).collect();
        self.body(&rings, 10, m, |k, _, up| paint(k as f32 / 8.0, up));
        for e in [-1.0f32, 1.0] {
            self.flat(&[[0.0, 0.0, -0.40], [0.0, e * tail, -0.54], [0.0, e * tail * 0.85, -0.47]], fin, m);
            self.flat(&[[0.0, 0.0, -0.38], [0.0, e * tail, -0.54], [0.0, 0.0, -0.45]], fin, m);
            self.flat(&[[e * wide * 0.9, -deep * 0.25, 0.20], [e * (wide + deep * 0.75), -deep * 0.65, 0.05], [e * wide * 0.9, -deep * 0.4, 0.10]], fin, m);
        }
        self.flat(&[[0.0, deep * 0.85, 0.20], [0.0, deep * 1.5, 0.06], [0.0, deep * 1.15, -0.14], [0.0, deep * 0.6, -0.20]], fin, m);
        self.flat(&[[0.0, -deep * 0.7, -0.08], [0.0, -deep * 1.3, -0.16], [0.0, -deep * 0.4, -0.26]], fin, m);
        self.eyes(wide * 0.62, deep * 0.12, 0.395, 0.022, m);
    }

    /// Whales and dolphins: smooth, flukes flat.
    fn whale(&mut self, deep: f32, blunt: f32, dorsal: f32, flipper: f32, paint: impl Fn(f32, f32) -> Rgb) {
        let m = Move::Porpoise;
        let shape = [(0.50, 0.10 + 0.5 * blunt), (0.45, 0.42 + 0.45 * blunt), (0.34, 0.78 + 0.2 * blunt), (0.16, 1.0), (-0.02, 0.96), (-0.18, 0.72), (-0.32, 0.40), (-0.42, 0.18), (-0.46, 0.10)];
        let rings: Vec<Ring> = shape.iter().map(|(z, q)| [*z, 0.0, deep * q * 0.92, deep * q]).collect();
        self.body(&rings, 11, m, |k, _, up| paint(k as f32 / 8.0, up));
        self.flat(&[[deep * 0.4, 0.0, 0.499], [0.0, -deep * 0.4, 0.499], [-deep * 0.4, 0.0, 0.499], [0.0, deep * 0.4, 0.499]], paint(0.0, 0.3), m);
        let c = paint(0.5, 1.0);
        for e in [-1.0f32, 1.0] {
            self.flat(&[[0.0, 0.0, -0.43], [e * 0.13, 0.0, -0.50], [e * 0.15, 0.0, -0.54], [0.0, 0.0, -0.49]], c, m);
            self.flat(&[[e * deep * 0.72, -deep * 0.45, 0.24], [e * (deep + flipper), -deep * 0.95, 0.10], [e * (deep + flipper * 0.8), -deep * 0.9, 0.06], [e * deep * 0.72, -deep * 0.5, 0.14]], c, m);
        }
        if dorsal > 0.0 {
            self.flat(&[[0.0, deep * 0.90, 0.05], [0.0, deep + dorsal, -0.07], [0.0, deep * 0.80, -0.07]], c, m);
        }
        self.eyes(deep * 0.80, -deep * 0.05, 0.33, 0.008, m);
    }

    /// Flat wing from the hinge out to `x = 0.5`, for both sides.
    fn wings(&mut self, hinge: f32, y: f32, pts: &[[f32; 2]], c: Rgb, tip: Rgb) {
        for e in [-1.0f32, 1.0] {
            let p: Vec<P> = pts.iter().map(|q| [e * (hinge + q[0]), y, q[1]]).collect();
            self.flat(&p, c, Move::Wing(hinge));
            let half: Vec<P> = pts.iter().filter(|q| q[0] > 0.18).map(|q| [e * (hinge + q[0]), y + 0.002, q[1]]).collect();
            if half.len() > 2 {
                self.flat(&half, tip, Move::Wing(hinge));
            }
        }
    }
}

fn beast(s: &mut Shapes, k: Beast) {
    use Beast::*;
    match k {
        Zebra => {
            let f = Four { len: 1.75, tall: 1.38, coat: WHITE, sock: BLACK, ..FOUR };
            let (h, m) = s.four(&f, |t, up, i| if ((t * 40.0) as usize + (i % 2) * (up < -0.6) as usize) % 2 == 0 && up > -0.85 { BLACK } else { [0.80, 0.78, 0.74] });
            for i in 0..5 {
                let p = add(h, [0.0, -0.10 - 0.13 * i as f32, -0.10 - 0.10 * i as f32]);
                s.flat(&[p, add(p, [0.0, 0.14, -0.04]), add(p, [0.0, 0.02, -0.15]), add(p, [0.0, -0.10, -0.10])], if i % 2 == 0 { BLACK } else { WHITE }, m);
            }
        }
        Giraffe => {
            let f = Four { len: 2.0, tall: 3.0, wide: 0.36, deep: 0.46, leg: 0.10, neck: [0.85, 2.0, 0.30, 0.15], head: [0.62, 0.15], ear: 0.2, tail: [0.9, 0.03], coat: [0.52, 0.27, 0.10], belly: [0.72, 0.56, 0.34], sock: [0.70, 0.58, 0.40], grazes: false };
            let (h, m) = s.four(&f, |t, up, i| if up < -0.7 || ((t * 24.0) as usize + i * 3) % 4 == 0 { [0.76, 0.60, 0.38] } else { [0.46, 0.22, 0.08] });
            for i in 0..9 {
                let t = i as f32 / 9.0;
                for e in [-1.0f32, 1.0] {
                    s.ball([e * (0.20 - 0.09 * t), 2.75 + 1.85 * t, 0.86 + 0.80 * t], [0.05, 0.10, 0.11], 0.2, i, [0.40, 0.18, 0.06], [0.48, 0.24, 0.09], m);
                }
            }
            s.horns(h, m, &[[0.05, -0.04, 0.0], [0.06, 0.18, -0.03]], 0.035, [0.50, 0.30, 0.14], BLACK);
        }
        Elephant => {
            let c = [0.20, 0.185, 0.175];
            let f = Four { len: 3.0, tall: 3.0, wide: 0.85, deep: 0.95, leg: 0.27, neck: [0.30, 0.10, 0.70, 0.60], head: [1.0, 0.52], ear: 0.1, tail: [1.1, 0.04], coat: c, belly: mul(c, 0.8), sock: mul(c, 0.8), grazes: false };
            let (h, m) = s.plain(f);
            let z = h[2];
            s.tube(&[([0.0, 2.25, z + 0.62], 0.24), ([0.0, 1.6, z + 0.98], 0.17), ([0.0, 0.9, z + 1.0], 0.12), ([0.0, 0.35, z + 0.86], 0.09), ([0.0, 0.18, z + 1.02], 0.07)], 8, c, mul(c, 1.1), m);
            for e in [-1.0f32, 1.0] {
                s.flat(&[[e * 0.45, 2.75, z + 0.05], [e * 1.15, 2.85, z - 0.35], [e * 1.25, 2.2, z - 0.40], [e * 0.95, 1.55, z - 0.20], [e * 0.48, 1.9, z + 0.05]], mul(c, 1.15), m);
                s.tube(&[([e * 0.24, 2.0, z + 0.62], 0.07), ([e * 0.32, 1.60, z + 1.10], 0.055), ([e * 0.26, 1.70, z + 1.55], 0.012)], 6, [0.82, 0.78, 0.66], [0.90, 0.86, 0.76], m);
            }
        }
        Lion => {
            let c = [0.55, 0.36, 0.16];
            let (h, m) = s.plain(Four { len: 1.6, tall: 1.05, wide: 0.24, deep: 0.27, leg: 0.085, neck: [0.18, 0.18, 0.21, 0.19], head: [0.42, 0.17], ear: 0.07, tail: [0.75, 0.025], coat: c, belly: [0.68, 0.52, 0.32], sock: [0.50, 0.33, 0.16], grazes: false });
            for i in 0..11 {
                let a = i as f32 / 11.0 * TAU;
                s.ball(add(h, [a.cos() * 0.22, a.sin() * 0.25 - 0.17, -0.10]), [0.13, 0.13, 0.17], 0.2, i, [0.16, 0.07, 0.025], [0.36, 0.17, 0.06], m);
            }
        }
        Antelope => {
            let c = [0.56, 0.31, 0.13];
            let (h, m) = s.four(&Four { len: 1.15, tall: 0.98, wide: 0.16, deep: 0.20, leg: 0.042, neck: [0.24, 0.42, 0.11, 0.065], head: [0.30, 0.07], ear: 0.13, tail: [0.24, 0.02], coat: c, belly: WHITE, sock: [0.50, 0.32, 0.18], grazes: true }, |t, up, _| if up < -0.45 { WHITE } else if up < -0.1 && t < 0.9 { [0.10, 0.06, 0.04] } else { c });
            s.horns(h, m, &[[0.03, -0.02, 0.0], [0.06, 0.16, -0.06], [0.10, 0.32, -0.06], [0.08, 0.46, 0.0]], 0.022, BLACK, [0.16, 0.12, 0.09]);
        }
        Rhino => {
            let c = [0.27, 0.245, 0.225];
            let (h, m) = s.plain(Four { len: 2.9, tall: 1.75, wide: 0.62, deep: 0.62, leg: 0.17, neck: [0.40, -0.10, 0.50, 0.38], head: [0.95, 0.31], ear: 0.18, tail: [0.6, 0.04], coat: c, belly: mul(c, 0.8), sock: mul(c, 0.7), grazes: true });
            s.tube(&[(add(h, [0.0, -0.42, 0.68]), 0.11), (add(h, [0.0, -0.05, 0.88]), 0.05), (add(h, [0.0, 0.24, 0.90]), 0.01)], 6, [0.34, 0.31, 0.27], [0.46, 0.42, 0.36], m);
            s.tube(&[(add(h, [0.0, -0.28, 0.42]), 0.09), (add(h, [0.0, 0.0, 0.48]), 0.01)], 6, [0.34, 0.31, 0.27], [0.46, 0.42, 0.36], m);
        }
        Hippo => {
            let c = [0.235, 0.165, 0.160];
            s.plain(Four { len: 3.0, tall: 1.5, wide: 0.68, deep: 0.60, leg: 0.19, neck: [0.30, -0.05, 0.52, 0.42], head: [0.95, 0.40], ear: 0.10, tail: [0.3, 0.05], coat: c, belly: [0.46, 0.29, 0.26], sock: [0.36, 0.23, 0.21], grazes: true });
        }
        Camel => {
            let c = [0.55, 0.38, 0.20];
            s.plain(Four { len: 2.0, tall: 1.85, wide: 0.34, deep: 0.40, leg: 0.085, neck: [0.75, 0.70, 0.19, 0.12], head: [0.52, 0.12], ear: 0.09, tail: [0.5, 0.03], coat: c, belly: [0.48, 0.33, 0.18], sock: [0.44, 0.30, 0.17], grazes: true });
            for z in [0.32f32, -0.38] {
                s.ball([0.0, 1.88, z], [0.24, 0.40, 0.30], 0.06, 3, c, [0.42, 0.27, 0.13], Move::Still);
            }
        }
        Bison => {
            let c = [0.17, 0.095, 0.050];
            let (h, m) = s.plain(Four { len: 2.5, tall: 1.55, wide: 0.46, deep: 0.50, leg: 0.12, neck: [0.30, -0.15, 0.44, 0.32], head: [0.62, 0.26], ear: 0.12, tail: [0.6, 0.03], coat: c, belly: mul(c, 0.7), sock: mul(c, 0.5), grazes: true });
            s.ball([0.0, 1.38, 0.62], [0.42, 0.52, 0.62], 0.10, 5, [0.085, 0.045, 0.025], [0.23, 0.13, 0.065], Move::Still);
            s.ball(add(h, [0.0, -0.42, 0.10]), [0.20, 0.26, 0.20], 0.15, 6, BLACK, [0.11, 0.06, 0.03], m);
            s.horns(h, m, &[[0.17, -0.10, 0.0], [0.34, -0.02, 0.0], [0.36, 0.16, 0.0]], 0.05, [0.20, 0.17, 0.14], BLACK);
        }
        Horse => {
            let (h, m) = s.plain(Four { len: 1.85, tall: 1.55, leg: 0.075, neck: [0.55, 0.66, 0.23, 0.13], head: [0.60, 0.13], ..FOUR });
            for i in 0..6 {
                let p = add(h, [0.0, -0.06 - 0.12 * i as f32, -0.08 - 0.10 * i as f32]);
                s.flat(&[p, add(p, [0.03, 0.10, -0.10]), add(p, [0.05, -0.12, -0.20]), add(p, [0.09, -0.18, -0.06])], [0.05, 0.03, 0.02], m);
            }
        }
        Deer | Moose | Reindeer => {
            let (f, reach, c) = match k {
                Deer => (Four { len: 1.4, tall: 1.12, wide: 0.20, deep: 0.25, leg: 0.050, neck: [0.32, 0.46, 0.15, 0.09], head: [0.38, 0.09], ear: 0.16, tail: [0.15, 0.04], coat: [0.42, 0.22, 0.10], belly: [0.62, 0.48, 0.34], sock: [0.24, 0.14, 0.08], grazes: true }, 0.60, [0.40, 0.30, 0.20]),
                Moose => (Four { len: 2.4, tall: 2.0, wide: 0.36, deep: 0.45, leg: 0.090, neck: [0.45, 0.18, 0.30, 0.20], head: [0.78, 0.16], ear: 0.2, tail: [0.1, 0.05], coat: [0.13, 0.080, 0.050], belly: [0.10, 0.065, 0.045], sock: [0.36, 0.30, 0.24], grazes: true }, 0.75, [0.52, 0.42, 0.28]),
                _ => (Four { len: 1.7, tall: 1.2, wide: 0.24, deep: 0.29, leg: 0.060, neck: [0.40, 0.22, 0.20, 0.12], head: [0.42, 0.10], ear: 0.12, tail: [0.12, 0.04], coat: [0.30, 0.235, 0.18], belly: [0.66, 0.62, 0.55], sock: [0.18, 0.14, 0.11], grazes: true }, 0.85, [0.46, 0.36, 0.24]),
            };
            let (h, m) = s.plain(f);
            let q = reach;
            if k == Moose {
                for e in [-1.0f32, 1.0] {
                    s.tube(&[(add(h, [e * 0.08, 0.0, 0.0]), 0.04), (add(h, [e * 0.34, 0.12, 0.0]), 0.035)], 5, c, c, m);
                    s.flat(&[[0.30, 0.08, 0.05], [0.50, 0.12, 0.28], [0.85, 0.42, 0.20], [0.95, 0.62, -0.05], [0.72, 0.52, -0.22], [0.42, 0.20, -0.14]].map(|p| add(h, [e * p[0], p[1], p[2]])), c, m);
                }
            } else {
                s.horns(h, m, &[[0.04, -0.02, 0.0], [0.16, q * 0.35, -0.16], [0.30, q * 0.70, -0.12], [0.24, q, 0.05]], 0.030, c, WHITE);
                s.horns(h, m, &[[0.10, q * 0.20, -0.09], [0.14, q * 0.42, 0.12]], 0.020, c, WHITE);
                s.horns(h, m, &[[0.24, q * 0.55, -0.15], [0.40, q * 0.80, -0.02]], 0.018, c, WHITE);
            }
        }
        Rabbit => {
            let c = [0.36, 0.28, 0.20];
            s.ball([0.0, 0.13, -0.05], [0.09, 0.11, 0.16], 0.0, 1, [0.62, 0.56, 0.48], c, Move::Still);
            s.ball([0.0, 0.22, 0.13], [0.055, 0.060, 0.080], 0.0, 1, c, c, Move::Still);
            s.ball([0.0, 0.12, -0.21], [0.035; 3], 0.0, 1, WHITE, WHITE, Move::Still);
            s.eyes(0.054, 0.235, 0.155, 0.010, Move::Still);
            for (k, (x, z)) in [(-0.05f32, 0.07f32), (0.05, 0.07), (-0.06, -0.10), (0.06, -0.10)].iter().enumerate() {
                s.tube(&[([*x, 0.10, *z], 0.028), ([*x, 0.0, z + 0.03], 0.018)], 5, c, c, Move::Leg(k as u8 + 1, 0.1));
            }
            for e in [-1.0f32, 1.0] {
                s.tube(&[([e * 0.025, 0.26, 0.11], 0.014), ([e * 0.040, 0.35, 0.07], 0.020), ([e * 0.045, 0.42, 0.05], 0.006)], 4, c, [0.50, 0.38, 0.32], Move::Still);
            }
        }
        Fox | Wolf => {
            let (q, c, b, t) = if k == Fox { (1.0, [0.58, 0.22, 0.06], WHITE, WHITE) } else { (1.75, [0.27, 0.255, 0.24], [0.56, 0.54, 0.50], [0.10, 0.10, 0.10]) };
            s.plain(Four { len: 0.62 * q, tall: 0.42 * q, wide: 0.075 * q, deep: 0.095 * q, leg: 0.022 * q, neck: [0.10 * q, 0.10 * q, 0.070 * q, 0.055 * q], head: [0.21 * q, 0.058 * q], ear: 0.075 * q, tail: [0.0, 0.0], coat: c, belly: b, sock: [0.07, 0.05, 0.045], grazes: true });
            s.tube(&[([0.0, 0.36 * q, -0.30 * q], 0.025 * q), ([0.0, 0.30 * q, -0.46 * q], 0.055 * q), ([0.0, 0.26 * q, -0.62 * q], 0.040 * q), ([0.0, 0.25 * q, -0.70 * q], 0.010 * q)], 6, c, t, Move::Still);
        }
        Bear | PolarBear => {
            let (c, b) = if k == Bear { ([0.155, 0.085, 0.045], [0.12, 0.065, 0.035]) } else { ([0.86, 0.83, 0.74], [0.76, 0.72, 0.62]) };
            s.plain(Four { len: 1.9, tall: 1.12, wide: 0.36, deep: 0.38, leg: 0.115, neck: [0.28, 0.06, 0.28, 0.21], head: [0.50, 0.17], ear: 0.09, tail: [0.0, 0.0], coat: c, belly: b, sock: mul(c, 0.6), grazes: true });
        }
        Boar => {
            let c = [0.13, 0.095, 0.070];
            let (h, m) = s.plain(Four { len: 1.2, tall: 0.78, wide: 0.19, deep: 0.24, leg: 0.045, neck: [0.16, -0.06, 0.20, 0.15], head: [0.46, 0.12], ear: 0.10, tail: [0.2, 0.015], coat: c, belly: mul(c, 0.8), sock: mul(c, 0.5), grazes: true });
            s.horns(h, m, &[[0.06, -0.22, 0.26], [0.09, -0.16, 0.30], [0.08, -0.10, 0.28]], 0.012, WHITE, WHITE);
        }
        Ibex => {
            let c = [0.38, 0.29, 0.20];
            let (h, m) = s.plain(Four { len: 1.2, tall: 0.92, wide: 0.19, deep: 0.22, leg: 0.050, neck: [0.24, 0.30, 0.13, 0.085], head: [0.32, 0.085], ear: 0.10, tail: [0.12, 0.025], coat: c, belly: [0.66, 0.60, 0.50], sock: [0.13, 0.09, 0.07], grazes: true });
            s.horns(h, m, &[[0.04, -0.02, 0.02], [0.09, 0.26, -0.03], [0.15, 0.40, -0.24], [0.18, 0.32, -0.46]], 0.045, [0.17, 0.14, 0.11], [0.26, 0.22, 0.18]);
            s.tube(&[(add(h, [0.0, -0.20, 0.16]), 0.03), (add(h, [0.0, -0.34, 0.13]), 0.005)], 4, BARK, BARK, m);
        }
        Capybara => {
            let c = [0.32, 0.20, 0.11];
            s.plain(Four { len: 1.05, tall: 0.55, wide: 0.19, deep: 0.20, leg: 0.042, neck: [0.10, 0.05, 0.16, 0.13], head: [0.32, 0.12], ear: 0.04, tail: [0.0, 0.0], coat: c, belly: [0.40, 0.28, 0.17], sock: [0.18, 0.12, 0.08], grazes: true });
        }
        Crocodile | Lizard => {
            // 3.6 m; the lizard is the same animal, small
            let (c, b) = if k == Crocodile { ([0.12, 0.14, 0.075], [0.42, 0.40, 0.26]) } else { ([0.40, 0.26, 0.12], [0.66, 0.54, 0.34]) };
            let r: Vec<Ring> = [(1.80, 0.17, 0.10, 0.04), (1.30, 0.20, 0.13, 0.08), (0.95, 0.24, 0.19, 0.12), (0.70, 0.24, 0.17, 0.13), (0.35, 0.26, 0.30, 0.19), (-0.2, 0.26, 0.33, 0.20), (-0.65, 0.24, 0.20, 0.15), (-1.2, 0.17, 0.11, 0.11), (-1.9, 0.08, 0.02, 0.03)].iter().map(|q| [q.0, q.1, q.2, q.3]).collect();
            s.body(&r, 9, Move::Still, |k, _, up| if up < -0.4 { b } else { mul(c, 0.85 + 0.35 * (k % 2) as f32) });
            for (i, (x, z)) in [(-1.0f32, 0.45f32), (1.0, 0.45), (-1.0, -0.42), (1.0, -0.42)].iter().enumerate() {
                s.tube(&[([x * 0.24, 0.24, *z], 0.09), ([x * 0.46, 0.17, z - 0.05], 0.06), ([x * 0.50, 0.0, z + 0.10], 0.06)], 5, c, c, Move::Leg(i as u8 + 1, 0.25));
            }
            for i in 0..14 {
                let z = 0.55 - i as f32 * 0.15;
                let y = 0.44 - (i as f32 - 3.0).max(0.0) * 0.026;
                s.flat(&[[0.0, y - 0.03, z + 0.06], [0.0, y + 0.06, z], [0.0, y - 0.03, z - 0.06]], mul(c, 0.6), Move::Still);
            }
            s.eyes(0.12, 0.355, 1.02, 0.028, Move::Still);
        }
        Tortoise => {
            s.ball([0.0, 0.30, 0.0], [0.36, 0.32, 0.44], 0.03, 2, [0.28, 0.21, 0.11], [0.25, 0.18, 0.08], Move::Still);
            for i in 0..9u32 {
                let (a, r) = (i as f32 * 2.4, 0.30 * (i as f32 / 9.0).sqrt());
                s.ball([a.cos() * r, 0.60 - r * 0.55, a.sin() * r * 1.2], [0.095, 0.035, 0.10], 0.0, 1, [0.34, 0.25, 0.11], [0.50, 0.38, 0.17], Move::Still);
            }
            let c = [0.30, 0.27, 0.17];
            for (i, (x, z)) in [(-0.24f32, 0.26f32), (0.24, 0.26), (-0.24, -0.26), (0.24, -0.26)].iter().enumerate() {
                s.tube(&[([*x, 0.24, *z], 0.08), ([x * 1.2, 0.0, *z], 0.075)], 6, c, c, Move::Leg(i as u8 + 1, 0.2));
            }
            s.tube(&[([0.0, 0.24, 0.36], 0.065), ([0.0, 0.34, 0.54], 0.055), ([0.0, 0.36, 0.66], 0.05)], 6, c, c, Move::Head(0.25, 0.36));
            s.eyes(0.055, 0.38, 0.62, 0.012, Move::Head(0.25, 0.36));
        }
        Penguin => {
            s.tube(&[([0.0, 0.06, 0.0], 0.13), ([0.0, 0.30, 0.01], 0.17), ([0.0, 0.62, 0.0], 0.13), ([0.0, 0.78, 0.01], 0.075)], 9, BLACK, BLACK, Move::Still);
            s.ball([0.0, 0.36, 0.055], [0.135, 0.30, 0.13], 0.0, 1, WHITE, WHITE, Move::Still);
            s.ball([0.0, 0.86, 0.02], [0.08, 0.09, 0.095], 0.0, 1, BLACK, BLACK, Move::Still);
            s.ball([0.0, 0.72, 0.05], [0.075, 0.045, 0.065], 0.0, 1, [0.90, 0.62, 0.12], [0.90, 0.55, 0.08], Move::Still);
            s.tube(&[([0.0, 0.86, 0.09], 0.025), ([0.0, 0.84, 0.20], 0.005)], 4, BLACK, [0.80, 0.40, 0.10], Move::Still);
            for (i, e) in [(1u8, -1.0f32), (2, 1.0)] {
                s.flat(&[[e * 0.15, 0.62, 0.0], [e * 0.24, 0.40, 0.02], [e * 0.22, 0.24, 0.0], [e * 0.17, 0.34, -0.03]], BLACK, Move::Still);
                s.flat(&[[e * 0.07, 0.02, -0.03], [e * 0.13, 0.015, 0.14], [e * 0.03, 0.015, 0.14]], [0.10, 0.08, 0.06], Move::Leg(i, 0.2));
            }
        }
        Seal => {
            let c = [0.25, 0.225, 0.20];
            s.body(&[[0.95, 0.42, 0.03, 0.03], [0.86, 0.42, 0.10, 0.09], [0.68, 0.42, 0.15, 0.14], [0.48, 0.34, 0.20, 0.20], [0.10, 0.27, 0.29, 0.26], [-0.35, 0.21, 0.24, 0.20], [-0.75, 0.12, 0.11, 0.09], [-0.88, 0.09, 0.05, 0.04]], 9, Move::Still, |k, i, up| if up < -0.4 { [0.52, 0.48, 0.42] } else { mul(c, 0.8 + 0.4 * rnd((k * 11 + i) as u32)) });
            for e in [-1.0f32, 1.0] {
                s.flat(&[[e * 0.22, 0.20, 0.35], [e * 0.52, 0.03, 0.22], [e * 0.50, 0.02, 0.10], [e * 0.24, 0.14, 0.12]], c, Move::Still);
                s.flat(&[[0.0, 0.09, -0.84], [e * 0.20, 0.05, -1.10], [e * 0.06, 0.05, -1.12]], c, Move::Still);
            }
            s.eyes(0.13, 0.47, 0.78, 0.022, Move::Still);
        }
        Ostrich => s.bird(1.25, 1.1, 0.33, 0.035, &[([0.0, 1.35, 0.35], 0.09), ([0.0, 1.75, 0.55], 0.05), ([0.0, 2.25, 0.55], 0.045)], 0.13, BLACK, BLACK, [0.62, 0.46, 0.38], [0.60, 0.44, 0.34], [0.60, 0.44, 0.36]),
        Flamingo => s.bird(0.85, 0.55, 0.14, 0.012, &[([0.0, 0.92, 0.16], 0.045), ([0.0, 1.10, 0.30], 0.028), ([0.0, 1.30, 0.20], 0.024), ([0.0, 1.42, 0.27], 0.026)], 0.12, [0.92, 0.42, 0.44], [0.86, 0.26, 0.30], [0.94, 0.48, 0.50], [0.85, 0.70, 0.62], [0.82, 0.36, 0.38]),
        Heron => s.bird(0.62, 0.55, 0.11, 0.010, &[([0.0, 0.70, 0.17], 0.040), ([0.0, 0.84, 0.28], 0.024), ([0.0, 0.98, 0.20], 0.020), ([0.0, 1.08, 0.25], 0.022)], 0.17, WHITE, WHITE, WHITE, [0.85, 0.62, 0.14], BLACK),
        // One unit across
        Crab => {
            let c = [0.70, 0.20, 0.08];
            s.ball([0.0, 0.20, 0.0], [0.28, 0.11, 0.20], 0.0, 1, [0.80, 0.55, 0.38], c, Move::Still);
            for i in 0..8u8 {
                let e = if i % 2 == 0 { -1.0f32 } else { 1.0 };
                let z = 0.10 - (i / 2) as f32 * 0.09;
                s.tube(&[([e * 0.22, 0.20, z], 0.030), ([e * 0.40, 0.28, z * 1.6], 0.024), ([e * 0.50, 0.0, z * 2.1], 0.010)], 4, c, mul(c, 0.7), Move::Leg(i % 4 + 1, 0.2));
            }
            for e in [-1.0f32, 1.0] {
                s.tube(&[([e * 0.20, 0.20, 0.14], 0.035), ([e * 0.32, 0.22, 0.28], 0.035)], 5, c, c, Move::Still);
                s.ball([e * 0.28, 0.23, 0.38], [0.07, 0.06, 0.12], 0.0, 1, c, [0.86, 0.36, 0.18], Move::Still);
                s.tube(&[([e * 0.07, 0.28, 0.16], 0.012), ([e * 0.08, 0.36, 0.18], 0.020)], 4, c, BLACK, Move::Still);
            }
        }
        Frog => {
            let c = [0.16, 0.42, 0.08];
            s.ball([0.0, 0.22, 0.0], [0.24, 0.18, 0.34], 0.0, 1, [0.70, 0.72, 0.46], c, Move::Still);
            for e in [-1.0f32, 1.0] {
                s.ball([e * 0.13, 0.38, 0.20], [0.07; 3], 0.0, 1, c, [0.75, 0.62, 0.10], Move::Still);
                s.tube(&[([e * 0.18, 0.18, -0.16], 0.08), ([e * 0.38, 0.22, 0.02], 0.06), ([e * 0.36, 0.0, -0.18], 0.04)], 5, c, c, Move::Leg(if e < 0.0 { 3 } else { 4 }, 0.2));
                s.tube(&[([e * 0.18, 0.16, 0.18], 0.045), ([e * 0.26, 0.0, 0.28], 0.035)], 5, c, c, Move::Leg(if e < 0.0 { 1 } else { 2 }, 0.2));
            }
            s.eyes(0.20, 0.39, 0.20, 0.03, Move::Still);
        }
        Monkey => {
            let c = [0.23, 0.145, 0.080];
            s.plain(Four { len: 0.50, tall: 0.46, wide: 0.085, deep: 0.10, leg: 0.028, neck: [0.06, 0.10, 0.06, 0.05], head: [0.13, 0.075], ear: 0.05, tail: [0.0, 0.0], coat: c, belly: [0.46, 0.34, 0.22], sock: [0.16, 0.10, 0.07], grazes: true });
            s.tube(&[([0.0, 0.42, -0.24], 0.022), ([0.0, 0.56, -0.40], 0.018), ([0.0, 0.78, -0.42], 0.016), ([0.0, 0.88, -0.32], 0.010)], 5, c, c, Move::Still);
        }
        Eagle | Parrot => {
            let (c, w, t, head) = if k == Eagle { ([0.13, 0.080, 0.045], [0.17, 0.105, 0.060], [0.055, 0.036, 0.026], WHITE) } else { ([0.78, 0.06, 0.04], [0.82, 0.10, 0.05], [0.04, 0.20, 0.66], [0.80, 0.07, 0.05]) };
            s.body(&[[0.24, 0.0, 0.012, 0.012], [0.19, 0.005, 0.030, 0.032], [0.10, 0.0, 0.050, 0.050], [-0.05, 0.0, 0.048, 0.044], [-0.18, 0.0, 0.020, 0.018]], 8, Move::Still, |k, _, _| if k < 2 { head } else { c });
            s.tube(&[([0.0, 0.0, 0.235], 0.014), ([0.0, -0.014, 0.275], 0.003)], 4, [0.85, 0.62, 0.10], [0.60, 0.42, 0.08], Move::Still);
            let long = if k == Parrot { -0.52 } else { -0.32 };
            s.flat(&[[-0.02, 0.0, -0.14], [-0.07, 0.0, long], [0.07, 0.0, long], [0.02, 0.0, -0.14]], if k == Eagle { WHITE } else { t }, Move::Still);
            s.wings(0.04, 0.01, &[[0.0, 0.12], [0.20, 0.17], [0.46, 0.08], [0.46, -0.02], [0.24, -0.10], [0.0, -0.08]], w, t);
        }
        Butterfly => {
            s.body(&[[0.20, 0.0, 0.01, 0.01], [0.0, 0.0, 0.03, 0.03], [-0.25, 0.0, 0.012, 0.012]], 5, Move::Still, |_, _, _| BLACK);
            // White wings; the instance gives the colour
            s.wings(0.02, 0.0, &[[0.0, 0.10], [0.36, 0.40], [0.48, 0.26], [0.34, 0.0], [0.0, 0.0]], WHITE, [0.34, 0.32, 0.34]);
            s.wings(0.02, -0.004, &[[0.0, 0.02], [0.32, -0.02], [0.34, -0.22], [0.14, -0.32], [0.0, -0.10]], [0.80, 0.80, 0.80], [0.5, 0.5, 0.5]);
        }
        Dragonfly => {
            s.body(&[[0.24, 0.0, 0.04, 0.035], [0.16, 0.0, 0.045, 0.04], [0.02, 0.0, 0.030, 0.030], [-0.10, 0.0, 0.014, 0.014], [-0.60, 0.0, 0.010, 0.010]], 6, Move::Still, |k, _, _| if k == 0 { [0.10, 0.40, 0.30] } else { [0.06, 0.34, 0.60] });
            s.wings(0.02, 0.02, &[[0.0, 0.14], [0.46, 0.22], [0.48, 0.13], [0.0, 0.08]], [0.72, 0.80, 0.84], [0.62, 0.72, 0.78]);
            s.wings(0.02, 0.02, &[[0.0, 0.05], [0.44, 0.04], [0.46, -0.07], [0.0, -0.02]], [0.72, 0.80, 0.84], [0.62, 0.72, 0.78]);
        }
        Bat => {
            s.body(&[[0.16, 0.02, 0.02, 0.02], [0.08, 0.0, 0.045, 0.045], [-0.12, 0.0, 0.02, 0.02]], 6, Move::Still, |_, _, _| [0.07, 0.05, 0.045]);
            s.wings(0.03, 0.0, &[[0.0, 0.08], [0.22, 0.16], [0.47, 0.04], [0.34, -0.04], [0.24, -0.12], [0.12, -0.06], [0.0, -0.12]], [0.085, 0.055, 0.050], [0.060, 0.040, 0.038]);
        }
        Sardine => s.fish(0.10, 0.055, 0.12, Move::Swim, [0.40, 0.46, 0.50], |_, up| if up > 0.4 { [0.07, 0.16, 0.24] } else { [0.72, 0.78, 0.82] }),
        Salmon => s.fish(0.14, 0.075, 0.13, Move::Swim, [0.36, 0.16, 0.12], |t, up| if t < 0.25 { [0.12, 0.18, 0.10] } else if up < -0.5 { [0.60, 0.42, 0.36] } else { [0.62, 0.10, 0.07] }),
        // White body for the colour of the instance, dark bars
        ReefFish => s.fish(0.20, 0.065, 0.17, Move::Swim, [0.80, 0.76, 0.60], |t, up| if (0.55..0.70).contains(&t) { [0.12, 0.11, 0.14] } else { mix([0.95, 0.93, 0.86], [0.70, 0.68, 0.70], up) }),
        AngelFish => {
            s.fish(0.33, 0.050, 0.20, Move::Swim, [0.92, 0.80, 0.20], |t, _| if [0.12, 0.45, 0.80].iter().any(|b: &f32| (t - b).abs() < 0.08) { BLACK } else { [0.92, 0.86, 0.60] });
            for e in [-1.0f32, 1.0] {
                s.flat(&[[0.0, e * 0.26, 0.16], [0.0, e * 0.62, -0.40], [0.0, e * 0.22, -0.18]], [0.86, 0.72, 0.18], Move::Swim);
            }
        }
        Clownfish => s.fish(0.19, 0.085, 0.13, Move::Swim, [0.80, 0.26, 0.03], |t, _| if [0.25, 0.55, 0.90].iter().any(|b: &f32| (t - b).abs() < 0.06) { WHITE } else { [0.90, 0.28, 0.03] }),
        Tuna => s.fish(0.145, 0.105, 0.19, Move::Swim, [0.60, 0.52, 0.10], |_, up| if up > 0.2 { [0.030, 0.070, 0.150] } else { [0.62, 0.66, 0.70] }),
        Swordfish => {
            s.fish(0.105, 0.075, 0.18, Move::Swim, [0.05, 0.08, 0.16], |_, up| if up > 0.0 { [0.05, 0.09, 0.19] } else { [0.56, 0.60, 0.64] });
            s.tube(&[([0.0, 0.0, 0.48], 0.018), ([0.0, 0.0, 0.92], 0.002)], 4, [0.09, 0.11, 0.18], [0.20, 0.22, 0.26], Move::Swim);
        }
        Shark | Hammerhead => {
            let (c, b) = ([0.20, 0.235, 0.265], [0.74, 0.76, 0.76]);
            s.fish(0.100, 0.085, 0.0, Move::Swim, c, |_, up| if up < -0.25 { b } else { c });
            s.flat(&[[0.0, 0.08, 0.10], [0.0, 0.21, -0.04], [0.0, 0.08, -0.05]], c, Move::Swim);
            s.flat(&[[0.0, 0.0, -0.39], [0.0, 0.19, -0.56], [0.0, 0.03, -0.46]], c, Move::Swim);
            s.flat(&[[0.0, 0.01, -0.39], [0.0, 0.02, -0.45], [0.0, -0.09, -0.49]], c, Move::Swim);
            for e in [-1.0f32, 1.0] {
                s.flat(&[[e * 0.07, -0.04, 0.20], [e * 0.25, -0.09, 0.05], [e * 0.07, -0.05, 0.10]], c, Move::Swim);
                if k == Hammerhead {
                    s.flat(&[[0.0, 0.01, 0.50], [e * 0.15, 0.01, 0.46], [e * 0.15, 0.01, 0.40], [0.0, 0.01, 0.38]], c, Move::Swim);
                    s.flat(&[[0.0, -0.01, 0.50], [e * 0.15, -0.01, 0.46], [e * 0.15, -0.01, 0.40], [0.0, -0.01, 0.38]], b, Move::Swim);
                }
            }
        }
        // One unit across
        Manta => {
            let (c, b) = ([0.045, 0.055, 0.075], [0.74, 0.76, 0.78]);
            s.body(&[[0.24, 0.0, 0.07, 0.03], [0.14, 0.0, 0.10, 0.055], [-0.05, 0.0, 0.10, 0.055], [-0.20, 0.0, 0.03, 0.02]], 8, Move::Still, |_, _, up| if up < 0.0 { b } else { c });
            for (y, col) in [(0.012f32, c), (-0.012, b)] {
                for e in [-1.0f32, 1.0] {
                    s.flat(&[[e * 0.08, y, 0.17], [e * 0.28, y, 0.12], [e * 0.50, y * 0.4, -0.04], [e * 0.26, y, -0.08], [e * 0.06, y, -0.17]], col, Move::Wing(0.08));
                }
            }
            s.tube(&[([0.0, 0.0, -0.18], 0.012), ([0.0, 0.0, -0.62], 0.002)], 4, c, c, Move::Still);
            for e in [-1.0f32, 1.0] {
                s.flat(&[[e * 0.05, 0.0, 0.22], [e * 0.09, -0.02, 0.33], [e * 0.08, 0.0, 0.20]], c, Move::Still);
            }
        }
        Turtle => {
            let skin = [0.24, 0.27, 0.13];
            s.ball([0.0, 0.03, 0.0], [0.33, 0.13, 0.40], 0.0, 2, [0.62, 0.56, 0.36], [0.20, 0.15, 0.07], Move::Still);
            for i in 0..11u32 {
                let (a, r) = (i as f32 * 2.4, 0.27 * (i as f32 / 11.0).sqrt());
                s.ball([a.cos() * r, 0.155 - r * r * 0.9, a.sin() * r * 1.2], [0.075, 0.012, 0.080], 0.0, 1, [0.32, 0.24, 0.10], [0.42, 0.33, 0.14], Move::Still);
            }
            s.tube(&[([0.0, 0.03, 0.36], 0.065), ([0.0, 0.04, 0.50], 0.070), ([0.0, 0.03, 0.58], 0.035)], 7, skin, skin, Move::Still);
            s.eyes(0.066, 0.055, 0.52, 0.014, Move::Still);
            for e in [-1.0f32, 1.0] {
                s.flat(&[[e * 0.24, 0.0, 0.26], [e * 0.50, 0.0, 0.22], [e * 0.66, 0.0, -0.02], [e * 0.44, 0.0, 0.06], [e * 0.24, 0.0, 0.12]], skin, Move::Wing(0.24));
                s.flat(&[[e * 0.18, 0.0, -0.30], [e * 0.32, 0.0, -0.46], [e * 0.20, 0.0, -0.50], [e * 0.10, 0.0, -0.36]], skin, Move::Still);
            }
        }
        Dolphin => {
            let (c, b) = ([0.19, 0.225, 0.265], [0.66, 0.68, 0.69]);
            s.whale(0.105, 0.0, 0.075, 0.09, |_, up| if up < -0.3 { b } else { c });
            s.tube(&[([0.0, -0.01, 0.47], 0.028), ([0.0, -0.015, 0.57], 0.012)], 6, c, c, Move::Porpoise);
        }
        Orca => s.whale(0.125, 0.12, 0.17, 0.11, |t, up| if up < -0.55 || (t > 0.18 && t < 0.32 && (0.0..0.45).contains(&up)) { WHITE } else { [0.018, 0.018, 0.022] }),
        Humpback => s.whale(0.115, 0.22, 0.020, 0.26, |t, up| if up < -0.5 && t < 0.6 { [0.52, 0.53, 0.54] } else { [0.055, 0.065, 0.080] }),
        SpermWhale => s.whale(0.105, 0.95, 0.012, 0.05, |t, up| if up < -0.8 && t < 0.3 { [0.40, 0.39, 0.38] } else { [0.105, 0.100, 0.105] }),
        Jellyfish | GlowJelly => {
            let glow = k == GlowJelly;
            let (lo, hi) = if glow { ([0.10, 0.30, 0.80], [0.30, 0.75, 0.95]) } else { ([0.74, 0.52, 0.66], [0.88, 0.80, 0.90]) };
            // Bell: half a ball, open below
            let n = 11;
            for j in 0..4 {
                for i in 0..n {
                    let p = |i: usize, j: usize| { let (sy, cy) = (j as f32 / 4.0 * 1.6).sin_cos(); let a = i as f32 / n as f32 * TAU; [a.cos() * sy * 0.34, 0.70 + cy * 0.28, a.sin() * sy * 0.34] };
                    // At the very top a quad has no width, and so no face
                    let quad = [p(i, j), p(i + 1, j), p(i + 1, j + 1), p(i, j + 1)];
                    s.flat(if j == 0 { &quad[1..] } else { &quad }, mix(hi, lo, j as f32 / 4.0 + 0.2 * (i % 2) as f32), if glow && i % 2 == 0 && j == 3 { Move::Glow(1.0) } else { Move::Pulse });
                }
            }
            for i in 0..9 {
                let a = i as f32 / 9.0 * TAU;
                let r = 0.29 - 0.12 * (i % 3) as f32;
                s.leaf([a.cos() * r, 0.68, a.sin() * r], a, 0.05, 0.030, -0.55 - 0.2 * rnd(i), 0.0, lo, hi, Move::Pulse);
            }
        }
        Octopus => {
            let c = [0.56, 0.20, 0.12];
            s.ball([0.0, 0.34, -0.10], [0.17, 0.20, 0.24], 0.05, 4, c, [0.68, 0.30, 0.18], Move::Pulse);
            s.eyes(0.13, 0.30, 0.09, 0.035, Move::Still);
            for i in 0..8u8 {
                let a = (i as f32 + 0.5) / 8.0 * TAU;
                let (x, z) = (a.cos(), a.sin());
                s.tube(&[([x * 0.10, 0.18, z * 0.10], 0.055), ([x * 0.28, 0.10, z * 0.28], 0.042), ([x * 0.44, 0.03, z * 0.42], 0.026), ([x * 0.50 - z * 0.08, 0.05, z * 0.50 + x * 0.08], 0.008)], 5, c, [0.76, 0.42, 0.30], Move::Leg(i % 4 + 1, 0.18));
            }
        }
        Squid => {
            let c = [0.62, 0.26, 0.24];
            s.body(&[[0.50, 0.0, 0.01, 0.01], [0.30, 0.0, 0.060, 0.060], [0.05, 0.0, 0.078, 0.078], [-0.08, 0.0, 0.062, 0.062], [-0.16, 0.0, 0.055, 0.055]], 9, Move::Swim, |k, i, _| mul(c, 0.85 + 0.3 * rnd((k * 9 + i) as u32)));
            for e in [-1.0f32, 1.0] {
                s.flat(&[[0.0, 0.0, 0.48], [e * 0.17, 0.0, 0.32], [e * 0.05, 0.0, 0.18]], c, Move::Swim);
            }
            s.eyes(0.060, 0.0, -0.12, 0.024, Move::Swim);
            for i in 0..8 {
                let a = i as f32 / 8.0 * TAU;
                s.tube(&[([a.cos() * 0.04, a.sin() * 0.04, -0.16], 0.015), ([a.cos() * 0.055, a.sin() * 0.055, -0.36], 0.010), ([a.cos() * 0.03, a.sin() * 0.03, -0.50], 0.002)], 4, c, [0.82, 0.50, 0.44], Move::Swim);
            }
        }
        Angler => {
            let c = [0.055, 0.040, 0.038];
            s.fish(0.27, 0.20, 0.14, Move::Swim, [0.09, 0.06, 0.055], |t, _| mul(c, 0.8 + t));
            for i in 0..8 {
                let x = (i as f32 - 3.5) * 0.04;
                s.flat(&[[x - 0.012, 0.03, 0.47 - x.abs() * 0.4], [x + 0.012, 0.03, 0.47 - x.abs() * 0.4], [x, -0.05, 0.50 - x.abs() * 0.4]], [0.80, 0.78, 0.66], Move::Swim);
            }
            s.tube(&[([0.0, 0.22, 0.24], 0.012), ([0.0, 0.44, 0.40], 0.008), ([0.0, 0.36, 0.60], 0.006)], 4, c, c, Move::Still);
            s.ball([0.0, 0.34, 0.62], [0.035; 3], 0.0, 1, [0.30, 0.95, 0.80], [0.60, 1.0, 0.90], Move::Glow(4.0));
        }
        // One unit high
        Seahorse => {
            let c = [0.82, 0.54, 0.14];
            s.tube(&[([0.0, 0.10, 0.08], 0.012), ([0.0, 0.02, 0.0], 0.020), ([0.0, 0.16, -0.10], 0.035), ([0.0, 0.42, -0.04], 0.075), ([0.0, 0.62, 0.06], 0.080), ([0.0, 0.80, 0.0], 0.045), ([0.0, 0.92, 0.04], 0.055)], 7, mul(c, 0.7), c, Move::Still);
            s.tube(&[([0.0, 0.92, 0.06], 0.040), ([0.0, 0.86, 0.24], 0.014)], 5, c, c, Move::Still);
            for i in 0..5 {
                s.flat(&[[0.0, 0.98 - 0.12 * i as f32, -0.02], [0.0, 1.04 - 0.12 * i as f32, -0.08], [0.0, 0.92 - 0.12 * i as f32, -0.04]], c, Move::Still);
            }
            s.flat(&[[0.0, 0.62, -0.02], [0.0, 0.66, -0.14], [0.0, 0.50, -0.15], [0.0, 0.46, -0.09]], [0.92, 0.76, 0.40], Move::Swim);
            s.eyes(0.052, 0.94, 0.07, 0.014, Move::Still);
        }
        Lobster => {
            let c = [0.30, 0.10, 0.06];
            s.body(&[[0.26, 0.12, 0.02, 0.02], [0.16, 0.13, 0.065, 0.065], [0.0, 0.13, 0.080, 0.075], [-0.14, 0.12, 0.070, 0.055], [-0.32, 0.08, 0.050, 0.035], [-0.40, 0.06, 0.03, 0.02]], 8, Move::Still, |k, _, _| mul(c, 1.0 + 0.4 * (k % 2) as f32));
            for e in [-1.0f32, 1.0] {
                s.tube(&[([e * 0.05, 0.12, 0.18], 0.020), ([e * 0.16, 0.12, 0.30], 0.022)], 5, c, c, Move::Still);
                s.ball([e * 0.15, 0.12, 0.42], [0.045, 0.030, 0.105], 0.0, 1, c, [0.46, 0.16, 0.08], Move::Still);
                s.tube(&[([e * 0.02, 0.16, 0.24], 0.006), ([e * 0.18, 0.34, 0.56], 0.002)], 3, c, c, Move::Still);
                s.flat(&[[0.0, 0.06, -0.38], [e * 0.12, 0.04, -0.52], [0.0, 0.05, -0.54]], c, Move::Still);
                for i in 0..3u8 {
                    let z = 0.08 - i as f32 * 0.07;
                    s.tube(&[([e * 0.06, 0.12, z], 0.012), ([e * 0.17, 0.14, z], 0.010), ([e * 0.22, 0.0, z], 0.005)], 3, c, c, Move::Leg((i + (e > 0.0) as u8 * 2) % 4 + 1, 0.1));
                }
            }
        }
        Oarfish => {
            let r: Vec<Ring> = (0..13).map(|i| { let t = i as f32 / 12.0; [0.5 - t, 0.0, 0.008 * (1.0 - t * 0.7), 0.035 * (1.0 - t * 0.8) * (t * 12.0).min(1.0) + 0.003] }).collect();
            s.body(&r, 6, Move::Swim, |k, _, _| if k % 2 == 0 { [0.72, 0.76, 0.80] } else { [0.56, 0.62, 0.68] });
            for i in 0..14 {
                let (z, h) = (0.47 - i as f32 * 0.065, if i < 3 { 0.13 } else { 0.055 });
                s.flat(&[[0.0, 0.02, z], [0.0, h, z - 0.02], [0.0, 0.015, z - 0.055]], [0.86, 0.12, 0.10], Move::Swim);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_kind_has_a_sound_mesh() {
        for (s, n) in [(flora(), Flora::ALL.len()), (beasts(), Beast::ALL.len()), (crate::wild_fine::flora(), Flora::ALL.len())] {
            assert_eq!(s.parts.len(), n);
            let verts = s.verts.len() / VERTEX_FLOATS;
            assert!(verts < 200_000, "{verts} vertices");
            assert!(s.verts.iter().all(|v| v.is_finite()));
            assert!(s.indices.iter().all(|i| (*i as usize) < verts));
            for (k, (_, n)) in s.parts.iter().enumerate() {
                assert!((30..45_000).contains(n), "kind {k} has {n} indices");
            }
            for v in s.verts.chunks_exact(VERTEX_FLOATS) {
                let l = (v[3] * v[3] + v[4] * v[4] + v[5] * v[5]).sqrt();
                assert!((l - 1.0).abs() < 0.02 || l < 0.02, "normal of length {l}");
                assert!(v[6..9].iter().all(|c| (0.0..=1.5).contains(c)));
            }
        }
    }
}
