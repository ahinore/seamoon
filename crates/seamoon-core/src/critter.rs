//! Birds, fish, whales, reptiles and the many without a backbone: what `creature` does not make. Bodies are lofts,
//! cross-sections along a line; feathers, fins and scutes are sheets of their own. Sizes are those of `wild_mesh`.

use crate::creature::curve;
use crate::skin::{add, cross, dot, len, mix, mix3, mul, smooth, sub, unit, P};
use crate::wild_mesh::Beast;

type Rgb = [f32; 3];

/// Place 3, normal 3, look 4 (open, material, limb, joint), colour 4 (w: by material), tiles 2.
pub const CRITTER_FLOATS: usize = 16;
pub const CRITTER_ROWS: usize = 20;

pub const FEATHER: f32 = 0.0;
pub const HORN: f32 = 1.0;
pub const REPTILE: f32 = 2.0;
pub const SCALE: f32 = 3.0;
pub const EYE: f32 = 4.0;
pub const SKIN: f32 = 5.0;
pub const SHELL: f32 = 6.0;
pub const FIN: f32 = 7.0;
pub const GLOW: f32 = 8.0;
pub const FUR: f32 = 9.0;
/// Clear: jellies and the wings of dragonflies; `w` is how much one sees of it.
pub const GLASS: f32 = 10.0;

const BODY: f32 = 0.0;
const NECK: f32 = 1.0;
const WING: f32 = 2.0;
const FLAP: f32 = 3.0;
const SOFT: f32 = 4.0;
/// Of the first pair, left; then right, then the next pair.
const LEG: f32 = 10.0;

const TAU: f32 = std::f32::consts::TAU;
const WHITE: Rgb = [0.80, 0.78, 0.74];
const BLACK: Rgb = [0.022, 0.021, 0.022];

pub struct Traits {
    /// Height of the hip of those that walk.
    pub hip: Option<f32>,
    pub size: f32,
    pub rows: [[f32; 4]; CRITTER_ROWS],
}

pub fn made(k: Beast) -> bool { !crate::creature::made(k) }

#[derive(Clone, Copy)]
struct V { p: P, c: Rgb, mat: f32, limb: f32, j: f32, o: f32, w: f32 }

fn v(p: P, c: Rgb, mat: f32) -> V { V { p, c, mat, limb: BODY, j: 0.0, o: 1.0, w: 0.0 } }

/// Where on a loft: share of its length, cosine and sine of the way around from the top.
struct Spot { t: f32, up: f32, side: f32, p: P, face: f32 }

struct Make {
    out: Vec<f32>,
    indices: Vec<u16>,
    q: f32,
    rows: [[f32; 4]; CRITTER_ROWS],
    hip: Option<f32>,
}

fn blend(a: Rgb, b: Rgb, t: f32) -> Rgb { mix3(a, b, t.clamp(0.0, 1.0)) }
fn rnd(n: usize) -> f32 {
    let mut x = (n as u32).wrapping_mul(0x9E37_79B9) ^ 0x5bd1_e995;
    x ^= x >> 15;
    x = x.wrapping_mul(0x85eb_ca6b);
    x ^= x >> 13;
    (x & 0xffff) as f32 / 65535.0
}

/// Rows read by their number.
fn read<const N: usize>(rows: &[[f32; N]], k: f32) -> [f32; N] {
    // `curve` wants the place in front
    let mut one = [[0.0; 7]; 24];
    for (i, r) in rows.iter().enumerate() {
        one[i][0] = i as f32;
        one[i][1..=N].copy_from_slice(r);
    }
    let c = curve(&one[..rows.len()], k.clamp(0.0, rows.len() as f32 - 1.0));
    std::array::from_fn(|i| c[i + 1])
}

/// Line of a body that lies along z, from `[z, y, half width, up, down]`.
fn lie(rows: &[[f32; 5]]) -> Vec<[f32; 6]> { rows.iter().map(|r| [0.0, r[1], r[0], r[2], r[3], r[4]]).collect() }

/// Middle, half width, up and down of such a body at `z`.
fn at_z(line: &[[f32; 6]], z: f32) -> [f32; 4] {
    let (mut a, mut b) = (0.0, line.len() as f32 - 1.0);
    for _ in 0..24 {
        let m = (a + b) * 0.5;
        if read(line, m)[2] < z { a = m } else { b = m }
    }
    let r = read(line, a);
    [r[1], r[3], r[4], r[5]]
}
/// Place on the skin of such a body, `a` around from the top, `off` outside of it.
fn on_skin(line: &[[f32; 6]], z: f32, a: f32, off: f32) -> P {
    let [y, w, u, d] = at_z(line, z);
    let (s, c) = a.sin_cos();
    [s * (w + off), y + c * (if c > 0.0 { u } else { d } + off), z]
}

impl Make {
    fn n(&self, full: usize, least: usize) -> usize { ((full as f32 * self.q).round() as usize).max(least) }

    /// Net of `rows + 1` by `cols + 1`; `f` gives a vertex and its tile. Round ones close at the last column.
    fn grid(&mut self, rows: usize, cols: usize, round: bool, twin: bool, f: &dyn Fn(usize, usize) -> (V, [f32; 2])) {
        let w = cols + 1;
        let all: Vec<(V, [f32; 2])> = (0..=rows).flat_map(|j| (0..=cols).map(move |i| (j, i))).map(|(j, i)| f(j, i)).collect();
        let mut n = vec![[0.0f32; 3]; all.len()];
        let mut faces: Vec<[usize; 3]> = Vec::with_capacity(rows * cols * 2);
        let mut face = |a: usize, b: usize, c: usize| {
            let m = cross(sub(all[b].0.p, all[a].0.p), sub(all[c].0.p, all[a].0.p));
            if len(m) > 1e-12 {
                faces.push([a, b, c]);
                [a, b, c].iter().for_each(|k| n[*k] = add(n[*k], m));
            }
        };
        for j in 0..rows {
            for i in 0..cols {
                let a = j * w + i;
                face(a, a + 1, a + w);
                face(a + 1, a + w + 1, a + w);
            }
        }
        if round {
            for j in 0..=rows {
                let s = add(n[j * w], n[j * w + cols]);
                (n[j * w], n[j * w + cols]) = (s, s);
            }
            for j in [0, rows] {
                // Ends that come to a point
                if len(sub(all[j * w].0.p, all[j * w + cols / 2].0.p)) < 1e-5 {
                    let s = (0..cols).fold([0.0; 3], |s, i| add(s, n[j * w + i]));
                    (0..=cols).for_each(|i| n[j * w + i] = s);
                }
            }
        }
        let mut turned = false;
        if round {
            let mut out = 0.0;
            for j in 1..rows.max(2) {
                let c = mul((0..cols).fold([0.0; 3], |s, i| add(s, all[j * w + i].0.p)), 1.0 / cols as f32);
                out += (0..cols).map(|i| dot(unit(n[j * w + i]), sub(all[j * w + i].0.p, c))).sum::<f32>();
            }
            turned = out < 0.0;
        }
        for side in [1.0f32, -1.0].into_iter().take(1 + twin as usize) {
            let first = self.out.len() / CRITTER_FLOATS;
            for (k, (v, t)) in all.iter().enumerate() {
                let m = mul(unit(n[k]), if turned { -1.0 } else { 1.0 });
                let limb = if v.limb >= LEG && side > 0.0 { v.limb + 1.0 } else { v.limb };
                self.out.extend_from_slice(&[side * v.p[0], v.p[1], v.p[2], side * m[0], m[1], m[2], v.o, v.mat, limb, v.j, v.c[0], v.c[1], v.c[2], v.w, t[0], t[1]]);
            }
            for f in &faces {
                let f = if turned != (side < 0.0) { [f[0], f[2], f[1]] } else { *f };
                self.indices.extend(f.map(|i| (first + i) as u16));
            }
        }
    }

    /// Skin around `line`: `[x, y, z, half width, up, down]` from one end to the other, usually from the tail to the head.
    /// `ends`: how far the round ends reach; `tiles`: feathers or scales around.
    fn loft(&mut self, line: &[[f32; 6]], n: [usize; 2], ends: [f32; 2], tiles: f32, twin: bool, f: &dyn Fn(&Spot, &mut V)) {
        let last = line.len() as f32 - 1.0;
        let run = sub([line[line.len() - 1][0], line[line.len() - 1][1], line[line.len() - 1][2]], [line[0][0], line[0][1], line[0][2]]);
        // Across: x, or for what runs aside, z
        let by = if run[0].abs() > run[1].hypot(run[2]) { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
        let (rows, cols, cap) = (self.n(n[0], (line.len() / 2).clamp(3, 8)), self.n(n[1], 5), self.n(5, 1));
        let mut at: Vec<(f32, f32, f32)> = (0..cap).map(|i| (0.0, (i as f32 / cap as f32 * TAU / 4.0).sin(), -1.0 + (1.0 - (i as f32 / cap as f32 * TAU / 4.0).cos()))).collect();
        at.extend((0..=rows).map(|i| (i as f32 / rows as f32, 1.0, 0.0)));
        at.extend((1..=cap).map(|i| { let a = i as f32 / cap as f32 * TAU / 4.0; (1.0, a.cos(), a.sin()) }));
        let frame = |t: f32| {
            let g = |t: f32| { let r = read(line, t * last); [r[0], r[1], r[2]] };
            let d = unit(sub(g((t + 0.012).min(1.0)), g((t - 0.012).max(0.0))));
            let side = unit(sub(by, mul(d, dot(by, d))));
            (d, side, cross(d, side))
        };
        let mut along = 0.0;
        let mut prev: Option<P> = None;
        let sections: Vec<([f32; 6], P, P, P, f32)> = at.iter().map(|(t, r, e)| {
            let mut s = read(line, t * last);
            let (d, side, up) = frame(*t);
            let c = add([s[0], s[1], s[2]], mul(d, if *e < 0.0 { *e * ends[0] } else { *e * ends[1] }));
            (s[0], s[1], s[2]) = (c[0], c[1], c[2]);
            let girth = TAU * (s[3] * (s[4] + s[5]) * 0.5).max(1e-8).sqrt();
            if let Some(p) = prev { along += len(sub(c, p)) * tiles / girth * 0.8 }
            prev = Some(c);
            for k in 3..6 { s[k] = (s[k] * r).max(0.0) }
            (s, d, side, up, along)
        }).collect();
        self.grid(at.len() - 1, cols, true, twin, &|j, i| {
            let (s, _, side, up, along) = &sections[j];
            let a = i as f32 / cols as f32 * TAU;
            // The seam is below
            let (sn, cs) = (a.sin(), -a.cos());
            let (sn, cs) = if i == cols { (0.0, -1.0) } else { (sn, cs) };
            let p = add([s[0], s[1], s[2]], add(mul(*side, sn * s[3]), mul(*up, cs * if cs > 0.0 { s[4] } else { s[5] })));
            let mut o = v(p, [0.5; 3], SKIN);
            f(&Spot { t: at[j].0, up: cs, side: sn, p, face: cs }, &mut o);
            (o, [i as f32 / cols as f32 * tiles, *along])
        });
    }

    /// Round rod through points with radii.
    fn rod(&mut self, path: &[(P, f32)], n: [usize; 2], twin: bool, f: &dyn Fn(&Spot, &mut V)) {
        let line: Vec<[f32; 6]> = path.iter().map(|(p, r)| [p[0], p[1], p[2], *r, *r, *r]).collect();
        let e = [path[0].1 * 0.8, path[path.len() - 1].1 * 0.8];
        self.loft(&line, n, e, 12.0, twin, f);
    }

    /// Flat limb with a round edge: `(place, half its width along the body, half its thickness)`.
    fn blade(&mut self, path: &[(P, f32, f32)], n: [usize; 2], twin: bool, f: &dyn Fn(&Spot, &mut V)) {
        let (rows, cols) = (self.n(n[0], 4), self.n(n[1], 6));
        let line: Vec<[f32; 5]> = path.iter().map(|(p, w, t)| [p[0], p[1], p[2], *w, *t]).collect();
        let last = line.len() as f32 - 1.0;
        self.grid(rows, cols, true, twin, &|j, i| {
            let t = j as f32 / rows as f32;
            let r = read(&line, t * last);
            let g = |t: f32| { let r = read(&line, t * last); [r[0], r[1], r[2]] };
            let d = unit(sub(g((t + 0.02).min(1.0)), g((t - 0.02).max(0.0))));
            let side = unit(sub([0.0, 0.0, 1.0], mul(d, d[2])));
            let up = cross(d, side);
            let a = if i == cols { 0.0 } else { i as f32 / cols as f32 * TAU };
            let (s, c) = a.sin_cos();
            // Thickest near the front edge
            let thick = r[4] * (1.0 + 0.45 * c);
            let k = if j == rows { 0.0 } else { 1.0 };
            let p = add([r[0], r[1], r[2]], add(mul(side, c * r[3].max(1e-4) * k), mul(up, s * thick.max(1e-4) * k)));
            let mut o = v(p, [0.5; 3], SKIN);
            f(&Spot { t, up: up[1] * s, side: c, p, face: up[0] * s }, &mut o);
            (o, [i as f32 / cols as f32 * 10.0, t * 8.0])
        });
    }

    /// Sheet between two lines of points; `f(along, out, vertex)`.
    fn sheet(&mut self, root: &[P], tip: &[P], n: [usize; 2], twin: bool, f: &dyn Fn(f32, f32, &mut V)) {
        let (cols, rows) = (self.n(n[0], 2), self.n(n[1], 2));
        self.grid(rows, cols, false, twin, &|j, i| {
            let (u, t) = (i as f32 / cols as f32, j as f32 / rows as f32);
            let (a, b) = (read(root, u * (root.len() - 1) as f32), read(tip, u * (tip.len() - 1) as f32));
            let mut o = v(mix3(a, b, t), [0.5; 3], FIN);
            o.o = u;
            o.j = t;
            o.limb = FLAP;
            f(u, t, &mut o);
            (o, [u, t])
        });
    }

    /// One feather from `root` along `dir`; `up` is the side one sees, `curl` how far the tip rises.
    #[allow(clippy::too_many_arguments)]
    fn feather(&mut self, root: P, dir: P, up: P, long: f32, wide: f32, curl: f32, twin: bool, f: &dyn Fn(f32, &mut V)) {
        let rows = self.n(7, 2);
        let d = unit(dir);
        let side = unit(cross(up, d));
        let up = cross(d, side);
        let tone = 0.90 + 0.2 * rnd(self.out.len());
        self.grid(rows, 2, false, twin, &|j, i| {
            let t = j as f32 / rows as f32;
            let x = i as f32 - 1.0;
            let w = wide * (0.45 + 0.55 * smooth(0.0, 0.35, t)) * (1.0 - smooth(0.72, 1.06, t)).max(0.04);
            let p = add(root, add(mul(d, t * long), add(mul(side, x * w * 0.5), mul(up, curl * t * t - x.abs() * wide * 0.10))));
            let mut o = v(p, [0.5; 3], FEATHER);
            o.w = 1.0;
            f(t, &mut o);
            o.c = mul(o.c, tone);
            (o, [x, t])
        });
    }

    /// `gaze`: where it looks.
    fn eyes(&mut self, c: P, r: f32, gaze: P, iris: Rgb, limb: f32, j: f32) {
        let g = unit(gaze);
        let (rows, cols) = (self.n(9, 4), self.n(12, 6));
        self.grid(rows, cols, true, true, &|k, i| {
            let (a, b) = (k as f32 / rows as f32 * TAU * 0.5, if i == cols { 0.0 } else { i as f32 / cols as f32 * TAU });
            let n = [a.sin() * b.sin(), a.cos(), a.sin() * b.cos()];
            let mut o = v(add(c, mul(n, r)), iris, EYE);
            (o.o, o.limb, o.j) = (dot(n, g), limb, j);
            (o, [0.0, 0.0])
        });
    }

    /// Leg of pair `i` with hip, knee and foot, `r` thick there and half way; `late`: when it steps.
    #[allow(clippy::too_many_arguments)]
    fn leg(&mut self, i: usize, hkf: [P; 3], r: [f32; 5], late: f32, aside: bool, tiles: f32, f: &dyn Fn(&Spot, &mut V)) {
        let [h, k, g] = hkf;
        self.rows[2 + i * 3] = [h[0], h[1], h[2], late];
        self.rows[3 + i * 3] = [k[0], k[1], k[2], 0.0];
        self.rows[4 + i * 3] = [g[0], g[1], g[2], aside as u8 as f32];
        let row = |p: P, r: f32| [p[0], p[1], p[2], r, r, r];
        let line = [row(h, r[0]), row(mix3(h, k, 0.5), r[1]), row(k, r[2]), row(mix3(k, g, 0.5), r[3]), row(g, r[4])];
        self.loft(&line, [22, 12], [r[0] * 0.8, r[4] * 0.6], tiles, true, &|s, o| {
            let t = s.t * 2.0;
            o.limb = LEG + i as f32 * 2.0;
            f(s, o);
            o.j = smooth(-0.15, 0.25, t) + smooth(0.8, 1.2, t) + smooth(1.85, 2.0, t);
        });
    }

    /// Toes from the foot of pair `i`: `(turn from ahead, length)`.
    fn toes(&mut self, i: usize, foot: P, r: f32, toes: &[(f32, f32)], c: Rgb, claw: Rgb, mat: f32) {
        for (a, l) in toes.iter().step_by(if self.q < 0.3 { 2 } else { 1 }) {
            let (s, k) = a.sin_cos();
            let at = |t: f32, y: f32| [foot[0] + s * l * t, y, foot[2] + k * l * t];
            self.rod(&[(at(0.0, foot[1]), r), (at(0.35, r * 1.25), r * 0.95), (at(0.75, r * 0.9), r * 0.8), (at(0.92, r * 0.8), r * 0.55), (at(1.08, r * 0.25), r * 0.10)], [9, 6], true, &|s, o| {
                (o.limb, o.j, o.mat, o.c) = (LEG + i as f32 * 2.0, 3.0, if s.t > 0.8 { HORN } else { mat }, if s.t > 0.8 { claw } else { c });
            });
        }
    }

    /// How far neck and head must turn for `tip` to come down to `floor`.
    fn feeds(&mut self, neck: [f32; 2], head: [f32; 2], tip: [f32; 2], floor: f32, most: f32) {
        let turn = |p: [f32; 2], o: [f32; 2], a: f32| {
            let (y, z) = (p[0] - o[0], p[1] - o[1]);
            [o[0] + y * a.cos() - z * a.sin(), o[1] + z * a.cos() + y * a.sin()]
        };
        let mut best = (f32::MAX, 0.0, 0.0);
        for i in 0..=60 {
            for j in 0..=40 {
                let (a, b) = (most * i as f32 / 60.0, -1.4 + 2.4 * j as f32 / 40.0);
                let p = turn(turn(tip, head, b), neck, a);
                let q = turn(head, neck, a);
                // The bill should point down, or a little ahead
                let way = (p[1] - q[1]).atan2(q[0] - p[0]);
                let e = (p[0] - floor).abs() * 8.0 + a * 0.05 + (way - 0.35).abs() * 0.12 + b.abs() * 0.06;
                if e < best.0 { best = (e, a, b) }
            }
        }
        self.rows[14] = [neck[0], neck[1], head[0], head[1]];
        self.rows[18] = [best.1, best.2, 0.0, 0.0];
    }
}

pub fn traits(k: Beast) -> Traits {
    let m = shape(k, 0.2);
    let size = m.out.chunks_exact(CRITTER_FLOATS).map(|v| len([v[0], v[1], v[2]])).fold(0.0, f32::max);
    Traits { hip: m.hip, size, rows: m.rows }
}

pub fn build(k: Beast, q: f32) -> (Vec<f32>, Vec<u16>) {
    let m = shape(k, q);
    (m.out, m.indices)
}

fn shape(k: Beast, q: f32) -> Make {
    let mut m = Make { out: Vec::new(), indices: Vec::new(), q, rows: [[0.0; 4]; CRITTER_ROWS], hip: None };
    use Beast::*;
    match k {
        Eagle | Parrot => flier(&mut m, k == Parrot),
        Bat => bat(&mut m),
        Butterfly => butterfly(&mut m),
        Dragonfly => dragonfly(&mut m),
        Ostrich | Heron | Flamingo => wader(&mut m, k),
        Penguin => penguin(&mut m),
        Seal => seal(&mut m),
        Crocodile => crocodile(&mut m),
        Lizard => lizard(&mut m),
        Tortoise => tortoise(&mut m),
        Turtle => turtle(&mut m),
        Frog => frog(&mut m),
        Crab => crab(&mut m),
        Lobster => lobster(&mut m),
        Jellyfish | GlowJelly => jelly(&mut m, k == GlowJelly),
        Octopus => octopus(&mut m),
        Squid => squid(&mut m),
        Manta => manta(&mut m),
        Seahorse => seahorse(&mut m),
        Oarfish => oarfish(&mut m),
        Shark | Hammerhead => shark(&mut m, k == Hammerhead),
        Dolphin | Orca | Humpback | SpermWhale => whale(&mut m, k),
        _ => fish(&mut m, k),
    }
    m
}

/// How a kind moves: see `critterPose`.
const SWIM: f32 = 1.0;
const PORPOISE: f32 = 2.0;
const PULSE: f32 = 3.0;
const CREEP: f32 = 4.0;
const HOP: f32 = 5.0;
const STRUT: f32 = 6.0;
const WADDLE: f32 = 7.0;
const HAUL: f32 = 8.0;
const FLY: f32 = 9.0;
const SCUTTLE: f32 = 10.0;
const HANG: f32 = 11.0;

// ------------------------------------------------------------------------------------------------------------- birds

fn flier(m: &mut Make, parrot: bool) {
    m.rows[0] = [FLY, 0.0, 0.4, 0.0];
    let (coat, light, dark, head, tail_c, bill_c) = if parrot {
        ([0.62, 0.030, 0.022], [0.70, 0.40, 0.030], [0.030, 0.12, 0.50], [0.62, 0.030, 0.022], [0.50, 0.030, 0.05], [0.62, 0.58, 0.50])
    } else {
        ([0.075, 0.046, 0.028], [0.15, 0.095, 0.058], [0.030, 0.021, 0.016], WHITE, WHITE, [0.74, 0.46, 0.05])
    };
    let big = if parrot { 1.12 } else { 1.0 };
    let line = lie(&[[-0.165, 0.004, 0.014, 0.010, 0.010], [-0.10, 0.0, 0.034, 0.026, 0.030], [-0.02, -0.002, 0.049, 0.040, 0.046], [0.07, 0.0, 0.052, 0.042, 0.050], [0.125, 0.006, 0.040, 0.036, 0.040], [0.160, 0.012, 0.030, 0.029, 0.029], [0.192, 0.015, 0.029 * big, 0.028 * big, 0.027 * big], [0.215, 0.012, 0.021 * big, 0.021 * big, 0.020 * big]]);
    m.loft(&line, [44, 28], [0.012, 0.012], 26.0, false, &|s, o| {
        o.mat = FEATHER;
        let z = s.p[2];
        o.c = blend(coat, mul(light, 0.9), smooth(0.2, -0.8, s.up) * if parrot { 0.0 } else { 0.5 });
        o.c = blend(o.c, head, smooth(0.118, 0.150, z + 0.012 * s.side.abs()));
        if parrot {
            o.c = blend(o.c, [0.72, 0.68, 0.62], smooth(0.185, 0.195, z) * smooth(0.45, 0.75, s.side.abs()) * smooth(0.6, 0.2, s.up));
        } else {
            o.c = blend(o.c, tail_c, smooth(-0.115, -0.150, z));
        }
        (o.limb, o.j) = (NECK, smooth(0.09, 0.17, z) * 1.0);
    });
    m.rows[14] = [0.004, 0.10, 0.014, 0.17];
    // Bill: hooked, the nose skin at its root
    let (hook, deep) = if parrot { (0.030, 0.019) } else { (0.016, 0.011) };
    m.loft(&[[0.0, 0.010, 0.212, 0.012, deep, deep * 0.7], [0.0, 0.010, 0.232, 0.010, deep * 0.9, deep * 0.55], [0.0, 0.003, 0.250, 0.007, 0.010, 0.006], [0.0, 0.003 - hook * 0.5, 0.262, 0.0035, 0.006, 0.004], [0.0, 0.003 - hook, 0.260, 0.001, 0.0015, 0.001]], [16, 12], [0.0, 0.0], 8.0, false, &|_, o| {
        (o.c, o.mat, o.limb, o.j) = (bill_c, HORN, NECK, 1.0);
    });
    m.rod(&[([0.0, -0.002, 0.212], 0.009), ([0.0, -0.008, 0.234], 0.006), ([0.0, -0.010, 0.246], 0.002)], [6, 8], false, &|_, o| (o.c, o.mat, o.limb, o.j) = (if parrot { BLACK } else { mul(bill_c, 0.8) }, HORN, NECK, 1.0));
    m.eyes([0.0225 * big, 0.022, 0.200], 0.0068, [0.92, 0.12, 0.36], if parrot { [0.60, 0.55, 0.25] } else { [0.70, 0.50, 0.08] }, NECK, 1.0);
    // Tail
    let n = m.n(12, 5);
    for i in 0..n {
        let x = i as f32 / (n - 1) as f32 * 2.0 - 1.0;
        let a = x * if parrot { 0.20 } else { 0.42 };
        let long = if parrot { 0.16 + 0.34 * (1.0 - x.abs()).powf(1.3) } else { 0.165 - 0.02 * x * x };
        let w = if parrot { 0.028 } else { 0.034 } * 12.0 / n as f32;
        m.feather([x * 0.010, 0.004 - 0.004 * x.abs(), -0.140], [a.sin(), 0.02, -a.cos()], [0.0, 1.0, 0.0], long, w, 0.004, false, &|t, o| {
            o.c = if parrot { blend(tail_c, dark, smooth(0.35, 0.85, t + 0.3 * x.abs())) } else { blend(tail_c, [0.55, 0.50, 0.44], 0.25 * t) };
        });
    }
    // Feet, drawn up under the tail
    if !parrot {
        m.rod(&[([0.020, -0.026, -0.02], 0.015), ([0.020, -0.034, -0.06], 0.010), ([0.018, -0.034, -0.085], 0.005), ([0.018, -0.036, -0.112], 0.006)], [8, 7], true, &|s, o| {
            (o.c, o.mat) = if s.t < 0.5 { (coat, FEATHER) } else { ([0.62, 0.42, 0.07], REPTILE) };
        });
    }
    // Arm and hand under the coverts
    let hinge = [0.030, 0.012, 0.075];
    m.rows[15] = [hinge[0], hinge[1], hinge[2], 0.20];
    m.rows[16] = if parrot { [0.62, 0.10, 0.0, 0.5] } else { [0.50, 0.10, 0.9, 0.45] };
    m.loft(&[[0.020, 0.012, 0.060, 0.062, 0.016, 0.014], [0.09, 0.016, 0.066, 0.064, 0.015, 0.011], [0.16, 0.018, 0.084, 0.060, 0.012, 0.009], [0.23, 0.018, 0.106, 0.048, 0.010, 0.007], [0.30, 0.017, 0.098, 0.036, 0.007, 0.005], [0.365, 0.016, 0.074, 0.020, 0.004, 0.003]], [30, 16], [0.0, 0.018], 40.0, true, &|s, o| {
        (o.mat, o.limb) = (FEATHER, WING);
        let back = smooth(0.2, -0.9, s.side);
        o.c = if parrot { blend(coat, light, back) } else { blend(coat, light, back * 0.7) };
        // Dark below at the wrist
        if s.up < 0.0 { o.c = blend(o.c, if parrot { light } else { dark }, 0.5) }
    });
    let wing = |o: &mut V| { o.limb = WING; };
    let n = m.n(11, 5);
    for i in 0..n {
        let t = (i as f32 + 0.5) / n as f32;
        let x = mix(0.045, 0.235, t);
        m.feather([x, 0.013 - 0.0006 * i as f32, mix(0.045, 0.082, t)], [0.10 + 0.22 * t, -0.02, -1.0], [0.0, 1.0, 0.0], mix(0.150, 0.175, t), 0.032 * 11.0 / n as f32, -0.006, true, &|t, o| {
            wing(o);
            o.c = if parrot { blend(light, dark, smooth(0.30, 0.55, t)) } else { blend(light, dark, 0.55 + 0.35 * t) };
        });
    }
    let n = m.n(10, 5);
    for i in 0..n {
        let t = i as f32 / (n - 1) as f32;
        let a = 0.30 + 1.16 * t.powf(0.9);
        let x = mix(0.245, 0.368, t);
        let long = if parrot { mix(0.175, 0.135, t * t) } else { mix(0.180, 0.150, (t - 0.45).abs() * 1.8) };
        m.feather([x, 0.015, mix(0.088, 0.075, t)], [a.sin(), 0.02, -a.cos()], [0.0, 1.0, 0.0], long, if parrot { 0.034 } else { 0.028 } * 10.0 / n as f32, 0.022, true, &|t, o| {
            wing(o);
            o.c = blend(if parrot { [0.05, 0.20, 0.55] } else { light }, dark, 0.4 + 0.7 * t);
        });
    }
}

fn bat(m: &mut Make) {
    m.rows[0] = [FLY, 0.0, 0.3, 0.0];
    let fur = [0.085, 0.050, 0.032];
    let line = lie(&[[-0.13, -0.004, 0.012, 0.012, 0.012], [-0.07, 0.0, 0.032, 0.030, 0.032], [0.02, 0.0, 0.042, 0.038, 0.042], [0.075, 0.008, 0.033, 0.030, 0.030], [0.115, 0.018, 0.028, 0.029, 0.026], [0.148, 0.014, 0.013, 0.013, 0.012]]);
    m.loft(&line, [28, 20], [0.010, 0.008], 10.0, false, &|s, o| (o.c, o.mat) = (blend(fur, [0.040, 0.024, 0.020], smooth(0.135, 0.150, s.p[2])), FUR));
    m.eyes([0.0185, 0.026, 0.128], 0.0052, [0.7, 0.2, 0.7], [0.03, 0.02, 0.015], BODY, 0.0);
    // Ears
    m.sheet(&[[0.004, 0.036, 0.118], [0.014, 0.042, 0.122], [0.024, 0.034, 0.108]], &[[0.012, 0.085, 0.112], [0.018, 0.094, 0.112], [0.024, 0.086, 0.106]], [6, 6], true, &|u, t, o| {
        o.limb = BODY;
        let w = 1.0 - 0.75 * t * t;
        let mid = mix3([0.014, 0.040, 0.116], [0.018, 0.092, 0.110], t);
        o.p = add(mid, mul(sub(o.p, mid), w));
        o.p[2] -= 0.010 * (1.0 - (2.0 * u - 1.0).powi(2)) * (1.0 - t);
        (o.c, o.w) = ([0.050, 0.030, 0.026], 0.0);
    });
    m.rows[15] = [0.030, 0.006, 0.03, 0.20];
    m.rows[16] = [0.75, 0.10, 0.0, 0.7];
    // The skin between the fingers, hollow between their tips
    let front = [[0.026, 0.006, 0.055], [0.12, 0.008, 0.075], [0.21, 0.010, 0.125], [0.32, 0.008, 0.105], [0.42, 0.006, 0.060], [0.500, 0.004, -0.015]];
    let back = [[0.026, -0.002, -0.115], [0.11, -0.004, -0.125], [0.20, -0.002, -0.135], [0.30, 0.0, -0.115], [0.40, 0.002, -0.080], [0.500, 0.004, -0.016]];
    m.sheet(&front, &back, [40, 10], true, &|u, t, o| {
        o.limb = WING;
        let bay = ((u * 5.0).fract() * std::f32::consts::PI).sin();
        o.p[2] += 0.042 * bay * t * t * (1.0 - 0.3 * u);
        o.p[1] -= 0.012 * bay * t * (1.0 - t) * 4.0 * 0.5;
        (o.c, o.o, o.w) = ([0.045, 0.026, 0.024], (u * 5.0).fract(), 0.35);
    });
    for (k, u) in [0.42f32, 0.60, 0.80, 1.0].iter().enumerate() {
        let a = read(&front, 2.0);
        let b = read(&back, u * 5.0);
        m.rod(&[(a, 0.0036), (add(mix3(a, b, 0.55), [0.012 * k as f32, 0.006, 0.02 * (k as f32 * 0.8).min(2.0)]), 0.0026), (b, 0.0010)], [8, 5], true, &|_, o| (o.c, o.mat, o.limb) = ([0.075, 0.042, 0.034], SKIN, WING));
    }
    m.rod(&[([0.026, 0.006, 0.055], 0.010), ([0.12, 0.008, 0.075], 0.0062), ([0.21, 0.010, 0.125], 0.0048), ([0.216, 0.012, 0.145], 0.0015)], [14, 7], true, &|s, o| (o.c, o.mat, o.limb) = (if s.t < 0.3 { fur } else { [0.075, 0.042, 0.034] }, if s.t < 0.3 { FUR } else { SKIN }, WING));
}

/// Wing of an insect: a fan from the root whose rim is `rim`, `(ahead of straight out, length)`.
fn fan(m: &mut Make, root: P, rim: &[[f32; 2]], n: [usize; 2], f: &dyn Fn(f32, f32, &mut V)) {
    let (cols, rows) = (m.n(n[0], 6), m.n(n[1], 3));
    m.grid(rows, cols, false, true, &|j, i| {
        let (u, t) = (i as f32 / cols as f32, j as f32 / rows as f32);
        let [a, l] = read(rim, u * (rim.len() - 1) as f32);
        let mut o = v([root[0] + a.cos() * l * t, root[1] + 0.015 * t * (1.0 - t), root[2] + a.sin() * l * t], [0.5; 3], FIN);
        (o.limb, o.o, o.j) = (WING, u, t);
        f(u, t, &mut o);
        (o, [u, t])
    });
}

fn butterfly(m: &mut Make) {
    m.rows[0] = [FLY, 0.0, 0.4, 0.0];
    let dark = [0.030, 0.024, 0.022];
    let line = lie(&[[-0.24, -0.01, 0.010, 0.010, 0.010], [-0.12, 0.0, 0.022, 0.022, 0.022], [-0.02, 0.0, 0.016, 0.016, 0.016], [0.06, 0.004, 0.034, 0.034, 0.032], [0.13, 0.004, 0.026, 0.026, 0.026], [0.17, 0.004, 0.022, 0.022, 0.022]]);
    m.loft(&line, [22, 12], [0.01, 0.015], 8.0, false, &|_, o| (o.c, o.mat) = (dark, FUR));
    m.eyes([0.017, 0.010, 0.175], 0.013, [0.8, 0.2, 0.5], [0.05, 0.035, 0.03], BODY, 0.0);
    m.rod(&[([0.008, 0.018, 0.185], 0.0022), ([0.045, 0.045, 0.27], 0.0018), ([0.085, 0.055, 0.36], 0.0018), ([0.092, 0.056, 0.375], 0.0045)], [8, 4], true, &|_, o| (o.c, o.mat) = (dark, HORN));
    m.rows[15] = [0.018, 0.008, 0.05, 0.25];
    m.rows[16] = [1.05, 0.25, 0.25, 0.25];
    let eye_spot = |u: f32, t: f32, at: [f32; 2], r: f32| smooth(r, r * 0.55, ((u - at[0]) * 1.0).hypot((t - at[1]) * 0.9));
    fan(m, [0.018, 0.012, 0.075], &[[-0.18, 0.30], [0.04, 0.42], [0.28, 0.485], [0.55, 0.53], [0.74, 0.55], [0.86, 0.48], [0.98, 0.28]], [30, 22], &|u, t, o| {
        o.c = blend(WHITE, [0.95, 0.92, 0.80], t);
        let edge = 0.80 - 0.10 * (u * 40.0).sin().abs() - 0.14 * smooth(0.6, 0.9, u);
        o.c = blend(o.c, dark, smooth(edge, edge + 0.05, t).max(smooth(0.95, 1.0, u)));
        for k in 0..4 {
            o.c = blend(o.c, WHITE, eye_spot(u, t, [0.18 + 0.19 * k as f32, 0.90], 0.05) * 0.9);
        }
        o.w = 0.2;
    });
    fan(m, [0.018, 0.004, 0.045], &[[-0.02, 0.22], [-0.24, 0.36], [-0.52, 0.41], [-0.86, 0.42], [-1.12, 0.38], [-1.28, 0.28], [-1.40, 0.14]], [28, 20], &|u, t, o| {
        o.p[0] = o.p[0].max(0.012);
        o.c = mul(WHITE, 0.92);
        o.c = blend(o.c, dark, smooth(0.86, 0.91, t + 0.04 * (u * 34.0).sin()));
        o.c = blend(o.c, [0.10, 0.05, 0.05], eye_spot(u, t, [0.62, 0.70], 0.10));
        o.c = blend(o.c, WHITE, eye_spot(u, t, [0.61, 0.71], 0.035));
        o.w = 0.2;
    });
}

fn dragonfly(m: &mut Make) {
    m.rows[0] = [FLY, 0.0, 0.4, 0.0];
    let (blue, dark) = ([0.045, 0.24, 0.42], [0.020, 0.026, 0.030]);
    let line = lie(&[[-0.60, -0.01, 0.016, 0.012, 0.012], [-0.50, -0.004, 0.018, 0.013, 0.013], [-0.30, 0.006, 0.013, 0.012, 0.012], [-0.12, 0.004, 0.014, 0.015, 0.015], [-0.03, 0.004, 0.032, 0.036, 0.036], [0.07, 0.006, 0.040, 0.046, 0.044], [0.14, 0.004, 0.026, 0.028, 0.030], [0.17, 0.0, 0.016, 0.016, 0.016]]);
    m.loft(&line, [46, 14], [0.01, 0.0], 8.0, false, &|s, o| {
        let ring = if s.p[2] < -0.10 { smooth(0.72, 0.9, ((s.p[2] + 0.62) * 13.0).fract()) } else { smooth(0.3, -0.1, (s.p[2] * 30.0 + s.side * 3.0).sin()) * 0.9 };
        (o.c, o.mat) = (blend(blue, dark, ring), HORN);
    });
    m.loft(&lie(&[[0.165, 0.004, 0.030, 0.026, 0.026], [0.19, 0.006, 0.046, 0.034, 0.034], [0.215, 0.0, 0.030, 0.026, 0.030]]), [6, 12], [0.012, 0.012], 8.0, false, &|_, o| (o.c, o.mat) = (blend(blue, dark, 0.4), HORN));
    m.eyes([0.030, 0.014, 0.196], 0.030, [0.7, 0.5, 0.5], [0.05, 0.22, 0.14], BODY, 0.0);
    m.rows[15] = [0.020, 0.036, 0.08, 0.30];
    m.rows[16] = [0.42, 0.06, 0.0, 0.1];
    for (z, rim) in [(0.095f32, [[0.02f32, 0.20f32], [0.03, 0.44], [0.10, 0.478], [0.19, 0.470], [0.22, 0.30]]), (0.030, [[-0.42, 0.15], [-0.24, 0.40], [-0.10, 0.465], [0.02, 0.466], [0.05, 0.30]])] {
        fan(m, [0.020, 0.038, z], &rim, [16, 14], &|u, t, o| {
            (o.mat, o.c, o.w) = (GLASS, [0.50, 0.58, 0.60], 0.55);
            if u > 0.72 && (0.84..0.95).contains(&t) { (o.c, o.w) = ([0.05, 0.03, 0.02], 1.0) }
        });
    }
    for i in 0..3 {
        let z = 0.12 - 0.03 * i as f32;
        m.rod(&[([0.018, -0.030, z], 0.0045), ([0.048, -0.062, z + 0.03], 0.0035), ([0.030, -0.095, z - 0.02], 0.0015)], [6, 4], true, &|_, o| (o.c, o.mat) = (dark, HORN));
    }
}

fn wader(m: &mut Make, k: Beast) {
    let ostrich = k == Beast::Ostrich;
    // Trunk and neck in one, from the tail to the brow: y, z, half width, back, front
    let (line, neck, coat, neck_c, belly): (Vec<[f32; 6]>, [f32; 4], Rgb, Rgb, Rgb) = match k {
        Beast::Ostrich => (vec![
            [0.0, 1.30, -0.56, 0.05, 0.05, 0.05], [0.0, 1.29, -0.42, 0.19, 0.16, 0.17], [0.0, 1.24, -0.15, 0.29, 0.25, 0.27], [0.0, 1.22, 0.12, 0.27, 0.24, 0.27], [0.0, 1.26, 0.32, 0.17, 0.17, 0.18],
            [0.0, 1.38, 0.45, 0.080, 0.085, 0.085], [0.0, 1.56, 0.51, 0.050, 0.052, 0.050], [0.0, 1.80, 0.52, 0.038, 0.040, 0.038], [0.0, 2.05, 0.515, 0.034, 0.036, 0.034], [0.0, 2.20, 0.525, 0.036, 0.040, 0.036], [0.0, 2.265, 0.565, 0.047, 0.045, 0.042], [0.0, 2.265, 0.620, 0.036, 0.032, 0.030],
        ], [1.30, 0.36, 2.22, 0.53], [0.020, 0.018, 0.018], [0.40, 0.29, 0.235], [0.026, 0.022, 0.021]),
        Beast::Flamingo => (vec![
            [0.0, 0.83, -0.30, 0.020, 0.018, 0.018], [0.0, 0.83, -0.21, 0.070, 0.060, 0.060], [0.0, 0.83, -0.05, 0.108, 0.098, 0.105], [0.0, 0.85, 0.08, 0.098, 0.088, 0.098], [0.0, 0.90, 0.175, 0.055, 0.055, 0.058],
            [0.0, 0.985, 0.232, 0.030, 0.031, 0.031], [0.0, 1.09, 0.250, 0.0225, 0.0235, 0.0235], [0.0, 1.20, 0.215, 0.020, 0.021, 0.021], [0.0, 1.31, 0.185, 0.019, 0.020, 0.020], [0.0, 1.40, 0.205, 0.0195, 0.021, 0.020], [0.0, 1.445, 0.250, 0.024, 0.025, 0.023], [0.0, 1.430, 0.292, 0.023, 0.023, 0.022],
        ], [0.90, 0.15, 1.41, 0.215], [0.74, 0.27, 0.25], [0.78, 0.34, 0.32], [0.80, 0.42, 0.40]),
        _ => (vec![
            [0.0, 0.62, -0.33, 0.015, 0.013, 0.013], [0.0, 0.63, -0.22, 0.050, 0.042, 0.042], [0.0, 0.64, -0.05, 0.078, 0.070, 0.076], [0.0, 0.665, 0.07, 0.068, 0.062, 0.070], [0.0, 0.71, 0.15, 0.040, 0.040, 0.043],
            [0.0, 0.775, 0.205, 0.024, 0.025, 0.025], [0.0, 0.855, 0.232, 0.018, 0.019, 0.019], [0.0, 0.930, 0.205, 0.0155, 0.0165, 0.0165], [0.0, 1.005, 0.170, 0.0150, 0.016, 0.016], [0.0, 1.062, 0.182, 0.0175, 0.018, 0.018], [0.0, 1.085, 0.222, 0.0215, 0.021, 0.021], [0.0, 1.080, 0.262, 0.017, 0.016, 0.016],
        ], [0.70, 0.13, 1.06, 0.185], [0.33, 0.37, 0.42], [0.66, 0.66, 0.65], [0.62, 0.62, 0.62]),
    };
    let heron = k == Beast::Heron;
    let hip = if ostrich { 1.12 } else if heron { 0.56 } else { 0.76 };
    m.hip = Some(hip);
    m.rows[0] = [STRUT, hip, 1.0, 0.0];
    m.rows[1] = [0.60, 0.46 * hip, 0.14 * hip, 0.0];
    let base = neck[0];
    m.loft(&line, [92, 30], [0.02, if ostrich { 0.018 } else { 0.012 }], 34.0, false, &|s, o| {
        let i = s.t * 11.0;
        let n = smooth(3.4, 5.4, i);
        o.mat = if ostrich && i > 4.9 { SKIN } else { FEATHER };
        o.c = blend(blend(coat, belly, smooth(0.0, -0.7, s.up)), neck_c, n);
        if heron {
            // Black stripes down the front of the neck and behind the eye
            o.c = blend(o.c, BLACK, smooth(-0.80, -0.92, s.up) * smooth(4.0, 5.0, i) * smooth(9.2, 8.6, i) * (0.6 + 0.4 * (i * 19.0).sin()));
            o.c = blend(o.c, BLACK, smooth(9.3, 10.0, i) * smooth(0.75, 0.45, s.up.abs() + (s.side.abs() - 0.8).abs()) * step(s.up, 0.1));
        }
        if ostrich {
            o.w = if i > 4.9 { 0.6 } else { 0.0 };
            o.c = blend(o.c, [0.10, 0.075, 0.06], 0.35 * smooth(9.5, 10.5, i) * smooth(0.0, 0.8, s.up));
        }
        (o.limb, o.j) = if i > 3.2 { (NECK, smooth(3.2, 8.4, i) + smooth(8.4, 9.8, i)) } else { (BODY, 0.0) };
        let _ = base;
    });
    let head = |c: Rgb, mat: f32| move |_: &Spot, o: &mut V| (o.c, o.mat, o.limb, o.j) = (c, mat, NECK, 2.0);
    let tip;
    match k {
        Beast::Ostrich => {
            m.loft(&[[0.0, 2.262, 0.615, 0.034, 0.018, 0.010], [0.0, 2.255, 0.665, 0.028, 0.014, 0.008], [0.0, 2.245, 0.705, 0.015, 0.009, 0.006]], [8, 14], [0.0, 0.012], 8.0, false, &head([0.42, 0.28, 0.20], HORN));
            m.loft(&[[0.0, 2.246, 0.605, 0.033, 0.006, 0.014], [0.0, 2.241, 0.660, 0.026, 0.005, 0.009], [0.0, 2.236, 0.698, 0.013, 0.004, 0.006]], [8, 12], [0.0, 0.008], 8.0, false, &head([0.36, 0.23, 0.17], HORN));
            m.eyes([0.040, 2.280, 0.585], 0.019, [0.93, 0.05, 0.30], [0.060, 0.030, 0.016], NECK, 2.0);
            tip = [2.24, 0.71];
        }
        Beast::Flamingo => {
            // The bill bends down in the middle
            m.loft(&[[0.0, 1.428, 0.290, 0.019, 0.014, 0.010], [0.0, 1.425, 0.325, 0.016, 0.012, 0.009], [0.0, 1.408, 0.358, 0.014, 0.012, 0.010], [0.0, 1.372, 0.380, 0.011, 0.010, 0.009], [0.0, 1.335, 0.386, 0.005, 0.005, 0.005]], [18, 12], [0.0, 0.004], 8.0, false, &|s, o| {
                (o.c, o.mat, o.limb, o.j) = (blend([0.72, 0.52, 0.46], BLACK, smooth(0.58, 0.68, s.t)), HORN, NECK, 2.0);
            });
            m.eyes([0.0195, 1.445, 0.272], 0.0062, [0.93, 0.1, 0.32], [0.66, 0.55, 0.14], NECK, 2.0);
            tip = [1.33, 0.386];
        }
        _ => {
            m.loft(&[[0.0, 1.080, 0.258, 0.0125, 0.010, 0.006], [0.0, 1.074, 0.310, 0.0085, 0.007, 0.004], [0.0, 1.064, 0.370, 0.0045, 0.0045, 0.003], [0.0, 1.058, 0.415, 0.0015, 0.0015, 0.001]], [12, 10], [0.0, 0.004], 8.0, false, &head([0.62, 0.42, 0.09], HORN));
            m.loft(&[[0.0, 1.069, 0.252, 0.0120, 0.003, 0.007], [0.0, 1.066, 0.310, 0.0075, 0.002, 0.005], [0.0, 1.060, 0.405, 0.0015, 0.001, 0.001]], [8, 8], [0.0, 0.003], 8.0, false, &head([0.54, 0.35, 0.08], HORN));
            m.eyes([0.0175, 1.091, 0.240], 0.0056, [0.93, 0.1, 0.32], [0.70, 0.55, 0.08], NECK, 2.0);
            // Plumes behind the head and on the breast
            for i in 0..2 {
                m.feather([0.004 + 0.004 * i as f32, 1.090, 0.185], [0.05, -0.35 - 0.1 * i as f32, -1.0], [0.3, 1.0, 0.0], 0.13, 0.007, -0.02, true, &|_, o| (o.c, o.limb, o.j) = (BLACK, NECK, 2.0));
            }
            for i in 0..m.n(9, 3) {
                let a = (rnd(i + 7) - 0.5) * 1.6;
                m.feather([a.sin() * 0.030, 0.75 + 0.05 * rnd(i), 0.215], [a.sin() * 0.3, -1.0, -0.25 + 0.15 * rnd(i + 40)], [0.0, 0.0, 1.0], 0.12, 0.012, 0.01, false, &|_, o| (o.c, o.limb, o.j) = (WHITE, NECK, 0.25));
            }
            tip = [1.058, 0.417];
        }
    }
    m.feeds([neck[0], neck[1]], [neck[2], neck[3]], tip, if ostrich { 0.04 } else { -0.03 }, 2.7);
    // Folded wings: coverts, then the long feathers one over the other
    let s = if ostrich { [0.27, 1.24, 0.24, -0.38, 0.17] } else if heron { [0.070, 0.660, 0.10, -0.24, 0.050] } else { [0.098, 0.855, 0.11, -0.20, 0.070] };
    let wing_c: Rgb = if ostrich { [0.022, 0.020, 0.020] } else if heron { [0.27, 0.31, 0.36] } else { [0.78, 0.22, 0.20] };
    m.loft(&[[s[0] * 0.80, s[1] + 0.02 * s[4], s[3], s[4] * 0.10, s[4] * 0.35, s[4] * 0.40], [s[0] * 0.98, s[1] + 0.2 * s[4], mix(s[3], s[2], 0.35), s[4] * 0.20, s[4] * 0.85, s[4] * 0.85], [s[0] * 1.02, s[1] + 0.25 * s[4], mix(s[3], s[2], 0.72), s[4] * 0.24, s[4] * 0.95, s[4] * 0.85], [s[0] * 0.80, s[1] + 0.3 * s[4], s[2], s[4] * 0.15, s[4] * 0.45, s[4] * 0.45]], [26, 18], [s[4] * 0.2, s[4] * 0.2], 26.0, true, &|_, o| (o.mat, o.c) = (FEATHER, wing_c));
    let n = m.n(12, 5);
    for i in 0..n {
        let t = i as f32 / (n - 1) as f32;
        let (y, z) = (s[1] + s[4] * mix(0.75, -0.62, t), mix(s[3], s[2], 0.42 - 0.10 * t));
        let long = (s[2] - s[3]) * mix(0.75, 0.55, t);
        let c = if ostrich { WHITE } else if heron { [0.040, 0.045, 0.055] } else { blend(wing_c, BLACK, if t > 0.75 { 0.9 } else { 0.0 }) };
        m.feather([s[0] * (1.05 + 0.10 * (1.0 - (2.0 * t - 1.0).powi(2))), y, z], [-0.16, -0.10 - 0.10 * t, -1.0], [1.0, 0.25, 0.0], long, s[4] * 0.42 * 12.0 / n as f32, -s[0] * 0.10, true, &|q, o| o.c = blend(wing_c, c, smooth(0.15, 0.45, q)));
    }
    if ostrich {
        // Loose plumes all over the back and flanks, a white tail
        let n = m.n(150, 22);
        for i in 0..n {
            let (a, z) = ((rnd(i * 3) - 0.5) * 3.7, mix(-0.46, 0.26, rnd(i * 3 + 1)));
            let p = on_skin(&line[..5], z, a, -0.02);
            let c = mul(coat, 0.8 + 1.0 * rnd(i * 7));
            m.feather(p, [a.sin() * 0.5, 0.15 - 0.75 * a.abs() / 1.8, -1.0], [a.sin(), a.cos().max(0.05), 0.0], 0.20 + 0.12 * rnd(i * 5), 0.075 * (150.0 / n as f32).sqrt(), -0.07 + 0.09 * rnd(i * 11), false, &|_, o| o.c = c);
        }
        let n = m.n(20, 7);
        for i in 0..n {
            let a = (i as f32 / (n - 1) as f32 - 0.5) * 2.6;
            m.feather([a.sin() * 0.07, 1.30 + a.cos() * 0.05, -0.50], [a.sin() * 0.7, 0.25 * a.cos() + 0.05, -1.0], [a.sin(), a.cos(), 0.2], 0.30, 0.085 * 20.0 / n as f32, -0.14, false, &|q, o| o.c = blend([0.30, 0.25, 0.20], WHITE, smooth(0.0, 0.3, q)));
        }
    } else {
        let n = m.n(9, 4);
        for i in 0..n {
            let a = (i as f32 / (n - 1) as f32 - 0.5) * 0.7;
            let r = line[0];
            m.feather([a * 0.03, r[1] + 0.008, r[2] + 0.05], [a.sin(), -0.12, -1.0], [0.0, 1.0, 0.0], 0.13, 0.034 * 9.0 / n as f32, -0.01, false, &|_, o| o.c = mul(coat, 0.85));
        }
    }
    // Legs: what looks like a knee that bends backwards is the heel
    let (leg_c, dark) = match k { Beast::Ostrich => ([0.42, 0.30, 0.25], [0.10, 0.08, 0.07]), Beast::Flamingo => ([0.72, 0.30, 0.30], [0.25, 0.08, 0.08]), _ => ([0.20, 0.17, 0.11], [0.05, 0.045, 0.04]) };
    let (hkf, r) = match k {
        Beast::Ostrich => ([[0.15, 1.08, 0.10], [0.13, 0.52, -0.13], [0.12, 0.055, 0.04]], [0.135, 0.085, 0.038, 0.029, 0.034]),
        Beast::Flamingo => ([[0.045, 0.76, 0.03], [0.040, 0.40, -0.05], [0.040, 0.016, 0.02]], [0.028, 0.0105, 0.0125, 0.0080, 0.0095]),
        _ => ([[0.035, 0.58, 0.02], [0.030, 0.30, -0.05], [0.030, 0.012, 0.01]], [0.030, 0.0115, 0.0088, 0.0056, 0.0068]),
    };
    m.leg(0, hkf, r, 0.0, false, 12.0, &|s, o| {
        let f = !ostrich && s.t < 0.20;
        (o.mat, o.c) = if f { (FEATHER, belly) } else if ostrich && s.t < 0.4 { (SKIN, leg_c) } else { (REPTILE, leg_c) };
        if ostrich { o.w = 0.6 }
        o.c = blend(o.c, dark, smooth(0.10, 0.03, (s.t - 0.5).abs()) * 0.35);
    });
    let f = hkf[2];
    match k {
        Beast::Ostrich => m.toes(0, f, 0.030, &[(0.06, 0.24), (0.62, 0.13)], leg_c, dark, REPTILE),
        Beast::Flamingo => {
            m.toes(0, f, 0.0075, &[(-0.42, 0.085), (0.0, 0.10), (0.42, 0.085)], leg_c, dark, REPTILE);
            m.sheet(&[f, f, f], &[[f[0] - 0.034, 0.004, f[2] + 0.074], [f[0], 0.004, f[2] + 0.082], [f[0] + 0.034, 0.004, f[2] + 0.074]], [4, 2], true, &|_, _, o| (o.c, o.limb, o.j) = (mul(leg_c, 0.8), LEG, 3.0));
        }
        _ => m.toes(0, f, 0.0055, &[(-0.55, 0.075), (0.0, 0.095), (0.55, 0.075), (3.1, 0.055)], leg_c, dark, REPTILE),
    }
}

fn step(a: f32, b: f32) -> f32 { (a <= b) as u8 as f32 }

fn penguin(m: &mut Make) {
    m.hip = Some(0.21);
    m.rows[0] = [WADDLE, 0.21, 1.0, 5.0];
    m.rows[1] = [0.62, 0.10, 0.035, 0.0];
    // From the ground up: back is `up`, belly `down`
    let line = [[0.0, 0.075, -0.045, 0.070, 0.045, 0.080], [0.0, 0.15, -0.030, 0.135, 0.095, 0.130], [0.0, 0.30, -0.010, 0.165, 0.125, 0.165], [0.0, 0.46, 0.0, 0.158, 0.120, 0.155], [0.0, 0.62, 0.0, 0.122, 0.098, 0.112], [0.0, 0.73, 0.0, 0.080, 0.070, 0.072], [0.0, 0.81, 0.010, 0.067, 0.067, 0.064], [0.0, 0.875, 0.022, 0.062, 0.066, 0.058], [0.0, 0.915, 0.036, 0.040, 0.042, 0.040]];
    m.loft(&line, [64, 40], [0.035, 0.016], 60.0, false, &|s, o| {
        (o.mat, o.c, o.w) = (FEATHER, WHITE, 0.0);
        (o.limb, o.j) = (NECK, smooth(0.66, 0.80, s.p[1]));
    });
    m.rows[14] = [0.66, 0.0, 0.80, 0.01];
    m.loft(&[[0.0, 0.868, 0.072, 0.016, 0.014, 0.012], [0.0, 0.862, 0.115, 0.010, 0.010, 0.008], [0.0, 0.846, 0.155, 0.005, 0.006, 0.005], [0.0, 0.832, 0.175, 0.002, 0.002, 0.002]], [14, 10], [0.0, 0.004], 8.0, false, &|s, o| {
        (o.c, o.mat, o.limb, o.j) = (if s.up < 0.0 && (0.15..0.8).contains(&s.t) { [0.62, 0.22, 0.14] } else { BLACK }, HORN, NECK, 1.0);
    });
    m.eyes([0.046, 0.889, 0.062], 0.0095, [0.80, 0.05, 0.60], [0.10, 0.045, 0.025], NECK, 1.0);
    m.blade(&[([0.100, 0.675, -0.005], 0.030, 0.014), ([0.172, 0.58, -0.010], 0.043, 0.012), ([0.196, 0.47, -0.022], 0.041, 0.009), ([0.200, 0.36, -0.038], 0.030, 0.006), ([0.192, 0.285, -0.052], 0.010, 0.003)], [18, 14], true, &|s, o| {
        (o.mat, o.limb, o.j) = (FEATHER, FLAP, s.t);
        // White on the side towards the body
        o.c = if s.face < -0.15 { WHITE } else { [0.030, 0.034, 0.042] };
        o.o = 0.0;
        o.w = 0.0;
    });
    for i in 0..5 {
        let a = (i as f32 - 2.0) * 0.16;
        m.feather([a * 0.10, 0.12, -0.115], [a, -0.62, -0.60], [0.0, 0.5, -1.0], 0.115, 0.036, 0.0, false, &|_, o| o.c = BLACK);
    }
    let skin = [0.045, 0.038, 0.036];
    m.leg(0, [[0.068, 0.15, 0.0], [0.070, 0.085, -0.020], [0.070, 0.024, 0.005]], [0.050, 0.046, 0.034, 0.026, 0.024], 0.0, false, 10.0, &|s, o| (o.c, o.mat) = (if s.t < 0.55 { WHITE } else { skin }, if s.t < 0.55 { FEATHER } else { REPTILE }));
    let f = [0.070, 0.022, 0.010];
    m.toes(0, f, 0.015, &[(-0.38, 0.105), (0.0, 0.125), (0.38, 0.115)], skin, BLACK, REPTILE);
    m.sheet(&[f, f, f], &[[0.032, 0.012, 0.095], [0.070, 0.012, 0.115], [0.110, 0.012, 0.100]], [6, 3], true, &|_, _, o| (o.c, o.mat, o.limb, o.j) = (skin, REPTILE, LEG, 3.0));
}

// -------------------------------------------------------------------------------------------------------------- fish

struct Fins { tail: [f32; 5], pectoral: [f32; 5], color: Rgb, tip: Rgb }

/// Upright fin over `from..to`: heights at equal steps, swept back by `sweep`.
fn ridge(m: &mut Make, line: &[[f32; 6]], from: f32, to: f32, high: &[f32], sweep: f32, below: bool, n: usize, f: &dyn Fn(f32, f32, &mut V)) {
    let k = high.len();
    let at = |i: usize| mix(from, to, i as f32 / (k - 1) as f32);
    let e = if below { -1.0 } else { 1.0 };
    let foot = |z: f32| { let s = at_z(line, z); s[0] + e * if below { s[3] } else { s[2] } * 0.93 };
    let root: Vec<P> = (0..k).map(|i| [0.0, foot(at(i)), at(i)]).collect();
    let tip: Vec<P> = (0..k).map(|i| [0.0, foot(at(i)) + e * high[i], at(i) - sweep * high[i]]).collect();
    m.sheet(&root, &tip, [n, 5], false, f);
}

/// `[z of the root, half height there, height of the tips, length, how deep the fork]`
fn tail_fin(m: &mut Make, y: f32, t: [f32; 5], f: &dyn Fn(f32, f32, &mut V)) {
    let [z, h0, h, l, fork] = t;
    let (rows, cols) = (m.n(10, 3), m.n(22, 6));
    m.grid(rows, cols, false, false, &|j, i| {
        let (u, q) = (i as f32 / cols as f32 * 2.0 - 1.0, j as f32 / rows as f32);
        let p = [0.0, y + u * mix(h0, h, q.powf(0.85)), z - q * l * (1.0 - fork + fork * u.abs().powf(1.4))];
        let mut o = v(p, [0.5; 3], FIN);
        (o.o, o.j) = (u * 0.5 + 0.5, q);
        f(u, q, &mut o);
        (o, [u, q])
    });
}

/// Mouth and gill cover: dark lines on the skin, `(z, turn from the top)`.
fn crease(m: &mut Make, line: &[[f32; 6]], pts: &[[f32; 2]], r: f32, c: Rgb) {
    let k = pts.len() as f32 - 1.0;
    let path: Vec<(P, f32)> = (0..=8).map(|i| { let q = read(pts, i as f32 / 8.0 * k); (on_skin(line, q[0], q[1], -r * 0.55), r * if i == 0 || i == 8 { 0.4 } else { 1.0 }) }).collect();
    m.rod(&path, [12, 5], true, &|_, o| (o.c, o.w) = (c, 0.0));
}

fn fish(m: &mut Make, k: Beast) {
    use Beast::*;
    let silver = [0.52, 0.57, 0.60];
    // z, y, half width, up, down
    let (body, fins, back, side, low, pattern, tiles): (Vec<[f32; 5]>, Fins, Rgb, Rgb, Rgb, f32, f32) = match k {
        Sardine => (vec![[-0.42, 0.0, 0.010, 0.018, 0.018], [-0.32, 0.0, 0.024, 0.040, 0.044], [-0.12, 0.0, 0.046, 0.072, 0.088], [0.10, 0.0, 0.055, 0.078, 0.098], [0.28, 0.0, 0.050, 0.064, 0.080], [0.40, -0.002, 0.034, 0.042, 0.050], [0.475, -0.006, 0.015, 0.017, 0.022]],
            Fins { tail: [-0.41, 0.018, 0.105, 0.13, 0.62], pectoral: [0.24, 2.35, 0.10, 0.030, 0.35], color: [0.42, 0.45, 0.46], tip: [0.24, 0.27, 0.29] }, [0.030, 0.095, 0.130], silver, [0.70, 0.73, 0.74], 1.0, 44.0),
        Salmon => (vec![[-0.42, 0.0, 0.018, 0.034, 0.034], [-0.32, 0.0, 0.030, 0.052, 0.054], [-0.12, 0.0, 0.056, 0.100, 0.104], [0.08, 0.004, 0.066, 0.118, 0.118], [0.26, 0.002, 0.058, 0.094, 0.098], [0.38, -0.004, 0.044, 0.062, 0.066], [0.485, -0.020, 0.018, 0.024, 0.022]],
            Fins { tail: [-0.41, 0.034, 0.120, 0.125, 0.28], pectoral: [0.24, 2.45, 0.11, 0.036, 0.35], color: [0.26, 0.08, 0.06], tip: [0.14, 0.07, 0.05] }, [0.17, 0.060, 0.035], [0.42, 0.060, 0.040], [0.44, 0.24, 0.20], 7.0, 60.0),
        Tuna => (vec![[-0.445, 0.0, 0.011, 0.008, 0.008], [-0.36, 0.0, 0.026, 0.026, 0.026], [-0.18, 0.0, 0.070, 0.090, 0.092], [0.04, 0.0, 0.098, 0.132, 0.134], [0.22, 0.0, 0.092, 0.118, 0.120], [0.37, -0.002, 0.060, 0.072, 0.074], [0.485, -0.008, 0.014, 0.015, 0.016]],
            Fins { tail: [-0.425, 0.012, 0.205, 0.150, 0.78], pectoral: [0.19, 1.95, 0.20, 0.026, 0.12], color: [0.06, 0.07, 0.09], tip: [0.10, 0.09, 0.06] }, [0.010, 0.024, 0.062], [0.42, 0.46, 0.50], [0.66, 0.68, 0.68], 8.0, 70.0),
        Swordfish => (vec![[-0.445, 0.0, 0.012, 0.010, 0.010], [-0.34, 0.0, 0.026, 0.030, 0.030], [-0.12, 0.0, 0.056, 0.078, 0.078], [0.08, 0.0, 0.070, 0.100, 0.098], [0.24, 0.0, 0.064, 0.090, 0.082], [0.35, 0.0, 0.042, 0.052, 0.050], [0.42, 0.004, 0.020, 0.020, 0.020], [0.50, 0.010, 0.013, 0.006, 0.006], [0.92, 0.024, 0.002, 0.0015, 0.0015]],
            Fins { tail: [-0.425, 0.014, 0.205, 0.145, 0.76], pectoral: [0.20, 2.60, 0.19, 0.028, 0.30], color: [0.045, 0.055, 0.080], tip: [0.03, 0.035, 0.05] }, [0.026, 0.034, 0.058], [0.17, 0.20, 0.26], [0.50, 0.52, 0.54], 8.0, 60.0),
        AngelFish => (vec![[-0.36, 0.0, 0.012, 0.050, 0.050], [-0.27, 0.0, 0.026, 0.110, 0.110], [-0.08, 0.0, 0.046, 0.250, 0.235], [0.10, 0.0, 0.056, 0.255, 0.240], [0.26, 0.0, 0.050, 0.165, 0.160], [0.38, -0.010, 0.032, 0.075, 0.080], [0.48, -0.030, 0.012, 0.022, 0.022]],
            Fins { tail: [-0.35, 0.050, 0.130, 0.15, 0.12], pectoral: [0.17, 1.85, 0.14, 0.050, 0.45], color: [0.72, 0.50, 0.06], tip: [0.10, 0.09, 0.14] }, [0.62, 0.46, 0.10], [0.72, 0.62, 0.34], [0.70, 0.62, 0.40], 3.0, 56.0),
        Clownfish => (vec![[-0.38, 0.0, 0.018, 0.050, 0.050], [-0.29, 0.0, 0.034, 0.080, 0.080], [-0.10, 0.0, 0.066, 0.150, 0.148], [0.10, 0.0, 0.082, 0.180, 0.170], [0.26, 0.0, 0.078, 0.155, 0.145], [0.39, -0.004, 0.056, 0.096, 0.092], [0.475, -0.016, 0.024, 0.036, 0.036]],
            Fins { tail: [-0.37, 0.050, 0.115, 0.15, -0.20], pectoral: [0.16, 1.95, 0.15, 0.060, 0.40], color: [0.74, 0.18, 0.012], tip: [0.020, 0.012, 0.010] }, [0.70, 0.15, 0.010], [0.80, 0.21, 0.012], [0.80, 0.26, 0.03], 2.0, 50.0),
        Angler => (vec![[-0.40, 0.0, 0.022, 0.040, 0.040], [-0.28, 0.0, 0.060, 0.090, 0.090], [-0.08, 0.010, 0.150, 0.210, 0.220], [0.10, 0.010, 0.205, 0.255, 0.280], [0.26, 0.0, 0.200, 0.215, 0.280], [0.38, 0.0, 0.165, 0.125, 0.250], [0.44, -0.02, 0.140, 0.070, 0.200]],
            Fins { tail: [-0.39, 0.036, 0.120, 0.17, -0.25], pectoral: [0.05, 1.75, 0.10, 0.050, 0.40], color: [0.045, 0.030, 0.028], tip: [0.09, 0.06, 0.055] }, [0.022, 0.015, 0.015], [0.034, 0.022, 0.020], [0.030, 0.020, 0.019], 0.0, 30.0),
        // Reef fish: the instance gives the colour
        _ => (vec![[-0.38, 0.0, 0.014, 0.042, 0.042], [-0.29, 0.0, 0.028, 0.076, 0.076], [-0.10, 0.0, 0.054, 0.175, 0.170], [0.10, 0.0, 0.066, 0.200, 0.190], [0.26, 0.0, 0.060, 0.155, 0.150], [0.39, -0.006, 0.042, 0.085, 0.085], [0.48, -0.022, 0.016, 0.026, 0.026]],
            Fins { tail: [-0.37, 0.042, 0.150, 0.16, 0.45], pectoral: [0.18, 1.90, 0.14, 0.048, 0.42], color: [0.62, 0.58, 0.48], tip: [0.40, 0.38, 0.36] }, [0.44, 0.42, 0.44], [0.72, 0.70, 0.66], [0.78, 0.77, 0.72], 4.0, 50.0),
    };
    m.rows[0] = [SWIM, 0.0, 1.0, pattern];
    m.rows[1] = [0.0, 0.0, 0.0, if matches!(k, Tuna | Swordfish) { 0.8 } else { 1.0 }];
    let line = lie(&body);
    let angler = k == Angler;
    m.loft(&line, [54, 32], [0.0, if k == Swordfish { 0.01 } else if angler { 0.01 } else { 0.016 }], tiles, false, &|s, o| {
        o.mat = if angler || (k == Swordfish) { SKIN } else { SCALE };
        o.w = if angler { 0.8 } else { 0.0 };
        o.c = blend(blend(side, back, smooth(0.10, 0.62, s.up)), low, smooth(-0.25, -0.75, s.up));
        // No scales on the head
        if o.mat == SCALE { o.w = smooth(0.26, 0.31, s.p[2] + 0.02 * s.up) }
        if angler && s.t >= 1.0 {
            // A gape one could swim into
            let r = (s.p[0] / 0.140).hypot((s.p[1] + 0.02) / if s.p[1] > -0.02 { 0.070 } else { 0.200 });
            o.p[2] = 0.445 - 0.16 * (1.0 - r * r).max(0.0);
            o.c = blend([0.006, 0.004, 0.004], [0.075, 0.035, 0.032], smooth(0.80, 1.0, r));
        }
    });
    let fin = |pat: bool| { let (a, b) = (fins.color, fins.tip); move |_: f32, t: f32, o: &mut V| { o.c = blend(a, b, if pat { smooth(0.70, 0.92, t) } else { t }); o.w = 0.45 } };
    let clown = k == Clownfish;
    tail_fin(m, 0.0, fins.tail, &fin(clown));
    let [z, a, l, w, down] = fins.pectoral;
    let p = on_skin(&line, z, a, -0.004);
    m.sheet(&[add(p, [0.0, w * 0.5, 0.004]), p, add(p, [0.0, -w * 0.5, -0.004])], &[[p[0] + l * 0.42, p[1] + w * 0.8 - down * l * 0.6, p[2] - l * 0.75], [p[0] + l * 0.55, p[1] - down * l, p[2] - l * 0.86], [p[0] + l * 0.40, p[1] - w * 1.1 - down * l * 1.1, p[2] - l * 0.62]], [10, 6], true, &fin(clown));
    let mut top = |from: f32, to: f32, h: &[f32], sw: f32, below: bool, n: usize| ridge(m, &line, from, to, h, sw, below, n, &fin(clown));
    match k {
        Sardine => { top(0.10, -0.04, &[0.02, 0.085, 0.060, 0.030, 0.012], 0.5, false, 12); top(-0.16, -0.33, &[0.028, 0.022, 0.014, 0.008], 0.5, true, 8); top(0.0, -0.05, &[0.03, 0.04, 0.012], 0.7, true, 5) }
        Salmon => { top(0.08, -0.08, &[0.03, 0.095, 0.075, 0.045, 0.020], 0.5, false, 14); top(-0.25, -0.29, &[0.015, 0.045, 0.030], 1.0, false, 4); top(-0.17, -0.29, &[0.02, 0.070, 0.045, 0.020], 0.6, true, 10); top(-0.02, -0.08, &[0.03, 0.055, 0.020], 0.8, true, 5) }
        Tuna => {
            top(0.20, 0.02, &[0.03, 0.105, 0.060, 0.030, 0.014], 0.5, false, 14);
            top(-0.02, -0.10, &[0.03, 0.150, 0.030], 1.0, false, 6);
            top(-0.08, -0.16, &[0.03, 0.140, 0.028], 1.0, true, 6);
            for i in 0..7 {
                let z = -0.15 - 0.036 * i as f32;
                for b in [false, true] {
                    ridge(m, &line, z, z - 0.022, &[0.004, 0.020, 0.006], 1.2, b, 2, &|_, _, o| (o.c, o.w) = ([0.72, 0.55, 0.06], 0.1));
                }
            }
        }
        Swordfish => { top(0.22, 0.05, &[0.05, 0.215, 0.080, 0.030, 0.010], 0.55, false, 14); top(-0.12, -0.22, &[0.02, 0.095, 0.020], 0.9, true, 8); top(-0.36, -0.40, &[0.01, 0.025, 0.006], 1.0, false, 3) }
        AngelFish => { top(0.18, -0.30, &[0.03, 0.09, 0.15, 0.26, 0.20, 0.06], 0.9, false, 26); top(0.0, -0.30, &[0.03, 0.10, 0.24, 0.19, 0.06], 0.9, true, 20); top(0.18, 0.12, &[0.06, 0.20, 0.05], 0.8, true, 5) }
        Clownfish => { top(0.18, -0.26, &[0.035, 0.080, 0.075, 0.055, 0.095, 0.085, 0.030], 0.35, false, 26); top(-0.07, -0.27, &[0.05, 0.100, 0.080, 0.030], 0.4, true, 14); top(0.12, 0.05, &[0.07, 0.13, 0.05], 0.5, true, 7) }
        Angler => { top(-0.18, -0.32, &[0.05, 0.12, 0.05], 0.6, false, 8); top(-0.20, -0.32, &[0.05, 0.10, 0.05], 0.6, true, 8) }
        _ => { top(0.17, -0.30, &[0.03, 0.075, 0.085, 0.080, 0.105, 0.085, 0.030], 0.45, false, 26); top(-0.04, -0.30, &[0.05, 0.095, 0.080, 0.030], 0.5, true, 16); top(0.13, 0.07, &[0.05, 0.13, 0.04], 0.7, true, 6) }
    }
    if angler {
        // Jaws full of needles, and a lure on a rod
        let n = m.n(13, 5);
        for low in [false, true] {
            for i in 0..n {
                let a = (i as f32 / (n - 1) as f32 - 0.5) * 2.7;
                let (x, z) = (a.sin() * 0.136, 0.438);
                let long = 0.055 + 0.055 * rnd(i * 2 + low as usize);
                let (y, e) = if low { (-0.02 - 0.195 * a.cos(), 1.0) } else { (-0.02 + 0.066 * a.cos(), -1.0) };
                m.rod(&[([x, y, z], 0.0065), ([x * 1.03, y + e * long * 0.6, z + 0.012], 0.0040), ([x * 0.98, y + e * long, z + 0.002], 0.0008)], [5, 5], false, &|_, o| (o.c, o.mat) = ([0.62, 0.60, 0.48], HORN));
            }
        }
        m.rod(&[([0.0, 0.20, 0.28], 0.012), ([0.0, 0.36, 0.38], 0.007), ([0.0, 0.40, 0.52], 0.005), ([0.0, 0.33, 0.60], 0.005)], [16, 6], false, &|_, o| (o.c, o.w) = (side, 0.6));
        m.rod(&[([0.0, 0.335, 0.60], 0.012), ([0.0, 0.305, 0.622], 0.026), ([0.0, 0.275, 0.640], 0.012)], [8, 10], false, &|_, o| (o.c, o.mat, o.w) = ([0.30, 0.95, 0.80], GLOW, 5.0));
        m.eyes([0.115, 0.115, 0.335], 0.014, [0.7, 0.3, 0.6], [0.16, 0.19, 0.17], BODY, 0.0);
        return;
    }
    if k == Swordfish {
        m.eyes([0.036, 0.012, 0.345], 0.017, [0.97, 0.05, 0.25], [0.04, 0.06, 0.14], BODY, 0.0);
        crease(m, &line, &[[0.415, 2.0], [0.37, 2.05]], 0.003, BLACK);
    } else {
        let (z, r) = match k { Sardine => (0.395, 0.020), Salmon => (0.395, 0.013), Tuna => (0.375, 0.0155), AngelFish => (0.325, 0.021), Clownfish => (0.350, 0.026), _ => (0.345, 0.024) };
        let mut p = on_skin(&line, z, 1.22, 0.0);
        p[0] -= r * 0.62;
        m.eyes(p, r, [0.97, 0.05, 0.22], if clown { [0.55, 0.16, 0.02] } else if k == Salmon { [0.45, 0.38, 0.14] } else { [0.55, 0.52, 0.42] }, BODY, 0.0);
        let nose = body[6][0];
        crease(m, &line, &[[nose - 0.002, 1.75], [nose - 0.045, 1.95]], 0.0028, mul(side, 0.22));
    }
    let (g, h) = match k { Tuna => (0.245, 0.030), Sardine => (0.275, 0.030), Swordfish => (0.265, 0.030), _ => (0.235, 0.036) };
    crease(m, &line, &[[g + h, 0.85], [g + 0.004, 1.3], [g, 1.7], [g + 0.012, 2.1], [g + h * 1.7, 2.6]], 0.0026, mul(side, 0.35));
}

fn shark(m: &mut Make, hammer: bool) {
    m.rows[0] = [SWIM, 0.0, 1.0, 9.0];
    m.rows[1] = [0.0, 0.0, 0.0, 0.85];
    let top = if hammer { [0.17, 0.165, 0.14] } else { [0.125, 0.145, 0.160] };
    m.rows[19] = [top[0], top[1], top[2], 0.0];
    let low = [0.62, 0.62, 0.60];
    let mut body = vec![[-0.42, 0.012, 0.014, 0.018, 0.018], [-0.34, 0.006, 0.026, 0.030, 0.032], [-0.18, 0.0, 0.052, 0.062, 0.064], [0.02, 0.0, 0.080, 0.098, 0.092], [0.17, 0.0, 0.086, 0.100, 0.094], [0.30, 0.0, 0.074, 0.076, 0.074], [0.40, 0.0, 0.054, 0.048, 0.044]];
    body.push(if hammer { [0.455, 0.0, 0.040, 0.026, 0.022] } else { [0.475, 0.006, 0.024, 0.020, 0.015] });
    let line = lie(&body);
    m.loft(&line, [60, 34], [0.01, if hammer { 0.006 } else { 0.022 }], 50.0, false, &|_, o| (o.c, o.w) = (low, 0.25));
    let c = |s: &Spot, o: &mut V| (o.c, o.w, o.limb, o.j) = (low, 0.25, FLAP, s.t * 0.5);
    if hammer {
        m.blade(&[([0.0, 0.002, 0.452], 0.046, 0.024), ([0.06, 0.004, 0.462], 0.036, 0.016), ([0.115, 0.004, 0.450], 0.030, 0.013), ([0.150, 0.004, 0.432], 0.027, 0.014), ([0.162, 0.004, 0.428], 0.018, 0.008)], [16, 16], true, &|_, o| (o.c, o.w) = (low, 0.25));
        m.eyes([0.153, 0.005, 0.440], 0.0095, [1.0, 0.0, 0.2], [0.35, 0.32, 0.18], BODY, 0.0);
    } else {
        m.eyes([0.0415, 0.016, 0.408], 0.0088, [0.95, 0.05, 0.3], [0.012, 0.012, 0.014], BODY, 0.0);
        crease(m, &line, &[[0.463, 1.95], [0.4635, 1.75]], 0.0022, BLACK);
    }
    crease(m, &line, &[[0.425, 3.05], [0.415, 2.5], [0.375, 2.15]], 0.0042, [0.05, 0.02, 0.02]);
    for i in 0..5 {
        let z = 0.262 - 0.017 * i as f32;
        crease(m, &line, &[[z, 1.25], [z - 0.006, 1.65], [z + 0.002, 2.05]], 0.0026, [0.03, 0.03, 0.03]);
    }
    let tall = if hammer { 0.175 } else { 0.125 };
    let up = |z: f32| { let s = at_z(&line, z); s[0] + s[2] };
    // Back fin, small ones behind, breast fins, claspers
    m.blade(&[([0.0, up(0.08) - 0.030, 0.085], 0.058, 0.011), ([0.0, up(0.08) + tall * 0.35, 0.045], 0.040, 0.008), ([0.0, up(0.08) + tall * 0.75, -0.002], 0.021, 0.005), ([0.0, up(0.08) + tall, -0.036], 0.006, 0.002)], [14, 12], false, &c);
    for (z, e) in [(-0.235f32, 1.0f32), (-0.25, -1.0)] {
        let s = at_z(&line, z);
        let y = s[0] + e * if e > 0.0 { s[2] } else { s[3] };
        m.blade(&[([0.0, y - e * 0.010, z], 0.020, 0.005), ([0.0, y + e * 0.022, z - 0.018], 0.012, 0.003), ([0.0, y + e * 0.034, z - 0.038], 0.003, 0.001)], [7, 8], false, &c);
    }
    m.blade(&[([0.052, -0.040, 0.195], 0.050, 0.012), ([0.120, -0.062, 0.155], 0.040, 0.008), ([0.190, -0.082, 0.100], 0.024, 0.005), ([0.245, -0.096, 0.045], 0.006, 0.002)], [16, 12], true, &c);
    m.blade(&[([0.034, -0.050, -0.115], 0.030, 0.006), ([0.066, -0.066, -0.145], 0.019, 0.004), ([0.088, -0.074, -0.175], 0.004, 0.001)], [8, 8], true, &c);
    // Tail: the upper lobe is the long one
    m.blade(&[([0.0, 0.006, -0.400], 0.030, 0.012), ([0.0, 0.070, -0.450], 0.034, 0.008), ([0.0, 0.140, -0.505], 0.022, 0.005), ([0.0, 0.195, -0.552], 0.012, 0.003), ([0.0, 0.212, -0.572], 0.003, 0.001)], [16, 10], false, &c);
    m.blade(&[([0.0, 0.010, -0.405], 0.028, 0.010), ([0.0, -0.040, -0.440], 0.022, 0.006), ([0.0, -0.092, -0.480], 0.005, 0.002)], [10, 10], false, &c);
}

fn whale(m: &mut Make, k: Beast) {
    use Beast::*;
    let (body, top, low, pattern): (Vec<[f32; 5]>, Rgb, Rgb, f32) = match k {
        Dolphin => (vec![[-0.44, 0.0, 0.010, 0.022, 0.022], [-0.34, 0.0, 0.026, 0.048, 0.046], [-0.18, 0.004, 0.066, 0.080, 0.078], [0.02, 0.004, 0.094, 0.104, 0.100], [0.18, 0.002, 0.092, 0.098, 0.096], [0.30, 0.002, 0.072, 0.076, 0.076], [0.375, 0.004, 0.056, 0.060, 0.052], [0.415, -0.004, 0.036, 0.038, 0.030], [0.440, -0.014, 0.022, 0.017, 0.016], [0.500, -0.018, 0.015, 0.011, 0.011]], [0.105, 0.125, 0.150], [0.56, 0.56, 0.56], 11.0),
        Orca => (vec![[-0.44, 0.0, 0.012, 0.024, 0.024], [-0.34, 0.0, 0.032, 0.056, 0.054], [-0.18, 0.004, 0.080, 0.096, 0.094], [0.02, 0.004, 0.118, 0.124, 0.122], [0.18, 0.002, 0.120, 0.118, 0.120], [0.32, 0.0, 0.098, 0.094, 0.098], [0.42, 0.0, 0.066, 0.064, 0.064], [0.475, -0.006, 0.038, 0.036, 0.034]], [0.010, 0.010, 0.012], WHITE, 1.0),
        Humpback => (vec![[-0.44, 0.0, 0.012, 0.022, 0.022], [-0.34, 0.0, 0.030, 0.046, 0.046], [-0.18, 0.004, 0.070, 0.080, 0.084], [0.02, 0.004, 0.110, 0.104, 0.124], [0.16, 0.0, 0.118, 0.100, 0.138], [0.28, -0.006, 0.106, 0.084, 0.126], [0.40, -0.018, 0.078, 0.052, 0.088], [0.485, -0.028, 0.032, 0.020, 0.034]], [0.030, 0.034, 0.040], [0.40, 0.40, 0.40], 12.0),
        _ => (vec![[-0.44, 0.0, 0.012, 0.022, 0.022], [-0.34, 0.0, 0.030, 0.052, 0.050], [-0.18, 0.0, 0.074, 0.086, 0.088], [0.00, 0.0, 0.098, 0.100, 0.110], [0.16, 0.002, 0.098, 0.100, 0.108], [0.30, 0.012, 0.090, 0.098, 0.086], [0.42, 0.022, 0.082, 0.098, 0.066], [0.485, 0.030, 0.066, 0.080, 0.056]], [0.075, 0.068, 0.066], [0.16, 0.15, 0.145], 13.0),
    };
    m.rows[0] = [PORPOISE, 0.0, 1.0, pattern];
    m.rows[1] = [0.0, 0.0, 0.0, if k == Dolphin { 1.0 } else { 0.8 }];
    let line = lie(&body);
    let sperm = k == SpermWhale;
    let hump = k == Humpback;
    m.loft(&line, [72, 44], [0.008, match k { SpermWhale => 0.028, Dolphin => 0.012, _ => 0.022 }], 60.0, false, &|s, o| {
        o.c = blend(top, low, smooth(-0.35, -0.75, s.up));
        // Throat grooves; wrinkles on the back of a sperm whale
        if hump { o.w = -smooth(-0.15, -0.35, s.up) * smooth(-0.02, 0.06, s.p[2]) }
        if sperm { o.w = 1.0 - smooth(0.05, 0.22, s.p[2]) * 0.75 }
    });
    let c = |s: &Spot, o: &mut V| (o.c, o.limb, o.j) = (if hump && s.t > 0.05 { blend(top, WHITE, if s.up < 0.0 { 0.9 } else { 0.0 }) } else { top }, FLAP, s.t * 0.35);
    // Flukes
    let w = match k { Dolphin => 0.130, Orca => 0.150, Humpback => 0.170, _ => 0.150 };
    m.blade(&[([0.0, 0.0, -0.445], 0.036, 0.014), ([w * 0.30, 0.0, -0.462], 0.036, 0.009), ([w * 0.70, 0.0, -0.496], 0.022, 0.005), ([w, 0.0, -0.535], 0.004, 0.0015)], [16, 14], true, &|s, o| (o.c, o.limb, o.j) = (if hump && s.up < 0.0 { WHITE } else { top }, BODY, 0.0));
    // Flippers
    let s = match k { Dolphin => [0.070, -0.055, 0.235, 0.12, 0.026], Orca => [0.092, -0.070, 0.255, 0.115, 0.046], Humpback => [0.092, -0.085, 0.215, 0.30, 0.028], _ => [0.080, -0.075, 0.195, 0.075, 0.026] };
    let out = |t: f32, sweep: f32| [s[0] - 0.012 + s[3] * t * 0.86, s[1] - s[3] * t * 0.42, s[2] - s[3] * sweep];
    let paddle = if k == Orca { 1.25 } else { 1.0 };
    m.blade(&[(out(0.0, 0.0), s[4], 0.013), (out(0.35, 0.12), s[4] * 1.05 * paddle, 0.010), (out(0.72, 0.38), s[4] * 0.75 * paddle, 0.006), (out(0.95, 0.66), s[4] * 0.32, 0.003), (out(1.0, 0.76), s[4] * 0.06, 0.001)], [24, 14], true, &|q, o| {
        c(q, o);
        // Knobs along the front edge
        if hump && q.side > 0.6 { o.p[2] += 0.006 * (q.t * 40.0).sin() * q.side }
    });
    // Back fin
    let (z, h) = match k { Dolphin => (-0.01, 0.082), Orca => (0.03, 0.165), Humpback => (-0.12, 0.022), _ => (-0.14, 0.016) };
    let y = { let q = at_z(&line, z); q[0] + q[2] };
    let hook = if k == Orca { 0.35 } else { 0.95 };
    m.blade(&[([0.0, y - 0.020, z], if k == Orca { 0.052 } else { 0.048 }, 0.010), ([0.0, y + h * 0.40, z - h * hook * 0.35], if k == Orca { 0.036 } else { 0.030 }, 0.007), ([0.0, y + h * 0.80, z - h * hook * 0.80], 0.015, 0.004), ([0.0, y + h, z - h * hook * 1.15], 0.003, 0.001)], [14, 12], false, &|_, o| (o.c, o.limb) = (top, BODY));
    let dark = [0.012, 0.011, 0.012];
    match k {
        Dolphin => {
            crease(m, &line, &[[0.506, 1.80], [0.45, 1.85], [0.395, 1.80], [0.380, 1.70]], 0.0024, dark);
            m.eyes([0.0525, -0.006, 0.365], 0.0068, [0.95, 0.0, 0.3], [0.03, 0.02, 0.016], BODY, 0.0);
        }
        Orca => {
            crease(m, &line, &[[0.488, 1.95], [0.42, 2.00], [0.375, 1.95]], 0.0024, [0.05, 0.03, 0.03]);
            m.eyes([0.0785, -0.012, 0.388], 0.0045, [0.95, 0.0, 0.3], [0.03, 0.02, 0.016], BODY, 0.0);
        }
        Humpback => {
            crease(m, &line, &[[0.498, 1.55], [0.42, 1.60], [0.33, 1.70], [0.285, 2.05]], 0.0034, dark);
            m.eyes([0.0985, -0.028, 0.288], 0.0040, [0.98, 0.0, 0.2], [0.03, 0.02, 0.016], BODY, 0.0);
            // Bumps on the head, each with a hair in it
            for i in 0..m.n(16, 0) {
                let (z, a) = (0.33 + 0.15 * rnd(i * 3), 0.10 + 1.25 * rnd(i * 3 + 1));
                let p = on_skin(&line, z, a, -0.002);
                m.rod(&[(sub(p, [0.0, 0.004, 0.0]), 0.0060), (add(p, [0.0, 0.0016, 0.0]), 0.0046)], [3, 7], true, &|_, o| o.c = top);
            }
        }
        _ => {
            // Narrow jaw under the great head
            m.loft(&[[0.0, -0.060, 0.265, 0.030, 0.014, 0.020], [0.0, -0.058, 0.34, 0.016, 0.010, 0.014], [0.0, -0.054, 0.43, 0.010, 0.008, 0.009], [0.0, -0.050, 0.462, 0.006, 0.005, 0.006]], [14, 10], [0.0, 0.006], 8.0, false, &|s, o| o.c = if s.up > 0.3 { [0.50, 0.46, 0.44] } else { mul(top, 1.4) });
            m.eyes([0.0915, -0.030, 0.262], 0.0034, [0.98, 0.0, 0.2], [0.03, 0.02, 0.016], BODY, 0.0);
            // Knuckles down the ridge of the tail
            for i in 0..5 {
                let z = -0.20 - 0.038 * i as f32;
                let y = { let q = at_z(&line, z); q[0] + q[2] };
                m.blade(&[([0.0, y - 0.008, z], 0.016, 0.007), ([0.0, y + 0.006 - 0.0006 * i as f32, z - 0.004], 0.004, 0.002)], [4, 8], false, &|_, o| o.c = top);
            }
        }
    }
}

fn manta(m: &mut Make) {
    m.rows[0] = [FLY, 0.0, 1.0, 14.0];
    let (top, low) = ([0.022, 0.026, 0.034], [0.62, 0.63, 0.64]);
    // One wing, from the middle out: x, middle of the chord, half of it, half the thickness
    let half = [[0.0, 0.020, 0.215, 0.050], [0.07, 0.022, 0.212, 0.046], [0.14, 0.014, 0.185, 0.030], [0.24, 0.000, 0.130, 0.016], [0.35, -0.034, 0.078, 0.009], [0.44, -0.080, 0.036, 0.005], [0.500, -0.128, 0.006, 0.002]];
    let (rows, cols) = (m.n(38, 8), m.n(34, 8));
    m.grid(rows, cols, true, true, &|j, i| {
        let t = j as f32 / rows as f32;
        let r = read(&half, t * 6.0);
        let a = if i == cols { 0.0 } else { i as f32 / cols as f32 * TAU };
        let (s, c) = a.sin_cos();
        let z = r[1] + c * r[2];
        let mut o = v([r[0], s * r[3] * (1.0 + 0.35 * c), z], if s > 0.0 { top } else { low }, SKIN);
        o.limb = WING;
        // Pale shoulders
        if s > 0.0 { o.c = blend(o.c, [0.40, 0.42, 0.44], smooth(0.10, 0.20, r[0]) * smooth(0.30, 0.20, r[0]) * smooth(0.03, 0.10, z) * 0.8) }
        else { o.c = blend(o.c, [0.10, 0.11, 0.12], smooth(0.34, 0.47, r[0]).max(smooth(-0.5, -0.95, c) * smooth(0.12, 0.24, r[0]) * 0.8)) }
        (o, [i as f32 / cols as f32 * 30.0, t * 20.0])
    });
    m.rows[15] = [0.075, 0.0, 0.0, 0.20];
    m.rows[16] = [0.42, 0.06, 0.15, 0.55];
    // Lobes beside the mouth
    m.blade(&[([0.088, 0.0, 0.205], 0.022, 0.014), ([0.094, -0.004, 0.250], 0.020, 0.009), ([0.088, -0.014, 0.295], 0.015, 0.006), ([0.078, -0.022, 0.318], 0.004, 0.002)], [10, 10], true, &|s, o| o.c = if s.p[0] > 0.088 { top } else { [0.20, 0.21, 0.22] });
    m.loft(&[[0.0, -0.004, 0.222, 0.074, 0.014, 0.018], [0.0, -0.004, 0.240, 0.070, 0.009, 0.012]], [3, 18], [0.0, 0.004], 8.0, false, &|s, o| o.c = if s.t > 0.6 { [0.016, 0.014, 0.016] } else { top });
    m.eyes([0.104, 0.006, 0.196], 0.0085, [1.0, 0.1, 0.3], [0.03, 0.03, 0.035], BODY, 0.0);
    for i in 0..5 {
        let z = 0.115 - 0.026 * i as f32;
        m.rod(&[([0.030, -0.0455, z - 0.006], 0.0014), ([0.052, -0.0445, z], 0.0030), ([0.076, -0.0405, z + 0.008], 0.0014)], [7, 5], true, &|_, o| o.c = [0.05, 0.05, 0.055]);
    }
    m.rod(&[([0.0, 0.0, -0.17], 0.016), ([0.0, 0.002, -0.24], 0.0075), ([0.0, 0.002, -0.42], 0.0040), ([0.0, 0.0, -0.66], 0.0012)], [20, 7], false, &|s, o| (o.c, o.limb, o.j) = (top, SOFT, s.t * 0.7));
    m.blade(&[([0.0, 0.006, -0.185], 0.016, 0.004), ([0.0, 0.028, -0.205], 0.006, 0.002)], [4, 8], false, &|_, o| o.c = top);
    m.rows[17] = [0.10, 0.6, 0.0, 0.0];
}

fn seahorse(m: &mut Make) {
    m.rows[0] = [HANG, 0.0, 1.0, 0.0];
    let c = [0.62, 0.36, 0.075];
    // From the tip of the curled tail to the crown
    let line = [[0.0, 0.085, -0.010, 0.009, 0.008, 0.008], [0.0, 0.060, 0.020, 0.012, 0.011, 0.011], [0.0, 0.020, 0.005, 0.015, 0.014, 0.014], [0.0, 0.035, -0.055, 0.018, 0.017, 0.017], [0.0, 0.110, -0.085, 0.023, 0.022, 0.022], [0.0, 0.220, -0.070, 0.031, 0.030, 0.032], [0.0, 0.340, -0.030, 0.045, 0.040, 0.055], [0.0, 0.470, 0.005, 0.054, 0.048, 0.080], [0.0, 0.600, 0.020, 0.050, 0.046, 0.074], [0.0, 0.710, 0.000, 0.034, 0.036, 0.040], [0.0, 0.790, -0.018, 0.026, 0.030, 0.030], [0.0, 0.860, -0.010, 0.030, 0.034, 0.032], [0.0, 0.920, 0.020, 0.038, 0.036, 0.036], [0.0, 0.940, 0.055, 0.030, 0.026, 0.030]];
    m.loft(&line, [150, 18], [0.006, 0.014], 10.0, false, &|s, o| {
        // Bony rings, a thorn at every corner
        let i = s.t * 13.0;
        let ring = (s.t * 13.0 * 2.7 * TAU * 0.5).sin().abs().powf(3.0) * step(i, 11.0);
        let corner = (s.side.atan2(s.up) * 3.5).cos().max(0.0).powf(2.0);
        let mid = read(&line, i);
        let away = [s.p[0], s.p[1] - mid[1], s.p[2] - mid[2]];
        o.p = add(s.p, mul(away, ring * (0.05 + 0.20 * corner)));
        (o.c, o.w) = (blend(mul(c, 0.75), [0.78, 0.58, 0.22], ring * 0.6 + 0.3 * smooth(0.2, -0.8, s.up)), 0.5);
        (o.limb, o.j) = if i < 5.0 { (SOFT, (5.0 - i) * 0.10) } else { (BODY, 0.0) };
    });
    m.rows[17] = [0.03, 0.7, 0.0, 0.0];
    m.rod(&[([0.0, 0.925, 0.070], 0.022), ([0.0, 0.905, 0.115], 0.0125), ([0.0, 0.885, 0.175], 0.0105), ([0.0, 0.875, 0.205], 0.0150)], [12, 10], false, &|_, o| (o.c, o.w) = (c, 0.4));
    for i in 0..5 {
        let a = i as f32 / 5.0 * TAU;
        m.rod(&[([a.cos() * 0.008, 0.95, 0.012 + a.sin() * 0.008], 0.008), ([a.cos() * 0.020, 0.995, 0.006 + a.sin() * 0.018], 0.003)], [4, 5], false, &|_, o| o.c = c);
    }
    m.eyes([0.031, 0.930, 0.058], 0.0115, [0.95, 0.1, 0.3], [0.52, 0.42, 0.16], BODY, 0.0);
    m.sheet(&[[0.0, 0.560, -0.028], [0.0, 0.500, -0.040], [0.0, 0.430, -0.045]], &[[0.0, 0.600, -0.095], [0.0, 0.510, -0.125], [0.0, 0.415, -0.105]], [14, 5], false, &|_, t, o| (o.c, o.w) = (blend([0.72, 0.54, 0.22], [0.80, 0.70, 0.45], t), 0.4));
    m.sheet(&[[0.030, 0.875, -0.005], [0.030, 0.850, -0.012]], &[[0.052, 0.885, -0.045], [0.050, 0.835, -0.042]], [5, 3], true, &|_, _, o| (o.c, o.w) = ([0.76, 0.62, 0.32], 0.4));
}

fn oarfish(m: &mut Make) {
    m.rows[0] = [SWIM, 0.0, 1.0, 15.0];
    m.rows[1] = [0.0, 0.0, 0.0, 1.3];
    let line = lie(&[[-0.50, 0.0, 0.0012, 0.003, 0.003], [-0.30, 0.0, 0.0030, 0.012, 0.012], [0.0, 0.0, 0.0052, 0.022, 0.023], [0.25, 0.0, 0.0068, 0.029, 0.030], [0.42, 0.0, 0.0072, 0.030, 0.031], [0.47, 0.0, 0.0068, 0.025, 0.027], [0.497, -0.002, 0.0040, 0.012, 0.013]]);
    m.loft(&line, [110, 14], [0.003, 0.004], 40.0, false, &|s, o| (o.mat, o.c, o.w) = (SCALE, blend([0.56, 0.61, 0.65], [0.36, 0.42, 0.50], smooth(0.4, 0.9, s.up)), 0.6));
    let red = [0.62, 0.045, 0.035];
    ridge(m, &line, 0.470, -0.49, &[0.030, 0.030, 0.024, 0.024, 0.022, 0.018, 0.012, 0.006], 0.4, false, 110, &|_, _, o| (o.c, o.w) = (red, 0.3));
    for i in 0..m.n(8, 4) {
        let t = i as f32 / 7.0;
        m.rod(&[([0.0, 0.024, 0.482 - 0.012 * t], 0.0014), ([0.0, 0.075 - 0.01 * t, 0.476 - 0.030 * t], 0.0010), ([0.0, 0.120 - 0.03 * t, 0.440 - 0.055 * t], 0.0018)], [8, 4], false, &|_, o| (o.c, o.mat) = (red, FIN));
    }
    m.rod(&[([0.004, -0.028, 0.435], 0.0014), ([0.010, -0.075, 0.400], 0.0009), ([0.012, -0.135, 0.360], 0.0008), ([0.012, -0.145, 0.352], 0.0032)], [14, 5], true, &|_, o| (o.c, o.mat) = (red, FIN));
    m.eyes([0.0050, 0.003, 0.480], 0.0052, [1.0, 0.0, 0.1], [0.55, 0.56, 0.52], BODY, 0.0);
    crease(m, &line, &[[0.498, 2.2], [0.486, 2.5]], 0.0012, BLACK);
}

// ------------------------------------------------------------------------------------------- reptiles, frogs, a seal

fn seal(m: &mut Make) {
    m.rows[0] = [HAUL, 0.3, 1.0, 6.0];
    m.hip = Some(0.30);
    let c = [0.155, 0.135, 0.115];
    let line = lie(&[[-0.86, 0.085, 0.045, 0.038, 0.040], [-0.72, 0.110, 0.095, 0.078, 0.080], [-0.42, 0.185, 0.190, 0.160, 0.165], [-0.05, 0.245, 0.260, 0.225, 0.225], [0.28, 0.275, 0.245, 0.220, 0.225], [0.52, 0.335, 0.170, 0.165, 0.170], [0.66, 0.395, 0.125, 0.130, 0.120], [0.78, 0.430, 0.112, 0.112, 0.095], [0.86, 0.425, 0.082, 0.075, 0.070], [0.925, 0.412, 0.048, 0.040, 0.042]]);
    m.loft(&line, [66, 40], [0.03, 0.022], 30.0, false, &|s, o| {
        (o.mat, o.c) = (FUR, blend(c, [0.38, 0.34, 0.29], smooth(0.0, -0.7, s.up)));
        if s.p[2] > 0.915 { (o.c, o.mat) = (blend(o.c, BLACK, smooth(0.915, 0.94, s.p[2]) * smooth(-0.2, 0.2, s.up)), SKIN) }
        (o.limb, o.j) = (NECK, smooth(0.40, 0.75, s.p[2]));
    });
    m.rows[14] = [0.30, 0.42, 0.42, 0.72];
    m.eyes([0.066, 0.470, 0.842], 0.0195, [0.70, 0.35, 0.62], [0.020, 0.014, 0.012], NECK, 1.0);
    // Muzzle, whiskers
    m.rod(&[([0.022, 0.404, 0.885], 0.036), ([0.022, 0.402, 0.912], 0.030)], [5, 12], true, &|_, o| (o.c, o.mat, o.limb, o.j) = ([0.30, 0.265, 0.225], FUR, NECK, 1.0));
    crease(m, &line, &[[0.935, 2.4], [0.90, 2.15], [0.865, 2.10]], 0.004, BLACK);
    for i in 0..m.n(7, 0) {
        let q = i as f32 / 6.0 - 0.5;
        m.rod(&[([0.050, 0.392 + 0.026 * q, 0.922], 0.0013), ([0.105, 0.375 + 0.09 * q, 0.945], 0.0010), ([0.150, 0.340 + 0.13 * q, 0.930], 0.0004)], [6, 3], true, &|_, o| (o.c, o.mat, o.limb, o.j) = ([0.55, 0.50, 0.42], HORN, NECK, 1.0));
    }
    m.blade(&[([0.195, 0.160, 0.34], 0.075, 0.030), ([0.275, 0.075, 0.30], 0.080, 0.022), ([0.345, 0.028, 0.245], 0.068, 0.016), ([0.400, 0.018, 0.185], 0.030, 0.009), ([0.415, 0.016, 0.165], 0.008, 0.003)], [16, 14], true, &|s, o| (o.c, o.mat, o.limb, o.j) = (mul(c, 0.8), FUR, FLAP, s.t));
    m.blade(&[([0.030, 0.085, -0.84], 0.045, 0.024), ([0.070, 0.075, -0.95], 0.060, 0.016), ([0.120, 0.070, -1.06], 0.045, 0.010), ([0.140, 0.070, -1.12], 0.010, 0.003)], [12, 12], true, &|s, o| (o.c, o.mat, o.limb, o.j) = (mul(c, 0.8), FUR, FLAP, s.t));
}

fn crocodile(m: &mut Make) {
    m.hip = Some(0.36);
    m.rows[0] = [CREEP, 0.36, 1.0, 16.0];
    m.rows[1] = [0.68, 0.17, 0.045, 0.10];
    let (top, low) = ([0.070, 0.075, 0.040], [0.36, 0.33, 0.20]);
    let line = lie(&[[-1.92, 0.050, 0.010, 0.045, 0.014], [-1.55, 0.070, 0.030, 0.070, 0.034], [-1.15, 0.110, 0.060, 0.085, 0.060], [-0.80, 0.170, 0.115, 0.105, 0.100], [-0.55, 0.215, 0.185, 0.135, 0.135], [-0.20, 0.225, 0.285, 0.165, 0.160], [0.15, 0.225, 0.300, 0.165, 0.160], [0.45, 0.225, 0.225, 0.145, 0.140], [0.68, 0.230, 0.180, 0.120, 0.120], [0.85, 0.235, 0.175, 0.105, 0.095], [1.00, 0.232, 0.150, 0.092, 0.062], [1.10, 0.222, 0.128, 0.060, 0.046], [1.28, 0.205, 0.108, 0.040, 0.032], [1.46, 0.196, 0.100, 0.037, 0.028], [1.56, 0.194, 0.086, 0.035, 0.024]]);
    m.loft(&line, [120, 36], [0.01, 0.045], 30.0, false, &|s, o| {
        let band = 0.75 + 0.45 * smooth(-0.3, 0.5, (s.p[2] * 13.0).sin());
        (o.mat, o.c) = (REPTILE, blend(mul(top, band), low, smooth(-0.30, -0.70, s.up)));
        o.w = smooth(0.85, 1.05, s.p[2]);
        // The jaws bulge around the great teeth
        if s.p[2] > 1.12 { o.p[0] *= 1.0 + 0.10 * (s.p[2] * 24.0).sin() }
    });
    // Lower jaw, the line of the mouth, teeth
    m.loft(&[[0.0, 0.180, 0.84, 0.155, 0.03, 0.055], [0.0, 0.176, 1.05, 0.130, 0.022, 0.044], [0.0, 0.168, 1.28, 0.098, 0.016, 0.028], [0.0, 0.164, 1.52, 0.080, 0.012, 0.022]], [30, 18], [0.02, 0.04], 26.0, false, &|_, o| (o.mat, o.c, o.w) = (REPTILE, low, 1.0));
    crease(m, &line, &[[1.585, 1.85], [1.45, 1.93], [1.26, 1.95], [1.08, 1.95], [0.94, 1.75]], 0.0065, [0.030, 0.020, 0.016]);
    let n = m.n(17, 0);
    for i in 0..n {
        let z = 1.04 + 0.53 * i as f32 / (n - 1).max(1) as f32;
        let p = on_skin(&line, z, 1.88, -0.004);
        let l = 0.013 + 0.017 * (z * 24.0).sin().max(0.0);
        for (e, x) in [(-1.0f32, 0.0), (1.0, 0.018)] {
            let q = add(p, [0.004, -0.006 * e.max(0.0), x]);
            m.rod(&[(q, 0.0085), (add(q, [0.003, e * l * 0.6, 0.0]), 0.0055), (add(q, [0.001, e * l, 0.0]), 0.0010)], [4, 6], true, &|_, o| (o.c, o.mat) = ([0.64, 0.60, 0.46], HORN));
        }
    }
    // Eyes and nostrils above everything, to look out of the water
    m.rod(&[([0.070, 0.295, 0.955], 0.044), ([0.070, 0.302, 1.005], 0.036), ([0.072, 0.280, 1.055], 0.020)], [8, 10], true, &|_, o| (o.mat, o.c, o.w) = (REPTILE, top, 1.0));
    m.eyes([0.086, 0.309, 1.000], 0.0265, [0.86, 0.35, 0.35], [0.46, 0.40, 0.10], BODY, 0.0);
    m.rod(&[([0.022, 0.216, 1.520], 0.022), ([0.022, 0.224, 1.560], 0.020)], [5, 8], true, &|s, o| (o.mat, o.c, o.w) = (REPTILE, if s.up > 0.9 { BLACK } else { top }, 1.0));
    // Keeled plates: rows on the back run together to one on the tail
    let n = m.n(30, 12);
    for i in 0..n {
        let z = mix(0.62, -1.80, i as f32 / (n - 1) as f32);
        let long = 2.42 / n as f32 * 0.60;
        let tail = smooth(-0.55, -1.25, z);
        for a in [0.14f32, 0.46, 0.78] {
            let a = a * mix(1.0, if a < 0.2 { 0.30 } else { 0.55 }, tail);
            if a > 0.40 && (tail > 0.5 || z > 0.50) { continue }
            let p = on_skin(&line, z, a, -0.012);
            let h = 0.034 + 0.030 * tail * step(a, 0.1);
            let nrm = [a.sin(), a.cos(), 0.0];
            m.sheet(&[add(p, [0.0, 0.0, long]), p, sub(p, [0.0, 0.0, long * 1.05])], &[add(p, [0.0, 0.0, long * 0.9]), add(add(p, mul(nrm, h)), [0.0, 0.0, -long * 0.35]), sub(p, [0.0, 0.0, long * 1.05])], [4, 2], true, &|_, _, o| (o.mat, o.c, o.limb, o.j, o.w) = (REPTILE, mul(top, 0.8), BODY, 0.0, 1.0));
        }
    }
    let skin = |s: &Spot, o: &mut V| (o.mat, o.c) = (REPTILE, blend(top, low, smooth(0.2, -0.8, s.up) * 0.35));
    m.leg(0, [[0.205, 0.225, 0.46], [0.360, 0.215, 0.340], [0.390, 0.035, 0.470]], [0.080, 0.066, 0.050, 0.044, 0.040], 0.5, false, 14.0, &skin);
    m.leg(1, [[0.205, 0.225, -0.42], [0.390, 0.240, -0.300], [0.400, 0.035, -0.480]], [0.115, 0.092, 0.064, 0.050, 0.044], 0.0, false, 14.0, &skin);
    m.toes(0, [0.390, 0.034, 0.480], 0.017, &[(-0.7, 0.09), (-0.3, 0.12), (0.1, 0.125), (0.5, 0.115), (0.95, 0.09)], top, BLACK, REPTILE);
    m.toes(1, [0.400, 0.034, -0.465], 0.021, &[(-0.35, 0.14), (0.05, 0.18), (0.45, 0.185), (0.85, 0.15)], top, BLACK, REPTILE);
}

fn lizard(m: &mut Make) {
    m.hip = Some(0.36);
    m.rows[0] = [CREEP, 0.36, 1.0, 17.0];
    m.rows[1] = [0.55, 0.26, 0.09, 0.22];
    let (top, low) = ([0.26, 0.155, 0.065], [0.56, 0.45, 0.28]);
    let line = lie(&[[-1.95, 0.030, 0.006, 0.006, 0.006], [-1.50, 0.040, 0.022, 0.022, 0.022], [-1.00, 0.075, 0.044, 0.044, 0.042], [-0.62, 0.160, 0.080, 0.075, 0.070], [-0.42, 0.215, 0.130, 0.105, 0.105], [-0.10, 0.230, 0.185, 0.130, 0.130], [0.22, 0.240, 0.180, 0.130, 0.130], [0.48, 0.265, 0.125, 0.105, 0.105], [0.66, 0.300, 0.110, 0.095, 0.090], [0.84, 0.325, 0.140, 0.108, 0.080], [1.02, 0.312, 0.112, 0.082, 0.062], [1.16, 0.292, 0.062, 0.046, 0.040]]);
    m.loft(&line, [92, 26], [0.02, 0.03], 44.0, false, &|s, o| (o.mat, o.c, o.w, o.limb, o.j) = (REPTILE, blend(top, low, smooth(-0.15, -0.65, s.up)), 1.0, NECK, smooth(0.50, 0.80, s.p[2])));
    m.rows[14] = [0.27, 0.50, 0.30, 0.70];
    crease(m, &line, &[[1.180, 1.85], [1.05, 1.95], [0.86, 1.90]], 0.006, [0.08, 0.05, 0.035]);
    m.eyes([0.098, 0.362, 0.925], 0.032, [0.90, 0.22, 0.35], [0.50, 0.30, 0.06], NECK, 1.0);
    for i in 0..m.n(26, 8) {
        let z = 0.74 - 1.5 * i as f32 / m.n(26, 8) as f32;
        let s = at_z(&line, z);
        let y = s[0] + s[2] - 0.008;
        m.sheet(&[[0.0, y, z + 0.022], [0.0, y, z - 0.028]], &[[0.0, y + 0.034, z - 0.018], [0.0, y + 0.034, z - 0.024]], [2, 2], false, &|_, _, o| (o.mat, o.c, o.limb, o.w) = (REPTILE, mul(top, 1.3), BODY, 1.0));
    }
    let skin = |_: &Spot, o: &mut V| (o.mat, o.c, o.w) = (REPTILE, top, 1.0);
    m.leg(0, [[0.120, 0.250, 0.43], [0.300, 0.265, 0.330], [0.350, 0.022, 0.460]], [0.050, 0.042, 0.032, 0.026, 0.024], 0.5, false, 14.0, &skin);
    m.leg(1, [[0.110, 0.225, -0.44], [0.330, 0.270, -0.300], [0.390, 0.022, -0.480]], [0.070, 0.054, 0.038, 0.030, 0.026], 0.0, false, 14.0, &skin);
    m.toes(0, [0.350, 0.022, 0.468], 0.012, &[(-0.6, 0.11), (-0.15, 0.16), (0.25, 0.17), (0.65, 0.14), (1.2, 0.10)], top, BLACK, REPTILE);
    m.toes(1, [0.390, 0.022, -0.470], 0.012, &[(-0.5, 0.11), (0.0, 0.18), (0.35, 0.24), (0.70, 0.27), (1.4, 0.13)], top, BLACK, REPTILE);
}

/// Shell: a dome of `half` measures over a flat floor at `y`, `rim` thick at its edge.
fn dome(m: &mut Make, y: f32, half: [f32; 3], rim: f32, n: [usize; 2], f: &dyn Fn(f32, f32, &mut V)) {
    let (rows, cols) = (m.n(n[0], 6), m.n(n[1], 10));
    m.grid(rows, cols, true, false, &|j, i| {
        let t = j as f32 / rows as f32;
        let a = if i == cols { 0.0 } else { i as f32 / cols as f32 * TAU };
        // Over the top, round the rim and in below
        let (r, h) = if t < 0.72 { let q = t / 0.72 * TAU * 0.25; (q.sin(), q.cos()) } else { let q = (t - 0.72) / 0.28; (1.0 - q, -rim * (1.0 - (1.0 - (q * 6.0).min(1.0)).powi(2)).sqrt()) };
        let egg = 1.0 + 0.10 * a.cos() * r;
        let mut o = v([a.sin() * half[0] * r / egg, y + h * half[1], a.cos() * half[2] * r], [0.5; 3], SHELL);
        f(t, a, &mut o);
        (o, [a, r])
    });
}

fn tortoise(m: &mut Make) {
    m.hip = Some(0.22);
    m.rows[0] = [CREEP, 0.22, 1.0, 0.0];
    m.rows[1] = [0.72, 0.075, 0.030, 0.0];
    let c = [0.165, 0.145, 0.085];
    dome(m, 0.235, [0.345, 0.330, 0.440], 0.28, [30, 44], &|t, a, o| {
        (o.c, o.w) = if t < 0.74 { ([0.27, 0.185, 0.070], 9.0) } else { ([0.42, 0.33, 0.16], 0.0) };
        // Flared at the edge
        if (0.55..0.80).contains(&t) { let k = 1.0 + 0.05 * smooth(0.55, 0.70, t) * (1.0 + 0.6 * (a * 11.0).cos()); o.p[0] *= k; o.p[2] *= k }
    });
    m.loft(&[[0.0, 0.225, 0.26, 0.060, 0.058, 0.055], [0.0, 0.265, 0.42, 0.056, 0.055, 0.052], [0.0, 0.330, 0.54, 0.052, 0.052, 0.050], [0.0, 0.372, 0.61, 0.058, 0.052, 0.050], [0.0, 0.374, 0.665, 0.050, 0.044, 0.044], [0.0, 0.362, 0.705, 0.030, 0.026, 0.030]], [38, 22], [0.0, 0.014], 24.0, false, &|s, o| {
        (o.mat, o.c, o.w, o.limb, o.j) = (REPTILE, c, 1.0, NECK, smooth(0.0, 0.45, s.t) + smooth(0.45, 0.65, s.t));
        // Folds in the skin of the neck
        if s.t < 0.55 { o.p = add(o.p, mul([s.side, s.up, 0.0], 0.005 * (s.t * 90.0).sin())) }
    });
    m.feeds([0.235, 0.32], [0.365, 0.58], [0.345, 0.715], 0.015, 1.3);
    m.rod(&[([0.0, 0.345, 0.712], 0.013), ([0.0, 0.340, 0.700], 0.026)], [4, 10], false, &|_, o| (o.c, o.mat, o.limb, o.j) = ([0.10, 0.085, 0.05], HORN, NECK, 2.0));
    m.eyes([0.0450, 0.388, 0.652], 0.0105, [0.90, 0.15, 0.40], [0.10, 0.065, 0.03], NECK, 2.0);
    let skin = |_: &Spot, o: &mut V| (o.mat, o.c, o.w) = (REPTILE, c, 0.0);
    m.leg(0, [[0.190, 0.225, 0.265], [0.275, 0.165, 0.300], [0.265, 0.045, 0.290]], [0.075, 0.074, 0.068, 0.062, 0.066], 0.5, false, 13.0, &skin);
    m.leg(1, [[0.185, 0.215, -0.270], [0.265, 0.160, -0.260], [0.255, 0.045, -0.300]], [0.080, 0.078, 0.070, 0.062, 0.066], 0.0, false, 13.0, &skin);
    for (i, z) in [(0usize, 0.290f32), (1, -0.300)] {
        for k in 0..4 {
            let a = (k as f32 - 1.5) * 0.42;
            let x = if i == 0 { 0.265 } else { 0.255 };
            m.rod(&[([x + a.sin() * 0.050, 0.024, z + a.cos() * 0.052], 0.015), ([x + a.sin() * 0.074, 0.012, z + a.cos() * 0.076], 0.009)], [3, 7], true, &|_, o| (o.c, o.mat, o.limb, o.j) = ([0.30, 0.25, 0.15], HORN, LEG + i as f32 * 2.0, 3.0));
        }
    }
    m.rod(&[([0.0, 0.200, -0.40], 0.035), ([0.0, 0.140, -0.47], 0.020), ([0.0, 0.110, -0.49], 0.006)], [6, 9], false, &skin);
}

fn turtle(m: &mut Make) {
    m.rows[0] = [FLY, 0.0, 1.0, 18.0];
    let skin = [0.125, 0.135, 0.075];
    dome(m, 0.0, [0.315, 0.125, 0.400], 0.42, [30, 48], &|t, a, o| {
        (o.c, o.w) = if t < 0.74 { ([0.155, 0.090, 0.032], 8.0) } else { ([0.56, 0.50, 0.30], 0.0) };
        // Pointed behind
        o.p[0] *= 1.0 - 0.30 * smooth(0.0, -0.40, o.p[2]);
        if (0.50..0.80).contains(&t) { let k = 1.0 + 0.045 * smooth(0.55, 0.70, t) * (0.6 + (a * 12.0).cos()); o.p[0] *= k; o.p[2] *= k }
    });
    m.loft(&lie(&[[0.27, 0.0, 0.070, 0.058, 0.056], [0.38, 0.012, 0.060, 0.056, 0.052], [0.46, 0.022, 0.066, 0.060, 0.054], [0.53, 0.022, 0.056, 0.050, 0.046], [0.585, 0.010, 0.026, 0.026, 0.026]]), [28, 24], [0.0, 0.012], 16.0, false, &|s, o| (o.mat, o.c, o.w) = (REPTILE, blend(skin, [0.55, 0.50, 0.32], smooth(-0.1, -0.6, s.up)), 0.5));
    m.eyes([0.0520, 0.036, 0.520], 0.0125, [0.90, 0.10, 0.42], [0.05, 0.04, 0.03], BODY, 0.0);
    m.rows[15] = [0.215, -0.008, 0.24, 0.22];
    m.rows[16] = [0.55, 0.04, 0.35, 0.45];
    m.blade(&[([0.190, -0.012, 0.255], 0.062, 0.028), ([0.320, -0.012, 0.275], 0.066, 0.018), ([0.450, -0.012, 0.225], 0.060, 0.012), ([0.570, -0.012, 0.105], 0.040, 0.008), ([0.650, -0.012, -0.010], 0.020, 0.004), ([0.670, -0.012, -0.050], 0.004, 0.001)], [26, 14], true, &|s, o| (o.mat, o.c, o.limb, o.w) = (REPTILE, if s.up < 0.0 { [0.52, 0.48, 0.32] } else { skin }, WING, 0.5));
    m.blade(&[([0.150, -0.012, -0.270], 0.045, 0.018), ([0.225, -0.014, -0.350], 0.050, 0.010), ([0.270, -0.016, -0.420], 0.040, 0.006), ([0.285, -0.016, -0.470], 0.008, 0.002)], [12, 12], true, &|s, o| (o.mat, o.c, o.limb, o.j, o.w) = (REPTILE, skin, FLAP, s.t, 0.5));
    m.rod(&[([0.0, -0.01, -0.36], 0.025), ([0.0, -0.012, -0.45], 0.006)], [4, 8], false, &|_, o| (o.mat, o.c) = (REPTILE, skin));
}

fn frog(m: &mut Make) {
    m.hip = Some(0.30);
    m.rows[0] = [HOP, 0.30, 1.0, 19.0];
    m.rows[1] = [0.5, 0.12, 0.05, 0.0];
    let (top, low) = ([0.075, 0.240, 0.030], [0.60, 0.60, 0.40]);
    // The back slopes from the hips down to the seat
    let line = lie(&[[-0.34, 0.085, 0.055, 0.050, 0.045], [-0.22, 0.150, 0.135, 0.105, 0.105], [-0.06, 0.205, 0.180, 0.135, 0.140], [0.10, 0.245, 0.188, 0.130, 0.140], [0.24, 0.272, 0.172, 0.105, 0.115], [0.34, 0.272, 0.138, 0.078, 0.084], [0.43, 0.260, 0.082, 0.045, 0.050]]);
    m.loft(&line, [42, 34], [0.02, 0.022], 20.0, false, &|s, o| (o.c, o.w) = (blend(top, low, smooth(-0.10, -0.55, s.up)), 0.45));
    crease(m, &line, &[[0.428, 1.75], [0.35, 1.78], [0.235, 1.72]], 0.005, [0.03, 0.05, 0.02]);
    m.rod(&[([0.100, 0.345, 0.235], 0.052), ([0.102, 0.352, 0.285], 0.048)], [5, 12], true, &|_, o| (o.c, o.w) = (top, 0.45));
    m.eyes([0.122, 0.368, 0.268], 0.046, [0.80, 0.28, 0.52], [0.62, 0.42, 0.07], BODY, 0.0);
    let skin = |s: &Spot, o: &mut V| (o.c, o.w) = (blend(mul(top, 0.8 + 0.5 * smooth(-0.2, 0.3, (s.t * 16.0).sin())), low, smooth(0.0, -0.8, s.up) * 0.5), 0.45);
    m.leg(0, [[0.135, 0.190, 0.160], [0.225, 0.130, 0.090], [0.215, 0.020, 0.215]], [0.048, 0.040, 0.030, 0.026, 0.020], 0.0, false, 10.0, &skin);
    // Hind legs folded: thigh forward, shin back, long foot
    m.leg(1, [[0.095, 0.130, -0.240], [0.300, 0.180, 0.040], [0.235, 0.040, -0.235]], [0.078, 0.080, 0.042, 0.040, 0.024], 0.0, false, 10.0, &skin);
    m.toes(0, [0.215, 0.020, 0.220], 0.013, &[(-0.7, 0.09), (-0.1, 0.11), (0.45, 0.11), (1.1, 0.09)], top, mul(top, 1.4), SKIN);
    m.toes(1, [0.235, 0.030, -0.230], 0.015, &[(0.10, 0.20), (0.32, 0.27), (0.54, 0.31), (0.78, 0.25), (1.1, 0.17)], top, mul(top, 1.4), SKIN);
    let f = [0.235, 0.020, -0.225];
    m.sheet(&[f, f, f, f], &[[0.255, 0.010, -0.06], [0.305, 0.010, -0.015], [0.365, 0.010, -0.01], [0.385, 0.010, -0.09]], [9, 4], true, &|_, _, o| (o.c, o.w, o.limb, o.j) = (mul(top, 0.8), 0.5, LEG + 2.0, 3.0));
}

// ------------------------------------------------------------------------------------------- those without a backbone

/// Pincer: a palm, a fixed finger and a moving one.
fn claw(m: &mut Make, palm: [P; 2], r: f32, tip: P, spread: f32, c: Rgb, end: Rgb) {
    let [a, b] = palm;
    let d = sub(tip, b);
    m.loft(&[[a[0], a[1], a[2], r * 0.35, r * 0.30, r * 0.30], [mix(a[0], b[0], 0.45), mix(a[1], b[1], 0.45), mix(a[2], b[2], 0.45), r * 0.95, r * 0.62, r * 0.62], [b[0], b[1], b[2], r, r * 0.55, r * 0.55], [b[0] + d[0] * 0.2, b[1] + d[1] * 0.2, b[2] + d[2] * 0.2, r * 0.72, r * 0.40, r * 0.40]], [16, 14], [r * 0.2, r * 0.2], 12.0, true, &|_, o| (o.c, o.mat) = (c, HORN));
    for (e, w) in [(1.0f32, 0.40f32), (-1.0, 0.30)] {
        let x = |t: f32| e * r * spread * (1.0 - t * t) * 0.75 + e * r * 0.12;
        let at = |t: f32| (add(add(b, mul(d, t)), [x(t), 0.0, 0.0]), r * w * (1.0 - 0.85 * t));
        m.rod(&[at(0.0), at(0.35), at(0.70), at(1.0)], [10, 8], true, &|s, o| (o.c, o.mat) = (blend(c, end, smooth(0.35, 0.75, s.t)), HORN));
    }
}

fn crab(m: &mut Make) {
    m.hip = Some(0.20);
    m.rows[0] = [SCUTTLE, 0.20, 1.0, 20.0];
    m.rows[1] = [0.55, 0.10, 0.05, 0.0];
    let (c, low) = ([0.46, 0.085, 0.028], [0.62, 0.42, 0.26]);
    // Shell, wider ahead, with teeth along its front
    let (rows, cols) = (m.n(22, 6), m.n(48, 12));
    m.grid(rows, cols, true, false, &|j, i| {
        let q = j as f32 / rows as f32 * TAU * 0.5;
        let a = if i == cols { 0.0 } else { i as f32 / cols as f32 * TAU };
        let (r, h) = (q.sin().max(0.0).powf(0.75), q.cos());
        let ahead = a.cos();
        let teeth = smooth(0.15, 0.5, ahead) * (a * 21.0).sin().abs() * 0.045 * smooth(0.8, 1.0, r);
        let r = r + teeth;
        let mut o = v([a.sin() * 0.285 * r * (1.0 + 0.12 * ahead), 0.215 + h * if h > 0.0 { 0.085 } else { 0.060 } + 0.012 * r * ahead, 0.02 + ahead * 0.195 * r], if h > -0.15 { c } else { low }, HORN);
        o.w = 1.0;
        (o, [0.0; 2])
    });
    for (e, i) in [(0.10f32, 0), (0.02, 1), (-0.06, 2), (-0.13, 3)] {
        let sweep = e * 1.7;
        m.leg(i, [[0.205, 0.190, e], [0.375, 0.310, sweep], [0.490, 0.012, sweep * 1.35]], [0.028, 0.032, 0.024, 0.018, 0.004], (i as f32 * 0.25) % 1.0, true, 8.0, &|s, o| (o.c, o.mat) = (blend(blend(c, [0.62, 0.22, 0.10], 0.5), [0.10, 0.03, 0.02], smooth(0.85, 1.0, s.t)), HORN));
    }
    m.rod(&[([0.205, 0.200, 0.145], 0.034), ([0.300, 0.215, 0.200], 0.036), ([0.305, 0.205, 0.265], 0.028)], [10, 10], true, &|_, o| (o.c, o.mat) = (c, HORN));
    claw(m, [[0.305, 0.205, 0.260], [0.255, 0.205, 0.370]], 0.072, [0.195, 0.200, 0.500], 0.62, blend(c, [0.66, 0.24, 0.12], 0.4), [0.05, 0.025, 0.02]);
    m.rod(&[([0.066, 0.225, 0.195], 0.0095), ([0.076, 0.285, 0.220], 0.0080)], [4, 6], true, &|_, o| (o.c, o.mat) = (c, HORN));
    m.eyes([0.077, 0.302, 0.224], 0.0190, [0.5, 0.3, 0.8], [0.018, 0.015, 0.015], BODY, 0.0);
}

fn lobster(m: &mut Make) {
    m.hip = Some(0.12);
    m.rows[0] = [SCUTTLE, 0.12, 1.0, 20.0];
    m.rows[1] = [0.55, 0.05, 0.03, 0.0];
    let c = [0.150, 0.040, 0.022];
    let line = lie(&[[-0.40, 0.066, 0.034, 0.020, 0.020], [-0.32, 0.082, 0.048, 0.032, 0.030], [-0.20, 0.108, 0.060, 0.044, 0.040], [-0.09, 0.122, 0.064, 0.050, 0.046], [-0.03, 0.126, 0.066, 0.056, 0.050], [0.08, 0.128, 0.066, 0.058, 0.052], [0.17, 0.132, 0.048, 0.044, 0.042], [0.225, 0.142, 0.022, 0.016, 0.022], [0.275, 0.152, 0.004, 0.004, 0.004]]);
    m.loft(&line, [96, 22], [0.01, 0.0], 14.0, false, &|s, o| {
        let z = s.p[2];
        // Rings of the tail, one sliding under the next
        let ring = if z < -0.055 { ((z + 0.42) * 16.5).fract() } else { 0.0 };
        let k = 1.0 + 0.10 * (ring - 0.5) * step(z, -0.055);
        let q = at_z(&line, z);
        o.p = [s.p[0] * k, q[0] + (s.p[1] - q[0]) * k, z];
        (o.c, o.mat, o.w) = (blend(mul(c, 1.0 + 0.5 * ring), [0.42, 0.24, 0.13], smooth(-0.3, -0.8, s.up)), HORN, 1.0);
    });
    for i in 0..4 {
        let z = 0.105 - 0.045 * i as f32;
        let f = z + 0.05 - 0.05 * i as f32;
        m.leg(i, [[0.045, 0.110, z], [0.130, 0.165, mix(z, f, 0.5)], [0.205, 0.006, f]], [0.012, 0.012, 0.010, 0.008, 0.003], (i as f32 * 0.25) % 1.0, false, 8.0, &|_, o| (o.c, o.mat) = (mul(c, 1.3), HORN));
    }
    m.rod(&[([0.040, 0.120, 0.150], 0.018), ([0.105, 0.130, 0.205], 0.022), ([0.135, 0.120, 0.275], 0.020)], [10, 9], true, &|_, o| (o.c, o.mat) = (c, HORN));
    claw(m, [[0.135, 0.120, 0.270], [0.135, 0.118, 0.370]], 0.046, [0.110, 0.114, 0.500], 0.45, mul(c, 1.35), [0.40, 0.15, 0.08]);
    m.rod(&[([0.022, 0.146, 0.215], 0.0070), ([0.060, 0.205, 0.330], 0.0042), ([0.150, 0.275, 0.300], 0.0030), ([0.270, 0.290, 0.060], 0.0010)], [22, 5], true, &|s, o| (o.c, o.mat, o.limb, o.j) = ([0.36, 0.10, 0.05], HORN, SOFT, s.t * 0.5));
    m.rows[17] = [0.10, 0.8, 0.0, 0.0];
    m.eyes([0.026, 0.166, 0.205], 0.0105, [0.6, 0.4, 0.7], [0.015, 0.013, 0.013], BODY, 0.0);
    // Fan of the tail
    for (a, l) in [(0.0f32, 0.115f32), (0.42, 0.120), (0.85, 0.110)] {
        let d = [a.sin(), -0.12, -a.cos()];
        m.blade(&[([a.sin() * 0.015, 0.064, -0.395], 0.012, 0.006), (add([0.0, 0.064, -0.395], mul(d, l * 0.55)), 0.034, 0.005), (add([0.0, 0.064, -0.395], mul(d, l * 0.92)), 0.030, 0.003), (add([0.0, 0.064, -0.395], mul(d, l)), 0.010, 0.002)], [9, 10], a > 0.0, &|s, o| {
            // Across their length, not along the body
            let (dx, dz) = (s.side * 0.036 * (s.t * 3.0).sin().max(0.2) * a.cos(), s.side * 0.036 * (s.t * 3.0).sin().max(0.2) * a.sin());
            let q = add([0.0, 0.064, -0.395], mul(d, l * s.t));
            o.p = [q[0] + dx + a.sin() * 0.012, q[1] + 0.004 * s.up.signum(), q[2] + dz];
            (o.c, o.mat) = (blend(c, [0.34, 0.12, 0.06], s.t), HORN);
        });
    }
}

fn jelly(m: &mut Make, glow: bool) {
    m.rows[0] = [PULSE, 0.0, 1.0, 0.0];
    let (rim, crown, mark) = if glow { ([0.10, 0.30, 0.75], [0.16, 0.42, 0.80], [0.35, 0.90, 1.0]) } else { ([0.62, 0.36, 0.46], [0.70, 0.60, 0.68], [0.50, 0.16, 0.22]) };
    // Bell with a scalloped edge, drawn in a little below
    let (rows, cols) = (m.n(26, 7), m.n(64, 16));
    for inner in [false, true] {
        m.grid(rows, cols, true, false, &|j, i| {
            let t = j as f32 / rows as f32;
            let a = if i == cols { 0.0 } else { i as f32 / cols as f32 * TAU };
            let q = t * 1.85;
            let lobe = smooth(0.80, 1.0, t) * (a * 8.0).cos().abs();
            let k = if inner { 0.90 } else { 1.0 };
            let r = 0.345 * q.sin().max(0.0) * k;
            let y = 0.66 + (0.31 * q.cos() - 0.045 * lobe) * if inner { 0.72 } else { 1.0 };
            let stripe = smooth(0.80, 0.98, (a * 8.0).cos().abs()) * smooth(0.12, 0.35, t);
            let mut o = v([a.sin() * r, y, a.cos() * r], blend(blend(crown, rim, t), mark, 0.75 * stripe), if glow && stripe > 0.6 && !inner { GLOW } else { GLASS });
            o.w = if o.mat == GLOW { 1.6 } else { 0.40 + 0.35 * stripe + 0.25 * smooth(0.85, 1.0, t) };
            (o, [a, t])
        });
    }
    // Four rings in the crown
    for i in 0..4 {
        let a = (i as f32 + 0.5) * TAU / 4.0;
        let c = [a.sin() * 0.115, 0.80, a.cos() * 0.115];
        let ring: Vec<(P, f32)> = (0..=8).map(|k| { let b = 0.5 + k as f32 / 8.0 * 5.2; ([c[0] + b.cos() * 0.062, c[1] - 0.02, c[2] + b.sin() * 0.062], 0.014) }).collect();
        m.rod(&ring, [18, 6], false, &|_, o| (o.c, o.mat, o.w) = (mark, if glow { GLOW } else { GLASS }, if glow { 1.2 } else { 0.85 }));
    }
    // Frilled arms in the middle, threads from the rim
    for i in 0..4 {
        let a = i as f32 * TAU / 4.0 + 0.3;
        let (rows, cols) = (m.n(40, 8), 4);
        m.grid(rows, cols, false, false, &|j, i| {
            let (t, x) = (j as f32 / rows as f32, i as f32 / cols as f32 * 2.0 - 1.0);
            let w = 0.050 * (1.0 - t * 0.85);
            let f = (t * 46.0 + x * 1.4 + a).sin() * w * 0.55 * x.abs();
            let r = 0.045 + 0.05 * t;
            let mut o = v([a.sin() * r + a.cos() * x * w + a.sin() * f, 0.70 - 0.66 * t, a.cos() * r - a.sin() * x * w + a.cos() * f], blend(crown, rim, t), GLASS);
            (o.limb, o.j, o.w, o.o) = (SOFT, t, 0.62, 0.3);
            (o, [x, t])
        });
    }
    let n = m.n(36, 9);
    for i in 0..n {
        let a = (i as f32 + 0.3 * rnd(i)) / n as f32 * TAU;
        let l = 0.50 + 0.45 * rnd(i + 60);
        let at = |t: f32| [a.sin() * mix(0.325, 0.27, t), 0.565 - l * t, a.cos() * mix(0.325, 0.27, t)];
        m.rod(&[(at(0.0), 0.0042), (at(0.35), 0.0034), (at(0.7), 0.0026), (at(1.0), 0.0010)], [16, 3], false, &|s, o| (o.c, o.mat, o.w, o.limb, o.j) = (rim, GLASS, 0.75, SOFT, s.t));
    }
    m.rows[17] = [0.16, 0.6, 0.0, 0.0];
}

fn octopus(m: &mut Make) {
    m.rows[0] = [0.0, 0.0, 1.0, 21.0];
    let (c, low) = ([0.36, 0.105, 0.055], [0.62, 0.40, 0.30]);
    m.loft(&lie(&[[-0.40, 0.30, 0.050, 0.048, 0.050], [-0.31, 0.33, 0.130, 0.110, 0.115], [-0.18, 0.335, 0.165, 0.135, 0.140], [-0.05, 0.300, 0.130, 0.120, 0.125], [0.03, 0.255, 0.100, 0.105, 0.110], [0.10, 0.215, 0.110, 0.095, 0.095], [0.16, 0.165, 0.090, 0.060, 0.070]]), [46, 34], [0.03, 0.03], 20.0, false, &|s, o| (o.c, o.w) = (blend(c, low, smooth(-0.4, -0.9, s.up) * 0.6), 1.0));
    m.rod(&[([0.082, 0.300, 0.060], 0.044), ([0.090, 0.318, 0.085], 0.036)], [6, 12], true, &|_, o| (o.c, o.w) = (c, 1.0));
    m.eyes([0.104, 0.322, 0.090], 0.0285, [0.90, 0.25, 0.35], [0.55, 0.40, 0.12], BODY, 0.0);
    m.rod(&[([0.075, 0.235, -0.02], 0.026), ([0.130, 0.215, 0.010], 0.020), ([0.150, 0.215, 0.040], 0.018)], [7, 9], false, &|_, o| (o.c, o.w) = (c, 0.6));
    for i in 0..8 {
        let a = (i as f32 + 0.5) / 8.0 * TAU;
        let curl = if i % 2 == 0 { 1.0 } else { -1.0 } * (0.5 + 0.5 * rnd(i * 5));
        let l = 0.50 + 0.12 * rnd(i * 3);
        let at = |t: f32, y: f32| { let b = a + curl * 1.3 * t * t; [b.sin() * (0.05 + l * t), y, 0.05 + b.cos() * (0.05 + l * t) * 0.95] };
        let r = [0.058, 0.046, 0.036, 0.026, 0.017, 0.008];
        let path: Vec<[f32; 6]> = (0..6).map(|k| { let p = at(k as f32 / 5.0, [0.190, 0.085, 0.040, 0.030, 0.040, 0.085][k]); [p[0], p[1], p[2], r[k], r[k], r[k] * 0.8] }).collect();
        m.loft(&path, [46, 12], [0.01, 0.004], 12.0, false, &|s, o| {
            (o.c, o.w, o.limb, o.j, o.o) = (blend(c, low, 0.25 * s.t), 1.0, SOFT, smooth(0.08, 1.0, s.t), 1.0);
        });
        // Suckers in two rows along the underside
        for k in 0..m.n(11, 0) * 2 {
            let t = 0.12 + 0.80 * (k / 2) as f32 / 11.0;
            let q = read(&path, t * 5.0);
            let g = read(&path, t * 5.0 + 0.05);
            let d = unit([g[0] - q[0], 0.0, g[2] - q[2]]);
            let e = if k % 2 == 0 { 0.55 } else { -0.55 };
            let p = [q[0] - d[2] * q[3] * e, q[1] - q[3] * 0.62, q[2] + d[0] * q[3] * e];
            m.rod(&[(p, q[3] * 0.26), (add(p, [-d[2] * q[3] * e * 0.25, -q[3] * 0.22, d[0] * q[3] * e * 0.25]), q[3] * 0.30)], [2, 6], false, &|_, o| (o.c, o.limb, o.j) = ([0.72, 0.56, 0.46], SOFT, smooth(0.08, 1.0, t)));
        }
    }
    // Web between the arms
    let (rows, cols) = (m.n(6, 2), m.n(48, 16));
    m.grid(rows, cols, true, false, &|j, i| {
        let (t, a) = (j as f32 / rows as f32, if i == cols { 0.0 } else { i as f32 / cols as f32 * TAU });
        let arm = (a * 4.0).sin().abs();
        let r = mix(0.050, 0.120 + 0.085 * arm, t);
        (V { limb: SOFT, j: 0.10 * t, w: 1.0, ..v([a.sin() * r, mix(0.205, 0.075 + 0.015 * arm, t.powf(0.7)), 0.05 + a.cos() * r], blend(c, low, 0.2 * t), SKIN) }, [0.0; 2])
    });
    m.rows[17] = [0.10, 0.45, 0.0, 0.0];
}

fn squid(m: &mut Make) {
    m.rows[0] = [SWIM, 0.0, 1.0, 21.0];
    m.rows[1] = [0.0, 0.0, 0.0, 0.25];
    let c = [0.46, 0.15, 0.13];
    m.loft(&lie(&[[-0.175, 0.0, 0.046, 0.046, 0.046], [-0.125, 0.0, 0.054, 0.052, 0.052], [-0.085, 0.0, 0.048, 0.046, 0.046], [-0.065, 0.0, 0.068, 0.068, 0.068], [0.05, 0.0, 0.074, 0.074, 0.074], [0.22, 0.0, 0.060, 0.060, 0.060], [0.36, 0.0, 0.034, 0.034, 0.034], [0.485, 0.0, 0.006, 0.006, 0.006]]), [44, 26], [0.02, 0.01], 20.0, false, &|s, o| (o.c, o.w) = (blend(c, [0.66, 0.44, 0.40], smooth(-0.2, -0.8, s.up) * 0.7), 0.7));
    m.eyes([0.048, 0.004, -0.122], 0.0225, [0.97, 0.05, -0.2], [0.50, 0.46, 0.36], BODY, 0.0);
    m.blade(&[([0.020, 0.004, 0.330], 0.125, 0.008), ([0.085, 0.004, 0.330], 0.085, 0.006), ([0.150, 0.004, 0.320], 0.030, 0.003), ([0.170, 0.004, 0.315], 0.005, 0.001)], [14, 14], true, &|s, o| (o.c, o.w, o.limb, o.j) = (c, 0.7, FLAP, s.t));
    for i in 0..8 {
        let a = (i as f32 + 0.5) / 8.0 * TAU;
        let at = |t: f32, r: f32| [a.sin() * r, a.cos() * r, -0.165 - 0.27 * t];
        m.rod(&[(at(0.0, 0.030), 0.0165), (at(0.35, 0.040), 0.0125), (at(0.7, 0.036), 0.0075), (at(1.0, 0.022), 0.0015)], [18, 8], false, &|s, o| (o.c, o.w, o.limb, o.j) = (blend(c, [0.70, 0.50, 0.46], 0.4 * s.t), 0.7, SOFT, s.t));
    }
    m.rod(&[([0.022, -0.010, -0.165], 0.0085), ([0.034, -0.016, -0.36], 0.0055), ([0.040, -0.014, -0.56], 0.0050), ([0.040, -0.012, -0.62], 0.0125), ([0.036, -0.010, -0.68], 0.0110), ([0.032, -0.008, -0.72], 0.0015)], [28, 7], true, &|s, o| (o.c, o.w, o.limb, o.j) = (blend(c, [0.72, 0.54, 0.50], 0.5), 0.7, SOFT, s.t));
    m.rows[17] = [0.09, 0.6, 0.0, 0.0];
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::creature::LEVELS;

    #[test]
    fn all_others_are_sound() {
        for k in Beast::ALL.iter().copied().filter(|k| made(*k)) {
            let t0 = std::time::Instant::now();
            let sizes: Vec<usize> = LEVELS.iter().map(|q| {
                let (v, i) = build(k, *q);
                let n = v.len() / CRITTER_FLOATS;
                assert!(n < 65_536 && !i.is_empty() && i.iter().all(|x| (*x as usize) < n), "{k:?}: {n}");
                assert!(v.iter().all(|x| x.is_finite()), "{k:?}");
                for v in v.chunks_exact(CRITTER_FLOATS) {
                    assert!(len([v[0], v[1], v[2]]) < 3.5, "{k:?}: {:?}", &v[..3]);
                    let l = len([v[3], v[4], v[5]]);
                    assert!(l < 1.01, "{k:?}: normal of {l}");
                }
                n
            }).collect();
            let t = traits(k);
            println!("{k:?}: {sizes:?} vertices, {:.0} ms, size {:.2}, hip {:?}", t0.elapsed().as_secs_f32() * 1e3, t.size, t.hip);
            assert!(sizes[0] < 30_000 && sizes[2] < 3_400, "{k:?}: {sizes:?}");
        }
    }
}
