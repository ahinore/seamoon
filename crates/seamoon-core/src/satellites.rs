//! Artificial satellites: a dozen with a name on orbits of their own, and a few around every space station.
//!
//! Local axes: `+y` away from the globe, the sun somewhere between `+y` and `+z`, so that arrays along `x` have only to
//! be tipped to face it. Metres, true to size.

use std::cell::Cell;
use std::f64::consts::{FRAC_PI_2, PI, TAU};
use std::sync::OnceLock;

use crate::habitat_shapes::soft;
use crate::landmarks::LmBuilder;
use crate::math::{smoothstep, DVec3};
use crate::monuments::lathe;
use crate::noise::hash3a;
use crate::structures::{all_structures, mat, tangent_frame};
use crate::terrain::R_EARTH;
use crate::works::{tube, turned};

type Rgb = [f32; 3];
type P = [f64; 3];

const NONE: (f64, f64) = (0.0, 0.0);
const GOLD: Rgb = [0.78, 0.52, 0.18];
const SILVER: Rgb = [0.62, 0.63, 0.66];
const WHITE: Rgb = [0.78, 0.78, 0.76];
const GREY: Rgb = [0.40, 0.42, 0.45];
const DARK: Rgb = [0.07, 0.075, 0.085];
const CELL: Rgb = [0.014, 0.024, 0.075];
const COPPER: Rgb = [0.55, 0.27, 0.12];
const LENS: Rgb = [0.02, 0.03, 0.07];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    /// Relays from the ring above the equator.
    Comms,
    Weather,
    Navigation,
    Telescope,
    /// Mirror of many pieces behind a sunshade.
    Mirror,
    /// Modules, a truss and great arrays.
    Modules,
    /// Many flat ones in a row.
    Train,
    /// A mesh dish as wide as a house.
    Relay,
    PowerPlant,
    Depot,
    Debris,
}

pub const KINDS: [Kind; 11] = [
    Kind::Comms, Kind::Weather, Kind::Navigation, Kind::Telescope, Kind::Mirror, Kind::Modules, Kind::Train, Kind::Relay, Kind::PowerPlant, Kind::Depot,
    Kind::Debris,
];

impl Kind {
    pub fn label(self) -> &'static str {
        match self {
            Kind::Comms => "通信衛星",
            Kind::Weather => "地球観測衛星",
            Kind::Navigation => "航法衛星",
            Kind::Telescope => "宇宙望遠鏡",
            Kind::Mirror => "分割鏡の宇宙望遠鏡",
            Kind::Modules => "モジュール式の宇宙ステーション",
            Kind::Train => "小型通信衛星の列",
            Kind::Relay => "大型アンテナ衛星",
            Kind::PowerPlant => "宇宙太陽光発電所",
            Kind::Depot => "燃料補給所",
            Kind::Debris => "ロケットの残骸",
        }
    }

    /// Ball that holds all of it.
    fn radius(self) -> f64 {
        match self {
            Kind::Comms => 19.0,
            Kind::Weather => 14.0,
            Kind::Navigation => 11.0,
            Kind::Telescope => 11.0,
            Kind::Mirror => 14.0,
            Kind::Modules => 69.0,
            Kind::Train => 130.0,
            Kind::Relay => 24.0,
            Kind::PowerPlant => 420.0,
            Kind::Depot => 48.0,
            Kind::Debris => 42.0,
        }
    }
}

pub struct Satellite {
    /// Only those one can travel to have one.
    pub name: &'static str,
    pub kind: Kind,
    /// Relative to the centre of the globe it belongs to.
    pub center: DVec3,
    pub on_moon: bool,
    pub radius: f64,
    seed: i32,
}

/// Something solid: middle relative to the satellite, axes, half its size along them.
pub struct Block {
    c: DVec3,
    axes: [DVec3; 3],
    half: P,
}

#[derive(Default)]
pub struct Model {
    pub verts: Vec<f32>,
    pub indices: Vec<u32>,
    pub blocks: Vec<Block>,
}

thread_local! {
    static SUN: Cell<(DVec3, u32)> = const { Cell::new((DVec3 { x: 0.6, y: 0.5, z: 0.62 }, 0)) };
}

/// Arrays follow the sun, a few degrees at a time.
pub fn set_sun(d: DVec3) {
    let (old, n) = SUN.get();
    if old.normalize().dot(d) < 0.997 {
        SUN.set((d, n + 1));
    }
}

/// Changes whenever the satellites have turned.
pub fn attitude() -> u32 {
    SUN.get().1
}

/// Name, kind, latitude, longitude, height in km. The heights are those of the real ones.
const NAMED: [(&str, Kind, f64, f64, f64); 12] = [
    ("ひばり", Kind::Modules, 41.0, 150.0, 418.0),
    ("天眼", Kind::Telescope, 22.0, -60.0, 540.0),
    ("金鏡", Kind::Mirror, -4.0, 95.0, 460_000.0),
    ("こだま3号", Kind::Comms, 0.0, 128.0, 35_786.0),
    ("いわし雲", Kind::Weather, 58.0, 20.0, 705.0),
    ("みちしるべ", Kind::Navigation, 38.0, -110.0, 20_200.0),
    ("てんとう虫", Kind::Train, 12.0, 60.0, 550.0),
    ("おおみみ", Kind::Relay, 0.0, -30.0, 36_020.0),
    ("ひまわり畑", Kind::PowerPlant, 0.0, -150.0, 35_100.0),
    ("ひょうたん", Kind::Depot, -28.0, 10.0, 620.0),
    ("ひろいもの", Kind::Debris, -48.0, -140.0, 860.0),
    ("つばめ", Kind::Weather, -20.0, -100.0, 790.0),
];

/// Those with a name first.
pub fn satellites() -> &'static [Satellite] {
    static S: OnceLock<Vec<Satellite>> = OnceLock::new();
    S.get_or_init(|| {
        let mut out: Vec<Satellite> = NAMED.iter().enumerate().map(|(i, &(name, kind, la, lo, km))| {
            let (la, lo) = (la.to_radians(), lo.to_radians());
            let d = DVec3::new(la.cos() * lo.cos(), la.sin(), la.cos() * lo.sin());
            Satellite { name, kind, center: d.scale(R_EARTH + km * 1000.0), on_moon: false, radius: kind.radius(), seed: 50 + i as i32 }
        }).collect();
        for (i, s) in all_structures().iter().enumerate().filter(|e| e.1.afloat()) {
            let h = |k: i32, j: i32| hash3a(i as i32, k, j, 6301);
            const COMPANIONS: [Kind; 8] = [Kind::Comms, Kind::Weather, Kind::Debris, Kind::Depot, Kind::Navigation, Kind::Relay, Kind::Train, Kind::Telescope];
            for k in 0..5 {
                let kind = COMPANIONS[(i * 3 + k as usize * 5) % 8];
                // Off to the sides: ships come and go along the axis
                let a = TAU * (k as f64 + 0.7 * h(k, 1)) / 5.0;
                let far = s.radius * 0.95 + 150.0 + 2_600.0 * h(k, 2).powi(2) + kind.radius();
                let c = s.right.scale(a.cos() * far).add(s.up.scale(a.sin() * far)).add(s.fwd.scale((h(k, 3) - 0.5) * 1.6 * far));
                out.push(Satellite { name: "", kind, center: s.center.add(c), on_moon: s.on_moon, radius: kind.radius(), seed: i as i32 * 8 + k });
            }
        }
        out
    })
}

/// Number of those one can travel to.
pub fn num_named() -> usize {
    NAMED.len()
}

impl Satellite {
    pub fn center_abs(&self, moon: DVec3) -> DVec3 {
        if self.on_moon { moon.add(self.center) } else { self.center }
    }

    /// `(right, up, forward)`, and the way to the sun.
    fn frame(&self) -> ([DVec3; 3], DVec3) {
        let sun = SUN.get().0.normalize();
        let up = self.center.normalize();
        let level = sun.sub(up.scale(sun.dot(up)));
        if matches!(self.kind, Kind::Debris | Kind::Depot) || level.len() < 0.02 {
            let (right, fwd) = tangent_frame(up, self.seed as f64 * 2.4);
            return ([right, up, fwd], sun);
        }
        let fwd = level.normalize();
        ([fwd.cross(up).normalize(), up, fwd], sun)
    }

    /// Where one comes to rest, relative to the Earth, what one looks at and which way is up.
    pub fn approach(&self) -> (DVec3, DVec3, DVec3) {
        let ([right, up, fwd], sun) = self.frame();
        // With the sun behind one's shoulder, the globe below
        let side = right.scale(0.62).add(fwd.scale(0.55 * if sun.dot(fwd) < 0.0 { -1.0 } else { 1.0 })).add(up.scale(0.42)).normalize();
        (self.center.add(side.scale(self.radius * 1.9)), self.center, up)
    }

    /// Everything relative to its middle, in the axes of the world.
    pub fn build(&self) -> Model {
        let ([right, up, fwd], sun) = self.frame();
        let tip = sun.dot(fwd).atan2(sun.dot(up));
        let mut m = Model::default();
        let mut lights = Vec::new();
        let mut b = LmBuilder { verts: &mut m.verts, indices: &mut m.indices, lights: &mut lights, origin: DVec3::ZERO, right, up, fwd };
        let (b, o) = (&mut b, &mut m.blocks);
        let seed = self.seed;
        match self.kind {
            Kind::Comms => comms(b, o, tip, seed),
            Kind::Weather => weather(b, o, tip, seed),
            Kind::Navigation => navigation(b, o, tip),
            Kind::Telescope => telescope(b, o, tip),
            Kind::Mirror => mirror(b, o, tip),
            Kind::Modules => modules(b, o, tip),
            Kind::Train => train(b, o, tip),
            Kind::Relay => relay(b, o, tip),
            Kind::PowerPlant => power_plant(b, o, tip),
            Kind::Depot => depot(b, o, seed),
            Kind::Debris => debris(b, o, seed),
        }
        m
    }
}

/// Room around `p` before the next satellite.
pub fn room(p: DVec3, moon: DVec3) -> f64 {
    satellites().iter().map(|s| (p.dist(s.center_abs(moon)) - s.radius).max(12.0)).fold(f64::INFINITY, f64::min)
}

thread_local! {
    static SOLID: std::cell::RefCell<Option<(usize, u32, Vec<Block>)>> = const { std::cell::RefCell::new(None) };
}

/// Keep a ball of radius `r` out of the satellites: `(push, normal)`.
pub fn push_out(p: DVec3, r: f64, moon: DVec3) -> Option<(DVec3, DVec3)> {
    let (i, s) = satellites().iter().enumerate().find(|(_, s)| p.dist(s.center_abs(moon)) < s.radius * 1.15 + r)?;
    SOLID.with_borrow_mut(|known| {
        if known.as_ref().is_none_or(|k| (k.0, k.1) != (i, attitude())) {
            *known = Some((i, attitude(), s.build().blocks));
        }
        let q = p.sub(s.center_abs(moon));
        known.as_ref()?.2.iter().find_map(|k| {
            let d = q.sub(k.c);
            let l: P = std::array::from_fn(|j| d.dot(k.axes[j]));
            let deep: P = std::array::from_fn(|j| k.half[j] + r - l[j].abs());
            let j = (0..3).min_by(|&a, &b| deep[a].total_cmp(&deep[b]))?;
            (deep[j] > 0.0).then(|| {
                let n = k.axes[j].scale(l[j].signum());
                (n.scale(deep[j]), n)
            })
        })
    })
}

fn solid(b: &LmBuilder, o: &mut Vec<Block>, x: (f64, f64), y: (f64, f64), z: (f64, f64)) {
    o.push(Block { c: b.pt((x.0 + x.1) * 0.5, (y.0 + y.1) * 0.5, (z.0 + z.1) * 0.5), axes: [b.right, b.up, b.fwd], half: [(x.1 - x.0) * 0.5, (y.1 - y.0) * 0.5, (z.1 - z.0) * 0.5] });
}

/// Box one bumps into.
fn case(b: &mut LmBuilder, o: &mut Vec<Block>, x: (f64, f64), y: (f64, f64), z: (f64, f64), col: Rgb, m: f32) {
    soft(b, x, y, z, 0.07, col, m);
    solid(b, o, x, y, z);
}

/// Turned about an axis along `z`; the rings run forwards.
fn drum(b: &mut LmBuilder, at: P, rings: &[(f64, f64)], n: usize, col: Rgb, m: f32) {
    turned(b, at, 0.0, FRAC_PI_2, |b| lathe(b, (0.0, 0.0), rings, n, NONE, col, m));
}

/// Lattice along `x` with four chords.
fn truss(b: &mut LmBuilder, x: (f64, f64), y: f64, z: f64, w: f64, r: f64, step: f64, col: Rgb) {
    let c = [[y - w, z - w], [y + w, z - w], [y + w, z + w], [y - w, z + w]];
    for e in c {
        tube(b, [x.0, e[0], e[1]], [x.1, e[0], e[1]], r, 8, col, mat::PAINT);
    }
    let n = ((x.1 - x.0) / step).round().max(1.0) as usize;
    let at = |i: usize| x.0 + (x.1 - x.0) * i as f64 / n as f64;
    for i in 0..=n {
        for j in 0..4 {
            let (p, q) = (c[j], c[(j + 1) % 4]);
            tube(b, [at(i), p[0], p[1]], [at(i), q[0], q[1]], r * 0.6, 5, col, mat::PAINT);
            if i < n {
                let (p, q) = if (i + j) % 2 == 0 { (p, q) } else { (q, p) };
                tube(b, [at(i), p[0], p[1]], [at(i + 1), q[0], q[1]], r * 0.5, 5, col, mat::PAINT);
            }
        }
    }
}

/// One panel of cells facing `+y`, framed, with stiffeners behind.
fn panel(b: &mut LmBuilder, x: (f64, f64), z: (f64, f64), cell: Rgb) {
    let e = 0.012 * (x.1 - x.0).min(z.1 - z.0) + 0.02;
    let t = e * 1.4;
    b.add_box(x.0, x.1, -t, 0.0, z.0, z.1, [0.46, 0.44, 0.40], mat::PAINT);
    // Four fields with a joint between them
    let (cx, cz) = ((x.0 + x.1) * 0.5, (z.0 + z.1) * 0.5);
    let up = b.up;
    for (a, c) in [((x.0, cx), (z.0, cz)), ((cx, x.1), (z.0, cz)), ((x.0, cx), (cz, z.1)), ((cx, x.1), (cz, z.1))] {
        let q = [b.pt(a.0 + e, 0.01, c.0 + e), b.pt(a.1 - e, 0.01, c.0 + e), b.pt(a.1 - e, 0.01, c.1 - e), b.pt(a.0 + e, 0.01, c.1 - e)];
        b.push_quad(q[0], q[1], q[2], q[3], up, cell, mat::CELLS);
    }
    for k in 1..4 {
        let u = x.0 + (x.1 - x.0) * k as f64 / 4.0;
        b.add_box(u - e * 0.6, u + e * 0.6, -t * 2.4, -t, z.0 + e, z.1 - e, GREY, mat::PAINT);
    }
}

/// Array of `n` panels, each `w` by `h`, reaching out from `at` to `side` and turned to the sun.
#[allow(clippy::too_many_arguments)]
fn wing(b: &mut LmBuilder, o: &mut Vec<Block>, at: P, tip: f64, side: f64, n: usize, w: f64, h: f64, gap: f64, cell: Rgb) {
    turned(b, at, 0.0, tip, |b| {
        // Drive, and a yoke of two bars
        tube(b, [-side * 0.05, 0.0, 0.0], [side * 0.30, 0.0, 0.0], 0.11, 14, GREY, mat::PAINT);
        for s in [-1.0, 1.0] {
            tube(b, [side * 0.28, 0.0, 0.0], [side * gap, -0.03, s * h * 0.36], 0.035, 7, DARK, mat::PAINT);
        }
        tube(b, [side * gap, -0.03, -h * 0.40], [side * gap, -0.03, h * 0.40], 0.035, 7, DARK, mat::PAINT);
        for i in 0..n {
            let (u, v) = (gap + 0.05 + i as f64 * (w + 0.07), gap + 0.05 + i as f64 * (w + 0.07) + w);
            let x = if side > 0.0 { (u, v) } else { (-v, -u) };
            panel(b, x, (-h * 0.5, h * 0.5), cell);
            for s in [-1.0, 1.0] {
                let x = side * (u - 0.035);
                b.add_box(x - 0.07, x + 0.07, -0.07, 0.03, s * h * 0.32 - 0.05, s * h * 0.32 + 0.05, SILVER, mat::PAINT);
            }
        }
        let (u, v) = (gap, gap + 0.05 + n as f64 * (w + 0.07));
        solid(b, o, if side > 0.0 { (u, v) } else { (-v, -u) }, (-0.10, 0.03), (-h * 0.5, h * 0.5));
    });
}

/// Bowl open towards `+y`, its feed on three legs.
fn dish(b: &mut LmBuilder, r: f64, deep: f64, n: usize, front: Rgb, back: Rgb, m: f32) {
    let curve = |t: f64| (deep * t * t, r * t);
    let mut rings: Vec<(f64, f64)> = (0..=8).map(|i| curve(i as f64 / 8.0)).map(|(y, q)| (y - 0.03 - 0.004 * r, q.max(0.01))).collect();
    lathe(b, (0.0, 0.0), &rings, n, NONE, back, mat::PAINT);
    rings.iter_mut().for_each(|p| p.0 += 0.03 + 0.004 * r);
    rings.reverse();
    lathe(b, (0.0, 0.0), &rings, n, NONE, front, m);
    // Rolled edge
    let e = 0.012 * r + 0.012;
    lathe(b, (0.0, 0.0), &[(deep - e, r), (deep - e * 0.7, r + e), (deep + e * 0.5, r + e), (deep + e, r), (deep, r - e * 0.5)], n, NONE, back, mat::PAINT);
    let focus = r * r / (4.0 * deep);
    for i in 0..3 {
        let a = i as f64 * TAU / 3.0;
        tube(b, [r * 0.62 * a.cos(), deep * 0.38, r * 0.62 * a.sin()], [0.07 * r * a.cos(), focus, 0.07 * r * a.sin()], 0.010 * r + 0.008, 6, GREY, mat::PAINT);
    }
    lathe(b, (0.0, 0.0), &[(focus - 0.10 * r, 0.03 * r), (focus - 0.09 * r, 0.09 * r), (focus + 0.02 * r, 0.075 * r), (focus + 0.10 * r, 0.05 * r), (focus + 0.11 * r, 0.005)], 14, NONE, WHITE, mat::PAINT);
}

/// Horn or lens barrel open towards `+y`, `h` high.
fn barrel(b: &mut LmBuilder, x: f64, y: f64, z: f64, r0: f64, r1: f64, h: f64, col: Rgb, inner: Rgb) {
    lathe(b, (x, z), &[(y, r0), (y + h, r1)], 18, NONE, col, mat::PAINT);
    lathe(b, (x, z), &[(y + h, r1), (y + h + 0.004, r1 * 0.90)], 18, NONE, SILVER, mat::PAINT);
    lathe(b, (x, z), &[(y + h, r1 * 0.90), (y + h * 0.35, r0 * 0.7 + r1 * 0.15), (y + h * 0.34, 0.004)], 18, NONE, inner, mat::PAINT);
}

/// Four little nozzles at a corner of the hull.
fn jets(b: &mut LmBuilder, x: f64, y: f64, z: f64) {
    soft(b, (x - 0.09, x + 0.09), (y - 0.09, y + 0.09), (z - 0.09, z + 0.09), 0.02, GREY, mat::PAINT);
    for (yaw, tip) in [(0.0, FRAC_PI_2), (PI, FRAC_PI_2), (x.signum() * FRAC_PI_2, FRAC_PI_2), (0.0, if y > 0.0 { 0.0 } else { PI })] {
        turned(b, [x, y, z], yaw, tip, |b| lathe(b, (0.0, 0.0), &[(0.07, 0.025), (0.20, 0.06), (0.10, 0.02)], 10, NONE, DARK, mat::PAINT));
    }
}

/// Engine that brought it up here, pointing along `+y`.
fn kick_motor(b: &mut LmBuilder, y: f64, k: f64) {
    lathe(b, (0.0, 0.0), &[(y, 0.62 * k), (y + 0.10 * k, 0.60 * k), (y + 0.12 * k, 0.2 * k)], 24, NONE, SILVER, mat::PAINT);
    lathe(b, (0.0, 0.0), &[(y + 0.1 * k, 0.16 * k), (y + 0.3 * k, 0.12 * k), (y + 0.65 * k, 0.30 * k), (y + 1.05 * k, 0.40 * k), (y + 1.05 * k, 0.38 * k), (y + 0.6 * k, 0.26 * k), (y + 0.31 * k, 0.01)], 22, NONE, [0.16, 0.14, 0.14], mat::PAINT);
}

/// Radiator of small mirrors on the side facing `x`.
fn radiator(b: &mut LmBuilder, x: f64, y: (f64, f64), z: (f64, f64)) {
    let s = x.signum();
    b.add_box(x.min(x + 0.04 * s), x.max(x + 0.04 * s), y.0, y.1, z.0, z.1, [0.70, 0.72, 0.75], mat::PAINT);
    let (ny, nz) = (((y.1 - y.0) / 0.5).round() as usize, ((z.1 - z.0) / 0.5).round() as usize);
    for i in 1..ny {
        let v = y.0 + (y.1 - y.0) * i as f64 / ny as f64;
        b.add_box(x.min(x + 0.05 * s), x.max(x + 0.05 * s), v - 0.008, v + 0.008, z.0, z.1, GREY, mat::PAINT);
    }
    for i in 1..nz {
        let v = z.0 + (z.1 - z.0) * i as f64 / nz as f64;
        b.add_box(x.min(x + 0.05 * s), x.max(x + 0.05 * s), y.0, y.1, v - 0.008, v + 0.008, GREY, mat::PAINT);
    }
}

fn comms(b: &mut LmBuilder, o: &mut Vec<Block>, tip: f64, seed: i32) {
    let foil = if seed % 3 == 0 { [0.10, 0.10, 0.11] } else { GOLD };
    case(b, o, (-1.25, 1.25), (-2.6, 2.4), (-1.35, 1.35), foil, mat::FOIL);
    for s in [-1.0, 1.0] {
        radiator(b, s * 1.26, (-2.3, 1.9), (-1.2, 1.2));
        wing(b, o, [s * 1.32, 0.3, 0.0], tip, s, 4, 3.4, 2.9, 2.0, CELL);
        for (y, z) in [(-2.45, -1.2), (-2.45, 1.2), (2.25, -1.2), (2.25, 1.2)] {
            jets(b, s * 1.2, y, z);
        }
        // Two bowls swung out fore and aft, each lit by its horns
        turned(b, [0.0, -2.3, s * 1.4], if s > 0.0 { 0.0 } else { PI }, 0.0, |b| {
            for x in [-0.5, 0.5] {
                tube(b, [x, 0.0, 0.0], [x * 0.5, 0.35, 1.3], 0.05, 8, DARK, mat::PAINT);
            }
            turned(b, [0.0, 0.5, 2.6], 0.0, PI - 0.30, |b| dish(b, 1.5, 0.42, 36, [0.72, 0.68, 0.60], DARK, mat::PAINT));
        });
    }
    // Deck towards the Earth: horns, a tower, a small steerable bowl
    turned(b, [0.0, -2.6, 0.0], 0.0, PI, |b| {
        soft(b, (-1.2, 1.2), (0.0, 0.10), (-1.3, 1.3), 0.03, WHITE, mat::PAINT);
        for i in 0..4 {
            barrel(b, -0.75 + 0.5 * i as f64, 0.1, 0.85, 0.05, 0.19, 0.62, COPPER, DARK);
            barrel(b, -0.75 + 0.5 * i as f64, 0.1, -0.85, 0.05, 0.16, 0.5, COPPER, DARK);
        }
        lathe(b, (0.0, 0.0), &[(0.1, 0.34), (1.3, 0.22), (1.35, 0.10)], 6, NONE, GOLD, mat::FOIL);
        turned(b, [0.0, 1.5, 0.0], 0.5, 0.35, |b| dish(b, 0.52, 0.15, 26, WHITE, GREY, mat::PAINT));
        for (x, z) in [(-0.9, 0.0), (0.9, 0.1)] {
            tube(b, [x, 0.1, z], [x, 1.5, z], 0.035, 8, WHITE, mat::PAINT);
        }
    });
    kick_motor(b, 2.4, 1.0);
}

fn weather(b: &mut LmBuilder, o: &mut Vec<Block>, tip: f64, seed: i32) {
    // Long body with its instruments below, one wing only
    case(b, o, (-1.1, 1.1), (-1.0, 1.0), (-3.4, 3.0), GOLD, mat::FOIL);
    case(b, o, (-0.95, 0.95), (1.0, 1.35), (-2.9, 0.6), SILVER, mat::FOIL);
    radiator(b, -1.11, (-0.8, 0.8), (-3.0, 2.6));
    wing(b, o, [1.15, 0.5, -1.0], tip, 1.0, 4, 2.3, 3.6, 1.6, CELL);
    // Counterweight: a boom with its magnetometer
    truss(b, (-7.6, -1.1), 0.6, -2.6, 0.13, 0.022, 0.4, WHITE);
    soft(b, (-7.95, -7.6), (0.45, 0.75), (-2.75, -2.45), 0.04, GOLD, mat::FOIL);
    turned(b, [0.0, -1.0, 0.0], 0.0, PI, |b| {
        // Seen from below: large scanner with its shade, sounder, cameras, a spinning bowl
        case(b, o, (-0.9, 0.5), (0.0, 0.9), (-2.7, -1.0), [0.09, 0.09, 0.10], mat::FOIL);
        barrel(b, -0.2, 0.9, -1.9, 0.52, 0.66, 0.7, SILVER, LENS);
        case(b, o, (-0.75, 0.75), (0.0, 0.55), (-0.7, 0.3), WHITE, mat::PAINT);
        for x in [-0.45, 0.0, 0.45] {
            barrel(b, x, 0.55, -0.2, 0.15, 0.17, 0.35, DARK, LENS);
        }
        for i in 0..5 {
            let z = 0.62 + 0.13 * i as f64;
            b.add_box(-0.8, 0.8, 0.0, 0.32, z, z + 0.03, SILVER, mat::PAINT);
        }
        tube(b, [0.0, 0.0, 2.4], [0.0, 1.0, 2.7], 0.09, 12, GREY, mat::PAINT);
        turned(b, [0.0, 1.1, 2.75], seed as f64, 0.8, |b| dish(b, 1.05, 0.34, 32, [0.74, 0.72, 0.66], DARK, mat::PAINT));
        for (x, z) in [(0.85, -2.9), (-0.85, 1.6)] {
            // Antennas like a corkscrew
            let p = |k: usize| { let a = k as f64 * 0.7; [x + 0.10 * a.cos(), 0.08 + k as f64 * 0.024, z + 0.10 * a.sin()] };
            for k in 0..40 { tube(b, p(k), p(k + 1), 0.012, 5, COPPER, mat::PAINT); }
            tube(b, [x, 0.0, z], [x, 1.02, z], 0.03, 7, WHITE, mat::PAINT);
        }
    });
    if seed % 2 == 0 {
        // Radar: a slab along the flank
        for i in 0..4 {
            let z = -5.2 + 2.6 * i as f64;
            case(b, o, (-1.55, -1.32), (-2.3, -0.8), (z, z + 2.52), WHITE, mat::PAINT);
            b.add_box(-1.60, -1.55, -2.22, -0.88, z + 0.08, z + 2.44, [0.52, 0.50, 0.44], mat::CORRUGATED);
        }
        for z in [-2.6, 2.4] { tube(b, [-1.0, -0.8, z], [-1.4, -1.5, z], 0.05, 8, DARK, mat::PAINT); }
    }
    for (x, z) in [(-0.55, 2.2), (0.55, 2.2)] {
        // Star trackers on the back
        turned(b, [x, 1.0, z], x.signum() * 0.9, 0.5, |b| barrel(b, 0.0, -0.05, 0.0, 0.10, 0.15, 0.55, DARK, LENS));
    }
    for (x, y) in [(-1.0, -0.9), (1.0, -0.9), (-1.0, 0.9), (1.0, 0.9)] { jets(b, x, y, 2.95); }
    drum(b, [0.0, 0.0, 2.95], &[(0.0, 0.7), (0.12, 0.68), (0.14, 0.4)], 28, SILVER, mat::PAINT);
}

fn navigation(b: &mut LmBuilder, o: &mut Vec<Block>, tip: f64) {
    case(b, o, (-1.0, 1.0), (-0.95, 0.95), (-1.15, 1.15), [0.70, 0.70, 0.72], mat::FOIL);
    for s in [-1.0, 1.0] {
        radiator(b, s * 1.01, (-0.75, 0.75), (-0.95, 0.95));
        wing(b, o, [s * 1.06, 0.1, 0.0], tip, s, 3, 2.2, 1.9, 1.5, CELL);
        for (y, z) in [(-0.85, -1.05), (0.85, 1.05)] { jets(b, s * 0.92, y, z); }
    }
    turned(b, [0.0, -0.95, 0.0], 0.0, PI, |b| {
        // Twelve spirals that send the time
        soft(b, (-1.05, 1.05), (0.0, 0.08), (-1.2, 1.2), 0.02, GOLD, mat::FOIL);
        for i in 0..12 {
            let (r, a) = if i < 4 { (0.30, (i as f64 + 0.5) * TAU / 4.0) } else { (0.80, i as f64 * TAU / 8.0) };
            let (x, z) = (r * a.cos(), r * a.sin());
            lathe(b, (x, z), &[(0.08, 0.13), (0.14, 0.13), (0.15, 0.06), (0.95, 0.035), (0.97, 0.004)], 12, NONE, WHITE, mat::PAINT);
            let p = |k: usize| { let a = k as f64 * 0.75; let r = 0.10 - 0.0009 * k as f64; [x + r * a.cos(), 0.16 + k as f64 * 0.015, z + r * a.sin()] };
            for k in 0..50 { tube(b, p(k), p(k + 1), 0.009, 4, COPPER, mat::PAINT); }
        }
    });
    // Mirrors for the lasers, whip antennas, the motor
    lathe(b, (0.6, 0.6), &[(0.95, 0.25), (1.05, 0.25), (1.06, 0.02)], 6, NONE, DARK, mat::PAINT);
    for s in [-1.0, 1.0] { tube(b, [s * 0.9, 0.9, -1.1], [s * 1.7, 2.7, -1.9], 0.015, 5, SILVER, mat::PAINT); }
    kick_motor(b, 0.95, 0.7);
}

fn telescope(b: &mut LmBuilder, o: &mut Vec<Block>, tip: f64) {
    // Tube away from the sun, its lid open
    let a = tip - FRAC_PI_2;
    turned(b, [0.0; 3], 0.0, a, |b| {
        drum(b, [0.0; 3], &[(-6.4, 0.02), (-6.38, 2.05), (-6.3, 2.15), (-2.2, 2.15), (-2.1, 2.12), (-2.0, 1.55), (6.6, 1.52), (6.62, 1.40), (1.0, 1.36), (0.98, 0.42)], 48, SILVER, mat::FOIL);
        drum(b, [0.0; 3], &[(0.9, 1.4), (1.0, 0.45), (1.3, 0.38), (3.0, 0.24)], 32, [0.03, 0.03, 0.035], mat::PAINT);
        solid(b, o, (-1.7, 1.7), (-1.7, 1.7), (-6.3, 6.5));
        for z in [-6.2, -4.3, -2.35] { drum(b, [0.0; 3], &[(z - 0.06, 2.15), (z - 0.05, 2.22), (z + 0.05, 2.22), (z + 0.06, 2.15)], 48, WHITE, mat::PAINT); }
        for z in [-0.6, 2.4, 4.6, 6.3] { drum(b, [0.0; 3], &[(z - 0.05, 1.53), (z - 0.04, 1.59), (z + 0.04, 1.59), (z + 0.05, 1.53)], 48, WHITE, mat::PAINT); }
        // Lid
        turned(b, [0.0, -1.55, 6.62], 0.0, -1.35 + FRAC_PI_2, |b| {
            let (x, z) = (0.0, -1.5);
            lathe(b, (x, z), &[(-0.05, 0.02), (-0.05, 1.5), (0.05, 1.5), (0.05, 0.02)], 40, NONE, SILVER, mat::FOIL);
        });
        // Bays with doors, handrails in yellow
        for i in 0..8 {
            let t = i as f64 * TAU / 8.0 + 0.2;
            let (s, c) = t.sin_cos();
            turned(b, [2.16 * c, 2.16 * s, -3.4], 0.0, 0.0, |b| {
                let n = b.right.scale(c).add(b.up.scale(s));
                let e = b.up.scale(c).sub(b.right.scale(s));
                let (f, m) = (b.fwd, b.origin);
                let q = |u: f64, v: f64| m.add(e.scale(u)).add(f.scale(v)).add(n.scale(0.02));
                b.push_quad(q(-0.6, -0.8), q(0.6, -0.8), q(0.6, 0.8), q(-0.6, 0.8), n, if i % 3 == 0 { WHITE } else { [0.50, 0.51, 0.54] }, mat::PAINT);
            });
            let r = |q: f64, z: f64| [q * c, q * s, z];
            for (q, z0, z1) in [(2.32, -5.9, -4.6), (1.70, 0.0, 1.9)] {
                tube(b, r(q, z0), r(q, z1), 0.022, 6, [0.80, 0.58, 0.05], mat::PAINT);
                for z in [z0, z1] { tube(b, r(q - 0.2, z), r(q, z), 0.018, 5, [0.80, 0.58, 0.05], mat::PAINT); }
            }
        }
        for s in [-1.0, 1.0] {
            // Bowls on masts that talk to the ground
            tube(b, [0.0, s * 1.5, 0.4], [0.0, s * 4.0, 0.9], 0.05, 8, GREY, mat::PAINT);
            turned(b, [0.0, s * 4.1, 0.9], 0.0, if s > 0.0 { 0.0 } else { PI }, |b| dish(b, 0.65, 0.18, 28, WHITE, GREY, mat::PAINT));
        }
        soft(b, (-0.5, 0.5), (1.5, 2.2), (-1.8, -0.5), 0.06, GOLD, mat::FOIL);
    });
    for s in [-1.0, 1.0] { wing(b, o, [s * 1.6, 0.0, 0.0], tip, s, 2, 2.4, 6.2, 1.2, CELL); }
}

fn hexagon(b: &mut LmBuilder, x: f64, y: f64, z: f64, r: f64, tilt: (f64, f64), col: Rgb, m: f32) {
    let n = b.up.add(b.right.scale(-tilt.0)).add(b.fwd.scale(-tilt.1)).normalize();
    let p = |i: usize, r: f64, d: f64| {
        let a = (i % 6) as f64 * TAU / 6.0;
        let (u, v) = (r * a.cos(), r * a.sin());
        b.pt(x + u, y + d + u * tilt.0 + v * tilt.1, z + v)
    };
    let q: Vec<[DVec3; 3]> = (0..6).map(|i| [p(i, r, 0.0), p(i, r * 0.985, 0.012), p(i, r, -0.10)]).collect();
    let c = p(0, 0.0, 0.0);
    for i in 0..6 {
        let j = (i + 1) % 6;
        let out = q[i][0].add(q[j][0]).scale(0.5).sub(c).normalize();
        if i % 3 != 2 && i % 3 != 1 {
            b.push_quad(q[i][1], q[j][1], q[(i + 2) % 6][1], q[(i + 3) % 6][1], n, col, m);
        }
        b.push_quad(q[i][0], q[j][0], q[j][2], q[i][2], out, GREY, mat::PAINT);
        b.push_quad(q[i][2], q[j][2], c.sub(n.scale(0.1)), c.sub(n.scale(0.1)), n.neg(), DARK, mat::PAINT);
    }
}

fn mirror(b: &mut LmBuilder, o: &mut Vec<Block>, tip: f64) {
    // `+y` is where the sun is: shade between it and the mirror, which looks along `+z`
    turned(b, [0.0; 3], 0.0, tip, |b| {
        for k in 0..5 {
            // Five sheets, each a little smaller and warmer in tone
            let y = 0.0 - 0.42 * k as f64;
            let e = 1.0 - 0.035 * k as f64;
            let rim = [[0.0, 10.6], [4.6, 7.4], [7.1, 0.0], [4.6, -7.4], [0.0, -10.6], [-4.6, -7.4], [-7.1, 0.0], [-4.6, 7.4]];
            let col = if k == 0 { [0.72, 0.62, 0.68] } else { [0.66 - 0.03 * k as f32, 0.60 - 0.02 * k as f32, 0.62] };
            let sag = |t: f64| 0.55 * (1.0 - t) * (k as f64 / 4.0 - 0.5) * 2.0;
            const N: usize = 6;
            for i in 0..8 {
                let (p, q) = (rim[i], rim[(i + 1) % 8]);
                for j in 0..N {
                    let (t0, t1) = (j as f64 / N as f64, (j + 1) as f64 / N as f64);
                    let at = |c: [f64; 2], t: f64, d: f64| b.pt(c[0] * e * t, y + d - sag(t), c[1] * e * t);
                    let slope = (sag(t1) - sag(t0)) * 0.12;
                    let n = b.up.add(b.right.scale(slope * p[0])).add(b.fwd.scale(slope * p[1])).normalize();
                    let (u, v) = ([at(p, t0, 0.01), at(p, t1, 0.01), at(q, t1, 0.01), at(q, t0, 0.01)], [at(p, t0, -0.01), at(p, t1, -0.01), at(q, t1, -0.01), at(q, t0, -0.01)]);
                    b.push_quad(u[0], u[1], u[2], u[3], n, col, mat::FOIL);
                    b.push_quad(v[0], v[1], v[2], v[3], n.neg(), col.map(|c| c * 0.9), mat::FOIL);
                }
                if k == 0 {
                    tube(b, [p[0], 0.05, p[1]], [p[0] * 0.965, -1.75, p[1] * 0.965], 0.03, 6, GREY, mat::PAINT);
                }
            }
        }
        solid(b, o, (-6.0, 6.0), (-1.9, 0.2), (-9.0, 9.0));
        for s in [-1.0, 1.0] { tube(b, [0.0, 0.1, 0.0], [0.0, 0.1, s * 10.6], 0.09, 10, DARK, mat::PAINT); }
        // Bus on the warm side with its one wing and the bowl
        case(b, o, (-1.3, 1.3), (0.2, 1.7), (-1.3, 1.3), SILVER, mat::FOIL);
        turned(b, [0.0, 0.9, -1.4], FRAC_PI_2, 0.0, |b| wing(b, o, [0.0; 3], 0.0, 1.0, 3, 1.7, 2.2, 1.0, CELL));
        turned(b, [0.0, 2.0, 0.6], 0.0, 0.5, |b| dish(b, 0.6, 0.17, 26, WHITE, GREY, mat::PAINT));
        // Tower, then the mirror standing upright
        lathe(b, (0.0, 0.0), &[(-3.4, 0.75), (-0.2, 0.9)], 20, NONE, DARK, mat::PAINT);
        turned(b, [0.0, -5.6, 0.0], 0.0, FRAC_PI_2, |b| {
            let r = 0.76;
            for q in -2i32..=2 {
                for t in -2i32..=2 {
                    if (q + t).abs() > 2 || (q == 0 && t == 0) { continue; }
                    let (x, z) = (1.5 * r * q as f64, 3f64.sqrt() * r * (t as f64 + q as f64 * 0.5));
                    let d = 0.035 * (x * x + z * z);
                    hexagon(b, x, d, z, r * 0.985, (0.07 * x, 0.07 * z), [0.95, 0.64, 0.16], mat::MIRROR);
                }
            }
            // Frame behind, the small mirror on its three long legs
            soft(b, (-1.7, 1.7), (-1.6, -0.25), (-1.6, 1.6), 0.1, DARK, mat::PAINT);
            solid(b, o, (-3.0, 3.0), (-1.6, 0.4), (-3.0, 3.0));
            lathe(b, (0.0, 0.0), &[(-0.1, 0.55), (0.9, 0.36), (1.4, 0.22), (1.4, 0.18), (0.6, 0.15)], 20, NONE, DARK, mat::PAINT);
            for (x, z) in [(0.0, -3.1), (2.5, 2.2), (-2.5, 2.2)] { tube(b, [x, 0.4, z], [x * 0.14, 6.9, z * 0.14], 0.055, 8, DARK, mat::PAINT); }
            lathe(b, (0.0, 0.0), &[(7.1, 0.02), (7.1, 0.42), (6.95, 0.45), (6.9, 0.40)], 24, NONE, GREY, mat::PAINT);
            lathe(b, (0.0, 0.0), &[(6.9, 0.40), (6.86, 0.01)], 24, NONE, [0.95, 0.64, 0.16], mat::MIRROR);
        });
    });
}

/// Pressure hull along `z`, `r` thick, with collars, blankets, rails and windows.
fn module(b: &mut LmBuilder, o: &mut Vec<Block>, at: P, z: (f64, f64), r: f64, look: usize) {
    let l = z.1 - z.0;
    let at = [at[0], at[1], at[2] + z.0];
    let skin = [WHITE, [0.70, 0.69, 0.64], SILVER][look % 3];
    drum(b, at, &[(0.0, 0.55 * r), (0.35, 0.60 * r), (0.40, 0.72 * r), (0.95, r)], 32, SILVER, mat::PAINT);
    drum(b, at, &[(0.95, r), (l - 0.95, r)], 32, skin, if look % 3 == 2 { mat::FOIL } else { mat::PAINT });
    drum(b, at, &[(l - 0.95, r), (l - 0.40, 0.72 * r), (l - 0.35, 0.60 * r), (l, 0.55 * r)], 32, SILVER, mat::PAINT);
    solid(b, o, (at[0] - r, at[0] + r), (at[1] - r, at[1] + r), (at[2], at[2] + l));
    let n = (l / 2.4).round().max(2.0) as usize;
    for i in 0..=n {
        let h = 0.95 + (l - 1.9) * i as f64 / n as f64;
        drum(b, at, &[(h - 0.05, r), (h - 0.04, r + 0.05), (h + 0.04, r + 0.05), (h + 0.05, r)], 32, GREY, mat::PAINT);
    }
    for k in 0..8 {
        let a = k as f64 * TAU / 8.0 + 0.39;
        let (s, c) = a.sin_cos();
        let p = |q: f64, h: f64| [at[0] + q * c, at[1] + q * s, at[2] + h];
        if k % 2 == 0 {
            tube(b, p(r + 0.18, 1.4), p(r + 0.18, l - 1.4), 0.025, 6, [0.78, 0.60, 0.10], mat::PAINT);
            for i in 0..=n { let h = 1.4 + (l - 2.8) * i as f64 / n as f64; tube(b, p(r, h), p(r + 0.18, h), 0.02, 5, GREY, mat::PAINT); }
        } else {
            // Cables, boxes
            tube(b, p(r + 0.04, 1.0), p(r + 0.04, l - 1.0), 0.045, 6, DARK, mat::PAINT);
            let h = 1.6 + (l - 3.6) * hash3a(k, look as i32, 3, 88);
            for j in 0..3 { tube(b, p(r - 0.1, h + 0.35 * j as f64), p(r + 0.16, h + 0.35 * j as f64), 0.13, 8, [WHITE, GOLD, GREY][j], mat::PAINT); }
        }
    }
    for (j, s) in [(0, -1.0), (1, 1.0)] {
        let h = l * (0.35 + 0.3 * j as f64);
        turned(b, [at[0] + s * (r - 0.03), at[1], at[2] + h], s * FRAC_PI_2, FRAC_PI_2, |b| {
            lathe(b, (0.0, 0.0), &[(0.0, 0.42), (0.12, 0.42), (0.14, 0.32), (0.08, 0.30)], 20, NONE, SILVER, mat::PAINT);
            lathe(b, (0.0, 0.0), &[(0.08, 0.30), (0.082, 0.005)], 20, NONE, [0.95, 0.82, 0.58], mat::GLOW);
        });
    }
}

/// Capsule docked with its nose at `at`, the rest of it along `+y`.
fn capsule(b: &mut LmBuilder, o: &mut Vec<Block>, tip: f64) {
    lathe(b, (0.0, 0.0), &[(0.0, 0.60), (0.4, 0.66), (0.5, 0.95), (2.2, 1.95), (2.5, 1.98)], 32, NONE, [0.74, 0.73, 0.70], mat::PAINT);
    lathe(b, (0.0, 0.0), &[(2.5, 1.98), (2.52, 1.90), (5.8, 1.90), (6.0, 1.5), (6.01, 0.5)], 32, NONE, SILVER, mat::FOIL);
    lathe(b, (0.0, 0.0), &[(6.0, 0.5), (6.2, 0.35), (7.2, 0.85), (6.3, 0.2)], 20, NONE, DARK, mat::PAINT);
    solid(b, o, (-1.7, 1.7), (0.0, 6.2), (-1.7, 1.7));
    for i in 0..6 {
        let a = i as f64 * TAU / 6.0;
        let (s, c) = a.sin_cos();
        turned(b, [1.42 * c, 1.32, 1.42 * s], 0.0, 0.0, |b| soft(b, (-0.17, 0.17), (-0.17, 0.17), (-0.17, 0.17), 0.05, [0.03, 0.04, 0.05], mat::PAINT));
    }
    for s in [-1.0, 1.0] { wing(b, o, [s * 1.9, 4.6, 0.0], tip, s, 3, 1.5, 1.7, 0.7, CELL); }
}

fn modules(b: &mut LmBuilder, o: &mut Vec<Block>, tip: f64) {
    // Along the way it flies: laboratories and homes, nodes between them
    for (i, z) in [(-27.0, -15.5), (-15.5, -9.0), (-9.0, 4.0), (4.0, 10.5), (10.5, 20.0)].into_iter().enumerate() {
        module(b, o, [0.0; 3], z, if i % 2 == 0 { 2.2 } else { 2.0 }, i);
    }
    // Laboratories to both sides, one below with its bay window
    for (yaw, l, look) in [(FRAC_PI_2, 12.0, 3), (-FRAC_PI_2, 9.0, 5), (FRAC_PI_2, 8.0, 1), (-FRAC_PI_2, 7.0, 4)].iter().enumerate().map(|(i, v)| (v, i)).map(|(v, i)| (v.0, (v.1, if i < 2 { 7.2 } else { -12.2 }), v.2)) {
        turned(b, [0.0, 0.0, l.1], yaw, 0.0, |b| module(b, o, [0.0; 3], (1.7, 1.7 + l.0), 2.1, look));
    }
    turned(b, [0.0, 0.0, -12.2], 0.0, 0.0, |b| {
        turned(b, [0.0; 3], 0.0, -PI, |b| {
            turned(b, [0.0; 3], 0.0, -FRAC_PI_2, |b| module(b, o, [0.0; 3], (1.7, 9.0), 2.0, 0));
            // Six panes around a round one
            lathe(b, (0.0, 0.0), &[(9.0, 1.45), (9.3, 1.5), (9.4, 1.42)], 6, NONE, WHITE, mat::PAINT);
            lathe(b, (0.0, 0.0), &[(9.4, 1.36), (10.3, 0.75), (10.32, 0.01)], 6, NONE, [0.70, 0.72, 0.62], mat::GLOW);
            for i in 0..6 { let (s, c) = (i as f64 * TAU / 6.0).sin_cos(); tube(b, [1.42 * c, 9.38, 1.42 * s], [0.78 * c, 10.33, 0.78 * s], 0.06, 7, WHITE, mat::PAINT); }
            lathe(b, (0.0, 0.0), &[(10.3, 0.80), (10.36, 0.80), (10.37, 0.66)], 24, NONE, SILVER, mat::PAINT);
        });
    });
    // Truss across, on a stub
    for s in [-1.0, 1.0] { tube(b, [s * 1.2, 1.6, -2.0], [s * 1.4, 5.0, -2.0], 0.18, 10, SILVER, mat::PAINT); }
    truss(b, (-50.0, 50.0), 6.6, -2.0, 1.6, 0.11, 3.3, SILVER);
    solid(b, o, (-50.0, 50.0), (5.0, 8.2), (-3.6, -0.4));
    for i in 0..14 {
        let x = -43.0 + 6.4 * i as f64;
        let h = |k: i32| hash3a(i, k, 7, 4711);
        soft(b, (x, x + 1.2 + 2.0 * h(1)), (5.7, 7.4), (-2.9, -1.1), 0.08, [WHITE, GOLD, SILVER][(h(2) * 3.0) as usize % 3], if h(3) < 0.5 { mat::FOIL } else { mat::PAINT });
    }
    // Eight blankets of cells
    for x in [-46.5, -31.5, 31.5, 46.5] {
        turned(b, [x, 6.6, -2.0], 0.0, tip, |b| {
            lathe(b, (0.0, 0.0), &[(-0.7, 0.9), (0.7, 0.9), (0.72, 0.1)], 18, NONE, GREY, mat::PAINT);
            for s in [-1.0, 1.0] {
                tube(b, [0.0, 0.05, s * 0.8], [0.0, 0.05, s * 36.0], 0.16, 8, SILVER, mat::PAINT);
                for u in [-1.0, 1.0] {
                    for i in 0..8 {
                        let (z0, z1) = (2.4 + 4.18 * i as f64, 2.4 + 4.18 * i as f64 + 4.1);
                        panel(b, if u > 0.0 { (0.45, 5.1) } else { (-5.1, -0.45) }, if s > 0.0 { (z0, z1) } else { (-z1, -z0) }, [0.10, 0.055, 0.03]);
                    }
                }
                for z in [2.2, 36.0] { soft(b, (-5.2, 5.2), (-0.12, 0.16), (s * z - 0.12, s * z + 0.12), 0.05, SILVER, mat::PAINT); }
            }
            solid(b, o, (-5.2, 5.2), (-0.2, 0.2), (-36.2, 36.2));
        });
    }
    // White panels that shed the heat, edge on to the sun
    for s in [-1.0, 1.0] {
        turned(b, [s * 13.0, 5.0, -2.0], 0.0, tip + if s > 0.0 { FRAC_PI_2 } else { FRAC_PI_2 }, |b| {
            for x in [-3.6, 0.0, 3.6] {
                for i in 0..7 {
                    let z = 1.5 + 2.9 * i as f64;
                    b.add_box(x - 1.65, x + 1.65, -0.06, 0.06, z, z + 2.8, WHITE, mat::CORRUGATED);
                }
                for e in [-0.8, 0.8] { tube(b, [x + e, 0.0, 0.0], [x + e, 0.0, 21.5], 0.07, 6, GREY, mat::PAINT); }
            }
        });
    }
    // Arm with its joints
    let arm: [P; 5] = [[3.0, 8.2, -0.4], [3.0, 9.6, 0.6], [5.5, 13.5, 8.0], [6.5, 8.5, 15.0], [5.4, 7.6, 15.8]];
    for (i, w) in arm.windows(2).enumerate() {
        tube(b, w[0], w[1], 0.20, 12, WHITE, mat::PAINT);
        turned(b, w[1], 0.0, 0.0, |b| soft(b, (-0.32, 0.32), (-0.32, 0.32), (-0.32, 0.32), 0.12, if i == 3 { DARK } else { GREY }, mat::PAINT));
    }
    // Ships at the ports: capsules in front and above, a freighter behind
    turned(b, [0.0, 0.0, 20.0], 0.0, FRAC_PI_2, |b| capsule(b, o, tip - FRAC_PI_2));
    turned(b, [0.0, 2.0, 7.2], 0.0, 0.0, |b| capsule(b, o, tip));
    turned(b, [0.0, 0.0, -27.0], PI, FRAC_PI_2, |b| {
        lathe(b, (0.0, 0.0), &[(0.0, 0.6), (0.5, 0.8), (1.0, 1.35), (6.6, 1.35), (6.8, 1.1), (6.82, 0.3)], 28, NONE, [0.34, 0.38, 0.32], mat::FOIL);
        for h in [2.2, 4.4] { lathe(b, (0.0, 0.0), &[(h - 0.06, 1.35), (h - 0.04, 1.42), (h + 0.04, 1.42), (h + 0.06, 1.35)], 28, NONE, GREY, mat::PAINT); }
        kick_motor(b, 6.8, 0.9);
    });
    for (x, col) in [(-50.4, [1.0, 0.08, 0.05]), (50.4, [0.05, 1.0, 0.3])] { soft(b, (x - 0.3, x + 0.3), (6.3, 6.9), (-2.3, -1.7), 0.1, col, mat::GLOW); }
    for (x, y, z) in [(8.0, 8.2, -2.0), (-9.0, 8.2, -2.0)] {
        tube(b, [x, y, z], [x, y + 2.4, z], 0.08, 8, GREY, mat::PAINT);
        turned(b, [x, y + 2.6, z], x, 0.3, |b| dish(b, 0.9, 0.26, 28, WHITE, GREY, mat::PAINT));
    }
}

fn train(b: &mut LmBuilder, o: &mut Vec<Block>, tip: f64) {
    for i in 0..9 {
        let z = (i as f64 - 4.0) * 30.0;
        case(b, o, (-1.4, 1.4), (-0.12, 0.12), (z - 0.75, z + 0.75), WHITE, mat::PAINT);
        turned(b, [0.0, -0.12, z], 0.0, PI, |b| {
            // Four flat antennas, two bowls
            for x in [-0.95, -0.32, 0.32, 0.95] { soft(b, (x - 0.28, x + 0.28), (0.0, 0.05), (-0.65, 0.12), 0.02, [0.16, 0.17, 0.19], mat::PAINT); }
            for x in [-0.8, 0.8] { turned(b, [x, 0.06, 0.45], 0.0, 0.3 * x, |b| dish(b, 0.24, 0.07, 20, WHITE, GREY, mat::PAINT)); }
        });
        // The wing stands on the back
        wing(b, o, [1.3, 0.2, z], tip, 1.0, 8, 1.05, 2.8, 0.7, CELL);
        soft(b, (-1.2, -0.7), (0.12, 0.35), (z - 0.4, z + 0.4), 0.04, GOLD, mat::FOIL);
        turned(b, [-1.0, 0.0, z + 0.75], 0.0, FRAC_PI_2, |b| barrel(b, 0.0, 0.0, 0.0, 0.10, 0.12, 0.10, DARK, [0.25, 0.55, 0.95]));
    }
}

fn relay(b: &mut LmBuilder, o: &mut Vec<Block>, tip: f64) {
    case(b, o, (-1.3, 1.3), (1.0, 5.6), (-1.3, 1.3), GOLD, mat::FOIL);
    for s in [-1.0, 1.0] {
        radiator(b, s * 1.31, (1.4, 5.1), (-1.1, 1.1));
        wing(b, o, [s * 1.36, 3.6, 0.0], tip, s, 5, 3.2, 3.0, 2.4, CELL);
        for (y, z) in [(1.2, -1.2), (5.4, 1.2)] { jets(b, s * 1.2, y, z); }
    }
    kick_motor(b, 5.6, 1.1);
    // The mesh, open towards the Earth, on a boom
    tube(b, [0.0, 1.0, 0.0], [0.0, -2.4, 0.0], 0.24, 14, DARK, mat::PAINT);
    turned(b, [0.0, -2.0, 0.0], 0.0, PI, |b| {
        const RIBS: usize = 28;
        let (r, deep) = (10.5, 2.7);
        // Cloth sags a little between the ribs
        let at = |k: f64, t: f64| {
            let a = k * TAU / RIBS as f64;
            let q = r * t * (1.0 - 0.035 * (k.fract() * PI).sin());
            [q * a.cos(), deep * t * t, q * a.sin()]
        };
        for k in 0..RIBS {
            for i in 0..10 {
                let (t0, t1) = (0.06 + 0.094 * i as f64, 0.06 + 0.094 * (i + 1) as f64);
                tube(b, at(k as f64, t0), at(k as f64, t1), 0.05, 6, DARK, mat::PAINT);
                for j in 0..3 {
                    let (k0, k1) = (k as f64 + j as f64 / 3.0, k as f64 + (j + 1) as f64 / 3.0 - 1e-6);
                    let q = [at(k0, t0), at(k1, t0), at(k1, t1), at(k0, t1)].map(|p| b.pt(p[0], p[1], p[2]));
                    let a = (k0 + k1) * 0.5 * TAU / RIBS as f64;
                    let s = 2.0 * deep / r * (t0 + t1) * 0.5;
                    let n = b.up.sub(b.right.scale(a.cos() * s)).sub(b.fwd.scale(a.sin() * s)).normalize();
                    b.push_quad(q[0], q[1], q[2], q[3], n, [0.80, 0.60, 0.26], mat::FOIL);
                    b.push_quad(q[0], q[1], q[2], q[3], n.neg(), [0.52, 0.40, 0.20], mat::FOIL);
                }
            }
            tube(b, at(k as f64, 1.0), at(k as f64 + 1.0, 1.0), 0.03, 5, SILVER, mat::PAINT);
        }
        solid(b, o, (-7.0, 7.0), (-0.2, 1.4), (-7.0, 7.0));
        lathe(b, (0.0, 0.0), &[(-0.3, 0.75), (0.25, 0.75), (0.3, 0.5), (0.31, 0.01)], 24, NONE, SILVER, mat::PAINT);
        for i in 0..3 { let (s, c) = (i as f64 * TAU / 3.0).sin_cos(); tube(b, [0.6 * c, 0.2, 0.6 * s], [0.35 * c, 9.4, 0.35 * s], 0.06, 8, DARK, mat::PAINT); }
        soft(b, (-0.8, 0.8), (9.4, 10.1), (-0.8, 0.8), 0.08, WHITE, mat::PAINT);
        turned(b, [0.0, 9.4, 0.0], 0.0, PI, |b| for (x, z) in [(-0.4, -0.4), (0.4, -0.4), (0.4, 0.4), (-0.4, 0.4)] { barrel(b, x, 0.0, z, 0.08, 0.28, 0.6, COPPER, DARK) });
    });
}

fn power_plant(b: &mut LmBuilder, o: &mut Vec<Block>, tip: f64) {
    const STEEL: Rgb = [0.46, 0.47, 0.50];
    // Two fields on a spine, turned to the sun
    for s in [-1.0, 1.0] {
        turned(b, [0.0; 3], 0.0, tip, |b| {
            truss(b, if s > 0.0 { (30.0, 400.0) } else { (-400.0, -30.0) }, -5.0, 0.0, 4.0, 0.45, 9.25, STEEL);
            for i in 0..8 {
                let x = s * (62.0 + 44.0 * i as f64);
                for z in [-1.0, 1.0] {
                    tube(b, [x, -6.0, 0.0], [x, -1.2, z * 96.0], 0.7, 8, STEEL, mat::PAINT);
                    for j in 0..4 {
                        let (z0, z1) = (7.0 + 23.0 * j as f64, 7.0 + 23.0 * j as f64 + 22.0);
                        panel(b, (x - 21.0, x + 21.0), if z > 0.0 { (z0, z1) } else { (-z1, -z0) }, [0.016, 0.024, 0.07]);
                    }
                    tube(b, [x - 21.5, -0.6, z * 50.0], [x + 21.5, -0.6, z * 50.0], 0.4, 7, STEEL, mat::PAINT);
                }
            }
            solid(b, o, if s > 0.0 { (40.0, 392.0) } else { (-392.0, -40.0) }, (-1.0, 0.6), (-99.0, 99.0));
            for z in [-99.0, 99.0] { soft(b, (s * 391.0 - 1.0, s * 391.0 + 1.0), (0.0, 2.0), (z - 1.0, z + 1.0), 0.3, [1.0, 0.10, 0.05], mat::BEACON); }
        });
        // Rotary joint
        turned(b, [s * 24.0, 0.0, 0.0], s * FRAC_PI_2, FRAC_PI_2, |b| {
            lathe(b, (0.0, 0.0), &[(-8.0, 6.0), (0.0, 7.0), (0.1, 8.5), (3.0, 8.5), (3.1, 7.0), (8.0, 5.0)], 40, NONE, SILVER, mat::PAINT);
            for i in 0..20 { let (q, c) = (i as f64 * TAU / 20.0).sin_cos(); tube(b, [8.6 * c, 0.4, 8.6 * q], [8.6 * c, 2.7, 8.6 * q], 0.35, 6, GREY, mat::PAINT); }
        });
    }
    // House of the crew in the middle, ships' port on top
    module(b, o, [0.0; 3], (-26.0, 26.0), 9.0, 0);
    turned(b, [-22.0, 0.0, 0.0], FRAC_PI_2, 0.0, |b| module(b, o, [0.0; 3], (0.0, 44.0), 7.5, 1));
    lathe(b, (0.0, 0.0), &[(7.0, 5.0), (15.0, 4.0), (15.2, 9.0), (16.5, 9.0), (16.6, 0.05)], 36, NONE, WHITE, mat::PAINT);
    for i in 0..16 { let (s, c) = (i as f64 * TAU / 16.0).sin_cos(); soft(b, (8.4 * c - 0.25, 8.4 * c + 0.25), (16.4, 16.9), (8.4 * s - 0.25, 8.4 * s + 0.25), 0.05, [1.0, 0.80, 0.45], mat::GLOW); }
    turned(b, [0.0, 16.6, 0.0], 0.4, 0.0, |b| crate::moon_shapes::hauler(b, 0.36, [0.72, 0.70, 0.66], [0.4, 0.8, 1.0]));
    // Transmitter: tiles on a ring, hung on cables below
    turned(b, [0.0, -120.0, 0.0], 0.0, PI, |b| {
        let r: f64 = 8.0;
        for q in -7i32..=7 {
            for t in -7i32..=7 {
                if (q + t).abs() > 7 { continue; }
                let (x, z) = (1.5 * r * q as f64, 3f64.sqrt() * r * (t as f64 + q as f64 * 0.5));
                let c = 0.62 + 0.14 * hash3a(q, t, 1, 5) as f32;
                hexagon(b, x, 0.0, z, r * 0.975, NONE, [c, c * 0.97, c * 0.88], mat::CORRUGATED);
            }
        }
        solid(b, o, (-80.0, 80.0), (-1.0, 0.5), (-85.0, 85.0));
        let p = |i: usize, r: f64| { let (s, c) = (i as f64 * TAU / 24.0).sin_cos(); (r * c, r * s) };
        for i in 0..24 {
            let (u, v) = (p(i, 104.0), p(i + 1, 104.0));
            tube(b, [u.0, -3.0, u.1], [v.0, -3.0, v.1], 1.1, 10, STEEL, mat::PAINT);
            tube(b, [u.0, -3.0, u.1], [u.0 * 0.86, -0.5, u.1 * 0.86], 0.5, 6, STEEL, mat::PAINT);
            if i % 3 == 0 { tube(b, [u.0, -3.0, u.1], [u.0 * 0.05, -112.0, u.1 * 0.05], 0.35, 6, SILVER, mat::PAINT); }
            if i % 6 == 0 { soft(b, (u.0 - 1.4, u.0 + 1.4), (-5.6, -3.0), (u.1 - 1.4, u.1 + 1.4), 0.3, [1.0, 0.10, 0.05], mat::BEACON); }
        }
    });
}

fn depot(b: &mut LmBuilder, o: &mut Vec<Block>, seed: i32) {
    // Tanks around a spine, with a shade of foil, ships at both ends
    truss(b, (-26.0, 26.0), 0.0, 0.0, 1.5, 0.14, 3.25, SILVER);
    solid(b, o, (-26.0, 26.0), (-1.6, 1.6), (-1.6, 1.6));
    for i in 0..3 {
        for j in 0..4 {
            let (s, c) = ((j as f64 + 0.5) * FRAC_PI_2).sin_cos();
            let (x, y, z) = (-15.0 + 13.0 * i as f64, 6.3 * s, 6.3 * c);
            let foil = (i + j + seed as usize) % 3 == 0;
            turned(b, [x, y, z], FRAC_PI_2, FRAC_PI_2, |b| {
                let col = if foil { GOLD } else { [WHITE, [0.74, 0.76, 0.78], [0.70, 0.40, 0.20]][(i * 2 + j) % 3] };
                lathe(b, (0.0, 0.0), &[(-5.2, 0.02), (-5.1, 1.0), (-4.6, 2.1), (-3.7, 2.9), (-2.6, 3.2), (2.6, 3.2), (3.7, 2.9), (4.6, 2.1), (5.1, 1.0), (5.2, 0.02)], 40, NONE, col, if foil { mat::FOIL } else { mat::PAINT });
                for h in [-2.4, 0.0, 2.4] { lathe(b, (0.0, 0.0), &[(h - 0.13, 3.2), (h - 0.11, 3.29), (h + 0.11, 3.29), (h + 0.13, 3.2)], 40, NONE, GREY, mat::PAINT); }
                solid(b, o, (-2.9, 2.9), (-4.8, 4.8), (-2.9, 2.9));
            });
            for d in [-2.4, 2.4] {
                tube(b, [x + d, 1.0 * s, 1.0 * c], [x + d, 3.5 * s, 3.5 * c], 0.16, 8, GREY, mat::PAINT);
            }
            tube(b, [x + 5.6, 4.4 * s, 4.4 * c], [x + 5.6, 1.2 * s, 1.2 * c], 0.12, 8, COPPER, mat::PAINT);
            tube(b, [x + 4.9, 6.1 * s, 6.1 * c], [x + 5.6, 4.4 * s, 4.4 * c], 0.12, 8, COPPER, mat::PAINT);
        }
    }
    for s in [-1.0, 1.0] {
        turned(b, [s * 26.0, 0.0, 0.0], s * FRAC_PI_2, 0.0, |b| {
            module(b, o, [0.0; 3], (0.0, 6.0), 2.4, 1);
            for k in 0..4 {
                let (q, c) = ((k as f64 + 0.5) * FRAC_PI_2).sin_cos();
                tube(b, [1.9 * c, 1.9 * q, 5.0], [2.9 * c, 2.9 * q, 8.4], 0.12, 8, [0.78, 0.55, 0.08], mat::PAINT);
                soft(b, (2.9 * c - 0.2, 2.9 * c + 0.2), (2.9 * q - 0.2, 2.9 * q + 0.2), (8.2, 8.6), 0.05, [1.0, 0.78, 0.42], mat::GLOW);
            }
        });
        wing(b, o, [s * 24.0, 1.7, 0.0], if s > 0.0 { 0.0 } else { 0.0 }, s, 3, 3.6, 5.0, 2.6, CELL);
    }
    turned(b, [0.0, 11.4, 0.0], seed as f64, 0.0, |b| crate::moon_shapes::hauler(b, 0.42, [0.66, 0.36, 0.16], [1.0, 0.7, 0.3]));
    tube(b, [0.0, 1.5, 0.0], [0.0, 12.6, 0.0], 0.45, 12, SILVER, mat::PAINT);
}

fn debris(b: &mut LmBuilder, o: &mut Vec<Block>, seed: i32) {
    let h = |k: i32, j: i32| hash3a(k, j, seed, 2203);
    // Upper stage, burnt at the bottom, a tank torn open
    turned(b, [0.0; 3], TAU * h(0, 1), 0.7 + 1.6 * h(0, 2), |b| {
        lathe(b, (0.0, 0.0), &[(-6.0, 1.2), (-5.4, 2.05), (-5.2, 2.1), (3.6, 2.1)], 44, NONE, WHITE, mat::PAINT);
        lathe(b, (0.0, 0.0), &[(3.6, 2.1), (3.7, 2.02), (5.2, 2.02), (5.2, 1.94), (3.2, 1.94), (2.6, 1.5), (2.4, 0.01)], 44, NONE, [0.18, 0.17, 0.16], mat::PAINT);
        for y in [-5.0, -1.6, 0.1, 3.5] { lathe(b, (0.0, 0.0), &[(y - 0.09, 2.1), (y - 0.07, 2.17), (y + 0.07, 2.17), (y + 0.09, 2.1)], 44, NONE, SILVER, mat::PAINT); }
        lathe(b, (0.0, 0.0), &[(-1.5, 2.105), (-0.1, 2.105)], 44, NONE, [0.30, 0.10, 0.06], mat::PAINT);
        // Engine
        lathe(b, (0.0, 0.0), &[(-9.6, 1.45), (-9.6, 1.55), (-8.6, 1.25), (-7.4, 0.72), (-6.6, 0.32), (-6.0, 0.45)], 36, NONE, [0.24, 0.20, 0.18], mat::PAINT);
        lathe(b, (0.0, 0.0), &[(-6.6, 0.25), (-7.4, 0.66), (-8.6, 1.18), (-9.6, 1.45)], 36, NONE, [0.10, 0.09, 0.09], mat::PAINT);
        for i in 0..5 { let (s, c) = (i as f64 * 1.257).sin_cos(); tube(b, [1.3 * c, -5.8, 1.3 * s], [0.4 * c, -6.8, 0.4 * s], 0.08, 7, COPPER, mat::PAINT); }
        tube(b, [2.2, -5.0, 0.0], [2.2, 3.4, 0.0], 0.09, 8, GREY, mat::PAINT);
        solid(b, o, (-1.9, 1.9), (-9.0, 5.0), (-1.9, 1.9));
    });
    for i in 0..2 {
        // Halves of the shroud
        turned(b, [16.0 * (h(i, 3) - 0.5) + 14.0 * (1.0 - 2.0 * i as f64), 14.0 * (h(i, 4) - 0.5), 22.0 * (h(i, 5) - 0.5)], TAU * h(i, 6), TAU * h(i, 7), |b| {
            const N: usize = 14;
            let line = [(0.0, 2.6), (6.0, 2.6), (8.0, 2.2), (9.6, 1.4), (10.6, 0.5), (10.9, 0.05)];
            for w in line.windows(2) {
                for k in 0..N {
                    let p = |k: usize, (y, r): (f64, f64)| { let (s, c) = (k as f64 / N as f64 * PI).sin_cos(); b.pt(r * c, y - 5.0, r * s) };
                    let q = [p(k, w[0]), p(k + 1, w[0]), p(k + 1, w[1]), p(k, w[1])];
                    let (s, c) = ((k as f64 + 0.5) / N as f64 * PI).sin_cos();
                    let n = b.right.scale(c).add(b.fwd.scale(s)).add(b.up.scale((w[0].1 - w[1].1) / (w[1].0 - w[0].0))).normalize();
                    b.push_quad(q[0], q[1], q[2], q[3], n, [0.72, 0.72, 0.70], mat::PAINT);
                    let q = q.map(|v| v.sub(n.scale(0.06)));
                    b.push_quad(q[0], q[1], q[2], q[3], n.neg(), [0.58, 0.50, 0.34], mat::CORRUGATED);
                }
            }
        });
    }
    // A broken wing, and pieces of all kinds around
    turned(b, [-13.0, 6.0, -9.0], 1.0, 0.8, |b| {
        panel(b, (-2.4, 0.0), (-1.4, 1.4), CELL);
        turned(b, [0.1, 0.0, 0.0], 0.0, 0.5, |b| panel(b, (0.0, 2.4), (-1.4, 1.4), CELL));
        tube(b, [2.4, 0.0, 0.0], [5.2, -0.7, 0.8], 0.05, 7, SILVER, mat::PAINT);
    });
    for i in 0..90 {
        let v = |j: i32| h(i + 10, j) - 0.5;
        let r = 8.0 + 30.0 * h(i + 10, 9).powf(0.7);
        let d = DVec3::new(v(1), v(2) * 0.7, v(3)).normalize().scale(r);
        let s = 0.06 + 0.7 * h(i + 10, 4).powi(4);
        turned(b, [d.x, d.y, d.z], TAU * v(5), TAU * v(6), |b| {
            let col = [SILVER, GOLD, WHITE, DARK, CELL][(h(i + 10, 7) * 5.0) as usize % 5];
            let flat = 0.06 + 0.5 * h(i + 10, 8);
            soft(b, (-s, s), (-s * flat, s * flat), (-s * 1.6, s * 1.6), 0.02, col, if i % 3 == 0 { mat::FOIL } else { mat::PAINT });
        });
    }
}

/// Points of light that cross the night sky: `(place, brightness)`. They shine as long as the sun reaches them.
pub fn passing(eye: DVec3, sun: DVec3, t: f64, out: &mut Vec<(DVec3, f32)>) {
    let mut one = |i: i32, slot: f64, ring: i32, high: f64, bright: f64| {
        let h = |k: i32| hash3a(ring, k, 17, 3907);
        let (tilt, node) = (0.5 + 1.1 * h(1), TAU * h(2));
        let e = DVec3::new(node.cos(), 0.0, node.sin());
        let f = DVec3::new(-node.sin() * tilt.cos(), tilt.sin(), node.cos() * tilt.cos());
        let r = R_EARTH + high;
        let a = TAU * h(3) + slot + t * (3.986e14 / (r * r * r)).sqrt();
        let p = e.scale(a.cos() * r).add(f.scale(a.sin() * r));
        let along = p.dot(sun);
        let miss = p.sub(sun.scale(along)).len();
        let lit = if along > 0.0 { 1.0 } else { smoothstep(R_EARTH, R_EARTH + 25_000.0, miss) };
        let d = p.dist(eye);
        // Above the horizon only
        let up = eye.normalize();
        if lit > 0.01 && d < 3.2e6 && d > 2.0e4 && (p.sub(eye).dot(up) > 0.10 * d || eye.len() > R_EARTH + 2.0e5) {
            let glint = 1.0 + 1.5 * (0.5 + 0.5 * (t * (0.2 + 0.3 * h(5)) + i as f64 * 1.7).sin()).powi(24);
            out.push((p, (lit * bright * glint * (7.0e5 / d).clamp(0.25, 1.6)) as f32));
        }
    };
    for i in 0..700 {
        one(i, 0.0, i, 420_000.0 + 700_000.0 * hash3a(i, 9, 17, 3907), 0.25 + 0.9 * hash3a(i, 8, 17, 3907).powi(3));
    }
    // Freshly launched ones, like beads on a string
    for ring in 0..12 {
        for k in 0..22 {
            one(k, k as f64 * 0.0055, 500 + ring, 380_000.0, 0.45);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn satellites_are_sound() {
        let all = satellites();
        println!("{} satellites", all.len());
        for k in KINDS {
            let s = all.iter().find(|s| s.kind == k).unwrap();
            let m = s.build();
            let far = m.verts.chunks_exact(10).map(|v| ((v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) as f64).sqrt()).fold(0.0, f64::max);
            println!("SAT {k:?}: {} vertices, {} triangles, reach {far:.1} of {}", m.verts.len() / 10, m.indices.len() / 3, s.radius);
            assert!(m.verts.iter().all(|v| v.is_finite()));
            assert!(far <= s.radius * 1.05 && far > s.radius * 0.6, "{k:?} reaches {far}");
            assert!(m.verts.len() / 10 < 90_000);
            // Triangles face the way their light says
            let p = |i: u32, o: usize| DVec3::new(m.verts[i as usize * 10 + o] as f64, m.verts[i as usize * 10 + o + 1] as f64, m.verts[i as usize * 10 + o + 2] as f64);
            let (mut good, mut bad) = (0, 0);
            for t in m.indices.chunks_exact(3) {
                let n = p(t[1], 0).sub(p(t[0], 0)).cross(p(t[2], 0).sub(p(t[0], 0)));
                if n.len() < 1e-7 { continue; }
                if n.dot(p(t[0], 3).add(p(t[1], 3)).add(p(t[2], 3))) > 0.0 { good += 1 } else { bad += 1 }
            }
            println!("    {good} good, {bad} inside out");
            assert!(bad * 9 < good, "{k:?}: {bad} inside out");
        }
        for (i, s) in all.iter().enumerate() {
            for q in all_structures().iter().filter(|q| q.afloat() && q.on_moon == s.on_moon) {
                let l = q.to_local(s.center.sub(q.center));
                assert!(l.x.hypot(l.y) > 400.0 || l.len() > 2.0e4, "{i} in the way of {}", q.label());
            }
        }
    }

    #[test]
    fn one_cannot_fly_through_them() {
        let s = &satellites()[0];
        let (p, look, _) = s.approach();
        assert!(push_out(p, 2.0, DVec3::ZERO).is_none());
        assert!(push_out(look, 2.0, DVec3::ZERO).is_some());
    }

    #[test]
    fn some_cross_the_evening_sky() {
        let (la, lo) = (5.0f64.to_radians(), (-30.0f64).to_radians());
        let up = DVec3::new(la.cos() * lo.cos(), la.sin(), la.cos() * lo.sin());
        let east = DVec3::Y.cross(up).normalize();
        let mut all = 0;
        for k in 0..20 {
            let mut n = Vec::new();
            passing(up.scale(R_EARTH + 30.0), east.scale(0.9877).sub(up.scale(0.1564)), 60.0 * k as f64, &mut n);
            all += n.len();
            if k == 0 {
                for (p, b) in &n {
                    let d = p.sub(up.scale(R_EARTH));
                    println!("LIGHT {:.0} km off, {:.0} deg high, {b:.2}", d.len() * 1e-3, (d.normalize().dot(up)).asin().to_degrees());
                }
            }
        }
        println!("{} in the sky on average", all as f64 / 20.0);
        assert!((60..1200).contains(&all));
    }
}
