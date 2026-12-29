//! The quarter of bars: four crooked blocks round a lane and a cross lane, with a different shop behind every few
//! metres of front, flats with cages and washing above, signs on brackets and lamps on wires.

use crate::interior::Facility;
use crate::landmarks::LmBuilder;
use crate::lot_pad::LotPad;
use crate::math::DVec3;
use crate::neon_city::letter;
use crate::noise::hash3a;
use crate::signs::{Place, Sign};

type Rgb = [f32; 3];

/// Known to `prop_fs`: what a wall is made of, told by a trace of glow.
pub(crate) const BRICK: f32 = 0.02;
pub(crate) const ASHLAR: f32 = 0.03;
pub(crate) const BOARDS: f32 = 0.04;

/// Rooms behind a pane, see `LmBuilder::add_pane`.
pub(crate) const BAR: f32 = 0.60;
pub(crate) const SHOP: f32 = 0.64;
pub(crate) const FLAT: f32 = 0.68;
pub(crate) const OFFICE: f32 = 0.72;

const IRON: Rgb = [0.17, 0.15, 0.14];
const TIN: Rgb = [0.40, 0.41, 0.41];
const TIMBER: [Rgb; 3] = [[0.20, 0.13, 0.085], [0.29, 0.19, 0.12], [0.15, 0.12, 0.10]];
const UNIT: Rgb = [0.66, 0.66, 0.62];
const WALLS: [(Rgb, f32); 6] = [
    ([0.44, 0.42, 0.38], 0.0), ([0.45, 0.25, 0.18], BRICK), ([0.52, 0.47, 0.38], 0.0),
    ([0.36, 0.38, 0.37], ASHLAR), ([0.38, 0.20, 0.15], BRICK), ([0.55, 0.52, 0.46], ASHLAR),
];
const CLOTHS: [Rgb; 6] = [[0.44, 0.07, 0.06], [0.07, 0.12, 0.28], [0.10, 0.22, 0.16], [0.52, 0.48, 0.40], [0.50, 0.32, 0.08], [0.24, 0.10, 0.18]];
const TRADES: [Facility; 6] = [Facility::Restaurant, Facility::Bar, Facility::Restaurant, Facility::Bar, Facility::Cafe, Facility::Arcade];

/// The paved floor of the quarter: level, with steps down to the ground at both mouths of the lane.
/// The drawing and the feet both take it from here. `r` metres to the right, `f` towards the street.
#[derive(Clone, Copy)]
pub(crate) struct Floor {
    pub h: f64,
    /// How far down and how long the steps are, in front and behind.
    pub steps: [(f64, f64); 2],
}

pub(crate) const HALF: (f64, f64) = (16.0, 12.0);
const MOUTH: f64 = 1.95;

impl Floor {
    pub fn lay(ground: impl Fn(f64, f64) -> f64) -> Floor {
        let h = [(0.0, 0.0), (-11.0, -9.0), (11.0, -9.0), (-11.0, 9.0), (11.0, 9.0), (0.0, 12.6), (0.0, -12.6)].iter().map(|p| ground(p.0, p.1)).fold(f64::MIN, f64::max) + 0.26;
        let steps = [1.0, -1.0].map(|s| {
            let (mut drop, mut len) = (0.26f64, 1.0f64);
            for _ in 0..3 {
                drop = (h - ground(0.0, s * (HALF.1 + len))).clamp(0.05, 4.5);
                len = (drop * 1.75).clamp(0.6, 5.0);
            }
            (drop, len)
        });
        Floor { h, steps }
    }

    pub fn under(&self, r: f64, f: f64) -> Option<f64> {
        if r.abs() <= HALF.0 && f.abs() <= HALF.1 {
            return Some(self.h);
        }
        let (drop, len) = self.steps[(f < 0.0) as usize];
        let out = f.abs() - HALF.1;
        (r.abs() <= MOUTH && out <= len).then(|| self.h - drop * out / len)
    }

    /// What the feet stand on, as the pads of car parks.
    pub fn pads(&self, x: f64, z: f64, fx: f64, fz: f64) -> [LotPad; 3] {
        let step = |k: usize| {
            let ((drop, len), s) = (self.steps[k], 1.0 - 2.0 * k as f64);
            let f = s * (HALF.1 + 0.5 * len);
            LotPad { x: x + fx * f, z: z + fz * f, fx, fz, half_w: MOUTH, half_d: 0.5 * len, h: self.h - 0.5 * drop, along: -s * drop / len, across: 0.0 }
        };
        [LotPad { x, z, fx, fz, half_w: HALF.0, half_d: HALF.1, h: self.h, along: 0.0, across: 0.0 }, step(0), step(1)]
    }

    /// `b` stands 0.26 m below the paving.
    pub fn draw_steps(&self, b: &mut LmBuilder) {
        for (k, (drop, len)) in self.steps.into_iter().enumerate() {
            let s = 1.0 - 2.0 * k as f64;
            let n = (drop / 0.17).ceil().max(1.0);
            for i in 0..n as i32 {
                let (z0, z1) = (s * (HALF.1 + len * i as f64 / n), s * (HALF.1 + len * (i + 1) as f64 / n));
                let y = 0.26 - drop * (i as f64 + 0.6) / n;
                b.add_box(-MOUTH, MOUTH, 0.26 - drop - 1.5, y, z0.min(z1), z0.max(z1), [0.36, 0.35, 0.33], ASHLAR);
            }
            if drop > 0.6 {
                for x in [-MOUTH - 0.12, MOUTH + 0.12] {
                    let y = |t: f64| 0.26 - drop * t;
                    for t in [0.02, 0.5, 0.98] {
                        let z = s * (HALF.1 + len * t);
                        b.add_strut([x, y(t) - 0.4, z], [x, y(t) + 0.92, z], 0.024, IRON, 0.0);
                    }
                    b.add_strut([x, y(0.0) + 0.92, s * HALF.1], [x, y(1.0) + 0.92, s * (HALF.1 + len)], 0.028, IRON, 0.0);
                }
            }
        }
    }
}

/// One side of a block: runs along x or z, and looks along the other.
struct Side {
    along_x: bool,
    from: f64,
    to: f64,
    /// Where the wall stands and which way it looks.
    at: f64,
    out: f64,
}

impl Side {
    fn slab(&self, b: &mut LmBuilder, a: (f64, f64), y: (f64, f64), d: (f64, f64), col: Rgb, emis: f32) {
        let (d0, d1) = (self.at + self.out * d.0, self.at + self.out * d.1);
        let (d0, d1) = (d0.min(d1), d0.max(d1));
        if self.along_x { b.add_box(a.0, a.1, y.0, y.1, d0, d1, col, emis) } else { b.add_box(d0, d1, y.0, y.1, a.0, a.1, col, emis) }
    }
    fn spot(&self, a: f64, d: f64) -> (f64, f64) {
        let d = self.at + self.out * d;
        if self.along_x { (a, d) } else { (d, a) }
    }
    fn ahead(&self, b: &LmBuilder) -> DVec3 {
        if self.along_x { b.fwd.scale(self.out) } else { b.right.scale(self.out) }
    }
    fn beside(&self, b: &LmBuilder) -> DVec3 {
        if self.along_x { b.right } else { b.fwd }
    }
    /// A pane between `a` in a room between `room`, whose floor lies at `floor`.
    #[allow(clippy::too_many_arguments)]
    fn pane(&self, b: &mut LmBuilder, a: (f64, f64), y: (f64, f64), d: f64, room: (f64, f64), floor: f64, seed: f64, kind: f32) {
        let ((x0, z0), (x1, z1), n) = (self.spot(a.0, d), self.spot(a.1, d), self.ahead(b));
        let wide = room.1 - room.0;
        let (p, q) = (b.pt(x0, y.0, z0), b.pt(x1, y.0, z1));
        b.add_pane(p, q, n, ((a.0 - room.0) / wide, (a.1 - room.0) / wide), (y.0 - floor, y.1 - floor), wide, seed, kind);
    }
    /// A bar no thicker than a finger.
    fn bar(&self, b: &mut LmBuilder, p: (f64, f64, f64), q: (f64, f64, f64), half: f64) {
        let ((x0, z0), (x1, z1)) = (self.spot(p.0, p.2), self.spot(q.0, q.2));
        b.add_strut([x0, p.1, z0], [x1, q.1, z1], half, IRON, 0.0);
    }
}

fn lantern(b: &mut LmBuilder, x: f64, z: f64, top: f64, size: f64, col: Rgb) {
    let r = 0.19 * size;
    let y = |f: f64| top - 0.58 * size * f;
    b.add_frustum(x, z, y(0.12), y(0.0), r * 0.55, r * 0.5, 8, IRON, 0.0, true);
    b.add_frustum(x, z, y(0.42), y(0.12), r, r * 0.72, 8, col, 13.0, false);
    b.add_frustum(x, z, y(0.90), y(0.42), r * 0.72, r, 8, col, 13.0, false);
    b.add_frustum(x, z, y(1.0), y(0.90), r * 0.5, r * 0.55, 8, IRON, 0.0, false);
}

pub(crate) fn build(b: &mut LmBuilder, tall: bool, culture: u8, neon: bool, seed: i32) {
    let east = culture == 0;
    let glow: [Rgb; 2] = if east { [[1.00, 0.24, 0.13], [1.00, 0.78, 0.36]] } else { [[1.00, 0.76, 0.40], [1.00, 0.88, 0.62]] };
    b.add_box(-16.0, 16.0, -5.5, 0.26, -12.0, 12.0, [0.27, 0.265, 0.26], ASHLAR);
    // A gutter down the middle of the lane
    b.add_box(-0.16, 0.16, 0.26, 0.275, -12.0, 12.0, [0.12, 0.12, 0.12], 0.0);

    let tops = if tall { [19.5, 22.0, 24.5, 18.0] } else { [11.8, 13.4, 14.2, 10.6] };
    for (k, &(x0, x1, z0, z1)) in [(-14.8f64, -1.7f64, 1.5f64, 11.2f64), (1.7, 14.8, 1.5, 11.2), (-14.8, -1.7, -11.2, -1.5), (1.7, 14.8, -11.2, -1.5)].iter().enumerate() {
        let k = k as i32;
        let r = |i: i32| hash3a(i, k + 7 * seed, 31, 9173);
        let (wall, stuff) = WALLS[((r(0) * 3.0) as usize + 2 * k as usize) % WALLS.len()];
        let (wall2, stuff2) = WALLS[((r(1) * 6.0) as usize) % WALLS.len()];
        let top = tops[k as usize];
        let storeys = (((top - 3.9) / 2.95) as usize).max(1);
        let floor = (top - 3.9) / storeys as f64;
        b.add_box(x0 + 0.12, x1 - 0.12, 0.2, 3.9, z0 + 0.12, z1 - 0.12, TIMBER[(k % 3) as usize], 0.0);
        // Two houses grown together, one a storey lower
        let mid = x0 + (x1 - x0) * (0.42 + 0.16 * r(2));
        let low = if r(3) < 0.5 { 0 } else { 1 };
        for (h, (p, q)) in [(x0, mid), (mid, x1)].into_iter().enumerate() {
            let t = if h == low { top - floor } else { top };
            let (c, s) = if h == 0 { (wall, stuff) } else { (wall2, stuff2) };
            b.add_box(p, q, 3.9, t, z0, z1, c, s);
            // Coping round a flat roof
            for (a0, a1, d0, d1) in [(p - 0.08, q + 0.08, z0 - 0.08, z0 + 0.18), (p - 0.08, q + 0.08, z1 - 0.18, z1 + 0.08), (p - 0.08, p + 0.18, z0, z1), (q - 0.18, q + 0.08, z0, z1)] {
                b.add_box(a0, a1, t, t + 0.55, d0, d1, c.map(|v| v * 0.86), 0.0);
            }
            // Sheds, tanks, aerials
            let (cx, cz) = (0.5 * (p + q), 0.5 * (z0 + z1));
            if r(4 + h as i32) < 0.7 {
                b.add_box(cx - 1.5, cx + 1.5, t, t + 2.2, cz - 1.3, cz + 1.3, TIN, BOARDS);
                let g = [b.pt(cx - 1.8, t + 2.15, cz - 1.6), b.pt(cx + 1.8, t + 2.15, cz - 1.6), b.pt(cx + 1.8, t + 2.65, cz + 1.6), b.pt(cx - 1.8, t + 2.65, cz + 1.6)];
                let n = b.up.scale(3.2).sub(b.fwd.scale(0.5)).normalize();
                b.push_quad(g[0], g[1], g[2], g[3], n, [0.34, 0.28, 0.24], BOARDS);
                b.push_quad(g[0], g[1], g[2], g[3], n.neg(), IRON, 0.0);
            }
            b.add_frustum(cx + 1.2, cz + 2.9, t + 0.55, t + 2.1, 0.68, 0.68, 12, [0.52, 0.56, 0.56], 0.0, true);
            for (dx, dz) in [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)] {
                b.add_strut([cx + 1.2 + dx, t, cz + 2.9 + dz], [cx + 1.2 + dx, t + 0.6, cz + 2.9 + dz], 0.05, IRON, 0.0);
            }
            b.add_strut([cx - 1.9, t, cz - 2.4], [cx - 1.9, t + 3.4, cz - 2.4], 0.025, IRON, 0.0);
            for j in 0..4 {
                let y = t + 2.5 + 0.25 * j as f64;
                b.add_strut([cx - 2.5 + 0.08 * j as f64, y, cz - 2.4], [cx - 1.3 - 0.08 * j as f64, y, cz - 2.4], 0.014, IRON, 0.0);
            }
        }

        let (ox, oz) = (if x1 < 0.0 { -1.0 } else { 1.0 }, if z0 > 0.0 { 1.0 } else { -1.0 });
        let sides = [
            (Side { along_x: true, from: x0, to: x1, at: if oz > 0.0 { z1 } else { z0 }, out: oz }, true),
            (Side { along_x: false, from: z0, to: z1, at: if ox < 0.0 { x1 } else { x0 }, out: -ox }, false),
            (Side { along_x: false, from: z0, to: z1, at: if ox < 0.0 { x0 } else { x1 }, out: ox }, true),
            (Side { along_x: true, from: x0, to: x1, at: if oz > 0.0 { z0 } else { z1 }, out: -oz }, false),
        ];
        for (n, (side, open)) in sides.iter().enumerate() {
            let r = |i: i32| hash3a(i, k * 5 + n as i32 + 40 * seed, 57, 9173);
            let len = side.to - side.from;
            // How far things may stick out: the lanes are narrow
            let reach = if *open { 1.0 } else { 0.62 };
            let shops = (len / 3.1).round() as i32;
            let wide = len / shops as f64;
            for i in 0..shops {
                let q = |j: i32| r(i * 40 + j);
                let (a, c) = (side.from + wide * i as f64, side.from + wide * (i + 1) as f64);
                let m = 0.5 * (a + c);
                let wood = TIMBER[(q(0) * 3.0) as usize % 3];
                let cloth = CLOTHS[(q(1) * 6.0) as usize % 6];
                // Posts, a low wall, a counter window or a sliding door of lattice
                for e in [a, c] {
                    side.slab(b, ((e - 0.11).max(side.from), (e + 0.11).min(side.to)), (0.2, 3.9), (-0.14, 0.10), wood, 0.0);
                }
                let door = if q(2) < 0.5 { (a + 0.11, a + 1.35) } else { (c - 1.35, c - 0.11) };
                let pane = if q(2) < 0.5 { (a + 1.35, c - 0.11) } else { (a + 0.11, c - 1.35) };
                let trade = TRADES[(q(5) * 6.0) as usize % 6];
                let kind = if matches!(trade, Facility::Arcade) { SHOP } else { BAR };
                side.pane(b, door, (0.26, 2.35), -0.02, (a, c), 0.26, q(3), kind);
                side.pane(b, pane, (1.0, 2.35), -0.02, (a, c), 0.26, q(3), kind);
                side.slab(b, (pane.0, pane.1), (0.26, 0.96), (-0.12, 0.04), wood.map(|v| v * 1.25), BOARDS);
                side.slab(b, (pane.0 - 0.02, pane.1 + 0.02), (0.96, 1.03), (-0.12, 0.16), wood, 0.0);
                side.slab(b, (a, c), (2.35, 2.47), (-0.12, 0.07), wood, 0.0);
                let bars = if q(4) < 0.5 { 5 } else { 3 };
                for (p, w) in [(door.0, door.1 - door.0), (pane.0, pane.1 - pane.0)] {
                    for j in 1..bars {
                        let x = p + w * j as f64 / bars as f64;
                        side.slab(b, (x - 0.018, x + 0.018), (if p == door.0 { 0.28 } else { 1.03 }, 2.35), (-0.02, 0.025), wood, 0.0);
                    }
                }
                side.slab(b, (door.0, door.1), (1.05, 1.10), (-0.02, 0.03), wood, 0.0);
                // The board with the name, and cloth in the doorway
                let sign = Sign::new(trade, Place::Fascia, culture, neon, [q(6), q(7), q(8)]);
                side.slab(b, (a + 0.14, c - 0.14), (2.78, 3.52), (-0.12, 0.05), wood.map(|v| v * 0.75), BOARDS);
                let h = 0.56f64.min((wide - 0.5) / sign.chars());
                let (sx, sz) = side.spot(m, 0.075);
                let ahead = side.ahead(b);
                letter(b, &sign, true, sx, sz, 3.15 - 0.5 * h, h, ahead);
                if q(9) < 0.75 {
                    let n = 4;
                    let w = (door.1 - door.0 - 0.06) / n as f64;
                    for j in 0..n {
                        let x = door.0 + 0.03 + w * j as f64;
                        let deep = 0.07 + 0.03 * q(20 + j);
                        side.slab(b, (x + 0.012, x + w - 0.012), (1.72 + 0.05 * q(24 + j), 2.33), (deep, deep + 0.012), cloth, 0.0);
                    }
                }
                // A little roof of tin or tiles over it, and a lamp or two
                let (hi, lo) = (3.86, 3.60);
                let quad = [(a, hi, 0.0), (c, hi, 0.0), (c, lo, reach), (a, lo, reach)].map(|(x, y, d)| { let (x, z) = side.spot(x, d); b.pt(x, y, z) });
                let up = b.up.scale(reach).add(ahead.scale(hi - lo)).normalize();
                let tin = if q(10) < 0.5 { TIN } else { [0.27, 0.22, 0.20] };
                b.push_quad(quad[0], quad[1], quad[2], quad[3], up, tin, BOARDS);
                b.push_quad(quad[0], quad[1], quad[2], quad[3], up.neg(), wood, 0.0);
                side.slab(b, (a, c), (lo - 0.10, lo), (reach - 0.03, reach), tin.map(|v| v * 0.8), 0.0);
                if q(11) < 0.7 {
                    let (x, z) = side.spot(if q(2) < 0.5 { door.1 + 0.12 } else { door.0 - 0.12 }, 0.34);
                    if east {
                        lantern(b, x, z, 2.72, 1.0, glow[(q(12) < 0.4) as usize]);
                    } else {
                        b.add_frustum(x, z, 2.45, 2.68, 0.13, 0.05, 8, IRON, 0.0, true);
                        b.add_frustum(x, z, 2.38, 2.45, 0.05, 0.10, 8, glow[1], 0.8, false);
                    }
                }
                // What stands at the door
                if *open {
                    let x = 0.5 * (pane.0 + pane.1);
                    match (q(13) * 5.0) as i32 {
                        0 => {
                            for j in 0..3 {
                                let y = 0.26 + 0.31 * j as f64;
                                side.slab(b, (x - 0.24, x + 0.24), (y, y + 0.29), (0.16, 0.52), [0.52, 0.36, 0.07], BOARDS);
                            }
                        }
                        1 => {
                            // A standing sign
                            side.slab(b, (x - 0.30, x + 0.30), (0.34, 1.34), (0.42, 0.56), IRON, 0.0);
                            let s = Sign::new(TRADES[(q(14) * 6.0) as usize % 6], Place::Mark, culture, neon, [q(15), 0.7, q(16)]);
                            let (sx, sz) = side.spot(x, 0.575);
                            letter(b, &s, true, sx, sz, 0.62, 0.50f64.min(0.52 / s.chars()), ahead);
                        }
                        2 => {
                            let (px, pz) = side.spot(x, 0.40);
                            b.add_frustum(px, pz, 0.26, 0.62, 0.17, 0.22, 8, [0.42, 0.24, 0.16], 0.0, true);
                            b.add_frustum(px, pz, 0.62, 1.15, 0.30, 0.10, 7, [0.13, 0.24, 0.08], 0.0, true);
                        }
                        3 => {
                            for j in [-0.36f64, 0.36] {
                                let (px, pz) = side.spot(x + j, 0.42);
                                b.add_frustum(px, pz, 0.26, 0.70, 0.10, 0.10, 6, IRON, 0.0, false);
                                b.add_frustum(px, pz, 0.70, 0.78, 0.17, 0.17, 8, cloth, 0.0, true);
                            }
                        }
                        _ => {}
                    }
                }
            }

            // The flats above
            let bays = (len / 3.4).round() as i32;
            let wide = len / bays as f64;
            for st in 0..storeys as i32 {
                let y = 3.9 + floor * st as f64;
                side.slab(b, (side.from, side.to), (y - 0.06, y + 0.08), (-0.02, 0.06), wall.map(|v| v * 0.8), 0.0);
                for i in 0..bays {
                    let q = |j: i32| r(2000 + (st * 11 + i) * 20 + j);
                    let m = side.from + wide * (i as f64 + 0.5) + 0.25 * (q(0) - 0.5);
                    // One of the two houses is lower
                    let gone = if side.along_x { (m < mid) == (low == 0) } else { (side.at < mid) == (low == 0) };
                    if gone && st + 1 == storeys as i32 || q(1) < 0.10 {
                        continue;
                    }
                    let half = if q(2) < 0.35 { 0.62 } else { 0.92 };
                    let (s, t) = (y + 0.85, y + 2.25);
                    side.pane(b, (m - half, m + half), (s, t), 0.02, (m - 0.5 * wide, m + 0.5 * wide), y + 0.08, q(3), FLAT);
                    let frame = if q(4) < 0.5 { [0.34, 0.33, 0.31] } else { [0.22, 0.17, 0.14] };
                    for x in [m - half, m, m + half] {
                        side.slab(b, (x - 0.035, x + 0.035), (s, t), (0.0, 0.07), frame, 0.0);
                    }
                    side.slab(b, (m - half - 0.05, m + half + 0.05), (t, t + 0.09), (0.0, 0.09), frame, 0.0);
                    side.slab(b, (m - half - 0.08, m + half + 0.08), (s - 0.10, s), (0.0, 0.15), wall.map(|v| v * 1.15), 0.0);
                    let kind = q(5);
                    if kind < 0.30 {
                        // A cage with pots in it
                        let d = 0.55f64.min(reach);
                        let (p, c) = (m - half - 0.12, m + half + 0.12);
                        side.slab(b, (p, c), (s - 0.24, s - 0.19), (0.0, d), IRON, 0.0);
                        for y in [s + 0.35, t + 0.10] {
                            side.bar(b, (p, y, d), (c, y, d), 0.014);
                            side.bar(b, (p, y, 0.0), (p, y, d), 0.014);
                            side.bar(b, (c, y, 0.0), (c, y, d), 0.014);
                        }
                        let bars = if *open { 6 } else { 3 };
                        for j in 0..=bars {
                            let x = p + (c - p) * j as f64 / bars as f64;
                            side.bar(b, (x, s - 0.2, d), (x, t + 0.10, d), 0.011);
                        }
                        if q(6) < 0.6 {
                            let (px, pz) = side.spot(m - 0.3, 0.5 * d);
                            b.add_frustum(px, pz, s - 0.19, s + 0.02, 0.09, 0.12, 6, [0.45, 0.24, 0.15], 0.0, true);
                            b.add_frustum(px, pz, s + 0.02, s + 0.34, 0.17, 0.05, 6, [0.14, 0.26, 0.09], 0.0, true);
                        }
                    } else if kind < 0.55 {
                        // Washing on a pole
                        let d = 0.50f64.min(reach);
                        side.bar(b, (m - half, t + 0.02, 0.0), (m - half, t + 0.02, d), 0.012);
                        side.bar(b, (m + half, t + 0.02, 0.0), (m + half, t + 0.02, d), 0.012);
                        side.bar(b, (m - half - 0.1, t + 0.03, d - 0.04), (m + half + 0.1, t + 0.03, d - 0.04), 0.012);
                        let mut x = m - half + 0.05;
                        let mut j = 0;
                        while x < m + half - 0.3 && *open {
                            let w = 0.28 + 0.22 * q(10 + j);
                            let c = [[0.62, 0.61, 0.57], [0.22, 0.30, 0.42], [0.50, 0.20, 0.18], [0.60, 0.52, 0.36]][(q(14 + j) * 4.0) as usize % 4];
                            side.slab(b, (x, x + w), (t - 0.45 - 0.3 * q(17 + j), t + 0.03), (d - 0.045, d - 0.035), c, 0.0);
                            x += w + 0.07;
                            j += 1;
                        }
                    }
                    if kind > 0.45 && kind < 0.85 {
                        // The outside half of an air conditioner on two brackets, with its fan
                        let (x, d) = (m + half * 0.2, 0.34);
                        side.slab(b, (x, x + 0.74), (y + 0.16, y + 0.68), (0.06, d), UNIT, 0.0);
                        side.slab(b, (x + 0.06, x + 0.50), (y + 0.21, y + 0.63), (d, d + 0.012), [0.24, 0.24, 0.24], 0.0);
                        side.slab(b, (x + 0.02, x + 0.72), (y + 0.11, y + 0.16), (0.0, d), IRON, 0.0);
                    }
                }
            }
            // Pipes, a bundle of wires, meters
            let pipe = side.from + 0.35 + 0.3 * r(1);
            side.bar(b, (pipe, 0.3, 0.09), (pipe, top - floor, 0.09), 0.05);
            side.bar(b, (side.from, 3.96, 0.12), (side.to, 3.98, 0.12), 0.030);
            side.slab(b, (side.to - 0.9, side.to - 0.5), (4.3, 4.85), (0.0, 0.16), [0.46, 0.47, 0.46], 0.0);

            // Signs on brackets, read from both sides
            let blades = if *open { 3 } else { 2 };
            for j in 0..blades {
                let q = |i: i32| r(7000 + j * 20 + i);
                let s = Sign::new(TRADES[(q(0) * 6.0) as usize % 6], Place::Blade, culture, neon, [q(1), q(2), q(3)]);
                let w = if *open { 0.62 + 0.25 * q(4) } else { 0.50 };
                let room = top - floor - 4.8;
                let h = w.min(room.min(5.2) / s.chars());
                let long = h * s.chars();
                let y = 4.35 + (room - long).max(0.0) * 0.7 * q(5);
                let a = side.from + len * (j as f64 + 0.5 + 0.3 * (q(6) - 0.5)) / blades as f64;
                let d = 0.16 + 0.5 * h;
                side.slab(b, (a - 0.055, a + 0.055), (y - 0.05, y + long + 0.05), (0.13, 0.19 + h), [0.09, 0.09, 0.10], 0.0);
                for e in [y + 0.15, y + long - 0.15] {
                    side.bar(b, (a, e, 0.0), (a, e, 0.16), 0.02);
                }
                let (n, (x0, z0), (x1, z1)) = (side.beside(b), side.spot(a + 0.065, d), side.spot(a - 0.065, d));
                letter(b, &s, false, x0, z0, y, h, n);
                letter(b, &s, false, x1, z1, y, h, n.neg());
                if *open && s.shines() && j == 1 {
                    let (x, z) = side.spot(a, 1.6);
                    b.push_light(x, y.min(5.5), z, s.glow());
                }
            }
        }
    }

    // Gates at both mouths of the lane
    for (g, z) in [-11.45f64, 11.45].into_iter().enumerate() {
        for x in [-1.86f64, 1.86] {
            b.add_frustum(x, z, 0.2, 5.1, 0.10, 0.08, 8, IRON, 0.0, true);
        }
        b.add_box(-2.0, 2.0, 4.05, 5.05, z - 0.10, z + 0.10, [0.10, 0.09, 0.09], 0.0);
        b.add_box(-2.15, 2.15, 5.05, 5.14, z - 0.16, z + 0.16, IRON, 0.0);
        let r = |i: i32| hash3a(i, seed, 83, 9173);
        let s = Sign::new(Facility::Bar, Place::Roof, culture, neon, [r(1), 0.7, r(2 + g as i32)]);
        let h = 0.74f64.min(3.7 / s.chars());
        for f in [1.0f64, -1.0] {
            let n = b.fwd.scale(f);
            letter(b, &s, true, 0.0, z + 0.12 * f, 4.55 - 0.5 * h, h, n);
        }
        for k in -1i32..=1 {
            let x = k as f64 * 1.05;
            if east { lantern(b, x, z, 4.02, 1.15, glow[0]) } else { lantern(b, x, z, 4.02, 0.7, glow[1]) }
        }
    }

    // Stalls in the cross lane: a counter with a grill, stools, a roof of canvas
    for (k, x) in [-6.5f64, 6.8].into_iter().enumerate() {
        let cloth = CLOTHS[k];
        b.add_box(x - 1.6, x + 1.6, 0.26, 1.02, -0.42, 0.42, TIMBER[1], BOARDS);
        b.add_box(x - 1.75, x + 1.75, 1.02, 1.08, -0.60, 0.60, [0.42, 0.29, 0.18], 0.0);
        b.add_box(x - 0.9, x + 0.3, 1.08, 1.20, -0.22, 0.24, [0.16, 0.16, 0.16], 0.0);
        b.add_box(x - 0.85, x + 0.25, 1.20, 1.21, -0.18, 0.20, [1.0, 0.42, 0.12], 0.4);
        for j in 0..4 {
            b.add_frustum(x + 0.55 + 0.24 * j as f64, 0.05, 1.08, 1.17, 0.05, 0.09, 8, [0.58, 0.55, 0.48], 0.0, true);
        }
        for px in [x - 1.7, x + 1.7] {
            for pz in [-0.62f64, 0.62] {
                b.add_strut([px, 0.26, pz], [px, 2.45, pz], 0.035, TIMBER[0], 0.0);
            }
        }
        for s in [-1.0f64, 1.0] {
            let g = [b.pt(x - 1.9, 2.36, s * 1.0), b.pt(x + 1.9, 2.36, s * 1.0), b.pt(x + 1.9, 2.82, 0.0), b.pt(x - 1.9, 2.82, 0.0)];
            let n = b.up.add(b.fwd.scale(s * 0.46)).normalize();
            b.push_quad(g[0], g[1], g[2], g[3], n, cloth, 0.0);
            b.push_quad(g[0], g[1], g[2], g[3], n.neg(), cloth.map(|v| v * 0.7), 0.0);
            b.add_box(x - 1.9, x + 1.9, 2.12, 2.36, s * 1.0 - 0.006, s * 1.0 + 0.006, cloth, 0.0);
        }
        for j in 0..3 {
            let sx = x - 1.0 + j as f64;
            b.add_frustum(sx, 0.92, 0.26, 0.70, 0.09, 0.07, 6, IRON, 0.0, false);
            b.add_frustum(sx, 0.92, 0.70, 0.78, 0.16, 0.16, 8, CLOTHS[0], 0.0, true);
        }
        lantern(b, x + 1.55, 0.80, 2.25, 0.8, glow[0]);
        b.push_light(x, 2.1, 0.3, 0.0);
    }

    // Lamps on wires from wall to wall, sagging a little
    for i in 0..6 {
        let z = -9.6 + 3.84 * i as f64;
        if z.abs() < 1.0 {
            continue;
        }
        let sag = |x: f64| 3.98 + 0.13 * x * x;
        for j in 0..6 {
            let (x, y) = (-1.8 + 0.6 * j as f64, -1.2 + 0.6 * j as f64);
            b.add_strut([x, sag(x), z], [y, sag(y), z], 0.012, IRON, 0.0);
        }
        for j in -1i32..=1 {
            let x = 0.95 * j as f64;
            lantern(b, x, z, sag(x) - 0.02, if east { 0.92 } else { 0.5 }, glow[((i + j) & 1) as usize]);
        }
        b.add_strut([-1.7, 7.4 + 0.3 * (i % 3) as f64, z + 0.6], [1.7, 7.1 + 0.4 * (i % 2) as f64, z + 0.9], 0.014, IRON, 0.0);
    }
    // Machines with drinks at two corners
    for (x, z, s, col) in [(-3.2f64, 11.45f64, 1.0f64, [0.78, 0.79, 0.79]), (3.2, -11.45, -1.0, [0.50, 0.08, 0.07])] {
        let (z0, z1) = (z.min(z + s * 0.65), z.max(z + s * 0.65));
        b.add_box(x - 0.58, x + 0.58, 0.26, 2.05, z0, z1, col, 0.0);
        let d = z + s * 0.66;
        b.add_box(x - 0.48, x + 0.48, 0.98, 1.90, d - 0.02, d + 0.02, [0.92, 0.97, 1.0], 14.0);
        b.add_box(x - 0.42, x + 0.42, 0.38, 0.66, d - 0.02, d + 0.02, [0.09, 0.09, 0.10], 0.0);
        b.push_light(x, 1.4, z + s * 1.1, 1.0);
    }
    b.push_light(0.0, 3.4, -6.5, 0.0);
    b.push_light(0.0, 3.4, 6.5, 0.0);
}
