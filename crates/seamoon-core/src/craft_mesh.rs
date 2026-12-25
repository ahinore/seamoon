//! Shapes of the ship, the submarine and the spaceship. +Z is ahead, +Y up. Moving parts have flags of their own, see
//! `CRAFT_GLSL` in the shaders: -13 propeller, -14 landing legs, -15 ramp, -18 sliding door, -19 hatch (-16 and -17
//! are the doors of the car and the plane).

use crate::living_city::VoxelActorBuilder;

type Ring = Vec<[f32; 2]>;

const WHITE: [f32; 3] = [0.92, 0.94, 0.96];
const DARK: [f32; 3] = [0.13, 0.15, 0.18];
const STEEL: [f32; 3] = [0.62, 0.65, 0.69];
const GLASS: [f32; 3] = [0.10, 0.20, 0.30];
const TINT: [f32; 3] = [1.0; 3];
const LAMP: [f32; 3] = [1.0, 0.95, 0.82];

struct Shape(VoxelActorBuilder);

impl Shape {
    fn new() -> Shape { Shape(VoxelActorBuilder::new()) }

    fn block(&mut self, x: (f32, f32), y: (f32, f32), z: (f32, f32), c: [f32; 3], flag: f32) {
        self.0.add_box(x.0, x.1, y.0, y.1, z.0, z.1, c, flag);
    }

    /// The same on both sides.
    fn pair(&mut self, x: (f32, f32), y: (f32, f32), z: (f32, f32), c: [f32; 3], flag: f32) {
        self.block(x, y, z, c, flag);
        self.block((-x.1, -x.0), y, z, c, flag);
    }

    /// A flat face looking away from `inner`.
    fn face(&mut self, p: [[f32; 3]; 4], inner: [f32; 3], c: [f32; 3], flag: f32) {
        let sub = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        // Diagonals, which works for bent faces as well
        let (a, b) = (sub(p[2], p[0]), sub(p[3], p[1]));
        let n = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
        let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-9);
        let mid: [f32; 3] = std::array::from_fn(|i| (p[0][i] + p[1][i] + p[2][i] + p[3][i]) * 0.25 - inner[i]);
        let s = if n[0] * mid[0] + n[1] * mid[1] + n[2] * mid[2] < 0.0 { -1.0 } else { 1.0 } / l;
        self.0.push_quad_auto(p, [n[0] * s, n[1] * s, n[2] * s], c, flag);
    }

    /// Skin over cross sections `(z, outline)`; `paint(side)` gives colour and flag of each strip along it.
    fn loft(&mut self, rings: &[(f32, Ring)], paint: impl Fn(usize) -> ([f32; 3], f32)) {
        for w in rings.windows(2) {
            let (za, a, zb, b) = (w[0].0, &w[0].1, w[1].0, &w[1].1);
            let n = a.len();
            let mean = |i: usize| a.iter().chain(b).map(|p| p[i]).sum::<f32>() / (2 * n) as f32;
            let inner = [mean(0), mean(1), (za + zb) * 0.5];
            for j in 0..n {
                let k = (j + 1) % n;
                let (c, f) = paint(j);
                self.face([[a[j][0], a[j][1], za], [a[k][0], a[k][1], za], [b[k][0], b[k][1], zb], [b[j][0], b[j][1], zb]], inner, c, f);
            }
        }
    }

    /// Closes an outline that starts at the left of its top and is the same left and right.
    fn cap(&mut self, z: f32, r: &Ring, ahead: bool, c: [f32; 3], flag: f32) {
        let n = r.len();
        let at = |i: usize| [r[i][0], r[i][1], z];
        for j in 0..n / 2 - 1 {
            self.face([at(j), at(j + 1), at(n - 2 - j), at(n - 1 - j)], [0.0, r[0][1] * 0.5, z - if ahead { 1.0 } else { -1.0 }], c, flag);
        }
    }

    /// A round face looking ahead.
    fn disc(&mut self, z: f32, (cx, cy): (f32, f32), r: f32, c: [f32; 3]) {
        let q = round(cx, cy, r, 12);
        for j in (0..12).step_by(2) {
            let at = |i: usize| [q[i % 12][0], q[i % 12][1], z];
            self.0.push_quad_auto([[cx, cy, z], at(j), at(j + 1), at(j + 2)], [0.0, 0.0, 1.0], c, 0.0);
        }
    }

    /// A plate with corners `(x, z)` between the heights `y0` and `y1`.
    fn plate(&mut self, p: [[f32; 2]; 4], y: [f32; 2], c: [f32; 3], flag: f32) {
        let at = |i: usize, y: f32| [p[i][0], y, p[i][1]];
        let m = [p.iter().map(|q| q[0]).sum::<f32>() * 0.25, (y[0] + y[1]) * 0.5, p.iter().map(|q| q[1]).sum::<f32>() * 0.25];
        for h in y {
            self.face([at(0, h), at(1, h), at(2, h), at(3, h)], m, c, flag);
        }
        for i in 0..4 {
            let k = (i + 1) % 4;
            self.face([at(i, y[0]), at(k, y[0]), at(k, y[1]), at(i, y[1])], m, c, flag);
        }
    }

    /// A fin with corners `(y, z)` between `x0` and `x1`.
    fn fin(&mut self, p: [[f32; 2]; 4], x: [f32; 2], c: [f32; 3], flag: f32) {
        let at = |i: usize, x: f32| [x, p[i][0], p[i][1]];
        let m = [(x[0] + x[1]) * 0.5, p.iter().map(|q| q[0]).sum::<f32>() * 0.25, p.iter().map(|q| q[1]).sum::<f32>() * 0.25];
        for h in x {
            self.face([at(0, h), at(1, h), at(2, h), at(3, h)], m, c, flag);
        }
        for i in 0..4 {
            let k = (i + 1) % 4;
            self.face([at(i, x[0]), at(k, x[0]), at(k, x[1]), at(i, x[1])], m, c, flag);
        }
    }

    fn done(self) -> (Vec<f32>, Vec<u16>) { self.0.finish() }
}

/// Points on a circle, starting at the left of the top; `n` even.
fn round(cx: f32, cy: f32, r: f32, n: usize) -> Ring {
    (0..n).map(|i| {
        let a = std::f32::consts::TAU * (i as f32 + 0.5) / n as f32;
        [cx - r * a.sin(), cy + r * a.cos()]
    }).collect()
}

/// A left half from the top down, and its mirror image.
fn both(half: &[[f32; 2]]) -> Ring {
    half.iter().copied().chain(half.iter().rev().map(|p| [-p[0], p[1]])).collect()
}

/// The rover for the Moon, 5.6 m long: a glass nose, a lab behind the seats and six wheels with claws. Seats and door
/// are where those of the car are.
pub fn build_rover() -> (Vec<f32>, Vec<u16>) {
    let mut s = Shape::new();
    let (paint, foil, frame) = (TINT, [0.86, 0.62, 0.20], [0.24, 0.26, 0.29]);
    // Frame, floor and lower walls; the right door opens
    s.block((-0.95, 0.95), (0.34, 0.48), (-3.12, 1.62), frame, 0.0);
    s.block((-1.02, -0.84), (0.48, 0.98), (-1.18, 0.62), paint, -1.0);
    s.block((0.84, 1.02), (0.48, 0.98), (-1.18, 0.62), paint, -16.0);
    s.block((1.02, 1.05), (0.66, 0.80), (-1.00, -0.10), foil, -16.0);
    s.block((-1.05, -1.02), (0.66, 0.80), (-1.18, 0.62), foil, 0.0);
    s.block((-0.98, 0.98), (0.48, 0.92), (0.62, 1.10), paint, -1.0);
    // Glass from the knees up: solid from outside, clear from within
    let hoop = |w: f32, y0: f32, y1: f32| both(&[[-w * 0.62, y1], [-w * 0.94, y1 - 0.17], [-w, y0 + (y1 - y0) * 0.45], [-w * 0.96, y0]]);
    let nose = [(0.64, hoop(0.99, 0.94, 1.74)), (1.10, hoop(0.94, 0.90, 1.66)), (1.42, hoop(0.80, 0.86, 1.46)), (1.58, hoop(0.52, 0.84, 1.18))];
    s.loft(&nose, |_| (GLASS, 0.0));
    s.cap(1.58, &nose[3].1, true, GLASS, 0.0);
    for x in [-1.0f32, 1.0] {
        let n = [x, 0.0, 0.0];
        s.0.add_pane(n, [x * 0.90, x * 0.90, 0.98, 1.60, -1.18, 0.62], GLASS, if x > 0.0 { -16.0 } else { 0.0 });
    }
    s.pair((0.86, 0.94), (0.96, 1.66), (0.56, 0.66), frame, 0.0);
    s.pair((0.86, 0.94), (0.96, 1.66), (-1.24, -1.14), frame, 0.0);
    s.block((-0.92, 0.92), (1.62, 1.76), (-1.24, 0.66), WHITE, 0.0);
    s.block((-0.70, 0.70), (1.76, 1.84), (-1.10, 0.50), paint, -1.0);
    // Below the glass: lamps, a bumper and the folded arm
    s.block((-0.80, 0.80), (0.42, 0.86), (1.10, 1.56), WHITE, 0.0);
    s.block((-0.98, 0.98), (0.40, 0.54), (1.56, 1.76), frame, 0.0);
    s.pair((0.44, 0.74), (0.58, 0.80), (1.54, 1.62), LAMP, 1.0);
    s.block((-0.62, 0.62), (1.84, 1.96), (0.36, 0.50), frame, 0.0);
    for i in 0..4 {
        let x = -0.54 + 0.29 * i as f32;
        s.block((x, x + 0.21), (1.855, 1.945), (0.49, 0.53), LAMP, 1.0);
    }
    s.block((-0.34, -0.22), (0.54, 0.66), (1.62, 2.18), STEEL, 0.0);
    s.block((-0.34, 0.30), (0.66, 0.76), (2.06, 2.18), STEEL, 0.0);
    s.block((0.20, 0.38), (0.44, 0.66), (2.03, 2.21), foil, 0.0);
    // Inside
    crate::cabin::dashboard(&mut s.0, 0.82, 0.38, 0.98, 0.50);
    for x in [-0.38, 0.38] {
        crate::cabin::bucket_seat(&mut s.0, x, 0.64, -0.10, [0.86, 0.46, 0.12]);
    }
    s.block((-0.09, 0.09), (0.48, 0.64), (-0.50, 0.40), frame, 0.0);
    // The lab: foil below, white above, a hatch, lockers and lamps at the back
    s.block((-0.94, 0.94), (0.48, 0.86), (-3.06, -1.24), foil, 0.0);
    let bay = |w: f32| both(&[[-w * 0.80, 1.72], [-w, 1.50], [-w, 1.04], [-w * 0.98, 0.86]]);
    let lab = [(-3.06, bay(0.86)), (-2.90, bay(0.96)), (-1.24, bay(0.96))];
    s.loft(&lab, |j| if j == 2 || j == 4 { (paint, -1.0) } else { (WHITE, 0.0) });
    s.cap(-3.06, &lab[0].1, false, WHITE, 0.0);
    s.cap(-1.24, &lab[2].1, true, WHITE, 0.0);
    s.block((-0.36, 0.36), (0.92, 1.56), (-3.10, -3.05), STEEL, 0.0);
    s.block((-0.18, 0.18), (1.22, 1.42), (-3.12, -3.09), GLASS, 0.0);
    s.pair((0.52, 0.78), (0.94, 1.08), (-3.12, -3.05), [1.0, 0.12, 0.08], 2.0);
    s.pair((0.955, 0.985), (1.10, 1.40), (-2.52, -2.02), GLASS, 0.0);
    // Solar panel on struts
    s.pair((0.60, 0.66), (1.70, 1.98), (-2.80, -2.74), STEEL, 0.0);
    s.pair((0.60, 0.66), (1.70, 1.86), (-1.60, -1.54), STEEL, 0.0);
    s.plate([[-1.18, -2.98], [1.18, -2.98], [1.18, -1.36], [-1.18, -1.36]], [1.94, 1.98], [0.05, 0.10, 0.28], 0.0);
    for i in 0..5 {
        let x = -1.18 + 0.59 * i as f32;
        s.block((x - 0.012, x + 0.012), (1.975, 1.99), (-2.98, -1.36), STEEL, 0.0);
    }
    s.block((-1.18, 1.18), (1.975, 1.99), (-2.19, -2.15), STEEL, 0.0);
    // A dish on its mast, turned ahead and up, and a whip aerial
    s.block((-0.80, -0.74), (1.76, 2.62), (-1.16, -1.10), STEEL, 0.0);
    let dish = [(-1.12, round(-0.77, 2.70, 0.05, 10)), (-0.98, round(-0.77, 2.70, 0.30, 10)), (-0.90, round(-0.77, 2.70, 0.40, 10))];
    s.loft(&dish, |_| (WHITE, 0.0));
    s.disc(-0.90, (-0.77, 2.70), 0.40, foil);
    s.block((-0.79, -0.75), (2.68, 2.72), (-0.92, -0.68), DARK, 0.0);
    s.block((0.80, 0.83), (1.76, 3.30), (-1.16, -1.13), DARK, 0.0);
    s.block((0.785, 0.845), (3.30, 3.36), (-1.175, -1.115), [1.0, 0.30, 0.10], 1.0);
    // Six wheels on rocking arms, under mudguards. The number behind the point says that they belong to the rover
    for x in [-1.0f32, 1.0] {
        for (z, k) in [(1.75f32, 0.25f32), (-1.72, 0.40), (-2.80, 0.25)] {
            let base = if z > 0.0 { 4.0 } else { 6.0 } + if x > 0.0 { 1.0 } else { 0.0 };
            s.0.add_round_wheel(1.30 * x, 0.50, z, 0.51, 0.36, 0.19, x, [0.80, 0.82, 0.85], -(base + k));
            let (a, b) = (1.12 * x, 1.50 * x);
            s.block((a.min(b), a.max(b)), (1.05, 1.10), (z - 0.42, z + 0.42), WHITE, 0.0);
            for e in [-1.0f32, 1.0] {
                s.0.push_quad_auto([[a, 1.10, z + 0.42 * e], [b, 1.10, z + 0.42 * e], [b, 0.90, z + 0.60 * e], [a, 0.90, z + 0.60 * e]], [0.0, 0.67, 0.74 * e], WHITE, 0.0);
            }
            let (a, b) = (0.90 * x, 1.14 * x);
            s.block((a.min(b), a.max(b)), (0.44, 0.56), (z - 0.07, z + 0.07), STEEL, 0.0);
            s.block((1.00 * x - 0.05, 1.00 * x + 0.05), (0.50, 1.08), (z - 0.05, z + 0.05), foil, 0.0);
        }
        s.block((0.99 * x - 0.05, 0.99 * x + 0.05), (0.56, 0.68), (-2.86, -1.66), frame, 0.0);
    }
    s.done()
}

/// A motor cruiser 16.5 m long. The origin is on the water line.
pub fn build_ship() -> (Vec<f32>, Vec<u16>) {
    let mut s = Shape::new();
    let teak = [0.56, 0.38, 0.22];
    let ring = |w: f32, deck: f32, chine: (f32, f32), keel: (f32, f32)| {
        let band = 0.30 * (deck - chine.1);
        both(&[[-w, deck], [-w + (w - chine.0) * 0.3, deck - band], [-chine.0, chine.1], [-keel.0, keel.1]])
    };
    let hull = [
        (-7.0, ring(2.10, 1.10, (1.95, 0.16), (0.60, -0.55))),
        (-2.0, ring(2.30, 1.10, (2.10, 0.10), (0.40, -0.85))),
        (2.6, ring(2.20, 1.10, (1.85, 0.14), (0.28, -0.85))),
        (5.2, ring(1.62, 1.12, (1.15, 0.28), (0.16, -0.62))),
        (7.0, ring(0.86, 1.20, (0.50, 0.50), (0.09, -0.22))),
        (8.5, ring(0.13, 1.34, (0.09, 0.90), (0.05, 0.42))),
    ];
    s.loft(&hull, |j| match j {
        0 | 6 => (TINT, -1.0),
        1 | 5 => (WHITE, 0.0),
        7 => (teak, 0.0),
        _ => ([0.42, 0.10, 0.09], 0.0),
    });
    s.cap(-7.0, &hull[0].1, false, WHITE, 0.0);
    s.cap(8.5, &hull[5].1, true, WHITE, 0.0);
    // Rubbing strake and planks
    for i in 0..7 {
        let x = -1.5 + i as f32 * 0.5;
        s.block((x - 0.012, x + 0.012), (1.10, 1.108), (-6.9, -1.75), [0.34, 0.22, 0.13], 0.0);
    }
    // Wheelhouse with a raked front
    s.pair((1.30, 1.45), (1.10, 1.95), (-1.68, 3.30), WHITE, 0.0);
    s.block((-1.45, 1.45), (1.10, 1.95), (3.10, 3.40), WHITE, 0.0);
    s.block((-1.44, -0.50), (1.10, 2.85), (-1.70, -1.58), WHITE, 0.0);
    s.block((0.50, 1.44), (1.10, 2.85), (-1.70, -1.58), WHITE, 0.0);
    s.block((-0.50, 0.50), (2.70, 2.85), (-1.70, -1.58), WHITE, 0.0);
    s.block((-0.50, 0.50), (1.10, 2.70), (-1.60, -1.56), [0.03, 0.035, 0.04], 0.0);
    s.block((-0.47, 0.47), (1.12, 2.68), (-1.77, -1.71), [0.70, 0.73, 0.76], -18.0);
    s.block((-0.28, 0.28), (1.95, 2.50), (-1.785, -1.765), GLASS, -18.0);
    for x in [-1.42f32, 1.42] {
        s.face([[x, 1.95, -1.60], [x, 1.95, 3.30], [x * 0.94, 2.85, 2.55], [x * 0.94, 2.85, -1.60]], [0.0, 2.2, 1.0], GLASS, 0.0);
        for z in [-0.35f32, 0.95] {
            s.block((x - 0.02, x + 0.02), (1.95, 2.85), (z - 0.05, z + 0.05), WHITE, 0.0);
        }
    }
    s.face([[-1.42, 1.95, 3.32], [1.42, 1.95, 3.32], [1.33, 2.85, 2.55], [-1.33, 2.85, 2.55]], [0.0, 2.2, 1.0], GLASS, 0.0);
    s.block((-1.60, 1.60), (2.85, 3.00), (-2.35, 2.95), WHITE, 0.0);
    s.block((-1.62, 1.62), (2.88, 2.97), (-2.37, 2.97), TINT, -1.0);
    s.block((-1.30, 1.30), (3.00, 3.07), (-1.5, 2.3), WHITE, 0.0);
    // Arch with radar, lights and aerials
    s.pair((1.12, 1.26), (3.00, 4.05), (-1.65, -1.25), WHITE, 0.0);
    s.block((-1.26, 1.26), (4.00, 4.14), (-1.70, -1.20), WHITE, 0.0);
    s.block((-0.62, 0.62), (4.24, 4.36), (-1.52, -1.38), STEEL, 0.0);
    s.block((-0.10, 0.10), (4.12, 4.26), (-1.55, -1.35), DARK, 0.0);
    s.pair((0.92, 0.95), (4.14, 6.3), (-1.60, -1.57), STEEL, 0.0);
    s.block((-0.05, 0.05), (4.14, 4.95), (-1.68, -1.60), STEEL, 0.0);
    s.block((-0.07, 0.07), (4.95, 5.07), (-1.71, -1.57), LAMP, 1.0);
    s.block((-1.64, -1.56), (2.70, 2.84), (1.6, 1.9), [1.0, 0.10, 0.08], 1.0);
    s.block((1.56, 1.64), (2.70, 2.84), (1.6, 1.9), [0.10, 1.0, 0.35], 1.0);
    s.block((-0.16, 0.16), (3.07, 3.32), (2.0, 2.3), DARK, 0.0);
    s.block((-0.13, 0.13), (3.10, 3.29), (2.29, 2.34), LAMP, 1.0);
    // Rail around the bow and the stern, with gates for getting on
    for (x, z) in [(2.10f32, 0.4f32), (2.06, 1.8), (1.98, 3.2), (1.72, 4.6), (1.28, 5.9), (0.78, 7.0)] {
        s.pair((x - 0.02, x + 0.02), (1.10, 1.78), (z - 0.02, z + 0.02), STEEL, 0.0);
    }
    for (a, b) in [([2.10f32, 0.4f32], [1.98f32, 3.2f32]), ([1.98, 3.2], [1.28, 5.9]), ([1.28, 5.9], [0.30, 7.9])] {
        for m in [-1.0f32, 1.0] {
            s.plate([[m * a[0], a[1]], [m * b[0], b[1]], [m * (b[0] - 0.05), b[1]], [m * (a[0] - 0.05), a[1]]], [1.76, 1.81], STEEL, 0.0);
        }
    }
    for z in [-6.8f32, -5.4] {
        s.pair((2.00, 2.04), (1.10, 1.80), (z - 0.02, z + 0.02), STEEL, 0.0);
    }
    s.pair((2.00, 2.05), (1.76, 1.81), (-6.8, -5.4), STEEL, 0.0);
    // Bench, life rings, anchor locker, bathing platform and the jets below it
    s.block((-1.25, 1.25), (1.10, 1.52), (-6.75, -6.15), [0.86, 0.84, 0.78], 0.0);
    s.block((-1.25, 1.25), (1.52, 2.00), (-6.86, -6.70), [0.86, 0.84, 0.78], 0.0);
    s.pair((1.46, 1.52), (1.35, 1.85), (-1.30, -0.80), [0.95, 0.35, 0.08], 0.0);
    s.block((-0.35, 0.35), (1.12, 1.34), (5.6, 6.3), WHITE, 0.0);
    s.block((-0.05, 0.05), (1.20, 1.44), (7.3, 8.9), STEEL, 0.0);
    s.block((-1.85, 1.85), (0.40, 0.50), (-8.3, -7.0), teak, 0.0);
    s.pair((0.55, 1.15), (-0.45, 0.10), (-7.6, -7.0), DARK, 0.0);
    s.pair((1.45, 1.85), (0.62, 0.80), (-7.05, -6.98), [1.0, 0.12, 0.08], 2.0);
    s.done()
}

/// A small submarine, 17 m long. The origin is in the middle of the pressure hull.
pub fn build_sub() -> (Vec<f32>, Vec<u16>) {
    let mut s = Shape::new();
    const N: usize = 14;
    let body: Vec<(f32, Ring)> = [(-8.2, 0.30), (-7.2, 0.72), (-5.6, 1.22), (-3.4, 1.58), (-1.0, 1.70), (4.4, 1.70), (5.9, 1.56)].map(|(z, r)| (z, round(0.0, 0.0, r, N))).to_vec();
    s.loft(&body, |j| if (4..=9).contains(&j) { ([0.17, 0.19, 0.22], 0.0) } else { (TINT, -1.0) });
    s.cap(-8.2, &body[0].1, false, DARK, 0.0);
    // The bow is a dome of glass in a steel frame
    s.loft(&[(5.85, round(0.0, 0.0, 1.60, N)), (6.10, round(0.0, 0.0, 1.60, N))], |_| (STEEL, 0.0));
    let dome: Vec<(f32, Ring)> = [(6.10, 1.50), (7.0, 1.32), (7.75, 0.96), (8.20, 0.50), (8.36, 0.14)].map(|(z, r)| (z, round(0.0, 0.0, r, N))).to_vec();
    s.loft(&dome, |_| ([0.20, 0.42, 0.52], 0.0));
    s.cap(8.36, &dome[4].1, true, [0.20, 0.42, 0.52], 0.0);
    s.cap(6.10, &round(0.0, 0.0, 1.60, N), true, STEEL, 0.0);
    // Walkway, tower and hatch
    s.block((-0.62, 0.62), (1.55, 1.72), (-5.2, 5.4), [0.22, 0.24, 0.27], 0.0);
    let tower = |w: f32, y0: f32, y1: f32| both(&[[-w, y1], [-w * 1.12, y0]]);
    let sail = [(-1.25, tower(0.14, 1.6, 3.15)), (-0.60, tower(0.50, 1.6, 3.38)), (1.70, tower(0.58, 1.6, 3.40)), (2.65, tower(0.16, 1.6, 3.10))];
    s.loft(&sail, |j| if j == 3 { ([0.22, 0.24, 0.27], 0.0) } else { (TINT, -1.0) });
    s.cap(-1.25, &sail[0].1, false, TINT, -1.0);
    s.cap(2.65, &sail[3].1, true, TINT, -1.0);
    s.block((-0.36, 0.36), (3.405, 3.415), (0.25, 1.15), [0.03, 0.03, 0.04], 0.0);
    s.block((-0.40, 0.40), (3.42, 3.52), (0.20, 1.25), STEEL, -19.0);
    s.pair((0.42, 0.46), (3.40, 4.05), (-0.45, -0.41), STEEL, 0.0);
    s.pair((0.42, 0.46), (3.40, 4.05), (1.45, 1.49), STEEL, 0.0);
    s.pair((0.42, 0.46), (4.01, 4.05), (-0.45, 1.49), STEEL, 0.0);
    s.block((-0.05, 0.05), (3.35, 5.0), (1.85, 1.95), STEEL, 0.0);
    s.block((-0.09, 0.09), (4.85, 5.02), (1.80, 2.08), DARK, 0.0);
    s.block((-0.06, 0.06), (3.30, 3.44), (2.05, 2.20), LAMP, 1.0);
    // Rungs from the walkway to the hatch
    for i in 0..5 {
        s.block((-0.24, 0.24), (1.90 + i as f32 * 0.32, 1.95 + i as f32 * 0.32), (-1.36, -1.30), STEEL, 0.0);
    }
    // Planes and rudders
    s.pair((1.50, 2.75), (-0.10, 0.06), (3.4, 4.5), [0.22, 0.24, 0.27], 0.0);
    for m in [-1.0f32, 1.0] {
        s.plate([[m * 0.60, -5.9], [m * 2.45, -6.9], [m * 2.45, -7.7], [m * 0.55, -7.4]], [-0.08, 0.08], TINT, -1.0);
        s.fin([[m * 0.60, -5.9], [m * 2.20, -6.9], [m * 2.20, -7.7], [m * 0.55, -7.4]], [-0.08, 0.08], TINT, -1.0);
    }
    // Ducted propeller
    let (duct, bore) = (round(0.0, 0.0, 1.05, N), round(0.0, 0.0, 0.94, N));
    s.loft(&[(-8.95, duct.clone()), (-8.15, duct)], |_| (DARK, 0.0));
    for j in 0..N {
        let (a, b) = (bore[j], bore[(j + 1) % N]);
        // Seen from inside
        s.face([[a[0], a[1], -8.95], [b[0], b[1], -8.95], [b[0], b[1], -8.15], [a[0], a[1], -8.15]], [a[0] * 2.0, a[1] * 2.0, -8.55], STEEL, 0.0);
    }
    s.block((-0.16, 0.16), (-0.16, 0.16), (-8.85, -8.2), STEEL, -13.0);
    for k in 0..5 {
        let a = k as f32 * std::f32::consts::TAU / 5.0;
        let (si, co) = a.sin_cos();
        let at = |r: f32, side: f32, z: f32| [si * r + co * side, co * r - si * side, z];
        let blade = [at(0.12, -0.10, -8.45), at(0.90, -0.22, -8.35), at(0.90, 0.22, -8.68), at(0.12, 0.10, -8.58)];
        s.face(blade, [0.0, 0.0, -20.0], [0.80, 0.62, 0.26], -13.0);
        s.face(blade, [0.0, 0.0, 20.0], [0.80, 0.62, 0.26], -13.0);
    }
    // Headlights, portholes, skids
    s.pair((1.05, 1.45), (-1.35, -0.95), (5.6, 6.35), DARK, 0.0);
    s.pair((1.10, 1.40), (-1.30, -1.00), (6.34, 6.40), LAMP, 1.0);
    for z in [-2.4f32, -0.6, 1.2, 3.0] {
        s.pair((1.60, 1.70), (0.24, 0.62), (z - 0.19, z + 0.19), STEEL, 0.0);
        s.pair((1.68, 1.72), (0.30, 0.56), (z - 0.13, z + 0.13), [0.62, 0.50, 0.28], 1.0);
    }
    s.pair((0.75, 0.95), (-2.05, -1.85), (-3.4, 4.0), DARK, 0.0);
    for z in [-2.6f32, 3.0] {
        s.pair((0.78, 0.92), (-1.90, -1.30), (z - 0.1, z + 0.1), DARK, 0.0);
    }
    s.done()
}

/// Passenger ship, 28 m long, two engines on short wings. The origin is 2.37 m above the feet of its legs; ramp and legs
/// move like those of the small spaceship.
pub fn build_liner() -> (Vec<f32>, Vec<u16>) {
    let mut s = Shape::new();
    let grey = [0.34, 0.37, 0.42];
    let ring = |w: f32, t: f32, b: f32| {
        let m = b + (t - b) * 0.42;
        both(&[[-w * 0.52, t], [-w * 0.90, m + (t - m) * 0.55], [-w, m], [-w * 0.62, b]])
    };
    let hull = [
        (-11.6, ring(1.30, 2.70, 1.50)), (-8.4, ring(2.30, 3.35, 0.75)), (-6.3, ring(2.80, 3.55, 0.10)), (-5.2, ring(2.95, 3.62, -0.60)),
        (0.0, ring(3.05, 3.70, -0.62)), (8.0, ring(2.95, 3.50, -0.62)), (12.0, ring(2.25, 2.55, -0.50)), (14.8, ring(1.20, 1.35, -0.20)), (16.2, ring(0.35, 0.55, 0.10)),
    ];
    s.loft(&hull, |j| match j {
        2 | 4 => (WHITE, 0.0),
        3 => (grey, 0.0),
        1 | 5 => (TINT, -1.0),
        _ => (WHITE, 0.0),
    });
    s.cap(-11.6, &hull[0].1, false, DARK, 0.0);
    s.cap(16.2, &hull[8].1, true, WHITE, 0.0);
    // Two decks of windows, the upper one with fewer
    for i in 0..15 {
        let z = -5.4 + 0.98 * i as f32;
        s.pair((2.50, 2.97), (1.42, 1.86), (z, z + 0.52), [0.72, 0.60, 0.42], 1.0);
    }
    s.pair((2.60, 3.075), (1.02, 1.12), (-5.0, 9.2), [0.30, 0.72, 1.0], 1.0);
    // Bridge
    let roof = |w: f32, y: f32, h: f32| both(&[[-w * 0.6, y + h], [-w, y]]);
    s.loft(&[(8.8, roof(1.5, 3.2, 0.10)), (10.4, roof(1.7, 2.75, 0.75)), (12.0, roof(1.5, 2.25, 0.62)), (13.9, roof(0.9, 1.55, 0.15))], |_| ([0.06, 0.12, 0.18], 0.0));
    // Roof: spine, antennas, fin
    s.block((-0.7, 0.7), (3.55, 4.05), (-7.4, 6.4), WHITE, 0.0);
    for i in 0..6 {
        let z = -6.6 + 2.1 * i as f32;
        s.block((-0.5, 0.5), (4.05, 4.12), (z, z + 1.2), DARK, 0.0);
    }
    s.fin([[3.6, -5.6], [7.6, -10.4], [7.6, -12.2], [2.8, -11.2]], [-0.12, 0.12], TINT, -1.0);
    s.block((-0.14, 0.14), (7.55, 7.75), (-12.2, -10.6), [1.0, 0.20, 0.12], 1.0);
    for m in [-1.0f32, 1.0] {
        s.plate([[m * 2.5, 2.6], [m * 5.0, -1.6], [m * 5.0, -7.6], [m * 2.2, -8.4]], [1.45, 1.85], WHITE, 0.0);
        s.plate([[m * 2.5, 3.2], [m * 5.0, -1.0], [m * 5.0, -1.6], [m * 2.5, 2.6]], [1.5, 1.8], TINT, -1.0);
        let cx = m * 5.6;
        let shell = [(-9.4, 1.05), (-8.0, 1.38), (-2.2, 1.45), (-0.6, 1.15)].map(|(z, r)| (z, round(cx, 1.65, r, 14)));
        s.loft(&shell, |j| if j == 6 || j == 7 { (grey, 0.0) } else { (WHITE, 0.0) });
        s.loft(&[(-4.4, round(cx, 1.65, 1.50, 14)), (-3.4, round(cx, 1.65, 1.50, 14))], |_| (TINT, -1.0));
        s.cap(-0.6, &shell[3].1, true, DARK, 0.0);
        s.cap(-9.4, &shell[0].1, false, DARK, 0.0);
        s.block((cx - 0.68, cx + 0.68), (0.97, 2.33), (-9.47, -9.4), [0.30, 0.72, 1.0], 3.0);
        s.block((cx - 0.40, cx + 0.40), (0.10, 0.18), (-5.6, -4.8), [0.30, 0.72, 1.0], 3.0);
        let c = if m < 0.0 { [1.0, 0.12, 0.08] } else { [0.10, 1.0, 0.35] };
        s.block((cx + m * 1.40 - 0.07, cx + m * 1.40 + 0.07), (1.55, 1.78), (-3.0, -2.4), c, 1.0);
    }
    s.pair((0.42, 0.86), (-0.02, 0.22), (14.6, 15.0), LAMP, 1.0);
    // Way in behind the ramp
    s.face([[-0.95, -0.63, -1.80], [0.95, -0.63, -1.80], [0.95, -0.61, -5.18], [-0.95, -0.61, -5.18]], [0.0, 5.0, -3.0], [0.80, 0.70, 0.52], 1.0);
    s.plate([[-0.92, -1.80], [0.92, -1.80], [0.92, -5.15], [-0.92, -5.15]], [-0.72, -0.65], grey, -15.0);
    for i in 0..9 {
        let z = -2.1 - i as f32 * 0.35;
        s.block((-0.80, 0.80), (-0.65, -0.625), (z - 0.05, z), [0.85, 0.62, 0.12], -15.0);
    }
    for (x, z) in [(0.0f32, 10.6f32), (-1.7, 0.6), (1.7, 0.6)] {
        s.block((x - 0.13, x + 0.13), (-2.20, -0.40), (z - 0.13, z + 0.13), STEEL, -14.0);
        s.block((x - 0.24, x + 0.24), (-1.30, -0.40), (z - 0.24, z + 0.24), grey, -14.0);
        s.block((x - 0.50, x + 0.50), (-2.37, -2.20), (z - 0.62, z + 0.62), DARK, -14.0);
    }
    s.done()
}

/// A spaceship for a small crew, 14 m long: a flat hull between two ring drives. The origin is in the middle of it.
pub fn build_spaceship() -> (Vec<f32>, Vec<u16>) {
    let mut s = Shape::new();
    let grey = [0.30, 0.33, 0.38];
    let ring = |w: f32, t: f32, b: f32| {
        let m = b + (t - b) * 0.42;
        both(&[[-w * 0.52, t], [-w * 0.90, m + (t - m) * 0.55], [-w, m], [-w * 0.62, b]])
    };
    let hull = [
        (-5.6, ring(1.35, 0.95, -0.10)),
        (-4.8, ring(1.75, 1.20, -0.22)),
        (-1.8, ring(2.08, 1.42, -0.60)),
        (2.4, ring(1.95, 1.25, -0.60)),
        (4.8, ring(1.40, 0.82, -0.46)),
        (6.4, ring(0.80, 0.46, -0.28)),
        (7.4, ring(0.26, 0.16, -0.10)),
    ];
    s.loft(&hull, |j| match j {
        2 | 4 => (grey, 0.0),
        3 => (DARK, 0.0),
        1 | 5 => (TINT, -1.0),
        _ => (WHITE, 0.0),
    });
    s.cap(-5.6, &hull[0].1, false, DARK, 0.0);
    s.cap(7.4, &hull[6].1, true, WHITE, 0.0);
    // Canopy
    let roof = |w: f32, y: f32, h: f32| both(&[[-w * 0.5, y + h], [-w, y]]);
    let glass = [(1.0, roof(0.78, 1.28, 0.10)), (2.0, roof(1.00, 1.18, 0.62)), (3.4, roof(0.95, 0.98, 0.62)), (5.4, roof(0.48, 0.60, 0.12))];
    s.loft(&glass, |_| ([0.07, 0.14, 0.20], 0.0));
    for z in [2.0f32, 3.4] {
        let (w, y) = if z < 3.0 { (1.02, 1.18) } else { (0.97, 0.98) };
        s.loft(&[(z - 0.05, roof(w, y, 0.645)), (z + 0.05, roof(w, y, 0.645))], |_| (WHITE, 0.0));
    }
    // Spine with vents and a fin
    s.block((-0.42, 0.42), (1.18, 1.56), (-4.4, 0.9), WHITE, 0.0);
    for i in 0..5 {
        s.block((-0.30, 0.30), (1.56, 1.60), (-3.9 + i as f32 * 0.9, -3.4 + i as f32 * 0.9), DARK, 0.0);
    }
    s.fin([[1.45, -2.6], [2.95, -4.7], [2.95, -5.7], [1.05, -5.2]], [-0.07, 0.07], TINT, -1.0);
    s.block((-0.09, 0.09), (2.90, 3.02), (-5.7, -4.8), [1.0, 0.20, 0.12], 1.0);
    // Wings to the drives, and their rings
    for m in [-1.0f32, 1.0] {
        s.plate([[m * 1.7, 1.2], [m * 3.3, -0.4], [m * 3.3, -3.6], [m * 1.6, -4.6]], [0.02, 0.24], WHITE, 0.0);
        s.plate([[m * 1.7, 1.55], [m * 3.3, -0.1], [m * 3.3, -0.4], [m * 1.7, 1.2]], [0.04, 0.22], TINT, -1.0);
        let cx = m * 4.15;
        let shell = [(-5.0, 0.86), (-4.2, 1.06), (0.2, 1.10), (1.2, 0.92)].map(|(z, r)| (z, round(cx, 0.12, r, 12)));
        s.loft(&shell, |j| if j == 5 || j == 6 { (grey, 0.0) } else { (WHITE, 0.0) });
        s.loft(&[(-1.5, round(cx, 0.12, 1.16, 12)), (-0.9, round(cx, 0.12, 1.16, 12))], |_| (TINT, -1.0));
        for z in [-1.5f32, -0.9] {
            s.cap(z, &round(0.0, 0.12, 1.16, 12).iter().map(|p| [p[0] + cx, p[1]]).collect(), z > -1.0, TINT, -1.0);
        }
        s.cap(1.2, &shell[3].1, true, DARK, 0.0);
        s.cap(-5.0, &shell[0].1, false, DARK, 0.0);
        s.block((cx - 0.10, cx + 0.10), (0.02, 0.22), (1.2, 1.75), STEEL, 0.0);
        s.block((cx - 0.55, cx + 0.55), (-0.43, 0.67), (-5.06, -5.0), [0.30, 0.72, 1.0], 3.0);
        s.block((cx - 0.75, cx + 0.75), (0.06, 0.18), (1.2, 1.26), [0.30, 0.72, 1.0], 1.0);
        // Hover jets under them
        s.block((cx - 0.30, cx + 0.30), (-1.02, -0.96), (-2.6, -1.9), [0.30, 0.72, 1.0], 3.0);
        let c = if m < 0.0 { [1.0, 0.12, 0.08] } else { [0.10, 1.0, 0.35] };
        s.block((cx + m * 1.04 - 0.05, cx + m * 1.04 + 0.05), (0.06, 0.20), (-0.4, 0.0), c, 1.0);
    }
    s.pair((0.35, 0.95), (0.30, 0.70), (-5.68, -5.6), [0.30, 0.72, 1.0], 3.0);
    s.pair((0.34, 0.62), (-0.14, 0.02), (6.3, 6.62), LAMP, 1.0);
    // Way in: a lit opening in the belly behind the ramp
    s.face([[-0.75, -0.615, -1.85], [0.75, -0.615, -1.85], [0.75, -0.235, -4.85], [-0.75, -0.235, -4.85]], [0.0, 5.0, -3.0], [0.55, 0.62, 0.70], 0.0);
    s.plate([[-0.72, -1.80], [0.72, -1.80], [0.72, -5.15], [-0.72, -5.15]], [-0.70, -0.63], grey, -15.0);
    for i in 0..9 {
        let z = -2.1 - i as f32 * 0.35;
        s.block((-0.60, 0.60), (-0.63, -0.605), (z - 0.05, z), [0.85, 0.62, 0.12], -15.0);
    }
    // Three legs
    for (x, z) in [(0.0f32, 4.0f32), (-1.55, -1.1), (1.55, -1.1)] {
        s.block((x - 0.09, x + 0.09), (-2.25, -0.40), (z - 0.09, z + 0.09), STEEL, -14.0);
        s.block((x - 0.15, x + 0.15), (-1.35, -0.40), (z - 0.15, z + 0.15), grey, -14.0);
        s.block((x - 0.34, x + 0.34), (-2.40, -2.25), (z - 0.42, z + 0.42), DARK, -14.0);
    }
    s.done()
}
