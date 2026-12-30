//! Bodies, faces, hair and clothes of people. As in `person`, one mesh holds everything anybody may wear and a packed
//! code picks from it; `FIGURE_GLSL` in the web crate bends the joints and paints the surfaces.

use crate::skin::*;

/// Position, normal, `(light, when shown, material, limb)`, shift for women and joint, shift for the stout and a spare.
pub const FIGURE_FLOATS: usize = 18;

const TRUNK: f32 = 0.0;
const ARM: f32 = 1.0; // and 2 on the right
const LEG: f32 = 3.0; // and 4
const SKIRT: f32 = 5.0;
const HEAD: f32 = 6.0;

const SKIN: f32 = 0.0;
const HAIR: f32 = 1.0;
const TOP: f32 = 2.0;
const BOTTOM: f32 = 3.0;
const SHOE: f32 = 4.0;
const ACCENT: f32 = 5.0;
// 6 is the visor, painted on the helmet
const FACE: f32 = 7.0;
const SUIT: f32 = 8.0;

const ALWAYS: f32 = 0.0;
const fn when(feature: u32, mask: u32) -> f32 { (feature * 32 + mask) as f32 }
const F_HAIR: u32 = 1;
const F_LEGS: u32 = 2;
const F_HAT: u32 = 3;
const F_BAG: u32 = 4;
const F_SUIT: u32 = 5;
const F_SLEEVE: u32 = 6;

/// Proportions 0: a man, 1: a woman, 2: a stout man.
const SHAPES: usize = 3;

const SKULL: P = [0.0, 1.635, -0.004];

fn shoulder(k: usize) -> P { [[0.168, 0.150, 0.180][k], 1.388, -0.014] }
fn elbow(k: usize) -> P { [[0.222, 0.198, 0.250][k], 1.125, -0.024] }
fn wrist(k: usize) -> P { [[0.250, 0.224, 0.285][k], 0.878, 0.018] }
fn hip(k: usize) -> P { [[0.090, 0.092, 0.098][k], 0.915, 0.0] }
fn knee(k: usize) -> P { [[0.090, 0.084, 0.100][k], 0.500, 0.012] }
fn ankle(k: usize) -> P { [[0.084, 0.076, 0.092][k], 0.085, -0.024] }

/// Half width, half depth and how far ahead the middle is, by height.
fn trunk_at(y: f32, k: usize) -> [f32; 3] {
    match k {
        0 => table(&[(0.78, [0.150, 0.100, -0.012]), (0.90, [0.168, 0.112, -0.012]), (1.00, [0.158, 0.106, -0.004]), (1.10, [0.146, 0.100, 0.002]), (1.20, [0.153, 0.106, 0.004]), (1.30, [0.166, 0.117, 0.000]), (1.38, [0.166, 0.110, -0.010]), (1.43, [0.128, 0.088, -0.020]), (1.47, [0.080, 0.070, -0.022]), (1.52, [0.056, 0.060, -0.016])], y),
        1 => table(&[(0.78, [0.156, 0.104, -0.014]), (0.90, [0.176, 0.116, -0.016]), (1.00, [0.154, 0.102, -0.006]), (1.10, [0.124, 0.086, 0.002]), (1.20, [0.132, 0.092, 0.002]), (1.30, [0.146, 0.100, -0.004]), (1.38, [0.146, 0.094, -0.012]), (1.43, [0.112, 0.076, -0.020]), (1.47, [0.066, 0.058, -0.020]), (1.52, [0.045, 0.050, -0.014])], y),
        _ => table(&[(0.78, [0.170, 0.124, -0.004]), (0.90, [0.196, 0.146, 0.004]), (1.00, [0.202, 0.160, 0.026]), (1.10, [0.200, 0.160, 0.030]), (1.20, [0.194, 0.148, 0.020]), (1.30, [0.188, 0.138, 0.006]), (1.38, [0.180, 0.122, -0.008]), (1.43, [0.140, 0.098, -0.018]), (1.47, [0.092, 0.080, -0.020]), (1.52, [0.066, 0.070, -0.014])], y),
    }
}

fn oval(p: P, [a, b, z]: [f32; 3], bend: f32) -> f32 {
    let q = ((p[0].abs() / a).powf(bend) + ((p[2] - z).abs() / b).powf(bend)).powf(1.0 / bend);
    (q - 1.0) * a.min(b)
}

fn trunk(p: P, k: usize) -> f32 {
    let mut d = oval(p, trunk_at(p[1], k), 2.35);
    let side = [p[0].abs(), p[1], p[2]];
    if k == 1 {
        d = join(d, egg(side, [0.066, 1.262, 0.082], [0.058, 0.060, 0.046]), 0.035);
    } else {
        d = join(d, egg(side, [0.072, 1.300, 0.070], [0.080, 0.056, 0.045]), 0.05);
    }
    d = join(d, egg(side, [0.074, 0.880, -0.062], [0.084, 0.088, 0.072]), 0.05);
    meet(d, (p[1] - 1.56).max(0.74 - p[1]), 0.02)
}

fn thin(k: usize) -> f32 { [1.0, 0.86, 1.20][k] }

/// Arm on the right down to the wrist.
fn arm(p: P, k: usize) -> f32 {
    let (s, e, w, t) = (shoulder(k), elbow(k), wrist(k), thin(k));
    let mut d = join(rod(p, s, e, 0.044 * t, 0.038 * t), rod(p, e, w, 0.039 * t, 0.0255 * t), 0.02);
    d = join(d, egg(p, add(mix3(s, e, 0.20), [0.004, 0.0, 0.0]), [0.047 * t, 0.080, 0.053 * t]), 0.03);
    d = join(d, egg(p, add(mix3(s, e, 0.56), [0.0, 0.0, 0.010]), [0.040 * t, 0.070, 0.044 * t]), 0.03);
    join(d, egg(p, add(mix3(e, w, 0.26), [0.004, 0.0, 0.0]), [0.041 * t, 0.072, 0.040 * t]), 0.03)
}

fn leg(p: P, k: usize) -> f32 {
    let (h, n, a, t) = (hip(k), knee(k), ankle(k), thin(k).sqrt());
    let mut d = join(rod(p, h, n, 0.082 * t, 0.053 * t), rod(p, n, a, 0.052 * t, 0.035 * t), 0.03);
    d = join(d, egg(p, add(mix3(n, a, 0.32), [0.0, 0.0, -0.022]), [0.047 * t, 0.105, 0.046 * t]), 0.03);
    join(d, egg(p, add(n, [0.0, 0.005, 0.022]), [0.036 * t, 0.045, 0.034 * t]), 0.03)
}

fn hand(p: P, k: usize) -> f32 {
    let w = wrist(k);
    let q = sub(p, w);
    let s = [1.0, 0.90, 1.08][k];
    let q = mul(q, 1.0 / s);
    let mut d = join(rod(q, [0.0, 0.02, 0.0], [0.004, -0.030, 0.004], 0.024, 0.024), egg(q, [0.005, -0.058, 0.010], [0.0165, 0.050, 0.038]), 0.02);
    for (i, reach) in [0.075f32, 0.084, 0.078, 0.062].iter().enumerate() {
        let z = 0.036 - 0.0175 * i as f32;
        let root = [0.006, -0.092 + 0.003 * i as f32, z];
        let mid = add(root, [-0.004, -reach * 0.52, 0.001]);
        d = join(d, rod(q, root, mid, 0.0092, 0.0082), 0.004);
        d = join(d, rod(q, mid, add(mid, [-0.018, -reach * 0.44, 0.000]), 0.0082, 0.0066), 0.004);
    }
    d = join(d, rod(q, [-0.002, -0.036, 0.030], [-0.012, -0.076, 0.056], 0.0130, 0.0098), 0.010);
    join(d, rod(q, [-0.012, -0.076, 0.056], [-0.017, -0.105, 0.062], 0.0098, 0.0076), 0.004) * s
}

fn shoe(p: P, k: usize) -> f32 {
    let a = ankle(k);
    let q = sub(p, [a[0], 0.0, a[2]]);
    let s = [1.0, 0.90, 1.0][k];
    let q = [q[0] / s, q[1], q[2] / s];
    // Toes point a little outwards
    let x = q[0] - q[2] * 0.10;
    let q = [x, q[1], q[2]];
    let mut d = rod(q, [0.0, 0.046, -0.030], [0.004, 0.040, 0.128], 0.043, 0.040);
    d = join(d, egg(q, [-0.002, 0.030, 0.150], [0.045, 0.032, 0.062]), 0.03);
    d = join(d, rod(q, [0.0, 0.055, -0.012], [0.0, 0.130, -0.004], 0.042, 0.043), 0.05);
    d = join(d, rod(q, [0.0, 0.075, 0.030], [0.004, 0.040, 0.120], 0.034, 0.028), 0.04);
    // The sole stands out
    let sole = meet(rod([q[0], 0.0, q[2]], [0.0, 0.0, -0.032], [0.005, 0.0, 0.160], 0.045, 0.048), (q[1] - 0.012).abs() - 0.012, 0.006);
    meet(join(d, sole, 0.006), -q[1], 0.006)
}

fn head(p: P, k: usize) -> f32 {
    let s = [p[0].abs(), p[1], p[2]];
    let w = k == 1;
    let mut d = egg(p, [0.0, 1.662, -0.014], [0.0755, 0.083, 0.0955]);
    // Face down to the chin
    d = join(d, egg(p, [0.0, 1.605, 0.022], [if w { 0.054 } else { 0.058 }, 0.080, 0.064]), 0.04);
    d = join(d, rod(s, [0.052, 1.585, -0.002], [0.018, 1.535, 0.062], 0.012, 0.014), if w { 0.045 } else { 0.035 });
    d = join(d, egg(p, [0.0, 1.533, 0.070], [0.020, 0.014, 0.016]), 0.03);
    d = join(d, egg(s, [0.041, 1.612, 0.058], [0.020, 0.016, 0.020]), 0.03);
    // Brow, then the hollows of the eyes with the lids over the eyeballs
    d = join(d, rod(s, [0.006, 1.664, 0.084], [0.042, 1.667, 0.066], if w { 0.0065 } else { 0.0095 }, 0.007), 0.022);
    d = meet(d, -egg(s, [0.0325, 1.6455, 0.100], [0.0185, 0.0115, 0.0200]), 0.012);
    d = join(d, egg(s, [0.0325, 1.6450, 0.0725], [0.0135, 0.0118, 0.0130]), 0.004);
    // Nose
    d = join(d, rod(p, [0.0, 1.656, 0.0835], [0.0, 1.612, 0.1035], 0.0068, 0.0092), 0.014);
    d = join(d, egg(p, [0.0, 1.607, 0.1040], [0.0098, 0.0085, 0.0110]), 0.008);
    d = join(d, egg(s, [0.0115, 1.6045, 0.0930], [0.0068, 0.0068, 0.0110]), 0.006);
    // Mouth
    d = join(d, egg(p, [0.0, 1.5745, 0.0795], [0.030, 0.016, 0.016]), 0.02);
    d = join(d, egg(s, [0.006, 1.5790, 0.0935], [0.0170, 0.0040, 0.0060]), 0.005);
    d = join(d, egg(p, [0.0, 1.5695, 0.0930], [0.0185, 0.0052, 0.0068]), 0.005);
    d = meet(d, -rod(s, [0.0, 1.5745, 0.1015], [0.022, 1.5740, 0.0930], 0.0022, 0.0014), 0.004);
    // Ears
    let e = [s[0] - 0.0775 - (s[2] + 0.012) * -0.35, s[1], s[2]];
    let ear = meet(egg(e, [0.0, 1.632, -0.014], [0.0085, 0.0310, 0.0190]), -egg(e, [0.0080, 1.634, -0.010], [0.0075, 0.0210, 0.0110]), 0.005);
    d = join(d, ear, 0.006);
    join(d, throat(p, k), 0.028)
}

/// Neck, inside of the collar.
fn throat(p: P, k: usize) -> f32 { rod(p, [0.0, 1.42, -0.022], [0.0, 1.560, -0.014], [0.0555, 0.049, 0.066][k], [0.0505, 0.045, 0.060][k]) }

/// Creases of cloth: long ones that run around, more of them where a limb bends.
fn folds(p: P, seed: f32) -> f32 {
    let a = (p[1] * 46.0 + p[0] * 31.0 + (p[2] * 38.0 + seed).sin() * 1.6 + seed).sin();
    let b = (p[1] * 21.0 - p[2] * 33.0 + (p[0] * 27.0 + seed * 1.7).sin() * 1.4).sin();
    a * a * a * 0.5 + b * 0.5
}

fn sleeve(p: P, k: usize, long: bool) -> f32 {
    let t = ((shoulder(k)[1] - p[1]) / 0.52).clamp(0.0, 1.0);
    let near = |y: f32, w: f32| (-((p[1] - y) / w).powi(2)).exp();
    let loose = if long { 0.0085 + 0.007 * smooth(0.45, 0.9, t) } else { 0.010 + 0.016 * smooth(0.05, 0.35, t) };
    arm(p, k) - loose - folds(p, 1.0) * (0.0018 + 0.0036 * near(1.125, 0.07) + 0.003 * near(0.92, 0.05))
}

/// Height of the collar at the middle of the neck, and how much lower it is in front.
const NECK: f32 = 1.476;
const SLANT: f32 = 0.28;

fn shirt(p: P, k: usize) -> f32 {
    let [a, b, z] = trunk_at(p[1], k);
    // Hangs from the chest
    let [ca, cb, cz] = trunk_at(1.27, k);
    let hang = smooth(1.30, 1.10, p[1]) * if k == 1 { 0.62 } else { 0.86 };
    let bust = if k == 1 { 0.030 } else { 0.006 };
    let (a, b, z) = (a.max(mix(a, ca, hang)), b.max(mix(b, cb + bust * 0.5, hang)), mix(z, cz + bust * 0.5, hang));
    let grow = 0.013 + 0.010 * smooth(1.06, 0.90, p[1]);
    let mut d = oval(p, [a + grow, b + grow, z], 2.35);
    d = join(d, trunk(p, k) - 0.012, 0.03);
    let low = smooth(1.25, 0.98, p[1]);
    d -= folds(p, 0.0) * (0.0016 + 0.0040 * low);
    if p[1] < 1.06 {
        d = join(d, trousers_whole(p, k) - 0.011 * smooth(1.06, 0.98, p[1]), 0.02);
    }
    // Up to the collar
    meet(d, p[1] - NECK + SLANT * (p[2] + 0.02), 0.004)
}

fn mirror(p: P) -> P { [p[0].abs(), p[1], p[2]] }

fn shirt_whole(p: P, k: usize, long: bool) -> f32 { join(shirt(p, k), sleeve(mirror(p), k, long), 0.035) }
/// The same for the light on either: below the armpit arm and trunk know nothing of each other, as arms swing.
fn shirt_from_trunk(p: P, k: usize) -> f32 { join(shirt(p, k), sleeve(mirror(p), k, true) + 0.12 * smooth(1.335, 1.265, p[1]), 0.035) }
fn shirt_from_arm(p: P, k: usize, long: bool) -> f32 { join(shirt(p, k) + 0.12 * smooth(1.335, 1.265, p[1]), sleeve(mirror(p), k, long), 0.035) }

fn trouser(p: P, k: usize) -> f32 {
    let near = |y: f32, w: f32| (-((p[1] - y) / w).powi(2)).exp();
    let (n, a) = (knee(k), ankle(k));
    let straight = rod(p, [n[0], 0.62, 0.008], [a[0], 0.06, a[2] + 0.012], [0.066, 0.058, 0.078][k], [0.057, 0.049, 0.062][k]);
    join(leg(p, k) - 0.010, straight, 0.03) - folds(p, 2.0) * (0.0016 + 0.0036 * near(0.50, 0.09) + 0.0050 * near(0.14, 0.07) + 0.0030 * near(0.86, 0.05))
}

fn seat(p: P, k: usize) -> f32 { trunk(p, k) - 0.0085 - folds(p, 2.0) * 0.0016 }
fn trousers_whole(p: P, k: usize) -> f32 { join(seat(p, k), trouser(mirror(p), k), 0.04) }

fn skirt(p: P, k: usize) -> f32 {
    let [a, b, z] = trunk_at(p[1].max(0.90), k);
    let t = smooth(0.96, 0.50, p[1]);
    let pleat = ((p[0].atan2(p[2] - z)) * 13.0).sin() * 0.010 * t;
    oval(p, [a + 0.012 + 0.052 * t + pleat, b + 0.012 + 0.075 * t + pleat, z * (1.0 - t)], 2.2)
}

/// Lowest height at which hair grows, by the angle from the front.
fn hairline(a: f32) -> f32 {
    table(&[(0.0, [1.7120]), (0.45, [1.7100]), (0.85, [1.6930]), (1.15, [1.6600]), (1.50, [1.6640]), (1.80, [1.6680]), (2.15, [1.6080]), (3.15, [1.5600])], a.abs())[0]
}

fn hair(p: P, k: usize, thick: f32, crop: f32) -> f32 {
    let a = p[0].atan2(p[2] - SKULL[2]);
    let m = smooth(-0.006, 0.046, p[1] - hairline(a) - crop);
    let up = smooth(1.64, 1.75, p[1]);
    let locks = ((a * 11.0 + p[1] * 40.0).sin() * 0.5 + (a * 23.0 - p[1] * 25.0).sin() * 0.35) * 0.0022;
    egg(p, [0.0, 1.662, -0.014], [0.0755, 0.083, 0.0955]).min(head(p, k)) - mix(-0.004, thick * (0.75 + 0.75 * up) + locks * smooth(0.0, 0.015, thick), m)
}

/// Hair that falls over neck and back down to `low`.
fn mane(p: P, low: f32) -> f32 {
    let y = p[1];
    let [a, b, z, front] = table(&[(1.28, [0.070, 0.022, -0.142, -0.10]), (1.40, [0.090, 0.030, -0.118, -0.05]), (1.48, [0.092, 0.050, -0.078, 0.000]), (1.56, [0.092, 0.082, -0.036, 0.022]), (1.64, [0.093, 0.104, -0.018, 0.024]), (1.72, [0.080, 0.095, -0.016, 0.020]), (1.76, [0.040, 0.050, -0.016, 0.020])], y);
    let g = p[0].atan2(p[2] + 0.03);
    let d = oval(p, [a, b, z], 2.2) + (g * 17.0 + y * 9.0).sin() * 0.0022 + (g * 7.0 - y * 14.0).sin() * 0.0026;
    let d = meet(d, p[2] - front - 0.004 * (y * 60.0).sin(), 0.018);
    meet(d, low + 0.010 * (g * 9.0).sin() - y, 0.02)
}

struct Maker {
    out: Vec<f32>,
    indices: Vec<u16>,
    q: f32,
}

impl Maker {
    fn n(&self, full: usize, least: usize) -> usize {
        // From far off, a limb is a rod with four sides
        let least = if self.q < 0.15 { (least * 2 / 3).max(2 + (least > 4) as usize * 2) } else { least };
        ((full as f32 * self.q).round() as usize).max(least)
    }

    /// `side`: 0 as it is, 1 and -1 for the right and left limb.
    fn put(&mut self, net: &Net, side: f32, shown: f32, material: f32, limb: f32) {
        let s = if side < 0.0 { -1.0 } else { 1.0 };
        let limb = if side > 0.0 && limb < SKIRT { limb + 1.0 } else { limb };
        let base = (self.out.len() / FIGURE_FLOATS) as u16;
        for v in &net.verts {
            let [w, t] = v.other;
            self.out.extend_from_slice(&[
                s * v.p[0], v.p[1], v.p[2], s * v.n[0], v.n[1], v.n[2], v.open, shown, material, limb,
                s * w[0], w[1], w[2], v.joint, s * t[0], t[1], t[2], 0.0,
            ]);
        }
        for t in net.indices.chunks_exact(3) {
            let t = if s < 0.0 { [t[0], t[2], t[1]] } else { [t[0], t[1], t[2]] };
            self.indices.extend(t.map(|i| base + i));
        }
    }

    fn both(&mut self, net: &Net, shown: f32, material: f32, limb: f32) {
        self.put(net, -1.0, shown, material, limb);
        self.put(net, 1.0, shown, material, limb);
    }

    /// Rings along an arm between two shares of its length (0 shoulder, 1 elbow, 2 wrist); `end` turns the hem in.
    fn arm_rings(&self, k: usize, from: f32, to: f32, n: usize, end: bool) -> Vec<Ring> {
        let (s, e, w) = (shoulder(k), elbow(k), wrist(k));
        let at = |t: f32| if t < 1.0 { mix3(s, e, t) } else { mix3(e, w, t - 1.0) };
        let mut r: Vec<Ring> = (0..=n).map(|i| {
            let t = mix(from, to, i as f32 / n as f32);
            let d = sub(at(t + 0.12), at(t - 0.12));
            Ring::across(at(t), d, smooth(-0.10, 0.34, t) + smooth(0.78, 1.22, t))
        }).collect();
        if from < 0.1 {
            // Over the top of the shoulder
            let first = r[0];
            let n = (n / 5).max(1);
            r.splice(0..0, (0..n).map(|i| first.tilted(1.45 * (1.0 - i as f32 / n as f32))));
        }
        if end {
            let l = *r.last().unwrap();
            r.push(l);
        }
        r
    }

    fn leg_rings(&self, k: usize, from: f32, to: f32, n: usize) -> Vec<Ring> {
        let (h, m, a) = (hip(k), knee(k), ankle(k));
        (0..=n).map(|i| {
            let y = mix(from, to, i as f32 / n as f32);
            let c = if y > m[1] { mix3(h, m, (h[1] - y) / (h[1] - m[1])) } else { mix3(m, a, (m[1] - y) / (m[1] - a[1])) };
            Ring::level(c, leg_joint(y))
        }).collect()
    }
}

fn leg_joint(y: f32) -> f32 { smooth(0.965, 0.815, y) + smooth(0.575, 0.425, y) + smooth(0.115, 0.065, y) }

/// Turn the last row of a net back inside, so that a hem has thickness.
fn hem(net: &mut Net, segs: usize, c: impl Fn(P) -> P, by: f32) {
    let n = net.verts.len();
    for v in &mut net.verts[n - segs..] {
        let q = c(v.p);
        v.p = add(v.p, mul(unit(sub(q, v.p)), by));
        v.open *= 0.35;
        v.n = mul(v.n, -1.0);
    }
}

/// `q`: how fine, 1 for those face to face with the eye.
pub fn build_figure(q: f32) -> (Vec<f32>, Vec<u16>) {
    let mut m = Maker { out: Vec::new(), indices: Vec::new(), q };
    let fine = q > 0.7;
    let coarse = q < 0.35;

    // Head: rows crowd together between chin and brow
    let segs = m.n(52, 10);
    let rows = m.n(46, 9);
    let globe_at = move |rows: usize| -> Vec<Ring> {
        (0..=rows).map(|j| {
            let t = j as f32 / rows as f32;
            let a = std::f32::consts::FRAC_PI_2 - t * std::f32::consts::PI;
            Ring::level(SKULL, 0.0).tilted(a - 0.22 * (2.0 * a + 0.5).sin() + 0.22 * 0.479 * (1.0 - 2.0 * t).abs().powi(6))
        }).collect()
    };
    let neck_below = |p: P, k: usize| meet(head(p, k), 1.50 - p[1], 0.01);
    let net = press(&|_| globe_at(rows), segs, 0.45, &neck_below, &head, SHAPES);
    m.put(&net, 0.0, ALWAYS, FACE, HEAD);
    let (segs, rows) = (m.n(20, 7), m.n(5, 2));
    let net = press(&|_| (0..=rows).map(|j| Ring::level([0.0, mix(1.555, 1.43, j as f32 / rows as f32), -0.018], 0.0)).collect(), segs, 0.0, &throat, &throat, SHAPES);
    m.put(&net, 0.0, ALWAYS, FACE, HEAD);

    // Hair
    let style = |mask| when(F_HAIR, mask);
    let (segs, rows) = (m.n(44, 10), m.n(26, 6));
    let scalp = |thick: f32, crop: f32| {
        let f = move |p: P, k: usize| hair(p, k, thick, crop);
        let top = (0..=rows).map(|j| Ring::level(SKULL, 0.0).tilted(std::f32::consts::FRAC_PI_2 - j as f32 / rows as f32 * 2.35)).collect::<Vec<_>>();
        press(&|_| top.clone(), segs, 0.0, &f, &f, SHAPES)
    };
    m.put(&scalp(0.0125, 0.0), 0.0, style(0b00001), HAIR, HEAD);
    m.put(&scalp(0.0085, -0.002), 0.0, style(0b10110), HAIR, HEAD);
    m.put(&scalp(0.0022, 0.003), 0.0, style(0b01000), HAIR, HEAD);
    let (segs, rows) = (m.n(40, 9), m.n(18, 4));
    for (mask, low) in [(0b00010, 1.315f32), (0b10000, 1.520)] {
        let f = move |p: P, _: usize| mane(p, low);
        let rings = (0..=rows).map(|j| {
            let y = mix(1.735, low + 0.004, j as f32 / rows as f32);
            let z = table(&[(1.28, [-0.142f32]), (1.40, [-0.116]), (1.48, [-0.085]), (1.56, [-0.055]), (1.64, [-0.040])], y)[0];
            Ring::level([0.0, y, z], 0.0)
        }).collect::<Vec<_>>();
        m.put(&press(&|_| rings.clone(), segs, 0.0, &f, &f, 1), 0.0, style(mask), HAIR, HEAD);
    }
    let (segs, rows) = (m.n(14, 6), m.n(12, 4));
    let tail = |p: P, _: usize| {
        let d = egg(p, [0.0, 1.690, -0.128], [0.026, 0.026, 0.028]);
        let d = join(d, rod(p, [0.0, 1.690, -0.140], [0.0, 1.600, -0.172], 0.018, 0.027), 0.02);
        join(d, rod(p, [0.0, 1.600, -0.172], [0.0, 1.440, -0.160], 0.027, 0.007), 0.02) + (p[0] * 300.0 + p[1] * 30.0).sin() * 0.0012
    };
    let path = [[0.0, 1.700, -0.105], [0.0, 1.690, -0.140], [0.0, 1.600, -0.172], [0.0, 1.440, -0.160], [0.0, 1.434, -0.160f32]];
    m.put(&press(&|_| (0..=rows).map(|j| {
        let t = j as f32 / rows as f32 * 3.99;
        let i = t as usize;
        Ring::across(mix3(path[i], path[i + 1], t.fract()), sub(path[i + 1], path[i]), 0.0)
    }).collect(), segs, 0.0, &tail, &tail, 1), 0.0, style(0b00100), HAIR, HEAD);

    // Shirt or jacket
    let (segs, rows) = (m.n(44, 10), m.n(24, 6));
    let mut net = press(&|_| (0..=rows + 2).map(|j| {
        let y = mix(NECK - 0.004, 0.890, (j.max(1) - 1).min(rows) as f32 / rows as f32);
        // The first ones lie as the collar does
        let s = -SLANT * smooth(1.28, NECK, y);
        let r = Ring { v: unit([0.0, s, 1.0]), ..Ring::level([0.0, y, -0.02 * smooth(1.0, 1.2, y)], 0.0) };
        r.tilted(if j == 0 { 0.066 } else { 0.0 })
    }).collect(), segs, 0.0, &shirt, &shirt_from_trunk, SHAPES);
    hem(&mut net, segs, |p| [0.0, p[1] + 0.02, 0.0], 0.022);
    m.put(&net, 0.0, ALWAYS, TOP, TRUNK);
    // Collar
    let (segs, rows) = (m.n(28, 7), 3);
    let net = {
        // Around the rim of a tube: out, up, in
        let mut verts = Vec::new();
        let spots = |k: usize, i: usize, j: usize| {
            let a = i as f32 / segs as f32 * std::f32::consts::TAU;
            let r = [[0.069, 0.072], [0.058, 0.062], [0.080, 0.084]][k];
            let (o, h) = [(0.0075, -0.024), (0.0070, 0.014), (0.0, 0.020), (-0.0065, -0.004)][j];
            let z = -0.018 + (r[1] + o) * a.cos();
            [(r[0] + o) * a.sin(), NECK - SLANT * (z + 0.02) + h, z]
        };
        for j in 0..=rows {
            for i in 0..segs {
                let p = spots(0, i, j);
                let a = i as f32 / segs as f32 * std::f32::consts::TAU;
                let n = [[a.sin(), 0.1, a.cos()], [a.sin(), 0.5, a.cos()], [0.0, 1.0, 0.0], [-a.sin(), 0.3, -a.cos()]][j];
                verts.push(Vert { p, n: unit(n), other: [sub(spots(1, i, j), p), sub(spots(2, i, j), p)], joint: 0.0, open: [0.7, 1.0, 1.0, 0.45][j] });
            }
        }
        let mut net = Net { verts, indices: Vec::new() };
        for j in 0..rows {
            for i in 0..segs {
                let at = |j: usize, i: usize| (j * segs + i % segs) as u16;
                net.face(at(j, i), at(j, i + 1), at(j + 1, i));
                net.face(at(j, i + 1), at(j + 1, i + 1), at(j + 1, i));
            }
        }
        net
    };
    m.put(&net, 0.0, ALWAYS, TOP, TRUNK);

    // Sleeves, long and short, and what they leave bare
    let segs = m.n(20, 6);
    for (long, to, rows) in [(true, 1.93f32, m.n(26, 6)), (false, 0.66, m.n(9, 3))] {
        let f = move |p: P, k: usize| sleeve(p, k, long);
        let w = move |p: P, k: usize| shirt_from_arm(p, k, long);
        let mut net = press(&|k| m.arm_rings(k, -0.04, to, rows, true), segs, 0.0, &f, &w, SHAPES);
        hem(&mut net, segs, |p| if long { add(wrist(0), [0.0, 0.05, 0.0]) } else { let t = (shoulder(0)[1] - p[1]) / 0.28; add(mix3(shoulder(0), elbow(0), t), [0.0, 0.03, 0.0]) }, 0.011);
        m.both(&net, when(F_SLEEVE, if long { 0b01 } else { 0b10 }), TOP, ARM);
    }
    let (segs, rows) = (m.n(16, 6), m.n(16, 5));
    let bare = |p: P, k: usize| join(arm(p, k), hand(p, k), 0.02);
    m.both(&press(&|k| m.arm_rings(k, 0.45, 2.03, rows, false), segs, 0.0, &arm, &bare, SHAPES), when(F_SLEEVE, 0b10), SKIN, ARM);
    // Hands
    if fine {
        let base = |k: usize, q: P| add(wrist(k), mul(q, [1.0, 0.90, 1.08][k]));
        let palm = |p: P, k: usize| meet(hand(p, k), base(k, [0.0, -0.098, 0.0])[1] - p[1], 0.006);
        m.both(&press(&|k| (0..=8).map(|j| Ring::level(base(k, [0.004, 0.030 - 0.0165 * j as f32, 0.008]), 2.0).tilted(if j == 8 { -1.2 } else { 0.0 })).collect(), 14, 0.0, &palm, &bare, SHAPES), ALWAYS, SKIN, ARM);
        for (i, reach) in [0.075f32, 0.084, 0.078, 0.062].iter().enumerate() {
            let z = 0.036 - 0.0175 * i as f32;
            let root = [0.006, -0.092 + 0.003 * i as f32, z];
            let mid = add(root, [-0.004, -reach * 0.52, 0.001]);
            let tip = add(mid, [-0.018, -reach * 0.44, 0.0]);
            m.both(&finger(&[(root, 0.0092), (mid, 0.0082), (tip, 0.0066)], &base), ALWAYS, SKIN, ARM);
        }
        m.both(&finger(&[([-0.002, -0.036, 0.030], 0.0130), ([-0.012, -0.076, 0.056], 0.0098), ([-0.017, -0.105, 0.062], 0.0076)], &base), ALWAYS, SKIN, ARM);
    } else {
        // A mitten will do
        let n = if coarse { 3 } else { 5 };
        let mitten = |p: P, k: usize| {
            let q = sub(p, wrist(k));
            join(egg(q, [0.004, -0.060, 0.012], [0.019, 0.058, 0.037]), egg(q, [-0.006, -0.125, 0.012], [0.013, 0.050, 0.032]), 0.03)
        };
        m.both(&press(&|k| (0..=n).map(|j| {
            let t = j as f32 / n as f32;
            Ring::level(add(wrist(k), [0.004 - 0.016 * t * t, 0.020 - 0.165 * t, 0.012]), 2.0)
        }).collect(), if coarse { 4 } else { 7 }, 0.0, &mitten, &mitten, SHAPES), ALWAYS, SKIN, ARM);
    }

    // Trousers: the seat, then legs of full length or short ones
    let legs = |mask| when(F_LEGS, mask);
    let (segs, rows) = (m.n(36, 9), m.n(9, 3));
    let net = press(&|k| (0..=rows).map(|j| {
        let y = mix(1.015, 0.800, j as f32 / rows as f32);
        Ring::level([0.0, y, trunk_at(y, k)[2]], 0.0).tilted(if j == rows { -0.9 } else { 0.0 })
    }).collect(), segs, 0.0, &seat, &trousers_whole, SHAPES);
    m.put(&net, 0.0, legs(0b101), BOTTOM, TRUNK);
    let segs = m.n(22, 6);
    for (mask, to, rows) in [(0b001, 0.052f32, m.n(30, 7)), (0b100, 0.560, m.n(12, 3))] {
        let net = &mut press(&|k| m.leg_rings(k, 0.945, to, rows), segs, 0.0, &trouser, &trousers_whole, SHAPES);
        m.both(net, legs(mask), BOTTOM, LEG);
    }
    let (segs, rows) = (m.n(18, 6), m.n(18, 5));
    m.both(&press(&|k| m.leg_rings(k, 0.66, 0.10, rows), segs, 0.0, &leg, &leg, SHAPES), legs(0b110), SKIN, LEG);
    let (segs, rows) = (m.n(52, 12), m.n(12, 4));
    let net = press(&|_| (0..=rows).map(|j| Ring::level([0.0, mix(1.015, 0.525, j as f32 / rows as f32), 0.0], 0.0)).collect(), segs, 0.0, &skirt, &skirt, SHAPES);
    m.put(&net, 0.0, legs(0b010), BOTTOM, SKIRT);

    // Shoes
    let (segs, rows) = (m.n(20, 6), m.n(18, 5));
    let shoe_low = |p: P, k: usize| meet(shoe(p, k), p[1] - 0.118, 0.008);
    m.both(&press(&|k| {
        let a = ankle(k);
        (0..=rows).map(|j| {
            let t = j as f32 / rows as f32;
            // Down the ankle, then forward to the toes
            let turn = smooth(0.12, 0.42, t) * 1.45;
            let c = if t < 0.25 { [a[0], mix(0.108, 0.050, t * 4.0), a[2]] } else { [a[0] + 0.012 * (t - 0.25), mix(0.050, 0.030, (t - 0.25) / 0.75), a[2] + mix(0.0, 0.158, ((t - 0.25) / 0.75).powf(0.8))] };
            let d = [0.0, -turn.cos(), turn.sin()];
            let r = Ring::across(c, d, 3.0);
            Ring { u: [1.0, 0.0, 0.0], v: cross(d, [1.0, 0.0, 0.0]), tilt: if j == rows { -1.35 } else { -0.9 * smooth(0.82, 1.0, t) }, ..r }
        }).collect()
    }, segs, 0.0, &shoe_low, &shoe_low, SHAPES), ALWAYS, SHOE, LEG);

    // Hats
    let hat = |mask| when(F_HAT, mask);
    let (segs, rows) = (m.n(32, 9), m.n(10, 4));
    let mut dome = |mask: u32, r: P, low: f32, c: P| {
        let f = move |p: P, _: usize| meet(egg(p, c, r), low - 0.03 * (p[2] * 5.0) - p[1], 0.004);
        m.put(&press(&|_| (0..=rows).map(|j| Ring::level([0.0, low + 0.035, -0.014], 0.0).tilted(std::f32::consts::FRAC_PI_2 - j as f32 / rows as f32 * 2.0)).collect(), segs, 0.0, &f, &f, 1), 0.0, hat(mask), ACCENT, HEAD);
    };
    dome(0b0010, [0.0955, 0.104, 0.117], 1.692, [0.0, 1.668, -0.014]);
    dome(0b0100, [0.0975, 0.118, 0.119], 1.680, [0.0, 1.668, -0.014]);
    dome(0b1000, [0.0990, 0.125, 0.119], 1.700, [0.0, 1.690, -0.014]);
    let mut brim = |mask: u32, c: P, r: [f32; 2], bend: f32| {
        // Centre, out along the top, over the edge and back below
        let across: &[(f32, f32, f32)] = &[(0.02, 0.0045, 1.0), (0.55, 0.0045, 1.0), (0.96, 0.0040, 1.0), (1.0, 0.0, 0.0), (0.96, -0.0035, -1.0), (0.02, -0.0035, -1.0)];
        let mut net = Net { verts: Vec::new(), indices: Vec::new() };
        for (s, h, up) in across {
            for i in 0..segs {
                let a = i as f32 / segs as f32 * std::f32::consts::TAU;
                let (x, z) = (a.sin() * s * r[0], a.cos() * s * r[1]);
                let n = if *up == 0.0 { [a.sin(), 0.0, a.cos()] } else { unit([2.0 * bend * x * up, *up, 0.0]) };
                net.verts.push(Vert { p: add(c, [x, h - bend * x * x, z]), n, other: [[0.0; 3]; 2], joint: 0.0, open: if *up < 0.0 { 0.5 } else { 1.0 } });
            }
        }
        net.weave(0, across.len(), segs);
        m.put(&net, 0.0, hat(mask), ACCENT, HEAD);
    };
    brim(0b0010, [0.0, 1.712, 0.090], [0.084, 0.098], 5.0);
    brim(0b1000, [0.0, 1.716, -0.012], [0.205, 0.225], 0.9);

    // Bags
    let bag = |mask| when(F_BAG, mask);
    let n = if fine { 6 } else if q < 0.15 { 1 } else if coarse { 2 } else { 4 };
    m.put(&Net::boxy([0.145, 0.205, 0.070], 0.045, n, 0.0, &|p| add([p[0], p[1], p[2] - 0.14 * p[1] * 0.3], [0.0, 1.155, -0.205])), 0.0, bag(0b0010), ACCENT, TRUNK);
    m.put(&Net::boxy([0.105, 0.085, 0.028], 0.024, n, 0.0, &|p| add(p, [0.0, 1.055, -0.288])), 0.0, bag(0b0010), ACCENT, TRUNK);
    let strap = |m: &mut Maker, pts: &[P], wide: P, mask: u32| {
        // Laid over the clothes
        let segs = if q < 0.15 { 3 } else if coarse { 6 } else { 14 };
        let lay = |t: f32, k: usize, aside: P| {
            let x = t * (pts.len() - 1) as f32;
            let i = (x as usize).min(pts.len() - 2);
            let p = add(mix3(pts[i], pts[i + 1], x - i as f32), aside);
            let c = [p[0] * 0.85, p[1].min(1.34), -0.01];
            let d = unit(sub(p, c));
            add(surface(&|p, k| shirt_whole(p, k, true), k, c, d), mul(d, 0.005))
        };
        let mut net = Net { verts: Vec::new(), indices: Vec::new() };
        for j in 0..=segs {
            let t = j as f32 / segs as f32;
            for s in [-1.0f32, 1.0] {
                let o = mul(wide, s);
                let p = lay(t, 0, o);
                let n = slope(&|p, k| shirt_whole(p, k, true), 0, p, 8e-3);
                net.verts.push(Vert { p, n, other: [sub(lay(t, 1, o), p), sub(lay(t, 2, o), p)], joint: 0.0, open: 0.95 });
            }
        }
        for j in 0..segs as u16 {
            net.face(j * 2, j * 2 + 1, j * 2 + 2);
            net.face(j * 2 + 1, j * 2 + 3, j * 2 + 2);
        }
        m.put(&net, 0.0, when(F_BAG, mask), ACCENT, TRUNK);
    };
    for s in [-1.0f32, 1.0] {
        strap(&mut m, &[[s * 0.095, 1.36, -0.14], [s * 0.100, 1.450, -0.03], [s * 0.105, 1.38, 0.11], [s * 0.125, 1.22, 0.13], [s * 0.165, 1.05, 0.06], [s * 0.155, 1.00, -0.10]], [0.019, 0.0, 0.0], 0b0010);
    }
    strap(&mut m, &[[0.190, 0.96, 0.02], [0.120, 1.12, 0.12], [0.000, 1.28, 0.13], [-0.090, 1.40, 0.08], [-0.105, 1.45, -0.03], [-0.060, 1.36, -0.13], [0.060, 1.16, -0.13], [0.180, 0.97, -0.06]], [0.010, 0.014, 0.0], 0b0100);
    m.put(&Net::boxy([0.040, 0.105, 0.150], 0.028, n, 0.0, &|p| add(p, [0.245, 0.880, -0.020])), 0.0, bag(0b0100), ACCENT, TRUNK);
    let grip = add(wrist(0), [0.0, -0.105, 0.012]);
    m.put(&Net::boxy([0.040, 0.140, 0.205], 0.016, n, 2.0, &|p| add(p, add(grip, [0.0, -0.165, 0.0]))), 0.0, bag(0b1000), ACCENT, ARM + 1.0);
    m.put(&Net::boxy([0.010, 0.022, 0.055], 0.008, 2, 2.0, &|p| add(p, add(grip, [0.0, -0.010, 0.0]))), 0.0, bag(0b1000), ACCENT, ARM + 1.0);

    // Space suit: helmet, visor, life support
    let suit = when(F_SUIT, 0b10);
    let (segs, rows) = (m.n(36, 10), m.n(22, 7));
    let c = [0.0, 1.640, 0.004];
    let shell = |p: P, _: usize| meet(egg(p, c, [0.158, 0.165, 0.168]), 1.465 - p[1], 0.03);
    m.put(&press(&|_| globe(c, rows, 0.0), segs, 0.3, &shell, &shell, 1), 0.0, suit, SUIT, HEAD);
    m.put(&Net::boxy([0.190, 0.265, 0.095], 0.045, n, 0.0, &|p| add(p, [0.0, 1.200, -0.225])), 0.0, suit, SUIT, TRUNK);
    m.put(&Net::boxy([0.110, 0.130, 0.018], 0.014, n, 0.0, &|p| add(p, [0.0, 1.180, -0.325])), 0.0, suit, ACCENT, TRUNK);
    m.put(&Net::boxy([0.100, 0.070, 0.035], 0.020, n, 0.0, &|p| add(p, [0.0, 1.215, 0.165])), 0.0, suit, ACCENT, TRUNK);
    (m.out, m.indices)
}

/// Tube with a round tip through `(place from the wrist, thickness)`.
fn finger(path: &[(P, f32)], base: &dyn Fn(usize, P) -> P) -> Net {
    const N: usize = 7;
    let rows: Vec<(P, f32, P)> = (0..=6).map(|j| {
        let t = (j as f32 / 5.0).min(1.0) * (path.len() - 1) as f32;
        let i = (t as usize).min(path.len() - 2);
        let (a, b) = (path[i], path[i + 1]);
        let d = unit(sub(b.0, a.0));
        let (p, r) = (mix3(a.0, b.0, t - i as f32), mix(a.1, b.1, t - i as f32));
        if j == 6 { (add(p, mul(d, r * 0.9)), r * 0.35, d) } else { (p, r, d) }
    }).collect();
    let mut net = Net { verts: Vec::new(), indices: Vec::new() };
    for (j, (c, r, d)) in rows.iter().enumerate() {
        let ring = Ring::across(*c, *d, 2.0);
        for i in 0..N {
            let a = i as f32 / N as f32 * std::f32::consts::TAU;
            let o = ring.dir(a);
            let q = add(*c, mul(o, *r));
            let p = base(0, q);
            net.verts.push(Vert { p, n: if j == 6 { unit(add(mul(o, 0.4), *d)) } else { o }, other: [sub(base(1, q), p), sub(base(2, q), p)], joint: 2.0, open: 0.55 + 0.06 * j as f32 });
        }
    }
    for j in 0..rows.len() - 1 {
        for i in 0..N {
            let at = |j: usize, i: usize| (j * N + i % N) as u16;
            net.face(at(j, i), at(j, i + 1), at(j + 1, i));
            net.face(at(j, i + 1), at(j + 1, i + 1), at(j + 1, i));
        }
    }
    net
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn figures_are_whole() {
        for q in [1.0f32, 0.72, 0.45, 0.22, 0.10] {
            let t = std::time::Instant::now();
            let (v, i) = build_figure(q);
            let n = v.len() / FIGURE_FLOATS;
            println!("{q}: {n} vertices, {} triangles, {:?}", i.len() / 3, t.elapsed());
            assert!(n < 65_536 && i.iter().all(|k| (*k as usize) < n) && v.iter().all(|x| x.is_finite()));
            for c in v.chunks_exact(FIGURE_FLOATS) {
                assert!(c[0].abs() < 0.45 && (-0.01..1.86).contains(&c[1]) && c[2].abs() < 0.40, "{:?}", &c[..10]);
                assert!((c[3] * c[3] + c[4] * c[4] + c[5] * c[5] - 1.0).abs() < 0.01, "{:?}", &c[..10]);
                assert!((0..3).all(|k| c[10 + k].abs() < 0.12 && c[14 + k].abs() < 0.12), "{c:?}");
            }
            // The soles stand on the ground and the eyes are where eyes are
            let low = v.chunks_exact(FIGURE_FLOATS).filter(|c| c[8] == SHOE).map(|c| c[1]).fold(1.0, f32::min);
            assert!(low.abs() < 0.006, "{low}");
        }
    }
}
