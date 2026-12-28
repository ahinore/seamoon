//! Four-legged animals with bones, muscles and coats. As people in `figure`, a body is a field of distances onto which nets
//! are pressed; `creature_shaders` in the web crate moves the joints and paints the coat.
//!
//! A body is drawn up seen from the side, in heights of its withers: `z` ahead, `y` up.

use crate::skin::*;
use crate::wild_mesh::Beast;

/// Position, normal, `(light, material, limb, joint)`, `(along the spine, length of hair, mane, spare)`.
pub const CREATURE_FLOATS: usize = 14;
/// Numbers in `Facts::pack`: rows of four.
pub const FACT_ROWS: usize = 16;

const FUR: f32 = 0.0;
const HORN: f32 = 1.0;
// 2 is the horn of hooves, which the shader tells by its height
const HIDE: f32 = 3.0;
const EYE: f32 = 4.0;
const IVORY: f32 = 5.0;
const MANE: f32 = 6.0;
const EAR: f32 = 7.0;

const TRUNK: f32 = 0.0;
// 1..4 are the legs: left and right in front, left and right behind
const NECK: f32 = 5.0;
const TAIL: f32 = 6.0;
const NOSE: f32 = 7.0;

/// Fineness of the nets, from those at arm's length to those far off.
pub const LEVELS: [f32; 3] = [1.0, 0.45, 0.20];

/// Whether this one is made here.
pub fn made(k: Beast) -> bool { (k as u8) <= Beast::Capybara as u8 || k == Beast::Monkey }

#[derive(Clone, Copy, PartialEq)]
enum Foot { Hoof, Cloven, Paw, Pad }

#[derive(Clone)]
struct Leg {
    /// Shoulder or hip, elbow or stifle, knee or hock, fetlock, tip of the hoof: `[z, y, x]`.
    j: [[f32; 3]; 5],
    /// Half width and half depth there.
    r: [[f32; 2]; 5],
    /// Swelling below the second joint.
    calf: f32,
    foot: Foot,
    /// Half width of the foot.
    sole: f32,
}

#[derive(Clone)]
struct Head {
    /// Where it hangs on the neck.
    at: [f32; 2],
    /// Downward from level (rad).
    nod: f32,
    len: f32,
    /// In lengths of the head: half width and half height, how far below the middle of the skull.
    skull: [f32; 2],
    face: [f32; 3],
    nose: [f32; 3],
    cheek: [f32; 2],
    /// Aside, ahead, up, size.
    eye: [f32; 4],
    /// Aside, ahead, up; which way it points (aside, up, ahead); length, width.
    ear: [f32; 8],
    /// Which way the eye looks: aside, up, ahead.
    gaze: P,
}

#[derive(Clone)]
struct Body {
    tall: f32,
    /// `z`, middle, half height, half width.
    torso: Vec<[f32; 4]>,
    /// More flesh: middle and radii.
    lumps: Vec<[f32; 6]>,
    /// `z`, `y`, half width, half depth.
    neck: Vec<[f32; 4]>,
    head: Head,
    fore: Leg,
    hind: Leg,
    /// `z`, `y`, radius.
    tail: Vec<[f32; 3]>,
    look: Look,
}

#[derive(Clone)]
struct Look {
    coat: P,
    belly: P,
    sock: P,
    muzzle: P,
    mane: P,
    /// Length of the hair (m): trunk, neck, legs.
    hair: [f32; 3],
    /// 1 stripes, 2 patches, 3 bare wrinkled hide, 4 a dark line along the flank, 5 a white mask and socks.
    pattern: f32,
    /// How high up the light belly and the dark socks reach.
    under: f32,
    socks: f32,
    grazes: bool,
    /// 0 walk, trot and gallop; 1 leaps; 2 never leaves the ground.
    gait: f32,
}

pub(crate) fn curve<const N: usize>(rows: &[[f32; N]], x: f32) -> [f32; N] {
    // Smooth through all rows by their first number
    let n = rows.len();
    let i = rows.iter().position(|r| r[0] > x).unwrap_or(n).clamp(1, n - 1);
    let (a, b) = (&rows[i - 1], &rows[i]);
    let (z, c) = (&rows[i.saturating_sub(2)], &rows[(i + 1).min(n - 1)]);
    let w = b[0] - a[0];
    let t = ((x - a[0]) / w).clamp(0.0, 1.0);
    std::array::from_fn(|k| {
        let ma = if i >= 2 { (b[k] - z[k]) / (b[0] - z[0]) * w } else { b[k] - a[k] };
        let mb = if i + 1 < n { (c[k] - a[k]) / (c[0] - a[0]) * w } else { b[k] - a[k] };
        let (t2, t3) = (t * t, t * t * t);
        (2.0 * t3 - 3.0 * t2 + 1.0) * a[k] + (t3 - 2.0 * t2 + t) * ma + (3.0 * t2 - 2.0 * t3) * b[k] + (t3 - t2) * mb
    })
}

/// Rod of oval section, `[half width, half depth]` at both ends.
fn blade(p: P, a: P, b: P, ra: [f32; 2], rb: [f32; 2]) -> f32 {
    let (pa, ba) = (sub(p, a), sub(b, a));
    let h = (dot(pa, ba) / dot(ba, ba)).clamp(0.0, 1.0);
    let r = sub(pa, mul(ba, h));
    let (w, d) = (mix(ra[0], rb[0], h), mix(ra[1], rb[1], h));
    ((r[0] / w).hypot(r[1].hypot(r[2]) / d) - 1.0) * w.min(d)
}
fn yz(a: [f32; 2]) -> P { [0.0, a[1], a[0]] }
fn at(j: [f32; 3]) -> P { [j[2], j[1], j[0]] }

impl Head {
    fn ahead(&self) -> P { [0.0, -self.nod.sin(), self.nod.cos()] }
    fn above(&self) -> P { [0.0, self.nod.cos(), self.nod.sin()] }
    /// `(aside, ahead, up)` in lengths of the head to the whole body.
    fn place(&self, q: [f32; 3]) -> P {
        add(yz(self.at), mul(add(add([q[0], 0.0, 0.0], mul(self.ahead(), q[1])), mul(self.above(), q[2])), self.len))
    }
    /// Without eyes, nostrils and mouth; `q`: aside, up, ahead in lengths of the head.
    fn plain(&self, q: P) -> f32 {
        let s = [q[0].abs(), q[1], q[2]];
        let ([w, h], f, n, c) = (self.skull, self.face, self.nose, self.cheek);
        let mut d = egg(q, [0.0, 0.0, 0.20], [w, h, 0.25]);
        // From the brow to the tip of the nose
        let cap = n[1] * 0.80;
        let last = 1.0 - cap;
        let rows = [[0.16, w * 0.88, h * 0.86, 0.0], [0.38, mix(w, f[0], 0.55), mix(h, f[1], 0.45), f[2] * 0.45], [0.60, f[0], f[1], f[2]], [mix(0.60, last, 0.55), mix(f[0], n[0], 0.75), mix(f[1], n[1], 0.75), mix(f[2], n[2], 0.75)], [last, n[0], n[1], n[2]]];
        let mut r = curve(&rows, q[2].clamp(rows[0][0], rows[4][0]));
        // Tapers on past the last of them, or a ring would show
        let on = (q[2] - rows[4][0]).max(0.0) / (rows[4][0] - rows[3][0]);
        for i in 1..4 {
            r[i] += (rows[4][i] - rows[3][i]) * on;
        }
        let past = (q[2] - last + cap * 0.6).max(0.0) / (cap * 1.6) + (rows[0][0] - q[2]).max(0.0) / 0.12;
        let k = ((q[0] / r[1]).powi(2) + ((q[1] - r[3]) / r[2]).powi(2) + past * past).sqrt();
        d = join(d, (k - 1.0) * r[1].min(r[2]), 0.08);
        join(d, egg(s, [c[0] * 0.48, -h * 0.62, 0.27], [c[0] * 0.55, c[1], 0.19]), 0.08)
    }
    /// Lays the eyes on the skin.
    fn settle(&mut self) {
        let (a, up) = (self.eye[0], self.eye[2]);
        let k = (1..200).map(|i| i as f32 * 0.02).find(|k| self.plain([a * k, up * k, self.eye[1]]) > 0.0).unwrap_or(1.0);
        let s = [a * k, up * k, self.eye[1]];
        self.gaze = slope(&|p, _| self.plain(p), 0, s, 2e-3);
        (self.eye[0], self.eye[2]) = (s[0], s[1]);
    }
    /// Place on the head, `h` widths of the eye off the skin where it lies.
    fn by_eye(&self, h: f32) -> [f32; 3] {
        let (e, g) = (self.eye, mul(self.gaze, h * self.eye[3]));
        [e[0] + g[0], e[1] + g[2], e[2] + g[1]]
    }
    fn field(&self, p: P) -> f32 {
        let d = mul(sub(p, yz(self.at)), 1.0 / self.len);
        // x aside, y up, z ahead
        let q = [d[0], dot(d, self.above()), dot(d, self.ahead())];
        let s = [q[0].abs(), q[1], q[2]];
        let (n, e) = (self.nose, self.eye);
        let mut d = self.plain(q);
        // Ridge above the eye, and the hollow it lies in
        let (a, o) = (self.by_eye(-0.35), self.by_eye(0.75));
        d = join(d, egg(s, [a[0], a[2] + e[3] * 0.95, a[1] - 0.01], [e[3] * 1.3, e[3] * 0.8, e[3] * 1.6]), 0.05);
        d = meet(d, -egg(s, [o[0], o[2], o[1]], [e[3] * 1.15, e[3] * 0.95, e[3] * 1.15]), 0.02);
        d = meet(d, -egg(s, [n[0] * 0.58, n[2] + n[1] * 0.30, 0.985], [0.020, 0.024, 0.040]), 0.022);
        d = meet(d, -rod(s, [n[0] * 0.80, n[2] - n[1] * 0.50, 0.95], [n[0] * 1.10, n[2] - n[1] * 0.60, 0.70], 0.011, 0.005), 0.018);
        d * self.len
    }
}

impl Leg {
    fn field(&self, p: P) -> f32 {
        let [s, e, k, f, t] = self.j.map(at);
        let r = &self.r;
        if p[1] > s[1] + 0.35 {
            return p[1] - s[1];
        }
        let mut d = blade(p, s, e, r[0], r[1]);
        d = join(d, blade(p, e, k, r[1], r[2]), 0.05);
        let c = mix3(e, k, 0.24);
        d = join(d, egg(p, c, [r[1][0] * self.calf, (e[1] - k[1]) * 0.30, r[1][1] * self.calf]), 0.04);
        d = join(d, blade(p, k, f, [r[2][0] * 0.86, r[2][1] * 0.88], [r[3][0] * 0.88, r[3][1] * 0.86]), 0.02);
        d = join(d, egg(p, k, [r[2][0] * 1.08, r[2][1] * 1.35, r[2][1] * 1.10]), 0.015);
        // The heel stands out behind the hock
        if k[2] < e[2] - 0.05 {
            d = join(d, rod(p, add(k, [0.0, 0.028, -r[2][1] * 0.75]), mix3(k, f, 0.35), r[2][0] * 0.62, r[2][0] * 0.5), 0.02);
            d = join(d, blade(p, add(k, [0.0, 0.03, -r[2][1] * 0.7]), add(mix3(e, k, 0.35), [0.0, 0.0, -r[1][1] * 0.55]), [r[2][0] * 0.35, r[2][0] * 0.45], [r[2][0] * 0.5, r[2][0] * 0.8]), 0.025);
        }
        d = join(d, egg(p, f, [r[3][0] * 1.02, r[3][1] * 1.3, r[3][1] * 1.02]), 0.03);
        let w = self.sole;
        match self.foot {
            Foot::Hoof | Foot::Cloven => {
                d = join(d, blade(p, f, add(t, [0.0, w * 1.1, -w * 0.55]), [r[3][0] * 0.80, r[3][1] * 0.80], [w * 0.78, w * 0.80]), 0.03);
                let y = p[1];
                let q = [p[0] - t[0], p[2] - t[2] + w * 0.35 + y * 0.42];
                let g = (1.0 - 0.24 * (y / (w * 1.4)).clamp(0.0, 1.0)) * w;
                let hoof = meet((q[0] / g).hypot(q[1] / (g * 1.18)) * g - g, y - w * 1.35, 0.006);
                d = join(d, hoof, 0.004);
                if self.foot == Foot::Cloven {
                    d = meet(d, -egg(p, [t[0], w * 0.2, t[2] + w * 0.45], [w * 0.13, w * 1.3, w * 0.9]), 0.006);
                }
            }
            Foot::Paw => {
                d = join(d, blade(p, f, add(t, [0.0, w * 0.60, -w * 0.5]), r[3], [w * 0.88, w * 0.60]), 0.03);
                for i in 0..4 {
                    let x = (i as f32 - 1.5) * w * 0.50;
                    let z = w * (0.42 - 0.16 * (i as f32 - 1.5).abs());
                    d = join(d, egg(p, [t[0] + x, w * 0.36, t[2] + z], [w * 0.27, w * 0.40, w * 0.52]), w * 0.12);
                }
            }
            Foot::Pad => {
                d = join(d, blade(p, f, add(t, [0.0, 0.01, -w * 0.45]), r[3], [w, w]), 0.03);
            }
        }
        meet(d, -p[1], 0.008)
    }

    fn middle(&self, y: f32) -> P {
        let k = (1..4).find(|k| y > self.j[*k][1]).unwrap_or(4);
        let (a, b) = (at(self.j[k - 1]), at(self.j[k]));
        let mut c = mix3(a, b, ((a[1] - y) / (a[1] - b[1])).clamp(0.0, 1.0));
        if k == 4 {
            c[2] -= self.sole * 0.35 * ((a[1] - y) / (a[1] - b[1])).clamp(0.0, 1.0);
        }
        c[1] = y;
        c
    }

    /// How many joints are above this height.
    fn joint(&self, y: f32) -> f32 {
        let [s, e, k, f, _] = self.j.map(|j| j[1]);
        smooth(s, mix(s, e, 0.75), y) + smooth(e + 0.05, e - 0.05, y) + smooth(k + 0.045, k - 0.045, y) + smooth(f + 0.02, f - 0.02, y)
    }
}

impl Body {
    fn torso(&self, p: P) -> f32 {
        let t = &self.torso;
        let (z0, z1) = (t[0][0], t[t.len() - 1][0]);
        let [_, y, h, w] = curve(t, p[2].clamp(z0, z1));
        let q = ((p[0].abs() / w).powf(2.2) + ((p[1] - y).abs() / h).powf(2.2)).powf(1.0 / 2.2);
        let mut d = (q - 1.0) * w.min(h);
        d = meet(d, (p[2] - z1).max(z0 - p[2]) - 0.02, 0.06);
        let s = [p[0].abs(), p[1], p[2]];
        for l in &self.lumps {
            d = join(d, egg(s, [l[0], l[1], l[2]], [l[3], l[4], l[5]]), 0.08);
        }
        d
    }

    /// Shoulder and haunch, lying on the trunk with furrows between them.
    fn muscles(&self, p: P) -> f32 {
        let s = [p[0].abs(), p[1], p[2]];
        let ([a, e, ..], [h, f, ..]) = (self.fore.j, self.hind.j);
        let w = |z: f32| curve(&self.torso, z.clamp(self.torso[0][0], self.torso[self.torso.len() - 1][0]))[3];
        let (wf, wh) = (w(e[0] + 0.02), w(h[0] + 0.06));
        let top = curve(&self.torso, a[0] - 0.08);
        let d = rod(s, [wf * 0.50, top[1] + top[2] * 0.80, a[0] - 0.09], [wf * 0.84, e[1] + 0.16, a[0] + 0.015], wf * 0.30, wf * 0.36);
        let d = join(d, egg(s, [wf * 0.86, e[1] + 0.10, e[0] - 0.035], [wf * 0.32, 0.095, 0.085]), 0.02);
        let back = curve(&self.torso, h[0] + 0.05);
        let g = rod(s, [wh * 0.50, back[1] + back[2] * 0.55, h[0] + 0.07], [wh * 0.86, f[1] + 0.05, f[0] - 0.045], wh * 0.42, wh * 0.36);
        let g = join(g, rod(s, [wh * 0.42, back[1] + back[2] * 0.30, self.torso[0][0] + 0.085], [wh * 0.72, f[1] - 0.01, h[0] - 0.02], wh * 0.36, wh * 0.28), 0.03);
        // Thick hide hides them
        d.min(g) + if self.look.pattern == 3.0 { 0.035 } else { 0.0 }
    }

    /// Trunk, neck and head.
    fn trunk(&self, p: P) -> f32 {
        let mut d = join(self.torso(p), self.muscles(p), if self.look.pattern == 3.0 { 0.10 } else if self.look.hair[0] > 0.012 { 0.05 } else { 0.028 });
        for w in self.neck.windows(2) {
            d = join(d, blade(p, yz([w[0][0], w[0][1]]), yz([w[1][0], w[1][1]]), [w[0][2], w[0][3]], [w[1][2], w[1][3]]), 0.09);
        }
        let far = len(sub(p, self.head.place([0.0, 0.5, 0.0])));
        if far < self.head.len * 1.3 {
            d = join(d, self.head.field(p), 0.05);
        }
        d
    }

    fn whole(&self, p: P) -> f32 {
        let s = [p[0].abs(), p[1], p[2]];
        let mut d = self.trunk(p);
        if p[1] < self.fore.j[0][1] + 0.3 {
            d = join(d, self.fore.field(s).min(self.hind.field(s)), 0.06);
        }
        d
    }

    /// Line through trunk, neck and head: `(point, joint of the neck, along, share of the way)`.
    fn spine(&self) -> Vec<(P, f32, f32)> {
        let mut c: Vec<(P, f32)> = Vec::new();
        let n0 = self.neck[0];
        let last = self.neck[self.neck.len() - 1];
        for t in self.torso.iter().filter(|t| t[0] < n0[0] - 0.05) {
            // Near the neck the line lies higher, inside the bend
            let up = smooth(n0[0] - 0.45, n0[0], t[0]) * (n0[1] - t[1]).clamp(-0.1, 0.2);
            c.push(([0.0, t[1] + up, t[0]], 0.0));
        }
        let m = (self.neck.len() - 1) as f32;
        for (i, n) in self.neck.iter().enumerate() {
            c.push((yz([n[0], n[1]]), i as f32 / m));
        }
        let h = &self.head;
        // Leaves the neck where the skull begins
        if (last[0] - h.at[0]).hypot(last[1] - h.at[1]) > 0.02 {
            c.push((yz(h.at), 1.0));
        }
        for (u, v) in [(0.22, -0.02), (0.42, h.face[2] * 0.6 - 0.02), (0.62, h.face[2]), (0.80, (h.face[2] + h.nose[2]) * 0.5), (1.0 - h.nose[1] * 0.75, h.nose[2])] {
            c.push((h.place([0.0, u, v]), 2.0));
        }
        let mut s = 0.0;
        let mut out = vec![(c[0].0, c[0].1, 0.0)];
        for w in c.windows(2) {
            s += len(sub(w[1].0, w[0].0));
            out.push((w[1].0, w[1].1, s));
        }
        out
    }
}

/// Everything the shaders must know of a kind.
pub struct Facts {
    pub tall: f32,
    /// Height of the hip, by which the length of the stride goes (m).
    pub hip: f32,
    /// Farthest any part is from the feet (m).
    pub size: f32,
    /// Longest hair (m).
    pub hair: f32,
    rows: [[f32; 4]; FACT_ROWS],
}

impl Facts {
    pub fn pack(&self) -> &[f32] { self.rows.as_flattened() }
}

fn turn(p: [f32; 2], o: [f32; 2], a: f32) -> [f32; 2] {
    // Head down for positive angles
    let (z, y) = (p[0] - o[0], p[1] - o[1]);
    [o[0] + z * a.cos() + y * a.sin(), o[1] + y * a.cos() - z * a.sin()]
}

pub fn facts(k: Beast) -> Facts {
    let b = body(k);
    let t = b.tall;
    let (h, l) = (&b.head, &b.look);
    let sp = b.spine();
    let tip = sp[sp.len() - 1];
    let poll = sp.iter().rev().find(|c| c.1 <= 1.0).unwrap().2;
    let base = [b.neck[0][0] - 0.02, b.neck[0][1] - 0.04];
    // How far neck and head must turn for the lips to touch the grass
    let lips = h.place([0.0, 0.97, h.nose[2] - h.nose[1]]);
    let lips = [lips[2], lips[1]];
    let (mut graze, mut kneel) = ([0.0, 0.0], 0.0);
    if l.grazes {
        let want = 1.35f32;
        // Never steeper than hanging, and only so far down on the forelegs
        let most = (h.at[1] - base[1]).atan2(h.at[0] - base[0]) + 0.95;
        let most = most.min(if k == Beast::Rabbit { 1.0 } else { 1.6 });
        for i in 1..140 {
            // Those with short necks go down in front as well
            let (a, down) = ((i as f32 * 0.020).min(most), ((i as f32 - most * 50.0) * 0.008).clamp(0.0, 0.09));
            let b2 = (want - h.nod - a).clamp(-1.0, 0.7);
            let p = turn(turn(turn(lips, h.at, b2), base, a), [b.hind.j[0][0], b.hind.j[0][1]], down);
            graze = [a, b2];
            kneel = down;
            if p[1] < 0.02 {
                break;
            }
        }
    }
    let mut rows = [[0.0; 4]; FACT_ROWS];
    for i in 0..5 {
        let (f, r) = (b.fore.j[i], b.hind.j[i]);
        rows[i] = [f[0] * t, f[1] * t, r[0] * t, r[1] * t];
    }
    // Where the horn of the hooves ends
    let horny = |l: &Leg| if matches!(l.foot, Foot::Hoof | Foot::Cloven) { l.sole * 1.33 * t } else { -1.0 };
    (rows[4][1], rows[4][3]) = (horny(&b.fore), horny(&b.hind));
    let hip = (b.fore.j[1][1] + b.hind.j[0][1]) * 0.5 * t;
    rows[5] = [base[0] * t, base[1] * t, h.at[0] * t, h.at[1] * t];
    rows[6] = [graze[0], graze[1], b.tail[0][0] * t, b.tail[0][1] * t];
    rows[7] = [hip, l.gait, l.pattern, t];
    rows[8] = [l.coat[0], l.coat[1], l.coat[2], l.under];
    rows[9] = [l.belly[0], l.belly[1], l.belly[2], l.socks * t];
    rows[10] = [l.sock[0], l.sock[1], l.sock[2], poll * t];
    rows[11] = [l.muzzle[0], l.muzzle[1], l.muzzle[2], (tip.2 + h.nose[1] * 0.75 * h.len) * t];
    rows[12] = [l.mane[0], l.mane[1], l.mane[2], if h.nod > 0.0 { h.nod } else { 0.0 }];
    let nose = h.place([0.0, 0.93, h.nose[2]]);
    rows[13] = [nose[2] * t, nose[1] * t, kneel, b.torso.iter().map(|r| r[3]).fold(0.0, f32::max) * t];
    let e = h.place(h.by_eye(-0.50));
    rows[14] = [e[0] * t, e[1] * t, e[2] * t, h.eye[3] * h.len * t];
    // The coat of the trunk begins here along the spine
    rows[15] = [b.torso[0][0] * t, b.hind.j[1][0] * t, b.fore.j[1][0] * t, b.fore.j[1][1] * t];
    let top = b.neck[b.neck.len() - 1][1].max(1.0) + h.len;
    Facts { tall: t, hip, size: t * top.max(tip.0[2] + 0.2), hair: l.hair.iter().fold(0.0f32, |a, b| a.max(*b)), rows }
}

/// How far a place on the head follows its nodding; the rest is taken up by the poll.
fn nods(u: f32) -> f32 { smooth(-0.05, 0.32, u) }

struct Maker {
    out: Vec<f32>,
    indices: Vec<u16>,
    q: f32,
    tall: f32,
}

/// What a vertex is made of.
struct Kind { material: f32, limb: f32, joint: f32, along: f32, hair: f32, mane: f32 }

impl Maker {
    fn n(&self, full: usize, least: usize) -> usize { ((full as f32 * self.q).round() as usize).max(least) }

    fn put(&mut self, net: &Net, side: f32, kind: impl Fn(&Vert) -> Kind) {
        let base = (self.out.len() / CREATURE_FLOATS) as u16;
        let t = self.tall;
        for v in &net.verts {
            let k = kind(v);
            self.out.extend_from_slice(&[side * v.p[0] * t, v.p[1] * t, v.p[2] * t, side * v.n[0], v.n[1], v.n[2], v.open, k.material, k.limb, k.joint, k.along * t, k.hair, k.mane, 0.0]);
        }
        for f in net.indices.chunks_exact(3) {
            let f = if side < 0.0 { [f[0], f[2], f[1]] } else { [f[0], f[1], f[2]] };
            self.indices.extend(f.map(|i| base + i));
        }
    }
    fn both(&mut self, net: &Net, kind: impl Fn(&Vert) -> Kind) {
        self.put(net, -1.0, &kind);
        self.put(net, 1.0, &kind);
    }
}

/// Net over `f(along 0..1, around)`, closed around; `c` is the middle of a row.
fn sheet(rows: usize, segs: usize, f: &dyn Fn(f32, f32) -> P) -> Net {
    let mut verts: Vec<Vert> = Vec::with_capacity((rows + 1) * segs);
    let mut out = 0.0;
    for j in 0..=rows {
        let t = j as f32 / rows as f32;
        for i in 0..segs {
            let a = i as f32 / segs as f32 * std::f32::consts::TAU;
            let p = f(t, a);
            let (t0, t1) = ((t - 0.02).max(0.0), (t + 0.02).min(0.985f32.max(t - 0.01)));
            let du = sub(f(t1, a), f(t0, a));
            let tt = t.clamp(0.01, 0.97);
            let dv = sub(f(tt, a + 0.05), f(tt, a - 0.05));
            let n = unit(cross(dv, du));
            let c = mul(add(f(tt, a), f(tt, a + std::f32::consts::PI)), 0.5);
            out += dot(n, sub(f(tt, a), c));
            verts.push(Vert { p, n, other: [[0.0; 3]; 2], joint: t, open: 1.0 });
        }
    }
    if out < 0.0 {
        verts.iter_mut().for_each(|v| v.n = mul(v.n, -1.0));
    }
    let mut net = Net { verts, indices: Vec::new() };
    net.weave(0, rows + 1, segs);
    net
}

/// Rod along a smooth line through `path`: place and radius; `flat` is how wide it is for its depth.
fn sweep(path: &[(P, f32)], flat: f32, rows: usize, segs: usize) -> Net {
    let rows4: Vec<[f32; 5]> = path.iter().enumerate().map(|(i, (p, r))| [i as f32, p[0], p[1], p[2], *r]).collect();
    let n = (path.len() - 1) as f32;
    let f = |t: f32, a: f32| {
        let g = |t: f32| { let c = curve(&rows4, t.clamp(0.0, 1.0) * n); ([c[1], c[2], c[3]], c[4].max(1e-4)) };
        let (c, r) = g(t);
        let d = unit(sub(g(t + 0.02).0, g(t - 0.02).0));
        let u = unit(if d[0].abs() > 0.9 { cross(d, [0.0, 1.0, 0.0]) } else { cross(cross(d, [1.0, 0.0, 0.0]), d) });
        let v = cross(d, u);
        add(c, add(mul(u, a.sin() * r * flat), mul(v, a.cos() * r)))
    };
    sheet(rows, segs, &f)
}

pub fn build(k: Beast, q: f32) -> (Vec<f32>, Vec<u16>) {
    let b = body(k);

    let mut m = Maker { out: Vec::new(), indices: Vec::new(), q, tall: b.tall };
    let sp = b.spine();
    let end = sp[sp.len() - 1].2;
    let poll = sp.iter().rev().find(|c| c.1 <= 1.0).unwrap().2;
    let l = &b.look;
    let line: Vec<[f32; 4]> = sp.iter().map(|c| [c.2, c.0[1], c.0[2], c.1]).collect();
    // Rows crowd together on the head
    let (n_body, n_head, cap) = (m.n(38, 8), m.n(30, 6), m.n(7, 2));
    let segs = m.n(44, 8);
    let mut places: Vec<(f32, f32)> = (1..=cap).map(|i| (0.0, 1.5 * (1.0 - (i as f32 - 1.0) / cap as f32))).collect();
    places.extend((0..n_body).map(|i| (poll * i as f32 / n_body as f32, 0.0)));
    places.extend((0..=n_head).map(|i| (mix(poll, end, i as f32 / n_head as f32), 0.0)));
    places.extend((1..=cap).map(|i| (end, -1.55 * i as f32 / cap as f32)));
    let tip = b.head.nose[1] * 0.75 * b.head.len;
    // Rounded off at the poll, so that rows do not cross in the throat
    let bend = |s: f32| mix(0.02, 0.15, smooth(end, mix(poll, end, 0.35), s)).min(0.42 * (end - poll));
    let point = |s: f32| {
        let w = bend(s);
        let c = [-1.0, -0.5, 0.0, 0.5, 1.0].map(|k: f32| curve(&line, (s + k * w).clamp(0.0, end)));
        // Both ends stay where they are
        let keep = smooth(0.0, 0.15, s) * smooth(end, end - 0.05, s);
        let m = |i: usize| mix(c[2][i], c.iter().map(|c| c[i]).sum::<f32>() * 0.2, keep);
        ([0.0, m(1), m(2)], c[2][3])
    };
    // In the bend of the throat the rows turn evenly over a long way, or they would cross
    let along = |s: f32| { let w = 0.03; unit(sub(point((s + w).min(end)).0, point((s - w).max(0.0)).0)) };
    let slant = |d: P| d[1].atan2(d[2]);
    let first = sp.iter().find(|c| c.1 > 0.0).map_or(poll, |c| c.2);
    let (lo, hi) = ((poll - 0.26).max(first - 0.05), mix(poll, end, 0.62));
    let (from, to) = (slant(along(lo)), slant(along(hi)));
    let rings = |_: usize| -> Vec<Ring> {
        places.iter().map(|(s, tilt)| {
            let (c, _) = point(*s);
            let wide = if *s < lo { (lo - s).clamp(0.03, 0.12) } else { 0.03 };
            let d = if (lo..hi).contains(s) {
                let (y, z) = mix(from, to, (s - lo) / (hi - lo)).sin_cos();
                [0.0, y, z]
            } else if *s >= hi { along(*s) } else { unit(sub(point((s + wide).min(end)).0, point((s - wide).max(0.0)).0)) };
            Ring { c, u: [1.0, 0.0, 0.0], v: [0.0, d[2], -d[1]], tilt: *tilt, joint: *s }
        }).collect()
    };
    let (trunk, whole) = (|p: P, _: usize| b.trunk(p), |p: P, _: usize| b.whole(p));
    let mut net = press(&rings, segs, 0.0, &trunk, &whole, 1);
    // Rays across the bend of the throat may miss it and strike something far behind
    for (row, ring) in net.verts.chunks_exact_mut(segs).zip(rings(0)) {
        let mut far: Vec<f32> = row.iter().map(|v| len(sub(v.p, ring.c))).collect();
        far.sort_by(f32::total_cmp);
        let most = far[segs / 2] * 2.0;
        for v in row {
            let d = sub(v.p, ring.c);
            if len(d) > most {
                v.p = add(ring.c, mul(d, most / len(d)));
            }
        }
    }
    let (hb, hn, hl) = (l.hair[0], l.hair[1], l.hair[2]);
    let base = sp.iter().find(|c| c.1 > 0.0).map_or(poll, |c| c.2);
    let mane_at = |p: P, s: f32| -> f32 {
        match k {
            // The front of a bison wears another coat
            Beast::Bison => smooth(-0.02, 0.22, p[2] + (p[1] - 0.6) * 0.2) * smooth(end + 0.02, poll + (end - poll) * 0.55, s),
            Beast::Camel => (smooth(1.02, 1.12, p[1]) * smooth(poll, base, s)).max(smooth(0.03, -0.05, p[1] - 0.62 + (p[2] - 0.6) * 0.2) * smooth(0.42, 0.55, p[2]) * smooth(poll, base, s) * 0.8),
            Beast::Boar => smooth(0.88, 0.99, p[1]) * smooth(-0.35, 0.1, p[2]),
            Beast::Reindeer => smooth(base - 0.05, base + 0.12, s) * smooth(poll + 0.10, poll - 0.02, s),
            _ => 0.0,
        }
    };
    m.put(&net, 1.0, |v| {
        let s = v.joint;
        let u = (s - poll) / (end - poll);
        let past = (len(sub(v.p, yz(b.head.at))) - (len(sub(yz(b.head.at), b.head.place([0.0, 1.0, b.head.nose[2]]))) - tip)).max(0.0);
        let past = if s > end - 1e-4 { past.min(tip) } else { 0.0 };
        let neck = smooth(base - 0.10, base + 0.15, s);
        let hair = mix(mix(hb, hn, neck), hb * 0.30, smooth(0.0, 0.30, u)) * smooth(0.85, 0.30, u);
        let mane = mane_at(v.p, s);
        // Below the chest and at the throat it hangs down
        let joint = if s <= base - 0.06 { 0.0 } else if s < poll { smooth(base - 0.06, poll, s).max((s - base) / (poll - base)).clamp(0.0, 1.0) } else { 1.0 + nods(u) };
        Kind { material: FUR, limb: if joint > 0.0 { NECK } else { TRUNK }, joint, along: s + past + b.torso[0][0], hair: hair * (1.0 + 1.6 * mane), mane }
    });

    // Legs
    let segs = m.n(20, 6);
    for (i, leg) in [&b.fore, &b.hind].into_iter().enumerate() {
        let top = leg.j[0][1];
        let rows = m.n(40, 9);
        let foot = leg.sole * if leg.foot == Foot::Paw { 1.0 } else { 1.3 };
        let rings = |_: usize| -> Vec<Ring> {
            let mut r: Vec<Ring> = (0..m.n(4, 1)).map(|j| Ring::level(leg.middle(top), top).tilted(1.4 * (1.0 - j as f32 / m.n(4, 1) as f32))).collect();
            let down = m.n(8, 3);
            r.extend((0..rows).map(|j| { let y = mix(top, foot, j as f32 / rows as f32); Ring::level(leg.middle(y), y) }));
            r.extend((0..=down).map(|j| { let y = mix(foot, 0.004, j as f32 / down as f32); Ring::level(leg.middle(y), y) }));
            let last = *r.last().unwrap();
            r.extend([last.tilted(-0.9), last.tilted(-1.5)]);
            r
        };
        let field = |p: P, _: usize| leg.field(p);
        let net = press(&rings, segs, 0.0, &field, &whole, 1);
        for side in [-1.0f32, 1.0] {
            let limb = 1.0 + i as f32 * 2.0 + (side > 0.0) as u8 as f32;
            // Under the skin of the trunk where they meet
            let mut net = net.clone();
            for v in &mut net.verts {
                v.p = sub(v.p, mul(v.n, 0.012 * smooth(leg.j[1][1] - 0.02, mix(leg.j[1][1], top, 0.5), v.joint)));
            }
            m.put(&net, side, |v| {
                let y = v.joint;
                let hair = mix(hl, hb, smooth(leg.j[2][1], leg.j[0][1], y)) * smooth(foot * 0.6, foot * 1.8, y);
                let mane = if k == Beast::Bison && i == 0 { smooth(leg.j[2][1] - 0.02, leg.j[1][1], y) } else { 0.0 };
                Kind { material: FUR, limb, joint: leg.joint(y), along: v.p[2], hair: hair * (1.0 + 1.6 * mane), mane }
            });
        }
    }
    let head = &b.head;
    let z0 = b.torso[0][0];
    let on_head = |material: f32, hair: f32, mane: f32| move |_: &Vert| Kind { material, limb: NECK, joint: 2.0, along: poll + z0, hair, mane };
    let by_root = 1.0 + nods(0.17);

    // Eyes
    let e = head.eye;
    let c = head.place(head.by_eye(-0.50));
    let r = e[3] * head.len;
    let n = m.n(12, 5);
    let ball = sheet(n, m.n(14, 5), &|t, a| { let (s, c2) = (t * std::f32::consts::PI).sin_cos(); add(c, [c2 * r, s * a.sin() * r, s * a.cos() * r]) });
    m.both(&ball, on_head(EYE, 0.0, head.gaze[2].max(0.0)));

    // Ears: a leaf rolled up around its middle
    let round = matches!(k, Beast::Bear | Beast::PolarBear | Beast::Lion | Beast::Capybara | Beast::Monkey | Beast::Hippo);
    let g = head.ear;
    let (root, long, wide) = (head.place([g[0], g[1], g[2]]), g[6] * head.len, g[7] * head.len);
    let up = unit(add([g[3], 0.0, 0.0], add(mul(head.above(), g[4]), mul(head.ahead(), g[5]))));
    let front = unit(sub(head.ahead(), mul(up, dot(head.ahead(), up))));
    let front = unit(add(front, [if round { 0.45 } else { 0.80 }, 0.0, 0.0]));
    let front = unit(sub(front, mul(up, dot(front, up))));
    let aside = cross(up, front);
    if k != Beast::Elephant {
        let ear = sheet(m.n(12, 4), m.n(14, 6), &|t, a| {
            let w = wide * if round { (1.0 - (t * 1.12 - 0.12).max(0.0).powf(2.6)).max(0.0).sqrt() } else { (t * 1.5 + 0.35).min(1.0) * (1.0 - t.powf(2.4)).max(0.0).powf(0.75) };
            let (s, c) = a.sin_cos();
            let cup = wide * if round { 0.4 } else { 0.75 } * (1.0 - t * 0.5);
            let thin = wide * if round { 0.34 } else { 0.13 } * (1.0 - t * 0.6);
            add(root, add(mul(up, t * long), add(mul(aside, s * w), mul(front, cup * s * s * (w / wide).powi(2) - cup * 0.5 + c * thin))))
        });
        m.both(&ear, |v| {
Kind { material: EAR, limb: NECK, joint: by_root, along: poll + z0, hair: hb * if round { 0.6 } else { 0.3 }, mane: dot(v.n, front) }
        });
    }

    // Tail
    let t: Vec<(P, f32)> = b.tail.iter().map(|t| ([0.0, t[1], t[0]], t[2])).collect();
    if t.len() > 1 {
        let net = sweep(&t, 1.0, m.n(18, 5), m.n(12, 5));
        let bushy = matches!(k, Beast::Horse | Beast::Fox | Beast::Wolf | Beast::Zebra | Beast::Lion | Beast::Giraffe | Beast::Camel | Beast::Bison | Beast::Elephant);
        let tuft = |s: f32| match k { Beast::Horse => 1.0, Beast::Fox | Beast::Wolf => smooth(0.72, 0.86, s), _ if bushy => smooth(0.62, 0.74, s), _ => 0.0 };
        let long = match k { Beast::Horse => 0.05, Beast::Fox => 0.045, Beast::Wolf => 0.05, _ => 0.02 };
        m.put(&net, 1.0, |v| Kind { material: if tuft(v.joint) > 0.5 { MANE } else { FUR }, limb: TAIL, joint: v.joint, along: b.torso[0][0] - v.joint * 0.4, hair: mix(hb * 0.6, long, if matches!(k, Beast::Fox | Beast::Wolf) { smooth(0.0, 0.3, v.joint) } else { tuft(v.joint) }), mane: tuft(v.joint) });
    }
    extras(k, &b, &mut m, poll);
    (m.out, m.indices)
}

/// Horns, manes and whatever else only some have.
fn extras(k: Beast, b: &Body, m: &mut Maker, poll: f32) {
    use Beast::*;
    let h = &b.head;
    let z0 = b.torso[0][0];
    let on_head = |material: f32, hair: f32, mane: f32| move |_: &Vert| Kind { material, limb: NECK, joint: 2.0, along: poll + z0, hair, mane };
    let horn = |m: &mut Maker, pts: &[[f32; 4]], flat: f32, material: f32| {
        // Given aside, up and ahead of the root on the head, in heights of the withers
        let path: Vec<(P, f32)> = pts.iter().map(|p| ([p[0], p[1], p[2]], p[3])).collect();
        let net = sweep(&path, flat, m.n(4 * pts.len(), 2 * pts.len() - 2), m.n(10, 4));
        let joint = if material == IVORY { 2.0 } else { 1.0 + nods(0.17) };
        // Ringed, black and smooth, or like bone
        let sort = match k { Antelope | Ibex => 1.0, Bison => 2.0, _ => 0.0 };
        m.both(&net, |v| Kind { material, limb: NECK, joint, along: v.joint, hair: 0.0, mane: sort });
    };
    let on = |q: [f32; 3], d: [f32; 3]| { let p = h.place(q); [p[0] + d[0], p[1] + d[1], p[2] + d[2]] };
    let antler = |m: &mut Maker, beam: &[[f32; 3]], r: f32, tines: &[(usize, [f32; 3])]| {
        let root = [0.055, 0.16, h.skull[1] * 0.85];
        let pts: Vec<[f32; 4]> = beam.iter().enumerate().map(|(i, d)| { let p = on(root, *d); [p[0], p[1], p[2], r * (1.0 - 0.62 * i as f32 / (beam.len() - 1) as f32)] }).collect();
        horn(m, &pts, 1.0, HORN);
        for (i, d) in tines {
            let a = pts[*i];
            let e = [a[0] + d[0], a[1] + d[1], a[2] + d[2]];
            let mid = [(a[0] + e[0]) * 0.5 + 0.012, (a[1] + e[1]) * 0.5 - 0.015, (a[2] + e[2]) * 0.5 + 0.006];
            horn(m, &[[a[0], a[1], a[2], a[3] * 0.8], [mid[0], mid[1], mid[2], a[3] * 0.62], [e[0], e[1], e[2], 0.0015]], 1.0, HORN);
        }
    };
    // A crest along the back of the neck: `high` above it, falling to one side by `fall`
    let crest = |m: &mut Maker, high: f32, fall: f32, thick: f32, hair: f32, from: f32| {
        let n = &b.neck;
        let last = n.len() - 1;
        let line: Vec<[f32; 5]> = n.iter().enumerate().map(|(i, r)| {
            let (a, c) = (n[i.saturating_sub(1)], n[(i + 1).min(last)]);
            let d = unit([0.0, c[1] - a[1], c[0] - a[0]]);
            // Out of the neck, up and back
            [i as f32 / last as f32, r[1] + d[2] * r[3] * 0.80, r[0] - d[1] * r[3] * 0.80, d[2], -d[1]]
        }).collect();
        let net = sheet(m.n(26, 6), m.n(14, 6), &|t, a| {
            let c = curve(&line, mix(from, 1.06, t).min(1.0));
            let more = (mix(from, 1.06, t) - 1.0).max(0.0) * 0.6;
            let (s, co) = a.sin_cos();
            let g = (t * (1.0 - t) * 4.0).max(0.0).powf(0.35);
            let up = (co * 0.5 + 0.5) * high * g;
            let over = fall * (co * 0.5 + 0.5);
            let q = over.clamp(0.0, 2.2);
            // Rolls over the crest and hangs down the side
            let (dx, dy) = if fall > 0.0 { (0.035 + up * 0.55 * q.sin() * 0.55, up * (q.cos() * 0.55 + 0.05) - up * 0.42 * (co * 0.5 + 0.5)) } else { (0.0, up) };
            [dx + s * thick * g, c[1] + c[3] * dy + more * 0.2, c[2] + c[4] * dy + more]
        });
        let base = b.spine().iter().find(|c| c.1 > 0.0).map_or(poll, |c| c.2);
        m.put(&net, 1.0, |v| { let t = mix(from, 1.0, v.joint); Kind { material: MANE, limb: NECK, joint: t, along: mix(base, poll, t) + z0, hair, mane: 1.0 } });
    };
    // Long hair laid over the crest and down one side of the neck, as far as `down` (rad) around it
    let drape = |m: &mut Maker, from: f32, down: f32, thick: f32, hair: f32| {
        let n = &b.neck;
        let last = n.len() - 1;
        let line: Vec<[f32; 5]> = n.iter().enumerate().map(|(i, r)| {
            let (a, c) = (n[i.saturating_sub(1)], n[(i + 1).min(last)]);
            let d = unit([0.0, c[1] - a[1], c[0] - a[0]]);
            [i as f32 / last as f32, r[0], r[1], d[2], -d[1]]
        }).collect();
        let net = sheet(m.n(40, 8), m.n(16, 6), &|t, a| {
            let c = curve(&line, mix(from, 1.0, t));
            let (s, co) = a.sin_cos();
            let edge = down * (0.90 + 0.07 * (t * 11.0).sin() + 0.03 * (t * 29.0 + 1.0).sin()) * (0.55 + 0.45 * (t * (1.0 - t) * 4.0).max(0.0).sqrt());
            let f = mix(-0.35, edge, 0.5 - 0.5 * co);
            let (up, x) = (f.cos(), f.sin());
            let d = unit([x * 0.55, up * c[3], up * c[4]]);
            let o = [0.0, c[2], c[1]];
            let mut l = 0.03;
            for _ in 0..12 {
                l -= b.trunk(add(o, mul(d, l))) * 0.9;
            }
            let lock_ = 0.75 + 0.25 * (t * 74.0 + f * 2.0).sin();
            add(o, mul(d, l + 0.004 + (s * 0.5 + 0.5) * thick * lock_ * (1.0 - 0.6 * (0.5 - 0.5 * co))))
        });
        let base = b.spine().iter().find(|c| c.1 > 0.0).map_or(poll, |c| c.2);
        m.put(&net, 1.0, |v| { let t = mix(from, 1.0, v.joint); Kind { material: MANE, limb: NECK, joint: t, along: mix(base, poll, t) + z0, hair, mane: 1.0 } });
    };
    match k {
        Horse => {
            drape(m, 0.05, 1.55, 0.016, 0.030);
            // Forelock
            let p = [on([0.0, 0.06, h.skull[1]], [0.0, 0.0, 0.0]), on([0.0, 0.22, h.skull[1] * 1.06], [0.0; 3]), on([0.015, 0.42, h.face[1] * 1.1], [0.0; 3])];
            let net = sweep(&[(p[0], 0.030), (p[1], 0.026), (p[2], 0.004)], 0.45, m.n(8, 3), m.n(10, 4));
            m.put(&net, 1.0, on_head(MANE, 0.022, 1.0));
        }
        Zebra => crest(m, 0.105, 0.0, 0.020, 0.022, 0.0),
        Giraffe => {
            crest(m, 0.035, 0.0, 0.010, 0.030, 0.0);
            let r = on([0.055, 0.17, h.skull[1] * 0.9], [0.0; 3]);
            horn(m, &[[r[0], r[1], r[2], 0.013], [r[0] + 0.004, r[1] + 0.030, r[2] - 0.010, 0.0085], [r[0] + 0.006, r[1] + 0.055, r[2] - 0.018, 0.0105], [r[0] + 0.006, r[1] + 0.064, r[2] - 0.021, 0.003]], 1.0, HIDE);
        }
        Antelope => {
            let r = on([0.10, 0.20, h.skull[1] * 0.85], [0.0; 3]);
            horn(m, &[[r[0], r[1], r[2], 0.026], [r[0] + 0.03, r[1] + 0.14, r[2] - 0.05, 0.022], [r[0] + 0.085, r[1] + 0.28, r[2] - 0.09, 0.016], [r[0] + 0.075, r[1] + 0.40, r[2] - 0.05, 0.009], [r[0] + 0.045, r[1] + 0.47, r[2] - 0.01, 0.002]], 1.0, HORN);
        }
        Ibex => {
            let r = on([0.085, 0.17, h.skull[1] * 0.80], [0.0; 3]);
            horn(m, &[[r[0], r[1], r[2], 0.040], [r[0] + 0.03, r[1] + 0.20, r[2] + 0.01, 0.038], [r[0] + 0.075, r[1] + 0.40, r[2] - 0.10, 0.032], [r[0] + 0.12, r[1] + 0.48, r[2] - 0.30, 0.024], [r[0] + 0.155, r[1] + 0.42, r[2] - 0.47, 0.014], [r[0] + 0.165, r[1] + 0.33, r[2] - 0.55, 0.003]], 0.72, HORN);
            let c = on([0.0, 0.70, h.nose[2] - h.nose[1] * 1.05], [0.0; 3]);
            let net = sweep(&[(add(c, [0.0, 0.02, 0.0]), 0.022), (add(c, [0.0, -0.05, -0.006]), 0.018), (add(c, [0.0, -0.13, -0.012]), 0.004)], 0.7, m.n(8, 3), m.n(8, 4));
            m.put(&net, 1.0, on_head(MANE, 0.020, 1.0));
        }
        Deer => antler(m, &[[0.0, 0.0, 0.0], [0.05, 0.12, -0.10], [0.15, 0.30, -0.16], [0.21, 0.48, -0.10], [0.19, 0.62, 0.0]], 0.020, &[(0, [0.02, 0.09, 0.16]), (1, [0.01, 0.10, 0.16]), (2, [0.02, 0.13, 0.14]), (3, [0.07, 0.10, -0.10])]),
        Reindeer => antler(m, &[[0.0, 0.0, 0.0], [0.05, 0.10, -0.14], [0.17, 0.28, -0.27], [0.27, 0.50, -0.22], [0.28, 0.70, -0.04], [0.23, 0.80, 0.10]], 0.021, &[(0, [-0.02, 0.04, 0.24]), (1, [0.03, 0.13, 0.20]), (2, [0.02, 0.05, -0.15]), (3, [0.03, 0.15, -0.13]), (4, [0.04, 0.14, -0.08])]),
        Moose => {
            let r = on([0.12, 0.16, h.skull[1] * 0.6], [0.0; 3]);
            horn(m, &[[r[0] - 0.03, r[1], r[2], 0.024], [r[0] + 0.05, r[1] + 0.030, r[2] - 0.01, 0.022], [r[0] + 0.115, r[1] + 0.105, r[2] - 0.03, 0.024], [r[0] + 0.20, r[1] + 0.150, r[2] - 0.05, 0.016]], 1.0, HORN);
            // The shovel: a bowl with points along its rim
            let c = [r[0] + 0.29, r[1] + 0.185, r[2] - 0.05];
            let net = sheet(m.n(9, 4), m.n(44, 16), &|t, a| {
                let s = (t * std::f32::consts::PI).sin();
                let edge = 1.0 + 0.34 * (0.5 + 0.5 * (a * 8.0).cos()).powf(1.6) * (0.5 + 0.5 * (a - 0.5).cos()).powf(0.4);
                let (x, z) = (a.cos() * s * edge * 0.17, a.sin() * s * edge * 0.185);
                let thin = (t * std::f32::consts::PI).cos() * 0.011 * s.max(0.35);
                let bowl = (x * x + z * z) * 1.9 + x * 0.55;
                [c[0] + x, c[1] + bowl + thin, c[2] + z]
            });
            m.both(&net, |_| Kind { material: HORN, limb: NECK, joint: 1.0 + nods(0.17), along: 0.5, hair: 0.0, mane: 0.0 });
            // Bell of skin below the throat
            let p = h.place([0.0, 0.22, -h.skull[1] * 1.2]);
            let net = sweep(&[(add(p, [0.0, 0.05, 0.0]), 0.030), (add(p, [0.0, -0.05, 0.005]), 0.024), (add(p, [0.0, -0.14, 0.0]), 0.006)], 0.55, m.n(8, 3), m.n(8, 4));
            m.put(&net, 1.0, on_head(FUR, 0.03, 0.0));
        }
        Rhino => {
            let c = h.place([0.0, 0.86, h.nose[2] + h.nose[1] * 0.75]);
            let u = h.above();
            let f = h.ahead();
            let at = |a: f32, z: f32| add(c, add(mul(u, a), mul(f, z)));
            let net = sweep(&[(at(-0.02, 0.0), 0.062), (at(0.08, 0.030), 0.046), (at(0.20, 0.035), 0.028), (at(0.34, -0.02), 0.004)], 0.85, m.n(14, 5), m.n(14, 5));
            m.put(&net, 1.0, on_head(HORN, 0.0, 0.0));
            let c = h.place([0.0, 0.62, h.face[2] + h.face[1] * 0.85]);
            let net = sweep(&[(c, 0.050), (add(c, mul(u, 0.06)), 0.032), (add(c, add(mul(u, 0.13), mul(f, -0.012))), 0.004)], 0.85, m.n(9, 4), m.n(12, 5));
            m.put(&net, 1.0, on_head(HORN, 0.0, 0.0));
        }
        Bison => {
            let r = on([h.skull[0] * 0.80, 0.14, h.skull[1] * 0.55], [0.0; 3]);
            horn(m, &[[r[0], r[1], r[2], 0.034], [r[0] + 0.075, r[1] + 0.012, r[2] + 0.01, 0.031], [r[0] + 0.115, r[1] + 0.075, r[2] + 0.02, 0.021], [r[0] + 0.095, r[1] + 0.145, r[2] + 0.02, 0.003]], 1.0, HORN);
            let p = h.place([0.0, 0.62, h.face[2] - h.face[1] * 0.9]);
            let net = sweep(&[(add(p, [0.0, 0.05, -0.06]), 0.075), (add(p, [0.0, -0.05, -0.07]), 0.060), (add(p, [0.0, -0.15, -0.07]), 0.010)], 0.75, m.n(10, 4), m.n(12, 5));
            m.put(&net, 1.0, on_head(MANE, 0.055, 1.0));
        }
        Boar => {
            let r = on([h.nose[0] * 0.95, 0.76, h.nose[2] - h.nose[1] * 0.45], [0.0; 3]);
            horn(m, &[[r[0] - 0.01, r[1] - 0.01, r[2], 0.012], [r[0] + 0.022, r[1] + 0.02, r[2] + 0.012, 0.010], [r[0] + 0.026, r[1] + 0.065, r[2] - 0.004, 0.002]], 1.0, IVORY);
        }
        Lion => {
            let (c, chest) = (add(yz(h.at), [0.0, 0.0, -0.115]), [0.0, 0.62, 0.40]);
            let f = |p: P, _: usize| {
                let d = join(egg(p, add(c, [0.0, 0.02, 0.045]), [0.225, 0.262, 0.165]), blade(p, c, chest, [0.180, 0.195], [0.145, 0.165]), 0.10);
                d + 0.012 * ((p[1] * 41.0 + p[0] * 23.0).sin() * (p[2] * 37.0 - p[1] * 19.0).sin())
            };
            let mid = mix3(c, chest, 0.42);
            let rows = m.n(24, 7);
            let net = press(&|_| globe(mid, rows, 1.0), m.n(34, 9), 0.0, &f, &f, 1);
            m.put(&net, 1.0, |v| { let j = smooth(0.62, h.at[1], v.p[1]) * 1.0; Kind { material: MANE, limb: NECK, joint: j, along: poll + z0, hair: 0.085, mane: 0.90 + 0.10 * smooth(0.02, -0.12, v.p[2] - h.at[0]) } });
        }
        Elephant => {
            // Trunk
            let s = h.place([0.0, 0.70, h.nose[2]]);
            let p = [(s, 0.105), (add(s, [0.0, -0.12, 0.075]), 0.082), (add(s, [0.0, -0.28, 0.095]), 0.062), (add(s, [0.0, -0.44, 0.070]), 0.047), (add(s, [0.0, -0.56, 0.055]), 0.038), (add(s, [0.0, -0.62, 0.105]), 0.031), (add(s, [0.0, -0.60, 0.150]), 0.026)];
            let net = sweep(&p, 1.0, m.n(44, 9), m.n(18, 6));
            m.put(&net, 1.0, |v| Kind { material: HIDE, limb: NOSE, joint: v.joint, along: v.joint, hair: 0.0, mane: 0.0 });
            let r = on([h.nose[0] * 0.95, 0.66, h.nose[2] - h.nose[1] * 0.4], [0.0; 3]);
            horn(m, &[[r[0] - 0.01, r[1] + 0.03, r[2] - 0.04, 0.028], [r[0] + 0.035, r[1] - 0.09, r[2] + 0.06, 0.026], [r[0] + 0.055, r[1] - 0.16, r[2] + 0.19, 0.020], [r[0] + 0.035, r[1] - 0.14, r[2] + 0.31, 0.010], [r[0] + 0.015, r[1] - 0.10, r[2] + 0.37, 0.002]], 1.0, IVORY);
            // Ears: sheets that hang from the back of the skull
            let e = h.place([h.skull[0] * 0.86, 0.16, h.skull[1] * 0.42]);
            let net = sheet(m.n(12, 5), m.n(36, 12), &|t, a| {
                let s = (t * std::f32::consts::PI).sin();
                let (ca, sa) = (a.cos(), a.sin());
                // Broad above, pointed below
                let w = 0.205 * (1.0 - 0.30 * smooth(0.2, -1.0, sa)) * (1.0 + 0.10 * (a * 3.0).sin());
                let q = [ca * w * s, sa * 0.260 * s];
                let back = 0.190 + q[0];
                let fold = 0.008 * (q[1] * 34.0 + q[0] * 20.0).sin() * smooth(0.02, 0.2, back);
                let thin = (t * std::f32::consts::PI).cos() * 0.007;
                [e[0] + 0.015 + back * (0.95 - 0.90 * back) + fold + thin * 0.9, e[1] - 0.150 + q[1], e[2] + 0.02 - back * 0.80 + thin * 0.4]
            });
            m.both(&net, |v| Kind { material: HIDE, limb: NECK, joint: 2.0, along: poll + z0, hair: 0.0, mane: smooth(e[0] + 0.02, e[0] + 0.18, v.p[0]) });
        }
        _ => {}
    }
}

// ------------------------------------------------------------------------------------------------------ measures

const DARK: P = [0.045, 0.035, 0.030];

/// Legs of a hoofed animal: where they stand, heights of elbow, hip, stifle, knee and hock, thickness.
#[allow(clippy::too_many_arguments)]
fn hooves(zf: f32, zh: f32, [elbow, hip, stifle, knee, hock]: [f32; 5], x: [f32; 2], k: f32, sole: f32, foot: Foot) -> (Leg, Leg) {
    let q = |a: [[f32; 2]; 5]| a.map(|r| r.map(|v| v * k));
    let fore = Leg {
        j: [[zf + 0.045, elbow + 0.24, x[0] * 0.80], [zf - 0.030, elbow, x[0]], [zf + 0.006, knee, x[0] * 0.92], [zf + 0.002, 0.115, x[0] * 0.86], [zf + 0.058, 0.0, x[0] * 0.86]],
        r: q([[0.075, 0.135], [0.060, 0.092], [0.036, 0.042], [0.028, 0.034], [0.03, 0.03]]), calf: 1.0, foot, sole,
    };
    let hind = Leg {
        j: [[zh + 0.075, hip, x[1] * 0.75], [zh + 0.170, stifle, x[1]], [zh - 0.075, hock, x[1] * 0.92], [zh - 0.035, 0.120, x[1] * 0.88], [zh + 0.022, 0.0, x[1] * 0.88]],
        r: q([[0.085, 0.165], [0.068, 0.110], [0.032, 0.046], [0.028, 0.035], [0.03, 0.03]]), calf: 1.0, foot, sole,
    };
    (fore, hind)
}

/// Legs of a hunter: on its toes with a low wrist, or flat on its feet if `flat`.
fn paws(zf: f32, zh: f32, [elbow, hip, stifle]: [f32; 3], x: [f32; 2], k: f32, sole: f32, flat: bool) -> (Leg, Leg) {
    let q = |a: [[f32; 2]; 5]| a.map(|r| r.map(|v| v * k));
    let (wrist, hock, low) = if flat { (0.150, 0.170, 0.070) } else { (0.190, 0.270, 0.075) };
    let fore = Leg {
        j: [[zf + 0.050, elbow + 0.24, x[0] * 0.80], [zf - 0.040, elbow, x[0]], [zf + 0.0, wrist, x[0] * 0.94], [zf + 0.022, low, x[0] * 0.92], [zf + 0.075, 0.0, x[0] * 0.92]],
        r: q([[0.080, 0.130], [0.064, 0.085], [0.043, 0.047], [0.042, 0.040], [0.04, 0.04]]), calf: 1.02, foot: Foot::Paw, sole,
    };
    let back = if flat { 0.045 } else { 0.125 };
    let hind = Leg {
        j: [[zh + 0.060, hip, x[1] * 0.75], [zh + if flat { 0.110 } else { 0.165 }, stifle, x[1]], [zh - back, hock, x[1] * 0.94], [zh - back * if flat { 0.25 } else { 0.55 }, low, x[1] * 0.92], [zh + if flat { 0.075 } else { 0.0 }, 0.0, x[1] * 0.92]],
        r: q([[0.090, 0.160], [0.072, 0.105], [0.037, 0.048], [0.038, 0.038], [0.04, 0.04]]), calf: 1.02, foot: Foot::Paw, sole,
    };
    (fore, hind)
}

fn body(k: Beast) -> Body {
    use Beast::*;
    let look = Look { coat: [0.30, 0.17, 0.08], belly: [0.36, 0.24, 0.14], sock: DARK, muzzle: DARK, mane: DARK, hair: [0.006, 0.006, 0.003], pattern: 0.0, under: -0.35, socks: 0.0, grazes: true, gait: 0.0 };
    let long = Head { at: [0.70, 1.20], nod: 0.86, len: 0.42, skull: [0.170, 0.165], face: [0.105, 0.135, -0.055], nose: [0.092, 0.098, -0.085], cheek: [0.17, 0.17], eye: [0.155, 0.35, 0.055, 0.040], ear: [0.085, 0.05, 0.150, 0.25, 1.0, -0.10, 0.27, 0.085], gaze: [1.0, 0.0, 0.0] };
    let horse_torso = vec![[-0.52, 0.80, 0.10, 0.075], [-0.45, 0.80, 0.175, 0.150], [-0.32, 0.795, 0.215, 0.195], [-0.14, 0.760, 0.213, 0.190], [0.04, 0.737, 0.230, 0.205], [0.20, 0.732, 0.252, 0.185], [0.34, 0.745, 0.225, 0.150], [0.45, 0.725, 0.165, 0.110]];
    let (fore, hind) = hooves(0.27, -0.36, [0.56, 0.80, 0.60, 0.315, 0.375], [0.115, 0.115], 0.92, 0.043, Foot::Hoof);
    let horse = Body {
        tall: 1.55, torso: horse_torso, lumps: vec![[0.07, 0.70, 0.44, 0.075, 0.090, 0.06]],
        neck: vec![[0.28, 0.80, 0.095, 0.215], [0.44, 0.95, 0.080, 0.155], [0.58, 1.09, 0.060, 0.102], [0.69, 1.19, 0.050, 0.070]],
        head: long, fore, hind, tail: vec![[-0.50, 0.90, 0.030], [-0.58, 0.86, 0.042], [-0.63, 0.68, 0.058], [-0.62, 0.45, 0.055], [-0.60, 0.25, 0.010]], look,
    };
    // Slender ruminants
    let (fore, hind) = hooves(0.27, -0.36, [0.57, 0.84, 0.62, 0.330, 0.410], [0.090, 0.090], 0.80, 0.030, Foot::Cloven);
    let deer = Body {
        tall: 1.12,
        torso: vec![[-0.53, 0.83, 0.075, 0.055], [-0.46, 0.83, 0.150, 0.115], [-0.32, 0.825, 0.190, 0.150], [-0.14, 0.785, 0.190, 0.160], [0.04, 0.760, 0.210, 0.170], [0.20, 0.755, 0.220, 0.155], [0.33, 0.765, 0.195, 0.120], [0.43, 0.755, 0.120, 0.080]],
        lumps: vec![],
        neck: vec![[0.28, 0.86, 0.075, 0.145], [0.40, 1.00, 0.062, 0.105], [0.50, 1.16, 0.052, 0.080], [0.57, 1.28, 0.046, 0.064]],
        head: Head { at: [0.575, 1.30], nod: 0.52, len: 0.335, skull: [0.180, 0.180], face: [0.105, 0.125, -0.055], nose: [0.075, 0.080, -0.090], cheek: [0.16, 0.15], eye: [0.165, 0.36, 0.045, 0.045], ear: [0.120, 0.06, 0.110, 0.85, 0.75, -0.15, 0.50, 0.130], gaze: [1.0, 0.0, 0.0] },
        fore, hind, tail: vec![[-0.52, 0.90, 0.030], [-0.57, 0.86, 0.032], [-0.585, 0.78, 0.024], [-0.58, 0.72, 0.004]],
        look: Look { coat: [0.40, 0.20, 0.085], belly: [0.62, 0.50, 0.37], sock: [0.25, 0.145, 0.080], muzzle: [0.050, 0.040, 0.036], hair: [0.010, 0.016, 0.005], under: -0.30, socks: 0.35, ..horse.look.clone() },
    };
    // Heavy ones on pillars
    let (fore, hind) = hooves(0.38, -0.50, [0.42, 0.66, 0.44, 0.225, 0.255], [0.175, 0.175], 1.75, 0.082, Foot::Pad);
    let heavy = Body {
        tall: 1.75,
        torso: vec![[-0.80, 0.62, 0.13, 0.10], [-0.70, 0.62, 0.255, 0.215], [-0.50, 0.60, 0.330, 0.295], [-0.20, 0.555, 0.350, 0.340], [0.10, 0.555, 0.355, 0.340], [0.35, 0.600, 0.360, 0.290], [0.55, 0.630, 0.300, 0.220], [0.68, 0.620, 0.200, 0.150]],
        lumps: vec![],
        neck: vec![[0.50, 0.70, 0.200, 0.280], [0.66, 0.66, 0.175, 0.225], [0.80, 0.64, 0.150, 0.175]],
        head: Head { at: [0.80, 0.68], nod: 0.55, len: 0.52, skull: [0.255, 0.265], face: [0.195, 0.215, -0.070], nose: [0.175, 0.185, -0.075], cheek: [0.21, 0.18], eye: [0.200, 0.46, 0.055, 0.024], ear: [0.150, 0.02, 0.185, 0.35, 1.0, -0.05, 0.25, 0.095], gaze: [1.0, 0.0, 0.0] },
        fore, hind, tail: vec![[-0.79, 0.74, 0.030], [-0.84, 0.62, 0.022], [-0.84, 0.44, 0.018], [-0.83, 0.34, 0.022], [-0.83, 0.28, 0.004]],
        look: Look { coat: [0.27, 0.245, 0.225], belly: [0.22, 0.195, 0.180], sock: [0.20, 0.18, 0.165], muzzle: [0.21, 0.19, 0.175], hair: [0.0; 3], pattern: 3.0, under: -0.5, socks: 0.1, gait: 2.0, ..horse.look.clone() },
    };
    // Dogs
    let (fore, hind) = paws(0.29, -0.40, [0.53, 0.80, 0.56], [0.090, 0.090], 0.72, 0.050, false);
    let wolf = Body {
        tall: 0.80,
        torso: vec![[-0.60, 0.80, 0.070, 0.055], [-0.52, 0.80, 0.135, 0.115], [-0.36, 0.800, 0.170, 0.145], [-0.16, 0.770, 0.165, 0.140], [0.04, 0.730, 0.210, 0.160], [0.22, 0.720, 0.245, 0.165], [0.36, 0.740, 0.220, 0.135], [0.47, 0.735, 0.140, 0.090]],
        lumps: vec![],
        neck: vec![[0.32, 0.84, 0.105, 0.170], [0.46, 0.93, 0.095, 0.135], [0.58, 1.00, 0.080, 0.105]],
        head: Head { at: [0.565, 1.02], nod: 0.30, len: 0.34, skull: [0.235, 0.215], face: [0.125, 0.140, -0.065], nose: [0.086, 0.098, -0.088], cheek: [0.24, 0.16], eye: [0.110, 0.46, 0.085, 0.044], ear: [0.125, 0.10, 0.155, 0.20, 1.0, -0.05, 0.34, 0.120], gaze: [1.0, 0.0, 0.0] },
        fore, hind, tail: vec![[-0.59, 0.87, 0.045], [-0.70, 0.80, 0.062], [-0.80, 0.66, 0.078], [-0.85, 0.50, 0.065], [-0.86, 0.40, 0.012]],
        look: Look { coat: [0.20, 0.170, 0.135], belly: [0.50, 0.45, 0.38], sock: [0.36, 0.295, 0.215], muzzle: [0.040, 0.036, 0.034], mane: [0.060, 0.054, 0.050], hair: [0.030, 0.050, 0.010], pattern: 5.0, under: -0.15, socks: 0.42, grazes: false, ..horse.look.clone() },
    };
    let (fore, hind) = paws(0.40, -0.52, [0.52, 0.76, 0.47], [0.150, 0.150], 1.25, 0.098, true);
    let bear = Body {
        tall: 1.10,
        torso: vec![[-0.78, 0.66, 0.110, 0.095], [-0.68, 0.68, 0.225, 0.195], [-0.48, 0.700, 0.265, 0.250], [-0.20, 0.680, 0.270, 0.270], [0.08, 0.680, 0.285, 0.270], [0.30, 0.705, 0.300, 0.245], [0.48, 0.690, 0.260, 0.200], [0.62, 0.670, 0.160, 0.130]],
        lumps: vec![[0.0, 0.90, 0.32, 0.14, 0.12, 0.18]],
        neck: vec![[0.44, 0.76, 0.180, 0.235], [0.62, 0.80, 0.155, 0.185], [0.77, 0.82, 0.130, 0.150]],
        head: Head { at: [0.755, 0.850], nod: 0.30, len: 0.46, skull: [0.340, 0.320], face: [0.185, 0.170, -0.110], nose: [0.115, 0.112, -0.120], cheek: [0.30, 0.21], eye: [0.140, 0.50, 0.070, 0.031], ear: [0.235, 0.10, 0.225, 0.45, 1.0, 0.0, 0.20, 0.150], gaze: [1.0, 0.0, 0.0] },
        fore, hind, tail: vec![[-0.77, 0.74, 0.035], [-0.82, 0.70, 0.030], [-0.84, 0.66, 0.006]],
        look: Look { coat: [0.150, 0.080, 0.040], belly: [0.105, 0.056, 0.030], sock: [0.075, 0.042, 0.026], muzzle: [0.030, 0.026, 0.025], mane: [0.26, 0.17, 0.10], hair: [0.050, 0.055, 0.028], pattern: 6.0, under: -0.55, socks: 0.42, gait: 0.0, ..horse.look.clone() },
    };

    let mut b = match k {
        Horse => horse,
        Zebra => {
            let mut b = Body { tall: 1.36, ..horse };
            b.neck = vec![[0.27, 0.83, 0.095, 0.195], [0.43, 0.96, 0.084, 0.155], [0.56, 1.09, 0.070, 0.120], [0.65, 1.17, 0.058, 0.090]];
            b.head = Head { at: [0.66, 1.18], len: 0.44, nod: 0.80, ear: [0.095, 0.04, 0.150, 0.30, 1.0, -0.10, 0.34, 0.110], ..b.head };
            b.tail = vec![[-0.50, 0.90, 0.028], [-0.57, 0.80, 0.020], [-0.58, 0.62, 0.016], [-0.58, 0.48, 0.030], [-0.575, 0.34, 0.030], [-0.57, 0.24, 0.005]];
            b.look = Look { coat: [0.80, 0.78, 0.73], belly: [0.84, 0.82, 0.78], sock: DARK, muzzle: [0.035, 0.030, 0.030], mane: [0.032, 0.030, 0.032], hair: [0.006, 0.006, 0.003], pattern: 1.0, ..b.look };
            b
        }
        Giraffe => {
            let (fore, hind) = hooves(0.21, -0.24, [0.60, 0.74, 0.575, 0.325, 0.345], [0.075, 0.070], 0.66, 0.036, Foot::Cloven);
            Body {
                tall: 3.0,
                torso: vec![[-0.36, 0.74, 0.055, 0.045], [-0.31, 0.745, 0.110, 0.090], [-0.20, 0.755, 0.140, 0.112], [-0.06, 0.755, 0.158, 0.124], [0.08, 0.770, 0.180, 0.126], [0.18, 0.795, 0.185, 0.112], [0.26, 0.810, 0.150, 0.088], [0.31, 0.810, 0.095, 0.060]],
                lumps: vec![],
                neck: vec![[0.18, 0.89, 0.075, 0.140], [0.28, 1.04, 0.056, 0.092], [0.39, 1.25, 0.042, 0.064], [0.49, 1.46, 0.036, 0.050], [0.545, 1.58, 0.033, 0.042]],
                head: Head { at: [0.540, 1.60], nod: 0.42, len: 0.205, skull: [0.170, 0.185], face: [0.105, 0.125, -0.055], nose: [0.090, 0.080, -0.085], cheek: [0.16, 0.14], eye: [0.165, 0.37, 0.045, 0.045], ear: [0.135, 0.05, 0.100, 0.95, 0.45, -0.15, 0.42, 0.105], gaze: [1.0, 0.0, 0.0] },
                fore, hind, tail: vec![[-0.355, 0.80, 0.016], [-0.39, 0.72, 0.011], [-0.395, 0.58, 0.007], [-0.39, 0.46, 0.012], [-0.388, 0.36, 0.015], [-0.386, 0.28, 0.003]],
                look: Look { coat: [0.36, 0.165, 0.060], belly: [0.72, 0.58, 0.38], sock: [0.72, 0.58, 0.39], muzzle: [0.40, 0.28, 0.18], mane: [0.24, 0.105, 0.045], hair: [0.008, 0.008, 0.004], pattern: 2.0, under: -0.5, socks: 0.20, grazes: false, ..deer.look },
            }
        }
        Elephant => {
            let (fore, hind) = hooves(0.27, -0.33, [0.44, 0.68, 0.44, 0.235, 0.235], [0.135, 0.130], 1.45, 0.080, Foot::Pad);
            let mut b = Body {
                tall: 3.0,
                torso: vec![[-0.53, 0.66, 0.110, 0.090], [-0.47, 0.67, 0.215, 0.180], [-0.33, 0.680, 0.270, 0.240], [-0.12, 0.655, 0.300, 0.275], [0.08, 0.655, 0.305, 0.270], [0.25, 0.685, 0.290, 0.225], [0.36, 0.700, 0.235, 0.165], [0.44, 0.700, 0.150, 0.110]],
                lumps: vec![],
                neck: vec![[0.32, 0.79, 0.150, 0.205], [0.42, 0.82, 0.140, 0.185], [0.50, 0.85, 0.130, 0.170]],
                head: Head { at: [0.46, 0.92], nod: 0.95, len: 0.42, skull: [0.310, 0.330], face: [0.240, 0.215, -0.030], nose: [0.185, 0.170, -0.010], cheek: [0.29, 0.20], eye: [0.262, 0.47, 0.080, 0.022], ear: [0.0; 8], gaze: [1.0, 0.0, 0.0] },
                fore, hind, tail: vec![[-0.525, 0.78, 0.022], [-0.57, 0.66, 0.015], [-0.575, 0.50, 0.010], [-0.57, 0.38, 0.012], [-0.57, 0.30, 0.012], [-0.57, 0.24, 0.002]],
                look: Look { coat: [0.205, 0.188, 0.176], belly: [0.165, 0.150, 0.140], sock: [0.155, 0.138, 0.125], muzzle: [0.20, 0.18, 0.17], mane: [0.03, 0.028, 0.027], grazes: false, ..heavy.look.clone() },
            };
            b.hind.j[2][0] += 0.055;
            b.hind.j[1][0] -= 0.04;
            for l in [&mut b.fore, &mut b.hind] {
                l.r[2] = [0.074, 0.080];
                l.r[3] = [0.072, 0.076];
            }
            b
        }
        Lion => {
            let (fore, hind) = paws(0.36, -0.46, [0.52, 0.80, 0.54], [0.115, 0.110], 1.02, 0.078, false);
            Body {
                tall: 1.05,
                torso: vec![[-0.70, 0.80, 0.085, 0.070], [-0.62, 0.80, 0.160, 0.130], [-0.45, 0.795, 0.200, 0.165], [-0.22, 0.755, 0.195, 0.165], [0.02, 0.730, 0.215, 0.180], [0.24, 0.740, 0.240, 0.180], [0.40, 0.750, 0.215, 0.150], [0.52, 0.745, 0.140, 0.105]],
                lumps: vec![],
                neck: vec![[0.38, 0.85, 0.125, 0.180], [0.53, 0.92, 0.115, 0.150], [0.66, 0.97, 0.100, 0.125]],
                head: Head { at: [0.655, 1.000], nod: 0.24, len: 0.335, skull: [0.320, 0.290], face: [0.215, 0.205, -0.085], nose: [0.172, 0.180, -0.115], cheek: [0.28, 0.20], eye: [0.150, 0.52, 0.135, 0.050], ear: [0.225, 0.20, 0.215, 0.60, 1.0, 0.1, 0.18, 0.140], gaze: [1.0, 0.0, 0.0] },
                fore, hind, tail: vec![[-0.69, 0.87, 0.030], [-0.82, 0.74, 0.024], [-0.90, 0.54, 0.020], [-0.96, 0.38, 0.018], [-1.05, 0.33, 0.036], [-1.12, 0.35, 0.006]],
                look: Look { coat: [0.52, 0.335, 0.150], belly: [0.70, 0.56, 0.37], sock: [0.55, 0.38, 0.19], muzzle: [0.10, 0.055, 0.045], mane: [0.20, 0.090, 0.032], hair: [0.010, 0.014, 0.007], pattern: 7.0, under: -0.35, socks: 0.2, grazes: false, ..horse.look.clone() },
            }
        }
        Antelope => {
            let mut b = Body { tall: 0.98, ..deer };
            for l in [&mut b.fore, &mut b.hind] {
                l.r = l.r.map(|r| r.map(|v| v * 0.92));
            }
            b.tail = vec![[-0.52, 0.90, 0.020], [-0.56, 0.85, 0.018], [-0.575, 0.74, 0.018], [-0.57, 0.66, 0.003]];
            b.look = Look { coat: [0.56, 0.31, 0.125], belly: [0.86, 0.84, 0.79], sock: [0.60, 0.40, 0.22], mane: DARK, hair: [0.007, 0.007, 0.003], pattern: 4.0, under: -0.05, socks: 0.15, ..b.look };
            b
        }
        Rhino => heavy,
        Hippo => {
            let mut b = Body { tall: 1.45, ..heavy };
            b.torso = vec![[-0.98, 0.60, 0.14, 0.12], [-0.86, 0.60, 0.280, 0.260], [-0.62, 0.590, 0.365, 0.360], [-0.25, 0.555, 0.390, 0.410], [0.12, 0.555, 0.390, 0.410], [0.42, 0.590, 0.375, 0.345], [0.62, 0.610, 0.310, 0.270], [0.76, 0.610, 0.210, 0.190]];
            b.neck = vec![[0.58, 0.67, 0.240, 0.290], [0.74, 0.68, 0.215, 0.255], [0.88, 0.70, 0.195, 0.220]];
            b.head = Head { at: [0.86, 0.74], nod: 0.36, len: 0.62, skull: [0.310, 0.300], face: [0.245, 0.250, -0.050], nose: [0.295, 0.250, -0.065], cheek: [0.25, 0.20], eye: [0.165, 0.33, 0.260, 0.028], ear: [0.200, 0.10, 0.265, 0.55, 1.0, 0.0, 0.11, 0.045], gaze: [1.0, 0.0, 0.0] };
            let (fore, hind) = hooves(0.44, -0.62, [0.36, 0.60, 0.38, 0.19, 0.21], [0.210, 0.210], 1.70, 0.090, Foot::Pad);
            (b.fore, b.hind) = (fore, hind);
            b.tail = vec![[-0.97, 0.72, 0.045], [-1.02, 0.62, 0.035], [-1.02, 0.52, 0.008]];
            b.look = Look { coat: [0.225, 0.155, 0.150], belly: [0.46, 0.29, 0.255], sock: [0.33, 0.21, 0.19], muzzle: [0.36, 0.225, 0.205], under: -0.10, socks: 0.2, ..b.look };
            b
        }
        Camel => {
            let (fore, hind) = hooves(0.27, -0.34, [0.55, 0.80, 0.59, 0.310, 0.365], [0.105, 0.105], 0.95, 0.058, Foot::Cloven);
            Body {
                tall: 1.85,
                torso: vec![[-0.48, 0.78, 0.085, 0.065], [-0.41, 0.785, 0.155, 0.130], [-0.28, 0.785, 0.200, 0.170], [-0.10, 0.765, 0.210, 0.190], [0.08, 0.735, 0.235, 0.200], [0.22, 0.720, 0.245, 0.180], [0.34, 0.730, 0.200, 0.140], [0.43, 0.725, 0.130, 0.095]],
                // Two humps
                lumps: vec![[0.0, 1.01, 0.17, 0.095, 0.155, 0.115], [0.0, 1.02, -0.20, 0.095, 0.150, 0.115]],
                neck: vec![[0.32, 0.77, 0.090, 0.160], [0.47, 0.72, 0.074, 0.120], [0.62, 0.79, 0.062, 0.098], [0.71, 0.94, 0.054, 0.082], [0.745, 1.09, 0.050, 0.068]],
                head: Head { at: [0.735, 1.12], nod: 0.14, len: 0.295, skull: [0.170, 0.170], face: [0.115, 0.125, -0.050], nose: [0.105, 0.105, -0.080], cheek: [0.17, 0.15], eye: [0.160, 0.37, 0.060, 0.042], ear: [0.130, 0.06, 0.120, 0.55, 1.0, -0.35, 0.18, 0.065], gaze: [1.0, 0.0, 0.0] },
                fore, hind, tail: vec![[-0.475, 0.88, 0.022], [-0.52, 0.78, 0.015], [-0.52, 0.64, 0.013], [-0.515, 0.55, 0.020], [-0.51, 0.47, 0.003]],
                look: Look { coat: [0.50, 0.335, 0.170], belly: [0.44, 0.295, 0.150], sock: [0.46, 0.32, 0.18], muzzle: [0.36, 0.25, 0.15], mane: [0.27, 0.150, 0.065], hair: [0.028, 0.030, 0.008], pattern: 0.0, under: -0.5, socks: 0.0, gait: 0.0, ..horse.look.clone() },
            }
        }
        Bison => {
            let (fore, hind) = hooves(0.33, -0.42, [0.47, 0.72, 0.51, 0.265, 0.315], [0.135, 0.120], 1.12, 0.052, Foot::Cloven);
            Body {
                tall: 1.70,
                torso: vec![[-0.62, 0.68, 0.080, 0.070], [-0.54, 0.69, 0.165, 0.140], [-0.40, 0.680, 0.205, 0.180], [-0.18, 0.655, 0.235, 0.215], [0.06, 0.660, 0.295, 0.235], [0.24, 0.680, 0.330, 0.215], [0.38, 0.670, 0.290, 0.180], [0.50, 0.640, 0.200, 0.140]],
                lumps: vec![[0.0, 0.93, 0.20, 0.11, 0.13, 0.20]],
                neck: vec![[0.40, 0.71, 0.160, 0.260], [0.53, 0.66, 0.150, 0.215], [0.64, 0.64, 0.135, 0.175]],
                head: Head { at: [0.62, 0.70], nod: 1.05, len: 0.385, skull: [0.290, 0.260], face: [0.170, 0.170, -0.060], nose: [0.115, 0.110, -0.075], cheek: [0.26, 0.20], eye: [0.235, 0.42, 0.050, 0.028], ear: [0.270, 0.10, 0.070, 1.0, 0.10, -0.20, 0.25, 0.085], gaze: [1.0, 0.0, 0.0] },
                fore, hind, tail: vec![[-0.61, 0.76, 0.020], [-0.66, 0.66, 0.014], [-0.665, 0.52, 0.011], [-0.66, 0.43, 0.022], [-0.66, 0.34, 0.004]],
                look: Look { coat: [0.205, 0.118, 0.062], belly: [0.120, 0.068, 0.038], sock: [0.062, 0.040, 0.028], muzzle: [0.030, 0.026, 0.025], mane: [0.060, 0.034, 0.021], hair: [0.026, 0.060, 0.012], pattern: 0.0, under: -0.5, socks: 0.38, ..horse.look.clone() },
            }
        }
        Deer => deer,
        Moose => {
            let (fore, hind) = hooves(0.26, -0.35, [0.58, 0.80, 0.605, 0.335, 0.395], [0.095, 0.090], 0.86, 0.034, Foot::Cloven);
            Body {
                tall: 2.0,
                torso: vec![[-0.50, 0.77, 0.075, 0.060], [-0.43, 0.78, 0.150, 0.125], [-0.30, 0.785, 0.185, 0.160], [-0.12, 0.755, 0.195, 0.170], [0.06, 0.755, 0.225, 0.175], [0.21, 0.775, 0.245, 0.155], [0.33, 0.770, 0.205, 0.125], [0.42, 0.750, 0.130, 0.085]],
                lumps: vec![[0.0, 0.97, 0.20, 0.07, 0.085, 0.14]],
                neck: vec![[0.29, 0.85, 0.095, 0.175], [0.42, 0.90, 0.085, 0.140], [0.54, 0.95, 0.072, 0.110]],
                head: Head { at: [0.535, 0.975], nod: 0.62, len: 0.42, skull: [0.150, 0.150], face: [0.105, 0.120, -0.030], nose: [0.110, 0.130, -0.075], cheek: [0.15, 0.13], eye: [0.140, 0.32, 0.040, 0.026], ear: [0.110, 0.03, 0.110, 0.85, 0.80, -0.25, 0.30, 0.080], gaze: [1.0, 0.0, 0.0] },
                fore, hind, tail: vec![[-0.49, 0.83, 0.022], [-0.52, 0.80, 0.020], [-0.525, 0.76, 0.004]],
                look: Look { coat: [0.115, 0.070, 0.043], belly: [0.090, 0.055, 0.036], sock: [0.36, 0.30, 0.235], muzzle: [0.17, 0.125, 0.095], hair: [0.026, 0.036, 0.008], under: -0.5, socks: 0.50, ..deer.look },
            }
        }
        Reindeer => {
            let mut b = Body { tall: 1.18, ..deer };
            b.neck = vec![[0.29, 0.84, 0.100, 0.175], [0.42, 0.91, 0.092, 0.145], [0.55, 0.99, 0.072, 0.105]];
            b.head = Head { at: [0.555, 1.01], nod: 0.45, len: 0.360, skull: [0.180, 0.170], face: [0.115, 0.125, -0.050], nose: [0.100, 0.095, -0.080], ear: [0.120, 0.05, 0.100, 0.90, 0.55, -0.2, 0.26, 0.085], ..b.head };
            for l in [&mut b.fore, &mut b.hind] {
                l.r = l.r.map(|r| r.map(|v| v * 1.12));
                l.sole = 0.042;
            }
            b.look = Look { coat: [0.250, 0.185, 0.135], belly: [0.62, 0.57, 0.50], sock: [0.15, 0.11, 0.085], mane: [0.74, 0.71, 0.65], hair: [0.030, 0.045, 0.010], under: -0.40, socks: 0.48, ..b.look };
            b
        }
        Rabbit => {
            let (mut fore, mut hind) = paws(0.42, -0.35, [0.40, 0.62, 0.42], [0.16, 0.24], 0.95, 0.090, true);
            fore.j[2][1] = 0.17;
            hind.j = [[-0.36, 0.66, 0.20], [0.0, 0.46, 0.27], [-0.50, 0.16, 0.26], [-0.28, 0.085, 0.26], [-0.02, 0.0, 0.26]];
            hind.r = [[0.14, 0.24], [0.11, 0.17], [0.055, 0.060], [0.055, 0.055], [0.05, 0.05]];
            Body {
                tall: 0.19,
                torso: vec![[-0.86, 0.50, 0.14, 0.14], [-0.74, 0.54, 0.32, 0.30], [-0.48, 0.600, 0.420, 0.385], [-0.16, 0.620, 0.425, 0.370], [0.14, 0.620, 0.370, 0.315], [0.36, 0.650, 0.300, 0.255], [0.50, 0.680, 0.215, 0.190]],
                lumps: vec![],
                neck: vec![[0.42, 0.78, 0.190, 0.220], [0.54, 0.92, 0.165, 0.190], [0.62, 1.02, 0.150, 0.165]],
                head: Head { at: [0.58, 1.08], nod: 0.42, len: 0.56, skull: [0.270, 0.290], face: [0.205, 0.215, -0.080], nose: [0.125, 0.125, -0.110], cheek: [0.26, 0.20], eye: [0.235, 0.42, 0.070, 0.066], ear: [0.095, 0.10, 0.240, 0.22, 1.0, -0.45, 0.98, 0.150], gaze: [1.0, 0.0, 0.0] },
                fore, hind, tail: vec![[-0.80, 0.70, 0.08], [-0.92, 0.74, 0.12], [-1.00, 0.80, 0.09], [-1.03, 0.84, 0.01]],
                look: Look { coat: [0.33, 0.255, 0.175], belly: [0.64, 0.58, 0.50], sock: [0.42, 0.34, 0.25], muzzle: [0.30, 0.20, 0.17], hair: [0.013, 0.015, 0.007], under: -0.35, socks: 0.3, grazes: true, gait: 1.0, ..horse.look.clone() },
            }
        }
        Wolf => wolf,
        Fox => {
            let mut b = Body { tall: 0.40, ..wolf };
            b.head = Head { nod: 0.32, len: 0.40, skull: [0.225, 0.195], face: [0.090, 0.092, -0.070], nose: [0.052, 0.050, -0.098], ear: [0.125, 0.10, 0.150, 0.24, 1.0, -0.05, 0.46, 0.170], ..b.head };
            b.tail = vec![[-0.59, 0.86, 0.050], [-0.74, 0.74, 0.085], [-0.92, 0.58, 0.115], [-1.12, 0.46, 0.105], [-1.28, 0.42, 0.055], [-1.36, 0.42, 0.008]];
            for l in [&mut b.fore, &mut b.hind] {
                l.r = l.r.map(|r| r.map(|v| v * 0.94));
            }
            b.look = Look { coat: [0.54, 0.200, 0.055], belly: [0.82, 0.78, 0.72], sock: [0.050, 0.038, 0.034], mane: [0.86, 0.84, 0.80], hair: [0.018, 0.024, 0.006], under: -0.45, socks: 0.40, ..b.look };
            b
        }
        Bear => bear,
        PolarBear => {
            let mut b = Body { tall: 1.25, ..bear };
            b.lumps.clear();
            b.neck = vec![[0.44, 0.76, 0.165, 0.225], [0.66, 0.82, 0.135, 0.165], [0.86, 0.86, 0.110, 0.130]];
            b.head = Head { at: [0.845, 0.88], nod: 0.30, len: 0.44, skull: [0.280, 0.265], face: [0.185, 0.180, -0.060], nose: [0.120, 0.122, -0.075], ear: [0.195, 0.08, 0.185, 0.45, 1.0, 0.0, 0.18, 0.090], ..b.head };
            b.look = Look { coat: [0.82, 0.785, 0.69], belly: [0.76, 0.72, 0.61], sock: [0.78, 0.74, 0.64], mane: [0.82, 0.785, 0.69], hair: [0.045, 0.045, 0.035], pattern: 0.0, ..b.look };
            b
        }
        Boar => {
            let (fore, hind) = hooves(0.34, -0.42, [0.46, 0.70, 0.49, 0.250, 0.300], [0.115, 0.110], 0.92, 0.046, Foot::Cloven);
            Body {
                tall: 0.80,
                torso: vec![[-0.64, 0.66, 0.090, 0.075], [-0.55, 0.67, 0.180, 0.150], [-0.38, 0.670, 0.235, 0.195], [-0.14, 0.640, 0.260, 0.215], [0.10, 0.650, 0.300, 0.220], [0.30, 0.680, 0.310, 0.200], [0.45, 0.680, 0.250, 0.165], [0.56, 0.665, 0.165, 0.120]],
                lumps: vec![],
                neck: vec![[0.42, 0.74, 0.150, 0.245], [0.57, 0.72, 0.140, 0.205], [0.68, 0.71, 0.125, 0.165]],
                head: Head { at: [0.66, 0.745], nod: 0.52, len: 0.56, skull: [0.180, 0.190], face: [0.092, 0.105, -0.075], nose: [0.072, 0.072, -0.095], cheek: [0.20, 0.16], eye: [0.130, 0.42, 0.065, 0.020], ear: [0.130, 0.06, 0.150, 0.45, 1.0, 0.0, 0.24, 0.105], gaze: [1.0, 0.0, 0.0] },
                fore, hind, tail: vec![[-0.63, 0.78, 0.018], [-0.69, 0.70, 0.012], [-0.695, 0.58, 0.010], [-0.69, 0.50, 0.003]],
                look: Look { coat: [0.120, 0.086, 0.060], belly: [0.090, 0.064, 0.046], sock: [0.040, 0.030, 0.026], muzzle: [0.115, 0.078, 0.066], mane: [0.050, 0.036, 0.028], hair: [0.022, 0.030, 0.008], under: -0.5, socks: 0.40, ..horse.look.clone() },
            }
        }
        Ibex => {
            let (fore, hind) = hooves(0.28, -0.36, [0.53, 0.78, 0.57, 0.300, 0.365], [0.100, 0.100], 1.02, 0.042, Foot::Cloven);
            let mut b = Body { tall: 0.92, fore, hind, ..deer };
            b.torso = vec![[-0.54, 0.78, 0.080, 0.065], [-0.47, 0.78, 0.165, 0.140], [-0.32, 0.775, 0.210, 0.180], [-0.12, 0.735, 0.225, 0.195], [0.06, 0.720, 0.240, 0.200], [0.22, 0.730, 0.250, 0.180], [0.35, 0.745, 0.210, 0.140], [0.45, 0.735, 0.130, 0.095]];
            b.neck = vec![[0.29, 0.86, 0.095, 0.175], [0.41, 0.98, 0.082, 0.130], [0.52, 1.10, 0.066, 0.095]];
            b.head = Head { at: [0.525, 1.12], nod: 0.60, len: 0.350, skull: [0.185, 0.185], face: [0.115, 0.130, -0.050], nose: [0.080, 0.085, -0.085], ear: [0.135, 0.04, 0.085, 0.95, 0.40, -0.15, 0.34, 0.090], ..b.head };
            b.look = Look { coat: [0.33, 0.245, 0.165], belly: [0.66, 0.60, 0.50], sock: [0.115, 0.080, 0.062], mane: [0.120, 0.085, 0.062], hair: [0.020, 0.026, 0.006], under: -0.45, socks: 0.40, ..b.look };
            b
        }
        Capybara => {
            let (fore, hind) = paws(0.42, -0.50, [0.40, 0.62, 0.40], [0.155, 0.160], 1.00, 0.078, true);
            Body {
                tall: 0.56,
                torso: vec![[-0.92, 0.58, 0.13, 0.11], [-0.80, 0.59, 0.280, 0.250], [-0.56, 0.590, 0.360, 0.330], [-0.22, 0.570, 0.375, 0.350], [0.12, 0.580, 0.370, 0.335], [0.38, 0.625, 0.330, 0.275], [0.55, 0.650, 0.260, 0.215], [0.66, 0.655, 0.180, 0.150]],
                lumps: vec![],
                neck: vec![[0.50, 0.74, 0.200, 0.250], [0.66, 0.82, 0.180, 0.215], [0.78, 0.89, 0.165, 0.190]],
                head: Head { at: [0.76, 0.93], nod: 0.24, len: 0.62, skull: [0.225, 0.225], face: [0.165, 0.190, -0.060], nose: [0.135, 0.165, -0.085], cheek: [0.23, 0.18], eye: [0.195, 0.36, 0.120, 0.034], ear: [0.180, 0.08, 0.185, 0.55, 1.0, -0.25, 0.13, 0.060], gaze: [1.0, 0.0, 0.0] },
                fore, hind, tail: vec![[-0.90, 0.64, 0.03]],
                look: Look { coat: [0.30, 0.185, 0.098], belly: [0.38, 0.265, 0.160], sock: [0.17, 0.110, 0.070], muzzle: [0.115, 0.080, 0.062], hair: [0.022, 0.022, 0.008], under: -0.4, socks: 0.3, ..horse.look.clone() },
            }
        }
        _ => {
            // Monkey: on all fours, hands and feet flat
            let (fore, hind) = paws(0.34, -0.36, [0.55, 0.80, 0.52], [0.115, 0.115], 0.72, 0.062, true);
            Body {
                tall: 0.45,
                torso: vec![[-0.56, 0.80, 0.080, 0.070], [-0.48, 0.80, 0.155, 0.135], [-0.32, 0.800, 0.190, 0.165], [-0.10, 0.775, 0.195, 0.165], [0.10, 0.780, 0.205, 0.170], [0.27, 0.810, 0.205, 0.165], [0.40, 0.830, 0.160, 0.130], [0.48, 0.840, 0.100, 0.085]],
                lumps: vec![],
                neck: vec![[0.36, 0.93, 0.105, 0.125], [0.44, 1.03, 0.092, 0.105], [0.49, 1.11, 0.086, 0.092]],
                head: Head { at: [0.44, 1.17], nod: 0.34, len: 0.31, skull: [0.330, 0.340], face: [0.230, 0.240, -0.110], nose: [0.160, 0.150, -0.160], cheek: [0.25, 0.18], eye: [0.110, 0.52, 0.090, 0.050], ear: [0.300, 0.22, -0.02, 1.0, 0.45, -0.15, 0.16, 0.095], gaze: [1.0, 0.0, 0.0] },
                fore, hind, tail: vec![[-0.55, 0.88, 0.040], [-0.74, 0.96, 0.034], [-0.92, 1.18, 0.032], [-0.98, 1.46, 0.030], [-0.88, 1.66, 0.026], [-0.76, 1.66, 0.008]],
                look: Look { coat: [0.23, 0.155, 0.085], belly: [0.50, 0.40, 0.29], sock: [0.13, 0.090, 0.065], muzzle: [0.36, 0.205, 0.155], hair: [0.018, 0.018, 0.009], pattern: 8.0, under: -0.3, socks: 0.16, ..horse.look.clone() },
            }
        }
    };
    // Lumps are mirrored: those on the middle line are drawn once
    for l in &mut b.lumps {
        l[0] = l[0].abs();
    }
    b.head.settle();
    b
}

/// Metres between two steps of the same foot at `v` m/s for an animal with hips at `hip`: Alexander's rule that
/// animals of all sizes move alike at the same speed for their legs.
pub fn stride(v: f64, hip: f64) -> f64 { hip * (2.3 * (v * v / (9.8 * hip)).powf(0.3)).max(0.55) }

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn four_legged_animals_are_sound() {
        for k in Beast::ALL.iter().filter(|k| made(**k)) {
            let f = facts(*k);
            assert!(f.pack().iter().all(|v| v.is_finite()), "{k:?}");
            let t0 = std::time::Instant::now();
            for q in LEVELS {
                let (v, i) = build(*k, q);
                let n = v.len() / CREATURE_FLOATS;
                assert!(n < 12_000 && v.iter().all(|x| x.is_finite()), "{k:?} {n}");
                assert!(i.iter().all(|i| (*i as usize) < n));
                let low = v.chunks_exact(CREATURE_FLOATS).map(|v| v[1]).fold(f32::MAX, f32::min);
                assert!(low.abs() < 0.03 * f.tall, "{k:?} stands at {low}");
                assert!(v.chunks_exact(CREATURE_FLOATS).all(|v| (v[3] * v[3] + v[4] * v[4] + v[5] * v[5] - 1.0).abs() < 0.05), "{k:?} normals");
                if q == 1.0 {
                    let at = |i: u16, o: usize| { let v = &v[i as usize * CREATURE_FLOATS + o..]; [v[0], v[1], v[2]] };
                    let (mut bad, mut wrong) = (0, [0.0f32; 3]);
                    for t in i.chunks_exact(3).filter(|t| v[t[0] as usize * CREATURE_FLOATS + 7] == FUR && v[t[0] as usize * CREATURE_FLOATS + 8] == NECK) {
                        let g = cross(sub(at(t[1], 0), at(t[0], 0)), sub(at(t[2], 0), at(t[0], 0)));
                        let m = add(add(at(t[0], 3), at(t[1], 3)), at(t[2], 3));
                        if dot(g, m) < 0.0 && dot(g, g) > 1e-12 {
                            bad += 1;
                            wrong = add(wrong, at(t[0], 0));
                        }
                    }
                    println!("folded {bad} around {:?}", mul(wrong, 1.0 / (bad.max(1) as f32 * f.tall)));
                    println!("{k:?}: {n} vertices, graze {:?} {}", &f.rows[6][..2], f.rows[13][2]);
                }
            }
            println!("  {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
        }
    }
}
