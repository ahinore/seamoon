//! How much light reaches the eye from a point in a cloud: follows light through the clouds of the convection model the
//! slow and exact way, then fits to it the quick sum that the game uses, and a small neural network for comparison.
//! The set-up follows Charles Grassi's "Neural Shaders, Explained With Clouds"; code and weights are our own.
//!
//!   cargo run --release -p seamoon-core --example cloud_light [points] [paths]

use seamoon_core::convection::{grain, Air, DX, DZ, FIRST, GRAIN, N, SHOWN, SPAN};

type V = [f32; 3];
fn add(a: V, b: V, k: f32) -> V { [a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k] }
fn dot(a: V, b: V) -> f32 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
fn step(a: f32, b: f32, x: f32) -> f32 { let t = ((x - a) / (b - a)).clamp(0.0, 1.0); t * t * (3.0 - 2.0 * t) }

struct Dice(u64);
impl Dice {
    fn roll(&mut self) -> f32 {
        self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
    fn way(&mut self) -> V {
        let (z, a) = (self.roll() * 2.0 - 1.0, self.roll() * 6.2831853);
        let r = (1.0 - z * z).max(0.0).sqrt();
        [r * a.cos(), r * a.sin(), z]
    }
}

/// A texture with smaller copies of itself, read as the graphics card does.
struct Volume { levels: Vec<([usize; 3], Vec<f32>)>, wrap_z: bool }
impl Volume {
    fn new(size: [usize; 3], data: Vec<f32>, wrap_z: bool) -> Self {
        let mut levels = vec![(size, data)];
        for _ in 0..4 {
            let (s, d) = levels.last().unwrap();
            let h = s.map(|x| (x / 2).max(1));
            let mut o = vec![0.0; h[0] * h[1] * h[2]];
            for z in 0..h[2] { for y in 0..h[1] { for x in 0..h[0] {
                let mut sum = 0.0;
                for k in 0..8 { sum += d[((z * 2 + k / 4) * s[1] + y * 2 + k / 2 % 2) * s[0] + x * 2 + k % 2]; }
                o[(z * h[1] + y) * h[0] + x] = sum / 8.0;
            } } }
            levels.push((h, o));
        }
        Self { levels, wrap_z }
    }
    fn at(&self, l: usize, p: V) -> f32 {
        let (s, d) = &self.levels[l];
        let q = [0, 1, 2].map(|i| p[i] * s[i] as f32 - 0.5);
        let c = q.map(f32::floor);
        let f = [0, 1, 2].map(|i| q[i] - c[i]);
        let w = |i: usize, o: i32| { let v = c[i] as i32 + o; if i < 2 || self.wrap_z { v.rem_euclid(s[i] as i32) as usize } else { v.clamp(0, s[i] as i32 - 1) as usize } };
        let (x, y, z) = ([w(0, 0), w(0, 1)], [w(1, 0), w(1, 1)], [w(2, 0), w(2, 1)]);
        let g = |k: usize, j: usize| { let r = (z[k] * s[1] + y[j]) * s[0]; d[r + x[0]] * (1.0 - f[0]) + d[r + x[1]] * f[0] };
        (g(0, 0) * (1.0 - f[1]) + g(0, 1) * f[1]) * (1.0 - f[2]) + (g(1, 0) * (1.0 - f[1]) + g(1, 1) * f[1]) * f[2]
    }
    fn lod(&self, p: V, lod: f32) -> f32 {
        let l = lod.clamp(0.0, 4.0);
        let (a, f) = (l.floor() as usize, l.fract());
        if f == 0.0 { self.at(a, p) } else { self.at(a, p) * (1.0 - f) + self.at(a + 1, p) * f }
    }
}

/// The same air as in `cloud_shaders.rs`.
struct Sky<'a> { air: &'a Volume, coarse: &'a Volume, fine: &'a Volume, damp: f32 }
const LOW: f32 = 1.40;
const TOP: f32 = 4.90;
impl Sky<'_> {
    fn surplus(&self, p: V, lod: f32) -> f32 {
        let side = N as f32 * DX as f32 * 0.001;
        let v = self.air.lod([p[0] / side, p[1] / side, (p[2] - (FIRST as f64 * DZ * 0.001) as f32) / (SHOWN as f64 * DZ * 0.001) as f32], lod);
        (v * 2.0 - 1.0) * SPAN
    }
    fn thick(s: f32, h: f32) -> f32 { (s * 60.0).clamp(0.0, 45.0) * step(LOW, LOW + 0.10, h) }
    fn bend(&self, p: V) -> V {
        let q = [p[1] / 6.1, p[2] * 1.1 / 6.1, p[0] / 6.1];
        let (a, b) = (self.coarse.at(0, q) - 0.5, self.fine.at(0, q) - 0.5);
        [a * 0.9, b * 0.9, a * 0.35 * step(LOW, LOW + 0.55, p[2])]
    }
    fn billowed(&self, p: V, off: V, lod: f32, fine: bool) -> f32 {
        let q = [p[0], p[1], p[2] * 1.1];
        let calm = step(LOW, LOW + 0.55, p[2]);
        let mut s = self.surplus(add(p, off, 1.0), 0.0) + self.damp;
        let live = step(-0.55, 0.25, s);
        if live <= 0.0 { return s; }
        s += (self.coarse.lod(q.map(|x| x / 3.1), lod) - 0.70) * (0.8 + 1.5 * calm) * live;
        if fine && s > -0.4 { s += (self.fine.at(0, [(-0.80 * q[1] - 0.60 * q[2]) / 0.83, (0.80 * q[0] + 0.36 * q[1] - 0.48 * q[2]) / 0.83, (0.60 * q[0] - 0.48 * q[1] + 0.64 * q[2]) / 0.83]) - 0.62) * 0.62 * live * (0.4 + 0.6 * calm); }
        s
    }
    fn density(&self, p: V) -> f32 { Self::thick(self.billowed(p, self.bend(p), 0.0, true), p[2]) }
    /// Flies until it hits a drop.
    fn fly(&self, d: &mut Dice, mut p: V, w: V, reach: f32) -> Option<V> {
        let mut gone = 0.0;
        loop {
            let t = -(1.0 - d.roll()).ln() / 45.0;
            gone += t;
            p = add(p, w, t);
            if gone > reach || p[2] < LOW && w[2] <= 0.0 || p[2] > TOP && w[2] >= 0.0 { return None; }
            // Clear air is crossed in strides
            if self.surplus(p, 1.0) + self.damp < -0.9 { p = add(p, w, 0.06); gone += 0.06; continue; }
            if d.roll() * 45.0 < self.density(p) { return Some(p); }
        }
    }
}

fn hg(mu: f32, g: f32) -> f32 { let d = 1.0 + g * g - 2.0 * g * mu; (1.0 - g * g) / (12.566371 * d * d.sqrt()) }
const LOBES: [(f32, f32); 2] = [(0.78, 0.82), (0.22, -0.25)];
fn phase(mu: f32, c: f32) -> f32 { LOBES.iter().map(|l| l.0 * hg(mu, l.1 * c)).sum() }
fn turn(d: &mut Dice, w: V) -> V {
    let g = if d.roll() < LOBES[0].0 { LOBES[0].1 } else { LOBES[1].1 };
    let r = (1.0 - g * g) / (1.0 - g + 2.0 * g * d.roll());
    let mu = ((1.0 + g * g - r * r) / (2.0 * g)).clamp(-1.0, 1.0);
    let a = 6.2831853 * d.roll();
    let s = (1.0 - mu * mu).sqrt();
    let u = if w[2].abs() < 0.9 { [w[1], -w[0], 0.0] } else { [0.0, w[2], -w[1]] };
    let l = dot(u, u).sqrt();
    let u = u.map(|x| x / l);
    let v = [w[1] * u[2] - w[2] * u[1], w[2] * u[0] - w[0] * u[2], w[0] * u[1] - w[1] * u[0]];
    [0, 1, 2].map(|i| w[i] * mu + (u[i] * a.cos() + v[i] * a.sin()) * s)
}

const IN: usize = 13;
#[derive(Clone)]
struct Point { x: [f32; IN], tau: [f32; 5], ext: f32, over: f32, h: f32, mu: f32, truth: [f32; 3] }

fn gather(sky: &Sky, d: &mut Dice, count: usize, paths: usize) -> Vec<Point> {
    let side = N as f32 * DX as f32 * 0.001;
    let mut out = Vec::new();
    while out.len() < count {
        let from = [d.roll() * side, d.roll() * side, 0.5 + 6.0 * d.roll()];
        let rd = d.way();
        let start = if from[2] < LOW { if rd[2] < 0.05 { continue } add(from, rd, (LOW - from[2]) / rd[2]) } else if from[2] > TOP { if rd[2] > -0.05 { continue } add(from, rd, (TOP - from[2]) / rd[2]) } else { from };
        let Some(p) = sky.fly(d, start, rd, 25.0) else { continue };
        let (el, az) = ((0.04 + 0.92 * d.roll()).asin(), d.roll() * 6.2831853);
        let sun = [el.cos() * az.cos(), el.cos() * az.sin(), el.sin()];
        let mut truth = [0.0f32; 3];
        for _ in 0..paths {
            let (mut at, mut w) = (p, rd);
            for _ in 0..1500 {
                if sky.fly(d, at, sun, 40.0).is_none() { truth[0] += phase(dot(w, sun), 1.0); }
                w = turn(d, w);
                match sky.fly(d, at, w, 60.0) { Some(q) => at = q, None => { truth[if w[2] > 0.0 { 1 } else { 2 }] += 1.0; break; } }
            }
        }
        let truth = truth.map(|x| x / paths as f32);
        // What the shader can measure
        let off = sky.bend(p);
        let ext = sky.density(p);
        let b = |k: f32, lod: f32| Sky::thick(sky.billowed(add(p, sun, k), off, lod, false), p[2] + sun[2] * k);
        let q = add(p, off, 1.0);
        let far = |v: V, k: f32, lod: f32| Sky::thick(sky.surplus(add(q, v, k), lod) + sky.damp - 0.12, p[2] + v[2] * k);
        let up = [0.0, 0.0, 1.0];
        let tau = [ext * 0.03, b(0.08, 0.5) * 0.08, b(0.20, 1.0) * 0.16, far(sun, 0.46, 0.5) * 0.36, far(sun, 1.05, 1.5) * 0.90];
        let over = far(up, 0.45, 1.6);
        let mut x = [ext, far(up, 0.0, 0.6), far(up, 0.0, 1.6), far(up, 0.0, 2.6), over, far(up, -0.45, 1.6), tau[1] / 0.08, tau[2] / 0.16, tau[3] / 0.36, tau[4] / 0.9, 0.0, 0.0, 0.0].map(|v| v / 45.0);
        x[10] = dot(rd, sun);
        x[11] = (p[2] - LOW) / 2.0;
        x[12] = sun[2];
        out.push(Point { x, tau, ext, over, h: p[2], mu: x[10], truth });
    }
    out
}

/// The quick sum of the shader, with its numbers open.
fn quick(k: &[f32], p: &Point) -> [f32; 3] {
    let tau = p.tau[0] * k[12] + p.tau[1] + p.tau[2] + p.tau[3] * k[4] + p.tau[4] * k[5];
    let (mut a, mut b, mut c, mut sum) = (1.0, 1.0, 1.0, 0.0);
    for _ in 0..5 { sum += a * phase(p.mu, c) * (-tau * b).exp(); a *= k[0]; b *= k[1]; c *= k[2]; }
    let open = 1.0 / (1.0 + k[6] * p.over + k[7] * p.ext);
    let low = 1.0 - step(LOW, LOW + k[11].max(0.1), p.h);
    [sum * k[3], k[8] + (1.0 - k[8]) * open * k[13], k[9] + k[10] * low]
}

/// Root mean square of the logarithm of the ratio to the truth, for each kind of light.
fn miss(f: impl Fn(&Point) -> [f32; 3], pts: &[Point]) -> [f32; 3] {
    let mut e = [0.0f32; 3];
    for p in pts { let y = f(p); for i in 0..3 { e[i] += ((y[i].max(0.0) + FLOOR[i]) / (p.truth[i] + FLOOR[i])).ln().powi(2); } }
    e.map(|x| (x / pts.len() as f32).sqrt())
}

/// Light too faint to matter.
const FLOOR: [f32; 3] = [0.01, 0.1, 0.1];

const H: usize = 16;
const WEIGHTS: usize = (IN + 1) * H + (H + 1) * H + (H + 1) * 3;
fn net(w: &[f32], x: &[f32; IN], keep: Option<&mut [[f32; H]; 2]>) -> [f32; 3] {
    let (mut a, mut b, mut o) = ([0.0f32; H], [0.0f32; H], [0.0f32; 3]);
    for i in 0..H { let r = &w[i * (IN + 1)..]; a[i] = (r[IN] + (0..IN).map(|j| r[j] * x[j]).sum::<f32>()).max(0.0); }
    let w2 = &w[(IN + 1) * H..];
    for i in 0..H { let r = &w2[i * (H + 1)..]; b[i] = (r[H] + (0..H).map(|j| r[j] * a[j]).sum::<f32>()).max(0.0); }
    let w3 = &w2[(H + 1) * H..];
    for i in 0..3 { let r = &w3[i * (H + 1)..]; o[i] = r[H] + (0..H).map(|j| r[j] * b[j]).sum::<f32>(); }
    if let Some(k) = keep { *k = [a, b]; }
    o
}
/// The network answers in logarithms.
fn told(o: [f32; 3]) -> [f32; 3] { [0, 1, 2].map(|i| (o[i].exp() - FLOOR[i]).max(0.0)) }

fn main() {
    let arg = |i: usize, d: usize| std::env::args().nth(i).and_then(|a| a.parse().ok()).unwrap_or(d);
    let (points, paths) = (arg(1, 6000), arg(2, 96));
    let g = grain();
    let block = |c: usize| Volume::new([GRAIN; 3], g.iter().skip(c).step_by(2).map(|x| *x as f32 / 255.0).collect(), true);
    let (coarse, fine) = (block(0), block(1));
    let airs: Vec<Volume> = std::thread::scope(|s| {
        let h: Vec<_> = (1..=4).map(|seed| s.spawn(move || Volume::new([N, N, SHOWN], Air::new(seed * 77).surplus().iter().map(|x| *x as f32 / 255.0).collect(), false))).collect();
        h.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let clock = std::time::Instant::now();
    let sets: Vec<(usize, Vec<Point>)> = std::thread::scope(|s| {
        let (airs, coarse, fine) = (&airs, &coarse, &fine);
        let h: Vec<_> = (0..16).map(|k| s.spawn(move || {
            let sky = Sky { air: &airs[k / 4], coarse, fine, damp: [-0.10, 0.10, 0.30, 0.60][k % 4] };
            (k / 4, gather(&sky, &mut Dice(9176 + k as u64 * 7919), points / 16, paths))
        })).collect();
        h.into_iter().map(|h| h.join().unwrap()).collect()
    });
    // The fourth box of air is never learnt from
    let learn: Vec<Point> = sets.iter().filter(|s| s.0 < 3).flat_map(|s| s.1.clone()).collect();
    let test: Vec<Point> = sets.iter().filter(|s| s.0 == 3).flat_map(|s| s.1.clone()).collect();
    println!("{} points to learn from, {} to test, {paths} paths each, {:.0?}", learn.len(), test.len(), clock.elapsed());
    for i in 0..3 { let m = test.iter().map(|p| p.truth[i]).sum::<f32>() / test.len() as f32; println!("mean truth {i}: {m:.4}"); }

    let first = [0.62, 0.36, 0.55, 2.07, 1.0, 1.0, 0.11, 0.02, 0.32, 0.35, 0.65, 1.3, 1.0, 1.0];
    println!("sum as it was:  learn {:.3?} test {:.3?}", miss(|p| quick(&first, p), &learn), miss(|p| quick(&first, p), &test));
    let score = |k: &[f32]| miss(|p| quick(k, p), &learn).iter().map(|e| e * e).sum::<f32>();
    let mut d = Dice(4711);
    let (mut best, mut at) = (score(&first), first.to_vec());
    let mut size = 0.3f32;
    for i in 0..6000 {
        let mut k = at.clone();
        for v in k.iter_mut() { if d.roll() < 0.35 { *v *= ((d.roll() + d.roll() - 1.0) * size).exp(); } }
        for j in [0, 1, 2] { k[j] = k[j].min(0.98); }
        let s = score(&k);
        if s < best { best = s; at = k; }
        if i % 1000 == 999 { size *= 0.6; }
    }
    println!("sum, fitted:    learn {:.3?} test {:.3?}\n  {:?}", miss(|p| quick(&at, p), &learn), miss(|p| quick(&at, p), &test), at);

    let mut w: Vec<f32> = (0..WEIGHTS).map(|_| (d.roll() + d.roll() - 1.0) * 0.45).collect();
    let (mut m, mut v) = (vec![0.0f32; WEIGHTS], vec![0.0f32; WEIGHTS]);
    let rounds = 60_000;
    for t in 1..=rounds {
        let mut grad = vec![0.0f32; WEIGHTS];
        for _ in 0..64 {
            let p = &learn[(d.roll() * learn.len() as f32) as usize % learn.len()];
            let mut k = [[0.0; H]; 2];
            let o = net(&w, &p.x, Some(&mut k));
            let e = [0, 1, 2].map(|i| (o[i] - (p.truth[i] + FLOOR[i]).ln()) / 64.0);
            let (s2, s3) = ((IN + 1) * H, (IN + 1) * H + (H + 1) * H);
            let (mut gb, mut ga) = ([0.0f32; H], [0.0f32; H]);
            for i in 0..3 { let r = s3 + i * (H + 1); grad[r + H] += e[i]; for j in 0..H { grad[r + j] += e[i] * k[1][j]; gb[j] += e[i] * w[r + j]; } }
            for i in 0..H { if k[1][i] > 0.0 { let r = s2 + i * (H + 1); grad[r + H] += gb[i]; for j in 0..H { grad[r + j] += gb[i] * k[0][j]; ga[j] += gb[i] * w[r + j]; } } }
            for i in 0..H { if k[0][i] > 0.0 { let r = i * (IN + 1); grad[r + IN] += ga[i]; for j in 0..IN { grad[r + j] += ga[i] * p.x[j]; } } }
        }
        let rate = 0.004 * (1.0 - t as f32 / rounds as f32).max(0.02);
        for i in 0..WEIGHTS {
            m[i] = 0.9 * m[i] + 0.1 * grad[i];
            v[i] = 0.999 * v[i] + 0.001 * grad[i] * grad[i];
            let (a, b) = (m[i] / (1.0 - 0.9f32.powi(t)), v[i] / (1.0 - 0.999f32.powi(t)));
            w[i] -= rate * a / (b.sqrt() + 1e-8);
        }
    }
    println!("network:        learn {:.3?} test {:.3?}", miss(|p| told(net(&w, &p.x, None)), &learn), miss(|p| told(net(&w, &p.x, None)), &test));
    // Brightness against the truth with the sun behind the eye, to the side and behind the cloud
    for (name, lo, hi) in [("sun behind the eye", -1.0, -0.5), ("sun to the side", -0.5, 0.5), ("sun behind the cloud", 0.5, 1.01)] {
        let part: Vec<&Point> = test.iter().filter(|p| p.mu >= lo && p.mu < hi).collect();
        let sum = |f: &dyn Fn(&Point) -> f32| part.iter().map(|p| f(p)).sum::<f32>();
        let t = sum(&|p| p.truth[0]);
        println!("{name}: was {:.2}, fitted {:.2}, network {:.2} of the truth ({} points)", sum(&|p| quick(&first, p)[0]) / t, sum(&|p| quick(&at, p)[0]) / t, sum(&|p| told(net(&w, &p.x, None))[0]) / t, part.len());
    }
    std::fs::write("target/cloud_net.txt", w.iter().map(|x| format!("{x}")).collect::<Vec<_>>().join(",")).unwrap();
}
