//! The country inside the cylinder stations: a valley with its river, fields, woods and small towns, bent around the
//! line of light in the middle. And the scaffolding of the yards.

use crate::landmarks::LmBuilder;
use crate::math::{smoothstep, DVec3};
use crate::moon_shapes::push_facing;
use crate::noise::{fbm3, hash3a};
use crate::structures::mat;
use crate::works::turned;
use std::f64::consts::TAU;

type Rgb = [f32; 3];
type P = [f64; 3];

/// One strip of land: where its left edge is (radians around the axis), how far it reaches around, the axis itself.
pub(crate) struct Valley {
    pub from: f64,
    pub wide: f64,
    pub axis: (f64, f64),
    pub rad: f64,
    pub half: f64,
    pub seed: i32,
}

struct Town {
    z: f64,
    x: f64,
    r: f64,
}

/// Between the streets, metres across and along the valley.
const BLOCK: (f64, f64) = (34.0, 46.0);

impl Valley {
    fn h(&self, i: i32, k: i32) -> f64 { hash3a(i, k, 347, self.seed) }

    /// Width in metres.
    fn width(&self) -> f64 { self.wide * self.rad }

    /// Middle of the river at `z`, metres from the left edge.
    fn river(&self, z: f64) -> f64 {
        let f = self.h(0, 0) * TAU;
        self.width() * (0.5 + 0.15 * (z / 190.0 + f).sin() + 0.05 * (z / 71.0 + 2.0 * f).sin())
    }

    fn towns(&self) -> Vec<Town> {
        let n = 3 + (self.h(1, 0) * 2.0) as i32;
        (0..n).map(|i| {
            let z = self.half * (((i as f64 + 0.25 + 0.5 * self.h(10 + i, 1)) / n as f64) * 1.8 - 0.9);
            let left = self.h(10 + i, 2) < 0.5;
            let w = self.width();
            let r = self.river(z);
            Town { z, x: if left { (r - 52.0).max(w * 0.22) } else { (r + 52.0).min(w * 0.78) }, r: 62.0 + 34.0 * self.h(10 + i, 3) }
        }).collect()
    }

    /// Height over the level floor.
    fn height(&self, x: f64, z: f64, towns: &[Town]) -> f64 {
        let w = self.width();
        let edge = (x.min(w - x) / w).clamp(0.0, 0.5);
        let mut h = 5.0 + 15.0 * (fbm3(x * 0.012, z * 0.012, self.h(2, 0) * 90.0, self.seed, 4) + 0.15) + 13.0 * (1.0 - smoothstep(0.0, 0.20, edge));
        for t in towns {
            let d = (x - t.x).hypot(z - t.z) / t.r;
            h += (3.0 - h) * (1.0 - smoothstep(1.0, 1.7, d));
        }
        let d = (x - self.river(z)).abs();
        h + (-4.0 - h) * (1.0f64 - smoothstep(6.0, 26.0, d)).powf(1.4)
    }

    /// `(across, up, along)` in the coordinates of the structure.
    fn at(&self, x: f64, y: f64, z: f64) -> P {
        let (a, q) = (self.from + x / self.rad, self.rad - 9.0 - y);
        [self.axis.0 + q * a.sin(), self.axis.1 - q * a.cos(), z]
    }

    /// Builds upright at `(x, z)`: local `x` runs along the valley, `z` across it.
    fn stand(&self, b: &mut LmBuilder, x: f64, y: f64, z: f64, make: impl FnOnce(&mut LmBuilder)) {
        turned(b, self.at(x, y, z), -0.25 * TAU, self.from + x / self.rad, make);
    }

    pub(crate) fn build(&self, b: &mut LmBuilder) {
        let towns = self.towns();
        let w = self.width();
        // The ground
        let (n, m) = ((w / 6.6) as u32, (self.half * 2.0 / 9.5) as u32);
        let spot = |i: i32, k: i32| (w * i as f64 / n as f64, self.half * (2.0 * k as f64 / m as f64 - 1.0));
        let base = (b.verts.len() / 10) as u32;
        for k in 0..=m as i32 {
            for i in 0..=n as i32 {
                let (x, z) = spot(i, k);
                let h = |x: f64, z: f64| self.height(x, z, &towns);
                let y = h(x, z);
                let a = self.from + x / self.rad;
                let (gx, gz) = ((h(x + 2.0, z) - h(x - 2.0, z)) / 4.0, (h(x, z + 2.0) - h(x, z - 2.0)) / 4.0);
                // Towards the axis, less the slopes
                let up = DVec3::new(-a.sin(), a.cos(), 0.0);
                let nr = up.sub(DVec3::new(a.cos(), a.sin(), 0.0).scale(gx)).sub(DVec3::new(0.0, 0.0, gz)).normalize();
                let shade = (0.55 + 0.45 * nr.dot(up).powi(3) + 0.9 * gz.clamp(-0.3, 0.3)) as f32;
                let col = self.ground(x, z, y, &towns).map(|c| c * shade);
                // Less loud than a lawn
                let grey = 0.3 * col[0] + 0.6 * col[1] + 0.1 * col[2];
                let col = col.map(|c| (c * 0.72 + grey * 0.28) * 0.80);
                put(b, self.at(x, y, z), nr, col, mat::ROCK_LIT);
            }
        }
        for k in 0..m {
            for i in 0..n {
                let p = base + k * (n + 1) + i;
                push_facing(b, [p, p + 1, p + n + 2]);
                push_facing(b, [p, p + n + 2, p + n + 1]);
            }
        }
        // Water
        let water = (b.verts.len() / 10) as u32;
        for k in 0..=m {
            let z = self.half * (2.0 * k as f64 / m as f64 - 1.0);
            let r = self.river(z);
            let a = self.from + r / self.rad;
            for e in [-11.0, 0.0, 11.0] { put(b, self.at(r + e, -2.2, z), DVec3::new(-a.sin(), a.cos(), 0.0), [0.045, 0.105, 0.135], mat::PAINT_LIT); }
            if k > 0 { for j in 0..2 { let p = water + 3 * k + j; push_facing(b, [p - 3, p - 2, p + 1]); push_facing(b, [p - 3, p + 1, p]); } }
        }
        for (i, t) in towns.iter().enumerate() { self.town(b, t, i as i32, &towns); }
        // A road along the valley from town to town
        let mut last: Option<(f64, f64)> = None;
        for t in &towns {
            if let Some((x0, z0)) = last {
                self.road(b, |s| { let e = smoothstep(0.0, 1.0, s); (x0 + (t.x - x0) * e, z0 + (t.z - z0) * s) }, 3.0, &towns);
            }
            last = Some((t.x, t.z));
        }
        // Woods and hedges
        for j in 0..640 {
            let (x, z) = (w * self.h(2000 + j, 0), self.half * (self.h(2000 + j, 1) * 1.98 - 0.99));
            let wood = self.wood(x, z);
            if wood < 0.02 && self.h(2000 + j, 2) > 0.10 || (x - self.river(z)).abs() < 19.0 || towns.iter().any(|t| (x - t.x).hypot(z - t.z) < t.r + 8.0) { continue }
            self.tree(b, x, z, 7.0 + 8.0 * self.h(2000 + j, 3), self.h(2000 + j, 4), &towns);
        }
    }

    fn wood(&self, x: f64, z: f64) -> f64 { fbm3(x * 0.011 + 7.0, z * 0.011, self.h(3, 0) * 70.0, self.seed + 3, 3) }

    fn ground(&self, x: f64, z: f64, y: f64, towns: &[Town]) -> Rgb {
        let river = (x - self.river(z)).abs();
        if y < -1.6 { return [0.30, 0.27, 0.20]; }
        if river < 15.0 { return [0.44, 0.38, 0.27]; }
        if towns.iter().any(|t| (x - t.x).hypot(z - t.z) < t.r) { return [0.11, 0.22, 0.07]; }
        if self.wood(x, z) > 0.02 { return [0.045, 0.115, 0.04]; }
        // Fields, long ones and short ones
        let c = ((x / 41.0).floor() as i32, ((z + 17.0 * (x / 41.0).floor()) / 63.0).floor() as i32);
        let u = hash3a(c.0, c.1, 349, self.seed);
        let (fx, fz) = ((x / 41.0).fract(), ((z + 17.0 * (x / 41.0).floor()) / 63.0).rem_euclid(1.0));
        if fx.min(1.0 - fx) * 41.0 < 2.6 || fz.min(1.0 - fz) * 63.0 < 3.4 { return [0.06, 0.15, 0.045]; }
        [[0.19, 0.29, 0.08], [0.11, 0.26, 0.07], [0.40, 0.33, 0.13], [0.15, 0.23, 0.08], [0.26, 0.19, 0.12]][(u * 5.0) as usize % 5]
    }

    /// Ribbon of road over the ground, `half` to each side.
    fn road(&self, b: &mut LmBuilder, line: impl Fn(f64) -> (f64, f64), half: f64, towns: &[Town]) {
        let (p, q) = (line(0.0), line(1.0));
        let n = (((q.0 - p.0).hypot(q.1 - p.1)) / 7.0).ceil().max(1.0) as i32;
        let base = (b.verts.len() / 10) as u32;
        for i in 0..=n {
            let s = i as f64 / n as f64;
            let ((x, z), u, v) = (line(s), line((s - 0.01).max(0.0)), line((s + 0.01).min(1.0)));
            let (dx, dz) = (v.0 - u.0, v.1 - u.1);
            let l = dx.hypot(dz).max(1e-9);
            // Over the river on a bridge
            let over = 1.0 - smoothstep(15.0, 30.0, (x - self.river(z)).abs());
            for e in [-half, half] {
                let (x, z) = (x + e * dz / l, z - e * dx / l);
                let y = self.height(x, z, towns).max(0.0) * (1.0 - over) + 3.4 * over + 0.35;
                let a = self.from + x / self.rad;
                put(b, self.at(x, y, z), DVec3::new(-a.sin(), a.cos(), 0.0), [0.33, 0.32, 0.30], mat::PAINT_LIT);
            }
            if i > 0 { let k = base + 2 * i as u32; push_facing(b, [k - 2, k - 1, k + 1]); push_facing(b, [k - 2, k + 1, k]); }
        }
    }

    fn tree(&self, b: &mut LmBuilder, x: f64, z: f64, h: f64, kind: f64, towns: &[Town]) {
        self.stand(b, x, self.height(x, z, towns) - 0.3, z, |b| {
            let g = 0.8 + 0.5 * (kind * 7.0).fract() as f32;
            let line = if kind < 0.35 { [(h * 0.14, 0.05), (h * 0.18, h * 0.24), (h * 0.55, h * 0.13), (h, 0.04)] } else { [(h * 0.22, 0.10), (h * 0.36, h * 0.30), (h * 0.74, h * 0.27), (h, 0.05)] };
            crate::monuments::lathe(b, (0.0, 0.0), &line, 6, (0.0, 0.0), [0.045 * g, 0.12 * g, 0.04 * g], mat::ROCK_LIT);
        });
    }

    fn town(&self, b: &mut LmBuilder, t: &Town, id: i32, towns: &[Town]) {
        let w = self.width();
        let clear = |x: f64, z: f64, r: f64| x > r + 6.0 && x < w - r - 6.0 && (x - self.river(z)).abs() > 17.0 + r && z.abs() < self.half - 14.0;
        // Streets
        let k = ((t.r / BLOCK.0) as i32, (t.r / BLOCK.1) as i32);
        for i in -k.0..=k.0 {
            let x = t.x + i as f64 * BLOCK.0;
            let e = (t.r * t.r - (x - t.x).powi(2)).max(0.0).sqrt();
            if clear(x, t.z - e, 0.0) && clear(x, t.z + e, 0.0) { self.road(b, |s| (x, t.z + e * (2.0 * s - 1.0)), 2.4, towns); }
        }
        for i in -k.1..=k.1 {
            let z = t.z + i as f64 * BLOCK.1;
            let e = (t.r * t.r - (z - t.z).powi(2)).max(0.0).sqrt();
            // The middle one crosses the river
            let (mut x0, mut x1) = ((t.x - e).max(8.0), (t.x + e).min(w - 8.0));
            let r = self.river(z);
            if i == 0 { if r < t.x { x0 = (r - 45.0).max(8.0) } else { x1 = (r + 45.0).min(w - 8.0) } } else if r < t.x { x0 = x0.max(r + 18.0) } else { x1 = x1.min(r - 18.0) }
            if x1 > x0 + 10.0 { self.road(b, |s| (x0 + (x1 - x0) * s, z), 2.4, towns); }
        }
        // Houses along them, gables or eaves to the street
        for i in -k.0 - 1..=k.0 {
            for j in -k.1 - 1..=k.1 {
                for l in 0..6 {
                    let r = |n: i32| hash3a((i * 31 + j) * 8 + l, id * 40 + n, 353, self.seed);
                    let (sx, sz) = (if l % 2 == 0 { -1.0 } else { 1.0 }, (l / 2 - 1) as f64);
                    let (x, z) = (t.x + (i as f64 + 0.5) * BLOCK.0 + sx * 8.0, t.z + (j as f64 + 0.5) * BLOCK.1 + sz * 13.6);
                    let d = (x - t.x).hypot(z - t.z) / t.r;
                    if d > 1.0 || r(0) < 0.10 + 0.30 * d || !clear(x, z, 9.0) { continue }
                    let floors = if d < 0.45 { 2 + (r(1) * 2.6) as i32 } else { 1 + (r(1) * 1.7) as i32 };
                    let (long, deep) = (4.4 + 1.5 * r(2), 3.6 + 0.8 * r(3));
                    let wall = [[0.74, 0.70, 0.60], [0.66, 0.46, 0.34], [0.70, 0.62, 0.42], [0.58, 0.64, 0.66], [0.72, 0.55, 0.50], [0.76, 0.75, 0.72]][(r(4) * 6.0) as usize % 6];
                    let roof = [[0.46, 0.17, 0.10], [0.34, 0.15, 0.10], [0.20, 0.22, 0.25], [0.40, 0.24, 0.12]][(r(5) * 4.0) as usize % 4];
                    self.stand(b, x, self.height(x, z, towns), z, |b| house(b, long, deep, floors, wall, roof, r(6)));
                    if r(7) < 0.5 { let (tx, tz) = (x + sx * 1.0 - sx * 10.0 * r(8), z + 7.0); if clear(tx, tz, 3.0) { self.tree(b, tx, tz, 5.0 + 4.0 * r(9), 0.4 + 0.6 * r(10), towns); } }
                }
            }
        }
        // Church, school or town hall: a tower with a spire, or a clock
        let (x, z) = (t.x + BLOCK.0 * 0.5, t.z + BLOCK.1 * 0.5);
        if clear(x, z, 9.0) {
            let copper = if self.h(400 + id, 0) < 0.5 { [0.22, 0.42, 0.36] } else { [0.24, 0.25, 0.29] };
            self.stand(b, x, self.height(x, z, towns), z, |b| {
                let stone = [0.60, 0.56, 0.48];
                prism(b, (-3.0, 3.0), (-3.0, 3.0), 0.0, 24.0, stone);
                let m = mat::PAINT_LIT;
                crate::monuments::lathe(b, (0.0, 0.0), &[(24.0, 4.2), (24.6, 4.2), (27.0, 2.9), (38.0, 0.05)], 8, (0.0, 0.0), copper, m);
                for s in [-1.0, 1.0] {
                    b.add_box(-1.3, 1.3, 18.6, 21.2, 3.02 * s - 0.06, 3.02 * s + 0.06, [0.85, 0.83, 0.74], mat::GLOW);
                }
            });
        }
    }
}

fn put(b: &mut LmBuilder, p: P, n: DVec3, col: Rgb, m: f32) {
    let p = b.pt(p[0], p[1], p[2]);
    let n = b.right.scale(n.x).add(b.up.scale(n.y)).add(b.fwd.scale(n.z)).normalize();
    b.verts.extend_from_slice(&[p.x as f32, p.y as f32, p.z as f32, n.x as f32, n.y as f32, n.z as f32, col[0], col[1], col[2], m]);
}

/// Four walls and a flat top, shaded for light from above.
fn prism(b: &mut LmBuilder, x: (f64, f64), z: (f64, f64), y0: f64, y1: f64, col: Rgb) {
    let c = [(x.0, z.0), (x.1, z.0), (x.1, z.1), (x.0, z.1)];
    let mid = ((x.0 + x.1) * 0.5, (z.0 + z.1) * 0.5);
    for k in 0..4 {
        let (p, q) = (c[k], c[(k + 1) % 4]);
        let o = ((p.0 + q.0) * 0.5 - mid.0, (p.1 + q.1) * 0.5 - mid.1);
        let n = b.right.scale(o.0).add(b.fwd.scale(o.1)).normalize();
        let v = [b.pt(p.0, y0, p.1), b.pt(q.0, y0, q.1), b.pt(q.0, y1, q.1), b.pt(p.0, y1, p.1)];
        b.push_quad(v[0], v[1], v[2], v[3], n, col.map(|c| c * if k % 2 == 0 { 0.72 } else { 0.60 }), mat::PAINT_LIT);
    }
    let v = c.map(|p| b.pt(p.0, y1, p.1));
    let up = b.up;
    b.push_quad(v[0], v[1], v[2], v[3], up, col, mat::PAINT_LIT);
}

/// House with a pitched roof, its ridge along `x`.
fn house(b: &mut LmBuilder, hx: f64, hz: f64, floors: i32, wall: Rgb, roof: Rgb, luck: f64) {
    let y = 0.5 + 2.9 * floors as f64;
    prism(b, (-hx, hx), (-hz, hz), -2.0, y, wall);
    let (top, over) = (y + hz * 0.85, 0.5);
    let m = mat::PAINT_LIT;
    for s in [-1.0, 1.0] {
        let v = [b.pt(-hx - over, top, 0.0), b.pt(hx + over, top, 0.0), b.pt(hx + over, y - 0.4, s * (hz + over)), b.pt(-hx - over, y - 0.4, s * (hz + over))];
        let n = b.up.scale(hz).add(b.fwd.scale(s * (top - y))).normalize();
        b.push_quad(v[0], v[1], v[2], v[3], n, roof.map(|c| c * if s > 0.0 { 1.0 } else { 0.84 }), m);
        // Gable
        let v = [b.pt(s * hx, y, -hz), b.pt(s * hx, y, hz), b.pt(s * hx, top - 0.05, 0.0), b.pt(s * hx, top - 0.05, 0.0)];
        let n = b.right.scale(s);
        b.push_quad(v[0], v[1], v[2], v[3], n, wall.map(|c| c * 0.62), m);
        // Windows of each floor, a door
        for f in 0..floors {
            let y0 = 1.3 + 2.9 * f as f64;
            for i in 0..3 {
                let x = hx * 0.62 * (i as f64 - 1.0);
                let door = f == 0 && i == 1 && s > 0.0;
                let (y0, y1, w) = if door { (0.1, 2.3, 0.55) } else { (y0, y0 + 1.4, 0.62) };
                let z = s * (hz + 0.04);
                let v = [b.pt(x - w, y0, z), b.pt(x + w, y0, z), b.pt(x + w, y1, z), b.pt(x - w, y1, z)];
                let n = b.fwd.scale(s);
                b.push_quad(v[0], v[1], v[2], v[3], n, if door { [0.20, 0.10, 0.06] } else { [0.10, 0.13, 0.16] }, m);
            }
        }
    }
    if luck < 0.7 {
        let x = hx * (luck * 1.4 - 0.5);
        prism(b, (x - 0.45, x + 0.45), (0.6, 1.5), y, top + 0.9, [0.42, 0.22, 0.16]);
    }
}

/// Beam of the scaffolds from `p` to `q`: two rails, `side` apart, with a zigzag between them.
pub(crate) fn truss(b: &mut LmBuilder, p: P, q: P, side: P, pitch: f64, col: Rgb) {
    let l = ((q[0] - p[0]).powi(2) + (q[1] - p[1]).powi(2) + (q[2] - p[2]).powi(2)).sqrt();
    let n = (l / pitch).ceil().max(1.0) as i32;
    let at = |k: i32, e: f64| -> P { std::array::from_fn(|i| p[i] + (q[i] - p[i]) * k as f64 / n as f64 + side[i] * e) };
    for e in [0.0, 1.0] { b.add_strut(at(0, e), at(n, e), 0.85, col, mat::PAINT); }
    for k in 0..n { b.add_strut(at(k, (k % 2) as f64), at(k + 1, ((k + 1) % 2) as f64), 0.42, col.map(|c| c * 0.8), mat::PAINT); }
}

/// What the builders use around a hull of radius `r`, whose plates end at `z`: walks with rails, arms, stacks of plates.
#[allow(clippy::too_many_arguments)]
pub(crate) fn builders(b: &mut LmBuilder, c: (f64, f64), w: f64, r: f64, l: f64, z: f64, col: Rgb, seed: i32) {
    let h = |i: i32, k: i32| hash3a(i, k, 359, seed);
    let (rail, deck) = ([0.80, 0.62, 0.12], [0.34, 0.35, 0.37]);
    let n = (2.0 * l * 0.9 / 30.0) as i32;
    for s in [-1.0, 1.0] {
        let x = |d: f64| c.0 + s * (r + 6.0 + d);
        for (lev, y) in [(0, c.1 - 2.0), (1, c.1 + r * 0.55)] {
            let long = if lev == 0 { 1.0 } else { 0.55 };
            for i in 0..n {
                let (z0, z1) = ((-0.9 + 1.8 * i as f64 / n as f64) * l * long, (-0.9 + 1.8 * (i + 1) as f64 / n as f64) * l * long);
                b.add_box(x(0.0).min(x(5.0)), x(0.0).max(x(5.0)), y - 0.5, y, z0, z1, deck, mat::PAINT);
                for d in [0.2, 4.8] {
                    b.add_strut([x(d), y + 1.1, z0], [x(d), y + 1.1, z1], 0.07, rail, mat::PAINT);
                    b.add_strut([x(d), y, z0], [x(d), y + 1.1, z0], 0.07, rail, mat::PAINT);
                }
                if i % 3 == 0 { b.add_strut([x(5.0), y - 0.3, z0], [c.0 + s * w, y - 0.3, z0], 0.5, deck, mat::PAINT); }
                if i % 4 == 1 {
                    b.add_strut([x(4.8), y, z0], [x(4.8), y + 5.0, z0], 0.12, deck, mat::PAINT);
                    b.add_box(x(4.8) - 0.6, x(4.8) + 0.6, y + 5.0, y + 5.3, z0 - 0.6, z0 + 0.6, [1.0, 0.93, 0.78], mat::GLOW);
                }
                // Plates waiting to be fitted
                if lev == 0 && h(i, 1 + s as i32) < 0.3 {
                    for k in 0..4 { let y = y + 0.1 + 0.55 * k as f64; b.add_box(x(1.0).min(x(3.8)), x(1.0).max(x(3.8)), y, y + 0.35, z0 + 6.0, z0 + 16.0, col.map(|c| c * (0.8 + 0.1 * (k % 3) as f32)), mat::PAINT); }
                }
            }
        }
    }
    // Arms at the seam, each on a carriage of its own
    for i in 0..8 {
        let a = (i as f64 + 0.5) / 8.0 * TAU;
        let zz = z + 26.0 * (h(i, 7) - 0.4);
        let (o, y) = (a.sin(), -a.cos());
        let k = (w - 3.0) / o.abs().max(y.abs());
        let base = [c.0 + o * k, c.1 + 8.0 + y * k * 0.94, zz];
        let hand = [c.0 + o * (r + 2.0), c.1 + y * (r * 0.8 + 2.0), z + 6.0 * (h(i, 8) - 0.5)];
        let elbow = [(base[0] + hand[0]) * 0.5 - y * 9.0, (base[1] + hand[1]) * 0.5 + o * 9.0, zz + 8.0 * (h(i, 9) - 0.5)];
        let ball = |b: &mut LmBuilder, p: P, r: f64, c: Rgb, m: f32| crate::works::turned(b, p, 0.0, 0.0, |b| crate::monuments::lathe(b, (0.0, 0.0), &[(-r, 0.05), (-0.7 * r, 0.7 * r), (0.0, r), (0.7 * r, 0.7 * r), (r, 0.05)], 12, (0.0, 0.0), c, m));
        ball(b, base, 2.6, deck, mat::PAINT);
        crate::works::tube(b, base, elbow, 1.1, 10, [0.86, 0.45, 0.10], mat::PAINT);
        ball(b, elbow, 1.7, deck, mat::PAINT);
        crate::works::tube(b, elbow, hand, 0.75, 10, [0.86, 0.45, 0.10], mat::PAINT);
        ball(b, hand, 1.0, deck, mat::PAINT);
        if h(i, 10) < 0.7 { ball(b, [hand[0] - o * 1.2, hand[1] - y, hand[2]], 0.55, [0.75, 0.88, 1.0], mat::BEACON); }
    }
}
