//! Lunar settlements: where they lie, how the ground is shaped for them, and what they are built of. Towers in a crater,
//! a cluster of glass domes, terraces down a shaft, a mine with its mass driver, and a spaceport.

use std::f64::consts::{PI, TAU};
use std::sync::OnceLock;

use crate::habitat::{trade, Plot, Pose, SHELL_H};
use crate::habitat_shapes::plain;
use crate::landmarks::LmBuilder;
use crate::math::{smoothstep, DVec3};
use crate::moon::{moon_height_natural, R_MOON};
use crate::structures::{
    city_blocks, mat, parked_ship, tower, Form, Rng, Structure, StructureGeo, CITY_BAND, CITY_HUB_R, CITY_ROAD, HULLS, NEON, RUNWAY_HALF_W,
};

pub const NUM_MOON_CITIES: usize = 26;

/// A place on the Moon that has been levelled for a settlement.
pub struct MoonSite {
    pub dir: DVec3,
    /// Altitude of the level ground above the lunar datum.
    pub floor: f64,
    /// Radius of the level ground.
    pub r: f64,
    /// Height of the crater wall around it, 0 on the open plain.
    rim: f64,
    pub form: Form,
    /// Farther out than this the ground is as nature made it: cosine of the angle.
    cos_far: f64,
}

/// Share of the level ground that a shaft takes up, and its terraces.
const SHAFT: f64 = 0.36;
const TERRACES: i32 = 7;
/// Width of a terrace as a share of the radius of the shaft, and depth of the shaft likewise.
const TERRACE_W: f64 = 0.085;
const SHAFT_DEPTH: f64 = 0.66;

pub fn moon_sites() -> &'static [MoonSite] {
    static C: OnceLock<Vec<MoonSite>> = OnceLock::new();
    C.get_or_init(|| {
        // The first two are where the automatic voyage arrives, one per sunlit hemisphere
        const FIRST: [(f64, f64, f64); 5] = [(0.28, 0.452, 0.847), (0.28, 0.452, -0.847), (0.80, -0.35, 0.48), (-0.62, 0.30, -0.72), (0.10, -0.86, -0.50)];
        const FORMS: [Form; 5] = [Form::Domes, Form::Shaft, Form::Mine, Form::Port, Form::Crater];
        let mut out: Vec<MoonSite> = Vec::new();
        for i in 0..NUM_MOON_CITIES {
            let q = Rng(7300 + i as i32);
            let form = if i < 2 { Form::Crater } else { FORMS[(i - 2) % 5] };
            let r = match (i, form) {
                (0, _) => 2600.0,
                (1, _) => 2250.0,
                (_, Form::Crater) => 1500.0 + 1100.0 * q.at(0, 0),
                (_, Form::Domes) => 1100.0 + 600.0 * q.at(0, 0),
                (_, Form::Shaft) => 1300.0 + 400.0 * q.at(0, 0),
                (_, Form::Port) => 1700.0 + 600.0 * q.at(0, 0),
                _ => 1350.0 + 500.0 * q.at(0, 0),
            };
            let crater = form == Form::Crater;
            let height = |d: DVec3| moon_height_natural(d.x, d.y, d.z, 0.0);
            let dir = if let Some(&(x, y, z)) = FIRST.get(i) {
                DVec3::new(x, y, z).normalize()
            } else {
                // Even spread, then the most level place around that keeps away from the others
                let tries = (0..8).filter_map(|k| {
                    let y = 1.0 - 2.0 * ((i as f64 * 0.618_034 + 0.37 + 0.10 * (q.at(k, 1) - 0.5)).fract());
                    let a = i as f64 * 2.399_963 + 0.5 * q.at(k, 2);
                    let h = (1.0 - y * y).max(0.0).sqrt();
                    let d = DVec3::new(h * a.cos(), y, h * a.sin()).normalize();
                    if out.iter().any(|s| s.dir.dist(d) * R_MOON < 60_000.0) {
                        return None;
                    }
                    let (e, _) = crate::structures::tangent_frame(d, 0.0);
                    let n = e.cross(d);
                    let hs = [(0.0, 0.0), (1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)]
                        .map(|(x, z)| height(d.add(e.scale(x * 1.6 * r / R_MOON)).add(n.scale(z * 1.6 * r / R_MOON)).normalize()));
                    let (lo, hi) = hs.iter().fold((f64::MAX, f64::MIN), |a, &h| (a.0.min(h), a.1.max(h)));
                    Some((hi - lo, d))
                });
                match tries.min_by(|a, b| a.0.total_cmp(&b.0)) {
                    Some((_, d)) => d,
                    None => continue,
                }
            };
            let sunk = if crater { 260.0 * r / 2600.0 } else { 0.0 };
            out.push(MoonSite {
                dir,
                floor: height(dir) - sunk,
                r,
                rim: if crater { 420.0 * (r / 2600.0).sqrt() } else { 0.0 },
                form,
                cos_far: (2.0 * r / R_MOON).cos(),
            });
        }
        out
    })
}

/// Reshape natural lunar terrain into the level ground of a settlement, the wall of its crater or its shaft.
pub fn carve_city_ground(x: f64, y: f64, z: f64, natural: f64) -> f64 {
    let d = DVec3::new(x, y, z);
    for s in moon_sites() {
        if d.dot(s.dir) <= s.cos_far {
            continue;
        }
        let t = d.dist(s.dir) * R_MOON / s.r;
        if t >= 2.0 {
            continue;
        }
        if s.rim > 0.0 {
            let wall = s.floor + s.rim * smoothstep(1.0, 1.30, t);
            // Slumped terraces on the inner wall
            let terrace = 16.0 * (t * 60.0).sin() * smoothstep(1.03, 1.10, t) * (1.0 - smoothstep(1.22, 1.30, t));
            let w = smoothstep(1.32, 2.0, t);
            return (wall + terrace) * (1.0 - w) + natural * w;
        }
        let w = smoothstep(1.02, 2.0, t);
        let mut h = s.floor * (1.0 - w) + natural * w;
        if s.form == Form::Shaft {
            // Always below the terraces that are built into it
            let p = SHAFT * s.r;
            let rho = t * s.r;
            let step = p * SHAFT_DEPTH / TERRACES as f64;
            let down = (step * (1.0 + (p - rho) / (TERRACE_W * p)) + 10.0).min(p * SHAFT_DEPTH + 14.0);
            h -= down.max(0.0) * (1.0 - smoothstep(p, p + 14.0, rho));
        }
        return h;
    }
    natural
}

/// The ground follows the curve of the Moon.
fn drop(x: f64, z: f64) -> f64 {
    -(x * x + z * z) / (2.0 * R_MOON)
}

const PALE: [f32; 3] = [0.62, 0.64, 0.68];
const STEEL: [f32; 3] = [0.42, 0.45, 0.50];
const DARK: [f32; 3] = [0.16, 0.17, 0.20];
const RED: [f32; 3] = [1.0, 0.08, 0.05];
const WARM: [f32; 3] = [1.0, 0.72, 0.38];

/// Level ring between two radii, seen from above.
fn ring(b: &mut LmBuilder<'_>, r0: f64, r1: f64, y: f64, n: i32, col: [f32; 3], m: f32) {
    let up = b.up;
    for j in 0..n {
        let p = |b: &LmBuilder<'_>, r: f64, j: i32| {
            let a = j as f64 * TAU / n as f64;
            b.pt(r * a.sin(), y, r * a.cos())
        };
        let q = [p(b, r0, j), p(b, r0, j + 1), p(b, r1, j + 1), p(b, r1, j)];
        b.push_quad(q[0], q[1], q[2], q[3], up, col, m);
    }
}

/// Barrel vault along local z, closed at the ends unless `open`.
fn vault(b: &mut LmBuilder<'_>, r: f64, z0: f64, z1: f64, col: [f32; 3], m: f32, open: bool) {
    const N: i32 = 10;
    let at = |i: i32| {
        let a = i as f64 * TAU * 0.5 / N as f64;
        (-r * a.cos(), r * a.sin())
    };
    let f = b.fwd;
    for i in 0..N {
        let ((x0, y0), (x1, y1)) = (at(i), at(i + 1));
        let nr = b.right.scale(x0 + x1).add(b.up.scale(y0 + y1)).normalize();
        let q = [b.pt(x0, y0, z0), b.pt(x1, y1, z0), b.pt(x1, y1, z1), b.pt(x0, y0, z1)];
        b.push_quad(q[0], q[1], q[2], q[3], nr, col, m);
        if open {
            // Lining, so that it is not see-through from below
            let k = 0.97;
            let q = [b.pt(x0 * k, y0 * k, z0), b.pt(x1 * k, y1 * k, z0), b.pt(x1 * k, y1 * k, z1), b.pt(x0 * k, y0 * k, z1)];
            b.push_quad(q[0], q[1], q[2], q[3], nr.neg(), col.map(|c| c * if plain() { 0.7 } else { 0.55 }), if plain() { m } else { mat::ROOM });
        } else {
            for (z, n) in [(z0, f.neg()), (z1, f)] {
                let q = [b.pt(0.0, 0.0, z), b.pt(x0, y0, z), b.pt(x1, y1, z)];
                b.push_quad(q[0], q[1], q[2], q[0], n, col, m);
            }
        }
    }
}

/// Places on a circle, at most `step` apart; the first comes again at the end.
fn circle(x: f64, z: f64, r: f64, step: f64, y: impl Fn(f64, f64) -> f64) -> Vec<[f64; 3]> {
    let n = (TAU * r / step).ceil().max(8.0) as i32;
    (0..=n).map(|i| { let a = (i % n) as f64 * TAU / n as f64; let (x, z) = (x + r * a.sin(), z + r * a.cos()); [x, y(x, z), z] }).collect()
}

/// Lamps on the ring road that begins at the radius `at`. Mirrored in `structure_fs`.
fn lamps_round(at: f64) -> i32 {
    (TAU * (at + 23.4) / 38.0).floor() as i32
}

/// Lamps on the square around the hub. Mirrored in `structure_fs`.
const PLAZA_LAMPS: i32 = 24;
const PLAZA_LAMP_R: f64 = 190.0;

fn drop_solid(g: &mut StructureGeo, x: f64, z: f64, rim: f64, a: f64, y: f64, h: f64) {
    g.add_solid(x, z, rim, rim, -a, y - 1.0, y + h);
}

/// Level of the ground outside the domes.
fn plain_y(x: f64, z: f64) -> f64 {
    drop(x, z) + 0.4
}

/// Rocket on its pad, 60 to 90 m tall.
pub(crate) fn rocket(b: &mut LmBuilder<'_>, k: f64, col: [f32; 3], glow: [f32; 3]) {
    if !plain() {
        return crate::moon_shapes::rocket(b, k, col, glow);
    }
    for i in 0..3 {
        let a = i as f64 * TAU / 3.0;
        b.add_strut([9.0 * k * a.cos(), 0.0, 9.0 * k * a.sin()], [3.0 * k * a.cos(), 11.0 * k, 3.0 * k * a.sin()], 0.5, DARK, mat::HULL);
    }
    b.add_frustum(0.0, 0.0, 3.0 * k, 7.0 * k, 3.4 * k, 2.2 * k, 12, DARK, mat::HULL, false);
    b.add_frustum(0.0, 0.0, 7.0 * k, 44.0 * k, 4.6 * k, 4.6 * k, 14, col, mat::HULL, false);
    b.add_frustum(0.0, 0.0, 24.0 * k, 25.2 * k, 4.8 * k, 4.8 * k, 14, glow, mat::GLOW, false);
    b.add_frustum(0.0, 0.0, 44.0 * k, 56.0 * k, 4.6 * k, 2.6 * k, 14, PALE, mat::HULL, false);
    b.add_frustum(0.0, 0.0, 56.0 * k, 62.0 * k, 2.6 * k, 0.1, 14, PALE, mat::HULL, false);
}

/// `angle`, half a dome's width of opening in its base wall.
const GATE_HALF_M: f64 = 9.0;
const DOME_WALL_M: f64 = 10.0;

impl Structure {
    pub(crate) fn build_city(&self, g: &mut StructureGeo) {
        match self.form {
            Form::Domes => self.build_domes(g),
            Form::Shaft => self.build_shaft(g),
            Form::Mine => self.build_mine(g),
            Form::Port => self.build_port(g),
            _ => self.build_crater(g),
        }
        match self.form {
            Form::Crater => {}
            Form::Shaft => self.outskirts(g, 90, 0.60),
            Form::Domes => self.outskirts(g, 90, 0.30),
            _ => self.outskirts(g, 230, 0.13),
        }
        // The paved floor itself, for wheels and landing gear (slabs small enough to track the curvature)
        let slab = 130.0;
        let m = (self.flat / slab).ceil() as i32;
        let hole = if self.form == Form::Shaft { SHAFT * self.flat } else { -1.0 };
        for (ix, iz) in (-m..=m).flat_map(|x| (-m..=m).map(move |z| (x, z))) {
            let (x, z) = (ix as f64 * slab, iz as f64 * slab);
            if x.hypot(z) < self.flat + slab && (hole < 0.0 || x.hypot(z) > hole + slab * 0.75) {
                let y = drop(x, z) + 0.4;
                g.add_solid(x, z, slab * 0.5, slab * 0.5, 0.0, y - 30.0, y);
            }
        }
    }

    /// Ground of everything that is not a crater city: pale slabs, a runway along `+fwd`.
    fn plain(&self, g: &mut StructureGeo, from: f64, runway: f64) {
        let mut lights = Vec::new();
        let mut b = self.at(g, &mut lights, DVec3::ZERO, 0.0);
        let up = b.up;
        let nr = 14;
        for i in 0..nr {
            let at = |i: i32| from + (self.flat * 0.99 - from) * i as f64 / nr as f64;
            for j in 0..72 {
                let p = |b: &LmBuilder<'_>, r: f64, j: i32| {
                    let a = j as f64 * TAU / 72.0;
                    let (x, z) = (r * a.sin(), r * a.cos());
                    b.pt(x, drop(x, z) + 0.4, z)
                };
                let q = [p(&b, at(i), j), p(&b, at(i), j + 1), p(&b, at(i + 1), j + 1), p(&b, at(i + 1), j)];
                b.push_quad(q[0], q[1], q[2], q[3], up, [0.33, 0.33, 0.34], mat::PAVING);
            }
        }
        self.runway(&mut b, runway, self.flat * 0.95);
    }

    fn runway(&self, b: &mut LmBuilder<'_>, z0: f64, z1: f64) {
        let n = ((z1 - z0) / 60.0).ceil() as i32;
        let up = b.up;
        for i in 0..n {
            let at = |i: i32| z0 + (z1 - z0) * i as f64 / n as f64;
            let (a, c) = (at(i), at(i + 1));
            let y = |z: f64| drop(0.0, z) + 0.75;
            let q = [b.pt(-38.0, y(a), a), b.pt(38.0, y(a), a), b.pt(38.0, y(c), c), b.pt(-38.0, y(c), c)];
            b.push_quad(q[0], q[1], q[2], q[3], up, [0.05, 0.052, 0.06], mat::PAVING);
            let m = (a + c) * 0.5;
            b.add_box(-0.6, 0.6, y(m), y(m) + 0.12, m - 13.0, m + 13.0, [0.65; 3], mat::INTERIOR);
            for x in [-37.0, 37.0] {
                for z in [a + 10.0, m + 10.0] {
                    b.add_box(x - 0.6, x + 0.6, y(z), y(z) + 0.5, z - 1.6, z + 1.6, self.neon, mat::GLOW);
                }
            }
        }
        for k in 0..8 {
            let x = -28.0 + 8.0 * k as f64;
            b.add_box(x - 2.0, x + 2.0, drop(x, z1) + 0.8, drop(x, z1) + 0.95, z1 - 44.0, z1 - 12.0, [0.65; 3], mat::INTERIOR);
        }
    }

    /// One building with its collider. `hgt` above the ground at `(x, z)`.
    #[allow(clippy::too_many_arguments)]
    fn high_rise(&self, g: &mut StructureGeo, x: f64, y: f64, z: f64, yaw: f64, hx: f64, hz: f64, hgt: f64, s: &dyn Fn(i32) -> f64, col: [f64; 3]) {
        let mut lights = Vec::new();
        let tone = 0.62 + 0.38 * s(5);
        let col = col.map(|v| (v * tone) as f32);
        let mut b = self.at(g, &mut lights, DVec3::new(x, y, z), yaw);
        let round = s(10) < 0.10 && hx.min(hz) > 9.0;
        let step = if hgt > 48.0 { hgt * (0.45 + 0.35 * s(7)) } else { hgt };
        if round {
            // Drum with a set-back crown
            let r = hx.min(hz);
            let n = if plain() { 10 } else { 14 };
            b.add_frustum(0.0, 0.0, -1.0, step, r, r * 0.94, n, col, mat::FACADE, true);
            if !plain() {
                for (y, r) in [(step, r * 0.94), (hgt, r * 0.55)].into_iter().take(if step < hgt { 2 } else { 1 }) {
                    crate::monuments::lathe(&mut b, (0.0, 0.0), &[(y - 0.4, r + 0.35), (y + 0.9, r + 0.5), (y + 0.92, r - 0.1), (y, r - 0.2)], 16, (0.0, 0.0), PALE, mat::PAINT);
                }
            }
            if step < hgt {
                b.add_frustum(0.0, 0.0, step, hgt, r * 0.7, r * 0.55, n, col, mat::FACADE, true);
                if plain() {
                    b.add_frustum(0.0, 0.0, step - 1.6, step + 0.4, r + 0.4, r + 0.4, 10, NEON[(s(9) * 6.0) as usize % 6], mat::GLOW, false);
                } else {
                    b.add_frustum(0.0, 0.0, step - 1.15, step - 0.45, r * 0.94 + 0.35, r * 0.94 + 0.35, 14, NEON[(s(9) * 6.0) as usize % 6], mat::GLOW, false);
                }
            }
        } else {
            tower(&mut b, hx, hz, -1.0, step, col, mat::FACADE);
            if step < hgt {
                tower(&mut b, hx * 0.70, hz * 0.70, step, hgt, col, mat::FACADE);
                if s(8) < 0.5 && !plain() {
                    // Edge of the roof garden, a thin line of light under it
                    tower(&mut b, hx + 0.45, hz + 0.45, step - 0.45, step + 0.35, PALE, mat::PAINT);
                    tower(&mut b, hx + 0.3, hz + 0.3, step - 1.15, step - 0.45, NEON[(s(9) * 6.0) as usize % 6], mat::GLOW);
                } else if s(8) < 0.5 {
                    tower(&mut b, hx + 0.5, hz + 0.5, step - 1.6, step + 0.4, NEON[(s(9) * 6.0) as usize % 6], mat::GLOW);
                }
            }
        }
        if !round && !plain() {
            let k = if step < hgt { 0.70 } else { 1.0 };
            crate::moon_shapes::roof(&mut b, hx * k, hz * k, hgt, s(15), hgt > 48.0 && hgt <= 150.0);
        }
        if hgt > 150.0 && !plain() {
            crate::monuments::lathe(&mut b, (0.0, 0.0), &[(hgt, 1.5), (hgt + 1.0, 0.8), (hgt + 14.0, 0.5), (hgt + 33.6, 0.14)], 7, (0.0, 0.0), PALE, mat::PAINT);
            tower(&mut b, 0.42, 0.42, hgt + 33.5, hgt + 34.5, RED, mat::BEACON);
        } else if hgt > 150.0 {
            tower(&mut b, 0.7, 0.7, hgt, hgt + 34.0, [0.4, 0.4, 0.45], mat::HULL);
            tower(&mut b, 1.5, 1.5, hgt + 33.0, hgt + 36.0, RED, mat::BEACON);
        }
        g.add_solid(x, z, hx, hz, yaw, y - 1.0, y + step);
        if step < hgt {
            g.add_solid(x, z, hx * 0.70, hz * 0.70, yaw, y + step, y + hgt);
        }
    }

    /// A building with a shop or a home on its ground floor, the door on the side of local `+z`; as long as there are not too
    /// many of them.
    #[allow(clippy::too_many_arguments)]
    fn town_house(&self, g: &mut StructureGeo, x: f64, y: f64, z: f64, yaw: f64, hx: f64, hz: f64, hgt: f64, s: &dyn Fn(i32) -> f64, col: [f64; 3], airlock: bool) {
        if g.venue.houses.len() >= 230 || hx < 4.5 || hz < 4.5 {
            return self.high_rise(g, x, y, z, yaw, hx, hz, hgt, s, col);
        }
        let wall = col.map(|v| (v * (0.62 + 0.38 * s(5))) as f32);
        Plot::new(self, g, [x, y, z], yaw).house(hx, hz, trade(s(13)), s(14) as f32, wall, mat::HULL, (self.seed % 8) as u8, airlock);
        if hgt > 8.0 {
            self.high_rise(g, x, y + SHELL_H + 0.98, z, yaw, hx, hz, hgt - SHELL_H - 1.0, s, col);
        }
    }

    /// Departure hall at `(0, z)` with ships on both sides.
    fn harbour(&self, g: &mut StructureGeo, z: f64) {
        Plot::new(self, g, [0.0, plain_y(0.0, z), z], 0.0).hall((self.seed % 8) as u8, true);
        g.air.push([0.0, z, 17.0]);
    }

    fn garden(&self, b: &mut LmBuilder<'_>, rad: f64, n: i32, q: &dyn Fn(i32) -> f64) {
        b.add_frustum(0.0, 0.0, 0.0, 1.2, rad, rad, 16, [0.05, 0.16, 0.05], mat::INTERIOR, true);
        for t in 0..n {
            let (ta, tr) = (q(20 + t) * TAU, rad * 0.8 * q(40 + t).sqrt());
            let th = 5.0 + 9.0 * q(60 + t);
            if !crate::habitat_shapes::plain() {
                crate::habitat_shapes::tree(b, tr * ta.cos(), 1.1, tr * ta.sin(), th, 1.4 + 0.18 * th, q(80 + t) < 0.35, true, [0.09, 0.32, 0.11], mat::PAINT);
                continue;
            }
            b.add_frustum(tr * ta.cos(), tr * ta.sin(), 1.0, th, 3.4, 0.4, 5, [0.05, 0.26, 0.09], mat::INTERIOR, false);
        }
    }

    // ------------------------------------------------------------------ towers in a crater

    fn build_crater(&self, g: &mut StructureGeo) {
        let r = Rng(self.seed);
        let city_r = self.flat;
        let mut lights = Vec::new();
        // Where the high buildings are: in the middle, along the wall, in two quarters, or nowhere in particular
        let skyline = if self.seed % 100 == 0 { 0 } else { (r.at(3, 0) * 4.0) as i32 };
        let hub = if self.seed % 100 == 0 { 0 } else { (r.at(3, 1) * 4.0) as i32 };
        let gardens = 0.06 + 0.16 * r.at(3, 2);
        let tall = (0.75 + 0.5 * r.at(3, 3)) * (city_r / 2600.0).sqrt();
        let palette: [[f64; 3]; 3] = [
            [[0.50, 0.54, 0.62], [0.36, 0.42, 0.52], [0.60, 0.58, 0.56]],
            [[0.62, 0.52, 0.42], [0.50, 0.40, 0.34], [0.66, 0.62, 0.55]],
            [[0.68, 0.70, 0.72], [0.56, 0.60, 0.64], [0.74, 0.72, 0.68]],
        ][if self.seed % 100 == 0 { 0 } else { (r.at(3, 4) * 3.0) as usize % 3 }];
        let bands = ((city_r - 130.0 - CITY_HUB_R) / CITY_BAND) as i32;
        {
            let mut b = self.at(g, &mut lights, DVec3::ZERO, 0.0);
            let (nr, na) = (24, 96);
            let up = b.up;
            for i in 0..nr {
                let (r0, r1) = (city_r * i as f64 / nr as f64, city_r * (i + 1) as f64 / nr as f64);
                for j in 0..na {
                    let p = |b: &LmBuilder<'_>, rad: f64, j: i32| {
                        let a = j as f64 * TAU / na as f64;
                        let (x, z) = (rad * a.sin(), rad * a.cos());
                        b.pt(x, drop(x, z) + 0.4, z)
                    };
                    let q = [p(&b, r0, j), p(&b, r0, j + 1), p(&b, r1, j + 1), p(&b, r1, j)];
                    b.push_quad(q[0], q[1], q[2], q[3], up, [0.12, 0.125, 0.14], mat::CITY_FLOOR);
                }
            }
            self.hub_spire(&mut b, hub, tall);
            // Elevated transit loop over a ring road
            let rr = CITY_HUB_R + (bands * 9 / 19).max(3) as f64 * CITY_BAND + CITY_ROAD * 0.5;
            for i in 0..144 {
                let at = |i: i32, y: f64| {
                    let a = i as f64 * TAU / 144.0;
                    let (x, z) = (rr * a.sin(), rr * a.cos());
                    [x, drop(x, z) + y, z]
                };
                b.add_strut(at(i, 44.0), at(i + 1, 44.0), 2.4, [0.55, 0.57, 0.62], mat::HULL);
                b.add_strut(at(i, 41.0), at(i + 1, 41.0), 0.5, self.neon, mat::GLOW);
                if i % 3 == 1 {
                    b.add_strut(at(i, 0.0), at(i, 42.0), 1.3, [0.35, 0.37, 0.42], mat::HULL);
                }
            }
        }
        match hub {
            1 => {
                for i in 0..3 {
                    let a = i as f64 * TAU / 3.0 + 0.5;
                    g.add_solid(78.0 * a.sin(), 78.0 * a.cos(), 24.0, 24.0, a, 0.0, 420.0 * tall);
                }
            }
            2 => g.add_solid(0.0, 0.0, 120.0, 120.0, 0.0, -2.0, 90.0),
            _ => {
                g.add_solid(0.0, 0.0, 74.0, 74.0, 0.0, -2.0, 74.0);
                g.add_solid(0.0, 0.0, 40.0, 40.0, 0.0, 0.0, 600.0 * tall);
            }
        }

        self.harbour(g, 205.0);
        g.venue.street(&circle(0.0, 0.0, 232.0, 20.0, plain_y), true);
        for s in [-1.0, 1.0] {
            let p = |x: f64, z: f64| [s * x, plain_y(x, z), z];
            g.venue.street(&[p(0.0, 189.0), p(30.0, 185.0), p(80.0, 180.0)], true);
            let e = g.venue.join(p(108.0, 205.0), 9.0).unwrap();
            let a = g.venue.join(p(80.0, 180.0), 2.0).unwrap();
            g.venue.link(a, e);
        }
        for k in 0..3 {
            let at = CITY_HUB_R + k as f64 * CITY_BAND;
            for rho in if k == 0 { vec![at + 20.0] } else { vec![at + 2.0, at + 20.0] } {
                g.venue.street(&circle(0.0, 0.0, rho, 24.0, plain_y), true);
            }
        }
        // Along one side of the avenues; the first of them is the runway
        for i in 1..12 {
            let a = i as f64 * TAU / 12.0;
            let mut last = None;
            for rho in [232.0, CITY_HUB_R + 20.0, CITY_HUB_R + CITY_BAND + 2.0, CITY_HUB_R + CITY_BAND + 20.0, CITY_HUB_R + 2.0 * CITY_BAND + 2.0, CITY_HUB_R + 2.0 * CITY_BAND + 20.0] {
                let (x, z) = (rho * a.sin() + 9.0 * a.cos(), rho * a.cos() - 9.0 * a.sin());
                let here = g.venue.join([x, plain_y(x, z), z], 4.0);
                if let (Some(p), Some(q)) = (last, here) {
                    g.venue.link(p, q);
                }
                last = here;
            }
        }
        for k in 0..bands {
            let rin = CITY_HUB_R + k as f64 * CITY_BAND + CITY_ROAD;
            let depth = CITY_BAND - CITY_ROAD;
            let rmid = rin + depth * 0.5;
            let blocks = city_blocks(rmid);
            for j in 0..blocks {
                let q = |c: i32| r.at(1000 + k * 512 + j, c);
                let a0 = j as f64 * TAU / blocks as f64;
                let half_street = |on: bool| if on { 13.0 } else { 6.0 };
                let per = blocks / 12;
                let (sa, sb) = (half_street(j % per == 0), half_street((j + 1) % per == 0));
                let arc = TAU * rmid / blocks as f64 - sa - sb;
                let mid = a0 + (sa + arc * 0.5) / rmid;
                let t = rmid / city_r;
                let falloff = match skyline {
                    1 => smoothstep(0.45, 0.95, t) * 0.8,
                    2 => (0.5 + 0.5 * (mid * 2.0 + r.at(3, 5) * 6.0).sin()).powi(3) * 0.9,
                    3 => 0.32,
                    _ => 1.0 - t.powf(0.75),
                };
                let place = |along: f64, out: f64| {
                    let a = mid + along / rmid;
                    let rad = rmid + out;
                    (rad * a.sin(), rad * a.cos(), a)
                };
                let clear = |x: f64, z: f64, m: f64| z < 0.0 || x.abs() > RUNWAY_HALF_W + m;

                if q(0) < gardens && k > 1 {
                    // Pressurised garden dome
                    let rad = (depth.min(arc) * 0.5 - 3.0).min(44.0);
                    let (x, z, a) = place(0.0, 0.0);
                    if clear(x, z, rad) {
                        let mut b = self.at(g, &mut lights, DVec3::new(x, drop(x, z), z), -a);
                        b.add_frustum(0.0, 0.0, 0.0, 3.0, rad + 2.0, rad + 1.0, 20, [0.6, 0.62, 0.66], mat::HULL, false);
                        b.add_frustum(0.0, 0.0, 3.0, 3.6, rad + 1.2, rad + 1.2, 20, self.neon, mat::GLOW, false);
                        self.garden(&mut b, rad, 12, &q);
                        for s in 0..6 {
                            let (e0, e1) = (s as f64 * TAU / 24.0, (s + 1) as f64 * TAU / 24.0);
                            b.add_frustum(0.0, 0.0, 3.0 + rad * 0.8 * e0.sin(), 3.0 + rad * 0.8 * e1.sin(),
                                rad * e0.cos(), (rad * e1.cos()).max(0.05), 20, [0.45, 0.75, 0.95], mat::GLASS, false);
                        }
                        g.add_solid(x, z, rad * 0.72, rad * 0.72, -a, -2.0, 3.0 + rad * 0.7);
                    }
                    continue;
                }
                let cols = ((arc / 44.0).round() as i32).max(1);
                for c in 0..cols {
                    for row in 0..2 {
                        let s = |n: i32| r.at(5000 + k * 512 + j, 16 * (c * 2 + row) + n);
                        if s(0) < 0.05 {
                            continue;
                        }
                        let lot = (arc / cols as f64, depth * 0.5);
                        let (x, z, a) = place((c as f64 + 0.5) * lot.0 - arc * 0.5, (row as f64 - 0.5) * lot.1);
                        let (hx, hz) = (lot.0 * (0.34 + 0.12 * s(1)), lot.1 * (0.34 + 0.11 * s(2)));
                        if !clear(x, z, hx.hypot(hz)) {
                            continue;
                        }
                        let mut hgt = 14.0 + (26.0 + 210.0 * falloff) * (0.18 + 0.95 * s(3).powi(2)) * tall;
                        if s(4) > 0.965 {
                            hgt = hgt * 1.5 + 60.0;
                        }
                        let col = palette[(s(6) * 3.0) as usize % 3];
                        if k < 2 && s(12) < 0.62 {
                            // Doors towards the ring roads
                            self.town_house(g, x, plain_y(x, z), z, if row == 0 { TAU * 0.5 - a } else { -a }, hx, hz, hgt, &s, col, true);
                        } else {
                            self.high_rise(g, x, drop(x, z), z, -a, hx, hz, hgt, &s, col);
                        }
                    }
                }
            }
        }
        // On the square around the hub: lamps, trees under glass with benches, what the first ones landed in.
        // The shader knows where the lamps stand
        if !plain() {
            let free = |x: f64, z: f64, m: f64| !(z > 0.0 && x.abs() < 62.0 + m);
            for i in 0..PLAZA_LAMPS {
                let a = (i as f64 + 0.5) * TAU / PLAZA_LAMPS as f64;
                let (x, z) = (PLAZA_LAMP_R * a.sin(), PLAZA_LAMP_R * a.cos());
                if !free(x, z, 0.0) || g.venue.passes(x, z, 0.6) { continue }
                let y = plain_y(x, z);
                let mut b = self.at(g, &mut lights, DVec3::new(x, y, z), if i % 2 == 0 { -a } else { TAU * 0.5 - a });
                crate::moon_shapes::street_lamp(&mut b, self.neon);
                g.add_solid(x, z, 0.2, 0.2, 0.0, y, y + 7.0);
            }
            let first = TAU * 0.5 + 0.13;
            let (lx, lz) = (170.0 * first.sin(), 170.0 * first.cos());
            for (rho, n) in if hub == 2 { vec![(214.0, 24)] } else { vec![(146.0, 14), (214.0, 24)] } {
                for i in 0..n {
                    let q = |k: i32| r.at(8200 + rho as i32, i * 8 + k);
                    let a = i as f64 * TAU / n as f64 + 0.05;
                    let (x, z) = (rho * a.sin(), rho * a.cos());
                    if q(0) < 0.16 || !free(x, z, 4.0) || (x - lx).hypot(z - lz) < 19.0 || g.venue.passes(x, z, 6.0) { continue }
                    let y = plain_y(x, z);
                    let mut b = self.at(g, &mut lights, DVec3::new(x, y, z), -a);
                    let h = 4.5 + 3.5 * q(1);
                    crate::moon_shapes::glass_tree(&mut b, h, q(2) < 0.3, self.neon);
                    let rim = 2.3 + 0.19 * h;
                    for s in if q(3) < 0.25 { vec![-1.0, 1.0] } else if q(3) < 0.62 { vec![1.0] } else { vec![-1.0] } {
                        crate::works::turned(&mut b, [s * (rim + 0.9), 0.0, 0.0], s * TAU * 0.25, 0.0, |b| crate::habitat_shapes::bench(b, 0.0, 1.25, 0.0, 1.0, [0.40, 0.41, 0.43], [0.16, 0.17, 0.19]));
                    }
                    drop_solid(g, x, z, rim, a, y, h + 2.0);
                }
            }
            if hub != 2 && !g.venue.passes(lx, lz, 11.0) {
                let y = plain_y(lx, lz);
                let mut b = self.at(g, &mut lights, DVec3::new(lx, y, lz), -first);
                crate::moon_shapes::old_lander(&mut b, self.neon);
                g.add_solid(lx, lz, 8.6, 8.6, -first, y - 1.0, y + 7.0);
            }
        }
        // Lamps along the inner ring roads, rovers left at their sides. The shader knows where the lamps stand
        if !plain() {
            for k in 0..bands.min(6) {
                let at = CITY_HUB_R + k as f64 * CITY_BAND;
                let rho = at + CITY_ROAD + 1.4;
                let n = lamps_round(at);
                let arc = TAU / city_blocks(at + 70.0) as f64;
                for i in 0..n {
                    let a = (i as f64 + 0.5) * TAU / n as f64;
                    // Not in the mouth of a side street, nor on the runway
                    let off = |a: f64| ((a / arc + 0.5).fract() - 0.5).abs() * arc * rho;
                    let clear = |x: f64, z: f64| !(z > 0.0 && x.abs() < RUNWAY_HALF_W + 8.0);
                    let (x, z) = (rho * a.sin(), rho * a.cos());
                    if off(a) > 15.0 && clear(x, z) && !g.venue.passes(x, z, 0.8) {
                        let mut b = self.at(g, &mut lights, DVec3::new(x, plain_y(x, z), z), TAU * 0.5 - a);
                        crate::moon_shapes::street_lamp(&mut b, self.neon);
                        g.add_solid(x, z, 0.2, 0.2, 0.0, plain_y(x, z), plain_y(x, z) + 7.0);
                    }
                    if k < 3 && r.at(8000 + k, i) < 0.24 {
                        let a = a + 9.0 / rho;
                        let rho = at + CITY_ROAD - 5.6;
                        let (x, z) = (rho * a.sin(), rho * a.cos());
                        if off(a) > 19.0 && clear(x, z) && !g.venue.passes(x, z, 2.6) {
                            let yaw = TAU * 0.25 - a;
                            let mut b = self.at(g, &mut lights, DVec3::new(x, plain_y(x, z), z), yaw);
                            crate::moon_shapes::rover(&mut b, HULLS[(r.at(8100 + k, i) * 6.0) as usize % 6]);
                            g.add_solid(x, z, 1.3, 2.3, yaw, plain_y(x, z), plain_y(x, z) + 1.8);
                        }
                    }
                }
            }
        }
        // Ring of pylons along the foot of the crater wall
        for i in 0..36 {
            let a = (i as f64 + 0.5) * TAU / 36.0;
            let (x, z) = ((city_r - 45.0) * a.sin(), (city_r - 45.0) * a.cos());
            let y = drop(x, z);
            let mut b = self.at(g, &mut lights, DVec3::new(x, y, z), a);
            if !plain() {
                crate::spire_shapes::light_mast(&mut b, self.neon);
                g.add_solid(x, z, 4.5, 4.5, a, y - 2.0, y + 96.0);
                continue;
            }
            b.add_frustum(0.0, 0.0, -2.0, 96.0, 15.0, 6.0, 6, [0.45, 0.48, 0.55], mat::HULL, true);
            for yy in [30.0, 62.0, 94.0] {
                b.add_frustum(0.0, 0.0, yy, yy + 2.0, 16.0 - yy * 0.09, 16.0 - yy * 0.09, 6, self.neon, mat::GLOW, true);
            }
            b.add_box(-1.5, 1.5, 98.0, 101.0, -1.5, 1.5, RED, mat::BEACON);
            g.add_solid(x, z, 10.0, 10.0, a, y - 2.0, y + 96.0);
        }
        // Spaceport beside the runway threshold
        for i in 0..8 {
            let (x, z) = (if i % 2 == 0 { -30.0 } else { 30.0 }, city_r - 420.0 + 48.0 * (i / 2) as f64);
            let mut b = self.at(g, &mut lights, DVec3::new(x, drop(x, z) + 0.4, z), if i % 2 == 0 { -1.57 } else { 1.57 });
            if r.at(900, i) < 0.6 {
                parked_ship(&mut b, 0.9, HULLS[i as usize % 6], self.neon, r.at(901, i));
            }
        }
    }

    /// What stands in the middle of a crater city.
    fn hub_spire(&self, b: &mut LmBuilder<'_>, kind: i32, k: f64) {
        let col = [0.42, 0.46, 0.54];
        let mast = |b: &mut LmBuilder<'_>, y: f64, h: f64| {
            b.add_strut([0.0, y, 0.0], [0.0, y + h, 0.0], 2.0, [0.5, 0.5, 0.55], mat::HULL);
            b.add_box(-3.0, 3.0, y + h - 2.0, y + h + 4.0, -3.0, 3.0, RED, mat::BEACON);
        };
        if !plain() && kind != 2 {
            let other = NEON[(self.seed as usize + 3) % 6];
            match kind {
                1 => crate::spire_shapes::three_towers(b, k, self.neon, other),
                3 => crate::spire_shapes::needle(b, k, self.neon, other),
                _ => crate::spire_shapes::stepped(b, k, self.neon, other),
            }
            return;
        }
        match kind {
            1 => {
                // Three towers holding a ring between them
                let h = 470.0 * k;
                for i in 0..3 {
                    let a = i as f64 * TAU / 3.0 + 0.5;
                    let (x, z) = (78.0 * a.sin(), 78.0 * a.cos());
                    for (y0, y1, r0, r1) in [(0.0, h * 0.5, 34.0, 27.0), (h * 0.5, h * 0.85, 25.0, 19.0), (h * 0.85, h, 17.0, 6.0)] {
                        b.add_frustum(x, z, y0, y1, r0, r1, 10, col, mat::FACADE, true);
                        b.add_frustum(x, z, y1 - 2.0, y1 + 0.5, r1 + 2.0, r1 + 2.0, 10, self.neon, mat::GLOW, true);
                    }
                }
                for (f, r) in [(0.34, 104.0), (0.62, 98.0)] {
                    b.add_frustum(0.0, 0.0, h * f, h * f + 13.0, r, r + 5.0, 32, col, mat::FACADE, true);
                    b.add_frustum(0.0, 0.0, h * f - 1.6, h * f, r + 1.0, r + 1.0, 32, self.neon, mat::GLOW, false);
                }
            }
            2 => {
                // Great hall under glass
                self.dome(b, 0.0, 0.0, 170.0, 0.72, 28, true);
                ring(b, 0.0, 168.0, 0.9, 28, [0.05, 0.15, 0.06], mat::INTERIOR);
                b.add_frustum(0.0, 0.0, 0.0, 96.0, 40.0, 16.0, 12, col, mat::FACADE, true);
                b.add_frustum(0.0, 0.0, 94.0, 96.6, 19.0, 19.0, 12, self.neon, mat::GLOW, true);
            }
            3 => {
                // Needle with saucers
                let h = 640.0 * k;
                b.add_frustum(0.0, 0.0, 0.0, 60.0, 88.0, 40.0, 16, col, mat::FACADE, true);
                b.add_frustum(0.0, 0.0, 60.0, h, 22.0, 9.0, 12, [0.60, 0.62, 0.66], mat::HULL, true);
                for (f, r) in [(0.42, 70.0), (0.66, 92.0), (0.84, 50.0)] {
                    let y = h * f;
                    b.add_frustum(0.0, 0.0, y - 16.0, y, 16.0, r, 28, [0.5, 0.52, 0.56], mat::HULL, false);
                    b.add_frustum(0.0, 0.0, y, y + 9.0, r, r, 28, col, mat::FACADE, false);
                    b.add_frustum(0.0, 0.0, y + 9.0, y + 11.0, r + 1.5, r + 1.5, 28, self.neon, mat::GLOW, false);
                    b.add_frustum(0.0, 0.0, y + 11.0, y + 22.0, r, 12.0, 28, [0.5, 0.52, 0.56], mat::HULL, true);
                }
                mast(b, h, 120.0);
            }
            _ => {
                // Stepped tower wrapped in light, crowned by a mast
                let (mut y, mut rad) = (0.0, 92.0);
                for i in 0..9 {
                    let hgt = (74.0 - 3.0 * i as f64) * k;
                    let r1 = rad * 0.84;
                    b.add_frustum(0.0, 0.0, y, y + hgt, rad, r1, 12, col, mat::FACADE, true);
                    b.add_frustum(0.0, 0.0, y + hgt - 2.0, y + hgt + 0.6, r1 + 2.5, r1 + 2.5, 12, if i % 2 == 0 { self.neon } else { NEON[0] }, mat::GLOW, true);
                    y += hgt;
                    rad = r1 * 0.94;
                }
                mast(b, y, 170.0);
            }
        }
    }

    // ------------------------------------------------------------------ glass domes

    /// Glass shell with its ribs, `flat` as high as it is wide at the foot.
    #[allow(clippy::too_many_arguments)]
    fn dome(&self, b: &mut LmBuilder<'_>, x: f64, z: f64, rad: f64, flat: f64, n: usize, wall: bool) {
        const BANDS: i32 = 6;
        let y0 = if wall { DOME_WALL_M } else { 0.0 };
        let at = |s: i32| {
            let e = s as f64 * TAU / (4.0 * BANDS as f64);
            (rad * e.cos(), y0 + rad * flat * e.sin())
        };
        for s in 0..BANDS {
            let ((r0, h0), (r1, h1)) = (at(s), at(s + 1));
            b.add_frustum(x, z, h0, h1, r0, r1.max(0.05), n, [0.45, 0.75, 0.95], mat::GLASS_PLAIN, false);
            let w = (rad * 0.005).max(0.5);
            for i in 0..n {
                let p = |r: f64, h: f64, i: usize| {
                    let a = i as f64 * TAU / n as f64;
                    [x + r * a.cos(), h, z + r * a.sin()]
                };
                if i % 2 == 0 {
                    b.add_strut(p(r0, h0, i), p(r1, h1, i), w, PALE, mat::HULL);
                }
                if s > 0 {
                    b.add_strut(p(r0, h0, i), p(r0, h0, i + 1), w * 0.8, if s == 3 { self.neon } else { PALE }, if s == 3 { mat::GLOW } else { mat::HULL });
                }
            }
        }
    }

    /// A town of its own under glass. `gates` are the directions of its ways in.
    fn dome_town(&self, g: &mut StructureGeo, x: f64, z: f64, rad: f64, id: i32, gates: &[f64]) {
        let r = Rng(self.seed + 31 * id);
        let y = drop(x, z) + 0.4;
        let mut lights = Vec::new();
        const N: usize = 32;
        let flat = 0.60 + 0.16 * r.at(0, 0);
        let open = |a: f64| gates.iter().any(|g| ((a - g + TAU * 1.5).rem_euclid(TAU) - TAU * 0.5).abs() * rad < GATE_HALF_M);
        let green = r.at(0, 1) < 0.35;
        {
            let mut b = self.at(g, &mut lights, DVec3::new(x, y, z), 0.0);
            ring(&mut b, 0.0, rad, 0.25, 32, if green { [0.06, 0.15, 0.06] } else { [0.24, 0.24, 0.23] }, mat::INTERIOR);
            self.dome(&mut b, 0.0, 0.0, rad, flat, N, true);
        }
        // Its floor, in strips
        let strips = (rad / 9.0).ceil() as i32;
        for i in 0..strips {
            let w = rad / strips as f64;
            let c = -rad + w * (2 * i + 1) as f64;
            g.add_solid(x, z + c, (rad * rad - (c.abs() - w).max(0.0).powi(2)).sqrt() - 1.0, w, 0.0, y - 2.0, y + 0.25);
        }
        g.air.push([x, z, rad - 1.0]);
        // Foot of the dome in short straight walls, and the glass above it
        let n = (TAU * rad / 9.0).round() as i32;
        for i in 0..n {
            let a = (i as f64 + 0.5) * TAU / n as f64;
            let half = TAU * rad / n as f64 * 0.5;
            let shut = !open(a);
            let mut b = self.at(g, &mut lights, DVec3::new(x + rad * a.sin(), y, z + rad * a.cos()), -a);
            let y0 = if shut { -1.0 } else { DOME_WALL_M - 2.0 };
            b.add_box(-half, half, y0, DOME_WALL_M, -1.2, 1.2, PALE, mat::HULL);
            b.add_box(-half, half, DOME_WALL_M, DOME_WALL_M + 0.8, -1.5, 1.5, self.neon, mat::GLOW);
            if shut {
                g.add_solid(x + rad * a.sin(), z + rad * a.cos(), half, 1.2, -a, y - 2.0, y + DOME_WALL_M);
            }
        }
        for s in 0..5 {
            let e = |s: i32| s as f64 * TAU / 24.0;
            let (r0, r1) = (rad * e(s).cos(), rad * e(s + 1).cos());
            let (h0, h1) = (y + DOME_WALL_M + rad * flat * e(s).sin(), y + DOME_WALL_M + rad * flat * e(s + 1).sin());
            for i in 0..24 {
                let a = (i as f64 + 0.5) * TAU / 24.0;
                let m = (r0 + r1) * 0.5;
                g.add_solid(x + m * a.sin(), z + m * a.cos(), m * 0.133, (r0 - r1) * 0.5 + 0.6, -a, h0, h1);
            }
        }
        // Rings of houses around a square, streets towards the gates
        let height = |rho: f64| DOME_WALL_M + rad * flat * (1.0 - (rho / rad).powi(2)).max(0.0).sqrt();
        let square = rad * 0.16;
        let mut rho = square + 16.0;
        let mut k = 0;
        while rho < rad - 26.0 {
            let blocks = ((TAU * rho / 34.0) as i32).max(5);
            for j in 0..blocks {
                let s = |n: i32| r.at(100 + k * 200 + j, n);
                let a = (j as f64 + 0.5) * TAU / blocks as f64;
                if gates.iter().any(|g| ((a - g + TAU * 1.5).rem_euclid(TAU) - TAU * 0.5).abs() * rho < 20.0) {
                    continue;
                }
                let (px, pz) = (x + rho * a.sin(), z + rho * a.cos());
                if s(0) < if green { 0.55 } else { 0.18 } {
                    let mut b = self.at(g, &mut lights, DVec3::new(px, y, pz), 0.0);
                    for t in 0..4 {
                        let (tx, tz) = ((s(20 + t) - 0.5) * 20.0, (s(30 + t) - 0.5) * 20.0);
                        let h = 6.0 + 7.0 * s(40 + t);
                        if !crate::habitat_shapes::plain() {
                            crate::habitat_shapes::tree(&mut b, tx, 0.0, tz, h, 3.2, t == 3, true, [0.09, 0.32, 0.11], mat::PAINT);
                            continue;
                        }
                        b.add_frustum(tx, tz, 0.0, h * 0.3, 0.4, 0.3, 4, [0.20, 0.13, 0.08], mat::INTERIOR, false);
                        b.add_frustum(tx, tz, h * 0.3, h, 3.2, 0.5, 6, [0.06, 0.28, 0.09], mat::INTERIOR, true);
                    }
                    continue;
                }
                let (hx, hz) = (9.0 + 5.0 * s(1), 8.0 + 4.0 * s(2));
                let hgt = (8.0 + 0.75 * height(rho + hz) * s(3).powf(1.4)).min(height(rho + hz) * 0.86 - 4.0);
                self.town_house(g, px, y + 0.25, pz, -a, hx, hz, hgt, &s, [[0.66, 0.60, 0.52], [0.52, 0.56, 0.62], [0.70, 0.70, 0.68]][(s(6) * 3.0) as usize % 3], false);
            }
            rho += 40.0;
            k += 1;
        }
        // Streets: around the square, behind every ring of houses, and out through the gates
        let floor = |_: f64, _: f64| y + 0.25;
        let mut rings = vec![square + 0.5];
        rings.extend((0..k).map(|k| square + 36.0 + 40.0 * k as f64).filter(|q| *q < rad - 3.0));
        for &q in &rings {
            g.venue.street(&circle(x, z, q, 12.0, floor), false);
        }
        for a in gates {
            let ids: Vec<u32> = rings.iter().filter_map(|q| g.venue.join([x + q * a.sin(), y + 0.25, z + q * a.cos()], 3.0)).collect();
            ids.windows(2).for_each(|w| g.venue.link(w[0], w[1]));
            let out = g.venue.node([x + rad * a.sin(), y + 0.25, z + rad * a.cos()], false);
            g.venue.link(ids[ids.len() - 1], out);
        }
        // Benches and stalls on the square, more benches along the streets
        let n = (square / 3.2) as i32;
        for i in 0..n {
            let a = (i as f64 + 0.5) * TAU / n as f64;
            let q = square * 0.78;
            let mut lot = Plot::new(self, g, [x + q * a.sin(), y + 0.25, z + q * a.cos()], -a);
            if i % 3 == 1 && square > 20.0 {
                lot.stall([[0.70, 0.15, 0.07], [0.15, 0.42, 0.36], [0.74, 0.50, 0.13]][i as usize / 3 % 3], [0.5, 0.5, 0.5]);
            } else {
                lot.bench(0.0, 0.0, 4, if i % 2 == 0 { 1.0 } else { -1.0 }, false);
            }
        }
        for (k, q) in rings.iter().enumerate().skip(1) {
            for i in 0..(q / 14.0) as i32 {
                let a = (i as f64 + r.at(70 + k as i32, i)) * TAU / (q / 14.0).floor();
                let mut lot = Plot::new(self, g, [x + (q + 2.6) * a.sin(), y + 0.25, z + (q + 2.6) * a.cos()], -a);
                if i % 3 == 0 {
                    lot.perch(-0.5, 0.0, (1.0, 0.1), Pose::Stand, false);
                    lot.perch(0.6, 0.1, (-1.0, 0.0), Pose::Stand, false);
                } else {
                    lot.bench(0.0, 0.0, 3, -1.0, false);
                }
            }
        }
        let mut b = self.at(g, &mut lights, DVec3::new(x, y, z), 0.0);
        if !plain() {
            return crate::moon_shapes::fountain(&mut b, square * 0.5, rad * flat * 0.45, self.neon);
        }
        b.add_frustum(0.0, 0.0, 0.2, 1.2, square * 0.55, square * 0.5, 20, PALE, mat::INTERIOR, false);
        ring(&mut b, 0.0, square * 0.5, 0.9, 20, [0.05, 0.30, 0.42], mat::GLOW);
        b.add_frustum(0.0, 0.0, 0.9, rad * flat * 0.45, 2.2, 0.4, 8, self.neon, mat::GLOW, true);
    }

    fn build_domes(&self, g: &mut StructureGeo) {
        let r = Rng(self.seed);
        self.plain(g, 0.0, self.flat * 0.44);
        let main = self.flat * (0.21 + 0.06 * r.at(1, 0));
        let n = 5 + (r.at(1, 1) * 4.0) as i32;
        // The runway takes the gap straight ahead
        let around: Vec<(f64, f64, f64)> = (0..n)
            .map(|i| {
                let a = (i as f64 + 0.5) * TAU / n as f64;
                let rad = (self.flat * (0.10 + 0.075 * r.at(2, i))).min(self.flat * 0.62 * (a.sin().abs()).max(if a.cos() < 0.0 { 1.0 } else { 0.0 }) - 70.0).max(70.0);
                (a, self.flat * (0.60 + 0.08 * r.at(3, i)), rad)
            })
            .collect();
        let mut gates: Vec<f64> = around.iter().map(|d| d.0).collect();
        gates.push(0.0);
        self.dome_town(g, 0.0, 0.0, main, 1, &gates);
        let mut lights = Vec::new();
        for (i, &(a, dist, rad)) in around.iter().enumerate() {
            let (x, z) = (dist * a.sin(), dist * a.cos());
            self.dome_town(g, x, z, rad, 2 + i as i32, &[a + TAU * 0.5, a]);
            // Glazed way to the middle
            let (z0, z1) = (main - 1.0, dist - rad + 1.0);
            let y = drop(x * 0.5, z * 0.5) + 0.4;
            let mut b = self.at(g, &mut lights, DVec3::new(0.0, y, 0.0), -a);
            let bays = ((z1 - z0) / 22.0).ceil() as i32;
            for k in 0..bays {
                let at = |k: i32| z0 + (z1 - z0) * k as f64 / bays as f64;
                vault(&mut b, 9.0, at(k) + 1.0, at(k + 1) - 1.0, if k % 2 == 0 { PALE } else { [0.5, 0.52, 0.56] }, mat::HULL, true);
                vault(&mut b, 9.5, at(k) - 1.0, at(k) + 1.0, self.neon, mat::GLOW, true);
            }
            let way: Vec<[f64; 3]> = (0..=bays).map(|k| {
                let d = z0 + (z1 - z0) * k as f64 / bays as f64;
                g.air.push([d * a.sin(), d * a.cos(), 9.0]);
                [d * a.sin(), plain_y(d * a.sin(), d * a.cos()), d * a.cos()]
            }).collect();
            let ids = g.venue.street(&way[1..way.len() - 1], false);
            for (id, p) in [(ids[0], way[0]), (ids[ids.len() - 1], way[way.len() - 1])] {
                // The gates have nodes already, a little above the ground outside
                if let Some(k) = g.venue.join(p, 2.0) {
                    g.venue.link(id, k);
                }
            }
            for s in [-1.0, 1.0] {
                let (c, sn) = (a.cos(), a.sin());
                let m = (z0 + z1) * 0.5;
                g.add_solid(m * sn + s * 8.6 * c, m * c - s * 8.6 * sn, 0.8, (z1 - z0) * 0.5, -a, y - 1.0, y + 7.0);
            }
        }
        // From the gate in front to the departure hall
        {
            let zh = main + 62.0;
            let y = plain_y(0.0, main + 20.0);
            let mut b = self.at(g, &mut lights, DVec3::new(0.0, y, 0.0), 0.0);
            for k in 0..3 {
                let z0 = main - 1.0 + 16.5 * k as f64;
                vault(&mut b, 9.0, z0 + 0.5, z0 + 16.0, if k % 2 == 0 { PALE } else { [0.5, 0.52, 0.56] }, mat::HULL, true);
                vault(&mut b, 9.5, z0 - 0.5, z0 + 0.5, self.neon, mat::GLOW, true);
            }
            for s in [-1.0, 1.0] {
                g.add_solid(s * 8.6, main + 24.0, 0.8, 25.0, 0.0, y - 1.0, y + 7.0);
            }
            self.harbour(g, zh);
            let ids = g.venue.street(&[[0.0, plain_y(0.0, main + 3.0), main + 3.0], [0.0, plain_y(0.0, main + 25.0), main + 25.0], [0.0, plain_y(0.0, zh) + 0.10, zh - 16.0]], false);
            if let Some(k) = g.venue.join([0.0, y + 0.2, main], 2.0) {
                g.venue.link(ids[0], k);
            }
        }
        // Masts, tanks and ships between the domes
        for i in 0..n {
            let a = i as f64 * TAU / n as f64;
            let (x, z) = (self.flat * 0.84 * (a + 0.12).sin(), self.flat * 0.84 * (a + 0.12).cos());
            if z > 0.0 && x.abs() < 110.0 {
                continue;
            }
            let y = drop(x, z) + 0.4;
            let mut b = self.at(g, &mut lights, DVec3::new(x, y, z), a);
            for k in 0..3 {
                b.add_frustum(-30.0 + 30.0 * k as f64, 0.0, 0.0, 26.0, 12.0, 12.0, 14, STEEL, mat::HULL, true);
                b.add_frustum(-30.0 + 30.0 * k as f64, 0.0, 26.0, 31.0, 12.0, 4.0, 14, PALE, mat::HULL, true);
            }
            b.add_strut([0.0, 0.0, 34.0], [0.0, 110.0, 34.0], 1.2, PALE, mat::HULL);
            b.add_box(-1.5, 1.5, 109.0, 112.0, 32.5, 35.5, RED, mat::BEACON);
            g.add_solid(x, z, 43.0, 13.0, a, y - 1.0, y + 30.0);
        }
        self.parking(g, self.flat * 0.70);
    }

    /// Stores, tanks, small homes and masts wherever there is room, `from` the middle outwards.
    fn outskirts(&self, g: &mut StructureGeo, tries: i32, from: f64) {
        let r = Rng(self.seed + 4000);
        let mut lights = Vec::new();
        for i in 0..tries {
            let q = |n: i32| r.at(i, n);
            let (a, d) = (q(0) * TAU, self.flat * (from * from + (0.90 * 0.90 - from * from) * q(1)).sqrt());
            // In rows along the ring roads
            let d = (d / 74.0).round() * 74.0;
            let (x, z) = (d * a.sin(), d * a.cos());
            let y = drop(x, z) + 0.4;
            let free = !g.venue.passes(x, z, 36.0) && (0..9).all(|k| {
                let (dx, dz) = if k == 0 { (0.0, 0.0) } else { let b = k as f64 * TAU / 8.0; (24.0 * b.sin(), 24.0 * b.cos()) };
                g.push_out(DVec3::new(x + dx, y + 2.0, z + dz), 5.0, false).is_none()
            });
            if !free || z > 0.0 && x.abs() < 120.0 || d > self.flat * 0.93 {
                continue;
            }
            let mut b = self.at(g, &mut lights, DVec3::new(x, y, z), -a);
            let (hx, hz, h) = match (q(2) * 6.0) as i32 {
                0 | 1 => {
                    // Containers
                    for k in 0..12 {
                        let (u, v) = ((k % 4) as f64, (k / 4) as f64);
                        let n = (r.at(i, 20 + k) * 4.0) as i32;
                        for s in 0..n {
                            let col: [f32; 3] = [[0.72, 0.30, 0.10], [0.16, 0.38, 0.56], [0.58, 0.55, 0.50], [0.20, 0.42, 0.24]][(r.at(i, 40 + k * 3 + s) * 4.0) as usize % 4];
                            if !plain() {
                                crate::moon_shapes::container(&mut b, [-15.0 + 7.8 * u, 2.95 * s as f64, -20.0 + 14.0 * v], [6.4, 2.9, 12.0], col.map(|c| c * 0.8));
                                continue;
                            }
                            b.add_box(-15.0 + 7.8 * u, -8.6 + 7.8 * u, 3.0 * s as f64, 3.0 * s as f64 + 2.9, -20.0 + 14.0 * v, -8.0 + 14.0 * v, col, mat::HULL);
                        }
                    }
                    (15.0, 20.0, 5.0)
                }
                2 if !plain() => {
                    crate::moon_shapes::tanks(&mut b, self.neon);
                    (17.0, 8.0, 14.0)
                }
                3 if !plain() => {
                    crate::moon_shapes::shed(&mut b, 19.0, 11.0, 9.0, HULLS[(q(3) * 6.0) as usize % 6], self.neon);
                    (19.0, 11.0, 9.0)
                }
                4 if !plain() => {
                    crate::moon_shapes::mast(&mut b, 34.0);
                    (1.0, 1.0, 34.0)
                }
                2 => {
                    for s in [-9.5, 9.5] {
                        b.add_frustum(s, 0.0, 0.0, 14.0, 8.0, 8.0, 14, PALE, mat::HULL, false);
                        b.add_frustum(s, 0.0, 14.0, 17.0, 8.0, 2.0, 14, PALE, mat::HULL, true);
                        b.add_frustum(s, 0.0, 9.0, 9.7, 8.15, 8.15, 14, self.neon, mat::GLOW, false);
                    }
                    (17.0, 8.0, 14.0)
                }
                3 => {
                    b.add_box(-19.0, 19.0, 0.0, 9.0, -11.0, 11.0, HULLS[(q(3) * 6.0) as usize % 6], mat::HULL);
                    b.add_box(-19.2, 19.2, 6.0, 7.4, -11.2, 11.2, WARM, mat::GLOW);
                    b.add_box(-5.0, 5.0, 9.0, 12.0, -4.0, 4.0, STEEL, mat::HULL);
                    (19.0, 11.0, 9.0)
                }
                4 => {
                    // Light mast
                    b.add_strut([0.0, 0.0, 0.0], [0.0, 34.0, 0.0], 0.5, STEEL, mat::HULL);
                    b.add_box(-3.0, 3.0, 33.0, 34.2, -0.6, 0.6, [1.0, 0.95, 0.85], mat::GLOW);
                    (1.0, 1.0, 34.0)
                }
                _ => {
                    for s in [-13.0, 0.0, 13.0] {
                        let mut b = self.at(g, &mut lights, DVec3::new(x + s * a.cos(), y, z - s * a.sin()), -a);
                        if !plain() {
                            crate::moon_shapes::shelter(&mut b, 5.5, -13.0, 13.0, PALE, self.neon);
                            continue;
                        }
                        vault(&mut b, 5.5, -13.0, 13.0, PALE, mat::HULL, false);
                        b.add_box(-5.6, 5.6, 1.6, 2.5, -9.0, 9.0, WARM, mat::GLOW);
                        b.add_box(-1.5, 1.5, 0.0, 3.0, 13.0, 13.3, self.neon, mat::GLOW);
                    }
                    (18.0, 13.0, 5.0)
                }
            };
            g.add_solid(x, z, hx, hz, -a, y - 1.0, y + h);
        }
    }

    /// Ships beside the runway.
    fn parking(&self, g: &mut StructureGeo, z0: f64) {
        let mut lights = Vec::new();
        let r = Rng(self.seed);
        for i in 0..8 {
            let s = if i % 2 == 0 { -1.0 } else { 1.0 };
            let (x, z) = (s * 66.0, z0 + 40.0 * (i / 2) as f64);
            let y = drop(x, z) + 0.45;
            let mut b = self.at(g, &mut lights, DVec3::new(x, y, z), s * 1.57);
            ring(&mut b, 14.0, 14.8, 0.1, 24, self.neon, mat::GLOW);
            if r.at(900, i) < 0.7 {
                parked_ship(&mut b, 1.0, HULLS[i as usize % 6], self.neon, r.at(901, i));
                g.add_solid(x, z, 5.5, 8.5, s * 1.57, y, y + 4.0);
            }
        }
    }

    // ------------------------------------------------------------------ terraces down a shaft

    fn build_shaft(&self, g: &mut StructureGeo) {
        let r = Rng(self.seed);
        let p = SHAFT * self.flat;
        self.plain(g, p, p + 70.0);
        let (step, width) = (p * SHAFT_DEPTH / TERRACES as f64, p * TERRACE_W);
        let mut lights = Vec::new();
        const N: i32 = 64;
        {
            let mut b = self.at(g, &mut lights, DVec3::ZERO, 0.0);
            // Lip with a parapet of light
            ring(&mut b, p - 3.0, p + 34.0, 0.7, N, PALE, mat::PAVING);
            for k in 0..TERRACES {
                let ro = p - k as f64 * width;
                let (y1, y0) = (-(k as f64) * step, -(k + 1) as f64 * step);
                let ri = if k + 1 == TERRACES { 0.0 } else { ro - width };
                for i in 0..N {
                    let at = |b: &LmBuilder<'_>, r: f64, y: f64, i: i32| {
                        let a = i as f64 * TAU / N as f64;
                        b.pt(r * a.sin(), y, r * a.cos())
                    };
                    let am = (i as f64 + 0.5) * TAU / N as f64;
                    let inward = b.right.scale(-am.sin()).sub(b.fwd.scale(am.cos()));
                    let q = [at(&b, ro, y0, i), at(&b, ro, y0, i + 1), at(&b, ro, y1, i + 1), at(&b, ro, y1, i)];
                    b.push_quad(q[0], q[1], q[2], q[3], inward, [0.46, 0.46, 0.48], mat::FACADE);
                    let e = |y: f64, i: i32| {
                        let a = i as f64 * TAU / N as f64;
                        [(ro - 0.6) * a.sin(), y, (ro - 0.6) * a.cos()]
                    };
                    let line = if k % 2 == 0 { self.neon } else { WARM };
                    if plain() {
                        b.add_strut(e(y1 + 0.9, i), e(y1 + 0.9, i + 1), 0.55, line, mat::GLOW);
                    } else {
                        // Coping of the parapet with a thin line of light under it
                        b.add_strut(e(y1 + 0.6, i), e(y1 + 0.6, i + 1), 0.45, [0.50, 0.50, 0.51], mat::PAINT);
                        b.add_strut(e(y1 + 1.12, i), e(y1 + 1.12, i + 1), 0.10, STEEL, mat::PAINT);
                        let u = |y: f64, i: i32| { let p = e(y, i); [p[0] * (1.0 - 0.5 / ro), p[1], p[2] * (1.0 - 0.5 / ro)] };
                        b.add_strut(u(y1 + 0.35, i), u(y1 + 0.35, i + 1), 0.10, line, mat::GLOW);
                    }
                }
                if k + 1 == TERRACES && !plain() {
                    // Paths through the garden at the bottom
                    for q in [0.30, 0.62] {
                        ring(&mut b, ro * q, ro * q + 5.0, y0 + 0.06, N, [0.30, 0.27, 0.22], mat::INTERIOR);
                    }
                }
                ring(&mut b, ri, ro, y0, N, if k + 1 == TERRACES { [0.05, 0.14, 0.06] } else { [0.26, 0.26, 0.27] }, mat::INTERIOR);
            }
        }
        for k in 0..TERRACES {
            let ro = p - k as f64 * width;
            let ri = if k + 1 == TERRACES { 0.0 } else { ro - width };
            let y0 = -(k + 1) as f64 * step;
            let n = 40;
            for i in 0..n {
                let a = (i as f64 + 0.5) * TAU / n as f64;
                let half = ro * (TAU * 0.5 / n as f64).tan();
                // Deck, and the wall behind it
                let (m, h) = if ri > 0.0 { ((ro + ri) * 0.5, width * 0.5 + 1.0) } else { (ro * 0.5, ro * 0.5) };
                g.add_solid(m * a.sin(), m * a.cos(), half, h, -a, y0 - 8.0, y0);
                g.add_solid((ro + 3.0) * a.sin(), (ro + 3.0) * a.cos(), half, 3.0, -a, y0, y0 + step - 0.3);
            }
            let lift = 0.35;
            if (0..5).contains(&k) {
                g.venue.street(&circle(0.0, 0.0, ri + 13.0, 16.0, |_, _| y0), true);
                Plot::new(self, g, [(ro - 3.5) * f64::sin(lift), y0, (ro - 3.5) * f64::cos(lift)], TAU * 0.5 - lift).booth(0, [0.62, 0.64, 0.68]);
                for i in 0..14 {
                    let a = (i as f64 + r.at(80 + k, i)) * TAU / 14.0;
                    let mut lot = Plot::new(self, g, [(ri + 8.5) * a.sin(), y0, (ri + 8.5) * a.cos()], TAU * 0.5 - a);
                    if i % 3 == 0 {
                        lot.perch(0.0, 0.0, (0.0, 1.0), Pose::Stand, false);
                    } else {
                        lot.bench(0.0, 0.0, 3, 1.0, false);
                    }
                }
            }
            // Houses against the wall, trees along the edge
            let count = (TAU * ro / 30.0) as i32;
            for j in 0..count {
                let s = |n: i32| r.at(300 + k * 256 + j, n);
                let a = (j as f64 + 0.5) * TAU / count as f64;
                if s(0) < 0.68 && (a - lift).abs() * ro > 18.0 {
                    let (hx, hz) = (8.0 + 5.0 * s(1), width * (0.17 + 0.08 * s(2)));
                    let rho = ro - hz - 1.0;
                    let col = [[0.66, 0.58, 0.48], [0.50, 0.55, 0.62], [0.70, 0.70, 0.68]][(s(6) * 3.0) as usize % 3];
                    let hgt = step * (0.3 + 0.62 * s(3));
                    if k < 5 && s(12) < 0.62 {
                        self.town_house(g, rho * a.sin(), y0, rho * a.cos(), TAU * 0.5 - a, hx, hz, hgt, &s, col, true);
                    } else {
                        self.high_rise(g, rho * a.sin(), y0, rho * a.cos(), -a, hx, hz, hgt, &s, col);
                    }
                }
                if ri > 0.0 && s(11) < 0.6 {
                    let rho = ri + 5.0;
                    let mut b = self.at(g, &mut lights, DVec3::new(rho * a.sin(), y0, rho * a.cos()), 0.0);
                    if !plain() {
                        crate::moon_shapes::tub(&mut b, 5.0 + 4.0 * s(12), s(13) < 0.3);
                        continue;
                    }
                    b.add_frustum(0.0, 0.0, 0.0, 2.0, 1.6, 1.6, 6, STEEL, mat::INTERIOR, false);
                    b.add_frustum(0.0, 0.0, 1.5, 6.0 + 4.0 * s(12), 2.8, 0.4, 6, [0.06, 0.28, 0.09], mat::INTERIOR, false);
                }
            }
        }
        // Column of lifts through the middle, with bridges to some of the terraces
        let (bottom, top) = (-(TERRACES as f64) * step, p * (0.30 + 0.25 * r.at(1, 0)));
        let core = p * 0.075;
        if !plain() {
            // Trees of the garden at the bottom, clear of the paths
            let ro = p - (TERRACES - 1) as f64 * width;
            for i in 0..110 {
                let (a, q) = (TAU * r.at(6000, i), 0.24 + 0.48 * r.at(6001, i).sqrt());
                if [0.30, 0.62].iter().any(|c| (ro * (q - c) - 2.5).abs() < 6.0) {
                    continue;
                }
                let mut b = self.at(g, &mut lights, DVec3::new(ro * q * a.sin(), bottom, ro * q * a.cos()), a);
                let h = 7.0 + 8.0 * r.at(6002, i);
                crate::habitat_shapes::tree(&mut b, 0.0, 0.0, 0.0, h, 1.6 + 0.2 * h, r.at(6003, i) < 0.3, true, [0.09, 0.32, 0.11], mat::PAINT);
            }
            let decks: Vec<f64> = (0..TERRACES - 1).map(|k| -(k + 1) as f64 * step).collect();
            let mut b = self.at(g, &mut lights, DVec3::ZERO, 0.0);
            crate::moon_shapes::lift_column(&mut b, bottom, top, core, &decks, self.neon);
        } else {
            let mut b = self.at(g, &mut lights, DVec3::ZERO, 0.0);
            b.add_frustum(0.0, 0.0, bottom, top, core, core * 0.8, 16, [0.50, 0.54, 0.62], mat::FACADE, true);
            for i in 0..12 {
                let y = bottom + (top - bottom) * (i as f64 + 1.0) / 12.0;
                b.add_frustum(0.0, 0.0, y - 1.6, y, core + 1.5, core + 1.5, 16, if i % 2 == 0 { self.neon } else { NEON[(self.seed as usize + 2) % 6] }, mat::GLOW, true);
            }
            b.add_frustum(0.0, 0.0, top, top + 14.0, core * 0.8, core * 2.0, 20, PALE, mat::HULL, false);
            b.add_frustum(0.0, 0.0, top + 14.0, top + 24.0, core * 2.0, core * 2.0, 20, [0.5, 0.54, 0.6], mat::FACADE, true);
            b.add_strut([0.0, top + 24.0, 0.0], [0.0, top + 90.0, 0.0], 1.4, PALE, mat::HULL);
            b.add_box(-2.0, 2.0, top + 89.0, top + 93.0, -2.0, 2.0, RED, mat::BEACON);
        }
        g.add_solid(0.0, 0.0, core * 0.8, core * 0.8, 0.0, bottom, top + 24.0);
        for k in 0..TERRACES - 1 {
            let y0 = -(k + 1) as f64 * step;
            let reach = p - (k + 1) as f64 * width + 2.0;
            for i in 0..(2 + k % 2) {
                let a = k as f64 * 0.9 + r.at(5, k) + i as f64 * TAU / (2 + k % 2) as f64;
                let mut b = self.at(g, &mut lights, DVec3::new(0.0, y0, 0.0), -a);
                if !plain() {
                    crate::moon_shapes::bridge(&mut b, core * 0.9, reach, core, self.neon);
                } else {
                    b.add_box(-4.5, 4.5, -1.6, 0.0, core * 0.7, reach, [0.34, 0.35, 0.38], mat::INTERIOR);
                }
                for s in if plain() { vec![-4.5, 4.5] } else { vec![] } {
                    b.add_box(s - 0.2, s + 0.2, 0.0, 1.1, core, reach, self.neon, mat::GLOW);
                }
                let m = (core * 0.7 + reach) * 0.5;
                g.add_solid(m * a.sin(), m * a.cos(), 4.5, (reach - core * 0.7) * 0.5, -a, y0 - 1.6, y0);
            }
        }
        // Ground around the edge, where the square slabs of the plain would reach over the hole
        for (r0, r1, y) in [(p - 3.0, p + 34.0, 0.7 + drop(0.0, p)), (p + 34.0, p + 112.0, plain_y(0.0, p + 70.0))] {
            for i in 0..60 {
                let a = (i as f64 + 0.5) * TAU / 60.0;
                let m = (r0 + r1) * 0.5;
                g.add_solid(m * a.sin(), m * a.cos(), r1 * (TAU * 0.5 / 60.0).tan(), (r1 - r0) * 0.5, -a, y - 6.0, y);
            }
        }
        // Ways on the surface, from the departure hall to the lift
        g.venue.street(&circle(0.0, 0.0, p + 18.0, 20.0, |_, _| plain_y(0.0, p) + 0.3), true);
        self.harbour(g, p + 52.0);
        if let (Some(a), Some(b)) = (g.venue.join([0.0, 0.4, p + 18.0], 3.0), g.venue.join([0.0, 0.4, p + 36.0], 3.0)) {
            g.venue.link(a, b);
        }
        Plot::new(self, g, [(p + 27.0) * f64::sin(0.35), plain_y(0.0, p) + 0.3, (p + 27.0) * f64::cos(0.35)], TAU * 0.5 - 0.35).booth(0, [0.62, 0.64, 0.68]);
        let outer: Vec<[f64; 3]> = circle(0.0, 0.0, p + 56.0, 20.0, plain_y).into_iter().filter(|q| q[2] < 0.0 || q[0].abs() > 80.0).collect();
        for w in outer.windows(2) {
            if (w[0][0] - w[1][0]).hypot(w[0][2] - w[1][2]) < 24.0 {
                g.venue.street(w, true);
            }
        }
        for i in 1..8 {
            let a = i as f64 * TAU / 8.0;
            let q = [18.0, 56.0].map(|d| g.venue.join([(p + d) * a.sin(), 0.2, (p + d) * a.cos()], 6.0));
            if let [Some(a), Some(b)] = q {
                g.venue.link(a, b);
            }
        }
        // Quarter around the edge of the shaft
        for k in 0..3 {
            let rho = p + 86.0 + 62.0 * k as f64;
            let count = (TAU * rho / 56.0) as i32;
            for j in 0..count {
                let s = |n: i32| r.at(3000 + k * 256 + j, n);
                let a = (j as f64 + 0.5) * TAU / count as f64;
                let (x, z) = (rho * a.sin(), rho * a.cos());
                if s(0) < 0.25 || z > 0.0 && x.abs() < 100.0 {
                    continue;
                }
                let (hx, hz, hgt) = (12.0 + 9.0 * s(1), 11.0 + 8.0 * s(2), 12.0 + 95.0 * s(3).powi(3));
                if k == 0 {
                    self.town_house(g, x, plain_y(x, z), z, TAU * 0.5 - a, hx, hz, hgt, &s, [0.54, 0.56, 0.60], true);
                } else {
                    self.high_rise(g, x, drop(x, z), z, -a, hx, hz, hgt, &s, [0.54, 0.56, 0.60]);
                }
            }
        }
        self.solar_field(g, r, -self.flat * 0.76, 5);
        self.parking(g, self.flat * 0.74);
    }

    /// Rows of panels leaning towards the light, around `(0, z)`.
    fn solar_field(&self, g: &mut StructureGeo, r: Rng, z: f64, rows: i32) {
        let mut lights = Vec::new();
        for i in 0..rows {
            let pz = z + (i as f64 - (rows - 1) as f64 * 0.5) * 44.0;
            let half = ((self.flat * 0.90).powi(2) - pz * pz).max(0.0).sqrt().min(self.flat * 0.48);
            let n = (half * 2.0 / 34.0) as i32;
            for j in 0..n {
                if r.at(4000 + i, j) < 0.06 {
                    continue;
                }
                let x = -half + 34.0 * (j as f64 + 0.5);
                let mut b = self.at(g, &mut lights, DVec3::new(x, drop(x, pz) + 0.4, pz), 0.0);
                if !plain() {
                    crate::moon_shapes::array(&mut b);
                    continue;
                }
                b.add_strut([0.0, 0.0, 0.0], [0.0, 9.0, 0.0], 0.6, STEEL, mat::HULL);
                let (up, f) = (b.up, b.fwd);
                let nr = up.scale(0.8).add(f.scale(0.6));
                let q = [b.pt(-15.0, 3.0, 8.0), b.pt(15.0, 3.0, 8.0), b.pt(15.0, 15.0, -8.0), b.pt(-15.0, 15.0, -8.0)];
                b.push_quad(q[0], q[1], q[2], q[3], nr, [0.03, 0.06, 0.16], mat::SOLAR);
                b.push_quad(q[0], q[1], q[2], q[3], nr.neg(), STEEL, mat::HULL);
            }
        }
    }

    // ------------------------------------------------------------------ mine

    fn build_mine(&self, g: &mut StructureGeo) {
        let r = Rng(self.seed);
        self.plain(g, 0.0, self.flat * 0.30);
        let mut lights = Vec::new();
        let f = self.flat;
        // Works: furnaces, silos and pipes between them
        let works: Vec<(f64, f64, f64)> = (0..14)
            .map(|i| {
                let a = 3.45 + 1.25 * r.at(10, i) + if i % 2 == 0 { 0.0 } else { 0.9 };
                let d = f * (0.16 + 0.34 * r.at(11, i));
                (d * a.sin(), d * a.cos(), 20.0 + 26.0 * r.at(12, i))
            })
            .collect();
        // What came to stand: number, place, size, height and which way it looks
        let mut built: Vec<(usize, f64, f64, f64, f64, f64)> = Vec::new();
        for (i, &(x, z, w)) in works.iter().enumerate() {
            // The way from the barracks to the ships is kept free
            if z + w > f * 0.10 || works[..i].iter().any(|o| (o.0 - x).hypot(o.1 - z) < o.2 + w + 26.0) {
                continue;
            }
            let y = drop(x, z) + 0.4;
            let yaw = r.at(13, i as i32) * TAU;
            let mut b = self.at(g, &mut lights, DVec3::new(x, y, z), yaw);
            let h = w * (1.2 + 1.6 * r.at(14, i as i32));
            let col = HULLS[(r.at(15, i as i32) * 6.0) as usize % 6];
            if !plain() {
                use crate::mine_shapes as m;
                match i % 4 {
                    0 => m::reactor(&mut b, w, h, self.neon),
                    1 => m::silos(&mut b, w, h, col, self.neon),
                    2 => m::smelter(&mut b, w, h, col, self.neon),
                    _ => m::headframe(&mut b, w, h, col, self.neon),
                }
                let (hx, hz, top) = [(0.72, 0.72, 0.7), (0.92, 0.92, 1.1), (1.0, 0.6, 0.6), (0.42, 0.34, 0.1)][i % 4];
                g.add_solid(x, z, w * hx, w * hz, yaw, y - 1.0, y + h * top);
                built.push((i, x, z, w, h, yaw));
                continue;
            }
            match i % 4 {
                0 => {
                    // Reactor
                    b.add_frustum(0.0, 0.0, 0.0, h * 0.4, w, w * 0.8, 18, PALE, mat::HULL, false);
                    b.add_frustum(0.0, 0.0, h * 0.4, h * 0.46, w * 0.84, w * 0.84, 18, [0.30, 0.90, 1.0], mat::GLOW, false);
                    b.add_frustum(0.0, 0.0, h * 0.46, h * 0.8, w * 0.8, w * 0.35, 18, PALE, mat::HULL, true);
                }
                1 => {
                    for (sx, sz) in [(-0.5, -0.5), (0.5, -0.5), (-0.5, 0.5), (0.5, 0.5)] {
                        b.add_frustum(sx * w, sz * w, 0.0, h, w * 0.42, w * 0.42, 14, col, mat::HULL, false);
                        b.add_frustum(sx * w, sz * w, h, h * 1.12, w * 0.42, w * 0.1, 14, col, mat::HULL, true);
                    }
                    b.add_box(-w, w, h * 1.12, h * 1.12 + 5.0, -4.0, 4.0, STEEL, mat::HULL);
                }
                2 => {
                    // Furnace house with chimneys and a red-hot mouth
                    b.add_box(-w, w, -1.0, h * 0.6, -w * 0.6, w * 0.6, col, mat::HULL);
                    b.add_box(-w * 0.5, w * 0.5, 1.0, h * 0.2, w * 0.6, w * 0.6 + 0.6, [1.0, 0.36, 0.06], mat::GLOW);
                    for s in [-0.6, 0.0, 0.6] {
                        b.add_frustum(s * w, 0.0, h * 0.6, h * 1.5, 5.0, 3.6, 10, DARK, mat::HULL, true);
                        b.add_box(s * w - 1.0, s * w + 1.0, h * 1.5, h * 1.5 + 2.0, -1.0, 1.0, RED, mat::BEACON);
                    }
                }
                _ => {
                    // Open rig over a borehole
                    for s in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                        b.add_strut([s.0 * w * 0.7, 0.0, s.1 * w * 0.7], [s.0 * 4.0, h * 1.7, s.1 * 4.0], 1.3, [0.75, 0.52, 0.10], mat::HULL);
                    }
                    for t in [0.3, 0.6, 0.85] {
                        let e = w * 0.7 * (1.0 - t) + 4.0 * t;
                        let c = [[-e, -e], [e, -e], [e, e], [-e, e]];
                        for k in 0..4 {
                            let (p, q) = (c[k], c[(k + 1) % 4]);
                            b.add_strut([p[0], h * 1.7 * t, p[1]], [q[0], h * 1.7 * t, q[1]], 0.8, [0.75, 0.52, 0.10], mat::HULL);
                        }
                    }
                    b.add_strut([0.0, 0.0, 0.0], [0.0, h * 1.8, 0.0], 1.6, STEEL, mat::HULL);
                    b.add_box(-2.0, 2.0, h * 1.8, h * 1.8 + 3.0, -2.0, 2.0, RED, mat::BEACON);
                }
            }
            g.add_solid(x, z, w * 0.7, w * 0.7, 0.0, y - 1.0, y + h * 0.7);
            // Belt to the next one
            if let Some(&(x1, z1, _)) = works.get(i + 1) {
                let mut b = self.at(g, &mut lights, DVec3::ZERO, 0.0);
                let (p, q) = ([x, y + h * 0.45, z], [x1, drop(x1, z1) + 24.0, z1]);
                b.add_strut(p, q, 2.4, STEEL, mat::HULL);
                b.add_strut([p[0], p[1] + 3.2, p[2]], [q[0], q[1] + 3.2, q[2]], 0.4, WARM, mat::GLOW);
            }
        }
        // Belts from the shafts to the silos and on to the smelters, where the way is free
        let mut belts: Vec<[(f64, f64); 2]> = Vec::new();
        for (from, to) in [(3, 1), (3, 2), (1, 2)] {
            for &(i, x, z, w, ..) in built.iter().filter(|o| o.0 % 4 == from) {
                let mut ends: Vec<_> = built.iter().filter(|o| o.0 % 4 == to && o.0 != i).collect();
                ends.sort_by(|a, b| (a.1 - x).hypot(a.2 - z).total_cmp(&(b.1 - x).hypot(b.2 - z)));
                for &&(j, x1, z1, w1, h1, look) in ends.iter() {
                    let l = (x1 - x).hypot(z1 - z);
                    let (ex, ez) = ((x1 - x) / l, (z1 - z) / l);
                    // From the edge of the one into the wall of the other
                    let (a, c) = (w * 1.02 + 4.0, l - w1 * 0.58);
                    let (p, q) = ((x + ex * a, z + ez * a), (x + ex * c, z + ez * c));
                    let near = |o: (f64, f64)| {
                        let t = (((o.0 - p.0) * ex + (o.1 - p.1) * ez) / (c - a)).clamp(0.0, 1.0);
                        (p.0 + (q.0 - p.0) * t - o.0).hypot(p.1 + (q.1 - p.1) * t - o.1)
                    };
                    let side = |a: (f64, f64), b: (f64, f64), c: (f64, f64)| (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0) > 0.0;
                    // The pour of a smelter is kept free
                    if c - a < 25.0 || (to == 2 && ex * look.sin() - ez * look.cos() > 0.35)
                        || built.iter().any(|o| o.0 != i && o.0 != j && near((o.1, o.2)) < o.3 * 1.05 + 5.0)
                        || belts.iter().any(|&[u, v]| (side(p, q, u) != side(p, q, v) && side(u, v, p) != side(u, v, q)) || near(u) < 9.0 || near(v) < 9.0)
                    {
                        continue;
                    }
                    let (g0, g1) = (drop(p.0, p.1) + 0.4, drop(q.0, q.1) + 0.4);
                    let mut b = self.at(g, &mut lights, DVec3::new(p.0, g0, p.1), -ex.atan2(ez));
                    crate::mine_shapes::gallery(&mut b, c - a, 3.0, 3.0 + (0.28 * (c - a)).min(h1 * 0.40), (0.0, g1 - g0), self.neon);
                    belts.push([p, q]);
                    break;
                }
            }
        }
        // Mass driver: a rail through coils that throws its loads into orbit
        let side = if r.at(1, 0) < 0.5 { -1.0 } else { 1.0 };
        let yaw = side * (0.45 + 0.3 * r.at(1, 1));
        let origin = DVec3::new(side * f * 0.42, 0.0, -f * 0.55);
        let len = f * 1.25;
        {
            let mut b = self.at(g, &mut lights, origin, -yaw * 0.4);
            let y = |t: f64| 10.0 + 170.0 * t * t * t;
            if !plain() {
                crate::mine_shapes::launch_rail(&mut b, len, &y, self.neon);
            }
            let n = if plain() { 40 } else { 0 };
            for i in 0..n {
                let (t0, t1) = (i as f64 / n as f64, (i + 1) as f64 / n as f64);
                for s in [-5.0, 5.0] {
                    b.add_strut([s, y(t0), t0 * len], [s, y(t1), t1 * len], 1.4, PALE, mat::HULL);
                }
                let c = |k: i32| {
                    let a = k as f64 * TAU / 8.0;
                    [13.0 * a.cos(), y(t0) + 3.0 + 13.0 * a.sin(), t0 * len]
                };
                for k in 0..8 {
                    b.add_strut(c(k), c(k + 1), 1.5, if i % 4 == 0 { self.neon } else { STEEL }, if i % 4 == 0 { mat::GLOW } else { mat::HULL });
                }
                if i % 2 == 0 {
                    for s in [-1.0, 1.0] {
                        b.add_strut([s * (14.0 + 0.2 * y(t0)), -2.0, t0 * len], [s * 11.0, y(t0) - 4.0, t0 * len], 1.6, STEEL, mat::HULL);
                    }
                }
            }
        }
        // Barracks: half-buried barrels in rows, joined by a way that leads on to the departure hall
        let rows = 3 + (r.at(1, 2) * 3.0) as i32;
        {
            let (x, zh) = (-side * (f * 0.20 - 30.0), f * 0.20);
            let (z0, z1) = (f * 0.12 - 60.0, f * 0.12 + 92.0 * (rows - 1) as f64 + 43.0);
            let mut line: Vec<f64> = (0..rows).map(|i| f * 0.12 + 92.0 * i as f64 + 43.0).collect();
            line.extend([z0, zh - 60.0, (z0 + z1) * 0.5]);
            line.sort_by(f64::total_cmp);
            line.dedup_by(|a, b| (*a - *b).abs() < 0.6);
            let way: Vec<[f64; 3]> = line.iter().map(|&z| [x, plain_y(x, z), z]).collect();
            g.venue.street(&way, true);
            self.harbour(g, zh);
            let ids = g.venue.street(&[[0.0, plain_y(0.0, zh) + 0.1, zh - 16.0], [0.0, plain_y(0.0, zh), zh - 60.0], [x * 0.5, plain_y(x * 0.5, zh), zh - 60.0]], true);
            if let Some(k) = g.venue.join([x, plain_y(x, zh - 60.0), zh - 60.0], 3.0) {
                g.venue.link(ids[2], k);
            }
        }
        for i in 0..rows {
            for j in 0..6 {
                let (x, z) = (-side * (f * 0.20 + 34.0 * j as f64), f * 0.12 + 92.0 * i as f64);
                let y = drop(x, z) + 0.4;
                let mut b = self.at(g, &mut lights, DVec3::new(x, y, z), 0.0);
                let col = if (i + j) % 3 == 0 { HULLS[(self.seed + i) as usize % 6] } else { PALE };
                if !plain() {
                    crate::moon_shapes::shelter(&mut b, 12.0, -32.0, 17.0, col, self.neon);
                } else {
                    vault(&mut b, 12.0, -32.0, 20.0, col, mat::HULL, false);
                }
                for k in 0..if plain() { 4 } else { 0 } {
                    let zz = -24.0 + 12.0 * k as f64;
                    b.add_box(-11.9, 11.9, 4.6, 6.4, zz - 2.0, zz + 2.0, WARM, mat::GLOW);
                }
                b.add_box(-3.0, 3.0, 5.0, 6.0, 20.0, 20.5, self.neon, mat::GLOW);
                g.add_solid(x, z - 6.0, 10.5, 26.0, 0.0, y - 1.0, y + 9.0);
                // The common room in front of the bunks
                let q = |n: i32| r.at(3100 + i * 8 + j, n);
                let what = if j == 0 { crate::interior::Facility::Restaurant } else { trade(q(0)) };
                Plot::new(self, g, [x, y, z + 27.0], 0.0).house(10.0, 7.0, what, q(1) as f32, [0.55, 0.55, 0.56], mat::HULL, (self.seed % 8) as u8, true);
                let mut lot = Plot::new(self, g, [x + 14.0, y, z + 40.0], 0.0);
                if j % 2 == 0 {
                    lot.bench(0.0, 0.0, 4, 1.0, false);
                } else {
                    lot.perch(0.0, 0.0, (1.0, 0.0), Pose::Stand, false);
                    lot.perch(1.1, 0.0, (-1.0, 0.1), Pose::Stand, false);
                }
            }
            let zs = f * 0.12 + 92.0 * i as f64 + 43.0;
            let way: Vec<[f64; 3]> = (0..=8).map(|j| { let x = -side * (f * 0.20 - 30.0 + 27.0 * j as f64); [x, plain_y(x, zs), zs] }).collect();
            g.venue.street(&way, true);
            let (x, z) = (-side * (f * 0.20 + 85.0), f * 0.12 + 92.0 * i as f64);
            self.high_rise(g, -side * (f * 0.20 + 85.0 + 150.0), drop(x, z), z, 0.0, 20.0, 26.0, 40.0 + 60.0 * r.at(20, i), &|n| r.at(21 + i, n), [0.58, 0.56, 0.52]);
        }
        // Spoil heaps and lorries
        for i in 0..9 {
            let a = 2.2 + 2.0 * r.at(30, i);
            let d = f * (0.66 + 0.22 * r.at(31, i));
            let (x, z) = (d * a.sin(), d * a.cos());
            let w = 30.0 + 34.0 * r.at(32, i);
            let mut b = self.at(g, &mut lights, DVec3::new(x, drop(x, z), z), 0.0);
            if plain() {
                b.add_frustum(0.0, 0.0, -1.0, w * 0.55, w, w * 0.12, 11, [0.30, 0.29, 0.28], mat::ROCK, true);
            } else {
                crate::mine_shapes::heap(&mut b, w, i as usize);
            }
            g.add_solid(x, z, w * 0.5, w * 0.5, 0.0, -2.0, w * 0.4);
            // An excavator digs into some of them
            if i % 4 == 1 && !plain() {
                let d = w * 0.62 + 62.0;
                let (ex, ez) = (x + d * a.sin(), z + d * a.cos());
                let mut b = self.at(g, &mut lights, DVec3::new(ex, drop(ex, ez) + 0.2, ez), PI - a);
                crate::mine_shapes::excavator(&mut b);
                g.add_solid(ex, ez, 11.0, 13.0, PI - a, -2.0, 16.0);
            }
            let mut b = self.at(g, &mut lights, DVec3::new(x + w + 14.0, drop(x, z) + 0.4, z), a);
            if !plain() {
                crate::moon_shapes::lorry(&mut b);
                continue;
            }
            b.add_box(-3.4, 3.4, 2.4, 6.5, -7.0, 4.0, [0.80, 0.56, 0.10], mat::HULL);
            b.add_box(-2.8, 2.8, 2.4, 6.0, 4.6, 8.0, DARK, mat::HULL);
            b.add_box(-2.6, 2.6, 4.0, 5.2, 8.0, 8.2, [1.0, 0.95, 0.8], mat::GLOW);
            for (sx, sz) in [(-3.2, -4.5), (3.2, -4.5), (-3.2, 5.0), (3.2, 5.0)] {
                b.add_box(sx - 1.0, sx + 1.0, 0.0, 3.6, sz - 1.8, sz + 1.8, [0.05; 3], mat::INTERIOR);
            }
        }
        self.solar_field(g, r, -f * 0.80, 4);
        self.parking(g, f * 0.62);
    }

    // ------------------------------------------------------------------ spaceport

    fn build_port(&self, g: &mut StructureGeo) {
        let r = Rng(self.seed);
        let f = self.flat;
        self.plain(g, 0.0, 240.0);
        let mut lights = Vec::new();
        // Terminal: a crescent open towards the runway, its roof held by ribs
        let rad = 190.0 + 60.0 * r.at(1, 0);
        let n = 22;
        let hgt = 38.0 + 22.0 * r.at(1, 1);
        for i in 0..n {
            let a = TAU * 0.5 + (i as f64 + 0.5 - n as f64 * 0.5) * 3.7 / n as f64;
            let half = rad * 1.85 / n as f64 + 1.0;
            let (x, z) = (rad * a.sin(), rad * a.cos());
            let y = drop(x, z) + 0.4;
            let mut b = self.at(g, &mut lights, DVec3::new(x, y, z), -a);
            let taper = 1.0 - 0.55 * ((i as f64 + 0.5) / n as f64 * 2.0 - 1.0).powi(2);
            let h = hgt * taper;
            b.add_box(-half, half, -1.0, h, -26.0, 26.0, [0.66, 0.68, 0.72], mat::FACADE);
            b.add_box(-half, half, h, h + 1.6, -34.0, 30.0, PALE, mat::HULL);
            b.add_box(-half, half, h - 0.8, h, -34.4, -33.6, self.neon, mat::GLOW);
            b.add_strut([0.0, h + 1.0, -32.0], [0.0, 0.0, -42.0], 0.9, PALE, mat::HULL);
            let gate = i % 3 == 1 && i > 1 && i < n - 2;
            if gate {
                if plain() {
                    b.add_box(-3.0, 3.0, 5.0, 10.0, 26.0, 82.0, PALE, mat::HULL);
                } else {
                    crate::moon_shapes::arm(&mut b, 5.4, 26.0, 78.0, 0.0, self.neon);
                }
            }
            if !plain() {
                crate::moon_shapes::terrace_front(&mut b, half, h, 26.0, self.neon);
            }
            g.add_solid(x, z, half, 26.0, -a, y - 1.0, y + h + 1.6);
            // Shops along the inner side
            if (2..n - 2).contains(&i) {
                for u in [-1.0, 1.0] {
                    let q = |k: i32| r.at(3200 + i * 2 + (u > 0.0) as i32, k);
                    let (w, d) = ((half - 1.6) * 0.5, -32.6);
                    let (c, sn) = (a.cos(), a.sin());
                    let v = u * (w + 0.6);
                    let (hx, hz) = (x + v * c + d * sn, z - v * sn + d * c);
                    Plot::new(self, g, [hx, y, hz], TAU * 0.5 - a).house(w, 6.0, trade(0.15 + 0.85 * q(0)), q(1) as f32, [0.60, 0.60, 0.62], mat::HULL, (self.seed % 8) as u8, true);
                }
                let mut lot = Plot::new(self, g, [x - 52.0 * a.sin(), y, z - 52.0 * a.cos()], TAU * 0.5 - a);
                if i % 2 == 0 {
                    lot.bench(0.0, 0.0, 4, 1.0, false);
                } else {
                    lot.perch(0.0, 0.0, (1.0, 0.0), Pose::Stand, false);
                    lot.perch(1.1, 0.0, (-1.0, 0.1), Pose::Stand, false);
                }
            }
            // Boarding arms with ships at them
            if gate {
                let (x, z) = ((rad + 96.0) * a.sin(), (rad + 96.0) * a.cos());
                let mut b = self.at(g, &mut lights, DVec3::new(x, drop(x, z) + 0.45, z), -a);
                if plain() {
                    ring(&mut b, 26.0, 27.2, 0.1, 28, self.neon, mat::GLOW);
                } else {
                    ring(&mut b, 26.0, 26.7, 0.1, 64, [0.78, 0.55, 0.08], mat::PAINT);
                    ring(&mut b, 27.1, 27.3, 0.1, 64, self.neon, mat::GLOW);
                }
                parked_ship(&mut b, 2.4, HULLS[i as usize % 6], NEON[i as usize % 6], r.at(2, i));
                g.add_solid(x, z, 11.0, 18.0, -a, 0.0, 10.0);
            }
        }
        // Across the forecourt to the departure hall
        {
            let q = rad - 46.0;
            let arc: Vec<[f64; 3]> = (0..=40).map(|i| {
                let a = TAU * 0.5 + (i as f64 / 40.0 - 0.5) * 3.4;
                [q * a.sin(), plain_y(q * a.sin(), q * a.cos()), q * a.cos()]
            }).collect();
            g.venue.street(&arc, true);
            self.harbour(g, 150.0);
            g.venue.street(&[[0.0, 0.5, 134.0], [0.0, 0.4, 80.0], [0.0, 0.4, 0.0], [0.0, 0.4, -q * 0.5], arc[20]], true);
            for s in [-1.0, 1.0] {
                let e = arc[if s > 0.0 { 6 } else { 34 }];
                g.venue.street(&[[0.0, 0.4, 0.0], [e[0] * 0.5, 0.4, e[2] * 0.5], e], true);
            }
        }
        // Control tower
        {
            let (x, z) = (120.0, 40.0);
            let mut b = self.at(g, &mut lights, DVec3::new(x, 0.4, z), 0.0);
            if !plain() {
                // Ribbed shaft, a gallery under the cabin, frames between its panes, aerials
                use crate::monuments::lathe;
                lathe(&mut b, (0.0, 0.0), &[(0.0, 15.0), (3.0, 13.2), (30.0, 10.5), (70.0, 8.8), (118.0, 8.2)], 48, (12.0, 0.03), PALE, mat::PAINT);
                lathe(&mut b, (0.0, 0.0), &[(112.0, 8.4), (118.0, 11.0), (124.0, 18.5), (126.5, 21.6), (127.8, 21.8)], 40, (0.0, 0.0), STEEL, mat::PAINT);
                lathe(&mut b, (0.0, 0.0), &[(127.8, 21.8), (127.9, 23.4), (128.3, 23.4), (128.4, 21.2)], 40, (0.0, 0.0), PALE, mat::PAINT);
                lathe(&mut b, (0.0, 0.0), &[(128.4, 20.8), (136.8, 23.0)], 40, (0.0, 0.0), [0.34, 0.25, 0.14], mat::GLOW);
                for j in 0..30 {
                    let a = j as f64 * TAU / 30.0;
                    b.add_strut([21.0 * a.cos(), 128.3, 21.0 * a.sin()], [23.2 * a.cos(), 137.0, 23.2 * a.sin()], 0.16, DARK, mat::PAINT);
                }
                for e in [131.2, 134.0] {
                    let q = 20.8 + (e - 128.4) * 0.262;
                    lathe(&mut b, (0.0, 0.0), &[(e - 0.1, q), (e - 0.08, q + 0.2), (e + 0.08, q + 0.2), (e + 0.1, q)], 40, (0.0, 0.0), DARK, mat::PAINT);
                }
                lathe(&mut b, (0.0, 0.0), &[(136.8, 23.0), (136.9, 24.6), (138.0, 24.6), (139.4, 20.0), (141.5, 12.0), (142.2, 0.05)], 40, (0.0, 0.0), PALE, mat::PAINT);
                for (x, z, h) in [(6.0, 3.0, 13.0), (-7.0, 1.0, 9.0), (2.0, -8.0, 16.0)] {
                    b.add_strut([x, 141.0, z], [x, 141.0 + h, z], 0.14, STEEL, mat::PAINT);
                }
                g.add_solid(x, z, 11.0, 11.0, 0.0, 0.0, 142.0);
                let mut b = self.at(g, &mut lights, DVec3::new(x, 142.0, z), 0.0);
                crate::moon_shapes::mast(&mut b, 32.0);
            } else {
            b.add_frustum(0.0, 0.0, 0.0, 120.0, 13.0, 8.0, 12, PALE, mat::HULL, false);
            b.add_frustum(0.0, 0.0, 120.0, 128.0, 9.0, 21.0, 16, STEEL, mat::HULL, false);
            b.add_frustum(0.0, 0.0, 128.0, 137.0, 21.0, 23.0, 16, WARM, mat::GLOW, false);
            b.add_frustum(0.0, 0.0, 137.0, 142.0, 24.0, 12.0, 16, PALE, mat::HULL, true);
            b.add_strut([0.0, 142.0, 0.0], [0.0, 178.0, 0.0], 0.8, PALE, mat::HULL);
            b.add_box(-1.6, 1.6, 178.0, 181.0, -1.6, 1.6, RED, mat::BEACON);
            g.add_solid(x, z, 11.0, 11.0, 0.0, 0.0, 142.0);
            }
        }
        // Pads with rockets and their gantries on both sides
        for i in 0..12 {
            let s = if i % 2 == 0 { -1.0 } else { 1.0 };
            let (row, col) = ((i / 2) % 3, i / 6);
            let (x, z) = (s * f * (0.34 + 0.27 * col as f64), f * (-0.02 + 0.27 * row as f64) + 30.0 * (r.at(40, i) - 0.5));
            if x.hypot(z) > f * 0.86 {
                continue;
            }
            let y = drop(x, z) + 0.4;
            let yaw = r.at(41, i) * TAU;
            let mut b = self.at(g, &mut lights, DVec3::new(x, y, z), yaw);
            let light = if i % 3 == 0 { [1.0, 0.45, 0.10] } else { self.neon };
            if plain() {
                b.add_frustum(0.0, 0.0, 0.0, 3.0, 50.0, 46.0, 28, [0.30, 0.30, 0.32], mat::PAVING, true);
                ring(&mut b, 36.0, 38.0, 3.1, 28, light, mat::GLOW);
            } else {
                crate::moon_shapes::pad(&mut b, light);
            }
            g.add_solid(x, z, 33.0, 33.0, 0.0, y - 1.0, y + 3.0);
            if r.at(42, i) < 0.75 {
                let k = 0.9 + 0.7 * r.at(43, i);
                let mut b = self.at(g, &mut lights, DVec3::new(x, y + 3.0, z), yaw);
                rocket(&mut b, k, HULLS[(r.at(44, i) * 6.0) as usize % 6], NEON[(r.at(45, i) * 6.0) as usize % 6]);
                let h = 58.0 * k;
                g.add_solid(x, z, 6.0 * k, 6.0 * k, 0.0, y + 3.0, y + 60.0 * k);
                let mut b = self.at(g, &mut lights, DVec3::new(x, y + 3.0, z), yaw);
                if !plain() {
                    crate::moon_shapes::gantry(&mut b, k);
                    continue;
                }
                for (gx, gz) in [(12.0, -4.0), (20.0, -4.0), (12.0, 4.0), (20.0, 4.0)] {
                    b.add_strut([gx * k, 0.0, gz], [gx * k, h, gz], 0.7, [0.70, 0.22, 0.12], mat::HULL);
                }
                for l in 0..6 {
                    let yy = h * (l as f64 + 1.0) / 6.0;
                    b.add_box(12.0 * k, 20.0 * k, yy - 0.5, yy, -4.0, 4.0, STEEL, mat::HULL);
                    if l % 2 == 1 {
                        b.add_box(4.5 * k, 12.0 * k, yy - 1.2, yy, -1.0, 1.0, STEEL, mat::HULL);
                    }
                }
                b.add_box(15.0 * k, 17.0 * k, h, h + 3.0, -1.0, 1.0, RED, mat::BEACON);
            }
        }
        // Hangars: open vaults one can roll into
        for i in 0..8 {
            let (x, z) = (-f * 0.36 + f * 0.103 * i as f64, -f * 0.40);
            let y = drop(x, z) + 0.4;
            let mut b = self.at(g, &mut lights, DVec3::new(x, y, z), 0.0);
            let w = f * 0.044;
            let col = if i % 2 == 0 { PALE } else { [0.52, 0.54, 0.58] };
            if plain() {
                vault(&mut b, w, -70.0, 70.0, col, mat::HULL, true);
                b.add_box(-w, w, 0.0, w, -71.0, -70.0, STEEL, mat::HULL);
            } else {
                crate::moon_shapes::hangar(&mut b, w, col, self.neon, i as usize);
            }
            let first = b.verts.len();
            if !plain() {
                // Lit floor with a landing circle, frames of the vault, things along the walls
                b.add_box(-w + 1.0, w - 1.0, 0.02, 0.10, -69.8, 69.5, [0.30, 0.30, 0.31], mat::ROOM);
                for j in 0..13 {
                    let zz = -66.0 + 11.0 * j as f64;
                    b.add_box(-w + 1.0, w - 1.0, 0.10, 0.11, zz - 0.06, zz + 0.06, [0.16, 0.16, 0.17], mat::ROOM);
                }
                ring(&mut b, 27.0, 27.8, 0.14, 40, [0.80, 0.56, 0.08], mat::ROOM);
                let inner = b.fwd;
                for k in 0..24 {
                    let p = |k: i32| { let a = k as f64 * TAU / 48.0; (-(w - 1.6) * a.cos(), (w - 1.6) * a.sin()) };
                    let (p, q) = (p(k), p(k + 1));
                    let v = [b.pt(p.0, 0.0, -69.5), b.pt(q.0, 0.0, -69.5), b.pt(q.0, q.1, -69.5), b.pt(p.0, p.1, -69.5)];
                    b.push_quad(v[0], v[1], v[2], v[3], inner, [0.34, 0.35, 0.37], mat::ROOM);
                }
                for j in 0..8 {
                    let zz = -62.0 + 17.6 * j as f64;
                    for k in 0..24 {
                        let p = |k: i32| { let a = k as f64 * TAU / 48.0; [-w * 0.965 * a.cos(), w * 0.965 * a.sin(), zz] };
                        b.add_strut(p(k), p(k + 1), 0.7, [0.40, 0.41, 0.44], mat::ROOM);
                    }
                    for s in [-1.0, 1.0] {
                        let q = r.at(5000 + i, j + if s > 0.0 { 20 } else { 0 });
                        if q < 0.7 {
                            crate::moon_shapes::container(&mut b, [s * (w - 14.0) - 3.2, 0.1, zz + 2.0], [6.4, 2.9, 12.0], HULLS[(q * 8.0) as usize % 6]);
                        }
                    }
                }
            }
            for zz in [-45.0, 0.0, 45.0] {
                b.add_box(-w * 0.6, w * 0.6, w * 0.74, w * 0.76, zz - 1.0, zz + 1.0, [0.8, 0.9, 1.0], mat::GLOW);
            }
            parked_ship(&mut b, 3.0, HULLS[(i + 2) as usize % 6], self.neon, r.at(50, i));
            if !plain() {
                // All of it stands in the light of the hall
                for v in b.verts[first..].chunks_exact_mut(10).filter(|v| (10.5..11.5).contains(&v[9])) {
                    v[9] = mat::ROOM;
                }
            }
            for s in [-1.0, 1.0] {
                g.add_solid(x + s * (w - 3.0), z, 3.0, 70.0, 0.0, y - 1.0, y + w * 0.5);
            }
            g.add_solid(x, z - 70.5, w, 1.5, 0.0, y - 1.0, y + w);
        }
        // Hotels and offices behind
        let tall = 0.6 + 0.8 * r.at(1, 3);
        for i in 0..60 {
            let s = |n: i32| r.at(600 + i, n);
            let (x, z) = ((i % 12) as f64 * 62.0 - 341.0, -f * 0.56 - 62.0 * (i / 12) as f64);
            if s(0) < 0.16 || x.hypot(z) > f * 0.93 {
                continue;
            }
            self.high_rise(g, x, drop(x, z), z, 0.0, 15.0 + 9.0 * s(1), 15.0 + 9.0 * s(2), 16.0 + 210.0 * tall * s(3).powi(2), &s, [[0.50, 0.54, 0.62], [0.64, 0.62, 0.58]][(s(6) * 2.0) as usize % 2]);
        }
        self.parking(g, f * 0.66);
    }
}
