//! The Milky Way as a cloud of Gaussians in space, seen from where the Sun is: the light of its arms and its bulge, glowing
//! hydrogen, and the dust that lies in front of some of it and behind the rest. Drawn from the farthest to the nearest, the
//! dust takes away what is behind it, and so the band gets its depth and its rifts.
//!
//! Lengths are thousands of parsecs. The centre is the origin, the disc lies in x and y, and the Sun is at `SUN`.

use crate::math::DVec3;

const SUN: DVec3 = DVec3 { x: -8.1, y: 0.0, z: 0.02 };
/// Floats of one splat: middle and width across; long axis and how much it hides; colour of its own light and 0.
pub const SPLAT_STRIDE: usize = 12;
/// Floats of a star: direction and brightness, colour and a phase to twinkle by.
pub const STAR_STRIDE: usize = 8;

struct Dice(u64);

impl Dice {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
    fn bell(&mut self) -> f64 {
        (-2.0 * self.next().max(1e-12).ln()).sqrt() * (std::f64::consts::TAU * self.next()).cos()
    }
    fn way(&mut self) -> DVec3 {
        DVec3::new(self.bell(), self.bell(), self.bell()).normalize()
    }
}

/// Right ascension and declination (degrees) as the world is laid out: its axis is y, as that of the Earth.
fn sky(ra: f64, dec: f64) -> DVec3 {
    let (a, d) = (ra.to_radians(), dec.to_radians());
    DVec3::new(d.cos() * a.cos(), d.sin(), -d.cos() * a.sin())
}

/// Where the galaxy's axes point in the world: to its centre, along the way the Sun goes, and to its north pole.
fn axes() -> [DVec3; 3] {
    let x = sky(266.405, -28.936);
    let z = sky(192.859, 27.128);
    let z = z.sub(x.scale(z.dot(x))).normalize();
    // Longitude grows from the centre towards Cygnus
    let y = sky(318.0, 48.33);
    let y = y.sub(x.scale(y.dot(x))).sub(z.scale(y.dot(z))).normalize();
    [x, y, z]
}

struct Cloud {
    at: DVec3,
    /// Its long axis, and the other two.
    long: DVec3,
    wide: f64,
    colour: [f64; 3],
    hides: f64,
}

/// A place in one of the four arms, `off` from its middle line.
fn arm(d: &mut Dice, r: f64, off: f64) -> DVec3 {
    let k = (d.next() * 4.0).floor();
    let a = -(r / 3.2).ln() / 0.225 + k * std::f64::consts::FRAC_PI_2 + 0.35;
    let r = r + off;
    DVec3::new(r * a.cos(), r * a.sin(), 0.0)
}

fn clouds(thin: usize) -> Vec<Cloud> {
    let mut d = Dice(20_240_611);
    let mut out = Vec::new();
    let near = |p: DVec3| p.dist(SUN);
    let mut n = 0;
    // Stars too many and too far to be told apart, in clusters of clouds
    while n < 1700 / thin {
        let r = -2.7 * (d.next() * d.next()).max(1e-9).ln();
        if !(1.2..14.5).contains(&r) {
            continue;
        }
        n += 1;
        let young = d.next() < 0.62;
        let off = d.bell() * if young { 0.30 } else { 1.1 };
        let mid = arm(&mut d, r, off).add(DVec3::new(0.0, 0.0, d.bell() * if young { 0.06 } else { 0.34 }));
        let warm = (1.0 - r / 9.0).clamp(0.0, 1.0);
        for _ in 0..9 {
            let at = mid.add(d.way().scale(0.42 * d.next())).sub(DVec3::ZERO);
            let at = DVec3::new(at.x, at.y, mid.z + (at.z - mid.z) * 0.45);
            if near(at) < 1.3 {
                continue;
            }
            // By the angle it takes, or those nearby would be one big blur
            let wide = near(at) * (0.007 + 0.040 * d.next().powi(3));
            let bright = 0.034 * (0.25 + 1.6 * d.next() * d.next()) * (0.35 + 1.2 * (-r / 5.0).exp()) * (0.022 / (wide / near(at))).powf(0.8);
            let c = if young { [0.62 + 0.32 * warm, 0.68, 1.0 - 0.10 * warm] } else { [1.0, 0.83, 0.62 + 0.12 * (1.0 - warm)] };
            let mut w = d.way();
            w.z *= 0.35;
            out.push(Cloud { at, long: w.normalize().scale(wide * (1.2 + 1.4 * d.next())), wide, colour: c.map(|v| v * bright), hides: 0.0 });
        }
    }
    // The bulge
    for _ in 0..2600 / thin {
        let at = DVec3::new(d.bell() * 1.15, d.bell() * 0.75, d.bell() * 0.42);
        let wide = 0.05 + 0.24 * d.next().powi(3);
        let b = 0.105 * (0.14 / wide).powf(0.6) * (0.4 + d.next()) * (-at.len() * 0.55).exp();
        out.push(Cloud { at, long: d.way().scale(wide * 1.4), wide, colour: [1.0, 0.80, 0.55].map(|v| v * b), hides: 0.0 });
    }
    // Old stars high above the disc: a pale veil that lets the band fade out softly
    for _ in 0..1100 / thin {
        let (r, a) = (1.0 + 11.0 * d.next().sqrt(), std::f64::consts::TAU * d.next());
        let at = DVec3::new(r * a.cos(), r * a.sin(), d.bell() * 0.75);
        let far = near(at);
        if far < 1.8 {
            continue;
        }
        let wide = far * (0.05 + 0.07 * d.next());
        let b = 0.0085 * (0.5 + d.next()) * (0.3 + 1.5 * (-r / 5.0).exp());
        out.push(Cloud { at, long: d.way().scale(wide * 1.3), wide, colour: [0.74, 0.70, 1.0].map(|v| v * b), hides: 0.0 });
    }
    // Hydrogen that young stars make glow, rose, with a blue heart here and there
    for _ in 0..300 / thin {
        let (r, off) = (3.5 + 7.5 * d.next(), d.bell() * 0.16);
        let mid = arm(&mut d, r, off).add(DVec3::new(0.0, 0.0, d.bell() * 0.045));
        if near(mid) < 0.4 {
            continue;
        }
        let size = (0.02 + 0.07 * d.next() * d.next()).min(near(mid) * 0.018);
        for k in 0..7 {
            let at = mid.add(d.way().scale(size * 1.5 * d.next()));
            let wide = size * (0.25 + 0.6 * d.next());
            let b = 0.17 * (0.3 + d.next());
            let c = if k == 0 { [0.45, 0.62, 1.0] } else { [0.92, 0.36 + 0.16 * d.next(), 0.66] };
            out.push(Cloud { at, long: d.way().scale(wide * (1.0 + 1.6 * d.next())), wide, colour: c.map(|v| v * b), hides: 0.03 });
        }
    }
    // Dust: long threads that wander along the inner side of the arms, frayed into wisps
    let mut thread = |d: &mut Dice, from: DVec3, run: DVec3, steps: usize, wide: f64, flat: f64, hides: f64| {
        let (mut at, mut run) = (from, run);
        for _ in 0..steps {
            run = run.add(d.way().scale(0.42)).normalize();
            run.z *= 0.72;
            at = at.add(run.scale(wide * 1.25));
            at.z += (SUN.z - at.z) * 0.02;
            for f in 0..5 {
                // Nor may dust be a blot
                let wide = wide.min(near(at) * 0.030);
                let w = wide * if f == 0 { 0.45 + 0.5 * d.next() } else { 0.12 + 0.26 * d.next() };
                let side = d.way().scale(wide * if f == 0 { 0.3 } else { 1.7 } * d.next());
                let p = at.add(DVec3::new(side.x, side.y, side.z * flat));
                if near(p) < w * 2.4 {
                    continue;
                }
                let long = run.add(d.way().scale(0.7)).normalize().scale(w * (1.3 + 1.7 * d.next()));
                // A breath of rust, lit by the stars around
                out.push(Cloud { at: p, long, wide: w, colour: [0.0011, 0.0007, 0.0007], hides: hides * (0.30 + 0.70 * d.next()) });
            }
        }
    };
    for _ in 0..480 / thin {
        let r = 3.0 + 6.5 * d.next().powf(0.8);
        let off = -0.22 + d.bell() * 0.16;
        let from = arm(&mut d, r, off).add(DVec3::new(0.0, 0.0, d.bell() * 0.045));
        let along = DVec3::new(from.y, -from.x, 0.0).normalize().add(d.way().scale(0.4)).normalize();
        let wide = 0.03 + 0.07 * d.next();
        thread(&mut d, from, along, 9, wide, 0.6, 0.34);
    }
    // The Great Rift: clouds of our own neighbourhood, between the Sun and the centre and on to Cygnus
    for _ in 0..190 / thin {
        let (far, turn) = (0.14 + 0.85 * d.next(), (d.next() * 1.75 - 0.42) * 0.92);
        let from = SUN.add(DVec3::new(turn.cos(), turn.sin(), 0.0).scale(far)).add(DVec3::new(0.0, 0.0, (0.045 + d.bell() * 0.050) * (0.35 + far)));
        let along = DVec3::new(-turn.sin(), turn.cos(), d.bell() * 0.35).normalize();
        let wide = far * (0.007 + 0.020 * d.next() * d.next());
        thread(&mut d, from, along, 8, wide, 1.0, 0.36);
    }
    // And a few on the other side of the sky, in Taurus, Orion and Perseus
    for _ in 0..34 / thin {
        let (far, turn) = (0.14 + 0.3 * d.next(), 2.5 + 1.4 * d.next());
        let from = SUN.add(DVec3::new(turn.cos(), turn.sin(), 0.0).scale(far)).add(DVec3::new(0.0, 0.0, -0.05 + d.bell() * 0.04));
        let way = d.way();
        let wide = 0.007 + 0.010 * d.next();
        thread(&mut d, from, way, 7, wide, 1.0, 0.30);
    }
    out
}

/// The splats as the Sun sees them, the farthest first. `thin`: only one in so many, each the denser for it.
pub fn splats(thin: usize) -> Vec<f32> {
    let [gx, gy, gz] = axes();
    let mut list = clouds(thin);
    list.sort_by(|a, b| b.at.dist(SUN).total_cmp(&a.at.dist(SUN)));
    let mut out = Vec::with_capacity(list.len() * SPLAT_STRIDE);
    let more = if thin > 1 { thin as f64 * 0.7 } else { 1.0 };
    for c in list {
        let off = c.at.sub(SUN);
        let far = off.len();
        let to = |v: DVec3| gx.scale(v.x).add(gy.scale(v.y)).add(gz.scale(v.z));
        let dir = to(off).normalize();
        // Flattened onto the sky: what of its length is seen from the side
        let long = to(c.long).scale(1.0 / far);
        let long = long.sub(dir.scale(long.dot(dir)));
        let wide = c.wide / far;
        let len = long.len().max(wide);
        let axis = if long.len() > 1e-9 { long.normalize() } else { dir.cross(DVec3::Y).normalize() };
        let axis = axis.scale(len.min(0.30));
        // Whatever lies between dims it a little, as in real air
        let dim = (-far * 0.035).exp() * more;
        out.extend([dir.x, dir.y, dir.z, wide.min(0.22), axis.x, axis.y, axis.z, (c.hides * if thin > 1 { 1.3 } else { 1.0 }).min(0.9), c.colour[0] * dim, c.colour[1] * dim, c.colour[2] * dim, 0.0].map(|v| v as f32));
    }
    out
}

/// Colour of a star by its B-V.
fn tint(bv: f64) -> [f64; 3] {
    let t = ((bv + 0.3) / 2.0).clamp(0.0, 1.0);
    let mix = |a: [f64; 3], b: [f64; 3], k: f64| [0, 1, 2].map(|i| a[i] + (b[i] - a[i]) * k);
    if t < 0.32 { mix([0.52, 0.68, 1.0], [0.98, 0.98, 1.0], t / 0.32) } else if t < 0.60 { mix([0.98, 0.98, 1.0], [1.0, 0.80, 0.52], (t - 0.32) / 0.28) } else { mix([1.0, 0.80, 0.52], [1.0, 0.50, 0.26], (t - 0.60) / 0.40) }
}

/// The brightest stars of the real sky: right ascension (h), declination (degrees), magnitude, B-V.
#[rustfmt::skip]
const BRIGHT: &[[f64; 4]] = &[
    [6.752, -16.72, -1.46, 0.00], [6.399, -52.70, -0.74, 0.15], [14.261, 19.18, -0.05, 1.23], [14.660, -60.83, -0.27, 0.71], [18.616, 38.78, 0.03, 0.00],
    [5.278, 46.00, 0.08, 0.80], [5.242, -8.20, 0.13, -0.03], [7.655, 5.22, 0.34, 0.42], [1.629, -57.24, 0.46, -0.16], [5.919, 7.41, 0.50, 1.85],
    [14.064, -60.37, 0.61, -0.23], [19.846, 8.87, 0.76, 0.22], [12.443, -63.10, 0.76, -0.24], [4.599, 16.51, 0.86, 1.54], [16.490, -26.43, 0.96, 1.83],
    [13.420, -11.16, 0.97, -0.23], [7.755, 28.03, 1.14, 1.00], [22.961, -29.62, 1.16, 0.09], [20.690, 45.28, 1.25, 0.09], [12.795, -59.69, 1.25, -0.23],
    [10.139, 11.97, 1.39, -0.11], [6.977, -28.97, 1.50, -0.21], [7.577, 31.89, 1.58, 0.03], [12.519, -57.11, 1.64, 1.59], [17.560, -37.10, 1.62, -0.22],
    [5.419, 6.35, 1.64, -0.21], [5.438, 28.61, 1.65, -0.13], [9.220, -69.72, 1.68, 0.00], [5.604, -1.20, 1.69, -0.18], [5.679, -1.94, 1.77, -0.21],
    [5.533, -0.30, 2.23, -0.22], [5.796, -9.67, 2.06, -0.17], [22.137, -46.96, 1.74, -0.13], [12.900, 55.96, 1.77, -0.02], [11.062, 61.75, 1.79, 1.07],
    [13.792, 49.31, 1.86, -0.19], [13.399, 54.93, 2.27, 0.02], [11.897, 53.69, 2.44, 0.00], [11.031, 56.38, 2.37, -0.02], [12.257, 57.03, 3.31, 0.08],
    [3.405, 49.86, 1.79, 0.48], [7.140, -26.39, 1.84, 0.68], [18.403, -34.38, 1.85, -0.03], [8.375, -59.51, 1.86, 1.28], [17.622, -43.00, 1.87, 0.40],
    [5.992, 44.95, 1.90, 0.03], [16.811, -69.03, 1.92, 1.44], [6.629, 16.40, 1.93, 0.00], [20.427, -56.74, 1.94, -0.20], [8.745, -54.71, 1.96, 0.04],
    [2.530, 89.26, 1.98, 0.60], [6.378, -17.96, 1.98, -0.23], [9.460, -8.66, 1.98, 1.44], [2.120, 23.46, 2.00, 1.15], [0.726, -17.99, 2.02, 1.02],
    [18.921, -26.30, 2.05, -0.22], [14.111, -36.37, 2.06, 0.99], [0.140, 29.09, 2.06, -0.11], [1.162, 35.62, 2.05, 1.58], [2.065, 42.33, 2.10, 1.37],
    [14.845, 74.16, 2.08, 1.47], [17.582, 12.56, 2.08, 0.15], [3.136, 40.96, 2.12, -0.05], [11.818, 14.57, 2.14, 0.09], [12.692, -48.96, 2.17, -0.01],
    [20.371, 40.26, 2.23, 0.67], [19.749, 45.13, 2.87, -0.03], [20.770, 33.97, 2.48, 1.03], [19.512, 27.96, 3.08, 1.13], [15.578, 26.71, 2.23, -0.02],
    [0.675, 56.54, 2.24, 1.17], [0.153, 59.15, 2.27, 0.34], [0.945, 60.72, 2.47, -0.15], [1.430, 60.24, 2.68, 0.13], [1.907, 63.67, 3.37, -0.15],
    [16.836, -34.29, 2.29, 1.15], [16.006, -22.62, 2.32, -0.12], [16.091, -19.81, 2.62, -0.07], [17.708, -39.03, 2.41, -0.22], [17.530, -37.30, 2.69, -0.22],
    [16.598, -28.22, 2.82, -0.25], [19.044, -29.88, 2.59, 0.08], [18.350, -29.83, 2.70, 1.38], [18.466, -25.42, 2.81, 1.04], [18.761, -26.99, 3.17, -0.11],
    [21.736, 9.88, 2.39, 1.53], [23.063, 28.08, 2.42, 1.67], [23.079, 15.21, 2.49, -0.04], [0.220, 15.18, 2.83, -0.23], [10.333, 19.84, 2.08, 1.15],
    [7.402, -29.30, 2.45, -0.08], [8.060, -40.00, 2.25, -0.26], [3.792, 24.11, 2.87, -0.09], [3.747, 24.11, 3.70, -0.11], [3.763, 24.37, 3.87, -0.07],
    [3.772, 23.95, 4.18, -0.06], [3.819, 24.05, 3.63, -0.09], [12.253, -58.75, 2.80, -0.23], [15.738, 6.43, 2.65, 1.17], [19.771, 10.61, 2.72, 1.52],
];

/// Stars one can tell apart. `most`: how many of the nameless ones.
pub fn stars(most: usize) -> Vec<f32> {
    let [gx, gy, gz] = axes();
    let mut d = Dice(77);
    let mut out = Vec::with_capacity((most + BRIGHT.len()) * STAR_STRIDE);
    let mut push = |v: DVec3, flux: f64, bv: f64, phase: f64| {
        let c = tint(bv);
        out.extend([v.x, v.y, v.z, flux, c[0], c[1], c[2], phase].map(|v| v as f32));
    };
    // Magnitude 0 is 1
    let flux = |m: f64| 10f64.powf(-0.4 * m);
    for b in BRIGHT {
        push(sky(b[0] * 15.0, b[1]), flux(b[2]), b[3], d.next());
    }
    let mut n = 0;
    while n < most {
        // Three times as many with each magnitude
        let m = 8.4 + (d.next().max(1e-9)).ln() / 1.12;
        if m < 2.9 {
            continue;
        }
        let v = if d.next() < 0.40 {
            d.way()
        } else {
            // Towards the band the more there are the farther one sees, and most in the direction of the centre
            let turn = if d.next() < 0.45 { d.bell() * 0.75 } else { d.next() * std::f64::consts::TAU };
            let high = d.bell() * if d.next() < 0.6 { 0.10 } else { 0.27 };
            gx.scale(turn.cos() * high.cos()).add(gy.scale(turn.sin() * high.cos())).add(gz.scale(high.sin()))
        };
        // Some keep together
        let v = if d.next() < 0.05 { let k = (d.next() * 26.0).floor(); let mut c = Dice(900 + k as u64); let h = c.bell() * 0.09; let a = c.next() * std::f64::consts::TAU;
            gx.scale(a.cos()).add(gy.scale(a.sin())).add(gz.scale(h)).add(d.way().scale(0.030 * d.next() * (0.3 + c.next()))).normalize() } else { v };
        let bv = if d.next() < 0.55 { -0.15 + 0.45 * d.next() } else { 0.4 + 1.3 * d.next() * d.next() };
        push(v, flux(m), bv, d.next());
        n += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_galaxy_is_a_band_with_its_centre_in_sagittarius() {
        let [x, y, z] = axes();
        assert!(x.dot(y).abs() < 1e-9 && x.dot(z).abs() < 1e-9 && y.dot(z).abs() < 1e-9);
        for thin in [1, 3] {
            let t = std::time::Instant::now();
            let s = splats(thin);
            let (mut band, mut all, mut dark, mut heart, mut back) = (0.0, 0.0, 0, 0.0, 0.0);
            for c in s.chunks_exact(SPLAT_STRIDE) {
                assert!(c.iter().all(|v| v.is_finite()));
                let v = DVec3::new(c[0] as f64, c[1] as f64, c[2] as f64);
                assert!((v.len() - 1.0).abs() < 1e-5);
                let light = c[9] as f64 * c[3] as f64 * DVec3::new(c[4] as f64, c[5] as f64, c[6] as f64).len();
                all += light;
                band += if v.dot(z).abs() < 0.26 { light } else { 0.0 };
                heart += if v.dot(x) > 0.87 { light } else { 0.0 };
                back += if v.dot(x) < -0.87 { light } else { 0.0 };
                dark += (c[7] > 0.1) as usize;
            }
            println!("{} splats, {dark} dark, {:.0} % in the band, heart/back {:.1}, {:?}", s.len() / SPLAT_STRIDE, 100.0 * band / all, heart / back, t.elapsed());
            assert!(band > 0.8 * all && heart > 3.0 * back);
        }
        let s = stars(3000);
        assert_eq!(s.len(), (3000 + BRIGHT.len()) * STAR_STRIDE);
        // Polaris stands over the pole
        assert!(s.chunks_exact(STAR_STRIDE).any(|c| c[1] > 0.9999 && c[3] > 0.1));
    }
}
