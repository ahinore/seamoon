//! Fair-weather convection in a box of air that repeats sideways, as large-eddy models of trade cumulus do it: warm,
//! damp air rises from the ground, reaches the level where its water condenses, is heated by that and climbs on until
//! drier or warmer air stops it. The clouds are where the box holds more water than it can carry as vapour.
//!
//! Heat and water are carried as the two quantities that condensation leaves alone (liquid-water potential temperature
//! and total water); how much of the water is cloud follows from them. The means are held near a sounding, so the
//! weather in the box stays the same for ever while single clouds come and go.

/// Cells along each side.
pub const N: usize = 128;
/// Levels.
pub const LEVELS: usize = 40;
/// Width and height of a cell in metres.
pub const DX: f64 = 400.0;
pub const DZ: f64 = 125.0;
/// Seconds that one step moves the air on.
pub const STEP_S: f64 = 4.0;
/// The lowest level that is drawn, and how many there are.
pub const FIRST: usize = 8;
pub const SHOWN: usize = 32;
/// Surplus of water (g/kg) at the ends of the scale of `Air::surplus`.
pub const SPAN: f32 = 1.6;

/// How fast eddies smaller than a cell mix the air sideways, m2/s.
const MIXING: f32 = 220.0;
const G: f32 = 9.81;
const CP: f32 = 1005.0;
const LV: f32 = 2.5e6;

/// Potential temperature (K) and total water (kg/kg) of the sounding at the height `z` metres.
fn sounding(z: f32) -> (f32, f32) {
    let line = |t: &[(f32, f32)]| {
        let i = t.iter().rposition(|p| p.0 <= z).unwrap_or(0).min(t.len() - 2);
        let (a, b) = (t[i], t[i + 1]);
        a.1 + (b.1 - a.1) * ((z - a.0) / (b.0 - a.0)).clamp(0.0, 1.0)
    };
    (
        line(&[(0.0, 300.0), (1450.0, 300.0), (2200.0, 302.8), (2900.0, 306.2), (3500.0, 311.0), (5000.0, 317.0)]),
        line(&[(0.0, 10.6e-3), (1450.0, 10.3e-3), (2200.0, 7.7e-3), (2900.0, 4.6e-3), (3500.0, 2.4e-3), (5000.0, 1.4e-3)]),
    )
}

/// What a level of the air has in common.
#[derive(Clone, Copy, Default)]
struct Level {
    theta: f32,
    water: f32,
    /// Temperature over potential temperature.
    exner: f32,
    /// Most vapour the air can hold at the sounding's temperature, how fast that grows with it, and the share of a
    /// surplus that is left after the heat of condensation has warmed the air.
    hold: f32,
    grow: f32,
    keep: f32,
}

pub struct Air {
    n: usize,
    levels: usize,
    dx: f32,
    dz: f32,
    dt: f32,
    at: Vec<Level>,
    /// Speeds on the lower faces of the cells.
    u: Vec<f32>,
    v: Vec<f32>,
    w: Vec<f32>,
    heat: Vec<f32>,
    water: Vec<f32>,
    press: Vec<f32>,
    spare: Vec<f32>,
    dice: u32,
}

/// Van Leer's limited slope: sharp edges without overshoot.
#[inline(always)]
fn slope(a: f32, b: f32) -> f32 {
    if a * b > 0.0 { 2.0 * a * b / (a + b) } else { 0.0 }
}

/// Value carried through a face at `c` cells a step, from the four cells around it.
#[inline(always)]
fn face(c: f32, m2: f32, m1: f32, p0: f32, p1: f32) -> f32 {
    if c >= 0.0 {
        m1 + 0.5 * (1.0 - c) * slope(m1 - m2, p0 - m1)
    } else {
        p0 - 0.5 * (1.0 + c) * slope(p0 - m1, p1 - p0)
    }
}

impl Air {
    /// Air at rest.
    fn still(n: usize, levels: usize, dx: f64, dz: f64, dt: f64, seed: u32) -> Self {
        let size = n * n * levels;
        let at: Vec<Level> = (0..levels)
            .map(|k| {
                let z = (k as f32 + 0.5) * dz as f32;
                let (theta, water) = sounding(z);
                let exner = 1.0 - G * z / (CP * 300.0);
                let t = theta * exner;
                let p = 101325.0 * exner.powf(3.5);
                let e = 611.2 * (17.67 * (t - 273.15) / (t - 29.65)).exp();
                let hold = 0.622 * e / (p - 0.378 * e);
                let grow = LV / (461.5 * t * t);
                Level { theta, water, exner, hold, grow, keep: 1.0 / (1.0 + LV / CP * hold * grow) }
            })
            .collect();
        Self {
            n, levels, dx: dx as f32, dz: dz as f32, dt: dt as f32,
            u: vec![0.0; size], v: vec![0.0; size], w: vec![0.0; size],
            heat: (0..size).map(|i| at[i / (n * n)].theta).collect(),
            water: (0..size).map(|i| at[i / (n * n)].water).collect(),
            press: vec![0.0; size], spare: vec![0.0; size], dice: seed | 1, at,
        }
    }

    /// Stirs air at rest.
    fn sown(mut self) -> Self {
        let (n, levels, dx, dz) = (self.n, self.levels, self.dx as f64, self.dz as f64);
        let air = &mut self;
        for i in 0..n * n * (levels / 4) {
            let r = air.roll();
            air.heat[i] += 0.3 * (r - 0.5);
        }
        // Clouds of all ages to begin with: columns of damp air that already reach some way up
        let wide = n as f64 * dx;
        for _ in 0..(wide * wide / 9.0e6) as usize {
            let [x, y, size, tall] = [air.roll() as f64 * wide, air.roll() as f64 * wide, air.roll() as f64, air.roll() as f64];
            let (radius, top) = (500.0 + 1100.0 * size * size, 1700.0 + 1500.0 * tall * (0.4 + 0.6 * size));
            for k in 0..levels {
                let z = (k as f64 + 0.5) * dz;
                if z > top {
                    break;
                }
                for j in 0..n {
                    for i in 0..n {
                        let off = |a: f64, b: f64| (a - b).abs().min(wide - (a - b).abs());
                        let d = off(i as f64 * dx, x).hypot(off(j as f64 * dx, y)) / radius;
                        if d < 2.5 {
                            let (s, at) = ((-d * d).exp() as f32, (k * n + j) * n + i);
                            // As the air at the ground is, thinned by what it took in on the way
                            let share = s * (1.0 - 0.45 * (z / top) as f32);
                            air.heat[at] += (air.at[0].theta + 0.3 - air.heat[at]) * share;
                            air.water[at] += (air.at[0].water - air.water[at]) * share;
                            air.w[at] += if k > 0 { 2.0 * s } else { 0.0 };
                        }
                    }
                }
            }
        }
        self
    }

    /// A box full of clouds: a coarse one is run until its clouds come and go, then refined.
    pub fn new(seed: u32) -> Self {
        Self::after(seed, ROUGH_STEPS)
    }

    fn after(seed: u32, rough_steps: usize) -> Self {
        let mut rough = Self::still(N / 2, LEVELS / 2, DX * 2.0, DZ * 2.0, STEP_S * 2.0, seed).sown();
        for _ in 0..rough_steps {
            rough.step();
        }
        let mut air = Self::still(N, LEVELS, DX, DZ, STEP_S, seed);
        let c = N / 2;
        for k in 0..LEVELS {
            let (theta, water) = (air.at[k].theta - rough.at[k / 2].theta, air.at[k].water - rough.at[k / 2].water);
            for j in 0..N {
                for i in 0..N {
                    let (a, b) = ((k * N + j) * N + i, ((k / 2) * c + j / 2) * c + i / 2);
                    air.heat[a] = rough.heat[b] + theta;
                    air.water[a] = (rough.water[b] + water).max(0.0);
                    air.u[a] = rough.u[b];
                    air.v[a] = rough.v[b];
                    air.w[a] = rough.w[b];
                }
            }
        }
        air
    }

    fn roll(&mut self) -> f32 {
        self.dice ^= self.dice << 13;
        self.dice ^= self.dice >> 17;
        self.dice ^= self.dice << 5;
        self.dice as f32 / u32::MAX as f32
    }

    /// Water beyond what the cell can hold as vapour, kg/kg; below nought where it could hold more.
    #[inline(always)]
    fn over(l: &Level, heat: f32, water: f32) -> f32 {
        let x = l.grow * (heat - l.theta) * l.exner;
        let hold = l.hold * (1.0 + x * (1.0 + x * (0.5 + x / 6.0)));
        (water - hold) * l.keep
    }

    /// Carries one of the five fields along.
    fn carry(&mut self, which: usize) {
        let (n, m) = (self.n, self.n - 1);
        let nn = n * n;
        let (cx, cz) = (self.dt / self.dx, self.dt / self.dz);
        let mix = MIXING * cx / self.dx;
        let field = std::mem::take(match which { 0 => &mut self.u, 1 => &mut self.v, 2 => &mut self.w, 3 => &mut self.heat, _ => &mut self.water });
        let mut out = std::mem::take(&mut self.spare);
        out.copy_from_slice(&field);
        let top = self.levels;
        let mut fx = vec![0.0f32; nn];
        if which > 2 {
            // Air that has not quite been made to flow in and out alike must not make heat or water
            for k in 0..top {
                for j in 0..n {
                    let (row, next) = ((k * n + j) * n, (k * n + ((j + 1) & m)) * n);
                    for i in 0..n {
                        let at = row + i;
                        let up = if k + 1 < top { self.w[at + nn] } else { 0.0 };
                        out[at] += field[at] * ((self.u[row + ((i + 1) & m)] - self.u[at] + self.v[next + i] - self.v[at]) * cx + (up - self.w[at]) * cz);
                    }
                }
            }
        }
        // Along x and y the speed on the face of a scalar cell; for the speeds themselves the mean of the two faces
        for k in 0..top {
            let lay = k * nn;
            for j in 0..n {
                let row = lay + j * n;
                for i in 0..n {
                    let at = row + i;
                    let s = match which {
                        0 => 0.5 * (field[row + ((i + m) & m)] + field[at]),
                        1 => 0.5 * (self.u[at] + self.u[lay + ((j + m) & m) * n + i]),
                        2 => if k > 0 { 0.5 * (self.u[at] + self.u[at - nn]) } else { self.u[at] },
                        _ => self.u[at],
                    } * cx;
                    let g = |d: usize| field[row + ((i + n + d - 2) & m)];
                    fx[j * n + i] = s * face(s, g(0), g(1), g(2), g(3)) - mix * (g(2) - g(1));
                }
            }
            for j in 0..n {
                for i in 0..n {
                    out[lay + j * n + i] += fx[j * n + i] - fx[j * n + ((i + 1) & m)];
                }
            }
            for j in 0..n {
                let below = lay + ((j + m) & m) * n;
                let (r0, r1, r2, r3) = (lay + ((j + n - 2) & m) * n, below, lay + j * n, lay + ((j + 1) & m) * n);
                for i in 0..n {
                    let at = r2 + i;
                    let s = match which {
                        0 => 0.5 * (self.v[at] + self.v[r2 + ((i + m) & m)]),
                        1 => 0.5 * (field[at] + field[below + i]),
                        2 => if k > 0 { 0.5 * (self.v[at] + self.v[at - nn]) } else { self.v[at] },
                        _ => self.v[at],
                    } * cx;
                    fx[j * n + i] = s * face(s, field[r0 + i], field[r1 + i], field[r2 + i], field[r3 + i]) - mix * (field[r2 + i] - field[r1 + i]);
                }
            }
            for j in 0..n {
                let next = ((j + 1) & m) * n;
                for i in 0..n {
                    out[lay + j * n + i] += fx[j * n + i] - fx[next + i];
                }
            }
        }
        for k in 1..top {
            let lay = k * nn;
            for j in 0..n {
                for i in 0..n {
                    let at = lay + j * n + i;
                    let s = match which {
                        0 => 0.5 * (self.w[at] + self.w[lay + j * n + ((i + m) & m)]),
                        1 => 0.5 * (self.w[at] + self.w[lay + ((j + m) & m) * n + i]),
                        2 => 0.5 * (field[at] + field[at - nn]),
                        _ => self.w[at],
                    } * cz;
                    if s == 0.0 {
                        continue;
                    }
                    let (m1, p0) = (field[at - nn], field[at]);
                    let m2 = if k > 1 { field[at - 2 * nn] } else { m1 };
                    let p1 = if k + 1 < top { field[at + nn] } else { p0 };
                    let f = s * face(s, m2, m1, p0, p1);
                    out[at] += f;
                    out[at - nn] -= f;
                }
            }
        }
        *match which { 0 => &mut self.u, 1 => &mut self.v, 2 => &mut self.w, 3 => &mut self.heat, _ => &mut self.water } = out;
        self.spare = field;
    }

    pub fn step(&mut self) {
        let (n, m) = (self.n, self.n - 1);
        let nn = n * n;
        let dt = self.dt;
        for f in [3, 4, 0, 1, 2] {
            self.carry(f);
        }
        self.w[..nn].fill(0.0);

        // The ground warms and wets the lowest air, unevenly; rays cool the rest; means go back towards the sounding
        for j in 0..n {
            for i in 0..n {
                let r = self.roll();
                let i0 = j * n + i;
                self.heat[i0] += dt * 0.10 / self.dz * (0.4 + 1.2 * r);
                self.water[i0] = (self.water[i0] + dt * 1.3e-4 / self.dz * (0.4 + 1.2 * r)).max(0.0);
            }
        }
        for k in 0..self.levels {
            let l = self.at[k];
            let lay = k * nn..(k + 1) * nn;
            let mean = |f: &[f32]| f.iter().sum::<f32>() / nn as f32;
            let pull = dt / 2400.0;
            let dh = (l.theta - mean(&self.heat[lay.clone()])) * pull;
            let dw = (l.water - mean(&self.water[lay.clone()])) * pull;
            let (du, dv) = (-mean(&self.u[lay.clone()]) * pull, -mean(&self.v[lay.clone()]) * pull);
            let mut lift = 0.0;
            for i in lay.clone() {
                self.heat[i] += dh;
                self.water[i] += dw;
                self.u[i] += du;
                self.v[i] += dv;
                let cloud = Self::over(&l, self.heat[i], self.water[i]).max(0.0);
                let theta = self.heat[i] + LV / (CP * l.exner) * cloud;
                let b = G * (theta / l.theta - 1.0 + 0.61 * (self.water[i] - cloud) - cloud);
                self.spare[i] = b;
                lift += b;
            }
            lift /= nn as f32;
            // A calm lid, and drag on the ground
            let z = (k as f32 + 0.5) / self.levels as f32;
            let calm = 1.0 - dt * (if k == 0 { 0.004 } else { 0.0 } + 0.02 * ((z - 0.86) / 0.14).max(0.0));
            for i in lay {
                self.spare[i] -= lift;
                self.u[i] *= calm;
                self.v[i] *= calm;
                self.w[i] *= calm;
            }
        }
        for i in nn..nn * self.levels {
            self.w[i] += dt * 0.5 * (self.spare[i] + self.spare[i - nn]);
        }

        // Pressure: whatever piles up is pushed away again
        let (ax, az) = (1.0 / (self.dx * self.dx), 1.0 / (self.dz * self.dz));
        let (rx, rz) = (1.0 / self.dx, 1.0 / self.dz);
        let top = self.levels - 1;
        for k in 0..=top {
            for j in 0..n {
                let row = (k * n + j) * n;
                let next = (k * n + ((j + 1) & m)) * n;
                for i in 0..n {
                    let at = row + i;
                    let up = if k < top { self.w[at + nn] } else { 0.0 };
                    self.spare[at] = ((self.u[row + ((i + 1) & m)] - self.u[at] + self.v[next + i] - self.v[at]) * rx + (up - self.w[at]) * rz) / dt;
                }
            }
        }
        for round in 0..PRESSURE_ROUNDS * 2 {
            for k in 0..=top {
                let c = 4.0 * ax + if k > 0 { az } else { 0.0 } + if k < top { az } else { 0.0 };
                let c = 1.7 / c;
                for j in 0..n {
                    let row = (k * n + j) * n;
                    let (prev, next) = ((k * n + ((j + m) & m)) * n, (k * n + ((j + 1) & m)) * n);
                    let mut i = (round + j + k) & 1;
                    while i < n {
                        let at = row + i;
                        let p = &self.press;
                        let mut sum = ax * (p[row + ((i + m) & m)] + p[row + ((i + 1) & m)] + p[prev + i] + p[next + i]);
                        if k > 0 {
                            sum += az * p[at - nn];
                        }
                        if k < top {
                            sum += az * p[at + nn];
                        }
                        self.press[at] = -0.7 * p[at] + c * (sum - self.spare[at]);
                        i += 2;
                    }
                }
            }
        }
        for k in 0..=top {
            for j in 0..n {
                let row = (k * n + j) * n;
                let prev = (k * n + ((j + m) & m)) * n;
                for i in 0..n {
                    let at = row + i;
                    let p = self.press[at];
                    self.u[at] -= dt * rx * (p - self.press[row + ((i + m) & m)]);
                    self.v[at] -= dt * rx * (p - self.press[prev + i]);
                    if k > 0 {
                        self.w[at] -= dt * rz * (p - self.press[at - nn]);
                    }
                }
            }
        }
    }

    /// Surplus of water in the levels that are drawn, on a scale of one byte from `-SPAN` to `SPAN` g/kg.
    pub fn surplus(&self) -> Vec<u8> {
        let nn = self.n * self.n;
        (FIRST * nn..(FIRST + SHOWN) * nn)
            .map(|i| {
                let s = Self::over(&self.at[i / nn], self.heat[i], self.water[i]) * 1000.0;
                (127.5 + 127.5 * s / SPAN).round().clamp(0.0, 255.0) as u8
            })
            .collect()
    }
}

/// Cells along each edge of the block of billows.
pub const GRAIN: usize = 64;

/// A block of billows that repeats every way, coarse and fine: what the box is too coarse to hold. Each is a heap of
/// round lumps, large ones with smaller ones on them, as the heads of rising air are.
pub fn grain() -> Vec<u8> {
    // One minus the distance to the nearest of the points strewn over `n` cells along each edge
    let strew = |n: usize, seed: i32| -> Vec<[f32; 3]> {
        (0..n * n * n).map(|i| [0, 1, 2].map(|c| crate::noise::hash3a((i % n) as i32, (i / n % n) as i32, (i / n / n) as i32, seed * 31 + c * 977) as f32)).collect()
    };
    let lump = |pts: &[[f32; 3]], n: usize, p: [f32; 3]| -> f32 {
        let q = p.map(|x| x * n as f32);
        let c = q.map(|x| x.floor() as i32);
        let mut best = 9.0f32;
        for i in 0..27 {
            let k = [c[0] + i % 3 - 1, c[1] + i / 3 % 3 - 1, c[2] + i / 9 - 1];
            let w = k.map(|x| x.rem_euclid(n as i32) as usize);
            let o = pts[(w[2] * n + w[1]) * n + w[0]];
            best = best.min((0..3).map(|a| (k[a] as f32 + o[a] - q[a]).powi(2)).sum());
        }
        1.0 - best.sqrt().min(1.0)
    };
    let sizes = [4usize, 7, 13];
    let pts: Vec<_> = sizes.iter().map(|&n| strew(n, 900 + n as i32)).collect();
    let mut out = Vec::with_capacity(GRAIN * GRAIN * GRAIN * 2);
    for i in 0..GRAIN * GRAIN * GRAIN {
        let p = [i % GRAIN, i / GRAIN % GRAIN, i / GRAIN / GRAIN].map(|x| (x as f32 + 0.5) / GRAIN as f32);
        let l = [0, 1, 2].map(|k| lump(&pts[k], sizes[k], p));
        for v in [l[0] * 0.60 + l[1] * 0.28 + l[2] * 0.12, l[1] * 0.65 + l[2] * 0.35] {
            out.push((v * 1.15 * 255.0).clamp(0.0, 255.0) as u8);
        }
    }
    out
}

const ROUGH_STEPS: usize = 80;
const PRESSURE_ROUNDS: usize = 10;

#[cfg(test)]
mod tests {
    use super::*;

    /// Share of columns with cloud, lowest and highest cloudy height, greatest speed upwards.
    fn look(a: &Air) -> (f64, f64, f64, f32) {
        let nn = a.n * a.n;
        let mut cols = vec![false; nn];
        let (mut low, mut high) = (f64::MAX, 0.0f64);
        for i in 0..nn * a.levels {
            if Air::over(&a.at[i / nn], a.heat[i], a.water[i]) > 1e-5 {
                cols[i % nn] = true;
                let z = (i / nn) as f64 * a.dz as f64;
                low = low.min(z);
                high = high.max(z + a.dz as f64);
            }
        }
        (cols.iter().filter(|c| **c).count() as f64 / nn as f64, low, high, a.w.iter().cloned().fold(0.0, f32::max))
    }

    #[test]
    fn clouds_stay_between_base_and_lid() {
        let mut a = Air::new(7);
        for _ in 0..3 {
            for _ in 0..8 {
                a.step();
            }
            let (share, low, high, up) = look(&a);
            assert!((0.04..0.45).contains(&share), "share of sky with clouds {share}");
            assert!((1000.0..2000.0).contains(&low), "base at {low} m");
            assert!((2200.0..=FIRST as f64 * DZ + SHOWN as f64 * DZ).contains(&high), "tops at {high} m");
            assert!((1.0..25.0).contains(&up), "updraught of {up} m/s");
        }
        assert_eq!(a.surplus().len(), N * N * SHOWN);
    }

    #[test]
    fn air_neither_piles_up_nor_goes_missing() {
        let mut a = Air::after(7, 30);
        for _ in 0..10 {
            a.step();
        }
        let nn = a.n * a.n;
        assert!(a.heat.iter().chain(&a.water).chain(&a.w).all(|x| x.is_finite()));
        assert!(a.w[..nn].iter().all(|w| *w == 0.0), "air through the ground");
        // As much goes up through any level as comes down
        for k in 1..a.levels {
            let (sum, size) = a.w[k * nn..(k + 1) * nn].iter().fold((0.0f64, 0.0f64), |s, w| (s.0 + *w as f64, s.1 + w.abs() as f64));
            assert!(sum.abs() < size * 0.12 + 1.0, "level {k}: {sum} of {size}");
        }
        for k in 0..a.levels {
            let mean = |f: &[f32]| f[k * nn..(k + 1) * nn].iter().map(|x| *x as f64).sum::<f64>() / nn as f64;
            assert!((mean(&a.heat) - a.at[k].theta as f64).abs() < 1.5 && (mean(&a.water) - a.at[k].water as f64).abs() < 2.0e-3, "level {k} drifts off");
        }
    }

    #[test]
    fn billows_repeat_without_a_seam() {
        let g = grain();
        let at = |i: usize, j: usize, k: usize| g[((k % GRAIN * GRAIN + j % GRAIN) * GRAIN + i % GRAIN) * 2] as i32;
        let jump = |i: usize| (0..GRAIN * GRAIN).map(|a| (at(i, a % GRAIN, a / GRAIN) - at(i + 1, a % GRAIN, a / GRAIN)).abs()).sum::<i32>();
        let inside = (0..GRAIN - 1).map(jump).max().unwrap();
        assert!(jump(GRAIN - 1) <= inside * 11 / 10, "{} at the seam, {inside} inside", jump(GRAIN - 1));
    }
}
