//! The waves of the sea, as the wind raises them.
//!
//! The JONSWAP spectrum says how much of the sea's motion lies in waves of each length and direction, for the speed of the
//! wind and the way it has had to blow. Three square tiles of different size (`TILE_M`) hold it, each its own range of
//! lengths; the graphics card turns them into heights by Fourier transform (`gpu_sea.rs`). The first tile, with all the
//! waves longer than 16 m, is worked out here as well, from the same numbers: ships ride on the waves that are drawn.
//!
//! Tiles are flat and the Earth is not, so they lie on a plane that touches it near the camera. When the camera has gone
//! far from there, or the wind has changed, another one fades in.

use std::cell::RefCell;
use std::f64::consts::{PI, TAU};
use std::rc::Rc;

use crate::math::{smoothstep, DVec3};
use crate::terrain::R_EARTH;
use crate::wind;

pub const CASCADES: usize = 3;
/// Edges of the tiles. As in the shaders.
pub const TILE_M: [f64; CASCADES] = [503.0, 83.0, 13.0];
/// Waves of each tile, in waves per edge: from, to.
const RANGE: [(f64, f64); CASCADES] = [(0.0, 30.5), (30.5 * 83.0 / 503.0, 36.0), (36.0 * 13.0 / 83.0, 100.0)];
/// All waves come round again after this time, so that single precision is enough for their phases. As in the shaders.
pub const PERIOD_S: f64 = 600.0;
/// How far the water sways to and fro, in shares of what theory says: it makes crests sharp and troughs wide.
pub const CHOP: f64 = 1.1;
const G: f64 = 9.81;
/// Way the wind has blown over the water, in metres. A light wind is done with the sea sooner: more does not raise it further.
fn fetch(wind: f64) -> f64 {
    (22_500.0 * wind * wind / G).min(150_000.0)
}
/// In a gale the great waves are higher and steeper than the law has them: seen on a screen those look tame.
fn wild(wind: f64) -> f64 {
    1.0 + 1.6 * smoothstep(14.0, 25.0, wind)
}
/// Significant height that such a wind raises. As `seaHigh` in the shaders.
pub fn high(wind: f64) -> f64 {
    0.0016 * (fetch(wind) / G).sqrt() * wind * wild(wind)
}
/// Middle length that decides how a tile's waves feel the bottom. As in the shaders.
const FEELS_M: [f64; CASCADES] = [60.0, 7.0, 1.0];

/// Two numbers from the normal distribution, always the same for one wave.
fn chance(c: usize, n: i32, m: i32) -> (f64, f64) {
    let mut x = 0x9E37_79B9_7F4A_7C15u64 ^ (c as u64) << 48 ^ ((n + 4096) as u64) << 24 ^ (m + 4096) as u64;
    let mut next = || {
        x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = x;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    };
    let r = (-2.0 * (1.0 - next()).ln()).sqrt();
    let (s, c) = (TAU * next()).sin_cos();
    (r * c, r * s)
}

/// Share of the energy at angle `a` from the main direction, spread by `s`; adds up to 1 over the circle.
fn spread(a: f64, s: f64) -> f64 {
    // gamma(s + 1) / gamma(s + 1/2), within a thousandth
    let ratio = (s + 0.25 + 1.0 / (32.0 * s + 8.0)).sqrt();
    ratio / (2.0 * PI.sqrt()) * (a * 0.5).cos().abs().powf(2.0 * s)
}

/// Energy of the waves with wave vector `(kx, kz)`, x being downwind, in m² for each (rad/m)².
fn energy(kx: f64, kz: f64, wind: f64) -> f64 {
    let k = kx.hypot(kz);
    let w = (G * k).sqrt();
    let a = kz.atan2(kx);
    // Wind sea: JONSWAP, with Hasselmann's spreading
    let fetch = fetch(wind);
    let peak = 22.0 * (G * G / (wind * fetch)).cbrt();
    // The peak wears down as the sea comes of age; the height is that of the measured growth law
    let age = (fetch * G / (wind * wind)).ln();
    let sharp = 3.3 - 2.3 * ((age - 2000f64.ln()) / 11.25f64.ln()).clamp(0.0, 1.0);
    let alpha = 1.6e-7 * fetch * wind * wind / G * 5.0 * peak.powi(4) / (G * G) * (1.0 - 0.287 * sharp.ln());
    let sigma = if w <= peak { 0.07 } else { 0.09 };
    let r = (-(w - peak).powi(2) / (2.0 * (sigma * peak).powi(2))).exp();
    let sea = alpha * G * G / w.powi(5) * (-1.25 * (peak / w).powi(4)).exp() * sharp.powf(r) * (1.0 + (wild(wind).powi(2) - 1.0) * smoothstep(3.0, 1.6, w / peak));
    let s = if w <= peak { 6.97 * (w / peak).powf(4.06) } else { 9.77 * (w / peak).powf(-2.33 - 1.45 * (wind * peak / G - 1.17)) };
    // Swell from a storm far away, 0.7 m high, across the wind
    let (ws, wide) = (TAU / 9.0, 0.07);
    let swell = 0.7f64.powi(2) / 16.0 * (-(w - ws).powi(2) / (2.0 * wide * wide)).exp() / (wide * TAU.sqrt());
    let sum = sea * spread(a, s.clamp(0.4, 40.0)) + swell * spread(a - 0.9, 25.0);
    // Ripples shorter than a hand die out
    sum * (G / (2.0 * w)) / k * (-(k * 0.012).powi(2)).exp()
}

/// Whether the wave `(n, m)` belongs to tile `c`.
fn holds(c: usize, n: i32, m: i32) -> bool {
    let at = f64::from(n).hypot(f64::from(m));
    at > 0.5 && at >= RANGE[c].0 && at < RANGE[c].1
}

/// Amplitude and phase of the wave `(n, m)` of tile `c` at time 0.
fn wave(c: usize, n: i32, m: i32, wind: f64) -> [f64; 2] {
    if !holds(c, n, m) {
        return [0.0; 2];
    }
    let dk = TAU / TILE_M[c];
    let (a, b) = chance(c, n, m);
    let h = (energy(f64::from(n) * dk, f64::from(m) * dk, wind) * 0.25).sqrt() * dk;
    [a * h, b * h]
}

/// Waves that run round in `PERIOD_S` at a wave number of `k`: a whole number of times.
fn turns(k: f64) -> f64 {
    ((G * k).sqrt() * PERIOD_S / TAU + 0.5).floor()
}

/// What the graphics card starts from: `size` x `size` texels of the wave with that index, and of the opposite one mirrored.
pub fn spectrum(c: usize, size: usize, wind: f64) -> Vec<f32> {
    let half = size as i32 / 2;
    let signed = |i: usize| if (i as i32) < half { i as i32 } else { i as i32 - size as i32 };
    let mut all = vec![[0.0; 2]; size * size];
    for j in 0..size {
        for i in 0..size {
            let (n, m) = (signed(i), signed(j));
            if n != -half && m != -half {
                all[j * size + i] = wave(c, n, m, wind);
            }
        }
    }
    let mut out = Vec::with_capacity(size * size * 4);
    for j in 0..size {
        for i in 0..size {
            let (a, b) = (all[j * size + i], all[(size - j) % size * size + (size - i) % size]);
            out.extend([a[0] as f32, a[1] as f32, b[0] as f32, -b[1] as f32]);
        }
    }
    out
}

/// Mean square slope of the waves in a `spectrum` of tile `c`.
pub fn steepness(c: usize, size: usize, spectrum: &[f32]) -> f64 {
    let dk = TAU / TILE_M[c];
    let signed = |i: usize| if i < size / 2 { i as f64 } else { i as f64 - size as f64 };
    spectrum
        .chunks_exact(4)
        .enumerate()
        .map(|(i, h)| (signed(i % size).powi(2) + signed(i / size).powi(2)) * dk * dk * 2.0 * (f64::from(h[0]).powi(2) + f64::from(h[1]).powi(2)))
        .sum()
}

/// Share of the sea that is white with foam (Monahan and O'Muircheartaigh).
pub fn whitecaps(wind: f64) -> f64 {
    3.84e-6 * wind.powf(3.41)
}

/// How many standard deviations are exceeded in a share `p` of all cases, below one half.
pub fn rare(p: f64) -> f64 {
    let t = (-2.0 * p.clamp(1e-9, 0.5).ln()).sqrt();
    t - (2.30753 + 0.27061 * t) / (1.0 + t * (0.99229 + 0.04481 * t))
}

/// Significant height: the mean of the highest third of the waves.
pub fn height(wind: f64) -> f64 {
    let (mut sum, n) = (0.0, 4000);
    for i in 0..n {
        let w = 0.25 + 6.0 * (f64::from(i) + 0.5) / f64::from(n);
        let k = w * w / G;
        let ring: f64 = (0..24).map(|a| { let a = TAU * f64::from(a) / 24.0; energy(k * a.cos(), k * a.sin(), wind) }).sum::<f64>() * TAU / 24.0;
        sum += ring * k * (2.0 * w / G) * 6.0 / f64::from(n);
    }
    4.0 * sum.sqrt()
}

/// Tiles that are worked out here, for those who float on them: cells along the edge, and the shortest wave taken, in waves
/// per edge. A hull does not feel shorter ones.
const FELT: [(usize, i32); 2] = [(128, 31), (32, 11)];

struct Tile {
    /// Which one, and its cells along the edge.
    c: usize,
    edge: usize,
    /// Which cell of the lattice a wave is, the wave and its mirror, and its turns in `PERIOD_S`.
    waves: Vec<(usize, [f64; 4], f64)>,
    /// Time it was last worked out for, and of each cell the way of the water: downwind, up, to the right.
    now: RefCell<(f64, Vec<[f64; 3]>)>,
}

fn fourier(a: &mut [[f64; 2]]) {
    let n = a.len();
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            a.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let (s, c) = (TAU / len as f64).sin_cos();
        for start in (0..n).step_by(len) {
            let mut w = [1.0, 0.0];
            for k in start..start + len / 2 {
                let (u, v) = (a[k], a[k + len / 2]);
                let v = [v[0] * w[0] - v[1] * w[1], v[0] * w[1] + v[1] * w[0]];
                a[k] = [u[0] + v[0], u[1] + v[1]];
                a[k + len / 2] = [u[0] - v[0], u[1] - v[1]];
                w = [w[0] * c - w[1] * s, w[0] * s + w[1] * c];
            }
        }
        len *= 2;
    }
}

type Tiles = [Tile; FELT.len()];

fn tiles(wind: f64) -> Rc<Tiles> {
    Rc::new(std::array::from_fn(|c| Tile::new(c, wind)))
}

impl Tile {
    fn new(c: usize, wind: f64) -> Self {
        let (edge, reach) = FELT[c];
        let place = |n: i32| n.rem_euclid(edge as i32) as usize;
        let mut waves = Vec::new();
        for m in -reach..=reach {
            for n in -reach..=reach {
                if holds(c, n, m) && n * n + m * m <= reach * reach {
                    let (a, b) = (wave(c, n, m, wind), wave(c, -n, -m, wind));
                    let k = f64::from(n).hypot(f64::from(m)) * TAU / TILE_M[c];
                    waves.push((place(m) * edge + place(n), [a[0], a[1], b[0], -b[1]], turns(k)));
                }
            }
        }
        Self { c, edge, waves, now: RefCell::new((f64::NAN, vec![[0.0; 3]; edge * edge])) }
    }

    /// The waves of this tile and of `was`, which has `1 - share` of them, at `time`.
    fn work_out(&self, was: Option<&Tile>, share: f64, time: f64) {
        if self.now.borrow().0 == time {
            return;
        }
        let n = self.edge;
        let part = (time / PERIOD_S).rem_euclid(1.0);
        // Two real fields fit in one complex one: height and downwind, and to the right on its own
        let mut one = vec![[0.0; 2]; n * n];
        let mut two = vec![[0.0; 2]; n * n];
        let signed = |i: usize| if i < n / 2 { i as f64 } else { i as f64 - n as f64 };
        for (i, (at, h, turns)) in self.waves.iter().enumerate() {
            let h = was.map_or(*h, |w| std::array::from_fn(|k| w.waves[i].1[k] * (1.0 - share) + h[k] * share));
            let (s, c) = (TAU * (turns * part).fract()).sin_cos();
            let hr = h[0] * c + h[1] * s + h[2] * c - h[3] * s;
            let hi = h[1] * c - h[0] * s + h[3] * c + h[2] * s;
            let (kx, kz) = (signed(at % n), signed(at / n));
            let l = kx.hypot(kz);
            // The sway is i * k / |k| times the height
            let (x, z) = ([-hi * kx / l, hr * kx / l], [-hi * kz / l, hr * kz / l]);
            one[*at] = [hr - x[1], hi + x[0]];
            two[*at] = z;
        }
        for field in [&mut one, &mut two] {
            // Rows without a wave stay empty
            let reach = FELT[self.c].1 as usize;
            for (j, row) in field.chunks_exact_mut(n).enumerate() {
                if j <= reach || j >= n - reach {
                    fourier(row);
                }
            }
            let mut col = vec![[0.0; 2]; n];
            for i in 0..n {
                for j in 0..n {
                    col[j] = field[j * n + i];
                }
                fourier(&mut col);
                for j in 0..n {
                    field[j * n + i] = col[j];
                }
            }
        }
        let mut now = self.now.borrow_mut();
        now.0 = time;
        for (o, (a, b)) in now.1.iter_mut().zip(one.iter().zip(&two)) {
            *o = [a[1] * CHOP, a[0], b[0] * CHOP];
        }
    }

    /// Way of the water that rests at `(x, z)`, in metres on the tile.
    fn way(&self, x: f64, z: f64) -> [f64; 3] {
        let now = self.now.borrow();
        let (u, v) = (x / TILE_M[self.c] * self.edge as f64, z / TILE_M[self.c] * self.edge as f64);
        let (i, j) = (u.floor(), v.floor());
        let bend = |t: f64| [((-0.5 * t + 1.0) * t - 0.5) * t, (1.5 * t - 2.5) * t * t + 1.0, ((-1.5 * t + 2.0) * t + 0.5) * t, (0.5 * t - 0.5) * t * t];
        let (a, b) = (bend(u - i), bend(v - j));
        let cell = |k: f64| k.rem_euclid(self.edge as f64) as usize;
        let mut out = [0.0; 3];
        for (q, wz) in b.iter().enumerate() {
            for (p, wx) in a.iter().enumerate() {
                let c = now.1[cell(j + q as f64 - 1.0) * self.edge + cell(i + p as f64 - 1.0)];
                for (o, c) in out.iter_mut().zip(c) {
                    *o += c * wx * wz;
                }
            }
        }
        out
    }
}

/// A plane that touches the Earth at `at`, on which the tiles lie.
#[derive(Clone, Copy)]
pub struct Plane {
    pub at: DVec3,
    /// Downwind and to its right.
    pub along: DVec3,
    pub right: DVec3,
}

impl Plane {
    fn new(at: DVec3) -> Self {
        let (along, right) = wind::axes(at);
        Self { at, along, right }
    }

    /// Place of `p` on the plane.
    pub fn spot(&self, p: DVec3) -> (f64, f64) {
        let q = p.sub(self.at.scale(R_EARTH));
        (q.dot(self.along), q.dot(self.right))
    }

    fn lift(&self, tiles: &Tiles, p: DVec3, grown: [f64; 2]) -> f64 {
        let (x, z) = self.spot(p);
        let way = |x: f64, z: f64| {
            let (a, b) = (tiles[0].way(x, z), tiles[1].way(x, z));
            [0, 1, 2].map(|i| a[i] * grown[0] + b[i] * grown[1])
        };
        // The water that is here now rests somewhere else
        let mut from = (x, z);
        for _ in 0..3 {
            let w = way(from.0, from.1);
            from = (x - w[0], z - w[2]);
        }
        way(from.0, from.1)[1]
    }
}

/// How much waves of tile `c` grow or shrink over `depth` metres of water. As `shoal` in the shaders.
pub fn shoal(c: usize, depth: f64, wind: f64) -> f64 {
    let d = depth.max(0.0);
    // Shelter of the land
    let open = if c == 0 { 0.45 + 0.55 * smoothstep(5.0, 80.0, d) } else { 0.7 + 0.3 * smoothstep(3.0, 40.0, d) };
    // The great ones break before they come in
    let most = if c == 0 { (1.0 + 0.24 * d) / high(wind) } else { 1.0 };
    (open.min(most) * (1.0 + 0.35 * (-d / (0.10 * FEELS_M[c])).exp())).min(d * 0.15)
}

#[derive(Clone)]
pub struct Sea {
    pub now: Plane,
    /// The one that is going out, while the other comes in.
    pub before: Option<Plane>,
    /// Share of the one coming in.
    pub share: f64,
    /// Speed of the wind that made the waves, m/s; that of the waves dying down, and the share of the new ones.
    pub wind: f64,
    pub wind_was: f64,
    pub wind_share: f64,
    /// Five plain waves instead, for cards that cannot work out the others.
    pub simple: bool,
    here: DVec3,
    tiles: Rc<Tiles>,
    tiles_was: Rc<Tiles>,
}

/// Seconds until another plane, or the waves of another wind, have taken over.
const TURN_S: f64 = 6.0;
const WIND_S: f64 = 9.0;

impl Sea {
    pub fn new(cam: DVec3) -> Self {
        let d = cam.normalize();
        let wind = wind::speed(d, 0.0).round();
        let tiles = tiles(wind);
        Self { now: Plane::new(d), before: None, share: 1.0, wind, wind_was: wind, wind_share: 1.0, simple: false, here: d, tiles_was: tiles.clone(), tiles }
    }

    /// Follows the camera, which is at `cam`, in weather as bad as `gale`.
    pub fn step(&mut self, dt: f64, cam: DVec3, gale: f64) {
        self.share = (self.share + dt / TURN_S).min(1.0);
        self.wind_share = (self.wind_share + dt / WIND_S).min(1.0);
        if self.share >= 1.0 {
            self.before = None;
        }
        let (d, up) = (cam.normalize(), cam.len() - R_EARTH);
        self.here = d;
        if up > 200_000.0 {
            return;
        }
        let far = d.dist(self.now.at) * R_EARTH;
        // From high up, or after a leap, nobody sees the waves change
        let seen = far < 60_000.0 && up < 6000.0;
        if self.wind_share >= 1.0 || !seen {
            let wind = wind::over_sea(d, gale);
            if (wind - self.wind).abs() > 0.8 {
                self.wind_was = self.wind;
                self.wind = wind.round();
                self.wind_share = if seen { 0.0 } else { 1.0 };
                self.tiles_was = std::mem::replace(&mut self.tiles, tiles(self.wind));
            }
        }
        if far > 20_000.0 && (self.before.is_none() || !seen) {
            let was = std::mem::replace(&mut self.now, Plane::new(d));
            self.before = seen.then_some(was);
            self.share = if seen { 0.0 } else { 1.0 };
        }
    }

    /// Wind of the waves there are now, also while they change.
    pub fn blows(&self) -> f64 {
        self.wind_was + (self.wind - self.wind_was) * self.wind_share
    }

    /// Height of the water above mean sea level at `p`, in water `depth` metres deep.
    pub fn lift(&self, p: DVec3, time: f64, depth: f64) -> f64 {
        if self.simple {
            return simple::lift(&simple::trains(self.here), p, time, depth);
        }
        let blows = self.blows();
        let grown = [shoal(0, depth, blows), shoal(1, depth, blows)];
        if grown[0] <= 0.0 {
            return 0.0;
        }
        for (now, was) in self.tiles.iter().zip(self.tiles_was.iter()) {
            now.work_out((self.wind_share < 1.0).then_some(was), self.wind_share, time);
        }
        let p = p.normalize().scale(R_EARTH);
        let now = self.now.lift(&self.tiles, p, grown);
        self.before.as_ref().map_or(now, |b| now * self.share + b.lift(&self.tiles, p, grown) * (1.0 - self.share))
    }
}

/// The sea as it was before: a few waves of fixed size.
pub mod simple {
    use crate::math::DVec3;

    /// Wave lengths in metres.
    pub const LAMBDA: [f64; 8] = [96.0, 61.0, 41.0, 27.0, 17.0, 11.0, 7.0, 4.3];
    const ANGLE: [f64; 8] = [0.0, 0.35, -0.45, 0.7, -0.2, 1.0, -0.9, 0.3];
    /// As `WAVE_AMP` in the shaders.
    const AMP: [f64; 5] = [0.44, 0.31, 0.24, 0.16, 0.095];

    /// Wave vectors and angular speeds around the place with zenith `up`. The vectors repeat every 4096 m, so that the
    /// shader can work with positions modulo that.
    pub fn trains(up: DVec3) -> [(DVec3, f64); 8] {
        let refa = if up.y.abs() < 0.92 { DVec3::Y } else { DVec3::X };
        let east = refa.cross(up).normalize();
        let north = up.cross(east);
        let q = std::f64::consts::TAU / 4096.0;
        let snap = |v: f64| (v / q).round() * q;
        std::array::from_fn(|i| {
            let (s, c) = (0.607 + ANGLE[i]).sin_cos();
            let k = east.scale(c).add(north.scale(s)).scale(std::f64::consts::TAU / LAMBDA[i]);
            (DVec3::new(snap(k.x), snap(k.y), snap(k.z)), (9.81 * std::f64::consts::TAU / LAMBDA[i]).sqrt())
        })
    }

    /// Height of the water above mean sea level at `p`, in water `depth` metres deep.
    pub fn lift(trains: &[(DVec3, f64); 8], p: DVec3, time: f64, depth: f64) -> f64 {
        let d = depth.max(0.0);
        let p = p.normalize().scale(crate::terrain::R_EARTH);
        AMP.iter()
            .enumerate()
            .map(|(i, a)| {
                let shoal = (1.0 + 0.35 * (-d / (0.10 * LAMBDA[i])).exp()).min(d * 0.30);
                a * shoal * (trains[i].0.dot(p) - time * trains[i].1).cos()
            })
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn waves_are_as_high_as_the_wind_makes_them() {
        let mut last = 0.0;
        let sea = Sea::new(DVec3::new(0.3, 0.3, 0.9).normalize().scale(R_EARTH));
        let t = std::time::Instant::now();
        for i in 0..100 {
            sea.lift(sea.now.at, f64::from(i) * 0.016, 900.0);
        }
        println!("working out the tiles: {:.2} ms", t.elapsed().as_secs_f64() * 10.0);
        for wind in [4.0, 8.0, 12.0, 16.0, 20.0, 25.0] {
            let h = height(wind);
            println!("wind {wind} m/s: waves {h:.2} m");
            // Known growth law for a wind sea, and the swell on top of it
            let law = high(wind);
            println!("  law {:.2}", law.hypot(0.7));
            assert!((h / law.hypot(0.7) - 1.0).abs() < 0.15, "{h} against {}", law.hypot(0.7));
            assert!(h > last);
            last = h;
        }
        // The tile holds what the spectrum says
        let tile = Tile::new(0, 10.0);
        let mut sum = 0.0;
        for t in 0..12 {
            tile.work_out(None, 1.0, f64::from(t) * 37.0);
            sum += tile.now.borrow().1.iter().map(|w| w[1] * w[1]).sum::<f64>() / (tile.edge * tile.edge) as f64 / 12.0;
        }
        let (h, all) = (4.0 * sum.sqrt(), height(10.0));
        println!("first tile {h:.2} of {all:.2} m");
        assert!(h > 0.75 * all && h < 1.15 * all);
        for wind in [5.0, 10.0, 15.0] {
            let s: Vec<f64> = (0..CASCADES).map(|c| steepness(c, 256, &spectrum(c, 256, wind))).collect();
            println!("wind {wind}: mean square slopes {s:.4?}, white {:.4}", whitecaps(wind));
            // Cox and Munk measured this, ripples and all
            assert!(s.iter().sum::<f64>() < 0.003 + 0.00512 * wind);
        }
        assert!((rare(0.02275) - 2.0).abs() < 0.01);
    }

    #[test]
    fn waves_run_with_the_wind_and_never_leap() {
        let d = DVec3::new(0.3, 0.3, 0.9).normalize();
        let mut sea = Sea::new(d.scale(R_EARTH + 5.0));
        let p = d.scale(R_EARTH);
        let mut was = sea.lift(p, 0.0, 500.0);
        let (mut most, mut gone) = (0.0f64, d);
        for i in 1..3000 {
            // 60 m/s through a storm that comes and goes
            gone = gone.add(sea.now.along.scale(1.0 / R_EARTH)).normalize();
            sea.step(1.0 / 60.0, gone.scale(R_EARTH + 5.0), if i > 600 { 0.8 } else { 0.0 });
            let h = sea.lift(p, f64::from(i) / 60.0, 500.0);
            most = most.max((h - was).abs());
            was = h;
        }
        assert!(most < 0.12, "{most} m in a frame");
        assert!(sea.lift(p, 5.0, 0.0) == 0.0);

        // A crest seen again a little later stands further downwind
        let tile = Tile::new(0, 12.0);
        let at = |t: f64, x: f64| { tile.work_out(None, 1.0, t); tile.way(x, 40.0)[1] };
        let line = |t: f64, off: f64| (0..200).map(|i| at(t, f64::from(i) * 2.5 + off)).collect::<Vec<_>>();
        let first = line(0.0, 0.0);
        let like = |off: f64| line(0.5, off).iter().zip(&first).map(|(a, b)| a * b).sum::<f64>();
        assert!(like(5.0) > like(-5.0));
    }
}
