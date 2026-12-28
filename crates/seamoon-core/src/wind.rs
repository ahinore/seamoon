//! The wind over the Earth, one for all that it moves: the sea, clouds, grass, trees and whatever drifts in the air.

use crate::math::{smoothstep, DVec3};
use crate::noise::grad_fbm3;

/// Where it blows to, in shares of east and north. The shaders use the same (`evalWindGust`).
const TO: (f64, f64) = (0.8412, 0.5407);

/// Turn of the weather around the globe per second.
const DRIFT: f64 = 0.000008;
/// Where great weather systems are thick enough for rain.
pub const STORM: [f64; 2] = [0.53, 0.62];

/// `pNoise3Grad` of the shaders, in the same single precision: value and slope.
fn swell(x: [f32; 3], period: f32) -> (f32, [f32; 3]) {
    let hash = |p: [f32; 3]| {
        let mut p = [p[0] * 0.1031, p[1] * 0.1030, p[2] * 0.0973].map(|v| v - v.floor());
        let k = p[0] * (p[1] + 33.33) + p[1] * (p[0] + 33.33) + p[2] * (p[2] + 33.33);
        p = p.map(|v| v + k);
        let v = (p[0] + p[1]) * p[2];
        v - v.floor()
    };
    let i = x.map(f32::floor);
    let f: [f32; 3] = std::array::from_fn(|k| x[k] - i[k]);
    let u = f.map(|f| f * f * f * (f * (f * 6.0 - 15.0) + 10.0));
    let du = f.map(|f| 30.0 * f * f * (f * (f - 2.0) + 1.0));
    let at = |a: usize, b: usize, c: usize| hash([(i[0] + a as f32).rem_euclid(period), (i[1] + b as f32).rem_euclid(period), (i[2] + c as f32).rem_euclid(period)]);
    let (a, b, c, d, e, g, h, k) = (at(0, 0, 0), at(1, 0, 0), at(0, 1, 0), at(1, 1, 0), at(0, 0, 1), at(1, 0, 1), at(0, 1, 1), at(1, 1, 1));
    let (k1, k2, k3, k4, k5, k6, k7) = (b - a, c - a, e - a, a - b - c + d, a - c - e + h, a - b - e + g, -a + b + c - d + e - g - h + k);
    let v = a + k1 * u[0] + k2 * u[1] + k3 * u[2] + k4 * u[0] * u[1] + k5 * u[1] * u[2] + k6 * u[2] * u[0] + k7 * u[0] * u[1] * u[2];
    (v, [
        du[0] * (k1 + k4 * u[1] + k6 * u[2] + k7 * u[1] * u[2]),
        du[1] * (k2 + k5 * u[2] + k4 * u[0] + k7 * u[2] * u[0]),
        du[2] * (k3 + k6 * u[0] + k5 * u[1] + k7 * u[0] * u[1]),
    ])
}

/// How thick the great weather systems are at `d`: `weatherSystems` of the shaders, which draw clouds by it.
pub fn systems(d: DVec3, t: f64) -> f64 {
    let (s, c) = (t * DRIFT).sin_cos();
    let p = [(d.x * c - d.z * s) as f32, d.y as f32, (d.x * s + d.z * c) as f32];
    let turn = |v: [f32; 3]| [-0.80 * v[1] - 0.60 * v[2], 0.80 * v[0] + 0.36 * v[1] - 0.48 * v[2], 0.60 * v[0] - 0.48 * v[1] + 0.64 * v[2]];
    let lat = p[1].abs() as f64;
    let bell = |m: f64, w: f64| (-((lat - m) / w).powi(2)).exp();
    let belt = 0.72 + 0.40 * bell(0.56, 0.24) + 0.36 * bell(0.0, 0.14) - 0.28 * bell(0.30, 0.11);
    let w: [f32; 3] = [[1.7, 3.1, 2.3], [5.3, 1.9, 7.1], [8.9, 6.2, 4.4]].map(|o: [f32; 3]| swell(std::array::from_fn(|k| p[k] * 3.8 + o[k]), 128.0).0 - 0.5);
    let q = turn(std::array::from_fn(|k| p[k] + w[k] * 0.26));
    let (n1, g) = swell(q.map(|v| v * 6.5), 128.0);
    let q = turn(std::array::from_fn(|k| q[k] + g[k] * 0.020));
    let (n2, g) = swell([q[0] * 15.0 + 3.2, q[1] * 15.0 + 7.8, q[2] * 15.0 + 1.4], 256.0);
    let q = turn(std::array::from_fn(|k| q[k] + g[k] * 0.010));
    let (n3, _) = swell([q[0] * 34.0 + 9.1, q[1] * 34.0 + 2.5, q[2] * 34.0 + 6.3], 512.0);
    let (n4, _) = swell(turn(q).map(|v| v * 82.0), 1024.0);
    (n1 as f64 * 0.42 + n2 as f64 * 0.26 + n3 as f64 * 0.16 + n4 as f64 * 0.10 + 0.03) * belt
}

/// How bad the weather is at `d`, 0..1: rain falls from the thickest clouds, the same that are seen from space.
pub fn storm(d: DVec3, t: f64) -> f64 {
    smoothstep(STORM[0], STORM[1], systems(d, t))
}

/// Downwind and to its right, level, at the place `d`.
pub fn axes(d: DVec3) -> (DVec3, DVec3) {
    let refa = if d.y.abs() < 0.92 { DVec3::Y } else { DVec3::X };
    let east = refa.cross(d).normalize();
    let north = d.cross(east);
    let along = east.scale(TO.0).add(north.scale(TO.1)).normalize();
    (along, along.cross(d).normalize())
}

/// Speed in m/s ten metres up, for weather as bad as `gale`: calm at the equator, trade winds, the roaring forties.
pub fn speed(d: DVec3, gale: f64) -> f64 {
    let lat = d.y.clamp(-1.0, 1.0).asin().to_degrees().abs();
    const BELTS: [(f64, f64); 6] = [(0.0, 4.5), (15.0, 7.5), (30.0, 6.0), (50.0, 10.5), (70.0, 8.0), (90.0, 6.0)];
    let i = BELTS.iter().rposition(|b| b.0 <= lat).unwrap_or(0).min(BELTS.len() - 2);
    let (a, b) = (BELTS[i], BELTS[i + 1]);
    let belt = a.1 + (b.1 - a.1) * smoothstep(a.0, b.0, lat);
    let k = 11.0;
    (belt + 5.0 * grad_fbm3(d.x * k, d.y * k, d.z * k, 4409, 3, 0.0, 0.0) + 8.0 * gale).clamp(3.0, 18.0)
}

/// The same over the open sea, where nothing holds a storm up: up to a full gale.
pub fn over_sea(d: DVec3, gale: f64) -> f64 {
    (speed(d, 0.0) + (8.0 + 11.0 * gale) * gale).min(26.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn storms_are_some_and_the_shaders_agree_on_where() {
        let n = 20_000;
        let bad = (0..n)
            .map(|i| {
                let y = 1.0 - 2.0 * (i as f64 + 0.5) / n as f64;
                let a = i as f64 * 2.399963;
                storm(DVec3::new((1.0 - y * y).sqrt() * a.cos(), y, (1.0 - y * y).sqrt() * a.sin()), 0.0)
            })
            .sum::<f64>()
            / n as f64;
        assert!((0.10..0.26).contains(&bad), "{bad:.3} of the globe lies under storms");
        let glsl = include_str!("../../seamoon-web/src/shaders.rs");
        assert!(glsl.contains(&format!("smoothstep({:?}, {:?}, systems)", STORM[0], STORM[1])));
        assert!(glsl.contains("CLOUD_DRIFT = 0.000008") && DRIFT == 0.000008);
    }
}
