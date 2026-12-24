//! The swell, shared by the picture of the sea and everything that floats on it.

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
