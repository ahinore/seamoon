//! The wind over the Earth, one for all that it moves: the sea, clouds, grass, trees and whatever drifts in the air.

use crate::math::{smoothstep, DVec3};
use crate::noise::grad_fbm3;

/// Where it blows to, in shares of east and north. The shaders use the same (`evalWindGust`).
const TO: (f64, f64) = (0.8412, 0.5407);

/// How bad the weather is at `d`, 0..1, drifting over the globe.
pub fn storm(d: DVec3, t: f64) -> f64 {
    let k = 7.0;
    smoothstep(0.10, 0.30, grad_fbm3(d.x * k + t * 0.0011, d.y * k, d.z * k - t * 0.0008, 7717, 3, 0.0, 0.0))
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
