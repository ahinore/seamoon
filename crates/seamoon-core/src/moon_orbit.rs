//! Real-scale deterministic lunar orbit (384.4 Mm, 27.32-day period, 5.14 deg inclination).

use crate::math::DVec3;

pub const MOON_ORBIT_R: f64 = 384.4e6;
pub const MOON_PERIOD_S: f64 = 27.32 * 24.0 * 3600.0;
pub const INCLINATION: f64 = 5.14 * (std::f64::consts::PI / 180.0);
pub const ANG_RATE: f64 = (std::f64::consts::PI * 2.0) / MOON_PERIOD_S;
pub const MOON_PHASE0: f64 = std::f64::consts::PI;

#[inline]
pub fn moon_position_at_angle(a: f64) -> DVec3 {
    let (sa, ca) = a.sin_cos();
    let (si, ci) = INCLINATION.sin_cos();
    DVec3::new(MOON_ORBIT_R * ca, MOON_ORBIT_R * sa * si, MOON_ORBIT_R * sa * ci)
}

#[inline]
pub fn moon_position(t_sim_sec: f64) -> DVec3 {
    moon_position_at_angle(MOON_PHASE0 + t_sim_sec * ANG_RATE)
}
