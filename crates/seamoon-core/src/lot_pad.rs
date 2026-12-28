//! The paved plane of a car park: one gentle slope that lies above the ground all over, so that no hillside comes
//! through it. The drawing, the wheels and feet, and the parked cars all take it from here.

/// Greatest rise along and across it.
const ALONG: f64 = 0.075;
const ACROSS: f64 = 0.045;
const CLEAR_M: f64 = 0.10;

#[derive(Clone, Copy, Debug, Default)]
pub struct LotPad {
    pub x: f64,
    pub z: f64,
    /// Towards the street.
    pub fx: f64,
    pub fz: f64,
    pub half_w: f64,
    pub half_d: f64,
    /// Height in the middle, rise per metre towards the street and to the right (`fz, -fx`).
    pub h: f64,
    pub along: f64,
    pub across: f64,
}

impl LotPad {
    /// `ground` is the height of the soil, `street` that of the road in front.
    pub fn fit(x: f64, z: f64, (fx, fz): (f64, f64), half_w: f64, half_d: f64, street: f64, ground: impl Fn(f64, f64) -> f64) -> LotPad {
        let mut pad = LotPad { x, z, fx, fz, half_w, half_d, ..Default::default() };
        let (nr, nf) = ((half_w / 1.1).ceil().max(3.0) as i32, 4);
        let mut soil = Vec::with_capacity(((2 * nr + 1) * (2 * nf + 1)) as usize);
        for i in -nr..=nr {
            for j in -nf..=nf {
                // A little beyond the edge, where the walls stand
                let (r, f) = (i as f64 / nr as f64 * (half_w + 0.15), j as f64 / nf as f64 * (half_d + 0.15));
                let (px, pz) = pad.at(r, f);
                soil.push((r, f, ground(px, pz)));
            }
        }
        let mean = |pick: &dyn Fn(&(f64, f64, f64)) -> bool| {
            let (n, s) = soil.iter().filter(|q| pick(q)).fold((0.0, 0.0), |a, q| (a.0 + 1.0, a.1 + q.2));
            s / f64::max(n, 1.0)
        };
        let back = mean(&|q| q.1 < -half_d * 0.4) + CLEAR_M;
        let front = mean(&|q| q.1 > half_d * 0.4) * 0.4 + (street + 0.018) * 0.6;
        pad.along = ((front - back) / (1.6 * half_d)).clamp(-ALONG, ALONG);
        pad.across = ((mean(&|q| q.0 > half_w * 0.4) - mean(&|q| q.0 < -half_w * 0.4)) / (1.4 * half_w)).clamp(-ACROSS, ACROSS);
        pad.h = soil.iter().map(|q| q.2 + CLEAR_M - pad.along * q.1 - pad.across * q.0).fold(f64::MIN, f64::max);
        pad
    }

    /// The point `r` metres to the right and `f` towards the street.
    pub fn at(&self, r: f64, f: f64) -> (f64, f64) {
        (self.x + self.fz * r + self.fx * f, self.z - self.fx * r + self.fz * f)
    }

    pub fn height(&self, r: f64, f: f64) -> f64 { self.h + self.along * f + self.across * r }

    /// Height of the paving under a point, if it lies on it.
    pub fn under(&self, x: f64, z: f64) -> Option<f64> {
        let (dx, dz) = (x - self.x, z - self.z);
        let (r, f) = (dx * self.fz - dz * self.fx, dx * self.fx + dz * self.fz);
        (r.abs() <= self.half_w + 0.05 && f.abs() <= self.half_d + 0.05).then(|| self.height(r, f))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn car_parks_lie_above_the_hillside() {
        for k in 0..40 {
            let a = k as f64 * 0.7;
            let hill = |x: f64, z: f64| 0.16 * (x * a.cos() + z * a.sin()) + 0.4 * (x * 0.31 + a).sin();
            let dir = ((a * 1.7).sin(), (a * 1.7).cos());
            let p = LotPad::fit(3.0, -7.0, dir, 8.0, 4.2, 0.5, hill);
            let mut least = f64::MAX;
            for i in -20..=20 {
                for j in -20..=20 {
                    let (x, z) = p.at(i as f64 * 0.4, j as f64 * 0.21);
                    least = least.min(p.under(x, z).expect("on it") - hill(x, z));
                }
            }
            assert!(least > 0.05 && least < 0.2, "{least}");
            assert!(p.along.abs() <= ALONG && p.across.abs() <= ACROSS);
            assert!(p.under(3.0 + dir.0 * 4.4, -7.0 + dir.1 * 4.4).is_none());
        }
    }
}
