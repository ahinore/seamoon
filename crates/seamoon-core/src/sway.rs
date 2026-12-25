//! How trees answer the wind, worked out beforehand: a trunk, a limb and a twig are springs with a rhythm of their own.
//!
//! The strength of a turbulent wind holds slow and fast changes in known shares (Kaimal's spectrum). A damped spring
//! follows the slow ones, swings with those near its own rhythm and misses the fast ones. For three such springs the
//! table holds their motion over `PERIOD_S` seconds, after which it runs on without a seam (after Habel et al. 2009).

use std::f64::consts::TAU;

pub const SAMPLES: usize = 1024;
pub const PERIOD_S: f64 = 128.0;
/// Own rhythm (Hz) and damping of trunk, limb and twig.
pub const SPRINGS: [(f64, f64); 3] = [(0.28, 0.11), (0.85, 0.16), (2.3, 0.22)];

/// Share of the wind's changes at `f` Hz, ten metres up.
fn gusts(f: f64) -> f64 {
    let n = f * 10.0 / 8.0;
    (105.0 * n / (1.0 + 33.0 * n).powf(5.0 / 3.0)) / f
}

/// How much a spring answers to changes at `f` Hz.
pub fn answer(f: f64, (own, damping): (f64, f64)) -> f64 {
    let x = f / own;
    1.0 / ((1.0 - x * x).powi(2) + (2.0 * damping * x).powi(2)).sqrt()
}

/// One row for each spring; in every sample two ways along the wind and two across it, none depending on another.
/// The wind itself would have a mean square of 1.
pub fn table() -> Vec<f32> {
    let mut out = vec![0.0f32; SPRINGS.len() * SAMPLES * 4];
    let df = 1.0 / PERIOD_S;
    let whole: f64 = (1..SAMPLES / 2).map(|k| gusts(k as f64 * df)).sum();
    for (row, spring) in SPRINGS.iter().enumerate() {
        for ch in 0..4 {
            for k in 1..SAMPLES / 2 {
                let f = k as f64 * df;
                let a = (2.0 * gusts(f) / whole).sqrt() * answer(f, *spring);
                if a < 1e-3 {
                    continue;
                }
                let start = crate::noise::hash3a(k as i32, ch as i32, row as i32, 5501) * TAU;
                let (s, c) = (TAU * k as f64 / SAMPLES as f64).sin_cos();
                let (mut x, mut y) = (start.cos() * a, start.sin() * a);
                for i in 0..SAMPLES {
                    out[(row * SAMPLES + i) * 4 + ch] += x as f32;
                    (x, y) = (x * c - y * s, x * s + y * c);
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn springs_swing_in_their_own_rhythm() {
        let t = table();
        for (row, (own, _)) in SPRINGS.iter().enumerate() {
            let x: Vec<f64> = (0..SAMPLES).map(|i| t[(row * SAMPLES + i) * 4] as f64).collect();
            let rms = (x.iter().map(|v| v * v).sum::<f64>() / SAMPLES as f64).sqrt();
            assert!((0.7..3.0).contains(&rms), "{row}: {rms}");
            // It runs on without a seam, and never faster than its rhythm lets it
            let most = (0..SAMPLES).map(|i| (x[(i + 1) % SAMPLES] - x[i]).abs()).fold(0.0, f64::max);
            let step = PERIOD_S / SAMPLES as f64;
            assert!(most < rms * 4.0 * (TAU * own * step).min(1.5) + 0.05, "{row}: {most} against {rms}");
        }
        assert!(answer(0.28, SPRINGS[0]) > 4.0 && answer(3.0, SPRINGS[0]) < 0.02);
    }
}
