//! Farming, stock and fishery: fields, farmyards, pastures and fishing harbours, and where people work in them.
//!
//! Every place is a square plot of the town plan. Local coordinates are `(r, f)`: metres to the right of and
//! along the plot's front. The front of a harbour faces inland, its quay lies at the back.

use crate::landmarks::LmBuilder;
use crate::math::DVec3;
use crate::noise::hash3a;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Rural {
    /// Rice in standing water: warm, wet, level ground.
    Paddy,
    Wheat,
    Vegetables,
    /// Fruit trees: slopes and drier land.
    Orchard,
    Farmyard,
    Ranch,
    Harbour,
}

impl Rural {
    /// Edge length of the plot.
    pub fn width(self) -> f64 {
        match self {
            Rural::Farmyard => 30.0,
            Rural::Ranch | Rural::Harbour => 44.0,
            _ => 32.0,
        }
    }

    /// `(homes, jobs)`
    pub fn people(self) -> (u32, u32) {
        match self {
            Rural::Farmyard => (4, 9),
            Rural::Ranch => (3, 9),
            Rural::Harbour => (0, 30),
            _ => (0, 4),
        }
    }

    /// How many work here, and from what hour.
    pub fn crew(self, r: f64) -> (usize, f64) {
        match self {
            Rural::Harbour => (9, 5.6),
            Rural::Farmyard | Rural::Ranch => (3 + (r * 3.0) as usize, 6.2),
            _ => ((r * 3.0) as usize, 6.8),
        }
    }

    pub fn is_field(self) -> bool {
        matches!(self, Rural::Paddy | Rural::Wheat | Rural::Vegetables | Rural::Orchard)
    }

    /// What grows best: `lat` in degrees, `moist` around 0.
    pub fn crop(lat: f64, moist: f64, slope: f64, r: f64) -> Rural {
        let warm = lat.abs() < 43.0;
        if slope > 0.062 || moist < -0.25 {
            if r < 0.7 { Rural::Orchard } else { Rural::Wheat }
        } else if warm && moist > -0.03 && slope < 0.045 {
            if r < 0.72 { Rural::Paddy } else { Rural::Vegetables }
        } else if r < 0.58 {
            Rural::Wheat
        } else {
            Rural::Vegetables
        }
    }

    /// Colour on the town map and on the ground seen from afar.
    pub fn map_colour(self, r: f64) -> [u8; 3] {
        let s = (r * 18.0) as u8;
        match self {
            Rural::Paddy => [82 + s, 124 + s, 76],
            Rural::Wheat => [176 + s, 150 + s, 76],
            Rural::Vegetables => [96 + s, 132 + s, 58],
            Rural::Orchard => [102 + s, 118 + s, 62],
            Rural::Farmyard => [148, 126, 96],
            Rural::Ranch => [112 + s, 146, 70],
            Rural::Harbour => [150, 152, 154],
        }
    }

    /// Way point `n` of somebody working here.
    pub fn work_point(self, who: u32, n: i32) -> (f64, f64) {
        let h = |k: i32| hash3a(who as i32, n, k, 811) * 2.0 - 1.0;
        match self {
            // Up and down a row, then on to another
            Rural::Paddy | Rural::Wheat | Rural::Vegetables | Rural::Orchard => {
                let row = (hash3a(who as i32, n.div_euclid(4), 5, 812) * 14.0).floor() * 2.0 - 13.0;
                (row, if n & 1 == 0 { 6.0 + 7.0 * h(1) } else { -6.0 + 7.0 * h(1) })
            }
            Rural::Farmyard => (1.0 + 3.4 * h(1), 4.0 + 8.0 * h(2)),
            Rural::Ranch => (17.0 * h(1), 5.0 + 11.0 * h(2)),
            Rural::Harbour => (17.0 * h(1), -8.0 + 3.0 * h(2)),
        }
    }
}

/// Where the shed or barn stands: `(r, f, half width, half depth, height)`, solid.
pub fn buildings(kind: Rural) -> &'static [(f64, f64, f64, f64, f64)] {
    match kind {
        Rural::Farmyard => &[(-8.8, -3.5, 5.0, 8.0, 7.5), (9.2, 7.0, 4.6, 4.2, 6.5), (9.6, -8.0, 4.2, 5.6, 3.0)],
        Rural::Ranch => &[(-6.0, -15.5, 12.0, 5.0, 7.0), (13.0, -15.0, 2.2, 2.2, 9.5)],
        Rural::Harbour => &[(-7.0, 9.0, 12.5, 5.0, 6.8), (14.0, 9.5, 3.4, 3.4, 9.0)],
        _ => &[],
    }
}

/// Builds one plot. `ground` gives the terrain height at `(r, f)` relative to the origin of `b`, whose `right` and
/// `fwd` are the plot's; `rough` drops detail for phones.
pub(crate) fn emit(b: &mut LmBuilder<'_>, kind: Rural, seed: i32, ground: &dyn Fn(f64, f64) -> f64, rough: bool) {
    let fine = !rough && !crate::room_shapes::is_plain();
    let hw = kind.width() * 0.5 - if kind.is_field() { 0.8 } else { 0.3 };
    let rnd = |k: i32| hash3a(seed, k, 31, 977) as f32;
    let tone = |c: [f32; 3], v: f32| [c[0] * v, c[1] * v, c[2] * v];
    let soil = match kind {
        Rural::Paddy => [0.17, 0.24, 0.22],
        Rural::Wheat => [0.52, 0.41, 0.20],
        Rural::Vegetables => [0.30, 0.21, 0.13],
        Rural::Orchard => [0.28, 0.33, 0.14],
        Rural::Farmyard => [0.45, 0.37, 0.27],
        Rural::Ranch => [0.27, 0.38, 0.14],
        Rural::Harbour => [0.52, 0.53, 0.54],
    };
    let mark = match kind {
        _ if !fine => 0.0,
        Rural::Harbour => crate::shore::paving(b, false),
        Rural::Farmyard | Rural::Wheat | Rural::Vegetables => crate::shore::EARTH,
        _ => 0.0,
    };
    sheet(b, hw, hw, tone(soil, 0.92 + 0.16 * rnd(0)), 0.15, ground, 4, mark);
    match kind {
        Rural::Paddy | Rural::Wheat | Rural::Vegetables => {
            let (step, half, tall, col) = match kind {
                Rural::Paddy => (2.0, 0.42, 0.55, [0.30, 0.52, 0.16]),
                Rural::Wheat => (1.6, 0.76, 0.85, [0.78, 0.62, 0.26]),
                _ => (2.0, 0.62, 0.42, [[0.24, 0.46, 0.15], [0.36, 0.52, 0.18], [0.40, 0.26, 0.42]][(rnd(1) * 2.99) as usize]),
            };
            let step = if rough { step * 2.0 } else { step };
            let n = ((hw - 1.2) * 2.0 / step) as i32;
            for i in 0..=n {
                let r = -(hw - 1.2) + i as f64 * step;
                let v = 0.86 + 0.28 * hash3a(seed, i, 7, 978) as f32;
                if fine {
                    crate::farm::row(b, r, half, tall * (0.85 + 0.3 * rnd(2) as f64), hw - 1.0, tone(col, v), ground, kind != Rural::Vegetables, seed);
                    continue;
                }
                ridge(b, r, half, tall * (0.85 + 0.3 * rnd(2) as f64), hw - 1.0, tone(col, v), ground, if rough { 2 } else { 4 });
            }
            if kind == Rural::Paddy {
                // Banks that hold the water
                for (r, f, a, c) in [(-hw, 0.0, 0.35, hw), (hw, 0.0, 0.35, hw), (0.0, -hw, hw, 0.35), (0.0, hw, hw, 0.35)] {
                    if fine {
                        let e = if c > a { (0.0, hw) } else { (hw, 0.0) };
                        crate::farm::dyke(b, (r - e.0, f - e.1), (r + e.0, f + e.1), ground);
                        continue;
                    }
                    bank(b, r, f, a, c, ground);
                }
            }
            if kind == Rural::Vegetables && rnd(3) > 0.45 {
                // Greenhouses along one side
                for k in 0..if rough { 1 } else { 2 } {
                    tunnel(b, -11.0 + 7.0 * k as f64, 0.0, 2.7, 12.0, ground);
                }
            }
        }
        Rural::Orchard => {}
        Rural::Farmyard => {
            let red = [[0.50, 0.12, 0.10], [0.42, 0.28, 0.17], [0.20, 0.30, 0.24]][(rnd(1) * 2.99) as usize];
            barn(b, buildings(kind)[0], red, [0.30, 0.31, 0.33], true, ground);
            barn(b, buildings(kind)[1], [0.80, 0.76, 0.68], [0.32, 0.19, 0.15], false, ground);
            tunnel(b, 9.6, -8.0, 3.4, 5.6, ground);
            if fine {
                crate::farm::silo(b, -1.0, -11.0, 9.5, [0.62, 0.63, 0.63], ground);
            } else {
                let y = ground(-1.0, -11.0);
                b.add_frustum(-1.0, -11.0, y - 1.0, y + 9.5, 2.0, 2.0, 10, [0.72, 0.74, 0.76], 0.0, false);
                b.add_frustum(-1.0, -11.0, y + 9.5, y + 10.8, 2.0, 0.5, 10, [0.58, 0.60, 0.63], 0.0, true);
            }
            tractor(b, 1.5, 9.5, ground);
            for k in 0..4 {
                bale(b, -11.5 + 1.7 * k as f64, 9.0, ground);
            }
        }
        Rural::Ranch => {
            barn(b, buildings(kind)[0], [0.55, 0.16, 0.12], [0.62, 0.64, 0.66], true, ground);
            if fine {
                crate::farm::silo(b, 13.0, -15.0, 8.5, [0.16, 0.25, 0.36], ground);
            } else {
                let y = ground(13.0, -15.0);
                b.add_frustum(13.0, -15.0, y - 1.0, y + 8.5, 2.0, 2.0, 10, [0.30, 0.42, 0.56], 0.0, false);
                b.add_frustum(13.0, -15.0, y + 8.5, y + 9.8, 2.0, 0.4, 10, [0.24, 0.34, 0.46], 0.0, true);
            }
            // White fence round the pasture, open at the gate
            let e = hw - 0.4;
            let posts = if rough { 6 } else { 11 };
            for (a, c) in [((-e, e), (-2.6, e)), ((2.6, e), (e, e)), ((e, e), (e, -9.0)), ((-e, e), (-e, -9.0)), ((-e, -9.0), (e, -9.0))] {
                let n = (((c.0 - a.0) as f64).hypot(c.1 - a.1) / (2.0 * e) * posts as f64).ceil().max(1.0) as i32;
                let at = |i: i32| {
                    let t = i as f64 / n as f64;
                    let (r, f) = (a.0 + (c.0 - a.0) * t, a.1 + (c.1 - a.1) * t);
                    [r, ground(r, f), f]
                };
                for i in 0..=n {
                    let p = at(i);
                    b.add_box(p[0] - 0.07, p[0] + 0.07, p[1] - 0.4, p[1] + 1.3, p[2] - 0.07, p[2] + 0.07, [0.80, 0.79, 0.74], 0.0);
                    if i < n {
                        let q = at(i + 1);
                        for h in [0.6, 1.1] {
                            b.add_ribbon([p[0], p[1] + h, p[2]], [q[0], q[1] + h, q[2]], 0.07, [0.84, 0.83, 0.78]);
                        }
                    }
                }
            }
            for k in 0..3 {
                bale(b, 5.0 + 1.8 * k as f64, -11.2, ground);
            }
            let y = ground(-12.0, 2.0);
            b.add_box(-13.6, -10.4, y - 0.3, y + 0.6, 1.5, 2.5, [0.36, 0.38, 0.40], 0.0);
        }
        Rural::Harbour => {
            if fine {
                crate::farm::harbour(b, buildings(kind)[0], hw, ground(0.0, f64::NEG_INFINITY), ground);
                for k in 0..12 {
                    let (r, f) = (-18.0 + 2.1 * k as f64 + rnd(k + 20) as f64, -17.0 + 2.5 * rnd(k + 40) as f64);
                    crate::farm::crates(b, r, f, ground(r, f) + 0.15, 1 + k % 3, [[0.12, 0.40, 0.66], [0.84, 0.46, 0.12], [0.86, 0.86, 0.84]][k as usize % 3]);
                }
                for k in 0..2 {
                    let r = 6.0 + 6.5 * k as f64;
                    crate::farm::net(b, r, (ground(r, 0.0), ground(r + 5.0, 0.0)));
                }
                return;
            }
            barn(b, buildings(kind)[0], [0.78, 0.80, 0.80], [0.12, 0.32, 0.52], false, ground);
            let y = ground(14.0, 9.5);
            // Ice house
            b.add_box(10.6, 17.4, y - 2.0, y + 8.0, 6.1, 12.9, [0.70, 0.76, 0.80], 0.0);
            b.add_box(10.4, 17.6, y + 8.0, y + 8.4, 5.9, 13.1, [0.16, 0.36, 0.56], 0.0);
            b.add_box(12.0, 16.0, y + 4.6, y + 6.0, 5.98, 6.1, [0.86, 0.96, 1.0], 1.0);
            // The sea is `sea` metres below the origin
            let sea = ground(0.0, f64::NEG_INFINITY);
            let q = -hw;
            b.add_box(-hw, hw, sea - 4.0, sea + 1.25, q - 2.4, q + 1.5, [0.46, 0.47, 0.48], 0.0);
            b.add_box(-2.0, 2.0, sea + 0.85, sea + 1.25, q - 36.0, q - 2.4, [0.40, 0.33, 0.25], 0.0);
            for k in 0..7 {
                let f = q - 5.0 - 5.0 * k as f64;
                for r in [-1.8, 1.8] {
                    b.add_box(r - 0.16, r + 0.16, sea - 4.0, sea + 1.7, f - 0.16, f + 0.16, [0.30, 0.25, 0.20], 0.0);
                }
            }
            for k in 0..3 {
                b.push_light(0.0, sea + 5.0, q - 8.0 - 12.0 * k as f64, 1.0);
                b.add_box(-0.07, 0.07, sea + 1.2, sea + 5.0, q - 8.07 - 12.0 * k as f64, q - 7.93 - 12.0 * k as f64, [0.35, 0.37, 0.40], 0.0);
                b.add_box(-0.3, 0.3, sea + 4.9, sea + 5.1, q - 8.3 - 12.0 * k as f64, q - 7.7 - 12.0 * k as f64, [1.0, 0.86, 0.60], 1.0);
            }
            // Fish boxes and nets drying on racks
            let n = if rough { 4 } else { 12 };
            for k in 0..n {
                let (r, f) = (-18.0 + 2.1 * k as f64 + rnd(k + 20) as f64, -17.0 + 2.5 * rnd(k + 40) as f64);
                let y = ground(r, f);
                let c = [[0.12, 0.40, 0.66], [0.84, 0.46, 0.12], [0.86, 0.86, 0.84]][k as usize % 3];
                b.add_box(r - 0.6, r + 0.6, y, y + 0.45 * (1 + k % 3) as f64, f - 0.4, f + 0.4, c, 0.0);
            }
            for k in 0..2 {
                let r = 6.0 + 6.5 * k as f64;
                let (y0, y1) = (ground(r, 0.0), ground(r + 5.0, 0.0));
                for (x, y) in [(r, y0), (r + 5.0, y1)] {
                    b.add_box(x - 0.07, x + 0.07, y - 0.3, y + 2.5, -0.07, 0.07, [0.42, 0.34, 0.26], 0.0);
                }
                b.add_ribbon([r, y0 + 1.5, 0.0], [r + 5.0, y1 + 1.5, 0.0], 0.8, [0.14, 0.36, 0.32]);
            }
        }
    }
}

/// Ground cover that follows the terrain.
#[allow(clippy::too_many_arguments)]
fn sheet(b: &mut LmBuilder<'_>, hr: f64, hf: f64, col: [f32; 3], lift: f64, ground: &dyn Fn(f64, f64) -> f64, n: i32, mark: f32) {
    let at = |i: i32, j: i32| {
        let (r, f) = (hr * (2.0 * i as f64 / n as f64 - 1.0), hf * (2.0 * j as f64 / n as f64 - 1.0));
        (r, ground(r, f) + lift, f)
    };
    for j in 0..n {
        for i in 0..n {
            let q = [at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)].map(|p| b.pt(p.0, p.1, p.2));
            let nrm = up_normal(b, q[0], q[1], q[3]);
            b.push_quad(q[0], q[1], q[2], q[3], nrm, col, mark);
        }
    }
}

fn up_normal(b: &LmBuilder<'_>, o: DVec3, a: DVec3, c: DVec3) -> DVec3 {
    let n = a.sub(o).cross(c.sub(o)).normalize();
    if n.dot(b.up) < 0.0 { n.scale(-1.0) } else { n }
}

/// A row of plants along `f`.
#[allow(clippy::too_many_arguments)]
fn ridge(b: &mut LmBuilder<'_>, r: f64, half: f64, tall: f64, hf: f64, col: [f32; 3], ground: &dyn Fn(f64, f64) -> f64, n: i32) {
    let (left, right) = (b.right.scale(-0.75).add(b.up.scale(0.66)), b.right.scale(0.75).add(b.up.scale(0.66)));
    for j in 0..n {
        let (f0, f1) = (hf * (2.0 * j as f64 / n as f64 - 1.0), hf * (2.0 * (j + 1) as f64 / n as f64 - 1.0));
        let (y0, y1) = (ground(r, f0) + 0.12, ground(r, f1) + 0.12);
        let (t0, t1) = (b.pt(r, y0 + tall, f0), b.pt(r, y1 + tall, f1));
        for (s, nrm) in [(-1.0, left), (1.0, right)] {
            let (g0, g1) = (b.pt(r + half * s, y0, f0), b.pt(r + half * s, y1, f1));
            b.push_quad(g0, g1, t1, t0, nrm, col, 0.0);
        }
    }
}

fn bank(b: &mut LmBuilder<'_>, r: f64, f: f64, hr: f64, hf: f64, ground: &dyn Fn(f64, f64) -> f64) {
    let n = 4;
    for k in 0..n {
        let t = (2.0 * k as f64 + 1.0) / n as f64 - 1.0;
        let (cr, cf, ar, af) = if hf > hr { (r, f + hf * t, hr, hf / n as f64) } else { (r + hr * t, f, hr / n as f64, hf) };
        let y = ground(cr, cf);
        b.add_box(cr - ar, cr + ar, y - 0.6, y + 0.42, cf - af, cf + af, [0.30, 0.35, 0.16], 0.0);
    }
}

/// Gabled building with its ridge along the longer side.
fn barn(b: &mut LmBuilder<'_>, (r, f, hr, hf, h): (f64, f64, f64, f64, f64), wall: [f32; 3], roof: [f32; 3], doors: bool, ground: &dyn Fn(f64, f64) -> f64) {
    if !crate::room_shapes::is_plain() {
        return crate::farm::barn(b, (r, f, hr, hf, h), wall, roof, doors, ground);
    }
    let ys = [(-hr, -hf), (hr, -hf), (-hr, hf), (hr, hf)].map(|c| ground(r + c.0, f + c.1));
    let (lo, hi) = (ys.iter().copied().fold(f64::MAX, f64::min), ys.iter().copied().fold(f64::MIN, f64::max));
    let eave = hi + h * 0.62;
    let top = hi + h;
    b.add_box(r - hr, r + hr, lo - 0.6, eave, f - hf, f + hf, wall, 0.0);
    let along_r = hr > hf;
    let over = 0.5;
    let p = |b: &LmBuilder<'_>, a: f64, c: f64, y: f64| if along_r { b.pt(r + a, y, f + c) } else { b.pt(r + c, y, f + a) };
    let (ha, hc) = if along_r { (hr, hf) } else { (hf, hr) };
    let out = if along_r { b.fwd } else { b.right };
    let end = if along_r { b.right } else { b.fwd };
    let drop = over * (top - eave) / hc;
    for s in [-1.0, 1.0] {
        let q = [p(b, -ha - over, s * (hc + over), eave - drop), p(b, ha + over, s * (hc + over), eave - drop), p(b, ha + over, 0.0, top), p(b, -ha - over, 0.0, top)];
        let n = out.scale(s * (top - eave)).add(b.up.scale(hc)).normalize();
        b.push_quad(q[0], q[1], q[2], q[3], n, roof, 0.0);
        b.push_quad(q[0], q[1], q[2], q[3], n.scale(-1.0), [roof[0] * 0.5, roof[1] * 0.5, roof[2] * 0.5], 0.0);
        // Gable
        let g = [p(b, s * ha, -hc, eave), p(b, s * ha, hc, eave), p(b, s * ha, 0.0, top)];
        b.push_quad(g[0], g[1], g[2], g[2], end.scale(s), wall, 0.0);
    }
    // Front faces +f
    let face = f + hf;
    if doors {
        b.add_box(r - 1.8, r + 1.8, hi, hi + 3.2, face, face + 0.08, [0.85, 0.84, 0.80], 0.0);
        b.add_box(r - 1.55, r + 1.55, hi, hi + 2.95, face + 0.08, face + 0.12, [wall[0] * 0.7, wall[1] * 0.7, wall[2] * 0.7], 0.0);
    } else {
        b.add_box(r - 0.6, r + 0.6, hi, hi + 2.2, face, face + 0.08, [0.26, 0.18, 0.12], 0.0);
        let n = (hr / 2.2) as i32;
        for k in -n..=n {
            if k != 0 {
                let x = r + k as f64 * 2.0;
                b.add_box(x - 0.55, x + 0.55, hi + 1.1, hi + 2.3, face, face + 0.06, [1.0, 0.86, 0.56], 1.0);
            }
        }
    }
    b.push_light(r, hi + 3.6, face + 1.0, 1.0);
}

/// Polytunnel along `f`.
fn tunnel(b: &mut LmBuilder<'_>, r: f64, f: f64, hw: f64, hl: f64, ground: &dyn Fn(f64, f64) -> f64) {
    if !crate::room_shapes::is_plain() {
        return crate::farm::tunnel(b, r, f, hw, hl, ground);
    }
    let y = [-hl, 0.0, hl].iter().map(|d| ground(r, f + d)).fold(f64::MIN, f64::max) - 0.1;
    let film = [0.80, 0.86, 0.86];
    let n = 6;
    let at = |i: i32| {
        let a = std::f64::consts::PI * i as f64 / n as f64;
        (r - hw * a.cos(), y + hw * 0.95 * a.sin(), a)
    };
    for i in 0..n {
        let (p, q) = (at(i), at(i + 1));
        let a = (p.2 + q.2) * 0.5;
        let nrm = b.right.scale(-a.cos()).add(b.up.scale(a.sin()));
        let c = [b.pt(p.0, p.1, f - hl), b.pt(q.0, q.1, f - hl), b.pt(q.0, q.1, f + hl), b.pt(p.0, p.1, f + hl)];
        b.push_quad(c[0], c[1], c[2], c[3], nrm, film, 0.0);
        for s in [-1.0, 1.0] {
            let (m, z) = (b.pt(r, y, f + hl * s), f + hl * s);
            let (u, v) = (b.pt(p.0, p.1, z), b.pt(q.0, q.1, z));
            let nrm = b.fwd.scale(s);
            b.push_quad(m, u, v, m, nrm, [0.68, 0.76, 0.76], 0.0);
        }
    }
}

fn bale(b: &mut LmBuilder<'_>, r: f64, f: f64, ground: &dyn Fn(f64, f64) -> f64) {
    if !crate::room_shapes::is_plain() {
        return crate::farm::bale(b, r, f, ground);
    }
    let y = ground(r, f);
    b.add_frustum(r, f, y - 0.1, y + 1.25, 0.75, 0.75, 8, [0.72, 0.58, 0.28], 0.0, true);
}

fn tractor(b: &mut LmBuilder<'_>, r: f64, f: f64, ground: &dyn Fn(f64, f64) -> f64) {
    if !crate::room_shapes::is_plain() {
        return crate::farm::tractor(b, r, f, ground);
    }
    let y = ground(r, f) + 0.15;
    let paint = [0.16, 0.44, 0.18];
    b.add_box(r - 0.45, r + 0.45, y + 0.7, y + 1.5, f - 0.2, f + 2.0, paint, 0.0);
    b.add_box(r - 0.7, r + 0.7, y + 0.8, y + 1.3, f - 1.6, f - 0.2, paint, 0.0);
    b.add_box(r - 0.65, r + 0.65, y + 1.3, y + 2.5, f - 1.3, f - 0.2, [0.20, 0.26, 0.30], 0.0);
    b.add_box(r - 0.75, r + 0.75, y + 2.5, y + 2.62, f - 1.4, f - 0.1, paint, 0.0);
    for s in [-1.0, 1.0] {
        b.add_box(r + s * 0.95 - 0.2, r + s * 0.95 + 0.2, y, y + 1.6, f - 1.7, f - 0.1, [0.06, 0.06, 0.07], 0.0);
        b.add_box(r + s * 0.7 - 0.14, r + s * 0.7 + 0.14, y, y + 0.9, f + 1.1, f + 2.0, [0.06, 0.06, 0.07], 0.0);
    }
}

/// Black and white cow, 1.45 m at the shoulder.
pub fn build_cow() -> (Vec<f32>, Vec<u16>) {
    let mut b = crate::living_city::VoxelActorBuilder::new();
    let (white, black, pink) = ([0.88, 0.87, 0.84], [0.07, 0.065, 0.065], [0.78, 0.55, 0.52]);
    b.add_box(-0.34, 0.34, 0.72, 1.42, -0.95, 0.80, white, 0.0);
    b.add_box(-0.36, 0.36, 0.95, 1.44, -0.55, 0.05, black, 0.0);
    b.add_box(-0.36, 0.10, 0.85, 1.44, 0.35, 0.70, black, 0.0);
    b.add_box(-0.20, 0.20, 1.05, 1.52, 0.78, 1.10, white, 0.0);
    b.add_box(-0.16, 0.16, 1.02, 1.48, 1.05, 1.55, black, 0.0);
    b.add_box(-0.13, 0.13, 1.00, 1.20, 1.52, 1.66, pink, 0.0);
    for x in [-0.27f32, 0.27] {
        b.add_box(x - 0.09, x + 0.09, 1.38, 1.46, 1.06, 1.18, black, 0.0);
        for (z, c) in [(-0.80f32, white), (0.62, white)] {
            b.add_box(x - 0.08, x + 0.08, 0.10, 0.78, z - 0.09, z + 0.09, c, 0.0);
            b.add_box(x - 0.085, x + 0.085, 0.0, 0.11, z - 0.095, z + 0.095, black, 0.0);
        }
    }
    b.add_box(-0.14, 0.14, 0.58, 0.74, -0.70, -0.30, pink, 0.0);
    b.add_box(-0.03, 0.03, 0.62, 1.38, -1.02, -0.95, black, 0.0);
    b.finish()
}

/// Small fishing boat, 9 m, with squid lamps; the water line is at `y = 0`.
pub fn build_fishing_boat() -> (Vec<f32>, Vec<u16>) {
    let mut b = crate::living_city::VoxelActorBuilder::new();
    let (hull, trim) = ([0.88, 0.90, 0.90], [0.10, 0.34, 0.58]);
    b.add_box(-1.25, 1.25, -0.5, 0.75, -4.2, 2.4, hull, 0.0);
    b.add_box(-0.95, 0.95, -0.3, 0.90, 2.4, 3.6, hull, 0.0);
    b.add_box(-0.50, 0.50, 0.0, 1.10, 3.6, 4.6, hull, 0.0);
    b.add_box(-1.30, 1.30, 0.62, 0.80, -4.25, 2.45, trim, 0.0);
    b.add_box(-1.05, 1.05, 0.40, 0.66, -3.9, 2.2, [0.36, 0.28, 0.20], 0.0);
    b.add_box(-0.80, 0.80, 0.66, 2.55, -1.5, 0.7, [0.93, 0.93, 0.91], 0.0);
    b.add_box(-0.72, 0.72, 1.65, 2.30, 0.70, 0.74, [0.10, 0.16, 0.20], 0.0);
    b.add_box(-0.95, 0.95, 2.55, 2.68, -1.7, 0.9, trim, 0.0);
    b.add_box(-0.06, 0.06, 2.6, 4.8, -0.5, -0.38, [0.55, 0.57, 0.60], 0.0);
    b.add_box(-0.04, 0.04, 3.30, 3.38, -3.8, 3.4, [0.55, 0.57, 0.60], 0.0);
    for k in 0..5 {
        let z = -3.4 + 1.6 * k as f32;
        b.add_box(-0.12, 0.12, 3.05, 3.30, z - 0.12, z + 0.12, [1.0, 0.95, 0.78], 1.0);
    }
    b.add_box(-0.9, -0.1, 0.66, 1.0, -3.6, -2.4, [0.14, 0.38, 0.33], 0.0);
    b.add_box(0.2, 0.9, 0.66, 1.1, -3.4, -2.6, [0.84, 0.46, 0.12], 0.0);
    b.finish()
}

