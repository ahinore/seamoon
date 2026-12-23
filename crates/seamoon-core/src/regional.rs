//! Cultural spheres of the globe and the buildings that belong to them.
//!
//! Every settlement belongs to one of eight cultures, the nearest of some thirty hearths. A culture has a
//! tower or monument of its own, a roof that crowns its ordinary buildings, and its own colours (see
//! `CULTURE_GLSL` in the web crate). All shapes fit the unit box of the voxel archetypes and use their
//! vertex layout.

use crate::math::DVec3;
use crate::voxel_city::{UrbanZone, FIRST_CROWN, FIRST_MONUMENT};
use std::f64::consts::{FRAC_PI_4, PI, TAU};

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Culture {
    /// Tiered, upswept eaves and pagodas.
    Eastern = 0,
    /// Bulbous domes and minarets.
    Desert = 1,
    /// Stepped pyramids with a temple and a roof comb.
    Stepped = 2,
    /// Steep spires and cone-capped corner turrets.
    Northern = 3,
    /// Curved, ribbed temple towers.
    Southern = 4,
    /// Setbacks, mansards and cupolas.
    Western = 5,
    /// Tapering earthen towers studded with beams, and thatched cones.
    Savanna = 6,
    /// Sail and prow roofs.
    Oceanic = 7,
}

pub const CULTURES: [Culture; 8] = [
    Culture::Eastern, Culture::Desert, Culture::Stepped, Culture::Northern, Culture::Southern, Culture::Western,
    Culture::Savanna, Culture::Oceanic,
];

/// Latitude and longitude the cultures spread from.
const HEARTHS: [(f64, f64, Culture); 31] = [
    (36.0, 138.0, Culture::Eastern), (33.0, 114.0, Culture::Eastern), (44.0, 124.0, Culture::Eastern), (17.0, 104.0, Culture::Eastern),
    (30.0, 45.0, Culture::Desert), (28.0, 12.0, Culture::Desert), (38.0, 62.0, Culture::Desert), (30.0, -8.0, Culture::Desert),
    (20.0, -99.0, Culture::Stepped), (-13.0, -73.0, Culture::Stepped), (4.0, -73.0, Culture::Stepped),
    (62.0, 14.0, Culture::Northern), (56.0, 40.0, Culture::Northern), (60.0, 80.0, Culture::Northern), (62.0, 125.0, Culture::Northern),
    (61.0, -150.0, Culture::Northern), (66.0, -45.0, Culture::Northern),
    (22.0, 78.0, Culture::Southern), (10.0, 78.0, Culture::Southern), (-6.0, 108.0, Culture::Southern),
    (47.0, 4.0, Culture::Western), (42.0, -78.0, Culture::Western), (43.0, -110.0, Culture::Western), (-34.0, -62.0, Culture::Western),
    (10.0, -4.0, Culture::Savanna), (2.0, 24.0, Culture::Savanna), (-18.0, 27.0, Culture::Savanna),
    (-26.0, 135.0, Culture::Oceanic), (-40.0, 174.0, Culture::Oceanic), (5.0, 165.0, Culture::Oceanic), (10.0, -155.0, Culture::Oceanic),
];

/// Culture of the settlement at `d`. `luck` in 0..1 mixes the cultures a little where they meet.
pub fn culture_at(d: DVec3, luck: f64) -> Culture {
    let near = |(lat, lon, c): (f64, f64, Culture)| {
        let (la, lo) = (lat.to_radians(), lon.to_radians());
        let h = DVec3::new(la.cos() * lo.cos(), la.sin(), la.cos() * lo.sin());
        let mix = (luck * 91.7 + c as u8 as f64 * 0.377).fract();
        (d.dot(h).clamp(-1.0, 1.0).acos() * (0.94 + 0.12 * mix), c)
    };
    HEARTHS.into_iter().map(near).min_by(|a, b| a.0.total_cmp(&b.0)).unwrap().1
}

fn part(r: f64, k: f64) -> f64 {
    (r * k + 0.137).fract()
}

/// Replaces some of the towers and halls everybody builds with the monument of the culture.
pub fn local_form(c: Culture, neon: bool, zone: UrbanZone, arch: usize, r: f64) -> usize {
    let share = match (neon, arch) {
        _ if zone == UrbanZone::Industrial => 0.0,
        (true, 12 | 14 | 15) => 0.85,
        (true, 0) => 0.75,
        (true, 1) => 0.34,
        (true, 13) => 0.05,
        (false, 0 | 4) => 0.55,
        _ => 0.0,
    };
    if part(r, 57.31) < share { FIRST_MONUMENT + c as usize } else { arch }
}

/// Tallest monument of a culture for one metre of width; a pyramid must not become a needle.
pub fn slenderness(arch: usize) -> f64 {
    match arch.checked_sub(FIRST_MONUMENT) {
        Some(k @ 0..=7) => [5.2, 3.8, 2.2, 5.0, 3.8, 6.5, 3.0, 4.2][k],
        _ => f64::INFINITY,
    }
}

/// Homes of a village or small town: `(archetype, width factor, height factor)` in place of the usual one.
pub fn local_home(c: Culture, arch: usize, r: f64) -> (usize, f64, f64) {
    if !matches!(arch, 5 | 6 | 8) {
        return (arch, 1.0, 1.0);
    }
    let r = part(r, 33.7);
    match c {
        Culture::Eastern => (if r < 0.75 { 8 } else { 6 }, 1.0, 0.95),
        Culture::Desert | Culture::Savanna => (6, 0.95, 0.9),
        Culture::Stepped => (6, 1.0, 1.0),
        Culture::Northern => (5, 0.95, if r < 0.4 { 1.45 } else { 1.2 }),
        Culture::Southern => (if r < 0.6 { 6 } else { 8 }, 1.0, 1.0),
        Culture::Western => (if r < 0.8 { 5 } else { 6 }, 1.0, 1.0),
        Culture::Oceanic => (if r < 0.65 { 6 } else { 5 }, 1.0, 0.8),
    }
}

/// The regional roof on one building, as an instance of its own.
#[derive(Clone, Copy, Debug)]
pub struct Crown {
    /// Archetype index.
    pub arch: usize,
    /// Height of its foot above the base of the building, its width and its height in metres.
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

/// Flat top of an archetype that can carry a crown: `(height, width)` as fractions of the building's.
pub(crate) fn deck(arch: usize) -> Option<(f64, f64)> {
    Some(match arch {
        0 => (0.818, 0.68),
        1 => (0.950, 0.67),
        2 => (0.905, 0.84),
        4 => (0.720, 0.62),
        6 => (0.710, 0.84),
        7 => (0.915, 0.72),
        13 => (0.945, 0.84),
        15 => (0.895, 0.38),
        _ => return None,
    })
}

pub fn crown_of(c: Culture, neon: bool, zone: UrbanZone, arch: usize, width: f64, height: f64, r: f64) -> Option<Crown> {
    let (y, w) = deck(arch).filter(|_| zone != UrbanZone::Industrial)?;
    let share = match (neon, arch) {
        (true, 13) => 0.60,
        (true, _) => 0.80,
        // Flat roofs belong to the desert and to the terraces of the stepped cities, too
        (false, 6) if matches!(c, Culture::Desert | Culture::Stepped) => 0.45,
        (false, _) => 0.92,
    };
    if part(r, 71.9) > share {
        return None;
    }
    // Width over the walls and height for one metre of width
    let (over, tall) = match c {
        Culture::Eastern => (1.10, 0.42),
        Culture::Desert => (0.78, 0.92),
        Culture::Stepped => (0.94, 0.62),
        Culture::Northern => (1.00, 1.25),
        Culture::Southern => (0.86, 1.05),
        Culture::Western => (1.02, 0.62),
        Culture::Savanna => (1.08, 0.66),
        Culture::Oceanic => (1.10, 0.80),
    };
    let w = width * w * over;
    // Low buildings keep their proportions; a spire may not be taller than half of the house under it
    let h = (w * tall * if neon { 1.2 } else { 1.0 } * (0.85 + 0.3 * part(r, 13.3))).min(height * 0.62);
    // Taller rooms on a villa's roof must disappear under the crown
    let h = if arch == 6 { h.max(height * 0.42) } else { h };
    Some(Crown { arch: FIRST_CROWN + c as usize, y: height * y - 0.05, width: w, height: h })
}

// ------------------------------------------------------------------------------------------------- Shapes

const STONE: f32 = 0.0;
const WALL: f32 = 1.0;
const TRIM: f32 = 2.0;
const GLASS: f32 = 3.0;
const ROOF: f32 = 4.0;
const PAINT: f32 = 5.0;
const METAL: f32 = 6.0;

type P3 = [f64; 3];

#[derive(Default)]
struct Shape {
    v: Vec<f32>,
    i: Vec<u16>,
}

impl Shape {
    /// Four corners in order, facing the side their normals point to.
    fn quad(&mut self, p: [P3; 4], n: [P3; 4], mat: f32, ao: [f32; 4]) {
        let sub = |a: P3, b: P3| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        let cross = |a: P3, b: P3| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
        let dot = |a: P3, b: P3| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let face = cross(sub(p[2], p[0]), sub(p[3], p[1]));
        if dot(face, face) < 1e-14 {
            return;
        }
        let base = (self.v.len() / 8) as u16;
        for k in 0..4 {
            let l = dot(n[k], n[k]).sqrt().max(1e-9);
            self.v.extend([p[k][0], p[k][1], p[k][2], n[k][0] / l, n[k][1] / l, n[k][2] / l].map(|x| x as f32));
            self.v.extend([mat, ao[k]]);
        }
        let order: [u16; 6] = if dot(face, n[0]) >= 0.0 { [0, 1, 2, 0, 2, 3] } else { [0, 2, 1, 0, 3, 2] };
        self.i.extend(order.map(|k| base + k));
    }

    /// Turn an outline around the vertical through `(cx, cz)`: rings of `(half width, height)` from bottom to
    /// top, each step with its material. Four sides give a square parallel to the walls; round ones are smooth.
    fn turn(&mut self, cx: f64, cz: f64, sides: usize, round: bool, line: &[(f64, f64, f32)]) {
        let step = TAU / sides as f64;
        let fit = if round { 1.0 } else { 1.0 / (step * 0.5).cos() };
        for w in line.windows(2) {
            let ((r0, y0, _), (r1, y1, mat)) = (w[0], w[1]);
            // Outward for an outline that climbs
            let (nr, ny) = (y1 - y0, r0 - r1);
            let under = if ny < -0.5 * (nr.abs() + 1e-6) { 0.62 } else { 1.0 };
            for k in 0..sides {
                let (a, b) = ((k as f64 + 0.5) * step, (k as f64 + 1.5) * step);
                let at = |r: f64, y: f64, t: f64| [cx + r * fit * t.cos(), y, cz + r * fit * t.sin()];
                let mid = (a + b) * 0.5;
                let n = |t: f64| {
                    let t = if round { t } else { mid };
                    [nr * t.cos(), ny, nr * t.sin()]
                };
                self.quad([at(r0, y0, a), at(r0, y0, b), at(r1, y1, b), at(r1, y1, a)], [n(a), n(b), n(b), n(a)], mat, [0.82 * under, 0.82 * under, under, under]);
            }
        }
    }

    fn cuboid(&mut self, lo: P3, hi: P3, mat: f32) {
        for axis in 0..3 {
            for s in [0, 1] {
                let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
                let at = |a: f64, b: f64| {
                    let mut p = [0.0; 3];
                    p[axis] = if s == 1 { hi[axis] } else { lo[axis] };
                    p[u] = lo[u] + (hi[u] - lo[u]) * a;
                    p[v] = lo[v] + (hi[v] - lo[v]) * b;
                    p
                };
                let mut n = [0.0; 3];
                n[axis] = if s == 1 { 1.0 } else { -1.0 };
                let shade = |p: &P3| if p[1] <= lo[1] + 1e-9 { 0.72 } else { 1.0 };
                let p = [at(0.0, 0.0), at(1.0, 0.0), at(1.0, 1.0), at(0.0, 1.0)];
                let ao = [shade(&p[0]), shade(&p[1]), shade(&p[2]), shade(&p[3])];
                self.quad(p, [n; 4], mat, ao);
            }
        }
    }

    /// Wall with a glazed band on every storey.
    fn storeys(line: &mut Vec<(f64, f64, f32)>, r0: f64, r1: f64, y0: f64, y1: f64, n: usize) {
        for k in 0..n {
            let at = |t: f64| {
                let u = (k as f64 + t) / n as f64;
                (r0 + (r1 - r0) * u, y0 + (y1 - y0) * u)
            };
            for (t, m) in [(0.0, WALL), (0.34, WALL), (0.82, GLASS), (1.0, WALL)] {
                let (r, y) = at(t);
                line.push((r, y, m));
            }
        }
    }

    /// Plinth that reaches down the slope, and a door porch on the street side.
    fn footing(&mut self, h: f64, r: f64) {
        self.cuboid([-0.5, -0.30, -0.5], [0.5, h * 0.35, 0.5], STONE);
        self.cuboid([-0.14, h * 0.35, r - 0.02], [0.14, h * 1.35, 0.5], TRIM);
        self.cuboid([-0.10, h * 0.35, 0.49], [0.10, h * 1.15, 0.503], GLASS);
    }

    /// An upswept hipped roof: steep at the top, nearly level at the eaves, with lifted corners.
    fn eaves(&mut self, r: f64, top: f64, y: f64, h: f64) {
        let curve = |u: f64| (r + (top - r) * u, y + h * (0.10 * u + 0.90 * u.powf(1.9)));
        self.turn(0.0, 0.0, 4, false, &[(top * 0.9, y - h * 0.10, TRIM), (r, y - h * 0.12, TRIM), (r, y, PAINT)]);
        let line: Vec<_> = (0..=4).map(|k| { let (a, b) = curve(k as f64 / 4.0); (a, b, ROOF) }).collect();
        self.turn(0.0, 0.0, 4, false, &line);
        for (sx, sz) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            let (a, b) = (r * 0.985, r * 0.86);
            let tip = [sx * a, y + h * 0.34, sz * a];
            for (p, q) in [([sx * b, y + h * 0.03, sz * a], [sx * a, y, sz * a]), ([sx * a, y, sz * a], [sx * a, y + h * 0.03, sz * b])] {
                let n = [sx, 0.6, sz];
                self.quad([p, q, tip, tip], [n; 4], ROOF, [0.9; 4]);
                self.quad([p, q, tip, tip], [[-sx, -0.6, -sz]; 4], ROOF, [0.7; 4]);
            }
        }
    }

    /// Onion dome of half width `r` from `y`, `h` high with its finial.
    fn onion(&mut self, cx: f64, cz: f64, r: f64, y: f64, h: f64, mat: f32, sides: usize) {
        let line: Vec<(f64, f64, f32)> = [
            (0.74, 0.00), (0.92, 0.09), (1.00, 0.20), (0.97, 0.31), (0.82, 0.43), (0.58, 0.54), (0.34, 0.63), (0.15, 0.72), (0.05, 0.80),
        ]
        .iter()
        .map(|&(a, b)| (a * r, y + b * h, mat))
        .chain([(0.10 * r, y + 0.84 * h, METAL), (0.03 * r, y + 0.88 * h, METAL), (0.0, y + h, METAL)])
        .collect();
        self.turn(cx, cz, sides, true, &line);
    }

    /// Ribbed, curved temple tower.
    fn shikhara(&mut self, cx: f64, cz: f64, r: f64, y: f64, h: f64, tiers: usize) {
        let half = |u: f64| r * (1.0 - 0.72 * u.powf(1.7));
        let mut line = Vec::new();
        for k in 0..tiers {
            let (a, b) = (k as f64 / tiers as f64, (k + 1) as f64 / tiers as f64);
            let (ya, yb) = (y + h * 0.80 * a, y + h * 0.80 * b);
            let w = half(a);
            line.push((w * 0.93, ya, TRIM));
            line.push((w * 0.93, ya + (yb - ya) * 0.60, if k % 3 == 1 { GLASS } else { WALL }));
            line.push((w, ya + (yb - ya) * 0.66, TRIM));
            line.push((w * 0.99, yb - (yb - ya) * 0.04, PAINT));
        }
        line.push((half(1.0) * 0.8, y + h * 0.80, ROOF));
        self.turn(cx, cz, 4, false, &line);
        let r = half(1.0);
        self.turn(cx, cz, 10, true, &[
            (r * 0.7, y + h * 0.80, ROOF), (r * 1.25, y + h * 0.835, ROOF), (r * 1.25, y + h * 0.865, ROOF), (r * 0.5, y + h * 0.90, ROOF),
            (r * 0.45, y + h * 0.93, METAL), (r * 0.12, y + h * 0.95, METAL), (0.0, y + h, METAL),
        ]);
    }

    /// Pointed roof with a slight flare at its foot.
    fn spire(&mut self, cx: f64, cz: f64, r: f64, y: f64, h: f64, sides: usize) {
        self.turn(cx, cz, sides, false, &[
            (r * 0.85, y - h * 0.02, TRIM), (r * 1.08, y, ROOF), (r * 0.72, y + h * 0.16, ROOF), (r * 0.06, y + h * 0.90, ROOF), (0.0, y + h, METAL),
        ]);
    }

    /// Two roof planes that rise to a prow at both ends, on a frame of gables.
    fn sail(&mut self, r: f64, depth: f64, y: f64, h: f64) {
        let n = 8;
        let ridge = |t: f64| y + h * (0.62 + 0.38 * (2.0 * t - 1.0).powi(2));
        let foot = |t: f64| r * (1.0 - 0.30 * (2.0 * t - 1.0).powi(2));
        for k in 0..n {
            let (a, b) = (k as f64 / n as f64, (k + 1) as f64 / n as f64);
            for s in [-1.0, 1.0] {
                // Leaning out towards the prows
                let z = |t: f64, up: f64| (2.0 * t - 1.0) * depth * (0.80 + 0.20 * up);
                let row = |t: f64, u: f64| [s * foot(t) * (1.0 - u) * (1.0 + 0.35 * u), y + (ridge(t) - y) * u, z(t, u)];
                for j in 0..3 {
                    let (u, v) = (j as f64 / 3.0, (j + 1) as f64 / 3.0);
                    let p = [row(a, u), row(b, u), row(b, v), row(a, v)];
                    let up = [s * h, r * 0.8, 0.0];
                    self.quad(p, [up; 4], if j == 0 && k % 2 == 1 { PAINT } else { ROOF }, [0.86, 0.86, 1.0, 1.0]);
                    self.quad(p, [[-up[0], -up[1], 0.0]; 4], TRIM, [0.6; 4]);
                }
            }
        }
        for s in [-1.0, 1.0] {
            let z = s * depth * 0.72;
            let peak = y + h * 0.72;
            let p = [[-r * 0.72, y, z], [r * 0.72, y, z], [0.0, peak, z], [0.0, peak, z]];
            self.quad(p, [[0.0, 0.0, s]; 4], GLASS, [0.8; 4]);
        }
    }

    fn done(self) -> (Vec<f32>, Vec<u16>) {
        (self.v, self.i)
    }
}

/// The tower or monument of a culture, filling its plot.
pub fn build_monument(c: Culture) -> (Vec<f32>, Vec<u16>) {
    let mut m = Shape::default();
    match c {
        Culture::Eastern => {
            m.footing(0.045, 0.40);
            let n = 8;
            let (mut y, h) = (0.016, 0.108);
            for k in 0..n {
                let r = 0.40 - 0.026 * k as f64;
                let mut line = Vec::new();
                Shape::storeys(&mut line, r, r, y, y + h * 0.72, 2);
                m.turn(0.0, 0.0, 4, false, &line);
                m.eaves(r + 0.098, r - 0.03, y + h * 0.70, h * 0.34);
                y += h;
            }
            m.turn(0.0, 0.0, 8, true, &[(0.05, y - 0.02, METAL), (0.05, y + 0.02, METAL), (0.016, y + 0.03, METAL), (0.03, y + 0.05, METAL), (0.012, y + 0.06, METAL), (0.0, 1.0, METAL)]);
        }
        Culture::Desert => {
            m.footing(0.06, 0.40);
            let mut line = Vec::new();
            Shape::storeys(&mut line, 0.42, 0.40, 0.02, 0.26, 4);
            line.extend([(0.45, 0.27, TRIM), (0.45, 0.29, PAINT), (0.30, 0.30, ROOF)]);
            m.turn(0.0, 0.0, 4, false, &line);
            // Octagonal shaft under the great dome
            let mut line = Vec::new();
            Shape::storeys(&mut line, 0.31, 0.27, 0.29, 0.60, 6);
            line.extend([(0.32, 0.61, TRIM), (0.32, 0.63, PAINT), (0.25, 0.635, ROOF)]);
            m.turn(0.0, 0.0, 8, false, &line);
            m.onion(0.0, 0.0, 0.29, 0.63, 0.37, ROOF, 16);
            for (sx, sz) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                let (x, z) = (sx * 0.43, sz * 0.43);
                m.turn(x, z, 8, true, &[
                    (0.055, 0.0, WALL), (0.042, 0.46, WALL), (0.066, 0.475, TRIM), (0.066, 0.50, PAINT), (0.036, 0.502, TRIM),
                    (0.034, 0.62, WALL), (0.052, 0.63, TRIM), (0.052, 0.645, PAINT), (0.024, 0.65, TRIM), (0.024, 0.69, GLASS),
                ]);
                m.onion(x, z, 0.034, 0.69, 0.09, ROOF, 8);
            }
        }
        Culture::Stepped => {
            m.cuboid([-0.5, -0.30, -0.5], [0.5, 0.012, 0.5], STONE);
            let n = 9;
            let mut line = Vec::new();
            for k in 0..n {
                let (r, y) = (0.49 - 0.036 * k as f64, 0.012 + 0.078 * k as f64);
                line.extend([(r, y, STONE), (r - 0.007, y + 0.052, if k % 2 == 0 { WALL } else { GLASS }), (r + 0.002, y + 0.055, TRIM), (r, y + 0.078, PAINT)]);
            }
            line.push((0.0, 0.714, ROOF));
            m.turn(0.0, 0.0, 4, false, &line);
            // Grand stairs up all four sides
            for k in 0..18 {
                let y = 0.012 + 0.039 * (k + 1) as f64;
                let r = 0.502 - 0.0175 * k as f64;
                m.cuboid([-0.085, 0.0, -r], [0.085, y, r], STONE);
                m.cuboid([-r, 0.0, -0.085], [r, y, 0.085], STONE);
            }
            m.turn(0.0, 0.0, 4, false, &[(0.17, 0.71, WALL), (0.165, 0.80, WALL), (0.195, 0.805, TRIM), (0.185, 0.84, PAINT), (0.12, 0.86, ROOF), (0.0, 0.862, ROOF)]);
            m.cuboid([-0.045, 0.71, -0.172], [0.045, 0.785, 0.172], GLASS);
            m.cuboid([-0.15, 0.85, -0.028], [0.15, 0.95, 0.028], TRIM);
            m.cuboid([-0.10, 0.95, -0.024], [0.10, 1.0, 0.024], PAINT);
        }
        Culture::Northern => {
            m.footing(0.05, 0.40);
            let mut line = Vec::new();
            Shape::storeys(&mut line, 0.46, 0.46, 0.017, 0.30, 5);
            line.extend([(0.48, 0.305, TRIM), (0.47, 0.32, TRIM), (0.30, 0.33, ROOF)]);
            m.turn(0.0, 0.0, 4, false, &line);
            let mut line = Vec::new();
            Shape::storeys(&mut line, 0.31, 0.30, 0.32, 0.56, 5);
            line.extend([(0.33, 0.565, TRIM), (0.32, 0.58, TRIM), (0.20, 0.59, ROOF)]);
            m.turn(0.0, 0.0, 4, false, &line);
            let mut line = Vec::new();
            Shape::storeys(&mut line, 0.20, 0.19, 0.58, 0.72, 3);
            line.extend([(0.215, 0.725, TRIM), (0.16, 0.735, TRIM)]);
            m.turn(0.0, 0.0, 8, false, &line);
            m.spire(0.0, 0.0, 0.185, 0.73, 0.27, 8);
            for (r, y0, y1, h, w) in [(0.42, 0.02, 0.36, 0.13, 0.075), (0.27, 0.32, 0.61, 0.11, 0.055)] {
                for (sx, sz) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                    m.turn(sx * r, sz * r, 8, false, &[(w, y0, WALL), (w, y1 - 0.03, WALL), (w, y1 - 0.01, GLASS), (w, y1, TRIM)]);
                    m.spire(sx * r, sz * r, w, y1, h, 8);
                }
            }
        }
        Culture::Southern => {
            m.footing(0.05, 0.42);
            m.turn(0.0, 0.0, 4, false, &[(0.47, 0.0, STONE), (0.46, 0.05, WALL), (0.49, 0.055, TRIM), (0.48, 0.075, PAINT), (0.38, 0.08, ROOF)]);
            m.shikhara(0.0, 0.0, 0.38, 0.075, 0.925, 15);
            for (sx, sz) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                m.shikhara(sx * 0.375, sz * 0.375, 0.115, 0.07, 0.36, 7);
            }
            for (x, z) in [(0.0, 0.36), (0.0, -0.36), (0.36, 0.0), (-0.36, 0.0)] {
                m.shikhara(x, z, 0.135, 0.07, 0.52, 8);
            }
        }
        Culture::Western => {
            m.footing(0.045, 0.40);
            for (r, y0, y1, n) in [(0.46, 0.016, 0.34, 6), (0.37, 0.34, 0.58, 5), (0.27, 0.58, 0.76, 4)] {
                let mut line = Vec::new();
                Shape::storeys(&mut line, r, r, y0, y1 - 0.02, n);
                line.extend([(r + 0.018, y1 - 0.016, TRIM), (r + 0.018, y1 - 0.004, TRIM), (r * 0.7, y1, ROOF)]);
                m.turn(0.0, 0.0, 4, false, &line);
                // Piers run through all storeys
                for k in 0..4 {
                    let a = -r + 2.0 * r * (k as f64 + 0.5) / 4.0;
                    let (w, t) = (0.016, r + 0.016);
                    m.cuboid([a - w, y0, -t], [a + w, y1 + 0.012, t], TRIM);
                    m.cuboid([-t, y0, a - w], [t, y1 + 0.012, a + w], TRIM);
                }
            }
            m.turn(0.0, 0.0, 4, false, &[(0.26, 0.755, ROOF), (0.215, 0.83, ROOF), (0.225, 0.835, TRIM), (0.14, 0.85, METAL), (0.10, 0.85, WALL), (0.10, 0.90, GLASS), (0.12, 0.905, TRIM)]);
            m.turn(0.0, 0.0, 8, true, &[(0.11, 0.905, METAL), (0.095, 0.935, METAL), (0.05, 0.955, METAL), (0.012, 0.962, METAL), (0.0, 1.0, METAL)]);
        }
        Culture::Savanna => {
            m.cuboid([-0.5, -0.30, -0.5], [0.5, 0.012, 0.5], STONE);
            m.turn(0.0, 0.0, 4, false, &[(0.44, 0.0, WALL), (0.40, 0.36, WALL), (0.40, 0.37, TRIM), (0.24, 0.375, ROOF)]);
            // Sugar-loaf towers with beams sticking out
            let mut loaf = |x: f64, z: f64, r: f64, h: f64| {
                m.turn(x, z, 10, true, &[
                    (r, 0.0, WALL), (r * 0.92, h * 0.30, WALL), (r * 0.80, h * 0.60, WALL), (r * 0.60, h * 0.82, WALL), (r * 0.32, h * 0.94, WALL), (0.0, h * 0.985, TRIM),
                ]);
                m.turn(x, z, 6, true, &[(r * 0.10, h * 0.95, METAL), (r * 0.03, h * 0.99, METAL), (0.0, h, METAL)]);
                for j in 1..=6 {
                    let u = j as f64 / 8.0;
                    let q = r * (0.97 - 0.42 * u * u) + 0.018;
                    for k in 0..4 {
                        let a = k as f64 * PI * 0.5 + if j % 2 == 0 { FRAC_PI_4 } else { 0.0 };
                        let (cx, cz, t) = (x + a.cos() * q * 0.9, z + a.sin() * q * 0.9, 0.012);
                        let (ox, oz) = (a.cos().abs() * r * 0.18 + t, a.sin().abs() * r * 0.18 + t);
                        m.cuboid([cx - ox, h * u, cz - oz], [cx + ox, h * u + 0.010, cz + oz], TRIM);
                    }
                }
            };
            loaf(0.0, 0.0, 0.27, 1.0);
            for (sx, sz, h) in [(-1.0, -1.0, 0.62), (1.0, -1.0, 0.70), (1.0, 1.0, 0.56), (-1.0, 1.0, 0.66)] {
                loaf(sx * 0.35, sz * 0.35, 0.145, h);
            }
            for k in 0..5 {
                let x = -0.20 + 0.10 * k as f64;
                m.cuboid([x - 0.018, 0.06, -0.425], [x + 0.018, 0.28, 0.425], GLASS);
            }
        }
        Culture::Oceanic => {
            m.footing(0.05, 0.36);
            m.turn(0.0, 0.0, 4, false, &[(0.47, 0.0, STONE), (0.44, 0.05, WALL), (0.47, 0.055, TRIM), (0.30, 0.07, ROOF)]);
            // Shells like sails, leaning on a common core
            let mut line = Vec::new();
            Shape::storeys(&mut line, 0.17, 0.10, 0.06, 0.86, 14);
            line.push((0.0, 0.90, ROOF));
            m.turn(0.0, 0.0, 8, false, &line);
            for (k, h) in [(0, 1.0), (1, 0.72), (2, 0.86), (3, 0.62)] {
                let a = k as f64 * PI * 0.5 + 0.28;
                let (ca, sa) = (a.cos(), a.sin());
                let put = |u: f64, v: f64| {
                    // `u` across the sail, `v` up along it; it bellies outwards and narrows to a point
                    let w = 0.29 * (1.0 - v).powf(0.62) * (0.80 + 0.35 * (v * PI).sin());
                    let out = 0.10 + 0.32 * (1.0 - v).powf(1.25) + 0.06 * (v * PI).sin() - 0.10 * u * u * (1.0 - v);
                    let side = u * w;
                    [(ca * out - sa * side).clamp(-0.5, 0.5), 0.05 + (h - 0.05) * v, (sa * out + ca * side).clamp(-0.5, 0.5)]
                };
                let (nu, nv) = (4, 9);
                for i in 0..nu {
                    for j in 0..nv {
                        let (u0, u1) = (-1.0 + 2.0 * i as f64 / nu as f64, -1.0 + 2.0 * (i + 1) as f64 / nu as f64);
                        let (v0, v1) = (j as f64 / nv as f64, (j + 1) as f64 / nv as f64);
                        let p = [put(u0, v0), put(u1, v0), put(u1, v1), put(u0, v1)];
                        let n = [ca, 0.34, sa];
                        let glazed = j % 2 == 1 && (1..nu - 1).contains(&i);
                        m.quad(p, [n; 4], if glazed { GLASS } else if j % 3 == 2 { TRIM } else { WALL }, [0.95; 4]);
                        m.quad(p, [[-ca, -0.1, -sa]; 4], TRIM, [0.7; 4]);
                    }
                }
            }
        }
    }
    m.done()
}

/// The roof a culture puts on its ordinary buildings.
pub fn build_crown(c: Culture) -> (Vec<f32>, Vec<u16>) {
    let mut m = Shape::default();
    match c {
        Culture::Eastern => {
            m.eaves(0.5, 0.24, 0.0, 0.50);
            m.turn(0.0, 0.0, 4, false, &[(0.25, 0.36, WALL), (0.25, 0.60, GLASS), (0.25, 0.64, TRIM)]);
            m.eaves(0.36, 0.05, 0.62, 0.32);
            m.cuboid([-0.16, 0.88, -0.022], [0.16, 0.96, 0.022], TRIM);
            for s in [-1.0, 1.0] {
                m.cuboid([s * 0.16 - 0.02, 0.90, -0.028], [s * 0.16 + 0.02, 1.0, 0.028], METAL);
            }
        }
        Culture::Desert => {
            m.turn(0.0, 0.0, 8, false, &[(0.47, -0.04, WALL), (0.45, 0.10, WALL), (0.45, 0.20, GLASS), (0.49, 0.215, TRIM), (0.49, 0.25, PAINT), (0.36, 0.255, ROOF)]);
            m.onion(0.0, 0.0, 0.455, 0.25, 0.75, ROOF, 16);
        }
        Culture::Stepped => {
            let mut line = Vec::new();
            for k in 0..4 {
                let (r, y) = (0.49 - 0.085 * k as f64, 0.14 * k as f64 - 0.03);
                line.extend([(r, y, WALL), (r - 0.012, y + 0.10, WALL), (r + 0.006, y + 0.105, TRIM), (r, y + 0.14, PAINT)]);
            }
            line.push((0.0, 0.53, ROOF));
            m.turn(0.0, 0.0, 4, false, &line);
            m.cuboid([-0.10, -0.03, -0.46], [0.10, 0.20, 0.46], STONE);
            m.cuboid([-0.10, 0.20, -0.36], [0.10, 0.36, 0.36], STONE);
            m.turn(0.0, 0.0, 4, false, &[(0.17, 0.52, WALL), (0.165, 0.72, GLASS), (0.20, 0.73, TRIM), (0.18, 0.80, PAINT), (0.0, 0.82, ROOF)]);
            m.cuboid([-0.15, 0.80, -0.03], [0.15, 1.0, 0.03], TRIM);
        }
        Culture::Northern => {
            m.turn(0.0, 0.0, 4, false, &[(0.44, -0.03, WALL), (0.44, 0.12, GLASS), (0.47, 0.13, TRIM), (0.30, 0.15, ROOF)]);
            m.spire(0.0, 0.0, 0.42, 0.14, 0.86, 4);
            for (sx, sz) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                m.turn(sx * 0.41, sz * 0.41, 8, false, &[(0.085, -0.03, WALL), (0.085, 0.20, WALL), (0.095, 0.21, TRIM)]);
                m.spire(sx * 0.41, sz * 0.41, 0.085, 0.21, 0.32, 8);
            }
        }
        Culture::Southern => {
            m.turn(0.0, 0.0, 4, false, &[(0.48, -0.04, WALL), (0.47, 0.07, WALL), (0.50, 0.08, TRIM), (0.48, 0.11, PAINT), (0.30, 0.12, ROOF)]);
            m.shikhara(0.0, 0.0, 0.34, 0.11, 0.89, 9);
            for (sx, sz) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                m.shikhara(sx * 0.385, sz * 0.385, 0.10, 0.10, 0.36, 5);
            }
        }
        Culture::Western => {
            m.turn(0.0, 0.0, 4, false, &[(0.48, -0.03, TRIM), (0.50, 0.0, TRIM), (0.485, 0.03, ROOF), (0.42, 0.42, ROOF), (0.435, 0.45, TRIM), (0.10, 0.56, ROOF)]);
            for k in 0..3 {
                let a = -0.28 + 0.28 * k as f64;
                m.cuboid([a - 0.055, 0.08, -0.485], [a + 0.055, 0.34, 0.485], GLASS);
                m.cuboid([-0.485, 0.08, a - 0.055], [0.485, 0.34, a + 0.055], GLASS);
                m.cuboid([a - 0.07, 0.34, -0.495], [a + 0.07, 0.38, 0.495], TRIM);
                m.cuboid([-0.495, 0.34, a - 0.07], [0.495, 0.38, a + 0.07], TRIM);
            }
            m.turn(0.0, 0.0, 8, true, &[(0.12, 0.52, WALL), (0.12, 0.70, GLASS), (0.145, 0.71, TRIM), (0.13, 0.78, METAL), (0.07, 0.86, METAL), (0.015, 0.89, METAL), (0.0, 1.0, METAL)]);
        }
        Culture::Savanna => {
            m.turn(0.0, 0.0, 12, true, &[(0.38, -0.05, WALL), (0.38, 0.06, WALL), (0.49, 0.0, TRIM), (0.50, 0.04, ROOF), (0.36, 0.30, ROOF), (0.375, 0.31, TRIM), (0.19, 0.64, ROOF), (0.205, 0.65, TRIM), (0.04, 0.90, ROOF), (0.06, 0.92, METAL), (0.0, 1.0, METAL)]);
        }
        Culture::Oceanic => m.sail(0.5, 0.5, -0.02, 1.02),
    }
    m.done()
}

/// The same silhouettes in a few dozen triangles, for the skyline: monuments first, then crowns.
pub fn build_far_shape(k: usize) -> (Vec<f32>, Vec<u16>) {
    let c = CULTURES[k % 8];
    let mut m = Shape::default();
    let corners = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)];
    if k >= 8 {
        match c {
            Culture::Eastern => m.turn(0.0, 0.0, 4, false, &[(0.24, -0.05, TRIM), (0.50, -0.04, TRIM), (0.50, 0.0, PAINT), (0.25, 0.36, ROOF), (0.25, 0.60, WALL), (0.36, 0.62, TRIM), (0.05, 0.93, ROOF), (0.0, 1.0, METAL)]),
            Culture::Desert => {
                m.turn(0.0, 0.0, 6, false, &[(0.45, -0.04, WALL), (0.47, 0.24, WALL), (0.36, 0.255, ROOF)]);
                m.turn(0.0, 0.0, 8, true, &[(0.34, 0.25, ROOF), (0.455, 0.40, ROOF), (0.37, 0.57, ROOF), (0.10, 0.76, ROOF), (0.0, 1.0, METAL)]);
            }
            Culture::Stepped => {
                m.turn(0.0, 0.0, 4, false, &[(0.49, -0.03, WALL), (0.48, 0.11, WALL), (0.40, 0.11, PAINT), (0.39, 0.25, WALL), (0.32, 0.25, PAINT), (0.31, 0.53, WALL), (0.17, 0.53, PAINT), (0.17, 0.80, WALL), (0.0, 0.82, ROOF)]);
                m.cuboid([-0.15, 0.80, -0.03], [0.15, 1.0, 0.03], TRIM);
            }
            Culture::Northern => {
                m.turn(0.0, 0.0, 4, false, &[(0.44, -0.03, WALL), (0.45, 0.14, WALL), (0.30, 0.28, ROOF), (0.0, 1.0, ROOF)]);
                for (sx, sz) in corners {
                    m.turn(sx * 0.41, sz * 0.41, 4, false, &[(0.08, -0.03, WALL), (0.08, 0.21, WALL), (0.0, 0.53, ROOF)]);
                }
            }
            Culture::Southern => {
                m.turn(0.0, 0.0, 4, false, &[(0.48, -0.04, WALL), (0.48, 0.11, WALL), (0.34, 0.12, PAINT), (0.31, 0.40, WALL), (0.22, 0.64, TRIM), (0.10, 0.82, WALL), (0.12, 0.87, ROOF), (0.0, 1.0, METAL)]);
            }
            Culture::Western => m.turn(0.0, 0.0, 4, false, &[(0.50, -0.03, TRIM), (0.485, 0.03, TRIM), (0.42, 0.42, ROOF), (0.12, 0.54, ROOF), (0.12, 0.72, WALL), (0.07, 0.86, METAL), (0.0, 1.0, METAL)]),
            Culture::Savanna => m.turn(0.0, 0.0, 7, true, &[(0.38, -0.05, WALL), (0.50, 0.03, TRIM), (0.19, 0.62, ROOF), (0.0, 1.0, ROOF)]),
            Culture::Oceanic => {
                for s in [-1.0, 1.0] {
                    for (a, b) in [(0.0, 0.5), (0.5, 1.0)] {
                        let ridge = |t: f64| 1.0 - 0.36 * (1.0 - (2.0 * t - 1.0f64).powi(2));
                        let p = [[s * 0.42, -0.02, a - 0.5], [s * 0.42, -0.02, b - 0.5], [0.0, ridge(b), b - 0.5], [0.0, ridge(a), a - 0.5]];
                        m.quad(p, [[s, 0.42, 0.0]; 4], ROOF, [0.9; 4]);
                        m.quad(p, [[-s, -0.42, 0.0]; 4], TRIM, [0.6; 4]);
                    }
                }
            }
        }
        return m.done();
    }
    match c {
        Culture::Eastern => {
            let mut line = Vec::new();
            for k in 0..5 {
                let (r, y) = (0.40 - 0.042 * k as f64, 0.172 * k as f64 - if k == 0 { 0.2 } else { 0.0 });
                let top = 0.172 * (k + 1) as f64;
                line.extend([(r, y, ROOF), (r, top - 0.052, WALL), (r + 0.10, top - 0.048, TRIM), (r + 0.10, top - 0.042, PAINT)]);
            }
            line.extend([(0.04, 0.89, ROOF), (0.0, 1.0, METAL)]);
            m.turn(0.0, 0.0, 4, false, &line);
        }
        Culture::Desert => {
            m.turn(0.0, 0.0, 4, false, &[(0.42, -0.2, WALL), (0.42, 0.29, WALL), (0.31, 0.30, PAINT)]);
            m.turn(0.0, 0.0, 6, false, &[(0.31, 0.29, WALL), (0.29, 0.63, WALL), (0.2, 0.635, ROOF)]);
            m.turn(0.0, 0.0, 8, true, &[(0.21, 0.63, ROOF), (0.29, 0.70, ROOF), (0.24, 0.79, ROOF), (0.06, 0.89, ROOF), (0.0, 1.0, METAL)]);
            for (sx, sz) in corners {
                m.turn(sx * 0.43, sz * 0.43, 4, false, &[(0.045, 0.0, WALL), (0.04, 0.69, WALL), (0.0, 0.78, ROOF)]);
            }
        }
        Culture::Stepped => {
            let mut line = Vec::new();
            for k in 0..5 {
                let r = 0.49 - 0.065 * k as f64;
                line.extend([(r, 0.143 * k as f64 - if k == 0 { 0.2 } else { 0.0 }, PAINT), (r - 0.005, 0.143 * (k + 1) as f64, WALL)]);
            }
            line.extend([(0.17, 0.715, ROOF), (0.18, 0.84, WALL), (0.0, 0.86, ROOF)]);
            m.turn(0.0, 0.0, 4, false, &line);
            m.cuboid([-0.14, 0.85, -0.028], [0.14, 1.0, 0.028], TRIM);
        }
        Culture::Northern => {
            m.turn(0.0, 0.0, 4, false, &[(0.46, -0.2, WALL), (0.46, 0.32, WALL), (0.31, 0.33, ROOF), (0.31, 0.58, WALL), (0.20, 0.59, ROOF), (0.19, 0.73, WALL), (0.0, 1.0, ROOF)]);
            for (r, y0, y1, h, w) in [(0.42, 0.02, 0.36, 0.13, 0.07), (0.27, 0.32, 0.61, 0.11, 0.05)] {
                for (sx, sz) in corners {
                    m.turn(sx * r, sz * r, 4, false, &[(w, y0, WALL), (w, y1, WALL), (0.0, y1 + h, ROOF)]);
                }
            }
        }
        Culture::Southern => {
            m.turn(0.0, 0.0, 4, false, &[(0.47, -0.2, WALL), (0.47, 0.07, WALL), (0.38, 0.08, PAINT), (0.36, 0.30, WALL), (0.31, 0.50, WALL), (0.22, 0.68, WALL), (0.11, 0.815, WALL), (0.13, 0.86, ROOF), (0.0, 1.0, METAL)]);
            for (x, z, r, h) in [(0.375, 0.375, 0.115, 0.36), (0.375, -0.375, 0.115, 0.36), (-0.375, 0.375, 0.115, 0.36), (-0.375, -0.375, 0.115, 0.36), (0.0, 0.36, 0.13, 0.52), (0.0, -0.36, 0.13, 0.52), (0.36, 0.0, 0.13, 0.52), (-0.36, 0.0, 0.13, 0.52)] {
                m.turn(x, z, 4, false, &[(r, 0.07, WALL), (r * 0.8, 0.07 + h * 0.5, WALL), (0.0, 0.07 + h, ROOF)]);
            }
        }
        Culture::Western => m.turn(0.0, 0.0, 4, false, &[(0.47, -0.2, WALL), (0.47, 0.34, WALL), (0.38, 0.345, ROOF), (0.38, 0.58, WALL), (0.28, 0.585, ROOF), (0.28, 0.76, WALL), (0.22, 0.83, ROOF), (0.10, 0.85, ROOF), (0.10, 0.91, WALL), (0.02, 0.96, METAL), (0.0, 1.0, METAL)]),
        Culture::Savanna => {
            m.turn(0.0, 0.0, 4, false, &[(0.46, -0.2, WALL), (0.40, 0.37, WALL), (0.2, 0.375, ROOF)]);
            for (x, z, r, h) in [(0.0, 0.0, 0.27, 1.0), (-0.35, -0.35, 0.145, 0.62), (0.35, -0.35, 0.145, 0.70), (0.35, 0.35, 0.145, 0.56), (-0.35, 0.35, 0.145, 0.66)] {
                m.turn(x, z, 6, true, &[(r, 0.0, WALL), (r * 0.80, h * 0.60, WALL), (r * 0.5, h * 0.87, WALL), (0.0, h, TRIM)]);
            }
        }
        Culture::Oceanic => {
            m.turn(0.0, 0.0, 4, false, &[(0.46, -0.2, WALL), (0.46, 0.06, WALL), (0.3, 0.07, ROOF)]);
            m.turn(0.0, 0.0, 4, false, &[(0.17, 0.06, WALL), (0.10, 0.86, WALL), (0.0, 0.90, ROOF)]);
            for (k, h) in [(0, 1.0), (1, 0.72), (2, 0.86), (3, 0.62)] {
                let a = k as f64 * PI * 0.5 + 0.28;
                let (ca, sa) = (a.cos(), a.sin());
                let at = |out: f64, side: f64, y: f64| [(ca * out - sa * side).clamp(-0.5, 0.5), y, (sa * out + ca * side).clamp(-0.5, 0.5)];
                let p = [[at(0.32, -0.23, 0.05), at(0.32, 0.23, 0.05), at(0.32, 0.22, h * 0.45), at(0.32, -0.22, h * 0.45)], [at(0.32, -0.22, h * 0.45), at(0.32, 0.22, h * 0.45), at(0.10, 0.0, h), at(0.10, 0.0, h)]];
                for q in p {
                    m.quad(q, [[ca, 0.3, sa]; 4], WALL, [0.95; 4]);
                    m.quad(q, [[-ca, -0.1, -sa]; 4], TRIM, [0.7; 4]);
                }
            }
        }
    }
    m.done()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shapes_fill_their_plot_and_face_outwards() {
        for c in CULTURES {
            let k = c as usize;
            for (what, (v, i)) in [("monument", build_monument(c)), ("crown", build_crown(c)), ("far monument", build_far_shape(k)), ("far crown", build_far_shape(k + 8))] {
                assert!(v.len() / 8 < 16_000 && !i.is_empty(), "{c:?} {what}: {} vertices", v.len() / 8);
                assert!(v.iter().all(|x| x.is_finite()));
                let (mut top, mut wide) = (0.0f32, 0.0f32);
                for q in v.chunks(8) {
                    top = top.max(q[1]);
                    wide = wide.max(q[0].abs()).max(q[2].abs());
                    assert!((0.0..=6.0).contains(&q[6]) && (0.3..=1.0).contains(&q[7]), "{c:?} {what}");
                    let l = q[3] * q[3] + q[4] * q[4] + q[5] * q[5];
                    assert!((l - 1.0).abs() < 1e-3, "{c:?} {what}: normal {l}");
                }
                assert!((top - 1.0).abs() < 0.02, "{c:?} {what} is {top} high");
                assert!(wide > 0.41 && wide < 0.56, "{c:?} {what} is {wide} wide");
                // Triangles wind the way their normals point
                for t in i.chunks(3) {
                    let p = |k: usize| { let b = t[k] as usize * 8; [v[b] as f64, v[b + 1] as f64, v[b + 2] as f64] };
                    let (a, b, d) = (p(0), p(1), p(2));
                    let (e, f) = ([b[0] - a[0], b[1] - a[1], b[2] - a[2]], [d[0] - a[0], d[1] - a[1], d[2] - a[2]]);
                    let n = [e[1] * f[2] - e[2] * f[1], e[2] * f[0] - e[0] * f[2], e[0] * f[1] - e[1] * f[0]];
                    let q = t[0] as usize * 8;
                    let s = n[0] * v[q + 3] as f64 + n[1] * v[q + 4] as f64 + n[2] * v[q + 5] as f64;
                    assert!(s > -1e-6, "{c:?} {what}: a face looks inwards ({s})");
                }
                println!("{c:?} {what}: {} triangles", i.len() / 3);
            }
        }
    }

    #[test]
    fn cultures_share_the_globe() {
        let mut n = [0usize; 8];
        for k in 0..4000 {
            let y = 1.0 - 2.0 * (k as f64 + 0.5) / 4000.0;
            let a = k as f64 * 2.399963;
            let r = (1.0 - y * y).sqrt();
            n[culture_at(DVec3::new(r * a.cos(), y, r * a.sin()), part(k as f64, 0.618)) as usize] += 1;
        }
        println!("CULTURES {n:?}");
        assert!(n.iter().all(|&k| k > 160), "{n:?}");
        let at = |lat: f64, lon: f64| {
            let (la, lo) = (lat.to_radians(), lon.to_radians());
            culture_at(DVec3::new(la.cos() * lo.cos(), la.sin(), la.cos() * lo.sin()), 0.5)
        };
        assert_eq!([at(35.0, 139.0), at(26.0, 40.0), at(60.0, 20.0), at(17.0, -92.0)], [Culture::Eastern, Culture::Desert, Culture::Northern, Culture::Stepped]);
    }
}
