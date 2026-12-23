//! Fly-in megastructures away from Earth's streets: procedurally generated space stations with a
//! through-going landing bay, and lunar cities filling a flattened crater.
//!
//! Every structure has a local frame `(right, up, fwd)`, `up` being the radial direction of the body it is
//! anchored to, so the ordinary gravity / landing-gear / tire code works unchanged on its decks.
//! `Structure` is a cheap description; [`Structure::build`] generates mesh and colliders on approach.

use std::cell::RefCell;
use std::collections::HashMap;
use std::f64::consts::TAU;
use std::rc::Rc;
use std::sync::OnceLock;

use crate::landmarks::LmBuilder;
use crate::math::{smoothstep, DVec3};
use crate::moon::{moon_height_natural, R_MOON};
use crate::noise::hash3a;
use crate::road_net::SurfaceHit;
use crate::terrain::R_EARTH;

/// Surface materials, decoded by `structure_fs` (stored in the emission slot of the prop vertex format).
mod mat {
    pub const HULL: f32 = 0.0;
    pub const INTERIOR: f32 = 1.0;
    pub const GLOW: f32 = 2.0;
    pub const FACADE: f32 = 4.0;
    pub const GLASS: f32 = 5.0;
    pub const SOLAR: f32 = 6.0;
    pub const CITY_FLOOR: f32 = 7.0;
    pub const BEACON: f32 = 8.0;
    /// This and above: signs, see `Sign::code`.
    pub const TEXT: f32 = 16.0;
}

pub const NUM_EARTH_STATIONS: usize = 24;
pub const NUM_CISLUNAR_STATIONS: usize = 12;
pub const NUM_LUNAR_STATIONS: usize = 10;

/// Half-width and height of every landing bay; its half-length varies.
pub const BAY_HALF_W: f64 = 56.0;
pub const BAY_H: f64 = 48.0;

/// Flat city floor radius inside the crater rim.
pub const CITY_R: f64 = 2600.0;
const CITY_RIM_H: f64 = 420.0;
const CITY_HUB_R: f64 = 240.0;
const CITY_BAND: f64 = 118.0;
const CITY_ROAD: f64 = 22.0;
/// The avenue along local `+fwd` is a runway instead of a street.
const RUNWAY_HALF_W: f64 = 40.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StructureKind {
    /// Flagship terminal: large open flight decks at both ends.
    Terminal,
    Station,
    MoonCity,
}

#[derive(Clone, Debug)]
pub struct Structure {
    pub kind: StructureKind,
    pub on_moon: bool,
    /// Relative to the centre of the body it is anchored to.
    pub center: DVec3,
    pub right: DVec3,
    pub up: DVec3,
    pub fwd: DVec3,
    /// Bounding radius of mesh and colliders.
    pub radius: f64,
    pub bay_half_len: f64,
    pub neon: [f32; 3],
    seed: i32,
}

/// Upright box, rotated about local `up`.
#[derive(Clone, Copy, Debug)]
pub struct Solid {
    x: f64,
    z: f64,
    hx: f64,
    hz: f64,
    sin: f64,
    cos: f64,
    y0: f64,
    y1: f64,
}

#[derive(Default)]
pub struct StructureGeo {
    /// Prop vertex format, relative to the structure centre in world axes.
    pub verts: Vec<f32>,
    pub indices: Vec<u32>,
    solids: Vec<Solid>,
    buckets: HashMap<(i32, i32), Vec<u32>>,
}

const BUCKET: f64 = 64.0;
/// Colliders are findable this far outside their footprint.
const REACH: f64 = 6.0;

impl StructureGeo {
    fn add_solid(&mut self, x: f64, z: f64, hx: f64, hz: f64, yaw: f64, y0: f64, y1: f64) {
        let (sin, cos) = yaw.sin_cos();
        let ex = hx * cos.abs() + hz * sin.abs() + REACH;
        let ez = hx * sin.abs() + hz * cos.abs() + REACH;
        let id = self.solids.len() as u32;
        self.solids.push(Solid { x, z, hx, hz, sin, cos, y0, y1 });
        let k = |v: f64| (v / BUCKET).floor() as i32;
        for bz in k(z - ez)..=k(z + ez) {
            for bx in k(x - ex)..=k(x + ex) {
                self.buckets.entry((bx, bz)).or_default().push(id);
            }
        }
    }

    fn near(&self, p: DVec3) -> impl Iterator<Item = (&Solid, f64, f64)> + '_ {
        let key = ((p.x / BUCKET).floor() as i32, (p.z / BUCKET).floor() as i32);
        self.buckets.get(&key).into_iter().flatten().map(move |&i| {
            let s = &self.solids[i as usize];
            let (dx, dz) = (p.x - s.x, p.z - s.z);
            (s, dx * s.cos + dz * s.sin, dz * s.cos - dx * s.sin)
        })
    }

    /// Highest walkable top at or below `y_ref` (plus a small step), in local metres.
    fn deck(&self, p: DVec3, y_ref: f64) -> Option<f64> {
        self.near(p)
            .filter(|(s, u, v)| u.abs() <= s.hx && v.abs() <= s.hz && s.y1 <= y_ref + 1.5)
            .map(|(s, _, _)| s.y1)
            .reduce(f64::max)
    }

    /// Push a sphere out of the first box it touches: `(push, normal)` in local axes.
    fn push_out(&self, p: DVec3, r: f64, with_floors: bool) -> Option<(DVec3, DVec3)> {
        for (s, u, v) in self.near(p) {
            // A deck underfoot is ground, not a wall
            if p.y + r * 0.5 < s.y0 || p.y - r * 0.5 > s.y1 || (!with_floors && s.y1 <= p.y + 0.35) {
                continue;
            }
            let (pu, pv) = (s.hx + r - u.abs(), s.hz + r - v.abs());
            if pu <= 0.0 || pv <= 0.0 {
                continue;
            }
            let (up, down) = (s.y1 + r - p.y, p.y - (s.y0 - r));
            let side = pu.min(pv);
            if with_floors && up.min(down) < side {
                let n = DVec3::new(0.0, if up < down { 1.0 } else { -1.0 }, 0.0);
                return Some((n.scale(up.min(down).max(0.0)), n));
            }
            let (nu, nv) = if pu < pv { (u.signum(), 0.0) } else { (0.0, v.signum()) };
            let n = DVec3::new(nu * s.cos - nv * s.sin, 0.0, nu * s.sin + nv * s.cos);
            return Some((n.scale(side), n));
        }
        None
    }
}

/// Stateless pseudo-random stream keyed by the structure seed.
#[derive(Clone, Copy)]
struct Rng(i32);
impl Rng {
    fn at(self, i: i32, j: i32) -> f64 {
        hash3a(i, j, 17, self.0)
    }
}

const NEON: [[f32; 3]; 6] = [
    [0.05, 0.80, 1.00],
    [1.00, 0.10, 0.52],
    [1.00, 0.48, 0.08],
    [0.52, 0.20, 1.00],
    [0.12, 1.00, 0.58],
    [1.00, 0.82, 0.30],
];
const HULLS: [[f32; 3]; 6] = [
    [0.62, 0.64, 0.67],
    [0.30, 0.33, 0.38],
    [0.66, 0.58, 0.48],
    [0.36, 0.44, 0.52],
    [0.52, 0.34, 0.28],
    [0.74, 0.74, 0.72],
];

fn tangent_frame(up: DVec3, yaw: f64) -> (DVec3, DVec3) {
    let ref_a = if up.y.abs() < 0.92 { DVec3::Y } else { DVec3::X };
    let e = ref_a.cross(up).normalize();
    let n = up.cross(e).normalize();
    let fwd = n.scale(yaw.cos()).add(e.scale(yaw.sin())).normalize();
    (fwd.cross(up).normalize(), fwd)
}

/// `(direction, floor altitude above the lunar datum)` of each crater city.
pub fn moon_cities() -> &'static [(DVec3, f64)] {
    static C: OnceLock<Vec<(DVec3, f64)>> = OnceLock::new();
    C.get_or_init(|| {
        // The first two are where the automatic voyage arrives, one per sunlit hemisphere
        [(0.28, 0.452, 0.847), (0.28, 0.452, -0.847), (0.80, -0.35, 0.48), (-0.62, 0.30, -0.72), (0.10, -0.86, -0.50)]
            .iter()
            .map(|&(x, y, z)| {
                let d = DVec3::new(x, y, z).normalize();
                (d, moon_height_natural(d.x, d.y, d.z, 0.0) - 260.0)
            })
            .collect()
    })
}

/// Reshape natural lunar terrain into the flat floor and raised rim of a city crater.
pub fn carve_city_crater(x: f64, y: f64, z: f64, natural: f64) -> f64 {
    let d = DVec3::new(x, y, z);
    for &(c, floor) in moon_cities() {
        let t = d.dist(c) * R_MOON / CITY_R;
        if t < 2.0 {
            let wall = floor + CITY_RIM_H * smoothstep(1.0, 1.30, t);
            // Slumped terraces on the inner wall
            let terrace = 16.0 * (t * 60.0).sin() * smoothstep(1.03, 1.10, t) * (1.0 - smoothstep(1.22, 1.30, t));
            let w = smoothstep(1.32, 2.0, t);
            return (wall + terrace) * (1.0 - w) + natural * w;
        }
    }
    natural
}

/// All structures of the Earth–Moon system: cities first, then the terminal, then the stations.
pub fn all_structures() -> &'static [Structure] {
    static S: OnceLock<Vec<Structure>> = OnceLock::new();
    S.get_or_init(|| {
        let mut out = Vec::new();
        for (i, &(d, floor)) in moon_cities().iter().enumerate() {
            let (right, fwd) = tangent_frame(d, 1.1 + i as f64 * 1.7);
            out.push(Structure {
                kind: StructureKind::MoonCity,
                on_moon: true,
                center: d.scale(R_MOON + floor),
                right,
                up: d,
                fwd,
                radius: CITY_R + 700.0,
                bay_half_len: 0.0,
                neon: NEON[i % 6],
                seed: 7100 + i as i32,
            });
        }
        for i in 0..(NUM_EARTH_STATIONS + NUM_CISLUNAR_STATIONS + NUM_LUNAR_STATIONS) {
            let r = Rng(9000 + i as i32);
            let terminal = i == 0;
            // Even spread over the sphere (Fibonacci lattice) with jitter
            let y = 1.0 - 2.0 * ((i as f64 * 0.618_034 + 0.30 * r.at(0, 1)).fract());
            let a = i as f64 * 2.399_963 + r.at(0, 2);
            let h = (1.0 - y * y).max(0.0).sqrt();
            let on_moon = i >= NUM_EARTH_STATIONS + NUM_CISLUNAR_STATIONS;
            let (dir, dist) = if terminal {
                // Above the coast where the game starts
                let (la, lo) = (60.5f64.to_radians(), 193.0f64.to_radians());
                (DVec3::new(la.cos() * lo.cos(), la.sin(), la.cos() * lo.sin()), R_EARTH + 420_000.0)
            } else if on_moon {
                (DVec3::new(h * a.cos(), y, h * a.sin()), R_MOON + 60_000.0 + 500_000.0 * r.at(0, 3).powi(2))
            } else if i < NUM_EARTH_STATIONS {
                (DVec3::new(h * a.cos(), y, h * a.sin()), R_EARTH + 320_000.0 + 1_800_000.0 * r.at(0, 3).powi(2))
            } else {
                // Way-points strung along the transfer corridor (the Moon starts out on the -X side)
                let k = (i - NUM_EARTH_STATIONS) as f64 / (NUM_CISLUNAR_STATIONS - 1) as f64;
                let off = |j| (r.at(0, j) - 0.5) * 0.10;
                (DVec3::new(-1.0, off(4), off(5)), 30.0e6 + 260.0e6 * k)
            };
            let up = dir.normalize();
            let (right, fwd) = tangent_frame(up, TAU * r.at(0, 6));
            let bay_half_len = if terminal { 230.0 } else { 160.0 + 90.0 * r.at(0, 7) };
            out.push(Structure {
                kind: if terminal { StructureKind::Terminal } else { StructureKind::Station },
                on_moon,
                center: up.scale(dist),
                right,
                up,
                fwd,
                radius: 1150.0,
                bay_half_len,
                neon: NEON[(r.at(0, 8) * 6.0) as usize % 6],
                seed: 9000 + i as i32,
            });
        }
        out
    })
}

impl Structure {
    pub fn center_abs(&self, moon_center: DVec3) -> DVec3 {
        if self.on_moon { moon_center.add(self.center) } else { self.center }
    }

    fn to_local(&self, rel: DVec3) -> DVec3 {
        DVec3::new(rel.dot(self.right), rel.dot(self.up), rel.dot(self.fwd))
    }

    fn to_world(&self, l: DVec3) -> DVec3 {
        self.right.scale(l.x).add(self.up.scale(l.y)).add(self.fwd.scale(l.z))
    }

    /// Where a visitor should appear, and the direction to look: lined up with the bay, or above the rim.
    pub fn approach(&self) -> (DVec3, DVec3) {
        match self.kind {
            StructureKind::MoonCity => (
                self.center.add(self.to_world(DVec3::new(900.0, 1150.0, -3900.0))),
                self.to_world(DVec3::new(-0.20, -0.30, 1.0)).normalize(),
            ),
            _ => (
                self.center.add(self.to_world(DVec3::new(0.0, 22.0, -1500.0))),
                self.fwd,
            ),
        }
    }

    pub fn label(&self) -> String {
        let n = self.seed % 100;
        match self.kind {
            StructureKind::MoonCity => format!("月面都市 {}", ["ルナ・ネオン", "ツクヨミ", "静海", "カグヤ", "南極環"][n as usize % 5]),
            StructureKind::Terminal => "軌道ターミナル".to_string(),
            StructureKind::Station => {
                const A: [&str; 8] = ["ヴェガ", "オリオン", "スバル", "アルタイル", "カペラ", "シリウス", "リゲル", "ミラ"];
                format!("{}基地 {:02}", A[n as usize % 8], n)
            }
        }
    }

    /// Generate mesh and colliders. Deterministic for a given structure.
    pub fn build(&self) -> StructureGeo {
        let mut g = StructureGeo::default();
        match self.kind {
            StructureKind::MoonCity => self.build_city(&mut g),
            _ => self.build_station(&mut g),
        }
        g
    }

    /// Mesh builder whose origin sits at local `(x, y, z)`, turned by `yaw` about `up`.
    fn at<'a>(&self, g: &'a mut StructureGeo, lights: &'a mut Vec<[f32; 4]>, p: DVec3, yaw: f64) -> LmBuilder<'a> {
        let (s, c) = yaw.sin_cos();
        LmBuilder {
            verts: &mut g.verts,
            indices: &mut g.indices,
            lights,
            origin: self.to_world(p),
            right: self.right.scale(c).add(self.fwd.scale(s)),
            up: self.up,
            fwd: self.fwd.scale(c).sub(self.right.scale(s)),
        }
    }

    // ------------------------------------------------------------------ stations

    fn build_station(&self, g: &mut StructureGeo) {
        let r = Rng(self.seed);
        let terminal = self.kind == StructureKind::Terminal;
        let (w, h, l) = (BAY_HALF_W, BAY_H, self.bay_half_len);
        let yc = h * 0.5;
        let neon = self.neon;
        let neon2 = NEON[(r.at(1, 0) * 6.0) as usize % 6];
        let hull = if terminal { HULLS[5] } else { HULLS[(r.at(1, 1) * 6.0) as usize % 6] };
        let shade = |k: f64| hull.map(|c| (c as f64 * k) as f32);
        let accent = neon2.map(|c| c * 0.42 + 0.05);
        let mut lights = Vec::new();

        // --- Hull: a faceted body of revolution around the bay axis ---
        // Families: 0 ringed, 1 tall diamond, 2 broad manta, 3 pod cluster
        let family = if terminal { 0 } else { self.seed % 4 };
        let n = match family {
            1 => 4,
            _ if terminal => 8,
            _ => [4, 6, 6, 8, 10, 16][(r.at(1, 2) * 6.0) as usize % 6],
        };
        // Half a step puts flat faces on top; the diamond stands on its edge instead
        let phase = if family == 1 { 0.0 } else { 0.5 };
        let sx = if family == 2 { 1.45 + 0.5 * r.at(1, 6) } else { 1.0 };
        let step = TAU / n as f64;
        let ca = (step * 0.5).cos();
        let r_min = 92.0 / ca;
        let r_max = r_min + if terminal { 70.0 } else { 40.0 + 170.0 * r.at(1, 3) };
        let profile = if terminal { 2 } else { (r.at(1, 4) * 5.0) as usize % 5 };
        const K: usize = 9;
        let stations: Vec<(f64, f64)> = (0..K)
            .map(|k| {
                let t = k as f64 / (K - 1) as f64 * 2.0 - 1.0;
                let f = match profile {
                    0 => (1.0 - t * t).max(0.0).sqrt(),
                    1 => 1.0 - t.abs(),
                    2 => if k % 4 == 1 || k % 4 == 2 { 1.0 } else { 0.45 },
                    3 => t * t,
                    _ => r.at(2, (k as i32 - 4).abs()),
                };
                (t * l, r_min + (r_max - r_min) * f)
            })
            .collect();
        {
            let mut b = self.at(g, &mut lights, DVec3::ZERO, 0.0);
            let ring = |b: &LmBuilder, i: usize, (z, rad): (f64, f64)| {
                let a = (i as f64 + phase) * step;
                b.pt(sx * rad * a.sin(), yc - rad * a.cos(), z)
            };
            for (k, s) in stations.windows(2).enumerate() {
                for i in 0..n {
                    let (p0, p1) = (ring(&b, i, s[0]), ring(&b, i + 1, s[0]));
                    let (q0, q1) = (ring(&b, i, s[1]), ring(&b, i + 1, s[1]));
                    let mid = p0.add(p1).add(q0).add(q1).scale(0.25).sub(b.pt(0.0, yc, (s[0].0 + s[1].0) * 0.5));
                    let mut nr = q1.sub(p0).cross(q0.sub(p1)).normalize();
                    if nr.dot(mid) < 0.0 {
                        nr = nr.neg();
                    }
                    let tone = r.at(3 + k as i32, i as i32);
                    let col = if tone > 0.86 { accent } else { shade(0.72 + 0.34 * tone) };
                    b.push_quad(p0, p1, q1, q0, nr, col, mat::HULL);
                }
            }
            // End caps: polygon outline joined to the rectangular bay mouth
            let (ow, oh) = (w + 5.0, yc + 5.0);
            let mut angles: Vec<f64> = (0..n).map(|i| (i as f64 + phase) * step).collect();
            let corner = ow.atan2(oh);
            angles.extend([corner, TAU * 0.5 - corner, TAU * 0.5 + corner, TAU - corner]);
            angles.extend((0..8).map(|i| i as f64 * TAU / 8.0));
            angles.sort_by(f64::total_cmp);
            angles.push(angles[0] + TAU);
            for (z, rad) in [stations[0], stations[K - 1]] {
                let outer = |a: f64| {
                    let d = a - ((a / step - phase + 0.5).round() + phase - 0.5) * step;
                    let q = rad * ca / d.cos();
                    (sx * q * a.sin(), yc - q * a.cos())
                };
                let inner = |a: f64| {
                    let (s, c) = a.sin_cos();
                    let q = (ow / s.abs().max(1e-9)).min(oh / c.abs().max(1e-9));
                    (q * s, yc - q * c)
                };
                let nz = b.fwd.scale(z.signum());
                for a in angles.windows(2).filter(|a| a[1] - a[0] > 1e-6) {
                    let p = [outer(a[0]), outer(a[1]), inner(a[1]), inner(a[0])].map(|(x, y)| b.pt(x, y, z));
                    b.push_quad(p[0], p[1], p[2], p[3], nz, shade(0.80), mat::HULL);
                }
                // Glowing mouth: what you aim for on approach
                let zf = z + z.signum() * 0.8;
                for (x0, x1, y0, y1) in [(-ow, ow, h, h + 3.0), (-ow, -w, 0.0, h), (w, ow, 0.0, h)] {
                    b.add_box(x0, x1, y0, y1, zf - 0.8, zf + 0.8, neon, mat::GLOW);
                }
            }
            // Light piping along facet edges
            let loops: &[usize] = if r.at(1, 5) < 0.5 { &[2, 6] } else { &[4] };
            for &k in loops {
                for i in 0..n {
                    let e = |i: usize| {
                        let a = (i as f64 + phase) * step;
                        [sx * (stations[k].1 + 1.0) * a.sin(), yc - (stations[k].1 + 1.0) * a.cos(), stations[k].0]
                    };
                    b.add_strut(e(i), e(i + 1), 1.0, neon2, mat::GLOW);
                }
            }
            // Greebles: machinery blocks half sunk into the facets
            for i in 0..70 {
                let q = |j| r.at(100 + i, j);
                let face = ((q(0) * n as f64).floor() + phase + 0.5) * step;
                let z = (q(1) * 2.0 - 1.0) * l * 0.92;
                let k = (((z / l + 1.0) * 0.5 * (K - 1) as f64) as usize).min(K - 2);
                let f = (z - stations[k].0) / (stations[k + 1].0 - stations[k].0);
                let rad = (stations[k].1 + (stations[k + 1].1 - stations[k].1) * f) * ca;
                let side = (q(2) - 0.5) * rad * 0.7 * (step * 0.5).tan();
                let (x, y) = (sx * (rad * face.sin() + side * face.cos()), yc - rad * face.cos() + side * face.sin());
                let (sx, sy, sz) = (3.0 + 9.0 * q(3), 2.0 + 6.0 * q(4), 4.0 + 18.0 * q(5));
                b.add_box(x - sx, x + sx, y - sy, y + sy, z - sz, z + sz, shade(0.45 + 0.5 * q(6)), mat::HULL);
            }
        }
        let inr = stations.iter().map(|s| s.1).sum::<f64>() / K as f64 * ca;
        for s in [-1.0, 1.0] {
            g.add_solid(s * (w + inr * sx) * 0.5, 0.0, (inr * sx - w) * 0.5, l, 0.0, yc - inr * 0.6, yc + inr * 0.6);
        }
        g.add_solid(0.0, 0.0, inr * 0.7, l, 0.0, h, yc + inr);

        self.station_bay(g, r, neon, neon2, if terminal { 240.0 } else { 80.0 }, terminal);
        self.station_extras(g, r, neon, neon2, hull, inr, r_max * sx, family, terminal);
    }

    /// The flight deck running straight through the hull, plus open aprons at both ends.
    fn station_bay(&self, g: &mut StructureGeo, r: Rng, neon: [f32; 3], neon2: [f32; 3], apron: f64, terminal: bool) {
        let (w, h, l) = (BAY_HALF_W, BAY_H, self.bay_half_len);
        let end = l + apron;
        let floor = [0.13, 0.14, 0.16];
        let wall = [0.30, 0.32, 0.36];
        let dark = [0.10, 0.11, 0.13];
        let white = [0.80, 0.90, 1.00];
        let mut lights = Vec::new();
        let mut ships = Vec::new();
        {
            let mut b = self.at(g, &mut lights, DVec3::ZERO, 0.0);
            b.add_box(-w, w, -7.0, 0.0, -end, end, floor, mat::INTERIOR);
            for s in [-1.0, 1.0] {
                let (x0, x1) = if s < 0.0 { (-w - 3.0, -w) } else { (w, w + 3.0) };
                b.add_box(x0, x1, 0.0, h, -l, l, wall, mat::INTERIOR);
                // Ceiling light strips, mezzanine and its rail
                b.add_box(s * 30.0 - 1.2, s * 30.0 + 1.2, h - 0.9, h - 0.3, -l + 4.0, l - 4.0, white, mat::GLOW);
                let (m0, m1) = if s < 0.0 { (-w, -w + 7.0) } else { (w - 7.0, w) };
                b.add_box(m0, m1, 11.0, 12.0, -l + 6.0, l - 6.0, dark, mat::INTERIOR);
                let e = s * (w - 7.0);
                b.add_box(e - 0.15, e + 0.15, 12.0, 13.1, -l + 6.0, l - 6.0, neon2, mat::GLOW);
            }
            b.add_box(-w, w, h, h + 3.0, -l, l, dark, mat::INTERIOR);

            // Frames every 40 m carry vertical lights; the wall between them alternates lounges and signs
            let bays = (2.0 * l / 40.0).floor() as i32;
            for i in 0..=bays {
                let z = -20.0 * bays as f64 + 40.0 * i as f64;
                for s in [-1.0f64, 1.0] {
                    let x = s * (w - 1.3);
                    b.add_box(x - 1.3, x + 1.3, 0.0, h, z - 1.6, z + 1.6, dark, mat::INTERIOR);
                    let xi = s * (w - 2.7);
                    b.add_box(xi - 0.15, xi + 0.15, 1.5, h - 4.0, z - 0.35, z + 0.35, neon, mat::GLOW);
                    if i == bays {
                        continue;
                    }
                    let zc = z + 20.0;
                    let q = r.at(200 + i, s as i32 + 2);
                    let xs = s * (w - 0.25);
                    let nrm = b.right.scale(-s);
                    if q < 0.5 {
                        for y in [16.0, 24.0] {
                            b.add_box(xs - 0.2, xs + 0.2, y, y + 5.0, zc - 14.0, zc + 14.0, [0.95, 0.62, 0.30], mat::GLOW);
                        }
                    } else {
                        let s1 = crate::signs::Sign::new(crate::interior::Facility::Market, crate::signs::Place::Screen, 0, true, [r.at(300 + i, s as i32) * 0.6, 0.0, r.at(301 + i, 5)]);
                        let len = s1.chars();
                        let half = (3.2 * len).min(15.0);
                        let (id, look) = s1.code(true);
                        b.add_panel(s * (w - 0.5), zc, 17.0, 17.0 + 2.0 * half / len, nrm, half, id, look);
                    }
                    // Cargo stacked under the mezzanine
                    for c in 0..3 {
                        let qc = r.at(400 + i * 4 + c, s as i32 + 3);
                        if qc < 0.55 {
                            let (x, zz) = (s * (w - 4.0), zc - 10.0 + 9.0 * c as f64);
                            let col = [[0.72, 0.30, 0.10], [0.16, 0.38, 0.56], [0.58, 0.55, 0.50]][(qc * 5.4) as usize % 3];
                            b.add_box(x - 1.6, x + 1.6, 0.0, 2.8 + if qc < 0.2 { 2.8 } else { 0.0 }, zz - 3.4, zz + 3.4, col, mat::INTERIOR);
                        }
                    }
                }
                for s in [-1.0f64, 1.0] {
                    ships.push((s * 36.0, z + 20.0, r.at(500 + i, s as i32)));
                }
            }

            // Runway lighting
            let m = (end / 12.0) as i32;
            for i in -m..=m {
                let z = i as f64 * 12.0;
                for x in [-17.0, 17.0] {
                    b.add_box(x - 0.35, x + 0.35, 0.0, 0.16, z - 1.4, z + 1.4, neon, mat::GLOW);
                }
                if i % 2 == 0 {
                    b.add_box(-0.4, 0.4, 0.0, 0.06, z - 3.5, z + 3.5, white.map(|c| c * 0.5), mat::GLOW);
                }
            }
            for s in [-1.0, 1.0] {
                for k in 0..8 {
                    let x = -14.0 + 4.0 * k as f64;
                    b.add_box(x - 1.0, x + 1.0, 0.0, 0.06, s * (end - 24.0) - 9.0, s * (end - 24.0) + 9.0, [0.8, 0.8, 0.8], mat::HULL);
                }
                b.add_box(-w, w, -0.8, 0.25, s * end - 0.6, s * end + 0.6, [1.0, 0.18, 0.08], mat::GLOW);
                // Holographic approach gates
                for k in 1..=4 {
                    let z = s * (end + 130.0 * k as f64);
                    let e = |i: usize| {
                        let a = (i as f64 + 0.5) * TAU / 6.0;
                        [62.0 * a.sin(), 24.0 - 40.0 * a.cos(), z]
                    };
                    for i in 0..6 {
                        b.add_strut(e(i), e(i + 1), 0.45, neon, mat::GLOW);
                    }
                }
            }
            if terminal {
                // Wide open-air decks with their own pads and control towers
                for s in [-1.0f64, 1.0] {
                    let (z0, z1) = if s > 0.0 { (l + 14.0, end) } else { (-end, -l - 14.0) };
                    for sx in [-1.0f64, 1.0] {
                        let (x0, x1) = if sx > 0.0 { (w, 170.0) } else { (-170.0, -w) };
                        b.add_box(x0, x1, -7.0, 0.0, z0, z1, floor, mat::INTERIOR);
                        b.add_box(sx * 170.0 - 0.6, sx * 170.0 + 0.6, -0.8, 0.3, z0, z1, neon2, mat::GLOW);
                        for k in 0..3 {
                            ships.push((sx * 118.0, s * (l + 60.0 + 66.0 * k as f64), r.at(600 + k, (s * 2.0 + sx) as i32)));
                        }
                    }
                }
                b.add_frustum(150.0, l + 40.0, 0.0, 46.0, 7.0, 5.0, 8, [0.5, 0.52, 0.55], mat::HULL, false);
                b.add_frustum(150.0, l + 40.0, 46.0, 55.0, 9.0, 13.0, 8, [1.0, 0.72, 0.38], mat::GLOW, false);
                b.add_frustum(150.0, l + 40.0, 55.0, 58.0, 14.0, 10.0, 8, [0.5, 0.52, 0.55], mat::HULL, true);
            }
            // Landing pads: glowing double ring
            for &(x, z, q) in &ships {
                let col = if q < 0.45 { [1.0, 0.45, 0.10] } else { [0.15, 1.0, 0.55] };
                for (ra, wd) in [(13.0, 0.7), (8.5, 0.35)] {
                    for i in 0..20 {
                        let p = |i: i32, rr: f64| {
                            let a = i as f64 * TAU / 20.0;
                            b.pt(x + rr * a.cos(), 0.08, z + rr * a.sin())
                        };
                        let (p0, p1, p2, p3) = (p(i, ra), p(i + 1, ra), p(i + 1, ra + wd), p(i, ra + wd));
                        let up = b.up;
                        b.push_quad(p0, p1, p2, p3, up, col, mat::GLOW);
                    }
                }
            }
        }
        g.add_solid(0.0, 0.0, w, end, 0.0, -7.0, 0.0);
        for s in [-1.0, 1.0] {
            g.add_solid(s * (w + 1.5), 0.0, 1.5, l, 0.0, 0.0, h);
            if terminal {
                g.add_solid(0.0, s * (l + 0.5 * apron + 7.0), 170.0, 0.5 * apron - 7.0, 0.0, -7.0, 0.0);
            }
        }
        if terminal {
            g.add_solid(150.0, l + 40.0, 7.0, 7.0, 0.0, 0.0, 58.0);
        }
        for (i, &(x, z, q)) in ships.iter().enumerate() {
            if q < 0.45 {
                let col = HULLS[(q * 13.0) as usize % 6];
                let yaw = if x > 0.0 { TAU * 0.25 } else { -TAU * 0.25 } + (r.at(700, i as i32) - 0.5) * 0.4;
                let mut b = self.at(g, &mut lights, DVec3::new(x, 0.0, z), yaw);
                parked_ship(&mut b, 0.8 + 0.5 * r.at(701, i as i32), col, neon2, r.at(702, i as i32));
                g.add_solid(x, z, 5.0, 8.0, yaw, 0.0, 4.0);
            }
        }
    }

    /// Rings, solar wings, spires and docking arms that give each station its silhouette.
    #[allow(clippy::too_many_arguments)]
    fn station_extras(
        &self, g: &mut StructureGeo, r: Rng, neon: [f32; 3], neon2: [f32; 3], hull: [f32; 3], inr: f64, r_max: f64, family: i32, terminal: bool,
    ) {
        let l = self.bay_half_len;
        let yc = BAY_H * 0.5;
        let dim = hull.map(|c| c * 0.62);
        let mut lights = Vec::new();
        let mut b = self.at(g, &mut lights, DVec3::ZERO, 0.0);
        let rings = match family {
            _ if terminal => 2,
            0 => 1 + (r.at(20, 0) * 2.0) as i32,
            2 => (r.at(20, 0) < 0.3) as i32,
            _ => 0,
        };
        // Full wheel, polygonal frame, or a wheel broken into arcs
        let wheel = if terminal { 0 } else { (r.at(20, 3) * 3.0) as usize };
        if family == 3 {
            // Satellite habitats on booms, each a faceted double cone
            let pods = 4 + 2 * (r.at(60, 0) * 2.0) as i32;
            for i in 0..pods {
                let a = (i as f64 + 0.5) * TAU / pods as f64;
                let d = inr + 230.0 + 90.0 * r.at(61, i);
                let (x, y, z) = (d * a.sin(), yc - d * a.cos(), (r.at(62, i) - 0.5) * l);
                b.add_strut([inr * 0.7 * a.sin(), yc - inr * 0.7 * a.cos(), z], [x, y, z], 4.5, dim, mat::HULL);
                let (pr, ph) = (46.0 + 34.0 * r.at(63, i), 40.0 + 50.0 * r.at(64, i));
                let sides = [5, 6, 8][(r.at(20, 4) * 3.0) as usize % 3];
                b.add_frustum(x, z, y - ph, y - 5.0, pr * 0.25, pr, sides, dim, mat::HULL, true);
                b.add_frustum(x, z, y - 5.0, y + 5.0, pr + 2.0, pr + 2.0, sides, neon, mat::GLOW, true);
                b.add_frustum(x, z, y + 5.0, y + ph, pr, pr * 0.25, sides, hull, mat::HULL, true);
            }
        }
        for k in 0..rings {
            let rr = (r_max * (1.45 + 0.5 * r.at(21, k)) + 40.0).min(820.0);
            let z = if rings == 2 { (k as f64 * 2.0 - 1.0) * l * 0.55 } else { 0.0 };
            let (hw, th) = (9.0 + 9.0 * r.at(22, k), 7.0 + 5.0 * r.at(23, k));
            let nseg: usize = if wheel == 1 { 8 } else { 48 };
            let p = |i: usize, rad: f64, dz: f64| {
                let a = i as f64 * TAU / nseg as f64;
                [rad * a.sin(), yc - rad * a.cos(), z + dz]
            };
            for i in 0..nseg {
                if wheel == 2 && i % 12 >= 9 {
                    continue;
                }
                let am = (i as f64 + 0.5) * TAU / nseg as f64;
                let out = b.right.scale(am.sin()).sub(b.up.scale(am.cos()));
                let q = |b: &LmBuilder, i, rad, dz| {
                    let v = p(i, rad, dz);
                    b.pt(v[0], v[1], v[2])
                };
                let f = b.fwd;
                let col = if i % 6 == 0 { neon2.map(|c| c * 0.4 + 0.05) } else { hull };
                for (ra, rb, za, zb, nr) in [
                    (rr + th, rr + th, -hw, hw, out),
                    (rr - th, rr - th, -hw, hw, out.neg()),
                    (rr - th, rr + th, hw, hw, f),
                    (rr - th, rr + th, -hw, -hw, f.neg()),
                ] {
                    let v = [q(&b, i, ra, za), q(&b, i + 1, ra, za), q(&b, i + 1, rb, zb), q(&b, i, rb, zb)];
                    b.push_quad(v[0], v[1], v[2], v[3], nr, col, mat::HULL);
                }
                for dz in [-hw, hw] {
                    b.add_strut(p(i, rr - th, dz), p(i + 1, rr - th, dz), 0.8, neon, mat::GLOW);
                }
            }
            // Spokes stay clear of the bay axis
            for i in 0..(4 + 2 * (r.at(24, k) * 2.0) as usize) {
                let a = (i as f64 + 0.5) * TAU / (4 + 2 * (r.at(24, k) * 2.0) as usize) as f64;
                let at = |rad: f64| [rad * a.sin(), yc - rad * a.cos(), z];
                b.add_strut(at(inr * 0.9), at(rr), 3.6, dim, mat::HULL);
            }
        }
        if terminal || family == 2 || r.at(20, 1) < 0.35 {
            let z = -l * 0.72;
            let span = 5;
            for s in [-1.0f64, 1.0] {
                let reach = r_max + 60.0 + 52.0 * span as f64;
                b.add_strut([s * inr * 0.9, yc, z], [s * reach, yc, z], 2.6, dim, mat::HULL);
                for i in 0..span {
                    let x = s * (r_max + 60.0 + 52.0 * i as f64);
                    for d in [-1.0, 1.0] {
                        let (z0, z1) = (z + d * 8.0, z + d * 118.0);
                        b.add_box(x - 22.0, x + 22.0, yc - 0.5, yc + 0.5, z0.min(z1), z0.max(z1), [0.03, 0.06, 0.16], mat::SOLAR);
                    }
                }
                b.add_box(s * reach - 2.0, s * reach + 2.0, yc - 2.0, yc + 2.0, z - 2.0, z + 2.0, [1.0, 0.08, 0.05], mat::BEACON);
            }
        }
        for s in [1.0f64, -1.0] {
            if !terminal && r.at(25, s as i32) < 0.3 {
                continue;
            }
            // Stacked tower; the lower one hangs like a pendant
            let mut y = yc + s * (inr - 6.0);
            let mut rad = 34.0 + 26.0 * r.at(26, s as i32);
            for k in 0..5 {
                let hgt = (22.0 + 46.0 * r.at(27 + k, s as i32)) * if family == 1 { 1.7 } else { 1.0 };
                let r2 = rad * (0.62 + 0.3 * r.at(37 + k, s as i32));
                let (y0, y1, r0, r1) = if s > 0.0 { (y, y + hgt, rad, r2) } else { (y - hgt, y, r2, rad) };
                b.add_frustum(0.0, 0.0, y0, y1, r0, r1, 8, if k % 2 == 0 { hull } else { dim }, mat::HULL, true);
                b.add_frustum(0.0, 0.0, y1 - 1.2, y1 + 0.4, r1 + 1.0, r1 + 1.0, 8, neon, mat::GLOW, true);
                y += s * hgt;
                rad = r2;
            }
            b.add_strut([0.0, y, 0.0], [0.0, y + s * 90.0, 0.0], 1.1, dim, mat::HULL);
            b.add_box(-2.0, 2.0, y + s * 90.0 - 2.0, y + s * 90.0 + 2.0, -2.0, 2.0, [1.0, 0.08, 0.05], mat::BEACON);
        }
        // Docking arms with freighters moored alongside
        let arms = if terminal { 4 } else { (r.at(20, 2) * 4.0) as i32 };
        for i in 0..arms {
            let s = if i % 2 == 0 { 1.0 } else { -1.0 };
            let (y, z) = (yc + if i < 2 { -inr * 0.55 } else { inr * 0.55 }, l * 0.35);
            let x = s * (inr + 150.0);
            b.add_strut([s * inr * 0.7, y, z], [x, y, z], 4.0, dim, mat::HULL);
            b.add_box(x - 7.0, x + 7.0, y - 7.0, y + 7.0, z - 7.0, z + 7.0, hull, mat::HULL);
            let col = HULLS[(r.at(50, i) * 6.0) as usize % 6];
            let sz = 60.0 + 50.0 * r.at(51, i);
            b.add_box(x - 11.0, x + 11.0, y + 10.0, y + 28.0, z - sz, z + sz * 0.7, col, mat::HULL);
            for k in 0..4 {
                let zz = z - sz + 12.0 + k as f64 * sz * 0.36;
                b.add_box(x - 16.0, x + 16.0, y + 7.0, y + 31.0, zz, zz + sz * 0.24, if k % 2 == 0 { dim } else { col }, mat::HULL);
            }
            b.add_box(x - 8.0, x + 8.0, y + 13.0, y + 25.0, z - sz - 1.5, z - sz, [0.35, 0.70, 1.0], mat::GLOW);
        }
    }

    // ------------------------------------------------------------------ lunar city

    fn build_city(&self, g: &mut StructureGeo) {
        let r = Rng(self.seed);
        let mut lights = Vec::new();
        // The floor follows the Moon's curvature
        let drop = |x: f64, z: f64| -(x * x + z * z) / (2.0 * R_MOON);
        {
            let mut b = self.at(g, &mut lights, DVec3::ZERO, 0.0);
            let (nr, na) = (24, 96);
            let up = b.up;
            for i in 0..nr {
                let (r0, r1) = (CITY_R * i as f64 / nr as f64, CITY_R * (i + 1) as f64 / nr as f64);
                for j in 0..na {
                    let p = |b: &LmBuilder, rad: f64, j: i32| {
                        let a = j as f64 * TAU / na as f64;
                        let (x, z) = (rad * a.sin(), rad * a.cos());
                        b.pt(x, drop(x, z) + 0.4, z)
                    };
                    let q = [p(&b, r0, j), p(&b, r0, j + 1), p(&b, r1, j + 1), p(&b, r1, j)];
                    b.push_quad(q[0], q[1], q[2], q[3], up, [0.12, 0.125, 0.14], mat::CITY_FLOOR);
                }
            }
            // Central spire: stepped tower wrapped in light, crowned by a mast
            let mut y = 0.0;
            let mut rad = 92.0;
            for k in 0..9 {
                let hgt = 74.0 - 3.0 * k as f64;
                let r1 = rad * 0.84;
                b.add_frustum(0.0, 0.0, y, y + hgt, rad, r1, 12, [0.42, 0.46, 0.54], mat::FACADE, true);
                b.add_frustum(0.0, 0.0, y + hgt - 2.0, y + hgt + 0.6, r1 + 2.5, r1 + 2.5, 12, if k % 2 == 0 { self.neon } else { NEON[0] }, mat::GLOW, true);
                y += hgt;
                rad = r1 * 0.94;
            }
            b.add_strut([0.0, y, 0.0], [0.0, y + 170.0, 0.0], 2.0, [0.5, 0.5, 0.55], mat::HULL);
            b.add_box(-3.0, 3.0, y + 168.0, y + 174.0, -3.0, 3.0, [1.0, 0.08, 0.05], mat::BEACON);
            // Elevated transit loop over a ring road
            let rr = CITY_HUB_R + 9.0 * CITY_BAND + CITY_ROAD * 0.5;
            for i in 0..144 {
                let at = |i: i32, y: f64| {
                    let a = i as f64 * TAU / 144.0;
                    let (x, z) = (rr * a.sin(), rr * a.cos());
                    [x, drop(x, z) + y, z]
                };
                b.add_strut(at(i, 44.0), at(i + 1, 44.0), 2.4, [0.55, 0.57, 0.62], mat::HULL);
                b.add_strut(at(i, 41.0), at(i + 1, 41.0), 0.5, self.neon, mat::GLOW);
                if i % 3 == 1 {
                    b.add_strut(at(i, 0.0), at(i, 42.0), 1.3, [0.35, 0.37, 0.42], mat::HULL);
                }
            }
        }
        g.add_solid(0.0, 0.0, 74.0, 74.0, 0.0, -2.0, 74.0);
        g.add_solid(0.0, 0.0, 40.0, 40.0, 0.0, 0.0, 600.0);

        let bands = ((CITY_R - 130.0 - CITY_HUB_R) / CITY_BAND) as i32;
        for k in 0..bands {
            let rin = CITY_HUB_R + k as f64 * CITY_BAND + CITY_ROAD;
            let depth = CITY_BAND - CITY_ROAD;
            let rmid = rin + depth * 0.5;
            let blocks = city_blocks(rmid);
            for j in 0..blocks {
                let q = |c: i32| r.at(1000 + k * 512 + j, c);
                let a0 = j as f64 * TAU / blocks as f64;
                let half_street = |on: bool| if on { 13.0 } else { 6.0 };
                let per = blocks / 12;
                let (sa, sb) = (half_street(j % per == 0), half_street((j + 1) % per == 0));
                let arc = TAU * rmid / blocks as f64 - sa - sb;
                let mid = a0 + (sa + arc * 0.5) / rmid;
                let falloff = 1.0 - (rmid / CITY_R).powf(0.75);
                let place = |along: f64, out: f64| {
                    let a = mid + along / rmid;
                    let rad = rmid + out;
                    (rad * a.sin(), rad * a.cos(), a)
                };
                let clear = |x: f64, z: f64, m: f64| z < 0.0 || x.abs() > RUNWAY_HALF_W + m;

                if q(0) < 0.10 && k > 1 {
                    // Pressurised garden dome
                    let rad = (depth.min(arc) * 0.5 - 3.0).min(44.0);
                    let (x, z, a) = place(0.0, 0.0);
                    if clear(x, z, rad) {
                        let mut b = self.at(g, &mut lights, DVec3::new(x, drop(x, z), z), a);
                        b.add_frustum(0.0, 0.0, 0.0, 3.0, rad + 2.0, rad + 1.0, 20, [0.6, 0.62, 0.66], mat::HULL, false);
                        b.add_frustum(0.0, 0.0, 3.0, 3.6, rad + 1.2, rad + 1.2, 20, self.neon, mat::GLOW, false);
                        b.add_frustum(0.0, 0.0, 0.0, 1.2, rad, rad, 16, [0.05, 0.16, 0.05], mat::INTERIOR, true);
                        for t in 0..12 {
                            let (ta, tr) = (q(20 + t) * TAU, rad * 0.8 * q(40 + t).sqrt());
                            let th = 5.0 + 9.0 * q(60 + t);
                            b.add_frustum(tr * ta.cos(), tr * ta.sin(), 1.0, th, 3.4, 0.4, 5, [0.05, 0.26, 0.09], mat::INTERIOR, false);
                        }
                        for s in 0..6 {
                            let (e0, e1) = (s as f64 * TAU / 24.0, (s + 1) as f64 * TAU / 24.0);
                            b.add_frustum(0.0, 0.0, 3.0 + rad * 0.8 * e0.sin(), 3.0 + rad * 0.8 * e1.sin(),
                                rad * e0.cos(), (rad * e1.cos()).max(0.05), 20, [0.45, 0.75, 0.95], mat::GLASS, false);
                        }
                        g.add_solid(x, z, rad * 0.72, rad * 0.72, a, -2.0, 3.0 + rad * 0.7);
                    }
                    continue;
                }
                let cols = ((arc / 44.0).round() as i32).max(1);
                for c in 0..cols {
                    for row in 0..2 {
                        let s = |n: i32| r.at(5000 + k * 512 + j, 16 * (c * 2 + row) + n);
                        if s(0) < 0.05 {
                            continue;
                        }
                        let lot = (arc / cols as f64, depth * 0.5);
                        let (x, z, a) = place((c as f64 + 0.5) * lot.0 - arc * 0.5, (row as f64 - 0.5) * lot.1);
                        let (hx, hz) = (lot.0 * (0.34 + 0.12 * s(1)), lot.1 * (0.34 + 0.11 * s(2)));
                        if !clear(x, z, hx.hypot(hz)) {
                            continue;
                        }
                        let mut hgt = 14.0 + (26.0 + 210.0 * falloff) * (0.18 + 0.95 * s(3).powi(2));
                        if s(4) > 0.965 {
                            hgt = hgt * 1.5 + 60.0;
                        }
                        let tone = 0.62 + 0.38 * s(5);
                        let col = [[0.50, 0.54, 0.62], [0.36, 0.42, 0.52], [0.60, 0.58, 0.56]][(s(6) * 3.0) as usize % 3]
                            .map(|v: f64| (v * tone) as f32);
                        let y = drop(x, z);
                        let mut b = self.at(g, &mut lights, DVec3::new(x, y, z), a);
                        let step = if hgt > 48.0 { hgt * (0.45 + 0.35 * s(7)) } else { hgt };
                        tower(&mut b, hx, hz, -1.0, step, col, mat::FACADE);
                        if step < hgt {
                            tower(&mut b, hx * 0.70, hz * 0.70, step, hgt, col, mat::FACADE);
                            if s(8) < 0.5 {
                                let t = NEON[(s(9) * 6.0) as usize % 6];
                                tower(&mut b, hx + 0.5, hz + 0.5, step - 1.6, step + 0.4, t, mat::GLOW);
                            }
                        }
                        if hgt > 150.0 {
                            tower(&mut b, 0.7, 0.7, hgt, hgt + 34.0, [0.4, 0.4, 0.45], mat::HULL);
                            tower(&mut b, 1.5, 1.5, hgt + 33.0, hgt + 36.0, [1.0, 0.08, 0.05], mat::BEACON);
                        }
                        g.add_solid(x, z, hx, hz, a, y - 1.0, y + step);
                        if step < hgt {
                            g.add_solid(x, z, hx * 0.70, hz * 0.70, a, y + step, y + hgt);
                        }
                    }
                }
            }
        }
        // Ring of pylons along the foot of the crater wall
        for i in 0..36 {
            let a = (i as f64 + 0.5) * TAU / 36.0;
            let (x, z) = ((CITY_R - 45.0) * a.sin(), (CITY_R - 45.0) * a.cos());
            let y = drop(x, z);
            let mut b = self.at(g, &mut lights, DVec3::new(x, y, z), a);
            b.add_frustum(0.0, 0.0, -2.0, 96.0, 15.0, 6.0, 6, [0.45, 0.48, 0.55], mat::HULL, true);
            for yy in [30.0, 62.0, 94.0] {
                b.add_frustum(0.0, 0.0, yy, yy + 2.0, 16.0 - yy * 0.09, 16.0 - yy * 0.09, 6, self.neon, mat::GLOW, true);
            }
            b.add_box(-1.5, 1.5, 98.0, 101.0, -1.5, 1.5, [1.0, 0.08, 0.05], mat::BEACON);
            g.add_solid(x, z, 10.0, 10.0, a, y - 2.0, y + 96.0);
        }
        // Spaceport beside the runway threshold
        for i in 0..8 {
            let (x, z) = (if i % 2 == 0 { -30.0 } else { 30.0 }, CITY_R - 420.0 + 48.0 * (i / 2) as f64);
            let mut b = self.at(g, &mut lights, DVec3::new(x, drop(x, z) + 0.4, z), if i % 2 == 0 { -1.57 } else { 1.57 });
            if r.at(900, i) < 0.6 {
                parked_ship(&mut b, 0.9, HULLS[i as usize % 6], self.neon, r.at(901, i));
            }
        }
        // The paved floor itself, for wheels and landing gear (slabs small enough to track the curvature)
        let slab = 130.0;
        let m = (CITY_R / slab).ceil() as i32;
        for iz in -m..=m {
            for ix in -m..=m {
                let (x, z) = (ix as f64 * slab, iz as f64 * slab);
                if x.hypot(z) < CITY_R + slab {
                    let y = drop(x, z) + 0.4;
                    g.add_solid(x, z, slab * 0.5, slab * 0.5, 0.0, y - 30.0, y);
                }
            }
        }
    }
}

/// Blocks around a ring of radius `r`: a multiple of the 12 radial avenues. Mirrored in `structure_fs`.
fn city_blocks(r: f64) -> i32 {
    12 << ((TAU * r / 12.0 / 100.0).log2().floor().max(0.0) as i32)
}

/// Box without a bottom face.
fn tower(b: &mut LmBuilder<'_>, hx: f64, hz: f64, y0: f64, y1: f64, col: [f32; 3], m: f32) {
    let c = [(-hx, -hz), (hx, -hz), (hx, hz), (-hx, hz)];
    let n = [b.fwd.neg(), b.right, b.fwd, b.right.neg()];
    for i in 0..4 {
        let (p, q) = (c[i], c[(i + 1) % 4]);
        let v = [b.pt(p.0, y0, p.1), b.pt(q.0, y0, q.1), b.pt(q.0, y1, q.1), b.pt(p.0, y1, p.1)];
        b.push_quad(v[0], v[1], v[2], v[3], n[i], col, m);
    }
    let v = c.map(|(x, z)| b.pt(x, y1, z));
    let up = b.up;
    b.push_quad(v[0], v[1], v[2], v[3], up, col, m);
}

/// Small spacecraft standing on its skids, nose along local `+fwd`.
fn parked_ship(b: &mut LmBuilder<'_>, k: f64, col: [f32; 3], glow: [f32; 3], shape: f64) {
    let dark = col.map(|c| c * 0.4);
    let mut bx = |x0: f64, x1: f64, y0: f64, y1: f64, z0: f64, z1: f64, c: [f32; 3], m: f32| {
        b.add_box(x0 * k, x1 * k, y0 * k, y1 * k, z0 * k, z1 * k, c, m);
    };
    bx(-1.6, 1.6, 1.4, 3.6, -5.5, 4.0, col, mat::HULL);
    bx(-1.0, 1.0, 1.6, 3.0, 4.0, 8.0, col, mat::HULL);
    bx(-0.9, 0.9, 3.0, 4.1, 0.5, 4.6, [0.10, 0.45, 0.60], mat::GLOW);
    let span = 4.0 + 4.0 * shape;
    for s in [-1.0f64, 1.0] {
        let (a, c) = (s * 1.6, s * span);
        bx(a.min(c), a.max(c), 2.0, 2.5, -5.0, 0.0, dark, mat::HULL);
        let e = s * (span * if shape > 0.5 { 1.0 } else { 0.55 });
        bx(e - 0.8, e + 0.8, 1.3, 3.1, -7.0, 1.2, col, mat::HULL);
        bx(e - 0.6, e + 0.6, 1.5, 2.9, -7.2, -7.0, glow, mat::GLOW);
        bx(s * 1.3 - 0.2, s * 1.3 + 0.2, 0.0, 1.5, -3.5, 3.0, dark, mat::HULL);
    }
    if shape > 0.35 {
        bx(-0.25, 0.25, 3.6, 6.2, -5.5, -2.8, dark, mat::HULL);
    }
}

/// Colliders of whatever structures are close enough to touch.
#[derive(Default)]
pub struct StructureWorld {
    loaded: RefCell<Vec<(usize, Rc<StructureGeo>)>>,
}

impl StructureWorld {
    /// Keep colliders loaded around `pos`. Returns metres to the nearest structure's bounding sphere.
    pub fn update(&self, pos: DVec3, moon_center: DVec3) -> f64 {
        let mut best = f64::INFINITY;
        let mut l = self.loaded.borrow_mut();
        for (i, s) in all_structures().iter().enumerate() {
            let d = pos.dist(s.center_abs(moon_center)) - s.radius;
            best = best.min(d);
            let have = l.iter().position(|e| e.0 == i);
            if d < 2_500.0 && have.is_none() {
                let mut g = s.build();
                g.verts = Vec::new();
                g.indices = Vec::new();
                l.push((i, Rc::new(g)));
            } else if d > 9_000.0 {
                if let Some(k) = have {
                    l.swap_remove(k);
                }
            }
        }
        best
    }

    /// Run `f` on each loaded structure containing `p`, with `p` in its local frame.
    fn find<T>(&self, p: DVec3, moon_center: DVec3, f: impl Fn(&Structure, &StructureGeo, DVec3) -> Option<T>) -> Option<T> {
        self.loaded.borrow().iter().find_map(|(i, g)| {
            let s = &all_structures()[*i];
            let rel = p.sub(s.center_abs(moon_center));
            if rel.len() > s.radius { None } else { f(s, g, s.to_local(rel)) }
        })
    }

    /// Deck under `p`, as an altitude over the current body, if there is one at or below `ref_alt`.
    pub fn surface(&self, p: DVec3, ref_alt: f64, on_moon: bool, moon_center: DVec3) -> Option<SurfaceHit> {
        let (c, pr) = if on_moon { (moon_center, R_MOON) } else { (DVec3::ZERO, R_EARTH) };
        let alt = p.sub(c).len() - pr;
        self.find(p, moon_center, |s, g, l| {
            let y = g.deck(l, l.y + ref_alt - alt)?;
            Some(SurfaceHit {
                height_m: p.add(s.up.scale(y - l.y)).sub(c).len() - pr,
                is_road: true,
                is_bridge: false,
                ceiling_m: None,
                grip_mu: 1.05,
            })
        })
    }

    /// Keep a sphere of radius `r` outside walls (and floors / ceilings if `with_floors`): `(push, normal)`.
    pub fn push_out(&self, p: DVec3, r: f64, with_floors: bool, moon_center: DVec3) -> Option<(DVec3, DVec3)> {
        self.find(p, moon_center, |s, g, l| {
            let (d, n) = g.push_out(l, r, with_floors)?;
            Some((s.to_world(d), s.to_world(n)))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stations_are_varied_finite_and_have_a_clear_runway() {
        let mut sizes = std::collections::HashSet::new();
        for s in all_structures().iter().filter(|s| s.kind != StructureKind::MoonCity) {
            let g = s.build();
            assert!(g.verts.iter().all(|v| v.is_finite()));
            assert!(g.verts.len() / 10 < 60_000, "{} verts", g.verts.len() / 10);
            assert!(g.verts.chunks(10).all(|v| (v[0].hypot(v[1]).hypot(v[2]) as f64) < s.radius));
            sizes.insert(g.verts.len());
            // The whole centreline is solid deck with nothing in the way
            let end = s.bay_half_len + 70.0;
            for i in 0..200 {
                let z = -end + 2.0 * end * i as f64 / 199.0;
                assert_eq!(g.deck(DVec3::new(0.0, 5.0, z), 5.0), Some(0.0), "{} z={z}", s.label());
                assert!(g.push_out(DVec3::new(0.0, 5.0, z), 4.0, true).is_none(), "{} z={z}", s.label());
            }
            // ...and the side walls are not passable
            assert!(g.push_out(DVec3::new(BAY_HALF_W - 1.0, 5.0, 3.0), 3.0, false).is_some());
        }
        assert!(sizes.len() > 40, "only {} distinct stations", sizes.len());
    }

    #[test]
    fn moon_city_sits_on_a_flat_crater_floor_inside_a_rim() {
        for s in all_structures().iter().filter(|s| s.kind == StructureKind::MoonCity) {
            let h = |x: f64, z: f64| {
                let d = s.center.add(s.to_world(DVec3::new(x, 0.0, z))).normalize();
                crate::moon::moon_height(d.x, d.y, d.z, 0.0)
            };
            let floor = s.center.len() - R_MOON;
            for (x, z) in [(0.0, 0.0), (1500.0, 900.0), (-2500.0, 0.0)] {
                assert!((h(x, z) - floor).abs() < 0.05, "floor off by {}", h(x, z) - floor);
            }
            assert!(h(0.0, CITY_R * 1.3) - floor > 380.0);
            let g = s.build();
            assert!(g.solids.len() > 3000, "{} solids", g.solids.len());
            assert!(g.verts.len() / 10 < 400_000, "{} verts", g.verts.len() / 10);
            // Runway avenue is clear from the threshold to the inner city
            for i in 0..100 {
                let z = 800.0 + 1700.0 * i as f64 / 99.0;
                let y = -z * z / (2.0 * R_MOON);
                assert!(g.push_out(DVec3::new(0.0, y + 4.0, z), 4.0, false).is_none(), "z={z}");
            }
        }
    }
}
