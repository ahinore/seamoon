//! Fly-in megastructures away from Earth's streets: procedurally generated space stations with a
//! through-going quay (`sky_harbour`), and the settlements on the Moon (`moon_city`).
//!
//! Every structure has a local frame `(right, up, fwd)`, `up` being the radial direction of the body it is
//! anchored to, so the ordinary gravity / landing-gear / tire code works unchanged on its decks.
//! `Structure` is a cheap description; [`Structure::build`] generates mesh and colliders on approach.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::f64::consts::TAU;
use std::rc::Rc;
use std::sync::OnceLock;

use crate::habitat::Venue;
use crate::landmarks::LmBuilder;
use crate::math::DVec3;
use crate::moon::{moon_height, R_MOON};
use crate::moon_city::moon_sites;
use crate::moon_orbit::{moon_position_at_angle, MOON_PHASE0};
use crate::noise::hash3a;
use crate::road_net::SurfaceHit;
use crate::sky_harbour::LAMPS;
use crate::terrain::R_EARTH;

/// Surface materials, decoded by `structure_fs` (stored in the emission slot of the prop vertex format).
pub(crate) mod mat {
    pub const HULL: f32 = 0.0;
    pub const INTERIOR: f32 = 1.0;
    /// Still water of a basin, level.
    pub const POND: f32 = 1.25;
    pub const GLOW: f32 = 2.0;
    /// Ground of concrete slabs.
    pub const PAVING: f32 = 3.0;
    pub const FACADE: f32 = 4.0;
    pub const GLASS: f32 = 5.0;
    pub const SOLAR: f32 = 6.0;
    /// Cells whose frames are modelled.
    pub const CELLS: f32 = 6.25;
    pub const CITY_FLOOR: f32 = 7.0;
    pub const BEACON: f32 = 8.0;
    /// Glass whose frame is modelled.
    pub const GLASS_PLAIN: f32 = 9.0;
    pub const ROCK: f32 = 10.0;
    /// Loose soil, dug and tipped: no craters in it.
    pub const SPOIL: f32 = 10.3;
    /// Foliage: the shader cuts leaves, or needles, out of the sheets.
    pub const LEAF: f32 = 10.4375;
    pub const NEEDLE: f32 = 10.46875;
    /// Smooth paint, wood or cloth.
    pub const PAINT: f32 = 11.0;
    /// The same as sheet metal with ridges, and as crinkled foil. Only the shader tells them apart.
    pub const CORRUGATED: f32 = 11.25;
    pub const FOIL: f32 = 11.4375;
    /// Polished metal.
    pub const MIRROR: f32 = 11.625;
    /// Walls and furniture of a lit room, shelves full of things, and floors.
    pub const ROOM: f32 = 12.0;
    pub const GOODS: f32 = 13.0;
    pub const ROOM_FLOOR: f32 = 14.0;
    /// Old stone with lines in it that glow. Below zero any of these drifts around the middle of a ruin.
    pub const RUNES: f32 = 15.0;
    pub const CRYSTAL: f32 = 5.5;
    /// This and above: signs, see `Sign::code`.
    pub const TEXT: f32 = 16.0;
}

pub const NUM_EARTH_STATIONS: usize = 24;
pub const NUM_CISLUNAR_STATIONS: usize = 14;
pub const NUM_LUNAR_STATIONS: usize = 14;

/// Half-width and height of every landing bay; its half-length varies.
pub const BAY_HALF_W: f64 = 62.0;
pub const BAY_H: f64 = 48.0;

pub(crate) const CITY_HUB_R: f64 = 240.0;
pub(crate) const CITY_BAND: f64 = 118.0;
pub(crate) const CITY_ROAD: f64 = 22.0;
/// The avenue along local `+fwd` is a runway instead of a street.
pub(crate) const RUNWAY_HALF_W: f64 = 40.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StructureKind {
    /// Flagship terminal: large open flight decks at both ends.
    Terminal,
    Station,
    MoonCity,
    /// On the coast of the Earth.
    Spaceport,
    /// See `ruins`; not one of [`all_structures`].
    Ruin,
}

/// What a station or a settlement on the Moon looks like.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Form {
    Terminal,
    Jellyfish,
    Nautilus,
    Lighthouse,
    Sailer,
    Coral,
    Isle,
    Wheel,
    Cylinders,
    Asteroid,
    Yard,
    Petals,
    Crater,
    Domes,
    Shaft,
    Mine,
    Port,
    Spaceport,
    Ruin,
}

impl Form {
    pub fn label(self) -> &'static str {
        match self {
            Form::Terminal => "大型ターミナル",
            Form::Jellyfish => "くらげ型",
            Form::Nautilus => "オウムガイ型",
            Form::Lighthouse => "灯台型",
            Form::Sailer => "帆船型",
            Form::Coral => "珊瑚型",
            Form::Isle => "浮島型",
            Form::Wheel => "水車型",
            Form::Cylinders => "円筒コロニー",
            Form::Asteroid => "小惑星基地",
            Form::Yard => "造船所",
            Form::Petals => "睡蓮型",
            Form::Crater => "クレーター都市",
            Form::Domes => "ドーム都市",
            Form::Shaft => "縦穴都市",
            Form::Mine => "採掘都市",
            Form::Port => "宇宙港",
            Form::Spaceport => "地上宇宙港",
            Form::Ruin => "遺跡",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Structure {
    pub kind: StructureKind,
    pub form: Form,
    pub on_moon: bool,
    /// Relative to the centre of the body it is anchored to.
    pub center: DVec3,
    pub right: DVec3,
    pub up: DVec3,
    pub fwd: DVec3,
    /// Bounding radius of mesh and colliders.
    pub radius: f64,
    pub bay_half_len: f64,
    /// Radius of the level ground of a city.
    pub flat: f64,
    pub neon: [f32; 3],
    pub(crate) seed: i32,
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
    /// Round places with air to breathe in a settlement on the Moon: `x, z, radius`.
    pub(crate) air: Vec<[f64; 3]>,
    /// Houses, ways and berths.
    pub venue: Venue,
    /// Smooth ground that belongs to it.
    pub(crate) relief: Option<crate::ruins::Relief>,
    /// Mesh of what drifts around the middle.
    pub drift: (Vec<f32>, Vec<u32>),
}

const BUCKET: f64 = 64.0;
/// Colliders are findable this far outside their footprint.
const REACH: f64 = 6.0;

impl StructureGeo {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add_solid(&mut self, x: f64, z: f64, hx: f64, hz: f64, yaw: f64, y0: f64, y1: f64) {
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
            .chain(self.relief.as_ref().and_then(|r| r.at(p.x, p.z)))
            .reduce(f64::max)
    }

    /// Underside of the lowest thing above the head of somebody whose feet are at `y`.
    fn ceiling(&self, p: DVec3, y: f64) -> Option<f64> {
        self.near(p).filter(|(s, u, v)| u.abs() <= s.hx && v.abs() <= s.hz && s.y0 > y + 1.0 && s.y0 < y + 9.0).map(|(s, _, _)| s.y0).reduce(f64::min)
    }

    /// Is there air to breathe at this place of a settlement on the Moon?
    pub fn airy(&self, p: [f64; 3]) -> bool {
        self.air.iter().any(|a| (p[0] - a[0]).hypot(p[2] - a[1]) < a[2])
    }

    /// Ground under somebody's feet.
    pub fn ground(&self, p: [f64; 3]) -> Option<f64> {
        self.deck(DVec3::new(p[0], p[1], p[2]), p[1] - 0.9)
    }

    /// Ways with room for two next to each other.
    pub fn wide_ways(&self) -> std::collections::HashSet<(u32, u32)> {
        let mut out = std::collections::HashSet::new();
        for (a, n) in self.venue.nodes.iter().enumerate() {
            for &b in n.to.iter().filter(|&&b| b as usize > a) {
                let q = self.venue.nodes[b as usize].p;
                let l = (q[0] - n.p[0]).hypot(q[2] - n.p[2]);
                let k = (l / 0.8).ceil().max(1.0) as i32;
                let free = l > 2.0 && (0..=k).all(|i| {
                    let t = i as f64 / k as f64;
                    let c: [f64; 3] = std::array::from_fn(|j| n.p[j] + (q[j] - n.p[j]) * t);
                    self.push_out(DVec3::new(c[0], c[1] + 0.95, c[2]), 1.15, false).is_none()
                });
                if free {
                    out.insert((a as u32, b));
                }
            }
        }
        out
    }

    /// Find out which of the ways can be walked.
    fn settle_venue(&mut self, open: &dyn Fn([f64; 3]) -> bool) {
        let mut v = std::mem::take(&mut self.venue);
        let at = |p: [f64; 3], up: f64| DVec3::new(p[0], p[1] + up, p[2]);
        v.settle(&|p| self.deck(at(p, 0.0), p[1] - 1.0), &|p| self.push_out(at(p, 0.95), 0.30, false).is_some(), open);
        self.venue = v;
    }

    /// Push a sphere out of the first box it touches: `(push, normal)` in local axes.
    pub(crate) fn push_out(&self, p: DVec3, r: f64, with_floors: bool) -> Option<(DVec3, DVec3)> {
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
pub(crate) struct Rng(pub(crate) i32);
impl Rng {
    pub(crate) fn at(self, i: i32, j: i32) -> f64 {
        hash3a(i, j, 17, self.0)
    }
}

pub(crate) const NEON: [[f32; 3]; 6] = [
    [0.05, 0.80, 1.00],
    [1.00, 0.10, 0.52],
    [1.00, 0.48, 0.08],
    [0.52, 0.20, 1.00],
    [0.12, 1.00, 0.58],
    [1.00, 0.82, 0.30],
];
pub(crate) const HULLS: [[f32; 3]; 6] = [
    [0.62, 0.64, 0.67],
    [0.30, 0.33, 0.38],
    [0.66, 0.58, 0.48],
    [0.36, 0.44, 0.52],
    [0.52, 0.34, 0.28],
    [0.74, 0.74, 0.72],
];

pub(crate) fn tangent_frame(up: DVec3, yaw: f64) -> (DVec3, DVec3) {
    let ref_a = if up.y.abs() < 0.92 { DVec3::Y } else { DVec3::X };
    let e = ref_a.cross(up).normalize();
    let n = up.cross(e).normalize();
    let fwd = n.scale(yaw.cos()).add(e.scale(yaw.sin())).normalize();
    (fwd.cross(up).normalize(), fwd)
}

/// All structures of the Earth–Moon system: cities first, then the terminal, then the stations.
pub fn all_structures() -> &'static [Structure] {
    static S: OnceLock<Vec<Structure>> = OnceLock::new();
    S.get_or_init(|| {
        let mut out = Vec::new();
        for (i, s) in moon_sites().iter().enumerate() {
            let (right, fwd) = tangent_frame(s.dir, 1.1 + i as f64 * 1.7);
            out.push(Structure {
                kind: StructureKind::MoonCity,
                form: s.form,
                on_moon: true,
                center: s.dir.scale(R_MOON + s.floor),
                right,
                up: s.dir,
                fwd,
                radius: s.r + 700.0,
                bay_half_len: 0.0,
                flat: s.r,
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
            const FORMS: [Form; 11] = [
                Form::Wheel, Form::Jellyfish, Form::Lighthouse, Form::Isle, Form::Sailer, Form::Nautilus, Form::Coral, Form::Petals, Form::Asteroid,
                Form::Cylinders, Form::Yard,
            ];
            // The last two on the way to the Moon share its orbit, a sixth of a turn ahead and behind
            let lagrange = (i + 2).checked_sub(NUM_EARTH_STATIONS + NUM_CISLUNAR_STATIONS).filter(|k| *k < 2);
            let form = if terminal { Form::Terminal } else if lagrange.is_some() { Form::Cylinders } else { FORMS[i % 11] };
            let (dir, dist) = if let Some(k) = lagrange {
                let p = moon_position_at_angle(MOON_PHASE0 + if k == 0 { TAU / 6.0 } else { -TAU / 6.0 });
                (p, p.len())
            } else if terminal {
                // Above the coast where the game starts
                let (la, lo) = (60.5f64.to_radians(), 193.0f64.to_radians());
                (DVec3::new(la.cos() * lo.cos(), la.sin(), la.cos() * lo.sin()), R_EARTH + 420_000.0)
            } else if on_moon {
                (DVec3::new(h * a.cos(), y, h * a.sin()), R_MOON + 60_000.0 + 500_000.0 * r.at(0, 3).powi(2))
            } else if i < NUM_EARTH_STATIONS {
                (DVec3::new(h * a.cos(), y, h * a.sin()), R_EARTH + 320_000.0 + 1_800_000.0 * r.at(0, 3).powi(2))
            } else {
                // Way-points strung along the transfer corridor (the Moon starts out on the -X side)
                let k = (i - NUM_EARTH_STATIONS) as f64 / (NUM_CISLUNAR_STATIONS - 3) as f64;
                let off = |j| (r.at(0, j) - 0.5) * 0.10;
                (DVec3::new(-1.0, off(4), off(5)), 30.0e6 + 260.0e6 * k)
            };
            let up = dir.normalize();
            let (right, fwd) = tangent_frame(up, TAU * r.at(0, 6));
            let bay_half_len = if terminal { 230.0 } else { 160.0 + 90.0 * r.at(0, 7) };
            out.push(Structure {
                form,
                kind: if terminal { StructureKind::Terminal } else { StructureKind::Station },
                on_moon,
                center: up.scale(dist),
                right,
                up,
                fwd,
                radius: match form {
                    Form::Wheel => 1500.0,
                    Form::Cylinders => 1450.0,
                    Form::Petals => 1300.0,
                    _ => 1150.0,
                },
                bay_half_len,
                flat: 0.0,
                neon: LAMPS[(r.at(0, 8) * 5.0) as usize % 5],
                seed: 9000 + i as i32,
            });
        }
        out.extend(crate::spaceport::structures());
        out
    })
}

impl Structure {
    /// Floating in space, with a bay to fly into.
    pub fn afloat(&self) -> bool {
        matches!(self.kind, StructureKind::Terminal | StructureKind::Station)
    }

    pub fn axes(&self) -> (DVec3, DVec3, DVec3) {
        (self.right, self.up, self.fwd)
    }

    pub fn center_abs(&self, moon_center: DVec3) -> DVec3 {
        if self.on_moon { moon_center.add(self.center) } else { self.center }
    }

    pub fn to_local(&self, rel: DVec3) -> DVec3 {
        DVec3::new(rel.dot(self.right), rel.dot(self.up), rel.dot(self.fwd))
    }

    pub fn to_world(&self, l: DVec3) -> DVec3 {
        self.right.scale(l.x).add(self.up.scale(l.y)).add(self.fwd.scale(l.z))
    }

    /// Where a visitor should appear, and the direction to look: lined up with the bay, or above the edge of the town.
    pub fn approach(&self) -> (DVec3, DVec3) {
        if self.kind == StructureKind::Spaceport {
            let p = self.center.add(self.to_world(DVec3::new(-150.0, 66.0, -175.0)));
            let d = p.normalize();
            let p = d.scale(p.len().max(R_EARTH + crate::terrain::terrain_height(d.x, d.y, d.z, 0.0) + 45.0));
            return (p, self.center.add(self.to_world(DVec3::new(0.0, 6.0, 8.0))).sub(p).normalize());
        }
        if self.kind != StructureKind::MoonCity {
            return (self.center.add(self.to_world(DVec3::new(0.0, 22.0, -self.radius - 350.0))), self.fwd);
        }
        let r = self.flat;
        let (at, high) = match self.form {
            Form::Crater => (DVec3::new(0.35 * r, 0.44 * r, -1.5 * r), 0.10),
            Form::Shaft => (DVec3::new(0.30 * r, 0.62 * r, -0.95 * r), -0.10),
            _ => (DVec3::new(0.30 * r, 0.36 * r, -1.12 * r), 0.0),
        };
        let mut p = self.center.add(self.to_world(at));
        let d = p.normalize();
        p = d.scale(p.len().max(R_MOON + moon_height(d.x, d.y, d.z, 0.0) + 90.0));
        (p, self.center.add(self.up.scale(high * r)).sub(p).normalize())
    }

    pub fn label(&self) -> String {
        let n = (self.seed % 100) as usize;
        const CITIES: [&str; 26] = [
            "ルナ・ネオン", "ツクヨミ", "静海", "カグヤ", "南極環", "いざよい", "アルテミス", "玉兎", "しろがね", "セレーネ", "望月", "ガリレオ", "嫦娥",
            "ケプラー", "有明", "ルミナ", "月影", "ダイアナ", "朔", "ホイヘンス", "桂", "アポロン", "ヘカテ", "十三夜", "クラヴィス", "銀嶺",
        ];
        const STARS: [&str; 24] = [
            "ヴェガ", "オリオン", "スバル", "アルタイル", "カペラ", "シリウス", "リゲル", "ミラ", "デネブ", "スピカ", "アンタレス", "レグルス", "ポラリス",
            "カノープス", "プロキオン", "アルデバラン", "ベテルギウス", "カストル", "ポルックス", "フォーマルハウト", "アケルナル", "ミザール", "アルコル", "エニフ",
        ];
        match self.kind {
            StructureKind::Ruin => String::new(),
            StructureKind::Spaceport => format!("{}宇宙港", crate::spaceport::hub_of(self).name()),
            StructureKind::MoonCity => format!("月面都市 {}", CITIES[n % 26]),
            StructureKind::Terminal => "軌道ターミナル".to_string(),
            StructureKind::Station => match n.checked_sub(NUM_EARTH_STATIONS) {
                None => format!("{}ステーション", STARS[n - 1]),
                Some(12) => "L4コロニー".to_string(),
                Some(13) => "L5コロニー".to_string(),
                Some(k) if k < NUM_CISLUNAR_STATIONS => format!("中継基地 {}", STARS[(k + 5) % 24]),
                Some(k) => format!("月軌道港 {}", STARS[k - NUM_CISLUNAR_STATIONS]),
            },
        }
    }

    /// Where it is: 0 on the Moon, 1 around the Earth, 2 on the way to the Moon, 3 around the Moon, 4 on the Earth.
    pub fn region(&self) -> u8 {
        match (self.kind, self.on_moon) {
            (StructureKind::MoonCity, _) => 0,
            (StructureKind::Spaceport | StructureKind::Ruin, _) => 4,
            (_, true) => 3,
            _ if self.center.len() > 4.0 * R_EARTH => 2,
            _ => 1,
        }
    }

    pub fn population(&self) -> u32 {
        let k = 0.6 + 0.8 * Rng(self.seed).at(77, 0);
        let area = (self.flat / 1000.0).powi(2);
        let n = match self.form {
            Form::Crater => 52_000.0 * area,
            Form::Domes => 9_500.0 * area,
            Form::Shaft => 21_000.0 * area,
            Form::Mine => 1_900.0 * area,
            Form::Port => 6_500.0 * area,
            Form::Cylinders => 88_000.0,
            Form::Wheel => 24_000.0,
            Form::Terminal => 9_000.0,
            Form::Spaceport => 2_400.0,
            Form::Asteroid | Form::Jellyfish => 5_200.0,
            Form::Nautilus => 11_000.0,
            Form::Isle => 3_100.0,
            Form::Yard | Form::Petals => 900.0,
            _ => 2_600.0,
        };
        ((n * k / 100.0).round() * 100.0) as u32
    }

    /// Generate mesh and colliders. Deterministic for a given structure.
    pub fn build(&self) -> StructureGeo {
        let mut g = StructureGeo::default();
        match self.kind {
            StructureKind::MoonCity => self.build_city(&mut g),
            StructureKind::Spaceport => self.build_spaceport(&mut g),
            _ => self.build_station(&mut g),
        }
        if !crate::habitat_shapes::plain() {
            soften(&mut g.verts, self.kind == StructureKind::MoonCity);
        }
        let air = g.air.clone();
        g.settle_venue(&|p| self.kind == StructureKind::MoonCity && !air.iter().any(|a| (p[0] - a[0]).hypot(p[2] - a[1]) < a[2]));
        if self.kind == StructureKind::MoonCity {
            self.pave(&mut g);
        }
        g
    }

    /// Paths and lamps along the ways under the domes.
    fn pave(&self, g: &mut StructureGeo) {
        const HALF: f64 = 1.7;
        let nodes = std::mem::take(&mut g.venue.nodes);
        let mut lights = Vec::new();
        let at = |p: [f64; 3]| DVec3::new(p[0], p[1], p[2]);
        let mut posts: Vec<[f64; 3]> = Vec::new();
        for (i, a) in nodes.iter().enumerate() {
            for b in a.to.iter().filter(|&&k| k as usize > i).map(|&k| &nodes[k as usize]) {
                let (dx, dz) = (b.p[0] - a.p[0], b.p[2] - a.p[2]);
                let l = dx.hypot(dz);
                let mid: [f64; 3] = std::array::from_fn(|k| (a.p[k] + b.p[k]) * 0.5);
                if a.open || b.open || l < 1.6 || [a.p, b.p, mid].iter().any(|&p| g.ceiling(at(p), p[1]).is_some()) {
                    continue;
                }
                let (ux, uz) = (dx / l, dz / l);
                let e = |p: [f64; 3], s: f64, w: f64| [p[0] + ux * s - uz * w, p[1] + 0.035, p[2] + uz * s + ux * w];
                let mut m = self.at(g, &mut lights, DVec3::ZERO, 0.0);
                let q = [e(a.p, -0.7, HALF), e(b.p, 0.7, HALF), e(b.p, 0.7, -HALF), e(a.p, -0.7, -HALF)].map(|p| m.pt(p[0], p[1], p[2]));
                let up = m.up;
                m.push_quad(q[0], q[1], q[2], q[3], up, [0.62, 0.52, 0.44], mat::INTERIOR);
                if l > 7.0 {
                    posts.push(e(mid, 0.0, HALF + 0.9));
                }
            }
        }
        g.venue.nodes = nodes;
        for (i, p) in posts.iter().enumerate() {
            let near = posts[..i].iter().any(|q| (q[0] - p[0]).hypot(q[2] - p[2]) < 24.0);
            if near || !g.airy(*p) || g.push_out(at([p[0], p[1] + 1.0, p[2]]), 0.6, false).is_some() || g.venue.passes(p[0], p[2], 1.9) {
                continue;
            }
            let mut m = self.at(g, &mut lights, DVec3::new(p[0], p[1] - 0.035, p[2]), 0.0);
            if crate::habitat_shapes::plain() {
                m.add_box(-0.07, 0.07, 0.0, 3.4, -0.07, 0.07, [0.20, 0.23, 0.28], mat::PAINT);
                m.add_box(-0.24, 0.24, 3.4, 3.62, -0.24, 0.24, [1.0, 0.84, 0.58], mat::GLOW);
            } else {
                crate::habitat_shapes::lantern(&mut m, [0.12, 0.14, 0.17]);
            }
            g.add_solid(p[0], p[2], 0.09, 0.09, 0.0, p[1], p[1] + 3.6);
        }
    }

    /// Mesh builder whose origin sits at local `(x, y, z)`, turned by `yaw` about `up`.
    pub(crate) fn at<'a>(&self, g: &'a mut StructureGeo, lights: &'a mut Vec<[f32; 4]>, p: DVec3, yaw: f64) -> LmBuilder<'a> {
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

    /// A wheel to live in: houses and gardens stand on the inside of its rim, under a glass roof.
    pub(crate) fn wheel(&self, g: &mut StructureGeo, r: Rng, hull: [f32; 3], inr: f64) {
        let yc = BAY_H * 0.5;
        let dim = hull.map(|c| c * 0.62);
        let mut lights = Vec::new();
        let mut b = self.at(g, &mut lights, DVec3::ZERO, 0.0);
        let rr = 900.0 + 330.0 * r.at(80, 0);
        let (hw, th) = (70.0 + 40.0 * r.at(80, 1), 62.0);
        const M: usize = 72;
        // Each of its cells in so many pieces
        let fine = if crate::habitat_shapes::plain() { 1usize } else { 3 };
        let n = M * fine;
        let p = |i: usize, rad: f64, z: f64| {
            let a = i as f64 * TAU / n as f64;
            [rad * a.sin(), yc - rad * a.cos(), z]
        };
        for i in 0..n {
            let (j, first) = (i / fine, i % fine == 0);
            let am = (i as f64 + 0.5) * TAU / n as f64;
            let out = b.right.scale(am.sin()).sub(b.up.scale(am.cos()));
            let f = b.fwd;
            let town = r.at(81, j as i32 / 6) < 0.6;
            let land = if town { [0.34, 0.34, 0.36] } else { [0.06, 0.20, 0.07] };
            // Cross section: floor outside, slanted walls, glass towards the hub
            let side = |s: f64| out.scale(-0.4).add(f.scale(s)).normalize();
            for (a, c, nr, col, m) in [
                ((rr + th, -hw), (rr + th, hw), out, hull, mat::HULL),
                ((rr + th - 6.0, -hw), (rr + th - 6.0, hw), out.neg(), land, mat::ROCK),
                ((rr + th, hw), (rr + 8.0, hw * 1.18), f, if j % 6 == 0 { self.neon.map(|c| c * 0.4) } else { hull }, mat::HULL),
                ((rr + th, -hw), (rr + 8.0, -hw * 1.18), f.neg(), hull, mat::HULL),
                ((rr + 8.0, hw * 1.18), (rr - 42.0, hw * 0.62), side(1.0), dim, mat::HULL),
                ((rr + 8.0, -hw * 1.18), (rr - 42.0, -hw * 0.62), side(-1.0), dim, mat::HULL),
                ((rr - 42.0, -hw * 0.62), (rr - 42.0, hw * 0.62), out.neg(), [0.45, 0.75, 0.95], mat::GLASS_PLAIN),
            ] {
                let q = [p(i, a.0, a.1), p(i + 1, a.0, a.1), p(i + 1, c.0, c.1), p(i, c.0, c.1)].map(|v| b.pt(v[0], v[1], v[2]));
                b.push_quad(q[0], q[1], q[2], q[3], nr, col, m);
            }
            for z in [-hw * 0.62, hw * 0.62] {
                b.add_strut(p(i, rr - 42.0, z), p(i + 1, rr - 42.0, z), 1.6, self.neon, mat::GLOW);
            }
            if first && j % 3 == 0 {
                b.add_strut(p(i, rr - 42.0, -hw * 0.62), p(i, rr - 42.0, hw * 0.62), 2.2, dim, mat::HULL);
            }
            // Paddles of a water wheel
            if first && j % 3 == 0 {
                let q = [p(i, rr + th - 4.0, -hw), p(i, rr + th - 4.0, hw), p(i, rr + th + 58.0, hw * 1.1), p(i, rr + th + 58.0, -hw * 1.1)].map(|v| b.pt(v[0], v[1], v[2]));
                let n = q[1].sub(q[0]).cross(q[3].sub(q[0])).normalize();
                for n in [n, n.neg()] {
                    b.push_quad(q[0], q[1], q[2], q[3], n, [0.38, 0.24, 0.13], mat::PAINT);
                }
                if fine > 1 {
                    // Frame of the paddle and its stays
                    let e = |r: f64, z: f64| p(i, r, z);
                    for z in [-hw, 0.0, hw] { b.add_strut(e(rr + th - 4.0, z), e(rr + th + 59.0, z * 1.1), 1.3, [0.30, 0.19, 0.11], mat::PAINT); }
                    for r in [14.0, 36.0, 59.0] { b.add_strut(e(rr + th + r, -hw * 1.08), e(rr + th + r, hw * 1.08), 1.0, [0.30, 0.19, 0.11], mat::PAINT); }
                }
            }
            for z in [-hw * 0.8, hw * 0.8] {
                b.add_strut(p(i, rr + th + 46.0, z), p(i + 1, rr + th + 46.0, z), 2.4, [0.80, 0.76, 0.66], mat::PAINT);
            }
            if !first {
                continue;
            }
            // Lit windows in the flanks, houses inside
            for s in [-1.0, 1.0] {
                let q = |rad: f64, k: f64| { let a = (j as f64 + k) * TAU / M as f64; [rad * a.sin(), yc - rad * a.cos(), s * hw * 1.10] };
                b.add_strut(q(rr + 36.0, 0.15), q(rr + 36.0, 0.85), 2.4, if r.at(82, j as i32) < 0.7 { [1.0, 0.74, 0.42] } else { [0.5, 0.8, 1.0] }, mat::GLOW);
            }
            if fine > 1 && !town {
                // Woods between the towns, tops towards the hub
                for k in 0..7 {
                    let s = |n: i32| r.at(700 + j as i32 * 7 + k, n);
                    let (a, z, h) = ((j as f64 + s(0)) * TAU / M as f64, (s(1) - 0.5) * hw * 1.7, 9.0 + 9.0 * s(2));
                    crate::works::turned(&mut b, [(rr + th - 6.0) * a.sin(), yc - (rr + th - 6.0) * a.cos(), z], -0.25 * TAU, a, |b| {
                        crate::monuments::lathe(b, (0.0, 0.0), &[(0.0, 0.7), (h * 0.3, 0.5), (h * 0.32, h * 0.30), (h * 0.55, h * 0.36), (h * 0.85, h * 0.22), (h, 0.05)], 8, (0.0, 0.0), [0.07 + 0.05 * s(3) as f32, 0.20, 0.06], mat::ROCK);
                    });
                }
            }
            if town {
                for k in 0..4 {
                    let s = |n: i32| r.at(300 + j as i32 * 4 + k, n);
                    let (z, w, h) = ((s(0) - 0.5) * hw * 1.5, 6.0 + 7.0 * s(1), 14.0 + 40.0 * s(2));
                    let a = (j as f64 + 0.15 + 0.7 * s(3)) * TAU / M as f64;
                    let at = |rad: f64| [rad * a.sin(), yc - rad * a.cos(), z];
                    let wall = if fine > 1 { [[0.72, 0.69, 0.62], [0.60, 0.42, 0.33], [0.55, 0.56, 0.60], [0.70, 0.60, 0.42]][(s(4) * 4.0) as usize % 4] } else { [0.55, 0.56, 0.60] };
                    b.add_strut(at(rr + th - 6.0), at(rr + th - 6.0 - h), w, wall, mat::FACADE);
                    if fine > 1 {
                        b.add_strut(at(rr + th - 6.0 - h), at(rr + th - 7.0 - h), w + 0.7, [0.34, 0.20, 0.15], mat::PAINT);
                        b.add_strut(at(rr + th - 7.0 - h), at(rr + th - 9.5 - h), w * 0.4, [0.62, 0.64, 0.68], mat::PAINT);
                    }
                }
            }
        }
        let spokes = 4 + 2 * (r.at(80, 2) * 2.0) as usize;
        for i in 0..spokes {
            let a = (i as f64 + 0.5) * TAU / spokes as f64;
            let at = |rad: f64, z: f64| [rad * a.sin(), yc - rad * a.cos(), z];
            b.add_strut(at(inr * 0.9, 0.0), at(rr - 40.0, 0.0), 13.0, hull, mat::HULL);
            for z in [-14.0, 14.0] {
                b.add_strut(at(inr, z), at(rr - 40.0, z), 1.2, self.neon, mat::GLOW);
            }
            for s in [-1.0, 1.0] {
                b.add_strut(at(inr * 0.9, s * self.bay_half_len * 0.8), at(rr * 0.62, 0.0), 3.0, dim, mat::HULL);
            }
        }
    }

    /// Two long cylinders beside the bay, land and windows taking turns, mirrors spread behind them.
    pub(crate) fn cylinders(&self, g: &mut StructureGeo, r: Rng, hull: [f32; 3], inr: f64) {
        let yc = BAY_H * 0.5;
        let dim = hull.map(|c| c * 0.62);
        let mut lights = Vec::new();
        let rad = 210.0 + 60.0 * r.at(80, 0);
        let half = 760.0 + 240.0 * r.at(80, 1);
        let far = inr + rad + 150.0;
        for s in [-1.0f64, 1.0] {
            // Its axis is the axis of the bay; `at` sees it from below
            let mut b = self.at(g, &mut lights, DVec3::ZERO, 0.0);
            const N: usize = 36;
            let turn = r.at(80, 2 + s as i32);
            let p_at = |i: f64, q: f64, z: f64| {
                let a = (i + turn) * TAU / N as f64;
                [s * far + q * a.sin(), yc - q * a.cos(), z]
            };
            let p = |i: usize, q: f64, z: f64| p_at(i as f64, q, z);
            // `(z, radius)` from end to end
            let ends = [(-half - rad * 0.55, rad * 0.12), (-half - rad * 0.42, rad * 0.6), (-half, rad), (half, rad), (half + rad * 0.42, rad * 0.6), (half + rad * 0.55, rad * 0.12)];
            let cuts = 12;
            let mut line = ends[..3].to_vec();
            line.extend((1..cuts).map(|k| (-half + 2.0 * half * k as f64 / cuts as f64, rad)));
            line.extend(&ends[3..]);
            for (k, w) in line.windows(2).enumerate() {
                let middle = (2..2 + cuts).contains(&k);
                for i in 0..N {
                    let window = middle && (i / 6) % 2 == 1;
                    let am = (i as f64 + turn + 0.5) * TAU / N as f64;
                    let out = b.right.scale(am.sin()).sub(b.up.scale(am.cos())).add(b.fwd.scale((w[0].1 - w[1].1) / (w[1].0 - w[0].0))).normalize();
                    let q = [p(i, w[0].1, w[0].0), p(i + 1, w[0].1, w[0].0), p(i + 1, w[1].1, w[1].0), p(i, w[1].1, w[1].0)].map(|v| b.pt(v[0], v[1], v[2]));
                    let tone = 0.75 + 0.35 * r.at(83 + k as i32, i as i32);
                    b.push_quad(q[0], q[1], q[2], q[3], out, hull.map(|c| (c as f64 * tone) as f32), if window { mat::GLASS_PLAIN } else { mat::HULL });
                    if middle {
                        // Seen through the windows: fields, woods and towns on the far side
                        let u = r.at(110 + k as i32, i as i32);
                        let land = if window { [0.30, 0.44, 0.55] } else if u < 0.35 { [0.10, 0.24, 0.08] } else if u < 0.7 { [0.24, 0.28, 0.12] } else { [0.36, 0.34, 0.32] };
                        let q = [p(i, w[0].1 - 6.0, w[0].0), p(i + 1, w[0].1 - 6.0, w[0].0), p(i + 1, w[1].1 - 6.0, w[1].0), p(i, w[1].1 - 6.0, w[1].0)].map(|v| b.pt(v[0], v[1], v[2]));
                        if !window && crate::habitat_shapes::plain() {
                            b.push_quad(q[0], q[1], q[2], q[3], out.neg(), land, mat::ROCK);
                        } else if !window {
                            // Fields, woods, a river along the valley, villages
                            const D: usize = 5;
                            for (x, y) in (0..D).flat_map(|x| (0..D).map(move |y| (x, y))) {
                                let f = |i0: f64, z0: f64| { let v = p_at(i as f64 + i0 / D as f64, w[0].1 - 6.0, w[0].0 + (w[1].0 - w[0].0) * z0 / D as f64); b.pt(v[0], v[1], v[2]) };
                                let (x0, y0) = (x as f64, y as f64);
                                let q = [f(x0, y0), f(x0 + 1.0, y0), f(x0 + 1.0, y0 + 1.0), f(x0, y0 + 1.0)];
                                let (cx, cz) = ((i % 6) as f64 + (x0 + 0.5) / D as f64, k as f64 + (y0 + 0.5) / D as f64);
                                let side = (i / 6) as f64 * 17.0;
                                let wood = crate::noise::fbm3(cx * 0.55 + side, cz * 0.8, s * 3.0, self.seed, 3);
                                let river = (cx - 3.0 - 1.1 * (cz * 0.9 + side).sin()).abs();
                                let tone = 0.85 + 0.3 * r.at(500 + (k * D + y) as i32, (i * D + x) as i32) as f32;
                                let town = r.at(110 + k as i32, i as i32 / 2) > 0.72;
                                let (col, m): ([f32; 3], f32) = if river < 0.10 { ([0.05, 0.16, 0.22], mat::PAINT) } else if river < 0.16 { ([0.42, 0.36, 0.26], mat::ROCK) } else if wood > 0.56 { ([0.045, 0.13, 0.05], mat::ROCK) }
                                    else if town { ([0.27, 0.27, 0.26], mat::PAINT) } else { ([[0.20, 0.27, 0.08], [0.10, 0.25, 0.07], [0.34, 0.29, 0.12], [0.14, 0.21, 0.08]][(r.at(700 + (k * 3 + y / 2) as i32, (i * 3 + x / 2) as i32) * 4.0) as usize % 4], mat::ROCK) };
                                b.push_quad(q[0], q[1], q[2], q[3], out.neg(), col.map(|c| c * tone), m);
                                if town && river > 0.25 && wood <= 0.56 && r.at(900 + (k * D + y) as i32, (i * D + x) as i32) < 0.55 {
                                    let g = |h: f64| p_at(i as f64 + (x0 + 0.5) / D as f64, w[0].1 - 6.0 - h, w[0].0 + (w[1].0 - w[0].0) * (y0 + 0.5) / D as f64);
                                    let h = 7.0 + 26.0 * r.at(901 + (k * D + y) as i32, (i * D + x) as i32).powi(3);
                                    b.add_strut(g(0.0), g(h), 3.0 + 1.6 * tone as f64, [0.62, 0.58, 0.52], mat::FACADE);
                                    b.add_strut(g(h), g(h + 0.9), 4.9, [[0.44, 0.16, 0.10], [0.22, 0.26, 0.32]][(k + x) % 2], mat::PAINT);
                                }
                            }
                        }
                        if window && i % 6 == 3 {
                            b.add_strut(p(i, rad + 1.0, w[0].0), p(i, rad + 1.0, w[1].0), 1.6, dim, mat::HULL);
                        }
                    }
                }
                for i in 0..N {
                    if middle && k % 3 == 2 || k == 2 + cuts {
                        b.add_strut(p(i, rad + 2.0, w[0].0), p(i + 1, rad + 2.0, w[0].0), 3.0, if k % 2 == 0 { self.neon } else { dim }, if k % 2 == 0 { mat::GLOW } else { mat::HULL });
                    }
                }
            }
            // A sun line through the middle
            b.add_strut([s * far, yc, -half], [s * far, yc, half], 5.0, [1.0, 0.86, 0.62], mat::GLOW);
            for i in 0..3 {
                let a = (i as f64 * 12.0 + 9.0 + turn) * TAU / N as f64;
                let (o, t) = ((a.sin(), -a.cos()), (a.cos(), a.sin()));
                let (r0, r1) = (rad, rad + half * 0.42);
                let c = |q: f64, w: f64, z: f64| b.pt(s * far + q * o.0 + w * t.0, yc + q * o.1 + w * t.1, z);
                let q = [c(r0, -90.0, half), c(r0, 90.0, half), c(r1, 90.0, -half * 0.05), c(r1, -90.0, -half * 0.05)];
                let nr = q[1].sub(q[0]).cross(q[3].sub(q[0])).normalize();
                b.push_quad(q[0], q[1], q[2], q[3], nr, [0.30, 0.36, 0.46], mat::SOLAR);
                b.push_quad(q[0], q[1], q[2], q[3], nr.neg(), dim, mat::HULL);
            }
            for z in [-0.6, 0.0, 0.6] {
                b.add_strut([s * inr * 0.8, yc, z * self.bay_half_len], [s * (far - rad), yc, z * self.bay_half_len], 9.0, dim, mat::HULL);
            }
        }
    }

    /// The bay is driven through a rock; homes and lamps are dug into it.
    pub(crate) fn asteroid(&self, g: &mut StructureGeo, r: Rng, r0: f64) {
        let (l, yc) = (self.bay_half_len, BAY_H * 0.5);
        let mut lights = Vec::new();
        let mut b = self.at(g, &mut lights, DVec3::ZERO, 0.0);
        const N: usize = 40;
        const K: usize = 22;
        let big = 330.0 + 230.0 * r.at(80, 0);
        let squash = 0.65 + 0.3 * r.at(80, 1);
        let tint = [[0.30, 0.27, 0.24], [0.26, 0.26, 0.27], [0.34, 0.27, 0.21]][(r.at(80, 2) * 3.0) as usize % 3];
        let at = |i: usize, k: usize| {
            let i = i % N;
            let a = i as f64 * TAU / N as f64;
            let t = k as f64 / K as f64 * 2.0 - 1.0;
            let body = (1.0 - t.abs().powf(2.6)).max(0.0).sqrt();
            let d = DVec3::new(a.sin(), a.cos(), t * 1.3);
            let n = crate::noise::fbm3(d.x * 1.6, d.y * 1.6, d.z * 1.6, self.seed, 4) + 0.35 * crate::noise::ridged3(d.x * 3.1, d.y * 3.1, d.z * 3.1, self.seed + 5, 3);
            let q = r0 + (big - r0) * body * (0.80 + 0.75 * n).clamp(0.35, 1.5);
            [q * a.sin(), yc - q * a.cos() * (1.0 + (squash - 1.0) * body), t * l * (1.0 + 0.35 * body * n)]
        };
        for k in 0..K {
            for i in 0..N {
                let q = [at(i, k), at(i + 1, k), at(i + 1, k + 1), at(i, k + 1)].map(|v| b.pt(v[0], v[1], v[2]));
                let mid = q[0].add(q[2]).scale(0.5).sub(b.pt(0.0, yc, 0.0));
                let mut nr = q[2].sub(q[0]).cross(q[3].sub(q[1])).normalize();
                if nr.dot(mid) < 0.0 {
                    nr = nr.neg();
                }
                let tone = 0.8 + 0.4 * r.at(200 + k as i32, i as i32);
                b.push_quad(q[0], q[1], q[2], q[3], nr, tint.map(|c: f64| (c * tone) as f32), mat::ROCK);
            }
        }
        // Ends of the tunnel
        for k in [0, K] {
            for i in 0..N {
                let (p, q) = (at(i, k), at(i + 1, k));
                let rim = |v: [f64; 3]| { let (x, y) = (v[0], v[1] - yc); let d = x.hypot(y); [68.0 * x / d, yc + 50.0 * y / d, v[2]] };
                let v = [p, q, rim(q), rim(p)].map(|v| b.pt(v[0], v[1], v[2]));
                let n = b.fwd.scale(if k == 0 { -1.0 } else { 1.0 });
                b.push_quad(v[0], v[1], v[2], v[3], n, tint.map(|c| c as f32), mat::ROCK);
            }
        }
        // Dwellings, domes and masts on the surface
        for j in 0..90 {
            let s = |n: i32| r.at(400 + j, n);
            let (i, k) = ((s(0) * N as f64) as usize, 3 + (s(1) * (K - 6) as f64) as usize);
            let p = at(i, k);
            let c = [0.0, yc, p[2] * 0.8];
            let d = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
            let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            let o = |h: f64| [p[0] + d[0] / len * h, p[1] + d[1] / len * h, p[2] + d[2] / len * h];
            let (w, h) = (6.0 + 12.0 * s(2), 10.0 + 60.0 * s(3).powi(3));
            if s(4) < 0.72 {
                b.add_strut(o(-14.0), o(h), w, [0.50, 0.52, 0.56], mat::FACADE);
                b.add_strut(o(h - 1.5), o(h - 0.3), w + 0.8, if s(5) < 0.5 { self.neon } else { [1.0, 0.72, 0.38] }, mat::GLOW);
            } else if s(4) < 0.9 {
                b.add_strut(o(-6.0), o(4.0), w * 1.3, HULLS[(s(6) * 6.0) as usize % 6], mat::HULL);
                b.add_strut(o(4.0), o(5.0), w * 1.1, [0.30, 0.90, 1.0], mat::GLOW);
            } else {
                b.add_strut(o(-5.0), o(90.0), 1.3, [0.55, 0.56, 0.60], mat::HULL);
                b.add_strut(o(90.0), o(94.0), 2.0, [1.0, 0.08, 0.05], mat::BEACON);
            }
        }
    }

    /// Scaffolds on both sides with hulls growing in them.
    pub(crate) fn yard(&self, g: &mut StructureGeo, r: Rng, hull: [f32; 3], inr: f64) {
        let yc = BAY_H * 0.5;
        let steel = [0.72, 0.50, 0.12];
        let dim = hull.map(|c| c * 0.62);
        let mut lights = Vec::new();
        let mut b = self.at(g, &mut lights, DVec3::ZERO, 0.0);
        for s in [-1.0f64, 1.0] {
            let docks = 1 + (r.at(80, s as i32) * 2.0) as i32;
            for d in 0..docks {
                let (w, h) = (74.0, 70.0);
                let x = s * (inr + 150.0 + 190.0 * d as f64);
                let l = 380.0 + 160.0 * r.at(81 + d, s as i32);
                let n = (l / 48.0) as i32;
                let c = [[x - w, yc - h], [x + w, yc - h], [x + w, yc + h], [x - w, yc + h]];
                for i in 0..=n {
                    let z = -l + 2.0 * l * i as f64 / n as f64;
                    for k in 0..4 {
                        let (p, q) = (c[k], c[(k + 1) % 4]);
                        b.add_strut([p[0], p[1], z], [q[0], q[1], z], 2.2, steel, mat::HULL);
                        if i < n {
                            let z1 = z + 2.0 * l / n as f64;
                            b.add_strut([p[0], p[1], z], [p[0], p[1], z1], 2.6, steel, mat::HULL);
                            b.add_strut([p[0], p[1], z], [q[0], q[1], z1], 1.1, dim, mat::HULL);
                        }
                    }
                    let m = [c[2][0] - w, yc + h - 5.0];
                    b.add_box(m[0] - 26.0, m[0] + 26.0, m[1], m[1] + 1.2, z - 1.5, z + 1.5, [1.0, 0.92, 0.75], mat::GLOW);
                }
                // The ship: plated from the stern on, bare ribs towards the bow
                let done = 0.25 + 0.6 * r.at(84 + d, s as i32);
                let sides = if crate::habitat_shapes::plain() { 8 } else { 32 };
                let ribs = 26;
                let size = |t: f64| 46.0 * (1.0 - (t * 2.0 - 1.0).abs().powf(3.0)).max(0.05).sqrt();
                let col = HULLS[(r.at(86 + d, s as i32) * 6.0) as usize % 6];
                for i in 0..ribs {
                    let (t0, t1) = (i as f64 / ribs as f64, (i + 1) as f64 / ribs as f64);
                    let p = |k: i32, t: f64| {
                        let a = (k as f64 + 0.5) * TAU / sides as f64;
                        [x + size(t) * a.sin(), yc - 8.0 - size(t) * 0.8 * a.cos(), (t * 2.0 - 1.0) * l * 0.88]
                    };
                    for k in 0..sides {
                        if t0 < done {
                            let q = [p(k, t0), p(k + 1, t0), p(k + 1, t1), p(k, t1)].map(|v| b.pt(v[0], v[1], v[2]));
                            let mid = q[0].add(q[2]).scale(0.5).sub(b.pt(x, yc - 8.0, (t0 * 2.0 - 1.0) * l * 0.88));
                            let mut nr = q[2].sub(q[0]).cross(q[3].sub(q[1])).normalize();
                            if nr.dot(mid) < 0.0 {
                                nr = nr.neg();
                            }
                            b.push_quad(q[0], q[1], q[2], q[3], nr, col, mat::HULL);
                        } else {
                            b.add_strut(p(k, t0), p(k + 1, t0), 1.4, STEEL, mat::HULL);
                            if k % (sides / 4) == 0 {
                                b.add_strut(p(k, t0), p(k, t1), 1.0, STEEL, mat::HULL);
                            }
                        }
                    }
                    if (t0 - done).abs() < 0.03 {
                        for k in 0..4 {
                            let v = p(k * sides / 4, t0);
                            b.add_box(v[0] - 1.6, v[0] + 1.6, v[1] - 1.6, v[1] + 1.6, v[2] - 1.6, v[2] + 1.6, [0.7, 0.85, 1.0], mat::BEACON);
                        }
                    }
                }
                for k in 0..3 {
                    let a = k as f64 * TAU / 3.0;
                    let (ex, ey) = (x + 14.0 * a.sin(), yc - 8.0 - 14.0 * a.cos());
                    if sides > 8 {
                        crate::works::turned(&mut b, [ex, ey, -l * 0.80], 0.0, -0.25 * TAU, |b| {
                            crate::monuments::lathe(b, (0.0, 0.0), &[(0.0, 9.0), (6.0, 8.0), (9.0, 4.2), (12.0, 4.0), (18.0, 7.6), (28.0, 11.0), (28.4, 10.6), (18.0, 7.0), (12.0, 3.4), (11.9, 0.05)], 32, (0.0, 0.0), [0.20, 0.20, 0.22], mat::PAINT);
                            for h in [15.0, 20.0, 25.0] { let q = if h < 16.0 { 5.9 } else if h < 21.0 { 8.3 } else { 10.1 }; crate::monuments::lathe(b, (0.0, 0.0), &[(h - 0.4, q), (h - 0.3, q + 0.7), (h + 0.3, q + 0.9), (h + 0.5, q + 0.2)], 32, (0.0, 0.0), [0.46, 0.44, 0.42], mat::PAINT); }
                        });
                        continue;
                    }
                    b.add_box(ex - 6.0, ex + 6.0, ey - 6.0, ey + 6.0, -l * 0.94, -l * 0.86, dim, mat::HULL);
                    b.add_box(ex - 4.0, ex + 4.0, ey - 4.0, ey + 4.0, -l * 0.945, -l * 0.94, self.neon, mat::GLOW);
                }
                for z in [-0.5, 0.5] {
                    b.add_strut([s * inr * 0.8, yc, z * self.bay_half_len], [x - s * w, yc, z * self.bay_half_len], 6.0, dim, mat::HULL);
                }
            }
        }
        // Bridge over the bay and its cranes
        let y = yc + inr;
        b.add_box(-34.0, 34.0, y - 10.0, y + 34.0, -46.0, 46.0, hull, mat::HULL);
        b.add_box(-35.0, 35.0, y + 20.0, y + 27.0, -47.0, 47.0, [1.0, 0.72, 0.38], mat::GLOW);
        for s in [-1.0, 1.0] {
            b.add_strut([0.0, y + 34.0, s * 20.0], [0.0, y + 150.0, s * 20.0], 4.0, steel, mat::HULL);
            b.add_strut([-s * 60.0, y + 140.0, s * 20.0], [s * 250.0, y + 140.0, s * 20.0], 3.2, steel, mat::HULL);
            b.add_strut([s * 210.0, y + 140.0, s * 20.0], [s * 210.0, y + 70.0, s * 20.0], 0.6, dim, mat::HULL);
            b.add_box(-2.0, 2.0, y + 150.0, y + 154.0, s * 20.0 - 2.0, s * 20.0 + 2.0, [1.0, 0.08, 0.05], mat::BEACON);
        }
    }

    /// Sails to catch the sun, spread like a flower around the bay.
    pub(crate) fn petals(&self, g: &mut StructureGeo, r: Rng, hull: [f32; 3], inr: f64) {
        let (l, yc) = (self.bay_half_len, BAY_H * 0.5);
        let dim = hull.map(|c| c * 0.62);
        let mut lights = Vec::new();
        let mut b = self.at(g, &mut lights, DVec3::ZERO, 0.0);
        let n = [6, 8, 10, 12][(r.at(80, 0) * 4.0) as usize % 4];
        let layers = 1 + (r.at(80, 1) * 2.0) as i32;
        let gold = [[0.42, 0.28, 0.08], [0.03, 0.06, 0.16], [0.10, 0.12, 0.16]][(r.at(80, 2) * 3.0) as usize % 3];
        for y in 0..layers {
            let long = (560.0 + 330.0 * r.at(81, 0)) * if y == 0 { 1.0 } else { 0.62 };
            let sweep = (0.18 + 0.4 * r.at(82, y)) * if y == 0 { 1.0 } else { -1.0 };
            let z = l * if y == 0 { 0.35 } else { -0.55 };
            for i in 0..n {
                let a = (i as f64 + 0.5 * y as f64 + 0.25) * TAU / n as f64;
                let (o, t) = ((a.sin(), -a.cos()), (a.cos(), a.sin()));
                let p = |u: f64, v: f64| {
                    // Widest past the middle, bent backwards
                    let q = inr + 20.0 + long * u;
                    let w = v * long * TAU / n as f64 * 0.42 * (u * (1.25 - u) * 3.2 + 0.06).max(0.0).sqrt() * (1.0 - u * u * 0.5);
                    [q * o.0 + w * t.0, yc + q * o.1 + w * t.1, z - sweep * long * u * u]
                };
                let fine = !crate::habitat_shapes::plain();
                let m = if fine { 24 } else { 6 };
                // Pointed like a real one, hollow along the middle
                let p = |u: f64, v: f64| {
                    if !fine { return p(u, v) }
                    let q = inr + 20.0 + long * u;
                    let w = v * long * TAU / n as f64 * 0.50 * (0.10 + 0.95 * u.powf(0.85) * (1.0 - u.powi(5)).max(0.0).sqrt());
                    let cup = 0.055 * long * v * v * (u * 0.5 * TAU).sin() + 3.0 * (v * 4.5 * TAU).cos() * (u * 0.5 * TAU).sin();
                    [q * o.0 + w * t.0, yc + q * o.1 + w * t.1, z - sweep * long * u * u + cup]
                };
                let across: Vec<f64> = if fine { (0..=12).map(|k| k as f64 / 6.0 - 1.0).collect() } else { vec![-1.0, 0.0, 1.0] };
                for k in 0..m {
                    let step = |k: usize| { let t = k as f64 / m as f64; if fine { 1.0 - (1.0 - t).powf(2.1) } else { t } };
                    let (u0, u1) = (step(k), step(k + 1));
                    for v in across.windows(2) {
                        let (v0, v1) = (v[0], v[1]);
                        let q = [p(u0, v0), p(u0, v1), p(u1, v1), p(u1, v0)].map(|v| b.pt(v[0], v[1], v[2]));
                        let nr = q[2].sub(q[0]).cross(q[3].sub(q[1])).normalize();
                        let nr = if nr.dot(b.fwd) < 0.0 { nr.neg() } else { nr };
                        b.push_quad(q[0], q[1], q[2], q[3], nr, gold, mat::SOLAR);
                        // Petals blush towards their tips
                        let h = if fine { (u0 + 0.10 * r.at(85, (v0 * 6.0) as i32 + 7) - 0.05).clamp(0.0, 1.0) as f32 } else { u0 as f32 };
                        let blush = [0.80 - 0.10 * h, 0.74 - 0.52 * h, 0.70 - 0.32 * h];
                        b.push_quad(q[0], q[1], q[2], q[3], nr.neg(), blush, mat::PAINT);
                    }
                    b.add_strut(p(u0, 0.0), p(u1, 0.0), 3.4 - 2.2 * u0, hull, mat::HULL);
                    if fine && k % 3 == 1 && u0 < 0.9 {
                        // Side veins run ahead towards the edges
                        for s in [-1.0, 1.0] {
                            let f = |v: f64| p(u0 + (0.97 - u0) * 0.30 * v, s * v * 0.97);
                            for j in 0..4 { b.add_strut(f(j as f64 / 4.0), f((j + 1) as f64 / 4.0), 1.1 - 0.2 * j as f64, dim, mat::HULL); }
                        }
                    }
                    for v in [-1.0, 1.0] {
                        b.add_strut(p(u0, v), p(u1, v), 1.0, self.neon, mat::GLOW);
                    }
                }
                let e = p(1.0, 0.0);
                b.add_box(e[0] - 2.5, e[0] + 2.5, e[1] - 2.5, e[1] + 2.5, e[2] - 2.5, e[2] + 2.5, [1.0, 0.08, 0.05], mat::BEACON);
            }
        }
        // Drum of living quarters around the bay
        for z in [-0.75, 0.75] {
            const N: usize = 24;
            let q = inr + 46.0;
            let p = |i: usize, q: f64, dz: f64| {
                let a = i as f64 * TAU / N as f64;
                [q * a.sin(), yc - q * a.cos(), z * l + dz]
            };
            for i in 0..N {
                b.add_strut(p(i, q, 0.0), p(i + 1, q, 0.0), 13.0, hull, mat::HULL);
                b.add_strut(p(i, q + 13.6, 0.0), p(i + 1, q + 13.6, 0.0), 1.6, if i % 4 == 0 { self.neon } else { [1.0, 0.74, 0.42] }, mat::GLOW);
                if i % 6 == 0 {
                    b.add_strut(p(i, inr * 0.9, 0.0), p(i, q, 0.0), 5.0, dim, mat::HULL);
                }
            }
        }
    }

}

const STEEL: [f32; 3] = [0.42, 0.45, 0.50];

/// Blocks around a ring of radius `r`: a multiple of the 12 radial avenues. Mirrored in `structure_fs`.
pub(crate) fn city_blocks(r: f64) -> i32 {
    12 << ((TAU * r / 12.0 / 100.0).log2().floor().max(0.0) as i32)
}

/// Box without a bottom face, anywhere.
pub(crate) fn tower_plain(b: &mut LmBuilder<'_>, x: (f64, f64), z: (f64, f64), y0: f64, y1: f64, col: [f32; 3], m: f32) {
    let (hx, hz) = ((x.1 - x.0) * 0.5, (z.1 - z.0) * 0.5);
    let origin = b.pt(x.0 + hx, 0.0, z.0 + hz);
    let mut b = LmBuilder { verts: &mut *b.verts, indices: &mut *b.indices, lights: &mut *b.lights, origin, right: b.right, up: b.up, fwd: b.fwd };
    tower(&mut b, hx, hz, y0, y1, col, m);
}

/// Box without a bottom face.
pub(crate) fn tower(b: &mut LmBuilder<'_>, hx: f64, hz: f64, y0: f64, y1: f64, col: [f32; 3], m: f32) {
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

/// Smooth shading for all that is round: at each corner the facets that lean by less than 40 degrees against each other
/// share one normal. In a town only the bare rock is worth it.
fn soften(verts: &mut [f32], rock_only: bool) {
    let soft = |m: f32| (m - mat::ROCK).abs() < 0.1 || !rock_only && (m == mat::HULL || m == mat::PAINT);
    // Corners at the same place form a chain
    let n = verts.len() / 10;
    let mut head: Vec<u32> = vec![u32::MAX; (n * 2).next_power_of_two()];
    let mut next = vec![u32::MAX; n];
    let key = |v: &[f32]| [0, 1, 2].map(|k| (v[k] * 50.0).round() as i32);
    let slot = |k: [i32; 3], size: usize| {
        let h = (k[0] as u32).wrapping_mul(0x9E37_79B1) ^ (k[1] as u32).wrapping_mul(0x85EB_CA6B) ^ (k[2] as u32).wrapping_mul(0xC2B2_AE35);
        ((h ^ (h >> 15)).wrapping_mul(0x2C1B_3C6D) >> 7) as usize & (size - 1)
    };
    for i in 0..n {
        let v = &verts[i * 10..i * 10 + 10];
        if soft(v[9]) {
            let s = slot(key(v), head.len());
            next[i] = std::mem::replace(&mut head[s], i as u32);
        }
    }
    let mut out = Vec::with_capacity(n * 3);
    for i in 0..n {
        let v = &verts[i * 10..i * 10 + 10];
        let mut sum = [v[3], v[4], v[5]];
        if soft(v[9]) {
            sum = [0.0; 3];
            let mut j = head[slot(key(v), head.len())];
            while j != u32::MAX {
                let w = &verts[j as usize * 10..j as usize * 10 + 10];
                if key(w) == key(v) && v[3] * w[3] + v[4] * w[4] + v[5] * w[5] > 0.766 {
                    for k in 0..3 {
                        sum[k] += w[3 + k];
                    }
                }
                j = next[j as usize];
            }
            let l = (sum[0] * sum[0] + sum[1] * sum[1] + sum[2] * sum[2]).sqrt().max(1e-6);
            sum = sum.map(|x| x / l);
        }
        out.extend(sum);
    }
    for (v, n) in verts.chunks_exact_mut(10).zip(out.chunks_exact(3)) {
        v[3..6].copy_from_slice(n);
    }
}

/// Small spacecraft standing on its skids, nose along local `+fwd`.
pub(crate) fn parked_ship(b: &mut LmBuilder<'_>, k: f64, col: [f32; 3], glow: [f32; 3], shape: f64) {
    if !crate::habitat_shapes::plain() {
        return crate::moon_shapes::ship(b, k, col, glow, shape);
    }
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

fn colliders(i: usize) -> Rc<StructureGeo> {
    let mut g = all_structures()[i].build();
    g.verts = Vec::new();
    g.indices = Vec::new();
    Rc::new(g)
}

/// Colliders of whatever structures are close enough to touch.
#[derive(Default)]
pub struct StructureWorld {
    loaded: RefCell<Vec<(usize, Rc<StructureGeo>)>>,
    /// Somebody is on the way there.
    expected: Cell<Option<usize>>,
    /// Furniture of the rooms around the player and ships at their berths.
    loose: RefCell<Option<(usize, StructureGeo)>>,
    ruins: RefCell<Vec<(Rc<crate::ruins::Ruin>, Rc<StructureGeo>)>>,
}

impl StructureWorld {
    /// Have the colliders of a structure ready before anybody gets there.
    pub fn expect(&self, i: usize) {
        self.expected.set(Some(i));
        let mut l = self.loaded.borrow_mut();
        if l.iter().all(|e| e.0 != i) {
            l.push((i, colliders(i)));
        }
    }

    /// The whole of a structure close by, without its mesh.
    pub fn geo(&self, i: usize) -> Option<Rc<StructureGeo>> {
        self.loaded.borrow().iter().find(|e| e.0 == i).map(|e| e.1.clone())
    }

    /// Solid things in structure `i` that come and go: `x, z, half width, half depth, yaw, bottom, top`.
    pub fn furnish(&self, i: usize, solids: &[[f64; 7]]) {
        let mut g = StructureGeo::default();
        for s in solids {
            g.add_solid(s[0], s[1], s[2], s[3], s[4], s[5], s[6]);
        }
        *self.loose.borrow_mut() = Some((i, g));
    }

    /// Keep colliders loaded around `pos`. Returns metres to the nearest structure's bounding sphere.
    pub fn update(&self, pos: DVec3, moon_center: DVec3) -> f64 {
        // Nothing of the kind this side of the orbit of the Moon
        let mut best = if pos.len_sq() > 1.6e17 { crate::bodies::room(pos) } else { f64::INFINITY }.min(crate::satellites::room(pos, moon_center));
        let mut l = self.loaded.borrow_mut();
        for (i, s) in all_structures().iter().enumerate() {
            let d = pos.dist(s.center_abs(moon_center)) - s.radius;
            best = best.min(d);
            let have = l.iter().position(|e| e.0 == i);
            if d < 2_500.0 && have.is_none() {
                l.push((i, colliders(i)));
            } else if d < 2_500.0 && self.expected.get() == Some(i) {
                self.expected.set(None);
            } else if d > 9_000.0 && self.expected.get() != Some(i) {
                if let Some(k) = have {
                    l.swap_remove(k);
                }
            }
        }
        let on_moon = pos.dist(moon_center) < 6.0e7;
        let rel = if on_moon { pos.sub(moon_center) } else { pos };
        let mut ruins = self.ruins.borrow_mut();
        ruins.retain(|r| r.0.id.moon == on_moon && r.0.s.center.dist(rel) < 4_000.0);
        if rel.len() < if on_moon { R_MOON } else { R_EARTH } + 14_000.0 {
            // Little by little: finding them takes a moment
            for (r, d) in crate::ruins::around(on_moon, rel, 2_600.0, &mut 1) {
                best = best.min((d - r.s.radius).max(60.0));
                if ruins.iter().all(|q| q.0.id != r.id) {
                    let mut g = r.build();
                    (g.verts, g.indices, g.drift) = Default::default();
                    ruins.push((r, Rc::new(g)));
                }
            }
        }
        best
    }

    /// The ruin around `p`, if there is one, with `p` in its coordinates.
    fn ruin<T>(&self, p: DVec3, moon_center: DVec3, f: impl Fn(&Structure, &StructureGeo, DVec3) -> Option<T>) -> Option<T> {
        self.ruins.borrow().iter().find_map(|(r, g)| {
            let rel = p.sub(r.s.center_abs(moon_center));
            if rel.len() > r.s.radius { None } else { f(&r.s, g, r.s.to_local(rel)) }
        })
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
            let feet = l.y + ref_alt - alt;
            let loose = self.loose.borrow();
            let more = loose.as_ref().filter(|q| std::ptr::eq(&all_structures()[q.0], s)).map(|q| &q.1);
            let y = g.deck(l, feet).into_iter().chain(more.and_then(|m| m.deck(l, feet))).reduce(f64::max)?;
            let top = g.ceiling(l, feet).into_iter().chain(more.and_then(|m| m.ceiling(l, feet))).reduce(f64::min);
            Some(SurfaceHit {
                height_m: p.add(s.up.scale(y - l.y)).sub(c).len() - pr,
                is_road: true,
                is_bridge: false,
                ceiling_m: top.map(|t| p.add(s.up.scale(t - l.y)).sub(c).len() - pr),
                grip_mu: 1.05,
            })
        }).or_else(|| self.ruin(p, moon_center, |s, g, l| {
            let feet = l.y + ref_alt - alt;
            let d = p.sub(c).normalize();
            // Never below the ground it stands on
            let land = if on_moon { moon_height(d.x, d.y, d.z, 0.0) } else { crate::terrain::terrain_height(d.x, d.y, d.z, 5.45).max(0.0) };
            let over = |y: f64| p.add(s.up.scale(y - l.y)).sub(c).len() - pr;
            let y = g.deck(l, feet).map(over).filter(|y| *y > land)?;
            Some(SurfaceHit { height_m: y, is_road: false, is_bridge: false, ceiling_m: g.ceiling(l, feet).map(over), grip_mu: 0.95 })
        }))
    }

    /// Keep a sphere of radius `r` outside walls (and floors / ceilings if `with_floors`): `(push, normal)`.
    pub fn push_out(&self, p: DVec3, r: f64, with_floors: bool, moon_center: DVec3) -> Option<(DVec3, DVec3)> {
        self.find(p, moon_center, |s, g, l| {
            let loose = self.loose.borrow();
            let more = || loose.as_ref().filter(|q| std::ptr::eq(&all_structures()[q.0], s)).and_then(|q| q.1.push_out(l, r, with_floors));
            let (d, n) = g.push_out(l, r, with_floors).or_else(more)?;
            Some((s.to_world(d), s.to_world(n)))
        }).or_else(|| self.ruin(p, moon_center, |s, g, l| {
            if let Some(y) = g.relief.as_ref().filter(|_| with_floors).and_then(|q| q.at(l.x, l.z)).filter(|y| l.y < y + r) {
                return Some((s.up.scale(y + r - l.y), s.up));
            }
            g.push_out(l, r, with_floors).map(|(d, n)| (s.to_world(d), s.to_world(n)))
        })).or_else(|| if p.len_sq() > 1.6e17 { crate::bodies::push_out(p, r) } else { None }).or_else(|| crate::satellites::push_out(p, r, moon_center))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The shapes for phones are switched on for all threads: tests that build wait for each other.
    static SHAPES: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// What phones get has not grown with the detailed trees, benches and stalls.
    #[test]
    fn lean_structures_are_small() {
        let _own = SHAPES.lock().unwrap_or_else(|e| e.into_inner());
        crate::habitat_shapes::set_lean(true);
        for s in all_structures().iter() {
            let n = s.build().verts.len() / 10;
            assert!(n < if s.afloat() { 130_000 } else { 480_000 }, "{}: {n} verts", s.label());
        }
        crate::habitat_shapes::set_lean(false);
    }

    #[test]
    fn stations_are_varied_finite_and_have_a_clear_runway() {
        let _own = SHAPES.lock().unwrap_or_else(|e| e.into_inner());
        let mut sizes = std::collections::HashSet::new();
        for s in all_structures().iter().filter(|s| s.afloat()) {
            let g = s.build();
            assert!(g.verts.iter().all(|v| v.is_finite()));
            assert!(g.verts.len() / 10 < 480_000, "{} verts", g.verts.len() / 10);
            assert!(g.verts.chunks(10).all(|v| (v[0].hypot(v[1]).hypot(v[2]) as f64) < s.radius));
            println!("STATION {} {:?} region {} pop {} verts {} solids {}", s.label(), s.form, s.region(), s.population(), g.verts.len() / 10, g.solids.len());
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
        assert!(sizes.len() > 45, "only {} distinct stations", sizes.len());
    }

    #[test]
    fn moon_cities_are_varied_and_stand_on_level_ground() {
        let _own = SHAPES.lock().unwrap_or_else(|e| e.into_inner());
        let mut forms = std::collections::HashMap::new();
        let mut names = std::collections::HashSet::new();
        for s in all_structures() {
            assert!(names.insert(s.label()), "{} twice", s.label());
        }
        for s in all_structures().iter().filter(|s| s.kind == StructureKind::MoonCity) {
            let h = |x: f64, z: f64| {
                let d = s.center.add(s.to_world(DVec3::new(x, 0.0, z))).normalize();
                crate::moon::moon_height(d.x, d.y, d.z, 0.0)
            };
            let (floor, r) = (s.center.len() - R_MOON, s.flat);
            for (x, z) in [(0.45, 0.4), (0.6, 0.35), (-0.97, 0.0)] {
                assert!((h(x * r, z * r) - floor).abs() < 0.05, "{} floor off by {}", s.label(), h(x * r, z * r) - floor);
            }
            match s.form {
                Form::Crater => assert!(h(0.0, r * 1.3) - floor > 280.0),
                Form::Shaft => assert!(h(0.0, 0.0) - floor < -250.0),
                _ => assert!((h(0.0, 0.0) - floor).abs() < 0.05),
            }
            let t0 = std::time::Instant::now();
            let g = s.build();
            println!(
                "CITY {} {:?} r {:.0} pop {} verts {} solids {} in {:.1} ms, hill {:.0} m",
                s.label(), s.form, r, s.population(), g.verts.len() / 10, g.solids.len(), t0.elapsed().as_secs_f64() * 1e3, h(0.0, 2.1 * r) - floor
            );
            assert!(g.verts.iter().all(|v| v.is_finite()));
            assert!(g.solids.len() > 300, "{} solids", g.solids.len());
            assert!(g.verts.len() / 10 < 1_720_000, "{} verts", g.verts.len() / 10);
            assert!(g.verts.chunks(10).all(|v| (v[0].hypot(v[1]).hypot(v[2]) as f64) < s.radius));
            // The runway is clear, and there is ground under it
            for i in 0..100 {
                let z = r * (0.46 + 0.49 * i as f64 / 99.0);
                let y = -z * z / (2.0 * R_MOON);
                assert!(g.push_out(DVec3::new(0.0, y + 4.0, z), 4.0, false).is_none(), "{} z={z}", s.label());
                assert!(g.deck(DVec3::new(0.0, y + 4.0, z), y + 4.0).is_some_and(|d| (d - y).abs() < 1.5), "{} z={z}", s.label());
            }
            // Nobody arrives inside a hill or a tower
            let (p, look) = s.approach();
            let d = p.normalize();
            assert!(p.len() - R_MOON > crate::moon::moon_height(d.x, d.y, d.z, 0.0) + 80.0);
            assert!(look.dot(s.center.sub(p).normalize()) > 0.8);
            *forms.entry(s.form).or_insert(0) += 1;
        }
        assert!(forms.len() == 5 && forms.values().all(|n| *n >= 3), "{forms:?}");
    }
}
