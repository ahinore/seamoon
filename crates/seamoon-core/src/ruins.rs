//! What an unknown people left behind on the Earth and on the Moon: pyramids, faces, gates and machines, one to a cell
//! of the country here and there. Each is worked out from its cell alone, so that every thread finds the same ones.

use std::cell::{Cell, RefCell};
use crate::quick::HashMap;
use std::f64::consts::{PI, TAU};
use std::rc::Rc;

use crate::landmarks::LmBuilder;
use crate::math::{smoothstep, DVec3};
use crate::moon::{moon_height, R_MOON};
use crate::noise::hash3a;
use crate::structures::{mat, tangent_frame, Form, Rng, Structure, StructureGeo, StructureKind};
use crate::terrain::{terrain_features, terrain_height, terrain_moisture, R_EARTH};

/// Edge of the cells, and how far every ruin stays from their borders.
const CELL_EARTH_M: f64 = 26_000.0;
const CELL_MOON_M: f64 = 11_000.0;
const EDGE_M: f64 = 620.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Relic {
    StepPyramid,
    BlackPyramid,
    Face,
    Heads,
    Gate,
    Circle,
    Slabs,
    Spiral,
    Maze,
    Machine,
    Hand,
    Glyph,
    Floating,
    Crystals,
    Temple,
}
use Relic::*;

pub const RELICS: [Relic; 15] = [StepPyramid, BlackPyramid, Face, Heads, Gate, Circle, Slabs, Spiral, Maze, Machine, Hand, Glyph, Floating, Crystals, Temple];

impl Relic {
    pub fn label(self) -> &'static str {
        match self {
            StepPyramid => "階段ピラミッド",
            BlackPyramid => "黒いピラミッド",
            Face => "人面岩",
            Heads => "巨石の頭像",
            Gate => "転移門",
            Circle => "環状列石",
            Slabs => "黒い石板",
            Spiral => "螺旋の塔",
            Maze => "石の迷宮",
            Machine => "埋もれた機械",
            Hand => "巨人の手",
            Glyph => "光る地上絵",
            Floating => "浮遊石",
            Crystals => "結晶の森",
            Temple => "列柱神殿",
        }
    }

    /// What there is to find out about it.
    pub fn about(self) -> &'static str {
        match self {
            StepPyramid => "正面の入口から玄室に入れます。三方の階段は頂上まで続いています",
            BlackPyramid => "継ぎ目のない黒い石。頂の石だけが宙に浮いています",
            Face => "空を見上げる巨大な顔。いつ、誰に見せるためのものだったのでしょう",
            Heads => "みな同じ一点を見つめています",
            Gate => "輪の中はどこか遠くにつながっています。歩いて近づくと入れます",
            Circle => "石の並びは星の動きに合わせてあるようです",
            Slabs => "刻まれた文字は、まだ誰にも読めません",
            Spiral => "坂道が頂上まで続いています",
            Maze => "真ん中の部屋に何かが光っています",
            Machine => "何かの一部が地面から出ています。まだ動いているようです",
            Hand => "地面の下に、残りの体があるのでしょうか",
            Glyph => "空から見ると絵になります",
            Floating => "重さを忘れた石が、ゆっくりと回り続けています",
            Crystals => "内側からかすかに光る結晶が、群れになって生えています",
            Temple => "柱の奥に、消えない明かりがあります",
        }
    }

    /// Radius of the ground it takes up, and how uneven that may be.
    fn needs(self, r: Rng) -> (f64, f64) {
        let k = r.at(1, 0);
        let foot = match self {
            StepPyramid => 60.0 + 55.0 * k,
            BlackPyramid => 90.0 + 130.0 * k,
            Face => 170.0 + 230.0 * k,
            Heads => 60.0 + 50.0 * k,
            Gate => 50.0 + 45.0 * k,
            Circle => 46.0 + 34.0 * k,
            Slabs => 50.0 + 40.0 * k,
            Spiral => 40.0 + 25.0 * k,
            Maze => 66.0 + 20.0 * k,
            Machine => 70.0 + 70.0 * k,
            Hand => 40.0 + 30.0 * k,
            Glyph => 190.0 + 190.0 * k,
            Floating => 60.0 + 50.0 * k,
            Crystals => 45.0 + 45.0 * k,
            Temple => 48.0 + 26.0 * k,
        };
        let rough = match self {
            StepPyramid | Maze | Temple => 0.10,
            BlackPyramid | Face | Spiral | Machine => 0.16,
            Glyph => 0.20,
            _ => 0.24,
        };
        (foot, rough * foot)
    }
}

/// The cell it stands in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RuinId {
    pub moon: bool,
    pub c: [i32; 3],
}

impl std::fmt::Display for RuinId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}{}.{}.{}", if self.moon { 'm' } else { 'e' }, self.c[0], self.c[1], self.c[2])
    }
}

impl std::str::FromStr for RuinId {
    type Err = ();
    fn from_str(s: &str) -> Result<Self, ()> {
        let moon = s.starts_with('m');
        let n: Vec<i32> = s.get(1..).ok_or(())?.split('.').filter_map(|v| v.parse().ok()).collect();
        Ok(RuinId { moon, c: n.try_into().map_err(|_| ())? })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Ruin {
    pub id: RuinId,
    pub relic: Relic,
    pub s: Structure,
    /// On the bottom of the sea.
    pub sunken: bool,
}

fn radius(moon: bool) -> f64 {
    if moon { R_MOON } else { R_EARTH }
}

fn cells(moon: bool) -> f64 {
    radius(moon) / if moon { CELL_MOON_M } else { CELL_EARTH_M }
}

fn height(moon: bool, d: DVec3) -> f64 {
    if moon { moon_height(d.x, d.y, d.z, 0.0) } else { terrain_height(d.x, d.y, d.z, crate::road_bed::FINE_M) }
}

pub fn cell_at(moon: bool, d: DVec3) -> RuinId {
    let k = cells(moon);
    RuinId { moon, c: [d.x, d.y, d.z].map(|v| (v * k).floor() as i32) }
}

thread_local! {
    static KNOWN: RefCell<HashMap<RuinId, Option<Rc<Ruin>>>> = RefCell::new(HashMap::default());
    static WISHES: RefCell<Vec<RuinId>> = const { RefCell::new(Vec::new()) };
}

/// Cells [`find`] would have looked at since the last call, were it not left to others, see `settlement::leave_to_others`.
pub fn wishes() -> Vec<RuinId> {
    WISHES.take()
}

/// What another thread has found in a cell.
pub fn adopt(id: RuinId, r: Option<Ruin>) {
    KNOWN.with_borrow_mut(|k| k.insert(id, r.map(Rc::new)));
}

fn known(id: RuinId) -> Option<Option<Rc<Ruin>>> {
    KNOWN.with_borrow(|k| k.get(&id).cloned())
}

/// The ruin of a cell, if it has one.
pub fn get(id: RuinId) -> Option<Rc<Ruin>> {
    if let Some(r) = known(id) {
        return r;
    }
    let r = survey(id).map(Rc::new);
    KNOWN.with_borrow_mut(|k| {
        if k.len() > 20_000 {
            k.clear();
        }
        k.insert(id, r.clone());
    });
    r
}

/// Can the ground pass through the cell at all?
fn crosses(id: RuinId) -> bool {
    let k = cells(id.moon);
    let (mut near, mut far) = (0.0, 0.0);
    for v in id.c {
        let (a, b) = (v as f64, v as f64 + 1.0);
        near += if a > 0.0 { a * a } else if b < 0.0 { b * b } else { 0.0 };
        far += (a * a).max(b * b);
    }
    near < k * k && far > k * k
}

/// Cells around `d` up to `reach` metres away, the nearest first.
pub fn cells_around(moon: bool, d: DVec3, reach: f64) -> Vec<RuinId> {
    let k = cells(moon);
    let n = (reach * k / radius(moon)).ceil() as i32;
    let m = cell_at(moon, d).c;
    let p = d.scale(k);
    let mut out = Vec::new();
    for x in -n..=n {
        for y in -n..=n {
            for z in -n..=n {
                let id = RuinId { moon, c: [m[0] + x, m[1] + y, m[2] + z] };
                if crosses(id) {
                    let far = DVec3::new(id.c[0] as f64 + 0.5, id.c[1] as f64 + 0.5, id.c[2] as f64 + 0.5).dist(p);
                    out.push((far, id));
                }
            }
        }
    }
    out.sort_by(|a, b| a.0.total_cmp(&b.0));
    out.into_iter().map(|e| e.1).collect()
}

/// Ruins within `reach` metres of `rel` (from the centre of the body), surveying at most `budget` new cells.
pub fn around(moon: bool, rel: DVec3, reach: f64, budget: &mut u32) -> Vec<(Rc<Ruin>, f64)> {
    thread_local! {
        // The same few cells for thousands of frames
        static LAST: RefCell<Vec<(RuinId, u64, Vec<RuinId>)>> = const { RefCell::new(Vec::new()) };
    }
    let (d, r) = (rel.normalize(), radius(moon));
    let here = cell_at(moon, d);
    let ids = LAST.with_borrow_mut(|l| match l.iter().find(|e| e.0 == here && e.1 == reach.to_bits()) {
        Some(e) => e.2.clone(),
        None => {
            // From anywhere in this cell
            let ids = cells_around(moon, d, reach + 0.5 * r / cells(moon));
            l.retain(|e| e.1 != reach.to_bits());
            l.push((here, reach.to_bits(), ids.clone()));
            ids
        }
    });
    let mut out: Vec<(Rc<Ruin>, f64)> = Vec::new();
    for id in ids {
        let ruin = match known(id) {
            Some(r) => r,
            None if *budget > 0 => {
                *budget -= 1;
                match find(id, 1) {
                    Some(r) => r,
                    None => continue,
                }
            }
            None => continue,
        };
        if let Some(q) = ruin {
            let far = q.s.center.dist(rel);
            if far < reach {
                out.push((q, far));
            }
        }
    }
    out.sort_by(|a, b| a.1.total_cmp(&b.1));
    out
}

thread_local! {
    static STEPS: Cell<u32> = const { Cell::new(u32::MAX) };
}

/// How many steps [`find`] may take until the next call, whoever asks: once per frame.
pub fn allow_steps(n: u32) {
    STEPS.set(n);
}

/// Are there any left?
pub fn may_look() -> bool {
    STEPS.get() > 0
}

/// [`get`] in small steps, `None` until it is done: the towns around have to be known first.
pub fn find(id: RuinId, mut effort: u32) -> Option<Option<Rc<Ruin>>> {
    if let Some(r) = known(id) {
        return Some(r);
    }
    if crate::settlement::others() {
        WISHES.with_borrow_mut(|w| if w.len() < 8 && !w.contains(&id) { w.push(id) });
        return None;
    }
    if !may_look() {
        return None;
    }
    STEPS.set(STEPS.get() - 1);
    if !id.moon && crosses(id) {
        let mid = DVec3::new(id.c[0] as f64 + 0.5, id.c[1] as f64 + 0.5, id.c[2] as f64 + 0.5).normalize();
        if !crate::settlement::surveyed(mid, 6, &mut effort) {
            return None;
        }
    }
    Some(get(id))
}

fn on(r: &Ruin, d: DVec3) -> bool {
    r.s.up.dist(d) * radius(r.id.moon) < r.s.flat * 1.08 + 4.0
}

/// Is this ground of the Earth taken by a ruin, so that nothing grows there?
pub fn covered(d: DVec3) -> bool {
    get(cell_at(false, d)).is_some_and(|r| on(&r, d))
}

/// The same without looking for any that are not known yet.
pub fn covered_if_known(d: DVec3) -> bool {
    known(cell_at(false, d)).flatten().is_some_and(|r| on(&r, d))
}

/// The same for the Moon; `None` while it is not known.
pub fn on_moon_if_known(d: DVec3) -> Option<bool> {
    Some(known(cell_at(true, d))?.is_some_and(|r| on(&r, d)))
}

fn survey(id: RuinId) -> Option<Ruin> {
    if !crosses(id) {
        return None;
    }
    let (moon, c) = (id.moon, id.c);
    let seed = 31_000 + if moon { 977 } else { 0 };
    let h = |n: i32| hash3a(c[0], c[1], c[2], seed + n);
    if h(0) > if moon { 0.80 } else { 0.74 } {
        return None;
    }
    let (k, big) = (cells(moon), radius(moon));
    let edge = EDGE_M * k / big;
    let own = Rng((h(1) * 1e9) as i32);
    let mut placed = 0;
    for i in 0..40 {
        let r = |n: i32| h(10 + i * 5 + n);
        let d = DVec3::new(c[0] as f64 + r(0), c[1] as f64 + r(1), c[2] as f64 + r(2)).normalize();
        if [0, 1, 2].iter().any(|&a| { let v = [d.x, d.y, d.z][a] * k - c[a] as f64; v < edge || v > 1.0 - edge }) {
            continue;
        }
        placed += 1;
        if placed > 7 {
            break;
        }
        let y = height(moon, d);
        let sunken = !moon && y < 0.0;
        let relic = if moon {
            // More of what can be seen from far off
            [Face, BlackPyramid, StepPyramid, Slabs, Gate, Machine, Crystals, Floating, Hand, Heads, Maze, Glyph, Spiral, Circle, Face, BlackPyramid][(h(2) * 16.0) as usize % 16]
        } else if y < -240.0 {
            // Above the open sea, now and then
            if h(3) < 0.86 { return None; }
            Floating
        } else if sunken {
            if y > -16.0 { continue; }
            [Temple, Heads, Circle, StepPyramid, Machine, Gate, Temple][(h(2) * 7.0) as usize % 7]
        } else {
            [StepPyramid, Circle, Heads, Face, Spiral, Glyph, Gate, Maze, Hand, Temple, Slabs, BlackPyramid, Machine, Floating, Crystals, StepPyramid][(h(2) * 16.0) as usize % 16]
        };
        let afloat = relic == Floating && !moon && y < -240.0;
        let (foot, rough) = relic.needs(own);
        let up = d;
        let (right, fwd) = tangent_frame(up, TAU * h(4));
        let (mut low, mut high) = (y, y);
        if !afloat {
            for j in 0..18 {
                let a = j as f64 * TAU / 9.0 + (j / 9) as f64 * 0.35;
                let q = foot * if j < 9 { 1.0 } else { 0.55 };
                let p = d.add(right.scale(a.cos() * q / big)).add(fwd.scale(a.sin() * q / big)).normalize();
                let v = height(moon, p);
                (low, high) = (low.min(v), high.max(v));
            }
            if high - low > rough.max(1.5) || (low < 0.0) != sunken || !moon && !sunken && !(5.0..2300.0).contains(&low) {
                continue;
            }
        }
        if !free(moon, d, y, foot, sunken || afloat) {
            continue;
        }
        let lights = [[0.10, 0.85, 1.0], [1.0, 0.55, 0.16], [0.36, 1.0, 0.62], [0.72, 0.42, 1.0], [1.0, 0.30, 0.42], [0.95, 0.92, 0.70]];
        // On level ground made for them, or on the ground as it is
        let floor = match relic {
            _ if afloat => 0.0,
            StepPyramid | Maze | Temple | Spiral => high + 0.25,
            _ => y,
        };
        let tall = match relic {
            Gate => 2.6,
            Hand | Spiral => 3.2,
            Floating => 3.4,
            Slabs | Crystals | Face => 1.6,
            _ => 1.3,
        };
        return Some(Ruin {
            id, relic, sunken: sunken && !afloat,
            s: Structure {
                kind: StructureKind::Ruin,
                form: Form::Ruin,
                on_moon: moon,
                center: up.scale(big + floor),
                right, up, fwd,
                radius: foot * tall + 30.0,
                bay_half_len: 0.0,
                flat: foot,
                neon: lights[(h(5) * 6.0) as usize % 6],
                seed: own.0,
            },
        });
    }
    None
}

/// Nobody has built there since, and no water runs there.
fn free(moon: bool, d: DVec3, y: f64, foot: f64, at_sea: bool) -> bool {
    if moon {
        return crate::moon_city::moon_sites().iter().all(|s| s.dir.dist(d) * R_MOON > 2.2 * s.r + foot + 400.0);
    }
    if at_sea {
        return true;
    }
    let f = terrain_features(d.x, d.y, d.z, y, 0.0, terrain_moisture(d.x, d.y, d.z));
    if f.river > 0.02 || f.canyon > 0.05 || crate::wonders::keep_clear(d) || crate::coasts::hold(d) > 0.0 || crate::basin::hold(d) > 0.0 || crate::biome::cone(d).is_some() {
        return false;
    }
    if crate::biome::lake(d).is_some_and(|l| l.spot.dir.dist(d) * R_EARTH < l.radius * 1.6 + foot) {
        return false;
    }
    use crate::city_plan::{clear_of_trunks, extent_of};
    let key = crate::tiles::sphere_dir_to_tile_key(d, 11);
    if crate::settlement::settlements_around(key, 1).iter().any(|h| h.dir.dist(d) * R_EARTH < extent_of(h) * 1.25 + foot + 150.0) {
        return false;
    }
    // Out in the country there are only the roads and railways between the towns
    clear_of_trunks(d, foot + 70.0)
}

const SOUNDS: [&str; 24] = [
    "アズ", "ムル", "ケテ", "ナヴ", "オル", "シャ", "ルーン", "テオ", "ヴェル", "イシ", "ガラ", "ユマ", "ホル", "ゼノ", "タウ", "キリ", "エン", "ドゥ", "サハ", "リム", "ウト", "バラ", "ミト", "ロア",
];

impl Ruin {
    pub fn name(&self) -> String {
        let r = Rng(self.s.seed);
        let part = |i: i32| SOUNDS[(r.at(90, i) * 24.0) as usize % 24];
        let (a, b) = (part(0), part(1));
        let place = if a == b { format!("{a}{}", part(2)) } else { format!("{a}{b}") };
        format!("{place}の{}", self.relic.label())
    }

    pub fn center_abs(&self, moon: DVec3) -> DVec3 {
        self.s.center_abs(moon)
    }

    /// Where a visitor should appear, and what to look at, from the centre of the body.
    pub fn approach(&self) -> (DVec3, DVec3) {
        let s = &self.s;
        // Tall ones from farther away
        let (back, side) = match self.relic {
            Hand | Spiral => (2.1, 0.4),
            Gate | Floating => (1.8, 0.4),
            Face => (0.95, 0.10),
            _ => (1.25, 0.32),
        };
        let far = s.flat * back + 45.0;
        let (rise, aim) = match self.relic {
            // Drawings and faces are for the sky
            Glyph => (1.5, 0.0),
            Face => (1.55, 0.0),
            Gate => (0.35, 0.95),
            Hand | Spiral => (0.7, 1.2),
            Floating => (0.8, 1.3),
            _ => (0.55, 0.22),
        };
        let p = s.center.add(s.to_world(DVec3::new(side * far, 0.0, -far)));
        let d = p.normalize();
        let base = height(s.on_moon, d).max(if s.on_moon { f64::MIN } else if self.sunken { s.center.len() - R_EARTH } else { 0.0 });
        let high = (rise * s.flat).max(24.0);
        let high = if self.sunken { high.min((R_EARTH - s.center.len()) * 0.7) } else { high };
        (d.scale(radius(s.on_moon) + base.max(s.center.len() - radius(s.on_moon)) + high), s.center.add(s.up.scale(aim * s.flat)))
    }

    /// Mesh and colliders.
    pub fn build(&self) -> StructureGeo {
        let mut g = StructureGeo::default();
        let r = Rng(self.s.seed);
        let stones: [[f32; 3]; 6] = if self.s.on_moon {
            [[0.42, 0.42, 0.45], [0.34, 0.35, 0.39], [0.52, 0.50, 0.48], [0.24, 0.25, 0.30], [0.46, 0.44, 0.50], [0.38, 0.41, 0.42]]
        } else {
            [[0.62, 0.52, 0.38], [0.50, 0.48, 0.44], [0.56, 0.40, 0.30], [0.36, 0.38, 0.40], [0.66, 0.62, 0.54], [0.40, 0.42, 0.34]]
        };
        let mut w = Work { s: &self.s, g: &mut g, r, stone: stones[(r.at(2, 0) * 6.0) as usize % 6], moon: self.s.on_moon, loose: false };
        match self.relic {
            StepPyramid => w.step_pyramid(),
            BlackPyramid => w.black_pyramid(),
            Face => w.face(),
            Heads => w.heads(),
            Gate => w.gate(),
            Circle => w.circle(),
            Slabs => w.slabs(),
            Spiral => w.spiral(),
            Maze => w.maze(),
            Machine => w.machine(),
            Hand => w.hand(),
            Glyph => w.glyph(),
            Floating => w.floating_stones(!self.s.on_moon && self.s.center.len() < R_EARTH + 0.1),
            Crystals => w.crystals(),
            Temple => w.temple(),
        }
        g
    }
}

/// Smooth ground made by a ruin, in the coordinates of the structure.
#[derive(Clone, Debug)]
pub(crate) enum Relief {
    /// Heights on a square grid around the middle: edge of its squares, squares along an edge.
    Grid { step: f64, n: usize, h: Vec<f32> },
    /// Half the base, the whole height, and where it is cut off.
    Pyramid { b: f64, h: f64, top: f64, y0: f64 },
    /// Height of the middle, and radius.
    Dome { y: f64, r: f64 },
}

impl Relief {
    pub(crate) fn at(&self, x: f64, z: f64) -> Option<f64> {
        match self {
            Relief::Grid { step, n, h } => {
                let half = *step * *n as f64 * 0.5;
                let (u, v) = ((x + half) / step, (z + half) / step);
                if u < 0.0 || v < 0.0 || u >= *n as f64 || v >= *n as f64 {
                    return None;
                }
                let (i, j) = (u as usize, v as usize);
                let (fu, fv) = (u.fract(), v.fract());
                let q = |i: usize, j: usize| h[j * (n + 1) + i] as f64;
                // Split into the same triangles as the mesh
                let (a, b, c, d) = (q(i, j), q(i + 1, j), q(i, j + 1), q(i + 1, j + 1));
                Some(if fu > fv { a + (b - a) * fu + (d - b) * fv } else { a + (d - c) * fu + (c - a) * fv })
            }
            Relief::Pyramid { b, h, top, y0 } => {
                let q = x.abs().max(z.abs());
                (q < *b).then(|| (y0 + h * (1.0 - q / b)).min(*top))
            }
            Relief::Dome { y, r } => {
                let q = x.hypot(z);
                (q < *r * 0.95).then(|| y + (r * r - q * q).sqrt())
            }
        }
    }
}

const BLACK: [f32; 3] = [0.050, 0.052, 0.062];
/// Dressed stone with lines that glow.
const CUT: f32 = mat::RUNES;

/// A face seen from in front, as heights: `u` from ear to ear and `v` from chin to brow in -1..1. About 1 high.
fn features(u: f64, v: f64) -> f64 {
    let g = |x: f64, w: f64| (-(x / w).powi(2)).exp();
    let a = u.abs();
    let sockets = -0.40 * g(a - 0.33, 0.17) * g(v - 0.20, 0.10);
    let eyes = 0.17 * g(a - 0.33, 0.10) * g(v - 0.19, 0.05);
    let brow = 0.16 * g(v - 0.37, 0.07) * smoothstep(0.66, 0.45, a);
    let down = smoothstep(0.36, -0.14, v);
    let nose = (0.12 + 0.30 * down) * g(u, 0.075 + 0.06 * down) * smoothstep(-0.22, -0.12, v) * smoothstep(0.46, 0.30, v);
    let lips = (0.17 * g(v + 0.355, 0.050) + 0.19 * g(v + 0.525, 0.060)) * smoothstep(0.40, 0.18, a);
    let mouth = -0.22 * g(v + 0.437, 0.034) * smoothstep(0.42, 0.30, a);
    let cheeks = 0.08 * g(a - 0.44, 0.17) * g(v + 0.10, 0.20);
    let chin = 0.13 * g(u, 0.20) * g(v + 0.74, 0.12);
    sockets + eyes + brow + nose + lips + mouth + cheeks + chin
}

struct Work<'a> {
    s: &'a Structure,
    g: &'a mut StructureGeo,
    r: Rng,
    stone: [f32; 3],
    moon: bool,
    /// What is being made drifts around the middle, and nothing bumps into it.
    loose: bool,
}

impl Work<'_> {
    /// The ground there, from the floor of the ruin.
    fn land(&self, x: f64, z: f64) -> f64 {
        let s = self.s;
        let d = s.center.add(s.to_world(DVec3::new(x, 0.0, z))).normalize();
        d.scale(radius(self.moon) + height(self.moon, d)).sub(s.center).dot(s.up)
    }

    fn lowest(&self, half: f64) -> f64 {
        (0..16).map(|i| { let a = i as f64 * TAU / 16.0; self.land(half * 1.2 * a.cos(), half * 1.2 * a.sin()) }).fold(self.land(0.0, 0.0), f64::min) - 1.5
    }

    fn shade(&self, i: i32) -> [f32; 3] {
        let k = 0.88 + 0.24 * self.r.at(70, i) as f32;
        self.stone.map(|v| v * k)
    }

    fn draw(&mut self, at: [f64; 3], yaw: f64, f: impl FnOnce(&mut LmBuilder<'_>)) {
        let mut lights = Vec::new();
        let mut b = self.s.at(self.g, &mut lights, DVec3::new(at[0], at[1], at[2]), yaw);
        f(&mut b);
    }

    /// Things that drift: kept apart, as they cast no shadow.
    fn drifting(&mut self, f: impl FnOnce(&mut Self)) {
        std::mem::swap(&mut self.g.verts, &mut self.g.drift.0);
        std::mem::swap(&mut self.g.indices, &mut self.g.drift.1);
        self.loose = true;
        f(self);
        self.loose = false;
        std::mem::swap(&mut self.g.verts, &mut self.g.drift.0);
        std::mem::swap(&mut self.g.indices, &mut self.g.drift.1);
    }

    /// A solid block, `yaw` turning its width from local x towards z.
    #[allow(clippy::too_many_arguments)]
    fn block(&mut self, x: f64, z: f64, hx: f64, hz: f64, yaw: f64, y0: f64, y1: f64, c: [f32; 3], m: f32) {
        self.draw([x, 0.0, z], yaw, |b| b.add_box(-hx, hx, y0, y1, -hz, hz, c, m));
        if !self.loose {
            self.g.add_solid(x, z, hx, hz, yaw, y0, y1);
        }
    }

    /// Between two corners.
    fn span(&mut self, x: (f64, f64), y: (f64, f64), z: (f64, f64), c: [f32; 3], m: f32) {
        if x.1 - x.0 > 0.01 && y.1 - y.0 > 0.01 && z.1 - z.0 > 0.01 {
            self.block((x.0 + x.1) * 0.5, (z.0 + z.1) * 0.5, (x.1 - x.0) * 0.5, (z.1 - z.0) * 0.5, 0.0, y.0, y.1, c, m);
        }
    }

    fn quad(&mut self, p: [[f64; 3]; 4], out: [f64; 3], c: [f32; 3], m: f32) {
        self.draw([0.0; 3], 0.0, |b| {
            let q = p.map(|p| b.pt(p[0], p[1], p[2]));
            let n = q[2].sub(q[0]).cross(q[3].sub(q[1]));
            let o = b.right.scale(out[0]).add(b.up.scale(out[1])).add(b.fwd.scale(out[2]));
            let n = if n.len_sq() < 1e-9 { o } else if n.dot(o) < 0.0 { n.neg() } else { n };
            b.push_quad(q[0], q[1], q[2], q[3], n.normalize(), c, m);
        });
    }

    /// An eight-sided stone, `w` wide and reaching `up` and `down` from its middle.
    fn gem(&mut self, p: [f64; 3], w: f64, up: f64, down: f64, yaw: f64, c: [f32; 3], m: f32) {
        for i in 0..4 {
            let (a, b) = (yaw + i as f64 * PI / 2.0, yaw + (i + 1) as f64 * PI / 2.0);
            let e = |a: f64| [p[0] + w * a.cos(), p[1], p[2] + w * a.sin()];
            let mid = (a + b) * 0.5;
            for (tip, s) in [(p[1] + up, 1.0), (p[1] - down, -1.0)] {
                let t = [p[0], tip, p[2]];
                self.quad([e(a), e(b), t, t], [mid.cos(), s * 0.6, mid.sin()], c, m);
            }
        }
    }

    /// Steps from the edge of a floor at `z = -from` down to the ground.
    fn stairs_down(&mut self, half_w: f64, from: f64) {
        let c = self.shade(5);
        for k in 0..90 {
            let (y, z) = (-0.36 * (k + 1) as f64, from + 0.62 * k as f64);
            if y < self.land(0.0, -z) - 0.5 {
                break;
            }
            self.span((-half_w, half_w), (y - 3.0, y), (-z - 0.62, -z + 0.2), c, mat::ROCK);
        }
    }

    /// A raised floor whose top is at 0.
    fn plinth(&mut self, half: f64) {
        let low = self.lowest(half);
        let c = self.shade(6);
        self.span((-half, half), (low, 0.0), (-half, half), c, CUT);
    }

    fn altar(&mut self, y: f64, size: f64) {
        let c = self.shade(7);
        self.block(0.0, 0.0, size * 0.8, size * 0.8, 0.0, y - 1.0, y + 0.28 * size, c, CUT);
        self.block(0.0, 0.0, size * 0.5, size * 0.5, 0.0, y, y + 0.6 * size, BLACK, CUT);
        let n = self.s.neon;
        self.drifting(|w| w.gem([0.0, y + 1.6 * size, 0.0], 0.34 * size, 0.62 * size, 0.62 * size, 0.0, n, -mat::GLOW));
    }

    // ------------------------------------------------------------------ the ruins

    fn step_pyramid(&mut self) {
        let b = self.s.flat * 0.68;
        let tiers = 6 + (self.r.at(3, 0) * 4.0) as i32;
        let t = b * (0.10 + 0.03 * self.r.at(3, 1));
        let inset = b * 0.80 / tiers as f64;
        self.plinth(b + inset + 3.0);
        self.stairs_down(7.0, b + inset + 3.0);
        // A passage from the front into the chamber
        let (pw, ph, cw, ch) = (3.0, 6.0, 11.0f64.min(b * 0.3), 10.0);
        for i in 0..tiers {
            let h = b - inset * i as f64;
            let (y0, y1) = (t * i as f64, t * (i + 1) as f64);
            let c = self.shade(i);
            if y0 >= ch {
                self.span((-h, h), (y0, y1), (-h, h), c, CUT);
                continue;
            }
            for s in [-1.0, 1.0] {
                let side = |a: f64, b: f64| if s > 0.0 { (a, b) } else { (-b, -a) };
                self.span(side(cw, h), (y0, y1), (-h, h), c, CUT);
                self.span(side(pw, cw), (y0, y1), (-h, -cw), c, CUT);
            }
            self.span((-cw, cw), (y0, y1), (cw, h), c, CUT);
            self.span((-pw, pw), (y0.max(ph), y1), (-h, -cw), c, CUT);
            self.span((-cw, cw), (y0.max(ch), y1), (-cw, cw), c, CUT);
        }
        // A frame around the door
        let (n, dark) = (self.s.neon, self.shade(3).map(|v| v * 0.55));
        for s in [-1.0, 1.0] {
            self.span(if s > 0.0 { (pw, pw + 1.6) } else { (-pw - 1.6, -pw) }, (0.0, ph + 1.4), (-b - 2.4, -b + 0.2), dark, CUT);
        }
        self.span((-pw - 2.2, pw + 2.2), (ph, ph + 1.8), (-b - 2.8, -b + 0.2), dark, CUT);
        // Its walls inside, and threads of light along the way
        let inside = [0.50, 0.46, 0.40];
        self.draw([0.0; 3], 0.0, |q| {
            let e = 0.06;
            for s in [-1.0f64, 1.0] {
                let mut wall = |x: f64, y1: f64, z0: f64, z1: f64| {
                    let p = [q.pt(s * x, 0.0, z0), q.pt(s * x, 0.0, z1), q.pt(s * x, y1, z1), q.pt(s * x, y1, z0)];
                    let nrm = q.right.scale(-s);
                    q.push_quad(p[0], p[1], p[2], p[3], nrm, inside, mat::INTERIOR);
                };
                wall(pw - e, ph, -b, -cw);
                wall(cw - e, ch, -cw, cw);
                let (x0, x1) = if s > 0.0 { (pw, cw) } else { (-cw, -pw) };
                let p = [q.pt(x0, 0.0, -cw + e), q.pt(x1, 0.0, -cw + e), q.pt(x1, ch, -cw + e), q.pt(x0, ch, -cw + e)];
                q.push_quad(p[0], p[1], p[2], p[3], q.fwd, inside, mat::INTERIOR);
                let x = s * (pw - 0.12);
                q.add_box(x - 0.05, x + 0.05, 0.9, 1.0, -b, -cw, n, mat::GLOW);
                let x = s * (cw - 0.12);
                q.add_box(x - 0.05, x + 0.05, 0.9, 1.0, -cw, cw, n, mat::GLOW);
                q.add_box(x - 0.05, x + 0.05, 4.6, 4.8, -cw, cw, n, mat::GLOW);
            }
            let p = [q.pt(-cw, 0.0, cw - e), q.pt(cw, 0.0, cw - e), q.pt(cw, ch, cw - e), q.pt(-cw, ch, cw - e)];
            q.push_quad(p[0], p[1], p[2], p[3], q.fwd.neg(), inside, mat::INTERIOR);
            let p = [q.pt(-pw, ph, -cw + e), q.pt(pw, ph, -cw + e), q.pt(pw, ch, -cw + e), q.pt(-pw, ch, -cw + e)];
            q.push_quad(p[0], p[1], p[2], p[3], q.fwd, inside, mat::INTERIOR);
            for (hw, y, z0, z1) in [(pw, ph - e, -b, -cw), (cw, ch - e, -cw, cw)] {
                let p = [q.pt(-hw, y, z0), q.pt(hw, y, z0), q.pt(hw, y, z1), q.pt(-hw, y, z1)];
                q.push_quad(p[0], p[1], p[2], p[3], q.up.neg(), inside, mat::INTERIOR);
            }
            let p = [q.pt(-cw, e, -cw), q.pt(cw, e, -cw), q.pt(cw, e, cw), q.pt(-cw, e, cw)];
            q.push_quad(p[0], p[1], p[2], p[3], q.up, inside, mat::INTERIOR);
            let p = [q.pt(-pw, e, -b), q.pt(pw, e, -b), q.pt(pw, e, -cw), q.pt(-pw, e, -cw)];
            q.push_quad(p[0], p[1], p[2], p[3], q.up, inside, mat::INTERIOR);
        });
        self.altar(0.0, 3.0);
        // Up on the other three sides
        let c = self.shade(9);
        let (rise, top) = (0.34, t * tiers as f64);
        for turn in 1..4 {
            let yaw = turn as f64 * PI / 2.0;
            let (dx, dz) = (yaw.sin(), -yaw.cos());
            for k in 0..(top / rise) as i32 {
                let y = rise * (k + 1) as f64;
                let out = b + inset * 1.06 - (y - rise) * inset / t;
                let (a, e) = (out - 2.6, out);
                let m = (a + e) * 0.5;
                self.block(dx * m, dz * m, 3.4, (e - a) * 0.5, yaw, y - rise - 0.2, y, c, mat::ROCK);
            }
        }
        // A shrine at the top
        let h = b - inset * (tiers - 1) as f64;
        for (x, z) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            self.block(x * h * 0.55, z * h * 0.55, 0.9, 0.9, 0.0, top, top + 6.5, c, CUT);
        }
        self.block(0.0, 0.0, h * 0.72, h * 0.72, 0.0, top + 6.5, top + 7.9, dark, CUT);
        self.drifting(|w| w.gem([0.0, top + 14.0, 0.0], 1.8, 3.6, 3.6, 0.4, n, -mat::GLOW));
    }

    fn black_pyramid(&mut self) {
        let b = self.s.flat * 0.70;
        let h = b * (1.05 + 0.35 * self.r.at(3, 0));
        let y0 = self.lowest(b);
        let cut = 0.80;
        let top = y0 + h * cut;
        let q = b * (1.0 - cut);
        for i in 0..4 {
            let (s, c) = (i as f64 * PI / 2.0).sin_cos();
            let p = |x: f64, y: f64, z: f64| [x * c - z * s, y, x * s + z * c];
            // In courses, for the light to play on
            for k in 0..8 {
                let (a, e) = (k as f64 / 8.0, (k + 1) as f64 / 8.0);
                let (ra, re) = (b + (q - b) * a, b + (q - b) * e);
                let (ya, ye) = (y0 + (top - y0) * a, y0 + (top - y0) * e);
                self.quad([p(-ra, ya, ra), p(ra, ya, ra), p(re, ye, re), p(-re, ye, re)], p(0.0, 0.7, 1.0), BLACK, CUT);
            }
        }
        self.quad([[-q, top, -q], [q, top, -q], [q, top, q], [-q, top, q]], [0.0, 1.0, 0.0], BLACK, CUT);
        self.g.relief = Some(Relief::Pyramid { b, h, top, y0 });
        let n = self.s.neon;
        self.drifting(|w| {
            let y = top + 0.10 * h;
            for i in 0..4 {
                let (s, c) = (i as f64 * PI / 2.0).sin_cos();
                let p = |x: f64, y: f64, z: f64| [x * c - z * s, y, x * s + z * c];
                w.quad([p(-q, y, q), p(q, y, q), p(0.0, y + h * (1.0 - cut), 0.0), p(0.0, y + h * (1.0 - cut), 0.0)], p(0.0, 0.7, 1.0), BLACK, -CUT);
                w.quad([p(-q, y, q), p(q, y, q), p(q * 0.8, y - 0.6, q * 0.8), p(-q * 0.8, y - 0.6, q * 0.8)], p(0.0, -0.9, 0.5), n, -mat::GLOW);
            }
            w.quad([[-q, y - 0.6, -q], [q, y - 0.6, -q], [q, y - 0.6, q], [-q, y - 0.6, q]], [0.0, -1.0, 0.0], n.map(|v| v * 0.5), -mat::GLOW);
        });
        // Small ones beside it
        for i in 0..(self.r.at(3, 2) * 4.0) as i32 {
            let a = TAU * (0.12 + 0.25 * i as f64);
            let (x, z) = (self.s.flat * 1.02 * a.cos(), self.s.flat * 1.02 * a.sin());
            let (y, k) = (self.land(x, z), 5.0 + 5.0 * self.r.at(4, i));
            self.gem([x, y - 0.5, z], k * 1.4, k * 1.5, 1.0, PI / 4.0, BLACK, CUT);
            self.g.add_solid(x, z, k * 0.6, k * 0.6, 0.0, y - 1.0, y + k * 0.8);
        }
    }

    fn face(&mut self) {
        let long = self.s.flat * 0.98;
        let (wide, high) = (long * (0.70 + 0.12 * self.r.at(3, 0)), long * (0.20 + 0.08 * self.r.at(3, 1)));
        let hood = self.r.at(3, 2);
        const N: usize = 112;
        let step = 2.0 * long / N as f64;
        let low = self.lowest(self.s.flat * 0.8);
        let seed = self.r.0;
        let mut h = vec![0.0f32; (N + 1) * (N + 1)];
        for j in 0..=N {
            for i in 0..=N {
                let (x, z) = (-long + step * i as f64, -long + step * j as f64);
                let (u, v) = (x / wide, z / long);
                // Narrower towards the chin
                let q = (u / (0.86 + 0.14 * smoothstep(-0.9, 0.1, v))).hypot(v);
                let mound = (1.0 - q * q).max(0.0).powf(0.40);
                let mut y = mound * 0.72 + smoothstep(1.0, 0.82, q) * features(u * 1.04, v * 1.08) * 1.45;
                if hood > 0.4 {
                    // The folds of a headdress
                    let rim = smoothstep(0.70, 0.76, q) * smoothstep(1.0, 0.90, q) * smoothstep(-0.55, -0.3, v);
                    y += rim * (0.12 + 0.05 * (q.min(1.0) * 40.0 + v * 12.0).sin());
                }
                let k = |f: f64, n: i32| crate::noise::fbm3(x * f + 7.0, z * f, n as f64 * 9.1, seed, 3);
                y += (0.045 * k(6.0 / long, 1) + 0.030 * k(22.0 / long, 2)) * smoothstep(1.02, 0.9, q);
                let ground = if q > 0.8 { self.land(x, z) } else { 0.0 };
                // Down below the ground at the rim
                let y = low + (y * high - low) * smoothstep(1.03, 0.93, q);
                h[j * (N + 1) + i] = if q > 1.03 { (ground - 3.0).min(low) } else { y } as f32;
            }
        }
        let col = self.stone;
        let at = |i: usize, j: usize| h[j.min(N) * (N + 1) + i.min(N)] as f64;
        let s = self.s;
        let base = (self.g.verts.len() / 10) as u32;
        for j in 0..=N {
            for i in 0..=N {
                let gx = (at(i + 1, j) - at(i.max(1) - 1, j)) / (2.0 * step);
                let gz = (at(i, j + 1) - at(i, j.max(1) - 1)) / (2.0 * step);
                // Hollows are darker, ridges worn bright
                let rim = 0.25 * (at(i + 3, j) + at(i.max(3) - 3, j) + at(i, j + 3) + at(i, j.max(3) - 3));
                let k = (1.0 + (at(i, j) - rim) / (high * 0.22)).clamp(0.42, 1.18) as f32;
                let col = if (-long + step * i as f64).hypot(-long + step * j as f64) < long * 0.62 { col.map(|c| c * k) } else { col };
                let p = s.to_world(DVec3::new(-long + step * i as f64, at(i, j), -long + step * j as f64));
                let n = s.to_world(DVec3::new(-gx, 1.0, -gz)).normalize();
                self.g.verts.extend_from_slice(&[p.x as f32, p.y as f32, p.z as f32, n.x as f32, n.y as f32, n.z as f32, col[0], col[1], col[2], mat::ROCK]);
            }
        }
        for j in 0..N {
            for i in 0..N {
                let q = |i: usize, j: usize| base + (j * (N + 1) + i) as u32;
                let (a, b, c, d) = (q(i, j), q(i + 1, j), q(i, j + 1), q(i + 1, j + 1));
                let hidden = [(i, j), (i + 1, j), (i, j + 1), (i + 1, j + 1)].iter().all(|&(i, j)| at(i, j) < low + 0.01);
                if !hidden {
                    self.tri(a, b, d);
                    self.tri(a, d, c);
                }
            }
        }
        self.g.relief = Some(Relief::Grid { step, n: N, h: h.clone() });
        // A light deep in both eyes
        let n = self.s.neon;
        for x in [-1.0, 1.0] {
            let (x, z) = (x * 0.33 / 1.12 * wide, 0.19 / 1.10 * long);
            let y = self.g.relief.as_ref().and_then(|r| r.at(x, z)).unwrap_or(0.0);
            self.gem([x, y, z], long * 0.030, long * 0.012, 1.0, PI / 4.0, n, mat::GLOW);
        }
    }

    /// Facing up, whichever way its corners go around.
    fn tri(&mut self, a: u32, b: u32, c: u32) {
        let p = |i: u32| { let k = i as usize * 10; DVec3::new(self.g.verts[k] as f64, self.g.verts[k + 1] as f64, self.g.verts[k + 2] as f64) };
        let up = p(b).sub(p(a)).cross(p(c).sub(p(a))).dot(self.s.up) > 0.0;
        self.g.indices.extend(if up { [a, b, c] } else { [a, c, b] });
    }

    /// A head of stone `size` high that looks along `yaw`.
    fn head(&mut self, x: f64, z: f64, size: f64, yaw: f64, sink: f64, i: i32) {
        let y0 = self.land(x, z) - sink * size - 0.3;
        let col = self.shade(20 + i);
        const A: usize = 36;
        const V: usize = 40;
        let s = self.s;
        let (sin, cos) = yaw.sin_cos();
        let point = |a: usize, v: usize| {
            let (t, k) = (a as f64 * TAU / A as f64, v as f64 / V as f64);
            // From the neck to the crown; the front is where the angle is 0
            let prof = if k > 0.86 { (1.0 - ((k - 0.86) / 0.14).powi(2)).max(0.0).sqrt() } else { 0.80 + 0.20 * smoothstep(0.0, 0.35, k) - 0.10 * smoothstep(0.12, 0.0, k) };
            let front = (t.cos()).max(0.0);
            let u = t.sin() / 0.92;
            let f = if t.cos() > 0.0 { features(u, (k - 0.50) * 1.95) * smoothstep(0.05, 0.45, front) } else { 0.0 };
            let ear = 0.09 * (-((t.sin().abs() - 1.0) / 0.03).powi(2)).exp() * smoothstep(0.32, 0.40, k) * smoothstep(0.66, 0.58, k);
            let (w, d) = (0.29 * prof + ear, 0.33 * prof + 0.34 * f);
            let (lx, lz) = (w * t.sin() * size, d * t.cos() * size + if t.cos() < 0.0 { 0.0 } else { 0.01 * size });
            DVec3::new(x + lx * cos - lz * sin, y0 + k * size, z + lx * sin + lz * cos)
        };
        let base = (self.g.verts.len() / 10) as u32;
        for v in 0..=V {
            for a in 0..A {
                let p = point(a, v);
                let du = point((a + 1) % A, v).sub(point((a + A - 1) % A, v));
                let dv = point(a, (v + 1).min(V)).sub(point(a, v.max(1) - 1));
                let mut n = du.cross(dv);
                let out = DVec3::new(p.x - x, (v as f64 / V as f64 - 0.5) * size * 0.2, p.z - z);
                if n.len_sq() < 1e-9 { n = DVec3::Y; }
                if n.dot(out) < 0.0 && v < V { n = n.neg(); }
                let (p, n) = (s.to_world(p), s.to_world(n.normalize()));
                self.g.verts.extend_from_slice(&[p.x as f32, p.y as f32, p.z as f32, n.x as f32, n.y as f32, n.z as f32, col[0], col[1], col[2], mat::ROCK]);
            }
        }
        for v in 0..V {
            for a in 0..A {
                let q = |a: usize, v: usize| base + (v * A + a % A) as u32;
                let (a0, b0, a1, b1) = (q(a, v), q(a + 1, v), q(a, v + 1), q(a + 1, v + 1));
                // The frame is right, up, fwd: counted against the clock from outside
                let p = |i: u32| { let k = i as usize * 10; DVec3::new(self.g.verts[k] as f64, self.g.verts[k + 1] as f64, self.g.verts[k + 2] as f64) };
                let mid = s.to_world(DVec3::new(x, y0 + (v as f64 + 0.5) / V as f64 * size, z));
                let n = p(b0).sub(p(a0)).cross(p(a1).sub(p(a0)));
                let out = p(a0).add(p(b1)).scale(0.5).sub(mid);
                self.g.indices.extend(if n.dot(out) > 0.0 { [a0, b0, b1, a0, b1, a1] } else { [a0, b1, b0, a0, a1, b1] });
            }
        }
        self.g.add_solid(x, z, 0.29 * size, 0.33 * size, yaw, y0, y0 + size * 0.97);
        // Lit eyes
        let n = self.s.neon;
        for e in [-1.0, 1.0] {
            let k = 0.50 + 0.19 / 1.95;
            let (lx, lz) = (e * 0.33 * 0.92 * 0.29 * size, 0.318 * size);
            self.gem([x + lx * cos - lz * sin, y0 + k * size, z + lx * sin + lz * cos], 0.016 * size, 0.016 * size, 0.016 * size, yaw, n, mat::GLOW);
        }
    }

    fn heads(&mut self) {
        let n = 5 + (self.r.at(3, 0) * 7.0) as i32;
        let r = self.s.flat * 0.72;
        let arc = if self.r.at(3, 1) < 0.5 { TAU } else { PI * 1.1 };
        for i in 0..n {
            let a = 0.5 * PI + arc * ((i as f64 + 0.5) / n as f64 - 0.5);
            let q = |k: i32| self.r.at(5 + k, i);
            let size = (0.26 + 0.26 * q(0)) * r;
            // Turned to the middle: `yaw` 0 looks along +z
            let (x, z) = (r * a.cos(), r * a.sin());
            let yaw = x.atan2(-z) + 0.16 * (q(1) - 0.5);
            self.head(x, z, size, yaw, 0.04 + 0.30 * q(2) * q(3), i);
        }
        let y = self.land(0.0, 0.0);
        self.altar(y + 0.2, 4.0);
    }

    /// A ring of blocks standing upright, its lowest point `low` above the floor.
    fn ring(&mut self, z: f64, r: f64, thick: f64, deep: f64, low: f64, n: i32, c: [f32; 3], m: f32) {
        let y = low + r;
        self.draw([0.0; 3], 0.0, |b| {
            for i in 0..n {
                let (a, e) = (i as f64 * TAU / n as f64, (i as f64 + 0.94) * TAU / n as f64);
                let p = |a: f64, r: f64, z: f64| b.pt(r * a.sin(), y - r * a.cos(), z);
                let mid = (a + e) * 0.5;
                let out = b.right.scale(mid.sin()).sub(b.up.scale(mid.cos()));
                let (ri, ro) = (r, r + thick);
                let f = b.fwd;
                let quads = [
                    ([p(a, ro, z - deep), p(e, ro, z - deep), p(e, ro, z + deep), p(a, ro, z + deep)], out),
                    ([p(a, ri, z - deep), p(e, ri, z - deep), p(e, ri, z + deep), p(a, ri, z + deep)], out.neg()),
                    ([p(a, ri, z - deep), p(e, ri, z - deep), p(e, ro, z - deep), p(a, ro, z - deep)], f.neg()),
                    ([p(a, ri, z + deep), p(e, ri, z + deep), p(e, ro, z + deep), p(a, ro, z + deep)], f),
                ];
                for (q, n) in quads {
                    b.push_quad(q[0], q[1], q[2], q[3], n, c, m);
                }
            }
        });
    }

    fn gate(&mut self) {
        let y = self.land(0.0, 0.0);
        let r = self.s.flat * 0.46;
        let c = self.shade(1);
        let n = self.s.neon;
        let low = y - 0.20 * r;
        self.ring(0.0, r, r * 0.17, r * 0.10, low, 36, c, CUT);
        self.ring(0.0, r * 0.985, r * 0.03, r * 0.045, low + r * 0.015, 72, n, mat::GLOW);
        for i in 0..9 {
            // Keystones
            let a = PI + (i as f64 - 4.0) * 0.42;
            let (x, h) = (r * 1.17 * a.sin(), low + r - r * 1.17 * a.cos());
            self.gem([x, h, 0.0], r * 0.07, r * 0.10, r * 0.10, 0.0, BLACK, CUT);
        }
        // The film in it, seen from both sides
        let mid = low + r;
        self.draw([0.0; 3], 0.0, |b| {
            for i in 0..36 {
                let (a, e) = (i as f64 * TAU / 36.0, (i + 1) as f64 * TAU / 36.0);
                let (o, p, q) = (b.pt(0.0, mid, 0.0), b.pt(r * a.sin(), mid - r * a.cos(), 0.0), b.pt(r * e.sin(), mid - r * e.cos(), 0.0));
                for f in [b.fwd, b.fwd.neg()] {
                    b.push_quad(o, p, q, o, f, n.map(|v| 0.25 + 0.75 * v), mat::GLASS_PLAIN);
                }
            }
        });
        for s in [-1.0, 1.0] {
            self.block(s * r * 1.0, 0.0, r * 0.26, r * 0.24, 0.0, y - 4.0, y + r * 0.42, c, CUT);
            self.block(s * r * 1.1, 0.0, r * 0.14, r * 0.14, 0.0, y, y + r * 1.4, c, CUT);
        }
        // A paved way through it, between lamps
        for i in -5..=5i32 {
            let z = i as f64 * r * 0.20;
            let h = self.land(0.0, z);
            let c = self.shade(30 + i);
            self.block(0.0, z, r * 0.40, r * 0.092, 0.0, h - 2.0, h + 0.16, c, mat::ROCK);
            if i != 0 {
                for s in [-1.0, 1.0] {
                    let x = s * r * 0.52;
                    let h = self.land(x, z);
                    self.block(x, z, 0.7, 0.7, 0.0, h - 1.0, h + 3.4, c, CUT);
                    self.gem([x, h + 4.6, z], 0.45, 0.9, 0.9, 0.0, n, mat::GLOW);
                }
            }
        }
    }

    fn circle(&mut self) {
        let r = self.s.flat * 0.80;
        let n = 14 + 2 * (self.r.at(3, 0) * 7.0) as i32;
        let h = r * (0.19 + 0.06 * self.r.at(3, 1));
        let w = PI * r / n as f64;
        for i in 0..n {
            let a = i as f64 * TAU / n as f64;
            let own = self.r;
            let q = |k: i32| own.at(5 + k, i);
            let (x, z) = (r * a.cos(), r * a.sin());
            let y = self.land(x, z);
            let fallen = q(0) < 0.16;
            let c = self.shade(i);
            let yaw = a + PI / 2.0;
            if fallen {
                self.block(x * 0.93, z * 0.93, w * 0.42, h * 0.5, yaw + 0.4 * (q(1) - 0.5), y - 1.0, y + w * 0.4, c, mat::ROCK);
                continue;
            }
            // Level tops, whatever the ground does
            let top = self.land(0.0, 0.0) + h;
            self.block(x, z, w * 0.42, w * 0.26, yaw + 0.05 * (q(1) - 0.5), y - 2.0, top.max(y + h * 0.7), c, mat::ROCK);
            if q(2) < 0.72 && self.r.at(5, (i + 1) % n) >= 0.16 {
                let m = a + PI / n as f64;
                let k = r * (PI / n as f64).cos();
                self.block(k * m.cos(), k * m.sin(), w * 1.02, w * 0.28, m + PI / 2.0, top, top + w * 0.36, c, mat::ROCK);
            }
        }
        // Five taller gates inside
        for i in 0..5 {
            let a = PI / 2.0 + (i as f64 - 2.0) * 0.72;
            let k = r * 0.50;
            let (x, z) = (k * a.cos(), k * a.sin());
            let y = self.land(x, z);
            let c = self.shade(40 + i);
            let (t, e) = (h * (1.30 + 0.12 * (2 - (i - 2i32).abs()) as f64), r * 0.10);
            for s in [-1.0, 1.0] {
                self.block(x - s * e * a.sin(), z + s * e * a.cos(), e * 0.42, e * 0.36, a + PI / 2.0, y - 2.0, y + t, c, CUT);
            }
            self.block(x, z, e * 1.7, e * 0.42, a + PI / 2.0, y + t, y + t + e * 0.55, c, CUT);
        }
        let y = self.land(0.0, 0.0);
        self.altar(y + 0.2, r * 0.07);
        let c = self.stone;
        self.drifting(|w| {
            for i in 0..7 {
                let a = i as f64 * TAU / 7.0;
                w.gem([r * 0.24 * a.cos(), y + h * 1.1, r * 0.24 * a.sin()], r * 0.022, r * 0.045, r * 0.045, a, c, -CUT);
            }
        });
    }

    fn slabs(&mut self) {
        let r = self.s.flat;
        let y = self.land(0.0, 0.0);
        let k = r * 0.10;
        // One, and many smaller ones around it
        self.block(0.0, 0.0, k, k * 0.25, 0.0, y - 3.0, y + k * 9.0, BLACK, CUT);
        let n = 9 + (self.r.at(3, 0) * 12.0) as i32;
        for i in 0..n {
            let a = i as f64 * 2.399_963 + self.r.at(3, 1) * 6.0;
            let d = r * (0.30 + 0.62 * ((i as f64 + 0.5) / n as f64).sqrt());
            let (x, z) = (d * a.cos(), d * a.sin());
            let e = k * (0.30 + 0.42 * self.r.at(5, i));
            let y = self.land(x, z);
            self.block(x, z, e, e * 0.25, a + PI / 2.0, y - 2.0, y + e * (4.0 + 5.0 * self.r.at(6, i)), BLACK, CUT);
        }
        let c = self.shade(1);
        self.block(0.0, 0.0, k * 2.0, k * 1.4, 0.0, y - 3.0, y + 0.5, c, CUT);
    }

    fn spiral(&mut self) {
        let r0 = self.s.flat * 0.74;
        let turns = 6 + (self.r.at(3, 0) * 4.0) as i32;
        const N: i32 = 28;
        let rise = 8.6;
        let low = self.lowest(self.s.flat * 0.8);
        let shrink = r0 * 0.70 / turns as f64;
        let all = turns * N;
        for k in -2..all {
            let a = k as f64 * TAU / N as f64;
            let t = k.max(0) as f64 / N as f64;
            let r = r0 - shrink * t;
            let y = rise * k.max(0) as f64 / N as f64;
            let c = self.shade(k / 3);
            // A wedge from near the axis to the outer wall
            let inner = (r - 2.4 * shrink).max(0.0);
            let m = (r + inner) * 0.5;
            let w = PI * r / N as f64 * 1.06;
            let foot = if k < N { low } else { y - rise - 1.0 };
            self.block(m * a.cos(), m * a.sin(), w, (r - inner) * 0.5, a - PI / 2.0, foot, y + 0.05, c, CUT);
            if k % 4 == 0 {
                let (x, z) = ((r - 0.5) * a.cos(), (r - 0.5) * a.sin());
                self.block(x, z, 0.4, 0.4, a, y, y + 1.5, c, CUT);
                let n = self.s.neon;
                self.gem([x, y + 1.9, z], 0.22, 0.4, 0.4, 0.0, n, mat::GLOW);
            }
        }
        let top = rise * turns as f64;
        let r = r0 - shrink * turns as f64;
        let c = self.shade(3);
        self.draw([0.0; 3], 0.0, |b| b.add_frustum(0.0, 0.0, low, top - rise * 0.5, r0 * 0.5, r * 0.8, 20, c, CUT, true));
        self.block(0.0, 0.0, r * 0.62, r * 0.62, 0.4, top - rise, top + 0.4, c, CUT);
        self.altar(top + 0.4, r * 0.2);
        let n = self.s.neon;
        self.drifting(|w| {
            for i in 0..3 {
                let a = i as f64 * TAU / 3.0;
                w.gem([r * a.cos(), top + 12.0 + 3.0 * i as f64, r * a.sin()], 1.4, 3.4, 3.4, a, BLACK, -CUT);
            }
            w.gem([0.0, top + 21.0, 0.0], 1.6, 5.0, 3.0, 0.0, n, -mat::GLOW);
        });
    }

    fn maze(&mut self) {
        let n = 11 + 2 * (self.r.at(3, 0) * 2.99) as i32;
        let half = self.s.flat * 0.70;
        let cell = 2.0 * half / n as f64;
        let high = 5.0 + 3.0 * self.r.at(3, 1);
        self.plinth(half + 3.0);
        self.stairs_down(cell * 0.9, half + 3.0);
        // Walls to the right of and above every cell; the way through is dug from the middle
        let id = |i: i32, j: i32| (j * n + i) as usize;
        let mut open = vec![[false; 2]; (n * n) as usize];
        let mut seen = vec![false; (n * n) as usize];
        let c = n / 2;
        let mut way = vec![(c, c + 2)];
        for j in c - 1..=c + 1 {
            for i in c - 1..=c + 1 {
                seen[id(i, j)] = true;
                open[id(i, j)] = [i < c + 1, j < c + 1];
            }
        }
        // One door to the room, at the back
        open[id(c, c + 1)][1] = true;
        seen[id(c, c + 2)] = true;
        let mut k = 0;
        while let Some(&(i, j)) = way.last() {
            k += 1;
            let first = (self.r.at(11, k) * 4.0) as i32;
            let next = (0..4).map(|q| (q + first) % 4).map(|q| [(1, 0), (0, 1), (-1, 0), (0, -1)][q as usize])
                .find(|d| { let (a, b) = (i + d.0, j + d.1); (0..n).contains(&a) && (0..n).contains(&b) && !seen[id(a, b)] });
            match next {
                Some((di, dj)) => {
                    let (a, b) = (i + di, j + dj);
                    seen[id(a, b)] = true;
                    open[id(i.min(a), j.min(b))][(dj != 0) as usize] = true;
                    way.push((a, b));
                }
                None => { way.pop(); }
            }
        }
        let at = |i: i32| -half + cell * i as f64;
        let t = 0.65;
        // In long runs rather than cell by cell
        for line in 0..=n {
            for turned in [false, true] {
                let mut from = None;
                for q in 0..=n {
                    let wall = q < n && if line == 0 {
                        turned || q != c
                    } else if line == n { true } else if turned { !open[id(line - 1, q)][0] } else { !open[id(q, line - 1)][1] };
                    match (wall, from) {
                        (true, None) => from = Some(q),
                        (false, Some(f)) => {
                            from = None;
                            let (a, b) = (at(f) - t, at(q) + t);
                            let col = self.shade(line * 40 + q + turned as i32 * 7);
                            let h = high + 0.5 * self.r.at(12, line * 31 + q);
                            let l = at(line);
                            if turned { self.span((l - t, l + t), (-0.5, h), (a, b), col, CUT) } else { self.span((a, b), (-0.5, h), (l - t, l + t), col, CUT) }
                        }
                        _ => {}
                    }
                }
            }
        }
        self.altar(0.0, cell * 0.5);
        let nn = self.s.neon;
        self.drifting(|w| w.gem([0.0, high + 14.0, 0.0], 2.4, 5.0, 5.0, 0.0, nn, -mat::GLOW));
    }

    fn machine(&mut self) {
        let r = self.s.flat * 0.62;
        let y0 = self.lowest(r * 0.6) + 1.5;
        let y = y0 - 0.45 * r;
        let metal = [0.30, 0.27, 0.22];
        self.draw([0.0; 3], 0.0, |b| {
            // Plates with gaps between them
            for ri in 0..9 {
                let (a, e) = (0.40 + 0.13 * ri as f64, 0.40 + 0.13 * (ri + 1) as f64 - 0.008);
                let e = e.min(PI / 2.0);
                b.add_frustum(0.0, 0.0, y + r * a.sin(), y + r * e.sin(), r * a.cos(), r * e.cos().max(0.01), 32, metal, CUT, false);
            }
        });
        self.g.relief = Some(Relief::Dome { y, r });
        let n = self.s.neon;
        // Gears standing in the ground beside it
        for i in 0..2 + (self.r.at(3, 0) * 3.0) as i32 {
            let a = 0.9 + i as f64 * 1.5;
            let q = |k: i32| self.r.at(5 + k, i);
            let (x, z) = (r * 1.32 * a.cos(), r * 1.32 * a.sin());
            let (e, yaw) = (r * (0.30 + 0.22 * q(0)), a + 0.5 + q(1));
            let g = self.land(x, z) + e * (0.10 + 0.25 * q(2));
            let c = self.shade(i).map(|v| v * 0.7);
            self.draw([x, g, z], yaw, |b| {
                for k in 0..16 {
                    let (s, co) = (k as f64 * TAU / 16.0).sin_cos();
                    let (s1, c1) = ((k + 1) as f64 * TAU / 16.0).sin_cos();
                    b.add_strut([e * 0.80 * co, e * 0.80 * s, 0.0], [e * 0.80 * c1, e * 0.80 * s1, 0.0], e * 0.09, c, CUT);
                    b.add_strut([e * 0.84 * co, e * 0.84 * s, 0.0], [e * co, e * s, 0.0], e * 0.07, c, CUT);
                    if k % 4 == 0 {
                        b.add_strut([0.0; 3], [e * 0.78 * co, e * 0.78 * s, 0.0], e * 0.06, c, CUT);
                    }
                }
                b.add_sphere(0.0, 0.0, 0.0, e * 0.17, 5, 10, n, mat::GLOW);
            });
            self.g.add_solid(x, z, e * 0.95, e * 0.10, yaw, g - e, g + e * 0.75);
        }
        // Rings turning over it
        self.drifting(|w| {
            for i in 0..3 {
                let (k, tilt) = (r * (0.80 + 0.17 * i as f64), 0.22 + 0.16 * i as f64);
                let h = y + r * 1.22 + 0.10 * r * i as f64;
                let e = 40;
                for j in 0..e {
                    let p = |j: i32| { let a = j as f64 * TAU / e as f64; [k * a.cos(), h + k * tilt * a.sin(), k * a.sin()] };
                    let lit = (j + i * 5) % 10 == 0;
                    w.draw([0.0; 3], 0.0, |b| b.add_strut(p(j), p(j + 1), r * 0.018, if lit { n } else { metal }, if lit { -mat::GLOW } else { -CUT }));
                }
            }
        });
        // Pipes that run into the ground
        for i in 0..7 {
            let a = i as f64 * TAU / 7.0 + 0.3;
            let p = |k: f64, up: f64| { let (x, z) = (k * a.cos(), k * a.sin()); [x, self.land(x, z) + up, z] };
            let (a0, a1, a2) = ([r * 0.80 * a.cos(), y + r * 0.60, r * 0.80 * a.sin()], p(r * 1.05, r * 0.10), p(r * 1.45, -r * 0.06));
            self.draw([0.0; 3], 0.0, |b| {
                b.add_strut(a0, a1, r * 0.035, metal, CUT);
                b.add_strut(a1, a2, r * 0.035, metal, CUT);
            });
        }
    }

    fn hand(&mut self) {
        let k = self.s.flat * 0.95;
        let y = self.land(0.0, 0.0) - 0.06 * k;
        let c = self.stone;
        let left = if self.r.at(3, 0) < 0.5 { -1.0 } else { 1.0 };
        let bend = 0.25 + 0.75 * self.r.at(3, 1);
        self.draw([0.0, y, 0.0], 0.0, |b| {
            // Wrist and palm, wider than deep
            let ring = |h: f64, w: f64, d: f64, z: f64| -> Vec<[f64; 3]> { (0..14).map(|i| { let a = i as f64 * TAU / 14.0; [w * a.cos(), h, z + d * a.sin()] }).collect() };
            let rows = [ring(-0.10, 0.27, 0.20, 0.0), ring(0.35, 0.25, 0.18, 0.0), ring(0.55, 0.36, 0.19, 0.0), ring(0.95, 0.46, 0.18, 0.01), ring(1.22, 0.46, 0.15, 0.0), ring(1.32, 0.40, 0.11, 0.0)];
            for w in rows.windows(2) {
                for i in 0..14 {
                    let j = (i + 1) % 14;
                    let p = [w[0][i], w[0][j], w[1][j], w[1][i]].map(|p| b.pt(p[0] * k, p[1] * k, p[2] * k));
                    let mid = p[0].add(p[2]).scale(0.5).sub(b.pt(0.0, (w[0][i][1] + w[1][i][1]) * 0.5 * k, 0.0));
                    let n = p[2].sub(p[0]).cross(p[3].sub(p[1]));
                    b.push_quad(p[0], p[1], p[2], p[3], (if n.dot(mid) < 0.0 { n.neg() } else { n }).normalize(), c, mat::ROCK);
                }
            }
            let mut finger = |x: f64, y: f64, lean: f64, curl: f64, len: f64, w: f64| {
                let (mut p, mut a) = ([x, y, 0.0], 0.10);
                for j in 0..3 {
                    let l = len * [0.42, 0.33, 0.25][j];
                    let q = [p[0] + l * lean, p[1] + l * f64::cos(a), p[2] - l * f64::sin(a)];
                    let hw = w * [1.0, 0.90, 0.78][j];
                    let s = |p: [f64; 3]| p.map(|v| v * k);
                    b.add_strut(s(p), s(q), hw * k, c, mat::ROCK);
                    b.add_sphere(q[0] * k, q[1] * k, q[2] * k, hw * 1.12 * k, 6, 10, c, mat::ROCK);
                    p = q;
                    a += curl;
                }
            };
            for i in 0..4 {
                let f = i as f64;
                finger(left * (-0.345 + 0.23 * f), 1.24 - 0.03 * (f - 1.5).abs(), left * 0.10 * (f - 1.5), bend * (0.35 + 0.08 * f), [0.86, 0.98, 0.92, 0.72][i], 0.088);
            }
            finger(-left * 0.40, 0.74, -left * 0.62, bend * 0.3, 0.74, 0.10);
        });
        self.g.add_solid(0.0, 0.0, 0.42 * k, 0.17 * k, 0.0, y - 2.0, y + 1.30 * k);
        for i in 0..4 {
            self.g.add_solid(left * (-0.345 + 0.23 * i as f64) * k, -0.10 * k, 0.10 * k, 0.18 * k, 0.0, y + 1.2 * k, y + 1.7 * k);
        }
        // What it once held
        let n = self.s.neon;
        self.drifting(|w| {
            w.gem([0.0, y + 2.0 * k, -0.42 * k], 0.16 * k, 0.24 * k, 0.24 * k, 0.3, BLACK, -CUT);
            for i in 0..5 {
                let a = i as f64 * TAU / 5.0;
                w.gem([0.62 * k * a.cos(), y + 2.0 * k, 0.62 * k * a.sin()], 0.03 * k, 0.05 * k, 0.05 * k, a, n, -mat::GLOW);
            }
        });
    }

    fn glyph(&mut self) {
        let r = self.s.flat * 0.92;
        let arc = |cx: f64, cy: f64, q: f64, a: f64, b: f64, n: i32| -> Vec<[f64; 2]> { (0..=n).map(|i| { let t = a + (b - a) * i as f64 / n as f64; [cx + q * t.cos(), cy + q * t.sin()] }).collect() };
        let mut lines: Vec<Vec<[f64; 2]>> = Vec::new();
        match (self.r.at(3, 0) * 5.0) as i32 {
            0 => {
                // A bird with wide wings
                for s in [-1.0, 1.0] {
                    lines.push(vec![[0.0, 0.30], [s * 0.10, 0.10], [s * 0.10, -0.30], [0.0, -0.48]]);
                    lines.push(vec![[s * 0.10, 0.12], [s * 0.45, 0.42], [s * 0.95, 0.26]]);
                    for i in 0..6 {
                        let f = i as f64 / 5.0;
                        lines.push(vec![[s * (0.95 - 0.70 * f), 0.26 + 0.10 * (f * PI).sin()], [s * (0.90 - 0.72 * f), -0.06 - 0.12 * (1.0 - f)]]);
                    }
                    lines.push(vec![[0.0, -0.48], [s * 0.22, -0.86]]);
                }
                lines.push(arc(0.0, 0.42, 0.12, 0.0, TAU, 14));
                lines.push(vec![[0.0, 0.54], [0.04, 0.86]]);
            }
            1 => {
                // A sun with a spiral in it
                lines.push((0..=90).map(|i| { let t = i as f64 / 90.0; let a = t * TAU * 3.5; [0.46 * t * a.cos(), 0.46 * t * a.sin()] }).collect());
                lines.push(arc(0.0, 0.0, 0.56, 0.0, TAU, 44));
                for i in 0..16 {
                    let (s, c) = (i as f64 * TAU / 16.0).sin_cos();
                    let e = if i % 2 == 0 { 0.98 } else { 0.78 };
                    lines.push(vec![[0.60 * c, 0.60 * s], [e * c, e * s]]);
                }
            }
            2 => {
                // An eye in a triangle
                let t = |k: f64| [[0.0, 0.92 * k], [-0.84 * k, -0.58 * k], [0.84 * k, -0.58 * k], [0.0, 0.92 * k]].to_vec();
                lines.extend([t(1.0), t(0.84)]);
                lines.push((0..=24).map(|i| { let x = -1.0 + i as f64 / 12.0; [0.40 * x, -0.10 + 0.22 * (1.0 - x * x)] }).collect());
                lines.push((0..=24).map(|i| { let x = -1.0 + i as f64 / 12.0; [0.40 * x, -0.10 - 0.22 * (1.0 - x * x)] }).collect());
                lines.extend([arc(0.0, -0.10, 0.14, 0.0, TAU, 20), arc(0.0, -0.10, 0.05, 0.0, TAU, 10)]);
            }
            3 => {
                // A visitor who waves, with a round head
                lines.extend([arc(0.0, 0.66, 0.20, 0.0, TAU, 24), arc(-0.07, 0.70, 0.045, 0.0, TAU, 8), arc(0.07, 0.70, 0.045, 0.0, TAU, 8)]);
                for s in [-1.0, 1.0] {
                    lines.push(vec![[s * 0.06, 0.46], [s * 0.22, 0.40], [s * 0.17, -0.18], [s * 0.24, -0.90], [s * 0.36, -0.92]]);
                    lines.push(vec![[s * 0.05, -0.90], [s * 0.05, -0.24], [0.0, -0.18]]);
                }
                lines.push(vec![[0.22, 0.40], [0.52, 0.52], [0.56, 0.88]]);
                lines.push(vec![[-0.22, 0.40], [-0.50, 0.10], [-0.44, -0.22]]);
            }
            _ => {
                // Worlds on their circles
                for i in 1..=4 {
                    let q = 0.235 * i as f64;
                    lines.push(arc(0.0, 0.0, q, 0.0, TAU, 14 + 12 * i));
                    let a = TAU * self.r.at(4, i);
                    lines.push(arc(q * a.cos(), q * a.sin(), 0.035 + 0.016 * i as f64, 0.0, TAU, 12));
                }
                lines.push(arc(0.0, 0.0, 0.07, 0.0, TAU, 10));
                lines.push(vec![[-0.98, -0.98], [0.98, 0.98]].iter().map(|p| p.map(|v: f64| v * 0.7)).collect());
            }
        }
        let (n, c) = (self.s.neon, self.stone);
        let w = (r * 0.011).max(1.6);
        for l in lines {
            for q in l.windows(2) {
                let (a, b) = (q[0].map(|v| v * r), q[1].map(|v| v * r));
                let len = (b[0] - a[0]).hypot(b[1] - a[1]);
                let parts = (len / 13.0).ceil().max(1.0) as i32;
                for i in 0..parts {
                    let p = |t: f64, side: f64, up: f64| {
                        let (x, z) = (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t);
                        let (x, z) = (x - side * (b[1] - a[1]) / len, z + side * (b[0] - a[0]) / len);
                        [x, self.land(x, z) + up, z]
                    };
                    let (t0, t1) = (i as f64 / parts as f64, (i + 1) as f64 / parts as f64);
                    let top = |s: f64, up: f64| [p(t0, -s, up), p(t1, -s, up), p(t1, s, up), p(t0, s, up)];
                    let (bed, line) = (top(w, 0.35), top(w * 0.45, 0.42));
                    let sides = [-1.0, 1.0].map(|s| [p(t0, s * w, 0.35), p(t1, s * w, 0.35), p(t1, s * w * 1.25, -1.2), p(t0, s * w * 1.25, -1.2)]);
                    let across = [-(b[1] - a[1]) / len, (b[0] - a[0]) / len];
                    self.quad(bed, [0.0, 1.0, 0.0], c, mat::ROCK);
                    self.quad(line, [0.0, 1.0, 0.0], n, mat::GLOW);
                    self.quad(sides[0], [-across[0], 0.4, -across[1]], c, mat::ROCK);
                    self.quad(sides[1], [across[0], 0.4, across[1]], c, mat::ROCK);
                }
            }
        }
    }

    fn floating_stones(&mut self, at_sea: bool) {
        let r = self.s.flat;
        let y = if at_sea { 0.0 } else { self.land(0.0, 0.0) };
        let n = self.s.neon;
        let (c, sc) = (self.stone, if at_sea { 1.25 } else { 1.0 });
        let lift = y + r * 0.95 * sc;
        let count = 10 + (self.r.at(3, 0) * 9.0) as i32;
        let grass = !self.moon && self.r.at(3, 1) < 0.6;
        self.drifting(|w| {
            // One island, and what goes around it
            let k = r * 0.42;
            for i in 0..9 {
                let (a, e) = (i as f64 * TAU / 9.0, (i + 1) as f64 * TAU / 9.0);
                let q = |i: i32| k * (0.82 + 0.36 * w.r.at(7, i % 9));
                let (ra, re) = (q(i), q(i + 1));
                let (pa, pe) = ([ra * a.cos(), lift, ra * a.sin()], [re * e.cos(), lift, re * e.sin()]);
                let (la, le) = ([ra * 0.55 * a.cos(), lift - k * 0.55, ra * 0.55 * a.sin()], [re * 0.55 * e.cos(), lift - k * 0.55, re * 0.55 * e.sin()]);
                let tip = [0.0, lift - k * 1.7, 0.0];
                let mid = (a + e) * 0.5;
                let out = |y: f64| [mid.cos(), y, mid.sin()];
                w.quad([pa, pe, [0.0, lift + k * 0.06, 0.0], [0.0, lift + k * 0.06, 0.0]], [0.0, 1.0, 0.0], if grass { [0.16, 0.30, 0.10] } else { c }, -mat::ROCK);
                w.quad([pa, pe, le, la], out(-0.4), c, -mat::ROCK);
                w.quad([la, le, tip, tip], out(-0.6), c.map(|v| v * 0.8), -mat::ROCK);
            }
            w.block(0.0, 0.0, k * 0.16, k * 0.16, 0.4, lift - 1.0, lift + k * 0.75, BLACK, -CUT);
            w.gem([0.0, lift + k * 1.05, 0.0], k * 0.10, k * 0.18, k * 0.18, 0.0, n, -mat::GLOW);
            for i in 0..count {
                let a = i as f64 * 2.399_963;
                let q = |k: i32| w.r.at(20 + k, i);
                let (d, e) = (r * (0.62 + 0.55 * q(0)), r * (0.035 + 0.075 * q(1) * q(2)));
                let h = lift + r * 0.7 * (q(3) - 0.5);
                let shade = w.shade(i);
                w.gem([d * a.cos(), h, d * a.sin()], e, e * (0.7 + q(4)), e * (1.0 + 1.4 * q(5)), q(2) * 3.0, shade, if i % 3 == 0 { -CUT } else { -mat::ROCK });
            }
        });
        if at_sea {
            return;
        }
        // Where they came from
        for i in 0..12 {
            let a = i as f64 * TAU / 12.0;
            let (x, z) = (r * 0.52 * a.cos(), r * 0.52 * a.sin());
            let h = self.land(x, z);
            let col = self.shade(i);
            self.block(x, z, r * 0.05, r * 0.032, a + PI / 2.0, h - 2.0, h + r * (0.06 + 0.14 * self.r.at(8, i)), col, CUT);
        }
        self.altar(y + 0.2, r * 0.06);
    }

    fn crystals(&mut self) {
        let r = self.s.flat;
        let n = self.s.neon;
        let count = 16 + (self.r.at(3, 0) * 20.0) as i32;
        for i in 0..count {
            let own = self.r;
            let q = |k: i32| own.at(20 + k, i);
            let d = r * 0.92 * ((i as f64 + 0.3) / count as f64).sqrt();
            let a = i as f64 * 2.399_963 + q(0);
            let (x, z) = (d * a.cos(), d * a.sin());
            let h = r * (1.15 - 0.95 * d / r) * (0.45 + 0.65 * q(1));
            let w = h * (0.075 + 0.05 * q(2));
            // Leaning outwards
            let (lx, lz) = (a.cos() * (0.08 + 0.38 * d / r) * h, a.sin() * (0.08 + 0.38 * d / r) * h);
            let y = self.land(x, z) - 0.08 * h;
            let ring = |t: f64, w: f64| -> Vec<[f64; 3]> { (0..6).map(|j| { let b = j as f64 * PI / 3.0 + q(3); [x + lx * t + w * b.cos(), y + h * t, z + lz * t + w * b.sin()] }).collect() };
            let (lo, hi) = (ring(0.0, w * 0.8), ring(0.80, w));
            let tip = [x + lx * 1.04, y + h, z + lz * 1.04];
            for j in 0..6 {
                let e = (j + 1) % 6;
                let b = (j as f64 + 0.5) * PI / 3.0 + q(3);
                let col = n.map(|v| 0.35 + 0.65 * v);
                self.quad([lo[j], lo[e], hi[e], hi[j]], [b.cos(), 0.0, b.sin()], col, mat::CRYSTAL);
                self.quad([hi[j], hi[e], tip, tip], [b.cos(), 0.6, b.sin()], col, mat::CRYSTAL);
            }
            self.g.add_solid(x + lx * 0.15, z + lz * 0.15, w * 0.9, w * 0.9, 0.0, y, y + h * 0.7);
        }
        for i in 0..14 {
            let a = i as f64 * TAU / 14.0;
            let (x, z) = (r * 0.98 * a.cos(), r * 0.98 * a.sin());
            let (y, k) = (self.land(x, z), 0.8 + 2.2 * self.r.at(9, i));
            let c = self.shade(i);
            self.gem([x, y, z], k, k * 0.8, k, a, c, mat::ROCK);
        }
    }

    fn temple(&mut self) {
        let k = self.s.flat * 0.62;
        let (hx, hz) = (k * 0.62, k);
        let low = self.lowest(k);
        let c = self.shade(1);
        for i in 0..4 {
            let e = 0.62 * (3 - i) as f64;
            let y = -0.36 * (3 - i) as f64;
            self.span((-hx - 2.0 - e, hx + 2.0 + e), (low, y), (-hz - 2.0 - e, hz + 2.0 + e), c, if i == 3 { CUT } else { mat::ROCK });
        }
        self.stairs_down(hx * 0.6, hz + 3.8);
        let tall = k * (0.36 + 0.10 * self.r.at(3, 0));
        let (nx, nz) = (6, 10);
        let rad = (k * 0.032).max(0.9);
        let mut whole = HashMap::default();
        for i in 0..nx {
            for j in 0..nz {
                if i > 0 && i < nx - 1 && j > 0 && j < nz - 1 {
                    continue;
                }
                let (x, z) = (-hx + 2.0 * hx * i as f64 / (nx - 1) as f64, -hz + 2.0 * hz * j as f64 / (nz - 1) as f64);
                let q = self.r.at(20 + i, j);
                let h = if q < 0.30 { tall * (0.12 + 2.4 * q) } else { tall };
                whole.insert((i, j), q >= 0.30);
                let c = self.shade(i * 11 + j);
                self.draw([x, 0.0, z], 0.0, |b| {
                    b.add_box(-rad * 1.35, rad * 1.35, 0.0, rad * 0.5, -rad * 1.35, rad * 1.35, c, mat::ROCK);
                    b.add_frustum(0.0, 0.0, rad * 0.5, h, rad, rad * 0.84, 12, c, mat::ROCK, true);
                    if q >= 0.30 {
                        b.add_box(-rad * 1.4, rad * 1.4, h, h + rad * 0.6, -rad * 1.4, rad * 1.4, c, mat::ROCK);
                    }
                });
                self.g.add_solid(x, z, rad, rad, 0.0, 0.0, h);
            }
        }
        // Beams where both columns still stand
        let y = tall + rad * 0.6;
        let at = |i: i32, j: i32| (-hx + 2.0 * hx * i as f64 / (nx - 1) as f64, -hz + 2.0 * hz * j as f64 / (nz - 1) as f64);
        for (&(i, j), _) in whole.iter().filter(|e| *e.1) {
            for (a, b) in [(i + 1, j), (i, j + 1)] {
                let edge = if a > i { j == 0 || j == nz - 1 } else { i == 0 || i == nx - 1 };
                if edge && whole.get(&(a, b)) == Some(&true) {
                    let ((x0, z0), (x1, z1)) = (at(i, j), at(a, b));
                    let c = self.shade(i * 7 + j + 60);
                    self.span((x0 - rad, x1 + rad), (y, y + rad * 1.5), (z0 - rad, z1 + rad), c, CUT);
                }
            }
        }
        // The room inside, open to the front
        let (rx, rz) = (hx * 0.56, hz * 0.62);
        let c = self.shade(4);
        for s in [-1.0, 1.0] {
            self.span(if s > 0.0 { (rx - 1.2, rx) } else { (-rx, -rx + 1.2) }, (0.0, tall * 0.86), (-rz, rz), c, CUT);
            self.span(if s > 0.0 { (rx * 0.38, rx) } else { (-rx, -rx * 0.38) }, (0.0, tall * 0.86), (-rz, -rz + 1.2), c, CUT);
        }
        self.span((-rx, rx), (0.0, tall * 0.86), (rz - 1.2, rz), c, CUT);
        self.altar(0.0, k * 0.055);
    }
}

/// Looks for the gate far away that belongs to this one, usually on the other world.
#[derive(Debug)]
pub struct Beyond {
    pub from: RuinId,
    tries: i32,
    cells: Vec<RuinId>,
    pub to: Option<RuinId>,
    pub done: bool,
}

impl Beyond {
    pub fn new(from: RuinId) -> Beyond {
        Beyond { from, tries: 0, cells: Vec::new(), to: None, done: false }
    }

    /// One small step, see [`find`].
    pub fn step(&mut self, effort: u32) {
        if self.done {
            return;
        }
        let Some(&id) = self.cells.last() else {
            let (k, f) = (self.tries, self.from);
            if k == 8 {
                self.done = true;
                return;
            }
            self.tries += 1;
            let h = |n: i32| hash3a(f.c[0], f.c[1], f.c[2], 47_000 + n);
            let moon = if k < 6 { !f.moon } else { f.moon };
            let y = 1.7 * h(k * 3) - 0.85;
            let a = TAU * h(k * 3 + 1);
            let d = DVec3::new(a.cos() * (1.0 - y * y).sqrt(), y, a.sin() * (1.0 - y * y).sqrt());
            if moon || terrain_height(d.x, d.y, d.z, 200.0) > 20.0 {
                self.cells = cells_around(moon, d, if moon { 60_000.0 } else { 120_000.0 });
                self.cells.reverse();
            }
            return;
        };
        if let Some(r) = find(id, effort) {
            self.cells.pop();
            if let Some(r) = r.filter(|r| r.relic == Gate && !r.sunken) {
                self.to = Some(r.id);
                self.done = true;
            }
        }
    }
}

/// The same at once.
pub fn beyond(id: RuinId) -> Option<RuinId> {
    let mut b = Beyond::new(id);
    while !b.done {
        b.step(u32::MAX);
    }
    b.to
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Many of every kind, on the ground, clear of what stands there already; and quick to find and to build.
    #[test]
    fn ruins_are_many_varied_and_stand_well() {
        let mut kinds: HashMap<(bool, Relic), usize> = HashMap::default();
        for (moon, lat, lon, reach) in [(true, 10.0f64, 150.0f64, 70_000.0), (true, -40.0, 20.0, 60_000.0), (false, 44.36, -120.58, 170_000.0), (false, 20.0, 10.0, 170_000.0), (false, -20.0, 30.0, 150_000.0), (false, 32.5, 137.7, 150_000.0)] {
            let (la, lo) = (lat.to_radians(), lon.to_radians());
            let d = DVec3::new(la.cos() * lo.cos(), la.sin(), la.cos() * lo.sin());
            let ids = cells_around(moon, d, reach);
            let t = std::time::Instant::now();
            let mut worst = 0.0f64;
            let found: Vec<_> = ids.iter().filter_map(|i| { let t = std::time::Instant::now(); let r = get(*i); worst = worst.max(t.elapsed().as_secs_f64() * 1e3); r }).collect();
            let ms = t.elapsed().as_secs_f64() * 1e3;
            println!("RUINS moon {moon} at {lat},{lon}: {} in {} cells, {:.2} ms a cell, worst {worst:.0} ms", found.len(), ids.len(), ms / ids.len() as f64);
            for r in found {
                *kinds.entry((moon, r.relic)).or_default() += 1;
                let t = std::time::Instant::now();
                let g = r.build();
                let ms = t.elapsed().as_secs_f64() * 1e3;
                let verts = g.verts.len() / 10 + g.drift.0.len() / 10;
                assert!(verts > 100 && verts < 90_000, "{} has {verts}", r.name());
                assert!(ms < 400.0, "{} takes {ms:.0} ms", r.name());
                let all = || g.verts.chunks(10).chain(g.drift.0.chunks(10));
                assert!(all().all(|v| v.iter().all(|x| x.is_finite())), "{}", r.name());
                let far = all().map(|v| v[0].hypot(v[1]).hypot(v[2]) as f64).fold(0.0, f64::max);
                if far >= r.s.radius {
                    let v = all().max_by(|a, b| a[0].hypot(a[1]).hypot(a[2]).total_cmp(&b[0].hypot(b[1]).hypot(b[2]))).unwrap();
                    println!("FAR {:?} mat {}", r.s.to_local(DVec3::new(v[0] as f64, v[1] as f64, v[2] as f64)), v[9]);
                }
                assert!(far < r.s.radius, "{} reaches {far:.0} of {:.0}", r.name(), r.s.radius);
                assert_eq!(cell_at(moon, r.s.up), r.id);
                assert_eq!(r.id.to_string().parse::<RuinId>(), Ok(r.id));
                // Where one arrives there is room
                if r.sunken {
                    println!("SUNKEN {} floor {:.0}", r.name(), r.s.center.len() - R_EARTH);
                }
                let (p, look) = r.approach();
                let h = p.len() - radius(moon);
                assert!(h > height(moon, p.normalize()) + 3.0 && look.dist(p) > 20.0, "{} {h:.1} over {:.1}", r.name(), height(moon, p.normalize()));
                assert!(moon || r.sunken == (h < 0.0), "{} sunken {} {h:.0}, floor {:.0}", r.name(), r.sunken, r.s.center.len() - radius(moon));
            }
        }
        for k in RELICS {
            println!("RUIN {}: earth {}, moon {}", k.label(), kinds.get(&(false, k)).unwrap_or(&0), kinds.get(&(true, k)).unwrap_or(&0));
            assert!(kinds.contains_key(&(false, k)) || kinds.contains_key(&(true, k)), "no {}", k.label());
        }
    }

    fn first(moon: bool, k: Relic) -> Rc<Ruin> {
        let d = if moon { DVec3::new(-0.8, 0.2, 0.56) } else { DVec3::new(0.35, 0.40, 0.85) }.normalize();
        cells_around(moon, d, if moon { 120_000.0 } else { 300_000.0 }).into_iter().filter_map(get).find(|r| r.relic == k && !r.sunken).unwrap()
    }

    /// Into the pyramid, up its stairs, up the tower and through the maze to the middle.
    #[test]
    fn the_ways_into_the_ruins_are_open() {
        for moon in [true, false] {
            let r = first(moon, StepPyramid);
            let g = r.build();
            let b = r.s.flat * 0.68;
            let mut z = -b - 8.0;
            let mut y = 0.0;
            while z < -4.5 {
                assert!(g.push_out(DVec3::new(0.0, y + 0.95, z), 0.4, false).is_none(), "{} blocked at {z}", r.name());
                y = g.ground([0.0, y + 0.9, z]).unwrap_or(y);
                z += 0.25;
            }
            // Up one of the sides
            let (mut x, mut y) = (b * 1.3, 0.0);
            while x > 4.0 {
                let n = g.ground([x, y + 0.9, 0.0]).unwrap_or(y);
                assert!(n - y < 0.5, "a step of {} at {x}", n - y);
                y = n;
                x -= 0.1;
                if y > 0.0 && g.push_out(DVec3::new(x, y + 0.95, 0.0), 0.3, false).is_some() { break; }
            }
            assert!(y > b * 0.55, "only up to {y} of {b}");
            let r = first(moon, Maze);
            let g = r.build();
            let half = r.s.flat * 0.70;
            // Flood it from outside the door
            let k = 0.5;
            let n = (half / k) as i32 + 4;
            let mut seen = std::collections::HashSet::new();
            let mut q = vec![(0i32, -n)];
            while let Some((i, j)) = q.pop() {
                if i.abs() > n || j.abs() > n || !seen.insert((i, j)) { continue; }
                if g.push_out(DVec3::new(i as f64 * k, 0.95, j as f64 * k), 0.35, false).is_some() { continue; }
                q.extend([(i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)]);
            }
            assert!(seen.contains(&(0, (3.0 / k) as i32 + 6)) , "{}: no way to the middle", r.name());
        }
    }

    #[test]
    fn gates_lead_somewhere() {
        for moon in [true, false] {
            let r = first(moon, Gate);
            let t = std::time::Instant::now();
            let b = beyond(r.id).and_then(get).expect("nothing beyond");
            println!("GATE {} -> {} on the moon: {} in {:.0} ms", r.name(), b.name(), b.id.moon, t.elapsed().as_secs_f64() * 1e3);
            assert!(b.relic == Gate && b.id != r.id);
        }
    }
}
