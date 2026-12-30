//! Where people live. Every town on Earth is decided here before anything is built: its site, size class,
//! radius, population and name follow from the terrain alone, so any thread, tile or map asking about the
//! same place gets the same answer.
//!
//! One candidate site per L11 tile (~4.9 km). Broad, level, dry, watered land in a mild climate scores high;
//! the best sites of a neighbourhood grow into large and medium cities, the rest stay towns and villages.

use std::cell::RefCell;
use crate::quick::{HashMap, HashSet};

use crate::math::DVec3;
use crate::noise::hash3a;
use crate::road_net::{classify_settlement_tier, tangent_to_dir, SettlementTier};
use crate::terrain::{terrain_features, terrain_height, terrain_moisture, R_EARTH};
use crate::town_shape::{in_belt, Shape};
use crate::tiles::{cube_to_sphere_dir, sphere_dir_to_tile_key, TileKey};
use crate::regional::Culture;

/// One settlement.
#[derive(Clone, Copy, Debug)]
pub struct CityHubInfo {
    /// `(face, ix, iy)` of its L11 tile.
    pub id: (u8, i32, i32),
    pub dir: DVec3,
    pub east: DVec3,
    pub north: DVec3,
    pub tier: SettlementTier,
    /// Size on the 0..1 scale of `classify_settlement_tier`.
    pub urban: f64,
    /// Radius (m) of the built-up area on open ground. Real outlines follow the terrain (`city_plan`).
    pub radius: f64,
    pub population: u32,
    /// Bearing of the industrial district in the hub's `(east, north)` frame: the lowest level ground around.
    pub industrial_angle: f64,
    /// Outline on open ground.
    pub shape: Shape,
    water: Water,
    elev: f64,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Water {
    None,
    River,
    Coast,
}

#[derive(Clone, Copy)]
struct Site {
    dir: DVec3,
    /// Climate, soil, water and trade at the spot itself (0..1).
    live: f64,
    /// Share of buildable land within 1.3 km.
    land: f64,
    industrial_angle: f64,
    water: Water,
    elev: f64,
    /// Order among neighbours: mostly habitability, plus a little history.
    rank: f64,
}

impl Site {
    fn score(&self) -> f64 {
        self.land * (0.35 + 0.65 * self.live)
    }

    /// Largest class the land could carry.
    fn potential(&self) -> SettlementTier {
        match self.score() {
            s if s >= 0.72 => SettlementTier::Metropolis,
            s if s >= 0.50 => SettlementTier::City,
            s if s >= 0.24 => SettlementTier::Town,
            _ => SettlementTier::Village,
        }
    }
}

pub fn hub_frame(dir: DVec3) -> (DVec3, DVec3) {
    let east = if dir.y.abs() < 0.92 { DVec3::Y } else { DVec3::X }.cross(dir).normalize();
    (east, dir.cross(east).normalize())
}

fn height(d: DVec3) -> f64 {
    terrain_height(d.x, d.y, d.z, 25.0)
}

/// Best spot among 4x4 probes of a tile, with its livability.
fn best_probe(level: u8, face: u8, ix: i32, iy: i32) -> Option<(DVec3, f64)> {
    crate::rivers::siting(|| probe(level, face, ix, iy))
}

fn probe(level: u8, face: u8, ix: i32, iy: i32) -> Option<(DVec3, f64)> {
    let scale = 2.0 / (1i32 << level) as f64;
    let mut best: Option<(DVec3, f64)> = None;
    for i in 0..16 {
        let u = -1.0 + (ix as f64 + ((i % 4) as f64 + 0.5) / 4.0) * scale;
        let v = -1.0 + (iy as f64 + ((i / 4) as f64 + 0.5) / 4.0) * scale;
        let d = cube_to_sphere_dir(face, u, v);
        let h = height(d);
        if !(24.0..900.0).contains(&h) {
            continue;
        }
        let (e, n) = hub_frame(d);
        let step = |a: DVec3| (height(d.add(a.scale(35.0 / R_EARTH)).normalize()) - h).abs();
        let slope = step(e).max(step(n)) / 35.0;
        if slope > 0.13 {
            continue;
        }
        let live = terrain_features(d.x, d.y, d.z, h, slope, terrain_moisture(d.x, d.y, d.z)).urban;
        if live > 0.14 && best.map_or(true, |b| live > b.1) {
            best = Some((d, live));
        }
    }
    best
}

type TileId = (u8, i32, i32);

/// Look up or compute, dropping everything once the cache is full.
macro_rules! cached {
    ($cap:expr, $kt:ty, $key:expr, $ty:ty, $make:expr) => {{
        thread_local! {
            static CACHE: std::cell::RefCell<crate::quick::HashMap<$kt, $ty>> = Default::default();
        }
        let key: $kt = $key;
        if let Some(hit) = CACHE.with(|c| c.borrow().get(&key).cloned()) {
            return hit;
        }
        let made: $ty = $make;
        CACHE.with(|c| {
            let mut map = c.borrow_mut();
            if map.len() > $cap {
                map.clear();
            }
            map.insert(key, made.clone());
        });
        made
    }};
}
pub(crate) use cached;

fn in_grid(level: u8, (_, ix, iy): TileId) -> bool {
    let n = 1i32 << level;
    (0..n).contains(&ix) && (0..n).contains(&iy)
}

fn site(id: TileId) -> Option<Site> {
    if !in_grid(11, id) {
        return None;
    }
    cached!(16384, TileId, id, Option<Site>, crate::rivers::siting(|| survey(id)))
}

fn survey(id: TileId) -> Option<Site> {
    let (dir, live) = best_probe(11, id.0, id.1, id.2)?;
    if crate::wonders::keep_clear(dir) || crate::coasts::near(dir).is_some() || crate::basin::near(dir).is_some() {
        return None;
    }
    let (east, north) = hub_frame(dir);
    let (mut good, mut elev, mut water) = (0, 0.0, Water::None);
    let mut sectors = [(0.0f64, 0.0f64); 8];
    const PROBES: usize = 24;
    for i in 0..PROBES {
        let a = i as f64 * std::f64::consts::TAU / 8.0 + 0.4;
        let r = 1300.0 * ((i / 8) as f64 + 1.0) / 3.0;
        let (x, z) = (r * a.cos(), r * a.sin());
        let d = tangent_to_dir(dir, east, north, x, z);
        let h = height(d);
        elev += h.max(0.0) / PROBES as f64;
        let (ex, ez) = if i % 2 == 0 { (40.0, 0.0) } else { (0.0, 40.0) };
        let slope = (height(tangent_to_dir(dir, east, north, x + ex, z + ez)) - h).abs() / 40.0;
        let f = terrain_features(d.x, d.y, d.z, h, slope, terrain_moisture(d.x, d.y, d.z));
        if h < 1.0 {
            water = Water::Coast;
        } else if f.river > 0.2 && water == Water::None {
            water = Water::River;
        }
        let ok = (24.0..880.0).contains(&h) && slope < 0.11 && f.river < 0.08 && f.canyon < 0.12;
        good += ok as usize;
        let s = &mut sectors[i % 8];
        s.0 += if ok { 1.0 } else { 0.0 };
        s.1 += h;
    }
    // Heavy industry takes level ground, the lower the better: towards water, away from the hills
    let best = (0..8)
        .max_by(|&a, &b| {
            let v = |i: usize| sectors[i].0 * 40.0 - sectors[i].1 / 3.0 + 6.0 * hash3a(id.1, id.2, i as i32, 53);
            v(a).total_cmp(&v(b))
        })
        .unwrap();
    let land = good as f64 / PROBES as f64;
    let mut s = Site { dir, live, land, industrial_angle: best as f64 * std::f64::consts::TAU / 8.0 + 0.4, water, elev, rank: 0.0 };
    s.rank = s.score() + 0.14 * hash3a(id.1, id.2, id.0 as i32 + 11, 90_113);
    Some(s)
}

/// No village or town stands closer than this to a city, nor closer than `TOWN_GAP_M` to a better-placed town.
const GREEN_BELT_M: f64 = 3200.0;
const TOWN_GAP_M: f64 = 2300.0;
/// In the belts cities stand as close as this, and towns nestle up to them.
const BELT_GAP_M: f64 = 3000.0;
const BELT_TOWN_M: f64 = 2550.0;
/// Cities of a belt within this distance grow towards each other.
const BELT_REACH_M: f64 = 6000.0;

/// Class of a site after competing with its neighbours: a plain does not turn into one endless city.
fn tier_of(id: TileId) -> Option<SettlementTier> {
    cached!(16384, TileId, id, Option<SettlementTier>, {
        site(id).map(|s| {
            let p = s.potential();
            let leads = |r: i32| {
                (-r..=r).all(|dy| {
                    (-r..=r).all(|dx| {
                        (dx, dy) == (0, 0)
                            || site((id.0, id.1 + dx, id.2 + dy)).map_or(true, |o| o.rank < s.rank || o.potential() < SettlementTier::City)
                    })
                })
            };
            if p == SettlementTier::Metropolis && leads(2) {
                p
            } else if p >= SettlementTier::City && leads(1) {
                SettlementTier::City
            } else if p >= SettlementTier::City && in_belt(s.dir) && {
                // One of a chain of cities, if the greater ones leave it room
                (-1..=1).all(|dy| (-1..=1).all(|dx| {
                    (dx, dy) == (0, 0) || site((id.0, id.1 + dx, id.2 + dy)).map_or(true, |o| {
                        o.rank < s.rank || o.potential() < SettlementTier::City || o.dir.dist(s.dir) * R_EARTH > BELT_GAP_M
                    })
                }))
            } {
                SettlementTier::City
            } else {
                p.min(SettlementTier::Town)
            }
        })
    })
}

/// The settlement of one L11 tile, if it has any.
pub fn settlement(id: TileId) -> Option<CityHubInfo> {
    if !in_grid(11, id) {
        return None;
    }
    if let Some(hit) = FOUND.with_borrow(|m| m.get(&id).copied()) {
        return hit;
    }
    let made = found(id);
    FOUND.with_borrow_mut(|m| {
        if m.len() > 16384 {
            m.clear();
        }
        m.insert(id, made);
    });
    made
}

thread_local! {
    static FOUND: RefCell<HashMap<TileId, Option<CityHubInfo>>> = RefCell::new(HashMap::default());
}

thread_local! {
    /// Does somebody else work out what is not known here, see `leave_to_others`?
    static OTHERS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static ROUGH: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static WISHES: RefCell<Vec<TileKey>> = const { RefCell::new(Vec::new()) };
}

/// Tiles are surveyed in squares of so many a side: those of this level.
pub const BLOCK_LEVEL: u8 = 9;

/// From now on the functions that work with a budget only tell what is known, and wish for the rest: another thread is
/// to [`survey_block`] it, and what it finds goes to [`adopt`].
pub fn leave_to_others(on: bool) {
    OTHERS.set(on);
    WISHES.take();
}

pub fn others() -> bool {
    OTHERS.get()
}

fn wish(k: TileKey) {
    WISHES.with_borrow_mut(|w| if w.len() < 32 && !w.contains(&k) { w.push(k) });
}

fn block_of(id: TileId) -> TileKey {
    TileKey { face: id.0, level: BLOCK_LEVEL, ix: id.1 as u32 >> (11 - BLOCK_LEVEL), iy: id.2 as u32 >> (11 - BLOCK_LEVEL) }
}

/// What has been wished for since the last call, the most urgent first. Whoever still needs it wishes again.
pub fn wishes() -> Vec<TileKey> {
    WISHES.take()
}

/// The tiles of a wish: a square, or one of level 11 and those around it.
fn tiles_of(k: TileKey) -> impl Iterator<Item = TileId> {
    let (first, side) = if k.level == 11 { ((k.ix as i32 - 1, k.iy as i32 - 1), 3) } else { let n = 1i32 << (11 - k.level); ((k.ix as i32 * n, k.iy as i32 * n), n) };
    (0..side * side).map(move |i| (k.face, first.0 + i % side, first.1 + i / side)).filter(|id| in_grid(11, *id))
}

pub type Survey = (TileId, Option<CityHubInfo>);

/// All settlements of a wish.
pub fn survey_block(k: TileKey) -> Vec<Survey> {
    tiles_of(k).map(|id| (id, settlement(id))).collect()
}

pub fn adopt(found: Vec<Survey>) {
    FOUND.with_borrow_mut(|m| {
        if m.len() > 16384 {
            m.clear();
        }
        m.extend(found);
    });
}

/// Have the land around `d` surveyed, up to `rings` tiles away, the nearest first. Is it done?
pub fn have_surveyed(d: DVec3, rings: i32) -> bool {
    let k = sphere_dir_to_tile_key(d, 11);
    let mut done = true;
    for r in 0..=rings {
        for id in (-r..=r).flat_map(|y| (-r..=r).map(move |x| (x, y))).filter(|o| o.0.abs().max(o.1.abs()) == r).map(|(x, y)| (k.face, k.ix as i32 + x, k.iy as i32 + y)) {
            if !explored(id) {
                done = false;
                wish(block_of(id));
            }
        }
    }
    done
}

/// May the land around `d` be asked about without much ado?
pub fn known_around(d: DVec3) -> bool {
    !others() || have_surveyed(d, 1)
}

/// The heights asked for in `f` need not be right next to a town nobody knows of yet, if that is being found out.
pub fn roughly<T>(f: impl FnOnce() -> T) -> T {
    let was = ROUGH.replace(true);
    let out = f();
    ROUGH.set(was);
    out
}

/// Is it better to do without the settlement of this tile for now?
pub(crate) fn can_wait(id: TileId) -> bool {
    if !(ROUGH.get() && OTHERS.get()) || explored(id) {
        return false;
    }
    wish(block_of(id));
    true
}

/// Has [`settlement`] been asked for this tile already? To work it out takes long.
pub(crate) fn explored(id: TileId) -> bool {
    !in_grid(11, id) || FOUND.with_borrow(|m| m.contains_key(&id))
}

/// Radius (m), residents per km2 and place on the urban scale.
fn size_of(tier: SettlementTier, q: f64) -> (f64, f64, f64) {
    match tier {
        SettlementTier::Metropolis => (1130.0 + 620.0 * (q - 0.72).max(0.0), 27_000.0, 0.70 + 0.2 * q),
        SettlementTier::City => (800.0 + 420.0 * (q - 0.50).clamp(0.0, 0.5), 20_000.0, 0.46 + 0.14 * q),
        SettlementTier::Town => (400.0 + 420.0 * (q - 0.24).clamp(0.0, 0.45), 4_300.0, 0.28 + 0.12 * q),
        SettlementTier::Village => (190.0 + 420.0 * q.min(0.24), 1_150.0, 0.15 + 0.3 * q.min(0.24)),
    }
}

/// The nearest cities of the belt, as far as they lie in different directions: bearing, and distance to the
/// border with them in own radii.
fn links_of(id: TileId, s: &Site, tier: SettlementTier, radius: f64) -> Vec<(f64, f64)> {
    let mut links: Vec<(f64, f64)> = Vec::new();
    if tier < SettlementTier::Town || !in_belt(s.dir) {
        return links;
    }
    let (east, north) = hub_frame(s.dir);
    let mut near: Vec<(f64, f64, f64)> = (0..25)
        .filter_map(|i| {
            let o = (id.0, id.1 + i % 5 - 2, id.2 + i / 5 - 2);
            let (os, ot) = (site(o)?, tier_of(o)?);
            let (x, z) = crate::city_plan::dir_to_tangent(s.dir, east, north, os.dir);
            let d = x.hypot(z);
            // `city_plan` draws the border in proportion to the radii
            (o != id && ot >= SettlementTier::City && d < BELT_REACH_M).then(|| (d, z.atan2(x), d / (radius + size_of(ot, os.score()).0)))
        })
        .collect();
    near.sort_by(|a, b| a.0.total_cmp(&b.0));
    for (_, a, far) in near {
        if links.iter().all(|l| (l.0 - a).cos() < 0.45) {
            links.push((a, far));
        }
    }
    links
}

fn found(id: TileId) -> Option<CityHubInfo> {
    let s = site(id)?;
    let tier = tier_of(id)?;
    let belt = in_belt(s.dir);
    if tier < SettlementTier::City {
        for dy in -1..=1 {
            for dx in -1..=1 {
                let o = (id.0, id.1 + dx, id.2 + dy);
                if o == id {
                    continue;
                }
                let (Some(os), Some(ot)) = (site(o), tier_of(o)) else { continue };
                let gap = os.dir.dist(s.dir) * R_EARTH;
                if gap < if ot >= SettlementTier::City { if belt { BELT_TOWN_M } else { GREEN_BELT_M } } else if os.rank > s.rank { TOWN_GAP_M } else { 0.0 } {
                    return None;
                }
            }
        }
    }
    let q = s.score();
    let (radius, density, urban) = size_of(tier, q);
    debug_assert_eq!(classify_settlement_tier(urban), tier);
    // What they build towards each other comes on top
    let shape = Shape::of(CityHubInfo::seed_of(id), tier as usize, s.industrial_angle, s.water == Water::Coast, &links_of(id, &s, tier, radius));
    let people = shape.area / 0.92 * std::f64::consts::PI * (radius * 1e-3).powi(2) * density * (0.6 + 0.4 * s.land) * (0.88 + 0.24 * hash3a(id.1, id.2, 71, 5));
    let (east, north) = hub_frame(s.dir);
    Some(CityHubInfo {
        shape,
        id,
        dir: s.dir,
        east,
        north,
        tier,
        urban,
        radius,
        population: people as u32,
        industrial_angle: s.industrial_angle,
        water: s.water,
        elev: s.elev,
    })
}

impl CityHubInfo {
    pub fn seed(&self) -> i32 {
        Self::seed_of(self.id)
    }

    fn seed_of(id: TileId) -> i32 {
        (id.0 as i32).wrapping_mul(73_856_093) ^ id.1.wrapping_mul(19_349_663) ^ id.2.wrapping_mul(83_492_791)
    }

    /// Radius of the built-up area on open ground in one direction of the hub's `(east, north)` frame.
    pub fn radius_towards(&self, angle: f64) -> f64 {
        self.radius * self.shape.reach(angle)
    }

    /// Cities grow as neon megacities; towns and villages keep regional architecture.
    pub fn is_coastal(&self) -> bool {
        self.water == Water::Coast
    }

    /// The cultural sphere the settlement belongs to.
    pub fn culture(&self) -> crate::regional::Culture {
        crate::regional::culture_at(self.dir, hash3a(self.id.1, self.id.2, 88, self.seed()))
    }

    pub fn is_neon(&self) -> bool {
        self.tier >= SettlementTier::City
    }

    /// Unique number, small enough for JavaScript.
    pub fn number(&self) -> u32 {
        (self.id.0 as u32) << 22 | (self.id.1 as u32) << 11 | self.id.2 as u32
    }

    pub fn tier_label(&self) -> &'static str {
        match self.tier {
            SettlementTier::Metropolis => "大都市",
            SettlementTier::City => "中都市",
            SettlementTier::Town => "小都市",
            SettlementTier::Village => "村",
        }
    }

    /// Name with the usual suffix: kanji place names in the Far East, transliterated ones elsewhere.
    pub fn name(&self) -> String {
        let r = |k: i32, n: usize| ((hash3a(self.id.1, self.id.2, k, self.seed()) * n as f64) as usize).min(n - 1);
        let culture = self.culture();
        let pick = |k: i32, words: &str| -> String {
            let w: Vec<&str> = words.split(' ').collect();
            w[r(k, w.len())].to_string()
        };
        let end = match self.tier {
            SettlementTier::Metropolis | SettlementTier::City => "市",
            SettlementTier::Town => "町",
            SettlementTier::Village => "村",
        };
        if culture == Culture::Eastern {
            let tail = match self.water {
                Water::Coast => "浜 浦 崎 津 湊 磯 潮 島",
                Water::River => "川 瀬 橋 沢 江 淵 渡 洲",
                Water::None if self.elev > 260.0 => "山 丘 峰 坂 台 岳 谷 森",
                Water::None => "野 原 田 里 代 塚 宮 木",
            };
            let head = pick(1, "青 白 赤 黒 金 銀 朝 夕 星 月 天 雲 風 霧 雪 桜 松 竹 梅 楓 柳 藤 萩 鶴 鷹 鳴 龍 神 高 長 広 大 若 古 新 北 南 東 西 中 上 清 深 早 春 秋 千 八");
            let mid = if r(2, 10) < 4 { pick(3, "見 ヶ 之 井 美 沼 戸 倉 城 石 岩 尾") } else { String::new() };
            return format!("{head}{mid}{}{end}", pick(4, tail));
        }
        let (a, b, c) = match culture {
            Culture::Northern => (
                "ヴァル ノル リン ハル スヴェ エル フィヨ グラン トル オス ベル ヘル ケル アル ロス ビョル",
                "デ ム ン リ ゲ ダ ス",
                "ハイム ベルク ストラ ヴィーク ダール フェルト ブルク ホルム ネス ヘイム",
            ),
            Culture::Desert => (
                "アル ファ タジ ザ カル マル シラ ナジ サマ バス ハム ラシ イス ティム ダマ ケル",
                "ラ ジ ディ ル マ リ ナ",
                "ザード バード ファーン カンド ディーン マーン ハーラ スーク アーバ ジール",
            ),
            Culture::Stepped => (
                "テオ チチ トラ パレ ウシュ ティカ コパ クス マチ ショチ カラ オル ヤシュ シバ メシ トゥル",
                "カ ティ ル マ チャ",
                "ワカン イツァ テペック ンケ マル カル トラン パン ルコ チトラン",
            ),
            Culture::Southern => (
                "マド タン ヴァラ カン ハイ デ チェン プラ ナガ スリ ラジ マハ インド ボロ ジャイ アナ",
                "ラ ダ ニ ジャ ヴァ",
                "プーラム ナガル プール ガンジ パッティ ジャヤ バード プトラ コタ プラム",
            ),
            Culture::Savanna => (
                "トン ジェ ガオ ワガ ザン バマ クマ キン カノ ルサ ンゴ モプ アシャ マラ ウガ ビン",
                "ブ ン バ ワ ド",
                "クトゥ ンネ ドゥグ バブエ シ ビル ンバ サカ ラレ ボロ",
            ),
            Culture::Oceanic => (
                "ワイ アオ トンガ ロト パペ ハナ マウ ラロ タウ ホノ コナ ウル ヌク ファレ ナン カイ",
                "ロ ラ ア キ ナ",
                "テア ランギ ルル キキ マトル ロア トンガ ポ モアナ アロファ",
            ),
            _ => (
                "ウェスト イースト リバー ノース グリーン ストーン オーク メイプル レイク ブルー クリア シルバー サマー ハイ フォレ ブライト ゴールド レッド",
                "",
                "トン フィールド フォード デール ブリッジ ヒル ポート ヘイブン ウッド クレスト ランド サイド",
            ),
        };
        let mid = if !b.is_empty() && r(2, 10) < 5 { pick(3, b) } else { String::new() };
        format!("{}{mid}{}{end}", pick(1, a), pick(4, c))
    }
}

/// Settlements whose tile lies within `rings` L11 tiles of `key`'s.
pub fn settlements_around(key: TileKey, rings: i32) -> Vec<CityHubInfo> {
    let k = if key.level >= 11 {
        let s = key.level - 11;
        ((key.ix >> s) as i32, (key.iy >> s) as i32)
    } else {
        let s = 11 - key.level;
        (((key.ix << s) + (1 << s) / 2) as i32, ((key.iy << s) + (1 << s) / 2) as i32)
    };
    (-rings..=rings)
        .flat_map(|dy| (-rings..=rings).map(move |dx| (dx, dy)))
        .filter_map(|(dx, dy)| settlement((key.face, k.0 + dx, k.1 + dy)))
        .collect()
}

pub fn collect_nearby_city_hubs(key: TileKey) -> Vec<CityHubInfo> {
    settlements_around(key, 3)
}

/// Settlement whose centre is nearest, with the distance in metres.
pub fn nearest_hub(hubs: &[CityHubInfo], p: DVec3) -> Option<(&CityHubInfo, f64)> {
    hubs.iter().map(|h| (h, h.dir.dist(p) * R_EARTH)).min_by(|a, b| a.1.total_cmp(&b.1))
}

/// Built-up density (0..1) seen from far enough away that a town is only a patch: no plan needed.
pub fn density_from_afar(hubs: &[CityHubInfo], p: DVec3, spacing: f64) -> f64 {
    hubs.iter()
        .map(|h| {
            let far = h.dir.dist(p) * R_EARTH;
            let r = if far < h.radius * 3.0 {
                let rel = p.sub(h.dir);
                h.radius_towards(rel.dot(h.north).atan2(rel.dot(h.east)))
            } else {
                h.radius
            };
            let t = far / (r + spacing * 0.6);
            let peak = [0.35, 0.55, 0.85, 1.0][h.tier as usize];
            peak * (1.0 - crate::math::smoothstep(0.35, 1.25, t))
        })
        .fold(0.0, f64::max)
}

/// How settled a region is, for views so wide that single towns no longer show: population belts and lights
/// from orbit.
#[inline]
pub fn regional_prior(
    d: DVec3,
    h: f64,
    slope: f64,
    moisture: f64,
    spacing: f64,
) -> f64 {
    if h < 14.0 || h > 1150.0 {
        return 0.0;
    }
    let lat_norm = d.y.clamp(-1.0, 1.0).asin().abs() / (std::f64::consts::PI * 0.5);
    if lat_norm >= 0.74 || moisture < -0.58 {
        return 0.0;
    }
    let orbital_t = crate::math::smoothstep(1_800.0, 18_000.0, spacing);
    let max_sl = 0.13 + 0.07 * orbital_t;
    if slope >= max_sl {
        return 0.0;
    }

    let hab_lat = 1.0 - crate::math::smoothstep(0.56, 0.72, lat_norm);
    let hab_slope = 1.0 - crate::math::smoothstep(0.045, max_sl, slope);
    let hab_elev = crate::math::smoothstep(14.0 + 10.0 * (1.0 - orbital_t), 40.0, h)
        * (1.0 - crate::math::smoothstep(450.0, 920.0 + 220.0 * orbital_t, h));
    let hab_moist = crate::math::smoothstep(-0.55, -0.10, moisture);
    let coast_bonus = (0.22 + 0.08 * orbital_t)
        * crate::math::smoothstep(18.0, 42.0, h)
        * (1.0 - crate::math::smoothstep(85.0, 220.0 + 180.0 * orbital_t, h));

    let reg_pop = crate::noise::grad_fbm3(d.x * 22.0, d.y * 22.0, d.z * 22.0, crate::terrain::SEED + 911, 3, 0.0, 0.0);
    // At very coarse orbital vertex spacing (>15 km), fade high-freq city_blob into regional metro density
    // so small cities never Nyquist-alias away on L0..L4 orbital meshes (earth_fs restores crisp clusters per-pixel!).
    let blob_w = 1.0 - crate::math::smoothstep(12_000.0, 48_000.0, spacing);
    let raw_metro = if blob_w > 0.01 {
        let city_blob = crate::noise::grad_fbm3(d.x * 175.0, d.y * 175.0, d.z * 175.0, crate::terrain::SEED + 929, 3, 0.0, 0.0);
        let fine_m = reg_pop * 0.45 + city_blob * 0.55;
        let orb_m = reg_pop * 0.85 + 0.14;
        fine_m * blob_w + orb_m * (1.0 - blob_w) + coast_bonus
    } else {
        reg_pop * 0.85 + 0.14 + coast_bonus
    };

    let thresh_lo = 0.16 - 0.05 * orbital_t;
    crate::math::clamp01(crate::math::smoothstep(thresh_lo, 0.50, raw_metro) * hab_lat * hab_slope * hab_elev * hab_moist)
}

/// Built-up density over one terrain tile: from the town plans up close, from their outlines farther away and
/// from the regional belts as seen from orbit.
pub struct Urbanity {
    hubs: Vec<CityHubInfo>,
    plans: Vec<std::rc::Rc<crate::city_plan::CityPlan>>,
    spacing: f64,
    prior: f64,
}

impl Urbanity {
    pub fn of_tile(key: TileKey, center: DVec3, spacing: f64) -> Self {
        let prior = crate::math::smoothstep(450.0, 1000.0, spacing);
        let (mut hubs, mut plans) = (Vec::new(), Vec::new());
        if key.level >= 12 {
            plans = crate::city_plan::plans_near(center, 7000.0 / (1u32 << (key.level - 11)) as f64);
        } else if prior < 1.0 {
            hubs = settlements_around(key, (1 << (11 - key.level)) / 2 + 1);
        }
        Self { hubs, plans, spacing, prior }
    }

    pub fn at(&self, d: DVec3, h: f64, slope: f64, moisture: f64) -> f64 {
        let town = density_from_afar(&self.hubs, d, self.spacing).max(self.plans.iter().map(|p| p.density(d)).fold(0.0, f64::max));
        if self.prior > 0.0 {
            town * (1.0 - self.prior) + regional_prior(d, h, slope, moisture, self.spacing) * self.prior
        } else {
            town
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// Radar and travel
// ---------------------------------------------------------------------------------------------------------

/// A settlement as seen from the player.
#[derive(Clone, Copy)]
pub struct RadarTown {
    pub hub: CityHubInfo,
    pub dx_km: f32,
    pub dz_km: f32,
    pub dist_km: f32,
}

thread_local! {
    static KNOWN: RefCell<HashMap<TileId, Option<CityHubInfo>>> = RefCell::new(HashMap::default());
}

/// [`settlement`] that answers `None` for unexplored tiles once `budget` new ones have been worked out.
thread_local! {
    /// How many tiles not seen before may still be looked at, whether anybody lives there or not.
    static LOOKS: std::cell::Cell<u32> = const { std::cell::Cell::new(u32::MAX) };
}

fn settlement_budgeted(id: TileId, budget: &mut u32) -> Option<Option<CityHubInfo>> {
    if let Some(hit) = KNOWN.with(|c| c.borrow().get(&id).copied()) {
        return Some(hit);
    }
    if OTHERS.get() {
        if !explored(id) {
            wish(block_of(id));
            return None;
        }
        return Some(settlement(id));
    }
    if *budget == 0 || LOOKS.get() == 0 {
        return None;
    }
    LOOKS.set(LOOKS.get() - 1);
    // Open sea and wilderness cost almost nothing
    if site(id).is_some() {
        *budget -= 1;
    }
    let s = settlement(id);
    KNOWN.with(|c| {
        let mut map = c.borrow_mut();
        if map.len() > 65_536 {
            map.clear();
        }
        map.insert(id, s);
    });
    Some(s)
}

/// Settlements in the L11 tiles up to `rings` away, working out at most `budget` new tiles, for the main thread.
pub fn known_settlements(d: DVec3, rings: i32, mut budget: u32) -> Vec<CityHubInfo> {
    let k = sphere_dir_to_tile_key(d, 11);
    let mut tiles: Vec<(i32, i32)> = (-rings..=rings).flat_map(|y| (-rings..=rings).map(move |x| (x, y))).collect();
    tiles.sort_by_key(|t| t.0.abs().max(t.1.abs()));
    tiles.iter().filter_map(|t| settlement_budgeted((k.face, k.ix as i32 + t.0, k.iy as i32 + t.1), &mut budget).flatten()).collect()
}

/// Are the tiles up to `rings` away all worked out? Works on at most `budget` more of them.
pub fn surveyed(d: DVec3, rings: i32, budget: &mut u32) -> bool {
    let k = sphere_dir_to_tile_key(d, 11);
    // Even the sea takes a moment to be sure of
    let (mut done, mut new) = (true, 0);
    for y in -rings..=rings {
        for x in -rings..=rings {
            let id = (k.face, k.ix as i32 + x, k.iy as i32 + y);
            if OTHERS.get() {
                done &= settlement_budgeted(id, budget).is_some();
                continue;
            }
            new += u32::from(!KNOWN.with(|c| c.borrow().contains_key(&id)));
            done &= new <= 4 && settlement_budgeted(id, budget).is_some();
            // The rest can only be looked at next time
            if !done {
                return false;
            }
        }
    }
    done
}

/// Largest settlement in the L11 tiles around the best spot of an L9 or L7 tile.
fn regional_centre(level: u8, id: TileId, budget: &mut u32) -> Option<CityHubInfo> {
    thread_local! {
        static BEST: RefCell<HashMap<(u8, TileId), Option<TileId>>> = RefCell::new(HashMap::default());
    }
    if !in_grid(level, id) {
        return None;
    }
    let spot = match BEST.with(|c| c.borrow().get(&(level, id)).copied()) {
        Some(s) => s?,
        None => {
            if *budget == 0 {
                return None;
            }
            *budget -= 1;
            let s = best_probe(level, id.0, id.1, id.2).map(|(d, _)| {
                let k = sphere_dir_to_tile_key(d, 11);
                (k.face, k.ix as i32, k.iy as i32)
            });
            BEST.with(|c| {
                let mut map = c.borrow_mut();
                if map.len() > 16_384 {
                    map.clear();
                }
                map.insert((level, id), s);
            });
            s?
        }
    };
    if OTHERS.get() && (0..9).any(|i| !explored((spot.0, spot.1 + i % 3 - 1, spot.2 + i / 3 - 1))) {
        // Only these nine: such places lie far apart
        let near = in_grid(11, spot).then_some(TileKey { face: spot.0, level: 11, ix: spot.1 as u32, iy: spot.2 as u32 });
        near.into_iter().for_each(wish);
        return None;
    }
    (0..9)
        .filter_map(|i| settlement_budgeted((spot.0, spot.1 + i % 3 - 1, spot.2 + i / 3 - 1), budget).flatten())
        .max_by_key(|h| (h.tier, h.population))
}

/// World-fixed settlements around the player for the radar: cities by distance, then towns and villages by
/// distance. An unexplored area fills in over a few calls, nearest first, so that no single frame stalls.
pub fn discover_radar_towns(cam_abs: DVec3, radius_m: f64, max: usize) -> Vec<RadarTown> {
    discover_radar_towns_within(cam_abs, radius_m, max, 6, u32::MAX)
}

/// The same with at most `budget` settlements worked out and `looks` tiles looked at for the first time.
pub fn discover_radar_towns_within(cam_abs: DVec3, radius_m: f64, max: usize, budget: u32, looks: u32) -> Vec<RadarTown> {
    LOOKS.set(looks);
    let out = radar_towns(cam_abs, radius_m, max, budget);
    LOOKS.set(u32::MAX);
    out
}

fn radar_towns(cam_abs: DVec3, radius_m: f64, max: usize, mut budget: u32) -> Vec<RadarTown> {
    let up = cam_abs.normalize();
    let east = if up.y.abs() < 0.96 { DVec3::Y } else { DVec3::X }.cross(up).normalize();
    let north = up.cross(east).normalize();
    let mut seen: HashSet<TileId> = HashSet::default();
    let mut hubs: Vec<CityHubInfo> = Vec::new();
    let mut scan = |level: u8, span: i32| {
        let k0 = sphere_dir_to_tile_key(up, level);
        let n = 1i32 << level;
        let scale = 2.0 / n as f64;
        let mut offsets: Vec<(i32, i32)> = (-span..=span).flat_map(|dy| (-span..=span).map(move |dx| (dx, dy))).collect();
        offsets.sort_by_key(|&(dx, dy)| dx.abs().max(dy.abs()));
        for (dx, dy) in offsets {
            let (tx, ty) = (k0.ix as i32 + dx, k0.iy as i32 + dy);
            let id = if in_grid(level, (0, tx, ty)) {
                (k0.face, tx, ty)
            } else {
                // Across the edge of the cube face
                let d = cube_to_sphere_dir(k0.face, -1.0 + (tx as f64 + 0.5) * scale, -1.0 + (ty as f64 + 0.5) * scale);
                let k = sphere_dir_to_tile_key(d, level);
                (k.face, k.ix as i32, k.iy as i32)
            };
            let hit = if level == 11 { settlement_budgeted(id, &mut budget).flatten() } else { regional_centre(level, id, &mut budget) };
            if let Some(h) = hit {
                if seen.insert(h.id) {
                    hubs.push(h);
                }
            }
        }
    };
    // Scales overlap, so nearby towns stay put while zooming out
    if radius_m <= 38_000.0 {
        scan(11, (((radius_m * 1.35) / 4_400.0).ceil() as i32 + 1).clamp(3, 9));
    } else if radius_m <= 220_000.0 {
        scan(9, (((radius_m * 1.25) / 17_500.0).ceil() as i32 + 1).clamp(4, 11));
        scan(11, 5);
    } else {
        scan(7, (((radius_m * 1.25) / 70_000.0).ceil() as i32 + 1).clamp(4, 14));
        scan(9, 4);
    }
    // Thin out by size, never by distance to the player, so markers do not swap while moving
    hubs.sort_by(|a, b| b.tier.cmp(&a.tier).then(b.population.cmp(&a.population)).then(a.id.cmp(&b.id)));
    let gap = if radius_m < 30_000.0 { 0.0 } else { (radius_m * 0.075).min(42_000.0) };
    let mut kept: Vec<CityHubInfo> = Vec::new();
    for h in hubs {
        if kept.iter().all(|k| k.dir.dist(h.dir) * R_EARTH > gap) {
            kept.push(h);
        }
    }
    let mut out: Vec<RadarTown> = kept
        .into_iter()
        .map(|hub| {
            let c = up.dot(hub.dir).clamp(-1.0, 1.0);
            let dist = c.acos() * R_EARTH;
            let t = hub.dir.sub(up.scale(c));
            let t = if t.len_sq() > 1e-14 { t.normalize().scale(dist * 1e-3) } else { DVec3::ZERO };
            RadarTown { hub, dx_km: t.dot(east) as f32, dz_km: t.dot(north) as f32, dist_km: (dist * 1e-3) as f32 }
        })
        .collect();
    out.sort_by(|a, b| b.hub.is_neon().cmp(&a.hub.is_neon()).then(a.dist_km.total_cmp(&b.dist_km)));
    // Everything on the radar, or the nearest one beyond it as a beacon
    let (inside, outside): (Vec<_>, Vec<_>) = out.into_iter().partition(|t| t.dist_km as f64 * 1000.0 <= radius_m * 1.03);
    if inside.is_empty() {
        return outside.into_iter().take(1).filter(|t| t.dist_km as f64 * 1000.0 <= (radius_m * 2.6).max(40_000.0)).collect();
    }
    inside.into_iter().take(max).collect()
}

pub fn settlement_by_number(n: u32) -> Option<CityHubInfo> {
    settlement(((n >> 22) as u8, (n >> 11 & 2047) as i32, (n & 2047) as i32))
}

/// Towns to travel to: everything near the player and the greatest city of every region of the globe. Regions
/// are explored a few at a time, from the player outwards.
pub struct Atlas {
    regions: Vec<TileId>,
    done: usize,
    world: Vec<CityHubInfo>,
}

const ATLAS_LEVEL: u8 = 4;

impl Atlas {
    pub fn new(from: DVec3) -> Atlas {
        let n = 1i32 << ATLAS_LEVEL;
        let mid = |id: &TileId| {
            let at = |v: i32| -1.0 + (v as f64 + 0.5) * 2.0 / n as f64;
            cube_to_sphere_dir(id.0, at(id.1), at(id.2)).dist(from)
        };
        let mut regions: Vec<TileId> = (0..6u8).flat_map(|f| (0..n * n).map(move |i| (f, i % n, i / n))).collect();
        regions.sort_by(|a, b| mid(a).total_cmp(&mid(b)));
        Atlas { regions, done: 0, world: Vec::new() }
    }

    /// Look at a few more regions. False once the whole globe is known.
    pub fn explore(&mut self, mut budget: u32) -> bool {
        while self.done < self.regions.len() {
            let before = WISHES.with_borrow(Vec::len);
            let found = regional_centre(ATLAS_LEVEL, self.regions[self.done], &mut budget);
            if budget == 0 || WISHES.with_borrow(Vec::len) > before || OTHERS.get() && before >= 32 {
                // Perhaps cut short: look at this one again
                return true;
            }
            self.done += 1;
            if let Some(h) = found.filter(|h| h.is_neon() && self.world.iter().all(|k| k.id != h.id)) {
                self.world.push(h);
            }
        }
        false
    }

    pub fn progress(&self) -> f64 {
        self.done as f64 / self.regions.len() as f64
    }

    /// All towns known so far with their distance in metres, nearest first.
    pub fn list(&self, from: DVec3) -> Vec<(CityHubInfo, f64)> {
        let mut out: Vec<CityHubInfo> = Vec::new();
        let near = [38_000.0, 220_000.0].into_iter().flat_map(|r| discover_radar_towns(from, r, 60)).map(|t| t.hub);
        for h in near.chain(self.world.iter().copied()) {
            if out.iter().all(|k| k.id != h.id) {
                out.push(h);
            }
        }
        let up = from.normalize();
        // Along the ground, but as the crow flies from out in space
        let space = from.len() > R_EARTH + 200_000.0;
        let far = |h: &CityHubInfo| if space { h.dir.scale(R_EARTH).dist(from) } else { h.dir.cross(up).len().atan2(h.dir.dot(up)) * R_EARTH };
        let mut out: Vec<(CityHubInfo, f64)> = out.into_iter().map(|h| (h, far(&h))).collect();
        out.sort_by(|a, b| a.1.total_cmp(&b.1));
        out
    }
}

/// City closest to `dir` that is not within 2 km of any of `skip`. Looks ~150 km around first, then around
/// the nearest habitable plains anywhere on Earth.
pub fn nearest_city(dir: DVec3, skip: &[DVec3]) -> Option<CityHubInfo> {
    let fresh = |d: DVec3| skip.iter().all(|s| s.dist(d) * R_EARTH > 2000.0);
    let tile_at = |k: TileKey, level: u8, dx: i32, dy: i32| {
        let s = 2.0 / (1u32 << level) as f64;
        let (u, v) = (-1.0 + (k.ix as f64 + 0.5 + dx as f64) * s, -1.0 + (k.iy as f64 + 0.5 + dy as f64) * s);
        let t = sphere_dir_to_tile_key(cube_to_sphere_dir(k.face, u, v), level);
        (t.face, t.ix as i32, t.iy as i32)
    };
    let ring = |r: i32| (-r..=r).flat_map(move |y| (-r..=r).map(move |x| (x, y))).filter(move |&(x, y)| x.abs().max(y.abs()) == r);
    let around = |d: DVec3, rings: i32| {
        let k = sphere_dir_to_tile_key(d, 11);
        let mut best: Option<CityHubInfo> = None;
        let mut last = rings;
        for r in 0..=rings {
            if r > last {
                break;
            }
            for (dx, dy) in ring(r) {
                let id = tile_at(k, 11, dx, dy);
                if site(id).map_or(true, |s| s.potential() < SettlementTier::City) {
                    continue;
                }
                let Some(h) = settlement(id).filter(|h| h.is_neon() && fresh(h.dir)) else { continue };
                if best.map_or(true, |b| h.dir.dist(d) < b.dir.dist(d)) {
                    best = Some(h);
                    // A corner tile of this ring can be farther than an edge tile of the next few
                    last = last.min(r + r / 2 + 1);
                }
            }
        }
        best
    };
    around(dir, 30).or_else(|| {
        let k = sphere_dir_to_tile_key(dir, 7);
        (0..=64).flat_map(ring).find_map(|(dx, dy)| {
            let t = tile_at(k, 7, dx, dy);
            let (d, _) = best_probe(7, t.0, t.1, t.2).filter(|p| p.1 >= 0.4)?;
            around(d, 8)
        })
    })
}

/// City nearest to `(lat, lon)` in degrees, for tests that need a real one.
#[cfg(test)]
pub(crate) fn city_near(lat: f64, lon: f64) -> CityHubInfo {
    let (la, lo) = (lat.to_radians(), lon.to_radians());
    nearest_city(DVec3::new(la.cos() * lo.cos(), la.sin(), la.cos() * lo.sin()), &[]).expect("no city")
}

/// Cell at its centre.
#[cfg(test)]
pub(crate) fn city_cell_near(lat: f64, lon: f64) -> TileKey {
    sphere_dir_to_tile_key(city_near(lat, lon).dir, 13)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What another thread has surveyed is the same as what this one would find, and nothing is worked out meanwhile.
    #[test]
    fn surveys_can_be_left_to_others() {
        let d = city_near(51.8, -128.36).dir;
        let there = std::thread::spawn(move || {
            let t = std::time::Instant::now();
            let k = block_of({ let k = sphere_dir_to_tile_key(d, 11); (k.face, k.ix as i32, k.iy as i32) });
            let s = survey_block(k);
            println!("SURVEY {} tiles in {:.0} ms", s.len(), t.elapsed().as_secs_f64() * 1e3);
            s
        });
        let found = there.join().unwrap();
        let (n, towns) = (found.len(), found.iter().filter(|f| f.1.is_some()).count());
        assert!(n == 16 && towns > 0);
        std::thread::spawn(move || {
            leave_to_others(true);
            assert!(known_settlements(d, 0, 9).is_empty() && !surveyed(d, 1, &mut 9) && !explored(found[0].0));
            let w = wishes();
            assert!(!w.is_empty() && wishes().is_empty());
            let rough = roughly(|| crate::terrain::terrain_height(d.x, d.y, d.z, 0.0));
            assert!(rough.is_finite() && !explored(found[0].0), "a rough height must not survey anything");
            for k in w {
                adopt(survey_block(k));
            }
            assert!(surveyed(d, 1, &mut 9) && known_settlements(d, 0, 9).len() == 1);
            for (id, h) in found {
                assert_eq!(settlement(id).map(|h| h.name()), h.map(|h| h.name()));
            }
        }).join().unwrap();
    }

    #[test]
    fn the_atlas_covers_the_globe() {
        let from = city_near(30.7, -109.9).dir;
        let mut a = Atlas::new(from);
        let (t0, mut calls, mut worst) = (std::time::Instant::now(), 0, 0.0f64);
        loop {
            let t = std::time::Instant::now();
            let more = a.explore(2);
            worst = worst.max(t.elapsed().as_secs_f64());
            calls += 1;
            if !more {
                break;
            }
            assert!(calls < 5000, "stuck at {}", a.done);
        }
        for _ in 0..80 {
            a.list(from);
        }
        let l = a.list(from);
        println!("ATLAS {} cities worldwide, {} in the list, {calls} calls, {:.0} ms, worst {:.1} ms", a.world.len(), l.len(), t0.elapsed().as_secs_f64() * 1e3, worst * 1e3);
        assert!(a.world.len() > 40 && l.len() > a.world.len() + 10);
        assert!(l[0].1 < 100.0 && l.windows(2).all(|w| w[0].1 <= w[1].1));
        assert!(a.world.iter().any(|h| h.dir.dot(from) < -0.5), "nothing on the other side");
    }

    /// The good land carries the big places, and every class exists somewhere.
    #[test]
    fn sites_follow_the_land() {
        let mut seen: Vec<CityHubInfo> = Vec::new();
        for (lat, lon) in [(35.0, 139.0), (30.7, -109.9), (0.0, -150.0), (44.365, -120.595)] {
            seen.extend(settlements_around(sphere_dir_to_tile_key(city_near(lat, lon).dir, 11), 5));
        }
        let mean = |t: SettlementTier| {
            let v: Vec<f64> = seen.iter().filter(|h| h.tier == t).map(|h| site(h.id).unwrap().score()).collect();
            assert!(!v.is_empty(), "no {t:?}");
            v.iter().sum::<f64>() / v.len() as f64
        };
        let m = [SettlementTier::Village, SettlementTier::Town, SettlementTier::City, SettlementTier::Metropolis].map(mean);
        assert!(m.windows(2).all(|w| w[0] < w[1]), "{m:?}");
        for h in &seen {
            let range = [(20, 700), (900, 7_000), (15_000, 65_000), (60_000, 220_000)][h.tier as usize];
            assert!((range.0..range.1).contains(&h.population), "{} {:?} {}", h.name(), h.tier, h.population);
            assert_eq!(h.name(), settlement(h.id).unwrap().name());
            assert!(seen.iter().all(|o| o.id == h.id || !h.is_neon() || o.dir.dist(h.dir) * R_EARTH > 2500.0));
        }
        let names: HashSet<String> = seen.iter().map(|h| h.name()).collect();
        let ids: HashSet<TileId> = seen.iter().map(|h| h.id).collect();
        assert!(names.len() * 10 > ids.len() * 9, "{} names for {} places", names.len(), ids.len());
    }

    /// Radar markers appear once and then glide; the jump target is on it.
    #[test]
    fn radar_is_steady() {
        let c = city_near(44.365, -120.595);
        let look = |d: DVec3, r: f64| discover_radar_towns(d.scale(R_EARTH + 320.0), r, 64);
        for _ in 0..40 {
            look(c.dir, 25_000.0);
        }
        let mut prev = look(c.dir, 25_000.0);
        assert!(prev.len() >= 3 && prev[0].hub.id == c.id && prev[0].dist_km < 0.05);
        for step in 1..=10 {
            let d = tangent_to_dir(c.dir, c.east, c.north, step as f64 * 120.0, step as f64 * 60.0);
            let now = look(d, 25_000.0);
            for p in prev.iter().filter(|p| p.dist_km < 18.0) {
                let q = now.iter().find(|q| q.hub.id == p.hub.id).expect("town vanished");
                assert!((q.dx_km - p.dx_km).hypot(q.dz_km - p.dz_km) < 0.25);
            }
            prev = now;
        }
        assert!(nearest_city(c.dir, &[c.dir]).unwrap().dir.dist(c.dir) * R_EARTH > 2000.0);
        for _ in 0..60 {
            look(c.dir, 120_000.0);
        }
        assert!(look(c.dir, 120_000.0).len() >= 3);
    }
}
