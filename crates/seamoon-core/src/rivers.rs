//! Rivers: where they run, how high their water stands, and which way and how fast it flows.
//!
//! The course of a river is the line where a noise is zero. Everything about the water is taken from the nearest point
//! of that line, so it lies level from bank to bank, and it comes down in steps: long pools with rapids between them.

use crate::math::{clamp01, smoothstep, DVec3};
use crate::noise::grad_fbm3;
use crate::settlement::cached;
use crate::terrain::{land_height, terrain_moisture, R_EARTH, SEED};
use crate::tiles::{cube_to_sphere_dir, face_spot};

/// Relief finer than this does not move the water (m).
const COARSE_M: f64 = 3000.0;
/// Grid that the lie of the country is kept on.
const LATTICE: u8 = 14;

/// A river as it is at one place.
#[derive(Clone, Copy, Debug)]
pub struct Stream {
    /// Height of the water there (m above the sea).
    pub level: f64,
    /// Metres from the middle, and half the width.
    pub dist: f64,
    pub half: f64,
    /// Which way it flows (unit vector), and how fast in the middle (m/s).
    pub way: DVec3,
    pub speed: f64,
    /// Rapids, 0..1.
    pub white: f64,
    /// How far the river holds here at all, 0..1.
    pub hold: f64,
    /// How far the bed is dug under the tide (m).
    pub dig: f64,
    /// The ground is levelled this far beyond the bank (m).
    pub vale: f64,
}

impl Stream {
    /// Share of water, 0..1: half of it is about where the bank is.
    pub fn water(&self) -> f64 {
        (1.0 - smoothstep(self.half * 0.55, self.half * 1.1, self.dist)) * self.hold
    }

    /// The ground with the river in it, instead of `h`.
    fn shape(&self, h: f64) -> f64 {
        let t = smoothstep(self.half * 1.05, self.half + self.vale, self.dist);
        let bank = self.level + 1.6 * smoothstep(self.half * 0.85, self.half + 14.0, self.dist);
        let lies = bank + (h - bank) * t - self.dig * (1.0 - smoothstep(self.half * 0.55, self.half * 1.1, self.dist));
        // Out at sea it only digs
        let lies = lies + (lies.min(h) - lies) * smoothstep(2.0, -2.0, self.level);
        h + (lies - h) * self.hold
    }
}

/// The nearest point where a great river would run, were it not for the basins.
pub(crate) fn to_course(d: DVec3) -> DVec3 {
    let (e, n) = crate::settlement::hub_frame(d);
    const E: f64 = 60.0;
    let v = lines(d)[0];
    let g = [e, n].map(|w| (lines(d.add(w.scale(E / R_EARTH)))[0] - v) / E);
    let k = -v / (g[0] * g[0] + g[1] * g[1]).max(1e-18);
    let far = (k * g[0].hypot(g[1])).abs();
    let k = k * (12_000.0 / far.max(12_000.0));
    d.add(e.scale(g[0] * k / R_EARTH)).add(n.scale(g[1] * k / R_EARTH)).normalize()
}

/// Which way that course runs at `d`.
pub(crate) fn course_way(d: DVec3) -> DVec3 {
    let (e, n) = crate::settlement::hub_frame(d);
    let v = lines(d)[0];
    let g = [e, n].map(|w| lines(d.add(w.scale(60.0 / R_EARTH)))[0] - v);
    n.scale(g[0]).sub(e.scale(g[1])).normalize()
}

fn courses(p: DVec3) -> [f64; 2] {
    match crate::basin::near(p) {
        Some(b) => lines(p.add(b.wander(p).scale(1.0 / R_EARTH))),
        None => lines(p),
    }
}

/// The two noises whose zeros are the courses of great rivers and of their tributaries.
fn lines(p: DVec3) -> [f64; 2] {
    let bend = |a: f64, b: f64, c: f64, s: i32| 0.0024 * grad_fbm3(p.x * 165.0 + a, p.y * 165.0 + b, p.z * 165.0 + c, SEED + s, 2, 0.0, 0.0);
    let q = DVec3::new(p.x + bend(4.1, 0.0, 0.0, 801), p.y + bend(0.0, 9.3, 0.0, 802), p.z + bend(0.0, 0.0, 2.7, 803));
    [
        grad_fbm3(q.x * 52.0, q.y * 52.0, q.z * 52.0, SEED + 811, 3, 0.0, 0.0),
        grad_fbm3(q.x * 145.0, q.y * 145.0, q.z * 145.0, SEED + 829, 2, 0.0, 0.0),
    ]
}

fn node(key: (u8, i32, i32)) -> f32 {
    cached!(20_000, (u8, i32, i32), key, f32, {
        let n = (1u32 << LATTICE) as f64;
        let d = cube_to_sphere_dir(key.0, key.1 as f64 / n * 2.0 - 1.0, key.2 as f64 / n * 2.0 - 1.0);
        land_height(d.x, d.y, d.z, COARSE_M).1 as f32
    })
}

/// The lie of the country without its hills.
fn country(d: DVec3) -> f64 {
    let (face, u, v) = face_spot(d);
    let n = (1u32 << LATTICE) as f64;
    let (x, y) = ((u + 1.0) * 0.5 * n, (v + 1.0) * 0.5 * n);
    let (i, j) = (x.floor(), y.floor());
    let (fx, fy) = (x - i, y - j);
    let at = |a: i32, b: i32| node((face, i as i32 + a, j as i32 + b)) as f64;
    let (a, b) = (at(0, 0) + (at(1, 0) - at(0, 0)) * fx, at(0, 1) + (at(1, 1) - at(0, 1)) * fx);
    a + (b - a) * fy
}

/// Great river (0) or tributary (1) near `d`, if any.
fn stream(d: DVec3, which: usize, value: f64, here: DVec3) -> Option<Stream> {
    let main = which == 0;
    let plain = crate::basin::near(d);
    // Where two bends of a wandering river almost touch, the slope between them is next to nothing: there they are one water
    let slope2 = here.dot(here) + if plain.is_some() { if main { 1.4e-10 } else { 9e-10 } } else { 0.0 };
    let dist = value.abs() / slope2.sqrt();
    let vale = if main { 700.0 } else { 260.0 };
    if dist > vale + if plain.is_some() { 700.0 } else { 260.0 } {
        return None;
    }
    // Nearest point of the course
    let c = d.sub(here.scale(value / slope2 / R_EARTH)).normalize();
    let mut lie = country(c);
    let wide = plain.map_or(0.0, |b| b.hold(c));
    if let Some(b) = plain {
        lie += (b.level + if main { 7.0 } else { 4.0 } - lie) * wide;
    }
    if !(-90.0..1300.0).contains(&lie) {
        return None;
    }
    // With the higher noise on the left hand
    let along = here.cross(c).normalize();
    let reach = 350.0;
    let fall = (country(c.sub(along.scale(reach / R_EARTH)).normalize()) - country(c.add(along.scale(reach / R_EARTH)).normalize())) / (2.0 * reach) * (1.0 - wide);
    let steep = fall.abs();
    // The coast falls away steeply nearly everywhere: that keeps no river from the sea
    let tight = steep * smoothstep(8.0, 60.0, lie);
    let mut hold = smoothstep(-90.0, -40.0, lie) * (1.0 - smoothstep(900.0, 1300.0, lie)) * (1.0 - smoothstep(0.10, 0.20, tight));
    if !main {
        hold *= smoothstep(-0.03, 0.09, terrain_moisture(c.x, c.y, c.z)).max(wide);
    }
    if hold <= 0.0 {
        return None;
    }
    let low = 1.0 - smoothstep(8.0, 120.0, lie);
    let mouth = 1.0 - smoothstep(2.0, 24.0, lie);
    let mut half = if main { 62.0 + 70.0 * low + 70.0 * mouth } else { 15.0 + 13.0 * low + 14.0 * mouth } * (1.0 - 0.45 * smoothstep(0.015, 0.09, tight));
    let mut dist = dist;
    if let Some(b) = plain {
        let (broad, isle) = b.trunk(c, d);
        half += (if main { broad } else { 58.0 } - half) * wide;
        // An island is as good as a bank, and clear of the banks themselves
        if main && dist < half {
            let isle = isle * wide * (1.0 - smoothstep(0.35, 0.72, dist / half));
            dist += (half * 1.3 - dist) * isle;
        }
    }
    if dist > half + vale {
        return None;
    }
    // Pools, and rapids from one to the next
    let step = if main { 4.0 } else { 3.0 };
    let lie = lie - if main { 7.0 } else { 4.0 } * smoothstep(4.0, 30.0, lie);
    let x = lie / step;
    let f = x - x.floor();
    // Where the country is steep it is all one rapid
    let even = smoothstep(0.012, 0.05, steep);
    let level = step * (x.floor() + smoothstep(0.30, 0.70, f) * (1.0 - even) + f * even);
    let level = plain.map_or(level, |b| level + (b.level - level) * wide);
    let y = ((f - 0.30) / 0.40).clamp(0.0, 1.0);
    let drop = steep * (6.0 * y * (1.0 - y) / 0.40 * (1.0 - even) + even);
    let still = (clamp01(steep / 0.0012) * (1.0 - 0.7 * mouth)).max(if main { 1.9 } else { 0.8 } * wide);
    Some(Stream {
        level,
        dist,
        half,
        way: along.scale(if fall < 0.0 { -1.0 } else { 1.0 }),
        speed: (0.55 * still + 15.0 * drop.sqrt()).min(6.0),
        white: smoothstep(0.012, 0.07, drop) * (1.0 - mouth),
        hold,
        dig: 9.0 * smoothstep(6.0, 1.0, lie),
        vale,
    })
}

/// The rivers near a place: a great one, and a tributary, which comes in at the level of the other.
pub fn near(d: DVec3) -> [Option<Stream>; 2] {
    type Known = Vec<(DVec3, [Option<Stream>; 2])>;
    thread_local! {
        // Height, water and flow of a place are asked for one after the other, over a whole tile at a time
        static KNOWN: std::cell::RefCell<Known> = const { std::cell::RefCell::new(Vec::new()) };
    }
    const SLOTS: usize = 8192;
    let v = courses(d);
    if v[0].abs() > FAR[0] && v[1].abs() > FAR[1] && crate::basin::near(d).is_none() {
        return [None; 2];
    }
    let mix = (d.x.to_bits() ^ d.y.to_bits().rotate_left(21) ^ d.z.to_bits().rotate_left(42)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let slot = (mix >> 51) as usize % SLOTS;
    if let Some(hit) = KNOWN.with_borrow(|k| k.get(slot).filter(|k| k.0 == d).map(|k| k.1)) {
        return hit;
    }
    let out = seek(d, v);
    KNOWN.with_borrow_mut(|k| {
        if k.is_empty() {
            k.resize(SLOTS, (DVec3::ZERO, [None; 2]));
        }
        k[slot] = (d, out);
    });
    out
}

/// Beyond these values nothing of a river can reach us.
const FAR: [f64; 2] = [0.036, 0.040];

fn seek(d: DVec3, v: [f64; 2]) -> [Option<Stream>; 2] {
    let mut out = [None; 2];
    let (e, n) = crate::settlement::hub_frame(d);
    const E: f64 = 30.0;
    let plain = crate::basin::near(d);
    let more = if plain.is_some() { 2.5 } else { 1.0 };
    let (ve, vn) = (courses(d.add(e.scale(E / R_EARTH))), courses(d.add(n.scale(E / R_EARTH))));
    for i in 0..2 {
        if v[i].abs() <= FAR[i] * more {
            let g = e.scale((ve[i] - v[i]) / E).add(n.scale((vn[i] - v[i]) / E));
            if g.dot(g) > 1e-20 {
                out[i] = stream(d, i, v[i], g);
            }
        }
    }
    if let Some((b, (dist, half))) = plain.and_then(|b| Some((b, b.arm(d)?))) {
        if out[1].is_none_or(|s| dist - half < s.dist - s.half) {
            out[1] = Some(Stream { level: b.level, dist, half, way: e, speed: 0.05, white: 0.0, hold: 1.0, dig: 0.0, vale: 160.0 });
        }
    }
    if let [Some(a), Some(b)] = &mut out {
        let own = smoothstep(a.half * 1.1, a.half + 500.0, a.dist);
        let k = (1.0 - own) * a.hold;
        b.level += (a.level - b.level) * k;
        b.dig += (a.dig - b.dig) * k;
        b.white *= 1.0 - k;
        // It widens where it comes in, and leaves no sliver of land where it runs along the other
        b.half += a.half * 0.16 * (1.0 - smoothstep(a.half * 0.95, a.half * 1.35, a.dist)) * a.hold;
    }
    out
}

/// The ground with its rivers, instead of `h`.
pub fn carve(d: DVec3, h: f64) -> f64 {
    let [a, b] = near(d);
    let h = a.map_or(h, |s| s.shape(h));
    let Some(b) = b else { return h };
    let lies = b.shape(h);
    // It throws up no banks where it runs beside the other in the same bed
    let within = a.map_or(0.0, |s| (1.0 - smoothstep(s.half * 0.9, s.half * 1.15, s.dist)) * s.hold);
    if lies > h { lies + (h - lies) * within } else { lies }
}

thread_local! {
    static SITING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Towns are sited on the land as it is without these rivers, since the rivers leave the towns alone.
pub fn siting<T>(f: impl FnOnce() -> T) -> T {
    let was = SITING.replace(true);
    let out = f();
    SITING.set(was);
    out
}

type TileId = (u8, i32, i32);

/// Towns of an L11 tile and the ones around it: place, and how far they keep the land as it is.
fn towns(id: TileId) -> std::rc::Rc<Vec<(DVec3, f64)>> {
    cached!(2048, TileId, id, std::rc::Rc<Vec<(DVec3, f64)>>, {
        std::rc::Rc::new((0..9).filter_map(|i| crate::settlement::settlement((id.0, id.1 + i % 3 - 1, id.2 + i / 3 - 1))).map(|s| (s.dir, s.radius * 1.6 + 600.0)).collect())
    })
}

/// How far the rivers of this module take the place of the simple ones, 0..1.
pub fn share(d: DVec3) -> f64 {
    if SITING.get() {
        return 0.0;
    }
    let k = crate::tiles::sphere_dir_to_tile_key(d, 11);
    let mut out = 1.0 - crate::coasts::hold(d);
    for (p, r) in towns((k.face, k.ix as i32, k.iy as i32)).iter() {
        out = out.min(smoothstep(*r, r + 700.0, p.dist(d) * R_EARTH));
    }
    for p in sights() {
        out = out.min(smoothstep(1500.0, 2500.0, p.dist(d) * R_EARTH));
    }
    out
}

fn sights() -> &'static [DVec3] {
    static ALL: std::sync::OnceLock<Vec<DVec3>> = std::sync::OnceLock::new();
    ALL.get_or_init(|| crate::sights::SIGHTS.iter().filter(|s| s.what != crate::basin::WHAT).map(|s| s.dir()).collect())
}

/// Share of water, 0..1.
pub fn water(d: DVec3) -> f64 {
    1.0 - near(d).iter().flatten().map(|s| 1.0 - s.water()).product::<f64>()
}

/// Way of the water (m/s) and rapids (0..1), of rivers and of the great wonders.
pub fn flow(d: DVec3) -> (DVec3, f64) {
    if let Some(f) = crate::wonders::flow(d) {
        return f;
    }
    let mut out = (DVec3::ZERO, 0.0);
    let mut most = 0.0;
    for s in near(d).iter().flatten() {
        // Slower along the banks. Right beside them too, for the points between water and land
        let w = 0.02 + (1.0 - smoothstep(s.half * 0.5, s.half * 1.6, s.dist)) * s.hold;
        if w > most {
            most = w;
            let share = share(d);
            out = (s.way.scale((0.6 + (s.speed - 0.6) * share) * (0.3 + 0.7 * w)), s.white * share);
        }
    }
    out
}

/// Is this the water of a river, which nothing takes root in and nobody stands in?
pub fn running(d: DVec3) -> bool {
    water(d) > 0.40 && share(d) > 0.5
}

/// The water at a place as the simulation near the eye wants it.
#[derive(Clone, Copy, Debug, Default)]
pub struct Bed {
    /// Depth of the water at rest (m); below zero where the ground lies higher.
    pub deep: f32,
    pub way: DVec3,
    pub white: f32,
    /// 1 at sea, where the waves come in.
    pub sea: f32,
}

/// Deepest water worth telling apart (m).
pub const DEEPEST: f64 = 7.0;

pub fn bed(d: DVec3) -> Bed {
    let h = crate::terrain::terrain_height(d.x, d.y, d.z, 5.45);
    let (way, white) = flow(d);
    let wet = |slope: f64| crate::terrain::terrain_features(d.x, d.y, d.z, h.max(0.51), slope, terrain_moisture(d.x, d.y, d.z)).river;
    let mut share = if h > 0.0 { wet(0.0) } else { 0.0 };
    if share > 0.0 && self::share(d) < 0.99 {
        // The old streams near towns are only wet where the land is flat
        let (e, n) = crate::settlement::hub_frame(d);
        let up = |w: DVec3| {
            let p = d.add(w.scale(6.0 / R_EARTH)).normalize();
            (crate::terrain::terrain_height(p.x, p.y, p.z, 5.45) - h) / 6.0
        };
        share = wet(up(e).hypot(up(n)));
    }
    // As the ground is painted: water from a share of about 0.45 on. Rapids are shallow
    let most = 2.6 - 1.7 * white;
    let river = if share > 0.45 { most * (share - 0.45) / 0.55 } else { 4.0 * (share - 0.45) };
    // Away from any river the land stands as high above the water as it is, or the waves would run over all of it
    let land = (-h).max(-6.0);
    let deep = if h > 0.0 { land + (river.max(-h) - land) * smoothstep(0.0, 0.25, share) } else { (-h).max(river).min(DEEPEST) };
    Bed { deep: deep as f32, way, white: white as f32, sea: if h < 2.0 { 1.0 - smoothstep(0.1, 0.5, share) as f32 } else { 0.0 } }
}

/// A boulder in a river.
#[derive(Clone, Copy, Debug)]
pub struct Stone {
    /// Its place at the height of the water (from the middle of the Earth).
    pub at: DVec3,
    pub radius: f32,
    /// How far it stands out of the water (m).
    pub out: f32,
    pub turn: f32,
    pub hue: f32,
}

/// The boulders within `reach` metres.
pub fn stones(d: DVec3, reach: f64) -> Vec<Stone> {
    const LEVEL: u8 = 20;
    let mut out = Vec::new();
    let mid = crate::tiles::sphere_dir_to_tile_key(d, LEVEL);
    let n = (reach / 9.0) as i32;
    let whole = (1i32 << LEVEL) as f64;
    for (ix, iy) in (-n..=n).flat_map(|a| (-n..=n).map(move |b| (mid.ix as i32 + a, mid.iy as i32 + b))) {
        let r = |k: i32| crate::noise::hash3a(ix, iy, mid.face as i32 * 31 + k, SEED + 9101);
        let chance = r(0);
        if chance > 0.36 {
            continue;
        }
        let at = |i: i32, q: f64| (i as f64 + q) / whole * 2.0 - 1.0;
        let p = cube_to_sphere_dir(mid.face, at(ix, r(1)), at(iy, r(2)));
        if p.dist(d) * R_EARTH > reach {
            continue;
        }
        let (_, white) = flow(p);
        let wet = water(p);
        if wet < 0.30 || share(p) < 0.6 || chance > 0.035 + 0.33 * white || crate::wonders::near(p).is_some() {
            continue;
        }
        let h = crate::terrain::terrain_height(p.x, p.y, p.z, 5.45);
        if h < 1.0 {
            continue;
        }
        let big = r(3);
        let radius = 0.45 + 1.5 * big * big + 0.5 * white * r(4);
        out.push(Stone { at: p.scale(R_EARTH + h), radius: radius as f32, out: (radius * (0.15 + 0.6 * r(5))) as f32, turn: (r(6) * 6.283) as f32, hue: r(7) as f32 });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::terrain::terrain_height;

    /// Points in mid-stream, spread over the globe.
    fn midstream(which: usize, most: usize) -> Vec<(DVec3, Stream)> {
        let mut out = Vec::new();
        for i in 0..3_000_000 {
            let k = i as f64;
            let (y, a) = (1.0 - 2.0 * ((k * 0.754877666246693) % 1.0), k * 0.569840290998053 * std::f64::consts::TAU);
            let r = (1.0 - y * y).sqrt();
            let d = DVec3::new(r * a.cos(), y, r * a.sin());
            if let Some(s) = near(d)[which].filter(|s| s.hold > 0.99 && s.dist < s.half * 0.4 && s.level > 6.0) {
                if crate::wonders::near(d).is_none() && share(d) == 1.0 {
                    out.push((d, s));
                    if out.len() == most {
                        break;
                    }
                }
            }
        }
        out
    }

    fn step(d: DVec3, v: DVec3, m: f64) -> DVec3 {
        d.add(v.scale(m / R_EARTH)).normalize()
    }

    fn ground(d: DVec3) -> f64 {
        terrain_height(d.x, d.y, d.z, 5.45)
    }

    /// Water runs on from the river into the sea: no dry bar between them.
    #[test]
    fn rivers_reach_the_sea() {
        let mut mouths = 0;
        for i in 0..3_000_000 {
            let k = i as f64;
            let (y, a) = (1.0 - 2.0 * ((k * 0.754877666246693) % 1.0), k * 0.569840290998053 * std::f64::consts::TAU);
            let r = (1.0 - y * y).sqrt();
            let mut p = DVec3::new(r * a.cos(), y, r * a.sin());
            let Some(s) = near(p)[0].filter(|s| s.hold > 0.95 && s.dist < s.half * 0.5 && s.dig > 2.0) else { continue };
            if share(p) < 1.0 || !(-16.0..-1.0).contains(&ground(p)) {
                continue;
            }
            // Up from the sea, whichever side that is
            for way in [s.way, s.way.neg()] {
                let (mut p, mut way) = (p, way);
                let mut walk = Vec::new();
                for _ in 0..400 {
                    let h = ground(p);
                    let wet = if h > 0.5 { crate::terrain::terrain_features(p.x, p.y, p.z, h, 0.1, terrain_moisture(p.x, p.y, p.z)).river } else { crate::terrain::river_mouth(p.x, p.y, p.z, h) };
                    walk.push((h, wet));
                    if h > 4.0 {
                        mouths += 1;
                        assert!(walk.iter().all(|w| w.1 > 0.5), "{:.4},{:.4}: {walk:.1?}", p.y.asin().to_degrees(), p.z.atan2(p.x).to_degrees());
                        break;
                    }
                    let Some(q) = near(p)[0].filter(|q| q.hold > 0.95 && share(p) == 1.0) else { break };
                    way = q.way.scale(if q.way.dot(way) < 0.0 { -1.0 } else { 1.0 });
                    p = step(p, way, 10.0);
                }
            }
            if mouths >= 12 {
                break;
            }
        }
        assert!(mouths >= 3, "{mouths}");
    }

    #[test]
    fn water_is_level_across_and_runs_down() {
        for which in 0..2 {
            let all = midstream(which, 150);
            assert!(all.len() > 60, "{}", all.len());
            let (mut tilted, mut up, mut bumps) = (0, 0, 0);
            for (d, s) in &all {
                let side = s.way.cross(*d).normalize();
                let w = s.half * 0.45;
                if (ground(step(*d, side, w)) - ground(step(*d, side, -w))).abs() > 0.6 {
                    tilted += 1;
                }
                if ground(step(*d, s.way, 60.0)) > ground(*d) + 0.5 {
                    up += 1;
                }
                // No sudden edges anywhere on the way
                let mut p = *d;
                for _ in 0..60 {
                    let Some(q) = near(p)[which].filter(|q| q.hold > 0.99) else { break };
                    let n = step(p, q.way, 4.0);
                    if near(n)[which].is_some_and(|m| m.hold > 0.99 && m.level > 6.0) && (ground(n) - ground(p)).abs() > 1.6 {
                        bumps += 1;
                        break;
                    }
                    p = n;
                }
            }
            println!("{which}: {} rivers, {tilted} tilted, {up} run uphill, {bumps} bumps", all.len());
            assert!(tilted * 12 < all.len() && up * 8 < all.len() && bumps * 12 < all.len());
        }
    }
}
