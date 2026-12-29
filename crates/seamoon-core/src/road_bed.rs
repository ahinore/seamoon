//! Cuttings and embankments: how roads and railways shape the ground around them.
//!
//! Decks are level from kerb to kerb, the natural ground is not. The ground is cut back where it would stand
//! above a deck, and banked up where it falls away below one. Terrain meshes, grass, trees and the ground under
//! wheels and feet all use the same rule, so they agree. Coarse terrain tiles are cut wider, because their large
//! triangles would otherwise reach across the road.

use crate::city_plan::{dir_to_tangent, plans_near, trunks_near};
use crate::math::DVec3;
use crate::rail_net::{plan_routes, stations_of};
use crate::road_net::{tangent_to_dir, RoadPt};
use crate::seaside::SeaSite;
use crate::settlement::{collect_nearby_city_hubs, hub_frame};
use crate::terrain::terrain_height;
use crate::tiles::sphere_dir_to_tile_key;
use std::collections::HashMap;

/// Vertex spacing of the finest terrain.
pub const FINE_M: f64 = 5.45;
/// Coarsest terrain that follows the roads. Beyond, they are drawn over the ground (`overCoarseGround`).
pub const COARSEST_M: f64 = 60.0;
/// Steepness of the banks.
const BANK: f64 = 0.6;
/// Width of the banks: enough for nine metres of height.
const BANK_M: f64 = 15.0;
/// Ground below the deck.
const BELOW_M: f64 = 0.24;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BedSeg {
    /// `x, z` in the plane of the bed and the height of the deck.
    pub a: [f32; 3],
    pub b: [f32; 3],
    pub half_w: f32,
    /// Banked up as well as cut.
    pub fill: bool,
}

#[derive(Clone, Default)]
pub struct RoadBed {
    pub segs: Vec<BedSeg>,
    /// `x, z, radius` of junctions. They follow the natural ground, so it is not banked up there.
    pub pads: Vec<[f32; 4]>,
    pub quays: Vec<Quay>,
    /// Terrain meshes stay this far inside the edges of a quay, so that no triangle leans out over the water.
    inset: f64,
    grid: HashMap<(i32, i32), (Vec<u32>, Vec<u32>)>,
    pitch: f64,
}

/// Reclaimed land (`seaside`) in the plane of the bed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quay {
    pub site: SeaSite,
}

/// Flat strip beside the deck, on terrain of this vertex spacing.
fn verge(spacing: f64) -> f64 {
    0.6 + 1.25 * spacing
}

impl RoadBed {
    /// Everything within `reach` of `center`, in its tangent plane, for terrain of up to this vertex spacing.
    pub fn near(center: DVec3, reach: f64, spacing: f64) -> RoadBed {
        let (east, north) = hub_frame(center);
        let mut bed = Self::in_plane(center, east, north, reach, spacing);
        bed.inset = spacing * 0.5 + 0.5;
        bed
    }

    pub fn in_plane(center: DVec3, east: DVec3, north: DVec3, reach: f64, spacing: f64) -> RoadBed {
        let mut bed = RoadBed::default();
        let far = reach + verge(spacing) + BANK_M + 10.0;
        let here = |d: DVec3| dir_to_tangent(center, east, north, d);
        let near = |p: (f64, f64)| p.0.abs().max(p.1.abs()) < far + 20.0;
        let road = |bed: &mut RoadBed, pts: &[RoadPt], half_w: f64| {
            for w in pts.windows(2) {
                let (a, b) = (here(w[0].d), here(w[1].d));
                if near(a) || near(b) {
                    bed.segs.push(BedSeg {
                        a: [a.0 as f32, a.1 as f32, w[0].deck_h as f32],
                        b: [b.0 as f32, b.1 as f32, w[1].deck_h as f32],
                        half_w: half_w as f32,
                        fill: !(w[0].is_bridge || w[1].is_bridge),
                    });
                }
            }
        };
        for plan in plans_near(center, reach * 1.42) {
            let (cx, cz) = plan.local(center);
            let close = |x: f64, z: f64| (x - cx).hypot(z - cz) < far * 1.42 + 30.0;
            for (i, e) in plan.edges.iter().enumerate() {
                if e.pts.iter().step_by(4).chain(e.pts.last()).any(|p| close(p[0], p[1])) {
                    road(&mut bed, plan.profile(i), e.kind.half_width());
                }
            }
            for s in &plan.spurs {
                if s.pts.iter().any(|p| close(p.0, p.1)) {
                    let deck = plan.spur_deck(s);
                    road(&mut bed, &deck, s.kind.half_width());
                    if let Some(t) = plan.turn(&deck) {
                        road(&mut bed, &t.bed(&plan), crate::road_net::Turn::WALK);
                    }
                }
            }
            for s in plan.sites.iter().filter(|s| s.dist(cx, cz) < far * 1.42) {
                let at = |r: f64, f: f64| {
                    let p = s.at(r, f);
                    here(plan.dir_at(p.0, p.1))
                };
                let (o, f) = (at(0.0, 0.0), at(0.0, 100.0));
                let l = (f.0 - o.0).hypot(f.1 - o.1);
                bed.quays.push(Quay { site: SeaSite { x: o.0, z: o.1, out: ((f.0 - o.0) / l, (f.1 - o.1) / l), ..*s } });
            }
            for (ni, n) in plan.nodes.iter().enumerate().filter(|(_, n)| close(n.x, n.z)) {
                let r = n.arms.iter().map(|a| a.setback).fold(0.0, f64::max);
                if r > 0.0 {
                    let p = here(plan.dir_at(n.x, n.z));
                    bed.pads.push([p.0 as f32, p.1 as f32, r as f32, plan.node_height(ni) as f32]);
                }
            }
        }
        for t in trunks_near(center, reach * 1.42 + 60.0) {
            road(&mut bed, &t.pts, t.kind.half_width());
        }
        // Rails keep just above the natural ground along their middle, wherever a cell lets them climb over roads
        let hubs = collect_nearby_city_hubs(sphere_dir_to_tile_key(center, 13));
        // Nor may the ground come up through the floor of a station
        for h in &hubs {
            for st in stations_of(h) {
                let at = |x: f64, z: f64| {
                    let (r, f) = ((st.dir.1, -st.dir.0), st.dir);
                    here(tangent_to_dir(h.dir, h.east, h.north, st.x + r.0 * x + f.0 * z, st.z + r.1 * x + f.1 * z))
                };
                let d = tangent_to_dir(h.dir, h.east, h.north, st.x, st.z);
                let (a, b) = (at(-9.0, -12.0), at(-9.0, 12.0));
                if near(a) || near(b) {
                    let deck = (terrain_height(d.x, d.y, d.z, FINE_M) + 0.6) as f32;
                    bed.segs.push(BedSeg { a: [a.0 as f32, a.1 as f32, deck], b: [b.0 as f32, b.1 as f32, deck], half_w: 8.0, fill: false });
                }
            }
        }
        for route in plan_routes(&hubs, center, east, north, far) {
            let line = route.track();
            for w in line.windows(2) {
                let len = (w[1].0 - w[0].0).hypot(w[1].1 - w[0].1);
                let n = (len / 18.0).ceil().max(1.0) as usize;
                let at = |k: usize| {
                    let t = k as f64 / n as f64;
                    (w[0].0 + (w[1].0 - w[0].0) * t, w[0].1 + (w[1].1 - w[0].1) * t)
                };
                let high = |p: (f64, f64)| {
                    let d = tangent_to_dir(center, east, north, p.0, p.1);
                    [p.0 as f32, p.1 as f32, (terrain_height(d.x, d.y, d.z, FINE_M) + BELOW_M) as f32]
                };
                for k in 0..n {
                    let (a, b) = (at(k), at(k + 1));
                    if near(a) || near(b) {
                        bed.segs.push(BedSeg { a: high(a), b: high(b), half_w: 2.1, fill: false });
                    }
                }
            }
        }
        bed.index(spacing);
        bed
    }

    pub fn of(segs: Vec<BedSeg>, pads: Vec<[f32; 4]>, quays: Vec<Quay>, spacing: f64) -> RoadBed {
        let mut bed = RoadBed { segs, pads, quays, ..Default::default() };
        bed.index(spacing);
        bed
    }

    /// Sort everything into squares, each listing whatever can matter inside it at this vertex spacing.
    fn index(&mut self, spacing: f64) {
        self.pitch = 48.0f64.max(spacing * 4.0);
        self.grid.clear();
        let pitch = self.pitch;
        let squares = |lo: (f64, f64), hi: (f64, f64)| {
            let c = |v: f64| (v / pitch).floor() as i32;
            (c(lo.0)..=c(hi.0)).flat_map(move |x| (c(lo.1)..=c(hi.1)).map(move |z| (x, z)))
        };
        for (i, s) in self.segs.iter().enumerate() {
            let r = s.half_w as f64 + verge(spacing) + BANK_M;
            let (a, b) = ((s.a[0] as f64, s.a[1] as f64), (s.b[0] as f64, s.b[1] as f64));
            for k in squares((a.0.min(b.0) - r, a.1.min(b.1) - r), (a.0.max(b.0) + r, a.1.max(b.1) + r)) {
                self.grid.entry(k).or_default().0.push(i as u32);
            }
        }
        for (i, p) in self.pads.iter().enumerate() {
            let (x, z, r) = (p[0] as f64, p[1] as f64, p[2] as f64 + BANK_M);
            for k in squares((x - r, z - r), (x + r, z + r)) {
                self.grid.entry(k).or_default().1.push(i as u32);
            }
        }
    }

    pub fn is_empty(&self) -> bool {
        self.segs.is_empty() && self.quays.is_empty()
    }

    /// Distance to the nearest kerb.
    pub fn kerb(&self, x: f64, z: f64) -> f64 {
        self.grade(x, z, 0.0, FINE_M).1
    }

    /// Height of the ground at a point whose natural height is `raw`, and the distance to the nearest kerb.
    pub fn grade(&self, x: f64, z: f64, raw: f64, spacing: f64) -> (f64, f64) {
        let (mut h, mut kerb) = self.grade_roads(x, z, raw, spacing);
        for q in &self.quays {
            let out = q.site.dist(x, z);
            if out > verge(spacing) + BANK_M {
                continue;
            }
            let f = q.site.local(x, z).1;
            let deck = crate::seaside::DECK_M + q.site.kind.slope(f) - if self.inset > 0.0 { 0.2 } else { 0.0 };
            if out <= -self.inset {
                h = deck;
            } else {
                h = h.min(deck + BANK * (out - verge(spacing.min(FINE_M))).max(0.0));
            }
            kerb = kerb.min(out);
        }
        (h, kerb)
    }

    fn grade_roads(&self, x: f64, z: f64, raw: f64, spacing: f64) -> (f64, f64) {
        let mut kerb = f64::MAX;
        let Some((segs, pads)) = self.grid.get(&((x / self.pitch).floor() as i32, (z / self.pitch).floor() as i32)) else {
            return (raw, kerb);
        };
        let (cut_verge, fill_verge) = (verge(spacing), verge(spacing.min(FINE_M)));
        // Large triangles also sag less than a hilly road does
        let below = BELOW_M + 0.02 * (spacing - FINE_M).max(0.0);
        let (mut floor, mut ceil) = (f64::MIN, f64::MAX);
        for s in segs.iter().map(|&i| &self.segs[i as usize]) {
            let (ax, az) = (s.a[0] as f64, s.a[1] as f64);
            let (dx, dz) = (s.b[0] as f64 - ax, s.b[1] as f64 - az);
            let t = (((x - ax) * dx + (z - az) * dz) / (dx * dx + dz * dz).max(1e-6)).clamp(0.0, 1.0);
            let out = (x - ax - dx * t).hypot(z - az - dz * t) - s.half_w as f64;
            if out > cut_verge + BANK_M {
                continue;
            }
            kerb = kerb.min(out);
            let bed = s.a[2] as f64 + (s.b[2] - s.a[2]) as f64 * t - below;
            ceil = ceil.min(bed + BANK * (out - cut_verge).max(0.0));
            if s.fill && raw > 1.5 && out < fill_verge + BANK_M {
                floor = floor.max(bed - BANK * (out - fill_verge).max(0.0));
            }
        }
        // The middle of a junction lies between the ends of its streets
        for p in pads.iter().map(|&i| &self.pads[i as usize]) {
            let out = (x - p[0] as f64).hypot(z - p[1] as f64) - p[2] as f64;
            if out < cut_verge + BANK_M {
                ceil = ceil.min(p[3] as f64 - below + BANK * (out - cut_verge).max(0.0));
            }
        }
        let mut h = raw.max(floor);
        if h > raw {
            for p in pads.iter().map(|&i| &self.pads[i as usize]) {
                let out = (x - p[0] as f64).hypot(z - p[1] as f64) - p[2] as f64;
                h = h.min(raw + BANK * out.max(0.0));
            }
        }
        (h.min(ceil), kerb)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::city_plan::plan_of;
    use crate::road_net::RoadKind;
    use crate::settlement::city_near;
    use crate::terrain::R_EARTH;
    use crate::tiles::{build_body_tile, BodyKind, BuiltTileData, TileKey, TERRAIN_STRIDE_FLOATS};

    /// Terrain meshes as drawn, 32 squares to a side.
    #[derive(Default)]
    struct Drawn(HashMap<TileKey, BuiltTileData>);

    impl Drawn {
        fn height(&mut self, d: DVec3, level: u8) -> f64 {
            let (key, sq) = (sphere_dir_to_tile_key(d, level), sphere_dir_to_tile_key(d, level + 5));
            let t = self.0.entry(key).or_insert_with(|| build_body_tile(key, 33, BodyKind::Earth));
            let (i, j) = ((sq.ix - (key.ix << 5)) as usize + 1, (sq.iy - (key.iy << 5)) as usize + 1);
            let v = |i: usize, j: usize| {
                let k = (j * 35 + i) * TERRAIN_STRIDE_FLOATS;
                t.center.add(DVec3::new(t.vertices[k] as f64, t.vertices[k + 1] as f64, t.vertices[k + 2] as f64))
            };
            let (a, b, c, e) = (v(i, j), v(i + 1, j), v(i, j + 1), v(i + 1, j + 1));
            // The diagonal runs from a to e
            let side = a.cross(e);
            let far = if side.dot(d) * side.dot(b) > 0.0 { b } else { c };
            let n = e.sub(a).cross(far.sub(a));
            n.dot(a) / n.dot(d) - R_EARTH
        }
    }

    /// Share of a deck under the drawn ground, by level of detail, and its greatest depth.
    fn buried(name: &str, pts: &[(DVec3, f64)], allowed: &[(u8, f64, f64)]) {
        let mut drawn = Drawn::default();
        let mut bad = Vec::new();
        for &(level, share, depth) in allowed {
            let over: Vec<f64> = pts.iter().map(|(d, h)| drawn.height(*d, level) - h).collect();
            let n = over.iter().filter(|o| **o > 0.0).count() as f64 / over.len() as f64;
            let worst = over.iter().copied().fold(f64::MIN, f64::max);
            println!("BURIED {name} L{level}: {:.2}% of {}, worst {worst:.2} m, {} tiles", n * 100.0, over.len(), drawn.0.len());
            if n > share || worst > depth {
                let i = over.iter().position(|o| *o == worst).unwrap();
                println!("  worst at {:.6},{:.6}", pts[i].0.y.asin().to_degrees(), pts[i].0.z.atan2(pts[i].0.x).to_degrees());
                bad.push(format!("{name} at L{level}: {:.2}% buried, up to {worst:.2} m", n * 100.0));
            }
        }
        assert!(bad.is_empty(), "{bad:?}");
    }

    /// Points across the deck, every few metres.
    fn across(pts: &[RoadPt], half_w: f64) -> Vec<(DVec3, f64)> {
        let mut out = Vec::new();
        for w in pts.windows(2) {
            let ahead = w[1].d.sub(w[0].d).normalize();
            let right = ahead.cross(w[0].d).normalize();
            for k in 0..3 {
                let t = k as f64 / 3.0;
                for side in [-0.97, -0.5, 0.0, 0.5, 0.97] {
                    let d = w[0].d.lerp(w[1].d, t).add(right.scale(side * half_w / R_EARTH)).normalize();
                    out.push((d, w[0].deck_h + (w[1].deck_h - w[0].deck_h) * t));
                }
            }
        }
        out
    }

    #[test]
    fn roads_and_rails_lie_on_the_ground() {
        for (lat, lon) in [(44.36, -120.58), (30.70, -109.94)] {
            let hub = city_near(lat, lon);
            let trunk = crate::city_plan::trunks_near(hub.dir, 2500.0).into_iter().max_by_key(|t| t.pts.len()).unwrap();
            let n = trunk.pts.len().min(170);
            let pts = across(&trunk.pts[..n], trunk.kind.half_width());
            buried(&format!("trunk road of {}", hub.name()), &pts, &[(16, 0.0, 0.0), (15, 0.0, 0.0), (14, 0.0, 0.0), (13, 0.002, 0.3)]);

            let plan = plan_of(&hub);
            let streets: Vec<_> = (0..plan.edges.len())
                .step_by(9)
                .filter(|&i| matches!(plan.edges[i].kind, RoadKind::Local | RoadKind::Arterial))
                .flat_map(|i| across(plan.profile(i), plan.edges[i].kind.half_width()))
                .collect();
            buried(&format!("streets of {}", hub.name()), &streets, &[(16, 0.002, 0.3), (15, 0.01, 0.6)]);
        }
    }

    /// Everything the cells along the railways and roads around a town build, also outside the plan.
    #[test]
    fn nothing_a_cell_builds_is_buried() {
        for (lat, lon) in [(44.36, -120.58), (32.464, 137.73)] {
            let hub = city_near(lat, lon);
            let mut along: Vec<DVec3> = vec![hub.dir];
            for t in trunks_near(hub.dir, 6000.0) {
                along.extend(t.pts.iter().step_by(40).map(|p| p.d));
            }
            let hubs = collect_nearby_city_hubs(sphere_dir_to_tile_key(hub.dir, 13));
            for r in plan_routes(&hubs, hub.dir, hub.east, hub.north, 4000.0) {
                along.extend(r.pts.iter().step_by(12).map(|p| tangent_to_dir(hub.dir, hub.east, hub.north, p.0, p.1)));
            }
            along.retain(|d| d.dist(hub.dir) * R_EARTH < 9000.0);
            let mut cells: Vec<TileKey> = Vec::new();
            for d in along {
                let k = sphere_dir_to_tile_key(d, 13);
                if !cells.contains(&k) {
                    cells.push(k);
                }
            }
            cells.truncate(28);
            let mut kinds: [Vec<(DVec3, f64)>; 5] = Default::default();
            for k in cells {
                let c = crate::scatter::build_tile_scatter(k, false).1.collider;
                let mut lay = |into: usize, a: (f64, f64, f64), b: (f64, f64, f64), half_w: f64| {
                    let l = (b.0 - a.0).hypot(b.1 - a.1).max(0.01);
                    for t in [0.1, 0.5, 0.9] {
                        for side in [-0.95, 0.0, 0.95] {
                            let (x, z) = (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t);
                            let (x, z) = (x - (b.1 - a.1) / l * side * half_w, z + (b.0 - a.0) / l * side * half_w);
                            kinds[into].push((tangent_to_dir(c.up, c.east, c.north, x, z), a.2 + (b.2 - a.2) * t));
                        }
                    }
                };
                for (i, s) in c.segments.iter().enumerate() {
                    if i % 5 == 0 || s.kind == RoadKind::Highway {
                        lay(s.kind as usize, (s.x0, s.z0, s.h0), (s.x1, s.z1, s.h1), s.half_w);
                    }
                }
                for s in &c.rail_barriers {
                    let f = |v: f32| v as f64;
                    lay(4, (f(s.x0), f(s.z0), f(s.h0) + 0.14), (f(s.x1), f(s.z1), f(s.h1) + 0.14), 2.05);
                }
            }
            for (pts, name) in kinds.iter().zip(["local", "arterial", "highway", "alley", "rail"]) {
                if !pts.is_empty() {
                    buried(&format!("{name} around {}", hub.name()), pts, &[(16, if name == "alley" { 0.02 } else { 0.002 }, 1.5)]);
                }
            }
        }
    }
}
