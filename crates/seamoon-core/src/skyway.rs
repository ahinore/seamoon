//! Elevated expressways over a city core: two roads across town stacked over each other, and a ring on top of
//! both, so nothing meets at the same height. Slip roads join the ring. Either end of a road across town comes
//! down to a roundabout of the street network, where the townspeople drive on and off.
//!
//! The plan of the town draws the lines (`CityPlan::skyway`), so all cells agree on them exactly; each cell
//! emits just the pieces whose midpoint it owns.

use crate::landmarks::LmBuilder;
use crate::city_plan::{dir_to_tangent, LotKind};
use crate::math::DVec3;
use crate::neon_city::NeonLot;
use crate::road_net::{CellRoadNetwork, CylinderCollider, RoadKind, RoadSegment};
use crate::terrain::R_EARTH;
use crate::tiles::{sphere_dir_to_tile_key, TileKey};

pub const HALF_W: f64 = 7.0;
/// Half width of a slip road.
pub const SLIP_W: f64 = 4.0;
/// Clear height of the lower decks above ground.
pub const LIFT: f64 = 11.0;
/// From deck to deck where one passes over another, and from a street to a deck above it.
pub const OVER_DECK: f64 = 7.5;
pub const OVER_STREET: f64 = 6.8;

pub struct SkyLine {
    /// `(unit direction, deck height, ground height)`
    pub pts: Vec<(DVec3, f64, f64)>,
    pub half_w: Vec<f64>,
    pub closed: bool,
    /// Joins two of the others.
    pub slip: bool,
}

type P2 = (f64, f64);

/// Raise `h` to the lowest profile that satisfies every point's need within the grade. `d[i]` is the way from
/// point `i` to the next.
pub fn grade_limit(h: &mut [f64], d: &[f64], slope: f64, closed: bool) {
    let n = h.len();
    let laps = if closed { 2 } else { 1 };
    for k in 1..n * laps {
        let (a, b) = ((k - 1) % n, k % n);
        h[b] = h[b].max(h[a] - slope * d[a]);
    }
    for k in (1..n * laps).rev() {
        let (a, b) = ((k - 1) % n, k % n);
        h[a] = h[a].max(h[b] - slope * d[a]);
    }
}

/// Lift the needs of the line `top` where it crosses `low`.
pub fn pass_over(top: &[P2], need: &mut [f64], closed: bool, low: &[P2], h_low: &[f64], low_closed: bool, room: f64) {
    let (n, m) = (top.len(), low.len());
    for i in 0..if closed { n } else { n - 1 } {
        let (a, b) = (top[i], top[(i + 1) % n]);
        for k in 0..if low_closed { m } else { m - 1 } {
            let (c, d) = (low[k], low[(k + 1) % m]);
            if (a.0 - c.0).abs() > 60.0 || (a.1 - c.1).abs() > 60.0 {
                continue;
            }
            if let Some((_, u)) = crate::city_plan::cross_at(a, b, c, d) {
                let h = h_low[k] + (h_low[(k + 1) % m] - h_low[k]) * u + room;
                // Decks are wide: the next points too
                for j in [i + n - 1, i, i + 1, i + 2] {
                    if closed || (n..2 * n).contains(&(j + if j < n { n } else { 0 })) {
                        need[j % n] = need[j % n].max(h);
                    }
                }
            }
        }
    }
}

/// Distance on the level from a point to a line, and the height of the line there.
fn beside(l: &SkyLine, p: DVec3) -> (f64, f64, f64) {
    let n = l.pts.len();
    let mut best = (f64::MAX, 0.0, 0.0);
    for i in 0..if l.closed { n } else { n - 1 } {
        let (a, b) = (l.pts[i], l.pts[(i + 1) % n]);
        let (v, w) = (b.0.sub(a.0), p.sub(a.0));
        if w.len() * R_EARTH > 60.0 {
            continue;
        }
        let t = (w.dot(v) / v.len_sq().max(1e-20)).clamp(0.0, 1.0);
        let d = w.sub(v.scale(t)).len() * R_EARTH;
        if d < best.0 {
            best = (d, a.1 + (b.1 - a.1) * t, l.half_w[i] + (l.half_w[(i + 1) % n] - l.half_w[i]) * t);
        }
    }
    best
}

/// Add this cell's share of the decks to the road network (collision + asphalt) and to the
/// long-range landmark mesh (structure, piers, light strips).
#[allow(clippy::too_many_arguments)]
pub fn add_to_cell(
    plan: &crate::city_plan::CityPlan,
    key: TileKey,
    net: &mut CellRoadNetwork,
    cell_center: DVec3,
    verts: &mut Vec<f32>,
    indices: &mut Vec<u32>,
    lights: &mut Vec<[f32; 4]>,
    piers: &mut Vec<CylinderCollider>,
) {
    let lines = &plan.skyway[..];
    let (east, north, up) = (net.east, net.north, net.up);
    let lots: Vec<NeonLot> = plan.lots().list.iter().filter(|l| l.kind != LotKind::Park).map(|l| NeonLot {
        x: l.x, z: l.z, width: l.width, height: l.height, rot: l.rot, base_h: 0.0, arch: l.arch, roofed: false, zone: 0, seed: 0.0, drop: 0.0,
    }).collect();
    let flat = |d: DVec3| {
        let r = d.scale(R_EARTH).sub(cell_center);
        (r.dot(east), r.dot(north))
    };
    let mut segments = Vec::new();
    let mut b = LmBuilder { verts, indices, lights, origin: DVec3::ZERO, right: east, up, fwd: north };
    let plain = crate::room_shapes::is_plain();
    let (steel, dark) = if plain { ([0.13, 0.14, 0.17], [0.07, 0.075, 0.09]) } else { ([0.36, 0.37, 0.38], [0.30, 0.31, 0.32]) };
    for (li, line) in lines.iter().enumerate() {
        let n = line.pts.len();
        let count = if line.closed { n } else { n - 1 };
        let glow = [[0.05, 0.78, 1.0], [1.0, 0.08, 0.52], [1.0, 0.46, 0.07], [0.55, 0.95, 0.35]][li.min(3)];
        // Mitred cross-section at a point; uses neighbours along the whole line, so cells match exactly
        let section = |i: usize| {
            let p = |k: usize| line.pts[k % n].0;
            let (a, c) = if line.closed {
                (p(i + n - 1), p(i + 1))
            } else {
                (p((i % n).saturating_sub(1)), line.pts[(i + 1).min(n - 1)].0)
            };
            let (d, h, _) = line.pts[i % n];
            let side = c.sub(a).cross(d).normalize().scale(line.half_w[i % n]);
            let o = d.scale(R_EARTH + h).sub(cell_center);
            (o.sub(side), o.add(side), d, side)
        };
        let mut along = 0.0;
        for i in 0..count {
            let (p0, p1) = (line.pts[i], line.pts[(i + 1) % n]);
            let s0 = along;
            along += p0.0.dist(p1.0) * R_EARTH;
            if sphere_dir_to_tile_key(p0.0.add(p1.0).normalize(), key.level) != key {
                continue;
            }
            let ((l0, r0, d0, side), (l1, r1, d1, _)) = (section(i), section(i + 1));
            let nrm = r0.sub(l0).cross(l1.sub(l0)).normalize();
            let nrm = if nrm.dot(d0) < 0.0 { nrm.neg() } else { nrm };
            let base = (net.verts.len() / crate::road_net::ROAD_VERTEX_STRIDE) as u32;
            // A slip road is painted like one side of the expressway
            let ul = if line.slip { 0.03 } else { -1.0 };
            for (p, u, v) in [(l0, ul, s0), (r0, 1.0, s0), (r1, 1.0, along), (l1, ul, along)] {
                net.verts.extend_from_slice(&[
                    p.x as f32, p.y as f32, p.z as f32, nrm.x as f32, nrm.y as f32, nrm.z as f32,
                    u, v as f32, RoadKind::Highway.shader_id(),
                ]);
            }
            net.indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);

            let clear = p0.1 - p0.2;
            let raised = clear > 1.0 && p1.1 - p1.2 > 1.0;
            let ((x0, z0), (x1, z1)) = (flat(p0.0), flat(p1.0));
            segments.push(RoadSegment {
                x0, z0, x1, z1, h0: p0.1, h1: p1.1,
                half_w: 0.5 * (line.half_w[i] + line.half_w[(i + 1) % n]), kind: RoadKind::Highway, is_bridge: raised,
            });

            let out = side.normalize();
            if plain || !raised {
                b.push_quad(l0.sub(d0.scale(1.3)), r0.sub(d0.scale(1.3)), r1.sub(d1.scale(1.3)), l1.sub(d1.scale(1.3)), up.neg(), dark, 0.0);
            } else {
                // A box girder: thin at the edges, deep in the middle
                let at = |t: f64, y: f64| (l0.add(r0.sub(l0).scale(t)).sub(d0.scale(y)), l1.add(r1.sub(l1).scale(t)).sub(d1.scale(y)));
                let prof = [(0.0, 0.55), (0.14, 1.45), (0.86, 1.45), (1.0, 0.55)].map(|(t, y)| at(t, y));
                for (k, n) in [up.neg().sub(out.scale(0.5)), up.neg(), up.neg().add(out.scale(0.5))].into_iter().enumerate() {
                    b.push_quad(prof[k].0, prof[k + 1].0, prof[k + 1].1, prof[k].1, n.normalize(), dark, 0.0);
                }
            }
            for (e0, e1, o) in [(l0, l1, out.neg()), (r0, r1, out)] {
                let quad = |b: &mut LmBuilder, y0: f64, y1: f64, off: f64, n: DVec3, col, emis| {
                    let s = o.scale(off);
                    b.push_quad(e0.add(d0.scale(y0)).add(s), e1.add(d1.scale(y0)).add(s), e1.add(d1.scale(y1)).add(s), e0.add(d0.scale(y1)).add(s), n, col, emis);
                };
                // No parapet where a slip road runs alongside
                let m = e0.add(e1).scale(0.5).add(cell_center);
                let (md, mh) = (m.normalize(), m.len() - R_EARTH);
                let joins = lines.iter().enumerate().filter(|(k, l)| *k != li && (l.slip || line.slip)).any(|(_, l)| {
                    let (d, h, w) = beside(l, md);
                    d < w + 1.0 && (h - mh).abs() < 1.0
                });
                let wall = raised && !joins;
                quad(&mut b, if plain || !raised { -1.3 } else { -0.55 }, if wall { 1.1 } else { -0.05 }, 0.0, o, steel, 0.0);
                if raised {
                    if plain { quad(&mut b, -0.75, -0.45, 0.06, o, glow, 9.0) } else { quad(&mut b, -0.42, -0.30, 0.05, o, glow, 9.0) }
                }
                if wall {
                    // The parapet has a thickness, and a rail on top
                    let t = if plain { 0.0 } else { -0.22 };
                    quad(&mut b, 0.0, 1.1, t, o.neg(), steel, 0.0);
                    if !plain {
                        let (i0, i1) = (e0.add(o.scale(t)), e1.add(o.scale(t)));
                        b.push_quad(e0.add(d0.scale(1.1)), e1.add(d1.scale(1.1)), i1.add(d1.scale(1.1)), i0.add(d0.scale(1.1)), up, steel, 0.0);
                    }
                }
            }
            // Slip roads begin and end in the air
            if line.slip && (i == 0 || i + 1 == count) {
                let (l, r, d) = if i == 0 { (l0, r0, d0) } else { (l1, r1, d1) };
                let n = if i == 0 { l0.sub(l1) } else { l1.sub(l0) }.normalize();
                b.push_quad(l.sub(d.scale(1.3)), r.sub(d.scale(1.3)), r, l, n, steel, 0.0);
            }

            const PIER_M: f64 = 32.0;
            if (s0 / PIER_M).floor() != (along / PIER_M).floor() && clear > 4.0 {
                let across = out;
                let fwd = across.cross(d0).normalize();
                let ahead = fwd.dot(p1.0.sub(p0.0)).signum();
                let w = line.half_w[i];
                let feet: &[f64] = if w < 5.0 { &[0.0] } else { &[-4.6, 4.6] };
                let slope = (p1.1 - p0.1) / (along - s0);
                for &s in feet {
                    let place = |a: f64, s: f64| {
                        let c = d0.scale(R_EARTH + p0.1 - 1.2 + slope * a).sub(cell_center).add(across.scale(s)).add(fwd.scale(a * ahead));
                        (c, c.dot(east), c.dot(north))
                    };
                    // Never plant a column in a street, in a house or its doorway, or through a deck below
                    let free = |c: DVec3, px: f64, pz: f64| {
                        let cd = c.add(cell_center).normalize();
                        let (x, z) = dir_to_tangent(plan.hub.dir, plan.hub.east, plan.hub.north, cd);
                        net.is_clear_of_roads(px, pz, 0.8, 0.3)
                            && !lots.iter().any(|l| l.hinders(x, z, 1.1))
                            && !lines.iter().enumerate().any(|(k, l)| {
                                let (d, h, w) = beside(l, cd);
                                k != li && d < w + 1.6 && h < p0.1
                            })
                    };
                    let sides = if s == 0.0 { [0.0, 1.8, -1.8] } else { [s, s * 0.68, s * 1.26] };
                    let spot = [0.0, 4.0, -4.0, 8.0, -8.0, 12.0].iter().flat_map(|&a| sides.map(|s| (a, s))).map(|(a, s)| place(a, s)).find(|&(c, x, z)| free(c, x, z));
                    let Some((c, px, pz)) = spot else { continue };
                    let mut col = LmBuilder { verts: b.verts, indices: b.indices, lights: b.lights, origin: c, right: across, up: d0, fwd };
                    if plain {
                        col.add_box(-0.75, 0.75, -clear - 3.0, 0.0, -0.75, 0.75, steel, 0.0);
                        col.add_box(-0.8, 0.8, -clear * 0.5, -clear * 0.5 + 0.22, -0.8, 0.8, glow, 9.0);
                    } else {
                        let foot = 1.2 - clear;
                        col.add_post(&[
                            (foot - 4.2, 0.92, 0.92, 0.26), (foot + 0.62, 0.92, 0.92, 0.26), (foot + 0.74, 0.72, 0.68, 0.22),
                            (-1.75, 0.66, 0.62, 0.20), (-0.75, 1.20, 0.74, 0.20), (0.25, 1.20, 0.74, 0.20),
                        ], steel);
                        // A slim band of light in the shaft
                        let y = foot + (-1.75 - foot) * 0.72;
                        for (x0, x1, z0, z1) in [(-0.49, 0.49, 0.60, 0.72), (-0.49, 0.49, -0.72, -0.60), (0.64, 0.75, -0.45, 0.45), (-0.75, -0.64, -0.45, 0.45)] {
                            col.add_box(x0, x1, y, y + 0.10, z0, z1, glow, 7.0);
                        }
                    }
                    piers.push(CylinderCollider {
                        x: px as f32, z: pz as f32, radius: 0.95,
                        base_h: (p0.2 - 1.0) as f32, top_h: (p0.1 - 1.4) as f32,
                    });
                }
            }
            if (s0 / 64.0).floor() != (along / 64.0).floor() && clear > 6.0 {
                let c = d0.scale(R_EARTH + p0.1 - 2.2).sub(cell_center);
                b.lights.push([c.x as f32, c.y as f32, c.z as f32, 3.0 + [1.0, 4.0, 2.0][li % 3]]);
            }
        }
    }
    net.segments.extend(segments);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::city_plan::plan_of;
    use crate::settlement::settlements_around;

    #[test]
    fn skyways_are_connected_gentle_and_stacked() {
        let (mut cities, mut roads, mut slips) = (0, 0, 0);
        for (lat, lon) in [(44.365, -120.595), (30.7, -109.9)] {
            let k = crate::settlement::city_cell_near(lat, lon);
            for hub in settlements_around(k, 6).into_iter().filter(|h| h.is_neon()) {
                cities += 1;
                let p = plan_of(&hub);
                for l in &p.skyway {
                    let steep = l.pts.windows(2).map(|w| (w[1].1 - w[0].1).abs() / (w[1].0.dist(w[0].0) * R_EARTH)).fold(0.0, f64::max);
                    assert!(steep < 0.105, "{} climbs at {steep:.3}, slip {}", hub.name(), l.slip);
                    assert!(l.pts.iter().all(|p| p.1 > p.2 - 0.2), "{} runs underground", hub.name());
                }
                roads += p.skyway.iter().filter(|l| !l.slip && !l.closed).count();
                slips += p.skyway.iter().filter(|l| l.slip).count();
                assert!(p.skyway.is_empty() || p.skyway.iter().any(|l| l.slip), "no way onto the ring of {}", hub.name());
            }
        }
        println!("SKY {cities} cities, {roads} roads across, {slips} slip roads");
        assert!(cities > 4 && roads * 10 > cities * 12, "{roads} roads across {cities} cities");
    }

    /// The buggy laps the ring without meeting an invisible wall where one cell's deck ends and the next begins.
    #[test]
    fn nothing_blocks_the_ring_at_cell_borders() {
        use crate::road_net::guardrail_push;
        let (la, lo) = (44.365f64.to_radians(), (-120.595f64).to_radians());
        let d = DVec3::new(la.cos() * lo.cos(), la.sin(), la.cos() * lo.sin());
        let hub = crate::settlement::nearest_city(d, &[]).unwrap();
        let plan = plan_of(&hub);
        let ring = &plan.skyway[0];
        let mut keys: Vec<TileKey> = ring.pts.iter().map(|p| sphere_dir_to_tile_key(p.0, crate::scatter::SCATTER_LEVEL)).collect();
        keys.sort_by_key(|k| (k.face as u32, k.ix, k.iy));
        keys.dedup();
        assert!(keys.len() > 1, "the ring must cross a cell border");
        let cells: Vec<_> = keys.iter().map(|&k| crate::scatter::build_tile_scatter(k, false).1).collect();
        let n = ring.pts.len();
        for i in 0..n {
            let (a, b) = (ring.pts[i], ring.pts[(i + 1) % n]);
            for t in [0.0, 0.25, 0.5, 0.75] {
                let (c, h) = (a.0.scale(1.0 - t).add(b.0.scale(t)).normalize(), a.1 + (b.1 - a.1) * t);
                let side = b.0.sub(a.0).cross(c).normalize();
                for off in [-HALF_W * 0.6, 0.0, HALF_W * 0.6] {
                    let p = c.scale(R_EARTH + h).add(side.scale(off));
                    let hit = guardrail_push(cells.iter().map(|c| &c.collider), p, h, 1.45);
                    assert!(hit.is_none(), "blocked at point {i}+{t}, {off} m off the centre");
                    let post = cells.iter().any(|c| c.collider.resolve_obstacles(p, h, 1.45, false).is_some());
                    assert!(!post, "something stands on the deck at point {i}+{t}, {off} m off the centre");
                }
            }
        }
    }
}
