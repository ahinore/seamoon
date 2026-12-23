//! Elevated expressways over a city core: one ring plus two crossing diameters stacked at different
//! heights, each running down to street level outside the ring. Every deck is drivable.
//!
//! Geometry depends only on the city hub, so all cells that share a hub agree on it exactly;
//! each cell emits just the pieces whose midpoint it owns.

use crate::landmarks::LmBuilder;
use crate::math::DVec3;
use crate::road_net::{CellRoadNetwork, CylinderCollider, RoadKind, RoadSegment};
use crate::settlement::CityHubInfo;
use crate::terrain::{terrain_height, R_EARTH};
use crate::tiles::{sphere_dir_to_tile_key, TileKey};

const HALF_W: f64 = 7.0;
const STEP: f64 = 16.0;
const SLOPE: f64 = 0.075;
/// Clear height of the lower decks above ground, and of the upper diameter above the lower one.
const LIFT: f64 = 11.0;
const STACK: f64 = 10.0;
const RAMP: f64 = 260.0;

pub struct SkyLine {
    /// `(unit direction, deck height, ground height)`
    pub pts: Vec<(DVec3, f64, f64)>,
    pub closed: bool,
}

/// Raise `h` to the lowest profile that satisfies every point's need within the maximum grade.
fn grade_limit(h: &mut [f64], closed: bool) {
    let n = h.len();
    let laps = if closed { 2 } else { 1 };
    for k in 1..n * laps {
        let (a, b) = ((k - 1) % n, k % n);
        h[b] = h[b].max(h[a] - SLOPE * STEP);
    }
    for k in (1..n * laps).rev() {
        let (a, b) = ((k - 1) % n, k % n);
        h[a] = h[a].max(h[b] - SLOPE * STEP);
    }
}

pub fn skyway_lines(hub: &CityHubInfo) -> Vec<SkyLine> {
    if !hub.is_neon() {
        return Vec::new();
    }
    let r = hub.radius * 0.43;
    let a0 = hub.industrial_angle + 0.62;
    let at = |x: f64, z: f64| {
        let d = hub.dir.scale(R_EARTH).add(hub.east.scale(x)).add(hub.north.scale(z)).normalize();
        (d, terrain_height(d.x, d.y, d.z, 5.45))
    };
    let quarter = (r * std::f64::consts::FRAC_PI_2 / STEP).round() as usize;
    let ring: Vec<(DVec3, f64)> = (0..quarter * 4)
        .map(|i| {
            let a = a0 + i as f64 / quarter as f64 * std::f64::consts::FRAC_PI_2;
            at(r * a.cos(), r * a.sin())
        })
        .collect();
    let (inner, ramp) = ((r / STEP).round() as usize, (RAMP / STEP) as usize);
    let total = 2 * (inner + ramp);
    let diameter = |a: f64| -> Vec<(DVec3, f64)> {
        (0..=total)
            .map(|i| {
                let k = i as f64 - (inner + ramp) as f64;
                let s = if k.abs() <= inner as f64 { k * r / inner as f64 } else { k.signum() * (r + (k.abs() - inner as f64) * STEP) };
                at(s * a.cos(), s * a.sin())
            })
            .collect()
    };
    let lines = [diameter(a0), diameter(a0 + std::f64::consts::FRAC_PI_2)];
    if ring.iter().chain(lines.iter().flatten()).any(|p| p.1 < -20.0) {
        return Vec::new();
    }

    let on_ramp = |i: usize| i < ramp || i > total - ramp;
    let mut h_ring: Vec<f64> = ring.iter().map(|p| p.1 + LIFT).collect();
    let mut h_line = [0, 1].map(|l: usize| -> Vec<f64> {
        lines[l].iter().enumerate().map(|(i, p)| p.1 + if on_ramp(i) { 0.12 } else { LIFT }).collect()
    });
    let mid = total / 2;
    // Junctions share one height; the grade limit then spreads any raise along all three decks
    for _ in 0..6 {
        grade_limit(&mut h_ring, true);
        h_line.iter_mut().for_each(|h| grade_limit(h, false));
        h_line[0][mid] = h_line[0][mid].max(h_line[1][mid] + STACK);
        for l in 0..2 {
            for (ri, li) in [(l * quarter, total - ramp), ((l + 2) * quarter, ramp)] {
                let h = h_ring[ri].max(h_line[l][li]);
                h_ring[ri] = h;
                h_line[l][li] = h;
            }
        }
    }
    grade_limit(&mut h_ring, true);
    h_line.iter_mut().for_each(|h| grade_limit(h, false));

    let join = |p: &[(DVec3, f64)], h: &[f64]| p.iter().zip(h).map(|(p, &h)| (p.0, h, p.1)).collect::<Vec<_>>();
    let mut out = vec![SkyLine { pts: join(&ring, &h_ring), closed: true }];
    for l in 0..2 {
        let pts = join(&lines[l], &h_line[l]);
        let landed = |i: usize| pts[i].1 - pts[i].2 < 0.4 && pts[i].2 > 22.0;
        // End each ramp where it first meets the ground; if it never does, stop at the ring
        let lo = (0..ramp).rev().find(|&i| landed(i)).unwrap_or(ramp);
        let hi = (total - ramp + 1..=total).find(|&i| landed(i)).unwrap_or(total - ramp);
        out.push(SkyLine { pts: pts[lo..=hi].to_vec(), closed: false });
    }
    out
}

/// Add this cell's share of the decks to the road network (collision + asphalt) and to the
/// long-range landmark mesh (structure, piers, light strips).
#[allow(clippy::too_many_arguments)]
pub fn add_to_cell(
    lines: &[SkyLine],
    key: TileKey,
    net: &mut CellRoadNetwork,
    cell_center: DVec3,
    verts: &mut Vec<f32>,
    indices: &mut Vec<u32>,
    lights: &mut Vec<[f32; 4]>,
    piers: &mut Vec<CylinderCollider>,
) {
    let (east, north, up) = (net.east, net.north, net.up);
    let flat = |d: DVec3| {
        let r = d.scale(R_EARTH).sub(cell_center);
        (r.dot(east), r.dot(north))
    };
    let mut segments = Vec::new();
    let mut b = LmBuilder { verts, indices, lights, origin: DVec3::ZERO, right: east, up, fwd: north };
    let (steel, dark) = ([0.13, 0.14, 0.17], [0.07, 0.075, 0.09]);
    for (li, line) in lines.iter().enumerate() {
        let n = line.pts.len();
        let count = if line.closed { n } else { n - 1 };
        let glow = [[0.05, 0.78, 1.0], [1.0, 0.08, 0.52], [1.0, 0.46, 0.07]][li % 3];
        // Mitred cross-section at a point; uses neighbours along the whole line, so cells match exactly
        let section = |i: usize| {
            let p = |k: usize| line.pts[k % n].0;
            let (a, c) = if line.closed {
                (p(i + n - 1), p(i + 1))
            } else {
                (p((i % n).saturating_sub(1)), line.pts[(i + 1).min(n - 1)].0)
            };
            let (d, h, _) = line.pts[i % n];
            let side = c.sub(a).cross(d).normalize().scale(HALF_W);
            // A hair apart, so overlapping junction decks do not z-fight
            let o = d.scale(R_EARTH + h + 0.03 * li as f64).sub(cell_center);
            (o.sub(side), o.add(side), d, side)
        };
        for i in 0..count {
            let (p0, p1) = (line.pts[i], line.pts[(i + 1) % n]);
            if sphere_dir_to_tile_key(p0.0.add(p1.0).normalize(), key.level) != key {
                continue;
            }
            let ((l0, r0, d0, side), (l1, r1, d1, _)) = (section(i), section(i + 1));
            let nrm = r0.sub(l0).cross(l1.sub(l0)).normalize();
            let nrm = if nrm.dot(d0) < 0.0 { nrm.neg() } else { nrm };
            let base = (net.verts.len() / crate::road_net::ROAD_VERTEX_STRIDE) as u32;
            let (v0, v1) = ((i as f64 * STEP) as f32, ((i + 1) as f64 * STEP) as f32);
            for (p, u, v) in [(l0, -1.0, v0), (r0, 1.0, v0), (r1, 1.0, v1), (l1, -1.0, v1)] {
                net.verts.extend_from_slice(&[
                    p.x as f32, p.y as f32, p.z as f32, nrm.x as f32, nrm.y as f32, nrm.z as f32,
                    u, v, RoadKind::Highway.shader_id(),
                ]);
            }
            net.indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);

            let ((x0, z0), (x1, z1)) = (flat(p0.0), flat(p1.0));
            segments.push(RoadSegment {
                x0, z0, x1, z1, h0: p0.1, h1: p1.1,
                half_w: HALF_W, kind: RoadKind::Highway, is_bridge: true,
            });

            let out = side.normalize();
            b.push_quad(l0.sub(d0.scale(1.3)), r0.sub(d0.scale(1.3)), r1.sub(d1.scale(1.3)), l1.sub(d1.scale(1.3)), up.neg(), dark, 0.0);
            for (e0, e1, o) in [(l0, l1, out.neg()), (r0, r1, out)] {
                let quad = |b: &mut LmBuilder, y0: f64, y1: f64, off: f64, n: DVec3, col, emis| {
                    let s = o.scale(off);
                    b.push_quad(e0.add(d0.scale(y0)).add(s), e1.add(d1.scale(y0)).add(s), e1.add(d1.scale(y1)).add(s), e0.add(d0.scale(y1)).add(s), n, col, emis);
                };
                // No parapet where another deck joins at the same level
                let m = e0.add(e1).scale(0.5).add(cell_center);
                let (md, mh) = (m.normalize(), m.len() - R_EARTH);
                let joins = lines.iter().enumerate().filter(|(k, _)| *k != li).any(|(_, l)| {
                    l.pts.iter().any(|p| (p.1 - mh).abs() < 3.0 && p.0.dist(md) * R_EARTH < HALF_W + STEP * 0.75)
                });
                let top = if joins { -0.05 } else { 1.1 };
                quad(&mut b, -1.3, top, 0.0, o, steel, 0.0);
                quad(&mut b, -0.75, -0.45, 0.06, o, glow, 9.0);
                if !joins {
                    quad(&mut b, 0.0, 1.1, 0.0, o.neg(), steel, 0.0);
                }
            }

            let clear = p0.1 - p0.2;
            if i % 2 == 0 && clear > 4.0 {
                let across = out;
                let along = across.cross(d0).normalize();
                for s in [-4.6, 4.6] {
                    let c = d0.scale(R_EARTH + p0.1 - 1.2).sub(cell_center).add(across.scale(s));
                    let (px, pz) = (c.dot(east), c.dot(north));
                    // Never plant a column in a street
                    if !net.is_clear_of_roads(px, pz, 0.8, 0.3) {
                        continue;
                    }
                    let mut col = LmBuilder { verts: b.verts, indices: b.indices, lights: b.lights, origin: c, right: across, up: d0, fwd: along };
                    col.add_box(-0.75, 0.75, -clear - 3.0, 0.0, -0.75, 0.75, steel, 0.0);
                    col.add_box(-0.8, 0.8, -clear * 0.5, -clear * 0.5 + 0.22, -0.8, 0.8, glow, 9.0);
                    piers.push(CylinderCollider {
                        x: px as f32, z: pz as f32, radius: 0.95,
                        base_h: (p0.2 - 1.0) as f32, top_h: (p0.1 - 1.4) as f32,
                    });
                }
            }
            if i % 4 == 0 && clear > 6.0 {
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
    use crate::settlement::collect_nearby_city_hubs;

    #[test]
    fn skyways_are_connected_gentle_and_stacked() {
        let (la, lo) = (44.365f64.to_radians(), (-120.595f64).to_radians());
        let d = DVec3::new(la.cos() * lo.cos(), la.sin(), la.cos() * lo.sin());
        let k0 = sphere_dir_to_tile_key(d, 11);
        let mut cities = 0;
        for (dx, dy) in (-4..=4).flat_map(|x| [(x * 3, -3), (x * 3, 3)]) {
            let k = TileKey { ix: (k0.ix as i32 + dx) as u32, iy: (k0.iy as i32 + dy) as u32, ..k0 };
            for hub in collect_nearby_city_hubs(k) {
                let lines = skyway_lines(&hub);
                if lines.is_empty() {
                    continue;
                }
                cities += 1;
                for l in &lines {
                    for w in l.pts.windows(2) {
                        assert!((w[1].1 - w[0].1).abs() / (w[1].0.dist(w[0].0) * R_EARTH) < 0.085, "too steep");
                    }
                    assert!(l.pts.iter().all(|p| p.1 > p.2));
                }
                let height_at = |l: &SkyLine, d: DVec3| l.pts.iter().min_by(|a, b| a.0.dist(d).total_cmp(&b.0.dist(d))).unwrap().1;
                let gap = height_at(&lines[1], hub.dir) - height_at(&lines[2], hub.dir);
                assert!(gap >= STACK - 0.01, "decks collide at the centre: {gap}");
                for l in &lines[1..] {
                    let hits = l.pts.iter().filter(|p| lines[0].pts.iter().any(|q| q.0.dist(p.0) * R_EARTH < 0.5 && (q.1 - p.1).abs() < 0.01)).count();
                    assert_eq!(hits, 2, "diameter must join the ring twice, level");
                }
            }
        }
        assert!(cities > 0, "no city with skyways found");
    }

    /// The buggy laps the ring without meeting an invisible wall where one cell's deck ends and the next begins.
    #[test]
    fn nothing_blocks_the_ring_at_cell_borders() {
        use crate::road_net::guardrail_push;
        let (la, lo) = (44.365f64.to_radians(), (-120.595f64).to_radians());
        let d = DVec3::new(la.cos() * lo.cos(), la.sin(), la.cos() * lo.sin());
        let hub = crate::settlement::nearest_city(d, &[]).unwrap();
        let ring = &skyway_lines(&hub)[0];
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
