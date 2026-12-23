//! Procedural Batched Scatter Generator (Forest-only 3D Trees & 3D Procedural Cities)
//! + 2D Surface Topographic / Nearest-City Map Sampler in pure Rust.

use crate::city_map::{CellCityMap, MapZone};
use crate::neon_city::{build_neon_megastructures, LotGrid, NeonLot};
use crate::hero_building::{compute_entry_ramp, EnterableSpec};
use crate::landmarks::{build_cell_landmarks, emit_kowloon_yokocho_quarter, emit_shopping_mall_at};
use crate::math::DVec3;
use crate::noise::hash3a;
use crate::rail_net::{build_cell_rail_network, RailTrackPath};
use crate::road_net::{
    build_cell_road_network, classify_settlement_tier, collect_nearby_city_hubs,
    query_nearest_city_hub, BuildingCollider, CellRoadCollider, CylinderCollider,
    OrientedBoxCollider, PoiKind, RoadKind, SettlementTier, WorldPoi,
};
use crate::street_props::build_cell_street_props;
use crate::terrain::{terrain_height, terrain_moisture, R_EARTH};
use crate::tiles::{cube_to_sphere_dir, sphere_dir_to_tile_key, TileKey};
use crate::voxel_city::{
    classify_region_style, pick_cyber_building, pick_voxel_building, RegionStyle, UrbanZone, NUM_VOXEL_ARCHETYPES,
};

/// Per-instance GPU payload: 8 floats (32 bytes)
/// [local_x, local_y, local_z, scale_xz, scale_y, rot_y, seed, kind]
pub const INSTANCE_STRIDE_FLOATS: usize = 8;

pub struct TileScatter {
    pub trees: Vec<f32>,
    /// Per-archetype procedural voxel building instances (12 distinct architectural forms!).
    /// `kind` packs `region_style (0..5) + zone (0..3) * 8`.
    pub voxel_buildings: [Vec<f32>; NUM_VOXEL_ARCHETYPES],
    /// 3D road, expressway, river bridge & concrete pier geometry (`ROAD_VERTEX_STRIDE = 9` floats/vert),
    /// positions stored relative to `cell_center`!
    pub road_verts: Vec<f32>,
    pub road_indices: Vec<u32>,
    /// 3D batched streetscape props (traffic lights, streetlamps, neon signs, blue road signs, guardrails, benches)
    /// (`PROP_VERTEX_STRIDE = 10` floats/vert), relative to `cell_center`!
    pub prop_verts: Vec<f32>,
    pub prop_indices: Vec<u32>,
    /// Long-range 3D procedural landmarks, coastal ports, ships, smokestacks, stadiums, towers, stations & rails
    /// (`PROP_VERTEX_STRIDE = 10` floats/vert), relative to `cell_center`!
    pub landmark_verts: Vec<f32>,
    pub landmark_indices: Vec<u32>,
    /// Towers eligible for facade megastructures. Turned into a mesh by [`TileScatter::build_neon`].
    pub neon_lots: LotGrid,
    pub neon_seed: i32,
    /// Continuous 3D railway track polylines inside this cell for running articulated voxel trains!
    pub rail_tracks: Vec<RailTrackPath>,
    /// 3D dynamic night light emitters (`[rel_x, rel_y, rel_z, kind_pack]`) relative to `cell_center`!
    pub prop_lights: Vec<[f32; 4]>,
    /// Compact 3D road deck, viaduct guardrail & building collider for Buggy physics!
    pub collider: CellRoadCollider,
    pub tree_count: usize,
    pub building_count: usize,
}

impl TileScatter {
    /// Build this cell's sign / skybridge / cable mesh; also registers its street-level neon lights.
    pub fn build_neon(&mut self, cell_center: DVec3, mobile: bool) -> (Vec<f32>, Vec<u32>) {
        if self.neon_lots.lots.is_empty() {
            return Default::default();
        }
        let c = &self.collider;
        let max_verts = if mobile { 16_000 } else { 90_000 };
        let m = build_neon_megastructures(&self.neon_lots, c.up, cell_center, c.east, c.north, self.neon_seed, max_verts);
        self.prop_lights.extend(m.lights);
        self.neon_lots = LotGrid::default();
        (m.verts, m.indices)
    }
}

impl Default for TileScatter {
    fn default() -> Self {
        Self {
            trees: Vec::new(),
            voxel_buildings: std::array::from_fn(|_| Vec::new()),
            road_verts: Vec::new(),
            road_indices: Vec::new(),
            prop_verts: Vec::new(),
            prop_indices: Vec::new(),
            landmark_verts: Vec::new(),
            landmark_indices: Vec::new(),
            neon_lots: LotGrid::default(),
            neon_seed: 0,
            rail_tracks: Vec::new(),
            prop_lights: Vec::new(),
            collider: CellRoadCollider::default(),
            tree_count: 0,
            building_count: 0,
        }
    }
}

/// Height factor across a city: a main peak at the centre, three secondary high-rise districts where the ring
/// expressway passes, and low blocks at the limits. `angle` is measured from the industrial sector.
fn skyline_factor(ring: f64, angle: f64) -> f64 {
    let t = (ring / 1.05).clamp(0.0, 1.0);
    let main = 1.35 - 0.85 * t * t * (3.0 - 2.0 * t);
    let peak = [1.25f64, 2.9, 4.7]
        .iter()
        .map(|a| {
            let d2 = ring * ring + 0.50 * 0.50 - 2.0 * ring * 0.50 * (angle - a).cos();
            (-d2 / (0.17 * 0.17)).exp()
        })
        .fold(0.0, f64::max);
    main + 1.25 * peak
}

/// Apply the skyline to one building: shops and halls stay low, one tenement in eight becomes a slender tower.
fn skyline_height(arch: usize, width: f64, height: f64, factor: f64, r: f64) -> f64 {
    if matches!(arch, 2 | 3) {
        return height * factor.min(1.2);
    }
    let slim = if matches!(arch, 7 | 13) && (r * 7.31).fract() < 0.125 { 1.8 } else { 1.0 };
    (height * factor * slim).min(width * 10.0)
}

/// Exact clearance for a wall-to-wall cyberpunk lot: roads and rails against the real square footprint
/// (centre, corners, edge midpoints), then every circular prop and every placed tower.
fn cyber_lot_clear(
    lot: &NeonLot,
    roads: &crate::road_net::CellRoadNetwork,
    rail: &crate::rail_net::CellRailNetwork,
    circles: &[(f64, f64, f64)],
    lots: &LotGrid,
) -> bool {
    if lots.near(lot.x, lot.z, 56.0).any(|(_, o)| lot.overlaps(o, 0.9)) || circles.iter().any(|&(x, z, r)| lot.hits_circle(x, z, r + 0.2)) {
        return false;
    }
    let c = lot.corners(0.0);
    let half = lot.width * 0.5;
    roads.is_clear_of_roads(lot.x, lot.z, half, 0.9)
        && rail.is_clear_of_rails(lot.x, lot.z, half, 5.2)
        && (0..4).all(|i| {
            let (a, b) = (c[i], c[(i + 1) & 3]);
            let m = ((a.0 + b.0) * 0.5, (a.1 + b.1) * 0.5);
            [a, m].iter().all(|p| roads.is_clear_of_roads(p.0, p.1, 0.0, 0.9) && rail.is_clear_of_rails(p.0, p.1, 0.0, 5.0))
        })
}

/// Canonical CubeSphere level for world-locked tree & building scatter (~1.22 km cells).
/// Anchoring scatter to a single fixed level guarantees trees NEVER pop, jump, or vanish
/// as the terrain QuadTree refines across levels 12 -> 13 -> 14 -> 15 -> 16!
pub const SCATTER_LEVEL: u8 = 13;

/// Generate forest-only 3D trees and 3D procedural city towers for a canonical `SCATTER_LEVEL` cell.
/// Positions are stored relative to `cell_center` (double-precision subtraction -> zero float32 jitter!).
pub fn build_tile_scatter(key: TileKey, mobile: bool) -> (DVec3, TileScatter) {
    let mut out = TileScatter::default();
    let scale = 2.0 / ((1u64 << key.level) as f64);
    let u0 = -1.0 + (key.ix as f64) * scale;
    let v0 = -1.0 + (key.iy as f64) * scale;

    let cd = cube_to_sphere_dir(key.face, u0 + scale * 0.5, v0 + scale * 0.5);
    let cell_center = cd.scale(R_EARTH);

    // Quick center check to skip deep ocean / high snow-only peaks immediately
    let ch = terrain_height(cd.x, cd.y, cd.z, 0.0);
    if ch < -180.0 || ch > 3200.0 {
        return (cell_center, out);
    }

    let grid_n: usize = if mobile { 12 } else { 16 };
    let cell_u = scale / (grid_n as f64);
    let seed_base = ((key.face as i32) * 73856093) ^ ((key.level as i32) * 19349663)
        ^ ((key.ix as i32).wrapping_mul(83492791)) ^ ((key.iy as i32).wrapping_mul(297121507));

    // =========================================================================
    // PHASE 1: GENERATE CONNECTED ORGANIC ROAD NETWORK, EXPRESSWAYS & BRIDGES + 18x18 CACHE!
    // =========================================================================
    let (mut road_net, terrain_cache) = build_cell_road_network(key, cd, cell_center, mobile);
    let r_east = road_net.east;
    let r_north = road_net.north;
    let mut has_roads = !road_net.segments.is_empty();

    // =========================================================================
    // PHASE 1.5: ICONIC URBAN LANDMARKS, COASTAL PORTS, SHIPS, SMOKESTACKS,
    //            TRAIN STATIONS, RAILWAY NETWORK & PORT/INDUSTRIAL ACCESS ROADS!
    //   Generated BEFORE Phase-2 buildings so footprints are 100% reserved!
    // =========================================================================
    let mut bldg_colliders: Vec<BuildingCollider> = Vec::new();
    let mut cyl_colliders: Vec<CylinderCollider> = Vec::with_capacity(128);
    let mut extra_oboxes: Vec<OrientedBoxCollider> = Vec::new();
    let mut cell_pois: Vec<WorldPoi> = Vec::with_capacity(160);
    let city_hubs = collect_nearby_city_hubs(key);

    // Elevated expressways come first: landmarks, rails and towers then keep clear of them
    let mut sky = (Vec::new(), Vec::new());
    for hub in &city_hubs {
        if hub.dir.dist(cd) * R_EARTH < crate::skyway::city_edge(hub.tier) + 900.0 {
            let lines = crate::skyway::skyway_lines(hub);
            crate::skyway::add_to_cell(&lines, key, &mut road_net, cell_center, &mut sky.0, &mut sky.1, &mut out.prop_lights, &mut cyl_colliders);
        }
    }

    let lm = build_cell_landmarks(
        key,
        &road_net,
        &terrain_cache,
        &city_hubs,
        cd,
        cell_center,
        seed_base,
        mobile,
    );
    out.landmark_verts = lm.verts;
    out.landmark_indices = lm.indices;
    let base_v = (out.landmark_verts.len() / crate::street_props::PROP_VERTEX_STRIDE) as u32;
    out.landmark_verts.extend_from_slice(&sky.0);
    out.landmark_indices.extend(sky.1.iter().map(|i| i + base_v));
    out.prop_lights.extend(lm.lights);
    // Register solid cylinder colliders for ALL 14 landmark types (ports, towers, factories, stadiums, etc.)!
    for &(lx, lz, lr) in &lm.footprints {
        let lh = terrain_cache.sample(lx, lz).h.max(0.0);
        cyl_colliders.push(CylinderCollider {
            x: lx as f32,
            z: lz as f32,
            radius: ((lr * 0.68).max(2.6)) as f32,
            base_h: (lh - 3.0) as f32,
            top_h: (lh + 120.0) as f32,
        });
    }
    let mut lm_footprints = lm.footprints;

    // Connect drivable asphalt access roads directly to coastal ports, industrial plants & stadiums FIRST
    // so the Railway Network knows every road and automatically emits flush `踏切` or elevated `高架`!
    for &(ax, az, is_ind) in &lm.access_points {
        road_net.connect_access_road(
            &terrain_cache,
            cell_center,
            cd,
            ax,
            az,
            if is_ind { RoadKind::Arterial } else { RoadKind::Local },
        );
    }
    has_roads = !road_net.segments.is_empty();

    // Build Train Stations, Intra-City / Inter-City Railways, Grade-Separated Overpasses (`高架`),
    // Level Crossings (`踏切`) & Port Freight Rail Spurs!
    // (Trunk lines also cross cells without a single road)
    let rail = if has_roads || !lm.access_points.is_empty() || !city_hubs.is_empty() {
        let r = build_cell_rail_network(
            key,
            &terrain_cache,
            &road_net.segments,
            &city_hubs,
            &lm.access_points,
            &lm_footprints,
            cd,
            cell_center,
            r_east,
            r_north,
            mobile,
        );
        if !r.indices.is_empty() {
            let base_v = (out.landmark_verts.len() / crate::street_props::PROP_VERTEX_STRIDE) as u32;
            out.landmark_verts.extend_from_slice(&r.verts);
            out.landmark_indices.extend(r.indices.iter().map(|&ix| ix + base_v));
        }
        out.prop_lights.extend(r.lights.iter().copied());
        lm_footprints.extend_from_slice(&r.footprints);
        out.rail_tracks = r.tracks.clone();

        for &(fx, fz) in &r.station_points {
            // Only connect station forecourt access road if the ENTIRE spur stays clear of
            // every station platform OBB, headhouse OBB, AND railway track!
            if r.is_clear_of_rails(fx, fz, 5.0, 3.0) {
                road_net.connect_access_road_avoiding(
                    &terrain_cache,
                    cell_center,
                    cd,
                    fx,
                    fz,
                    RoadKind::Local,
                    &[],
                    &r.oriented_boxes,
                    &r.rail_segments,
                );
            }
        }
        has_roads = !road_net.segments.is_empty();
        r
    } else {
        crate::rail_net::CellRailNetwork::default()
    };

    if has_roads {
        let half_cell_m = (std::f64::consts::FRAC_PI_2 * R_EARTH / ((1u64 << key.level) as f64)) * 0.56;
        let city_map = CellCityMap::build(
            cd,
            r_east,
            r_north,
            half_cell_m + 60.0,
            &terrain_cache,
            &city_hubs,
            &road_net,
        );
        let mut placed_footprints: Vec<(f64, f64, f64)> = Vec::with_capacity(480 + lm_footprints.len());
        placed_footprints.extend_from_slice(&lm_footprints);
        // Classify this cell's dominant Settlement Tier (Village / Town / City / Metropolis)
        // Beyond a city's edge the same hub only governs ordinary suburbs
        let cell_tier = query_nearest_city_hub(&city_hubs, cd)
            .map(|(d, _, _, hu)| (d, classify_settlement_tier(hu)))
            .map_or(SettlementTier::Town, |(d, t)| {
                let edge = crate::skyway::city_edge(t);
                if edge > 0.0 && d > edge + 500.0 { SettlementTier::Town } else { t }
            });
        let edge_m = crate::skyway::city_edge(cell_tier);
        // Distance from the centre as a fraction of the city radius
        let ring_at = |x: f64, z: f64| {
            let p = crate::road_net::tangent_to_dir(cd, r_east, r_north, x, z);
            query_nearest_city_hub(&city_hubs, p).map_or(9.0, |h| h.0 / edge_m.max(1.0))
        };
        let skyline_at = |x: f64, z: f64| {
            let p = crate::road_net::tangent_to_dir(cd, r_east, r_north, x, z);
            query_nearest_city_hub(&city_hubs, p).map_or(1.0, |h| skyline_factor(h.0 / edge_m.max(1.0), h.1 - h.2))
        };
        // Cities & metropolises grow as cyberpunk megacities; towns and villages keep regional architecture
        let cyber = matches!(cell_tier, SettlementTier::City | SettlementTier::Metropolis);
        let mut neon_lots = LotGrid::default();
        let max_cell_bldgs: usize = match (mobile, cell_tier) {
            (true, SettlementTier::Metropolis) => 260,
            (true, _) => 130,
            (false, SettlementTier::Metropolis) => 850,
            (false, SettlementTier::City) => 650,
            (false, SettlementTier::Town) => 260,
            (false, SettlementTier::Village) => 120,
        };
        bldg_colliders.reserve(max_cell_bldgs);
        let mut pending_alleys: Vec<(f64, f64, f64, f64, f64, f64, f64, f64)> = Vec::with_capacity(128);
        let max_alleys: usize = if mobile { 48 } else { 140 };
        let mut bldg_lots_placed: usize = 0;
        let max_bldg_lots: usize = if mobile { 14 } else { 36 };

        // ---------------------------------------------------------------------
        // PHASE 2.0a: KOWLOON-STYLE NEON YOKOCHO / IZAKAYA / YATAI DOWNTOWN QUARTER!
        // Placed right in the downtown heart of Metropolises, Cities & Towns (NOT Villages!)
        // with walkable back-alleys wired straight into the city street & citizen graph!
        // ---------------------------------------------------------------------
        if cell_tier != SettlementTier::Village {
            let mut yokocho_placed = false;
            for seg_idx in 0..road_net.lot_edges.len() {
                if yokocho_placed {
                    break;
                }
                let seg = road_net.lot_edges[seg_idx];
                if seg.is_bridge || seg.kind == RoadKind::Highway {
                    continue;
                }
                let seg_len = seg.len();
                if seg_len < 34.0 {
                    continue;
                }
                let dx = (seg.x1 - seg.x0) / seg_len;
                let dz = (seg.z1 - seg.z0) / seg_len;
                let nx = -dz;
                let nz = dx;
                let mid_s = seg_len * 0.5;
                for &side in &[1.0f64, -1.0f64] {
                    if yokocho_placed {
                        break;
                    }
                    let out_x = nx * side;
                    let out_z = nz * side;
                    let yk_cx = seg.x0 + dx * mid_s + out_x * (seg.half_w + 15.5);
                    let yk_cz = seg.z0 + dz * mid_s + out_z * (seg.half_w + 15.5);
                    let y_gs = terrain_cache.sample(yk_cx, yk_cz);
                    let y_mp = city_map.sample(yk_cx, yk_cz);
                    let in_downtown = matches!(y_mp.zone, MapZone::CommercialCore | MapZone::CommercialStrip);
                    if !in_downtown || y_gs.h < 18.0 || y_gs.river > 0.05 || y_gs.slope > 0.15 {
                        continue;
                    }
                    let clear = road_net.is_clear_of_roads(yk_cx, yk_cz, 16.5, 1.0)
                        && rail.is_clear_of_rails(yk_cx, yk_cz, 18.0, 3.0)
                        && placed_footprints.iter().all(|&(ox, oz, orad)| (yk_cx - ox).hypot(yk_cz - oz) >= 19.5 + orad);
                    if !clear {
                        continue;
                    }
                    // Find exact adjacent street elevation for flush yokocho back-alley mouth!
                    let mut best_st: Option<(f64, f64, f64, f64, f64, f64, f64)> = None;
                    for rseg in &road_net.segments {
                        if rseg.is_bridge || rseg.kind == RoadKind::Highway || rseg.kind == RoadKind::Alley {
                            continue;
                        }
                        let rdx = rseg.x1 - rseg.x0;
                        let rdz = rseg.z1 - rseg.z0;
                        let rl2 = rdx * rdx + rdz * rdz;
                        if rl2 < 0.25 {
                            continue;
                        }
                        let u = (((yk_cx - rseg.x0) * rdx + (yk_cz - rseg.z0) * rdz) / rl2).clamp(0.0, 1.0);
                        let cx = rseg.x0 + rdx * u;
                        let cz = rseg.z0 + rdz * u;
                        let d = (yk_cx - cx).hypot(yk_cz - cz);
                        if d < 32.0 && best_st.map_or(true, |b| d < b.6) {
                            let rl = rl2.sqrt();
                            let st_tx = rdx / rl;
                            let st_tz = rdz / rl;
                            let st_sl = (rseg.h1 - rseg.h0) / rl;
                            let mut snx = st_tz;
                            let mut snz = -st_tx;
                            if (yk_cx - cx) * snx + (yk_cz - cz) * snz < 0.0 {
                                snx = -snx;
                                snz = -snz;
                            }
                            let sx = cx + snx * (rseg.half_w * (rseg.kind.asphalt_frac() + 0.14));
                            let sz = cz + snz * (rseg.half_w * (rseg.kind.asphalt_frac() + 0.14));
                            let sh = rseg.h0 + (rseg.h1 - rseg.h0) * u;
                            best_st = Some((sx, sz, sh, st_tx, st_tz, st_sl, d));
                        }
                    }
                    if let Some((sx, sz, sh, st_tx, st_tz, st_sl, _)) = best_st {
                        let yd = crate::road_net::tangent_to_dir(cd, r_east, r_north, yk_cx, yk_cz);
                        let mut yh = terrain_height(yd.x, yd.y, yd.z, 5.45);
                        // Sample 4 corners of the 24m yokocho block so stone alley floor sits cleanly above sloped grass!
                        for &(ox, oz) in &[(-11.0, -9.0), (11.0, -9.0), (-11.0, 9.0), (11.0, 9.0)] {
                            let cd_k = crate::road_net::tangent_to_dir(cd, r_east, r_north, yk_cx + ox, yk_cz + oz);
                            yh = yh.max(terrain_height(cd_k.x, cd_k.y, cd_k.z, 5.45));
                        }
                        let fwd_x = -out_x;
                        let fwd_z = -out_z;
                        emit_kowloon_yokocho_quarter(
                            cell_center,
                            cd,
                            r_east,
                            r_north,
                            yk_cx,
                            yk_cz,
                            yh,
                            fwd_x,
                            fwd_z,
                            cell_tier == SettlementTier::Metropolis,
                            &mut out.landmark_verts,
                            &mut out.landmark_indices,
                            &mut out.prop_lights,
                        );
                        // Wire the central lantern-lit back-alley directly into the city sidewalk
                        // so autonomous citizens stroll right through the izakaya & yatai quarter!
                        let back_x = yk_cx - fwd_x * 9.5;
                        let back_z = yk_cz - fwd_z * 9.5;
                        road_net.add_building_alley(
                            &terrain_cache,
                            cell_center,
                            cd,
                            back_x,
                            back_z,
                            sx,
                            sz,
                            sh,
                            st_tx,
                            st_tz,
                            st_sl,
                        );
                        cell_pois.push(WorldPoi {
                            x: yk_cx as f32,
                            z: yk_cz as f32,
                            h: (yh + 0.15) as f32,
                            kind: PoiKind::Commercial,
                        });
                        cell_pois.push(WorldPoi {
                            x: back_x as f32,
                            z: back_z as f32,
                            h: (yh + 0.15) as f32,
                            kind: PoiKind::Commercial,
                        });
                        // Solid OBB colliders for the 4 flanking micro-tenements (leaving the central 3m alley OPEN & WALKABLE!)
                        let cos_r = fwd_z;
                        let sin_r = fwd_x;
                        let rx = fwd_z;
                        let rz = -fwd_x;
                        for &(lx, lz) in &[(-8.2f64, 6.4f64), (8.2, 6.4), (-8.2, -6.4), (8.2, -6.4)] {
                            extra_oboxes.push(OrientedBoxCollider {
                                x: (yk_cx + rx * lx + fwd_x * lz) as f32,
                                z: (yk_cz + rz * lx + fwd_z * lz) as f32,
                                half_w: 6.4,
                                half_d: 4.8,
                                cos_r: cos_r as f32,
                                sin_r: sin_r as f32,
                                base_h: (yh - 3.0) as f32,
                                top_h: (yh + 24.0) as f32,
                            });
                        }
                        placed_footprints.push((yk_cx, yk_cz, 19.5));
                        lm_footprints.push((yk_cx, yk_cz, 19.5));
                        yokocho_placed = true;
                    }
                }
            }
        }

        // ---------------------------------------------------------------------
        // PHASE 2.0: REGIONAL SHOPPING MALL (`ショッピングモール`) + 8-BAY STRIPED PARKING LOT!
        // Placed FIRST on a clear urban arterial/local parcel so it gets a grand storefront & parking!
        // ---------------------------------------------------------------------
        let mut mall_placed = false;
        for seg_idx in 0..road_net.lot_edges.len() {
            let seg = road_net.lot_edges[seg_idx];
            if mall_placed {
                break;
            }
            if seg.is_bridge || seg.kind == RoadKind::Highway {
                continue;
            }
            let seg_len = seg.len();
            if seg_len < 36.0 {
                continue;
            }
            let dx = (seg.x1 - seg.x0) / seg_len;
            let dz = (seg.z1 - seg.z0) / seg_len;
            let nx = -dz;
            let nz = dx;
            let mid_s = seg_len * 0.5;
            for &side in &[-1.0f64, 1.0f64] {
                if mall_placed {
                    break;
                }
                let out_x = nx * side;
                let out_z = nz * side;
                // Parking lot sits directly beside street (`half_w + 9.5m`), Mall sits right behind lot (`+17m`)!
                let lot_cx = seg.x0 + dx * mid_s + out_x * (seg.half_w + 9.5);
                let lot_cz = seg.z0 + dz * mid_s + out_z * (seg.half_w + 9.5);
                let mall_cx = seg.x0 + dx * mid_s + out_x * (seg.half_w + 26.5);
                let mall_cz = seg.z0 + dz * mid_s + out_z * (seg.half_w + 26.5);

                let m_gs = terrain_cache.sample(mall_cx, mall_cz);
                let l_gs = terrain_cache.sample(lot_cx, lot_cz);
                if m_gs.h < 18.0 || m_gs.river > 0.05 || m_gs.slope > 0.16 || l_gs.slope > 0.16 || m_gs.urban < 0.14 {
                    continue;
                }
                let mall_clear = road_net.is_clear_of_roads(mall_cx, mall_cz, 20.0, 2.0)
                    && rail.is_clear_of_rails(mall_cx, mall_cz, 20.0, 4.0)
                    && road_net.is_clear_of_roads(lot_cx, lot_cz, 6.2, 0.5)
                    && rail.is_clear_of_rails(lot_cx, lot_cz, 12.0, 3.0)
                    && placed_footprints.iter().all(|&(ox, oz, orad)| {
                        (mall_cx - ox).hypot(mall_cz - oz) >= 21.0 + orad
                            && (lot_cx - ox).hypot(lot_cz - oz) >= 13.5 + orad
                    });
                if !mall_clear {
                    continue;
                }
                // Find exact adjacent road segment height & tangent for flush driveway connection!
                let mut best_st: Option<(f64, f64, f64, f64, f64, f64, f64)> = None;
                for rseg in &road_net.segments {
                    if rseg.is_bridge || rseg.kind == RoadKind::Highway || rseg.kind == RoadKind::Alley {
                        continue;
                    }
                    let rdx = rseg.x1 - rseg.x0;
                    let rdz = rseg.z1 - rseg.z0;
                    let rl2 = rdx * rdx + rdz * rdz;
                    if rl2 < 0.25 {
                        continue;
                    }
                    let u = (((lot_cx - rseg.x0) * rdx + (lot_cz - rseg.z0) * rdz) / rl2).clamp(0.0, 1.0);
                    let cx = rseg.x0 + rdx * u;
                    let cz = rseg.z0 + rdz * u;
                    let d = (lot_cx - cx).hypot(lot_cz - cz);
                    if d < 28.0 && best_st.map_or(true, |b| d < b.6) {
                        let rl = rl2.sqrt();
                        let st_tx = rdx / rl;
                        let st_tz = rdz / rl;
                        let st_sl = (rseg.h1 - rseg.h0) / rl;
                        let mut snx = st_tz;
                        let mut snz = -st_tx;
                        if (lot_cx - cx) * snx + (lot_cz - cz) * snz < 0.0 {
                            snx = -snx;
                            snz = -snz;
                        }
                        let sx = cx + snx * (rseg.half_w * rseg.kind.asphalt_frac());
                        let sz = cz + snz * (rseg.half_w * rseg.kind.asphalt_frac());
                        let sh = rseg.h0 + (rseg.h1 - rseg.h0) * u;
                        best_st = Some((sx, sz, sh, st_tx, st_tz, st_sl, d));
                    }
                }
                if let Some((sx, sz, sh, st_tx, st_tz, st_sl, _)) = best_st {
                    let md = crate::road_net::tangent_to_dir(cd, r_east, r_north, mall_cx, mall_cz);
                    let mh = terrain_height(md.x, md.y, md.z, 5.45);
                    // Mall faces `-out` (directly toward its front parking lot & arterial road!)
                    let fwd_x = -out_x;
                    let fwd_z = -out_z;
                    emit_shopping_mall_at(
                        cell_center,
                        cd,
                        r_east,
                        r_north,
                        mall_cx,
                        mall_cz,
                        mh,
                        fwd_x,
                        fwd_z,
                        &mut out.landmark_verts,
                        &mut out.landmark_indices,
                        &mut out.prop_lights,
                    );
                    let door_x = mall_cx + fwd_x * 11.2;
                    let door_z = mall_cz + fwd_z * 11.2;
                    road_net.add_parking_lot(
                        &terrain_cache,
                        cell_center,
                        cd,
                        lot_cx,
                        lot_cz,
                        13.0,
                        6.8,
                        fwd_x,
                        fwd_z,
                        sx,
                        sz,
                        sh,
                        st_tx,
                        st_tz,
                        st_sl,
                        8,
                        door_x,
                        door_z,
                        PoiKind::ShoppingMall,
                    );
                    cell_pois.push(WorldPoi {
                        x: door_x as f32,
                        z: door_z as f32,
                        h: (mh + 0.25) as f32,
                        kind: PoiKind::ShoppingMall,
                    });
                    // Solid OBB collision for the Shopping Mall structure
                    let cos_r = fwd_z;
                    let sin_r = fwd_x;
                    extra_oboxes.push(OrientedBoxCollider {
                        x: mall_cx as f32,
                        z: mall_cz as f32,
                        half_w: 17.3,
                        half_d: 9.3,
                        cos_r: cos_r as f32,
                        sin_r: sin_r as f32,
                        base_h: (mh - 3.0) as f32,
                        top_h: (mh + 13.5) as f32,
                    });
                    placed_footprints.push((mall_cx, mall_cz, 20.5));
                    placed_footprints.push((lot_cx, lot_cz, 13.5));
                    lm_footprints.push((mall_cx, mall_cz, 20.5));
                    lm_footprints.push((lot_cx, lot_cz, 13.5));
                    mall_placed = true;
                    let _ = seg_idx;
                }
            }
        }

        // ---------------------------------------------------------------------
        // PHASE 2.1: STATION FORECOURT POIs & 4-BAY KISS-AND-RIDE PARKING LOTS!
        // ---------------------------------------------------------------------
        for &(fx, fz) in &rail.station_points {
            let sd = crate::road_net::tangent_to_dir(cd, r_east, r_north, fx, fz);
            let sh_g = terrain_height(sd.x, sd.y, sd.z, 5.45);
            cell_pois.push(WorldPoi {
                x: fx as f32,
                z: fz as f32,
                h: (sh_g + 0.12) as f32,
                kind: PoiKind::Station,
            });
            // Place a neat 4-bay station drop-off parking lot beside the nearest street if space permits
            let mut best_st: Option<(f64, f64, f64, f64, f64, f64, f64, f64, f64)> = None;
            for rseg in &road_net.segments {
                if rseg.is_bridge || rseg.kind == RoadKind::Highway || rseg.kind == RoadKind::Alley {
                    continue;
                }
                let rdx = rseg.x1 - rseg.x0;
                let rdz = rseg.z1 - rseg.z0;
                let rl2 = rdx * rdx + rdz * rdz;
                if rl2 < 0.25 {
                    continue;
                }
                let u = (((fx - rseg.x0) * rdx + (fz - rseg.z0) * rdz) / rl2).clamp(0.0, 1.0);
                let cx = rseg.x0 + rdx * u;
                let cz = rseg.z0 + rdz * u;
                let d = (fx - cx).hypot(fz - cz);
                if d > rseg.half_w + 6.0 && d < 46.0 && best_st.map_or(true, |b| d < b.8) {
                    let rl = rl2.sqrt();
                    let st_tx = rdx / rl;
                    let st_tz = rdz / rl;
                    let st_sl = (rseg.h1 - rseg.h0) / rl;
                    let mut snx = st_tz;
                    let mut snz = -st_tx;
                    if (fx - cx) * snx + (fz - cz) * snz < 0.0 {
                        snx = -snx;
                        snz = -snz;
                    }
                    let sx = cx + snx * (rseg.half_w * rseg.kind.asphalt_frac());
                    let sz = cz + snz * (rseg.half_w * rseg.kind.asphalt_frac());
                    let sh = rseg.h0 + (rseg.h1 - rseg.h0) * u;
                    best_st = Some((sx, sz, sh, st_tx, st_tz, st_sl, snx, snz, d));
                }
            }
            if let Some((sx, sz, sh, st_tx, st_tz, st_sl, snx, snz, _)) = best_st {
                let lx = sx + snx * 7.2;
                let lz = sz + snz * 7.2;
                if road_net.is_clear_of_roads(lx, lz, 4.2, 0.2)
                    && rail.is_clear_of_rails(lx, lz, 6.5, 2.0)
                    && placed_footprints.iter().all(|&(ox, oz, orad)| (lx - ox).hypot(lz - oz) >= 7.0 + orad)
                {
                    road_net.add_parking_lot(
                        &terrain_cache,
                        cell_center,
                        cd,
                        lx,
                        lz,
                        6.4,
                        4.8,
                        -snx,
                        -snz,
                        sx,
                        sz,
                        sh,
                        st_tx,
                        st_tz,
                        st_sl,
                        4,
                        fx,
                        fz,
                        PoiKind::Station,
                    );
                    placed_footprints.push((lx, lz, 7.2));
                    lm_footprints.push((lx, lz, 7.2));
                }
            }
        }

        let max_rows: usize = match (mobile, cell_tier) {
            (true, SettlementTier::Metropolis) => 2,
            (true, _) => 1,
            (false, SettlementTier::Metropolis) => 5,
            (false, SettlementTier::Village) => 2,
            (false, _) => 3,
        };
        for row in 0..max_rows {
            for seg_idx in 0..road_net.lot_edges.len() {
                let seg = road_net.lot_edges[seg_idx];
                if out.building_count >= max_cell_bldgs {
                    break;
                }
                if seg.is_bridge || (seg.kind == RoadKind::Highway && !cyber) {
                    continue;
                }
                let seg_len = seg.len();
                if seg_len < 16.0 {
                    continue;
                }
                let dx = (seg.x1 - seg.x0) / seg_len;
                let dz = (seg.z1 - seg.z0) / seg_len;
                let road_ang = dz.atan2(dx);
                let nx = -dz;
                let nz = dx;

                for &side in &[-1.0f64, 1.0f64] {
                    let mut dist_along = match row {
                        0 => 7.0,
                        1 => 13.0,
                        _ => 18.0,
                    };
                    let mut lot_i = 0i32;
                    while dist_along < seg_len - 5.5 && out.building_count < max_cell_bldgs {
                        lot_i += 1;
                        let lot_seed = seed_base.wrapping_add(
                            (seg_idx as i32) * 1997 + lot_i * 313 + (row as i32) * 4099 + if side > 0.0 { 17 } else { 89 },
                        );
                        let r_type = hash3a(seg_idx as i32, lot_i, 1 + (row as i32) * 10, lot_seed);
                        let r_size = hash3a(seg_idx as i32, lot_i, 2 + (row as i32) * 10, lot_seed);
                        let r_park = hash3a(seg_idx as i32, lot_i, 3 + (row as i32) * 10, lot_seed);

                        let row_depth = match (row, cell_tier) {
                            (0, _) => 0.0,
                            _ if cyber => 25.0 * (row as f64) + 4.0 * r_park,
                            (1, SettlementTier::Metropolis) => 17.5 + 4.5 * r_park,
                            (2, SettlementTier::Metropolis) => 36.0 + 5.5 * r_park,
                            (_, SettlementTier::Metropolis) => 55.0 + 6.0 * r_park,
                            (1, _) => 23.0 + 7.0 * r_park,
                            _ => 48.0 + 8.0 * r_park,
                        };
                        let probe_off = seg.half_w + 14.0 + row_depth;
                        let px0 = seg.x0 + dx * dist_along + nx * side * probe_off;
                        let pz0 = seg.z0 + dz * dist_along + nz * side * probe_off;

                        // Fast O(1) bilinear terrain/urban/river/slope screening + 2D City Master Map lookup!
                        let gs = terrain_cache.sample(px0, pz0);
                        if gs.h < 24.0 || gs.h > 900.0 || gs.slope > 0.125 || gs.urban < 0.12 || gs.river > 0.08 || gs.canyon > 0.12 {
                            dist_along += 20.0;
                            continue;
                        }
                        let ring = if cyber { ring_at(px0, pz0) } else { 0.0 };
                        if ring > 1.0 && r_size < (ring - 1.0) * 2.6 {
                            dist_along += 24.0;
                            continue;
                        }
                        let map_px = city_map.sample(px0, pz0);
                        let in_greenbelt = map_px.zone == MapZone::GreenbeltPark;
                        let is_inner_res = map_px.zone == MapZone::InnerResidential;
                        let zone = if let Some(uz) = map_px.zone.to_urban_zone() {
                            uz
                        } else if in_greenbelt {
                            UrbanZone::Residential
                        } else {
                            dist_along += 20.0;
                            continue;
                        };
                        let pd = cd.scale(R_EARTH).add(r_east.scale(px0)).add(r_north.scale(pz0)).normalize();

                        // Greenbelt park belt separating Industrial Park from Residential + neighborhood pocket parks!
                        let make_park = in_greenbelt
                            || (zone == UrbanZone::Residential && r_park > if cyber { 0.96 } else { 0.90 })
                            || (zone == UrbanZone::CommercialCore && r_park > 0.95)
                            || (zone == UrbanZone::CommercialStrip && r_park > 0.96);
                        if make_park {
                            if road_net.is_clear_of_roads(px0, pz0, 4.5, 2.5) {
                                let pt_n = if in_greenbelt {
                                    if mobile { 3 } else { 5 }
                                } else if mobile {
                                    2
                                } else {
                                    3
                                };
                                for pi in 0..pt_n {
                                    let spread = if in_greenbelt { 20.0 } else { 14.0 };
                                    let t_ox = px0 + (hash3a(lot_i, pi, 11, lot_seed) - 0.5) * spread;
                                    let t_oz = pz0 + (hash3a(lot_i, pi, 19, lot_seed) - 0.5) * spread;
                                    if !road_net.is_clear_of_roads(t_ox, t_oz, 5.2, 4.2)
                                        || !rail.is_clear_of_rails(t_ox, t_oz, 4.8, 4.2)
                                        || placed_footprints.iter().any(|&(ox, oz, orad)| (t_ox - ox).hypot(t_oz - oz) < orad + 4.8)
                                    {
                                        continue;
                                    }
                                    let td = cd.scale(R_EARTH).add(r_east.scale(t_ox)).add(r_north.scale(t_oz)).normalize();
                                    if sphere_dir_to_tile_key(td, SCATTER_LEVEL) != key {
                                        continue;
                                    }
                                    let th = terrain_height(td.x, td.y, td.z, 5.45);
                                    if th < 22.0 || th > 900.0 {
                                        continue;
                                    }
                                    let sz_r = hash3a(lot_i, pi, 29, lot_seed);
                                    let t_rot = hash3a(lot_i, pi, 37, lot_seed) * std::f64::consts::TAU;
                                    let trunk_h = 11.5 + 9.0 * sz_r;
                                    let crown_w = trunk_h * 0.82;
                                    let trel = td.scale(R_EARTH + th - 0.30).sub(cell_center);
                                    out.trees.extend_from_slice(&[
                                        trel.x as f32, trel.y as f32, trel.z as f32,
                                        crown_w as f32, trunk_h as f32, t_rot as f32,
                                        sz_r as f32, if sz_r < 0.30 { 1.0 } else { 0.0 },
                                    ]);
                                    out.tree_count += 1;
                                    placed_footprints.push((t_ox, t_oz, 4.2));
                                    cyl_colliders.push(CylinderCollider {
                                        x: t_ox as f32,
                                        z: t_oz as f32,
                                        radius: (crown_w * 0.10).clamp(0.45, 1.05) as f32,
                                        base_h: (th - 1.5) as f32,
                                        top_h: (th + trunk_h) as f32,
                                    });
                                }
                            }
                            dist_along += if in_greenbelt { 28.0 } else { 22.0 };
                            continue;
                        }

                        let lat_deg = pd.y.clamp(-1.0, 1.0).asin().to_degrees();
                        let lon_deg = pd.z.atan2(pd.x).to_degrees();
                        let style = if cyber {
                            RegionStyle::CyberNeon
                        } else {
                            classify_region_style(lat_deg, lon_deg, gs.h, gs.moist)
                        };
                        // Tier-aware architecture sizing:
                        // - Metropolis: taller, denser Kowloon-style vertical towers!
                        // - Village: cozy 1–2 story family homes only (zero skyscrapers)!
                        let (arch, width, height) = if cyber {
                            let (a, w, h) = pick_cyber_building(zone, is_inner_res, cell_tier == SettlementTier::Metropolis, gs.urban, r_type, r_size);
                            (a, w, skyline_height(a, w, h, skyline_at(px0, pz0), r_size))
                        } else if cell_tier == SettlementTier::Village {
                            let v_arch = if r_type < 0.45 { 5 } else if r_type < 0.78 { 8 } else { 6 };
                            (v_arch, 11.0 + 4.5 * r_size, 7.8 + 4.2 * r_size)
                        } else if zone == UrbanZone::Residential && is_inner_res && r_type > 0.45 {
                            (7, 16.5 + 7.5 * r_size, 15.5 + 12.0 * r_size)
                        } else {
                            pick_voxel_building(zone, style, gs.urban, r_type, r_size)
                        };

                        // True circumscribed radius for square footprint (`0.707 * width` + small margin)
                        // (cyber lots use the half-width plus exact oriented-box tests below, so towers can touch the street wall)
                        let bldg_rad = width * if cyber { 0.50 } else { 0.74 };
                        let curb_gap = match (zone, cell_tier) {
                            _ if cyber => 1.6 + 1.8 * r_park,
                            (UrbanZone::CommercialCore | UrbanZone::CommercialStrip, _) => 2.4,
                            (UrbanZone::Residential, SettlementTier::Village) => 5.5,
                            (UrbanZone::Residential, _) => 3.0,
                            (UrbanZone::Industrial, _) => 3.2,
                        };
                        let setback = seg.half_w + bldg_rad + curb_gap + row_depth;
                        let bx = seg.x0 + dx * dist_along + nx * side * setback;
                        let bz = seg.z0 + dz * dist_along + nz * side * setback;

                        let lot_gap = match (zone, cell_tier) {
                            // Mostly 1-2 m gaps, with an occasional walkable alley mouth
                            _ if cyber => 1.0 + 1.2 * r_type + if r_park < 0.14 { 4.5 } else { 0.0 },
                            (_, SettlementTier::Village) => 7.5 + 8.0 * r_park,
                            (UrbanZone::CommercialCore, _) => 1.8 + 2.0 * r_park,
                            (UrbanZone::CommercialStrip, _) => 1.8 + 2.2 * r_park,
                            (UrbanZone::Residential, _) => 2.4 + 2.8 * r_park,
                            (UrbanZone::Industrial, _) => 3.0 + 3.4 * r_park,
                        };
                        dist_along += width + lot_gap;

                        // 0. STRICT CELL-BORDER OWNERSHIP & INSET CHECK:
                        // Guarantee NO building footprint (plus 16m cross-cell road buffer) EVER crosses into
                        // an adjacent L13 cell! Eliminates ALL cross-cell buildings blocking neighbor streets!
                        let border_pad = bldg_rad + 16.0;
                        let q_rot = -road_ang + if side > 0.0 { 0.0 } else { std::f64::consts::PI };
                        let mut lot = NeonLot { x: bx, z: bz, width, height, rot: q_rot, base_h: 0.0, arch: arch as u8 };
                        let inside_cell = [
                            (bx - border_pad, bz - border_pad),
                            (bx + border_pad, bz - border_pad),
                            (bx - border_pad, bz + border_pad),
                            (bx + border_pad, bz + border_pad),
                        ]
                        .iter()
                        .all(|&(cx, cz)| {
                            let cd_c = cd.scale(R_EARTH).add(r_east.scale(cx)).add(r_north.scale(cz)).normalize();
                            sphere_dir_to_tile_key(cd_c, SCATTER_LEVEL) == key
                        });
                        if !inside_cell {
                            continue;
                        }

                        // 1. STRICT ZERO-ROAD & ZERO-RAILWAY OVERLAP TEST against EVERY road, bridge,
                        //    junction, portal & railway track corridor!
                        if cyber {
                            if !cyber_lot_clear(&lot, &road_net, &rail, &placed_footprints, &neon_lots) {
                                continue;
                            }
                        } else if !road_net.is_clear_of_roads(bx, bz, bldg_rad, 3.2)
                            || !rail.is_clear_of_rails(bx, bz, bldg_rad, 5.2)
                        {
                            continue;
                        }
                        // 2. STRICT ZERO-BUILDING-OVERLAP TEST against previously placed buildings!
                        let bldg_pad = 1.6;
                        let mut overlaps_bldg = false;
                        for &(ox, oz, orad) in placed_footprints.iter().filter(|_| !cyber) {
                            let min_d = orad + bldg_rad + bldg_pad;
                            let ddx = bx - ox;
                            let ddz = bz - oz;
                            if ddx * ddx + ddz * ddz < min_d * min_d {
                                overlaps_bldg = true;
                                break;
                            }
                        }
                        if overlaps_bldg {
                            continue;
                        }

                        // 3. Exact 4-corner grounding & beach/slope exclusion so interior floors sit 100% ABOVE terrain!
                        let bd = cd.scale(R_EARTH).add(r_east.scale(bx)).add(r_north.scale(bz)).normalize();
                        let bh = terrain_height(bd.x, bd.y, bd.z, 5.45);
                        if bh < 22.5 {
                            continue;
                        }
                        let hw_ang = (width * 0.52) / R_EARTH;
                        let c0 = bd.add(r_east.scale(hw_ang)).add(r_north.scale(hw_ang)).normalize();
                        let c1 = bd.add(r_east.scale(-hw_ang)).add(r_north.scale(-hw_ang)).normalize();
                        let c2 = bd.add(r_east.scale(hw_ang)).add(r_north.scale(-hw_ang)).normalize();
                        let c3 = bd.add(r_east.scale(-hw_ang)).add(r_north.scale(hw_ang)).normalize();
                        let h0 = terrain_height(c0.x, c0.y, c0.z, 5.45);
                        let h1 = terrain_height(c1.x, c1.y, c1.z, 5.45);
                        let h2 = terrain_height(c2.x, c2.y, c2.z, 5.45);
                        let h3 = terrain_height(c3.x, c3.y, c3.z, 5.45);
                        let min_h = bh.min(h0).min(h1).min(h2).min(h3);
                        let max_h = bh.max(h0).max(h1).max(h2).max(h3);
                        if min_h < 22.0 || (max_h - min_h) > if cyber { 4.0 } else { 2.6 } {
                            continue;
                        }

                        // Anchor building base at `max_h + 0.06` (stone plinth drops `-4.8m` underground on downhill side!)
                        // and compute exact grounded entrance ramp to actual terrain at the front doorway!
                        let anchor_h = max_h + 0.06;
                        let bwp = bd.scale(R_EARTH + anchor_h);
                        let spec = EnterableSpec::from_dims(width, height, zone as u8, arch as u8);
                        let (entry_drop, ramp_len) = compute_entry_ramp(bwp, q_rot, spec.half_d, spec.floor_y);
                        let brel = bwp.sub(cell_center);
                        let packed_style_zone = (style as u8) as f32 + ((zone as u8) as f32) * 8.0;
                        out.voxel_buildings[arch].extend_from_slice(&[
                            brel.x as f32, brel.y as f32, brel.z as f32,
                            width as f32, height as f32, q_rot as f32,
                            r_size as f32, packed_style_zone,
                        ]);
                        out.building_count += 1;
                        placed_footprints.push((bx, bz, bldg_rad));
                        if cyber {
                            lot.base_h = anchor_h;
                            neon_lots.push(lot);
                        }
                        bldg_colliders.push(BuildingCollider {
                            x: bx as f32,
                            z: bz as f32,
                            width: width as f32,
                            rot: q_rot as f32,
                            base_h: anchor_h as f32,
                            top_h: (anchor_h + height) as f32,
                            zone: zone as u8,
                            arch: arch as u8,
                            entry_drop: entry_drop as f32,
                            ramp_len: ramp_len as f32,
                        });

                        // Connect EVERY set-back house, shop & 2nd/3rd-row building flush onto the nearest
                        // street sidewalk via a stone-paved Alley (`路地`) at exact parent street elevation!
                        if pending_alleys.len() < max_alleys {
                            let (sn_r, cs_r) = q_rot.sin_cos();
                            // Front entrance (+local_z) world offset: tuck stone alley 15cm under bottom ramp tread -> ZERO grass gap!
                            let door_off = spec.half_d + 1.15 + ramp_len - 0.15;
                            let door_x = bx - sn_r * door_off;
                            let door_z = bz - cs_r * door_off;
                            // `(sx, sz, street_h, st_tx, st_tz, st_slope, edge_d)`
                            let mut best_st: Option<(f64, f64, f64, f64, f64, f64, f64)> = None;
                            for rseg in &road_net.segments {
                                if rseg.is_bridge || rseg.kind == RoadKind::Highway || rseg.kind == RoadKind::Alley {
                                    continue;
                                }
                                let rdx = rseg.x1 - rseg.x0;
                                let rdz = rseg.z1 - rseg.z0;
                                let rl2 = rdx * rdx + rdz * rdz;
                                if rl2 < 0.25 {
                                    continue;
                                }
                                let u = (((door_x - rseg.x0) * rdx + (door_z - rseg.z0) * rdz) / rl2).clamp(0.0, 1.0);
                                let cx = rseg.x0 + rdx * u;
                                let cz = rseg.z0 + rdz * u;
                                let d = (door_x - cx).hypot(door_z - cz);
                                let edge_d = d - rseg.half_w;
                                if edge_d > 1.8 && edge_d < 66.0 && best_st.map_or(true, |b| edge_d < b.6) {
                                    let rl = rl2.sqrt();
                                    let st_tx = rdx / rl;
                                    let st_tz = rdz / rl;
                                    let st_slope = (rseg.h1 - rseg.h0) / rl;
                                    // True perpendicular normal pointing from street centerline toward the building!
                                    let mut nx = st_tz;
                                    let mut nz = -st_tx;
                                    if (door_x - cx) * nx + (door_z - cz) * nz < 0.0 {
                                        nx = -nx;
                                        nz = -nz;
                                    }
                                    // Tuck alley apron cleanly INTO the concrete sidewalk (`asphalt_frac + 0.14 .. 0.96`),
                                    // strictly outside the asphalt road lane and strictly inside the sidewalk outer edge!
                                    let sw_r = rseg.half_w * (rseg.kind.asphalt_frac() + 0.14);
                                    let sx = cx + nx * sw_r;
                                    let sz = cz + nz * sw_r;
                                    let street_h = rseg.h0 + (rseg.h1 - rseg.h0) * u;
                                    best_st = Some((sx, sz, street_h, st_tx, st_tz, st_slope, edge_d));
                                }
                            }
                            if let Some((sx, sz, street_h, st_tx, st_tz, st_slope, _)) = best_st {
                                pending_alleys.push((door_x, door_z, sx, sz, street_h, st_tx, st_tz, st_slope));
                            }
                            let poi_kind = match zone {
                                UrbanZone::CommercialCore | UrbanZone::CommercialStrip => PoiKind::Commercial,
                                UrbanZone::Industrial => PoiKind::Industrial,
                                UrbanZone::Residential => PoiKind::Home,
                            };
                            let door_d = crate::road_net::tangent_to_dir(cd, r_east, r_north, door_x, door_z);
                            let door_gh = terrain_height(door_d.x, door_d.y, door_d.z, 5.45);
                            cell_pois.push(WorldPoi {
                                x: door_x as f32,
                                z: door_z as f32,
                                h: (door_gh + 0.06) as f32,
                                kind: poi_kind,
                            });

                            // Add a dedicated 2-bay or 3-bay striped Parking Pad (`駐車場`) beside houses,
                            // apartments, shops & offices along street frontages!
                            if row == 0 && bldg_lots_placed < max_bldg_lots {
                                let is_big = matches!(
                                    zone,
                                    UrbanZone::CommercialCore | UrbanZone::CommercialStrip | UrbanZone::Industrial
                                );
                                let lot_hw = if is_big { 4.6 } else { 3.3 };
                                let lot_hd = 3.8;
                                let lot_cols = if is_big { 3 } else { 2 };
                                let side_off = bldg_rad + lot_hw + 1.4;
                                let lpx = bx + dx * side_off;
                                let lpz = bz + dz * side_off;
                                let l_gs = terrain_cache.sample(lpx, lpz);
                                if l_gs.h >= 18.0
                                    && l_gs.river < 0.05
                                    && l_gs.slope < 0.18
                                    && road_net.is_clear_of_roads(lpx, lpz, lot_hd - 0.5, 0.5)
                                    && rail.is_clear_of_rails(lpx, lpz, lot_hw + 1.5, 2.0)
                                    && placed_footprints.iter().all(|&(ox, oz, orad)| {
                                        (lpx - ox).hypot(lpz - oz) >= (lot_hw.max(lot_hd) + 0.6) + orad
                                    })
                                {
                                    // Connect parking pad directly onto the adjacent street segment!
                                    let mut best_p: Option<(f64, f64, f64, f64, f64, f64, f64, f64, f64)> = None;
                                    for rseg in &road_net.segments {
                                        if rseg.is_bridge || rseg.kind == RoadKind::Highway || rseg.kind == RoadKind::Alley {
                                            continue;
                                        }
                                        let rdx = rseg.x1 - rseg.x0;
                                        let rdz = rseg.z1 - rseg.z0;
                                        let rl2 = rdx * rdx + rdz * rdz;
                                        if rl2 < 0.25 {
                                            continue;
                                        }
                                        let u = (((lpx - rseg.x0) * rdx + (lpz - rseg.z0) * rdz) / rl2).clamp(0.0, 1.0);
                                        let cx = rseg.x0 + rdx * u;
                                        let cz = rseg.z0 + rdz * u;
                                        let d = (lpx - cx).hypot(lpz - cz);
                                        if d > rseg.half_w + lot_hd * 0.6
                                            && d < rseg.half_w + 22.0
                                            && best_p.map_or(true, |b| d < b.8)
                                        {
                                            let rl = rl2.sqrt();
                                            let st_tx = rdx / rl;
                                            let st_tz = rdz / rl;
                                            let st_sl = (rseg.h1 - rseg.h0) / rl;
                                            let mut snx = st_tz;
                                            let mut snz = -st_tx;
                                            if (lpx - cx) * snx + (lpz - cz) * snz < 0.0 {
                                                snx = -snx;
                                                snz = -snz;
                                            }
                                            let sx = cx + snx * (rseg.half_w * rseg.kind.asphalt_frac());
                                            let sz = cz + snz * (rseg.half_w * rseg.kind.asphalt_frac());
                                            let sh = rseg.h0 + (rseg.h1 - rseg.h0) * u;
                                            best_p = Some((sx, sz, sh, st_tx, st_tz, st_sl, snx, snz, d));
                                        }
                                    }
                                    if let Some((sx, sz, sh, st_tx, st_tz, st_sl, snx, snz, _)) = best_p {
                                        road_net.add_parking_lot(
                                            &terrain_cache,
                                            cell_center,
                                            cd,
                                            lpx,
                                            lpz,
                                            lot_hw,
                                            lot_hd,
                                            -snx,
                                            -snz,
                                            sx,
                                            sz,
                                            sh,
                                            st_tx,
                                            st_tz,
                                            st_sl,
                                            lot_cols,
                                            door_x,
                                            door_z,
                                            poi_kind,
                                        );
                                        placed_footprints.push((lpx, lpz, lot_hw.max(lot_hd) + 0.6));
                                        lm_footprints.push((lpx, lpz, lot_hw.max(lot_hd) + 0.6));
                                        bldg_lots_placed += 1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Megacity infill: pack the block interiors that street-aligned rows cannot reach with slender
        // tenements, leaving metre-wide gaps to explore between them.
        if cyber && !mobile {
            let step = 15.0;
            let n = (half_cell_m / step) as i32;
            // Fill outwards from the tallest tower so the budget goes to the core, not to a cell corner
            let core = neon_lots
                .lots
                .iter()
                .max_by(|a, b| a.height.total_cmp(&b.height))
                .map_or((0.0, 0.0), |l| (l.x / step, l.z / step));
            let mut slots: Vec<(i32, i32)> = (-n..=n).flat_map(|gz| (-n..=n).map(move |gx| (gx, gz))).collect();
            slots.sort_by(|a, b| {
                let d = |p: &(i32, i32)| (p.0 as f64 - core.0).powi(2) + (p.1 as f64 - core.1).powi(2);
                d(a).total_cmp(&d(b))
            });
            {
                for (gx, gz) in slots {
                    if out.building_count >= max_cell_bldgs {
                        break;
                    }
                    let rnd = |k: i32| hash3a(gx, gz, 700 + k, seed_base);
                    let x = gx as f64 * step + (rnd(0) - 0.5) * 7.0;
                    let z = gz as f64 * step + (rnd(1) - 0.5) * 7.0;
                    let ring = ring_at(x, z);
                    if ring > 1.0 {
                        continue;
                    }
                    let gs = terrain_cache.sample(x, z);
                    if gs.h < 24.0 || gs.h > 900.0 || gs.slope > 0.125 || gs.urban < 0.12 || gs.river > 0.08 || gs.canyon > 0.12 {
                        continue;
                    }
                    let map_px = city_map.sample(x, z);
                    let zone = match map_px.zone.to_urban_zone() {
                        Some(z) if z != UrbanZone::Industrial => z,
                        _ => continue,
                    };
                    // Align with the nearest tower so blocks keep a coherent (but not gridded) grain
                    let near = neon_lots
                        .near(x, z, 70.0)
                        .map(|(_, l)| ((l.x - x).powi(2) + (l.z - z).powi(2), l.rot))
                        .min_by(|a, b| a.0.total_cmp(&b.0));
                    let Some((d2, rot)) = near else { continue };
                    if d2 > 70.0 * 70.0 {
                        continue;
                    }
                    let (r_t, r_s) = (rnd(2), rnd(3));
                    let boost = if zone == UrbanZone::CommercialCore { 1.7 } else { 1.0 };
                    let (arch, width, height) = if r_t < 0.78 {
                        let w = 10.5 + 5.0 * r_s;
                        (13usize, w, skyline_height(13, w, (20.0 + 30.0 * r_s) * boost, skyline_at(x, z), r_s))
                    } else {
                        (3usize, 10.5 + 3.5 * r_s, 10.0 + 6.0 * r_s)
                    };
                    let turn = (rnd(4) * 4.0).floor() * std::f64::consts::FRAC_PI_2;
                    let mut lot = NeonLot { x, z, width, height, rot: rot + turn, base_h: 0.0, arch: arch as u8 };
                    let dir_of = |px: f64, pz: f64| crate::road_net::tangent_to_dir(cd, r_east, r_north, px, pz);
                    if !lot.corners(16.0).iter().all(|&(px, pz)| sphere_dir_to_tile_key(dir_of(px, pz), SCATTER_LEVEL) == key)
                        || !cyber_lot_clear(&lot, &road_net, &rail, &placed_footprints, &neon_lots)
                    {
                        continue;
                    }
                    let bd = dir_of(x, z);
                    let ground = |d: DVec3| terrain_height(d.x, d.y, d.z, 5.45);
                    let (mut lo, mut hi) = (ground(bd), ground(bd));
                    for (px, pz) in lot.corners(0.3) {
                        let h = ground(dir_of(px, pz));
                        lo = lo.min(h);
                        hi = hi.max(h);
                    }
                    if lo < 22.5 || hi - lo > 4.0 {
                        continue;
                    }
                    lot.base_h = hi + 0.06;
                    let bwp = bd.scale(R_EARTH + lot.base_h);
                    let spec = EnterableSpec::from_dims(width, height, zone as u8, arch as u8);
                    let (entry_drop, ramp_len) = compute_entry_ramp(bwp, lot.rot, spec.half_d, spec.floor_y);
                    let brel = bwp.sub(cell_center);
                    out.voxel_buildings[arch].extend_from_slice(&[
                        brel.x as f32, brel.y as f32, brel.z as f32,
                        width as f32, height as f32, lot.rot as f32,
                        r_s as f32, (RegionStyle::CyberNeon as u8) as f32 + ((zone as u8) as f32) * 8.0,
                    ]);
                    out.building_count += 1;
                    placed_footprints.push((x, z, width * 0.5));
                    bldg_colliders.push(BuildingCollider {
                        x: x as f32,
                        z: z as f32,
                        width: width as f32,
                        rot: lot.rot as f32,
                        base_h: lot.base_h as f32,
                        top_h: (lot.base_h + height) as f32,
                        zone: zone as u8,
                        arch: arch as u8,
                        entry_drop: entry_drop as f32,
                        ramp_len: ramp_len as f32,
                    });
                    neon_lots.push(lot);
                }
            }
        }
        if cyber {
            // Raised pedestrian decks above the pavements of the busiest streets
            for (i, e) in road_net.lot_edges.iter().enumerate() {
                let len = e.len();
                let (mx, mz) = ((e.x0 + e.x1) * 0.5, (e.z0 + e.z1) * 0.5);
                if e.is_bridge || len < 24.0 || matches!(e.kind, RoadKind::Highway | RoadKind::Alley) || ring_at(mx, mz) > 0.62 {
                    continue;
                }
                let under_skyway = road_net.segments.iter().filter(|s| s.is_bridge).any(|s| {
                    [0.0, 0.25, 0.5, 0.75, 1.0].iter().any(|t| {
                        s.dist_to_point(e.x0 + (e.x1 - e.x0) * t, e.z0 + (e.z1 - e.z0) * t) < s.half_w + e.half_w + 2.5
                    })
                });
                if under_skyway || hash3a(i as i32, 3, 17, seed_base) > 0.88 {
                    continue;
                }
                let h = |x: f64, z: f64| {
                    let d = crate::road_net::tangent_to_dir(cd, r_east, r_north, x, z);
                    terrain_height(d.x, d.y, d.z, 5.45)
                };
                neon_lots.walks.push(crate::neon_city::WalkDeck {
                    a: [e.x0, e.z0, h(e.x0, e.z0)],
                    b: [e.x1, e.z1, h(e.x1, e.z1)],
                    off: e.half_w - 0.5,
                    crossing: hash3a(i as i32, 4, 19, seed_base) < 0.4,
                });
            }
            out.neon_lots = neon_lots;
            out.neon_seed = seed_base;
        }

        // Emit validated paved residential Alleys (`路地`) — skipping any alley that would pierce a building or rail track!
        for (ax0, az0, ax1, az1, street_h, st_tx, st_tz, st_slope) in pending_alleys {
            let adx = ax1 - ax0;
            let adz = az1 - az0;
            let alen = adx.hypot(adz);
            if alen < 2.6 {
                continue;
            }
            let samples = ((alen / 5.0).ceil() as usize).clamp(2, 14);
            let mut blocked = false;
            for si in 1..samples {
                let t = (si as f64) / (samples as f64);
                let px = ax0 + adx * t;
                let pz = az0 + adz * t;
                if !rail.is_clear_of_rails(px, pz, 1.8, 2.5) {
                    blocked = true;
                    break;
                }
                if placed_footprints.iter().any(|&(ox, oz, orad)| (px - ox).hypot(pz - oz) < orad + 0.6) {
                    blocked = true;
                    break;
                }
            }
            if !blocked {
                road_net.add_building_alley(
                    &terrain_cache,
                    cell_center,
                    cd,
                    ax0,
                    az0,
                    ax1,
                    az1,
                    street_h,
                    st_tx,
                    st_tz,
                    st_slope,
                );
            }
        }
    }

    // =========================================================================
    // PHASE 3: DENSE MULTI-AGE FOREST GROVES (O(1) terrain_cache screening -> ~3.5x faster!)
    // =========================================================================
    if terrain_cache.has_forest {
    for gy in 0..grid_n {
        for gx in 0..grid_n {
            let jx = hash3a(gx as i32, gy as i32, key.level as i32, seed_base + 11);
            let jy = hash3a(gx as i32, gy as i32, key.level as i32, seed_base + 23);
            let u = u0 + (gx as f64 + 0.15 + 0.70 * jx) * cell_u;
            let v = v0 + (gy as f64 + 0.15 + 0.70 * jy) * cell_u;
            let d = cube_to_sphere_dir(key.face, u, v);
            let rel_g = d.scale(R_EARTH).sub(cell_center);
            let gx_m = rel_g.dot(r_east);
            let gz_m = rel_g.dot(r_north);
            // O(1) bilinear terrain/forest/urban screening (skips 100% of non-forest spots with ZERO noise calls!)
            let gsc = terrain_cache.sample(gx_m, gz_m);
            if gsc.h < 18.0 || gsc.h > 2900.0 || gsc.forest <= 0.16 || gsc.urban >= 0.14 {
                continue;
            }
            let h_pick = hash3a(gx as i32, gy as i32, key.level as i32, seed_base + 37);
            if h_pick >= (0.32 + gsc.forest * 0.68) {
                continue;
            }
            let t1 = if d.y.abs() < 0.9 { DVec3::Y.cross(d).normalize() } else { DVec3::X.cross(d).normalize() };
            let t2 = d.cross(t1).normalize();

            // Dense Multi-Age Forest Groves (3-6 clustered trees per forest grove -> real woodland canopy!)
            {
                let lat = d.y.abs();
                let grove_n: usize = if mobile {
                    if gsc.forest > 0.52 { 4 } else { 2 }
                } else if gsc.forest > 0.56 {
                    6
                } else if gsc.forest > 0.34 {
                    4
                } else {
                    3
                };
                for ti in 0..grove_n {
                    let t_seed = seed_base.wrapping_add((ti as i32) * 3571 + 19);
                    let ang = hash3a(gx as i32, gy as i32, ti as i32, t_seed + 7) * std::f64::consts::TAU;
                    let rad_m = if ti == 0 {
                        0.0
                    } else {
                        8.5 + 19.5 * hash3a(gx as i32, gy as i32, ti as i32, t_seed + 13).sqrt()
                    };
                    let td = if ti == 0 {
                        d
                    } else {
                        let off = t1.scale(ang.cos() * rad_m / R_EARTH).add(t2.scale(ang.sin() * rad_m / R_EARTH));
                        d.add(off).normalize()
                    };
                    // Sample at L16 terrain spacing (5.45m) so trees sit flush on slopes with ZERO floating!
                    let th = terrain_height(td.x, td.y, td.z, 5.45);
                    if th < 18.0 || th > 2800.0 {
                        continue;
                    }
                    // Keep inter-city expressways, sidewalks, railway tracks, landmarks & ALL placed buildings 100% clear of forest trees!
                    if has_roads || !lm_footprints.is_empty() || !rail.rail_segments.is_empty() || !bldg_colliders.is_empty() {
                        let trel_tmp = td.scale(R_EARTH).sub(cell_center);
                        let tx_r = trel_tmp.dot(r_east);
                        let tz_r = trel_tmp.dot(r_north);
                        if has_roads && !road_net.is_clear_of_roads(tx_r, tz_r, 5.0, 4.2) {
                            continue;
                        }
                        if !rail.is_clear_of_rails(tx_r, tz_r, 4.8, 4.5) {
                            continue;
                        }
                        if lm_footprints.iter().any(|&(lx, lz, lr)| (tx_r - lx).hypot(tz_r - lz) < lr + 5.2) {
                            continue;
                        }
                        if bldg_colliders.iter().any(|b| {
                            (tx_r - b.x as f64).hypot(tz_r - b.z as f64) < (b.width as f64) * 0.74 + 4.8
                        }) {
                            continue;
                        }
                    }
                    let sz_rnd = hash3a(gx as i32, gy as i32, ti as i32, t_seed + 53);
                    let sp_rnd = hash3a(gx as i32, gy as i32, ti as i32, t_seed + 79);
                    let t_rot = hash3a(gx as i32, gy as i32, ti as i32, t_seed + 97) * std::f64::consts::TAU;

                    // Natural species distribution by latitude & elevation (mixed conifer + broadleaf woodland!)
                    let conifer_prob = if lat > 0.56 || th > 720.0 {
                        0.76
                    } else if lat > 0.40 || th > 420.0 {
                        0.50
                    } else {
                        0.26
                    };
                    let is_conifer = sp_rnd < conifer_prob;

                    // Multi-age canopy stratification: tall dominant giants + medium trees + understory saplings
                    let age_scale = if ti == 0 {
                        0.84 + 0.42 * sz_rnd
                    } else if ti < 3 {
                        0.62 + 0.44 * sz_rnd
                    } else {
                        0.42 + 0.36 * sz_rnd
                    };
                    let trunk_h = (12.0 + 16.5 * age_scale) * if is_conifer { 1.12 } else { 0.90 };
                    let crown_w = if is_conifer {
                        trunk_h * (0.50 + 0.16 * sz_rnd)
                    } else {
                        trunk_h * (0.78 + 0.24 * sz_rnd)
                    };
                    let twp = td.scale(R_EARTH + th - 0.35);
                    let trel = twp.sub(cell_center);
                    out.trees.extend_from_slice(&[
                        trel.x as f32, trel.y as f32, trel.z as f32,
                        crown_w as f32, trunk_h as f32, t_rot as f32,
                        sz_rnd as f32, if is_conifer { 1.0 } else { 0.0 },
                    ]);
                    out.tree_count += 1;
                    let tx_c = trel.dot(r_east);
                    let tz_c = trel.dot(r_north);
                    cyl_colliders.push(CylinderCollider {
                        x: tx_c as f32,
                        z: tz_c as f32,
                        radius: (crown_w * 0.10).clamp(0.48, 1.15) as f32,
                        base_h: (th - 1.5) as f32,
                        top_h: (th + trunk_h) as f32,
                    });
                }
            }
        }
    }
    }

    if has_roads {
        let (pv, pi, pl, p_cols) = build_cell_street_props(
            &road_net,
            &terrain_cache,
            &city_hubs,
            cd,
            cell_center,
            seed_base,
            mobile,
        );
        out.prop_verts = pv;
        out.prop_indices = pi;
        out.prop_lights.extend(pl);
        cyl_colliders.extend(p_cols);
    }

    // Merge railway pier / catenary / crossing-mast cylinders, station boxes, Mall OBBs & track barriers!
    cyl_colliders.extend(rail.cylinders);
    let mut oboxes = rail.oriented_boxes;
    oboxes.extend(extra_oboxes);

    out.road_verts = road_net.verts;
    out.road_indices = road_net.indices;
    out.collider = CellRoadCollider {
        center: cell_center,
        east: road_net.east,
        north: road_net.north,
        up: road_net.up,
        segments: road_net.segments,
        junction_pads: road_net.junction_pads,
        buildings: bldg_colliders,
        cylinders: cyl_colliders,
        oriented_boxes: oboxes,
        rail_barriers: rail.rail_barriers,
        parking_bays: road_net.parking_bays,
        pois: cell_pois,
    };

    (cell_center, out)
}

/// Tree interleaved vertex stride: pos3 + norm3 + uv2 + part1 = 9 floats (36 bytes).
/// `part`: 0.0 = furrowed bark trunk/branches, 0.50..1.0 = alpha-cutout foliage card with crown AO!
pub const TREE_VERTEX_STRIDE: usize = 9;

/// Helper to emit a double-sided foliage card quad into a 9-float tree vertex buffer.
#[allow(clippy::too_many_arguments)]
fn push_foliage_card(
    v: &mut Vec<f32>,
    idx: &mut Vec<u16>,
    center: [f32; 3],
    right: [f32; 3],
    up_v: [f32; 3],
    normal: [f32; 3],
    hw: f32,
    hh: f32,
    ao_bot: f32,
    ao_top: f32,
) {
    let base = (v.len() / TREE_VERTEX_STRIDE) as u16;
    let corners = [
        (-1.0f32, -1.0f32, 0.0f32, 0.0f32, ao_bot),
        ( 1.0,    -1.0,    1.0,    0.0,    ao_bot),
        ( 1.0,     1.0,    1.0,    1.0,    ao_top),
        (-1.0,     1.0,    0.0,    1.0,    ao_top),
    ];
    for (sx, sy, u, vv, part) in corners {
        let px = center[0] + right[0] * (sx * hw) + up_v[0] * (sy * hh);
        let py = center[1] + right[1] * (sx * hw) + up_v[1] * (sy * hh);
        let pz = center[2] + right[2] * (sx * hw) + up_v[2] * (sy * hh);
        v.extend_from_slice(&[px, py, pz, normal[0], normal[1], normal[2], u, vv, part]);
    }
    idx.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
}

/// Helper to emit a tapered wooden trunk or limb segment between `p0` and `p1`.
#[allow(clippy::too_many_arguments)]
fn push_branch_seg(
    v: &mut Vec<f32>,
    idx: &mut Vec<u16>,
    p0: [f32; 3],
    p1: [f32; 3],
    r0: f32,
    r1: f32,
    segs: usize,
) {
    let dx = p1[0] - p0[0];
    let dy = p1[1] - p0[1];
    let dz = p1[2] - p0[2];
    let len = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-5);
    let ax = dx / len;
    let ay = dy / len;
    let az = dz / len;
    // Build orthonormal basis perpendicular to branch axis
    let (rx, ry, rz) = if ay.abs() < 0.92 {
        let cx = az;
        let cz = -ax;
        let cl = (cx * cx + cz * cz).sqrt().max(1e-5);
        (cx / cl, 0.0, cz / cl)
    } else {
        (1.0, 0.0, 0.0)
    };
    let ux = ay * rz - az * ry;
    let uy = az * rx - ax * rz;
    let uz = ax * ry - ay * rx;

    let base = (v.len() / TREE_VERTEX_STRIDE) as u16;
    for i in 0..segs {
        let a = (i as f32) * std::f32::consts::TAU / (segs as f32);
        let (sa, ca) = a.sin_cos();
        let nx = rx * ca + ux * sa;
        let ny = ry * ca + uy * sa;
        let nz = rz * ca + uz * sa;
        let u = (i as f32) / (segs as f32);
        v.extend_from_slice(&[p0[0] + nx * r0, p0[1] + ny * r0, p0[2] + nz * r0, nx, ny, nz, u, 0.0, 0.0]);
        v.extend_from_slice(&[p1[0] + nx * r1, p1[1] + ny * r1, p1[2] + nz * r1, nx, ny, nz, u, 1.0, 0.0]);
    }
    for i in 0..segs {
        let n = (i + 1) % segs;
        let a = base + (i * 2) as u16;
        let b = base + (i * 2 + 1) as u16;
        let c = base + (n * 2) as u16;
        let d = base + (n * 2 + 1) as u16;
        idx.extend_from_slice(&[a, c, b, b, c, d]);
    }
}

/// Species A: Procedural Multi-Bough Pine / Spruce Conifer (`9`-float vertex stride, ~84 tris!).
/// Tapered root-flared trunk + 5 tiers of drooping, crossed feathery pine-needle bough spray cards!
pub fn build_conifer_unit_mesh() -> (Vec<f32>, Vec<u16>) {
    let mut v: Vec<f32> = Vec::with_capacity(140 * TREE_VERTEX_STRIDE);
    let mut idx: Vec<u16> = Vec::with_capacity(280);

    // Tapered root-flared wooden trunk (5-sided, 2 segments -> 20 tris, slender natural conifer bole)
    push_branch_seg(&mut v, &mut idx, [0.0, -0.08, 0.0], [0.008, 0.34, -0.008], 0.078, 0.044, 5);
    push_branch_seg(&mut v, &mut idx, [0.008, 0.34, -0.008], [0.0, 0.90, 0.0], 0.044, 0.011, 5);

    // 5 organically staggered whorls of sweeping, horizontally-shingled drooping spruce/pine boughs!
    // (y_attach, bough_len, card_hw, card_hh, count, twist, ao)
    let whorls: [(f32, f32, f32, f32, usize, f32, f32); 5] = [
        (0.24, 0.40, 0.35, 0.145, 6, 0.12, 0.56),
        (0.41, 0.33, 0.30, 0.135, 6, 0.65, 0.66),
        (0.57, 0.25, 0.24, 0.125, 5, 1.24, 0.78),
        (0.72, 0.17, 0.18, 0.115, 5, 1.92, 0.88),
        (0.86, 0.09, 0.13, 0.110, 4, 2.55, 0.96),
    ];
    for (wi, &(y_att, blen, hw, hh, cnt, twist, ao)) in whorls.iter().enumerate() {
        for i in 0..cnt {
            let a = (i as f32) * std::f32::consts::TAU / (cnt as f32) + twist;
            let asym = 0.84 + 0.30 * (((i * 11 + wi * 7) as f32) * 1.43).sin().abs();
            let (sa, ca) = a.sin_cos();
            let dist = blen * asym;
            let droop = 0.085 * (1.0 - y_att * 0.65);
            let cx = ca * dist;
            let cy = y_att - droop * asym;
            let cz = sa * dist;

            // Shingled ~42-deg outward-sweeping bough plane so distinct layered pine tiers & air gaps read crisply!
            let rx = -sa;
            let rz = ca;
            let ux = ca * 0.68;
            let uy = 0.73;
            let uz = sa * 0.68;
            let nlen = (ca * ca * 0.62 + 0.56 + sa * sa * 0.62).sqrt();
            let nrm = [ca * 0.79 / nlen, 0.75 / nlen, sa * 0.79 / nlen];
            push_foliage_card(
                &mut v, &mut idx,
                [cx, cy, cz],
                [rx, 0.0, rz],
                [ux, uy, uz],
                nrm,
                hw * asym,
                hh * asym,
                (ao - 0.10).max(0.46),
                (ao + 0.08).min(1.0),
            );
        }
    }
    // Crossed leader spire cards at top (y=0.92..1.08)
    push_foliage_card(&mut v, &mut idx, [0.0, 0.97, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.85, 0.52], 0.09, 0.13, 0.88, 1.0);
    push_foliage_card(&mut v, &mut idx, [0.0, 0.97, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.52, 0.85, 0.0], 0.09, 0.13, 0.88, 1.0);

    (v, idx)
}

/// Species B: Procedural Branching Broadleaf Oak / Birch (`9`-float vertex stride, ~88 tris!).
/// Real slender root-flared wooden trunk + 4 Y-forked limbs + 22 billowing crossed leaf-cluster cards!
pub fn build_broadleaf_unit_mesh() -> (Vec<f32>, Vec<u16>) {
    let mut v: Vec<f32> = Vec::with_capacity(140 * TREE_VERTEX_STRIDE);
    let mut idx: Vec<u16> = Vec::with_capacity(290);

    // Slender root-flared main trunk -> fork at y=0.39 (5-sided -> 10 tris)
    push_branch_seg(&mut v, &mut idx, [0.0, -0.08, 0.0], [0.012, 0.39, -0.008], 0.068, 0.042, 5);
    // 4 primary Y-forked wooden limbs reaching gracefully into the crown (4-sided -> 32 tris)
    let limbs: [([f32; 3], f32, f32); 4] = [
        ([ 0.27, 0.72,  0.17], 0.033, 0.011),
        ([-0.26, 0.69,  0.19], 0.032, 0.011),
        ([-0.15, 0.75, -0.25], 0.030, 0.011),
        ([ 0.22, 0.66, -0.23], 0.029, 0.011),
    ];
    for &(tip, r0, r1) in &limbs {
        push_branch_seg(&mut v, &mut idx, [0.015, 0.36, -0.01], tip, r0, r1, 4);
    }

    // Billowing crossed leaf-cluster cards anchored around the 4 limb tips + central sunlit crown (22 cards = 44 tris!)
    // (cx, cy, cz, hw, hh, ao)
    let clusters: [([f32; 3], f32, f32, f32); 11] = [
        ([ 0.00, 0.86,  0.00], 0.32, 0.24, 0.96), // crown apex
        ([ 0.28, 0.74,  0.18], 0.30, 0.22, 0.84),
        ([-0.27, 0.71,  0.20], 0.30, 0.22, 0.82),
        ([-0.16, 0.76, -0.26], 0.29, 0.22, 0.86),
        ([ 0.23, 0.68, -0.24], 0.28, 0.21, 0.78),
        ([ 0.34, 0.56, -0.04], 0.26, 0.19, 0.68),
        ([-0.33, 0.54, -0.06], 0.26, 0.19, 0.66),
        ([ 0.04, 0.58,  0.34], 0.27, 0.20, 0.70),
        ([-0.04, 0.55, -0.33], 0.26, 0.19, 0.65),
        ([ 0.14, 0.83, -0.10], 0.25, 0.20, 0.92),
        ([-0.15, 0.82,  0.09], 0.25, 0.20, 0.90),
    ];
    for (ci, &(c, hw, hh, ao)) in clusters.iter().enumerate() {
        let len = (c[0] * c[0] + (c[1] - 0.52) * (c[1] - 0.52) + c[2] * c[2]).sqrt().max(1e-4);
        let nrm = [c[0] / len, ((c[1] - 0.52) / len + 0.38).min(1.0), c[2] / len];
        let nl = (nrm[0] * nrm[0] + nrm[1] * nrm[1] + nrm[2] * nrm[2]).sqrt().max(1e-4);
        let n = [nrm[0] / nl, nrm[1] / nl, nrm[2] / nl];

        // Pair of crossed organic leaf-cluster cards at ~75 deg so foliage looks full from EVERY view angle!
        let a0 = (ci as f32) * 0.91;
        let a1 = a0 + 1.32;
        let (s0, c0) = a0.sin_cos();
        let (s1, c1) = a1.sin_cos();
        push_foliage_card(&mut v, &mut idx, c, [c0, 0.12, s0], [-s0 * 0.18, 0.98, c0 * 0.18], n, hw, hh, (ao - 0.14).max(0.45), ao);
        push_foliage_card(&mut v, &mut idx, c, [c1, -0.10, s1], [s1 * 0.16, 0.98, -c1 * 0.16], n, hw * 0.92, hh * 0.95, (ao - 0.14).max(0.45), ao);
    }

    (v, idx)
}

/// Indices of the visible quad in `build_tree_impostor_mesh`; the shadow silhouette follows.
pub const IMPOSTOR_QUAD_INDICES: usize = 6;

/// Far trees: one quad that `tree_vs` turns towards the camera, then two crossed solid silhouettes (unit tree) that
/// only cast shadows.
pub fn build_tree_impostor_mesh() -> (Vec<f32>, Vec<u16>) {
    let mut v: Vec<f32> = Vec::with_capacity(18 * TREE_VERTEX_STRIDE);
    let mut idx: Vec<u16> = Vec::with_capacity(36);
    push_foliage_card(&mut v, &mut idx, [0.0, 0.5, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], 0.5, 0.5, 1.0, 1.0);
    let outline = [(0.0f32, -0.08f32), (0.40, 0.28), (0.34, 0.66), (0.07, 1.05), (-0.07, 1.05), (-0.34, 0.66), (-0.40, 0.28)];
    for turned in [false, true] {
        let base = (v.len() / TREE_VERTEX_STRIDE) as u16;
        for (r, y) in outline {
            let (x, z) = if turned { (0.0, r) } else { (r, 0.0) };
            v.extend_from_slice(&[x, y, z, 0.0, 1.0, 0.0, 0.5, 0.5, 1.0]);
        }
        for i in 1..outline.len() as u16 - 1 {
            idx.extend_from_slice(&[base, base + i, base + i + 1]);
        }
    }
    (v, idx)
}

/// Build unit 3D architectural building mesh (main tower + rooftop mechanical penthouse, y=-0.22..1.08, xz in [-0.5, 0.5]).
/// Strictly CCW outward-facing winding in right-handed (east, up, south) space!
/// `part`: 0.0 = facade walls (procedural lit windows!), 1.0 = roof slab, 2.0 = rooftop mechanical penthouse.
pub fn build_building_unit_mesh() -> (Vec<f32>, Vec<u16>) {
    let mut v: Vec<f32> = Vec::new();
    let mut idx: Vec<u16> = Vec::new();

    let mut add_quad = |p0: [f32; 3], p1: [f32; 3], p2: [f32; 3], p3: [f32; 3], n: [f32; 3], part: f32| {
        let base = (v.len() / 7) as u16;
        for p in [p0, p1, p2, p3] {
            v.extend_from_slice(&[p[0], p[1], p[2], n[0], n[1], n[2], part]);
        }
        idx.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    };

    let y0 = -0.22; // sink foundation cleanly into slopes so zero floating corners!
    let y1 = 1.0;
    let s = 0.5;
    // Main tower: 4 CCW outward-facing facade walls + roof
    add_quad([-s, y0,  s], [ s, y0,  s], [ s, y1,  s], [-s, y1,  s], [ 0.0, 0.0,  1.0], 0.0);
    add_quad([ s, y0, -s], [-s, y0, -s], [-s, y1, -s], [ s, y1, -s], [ 0.0, 0.0, -1.0], 0.0);
    add_quad([ s, y0,  s], [ s, y0, -s], [ s, y1, -s], [ s, y1,  s], [ 1.0, 0.0,  0.0], 0.0);
    add_quad([-s, y0, -s], [-s, y0,  s], [-s, y1,  s], [-s, y1, -s], [-1.0, 0.0,  0.0], 0.0);
    add_quad([-s, y1,  s], [ s, y1,  s], [ s, y1, -s], [-s, y1, -s], [ 0.0, 1.0,  0.0], 1.0);

    // Rooftop mechanical penthouse / architectural crown (inset 0.28, height +0.08)
    let ps = 0.26;
    let py1 = 1.08;
    add_quad([-ps, y1,  ps], [ ps, y1,  ps], [ ps, py1,  ps], [-ps, py1,  ps], [ 0.0, 0.0,  1.0], 2.0);
    add_quad([ ps, y1, -ps], [-ps, y1, -ps], [-ps, py1, -ps], [ ps, py1, -ps], [ 0.0, 0.0, -1.0], 2.0);
    add_quad([ ps, y1,  ps], [ ps, y1, -ps], [ ps, py1, -ps], [ ps, py1,  ps], [ 1.0, 0.0,  0.0], 2.0);
    add_quad([-ps, y1, -ps], [-ps, y1,  ps], [-ps, py1,  ps], [-ps, py1, -ps], [-1.0, 0.0,  0.0], 2.0);
    add_quad([-ps, py1,  ps], [ ps, py1,  ps], [ ps, py1, -ps], [-ps, py1, -ps], [ 0.0, 1.0,  0.0], 1.0);

    (v, idx)
}

/// Fast lightweight 2D surface topographic map sampler around `cam_abs` (for thin TS 2D NavMap overlay).
/// Supports seamless altitude-adaptive zoom from local city scale (`10 km`) up to continental scale (`1,800 km`)
/// using exact spherical great-circle projection and wide-area peak urban detection so cities remain clearly visible!
pub fn sample_surface_map_rgba(cam_abs: DVec3, radius_m: f64, grid: usize) -> (Vec<u8>, f32, f32, f32) {
    use crate::city_map::sample_planetary_city_density;
    use crate::road_net::discover_radar_cities;

    let up = cam_abs.normalize();
    let ref_a = if up.y.abs() < 0.96 { DVec3::Y } else { DVec3::X };
    let east = ref_a.cross(up).normalize();
    let north = up.cross(east).normalize();

    let mut rgba = vec![0u8; grid * grid * 4];
    let map_spacing = (radius_m * 2.0) / (grid.max(1) as f64);

    // Precompute `grid x grid` heights ONCE using exact spherical projection (accurate even at 1,800 km radius!)
    let mut heights = vec![0.0f64; grid * grid];
    let mut dirs = vec![DVec3::ZERO; grid * grid];
    for py in 0..grid {
        let ny = 1.0 - 2.0 * (py as f64 + 0.5) / (grid as f64);
        let dz_m = ny * radius_m;
        for px in 0..grid {
            let nx = 2.0 * (px as f64 + 0.5) / (grid as f64) - 1.0;
            let dx_m = nx * radius_m;
            let r_m = (dx_m * dx_m + dz_m * dz_m).sqrt();
            let d = if r_m < 1.0 {
                up
            } else {
                let theta = (r_m / R_EARTH).min(1.35);
                let (st, ct) = theta.sin_cos();
                let rad_dir = east.scale(dx_m / r_m).add(north.scale(dz_m / r_m));
                up.scale(ct).add(rad_dir.scale(st)).normalize()
            };
            let idx = py * grid + px;
            dirs[idx] = d;
            heights[idx] = terrain_height(d.x, d.y, d.z, map_spacing);
        }
    }

    for py in 0..grid {
        for px in 0..grid {
            let idx = py * grid + px;
            let d = dirs[idx];
            let h = heights[idx];

            let (r, g, b): (f32, f32, f32) = if h <= 0.0 {
                let t = ((-h) / 2000.0).clamp(0.0, 1.0) as f32;
                (0.06 * (1.0 - t) + 0.02 * t, 0.24 * (1.0 - t) + 0.09 * t, 0.44 * (1.0 - t) + 0.22 * t)
            } else {
                let m = terrain_moisture(d.x, d.y, d.z);
                let h_l = heights[py * grid + px.saturating_sub(1)];
                let h_r = heights[py * grid + (px + 1).min(grid - 1)];
                let h_u = heights[py.saturating_sub(1) * grid + px];
                let h_d = heights[(py + 1).min(grid - 1) * grid + px];
                let sl = ((h_r - h_l).abs().max((h_u - h_d).abs())) / (2.0 * map_spacing).max(1.0);
                // Smooth unified planetary city footprint (zero coarse-grid flicker!)
                let urb = sample_planetary_city_density(d, h, sl, m, map_spacing);

                let base: (f32, f32, f32) = if h > 2200.0 {
                    (0.86, 0.88, 0.92)
                } else if m > 0.04 && h < 1400.0 {
                    (0.14, 0.38, 0.16)
                } else {
                    let t = (h / 1800.0).clamp(0.0, 1.0) as f32;
                    (0.30 + 0.40 * t, 0.48 + 0.14 * t, 0.22 + 0.16 * t)
                };
                if urb > 0.10 {
                    let k = ((urb - 0.10) / 0.55).clamp(0.0, 1.0) as f32;
                    let w = (0.48 + 0.52 * k).clamp(0.0, 1.0);
                    let city_c = (0.94 + 0.06 * k, 0.66 + 0.20 * k, 0.18 + 0.12 * k);
                    (
                        base.0 * (1.0 - w) + city_c.0 * w,
                        base.1 * (1.0 - w) + city_c.1 * w,
                        base.2 * (1.0 - w) + city_c.2 * w,
                    )
                } else {
                    base
                }
            };

            let off = (py * grid + px) * 4;
            rgba[off] = (r.clamp(0.0, 1.0) * 255.0) as u8;
            rgba[off + 1] = (g.clamp(0.0, 1.0) * 255.0) as u8;
            rgba[off + 2] = (b.clamp(0.0, 1.0) * 255.0) as u8;
            rgba[off + 3] = 255;
        }
    }

    // Use deterministic world-fixed city hubs for exact nearest-city telemetry!
    let cities = discover_radar_cities(cam_abs, radius_m, 1);
    if let Some(c0) = cities.first() {
        (rgba, c0[0], c0[1], c0[2])
    } else {
        (rgba, 0.0, 0.0, -1.0)
    }
}
