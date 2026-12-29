//! Procedural Batched Scatter Generator (Forest-only 3D Trees & 3D Procedural Cities)
//! + 2D Surface Topographic / Nearest-City Map Sampler in pure Rust.

use crate::city_plan::{dir_to_tangent, LotKind, PARKING_HALF_DEPTH};
use crate::neon_city::{build_neon_megastructures, LotGrid, NeonLot};
use crate::hero_building::{compute_entry_ramp, EnterableSpec, PORCH_M};
use crate::landmarks::{build_cell_landmarks, emit_kowloon_yokocho_quarter, emit_shopping_mall_at};
use crate::math::DVec3;
use crate::noise::hash3a;
use crate::rail_net::{build_cell_rail_network, RailTrackPath};
use crate::road_net::{
    build_cell_road_network, BuildingCollider, CellRoadCollider, CylinderCollider, OrientedBoxCollider, RoadKind,
    SettlementTier,
};
use crate::settlement::{collect_nearby_city_hubs, density_from_afar, regional_prior, CityHubInfo};
use crate::street_props::build_cell_street_props;
use crate::road_bed::{RoadBed, FINE_M};
use crate::terrain::{terrain_height, terrain_moisture, R_EARTH};
use crate::tiles::{cube_to_sphere_dir, sphere_dir_to_tile_key, TileKey};
use crate::regional::crown_of;
use crate::voxel_city::NUM_VOXEL_ARCHETYPES;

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
    pub level_crossings: Vec<crate::rail_net::LevelCrossing>,
    /// Street furniture, garden and roof items (see `furniture`), sorted into blocks.
    pub items: Vec<f32>,
    pub item_blocks: Vec<crate::furniture::ItemBlock>,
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
        if self.neon_lots.lots.is_empty() && self.neon_lots.plain.is_empty() {
            return Default::default();
        }
        let c = &self.collider;
        let max_verts = if mobile { 45_000 } else if crate::room_shapes::is_plain() { 150_000 } else { 235_000 };
        let m = build_neon_megastructures(&self.neon_lots, c.up, cell_center, c.east, c.north, self.neon_seed, max_verts);
        self.prop_lights.extend(m.lights);
        crate::furniture::sort_blocks(m.items, &mut self.items, &mut self.item_blocks);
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
            level_crossings: Vec::new(),
            items: Vec::new(),
            item_blocks: Vec::new(),
            prop_lights: Vec::new(),
            collider: CellRoadCollider::default(),
            tree_count: 0,
            building_count: 0,
        }
    }
}

/// Height factor across a city: a main peak at the centre, three secondary high-rise districts where the ring
/// expressway passes, and low blocks at the limits. `angle` is measured from the industrial sector.
pub(crate) fn skyline_factor(ring: f64, angle: f64) -> f64 {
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
pub(crate) fn skyline_height(arch: usize, width: f64, height: f64, factor: f64, r: f64) -> f64 {
    if matches!(arch, 2 | 3) {
        return height * factor.min(1.2);
    }
    let slim = if matches!(arch, 7 | 13) && (r * 7.31).fract() < 0.125 { 1.8 } else { 1.0 };
    (height * factor * slim).min(width * 10.0)
}

/// The nearest drivable street as seen from a plot.
#[derive(Clone, Copy)]
struct Kerb {
    /// Point on the centreline, its height, and the unit normal towards the plot.
    x: f64,
    z: f64,
    h: f64,
    nx: f64,
    nz: f64,
    /// Street direction and grade.
    tx: f64,
    tz: f64,
    slope: f64,
    half_w: f64,
    asphalt: f64,
    dist: f64,
}

impl Kerb {
    fn near(roads: &crate::road_net::CellRoadNetwork, x: f64, z: f64, reach: f64) -> Option<Kerb> {
        let mut best: Option<Kerb> = None;
        for s in &roads.segments {
            let len = s.len();
            if s.is_bridge || matches!(s.kind, RoadKind::Highway | RoadKind::Alley) || len < 0.5 {
                continue;
            }
            let (cx, cz, dist, t) = s.closest_point_t(x, z);
            if dist - s.half_w > reach || best.is_some_and(|b| b.dist - b.half_w <= dist - s.half_w) {
                continue;
            }
            let (tx, tz) = ((s.x1 - s.x0) / len, (s.z1 - s.z0) / len);
            let side = if (x - cx) * tz - (z - cz) * tx < 0.0 { -1.0 } else { 1.0 };
            best = Some(Kerb {
                x: cx, z: cz, h: s.h0 + (s.h1 - s.h0) * t, nx: tz * side, nz: -tx * side, tx, tz,
                slope: (s.h1 - s.h0) / len, half_w: s.half_w, asphalt: s.kind.asphalt_frac(), dist,
            });
        }
        best
    }

    fn off(&self, r: f64) -> (f64, f64) {
        (self.x + self.nx * r, self.z + self.nz * r)
    }

    /// Edge of the carriageway.
    fn lane(&self) -> (f64, f64) {
        self.off(self.half_w * self.asphalt)
    }

    /// On the pavement.
    fn walk(&self) -> (f64, f64) {
        self.off(self.half_w * (self.asphalt + 0.14))
    }
}

/// Canonical CubeSphere level for world-locked tree & building scatter (~1.22 km cells).
/// Anchoring scatter to a single fixed level guarantees trees NEVER pop, jump, or vanish
/// as the terrain QuadTree refines across levels 12 -> 13 -> 14 -> 15 -> 16!
pub const SCATTER_LEVEL: u8 = 13;

/// Ground `m` metres from `d` along `v`.
fn terrain_height_at(d: DVec3, v: DVec3, m: f64) -> f64 {
    let q = d.add(v.scale(m / R_EARTH)).normalize();
    terrain_height(q.x, q.y, q.z, FINE_M)
}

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
    let (mut road_net, terrain_cache) = build_cell_road_network(key, cd, cell_center);
    let r_east = road_net.east;
    let r_north = road_net.north;
    let half_cell_m = std::f64::consts::FRAC_PI_2 * R_EARTH / (1u64 << key.level) as f64 * 0.56;
    road_net.bed = RoadBed::in_plane(cd, r_east, r_north, half_cell_m, FINE_M);

    // =========================================================================
    // PHASE 1.5: ICONIC URBAN LANDMARKS, COASTAL PORTS, SHIPS, SMOKESTACKS,
    //            TRAIN STATIONS, RAILWAY NETWORK & PORT/INDUSTRIAL ACCESS ROADS!
    //   Generated BEFORE Phase-2 buildings so footprints are 100% reserved!
    // =========================================================================
    let mut bldg_colliders: Vec<BuildingCollider> = Vec::new();
    let mut cyl_colliders: Vec<CylinderCollider> = Vec::with_capacity(128);
    let mut extra_oboxes: Vec<OrientedBoxCollider> = Vec::new();
    let city_hubs = collect_nearby_city_hubs(key);

    // Elevated expressways come first: landmarks, rails and towers then keep clear of them
    let mut sky = (Vec::new(), Vec::new());
    for plan in terrain_cache.plans.clone() {
        if !plan.skyway.is_empty() {
            crate::skyway::add_to_cell(&plan, key, &mut road_net, cell_center, &mut sky.0, &mut sky.1, &mut out.prop_lights, &mut cyl_colliders);
        }
    }

    let lm = build_cell_landmarks(
        key,
        &road_net,
        &terrain_cache,
        cd,
        cell_center,
        mobile,
    );
    out.landmark_verts = lm.verts;
    out.landmark_indices = lm.indices;
    let base_v = (out.landmark_verts.len() / crate::street_props::PROP_VERTEX_STRIDE) as u32;
    out.landmark_verts.extend_from_slice(&sky.0);
    out.landmark_indices.extend(sky.1.iter().map(|i| i + base_v));
    out.prop_lights.extend(lm.lights);
    // Register solid cylinder colliders for ALL 14 landmark types (ports, towers, factories, stadiums, etc.)!
    for &(lx, lz, lr) in &lm.footprints[..lm.towers] {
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

    extra_oboxes.extend(lm.blocks);
    let has_roads = !road_net.segments.is_empty();

    // Build Train Stations, Intra-City / Inter-City Railways, Grade-Separated Overpasses (`高架`),
    // Level Crossings (`踏切`) & Port Freight Rail Spurs!
    // (Trunk lines also cross cells without a single road)
    let mut rail = if has_roads || !city_hubs.is_empty() {
        let r = build_cell_rail_network(
            key,
            &road_net.segments,
            &city_hubs,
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
        out.level_crossings = r.crossing_points.clone();

        r
    } else {
        crate::rail_net::CellRailNetwork::default()
    };

    // =========================================================================
    // PHASE 2: BUILD THE TOWN PLAN'S LOTS THAT STAND IN THIS CELL
    // =========================================================================
    let dir_of = |x: f64, z: f64| crate::road_net::tangent_to_dir(cd, r_east, r_north, x, z);
    let bed = road_net.bed.clone();
    let ground = |d: DVec3| {
        let (x, z) = dir_to_tangent(cd, r_east, r_north, d);
        bed.grade(x, z, terrain_height(d.x, d.y, d.z, FINE_M), FINE_M).0
    };
    // Trees stand on the ground as it is drawn
    let drawn = |d: DVec3| {
        let (x, z) = dir_to_tangent(cd, r_east, r_north, d);
        bed.grade(x, z, crate::tiles::drawn_height(d), FINE_M).0
    };
    let in_cell = |d: DVec3| sphere_dir_to_tile_key(d, SCATTER_LEVEL) == key;
    let plans = terrain_cache.plans.clone();
    let mut neon_lots = LotGrid::default();
    let mut car_parks: Vec<NeonLot> = Vec::new();
    let mut placed_footprints = lm_footprints.clone();
    let mut sites: Vec<crate::furniture::Site> = Vec::new();
    let mut parks: Vec<crate::furniture::ParkSite> = Vec::new();
    let mut park_trees: Vec<(f64, f64)> = Vec::new();
    // `(door x, z, parent street)`
    let mut pending_alleys: Vec<(f64, f64, Kerb)> = Vec::new();
    let max_alleys: usize = if mobile { 48 } else { 140 };
    for plan in &plans {
        let neon = plan.hub.is_neon();
        let culture = plan.hub.culture();
        if neon || neon_lots.lots.is_empty() {
            neon_lots.culture = culture as u8;
        }
        for l in &plan.lots().list {
            let bd = plan.dir_at(l.x, l.z);
            if !in_cell(bd) || (mobile && l.row > (plan.hub.tier == SettlementTier::Metropolis) as u8) {
                continue;
            }
            let (bx, bz) = dir_to_tangent(cd, r_east, r_north, bd);
            // Into this cell's plane: the street side of the plot
            let (sn, cs) = l.rot.sin_cos();
            let (fwd_x, fwd_z) = (-sn, -cs);
            let (width, height, arch) = (l.width, l.height, l.arch as usize);
            match l.kind {
                LotKind::Building => {}
                LotKind::Rural(kind) => {
                    let (rx, rz) = (fwd_z, -fwd_x);
                    let h0 = if kind == crate::rural::Rural::Harbour { 0.0 } else { ground(bd) };
                    let up = bd;
                    let flat = |x: f64, z: f64| {
                        let v = r_east.scale(x).add(r_north.scale(z));
                        v.sub(up.scale(v.dot(up))).normalize()
                    };
                    let mut b = crate::landmarks::LmBuilder {
                        verts: &mut out.landmark_verts,
                        indices: &mut out.landmark_indices,
                        lights: &mut out.prop_lights,
                        origin: bd.scale(R_EARTH + h0).sub(cell_center),
                        right: flat(rx, rz),
                        up,
                        fwd: flat(fwd_x, fwd_z),
                    };
                    let at = |r: f64, f: f64| (bx + rx * r + fwd_x * f, bz + rz * r + fwd_z * f);
                    let level = |r: f64, f: f64| {
                        if f.is_infinite() {
                            return -h0;
                        }
                        let (x, z) = at(r, f);
                        ground(dir_of(x, z)) - h0
                    };
                    crate::rural::emit(&mut b, kind, (l.x * 3.0) as i32 ^ (l.z * 5.0) as i32, &level, mobile);
                    for &(r, f, hr, hf, h) in crate::rural::buildings(kind) {
                        let (x, z) = at(r, f);
                        let y = h0 + level(r, f);
                        extra_oboxes.push(OrientedBoxCollider {
                            x: x as f32, z: z as f32, half_w: hr as f32, half_d: hf as f32, cos_r: fwd_z as f32, sin_r: fwd_x as f32,
                            base_h: (y - 3.0) as f32, top_h: (y + h) as f32,
                        });
                    }
                    if kind == crate::rural::Rural::Orchard {
                        for i in 0..if mobile { 9 } else { 16 } {
                            let n = if mobile { 3 } else { 4 };
                            let q = 26.0 / (n - 1) as f64;
                            let (x, z) = at((i % n) as f64 * q - 13.0, (i / n) as f64 * q - 13.0);
                            let d = dir_of(x, z);
                            let th = ground(d);
                            let p = d.scale(R_EARTH + th - 0.2).sub(cell_center);
                            let v = hash3a(i, l.x as i32, l.z as i32, 71);
                            out.trees.extend_from_slice(&[
                                p.x as f32, p.y as f32, p.z as f32, (4.6 + v) as f32, (4.8 + v) as f32, (v * 6.28) as f32, v as f32, 0.0,
                            ]);
                            out.tree_count += 1;
                            cyl_colliders.push(CylinderCollider {
                                x: x as f32, z: z as f32, radius: 0.3, base_h: (th - 1.5) as f32, top_h: (th + 4.0) as f32,
                            });
                        }
                    }
                    let r = width * 0.62;
                    placed_footprints.push((bx, bz, r));
                    lm_footprints.push((bx, bz, r));
                    continue;
                }
                LotKind::Park => {
                    parks.push([bx, bz, fwd_x, fwd_z]);
                    road_net.add_lawn(cell_center, cd, bx, bz, (fwd_x, fwd_z), 8.4);
                    for pi in 0..if mobile { 2 } else { 4 } {
                        let rnd = |k: i32| hash3a((l.x * 7.0) as i32, (l.z * 7.0) as i32, pi * 16 + k, seed_base);
                        let (x, z) = (bx + (rnd(0) - 0.5) * 15.0, bz + (rnd(1) - 0.5) * 15.0);
                        let d = dir_of(x, z);
                        let th = ground(d);
                        if th < 22.0
                            || !road_net.is_clear_of_roads(x, z, 4.0, 3.0)
                            || !rail.is_clear_of_rails(x, z, 4.8, 4.2)
                            || placed_footprints.iter().any(|f| (x - f.0).hypot(z - f.1) < f.2 + 4.2)
                        {
                            continue;
                        }
                        let sz = rnd(2);
                        let trunk_h = 11.5 + 9.0 * sz;
                        let crown_w = trunk_h * 0.82;
                        let p = d.scale(R_EARTH + th - 0.30).sub(cell_center);
                        out.trees.extend_from_slice(&[
                            p.x as f32, p.y as f32, p.z as f32, crown_w as f32, trunk_h as f32,
                            (rnd(3) * std::f64::consts::TAU) as f32, sz as f32, if sz < 0.30 { 1.0 } else { 0.0 },
                        ]);
                        out.tree_count += 1;
                        placed_footprints.push((x, z, 4.2));
                        park_trees.push((x, z));
                        cyl_colliders.push(CylinderCollider {
                            x: x as f32, z: z as f32, radius: (crown_w * 0.10).clamp(0.45, 1.05) as f32,
                            base_h: (th - 1.5) as f32, top_h: (th + trunk_h) as f32,
                        });
                    }
                    continue;
                }
                LotKind::Parking(n) => {
                    car_parks.push(NeonLot { x: bx, z: bz, width, height: 0.0, rot: l.rot, base_h: 0.0, arch: 0, roofed: false, zone: 0, seed: 0.0, drop: 0.0 });
                    if let Some(k) = Kerb::near(&road_net, bx, bz, 40.0) {
                        let (sx, sz) = k.lane();
                        road_net.add_parking_lot(
                            cell_center, cd, bx, bz, width * 0.5, PARKING_HALF_DEPTH, fwd_x, fwd_z,
                            sx, sz, k.h, k.tx, k.tz, k.slope, n as usize,
                        );
                        placed_footprints.push((bx, bz, width * 0.5 + 0.6));
                        lm_footprints.push((bx, bz, width * 0.5 + 0.6));
                    }
                    continue;
                }
                LotKind::Yokocho => {
                    let Some(k) = Kerb::near(&road_net, bx, bz, 40.0) else { continue };
                    let (rx, rz) = (fwd_z, -fwd_x);
                    let floor = crate::alley::Floor::lay(|r, f| ground(dir_of(bx + rx * r + fwd_x * f, bz + rz * r + fwd_z * f)));
                    let yh = floor.h - 0.26;
                    road_net.lot_pads.extend(floor.pads(bx, bz, fwd_x, fwd_z));
                    emit_kowloon_yokocho_quarter(
                        cell_center, cd, r_east, r_north, bx, bz, yh, fwd_x, fwd_z, plan.hub.tier == SettlementTier::Metropolis, (culture as u8, plan.hub.is_neon()), &floor,
                        &mut out.landmark_verts, &mut out.landmark_indices, &mut out.prop_lights,
                    );
                    let mouth = crate::alley::HALF.1 + floor.steps[0].1 - 0.1;
                    let (back_x, back_z) = (bx + fwd_x * mouth, bz + fwd_z * mouth);
                    let (sx, sz) = k.walk();
                    road_net.add_building_alley(&terrain_cache, cell_center, cd, back_x, back_z, sx, sz, k.h, k.tx, k.tz, k.slope);
                    // The lane between the four blocks stays open
                    for (lx, lz) in [(-8.2f64, 6.4f64), (8.2, 6.4), (-8.2, -6.4), (8.2, -6.4)] {
                        extra_oboxes.push(OrientedBoxCollider {
                            x: (bx + rx * lx + fwd_x * lz) as f32,
                            z: (bz + rz * lx + fwd_z * lz) as f32,
                            half_w: 6.4, half_d: 4.8, cos_r: fwd_z as f32, sin_r: fwd_x as f32,
                            base_h: (yh - 3.0) as f32, top_h: (yh + 24.0) as f32,
                        });
                    }
                    placed_footprints.push((bx, bz, 17.0));
                    lm_footprints.push((bx, bz, 17.0));
                    continue;
                }
                LotKind::Mall => {
                    // The car park takes the front of the plot, the mall the back
                    let (px, pz) = (bx + fwd_x * 10.3, bz + fwd_z * 10.3);
                    let (mx, mz) = (bx - fwd_x * 6.7, bz - fwd_z * 6.7);
                    let Some(k) = Kerb::near(&road_net, px, pz, 40.0) else { continue };
                    let mh = ground(dir_of(mx, mz));
                    emit_shopping_mall_at(
                        cell_center, cd, r_east, r_north, mx, mz, mh, fwd_x, fwd_z, (culture as u8, plan.hub.is_neon()),
                        &mut out.landmark_verts, &mut out.landmark_indices, &mut out.prop_lights,
                    );
                    let (sx, sz) = k.lane();
                    road_net.add_parking_lot(
                        cell_center, cd, px, pz, 13.0, 6.8, fwd_x, fwd_z, sx, sz, k.h, k.tx, k.tz, k.slope, 8,
                    );
                    extra_oboxes.push(OrientedBoxCollider {
                        x: mx as f32, z: mz as f32, half_w: 17.3, half_d: 9.3, cos_r: fwd_z as f32, sin_r: fwd_x as f32,
                        base_h: (mh - 3.0) as f32, top_h: (mh + 13.5) as f32,
                    });
                    for f in [(mx, mz, 19.0), (px, pz, 13.5)] {
                        placed_footprints.push(f);
                        lm_footprints.push(f);
                    }
                    continue;
                }
            }
            // Stand on the highest corner; the plinth reaches down on the others
            let mut lot = NeonLot { x: bx, z: bz, width, height, rot: l.rot, base_h: 0.0, arch: l.arch, roofed: false, zone: l.zone as u8, seed: l.r_size as f32, drop: 0.0 };
            let (mut lo, mut hi) = (ground(bd), ground(bd));
            for (x, z) in lot.corners(0.3) {
                let h = ground(dir_of(x, z));
                lo = lo.min(h);
                hi = hi.max(h);
            }
            if lo < 21.0 || hi - lo > 4.6 {
                continue;
            }
            let anchor_h = hi + 0.06;
            {
                let f = width * 0.5 + 0.6;
                lot.drop = (anchor_h - ground(dir_of(bx + fwd_x * f, bz + fwd_z * f))).max(0.0);
            }
            let bwp = bd.scale(R_EARTH + anchor_h);
            let spec = EnterableSpec::from_dims(width, height, l.zone as u8, l.arch);
            let (entry_drop, ramp_len) = compute_entry_ramp(bwp, l.rot, spec.half_d, spec.floor_y);
            let brel = bwp.sub(cell_center);
            let look = (l.style as u8 as u32 + l.zone as u8 as u32 * 8 + culture as u8 as u32 * 32) as f32;
            out.voxel_buildings[arch].extend_from_slice(&[
                brel.x as f32, brel.y as f32, brel.z as f32, width as f32, height as f32, l.rot as f32,
                l.r_size as f32, look,
            ]);
            let crown = crown_of(culture, neon, l.zone, arch, width, height, l.r_size);
            if let Some(c) = crown {
                let top = bd.scale(R_EARTH + anchor_h + c.y).sub(cell_center);
                out.voxel_buildings[c.arch].extend_from_slice(&[
                    top.x as f32, top.y as f32, top.z as f32, c.width as f32, c.height as f32, l.rot as f32, l.r_size as f32, look,
                ]);
            }
            out.building_count += 1;
            placed_footprints.push((bx, bz, width * if neon { 0.5 } else { 0.70 }));
            lot.base_h = anchor_h;
            sites.push(crate::furniture::Site {
                lot,
                neon,
                hull: [spec.half_w, spec.half_d, spec.half_d + PORCH_M + ramp_len],
                deck: crate::regional::deck(arch).filter(|_| crown.is_none()).map(|(y, w)| (height * y, width * w * 0.5)),
            });
            if neon {
                lot.roofed = crown.is_some();
                neon_lots.push(lot);
            } else if (l.arch as usize) < crate::voxel_city::NUM_ENTERABLE_ARCHETYPES && !matches!(l.arch, 5 | 6 | 8) {
                neon_lots.plain.push(lot);
            }
            bldg_colliders.push(BuildingCollider {
                x: bx as f32, z: bz as f32, width: width as f32, rot: l.rot as f32, base_h: anchor_h as f32,
                top_h: (anchor_h + height) as f32, zone: l.zone as u8, arch: l.arch, entry_drop: entry_drop as f32, ramp_len: ramp_len as f32,
                seed: l.r_size as f32,
            });
            // Path from the doorstep to the pavement
            let door_off = spec.half_d + PORCH_M + ramp_len - 0.15;
            let (door_x, door_z) = (bx + fwd_x * door_off, bz + fwd_z * door_off);
            if l.row < 9 && pending_alleys.len() < max_alleys {
                if let Some(k) = Kerb::near(&road_net, door_x, door_z, 66.0).filter(|k| k.dist - k.half_w > 1.8) {
                    pending_alleys.push((door_x, door_z, k));
                }
            }
        }
    }

    let mut decked = vec![false; road_net.lot_edges.len()];
    if !neon_lots.lots.is_empty() {
        // Raised pedestrian decks above the pavements of the busiest streets
        for (i, e) in road_net.lot_edges.iter().enumerate() {
            let len = e.len();
            let (mx, mz) = ((e.x0 + e.x1) * 0.5, (e.z0 + e.z1) * 0.5);
            if e.is_bridge || len < 24.0 || matches!(e.kind, RoadKind::Highway | RoadKind::Alley) || terrain_cache.town(dir_of(mx, mz)).1 > 0.55 {
                continue;
            }
            let under_skyway = road_net.segments.iter().filter(|s| s.is_bridge).any(|s| {
                [0.0, 0.25, 0.5, 0.75, 1.0].iter().any(|t| {
                    s.dist_to_point(e.x0 + (e.x1 - e.x0) * t, e.z0 + (e.z1 - e.z0) * t) < s.half_w + e.half_w + 2.5
                })
            });
            if under_skyway || road_net.bulge(i) > 0.8 || hash3a(i as i32, 3, 17, seed_base) > 0.88 {
                continue;
            }
            decked[i] = true;
            neon_lots.walks.push(crate::neon_city::WalkDeck {
                a: [e.x0, e.z0, ground(dir_of(e.x0, e.z0))],
                b: [e.x1, e.z1, ground(dir_of(e.x1, e.z1))],
                off: e.half_w - 0.5,
                crossing: hash3a(i as i32, 4, 19, seed_base) < 0.4,
            });
        }
    }
    let mut posts = Vec::new();
    for w in &neon_lots.walks {
        w.columns(|x, z| road_net.is_clear_of_roads(x, z, 0.2, -0.16) && !neon_lots.near(x, z, 56.0).any(|(_, l)| l.hinders(x, z, 0.35)) && !car_parks.iter().any(|l| l.hinders(x, z, 0.35)), &mut posts);
    }
    cyl_colliders.extend(posts.iter().map(|p| CylinderCollider {
        x: p[0] as f32, z: p[1] as f32, radius: 0.25, base_h: (p[2] - 8.5) as f32, top_h: p[2] as f32,
    }));
    neon_lots.posts = posts;
    out.neon_lots = neon_lots;
    out.neon_seed = seed_base;

    for (x0, z0, k) in pending_alleys {
        let (x1, z1) = k.walk();
        let len = (x1 - x0).hypot(z1 - z0);
        if len < 2.6 {
            continue;
        }
        let n = ((len / 5.0).ceil() as usize).clamp(2, 14);
        let blocked = (1..n).any(|i| {
            let t = i as f64 / n as f64;
            let (x, z) = (x0 + (x1 - x0) * t, z0 + (z1 - z0) * t);
            !rail.is_clear_of_rails(x, z, 1.8, 2.5) || placed_footprints.iter().any(|f| (x - f.0).hypot(z - f.1) < f.2 + 0.6)
        });
        if !blocked {
            road_net.add_building_alley(&terrain_cache, cell_center, cd, x0, z0, x1, z1, k.h, k.tx, k.tz, k.slope);
        }
    }

    // =========================================================================
    // PHASE 3: DENSE MULTI-AGE FOREST GROVES (O(1) terrain_cache screening -> ~3.5x faster!)
    // =========================================================================
    if terrain_cache.has_forest {
    // The jungle of the great basins closes over its floor
    let thick = crate::basin::hold(cd) > 0.6;
    let grid_n = if thick { grid_n * 2 - 2 } else { grid_n };
    let cell_u = scale / grid_n as f64;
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
            if gsc.h < 18.0 || gsc.h > 2900.0 || gsc.forest <= 0.16 || terrain_cache.town(d).1 < 1.08 {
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
                    let th = ground(td);
                    if th < 18.0 || th > 2800.0 || crate::ruins::covered(td) || crate::rivers::water(td) > 0.22 && crate::rivers::share(td) > 0.5 || crate::rivers::gravel(td) > 0.25 {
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
                    let moist = crate::terrain::terrain_moisture(td.x, td.y, td.z);
                    // Needles where it is cold, and up to the last trees, which are small
                    let line = crate::biome::tree_line(td.y, th, moist);
                    let conifer_prob = (0.12 + 0.80 * crate::math::smoothstep(0.62, 0.30, crate::biome::warmth(td.y, th))).max(0.96 * line.min(1.0));
                    let is_conifer = sp_rnd < conifer_prob;
                    // Woods of other climates
                    let foreign = crate::trees::forest_tree(td, th, moist, ti == 0, [sp_rnd, sz_rnd, t_rot]);
                    let is_conifer = is_conifer && foreign.is_none();

                    // Multi-age canopy stratification: tall dominant giants + medium trees + understory saplings
                    let age_scale = if ti == 0 {
                        0.84 + 0.42 * sz_rnd
                    } else if ti < 3 {
                        0.62 + 0.44 * sz_rnd
                    } else {
                        0.42 + 0.36 * sz_rnd
                    };
                    let trunk_h = (1.0 - 0.60 * line) * (12.0 + 16.5 * age_scale) * if is_conifer { 1.12 } else { 0.90 };
                    let crown_w = if is_conifer {
                        trunk_h * (0.50 + 0.16 * sz_rnd)
                    } else {
                        trunk_h * (0.78 + 0.24 * sz_rnd)
                    };
                    let (kind, trunk_h, crown_w) = match foreign {
                        Some((k, height, width)) => (k, trunk_h * height, trunk_h * height * width * (0.88 + 0.24 * sz_rnd)),
                        None => (if is_conifer { 1.0 } else { 0.0 }, trunk_h, crown_w),
                    };
                    let twp = td.scale(R_EARTH + drawn(td) - 0.35);
                    let trel = twp.sub(cell_center);
                    // Those that make it thick are of the classes that leave first with distance (`treeReach`)
                    let sz_rnd = if thick && gx % 2 + gy % 2 > 0 { ((sz_rnd * 13.0).floor() + 1.0 - 0.13 + 0.02 + 0.46 * (sz_rnd * 13.0).fract()) / 17.31 } else { sz_rnd };
                    out.trees.extend_from_slice(&[
                        trel.x as f32, trel.y as f32, trel.z as f32,
                        crown_w as f32, trunk_h as f32, t_rot as f32,
                        sz_rnd as f32, kind,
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

    // Trees standing alone in open country, on beaches, around ponds and in the mud of warm coasts
    let lone_n = if mobile { 13 } else { 20 };
    for k in 0..lone_n * lone_n {
        let (gx, gy) = (k % lone_n, k / lone_n);
        let r = |n: i32| hash3a(gx as i32, gy as i32, n, seed_base + 5077);
        let at = |g: usize, j: f64| (g as f64 + 0.1 + 0.8 * j) * scale / lone_n as f64;
        let d = cube_to_sphere_dir(key.face, u0 + at(gx, r(0)), v0 + at(gy, r(1)));
        let rel = d.scale(R_EARTH).sub(cell_center);
        let (x, z) = (rel.dot(r_east), rel.dot(r_north));
        let near = terrain_cache.sample(x, z);
        if near.h < -12.0 || near.h > 2200.0 || near.forest > 0.16 || terrain_cache.town(d).1 < 1.08 {
            continue;
        }
        let h = ground(d);
        let east = terrain_height_at(d, r_east, 9.0);
        let slope = (east - h).abs().max((terrain_height_at(d, r_north, 9.0) - h).abs()) / 9.0;
        if h < -0.9 || slope > 0.5 || crate::ruins::covered(d) || crate::rivers::washed(d) {
            continue;
        }
        let site = crate::biome::site(d, h, slope);
        // Mangroves stand with their feet in the tide
        let biome = if h < 2.6 && site.moist > 0.03 && slope < 0.1 && crate::biome::warmth(d.y, 0.0) > 0.70 { crate::biome::Biome::Mangrove } else { site.biome() };
        if h < 0.6 && biome != crate::biome::Biome::Mangrove || site.river > 0.14 && biome != crate::biome::Biome::Marsh || site.canyon > 0.3 {
            continue;
        }
        let Some((kind, tall, crown)) = crate::trees::lone_tree(biome, d, h, site.moist, [r(2), r(3), r(4)]) else { continue };
        // In a marsh those on stilts stand in the shallows, the others on dry ground
        if site.river > if crate::trees::shape_index(kind) == crate::trees::Shape::Mangrove as usize { 0.6 } else { 0.25 } {
            continue;
        }
        if has_roads && !road_net.is_clear_of_roads(x, z, 5.0, 4.2)
            || !rail.is_clear_of_rails(x, z, 4.8, 4.5)
            || lm_footprints.iter().any(|&(lx, lz, lr)| (x - lx).hypot(z - lz) < lr + 5.2)
            || bldg_colliders.iter().any(|b| (x - b.x as f64).hypot(z - b.z as f64) < b.width as f64 * 0.74 + 4.8)
        {
            continue;
        }
        let p = d.scale(R_EARTH + drawn(d) - 0.3).sub(cell_center);
        out.trees.extend_from_slice(&[p.x as f32, p.y as f32, p.z as f32, crown as f32, tall as f32, (r(5) * std::f64::consts::TAU) as f32, r(6) as f32, kind]);
        out.tree_count += 1;
        cyl_colliders.push(CylinderCollider { x: x as f32, z: z as f32, radius: (crown * 0.07).clamp(0.3, 2.4) as f32, base_h: (h - 1.5) as f32, top_h: (h + tall) as f32 });
    }

    if has_roads {
        let (pv, pi, pl, p_cols) = build_cell_street_props(
            &road_net,
            &terrain_cache,
            cd,
            cell_center,
            seed_base,
            mobile,
        );
        out.prop_verts = pv;
        out.prop_indices = pi;
        out.prop_lights.extend(pl);
        // Car parks, stations and the like keep their ground; so do the signs just set up
        let mut solids = lm_footprints.clone();
        solids.extend(p_cols.iter().map(|c| (c.x as f64, c.z as f64, 0.5)));
        cyl_colliders.extend(p_cols);
        let zone_at = |x: f64, z: f64| {
            let d = dir_of(x, z);
            let zone = crate::street_props::prop_zone(&terrain_cache, d).filter(|_| in_cell(d))?;
            Some((zone as u8, terrain_cache.town(d).2.is_some_and(|p| p.hub.is_neon())))
        };
        // Natural heights come from a grid filled in as needed: most of the work would be asking for them
        let side = (half_cell_m * 2.4 / FINE_M) as usize + 2;
        let heights = vec![std::cell::Cell::new(f32::NAN); side * side];
        let soil = |x: f64, z: f64| {
            let (u, v) = (x / FINE_M + side as f64 * 0.5, z / FINE_M + side as f64 * 0.5);
            let (i, j) = ((u.max(0.0) as usize).min(side - 2), (v.max(0.0) as usize).min(side - 2));
            let node = |i: usize, j: usize| {
                let c = &heights[j * side + i];
                if c.get().is_nan() {
                    let d = dir_of((i as f64 - side as f64 * 0.5) * FINE_M, (j as f64 - side as f64 * 0.5) * FINE_M);
                    c.set(terrain_height(d.x, d.y, d.z, FINE_M) as f32);
                }
                c.get() as f64
            };
            let (a, b) = (u - i as f64, v - j as f64);
            let raw = (node(i, j) * (1.0 - a) + node(i + 1, j) * a) * (1.0 - b) + (node(i, j + 1) * (1.0 - a) + node(i + 1, j + 1) * a) * b;
            bed.grade(x, z, raw, FINE_M)
        };
        
        let f = crate::furniture::furnish(
            &road_net, cd, cell_center, seed_base, mobile, &soil, &zone_at, &sites, &parks, &solids, &park_trees, &|i| decked[i],
            &|x, z, r| rail.is_clear_of_rails(x, z, r, 1.0),
        );
        out.items = f.items;
        out.item_blocks = f.blocks;
        rail.items.append(&mut road_net.lot_items);
        crate::furniture::sort_blocks(std::mem::take(&mut rail.items), &mut out.items, &mut out.item_blocks);
        out.prop_lights.extend(f.lights);
        cyl_colliders.extend(f.colliders);
        for (i, &[x, z, h, tall]) in f.trees.iter().enumerate() {
            let d = dir_of(x, z);
            let p = d.scale(R_EARTH + h - 0.15).sub(cell_center);
            let v = hash3a(i as i32, 9, 91, seed_base);
            out.trees.extend_from_slice(&[p.x as f32, p.y as f32, p.z as f32, (tall * (0.62 + 0.12 * v)) as f32, tall as f32, (v * 6.28) as f32, (0.3 + 0.7 * v) as f32, 0.0]);
            out.tree_count += 1;
            cyl_colliders.push(CylinderCollider { x: x as f32, z: z as f32, radius: 0.3, base_h: (h - 1.5) as f32, top_h: (h + tall) as f32 });
        }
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
        lot_pads: road_net.lot_pads,
        buildings: bldg_colliders,
        cylinders: cyl_colliders,
        oriented_boxes: oboxes,
        rail_barriers: rail.rail_barriers,
        bed,
    };

    (cell_center, out)
}

/// Tree interleaved vertex stride: pos3 + norm3 + uv2 + part1 = 9 floats (36 bytes).
/// `part`: 0.0 = furrowed bark trunk/branches, 0.50..1.0 = alpha-cutout foliage card with crown AO!
pub const TREE_VERTEX_STRIDE: usize = 9;

/// Helper to emit a double-sided foliage card quad into a 9-float tree vertex buffer.
#[allow(clippy::too_many_arguments)]
pub(crate) fn push_foliage_card(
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
pub(crate) fn push_branch_seg(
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
/// The same for the Moon: grey hills lit from the north-west, with its cities in amber.
pub fn sample_moon_map_rgba(rel: DVec3, radius_m: f64, grid: usize) -> Vec<u8> {
    use crate::moon::{moon_height, R_MOON};
    let up = rel.normalize();
    let east = if up.y.abs() < 0.96 { DVec3::Y } else { DVec3::X }.cross(up).normalize();
    let north = up.cross(east).normalize();
    let spacing = radius_m * 2.0 / grid.max(1) as f64;
    let at = |i: usize| 2.0 * (i as f64 + 0.5) / grid as f64 - 1.0;
    let dirs: Vec<DVec3> = (0..grid * grid)
        .map(|i| {
            let (x, z) = (at(i % grid) * radius_m, -at(i / grid) * radius_m);
            let (s, c) = (x.hypot(z) / R_MOON).min(1.45).sin_cos();
            up.scale(c).add(east.scale(x).add(north.scale(z)).normalize().scale(s)).normalize()
        })
        .collect();
    let h: Vec<f64> = dirs.iter().map(|d| moon_height(d.x, d.y, d.z, spacing)).collect();
    let cities: Vec<_> = crate::moon_city::moon_sites().iter().filter(|s| s.dir.dist(up) * R_MOON < radius_m * 1.5 + s.r).collect();
    let mut out = Vec::with_capacity(grid * grid * 4);
    for (i, d) in dirs.iter().enumerate() {
        let (x, y) = (i % grid, i / grid);
        let v = |x: usize, y: usize| h[y.min(grid - 1) * grid + x.min(grid - 1)];
        let slope = (v(x + 1, y) - v(x.saturating_sub(1), y) - v(x, y.saturating_sub(1)) + v(x, y + 1)) / (2.0 * spacing);
        let k = (0.40 + 1.3 * slope + 0.00004 * h[i]).clamp(0.10, 0.92) as f32;
        let town = cities.iter().any(|s| s.dir.dist(*d) * R_MOON < s.r.max(spacing * 0.7));
        let c = if town { [0.98, 0.72, 0.26] } else { [k, k * 1.01, k * 1.06] };
        out.extend(c.iter().map(|v| (v.min(1.0) * 255.0) as u8));
        out.push(255);
    }
    out
}

pub fn sample_surface_map_rgba(cam_abs: DVec3, radius_m: f64, grid: usize, towns: &[CityHubInfo]) -> Vec<u8> {
    let prior = crate::math::smoothstep(38_000.0, 160_000.0, radius_m);

    let up = cam_abs.normalize();
    let ref_a = if up.y.abs() < 0.96 { DVec3::Y } else { DVec3::X };
    let east = ref_a.cross(up).normalize();
    let north = up.cross(east).normalize();
    // Up close the plans of the towns are drawn on top
    let outline = crate::math::smoothstep(150.0, 450.0, radius_m * 2.0 / grid.max(1) as f64);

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
                let urb = (density_from_afar(towns, d, map_spacing) * outline).max(prior * regional_prior(d, h, sl, m, map_spacing));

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

    rgba
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Steps, columns and the like keep off the pavements.
    #[test]
    fn pavements_are_free() {
        let (mut spots, mut hits, mut steps, mut blocked) = (0, 0, 0, 0);
        for (lat, lon) in [(44.365, -120.595), (30.7, -109.9), (35.7, 139.7), (48.8, 2.3)] {
            let c = crate::settlement::city_cell_near(lat, lon);
            for hub in crate::settlement::settlements_around(c, 3).into_iter().take(2) {
                let key = sphere_dir_to_tile_key(hub.dir, SCATTER_LEVEL);
                let cell = build_tile_scatter(key, false).1;
                let col = &cell.collider;
                for b in &col.buildings {
                    if b.arch as usize >= crate::voxel_city::NUM_ENTERABLE_ARCHETYPES {
                        continue;
                    }
                    let spec = EnterableSpec::from_dims(b.width as f64, (b.top_h - b.base_h) as f64, b.zone, b.arch);
                    let out = spec.half_d + PORCH_M + b.ramp_len as f64;
                    let (sn, cs) = (b.rot as f64).sin_cos();
                    let (x, z) = (b.x as f64 - sn * out, b.z as f64 - cs * out);
                    let over = col.segments.iter().filter(|s| !s.is_bridge && s.kind != RoadKind::Alley).any(|s| s.dist_to_point(x, z) < s.half_w - 0.3);
                    steps += 1;
                    if over {
                        blocked += 1;
                    }
                }
                for s in col.segments.iter().filter(|s| !s.is_bridge && matches!(s.kind, RoadKind::Local | RoadKind::Arterial)) {
                    let (dx, dz) = (s.x1 - s.x0, s.z1 - s.z0);
                    let l = dx.hypot(dz);
                    let off = crate::town_sheet::walk_offset(s.kind);
                    for side in [-1.0, 1.0] {
                        for t in [0.25, 0.75] {
                            let (x, z) = (s.x0 + dx * t - dz / l * off * side, s.z0 + dz * t + dx / l * off * side);
                            spots += 1;
                            for q in col.cylinders.iter().filter(|q| q.radius < 20.0) {
                                let h = s.h0 + (s.h1 - s.h0) * t;
                                if (q.base_h as f64) < h + 1.5 && (q.top_h as f64) > h + 0.5 && (q.x as f64 - x).hypot(q.z as f64 - z) < (q.radius as f64).min(0.45) + 0.2 {
                                    hits += 1;
                                    println!("{}: post r {} of {:.1} m, {:.2} m off a line {off:.2} m from the axis of a {:?} {:.0} m long", hub.name(), q.radius, q.top_h as f64 - h, (q.x as f64 - x).hypot(q.z as f64 - z), s.kind, l);
                                }
                            }
                        }
                    }
                }
            }
        }
        println!("PAVEMENTS {spots} spots, {steps} flights of steps, {blocked} of them on the pavement, {hits} obstacles");
        assert!(spots > 1000 && steps > 200);
        assert!(hits * 1000 < spots && blocked * 100 < steps);
    }
}
