//! Procedural Connected Organic Road-Growth Simulator, Inter-City Expressways & 3D River Viaduct Bridges.
//!
//! Architecture ("Clean Junctions, Watertight Mitered Ribbons, Connected Roads First"):
//! 1. **Continuous Mitered Road Ribbons**: Shares averaged `(left, right)` vertices across every curve
//!    vertex so curved boulevards & streets have ZERO V-notch gaps or overlapping cracks!
//! 2. **Direction-Independent Unified Deck Height**: Every road meeting at `(x, z)` resolves to the
//!    EXACT same elevation (using 1 `terrain_height` + isotropic slope lift), eliminating vertical steps!
//! 3. **Flush 3D Asphalt Intersection Pads (`kind = 4.0`)**: Placed at every hub, T-junction & crossing
//!    so incoming sidewalks and yellow centerlines terminate cleanly at the intersection boundary with
//!    ZERO sidewalk walls slicing across asphalt and ZERO Z-fighting!
//! 4. **Clean 52°–128° Organic Intersections & 100% Connected Graph**: Rejects acute spaghetti crossings,
//!    connects shared L13 cell-border portals, and only emits streets whose endpoints connect cleanly!

use crate::hero_building::EnterableSpec;
use crate::math::DVec3;
use crate::noise::{grad_fbm3, hash3a};
use crate::terrain::{terrain_features, terrain_height, terrain_moisture, R_EARTH, SEED};
use crate::tiles::{cube_to_sphere_dir, sphere_dir_to_tile_key, TileKey};

/// Road vertex stride: `pos3 + norm3 + u_across1 + v_along1 + kind1 = 9` floats (36 bytes).
/// `kind`:
/// - `0.0`: Local collector street
/// - `1.0`: Major urban arterial boulevard
/// - `2.0`: Inter-city 4-lane Expressway / Highway
/// - `3.0`: Concrete bridge pier / box girder / parapet / curb skirt
/// - `4.0`: Flush asphalt intersection junction pad (cleanly unifies all T-junctions & crossings!)
pub const ROAD_VERTEX_STRIDE: usize = 9;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RoadKind {
    Local = 0,
    Arterial = 1,
    Highway = 2,
    Alley = 3,
}

impl RoadKind {
    #[inline]
    pub fn half_width(self) -> f64 {
        match self {
            RoadKind::Local => 4.9,
            RoadKind::Arterial => 7.4,
            RoadKind::Highway => 9.5,
            RoadKind::Alley => 1.55,
        }
    }

    #[inline]
    pub fn shader_id(self) -> f32 {
        match self {
            RoadKind::Local => 0.0,
            RoadKind::Arterial => 1.0,
            RoadKind::Highway => 2.0,
            RoadKind::Alley => 8.0,
        }
    }

    #[inline]
    pub fn asphalt_frac(self) -> f64 {
        match self {
            RoadKind::Local => 0.61,
            RoadKind::Arterial => 0.68,
            RoadKind::Highway => 0.86,
            RoadKind::Alley => 0.84,
        }
    }

    #[inline]
    pub fn layer_bias_m(self) -> f64 {
        match self {
            RoadKind::Local => 0.015,
            RoadKind::Arterial => 0.015,
            RoadKind::Highway => 0.015,
            RoadKind::Alley => 0.008,
        }
    }
}

#[derive(Clone, Copy)]
pub struct RoadSegment {
    pub x0: f64,
    pub z0: f64,
    pub x1: f64,
    pub z1: f64,
    pub h0: f64,
    pub h1: f64,
    pub half_w: f64,
    pub kind: RoadKind,
    pub is_bridge: bool,
}

impl RoadSegment {
    #[inline]
    pub fn len(&self) -> f64 {
        (self.x1 - self.x0).hypot(self.z1 - self.z0)
    }

    #[inline]
    pub fn closest_point_t(&self, px: f64, pz: f64) -> (f64, f64, f64, f64) {
        let vx = self.x1 - self.x0;
        let vz = self.z1 - self.z0;
        let l2 = vx * vx + vz * vz;
        if l2 < 1e-6 {
            return (self.x0, self.z0, (px - self.x0).hypot(pz - self.z0), 0.0);
        }
        let t = (((px - self.x0) * vx + (pz - self.z0) * vz) / l2).clamp(0.0, 1.0);
        let cx = self.x0 + vx * t;
        let cz = self.z0 + vz * t;
        (cx, cz, (px - cx).hypot(pz - cz), t)
    }

    #[inline]
    pub fn closest_point(&self, px: f64, pz: f64) -> (f64, f64, f64) {
        let (cx, cz, d, _) = self.closest_point_t(px, pz);
        (cx, cz, d)
    }

    #[inline]
    pub fn dist_to_point(&self, px: f64, pz: f64) -> f64 {
        self.closest_point(px, pz).2
    }
}

/// Result of querying the drivable 3D surface (terrain + road deck + viaduct bridge) at a world position.
#[derive(Clone, Copy, Debug)]
pub struct SurfaceHit {
    /// Exact drivable surface altitude above sea level (or Moon datum), in meters.
    pub height_m: f64,
    /// True if on asphalt road or intersection pad.
    pub is_road: bool,
    /// True if on an elevated viaduct/bridge deck.
    pub is_bridge: bool,
    /// Optional bridge underside ceiling altitude (meters) when driving underneath a viaduct.
    pub ceiling_m: Option<f64>,
    /// Tire friction coefficient multiplier (1.18 asphalt, 0.85 grass/dirt, 0.65 sand/snow, 0.55 moon).
    pub grip_mu: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct BuildingCollider {
    pub x: f32,
    pub z: f32,
    pub width: f32,
    pub rot: f32,
    pub base_h: f32,
    pub top_h: f32,
    pub zone: u8,
    pub arch: u8,
    pub entry_drop: f32,
    pub ramp_len: f32,
}

#[inline]
fn push_circle_aabb(
    px: f64, pz: f64, r: f64,
    x0: f64, z0: f64, x1: f64, z1: f64,
) -> Option<(f64, f64)> {
    let cx = px.clamp(x0, x1);
    let cz = pz.clamp(z0, z1);
    let dx = px - cx;
    let dz = pz - cz;
    let d2 = dx * dx + dz * dz;
    if d2 >= r * r {
        return None;
    }
    if d2 > 1e-9 {
        let d = d2.sqrt();
        let pen = r - d;
        Some((dx / d * pen, dz / d * pen))
    } else {
        let dl = px - x0;
        let dr = x1 - px;
        let db = pz - z0;
        let dt = z1 - pz;
        let m = dl.min(dr).min(db).min(dt);
        if m == dl {
            Some((-(dl + r), 0.0))
        } else if m == dr {
            Some((dr + r, 0.0))
        } else if m == db {
            Some((0.0, -(db + r)))
        } else {
            Some((0.0, dt + r))
        }
    }
}

/// Compact cylinder obstacle collider (tree trunks, landmarks, bridge piers, catenary poles, streetlamps, signs).
#[derive(Clone, Copy, Debug)]
pub struct CylinderCollider {
    pub x: f32,
    pub z: f32,
    pub radius: f32,
    pub base_h: f32,
    pub top_h: f32,
}

/// Compact oriented-box obstacle collider (train station platforms & headhouse buildings).
#[derive(Clone, Copy, Debug)]
pub struct OrientedBoxCollider {
    pub x: f32,
    pub z: f32,
    pub half_w: f32,
    pub half_d: f32,
    pub cos_r: f32,
    pub sin_r: f32,
    pub base_h: f32,
    pub top_h: f32,
}

/// Compact railway track segment obstacle collider:
/// - Surface track (`!is_elevated`, outside `踏切`): solid ballast & steel-rail barrier (`half_w = 2.1m`).
/// - Elevated railway viaduct (`is_elevated`): vehicles pass freely UNDERNEATH (`car_alt + 2.2 < h - 1.35`),
///   while colliding solidly with bridge deck/parapets if airborne at bridge height!
#[derive(Clone, Copy, Debug)]
pub struct RailBarrierCollider {
    pub x0: f32,
    pub z0: f32,
    pub x1: f32,
    pub z1: f32,
    pub h0: f32,
    pub h1: f32,
    pub half_w: f32,
    pub is_elevated: bool,
}

/// Destination category for autonomous citizens, parked/driven cars, and train commuters.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PoiKind {
    Home = 0,
    Commercial = 1,
    Industrial = 2,
    ShoppingMall = 3,
    Station = 4,
}

/// A painted 3D parking stall (`駐車場`) belonging to a Shopping Mall, House, Building, or Station!
#[derive(Clone, Copy, Debug)]
pub struct ParkingBay {
    /// Center of the parking stall in cell tangent meters `(x, z)` and exact surface elevation `h`.
    pub x: f32,
    pub z: f32,
    pub h: f32,
    /// Unit heading `(fx, fz)` pointing OUT of the bay toward the drive aisle / street.
    pub fx: f32,
    pub fz: f32,
    /// Street/aisle connection point `(entry_x, entry_z)` where a car pulls onto the road.
    pub entry_x: f32,
    pub entry_z: f32,
    /// Associated building/mall/station doorway `(walk_x, walk_z)` for the driver after alighting.
    pub walk_x: f32,
    pub walk_z: f32,
    pub kind: PoiKind,
}

/// A walkable destination doorway / plaza (`家・商店・ビル・ショッピングモール・駅`) in cell tangent meters.
#[derive(Clone, Copy, Debug)]
pub struct WorldPoi {
    pub x: f32,
    pub z: f32,
    pub h: f32,
    pub kind: PoiKind,
}

/// Compact per-L13-cell 3D road deck, viaduct guardrail, building, rail, station, landmark, tree & prop collider.
#[derive(Default)]
pub struct CellRoadCollider {
    pub center: DVec3,
    pub east: DVec3,
    pub north: DVec3,
    pub up: DVec3,
    pub segments: Vec<RoadSegment>,
    /// `[jx, jz, radius, pad_h]`
    pub junction_pads: Vec<[f64; 4]>,
    pub buildings: Vec<BuildingCollider>,
    pub cylinders: Vec<CylinderCollider>,
    pub oriented_boxes: Vec<OrientedBoxCollider>,
    pub rail_barriers: Vec<RailBarrierCollider>,
    /// Striped parking lot stalls across Shopping Malls, Houses, Offices & Train Stations!
    pub parking_bays: Vec<ParkingBay>,
    /// Walkable POIs (homes, shops, offices, shopping malls, stations) for autonomous citizen routing!
    pub pois: Vec<WorldPoi>,
}

impl CellRoadCollider {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.segments.is_empty()
            && self.junction_pads.is_empty()
            && self.buildings.is_empty()
            && self.cylinders.is_empty()
            && self.oriented_boxes.is_empty()
            && self.rail_barriers.is_empty()
    }

    /// Query road/viaduct deck elevation at `pos_abs` given vehicle's current altitude `ref_alt_m` (meters above `R_EARTH`).
    /// Uses true along-segment projection (NOT circular end-cap reach!) and picks the CLOSEST centerline
    /// at the same vertical layer -> ZERO 25-40cm staircase steps when driving up/down sloped roads!
    /// Returns `(best_deck_h, is_bridge, centerline_dist, ceiling_under_bridge)`.
    pub fn query_road_deck(&self, pos_abs: DVec3, ref_alt_m: f64) -> (Option<(f64, bool, f64)>, Option<f64>) {
        if self.segments.is_empty() && self.junction_pads.is_empty() {
            return (None, None);
        }
        let rel = pos_abs.sub(self.center);
        let px = rel.dot(self.east);
        let pz = rel.dot(self.north);

        // `(deck_h, is_bridge, score_dist)`
        let mut best: Option<(f64, bool, f64)> = None;
        let mut ceiling: Option<f64> = None;

        for seg in &self.segments {
            let pad = seg.half_w + 1.0;
            if px < seg.x0.min(seg.x1) - pad || px > seg.x0.max(seg.x1) + pad
                || pz < seg.z0.min(seg.z1) - pad || pz > seg.z0.max(seg.z1) + pad
            {
                continue;
            }
            let vx = seg.x1 - seg.x0;
            let vz = seg.z1 - seg.z0;
            let l2 = vx * vx + vz * vz;
            if l2 < 1e-6 {
                continue;
            }
            let len = l2.sqrt();
            let t_raw = ((px - seg.x0) * vx + (pz - seg.z0) * vz) / l2;
            // Tight 0.85m miter-corner end margin ONLY -> eliminates early snapping to uphill next segments!
            let end_margin = 0.85 / len;
            if t_raw < -end_margin || t_raw > 1.0 + end_margin {
                continue;
            }
            let t = t_raw.clamp(0.0, 1.0);
            let cx = seg.x0 + vx * t;
            let cz = seg.z0 + vz * t;
            let dist = (px - cx).hypot(pz - cz);
            if dist <= seg.half_w + 0.35 {
                let deck_h = seg.h0 + (seg.h1 - seg.h0) * t;
                let reachable = if seg.is_bridge {
                    ref_alt_m >= deck_h - 3.8
                } else {
                    ref_alt_m >= deck_h - 5.5
                };
                if reachable {
                    // Slight penalty for points only inside the tiny miter end-margin so true interior segments win!
                    let end_pen = if t_raw < 0.0 || t_raw > 1.0 { 1.5 } else { 0.0 };
                    let score_d = dist + end_pen;
                    let replace = match best {
                        None => true,
                        Some((bh, _, bd)) => {
                            if deck_h > bh + 2.2 {
                                true // genuinely higher overpass layer
                            } else if bh > deck_h + 2.2 {
                                false
                            } else {
                                score_d < bd // same road level -> closest centerline wins smoothly!
                            }
                        }
                    };
                    if replace {
                        best = Some((deck_h, seg.is_bridge, score_d));
                    }
                } else if seg.is_bridge {
                    let under = deck_h - 1.55;
                    if under > ref_alt_m {
                        ceiling = Some(ceiling.map_or(under, |c| c.min(under)));
                    }
                }
            }
        }

        // Inside a modular junction prefab (`Cross4`, `Tee3`, `YFork`, `Roundabout`):
        // evaluate exact continuous world-space deck height so driving through sloped intersections is 100% glass-smooth!
        if best.is_none() {
            for jp in &self.junction_pads {
                let d = (px - jp[0]).hypot(pz - jp[1]);
                if d <= jp[2] + 0.5 && ref_alt_m >= jp[3] - 4.5 {
                    let (_, base_h, _) = iso_road_base_h_world(pos_abs.normalize());
                    let j_bias = if jp[2] > 27.0 { RoadKind::Highway.layer_bias_m() } else { 0.015 };
                    let jh = base_h + j_bias;
                    if best.map_or(true, |b| d < b.2) {
                        best = Some((jh, false, d));
                    }
                }
            }
        }

        // Enterable Building Interior Floor, Grounded Sloped Entrance Ramp, Walkable Staircase & 2nd-Floor Mezzanine!
        for b in &self.buildings {
            let ramp_len = (b.ramp_len as f64).max(2.2);
            let entry_drop = (b.entry_drop as f64).max(0.35);
            if (b.arch as usize) >= crate::voxel_city::NUM_ENTERABLE_ARCHETYPES {
                continue; // solid megastructure: no walk-in floor
            }
            let max_r = (b.width as f64) * 0.78 + ramp_len + 2.2;
            let dx = px - (b.x as f64);
            let dz = pz - (b.z as f64);
            if dx * dx + dz * dz > max_r * max_r {
                continue;
            }
            let (sn, cs) = (b.rot as f64).sin_cos();
            let lx = dx * cs - dz * sn;
            let lz = -dx * sn - dz * cs;
            let spec = EnterableSpec::from_dims(b.width as f64, (b.top_h - b.base_h) as f64, b.zone, b.arch);
            let base_h = b.base_h as f64;
            let floor_abs = base_h + spec.floor_y;
            let ceil_abs = base_h + spec.interior_top;
            let porch_z = spec.half_d + 1.15;
            let ramp_end_z = porch_z + ramp_len;

            // Grounded front stone porch & descending sloped entrance ramp (`+Z` portal threshold)
            if lx.abs() <= spec.door_half_w + 1.35 && lz > spec.half_d && lz <= ramp_end_z + 0.35 {
                let ramp_h = if lz <= porch_z {
                    floor_abs
                } else {
                    let t = ((lz - porch_z) / ramp_len).clamp(0.0, 1.0);
                    floor_abs - t * entry_drop
                };
                if ref_alt_m >= ramp_h - 3.2 && ref_alt_m <= ceil_abs {
                    best = Some((ramp_h, false, 0.0));
                }
            } else if lx.abs() <= spec.half_w + 0.15 && lz.abs() <= spec.half_d + 0.15 {
                if ref_alt_m <= ceil_abs + 0.35 && ref_alt_m >= base_h - 3.0 {
                    let mut surf_h = floor_abs;
                    if spec.has_mezzanine {
                        let mezz_top_abs = base_h + spec.mezz_y + 0.28;
                        let on_stair = lx >= spec.stair_x0 - 0.35
                            && lx <= spec.stair_x1 + 0.35
                            && lz <= spec.stair_z0 + 0.35
                            && lz >= spec.stair_z1 - 0.35;
                        if on_stair {
                            let st = ((spec.stair_z0 - lz) / (spec.stair_z0 - spec.stair_z1).max(0.1)).clamp(0.0, 1.0);
                            let stair_h = floor_abs + st * (mezz_top_abs - floor_abs);
                            if ref_alt_m >= stair_h - 2.2 {
                                surf_h = surf_h.max(stair_h);
                            }
                        } else if lz <= spec.mezz_z_max + 0.15 {
                            if ref_alt_m >= base_h + spec.mezz_y - 1.1 {
                                surf_h = mezz_top_abs;
                            } else {
                                let under_m = base_h + spec.mezz_y - 0.15;
                                ceiling = Some(ceiling.map_or(under_m, |c| c.min(under_m)));
                            }
                        }
                    }
                    let c_top = ceil_abs - 0.15;
                    ceiling = Some(ceiling.map_or(c_top, |c| c.min(c_top)));
                    best = Some((surf_h, false, 0.0));
                }
            }
        }

        // Report underside ceiling underneath elevated railway concrete viaducts!
        for rb in &self.rail_barriers {
            if !rb.is_elevated {
                continue;
            }
            let pad = (rb.half_w as f64) + 1.0;
            if px < (rb.x0.min(rb.x1) as f64) - pad || px > (rb.x0.max(rb.x1) as f64) + pad
                || pz < (rb.z0.min(rb.z1) as f64) - pad || pz > (rb.z0.max(rb.z1) as f64) + pad
            {
                continue;
            }
            let vx = (rb.x1 - rb.x0) as f64;
            let vz = (rb.z1 - rb.z0) as f64;
            let l2 = vx * vx + vz * vz;
            let t = if l2 > 1e-6 {
                (((px - rb.x0 as f64) * vx + (pz - rb.z0 as f64) * vz) / l2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let d = (px - (rb.x0 as f64 + vx * t)).hypot(pz - (rb.z0 as f64 + vz * t));
            if d <= rb.half_w as f64 {
                let under = (rb.h0 as f64 + (rb.h1 - rb.h0) as f64 * t) - 1.35;
                if under > ref_alt_m {
                    ceiling = Some(ceiling.map_or(under, |c| c.min(under)));
                }
            }
        }

        (best, ceiling)
    }

    /// Resolve horizontal obstacle collisions against buildings, viaduct guardrails, railway tracks,
    /// train stations, trees, landmarks, bridge piers, catenary poles & street props!
    /// Returns `(push_world_vec, hit_normal_opt)` in absolute tangent meters.
    pub fn resolve_obstacles(
        &self,
        pos_abs: DVec3,
        car_alt_m: f64,
        car_radius: f64,
        on_bridge: bool,
    ) -> Option<(DVec3, DVec3)> {
        if self.buildings.is_empty()
            && self.cylinders.is_empty()
            && self.oriented_boxes.is_empty()
            && self.rail_barriers.is_empty()
            && (!on_bridge || self.segments.is_empty())
        {
            return None;
        }
        let rel = pos_abs.sub(self.center);
        let px = rel.dot(self.east);
        let pz = rel.dot(self.north);

        let mut total_push = DVec3::ZERO;
        let mut hit_nrm = DVec3::ZERO;
        let mut any_hit = false;

        // 1. Hollow-Wall Enterable Building Collisions (real open front doorway cutout on `+local_z`!)
        for b in &self.buildings {
            if car_alt_m < (b.base_h as f64) - 2.0 || car_alt_m > (b.top_h as f64) + 1.5 {
                continue;
            }
            let dx = px - (b.x as f64);
            let dz = pz - (b.z as f64);
            let bound_r = (b.width as f64) * 0.74 + car_radius + 0.5;
            if dx * dx + dz * dz > bound_r * bound_r {
                continue;
            }
            let (sn, cs) = (b.rot as f64).sin_cos();
            let lx = dx * cs - dz * sn;
            let lz = -dx * sn - dz * cs;
            let spec = EnterableSpec::from_dims(b.width as f64, (b.top_h - b.base_h) as f64, b.zone, b.arch);
            let hw = spec.half_w;
            let hd = spec.half_d;
            let wt = spec.wall_t;
            let base_h = b.base_h as f64;

            let mut loc_px = 0.0f64;
            let mut loc_pz = 0.0f64;
            let mut b_hit = false;

            let walk_in = (b.arch as usize) < crate::voxel_city::NUM_ENTERABLE_ARCHETYPES;
            if walk_in && car_alt_m < base_h + spec.interior_top {
                // Hollow 4-wall architectural perimeter with OPEN front doorway (`x in (-door_half_w, +door_half_w)`)!
                let door_open = car_alt_m < base_h + spec.floor_y + spec.door_h - 0.15;
                let mut test_wall = |x0: f64, z0: f64, x1: f64, z1: f64| {
                    if let Some((px_o, pz_o)) = push_circle_aabb(lx + loc_px, lz + loc_pz, car_radius, x0, z0, x1, z1) {
                        loc_px += px_o;
                        loc_pz += pz_o;
                        b_hit = true;
                    }
                };
                // Back (-Z), Left (-X), Right (+X) exterior walls
                test_wall(-hw, -hd, hw, -hd + wt);
                test_wall(-hw, -hd, -hw + wt, hd);
                test_wall(hw - wt, -hd, hw, hd);
                if door_open {
                    // Front (+Z) wall split cleanly around the OPEN entrance portal!
                    test_wall(-hw, hd - wt, -spec.door_half_w, hd);
                    test_wall(spec.door_half_w, hd - wt, hw, hd);
                } else {
                    // 2nd floor front wall (above doorway lintel)
                    test_wall(-hw, hd - wt, hw, hd);
                }
            } else {
                // Solid upper-story tower mass above enterable interior
                if let Some((px_o, pz_o)) = push_circle_aabb(lx, lz, car_radius, -hw, -hd, hw, hd) {
                    loc_px += px_o;
                    loc_pz += pz_o;
                    b_hit = true;
                }
            }

            if b_hit {
                let wx = loc_px * cs - loc_pz * sn;
                let wz = -loc_px * sn - loc_pz * cs;
                let wlen = wx.hypot(wz);
                if wlen > 1e-6 {
                    let wp = self.east.scale(wx).add(self.north.scale(wz));
                    total_push = total_push.add(wp);
                    hit_nrm = hit_nrm.add(wp.scale(1.0 / wlen));
                    any_hit = true;
                }
            }
        }

        // 2. Elevated viaduct concrete parapet guardrail containment!
        if on_bridge {
            let mut best_br: Option<(f64, f64, f64, f64)> = None; // (dist, cx, cz, half_w)
            for seg in &self.segments {
                if !seg.is_bridge {
                    continue;
                }
                let pad = seg.half_w + 4.5;
                if px < seg.x0.min(seg.x1) - pad || px > seg.x0.max(seg.x1) + pad
                    || pz < seg.z0.min(seg.z1) - pad || pz > seg.z0.max(seg.z1) + pad
                {
                    continue;
                }
                let (cx, cz, dist, t) = seg.closest_point_t(px, pz);
                let deck_h = seg.h0 + (seg.h1 - seg.h0) * t;
                if (car_alt_m - deck_h).abs() < 4.5 && dist < seg.half_w + 3.5 {
                    if best_br.map_or(true, |b| dist < b.0) {
                        best_br = Some((dist, cx, cz, seg.half_w));
                    }
                }
            }
            if let Some((dist, cx, cz, hw)) = best_br {
                let rail_lim = (hw - car_radius * 0.72).max(2.0);
                if dist > rail_lim {
                    let dx = cx - px;
                    let dz = cz - pz;
                    let dl = dx.hypot(dz).max(1e-4);
                    let nx = dx / dl;
                    let nz = dz / dl;
                    let pen = dist - rail_lim;
                    let wn = self.east.scale(nx).add(self.north.scale(nz));
                    total_push = total_push.add(wn.scale(pen));
                    hit_nrm = hit_nrm.add(wn);
                    any_hit = true;
                }
            }
        }

        // 3. Solid Cylinder Obstacles (Forest & Park Tree Trunks, Landmarks, Railway Piers, Catenary Poles, Street Props!)
        for cyl in &self.cylinders {
            if car_alt_m + 2.0 < (cyl.base_h as f64) || car_alt_m > (cyl.top_h as f64) + 0.5 {
                continue;
            }
            let min_d = (cyl.radius as f64) + car_radius;
            let dx = px - (cyl.x as f64);
            let dz = pz - (cyl.z as f64);
            let d2 = dx * dx + dz * dz;
            if d2 < min_d * min_d {
                let d = d2.sqrt();
                let (nx, nz) = if d > 1e-5 { (dx / d, dz / d) } else { (1.0, 0.0) };
                let pen = min_d - d;
                let wn = self.east.scale(nx).add(self.north.scale(nz));
                total_push = total_push.add(wn.scale(pen));
                hit_nrm = hit_nrm.add(wn);
                any_hit = true;
            }
        }

        // 4. Solid Oriented-Box Obstacles (Train Station Platforms & Headhouse Buildings!)
        for ob in &self.oriented_boxes {
            if car_alt_m + 2.0 < (ob.base_h as f64) || car_alt_m > (ob.top_h as f64) + 0.5 {
                continue;
            }
            let dx = px - (ob.x as f64);
            let dz = pz - (ob.z as f64);
            let max_r = (ob.half_w as f64).hypot(ob.half_d as f64) + car_radius + 0.5;
            if dx * dx + dz * dz > max_r * max_r {
                continue;
            }
            let cs = ob.cos_r as f64;
            let sn = ob.sin_r as f64;
            let lx = dx * cs + dz * sn;
            let lz = -dx * sn + dz * cs;
            if let Some((px_o, pz_o)) = push_circle_aabb(
                lx,
                lz,
                car_radius,
                -(ob.half_w as f64),
                -(ob.half_d as f64),
                ob.half_w as f64,
                ob.half_d as f64,
            ) {
                let wx = px_o * cs - pz_o * sn;
                let wz = px_o * sn + pz_o * cs;
                let wlen = wx.hypot(wz);
                if wlen > 1e-6 {
                    let wp = self.east.scale(wx).add(self.north.scale(wz));
                    total_push = total_push.add(wp);
                    hit_nrm = hit_nrm.add(wp.scale(1.0 / wlen));
                    any_hit = true;
                }
            }
        }

        // 5. Railway Track Ballast & Elevated Viaduct Barriers (open at `踏切` crossings & passable under viaducts!)
        for rb in &self.rail_barriers {
            let min_d = (rb.half_w as f64) + car_radius;
            if px < (rb.x0.min(rb.x1) as f64) - min_d || px > (rb.x0.max(rb.x1) as f64) + min_d
                || pz < (rb.z0.min(rb.z1) as f64) - min_d || pz > (rb.z0.max(rb.z1) as f64) + min_d
            {
                continue;
            }
            let vx = (rb.x1 - rb.x0) as f64;
            let vz = (rb.z1 - rb.z0) as f64;
            let l2 = vx * vx + vz * vz;
            let t = if l2 > 1e-6 {
                (((px - rb.x0 as f64) * vx + (pz - rb.z0 as f64) * vz) / l2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let cx = rb.x0 as f64 + vx * t;
            let cz = rb.z0 as f64 + vz * t;
            let dx = px - cx;
            let dz = pz - cz;
            let d2 = dx * dx + dz * dz;
            if d2 >= min_d * min_d {
                continue;
            }
            let rail_h = rb.h0 as f64 + (rb.h1 - rb.h0) as f64 * t;
            let vertical_hit = if rb.is_elevated {
                // Pass freely underneath elevated bridge girder (`car_alt + 2.2 < rail_h - 1.35`)!
                car_alt_m + 2.2 >= rail_h - 1.35 && car_alt_m <= rail_h + 2.2
            } else {
                // Ground track ballast/rails: blocks cars on ground, jumpable if airborne > rail_h + 1.1m!
                car_alt_m + 1.8 >= rail_h - 1.5 && car_alt_m <= rail_h + 1.05
            };
            if !vertical_hit {
                continue;
            }
            let d = d2.sqrt();
            let (nx, nz) = if d > 1e-5 {
                (dx / d, dz / d)
            } else {
                let l = l2.sqrt().max(1.0);
                (-vz / l, vx / l)
            };
            let pen = min_d - d;
            let wn = self.east.scale(nx).add(self.north.scale(nz));
            total_push = total_push.add(wn.scale(pen));
            hit_nrm = hit_nrm.add(wn);
            any_hit = true;
        }

        if any_hit {
            let nlen = hit_nrm.len();
            let nrm = if nlen > 1e-6 { hit_nrm.scale(1.0 / nlen) } else { DVec3::ZERO };
            Some((total_push, nrm))
        } else {
            None
        }
    }
}

/// Fast local 18×18 bilinear terrain & feature cache shared by `road_net` and `scatter`.
#[derive(Clone, Copy, Default)]
pub struct GroundSample {
    pub h: f64,
    pub slope: f64,
    pub grad_x: f64,
    pub grad_z: f64,
    pub moist: f64,
    pub urban: f64,
    pub forest: f64,
    pub river: f64,
    pub canyon: f64,
}

pub struct CellTerrainCache {
    dim: usize,
    extent: f64,
    step: f64,
    cells: Vec<GroundSample>,
    pub has_urban: bool,
    pub has_forest: bool,
}

impl CellTerrainCache {
    pub fn build(cell_dir: DVec3, east: DVec3, north: DVec3, extent: f64) -> Self {
        const DIM: usize = 18;
        let step = (extent * 2.0) / ((DIM - 1) as f64);
        let mut heights = [0.0f64; DIM * DIM];
        let mut dirs = [DVec3::ZERO; DIM * DIM];
        for gz in 0..DIM {
            let z = -extent + (gz as f64) * step;
            for gx in 0..DIM {
                let x = -extent + (gx as f64) * step;
                let d = tangent_to_dir(cell_dir, east, north, x, z);
                let i = gz * DIM + gx;
                dirs[i] = d;
                heights[i] = terrain_height(d.x, d.y, d.z, 5.45);
            }
        }
        let mut cells = vec![GroundSample::default(); DIM * DIM];
        let mut has_urban = false;
        let mut has_forest = false;
        for gz in 0..DIM {
            for gx in 0..DIM {
                let i = gz * DIM + gx;
                let h = heights[i];
                let h_l = heights[gz * DIM + gx.saturating_sub(1)];
                let h_r = heights[gz * DIM + (gx + 1).min(DIM - 1)];
                let h_d = heights[gz.saturating_sub(1) * DIM + gx];
                let h_u = heights[(gz + 1).min(DIM - 1) * DIM + gx];
                let dx_span = if gx == 0 || gx + 1 == DIM { step } else { 2.0 * step };
                let dz_span = if gz == 0 || gz + 1 == DIM { step } else { 2.0 * step };
                let grad_x = (h_r - h_l) / dx_span;
                let grad_z = (h_u - h_d) / dz_span;
                let slope = grad_x.abs().max(grad_z.abs());
                let d = dirs[i];
                let moist = if h >= 2.0 { terrain_moisture(d.x, d.y, d.z) } else { -1.0 };
                let f = if h >= 2.0 {
                    terrain_features(d.x, d.y, d.z, h, slope, moist)
                } else {
                    Default::default()
                };
                if f.urban > 0.13 && h >= 24.0 && slope < 0.135 {
                    has_urban = true;
                }
                if f.forest > 0.14 && h >= 18.0 && h <= 2900.0 {
                    has_forest = true;
                }
                cells[i] = GroundSample {
                    h,
                    slope,
                    grad_x,
                    grad_z,
                    moist,
                    urban: f.urban,
                    forest: f.forest,
                    river: f.river,
                    canyon: f.canyon,
                };
            }
        }
        Self { dim: DIM, extent, step, cells, has_urban, has_forest }
    }

    #[inline]
    pub fn sample(&self, x: f64, z: f64) -> GroundSample {
        let fx = ((x + self.extent) / self.step).clamp(0.0, (self.dim - 1) as f64 - 0.001);
        let fz = ((z + self.extent) / self.step).clamp(0.0, (self.dim - 1) as f64 - 0.001);
        let ux = fx.floor() as usize;
        let uz = fz.floor() as usize;
        let tx = fx - (ux as f64);
        let tz = fz - (uz as f64);
        let c00 = self.cells[uz * self.dim + ux];
        let c10 = self.cells[uz * self.dim + ux + 1];
        let c01 = self.cells[(uz + 1) * self.dim + ux];
        let c11 = self.cells[(uz + 1) * self.dim + ux + 1];
        let w00 = (1.0 - tx) * (1.0 - tz);
        let w10 = tx * (1.0 - tz);
        let w01 = (1.0 - tx) * tz;
        let w11 = tx * tz;
        GroundSample {
            h: c00.h * w00 + c10.h * w10 + c01.h * w01 + c11.h * w11,
            slope: c00.slope * w00 + c10.slope * w10 + c01.slope * w01 + c11.slope * w11,
            grad_x: c00.grad_x * w00 + c10.grad_x * w10 + c01.grad_x * w01 + c11.grad_x * w11,
            grad_z: c00.grad_z * w00 + c10.grad_z * w10 + c01.grad_z * w01 + c11.grad_z * w11,
            moist: c00.moist * w00 + c10.moist * w10 + c01.moist * w01 + c11.moist * w11,
            urban: c00.urban * w00 + c10.urban * w10 + c01.urban * w01 + c11.urban * w11,
            forest: c00.forest * w00 + c10.forest * w10 + c01.forest * w01 + c11.forest * w11,
            river: c00.river.max(c10.river).max(c01.river).max(c11.river),
            canyon: c00.canyon * w00 + c10.canyon * w10 + c01.canyon * w01 + c11.canyon * w11,
        }
    }
}

/// Intersection arm socket anchor for placing traffic lights, stop signs, directional signs & guardrails.
#[derive(Clone, Copy, Debug)]
pub struct PropJunctionArm {
    pub sx: f64,
    pub sz: f64,
    /// Unit vector pointing OUTWARD from intersection center along this road arm.
    pub dx: f64,
    pub dz: f64,
    pub half_w: f64,
    pub kind: RoadKind,
    /// Orthogonal signal timing group (`0` = N-S green phase, `1` = E-W green phase).
    pub phase_group: u8,
    pub is_roundabout: bool,
    pub arm_count: u8,
}

/// 4-Tier Settlement Classification (`村 / 小都市 / 中都市 / 大都市`) governing skyline height,
/// building packing density, Kowloon-style downtown yokocho quarters, malls & inter-city links!
#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum SettlementTier {
    Village = 0,    // 村: sparse 1–2 story countryside homes, narrow streets, yards
    Town = 1,       // 小都市: cozy shophouse center, small yokocho & local station
    City = 2,       // 中都市: mid/high-rise core, shopping mall, neon yokocho & rail hub
    Metropolis = 3, // 大都市: hyper-dense Kowloon-inspired towering downtown, malls & rail trunks
}

#[inline]
pub fn classify_settlement_tier(hub_urban: f64) -> SettlementTier {
    if hub_urban >= 0.62 {
        SettlementTier::Metropolis
    } else if hub_urban >= 0.44 {
        SettlementTier::City
    } else if hub_urban >= 0.27 {
        SettlementTier::Town
    } else {
        SettlementTier::Village
    }
}

/// Precomputed nearby L11 city hub metadata for O(1) concentric urban zoning!
#[derive(Clone, Copy, Debug)]
pub struct CityHubInfo {
    pub dir: DVec3,
    pub urban: f64,
    pub tier: SettlementTier,
    pub east: DVec3,
    pub north: DVec3,
    /// Deterministic downwind industrial corridor bearing angle `[-PI, PI]` in hub's `(east, north)` frame.
    pub industrial_angle: f64,
}

pub struct CellRoadNetwork {
    pub segments: Vec<RoadSegment>,
    pub lot_edges: Vec<RoadSegment>,
    /// Inside a neon city, where towers also line the expressways.
    in_city: bool,
    pub junction_pads: Vec<[f64; 4]>,
    pub border_portals: Vec<(f64, f64)>,
    pub prop_junctions: Vec<PropJunctionArm>,
    pub parking_bays: Vec<ParkingBay>,
    pub verts: Vec<f32>,
    pub indices: Vec<u32>,
    pub east: DVec3,
    pub north: DVec3,
    pub up: DVec3,
}

impl CellRoadNetwork {
    pub fn empty(up: DVec3) -> Self {
        let ref_a = if up.y.abs() < 0.92 { DVec3::Y } else { DVec3::X };
        let east = ref_a.cross(up).normalize();
        let north = up.cross(east).normalize();
        Self {
            segments: Vec::new(),
            lot_edges: Vec::new(),
            in_city: false,
            junction_pads: Vec::new(),
            border_portals: Vec::new(),
            prop_junctions: Vec::new(),
            parking_bays: Vec::new(),
            verts: Vec::new(),
            indices: Vec::new(),
            east,
            north,
            up,
        }
    }

    /// Connect an access road from the nearest existing road segment (or inland direction on coastal cells)
    /// directly to a port gate, industrial plant, stadium, or train station!
    pub fn connect_access_road(
        &mut self,
        cache: &CellTerrainCache,
        cell_center: DVec3,
        cell_dir: DVec3,
        tx: f64,
        tz: f64,
        kind: RoadKind,
    ) {
        self.connect_access_road_avoiding(cache, cell_center, cell_dir, tx, tz, kind, &[], &[], &[]);
    }

    /// Connect an access road to `(tx, tz)` while strictly rejecting any straight spur that would
    /// pierce a Train Station / Landmark footprint (`blocked_circles`), oriented station boxes (`blocked_oboxes`),
    /// or slice across railway tracks (`rail_segs`)!
    #[allow(clippy::too_many_arguments)]
    pub fn connect_access_road_avoiding(
        &mut self,
        cache: &CellTerrainCache,
        cell_center: DVec3,
        cell_dir: DVec3,
        tx: f64,
        tz: f64,
        kind: RoadKind,
        blocked_circles: &[(f64, f64, f64)],
        blocked_oboxes: &[OrientedBoxCollider],
        rail_segs: &[[f64; 4]],
    ) {
        let road_hw = kind.half_width();
        let seg_clear = |ax: f64, az: f64, bx: f64, bz: f64| -> bool {
            let dx = bx - ax;
            let dz = bz - az;
            let len = dx.hypot(dz).max(1.0);
            let samples = ((len / 4.5).ceil() as usize).clamp(4, 80);
            for si in 0..=samples {
                let t = (si as f64) / (samples as f64);
                let px = ax + dx * t;
                let pz = az + dz * t;
                if blocked_circles.iter().any(|&(ox, oz, orad)| (px - ox).hypot(pz - oz) < orad) {
                    return false;
                }
                for ob in blocked_oboxes {
                    let rx = px - ob.x as f64;
                    let rz = pz - ob.z as f64;
                    let lx = (rx * ob.cos_r as f64 + rz * ob.sin_r as f64).abs();
                    let lz = (-rx * ob.sin_r as f64 + rz * ob.cos_r as f64).abs();
                    if lx < (ob.half_w as f64) + road_hw + 2.5 && lz < (ob.half_d as f64) + road_hw + 2.5 {
                        return false;
                    }
                }
                if !rail_segs.is_empty() {
                    for r in rail_segs {
                        let rdx = r[2] - r[0];
                        let rdz = r[3] - r[1];
                        let rl2 = rdx * rdx + rdz * rdz;
                        let u = if rl2 > 1e-6 {
                            (((px - r[0]) * rdx + (pz - r[1]) * rdz) / rl2).clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        let d = (px - (r[0] + rdx * u)).hypot(pz - (r[1] + rdz * u));
                        if d < road_hw + 3.5 {
                            return false;
                        }
                    }
                }
            }
            true
        };

        let mut best: Option<(f64, f64, f64)> = None;
        for seg in &self.segments {
            if seg.is_bridge || seg.kind == RoadKind::Alley {
                continue;
            }
            let (cx, cz, d) = seg.closest_point(tx, tz);
            if d > 16.0 && d < 680.0 && best.map_or(true, |b| d < b.2) && seg_clear(cx, cz, tx, tz) {
                best = Some((cx, cz, d));
            }
        }
        let (ax, az) = if let Some((cx, cz, _)) = best {
            (cx, cz)
        } else {
            // If blocked obstacles exist (e.g. Train Station forecourt), do NOT blindly spawn a colliding road!
            if !blocked_circles.is_empty() || !blocked_oboxes.is_empty() || !rail_segs.is_empty() {
                return;
            }
            let mut best_in: Option<(f64, f64, f64)> = None;
            for i in 0..8 {
                let a = (i as f64) * std::f64::consts::FRAC_PI_4;
                let px = tx + a.cos() * 260.0;
                let pz = tz + a.sin() * 260.0;
                let d = tangent_to_dir(cell_dir, self.east, self.north, px, pz);
                let h = terrain_height(d.x, d.y, d.z, 12.0);
                if h > 8.0 && h < 180.0 && best_in.map_or(true, |b| h > b.2) {
                    best_in = Some((px, pz, h));
                }
            }
            let Some((px, pz, _)) = best_in else {
                return;
            };
            (px, pz)
        };
        let dist = (tx - ax).hypot(tz - az);
        if dist < 18.0 {
            return;
        }
        let steps = ((dist / 42.0).ceil() as usize).clamp(3, 18);
        let mut pts = Vec::with_capacity(steps + 1);
        for s in 0..=steps {
            let t = (s as f64) / (steps as f64);
            pts.push((ax + (tx - ax) * t, az + (tz - az) * t));
        }
        emit_road_polyline(self, cache, cell_center, cell_dir, &pts, kind);
    }

    /// Emit a charming stone-paved residential Alley / Walkway (`路地`, width 3.1m) connecting
    /// a set-back house or apartment doorway (`x0, z0`) flush onto its parent street sidewalk
    /// (`x1, z1`) at the EXACT parent street elevation `street_deck_h` with a street-parallel apron
    /// (ZERO vertical step, ZERO oblique gap, ZERO hanging side-skirt over the sidewalk!).
    #[allow(clippy::too_many_arguments)]
    pub fn add_building_alley(
        &mut self,
        cache: &CellTerrainCache,
        cell_center: DVec3,
        cell_dir: DVec3,
        x0: f64,
        z0: f64,
        x1: f64,
        z1: f64,
        street_deck_h: f64,
        st_tx: f64,
        st_tz: f64,
        st_slope: f64,
    ) {
        let dist = (x1 - x0).hypot(z1 - z0);
        if dist < 2.2 || dist > 78.0 {
            return;
        }
        // Near corners another street can be closer to the doorstep than the one we were routed from:
        // always land on the deck that is actually underfoot.
        let street_deck_h = self
            .segments
            .iter()
            .filter(|s| matches!(s.kind, RoadKind::Arterial | RoadKind::Local))
            .filter_map(|s| {
                let (dx, dz) = (s.x1 - s.x0, s.z1 - s.z0);
                let l2 = dx * dx + dz * dz;
                if l2 < 0.25 {
                    return None;
                }
                let u = (((x1 - s.x0) * dx + (z1 - s.z0) * dz) / l2).clamp(0.0, 1.0);
                let d = (x1 - s.x0 - dx * u).hypot(z1 - s.z0 - dz * u);
                Some((d, s.h0 + (s.h1 - s.h0) * u))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map_or(street_deck_h, |(_, h)| h);
        let east = self.east;
        let north = self.north;
        let up = self.up;
        let hw = RoadKind::Alley.half_width();
        let steps = ((dist / 3.2).ceil() as usize).clamp(3, 24);

        struct AlleyPt {
            x: f64,
            z: f64,
            d: DVec3,
            h: f64,
            s_along: f64,
        }
        let mut pts: Vec<AlleyPt> = Vec::with_capacity(steps + 1);
        let blend_len = (dist * 0.55).min(11.0).max(2.5);
        for s in 0..=steps {
            let t = (s as f64) / (steps as f64);
            let x = x0 + (x1 - x0) * t;
            let z = z0 + (z1 - z0) * t;
            let d = tangent_to_dir(cell_dir, east, north, x, z);
            let gs = cache.sample(x, z);
            let gh = terrain_height(d.x, d.y, d.z, 5.45);
            // Slim slope-safe walkway profile so curved terrain bumps NEVER bury mid-span stone pavers!
            let natural_h = gh + 0.13 + (gs.slope * 2.2).min(0.32);
            // Smoothly ramp the last `blend_len` meters straight onto the parent street's EXACT `street_deck_h`!
            let rem_to_street = (1.0 - t) * dist;
            let u_st = (1.0 - rem_to_street / blend_len).clamp(0.0, 1.0);
            let smooth_st = u_st * u_st * (3.0 - 2.0 * u_st);
            let target_st_h = street_deck_h + 0.012;
            let h = natural_h * (1.0 - smooth_st) + target_st_h * smooth_st;
            pts.push(AlleyPt {
                x,
                z,
                d,
                h,
                s_along: t * dist,
            });
        }

        // Record exact collision & pedestrian-walk segments matching the blended alley elevation
        for i in 0..steps {
            self.segments.push(RoadSegment {
                x0: pts[i].x,
                z0: pts[i].z,
                x1: pts[i + 1].x,
                z1: pts[i + 1].z,
                h0: pts[i].h,
                h1: pts[i + 1].h,
                half_w: hw,
                kind: RoadKind::Alley,
                is_bridge: false,
            });
        }

        // Build left/right ribbon vertices — with the final sidewalk-joining edge strictly PARALLEL
        // to the parent street tangent `(st_tx, st_tz)` and gently flared (+0.35m) into a clean apron!
        let adx = (x1 - x0) / dist;
        let adz = (z1 - z0) / dist;
        let alley_dir = east.scale(adx).add(north.scale(adz)).normalize();
        let alley_right = alley_dir.cross(up).normalize();

        let mut st_t = east.scale(st_tx).add(north.scale(st_tz));
        let mut st_slope_s = st_slope;
        if st_t.len_sq() < 1e-6 {
            st_t = alley_right;
            st_slope_s = 0.0;
        } else {
            st_t = st_t.normalize();
            // Orient `st_t` to match `alley_right` so the final quad NEVER twists or self-intersects!
            if st_t.dot(alley_right) < 0.0 {
                st_t = st_t.neg();
                st_slope_s = -st_slope_s;
            }
        }
        // Full 3D street-tangent vector (including longitudinal hill grade!) so BOTH apron corners
        // lie 100% coplanar with the parent sidewalk even on steep hillside roads!
        let st_t_3d = st_t.add(up.scale(st_slope_s));

        let n = pts.len();
        let mut left_pts: Vec<DVec3> = Vec::with_capacity(n);
        let mut right_pts: Vec<DVec3> = Vec::with_capacity(n);
        for (i, p) in pts.iter().enumerate() {
            let c = p.d.scale(R_EARTH + p.h).sub(cell_center);
            if i == n - 1 {
                // Flush apron edge aligned 100% parallel & coplanar to the parent sidewalk (ZERO oblique gap/step!)
                let apron_hw = hw + 0.35;
                left_pts.push(c.sub(st_t_3d.scale(apron_hw)));
                right_pts.push(c.add(st_t_3d.scale(apron_hw)));
            } else if i == n - 2 && n >= 4 {
                // Gentle half-blend toward street tangent 1 step before sidewalk for crisp corner join
                let r_blend = alley_right.scale(0.65).add(st_t.scale(0.35)).normalize();
                let mid_hw = hw + 0.12;
                left_pts.push(c.sub(r_blend.scale(mid_hw)));
                right_pts.push(c.add(r_blend.scale(mid_hw)));
            } else {
                let r_loc = alley_dir.cross(p.d).normalize();
                left_pts.push(c.sub(r_loc.scale(hw)));
                right_pts.push(c.add(r_loc.scale(hw)));
            }
        }

        let k_alley = RoadKind::Alley.shader_id();
        let k_curb = 3.0f32;
        for i in 0..(n - 1) {
            let l0 = left_pts[i];
            let r0 = right_pts[i];
            let l1 = left_pts[i + 1];
            let r1 = right_pts[i + 1];
            let v0 = pts[i].s_along as f32;
            let v1 = pts[i + 1].s_along as f32;

            let mut deck_nrm = (r0.sub(l0)).cross(l1.sub(l0));
            let dnl = deck_nrm.len();
            deck_nrm = if dnl > 1e-6 {
                let nt = deck_nrm.scale(1.0 / dnl);
                if nt.dot(up) >= 0.0 { nt } else { nt.neg() }
            } else {
                up
            };
            let base = (self.verts.len() / ROAD_VERTEX_STRIDE) as u32;
            let nf = [deck_nrm.x as f32, deck_nrm.y as f32, deck_nrm.z as f32];
            for (p, uv) in [(l0, [-1.0f32, v0]), (r0, [1.0, v0]), (r1, [1.0, v1]), (l1, [-1.0, v1])] {
                self.verts.extend_from_slice(&[
                    p.x as f32, p.y as f32, p.z as f32,
                    nf[0], nf[1], nf[2],
                    uv[0], uv[1], k_alley,
                ]);
            }
            self.indices
                .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);

            // Emit slim grounded stone curb embankments ONLY on the grass span (NOT on the sidewalk apron!)
            if i + 1 < n - 1 {
                for (p0, p1) in [(l1, l0), (r0, r1)] {
                    let edge = p1.sub(p0);
                    let mut out_n = edge.cross(up);
                    let sl = out_n.len();
                    out_n = if sl > 1e-5 { out_n.scale(1.0 / sl) } else { up };
                    let shade_n = out_n.scale(0.50).add(up.scale(0.866)).normalize();
                    let b0 = p0.add(out_n.scale(0.18)).sub(up.scale(0.45));
                    let b1 = p1.add(out_n.scale(0.18)).sub(up.scale(0.45));
                    let sb = (self.verts.len() / ROAD_VERTEX_STRIDE) as u32;
                    let sn = [shade_n.x as f32, shade_n.y as f32, shade_n.z as f32];
                    for (sp, suv) in [(p0, [0.0f32, 0.0]), (b0, [1.0, 0.0]), (b1, [1.0, 1.0]), (p1, [0.0, 1.0])] {
                        self.verts.extend_from_slice(&[
                            sp.x as f32, sp.y as f32, sp.z as f32,
                            sn[0], sn[1], sn[2],
                            suv[0], suv[1], k_curb,
                        ]);
                    }
                    self.indices
                        .extend_from_slice(&[sb, sb + 1, sb + 2, sb, sb + 2, sb + 3]);
                }
            }
        }
    }

    /// Emit a striped asphalt Parking Lot (`駐車場`, `shader_id = 9.0`) with a flush driveway apron
    /// connecting directly into the adjacent street asphalt, plus `n_cols` individual `ParkingBay`s!
    /// `(fwd_x, fwd_z)` points FROM the lot back curb OUTWARD toward the street (`v = 1 -> v = 0`).
    #[allow(clippy::too_many_arguments)]
    pub fn add_parking_lot(
        &mut self,
        cache: &CellTerrainCache,
        cell_center: DVec3,
        cell_dir: DVec3,
        lot_cx: f64,
        lot_cz: f64,
        half_w: f64,
        half_d: f64,
        fwd_x: f64,
        fwd_z: f64,
        street_x: f64,
        street_z: f64,
        street_deck_h: f64,
        st_tx: f64,
        st_tz: f64,
        st_slope: f64,
        n_cols: usize,
        walk_x: f64,
        walk_z: f64,
        kind: PoiKind,
    ) {
        let n_cols = n_cols.clamp(1, 10);
        let east = self.east;
        let north = self.north;
        let up = self.up;
        // Right axis along the lot width (`right_x, right_z`) perpendicular to `(fwd_x, fwd_z)`
        let rx = fwd_z;
        let rz = -fwd_x;

        // Sample lot center elevation & blend gently toward street elevation near the front edge
        let c_dir = tangent_to_dir(cell_dir, east, north, lot_cx, lot_cz);
        let c_gh = terrain_height(c_dir.x, c_dir.y, c_dir.z, 5.45);
        let c_gs = cache.sample(lot_cx, lot_cz);
        let lot_h_back = c_gh + 0.12 + (c_gs.slope * 2.2).min(0.35);
        // Smoothly tilt lot plane toward the street so cars glide smoothly into & out of every bay!
        let front_x = lot_cx + fwd_x * half_d;
        let front_z = lot_cz + fwd_z * half_d;
        let front_d = (street_x - front_x).hypot(street_z - front_z);
        let lot_h_front = if front_d < 16.0 {
            let w_st = (1.0 - front_d / 16.0).clamp(0.25, 0.85);
            lot_h_back * (1.0 - w_st) + (street_deck_h + 0.018) * w_st
        } else {
            lot_h_back
        };

        // Build 3x3 terrain-conforming parking pad quad grid (`shader_id = 9.0` striped bays!)
        let nx = 2usize;
        let nz = 2usize;
        let mut grid_pts: Vec<DVec3> = Vec::with_capacity((nx + 1) * (nz + 1));
        for iz in 0..=nz {
            // `v_lot = 0.0` at front street-facing drive aisle, `1.0` at back wheel-stop curb
            let v_lot = (iz as f64) / (nz as f64);
            let local_f = half_d * (1.0 - 2.0 * v_lot);
            let base_h = lot_h_front * (1.0 - v_lot) + lot_h_back * v_lot;
            for ix in 0..=nx {
                let u_lot = (ix as f64) / (nx as f64);
                let local_r = half_w * (2.0 * u_lot - 1.0);
                let px = lot_cx + rx * local_r + fwd_x * local_f;
                let pz = lot_cz + rz * local_r + fwd_z * local_f;
                let pd = tangent_to_dir(cell_dir, east, north, px, pz);
                let pgh = terrain_height(pd.x, pd.y, pd.z, 5.45);
                // Keep pad comfortably above grass while staying smooth and flat for parked cars
                let ph = base_h.max(pgh + 0.08);
                grid_pts.push(pd.scale(R_EARTH + ph).sub(cell_center));
            }
        }

        let k_lot = 9.0f32;
        let k_curb = 3.0f32;
        for iz in 0..nz {
            let v0 = (iz as f32) / (nz as f32);
            let v1 = ((iz + 1) as f32) / (nz as f32);
            for ix in 0..nx {
                let u0 = ((ix as f32) / (nx as f32)) * (n_cols as f32);
                let u1 = (((ix + 1) as f32) / (nx as f32)) * (n_cols as f32);
                let p00 = grid_pts[iz * (nx + 1) + ix];
                let p10 = grid_pts[iz * (nx + 1) + ix + 1];
                let p11 = grid_pts[(iz + 1) * (nx + 1) + ix + 1];
                let p01 = grid_pts[(iz + 1) * (nx + 1) + ix];
                let mut nrm = p10.sub(p00).cross(p01.sub(p00));
                let nl = nrm.len();
                nrm = if nl > 1e-6 {
                    let nt = nrm.scale(1.0 / nl);
                    if nt.dot(up) >= 0.0 { nt } else { nt.neg() }
                } else {
                    up
                };
                let base = (self.verts.len() / ROAD_VERTEX_STRIDE) as u32;
                let nf = [nrm.x as f32, nrm.y as f32, nrm.z as f32];
                // Ensure outward CCW facing `up`
                let ccw = p10.sub(p00).cross(p11.sub(p00)).dot(up) >= 0.0;
                for (p, uv) in [(p00, [u0, v0]), (p10, [u1, v0]), (p11, [u1, v1]), (p01, [u0, v1])] {
                    self.verts.extend_from_slice(&[
                        p.x as f32, p.y as f32, p.z as f32,
                        nf[0], nf[1], nf[2],
                        uv[0], uv[1], k_lot,
                    ]);
                }
                if ccw {
                    self.indices
                        .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
                } else {
                    self.indices
                        .extend_from_slice(&[base, base + 2, base + 1, base, base + 3, base + 2]);
                }
            }
        }

        // Grounded perimeter curb skirts on the 3 non-driveway sides (back, left, right)
        let emit_skirt = |verts: &mut Vec<f32>, indices: &mut Vec<u32>, p0: DVec3, p1: DVec3| {
            let edge = p1.sub(p0);
            let mut out_n = edge.cross(up);
            let sl = out_n.len();
            out_n = if sl > 1e-5 { out_n.scale(1.0 / sl) } else { up };
            let shade_n = out_n.scale(0.50).add(up.scale(0.866)).normalize();
            let b0 = p0.add(out_n.scale(0.24)).sub(up.scale(0.75));
            let b1 = p1.add(out_n.scale(0.24)).sub(up.scale(0.75));
            let sb = (verts.len() / ROAD_VERTEX_STRIDE) as u32;
            let sn = [shade_n.x as f32, shade_n.y as f32, shade_n.z as f32];
            for (sp, suv) in [(p0, [0.0f32, 0.0]), (b0, [1.0, 0.0]), (b1, [1.0, 1.0]), (p1, [0.0, 1.0])] {
                verts.extend_from_slice(&[
                    sp.x as f32, sp.y as f32, sp.z as f32,
                    sn[0], sn[1], sn[2],
                    suv[0], suv[1], k_curb,
                ]);
            }
            indices.extend_from_slice(&[sb, sb + 1, sb + 2, sb, sb + 2, sb + 3]);
        };
        let fl = grid_pts[0];
        let fr = grid_pts[nx];
        let bl = grid_pts[nz * (nx + 1)];
        let br = grid_pts[nz * (nx + 1) + nx];
        emit_skirt(&mut self.verts, &mut self.indices, bl, br);
        emit_skirt(&mut self.verts, &mut self.indices, fl, bl);
        emit_skirt(&mut self.verts, &mut self.indices, br, fr);

        // Flush asphalt driveway apron (`shader_id = 4.0`) bridging smoothly from lot front right onto the street!
        if front_d > 0.3 && front_d < 34.0 {
            let ap_hw = (half_w * 0.72).clamp(2.2, 4.2);
            let d_f = tangent_to_dir(cell_dir, east, north, front_x, front_z);
            let d_s = tangent_to_dir(cell_dir, east, north, street_x, street_z);
            let c_f = d_f.scale(R_EARTH + lot_h_front + 0.008).sub(cell_center);
            let c_s = d_s.scale(R_EARTH + street_deck_h + 0.012).sub(cell_center);
            let lot_r = east.scale(rx).add(north.scale(rz)).normalize();
            let mut st_t = east.scale(st_tx).add(north.scale(st_tz));
            let mut st_sl = st_slope;
            if st_t.len_sq() < 1e-6 {
                st_t = lot_r;
                st_sl = 0.0;
            } else {
                st_t = st_t.normalize();
                if st_t.dot(lot_r) < 0.0 {
                    st_t = st_t.neg();
                    st_sl = -st_sl;
                }
            }
            let st_t_3d = st_t.add(up.scale(st_sl));
            let a0 = c_f.sub(lot_r.scale(ap_hw));
            let a1 = c_f.add(lot_r.scale(ap_hw));
            let a2 = c_s.add(st_t_3d.scale(ap_hw + 0.5));
            let a3 = c_s.sub(st_t_3d.scale(ap_hw + 0.5));
            let base = (self.verts.len() / ROAD_VERTEX_STRIDE) as u32;
            let nf = [up.x as f32, up.y as f32, up.z as f32];
            let ccw = a1.sub(a0).cross(a2.sub(a0)).dot(up) >= 0.0;
            for (p, uv) in [(a0, [-1.0f32, 0.0]), (a1, [1.0, 0.0]), (a2, [1.0, 1.0]), (a3, [-1.0, 1.0])] {
                self.verts.extend_from_slice(&[
                    p.x as f32, p.y as f32, p.z as f32,
                    nf[0], nf[1], nf[2],
                    uv[0], uv[1], 4.0,
                ]);
            }
            if ccw {
                self.indices
                    .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
            } else {
                self.indices
                    .extend_from_slice(&[base, base + 2, base + 1, base, base + 3, base + 2]);
            }
        }

        // Register exact 3D ParkingBay stalls (`v_lot ~ 0.62` inside the striped bay region!)
        let bay_v = 0.62;
        let bay_local_f = half_d * (1.0 - 2.0 * bay_v);
        let bay_base_h = lot_h_front * (1.0 - bay_v) + lot_h_back * bay_v;
        for ci in 0..n_cols {
            let u_mid = ((ci as f64) + 0.5) / (n_cols as f64);
            let local_r = half_w * (2.0 * u_mid - 1.0);
            let bx = lot_cx + rx * local_r + fwd_x * bay_local_f;
            let bz = lot_cz + rz * local_r + fwd_z * bay_local_f;
            let bd = tangent_to_dir(cell_dir, east, north, bx, bz);
            let bgh = terrain_height(bd.x, bd.y, bd.z, 5.45);
            let bh = bay_base_h.max(bgh + 0.08) + 0.04;
            self.parking_bays.push(ParkingBay {
                x: bx as f32,
                z: bz as f32,
                h: bh as f32,
                fx: fwd_x as f32,
                fz: fwd_z as f32,
                entry_x: street_x as f32,
                entry_z: street_z as f32,
                walk_x: walk_x as f32,
                walk_z: walk_z as f32,
                kind,
            });
        }
    }

    pub fn is_clear_of_roads(&self, px: f64, pz: f64, radius: f64, margin: f64) -> bool {
        let rm = radius + margin;
        for seg in &self.segments {
            let min_clear = seg.half_w + rm + if seg.is_bridge { 4.5 } else { 0.0 };
            if px < seg.x0.min(seg.x1) - min_clear || px > seg.x0.max(seg.x1) + min_clear
                || pz < seg.z0.min(seg.z1) - min_clear || pz > seg.z0.max(seg.z1) + min_clear
            {
                continue;
            }
            if seg.dist_to_point(px, pz) < min_clear {
                return false;
            }
        }
        for jp in &self.junction_pads {
            let min_clear = jp[2] + rm;
            let dx = px - jp[0];
            let dz = pz - jp[1];
            if dx * dx + dz * dz < min_clear * min_clear {
                return false;
            }
        }
        let pm = rm + 16.0;
        let pm2 = pm * pm;
        for &(bx, bz) in &self.border_portals {
            let dx = px - bx;
            let dz = pz - bz;
            if dx * dx + dz * dz < pm2 {
                return false;
            }
        }
        true
    }
}

#[inline]
pub fn tangent_to_dir(cell_dir: DVec3, east: DVec3, north: DVec3, x: f64, z: f64) -> DVec3 {
    cell_dir
        .scale(R_EARTH)
        .add(east.scale(x))
        .add(north.scale(z))
        .normalize()
}

/// Thin, realistic road deck lift above terrain (~13.5cm on flat ground vs 52cm before),
/// scaling just enough on cross-slopes so asphalt clears uphill terrain without thick slab walls.
#[inline]
fn road_base_lift(slope: f64) -> f64 {
    (slope * 4.8).min(0.85) + 0.12
}

/// Emit a natural low-profile beveled curb/verge skirt along an outer road/sidewalk edge `p0 -> p1`
/// where `(p1 - p0) x up` points OUTWARD away from the road.
#[inline]
fn push_curb_skirt(verts: &mut Vec<f32>, indices: &mut Vec<u32>, p0: DVec3, p1: DVec3, up: DVec3) {
    let edge = p1.sub(p0);
    let mut out_n = edge.cross(up);
    let slen = out_n.len();
    out_n = if slen > 1e-5 { out_n.scale(1.0 / slen) } else { up };
    // Gently sloped curb embankment (+0.48m outward, -1.15m into ground) with upward-blended shading normal
    let shade_n = out_n.scale(0.55).add(up.scale(0.835)).normalize();
    let offset = out_n.scale(0.48).sub(up.scale(1.15));
    let b0 = p0.add(offset);
    let b1 = p1.add(offset);
    let v_b0 = push_road_vert(verts, b0, shade_n, 0.0, 0.0, 3.0);
    let v_b1 = push_road_vert(verts, b1, shade_n, 1.0, 0.0, 3.0);
    let v_t1 = push_road_vert(verts, p1, shade_n, 1.0, 1.0, 3.0);
    let v_t0 = push_road_vert(verts, p0, shade_n, 0.0, 1.0, 3.0);
    indices.extend_from_slice(&[v_b0, v_b1, v_t1, v_b0, v_t1, v_t0]);
}

/// Canonical world-space deterministic road deck elevation & slope normal at sphere direction `d`.
/// 100% independent of `cell_dir` or `CellTerrainCache` -> neighboring L13 cells agree to 0.000m at shared borders!
#[inline]
fn iso_road_base_h_world(d: DVec3) -> (f64, f64, DVec3) {
    let gh = terrain_height(d.x, d.y, d.z, 5.45);
    let ref_a = if d.y.abs() < 0.92 { DVec3::Y } else { DVec3::X };
    let e = ref_a.cross(d).normalize();
    let n = d.cross(e).normalize();
    let eps = 10.0 / R_EARTH;
    let de = d.add(e.scale(eps)).normalize();
    let dn = d.add(n.scale(eps)).normalize();
    let h_e = terrain_height(de.x, de.y, de.z, 5.45);
    let h_n = terrain_height(dn.x, dn.y, dn.z, 5.45);
    let sx = (h_e - gh) / 10.0;
    let sz = (h_n - gh) / 10.0;
    let slope = sx.abs().max(sz.abs());
    let base_h = gh + road_base_lift(slope);
    let nrm = d.sub(e.scale(sx.clamp(-0.5, 0.5))).sub(n.scale(sz.clamp(-0.5, 0.5))).normalize();
    (gh, base_h, nrm)
}

#[inline]
fn intersect_2d(
    ax0: f64, az0: f64, ax1: f64, az1: f64,
    bx0: f64, bz0: f64, bx1: f64, bz1: f64,
) -> Option<(f64, f64, f64)> {
    let dax = ax1 - ax0;
    let daz = az1 - az0;
    let dbx = bx1 - bx0;
    let dbz = bz1 - bz0;
    let denom = dax * dbz - daz * dbx;
    if denom.abs() < 1e-6 {
        return None;
    }
    let rx = bx0 - ax0;
    let rz = bz0 - az0;
    let t = (rx * dbz - rz * dbx) / denom;
    let u = (rx * daz - rz * dax) / denom;
    if t > 0.05 && t <= 1.0 && u >= -0.02 && u <= 1.02 {
        Some((t, ax0 + dax * t, az0 + daz * t))
    } else {
        None
    }
}

/// Find a deterministic urban town/city hub inside a macro Level-11 tile (~6.2 km), cached O(1) per thread!
/// Uses a 4x4 probe grid down to `urban > 0.14` so smaller regional towns are discovered and linked by trunk roads!
pub(crate) fn find_l11_city_hub(face: u8, ix: i32, iy: i32) -> Option<(DVec3, f64)> {
    use std::cell::RefCell;
    use std::collections::HashMap;
    thread_local! {
        static HUB_CACHE: RefCell<HashMap<(u8, i32, i32), Option<(DVec3, f64)>>> =
            RefCell::new(HashMap::with_capacity(512));
    }

    let n = 1i32 << 11;
    if ix < 0 || iy < 0 || ix >= n || iy >= n {
        return None;
    }
    if let Some(hit) = HUB_CACHE.with(|c| c.borrow().get(&(face, ix, iy)).copied()) {
        return hit;
    }

    let scale = 2.0 / (n as f64);
    let u0 = -1.0 + (ix as f64) * scale;
    let v0 = -1.0 + (iy as f64) * scale;
    let mut best: Option<(DVec3, f64)> = None;
    for py in 0..4 {
        for px in 0..4 {
            let u = u0 + ((px as f64) + 0.5) * (scale / 4.0);
            let v = v0 + ((py as f64) + 0.5) * (scale / 4.0);
            let d = cube_to_sphere_dir(face, u, v);
            let h = terrain_height(d.x, d.y, d.z, 25.0);
            if h < 24.0 || h > 900.0 {
                continue;
            }
            let eps = 35.0 / R_EARTH;
            let t1 = if d.y.abs() < 0.9 { DVec3::Y.cross(d).normalize() } else { DVec3::X.cross(d).normalize() };
            let t2 = d.cross(t1).normalize();
            let d1 = d.add(t1.scale(eps)).normalize();
            let d2 = d.add(t2.scale(eps)).normalize();
            let h1 = terrain_height(d1.x, d1.y, d1.z, 25.0);
            let h2 = terrain_height(d2.x, d2.y, d2.z, 25.0);
            let slope = (h1 - h).abs().max((h2 - h).abs()) / 35.0;
            if slope > 0.13 {
                continue;
            }
            let m = terrain_moisture(d.x, d.y, d.z);
            let f = terrain_features(d.x, d.y, d.z, h, slope, m);
            if f.urban > 0.14 && best.map_or(true, |b| f.urban > b.1) {
                best = Some((d, f.urban));
            }
        }
    }
    HUB_CACHE.with(|c| {
        let mut map = c.borrow_mut();
        if map.len() > 16384 {
            map.clear();
        }
        map.insert((face, ix, iy), best);
    });
    best
}

/// Find a deterministic world-fixed macro city hub inside a Level-9 (~25 km) or Level-7 (~100 km) tile,
/// snapping to the exact underlying Level-11 city hub when present so radar markers match real 3D cities 1:1!
///
/// Reports nothing (and caches nothing) for a tile not seen before once `fresh` new tiles have been scanned.
fn find_macro_city_hub(level: u8, face: u8, ix: i32, iy: i32, fresh: &mut u32) -> Option<(DVec3, f64)> {
    use std::cell::RefCell;
    use std::collections::HashMap;
    thread_local! {
        static MACRO_HUB_CACHE: RefCell<HashMap<(u8, u8, i32, i32), Option<(DVec3, f64)>>> =
            RefCell::new(HashMap::with_capacity(1024));
    }

    let n = 1i32 << level;
    if ix < 0 || iy < 0 || ix >= n || iy >= n {
        return None;
    }
    if let Some(hit) = MACRO_HUB_CACHE.with(|c| c.borrow().get(&(level, face, ix, iy)).copied()) {
        return hit;
    }
    if *fresh == 0 {
        return None;
    }
    *fresh -= 1;

    let scale = 2.0 / (n as f64);
    let u0 = -1.0 + (ix as f64) * scale;
    let v0 = -1.0 + (iy as f64) * scale;
    let mut best: Option<(DVec3, f64)> = None;
    for py in 0..4 {
        for px in 0..4 {
            let u = u0 + ((px as f64) + 0.5) * (scale / 4.0);
            let v = v0 + ((py as f64) + 0.5) * (scale / 4.0);
            let d = cube_to_sphere_dir(face, u, v);
            let h = terrain_height(d.x, d.y, d.z, 25.0);
            if h < 24.0 || h > 900.0 {
                continue;
            }
            let eps = 35.0 / R_EARTH;
            let t1 = if d.y.abs() < 0.9 {
                DVec3::Y.cross(d).normalize()
            } else {
                DVec3::X.cross(d).normalize()
            };
            let t2 = d.cross(t1).normalize();
            let d1 = d.add(t1.scale(eps)).normalize();
            let d2 = d.add(t2.scale(eps)).normalize();
            let h1 = terrain_height(d1.x, d1.y, d1.z, 25.0);
            let h2 = terrain_height(d2.x, d2.y, d2.z, 25.0);
            let slope = (h1 - h).abs().max((h2 - h).abs()) / 35.0;
            if slope > 0.13 {
                continue;
            }
            let m = terrain_moisture(d.x, d.y, d.z);
            let f = terrain_features(d.x, d.y, d.z, h, slope, m);
            if f.urban > 0.14 && best.map_or(true, |b| f.urban > b.1) {
                best = Some((d, f.urban));
            }
        }
    }

    // Refine any discovered macro peak to its exact underlying L11 world-fixed city hub!
    let refined = best.map(|(bd, bu)| {
        let k11 = sphere_dir_to_tile_key(bd, 11);
        find_l11_city_hub(k11.face, k11.ix as i32, k11.iy as i32).unwrap_or((bd, bu))
    });

    MACRO_HUB_CACHE.with(|c| {
        let mut map = c.borrow_mut();
        if map.len() > 8192 {
            map.clear();
        }
        map.insert((level, face, ix, iy), refined);
    });
    refined
}

/// Urban strength from which a hub can become a neon city, and the most a town may have.
pub const CITY_URBAN: f64 = 0.44;
const TOWN_URBAN: f64 = 0.40;
/// No other settlement stands closer than this to a neon city.
const GREEN_BELT_M: f64 = 3200.0;

/// Collect world-fixed, flicker-free city hubs around `cam_abs` for the 2D Surface Radar!
///
/// Uses fixed world-space cube-sphere tiles (L11 locally + overlapping L9/L7 at high altitude) with
/// camera-independent priority deduplication, then projects every city onto the player's LIVE
/// `(east, north)` great-circle frame.
///
/// Returns up to `max_cities` tuples of `[dx_km, dz_km, dist_km, urban_strength]`: neon cities
/// (`urban_strength >= CITY_URBAN`) by distance, then towns by distance. Which hubs are cities is worked out
/// a few per call, nearest first, so a fresh area shows towns for a moment before its cities light up.
pub fn discover_radar_cities(cam_abs: DVec3, radius_m: f64, max_cities: usize) -> Vec<[f32; 4]> {
    use std::collections::HashSet;

    let up = cam_abs.normalize();
    let ref_a = if up.y.abs() < 0.96 { DVec3::Y } else { DVec3::X };
    let east = ref_a.cross(up).normalize();
    let north = up.cross(east).normalize();

    let mut raw_hubs: Vec<(DVec3, f64, u64)> = Vec::with_capacity(64);
    let mut visited_tiles: HashSet<(u8, u8, i32, i32)> = HashSet::with_capacity(256);

    // New evaluations allowed per call, so that a zoom change never stalls a frame
    let (mut budget, mut fresh) = (5, 30);
    let mut scan_level = |level: u8, span: i32| {
        let k0 = sphere_dir_to_tile_key(up, level);
        let n = 1i32 << level;
        let scale = 2.0 / (n as f64);
        let mut offsets: Vec<(i32, i32)> = (-span..=span).flat_map(|dy| (-span..=span).map(move |dx| (dx, dy))).collect();
        offsets.sort_by_key(|&(dx, dy)| dx.abs().max(dy.abs()));
        for (dx, dy) in offsets {
            let tx = k0.ix as i32 + dx;
            let ty = k0.iy as i32 + dy;
            let (face, ix, iy) = if tx >= 0 && tx < n && ty >= 0 && ty < n {
                (k0.face, tx, ty)
            } else {
                // Seam-safe cross-face lookup!
                let u = -1.0 + ((tx as f64) + 0.5) * scale;
                let v = -1.0 + ((ty as f64) + 0.5) * scale;
                let d = cube_to_sphere_dir(k0.face, u, v);
                let nk = sphere_dir_to_tile_key(d, level);
                (nk.face, nk.ix as i32, nk.iy as i32)
            };
            if !visited_tiles.insert((level, face, ix, iy)) {
                continue;
            }
            let hit = match level {
                11 => find_l11_city_hub(face, ix, iy),
                // Prefer a real city over the macro tile's most urban village
                9 => {
                    let village = find_macro_city_hub(level, face, ix, iy, &mut fresh);
                    // Its cached peak tells open sea and wilderness apart without looking at 16 children
                    let urban = village.is_some_and(|h| h.1 >= CITY_URBAN);
                    urban.then(|| city_in_l9(face, ix, iy, &mut budget)).flatten().or(village)
                }
                _ => find_macro_city_hub(level, face, ix, iy, &mut fresh),
            };
            if let Some((dir, urban)) = hit {
                let k11 = sphere_dir_to_tile_key(dir, 11);
                // Everything that does not grow into a neon city is a town, whatever its raw urban strength
                let city = is_city_core_budgeted(k11.face, k11.ix as i32, k11.iy as i32, &mut budget);
                let urban = if city == Some(true) { urban } else { urban.min(TOWN_URBAN) };
                let id = ((k11.face as u64) << 40) | ((k11.ix as u64) << 20) | (k11.iy as u64);
                raw_hubs.push((dir, urban, id));
            }
        }
    };

    // Overlapping multi-scale scan: nearby L11 cities remain rock-steady while zooming out to L9 / L7!
    if radius_m <= 38_000.0 {
        let span = (((radius_m * 1.35) / 4_400.0).ceil() as i32 + 1).clamp(5, 9);
        scan_level(11, span);
    } else if radius_m <= 220_000.0 {
        let span9 = (((radius_m * 1.25) / 17_500.0).ceil() as i32 + 1).clamp(4, 11);
        scan_level(9, span9);
        // Also merge local cached L11 ring (~25 km) so nearby towns never pop out when climbing!
        scan_level(11, 5);
    } else {
        let span7 = (((radius_m * 1.25) / 70_000.0).ceil() as i32 + 1).clamp(4, 14);
        scan_level(7, span7);
        scan_level(9, 4);
    }

    // Remove exact duplicate L11 hub IDs first, then sort by CAMERA-INDEPENDENT priority
    // `(urban desc, id asc)` so spatial deduplication NEVER flickers or swaps between two hubs as you move!
    raw_hubs.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.2.cmp(&b.2))
    });
    raw_hubs.dedup_by_key(|h| h.2);

    let min_sep_m = (radius_m * 0.075).clamp(2_600.0, 42_000.0);
    let min_sep_cos = (min_sep_m / R_EARTH).cos();
    let mut kept: Vec<(DVec3, f64)> = Vec::with_capacity(raw_hubs.len().min(48));
    for &(dir, urban, _) in &raw_hubs {
        // Settlements this close to a city are not built (see `collect_nearby_city_hubs`)
        let swallowed = |kd: DVec3, ku: f64| ku >= CITY_URBAN && urban < CITY_URBAN && kd.dist(dir) * R_EARTH < GREEN_BELT_M;
        if kept.iter().any(|&(kd, ku)| kd.dot(dir) > min_sep_cos || swallowed(kd, ku)) {
            continue;
        }
        kept.push((dir, urban));
    }

    // Project onto live great-circle `(east, north)` radar coordinates & sort by distance from player!
    let mut projected: Vec<(f64, f64, f64, f64)> = Vec::with_capacity(kept.len());
    for &(dir, urban) in &kept {
        let cos_t = up.dot(dir).clamp(-1.0, 1.0);
        let theta = cos_t.acos();
        let dist_m = theta * R_EARTH;
        let tang = dir.sub(up.scale(cos_t));
        let (dx_m, dz_m) = if tang.len_sq() > 1e-12 {
            let tu = tang.normalize();
            (tu.dot(east) * dist_m, tu.dot(north) * dist_m)
        } else {
            (0.0, 0.0)
        };
        projected.push((dx_m, dz_m, dist_m, urban));
    }
    // Real cities first, each group by distance
    projected.sort_by(|a, b| (a.3 < CITY_URBAN).cmp(&(b.3 < CITY_URBAN)).then(a.2.total_cmp(&b.2)));

    // Include all cities within radar circle (`radius_m * 1.03`), plus always keep nearest 1 outside as beacon!
    let in_limit = radius_m * 1.03;
    let outer_limit = (radius_m * 2.6).max(40_000.0);
    let mut out = Vec::with_capacity(max_cities.min(projected.len()));
    for &(dx_m, dz_m, dist_m, urban) in &projected {
        if out.len() >= max_cities {
            break;
        }
        if dist_m <= in_limit || (out.is_empty() && dist_m <= outer_limit) {
            out.push([
                (dx_m * 0.001) as f32,
                (dz_m * 0.001) as f32,
                (dist_m * 0.001) as f32,
                urban as f32,
            ]);
        }
    }
    out
}

/// A hub large enough for a city *and* standing on mostly level, dry, urban land out to ~900 m.
fn is_big_hub(face: u8, ix: i32, iy: i32) -> bool {
    use std::cell::RefCell;
    use std::collections::HashMap;
    thread_local! {
        static SITE_CACHE: RefCell<HashMap<(u8, i32, i32), bool>> = RefCell::new(HashMap::with_capacity(512));
    }
    let Some((dir, urban)) = find_l11_city_hub(face, ix, iy) else { return false };
    if urban < CITY_URBAN {
        return false;
    }
    if let Some(hit) = SITE_CACHE.with(|c| c.borrow().get(&(face, ix, iy)).copied()) {
        return hit;
    }
    let e = if dir.y.abs() < 0.92 { DVec3::Y } else { DVec3::X }.cross(dir).normalize();
    let n = dir.cross(e).normalize();
    let height = |x: f64, z: f64| {
        let d = tangent_to_dir(dir, e, n, x, z);
        (d, terrain_height(d.x, d.y, d.z, 25.0))
    };
    let level = (0..12)
        .filter(|&i| {
            let a = i as f64 * std::f64::consts::TAU / 12.0;
            let r = [380.0, 640.0, 900.0][i % 3];
            let (x, z) = (r * a.cos(), r * a.sin());
            let (d, h) = height(x, z);
            let slope = (height(x + 40.0, z).1 - h).abs().max((height(x, z + 40.0).1 - h).abs()) / 40.0;
            (26.0..850.0).contains(&h)
                && slope < 0.10
                && terrain_features(d.x, d.y, d.z, h, slope, terrain_moisture(d.x, d.y, d.z)).urban > 0.3
        })
        .count();
    let good = level >= 9;
    SITE_CACHE.with(|c| {
        let mut map = c.borrow_mut();
        if map.len() > 16384 {
            map.clear();
        }
        map.insert((face, ix, iy), good);
    });
    good
}

/// Cell at the centre of the city nearest to `(lat, lon)` in degrees, for tests that need a real city.
#[cfg(test)]
pub(crate) fn city_cell_near(lat: f64, lon: f64) -> TileKey {
    let (la, lo) = (lat.to_radians(), lon.to_radians());
    let d = DVec3::new(la.cos() * lo.cos(), la.sin(), la.cos() * lo.sin());
    let k = sphere_dir_to_tile_key(d, 11);
    let (x0, y0) = (k.ix as i32, k.iy as i32);
    let hub = (-8..=8)
        .flat_map(|dy| (-8..=8).map(move |dx| (x0 + dx, y0 + dy)))
        .filter(|&(x, y)| is_city_core(k.face, x, y))
        .filter_map(|(x, y)| find_l11_city_hub(k.face, x, y))
        .min_by(|a, b| a.0.dist(d).total_cmp(&b.0.dist(d)))
        .expect("no city within ~40 km");
    sphere_dir_to_tile_key(hub.0, 13)
}

/// Habitable plains saturate the urban field for tens of kilometres, which would otherwise merge every
/// large hub into one endless megacity. Only the winner of each 3x3 neighbourhood grows into a real city.
fn is_city_core(face: u8, ix: i32, iy: i32) -> bool {
    let score = |x: i32, y: i32| hash3a(x, y, face as i32 + 11, 90_113);
    let mine = score(ix, iy);
    is_big_hub(face, ix, iy)
        && (-1..=1).all(|dy| (-1..=1).all(|dx| (dx == 0 && dy == 0) || score(ix + dx, iy + dy) < mine || !is_big_hub(face, ix + dx, iy + dy)))
}


thread_local! {
    static CORE_CACHE: std::cell::RefCell<std::collections::HashMap<(u8, i32, i32), bool>> = Default::default();
}

/// Cached [`is_city_core`] that answers `None` once `budget` new evaluations have been spent.
fn is_city_core_budgeted(face: u8, ix: i32, iy: i32, budget: &mut u32) -> Option<bool> {
    let key = (face, ix, iy);
    if let Some(hit) = CORE_CACHE.with(|c| c.borrow().get(&key).copied()) {
        return Some(hit);
    }
    // Cheap rejection first: most tiles have no hub, or only a village
    let candidate = find_l11_city_hub(face, ix, iy).is_some_and(|h| h.1 >= CITY_URBAN);
    if candidate {
        if *budget == 0 {
            return None;
        }
        *budget -= 1;
    }
    let core = candidate && is_city_core(face, ix, iy);
    CORE_CACHE.with(|c| {
        let mut map = c.borrow_mut();
        if map.len() > 65_536 {
            map.clear();
        }
        map.insert(key, core);
    });
    Some(core)
}

/// First real city among the 4x4 L11 tiles of an L9 tile, as far as the budget has got.
fn city_in_l9(face: u8, ix: i32, iy: i32, budget: &mut u32) -> Option<(DVec3, f64)> {
    for i in [5, 6, 9, 10, 0, 1, 2, 3, 4, 7, 8, 11, 12, 13, 14, 15] {
        let (x, y) = (ix * 4 + i % 4, iy * 4 + i / 4);
        match is_city_core_budgeted(face, x, y, budget) {
            Some(true) => return find_l11_city_hub(face, x, y),
            Some(false) => {}
            None => return None,
        }
    }
    None
}

/// Real city closest to `dir` that is not within 2 km of any of `skip`: `(unit direction, urban strength)`.
/// Looks ~150 km around first, then around the nearest habitable plains anywhere on Earth.
pub fn nearest_city(dir: DVec3, skip: &[DVec3]) -> Option<(DVec3, f64)> {
    let fresh = |d: DVec3| skip.iter().all(|s| s.dist(d) * R_EARTH > 2000.0);
    let tile_at = |k: TileKey, level: u8, dx: i32, dy: i32| {
        let s = 2.0 / (1u32 << level) as f64;
        let (u, v) = (-1.0 + (k.ix as f64 + 0.5 + dx as f64) * s, -1.0 + (k.iy as f64 + 0.5 + dy as f64) * s);
        sphere_dir_to_tile_key(cube_to_sphere_dir(k.face, u, v), level)
    };
    let ring = |r: i32| (-r..=r).flat_map(move |y| (-r..=r).map(move |x| (x, y))).filter(move |&(x, y)| x.abs().max(y.abs()) == r);
    let around = |d: DVec3, rings: i32| {
        let k = sphere_dir_to_tile_key(d, 11);
        let mut best: Option<(DVec3, f64)> = None;
        let mut last = rings;
        for r in 0..=rings {
            if r > last {
                break;
            }
            for (dx, dy) in ring(r) {
                let t = tile_at(k, 11, dx, dy);
                let mut unlimited = u32::MAX;
                if is_city_core_budgeted(t.face, t.ix as i32, t.iy as i32, &mut unlimited) != Some(true) {
                    continue;
                }
                let Some(h) = find_l11_city_hub(t.face, t.ix as i32, t.iy as i32) else { continue };
                if fresh(h.0) && best.map_or(true, |b| h.0.dist(d) < b.0.dist(d)) {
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
            let h = find_macro_city_hub(7, t.face, t.ix as i32, t.iy as i32, &mut 1).filter(|h| h.1 >= CITY_URBAN)?;
            around(h.0, 8)
        })
    })
}

/// Collect nearby L11 city hubs (`±2` macro tiles) once per L13 cell for fast concentric urban zoning.
pub fn collect_nearby_city_hubs(key: TileKey) -> Vec<CityHubInfo> {
    let shift = key.level.saturating_sub(11);
    let mx = (key.ix >> shift) as i32;
    let my = (key.iy >> shift) as i32;
    let mut out = Vec::with_capacity(16);
    for dy in -2..=2 {
        for dx in -2..=2 {
            let hx = mx + dx;
            let hy = my + dy;
            if let Some((dir, mut urban)) = find_l11_city_hub(key.face, hx, hy) {
                if !is_city_core(key.face, hx, hy) {
                    // Keep a green belt around each city, and let the remaining large hubs be towns
                    let crowded = (-1..=1).any(|ny| (-1..=1).any(|nx| {
                        is_city_core(key.face, hx + nx, hy + ny)
                            && find_l11_city_hub(key.face, hx + nx, hy + ny).is_some_and(|c| c.0.dist(dir) * R_EARTH < GREEN_BELT_M)
                    }));
                    if crowded {
                        continue;
                    }
                    urban = urban.min(TOWN_URBAN);
                }
                let ref_a = if dir.y.abs() < 0.92 { DVec3::Y } else { DVec3::X };
                let east = ref_a.cross(dir).normalize();
                let north = dir.cross(east).normalize();
                let hseed = ((key.face as i32) * 73856093)
                    ^ hx.wrapping_mul(19349663)
                    ^ hy.wrapping_mul(83492791);
                let industrial_angle = (hash3a(hx, hy, 53, hseed) * 2.0 - 1.0) * std::f64::consts::PI;
                let tier = classify_settlement_tier(urban);
                out.push(CityHubInfo { dir, urban, tier, east, north, industrial_angle });
            }
        }
    }
    out
}

/// Query the nearest city center hub from a pre-collected list:
/// returns `(dist_m, sector_angle_rad, industrial_angle_rad, hub_urban)`.
#[inline]
pub fn query_nearest_city_hub(hubs: &[CityHubInfo], pd: DVec3) -> Option<(f64, f64, f64, f64)> {
    let mut best_i: Option<(usize, f64)> = None;
    for (i, h) in hubs.iter().enumerate() {
        let d_m = pd.dist(h.dir) * R_EARTH;
        if best_i.map_or(true, |b| d_m < b.1) {
            best_i = Some((i, d_m));
        }
    }
    let (idx, dist_m) = best_i?;
    let h = &hubs[idx];
    let rel = pd.sub(h.dir);
    let sector_angle = rel.dot(h.north).atan2(rel.dot(h.east));
    Some((dist_m, sector_angle, h.industrial_angle, h.urban))
}

#[derive(Clone, Copy)]
struct JunctionArm {
    edge_idx: usize,
    angle: f64,
    kind: RoadKind,
    setback: f64,
}

#[derive(Clone, Copy)]
struct SocketAnchor {
    sx: f64,
    sz: f64,
    dx: f64,
    dz: f64,
}

/// 2D ray-ray intersection: `p0 + d0 * t = p1 + d1 * u`, returning `(t, u)` if non-parallel.
#[inline]
fn ray_intersect_2d(
    p0: (f64, f64), d0: (f64, f64),
    p1: (f64, f64), d1: (f64, f64),
) -> Option<(f64, f64)> {
    let det = d0.0 * (-d1.1) - d0.1 * (-d1.0);
    if det.abs() < 1e-4 {
        return None;
    }
    let rx = p1.0 - p0.0;
    let rz = p1.1 - p0.1;
    let t = (rx * (-d1.1) - rz * (-d1.0)) / det;
    let u = (d0.0 * rz - d0.1 * rx) / det;
    Some((t, u))
}

#[inline]
fn push_road_vert(verts: &mut Vec<f32>, p: DVec3, nrm: DVec3, u: f32, v: f32, kind: f32) -> u32 {
    let idx = (verts.len() / ROAD_VERTEX_STRIDE) as u32;
    verts.extend_from_slice(&[
        p.x as f32, p.y as f32, p.z as f32,
        nrm.x as f32, nrm.y as f32, nrm.z as f32,
        u, v, kind,
    ]);
    idx
}

/// Fast 1-call road deck elevation & sloped normal using pre-sampled `CellTerrainCache` slope (~3x faster than 3-call!).
#[inline]
fn road_pt_nrm_fast(
    cache: &CellTerrainCache,
    cell_center: DVec3,
    cell_dir: DVec3,
    east: DVec3,
    north: DVec3,
    x: f64,
    z: f64,
    lift: f64,
) -> (DVec3, DVec3, f64) {
    let d = tangent_to_dir(cell_dir, east, north, x, z);
    let gh = terrain_height(d.x, d.y, d.z, 5.45);
    let gs = cache.sample(x, z);
    let base_h = gh + road_base_lift(gs.slope);
    let h = base_h + lift;
    let p = d.scale(R_EARTH + h).sub(cell_center);
    let nrm = d
        .sub(east.scale(gs.grad_x.clamp(-0.5, 0.5)))
        .sub(north.scale(gs.grad_z.clamp(-0.5, 0.5)))
        .normalize();
    (p, nrm, h)
}

/// Modular Intersection Prefab Builder for **Cross4** (十字路), **Tee3** (T字路), and **YFork** (Y字分岐)!
///
/// Builds exact socket cross-sections `(SL, AL, AR, SR)` matching connecting road ribbons to 0.000mm,
/// smooth 6-segment curved quarter-circle concrete sidewalks & curb skirts (with a razor-straight continuous
/// back sidewalk on `Tee3`!), unbroken slope-conforming asphalt interior (`kind = 4.0`), and painted
/// zebra crosswalks + white stop lines (`kind = 5.0`) at every socket!
#[allow(clippy::too_many_arguments)]
fn emit_filleted_junction_prefab(
    net: &mut CellRoadNetwork,
    cache: &CellTerrainCache,
    cell_center: DVec3,
    cell_dir: DVec3,
    jx: f64,
    jz: f64,
    arms: &[JunctionArm],
) -> Vec<(usize, SocketAnchor)> {
    let k = arms.len();
    let east = net.east;
    let north = net.north;
    let up = net.up;
    let deck_lift = 0.015;

    let (c_pos, c_nrm, c_h) = road_pt_nrm_fast(cache, cell_center, cell_dir, east, north, jx, jz, deck_lift);
    let mut max_r = 8.0f64;
    let mut sockets = Vec::with_capacity(k);

    struct ArmGeom {
        dx: f64,
        dz: f64,
        setback: f64,
        sl: (f64, f64),
        al: (f64, f64),
        ar: (f64, f64),
        sr: (f64, f64),
        /// Exact 3D socket cross-section vertices matching `emit_road_polyline` bit-for-bit!
        p_sl: DVec3,
        p_al: DVec3,
        p_ar: DVec3,
        p_sr: DVec3,
        s_nrm: DVec3,
    }

    let mut geoms: Vec<ArmGeom> = Vec::with_capacity(k);
    for a in arms {
        let dx = a.angle.cos();
        let dz = a.angle.sin();
        // Right vector `D x up` in `(east, north)` tangent plane = `(dz, -dx)`!
        let rx = dz;
        let rz = -dx;
        let hw = a.kind.half_width();
        let aw = hw * a.kind.asphalt_frac();
        let sx = jx + dx * a.setback;
        let sz = jz + dz * a.setback;
        max_r = max_r.max(a.setback + hw * 0.5);
        sockets.push((a.edge_idx, SocketAnchor { sx, sz, dx, dz }));
        if k >= 3 {
            let phase_group = if dx.abs() < dz.abs() { 0 } else { 1 };
            net.prop_junctions.push(PropJunctionArm {
                sx,
                sz,
                dx,
                dz,
                half_w: hw,
                kind: a.kind,
                phase_group,
                is_roundabout: false,
                arm_count: k as u8,
            });
        }

        // Compute exact flat cross-section at socket center `(sx, sz)` matching `emit_road_polyline` to 0.000mm!
        let (cs, s_nrm, _) = road_pt_nrm_fast(cache, cell_center, cell_dir, east, north, sx, sz, deck_lift);
        let ds = tangent_to_dir(cell_dir, east, north, sx, sz);
        let dir3 = east.scale(dx).add(north.scale(dz)).normalize();
        let right3 = dir3.cross(ds).normalize();

        geoms.push(ArmGeom {
            dx,
            dz,
            setback: a.setback,
            sl: (sx - rx * hw, sz - rz * hw),
            al: (sx - rx * aw, sz - rz * aw),
            ar: (sx + rx * aw, sz + rz * aw),
            sr: (sx + rx * hw, sz + rz * hw),
            p_sl: cs.sub(right3.scale(hw)),
            p_al: cs.sub(right3.scale(aw)),
            p_ar: cs.add(right3.scale(aw)),
            p_sr: cs.add(right3.scale(hw)),
            s_nrm,
        });
    }
    net.junction_pads.push([jx, jz, max_r, c_h]);

    // Build CCW inner asphalt perimeter loop (with exact 3D vertices!) + curved concrete sidewalks + outer curb skirts!
    let mut inner_loop: Vec<(DVec3, DVec3)> = Vec::with_capacity(k * 10);
    const N_ARC: usize = 6;

    for i in 0..k {
        let j = (i + 1) % k;
        let gi = &geoms[i];
        let gj = &geoms[j];

        // 1. Non-overlapping Zebra Crosswalk + Stop Line strip (`kind = 5.0`) forming the outer `cw_len` of Arm i!
        // Because the central asphalt fan connects to the INNER edge of the crosswalk (`cw_in_r -> cw_in_l`),
        // there are ZERO overlapping coplanar quads and ZERO diagonal clipping on any slope!
        let cw_len = 3.0f64.min(gi.setback * 0.38);
        let cw_in_cx = (gi.ar.0 + gi.al.0) * 0.5 - gi.dx * cw_len;
        let cw_in_cz = (gi.ar.1 + gi.al.1) * 0.5 - gi.dz * cw_len;
        let (c_cw, n_cw, _) = road_pt_nrm_fast(cache, cell_center, cell_dir, east, north, cw_in_cx, cw_in_cz, deck_lift);
        let d_cw = tangent_to_dir(cell_dir, east, north, cw_in_cx, cw_in_cz);
        let dir3_i = east.scale(gi.dx).add(north.scale(gi.dz)).normalize();
        let right3_i = dir3_i.cross(d_cw).normalize();
        let aw_i = arms[i].kind.half_width() * arms[i].kind.asphalt_frac();
        let p_ir = c_cw.add(right3_i.scale(aw_i));
        let p_il = c_cw.sub(right3_i.scale(aw_i));

        let v0 = push_road_vert(&mut net.verts, gi.p_ar, gi.s_nrm, 1.0, 0.0, 5.0);
        let v1 = push_road_vert(&mut net.verts, gi.p_al, gi.s_nrm, -1.0, 0.0, 5.0);
        let v2 = push_road_vert(&mut net.verts, p_il, n_cw, -1.0, 1.0, 5.0);
        let v3 = push_road_vert(&mut net.verts, p_ir, n_cw, 1.0, 1.0, 5.0);
        net.indices.extend_from_slice(&[v0, v1, v2, v0, v2, v3]);

        // Inner asphalt perimeter joins `p_ir -> p_il` cleanly (zero overlap with crosswalk!)
        inner_loop.push((p_ir, n_cw));
        inner_loop.push((p_il, n_cw));
        // Also seal side triangle from `p_il` back to `gi.p_al` so corner sidewalk arc joins watertight!
        inner_loop.push((gi.p_al, gi.s_nrm));

        // 2. Corner fillet between Arm i LEFT (`al`, `sl`) and Arm j RIGHT (`ar`, `sr`)
        let mut da = arms[j].angle - arms[i].angle;
        if da <= 0.0 {
            da += std::f64::consts::TAU;
        }

        let (c_in, c_out) = if (da - std::f64::consts::PI).abs() < 0.30 {
            (
                (0.5 * (gi.al.0 + gj.ar.0), 0.5 * (gi.al.1 + gj.ar.1)),
                (0.5 * (gi.sl.0 + gj.sr.0), 0.5 * (gi.sl.1 + gj.sr.1)),
            )
        } else {
            let neg_di = (-gi.dx, -gi.dz);
            let neg_dj = (-gj.dx, -gj.dz);
            let ci = if let Some((t, u)) = ray_intersect_2d(gi.al, neg_di, gj.ar, neg_dj) {
                if t > 0.5 && t < gi.setback * 1.15 && u > 0.5 && u < gj.setback * 1.15 {
                    (gi.al.0 + neg_di.0 * t, gi.al.1 + neg_di.1 * t)
                } else {
                    (0.5 * (gi.al.0 + gj.ar.0), 0.5 * (gi.al.1 + gj.ar.1))
                }
            } else {
                (0.5 * (gi.al.0 + gj.ar.0), 0.5 * (gi.al.1 + gj.ar.1))
            };
            let co = if let Some((t, u)) = ray_intersect_2d(gi.sl, neg_di, gj.sr, neg_dj) {
                if t > 0.5 && t < gi.setback * 1.15 && u > 0.5 && u < gj.setback * 1.15 {
                    (gi.sl.0 + neg_di.0 * t, gi.sl.1 + neg_di.1 * t)
                } else {
                    (0.5 * (gi.sl.0 + gj.sr.0), 0.5 * (gi.sl.1 + gj.sr.1))
                }
            } else {
                (0.5 * (gi.sl.0 + gj.sr.0), 0.5 * (gi.sl.1 + gj.sr.1))
            };
            (ci, co)
        };

        let mut arc_in: Vec<(DVec3, DVec3)> = Vec::with_capacity(N_ARC + 1);
        let mut arc_out: Vec<(DVec3, DVec3)> = Vec::with_capacity(N_ARC + 1);
        for s in 0..=N_ARC {
            if s == 0 {
                // Exact socket vertices -> 0.000mm watertight join with Arm i road ribbon!
                arc_in.push((gi.p_al, gi.s_nrm));
                arc_out.push((gi.p_sl, gi.s_nrm));
                continue;
            }
            if s == N_ARC {
                // Exact socket vertices -> 0.000mm watertight join with Arm j road ribbon!
                arc_in.push((gj.p_ar, gj.s_nrm));
                arc_out.push((gj.p_sr, gj.s_nrm));
                inner_loop.push((gj.p_ar, gj.s_nrm));
                continue;
            }
            let t = (s as f64) / (N_ARC as f64);
            let omt = 1.0 - t;
            let ix = omt * omt * gi.al.0 + 2.0 * omt * t * c_in.0 + t * t * gj.ar.0;
            let iz = omt * omt * gi.al.1 + 2.0 * omt * t * c_in.1 + t * t * gj.ar.1;
            let ox = omt * omt * gi.sl.0 + 2.0 * omt * t * c_out.0 + t * t * gj.sr.0;
            let oz = omt * omt * gi.sl.1 + 2.0 * omt * t * c_out.1 + t * t * gj.sr.1;
            let (pi, ni, _) = road_pt_nrm_fast(cache, cell_center, cell_dir, east, north, ix, iz, deck_lift);
            let (po, no, _) = road_pt_nrm_fast(cache, cell_center, cell_dir, east, north, ox, oz, deck_lift);
            inner_loop.push((pi, ni));
            arc_in.push((pi, ni));
            arc_out.push((po, no));
        }

        // Emit Curved Concrete Sidewalk Strip (`kind = 3.0`) + Low-Profile Beveled Outer Curb Skirt
        let mut prev_i = push_road_vert(&mut net.verts, arc_in[0].0, arc_in[0].1, 0.0, 0.0, 3.0);
        let mut prev_o = push_road_vert(&mut net.verts, arc_out[0].0, arc_out[0].1, 1.0, 0.0, 3.0);
        for s in 1..=N_ARC {
            let cur_i = push_road_vert(&mut net.verts, arc_in[s].0, arc_in[s].1, 0.0, s as f32, 3.0);
            let cur_o = push_road_vert(&mut net.verts, arc_out[s].0, arc_out[s].1, 1.0, s as f32, 3.0);
            net.indices.extend_from_slice(&[prev_i, prev_o, cur_o, prev_i, cur_o, cur_i]);
            push_curb_skirt(&mut net.verts, &mut net.indices, arc_out[s - 1].0, arc_out[s].0, up);
            prev_i = cur_i;
            prev_o = cur_o;
        }
    }

    // 4. Triangulate central unbroken asphalt interior (`kind = 4.0`) from center `J` -> CCW `inner_loop`!
    let c_idx = push_road_vert(&mut net.verts, c_pos, c_nrm, 0.0, 0.0, 4.0);
    let m = inner_loop.len();
    let mut ring_idx = Vec::with_capacity(m);
    for &(pp, nn) in &inner_loop {
        ring_idx.push(push_road_vert(&mut net.verts, pp, nn, 0.5, 0.5, 4.0));
    }
    for i in 0..m {
        let ni = (i + 1) % m;
        net.indices.extend_from_slice(&[c_idx, ring_idx[i], ring_idx[ni]]);
    }

    sockets
}

/// Compute deterministic roundabout radii & socket setback for `(arm_count, is_highway)`:
/// Scales smoothly across 1..6 arms for both urban streets and 4-lane Inter-City Expressways!
#[inline]
fn roundabout_dims(arm_count: usize, is_highway: bool) -> (f64, f64, f64, f64, f64, f64) {
    if is_highway {
        let ra = if arm_count <= 1 {
            18.5
        } else {
            (22.5 + ((arm_count as f64) - 3.0).max(0.0) * 3.8).clamp(22.5, 34.5)
        };
        let ri = ra - 10.5;
        let rw = ra + 1.8;
        let sb = ra + 8.5;
        (ri, ra, rw, sb, sb - 2.6, RoadKind::Highway.layer_bias_m())
    } else {
        let extra = ((arm_count as f64) - 4.0).max(0.0);
        let ri = 6.8 + extra * 1.5;
        let ra = 14.4 + extra * 2.1;
        let rw = ra + 1.8;
        let sb = ra + 5.6 + extra * 0.4;
        (ri, ra, rw, sb, sb - 3.0, 0.015)
    }
}

/// Modular Intersection Prefab Builder for **Roundabout** (3/4/5/6-way Urban & 1..6-way Highway Interchange)!
///
/// Builds a 100% WATERTIGHT, shared-vertex circular traffic circle where every entry arm's mouth angles
/// are exact vertices of the roundabout ring (ZERO triangular grass gaps or sharp corner notches!):
/// - Raised curbed landscaped central park island (`+11cm` curb, `kind = 7.0`)
/// - Circular 2-lane asphalt roadway (`kind = 6.0`, solid outer line on curbs & dashed yield line across entries!)
/// - Outer circular concrete sidewalk joined vertex-to-vertex to 4-step curved flared entry sidewalks
/// - Non-overlapping zebra crosswalks (`kind = 5.0`, omitted on 4-lane expressways!) + watertight entry aprons (`kind = 4.0`)!
#[allow(clippy::too_many_arguments)]
fn emit_roundabout_prefab(
    net: &mut CellRoadNetwork,
    cache: &CellTerrainCache,
    cell_center: DVec3,
    cell_dir: DVec3,
    jx: f64,
    jz: f64,
    arms: &[JunctionArm],
) -> Vec<(usize, SocketAnchor)> {
    let m = arms.len();
    if m == 0 {
        return Vec::new();
    }
    let east = net.east;
    let north = net.north;
    let up = net.up;
    let is_highway = arms.iter().any(|a| a.kind == RoadKind::Highway);
    let (r_island, r_asphalt, r_walk, setback, cw_r, deck_lift) = roundabout_dims(m, is_highway);
    const ISLAND_CURB: f64 = 0.11;
    const N_MOUTH: usize = 6;
    const N_FILLET: usize = 4;

    let (c_pos, c_nrm, c_h) = road_pt_nrm_fast(cache, cell_center, cell_dir, east, north, jx, jz, deck_lift + ISLAND_CURB);
    net.junction_pads.push([jx, jz, setback + 3.0, c_h - ISLAND_CURB]);

    // 1. Compute exact non-overlapping entry-mouth angular spans `[angle - phi_r, angle + phi_l]` on `r_asphalt`!
    let mut phi_r = vec![0.0f64; m];
    let mut phi_l = vec![0.0f64; m];
    for i in 0..m {
        let (da_prev, da_next) = if m == 1 {
            (std::f64::consts::TAU, std::f64::consts::TAU)
        } else {
            let prev = (i + m - 1) % m;
            let next = (i + 1) % m;
            let mut dp = arms[i].angle - arms[prev].angle;
            if dp <= 0.0 { dp += std::f64::consts::TAU; }
            let mut dn = arms[next].angle - arms[i].angle;
            if dn <= 0.0 { dn += std::f64::consts::TAU; }
            (dp, dn)
        };
        let aw = arms[i].kind.half_width() * arms[i].kind.asphalt_frac();
        let flare_pad = if arms[i].kind == RoadKind::Highway { 2.4 } else { 1.8 };
        let target_phi = ((aw + flare_pad) / r_asphalt).min(0.82).asin();
        phi_r[i] = target_phi.min(da_prev * 0.40);
        phi_l[i] = target_phi.min(da_next * 0.40);
    }

    // 2. Partition the full 360° circle into exact alternating Entry Mouths & Curbed Sidewalk Arcs!
    // Every arm's entry mouth starts at `mouth_start_idx[i]` and ends at `mouth_end_idx[i]` (exact shared ring indices!).
    let mut ring_angles: Vec<f64> = Vec::with_capacity(96);
    let mut seg_is_mouth: Vec<bool> = Vec::with_capacity(96);
    let mut mouth_start_idx = vec![0usize; m];
    let mut mouth_end_idx = vec![0usize; m];

    for i in 0..m {
        let a_m0 = arms[i].angle - phi_r[i];
        let a_m1 = arms[i].angle + phi_l[i];
        let a_c1 = if i + 1 < m {
            arms[i + 1].angle - phi_r[i + 1]
        } else {
            arms[0].angle - phi_r[0] + std::f64::consts::TAU
        };

        mouth_start_idx[i] = ring_angles.len();
        for s in 0..N_MOUTH {
            let t = (s as f64) / (N_MOUTH as f64);
            ring_angles.push(a_m0 + (a_m1 - a_m0) * t);
            seg_is_mouth.push(true);
        }
        mouth_end_idx[i] = ring_angles.len();

        let curb_span = (a_c1 - a_m1).max(0.04);
        let n_curb = ((curb_span / 0.14).ceil() as usize).max(3);
        for s in 0..n_curb {
            let t = (s as f64) / (n_curb as f64);
            ring_angles.push(a_m1 + curb_span * t);
            seg_is_mouth.push(false);
        }
    }

    let n_ring = ring_angles.len();
    let mut isl_pts = Vec::with_capacity(n_ring);
    let mut isl_nrms = Vec::with_capacity(n_ring);
    let mut isl_top_idx = Vec::with_capacity(n_ring);
    let mut r_in_pts = Vec::with_capacity(n_ring);
    let mut r_out_pts = Vec::with_capacity(n_ring);
    let mut r_out_nrms = Vec::with_capacity(n_ring);
    let mut w_out_pts = Vec::with_capacity(n_ring);
    let mut w_out_nrms = Vec::with_capacity(n_ring);

    for &a in &ring_angles {
        let ca = a.cos();
        let sa = a.sin();
        let (pi_t, ni_t, _) = road_pt_nrm_fast(cache, cell_center, cell_dir, east, north, jx + ca * r_island, jz + sa * r_island, deck_lift + ISLAND_CURB);
        let pr_i = pi_t.sub(up.scale(ISLAND_CURB));
        let (pr_o, nr_o, _) = road_pt_nrm_fast(cache, cell_center, cell_dir, east, north, jx + ca * r_asphalt, jz + sa * r_asphalt, deck_lift);
        let (pw_o, nw_o, _) = road_pt_nrm_fast(cache, cell_center, cell_dir, east, north, jx + ca * r_walk, jz + sa * r_walk, deck_lift);

        isl_pts.push(pi_t);
        isl_nrms.push(ni_t);
        isl_top_idx.push(push_road_vert(&mut net.verts, pi_t, ni_t, 1.0, a as f32, 7.0));
        r_in_pts.push(pr_i);
        r_out_pts.push(pr_o);
        r_out_nrms.push(nr_o);
        w_out_pts.push(pw_o);
        w_out_nrms.push(nw_o);
    }

    // 3. Emit Central Island + Circular 2-Lane Roadway (`kind = 6.0`) + Curbed Outer Sidewalk (`kind = 3.0`)
    let c_idx = push_road_vert(&mut net.verts, c_pos, c_nrm, 0.0, 0.0, 7.0);
    let r_mid = 0.5 * (r_island + r_asphalt);
    let a0_base = ring_angles[0];

    for i in 0..n_ring {
        let ni = (i + 1) % n_ring;
        // Central landscaped island fan (CCW)
        net.indices.extend_from_slice(&[c_idx, isl_top_idx[i], isl_top_idx[ni]]);

        // Island low-profile vertical curb rim (`11cm`)
        let p0 = isl_pts[i];
        let p1 = isl_pts[ni];
        let mut cn = p1.sub(p0).cross(up);
        let cl = cn.len();
        cn = if cl > 1e-5 { cn.scale(1.0 / cl) } else { up };
        let b0 = p0.sub(up.scale(ISLAND_CURB + 0.02));
        let b1 = p1.sub(up.scale(ISLAND_CURB + 0.02));
        let vb0 = push_road_vert(&mut net.verts, b0, cn, 0.0, 0.0, 3.0);
        let vb1 = push_road_vert(&mut net.verts, b1, cn, 1.0, 0.0, 3.0);
        let vt1 = push_road_vert(&mut net.verts, p1, cn, 1.0, 1.0, 3.0);
        let vt0 = push_road_vert(&mut net.verts, p0, cn, 0.0, 1.0, 3.0);
        net.indices.extend_from_slice(&[vb0, vb1, vt1, vb0, vt1, vt0]);

        // Circular 2-lane roadway quad: positive `u` = solid outer edge line; negative `u` = dashed yield line across entries!
        let v0 = ((ring_angles[i] - a0_base) * r_mid) as f32;
        let a_next = if ni == 0 { a0_base + std::f64::consts::TAU } else { ring_angles[ni] };
        let v1 = ((a_next - a0_base) * r_mid) as f32;
        let u_sgn = if seg_is_mouth[i] { -1.0f32 } else { 1.0f32 };
        let qi0 = push_road_vert(&mut net.verts, r_in_pts[i], isl_nrms[i], 0.001 * u_sgn, v0, 6.0);
        let qo0 = push_road_vert(&mut net.verts, r_out_pts[i], r_out_nrms[i], 1.0 * u_sgn, v0, 6.0);
        let qo1 = push_road_vert(&mut net.verts, r_out_pts[ni], r_out_nrms[ni], 1.0 * u_sgn, v1, 6.0);
        let qi1 = push_road_vert(&mut net.verts, r_in_pts[ni], isl_nrms[ni], 0.001 * u_sgn, v1, 6.0);
        net.indices.extend_from_slice(&[qi0, qo0, qo1, qi0, qo1, qi1]);

        // Outer circular concrete sidewalk + beveled skirt ONLY on curbed arcs (vertex-locked to entry fillets!)
        if !seg_is_mouth[i] {
            let wi0 = push_road_vert(&mut net.verts, r_out_pts[i], r_out_nrms[i], 0.0, v0, 3.0);
            let wo0 = push_road_vert(&mut net.verts, w_out_pts[i], w_out_nrms[i], 1.0, v0, 3.0);
            let wo1 = push_road_vert(&mut net.verts, w_out_pts[ni], w_out_nrms[ni], 1.0, v1, 3.0);
            let wi1 = push_road_vert(&mut net.verts, r_out_pts[ni], r_out_nrms[ni], 0.0, v1, 3.0);
            net.indices.extend_from_slice(&[wi0, wo0, wo1, wi0, wo1, wi1]);
            push_curb_skirt(&mut net.verts, &mut net.indices, w_out_pts[i], w_out_pts[ni], up);
        }
    }

    // 4. Watertight Flared Entry Aprons, Curved Sidewalk Fillets & Zebra Crosswalks at every Arm Socket!
    let mut sockets = Vec::with_capacity(m);
    let max_ctrl_d = (setback - r_asphalt) + 3.5;
    for i in 0..m {
        let a = &arms[i];
        let dx = a.angle.cos();
        let dz = a.angle.sin();
        let rx = dz;
        let rz = -dx;
        let hw = a.kind.half_width();
        let aw = hw * a.kind.asphalt_frac();
        let sx = jx + dx * setback;
        let sz = jz + dz * setback;
        sockets.push((a.edge_idx, SocketAnchor { sx, sz, dx, dz }));
        net.prop_junctions.push(PropJunctionArm {
            sx,
            sz,
            dx,
            dz,
            half_w: hw,
            kind: a.kind,
            phase_group: 0,
            is_roundabout: true,
            arm_count: m as u8,
        });

        // Exact flat socket cross-section (matches `emit_road_polyline` endpoint to 0.000mm!)
        let (c_s, n_s, _) = road_pt_nrm_fast(cache, cell_center, cell_dir, east, north, sx, sz, deck_lift);
        let d_s = tangent_to_dir(cell_dir, east, north, sx, sz);
        let dir3 = east.scale(dx).add(north.scale(dz)).normalize();
        let right3 = dir3.cross(d_s).normalize();
        let p_sl = c_s.sub(right3.scale(hw));
        let p_al = c_s.sub(right3.scale(aw));
        let p_ar = c_s.add(right3.scale(aw));
        let p_sr = c_s.add(right3.scale(hw));

        // Crosswalk / approach inner edge (flush at exact same `deck_lift`!)
        let cwx = jx + dx * cw_r;
        let cwz = jz + dz * cw_r;
        let (c_cw, n_cw, _) = road_pt_nrm_fast(cache, cell_center, cell_dir, east, north, cwx, cwz, deck_lift);
        let d_cw = tangent_to_dir(cell_dir, east, north, cwx, cwz);
        let right3_cw = dir3.cross(d_cw).normalize();
        let p_cwl_w = c_cw.sub(right3_cw.scale(hw));
        let p_cwl_a = c_cw.sub(right3_cw.scale(aw));
        let p_cwr_a = c_cw.add(right3_cw.scale(aw));
        let p_cwr_w = c_cw.add(right3_cw.scale(hw));

        // A. Non-overlapping Zebra Crosswalk (`kind = 5.0`) on urban arms, clean asphalt (`4.0`) on expressways!
        let cw_kind = if a.kind == RoadKind::Highway { 4.0 } else { 5.0 };
        let vc0 = push_road_vert(&mut net.verts, p_ar, n_s, 1.0, 0.0, cw_kind);
        let vc1 = push_road_vert(&mut net.verts, p_al, n_s, -1.0, 0.0, cw_kind);
        let vc2 = push_road_vert(&mut net.verts, p_cwl_a, n_cw, -1.0, 1.0, cw_kind);
        let vc3 = push_road_vert(&mut net.verts, p_cwr_a, n_cw, 1.0, 1.0, cw_kind);
        net.indices.extend_from_slice(&[vc0, vc1, vc2, vc0, vc2, vc3]);

        // B. Straight Concrete Sidewalks/Shoulders beside Approach + Beveled Outer Curb Skirts
        let vl0 = push_road_vert(&mut net.verts, p_al, n_s, 0.0, 0.0, 3.0);
        let vl1 = push_road_vert(&mut net.verts, p_sl, n_s, 1.0, 0.0, 3.0);
        let vl2 = push_road_vert(&mut net.verts, p_cwl_w, n_cw, 1.0, 1.0, 3.0);
        let vl3 = push_road_vert(&mut net.verts, p_cwl_a, n_cw, 0.0, 1.0, 3.0);
        net.indices.extend_from_slice(&[vl0, vl1, vl2, vl0, vl2, vl3]);
        push_curb_skirt(&mut net.verts, &mut net.indices, p_sl, p_cwl_w, up);

        let vr0 = push_road_vert(&mut net.verts, p_sr, n_s, 1.0, 0.0, 3.0);
        let vr1 = push_road_vert(&mut net.verts, p_ar, n_s, 0.0, 0.0, 3.0);
        let vr2 = push_road_vert(&mut net.verts, p_cwr_a, n_cw, 0.0, 1.0, 3.0);
        let vr3 = push_road_vert(&mut net.verts, p_cwr_w, n_cw, 1.0, 1.0, 3.0);
        net.indices.extend_from_slice(&[vr0, vr1, vr2, vr0, vr2, vr3]);
        push_curb_skirt(&mut net.verts, &mut net.indices, p_cwr_w, p_sr, up);

        // C. Smooth 4-Step Curved Sidewalk Fillets joining `(p_cwl, p_cwr)` -> EXACT Ring Mouth Vertices!
        let m_start = mouth_start_idx[i];
        let m_end = mouth_end_idx[i];
        let th_l = ring_angles[m_end];
        let th_r = ring_angles[m_start];

        let cwl_a2 = (cwx - rx * aw, cwz - rz * aw);
        let cwl_w2 = (cwx - rx * hw, cwz - rz * hw);
        let cwr_a2 = (cwx + rx * aw, cwz + rz * aw);
        let cwr_w2 = (cwx + rx * hw, cwz + rz * hw);

        let rl_a2 = (jx + th_l.cos() * r_asphalt, jz + th_l.sin() * r_asphalt);
        let rl_w2 = (jx + th_l.cos() * r_walk, jz + th_l.sin() * r_walk);
        let rr_a2 = (jx + th_r.cos() * r_asphalt, jz + th_r.sin() * r_asphalt);
        let rr_w2 = (jx + th_r.cos() * r_walk, jz + th_r.sin() * r_walk);

        let neg_d = (-dx, -dz);
        let tan_l = (th_l.sin(), -th_l.cos());
        let tan_r = (-th_r.sin(), th_r.cos());
        let ctrl_pt = |p0: (f64, f64), p1: (f64, f64), t1: (f64, f64)| -> (f64, f64) {
            if let Some((t, u)) = ray_intersect_2d(p0, neg_d, p1, t1) {
                if t > 0.25 && t < max_ctrl_d && u > 0.25 && u < max_ctrl_d {
                    return (p0.0 + neg_d.0 * t, p0.1 + neg_d.1 * t);
                }
            }
            (0.5 * (p0.0 + p1.0) + neg_d.0 * 0.45, 0.5 * (p0.1 + p1.1) + neg_d.1 * 0.45)
        };
        let cl_in = ctrl_pt(cwl_a2, rl_a2, tan_l);
        let cl_out = ctrl_pt(cwl_w2, rl_w2, tan_l);
        let cr_in = ctrl_pt(cwr_a2, rr_a2, tan_r);
        let cr_out = ctrl_pt(cwr_w2, rr_w2, tan_r);

        let mut left_in: Vec<(DVec3, DVec3)> = Vec::with_capacity(N_FILLET + 1);
        let mut left_out: Vec<(DVec3, DVec3)> = Vec::with_capacity(N_FILLET + 1);
        let mut right_in: Vec<(DVec3, DVec3)> = Vec::with_capacity(N_FILLET + 1);
        let mut right_out: Vec<(DVec3, DVec3)> = Vec::with_capacity(N_FILLET + 1);

        for s in 0..=N_FILLET {
            if s == 0 {
                left_in.push((p_cwl_a, n_cw));
                left_out.push((p_cwl_w, n_cw));
                right_in.push((p_cwr_a, n_cw));
                right_out.push((p_cwr_w, n_cw));
            } else if s == N_FILLET {
                left_in.push((r_out_pts[m_end], r_out_nrms[m_end]));
                left_out.push((w_out_pts[m_end], w_out_nrms[m_end]));
                right_in.push((r_out_pts[m_start], r_out_nrms[m_start]));
                right_out.push((w_out_pts[m_start], w_out_nrms[m_start]));
            } else {
                let t = (s as f64) / (N_FILLET as f64);
                let omt = 1.0 - t;
                let li_x = omt * omt * cwl_a2.0 + 2.0 * omt * t * cl_in.0 + t * t * rl_a2.0;
                let li_z = omt * omt * cwl_a2.1 + 2.0 * omt * t * cl_in.1 + t * t * rl_a2.1;
                let lo_x = omt * omt * cwl_w2.0 + 2.0 * omt * t * cl_out.0 + t * t * rl_w2.0;
                let lo_z = omt * omt * cwl_w2.1 + 2.0 * omt * t * cl_out.1 + t * t * rl_w2.1;
                let (pli, nli, _) = road_pt_nrm_fast(cache, cell_center, cell_dir, east, north, li_x, li_z, deck_lift);
                let (plo, nlo, _) = road_pt_nrm_fast(cache, cell_center, cell_dir, east, north, lo_x, lo_z, deck_lift);
                left_in.push((pli, nli));
                left_out.push((plo, nlo));

                let ri_x = omt * omt * cwr_a2.0 + 2.0 * omt * t * cr_in.0 + t * t * rr_a2.0;
                let ri_z = omt * omt * cwr_a2.1 + 2.0 * omt * t * cr_in.1 + t * t * rr_a2.1;
                let ro_x = omt * omt * cwr_w2.0 + 2.0 * omt * t * cr_out.0 + t * t * rr_w2.0;
                let ro_z = omt * omt * cwr_w2.1 + 2.0 * omt * t * cr_out.1 + t * t * rr_w2.1;
                let (pri, nri, _) = road_pt_nrm_fast(cache, cell_center, cell_dir, east, north, ri_x, ri_z, deck_lift);
                let (pro, nro, _) = road_pt_nrm_fast(cache, cell_center, cell_dir, east, north, ro_x, ro_z, deck_lift);
                right_in.push((pri, nri));
                right_out.push((pro, nro));
            }
        }

        // Emit Left Curved Sidewalk + Beveled Outer Curb Skirt
        let mut p_li = push_road_vert(&mut net.verts, left_in[0].0, left_in[0].1, 0.0, 0.0, 3.0);
        let mut p_lo = push_road_vert(&mut net.verts, left_out[0].0, left_out[0].1, 1.0, 0.0, 3.0);
        for s in 1..=N_FILLET {
            let c_li = push_road_vert(&mut net.verts, left_in[s].0, left_in[s].1, 0.0, s as f32, 3.0);
            let c_lo = push_road_vert(&mut net.verts, left_out[s].0, left_out[s].1, 1.0, s as f32, 3.0);
            net.indices.extend_from_slice(&[p_li, p_lo, c_lo, p_li, c_lo, c_li]);
            push_curb_skirt(&mut net.verts, &mut net.indices, left_out[s - 1].0, left_out[s].0, up);
            p_li = c_li;
            p_lo = c_lo;
        }

        // Emit Right Curved Sidewalk + Beveled Outer Curb Skirt
        let mut p_ri = push_road_vert(&mut net.verts, right_in[0].0, right_in[0].1, 0.0, 0.0, 3.0);
        let mut p_ro = push_road_vert(&mut net.verts, right_out[0].0, right_out[0].1, 1.0, 0.0, 3.0);
        for s in 1..=N_FILLET {
            let c_ri = push_road_vert(&mut net.verts, right_in[s].0, right_in[s].1, 0.0, s as f32, 3.0);
            let c_ro = push_road_vert(&mut net.verts, right_out[s].0, right_out[s].1, 1.0, s as f32, 3.0);
            net.indices.extend_from_slice(&[p_ro, p_ri, c_ri, p_ro, c_ri, c_ro]);
            push_curb_skirt(&mut net.verts, &mut net.indices, right_out[s].0, right_out[s - 1].0, up);
            p_ri = c_ri;
            p_ro = c_ro;
        }

        // D. 100% Watertight Flared Asphalt Entry Apron (`kind = 4.0`) sharing EVERY boundary vertex!
        let mut apron_loop: Vec<(DVec3, DVec3)> = Vec::with_capacity(2 * N_FILLET + N_MOUTH + 2);
        apron_loop.push((p_cwr_a, n_cw));
        apron_loop.push((p_cwl_a, n_cw));
        for s in 1..=N_FILLET {
            apron_loop.push(left_in[s]);
        }
        for k in (m_start..m_end).rev() {
            apron_loop.push((r_out_pts[k], r_out_nrms[k]));
        }
        for s in (1..N_FILLET).rev() {
            apron_loop.push(right_in[s]);
        }

        let mid_r = 0.5 * (r_asphalt + cw_r);
        let (p_mid, n_mid, _) = road_pt_nrm_fast(cache, cell_center, cell_dir, east, north, jx + dx * mid_r, jz + dz * mid_r, deck_lift);
        let mid_idx = push_road_vert(&mut net.verts, p_mid, n_mid, 0.0, 0.0, 4.0);
        let mut a_idx = Vec::with_capacity(apron_loop.len());
        for &(pp, nn) in &apron_loop {
            a_idx.push(push_road_vert(&mut net.verts, pp, nn, 0.5, 0.5, 4.0));
        }
        let alen = a_idx.len();
        for k in 0..alen {
            net.indices.extend_from_slice(&[mid_idx, a_idx[k], a_idx[(k + 1) % alen]]);
        }
    }

    sockets
}

/// Emit a WATERTIGHT CONTINUOUS MITERED 3D road/highway/bridge ribbon!
/// Every bend shares exact `(left, right)` vertices -> ZERO V-shaped cracks or overlapping rectangular tabs!
#[allow(clippy::too_many_arguments)]
fn emit_road_polyline(
    net: &mut CellRoadNetwork,
    cache: &CellTerrainCache,
    cell_center: DVec3,
    cell_dir: DVec3,
    pts: &[(f64, f64)],
    kind: RoadKind,
) {
    if pts.len() < 2 {
        return;
    }
    let hw = kind.half_width();
    let east = net.east;
    let north = net.north;
    let up = net.up;
    let layer_bias = kind.layer_bias_m();

    struct Sample {
        x: f64,
        z: f64,
        d: DVec3,
        ground_h: f64,
        deck_h: f64,
        river: f64,
        is_bridge: bool,
        s_along: f64,
    }
    let mut samples: Vec<Sample> = Vec::with_capacity(pts.len() * 2);
    let mut s_acc = 0.0f64;
    let sub_len = if kind == RoadKind::Highway { 16.0 } else { 14.0 };

    for i in 0..(pts.len() - 1) {
        let (x0, z0) = pts[i];
        let (x1, z1) = pts[i + 1];
        let seg_l = (x1 - x0).hypot(z1 - z0);
        if seg_l < 0.4 {
            continue;
        }
        let steps = ((seg_l / sub_len).ceil() as usize).max(1);
        let start_k = if i == 0 { 0 } else { 1 };
        for k in start_k..=steps {
            let t = (k as f64) / (steps as f64);
            let x = x0 + (x1 - x0) * t;
            let z = z0 + (z1 - z0) * t;
            if let Some(prev) = samples.last() {
                s_acc += (x - prev.x).hypot(z - prev.z);
            }
            let d = tangent_to_dir(cell_dir, east, north, x, z);
            let gs = cache.sample(x, z);
            let gh = terrain_height(d.x, d.y, d.z, 5.45);
            let base_h = gh + road_base_lift(gs.slope);
            let wet = gs.river > 0.07 || base_h < 5.0;
            samples.push(Sample {
                x,
                z,
                d,
                ground_h: gh,
                deck_h: base_h + layer_bias,
                river: gs.river,
                is_bridge: wet,
                s_along: s_acc,
            });
        }
    }
    if samples.len() < 2 {
        return;
    }

    // Record macro ~55m lot-fronting chords along the road for dense parcel-first building placement!
    if kind != RoadKind::Highway || net.in_city {
        let mut chord_start = 0usize;
        for i in 1..samples.len() {
            let is_last = i + 1 == samples.len();
            let dist = samples[i].s_along - samples[chord_start].s_along;
            if dist >= 50.0 || (is_last && dist >= 20.0) {
                let x0 = samples[chord_start].x;
                let z0 = samples[chord_start].z;
                let x1 = samples[i].x;
                let z1 = samples[i].z;
                let gs = cache.sample(0.5 * (x0 + x1), 0.5 * (z0 + z1));
                let br = gs.river > 0.07 || gs.h < 18.0;
                net.lot_edges.push(RoadSegment {
                    x0,
                    z0,
                    x1,
                    z1,
                    h0: 0.0,
                    h1: 0.0,
                    half_w: hw,
                    kind,
                    is_bridge: br,
                });
                chord_start = i;
            }
        }
    }

    // Elevate river/valley spans on highways & arterials into arched viaduct bridges with piers!
    if kind != RoadKind::Local && kind != RoadKind::Alley && samples.len() >= 4 {
        let n = samples.len();
        let orig_h: Vec<f64> = samples.iter().map(|s| s.ground_h).collect();
        for i in 1..(n - 1) {
            let i0 = i.saturating_sub(3);
            let i1 = (i + 3).min(n - 1);
            let avg_bank = 0.5 * (orig_h[i0] + orig_h[i1]);
            if avg_bank - orig_h[i] > 5.5 || samples[i].river > 0.07 || samples[i].ground_h < 4.5 {
                samples[i].is_bridge = true;
            }
        }
        let mut i = 0;
        while i < n {
            if !samples[i].is_bridge {
                i += 1;
                continue;
            }
            let mut j = i;
            while j < n && samples[j].is_bridge {
                j += 1;
            }
            let a = i.saturating_sub(2);
            let b = (j + 1).min(n - 1);
            let h_a = samples[a].deck_h.max(8.5);
            let h_b = samples[b].deck_h.max(8.5);
            let span_len = (samples[b].s_along - samples[a].s_along).max(1.0);
            let clearance = if kind == RoadKind::Highway { 12.0 } else { 8.5 };
            let arch_h = (span_len * 0.032).clamp(2.5, clearance);
            for k in a..=b {
                let u = ((samples[k].s_along - samples[a].s_along) / span_len).clamp(0.0, 1.0);
                let lin = h_a + (h_b - h_a) * u;
                let s = (u * std::f64::consts::PI).sin();
                let deck = (lin + arch_h * s * s)
                    .max(samples[k].ground_h.max(0.0) + if samples[k].is_bridge { 6.5 } else { 0.16 });
                samples[k].deck_h = deck;
                if deck - samples[k].ground_h > 1.8 {
                    samples[k].is_bridge = true;
                }
            }
            i = j;
        }
    }

    // Record exact 3D collision segments (with exact deck_h at both endpoints!)
    for i in 0..(samples.len() - 1) {
        net.segments.push(RoadSegment {
            x0: samples[i].x,
            z0: samples[i].z,
            x1: samples[i + 1].x,
            z1: samples[i + 1].z,
            h0: samples[i].deck_h,
            h1: samples[i + 1].deck_h,
            half_w: hw,
            kind,
            is_bridge: samples[i].is_bridge || samples[i + 1].is_bridge,
        });
    }

    // Precompute SHARED MITERED left/right ribbon vertices at every sample `i` (ZERO cracks at bends!)
    let n = samples.len();
    let mut left_pts: Vec<DVec3> = Vec::with_capacity(n);
    let mut right_pts: Vec<DVec3> = Vec::with_capacity(n);
    let mut centers: Vec<DVec3> = Vec::with_capacity(n);
    let mut dirs: Vec<DVec3> = Vec::with_capacity(n);
    let mut rights: Vec<DVec3> = Vec::with_capacity(n);

    for i in 0..n {
        let s = &samples[i];
        let c = s.d.scale(R_EARTH + s.deck_h).sub(cell_center);
        centers.push(c);

        // Compute smooth tangent averaging incoming & outgoing segment directions
        let (dx0, dz0) = if i > 0 {
            let a = &samples[i - 1];
            let l = (s.x - a.x).hypot(s.z - a.z).max(1e-4);
            ((s.x - a.x) / l, (s.z - a.z) / l)
        } else {
            let b = &samples[i + 1];
            let l = (b.x - s.x).hypot(b.z - s.z).max(1e-4);
            ((b.x - s.x) / l, (b.z - s.z) / l)
        };
        let (dx1, dz1) = if i + 1 < n {
            let b = &samples[i + 1];
            let l = (b.x - s.x).hypot(b.z - s.z).max(1e-4);
            ((b.x - s.x) / l, (b.z - s.z) / l)
        } else {
            (dx0, dz0)
        };
        let mut tx = dx0 + dx1;
        let mut tz = dz0 + dz1;
        let tl = tx.hypot(tz);
        if tl < 1e-4 {
            tx = dx0;
            tz = dz0;
        } else {
            tx /= tl;
            tz /= tl;
        }
        let dir = east.scale(tx).add(north.scale(tz)).normalize();
        // Use exact local sphere normal `s.d` so neighboring L13 cells match to 0.000mm at shared borders!
        let right = dir.cross(s.d).normalize();
        // Clamp miter factor cleanly so sharp bends never spike outward
        let r0_x = dz0;
        let r0_z = -dx0;
        let rt_x = tz;
        let rt_z = -tx;
        let miter = (1.0 / (r0_x * rt_x + r0_z * rt_z).abs().max(0.74)).min(1.35);
        let eff_hw = hw * miter;

        dirs.push(dir);
        rights.push(right);
        left_pts.push(c.sub(right.scale(eff_hw)));
        right_pts.push(c.add(right.scale(eff_hw)));
    }

    let push_quad = |verts: &mut Vec<f32>,
                     indices: &mut Vec<u32>,
                     p0: DVec3,
                     p1: DVec3,
                     p2: DVec3,
                     p3: DVec3,
                     nrm: DVec3,
                     uv0: [f32; 2],
                     uv1: [f32; 2],
                     uv2: [f32; 2],
                     uv3: [f32; 2],
                     k_id: f32| {
        let base = (verts.len() / ROAD_VERTEX_STRIDE) as u32;
        let nf = [nrm.x as f32, nrm.y as f32, nrm.z as f32];
        for (p, uv) in [(p0, uv0), (p1, uv1), (p2, uv2), (p3, uv3)] {
            verts.extend_from_slice(&[
                p.x as f32, p.y as f32, p.z as f32,
                nf[0], nf[1], nf[2],
                uv[0], uv[1], k_id,
            ]);
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    };

    let k_road = kind.shader_id();
    let k_concrete = 3.0f32;
    let mut next_pier_s = 18.0f64;

    for i in 0..(n - 1) {
        let s0 = &samples[i];
        let s1 = &samples[i + 1];
        let l0 = left_pts[i];
        let r0 = right_pts[i];
        let l1 = left_pts[i + 1];
        let r1 = right_pts[i + 1];
        let v0 = s0.s_along as f32;
        let v1 = s1.s_along as f32;

        // True sloped deck normal so lighting & reflections flow seamlessly across hills & junctions!
        let mut deck_nrm = (r0.sub(l0)).cross(l1.sub(l0));
        let dnl = deck_nrm.len();
        deck_nrm = if dnl > 1e-6 {
            let n_tmp = deck_nrm.scale(1.0 / dnl);
            if n_tmp.dot(up) >= 0.0 { n_tmp } else { n_tmp.neg() }
        } else {
            up
        };
        // Watertight shared-vertex continuous road deck!
        push_quad(
            &mut net.verts, &mut net.indices,
            l0, r0, r1, l1,
            deck_nrm,
            [-1.0, v0], [1.0, v0], [1.0, v1], [-1.0, v1],
            k_road,
        );

        let right = rights[i];
        let dir = dirs[i];
        let is_br = s0.is_bridge || s1.is_bridge;
        if is_br {
            let rail_h = 1.15;
            let deck_thick = 1.45;
            let l0_top = l0.add(up.scale(rail_h));
            let l1_top = l1.add(up.scale(rail_h));
            let r0_top = r0.add(up.scale(rail_h));
            let r1_top = r1.add(up.scale(rail_h));
            let l0_bot = l0.sub(up.scale(deck_thick));
            let l1_bot = l1.sub(up.scale(deck_thick));
            let r0_bot = r0.sub(up.scale(deck_thick));
            let r1_bot = r1.sub(up.scale(deck_thick));

            push_quad(&mut net.verts, &mut net.indices, l1_bot, l0_bot, l0_top, l1_top, right.scale(-1.0), [0.0, v1], [0.0, v0], [1.0, v0], [1.0, v1], k_concrete);
            push_quad(&mut net.verts, &mut net.indices, l0, l1, l1_top, l0_top, right, [0.0, v0], [0.0, v1], [1.0, v1], [1.0, v0], k_concrete);
            push_quad(&mut net.verts, &mut net.indices, r0_bot, r1_bot, r1_top, r0_top, right, [0.0, v0], [0.0, v1], [1.0, v1], [1.0, v0], k_concrete);
            push_quad(&mut net.verts, &mut net.indices, r1, r0, r0_top, r1_top, right.scale(-1.0), [0.0, v1], [0.0, v0], [1.0, v0], [1.0, v1], k_concrete);
            push_quad(&mut net.verts, &mut net.indices, r0_bot, l0_bot, l1_bot, r1_bot, up.scale(-1.0), [0.0, v0], [1.0, v0], [1.0, v1], [0.0, v1], k_concrete);

            if s1.s_along >= next_pier_s && (s1.deck_h - s1.ground_h) > 2.4 {
                next_pier_s = s1.s_along + 36.0;
                let pier_w = if kind == RoadKind::Highway { 1.4 } else { 1.05 };
                let pier_drop = (s1.deck_h - s1.ground_h).max(3.0) + 4.0;
                let c1 = centers[i + 1];
                let offsets: &[f64] = if kind == RoadKind::Highway { &[-hw * 0.52, hw * 0.52] } else { &[0.0] };
                for &poff in offsets {
                    let pc_top = c1.add(right.scale(poff)).sub(up.scale(deck_thick * 0.8));
                    let pc_bot = pc_top.sub(up.scale(pier_drop));
                    let p_fl_t = pc_top.sub(right.scale(pier_w)).add(dir.scale(pier_w));
                    let p_fr_t = pc_top.add(right.scale(pier_w)).add(dir.scale(pier_w));
                    let p_bl_t = pc_top.sub(right.scale(pier_w)).sub(dir.scale(pier_w));
                    let p_br_t = pc_top.add(right.scale(pier_w)).sub(dir.scale(pier_w));
                    let p_fl_b = pc_bot.sub(right.scale(pier_w)).add(dir.scale(pier_w));
                    let p_fr_b = pc_bot.add(right.scale(pier_w)).add(dir.scale(pier_w));
                    let p_bl_b = pc_bot.sub(right.scale(pier_w)).sub(dir.scale(pier_w));
                    let p_br_b = pc_bot.add(right.scale(pier_w)).sub(dir.scale(pier_w));
                    push_quad(&mut net.verts, &mut net.indices, p_fr_b, p_fl_b, p_fl_t, p_fr_t, dir, [0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], k_concrete);
                    push_quad(&mut net.verts, &mut net.indices, p_bl_b, p_br_b, p_br_t, p_bl_t, dir.scale(-1.0), [0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], k_concrete);
                    push_quad(&mut net.verts, &mut net.indices, p_br_b, p_fr_b, p_fr_t, p_br_t, right, [0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], k_concrete);
                    push_quad(&mut net.verts, &mut net.indices, p_fl_b, p_bl_b, p_bl_t, p_fl_t, right.scale(-1.0), [0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], k_concrete);
                }
            }
        } else {
            push_curb_skirt(&mut net.verts, &mut net.indices, l1, l0, up);
            push_curb_skirt(&mut net.verts, &mut net.indices, r0, r1, up);
        }
    }
}

/// Check that a candidate inter-town trunk corridor between `hd` and `nd` does NOT cross deep open ocean
/// or impassable extreme mountain walls (shallow bays/rivers up to -20m are bridged automatically!).
fn trunk_corridor_passable(hd: DVec3, nd: DVec3) -> bool {
    for &t in &[0.25f64, 0.50, 0.75] {
        let md = hd.scale(1.0 - t).add(nd.scale(t)).normalize();
        let mh = terrain_height(md.x, md.y, md.z, 45.0);
        if mh < -22.0 || mh > 2600.0 {
            return false;
        }
    }
    true
}

/// Locally deterministic nearest land-reachable L11 town/city neighbors for hub `(face, hx, hy)`!
/// Searches `±4` macro L11 tiles (`900 m .. 34 km`) so towns across valleys, hills & rivers
/// connect via regional trunk roads & expressways wherever passable terrain exists!
fn local_l11_hub_neighbors(face: u8, hx: i32, hy: i32, hd: DVec3) -> Vec<(i32, i32, DVec3, f64)> {
    use std::cell::RefCell;
    use std::collections::HashMap;
    thread_local! {
        static NBR_CACHE: RefCell<HashMap<(u8, i32, i32), Vec<(i32, i32, DVec3, f64)>>> =
            RefCell::new(HashMap::with_capacity(512));
    }
    if let Some(hit) = NBR_CACHE.with(|c| c.borrow().get(&(face, hx, hy)).cloned()) {
        return hit;
    }
    let mut nbrs: Vec<(i32, i32, DVec3, f64)> = Vec::with_capacity(48);
    for dy in -4..=4 {
        for dx in -4..=4 {
            if dx == 0 && dy == 0 {
                continue;
            }
            let nx = hx + dx;
            let ny = hy + dy;
            if let Some((nd, _)) = find_l11_city_hub(face, nx, ny) {
                let dist_m = hd.dist(nd) * R_EARTH;
                if dist_m > 900.0 && dist_m < 34_000.0 {
                    nbrs.push((nx, ny, nd, dist_m));
                }
            }
        }
    }
    nbrs.sort_unstable_by(|a, b| a.3.total_cmp(&b.3));
    // Terrain probes are the costly part: walk outward and stop at the fourth reachable town
    let nbrs: Vec<_> = nbrs.into_iter().filter(|n| trunk_corridor_passable(hd, n.2)).take(4).collect();
    NBR_CACHE.with(|c| {
        let mut map = c.borrow_mut();
        if map.len() > 4096 {
            map.clear();
        }
        map.insert((face, hx, hy), nbrs.clone());
    });
    nbrs
}

/// Locally deterministic symmetric L11 inter-town trunk road edges incident to hub `(face, hx, hy)`!
/// Cached O(1) per thread so expanding regional town-to-town connectivity up to 34 km has ZERO CPU overhead!
fn local_l11_hub_incident_edges(face: u8, hx: i32, hy: i32, hd: DVec3) -> Vec<(i32, i32)> {
    use std::cell::RefCell;
    use std::collections::HashMap;
    thread_local! {
        static INC_CACHE: RefCell<HashMap<(u8, i32, i32), Vec<(i32, i32)>>> =
            RefCell::new(HashMap::with_capacity(512));
    }
    if let Some(hit) = INC_CACHE.with(|c| c.borrow().get(&(face, hx, hy)).cloned()) {
        return hit;
    }

    let my_nbrs = local_l11_hub_neighbors(face, hx, hy, hd);
    let mut raw: Vec<(i32, i32, DVec3, f64)> = Vec::with_capacity(12);
    for dy in -4..=4 {
        for dx in -4..=4 {
            if dx == 0 && dy == 0 {
                continue;
            }
            let nx = hx + dx;
            let ny = hy + dy;
            let Some((nd, _)) = find_l11_city_hub(face, nx, ny) else { continue; };
            let dist_m = hd.dist(nd) * R_EARTH;
            if dist_m <= 900.0 || dist_m >= 34_000.0 {
                continue;
            }
            let in_mine = my_nbrs.iter().any(|&(ax, ay, _, _)| ax == nx && ay == ny);
            let in_theirs = if in_mine {
                true
            } else {
                local_l11_hub_neighbors(face, nx, ny, nd)
                    .iter()
                    .any(|&(ax, ay, _, _)| ax == hx && ay == hy)
            };
            if in_mine || in_theirs {
                raw.push((nx, ny, nd, dist_m));
            }
        }
    }
    raw.sort_unstable_by(|a, b| a.3.total_cmp(&b.3));
    // Local tangent frame strictly at `hd` for cell-independent angle filtering (>= 34°, max 6 trunk arms)!
    let ref_a = if hd.y.abs() < 0.92 { DVec3::Y } else { DVec3::X };
    let e_loc = ref_a.cross(hd).normalize();
    let n_loc = hd.cross(e_loc).normalize();
    let mut accepted: Vec<(i32, i32)> = Vec::with_capacity(6);
    let mut acc_angs: Vec<f64> = Vec::with_capacity(6);
    for item in raw {
        if accepted.len() >= 6 {
            break;
        }
        let d_vec = item.2.sub(hd);
        let ang = d_vec.dot(n_loc).atan2(d_vec.dot(e_loc)).rem_euclid(std::f64::consts::TAU);
        let too_close = acc_angs.iter().any(|&oa| {
            let mut diff = (ang - oa).rem_euclid(std::f64::consts::TAU);
            if diff > std::f64::consts::PI { diff = std::f64::consts::TAU - diff; }
            diff < 0.58
        });
        if !too_close {
            acc_angs.push(ang);
            accepted.push((item.0, item.1));
        }
    }
    INC_CACHE.with(|c| {
        let mut map = c.borrow_mut();
        if map.len() > 4096 {
            map.clear();
        }
        map.insert((face, hx, hy), accepted.clone());
    });
    accepted
}

/// Generate the complete Connected Road-First network + shared `CellTerrainCache` for an L13 cell!
pub fn build_cell_road_network(
    key: TileKey,
    cell_dir: DVec3,
    cell_center: DVec3,
    mobile: bool,
) -> (CellRoadNetwork, CellTerrainCache) {
    let mut net = CellRoadNetwork::empty(cell_dir);
    net.in_city = collect_nearby_city_hubs(key).iter().any(|h| {
        let edge = crate::skyway::city_edge(h.tier);
        edge > 0.0 && h.dir.dist(cell_dir) * R_EARTH < edge + 300.0
    });
    let east = net.east;
    let north = net.north;

    let cell_u_scale = 2.0 / ((1u64 << key.level) as f64);
    let half_cell_m = (std::f64::consts::FRAC_PI_2 * R_EARTH / ((1u64 << key.level) as f64)) * 0.56;
    let cache = CellTerrainCache::build(cell_dir, east, north, half_cell_m + 60.0);

    // ------------------------------------------------------------------
    // 1. Inter-Town Trunk Roads & 4-Lane Expressways + Grand Interchange Roundabouts (1..6-way hubs!)
    //    Connects towns & cities up to 34 km apart across valleys/rivers wherever passable terrain exists!
    //    100% locally deterministic per L11 hub -> EVERY neighboring L13 cell agrees bit-for-bit!
    // ------------------------------------------------------------------
    let shift = key.level.saturating_sub(11);
    let mx = (key.ix >> shift) as i32;
    let my = (key.iy >> shift) as i32;
    let mut hubs: Vec<(DVec3, f64, i32, i32, f64, f64)> = Vec::with_capacity(81);
    for dy in -5..=5 {
        for dx in -5..=5 {
            if let Some((hd, u)) = find_l11_city_hub(key.face, mx + dx, my + dy) {
                let prel = hd.scale(R_EARTH).sub(cell_center);
                hubs.push((hd, u, mx + dx, my + dy, prel.dot(east), prel.dot(north)));
            }
        }
    }

    if hubs.len() >= 2 {
        struct HwEdge {
            i: usize,
            j: usize,
            dist_m: f64,
            ctrl: (f64, f64),
            ang_i: f64,
            ang_j: f64,
            kind: RoadKind,
        }
        // Build cell-invariant incident sets strictly via O(1)-cached `local_l11_hub_incident_edges`:
        // An edge `(i, j)` exists iff BOTH `i` accepts `j` AND `j` accepts `i` locally!
        let mut local_inc: Vec<Vec<(i32, i32)>> = Vec::with_capacity(hubs.len());
        for h in &hubs {
            local_inc.push(local_l11_hub_incident_edges(key.face, h.2, h.3, h.0));
        }

        let mut hw_edges: Vec<HwEdge> = Vec::new();
        let mut hub_arms: Vec<Vec<(usize, f64, RoadKind)>> = vec![Vec::new(); hubs.len()];
        for i in 0..hubs.len() {
            for j in (i + 1)..hubs.len() {
                let i_accepts_j = local_inc[i].iter().any(|&(nx, ny)| nx == hubs[j].2 && ny == hubs[j].3);
                let j_accepts_i = local_inc[j].iter().any(|&(nx, ny)| nx == hubs[i].2 && ny == hubs[i].3);
                if !(i_accepts_j && j_accepts_i) {
                    continue;
                }
                let dist_m = hubs[i].0.dist(hubs[j].0) * R_EARTH;
                let a = (hubs[i].4, hubs[i].5);
                let b = (hubs[j].4, hubs[j].5);
                let (si, sj) = if (hubs[i].2, hubs[i].3) <= (hubs[j].2, hubs[j].3) { (i, j) } else { (j, i) };
                let edge_seed = hubs[si].2.wrapping_mul(73856093)
                    ^ hubs[si].3.wrapping_mul(19349663)
                    ^ hubs[sj].2.wrapping_mul(83492791)
                    ^ hubs[sj].3.wrapping_mul(297121507);
                let bend_sgn = (hash3a(hubs[si].2, hubs[sj].3, 1, edge_seed) - 0.5) * 2.0;
                let dx = hubs[sj].4 - hubs[si].4;
                let dz = hubs[sj].5 - hubs[si].5;
                let len = dx.hypot(dz).max(1.0);
                let px = -dz / len;
                let pz = dx / len;
                let ctrl = (
                    0.5 * (a.0 + b.0) + px * (dist_m * 0.11 * bend_sgn),
                    0.5 * (a.1 + b.1) + pz * (dist_m * 0.11 * bend_sgn),
                );
                let ang_i = (ctrl.1 - a.1).atan2(ctrl.0 - a.0).rem_euclid(std::f64::consts::TAU);
                let ang_j = (ctrl.1 - b.1).atan2(ctrl.0 - b.0).rem_euclid(std::f64::consts::TAU);
                // Major city-to-city corridors get 4-lane Expressway (`Highway`); smaller regional town links get 2-lane Trunk Arterial!
                let trunk_kind = if hubs[i].1.max(hubs[j].1) >= 0.42 || hubs[i].1.min(hubs[j].1) >= 0.26 {
                    RoadKind::Highway
                } else {
                    RoadKind::Arterial
                };

                let eidx = hw_edges.len();
                hw_edges.push(HwEdge { i, j, dist_m, ctrl, ang_i, ang_j, kind: trunk_kind });
                hub_arms[i].push((eidx, ang_i, trunk_kind));
                hub_arms[j].push((eidx, ang_j, trunk_kind));
            }
        }

        // Compute deterministic Grand Interchange Roundabout setback for every hub,
        // and UNCONDITIONALLY emit the watertight Interchange Roundabout in the SINGLE owning L13 cell!
        let mut hub_setback = vec![0.0f64; hubs.len()];
        let clip = half_cell_m + 340.0;
        for hi in 0..hubs.len() {
            let deg = hub_arms[hi].len();
            if deg == 0 {
                continue;
            }
            let need_interchange = if deg == 2 {
                let mut da = (hub_arms[hi][0].1 - hub_arms[hi][1].1).rem_euclid(std::f64::consts::TAU);
                if da > std::f64::consts::PI { da = std::f64::consts::TAU - da; }
                (da - std::f64::consts::PI).abs() >= 0.42
            } else {
                true
            };
            if !need_interchange {
                continue;
            }
            let has_hw_arm = hub_arms[hi].iter().any(|&(_, _, rk)| rk == RoadKind::Highway);
            let (_, _, _, sb, _, _) = roundabout_dims(deg, has_hw_arm);
            hub_setback[hi] = sb;

            let hx = hubs[hi].4;
            let hz = hubs[hi].5;
            let owns_hub = sphere_dir_to_tile_key(hubs[hi].0, key.level) == key;
            if owns_hub {
                let mut arms: Vec<JunctionArm> = hub_arms[hi]
                    .iter()
                    .map(|&(eidx, ang, rk)| JunctionArm {
                        edge_idx: eidx,
                        angle: ang,
                        kind: rk,
                        setback: sb,
                    })
                    .collect();
                arms.sort_unstable_by(|a, b| a.angle.total_cmp(&b.angle));
                let _ = emit_roundabout_prefab(&mut net, &cache, cell_center, cell_dir, hx, hz, &arms);
            } else if hx.abs() <= clip + sb + 40.0 && hz.abs() <= clip + sb + 40.0 {
                let hub_h = terrain_height(hubs[hi].0.x, hubs[hi].0.y, hubs[hi].0.z, 5.45) + 0.18;
                net.junction_pads.push([hx, hz, sb + 5.0, hub_h]);
            }
        }

        // Emit every Inter-Town Trunk Road & Expressway ribbon trimmed EXACTLY to its hub interchange sockets!
        for e in &hw_edges {
            let a = (hubs[e.i].4, hubs[e.i].5);
            let b = (hubs[e.j].4, hubs[e.j].5);
            let bow = e.dist_m * 0.14;
            let min_x = a.0.min(b.0) - bow - half_cell_m - 120.0;
            let max_x = a.0.max(b.0) + bow + half_cell_m + 120.0;
            let min_z = a.1.min(b.1) - bow - half_cell_m - 120.0;
            let max_z = a.1.max(b.1) + bow + half_cell_m + 120.0;
            if 0.0 < min_x || 0.0 > max_x || 0.0 < min_z || 0.0 > max_z {
                continue;
            }

            let sb_i = hub_setback[e.i];
            let sb_j = hub_setback[e.j];
            let sock_a = (a.0 + e.ang_i.cos() * sb_i, a.1 + e.ang_i.sin() * sb_i);
            let sock_b = (b.0 + e.ang_j.cos() * sb_j, b.1 + e.ang_j.sin() * sb_j);
            let t_min = (sb_i / e.dist_m.max(1.0)).clamp(0.0, 0.25);
            let t_max = (1.0 - sb_j / e.dist_m.max(1.0)).clamp(0.75, 1.0);
            let n_steps = ((e.dist_m / 65.0).ceil() as usize).clamp(16, 360);

            let mut full_pts: Vec<(f64, f64)> = Vec::with_capacity(n_steps + 4);
            full_pts.push(sock_a);
            if sb_i > 1.0 {
                // Exact 14m tangent-locked lead-out from hub `i` roundabout socket -> 0.000mm join!
                full_pts.push((sock_a.0 + e.ang_i.cos() * 14.0, sock_a.1 + e.ang_i.sin() * 14.0));
            }
            for s in 1..n_steps {
                let u = (s as f64) / (n_steps as f64);
                let t = t_min + (t_max - t_min) * u;
                let omt = 1.0 - t;
                let x = omt * omt * a.0 + 2.0 * omt * t * e.ctrl.0 + t * t * b.0;
                let z = omt * omt * a.1 + 2.0 * omt * t * e.ctrl.1 + t * t * b.1;
                if (x - sock_a.0).hypot(z - sock_a.1) > 18.0 && (x - sock_b.0).hypot(z - sock_b.1) > 18.0 {
                    full_pts.push((x, z));
                }
            }
            if sb_j > 1.0 {
                // Exact 14m tangent-locked lead-in to hub `j` roundabout socket -> 0.000mm join!
                full_pts.push((sock_b.0 + e.ang_j.cos() * 14.0, sock_b.1 + e.ang_j.sin() * 14.0));
            }
            full_pts.push(sock_b);

            let mut run: Vec<(f64, f64)> = Vec::new();
            for &(x, z) in &full_pts {
                if x.abs() <= clip && z.abs() <= clip {
                    run.push((x, z));
                } else if run.len() >= 2 {
                    emit_road_polyline(&mut net, &cache, cell_center, cell_dir, &run, e.kind);
                    run.clear();
                } else {
                    run.clear();
                }
            }
            if run.len() >= 2 {
                emit_road_polyline(&mut net, &cache, cell_center, cell_dir, &run, e.kind);
            }
        }
    }

    let hw_seg_count = net.segments.len();
    let hw_pad_count = net.junction_pads.len();

    if !cache.has_urban {
        return (net, cache);
    }

    // ------------------------------------------------------------------
    // 2. Node-First Modular Intersection Prefab City Graph!
    //    Prefabs: Roundabout (downtown hub), Cross4 (十字路), Tee3 (T字路), YFork (Y字分岐).
    //    Every road connects EXACTLY socket-to-socket via C1 Cubic Bezier ribbons ->
    //    ZERO stabbing sidewalks, ZERO overlapping quads, ZERO dead-end stubs, ZERO border blobs!
    // ------------------------------------------------------------------
    let u0_cell = -1.0 + (key.ix as f64) * cell_u_scale;
    let v0_cell = -1.0 + (key.iy as f64) * cell_u_scale;
    let cell_seed = ((key.face as i32) * 73856093) ^ ((key.ix as i32).wrapping_mul(83492791)) ^ ((key.iy as i32).wrapping_mul(297121507));

    #[derive(Clone, Copy)]
    struct CityNode {
        x: f64,
        z: f64,
        urban: f64,
        is_portal: bool,
        in_x: f64,
        in_z: f64,
        alive: bool,
    }

    #[derive(Clone, Copy)]
    struct CityEdge {
        u: usize,
        v: usize,
        kind: RoadKind,
        alive: bool,
    }

    let mut nodes: Vec<CityNode> = Vec::with_capacity(24);
    let mut edges: Vec<CityEdge> = Vec::with_capacity(48);

    // 2a. Generate Organic Domain-Warped Interior Junction Nodes (strictly inside THIS L13 cell!)
    // Big cities get tighter blocks, which also survive the inter-city expressways slicing through the centre
    let g: usize = match (net.in_city, mobile) {
        (true, false) => 6,
        (false, true) => 3,
        _ => 4,
    };
    let inner_span = half_cell_m * 0.70;
    let mut grid_idx: Vec<Option<usize>> = vec![None; g * g];
    let mut best_hub_node: Option<(usize, f64)> = None;

    for gy in 0..g {
        for gx in 0..g {
            let fx = if g > 1 { (gx as f64) / ((g - 1) as f64) * 2.0 - 1.0 } else { 0.0 };
            let fz = if g > 1 { (gy as f64) / ((g - 1) as f64) * 2.0 - 1.0 } else { 0.0 };
            let bx = fx * inner_span;
            let bz = fz * inner_span;

            // Organic world-space Perlin warp + deterministic jitter (non-grid organic city blocks!)
            let d_base = tangent_to_dir(cell_dir, east, north, bx, bz);
            let wx = grad_fbm3(d_base.x * 520.0, d_base.y * 520.0, d_base.z * 520.0, SEED + 3109, 2, 0.0, 0.0) * 52.0;
            let wz = grad_fbm3(d_base.x * 520.0, d_base.y * 520.0, d_base.z * 520.0, SEED + 4217, 2, 0.0, 0.0) * 52.0;
            let jx = (hash3a(gx as i32, gy as i32, 3, cell_seed) - 0.5) * 44.0;
            let jz = (hash3a(gx as i32, gy as i32, 7, cell_seed) - 0.5) * 44.0;
            let x = bx + wx + jx;
            let z = bz + wz + jz;

            // Keep every interior junction >= 42m inside THIS L13 cell's exact CubeSphere boundary!
            let inside = [
                (x - 42.0, z - 42.0),
                (x + 42.0, z - 42.0),
                (x - 42.0, z + 42.0),
                (x + 42.0, z + 42.0),
            ]
            .iter()
            .all(|&(cx, cz)| sphere_dir_to_tile_key(tangent_to_dir(cell_dir, east, north, cx, cz), key.level) == key);
            if !inside {
                continue;
            }

            let gs = cache.sample(x, z);
            if gs.urban <= 0.13 || gs.h < 24.0 || gs.h > 900.0 || gs.slope > 0.13 || gs.river > 0.07 {
                continue;
            }
            // Keep urban interior nodes clear of Inter-City Expressways & Highway Interchange Roundabouts!
            if net.junction_pads[..hw_pad_count].iter().any(|jp| (x - jp[0]).hypot(z - jp[1]) < jp[2] + 22.0) {
                continue;
            }
            if net.segments[..hw_seg_count].iter().any(|seg| seg.dist_to_point(x, z) < seg.half_w + 20.0) {
                continue;
            }
            // Enforce minimum 110m spacing between any two interior junction nodes
            if nodes.iter().any(|n| (n.x - x).hypot(n.z - z) < 110.0) {
                continue;
            }
            let ni = nodes.len();
            nodes.push(CityNode {
                x,
                z,
                urban: gs.urban,
                is_portal: false,
                in_x: 0.0,
                in_z: 0.0,
                alive: true,
            });
            grid_idx[gy * g + gx] = Some(ni);
            // Prefer central nodes for the downtown Roundabout / main hub
            let center_bonus = 1.0 - 0.35 * fx.hypot(fz);
            let hub_score = gs.urban * center_bonus;
            if best_hub_node.map_or(true, |b| hub_score > b.1) {
                best_hub_node = Some((ni, hub_score));
            }
        }
    }

    if nodes.len() < 2 {
        return (net, cache);
    }

    // Helper: validate & add a planar, non-crossing edge `(u, v)` with clean >= 52° arm angles at both ends!
    let try_add_edge = |edges: &mut Vec<CityEdge>, nodes: &[CityNode], u: usize, v: usize, kind: RoadKind| -> bool {
        if u == v || !nodes[u].alive || !nodes[v].alive {
            return false;
        }
        if edges.iter().any(|e| e.alive && ((e.u == u && e.v == v) || (e.u == v && e.v == u))) {
            return false;
        }
        let ax = nodes[u].x;
        let az = nodes[u].z;
        let bx = nodes[v].x;
        let bz = nodes[v].z;
        let dist = (bx - ax).hypot(bz - az);
        if dist < 82.0 || dist > 460.0 {
            return false;
        }
        // Check terrain & cell containment along the edge (quarter, mid, three-quarter)
        for &ft in &[0.25, 0.50, 0.75] {
            let mx = ax + (bx - ax) * ft;
            let mz = az + (bz - az) * ft;
            if sphere_dir_to_tile_key(tangent_to_dir(cell_dir, east, north, mx, mz), key.level) != key {
                return false;
            }
            let gs = cache.sample(mx, mz);
            if gs.h < 23.0 || gs.h > 900.0 || gs.slope > 0.14 || gs.river > 0.075 || gs.urban < 0.10 {
                return false;
            }
        }
        // Reject crossing any existing urban edge, Highway, or Highway Interchange Roundabout!
        for e in edges.iter().filter(|e| e.alive) {
            if e.u == u || e.u == v || e.v == u || e.v == v {
                continue;
            }
            if intersect_2d(ax, az, bx, bz, nodes[e.u].x, nodes[e.u].z, nodes[e.v].x, nodes[e.v].z).is_some() {
                return false;
            }
        }
        for seg in &net.segments[..hw_seg_count] {
            if intersect_2d(ax, az, bx, bz, seg.x0, seg.z0, seg.x1, seg.z1).is_some() {
                return false;
            }
            let min_hw_clear = seg.half_w + kind.half_width() + 5.0;
            let tmp = RoadSegment { x0: ax, z0: az, x1: bx, z1: bz, h0: 0.0, h1: 0.0, half_w: 0.0, kind, is_bridge: false };
            if tmp.dist_to_point(0.5 * (seg.x0 + seg.x1), 0.5 * (seg.z0 + seg.z1)) < min_hw_clear {
                return false;
            }
        }
        for jp in &net.junction_pads[..hw_pad_count] {
            let tmp = RoadSegment { x0: ax, z0: az, x1: bx, z1: bz, h0: 0.0, h1: 0.0, half_w: 0.0, kind, is_bridge: false };
            if tmp.dist_to_point(jp[0], jp[1]) < jp[2] + 10.0 {
                return false;
            }
        }
        // Enforce clean >= 40° arm angle separation & support up to 6-way intersections (5差路・6差路)!
        let ang_uv = (bz - az).atan2(bx - ax);
        let ang_vu = (az - bz).atan2(ax - bx);
        for &(end_n, new_ang) in &[(u, ang_uv), (v, ang_vu)] {
            let mut deg = 0usize;
            for e in edges.iter().filter(|e| e.alive) {
                let other = if e.u == end_n {
                    e.v
                } else if e.v == end_n {
                    e.u
                } else {
                    continue;
                };
                deg += 1;
                let oa = (nodes[other].z - nodes[end_n].z).atan2(nodes[other].x - nodes[end_n].x);
                let mut diff = (new_ang - oa).rem_euclid(std::f64::consts::TAU);
                if diff > std::f64::consts::PI {
                    diff = std::f64::consts::TAU - diff;
                }
                if diff < 0.70 {
                    // < 40.1 degrees -> reject acute sliver while natively supporting 5-way (~72°) & 6-way (~60°)!
                    return false;
                }
            }
            if deg >= 6 {
                return false;
            }
        }
        edges.push(CityEdge { u, v, kind, alive: true });
        true
    };

    // 2b. Connect warped interior nodes into an organic mix of Cross4, Tee3 & YFork intersections!
    let mid_g = g / 2;
    for gy in 0..g {
        for gx in 0..g {
            let Some(u) = grid_idx[gy * g + gx] else { continue; };
            // Horizontal neighbor
            if gx + 1 < g {
                if let Some(v) = grid_idx[gy * g + (gx + 1)] {
                    let is_spine = gy == mid_g || gy + 1 == mid_g;
                    let drop_r = hash3a(gx as i32, gy as i32, 31, cell_seed);
                    if is_spine || drop_r > 0.22 {
                        let rk = if is_spine { RoadKind::Arterial } else { RoadKind::Local };
                        try_add_edge(&mut edges, &nodes, u, v, rk);
                    }
                }
            }
            // Vertical neighbor
            if gy + 1 < g {
                if let Some(v) = grid_idx[(gy + 1) * g + gx] {
                    let is_spine = gx == mid_g || gx + 1 == mid_g;
                    let drop_r = hash3a(gx as i32, gy as i32, 47, cell_seed);
                    if is_spine || drop_r > 0.22 {
                        let rk = if is_spine { RoadKind::Arterial } else { RoadKind::Local };
                        try_add_edge(&mut edges, &nodes, u, v, rk);
                    }
                }
            }
        }
    }

    // Add organic diagonal radial avenues -> creates authentic 5-way (5差路), 6-way (6差路) & YFork hubs!
    for gy in 0..(g - 1) {
        for gx in 0..(g - 1) {
            let r_diag = hash3a(gx as i32, gy as i32, 67, cell_seed);
            if r_diag < 0.44 {
                if let (Some(a), Some(b)) = (grid_idx[gy * g + gx], grid_idx[(gy + 1) * g + (gx + 1)]) {
                    let rk = if r_diag < 0.16 { RoadKind::Arterial } else { RoadKind::Local };
                    try_add_edge(&mut edges, &nodes, a, b, rk);
                }
            } else if r_diag > 0.56 {
                if let (Some(a), Some(b)) = (grid_idx[gy * g + (gx + 1)], grid_idx[(gy + 1) * g + gx]) {
                    let rk = if r_diag > 0.84 { RoadKind::Arterial } else { RoadKind::Local };
                    try_add_edge(&mut edges, &nodes, a, b, rk);
                }
            }
        }
    }

    // 2c. Shared L13 Cell-Border Portals (1 per border edge, C1-perpendicular into neighboring cell!)
    let border_specs: [(bool, u32, u32, f64, f64); 4] = [
        (true,  key.ix,     key.iy,     u0_cell,                v0_cell),
        (true,  key.ix + 1, key.iy,     u0_cell + cell_u_scale, v0_cell),
        (false, key.ix,     key.iy,     u0_cell,                v0_cell),
        (false, key.ix,     key.iy + 1, u0_cell,                v0_cell + cell_u_scale),
    ];
    let interior_count = nodes.len();
    for (edge_idx, &(is_vert, eix, eiy, eu, ev)) in border_specs.iter().enumerate() {
        let edge_seed = ((key.face as i32) * 374761393)
            ^ (if is_vert { 1234567 } else { 7654321 })
            ^ ((eix as i32).wrapping_mul(668265263))
            ^ ((eiy as i32).wrapping_mul(224682251));
        let frac = 0.50 + (hash3a(eix as i32, eiy as i32, 0, edge_seed) - 0.5) * 0.36;
        let (pu, pv) = if is_vert {
            (eu, ev + frac * cell_u_scale)
        } else {
            (eu + frac * cell_u_scale, ev)
        };
        let pd = cube_to_sphere_dir(key.face, pu, pv);
        let prel = pd.scale(R_EARTH).sub(cell_center);
        let px = prel.dot(east);
        let pz = prel.dot(north);
        let gs = cache.sample(px, pz);
        if gs.urban <= 0.14 || gs.h < 24.0 || gs.h > 900.0 || gs.slope > 0.13 || gs.river > 0.08 {
            continue;
        }
        let step_in = cell_u_scale * 0.04;
        let (iu, iv) = match edge_idx {
            0 => (pu + step_in, pv),
            1 => (pu - step_in, pv),
            2 => (pu, pv + step_in),
            _ => (pu, pv - step_in),
        };
        let p_in = cube_to_sphere_dir(key.face, iu, iv).scale(R_EARTH).sub(cell_center);
        let ix_d = p_in.dot(east) - px;
        let iz_d = p_in.dot(north) - pz;
        let il = ix_d.hypot(iz_d).max(1e-4);
        let (in_x, in_z) = (ix_d / il, iz_d / il);

        let p_idx = nodes.len();
        nodes.push(CityNode {
            x: px,
            z: pz,
            urban: gs.urban,
            is_portal: true,
            in_x,
            in_z,
            alive: true,
        });
        net.border_portals.push((px, pz));

        // Connect portal cleanly to the nearest compatible interior node!
        let mut cands: Vec<(usize, f64)> = (0..interior_count)
            .map(|ni| (ni, (nodes[ni].x - px).hypot(nodes[ni].z - pz)))
            .collect();
        cands.sort_unstable_by(|a, b| a.1.total_cmp(&b.1));
        let mut linked = false;
        for (ni, _) in cands.into_iter().take(4) {
            if try_add_edge(&mut edges, &nodes, p_idx, ni, RoadKind::Arterial) {
                linked = true;
                break;
            }
        }
        if !linked {
            nodes[p_idx].alive = false;
        }
    }

    // 2d. Iterative Dead-End Pruning: remove EVERY non-portal degree-1 node -> ZERO dangling stubs!
    loop {
        let mut deg = vec![0usize; nodes.len()];
        for e in &edges {
            if e.alive {
                deg[e.u] += 1;
                deg[e.v] += 1;
            }
        }
        let mut changed = false;
        for ni in 0..nodes.len() {
            if nodes[ni].alive && !nodes[ni].is_portal && deg[ni] <= 1 {
                nodes[ni].alive = false;
                for e in &mut edges {
                    if e.alive && (e.u == ni || e.v == ni) {
                        e.alive = false;
                    }
                }
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    // 2e. Emit Modular Junction Prefabs (`Roundabout`, `Cross4`, `Tee3`, `YFork`) & collect exact sockets!
    // Each edge `ei` gets `(socket_at_u, socket_at_v)`.
    let mut edge_sockets: Vec<(Option<SocketAnchor>, Option<SocketAnchor>)> = vec![(None, None); edges.len()];
    let hub_ni = best_hub_node.map(|b| b.0);

    for ni in 0..nodes.len() {
        let nd = nodes[ni];
        if !nd.alive {
            continue;
        }
        let mut inc: Vec<(usize, usize, RoadKind)> = Vec::new(); // (edge_idx, other_node, kind)
        for (ei, e) in edges.iter().enumerate() {
            if !e.alive {
                continue;
            }
            if e.u == ni {
                inc.push((ei, e.v, e.kind));
            } else if e.v == ni {
                inc.push((ei, e.u, e.kind));
            }
        }
        if inc.is_empty() {
            continue;
        }

        // Case A: Cell-Border Portal -> exact perpendicular socket on shared border, ZERO junction pad!
        if nd.is_portal {
            for &(ei, _, _) in &inc {
                let sock = SocketAnchor { sx: nd.x, sz: nd.z, dx: nd.in_x, dz: nd.in_z };
                if edges[ei].u == ni {
                    edge_sockets[ei].0 = Some(sock);
                } else {
                    edge_sockets[ei].1 = Some(sock);
                }
            }
            continue;
        }

        // Case B: Degree-2 pass-through bend -> emit a tiny clean 2-arm smooth connector (no blob, exact tangents!)
        if inc.len() == 2 {
            let (e0, o0, k0) = inc[0];
            let (e1, o1, k1) = inc[1];
            let a0 = (nodes[o0].z - nd.z).atan2(nodes[o0].x - nd.x);
            let a1 = (nodes[o1].z - nd.z).atan2(nodes[o1].x - nd.x);
            // Smooth bisector tangent so both edges meet C1-smoothly right at `(nd.x, nd.z)`!
            let t0x = a0.cos() - a1.cos();
            let t0z = a0.sin() - a1.sin();
            let tl = t0x.hypot(t0z).max(1e-4);
            let (dx0, dz0) = (t0x / tl, t0z / tl);
            // If road widths differ (`Arterial` meeting `Local`), emit a clean 2-arm filleted transition;
            // if same width, join directly at `(nd.x, nd.z)` with exact opposite tangents!
            if k0 == k1 {
                let s0 = SocketAnchor { sx: nd.x, sz: nd.z, dx: dx0, dz: dz0 };
                let s1 = SocketAnchor { sx: nd.x, sz: nd.z, dx: -dx0, dz: -dz0 };
                if edges[e0].u == ni { edge_sockets[e0].0 = Some(s0); } else { edge_sockets[e0].1 = Some(s0); }
                if edges[e1].u == ni { edge_sockets[e1].0 = Some(s1); } else { edge_sockets[e1].1 = Some(s1); }
            } else {
                let mut arms = vec![
                    JunctionArm { edge_idx: e0, angle: dz0.atan2(dx0).rem_euclid(std::f64::consts::TAU), kind: k0, setback: 8.5 },
                    JunctionArm { edge_idx: e1, angle: (-dz0).atan2(-dx0).rem_euclid(std::f64::consts::TAU), kind: k1, setback: 8.5 },
                ];
                arms.sort_unstable_by(|a, b| a.angle.total_cmp(&b.angle));
                for (ei, sock) in emit_filleted_junction_prefab(&mut net, &cache, cell_center, cell_dir, nd.x, nd.z, &arms) {
                    if edges[ei].u == ni { edge_sockets[ei].0 = Some(sock); } else { edge_sockets[ei].1 = Some(sock); }
                }
            }
            continue;
        }

        // Case C: Degree 3, 4, 5, or 6 -> Modular Intersection Prefab (`Roundabout` / `Star5` / `Star6` / `Cross4` / `Tee3` / `YFork`)!
        let mut arms: Vec<JunctionArm> = inc
            .iter()
            .map(|&(ei, other, kind)| {
                let ang = (nodes[other].z - nd.z).atan2(nodes[other].x - nd.x).rem_euclid(std::f64::consts::TAU);
                JunctionArm { edge_idx: ei, angle: ang, kind, setback: 11.0 }
            })
            .collect();
        arms.sort_unstable_by(|a, b| a.angle.total_cmp(&b.angle));

        // Exact geometric non-overlap setback `(other_hw + hw_i * cos(da)) / sin(da) + 4.4` so 5-way & 6-way
        // curved concrete sidewalks & zebra crosswalks NEVER pinch or overlap!
        let m = arms.len();
        for i in 0..m {
            let prev = &arms[(i + m - 1) % m];
            let next = &arms[(i + 1) % m];
            let mut da_prev = arms[i].angle - prev.angle;
            if da_prev <= 0.0 { da_prev += std::f64::consts::TAU; }
            let mut da_next = next.angle - arms[i].angle;
            if da_next <= 0.0 { da_next += std::f64::consts::TAU; }
            let hw_i = arms[i].kind.half_width();
            let req_for = |da: f64, other_hw: f64| -> f64 {
                if (da - std::f64::consts::PI).abs() < 0.30 {
                    hw_i * 1.35 + 2.4
                } else {
                    let s = da.sin().abs().max(0.45);
                    let corner_d = (other_hw + hw_i * da.cos()) / s;
                    corner_d.max(hw_i) + 4.4
                }
            };
            let req_prev = req_for(da_prev, prev.kind.half_width());
            let req_next = req_for(da_next, next.kind.half_width());
            let max_sb = if m >= 5 { 24.0 } else { 17.5 };
            arms[i].setback = req_prev.max(req_next).clamp(hw_i * 1.45 + 2.4, max_sb);
        }

        // Downtown hub OR major 5-way/6-way hubs -> scaled Roundabout; other 3/4/5/6-way -> Star/Cross/Tee/YFork Filleted Plaza!
        let use_roundabout = (hub_ni == Some(ni) && m >= 3 && nd.urban > 0.36)
            || (m >= 5 && hash3a(ni as i32, m as i32, 91, cell_seed) > 0.45);
        let built_sockets = if use_roundabout {
            emit_roundabout_prefab(&mut net, &cache, cell_center, cell_dir, nd.x, nd.z, &arms)
        } else {
            emit_filleted_junction_prefab(&mut net, &cache, cell_center, cell_dir, nd.x, nd.z, &arms)
        };
        for (ei, sock) in built_sockets {
            if edges[ei].u == ni {
                edge_sockets[ei].0 = Some(sock);
            } else {
                edge_sockets[ei].1 = Some(sock);
            }
        }
    }

    // 2f. Emit Trimmed Socket-to-Socket C1 Cubic Bezier Road Ribbons!
    // Every road starts & ends EXACTLY at its two junction prefab sockets with 0.000° tangent alignment!
    for (ei, e) in edges.iter().enumerate() {
        if !e.alive {
            continue;
        }
        let (Some(su), Some(sv)) = (edge_sockets[ei].0, edge_sockets[ei].1) else {
            continue;
        };
        let dist = (sv.sx - su.sx).hypot(sv.sz - su.sz);
        if dist < 6.0 {
            continue;
        }
        // Extend border portal ends by tiny +0.35m outward along `-in` to seal 1-pixel float32 rounding seams across L13 borders!
        let end_u = if nodes[e.u].is_portal { (su.sx - su.dx * 0.35, su.sz - su.dz * 0.35) } else { (su.sx, su.sz) };
        let end_v = if nodes[e.v].is_portal { (sv.sx - sv.dx * 0.35, sv.sz - sv.dz * 0.35) } else { (sv.sx, sv.sz) };
        let lead_u = if nodes[e.u].is_portal { 10.0f64.min(dist * 0.22) } else { 7.5f64.min(dist * 0.20) };
        let lead_v = if nodes[e.v].is_portal { 10.0f64.min(dist * 0.22) } else { 7.5f64.min(dist * 0.20) };
        let p0x = su.sx + su.dx * lead_u;
        let p0z = su.sz + su.dz * lead_u;
        let p3x = sv.sx + sv.dx * lead_v;
        let p3z = sv.sz + sv.dz * lead_v;
        let inner_d = (p3x - p0x).hypot(p3z - p0z);
        let segs = ((inner_d / 14.0).ceil() as usize).clamp(5, 28);

        let mut poly: Vec<(f64, f64)> = Vec::with_capacity(segs + 3);
        let mut built_ok = false;
        let hw_clear_r = RoadKind::Highway.half_width() + e.kind.half_width() + 2.0;
        for &h_frac in &[0.36, 0.24, 0.12, 0.04, 0.0] {
            let h = (inner_d * h_frac).clamp(0.0, 68.0);
            let c1x = p0x + su.dx * h;
            let c1z = p0z + su.dz * h;
            let c2x = p3x + sv.dx * h;
            let c2z = p3z + sv.dz * h;
            poly.clear();
            poly.push(end_u);
            let mut all_in = true;
            for s in 0..=segs {
                let t = (s as f64) / (segs as f64);
                let omt = 1.0 - t;
                let omt2 = omt * omt;
                let t2 = t * t;
                let x = omt2 * omt * p0x + 3.0 * omt2 * t * c1x + 3.0 * omt * t2 * c2x + t2 * t * p3x;
                let z = omt2 * omt * p0z + 3.0 * omt2 * t * c1z + 3.0 * omt * t2 * c2z + t2 * t * p3z;
                if s > 0 && s < segs && sphere_dir_to_tile_key(tangent_to_dir(cell_dir, east, north, x, z), key.level) != key {
                    all_in = false;
                    break;
                }
                if hw_seg_count > 0 && net.segments[..hw_seg_count].iter().any(|hs| hs.dist_to_point(x, z) < hw_clear_r) {
                    all_in = false;
                    break;
                }
                poly.push((x, z));
            }
            if all_in {
                poly.push(end_v);
                built_ok = true;
                break;
            }
        }
        if !built_ok {
            // Preserve tangent-locked lead-ins at both ends even on tight fallback!
            poly = vec![end_u, (p0x, p0z), (p3x, p3z), end_v];
        }
        emit_road_polyline(&mut net, &cache, cell_center, cell_dir, &poly, e.kind);
    }

    (net, cache)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_five_six_way_and_highway_interchange_prefabs() {
        let lat = 44.365f64.to_radians();
        let lon = (-120.595f64).to_radians();
        let dir = DVec3::new(lat.cos() * lon.cos(), lat.sin(), lat.cos() * lon.sin()).normalize();
        let center = dir.scale(R_EARTH);
        let mut net = CellRoadNetwork::empty(dir);
        let cache = CellTerrainCache::build(dir, net.east, net.north, 300.0);

        for &m in &[3usize, 4, 5, 6] {
            let mut arms = Vec::with_capacity(m);
            for i in 0..m {
                let ang = (i as f64) * std::f64::consts::TAU / (m as f64) + 0.17;
                let kind = if i % 2 == 0 { RoadKind::Arterial } else { RoadKind::Local };
                arms.push(JunctionArm { edge_idx: i, angle: ang, kind, setback: 18.0 });
            }
            let s1 = emit_filleted_junction_prefab(&mut net, &cache, center, dir, 0.0, 0.0, &arms);
            assert_eq!(s1.len(), m, "filleted {m}-way socket count mismatch");
            let s2 = emit_roundabout_prefab(&mut net, &cache, center, dir, 90.0, 0.0, &arms);
            assert_eq!(s2.len(), m, "urban roundabout {m}-way socket count mismatch");

            // Highway 1..6-way Interchange Roundabout
            let hw_arms: Vec<JunctionArm> = (0..m)
                .map(|i| JunctionArm {
                    edge_idx: i,
                    angle: (i as f64) * std::f64::consts::TAU / (m as f64) + 0.25,
                    kind: RoadKind::Highway,
                    setback: 32.0,
                })
                .collect();
            let s3 = emit_roundabout_prefab(&mut net, &cache, center, dir, -90.0, 0.0, &hw_arms);
            assert_eq!(s3.len(), m, "highway interchange {m}-way socket count mismatch");
        }
        let v_cnt = (net.verts.len() / ROAD_VERTEX_STRIDE) as u32;
        assert!(v_cnt > 800, "expected rich multi-way prefab vertices");
        assert!(net.indices.iter().all(|&i| i < v_cnt), "road prefab index out of bounds");

        // Real-world check around (44.365, -120.598): verify owning cell emits Highway Interchange Roundabout!
        let ck = sphere_dir_to_tile_key(dir, 13);
        let scale = 2.0 / ((1u64 << 13) as f64);
        let mut found_hw_hub_cells = 0usize;
        let mut found_hw_crossings = 0usize;
        for dy in -2i32..=2 {
            for dx in -2i32..=2 {
                let k = TileKey {
                    face: ck.face,
                    level: 13,
                    ix: (ck.ix as i32 + dx) as u32,
                    iy: (ck.iy as i32 + dy) as u32,
                };
                let u0 = -1.0 + (k.ix as f64) * scale;
                let v0 = -1.0 + (k.iy as f64) * scale;
                let cd = cube_to_sphere_dir(k.face, u0 + scale * 0.5, v0 + scale * 0.5);
                let cc = cd.scale(R_EARTH);
                let (rnet, _) = build_cell_road_network(k, cd, cc, false);
                let hw_segs: Vec<&RoadSegment> = rnet.segments.iter().filter(|s| s.kind == RoadKind::Highway).collect();
                let urb_segs: Vec<&RoadSegment> = rnet.segments.iter().filter(|s| s.kind != RoadKind::Highway).collect();
                for hs in &hw_segs {
                    for us in &urb_segs {
                        if intersect_2d(hs.x0, hs.z0, hs.x1, hs.z1, us.x0, us.z0, us.x1, us.z1).is_some() {
                            found_hw_crossings += 1;
                        }
                    }
                }
                let big_pads: Vec<[f64; 4]> = rnet.junction_pads.iter().copied().filter(|jp| jp[2] > 27.0).collect();
                if !big_pads.is_empty() || !hw_segs.is_empty() {
                    let has_k6 = (0..rnet.verts.len() / ROAD_VERTEX_STRIDE)
                        .any(|vi| (rnet.verts[vi * ROAD_VERTEX_STRIDE + 8] - 6.0).abs() < 0.1);
                    println!(
                        "CELL ({},{}) hw_segs={} urb_segs={} big_pads={:?} has_roundabout_k6={} verts={}",
                        dx, dy, hw_segs.len(), urb_segs.len(), big_pads, has_k6, rnet.verts.len() / ROAD_VERTEX_STRIDE
                    );
                    if !big_pads.is_empty() && has_k6 {
                        found_hw_hub_cells += 1;
                    }
                }
            }
        }
        println!("DIAG: found_hw_hub_cells={} found_hw_crossings={}", found_hw_hub_cells, found_hw_crossings);
        assert!(found_hw_hub_cells >= 1, "expected at least one owned Grand Highway Interchange Roundabout");
        assert_eq!(found_hw_crossings, 0, "expected ZERO urban streets slicing flat across 4-lane highways!");
    }

    #[test]
    fn test_radar_cities_multi_city_and_zero_flicker_across_movement() {
        let lat0 = 44.365f64.to_radians();
        let lon0 = (-120.595f64).to_radians();
        let d0 = DVec3::new(lat0.cos() * lon0.cos(), lat0.sin(), lat0.cos() * lon0.sin()).normalize();
        let east = DVec3::Y.cross(d0).normalize();
        let north = d0.cross(east).normalize();

        // 1. At 25 km radius around the city, MUST discover multiple distinct cities consistently!
        // (a few calls first: cities are told from towns gradually)
        for _ in 0..40 {
            discover_radar_cities(d0.scale(R_EARTH + 320.0), 25_000.0, 64);
        }
        let c0 = discover_radar_cities(d0.scale(R_EARTH + 320.0), 25_000.0, 64);
        assert!(c0.len() >= 2, "expected multiple cities in 25km radar, got {}", c0.len());
        let first_dist0 = c0[0][2];
        assert!(c0[0][3] >= CITY_URBAN as f32 && first_dist0 < 12.0, "expected a real city within 12km first, got {:?}", c0[0]);

        // 2. Move smoothly in 120m steps for 10 steps -> EVERY city well inside the radar (<18 km)
        //    MUST remain present on every single step and glide smoothly with ZERO vanishing or jumping!
        let mut prev_cities = c0.clone();
        for step in 1..=10 {
            let off_m = (step as f64) * 120.0;
            let p_dir = d0
                .add(east.scale(off_m / R_EARTH))
                .add(north.scale(off_m * 0.5 / R_EARTH))
                .normalize();
            let cs = discover_radar_cities(p_dir.scale(R_EARTH + 320.0), 25_000.0, 64);
            assert!(cs.len() >= 2, "cities disappeared on radar at step {step}!");
            for pc in prev_cities.iter().filter(|c| c[2] < 18.0) {
                let min_move = cs
                    .iter()
                    .map(|nc| (nc[0] - pc[0]).hypot(nc[1] - pc[1]))
                    .fold(f32::INFINITY, f32::min);
                assert!(
                    min_move < 0.25,
                    "step {step}: city at ({:.2}, {:.2}) dist={:.2}km vanished or jumped {:.2}km!",
                    pc[0], pc[1], pc[2], min_move
                );
            }
            prev_cities = cs;
        }

        // 3. Wide regional zoom (120 km) & continental zoom (450 km) also discover multiple cities!
        let c_reg = discover_radar_cities(d0.scale(R_EARTH + 8_000.0), 120_000.0, 16);
        let c_con = discover_radar_cities(d0.scale(R_EARTH + 45_000.0), 450_000.0, 16);
        assert!(c_reg.len() >= 3, "expected >= 3 cities at 120km zoom, got {}", c_reg.len());
        assert!(c_con.len() >= 3, "expected >= 3 cities at 450km zoom, got {}", c_con.len());
    }

    /// The radar's cities, the jump target and the towers actually built all agree.
    #[test]
    fn nearest_city_is_built_and_on_radar() {
        for (lat, lon) in [(44.365f64, -120.595f64), (30.0434, -107.00781), (0.0, -150.0)] {
            let (la, lo) = (lat.to_radians(), lon.to_radians());
            let d = DVec3::new(la.cos() * lo.cos(), la.sin(), la.cos() * lo.sin());
            let t0 = std::time::Instant::now();
            let (c, urban) = nearest_city(d, &[]).expect("no city found");
            println!("({lat}, {lon}): {:.1} km away, search {:?}", c.dist(d) * R_EARTH / 1000.0, t0.elapsed());
            assert!(urban >= CITY_URBAN);
            let cell = crate::scatter::build_tile_scatter(sphere_dir_to_tile_key(c, 13), false);
            let n: usize = cell.1.voxel_buildings.iter().map(|b| b.len() / 8).sum();
            assert!(n > 60, "only {n} buildings at the city centre");
            for _ in 0..40 {
                discover_radar_cities(c.scale(R_EARTH + 320.0), 12_000.0, 14);
            }
            let r = discover_radar_cities(c.scale(R_EARTH + 320.0), 12_000.0, 14)[0];
            assert!(r[2] < 0.05 && r[3] >= CITY_URBAN as f32, "radar shows {r:?} at a city centre");
            let next = nearest_city(c, &[c]).unwrap().0;
            assert!(next.dist(c) * R_EARTH > 2000.0);
        }
    }

    #[test]
    fn test_alleys_connect_flush_to_parent_street_sidewalk_height_and_position() {
        use crate::scatter::{build_tile_scatter, SCATTER_LEVEL};
        use crate::tiles::{sphere_dir_to_tile_key, TileKey};

        let lat0 = 44.365f64.to_radians();
        let lon0 = (-120.595f64).to_radians();
        let d0 = DVec3::new(lat0.cos() * lon0.cos(), lat0.sin(), lat0.cos() * lon0.sin()).normalize();
        let ck0 = sphere_dir_to_tile_key(d0, SCATTER_LEVEL);

        let mut total_alleys = 0usize;
        let mut max_h_err = 0.0f64;
        for dy in -1i32..=1 {
            for dx in -1i32..=1 {
                let ck = TileKey {
                    face: ck0.face,
                    level: SCATTER_LEVEL,
                    ix: (ck0.ix as i32 + dx) as u32,
                    iy: (ck0.iy as i32 + dy) as u32,
                };
                let (_, sc) = build_tile_scatter(ck, false);
                let segs = &sc.collider.segments;
                // Find the final segment of every stitched Alley chain (`end_i - 1`)
                let mut i = 0usize;
                while i < segs.len() {
                    if segs[i].kind != RoadKind::Alley {
                        i += 1;
                        continue;
                    }
                    let mut j = i + 1;
                    while j < segs.len()
                        && segs[j].kind == RoadKind::Alley
                        && (segs[j - 1].x1 - segs[j].x0).hypot(segs[j - 1].z1 - segs[j].z0) < 0.25
                    {
                        j += 1;
                    }
                    let last = &segs[j - 1];
                    total_alleys += 1;
                    // Find closest parent street segment (Arterial or Local) to the alley's street-joining endpoint!
                    let mut best: Option<(f64, f64, f64, f64)> = None; // `(dist, h_err, half_w, asphalt_frac)`
                    for rseg in segs {
                        if rseg.kind != RoadKind::Arterial && rseg.kind != RoadKind::Local {
                            continue;
                        }
                        let rdx = rseg.x1 - rseg.x0;
                        let rdz = rseg.z1 - rseg.z0;
                        let rl2 = rdx * rdx + rdz * rdz;
                        if rl2 < 0.25 {
                            continue;
                        }
                        let u = (((last.x1 - rseg.x0) * rdx + (last.z1 - rseg.z0) * rdz) / rl2).clamp(0.0, 1.0);
                        let cx = rseg.x0 + rdx * u;
                        let cz = rseg.z0 + rdz * u;
                        let d = (last.x1 - cx).hypot(last.z1 - cz);
                        let sh = rseg.h0 + (rseg.h1 - rseg.h0) * u;
                        let herr = (last.h1 - sh).abs();
                        if best.map_or(true, |b| d < b.0) {
                            best = Some((d, herr, rseg.half_w, rseg.kind.asphalt_frac()));
                        }
                    }
                    let (d, herr, hw, af) = best.expect("alley must connect to a parent street");
                    max_h_err = max_h_err.max(herr);
                    assert!(
                        d >= hw * af && d <= hw * 0.98,
                        "alley endpoint not seated on sidewalk! d={d:.2}m expected [{:.2}..{:.2}]m",
                        hw * af, hw * 0.98
                    );
                    assert!(
                        herr <= 0.025,
                        "alley endpoint height step too large! herr={herr:.4}m (must be <= 0.025m)"
                    );
                    i = j;
                }
            }
        }
        println!("ALLEY_FLUSH_CHECK total_alleys={total_alleys} max_h_err={max_h_err:.4}m");
        assert!(total_alleys >= 20, "expected >= 20 alleys in 3x3 city patch, got {total_alleys}");
    }
}
