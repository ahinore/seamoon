//! Roads: vertex format, collision, terrain cache, and the geometry of ribbons, junctions, alleys and car parks.
//!
//! *Where* roads run is decided by `city_plan`; this module draws the part of them that one L13 cell owns.
//! Ribbons share mitred vertices at every bend, every road meeting at a point takes the same height there, and
//! ribbons end exactly at the sockets of the junction prefabs, so nothing gaps, overlaps or z-fights.

use crate::lot_pad::LotPad;
use crate::hero_building::{EnterableSpec, Tower};
use crate::math::{DVec3, Span};
use crate::city_plan::{dir_to_tangent, gate_trunk, plans_near, trunks_near, ArmTo, CityPlan, MapZone};
use crate::road_bed::{RoadBed, FINE_M};
use crate::terrain::{terrain_features, terrain_height, terrain_moisture, R_EARTH};
use crate::tiles::{sphere_dir_to_tile_key, TileKey};
use std::rc::Rc;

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
        (self.x1 - self.x0).span(self.z1 - self.z0)
    }

    #[inline]
    pub fn closest_point_t(&self, px: f64, pz: f64) -> (f64, f64, f64, f64) {
        let vx = self.x1 - self.x0;
        let vz = self.z1 - self.z0;
        let l2 = vx * vx + vz * vz;
        if l2 < 1e-6 {
            return (self.x0, self.z0, (px - self.x0).span(pz - self.z0), 0.0);
        }
        let t = (((px - self.x0) * vx + (pz - self.z0) * vz) / l2).clamp(0.0, 1.0);
        let cx = self.x0 + vx * t;
        let cz = self.z0 + vz * t;
        (cx, cz, (px - cx).span(pz - cz), t)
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
    /// Decides on the trade inside.
    pub seed: f32,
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
    pub lot_pads: Vec<LotPad>,
    pub buildings: Vec<BuildingCollider>,
    pub cylinders: Vec<CylinderCollider>,
    pub oriented_boxes: Vec<OrientedBoxCollider>,
    pub rail_barriers: Vec<RailBarrierCollider>,
    /// The shape of the ground along roads and rails.
    pub bed: RoadBed,
}

/// Keep a car on the bridge deck it drives on. Decks run on from cell to cell and into each other, so the
/// parapet only holds where no deck of any of the `cells` carries on: `(push, normal)`.
pub fn guardrail_push<'a>(
    cells: impl Iterator<Item = &'a CellRoadCollider>,
    pos_abs: DVec3,
    car_alt_m: f64,
    car_radius: f64,
) -> Option<(DVec3, DVec3)> {
    cells
        .filter_map(|c| c.deck_overhang(pos_abs, car_alt_m, car_radius))
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .filter(|(over, _)| *over > 0.0)
        .map(|(over, n)| (n.scale(over), n))
}

/// Whoever is smaller than this goes on foot: climbs onto things and walks over rails, unlike cars.
const ON_FOOT_R: f64 = 0.6;
/// Edges up to this height are no obstacle for them.
const CLIMB_M: f64 = 0.55;

impl CellRoadCollider {
    /// For somebody on foot with their feet at `alt`: the highest floor, roof, box or track they can stand on,
    /// and the lowest ceiling above.
    pub fn foothold(&self, pos_abs: DVec3, alt: f64) -> (Option<f64>, Option<f64>) {
        let rel = pos_abs.sub(self.center);
        let (px, pz) = (rel.dot(self.east), rel.dot(self.north));
        let (mut floor, mut ceil) = (f64::MIN, f64::MAX);
        let mut slab = |base: f64, top: f64| {
            if top <= alt + CLIMB_M + 0.1 {
                floor = floor.max(top);
            } else if base >= alt + 1.2 {
                ceil = ceil.min(base);
            }
        };
        for b in &self.oriented_boxes {
            let (dx, dz) = (px - b.x as f64, pz - b.z as f64);
            let (cs, sn) = (b.cos_r as f64, b.sin_r as f64);
            if (dx * cs + dz * sn).abs() <= b.half_w as f64 && (dz * cs - dx * sn).abs() <= b.half_d as f64 {
                slab(b.base_h as f64, b.top_h as f64);
            }
        }
        for b in &self.buildings {
            let (dx, dz) = (px - b.x as f64, pz - b.z as f64);
            if dx.abs().max(dz.abs()) > b.width as f64 {
                continue;
            }
            let (sn, cs) = (b.rot as f64).sin_cos();
            let spec = EnterableSpec::from_dims(b.width as f64, (b.top_h - b.base_h) as f64, b.zone, b.arch);
            if (dx * cs - dz * sn).abs() <= spec.half_w && (dx * sn + dz * cs).abs() <= spec.half_d {
                let roof = b.base_h as f64 + spec.body_top;
                if roof <= alt + CLIMB_M + 0.1 {
                    slab(roof, roof);
                }
            }
        }
        for r in &self.rail_barriers {
            let (vx, vz) = ((r.x1 - r.x0) as f64, (r.z1 - r.z0) as f64);
            let (dx, dz) = (px - r.x0 as f64, pz - r.z0 as f64);
            if dx * dx + dz * dz > (vx.abs() + vz.abs() + 3.0).powi(2) {
                continue;
            }
            let u = ((dx * vx + dz * vz) / (vx * vx + vz * vz).max(1e-6)).clamp(0.0, 1.0);
            if (dx - vx * u).span(dz - vz * u) <= r.half_w as f64 {
                let h = r.h0 as f64 + (r.h1 - r.h0) as f64 * u;
                slab(if r.is_elevated { h - 1.35 } else { h }, h);
            }
        }
        ((floor > f64::MIN).then_some(floor), (ceil < f64::MAX).then_some(ceil))
    }

    /// Only what can matter to somebody within `reach` of `p`: nearly nothing, where the whole cell holds thousands of things.
    pub fn around(&self, p: DVec3, reach: f64) -> CellRoadCollider {
        let rel = p.sub(self.center);
        let (px, pz) = (rel.dot(self.east), rel.dot(self.north));
        // Vehicles are a few metres wide themselves
        let r = reach + 8.0;
        let near = |x: f64, z: f64, size: f64| (x - px).abs().max((z - pz).abs()) < r + size;
        let along = |x0: f64, z0: f64, x1: f64, z1: f64, size: f64| {
            let r = r + size;
            px > x0.min(x1) - r && px < x0.max(x1) + r && pz > z0.min(z1) - r && pz < z0.max(z1) + r
        };
        CellRoadCollider {
            center: self.center,
            east: self.east,
            north: self.north,
            up: self.up,
            segments: self.segments.iter().filter(|s| along(s.x0, s.z0, s.x1, s.z1, s.half_w)).cloned().collect(),
            junction_pads: self.junction_pads.iter().filter(|j| near(j[0], j[1], j[2])).copied().collect(),
            lot_pads: self.lot_pads.clone(),
            buildings: self.buildings.iter().filter(|b| near(b.x as f64, b.z as f64, (b.width + b.ramp_len) as f64)).copied().collect(),
            cylinders: self.cylinders.iter().filter(|c| near(c.x as f64, c.z as f64, c.radius as f64)).copied().collect(),
            oriented_boxes: self.oriented_boxes.iter().filter(|b| near(b.x as f64, b.z as f64, (b.half_w + b.half_d) as f64)).copied().collect(),
            rail_barriers: self.rail_barriers.iter().filter(|b| along(b.x0 as f64, b.z0 as f64, b.x1 as f64, b.z1 as f64, b.half_w as f64)).copied().collect(),
            bed: RoadBed::default(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.segments.is_empty()
            && self.junction_pads.is_empty()
            && self.lot_pads.is_empty()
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
        if self.segments.is_empty() && self.junction_pads.is_empty() && self.lot_pads.is_empty() {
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
            let dist = (px - cx).span(pz - cz);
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
                let d = (px - jp[0]).span(pz - jp[1]);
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

        if best.is_none() {
            best = self.lot_pads.iter().filter_map(|p| p.under(px, pz)).filter(|h| ref_alt_m >= h - 4.5).map(|h| (h, false, 0.0)).next();
        }

        // Enterable Building Interior Floor, Grounded Sloped Entrance Ramp, Walkable Staircase & 2nd-Floor Mezzanine!
        for b in &self.buildings {
            let ramp_len = b.ramp_len as f64;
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
            if ref_alt_m > base_h + spec.interior_top - 0.6 || lx < 0.0 && ref_alt_m > base_h + spec.mezz_y {
                // On the stairs to the upper storeys, or up there
                if let Some(t) = Tower::of(&spec, (b.top_h - b.base_h) as f64, b.zone, b.arch) {
                    let y = ref_alt_m - base_h;
                    let s = t.storeys[t.storey_at(y - 0.3).max(1) - 1];
                    let within = lx.abs() < s.hw && lz.abs() < s.hd && y < t.storeys[t.storeys.len() - 1].top;
                    if within && (y > spec.interior_top - 0.6 || t.on_stairs(lx, lz)) {
                        let (foot, head) = t.footing(lx, y - 0.3, lz);
                        best = Some((base_h + foot, false, 0.0));
                        ceiling = Some(base_h + head);
                        continue;
                    }
                }
            }
            let floor_abs = base_h + spec.floor_y;
            let ceil_abs = base_h + spec.interior_top;
            let porch_z = spec.half_d + crate::hero_building::PORCH_M;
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
            let d = (px - (rb.x0 as f64 + vx * t)).span(pz - (rb.z0 as f64 + vz * t));
            if d <= rb.half_w as f64 {
                let under = (rb.h0 as f64 + (rb.h1 - rb.h0) as f64 * t) - 1.35;
                if under > ref_alt_m {
                    ceiling = Some(ceiling.map_or(under, |c| c.min(under)));
                }
            }
        }

        (best, ceiling)
    }

    /// How far a car sticks out over the edge of this cell's nearest bridge deck (negative: well on it),
    /// and the way back.
    fn deck_overhang(&self, pos_abs: DVec3, car_alt_m: f64, car_radius: f64) -> Option<(f64, DVec3)> {
        let rel = pos_abs.sub(self.center);
        let (px, pz) = (rel.dot(self.east), rel.dot(self.north));
        let mut best: Option<(f64, DVec3)> = None;
        for seg in self.segments.iter().filter(|s| s.is_bridge) {
            let pad = seg.half_w + 4.5;
            if px < seg.x0.min(seg.x1) - pad || px > seg.x0.max(seg.x1) + pad
                || pz < seg.z0.min(seg.z1) - pad || pz > seg.z0.max(seg.z1) + pad
            {
                continue;
            }
            let (cx, cz, dist, t) = seg.closest_point_t(px, pz);
            let deck_h = seg.h0 + (seg.h1 - seg.h0) * t;
            let over = dist - (seg.half_w - car_radius * 0.72).max(2.0);
            if (car_alt_m - deck_h).abs() < 4.5 && dist < seg.half_w + 3.5 && best.map_or(true, |b| over < b.0) {
                let back = self.east.scale(cx - px).add(self.north.scale(cz - pz));
                best = Some((over, back.scale(1.0 / dist.max(1e-4))));
            }
        }
        best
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

        let on_foot = car_radius < ON_FOOT_R;
        let over = |margin: f64| if on_foot { -CLIMB_M } else { margin };
        let tall = if on_foot { 1.75 } else { 2.0 };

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
            if on_foot && car_alt_m > base_h + spec.body_top - CLIMB_M {
                continue;
            }

            let mut loc_px = 0.0f64;
            let mut loc_pz = 0.0f64;
            let mut b_hit = false;

            let walk_in = (b.arch as usize) < crate::voxel_city::NUM_ENTERABLE_ARCHETYPES;
            let height = (b.top_h - b.base_h) as f64;
            let y = car_alt_m - base_h;
            let tower = if on_foot && walk_in && y > spec.mezz_y - 0.8 && lx.abs() < hw && lz.abs() < hd { Tower::of(&spec, height, b.zone, b.arch) } else { None };
            let k = tower.as_ref().map_or(0, |t| t.storey_at(y - 0.3));
            let up = tower.as_ref().filter(|t| (k > 0 || t.on_stairs(lx, lz) && y > spec.interior_top - 0.9) && { let s = t.storeys[k.max(1) - 1]; lx.abs() < s.hw && lz.abs() < s.hd && y < s.top + 0.5 });
            if let Some(t) = up {
                let s = t.storeys[k.max(1) - 1];
                let mut test = |x0: f64, z0: f64, x1: f64, z1: f64| {
                    if let Some((x, z)) = push_circle_aabb(lx + loc_px, lz + loc_pz, car_radius, x0, z0, x1, z1) {
                        loc_px += x;
                        loc_pz += z;
                        b_hit = true;
                    }
                };
                test(-hw, -hd, hw, -s.hd);
                test(-hw, s.hd, hw, hd);
                test(-hw, -hd, -s.hw, hd);
                test(s.hw, -hd, hw, hd);
                for w in t.walls(k) {
                    test(w[0], w[1], w[2], w[3]);
                }
                if k > 0 && !t.on_stairs(lx, lz) {
                    for q in &crate::interior::cached(&spec, height, b.zone, b.arch, b.seed, k).blocks {
                        if q.y0 < y + 1.2 && q.y1 > y + 0.4 {
                            test(q.x0, q.z0, q.x1, q.z1);
                        }
                    }
                }
            } else if walk_in && car_alt_m < base_h + spec.interior_top {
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
                if on_foot && lx.abs() < hw && lz.abs() < hd {
                    // The foot of the stairs that go on from the gallery
                    if let Some(t) = &tower {
                        if y > t.base - 0.6 {
                            for w in t.walls(0) {
                                test_wall(w[0], w[1], w[2], w[3]);
                            }
                        }
                    }
                    // Furniture
                    for q in &crate::interior::cached(&spec, height, b.zone, b.arch, b.seed, 0).blocks {
                        if q.y0 < y + 1.2 && q.y1 > y + 0.4 {
                            test_wall(q.x0, q.z0, q.x1, q.z1);
                        }
                    }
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
                let wlen = wx.span(wz);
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
            if let Some((push, n)) = guardrail_push(std::iter::once(self), pos_abs, car_alt_m, car_radius) {
                total_push = total_push.add(push);
                hit_nrm = hit_nrm.add(n);
                any_hit = true;
            }
        }

        // 3. Solid Cylinder Obstacles (Forest & Park Tree Trunks, Landmarks, Railway Piers, Catenary Poles, Street Props!)
        for cyl in &self.cylinders {
            if car_alt_m + tall < (cyl.base_h as f64) || car_alt_m > (cyl.top_h as f64) + over(0.5) {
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
            if car_alt_m + tall < (ob.base_h as f64) || car_alt_m > (ob.top_h as f64) + over(0.5) {
                continue;
            }
            let dx = px - (ob.x as f64);
            let dz = pz - (ob.z as f64);
            let max_r = (ob.half_w as f64).span(ob.half_d as f64) + car_radius + 0.5;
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
                let wlen = wx.span(wz);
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
            if on_foot && !rb.is_elevated {
                continue;
            }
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
                car_alt_m + 2.2 >= rail_h - 1.35 && car_alt_m <= rail_h + over(2.2)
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
    /// Towns whose sheet reaches into the cell.
    pub plans: Vec<Rc<CityPlan>>,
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
        Self { dim: DIM, extent, step, cells, has_urban, has_forest, plans: Vec::new() }
    }

    /// Slope and river under a road. In town they come from the survey, so that every cell agrees on them.
    pub fn road_ground(&self, d: DVec3, x: f64, z: f64) -> GroundSample {
        let mut g = self.sample(x, z);
        if let Some(s) = self.plans.iter().find_map(|p| p.ground_near(d)) {
            g = GroundSample { slope: s.slope, grad_x: s.grad_x, grad_z: s.grad_z, river: s.river, canyon: s.canyon, ..g };
        }
        g
    }

    /// Zone, ring (0 centre .. 1 limit) and plan of the town a point belongs to.
    pub fn town(&self, d: DVec3) -> (MapZone, f64, Option<&Rc<CityPlan>>) {
        self.plans
            .iter()
            .map(|p| {
                let (x, z) = p.local(d);
                (p.zone_at(x, z), p.ring_at(x, z), Some(p))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap_or((MapZone::None, f64::INFINITY, None))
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
    /// Phase of the traffic light, where there is one.
    pub signal: Option<u8>,
    pub is_roundabout: bool,
    pub arm_count: u8,
}

/// The green middle of a roundabout.
#[derive(Clone, Copy, Debug)]
pub struct Island {
    pub x: f64,
    pub z: f64,
    pub r: f64,
    /// Height in the middle, and round the edge from the east over the north.
    pub h: f64,
    pub ring: [f64; 8],
    /// 0 a fountain, 1 a bed of flowers, 2 trees.
    pub plan: u8,
}

impl Island {
    pub fn height(&self, x: f64, z: f64) -> f64 {
        let (dx, dz) = (x - self.x, z - self.z);
        let a = (dz.atan2(dx) / std::f64::consts::TAU).rem_euclid(1.0) * 8.0;
        let i = a as usize % 8;
        let edge = self.ring[i] + (self.ring[(i + 1) % 8] - self.ring[i]) * a.fract();
        self.h + (edge - self.h) * (dx.hypot(dz) / self.r).min(1.0)
    }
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

pub struct CellRoadNetwork {
    pub segments: Vec<RoadSegment>,
    pub lot_edges: Vec<RoadSegment>,
    /// The way each of them really takes: `[x, z, metres from its start]`.
    pub stretches: Vec<Vec<[f64; 3]>>,
    /// Roads just outside, which the cells around own.
    pub beyond: Vec<RoadSegment>,
    pub junction_pads: Vec<[f64; 4]>,
    pub lot_pads: Vec<LotPad>,
    pub prop_junctions: Vec<PropJunctionArm>,
    pub islands: Vec<Island>,
    /// Kerbs, stops and railings of the car parks.
    pub lot_items: Vec<crate::furniture::Placed>,
    pub verts: Vec<f32>,
    pub indices: Vec<u32>,
    pub east: DVec3,
    pub north: DVec3,
    pub up: DVec3,
    /// The shape of the ground along roads and rails.
    pub bed: RoadBed,
}

impl CellRoadNetwork {
    /// Middle and direction of the street at `u` (`0..1`) of stretch `i`, round its bends.
    pub fn on_stretch(&self, i: usize, u: f64) -> (f64, f64, f64, f64) {
        let p = &self.stretches[i];
        let s = u * p[p.len() - 1][2];
        let k = p.partition_point(|q| q[2] < s).clamp(1, p.len() - 1);
        let (a, b) = (p[k - 1], p[k]);
        let l = (b[2] - a[2]).max(1e-6);
        let v = (s - a[2]) / l;
        let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
        let n = dx.hypot(dz).max(1e-6);
        (a[0] + dx * v, a[1] + dz * v, dx / n, dz / n)
    }

    /// How far stretch `i` strays from the straight line between its ends.
    pub fn bulge(&self, i: usize) -> f64 {
        let e = &self.lot_edges[i];
        self.stretches[i].iter().map(|p| e.dist_to_point(p[0], p[1])).fold(0.0, f64::max)
    }

    /// Height of the shaped ground at a point of the cell.
    fn ground(&self, d: DVec3, x: f64, z: f64) -> f64 {
        self.bed.grade(x, z, terrain_height(d.x, d.y, d.z, FINE_M), FINE_M).0
    }

    pub fn empty(up: DVec3) -> Self {
        let ref_a = if up.y.abs() < 0.92 { DVec3::Y } else { DVec3::X };
        let east = ref_a.cross(up).normalize();
        let north = up.cross(east).normalize();
        Self {
            segments: Vec::new(),
            lot_edges: Vec::new(),
            stretches: Vec::new(),
            beyond: Vec::new(),
            junction_pads: Vec::new(),
            islands: Vec::new(),
            lot_items: Vec::new(),
            lot_pads: Vec::new(),
            prop_junctions: Vec::new(),
            verts: Vec::new(),
            indices: Vec::new(),
            east,
            north,
            up,
            bed: RoadBed::default(),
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
            // The mesh rounds off the edges of banks, so look a little to every side
            let raw = terrain_height(d.x, d.y, d.z, FINE_M);
            let gh = [(0.0, 0.0), (2.2, 0.0), (-2.2, 0.0), (0.0, 2.2), (0.0, -2.2)]
                .iter()
                .map(|o| self.bed.grade(x + o.0, z + o.1, raw, FINE_M).0)
                .fold(f64::MIN, f64::max);
            // Slim slope-safe walkway profile so curved terrain bumps NEVER bury mid-span stone pavers!
            let natural_h = gh + 0.13 + (gs.slope * 2.2).min(0.32);
            // Smoothly ramp the last `blend_len` meters straight onto the parent street's EXACT `street_deck_h`!
            let rem_to_street = (1.0 - t) * dist;
            let u_st = (1.0 - rem_to_street / blend_len).clamp(0.0, 1.0);
            let smooth_st = u_st * u_st * (3.0 - 2.0 * u_st);
            let target_st_h = street_deck_h + 0.012;
            let h = (natural_h * (1.0 - smooth_st) + target_st_h * smooth_st).max(gh + 0.08);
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

    /// Mown grass of a park with a path in from the street (`shader_id = 10`); `f` points to the street. The shader
    /// is given metres across and ahead of the middle.
    pub fn add_lawn(&mut self, cell_center: DVec3, cell_dir: DVec3, x: f64, z: f64, f: (f64, f64), half: f64) {
        const N: usize = 4;
        let at = |i: usize| half * (2.0 * i as f64 / N as f64 - 1.0);
        let base = (self.verts.len() / ROAD_VERTEX_STRIDE) as u32;
        let mut pts = Vec::with_capacity((N + 1) * (N + 1));
        for j in 0..=N {
            for i in 0..=N {
                let (a, b) = (at(i), at(j));
                let (px, pz) = (x + f.1 * a + f.0 * b, z - f.0 * a + f.1 * b);
                let d = tangent_to_dir(cell_dir, self.east, self.north, px, pz);
                pts.push(d.scale(R_EARTH + self.ground(d, px, pz) + 0.09).sub(cell_center));
            }
        }
        let p = |i: usize, j: usize| pts[j * (N + 1) + i];
        for j in 0..=N {
            for i in 0..=N {
                let across = p((i + 1).min(N), j).sub(p(i.max(1) - 1, j));
                let ahead = p(i, (j + 1).min(N)).sub(p(i, j.max(1) - 1));
                let n = across.cross(ahead).normalize();
                let n = if n.dot(self.up) < 0.0 { n.neg() } else { n };
                let q = p(i, j);
                self.verts.extend_from_slice(&[
                    q.x as f32, q.y as f32, q.z as f32, n.x as f32, n.y as f32, n.z as f32, at(i) as f32, at(j) as f32, 10.0,
                ]);
            }
        }
        let ccw = p(1, 0).sub(p(0, 0)).cross(p(0, 1).sub(p(0, 0))).dot(self.up) >= 0.0;
        for j in 0..N as u32 {
            for i in 0..N as u32 {
                let a = base + j * (N as u32 + 1) + i;
                let (b, c, d) = (a + 1, a + N as u32 + 2, a + N as u32 + 1);
                self.indices.extend_from_slice(&if ccw { [a, b, c, a, c, d] } else { [a, c, b, a, d, c] });
            }
        }
    }

    /// Emit a striped asphalt Parking Lot (`駐車場`, `shader_id = 9.0`) with a flush driveway apron
    /// connecting directly into the adjacent street asphalt with `n_cols` painted stalls.
    /// `(fwd_x, fwd_z)` points FROM the lot back curb OUTWARD toward the street (`v = 1 -> v = 0`).
    #[allow(clippy::too_many_arguments)]
    pub fn add_parking_lot(
        &mut self,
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
    ) {
        let n_cols = n_cols.clamp(1, 10);
        let east = self.east;
        let north = self.north;
        let up = self.up;
        let rx = fwd_z;
        let rz = -fwd_x;

        let front_x = lot_cx + fwd_x * half_d;
        let front_z = lot_cz + fwd_z * half_d;
        let front_d = (street_x - front_x).hypot(street_z - front_z);
        let pad = LotPad::fit(lot_cx, lot_cz, (fwd_x, fwd_z), half_w, half_d, street_deck_h, |x, z| self.ground(tangent_to_dir(cell_dir, east, north, x, z), x, z));
        let lot_h_front = pad.height(0.0, half_d);
        self.lot_pads.push(pad);

        let nx = 2usize;
        let nz = 2usize;
        let mut grid_pts: Vec<DVec3> = Vec::with_capacity((nx + 1) * (nz + 1));
        for iz in 0..=nz {
            // From the front, open to the street, to the back
            let f = half_d * (1.0 - 2.0 * iz as f64 / nz as f64);
            for ix in 0..=nx {
                let r = half_w * (2.0 * ix as f64 / nx as f64 - 1.0);
                let (px, pz) = pad.at(r, f);
                grid_pts.push(tangent_to_dir(cell_dir, east, north, px, pz).scale(R_EARTH + pad.height(r, f)).sub(cell_center));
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

        if !crate::room_shapes::is_plain() {
            use crate::furniture::{placed, Item};
            let on = |r: f64, f: f64| {
                let (x, z) = pad.at(r, f);
                tangent_to_dir(cell_dir, east, north, x, z).scale(R_EARTH + pad.height(r, f)).sub(cell_center)
            };
            let mut out = Vec::new();
            let mut row = |it: Item, a: (f64, f64), c: (f64, f64), bay: f64, tint: [f64; 3], high: bool| {
                let l = (a.0 - c.0).hypot(a.1 - c.1);
                let n = (l / bay).round().max(1.0);
                for k in 0..n as i32 {
                    let at = |t: f64| (a.0 + (c.0 - a.0) * t, a.1 + (c.1 - a.1) * t);
                    let (p, q, m) = (at(k as f64 / n), at((k + 1) as f64 / n), at((k as f64 + 0.5) / n));
                    if high {
                        // A railing where one could fall
                        let (x, z) = pad.at(m.0, m.1);
                        if pad.height(m.0, m.1) - self.ground(tangent_to_dir(cell_dir, east, north, x, z), x, z) < 0.55 { continue }
                    }
                    let v = on(q.0, q.1).sub(on(p.0, p.1));
                    out.push(placed(it, on(p.0, p.1), 1.0, v, tint));
                }
            };
            let (w, d) = (half_w - 0.08, half_d - 0.08);
            for (a, c) in [((-w, -d), (w, -d)), ((-w, d), (-w, -d)), ((w, -d), (w, d))] {
                row(Item::Edging, a, c, 1.0, [0.50, 0.49, 0.46], false);
                row(Item::DeckRail, a, c, 1.55, [0.5; 3], true);
            }
            for k in 0..n_cols {
                let mid = half_w * (2.0 * (k as f64 + 0.5) / n_cols as f64 - 1.0);
                let f = (-0.24 * half_d - 2.05).max(0.5 - half_d);
                row(Item::WheelStop, (mid - 0.85, f), (mid + 0.85, f), 2.0, [0.56, 0.55, 0.52], false);
            }
            self.lot_items.extend(out);
        }

        // Low walls down to the ground at the back and the sides, and in front beside the way in
        let ap_hw = (half_w * 0.72).clamp(2.2, 4.2);
        let ends = [([-half_w, -half_d], [half_w, -half_d]), ([-half_w, half_d], [-half_w, -half_d]), ([half_w, -half_d], [half_w, half_d]),
            ([-ap_hw, half_d], [-half_w, half_d]), ([half_w, half_d], [ap_hw, half_d])];
        for (a, c) in ends {
            let n = ((a[0] - c[0]).hypot(a[1] - c[1]) / 2.2).ceil().max(1.0) as usize;
            let at = |i: usize| {
                let u = i as f64 / n as f64;
                let (r, f) = (a[0] + (c[0] - a[0]) * u, a[1] + (c[1] - a[1]) * u);
                let (px, pz) = pad.at(r, f);
                let d = tangent_to_dir(cell_dir, east, north, px, pz);
                let top = pad.height(r, f);
                let soil = self.ground(d, px, pz).min(top) - 0.45;
                (d.scale(R_EARTH + top).sub(cell_center), d.scale(R_EARTH + soil).sub(cell_center))
            };
            let line: Vec<_> = (0..=n).map(at).collect();
            for w in line.windows(2) {
                let ((p0, b0), (p1, b1)) = (w[0], w[1]);
                let out_n = p1.sub(p0).cross(up).normalize();
                let shade_n = out_n.scale(0.50).add(up.scale(0.866)).normalize();
                let out = out_n.scale(0.05);
                let sb = (self.verts.len() / ROAD_VERTEX_STRIDE) as u32;
                for (sp, suv) in [(p0, [0.0f32, 0.0]), (b0.add(out), [1.0, 0.0]), (b1.add(out), [1.0, 1.0]), (p1, [0.0, 1.0])] {
                    self.verts.extend_from_slice(&[
                        sp.x as f32, sp.y as f32, sp.z as f32,
                        shade_n.x as f32, shade_n.y as f32, shade_n.z as f32,
                        suv[0], suv[1], k_curb,
                    ]);
                }
                self.indices.extend_from_slice(&[sb, sb + 1, sb + 2, sb, sb + 2, sb + 3]);
            }
        }

        // Flush asphalt driveway apron (`shader_id = 4.0`) bridging smoothly from lot front right onto the street!
        if front_d > 0.3 && front_d < 34.0 {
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
            let tilt = lot_r.add(up.scale(pad.across)).scale(ap_hw);
            let a0 = c_f.sub(tilt);
            let a1 = c_f.add(tilt);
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
    }

    pub fn is_clear_of_roads(&self, px: f64, pz: f64, radius: f64, margin: f64) -> bool {
        let rm = radius + margin;
        for seg in self.segments.iter().chain(&self.beyond) {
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
pub fn road_base_lift(slope: f64) -> f64 {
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

/// End of a road that is there already: the middle of its deck, the way up, and where the road goes on from there.
#[derive(Clone, Copy)]
struct Socket {
    x: f64,
    z: f64,
    d: DVec3,
    h: f64,
    dx: f64,
    dz: f64,
}

#[derive(Clone, Copy)]
struct JunctionArm {
    angle: f64,
    kind: RoadKind,
    setback: f64,
    signal: Option<u8>,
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
    let gs = cache.road_ground(d, x, z);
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
    given: Option<(&[Socket], f64)>,
) {
    let k = arms.len();
    let east = net.east;
    let north = net.north;
    let up = net.up;
    let deck_lift = 0.015;
    // Between roads that are there already the deck lies as high as they do, elsewhere on the ground
    let place = |cache: &CellTerrainCache, cell_center: DVec3, cell_dir: DVec3, east: DVec3, north: DVec3, x: f64, z: f64, lift: f64| match given {
        None => road_pt_nrm_fast(cache, cell_center, cell_dir, east, north, x, z, lift),
        Some((ends, middle)) => {
            let near = |px: f64, pz: f64| {
                let (mut s, mut w) = (0.0, 0.0);
                for (ex, ez, h) in ends.iter().map(|e| (e.x, e.z, e.h)).chain([(jx, jz, middle)]) {
                    let q = 1.0 / ((ex - px).powi(2) + (ez - pz).powi(2) + 1e-6);
                    s += h * q;
                    w += q;
                }
                s / w
            };
            let d = tangent_to_dir(cell_dir, east, north, x, z);
            let h = near(x, z);
            let g = ((near(x + 2.0, z) - near(x - 2.0, z)) / 4.0, (near(x, z + 2.0) - near(x, z - 2.0)) / 4.0);
            (d.scale(R_EARTH + h).sub(cell_center), d.sub(east.scale(g.0)).sub(north.scale(g.1)).normalize(), h)
        }
    };

    let (c_pos, c_nrm, c_h) = place(cache, cell_center, cell_dir, east, north, jx, jz, deck_lift);
    let mut max_r = 8.0f64;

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
    for (i, a) in arms.iter().enumerate() {
        let end = given.map(|(e, _)| e[i]);
        let (dx, dz) = end.map_or((a.angle.cos(), a.angle.sin()), |e| (e.dx, e.dz));
        // Right vector `D x up` in `(east, north)` tangent plane = `(dz, -dx)`!
        let rx = dz;
        let rz = -dx;
        let hw = a.kind.half_width();
        let aw = hw * a.kind.asphalt_frac();
        let (sx, sz) = end.map_or((jx + dx * a.setback, jz + dz * a.setback), |e| (e.x, e.z));
        max_r = max_r.max(a.setback + hw * 0.5);
        if k >= 3 && given.is_none() {
            net.prop_junctions.push(PropJunctionArm {
                sx,
                sz,
                dx,
                dz,
                half_w: hw,
                kind: a.kind,
                signal: a.signal,
                is_roundabout: false,
                arm_count: k as u8,
            });
        }

        // Compute exact flat cross-section at socket center `(sx, sz)` matching `emit_road_polyline` to 0.000mm!
        let (cs, s_nrm, _) = place(cache, cell_center, cell_dir, east, north, sx, sz, deck_lift);
        let (cs, ds) = end.map_or_else(|| (cs, tangent_to_dir(cell_dir, east, north, sx, sz)), |e| (e.d.scale(R_EARTH + e.h).sub(cell_center), e.d));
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
    if given.is_none() {
        net.junction_pads.push([jx, jz, max_r, c_h]);
    }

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
        let (c_cw, n_cw, _) = place(cache, cell_center, cell_dir, east, north, cw_in_cx, cw_in_cz, deck_lift);
        let d_cw = tangent_to_dir(cell_dir, east, north, cw_in_cx, cw_in_cz);
        let dir3_i = east.scale(gi.dx).add(north.scale(gi.dz)).normalize();
        let right3_i = dir3_i.cross(d_cw).normalize();
        let aw_i = arms[i].kind.half_width() * arms[i].kind.asphalt_frac();
        let p_ir = c_cw.add(right3_i.scale(aw_i));
        let p_il = c_cw.sub(right3_i.scale(aw_i));

        // Where a side road joins, nobody on the through road stops
        let paint = if given.is_some() { 4.0 } else { 5.0 };
        let v0 = push_road_vert(&mut net.verts, gi.p_ar, gi.s_nrm, 1.0, 0.0, paint);
        let v1 = push_road_vert(&mut net.verts, gi.p_al, gi.s_nrm, -1.0, 0.0, paint);
        let v2 = push_road_vert(&mut net.verts, p_il, n_cw, -1.0, 1.0, paint);
        let v3 = push_road_vert(&mut net.verts, p_ir, n_cw, 1.0, 1.0, paint);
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
            let (pi, ni, _) = place(cache, cell_center, cell_dir, east, north, ix, iz, deck_lift);
            let (po, no, _) = place(cache, cell_center, cell_dir, east, north, ox, oz, deck_lift);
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

}

/// Compute deterministic roundabout radii & socket setback for `(arm_count, is_highway)`:
/// Scales smoothly across 1..6 arms for both urban streets and 4-lane Inter-City Expressways!
#[inline]
pub fn roundabout_dims(arm_count: usize, is_highway: bool) -> (f64, f64, f64, f64, f64, f64) {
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
    setback: f64,
) {
    let m = arms.len();
    if m == 0 {
        return;
    }
    let east = net.east;
    let north = net.north;
    let up = net.up;
    let is_highway = arms.iter().any(|a| a.kind == RoadKind::Highway);
    let (r_island, r_asphalt, r_walk, sb, cw_r, deck_lift) = roundabout_dims(m, is_highway);
    // The plan may have reserved a wider circle than the arms that were finally built need
    let (r_island, r_asphalt, r_walk, cw_r) = (r_island + setback - sb, r_asphalt + setback - sb, r_walk + setback - sb, cw_r + setback - sb);
    const ISLAND_CURB: f64 = 0.11;
    const N_MOUTH: usize = 6;
    const N_FILLET: usize = 4;

    let (c_pos, c_nrm, c_h) = road_pt_nrm_fast(cache, cell_center, cell_dir, east, north, jx, jz, deck_lift + ISLAND_CURB);
    net.junction_pads.push([jx, jz, setback + 3.0, c_h - ISLAND_CURB]);
    let island = Island {
        x: jx, z: jz, r: r_island, h: c_h, plan: if r_island > 9.5 { 2 } else { (crate::noise::hash3a((jx * 3.0) as i32, (jz * 3.0) as i32, 17, m as i32) > 0.5) as u8 },
        ring: std::array::from_fn(|i| {
            let (s, c) = (i as f64 * std::f64::consts::FRAC_PI_4).sin_cos();
            road_pt_nrm_fast(cache, cell_center, cell_dir, east, north, jx + c * r_island, jz + s * r_island, deck_lift + ISLAND_CURB).2
        }),
    };
    net.islands.push(island);
    // For the paint: how wide the island is, and what is planted on it
    let told = (r_island + 100.0 * island.plan as f64) as f32;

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
        isl_top_idx.push(push_road_vert(&mut net.verts, pi_t, ni_t, 1.0, told, 7.0));
        r_in_pts.push(pr_i);
        r_out_pts.push(pr_o);
        r_out_nrms.push(nr_o);
        w_out_pts.push(pw_o);
        w_out_nrms.push(nw_o);
    }

    // 3. Emit Central Island + Circular 2-Lane Roadway (`kind = 6.0`) + Curbed Outer Sidewalk (`kind = 3.0`)
    let c_idx = push_road_vert(&mut net.verts, c_pos, c_nrm, 0.0, told, 7.0);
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
        net.prop_junctions.push(PropJunctionArm {
            sx,
            sz,
            dx,
            dz,
            half_w: hw,
            kind: a.kind,
            signal: None,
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

}

/// One cross-section of a road: where it is, how high the ground and the deck are.
#[derive(Clone, Copy)]
pub struct RoadPt {
    pub x: f64,
    pub z: f64,
    pub d: DVec3,
    pub ground_h: f64,
    pub deck_h: f64,
    pub river: f64,
    pub is_bridge: bool,
    pub s_along: f64,
}

impl RoadPt {
    #[allow(clippy::too_many_arguments)]
    pub fn new(x: f64, z: f64, d: DVec3, ground_h: f64, slope: f64, river: f64, kind: RoadKind, s_along: f64) -> Self {
        let base = ground_h + road_base_lift(slope);
        RoadPt { x, z, d, ground_h, deck_h: base + kind.layer_bias_m(), river, is_bridge: river > 0.07 || base < 5.0, s_along }
    }
}

/// Lift the parts of a main road that cross water or a hollow into arched viaducts. Both ends stay put.
pub fn raise_bridges(pts: &mut [RoadPt], kind: RoadKind) {
    let n = pts.len();
    if matches!(kind, RoadKind::Local | RoadKind::Alley) || n < 4 {
        return;
    }
    let ends = (pts[0].deck_h, pts[n - 1].deck_h);
    for i in 1..(n - 1) {
        let avg_bank = 0.5 * (pts[i.saturating_sub(3)].ground_h + pts[(i + 3).min(n - 1)].ground_h);
        if avg_bank - pts[i].ground_h > 5.5 || pts[i].river > 0.07 || pts[i].ground_h < 4.5 {
            pts[i].is_bridge = true;
        }
    }
    let mut i = 0;
    while i < n {
        if !pts[i].is_bridge {
            i += 1;
            continue;
        }
        let mut j = i;
        while j < n && pts[j].is_bridge {
            j += 1;
        }
        let a = i.saturating_sub(2);
        let b = (j + 1).min(n - 1);
        let h_a = pts[a].deck_h.max(8.5);
        let h_b = pts[b].deck_h.max(8.5);
        let span_len = (pts[b].s_along - pts[a].s_along).max(1.0);
        let clearance = if kind == RoadKind::Highway { 12.0 } else { 8.5 };
        let arch_h = (span_len * 0.032).clamp(2.5, clearance);
        let (s_a, s_n) = (pts[a].s_along, pts[n - 1].s_along);
        for p in &mut pts[a..=b] {
            let u = ((p.s_along - s_a) / span_len).clamp(0.0, 1.0);
            let s = (u * std::f64::consts::PI).sin();
            // Climb no faster than one in eight from either end of the road
            let climb = p.s_along.min(s_n - p.s_along) * 0.125;
            let clear = if p.is_bridge { 6.5f64.min(climb) } else { 0.16 };
            p.deck_h = (h_a + (h_b - h_a) * u + arch_h * s * s).max(p.ground_h.max(0.0) + clear);
            if p.deck_h - p.ground_h > 1.8 {
                p.is_bridge = true;
            }
        }
        i = j;
    }
    pts[0].deck_h = ends.0;
    pts[n - 1].deck_h = ends.1;
}

/// Straight polyline of a cell's own access road (ports and the like).
fn emit_road_polyline(
    net: &mut CellRoadNetwork,
    cache: &CellTerrainCache,
    cell_center: DVec3,
    cell_dir: DVec3,
    pts: &[(f64, f64)],
    kind: RoadKind,
) {
    let (east, north) = (net.east, net.north);
    let mut line: Vec<RoadPt> = Vec::with_capacity(pts.len() * 4);
    for w in pts.windows(2) {
        let len = (w[1].0 - w[0].0).hypot(w[1].1 - w[0].1);
        let steps = ((len / 7.0).ceil() as usize).max(1);
        for k in line.len().min(1)..=steps {
            let t = k as f64 / steps as f64;
            let (x, z) = (w[0].0 + (w[1].0 - w[0].0) * t, w[0].1 + (w[1].1 - w[0].1) * t);
            let s = line.last().map_or(0.0, |p| p.s_along + (x - p.x).hypot(z - p.z));
            let d = tangent_to_dir(cell_dir, east, north, x, z);
            let gs = cache.road_ground(d, x, z);
            // Down the bank of the road it leaves, too
            line.push(RoadPt::new(x, z, d, net.ground(d, x, z), gs.slope, gs.river, kind, s));
        }
    }
    raise_bridges(&mut line, kind);
    emit_ribbon(net, cell_center, &line, kind, &[], &|d| dir_to_tangent(cell_dir, east, north, d), &|_| true);
}

/// Build the stretches of a road whose midpoints satisfy `mine` as one watertight mitred ribbon, with rails
/// and piers on bridges. Bends share their vertices, also across cells. `here` maps into the cell's plane. What lies in
/// `open`, from and to along the road, is left to the junction there.
fn emit_ribbon(
    net: &mut CellRoadNetwork,
    cell_center: DVec3,
    line: &[RoadPt],
    kind: RoadKind,
    open: &[(f64, f64)],
    here: &dyn Fn(DVec3) -> (f64, f64),
    mine: &dyn Fn(DVec3) -> bool,
) {
    let n = line.len();
    if n < 2 {
        return;
    }
    let own: Vec<bool> = line.windows(2).map(|w| mine(w[0].d.add(w[1].d).normalize())).collect();
    let samples: Vec<RoadPt> = line
        .iter()
        .map(|p| {
            let (x, z) = here(p.d);
            RoadPt { x, z, ..*p }
        })
        .collect();
    let hw = kind.half_width();
    // Half a cell is about 620 m
    const NEAR_M: f64 = 720.0;
    for (w, _) in samples.windows(2).zip(&own).filter(|(w, own)| !**own && w[0].x.abs().max(w[0].z.abs()) < NEAR_M) {
        net.beyond.push(RoadSegment {
            x0: w[0].x, z0: w[0].z, x1: w[1].x, z1: w[1].z, h0: w[0].deck_h, h1: w[1].deck_h, half_w: hw, kind,
            is_bridge: w[0].is_bridge || w[1].is_bridge,
        });
    }
    if !own.iter().any(|o| *o) {
        return;
    }
    let east = net.east;
    let north = net.north;
    let up = net.up;

    // The road ends where its turning circle begins
    let stop = open.iter().filter(|o| o.1 + 0.1 > samples[n - 1].s_along).map(|o| o.0).fold(f64::MAX, f64::min);
    // ~55 m stretches of kerb for street furniture
    if kind != RoadKind::Highway {
        let mut start = 0;
        let n = samples.iter().take_while(|s| s.s_along <= stop + 0.25).count();
        for i in 1..n {
            let dist = samples[i].s_along - samples[start].s_along;
            if dist >= 50.0 || (i + 1 == n && dist >= 20.0) {
                let (a, b) = (&samples[start], &samples[i]);
                if mine(a.d.add(b.d).normalize()) {
                    net.stretches.push(samples[start..=i].iter().map(|p| [p.x, p.z, p.s_along - a.s_along]).collect());
                    net.lot_edges.push(RoadSegment {
                        x0: a.x, z0: a.z, x1: b.x, z1: b.z, h0: a.deck_h, h1: b.deck_h, half_w: hw, kind,
                        is_bridge: samples[start..=i].iter().any(|p| p.is_bridge),
                    });
                }
                start = i;
            }
        }
    }
    for i in (0..n - 1).filter(|&i| own[i] && samples[i].s_along < stop) {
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
        // Piers keep their rhythm along the whole road, whoever builds them
        let pier = (s0.is_bridge || s1.is_bridge) && s1.s_along >= next_pier_s && (s1.deck_h - s1.ground_h) > 2.4;
        if pier {
            next_pier_s = s1.s_along + 36.0;
        }
        if !own[i] || open.iter().any(|o| s0.s_along > o.0 - 1e-6 && s1.s_along < o.1 + 1e-6) {
            continue;
        }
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

            if pier {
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

/// A street or side road of a town, and where along it junctions take its place.
pub(crate) struct Laid<'a> {
    pub kind: RoadKind,
    pub line: std::borrow::Cow<'a, [RoadPt]>,
    pub open: Vec<(f64, f64)>,
    pub spur: bool,
    /// The circle at the end of the approach to a station.
    pub turn: Option<Turn>,
}

/// Where a side road leaves another road: the point on that road, and of each arm its kind, its end and the next point
/// of the road beyond.
pub(crate) struct Mouth {
    pub at: RoadPt,
    pub arms: [(RoadKind, RoadPt, RoadPt); 3],
}

/// Where the approach road of a station ends: a circle to turn in, on the slope of the road.
pub(crate) struct Turn {
    pub at: RoadPt,
    /// Direction of the road in the plan, and how much it climbs.
    pub way: (f64, f64),
    pub grade: f64,
}

impl Turn {
    const ISLAND: f64 = 2.3;
    const ROADWAY: f64 = 8.2;
    pub const WALK: f64 = 10.0;
    /// From its middle to the end of the road.
    const BACK: f64 = 7.0;

    pub fn of(l: &[RoadPt]) -> Option<Turn> {
        let end = l.last()?.s_along;
        if end < 45.0 {
            return None;
        }
        let (at, from) = (along(l, end - Self::BACK), along(l, end - Self::BACK - Self::ROADWAY));
        let (dx, dz) = (at.x - from.x, at.z - from.z);
        let run = dx.hypot(dz);
        let turn = Turn { at, way: (dx / run, dz / run), grade: (at.deck_h - from.deck_h) / run };
        (!at.is_bridge && !from.is_bridge && turn.grade.abs() < 0.16).then_some(turn)
    }

    /// Two points through the circle, for the ground under it.
    pub fn bed(&self, plan: &CityPlan) -> [RoadPt; 2] {
        [-0.7, 0.7].map(|k| {
            let s = k * Self::WALK;
            let (x, z) = (self.at.x + self.way.0 * s, self.at.z + self.way.1 * s);
            RoadPt { x, z, d: plan.dir_at(x, z), deck_h: self.at.deck_h + self.grade * s, s_along: s, ..self.at }
        })
    }
}

/// Draws a turning circle; `way` is its direction in the plane of the cell.
fn emit_turn(net: &mut CellRoadNetwork, cell_center: DVec3, cell_dir: DVec3, (jx, jz): (f64, f64), way: (f64, f64), t: &Turn) {
    const KERB: f64 = 0.12;
    const N: usize = 48;
    let (east, north, up) = (net.east, net.north, net.up);
    let height = |x: f64, z: f64| t.at.deck_h + 0.012 + t.grade * (x * way.0 + z * way.1);
    let point = |x: f64, z: f64, lift: f64| tangent_to_dir(cell_dir, east, north, jx + x, jz + z).scale(R_EARTH + height(x, z) + lift).sub(cell_center);
    let nrm = up.sub(east.scale(way.0 * t.grade)).sub(north.scale(way.1 * t.grade)).normalize();
    let round = |i: usize, r: f64| { let (s, c) = (i as f64 / N as f64 * std::f64::consts::TAU).sin_cos(); (c * r, s * r) };
    let on = |i: usize, r: f64, lift: f64| { let (x, z) = round(i, r); point(x, z, lift) };
    net.junction_pads.push([jx, jz, Turn::WALK, t.at.deck_h]);
    net.islands.push(Island {
        x: jx, z: jz, r: Turn::ISLAND, h: t.at.deck_h + KERB, plan: 1,
        ring: std::array::from_fn(|i| { let (x, z) = round(i * N / 8, Turn::ISLAND); height(x, z) + KERB }),
    });
    let told = (Turn::ISLAND + 100.0) as f32;
    let quad = |net: &mut CellRoadNetwork, p: [DVec3; 4], n: DVec3, uv: [[f32; 2]; 4], kind: f32| {
        let b = [0, 1, 2, 3].map(|k| push_road_vert(&mut net.verts, p[k], n, uv[k][0], uv[k][1], kind));
        net.indices.extend_from_slice(&[b[0], b[1], b[2], b[0], b[2], b[3]]);
    };
    let mid = push_road_vert(&mut net.verts, point(0.0, 0.0, KERB), nrm, 0.0, told, 7.0);
    let half = RoadKind::Local.half_width();
    for i in 0..N {
        let (a, b) = (i, i + 1);
        let (p, q) = (on(a, Turn::ISLAND, KERB), on(b, Turn::ISLAND, KERB));
        let (u, v) = (push_road_vert(&mut net.verts, p, nrm, 1.0, told, 7.0), push_road_vert(&mut net.verts, q, nrm, 1.0, told, 7.0));
        net.indices.extend_from_slice(&[mid, u, v]);
        let m = { let (s, c) = ((i as f64 + 0.5) / N as f64 * std::f64::consts::TAU).sin_cos(); (c, s) };
        let out = east.scale(m.0).add(north.scale(m.1));
        quad(net, [on(a, Turn::ISLAND, -0.05), on(b, Turn::ISLAND, -0.05), q, p], out, [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], 3.0);
        // The roadway
        quad(net, [on(a, Turn::ISLAND, 0.0), on(a, Turn::ROADWAY, 0.0), on(b, Turn::ROADWAY, 0.0), on(b, Turn::ISLAND, 0.0)], nrm, [[0.5, 0.5]; 4], 4.0);
        // Pavement round it, but for the mouth of the road
        let aside = (m.0 * way.1 - m.1 * way.0).abs() * Turn::WALK;
        if m.0 * way.0 + m.1 * way.1 < 0.0 && aside < half {
            continue;
        }
        let (v0, v1) = (i as f32 * 1.1, (i + 1) as f32 * 1.1);
        quad(net, [on(a, Turn::ROADWAY, 0.0), on(a, Turn::WALK, 0.0), on(b, Turn::WALK, 0.0), on(b, Turn::ROADWAY, 0.0)], nrm, [[0.0, v0], [1.0, v0], [1.0, v1], [0.0, v1]], 3.0);
        push_curb_skirt(&mut net.verts, &mut net.indices, on(a, Turn::WALK, 0.0), on(b, Turn::WALK, 0.0), up);
    }
}

/// The point `s` along a road.
fn along(l: &[RoadPt], s: f64) -> RoadPt {
    let i = l.partition_point(|p| p.s_along <= s).clamp(1, l.len() - 1);
    let (a, b) = (&l[i - 1], &l[i]);
    let t = ((s - a.s_along) / (b.s_along - a.s_along).max(1e-9)).clamp(0.0, 1.0);
    let mix = |p: f64, q: f64| p + (q - p) * t;
    RoadPt {
        x: mix(a.x, b.x), z: mix(a.z, b.z), d: a.d.scale(1.0 - t).add(b.d.scale(t)).normalize(), ground_h: mix(a.ground_h, b.ground_h), deck_h: mix(a.deck_h, b.deck_h),
        river: mix(a.river, b.river), is_bridge: a.is_bridge || b.is_bridge, s_along: s,
    }
}

/// Makes `s` a point of the road, unless there is one within a hand's breadth, and tells where it is now.
fn split(l: &mut Vec<RoadPt>, s: f64) -> usize {
    let i = l.partition_point(|p| p.s_along < s - 0.1);
    if i < l.len() && (l[i].s_along - s).abs() <= 0.1 {
        return i;
    }
    let p = along(l, s);
    l.insert(i, p);
    i
}

/// All streets and side roads of a town but the expressways. Side roads begin at the kerb of another road: there both are
/// opened for a proper junction, if there is room for it.
pub(crate) fn branches(plan: &CityPlan) -> (Vec<Laid<'_>>, Vec<Mouth>) {
    let mut roads: Vec<Laid> = plan
        .edges
        .iter()
        .enumerate()
        .filter(|e| e.1.kind != RoadKind::Highway)
        .map(|(i, e)| Laid { kind: e.kind, line: std::borrow::Cow::Borrowed(plan.profile(i)), open: vec![], spur: false, turn: None })
        .filter(|r| r.line.len() > 1)
        .collect();
    let streets = roads.len();
    roads.extend(plan.spurs.iter().map(|s| Laid { kind: s.kind, line: std::borrow::Cow::Owned(plan.spur_deck(s)), open: vec![], spur: true, turn: None }).filter(|r| r.line.len() > 1));
    let mut mouths = Vec::new();
    for me in streets..roads.len() {
        let foot = roads[me].line[0];
        // The road it starts from: closest stretch and how far along
        let mut host: Option<(f64, usize, f64)> = None;
        for (i, r) in roads.iter().enumerate().filter(|(i, _)| *i != me) {
            for w in r.line.windows(2) {
                let (vx, vz) = (w[1].x - w[0].x, w[1].z - w[0].z);
                let t = (((foot.x - w[0].x) * vx + (foot.z - w[0].z) * vz) / (vx * vx + vz * vz).max(1e-9)).clamp(0.0, 1.0);
                let d = (w[0].x + vx * t - foot.x).hypot(w[0].z + vz * t - foot.z);
                if d < r.kind.half_width() + 1.0 && host.is_none_or(|h| d < h.0) {
                    host = Some((d, i, w[0].s_along + (w[1].s_along - w[0].s_along) * t));
                }
            }
        }
        let Some((_, i, s)) = host else { continue };
        let (hw, mw) = (roads[i].kind.half_width(), roads[me].kind.half_width());
        let end = roads[i].line[roads[i].line.len() - 1].s_along;
        let mine = roads[me].line[roads[me].line.len() - 1].s_along;
        if end < 2.0 * mw + 12.0 || mine < hw + 24.0 {
            continue;
        }
        let j = along(&roads[i].line, s);
        // The angle at which they meet, with corners as wide as it needs
        let (p, q, o) = (along(&roads[i].line, (s - 8.0).max(0.0)), along(&roads[i].line, (s + 8.0).min(end)), along(&roads[me].line, hw + 8.0));
        let unit = |x: f64, z: f64| { let l = x.hypot(z).max(1e-9); (x / l, z / l) };
        let (h, m) = (unit(q.x - p.x, q.z - p.z), unit(o.x - j.x, o.z - j.z));
        let sin = (h.0 * m.1 - h.1 * m.0).abs().max(0.42);
        let cos = h.0 * m.0 + h.1 * m.1;
        let lean = |c: f64, w: f64| w * (c / sin).max(0.0);
        let (back, on) = (((mw + 4.0) / sin + lean(-cos, hw)).min(34.0), ((mw + 4.0) / sin + lean(cos, hw)).min(34.0));
        let (from, to) = ((s - back).max(0.0), (s + on).min(end));
        // Short arms at the ends of a street would leave no junction at all
        if s - from < 3.0 || to - s < 3.0 || roads[i].open.iter().any(|o| from < o.1 + 0.5 && to > o.0 - 0.5) {
            continue;
        }
        // Out along the side road until it is clear of the corners
        let want = (hw + 4.0) / sin + lean(cos.abs(), mw);
        let l = &roads[me].line;
        let mut out = 1.0;
        while out < mine - 6.0 && { let p = along(l, out); (p.x - j.x).hypot(p.z - j.z) < want } {
            out += 0.5;
        }
        if out >= mine - 6.0 || roads[me].open.iter().any(|o| out > o.0) {
            continue;
        }
        if [from, s, to].iter().any(|s| along(&roads[i].line, *s).is_bridge) || along(l, out).is_bridge {
            continue;
        }
        let (a, b) = { let l = roads[i].line.to_mut(); let a = split(l, from); (a, split(l, to)) };
        let c = split(roads[me].line.to_mut(), out);
        let (h, l) = (&roads[i].line, &roads[me].line);
        // At its very end a road goes on as it came
        let beyond = |l: &[RoadPt], i: usize, back: bool| match (back, i) {
            (true, 0) => RoadPt { d: l[0].d.scale(2.0).sub(l[1].d).normalize(), ..l[0] },
            (true, _) => l[i - 1],
            (false, _) if i + 1 == l.len() => RoadPt { d: l[i].d.scale(2.0).sub(l[i - 1].d).normalize(), ..l[i] },
            _ => l[i + 1],
        };
        let kinds = (roads[i].kind, roads[me].kind);
        mouths.push(Mouth { at: j, arms: [(kinds.0, h[a], beyond(h, a, true)), (kinds.0, h[b], beyond(h, b, false)), (kinds.1, l[c], beyond(l, c, false))] });
        let (from, to, out) = (h[a].s_along, h[b].s_along, l[c].s_along);
        roads[i].open.push((from, to));
        roads[me].open.push((0.0, out));
    }
    for r in &mut roads[streets..] {
        let end = r.line[r.line.len() - 1];
        let Some(turn) = plan.turn(&r.line) else { continue };
        let from = end.s_along - Turn::BACK - Turn::ROADWAY + 0.35;
        if r.open.iter().all(|o| o.1 < from - 4.0) {
            split(r.line.to_mut(), from);
            r.open.push((from - 0.2, end.s_along));
            r.turn = Some(turn);
        }
    }
    (roads, mouths)
}

/// Everything needed to draw the roads of one cell: the plans of the towns it touches and the highways between.
///
/// Towns are planned as a whole (`city_plan`); a cell only builds the junctions standing on its ground and the
/// stretches of road whose midpoint it owns, so neighbours meet without gaps or doubles.
pub fn build_cell_road_network(key: TileKey, cell_dir: DVec3, cell_center: DVec3) -> (CellRoadNetwork, CellTerrainCache) {
    let mut net = CellRoadNetwork::empty(cell_dir);
    let (east, north) = (net.east, net.north);
    let half_cell_m = (std::f64::consts::FRAC_PI_2 * R_EARTH / ((1u64 << key.level) as f64)) * 0.56;
    let mut cache = CellTerrainCache::build(cell_dir, east, north, half_cell_m + 60.0);
    let reach = half_cell_m * 1.42;
    cache.plans = plans_near(cell_dir, reach);
    let mine = |d: DVec3| sphere_dir_to_tile_key(d, key.level) == key;
    let here = |d: DVec3| dir_to_tangent(cell_dir, east, north, d);

    for pi in 0..cache.plans.len() {
        // The junctions of a town follow its own survey, also where two sheets overlap
        cache.plans.swap(0, pi);
        let plan = cache.plans[0].clone();
        let to_cell = |x: f64, z: f64| here(plan.dir_at(x, z));
        for n in &plan.nodes {
            if !mine(plan.dir_at(n.x, n.z)) {
                continue;
            }
            let (jx, jz) = to_cell(n.x, n.z);
            let mut arms: Vec<JunctionArm> = n
                .arms
                .iter()
                .enumerate()
                .filter(|(_, a)| match a.to {
                    ArmTo::Edge(_) => true,
                    // The other end may have found no room for this road
                    ArmTo::Gate(g) => gate_trunk(&plan, g as usize).is_some(),
                })
                .map(|(_, a)| {
                    let (qx, qz) = to_cell(n.x + a.angle.cos() * 40.0, n.z + a.angle.sin() * 40.0);
                    JunctionArm { angle: (qz - jz).atan2(qx - jx).rem_euclid(std::f64::consts::TAU), kind: a.kind, setback: a.setback, signal: a.signal }
                })
                .collect();
            if arms.len() < 2 || arms.iter().all(|a| a.setback == 0.0) {
                continue;
            }
            arms.sort_by(|a, b| a.angle.total_cmp(&b.angle));
            if n.roundabout {
                emit_roundabout_prefab(&mut net, &cache, cell_center, cell_dir, jx, jz, &arms, arms[0].setback);
            } else {
                emit_filleted_junction_prefab(&mut net, &cache, cell_center, cell_dir, jx, jz, &arms, None);
            }
        }
        let (cx, cz) = plan.local(cell_dir);
        // Roads with the openings where others branch off them. Expressways have a mesh of their own
        let (roads, mouths) = branches(&plan);
        for m in mouths.iter().filter(|m| mine(m.at.d)) {
            let (jx, jz) = here(m.at.d);
            let mut ends: Vec<(f64, RoadKind, Socket)> = m
                .arms
                .iter()
                .map(|(kind, p, on)| {
                    let ((x, z), (ox, oz)) = (here(p.d), here(on.d));
                    let l = (ox - x).hypot(oz - z).max(1e-6);
                    ((z - jz).atan2(x - jx).rem_euclid(std::f64::consts::TAU), *kind, Socket { x, z, d: p.d, h: p.deck_h, dx: (ox - x) / l, dz: (oz - z) / l })
                })
                .collect();
            ends.sort_by(|a, b| a.0.total_cmp(&b.0));
            let arms: Vec<JunctionArm> = ends.iter().map(|(angle, kind, e)| JunctionArm { angle: *angle, kind: *kind, setback: (e.x - jx).hypot(e.z - jz), signal: None }).collect();
            let sockets: Vec<Socket> = ends.iter().map(|e| e.2).collect();
            emit_filleted_junction_prefab(&mut net, &cache, cell_center, cell_dir, jx, jz, &arms, Some((&sockets, m.at.deck_h)));
        }
        let (cx, cz) = plan.local(cell_dir);
        for r in &roads {
            let near = |p: &RoadPt| (p.x - cx).hypot(p.z - cz) < reach + 30.0;
            let l = &r.line;
            if if r.spur { l.iter().any(near) } else { near(&l[0]) || near(&l[l.len() / 2]) || near(&l[l.len() - 1]) } {
                emit_ribbon(&mut net, cell_center, l, r.kind, &r.open, &here, &mine);
            }
            if let Some(t) = r.turn.as_ref().filter(|t| mine(t.at.d)) {
                let at = here(t.at.d);
                let on = here(cache.plans[0].dir_at(t.at.x + t.way.0 * 10.0, t.at.z + t.way.1 * 10.0));
                let l = (on.0 - at.0).hypot(on.1 - at.1);
                emit_turn(&mut net, cell_center, cell_dir, at, ((on.0 - at.0) / l, (on.1 - at.1) / l), t);
            }
        }
        cache.plans.swap(0, pi);
    }
    for t in trunks_near(cell_dir, reach) {
        emit_ribbon(&mut net, cell_center, &t.pts, t.kind, &[], &here, &mine);
    }
    (net, cache)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What is kept at hand answers as the whole cell does, for all who are not farther off than they may be.
    #[test]
    fn what_is_at_hand_is_enough() {
        let (mut asked, mut stood, mut pushed) = (0, 0, 0);
        for (lat, lon) in [(18.9535f64, 138.5211f64), (28.3904, 131.5118), (30.705045, -109.945729)] {
            let (a, o) = (lat.to_radians(), lon.to_radians());
            let d = DVec3::new(a.cos() * o.cos(), a.sin(), a.cos() * o.sin());
            let cell = crate::scatter::build_tile_scatter(crate::tiles::sphere_dir_to_tile_key(d, crate::scatter::SCATTER_LEVEL), true).1;
            let k = &cell.collider;
            assert!(!k.is_empty());
            let mut s = 7u32;
            let mut rnd = |w: f64| { s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223); ((s >> 8) as f64 / 16_777_216.0 - 0.5) * 2.0 * w };
            for _ in 0..400 {
                let mid = k.center.add(k.east.scale(rnd(650.0))).add(k.north.scale(rnd(650.0)));
                let near = k.around(mid, 44.0);
                for _ in 0..12 {
                    let p = mid.add(k.east.scale(rnd(16.9))).add(k.north.scale(rnd(16.9)));
                    let g = p.normalize();
                    let alt = crate::terrain::terrain_height(g.x, g.y, g.z, 5.45) + 4.0 + rnd(6.0);
                    let p = g.scale(R_EARTH + alt);
                    asked += 1;
                    let deck = k.query_road_deck(p, alt);
                    stood += deck.0.is_some() as u32;
                    assert_eq!(deck, near.query_road_deck(p, alt));
                    assert_eq!(k.foothold(p, alt), near.foothold(p, alt));
                    for size in [0.3, 2.4, 4.0] {
                        for bridge in [false, true] {
                            let q = k.resolve_obstacles(p, alt, size, bridge).map(|q| (q.0.x, q.0.y, q.0.z, q.1.x, q.1.y, q.1.z));
                            pushed += q.is_some() as u32;
                            assert_eq!(q, near.resolve_obstacles(p, alt, size, bridge).map(|q| (q.0.x, q.0.y, q.0.z, q.1.x, q.1.y, q.1.z)));
                        }
                    }
                }
            }
        }
        println!("{asked} places, {stood} on something, {pushed} pushed away");
        assert!(stood > 500 && pushed > 200);
    }

    #[test]
    fn side_roads_join_at_proper_junctions() {
        let (mut spurs, mut made) = (0, 0);
        for n in [8226255u32, 21725295, 16415569, 18582417, 6653135, 12356592, 5082352, 20479504, 9861360, 21006992, 16286832, 17465232] {
            let Some(hub) = crate::settlement::settlement_by_number(n) else { continue };
            let plan = crate::city_plan::plan_of(&hub);
            let (roads, mouths) = branches(&plan);
            spurs += plan.spurs.len();
            made += mouths.len();
            for r in &roads {
                assert!(r.line.windows(2).all(|w| w[1].s_along > w[0].s_along), "points of a road out of order");
            }
            for m in &mouths {
                for (_, p, on) in &m.arms {
                    let away = p.d.dist(m.at.d) * R_EARTH;
                    assert!((2.5..60.0).contains(&away), "arm {away:.1} m from its junction");
                    assert!((p.deck_h - m.at.deck_h).abs() < 1.0 + 0.2 * away, "step of {:.1} m", p.deck_h - m.at.deck_h);
                    assert!(on.d.dist(m.at.d) > p.d.dist(m.at.d), "an arm leads back into the junction");
                }
            }
        }
        println!("{made} of {spurs} side roads have a junction");
        assert!(made * 10 >= spurs * 7);
    }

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
                arms.push(JunctionArm { angle: ang, kind, setback: 18.0, signal: Some(0) });
            }
            let before = net.prop_junctions.len();
            emit_filleted_junction_prefab(&mut net, &cache, center, dir, 0.0, 0.0, &arms, None);
            assert_eq!(net.prop_junctions.len() - before, m, "filleted {m}-way");
            let before = net.prop_junctions.len();
            emit_roundabout_prefab(&mut net, &cache, center, dir, 90.0, 0.0, &arms, roundabout_dims(m, false).3);
            assert_eq!(net.prop_junctions.len() - before, m, "urban roundabout {m}-way");

            // Highway 1..6-way Interchange Roundabout
            let hw_arms: Vec<JunctionArm> = (0..m)
                .map(|i| JunctionArm {
                    angle: (i as f64) * std::f64::consts::TAU / (m as f64) + 0.25,
                    kind: RoadKind::Highway,
                    setback: 32.0,
                    signal: None,
                })
                .collect();
            let before = net.prop_junctions.len();
            emit_roundabout_prefab(&mut net, &cache, center, dir, -90.0, 0.0, &hw_arms, roundabout_dims(m, true).3);
            assert_eq!(net.prop_junctions.len() - before, m, "highway interchange {m}-way");
        }
        let v_cnt = (net.verts.len() / ROAD_VERTEX_STRIDE) as u32;
        assert!(v_cnt > 800, "expected rich multi-way prefab vertices");
        assert!(net.indices.iter().all(|&i| i < v_cnt), "road prefab index out of bounds");
    }

    #[test]
    fn test_alleys_connect_flush_to_parent_street_sidewalk_height_and_position() {
        use crate::scatter::{build_tile_scatter, SCATTER_LEVEL};
        use crate::tiles::TileKey;

        let ck0 = crate::settlement::city_cell_near(44.365, -120.595);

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
