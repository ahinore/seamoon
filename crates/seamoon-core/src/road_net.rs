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

use std::collections::VecDeque;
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

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum RoadKind {
    Local = 0,
    Arterial = 1,
    Highway = 2,
}

impl RoadKind {
    #[inline]
    pub fn half_width(self) -> f64 {
        match self {
            RoadKind::Local => 4.2,
            RoadKind::Arterial => 6.6,
            RoadKind::Highway => 9.5,
        }
    }

    #[inline]
    pub fn shader_id(self) -> f32 {
        match self {
            RoadKind::Local => 0.0,
            RoadKind::Arterial => 1.0,
            RoadKind::Highway => 2.0,
        }
    }

    #[inline]
    pub fn layer_bias_m(self) -> f64 {
        match self {
            RoadKind::Local => 0.00,
            RoadKind::Arterial => 0.03,
            RoadKind::Highway => 0.07,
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
    pub radius: f32,
    pub base_h: f32,
    pub top_h: f32,
}

/// Compact per-L13-cell 3D road deck, viaduct guardrail & building collider kept in `TileScatter`.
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
}

impl CellRoadCollider {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.segments.is_empty() && self.junction_pads.is_empty() && self.buildings.is_empty()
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

        // Only fall back to junction pad height if no road segment directly covered `(px, pz)`
        // (avoids unnecessary +5.5cm vertical step bumps when rolling cleanly across intersections!).
        if best.is_none() {
            for jp in &self.junction_pads {
                let d = (px - jp[0]).hypot(pz - jp[1]);
                if d <= jp[2] + 0.35 && ref_alt_m >= jp[3] - 4.5 {
                    if best.map_or(true, |b| d < b.2) {
                        best = Some((jp[3], false, d));
                    }
                }
            }
        }

        (best, ceiling)
    }

    /// Resolve horizontal obstacle collisions against buildings and elevated viaduct parapets/guardrails!
    /// Returns `(push_world_vec, hit_normal_opt)` in absolute tangent meters.
    pub fn resolve_obstacles(
        &self,
        pos_abs: DVec3,
        car_alt_m: f64,
        car_radius: f64,
        on_bridge: bool,
    ) -> Option<(DVec3, DVec3)> {
        if self.buildings.is_empty() && (!on_bridge || self.segments.is_empty()) {
            return None;
        }
        let rel = pos_abs.sub(self.center);
        let px = rel.dot(self.east);
        let pz = rel.dot(self.north);

        let mut total_push = DVec3::ZERO;
        let mut hit_nrm = DVec3::ZERO;
        let mut any_hit = false;

        // 1. Solid building wall collisions (smooth slide-along-wall!)
        for b in &self.buildings {
            if car_alt_m < (b.base_h as f64) - 2.0 || car_alt_m > (b.top_h as f64) + 1.5 {
                continue;
            }
            let dx = px - (b.x as f64);
            let dz = pz - (b.z as f64);
            let min_d = (b.radius as f64) + car_radius;
            let d2 = dx * dx + dz * dz;
            if d2 < min_d * min_d {
                let d = d2.sqrt().max(1e-4);
                let nx = dx / d;
                let nz = dz / d;
                let pen = min_d - d;
                let wn = self.east.scale(nx).add(self.north.scale(nz));
                total_push = total_push.add(wn.scale(pen));
                hit_nrm = hit_nrm.add(wn);
                any_hit = true;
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
    pub moist: f64,
    pub urban: f64,
    pub river: f64,
    pub canyon: f64,
}

pub struct CellTerrainCache {
    dim: usize,
    extent: f64,
    step: f64,
    cells: Vec<GroundSample>,
    pub has_urban: bool,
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
                let slope = ((h_r - h_l).abs() / dx_span).max((h_u - h_d).abs() / dz_span);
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
                cells[i] = GroundSample {
                    h,
                    slope,
                    moist,
                    urban: f.urban,
                    river: f.river,
                    canyon: f.canyon,
                };
            }
        }
        Self { dim: DIM, extent, step, cells, has_urban }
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
            moist: c00.moist * w00 + c10.moist * w10 + c01.moist * w01 + c11.moist * w11,
            urban: c00.urban * w00 + c10.urban * w10 + c01.urban * w01 + c11.urban * w11,
            river: c00.river.max(c10.river).max(c01.river).max(c11.river),
            canyon: c00.canyon * w00 + c10.canyon * w10 + c01.canyon * w01 + c11.canyon * w11,
        }
    }
}

pub struct CellRoadNetwork {
    pub segments: Vec<RoadSegment>,
    pub lot_edges: Vec<RoadSegment>,
    pub junction_pads: Vec<[f64; 4]>,
    pub border_portals: Vec<(f64, f64)>,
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
            junction_pads: Vec::new(),
            border_portals: Vec::new(),
            verts: Vec::new(),
            indices: Vec::new(),
            east,
            north,
            up,
        }
    }

    pub fn is_clear_of_roads(&self, px: f64, pz: f64, radius: f64, margin: f64) -> bool {
        for seg in &self.segments {
            let min_clear = seg.half_w + radius + margin + if seg.is_bridge { 4.5 } else { 0.0 };
            if seg.dist_to_point(px, pz) < min_clear {
                return false;
            }
        }
        for jp in &self.junction_pads {
            let min_clear = jp[2] + radius + margin;
            if (px - jp[0]).hypot(pz - jp[1]) < min_clear {
                return false;
            }
        }
        for &(bx, bz) in &self.border_portals {
            if (px - bx).hypot(pz - bz) < radius + margin + 16.0 {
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
    let base_h = gh + (slope * 8.5).min(1.6) + 0.50;
    let nrm = d.sub(e.scale(sx.clamp(-0.5, 0.5))).sub(n.scale(sz.clamp(-0.5, 0.5))).normalize();
    (gh, base_h, nrm)
}

/// Endpoint-preserving Chaikin corner-cutting smoothing (2 passes -> silky-smooth curved roads,
/// stays strictly inside the convex hull of input control points!).
fn smooth_polyline_chaikin(pts: &[(f64, f64)]) -> Vec<(f64, f64)> {
    if pts.len() < 3 {
        return pts.to_vec();
    }
    let mut cur = pts.to_vec();
    for _ in 0..2 {
        let mut next = Vec::with_capacity(cur.len() * 2);
        next.push(cur[0]);
        for i in 0..(cur.len() - 1) {
            let (ax, az) = cur[i];
            let (bx, bz) = cur[i + 1];
            let len = (bx - ax).hypot(bz - az);
            if len < 6.0 {
                if i > 0 {
                    next.push((ax, az));
                }
                continue;
            }
            if i > 0 {
                next.push((ax * 0.75 + bx * 0.25, az * 0.75 + bz * 0.25));
            }
            if i + 1 < cur.len() - 1 {
                next.push((ax * 0.25 + bx * 0.75, az * 0.25 + bz * 0.75));
            }
        }
        next.push(*cur.last().unwrap());
        cur = next;
    }
    cur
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

/// Find a deterministic urban hub inside a macro Level-11 tile (~6.2 km), cached O(1) per thread!
fn find_l11_city_hub(face: u8, ix: i32, iy: i32) -> Option<(DVec3, f64)> {
    use std::cell::RefCell;
    use std::collections::HashMap;
    thread_local! {
        static HUB_CACHE: RefCell<HashMap<(u8, i32, i32), Option<(DVec3, f64)>>> =
            RefCell::new(HashMap::with_capacity(256));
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
    for py in 0..3 {
        for px in 0..3 {
            let u = u0 + ((px as f64) + 0.5) * (scale / 3.0);
            let v = v0 + ((py as f64) + 0.5) * (scale / 3.0);
            let d = cube_to_sphere_dir(face, u, v);
            let h = terrain_height(d.x, d.y, d.z, 25.0);
            if h < 24.0 || h > 880.0 {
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
            if f.urban > 0.22 && best.map_or(true, |b| f.urban > b.1) {
                best = Some((d, f.urban));
            }
        }
    }
    HUB_CACHE.with(|c| {
        let mut map = c.borrow_mut();
        if map.len() > 2048 {
            map.clear();
        }
        map.insert((face, ix, iy), best);
    });
    best
}

/// Emit a smooth 24-sided, 2-ring SLOPE-CONFORMING Asphalt Intersection Plaza at `(jx, jz)` (`kind = 4.0`)!
/// Every single vertex samples exact world-space road elevation & slope normal -> ZERO floating steps on hills,
/// ZERO octagonal ears sticking past sidewalks, and 100% seamless asphalt match with incoming roads!
fn emit_intersection_pad(
    net: &mut CellRoadNetwork,
    cache: &CellTerrainCache,
    cell_center: DVec3,
    cell_dir: DVec3,
    jx: f64,
    jz: f64,
    radius: f64,
) {
    let gs = cache.sample(jx, jz);
    if gs.river > 0.07 || gs.h < 18.0 {
        return;
    }
    let dc = tangent_to_dir(cell_dir, net.east, net.north, jx, jz);
    let (_, base_c, nrm_c) = iso_road_base_h_world(dc);
    // Subtle +0.022m center lift (beats Arterial +0.03? Wait: arterial deck is base_h + 0.03,
    // so pad center at base_h + 0.048 sits just 1.8 cm above arterial asphalt -> zero Z-fight, imperceptible step!)
    let pad_lift_center = 0.048;
    let pad_lift_mid = 0.044;
    let pad_lift_outer = 0.034; // tapers down flush into road deck at outer perimeter -> ZERO floating rim!
    let pad_h = base_c + pad_lift_center;
    net.junction_pads.push([jx, jz, radius, pad_h]);

    let center = dc.scale(R_EARTH + pad_h).sub(cell_center);
    const SIDES: usize = 24;
    let base = (net.verts.len() / ROAD_VERTEX_STRIDE) as u32;

    // Vertex 0: center (`u = 0.0`)
    net.verts.extend_from_slice(&[
        center.x as f32, center.y as f32, center.z as f32,
        nrm_c.x as f32, nrm_c.y as f32, nrm_c.z as f32,
        0.0, 0.0, 4.0,
    ]);

    // Ring 1: mid-ring (`r * 0.55`, vertices `1..=SIDES`)
    for i in 0..SIDES {
        let a = (i as f64) * std::f64::consts::TAU / (SIDES as f64);
        let vx = jx + a.cos() * radius * 0.55;
        let vz = jz + a.sin() * radius * 0.55;
        let dv = tangent_to_dir(cell_dir, net.east, net.north, vx, vz);
        let (_, bv, nv) = iso_road_base_h_world(dv);
        let p = dv.scale(R_EARTH + bv + pad_lift_mid).sub(cell_center);
        net.verts.extend_from_slice(&[
            p.x as f32, p.y as f32, p.z as f32,
            nv.x as f32, nv.y as f32, nv.z as f32,
            0.55, a as f32, 4.0,
        ]);
    }

    // Ring 2: outer ring (`r * 1.00`, vertices `SIDES+1..=2*SIDES`)
    for i in 0..SIDES {
        let a = (i as f64) * std::f64::consts::TAU / (SIDES as f64);
        let vx = jx + a.cos() * radius;
        let vz = jz + a.sin() * radius;
        let dv = tangent_to_dir(cell_dir, net.east, net.north, vx, vz);
        let (_, bv, nv) = iso_road_base_h_world(dv);
        let p = dv.scale(R_EARTH + bv + pad_lift_outer).sub(cell_center);
        net.verts.extend_from_slice(&[
            p.x as f32, p.y as f32, p.z as f32,
            nv.x as f32, nv.y as f32, nv.z as f32,
            1.0, a as f32, 4.0,
        ]);
    }

    // Inner fan + outer quad ring (CCW around +up)
    let r1 = base + 1;
    let r2 = base + 1 + (SIDES as u32);
    for i in 0..SIDES {
        let iu = i as u32;
        let nu = ((i + 1) % SIDES) as u32;
        net.indices.extend_from_slice(&[base, r1 + iu, r1 + nu]);
        net.indices.extend_from_slice(&[r1 + iu, r2 + iu, r2 + nu, r1 + iu, r2 + nu, r1 + nu]);
    }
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
    // Smooth multi-segment curves with endpoint-preserving Chaikin subdivision -> silky arcs with ZERO sharp bends!
    let smooth_pts = if kind == RoadKind::Highway {
        pts.to_vec()
    } else {
        smooth_polyline_chaikin(pts)
    };
    let mut samples: Vec<Sample> = Vec::with_capacity(smooth_pts.len() * 3);
    let mut s_acc = 0.0f64;
    let sub_len = if kind == RoadKind::Highway { 16.0 } else { 14.0 };

    for i in 0..(smooth_pts.len() - 1) {
        let (x0, z0) = smooth_pts[i];
        let (x1, z1) = smooth_pts[i + 1];
        let seg_l = (x1 - x0).hypot(z1 - z0);
        if seg_l < 0.8 {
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
            let (gh, base_h, _) = iso_road_base_h_world(d);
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

    // Record macro block edges (45..95m) for parcel-first building placement
    if kind != RoadKind::Highway {
        for i in 0..(pts.len() - 1) {
            let (x0, z0) = pts[i];
            let (x1, z1) = pts[i + 1];
            if (x1 - x0).hypot(z1 - z0) >= 18.0 {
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
            }
        }
    }

    // Elevate river/valley spans on highways & arterials into arched viaduct bridges with piers!
    if kind != RoadKind::Local && samples.len() >= 4 {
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
                    .max(samples[k].ground_h.max(0.0) + if samples[k].is_bridge { 6.5 } else { 0.55 });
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
            let drop = 2.2;
            let l0_b = l0.sub(up.scale(drop));
            let l1_b = l1.sub(up.scale(drop));
            let r0_b = r0.sub(up.scale(drop));
            let r1_b = r1.sub(up.scale(drop));
            push_quad(&mut net.verts, &mut net.indices, l1_b, l0_b, l0, l1, right.scale(-1.0), [0.0, v1], [0.0, v0], [1.0, v0], [1.0, v1], k_concrete);
            push_quad(&mut net.verts, &mut net.indices, r0_b, r1_b, r1, r0, right, [0.0, v0], [0.0, v1], [1.0, v1], [1.0, v0], k_concrete);
        }
    }
}

/// Generate the complete Connected Road-First network + shared `CellTerrainCache` for an L13 cell!
pub fn build_cell_road_network(
    key: TileKey,
    cell_dir: DVec3,
    cell_center: DVec3,
    mobile: bool,
) -> (CellRoadNetwork, CellTerrainCache) {
    let mut net = CellRoadNetwork::empty(cell_dir);
    let east = net.east;
    let north = net.north;

    let cell_u_scale = 2.0 / ((1u64 << key.level) as f64);
    let half_cell_m = (std::f64::consts::FRAC_PI_2 * R_EARTH / ((1u64 << key.level) as f64)) * 0.56;
    let cache = CellTerrainCache::build(cell_dir, east, north, half_cell_m + 60.0);

    // ------------------------------------------------------------------
    // 1. Inter-City 4-Lane Expressways (O(1)-cached L11 city hub graph!)
    // ------------------------------------------------------------------
    let shift = key.level.saturating_sub(11);
    let mx = (key.ix >> shift) as i32;
    let my = (key.iy >> shift) as i32;
    let mut hubs: Vec<(DVec3, f64, i32, i32)> = Vec::with_capacity(25);
    for dy in -2..=2 {
        for dx in -2..=2 {
            if let Some((hd, u)) = find_l11_city_hub(key.face, mx + dx, my + dy) {
                hubs.push((hd, u, mx + dx, my + dy));
            }
        }
    }

    if hubs.len() >= 2 {
        for i in 0..hubs.len() {
            let mut nbrs: Vec<(usize, f64)> = Vec::new();
            for j in 0..hubs.len() {
                if i == j {
                    continue;
                }
                let dist_m = hubs[i].0.dist(hubs[j].0) * R_EARTH;
                if dist_m > 2_200.0 && dist_m < 18_500.0 {
                    nbrs.push((j, dist_m));
                }
            }
            nbrs.sort_unstable_by(|a, b| a.1.total_cmp(&b.1));
            for &(j, dist_m) in nbrs.iter().take(2) {
                if j < i {
                    continue;
                }
                let p0_rel = hubs[i].0.scale(R_EARTH).sub(cell_center);
                let p1_rel = hubs[j].0.scale(R_EARTH).sub(cell_center);
                let a = (p0_rel.dot(east), p0_rel.dot(north));
                let b = (p1_rel.dot(east), p1_rel.dot(north));

                let bow = dist_m * 0.16;
                let min_x = a.0.min(b.0) - bow - half_cell_m - 120.0;
                let max_x = a.0.max(b.0) + bow + half_cell_m + 120.0;
                let min_z = a.1.min(b.1) - bow - half_cell_m - 120.0;
                let max_z = a.1.max(b.1) + bow + half_cell_m + 120.0;
                if 0.0 < min_x || 0.0 > max_x || 0.0 < min_z || 0.0 > max_z {
                    continue;
                }

                let edge_seed = hubs[i].2.wrapping_mul(73856093)
                    ^ hubs[i].3.wrapping_mul(19349663)
                    ^ hubs[j].2.wrapping_mul(83492791)
                    ^ hubs[j].3.wrapping_mul(297121507);
                let bend_sgn = (hash3a(hubs[i].2, hubs[j].3, 1, edge_seed) - 0.5) * 2.0;
                let dx = b.0 - a.0;
                let dz = b.1 - a.1;
                let len = dx.hypot(dz).max(1.0);
                let px = -dz / len;
                let pz = dx / len;
                let ctrl = (
                    0.5 * (a.0 + b.0) + px * (dist_m * 0.13 * bend_sgn),
                    0.5 * (a.1 + b.1) + pz * (dist_m * 0.13 * bend_sgn),
                );

                let n_steps = ((dist_m / 70.0).ceil() as usize).clamp(16, 240);
                let clip = half_cell_m + 90.0;
                let mut run: Vec<(f64, f64)> = Vec::new();
                for s in 0..=n_steps {
                    let t = (s as f64) / (n_steps as f64);
                    let omt = 1.0 - t;
                    let x = omt * omt * a.0 + 2.0 * omt * t * ctrl.0 + t * t * b.0;
                    let z = omt * omt * a.1 + 2.0 * omt * t * ctrl.1 + t * t * b.1;
                    if x.abs() <= clip && z.abs() <= clip {
                        run.push((x, z));
                    } else if run.len() >= 2 {
                        emit_road_polyline(&mut net, &cache, cell_center, cell_dir, &run, RoadKind::Highway);
                        run.clear();
                    } else {
                        run.clear();
                    }
                }
                if run.len() >= 2 {
                    emit_road_polyline(&mut net, &cache, cell_center, cell_dir, &run, RoadKind::Highway);
                }
            }
        }
    }

    if !cache.has_urban {
        return (net, cache);
    }

    // ------------------------------------------------------------------
    // 2. Clean 100%-Connected Organic Road Graph + Flush Junction Pads!
    // ------------------------------------------------------------------
    let u0_cell = -1.0 + (key.ix as f64) * cell_u_scale;
    let v0_cell = -1.0 + (key.iy as f64) * cell_u_scale;
    let cell_seed = ((key.face as i32) * 73856093) ^ ((key.ix as i32).wrapping_mul(83492791)) ^ ((key.iy as i32).wrapping_mul(297121507));

    let mut best_hub: Option<(f64, f64, f64)> = None;
    for py in -1..=1 {
        for px in -1..=1 {
            let x = (px as f64) * (half_cell_m * 0.34);
            let z = (py as f64) * (half_cell_m * 0.34);
            let d_h = tangent_to_dir(cell_dir, east, north, x, z);
            if sphere_dir_to_tile_key(d_h, key.level) != key {
                continue;
            }
            let gs = cache.sample(x, z);
            if gs.urban > 0.14 && gs.h >= 24.0 && gs.h < 900.0 && gs.slope < 0.13 && gs.river < 0.08 {
                if best_hub.map_or(true, |b| gs.urban > b.2) {
                    best_hub = Some((x, z, gs.urban));
                }
            }
        }
    }
    let Some((hub_x, hub_z, _)) = best_hub else {
        return (net, cache);
    };

    #[derive(Clone, Copy)]
    struct GraphEdge {
        x0: f64,
        z0: f64,
        x1: f64,
        z1: f64,
        kind: RoadKind,
    }
    let mut graph_edges: Vec<GraphEdge> = Vec::with_capacity(220);
    let mut junctions: Vec<(f64, f64, f64)> = Vec::with_capacity(120);
    let mut branch_pts: Vec<(f64, f64, f64)> = Vec::with_capacity(140);

    // Record a junction pad deduplicated within 16m
    let mut add_junction = |jx: f64, jz: f64, r: f64| {
        for j in &mut junctions {
            if (j.0 - jx).hypot(j.1 - jz) < 16.0 {
                if r > j.2 {
                    j.2 = r;
                }
                return;
            }
        }
        junctions.push((jx, jz, r));
    };

    // 2a. Shared L13 cell-border portals (1 per edge) with exact inward perpendicular normal!
    // Stores `(px, pz, in_x, in_z)` so BOTH neighboring cells meet at `(px, pz)` with exact C1 tangent continuity!
    let mut portals: Vec<(f64, f64, f64, f64)> = Vec::with_capacity(4);
    let border_specs: [(bool, u32, u32, f64, f64); 4] = [
        (true,  key.ix,     key.iy,     u0_cell,                v0_cell),
        (true,  key.ix + 1, key.iy,     u0_cell + cell_u_scale, v0_cell),
        (false, key.ix,     key.iy,     u0_cell,                v0_cell),
        (false, key.ix,     key.iy + 1, u0_cell,                v0_cell + cell_u_scale),
    ];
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
        if gs.urban > 0.14 && gs.h >= 24.0 && gs.h < 900.0 && gs.slope < 0.13 && gs.river < 0.08 {
            // Exact inward normal perpendicular to this CubeSphere border edge!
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
            portals.push((px, pz, ix_d / il, iz_d / il));
            net.border_portals.push((px, pz));
        }
    }

    // 2b. Connect central hub cleanly to every shared border portal via C1-continuous Cubic Bezier arterials!
    // Every arterial arrives STRICTLY PERPENDICULAR to its shared border edge -> ZERO kink, ZERO gray blob at cell borders!
    add_junction(hub_x, hub_z, RoadKind::Arterial.half_width() * 1.04);
    for (pi, &(px, pz, in_x, in_z)) in portals.iter().enumerate() {
        let dx = px - hub_x;
        let dz = pz - hub_z;
        let dist = dx.hypot(dz);
        if dist < 60.0 {
            continue;
        }
        let raw_bend = (hash3a(pi as i32, 7, 13, cell_seed) - 0.5) * 0.16 * dist;
        let perp_x = -dz / dist;
        let perp_z = dx / dist;
        let segs = ((dist / 65.0).ceil() as usize).clamp(5, 12);
        // Cubic Bezier to a 10m straight lead-in point `P_pre = portal + in * 10m`, then straight to `portal`:
        // guarantees EXACT 0.000° perpendicularity at the shared border even after Chaikin smoothing!
        let lead_m = 10.0f64.min(dist * 0.15);
        let pre_x = px + in_x * lead_m;
        let pre_z = pz + in_z * lead_m;
        let mut poly: Vec<(f64, f64)> = Vec::with_capacity(segs + 2);
        for &(h2_frac, try_bend) in &[(0.32, raw_bend), (0.32, -raw_bend), (0.28, 0.0), (0.16, 0.0), (0.0, 0.0)] {
            let h2 = (dist * h2_frac).clamp(0.0, 140.0);
            let c2x = pre_x + in_x * h2;
            let c2z = pre_z + in_z * h2;
            let c1x = hub_x + dx * 0.34 + perp_x * try_bend;
            let c1z = hub_z + dz * 0.34 + perp_z * try_bend;
            poly.clear();
            let mut all_inside = true;
            for s in 0..=segs {
                let t = (s as f64) / (segs as f64);
                let omt = 1.0 - t;
                let omt2 = omt * omt;
                let t2 = t * t;
                let x = omt2 * omt * hub_x + 3.0 * omt2 * t * c1x + 3.0 * omt * t2 * c2x + t2 * t * pre_x;
                let z = omt2 * omt * hub_z + 3.0 * omt2 * t * c1z + 3.0 * omt * t2 * c2z + t2 * t * pre_z;
                if s > 0 {
                    let dp = tangent_to_dir(cell_dir, east, north, x, z);
                    if sphere_dir_to_tile_key(dp, key.level) != key {
                        all_inside = false;
                        break;
                    }
                }
                poly.push((x, z));
            }
            if all_inside {
                poly.push((px, pz));
                break;
            }
        }
        if poly.last().map_or(true, |&(lx, lz)| (lx - px).hypot(lz - pz) > 0.5) {
            poly.push((px, pz));
        }
        for k in 0..(poly.len() - 1) {
            let (ax, az) = poly[k];
            let (bx, bz) = poly[k + 1];
            graph_edges.push(GraphEdge { x0: ax, z0: az, x1: bx, z1: bz, kind: RoadKind::Arterial });
            if k > 0 && k < poly.len() - 2 {
                let ang = (bz - az).atan2(bx - ax);
                branch_pts.push((ax, az, ang));
            }
        }
        // NO junction pad at cell-border portals! Both cells meet C1-seamlessly with matching curbs & lanes!
        emit_road_polyline(&mut net, &cache, cell_center, cell_dir, &poly, RoadKind::Arterial);
    }

    // 2c. Clean Organic Cross-Street Growth (STRICT 52°–128° Junction Angles & 100% Connected Endpoints!)
    #[derive(Clone, Copy)]
    struct GrowthRay {
        x: f64,
        z: f64,
        ang: f64,
        kind: RoadKind,
        depth: u8,
        steps_left: u8,
    }

    let mut queue: VecDeque<GrowthRay> = VecDeque::with_capacity(140);
    for (bi, &(bx, bz, bang)) in branch_pts.iter().enumerate() {
        let side = if hash3a(bi as i32, 3, 5, cell_seed) > 0.5 { 1.0 } else { -1.0 };
        let fork = hash3a(bi as i32, 11, 17, cell_seed);
        // Clean 78..102 deg organic cross-street angle (never acute spaghetti!)
        let turn = side * (1.36 + 0.42 * fork);
        let rk = if bi % 2 == 0 { RoadKind::Arterial } else { RoadKind::Local };
        queue.push_back(GrowthRay {
            x: bx,
            z: bz,
            ang: bang + turn,
            kind: rk,
            depth: 0,
            steps_left: if mobile { 6 } else { 9 },
        });
        queue.push_back(GrowthRay {
            x: bx,
            z: bz,
            ang: bang - turn,
            kind: RoadKind::Local,
            depth: 0,
            steps_left: if mobile { 5 } else { 8 },
        });
    }

    let max_polylines = if mobile { 34 } else { 64 };
    let mut emitted = portals.len();
    let bound = half_cell_m * 0.96;
    let mut ray_id = 0i32;

    while let Some(mut ray) = queue.pop_front() {
        if emitted >= max_polylines || ray.steps_left == 0 {
            continue;
        }
        ray_id += 1;
        let start_x = ray.x;
        let start_z = ray.z;
        let mut poly: Vec<(f64, f64)> = Vec::with_capacity(10);
        poly.push((start_x, start_z));
        let mut connected_end = false;
        let mut hit_radius = ray.kind.half_width();

        for step_i in 0..ray.steps_left {
            let r1 = hash3a(ray_id, step_i as i32, 11, cell_seed);
            let r2 = hash3a(ray_id, step_i as i32, 23, cell_seed);
            let step_len = match ray.kind {
                RoadKind::Arterial => 72.0 + 28.0 * r1,
                _ => 58.0 + 26.0 * r1,
            };

            let d_cur = tangent_to_dir(cell_dir, east, north, ray.x, ray.z);
            let flow = grad_fbm3(d_cur.x * 650.0, d_cur.y * 650.0, d_cur.z * 650.0, SEED + 2237, 2, 0.0, 0.0);
            let curve = flow * 0.18 + (r2 - 0.5) * 0.14;
            let next_ang = ray.ang + curve;
            let dir_x = next_ang.cos();
            let dir_z = next_ang.sin();
            let mut nx = ray.x + dir_x * step_len;
            let mut nz = ray.z + dir_z * step_len;

            if nx.abs() > bound || nz.abs() > bound {
                break;
            }
            // Keep ALL local/arterial growth rays strictly inside THIS L13 cell's true CubeSphere boundary!
            // Prevents any street from spilling into an adjacent cell where that cell's buildings sit!
            let d_next = tangent_to_dir(cell_dir, east, north, nx, nz);
            if sphere_dir_to_tile_key(d_next, key.level) != key {
                break;
            }

            let gs = cache.sample(nx, nz);
            if gs.h < 23.0 || gs.h > 900.0 || gs.slope > 0.135 || gs.river > 0.08 || gs.urban < 0.11 {
                break;
            }

            // 1. Check exact intersection + +42m forward lookahead against all existing road edges!
            // Enforce clean >= 52-deg intersection angle (`cos_par < 0.62`) -> ZERO spaghetti overlaps!
            let look_x = ray.x + dir_x * (step_len + 42.0);
            let look_z = ray.z + dir_z * (step_len + 42.0);
            let mut best_hit: Option<(f64, f64, f64, f64)> = None;
            let mut bad_overlap = false;

            for e in &graph_edges {
                if (e.x0 - ray.x).hypot(e.z0 - ray.z) < 6.0 || (e.x1 - ray.x).hypot(e.z1 - ray.z) < 6.0 {
                    continue;
                }
                let el = (e.x1 - e.x0).hypot(e.z1 - e.z0).max(1e-4);
                let edx = (e.x1 - e.x0) / el;
                let edz = (e.z1 - e.z0) / el;
                let cos_par = (dir_x * edx + dir_z * edz).abs();

                if let Some((t, ix, iz)) = intersect_2d(ray.x, ray.z, look_x, look_z, e.x0, e.z0, e.x1, e.z1) {
                    if cos_par > 0.64 {
                        // Reject acute-angle (<50 deg) grazing intersection!
                        bad_overlap = true;
                        break;
                    }
                    if best_hit.map_or(true, |b| t < b.0) {
                        best_hit = Some((t, ix, iz, e.kind.half_width()));
                    }
                } else {
                    // Keep minimum parallel spacing >= 40m so blocks always fit buildings cleanly!
                    let mx_m = 0.5 * (ray.x + nx);
                    let mz_m = 0.5 * (ray.z + nz);
                    let seg_tmp = RoadSegment { x0: e.x0, z0: e.z0, x1: e.x1, z1: e.z1, h0: 0.0, h1: 0.0, half_w: e.kind.half_width(), kind: e.kind, is_bridge: false };
                    let min_sep = if cos_par > 0.64 { 42.0 } else { 22.0 };
                    if seg_tmp.dist_to_point(mx_m, mz_m) < min_sep {
                        bad_overlap = true;
                        break;
                    }
                }
            }
            if bad_overlap {
                break;
            }

            let mut snapped = false;
            if let Some((_, ix, iz, e_hw)) = best_hit {
                nx = ix;
                nz = iz;
                snapped = true;
                connected_end = true;
                hit_radius = hit_radius.max(e_hw);
            } else {
                // 2. Near-hit perpendicular T-junction snap within 36m
                let mut best_near: Option<(f64, f64, f64, f64)> = None;
                for e in &graph_edges {
                    if (e.x0 - ray.x).hypot(e.z0 - ray.z) < 6.0 || (e.x1 - ray.x).hypot(e.z1 - ray.z) < 6.0 {
                        continue;
                    }
                    let el = (e.x1 - e.x0).hypot(e.z1 - e.z0).max(1e-4);
                    let cos_par = ((dir_x * (e.x1 - e.x0) + dir_z * (e.z1 - e.z0)) / el).abs();
                    if cos_par > 0.64 {
                        continue;
                    }
                    let seg_tmp = RoadSegment { x0: e.x0, z0: e.z0, x1: e.x1, z1: e.z1, h0: 0.0, h1: 0.0, half_w: e.kind.half_width(), kind: e.kind, is_bridge: false };
                    let (cx, cz, d) = seg_tmp.closest_point(nx, nz);
                    if d < 36.0 && (cx - ray.x).hypot(cz - ray.z) > 22.0 {
                        if best_near.map_or(true, |b| d < b.0) {
                            best_near = Some((d, cx, cz, e.kind.half_width()));
                        }
                    }
                }
                if let Some((_, cx, cz, e_hw)) = best_near {
                    nx = cx;
                    nz = cz;
                    snapped = true;
                    connected_end = true;
                    hit_radius = hit_radius.max(e_hw);
                }
            }

            if (nx - ray.x).hypot(nz - ray.z) < 16.0 {
                break;
            }
            poly.push((nx, nz));
            ray.x = nx;
            ray.z = nz;
            ray.ang = next_ang;

            if snapped {
                break;
            }

            if ray.depth < 2 && queue.len() < max_polylines {
                if hash3a(ray_id, step_i as i32, 37, cell_seed) < 0.50 {
                    let side = if hash3a(ray_id, step_i as i32, 53, cell_seed) > 0.5 { 1.0 } else { -1.0 };
                    let fork_r = hash3a(ray_id, step_i as i32, 71, cell_seed);
                    let turn = side * (1.38 + 0.38 * fork_r); // clean 79..101 deg side street
                    queue.push_back(GrowthRay {
                        x: nx,
                        z: nz,
                        ang: next_ang + turn,
                        kind: RoadKind::Local,
                        depth: ray.depth + 1,
                        steps_left: if mobile { 4 } else { 6 },
                    });
                }
            }
        }

        // If ray ended without hitting another road, try a clean perpendicular snap within 64m (or border portal)!
        if !connected_end && poly.len() >= 2 {
            let (lx, lz) = *poly.last().unwrap();
            let (px, pz) = poly[poly.len() - 2];
            let ldir_len = (lx - px).hypot(lz - pz).max(1e-4);
            let ldx = (lx - px) / ldir_len;
            let ldz = (lz - pz) / ldir_len;
            let mut best_close: Option<(f64, f64, f64, f64)> = None;
            for e in &graph_edges {
                if (e.x0 - lx).hypot(e.z0 - lz) < 4.0 || (e.x1 - lx).hypot(e.z1 - lz) < 4.0 {
                    continue;
                }
                if (e.x0 - px).hypot(e.z0 - pz) < 4.0 || (e.x1 - px).hypot(e.z1 - pz) < 4.0 {
                    continue;
                }
                let el = (e.x1 - e.x0).hypot(e.z1 - e.z0).max(1e-4);
                let cos_par = ((ldx * (e.x1 - e.x0) + ldz * (e.z1 - e.z0)) / el).abs();
                if cos_par > 0.70 {
                    continue;
                }
                let seg_tmp = RoadSegment { x0: e.x0, z0: e.z0, x1: e.x1, z1: e.z1, h0: 0.0, h1: 0.0, half_w: e.kind.half_width(), kind: e.kind, is_bridge: false };
                let (cx, cz, d) = seg_tmp.closest_point(lx, lz);
                if d > 14.0 && d < 66.0 {
                    // Only snap forward-ish (`dot > -0.15`), never U-turn backward!
                    let to_dot = ((cx - lx) * ldx + (cz - lz) * ldz) / d;
                    if to_dot > -0.15 {
                        let gs = cache.sample(0.5 * (lx + cx), 0.5 * (lz + cz));
                        if gs.h >= 23.0 && gs.river < 0.08 && gs.slope < 0.14 {
                            if best_close.map_or(true, |b| d < b.0) {
                                best_close = Some((d, cx, cz, e.kind.half_width()));
                            }
                        }
                    }
                }
            }
            if let Some((_, cx, cz, e_hw)) = best_close {
                poly.push((cx, cz));
                connected_end = true;
                hit_radius = hit_radius.max(e_hw);
            }
        }

        // STRICT 100% CONNECTED GRAPH RULE: ONLY commit & emit streets that connect cleanly at BOTH ends!
        // Eliminates EVERY dangling dead-end stub floating in grass!
        if connected_end && poly.len() >= 2 {
            for k in 0..(poly.len() - 1) {
                graph_edges.push(GraphEdge {
                    x0: poly[k].0,
                    z0: poly[k].1,
                    x1: poly[k + 1].0,
                    z1: poly[k + 1].1,
                    kind: ray.kind,
                });
            }
            add_junction(start_x, start_z, RoadKind::Arterial.half_width().max(ray.kind.half_width()) * 0.94);
            let &(ex, ez) = poly.last().unwrap();
            add_junction(ex, ez, hit_radius * 0.94);
            emit_road_polyline(&mut net, &cache, cell_center, cell_dir, &poly, ray.kind);
            emitted += 1;
        }
    }

    // 2d. Emit flush 3D Asphalt Intersection Pads at EVERY hub & T-junction!
    for &(jx, jz, jr) in &junctions {
        emit_intersection_pad(&mut net, &cache, cell_center, cell_dir, jx, jz, jr);
    }

    (net, cache)
}
