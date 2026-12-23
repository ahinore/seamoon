//! Procedural Railway Network, Train Stations & Port/Industrial Freight Rail Generator.
//!
//! Generates:
//! 1. **3D Train Stations (`駅`)**: raised concrete island platforms with yellow safety lines,
//!    arched steel/glass station canopies, overhead concourse bridges, glowing blue/white station
//!    signboards & warm nighttime platform lights (`CityLightUBO`).
//! 2. **3D Railway Tracks (`線路`)**: terrain-hugging crushed-stone ballast bed, spaced sleepers (`枕木`),
//!    twin metallic steel rails, overhead electric catenary masts (`架線柱`), and automatic concrete
//!    railway viaducts over rivers (`高架鉄橋`)!
//! 3. **Connected Corridors**:
//!    - **City Central Station (`中央駅`) ↔ Industrial / Port Freight Station (`貨物・臨海駅`)**
//!    - **City Central Station (`中央駅`) ↔ Stadium / Civic Station (`スタジアム駅`)**
//!    - **Coastal Port Rail Spur (`臨海貨物線`)** right into container port yards
//!    - **Inter-City Trunk Railway (`都市間幹線鉄道`)** connecting neighboring towns!
//! 4. **Runtime Track Paths (`RailTrackPath`)**: exported so multi-car voxel passenger & freight trains
//!    glide smoothly along the exact 3D rail centerline.

use crate::math::DVec3;
use crate::city_plan::dir_to_tangent;
use crate::living_city::{Slot, TrainRun};
use crate::noise::hash3a;
use crate::road_net::{
    tangent_to_dir, CylinderCollider, OrientedBoxCollider, RailBarrierCollider, RoadKind, RoadSegment, SettlementTier,
};
use crate::station::{station_shape, LIFT_M};
use crate::settlement::{cached, settlements_around, CityHubInfo};
use crate::street_props::PROP_VERTEX_STRIDE;
use crate::terrain::{terrain_height, R_EARTH};
use crate::tiles::{sphere_dir_to_tile_key, TileKey};

/// A single continuous 3D railway route polyline (Station A -> Station B) owned by ONE canonical L13 cell!
/// `route_id` globally identifies the route; it has one train, and `run` keeps it clear of those of other lines
/// and `stop_start_m` / `stop_end_m` mark exact station platform centers so trains smoothly brake & stop!
#[derive(Clone)]
pub struct RailTrackPath {
    /// Deterministic global route ID (shared across neighboring L13 cells to guarantee 1 train per track!).
    pub route_id: u64,
    /// `(x_m, z_m, elev_m)` waypoints along the COMPLETE Station-A -> Station-B centerline (in owning cell's tangent meters).
    pub pts: Vec<[f32; 3]>,
    /// Horizontal length: unlike the slope length it does not depend on the roads a cell knows about, which
    /// keeps timetables equal in every cell.
    pub total_len: f32,
    /// Exact center distance along `pts` of Terminal Station A platform (meters).
    pub stop_start_m: f32,
    /// Exact center distance along `pts` of Terminal Station B platform (meters).
    pub stop_end_m: f32,
    pub is_freight: bool,
    pub run: TrainRun,
}

pub struct CellRailNetwork {
    pub verts: Vec<f32>,
    pub indices: Vec<u32>,
    pub lights: Vec<[f32; 4]>,
    pub footprints: Vec<(f64, f64, f64)>,
    /// Station coordinates `(x, z)` so roads connect directly to every station forecourt!
    pub station_points: Vec<(f64, f64)>,
    /// 2D railway track centerline segments `[x0, z0, x1, z1]` inside & near this cell for STRICT
    /// exclusive building / tree / prop clearance (ZERO buildings pierced by tracks!).
    pub rail_segments: Vec<[f64; 4]>,
    /// Exact level crossing (`踏切`) coordinates `(x, z)` placed in this cell.
    pub crossing_points: Vec<(f64, f64)>,
    /// Solid 3D collision primitives for tracks (outside crossings), viaduct piers, catenary poles,
    /// crossing signal masts, and station platforms/headhouses!
    pub rail_barriers: Vec<RailBarrierCollider>,
    pub cylinders: Vec<CylinderCollider>,
    pub oriented_boxes: Vec<OrientedBoxCollider>,
    /// Continuous 3D track polylines for running articulated multi-car voxel trains!
    pub tracks: Vec<RailTrackPath>,
}

impl Default for CellRailNetwork {
    fn default() -> Self {
        Self {
            verts: Vec::new(),
            indices: Vec::new(),
            lights: Vec::new(),
            footprints: Vec::new(),
            station_points: Vec::new(),
            rail_segments: Vec::new(),
            crossing_points: Vec::new(),
            rail_barriers: Vec::new(),
            cylinders: Vec::new(),
            oriented_boxes: Vec::new(),
            tracks: Vec::new(),
        }
    }
}

impl CellRailNetwork {
    /// Minimum 2D distance (meters) from `(x, z)` to any railway track segment in this cell.
    pub fn dist_to_tracks(&self, x: f64, z: f64) -> f64 {
        let mut min_d2 = f64::INFINITY;
        for &[x0, z0, x1, z1] in &self.rail_segments {
            let dx = x1 - x0;
            let dz = z1 - z0;
            let l2 = dx * dx + dz * dz;
            let t = if l2 > 1e-6 {
                (((x - x0) * dx + (z - z0) * dz) / l2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let px = x0 + dx * t;
            let pz = z0 + dz * t;
            let d2 = (x - px) * (x - px) + (z - pz) * (z - pz);
            if d2 < min_d2 {
                min_d2 = d2;
            }
        }
        min_d2.sqrt()
    }

    /// Returns `true` iff a circular footprint of radius `obj_rad` at `(x, z)` clears ALL tracks
    /// by at least `obj_rad + 2.4 + margin` meters (guaranteeing ZERO tracks piercing buildings/trees!).
    #[inline]
    pub fn is_clear_of_rails(&self, x: f64, z: f64, obj_rad: f64, margin: f64) -> bool {
        if self.rail_segments.is_empty() {
            return true;
        }
        self.dist_to_tracks(x, z) >= obj_rad + 2.4 + margin
    }
}

struct RailBuilder<'a> {
    verts: &'a mut Vec<f32>,
    indices: &'a mut Vec<u32>,
    lights: &'a mut Vec<[f32; 4]>,
    origin: DVec3,
    right: DVec3,
    up: DVec3,
    fwd: DVec3,
}

impl<'a> RailBuilder<'a> {
    #[inline]
    fn pt(&self, x: f64, y: f64, z: f64) -> DVec3 {
        self.origin
            .add(self.right.scale(x))
            .add(self.up.scale(y))
            .add(self.fwd.scale(z))
    }

    #[inline]
    fn push_quad(
        &mut self,
        p0: DVec3,
        p1: DVec3,
        p2: DVec3,
        p3: DVec3,
        nrm: DVec3,
        col: [f32; 3],
        emis: f32,
    ) {
        let base = (self.verts.len() / PROP_VERTEX_STRIDE) as u32;
        let e1 = p1.sub(p0);
        let e2 = p2.sub(p0);
        let ccw = e1.cross(e2).dot(nrm) >= 0.0;
        for p in [p0, p1, p2, p3] {
            self.verts.extend_from_slice(&[
                p.x as f32,
                p.y as f32,
                p.z as f32,
                nrm.x as f32,
                nrm.y as f32,
                nrm.z as f32,
                col[0],
                col[1],
                col[2],
                emis,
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

    #[allow(clippy::too_many_arguments)]
    fn add_box(
        &mut self,
        x0: f64,
        x1: f64,
        y0: f64,
        y1: f64,
        z0: f64,
        z1: f64,
        col: [f32; 3],
        emis: f32,
    ) {
        let p000 = self.pt(x0, y0, z0);
        let p100 = self.pt(x1, y0, z0);
        let p110 = self.pt(x1, y1, z0);
        let p010 = self.pt(x0, y1, z0);
        let p001 = self.pt(x0, y0, z1);
        let p101 = self.pt(x1, y0, z1);
        let p111 = self.pt(x1, y1, z1);
        let p011 = self.pt(x0, y1, z1);
        let (r, u, f) = (self.right, self.up, self.fwd);
        self.push_quad(p001, p101, p111, p011, f, col, emis);
        self.push_quad(p100, p000, p010, p110, f.scale(-1.0), col, emis);
        self.push_quad(p101, p100, p110, p111, r, col, emis);
        self.push_quad(p000, p001, p011, p010, r.scale(-1.0), col, emis);
        self.push_quad(p011, p111, p110, p010, u, col, emis);
        self.push_quad(p000, p100, p101, p001, u.scale(-1.0), col, emis);
    }

    /// Emit a thick 3D beam strut connecting local points `a` and `b` with half-width `hw`.
    fn add_strut(&mut self, a: [f64; 3], b: [f64; 3], hw: f64, col: [f32; 3], emis: f32) {
        let pa = self.pt(a[0], a[1], a[2]);
        let pb = self.pt(b[0], b[1], b[2]);
        let dv = pb.sub(pa);
        let len = dv.len();
        if len < 1e-3 {
            return;
        }
        let dir = dv.scale(1.0 / len);
        let ref_v = if dir.dot(self.up).abs() < 0.92 { self.up } else { self.right };
        let u = ref_v.cross(dir).normalize().scale(hw);
        let v = dir.cross(u).normalize().scale(hw);

        let a0 = pa.sub(u).sub(v);
        let a1 = pa.add(u).sub(v);
        let a2 = pa.add(u).add(v);
        let a3 = pa.sub(u).add(v);
        let b0 = pb.sub(u).sub(v);
        let b1 = pb.add(u).sub(v);
        let b2 = pb.add(u).add(v);
        let b3 = pb.sub(u).add(v);

        let nu = u.normalize();
        let nv = v.normalize();
        self.push_quad(a0, a1, b1, b0, nv.scale(-1.0), col, emis);
        self.push_quad(a1, a2, b2, b1, nu, col, emis);
        self.push_quad(a2, a3, b3, b2, nv, col, emis);
        self.push_quad(a3, a0, b0, b3, nu.scale(-1.0), col, emis);
    }
}

/// Exact 2D segment-segment intersection test returning `(ix, iz, t_a, t_b)` when two segments properly intersect.
#[inline]
fn intersect_seg_2d(
    ax0: f64, az0: f64, ax1: f64, az1: f64,
    bx0: f64, bz0: f64, bx1: f64, bz1: f64,
) -> Option<(f64, f64, f64, f64)> {
    let dax = ax1 - ax0;
    let daz = az1 - az0;
    let dbx = bx1 - bx0;
    let dbz = bz1 - bz0;
    let denom = dax * dbz - daz * dbx;
    if denom.abs() < 1e-5 {
        return None;
    }
    let rx = bx0 - ax0;
    let rz = bz0 - az0;
    let ta = (rx * dbz - rz * dbx) / denom;
    let tb = (rx * daz - rz * dax) / denom;
    if (0.0..=1.0).contains(&ta) && (0.0..=1.0).contains(&tb) {
        Some((ax0 + dax * ta, az0 + daz * ta, ta, tb))
    } else {
        None
    }
}

/// Emit one complete Japanese-style Railroad Level Crossing (`踏切`):
/// - Flush steel/concrete crossing deck (`踏切板`) + yellow/black hazard edges + gentle asphalt approach ramps
/// - Twin yellow-and-black striped warning signal masts on BOTH road approaches (`+fwd` & `-fwd`)
/// - Iconic X-shaped yellow/black Crossbuck signs (`踏切警標 ×`)
/// - Twin alternating flashing red warning lamps (`警報灯`, `emis = 10.0 / 11.0`)
/// - Yellow/black striped crossing gate mechanism box & raised barrier boom arm (`遮断機・遮断桿`)!
/// Local frame: `+fwd` = along road, `+right` = across road, origin = crossing center at rail height.
fn emit_railroad_crossing(b: &mut RailBuilder<'_>, road_hw: f64) {
    let deck_col = [0.24, 0.25, 0.27];
    let ramp_col = [0.16, 0.17, 0.19];
    let yellow = [0.96, 0.78, 0.08];
    let black = [0.12, 0.13, 0.15];
    let red_lamp = [1.00, 0.14, 0.10];
    let white = [0.94, 0.95, 0.96];

    let hw = (road_hw + 0.45).clamp(4.0, 10.5);

    // 1. Flush Drivable Grade-Crossing Deck Slab (`踏切板`) + smooth approach aprons!
    b.add_box(-hw, hw, -0.45, 0.34, -2.35, 2.35, deck_col, 0.0);
    for i in 0..8 {
        let x0 = -hw + (i as f64) * (2.0 * hw / 8.0);
        let x1 = x0 + (2.0 * hw / 8.0);
        let c = if i % 2 == 0 { yellow } else { black };
        b.add_box(x0, x1, 0.32, 0.37, 2.15, 2.48, c, 0.0);
        b.add_box(x0, x1, 0.32, 0.37, -2.48, -2.15, c, 0.0);
    }
    b.add_box(-hw, hw, -0.45, 0.16, 2.35, 4.10, ramp_col, 0.0);
    b.add_box(-hw, hw, -0.45, 0.16, -4.10, -2.35, ramp_col, 0.0);

    // 2. Twin Railroad Crossing Signal Masts + Crossbucks + Alternating Red Lamps + Striped Gates!
    for &side in &[-1.0f64, 1.0f64] {
        let mx = side * (road_hw - 0.15).max(3.6);
        let mz = side * 4.15;

        b.add_box(mx - 0.34, mx + 0.34, -0.85, 0.32, mz - 0.34, mz + 0.34, [0.42, 0.43, 0.44], 0.0);
        for bi in 0..7 {
            let y0 = 0.30 + (bi as f64) * 0.50;
            let y1 = y0 + 0.50;
            b.add_box(mx - 0.10, mx + 0.10, y0, y1, mz - 0.10, mz + 0.10, if bi % 2 == 0 { yellow } else { black }, 0.0);
        }

        // Iconic X-shaped Yellow & Black Crossbuck (`踏切警標 ×`) facing approaching traffic!
        let cb_z = mz + side * 0.14;
        b.add_strut([mx - 0.72, 2.68, cb_z], [mx + 0.72, 3.72, cb_z], 0.09, yellow, 0.0);
        b.add_strut([mx - 0.72, 3.72, cb_z], [mx + 0.72, 2.68, cb_z], 0.09, yellow, 0.0);
        b.add_strut([mx - 0.52, 2.82, cb_z + side * 0.03], [mx + 0.52, 3.58, cb_z + side * 0.03], 0.045, black, 0.0);
        b.add_strut([mx - 0.52, 3.58, cb_z + side * 0.03], [mx + 0.52, 2.82, cb_z + side * 0.03], 0.045, black, 0.0);

        // Black Horizontal Lamp Crossbar + Twin Alternating Flashing Red Warning Lamps (`警報灯`)!
        b.add_box(mx - 0.68, mx + 0.68, 2.02, 2.28, mz - 0.12, mz + 0.14, black, 0.0);
        let lamp_z0 = if side > 0.0 { mz + 0.10 } else { mz - 0.24 };
        let lamp_z1 = if side > 0.0 { mz + 0.24 } else { mz - 0.10 };
        b.add_box(mx - 0.62, mx - 0.22, 1.96, 2.34, lamp_z0, lamp_z1, red_lamp, 10.0);
        b.add_box(mx + 0.22, mx + 0.62, 1.96, 2.34, lamp_z0, lamp_z1, red_lamp, 11.0);
        b.add_box(mx - 0.34, mx + 0.34, 1.48, 1.82, lamp_z0, lamp_z1, white, 0.0);

        // Crossing Gate Mechanism Box (`遮断機本体`) & Raised Yellow-and-Black Striped Barrier Boom Arm (`遮断桿`)!
        let gx = mx - side * 0.52;
        b.add_box(gx - 0.26, gx + 0.26, -0.50, 1.18, mz - 0.26, mz + 0.26, yellow, 0.0);
        b.add_box(gx - 0.28, gx + 0.28, 0.55, 0.85, mz - 0.28, mz + 0.28, black, 0.0);
        let boom_len = (road_hw * 0.85).clamp(3.2, 5.2);
        let tip_x = gx - side * (boom_len * 0.30);
        let tip_y = 1.05 + boom_len * 0.95;
        let segs = 6usize;
        for si in 0..segs {
            let t0 = (si as f64) / (segs as f64);
            let t1 = ((si + 1) as f64) / (segs as f64);
            let p0 = [gx + (tip_x - gx) * t0, 1.05 + (tip_y - 1.05) * t0, mz];
            let p1 = [gx + (tip_x - gx) * t1, 1.05 + (tip_y - 1.05) * t1, mz];
            b.add_strut(p0, p1, 0.065, if si % 2 == 0 { yellow } else { black }, 0.0);
        }
    }

    let lp = b.pt(0.0, 3.6, 0.0);
    b.lights.push([lp.x as f32, lp.y as f32, lp.z as f32, 0.0]);
}

/// Emit a detailed 3D Train Station (`駅`) aligned along track direction (`+fwd`), with track running at `x = 0`!
/// Side platforms flank both sides (`x = -5.4..-2.3` and `x = +2.3..+5.4`) with arched canopy, station building & night lights.
fn emit_freight_station(b: &mut RailBuilder<'_>) {
    let (is_central, is_freight) = (false, true);
    let concrete = [0.64, 0.64, 0.62];
    let yellow = [0.94, 0.78, 0.14];
    let steel = [0.34, 0.38, 0.44];
    let canopy = if is_central { [0.84, 0.88, 0.92] } else { [0.56, 0.62, 0.68] };
    let sign_blue = if is_freight { [0.16, 0.52, 0.28] } else { [0.10, 0.42, 0.84] };
    let warm_lit = [1.0, 0.90, 0.68];

    let half_l = if is_central { 24.0 } else { 18.0 };

    // Twin raised concrete boarding platforms flanking the track (`x = ±2.35 .. ±6.2m`), grounded `-3.5m`!
    for &side in &[-1.0f64, 1.0f64] {
        let x0 = if side < 0.0 { -6.4 } else { 2.35 };
        let x1 = if side < 0.0 { -2.35 } else { 6.4 };
        b.add_box(x0, x1, -3.5, 1.25, -half_l, half_l, concrete, 0.0);
        // Yellow tactile safety strip along the platform edge facing the rails
        let tx0 = if side < 0.0 { -2.85 } else { 2.42 };
        let tx1 = if side < 0.0 { -2.42 } else { 2.85 };
        b.add_box(tx0, tx1, 1.24, 1.32, -half_l + 0.4, half_l - 0.4, yellow, 0.0);

        // Canopy support columns + glowing overhead platform light strips + station name signboard!
        let col_x = side * 4.4;
        for &cz in &[-half_l * 0.72, 0.0, half_l * 0.72] {
            b.add_box(col_x - 0.22, col_x + 0.22, 1.25, 5.4, cz - 0.22, cz + 0.22, steel, 0.0);
        }
        b.add_box(x0 - 0.2, x1 + 0.2, 5.2, 5.65, -half_l + 1.0, half_l - 1.0, canopy, 0.0);
        // Warm overhead fluorescent light bar under the platform canopy (`emis = 1.0`)
        b.add_box(col_x - 0.35, col_x + 0.35, 4.95, 5.18, -half_l + 3.0, half_l - 3.0, warm_lit, 1.0);
        // Illuminated Station Name Board (`駅名標`) hanging under the canopy!
        b.add_box(col_x - 0.14, col_x + 0.14, 3.6, 4.45, -2.4, 2.4, sign_blue, 1.0);
        b.add_box(col_x - 0.18, col_x + 0.18, 3.85, 4.20, -1.8, 1.8, [0.98, 0.98, 0.96], 1.0);
    }

    // Overhead Enclosed Concourse Footbridge spanning across the tracks (`y: 5.6..9.0m`)!
    b.add_box(-7.5, 7.5, 5.5, 9.2, -3.4, 3.4, [0.76, 0.78, 0.80], 0.0);
    b.add_box(-7.7, 7.7, 6.4, 8.3, -3.55, 3.55, warm_lit, 1.0);
    b.add_box(-7.9, 7.9, 9.2, 9.8, -3.8, 3.8, steel, 0.0);

    // Station Main Headhouse Building beside the west platform (`x = -15.5..-6.4m`)!
    if is_central {
        // Grand Modern Glass-and-Steel Central Terminal Concourse + Clock Facade!
        b.add_box(-16.5, -6.3, -3.5, 11.2, -14.0, 14.0, [0.78, 0.80, 0.82], 0.0);
        b.add_box(-16.8, -16.2, 2.2, 9.4, -11.5, 11.5, [0.76, 0.90, 0.98], 1.0);
        b.add_box(-17.4, -5.8, 11.2, 12.6, -14.8, 14.8, steel, 0.0);
        // Glowing station rooftop sign & clock medallion facing the plaza (`-x`)!
        b.add_box(-17.2, -16.4, 12.6, 14.6, -6.5, 6.5, sign_blue, 1.0);
        b.add_box(-17.5, -16.8, 12.9, 14.3, -1.2, 1.2, [1.0, 0.94, 0.72], 1.0);
    } else if is_freight {
        // Port/Industrial Freight Loading Warehouse & Overhead Loading Gantry
        b.add_box(-15.5, -6.3, -3.5, 7.6, -12.0, 12.0, [0.42, 0.46, 0.50], 0.0);
        b.add_box(-15.8, -6.0, 7.6, 8.4, -12.4, 12.4, [0.24, 0.28, 0.32], 0.0);
        b.add_box(-15.8, -15.4, 5.2, 6.6, -9.0, 9.0, warm_lit, 1.0);
    } else {
        // Clean Suburban Commuter Station House
        b.add_box(-13.5, -6.3, -3.5, 6.8, -9.0, 9.0, [0.80, 0.78, 0.74], 0.0);
        b.add_box(-13.8, -13.3, 1.8, 5.2, -6.5, 6.5, warm_lit, 1.0);
        b.add_box(-14.0, -5.9, 6.8, 7.8, -9.5, 9.5, sign_blue, 0.0);
    }

    let lp0 = b.pt(0.0, 4.8, 0.0);
    let lp1 = b.pt(-12.0, 6.0, 0.0);
    b.lights.push([lp0.x as f32, lp0.y as f32, lp0.z as f32, 1.0]);
    b.lights.push([lp1.x as f32, lp1.y as f32, lp1.z as f32, 1.0]);
}

/// Compute smoothed rail track elevations along 2D waypoints `(x, z)` in cell tangent meters,
/// automatically designing:
/// - **Concrete Railway Overpasses (`高架立体交差`, +6.0m headroom)** over rivers, 4-lane highways,
///   low bridges, and any shallow-angle / parallel road overlap (`|sin(angle)| < 0.44`), AND
/// - **Flush Grade-Level Crossings (`踏切`)** matched smoothly to `road_h` for clean surface crossings!
fn sample_rail_elevation_profile(
    cell_dir: DVec3,
    east: DVec3,
    north: DVec3,
    raw_pts: &[(f64, f64)],
    road_segments: &[RoadSegment],
    step_m: f64,
) -> (Vec<(f64, f64)>, Vec<f64>, Vec<bool>, Vec<bool>) {
    let mut pts_2d: Vec<(f64, f64)> = Vec::new();
    pts_2d.push(raw_pts[0]);
    for w in raw_pts.windows(2) {
        let dx = w[1].0 - w[0].0;
        let dz = w[1].1 - w[0].1;
        let seg_l = dx.hypot(dz);
        let steps = ((seg_l / step_m).ceil() as usize).max(1);
        for s in 1..=steps {
            let t = (s as f64) / (steps as f64);
            pts_2d.push((w[0].0 + dx * t, w[0].1 + dz * t));
        }
    }
    let n = pts_2d.len();
    let mut h_raw = vec![0.0f64; n];
    let mut is_river = vec![false; n];
    for i in 0..n {
        let (x, z) = pts_2d[i];
        let d = tangent_to_dir(cell_dir, east, north, x, z);
        let gh = terrain_height(d.x, d.y, d.z, 5.45);
        let dx_d = tangent_to_dir(cell_dir, east, north, x + 6.0, z);
        let dz_d = tangent_to_dir(cell_dir, east, north, x, z + 6.0);
        let sl = ((terrain_height(dx_d.x, dx_d.y, dx_d.z, 5.45) - gh).abs()
            .max((terrain_height(dz_d.x, dz_d.y, dz_d.z, 5.45) - gh).abs())) / 6.0;
        is_river[i] = gh < 2.2;
        h_raw[i] = gh.max(3.2) + (sl * 3.0).min(0.65) + 0.35;
    }

    // Detect road interactions: elevate into a smooth concrete Railway Overpass (`高架`) over highways,
    // low bridges, or shallow-angle / parallel overlapping roads; keep clean intersections flush for `踏切`!
    let mut overpass_target = vec![0.0f64; n];
    let mut flush_road_h: Vec<Option<f64>> = vec![None; n];
    let mut on_level_crossing = vec![false; n];

    if !road_segments.is_empty() && n >= 2 {
        for i in 0..n {
            let (px, pz) = pts_2d[i];
            let (tx, tz) = if i + 1 < n {
                (pts_2d[i + 1].0 - px, pts_2d[i + 1].1 - pz)
            } else {
                (px - pts_2d[i - 1].0, pz - pts_2d[i - 1].1)
            };
            let tlen = tx.hypot(tz).max(1e-4);
            let tdx = tx / tlen;
            let tdz = tz / tlen;

            for rseg in road_segments {
                // Narrow residential alleys never trigger heavy railway concrete viaducts!
                if rseg.kind == RoadKind::Alley {
                    continue;
                }
                // Quick bounding rejection
                let pad = rseg.half_w + 12.0;
                if px < rseg.x0.min(rseg.x1) - pad || px > rseg.x0.max(rseg.x1) + pad
                    || pz < rseg.z0.min(rseg.z1) - pad || pz > rseg.z0.max(rseg.z1) + pad
                {
                    continue;
                }
                let dist = rseg.dist_to_point(px, pz);
                if dist > rseg.half_w + 4.2 {
                    continue;
                }
                let rlen = rseg.len().max(1e-4);
                let rdx = (rseg.x1 - rseg.x0) / rlen;
                let rdz = (rseg.z1 - rseg.z0) / rlen;
                let sin_ang = (tdx * rdz - tdz * rdx).abs();

                let frac = (((px - rseg.x0) * rdx + (pz - rseg.z0) * rdz) / rlen).clamp(0.0, 1.0);
                let road_h = rseg.h0 + (rseg.h1 - rseg.h0) * frac;

                // If road viaduct is ALREADY >= 5.2m overhead, railway passes cleanly underneath!
                if rseg.is_bridge && road_h >= h_raw[i] + 5.2 {
                    continue;
                }

                // Highways, low bridges, or truly near-parallel overlaps (< 16 deg) -> Concrete Overpass (`高架`)!
                let need_overpass = rseg.kind == RoadKind::Highway || rseg.is_bridge || sin_ang < 0.28;
                if need_overpass {
                    let deck_h = (road_h + 5.8).max(h_raw[i] + 5.4);
                    overpass_target[i] = overpass_target[i].max(deck_h);
                } else {
                    // Clean crossing (`>= 16 deg`) with surface arterial/local road -> flush `踏切`!
                    flush_road_h[i] = Some(flush_road_h[i].map_or(road_h, |prev| prev.max(road_h)));
                    if dist <= rseg.half_w + 1.8 {
                        on_level_crossing[i] = true;
                    }
                }
            }
        }
    }

    // Apply gentle cosine approach ramps (`±105m`) + 5 smoothing passes -> ZERO rollercoaster viaduct humps!
    let mut h_rail = h_raw.clone();
    let ramp_half_pts = ((105.0 / step_m).ceil() as isize).clamp(4, 8);
    for i in 0..n {
        if overpass_target[i] > 0.0 {
            let peak_lift = (overpass_target[i] - h_raw[i]).max(5.2);
            for d in -ramp_half_pts..=ramp_half_pts {
                let j = i as isize + d;
                if j < 0 || (j as usize) >= n {
                    continue;
                }
                let ju = j as usize;
                let u = ((d.abs() as f64) / (ramp_half_pts as f64)).clamp(0.0, 1.0);
                // Smooth raised-cosine bridge approach profile (`1.0` at center -> `0.0` at ±105m)
                let w = 0.5 * (1.0 + (u * std::f64::consts::PI).cos());
                let cand = h_raw[ju] + peak_lift * w;
                if cand > h_rail[ju] {
                    h_rail[ju] = cand;
                }
            }
        }
    }

    for _ in 0..5 {
        let prev = h_rail.clone();
        for i in 1..(n - 1) {
            let avg = 0.25 * prev[i - 1] + 0.50 * prev[i] + 0.25 * prev[i + 1];
            let floor_h = if overpass_target[i] > 0.0 {
                overpass_target[i]
            } else if is_river[i] {
                prev[i].max(h_raw[i] + 2.4)
            } else {
                h_raw[i] - 0.12
            };
            h_rail[i] = avg.max(floor_h);
        }
    }

    // Flush-match level-crossing vertices cleanly to exact road surface elevation (`road_h + 0.02`)
    // whenever the track is NOT elevated on a nearby overpass!
    for i in 0..n {
        if let Some(rh) = flush_road_h[i] {
            if h_rail[i] - h_raw[i] < 1.8 {
                h_rail[i] = rh + 0.02;
            } else {
                on_level_crossing[i] = false;
            }
        }
    }

    let is_elevated: Vec<bool> = (0..n)
        .map(|i| is_river[i] || (h_rail[i] - h_raw[i] >= 1.65))
        .collect();
    (pts_2d, h_rail, is_elevated, on_level_crossing)
}

/// Build a smooth, tangent-aligned railway polyline between `a` and `b` whose ends run strictly
/// COAXIAL along each station's platform axis (`±throat_m`) before curving gracefully onto the
/// mainline via a Cubic Bezier turnout (`分岐曲線`) — ZERO diagonal tracks ever slice across platforms!
fn build_station_aligned_track(
    a: (f64, f64),
    dir_a: Option<(f64, f64)>,
    b: (f64, f64),
    dir_b: Option<(f64, f64)>,
    bow_frac: f64,
) -> Vec<(f64, f64)> {
    let dx = b.0 - a.0;
    let dz = b.1 - a.1;
    let dist = dx.hypot(dz).max(1.0);
    let ux = dx / dist;
    let uz = dz / dist;
    let throat = (dist * 0.18).clamp(58.0, 76.0);

    let (ta, p1) = if let Some((tx, tz)) = dir_a {
        let s = if dx * tx + dz * tz >= 0.0 { 1.0 } else { -1.0 };
        let t = (tx * s, tz * s);
        (t, (a.0 + t.0 * throat, a.1 + t.1 * throat))
    } else {
        ((ux, uz), a)
    };
    let (tb, p2) = if let Some((tx, tz)) = dir_b {
        let s = if (-dx) * tx + (-dz) * tz >= 0.0 { 1.0 } else { -1.0 };
        let t = (tx * s, tz * s);
        (t, (b.0 + t.0 * throat, b.1 + t.1 * throat))
    } else {
        ((-ux, -uz), b)
    };

    let mdx = p2.0 - p1.0;
    let mdz = p2.1 - p1.1;
    let mid_d = mdx.hypot(mdz).max(1.0);
    let px = -mdz / mid_d;
    let pz = mdx / mid_d;
    let handle = (mid_d * 0.30).clamp(38.0, 260.0);
    let bow = mid_d * bow_frac;
    let c1 = (p1.0 + ta.0 * handle + px * bow, p1.1 + ta.1 * handle + pz * bow);
    let c2 = (p2.0 + tb.0 * handle + px * bow, p2.1 + tb.1 * handle + pz * bow);

    let steps = ((mid_d / 36.0).ceil() as usize).clamp(8, 180);
    let mut pts = Vec::with_capacity(steps + 6);
    pts.push(a);
    if dir_a.is_some() {
        pts.push((a.0 + ta.0 * (throat * 0.5), a.1 + ta.1 * (throat * 0.5)));
        pts.push(p1);
    }
    for s in 1..steps {
        let t = (s as f64) / (steps as f64);
        let omt = 1.0 - t;
        let x = omt * omt * omt * p1.0
            + 3.0 * omt * omt * t * c1.0
            + 3.0 * omt * t * t * c2.0
            + t * t * t * p2.0;
        let z = omt * omt * omt * p1.1
            + 3.0 * omt * omt * t * c1.1
            + 3.0 * omt * t * t * c2.1
            + t * t * t * p2.1;
        pts.push((x, z));
    }
    if dir_b.is_some() {
        pts.push(p2);
        pts.push((b.0 + tb.0 * (throat * 0.5), b.1 + tb.1 * (throat * 0.5)));
    }
    pts.push(b);
    pts
}

/// Emit 3D railway track geometry strictly clipped to THIS cell so neighboring cells
/// NEVER draw overlapping rails or duplicate catenary poles!
/// Automatically separates every road interaction into either:
/// - **Concrete Railway Overpass (`高架立体交差`)** for highways, bridges & shallow angles, OR
/// - **Flush Japanese Railroad Level Crossing (`踏切`)** for clean surface road intersections!
#[allow(clippy::too_many_arguments)]
fn emit_rail_geometry(
    out: &mut CellRailNetwork,
    key: TileKey,
    road_segments: &[RoadSegment],
    placed_crossings: &mut Vec<(f64, f64)>,
    skip_centers: &[(f64, f64)],
    cell_dir: DVec3,
    cell_center: DVec3,
    east: DVec3,
    north: DVec3,
    raw_pts: &[(f64, f64)],
    mobile: bool,
) {
    if raw_pts.len() < 2 {
        return;
    }
    let (pts_2d, h_rail, is_elevated, on_level_crossing) =
        sample_rail_elevation_profile(cell_dir, east, north, raw_pts, road_segments, 18.0);
    let n = pts_2d.len();

    let ballast_col = [0.36, 0.34, 0.32];
    let concrete_col = [0.54, 0.54, 0.52];
    let tie_col = [0.28, 0.21, 0.16];
    let rail_col = [0.76, 0.80, 0.84];
    let pole_col = [0.46, 0.50, 0.54];

    let mut acc_dist = 0.0f64;
    let mut next_pole = 20.0f64;
    let excl_clip = (std::f64::consts::FRAC_PI_2 * R_EARTH / ((1u64 << key.level) as f64)) * 0.75;

    for i in 0..(n - 1) {
        let (x0, z0) = pts_2d[i];
        let (x1, z1) = pts_2d[i + 1];
        let seg_l = (x1 - x0).hypot(z1 - z0);
        if seg_l < 0.5 {
            continue;
        }
        let mx = 0.5 * (x0 + x1);
        let mz = 0.5 * (z0 + z1);

        // Register EVERY track segment within `clip + 55m` for strict building & tree exclusion!
        if mx.abs() <= excl_clip && mz.abs() <= excl_clip {
            out.rail_segments.push([x0, z0, x1, z1]);
        }
        // Each piece belongs to exactly one cell: no gaps, no doubled rails
        if mx.abs().max(mz.abs()) > excl_clip || sphere_dir_to_tile_key(tangent_to_dir(cell_dir, east, north, mx, mz), key.level) != key {
            acc_dist += seg_l;
            continue;
        }
        // Skip duplicate coaxial rail/sleeper geometry inside a station throat already drawn by its primary mainline!
        if skip_centers.iter().any(|&(sx, sz)| (mx - sx).hypot(mz - sz) < 34.0) {
            acc_dist += seg_l;
            continue;
        }
        let near_any_station = out
            .footprints
            .iter()
            .any(|&(sx, sz, _)| (mx - sx).hypot(mz - sz) < 34.0);

        let d0 = tangent_to_dir(cell_dir, east, north, x0, z0);
        let d1 = tangent_to_dir(cell_dir, east, north, x1, z1);
        let dm = tangent_to_dir(cell_dir, east, north, mx, mz);
        let p0 = d0.scale(R_EARTH + h_rail[i]).sub(cell_center);
        let p1 = d1.scale(R_EARTH + h_rail[i + 1]).sub(cell_center);
        let dv = p1.sub(p0);
        let len3 = dv.len().max(1e-4);
        let fwd = dv.scale(1.0 / len3);
        let up = dm;
        let right = fwd.cross(up).normalize();
        let true_up = right.cross(fwd).normalize();

        let bridge = is_elevated[i] || is_elevated[i + 1];
        let in_crossing = !bridge && (on_level_crossing[i] || on_level_crossing[i + 1]);
        let bed_col = if bridge { concrete_col } else { ballast_col };
        let bed_drop = if bridge { -1.35 } else { -1.8 };

        let mut rb = RailBuilder {
            verts: &mut out.verts,
            indices: &mut out.indices,
            lights: &mut out.lights,
            origin: p0,
            right,
            up: true_up,
            fwd,
        };

        let hw = if bridge { 2.45 } else { 2.05 };
        // Keep flush deck clean inside level crossings (suppress tall raised ballast hump on asphalt!)
        let bed_top = if in_crossing { 0.04 } else { 0.14 };
        rb.add_box(-hw, hw, bed_drop, bed_top, -0.25, len3 + 0.25, bed_col, 0.0);
        rb.add_box(-0.84, -0.66, bed_top, bed_top + 0.18, -0.15, len3 + 0.15, rail_col, 0.0);
        rb.add_box(0.66, 0.84, bed_top, bed_top + 0.18, -0.15, len3 + 0.15, rail_col, 0.0);

        if !in_crossing {
            let tie_step = if mobile { 6.0 } else { 4.2 };
            let mut ts = 1.2;
            while ts < len3 - 0.6 {
                rb.add_box(-1.35, 1.35, 0.10, 0.20, ts - 0.24, ts + 0.24, tie_col, 0.0);
                ts += tie_step;
            }
        }

        if bridge {
            // Concrete railway viaduct safety parapets on BOTH sides!
            rb.add_box(-hw, -hw + 0.30, 0.14, 1.05, -0.15, len3 + 0.15, concrete_col, 0.0);
            rb.add_box(hw - 0.30, hw, 0.14, 1.05, -0.15, len3 + 0.15, concrete_col, 0.0);
            // Concrete support pier every 2 segments — strictly skipping roads & station platforms!
            if i % 2 == 0 && !near_any_station {
                let pier_on_road = road_segments.iter().any(|s| s.dist_to_point(mx, mz) < s.half_w + 2.8);
                if !pier_on_road {
                    rb.add_box(-1.1, 1.1, -18.0, bed_drop, len3 * 0.5 - 0.85, len3 * 0.5 + 0.85, concrete_col, 0.0);
                    let hm = 0.5 * (h_rail[i] + h_rail[i + 1]);
                    out.cylinders.push(CylinderCollider {
                        x: mx as f32,
                        z: mz as f32,
                        radius: 1.30,
                        base_h: (hm - 18.0) as f32,
                        top_h: (hm + 0.5) as f32,
                    });
                }
            }
        }

        // Register solid track barrier collider OUTSIDE `踏切` level crossings (open for cars at crossings!)
        if !in_crossing {
            out.rail_barriers.push(RailBarrierCollider {
                x0: x0 as f32,
                z0: z0 as f32,
                x1: x1 as f32,
                z1: z1 as f32,
                h0: h_rail[i] as f32,
                h1: h_rail[i + 1] as f32,
                half_w: hw as f32,
                is_elevated: bridge,
            });
        }

        // Skip catenary pole if it would fall inside any crossing asphalt roadway OR inside a station canopy!
        if acc_dist + len3 >= next_pole && !mobile {
            let local_z = (next_pole - acc_dist).clamp(0.5, (len3 - 0.5).max(0.5));
            let frac = local_z / len3;
            let px = x0 + (x1 - x0) * frac;
            let pz = z0 + (z1 - z0) * frac;
            let on_road = road_segments.iter().any(|s| s.dist_to_point(px, pz) < s.half_w + 3.2);
            let in_station = out.footprints.iter().any(|&(sx, sz, _)| (px - sx).hypot(pz - sz) < 36.0);
            if !on_road && !in_station {
                rb.add_box(2.15, 2.42, -0.8, 6.6, local_z - 0.14, local_z + 0.14, pole_col, 0.0);
                rb.add_box(-1.4, 2.35, 5.85, 6.05, local_z - 0.10, local_z + 0.10, pole_col, 0.0);
                let rx_2d = right.dot(east);
                let rz_2d = right.dot(north);
                let pole_h = h_rail[i] + (h_rail[i + 1] - h_rail[i]) * frac;
                out.cylinders.push(CylinderCollider {
                    x: (px + rx_2d * 2.28) as f32,
                    z: (pz + rz_2d * 2.28) as f32,
                    radius: 0.35,
                    base_h: (pole_h - 1.5) as f32,
                    top_h: (pole_h + 6.6) as f32,
                });
            }
            next_pole += 46.0;
        }

        // Detect exact surface intersections with non-bridge roads -> emit Japanese Railroad Level Crossing (`踏切`)!
        // Never emit level crossings inside station platform throats (`< 36m` from station center)!
        if !bridge && !near_any_station && !road_segments.is_empty() {
            for rseg in road_segments {
                if rseg.is_bridge || rseg.kind == RoadKind::Highway {
                    continue;
                }
                if let Some((ix, iz, ta, tb)) = intersect_seg_2d(x0, z0, x1, z1, rseg.x0, rseg.z0, rseg.x1, rseg.z1) {
                    if placed_crossings.iter().any(|&(ox, oz)| (ix - ox).hypot(iz - oz) < 13.0)
                        || out.footprints.iter().any(|&(sx, sz, _)| (ix - sx).hypot(iz - sz) < 36.0)
                    {
                        continue;
                    }
                    let rail_h = h_rail[i] + (h_rail[i + 1] - h_rail[i]) * ta;
                    let road_h = rseg.h0 + (rseg.h1 - rseg.h0) * tb;
                    if (rail_h - road_h).abs() > 2.5 {
                        continue;
                    }
                    let rlen = rseg.len().max(1.0);
                    let rdx = (rseg.x1 - rseg.x0) / rlen;
                    let rdz = (rseg.z1 - rseg.z0) / rlen;
                    let cd = tangent_to_dir(cell_dir, east, north, ix, iz);
                    let deck_h = rail_h.max(road_h);
                    let origin = cd.scale(R_EARTH + deck_h).sub(cell_center);
                    let cup = cd;
                    let rfwd_raw = east.scale(rdx).add(north.scale(rdz));
                    let rfwd = rfwd_raw.sub(cup.scale(rfwd_raw.dot(cup))).normalize();
                    let rright = rfwd.cross(cup).normalize();
                    let mut cb = RailBuilder {
                        verts: &mut out.verts,
                        indices: &mut out.indices,
                        lights: &mut out.lights,
                        origin,
                        right: rright,
                        up: cup,
                        fwd: rfwd,
                    };
                    emit_railroad_crossing(&mut cb, rseg.half_w);
                    // Register flanking crossing signal mast colliders (leaving the asphalt road lanes 100% open!)
                    let rrx = rright.dot(east);
                    let rrz = rright.dot(north);
                    let rfx = rfwd.dot(east);
                    let rfz = rfwd.dot(north);
                    for &side in &[-1.0f64, 1.0f64] {
                        let mx_l = side * (rseg.half_w - 0.15).max(3.6);
                        let mz_l = side * 4.15;
                        out.cylinders.push(CylinderCollider {
                            x: (ix + rrx * mx_l + rfx * mz_l) as f32,
                            z: (iz + rrz * mx_l + rfz * mz_l) as f32,
                            radius: 0.48,
                            base_h: (deck_h - 1.0) as f32,
                            top_h: (deck_h + 4.0) as f32,
                        });
                    }
                    placed_crossings.push((ix, iz));
                    out.crossing_points.push((ix, iz));
                    out.footprints.push((ix, iz, rseg.half_w + 6.5));
                }
            }
        }

        acc_dist += len3;
    }
}

/// Build a COMPLETE unclipped Station-A -> Station-B `RailTrackPath` for the SINGLE owning L13 cell!
/// Extends `+26m` past each station center along track tangents so 3-car consists stop dead-center
/// right inside BOTH station platforms without ever clipping or vanishing!
#[allow(clippy::too_many_arguments)]
fn register_full_train_route(
    out: &mut CellRailNetwork,
    route_id: u64,
    road_segments: &[RoadSegment],
    cell_dir: DVec3,
    east: DVec3,
    north: DVec3,
    station_pts: &[(f64, f64)],
    is_freight: bool,
    run: TrainRun,
) {
    if station_pts.len() < 2 {
        return;
    }
    let p_start = station_pts[0];
    let p_next = station_pts[1];
    let d0 = (p_next.0 - p_start.0).hypot(p_next.1 - p_start.1).max(1.0);
    let p_end = *station_pts.last().unwrap();
    let p_prev = station_pts[station_pts.len() - 2];
    let d1 = (p_end.0 - p_prev.0).hypot(p_end.1 - p_prev.1).max(1.0);

    // Add 26m overrun tail past each station center so trains can pull dead-center onto both platforms!
    let ext = OVERRUN_M;
    let mut extended = Vec::with_capacity(station_pts.len() + 2);
    extended.push((p_start.0 - (p_next.0 - p_start.0) / d0 * ext, p_start.1 - (p_next.1 - p_start.1) / d0 * ext));
    extended.extend_from_slice(station_pts);
    extended.push((p_end.0 + (p_end.0 - p_prev.0) / d1 * ext, p_end.1 + (p_end.1 - p_prev.1) / d1 * ext));

    let (pts_2d, h_rail, _, _) =
        sample_rail_elevation_profile(cell_dir, east, north, &extended, road_segments, 18.0);
    let mut path_pts = Vec::with_capacity(pts_2d.len());
    let mut total_len = 0.0f64;
    for i in 0..pts_2d.len() {
        path_pts.push([pts_2d[i].0 as f32, pts_2d[i].1 as f32, h_rail[i] as f32]);
        if i > 0 {
            let dx = pts_2d[i].0 - pts_2d[i - 1].0;
            let dz = pts_2d[i].1 - pts_2d[i - 1].1;
            total_len += dx.hypot(dz);
        }
    }
    if total_len >= 90.0 {
        out.tracks.push(RailTrackPath {
            route_id,
            pts: path_pts,
            total_len: total_len as f32,
            stop_start_m: ext as f32,
            stop_end_m: (total_len - ext) as f32,
            is_freight,
            run,
        });
    }
}

/// Deterministic cell-invariant 64-bit route hash from two hub/endpoint sphere directions + leg tag.
fn hash_route_id(a: DVec3, b: DVec3, leg_tag: u64) -> u64 {
    let qa = ((a.x * 1e4).round() as i64, (a.y * 1e4).round() as i64, (a.z * 1e4).round() as i64);
    let qb = ((b.x * 1e4).round() as i64, (b.y * 1e4).round() as i64, (b.z * 1e4).round() as i64);
    let (lo, hi) = if qa <= qb { (qa, qb) } else { (qb, qa) };
    let mut h = 0x9e3779b97f4a7c15u64 ^ leg_tag.wrapping_mul(0xbf58476d1ce4e5b9);
    for v in [lo.0, lo.1, lo.2, hi.0, hi.1, hi.2] {
        h ^= (v as u64).wrapping_mul(0x94d049bb133111eb);
        h = h.rotate_left(27).wrapping_mul(0x9e3779b97f4a7c15);
    }
    h
}

/// A railway station of one settlement, in its hub's `(east, north)` frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Station {
    pub x: f64,
    pub z: f64,
    /// Unit direction of the track.
    pub dir: (f64, f64),
    pub is_central: bool,
}

impl Station {
    /// Plaza in front of the headhouse, on the left of the track.
    pub fn forecourt(&self) -> (f64, f64) {
        (self.x - self.dir.1 * 23.5, self.z + self.dir.0 * 23.5)
    }
}

/// Track on which a train may run past the middle of a terminus, so that it can stop centred on the platform.
pub const OVERRUN_M: f64 = 26.0;

/// Longest trunk line. Any cell it crosses knows at least one of its ends.
const MAX_TRUNK_M: f64 = 17_500.0;

/// Towns joined to `h` by rail: no third town is closer to both (relative neighbourhood graph), and there is
/// no deep sea or high peak in between.
pub fn rail_neighbours(h: &CityHubInfo) -> Vec<CityHubInfo> {
    cached!(2048, (u8, i32, i32), h.id, Vec<CityHubInfo>, {
        let key = TileKey { face: h.id.0, level: 11, ix: h.id.1 as u32, iy: h.id.2 as u32 };
        let mut towns = settlements_around(key, 4);
        towns.retain(|t| t.tier >= SettlementTier::Town);
        let mut out: Vec<CityHubInfo> = towns
            .iter()
            .filter(|g| {
                let d = g.dir.dist(h.dir);
                let (a, b) = if h.id < g.id { (h.dir, g.dir) } else { (g.dir, h.dir) };
                h.tier >= SettlementTier::Town
                    && g.id != h.id
                    && d * R_EARTH < MAX_TRUNK_M
                    && !towns.iter().any(|k| k.id != h.id && k.id != g.id && k.dir.dist(h.dir).max(k.dir.dist(g.dir)) < d)
                    && (1..12).all(|k| {
                        let p = a.lerp(b, k as f64 / 12.0).normalize();
                        (-60.0..1900.0).contains(&terrain_height(p.x, p.y, p.z, 25.0))
                    })
            })
            .copied()
            .collect();
        out.sort_by_key(|g| g.id);
        out
    })
}

/// Stations of a settlement: Central first, then the works and the outer quarter in cities. Towns have one
/// if a line passes; villages none.
pub fn stations_of(hub: &CityHubInfo) -> Vec<Station> {
    cached!(2048, (u8, i32, i32), hub.id, Vec<Station>, {
        let city = hub.tier >= SettlementTier::City;
        let lines = rail_neighbours(hub);
        if hub.tier == SettlementTier::Village || (!city && lines.is_empty()) {
            return Vec::new();
        }
        let r = hub.radius;
        let ind = hub.industrial_angle;
        let side = if hash3a(0, 5, 11, hub.seed()) > 0.5 { 1.0 } else { -1.0 };
        // Level, dry ground for the whole platform
        let fits = |x: f64, z: f64| {
            let h = |dx: f64, dz: f64| {
                let d = tangent_to_dir(hub.dir, hub.east, hub.north, x + dx, z + dz);
                terrain_height(d.x, d.y, d.z, 25.0)
            };
            let hs = [h(0.0, 0.0), h(24.0, 0.0), h(-24.0, 0.0), h(0.0, 24.0), h(0.0, -24.0)];
            let (lo, hi) = hs.iter().fold((f64::MAX, f64::MIN), |a, &v| (a.0.min(v), a.1.max(v)));
            lo > 23.0 && hi < 880.0 && hi - lo < 4.5
        };
        let find = |ang: f64, dists: [f64; 4], ok: &dyn Fn((f64, f64)) -> bool| {
            dists.iter().find_map(|&f| {
                [0.0, 0.14, -0.14, 0.28, -0.28].iter().find_map(|da| {
                    let r = if f > 0.5 && city { r * hub.shape.reach(ang + da).max(0.6) } else { r };
                    let (x, z) = ((ang + da).cos() * r * f, (ang + da).sin() * r * f);
                    (fits(x, z) && ok((x, z))).then_some((x, z))
                })
            })
        };
        let near = if city { [0.14, 0.18, 0.11, 0.24] } else { [0.34, 0.42, 0.28, 0.52] };
        let central = find(ind + std::f64::consts::FRAC_PI_2 * side, near, &|_| true).or_else(|| find(ind - std::f64::consts::FRAC_PI_2 * side, near, &|_| true));
        let Some(c) = central else { return Vec::new() };
        let dir = |a: (f64, f64), b: (f64, f64)| {
            let l = (b.0 - a.0).hypot(b.1 - a.1).max(1e-6);
            ((b.0 - a.0) / l, (b.1 - a.1) / l)
        };
        // An outer station must not lie on the way of the trunk lines through Central
        let off_line = |axis: (f64, f64), p: (f64, f64)| {
            lines.iter().all(|g| {
                let q = dir_to_tangent(hub.dir, hub.east, hub.north, g.dir);
                let way = if hub.id < g.id {
                    build_station_aligned_track(c, Some(axis), q, None, trunk_bow(hub, g))
                } else {
                    build_station_aligned_track(q, None, c, Some(axis), trunk_bow(g, hub))
                };
                way.iter().all(|w| (w.0 - p.0).hypot(w.1 - p.1) > 130.0)
            })
        };
        let (works, outer) = if city {
            let works = find(ind, [0.84, 0.76, 0.92, 0.68], &|p| off_line(dir(c, p), p));
            let outer = find(ind + std::f64::consts::PI * 1.08, [0.62, 0.70, 0.54, 0.78], &|p| off_line(dir(c, works.unwrap_or(p)), p));
            (works, outer)
        } else {
            (None, None)
        };
        let axis = works.or(outer).unwrap_or_else(|| lines.first().map_or((c.0 + 1.0, c.1), |g| dir_to_tangent(hub.dir, hub.east, hub.north, g.dir)));
        let mut out = vec![Station { x: c.0, z: c.1, dir: dir(c, axis), is_central: true }];
        out.extend([works, outer].iter().flatten().map(|&p| Station { x: p.0, z: p.1, dir: dir(p, c), is_central: false }));
        out
    })
}

/// One railway line, in the tangent plane it was planned for.
pub struct PlannedRoute {
    pub id: u64,
    /// Station A -> station B centreline.
    pub pts: Vec<(f64, f64)>,
    /// `(settlement, station index)` at either end.
    pub ends: [((u8, i32, i32), usize); 2],
    /// Track drawn past station A and B.
    tails: [Option<(f64, f64)>; 2],
    /// Station cores whose rails belong to another line.
    skip: Vec<(f64, f64)>,
    pub run: TrainRun,
}

impl PlannedRoute {
    /// The rails as laid, past the stations where this line owns them.
    pub fn track(&self) -> Vec<(f64, f64)> {
        self.tails[0].iter().chain(&self.pts).chain(&self.tails[1]).copied().collect()
    }

    pub fn dist_to(&self, x: f64, z: f64) -> f64 {
        dist_to_line(&self.pts, (x, z))
    }
}

fn dist_to_line(pts: &[(f64, f64)], (x, z): (f64, f64)) -> f64 {
    pts.windows(2)
        .map(|w| {
            let (dx, dz) = (w[1].0 - w[0].0, w[1].1 - w[0].1);
            let u = (((x - w[0].0) * dx + (z - w[0].1) * dz) / (dx * dx + dz * dz).max(1e-6)).clamp(0.0, 1.0);
            (x - w[0].0 - dx * u).hypot(z - w[0].1 - dz * u)
        })
        .fold(f64::MAX, f64::min)
}

fn lerp2(a: (f64, f64), b: (f64, f64), u: f64) -> (f64, f64) {
    (a.0 + (b.0 - a.0) * u, a.1 + (b.1 - a.1) * u)
}

/// All lines of a town share the one track through Central, so each may only be there in its own slots.
/// The last one is for goods trains.
const SLOTS: usize = 8;
const SLOT_S: f64 = 34.0;

fn line_len(pts: &[(f64, f64)]) -> f64 {
    pts.windows(2).map(|w| (w[1].0 - w[0].0).hypot(w[1].1 - w[0].1)).sum()
}

/// Position and track direction of a station in the tangent plane at `center`.
fn place_station(center: DVec3, east: DVec3, north: DVec3, h: &CityHubInfo, s: &Station) -> ((f64, f64), (f64, f64)) {
    let at = |x: f64, z: f64| dir_to_tangent(center, east, north, tangent_to_dir(h.dir, h.east, h.north, x, z));
    let (p, q) = (at(s.x, s.z), at(s.x + s.dir.0 * 100.0, s.z + s.dir.1 * 100.0));
    let l = (q.0 - p.0).hypot(q.1 - p.1);
    (p, ((q.0 - p.0) / l, (q.1 - p.1) / l))
}

/// How far a trunk line swings out, seen from the town with the lesser number.
fn trunk_bow(h: &CityHubInfo, g: &CityHubInfo) -> f64 {
    if hash3a(1, 7, 23, h.seed() ^ g.seed()) > 0.5 { 0.05 } else { -0.05 }
}

/// Slots at Central of every line of a town: first those to its other stations, then those to `rail_neighbours`.
/// Lines that share much track are kept apart, so that one train is out of the way before the next comes.
fn central_slots(h: &CityHubInfo) -> Vec<Option<Slot>> {
    cached!(2048, (u8, i32, i32), h.id, Vec<Option<Slot>>, {
        let stations = stations_of(h);
        let towns = rail_neighbours(h);
        let Some(c) = stations.first() else { return Vec::new() };
        let place = |h2: &CityHubInfo, s: &Station| place_station(h.dir, h.east, h.north, h2, s);
        let (pc, own) = (place(h, c), stations.len() - 1);
        // From Central outwards
        let mut lines: Vec<Option<Vec<(f64, f64)>>> = Vec::new();
        for s in &stations[1..] {
            let p = place(h, s);
            lines.push(Some(build_station_aligned_track(pc.0, Some(pc.1), p.0, Some(p.1), 0.0)));
        }
        for g in &towns {
            lines.push(stations_of(g).first().map(|s| {
                let p = place(g, s);
                if h.id < g.id {
                    build_station_aligned_track(pc.0, Some(pc.1), p.0, Some(p.1), trunk_bow(h, g))
                } else {
                    let mut v = build_station_aligned_track(p.0, Some(p.1), pc.0, Some(pc.1), trunk_bow(g, h));
                    v.reverse();
                    v
                }
            }));
        }
        // Seconds a train needs until it is off the rails that line `a` has in common with `b`
        let clear = |a: usize, b: usize| {
            let (Some(a), Some(b)) = (&lines[a], &lines[b]) else { return 0.0 };
            let (mut s, mut last) = (0.0, 0.0);
            for w in a.windows(2) {
                let l = (w[1].0 - w[0].0).hypot(w[1].1 - w[0].1);
                let n = (l / 8.0).ceil().max(1.0);
                for i in 0..n as usize {
                    let u = i as f64 / n;
                    if dist_to_line(b, lerp2(w[0], w[1], u)) < 4.5 {
                        last = s + l * u;
                    }
                }
                s += l;
                if s > 700.0 {
                    break;
                }
            }
            crate::living_city::seconds_to_clear(last + 26.0)
        };
        let n = lines.len();
        let gap: Vec<f64> = (0..n * n).map(|i| if i / n == i % n { 0.0 } else { clear(i / n, i % n) + clear(i % n, i / n) }).collect();
        // The short lines call twice a round while there is room
        let seek = |doubled: usize| {
            let mut best = (f64::MIN, vec![usize::MAX; n]);
            seek_slots(0, &|i| i < doubled, &gap, &mut [usize::MAX; SLOTS], &mut vec![usize::MAX; n], &mut best);
            best
        };
        let (mut doubled, mut best) = (own + 1, (f64::MIN, Vec::new()));
        while doubled > 0 && best.0 < 3.0 {
            doubled -= 1;
            best = seek(doubled);
        }
        let round = SLOTS as f64 * SLOT_S;
        (0..n).map(|i| {
            let k = if best.1[i] == usize::MAX { SLOTS - 1 } else { best.1[i] };
            Some(Slot { at: k as f64 * SLOT_S, every: if i < doubled { round * 0.5 } else { round } })
        }).collect()
    })
}

/// Try all ways to hand out the slots; keep the one with the most time to spare in its tightest spot.
fn seek_slots(i: usize, twice: &dyn Fn(usize) -> bool, gap: &[f64], taken: &mut [usize; SLOTS], at: &mut Vec<usize>, best: &mut (f64, Vec<usize>)) {
    let n = at.len();
    if i == n {
        let mut spare = f64::MAX;
        for (p, &a) in taken.iter().enumerate().filter(|t| *t.1 != usize::MAX) {
            for d in 1..SLOTS {
                let b = taken[(p + d) % SLOTS];
                if b != usize::MAX && b != a {
                    spare = spare.min(d as f64 * SLOT_S - crate::living_city::DWELL_S - gap[a * n + b]);
                }
            }
        }
        if spare > best.0 {
            *best = (spare, at.clone());
        }
        return;
    }
    let two = twice(i);
    for k in 0..if two { SLOTS / 2 - 1 } else { SLOTS - 1 } {
        if taken[k] != usize::MAX || (two && taken[k + SLOTS / 2] != usize::MAX) {
            continue;
        }
        taken[k] = i;
        if two {
            taken[k + SLOTS / 2] = i;
        }
        at[i] = k;
        seek_slots(i + 1, twice, gap, taken, at, best);
        taken[k] = usize::MAX;
        if two {
            taken[k + SLOTS / 2] = usize::MAX;
        }
    }
}

/// Every line that may cross the square `±reach` around `center`. Trains run through many cells, so the plan
/// must come out the same in all of them: it depends on nothing but the hubs themselves.
pub fn plan_routes(hubs: &[CityHubInfo], center: DVec3, east: DVec3, north: DVec3, reach: f64) -> Vec<PlannedRoute> {
    let mut out: Vec<PlannedRoute> = Vec::new();
    let place = |h: &CityHubInfo, s: &Station| place_station(center, east, north, h, s);
    // Slot at Central of the trunk line from `h` to `g`
    let trunk_slot = |h: &CityHubInfo, g: &CityHubInfo| {
        let i = rail_neighbours(h).iter().position(|k| k.id == g.id)?;
        central_slots(h).get(stations_of(h).len().max(1) - 1 + i).copied().flatten()
    };
    // The line that lays the rails through Central; all others merge into its throat
    let owner = |h: &CityHubInfo| if stations_of(h).len() > 1 { None } else { rail_neighbours(h).first().map(|g| g.id) };
    let mut add = |a: (&CityHubInfo, usize), b: (&CityHubInfo, usize), bow: f64, owns: [bool; 2], slots: [Option<Slot>; 2]| {
        let (Some(sa), Some(sb)) = (stations_of(a.0).get(a.1).copied(), stations_of(b.0).get(b.1).copied()) else { return };
        let (pa, pb) = (place(a.0, &sa), place(b.0, &sb));
        let pts = build_station_aligned_track(pa.0, Some(pa.1), pb.0, Some(pb.1), bow);
        let past = |p: (f64, f64), q: (f64, f64)| {
            let l = (p.0 - q.0).hypot(p.1 - q.1).max(1e-6);
            (p.0 + (p.0 - q.0) / l * 50.0, p.1 + (p.1 - q.1) / l * 50.0)
        };
        let ends = [past(pts[0], pts[1]), past(pts[pts.len() - 1], pts[pts.len() - 2])];
        let (mut lo, mut hi) = ((f64::MAX, f64::MAX), (f64::MIN, f64::MIN));
        for p in pts.iter().chain(&ends) {
            lo = (lo.0.min(p.0), lo.1.min(p.1));
            hi = (hi.0.max(p.0), hi.1.max(p.1));
        }
        if lo.0 < reach && hi.0 > -reach && lo.1 < reach && hi.1 > -reach {
            out.push(PlannedRoute {
                run: TrainRun::new(line_len(&pts), false, slots, 0.0),
                id: hash_route_id(tangent_to_dir(center, east, north, pa.0 .0, pa.0 .1), tangent_to_dir(center, east, north, pb.0 .0, pb.0 .1), 3),
                pts,
                ends: [(a.0.id, a.1), (b.0.id, b.1)],
                tails: [owns[0].then_some(ends[0]), owns[1].then_some(ends[1])],
                skip: [(owns[0], pa.0), (owns[1], pb.0)].iter().filter(|e| !e.0).map(|e| e.1).collect(),
            });
        }
    };
    for h in hubs {
        for i in 1..stations_of(h).len() {
            add((h, 0), (h, i), 0.0, [i == 1, true], [central_slots(h).get(i - 1).copied().flatten(), None]);
        }
        // From the lesser number, unless that end is too far away to be listed
        for g in rail_neighbours(h).iter().filter(|g| h.id < g.id || hubs.iter().all(|k| k.id != g.id)) {
            let (h, g) = if h.id < g.id { (h, g) } else { (g, h) };
            add((h, 0), (g, 0), trunk_bow(h, g), [owner(h) == Some(g.id), owner(g) == Some(h.id)], [trunk_slot(h, g), trunk_slot(g, h)]);
        }
    }
    out
}

/// Build the procedural Railway Network, Train Stations & Railroad Level Crossings (`踏切`)
/// for a canonical L13 cell, connecting city hubs, stadiums, industrial plants, and coastal container ports!
#[allow(clippy::too_many_arguments)]
pub fn build_cell_rail_network(
    key: TileKey,
    road_segments: &[RoadSegment],
    city_hubs: &[CityHubInfo],
    port_and_ind_points: &[(f64, f64, bool)],
    lm_footprints: &[(f64, f64, f64)],
    cell_dir: DVec3,
    cell_center: DVec3,
    east: DVec3,
    north: DVec3,
    mobile: bool,
) -> CellRailNetwork {
    let mut out = CellRailNetwork::default();
    let mut placed_crossings: Vec<(f64, f64)> = Vec::new();
    let half_cell_m = (std::f64::consts::FRAC_PI_2 * R_EARTH / ((1u64 << key.level) as f64)) * 0.50;

    // 1. Stations standing in this cell
    let mut hub_centrals: Vec<(f64, f64, (f64, f64), DVec3)> = Vec::new(); // (x, z, track_dir, hub_dir)
    for hub in city_hubs {
        for st in stations_of(hub) {
            let at = |x: f64, z: f64| dir_to_tangent(cell_dir, east, north, tangent_to_dir(hub.dir, hub.east, hub.north, x, z));
            let ((sx, sz), q) = (at(st.x, st.z), at(st.x + st.dir.0 * 100.0, st.z + st.dir.1 * 100.0));
            let track_ang = (q.1 - sz).atan2(q.0 - sx);
            let is_central = st.is_central;
            if is_central {
                hub_centrals.push((sx, sz, (track_ang.cos(), track_ang.sin()), hub.dir));
            }
            if sx.abs() > half_cell_m + 60.0 || sz.abs() > half_cell_m + 60.0 {
                continue;
            }
            let sd = tangent_to_dir(cell_dir, east, north, sx, sz);
            if sphere_dir_to_tile_key(sd, key.level) != key {
                continue;
            }
            let sh = terrain_height(sd.x, sd.y, sd.z, 5.45);
            if sh < 18.0 || sh > 900.0 {
                continue;
            }
            let origin = sd.scale(R_EARTH + sh + LIFT_M).sub(cell_center);
            let up = sd;
            let (sa, ca) = track_ang.sin_cos();
            let fwd_raw = east.scale(ca).add(north.scale(sa));
            let fwd = fwd_raw.sub(up.scale(fwd_raw.dot(up))).normalize();
            let right = fwd.cross(up).normalize();
            let mut rb = RailBuilder {
                verts: &mut out.verts,
                indices: &mut out.indices,
                lights: &mut out.lights,
                origin,
                right,
                up,
                fwd,
            };
            let shape = station_shape(is_central);
            for p in &shape.parts {
                let [x0, x1, y0, y1, z0, z1] = p.b;
                rb.add_box(x0, x1, y0, y1, z0, z1, p.col, p.glow);
            }
            for l in &shape.labels {
                let sign = crate::signs::Sign::board(l.text);
                let (id, look) = sign.code(true);
                let (w, h) = (l.size * sign.chars() * 0.5 * l.to, l.size * 0.5);
                let base = (rb.verts.len() / PROP_VERTEX_STRIDE) as u32;
                let n = rb.right.scale(l.to);
                for (u, v) in [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)] {
                    let p = rb.pt(l.x, l.y + (v * 2.0 - 1.0) * h, l.z + (u * 2.0 - 1.0) * w);
                    rb.verts.extend_from_slice(&[p.x as f32, p.y as f32, p.z as f32, n.x as f32, n.y as f32, n.z as f32, u as f32, v as f32, id, look]);
                }
                rb.indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
            }
            for l in &shape.lamps {
                let p = rb.pt(l[0], l[1], l[2]);
                rb.lights.push([p.x as f32, p.y as f32, p.z as f32, 1.0]);
            }
            out.footprints.push((sx, sz, if is_central { 30.0 } else { 24.0 }));
            let (cs, sn) = (right.dot(east), right.dot(north));
            let st_h = sh + LIFT_M;
            for [x0, x1, y0, y1, z0, z1] in shape.solids {
                let (x, z) = ((x0 + x1) * 0.5, (z0 + z1) * 0.5);
                out.oriented_boxes.push(OrientedBoxCollider {
                    x: (sx + cs * x - sn * z) as f32,
                    z: (sz + sn * x + cs * z) as f32,
                    half_w: ((x1 - x0) * 0.5) as f32,
                    half_d: ((z1 - z0) * 0.5) as f32,
                    cos_r: cs as f32,
                    sin_r: sn as f32,
                    base_h: (st_h + y0) as f32,
                    top_h: (st_h + y1) as f32,
                });
            }
            let (rx_2d, rz_2d) = (cs, sn);
            // Place station forecourt access cleanly outside the headhouse front (`-23.5 * right`, clear of OBB!)
            out.station_points.push((sx - rx_2d * 23.5, sz - rz_2d * 23.5));
        }

    }

    // 2. Intra-city and trunk lines. Each cell draws the rails inside it and registers the full route.
    for route in plan_routes(city_hubs, cell_dir, east, north, half_cell_m * 1.5) {
        emit_rail_geometry(&mut out, key, road_segments, &mut placed_crossings, &route.skip, cell_dir, cell_center, east, north, &route.track(), mobile);
        register_full_train_route(&mut out, route.id, road_segments, cell_dir, east, north, &route.pts, false, route.run);
    }

    // 3. Port & Coastal Industrial Freight Rail Spur (`港湾・工業地帯への貨物引き込み線`)!
    // Place the Freight Station cleanly beside the port gate (`+34..84m` along track) and strictly clear
    // of the port's own arterial access road, landmarks & other stations!
    let mut freight_lines = 0;
    for &(px, pz, is_port) in port_and_ind_points {
        if !is_port {
            continue;
        }
        let target = hub_centrals
            .iter()
            .min_by(|a, b| (a.0 - px).hypot(a.1 - pz).total_cmp(&(b.0 - px).hypot(b.1 - pz)))
            .map(|h| (h.0, h.1, h.2, h.3));
        let (tx, tz, t_axis, tdir) = if let Some((cx, cz, c_axis, cdir)) = target {
            // Only this cell knows about the port, so its spur must not leave the cell
            if cx.abs().max(cz.abs()) < half_cell_m * 0.8 {
                (cx, cz, Some(c_axis), cdir)
            } else {
                (px * 0.25, pz * 0.25, None, cell_dir)
            }
        } else {
            (px * 0.25, pz * 0.25, None, cell_dir)
        };
        if (tx - px).hypot(tz - pz) < 110.0 {
            continue;
        }
        let ang = (tz - pz).atan2(tx - px);
        let (sa0, ca0) = ang.sin_cos();
        let rx0 = sa0;
        let rz0 = -ca0;
        let mut placed_port_st: Option<(f64, f64)> = None;
        for &(shift_along, shift_side) in &[
            (36.0f64, 0.0f64),
            (36.0, 26.0),
            (36.0, -26.0),
            (60.0, 0.0),
            (60.0, 28.0),
            (60.0, -28.0),
            (84.0, 0.0),
        ] {
            let qx = px + ca0 * shift_along + rx0 * shift_side;
            let qz = pz + sa0 * shift_along + rz0 * shift_side;
            if qx.abs() > half_cell_m + 50.0 || qz.abs() > half_cell_m + 50.0 {
                continue;
            }
            let mut blocked = lm_footprints.iter().any(|&(lx, lz, lr)| (qx - lx).hypot(qz - lz) < lr + 22.0)
                || out.footprints.iter().any(|&(fx, fz, fr)| (qx - fx).hypot(qz - fz) < fr + 30.0)
                || !out.is_clear_of_rails(qx, qz, 24.0, 4.0);
            if !blocked {
                for &along in &[-20.0f64, -10.0, 0.0, 10.0, 20.0] {
                    for &across in &[-4.4f64, 4.4] {
                        let ex = qx + ca0 * along + rx0 * across;
                        let ez = qz + sa0 * along + rz0 * across;
                        if road_segments.iter().any(|s| s.kind != RoadKind::Alley && s.dist_to_point(ex, ez) < s.half_w + 5.5) {
                            blocked = true;
                            break;
                        }
                    }
                    if blocked { break; }
                }
            }
            if !blocked {
                for &along in &[-10.0f64, 0.0, 10.0] {
                    let ex = qx + ca0 * along - rx0 * 11.5;
                    let ez = qz + sa0 * along - rz0 * 11.5;
                    if road_segments.iter().any(|s| s.kind != RoadKind::Alley && s.dist_to_point(ex, ez) < s.half_w + 6.0) {
                        blocked = true;
                        break;
                    }
                }
            }
            if !blocked {
                let sd = tangent_to_dir(cell_dir, east, north, qx, qz);
                if sphere_dir_to_tile_key(sd, key.level) == key {
                    let sh = terrain_height(sd.x, sd.y, sd.z, 5.45);
                    if sh >= 4.0 && sh <= 900.0 {
                        placed_port_st = Some((qx, qz));
                        break;
                    }
                }
            }
        }
        let Some((psx, psz)) = placed_port_st else {
            continue;
        };
        let p_ang = (tz - psz).atan2(tx - psx);
        let p_dir_2d = (p_ang.cos(), p_ang.sin());
        let pdir = tangent_to_dir(cell_dir, east, north, psx, psz);
        let sh = terrain_height(pdir.x, pdir.y, pdir.z, 5.45).max(3.2);
        let origin = pdir.scale(R_EARTH + sh + 0.35).sub(cell_center);
        let up = pdir;
        let fwd_raw = east.scale(p_dir_2d.0).add(north.scale(p_dir_2d.1));
        let fwd = fwd_raw.sub(up.scale(fwd_raw.dot(up))).normalize();
        let right = fwd.cross(up).normalize();
        let mut rb = RailBuilder {
            verts: &mut out.verts,
            indices: &mut out.indices,
            lights: &mut out.lights,
            origin,
            right,
            up,
            fwd,
        };
        emit_freight_station(&mut rb);
        out.footprints.push((psx, psz, 24.0));
        let rx_2d = right.dot(east);
        let rz_2d = right.dot(north);
        let st_h = sh + 0.35;
        for &(ox, hw_b, hd_b, top_b) in &[
            (-4.38f64, 2.05f64, 18.0f64, 5.6f64),
            (4.38f64, 2.05f64, 18.0f64, 5.6f64),
            (-10.9f64, 4.6f64, 12.2f64, 8.4f64),
        ] {
            out.oriented_boxes.push(OrientedBoxCollider {
                x: (psx + rx_2d * ox) as f32,
                z: (psz + rz_2d * ox) as f32,
                half_w: hw_b as f32,
                half_d: hd_b as f32,
                cos_r: rx_2d as f32,
                sin_r: rz_2d as f32,
                base_h: (st_h - 3.5) as f32,
                top_h: (st_h + top_b) as f32,
            });
        }
        out.station_points.push((psx - rx_2d * 23.5, psz - rz_2d * 23.5));

        let pts = build_station_aligned_track((psx, psz), Some(p_dir_2d), (tx, tz), t_axis, 0.0);
        let mut geom_pts = Vec::with_capacity(pts.len() + 1);
        geom_pts.push((psx - p_dir_2d.0 * 24.0, psz - p_dir_2d.1 * 24.0));
        geom_pts.extend_from_slice(&pts);
        // Buffer stop past the inland end, where the engine comes to rest
        let (p, q) = (pts[pts.len() - 2], pts[pts.len() - 1]);
        let l = (q.0 - p.0).hypot(q.1 - p.1).max(1e-6);
        geom_pts.push((q.0 + (q.0 - p.0) / l * 30.0, q.1 + (q.1 - p.1) / l * 30.0));
        let skip_c: &[(f64, f64)] = if t_axis.is_some() { &[(tx, tz)] } else { &[] };
        emit_rail_geometry(&mut out, key, road_segments, &mut placed_crossings, skip_c, cell_dir, cell_center, east, north, &geom_pts, mobile);
        let rid = hash_route_id(pdir, tdir, 4);
        // Goods trains take turns in the slot that is left for them
        let slot = t_axis.map(|_| Slot { at: ((SLOTS - 1) as f64 + (freight_lines % 2 * SLOTS) as f64) * SLOT_S, every: 2.0 * SLOTS as f64 * SLOT_S });
        freight_lines += 1;
        let run = TrainRun::new(line_len(&pts), true, [None, slot], (rid % 97) as f64);
        register_full_train_route(&mut out, rid, road_segments, cell_dir, east, north, &pts, true, run);
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::road_net::build_cell_road_network;
    use crate::settlement::collect_nearby_city_hubs;
    use crate::tiles::cube_to_sphere_dir;

    /// No two trains ever touch, wherever lines meet: all of them in and around many towns, for two hours.
    #[test]
    fn trains_never_collide() {
        use crate::living_city::Timetable;
        use std::collections::HashMap;
        let mut towns: HashMap<(u8, i32, i32), CityHubInfo> = HashMap::new();
        for (lat, lon) in [(30.7f64, -109.9f64), (44.365, -120.595), (30.0434, -107.00781)] {
            let mid = crate::settlement::city_cell_near(lat, lon);
            for h in settlements_around(TileKey { face: mid.face, level: 11, ix: mid.ix >> 2, iy: mid.iy >> 2 }, 6) {
                towns.insert(h.id, h);
            }
        }
        let mut towns: Vec<_> = towns.into_values().filter(|h| !stations_of(h).is_empty()).collect();
        towns.sort_by_key(|h| h.id);
        let work = |towns: &[CityHubInfo]| {
            let (mut pairs, mut bad) = (0, Vec::new());
            for h in towns {
                let hubs = settlements_around(TileKey { face: h.id.0, level: 11, ix: h.id.1 as u32, iy: h.id.2 as u32 }, 3);
                let rs = plan_routes(&hubs, h.dir, h.east, h.north, 6000.0);
                // Every line at steps of 4 m, with the time table
                let lines: Vec<_> = rs.iter().map(|r| {
                    let len = line_len(&r.pts);
                    let mut fine = Vec::new();
                    for w in r.pts.windows(2) {
                        let n = ((w[1].0 - w[0].0).hypot(w[1].1 - w[0].1) / 4.0).ceil() as usize;
                        fine.extend((0..n).map(|i| lerp2(w[0], w[1], i as f64 / n as f64)));
                    }
                    (fine, len, Timetable::new(r.run, len + 2.0 * OVERRUN_M, false))
                }).collect();
                for i in 0..rs.len() {
                    for j in 0..i {
                        let ((pa, la, ta), (pb, lb, tb)) = (&lines[i], &lines[j]);
                        if !pa.iter().step_by(4).any(|p| rs[j].dist_to(p.0, p.1) < 12.0) {
                            continue;
                        }
                        pairs += 1;
                        let mut hit = 0;
                        for k in 0..7200 {
                            let t = k as f64;
                            let car = |p: &[(f64, f64)], l: f64, s: f64, c: i32| {
                                let u = ((s + c as f64 * 11.4) / l * p.len() as f64).clamp(0.0, p.len() as f64 - 1.0);
                                p[u as usize]
                            };
                            let (sa, sb) = (ta.at(t).0 - OVERRUN_M, tb.at(t).0 - OVERRUN_M);
                            let (a, b) = (car(pa, *la, sa, 0), car(pb, *lb, sb, 0));
                            if (a.0 - b.0).hypot(a.1 - b.1) < 50.0 {
                                let near = (-1..=1).any(|c| (-1..=1).any(|e| {
                                    let (a, b) = (car(pa, *la, sa, c), car(pb, *lb, sb, e));
                                    let ahead = car(pa, *la, sa + 5.0, c);
                                    let l = (ahead.0 - a.0).hypot(ahead.1 - a.1).max(1e-6);
                                    let (u, d) = (((ahead.0 - a.0) / l, (ahead.1 - a.1) / l), (b.0 - a.0, b.1 - a.1));
                                    // Cars are 2.8 m wide
                                    (d.0 * u.0 + d.1 * u.1).abs() < 11.4 && (d.0 * u.1 - d.1 * u.0).abs() < 3.4
                                }));
                                hit += near as usize;
                            }
                        }
                        if hit > 0 {
                            bad.push((h.name(), rs[i].ends, rs[j].ends, hit));
                        }
                    }
                }
            }
            (pairs, bad)
        };
        let parts: Vec<_> = std::thread::scope(|s| {
            let hs: Vec<_> = towns.chunks(towns.len().div_ceil(6)).map(|c| s.spawn(move || work(c))).collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let pairs: usize = parts.iter().map(|p| p.0).sum();
        let bad: Vec<_> = parts.into_iter().flat_map(|p| p.1).collect();
        println!("TRAINS {} towns, {pairs} pairs of lines that meet, {} collide: {:?}", towns.len(), bad.len(), &bad[..bad.len().min(12)]);
        assert!(pairs > 100);
        assert!(bad.is_empty());
    }

    /// Wherever a train can go, the cell it is in must have drawn rails right there.
    #[test]
    fn trains_only_run_on_drawn_rails() {
        use std::collections::HashMap;
        for (lat, lon) in [(30.7f64, -109.9f64), (44.365, -120.595), (30.0434, -107.00781)] {
            let mid = crate::settlement::city_cell_near(lat, lon);
            const R: i32 = 4;
            let mut cells = HashMap::new();
            for dy in -R..=R {
                for dx in -R..=R {
                    let k = TileKey { ix: (mid.ix as i32 + dx) as u32, iy: (mid.iy as i32 + dy) as u32, ..mid };
                    cells.insert((k.ix, k.iy), crate::scatter::build_tile_scatter(k, true));
                }
            }
            let (mut total, mut bare, mut routes) = (0, 0, HashMap::<u64, (usize, bool)>::new());
            for (_, sc) in cells.values() {
                let c = &sc.collider;
                let dir = c.center.normalize();
                for t in &sc.rail_tracks {
                    for p in &t.pts {
                        let d = tangent_to_dir(dir, c.east, c.north, p[0] as f64, p[1] as f64);
                        let k = sphere_dir_to_tile_key(d, 13);
                        let Some((_, at)) = cells.get(&(k.ix, k.iy)) else { continue };
                        let o = &at.collider;
                        let rel = d.scale(R_EARTH + p[2] as f64).sub(o.center);
                        // Rail pieces are at most 18 m long, with vertices at both ends
                        let near = at.landmark_verts.chunks_exact(PROP_VERTEX_STRIDE).any(|v| {
                            (v[0] as f64 - rel.x).powi(2) + (v[1] as f64 - rel.y).powi(2) + (v[2] as f64 - rel.z).powi(2) < 10.0 * 10.0
                        });
                        total += 1;
                        let e = routes.entry(t.route_id).or_insert((0, t.is_freight));
                        if !near {
                            bare += 1;
                            e.0 += 1;
                        }
                    }
                }
            }
            println!("RAILS ({lat}, {lon}): {bare} of {total} track points without rails, bad routes {:?}", routes.values().filter(|r| r.0 > 0).collect::<Vec<_>>());
            assert!(total > 100);
            assert_eq!(bare, 0);
        }
    }

    #[test]
    fn test_rail_network_and_stations_in_city() {
        let ck = crate::settlement::city_cell_near(44.365, -120.595);
        let scale = 2.0 / ((1u64 << 13) as f64);
        let mut total_verts = 0usize;
        let mut total_tracks = 0usize;
        let mut total_stations = 0usize;
        for dy in -1i32..=1 {
            for dx in -1i32..=1 {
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
                let (rnet, _) = build_cell_road_network(k, cd, cc);
                let hubs = collect_nearby_city_hubs(k);
                let rail = build_cell_rail_network(k, &rnet.segments, &hubs, &[], &[], cd, cc, rnet.east, rnet.north, false);
                let vc = rail.verts.len() / PROP_VERTEX_STRIDE;
                assert_eq!(rail.verts.len() % PROP_VERTEX_STRIDE, 0);
                assert_eq!(rail.indices.len() % 3, 0);
                assert!(rail.indices.iter().all(|&i| (i as usize) < vc));
                assert!(rail.verts.iter().all(|v| v.is_finite()));
                total_verts += vc;
                total_tracks += rail.tracks.len();
                total_stations += rail.station_points.len();
            }
        }
        assert!(total_stations >= 1, "expected at least 1 train station near city hub");
        assert!(total_tracks >= 1, "expected railway tracks near city hub");
        assert!(total_verts > 400, "expected detailed station & rail geometry, got {total_verts} verts");
    }

    #[test]
    fn test_rail_road_level_crossing_emitter_valid() {
        let mut verts = Vec::new();
        let mut indices = Vec::new();
        let mut lights = Vec::new();
        let mut rb = RailBuilder {
            verts: &mut verts,
            indices: &mut indices,
            lights: &mut lights,
            origin: DVec3::ZERO,
            right: DVec3::X,
            up: DVec3::Y,
            fwd: DVec3::Z,
        };
        emit_railroad_crossing(&mut rb, 6.6);
        let vc = (verts.len() / PROP_VERTEX_STRIDE) as u32;
        assert!(vc > 150, "expected detailed crossing deck, crossbucks & gates, got {vc} verts");
        assert_eq!(verts.len() % PROP_VERTEX_STRIDE, 0);
        assert_eq!(indices.len() % 3, 0);
        assert!(indices.iter().all(|&i| i < vc));
        assert!(verts.iter().all(|v| v.is_finite()));
        assert!(!lights.is_empty(), "expected crossing night light");
        assert!(intersect_seg_2d(-10.0, 0.0, 10.0, 0.0, 0.0, -10.0, 0.0, 10.0).is_some());
    }

    #[test]
    fn test_zero_buildings_on_railway_tracks_in_city() {
        use crate::scatter::{build_tile_scatter, SCATTER_LEVEL};
        let ck = crate::settlement::city_cell_near(44.365, -120.595);

        let mut total_bldgs = 0usize;
        let mut total_tracks = 0usize;
        let mut rail_overlaps = 0usize;
        for dy in -1i32..=1 {
            for dx in -1i32..=1 {
                let k = TileKey {
                    face: ck.face,
                    level: SCATTER_LEVEL,
                    ix: (ck.ix as i32 + dx) as u32,
                    iy: (ck.iy as i32 + dy) as u32,
                };
                let (_, data) = build_tile_scatter(k, false);
                total_tracks += data.rail_tracks.len();
                total_bldgs += data.collider.buildings.len();
                for b in &data.collider.buildings {
                    let b_rad = (b.width as f64) * 0.50;
                    for tr in &data.rail_tracks {
                        for w in tr.pts.windows(2) {
                            let x0 = w[0][0] as f64;
                            let z0 = w[0][1] as f64;
                            let x1 = w[1][0] as f64;
                            let z1 = w[1][1] as f64;
                            let dx_s = x1 - x0;
                            let dz_s = z1 - z0;
                            let l2 = dx_s * dx_s + dz_s * dz_s;
                            let t = if l2 > 1e-6 {
                                (((b.x as f64 - x0) * dx_s + (b.z as f64 - z0) * dz_s) / l2).clamp(0.0, 1.0)
                            } else {
                                0.0
                            };
                            let d = (b.x as f64 - (x0 + dx_s * t)).hypot(b.z as f64 - (z0 + dz_s * t));
                            if d < b_rad + 2.4 {
                                rail_overlaps += 1;
                                break;
                            }
                        }
                    }
                }
            }
        }
        assert!(total_bldgs > 50 && total_tracks >= 1, "expected city buildings & rail tracks");
        assert_eq!(rail_overlaps, 0, "found {rail_overlaps} buildings pierced by railway tracks!");
    }

    #[test]
    fn test_zero_diagonal_tracks_or_roads_piercing_train_station_platforms() {
        use crate::scatter::{build_tile_scatter, SCATTER_LEVEL};
        // Test BOTH the main city hub AND the exact coordinates from the user screenshot `(60.0, -171.7)`!
        let test_coords = [(44.365f64, -120.595f64), (60.0f64, -171.7f64)];
        let mut checked_stations = 0usize;
        let mut bad_rail_segs = 0usize;
        let mut bad_road_segs = 0usize;
        for &(lat_d, lon_d) in &test_coords {
            let ck = crate::settlement::city_cell_near(lat_d, lon_d);
            for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    let k = TileKey {
                        face: ck.face,
                        level: SCATTER_LEVEL,
                        ix: (ck.ix as i32 + dx) as u32,
                        iy: (ck.iy as i32 + dy) as u32,
                    };
                    let (_, data) = build_tile_scatter(k, false);
                    // Pair of platforms at `(±4.38 * right)` identifies each station center & track axis!
                    for ob in &data.collider.oriented_boxes {
                        if (ob.half_w - 2.405).abs() > 0.005 || ob.half_d < 17.0 {
                            continue;
                        }
                        // Platform axis `fwd` is perpendicular to `right = (cos_r, sin_r)`!
                        let tx = -ob.sin_r as f64;
                        let tz = ob.cos_r as f64;
                        let px = ob.x as f64;
                        let pz = ob.z as f64;
                        checked_stations += 1;
                        // 1. ZERO roads may pierce into the concrete platform box!
                        for rseg in &data.collider.segments {
                            if rseg.kind == RoadKind::Alley {
                                continue;
                            }
                            if rseg.dist_to_point(px, pz) < rseg.half_w + 1.5 {
                                bad_road_segs += 1;
                            }
                        }
                        // 2. Every railway track segment inside `18m` of a platform must be strictly parallel (`|sin| < 0.10`)!
                        for tr in &data.rail_tracks {
                            for w in tr.pts.windows(2) {
                                let x0 = w[0][0] as f64;
                                let z0 = w[0][1] as f64;
                                let x1 = w[1][0] as f64;
                                let z1 = w[1][1] as f64;
                                let mx = 0.5 * (x0 + x1);
                                let mz = 0.5 * (z0 + z1);
                                if (mx - px).hypot(mz - pz) < 18.0 {
                                    let sl = (x1 - x0).hypot(z1 - z0).max(1e-4);
                                    let sdx = (x1 - x0) / sl;
                                    let sdz = (z1 - z0) / sl;
                                    let sin_ang = (sdx * tz - sdz * tx).abs();
                                    if sin_ang > 0.10 {
                                        println!(
                                            "BAD RAIL at ({lat_d},{lon_d}) cell=({},{}) plat=({px:.1},{pz:.1}) seg=({x0:.1},{z0:.1})->({x1:.1},{z1:.1}) sin={sin_ang:.3}",
                                            k.ix, k.iy
                                        );
                                        bad_rail_segs += 1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(checked_stations >= 2, "expected train stations across test cities");
        assert_eq!(bad_road_segs, 0, "found {bad_road_segs} roads piercing train station platforms!");
        assert_eq!(bad_rail_segs, 0, "found {bad_rail_segs} diagonal tracks slicing across station platforms!");
    }
}
