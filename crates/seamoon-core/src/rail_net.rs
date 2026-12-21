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
use crate::noise::hash3a;
use crate::road_net::{tangent_to_dir, CellTerrainCache, CityHubInfo};
use crate::street_props::PROP_VERTEX_STRIDE;
use crate::terrain::{terrain_height, R_EARTH};
use crate::tiles::{sphere_dir_to_tile_key, TileKey};

/// A single continuous 3D railway track polyline inside a canonical L13 cell (in cell-tangent meters).
#[derive(Clone)]
pub struct RailTrackPath {
    /// `(x_m, z_m, elev_m)` waypoints along the rail centerline.
    pub pts: Vec<[f32; 3]>,
    pub total_len: f32,
    pub is_freight: bool,
}

pub struct CellRailNetwork {
    pub verts: Vec<f32>,
    pub indices: Vec<u32>,
    pub lights: Vec<[f32; 4]>,
    pub footprints: Vec<(f64, f64, f64)>,
    /// Station coordinates `(x, z)` so roads connect directly to every station forecourt!
    pub station_points: Vec<(f64, f64)>,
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
            tracks: Vec::new(),
        }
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
}

/// Emit a detailed 3D Train Station (`駅`) aligned along track direction (`+fwd`), with track running at `x = 0`!
/// Side platforms flank both sides (`x = -5.4..-2.3` and `x = +2.3..+5.4`) with arched canopy, station building & night lights.
fn emit_train_station(b: &mut RailBuilder<'_>, is_central: bool, is_freight: bool) {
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

/// Emit a continuous 3D railway track (ballast bed, spaced sleepers, twin steel rails, catenary poles & river viaduct!)
/// along `(x, z)` waypoints and return a `RailTrackPath` for running articulated voxel trains!
#[allow(clippy::too_many_arguments)]
fn emit_rail_polyline(
    out: &mut CellRailNetwork,
    cache: &CellTerrainCache,
    cell_dir: DVec3,
    cell_center: DVec3,
    east: DVec3,
    north: DVec3,
    raw_pts: &[(f64, f64)],
    is_freight: bool,
    mobile: bool,
) {
    if raw_pts.len() < 2 {
        return;
    }

    // Resample polyline to ~18m segments for smooth terrain hugging & clean river bridges!
    let mut pts_2d: Vec<(f64, f64)> = Vec::new();
    pts_2d.push(raw_pts[0]);
    for w in raw_pts.windows(2) {
        let dx = w[1].0 - w[0].0;
        let dz = w[1].1 - w[0].1;
        let seg_l = dx.hypot(dz);
        let steps = ((seg_l / 18.0).ceil() as usize).max(1);
        for s in 1..=steps {
            let t = (s as f64) / (steps as f64);
            pts_2d.push((w[0].0 + dx * t, w[0].1 + dz * t));
        }
    }

    // Sample terrain + smooth elevation (elevating cleanly over rivers & dips into concrete rail viaducts!)
    let n = pts_2d.len();
    let mut h_raw = vec![0.0f64; n];
    let mut is_river = vec![false; n];
    for i in 0..n {
        let (x, z) = pts_2d[i];
        let d = tangent_to_dir(cell_dir, east, north, x, z);
        let gs = cache.sample(x, z);
        let gh = terrain_height(d.x, d.y, d.z, 5.45);
        is_river[i] = gs.river > 0.14 || gh < 2.2;
        h_raw[i] = gh.max(3.2) + (gs.slope * 3.0).min(0.65) + 0.35;
    }
    // Smooth rail grade + lift viaduct spans above water/riverbanks!
    let mut h_rail = h_raw.clone();
    for _ in 0..3 {
        let prev = h_rail.clone();
        for i in 1..(n - 1) {
            let avg = 0.25 * prev[i - 1] + 0.50 * prev[i] + 0.25 * prev[i + 1];
            h_rail[i] = if is_river[i] { avg.max(prev[i] + 2.4) } else { avg.max(h_raw[i] - 0.12) };
        }
    }

    let ballast_col = [0.36, 0.34, 0.32];
    let concrete_col = [0.54, 0.54, 0.52];
    let tie_col = [0.28, 0.21, 0.16];
    let rail_col = [0.76, 0.80, 0.84];
    let pole_col = [0.46, 0.50, 0.54];

    let mut path_pts: Vec<[f32; 3]> = Vec::with_capacity(n);
    let mut acc_dist = 0.0f64;
    let mut next_pole = 18.0f64;

    for i in 0..n {
        path_pts.push([pts_2d[i].0 as f32, pts_2d[i].1 as f32, h_rail[i] as f32]);
    }

    for i in 0..(n - 1) {
        let (x0, z0) = pts_2d[i];
        let (x1, z1) = pts_2d[i + 1];
        let seg_l = (x1 - x0).hypot(z1 - z0);
        if seg_l < 0.5 {
            continue;
        }
        let mx = 0.5 * (x0 + x1);
        let mz = 0.5 * (z0 + z1);
        let mh = 0.5 * (h_rail[i] + h_rail[i + 1]);
        let dh = h_rail[i + 1] - h_rail[i];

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

        let bridge = is_river[i] || is_river[i + 1] || (mh - h_raw[i].min(h_raw[i + 1]) > 1.8);
        let bed_col = if bridge { concrete_col } else { ballast_col };
        let bed_drop = if bridge { -1.4 } else { -1.8 };

        let mut rb = RailBuilder {
            verts: &mut out.verts,
            indices: &mut out.indices,
            lights: &mut out.lights,
            origin: p0,
            right,
            up: true_up,
            fwd,
        };

        // 1. Continuous ballast bed (or concrete viaduct box deck!)
        let hw = if bridge { 2.4 } else { 2.05 };
        rb.add_box(-hw, hw, bed_drop, 0.14, -0.25, len3 + 0.25, bed_col, 0.0);

        // 2. Twin metallic steel rails (`±0.75m` gauge, raised `+0.14..+0.34m`)
        rb.add_box(-0.84, -0.66, 0.14, 0.34, -0.15, len3 + 0.15, rail_col, 0.0);
        rb.add_box(0.66, 0.84, 0.14, 0.34, -0.15, len3 + 0.15, rail_col, 0.0);

        // 3. Railway Sleepers (`枕木`) spaced cleanly along the track
        let tie_step = if mobile { 6.0 } else { 4.2 };
        let mut ts = 1.2;
        while ts < len3 - 0.6 {
            rb.add_box(-1.35, 1.35, 0.10, 0.20, ts - 0.24, ts + 0.24, tie_col, 0.0);
            ts += tie_step;
        }

        // 4. Viaduct Concrete Piers when spanning rivers/valleys!
        if bridge && (i % 2 == 0) {
            rb.add_box(-1.1, 1.1, -18.0, bed_drop, len3 * 0.5 - 0.85, len3 * 0.5 + 0.85, concrete_col, 0.0);
            // Viaduct low safety parapets
            rb.add_box(-hw, -hw + 0.30, 0.14, 1.05, -0.15, len3 + 0.15, concrete_col, 0.0);
            rb.add_box(hw - 0.30, hw, 0.14, 1.05, -0.15, len3 + 0.15, concrete_col, 0.0);
        }

        // 5. Overhead Electric Catenary Masts (`架線柱`) every ~44m!
        let _ = dh;
        if acc_dist + len3 >= next_pole && !mobile {
            let local_z = (next_pole - acc_dist).clamp(0.5, len3 - 0.5);
            rb.add_box(2.15, 2.42, -0.8, 6.6, local_z - 0.14, local_z + 0.14, pole_col, 0.0);
            rb.add_box(-1.4, 2.35, 5.85, 6.05, local_z - 0.10, local_z + 0.10, pole_col, 0.0);
            next_pole += 44.0;
        }

        acc_dist += len3;
    }

    if acc_dist >= 35.0 {
        out.tracks.push(RailTrackPath {
            pts: path_pts,
            total_len: acc_dist as f32,
            is_freight,
        });
    }
}

/// Build the procedural Railway Network & Train Stations for a canonical L13 cell,
/// connecting city hubs, stadiums, industrial plants, and coastal container ports!
#[allow(clippy::too_many_arguments)]
pub fn build_cell_rail_network(
    key: TileKey,
    cache: &CellTerrainCache,
    city_hubs: &[CityHubInfo],
    port_and_ind_points: &[(f64, f64, bool)],
    cell_dir: DVec3,
    cell_center: DVec3,
    east: DVec3,
    north: DVec3,
    mobile: bool,
) -> CellRailNetwork {
    let mut out = CellRailNetwork::default();
    let half_cell_m = (std::f64::consts::FRAC_PI_2 * R_EARTH / ((1u64 << key.level) as f64)) * 0.56;
    let clip = half_cell_m + 180.0;

    // 1. For each nearby City Hub, define deterministic Station anchor positions:
    //    - Central Station (`中央駅`) near CBD
    //    - Industrial Freight Station (`貨物駅`) in industrial sector
    //    - Outer / Stadium Station (`公園・スタジアム駅`) on opposite side of town
    let mut hub_centrals: Vec<(f64, f64, f64)> = Vec::new(); // (x, z, urban)

    for (hi, hub) in city_hubs.iter().enumerate() {
        let h_rel = hub.dir.scale(R_EARTH).sub(cell_center);
        let hx = h_rel.dot(east);
        let hz = h_rel.dot(north);
        let h_seed = ((hub.dir.x * 1e5) as i32)
            .wrapping_mul(73856093)
            ^ ((hub.dir.z * 1e5) as i32).wrapping_mul(19349663)
            ^ (hi as i32 * 26544357);
        let s_scale = (0.72 + 0.52 * hub.urban).clamp(0.78, 1.24);
        let ind_ang = hub.industrial_angle;
        let r0 = hash3a(hi as i32, 5, 11, h_seed);

        // Central Station (~140m offset from hub center along orthogonal axis so it never overlaps hub roundabout)
        let c_ang = ind_ang + std::f64::consts::FRAC_PI_2 * (if r0 > 0.5 { 1.0 } else { -1.0 });
        let cx = hx + c_ang.cos() * (145.0 * s_scale);
        let cz = hz + c_ang.sin() * (145.0 * s_scale);
        hub_centrals.push((cx, cz, hub.urban));

        // Industrial Freight Station (`貨物駅`) in Industrial Zone
        let ix = hx + ind_ang.cos() * (1120.0 * s_scale);
        let iz = hz + ind_ang.sin() * (1120.0 * s_scale);

        // Opposite District / Stadium Commuter Station (`スタジアム駅`)
        let ox = hx + (ind_ang + std::f64::consts::PI * 1.08).cos() * (640.0 * s_scale);
        let oz = hz + (ind_ang + std::f64::consts::PI * 1.08).sin() * (640.0 * s_scale);

        // Emit Stations owned by THIS L13 cell!
        let station_specs: [(f64, f64, f64, bool, bool); 3] = [
            (cx, cz, (iz - cz).atan2(ix - cx), true, false),
            (ix, iz, (cz - iz).atan2(cx - ix), false, true),
            (ox, oz, (cz - oz).atan2(cx - ox), false, false),
        ];
        for &(sx, sz, track_ang, is_central, is_freight) in &station_specs {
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
            let origin = sd.scale(R_EARTH + sh + 0.35).sub(cell_center);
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
            emit_train_station(&mut rb, is_central, is_freight);
            out.footprints.push((sx, sz, if is_central { 30.0 } else { 24.0 }));
            out.station_points.push((sx, sz));
        }

        // Emit Intra-City Mainline Track: Outer/Stadium Station <-> Central Station <-> Industrial Station!
        let legs: [((f64, f64), (f64, f64), bool); 2] = [
            ((ox, oz), (cx, cz), false),
            ((cx, cz), (ix, iz), true),
        ];
        for &(a, b, is_freight) in &legs {
            // Coarse AABB clip against this cell
            if a.0.max(b.0) < -clip || a.0.min(b.0) > clip || a.1.max(b.1) < -clip || a.1.min(b.1) > clip {
                continue;
            }
            let dist = (b.0 - a.0).hypot(b.1 - a.1).max(1.0);
            let steps = ((dist / 48.0).ceil() as usize).clamp(4, 40);
            let mut run: Vec<(f64, f64)> = Vec::new();
            for s in 0..=steps {
                let t = (s as f64) / (steps as f64);
                let x = a.0 + (b.0 - a.0) * t;
                let z = a.1 + (b.1 - a.1) * t;
                if x.abs() <= clip && z.abs() <= clip {
                    run.push((x, z));
                } else if run.len() >= 2 {
                    emit_rail_polyline(&mut out, cache, cell_dir, cell_center, east, north, &run, is_freight, mobile);
                    run.clear();
                } else {
                    run.clear();
                }
            }
            if run.len() >= 2 {
                emit_rail_polyline(&mut out, cache, cell_dir, cell_center, east, north, &run, is_freight, mobile);
            }
        }
    }

    // 2. Inter-City Trunk Railway (`都市間幹線鉄道`) connecting closest neighboring city central stations!
    if hub_centrals.len() >= 2 {
        for i in 0..hub_centrals.len() {
            let (ax, az, _) = hub_centrals[i];
            let mut best_j: Option<(usize, f64)> = None;
            for j in (i + 1)..hub_centrals.len() {
                let (bx, bz, _) = hub_centrals[j];
                let d = (bx - ax).hypot(bz - az);
                if d > 1200.0 && d < 28_000.0 && best_j.map_or(true, |b| d < b.1) {
                    best_j = Some((j, d));
                }
            }
            if let Some((j, dist)) = best_j {
                let (bx, bz, _) = hub_centrals[j];
                if ax.max(bx) < -clip || ax.min(bx) > clip || az.max(bz) < -clip || az.min(bz) > clip {
                    continue;
                }
                let dx = bx - ax;
                let dz = bz - az;
                let px = -dz / dist;
                let pz = dx / dist;
                // Gentle opposite curve from inter-city highway so rail glides cleanly beside the expressway!
                let ctrl = (0.5 * (ax + bx) + px * (dist * 0.06), 0.5 * (az + bz) + pz * (dist * 0.06));
                let steps = ((dist / 65.0).ceil() as usize).clamp(16, 260);
                let mut run: Vec<(f64, f64)> = Vec::new();
                for s in 0..=steps {
                    let t = (s as f64) / (steps as f64);
                    let omt = 1.0 - t;
                    let x = omt * omt * ax + 2.0 * omt * t * ctrl.0 + t * t * bx;
                    let z = omt * omt * az + 2.0 * omt * t * ctrl.1 + t * t * bz;
                    if x.abs() <= clip && z.abs() <= clip {
                        run.push((x, z));
                    } else if run.len() >= 2 {
                        emit_rail_polyline(&mut out, cache, cell_dir, cell_center, east, north, &run, false, mobile);
                        run.clear();
                    } else {
                        run.clear();
                    }
                }
                if run.len() >= 2 {
                    emit_rail_polyline(&mut out, cache, cell_dir, cell_center, east, north, &run, false, mobile);
                }
            }
        }
    }

    // 3. Port & Coastal Industrial Freight Rail Spur (`港湾・工業地帯への貨物引き込み線`)!
    for &(px, pz, is_port) in port_and_ind_points {
        if !is_port {
            continue;
        }
        // Connect coastal port freight dock to nearest city central station (or inland trunk ~420m)!
        let target = hub_centrals
            .iter()
            .min_by(|a, b| (a.0 - px).hypot(a.1 - pz).total_cmp(&(b.0 - px).hypot(b.1 - pz)))
            .map(|h| (h.0, h.1));
        let (tx, tz) = if let Some((cx, cz)) = target {
            let d = (cx - px).hypot(cz - pz).max(1.0);
            if d <= 3800.0 {
                // Clamp within cell clip so the freight line enters smoothly from inland toward the port!
                let span = d.min(clip * 0.95);
                (px + (cx - px) / d * span, pz + (cz - pz) / d * span)
            } else {
                (px * 0.25, pz * 0.25)
            }
        } else {
            (px * 0.25, pz * 0.25)
        };
        if (tx - px).hypot(tz - pz) >= 45.0 {
            let pts = [(px, pz), (0.5 * (px + tx), 0.5 * (pz + tz)), (tx, tz)];
            emit_rail_polyline(&mut out, cache, cell_dir, cell_center, east, north, &pts, true, mobile);
            // Add a compact Port Freight Station right beside the port yard!
            let sd = tangent_to_dir(cell_dir, east, north, px, pz);
            let sh = terrain_height(sd.x, sd.y, sd.z, 5.45).max(3.2);
            let origin = sd.scale(R_EARTH + sh + 0.35).sub(cell_center);
            let up = sd;
            let ang = (tz - pz).atan2(tx - px);
            let fwd_raw = east.scale(ang.cos()).add(north.scale(ang.sin()));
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
            emit_train_station(&mut rb, false, true);
            out.footprints.push((px, pz, 24.0));
            out.station_points.push((px, pz));
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::road_net::{build_cell_road_network, collect_nearby_city_hubs};
    use crate::tiles::cube_to_sphere_dir;

    #[test]
    fn test_rail_network_and_stations_in_city() {
        let lat = 44.365f64.to_radians();
        let lon = (-120.595f64).to_radians();
        let dir = DVec3::new(lat.cos() * lon.cos(), lat.sin(), lat.cos() * lon.sin()).normalize();
        let ck = sphere_dir_to_tile_key(dir, 13);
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
                let (rnet, cache) = build_cell_road_network(k, cd, cc, false);
                let hubs = collect_nearby_city_hubs(k);
                let rail = build_cell_rail_network(k, &cache, &hubs, &[], cd, cc, rnet.east, rnet.north, false);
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
}
