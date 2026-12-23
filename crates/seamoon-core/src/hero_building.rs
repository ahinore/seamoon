//! Tier-0 High-Detail Procedural Architecture & Enterable Multi-Floor 3D Interior Generator.
//!
//! Promotes buildings within ~145m of the camera into true-meter-scale, high-detail 3D architecture
//! with ZERO wall flicker, real 3D recessed windows, grand road-facing portico entrances, walkable
//! ground-floor lobbies/rooms, staircases, 2nd-floor open-atrium mezzanines, warm glowing ceiling
//! fixtures, and zone-themed 3D furniture — all batched into 1 opaque + 1 translucent glass draw call!

use crate::math::DVec3;
use crate::terrain::{terrain_height, R_EARTH};

/// World-space Hero Building vertex stride (17 floats = 68 bytes):
/// `pos3 + norm3 + matAo2 + localPos3 + bldgCenter3 + meta3(seed, styleZone, axisId)`
pub const HERO_VERTEX_STRIDE: usize = 17;

/// Shared 1:1 architectural envelope `(width_frac, depth_frac, body_top_frac)` matching
/// `voxel_city::build_voxel_archetype(arch)` bit-for-bit so Tier-1 Voxel -> Tier-0 Hero crossfade
/// NEVER shifts building footprint, eave height, or roof peak!
#[inline]
pub fn archetype_envelope(arch: u8) -> (f64, f64, f64) {
    match arch {
        0 => (1.000, 1.000, 0.773), // Stepped Classic Skyscraper
        1 => (1.000, 1.000, 0.905), // Podium Glass Curtain-Wall Tower
        2 => (0.833, 0.833, 0.818), // Department Store / Commercial Corner
        3 => (0.800, 0.800, 0.625), // High-Street Shophouse / Café
        4 => (0.857, 0.714, 0.545), // Civic / Market Hall Pavilion
        5 => (0.800, 0.800, 0.520), // Detached Pitched-Roof Family House
        6 => (0.833, 0.833, 0.680), // Courtyard Villa / Low Residence
        7 => (1.000, 0.667, 0.833), // Mid-Rise Balcony Apartment Block
        8 => (0.800, 0.800, 0.600), // Regional Layered-Eave Home / Chalet
        9 => (1.000, 0.714, 0.455), // Sawtooth-Roof Industrial Factory + Smokestack
        10 => (1.000, 0.714, 0.667), // Wide Logistics Warehouse
        // Cyberpunk megastructures (never promoted to a walk-in hero mesh; solid collider)
        12 => (1.000, 1.000, 0.900), // Megatower
        13 => (1.000, 1.000, 0.900), // Stacked tenement
        14 => (1.000, 0.572, 0.930), // Linked twin towers
        15 => (1.000, 1.000, 0.900), // Terraced arcology
        _ => (1.000, 0.833, 0.615), // Twin Silo & Industrial Plant
    }
}

/// Shared enterable doorway & interior layout metrics so visual geometry, Tier-1 Voxel silhouette
/// & physics collision (`BuildingCollider`) agree to `0.000 mm`!
#[derive(Clone, Copy, Debug)]
pub struct EnterableSpec {
    pub half_w: f64,
    pub half_d: f64,
    pub body_top: f64,
    pub wall_t: f64,
    pub floor_y: f64,
    pub door_half_w: f64,
    pub door_h: f64,
    pub gf_h: f64,
    pub has_mezzanine: bool,
    pub mezz_y: f64,
    pub mezz_z_max: f64,
    pub interior_top: f64,
    // Staircase bounding box in building-local space (rises from `stair_z0` -> `stair_z1`)
    pub stair_x0: f64,
    pub stair_x1: f64,
    pub stair_z0: f64,
    pub stair_z1: f64,
}

impl EnterableSpec {
    #[inline]
    pub fn from_dims(width: f64, height: f64, zone: u8, arch: u8) -> Self {
        let (wf, df, body_frac) = archetype_envelope(arch);
        let w = width.clamp(10.0, 48.0);
        let hw = (w * 0.5 * wf).max(4.4);
        let hd = (w * 0.5 * df).max(4.2);
        let body_top = (height * body_frac).max(4.4);
        let wall_t: f64 = 0.45;
        let floor_y: f64 = 0.35;
        let is_residential = zone == 2;
        let door_half_w = if is_residential {
            (hw * 0.25).clamp(1.45, 2.2)
        } else {
            (hw * 0.28).clamp(2.05, 3.0)
        };
        let max_int_top = (body_top - 0.28).max(floor_y + 3.4);
        let gf_h: f64 = if is_residential {
            3.55f64.min(max_int_top - floor_y)
        } else {
            4.35f64.min(max_int_top - floor_y)
        };
        let door_h: f64 = if is_residential {
            2.80f64.min(gf_h - 0.35)
        } else {
            3.45f64.min(gf_h - 0.35)
        };
        let mezz_y: f64 = floor_y + gf_h;
        let f2_h: f64 = if is_residential { 3.0 } else { 3.4 };
        // Only add a 2nd-floor mezzanine when the building's Voxel eave `body_top` genuinely fits 2 stories!
        let has_mezzanine = max_int_top >= mezz_y + 2.55 && hw >= 5.2 && hd >= 4.8;
        let mezz_z_max: f64 = 0.0;
        let interior_top = if has_mezzanine {
            (mezz_y + f2_h).min(max_int_top)
        } else {
            floor_y + gf_h
        };
        let stair_x1 = hw - wall_t - 0.15;
        let stair_x0 = (stair_x1 - 2.0).max(door_half_w + 0.45);
        let stair_z0 = (hd - wall_t - 1.2).min(3.8);
        let stair_z1 = (stair_z0 - 4.8).max(-hd + wall_t + 1.4);
        Self {
            half_w: hw,
            half_d: hd,
            body_top,
            wall_t,
            floor_y,
            door_half_w,
            door_h,
            gf_h,
            has_mezzanine,
            mezz_y,
            mezz_z_max,
            interior_top,
            stair_x0,
            stair_x1,
            stair_z0,
            stair_z1,
        }
    }
}

/// Generated Hero Building mesh stored relative to the building's base `pos_abs` (zero float32 jitter!).
pub struct HeroBuildingMesh {
    pub opaque_verts: Vec<f32>,
    pub opaque_indices: Vec<u32>,
    pub glass_verts: Vec<f32>,
    pub glass_indices: Vec<u32>,
}

struct MeshBuilder {
    rx: DVec3,
    up: DVec3,
    rz: DVec3,
    seed: f32,
    style_zone: f32,
    opaque_verts: Vec<f32>,
    opaque_indices: Vec<u32>,
    glass_verts: Vec<f32>,
    glass_indices: Vec<u32>,
}

impl MeshBuilder {
    fn new(up: DVec3, rot_y: f64, seed: f32, style_zone: f32) -> Self {
        let ref_a = if up.y.abs() < 0.92 { DVec3::Y } else { DVec3::X };
        let east = ref_a.cross(up).normalize();
        let south = east.cross(up);
        let (sn, cs) = rot_y.sin_cos();
        let rx = east.scale(cs).add(south.scale(sn));
        let rz = east.scale(-sn).add(south.scale(cs));
        Self {
            rx,
            up,
            rz,
            seed,
            style_zone,
            opaque_verts: Vec::with_capacity(2200 * HERO_VERTEX_STRIDE),
            opaque_indices: Vec::with_capacity(3300),
            glass_verts: Vec::with_capacity(180 * HERO_VERTEX_STRIDE),
            glass_indices: Vec::with_capacity(270),
        }
    }

    #[inline]
    fn to_world(&self, lx: f64, ly: f64, lz: f64) -> [f32; 3] {
        let p = self.rx.scale(lx).add(self.up.scale(ly)).add(self.rz.scale(lz));
        [p.x as f32, p.y as f32, p.z as f32]
    }

    #[inline]
    fn norm_to_world(&self, nx: f64, ny: f64, nz: f64) -> [f32; 3] {
        let n = self.rx.scale(nx).add(self.up.scale(ny)).add(self.rz.scale(nz)).normalize();
        [n.x as f32, n.y as f32, n.z as f32]
    }

    #[allow(clippy::too_many_arguments)]
    fn push_quad(
        &mut self,
        is_glass: bool,
        pts: [[f64; 3]; 4],
        ln: [f64; 3],
        mat_id: f32,
        aos: [f32; 4],
    ) {
        let wn = self.norm_to_world(ln[0], ln[1], ln[2]);
        let axis_id: f32 = if ln[0] > 0.5 {
            0.0
        } else if ln[0] < -0.5 {
            1.0
        } else if ln[1] > 0.5 {
            2.0
        } else if ln[1] < -0.5 {
            3.0
        } else if ln[2] > 0.5 {
            4.0
        } else {
            5.0
        };
        let seed = self.seed;
        let sz = self.style_zone;
        let wp = [
            self.to_world(pts[0][0], pts[0][1], pts[0][2]),
            self.to_world(pts[1][0], pts[1][1], pts[1][2]),
            self.to_world(pts[2][0], pts[2][1], pts[2][2]),
            self.to_world(pts[3][0], pts[3][1], pts[3][2]),
        ];
        let (verts, indices) = if is_glass {
            (&mut self.glass_verts, &mut self.glass_indices)
        } else {
            (&mut self.opaque_verts, &mut self.opaque_indices)
        };
        let base = (verts.len() / HERO_VERTEX_STRIDE) as u32;
        for i in 0..4 {
            verts.extend_from_slice(&[
                wp[i][0], wp[i][1], wp[i][2],
                wn[0], wn[1], wn[2],
                mat_id, aos[i],
                pts[i][0] as f32, pts[i][1] as f32, pts[i][2] as f32,
                0.0, 0.0, 0.0, // bldgCenter placeholder (filled with exact `rel` in BatchedHeroMesh::push_hero!)
                seed, sz, axis_id,
            ]);
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    /// Add an axis-aligned 3D box in building-local meters with per-face material IDs:
    /// `mats = [+X, -X, +Y, -Y, +Z, -Z]` (pass `< 0.0` to skip an invisible hidden face!).
    #[allow(clippy::too_many_arguments)]
    fn add_box_faces(
        &mut self,
        x0: f64, y0: f64, z0: f64,
        x1: f64, y1: f64, z1: f64,
        mats: [f32; 6],
        ao_bot: f32,
        ao_top: f32,
    ) {
        if x1 <= x0 + 1e-4 || y1 <= y0 + 1e-4 || z1 <= z0 + 1e-4 {
            return;
        }
        // +X
        if mats[0] >= 0.0 {
            self.push_quad(false, [[x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1]], [1.0, 0.0, 0.0], mats[0], [ao_bot, ao_bot, ao_top, ao_top]);
        }
        // -X
        if mats[1] >= 0.0 {
            self.push_quad(false, [[x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0]], [-1.0, 0.0, 0.0], mats[1], [ao_bot, ao_bot, ao_top, ao_top]);
        }
        // +Y
        if mats[2] >= 0.0 {
            self.push_quad(false, [[x0, y1, z1], [x1, y1, z1], [x1, y1, z0], [x0, y1, z0]], [0.0, 1.0, 0.0], mats[2], [ao_top, ao_top, ao_top, ao_top]);
        }
        // -Y
        if mats[3] >= 0.0 {
            self.push_quad(false, [[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]], [0.0, -1.0, 0.0], mats[3], [ao_bot, ao_bot, ao_bot, ao_bot]);
        }
        // +Z
        if mats[4] >= 0.0 {
            self.push_quad(false, [[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], [0.0, 0.0, 1.0], mats[4], [ao_bot, ao_bot, ao_top, ao_top]);
        }
        // -Z
        if mats[5] >= 0.0 {
            self.push_quad(false, [[x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0]], [0.0, 0.0, -1.0], mats[5], [ao_bot, ao_bot, ao_top, ao_top]);
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn add_box(&mut self, x0: f64, y0: f64, z0: f64, x1: f64, y1: f64, z1: f64, mat: f32, ao_bot: f32, ao_top: f32) {
        self.add_box_faces(x0, y0, z0, x1, y1, z1, [mat; 6], ao_bot, ao_top);
    }

    /// Add a real 3D double-sided glass window pane (vertical, centered in a wall opening).
    fn add_glass_z(&mut self, x0: f64, y0: f64, x1: f64, y1: f64, z: f64) {
        self.push_quad(true, [[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]], [0.0, 0.0, 1.0], 3.0, [1.0; 4]);
    }

    fn add_glass_x(&mut self, z0: f64, y0: f64, z1: f64, y1: f64, x: f64) {
        self.push_quad(true, [[x, y0, z1], [x, y0, z0], [x, y1, z0], [x, y1, z1]], [1.0, 0.0, 0.0], 3.0, [1.0; 4]);
    }

    /// Build a wall segment along X (facing `+Z` or `-Z`) with real carved 3D open windows,
    /// stone sills, lintels, window mullions & translucent glass panes!
    #[allow(clippy::too_many_arguments)]
    fn add_windowed_wall_z(
        &mut self,
        x0: f64, x1: f64,
        y0: f64, y1: f64,
        z_in: f64, z_out: f64, // `z_in < z_out` for +Z front wall; `z_out < z_in` for -Z back wall
        n_wins: usize,
        sill_h: f64,
        head_gap: f64,
        ext_mat: f32,
        int_mat: f32,
        trim_mat: f32,
    ) {
        let (zb0, zb1) = if z_in < z_out { (z_in, z_out) } else { (z_out, z_in) };
        let front_pos_z = z_out > z_in;
        let mats = if front_pos_z {
            [ext_mat, ext_mat, trim_mat, int_mat, ext_mat, int_mat]
        } else {
            [ext_mat, ext_mat, trim_mat, int_mat, int_mat, ext_mat]
        };
        let span = x1 - x0;
        let wy0 = (y0 + sill_h).min(y1 - 0.8);
        let wy1 = (y1 - head_gap).max(wy0 + 0.6);
        if n_wins == 0 || span < 2.2 || wy1 <= wy0 + 0.5 {
            self.add_box_faces(x0, y0, zb0, x1, y1, zb1, mats, 0.86, 0.98);
            return;
        }
        // Bottom spandrel & top header beam
        self.add_box_faces(x0, y0, zb0, x1, wy0, zb1, mats, 0.80, 0.92);
        self.add_box_faces(x0, wy1, zb0, x1, y1, zb1, mats, 0.90, 0.98);

        let bay = span / (n_wins as f64);
        let win_w = (bay * 0.64).clamp(1.1, 3.2);
        let pier_h = (bay - win_w) * 0.5;
        let z_mid = 0.5 * (zb0 + zb1);
        let sill_protrude = if front_pos_z { 0.14 } else { -0.14 };

        let mut cur_x = x0;
        for wi in 0..n_wins {
            let wx0 = x0 + (wi as f64) * bay + pier_h;
            let wx1 = wx0 + win_w;
            // Solid pier before window
            self.add_box_faces(cur_x, wy0, zb0, wx0, wy1, zb1, mats, 0.88, 0.96);
            // Extruded stone sill & lintel
            let (sz0, sz1) = if front_pos_z { (zb0 - 0.04, zb1 + sill_protrude) } else { (zb0 + sill_protrude, zb1 + 0.04) };
            self.add_box(wx0 - 0.08, wy0 - 0.10, sz0, wx1 + 0.08, wy0 + 0.06, sz1, trim_mat, 0.86, 0.96);
            self.add_box(wx0 - 0.06, wy1 - 0.04, sz0, wx1 + 0.06, wy1 + 0.10, sz1, trim_mat, 0.86, 0.96);
            // Center vertical mullion & upper transom bar
            let wxc = 0.5 * (wx0 + wx1);
            self.add_box(wxc - 0.045, wy0 + 0.04, z_mid - 0.05, wxc + 0.045, wy1 - 0.04, z_mid + 0.05, trim_mat, 0.90, 0.95);
            let trans_y = wy0 + (wy1 - wy0) * 0.72;
            self.add_box(wx0, trans_y - 0.04, z_mid - 0.05, wx1, trans_y + 0.04, z_mid + 0.05, trim_mat, 0.90, 0.95);
            // Real translucent glass pane!
            self.add_glass_z(wx0 + 0.02, wy0 + 0.04, wx1 - 0.02, wy1 - 0.04, z_mid);
            cur_x = wx1;
        }
        // Final pier
        self.add_box_faces(cur_x, wy0, zb0, x1, wy1, zb1, mats, 0.88, 0.96);
    }

    /// Build a side wall along Z (facing `+X` or `-X`) with real carved 3D open windows & translucent glass!
    #[allow(clippy::too_many_arguments)]
    fn add_windowed_wall_x(
        &mut self,
        z0: f64, z1: f64,
        y0: f64, y1: f64,
        x_in: f64, x_out: f64,
        n_wins: usize,
        sill_h: f64,
        head_gap: f64,
        ext_mat: f32,
        int_mat: f32,
        trim_mat: f32,
    ) {
        let (xb0, xb1) = if x_in < x_out { (x_in, x_out) } else { (x_out, x_in) };
        let pos_x = x_out > x_in;
        let mats = if pos_x {
            [ext_mat, int_mat, trim_mat, int_mat, ext_mat, ext_mat]
        } else {
            [int_mat, ext_mat, trim_mat, int_mat, ext_mat, ext_mat]
        };
        let span = z1 - z0;
        let wy0 = (y0 + sill_h).min(y1 - 0.8);
        let wy1 = (y1 - head_gap).max(wy0 + 0.6);
        if n_wins == 0 || span < 2.2 || wy1 <= wy0 + 0.5 {
            self.add_box_faces(xb0, y0, z0, xb1, y1, z1, mats, 0.86, 0.98);
            return;
        }
        self.add_box_faces(xb0, y0, z0, xb1, wy0, z1, mats, 0.80, 0.92);
        self.add_box_faces(xb0, wy1, z0, xb1, y1, z1, mats, 0.90, 0.98);

        let bay = span / (n_wins as f64);
        let win_w = (bay * 0.64).clamp(1.1, 3.2);
        let pier_h = (bay - win_w) * 0.5;
        let x_mid = 0.5 * (xb0 + xb1);
        let sill_protrude = if pos_x { 0.14 } else { -0.14 };

        let mut cur_z = z0;
        for wi in 0..n_wins {
            let wz0 = z0 + (wi as f64) * bay + pier_h;
            let wz1 = wz0 + win_w;
            self.add_box_faces(xb0, wy0, cur_z, xb1, wy1, wz0, mats, 0.88, 0.96);
            let (sx0, sx1) = if pos_x { (xb0 - 0.04, xb1 + sill_protrude) } else { (xb0 + sill_protrude, xb1 + 0.04) };
            self.add_box(sx0, wy0 - 0.10, wz0 - 0.08, sx1, wy0 + 0.06, wz1 + 0.08, trim_mat, 0.86, 0.96);
            self.add_box(sx0, wy1 - 0.04, wz0 - 0.06, sx1, wy1 + 0.10, wz1 + 0.06, trim_mat, 0.86, 0.96);
            let wzc = 0.5 * (wz0 + wz1);
            self.add_box(x_mid - 0.05, wy0 + 0.04, wzc - 0.045, x_mid + 0.05, wy1 - 0.04, wzc + 0.045, trim_mat, 0.90, 0.95);
            let trans_y = wy0 + (wy1 - wy0) * 0.72;
            self.add_box(x_mid - 0.05, trans_y - 0.04, wz0, x_mid + 0.05, trans_y + 0.04, wz1, trim_mat, 0.90, 0.95);
            self.add_glass_x(wz0 + 0.02, wy0 + 0.04, wz1 - 0.02, wy1 - 0.04, x_mid);
            cur_z = wz1;
        }
        self.add_box_faces(xb0, wy0, cur_z, xb1, wy1, z1, mats, 0.88, 0.96);
    }

    /// Build a unified high-detail upper-story facade tier (`y0..y1`) whose vertical piers, corner pilasters,
    /// and 3D mullioned window bays align 1:1 with the enterable ground & 2nd floor below!
    /// Supports 3 architectural facade modes:
    /// - `mode = 0`: Classic Masonry / Stone with 3D extruded sills, lintels & vertical/transom mullions
    /// - `mode = 1`: Modern CBD Glass Curtain Wall with continuous vertical metallic fins & recessed spandrels
    /// - `mode = 2`: Residential Apartment Block with protruding 3D balconies & railings on EVERY story!
    #[allow(clippy::too_many_arguments)]
    fn add_upper_facade_block(
        &mut self,
        hw: f64,
        hd: f64,
        y0: f64,
        y1: f64,
        story_h: f64,
        n_bays_x: usize,
        n_bays_z: usize,
        wall_mat: f32,
        acc_mat: f32,
        trim_mat: f32,
        facade_mode: u8,
    ) {
        let total_h = y1 - y0;
        if total_h <= 0.01 {
            return;
        }
        if total_h < 1.8 {
            // Short frieze / attic band: emit a solid sealed masonry wall instead of returning empty air -> ZERO floating roofs!
            self.add_box_faces(
                -hw, y0, -hd,
                hw, y1, hd,
                [wall_mat, wall_mat, 4.0, -1.0, wall_mat, wall_mat],
                0.86, 0.98,
            );
            return;
        }
        let recess = if facade_mode == 1 { 0.18 } else { 0.28 };
        // Inner reflective glass core recessed behind outer facade piers -> true 3D window depth on EVERY floor!
        self.add_box_faces(
            -hw + recess, y0, -hd + recess,
            hw - recess, y1, hd - recess,
            [3.0, 3.0, 4.0, -1.0, 3.0, 3.0],
            0.84, 0.98,
        );

        let n_stories = ((total_h / story_h).round() as usize).max(1);
        let sh = total_h / (n_stories as f64);
        let bay_w_x = (hw * 2.0) / (n_bays_x as f64);
        let bay_w_z = (hd * 2.0) / (n_bays_z as f64);
        let pil_w = if facade_mode == 1 {
            0.22 // sleek aluminum curtain-wall vertical fins!
        } else {
            (bay_w_x.min(bay_w_z) * 0.28).clamp(0.46, 1.00)
        };
        let pier_mat = if facade_mode == 1 { 6.0 } else { wall_mat };

        // Continuous corner pilasters matching ground & 2nd floor alignment
        let cw = if facade_mode == 1 { 0.42 } else { (pil_w * 1.15).clamp(0.55, 1.10) };
        for &(sx, sz) in &[(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
            let x0 = if sx < 0.0 { -hw - 0.04 } else { hw - cw };
            let x1 = if sx < 0.0 { -hw + cw } else { hw + 0.04 };
            let z0 = if sz < 0.0 { -hd - 0.04 } else { hd - cw };
            let z1 = if sz < 0.0 { -hd + cw } else { hd + 0.04 };
            self.add_box(x0, y0, z0, x1, y1, z1, if facade_mode == 1 { 6.0 } else { acc_mat }, 0.85, 0.98);
        }

        // Front & Back (`±Z`) vertical facade piers + center 3D window mullions along X
        let mw = 0.055;
        let mz = recess * 0.55;
        let fin_out = if facade_mode == 1 { 0.14 } else { 0.02 };
        for bi in 0..n_bays_x {
            if bi > 0 {
                let cx = -hw + (bi as f64) * bay_w_x;
                let p0 = cx - pil_w * 0.5;
                let p1 = cx + pil_w * 0.5;
                self.add_box(p0, y0, hd - recess - 0.02, p1, y1, hd + fin_out, pier_mat, 0.86, 0.96);
                self.add_box(p0, y0, -hd - fin_out, p1, y1, -hd + recess + 0.02, pier_mat, 0.86, 0.96);
            }
            let mid = -hw + ((bi as f64) + 0.5) * bay_w_x;
            self.add_box(mid - mw, y0, hd - recess - 0.01, mid + mw, y1, hd - mz, acc_mat, 0.88, 0.96);
            self.add_box(mid - mw, y0, -hd + mz, mid + mw, y1, -hd + recess + 0.01, acc_mat, 0.88, 0.96);
        }
        // Left & Right (`±X`) vertical facade piers + center 3D window mullions along Z
        for bi in 0..n_bays_z {
            if bi > 0 {
                let cz = -hd + (bi as f64) * bay_w_z;
                let p0 = cz - pil_w * 0.5;
                let p1 = cz + pil_w * 0.5;
                self.add_box(hw - recess - 0.02, y0, p0, hw + fin_out, y1, p1, pier_mat, 0.86, 0.96);
                self.add_box(-hw - fin_out, y0, p0, -hw + recess + 0.02, y1, p1, pier_mat, 0.86, 0.96);
            }
            let mid = -hd + ((bi as f64) + 0.5) * bay_w_z;
            self.add_box(hw - recess - 0.01, y0, mid - mw, hw - mz, y1, mid + mw, acc_mat, 0.88, 0.96);
            self.add_box(-hw + mz, y0, mid - mw, -hw + recess + 0.01, y1, mid + mw, acc_mat, 0.88, 0.96);
        }

        // Horizontal floor spandrel bands, extruded sills/lintels & (mode 2) compact 3D apartment balconies!
        for s in 0..=n_stories {
            let fy = y0 + (s as f64) * sh;
            let band_h = if facade_mode == 1 { 0.78 } else if s == 0 || s == n_stories { 0.62 } else { 0.96 };
            let by0 = (fy - band_h * 0.5).max(y0);
            let by1 = (fy + band_h * 0.5).min(y1);
            let out = if s == n_stories { 0.20 } else if facade_mode == 1 { 0.04 } else { 0.06 };
            let mat = if s == n_stories { acc_mat } else if facade_mode == 1 { 6.0 } else { wall_mat };
            self.add_box(-hw - out, by0, hd - recess - 0.02, hw + out, by1, hd + out, mat, 0.82, 0.98);
            self.add_box(-hw - out, by0, -hd - out, hw + out, by1, -hd + recess + 0.02, mat, 0.82, 0.98);
            self.add_box(hw - recess - 0.02, by0, -hd - out, hw + out, by1, hd + out, mat, 0.82, 0.98);
            self.add_box(-hw - out, by0, -hd - out, -hw + recess + 0.02, by1, hd + out, mat, 0.82, 0.98);

            // Extruded stone window sill ledge on top of every floor spandrel (matches 1F/2F window sills!)
            if s < n_stories && facade_mode != 1 {
                let sill_out = 0.14;
                self.add_box(-hw - sill_out, by1 - 0.04, hd - 0.04, hw + sill_out, by1 + 0.09, hd + sill_out, trim_mat, 0.86, 0.98);
                self.add_box(-hw - sill_out, by1 - 0.04, -hd - sill_out, hw + sill_out, by1 + 0.09, -hd + 0.04, trim_mat, 0.86, 0.98);
                self.add_box(hw - 0.04, by1 - 0.04, -hd - sill_out, hw + sill_out, by1 + 0.09, hd + sill_out, trim_mat, 0.86, 0.98);
                self.add_box(-hw - sill_out, by1 - 0.04, -hd - sill_out, -hw + 0.04, by1 + 0.09, hd + sill_out, trim_mat, 0.86, 0.98);
            }

            // Mode 2 (Residential Apartment): Protruding 3D Balconies on front (+Z) facade matching Voxel arch 7!
            if facade_mode == 2 && s < n_stories {
                let bal_y = fy + 0.12;
                let bal_d = (hw * 0.14).clamp(0.85, 1.35);
                let rail_h = 0.92;
                let (bz0, bz1) = (hd, hd + bal_d);
                let (rz0, rz1) = (bz1 - 0.10, bz1);
                for bi in 0..n_bays_x {
                    if n_bays_x >= 4 && (bi == 1 || bi == n_bays_x - 2) {
                        continue;
                    }
                    let bx0 = -hw + (bi as f64) * bay_w_x + pil_w * 0.45;
                    let bx1 = -hw + ((bi + 1) as f64) * bay_w_x - pil_w * 0.45;
                    if bx1 - bx0 < 1.3 { continue; }
                    self.add_box(bx0, bal_y, bz0, bx1, bal_y + 0.18, bz1, 2.0, 0.82, 0.96);
                    self.add_box(bx0, bal_y + 0.18, rz0, bx1, bal_y + 0.18 + rail_h, rz1, trim_mat, 0.88, 0.98);
                    self.add_box(bx0, bal_y + 0.18, bz0, bx0 + 0.10, bal_y + 0.18 + rail_h, bz1, trim_mat, 0.88, 0.98);
                    self.add_box(bx1 - 0.10, bal_y + 0.18, bz0, bx1, bal_y + 0.18 + rail_h, bz1, trim_mat, 0.88, 0.98);
                }
            }
        }
    }
}

/// Compute exact grounded entrance drop (`entry_drop_m`, from interior `floor_y` down to actual
/// terrain elevation at the bottom of the entrance ramp) and ramp length (`ramp_len_m`) so EVERY
/// building entrance on sloped terrain connects 100% flush to the ground!
pub fn compute_entry_ramp(bldg_abs: DVec3, rot_y: f64, half_d: f64, floor_y: f64) -> (f64, f64) {
    let r_len = bldg_abs.len();
    if r_len < 1000.0 {
        // Unit test synthetic origin
        return (floor_y + 0.15, 2.2);
    }
    let up = bldg_abs.scale(1.0 / r_len);
    let anchor_h = r_len - R_EARTH;
    let ref_a = if up.y.abs() < 0.92 { DVec3::Y } else { DVec3::X };
    let east = ref_a.cross(up).normalize();
    let south = east.cross(up);
    let (sn, cs) = rot_y.sin_cos();
    let rz = east.scale(-sn).add(south.scale(cs));

    let porch_z = half_d + 1.15;
    let mut ramp_len = 2.4f64;
    let mut drop_m = floor_y + 0.15;
    // 2 quick iterations find the exact downhill ground intersection along `+local_z`!
    for _ in 0..2 {
        let probe_abs = bldg_abs.add(rz.scale(porch_z + ramp_len));
        let pd = probe_abs.normalize();
        let gh = terrain_height(pd.x, pd.y, pd.z, 5.45);
        drop_m = (anchor_h + floor_y - gh).clamp(0.25, 3.8);
        ramp_len = (drop_m * 2.85).clamp(2.2, 7.2);
    }
    (drop_m, ramp_len)
}

/// Build a complete Tier-0 High-Detail Enterable Hero Building mesh (exterior + multi-floor interior + glass!)
/// with **8 distinct architectural archetypes** (Glass Curtain Office, Stepped Stone Skyscraper, Commercial
/// Shophouse with Awning & Glowing Sign, Department Arcade, Detached Family Home with Porch & Fence,
/// Mid-Rise Apartment with 3D Balconies, Sawtooth Factory + Smokestack, Warehouse + Twin Silos) and
/// **100% unified ground-to-roof window alignment** (ZERO separation between lower & upper floors)!
#[allow(clippy::too_many_arguments)]
pub fn build_hero_building_mesh(
    bldg_abs: DVec3,
    width: f64,
    height: f64,
    rot_y: f64,
    seed: f32,
    packed_style_zone: f32,
    arch: u8,
) -> HeroBuildingMesh {
    let up = bldg_abs.normalize();
    let _style = ((packed_style_zone + 0.5) as i32).rem_euclid(8) as u8;
    let zone = (((packed_style_zone + 0.5) as i32) / 8).clamp(0, 3) as u8;
    let spec = EnterableSpec::from_dims(width, height, zone, arch);
    let mut b = MeshBuilder::new(up, rot_y, seed, packed_style_zone);

    let hw = spec.half_w;
    let hd = spec.half_d;
    let wt = spec.wall_t;
    let fy = spec.floor_y;
    let dw = spec.door_half_w;
    let dh = spec.door_h;
    let gf_h = spec.gf_h;

    let is_glass_office = arch == 1;
    let is_shop = arch == 3;
    let is_arcade = arch == 2 || arch == 4;
    let is_house = arch == 5 || arch == 8;
    let is_villa = arch == 6;
    let is_apartment = arch == 7;
    let is_factory = arch == 9;
    let is_warehouse = arch == 10;
    let is_silo_plant = arch == 11;

    let floor_mat = match zone {
        0 | 1 => 8.0, // Polished marble / terrazzo tiles
        2 => 9.0,     // Warm oak hardwood planks
        _ => 0.0,     // Industrial concrete bay floor
    };
    let ext_wall_mat = if is_glass_office { 6.0 } else { 1.0 };
    let int_wall_mat = if zone == 3 { 1.0 } else { 7.0 };
    let trim_mat = if is_glass_office { 6.0 } else { 2.0 };

    // Shared unified bay counts along X and Z from Ground Floor all the way to the Roof -> ZERO misalignment!
    let n_bays_x = ((hw * 2.0 / 3.9).round() as usize).clamp(3, 7);
    let n_bays_z = ((hd * 2.0 / 3.9).round() as usize).clamp(2, 6);

    // =========================================================================
    // 1. FOUNDATION PLINTH (-6.8m skirt), INTERIOR GROUND FLOOR & GROUNDED ENTRANCE RAMP
    // =========================================================================
    b.add_box_faces(
        -hw - 0.14, -6.8, -hd - 0.14,
        hw + 0.14, fy, hd + 0.14,
        [0.0, 0.0, floor_mat, -1.0, 0.0, 0.0],
        0.74, 0.98,
    );
    let porch_mat = if is_house { 9.0 } else { 0.0 };
    let (entry_drop, ramp_len) = compute_entry_ramp(bldg_abs, rot_y, hd, fy);
    let porch_z = hd + 1.15;
    // Top entrance landing flush with interior floor
    b.add_box(-dw - 0.95, -6.5, hd, dw + 0.95, fy, porch_z, porch_mat, 0.82, 0.98);
    // Smooth stepped stone ramp descending ALL THE WAY down to meet sloped ground flush (`fy - entry_drop - 0.16`)!
    let n_treads = ((entry_drop / 0.20).ceil() as usize).clamp(3, 14);
    let dz_step = ramp_len / (n_treads as f64);
    let y_bottom = fy - entry_drop - 0.16;
    for si in 0..n_treads {
        let t1 = ((si + 1) as f64) / (n_treads as f64);
        let z0 = porch_z + (si as f64) * dz_step;
        let z1 = z0 + dz_step + 0.04;
        let ty = fy + (y_bottom - fy) * t1;
        let half_step_w = dw + 0.95 + t1 * 0.35;
        b.add_box(-half_step_w, (y_bottom - 2.2).min(-4.4), z0, half_step_w, ty, z1, 0.0, 0.82, 0.96);
    }
    // Flanking low architectural cheek walls along the sloped ramp
    if entry_drop > 0.65 {
        for &sx in &[-1.0, 1.0] {
            let cx = sx * (dw + 1.08);
            b.add_box(
                cx - 0.18, y_bottom - 1.2, porch_z,
                cx + 0.18, fy + 0.55, porch_z + ramp_len * 0.45,
                trim_mat, 0.84, 0.96,
            );
            b.add_box(
                cx - 0.18, y_bottom - 1.2, porch_z + ramp_len * 0.45,
                cx + 0.18, (fy - entry_drop * 0.45) + 0.48, porch_z + ramp_len * 0.92,
                trim_mat, 0.84, 0.96,
            );
        }
    }

    // Detached Family House: Cozy perimeter low wooden/stone front garden fence & corner posts!
    if is_house {
        let fz = hd + 1.45;
        for &sx in &[-1.0, 1.0] {
            let (fx0, fx1) = if sx < 0.0 { (-hw - 0.8, -dw - 1.25) } else { (dw + 1.25, hw + 0.8) };
            if fx1 - fx0 > 0.8 {
                b.add_box(fx0, -2.4, fz - 0.08, fx1, fy + 0.72, fz + 0.08, 9.0, 0.84, 0.98);
                b.add_box(fx0 - 0.06, -2.4, fz - 0.14, fx0 + 0.14, fy + 0.92, fz + 0.14, 2.0, 0.86, 0.98);
                b.add_box(fx1 - 0.14, -2.4, fz - 0.14, fx1 + 0.06, fy + 0.92, fz + 0.14, 2.0, 0.86, 0.98);
            }
        }
    }

    // =========================================================================
    // 2. GROUND FLOOR: ARCHETYPE-TAILORED ENTRANCE PORTAL + UNIFIED 3D WINDOWS
    // =========================================================================
    let gf_top = fy + gf_h;
    let front_side_w = hw - dw;
    let front_wins = if front_side_w >= 4.0 { 2 } else if front_side_w >= 1.9 { 1 } else { 0 };
    let gf_sill = if is_shop || is_arcade || is_glass_office { 0.45 } else if zone == 3 { 1.85 } else { 0.92 };

    // Continuous corner pilasters starting right at the ground floor plinth (matches upper stories 1:1!)
    let cw = if is_glass_office { 0.42 } else { 0.62 };
    for &(sx, sz) in &[(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
        let x0 = if sx < 0.0 { -hw - 0.04 } else { hw - cw };
        let x1 = if sx < 0.0 { -hw + cw } else { hw + 0.04 };
        let z0 = if sz < 0.0 { -hd - 0.04 } else { hd - cw };
        let z1 = if sz < 0.0 { -hd + cw } else { hd + 0.04 };
        b.add_box(x0, fy, z0, x1, spec.interior_top, z1, trim_mat, 0.84, 0.98);
    }

    // Front wall (`+Z`): Left & Right bays flanking the OPEN doorway
    b.add_windowed_wall_z(-hw, -dw, fy, gf_top, hd - wt, hd, front_wins, gf_sill, 0.60, ext_wall_mat, int_wall_mat, trim_mat);
    b.add_windowed_wall_z(dw, hw, fy, gf_top, hd - wt, hd, front_wins, gf_sill, 0.60, ext_wall_mat, int_wall_mat, trim_mat);
    let trans_y0 = fy + dh;
    if gf_top > trans_y0 + 0.25 {
        b.add_box_faces(-dw, trans_y0, hd - wt, dw, trans_y0 + 0.14, hd + 0.08, [trim_mat; 6], 0.88, 0.96);
        b.add_box_faces(-dw, gf_top - 0.28, hd - wt, dw, gf_top, hd, [trim_mat, trim_mat, trim_mat, 7.0, ext_wall_mat, int_wall_mat], 0.88, 0.98);
        b.add_glass_z(-dw + 0.04, trans_y0 + 0.14, dw - 0.04, gf_top - 0.28, hd - wt * 0.5);
    }
    b.add_box(-dw - 0.14, fy, hd - wt - 0.04, -dw + 0.04, trans_y0 + 0.14, hd + 0.12, trim_mat, 0.84, 0.96);
    b.add_box(dw - 0.04, fy, hd - wt - 0.04, dw + 0.14, trans_y0 + 0.14, hd + 0.12, trim_mat, 0.84, 0.96);

    // Archetype-specific Entrance Portico, Striped Shop Awning, Glowing Signboard, or Industrial Loading Canopy!
    let canopy_y = (trans_y0 + 0.16).min(gf_top - 0.20);
    if is_shop || is_arcade {
        // Full-width colorful striped storefront awning (`matId = 5`) + glowing shop fascia signboard (`matId = 10`)!
        let awn_w = hw + 0.30;
        b.add_box(-awn_w, canopy_y - 0.10, hd, awn_w, canopy_y + 0.30, hd + 1.85, 5.0, 0.86, 0.98);
        // Illuminated commercial storefront fascia signboard above awning!
        let sign_w = (hw * 0.72).clamp(3.2, 8.5);
        b.add_box(-sign_w, canopy_y + 0.38, hd, sign_w, (canopy_y + 1.25).min(gf_top + 0.35), hd + 0.26, 2.0, 0.88, 0.98);
        b.add_box(-sign_w + 0.16, canopy_y + 0.48, hd + 0.22, sign_w - 0.16, (canopy_y + 1.15).min(gf_top + 0.28), hd + 0.32, 10.0, 1.0, 1.0);
        // Protruding vertical illuminated Neon/Shop Signboard (`袖看板`) mounted on iron brackets!
        if spec.body_top > fy + 5.0 {
            let s_top = (spec.body_top - 0.6).min(fy + 10.5);
            let s_bot = (fy + 3.6).min(s_top - 1.4);
            if s_top > s_bot + 1.0 {
                let sx = if seed > 0.5 { hw - 0.45 } else { -hw + 0.45 };
                b.add_box(sx - 0.12, s_bot, hd + 0.02, sx + 0.12, s_top, hd + 0.68, 6.0, 0.84, 0.96);
                b.add_box(sx - 0.16, s_bot + 0.14, hd + 0.12, sx + 0.16, s_top - 0.14, hd + 0.62, 10.0, 1.0, 1.0);
            }
        }
        // Arcade columns on Department Store / Market Hall
        if is_arcade {
            for &cx in &[-hw + 0.8, -dw - 0.5, dw + 0.5, hw - 0.8] {
                b.add_box(cx - 0.22, fy, hd + 1.35, cx + 0.22, canopy_y - 0.10, hd + 1.78, 2.0, 0.84, 0.96);
            }
        }
    } else if zone == 3 {
        // Industrial freight bay overhead roller-door shutter box + steel loading canopy
        b.add_box(-dw - 0.4, trans_y0, hd - 0.05, dw + 0.4, trans_y0 + 0.48, hd + 0.45, 6.0, 0.84, 0.96);
        b.add_box(-dw - 1.2, canopy_y + 0.10, hd, dw + 1.2, canopy_y + 0.34, hd + 2.45, 5.0, 0.84, 0.98);
    } else {
        // Office / Residential Grand Portico Canopy + Twin Columns + Warm Soffit Light
        let canopy_d = if is_house { 1.95 } else { 2.40 };
        let canopy_mat = if is_house { 4.0 } else if is_glass_office { 6.0 } else { 2.0 };
        b.add_box(-dw - 0.90, canopy_y, hd, dw + 0.90, canopy_y + 0.34, hd + canopy_d, canopy_mat, 0.84, 0.98);
        b.add_box(-dw * 0.45, canopy_y - 0.05, hd + 0.55, dw * 0.45, canopy_y, hd + canopy_d - 0.55, 10.0, 1.0, 1.0);
        let col_z = hd + canopy_d - 0.42;
        for &sx in &[-1.0, 1.0] {
            let cx = sx * (dw + 0.54);
            let col_m = if is_house { 9.0 } else { trim_mat };
            b.add_box(cx - 0.18, fy, col_z - 0.18, cx + 0.18, canopy_y, col_z + 0.18, col_m, 0.82, 0.96);
            b.add_box(cx - 0.26, fy, col_z - 0.26, cx + 0.26, fy + 0.22, col_z + 0.26, 0.0, 0.80, 0.94);
        }
    }

    // Back (`-Z`), Left (`-X`), and Right (`+X`) ground-floor walls using the EXACT SAME `n_bays_x`/`n_bays_z` as upper stories!
    b.add_windowed_wall_z(-hw, hw, fy, gf_top, -hd + wt, -hd, n_bays_x, gf_sill, 0.60, ext_wall_mat, int_wall_mat, trim_mat);
    b.add_windowed_wall_x(-hd + wt, hd - wt, fy, gf_top, -hw + wt, -hw, n_bays_z, gf_sill, 0.60, ext_wall_mat, int_wall_mat, trim_mat);
    b.add_windowed_wall_x(-hd + wt, hd - wt, fy, gf_top, hw - wt, hw, n_bays_z, gf_sill, 0.60, ext_wall_mat, int_wall_mat, trim_mat);

    // Subtle flush belt band between 1F and 2F (matches upper floor spandrel style seamlessly!)
    let b_out = if is_glass_office { 0.05 } else { 0.12 };
    b.add_box(-hw - b_out, gf_top - 0.14, hd - 0.04, hw + b_out, gf_top + 0.14, hd + b_out, trim_mat, 0.84, 0.98);
    b.add_box(-hw - b_out, gf_top - 0.14, -hd - b_out, hw + b_out, gf_top + 0.14, -hd + 0.04, trim_mat, 0.84, 0.98);
    b.add_box(hw - 0.04, gf_top - 0.14, -hd - b_out, hw + b_out, gf_top + 0.14, hd + b_out, trim_mat, 0.84, 0.98);
    b.add_box(-hw - b_out, gf_top - 0.14, -hd - b_out, -hw + 0.04, gf_top + 0.14, hd + b_out, trim_mat, 0.84, 0.98);

    // =========================================================================
    // 3. 2ND FLOOR OPEN-ATRIUM MEZZANINE, WALKABLE STAIRCASE & SEALED CEILING
    // =========================================================================
    if spec.has_mezzanine && spec.interior_top > gf_top + 2.4 {
        let mz_y = spec.mezz_y;
        let mz_top = mz_y + 0.28;
        let mz_z = spec.mezz_z_max;

        // 2nd-floor exterior walls using the EXACT SAME `n_bays_x`/`n_bays_z` as 1F and 3F+ -> 100% aligned facade grid!
        b.add_windowed_wall_z(-hw, hw, gf_top, spec.interior_top, hd - wt, hd, n_bays_x, 0.90, 0.55, ext_wall_mat, int_wall_mat, trim_mat);
        b.add_windowed_wall_z(-hw, hw, gf_top, spec.interior_top, -hd + wt, -hd, n_bays_x, 0.90, 0.55, ext_wall_mat, int_wall_mat, trim_mat);
        b.add_windowed_wall_x(-hd + wt, hd - wt, gf_top, spec.interior_top, -hw + wt, -hw, n_bays_z, 0.90, 0.55, ext_wall_mat, int_wall_mat, trim_mat);
        b.add_windowed_wall_x(-hd + wt, hd - wt, gf_top, spec.interior_top, hw - wt, hw, n_bays_z, 0.90, 0.55, ext_wall_mat, int_wall_mat, trim_mat);

        // Mezzanine gallery floor slab spanning rear half `z in [-hd+wt .. mz_z]` (cut around staircase opening!)
        b.add_box_faces(
            -hw + wt, mz_y, -hd + wt,
            spec.stair_x0, mz_top, mz_z,
            [9.0, -1.0, floor_mat, 7.0, 9.0, -1.0],
            0.84, 0.98,
        );
        if spec.stair_z1 > -hd + wt + 0.3 {
            b.add_box_faces(
                spec.stair_x0, mz_y, -hd + wt,
                hw - wt, mz_top, spec.stair_z1,
                [-1.0, -1.0, floor_mat, 7.0, 9.0, -1.0],
                0.84, 0.98,
            );
        }

        // Sleek Balcony Railings overlooking the front double-height lobby atrium
        let rail_h = 1.02;
        b.add_box(-hw + wt, mz_top + rail_h - 0.08, mz_z - 0.10, spec.stair_x0, mz_top + rail_h, mz_z + 0.02, 9.0, 0.94, 1.0);
        b.add_glass_z(-hw + wt + 0.06, mz_top + 0.04, spec.stair_x0 - 0.06, mz_top + rail_h - 0.08, mz_z - 0.04);
        let n_posts = (((spec.stair_x0 - (-hw + wt)) / 2.2).ceil() as usize).max(2);
        for pi in 0..=n_posts {
            let px = (-hw + wt) + ((spec.stair_x0 - (-hw + wt)) * (pi as f64) / (n_posts as f64));
            b.add_box(px - 0.05, mz_top, mz_z - 0.09, px + 0.05, mz_top + rail_h, mz_z + 0.01, 2.0, 0.90, 0.98);
        }

        // Walkable 12-Step Architectural Oak Staircase
        let n_steps = 12usize;
        let dz = (spec.stair_z1 - spec.stair_z0) / (n_steps as f64);
        let dy = (mz_top - fy) / (n_steps as f64);
        for si in 0..n_steps {
            let sy1 = fy + ((si + 1) as f64) * dy;
            let sy0 = (sy1 - dy - 0.14).max(fy);
            let sz_a = spec.stair_z0 + (si as f64) * dz;
            let sz_b = sz_a + dz;
            let (za, zb) = if sz_a < sz_b { (sz_a, sz_b) } else { (sz_b, sz_a) };
            b.add_box(spec.stair_x0, sy0, za - 0.04, spec.stair_x1, sy1, zb + 0.04, 9.0, 0.84, 0.98);
        }
        for si in [0usize, 4, 8, 12] {
            let t = (si as f64) / 12.0;
            let py = fy + t * (mz_top - fy);
            let pz = spec.stair_z0 + t * (spec.stair_z1 - spec.stair_z0);
            b.add_box(spec.stair_x0 - 0.05, py, pz - 0.05, spec.stair_x0 + 0.05, py + 0.98, pz + 0.05, 2.0, 0.90, 0.98);
        }

        // Support Columns beneath the Mezzanine Balcony Edge
        let col_x_span = spec.stair_x0 - (-hw + wt);
        if col_x_span > 5.0 {
            let cx = -hw + wt + col_x_span * 0.45;
            b.add_box(cx - 0.24, fy, mz_z - 0.48, cx + 0.24, mz_y, mz_z, 2.0, 0.80, 0.94);
            b.add_box(cx - 0.34, fy, mz_z - 0.58, cx + 0.34, fy + 0.28, mz_z + 0.08, 0.0, 0.78, 0.92);
        }
        b.add_box(spec.stair_x0 - 0.22, fy, mz_z - 0.44, spec.stair_x0 + 0.22, mz_y, mz_z, 2.0, 0.80, 0.94);

        let under_z = 0.5 * (-hd + wt + mz_z);
        b.add_box(-hw * 0.48, mz_y - 0.06, under_z - 0.55, -hw * 0.12, mz_y, under_z + 0.55, 10.0, 1.0, 1.0);
        b.add_box(hw * 0.05, mz_y - 0.06, under_z - 0.55, (spec.stair_x0 - 0.8).max(hw * 0.15), mz_y, under_z + 0.55, 10.0, 1.0, 1.0);
    }

    // FULL-WIDTH Sealed Interior Ceiling Slab (`-hw..hw, -hd..hd` -> ZERO horizontal gap between 2F & 3F!)
    b.add_box_faces(
        -hw - 0.02, spec.interior_top, -hd - 0.02,
        hw + 0.02, spec.interior_top + 0.26, hd + 0.02,
        [ext_wall_mat, ext_wall_mat, 4.0, 7.0, ext_wall_mat, ext_wall_mat],
        0.90, 0.98,
    );
    let light_half_x = (hw * 0.26).clamp(0.75, 2.1);
    for &lz in &[hd * 0.42, -hd * 0.38] {
        b.add_box(-light_half_x, spec.interior_top - 0.07, lz - 0.65, light_half_x, spec.interior_top, lz + 0.65, 10.0, 1.0, 1.0);
    }

    // =========================================================================
    // 4. ZONE-THEMED 3D INTERIOR FURNITURE & ARCHITECTURE DETAILS!
    // =========================================================================
    match zone {
        0 => {
            // CBD Grand Lobby: Marble & Oak Reception Desk + Lounge Benches + Coffee Table!
            let desk_w = (hw * 0.42).clamp(2.2, 4.2);
            let desk_z = (-hd * 0.32).max(-hd + wt + 2.2);
            b.add_box(-desk_w * 0.5, fy, desk_z - 0.45, desk_w * 0.5, fy + 1.08, desk_z + 0.45, 9.0, 0.82, 0.98);
            b.add_box(-desk_w * 0.54, fy + 1.08, desk_z - 0.52, desk_w * 0.54, fy + 1.18, desk_z + 0.52, 8.0, 0.92, 1.0);
            // Warm backlit accent logo panel behind reception!
            b.add_box(-desk_w * 0.38, fy + 1.5, -hd + wt, desk_w * 0.38, fy + 3.1, -hd + wt + 0.14, 10.0, 1.0, 1.0);
            // Left-side lounge sofa & low coffee table
            let lx = -hw + wt + 1.35;
            if lx < -dw - 0.2 {
                b.add_box(lx - 0.45, fy, -0.8, lx + 0.45, fy + 0.46, 1.8, 11.0, 0.82, 0.96);
                b.add_box(lx - 0.45, fy + 0.46, -0.8, lx - 0.22, fy + 0.92, 1.8, 11.0, 0.86, 0.96);
                b.add_box(lx + 0.85, fy, -0.3, lx + 1.75, fy + 0.42, 1.3, 9.0, 0.84, 0.98);
            }
        }
        1 => {
            // Commercial Shop / Cafe: Long Oak Checkout Counter + Display Shelving + Cafe Tables!
            let cx = -hw + wt + 1.4;
            b.add_box(cx - 0.5, fy, -hd + wt + 1.2, cx + 0.5, fy + 1.02, 0.8, 9.0, 0.82, 0.98);
            b.add_box(-hw + wt, fy, -hd + wt + 1.2, -hw + wt + 0.5, fy + 2.4, 0.8, 11.0, 0.80, 0.96);
            // Center display island
            b.add_box(-1.3, fy, -2.4, 1.3, fy + 0.92, -0.8, 11.0, 0.84, 0.98);
            b.add_box(-1.1, fy + 0.92, -2.2, 1.1, fy + 1.28, -1.0, 5.0, 0.90, 1.0);
        }
        2 => {
            // Residential Home: Cozy Living Room Sofa, Oak Dining Table & Kitchen Counter!
            let kx0 = -hw + wt + 0.3;
            let kx1 = (kx0 + 3.4).min(spec.stair_x0 - 0.8);
            let kz = -hd + wt + 0.45;
            b.add_box(kx0, fy, kz - 0.4, kx1, fy + 0.92, kz + 0.45, 9.0, 0.82, 0.98);
            b.add_box(kx0, fy + 0.92, kz - 0.42, kx1, fy + 1.00, kz + 0.50, 8.0, 0.90, 1.0);
            // Cozy living sofa & coffee table on left
            let sx = -hw + wt + 0.95;
            b.add_box(sx - 0.42, fy, -0.4, sx + 0.42, fy + 0.45, 1.9, 11.0, 0.84, 0.96);
            b.add_box(sx - 0.42, fy + 0.45, -0.4, sx - 0.20, fy + 0.88, 1.9, 11.0, 0.86, 0.96);
            b.add_box(sx + 0.85, fy, 0.0, sx + 1.75, fy + 0.44, 1.4, 9.0, 0.84, 0.98);
        }
        _ => {
            // Industrial Hall / Garage: Steel Roof Trusses + Stacked Cargo Crates along side wall!
            let lx = -hw + wt + 1.2;
            b.add_box(lx - 0.8, fy, -2.6, lx + 0.8, fy + 1.5, -1.0, 9.0, 0.80, 0.96);
            b.add_box(lx - 0.7, fy + 1.5, -2.4, lx + 0.7, fy + 2.7, -1.1, 11.0, 0.86, 0.98);
            b.add_box(lx - 0.8, fy, 0.4, lx + 0.8, fy + 1.3, 2.0, 11.0, 0.80, 0.96);
            // Overhead steel truss beams
            for &tz in &[-hd * 0.45, 0.0, hd * 0.45] {
                b.add_box(-hw + wt, spec.interior_top - 0.45, tz - 0.16, hw - wt, spec.interior_top, tz + 0.16, 6.0, 0.86, 0.96);
            }
        }
    }

    // =========================================================================
    // 5. 1:1 ENVELOPE-MATCHED UPPER STORIES & 12-ARCHETYPE ROOF CROWNS (0..height)
    //    Matches `voxel_city.rs` silhouette, setback levels & total height 1:1 -> ZERO LOD size pop!
    // =========================================================================
    let upper_start = spec.interior_top + 0.26;
    let body_top = spec.body_top.max(upper_start);
    let mut roof_hw = hw;
    let mut roof_hd = hd;
    let pitched_roof = is_house || is_shop;
    let has_spire = arch == 0 && height > 30.0;
    let mut roof_y = upper_start;

    let facade_mode: u8 = if is_glass_office {
        1 // Modern Glass Curtain Wall with sleek vertical aluminum fins
    } else if is_apartment {
        2 // Residential Apartment Block with protruding 3D balconies on front (+Z)
    } else {
        0 // Classic Masonry / Brick / Stone with 3D sills, lintels & mullions
    };

    if body_top > upper_start + 1.8 {
        if arch == 0 && height > 28.0 {
            // Arch 0: Matches Voxel 3-tier Stepped Skyscraper (lobby 1.00 -> lower 0.833 -> mid 0.667 -> crown -> spire)!
            let lower_top = (height * 0.50).max(upper_start + 2.0).min(body_top - 2.0);
            let s1_hw = hw * 0.833;
            let s1_hd = hd * 0.833;
            let s1_bx = ((s1_hw * 2.0 / 3.9).round() as usize).clamp(2, n_bays_x);
            let s1_bz = ((s1_hd * 2.0 / 3.9).round() as usize).clamp(2, n_bays_z);
            b.add_box(-hw - 0.10, upper_start, -hd - 0.10, hw + 0.10, upper_start + 0.28, hd + 0.10, 4.0, 0.86, 0.98);
            b.add_upper_facade_block(s1_hw, s1_hd, upper_start + 0.28, lower_top, 3.6, s1_bx, s1_bz, ext_wall_mat, trim_mat, trim_mat, 0);

            let s2_hw = hw * 0.667;
            let s2_hd = hd * 0.667;
            let s2_bx = ((s2_hw * 2.0 / 3.9).round() as usize).clamp(2, s1_bx);
            let s2_bz = ((s2_hd * 2.0 / 3.9).round() as usize).clamp(2, s1_bz);
            b.add_box(-s1_hw - 0.10, lower_top, -s1_hd - 0.10, s1_hw + 0.10, lower_top + 0.28, s1_hd + 0.10, 4.0, 0.86, 0.98);
            b.add_upper_facade_block(s2_hw, s2_hd, lower_top + 0.28, body_top, 3.6, s2_bx, s2_bz, ext_wall_mat, trim_mat, 5.0, 0);
            roof_hw = s2_hw;
            roof_hd = s2_hd;
            roof_y = body_top;
        } else if arch == 1 && height > 22.0 {
            // Arch 1: Matches Voxel Podium (`0..19%`) + Centered Glass Curtain-Wall Shaft (`0.667×0.667`, `19%..90.5%`)!
            let pod_top = (height * 0.19).max(upper_start).min(body_top - 3.0);
            if pod_top > upper_start + 1.2 {
                b.add_upper_facade_block(hw, hd, upper_start, pod_top, 3.6, n_bays_x, n_bays_z, 1.0, trim_mat, trim_mat, 0);
            }
            let s_hw = hw * 0.667;
            let s_hd = hd * 0.667;
            let s_bx = ((s_hw * 2.0 / 3.9).round() as usize).clamp(2, n_bays_x);
            let s_bz = ((s_hd * 2.0 / 3.9).round() as usize).clamp(2, n_bays_z);
            b.add_box(-hw - 0.10, pod_top, -hd - 0.10, hw + 0.10, pod_top + 0.30, hd + 0.10, 4.0, 0.86, 0.98);
            b.add_upper_facade_block(s_hw, s_hd, pod_top + 0.30, body_top, 3.6, s_bx, s_bz, ext_wall_mat, trim_mat, 5.0, 1);
            roof_hw = s_hw;
            roof_hd = s_hd;
            roof_y = body_top;
        } else {
            b.add_upper_facade_block(
                hw, hd, upper_start, body_top, 3.5, n_bays_x, n_bays_z,
                ext_wall_mat, trim_mat, if is_apartment { 5.0 } else { trim_mat }, facade_mode,
            );
            roof_y = body_top;
        }
    } else if body_top > upper_start + 0.01 {
        // Seal any short attic/frieze band (`0.01..1.8m`) between interior ceiling and roof eave -> ZERO floating roofs!
        b.add_box_faces(
            -hw, upper_start, -hd,
            hw, body_top, hd,
            [ext_wall_mat, ext_wall_mat, 4.0, -1.0, ext_wall_mat, ext_wall_mat],
            0.86, 0.98,
        );
        // Matching continuous corner pilasters & subtle eave cornice across the frieze band!
        for &(sx, sz) in &[(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
            let x0 = if sx < 0.0 { -hw - 0.04 } else { hw - cw };
            let x1 = if sx < 0.0 { -hw + cw } else { hw + 0.04 };
            let z0 = if sz < 0.0 { -hd - 0.04 } else { hd - cw };
            let z1 = if sz < 0.0 { -hd + cw } else { hd + 0.04 };
            b.add_box(x0, upper_start, z0, x1, body_top, z1, trim_mat, 0.85, 0.98);
        }
        roof_y = body_top;
    }

    // High-Detail Exterior Architectural Micro-Elements (drainpipes, bolted AC compressors & side signage!)
    if !is_glass_office && body_top > fy + 3.2 {
        // Vertical metallic rainwater downspouts at rear corners (`±hw`)
        for &sx in &[-1.0f64, 1.0f64] {
            let px = sx * (hw + 0.05);
            b.add_box(px - 0.08, fy, -hd + 0.45, px + 0.08, body_top - 0.15, -hd + 0.62, 6.0, 0.84, 0.96);
        }
        // Bolted exterior AC compressor units (`室外機`) mounted strictly on the solid rear corner pier
        // and solid inter-floor spandrel bands — NEVER overlapping glass window panes!
        let ac_floors = (((body_top - fy) / 3.6).floor() as usize).clamp(1, 5);
        for fi in 0..ac_floors {
            let ay = if fi == 0 {
                fy + 0.10 // sits low on the solid ground-floor sill spandrel (strictly below `gf_sill = 0.92`!)
            } else {
                gf_top - 0.48 + ((fi - 1) as f64) * 3.50 // sits on solid floor-slab spandrel band!
            };
            if ay + 0.62 > body_top - 0.35 {
                break;
            }
            let side = if (fi + if seed > 0.5 { 1 } else { 0 }) % 2 == 0 { 1.0 } else { -1.0 };
            // Anchor cleanly against the solid rear corner pilaster (`-hd + 0.65` or `hd - 0.65`), clear of all window openings!
            let az = if fi % 2 == 0 { -hd + 0.56 } else { -hd + 1.25_f64.min(hd * 0.22) };
            let x0 = if side > 0.0 { hw - 0.02 } else { -hw - 0.34 };
            let x1 = if side > 0.0 { hw + 0.34 } else { -hw + 0.02 };
            b.add_box(x0, ay, az - 0.36, x1, ay + 0.56, az + 0.36, 6.0, 0.84, 0.96);
        }
    }

    // Archetype-specific Rooftop Crown strictly bounded inside `roof_y .. height` (matches Voxel top 1:1!)
    let rem_h = (height - roof_y).max(0.4);
    if pitched_roof {
        let tiers = 4usize;
        let roof_h = rem_h;
        let th = roof_h / (tiers as f64);
        let eave_over = (width * 0.5 - roof_hw).clamp(0.45, 1.25);
        for ti in 0..tiers {
            let f0 = (ti as f64) / (tiers as f64);
            let rw = ((roof_hw + eave_over) * (1.0 - f0 * 0.72)).max(1.2);
            let rd = ((roof_hd + eave_over) * (1.0 - f0 * 0.72)).max(1.2);
            let ry0 = roof_y + (ti as f64) * th;
            b.add_box(-rw, ry0, -rd, rw, (ry0 + th + 0.03).min(height), rd, 4.0, 0.84, 0.98);
        }
        // Cozy brick chimney strictly capped at `height`
        let ch_x = roof_hw * 0.35;
        let ch_z = -roof_hd * 0.25;
        b.add_box(ch_x - 0.42, roof_y + roof_h * 0.35, ch_z - 0.42, ch_x + 0.42, height, ch_z + 0.42, 2.0, 0.84, 0.98);
    } else if is_factory {
        // Iconic 3-Bay Sawtooth Skylight Factory Roof (`roof_y .. 73% height`) + Smokestack strictly to `height`!
        let bay_x = (roof_hw * 2.0) / 3.0;
        let saw_h = (rem_h * 0.50).clamp(1.6, 3.6);
        for bi in 0..3usize {
            let bx0 = -roof_hw + (bi as f64) * bay_x;
            b.add_box(bx0, roof_y, -roof_hd, bx0 + bay_x * 0.95, roof_y + saw_h * 0.36, roof_hd, 4.0, 0.84, 0.96);
            b.add_box(bx0, roof_y + saw_h * 0.36, -roof_hd, bx0 + bay_x * 0.65, roof_y + saw_h * 0.72, roof_hd, 4.0, 0.86, 0.98);
            b.add_box(bx0, roof_y + saw_h * 0.72, -roof_hd, bx0 + bay_x * 0.35, roof_y + saw_h, roof_hd, 4.0, 0.88, 0.98);
            b.add_box(bx0 - 0.04, roof_y + 0.1, -roof_hd + 0.5, bx0 + 0.16, roof_y + saw_h - 0.1, roof_hd - 0.5, 3.0, 0.92, 1.0);
        }
        // Tall corner steel smokestack strictly bounded to `height` (matches Voxel arch 9!)
        let sx = roof_hw - 1.6;
        let sz = -roof_hd + 1.6;
        let stk_top = height.max(roof_y + saw_h + 1.5);
        let band_y = (stk_top - 1.4).max(roof_y + 0.8);
        b.add_box(sx - 0.90, roof_y, sz - 0.90, sx + 0.90, band_y, sz + 0.90, 6.0, 0.82, 0.98);
        b.add_box(sx - 0.95, band_y, sz - 0.95, sx + 0.95, stk_top, sz + 0.95, 5.0, 0.88, 1.0);
    } else if is_warehouse {
        // Low gently gabled industrial metal roof + twin exhaust vents strictly bounded to `height`!
        let r1 = roof_y + rem_h * 0.52;
        b.add_box(-roof_hw - 0.15, roof_y, -roof_hd - 0.15, roof_hw + 0.15, r1, roof_hd + 0.15, 4.0, 0.84, 0.96);
        b.add_box(-roof_hw * 0.88, r1, -roof_hd * 0.62, roof_hw * 0.88, height, roof_hd * 0.62, 4.0, 0.86, 0.98);
        for &vx in &[-roof_hw * 0.32, roof_hw * 0.32] {
            b.add_box(vx - 0.7, r1, -0.7, vx + 0.7, height, 0.7, 6.0, 0.86, 0.98);
        }
    } else if is_villa {
        // Courtyard Villa: flat parapet + rear-corner stepped upper terrace room strictly bounded to `height`!
        let ph = (rem_h * 0.25).clamp(0.40, 0.75);
        b.add_box(-roof_hw - 0.10, roof_y, -roof_hd - 0.10, roof_hw + 0.10, roof_y + ph, roof_hd + 0.10, 4.0, 0.86, 0.98);
        if rem_h > 1.2 {
            b.add_box(0.0, roof_y + ph, -roof_hd + 0.3, roof_hw - 0.3, height - 0.25, 0.0, 1.0, 0.86, 0.98);
            b.add_box(-0.2, height - 0.25, -roof_hd + 0.1, roof_hw - 0.1, height, 0.2, 4.0, 0.88, 0.98);
        }
    } else {
        let pw = 0.55;
        let ph = (rem_h * 0.42).clamp(0.45, 0.95);
        b.add_box(-roof_hw - 0.10, roof_y, roof_hd - pw, roof_hw + 0.10, roof_y + ph, roof_hd + 0.10, trim_mat, 0.86, 0.98);
        b.add_box(-roof_hw - 0.10, roof_y, -roof_hd - 0.10, roof_hw + 0.10, roof_y + ph, -roof_hd + pw, trim_mat, 0.86, 0.98);
        b.add_box(roof_hw - pw, roof_y, -roof_hd, roof_hw + 0.10, roof_y + ph, roof_hd, trim_mat, 0.86, 0.98);
        b.add_box(-roof_hw - 0.10, roof_y, -roof_hd, -roof_hw + pw, roof_y + ph, roof_hd, trim_mat, 0.86, 0.98);
        if is_silo_plant {
            // Twin metallic storage silos strictly bounded inside `roof_y .. height`!
            let s_top = (roof_y + rem_h * 0.88).max(roof_y + 1.4);
            for &sx in &[-roof_hw * 0.42, roof_hw * 0.42] {
                let sz = -roof_hd * 0.30;
                let sr = (roof_hw * 0.22).clamp(1.6, 2.6);
                b.add_box(sx - sr, roof_y, sz - sr, sx + sr, s_top, sz + sr, 6.0, 0.82, 0.98);
                b.add_box(sx - sr - 0.12, s_top, sz - sr - 0.12, sx + sr + 0.12, height, sz + sr + 0.12, 4.0, 0.86, 0.98);
            }
            b.add_box(-roof_hw * 0.42, s_top - 1.0, -roof_hd * 0.30 - 0.50, roof_hw * 0.42, s_top - 0.3, -roof_hd * 0.30 + 0.50, 5.0, 0.88, 0.98);
        } else if is_arcade {
            // Glazed rooftop clerestory / skylight monitor strictly bounded to `height`!
            let sk_w = roof_hw * 0.58;
            let sk_d = roof_hd * 0.55;
            let sk_top = (roof_y + rem_h * 0.82).max(roof_y + 0.8);
            b.add_box(-sk_w, roof_y, -sk_d, sk_w, sk_top, sk_d, 3.0, 0.90, 1.0);
            b.add_box(-sk_w - 0.2, sk_top, -sk_d - 0.2, sk_w + 0.2, height, sk_d + 0.2, 4.0, 0.88, 0.98);
        } else {
            let ph_w = roof_hw * 0.36;
            let ph_d = roof_hd * 0.36;
            let ph_h = if has_spire { rem_h * 0.55 } else { rem_h };
            // Rooftop mechanical penthouse + elevated cylindrical-style water tank & twin AC chillers!
            if rem_h > 1.0 && roof_hw > 4.2 {
                let wt_x = -roof_hw * 0.52;
                let wt_z = -roof_hd * 0.42;
                let wt_top = (roof_y + rem_h * 0.72).min(height - 0.1);
                b.add_box(wt_x - 0.85, roof_y + 0.65, wt_z - 0.85, wt_x + 0.85, wt_top, wt_z + 0.85, 6.0, 0.84, 0.98);
                b.add_box(wt_x - 0.72, roof_y, wt_z - 0.72, wt_x - 0.52, roof_y + 0.68, wt_z - 0.52, 2.0, 0.80, 0.94);
                b.add_box(wt_x + 0.52, roof_y, wt_z + 0.52, wt_x + 0.72, roof_y + 0.68, wt_z + 0.72, 2.0, 0.80, 0.94);
                let hv_x = roof_hw * 0.48;
                let hv_top = (roof_y + 1.35).min(height - 0.1);
                b.add_box(hv_x - 1.1, roof_y, -roof_hd * 0.35, hv_x + 1.1, hv_top, roof_hd * 0.25, 6.0, 0.86, 0.98);
            }
            b.add_box(-ph_w, roof_y, -ph_d, ph_w, roof_y + ph_h, ph_d, if is_apartment { 2.0 } else { 6.0 }, 0.84, 0.98);
            if has_spire {
                let sp_h = (height - (roof_y + ph_h)).max(1.2);
                b.add_box(-0.32, roof_y + ph_h, -0.32, 0.32, roof_y + ph_h + sp_h, 0.32, 6.0, 0.92, 1.0);
            }
        }
    }

    HeroBuildingMesh {
        opaque_verts: b.opaque_verts,
        opaque_indices: b.opaque_indices,
        glass_verts: b.glass_verts,
        glass_indices: b.glass_indices,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hero_building_generation_all_zones_valid_and_enterable() {
        let up = DVec3::Y;
        for zone in 0u8..4 {
            for style in 0u8..6 {
                let packed = (style as f32) + (zone as f32) * 8.0;
                let w = if zone == 2 { 13.0 } else { 22.0 };
                let h = if zone == 0 { 52.0 } else if zone == 2 { 12.0 } else { 18.0 };
                let arch = match zone { 0 => 0, 1 => 3, 2 => 5, _ => 9 };
                let spec = EnterableSpec::from_dims(w, h, zone, arch);
                assert!(spec.door_half_w >= 1.4, "doorway too narrow for zone {zone}");
                assert!(spec.door_h >= 2.5, "doorway too short for zone {zone}");
                let mesh = build_hero_building_mesh(up, w, h, 0.42, 0.37, packed, arch);
                assert!(mesh.opaque_indices.len() > 300, "too few opaque tris for zone {zone}");
                assert!(!mesh.glass_indices.is_empty(), "missing see-through glass panes for zone {zone}");
                let v_cnt = (mesh.opaque_verts.len() / HERO_VERTEX_STRIDE) as u32;
                assert!(mesh.opaque_indices.iter().all(|&i| i < v_cnt), "opaque index out of bounds");
                let gv_cnt = (mesh.glass_verts.len() / HERO_VERTEX_STRIDE) as u32;
                assert!(mesh.glass_indices.iter().all(|&i| i < gv_cnt), "glass index out of bounds");
            }
        }
    }

    #[test]
    fn test_hero_and_voxel_1to1_bounding_envelope_all_12_archetypes() {
        use crate::voxel_city::{build_voxel_archetype, NUM_ENTERABLE_ARCHETYPES, VOXEL_VERTEX_STRIDE};
        let up = DVec3::Y;
        for arch in 0..NUM_ENTERABLE_ARCHETYPES {
            let zone: u8 = match arch {
                0 | 1 => 0,
                2 | 3 | 4 => 1,
                5 | 6 | 7 | 8 => 2,
                _ => 3,
            };
            let w = match zone {
                0 => 26.0,
                1 => 20.0,
                2 => 16.0,
                _ => 32.0,
            };
            let h = match arch {
                0 | 1 => 68.0,
                2 | 4 => 24.0,
                3 => 15.0,
                5 | 6 | 8 => 12.0,
                7 => 22.0,
                9 => 22.0,
                10 => 14.0,
                _ => 26.0,
            };
            let (vv, _) = build_voxel_archetype(arch);
            let (mut vx0, mut vx1, mut vy1, mut vz0, mut vz1) = (f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
            for i in 0..(vv.len() / VOXEL_VERTEX_STRIDE) {
                let b = i * VOXEL_VERTEX_STRIDE;
                let y = (vv[b + 1] as f64) * h;
                if y < 0.01 { continue; } // ignore underground foundation skirt
                let x = (vv[b] as f64) * w;
                let z = (vv[b + 2] as f64) * w;
                vx0 = vx0.min(x); vx1 = vx1.max(x);
                vy1 = vy1.max(y);
                vz0 = vz0.min(z); vz1 = vz1.max(z);
            }
            let mesh = build_hero_building_mesh(up, w, h, 0.0, 0.5, (zone as f32) * 8.0 + 5.0, arch as u8);
            let (mut hx0, mut hx1, mut hy1, mut hz0, mut hz1) = (f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
            for i in 0..(mesh.opaque_verts.len() / HERO_VERTEX_STRIDE) {
                let b = i * HERO_VERTEX_STRIDE;
                let y = mesh.opaque_verts[b + 9] as f64;
                if y < 0.4 { continue; } // ignore ground plinth & porch steps
                let x = mesh.opaque_verts[b + 8] as f64;
                let z = mesh.opaque_verts[b + 10] as f64;
                hx0 = hx0.min(x); hx1 = hx1.max(x);
                hy1 = hy1.max(y);
                hz0 = hz0.min(z); hz1 = hz1.max(z);
            }
            let vw = vx1 - vx0;
            let hw = hx1 - hx0;
            let vd = vz1 - vz0;
            let hd = hz1 - hz0;
            println!(
                "ARCH {arch:2}: voxel=({vw:.1}w x {vd:.1}d x {vy1:.1}h) hero=({hw:.1}w x {hd:.1}d x {hy1:.1}h)"
            );
            assert!((hy1 - vy1).abs() < 1.2, "arch {arch} height mismatch: voxel={vy1:.2} hero={hy1:.2}");
            assert!((hw - vw).abs() < w * 0.16 + 1.5, "arch {arch} width mismatch: voxel={vw:.2} hero={hw:.2}");
            assert!((hd - vd).abs() < w * 0.16 + 2.8, "arch {arch} depth mismatch: voxel={vd:.2} hero={hd:.2}");
        }
    }

    #[test]
    fn test_zero_floating_roof_gap_across_all_archetypes_and_heights() {
        use crate::voxel_city::NUM_ENTERABLE_ARCHETYPES;
        let up = DVec3::Y;
        // Sweep every archetype across fine 0.25m height increments including the exact 1.0..1.8m frieze band!
        for arch in 0..NUM_ENTERABLE_ARCHETYPES {
            let zone: u8 = match arch {
                0 | 1 => 0,
                2 | 3 | 4 => 1,
                5 | 6 | 7 | 8 => 2,
                _ => 3,
            };
            for step in 0..64 {
                let h = 7.5 + (step as f64) * 0.25; // 7.5m .. 23.25m (covers every 1-3 story house/shop!)
                let w = if zone == 2 { 15.0 } else { 18.0 };
                let spec = EnterableSpec::from_dims(w, h, zone, arch as u8);
                let mesh = build_hero_building_mesh(up, w, h, 0.0, 0.5, (zone as f32) * 8.0 + 1.0, arch as u8);
                // Check every 0.35m vertical slice from `floor_y` to `body_top` is intersected by at least one solid triangle!
                let mut y = spec.floor_y + 0.2;
                while y < spec.body_top - 0.15 {
                    let mut covered = false;
                    for tri in mesh.opaque_indices.chunks_exact(3) {
                        let y0 = mesh.opaque_verts[(tri[0] as usize) * HERO_VERTEX_STRIDE + 9] as f64;
                        let y1 = mesh.opaque_verts[(tri[1] as usize) * HERO_VERTEX_STRIDE + 9] as f64;
                        let y2 = mesh.opaque_verts[(tri[2] as usize) * HERO_VERTEX_STRIDE + 9] as f64;
                        let ymin = y0.min(y1).min(y2);
                        let ymax = y0.max(y1).max(y2);
                        if ymin <= y && ymax >= y {
                            covered = true;
                            break;
                        }
                    }
                    assert!(
                        covered,
                        "floating roof / wall gap detected! arch={arch} height={h:.2} y={y:.2} (interior_top={:.2}, body_top={:.2})",
                        spec.interior_top, spec.body_top
                    );
                    y += 0.35;
                }
            }
        }
    }
}
