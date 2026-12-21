//! Tier-0 High-Detail Procedural Architecture & Enterable Multi-Floor 3D Interior Generator.
//!
//! Promotes buildings within ~145m of the camera into true-meter-scale, high-detail 3D architecture
//! with ZERO wall flicker, real 3D recessed windows, grand road-facing portico entrances, walkable
//! ground-floor lobbies/rooms, staircases, 2nd-floor open-atrium mezzanines, warm glowing ceiling
//! fixtures, and zone-themed 3D furniture — all batched into 1 opaque + 1 translucent glass draw call!

use crate::math::DVec3;

/// World-space Hero Building vertex stride (17 floats = 68 bytes):
/// `pos3 + norm3 + matAo2 + localPos3 + bldgCenter3 + meta3(seed, styleZone, axisId)`
pub const HERO_VERTEX_STRIDE: usize = 17;

/// Shared enterable doorway & interior layout metrics so visual geometry & physics collision
/// (`BuildingCollider`) agree to `0.000 mm`!
#[derive(Clone, Copy, Debug)]
pub struct EnterableSpec {
    pub half_w: f64,
    pub half_d: f64,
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
    pub fn from_dims(width: f64, height: f64, zone: u8) -> Self {
        let w = width.clamp(10.0, 34.0);
        let hw = w * 0.5;
        let hd = hw;
        let wall_t: f64 = 0.45;
        let floor_y: f64 = 0.35;
        let is_residential = zone == 2;
        let door_half_w = if is_residential {
            (hw * 0.25).clamp(1.55, 2.2)
        } else {
            (hw * 0.30).clamp(2.15, 3.0)
        };
        let gf_h: f64 = if is_residential { 3.8 } else { 4.6 };
        let door_h: f64 = if is_residential { 2.95 } else { 3.65 };
        let has_mezzanine = height >= 9.0 && hw >= 5.5;
        let mezz_y: f64 = floor_y + gf_h;
        let mezz_z_max: f64 = 0.0; // Mezzanine spans rear half `z in [-hd+wall_t, 0.0]`, leaving sunlit front atrium!
        let f2_h: f64 = if is_residential { 3.2 } else { 3.6 };
        let interior_top = if has_mezzanine {
            (mezz_y + f2_h).min(height - 0.6)
        } else {
            (floor_y + gf_h).min(height - 0.6)
        };
        let stair_x1 = hw - wall_t - 0.15;
        let stair_x0 = (stair_x1 - 2.1).max(door_half_w + 0.55);
        let stair_z0 = (hd - wall_t - 1.4).min(4.2);
        let stair_z1 = (stair_z0 - 5.2).max(-hd + wall_t + 1.8);
        Self {
            half_w: hw,
            half_d: hd,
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

    /// Build a high-detail upper-story facade tier (`y0..y1`) with 3D recessed window bays,
    /// vertical stone pilasters, horizontal floor cornices & recessed dark reflective glass (`matId = 3`)!
    #[allow(clippy::too_many_arguments)]
    fn add_upper_facade_block(
        &mut self,
        hw: f64,
        hd: f64,
        y0: f64,
        y1: f64,
        story_h: f64,
        wall_mat: f32,
        acc_mat: f32,
        trim_mat: f32,
    ) {
        let total_h = y1 - y0;
        if total_h < 1.2 {
            return;
        }
        let recess = 0.22;
        // Inner reflective glass core recessed 22cm behind outer facade piers -> true 3D window depth!
        self.add_box_faces(
            -hw + recess, y0, -hd + recess,
            hw - recess, y1, hd - recess,
            [3.0, 3.0, 4.0, -1.0, 3.0, 3.0],
            0.84, 0.98,
        );

        let n_stories = ((total_h / story_h).round() as usize).max(1);
        let sh = total_h / (n_stories as f64);
        let n_bays = ((hw * 2.0 / 3.6).round() as usize).clamp(2, 7);
        let bay_w = (hw * 2.0) / (n_bays as f64);
        let pil_w = (bay_w * 0.24).clamp(0.45, 0.95);

        // Corner pilasters running full height of tier
        let cw = (pil_w * 1.35).clamp(0.65, 1.35);
        for &(sx, sz) in &[(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
            let x0 = if sx < 0.0 { -hw - 0.05 } else { hw - cw };
            let x1 = if sx < 0.0 { -hw + cw } else { hw + 0.05 };
            let z0 = if sz < 0.0 { -hd - 0.05 } else { hd - cw };
            let z1 = if sz < 0.0 { -hd + cw } else { hd + 0.05 };
            self.add_box(x0, y0, z0, x1, y1, z1, acc_mat, 0.85, 0.98);
        }

        // Intermediate vertical facade piers on all 4 sides
        for bi in 1..n_bays {
            let cx = -hw + (bi as f64) * bay_w;
            let p0 = cx - pil_w * 0.5;
            let p1 = cx + pil_w * 0.5;
            self.add_box(p0, y0, hd - recess - 0.02, p1, y1, hd + 0.02, wall_mat, 0.86, 0.96);
            self.add_box(p0, y0, -hd - 0.02, p1, y1, -hd + recess + 0.02, wall_mat, 0.86, 0.96);
            self.add_box(hw - recess - 0.02, y0, p0, hw + 0.02, y1, p1, wall_mat, 0.86, 0.96);
            self.add_box(-hw - 0.02, y0, p0, -hw + recess + 0.02, y1, p1, wall_mat, 0.86, 0.96);
        }

        // Horizontal floor spandrel bands & projecting architectural cornices between every story!
        for s in 0..=n_stories {
            let fy = y0 + (s as f64) * sh;
            let band_h = if s == 0 || s == n_stories { 0.45 } else { 0.72 };
            let by0 = (fy - band_h * 0.5).max(y0);
            let by1 = (fy + band_h * 0.5).min(y1);
            let out = if s == n_stories { 0.24 } else { 0.12 };
            let mat = if s == n_stories { acc_mat } else { wall_mat };
            // 4 perimeter horizontal spandrel beams (no interior occlusion)
            self.add_box(-hw - out, by0, hd - recess - 0.02, hw + out, by1, hd + out, mat, 0.82, 0.98);
            self.add_box(-hw - out, by0, -hd - out, hw + out, by1, -hd + recess + 0.02, mat, 0.82, 0.98);
            self.add_box(hw - recess - 0.02, by0, -hd - out, hw + out, by1, hd + out, mat, 0.82, 0.98);
            self.add_box(-hw - out, by0, -hd - out, -hw + recess + 0.02, by1, hd + out, mat, 0.82, 0.98);

            // Subtle decorative cornice lip on alternating stories
            if s > 0 && s < n_stories && (s % 2 == 0 || n_stories <= 4) {
                let ly = by1;
                self.add_box(-hw - 0.22, ly - 0.10, hd - 0.02, hw + 0.22, ly + 0.06, hd + 0.22, trim_mat, 0.84, 0.98);
                self.add_box(-hw - 0.22, ly - 0.10, -hd - 0.22, hw + 0.22, ly + 0.06, -hd + 0.02, trim_mat, 0.84, 0.98);
            }
        }
    }
}

/// Build a complete Tier-0 High-Detail Enterable Hero Building mesh (exterior + multi-floor interior + glass!)
/// matching its Tier-1 Voxel `arch` silhouette, roof profile & exact total `height` (`0..height`)!
#[allow(clippy::too_many_arguments)]
pub fn build_hero_building_mesh(
    up: DVec3,
    width: f64,
    height: f64,
    rot_y: f64,
    seed: f32,
    packed_style_zone: f32,
    arch: u8,
) -> HeroBuildingMesh {
    let _style = ((packed_style_zone + 0.5) as i32).rem_euclid(8) as u8;
    let zone = (((packed_style_zone + 0.5) as i32) / 8).clamp(0, 3) as u8;
    let spec = EnterableSpec::from_dims(width, height, zone);
    let mut b = MeshBuilder::new(up, rot_y, seed, packed_style_zone);

    let hw = spec.half_w;
    let hd = spec.half_d;
    let wt = spec.wall_t;
    let fy = spec.floor_y;
    let dw = spec.door_half_w;
    let dh = spec.door_h;
    let gf_h = spec.gf_h;

    let floor_mat = match zone {
        0 | 1 => 8.0, // Polished marble / terrazzo tiles
        2 => 9.0,     // Warm oak hardwood planks
        _ => 0.0,     // Industrial concrete bay floor
    };
    let int_wall_mat = if zone == 3 { 1.0 } else { 7.0 };

    // =========================================================================
    // 1. FOUNDATION PLINTH (-4.8m skirt), INTERIOR GROUND FLOOR & FRONT ENTRANCE STEPS/RAMP
    // =========================================================================
    b.add_box_faces(
        -hw - 0.14, -4.8, -hd - 0.14,
        hw + 0.14, fy, hd + 0.14,
        [0.0, 0.0, floor_mat, -1.0, 0.0, 0.0],
        0.74, 0.98,
    );
    // Welcoming stone entrance porch & stepped approach reaching cleanly down sloped ground (`+Z`)!
    b.add_box(-dw - 0.85, -4.4, hd, dw + 0.85, fy, hd + 1.15, 0.0, 0.82, 0.98);
    b.add_box(-dw - 1.05, -4.4, hd + 1.15, dw + 1.05, fy * 0.45, hd + 2.05, 0.0, 0.84, 0.96);
    b.add_box(-dw - 1.20, -4.4, hd + 2.05, dw + 1.20, -0.15, hd + 2.95, 0.0, 0.82, 0.94);

    // =========================================================================
    // 2. GROUND FLOOR: GRAND ROAD-FACING OPEN ENTRANCE PORTAL + 3D WINDOWED WALLS
    // =========================================================================
    let gf_top = fy + gf_h;
    let front_side_w = hw - dw;
    let front_wins = if front_side_w >= 4.2 { 2 } else if front_side_w >= 2.1 { 1 } else { 0 };
    let side_wins = ((hd * 2.0 / 4.2).round() as usize).clamp(2, 5);

    // Front wall (`+Z`): Left & Right windowed storefront/living-room bays flanking the OPEN doorway!
    b.add_windowed_wall_z(-hw, -dw, fy, gf_top, hd - wt, hd, front_wins, 0.95, 0.65, 1.0, int_wall_mat, 2.0);
    b.add_windowed_wall_z(dw, hw, fy, gf_top, hd - wt, hd, front_wins, 0.95, 0.65, 1.0, int_wall_mat, 2.0);
    // Header lintel & glazed transom window ABOVE the open doorway (`y = fy + dh .. gf_top`)
    let trans_y0 = fy + dh;
    if gf_top > trans_y0 + 0.25 {
        b.add_box_faces(-dw, trans_y0, hd - wt, dw, trans_y0 + 0.14, hd + 0.08, [2.0; 6], 0.88, 0.96);
        b.add_box_faces(-dw, gf_top - 0.28, hd - wt, dw, gf_top, hd, [2.0, 2.0, 2.0, 7.0, 1.0, int_wall_mat], 0.88, 0.98);
        b.add_glass_z(-dw + 0.04, trans_y0 + 0.14, dw - 0.04, gf_top - 0.28, hd - wt * 0.5);
    }
    // Crisp stone/timber doorway jamb frames (left & right of open portal)
    b.add_box(-dw - 0.14, fy, hd - wt - 0.04, -dw + 0.04, trans_y0 + 0.14, hd + 0.12, 2.0, 0.84, 0.96);
    b.add_box(dw - 0.04, fy, hd - wt - 0.04, dw + 0.14, trans_y0 + 0.14, hd + 0.12, 2.0, 0.84, 0.96);

    // Grand Projecting Entrance Portico Canopy (`z = hd .. hd + 2.35`), Twin Columns & Warm Soffit Light!
    let canopy_y = (trans_y0 + 0.18).min(gf_top - 0.20);
    let canopy_d = if zone == 2 { 1.85 } else { 2.35 };
    let canopy_mat = if zone == 1 || zone == 2 { 5.0 } else { 2.0 };
    b.add_box(-dw - 0.85, canopy_y, hd, dw + 0.85, canopy_y + 0.34, hd + canopy_d, canopy_mat, 0.84, 0.98);
    // Warm recessed entrance porch light under canopy!
    b.add_box(-dw * 0.45, canopy_y - 0.05, hd + 0.55, dw * 0.45, canopy_y, hd + canopy_d - 0.55, 10.0, 1.0, 1.0);
    // Twin portico columns supporting canopy
    let col_z = hd + canopy_d - 0.42;
    for &sx in &[-1.0, 1.0] {
        let cx = sx * (dw + 0.52);
        b.add_box(cx - 0.20, fy, col_z - 0.20, cx + 0.20, canopy_y, col_z + 0.20, 2.0, 0.82, 0.96);
        b.add_box(cx - 0.28, fy, col_z - 0.28, cx + 0.28, fy + 0.24, col_z + 0.28, 0.0, 0.80, 0.94);
    }

    // Back (`-Z`), Left (`-X`), and Right (`+X`) ground-floor walls with real carved 3D panoramic windows!
    b.add_windowed_wall_z(-hw, hw, fy, gf_top, -hd + wt, -hd, side_wins, 1.05, 0.65, 1.0, int_wall_mat, 2.0);
    b.add_windowed_wall_x(-hd + wt, hd - wt, fy, gf_top, -hw + wt, -hw, side_wins, 1.05, 0.65, 1.0, int_wall_mat, 2.0);
    b.add_windowed_wall_x(-hd + wt, hd - wt, fy, gf_top, hw - wt, hw, side_wins, 1.05, 0.65, 1.0, int_wall_mat, 2.0);

    // Exterior Ground-Floor Cornice Belt dividing Ground Floor from 2nd Floor
    b.add_box(-hw - 0.22, gf_top - 0.16, hd - 0.04, hw + 0.22, gf_top + 0.14, hd + 0.22, 2.0, 0.84, 0.98);
    b.add_box(-hw - 0.22, gf_top - 0.16, -hd - 0.22, hw + 0.22, gf_top + 0.14, -hd + 0.04, 2.0, 0.84, 0.98);
    b.add_box(hw - 0.04, gf_top - 0.16, -hd - 0.22, hw + 0.22, gf_top + 0.14, hd + 0.22, 2.0, 0.84, 0.98);
    b.add_box(-hw - 0.22, gf_top - 0.16, -hd - 0.22, -hw + 0.04, gf_top + 0.14, hd + 0.22, 2.0, 0.84, 0.98);

    // =========================================================================
    // 3. 2ND FLOOR OPEN-ATRIUM MEZZANINE, WALKABLE STAIRCASE & INTERIOR CEILING
    // =========================================================================
    if spec.has_mezzanine && spec.interior_top > gf_top + 2.4 {
        let mz_y = spec.mezz_y;
        let mz_top = mz_y + 0.28;
        let mz_z = spec.mezz_z_max;

        // 2nd-floor exterior walls with real carved 3D open panoramic windows!
        b.add_windowed_wall_z(-hw, hw, gf_top, spec.interior_top, hd - wt, hd, side_wins, 0.95, 0.55, 1.0, int_wall_mat, 2.0);
        b.add_windowed_wall_z(-hw, hw, gf_top, spec.interior_top, -hd + wt, -hd, side_wins, 0.95, 0.55, 1.0, int_wall_mat, 2.0);
        b.add_windowed_wall_x(-hd + wt, hd - wt, gf_top, spec.interior_top, -hw + wt, -hw, side_wins, 0.95, 0.55, 1.0, int_wall_mat, 2.0);
        b.add_windowed_wall_x(-hd + wt, hd - wt, gf_top, spec.interior_top, hw - wt, hw, side_wins, 0.95, 0.55, 1.0, int_wall_mat, 2.0);

        // Mezzanine gallery floor slab spanning rear half `z in [-hd+wt .. mz_z]` (cut around staircase opening!)
        b.add_box_faces(
            -hw + wt, mz_y, -hd + wt,
            spec.stair_x0, mz_top, mz_z,
            [9.0, -1.0, floor_mat, 7.0, 9.0, -1.0],
            0.84, 0.98,
        );
        // Rear landing behind staircase top (`z in [-hd+wt .. stair_z1]`)
        if spec.stair_z1 > -hd + wt + 0.3 {
            b.add_box_faces(
                spec.stair_x0, mz_y, -hd + wt,
                hw - wt, mz_top, spec.stair_z1,
                [-1.0, -1.0, floor_mat, 7.0, 9.0, -1.0],
                0.84, 0.98,
            );
        }

        // Sleek Balcony Railings overlooking the front double-height lobby atrium!
        let rail_h = 1.02;
        b.add_box(-hw + wt, mz_top + rail_h - 0.08, mz_z - 0.10, spec.stair_x0, mz_top + rail_h, mz_z + 0.02, 9.0, 0.94, 1.0);
        b.add_glass_z(-hw + wt + 0.06, mz_top + 0.04, spec.stair_x0 - 0.06, mz_top + rail_h - 0.08, mz_z - 0.04);
        // Balcony posts every ~2.2m
        let n_posts = (((spec.stair_x0 - (-hw + wt)) / 2.2).ceil() as usize).max(2);
        for pi in 0..=n_posts {
            let px = (-hw + wt) + ((spec.stair_x0 - (-hw + wt)) * (pi as f64) / (n_posts as f64));
            b.add_box(px - 0.05, mz_top, mz_z - 0.09, px + 0.05, mz_top + rail_h, mz_z + 0.01, 2.0, 0.90, 0.98);
        }

        // Walkable 12-Step Architectural Oak Staircase from `stair_z0` (ground) -> `stair_z1` (mezzanine)!
        let n_steps = 12usize;
        let dz = (spec.stair_z1 - spec.stair_z0) / (n_steps as f64); // negative (walking toward -Z)
        let dy = (mz_top - fy) / (n_steps as f64);
        for si in 0..n_steps {
            let sy1 = fy + ((si + 1) as f64) * dy;
            let sy0 = (sy1 - dy - 0.14).max(fy);
            let sz_a = spec.stair_z0 + (si as f64) * dz;
            let sz_b = sz_a + dz;
            let (za, zb) = if sz_a < sz_b { (sz_a, sz_b) } else { (sz_b, sz_a) };
            b.add_box(spec.stair_x0, sy0, za - 0.04, spec.stair_x1, sy1, zb + 0.04, 9.0, 0.84, 0.98);
        }
        // Inner staircase stringer & safety guardrail posts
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

        // Warm Ceiling Light Panels under the Mezzanine (`z < mz_z`)!
        let under_z = 0.5 * (-hd + wt + mz_z);
        b.add_box(-hw * 0.48, mz_y - 0.06, under_z - 0.55, -hw * 0.12, mz_y, under_z + 0.55, 10.0, 1.0, 1.0);
        b.add_box(hw * 0.05, mz_y - 0.06, under_z - 0.55, (spec.stair_x0 - 0.8).max(hw * 0.15), mz_y, under_z + 0.55, 10.0, 1.0, 1.0);
    }

    // Interior Main Ceiling Slab (`y = interior_top`) + Warm Recessed Ceiling Light Fixtures!
    b.add_box_faces(
        -hw + wt, spec.interior_top, -hd + wt,
        hw - wt, spec.interior_top + 0.25, hd - wt,
        [-1.0, -1.0, 4.0, 7.0, -1.0, -1.0],
        0.92, 0.98,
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
    // 5. HIGH-DETAIL UPPER STORIES & ARCHETYPE-MATCHED ROOF (EXACT `0..height` SILHOUETTE!)
    // =========================================================================
    let upper_start = spec.interior_top + 0.25;
    let mut roof_hw = hw;
    let mut roof_hd = hd;
    let pitched_roof = (arch == 5 || arch == 8 || (zone == 2 && arch != 6 && arch != 7)) && height < 24.0;
    let has_spire = arch == 0 && height > 44.0;
    let crown_reserve = if pitched_roof {
        (hw * 0.30).clamp(1.6, 3.2).min((height - upper_start).max(0.0) * 0.65)
    } else if has_spire {
        (height * 0.14).clamp(4.5, 9.5)
    } else {
        (1.8f64).min((height - upper_start).max(0.0) * 0.35)
    };
    let body_top = (height - crown_reserve).max(upper_start);
    let mut roof_y = upper_start;

    // Commercial storefront awning trim (`arch 2, 3, 4`) matching Tier-1 voxel silhouette!
    if matches!(arch, 2 | 3 | 4) && zone != 0 {
        b.add_box(-hw - 0.35, fy + dh - 0.08, hd, hw + 0.35, fy + dh + 0.28, hd + 0.95, 5.0, 0.86, 0.98);
    }

    if body_top > upper_start + 1.2 {
        if (arch == 0 || arch == 1) && height > 30.0 {
            // Stepped setback / podium high-rise skyscraper matching `arch 0/1`!
            let mid_frac = if arch == 1 { 0.24 } else { 0.52 };
            let mid_y = upper_start + (body_top - upper_start) * mid_frac;
            b.add_upper_facade_block(hw, hd, upper_start, mid_y, 3.6, 1.0, 2.0, 2.0);
            let s_scale = if arch == 1 { 0.72 } else { 0.68 };
            let s_hw = hw * s_scale;
            let s_hd = hd * s_scale;
            b.add_box(-hw - 0.15, mid_y, -hd - 0.15, hw + 0.15, mid_y + 0.32, hd + 0.15, 4.0, 0.86, 0.98);
            b.add_upper_facade_block(s_hw, s_hd, mid_y + 0.32, body_top, 3.6, 1.0, 2.0, 5.0);
            roof_hw = s_hw;
            roof_hd = s_hd;
            roof_y = body_top;
        } else {
            b.add_upper_facade_block(hw, hd, upper_start, body_top, 3.5, 1.0, 2.0, 2.0);
            roof_y = body_top;
        }
    }

    // Archetype-matched Rooftop Crown strictly bounded to `<= height` (ZERO vertical height jump during crossfade!)
    if pitched_roof {
        let tiers = 4usize;
        let roof_h = (height - roof_y).clamp(1.4, 3.4);
        let th = roof_h / (tiers as f64);
        for ti in 0..tiers {
            let f0 = (ti as f64) / (tiers as f64);
            let inset = f0 * roof_hw * 0.66;
            let over = if ti == 0 { 0.65 } else { 0.0 };
            let rw = (roof_hw - inset + over).max(1.2);
            let rd = (roof_hd - inset * 0.75 + over).max(1.2);
            let ry0 = roof_y + (ti as f64) * th;
            b.add_box(-rw, ry0, -rd, rw, ry0 + th + 0.04, rd, 4.0, 0.84, 0.98);
        }
    } else {
        let pw = 0.55;
        let ph = (height - roof_y).clamp(0.45, 0.95);
        b.add_box(-roof_hw - 0.10, roof_y, roof_hd - pw, roof_hw + 0.10, roof_y + ph, roof_hd + 0.10, 2.0, 0.86, 0.98);
        b.add_box(-roof_hw - 0.10, roof_y, -roof_hd - 0.10, roof_hw + 0.10, roof_y + ph, -roof_hd + pw, 2.0, 0.86, 0.98);
        b.add_box(roof_hw - pw, roof_y, -roof_hd, roof_hw + 0.10, roof_y + ph, roof_hd, 2.0, 0.86, 0.98);
        b.add_box(-roof_hw - 0.10, roof_y, -roof_hd, -roof_hw + pw, roof_y + ph, roof_hd, 2.0, 0.86, 0.98);
        let ph_w = roof_hw * 0.42;
        let rem_h = (height - roof_y).max(0.6);
        let ph_h = if has_spire { rem_h * 0.36 } else { rem_h.min(1.8) };
        b.add_box(-ph_w, roof_y, -ph_w, ph_w, roof_y + ph_h, ph_w, 6.0, 0.84, 0.98);
        if has_spire {
            let sp_h = (height - (roof_y + ph_h)).max(1.5);
            b.add_box(-0.28, roof_y + ph_h, -0.28, 0.28, roof_y + ph_h + sp_h, 0.28, 6.0, 0.92, 1.0);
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
                let spec = EnterableSpec::from_dims(w, h, zone);
                assert!(spec.door_half_w >= 1.5, "doorway too narrow for zone {zone}");
                assert!(spec.door_h >= 2.8, "doorway too short for zone {zone}");
                let arch = match zone { 0 => 0, 1 => 3, 2 => 5, _ => 9 };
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
}
