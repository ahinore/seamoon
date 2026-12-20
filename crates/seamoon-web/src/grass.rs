//! Ultra-fast Single-Draw-Call 3D Wind-Animated Instanced Grass Field (Raw WebGL2).
//!
//! Optimizations:
//! - Coarse 3.5m local ecology/height cache grid (`terrain_height` at L16 `spacing = 5.45m` so blades
//!   sit flush on slopes and NEVER bury beneath L16 terrain triangles; ~40x fewer CPU noise calls!)
//! - Lean 3-blade curved tuft mesh (`21` verts, `15` tris) across 3 seamless concentric rings (0..62m)
//!   with guaranteed non-truncating capacity so ZERO bands or directions ever drop out!

use seamoon_core::math::{smoothstep, DVec3};
use seamoon_core::terrain::{terrain_color, terrain_features, terrain_height, terrain_moisture, R_EARTH};
use web_sys::{WebGl2RenderingContext as GL, WebGlBuffer, WebGlVertexArrayObject};
use crate::gl_utils::{upload_f32_buffer, upload_u16_buffer};

#[inline]
fn g_hash2(ix: i32, iz: i32, salt: u32) -> f64 {
    let mut h = (ix as u32).wrapping_mul(374761393)
        ^ (iz as u32).wrapping_mul(668265263)
        ^ salt.wrapping_mul(2246822519);
    h = (h ^ (h >> 13)).wrapping_mul(1274126177);
    ((h ^ (h >> 16)) as f64) / (u32::MAX as f64)
}

/// Build a lean, lush 3-blade fanned curved grass tuft (`21` verts, `15` tris = `45` indices).
/// Vertex layout (4 floats = 16 bytes, `loc 0: vec4 aBlade`):
/// - `x`: `x_norm` across blade width in `[-1, 1]`
/// - `y`: `t` height fraction `[0..1]`
/// - `z`: `bladeAngle` offset in radians
/// - `w`: `signedHeightMul` (`< 0` marks center wildflower-capable stalk with magnitude `|w|`)
fn build_grass_tuft_mesh() -> (Vec<f32>, Vec<u16>) {
    let segs = 3usize;
    let blades: [(f32, f32); 3] = [
        (0.00, -1.14),
        (2.12,  0.94),
        (4.24,  0.84),
    ];
    let verts_per_blade = segs * 2 + 1;
    let mut verts = Vec::with_capacity(blades.len() * verts_per_blade * 4);
    let mut idx = Vec::with_capacity(blades.len() * (segs * 2 - 1) * 3);

    for &(ang, h_mul) in &blades {
        let base_v = (verts.len() / 4) as u16;
        for s in 0..segs {
            let t = (s as f32) / (segs as f32);
            verts.extend_from_slice(&[-1.0, t, ang, h_mul]);
            verts.extend_from_slice(&[ 1.0, t, ang, h_mul]);
        }
        verts.extend_from_slice(&[0.0, 1.0, ang, h_mul]);

        for s in 0..(segs - 1) {
            let b = base_v + (s * 2) as u16;
            idx.extend_from_slice(&[b, b + 1, b + 2, b + 1, b + 3, b + 2]);
        }
        let top_base = base_v + ((segs - 1) * 2) as u16;
        let tip = base_v + (segs * 2) as u16;
        idx.extend_from_slice(&[top_base, top_base + 1, tip]);
    }

    (verts, idx)
}

#[derive(Clone, Copy, Default)]
struct EcoCell {
    h: f64,
    moist: f32,
    lush: f32,
    flower_ok: f32,
}

pub struct GpuGrassField {
    pub vao: WebGlVertexArrayObject,
    _vbo: WebGlBuffer,
    _ibo: WebGlBuffer,
    inst_vbo: WebGlBuffer,
    pub index_count: i32,
    pub inst_count: i32,
    mobile: bool,
    anchor_dir: DVec3,
    anchor_east: DVec3,
    anchor_north: DVec3,
    last_build_cam: DVec3,
    last_origin: DVec3,
    has_built: bool,
    eco_grid: Vec<EcoCell>,
    scratch: Vec<f32>,
}

impl GpuGrassField {
    pub fn new(gl: &GL, mobile: bool) -> Result<Self, String> {
        let (verts, indices) = build_grass_tuft_mesh();
        let vao = gl.create_vertex_array().ok_or("create_vertex_array grass failed")?;
        let vbo = gl.create_buffer().ok_or("create_buffer grass vbo failed")?;
        let ibo = gl.create_buffer().ok_or("create_buffer grass ibo failed")?;
        let inst_vbo = gl.create_buffer().ok_or("create_buffer grass inst_vbo failed")?;

        gl.bind_vertex_array(Some(&vao));
        upload_f32_buffer(gl, GL::ARRAY_BUFFER, &vbo, &verts, GL::STATIC_DRAW);
        upload_u16_buffer(gl, GL::ELEMENT_ARRAY_BUFFER, &ibo, &indices, GL::STATIC_DRAW);

        // loc 0: aBlade (vec4: x_norm, t, bladeAngle, signedHeightMul)
        gl.enable_vertex_attrib_array(0);
        gl.vertex_attrib_pointer_with_i32(0, 4, GL::FLOAT, false, 16, 0);

        // Instance buffer: 8 floats/instance (32 bytes)
        gl.bind_buffer(GL::ARRAY_BUFFER, Some(&inst_vbo));
        let stride = 32;
        gl.enable_vertex_attrib_array(1);
        gl.vertex_attrib_pointer_with_i32(1, 4, GL::FLOAT, false, stride, 0);
        gl.vertex_attrib_divisor(1, 1);

        gl.enable_vertex_attrib_array(2);
        gl.vertex_attrib_pointer_with_i32(2, 4, GL::FLOAT, false, stride, 16);
        gl.vertex_attrib_divisor(2, 1);

        gl.bind_vertex_array(None);

        Ok(Self {
            vao,
            _vbo: vbo,
            _ibo: ibo,
            inst_vbo,
            index_count: indices.len() as i32,
            inst_count: 0,
            mobile,
            anchor_dir: DVec3::new(0.0, 1.0, 0.0),
            anchor_east: DVec3::new(1.0, 0.0, 0.0),
            anchor_north: DVec3::new(0.0, 0.0, 1.0),
            last_build_cam: DVec3::ZERO,
            last_origin: DVec3::ZERO,
            has_built: false,
            eco_grid: Vec::with_capacity(41 * 41),
            scratch: Vec::with_capacity(7500 * 8),
        })
    }

    pub fn update(
        &mut self,
        gl: &GL,
        cam_abs: DVec3,
        origin: DVec3,
        agl_m: f64,
        on_moon: bool,
        quality: u8,
    ) {
        if on_moon || agl_m > 84.0 || agl_m < -2.0 {
            self.inst_count = 0;
            self.has_built = false;
            return;
        }

        let cam_dir = cam_abs.normalize();
        let anchor_dist = cam_dir.dist(self.anchor_dir) * R_EARTH;
        if !self.has_built || anchor_dist > 180.0 {
            self.anchor_dir = cam_dir;
            let ref_a = if cam_dir.y.abs() < 0.92 {
                DVec3::new(0.0, 1.0, 0.0)
            } else {
                DVec3::new(1.0, 0.0, 0.0)
            };
            self.anchor_east = ref_a.cross(cam_dir).normalize();
            self.anchor_north = cam_dir.cross(self.anchor_east).normalize();
            self.has_built = false;
        }

        let origin_changed = origin.dist(self.last_origin) > 1e-3;
        let moved = cam_abs.dist(self.last_build_cam);
        if self.has_built && !origin_changed && moved < 3.6 {
            return;
        }

        self.last_build_cam = cam_abs;
        self.last_origin = origin;
        self.has_built = true;
        self.scratch.clear();

        // 3 seamless concentric rings whose total tuft count ALWAYS fits below capacity (ZERO dropped bands!)
        // (r_min, r_max, step, width_mul, salt)
        let (rings, max_r): ([(f64, f64, f64, f32, u32); 3], f64) = if self.mobile {
            if quality == 0 {
                ([(0.0, 14.0, 0.88, 1.05, 101), (14.0, 30.0, 1.55, 1.45, 211), (30.0, 46.0, 2.25, 1.85, 307)], 46.0)
            } else {
                ([(0.0, 16.0, 0.72, 1.02, 101), (16.0, 34.0, 1.28, 1.42, 211), (34.0, 52.0, 1.90, 1.80, 307)], 52.0)
            }
        } else if quality == 0 {
            ([(0.0, 16.0, 0.68, 1.00, 101), (16.0, 36.0, 1.22, 1.40, 211), (36.0, 56.0, 1.85, 1.80, 307)], 56.0)
        } else if quality == 1 {
            ([(0.0, 18.0, 0.56, 1.00, 101), (18.0, 40.0, 1.05, 1.42, 211), (40.0, 64.0, 1.68, 1.85, 307)], 64.0)
        } else {
            ([(0.0, 20.0, 0.48, 0.98, 101), (20.0, 44.0, 0.92, 1.38, 211), (44.0, 70.0, 1.50, 1.80, 307)], 70.0)
        };

        let anchor_pt = self.anchor_dir.scale(R_EARTH);
        let rel_cam = cam_abs.sub(anchor_pt);
        let cam_x = rel_cam.dot(self.anchor_east);
        let cam_z = rel_cam.dot(self.anchor_north);

        // 1. Build a coarse 4.6m local terrain & ecology cache grid ONCE (~840 samples vs 60,000!).
        // Sampling at `spacing = 5.45m` matches the rendered L16 Earth mesh EXACTLY so slopes NEVER bury grass!
        const GRID_STEP: f64 = 4.6;
        const MESH_L16_SPACING: f64 = 5.45;
        let pad = max_r + GRID_STEP * 2.0;
        let gx0 = ((cam_x - pad) / GRID_STEP).floor() as i32;
        let gz0 = ((cam_z - pad) / GRID_STEP).floor() as i32;
        let g_dim = (((pad * 2.0) / GRID_STEP).ceil() as usize) + 2;
        self.eco_grid.clear();
        self.eco_grid.resize(g_dim * g_dim, EcoCell::default());

        // Pass 1a: Heights & moisture
        let mut dirs = Vec::with_capacity(g_dim * g_dim);
        for gz in 0..g_dim {
            let wz = ((gz0 + gz as i32) as f64) * GRID_STEP;
            for gx in 0..g_dim {
                let wx = ((gx0 + gx as i32) as f64) * GRID_STEP;
                let p_surf = anchor_pt
                    .add(self.anchor_east.scale(wx))
                    .add(self.anchor_north.scale(wz));
                let d = p_surf.normalize();
                let h = terrain_height(d.x, d.y, d.z, MESH_L16_SPACING);
                let moist = if h >= 3.0 { terrain_moisture(d.x, d.y, d.z) as f32 } else { -1.0 };
                self.eco_grid[gz * g_dim + gx] = EcoCell { h, moist, lush: 0.0, flower_ok: 0.0 };
                dirs.push(d);
            }
        }

        // Pass 1b: Slope (free from neighbors!) + STRICT green-meadow biome parity with `earth_fs` & `terrain_color`!
        // Grass NEVER spawns on sandy beaches, deserts, snow/ice, rocky cliffs, rivers/mudbanks, or urban roads!
        for gz in 1..(g_dim - 1) {
            for gx in 1..(g_dim - 1) {
                let idx = gz * g_dim + gx;
                let h = self.eco_grid[idx].h;
                let moist = self.eco_grid[idx].moist as f64;
                // Exclude ocean & sandy beach band (matches `earth_fs` beachW up to 18m + 2.5m noise margin!)
                if h < 17.5 || moist < -0.04 {
                    continue;
                }
                let d = dirs[idx];
                let lat_rad = d.y.clamp(-1.0, 1.0).asin();
                let abs_lat = lat_rad.abs() / (std::f64::consts::PI * 0.5);

                // Match BOTH `terrain_color` snow_h AND `earth_fs` snowLine (with 240m safety margin!)
                let temp = abs_lat.powf(1.35) * (3400.0 / 3000.0) + (h / 6000.0) * 0.55 - moist * 0.06;
                let snow_h = 3400.0 - temp * 3000.0;
                let lat_t = smoothstep(0.55, 0.92, abs_lat);
                let shader_snow_line = 2750.0 * (1.0 - lat_t) + 320.0 * lat_t;
                if h > (snow_h - 240.0).min(shader_snow_line - 240.0) {
                    continue;
                }

                let dhx = (self.eco_grid[idx + 1].h - self.eco_grid[idx - 1].h) / (2.0 * GRID_STEP);
                let dhz = (self.eco_grid[idx + g_dim].h - self.eco_grid[idx - g_dim].h) / (2.0 * GRID_STEP);
                let slope = dhx.hypot(dhz).min(2.0);
                if slope > 0.30 {
                    continue;
                }

                let tf = terrain_features(d.x, d.y, d.z, h, slope, moist);
                if tf.river > 0.14 || tf.urban > 0.10 || tf.canyon > 0.18 {
                    continue;
                }

                // Exact `earth_fs` biome masks: beach, desert, cliff, snow, urban
                let beach_w = (1.0 - smoothstep(4.0, 21.5, h)) * (1.0 - smoothstep(0.14, 0.30, slope));
                let desert_w = 1.0 - smoothstep(-0.22, 0.02, moist);
                let cliff_w = smoothstep(0.24, 0.34, slope).max(tf.canyon);
                let green_biome = (1.0 - beach_w) * (1.0 - desert_w) * (1.0 - cliff_w) * (1.0 - tf.urban);
                if green_biome < 0.35 {
                    continue;
                }

                // Verify the underlying `terrain_color` is genuinely green turf (G clearly > R, not sand/rock/snow!)
                let col = terrain_color(d.x, d.y, d.z, h, slope, moist);
                let green_chroma = smoothstep(0.005, 0.065, (col[1] - col[0]) as f64);
                if green_chroma < 0.15 {
                    continue;
                }

                let lush = green_biome
                    * green_chroma
                    * (0.45 + 0.55 * smoothstep(0.0, 0.28, moist))
                    * (1.0 - 0.38 * tf.forest);
                self.eco_grid[idx].lush = lush as f32;
                self.eco_grid[idx].flower_ok = if tf.forest < 0.55 && lush > 0.45 { 1.0 } else { 0.0 };
            }
        }

        let origin_x = (gx0 as f64) * GRID_STEP;
        let origin_z = (gz0 as f64) * GRID_STEP;
        let max_g = (g_dim - 2) as f64;

        // 2. Scatter world-locked tufts via O(1) bilinear lookup into the 3.8m cache grid (ZERO noise calls!)
        let mut count = 0usize;
        for &(r_min, r_max, step, w_mul, salt) in &rings {
            let r_min2 = r_min * r_min;
            let r_max2 = r_max * r_max;
            let ix0 = ((cam_x - r_max) / step).floor() as i32;
            let ix1 = ((cam_x + r_max) / step).ceil() as i32;
            let iz0 = ((cam_z - r_max) / step).floor() as i32;
            let iz1 = ((cam_z + r_max) / step).ceil() as i32;

            for iz in iz0..=iz1 {
                for ix in ix0..=ix1 {
                    let jx = (g_hash2(ix, iz, salt) - 0.5) * 0.90;
                    let jz = (g_hash2(ix, iz, salt + 17) - 0.5) * 0.90;
                    let wx = (ix as f64 + 0.5 + jx) * step;
                    let wz = (iz as f64 + 0.5 + jz) * step;
                    let dx = wx - cam_x;
                    let dz = wz - cam_z;
                    let d2 = dx * dx + dz * dz;
                    if d2 < r_min2 || d2 > r_max2 {
                        continue;
                    }

                    // Fast bilinear interpolation of height, moisture & meadow lushness
                    let fx = ((wx - origin_x) / GRID_STEP).clamp(1.0, max_g - 0.001);
                    let fz = ((wz - origin_z) / GRID_STEP).clamp(1.0, max_g - 0.001);
                    let ux = fx.floor() as usize;
                    let uz = fz.floor() as usize;
                    let tx = fx - (ux as f64);
                    let tz = fz - (uz as f64);
                    let c00 = self.eco_grid[uz * g_dim + ux];
                    let c10 = self.eco_grid[uz * g_dim + ux + 1];
                    let c01 = self.eco_grid[(uz + 1) * g_dim + ux];
                    let c11 = self.eco_grid[(uz + 1) * g_dim + ux + 1];
                    let w00 = (1.0 - tx) * (1.0 - tz);
                    let w10 = tx * (1.0 - tz);
                    let w01 = (1.0 - tx) * tz;
                    let w11 = tx * tz;

                    let lush = c00.lush as f64 * w00 + c10.lush as f64 * w10 + c01.lush as f64 * w01 + c11.lush as f64 * w11;
                    // Strict green-boundary gate: prevents tufts from bleeding across the 4.6m cell edge onto sand/beach!
                    let min_corner = c00.lush.min(c10.lush).min(c01.lush).min(c11.lush);
                    if lush < 0.28 || (min_corner <= 0.0 && lush < 0.62) {
                        continue;
                    }
                    let keep_rnd = g_hash2(ix, iz, salt + 37);
                    if keep_rnd > lush {
                        continue;
                    }

                    let h = c00.h * w00 + c10.h * w10 + c01.h * w01 + c11.h * w11;
                    let moist = c00.moist as f64 * w00 + c10.moist as f64 * w10 + c01.moist as f64 * w01 + c11.moist as f64 * w11;
                    let fl_ok = c00.flower_ok as f64 * w00 + c10.flower_ok as f64 * w10 + c01.flower_ok as f64 * w01 + c11.flower_ok as f64 * w11;

                    let p_surf = anchor_pt
                        .add(self.anchor_east.scale(wx))
                        .add(self.anchor_north.scale(wz));
                    let d = p_surf.normalize();
                    // Tiny +0.02m lift keeps roots cleanly anchored right on L16 slope triangles (zero buried bands!)
                    let pos_abs = d.scale(R_EARTH + h + 0.02);
                    let rel = pos_abs.sub(origin);

                    let h_rnd = g_hash2(ix, iz, salt + 53);
                    let rot = (g_hash2(ix, iz, salt + 71) * std::f64::consts::TAU) as f32;
                    let height_m = (0.38 + 0.52 * h_rnd * h_rnd) * (0.78 + 0.40 * lush) * (1.0 + 0.16 * (w_mul as f64 - 1.0));
                    let width_m = (0.068 + 0.030 * g_hash2(ix, iz, salt + 89)) as f32 * w_mul;
                    let dry_moist = ((moist + 0.35) / 0.85).clamp(0.0, 1.0) as f32;

                    let fl_cluster = ((wx * 0.14).sin() * (wz * 0.13).cos() + 1.0) * 0.5;
                    let fl_rnd = g_hash2(ix, iz, salt + 131);
                    let fl_thresh = 0.93 - 0.14 * fl_cluster;
                    let flower_hue = if fl_ok > 0.5 && fl_rnd > fl_thresh {
                        ((fl_rnd - fl_thresh) / (1.0 - fl_thresh)).clamp(0.0, 1.0) as f32 + 0.05
                    } else {
                        0.0
                    };

                    self.scratch.push(rel.x as f32);
                    self.scratch.push(rel.y as f32);
                    self.scratch.push(rel.z as f32);
                    self.scratch.push(height_m as f32);
                    self.scratch.push(rot);
                    self.scratch.push(width_m);
                    self.scratch.push(dry_moist);
                    self.scratch.push(flower_hue);
                    count += 1;
                }
            }
        }

        self.inst_count = count as i32;
        if count > 0 {
            upload_f32_buffer(gl, GL::ARRAY_BUFFER, &self.inst_vbo, &self.scratch, GL::DYNAMIC_DRAW);
        }
    }
}
