//! Single-draw-call 3D Wind-Animated Instanced Grass Field around the camera on Earth
//! (inspired by `lightweightvk_ai`'s `codeGrassMesh` / `codeGrassFS`, adapted for Raw WebGL2!).
//!
//! Each instance renders a lush 5-blade fanned curved grass tuft (45 verts, 35 tris) ->
//! ~45,000+ curved wind-swept blades + colorful meadow wildflowers in 1 `drawElementsInstanced` call!

use seamoon_core::math::{smoothstep, DVec3};
use seamoon_core::terrain::{terrain_features, terrain_height, terrain_moisture, R_EARTH};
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

/// Build a lush 5-blade fanned curved grass tuft (`45` verts, `35` tris = `105` indices).
/// Vertex layout (4 floats = 16 bytes, `loc 0: vec4 aBlade`):
/// - `x`: `x_norm` across blade width in `[-1, 1]`
/// - `y`: `t` height fraction `[0..1]`
/// - `z`: `bladeAngle` offset in radians (0.0 for center stalk, fanned radially for blades 1..4)
/// - `w`: `heightMul` (`> 0` normal blade, `< 0` marks center flower-eligible stalk with magnitude `|w|`)
fn build_grass_tuft_mesh() -> (Vec<f32>, Vec<u16>) {
    let segs = 4usize;
    // (angle_offset_rad, signed_height_mul) — blade 0 is negative to flag the center wildflower-capable stalk!
    let blades: [(f32, f32); 5] = [
        (0.00, -1.16),
        (1.24,  0.94),
        (2.52,  0.86),
        (3.82,  1.02),
        (5.08,  0.80),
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
        // Pointed blade tip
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
        // loc 1: iPosH (vec4: relPos.xyz, heightM)
        // loc 2: iParams (vec4: rotRad, widthM, moistDry, flowerHue)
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
            scratch: Vec::with_capacity(11_000 * 8),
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
        // Active only near Earth's surface (< 88m AGL) where 3D grass carpets shine!
        if on_moon || agl_m > 88.0 || agl_m < -2.0 {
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
        if self.has_built && !origin_changed && moved < 2.8 {
            return;
        }

        self.last_build_cam = cam_abs;
        self.last_origin = origin;
        self.has_built = true;
        self.scratch.clear();

        // Concentric world-locked tuft rings (each tuft = 5 blades -> ~48,000 lush blades desktop, feathered to 72m!)
        let (r0_max, step0, r1_max, step1, cap): (f64, f64, f64, f64, usize) = if self.mobile {
            if quality == 0 {
                (15.0, 0.78, 42.0, 1.55, 2000)
            } else {
                (17.0, 0.64, 48.0, 1.32, 3200)
            }
        } else if quality == 0 {
            (18.0, 0.56, 52.0, 1.15, 5200)
        } else if quality == 1 {
            (21.0, 0.45, 72.0, 1.04, 10200)
        } else {
            (23.0, 0.38, 76.0, 0.92, 13000)
        };

        let anchor_pt = self.anchor_dir.scale(R_EARTH);
        let rel_cam = cam_abs.sub(anchor_pt);
        let cam_x = rel_cam.dot(self.anchor_east);
        let cam_z = rel_cam.dot(self.anchor_north);

        let rings: [(f64, f64, f64, f32, u32); 2] = [
            (0.0, r0_max, step0, 1.0, 101),
            (r0_max, r1_max, step1, 1.50, 211),
        ];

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
                    if count >= cap {
                        break;
                    }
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

                    let p_surf = anchor_pt
                        .add(self.anchor_east.scale(wx))
                        .add(self.anchor_north.scale(wz));
                    let d = p_surf.normalize();
                    let h = terrain_height(d.x, d.y, d.z, 0.0);
                    if h < 3.4 {
                        continue;
                    }
                    let moist = terrain_moisture(d.x, d.y, d.z);
                    if moist < -0.26 {
                        continue;
                    }
                    let lat_rad = d.y.clamp(-1.0, 1.0).asin();
                    let lat_norm = lat_rad.abs() / (std::f64::consts::PI * 0.5);
                    let temp = lat_norm.powf(1.35) * (3400.0 / 3000.0) + (h / 6000.0) * 0.55 - moist * 0.06;
                    let snow_h = 3400.0 - temp * 3000.0;
                    if h > snow_h * 0.64 {
                        continue;
                    }

                    let d_e = p_surf.add(self.anchor_east.scale(2.5)).normalize();
                    let d_n = p_surf.add(self.anchor_north.scale(2.5)).normalize();
                    let he = terrain_height(d_e.x, d_e.y, d_e.z, 0.0);
                    let hn = terrain_height(d_n.x, d_n.y, d_n.z, 0.0);
                    let slope = (((he - h) / 2.5).hypot((hn - h) / 2.5)).min(2.0);
                    if slope > 0.36 {
                        continue;
                    }

                    let tf = terrain_features(d.x, d.y, d.z, h, slope, moist);
                    if tf.river > 0.22 || tf.urban > 0.16 || tf.canyon > 0.35 {
                        continue;
                    }

                    let lush = (0.35 + 0.65 * smoothstep(-0.26, 0.22, moist))
                        * (1.0 - smoothstep(0.22, 0.36, slope))
                        * (1.0 - 0.45 * tf.forest)
                        * smoothstep(3.4, 7.0, h);
                    let keep_rnd = g_hash2(ix, iz, salt + 37);
                    if keep_rnd > lush {
                        continue;
                    }

                    let pos_abs = d.scale(R_EARTH + h - 0.04);
                    let rel = pos_abs.sub(origin);
                    let h_rnd = g_hash2(ix, iz, salt + 53);
                    let rot = (g_hash2(ix, iz, salt + 71) * std::f64::consts::TAU) as f32;
                    let height_m = (0.36 + 0.50 * h_rnd * h_rnd) * (0.76 + 0.42 * lush) * (1.0 + 0.20 * (w_mul as f64 - 1.0));
                    let width_m = (0.056 + 0.028 * g_hash2(ix, iz, salt + 89)) as f32 * w_mul;
                    let dry_moist = ((moist + 0.35) / 0.85).clamp(0.0, 1.0) as f32;
                    // Natural clustered wildflowers (~14% of meadow & clearing tufts bear buttercups, daisies, or lavender!)
                    let fl_cluster = ((wx * 0.14).sin() * (wz * 0.13).cos() + 1.0) * 0.5;
                    let fl_rnd = g_hash2(ix, iz, salt + 131);
                    let fl_thresh = 0.94 - 0.14 * fl_cluster;
                    let flower_hue = if tf.forest < 0.60 && moist > -0.20 && fl_rnd > fl_thresh {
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
