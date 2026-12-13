//! Raw WebGL2 Render Pipeline (ZERO Three.js!).
//! Features:
//! - FrameUBO (std140, 52 floats) uploaded ONCE per frame
//! - R11F_G11F_B10F 32-bit HDR FBO (50% less TBDR bandwidth on iPhone!)
//! - Reversed-Z + automatic Forward-Z fallback for iOS Safari
//! - Front-to-Back Early-Z tile draw order
//! - Batched GPU Instancing (2 draw_elements_instanced calls total for ALL forest trees & 3D cities!)
//! - Low-res Volumetric Cumulus Cloud Pass + 1-tap toggle
//! - Hillaire 2020 Atmosphere LUTs + Single-Pass Direct AgX Tonemap

use std::collections::HashMap;
use seamoon_core::flight::FlightSim;
use seamoon_core::lod::{LodConfig, QuadTreeLod};
use seamoon_core::math::{DVec3, Mat4};
use seamoon_core::moon::{MOON_MAX_ELEV, R_MOON};
use seamoon_core::terrain::{MAX_ELEV, R_EARTH};
use seamoon_core::tiles::{build_moon_fallback_mesh, BodyKind, TileKey, TERRAIN_STRIDE_FLOATS};
use web_sys::{
    WebGl2RenderingContext as GL, WebGlBuffer, WebGlProgram, WebGlUniformLocation,
    WebGlVertexArrayObject,
};

use crate::atmosphere::AtmosphereLuts;
use crate::gl_utils::{
    bind_ubo_block, create_empty_vao, init_clip_control, link_program, probe_float_caps,
    update_f32_buffer_sub, upload_f32_buffer, upload_u16_buffer, FloatCaps, RgbaRenderTarget,
    SceneRenderTarget,
};
use crate::gpu_scatter::GpuScatterSystem;
use crate::gpu_tiles::GpuTileLayer;
use crate::shaders::{
    building_fs, clouds_fs, composite_fs, earth_fs, earth_vs, moon_fs, scatter_vs, sea_fs, sea_vs,
    sky_stars_fs, tree_fs, FULLSCREEN_TRI_VS,
};

pub struct RenderStats {
    pub earth_tiles: usize,
    pub earth_tris: usize,
    pub earth_max_lvl: u8,
    pub earth_resident: usize,
    pub earth_evicted: usize,
    pub sea_tiles: usize,
    pub sea_tris: usize,
    pub moon_tiles: usize,
    pub tree_inst: i32,
    pub bldg_inst: i32,
    pub draw_calls: usize,
    pub reversed_z: bool,
    pub r11f_hdr: bool,
    pub build_ms: f32,
    // Fine-grained per-stage timings (ms) & counts for local-only profiling
    pub atmo_ms: f32,
    pub earth_lod_ms: f32,
    pub sea_lod_ms: f32,
    pub moon_lod_ms: f32,
    pub scatter_ms: f32,
    pub draw_ms: f32,
    pub earth_built: usize,
    pub sea_built: usize,
    pub moon_built: usize,
    pub scatter_built: usize,
}

pub struct WebGlRenderer {
    pub gl: GL,
    pub reversed_z: bool,
    pub caps: FloatCaps,
    pub mobile: bool,
    pub quality: u8,
    pub clouds_enabled: bool,
    pub atmo_enabled: bool,

    scene_rt: SceneRenderTarget,
    cloud_rt: RgbaRenderTarget,
    atmo_luts: AtmosphereLuts,
    empty_vao: WebGlVertexArrayObject,
    frame_ubo: WebGlBuffer,
    ubo_data: [f32; 52],

    sky_prog: WebGlProgram,
    earth_prog: WebGlProgram,
    sea_prog: WebGlProgram,
    moon_prog: WebGlProgram,
    tree_prog: WebGlProgram,
    bldg_prog: WebGlProgram,
    cloud_prog: WebGlProgram,
    composite_prog: WebGlProgram,

    u_earth_center: Option<WebGlUniformLocation>,
    u_earth_scale: Option<WebGlUniformLocation>,
    u_sea_center: Option<WebGlUniformLocation>,
    u_moon_center: Option<WebGlUniformLocation>,
    u_moon_scale: Option<WebGlUniformLocation>,

    earth_lod: QuadTreeLod,
    sea_lod: QuadTreeLod,
    moon_lod: QuadTreeLod,

    earth_gpu: GpuTileLayer,
    sea_gpu: GpuTileLayer,
    moon_gpu: GpuTileLayer,
    earth_centers: HashMap<TileKey, DVec3>,
    scatter: GpuScatterSystem,

    moon_fb_vao: WebGlVertexArrayObject,
    _moon_fb_vbo: WebGlBuffer,
    _moon_fb_ibo: WebGlBuffer,
    moon_fb_count: i32,
}

impl WebGlRenderer {
    fn cloud_scale(mobile: bool, quality: u8) -> f32 {
        match (mobile, quality) {
            (true, 0) => 0.24,
            (true, 1) => 0.32,
            (true, _) => 0.42,
            (false, 0) => 0.30,
            (false, 1) => 0.42,
            (false, _) => 0.52,
        }
    }

    pub fn new(gl: GL, width: i32, height: i32, mobile: bool, force_forward_z: bool) -> Result<Self, String> {
        let reversed_z = init_clip_control(&gl, force_forward_z);
        let caps = probe_float_caps(&gl);
        let quality = if mobile { 0 } else { 1 };
        let empty_vao = create_empty_vao(&gl)?;
        let scene_rt = SceneRenderTarget::new(&gl, width, height, &caps)?;
        let cs = Self::cloud_scale(mobile, quality);
        let cloud_rt = RgbaRenderTarget::new(
            &gl,
            ((width as f32) * cs).max(64.0) as i32,
            ((height as f32) * cs).max(36.0) as i32,
            &caps,
        )?;
        let atmo_luts = AtmosphereLuts::new(&gl, &empty_vao, &caps, mobile)?;

        let e_vs = earth_vs();
        let sc_vs = scatter_vs();
        let sky_prog = link_program(&gl, FULLSCREEN_TRI_VS, &sky_stars_fs(), "sky_stars")?;
        let earth_prog = link_program(&gl, &e_vs, &earth_fs(), "earth")?;
        let sea_prog = link_program(&gl, &sea_vs(), &sea_fs(), "sea")?;
        let moon_prog = link_program(&gl, &e_vs, &moon_fs(), "moon")?;
        let tree_prog = link_program(&gl, &sc_vs, &tree_fs(), "trees")?;
        let bldg_prog = link_program(&gl, &sc_vs, &building_fs(), "buildings")?;
        let cloud_prog = link_program(&gl, FULLSCREEN_TRI_VS, &clouds_fs(), "clouds")?;
        let composite_prog = link_program(&gl, FULLSCREEN_TRI_VS, &composite_fs(), "composite")?;

        for p in [
            &sky_prog, &earth_prog, &sea_prog, &moon_prog, &tree_prog, &bldg_prog, &cloud_prog,
            &composite_prog,
        ] {
            bind_ubo_block(&gl, p, "FrameUBO", 0);
        }

        let set_samplers = |p: &WebGlProgram, list: &[(&str, i32)]| {
            gl.use_program(Some(p));
            for &(name, unit) in list {
                if let Some(loc) = gl.get_uniform_location(p, name) {
                    gl.uniform1i(Some(&loc), unit);
                }
            }
        };
        set_samplers(&earth_prog, &[("uTransmittanceLut", 0), ("uMultiScatterLut", 1), ("uSkyViewLut", 2)]);
        set_samplers(&sea_prog, &[("uTransmittanceLut", 0), ("uMultiScatterLut", 1), ("uSkyViewLut", 2)]);
        set_samplers(&tree_prog, &[("uTransmittanceLut", 0), ("uMultiScatterLut", 1)]);
        set_samplers(&bldg_prog, &[("uTransmittanceLut", 0), ("uMultiScatterLut", 1)]);
        set_samplers(&cloud_prog, &[("uTransmittanceLut", 0), ("uMultiScatterLut", 1), ("uDepthTex", 4)]);
        set_samplers(&composite_prog, &[
            ("uTransmittanceLut", 0),
            ("uMultiScatterLut", 1),
            ("uSkyViewLut", 2),
            ("uSceneColor", 3),
            ("uDepthTex", 4),
            ("uCloudTex", 5),
        ]);

        let u_earth_center = gl.get_uniform_location(&earth_prog, "uTileRelCenter");
        let u_earth_scale = gl.get_uniform_location(&earth_prog, "uTileScale");
        let u_sea_center = gl.get_uniform_location(&sea_prog, "uTileRelCenter");
        let u_moon_center = gl.get_uniform_location(&moon_prog, "uTileRelCenter");
        let u_moon_scale = gl.get_uniform_location(&moon_prog, "uTileScale");

        let frame_ubo = gl.create_buffer().ok_or("create_buffer FrameUBO failed")?;
        let ubo_data = [0.0f32; 52];
        upload_f32_buffer(&gl, GL::UNIFORM_BUFFER, &frame_ubo, &ubo_data, GL::DYNAMIC_DRAW);
        gl.bind_buffer_base(GL::UNIFORM_BUFFER, 0, Some(&frame_ubo));

        let (e_res, s_res, m_res) = if mobile { (21, 15, 21) } else { (29, 19, 25) };
        let earth_lod = QuadTreeLod::new(LodConfig {
            radius: R_EARTH,
            max_elev: MAX_ELEV,
            res: e_res,
            tau_px: if mobile { 10.0 } else { 5.0 },
            cap_px: if mobile { 1100.0 } else { 700.0 },
            max_level: 16,
            cache_limit: if mobile { 380 } else { 680 },
            build_budget_per_frame: if mobile { 8 } else { 14 },
        });
        let sea_lod = QuadTreeLod::new(LodConfig {
            radius: R_EARTH,
            max_elev: 50.0,
            res: s_res,
            tau_px: if mobile { 11.0 } else { 6.5 },
            cap_px: if mobile { 1300.0 } else { 850.0 },
            max_level: 13,
            cache_limit: if mobile { 200 } else { 340 },
            build_budget_per_frame: if mobile { 6 } else { 10 },
        });
        let moon_lod = QuadTreeLod::new(LodConfig {
            radius: R_MOON,
            max_elev: MOON_MAX_ELEV,
            res: m_res,
            tau_px: if mobile { 6.5 } else { 4.0 },
            cap_px: if mobile { 780.0 } else { 540.0 },
            max_level: 15,
            cache_limit: if mobile { 360 } else { 580 },
            build_budget_per_frame: if mobile { 10 } else { 14 },
        });

        let earth_gpu = GpuTileLayer::new(&gl, BodyKind::Earth, e_res)?;
        let sea_gpu = GpuTileLayer::new(&gl, BodyKind::Sea, s_res)?;
        let moon_gpu = GpuTileLayer::new(&gl, BodyKind::Moon, m_res)?;
        let scatter = GpuScatterSystem::new(&gl, mobile)?;

        let (fb_verts, fb_idx) = build_moon_fallback_mesh(20, 2600.0);
        let moon_fb_vao = gl.create_vertex_array().ok_or("moon_fb vao failed")?;
        let moon_fb_vbo = gl.create_buffer().ok_or("moon_fb vbo failed")?;
        let moon_fb_ibo = gl.create_buffer().ok_or("moon_fb ibo failed")?;
        gl.bind_vertex_array(Some(&moon_fb_vao));
        upload_f32_buffer(&gl, GL::ARRAY_BUFFER, &moon_fb_vbo, &fb_verts, GL::STATIC_DRAW);
        upload_u16_buffer(&gl, GL::ELEMENT_ARRAY_BUFFER, &moon_fb_ibo, &fb_idx, GL::STATIC_DRAW);
        let stride = (TERRAIN_STRIDE_FLOATS * 4) as i32;
        gl.enable_vertex_attrib_array(0);
        gl.vertex_attrib_pointer_with_i32(0, 3, GL::FLOAT, false, stride, 0);
        gl.enable_vertex_attrib_array(1);
        gl.vertex_attrib_pointer_with_i32(1, 3, GL::FLOAT, false, stride, 12);
        gl.enable_vertex_attrib_array(2);
        gl.vertex_attrib_pointer_with_i32(2, 3, GL::FLOAT, false, stride, 24);
        gl.enable_vertex_attrib_array(3);
        gl.vertex_attrib_pointer_with_i32(3, 4, GL::FLOAT, false, stride, 36);
        gl.enable_vertex_attrib_array(4);
        gl.vertex_attrib_pointer_with_i32(4, 4, GL::FLOAT, false, stride, 52);
        gl.bind_vertex_array(None);

        let mut r = Self {
            gl,
            reversed_z,
            caps,
            mobile,
            quality,
            clouds_enabled: true,
            atmo_enabled: true,
            scene_rt,
            cloud_rt,
            atmo_luts,
            empty_vao,
            frame_ubo,
            ubo_data,
            sky_prog,
            earth_prog,
            sea_prog,
            moon_prog,
            tree_prog,
            bldg_prog,
            cloud_prog,
            composite_prog,
            u_earth_center,
            u_earth_scale,
            u_sea_center,
            u_moon_center,
            u_moon_scale,
            earth_lod,
            sea_lod,
            moon_lod,
            earth_gpu,
            sea_gpu,
            moon_gpu,
            earth_centers: HashMap::with_capacity(256),
            scatter,
            moon_fb_vao,
            _moon_fb_vbo: moon_fb_vbo,
            _moon_fb_ibo: moon_fb_ibo,
            moon_fb_count: fb_idx.len() as i32,
        };
        r.preseed_roots()?;
        Ok(r)
    }

    fn preseed_roots(&mut self) -> Result<(), String> {
        for face in 0..6u8 {
            let k = TileKey { face, level: 0, ix: 0, iy: 0 };
            self.earth_gpu.build_and_upload(&self.gl, k)?;
            if let Some(t) = self.earth_gpu.tiles.get(&k) {
                self.earth_centers.insert(k, t.center);
            }
            self.earth_lod.mark_resident(k);
            self.sea_gpu.build_and_upload(&self.gl, k)?;
            self.sea_lod.mark_resident(k);
            self.moon_gpu.build_and_upload(&self.gl, k)?;
            self.moon_lod.mark_resident(k);
        }
        Ok(())
    }

    pub fn resize(&mut self, width: i32, height: i32) -> Result<(), String> {
        let w = width.max(1);
        let h = height.max(1);
        if self.scene_rt.width == w && self.scene_rt.height == h {
            return Ok(());
        }
        self.scene_rt.dispose(&self.gl);
        self.scene_rt = SceneRenderTarget::new(&self.gl, w, h, &self.caps)?;
        self.rebuild_cloud_rt()?;
        Ok(())
    }

    fn rebuild_cloud_rt(&mut self) -> Result<(), String> {
        let cs = Self::cloud_scale(self.mobile, self.quality);
        let cw = ((self.scene_rt.width as f32) * cs).max(64.0) as i32;
        let ch = ((self.scene_rt.height as f32) * cs).max(36.0) as i32;
        if self.cloud_rt.width == cw && self.cloud_rt.height == ch {
            return Ok(());
        }
        self.cloud_rt.dispose(&self.gl);
        self.cloud_rt = RgbaRenderTarget::new(&self.gl, cw, ch, &self.caps)?;
        Ok(())
    }

    pub fn set_quality(&mut self, q: u8) {
        self.quality = q.min(2);
        match (self.mobile, self.quality) {
            (true, 0) => { self.earth_lod.cfg.cap_px = 1150.0; self.earth_lod.cfg.tau_px = 10.5; self.sea_lod.cfg.cap_px = 1350.0; }
            (true, 1) => { self.earth_lod.cfg.cap_px = 900.0; self.earth_lod.cfg.tau_px = 7.5; self.sea_lod.cfg.cap_px = 1060.0; }
            (true, _) => { self.earth_lod.cfg.cap_px = 700.0; self.earth_lod.cfg.tau_px = 5.5; self.sea_lod.cfg.cap_px = 860.0; }
            (false, 0) => { self.earth_lod.cfg.cap_px = 980.0; self.earth_lod.cfg.tau_px = 8.0; self.sea_lod.cfg.cap_px = 1120.0; }
            (false, 1) => { self.earth_lod.cfg.cap_px = 700.0; self.earth_lod.cfg.tau_px = 5.0; self.sea_lod.cfg.cap_px = 850.0; }
            (false, _) => { self.earth_lod.cfg.cap_px = 520.0; self.earth_lod.cfg.tau_px = 3.5; self.sea_lod.cfg.cap_px = 680.0; }
        }
        let _ = self.rebuild_cloud_rt();
    }

    pub fn render(&mut self, sim: &FlightSim) -> Result<RenderStats, String> {
        let gl = &self.gl;
        let w = self.scene_rt.width;
        let h = self.scene_rt.height;
        let aspect = (w as f64) / (h as f64).max(1.0);
        let fov_y = 60.0f64.to_radians();

        let cam_rel = sim.cam_rel();
        let right = sim.cam_right();
        let cam_up = sim.cam_up();
        let fwd = sim.cam_fwd();
        let earth_up = sim.cam_abs.normalize();
        let earth_alt_km = ((sim.cam_abs.len() - R_EARTH) * 0.001) as f32;
        let sun_dir = sim.sun_dir();
        let sun_intensity = 22.0f32;

        // 1. Refresh Sky-View LUT when inside Earth's atmosphere
        let t_atmo0 = js_sys::Date::now();
        self.atmo_luts.update_skyview(
            gl,
            &self.empty_vao,
            earth_alt_km,
            earth_up.dot(sun_dir) as f32,
            sun_intensity,
        );
        let atmo_ms = (js_sys::Date::now() - t_atmo0) as f32;

        // 2. Update QuadTree LOD & build missing tiles within ONE unified frame-time budget!
        // During high-speed Voyage takeoff, keep per-frame builds ultra-lean (no 16-tile stutter bursts on iPhone!).
        let t0 = js_sys::Date::now();
        let in_voyage = sim.mode == seamoon_core::flight::FlightMode::Voyage;
        let build_budget_ms = match (self.mobile, in_voyage) {
            (true, true) => 2.2,
            (true, false) => 3.5,
            (false, true) => 4.5,
            (false, false) => 7.5,
        };
        let max_earth_builds = match (self.mobile, in_voyage) {
            (true, true) => 2,
            (true, false) => 4,
            (false, true) => 4,
            (false, false) => 10,
        };
        let max_sea_builds = match (self.mobile, in_voyage) {
            (true, true) => 1,
            (true, false) => 3,
            (false, true) => 2,
            (false, false) => 6,
        };

        let cam_moon = sim.cam_abs.sub(sim.moon_center);
        let moon_alt_km = ((cam_moon.len() - R_MOON) * 0.001) as f32;
        let near_moon = sim.on_moon || cam_moon.len() < 18.0e6;

        let mut moon_built = 0usize;
        let t_m0 = js_sys::Date::now();
        let moon_plan = if cam_moon.len() < 80.0e6 {
            let mp = self.moon_lod.update(cam_moon, right, cam_up, fwd, fov_y, aspect, h as f64);
            self.moon_gpu.evict(gl, &mp.evicted);
            for (idx, &(k, _)) in mp.build_queue.iter().enumerate() {
                if idx >= max_earth_builds || (idx > 0 && (js_sys::Date::now() - t0) >= build_budget_ms) {
                    break;
                }
                self.moon_gpu.build_and_upload(gl, k)?;
                self.moon_lod.mark_resident(k);
                moon_built += 1;
            }
            Some(mp)
        } else {
            None
        };
        let moon_lod_ms = (js_sys::Date::now() - t_m0) as f32;

        let mut earth_built = 0usize;
        let t_e0 = js_sys::Date::now();
        let earth_plan = self.earth_lod.update(sim.cam_abs, right, cam_up, fwd, fov_y, aspect, h as f64);
        self.earth_gpu.evict(gl, &earth_plan.evicted);
        for k in &earth_plan.evicted {
            self.earth_centers.remove(k);
        }
        if !near_moon {
            for (idx, &(k, _)) in earth_plan.build_queue.iter().enumerate() {
                if idx >= max_earth_builds || (idx > 0 && (js_sys::Date::now() - t0) >= build_budget_ms) {
                    break;
                }
                self.earth_gpu.build_and_upload(gl, k)?;
                if let Some(t) = self.earth_gpu.tiles.get(&k) {
                    self.earth_centers.insert(k, t.center);
                }
                self.earth_lod.mark_resident(k);
                earth_built += 1;
            }
        }
        let earth_lod_ms = (js_sys::Date::now() - t_e0) as f32;

        let mut sea_built = 0usize;
        let t_s0 = js_sys::Date::now();
        let sea_plan = self.sea_lod.update(sim.cam_abs, right, cam_up, fwd, fov_y, aspect, h as f64);
        self.sea_gpu.evict(gl, &sea_plan.evicted);
        if !near_moon && earth_alt_km < 140.0 {
            let min_sea_guaranteed = if in_voyage { 1 } else { 2 };
            for (idx, &(k, _)) in sea_plan.build_queue.iter().enumerate() {
                // Guarantee at least 1-2 sea tiles per frame so ocean NEVER starves behind Earth LOD refinement!
                if idx >= max_sea_builds || (idx >= min_sea_guaranteed && (js_sys::Date::now() - t0) >= build_budget_ms) {
                    break;
                }
                self.sea_gpu.build_and_upload(gl, k)?;
                self.sea_lod.mark_resident(k);
                sea_built += 1;
            }
        }
        let sea_lod_ms = (js_sys::Date::now() - t_s0) as f32;

        // Pack batched instanced Forest Trees & 3D Procedural Cities anchored to canonical L13 cells!
        // Skip generating NEW scatter cells during high-speed Voyage takeoff, but always allow fast streaming
        // when cruising/hovering near Earth so cities & forests appear immediately!
        let t_sc0 = js_sys::Date::now();
        let allow_new_scatter = !in_voyage && (js_sys::Date::now() - t0) < build_budget_ms + 3.0;
        let scatter_built = if !sim.on_moon && earth_alt_km < 16.0 {
            self.scatter.prepare_frame(
                gl,
                &earth_plan.draw_list,
                sim.cam_abs,
                sim.origin,
                self.quality,
                allow_new_scatter,
            )
        } else {
            self.scatter.trees.begin_frame();
            self.scatter.buildings.begin_frame();
            0
        };
        let scatter_ms = (js_sys::Date::now() - t_sc0) as f32;
        let build_ms = (js_sys::Date::now() - t0) as f32;
        let t_draw0 = js_sys::Date::now();

        // 3. Upload FrameUBO ONCE (52 floats = 208 bytes, separate cam_up & planet_up!)
        // In Forward-Z (iOS Safari without EXT_clip_control), tighten near/far dynamically so
        // Earth terrain + ocean get ~120x better depth precision and ZERO Z-fighting or sky clipping!
        let (eff_near, eff_far) = if self.reversed_z {
            (sim.near_plane, sim.far_plane)
        } else {
            let n = (sim.agl_m.abs() * 0.14).clamp(1.0, 50_000.0);
            let f = if !sim.on_moon && earth_alt_km < 500.0 {
                (earth_alt_km as f64 * 1000.0 + 4_500_000.0).max(2_500_000.0)
            } else if sim.on_moon && moon_alt_km < 500.0 {
                (moon_alt_km as f64 * 1000.0 + 3_500_000.0).max(2_000_000.0)
            } else {
                sim.far_plane
            };
            (n, f)
        };
        let view = Mat4::view_from_basis(cam_rel, right, cam_up, fwd);
        let proj = Mat4::perspective(fov_y, aspect, eff_near, eff_far, self.reversed_z);
        let vp = proj.mul(view);

        // CRITICAL: Use Moon-centered origin_mod when on/near the Moon so lunar surface micro-textures
        // stay 100% locked to the Moon instead of streaming at 1,022 m/s lunar orbital velocity!
        let origin_ref = if sim.on_moon {
            sim.origin.sub(sim.moon_center)
        } else {
            sim.origin
        };
        let origin_mod = [
            (origin_ref.x.rem_euclid(4096.0)) as f32,
            (origin_ref.y.rem_euclid(4096.0)) as f32,
            (origin_ref.z.rem_euclid(4096.0)) as f32,
        ];
        let underwater_depth = if !sim.on_moon && sim.altitude_m < 0.0 {
            (-sim.altitude_m) as f32
        } else {
            0.0
        };
        let use_mobile_shader = if self.mobile && self.quality < 2 { 1.0 } else { 0.0 };

        self.ubo_data[0..16].copy_from_slice(&vp.0);
        self.ubo_data[16..20].copy_from_slice(&[cam_rel.x as f32, cam_rel.y as f32, cam_rel.z as f32, earth_alt_km]);
        self.ubo_data[20..24].copy_from_slice(&[earth_up.x as f32, earth_up.y as f32, earth_up.z as f32, sim.sim_time as f32]);
        self.ubo_data[24..28].copy_from_slice(&[fwd.x as f32, fwd.y as f32, fwd.z as f32, (fov_y * 0.5).tan() as f32]);
        self.ubo_data[28..32].copy_from_slice(&[right.x as f32, right.y as f32, right.z as f32, aspect as f32]);
        let scatter_max_dist = GpuScatterSystem::max_scatter_dist(self.mobile, self.quality) as f32;
        self.ubo_data[32..36].copy_from_slice(&[cam_up.x as f32, cam_up.y as f32, cam_up.z as f32, scatter_max_dist]);
        self.ubo_data[36..40].copy_from_slice(&[sun_dir.x as f32, sun_dir.y as f32, sun_dir.z as f32, sun_intensity]);
        self.ubo_data[40..44].copy_from_slice(&[origin_mod[0], origin_mod[1], origin_mod[2], use_mobile_shader]);
        self.ubo_data[44..48].copy_from_slice(&[eff_near as f32, eff_far as f32, if self.reversed_z { 1.0 } else { 0.0 }, h as f32]);
        self.ubo_data[48..52].copy_from_slice(&[
            if self.atmo_enabled { 1.0 } else { 0.0 },
            if self.clouds_enabled { 1.0 } else { 0.0 },
            underwater_depth,
            1.0,
        ]);
        update_f32_buffer_sub(gl, GL::UNIFORM_BUFFER, &self.frame_ubo, &self.ubo_data);

        // CRITICAL: Unbind scene_rt & cloud_rt textures from units 3, 4, 5 BEFORE binding scene_rt.fbo!
        // Prevents WebGL2 / Metal ANGLE texture-FBO feedback loops that cause flickering/missing ground on iOS!
        gl.active_texture(GL::TEXTURE3);
        gl.bind_texture(GL::TEXTURE_2D, None);
        gl.active_texture(GL::TEXTURE4);
        gl.bind_texture(GL::TEXTURE_2D, None);
        gl.active_texture(GL::TEXTURE5);
        gl.bind_texture(GL::TEXTURE_2D, None);

        gl.active_texture(GL::TEXTURE0);
        gl.bind_texture(GL::TEXTURE_2D, Some(&self.atmo_luts.transmittance.color_tex));
        gl.active_texture(GL::TEXTURE1);
        gl.bind_texture(GL::TEXTURE_2D, Some(&self.atmo_luts.multiscatter.color_tex));
        gl.active_texture(GL::TEXTURE2);
        gl.bind_texture(GL::TEXTURE_2D, Some(&self.atmo_luts.skyview.color_tex));

        // 4. Scene Pass -> R11F_G11F_B10F HDR + Depth32F FBO
        gl.bind_framebuffer(GL::FRAMEBUFFER, Some(&self.scene_rt.fbo));
        gl.viewport(0, 0, w, h);
        gl.clear_color(0.0, 0.0, 0.0, 1.0);
        gl.clear_depth(if self.reversed_z { 0.0 } else { 1.0 });
        gl.depth_mask(true);
        gl.clear(GL::COLOR_BUFFER_BIT | GL::DEPTH_BUFFER_BIT);

        let mut draw_calls = 0usize;

        // 4a. Starfield + Sun Disc background
        gl.disable(GL::DEPTH_TEST);
        gl.depth_mask(false);
        gl.disable(GL::CULL_FACE);
        gl.use_program(Some(&self.sky_prog));
        gl.bind_vertex_array(Some(&self.empty_vao));
        gl.draw_arrays(GL::TRIANGLES, 0, 3);
        draw_calls += 1;

        gl.enable(GL::DEPTH_TEST);
        gl.depth_mask(true);
        gl.depth_func(if self.reversed_z { GL::GREATER } else { GL::LESS });
        gl.enable(GL::CULL_FACE);
        gl.cull_face(GL::BACK);

        // 4b. Earth Terrain Tiles (front-to-back! Pull distant Earth inside Forward-Z far plane when on Moon!)
        gl.use_program(Some(&self.earth_prog));
        let earth_dist = sim.origin.len();
        let earth_scale = if !self.reversed_z && sim.on_moon && earth_dist > eff_far * 0.45 {
            (eff_far * 0.78) / earth_dist
        } else {
            1.0
        };
        gl.uniform1f(self.u_earth_scale.as_ref(), earth_scale as f32);
        let mut earth_drawn = 0usize;
        for &(key, _) in &earth_plan.draw_list {
            if let Some(tile) = self.earth_gpu.tiles.get(&key) {
                if !tile.drawable { continue; }
                let rel = tile.center.sub(sim.origin).scale(earth_scale);
                gl.uniform3f(self.u_earth_center.as_ref(), rel.x as f32, rel.y as f32, rel.z as f32);
                gl.bind_vertex_array(Some(&tile.vao));
                gl.draw_elements_with_i32(GL::TRIANGLES, self.earth_gpu.index_count, GL::UNSIGNED_SHORT, 0);
                earth_drawn += 1;
                draw_calls += 1;
            }
        }

        // 4c. Batched GPU Instanced Forest Trees (1 single draw call for ALL trees!)
        if self.scatter.trees.inst_count > 0 {
            gl.disable(GL::CULL_FACE);
            gl.use_program(Some(&self.tree_prog));
            gl.bind_vertex_array(Some(&self.scatter.trees.vao));
            gl.draw_elements_instanced_with_i32(
                GL::TRIANGLES,
                self.scatter.trees.index_count,
                GL::UNSIGNED_SHORT,
                0,
                self.scatter.trees.inst_count,
            );
            draw_calls += 1;
            gl.enable(GL::CULL_FACE);
        }

        // 4d. Batched GPU Instanced 3D Procedural Cities (1 single draw call for ALL buildings!)
        if self.scatter.buildings.inst_count > 0 {
            gl.use_program(Some(&self.bldg_prog));
            gl.bind_vertex_array(Some(&self.scatter.buildings.vao));
            gl.draw_elements_instanced_with_i32(
                GL::TRIANGLES,
                self.scatter.buildings.index_count,
                GL::UNSIGNED_SHORT,
                0,
                self.scatter.buildings.inst_count,
            );
            draw_calls += 1;
        }

        // 4e. Spherical Ocean Tiles (skip from high orbit >140 km where earth_fs renders smooth orbital ocean + sun glint + clouds with ZERO mesh sagitta grid!)
        let mut sea_drawn = 0usize;
        if !sim.on_moon && earth_alt_km < 140.0 {
            if underwater_depth > 0.0 {
                gl.disable(GL::CULL_FACE);
            }
            gl.use_program(Some(&self.sea_prog));
            for &(key, _) in &sea_plan.draw_list {
                if let Some(tile) = self.sea_gpu.tiles.get(&key) {
                    if !tile.drawable { continue; }
                    let rel = tile.center.sub(sim.origin);
                    gl.uniform3f(self.u_sea_center.as_ref(), rel.x as f32, rel.y as f32, rel.z as f32);
                    gl.bind_vertex_array(Some(&tile.vao));
                    gl.draw_elements_with_i32(GL::TRIANGLES, self.sea_gpu.index_count, GL::UNSIGNED_SHORT, 0);
                    sea_drawn += 1;
                    draw_calls += 1;
                }
            }
            gl.enable(GL::CULL_FACE);
        }

        // 4f. Moon (high-detail tiles near Moon + global fallback sphere)
        gl.use_program(Some(&self.moon_prog));
        gl.uniform1f(self.u_moon_scale.as_ref(), 1.0);
        let mut moon_drawn = 0usize;
        if let Some(mp) = &moon_plan {
            for &(key, _) in &mp.draw_list {
                if let Some(tile) = self.moon_gpu.tiles.get(&key) {
                    if !tile.drawable { continue; }
                    let rel = sim.moon_center.add(tile.center).sub(sim.origin);
                    gl.uniform3f(self.u_moon_center.as_ref(), rel.x as f32, rel.y as f32, rel.z as f32);
                    gl.bind_vertex_array(Some(&tile.vao));
                    gl.draw_elements_with_i32(GL::TRIANGLES, self.moon_gpu.index_count, GL::UNSIGNED_SHORT, 0);
                    moon_drawn += 1;
                    draw_calls += 1;
                }
            }
        }
        // Draw coarse fallback Moon sphere ONLY from space/Earth (>50 km alt) so it never z-fights near surface!
        if moon_alt_km > 50.0 || moon_drawn == 0 {
            let moon_rel = sim.moon_center.sub(sim.origin);
            let moon_rel_dist = moon_rel.len();
            if !self.reversed_z && moon_rel_dist > eff_far * 0.45 {
                let target_d = eff_far * 0.78;
                let sc = target_d / moon_rel_dist;
                let scaled = moon_rel.scale(sc);
                gl.uniform1f(self.u_moon_scale.as_ref(), sc as f32);
                gl.uniform3f(self.u_moon_center.as_ref(), scaled.x as f32, scaled.y as f32, scaled.z as f32);
            } else {
                gl.uniform1f(self.u_moon_scale.as_ref(), 1.0);
                gl.uniform3f(self.u_moon_center.as_ref(), moon_rel.x as f32, moon_rel.y as f32, moon_rel.z as f32);
            }
            gl.bind_vertex_array(Some(&self.moon_fb_vao));
            gl.draw_elements_with_i32(GL::TRIANGLES, self.moon_fb_count, GL::UNSIGNED_SHORT, 0);
            draw_calls += 1;
        }

        // 5. Low-Res Volumetric Cumulus Cloud Pass (skipped completely when clouds OFF or in space!)
        gl.disable(GL::DEPTH_TEST);
        gl.depth_mask(false);
        gl.disable(GL::CULL_FACE);
        gl.active_texture(GL::TEXTURE4);
        gl.bind_texture(GL::TEXTURE_2D, Some(&self.scene_rt.depth_tex));

        if self.clouds_enabled && earth_alt_km < 65.0 && underwater_depth < 0.45 {
            gl.bind_framebuffer(GL::FRAMEBUFFER, Some(&self.cloud_rt.fbo));
            gl.viewport(0, 0, self.cloud_rt.width, self.cloud_rt.height);
            gl.use_program(Some(&self.cloud_prog));
            gl.bind_vertex_array(Some(&self.empty_vao));
            gl.draw_arrays(GL::TRIANGLES, 0, 3);
            draw_calls += 1;
        }

        // 6. Single-Pass Direct-to-Screen Composite + Atmosphere + Clouds + Underwater + Filmic AgX!
        gl.bind_framebuffer(GL::FRAMEBUFFER, None);
        gl.viewport(0, 0, w, h);
        gl.use_program(Some(&self.composite_prog));
        gl.active_texture(GL::TEXTURE3);
        gl.bind_texture(GL::TEXTURE_2D, Some(&self.scene_rt.color_tex));
        gl.active_texture(GL::TEXTURE5);
        gl.bind_texture(GL::TEXTURE_2D, Some(&self.cloud_rt.color_tex));
        gl.bind_vertex_array(Some(&self.empty_vao));
        gl.draw_arrays(GL::TRIANGLES, 0, 3);
        draw_calls += 1;

        // Explicitly unbind FBO textures at frame end so next frame NEVER sees a feedback loop!
        gl.active_texture(GL::TEXTURE3);
        gl.bind_texture(GL::TEXTURE_2D, None);
        gl.active_texture(GL::TEXTURE4);
        gl.bind_texture(GL::TEXTURE_2D, None);
        gl.active_texture(GL::TEXTURE5);
        gl.bind_texture(GL::TEXTURE_2D, None);

        let draw_ms = (js_sys::Date::now() - t_draw0) as f32;

        Ok(RenderStats {
            earth_tiles: earth_drawn,
            earth_tris: earth_drawn * ((self.earth_gpu.index_count as usize) / 3),
            earth_max_lvl: earth_plan.max_drawn_level,
            earth_resident: earth_plan.resident_count,
            earth_evicted: earth_plan.evicted.len(),
            sea_tiles: sea_drawn,
            sea_tris: sea_drawn * ((self.sea_gpu.index_count as usize) / 3),
            moon_tiles: moon_drawn,
            tree_inst: self.scatter.trees.inst_count,
            bldg_inst: self.scatter.buildings.inst_count,
            draw_calls,
            reversed_z: self.reversed_z,
            r11f_hdr: self.scene_rt.uses_r11f,
            build_ms,
            atmo_ms,
            earth_lod_ms,
            sea_lod_ms,
            moon_lod_ms,
            scatter_ms,
            draw_ms,
            earth_built,
            sea_built,
            moon_built,
            scatter_built,
        })
    }
}
