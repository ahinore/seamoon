//! Raw WebGL2 Render Pipeline (ZERO Three.js!).
//! Features:
//! - FrameUBO (std140, 52 floats) uploaded ONCE per frame
//! - R11F_G11F_B10F 32-bit HDR FBO (50% less TBDR bandwidth on iPhone!)
//! - Reversed-Z + automatic Forward-Z fallback for iOS Safari
//! - Front-to-Back Early-Z tile draw order
//! - Batched GPU Instancing (2 draw_elements_instanced calls total for ALL forest trees & 3D cities!)
//! - Low-res Volumetric Cumulus Cloud Pass + 1-tap toggle
//! - Hillaire 2020 Atmosphere LUTs + Single-Pass Direct AgX Tonemap

use seamoon_core::cabin::{Carrier, RideId};
use seamoon_core::quick::HashMap;
use seamoon_core::flight::FlightSim;
use seamoon_core::lod::{LodConfig, QuadTreeLod};
use seamoon_core::math::{DVec3, Mat4};
use seamoon_core::moon::{MOON_MAX_ELEV, R_MOON};
use seamoon_core::road_net::SurfaceHit;
use seamoon_core::terrain::{MAX_ELEV, R_EARTH};
use seamoon_core::tiles::{build_moon_fallback_mesh, BodyKind, TileKey, TERRAIN_STRIDE_FLOATS};
use web_sys::{
    WebGl2RenderingContext as GL, WebGlBuffer, WebGlProgram, WebGlTexture, WebGlUniformLocation,
    WebGlVertexArrayObject,
};

use crate::atmosphere::AtmosphereLuts;
use crate::dust::DustParticleSystem;
use crate::gpu_sea::GpuSea;
use crate::gl_utils::{
    build_sign_atlas,
    bind_ubo_block, create_empty_vao, init_clip_control, link_program, probe_float_caps,
    update_f32_buffer_sub, upload_f32_buffer, upload_u16_buffer, ColorRenderTarget, FloatCaps,
    LdrRenderTarget, RgbaRenderTarget, SceneRenderTarget,
};
use crate::jobs::{JobKind, JobQueue};
use seamoon_core::jobs::{decode_cell, decode_tile};
use crate::gpu_scatter::{CellLayer, GpuScatterSystem, HeroPart, ViewCull};
use crate::gpu_tiles::GpuTileLayer;
use crate::grass::GpuGrassField;
use crate::grass_far::FarGrass;
use crate::towns::Towns;
use crate::shaders::{
    aerial_fs,
    actor_fs, actor_vs, bloom_down_fs, bloom_up_fs, building_fs, clouds_fs, composite_fs, dust_fs,
    dust_vs, earth_fs, earth_vs, grass_fs, grass_vs, hero_bldg_vs, hero_glass_fs, moon_fs,
    present_sharpen_fs, prop_fs, prop_vs, road_fs, road_vs, sea_fs, sea_vs, sky_stars_fs, taa_fs,
    voxel_bldg_vs, FULLSCREEN_TRI_VS,
};
use crate::shadows::ShadowCascades;

/// Adaptive Frame-Time Governor inspired by `mote`'s `governor.ts`:
/// paces per-frame tile builds to fit remaining frame headroom without EVER blurring target LOD!
struct FrameGovernor {
    beat_ms: f64,
    rest_ms_ema: f64,
    ms_per_tile: f64,
    last_frame_ts: f64,
    settled_samples: u32,
}

impl FrameGovernor {
    fn new(mobile: bool) -> Self {
        Self {
            beat_ms: 16.67,
            rest_ms_ema: if mobile { 9.0 } else { 5.5 },
            ms_per_tile: if mobile { 1.15 } else { 0.65 },
            last_frame_ts: 0.0,
            settled_samples: 0,
        }
    }

    fn begin_frame(&mut self, now_ms: f64) {
        if self.last_frame_ts > 0.0 {
            let dt = now_ms - self.last_frame_ts;
            if dt > 4.0 && dt < 90.0 {
                // Smoothly track display beat (clamped to 60..120 Hz range for soft target)
                let clamped = dt.clamp(8.3, 33.3);
                self.beat_ms = self.beat_ms * 0.96 + clamped * 0.04;
            }
        }
        self.last_frame_ts = now_ms;
    }

    fn budget(&self, mobile: bool, in_voyage: bool, late_visible: bool) -> (f64, usize, usize) {
        let soft_target = (self.beat_ms * 0.85).clamp(11.0, 15.0);
        let room = (soft_target - self.rest_ms_ema).max(0.0);
        let min_seen = match (mobile, in_voyage) {
            (true, true) => 2.2,
            (true, false) => if late_visible { 3.2 } else { 1.8 },
            (false, true) => 4.2,
            (false, false) => if late_visible { 5.5 } else { 2.8 },
        };
        let cap_ms = match (mobile, in_voyage) {
            (true, true) => 2.6,
            (true, false) => 5.5,
            (false, true) => 5.0,
            (false, false) => 9.0,
        };
        let budget_ms = room.max(min_seen).min(cap_ms);
        let est_tiles = ((budget_ms / self.ms_per_tile.max(0.15)).round() as usize).clamp(1, 14);
        let max_earth = if in_voyage { est_tiles.min(if mobile { 2 } else { 4 }) } else { est_tiles.min(if mobile { 5 } else { 12 }) };
        let max_sea = if in_voyage { if mobile { 1 } else { 2 } } else { (max_earth / 2).clamp(2, 6) };
        (budget_ms, max_earth, max_sea)
    }

    fn end_frame(&mut self, total_cpu_ms: f64, build_ms: f64, tiles_built: usize) {
        let rest = (total_cpu_ms - build_ms).max(0.5);
        self.rest_ms_ema = self.rest_ms_ema * 0.90 + rest * 0.10;
        if tiles_built > 0 && build_ms > 0.15 {
            self.settled_samples = self.settled_samples.saturating_add(1);
            if self.settled_samples > 12 {
                let sample = (build_ms / (tiles_built as f64)).clamp(0.15, 3.5);
                self.ms_per_tile = self.ms_per_tile * 0.92 + sample * 0.08;
            }
        }
    }
}

fn halton(mut index: u32, base: u32) -> f32 {
    let mut f = 1.0f32;
    let mut r = 0.0f32;
    while index > 0 {
        f /= base as f32;
        r += f * ((index % base) as f32);
        index /= base;
    }
    r
}

pub const FOV_Y: f64 = std::f64::consts::FRAC_PI_3;

pub struct RenderStats {
    /// Everything is built where an automatic flight is heading.
    pub goal_ready: bool,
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
    pub accept_ms: f32,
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

/// A program for the ground, and where it wants what.
struct EarthLook {
    tread: Option<WebGlUniformLocation>,
    mesh: Option<WebGlUniformLocation>,
    prog: WebGlProgram,
    patch: Option<WebGlUniformLocation>,
    center: Option<WebGlUniformLocation>,
    fine: Option<WebGlUniformLocation>,
    scale: Option<WebGlUniformLocation>,
    morph: Option<WebGlUniformLocation>,
    towns: [Option<WebGlUniformLocation>; 3],
}

pub struct WebGlRenderer {
    pub gl: GL,
    pub reversed_z: bool,
    pub caps: FloatCaps,
    pub mobile: bool,
    pub quality: u8,
    pub clouds_enabled: bool,
    pub atmo_enabled: bool,
    pub taa_enabled: bool,

    scene_rt: SceneRenderTarget,
    cloud_rt: RgbaRenderTarget,
    bloom_rt: [ColorRenderTarget; 4],
    post_rt: LdrRenderTarget,
    taa_hist: [LdrRenderTarget; 2],
    taa_flip: usize,
    taa_frame: u32,
    taa_reset: bool,
    prev_vp: Mat4,
    prev_origin: DVec3,
    prev_cam_abs: DVec3,

    shadows: ShadowCascades,
    governor: FrameGovernor,
    atmo_luts: AtmosphereLuts,
    empty_vao: WebGlVertexArrayObject,
    frame_ubo: WebGlBuffer,
    ubo_data: [f32; 72],
    /// Aerial-perspective froxel atlas: 16 depth slices of 64x48, in-scatter below / transmittance above.
    ap_rt: RgbaRenderTarget,
    ap_prog: WebGlProgram,
    sign_atlas: WebGlTexture,
    u_road_offset: Option<WebGlUniformLocation>,
    u_prop_offset: Option<WebGlUniformLocation>,
    city_light_ubo: WebGlBuffer,
    city_light_ubo_data: [f32; 132],

    sky_prog: WebGlProgram,
    /// For the ground close by and far away.
    earth: [EarthLook; 3],
    pub sea: SeaPass,
    moon_prog: WebGlProgram,
    bldg_prog: WebGlProgram,
    hero_bldg_prog: WebGlProgram,
    hero_glass_prog: WebGlProgram,
    road_prog: WebGlProgram,
    prop_prog: WebGlProgram,
    item_prog: WebGlProgram,
    wild_prog: WebGlProgram,
    u_wild_moon: Option<WebGlUniformLocation>,
    u_wild_reach: Option<WebGlUniformLocation>,
    pub wild: crate::gpu_wild::Wild,
    creature_prog: WebGlProgram,
    creature_at: crate::gpu_creatures::Slots,
    critter_prog: WebGlProgram,
    critter_at: crate::gpu_creatures::Slots,
    pub nature: crate::nature::Nature,
    falls: crate::falls::Falls,
    river: crate::gpu_river::GpuRiver,
    tread: crate::gpu_tread::GpuTread,
    pub stars: crate::gpu_stars::GpuStars,
    u_sky_glow: Option<WebGlUniformLocation>,
    simple_rivers: bool,
    space: crate::gpu_space::GpuSpace,
    u_mist: Option<WebGlUniformLocation>,
    u_sky_show: Option<WebGlUniformLocation>,
    u_item_fade: Option<WebGlUniformLocation>,
    pub structures: crate::gpu_structures::GpuStructures,
    actor_prog: WebGlProgram,
    /// Clear panes of vehicles.
    pane_prog: Option<WebGlProgram>,
    people_prog: WebGlProgram,
    dust_prog: WebGlProgram,
    grass_prog: WebGlProgram,
    cloud_prog: WebGlProgram,
    bloom_down_prog: WebGlProgram,
    bloom_up_prog: WebGlProgram,
    composite_prog: WebGlProgram,
    taa_prog: WebGlProgram,
    present_prog: WebGlProgram,

    u_moon_center: Option<WebGlUniformLocation>,
    u_moon_scale: Option<WebGlUniformLocation>,
    u_moon_morph: Option<WebGlUniformLocation>,
    /// Photographs of the 3D trees: surface and normal atlas.
    trees: crate::gpu_trees::Trees,
    /// Trees near the eye as splats, on WebGPU.
    splats: Option<crate::gpu_splats::Splats>,
    clouds: crate::gpu_clouds::Clouds,
    /// Light in clouds without the network.
    pub plain_clouds: bool,
    /// Grass only near by, as it was.
    pub no_far_grass: bool,
    u_bldg_lod: Option<WebGlUniformLocation>,
    u_bldg_far: Option<WebGlUniformLocation>,
    u_bldg_hero_fade: Option<WebGlUniformLocation>,
    u_hero_bldg_far: Option<WebGlUniformLocation>,
    u_hero_bldg_fade: Option<WebGlUniformLocation>,
    u_hero_glass_fade: Option<WebGlUniformLocation>,
    u_prop_fade: Option<WebGlUniformLocation>,
    u_grass_max_dist: Option<WebGlUniformLocation>,
    u_grass_near: Option<WebGlUniformLocation>,
    u_grass_shift: Option<WebGlUniformLocation>,
    u_bloom_mode: Option<WebGlUniformLocation>,
    u_taa_prev_vp: Option<WebGlUniformLocation>,
    u_taa_delta_org: Option<WebGlUniformLocation>,
    u_taa_jitter_uv: Option<WebGlUniformLocation>,
    u_taa_params: Option<WebGlUniformLocation>,
    u_present_sharpness: Option<WebGlUniformLocation>,

    earth_lod: QuadTreeLod,
    sea_lod: QuadTreeLod,
    moon_lod: QuadTreeLod,

    earth_gpu: GpuTileLayer,
    sea_gpu: GpuTileLayer,
    moon_gpu: GpuTileLayer,
    earth_centers: HashMap<TileKey, DVec3>,
    pub scatter: GpuScatterSystem,
    pub jobs: JobQueue,
    grass: GpuGrassField,
    far_grass: FarGrass,
    pub towns: Towns,
    dust: DustParticleSystem,

    moon_fb_vao: WebGlVertexArrayObject,
    _moon_fb_vbo: WebGlBuffer,
    _moon_fb_ibo: WebGlBuffer,
    moon_fb_count: i32,
}

/// Eight deep-water swell components as `(k.xyz [rad/m], phase)`. Wave vectors are snapped to the
/// 4096 m origin-mod lattice so phases never jump when the floating origin wraps.
fn sea_wave_uniforms(sim: &FlightSim, up: DVec3) -> [f32; 32] {
    let mut out = [0.0f32; 32];
    for (o, (k, omega)) in out.chunks_exact_mut(4).zip(seamoon_core::waves::simple::trains(up)) {
        let phase = (sim.sim_time * omega).rem_euclid(std::f64::consts::TAU);
        o.copy_from_slice(&[k.x as f32, k.y as f32, k.z as f32, phase as f32]);
    }
    out
}

/// All that draws the sea.
pub struct SeaPass {
    prog: WebGlProgram,
    center: Option<WebGlUniformLocation>,
    wave: Option<WebGlUniformLocation>,
    wake: [Option<WebGlUniformLocation>; 2],
    plane: Option<WebGlUniformLocation>,
    patch: Option<WebGlUniformLocation>,
    at: Option<WebGlUniformLocation>,
    /// None: a few waves of fixed size.
    pub waves: Option<GpuSea>,
}

impl SeaPass {
    /// `size`: points along the edge of a tile of waves, if the card can work them out.
    fn new(gl: &GL, size: Option<i32>) -> Result<Self, String> {
        let waves = size.and_then(|n| GpuSea::new(gl, n).ok());
        let tiles = waves.is_some();
        let fewer = format!("const float SEA_FEWER = {:?};\nuniform vec4 uSeaPlane", (f64::from(size.unwrap_or(256)) / 256.0).log2());
        let prog = link_program(gl, &sea_vs(tiles).replacen("uniform vec4 uSeaPlane", &fewer, 1), &sea_fs(tiles), "sea")?;
        bind_ubo_block(gl, &prog, "FrameUBO", 0);
        bind_ubo_block(gl, &prog, "ShadowUBO", 1);
        gl.use_program(Some(&prog));
        for (name, unit) in [
            ("uTransmittanceLut", 0), ("uMultiScatterLut", 1), ("uSkyViewLut", 2), ("uShadowMap", 6),
            ("uSeaWay", crate::gpu_sea::WAY_UNIT), ("uSeaSlope", crate::gpu_sea::SLOPE_UNIT),
        ] {
            gl.uniform1i(gl.get_uniform_location(&prog, name).as_ref(), unit);
        }
        crate::gpu_river::set_samplers(gl, &prog);
        let find = |n: &str| gl.get_uniform_location(&prog, n);
        Ok(Self {
            center: find("uTileRelCenter"), wave: find("uWave"), wake: [find("uWake"), find("uWakeDir")],
            patch: find("uPatch"), plane: find("uSeaPlane"), at: find("uSeaAt"), waves, prog,
        })
    }
}

impl WebGlRenderer {
    pub fn simple_sea(&mut self) -> Result<(), String> {
        self.sea = SeaPass::new(&self.gl, None)?;
        Ok(())
    }

    /// Rivers and falls without the water worked out around the eye.
    pub fn simple_rivers(&mut self) {
        self.simple_rivers = true;
        self.falls.without_drops();
    }

    /// Trees as they were before they grew.
    pub fn simple_trees(&mut self) -> Result<(), String> {
        self.scatter.simple_trees(&self.gl)?;
        self.trees = crate::gpu_trees::Trees::new(&self.gl, &self.scatter.trees, true, self.mobile)?;
        Ok(())
    }

    /// Trees as meshes on WebGPU too.
    pub fn without_splats(&mut self) {
        if let Some(s) = self.splats.take() {
            s.end(&self.gl);
        }
    }

    pub fn hold_clouds(&mut self, on: bool) {
        self.clouds.held = on;
    }

    /// Clouds as they were before air was simulated.
    pub fn simple_clouds(&mut self) -> Result<(), String> {
        self.clouds.simple(&self.gl)
    }

    fn cloud_scale(mobile: bool, quality: u8) -> f32 {
        match (mobile, quality) {
            (true, 0) => 0.24,
            (true, 1) => 0.32,
            (true, _) => 0.42,
            (false, 0) => 0.30,
            (false, 1) => 0.45,
            (false, _) => 0.60,
        }
    }

    fn build_bloom_rts(gl: &GL, width: i32, height: i32, caps: &FloatCaps) -> Result<[ColorRenderTarget; 4], String> {
        let w0 = (width / 2).max(16);
        let h0 = (height / 2).max(16);
        let w1 = (w0 / 2).max(8);
        let h1 = (h0 / 2).max(8);
        let w2 = (w1 / 2).max(4);
        let h2 = (h1 / 2).max(4);
        let w3 = (w2 / 2).max(2);
        let h3 = (h2 / 2).max(2);
        Ok([
            ColorRenderTarget::new(gl, w0, h0, caps)?,
            ColorRenderTarget::new(gl, w1, h1, caps)?,
            ColorRenderTarget::new(gl, w2, h2, caps)?,
            ColorRenderTarget::new(gl, w3, h3, caps)?,
        ])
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
        let bloom_rt = Self::build_bloom_rts(&gl, width, height, &caps)?;
        let atmo_luts = AtmosphereLuts::new(&gl, &empty_vao, &caps, mobile)?;
        let post_rt = LdrRenderTarget::new(&gl, width, height)?;
        let taa_hist = [LdrRenderTarget::new(&gl, width, height)?, LdrRenderTarget::new(&gl, width, height)?];
        let shadows = ShadowCascades::new(&gl, mobile)?;

        let e_vs = earth_vs();
        let sky_prog = link_program(&gl, FULLSCREEN_TRI_VS, &sky_stars_fs(), "sky_stars")?;
        let earth_progs = [link_program(&gl, &e_vs, &earth_fs(0), "earth")?, link_program(&gl, &e_vs, &earth_fs(1), "earth_far")?, link_program(&gl, &e_vs, &earth_fs(2), "earth_space")?];
        let sea = SeaPass::new(&gl, (caps.rgba16f_renderable).then_some(if mobile { 128 } else { 256 }))?;
        let moon_prog = link_program(&gl, &e_vs, &moon_fs(), "moon")?;
        let bldg_fs_src = building_fs();
        let hero_vs_src = hero_bldg_vs();
        let bldg_prog = link_program(&gl, &voxel_bldg_vs(), &bldg_fs_src, "buildings")?;
        let hero_bldg_prog = link_program(&gl, &hero_vs_src, &bldg_fs_src, "hero_buildings")?;
        let hero_glass_prog = link_program(&gl, &hero_vs_src, &hero_glass_fs(), "hero_glass")?;
        let road_prog = link_program(&gl, &road_vs(), &road_fs(), "roads")?;
        let prop_prog = link_program(&gl, &prop_vs(false), &prop_fs(), "street_props")?;
        let item_prog = link_program(&gl, &prop_vs(true), &prop_fs(), "street_items")?;
        let wild_prog = link_program(&gl, &crate::shaders::wild_vs(), &crate::shaders::wild_fs(), "wild")?;
        let nature = crate::nature::Nature::new(&gl)?;
        let falls = crate::falls::Falls::new(&gl, if mobile { 2200 } else { 9000 })?;
        let river = {
            let blank = create_empty_vao(&gl)?;
            crate::gpu_river::GpuRiver::new(&gl, caps.rgba16f_renderable.then_some(if mobile { 256 } else { 512 }), sea.waves.is_some(), &blank)?
        };
        crate::gpu_river::bind_blocks(&gl, river.stone_program());
        crate::gpu_river::set_samplers(&gl, falls.drops_program());
        for p in &earth_progs {
            crate::gpu_river::set_samplers(&gl, p);
        }
        let space = crate::gpu_space::GpuSpace::new(&gl, mobile)?;
        for p in space.programs() {
            bind_ubo_block(&gl, p, "FrameUBO", 0);
        }
        let wild = crate::gpu_wild::Wild::new(&gl, mobile)?;
        let creature_prog = link_program(&gl, &crate::creature_shaders::creature_vs(), &crate::creature_shaders::creature_fs(), "creatures")?;
        let creature_at = crate::gpu_creatures::Slots::of(&gl, &creature_prog);
        let critter_prog = link_program(&gl, &crate::critter_shaders::critter_vs(), &crate::critter_shaders::critter_fs(), "critters")?;
        let critter_at = crate::gpu_creatures::Slots::of(&gl, &critter_prog);
        let structure_prog = link_program(&gl, &crate::shaders::structure_vs(), &crate::shaders::structure_fs(), "structure")?;
        let actor_prog = link_program(&gl, &actor_vs(), &actor_fs(), "voxel_actors")?;
        let pane_prog = if crate::town_shaders::real() { Some(link_program(&gl, &actor_vs(), &crate::shaders::vehicle_glass_fs(), "vehicle_glass")?) } else { None };
        let people_prog = link_program(&gl, &crate::figure_shaders::figure_vs(), &crate::figure_shaders::figure_fs(), "people")?;
        let dust_prog = link_program(&gl, &dust_vs(), &dust_fs(), "tire_dust")?;
        let grass_prog = link_program(&gl, &grass_vs(), &grass_fs(), "grass")?;
        let cloud_prog = link_program(&gl, FULLSCREEN_TRI_VS, &clouds_fs(), "clouds")?;
        let bloom_down_prog = link_program(&gl, FULLSCREEN_TRI_VS, &bloom_down_fs(), "bloom_down")?;
        let bloom_up_prog = link_program(&gl, FULLSCREEN_TRI_VS, &bloom_up_fs(), "bloom_up")?;
        let composite_prog = link_program(&gl, FULLSCREEN_TRI_VS, &composite_fs(), "composite")?;
        let ap_prog = link_program(&gl, FULLSCREEN_TRI_VS, &aerial_fs(), "aerial_froxels")?;
        let taa_prog = link_program(&gl, FULLSCREEN_TRI_VS, &taa_fs(), "taa")?;
        let present_prog = link_program(&gl, FULLSCREEN_TRI_VS, &present_sharpen_fs(), "present_rcas")?;

        for p in [
            &sky_prog, &earth_progs[0], &earth_progs[1], &earth_progs[2], &moon_prog, &bldg_prog,
            &hero_bldg_prog, &hero_glass_prog, &road_prog, &prop_prog, &item_prog, &wild_prog, &creature_prog, &critter_prog, nature.program(), falls.program(), falls.drops_program(), &structure_prog, &actor_prog, &people_prog, &dust_prog, &grass_prog, &cloud_prog,
            &composite_prog, &taa_prog, &ap_prog,
        ] {
            bind_ubo_block(&gl, p, "FrameUBO", 0);
        }
        for p in [&earth_progs[0], &earth_progs[1], &earth_progs[2], &moon_prog, &bldg_prog, &hero_bldg_prog, &road_prog, &prop_prog, &item_prog, &wild_prog, &creature_prog, &critter_prog, nature.program(), falls.program(), falls.drops_program(), &structure_prog, &actor_prog, &people_prog, &dust_prog, &grass_prog] {
            bind_ubo_block(&gl, p, "ShadowUBO", 1);
        }
        for p in [&earth_progs[0], &earth_progs[1], &earth_progs[2], &bldg_prog, &hero_bldg_prog, &road_prog, &prop_prog, &item_prog, &wild_prog, &creature_prog, &critter_prog, &actor_prog, &people_prog] {
            bind_ubo_block(&gl, p, "CityLightUBO", 2);
        }

        if let Some(p) = &pane_prog {
            for (block, at) in [("FrameUBO", 0), ("ShadowUBO", 1)] {
                bind_ubo_block(&gl, p, block, at);
            }
        }

        let set_samplers = |p: &WebGlProgram, list: &[(&str, i32)]| {
            gl.use_program(Some(p));
            for &(name, unit) in list {
                if let Some(loc) = gl.get_uniform_location(p, name) {
                    gl.uniform1i(Some(&loc), unit);
                }
            }
        };
        for p in &earth_progs {
            set_samplers(p, &[("uTransmittanceLut", 0), ("uMultiScatterLut", 1), ("uSkyViewLut", 2), ("uShadowMap", 6), ("uTownMap", 13), ("uTreads", crate::gpu_tread::TREAD_UNIT)]);
        }
        set_samplers(&moon_prog, &[("uShadowMap", 6)]);
        set_samplers(&structure_prog, &[("uShadowMap", 6), ("uSignAtlas", 9)]);
        let structures = crate::gpu_structures::GpuStructures::new(&gl, structure_prog, mobile);
        set_samplers(&bldg_prog, &[("uTransmittanceLut", 0), ("uMultiScatterLut", 1), ("uShadowMap", 6)]);
        set_samplers(&hero_bldg_prog, &[("uTransmittanceLut", 0), ("uMultiScatterLut", 1), ("uShadowMap", 6)]);
        set_samplers(&hero_glass_prog, &[("uTransmittanceLut", 0), ("uMultiScatterLut", 1)]);
        set_samplers(&road_prog, &[("uTransmittanceLut", 0), ("uMultiScatterLut", 1), ("uShadowMap", 6)]);
        set_samplers(&ap_prog, &[("uTransmittanceLut", 0), ("uMultiScatterLut", 1)]);
        for p in [&prop_prog, &item_prog] {
            set_samplers(p, &[("uSignAtlas", 9), ("uTransmittanceLut", 0), ("uMultiScatterLut", 1), ("uShadowMap", 6)]);
        }
        set_samplers(&actor_prog, &[("uTransmittanceLut", 0), ("uMultiScatterLut", 1), ("uShadowMap", 6)]);
        if let Some(p) = &pane_prog {
            set_samplers(p, &[("uTransmittanceLut", 0), ("uMultiScatterLut", 1), ("uShadowMap", 6)]);
        }
        set_samplers(&people_prog, &[("uTransmittanceLut", 0), ("uMultiScatterLut", 1), ("uShadowMap", 6)]);
        set_samplers(&dust_prog, &[("uTransmittanceLut", 0), ("uMultiScatterLut", 1), ("uShadowMap", 6)]);
        set_samplers(&grass_prog, &[("uTransmittanceLut", 0), ("uMultiScatterLut", 1), ("uShadowMap", 6)]);
        for p in [&wild_prog, &creature_prog, &critter_prog, nature.program(), falls.program(), falls.drops_program(), river.stone_program()] {
            set_samplers(p, &[("uTransmittanceLut", 0), ("uMultiScatterLut", 1), ("uShadowMap", 6), ("uDepthTex", 4)]);
        }
        set_samplers(&cloud_prog, &[("uTransmittanceLut", 0), ("uMultiScatterLut", 1), ("uDepthTex", 4)]);
        set_samplers(&bloom_down_prog, &[("uSrcTex", 8)]);
        set_samplers(&bloom_up_prog, &[("uSrcTex", 8)]);
        set_samplers(&composite_prog, &[("uAerialTex", 10),
            ("uTransmittanceLut", 0),
            ("uMultiScatterLut", 1),
            ("uSkyViewLut", 2),
            ("uSceneColor", 3),
            ("uDepthTex", 4),
            ("uCloudTex", 5),
            ("uBloomTex", 8),
        ]);
        set_samplers(&taa_prog, &[("uCurrTex", 3), ("uDepthTex", 4), ("uHistTex", 7), ("uSplatNear", 35)]);
        set_samplers(&present_prog, &[("uResolvedTex", 7)]);

        let earth = earth_progs.map(|prog| {
            let at = |n: &str| gl.get_uniform_location(&prog, n);
            EarthLook {
                patch: at("uPatch"), tread: at("uTread"), mesh: at("uMeshM"), center: at("uTileRelCenter"), fine: at("uTileFine"), scale: at("uTileScale"), morph: at("uTileMorph"), towns: ["uTownPos", "uTownEast", "uTownNorth"].map(at),
                prog,
            }
        });
        let u_moon_center = gl.get_uniform_location(&moon_prog, "uTileRelCenter");
        let u_moon_scale = gl.get_uniform_location(&moon_prog, "uTileScale");
        let u_moon_morph = gl.get_uniform_location(&moon_prog, "uTileMorph");
        let u_bldg_lod = gl.get_uniform_location(&bldg_prog, "uBldgLod");
        let u_bldg_far = gl.get_uniform_location(&bldg_prog, "uFarMode");
        let u_bldg_hero_fade = gl.get_uniform_location(&bldg_prog, "uHeroFade");
        let u_hero_bldg_far = gl.get_uniform_location(&hero_bldg_prog, "uFarMode");
        let u_hero_bldg_fade = gl.get_uniform_location(&hero_bldg_prog, "uHeroFade");
        let u_hero_glass_fade = gl.get_uniform_location(&hero_glass_prog, "uHeroFade");
        let u_prop_offset = gl.get_uniform_location(&prop_prog, "uCellOffset");
        let u_road_offset = gl.get_uniform_location(&road_prog, "uCellOffset");
        let u_prop_fade = gl.get_uniform_location(&prop_prog, "uFadeRange");
        let u_item_fade = gl.get_uniform_location(&item_prog, "uFadeRange");
        let u_wild_moon = gl.get_uniform_location(&wild_prog, "uMoonUp");
        let u_wild_reach = gl.get_uniform_location(&wild_prog, "uReach");
        let (u_mist, u_sky_show) = (gl.get_uniform_location(&composite_prog, "uMist"), gl.get_uniform_location(&composite_prog, "uSkyShow"));
        let u_grass_max_dist = gl.get_uniform_location(&grass_prog, "uGrassMaxDist");
        let u_grass_near = gl.get_uniform_location(&grass_prog, "uGrassNear");
        let u_grass_shift = gl.get_uniform_location(&grass_prog, "uGrassShift");
        let u_bloom_mode = gl.get_uniform_location(&bloom_down_prog, "uMode");
        let u_taa_prev_vp = gl.get_uniform_location(&taa_prog, "uPrevViewProj");
        let u_taa_delta_org = gl.get_uniform_location(&taa_prog, "uDeltaOrigin");
        let u_taa_jitter_uv = gl.get_uniform_location(&taa_prog, "uJitterUv");
        let u_taa_params = gl.get_uniform_location(&taa_prog, "uTaaParams");
        let u_present_sharpness = gl.get_uniform_location(&present_prog, "uSharpness");

        let frame_ubo = gl.create_buffer().ok_or("create_buffer FrameUBO failed")?;
        let ap_rt = RgbaRenderTarget::new(&gl, 1024, 96, &caps)?;
        let sign_atlas = build_sign_atlas(&gl)?;
        let tread = crate::gpu_tread::GpuTread::new(&gl)?;
        let stars = crate::gpu_stars::GpuStars::new(&gl, probe_float_caps(&gl))?;
        set_samplers(&sky_prog, &[("uGlow", 3)]);
        let u_sky_glow = gl.get_uniform_location(&sky_prog, "uGlowOn");
        let ubo_data = [0.0f32; 72];
        upload_f32_buffer(&gl, GL::UNIFORM_BUFFER, &frame_ubo, &ubo_data, GL::DYNAMIC_DRAW);
        gl.bind_buffer_base(GL::UNIFORM_BUFFER, 0, Some(&frame_ubo));

        let city_light_ubo = gl.create_buffer().ok_or("create_buffer CityLightUBO failed")?;
        let city_light_ubo_data = [0.0f32; 132];
        upload_f32_buffer(&gl, GL::UNIFORM_BUFFER, &city_light_ubo, &city_light_ubo_data, GL::DYNAMIC_DRAW);
        gl.bind_buffer_base(GL::UNIFORM_BUFFER, 2, Some(&city_light_ubo));

        let (e_res, s_res, m_res) = if mobile { (21, 15, 21) } else { (29, 19, 25) };
        seamoon_core::tiles::set_corners(e_res);
        let earth_lod = QuadTreeLod::new(LodConfig {
            radius: R_EARTH,
            max_elev: MAX_ELEV,
            res: e_res,
            tau_px: if mobile { 10.5 } else { 4.6 },
            cap_px: if mobile { 1150.0 } else { 660.0 },
            max_level: seamoon_core::tiles::FINEST,
            cache_limit: if mobile { 380 } else { 720 },
            build_budget_per_frame: if mobile { 8 } else { 14 },
            min_split_k: if mobile { 2.48 } else { 2.68 },
        });
        let sea_lod = QuadTreeLod::new(LodConfig {
            radius: R_EARTH,
            max_elev: 50.0,
            res: s_res,
            tau_px: if mobile { 11.0 } else { 7.0 },
            cap_px: if mobile { 1350.0 } else { 880.0 },
            // Deep enough for ~4 m vertex spacing around the camera: the swell is real displaced geometry
            max_level: if mobile { 15 } else { 17 },
            cache_limit: if mobile { 200 } else { 340 },
            build_budget_per_frame: if mobile { 6 } else { 10 },
            min_split_k: 0.0,
        });
        let moon_lod = QuadTreeLod::new(LodConfig {
            radius: R_MOON,
            max_elev: MOON_MAX_ELEV,
            res: m_res,
            tau_px: if mobile { 6.5 } else { 4.0 },
            cap_px: if mobile { 780.0 } else { 540.0 },
            max_level: 15,
            cache_limit: if mobile { 420 } else { 760 },
            build_budget_per_frame: if mobile { 10 } else { 14 },
            min_split_k: if mobile { 2.52 } else { 2.68 },
        });

        let earth_gpu = GpuTileLayer::new(&gl, BodyKind::Earth, e_res)?;
        let sea_gpu = GpuTileLayer::new(&gl, BodyKind::Sea, s_res)?;
        let moon_gpu = GpuTileLayer::new(&gl, BodyKind::Moon, m_res)?;
        let scatter = GpuScatterSystem::new(&gl, mobile)?;
        let trees = crate::gpu_trees::Trees::new(&gl, &scatter.trees, false, mobile)?;
        let splats = if mobile { None } else { crate::gpu_splats::Splats::new(&gl)? };
        let clouds = crate::gpu_clouds::Clouds::new(&gl, &caps)?;
        let grass = GpuGrassField::new(&gl, mobile)?;
        let far_grass = FarGrass::new(&gl)?;
        let towns = Towns::new(&gl, mobile)?;
        let dust = DustParticleSystem::new(&gl, mobile)?;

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
        gl.enable_vertex_attrib_array(5);
        gl.vertex_attrib_pointer_with_i32(5, 4, GL::FLOAT, false, stride, 68);
        gl.enable_vertex_attrib_array(6);
        gl.vertex_attrib_pointer_with_i32(6, 3, GL::FLOAT, false, stride, 84);
        gl.enable_vertex_attrib_array(7);
        gl.vertex_attrib_pointer_with_i32(7, 3, GL::FLOAT, false, stride, 96);
        gl.bind_vertex_array(None);

        let mut r = Self {
            gl,
            reversed_z,
            caps,
            mobile,
            quality,
            clouds_enabled: true,
            atmo_enabled: true,
            taa_enabled: true,
            scene_rt,
            cloud_rt,
            bloom_rt,
            post_rt,
            taa_hist,
            taa_flip: 0,
            taa_frame: 0,
            taa_reset: true,
            prev_vp: Mat4::identity(),
            prev_origin: DVec3::ZERO,
            prev_cam_abs: DVec3::ZERO,
            shadows,
            governor: FrameGovernor::new(mobile),
            atmo_luts,
            empty_vao,
            frame_ubo,
            ubo_data,
            ap_rt,
            ap_prog,
            sign_atlas,
            u_road_offset,
            u_prop_offset,
            city_light_ubo,
            city_light_ubo_data,
            sky_prog,
            earth,
            sea,
            moon_prog,
            bldg_prog,
            hero_bldg_prog,
            hero_glass_prog,
            road_prog,
            prop_prog,
            item_prog,
            u_item_fade,
            wild_prog,
            u_wild_moon,
            u_wild_reach,
            wild,
            creature_prog,
            creature_at,
            critter_prog,
            critter_at,
            nature,
            falls,
            river,
            tread,
            stars,
            u_sky_glow,
            simple_rivers: false,
            space,
            u_mist,
            u_sky_show,
            structures,
            actor_prog,
            pane_prog,
            people_prog,
            dust_prog,
            grass_prog,
            cloud_prog,
            bloom_down_prog,
            bloom_up_prog,
            composite_prog,
            taa_prog,
            present_prog,
            u_moon_center,
            u_moon_scale,
            u_moon_morph,
            trees,
            splats,
            clouds,
            plain_clouds: false,
            no_far_grass: false,
            u_bldg_lod,
            u_bldg_far,
            u_bldg_hero_fade,
            u_hero_bldg_far,
            u_hero_bldg_fade,
            u_hero_glass_fade,
            u_prop_fade,
            u_grass_max_dist,
            u_grass_near,
            u_grass_shift,
            u_bloom_mode,
            u_taa_prev_vp,
            u_taa_delta_org,
            u_taa_jitter_uv,
            u_taa_params,
            u_present_sharpness,
            earth_lod,
            sea_lod,
            moon_lod,
            earth_gpu,
            sea_gpu,
            moon_gpu,
            earth_centers: HashMap::with_capacity_and_hasher(256, Default::default()),
            scatter,
            jobs: JobQueue::default(),
            grass,
            far_grass,
            towns,
            dust,
            moon_fb_vao,
            _moon_fb_vbo: moon_fb_vbo,
            _moon_fb_ibo: moon_fb_ibo,
            moon_fb_count: fb_idx.len() as i32,
        };
        r.preseed_roots()?;
        Ok(r)
    }

    /// Upload finished worker results, a few per frame so a burst never costs a visible hitch.
    fn accept_results(&mut self, cam_abs: DVec3) -> Result<(), String> {
        let gl = &self.gl;
        for (kind, k, bytes) in self.jobs.take_ready() {
            if kind == JobKind::Survey {
                // SAFETY: only this binary's `run_job` produces results
                seamoon_core::settlement::adopt(unsafe { seamoon_core::jobs::decode_survey(&bytes) });
                continue;
            }
            if kind == JobKind::Ruin {
                // SAFETY: as above
                seamoon_core::ruins::adopt(crate::jobs::ruin_id(k), unsafe { seamoon_core::jobs::decode_ruin(&bytes) });
                continue;
            }
            if kind == JobKind::Hero {
                // SAFETY: as above
                self.scatter.hero_buildings.accept(gl, k, unsafe { seamoon_core::jobs::decode_hero(&bytes) });
                continue;
            }
            if kind == JobKind::Air {
                self.clouds.accept(gl, bytes);
                continue;
            }
            if kind == JobKind::Splats {
                if let Some(s) = self.splats.as_mut() {
                    s.accept(gl, k, &bytes, &self.trees);
                }
                continue;
            }
            if kind == JobKind::Creature {
                if let Some(c) = self.wild.creatures.as_mut() {
                    c.accept(gl, k, &bytes);
                }
                continue;
            }
            if kind == JobKind::Town {
                // SAFETY: only this binary's `run_job` produces results
                unsafe { self.towns.accept(gl, k, &bytes, cam_abs)? };
                continue;
            }
            let (gpu, lod) = match kind {
                JobKind::Cell => {
                    // SAFETY: only this binary's `run_job` produces results
                    self.scatter.insert_cell(k, unsafe { decode_cell(&bytes) });
                    continue;
                }
                JobKind::Earth => (&mut self.earth_gpu, &mut self.earth_lod),
                JobKind::Sea => (&mut self.sea_gpu, &mut self.sea_lod),
                JobKind::Moon => (&mut self.moon_gpu, &mut self.moon_lod),
                JobKind::Town | JobKind::Air | JobKind::Splats | JobKind::Creature | JobKind::Survey | JobKind::Hero | JobKind::Ruin => unreachable!(),
            };
            // SAFETY: as above
            let built = unsafe { decode_tile(&bytes) };
            if kind == JobKind::Earth {
                self.earth_centers.insert(k, built.center);
            }
            gpu.upload(gl, k, built)?;
            lod.mark_resident(k);
        }
        Ok(())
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
        self.post_rt.dispose(&self.gl);
        self.post_rt = LdrRenderTarget::new(&self.gl, w, h)?;
        self.taa_hist[0].dispose(&self.gl);
        self.taa_hist[1].dispose(&self.gl);
        self.taa_hist = [LdrRenderTarget::new(&self.gl, w, h)?, LdrRenderTarget::new(&self.gl, w, h)?];
        for b in &self.bloom_rt {
            b.dispose(&self.gl);
        }
        self.bloom_rt = Self::build_bloom_rts(&self.gl, w, h, &self.caps)?;
        self.taa_reset = true;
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

    /// How much more a phone leaves out at the fast setting, 0 to 2.
    pub fn set_ease(&mut self, n: u8) {
        self.scatter.set_ease(n);
    }

    pub fn set_quality(&mut self, q: u8) {
        self.quality = q.min(2);
        match (self.mobile, self.quality) {
            (true, 0) => { self.earth_lod.cfg.cap_px = 1150.0; self.earth_lod.cfg.tau_px = 10.5; self.sea_lod.cfg.cap_px = 1350.0; }
            (true, 1) => { self.earth_lod.cfg.cap_px = 900.0; self.earth_lod.cfg.tau_px = 7.5; self.sea_lod.cfg.cap_px = 1060.0; }
            (true, _) => { self.earth_lod.cfg.cap_px = 700.0; self.earth_lod.cfg.tau_px = 5.5; self.sea_lod.cfg.cap_px = 860.0; }
            (false, 0) => { self.earth_lod.cfg.cap_px = 920.0; self.earth_lod.cfg.tau_px = 7.0; self.sea_lod.cfg.cap_px = 1120.0; }
            (false, 1) => { self.earth_lod.cfg.cap_px = 660.0; self.earth_lod.cfg.tau_px = 4.6; self.sea_lod.cfg.cap_px = 880.0; }
            (false, _) => { self.earth_lod.cfg.cap_px = 480.0; self.earth_lod.cfg.tau_px = 3.0; self.sea_lod.cfg.cap_px = 660.0; }
        }
        let _ = self.rebuild_cloud_rt();
    }

    pub fn render(&mut self, sim: &FlightSim) -> Result<RenderStats, String> {
        let t_frame_start = js_sys::Date::now();
        self.governor.begin_frame(t_frame_start);

        let walking = (sim.mode == FlightMode::Walk && sim.ride.is_none() && !sim.on_moon).then_some(sim.walker.pos_abs);
        let gl = &self.gl;
        let w = self.scene_rt.width;
        let h = self.scene_rt.height;
        let aspect = (w as f64) / (h as f64).max(1.0);
        let fov_y = FOV_Y;

        let cam_rel = sim.cam_rel();
        let right = sim.cam_right();
        let cam_up = sim.cam_up();
        let fwd = sim.cam_fwd();
        let look_soon = Some(sim.look_soon_basis());
        let earth_up = sim.cam_abs.normalize();
        let ground_up = if sim.on_moon { sim.cam_abs.sub(sim.moon_center).normalize() } else { earth_up };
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

        // 2. Update QuadTree LOD with 0.25s Look-Ahead (`lookingSoon`) & Adaptive Frame Governor!
        let t0 = js_sys::Date::now();
        use seamoon_core::flight::FlightMode;
        // On the way down to a town everything there should already be building
        let hopping = sim.mode == FlightMode::Hop;
        let in_voyage = sim.mode == FlightMode::Voyage || hopping && sim.altitude_m > 30_000.0;
        let cam_moon = sim.cam_abs.sub(sim.moon_center);
        let moon_alt_km = ((cam_moon.len() - R_MOON) * 0.001) as f32;
        let near_moon = sim.on_moon || cam_moon.len() < 18.0e6;

        self.accept_results(sim.cam_abs)?;
        let accept_ms = (js_sys::Date::now() - t0) as f32;
        let gl = &self.gl;
        let t_m0 = js_sys::Date::now();
        use seamoon_core::lod::ground_base;
        self.moon_lod.base = ground_base(true, cam_moon);
        self.earth_lod.base = ground_base(false, sim.cam_abs);
        let moon_plan = if cam_moon.len() < 80.0e6 {
            Some(self.moon_lod.update_with_lookahead(
                cam_moon, right, cam_up, fwd, look_soon, fov_y, aspect, h as f64,
            ))
        } else {
            None
        };
        let mut moon_built = 0usize;
        if let Some(mp) = &moon_plan {
            self.moon_gpu.evict(gl, &mp.evicted);
            for (idx, &(k, _)) in mp.build_queue.iter().enumerate() {
                if self.jobs.is_async() {
                    self.jobs.request(JobKind::Moon, k, self.moon_gpu.res);
                    continue;
                }
                if idx >= 4 || (idx > 0 && (js_sys::Date::now() - t0) >= 4.0) {
                    break;
                }
                self.moon_gpu.build_and_upload(gl, k)?;
                self.moon_lod.mark_resident(k);
                moon_built += 1;
            }
        }
        let moon_lod_ms = (js_sys::Date::now() - t_m0) as f32;

        // Where the towns around are: heights, animals, ruins and maps all ask, and it takes long to find out
        if self.jobs.is_async() {
            use seamoon_core::settlement::{have_surveyed, wishes};
            let asked = wishes();
            let goal = sim.outlook().filter(|o| !o.moon);
            if let Some(o) = &goal {
                have_surveyed(o.place.normalize(), 2);
            }
            if !sim.on_moon && sim.altitude_m < 14_000.0 {
                have_surveyed(sim.cam_abs.normalize(), if sim.altitude_m < 3_000.0 { 3 } else { 1 });
            }
            for k in wishes().into_iter().chain(asked) {
                self.jobs.request(JobKind::Survey, k, 0);
            }
            if let Some(id) = seamoon_core::ruins::wishes().first() {
                self.jobs.request(JobKind::Ruin, crate::jobs::ruin_key(*id), 0);
            }
        }

        // The place an automatic flight is heading for is built while still on the way
        let mut goal_ready = true;
        if let Some(o) = sim.outlook().filter(|_| self.jobs.is_async()) {
            let (lod, kind, res) = if o.moon {
                (&mut self.moon_lod, JobKind::Moon, self.moon_gpu.res)
            } else {
                (&mut self.earth_lod, JobKind::Earth, self.earth_gpu.res)
            };
            let here = std::mem::replace(&mut lod.base, ground_base(o.moon, o.place));
            let missing = lod.prefetch(o.place, o.right, o.up, o.fwd, fov_y, aspect, h as f64);
            lod.base = here;
            goal_ready = missing.len() < 6;
            for &(k, _) in missing.iter().take(24) {
                self.jobs.request_ahead(kind, k, res);
            }
            if let Some(hub) = &o.town {
                for (k, _) in self.sea_lod.prefetch(o.place, o.right, o.up, o.fwd, fov_y, aspect, h as f64).into_iter().take(4) {
                    self.jobs.request_ahead(JobKind::Sea, k, self.sea_gpu.res);
                }
                goal_ready &= self.towns.has(hub);
                goal_ready &= self.scatter.prefetch(&o, hub, &mut self.jobs) == 0;
            }
        }

        let t_e0 = js_sys::Date::now();
        let earth_plan = self.earth_lod.update_with_lookahead(
            sim.cam_abs, right, cam_up, fwd, look_soon, fov_y, aspect, h as f64,
        );
        let late_visible = earth_plan.late_count > 0 || moon_plan.as_ref().map_or(false, |m| m.late_count > 0);
        let (build_budget_ms, max_earth_builds, max_sea_builds) =
            self.governor.budget(self.mobile, in_voyage, late_visible);

        let sea_plan = self.sea_lod.update_with_lookahead(
            sim.cam_abs, right, cam_up, fwd, look_soon, fov_y, aspect, h as f64,
        );
        // The sea is asked for ahead of the land, or its dry floor shows until all of the land is there
        if !near_moon && earth_alt_km < 140.0 && self.jobs.is_async() {
            for &(k, _) in sea_plan.build_queue.iter().take(3) {
                self.jobs.request(JobKind::Sea, k, self.sea_gpu.res);
            }
        }

        let mut earth_built = 0usize;
        self.earth_gpu.evict(gl, &earth_plan.evicted);
        for k in &earth_plan.evicted {
            self.earth_centers.remove(k);
        }
        if !near_moon {
            for (idx, &(k, _)) in earth_plan.build_queue.iter().enumerate() {
                if self.jobs.is_async() {
                    self.jobs.request(JobKind::Earth, k, self.earth_gpu.res);
                    continue;
                }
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

        let t_s0 = js_sys::Date::now();
        let mut sea_built = 0usize;
        self.sea_gpu.evict(gl, &sea_plan.evicted);
        if !near_moon && earth_alt_km < 140.0 {
            let min_sea_guaranteed = if in_voyage { 1 } else { 2 };
            for (idx, &(k, _)) in sea_plan.build_queue.iter().enumerate() {
                if self.jobs.is_async() {
                    self.jobs.request(JobKind::Sea, k, self.sea_gpu.res);
                    continue;
                }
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
        // Never stack a new scatter cell build on top of heavy terrain tile builds on the same frame!
        let t_sc0 = js_sys::Date::now();
        let allow_new_scatter = !in_voyage
            // ...but let one cell through every few frames so cities don't wait for all terrain to settle
            && ((earth_built + sea_built) <= 1 || self.taa_frame % 4 == 0)
            && ((js_sys::Date::now() - t0) < build_budget_ms || self.taa_frame % 4 == 0);
        let scatter_built = if !sim.on_moon && earth_alt_km < 24.0 {
            self.scatter.prepare_frame(
                gl,
                &earth_plan.draw_list,
                sim.cam_abs,
                sim.origin,
                fwd,
                self.quality,
                allow_new_scatter,
                &mut self.jobs,
            )
        } else {
            self.scatter.clear_frame();
            0
        };
        // Update 1-draw-call 3D wind-animated grass ring + live voxel traffic/trains/pedestrians & tire dust!
        self.structures.update(gl, sim);
        self.structures.live(gl, sim);
        self.towns.update(gl, sim, earth_alt_km as f64, &mut self.jobs)?;
        if self.splats.is_some() != self.grass.patches.is_some() {
            self.grass.patches = self.splats.is_some().then(Vec::new);
        }
        self.grass.update(gl, sim.cam_abs, sim.origin, sim.agl_m, sim.on_moon, self.quality, &self.towns, &self.scatter);
        // Phones and Fast do without
        let meadow = if sim.on_moon || self.mobile || self.no_far_grass { 0.0 } else { [0.0, 300.0, 430.0][self.quality.min(2) as usize] };
        self.far_grass.update(gl, sim.cam_abs, sim.agl_m, meadow, &self.towns, &self.scatter);
        let crafts = sim.crafts_shown(&|p, alt| {
            if sim.on_moon { FlightSim::default_surface_hit(p, true, sim.moon_center) } else { self.scatter.query_earth_surface(p, alt) }
        });
        self.scatter.boned = self.wild.creatures.is_some();
        self.scatter.prepare_actors(gl, sim, earth_alt_km, &mut self.towns.lives, &crafts, &self.structures.life);

        self.dust.update(gl, sim);
        let scatter_ms = (js_sys::Date::now() - t_sc0) as f32;
        let build_ms = (js_sys::Date::now() - t0) as f32;
        let t_draw0 = js_sys::Date::now();

        // 3. Upload FrameUBO ONCE (52 floats = 208 bytes, separate cam_up & planet_up!)
        // In Forward-Z (iOS Safari without EXT_clip_control), tighten near/far dynamically so
        // Earth terrain + ocean get ~120x better depth precision and ZERO Z-fighting or sky clipping!
        let has_3p_craft = sim.third_person
            && sim.mode.followed();
        let (eff_near, eff_far) = if self.reversed_z {
            (sim.near_plane, sim.far_plane)
        } else {
            let max_n = if has_3p_craft { 1.5 } else { 50_000.0 };
            let room = if !sim.on_moon && sim.altitude_m < 0.0 { sim.agl_m.abs().min(5.0) } else { sim.agl_m.abs() };
            let n = (room * 0.14).clamp(1.0, max_n);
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
        let proj_unjittered = Mat4::perspective(fov_y, aspect, eff_near, eff_far, self.reversed_z);
        let vp_unjittered = proj_unjittered.mul(view);

        // 8-phase Halton (2, 3) sub-pixel projection jitter for FSR2-style Temporal Anti-Aliasing!
        self.taa_frame = self.taa_frame.wrapping_add(1);
        let (jx_px, jy_px) = if self.taa_enabled {
            let phase = (self.taa_frame % 8) + 1;
            (halton(phase, 2) - 0.5, halton(phase, 3) - 0.5)
        } else {
            (0.0, 0.0)
        };
        let jitter_ndc_x = (2.0 * jx_px) / (w as f32);
        let jitter_ndc_y = (2.0 * jy_px) / (h as f32);
        let proj = Mat4::perspective_jittered(fov_y, aspect, eff_near, eff_far, self.reversed_z, jitter_ndc_x, jitter_ndc_y);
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
        // Haze sits on the ground: follow it smoothly so rooftops passing below don't make the layer jump
        let ground_km = earth_alt_km - (sim.agl_m as f32) * 0.001;
        let c = &mut self.scatter.city;
        c[1] = if (ground_km - c[1]).abs() > 0.3 { ground_km } else { c[1] + (ground_km - c[1]) * 0.03 };
        let city = self.scatter.city;
        self.ubo_data[52..56].copy_from_slice(&[if sim.on_moon { 0.0 } else { city[0] }, city[1], if sim.on_moon { 0.0 } else { seamoon_core::basin::hold(earth_up) as f32 }, 0.0]);
        // Rain falls from thick clouds, and a clear sky was asked for with few
        let damp = self.nature.damp();
        self.ubo_data[56..68].copy_from_slice(&self.clouds.update(gl, sim, damp));
        let to_moon = sim.moon_center.sub(sim.cam_abs).normalize().to_f32();
        self.ubo_data[68..71].copy_from_slice(&to_moon);
        if self.clouds_enabled && !sim.on_moon && earth_alt_km < 110.0 && self.jobs.is_async() && self.clouds.wants_air() {
            self.jobs.request(JobKind::Air, TileKey { face: 0, level: 0, ix: 0, iy: 0 }, 0);
        }
        update_f32_buffer_sub(gl, GL::UNIFORM_BUFFER, &self.frame_ubo, &self.ubo_data);

        // 3a. Upload Dynamic 3D City Night Light UBO (up to 16 nearest streetlamps & neon signs around camera!)
        let sun_h_cam = earth_up.dot(sun_dir) as f32;
        let night_t = ((0.18 - sun_h_cam) / 0.24).clamp(0.0, 1.0);
        let night_w = night_t * night_t * (3.0 - 2.0 * night_t);
        if !sim.on_moon && earth_alt_km < 3.5 && night_w > 0.005 {
            self.scatter.collect_nearest_city_lights(
                sim.cam_abs,
                sim.origin,
                night_w,
                sim.motion().filter(|_| sim.mode == FlightMode::Buggy).map(|(mid, _, fwd, up)| (mid.sub(sim.origin).add(fwd.scale(2.3)).sub(up.scale(0.05)), fwd.sub(up.scale(0.055)))),
                &mut self.city_light_ubo_data,
            );
        } else {
            self.city_light_ubo_data[128] = 0.0;
            self.city_light_ubo_data[129] = night_w;
            self.city_light_ubo_data[130] = 0.0;
            self.city_light_ubo_data[131] = 0.0;
        }
        update_f32_buffer_sub(gl, GL::UNIFORM_BUFFER, &self.city_light_ubo, &self.city_light_ubo_data);

        let view = ViewCull::new(cam_rel, right, cam_up, fwd, fov_y, aspect);
        let item_scale = if self.mobile { if self.quality == 0 { [0.65, 0.55, 0.42][crate::gpu_scatter::ease()] } else { 0.65 } } else { 1.0 };
        self.scatter.gather_items(gl, cam_rel.to_f32(), item_scale, &view);

        let under_roof = walking.is_some_and(|p| self.towns.lives.indoors(p)) || sim.ride.is_some();
        self.wild.fine = self.quality > 0 && self.splats.is_some();
        self.wild.set_detail(self.quality > 0 && !self.mobile);
        self.wild.update(gl, sim, &view, &self.towns, &self.scatter, if self.mobile { 0.6 } else { 1.0 }, !in_voyage && !hopping);
        self.wild.fetch(gl, &mut self.jobs, if self.mobile { 0 } else { [0, 7, 12][self.quality.min(2) as usize] });
        self.nature.update(sim, sun_h_cam as f64, under_roof);

        // The waves of this moment, if any can be told apart
        if !sim.on_moon && (earth_alt_km < 30.0 || self.sea.waves.as_ref().is_some_and(|w| w.untouched())) {
            let seen = sea_plan.draw_list.iter().any(|(k, _)| {
                self.sea_gpu.tiles.get(k).is_some_and(|t| t.drawable && view.sees(t.center.sub(sim.origin), t.radius))
            });
            if let Some(waves) = self.sea.waves.as_mut().filter(|_| seen) {
                waves.light = self.mobile && self.quality == 0;
                waves.update(gl, sim, &self.empty_vao);
            }
        }

        self.river.plain = self.simple_rivers || self.mobile && self.quality == 0;
        self.river.update(gl, sim, self.sea.waves.as_ref(), &self.empty_vao, 1.0 / 45.0);

        let here = sim.cam_abs.normalize();
        let (along, _) = seamoon_core::wind::axes(here);
        let blow = seamoon_core::wind::speed(here, seamoon_core::wind::storm(here, sim.sim_time));
        self.scatter.wind = [along.x as f32, along.y as f32, along.z as f32, blow as f32];

        if self.clouds_enabled && !sim.on_moon && earth_alt_km < 110.0 {
            self.clouds.draw_wet(gl, &self.empty_vao);
        }
        if self.clouds_enabled && !sim.on_moon && earth_alt_km < 48.0 {
            self.clouds.draw_map(gl, &self.empty_vao);
        }

        // 3b. Render 3-Cascade Body-Anchored Sun Shadow Maps (rolling C0/C1/C2, 100% locked to orbiting Moon!)
        let mut draw_calls = self.shadows.render_and_upload(
            gl,
            sim,
            earth_alt_km,
            moon_alt_km,
            self.reversed_z,
            &earth_plan.draw_list,
            &earth_plan.draw_morph,
            &earth_plan.draw_morph_range,
            &self.earth_gpu,
            moon_plan.as_ref().map(|m| m.draw_list.as_slice()),
            moon_plan.as_ref().map(|m| m.draw_morph.as_slice()),
            moon_plan.as_ref().map(|m| m.draw_morph_range.as_slice()),
            &self.moon_gpu,
            &self.scatter,
            &self.structures,
            &self.wild,
            self.quality,
            self.quality > 0 && self.splats.as_ref().is_some_and(|s| s.whole(&self.scatter)),
            self.splats.as_ref().filter(|_| self.quality > 0).map(|s| s.shrubs()),
        );

        // CRITICAL: Unbind scene_rt, cloud_rt & TAA textures from units 3, 4, 5, 7 BEFORE binding scene_rt.fbo!
        // Prevents WebGL2 / Metal ANGLE texture-FBO feedback loops that cause flickering/missing ground on iOS!
        gl.active_texture(GL::TEXTURE3);
        gl.bind_texture(GL::TEXTURE_2D, None);
        gl.active_texture(GL::TEXTURE4);
        gl.bind_texture(GL::TEXTURE_2D, None);
        gl.active_texture(GL::TEXTURE5);
        gl.bind_texture(GL::TEXTURE_2D, None);
        gl.active_texture(GL::TEXTURE7);
        gl.bind_texture(GL::TEXTURE_2D, None);
        gl.active_texture(GL::TEXTURE8);
        gl.bind_texture(GL::TEXTURE_2D, None);

        gl.active_texture(GL::TEXTURE0);
        gl.bind_texture(GL::TEXTURE_2D, Some(&self.atmo_luts.transmittance.color_tex));
        gl.active_texture(GL::TEXTURE1);
        gl.bind_texture(GL::TEXTURE_2D, Some(&self.atmo_luts.multiscatter.color_tex));
        gl.active_texture(GL::TEXTURE2);
        gl.bind_texture(GL::TEXTURE_2D, Some(&self.atmo_luts.skyview.color_tex));
        gl.active_texture(GL::TEXTURE6);
        gl.bind_texture(GL::TEXTURE_2D_ARRAY, Some(&self.shadows.depth_tex));

        // 3c. Aerial-perspective froxels: ~98k cheap pixels replace a per-pixel ray integration in the composite
        gl.active_texture(GL::TEXTURE9);
        gl.bind_texture(GL::TEXTURE_2D, Some(&self.sign_atlas));
        self.trees.bind_photos(gl);
        gl.active_texture(GL::TEXTURE10);
        gl.bind_texture(GL::TEXTURE_2D, None);
        if self.atmo_enabled && earth_alt_km <= 80.0 {
            gl.bind_framebuffer(GL::FRAMEBUFFER, Some(&self.ap_rt.fbo));
            gl.viewport(0, 0, self.ap_rt.width, self.ap_rt.height);
            gl.disable(GL::DEPTH_TEST);
            gl.disable(GL::CULL_FACE);
            gl.use_program(Some(&self.ap_prog));
            gl.bind_vertex_array(Some(&self.empty_vao));
            gl.draw_arrays(GL::TRIANGLES, 0, 3);
            draw_calls += 1;
        }
        gl.bind_texture(GL::TEXTURE_2D, Some(&self.ap_rt.color_tex));

        // Fast means fast: meshes there
        let splatted = self.quality > 0 && (self.scatter.near_tree_count() > 0 || self.grass.patches.as_ref().is_some_and(|p| !p.is_empty()) || self.wild.near.iter().any(|n| !n.is_empty()));
        if let Some(s) = self.splats.as_mut().filter(|_| splatted) {
            let eye = crate::gpu_splats::Eye {
                abs: sim.cam_abs, origin: sim.origin, own: origin_ref, right, up: cam_up, fwd, zenith: ground_up, on_moon: sim.on_moon,
                tan: (fov_y * 0.5).tan(), jitter: [jx_px, jy_px], origin_mod, time: sim.sim_time as f32,
            };
            let (a, b) = GpuScatterSystem::near_lod_dist(self.mobile, self.quality);
            s.find(gl, &eye, &self.scatter, &self.grass, &self.wild, &self.trees, &mut self.jobs, [a, b], (w, h), self.shadows.leaf.as_ref())?;
        }

        let town = if sim.on_moon { 0.0 } else { self.scatter.city[0] as f64 };
        let starry = self.stars.paint(gl, sim, (w, h), self.quality == 0 || self.mobile, town)?;

        // 4. Scene Pass -> R11F_G11F_B10F HDR + Depth32F FBO
        gl.bind_framebuffer(GL::FRAMEBUFFER, Some(&self.scene_rt.fbo));
        gl.viewport(0, 0, w, h);
        gl.clear_color(0.0, 0.0, 0.0, 1.0);
        gl.clear_depth(if self.reversed_z { 0.0 } else { 1.0 });
        gl.depth_mask(true);
        gl.clear(GL::COLOR_BUFFER_BIT | GL::DEPTH_BUFFER_BIT);

        // 4a. Starfield + Sun Disc background
        gl.disable(GL::DEPTH_TEST);
        gl.depth_mask(false);
        gl.disable(GL::CULL_FACE);
        gl.use_program(Some(&self.sky_prog));
        gl.uniform1f(self.u_sky_glow.as_ref(), starry as u8 as f32);
        gl.active_texture(GL::TEXTURE3);
        gl.bind_texture(GL::TEXTURE_2D, self.stars.picture.as_ref().map(|p| &p.color_tex));
        gl.bind_vertex_array(Some(&self.empty_vao));
        gl.draw_arrays(GL::TRIANGLES, 0, 3);
        gl.bind_texture(GL::TEXTURE_2D, None);
        if starry {
            draw_calls += self.stars.draw(gl, sim, town);
        }
        draw_calls += 1 + self.space.draw_sky(gl, sim);

        gl.enable(GL::DEPTH_TEST);
        gl.depth_mask(true);
        gl.depth_func(if self.reversed_z { GL::GREATER } else { GL::LESS });
        gl.enable(GL::CULL_FACE);
        gl.cull_face(GL::BACK);

        // Water swallows everything beyond a few hundred metres
        let deep = underwater_depth > 6.0;

        // 4c. Forests
        let splats = self.splats.as_ref().filter(|_| splatted);
        draw_calls += splats.map_or(0, |s| s.draw(gl));
        if self.scatter.total_tree_count() > 0 && !deep {
            draw_calls += self.trees.draw(gl, &self.scatter, self.mobile, self.quality, splats.map(|s| &s.ready[..]));
        }

        // 4c2. Single-Draw-Call 3D Wind-Animated Instanced Grass Field (buggy & low-flight meadows!)
        if self.grass.inst_count > 0 || !self.far_grass.is_empty() {
            gl.disable(GL::CULL_FACE);
            gl.use_program(Some(&self.grass_prog));
            gl.uniform1f(self.u_grass_max_dist.as_ref(), self.grass.max_dist_m.max(self.far_grass.max_m as f32));
            let near = if splatted && self.splats.as_ref().is_some_and(|s| s.low()) { crate::grass::PATCH_BAND } else { [0.0; 2] };
            let fine = near[1] == 0.0 && self.quality > 0 && !self.mobile && !self.wild.plain && sim.agl_m < 24.0;
            gl.uniform3f(self.u_grass_shift.as_ref(), 0.0, 0.0, 0.0);
            let near = if fine {
                let [a, b] = crate::grass::FINE_BAND;
                gl.uniform2f(self.u_grass_near.as_ref(), a, -b);
                draw_calls += self.grass.draw_fine(gl, &view, sim.cam_abs, sim.origin, &self.far_grass);
                [a, b]
            } else {
                near
            };
            gl.uniform2f(self.u_grass_near.as_ref(), near[0], near[1]);
            if self.grass.inst_count > 0 {
                gl.bind_vertex_array(Some(&self.grass.vao));
                gl.draw_elements_instanced_with_i32(
                    GL::TRIANGLES,
                    self.grass.index_count,
                    GL::UNSIGNED_SHORT,
                    0,
                    self.grass.inst_count,
                );
                draw_calls += 1;
            }
            draw_calls += self.far_grass.draw(gl, sim.cam_abs, sim.origin, &view, self.u_grass_shift.as_ref());
            gl.enable(GL::CULL_FACE);
        }

        // 4d0. Static per-cell meshes: streets & viaducts, streetscape props, landmarks, neon megastructures
        gl.use_program(Some(&self.road_prog));
        draw_calls += self.scatter.draw_cells(gl, CellLayer::Roads, self.u_road_offset.as_ref(), if deep { 500.0 } else { 9500.0 }, Some(&view));
        gl.use_program(Some(&self.prop_prog));
        for (layer, near, far) in [
            (CellLayer::Props, 340.0, 440.0),
            (CellLayer::Landmarks, 10_500.0, 13_800.0),
            (CellLayer::Neon, 1500.0, 1900.0),
        ] {
            let s = item_scale;
            gl.uniform2f(self.u_prop_fade.as_ref(), near * s, far * s);
            draw_calls += self.scatter.draw_cells(gl, layer, self.u_prop_offset.as_ref(), if deep { 400.0 } else { far as f64 * s as f64 }, Some(&view));
        }

        gl.use_program(Some(&self.item_prog));
        draw_calls += self.scatter.items.draw(gl, self.u_item_fade.as_ref(), item_scale);

        // 4d0b. Wild plants, rocks and animals
        if self.wild.flora.count + self.wild.beasts.count > 0 {
            gl.disable(GL::CULL_FACE);
            gl.use_program(Some(&self.wild_prog));
            gl.uniform2f(self.u_wild_reach.as_ref(), 130.0, self.wild.reach);
            let m = if sim.on_moon { ground_up } else { DVec3::ZERO };
            gl.uniform3f(self.u_wild_moon.as_ref(), m.x as f32, m.y as f32, m.z as f32);
            draw_calls += self.wild.flora.draw(gl, false, splats.map(|s| s.shrubs()));
            gl.uniform2f(self.u_wild_reach.as_ref(), 0.0, 1.0);
            draw_calls += self.wild.beasts.draw(gl, false, None);
            gl.enable(GL::CULL_FACE);
        }
        if let Some(c) = self.wild.creatures.as_ref() {
            for (other, prog, at) in [(false, &self.creature_prog, &self.creature_at), (true, &self.critter_prog, &self.critter_at)] {
                if c.any(other) {
                    gl.disable(GL::CULL_FACE);
                    gl.use_program(Some(prog));
                    draw_calls += c.draw(gl, at, false, other);
                    gl.enable(GL::CULL_FACE);
                }
            }
        }

        self.falls.update(gl, sim);
        draw_calls += self.falls.draw(gl, sim);
        draw_calls += self.river.draw_stones(gl, sim);

        // 4d0c. Instanced Living-City Voxel Cars, Buses, Trucks, Multi-Car Trains, Walking Pedestrians
        //       & 3rd-Person Player Voxel Buggy / Voxel Airplane!
        if self.scatter.actors.iter().any(|a| a.inst_count > 0) {
            gl.use_program(Some(&self.actor_prog));
            for actor in &self.scatter.actors {
                if actor.inst_count > 0 {
                    gl.bind_vertex_array(Some(&actor.vao));
                    gl.draw_elements_instanced_with_i32(
                        GL::TRIANGLES,
                        actor.index_count,
                        GL::UNSIGNED_SHORT,
                        0,
                        actor.inst_count,
                    );
                    draw_calls += 1;
                }
            }
        }

        if let Some(p) = self.scatter.people.as_ref().filter(|p| p.any()) {
            gl.use_program(Some(&self.people_prog));
            gl.disable(GL::CULL_FACE);
            draw_calls += p.draw(gl, false);
            gl.enable(GL::CULL_FACE);
        }

        // 4d. 3-Tier Procedural Cities with Silky Complementary IGN Dithered Crossfades:
        // Tier-0 (< 190m): High-detail Enterable Hero Buildings (crossfades seamlessly across 135..190m!)
        // Tier-1 (< 1.8km): 12 greedy-meshed voxel archetypes | Tier-2 (1.5..9.5km): 1-draw-call skyline!
        if self.scatter.total_building_count() > 0 {
            let (h_in, h_out) = GpuScatterSystem::hero_lod_dist(self.mobile, self.quality);
            if self.scatter.hero_buildings.count() > 0 {
                self.scatter.hero_buildings.follow(gl, walking);
                gl.use_program(Some(&self.hero_bldg_prog));
                gl.uniform1f(self.u_hero_bldg_far.as_ref(), -1.0); // complementary IGN mask `[1 - heroAlpha, 1)`!
                gl.uniform2f(self.u_hero_bldg_fade.as_ref(), h_in, h_out);
                draw_calls += self.scatter.hero_buildings.draw(gl, HeroPart::Opaque, Some(&view), None);
            }
            let (b_in, b_out) = self.scatter.bldg_lod();
            gl.use_program(Some(&self.bldg_prog));
            if self.scatter.near_building_count() > 0 {
                gl.uniform4f(self.u_bldg_lod.as_ref(), 0.0, 0.0, b_in, b_out);
                gl.uniform1f(self.u_bldg_far.as_ref(), 0.0);
                gl.uniform2f(self.u_bldg_hero_fade.as_ref(), h_in, h_out);
                for bldg in &self.scatter.buildings {
                    if bldg.inst_count > 0 {
                        gl.bind_vertex_array(Some(&bldg.vao));
                        gl.draw_elements_instanced_with_i32(
                            GL::TRIANGLES,
                            bldg.index_count,
                            GL::UNSIGNED_SHORT,
                            0,
                            bldg.inst_count,
                        );
                        draw_calls += 1;
                    }
                }
            }
            if self.scatter.far_buildings.inst_count > 0 {
                gl.uniform4f(self.u_bldg_lod.as_ref(), b_in, b_out, 0.0, 0.0);
                gl.uniform1f(self.u_bldg_far.as_ref(), 1.0);
                gl.uniform2f(self.u_bldg_hero_fade.as_ref(), 0.0, 0.0);
                for far in std::iter::once(&self.scatter.far_buildings).chain(&self.scatter.far_shapes).filter(|b| b.inst_count > 0) {
                    gl.bind_vertex_array(Some(&far.vao));
                    gl.draw_elements_instanced_with_i32(GL::TRIANGLES, far.index_count, GL::UNSIGNED_SHORT, 0, far.inst_count);
                    draw_calls += 1;
                }
            }
        }

        // 4b. Earth Terrain Tiles, after all opaque city geometry so towers occlude the costly ground shading (front-to-back! Pull distant Earth inside Forward-Z far plane when on Moon!)
        let earth_dist = sim.origin.len();
        let earth_scale = if !self.reversed_z && sim.on_moon && earth_dist > eff_far * 0.45 {
            (eff_far * 0.78) / earth_dist
        } else {
            1.0
        };
        let mut earth_drawn = 0usize;
        // Beyond this no pixel is finer than 0.42 m, and what only `earth_fs(0)` draws has faded out
        let far_ground = 0.44 * h as f64 / (2.0 * (fov_y * 0.5).tan());
        // The same for all that `earth_fs(2)` leaves out: noise up to 64 m, the water nearby, plans of towns
        let far_space = if earth_alt_km > 61.0 { 95_100.0 } else { f64::MAX };
        let river_patch = self.river.patch(sim);
        let tread = self.tread.update(gl, sim)?;
        for (far, look) in self.earth.iter().enumerate() {
            gl.use_program(Some(&look.prog));
            gl.uniform4fv_with_f32_array(look.patch.as_ref(), &river_patch);
            gl.uniform4fv_with_f32_array(look.tread.as_ref(), &tread);
            self.towns.bind(gl, &look.towns, sim.origin);
            gl.uniform1f(look.scale.as_ref(), earth_scale as f32);
            for (idx, &(key, _)) in earth_plan.draw_list.iter().enumerate() {
                if let Some(tile) = self.earth_gpu.tiles.get(&key) {
                    if !tile.drawable { continue; }
                    let rel = tile.center.sub(sim.origin).scale(earth_scale);
                    if !view.sees(rel, tile.radius * earth_scale) || deep && rel.dist(cam_rel) > tile.radius * earth_scale + 900.0 { continue; }
                    let near = rel.dist(cam_rel) - tile.radius * earth_scale;
                    if (near > far_ground) as usize + (near > far_ground.max(far_space)) as usize != far { continue; }
                    gl.uniform3f(look.center.as_ref(), rel.x as f32, rel.y as f32, rel.z as f32);
                    let fine = |v: f64| v.rem_euclid(16.0) as f32;
                    gl.uniform3f(look.fine.as_ref(), fine(tile.center.x), fine(tile.center.y), fine(tile.center.z));
                    let tm = earth_plan.draw_morph.get(idx).copied().unwrap_or(1.0);
                    let mr = earth_plan.draw_morph_range.get(idx).copied().unwrap_or([1e18, 2e18]);
                    gl.uniform1f(look.mesh.as_ref(), seamoon_core::tiles::mesh_spacing(key, self.earth_gpu.res) as f32);
                    let es = earth_scale as f32;
                    gl.uniform3f(look.morph.as_ref(), tm, mr[0] * es, mr[1] * es);
                    gl.bind_vertex_array(Some(&tile.vao));
                    gl.draw_elements_with_i32(GL::TRIANGLES, self.earth_gpu.index_count, GL::UNSIGNED_SHORT, 0);
                    earth_drawn += 1;
                    draw_calls += 1;
                }
            }
        }

        // Windows of buses and trains, with what is behind them already there
        if let Some(prog) = self.pane_prog.as_ref().filter(|_| self.scatter.actors.iter().any(|a| a.clear > 0 && a.inst_count > 0)) {
            gl.enable(GL::BLEND);
            gl.blend_func(GL::ONE, GL::ONE_MINUS_SRC_ALPHA);
            gl.depth_mask(false);
            gl.use_program(Some(prog));
            for a in self.scatter.actors.iter().filter(|a| a.clear > 0 && a.inst_count > 0) {
                gl.bind_vertex_array(Some(&a.vao));
                gl.draw_elements_instanced_with_i32(GL::TRIANGLES, a.clear, GL::UNSIGNED_SHORT, a.index_count * 2, a.inst_count);
                draw_calls += 1;
            }
            gl.depth_mask(true);
            gl.disable(GL::BLEND);
        }

        // Translucent see-through glass panes of the enterable buildings
        if self.scatter.hero_buildings.count() > 0 {
            let (h_in, h_out) = GpuScatterSystem::hero_lod_dist(self.mobile, self.quality);
            gl.enable(GL::BLEND);
            gl.blend_func(GL::SRC_ALPHA, GL::ONE_MINUS_SRC_ALPHA);
            gl.depth_mask(false);
            gl.disable(GL::CULL_FACE);
            gl.use_program(Some(&self.hero_glass_prog));
            gl.uniform2f(self.u_hero_glass_fade.as_ref(), h_in, h_out);
            draw_calls += self.scatter.hero_buildings.draw(gl, HeroPart::Glass, Some(&view), None);
            gl.enable(GL::CULL_FACE);
            gl.depth_mask(true);
            gl.disable(GL::BLEND);
        }

        // 4e. Spherical Ocean Tiles (skip from high orbit >140 km where earth_fs renders smooth orbital ocean + sun glint + clouds with ZERO mesh sagitta grid!)
        let mut sea_drawn = 0usize;
        if !sim.on_moon && earth_alt_km < 140.0 {
            if underwater_depth > 0.0 {
                gl.disable(GL::CULL_FACE);
            }
            // Its colour says how much of what is under it comes through
            gl.enable(GL::BLEND);
            gl.blend_func(GL::ONE, GL::SRC_ALPHA);
            gl.use_program(Some(&self.sea.prog));
            gl.uniform4fv_with_f32_array(self.sea.patch.as_ref(), &self.river.patch(sim));
            if self.sea.waves.is_some() {
                let (plane, at) = GpuSea::planes(sim);
                gl.uniform4fv_with_f32_array(self.sea.plane.as_ref(), &plane);
                gl.uniform2fv_with_f32_array(self.sea.at.as_ref(), &at);
            } else {
                gl.uniform4fv_with_f32_array(self.sea.wave.as_ref(), &sea_wave_uniforms(sim, earth_up));
            }
            {
                let h = &sim.hull;
                let sails = sim.craft().is_some_and(|c| c.swims()) && h.afloat && h.alt > -2.5;
                let (p, d) = (h.pos_abs.sub(sim.origin).to_f32(), h.fwd().to_f32());
                let speed = if sails { h.speed_mps.max(0.0) } else { 0.0 };
                gl.uniform4f(self.sea.wake[0].as_ref(), p[0], p[1], p[2], speed as f32);
                gl.uniform4f(self.sea.wake[1].as_ref(), d[0], d[1], d[2], (h.turn / speed.max(3.0)) as f32);
            }
            for &(key, _) in &sea_plan.draw_list {
                if let Some(tile) = self.sea_gpu.tiles.get(&key) {
                    if !tile.drawable { continue; }
                    let rel = tile.center.sub(sim.origin);
                    if !view.sees(rel, tile.radius) { continue; }
                    gl.uniform3f(self.sea.center.as_ref(), rel.x as f32, rel.y as f32, rel.z as f32);
                    gl.bind_vertex_array(Some(&tile.vao));
                    gl.draw_elements_with_i32(GL::TRIANGLES, self.sea_gpu.index_count, GL::UNSIGNED_SHORT, 0);
                    sea_drawn += 1;
                    draw_calls += 1;
                }
            }
            gl.disable(GL::BLEND);
            gl.enable(GL::CULL_FACE);
        }

        // 4e'. Space stations & lunar cities, ahead of the regolith they hide
        draw_calls += self.structures.draw(gl, sim, &view);
        draw_calls += self.space.draw_rocks(gl, sim, &view, h as f64 / (2.0 * (fov_y * 0.5).tan()))?;

        // 4f. Moon (high-detail tiles near Moon + global fallback sphere)
        gl.use_program(Some(&self.moon_prog));
        gl.uniform1f(self.u_moon_scale.as_ref(), 1.0);
        let mut moon_drawn = 0usize;
        if let Some(mp) = &moon_plan {
            for (idx, &(key, _)) in mp.draw_list.iter().enumerate() {
                if let Some(tile) = self.moon_gpu.tiles.get(&key) {
                    if !tile.drawable { continue; }
                    let rel = sim.moon_center.add(tile.center).sub(sim.origin);
                    if !view.sees(rel, tile.radius) { continue; }
                    gl.uniform3f(self.u_moon_center.as_ref(), rel.x as f32, rel.y as f32, rel.z as f32);
                    let tm = mp.draw_morph.get(idx).copied().unwrap_or(1.0);
                    let mr = mp.draw_morph_range.get(idx).copied().unwrap_or([1e18, 2e18]);
                    gl.uniform3f(self.u_moon_morph.as_ref(), tm, mr[0], mr[1]);
                    gl.bind_vertex_array(Some(&tile.vao));
                    gl.draw_elements_with_i32(GL::TRIANGLES, self.moon_gpu.index_count, GL::UNSIGNED_SHORT, 0);
                    moon_drawn += 1;
                    draw_calls += 1;
                }
            }
        }
        // Draw coarse fallback Moon sphere ONLY from space/Earth (>50 km alt) so it never z-fights near surface!
        if moon_alt_km > 50.0 || moon_drawn == 0 {
            gl.uniform3f(self.u_moon_morph.as_ref(), 1.0, 1e18, 2e18);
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

        // 4g. Volumetric Buggy Tire Dust, Lunar Regolith Plumes & Drift Tire Smoke (1 instanced draw call!)
        if self.dust.inst_count > 0 {
            gl.enable(GL::BLEND);
            gl.blend_func(GL::SRC_ALPHA, GL::ONE_MINUS_SRC_ALPHA);
            gl.depth_mask(false);
            gl.disable(GL::CULL_FACE);
            gl.use_program(Some(&self.dust_prog));
            draw_calls += self.dust.draw(gl);
            gl.enable(GL::CULL_FACE);
            gl.depth_mask(true);
            gl.disable(GL::BLEND);
        }

        // 5. Low-Res Volumetric Cumulus Cloud Pass (skipped completely when clouds OFF or in space!)
        gl.disable(GL::DEPTH_TEST);
        gl.depth_mask(false);
        gl.disable(GL::CULL_FACE);
        gl.active_texture(GL::TEXTURE4);
        gl.bind_texture(GL::TEXTURE_2D, Some(&self.scene_rt.depth_tex));

        let jumped = self.taa_reset || !in_voyage && !hopping && sim.cam_abs.dist(self.prev_cam_abs) > 2500.0;
        if !self.clouds_enabled || earth_alt_km >= 110.0 || underwater_depth >= 0.45 {
            self.clouds.skip();
        } else if self.clouds.old {
            gl.bind_framebuffer(GL::FRAMEBUFFER, Some(&self.cloud_rt.fbo));
            gl.viewport(0, 0, self.cloud_rt.width, self.cloud_rt.height);
            gl.use_program(Some(&self.cloud_prog));
            gl.bind_vertex_array(Some(&self.empty_vao));
            gl.draw_arrays(GL::TRIANGLES, 0, 3);
            draw_calls += 1;
        } else {
            gl.active_texture(GL::TEXTURE10);
            gl.bind_texture(GL::TEXTURE_2D, Some(&self.ap_rt.color_tex));
            let look = match (self.mobile, self.quality) {
                (true, 0) => (44.0, false, false),
                (true, _) => (60.0, false, false),
                (false, 0) => (64.0, false, false),
                (false, 1) => (90.0, true, !self.plain_clouds),
                (false, _) => (120.0, true, !self.plain_clouds),
            };
            let was = (!jumped).then(|| (&self.prev_vp.0[..], sim.origin.sub(self.prev_origin)));
            self.clouds.draw(gl, &self.caps, &self.empty_vao, (self.cloud_rt.width, self.cloud_rt.height), look, was)?;
            draw_calls += 2;
        }

        // 5b. Karis-Weighted 4-Level HDR Bloom Pyramid (Jimenez downsample + additive 3x3 tent upsample!)
        gl.bind_vertex_array(Some(&self.empty_vao));
        gl.use_program(Some(&self.bloom_down_prog));
        gl.active_texture(GL::TEXTURE8);
        for level in 0..4usize {
            let dst = &self.bloom_rt[level];
            let src_tex = if level == 0 { &self.scene_rt.color_tex } else { &self.bloom_rt[level - 1].color_tex };
            gl.bind_framebuffer(GL::FRAMEBUFFER, Some(&dst.fbo));
            gl.viewport(0, 0, dst.width, dst.height);
            gl.bind_texture(GL::TEXTURE_2D, Some(src_tex));
            gl.uniform1i(self.u_bloom_mode.as_ref(), if level == 0 { 0 } else { 1 });
            gl.draw_arrays(GL::TRIANGLES, 0, 3);
            draw_calls += 1;
        }
        gl.use_program(Some(&self.bloom_up_prog));
        gl.enable(GL::BLEND);
        gl.blend_func(GL::ONE, GL::ONE);
        for level in (0..3usize).rev() {
            let dst = &self.bloom_rt[level];
            let src_tex = &self.bloom_rt[level + 1].color_tex;
            gl.bind_framebuffer(GL::FRAMEBUFFER, Some(&dst.fbo));
            gl.viewport(0, 0, dst.width, dst.height);
            gl.bind_texture(GL::TEXTURE_2D, Some(src_tex));
            gl.draw_arrays(GL::TRIANGLES, 0, 3);
            draw_calls += 1;
        }
        gl.disable(GL::BLEND);

        // 6. Composite + Atmosphere + Clouds + Bloom + Underwater + Filmic AgX -> post_rt (or direct if TAA off)
        gl.viewport(0, 0, w, h);
        gl.use_program(Some(&self.composite_prog));
        gl.uniform4fv_with_f32_array(self.u_mist.as_ref(), &self.nature.mist);
        gl.uniform4fv_with_f32_array(self.u_sky_show.as_ref(), &self.nature.sky);
        gl.active_texture(GL::TEXTURE3);
        gl.bind_texture(GL::TEXTURE_2D, Some(&self.scene_rt.color_tex));
        gl.active_texture(GL::TEXTURE5);
        gl.bind_texture(GL::TEXTURE_2D, Some(self.clouds.picture().filter(|_| !self.clouds.old).unwrap_or(&self.cloud_rt.color_tex)));
        gl.active_texture(GL::TEXTURE8);
        gl.bind_texture(GL::TEXTURE_2D, Some(&self.bloom_rt[0].color_tex));
        gl.bind_vertex_array(Some(&self.empty_vao));

        if self.taa_enabled {
            gl.bind_framebuffer(GL::FRAMEBUFFER, Some(&self.post_rt.fbo));
            gl.draw_arrays(GL::TRIANGLES, 0, 3);
            draw_calls += 1;

            // 7. FSR2-Inspired TAA Resolve (Depth Reprojection + 3x3 YCoCg Variance Clamp) -> taa_hist[write]
            let read_idx = self.taa_flip;
            let write_idx = 1 - self.taa_flip;
            let jumped = !in_voyage && !hopping && sim.cam_abs.dist(self.prev_cam_abs) > 2500.0;
            let do_reset = self.taa_reset || jumped;
            let delta_org = sim.origin.sub(self.prev_origin);

            gl.bind_framebuffer(GL::FRAMEBUFFER, Some(&self.taa_hist[write_idx].fbo));
            gl.use_program(Some(&self.taa_prog));
            gl.active_texture(GL::TEXTURE3);
            gl.bind_texture(GL::TEXTURE_2D, Some(&self.post_rt.color_tex));
            gl.active_texture(GL::TEXTURE7);
            gl.bind_texture(GL::TEXTURE_2D, Some(&self.taa_hist[read_idx].color_tex));
            gl.uniform_matrix4fv_with_f32_array(self.u_taa_prev_vp.as_ref(), false, &self.prev_vp.0);
            gl.uniform3f(
                self.u_taa_delta_org.as_ref(),
                delta_org.x as f32,
                delta_org.y as f32,
                delta_org.z as f32,
            );
            gl.uniform2f(self.u_taa_jitter_uv.as_ref(), jx_px / (w as f32), jy_px / (h as f32));
            gl.uniform4f(
                self.u_taa_params.as_ref(),
                if do_reset { 1.0 } else { 0.0 },
                if in_voyage || hopping { 0.34 } else { 0.14 },
                if self.mobile { 1.0 } else { 0.0 },
                splats.is_some_and(|s| s.soft()) as u8 as f32,
            );
            gl.draw_arrays(GL::TRIANGLES, 0, 3);
            draw_calls += 1;

            // 8. AMD FSR RCAS Contrast-Adaptive Sharpening -> Screen!
            gl.bind_framebuffer(GL::FRAMEBUFFER, None);
            gl.use_program(Some(&self.present_prog));
            gl.active_texture(GL::TEXTURE7);
            gl.bind_texture(GL::TEXTURE_2D, Some(&self.taa_hist[write_idx].color_tex));
            gl.uniform1f(self.u_present_sharpness.as_ref(), if self.mobile { 0.28 } else { 0.36 });
            gl.draw_arrays(GL::TRIANGLES, 0, 3);
            draw_calls += 1;

            self.taa_flip = write_idx;
            self.taa_reset = false;
        } else {
            gl.bind_framebuffer(GL::FRAMEBUFFER, None);
            gl.draw_arrays(GL::TRIANGLES, 0, 3);
            draw_calls += 1;
        }

        // 9. Weather, smoke and what drifts in air and water
        draw_calls += self.nature.draw(gl, (w, h), &self.empty_vao, sim, &self.wild.vents, &self.wild.surf, &self.falls.spray, under_roof, self.mobile, self.sea.waves.as_ref().is_some_and(|w| !w.untouched()));

        self.prev_vp = vp_unjittered;
        self.prev_origin = sim.origin;
        self.prev_cam_abs = sim.cam_abs;

        // Explicitly unbind ALL FBO textures at frame end so next frame NEVER sees a feedback loop!
        gl.active_texture(GL::TEXTURE3);
        gl.bind_texture(GL::TEXTURE_2D, None);
        gl.active_texture(GL::TEXTURE4);
        gl.bind_texture(GL::TEXTURE_2D, None);
        gl.active_texture(GL::TEXTURE5);
        gl.bind_texture(GL::TEXTURE_2D, None);
        gl.active_texture(GL::TEXTURE6);
        gl.bind_texture(GL::TEXTURE_2D_ARRAY, None);
        gl.active_texture(GL::TEXTURE7);
        gl.bind_texture(GL::TEXTURE_2D, None);
        gl.active_texture(GL::TEXTURE8);
        gl.bind_texture(GL::TEXTURE_2D, None);

        let now_end = js_sys::Date::now();
        let draw_ms = (now_end - t_draw0) as f32;
        self.governor.end_frame(now_end - t_frame_start, build_ms as f64, earth_built + sea_built + moon_built);

        Ok(RenderStats {
            goal_ready,
            earth_tiles: earth_drawn,
            earth_tris: earth_drawn * ((self.earth_gpu.index_count as usize) / 3),
            earth_max_lvl: earth_plan.max_drawn_level,
            earth_resident: earth_plan.resident_count,
            earth_evicted: earth_plan.evicted.len(),
            sea_tiles: sea_drawn,
            sea_tris: sea_drawn * ((self.sea_gpu.index_count as usize) / 3),
            moon_tiles: moon_drawn,
            tree_inst: self.scatter.total_tree_count(),
            bldg_inst: self.scatter.total_building_count(),
            draw_calls,
            reversed_z: self.reversed_z,
            r11f_hdr: self.scene_rt.uses_r11f,
            build_ms,
            atmo_ms,
            accept_ms,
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

    pub fn ensure_local_collider_cells(&mut self, pos_abs: DVec3, way: DVec3, must_have_ground: bool) {
        self.scatter.ensure_local_collider_cells(pos_abs, way, must_have_ground, &mut self.jobs);
    }

    /// The ground for a car. One on a viaduct whose next part is not there yet keeps its height.
    pub fn query_earth_drive(&self, pos_abs: DVec3, alt: f64, on_bridge: bool) -> SurfaceHit {
        let mut hit = self.query_earth_surface(pos_abs, alt);
        if on_bridge && !hit.is_bridge && alt > hit.height_m + 1.5 && !self.scatter.cell_known(pos_abs.normalize()) {
            (hit.height_m, hit.is_road, hit.is_bridge, hit.grip_mu) = (alt, true, true, 1.18);
        }
        hit
    }

    pub fn query_earth_surface(&self, pos_abs: DVec3, ref_alt_m: f64) -> SurfaceHit {
        self.scatter.query_earth_surface(pos_abs, ref_alt_m)
    }

    pub fn query_earth_foothold(&self, pos_abs: DVec3, alt: f64) -> SurfaceHit {
        self.scatter.query_earth_foothold(pos_abs, alt)
    }

    /// Where the water of the falls comes down.
    pub fn spray(&self) -> &[DVec3] {
        &self.falls.spray
    }

    pub fn level_crossings(&self, p: DVec3) -> Vec<DVec3> {
        self.scatter.level_crossings(p)
    }

    pub fn door_near(&self, p: DVec3) -> Option<(DVec3, f32)> {
        self.scatter.hero_buildings.door_near(p)
    }

    pub fn trains_near(&self, p: DVec3, reach: f64, sim_time: f64) -> Vec<Carrier> {
        self.scatter.trains_near(p, reach, sim_time)
    }

    /// Where the vehicle the player rides on is by now.
    pub fn carrier(&mut self, sim: &FlightSim, id: RideId) -> Option<Carrier> {
        match id {
            RideId::Train { .. } => self.scatter.trains_near(sim.player_pos(), 120.0, sim.sim_time).into_iter().find(|c| c.id == id),
            RideId::Car { town, person } => {
                self.towns.lives.step(sim.cam_abs, sim.sim_time, None);
                self.towns.lives.vehicle_of(town, person)
            }
        }
    }

    pub fn resolve_earth_obstacles(
        &self,
        pos_abs: DVec3,
        car_alt_m: f64,
        car_radius: f64,
        on_bridge: bool,
    ) -> Option<(DVec3, DVec3)> {
        self.scatter.resolve_earth_obstacles(pos_abs, car_alt_m, car_radius, on_bridge)
    }
}
