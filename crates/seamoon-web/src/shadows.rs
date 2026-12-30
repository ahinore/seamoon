//! World-Anchored Sun Shadow Maps (`TEXTURE_2D_ARRAY` + Hardware PCF)
//! with rolling per-frame updates (inspired by `mote`'s `charts.ts` / `sun.wgsl`).
//!
//! - Cascade 0 (`±280 m`): crisp skyscraper, tree & close-up crater shadows (updated every frame)
//! - Cascade 1 (`±1,200 m`): mid-range hills, downtown skyline & valleys (even frames)
//! - Cascade 2 (`±10,000 m`): sweeping mountain ranges, canyons & large crater rims (odd frames)
//! - Woods (`±3,600 m`, desktop only): far trees alone, so that their shadows keep their shape
//! - World-anchored `f64` texel snapping eliminates shadow-edge crawling/swimming while moving!
//! - Total VRAM: ~32 MB desktop (`2048² × 4` `DEPTH16`), ~1.5 MB mobile (`512² × 3` `DEPTH16`).

use seamoon_core::flight::FlightSim;
use seamoon_core::math::{DVec3, Mat4};
use seamoon_core::scatter::IMPOSTOR_QUAD_INDICES;
use seamoon_core::tiles::TileKey;
use web_sys::{
    WebGl2RenderingContext as GL, WebGlBuffer, WebGlFramebuffer, WebGlProgram, WebGlTexture,
    WebGlUniformLocation,
};

use crate::gl_utils::{bind_ubo_block, link_program, update_f32_buffer_sub, upload_f32_buffer};
use crate::gpu_scatter::{CellLayer, GpuScatterSystem, HeroPart};
use crate::gpu_tiles::GpuTileLayer;
use crate::shaders::{hero_shadow_vs, shadow_actor_vs, shadow_fs, shadow_inst_vs, shadow_tree_fs, shadow_tree_vs, shadow_item_vs, shadow_wild_vs, shadow_terrain_vs};

pub const CASCADE_COUNT: usize = 4;
/// The map between the second and the widest one: far woods. It is the last layer, so that the others keep their numbers.
const WOODS: usize = 3;
/// Between these distances (m) the shadows of trees fade, each as a whole. Were they to end with a map, its edge would run over
/// them when one flies or turns, and they would grow and shrink.
const WOODS_END: [f32; 2] = [2_300.0, 3_000.0];
pub const CASCADE_RADII: [f64; CASCADE_COUNT] = [280.0, 1_200.0, 10_000.0, 3_600.0];
const CASCADE_Z_HALF: [f64; CASCADE_COUNT] = [500.0, 4_500.0, 20_000.0, 9_000.0];

pub struct ShadowCascades {
    pub size: i32,
    pub depth_tex: WebGlTexture,
    fbos: [WebGlFramebuffer; CASCADE_COUNT],
    pub shadow_ubo: WebGlBuffer,
    ubo_data: [f32; 88], // 3*mat4 (48) + uShadowParams (4) + uShadowRadii (4) + leaves (16) + mat4 of the woods

    terrain_prog: WebGlProgram,
    u_terrain_vp: Option<WebGlUniformLocation>,
    u_terrain_center: Option<WebGlUniformLocation>,
    u_terrain_morph: Option<WebGlUniformLocation>,
    inst_prog: WebGlProgram,
    tree_prog: WebGlProgram,
    u_tree: [Option<WebGlUniformLocation>; 7],
    /// Where leaves get a map of their own, if they do.
    pub leaf: Option<LeafBox>,
    had_leaf: bool,
    /// Close above the Moon, where the first two maps cover little and show small stones.
    low: bool,
    u_inst_vp: Option<WebGlUniformLocation>,
    hero_prog: WebGlProgram,
    u_hero_vp: Option<WebGlUniformLocation>,
    u_hero_offset: Option<WebGlUniformLocation>,
    actor_prog: WebGlProgram,
    u_actor_vp: Option<WebGlUniformLocation>,
    people_prog: WebGlProgram,
    u_people_vp: Option<WebGlUniformLocation>,
    item_prog: WebGlProgram,
    wild_prog: WebGlProgram,
    u_wild_vp: Option<WebGlUniformLocation>,
    creature_prog: WebGlProgram,
    u_creature_vp: Option<WebGlUniformLocation>,
    creature_at: crate::gpu_creatures::Slots,
    critter_prog: WebGlProgram,
    u_critter_vp: Option<WebGlUniformLocation>,
    critter_at: crate::gpu_creatures::Slots,
    u_item_vp: Option<WebGlUniformLocation>,

    saved_snap_body: [DVec3; CASCADE_COUNT],
    saved_sun: [DVec3; CASCADE_COUNT],
    saved_l_right: [DVec3; CASCADE_COUNT],
    saved_l_up: [DVec3; CASCADE_COUNT],
    initialized: [bool; CASCADE_COUNT],
    saved_on_moon: bool,
    /// The sun as the maps have it.
    sun: DVec3,
    frame: u64,
    pub enabled: bool,
}

/// Texels and metres across the fine map of leaves.
pub const LEAF_SIZE: usize = 1024;
const LEAF_WIDE: f64 = 68.0;

/// The room around the eye whose leaves get a map of their own (`gpu_splats.rs`).
pub struct LeafBox {
    mid: DVec3,
    right: DVec3,
    up: DVec3,
    sun: DVec3,
    /// Laid anew in this frame: the map has to be drawn again.
    pub fresh: bool,
}

impl LeafBox {
    /// Three axes: across the map 0..1 twice, and metres towards the sun.
    pub fn axes(&self, origin: DVec3) -> [f32; 12] {
        let k = 1.0 / LEAF_WIDE;
        let off = origin.sub(self.mid);
        let row = |a: DVec3, k: f64, add: f64| [(a.x * k) as f32, (a.y * k) as f32, (a.z * k) as f32, (off.dot(a) * k + add) as f32];
        let [x, y, z] = [row(self.right, k, 0.5), row(self.up, k, 0.5), row(self.sun, 1.0, 1000.0)];
        std::array::from_fn(|i| [x, y, z][i / 4][i % 4])
    }
}

impl ShadowCascades {
    pub fn new(gl: &GL, mobile: bool) -> Result<Self, String> {
        let size: i32 = if mobile { 512 } else { 2048 };

        let depth_tex = gl.create_texture().ok_or("create shadow array tex failed")?;
        gl.bind_texture(GL::TEXTURE_2D_ARRAY, Some(&depth_tex));
        gl.tex_parameteri(GL::TEXTURE_2D_ARRAY, GL::TEXTURE_MIN_FILTER, GL::LINEAR as i32);
        gl.tex_parameteri(GL::TEXTURE_2D_ARRAY, GL::TEXTURE_MAG_FILTER, GL::LINEAR as i32);
        gl.tex_parameteri(GL::TEXTURE_2D_ARRAY, GL::TEXTURE_WRAP_S, GL::CLAMP_TO_EDGE as i32);
        gl.tex_parameteri(GL::TEXTURE_2D_ARRAY, GL::TEXTURE_WRAP_T, GL::CLAMP_TO_EDGE as i32);
        // Hardware PCF shadow comparison (`sampler2DArrayShadow`)
        gl.tex_parameteri(
            GL::TEXTURE_2D_ARRAY,
            GL::TEXTURE_COMPARE_MODE,
            GL::COMPARE_REF_TO_TEXTURE as i32,
        );
        gl.tex_parameteri(GL::TEXTURE_2D_ARRAY, GL::TEXTURE_COMPARE_FUNC, GL::LEQUAL as i32);
        gl.tex_storage_3d(
            GL::TEXTURE_2D_ARRAY,
            1,
            GL::DEPTH_COMPONENT24,
            size,
            size,
            CASCADE_COUNT as i32,
        );
        gl.bind_texture(GL::TEXTURE_2D_ARRAY, None);

        let mut fbo_vec = Vec::with_capacity(CASCADE_COUNT);
        let draw_none = js_sys::Array::of1(&wasm_bindgen::JsValue::from_f64(GL::NONE as f64));
        for layer in 0..CASCADE_COUNT {
            let fbo = gl.create_framebuffer().ok_or("create shadow fbo failed")?;
            gl.bind_framebuffer(GL::FRAMEBUFFER, Some(&fbo));
            gl.framebuffer_texture_layer(
                GL::FRAMEBUFFER,
                GL::DEPTH_ATTACHMENT,
                Some(&depth_tex),
                0,
                layer as i32,
            );
            gl.draw_buffers(&draw_none);
            gl.read_buffer(GL::NONE);
            let status = gl.check_framebuffer_status(GL::FRAMEBUFFER);
            if status != GL::FRAMEBUFFER_COMPLETE {
                gl.bind_framebuffer(GL::FRAMEBUFFER, None);
                return Err(format!("Shadow FBO layer {layer} incomplete: 0x{status:x}"));
            }
            fbo_vec.push(fbo);
        }
        gl.bind_framebuffer(GL::FRAMEBUFFER, None);
        let fbos: [WebGlFramebuffer; CASCADE_COUNT] =
            fbo_vec.try_into().map_err(|_| "shadow fbo array")?;

        let shadow_ubo = gl.create_buffer().ok_or("create shadow UBO failed")?;
        let ubo_data = [0.0f32; 88];
        upload_f32_buffer(gl, GL::UNIFORM_BUFFER, &shadow_ubo, &ubo_data, GL::DYNAMIC_DRAW);
        gl.bind_buffer_base(GL::UNIFORM_BUFFER, 1, Some(&shadow_ubo));

        let fs = shadow_fs();
        let terrain_prog = link_program(gl, &shadow_terrain_vs(), &fs, "shadow_terrain")?;
        bind_ubo_block(gl, &terrain_prog, "FrameUBO", 0);
        let inst_prog = link_program(gl, &shadow_inst_vs(), &fs, "shadow_inst")?;
        bind_ubo_block(gl, &inst_prog, "FrameUBO", 0);
        let hero_prog = link_program(gl, &hero_shadow_vs(), &fs, "shadow_hero")?;
        let actor_prog = link_program(gl, &shadow_actor_vs(), &fs, "shadow_actor")?;
        bind_ubo_block(gl, &actor_prog, "FrameUBO", 0);
        let people_prog = link_program(gl, &crate::figure_shaders::shadow_figure_vs(), &fs, "shadow_people")?;
        bind_ubo_block(gl, &people_prog, "FrameUBO", 0);
        let u_people_vp = gl.get_uniform_location(&people_prog, "uLightVP");
        let item_prog = link_program(gl, &shadow_item_vs(), &fs, "shadow_items")?;
        bind_ubo_block(gl, &item_prog, "FrameUBO", 0);
        let wild_prog = link_program(gl, &shadow_wild_vs(), &fs, "shadow_wild")?;
        bind_ubo_block(gl, &wild_prog, "FrameUBO", 0);
        let u_wild_vp = gl.get_uniform_location(&wild_prog, "uLightVP");
        let creature_prog = link_program(gl, &crate::creature_shaders::shadow_creature_vs(), &fs, "shadow_creatures")?;
        bind_ubo_block(gl, &creature_prog, "FrameUBO", 0);
        let u_creature_vp = gl.get_uniform_location(&creature_prog, "uLightVP");
        let creature_at = crate::gpu_creatures::Slots::of(gl, &creature_prog);
        let critter_prog = link_program(gl, &crate::critter_shaders::shadow_critter_vs(), &fs, "shadow_critters")?;
        bind_ubo_block(gl, &critter_prog, "FrameUBO", 0);
        let u_critter_vp = gl.get_uniform_location(&critter_prog, "uLightVP");
        let critter_at = crate::gpu_creatures::Slots::of(gl, &critter_prog);
        let u_item_vp = gl.get_uniform_location(&item_prog, "uLightVP");

        let u_terrain_vp = gl.get_uniform_location(&terrain_prog, "uLightVP");
        let u_terrain_center = gl.get_uniform_location(&terrain_prog, "uTileRelCenter");
        let u_terrain_morph = gl.get_uniform_location(&terrain_prog, "uTileMorph");
        let u_inst_vp = gl.get_uniform_location(&inst_prog, "uLightVP");
        let tree_prog = link_program(gl, &shadow_tree_vs(), &shadow_tree_fs(), "shadow_trees")?;
        bind_ubo_block(gl, &tree_prog, "FrameUBO", 0);
        crate::gpu_trees::set_samplers(gl, &tree_prog);
        let u_tree = ["uLightVP", "uTreeReach", "uBand", "uSolid", "uWind", "uLeafAt", "uEnd"].map(|n| gl.get_uniform_location(&tree_prog, n));
        let u_hero_vp = gl.get_uniform_location(&hero_prog, "uLightVP");
        let u_hero_offset = gl.get_uniform_location(&hero_prog, "uCellOffset");
        let u_actor_vp = gl.get_uniform_location(&actor_prog, "uLightVP");

        Ok(Self {
            size,
            depth_tex,
            fbos,
            shadow_ubo,
            ubo_data,
            terrain_prog,
            u_terrain_vp,
            u_terrain_center,
            u_terrain_morph,
            inst_prog,
            u_inst_vp,
            tree_prog,
            u_tree,
            leaf: None,
            had_leaf: false,
            low: false,
            sun: DVec3::ZERO,
            hero_prog,
            u_hero_vp,
            u_hero_offset,
            actor_prog,
            u_actor_vp,
            people_prog,
            u_people_vp,
            item_prog,
            wild_prog,
            u_wild_vp,
            creature_prog,
            u_creature_vp,
            creature_at,
            critter_prog,
            u_critter_vp,
            critter_at,
            u_item_vp,
            saved_snap_body: [DVec3::ZERO; CASCADE_COUNT],
            saved_sun: [DVec3::Y; CASCADE_COUNT],
            saved_l_right: [DVec3::X; CASCADE_COUNT],
            saved_l_up: [DVec3::Z; CASCADE_COUNT],
            initialized: [false; CASCADE_COUNT],
            saved_on_moon: false,
            frame: 0,
            enabled: true,
        })
    }

    /// Build orthonormal light basis `(l_right, l_up, l_fwd = -sun)` stably from `sun_dir`.
    fn light_basis(sun_dir: DVec3) -> (DVec3, DVec3, DVec3) {
        let l_fwd = sun_dir.neg().normalize();
        let ref_a = if l_fwd.y.abs() < 0.94 { DVec3::Y } else { DVec3::X };
        let l_right = ref_a.cross(l_fwd).normalize();
        let l_up = l_fwd.cross(l_right).normalize();
        (l_right, l_up, l_fwd)
    }

    /// Render rolling cascades (`C0` every frame, `C1` even, `C2` odd) & upload `ShadowUBO` (slot 1).
    /// Returns number of draw calls executed in the shadow pass.
    #[allow(clippy::too_many_arguments)]
    pub fn render_and_upload(
        &mut self,
        gl: &GL,
        sim: &FlightSim,
        earth_alt_km: f32,
        moon_alt_km: f32,
        reversed_z: bool,
        earth_draw: &[(TileKey, f64)],
        earth_morph: &[f32],
        earth_morph_range: &[[f32; 2]],
        earth_gpu: &GpuTileLayer,
        moon_draw: Option<&[(TileKey, f64)]>,
        moon_morph: Option<&[f32]>,
        moon_morph_range: Option<&[[f32; 2]]>,
        moon_gpu: &GpuTileLayer,
        scatter: &GpuScatterSystem,
        structures: &crate::gpu_structures::GpuStructures,
        wild: &crate::gpu_wild::Wild,
        quality: u8,
        leaves: bool,
        shrubs: Option<[bool; crate::gpu_wild::SPLATTED.len()]>,
    ) -> usize {
        self.frame += 1;
        if sim.on_moon != self.saved_on_moon {
            self.saved_on_moon = sim.on_moon;
            self.initialized = [false; CASCADE_COUNT];
        }

        let active_alt_km = if sim.on_moon { moon_alt_km } else { earth_alt_km };
        let sun_dir = sim.sun_dir();
        let local_up = sim.local_up();
        let sun_h = local_up.dot(sun_dir);
        let active = self.enabled && active_alt_km < 32.0 && sun_h > -0.02;
        let use_c2 = quality >= 1;
        let woods = quality >= 1 && self.size >= 1024 && !sim.on_moon && sim.agl_m < 5_000.0;
        // On the Moon there are no trees and houses that throw long shadows, but stones that need fine ones
        let low = sim.on_moon && sim.agl_m < if self.low { 36.0 } else { 26.0 };
        if self.low != low {
            self.low = low;
            self.initialized = [false; CASCADE_COUNT];
        }
        let radii = if low { [34.0, 230.0, CASCADE_RADII[2], CASCADE_RADII[3]] } else if sim.on_moon { [110.0, 620.0, CASCADE_RADII[2], CASCADE_RADII[3]] } else { CASCADE_RADII };

        if !active {
            self.leaf = None;
            self.ubo_data[68] = 0.0;
            // Upload disabled flag cleanly so main shaders skip shadow lookups with zero cost!
            self.ubo_data[48] = 0.0;
            self.ubo_data[49] = 1.0 / (self.size as f32);
            self.ubo_data[50] = radii[0] as f32;
            self.ubo_data[51] = 0.0;
            self.ubo_data[52] = radii[0] as f32;
            self.ubo_data[53] = radii[1] as f32;
            self.ubo_data[54] = radii[2] as f32;
            self.ubo_data[55] = 0.0;
            update_f32_buffer_sub(gl, GL::UNIFORM_BUFFER, &self.shadow_ubo, &self.ubo_data);
            return 0;
        }

        // Unbind shadow array from TEXTURE6 BEFORE writing into its FBO layers (zero feedback loop!)
        gl.active_texture(GL::TEXTURE6);
        gl.bind_texture(GL::TEXTURE_2D_ARRAY, None);

        // The texels of a map lie along its axes, counted from the middle of the Earth: were these to follow the sun from frame
        // to frame, all shadows would shimmer. So they stand still until it has moved a tenth of a degree
        if self.sun.dot(sun_dir) < 1.0 - 1.5e-6 {
            self.sun = sun_dir;
        }
        let sun_dir = self.sun;
        let (l_right, l_up, l_fwd) = Self::light_basis(sun_dir);
        let mut draw_calls = 0usize;

        // Standard depth test (near=0 -> far=1) for shadow depth passes
        gl.enable(GL::DEPTH_TEST);
        gl.depth_mask(true);
        gl.depth_func(GL::LESS);
        gl.clear_depth(1.0);
        gl.enable(GL::CULL_FACE);
        gl.cull_face(GL::BACK);
        gl.enable(GL::POLYGON_OFFSET_FILL);
        gl.polygon_offset(1.8, 3.0);
        gl.color_mask(false, false, false, false);
        gl.viewport(0, 0, self.size, self.size);

        let bias = Mat4::shadow_bias();
        // Keep shadow strength smooth near horizon sunrise/sunset
        let sun_fade = ((sun_h + 0.02) / 0.12).clamp(0.0, 1.0) as f32;
        let alt_fade = (1.0 - ((active_alt_km - 18.0) / 14.0).clamp(0.0, 1.0)) as f32;

        // Body-centered anchor (`moon_center` on Moon, `ZERO` on Earth) so 1,022 m/s lunar orbital motion
        // NEVER drifts rolling shadow cascades off the lunar surface!
        let body_center = if sim.on_moon { sim.moon_center } else { DVec3::ZERO };
        let ground_drop = sim.agl_m.clamp(0.0, 6_000.0);
        let ground_body = sim.cam_abs.sub(body_center).sub(local_up.scale(ground_drop));

        // Shift cascade center slightly forward along camera look so foreground gets maximum shadow range
        let fwd_shift = sim.cam_fwd().sub(local_up.scale(sim.cam_fwd().dot(local_up)));
        let fwd_h = if fwd_shift.len_sq() > 1e-6 { fwd_shift.normalize() } else { DVec3::ZERO };

        for c in 0..CASCADE_COUNT {
            // Skip distant C2 (10 km) shadow pass cleanly on Fast quality (`uShadowRadii.z = 0.0` disables C2 in shader!)
            if c == 2 && !use_c2 || c == WOODS && !woods {
                self.initialized[c] = false;
                continue;
            }
            let r = radii[c];
            let z_half = CASCADE_Z_HALF[c];

            let sun_changed = !self.initialized[c] || self.saved_sun[c].dot(sun_dir) < 0.99992;
            let focus_body = ground_body.add(fwd_h.scale(r * 0.35));
            let moved_dist = if self.initialized[c] {
                focus_body.dist(self.saved_snap_body[c])
            } else {
                f64::INFINITY
            };
            // Motion-aware cascade refresh intervals (~65% fewer shadow draw calls, zero orbital drift!).
            // Keep C0 updated every single frame in 3rd-person Buggy/Cruise so player craft shadows glide at 60 FPS!
            let moving_craft = sim.third_person && sim.mode.followed();
            // Phones redraw them less often, and leave out what is but a few texels
            let light = quality == 0 && self.size < 1024 && crate::gpu_scatter::ease() > 0;
            let should_update = match c {
                0 if light => sun_changed || moved_dist > 6.0 || moved_dist > 0.3 && self.frame % 2 == 0 || self.frame % 4 == 0,
                1 if light => sun_changed || moved_dist > 90.0 || (self.frame % 15) == 2,
                0 => moving_craft || sun_changed || moved_dist > 0.35 || (self.frame % 3) == 0,
                1 => sun_changed || moved_dist > 60.0 || (self.frame % 5) == 2,
                WOODS => sun_changed || moved_dist > 120.0 || (self.frame % 10) == 4,
                _ => sun_changed || moved_dist > 280.0 || (self.frame % 12) == 7,
            };

            if c == 0 {
                self.leaf = if !leaves || sim.on_moon || sim.agl_m > 70.0 {
                    None
                } else if sun_changed || self.frame % 2 == 1 || self.leaf.as_ref().is_none_or(|l| l.mid.dist(ground_body.add(fwd_h.scale(LEAF_WIDE * 0.36))) > 3.0) {
                    let texel = LEAF_WIDE / LEAF_SIZE as f64;
                    let focus = ground_body.add(fwd_h.scale(LEAF_WIDE * 0.36));
                    let snap = |a: DVec3| a.scale((focus.dot(a) / texel).floor() * texel);
                    Some(LeafBox { mid: snap(l_right).add(snap(l_up)).add(l_fwd.scale(focus.dot(l_fwd))), right: l_right, up: l_up, sun: sun_dir, fresh: true })
                } else {
                    self.leaf.take().map(|l| LeafBox { fresh: false, ..l })
                };
            }
            // The first map goes without leaves where the fine one holds them: both must be made together
            let should_update = should_update || c == 0 && self.leaf.as_ref().is_some_and(|l| l.fresh) || c == 0 && self.leaf.is_some() != self.had_leaf;
            if c == 0 {
                self.had_leaf = self.leaf.is_some();
            }

            if should_update {
                // Body-anchored f64 texel quantization -> ZERO shadow crawling & ZERO Moon orbital drift!
                let texel = (2.0 * r) / (self.size as f64);
                let sx = (focus_body.dot(l_right) / texel).floor() * texel;
                let sy = (focus_body.dot(l_up) / texel).floor() * texel;
                let sz = focus_body.dot(l_fwd);
                let snap_body = l_right.scale(sx).add(l_up.scale(sy)).add(l_fwd.scale(sz));
                let snap_abs = body_center.add(snap_body);

                self.saved_snap_body[c] = snap_body;
                self.saved_sun[c] = sun_dir;
                self.saved_l_right[c] = l_right;
                self.saved_l_up[c] = l_up;
                self.initialized[c] = true;

                let light_eye_rel = snap_abs.sub(sim.origin).add(sun_dir.scale(z_half));
                let l_view = Mat4::view_from_basis(light_eye_rel, l_right, l_up, l_fwd);
                let l_proj_draw = Mat4::ortho(r, r, 0.0, z_half * 2.0, reversed_z);
                let l_vp_draw = l_proj_draw.mul(l_view);

                gl.bind_framebuffer(GL::FRAMEBUFFER, Some(&self.fbos[c]));
                gl.clear(GL::DEPTH_BUFFER_BIT);

                // 1. Draw Terrain Tiles (Earth or Moon) tightly culled to cascade ortho box
                gl.use_program(Some(&self.terrain_prog));
                gl.uniform_matrix4fv_with_f32_array(self.u_terrain_vp.as_ref(), false, &l_vp_draw.0);
                let max_tile_dist = r * 2.2 + ground_drop + 800.0;

                if sim.on_moon {
                    if let Some(m_list) = moon_draw {
                        let m_morphs = moon_morph.unwrap_or(&[]);
                        let m_ranges = moon_morph_range.unwrap_or(&[]);
                        for (idx, &(key, dist_surf)) in m_list.iter().enumerate() {
                            if dist_surf > max_tile_dist {
                                break; // draw_list is sorted front-to-back!
                            }
                            if let Some(tile) = moon_gpu.tiles.get(&key) {
                                if !tile.drawable { continue; }
                                let tile_abs = sim.moon_center.add(tile.center);
                                let d_snap = tile_abs.sub(snap_abs);
                                let chord = (std::f64::consts::FRAC_PI_2 * seamoon_core::moon::R_MOON) / ((1u64 << key.level) as f64);
                                let pad = r + chord * 0.85;
                                if d_snap.dot(l_right).abs() > pad || d_snap.dot(l_up).abs() > pad {
                                    continue;
                                }
                                let rel = tile_abs.sub(sim.origin);
                                gl.uniform3f(self.u_terrain_center.as_ref(), rel.x as f32, rel.y as f32, rel.z as f32);
                                let tm = m_morphs.get(idx).copied().unwrap_or(1.0);
                                let mr = m_ranges.get(idx).copied().unwrap_or([1e18, 2e18]);
                                gl.uniform3f(self.u_terrain_morph.as_ref(), tm, mr[0], mr[1]);
                                gl.bind_vertex_array(Some(&tile.vao));
                                gl.draw_elements_with_i32(GL::TRIANGLES, moon_gpu.index_count, GL::UNSIGNED_SHORT, 0);
                                draw_calls += 1;
                            }
                        }
                    }
                    gl.use_program(Some(&self.hero_prog));
                    gl.uniform_matrix4fv_with_f32_array(self.u_hero_vp.as_ref(), false, &l_vp_draw.0);
                    draw_calls += structures.draw_shadow(gl, sim, self.u_hero_offset.as_ref(), &crate::gpu_structures::ShadowBox { mid: snap_abs.sub(sim.origin), right: l_right, up: l_up, half: r, coarse: c >= 2 });
                    if c <= 1 && wild.flora.count > 0 {
                        gl.disable(GL::CULL_FACE);
                        gl.use_program(Some(&self.wild_prog));
                        gl.uniform_matrix4fv_with_f32_array(self.u_wild_vp.as_ref(), false, &l_vp_draw.0);
                        draw_calls += wild.flora.draw(gl, true, None);
                        gl.enable(GL::CULL_FACE);
                    }
                } else {
                    for (idx, &(key, dist_surf)) in earth_draw.iter().enumerate() {
                        if dist_surf > max_tile_dist {
                            break;
                        }
                        if let Some(tile) = earth_gpu.tiles.get(&key) {
                            if !tile.drawable { continue; }
                            let d_snap = tile.center.sub(snap_abs);
                            let chord = (std::f64::consts::FRAC_PI_2 * seamoon_core::terrain::R_EARTH) / ((1u64 << key.level) as f64);
                            let pad = r + chord * 0.85;
                            if d_snap.dot(l_right).abs() > pad || d_snap.dot(l_up).abs() > pad {
                                continue;
                            }
                            let rel = tile.center.sub(sim.origin);
                            gl.uniform3f(self.u_terrain_center.as_ref(), rel.x as f32, rel.y as f32, rel.z as f32);
                            let tm = earth_morph.get(idx).copied().unwrap_or(1.0);
                            let mr = earth_morph_range.get(idx).copied().unwrap_or([1e18, 2e18]);
                            gl.uniform3f(self.u_terrain_morph.as_ref(), tm, mr[0], mr[1]);
                            gl.bind_vertex_array(Some(&tile.vao));
                            gl.draw_elements_with_i32(GL::TRIANGLES, earth_gpu.index_count, GL::UNSIGNED_SHORT, 0);
                            draw_calls += 1;
                        }
                    }

                    if structures.has_ruins() {
                        gl.use_program(Some(&self.hero_prog));
                        gl.uniform_matrix4fv_with_f32_array(self.u_hero_vp.as_ref(), false, &l_vp_draw.0);
                        draw_calls += structures.draw_ruin_shadows(gl, sim, self.u_hero_offset.as_ref());
                    }

                    // 2. Cast shadows from Tier-0 Hero Buildings (C0) + Long-Range Iconic Landmarks (C0 & C1)!
                    if c != 2 {
                        gl.use_program(Some(&self.hero_prog));
                        gl.uniform_matrix4fv_with_f32_array(self.u_hero_vp.as_ref(), false, &l_vp_draw.0);
                        if c == 0 {
                            draw_calls += scatter.hero_buildings.draw(gl, HeroPart::Opaque, None, self.u_hero_offset.as_ref());
                        }
                        let map = crate::gpu_structures::ShadowBox { mid: snap_abs.sub(sim.origin), right: l_right, up: l_up, half: r, coarse: false };
                        draw_calls += scatter.draw_casters(gl, CellLayer::Landmarks, self.u_hero_offset.as_ref(), r + 1300.0, &map);
                    }
                    if c == 0 && quality >= 1 && scatter.items.count > 0 {
                        gl.use_program(Some(&self.item_prog));
                        gl.uniform_matrix4fv_with_f32_array(self.u_item_vp.as_ref(), false, &l_vp_draw.0);
                        draw_calls += scatter.items.draw_shadow(gl);
                    }
                    if c == 0 && wild.flora.count + wild.beasts.count > 0 {
                        gl.disable(GL::CULL_FACE);
                        gl.use_program(Some(&self.wild_prog));
                        gl.uniform_matrix4fv_with_f32_array(self.u_wild_vp.as_ref(), false, &l_vp_draw.0);
                        draw_calls += wild.flora.draw(gl, true, shrubs.filter(|_| self.leaf.is_some())) + wild.beasts.draw(gl, true, None);
                        gl.enable(GL::CULL_FACE);
                    }
                    if let Some(a) = wild.creatures.as_ref().filter(|_| c == 0) {
                        for (other, prog, vp, at) in [(false, &self.creature_prog, &self.u_creature_vp, &self.creature_at), (true, &self.critter_prog, &self.u_critter_vp, &self.critter_at)] {
                            if a.any(other) {
                                gl.disable(GL::CULL_FACE);
                                gl.use_program(Some(prog));
                                gl.uniform_matrix4fv_with_f32_array(vp.as_ref(), false, &l_vp_draw.0);
                                draw_calls += a.draw(gl, at, true, other);
                                gl.enable(GL::CULL_FACE);
                            }
                        }
                    }
                    let near_trees = scatter.total_tree_count() > 0;
                    let has_near_bldgs = scatter.near_building_count() > 0;
                    if c != 2 && (has_near_bldgs || (near_trees && (c == 0 || quality >= 1))) {
                        gl.use_program(Some(&self.inst_prog));
                        gl.uniform_matrix4fv_with_f32_array(self.u_inst_vp.as_ref(), false, &l_vp_draw.0);

                        if has_near_bldgs {
                            for bldg in &scatter.buildings {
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
                        if near_trees && (c == 0 || quality >= 1) {
                            gl.disable(GL::CULL_FACE);
                            let reach = GpuScatterSystem::max_scatter_dist(self.size < 1024, quality) as f32 * scatter.tree_reach;
                            let (near_in, near_out) = GpuScatterSystem::near_lod_dist(self.size < 1024, quality);
                            // Leaves are finer than the second map can hold: outlines do, but for what only the first one shows
                            let outlines = if c != 0 { near_in - 10.0 } else { near_out };
                            let [u_vp, u_reach, u_band, u_solid, u_wind, u_leaf, u_end] = &self.u_tree;
                            gl.use_program(Some(&self.tree_prog));
                            gl.uniform_matrix4fv_with_f32_array(u_vp.as_ref(), false, &l_vp_draw.0);
                            gl.uniform1f(u_reach.as_ref(), reach);
                            let end = if c == WOODS { WOODS_END } else { [1e8, 2e8] };
                            gl.uniform2f(u_end.as_ref(), end[0], end[1]);
                            // Only the finest map is read where leaves have their own
                            let at = self.leaf.as_ref().filter(|_| c == 0).map_or([0.0, 0.0, 0.0, 9.0, 0.0, 0.0, 0.0, 9.0], |l| { let a = l.axes(sim.origin); std::array::from_fn(|k| a[k]) });
                            gl.uniform4fv_with_f32_array(u_leaf.as_ref(), &at);
                            gl.uniform4fv_with_f32_array(u_wind.as_ref(), &scatter.wind);
                            // Low trees are photographs from much nearer on than high ones, so the first map holds some of them too
                            if scatter.impostor_shadow_count > 0 {
                                gl.uniform2f(u_band.as_ref(), outlines, 1e9);
                                gl.uniform1f(u_solid.as_ref(), 1.0);
                                gl.bind_vertex_array(Some(&scatter.impostors.vao));
                                gl.draw_elements_instanced_with_i32(
                                    GL::TRIANGLES,
                                    scatter.impostors.index_count - IMPOSTOR_QUAD_INDICES as i32,
                                    GL::UNSIGNED_SHORT,
                                    IMPOSTOR_QUAD_INDICES as i32 * 2,
                                    scatter.impostor_shadow_count,
                                );
                                draw_calls += 1;
                            }
                            gl.uniform2f(u_band.as_ref(), 0.0, near_out);
                            gl.uniform1f(u_solid.as_ref(), scatter.close_trees.is_empty() as u8 as f32);
                            for t in scatter.trees.iter().filter(|t| t.inst_count > 0 && (c == 0 || c == 1 && near_in > 280.0)) {
                                gl.bind_vertex_array(Some(&t.vao));
                                gl.draw_elements_instanced_with_i32(GL::TRIANGLES, t.index_count, GL::UNSIGNED_SHORT, 0, t.inst_count);
                                draw_calls += 1;
                            }
                            gl.enable(GL::CULL_FACE);
                        }
                    }
                }

                // 3. Cast crisp real-time shadows from Voxel Actors (Player Buggy, Player Airplane,
                //    Cars, Buses, Trucks, Multi-Car Trains & Pedestrians) on BOTH Earth & Moon!
                if (c == 0 || c == 1 && !light) && scatter.actors.iter().any(|a| a.inst_count > 0) {
                    gl.disable(GL::CULL_FACE);
                    gl.use_program(Some(&self.actor_prog));
                    gl.uniform_matrix4fv_with_f32_array(self.u_actor_vp.as_ref(), false, &l_vp_draw.0);
                    for actor in &scatter.actors {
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
                    gl.enable(GL::CULL_FACE);
                }
                if let Some(p) = scatter.people.as_ref().filter(|p| c == 0 && p.casts()) {
                    gl.disable(GL::CULL_FACE);
                    gl.use_program(Some(&self.people_prog));
                    gl.uniform_matrix4fv_with_f32_array(self.u_people_vp.as_ref(), false, &l_vp_draw.0);
                    draw_calls += p.draw(gl, true);
                    gl.enable(GL::CULL_FACE);
                }
            }

            // Always rebase saved body-relative cascade matrix to CURRENT `body_center - sim.origin` in f64
            // -> even rolling-cached cascades stay 100% locked across floating-origin rebases & Moon's 1,022 m/s orbit!
            let s_sun = self.saved_sun[c];
            let s_fwd = s_sun.neg().normalize();
            let snap_abs_now = body_center.add(self.saved_snap_body[c]);
            let light_eye_rel = snap_abs_now.sub(sim.origin).add(s_sun.scale(z_half));
            let l_view = Mat4::view_from_basis(light_eye_rel, self.saved_l_right[c], self.saved_l_up[c], s_fwd);
            // Always use [-1, 1] ortho * shadow_bias -> exact [0, 1] UV & depth in BOTH Reversed-Z and Forward-Z!
            let l_tex_vp = bias.mul(Mat4::ortho(r, r, 0.0, z_half * 2.0, false)).mul(l_view);
            let at = if c == WOODS { 72 } else { c * 16 };
            self.ubo_data[at..at + 16].copy_from_slice(&l_tex_vp.0);
        }

        // Restore GL state cleanly
        gl.color_mask(true, true, true, true);
        gl.disable(GL::POLYGON_OFFSET_FILL);
        gl.bind_framebuffer(GL::FRAMEBUFFER, None);
        gl.bind_vertex_array(None);

        let r2_eff = if use_c2 { radii[2] as f32 } else { 0.0 };
        self.ubo_data[48] = 1.0;
        self.ubo_data[49] = 1.0 / (self.size as f32);
        self.ubo_data[50] = radii[0] as f32;
        self.ubo_data[51] = if woods { radii[WOODS] as f32 } else { 0.0 };
        self.ubo_data[52] = radii[0] as f32;
        self.ubo_data[53] = radii[1] as f32;
        self.ubo_data[54] = r2_eff;
        self.ubo_data[55] = sun_fade * alt_fade;
        self.ubo_data[68] = self.leaf.is_some() as u8 as f32;
        self.ubo_data[69] = 1.0 / LEAF_SIZE as f32;
        if let Some(l) = &self.leaf {
            self.ubo_data[56..68].copy_from_slice(&l.axes(sim.origin));
        }
        update_f32_buffer_sub(gl, GL::UNIFORM_BUFFER, &self.shadow_ubo, &self.ubo_data);

        draw_calls
    }
}
