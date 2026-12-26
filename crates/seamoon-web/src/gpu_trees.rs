//! What all trees share on the graphics card: pictures of their leaves and bark, painted once at start-up, the table of
//! how wood swings in the wind, the photographs of far trees, and the program that draws them.

use seamoon_core::sway;
use seamoon_core::tree_growth::VARIANTS;
use seamoon_core::trees::SHAPES;
use web_sys::{WebGl2RenderingContext as GL, WebGlFramebuffer, WebGlProgram, WebGlTexture, WebGlUniformLocation, WebGlVertexArrayObject};

use crate::gl_utils::{bind_ubo_block, create_empty_vao, link_program};
use crate::gpu_scatter::{BatchedInstMesh, GpuScatterSystem};
use crate::shaders::{tree_fs, tree_leaves_fs, tree_vs, FULLSCREEN_TRI_VS};

/// Units that nothing else keeps a texture in.
pub const LEAF_UNIT: i32 = 22;
pub const SWAY_UNIT: i32 = 23;
/// A sprig and a clump of leaves for each of the eight `trees::LOOK`, then four barks.
const LAYERS: i32 = 20;
const LEAF_SIZE: i32 = 256;

pub struct Trees {
    prog: WebGlProgram,
    photos: [WebGlTexture; 2],
    u_lod: Option<WebGlUniformLocation>,
    u_impostor: Option<WebGlUniformLocation>,
    u_reach: Option<WebGlUniformLocation>,
    u_wind: Option<WebGlUniformLocation>,
    u_near_end: Option<WebGlUniformLocation>,
}

fn paint_leaves(gl: &GL) -> Result<(), String> {
    let tex = gl.create_texture().ok_or("leaf texture failed")?;
    gl.active_texture(GL::TEXTURE0 + LEAF_UNIT as u32);
    gl.bind_texture(GL::TEXTURE_2D_ARRAY, Some(&tex));
    gl.tex_storage_3d(GL::TEXTURE_2D_ARRAY, LEAF_SIZE.ilog2() as i32 - 1, GL::RGBA8, LEAF_SIZE, LEAF_SIZE, LAYERS);
    for (k, v) in [
        (GL::TEXTURE_MIN_FILTER, GL::LINEAR_MIPMAP_LINEAR), (GL::TEXTURE_MAG_FILTER, GL::LINEAR), (GL::TEXTURE_WRAP_S, GL::REPEAT), (GL::TEXTURE_WRAP_T, GL::REPEAT),
    ] {
        gl.tex_parameteri(GL::TEXTURE_2D_ARRAY, k, v as i32);
    }
    let prog = link_program(gl, FULLSCREEN_TRI_VS, &tree_leaves_fs(), "tree_leaves")?;
    let u_layer = gl.get_uniform_location(&prog, "uLayer");
    let vao = create_empty_vao(gl)?;
    let fbo = gl.create_framebuffer().ok_or("leaf fbo failed")?;
    gl.bind_framebuffer(GL::FRAMEBUFFER, Some(&fbo));
    gl.viewport(0, 0, LEAF_SIZE, LEAF_SIZE);
    gl.disable(GL::BLEND);
    gl.disable(GL::DEPTH_TEST);
    gl.disable(GL::CULL_FACE);
    gl.use_program(Some(&prog));
    gl.bind_vertex_array(Some(&vao));
    for layer in 0..LAYERS {
        gl.framebuffer_texture_layer(GL::FRAMEBUFFER, GL::COLOR_ATTACHMENT0, Some(&tex), 0, layer);
        gl.uniform1i(u_layer.as_ref(), layer);
        gl.draw_arrays(GL::TRIANGLES, 0, 3);
    }
    gl.bind_vertex_array(None);
    gl.bind_framebuffer(GL::FRAMEBUFFER, None);
    gl.delete_framebuffer(Some(&fbo));
    gl.delete_program(Some(&prog));
    gl.generate_mipmap(GL::TEXTURE_2D_ARRAY);
    gl.active_texture(GL::TEXTURE0);
    Ok(())
}

fn load_sway(gl: &GL) -> Result<(), String> {
    let tex = gl.create_texture().ok_or("sway texture failed")?;
    gl.active_texture(GL::TEXTURE0 + SWAY_UNIT as u32);
    gl.bind_texture(GL::TEXTURE_2D, Some(&tex));
    let data = js_sys::Float32Array::from(sway::table().as_slice());
    gl.tex_image_2d_with_i32_and_i32_and_i32_and_format_and_type_and_opt_array_buffer_view(
        GL::TEXTURE_2D, 0, GL::RGBA16F as i32, sway::SAMPLES as i32, sway::SPRINGS.len() as i32, 0, GL::RGBA, GL::FLOAT, Some(&data),
    ).map_err(|e| format!("{e:?}"))?;
    for (k, v) in [(GL::TEXTURE_MIN_FILTER, GL::LINEAR), (GL::TEXTURE_MAG_FILTER, GL::LINEAR), (GL::TEXTURE_WRAP_S, GL::REPEAT), (GL::TEXTURE_WRAP_T, GL::CLAMP_TO_EDGE)] {
        gl.tex_parameteri(GL::TEXTURE_2D, k, v as i32);
    }
    gl.active_texture(GL::TEXTURE0);
    Ok(())
}

pub fn set_samplers(gl: &GL, p: &WebGlProgram) {
    gl.use_program(Some(p));
    for (name, unit) in [
        ("uTransmittanceLut", 0), ("uMultiScatterLut", 1), ("uShadowMap", 6), ("uTreeSurf", 11), ("uTreeNorm", 12), ("uLeaves", LEAF_UNIT), ("uSway", SWAY_UNIT),
    ] {
        if let Some(at) = gl.get_uniform_location(p, name) {
            gl.uniform1i(Some(&at), unit);
        }
    }
}

impl Trees {
    /// `simple`: with the leaves of the time before trees grew.
    pub fn new(gl: &GL, meshes: &[BatchedInstMesh], simple: bool, mobile: bool) -> Result<Self, String> {
        debug_assert_eq!(meshes.len(), SHAPES * VARIANTS);
        paint_leaves(gl)?;
        load_sway(gl)?;
        let photos = crate::tree_impostors::photograph_trees(gl, meshes, simple, mobile)?;
        let prog = link_program(gl, &tree_vs(), &tree_fs(simple), "trees")?;
        bind_ubo_block(gl, &prog, "FrameUBO", 0);
        bind_ubo_block(gl, &prog, "ShadowUBO", 1);
        set_samplers(gl, &prog);
        let u = |name: &str| gl.get_uniform_location(&prog, name);
        Ok(Self {
            u_lod: u("uLodParams"), u_impostor: u("uImpostor"), u_reach: u("uTreeReach"), u_wind: u("uWind"), u_near_end: u("uNearEnd"),
            photos, prog,
        })
    }

    /// Puts photographs of splats (`seamoon_core::splats::photographs`) in the place of those of a mesh.
    pub fn hang(&self, gl: &GL, kind: usize, variant: usize, photos: &[u8]) {
        use crate::tree_impostors::BANK;
        use seamoon_core::splats::{PHOTO, PHOTO_ELEVATIONS_DEG, PHOTO_SIDES};
        let (w, h) = ((PHOTO * PHOTO_SIDES) as i32, (PHOTO * PHOTO_ELEVATIONS_DEG.len()) as i32);
        gl.active_texture(GL::TEXTURE11);
        for (t, data) in self.photos.iter().zip(photos.chunks_exact(photos.len() / 2)) {
            gl.bind_texture(GL::TEXTURE_2D, Some(t));
            let _ = gl.tex_sub_image_2d_with_i32_and_i32_and_u32_and_type_and_opt_u8_array(GL::TEXTURE_2D, 0, (kind % BANK) as i32 * w, (variant + kind / BANK * VARIANTS) as i32 * h, w, h, GL::RGBA, GL::UNSIGNED_BYTE, Some(data));
            gl.generate_mipmap(GL::TEXTURE_2D);
        }
        gl.bind_texture(GL::TEXTURE_2D, None);
        gl.active_texture(GL::TEXTURE0);
    }

    pub fn bind_photos(&self, gl: &GL) {
        for (k, t) in self.photos.iter().enumerate() {
            gl.active_texture(GL::TEXTURE11 + k as u32);
            gl.bind_texture(GL::TEXTURE_2D, Some(t));
        }
    }

    /// Every twig close by, light meshes further off, then photographs. `splats`: which of them are drawn as splats instead.
    pub fn draw(&self, gl: &GL, scatter: &GpuScatterSystem, mobile: bool, quality: u8, splats: Option<&[bool]>) -> usize {
        let mut calls = 0;
        let (near_in, near_out) = GpuScatterSystem::near_lod_dist(mobile, quality);
        let (close_in, close_out) = scatter.close_lod_dist(quality);
        gl.disable(GL::CULL_FACE);
        gl.use_program(Some(&self.prog));
        gl.uniform1f(self.u_reach.as_ref(), GpuScatterSystem::max_scatter_dist(mobile, quality) as f32 * scatter.tree_reach);
        gl.uniform4fv_with_f32_array(self.u_wind.as_ref(), &scatter.wind);
        gl.uniform1f(self.u_near_end.as_ref(), near_in);
        for (meshes, band, far) in [
            (&scatter.close_trees[..], [0.0, 0.0, close_in, close_out], 0.0),
            (&scatter.trees[..], [close_in, close_out, near_in, near_out], 0.0),
            (std::slice::from_ref(&scatter.impostors), [near_in, near_out, 0.0, 0.0], 1.0),
        ] {
            gl.uniform4fv_with_f32_array(self.u_lod.as_ref(), &band);
            gl.uniform1f(self.u_impostor.as_ref(), far);
            for (_, t) in meshes.iter().enumerate().filter(|(i, t)| t.inst_count > 0 && (far > 0.5 || !splats.is_some_and(|s| s[*i]))) {
                gl.bind_vertex_array(Some(&t.vao));
                let count = if far > 0.5 { seamoon_core::scatter::IMPOSTOR_QUAD_INDICES as i32 } else { t.index_count };
                gl.draw_elements_instanced_with_i32(GL::TRIANGLES, count, GL::UNSIGNED_SHORT, 0, t.inst_count);
                calls += 1;
            }
        }
        gl.enable(GL::CULL_FACE);
        calls
    }
}
