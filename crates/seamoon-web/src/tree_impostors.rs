//! Photographs the 3D tree meshes at start-up, so that far trees (one quad each) look like the near ones.
//!
//! Atlas: two banks one above the other, of eight shapes each. In a bank 4 columns for each `trees::Shape` (its 4 sides) x 4 rows (camera elevation 0, 25, 50, 80 degrees) for each
//! of the trees that differ in growth.
//! Texture 0 holds leaf variation, bough occlusion, leaf/bark and coverage; texture 1 the normal in the frame of the
//! card (right, up, towards the camera) and the height within the tree. Both are premultiplied by coverage: empty
//! texels are zero, so averaging them in mipmaps stays correct after dividing by it.

use seamoon_core::tree_growth::VARIANTS;
use web_sys::{WebGl2RenderingContext as GL, WebGlTexture};

use crate::gl_utils::link_program;
use crate::gpu_scatter::BatchedInstMesh;
use crate::shaders::{tree_bake_fs, tree_bake_vs};

/// Shapes side by side.
pub const BANK: usize = 8;
/// `tree_vs` picks and blends the rows by the same angles.
const ELEVATIONS_DEG: [f32; 4] = [0.0, 25.0, 50.0, 80.0];

pub fn photograph_trees(gl: &GL, trees: &[BatchedInstMesh], simple: bool, mobile: bool) -> Result<[WebGlTexture; 2], String> {
    let tile = if mobile { 96 } else { seamoon_core::splats::PHOTO as i32 };
    let (w, h) = (tile * 4 * BANK as i32, tile * (ELEVATIONS_DEG.len() * VARIANTS * (trees.len() / VARIANTS).div_ceil(BANK)) as i32);
    let prog = link_program(gl, &tree_bake_vs(), &tree_bake_fs(simple), "tree_photo")?;
    crate::gpu_trees::set_samplers(gl, &prog);
    gl.active_texture(GL::TEXTURE11);
    let u_bake = gl.get_uniform_location(&prog, "uBake");
    let fbo = gl.create_framebuffer().ok_or("tree photo fbo failed")?;
    gl.bind_framebuffer(GL::FRAMEBUFFER, Some(&fbo));
    let depth = gl.create_renderbuffer().ok_or("tree photo depth failed")?;
    gl.bind_renderbuffer(GL::RENDERBUFFER, Some(&depth));
    gl.renderbuffer_storage(GL::RENDERBUFFER, GL::DEPTH_COMPONENT16, w, h);
    gl.framebuffer_renderbuffer(GL::FRAMEBUFFER, GL::DEPTH_ATTACHMENT, GL::RENDERBUFFER, Some(&depth));
    let mips = 5; // down to 8 texels per tile, before neighbours blend into each other
    let mut texs = Vec::with_capacity(2);
    let targets = js_sys::Array::new();
    for attachment in [GL::COLOR_ATTACHMENT0, GL::COLOR_ATTACHMENT1] {
        let tex = gl.create_texture().ok_or("tree photo texture failed")?;
        gl.bind_texture(GL::TEXTURE_2D, Some(&tex));
        gl.tex_storage_2d(GL::TEXTURE_2D, mips, GL::RGBA8, w, h);
        gl.tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_MIN_FILTER, GL::LINEAR_MIPMAP_LINEAR as i32);
        gl.tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_MAG_FILTER, GL::LINEAR as i32);
        gl.tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_WRAP_S, GL::CLAMP_TO_EDGE as i32);
        gl.tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_WRAP_T, GL::CLAMP_TO_EDGE as i32);
        gl.framebuffer_texture_2d(GL::FRAMEBUFFER, attachment, GL::TEXTURE_2D, Some(&tex), 0);
        targets.push(&attachment.into());
        texs.push(tex);
    }
    gl.draw_buffers(&targets);
    let status = gl.check_framebuffer_status(GL::FRAMEBUFFER);
    if status != GL::FRAMEBUFFER_COMPLETE {
        return Err(format!("tree photo framebuffer incomplete: 0x{status:x}"));
    }

    gl.viewport(0, 0, w, h);
    gl.disable(GL::BLEND);
    gl.disable(GL::CULL_FACE);
    gl.enable(GL::DEPTH_TEST);
    gl.depth_mask(true);
    gl.depth_func(GL::LESS);
    gl.clear_depth(1.0);
    gl.clear_color(0.0, 0.0, 0.0, 0.0);
    gl.clear(GL::COLOR_BUFFER_BIT | GL::DEPTH_BUFFER_BIT);
    gl.use_program(Some(&prog));
    for (i, mesh) in trees.iter().enumerate() {
        let (kind, variant) = (i / VARIANTS, i % VARIANTS);
        gl.bind_vertex_array(Some(&mesh.vao));
        for side in 0..4 {
            for (row, elev) in ELEVATIONS_DEG.iter().enumerate() {
                gl.viewport(((kind % BANK) as i32 * 4 + side) * tile, (row + (variant + kind / BANK * VARIANTS) * ELEVATIONS_DEG.len()) as i32 * tile, tile, tile);
                let azimuth = side as f32 * std::f32::consts::FRAC_PI_2 + 0.4;
                gl.uniform4f(u_bake.as_ref(), azimuth, elev.to_radians(), kind as f32, if simple { 0.12 + 0.24 * side as f32 } else { 0.4 });
                gl.draw_elements_with_i32(GL::TRIANGLES, mesh.index_count, GL::UNSIGNED_SHORT, 0);
            }
        }
    }
    gl.bind_vertex_array(None);
    gl.bind_framebuffer(GL::FRAMEBUFFER, None);
    for tex in &texs {
        gl.bind_texture(GL::TEXTURE_2D, Some(tex));
        gl.generate_mipmap(GL::TEXTURE_2D);
    }
    gl.bind_texture(GL::TEXTURE_2D, None);
    gl.delete_framebuffer(Some(&fbo));
    gl.delete_renderbuffer(Some(&depth));
    gl.delete_program(Some(&prog));
    texs.try_into().map_err(|_| "tree photo textures".to_string())
}
