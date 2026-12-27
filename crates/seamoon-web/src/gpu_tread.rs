//! Hands the maps of footprints and ruts (`seamoon_core::tread`) to the shader of the ground.

use seamoon_core::flight::FlightSim;
use seamoon_core::tread::{Treads, LEVEL, SIZE};
use web_sys::{WebGl2RenderingContext as GL, WebGlTexture};

pub const TREAD_UNIT: i32 = 29;

pub struct GpuTread {
    treads: Treads,
    texture: WebGlTexture,
}

impl GpuTread {
    pub fn new(gl: &GL) -> Result<Self, String> {
        let texture = gl.create_texture().ok_or("create_texture treads failed")?;
        gl.active_texture(GL::TEXTURE0 + TREAD_UNIT as u32);
        gl.bind_texture(GL::TEXTURE_2D_ARRAY, Some(&texture));
        gl.tex_storage_3d(GL::TEXTURE_2D_ARRAY, 7, GL::R8, SIZE as i32, SIZE as i32, 2);
        for (k, v) in [
            (GL::TEXTURE_MIN_FILTER, GL::LINEAR_MIPMAP_LINEAR), (GL::TEXTURE_MAG_FILTER, GL::LINEAR),
            (GL::TEXTURE_WRAP_S, GL::CLAMP_TO_EDGE), (GL::TEXTURE_WRAP_T, GL::CLAMP_TO_EDGE),
        ] {
            gl.tex_parameteri(GL::TEXTURE_2D_ARRAY, k, v as i32);
        }
        Ok(Self { treads: Treads::default(), texture })
    }

    /// The first two pairs are the axes of the maps, the last says whether there is anything on them.
    pub fn update(&mut self, gl: &GL, sim: &FlightSim) -> Result<[f32; 20], String> {
        self.treads.follow(sim);
        let mut out = [0.0; 20];
        if sim.on_moon || !self.treads.any() {
            return Ok(out);
        }
        gl.active_texture(GL::TEXTURE0 + TREAD_UNIT as u32);
        gl.bind_texture(GL::TEXTURE_2D_ARRAY, Some(&self.texture));
        gl.pixel_storei(GL::UNPACK_ALIGNMENT, 4);
        let mut changed = false;
        for (k, m) in self.treads.maps.iter_mut().enumerate() {
            let Some((a, b)) = m.fresh.take() else { continue };
            gl.tex_sub_image_3d_with_opt_u8_array(
                GL::TEXTURE_2D_ARRAY, 0, 0, a as i32, k as i32, SIZE as i32, (b - a) as i32, 1, GL::RED, GL::UNSIGNED_BYTE, Some(&m.cells[a * SIZE..b * SIZE]),
            ).map_err(|e| format!("tread upload failed: {e:?}"))?;
            changed = true;
        }
        if changed {
            gl.generate_mipmap(GL::TEXTURE_2D_ARRAY);
        }
        out[..16].copy_from_slice(&self.treads.axes(sim.origin));
        out[16] = 1.0;
        out[17] = LEVEL as f32 / 255.0;
        Ok(out)
    }
}
