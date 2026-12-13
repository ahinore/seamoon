//! Hillaire 2020 Physical Sky Atmosphere LUT System in Raw WebGL2.
//! Precomputes Transmittance (256x64) & Multi-Scattering (32x32) once at boot,
//! and refreshes Sky-View LUT (192x108 desktop / 128x64 mobile) cheaply per frame.

use web_sys::{WebGl2RenderingContext as GL, WebGlProgram, WebGlUniformLocation, WebGlVertexArrayObject};
use crate::gl_utils::{link_program, ColorRenderTarget, FloatCaps};
use crate::shaders::{FULLSCREEN_TRI_VS, MULTISCATTER_FS, SKYVIEW_FS, TRANSMITTANCE_FS};

pub struct AtmosphereLuts {
    pub transmittance: ColorRenderTarget,
    pub multiscatter: ColorRenderTarget,
    pub skyview: ColorRenderTarget,
    skyview_prog: WebGlProgram,
    u_t_lut: Option<WebGlUniformLocation>,
    u_ms_lut: Option<WebGlUniformLocation>,
    u_cam_alt_km: Option<WebGlUniformLocation>,
    u_sun_zenith_cos: Option<WebGlUniformLocation>,
    u_sun_intensity: Option<WebGlUniformLocation>,
    last_alt_km: f32,
    last_sun_cos: f32,
}

impl AtmosphereLuts {
    pub fn new(gl: &GL, empty_vao: &WebGlVertexArrayObject, caps: &FloatCaps, mobile: bool) -> Result<Self, String> {
        let trans_rt = ColorRenderTarget::new(gl, 256, 64, caps)?;
        let ms_rt = ColorRenderTarget::new(gl, 32, 32, caps)?;
        let (sv_w, sv_h) = if mobile { (128, 64) } else { (192, 108) };
        let sv_rt = ColorRenderTarget::new(gl, sv_w, sv_h, caps)?;

        let trans_prog = link_program(gl, FULLSCREEN_TRI_VS, TRANSMITTANCE_FS, "atmo_trans")?;
        let ms_prog = link_program(gl, FULLSCREEN_TRI_VS, MULTISCATTER_FS, "atmo_ms")?;
        let sv_prog = link_program(gl, FULLSCREEN_TRI_VS, SKYVIEW_FS, "atmo_skyview")?;

        gl.disable(GL::DEPTH_TEST);
        gl.disable(GL::CULL_FACE);
        gl.bind_vertex_array(Some(empty_vao));

        // 1. Precompute Transmittance LUT (once!)
        gl.bind_framebuffer(GL::FRAMEBUFFER, Some(&trans_rt.fbo));
        gl.viewport(0, 0, trans_rt.width, trans_rt.height);
        gl.use_program(Some(&trans_prog));
        gl.draw_arrays(GL::TRIANGLES, 0, 3);

        // 2. Precompute Multi-Scattering LUT (once!)
        gl.bind_framebuffer(GL::FRAMEBUFFER, Some(&ms_rt.fbo));
        gl.viewport(0, 0, ms_rt.width, ms_rt.height);
        gl.use_program(Some(&ms_prog));
        gl.active_texture(GL::TEXTURE0);
        gl.bind_texture(GL::TEXTURE_2D, Some(&trans_rt.color_tex));
        if let Some(loc) = gl.get_uniform_location(&ms_prog, "uTransmittanceLut") {
            gl.uniform1i(Some(&loc), 0);
        }
        gl.draw_arrays(GL::TRIANGLES, 0, 3);

        gl.bind_framebuffer(GL::FRAMEBUFFER, None);
        gl.delete_program(Some(&trans_prog));
        gl.delete_program(Some(&ms_prog));

        let u_t_lut = gl.get_uniform_location(&sv_prog, "uTransmittanceLut");
        let u_ms_lut = gl.get_uniform_location(&sv_prog, "uMultiScatterLut");
        let u_cam_alt_km = gl.get_uniform_location(&sv_prog, "uCamAltKm");
        let u_sun_zenith_cos = gl.get_uniform_location(&sv_prog, "uSunZenithCos");
        let u_sun_intensity = gl.get_uniform_location(&sv_prog, "uSunIntensity");

        Ok(Self {
            transmittance: trans_rt,
            multiscatter: ms_rt,
            skyview: sv_rt,
            skyview_prog: sv_prog,
            u_t_lut,
            u_ms_lut,
            u_cam_alt_km,
            u_sun_zenith_cos,
            u_sun_intensity,
            last_alt_km: -999.0,
            last_sun_cos: -999.0,
        })
    }

    /// Update Sky-View LUT only when altitude or sun elevation changed meaningfully!
    pub fn update_skyview(
        &mut self,
        gl: &GL,
        empty_vao: &WebGlVertexArrayObject,
        cam_alt_km: f32,
        sun_zenith_cos: f32,
        sun_intensity: f32,
    ) {
        if cam_alt_km > 95.0 {
            return;
        }
        let alt_c = cam_alt_km.max(0.002);
        if (alt_c - self.last_alt_km).abs() < 0.005 && (sun_zenith_cos - self.last_sun_cos).abs() < 1e-4 {
            return;
        }
        self.last_alt_km = alt_c;
        self.last_sun_cos = sun_zenith_cos;

        gl.disable(GL::DEPTH_TEST);
        gl.disable(GL::CULL_FACE);
        // Unbind TEXTURE2 before rendering into skyview.fbo so WebGL2 NEVER hits a feedback loop!
        gl.active_texture(GL::TEXTURE2);
        gl.bind_texture(GL::TEXTURE_2D, None);
        gl.bind_framebuffer(GL::FRAMEBUFFER, Some(&self.skyview.fbo));
        gl.viewport(0, 0, self.skyview.width, self.skyview.height);
        gl.use_program(Some(&self.skyview_prog));

        gl.active_texture(GL::TEXTURE0);
        gl.bind_texture(GL::TEXTURE_2D, Some(&self.transmittance.color_tex));
        gl.uniform1i(self.u_t_lut.as_ref(), 0);

        gl.active_texture(GL::TEXTURE1);
        gl.bind_texture(GL::TEXTURE_2D, Some(&self.multiscatter.color_tex));
        gl.uniform1i(self.u_ms_lut.as_ref(), 1);

        gl.uniform1f(self.u_cam_alt_km.as_ref(), alt_c);
        gl.uniform1f(self.u_sun_zenith_cos.as_ref(), sun_zenith_cos);
        gl.uniform1f(self.u_sun_intensity.as_ref(), sun_intensity);

        gl.bind_vertex_array(Some(empty_vao));
        gl.draw_arrays(GL::TRIANGLES, 0, 3);
        gl.bind_framebuffer(GL::FRAMEBUFFER, None);
    }
}
