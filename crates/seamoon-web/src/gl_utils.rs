//! Raw WebGL2 utilities: shader compilation, EXT_clip_control Reversed-Z probe,
//! R11F_G11F_B10F lightweight HDR FBOs, and std140 Uniform Buffer Objects.

use js_sys::{Float32Array, Reflect, Uint16Array, Uint32Array};
use wasm_bindgen::JsValue;
use web_sys::{
    WebGl2RenderingContext as GL, WebGlBuffer, WebGlFramebuffer, WebGlProgram, WebGlShader,
    WebGlTexture, WebGlVertexArrayObject,
};

pub fn compile_shader(gl: &GL, shader_type: u32, src: &str, label: &str) -> Result<WebGlShader, String> {
    let shader = gl
        .create_shader(shader_type)
        .ok_or_else(|| format!("create_shader failed ({label})"))?;
    gl.shader_source(&shader, src);
    gl.compile_shader(&shader);
    if gl
        .get_shader_parameter(&shader, GL::COMPILE_STATUS)
        .as_bool()
        .unwrap_or(false)
    {
        Ok(shader)
    } else {
        let log = gl.get_shader_info_log(&shader).unwrap_or_default();
        gl.delete_shader(Some(&shader));
        Err(format!("Shader compile error [{label}]:\n{log}"))
    }
}

pub const CLOUD_MAP_UNIT: i32 = 24;
pub const CLOUD_AIR_UNIT: i32 = 25;
pub const CLOUD_GRAIN_UNIT: i32 = 26;
pub const CLOUD_WET_UNIT: i32 = 27;

pub fn link_program(gl: &GL, vs_src: &str, fs_src: &str, label: &str) -> Result<WebGlProgram, String> {
    let vs = compile_shader(gl, GL::VERTEX_SHADER, vs_src, &format!("{label}.vs"))?;
    let fs = compile_shader(gl, GL::FRAGMENT_SHADER, fs_src, &format!("{label}.fs"))?;
    let prog = gl
        .create_program()
        .ok_or_else(|| format!("create_program failed ({label})"))?;
    gl.attach_shader(&prog, &vs);
    gl.attach_shader(&prog, &fs);
    gl.link_program(&prog);
    gl.delete_shader(Some(&vs));
    gl.delete_shader(Some(&fs));
    if gl
        .get_program_parameter(&prog, GL::LINK_STATUS)
        .as_bool()
        .unwrap_or(false)
    {
        // These keep a unit of their own in every program
        for (name, unit) in [("uCloudMap", CLOUD_MAP_UNIT), ("uCloudAir", CLOUD_AIR_UNIT), ("uCloudGrain", CLOUD_GRAIN_UNIT), ("uCloudWet", CLOUD_WET_UNIT)] {
            if let Some(at) = gl.get_uniform_location(&prog, name) {
                gl.use_program(Some(&prog));
                gl.uniform1i(Some(&at), unit);
            }
        }
        // The fine map of leaves that WebGPU draws has a unit to itself
    if let Some(at) = gl.get_uniform_location(&prog, "uLeafShade") {
        gl.use_program(Some(&prog));
        gl.uniform1i(Some(&at), crate::gpu_splats::LEAF_SHADE_UNIT);
    }
    Ok(prog)
    } else {
        let log = gl.get_program_info_log(&prog).unwrap_or_default();
        gl.delete_program(Some(&prog));
        Err(format!("Program link error [{label}]:\n{log}"))
    }
}

/// Bind a Uniform Block in `prog` to binding index `slot`.
pub fn bind_ubo_block(gl: &GL, prog: &WebGlProgram, name: &str, slot: u32) {
    let idx = gl.get_uniform_block_index(prog, name);
    if idx != GL::INVALID_INDEX {
        gl.uniform_block_binding(prog, idx, slot);
    }
}

/// Probe `EXT_clip_control` and activate `LOWER_LEFT_EXT, ZERO_TO_ONE_EXT` for Reversed-Z.
/// Returns `true` if Reversed-Z is active, `false` for Forward-Z fallback (e.g. iOS Safari).
pub fn init_clip_control(gl: &GL, force_forward_z: bool) -> bool {
    if force_forward_z {
        return false;
    }
    let ext = match gl.get_extension("EXT_clip_control") {
        Ok(Some(ext)) => ext,
        _ => return false,
    };
    let lower_left = Reflect::get(&ext, &JsValue::from_str("LOWER_LEFT_EXT"))
        .ok()
        .and_then(|v| v.as_f64())
        .unwrap_or(0x8CA1 as f64);
    let zero_to_one = Reflect::get(&ext, &JsValue::from_str("ZERO_TO_ONE_EXT"))
        .ok()
        .and_then(|v| v.as_f64())
        .unwrap_or(0x935F as f64);
    let func = match Reflect::get(&ext, &JsValue::from_str("clipControlEXT")) {
        Ok(f) if f.is_function() => js_sys::Function::from(f),
        _ => return false,
    };
    func.call2(&ext, &JsValue::from_f64(lower_left), &JsValue::from_f64(zero_to_one))
        .is_ok()
}

/// Enable float / half-float color render targets & linear filtering extensions.
pub struct FloatCaps {
    pub r11f_renderable: bool,
    pub rgba16f_renderable: bool,
}

pub fn probe_float_caps(gl: &GL) -> FloatCaps {
    let color_float = gl.get_extension("EXT_color_buffer_float").ok().flatten().is_some();
    let color_half = gl.get_extension("EXT_color_buffer_half_float").ok().flatten().is_some();
    let _ = gl.get_extension("OES_texture_float_linear");
    let _ = gl.get_extension("OES_texture_half_float_linear");
    FloatCaps {
        r11f_renderable: color_float,
        rgba16f_renderable: color_float || color_half,
    }
}

pub struct RgbaRenderTarget {
    pub fbo: WebGlFramebuffer,
    pub color_tex: WebGlTexture,
    pub width: i32,
    pub height: i32,
}

impl RgbaRenderTarget {
    pub fn new(gl: &GL, width: i32, height: i32, caps: &FloatCaps) -> Result<Self, String> {
        let w = width.max(1);
        let h = height.max(1);
        let fbo = gl.create_framebuffer().ok_or("create_framebuffer rgba failed")?;
        let tex = gl.create_texture().ok_or("create_texture rgba failed")?;
        gl.bind_texture(GL::TEXTURE_2D, Some(&tex));
        gl.tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_MIN_FILTER, GL::LINEAR as i32);
        gl.tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_MAG_FILTER, GL::LINEAR as i32);
        gl.tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_WRAP_S, GL::CLAMP_TO_EDGE as i32);
        gl.tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_WRAP_T, GL::CLAMP_TO_EDGE as i32);

        let (internal, ty) = if caps.rgba16f_renderable {
            (GL::RGBA16F as i32, GL::HALF_FLOAT)
        } else {
            (GL::RGBA8 as i32, GL::UNSIGNED_BYTE)
        };
        gl.tex_image_2d_with_i32_and_i32_and_i32_and_format_and_type_and_opt_array_buffer_view(
            GL::TEXTURE_2D, 0, internal, w, h, 0, GL::RGBA, ty, None,
        ).map_err(|e| format!("tex_image_2d rgba failed: {e:?}"))?;

        gl.bind_framebuffer(GL::FRAMEBUFFER, Some(&fbo));
        gl.framebuffer_texture_2d(GL::FRAMEBUFFER, GL::COLOR_ATTACHMENT0, GL::TEXTURE_2D, Some(&tex), 0);
        let status = gl.check_framebuffer_status(GL::FRAMEBUFFER);
        gl.bind_framebuffer(GL::FRAMEBUFFER, None);
        if status != GL::FRAMEBUFFER_COMPLETE {
            return Err(format!("RgbaRenderTarget incomplete: 0x{status:x}"));
        }
        Ok(Self { fbo, color_tex: tex, width: w, height: h })
    }

    pub fn dispose(&self, gl: &GL) {
        gl.delete_texture(Some(&self.color_tex));
        gl.delete_framebuffer(Some(&self.fbo));
    }
}

/// Guaranteed-renderable RGBA8 offscreen target (100% WebGL2 & iOS Safari safe) for TAA post & ping-pong history.
pub struct LdrRenderTarget {
    pub fbo: WebGlFramebuffer,
    pub color_tex: WebGlTexture,
}

impl LdrRenderTarget {
    pub fn new(gl: &GL, width: i32, height: i32) -> Result<Self, String> {
        let w = width.max(1);
        let h = height.max(1);
        let fbo = gl.create_framebuffer().ok_or("create_framebuffer ldr failed")?;
        let tex = gl.create_texture().ok_or("create_texture ldr failed")?;
        gl.bind_texture(GL::TEXTURE_2D, Some(&tex));
        gl.tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_MIN_FILTER, GL::LINEAR as i32);
        gl.tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_MAG_FILTER, GL::LINEAR as i32);
        gl.tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_WRAP_S, GL::CLAMP_TO_EDGE as i32);
        gl.tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_WRAP_T, GL::CLAMP_TO_EDGE as i32);
        gl.tex_image_2d_with_i32_and_i32_and_i32_and_format_and_type_and_opt_array_buffer_view(
            GL::TEXTURE_2D, 0, GL::RGBA8 as i32, w, h, 0, GL::RGBA, GL::UNSIGNED_BYTE, None,
        ).map_err(|e| format!("tex_image_2d ldr failed: {e:?}"))?;

        gl.bind_framebuffer(GL::FRAMEBUFFER, Some(&fbo));
        gl.framebuffer_texture_2d(GL::FRAMEBUFFER, GL::COLOR_ATTACHMENT0, GL::TEXTURE_2D, Some(&tex), 0);
        let status = gl.check_framebuffer_status(GL::FRAMEBUFFER);
        gl.bind_framebuffer(GL::FRAMEBUFFER, None);
        if status != GL::FRAMEBUFFER_COMPLETE {
            return Err(format!("LdrRenderTarget incomplete: 0x{status:x}"));
        }
        Ok(Self { fbo, color_tex: tex })
    }

    pub fn dispose(&self, gl: &GL) {
        gl.delete_texture(Some(&self.color_tex));
        gl.delete_framebuffer(Some(&self.fbo));
    }
}

pub struct ColorRenderTarget {
    pub fbo: WebGlFramebuffer,
    pub color_tex: WebGlTexture,
    pub width: i32,
    pub height: i32,
}

impl ColorRenderTarget {
    pub fn new(gl: &GL, width: i32, height: i32, caps: &FloatCaps) -> Result<Self, String> {
        let fbo = gl.create_framebuffer().ok_or("create_framebuffer failed")?;
        let tex = gl.create_texture().ok_or("create_texture failed")?;
        gl.bind_texture(GL::TEXTURE_2D, Some(&tex));
        gl.tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_MIN_FILTER, GL::LINEAR as i32);
        gl.tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_MAG_FILTER, GL::LINEAR as i32);
        gl.tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_WRAP_S, GL::CLAMP_TO_EDGE as i32);
        gl.tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_WRAP_T, GL::CLAMP_TO_EDGE as i32);

        let (internal, fmt, ty) = if caps.r11f_renderable {
            (GL::R11F_G11F_B10F as i32, GL::RGB, GL::UNSIGNED_INT_10F_11F_11F_REV)
        } else if caps.rgba16f_renderable {
            (GL::RGBA16F as i32, GL::RGBA, GL::HALF_FLOAT)
        } else {
            (GL::RGBA8 as i32, GL::RGBA, GL::UNSIGNED_BYTE)
        };
        gl.tex_image_2d_with_i32_and_i32_and_i32_and_format_and_type_and_opt_array_buffer_view(
            GL::TEXTURE_2D, 0, internal, width, height, 0, fmt, ty, None,
        ).map_err(|e| format!("tex_image_2d LUT failed: {e:?}"))?;

        gl.bind_framebuffer(GL::FRAMEBUFFER, Some(&fbo));
        gl.framebuffer_texture_2d(GL::FRAMEBUFFER, GL::COLOR_ATTACHMENT0, GL::TEXTURE_2D, Some(&tex), 0);
        let status = gl.check_framebuffer_status(GL::FRAMEBUFFER);
        gl.bind_framebuffer(GL::FRAMEBUFFER, None);
        if status != GL::FRAMEBUFFER_COMPLETE {
            return Err(format!("ColorRenderTarget incomplete: 0x{status:x}"));
        }
        Ok(Self { fbo, color_tex: tex, width, height })
    }

    pub fn dispose(&self, gl: &GL) {
        gl.delete_texture(Some(&self.color_tex));
        gl.delete_framebuffer(Some(&self.fbo));
    }
}

pub struct SceneRenderTarget {
    pub fbo: WebGlFramebuffer,
    pub color_tex: WebGlTexture,
    pub depth_tex: WebGlTexture,
    pub width: i32,
    pub height: i32,
    pub uses_r11f: bool,
}

impl SceneRenderTarget {
    pub fn new(gl: &GL, width: i32, height: i32, caps: &FloatCaps) -> Result<Self, String> {
        let w = width.max(1);
        let h = height.max(1);
        let fbo = gl.create_framebuffer().ok_or("create_framebuffer scene failed")?;
        let color_tex = gl.create_texture().ok_or("create_texture scene color failed")?;
        let depth_tex = gl.create_texture().ok_or("create_texture scene depth failed")?;

        // Prefer 32-bit R11F_G11F_B10F HDR (50% less TBDR bandwidth on iPhone than RGBA16F!)
        let (internal, fmt, ty, uses_r11f) = if caps.r11f_renderable {
            (GL::R11F_G11F_B10F as i32, GL::RGB, GL::UNSIGNED_INT_10F_11F_11F_REV, true)
        } else if caps.rgba16f_renderable {
            (GL::RGBA16F as i32, GL::RGBA, GL::HALF_FLOAT, false)
        } else {
            (GL::RGBA8 as i32, GL::RGBA, GL::UNSIGNED_BYTE, false)
        };

        gl.bind_texture(GL::TEXTURE_2D, Some(&color_tex));
        gl.tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_MIN_FILTER, GL::LINEAR as i32);
        gl.tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_MAG_FILTER, GL::LINEAR as i32);
        gl.tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_WRAP_S, GL::CLAMP_TO_EDGE as i32);
        gl.tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_WRAP_T, GL::CLAMP_TO_EDGE as i32);
        gl.tex_image_2d_with_i32_and_i32_and_i32_and_format_and_type_and_opt_array_buffer_view(
            GL::TEXTURE_2D, 0, internal, w, h, 0, fmt, ty, None,
        ).map_err(|e| format!("scene color tex alloc failed: {e:?}"))?;

        gl.bind_texture(GL::TEXTURE_2D, Some(&depth_tex));
        gl.tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_MIN_FILTER, GL::NEAREST as i32);
        gl.tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_MAG_FILTER, GL::NEAREST as i32);
        gl.tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_WRAP_S, GL::CLAMP_TO_EDGE as i32);
        gl.tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_WRAP_T, GL::CLAMP_TO_EDGE as i32);
        gl.tex_image_2d_with_i32_and_i32_and_i32_and_format_and_type_and_opt_array_buffer_view(
            GL::TEXTURE_2D, 0, GL::DEPTH_COMPONENT32F as i32, w, h, 0, GL::DEPTH_COMPONENT, GL::FLOAT, None,
        ).map_err(|e| format!("scene depth tex alloc failed: {e:?}"))?;

        gl.bind_framebuffer(GL::FRAMEBUFFER, Some(&fbo));
        gl.framebuffer_texture_2d(GL::FRAMEBUFFER, GL::COLOR_ATTACHMENT0, GL::TEXTURE_2D, Some(&color_tex), 0);
        gl.framebuffer_texture_2d(GL::FRAMEBUFFER, GL::DEPTH_ATTACHMENT, GL::TEXTURE_2D, Some(&depth_tex), 0);
        let status = gl.check_framebuffer_status(GL::FRAMEBUFFER);
        gl.bind_framebuffer(GL::FRAMEBUFFER, None);
        if status != GL::FRAMEBUFFER_COMPLETE {
            return Err(format!("SceneRenderTarget incomplete: 0x{status:x}"));
        }
        Ok(Self { fbo, color_tex, depth_tex, width: w, height: h, uses_r11f })
    }

    pub fn dispose(&self, gl: &GL) {
        gl.delete_texture(Some(&self.color_tex));
        gl.delete_texture(Some(&self.depth_tex));
        gl.delete_framebuffer(Some(&self.fbo));
    }
}

/// Upload a `&[f32]` slice directly from WASM linear memory with zero intermediate JS copy.
pub fn upload_f32_buffer(gl: &GL, target: u32, buf: &WebGlBuffer, data: &[f32], usage: u32) {
    gl.bind_buffer(target, Some(buf));
    unsafe {
        let view = Float32Array::view(data);
        gl.buffer_data_with_array_buffer_view(target, &view, usage);
    }
}

pub fn update_f32_buffer_sub(gl: &GL, target: u32, buf: &WebGlBuffer, data: &[f32]) {
    gl.bind_buffer(target, Some(buf));
    unsafe {
        let view = Float32Array::view(data);
        gl.buffer_sub_data_with_i32_and_array_buffer_view(target, 0, &view);
    }
}

pub fn upload_u16_buffer(gl: &GL, target: u32, buf: &WebGlBuffer, data: &[u16], usage: u32) {
    gl.bind_buffer(target, Some(buf));
    unsafe {
        let view = Uint16Array::view(data);
        gl.buffer_data_with_array_buffer_view(target, &view, usage);
    }
}

pub fn upload_u32_buffer(gl: &GL, target: u32, buf: &WebGlBuffer, data: &[u32], usage: u32) {
    gl.bind_buffer(target, Some(buf));
    unsafe {
        let view = Uint32Array::view(data);
        gl.buffer_data_with_array_buffer_view(target, &view, usage);
    }
}

/// Empty VAO used for attribute-less fullscreen triangle passes (`gl_VertexID` 0..2).
pub fn create_empty_vao(gl: &GL) -> Result<WebGlVertexArrayObject, String> {
    gl.create_vertex_array().ok_or_else(|| "create_vertex_array failed".into())
}

/// Draw the letters of all languages, each once: `ATLAS_COLS` side by side in cells of 64 pixels. Two more rows of cells
/// follow: the words as letter numbers (see `Atlas::table`), read by the shader texel by texel, and nothing.
/// Mipmapped so distant signs average out instead of sparkling.
pub fn build_sign_atlas(gl: &GL) -> Result<WebGlTexture, String> {
    use seamoon_core::languages::{Shape, NARROW};
    use seamoon_core::signs::{atlas, ATLAS_COLS};
    use wasm_bindgen::JsCast;
    const CELL: f64 = 64.0;
    let signs = atlas();
    let rows = signs.glyphs.len().div_ceil(ATLAS_COLS);
    let (w, h) = (CELL * ATLAS_COLS as f64, CELL * (rows + 2) as f64);
    let err = |_| "sign atlas canvas failed".to_string();
    let doc = web_sys::window().and_then(|w| w.document()).ok_or("no document")?;
    let canvas: web_sys::HtmlCanvasElement =
        doc.create_element("canvas").map_err(err)?.dyn_into().map_err(|_| "not a canvas")?;
    canvas.set_width(w as u32);
    canvas.set_height(h as u32);
    let ctx: web_sys::CanvasRenderingContext2d =
        canvas.get_context("2d").map_err(err)?.ok_or("no 2d context")?.dyn_into().map_err(|_| "not 2d")?;
    ctx.set_fill_style_str("#000");
    ctx.fill_rect(0.0, 0.0, w, h);
    ctx.set_fill_style_str("#fff");
    ctx.set_stroke_style_str("#fff");
    ctx.set_font("bold 52px \"Yu Gothic\",\"Hiragino Kaku Gothic ProN\",\"Noto Sans CJK JP\",\"Noto Sans JP\",\"Meiryo\",sans-serif");
    ctx.set_text_align("center");
    ctx.set_text_baseline("middle");
    ctx.set_line_width(11.0);
    ctx.set_line_join("round");
    ctx.set_line_cap("round");
    for (i, g) in signs.glyphs.iter().enumerate() {
        ctx.save();
        ctx.translate((i % ATLAS_COLS) as f64 * CELL, (i / ATLAS_COLS) as f64 * CELL).map_err(err)?;
        ctx.begin_path();
        ctx.rect(0.0, 0.0, CELL, CELL);
        ctx.clip();
        // Narrow letters are drawn wide, as the sign will squeeze them
        let wide = if g.narrow { NARROW } else { 1.0 };
        ctx.scale(1.0 / wide, 1.0).map_err(err)?;
        match g.shape {
            Shape::Font { ch, upright } => {
                ctx.translate(CELL * 0.5 * wide, CELL * 0.5).map_err(err)?;
                if upright {
                    // Vertical setting: the long-vowel bar stands upright
                    ctx.rotate(std::f64::consts::FRAC_PI_2).map_err(err)?;
                }
                ctx.fill_text_with_max_width(&ch.to_string(), 0.0, 3.0, if g.narrow { 39.0 } else { CELL }).map_err(err)?;
            }
            Shape::Strokes(path) => {
                ctx.scale(CELL / 100.0, CELL / 100.0).map_err(err)?;
                ctx.stroke_with_path(&web_sys::Path2d::new_with_path_string(path).map_err(err)?);
            }
        }
        ctx.restore();
    }
    let tex = gl.create_texture().ok_or("sign atlas texture failed")?;
    gl.bind_texture(GL::TEXTURE_2D, Some(&tex));
    gl.tex_image_2d_with_u32_and_u32_and_html_canvas_element(
        GL::TEXTURE_2D, 0, GL::R8 as i32, GL::RED, GL::UNSIGNED_BYTE, &canvas,
    ).map_err(err)?;
    let table = signs.table();
    gl.tex_sub_image_2d_with_i32_and_i32_and_u32_and_type_and_opt_u8_array(
        GL::TEXTURE_2D, 0, 0, h as i32 - CELL as i32, w as i32, (table.len() / w as usize) as i32, GL::RED, GL::UNSIGNED_BYTE, Some(&table),
    ).map_err(err)?;
    gl.generate_mipmap(GL::TEXTURE_2D);
    gl.tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_MIN_FILTER, GL::LINEAR_MIPMAP_LINEAR as i32);
    gl.tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_MAG_FILTER, GL::LINEAR as i32);
    gl.tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_WRAP_S, GL::CLAMP_TO_EDGE as i32);
    gl.tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_WRAP_T, GL::CLAMP_TO_EDGE as i32);
    Ok(tex)
}
