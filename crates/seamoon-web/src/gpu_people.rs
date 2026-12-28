//! People on the GPU: four nets, fine for those close by and plain for those far off.

use seamoon_core::figure::{build_figure, FIGURE_FLOATS};
use seamoon_core::living_city::ACTOR_INSTANCE_STRIDE;
use web_sys::{WebGl2RenderingContext as GL, WebGlBuffer, WebGlVertexArrayObject};

use crate::gl_utils::{upload_f32_buffer, upload_u16_buffer};

const NETS: usize = 4;
fn fineness(mobile: bool) -> [f32; NETS] { [if mobile { 0.72 } else { 1.0 }, 0.45, 0.22, 0.10] }
/// A dot of the finest shadow map is as wide as a hand is long, so the plainest net will do, and only so far (m).
const SHADOWS: f32 = 90.0;

struct Net {
    vao: WebGlVertexArrayObject,
    _vbo: WebGlBuffer,
    _ibo: WebGlBuffer,
    inst: WebGlBuffer,
    indices: i32,
    count: i32,
    list: Vec<f32>,
}

pub struct People {
    nets: Vec<Net>,
    /// The plainest once more, for shadows.
    shade: Net,
    /// Up to where the first nets are used (m).
    reach: [f32; NETS - 1],
}

thread_local! {
    /// Shaping them takes a while, and the engine is started twice (see `web/start.ts`).
    static SHAPES: std::cell::OnceCell<Vec<(Vec<f32>, Vec<u16>)>> = const { std::cell::OnceCell::new() };
}

impl People {
    pub fn new(gl: &GL, mobile: bool) -> Result<Self, String> {
        let mut nets = SHAPES.with(|s| {
            let s = s.get_or_init(|| fineness(mobile).iter().map(|q| build_figure(*q)).collect());
            s.iter().chain(s.last()).map(|(v, i)| {
            let vao = gl.create_vertex_array().ok_or("people vao")?;
            let [vbo, ibo, inst] = [(); 3].map(|_| gl.create_buffer());
            let (vbo, ibo, inst) = (vbo.ok_or("people vbo")?, ibo.ok_or("people ibo")?, inst.ok_or("people instances")?);
            gl.bind_vertex_array(Some(&vao));
            upload_f32_buffer(gl, GL::ARRAY_BUFFER, &vbo, v, GL::STATIC_DRAW);
            upload_u16_buffer(gl, GL::ELEMENT_ARRAY_BUFFER, &ibo, i, GL::STATIC_DRAW);
            for (loc, n, at) in [(0, 3, 0), (1, 3, 12), (2, 4, 24), (7, 4, 40), (8, 4, 56)] {
                gl.enable_vertex_attrib_array(loc);
                gl.vertex_attrib_pointer_with_i32(loc, n, GL::FLOAT, false, FIGURE_FLOATS as i32 * 4, at);
            }
            gl.bind_buffer(GL::ARRAY_BUFFER, Some(&inst));
            for k in 0..4 {
                gl.enable_vertex_attrib_array(3 + k);
                gl.vertex_attrib_pointer_with_i32(3 + k, 4, GL::FLOAT, false, ACTOR_INSTANCE_STRIDE as i32 * 4, k as i32 * 16);
                gl.vertex_attrib_divisor(3 + k, 1);
            }
            gl.bind_vertex_array(None);
            Ok(Net { vao, _vbo: vbo, _ibo: ibo, inst, indices: i.len() as i32, count: 0, list: Vec::new() })
        }).collect::<Result<Vec<_>, String>>()
        })?;
        let shade = nets.pop().ok_or("people")?;
        Ok(Self { nets, shade, reach: if mobile { [4.0, 12.0, 34.0] } else { [8.0, 26.0, 62.0] } })
    }

    /// `all`: instances as actors have them; `eye` in the same frame, `tan`: half the picture's diagonal at 1 m.
    pub fn upload(&mut self, gl: &GL, all: &[f32], eye: [f32; 3], ahead: [f32; 3], tan: f32) {
        for n in self.nets.iter_mut().chain([&mut self.shade]) {
            n.list.clear();
        }
        let (c, s) = { let l = (1.0 + tan * tan).sqrt(); (1.0 / l, tan / l) };
        for i in all.chunks_exact(ACTOR_INSTANCE_STRIDE) {
            // The middle of the body
            let to: [f32; 3] = std::array::from_fn(|k| i[k] + i[8 + k] * 0.9 - eye[k]);
            let d = to.iter().map(|x| x * x).sum::<f32>().sqrt();
            if d < SHADOWS {
                self.shade.list.extend_from_slice(i);
            }
            let deep: f32 = (0..3).map(|k| to[k] * ahead[k]).sum();
            let aside = (d * d - deep * deep).max(0.0).sqrt();
            if aside * c - deep * s > 1.6 {
                continue;
            }
            let k = self.reach.iter().position(|r| d < *r).unwrap_or(NETS - 1);
            self.nets[k].list.extend_from_slice(i);
        }
        for n in self.nets.iter_mut().chain([&mut self.shade]) {
            n.count = (n.list.len() / ACTOR_INSTANCE_STRIDE) as i32;
            if n.count > 0 {
                upload_f32_buffer(gl, GL::ARRAY_BUFFER, &n.inst, &n.list, GL::DYNAMIC_DRAW);
            }
        }
    }

    pub fn any(&self) -> bool { self.nets.iter().any(|n| n.count > 0) }

    pub fn casts(&self) -> bool { self.shade.count > 0 }

    pub fn draw(&self, gl: &GL, shadow: bool) -> usize {
        let mut calls = 0;
        for n in if shadow { std::slice::from_ref(&self.shade) } else { &self.nets[..] } {
            if n.count > 0 {
                gl.bind_vertex_array(Some(&n.vao));
                gl.draw_elements_instanced_with_i32(GL::TRIANGLES, n.indices, GL::UNSIGNED_SHORT, 0, n.count);
                calls += 1;
            }
        }
        calls
    }
}
