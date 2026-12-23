//! Street furniture of the cells around the viewer: one mesh and one instanced draw call per kind.

use seamoon_core::furniture::{kind_of, Item, ItemBlock, ItemMeshes, ITEM_STRIDE};
use web_sys::{WebGl2RenderingContext as GL, WebGlBuffer, WebGlUniformLocation, WebGlVertexArrayObject};

use crate::gl_utils::{upload_f32_buffer, upload_u16_buffer};
use crate::gpu_scatter::ViewCull;

/// Items this close cast shadows (m), whether in view or not.
const SHADOW_M: f32 = 75.0;
/// A list is good until the viewer has moved this far (m) or turned by this angle (as sine).
const SLACK_M: f32 = 1.5;
const SLACK_TURN: f32 = 0.04;

#[derive(Default)]
struct Kind {
    /// Those casting shadows, and the others.
    near: Vec<f32>,
    far: Vec<f32>,
}

pub struct ItemLayer {
    vao: WebGlVertexArrayObject,
    _vbo: WebGlBuffer,
    _ibo: WebGlBuffer,
    inst: WebGlBuffer,
    parts: Vec<(i32, i32)>,
    kinds: Vec<Kind>,
    /// First instance, number near, number in all.
    runs: Vec<[i32; 3]>,
    all: Vec<f32>,
    pub count: usize,
    /// Viewer, view and cells of the list in use.
    seen: Option<([f32; 3], ViewCull, f64)>,
}

impl ItemLayer {
    pub fn new(gl: &GL) -> Result<Self, String> {
        let m = ItemMeshes::all();
        let vao = gl.create_vertex_array().ok_or("item vao")?;
        let [vbo, ibo, inst] = [(); 3].map(|_| gl.create_buffer());
        let (vbo, ibo, inst) = (vbo.ok_or("item vbo")?, ibo.ok_or("item ibo")?, inst.ok_or("item instances")?);
        gl.bind_vertex_array(Some(&vao));
        upload_f32_buffer(gl, GL::ARRAY_BUFFER, &vbo, &m.verts, GL::STATIC_DRAW);
        upload_u16_buffer(gl, GL::ELEMENT_ARRAY_BUFFER, &ibo, &m.indices, GL::STATIC_DRAW);
        for (loc, n, at) in [(0, 3, 0), (1, 3, 12), (2, 4, 24)] {
            gl.enable_vertex_attrib_array(loc);
            gl.vertex_attrib_pointer_with_i32(loc, n, GL::FLOAT, false, 40, at);
        }
        for loc in 3..5 {
            gl.enable_vertex_attrib_array(loc);
            gl.vertex_attrib_divisor(loc, 1);
        }
        gl.bind_vertex_array(None);
        let kinds = m.parts.iter().map(|_| Kind::default()).collect::<Vec<_>>();
        Ok(Self { vao, _vbo: vbo, _ibo: ibo, inst, runs: vec![[0; 3]; kinds.len()], parts: m.parts, kinds, all: Vec::new(), count: 0, seen: None })
    }

    /// Collect what is in view or close by. `cells` gives position (relative to the origin), items and blocks.
    pub fn gather<'a>(&mut self, gl: &GL, cam: [f32; 3], scale: f32, view: &ViewCull, cells: impl Iterator<Item = ([f32; 3], &'a [f32], &'a [ItemBlock])> + Clone) {
        let mark = cells.clone().fold(0.0, |s, (rel, items, _)| s * 1.0001 + rel[0] as f64 + rel[2] as f64 * 1.7 + items.len() as f64 * 0.013);
        if let Some((at, v, m)) = &self.seen {
            let moved = (0..3).map(|k| (at[k] - cam[k]).powi(2)).sum::<f32>();
            if *m == mark && moved < SLACK_M * SLACK_M && v.turned(view) < SLACK_TURN {
                return;
            }
        }
        self.seen = Some((cam, *view, mark));
        for k in &mut self.kinds {
            k.near.clear();
            k.far.clear();
        }
        let reach2: Vec<f32> = Item::ALL.iter().map(|i| (i.reach() * scale).powi(2)).collect();
        let far2 = |p: [f32; 3]| (p[0] - cam[0]).powi(2) + (p[1] - cam[1]).powi(2) + (p[2] - cam[2]).powi(2);
        for (rel, items, blocks) in cells {
            for b in blocks {
                let c = [0, 1, 2].map(|k| b.center[k] + rel[k]);
                let d2 = far2(c);
                let close = d2 < (SHADOW_M + b.radius).powi(2);
                if !close && !view.visible(c, b.radius + SLACK_M + d2.sqrt() * SLACK_TURN, b.reach * scale) {
                    continue;
                }
                let first = b.first as usize * ITEM_STRIDE;
                for i in items[first..first + b.count as usize * ITEM_STRIDE].chunks_exact(ITEM_STRIDE) {
                    let p = [i[0] + rel[0], i[1] + rel[1], i[2] + rel[2]];
                    let (d2, kind) = (far2(p), kind_of(i[7]));
                    let list = if d2 < SHADOW_M * SHADOW_M {
                        &mut self.kinds[kind].near
                    } else if d2 < reach2[kind] {
                        &mut self.kinds[kind].far
                    } else {
                        continue;
                    };
                    list.extend_from_slice(&[p[0], p[1], p[2], i[3], i[4], i[5], i[6], i[7]]);
                }
            }
        }
        self.all.clear();
        for (k, run) in self.kinds.iter().zip(&mut self.runs) {
            let first = self.all.len() / ITEM_STRIDE;
            self.all.extend_from_slice(&k.near);
            self.all.extend_from_slice(&k.far);
            *run = [first as i32, (k.near.len() / ITEM_STRIDE) as i32, (self.all.len() / ITEM_STRIDE - first) as i32];
        }
        self.count = self.all.len() / ITEM_STRIDE;
        if self.count > 0 {
            upload_f32_buffer(gl, GL::ARRAY_BUFFER, &self.inst, &self.all, GL::DYNAMIC_DRAW);
        }
    }

    fn draw_run(&self, gl: &GL, kind: usize, count: i32) {
        // WebGL 2 has no base instance
        let at = self.runs[kind][0] * ITEM_STRIDE as i32 * 4;
        gl.vertex_attrib_pointer_with_i32(3, 4, GL::FLOAT, false, 32, at);
        gl.vertex_attrib_pointer_with_i32(4, 4, GL::FLOAT, false, 32, at + 16);
        let (first, n) = self.parts[kind];
        gl.draw_elements_instanced_with_i32(GL::TRIANGLES, n, GL::UNSIGNED_SHORT, first * 2, count);
    }

    fn draw_with(&self, gl: &GL, mut f: impl FnMut(usize) -> i32) -> usize {
        if self.count == 0 {
            return 0;
        }
        gl.bind_vertex_array(Some(&self.vao));
        gl.bind_buffer(GL::ARRAY_BUFFER, Some(&self.inst));
        let mut calls = 0;
        for kind in 0..self.runs.len() {
            let n = f(kind);
            if n > 0 {
                self.draw_run(gl, kind, n);
                calls += 1;
            }
        }
        calls
    }

    pub fn draw(&self, gl: &GL, u_fade: Option<&WebGlUniformLocation>, scale: f32) -> usize {
        self.draw_with(gl, |k| {
            let n = self.runs[k][2];
            if n > 0 {
                let r = Item::ALL[k].reach() * scale;
                gl.uniform2f(u_fade, r * 0.78, r);
            }
            n
        })
    }

    pub fn draw_shadow(&self, gl: &GL) -> usize {
        self.draw_with(gl, |k| if Item::ALL[k] == Item::Wires { 0 } else { self.runs[k][1] })
    }
}
