//! Four-legged animals on the GPU: three nets for each kind, made by a worker when the first of a kind comes into sight,
//! and shells of hair for those close by.

use seamoon_core::creature::{build, facts, made, CREATURE_FLOATS, LEVELS};
use seamoon_core::critter::{self, CRITTER_FLOATS};
use seamoon_core::tiles::TileKey;
use seamoon_core::wild::WILD_STRIDE;
use seamoon_core::wild_mesh::Beast;
use web_sys::{WebGl2RenderingContext as GL, WebGlBuffer, WebGlProgram, WebGlUniformLocation, WebGlVertexArrayObject};

use crate::gl_utils::{upload_f32_buffer, upload_u16_buffer};
use crate::jobs::{JobKind, JobQueue};

struct Net {
    vao: WebGlVertexArrayObject,
    _vbo: WebGlBuffer,
    _ibo: WebGlBuffer,
    indices: i32,
}

struct Kind {
    /// Drawn by the second program, for all that do not go on four legs.
    other: bool,
    size: f32,
    hair: f32,
    rows: Vec<f32>,
    nets: [Option<Net>; LEVELS.len()],
}

/// A row of instances drawn with one net.
struct Run { kind: usize, level: usize, first: i32, count: i32, hairy: i32 }

/// Places of the uniforms in one program.
pub struct Slots { facts: Option<WebGlUniformLocation>, shell: Option<WebGlUniformLocation>, hairy: Option<WebGlUniformLocation> }

impl Slots {
    pub fn of(gl: &GL, p: &WebGlProgram) -> Slots {
        let at = |n: &str| gl.get_uniform_location(p, n);
        Slots { facts: at("uF"), shell: at("uShell"), hairy: at("uHairy") }
    }
}

pub struct Creatures {
    kinds: Vec<Option<Kind>>,
    inst: WebGlBuffer,
    all: Vec<f32>,
    runs: Vec<Run>,
    shade: Vec<Run>,
    /// Kinds and levels that are wanted and missing.
    missing: Vec<(usize, usize)>,
    mobile: bool,
    /// Layers of hair.
    pub layers: u32,
}

/// Net as bytes, for the way from a worker.
pub fn encode(key: TileKey) -> Vec<u8> {
    let (k, q) = (Beast::ALL[key.ix as usize], LEVELS[key.iy as usize]);
    let (v, i) = if made(k) { build(k, q) } else { critter::build(k, q) };
    let mut out = Vec::with_capacity(4 + v.len() * 4 + i.len() * 2);
    out.extend((v.len() as u32).to_le_bytes());
    v.iter().for_each(|x| out.extend(x.to_le_bytes()));
    i.iter().for_each(|x| out.extend(x.to_le_bytes()));
    out
}

impl Creatures {
    pub fn new(gl: &GL, mobile: bool) -> Result<Self, String> {
        let kinds = Beast::ALL.iter().map(|k| {
            let nets = [None, None, None];
            Some(if made(*k) {
                let f = facts(*k);
                Kind { other: false, size: f.size, hair: f.hair, rows: f.pack().to_vec(), nets }
            } else {
                let f = critter::traits(*k);
                Kind { other: true, size: f.size, hair: 0.0, rows: f.rows.as_flattened().to_vec(), nets }
            })
        }).collect();
        Ok(Self { kinds, inst: gl.create_buffer().ok_or("creatures")?, all: Vec::new(), runs: Vec::new(), shade: Vec::new(), missing: Vec::new(), mobile, layers: 0 })
    }

    pub fn accept(&mut self, gl: &GL, key: TileKey, bytes: &[u8]) {
        let Some(Some(kind)) = self.kinds.get_mut(key.ix as usize) else { return };
        let n = u32::from_le_bytes(bytes[..4].try_into().unwrap()) as usize;
        let v: Vec<f32> = bytes[4..4 + n * 4].chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        let i: Vec<u16> = bytes[4 + n * 4..].chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
        let (Some(vao), Some(vbo), Some(ibo)) = (gl.create_vertex_array(), gl.create_buffer(), gl.create_buffer()) else { return };
        gl.bind_vertex_array(Some(&vao));
        upload_f32_buffer(gl, GL::ARRAY_BUFFER, &vbo, &v, GL::STATIC_DRAW);
        upload_u16_buffer(gl, GL::ELEMENT_ARRAY_BUFFER, &ibo, &i, GL::STATIC_DRAW);
        let wide = if kind.other { CRITTER_FLOATS } else { CREATURE_FLOATS } as i32 * 4;
        for (loc, n, at) in [(0, 3, 0), (1, 3, 12), (2, 4, 24), (6, 4, 40), (7, 2, 56)].into_iter().take(4 + kind.other as usize) {
            gl.enable_vertex_attrib_array(loc);
            gl.vertex_attrib_pointer_with_i32(loc, n, GL::FLOAT, false, wide, at);
        }
        for loc in 3..6 {
            gl.enable_vertex_attrib_array(loc);
            gl.vertex_attrib_divisor(loc, 1);
        }
        gl.bind_vertex_array(None);
        kind.nets[key.iy as usize] = Some(Net { vao, _vbo: vbo, _ibo: ibo, indices: i.len() as i32 });
    }

    /// Asks for one missing net.
    pub fn fetch(&mut self, gl: &GL, jobs: &mut JobQueue) {
        let Some((k, l)) = self.missing.first().copied() else { return };
        let key = TileKey { face: 0, level: 0, ix: k as u32, iy: l as u32 };
        if jobs.is_async() {
            jobs.request(JobKind::Creature, key, 0);
        } else {
            self.accept(gl, key, &encode(key));
        }
    }

    /// Takes over the instances of the kinds it can draw: `lists` holds those near and far of every kind and is emptied of them.
    pub fn take(&mut self, gl: &GL, lists: &mut [[Vec<f32>; 2]], eye: [f32; 3]) {
        self.all.clear();
        self.runs.clear();
        self.shade.clear();
        self.missing.clear();
        for (k, kind) in self.kinds.iter().enumerate() {
            let Some(kind) = kind else { continue };
            let [near, far] = &mut lists[k];
            if near.is_empty() && far.is_empty() {
                continue;
            }
            let size = kind.size;
            let steps = if self.mobile { [3.0, 11.0] } else { [6.5, 22.0] };
            // By distance in their own sizes
            let d = |i: &[f32]| (0..3).map(|c| (i[c] - eye[c]).powi(2)).sum::<f32>().sqrt() / (i[3] * size);
            let level = |d: f32| steps.iter().position(|s| d < *s).unwrap_or(2);
            let mut found: Vec<(usize, f32, &[f32])> = near.chunks_exact(WILD_STRIDE).chain(far.chunks_exact(WILD_STRIDE)).map(|i| { let d = d(i); (level(d), d, i) }).collect();
            found.sort_by(|a, b| a.1.total_cmp(&b.1));
            // The plainest first: it shows them all
            let want = [2, 1, 0].into_iter().filter(|l| *l == 2 || found.iter().any(|f| f.0 == *l));
            self.missing.extend(want.filter(|l| kind.nets[*l].is_none()).map(|l| (k, l)));
            if kind.nets.iter().all(Option::is_none) {
                continue;
            }
            let have = |l: usize| (l..3).chain((0..l).rev()).find(|l| kind.nets[*l].is_some()).unwrap();
            let hairy = self.hairy(kind.hair);
            for f in &found {
                let l = have(f.0);
                let first = (self.all.len() / WILD_STRIDE) as i32;
                let wool = (f.0 == 0 && f.1 * f.2[3] * size < hairy) as i32;
                self.all.extend_from_slice(f.2);
                match self.runs.last_mut() {
                    Some(r) if r.kind == k && r.level == l => { r.count += 1; r.hairy += wool; }
                    _ => self.runs.push(Run { kind: k, level: l, first, count: 1, hairy: wool }),
                }
            }
            let first = (self.all.len() / WILD_STRIDE) as i32;
            self.all.extend_from_slice(near);
            self.shade.push(Run { kind: k, level: have(if self.mobile { 2 } else { 1 }), first, count: (near.len() / WILD_STRIDE) as i32, hairy: 0 });
            near.clear();
            far.clear();
        }
        if !self.all.is_empty() {
            upload_f32_buffer(gl, GL::ARRAY_BUFFER, &self.inst, &self.all, GL::DYNAMIC_DRAW);
        }
    }

    /// Up to where hair is drawn (m).
    fn hairy(&self, hair: f32) -> f32 { if self.layers == 0 || hair < 0.0045 { 0.0 } else { (hair * 330.0).clamp(3.0, 14.0) } }

    /// Whether there are any of the kinds with four legs, or of the others.
    pub fn any(&self, other: bool) -> bool { self.runs.iter().any(|r| self.kinds[r.kind].as_ref().is_some_and(|k| k.other == other)) }

    pub fn draw(&self, gl: &GL, at: &Slots, shadow: bool, other: bool) -> usize {
        let mut calls = 0;
        for r in if shadow { &self.shade } else { &self.runs } {
            let Some(kind) = &self.kinds[r.kind] else { continue };
            if kind.other != other { continue }
            let Some(net) = &kind.nets[r.level] else { continue };
            if r.count == 0 {
                continue;
            }
            gl.bind_vertex_array(Some(&net.vao));
            gl.bind_buffer(GL::ARRAY_BUFFER, Some(&self.inst));
            for k in 0..3 {
                gl.vertex_attrib_pointer_with_i32(3 + k, 4, GL::FLOAT, false, WILD_STRIDE as i32 * 4, r.first * WILD_STRIDE as i32 * 4 + k as i32 * 16);
            }
            gl.uniform4fv_with_f32_array(at.facts.as_ref(), &kind.rows);
            if !shadow {
                gl.uniform1f(at.shell.as_ref(), 0.0);
                gl.uniform1f(at.hairy.as_ref(), if r.level == 0 { self.hairy(kind.hair) } else { 0.0 });
            }
            gl.draw_elements_instanced_with_i32(GL::TRIANGLES, net.indices, GL::UNSIGNED_SHORT, 0, r.count);
            calls += 1;
            if !shadow && r.hairy > 0 && r.level == 0 {
                for l in 1..=self.layers {
                    gl.uniform1f(at.shell.as_ref(), l as f32 / self.layers as f32);
                    gl.draw_elements_instanced_with_i32(GL::TRIANGLES, net.indices, GL::UNSIGNED_SHORT, 0, r.hairy);
                    calls += 1;
                }
            }
        }
        calls
    }
}
