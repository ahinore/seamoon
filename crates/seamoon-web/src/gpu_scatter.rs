//! Batched GPU Instanced Renderer for Multi-Species 2-Tier LOD Forests & 3D Procedural Cities.
//! - Near/Mid (< 880m desktop / < 580m mobile): Detailed branching Conifers (1 drawcall) + Broadleafs (1 drawcall)
//! - Far (740m .. 19 km): camera-facing quads textured with photographs of the same 3D trees (1 drawcall)
//! - Anchored to canonical `SCATTER_LEVEL = 13` cells with 1-cell/frame build budget & dirty-checked VBO uploads!

use std::collections::VecDeque;
use seamoon_core::quick::{HashMap, HashSet};
use seamoon_core::craft::{Craft, Shown};
use seamoon_core::flight::{FlightMode, FlightSim};
use seamoon_core::hero_building::{build_hero_building_mesh, build_storey_mesh, local_in_building, EnterableSpec, Tower, HERO_VERTEX_STRIDE};
use seamoon_core::living_city::{
    build_all_actor_meshes, pack_buggy_wheel_state, populate_trains, train_cars, TrainCell,
    populate_cell_wildlife_and_boats, push_actor_instance, push_actor_instance_full,
    push_actor_instance_morph, ActorKind, ACTOR_INSTANCE_STRIDE, ACTOR_VERTEX_STRIDE,
    NUM_ACTOR_KINDS,
};
use seamoon_core::hop::Outlook;
use seamoon_core::math::DVec3;
use seamoon_core::settlement::CityHubInfo;
use seamoon_core::city_plan::dir_to_tangent;
use seamoon_core::road_bed::FINE_M;
use seamoon_core::road_net::{guardrail_push, SurfaceHit};
use seamoon_core::tree_growth::{self, VARIANTS};
use seamoon_core::trees::{shape_index, Shape, SHAPES};
use seamoon_core::scatter::{
    build_tree_impostor_mesh, TileScatter, INSTANCE_STRIDE_FLOATS, SCATTER_LEVEL,
};
use seamoon_core::tiles::{cube_to_sphere_dir, sphere_dir_to_tile_key, TileKey};
use seamoon_core::terrain::{terrain_height, R_EARTH};
use seamoon_core::voxel_city::{
    build_all_voxel_archetypes, build_far_building_unit_mesh, FIRST_CROWN, FIRST_MONUMENT, NUM_ENTERABLE_ARCHETYPES, NUM_VOXEL_ARCHETYPES,
    VOXEL_VERTEX_STRIDE,
};
use web_sys::{WebGl2RenderingContext as GL, WebGlBuffer, WebGlUniformLocation, WebGlVertexArrayObject};
use seamoon_core::jobs::{build_cell, CellBuild, MeshChunk, PackedMesh};
use crate::jobs::{JobKind, JobQueue};
use crate::gl_utils::{upload_f32_buffer, upload_u16_buffer, upload_u32_buffer};

pub struct BatchedInstMesh {
    pub vao: WebGlVertexArrayObject,
    _vbo: WebGlBuffer,
    _ibo: WebGlBuffer,
    pub inst_vbo: WebGlBuffer,
    pub index_count: i32,
    pub inst_count: i32,
    scratch: Vec<f32>,
}

impl BatchedInstMesh {
    /// `is_tree = true`: stride of `tree_growth` (`pos3 + norm3 + uvPart3` at `loc 0, 1, 2`, wind at `loc 5`)
    /// `is_tree = false`: 8-float voxel building stride (`pos3 + norm3 + matAo2` at `loc 0, 1, 2`)
    fn new(gl: &GL, verts: &[f32], indices: &[u16], is_tree: bool, init_cap: usize) -> Result<Self, String> {
        let vao = gl.create_vertex_array().ok_or("inst vao failed")?;
        let vbo = gl.create_buffer().ok_or("inst vbo failed")?;
        let ibo = gl.create_buffer().ok_or("inst ibo failed")?;
        let inst_vbo = gl.create_buffer().ok_or("inst instance vbo failed")?;

        gl.bind_vertex_array(Some(&vao));
        upload_f32_buffer(gl, GL::ARRAY_BUFFER, &vbo, verts, GL::STATIC_DRAW);
        upload_u16_buffer(gl, GL::ELEMENT_ARRAY_BUFFER, &ibo, indices, GL::STATIC_DRAW);

        let v_stride = ((if is_tree { tree_growth::STRIDE } else { VOXEL_VERTEX_STRIDE }) * 4) as i32;
        gl.enable_vertex_attrib_array(0);
        gl.vertex_attrib_pointer_with_i32(0, 3, GL::FLOAT, false, v_stride, 0);
        gl.enable_vertex_attrib_array(1);
        gl.vertex_attrib_pointer_with_i32(1, 3, GL::FLOAT, false, v_stride, 12);
        gl.enable_vertex_attrib_array(2);
        gl.vertex_attrib_pointer_with_i32(2, if is_tree { 3 } else { 2 }, GL::FLOAT, false, v_stride, 24);
        if is_tree {
            gl.enable_vertex_attrib_array(5);
            gl.vertex_attrib_pointer_with_i32(5, 4, GL::FLOAT, false, v_stride, 36);
        }

        gl.bind_buffer(GL::ARRAY_BUFFER, Some(&inst_vbo));
        let i_stride = (INSTANCE_STRIDE_FLOATS * 4) as i32;
        gl.enable_vertex_attrib_array(3);
        gl.vertex_attrib_pointer_with_i32(3, 4, GL::FLOAT, false, i_stride, 0);
        gl.vertex_attrib_divisor(3, 1);
        gl.enable_vertex_attrib_array(4);
        gl.vertex_attrib_pointer_with_i32(4, 4, GL::FLOAT, false, i_stride, 16);
        gl.vertex_attrib_divisor(4, 1);

        gl.bind_vertex_array(None);

        Ok(Self {
            vao,
            _vbo: vbo,
            _ibo: ibo,
            inst_vbo,
            index_count: indices.len() as i32,
            inst_count: 0,
            scratch: Vec::with_capacity(init_cap * INSTANCE_STRIDE_FLOATS),
        })
    }

    pub fn begin_frame(&mut self) {
        self.scratch.clear();
        self.inst_count = 0;
    }

    #[inline]
    pub fn push_one(&mut self, src: &[f32], b: usize, tile_rel: [f32; 3], max_instances: usize) {
        if (self.inst_count as usize) >= max_instances {
            return;
        }
        self.scratch.push(src[b] + tile_rel[0]);
        self.scratch.push(src[b + 1] + tile_rel[1]);
        self.scratch.push(src[b + 2] + tile_rel[2]);
        self.scratch.push(src[b + 3]);
        self.scratch.push(src[b + 4]);
        self.scratch.push(src[b + 5]);
        self.scratch.push(src[b + 6]);
        self.scratch.push(src[b + 7]);
        self.inst_count += 1;
    }

    /// Push a Tier-1 Voxel building flagged with `-scale_xz` so `voxel_bldg_vs` smoothly crossfades it
    /// out into its promoted Tier-0 Enterable Hero Building across `[hero_in, hero_out]`!
    #[inline]
    pub fn push_one_hero_fading(&mut self, src: &[f32], b: usize, tile_rel: [f32; 3], max_instances: usize) {
        if (self.inst_count as usize) >= max_instances {
            return;
        }
        self.scratch.push(src[b] + tile_rel[0]);
        self.scratch.push(src[b + 1] + tile_rel[1]);
        self.scratch.push(src[b + 2] + tile_rel[2]);
        self.scratch.push(-src[b + 3].abs());
        self.scratch.push(src[b + 4]);
        self.scratch.push(src[b + 5]);
        self.scratch.push(src[b + 6]);
        self.scratch.push(src[b + 7]);
        self.inst_count += 1;
    }

    pub fn push_tile(&mut self, src: &[f32], tile_rel: [f32; 3], max_instances: usize) {
        let count = src.len() / INSTANCE_STRIDE_FLOATS;
        for i in 0..count {
            if (self.inst_count as usize) >= max_instances {
                break;
            }
            self.push_one(src, i * INSTANCE_STRIDE_FLOATS, tile_rel, max_instances);
        }
    }

    /// Nearest first, so that what they hide need not be lit.
    /// What was packed last, `INSTANCE_STRIDE_FLOATS` for each.
    pub fn instances(&self) -> &[f32] {
        &self.scratch
    }

    pub fn sort_from(&mut self, eye: [f32; 3]) {
        let n = INSTANCE_STRIDE_FLOATS;
        let far = |c: &[f32]| (0..3).map(|k| (c[k] - eye[k]).powi(2)).sum::<f32>();
        let mut order: Vec<(f32, usize)> = self.scratch.chunks_exact(n).enumerate().map(|(i, c)| (far(c), i)).collect();
        order.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        self.scratch = order.iter().flat_map(|&(_, i)| self.scratch[i * n..(i + 1) * n].iter().copied()).collect();
    }

    pub fn upload(&self, gl: &GL) {
        if self.inst_count > 0 {
            upload_f32_buffer(gl, GL::ARRAY_BUFFER, &self.inst_vbo, &self.scratch, GL::DYNAMIC_DRAW);
        }
    }
}

/// Immutable GPU mesh for one L13 cell, uploaded once and placed with a cell-offset uniform.
/// (Previously every road/prop vertex was re-copied on the CPU and re-uploaded whenever the camera moved.)
pub struct StaticMesh {
    vao: WebGlVertexArrayObject,
    vbo: WebGlBuffer,
    ibo: WebGlBuffer,
    index_count: i32,
    /// Index ranges grouped by ~200 m blocks: `(first index, count, cell-relative centre, radius)`.
    chunks: Vec<MeshChunk>,
}

/// Camera frustum in origin-relative metres, for culling pieces of static cell meshes.
#[derive(Clone, Copy)]
pub struct ViewCull {
    cam: [f32; 3],
    planes: [[f32; 3]; 5],
}

impl ViewCull {
    pub fn new(cam: DVec3, right: DVec3, up: DVec3, fwd: DVec3, fov_y: f64, aspect: f64) -> Self {
        // A few degrees of slack covers TAA jitter and geometry moved by the vertex shader
        let tv = (fov_y * 0.5).tan() * 1.06;
        let th = tv * aspect.max(0.2);
        let n = |v: DVec3| v.normalize().to_f32();
        Self {
            cam: cam.to_f32(),
            planes: [
                n(fwd),
                n(fwd.scale(th).add(right)),
                n(fwd.scale(th).sub(right)),
                n(fwd.scale(tv).add(up)),
                n(fwd.scale(tv).sub(up)),
            ],
        }
    }

    /// Sine of the largest angle between the sides of two views.
    pub fn turned(&self, o: &ViewCull) -> f32 {
        let side = |(a, b): (&[f32; 3], &[f32; 3])| (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f32>();
        self.planes.iter().zip(&o.planes).map(side).fold(0.0, f32::max).sqrt()
    }

    /// Whether a sphere at an origin-relative position can be seen at all.
    pub fn sees(&self, c: DVec3, r: f64) -> bool {
        self.visible(c.to_f32(), r as f32, f32::MAX)
    }

    pub fn visible(&self, c: [f32; 3], r: f32, max_dist: f32) -> bool {
        let d = [c[0] - self.cam[0], c[1] - self.cam[1], c[2] - self.cam[2]];
        let reach = max_dist + r;
        d[0] * d[0] + d[1] * d[1] + d[2] * d[2] < reach * reach
            && self.planes.iter().all(|p| p[0] * d[0] + p[1] * d[1] + p[2] * d[2] > -r)
    }
}

#[derive(Clone, Copy, PartialEq)]
pub enum MeshLayout {
    Road,
    Prop,
}

impl StaticMesh {
    pub fn upload(gl: &GL, m: &PackedMesh, layout: MeshLayout) -> Option<Self> {
        if m.indices.is_empty() {
            return None;
        }
        let (vao, vbo, ibo) = (gl.create_vertex_array()?, gl.create_buffer()?, gl.create_buffer()?);
        gl.bind_vertex_array(Some(&vao));
        upload_f32_buffer(gl, GL::ARRAY_BUFFER, &vbo, &m.verts, GL::STATIC_DRAW);
        upload_u32_buffer(gl, GL::ELEMENT_ARRAY_BUFFER, &ibo, &m.indices, GL::STATIC_DRAW);
        let bytes = 24;
        for loc in 0..3 {
            gl.enable_vertex_attrib_array(loc);
        }
        gl.vertex_attrib_pointer_with_i32(0, 3, GL::FLOAT, false, bytes, 0);
        gl.vertex_attrib_pointer_with_i32(1, 3, GL::BYTE, true, bytes, 12);
        if layout == MeshLayout::Prop {
            gl.vertex_attrib_pointer_with_i32(2, 4, GL::HALF_FLOAT, false, bytes, 16);
        } else {
            // Road v-coordinate runs to kilometres: keep it full precision, u / kind fit in halves
            gl.vertex_attrib_pointer_with_i32(2, 2, GL::HALF_FLOAT, false, bytes, 16);
            gl.enable_vertex_attrib_array(3);
            gl.vertex_attrib_pointer_with_i32(3, 1, GL::FLOAT, false, bytes, 20);
        }
        gl.bind_vertex_array(None);
        Some(Self { vao, vbo, ibo, index_count: m.indices.len() as i32, chunks: m.chunks.clone() })
    }

    /// Draw only the blocks inside the view and within `max_dist`; returns the draw-call count.
    pub fn draw_visible(&self, gl: &GL, rel: [f32; 3], view: &ViewCull, max_dist: f32) -> usize {
        self.draw_where(gl, |c, r| view.visible([c[0] + rel[0], c[1] + rel[1], c[2] + rel[2]], r, max_dist))
    }

    /// Draw the blocks that `wanted` picks by their middle and radius.
    pub fn draw_where(&self, gl: &GL, wanted: impl Fn([f32; 3], f32) -> bool) -> usize {
        let mut calls = 0;
        let mut run = (0, 0);
        let mut flush = |run: (i32, i32)| {
            if run.1 > 0 {
                if calls == 0 {
                    gl.bind_vertex_array(Some(&self.vao));
                }
                gl.draw_elements_with_i32(GL::TRIANGLES, run.1, GL::UNSIGNED_INT, run.0 * 4);
                calls += 1;
            }
        };
        for &MeshChunk { first, count, center: c, radius: r } in &self.chunks {
            if !wanted(c, r) {
                continue;
            }
            if run.0 + run.1 == first {
                run.1 += count;
            } else {
                flush(run);
                run = (first, count);
            }
        }
        flush(run);
        calls
    }

    pub fn draw(&self, gl: &GL) {
        gl.bind_vertex_array(Some(&self.vao));
        gl.draw_elements_with_i32(GL::TRIANGLES, self.index_count, GL::UNSIGNED_INT, 0);
    }

    pub fn dispose(&self, gl: &GL) {
        gl.delete_vertex_array(Some(&self.vao));
        gl.delete_buffer(Some(&self.vbo));
        gl.delete_buffer(Some(&self.ibo));
    }
}

/// A line-up in the open to judge models by (`SeamoonEngine::parade`).
pub struct Parade {
    pub middle: DVec3,
    pub up: DVec3,
    /// From the eye to the line.
    pub ahead: DVec3,
    pub people: u32,
    pub beasts: std::ops::Range<usize>,
    pub seed: u32,
    pub pose: f32,
    /// Way they look: 0 at the eye, 1 to the side, 2 away.
    pub turn: f64,
    pub lift: f64,
}

impl Parade {
    pub fn at(&self, i: u32, n: u32, gap: f64) -> DVec3 {
        let side = self.ahead.cross(self.up);
        let p = self.middle.add(side.scale((i as f64 - (n as f64 - 1.0) * 0.5) * gap)).normalize();
        p.scale(R_EARTH + seamoon_core::terrain::terrain_height(p.x, p.y, p.z, seamoon_core::road_bed::FINE_M) + self.lift)
    }

    pub fn face(&self, i: u32) -> DVec3 {
        let a = self.turn * std::f64::consts::FRAC_PI_2 + (i % 3) as f64 * 0.12;
        self.ahead.scale(-a.cos()).add(self.ahead.cross(self.up).scale(a.sin()))
    }
}

/// Instanced 3D Voxel Actor Mesh (Cars, Buses, Trucks, Trains, Pedestrians, Player Buggy & Airplane).
pub struct BatchedActorMesh {
    pub vao: WebGlVertexArrayObject,
    _vbo: WebGlBuffer,
    _ibo: WebGlBuffer,
    inst_vbo: WebGlBuffer,
    pub index_count: i32,
    /// So many of them are clear panes, at the end.
    pub clear: i32,
    pub inst_count: i32,
    pub scratch: Vec<f32>,
}

impl BatchedActorMesh {
    /// With `clear` panes that let one see into the vehicle.
    fn new(gl: &GL, verts: &[f32], indices: &[u16], init_cap: usize, clear: bool) -> Result<Self, String> {
        let pane = |t: &&[u16]| clear && { let k = t[0] as usize * ACTOR_VERTEX_STRIDE; seamoon_core::vehicle_body::clear_pane(verts[k + 8], verts[k + 9]) };
        let (panes, solid): (Vec<&[u16]>, Vec<&[u16]>) = indices.chunks_exact(3).partition(pane);
        let clear = panes.len() as i32 * 3;
        let indices = &[solid, panes].concat().concat()[..];
        let vao = gl.create_vertex_array().ok_or("actor vao failed")?;
        let vbo = gl.create_buffer().ok_or("actor vbo failed")?;
        let ibo = gl.create_buffer().ok_or("actor ibo failed")?;
        let inst_vbo = gl.create_buffer().ok_or("actor inst vbo failed")?;

        gl.bind_vertex_array(Some(&vao));
        upload_f32_buffer(gl, GL::ARRAY_BUFFER, &vbo, verts, GL::STATIC_DRAW);
        upload_u16_buffer(gl, GL::ELEMENT_ARRAY_BUFFER, &ibo, indices, GL::STATIC_DRAW);

        let v_stride = (ACTOR_VERTEX_STRIDE * 4) as i32;
        gl.enable_vertex_attrib_array(0);
        gl.vertex_attrib_pointer_with_i32(0, 3, GL::FLOAT, false, v_stride, 0);
        gl.enable_vertex_attrib_array(1);
        gl.vertex_attrib_pointer_with_i32(1, 3, GL::FLOAT, false, v_stride, 12);
        gl.enable_vertex_attrib_array(2);
        gl.vertex_attrib_pointer_with_i32(2, 4, GL::FLOAT, false, v_stride, 24);

        gl.bind_buffer(GL::ARRAY_BUFFER, Some(&inst_vbo));
        let i_stride = (ACTOR_INSTANCE_STRIDE * 4) as i32;
        for loc in 0..4u32 {
            gl.enable_vertex_attrib_array(3 + loc);
            gl.vertex_attrib_pointer_with_i32(3 + loc, 4, GL::FLOAT, false, i_stride, (loc * 16) as i32);
            gl.vertex_attrib_divisor(3 + loc, 1);
        }
        gl.bind_vertex_array(None);

        Ok(Self {
            vao,
            _vbo: vbo,
            _ibo: ibo,
            inst_vbo,
            index_count: indices.len() as i32 - clear,
            clear,
            inst_count: 0,
            scratch: Vec::with_capacity(init_cap * ACTOR_INSTANCE_STRIDE),
        })
    }

    pub fn upload(&mut self, gl: &GL) {
        self.inst_count = (self.scratch.len() / ACTOR_INSTANCE_STRIDE) as i32;
        if self.inst_count > 0 {
            upload_f32_buffer(gl, GL::ARRAY_BUFFER, &self.inst_vbo, &self.scratch, GL::DYNAMIC_DRAW);
        }
    }
}

/// Cars, buses, trucks, the two kinds of railway cars, spacecraft and liners have lighter shapes from this many metres on
/// (of a thing as large as a car, larger ones farther out), made to be right at so many pixels.
const FAR_KINDS: [ActorKind; 7] = [ActorKind::Sedan, ActorKind::Bus, ActorKind::Truck, ActorKind::TrainCar, ActorKind::FreightCar, ActorKind::PlayerSpaceship, ActorKind::Liner];
const FAR_VEHICLES: usize = FAR_KINDS.len();
const FAR_VEHICLE_M: [(f32, usize); 3] = [(32.0, 100), (95.0, 40), (240.0, 20)];

/// How much is left out on phones at the fast setting: 0 nothing more than ever, 1 as they start, 2 where that is still slow.
static EASE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

pub fn ease() -> usize {
    EASE.load(std::sync::atomic::Ordering::Relaxed) as usize
}

/// How far around a point its walls, posts and decks are kept at hand, and how far one may go from there.
const AT_HAND_M: f64 = 44.0;
const AT_HAND_STEP_M: f64 = 24.0;

/// What stands close to where somebody drives or walks. The camera behind them asks for it a dozen times in every frame.
#[derive(Default)]
struct AtHand {
    mid: DVec3,
    changes: u64,
    cells: Vec<(DVec3, [f64; 2], seamoon_core::road_net::CellRoadCollider)>,
}

/// Which static layer of a cell to draw.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum CellLayer {
    Roads = 0,
    Props = 1,
    Landmarks = 2,
    Neon = 3,
}

type HeroKey = (TileKey, u8, u32);
type GpuPart = (WebGlVertexArrayObject, WebGlBuffer, WebGlBuffer, i32);

/// One building waiting to be meshed.
#[derive(Clone)]
struct HeroJob {
    key: HeroKey,
    abs: DVec3,
    width: f64,
    height: f64,
    rot_y: f64,
    seed: f32,
    style_zone: f32,
}

impl HeroJob {
    /// The key and the rest, as `jobs` takes them. All cells are of one level, which leaves room for the kind.
    fn pack(&self) -> (TileKey, crate::jobs::Extra) {
        let (cell, arch, i) = self.key;
        let mut like = crate::jobs::Extra::default();
        for (k, v) in [self.abs.x, self.abs.y, self.abs.z, self.width, self.height, self.rot_y].into_iter().enumerate() {
            (like[2 * k], like[2 * k + 1]) = (v.to_bits() as u32, (v.to_bits() >> 32) as u32);
        }
        (like[12], like[13]) = (self.seed.to_bits(), self.style_zone.to_bits());
        (TileKey { face: cell.face | arch << 3, level: (i & 0xff) as u8, ix: cell.ix | (i >> 8) << 14, iy: cell.iy }, like)
    }

    fn key_of(k: TileKey) -> HeroKey {
        (TileKey { face: k.face & 7, level: SCATTER_LEVEL, ix: k.ix & 0x3fff, iy: k.iy }, k.face >> 3, k.level as u32 | (k.ix >> 14) << 8)
    }
}

/// Executed on a worker: see `HeroJob::pack`.
pub fn hero_mesh(k: TileKey, like: &[u32]) -> Vec<u8> {
    let f = |i: usize| f64::from_bits(like[2 * i] as u64 | (like[2 * i + 1] as u64) << 32);
    let m = build_hero_building_mesh(DVec3::new(f(0), f(1), f(2)), f(3), f(4), f(5), f32::from_bits(like[12]), f32::from_bits(like[13]), k.face >> 3);
    seamoon_core::jobs::encode_hero(&m)
}

/// How far from the threshold a door notices somebody.
const DOOR_SENSES_M: f32 = 2.5;
/// How far outside the walls toys and fruit are still drawn one by one, and furniture still throws shadows.
const FURNITURE_SEEN_M: f64 = 14.0;
const FURNITURE_SHADES_M: f64 = 4.0;

struct GpuHero {
    /// Opaque shell and glass panes: `(vao, vertex buffer, index buffer, index count)`.
    parts: [Option<GpuPart>; 2],
    /// First index of the door leaves in each part.
    leaves: [[u32; 2]; 2],
    furniture: [i32; 3],
    /// How far the camera is outside its walls.
    away: f64,
    /// Threshold, and the way the right leaf slides; both relative to the base.
    door: [f32; 3],
    slide: [f32; 3],
    /// `0..1`
    open: f32,
    radius: f32,
    last_used: u64,
    job: HeroJob,
}

/// The storeys round somebody inside a building: only from there can one see them.
struct Upstairs {
    key: HeroKey,
    storeys: Vec<(usize, GpuPart)>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum HeroPart {
    Opaque = 0,
    Glass = 1,
}

/// Tier-0 enterable buildings. Each mesh is uploaded once, relative to its own base; the base position is a
/// constant vertex attribute, so moving through a city never touches vertex data again.
#[derive(Default)]
pub struct HeroBuildings {
    meshes: HashMap<HeroKey, GpuHero>,
    /// Buildings on show, with their origin-relative base.
    active: Vec<(HeroKey, [f32; 3])>,
    queue: VecDeque<HeroJob>,
    built_since_pack: usize,
    /// What a worker is building.
    asked: HashMap<HeroKey, HeroJob>,
    upstairs: Option<Upstairs>,
}

impl HeroBuildings {
    fn upload_part(gl: &GL, verts: &[f32], indices: &[u32]) -> Option<GpuPart> {
        if indices.is_empty() {
            return None;
        }
        let (vao, vbo, ibo) = (gl.create_vertex_array()?, gl.create_buffer()?, gl.create_buffer()?);
        gl.bind_vertex_array(Some(&vao));
        upload_f32_buffer(gl, GL::ARRAY_BUFFER, &vbo, verts, GL::STATIC_DRAW);
        upload_u32_buffer(gl, GL::ELEMENT_ARRAY_BUFFER, &ibo, indices, GL::STATIC_DRAW);
        // Location 4 (building base) stays disabled: `draw` sets it as a constant
        for (loc, size, offset) in [(0, 3, 0), (1, 3, 12), (2, 2, 24), (3, 3, 32), (5, 3, 56)] {
            gl.enable_vertex_attrib_array(loc);
            gl.vertex_attrib_pointer_with_i32(loc, size, GL::FLOAT, false, (HERO_VERTEX_STRIDE * 4) as i32, offset);
        }
        gl.bind_vertex_array(None);
        Some((vao, vbo, ibo, indices.len() as i32))
    }

    fn build(&mut self, gl: &GL, j: &HeroJob, frame: u64) {
        self.take(gl, j, build_hero_building_mesh(j.abs, j.width, j.height, j.rot_y, j.seed, j.style_zone, j.key.1), frame);
    }

    /// What a worker has built.
    pub fn accept(&mut self, gl: &GL, k: TileKey, m: seamoon_core::hero_building::HeroBuildingMesh) {
        if let Some(j) = self.asked.remove(&HeroJob::key_of(k)) {
            self.queue.retain(|q| q.key != j.key);
            self.take(gl, &j, m, u64::MAX);
            self.built_since_pack += 1;
        }
    }

    fn take(&mut self, gl: &GL, j: &HeroJob, m: seamoon_core::hero_building::HeroBuildingMesh, frame: u64) {
        let radius = m.opaque_verts.chunks_exact(HERO_VERTEX_STRIDE)
            .map(|v| v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
            .fold(0.0f32, f32::max)
            .sqrt();
        let parts = [
            Self::upload_part(gl, &m.opaque_verts, &m.opaque_indices),
            Self::upload_part(gl, &m.glass_verts, &m.glass_indices),
        ];
        self.meshes.insert(j.key, GpuHero { parts, leaves: m.leaves, furniture: m.furniture.map(|i| i as i32), away: f64::MAX, door: m.door, slide: m.slide, open: 0.0, radius, last_used: frame, job: j.clone() });
    }

    /// Doors slide open for whoever is about to pass, and shut behind them. `people`: actor instances.
    fn work_doors(&mut self, people: &[f32], walker: Option<[f32; 3]>, origin: DVec3, cam: DVec3, dt: f32) {
        const SEEN_M: f64 = 90.0;
        for (key, _) in &self.active {
            let Some(h) = self.meshes.get_mut(key) else { continue };
            let q = local_in_building(h.job.abs, h.job.rot_y, cam);
            h.away = (q[0].abs().max(q[2].abs()) - h.job.width * 0.5).max(q[1] - 6.0);
            if h.job.abs.dist(cam) > SEEN_M {
                h.open = 0.0;
                continue;
            }
            let up = h.job.abs.normalize().to_f32();
            let at = h.job.abs.sub(origin).to_f32();
            let at: [f32; 3] = std::array::from_fn(|i| at[i] + h.door[i]);
            let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
            let slide = dot(h.slide, h.slide).sqrt().max(0.1);
            let near = |p: [f32; 3]| {
                let d: [f32; 3] = std::array::from_fn(|i| p[i] - at[i]);
                let (y, side) = (dot(d, up), dot(d, h.slide) / slide);
                y.abs() < 1.6 && side.abs() < slide + 0.7 && dot(d, d) - y * y - side * side < DOOR_SENSES_M * DOOR_SENSES_M
            };
            let wanted = walker.is_some_and(near)
                // Not for those who sit
                || people.chunks_exact(ACTOR_INSTANCE_STRIDE).any(|p| p[15] < 1.5 && near([p[0], p[1], p[2]]));
            h.open = (h.open + if wanted { dt / 0.7 } else { -dt / 1.1 }).clamp(0.0, 1.0);
        }
    }

    /// Just inside the door of the `k`-th building from `p`, or at the front of one of its storeys, the way in, and what is there.
    pub fn room(&self, p: DVec3, k: usize, floor: usize) -> Option<(DVec3, DVec3, String)> {
        let mut all: Vec<(&HeroKey, &HeroJob)> = self.active.iter().filter_map(|(k, _)| Some((k, &self.meshes.get(k)?.job))).collect();
        all.sort_by(|a, b| a.1.abs.dist(p).total_cmp(&b.1.abs.dist(p)));
        let (key, j) = *all.get(k)?;
        let zone = (((j.style_zone + 0.5) as i32) / 8).rem_euclid(4) as u8;
        let spec = EnterableSpec::from_dims(j.width, j.height, zone, key.1);
        let outside = floor > 90;
        let plan = seamoon_core::interior::cached(&spec, j.height, zone, key.1, j.seed, if outside { 0 } else { floor });
        let up = j.abs.normalize();
        let (o, x, z) = (local_in_building(j.abs, j.rot_y, j.abs), DVec3::X, DVec3::Z);
        let _ = o;
        let axis = |v: DVec3| local_in_building(j.abs, j.rot_y, j.abs.add(v));
        let (ax, az, ay) = (axis(x), axis(z), axis(DVec3::Y));
        // The frame of the building, read off the other way round
        let (rx, rz) = (DVec3::new(ax[0], ay[0], az[0]), DVec3::new(ax[2], ay[2], az[2]));
        let y = plan.bricks.iter().map(|b| b.a[1]).fold(f64::MAX, f64::min);
        let front = plan.spots.iter().map(|s| s.p[2]).fold(f64::MIN, f64::max).min(spec.half_d - 0.9);
        if outside {
            // In front of the door, a little to the side
            let away = (floor - 90) as f64;
            let p = j.abs.add(rz.scale(spec.half_d + away)).add(rx.scale(away * 0.4));
            return Some((p, rz.scale(-1.0).sub(rx.scale(0.35)).normalize(), format!("{:?} arch {} zone {zone}", plan.facility, key.1)));
        }
        Some((j.abs.add(up.scale(y + 0.05)).add(rz.scale(front)).add(rx.scale(0.0)), rz.scale(-1.0), format!("{:?} {} bricks", plan.facility, plan.bricks.len())))
    }

    /// The nearest front door, and how far it stands open.
    pub fn door_near(&self, p: DVec3) -> Option<(DVec3, f32)> {
        let door = |h: &GpuHero| h.job.abs.add(DVec3::new(h.door[0] as f64, h.door[1] as f64, h.door[2] as f64));
        let near = self.active.iter().filter_map(|(k, _)| self.meshes.get(k)).filter(|h| h.job.abs.dist(p) < 60.0);
        near.map(|h| (door(h), h.open)).filter(|d| d.0.dist(p) < 25.0).min_by(|a, b| a.0.dist(p).total_cmp(&b.0.dist(p)))
    }

    /// Mesh one queued building; true when enough are ready to be worth a repack.
    fn build_queued(&mut self, gl: &GL, frame: u64, jobs: &mut JobQueue) -> bool {
        if jobs.is_async() {
            for j in self.queue.iter().take(2) {
                let (k, like) = j.pack();
                if !self.asked.contains_key(&j.key) && jobs.request_hero(k, like) {
                    self.asked.insert(j.key, j.clone());
                }
            }
            // Just come from a worker: age counts from now
            self.meshes.values_mut().filter(|h| h.last_used == u64::MAX).for_each(|h| h.last_used = frame);
            return self.built_since_pack > 0 && (self.queue.is_empty() || self.built_since_pack >= 4);
        }
        let Some(j) = self.queue.pop_front() else { return false };
        self.build(gl, &j, frame);
        self.built_since_pack += 1;
        self.queue.is_empty() || self.built_since_pack >= 6
    }

    fn evict(&mut self, gl: &GL, cutoff: u64) {
        self.meshes.retain(|_, h| {
            let keep = h.last_used >= cutoff;
            if !keep {
                h.parts.iter().flatten().for_each(|p| Self::drop_part(gl, p));
            }
            keep
        });
    }

    fn drop_part(gl: &GL, (vao, vbo, ibo, _): &GpuPart) {
        gl.delete_vertex_array(Some(vao));
        gl.delete_buffer(Some(vbo));
        gl.delete_buffer(Some(ibo));
    }

    /// Keep the storeys next to somebody at `feet` at hand, at most one new one per frame.
    pub fn follow(&mut self, gl: &GL, feet: Option<DVec3>) {
        let found = feet.and_then(|p| {
            self.active.iter().find_map(|(key, _)| {
                let j = &self.meshes.get(key)?.job;
                let q = local_in_building(j.abs, j.rot_y, p);
                let half = j.width * 0.5;
                if q[0].abs().max(q[2].abs()) > half || q[1] < 2.0 || q[1] > j.height {
                    return None;
                }
                let zone = (((j.style_zone + 0.5) as i32) / 8).rem_euclid(4) as u8;
                let t = Tower::of(&EnterableSpec::from_dims(j.width, j.height, zone, key.1), j.height, zone, key.1)?;
                Some((*key, t.storey_at(q[1]), t.storeys.len()))
            })
        });
        if self.upstairs.as_ref().map(|u| u.key) != found.map(|f| f.0) {
            if let Some(u) = self.upstairs.take() {
                u.storeys.iter().for_each(|s| Self::drop_part(gl, &s.1));
            }
        }
        let Some((key, at, top)) = found else { return };
        let u = self.upstairs.get_or_insert_with(|| Upstairs { key, storeys: Vec::new() });
        u.storeys.retain(|(k, p)| {
            let keep = k.abs_diff(at) <= 1;
            if !keep {
                Self::drop_part(gl, p);
            }
            keep
        });
        let next = [at, at + 1, at.saturating_sub(1)].into_iter().find(|k| (1..=top).contains(k) && !u.storeys.iter().any(|s| s.0 == *k));
        if let (Some(k), Some(h)) = (next, self.meshes.get(&key)) {
            let j = &h.job;
            if let Some(p) = build_storey_mesh(j.abs, j.width, j.height, j.rot_y, j.seed, j.style_zone, key.1, k).and_then(|m| Self::upload_part(gl, &m.opaque_verts, &m.opaque_indices)) {
                u.storeys.push((k, p));
            }
        }
    }

    pub fn count(&self) -> usize {
        self.active.len()

    }

    /// Draw the buildings on show, only those in `view` if given. The base goes to `u_offset` when the shader
    /// has one (shadow pass), else to attribute 4. Returns the draw-call count.
    pub fn draw(&self, gl: &GL, part: HeroPart, view: Option<&ViewCull>, u_offset: Option<&WebGlUniformLocation>) -> usize {
        let mut calls = 0;
        for (key, rel) in &self.active {
            let Some(h) = self.meshes.get(key) else { continue };
            let Some((vao, _, _, n)) = &h.parts[part as usize] else { continue };
            if view.is_some_and(|v| !v.visible(*rel, h.radius, f32::MAX)) {
                continue;
            }
            match u_offset {
                Some(u) => gl.uniform3f(Some(u), rel[0], rel[1], rel[2]),
                None => gl.vertex_attrib3f(4, rel[0], rel[1], rel[2]),
            }
            gl.bind_vertex_array(Some(vao));
            let first = h.leaves[part as usize].map(|i| i.min(*n as u32) as i32);
            // Shut doors go along with the rest
            let whole = if h.open > 0.0 { first[0] } else { *n };
            let [a, b, c] = h.furniture;
            let shut = first[0].min(whole);
            // Small things only for who is near enough to tell, and their shadows only for who is all but inside
            let ranges = if part == HeroPart::Glass {
                [(0, whole), (0, 0)]
            } else if h.away < if u_offset.is_some() { FURNITURE_SHADES_M } else { FURNITURE_SEEN_M } {
                [(0, a), (b, whole)]
            } else {
                [(0, if u_offset.is_some() { a } else { c }), (shut, whole)]
            };
            for (from, to) in ranges.into_iter().filter(|r| r.1 > r.0) {
                gl.draw_elements_with_i32(GL::TRIANGLES, to - from, GL::UNSIGNED_INT, from * 4);
                calls += 1;
            }
            if whole < *n {
                let k = h.open * h.open * (3.0 - 2.0 * h.open);
                for (from, to, k) in [(first[0], first[1], -k), (first[1], *n, k)] {
                    let p: [f32; 3] = std::array::from_fn(|i| rel[i] + h.slide[i] * k);
                    match u_offset {
                        Some(u) => gl.uniform3f(Some(u), p[0], p[1], p[2]),
                        None => gl.vertex_attrib3f(4, p[0], p[1], p[2]),
                    }
                    gl.draw_elements_with_i32(GL::TRIANGLES, to - from, GL::UNSIGNED_INT, from * 4);
                    calls += 1;
                }
                if u_offset.is_none() {
                    gl.vertex_attrib3f(4, rel[0], rel[1], rel[2]);
                }
            }
            if let Some(u) = self.upstairs.as_ref().filter(|u| u.key == *key && part == HeroPart::Opaque && u_offset.is_none()) {
                for (_, (vao, _, _, n)) in &u.storeys {
                    gl.bind_vertex_array(Some(vao));
                    gl.draw_elements_with_i32(GL::TRIANGLES, *n, GL::UNSIGNED_INT, 0);
                    calls += 1;
                }
            }
        }
        calls
    }
}

struct CachedCell {
    /// At the height of the sea.
    center: DVec3,
    /// What stands here begins and ends this far above it.
    high: [f64; 2],
    data: TileScatter,
    ground: seamoon_core::tiles::ShapedGround,
    last_used: u64,
    /// Indexed by `CellLayer`; filled the first time the cell is visible.
    gpu: Option<[Option<StaticMesh>; 4]>,
    /// Meshes waiting for the cell's first appearance.
    meshes: Option<[PackedMesh; 4]>,
    is_city: bool,
}

impl CachedCell {
    fn new(b: CellBuild, last_used: u64) -> Self {
        let up = b.center.normalize();
        let mut high = [f64::MAX, f64::MIN];
        let trees = b.data.trees.chunks_exact(INSTANCE_STRIDE_FLOATS);
        let houses = b.data.voxel_buildings.iter().flat_map(|v| v.chunks_exact(INSTANCE_STRIDE_FLOATS));
        let [roads, props, marks, _] = &b.meshes;
        let chunks = [roads, props, marks].into_iter().flat_map(|m| m.chunks.iter().map(|c| &c.center[..]));
        for p in trees.chain(houses).chain(chunks) {
            let h = p[0] as f64 * up.x + p[1] as f64 * up.y + p[2] as f64 * up.z;
            high = [high[0].min(h), high[1].max(h)];
        }
        if high[0] > high[1] {
            high = [0.0; 2];
        }
        Self { center: b.center, high, data: b.data, ground: Default::default(), last_used, gpu: None, meshes: Some(b.meshes), is_city: b.is_city }
    }

    /// How far `p` is from the middle, on whichever level of the mountain is nearest.
    fn dist(&self, p: DVec3) -> f64 {
        self.towards(p).len()
    }

    fn towards(&self, p: DVec3) -> DVec3 {
        towards(self.center, self.high, p)
    }
}

/// From `p` to the upright line over `center` between two heights.
fn towards(center: DVec3, high: [f64; 2], p: DVec3) -> DVec3 {
    let up = center.normalize();
    center.add(up.scale(p.sub(center).dot(up).clamp(high[0], high[1]))).sub(p)
}

pub struct GpuScatterSystem {
    /// Light trees, `VARIANTS` for every `trees::Shape`, and the same with every twig for those close by.
    pub trees: Vec<BatchedInstMesh>,
    pub close_trees: Vec<BatchedInstMesh>,
    /// Where it blows to around the eye, and m/s.
    pub wind: [f32; 4],
    pub impostors: BatchedInstMesh,
    /// The first this many impostors are close enough to cast shadows.
    pub impostor_shadow_count: i32,
    /// `0..1`: shortens the thinning distances where a forest holds more trees than the impostor budget.
    pub tree_reach: f32,
    tree_repack: bool,
    /// Grows with every new choice of what is drawn.
    pub packs: u32,
    /// Tier-0 High-Detail Enterable Hero Buildings (< 148m desktop / < 95m mobile)
    pub hero_buildings: HeroBuildings,
    /// When the doors last moved.
    doors_at: f64,
    /// 12 distinct procedural voxel architecture archetype batches (Near/Mid < 1.8 km, greedy-meshed!)
    pub buildings: Vec<BatchedInstMesh>,
    /// Ultra-light 10-triangle Far City Skyline LOD batch (1 single draw call for 1.5..9.5 km!)
    pub far_buildings: BatchedInstMesh,
    /// Monuments and roofs of the eight cultures in the skyline.
    pub far_shapes: Vec<BatchedInstMesh>,
    /// Cells in view this frame: `(key, origin-relative centre, distance)`, nearest first.
    visible_cells: Vec<(TileKey, [f32; 3], f64)>,
    /// Cells delivered by a worker since the last frame.
    arrived: usize,
    /// `0..1`: how deep the camera is inside a neon megacity, and the smoothed ground altitude there (km).
    pub city: [f32; 2],
    /// Voxel -> skyline-box crossfade band actually used by the last pack (tighter inside dense cities).
    bldg_lod: (f32, f32),
    /// 12 instanced living-city, wildlife, Boids & 3rd-person player voxel actor meshes!
    pub actors: Vec<BatchedActorMesh>,
    /// How much larger than a car each of `FAR_KINDS` is.
    far_reach: [f32; FAR_VEHICLES],
    /// `Wild` draws the deer and horses by the roads, as it does those of the wilds.
    pub boned: bool,
    /// Draws the people in place of the actor made of boxes.
    pub people: Option<crate::gpu_people::People>,
    pub items: crate::gpu_items::ItemLayer,
    actor_scratch: [Vec<f32>; NUM_ACTOR_KINDS],
    /// The player's own figure among the pedestrians.
    player_ped: Option<usize>,
    /// Where and until when the lamp posts handed to the town's people hold.
    posts_at: DVec3,
    posts_due: u64,
    actors_origin: DVec3,
    has_actors_origin: bool,
    /// People lined up to be looked at: what they do, how large the first number of them is, and where.
    pub parade: Option<Parade>,
    cache: HashMap<TileKey, CachedCell>,
    mobile: bool,
    frame: u64,
    /// Goes up with every cell that comes or goes.
    changes: u64,
    at_hand: std::cell::RefCell<AtHand>,
    last_pack_cam: DVec3,
    last_pack_fwd: DVec3,
    last_pack_origin: DVec3,
    last_cell_count: usize,
    has_packed: bool,
    hero_pending: bool,
}

use seamoon_core::regional::build_far_shape;
use seamoon_core::cabin::{Carrier, SITTING};

impl GpuScatterSystem {
    pub fn new(gl: &GL, mobile: bool) -> Result<Self, String> {
        let (iv, ii) = build_tree_impostor_mesh();
        let voxel_meshes = build_all_voxel_archetypes();
        let mut buildings = Vec::with_capacity(NUM_VOXEL_ARCHETYPES);
        for (bv, bi) in &voxel_meshes {
            buildings.push(BatchedInstMesh::new(gl, bv, bi, false, 384)?);
        }
        let (fbv, fbi) = build_far_building_unit_mesh();
        let far_buildings = BatchedInstMesh::new(gl, &fbv, &fbi, false, 4096)?;
        let mut far_shapes = Vec::with_capacity(16);
        for k in 0..NUM_VOXEL_ARCHETYPES - FIRST_MONUMENT {
            let (v, i) = build_far_shape(k);
            far_shapes.push(BatchedInstMesh::new(gl, &v, &i, false, 256)?);
        }
        seamoon_core::room_shapes::set_plain(!crate::town_shaders::real());
        seamoon_core::room_things::set_light(mobile);
        let actor_meshes = build_all_actor_meshes(!crate::town_shaders::real());
        let mut actors = Vec::with_capacity(NUM_ACTOR_KINDS);
        for (av, ai) in &actor_meshes {
            actors.push(BatchedActorMesh::new(gl, av, ai, 384, crate::town_shaders::real())?);
        }
        // The vehicles once more, for those far away
        let mut lighter: Vec<Option<(Vec<f32>, Vec<u16>)>> = vec![None; FAR_VEHICLES];
        for (_, pixels) in FAR_VEHICLE_M {
            for (k, last) in FAR_KINDS.iter().map(|k| *k as usize).zip(&mut lighter) {
                // Each from the one before, which is quicker; goods cars would lose their thin upper parts that way
                let m = seamoon_core::far_shape::from_afar(last.as_ref().filter(|_| k != ActorKind::FreightCar as usize).unwrap_or(&actor_meshes[k]), pixels, k < 5);
                actors.push(BatchedActorMesh::new(gl, &m.0, &m.1, 384, false)?);
                *last = Some(m);
            }
        }
        // The railway and road ones change at the plain distances
        let far_reach = FAR_KINDS.map(|k| {
            if (k as usize) < 5 { return 1.0; }
            let reach = actor_meshes[k as usize].0.chunks_exact(10).map(|c| c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).fold(0.0, f32::max).sqrt();
            (reach / 2.8).max(1.0)
        });
        let (mut trees, mut close_trees) = (Vec::new(), Vec::new());
        for (shape, variant) in seamoon_core::trees::ALL.iter().flat_map(|s| (0..VARIANTS).map(move |v| (*s, v))) {
            let [close, light] = tree_growth::meshes(shape, variant);
            close_trees.push(BatchedInstMesh::new(gl, &close.verts, &close.indices, true, 60)?);
            trees.push(BatchedInstMesh::new(gl, &light.verts, &light.indices, true, 800)?);
        }
        Ok(Self {
            far_reach,
            trees,
            close_trees,
            wind: [1.0, 0.0, 0.0, 6.0],
            impostors: BatchedInstMesh::new(gl, &tree_growth::widen(&iv), &ii, true, 18000)?,
            impostor_shadow_count: 0,
            tree_reach: 1.0,
            tree_repack: false,
            packs: 0,
            hero_buildings: HeroBuildings::default(),
            doors_at: 0.0,
            buildings,
            far_buildings,
            far_shapes,
            visible_cells: Vec::new(),
            arrived: 0,
            city: [0.0; 2],
            bldg_lod: Self::near_bldg_lod_dist(mobile, 1),
            actors,
            boned: false,
            people: Some(crate::gpu_people::People::new(gl, mobile)?),
            items: crate::gpu_items::ItemLayer::new(gl, mobile)?,
            actor_scratch: std::array::from_fn(|_| Vec::with_capacity(384 * ACTOR_INSTANCE_STRIDE)),
            player_ped: None,
            posts_at: DVec3::ZERO,
            posts_due: 0,
            actors_origin: DVec3::ZERO,
            has_actors_origin: false,
            parade: None,
            cache: HashMap::with_capacity_and_hasher(320, Default::default()),
            mobile,
            frame: 0,
            last_pack_cam: DVec3::ZERO,
            last_pack_fwd: DVec3::new(0.0, 0.0, -1.0),
            last_pack_origin: DVec3::ZERO,
            last_cell_count: 0,
            has_packed: false,
            hero_pending: false,
            changes: 0,
            at_hand: Default::default(),
        })
    }

    /// Distance band `(fade_full_hero_m, fade_start_hero_m)` for silky complementary IGN crossfade
    /// between Tier-1 Voxel Buildings and Tier-0 Enterable Hero Buildings!
    pub fn hero_lod_dist(mobile: bool, quality: u8) -> (f32, f32) {
        match (mobile, quality) {
            (true, 0) => [(78.0, 108.0), (56.0, 78.0), (38.0, 54.0)][ease()],
            (true, _) => (90.0, 122.0),
            (false, 0) => (125.0, 162.0),
            (false, 1) => (145.0, 185.0),
            (false, _) => (158.0, 200.0),
        }
    }

    pub fn max_scatter_dist(mobile: bool, quality: u8) -> f64 {
        match (mobile, quality) {
            (true, 0) => [7_500.0, 6_500.0, 5_000.0][ease()],
            (true, 1) => 10_500.0,
            (true, _) => 13_500.0,
            (false, 0) => 11_000.0,
            (false, 1) => 15_500.0,
            (false, _) => 19_000.0,
        }
    }

    /// Trees as they were before they grew.
    pub fn simple_trees(&mut self, gl: &GL) -> Result<(), String> {
        self.close_trees.clear();
        for i in 0..self.trees.len() {
            let (v, ix) = seamoon_core::trees::mesh(i / VARIANTS);
            self.trees[i] = BatchedInstMesh::new(gl, &tree_growth::widen(&v), &ix, true, 800)?;
        }
        self.has_packed = false;
        Ok(())
    }

    /// Where trees with every twig give way to light ones; nowhere on a phone that shall be fast.
    pub fn close_lod_dist(&self, quality: u8) -> (f32, f32) {
        match (self.mobile, quality) {
            _ if self.close_trees.is_empty() => (0.0, 0.0),
            (true, 0) => (0.0, 0.0),
            (true, _) => (20.0, 30.0),
            (false, 0) => (28.0, 40.0),
            (false, 1) => (36.0, 50.0),
            (false, _) => (75.0, 100.0),
        }
    }

    /// Distance at which 3D trees crossfade into photographs of them.
    pub fn near_lod_dist(mobile: bool, quality: u8) -> (f32, f32) {
        match (mobile, quality) {
            (true, 0) => [(130.0, 180.0), (90.0, 125.0), (58.0, 84.0)][ease()],
            (true, _) => (190.0, 250.0),
            (false, 0) => (180.0, 230.0),
            (false, 1) => (220.0, 280.0),
            (false, _) => (380.0, 460.0),
        }
    }

    /// Distance at which detailed 12-archetype voxel buildings crossfade into ultra-light 10-tri skyline boxes!
    pub fn near_bldg_lod_dist(mobile: bool, quality: u8) -> (f32, f32) {
        match (mobile, quality) {
            (true, 0) => [(750.0, 950.0), (480.0, 620.0), (320.0, 420.0)][ease()],
            (true, _) => (950.0, 1180.0),
            (false, 0) => (1200.0, 1450.0),
            (false, 1) => (1500.0, 1800.0),
            (false, _) => (1850.0, 2200.0),
        }
    }

    pub fn clear_frame(&mut self) {
        self.trees.iter_mut().chain(&mut self.close_trees).for_each(|t| t.begin_frame());
        self.impostors.begin_frame();
        self.hero_buildings.active.clear();
        for b in &mut self.buildings {
            b.begin_frame();
        }
        self.far_buildings.begin_frame();
        self.far_shapes.iter_mut().for_each(|b| b.begin_frame());
        self.visible_cells.clear();
        self.city[0] = 0.0;
        self.has_packed = false;
    }

    /// Away from the ground where the last choice was made.
    pub fn zenith(&self) -> [f32; 3] {
        self.last_pack_cam.normalize().to_f32()
    }

    pub fn near_tree_count(&self) -> i32 {
        self.trees.iter().map(|t| t.inst_count).sum()
    }

    pub fn total_tree_count(&self) -> i32 {
        self.near_tree_count() + self.impostors.inst_count
    }

    pub fn near_building_count(&self) -> i32 {
        self.buildings.iter().map(|b| b.inst_count).sum()
    }

    pub fn total_building_count(&self) -> i32 {
        self.hero_buildings.count() as i32 + self.near_building_count() + self.far_buildings.inst_count
    }

    /// Ensure the canonical L13 scatter/road cell under `pos_abs` (plus any adjacent cell within 140m)
    /// is built in cache so Buggy viaduct/road collision works immediately even on frame 0 after teleport!
    /// `way`: how far it will have gone in a few seconds. A town cell takes a phone seconds to build, so with
    /// workers it is never built here: until it is there one moves on the bare ground.
    pub fn ensure_local_collider_cells(&mut self, pos_abs: DVec3, way: DVec3, must_have_ground: bool, jobs: &mut JobQueue) {
        let dir = pos_abs.normalize();
        let ck = sphere_dir_to_tile_key(dir, SCATTER_LEVEL);
        let f = self.frame;
        let max_i = (1u32 << SCATTER_LEVEL) - 1;
        let mut keys = Vec::with_capacity(6);
        keys.push(ck);
        let next = sphere_dir_to_tile_key(pos_abs.add(way).normalize(), SCATTER_LEVEL);
        if next != ck {
            keys.push(next);
        }
        let ref_a = if dir.y.abs() < 0.92 { DVec3::Y } else { DVec3::X };
        let east = ref_a.cross(dir).normalize();
        let north = dir.cross(east).normalize();
        let off = 140.0 / R_EARTH;
        for &(ox, oz) in &[(off, 0.0), (-off, 0.0), (0.0, off), (0.0, -off)] {
            let nd = dir.add(east.scale(ox)).add(north.scale(oz)).normalize();
            let nk = sphere_dir_to_tile_key(nd, SCATTER_LEVEL);
            if nk.ix <= max_i && nk.iy <= max_i && !keys.contains(&nk) {
                keys.push(nk);
            }
        }
        for k in keys {
            if !self.cache.contains_key(&k) {
                if jobs.is_async() {
                    if must_have_ground && (k == ck || k == next) {
                        jobs.request_first(k);
                    } else {
                        jobs.request(JobKind::Cell, k, 0);
                    }
                    continue;
                }
                self.changes += 1;
                self.cache.insert(k, CachedCell::new(build_cell(k, self.mobile), f));
            } else if let Some(cell) = self.cache.get_mut(&k) {
                cell.last_used = f;
            }
        }
    }

    /// The ground as drawn, shaped by roads and rails, and the distance to the nearest kerb. `raw` is its
    /// natural height.
    pub fn ground_by_road(&self, dir: DVec3, raw: f64) -> (f64, f64) {
        let Some(cell) = self.cache.get(&sphere_dir_to_tile_key(dir, SCATTER_LEVEL)) else { return (raw, f64::MAX) };
        let c = &cell.data.collider;
        if c.bed.is_empty() {
            return (raw, f64::MAX);
        }
        let (x, z) = dir_to_tangent(c.up, c.east, c.north, dir);
        let height = cell.ground.height(dir, |d, raw| {
            let (x, z) = dir_to_tangent(c.up, c.east, c.north, d);
            c.bed.grade(x, z, raw, FINE_M).0
        });
        (height, c.bed.kerb(x, z))
    }

    pub fn cell_known(&self, dir: DVec3) -> bool {
        self.cache.contains_key(&sphere_dir_to_tile_key(dir, SCATTER_LEVEL))
    }

    /// Which of the cells around a point are known to have a road or railway, that shapes the ground. Whoever has laid out
    /// something there has to do it again when this changes; the arrival of a cell of open country changes nothing.
    pub fn ground_known(&self, dir: DVec3) -> u32 {
        let (e, n) = seamoon_core::settlement::hub_frame(dir);
        let r = 280.0 / R_EARTH;
        [(0.0, 0.0), (r, r), (r, -r), (-r, r), (-r, -r)]
            .iter()
            .map(|o| sphere_dir_to_tile_key(dir.add(e.scale(o.0)).add(n.scale(o.1)).normalize(), SCATTER_LEVEL))
            .fold(0, |m, k| m << 1 | self.cache.get(&k).is_some_and(|c| !c.data.collider.bed.is_empty()) as u32)
    }

    /// The colliders of the cells around `p`, with only what stands close to it.
    fn at_hand(&self, p: DVec3) -> std::cell::Ref<'_, AtHand> {
        let stale = |h: &AtHand| {
            let d = p.sub(h.mid);
            let up = p.normalize();
            h.changes != self.changes || d.sub(up.scale(d.dot(up))).len_sq() > AT_HAND_STEP_M * AT_HAND_STEP_M
        };
        if stale(&self.at_hand.borrow()) {
            // One more step to every side: whether a cell counts at all is asked again each time
            let near = self.cache.values().filter(|c| !c.data.collider.is_empty() && c.dist(p) <= 1450.0 + AT_HAND_M);
            let cells = near.map(|c| (c.center, c.high, c.data.collider.around(p, AT_HAND_M))).filter(|c| !c.2.is_empty()).collect();
            *self.at_hand.borrow_mut() = AtHand { mid: p, changes: self.changes, cells };
        }
        self.at_hand.borrow()
    }

    /// Leave out more or less, on a phone at the fast setting.
    pub fn set_ease(&mut self, n: u8) {
        EASE.store(n.min(2), std::sync::atomic::Ordering::Relaxed);
        self.has_packed = false;
    }

    /// Query exact 3D drivable Earth surface height (terrain + asphalt roads + arched viaduct bridges!)
    /// at `pos_abs`, using `ref_alt_m` (vehicle's current altitude above sea level) to cleanly distinguish
    /// driving ON TOP of a viaduct vs driving UNDERNEATH a viaduct!
    pub fn query_earth_surface(&self, pos_abs: DVec3, ref_alt_m: f64) -> SurfaceHit {
        let dir = pos_abs.normalize();
        let ground_raw = self.ground_by_road(dir, seamoon_core::tiles::drawn_height(dir)).0;
        let ground_h = ground_raw.max(0.0);

        let mut best_deck: Option<(f64, bool, f64)> = None;
        let mut best_ceil: Option<f64> = None;

        // Check nearby cached L13 road/viaduct colliders (typically 1-4 cells within 1450m -> <2 us!)
        for (center, high, collider) in &self.at_hand(pos_abs).cells {
            if towards(*center, *high, pos_abs).len() > 1450.0 {
                continue;
            }
            let (deck_opt, ceil_opt) = collider.query_road_deck(pos_abs, ref_alt_m);
            if let Some((dh, is_br, dist_c)) = deck_opt {
                let replace = match best_deck {
                    None => true,
                    Some((bh, _, bd)) => {
                        if dh > bh + 2.2 {
                            true
                        } else if bh > dh + 2.2 {
                            false
                        } else {
                            dist_c < bd
                        }
                    }
                };
                if replace {
                    best_deck = Some((dh, is_br, dist_c));
                }
            }
            if let Some(ch) = ceil_opt {
                best_ceil = Some(best_ceil.map_or(ch, |c| c.min(ch)));
            }
        }

        if let Some((deck_h, is_br, _)) = best_deck {
            if deck_h >= ground_h - 0.25 {
                return SurfaceHit {
                    height_m: deck_h,
                    is_road: true,
                    is_bridge: is_br && (deck_h - ground_h > 1.5),
                    ceiling_m: best_ceil,
                    grip_mu: 1.18, // crisp asphalt traction
                };
            }
        }

        // Off-road surface grip by elevation/biome (sand beach vs grass/dirt vs high alpine snow)
        let grip_mu = if ground_raw < 14.0 {
            0.68 // coastal sand / wet shore
        } else if ground_raw > 1450.0 {
            0.62 // alpine rock / snow
        } else {
            0.88 // grass / dirt rally surface
        };

        SurfaceHit {
            height_m: ground_h,
            is_road: false,
            is_bridge: false,
            ceiling_m: best_ceil,
            grip_mu,
        }
    }

    fn train_cells(&self, sea: DVec3) -> Vec<TrainCell<'_>> {
        let mut near: Vec<_> = self.cache.iter().map(|(&k, c)| (c.center.dist(sea), k, c)).filter(|c| c.0 <= 2_400.0).collect();
        near.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        near.into_iter()
            .map(|(_, key, c)| TrainCell { key, center: c.center, east: c.data.collider.east, north: c.data.collider.north, tracks: &c.data.rail_tracks })
            .collect()
    }

    /// Train cars around somebody, at this very moment.
    pub fn trains_near(&self, p: DVec3, reach: f64, sim_time: f64) -> Vec<Carrier> {
        let cells = self.train_cells(p.normalize().scale(R_EARTH));
        train_cars(&cells, p, reach, sim_time).into_iter().filter(|c| !c.freight).map(|c| c.body).collect()
    }

    /// Level crossings within earshot.
    pub fn level_crossings(&self, p: DVec3) -> Vec<DVec3> {
        let cells = self.cache.values().filter(|c| c.dist(p) < 1_600.0);
        let all = cells.flat_map(|c| {
            let l = &c.data.collider;
            c.data.level_crossings.iter().map(move |x| c.center.add(l.east.scale(x.x)).add(l.north.scale(x.z)).normalize().scale(p.len()))
        });
        all.filter(|x| x.dist(p) < 220.0).collect()
    }

    /// The same for somebody on foot, who also stands on platforms, stairs, roofs and tracks.
    pub fn query_earth_foothold(&self, pos_abs: DVec3, alt: f64) -> SurfaceHit {
        let mut hit = self.query_earth_surface(pos_abs, alt);
        for (_, _, c) in &self.at_hand(pos_abs).cells {
            let rel = pos_abs.sub(c.center);
            if rel.dot(c.east).abs().max(rel.dot(c.north).abs()) > 760.0 {
                continue;
            }
            let (floor, ceil) = c.foothold(pos_abs, alt);
            if let Some(f) = floor.filter(|f| *f > hit.height_m) {
                hit = SurfaceHit { height_m: f, is_road: true, is_bridge: false, ..hit };
            }
            if let Some(h) = ceil {
                hit.ceiling_m = Some(hit.ceiling_m.map_or(h, |c| c.min(h)));
            }
        }
        hit
    }

    /// Instances of deer or horses that go about by the roads.
    pub fn herd(&self, kind: ActorKind) -> &[f32] {
        &self.actor_scratch[kind as usize]
    }

    /// Update live moving voxel traffic (cars, buses, cargo trucks, articulated 4-car trains, walking pedestrians)
    /// AND the 3rd-person Voxel Player Buggy / Voxel Player Airplane every frame (<0.25 ms CPU)!
    pub fn prepare_actors(&mut self, gl: &GL, sim: &FlightSim, earth_alt_km: f32, lives: &mut seamoon_core::town_life::TownLives, crafts: &[Shown], space: &seamoon_core::space_life::SpaceLife) {
        for b in &mut self.actor_scratch {
            b.clear();
        }
        self.actors_origin = sim.origin;
        self.has_actors_origin = true;
        if !sim.on_moon && earth_alt_km < 2.4 {
            let craft_abs = sim.player_pos();

            // Cell centres lie at sea level, so measure from there
            let cam_sea = sim.cam_abs.normalize().scale(R_EARTH);
            // Sort cached cells closest-to-camera FIRST so nearby cities, parking lots, wildlife & boats
            // ALWAYS take priority over distant cells!
            let mut sorted_cells: Vec<(f64, TileKey, &CachedCell)> = self
                .cache
                .iter()
                .filter_map(|(&k, c)| {
                    let d = c.center.dist(cam_sea);
                    if d <= 2_400.0 {
                        Some((d, k, c))
                    } else {
                        None
                    }
                })
                .collect();
            sorted_cells.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

            // 1. The people of the towns around, on their way to work, to the shops and home
            let player = match sim.mode {
                FlightMode::Buggy | FlightMode::Cruise => Some((craft_abs, 1.9)),
                FlightMode::Ship | FlightMode::Sub | FlightMode::Space => Some((craft_abs, 4.0)),
                FlightMode::Walk if sim.ride.is_none() => Some((craft_abs, seamoon_core::walker::BODY_R)),
                _ => None,
            };
            if self.frame >= self.posts_due || self.posts_at.dist(sim.cam_abs) > 25.0 {
                self.posts_due = self.frame + 40;
                self.posts_at = sim.cam_abs;
                for t in &mut lives.towns {
                    let h = t.hub;
                    let near = sorted_cells.iter().filter(|c| c.0 < 1100.0).flat_map(|&(_, _, c)| {
                        let k = &c.data.collider;
                        let eye = cam_sea.sub(c.center);
                        let (ex, ez) = (eye.dot(k.east) as f32, eye.dot(k.north) as f32);
                        k.cylinders
                            .iter()
                            .filter(move |p| (p.x - ex).abs() < 190.0 && (p.z - ez).abs() < 190.0 && p.radius < 1.2)
                            .map(move |p| (c.center.add(k.east.scale(p.x as f64)).add(k.north.scale(p.z as f64)), p))
                    });
                    t.set_posts(near.map(|(q, p)| {
                        let (x, z) = seamoon_core::city_plan::dir_to_tangent(h.dir, h.east, h.north, q.normalize());
                        // Colliders are made for cars; a post itself is thinner
                        [x as f32, z as f32, (p.radius * 0.55).max(0.1), p.base_h, p.top_h]
                    }));
                }
            }
            lives.step(sim.cam_abs, sim.sim_time, player);
            for t in &lives.towns {
                t.emit(sim.cam_abs, sim.cam_fwd(), sim.origin, self.mobile, &mut self.actor_scratch);
            }

            // 2. Trains, one per route, station to station
            let mut out = std::mem::take(&mut self.actor_scratch);
            populate_trains(&self.train_cells(cam_sea), sim.cam_abs, sim.origin, sim.sim_time, self.mobile, &mut out);
            self.actor_scratch = out;

            for &(d_cell, _, cell) in &sorted_cells {
                // 3. Forest/Meadow Deer herds, Open Plains Wild Horse herds & Offshore Ocean Sailboats!
                if d_cell <= 1_800.0 {
                    populate_cell_wildlife_and_boats(
                        cell.center,
                        cell.data.collider.east,
                        cell.data.collider.north,
                        &cell.data.collider,
                        &cell.data.rail_tracks,
                        sim.cam_abs,
                        // A mere view frightens nobody
                        if matches!(sim.mode, FlightMode::Free | FlightMode::Voyage | FlightMode::Hop) { DVec3::ZERO } else { craft_abs },
                        sim.origin,
                        sim.sim_time,
                        self.mobile,
                        &mut self.actor_scratch,
                    );
                }
            }
        }
        // 3D Reynolds Boids Migratory Bird Flocks with banked turns & GPU wing-flapping!
        if !sim.on_moon && earth_alt_km < 3.0 {
            let max_bird_d = if self.mobile { 650.0 } else { 950.0 };
            for b in &sim.boids.birds {
                if b.pos_abs.dist(sim.cam_abs) <= max_bird_d {
                    let fwd = if b.vel.len_sq() > 1e-4 { b.vel.normalize() } else { DVec3::X };
                    push_actor_instance(
                        &mut self.actor_scratch[ActorKind::BoidBird as usize],
                        b.pos_abs.sub(sim.origin),
                        b.scale,
                        fwd,
                        b.flap_phase,
                        b.up,
                        b.tint,
                    );
                }
            }
        }
        self.player_ped = None;
        if let Some(p) = self.parade.as_ref().filter(|p| p.people > 0) {
            for i in 0..p.people {
                let l = seamoon_core::person::dress(p.seed + i * 7919, i % 3 == 1, i % 8 == 7);
                let pose = if p.pose > 6.5 { [-1.0, 0.0, 2.0, 3.0, 4.0, 5.0, 6.0, 1.0][i as usize % 8] } else { p.pose };
                push_actor_instance_full(&mut self.actor_scratch[ActorKind::Pedestrian as usize], p.at(i, p.people, 0.95).sub(sim.origin), l.height, p.face(i), i as f32 * 0.7, p.up, l.code, l.top, pose);
            }
        }
        space.emit(sim.cam_abs, sim.cam_fwd(), sim.origin, sim.moon_center, &mut self.actor_scratch);
        let feet = sim.walker.pos_abs;
        let roofed = !sim.on_moon && lives.indoors(feet) || space.indoors(feet, sim.moon_center);
        let suit = sim.on_moon && space.vacuum(feet, sim.moon_center);
        let wear = if suit { seamoon_core::person::SUIT } else if roofed { seamoon_core::person::INDOORS } else { 0.0 };
        let seat = sim.ride.is_some_and(|r| r.seat.is_some()) || sim.boarding().is_some_and(|b| b.sitting);
        let in_car = sim.ride.is_some_and(|r| !seamoon_core::cabin::cabin(r.kind).unwrap().roomy);
        if sim.third_person && sim.mode == FlightMode::Walk && sim.walker.cam_dist > 0.7 && !in_car {
            let (w, l) = (&sim.walker, seamoon_core::person::player_look());
            let buf = &mut self.actor_scratch[ActorKind::Pedestrian as usize];
            self.player_ped = Some(buf.len() / ACTOR_INSTANCE_STRIDE);
            let up = sim.local_up();
            let sink = if seat { SITTING.1 * l.height as f64 - SITTING.0 } else if w.swimming { 0.15 } else if !sim.on_moon && !roofed && w.grounded && w.alt > 1.0 { seamoon_core::tread::sinks(up, w.alt) } else { 0.0 };
            push_actor_instance_full(
                buf, w.pos_abs.sub(up.scale(sink)).sub(sim.origin), l.height, w.face, w.stride as f32, up, l.code + wear, l.top, if seat { 2.0 } else { -2.0 - w.swing as f32 },
            );
        }
        let walker = (sim.mode == FlightMode::Walk && sim.ride.is_none()).then(|| sim.walker.pos_abs.sub(sim.origin).to_f32());
        let dt = (sim.sim_time - std::mem::replace(&mut self.doors_at, sim.sim_time)).clamp(0.0, 0.1) as f32;
        self.hero_buildings.work_doors(&self.actor_scratch[ActorKind::Pedestrian as usize], walker, sim.origin, sim.cam_abs, dt);
        // The player's vehicles, those left standing as well. Car and plane have a change of shape of their own
        let halfway = sim.mode == FlightMode::Buggy || sim.third_person && sim.mode == FlightMode::Cruise;
        let (car, car_paint) = Self::car(sim);
        let halfway = halfway && (0.005..0.995).contains(&sim.transform_morph_eased());
        let own = sim.craft().filter(|_| halfway);
        for c in crafts.iter().filter(|c| Some(c.craft) != own) {
            self.push_craft(sim, c);
        }
        if halfway {
            let (valid, buggy_pos, aero_pos, fwd, up) = if sim.mode == FlightMode::Buggy {
                let valid = sim.vehicle.pos_abs.len_sq() > 1.0;
                let bp = sim.vehicle.pos_abs;
                let u = sim.vehicle.body_up;
                (valid, bp, bp.add(u.scale(0.82)), sim.vehicle.body_fwd, u)
            } else {
                let valid = sim.aero.pos_abs.len_sq() > 1.0;
                let ap = sim.aero.pos_abs;
                let u = sim.aero.body_up();
                (valid, ap.sub(u.scale(0.82)), ap, sim.aero.body_fwd(), u)
            };
            if valid {
                let m = sim.transform_morph_eased() as f32;
                if m < 0.985 {
                    let brake_glow = if sim.mode == FlightMode::Buggy {
                        (sim.vehicle.brake as f32).max(if sim.vehicle.handbrake { 1.0 } else { 0.0 })
                    } else {
                        0.0
                    };
                    let morph_pack = if m > 0.005 { -m } else { 0.0 };
                    let wheel_pack = pack_buggy_wheel_state(
                        (sim.vehicle.steer_angle * 1.12).clamp(-0.68, 0.68),
                        sim.vehicle.wheel_spin_rad,
                    );
                    push_actor_instance_full(
                        &mut self.actor_scratch[car as usize],
                        buggy_pos.sub(sim.origin),
                        1.0,
                        fwd,
                        brake_glow,
                        up,
                        morph_pack,
                        car_paint,
                        wheel_pack,
                    );
                }
                if m > 0.015 {
                    let ab_glow = if sim.mode == FlightMode::Cruise {
                        (sim.aero.throttle as f32) + if sim.aero.afterburner { 0.9 } else { 0.0 }
                    } else {
                        0.45
                    };
                    let morph_pack = if m < 0.995 { m } else { 0.0 };
                    push_actor_instance_morph(
                        &mut self.actor_scratch[ActorKind::PlayerAirplane as usize],
                        aero_pos.sub(sim.origin),
                        1.0,
                        fwd,
                        ab_glow,
                        up,
                        morph_pack,
                        [0.03, 0.17, 0.52], // sleek cobalt-blue & white sport jet!
                    );
                }
            }
        }
        if let Some(p) = &mut self.people {
            p.upload(gl, &self.actor_scratch[ActorKind::Pedestrian as usize], sim.cam_abs.sub(sim.origin).to_f32(), sim.cam_fwd().to_f32(), {
                let aspect = gl.drawing_buffer_width() as f32 / gl.drawing_buffer_height().max(1) as f32;
                (crate::renderer::FOV_Y as f32 * 0.5).tan() * (1.0 + aspect * aspect).sqrt()
            });
        }
        for i in 0..NUM_ACTOR_KINDS {
            self.actors[i].scratch.clear();
            if self.boned && (i == ActorKind::Deer as usize || i == ActorKind::Horse as usize) {
                self.actors[i].upload(gl);
                continue;
            }
            if let Some(j) = FAR_KINDS.iter().position(|k| *k as usize == i) {
                let (near, far) = self.actors.split_at_mut(NUM_ACTOR_KINDS);
                for tier in 0..FAR_VEHICLE_M.len() {
                    far[tier * FAR_VEHICLES + j].scratch.clear();
                }
                let cam = sim.cam_abs.sub(sim.origin).to_f32();
                // A phone's small picture shows the lighter shapes no worse
                let nearer = if self.mobile { [1.0, 0.6, 0.4][ease()] } else { 1.0 };
                for one in self.actor_scratch[i].chunks_exact(ACTOR_INSTANCE_STRIDE) {
                    let d2: f32 = (0..3).map(|k| (one[k] - cam[k]).powi(2)).sum();
                    let d2 = d2 / (nearer * self.far_reach[j] * one[3].max(0.2)).powi(2);
                    let to = match FAR_VEHICLE_M.iter().rposition(|m| d2 > m.0 * m.0) {
                        Some(tier) => &mut far[tier * FAR_VEHICLES + j],
                        None => &mut near[i],
                    };
                    to.scratch.extend_from_slice(one);
                }
                for tier in 0..FAR_VEHICLE_M.len() {
                    far[tier * FAR_VEHICLES + j].upload(gl);
                }
            } else if i != ActorKind::Pedestrian as usize || self.people.is_none() {
                self.actors[i].scratch.extend_from_slice(&self.actor_scratch[i]);
            }
            self.actors[i].upload(gl);
        }
    }

    /// The car, or the rover on the Moon.
    fn car(sim: &FlightSim) -> (ActorKind, [f32; 3]) {
        if sim.on_moon { (ActorKind::PlayerRover, [0.94, 0.42, 0.10]) } else { (ActorKind::PlayerBuggy, [0.50, 0.028, 0.022]) }
    }

    fn push_craft(&mut self, sim: &FlightSim, c: &Shown) {
        let (kind, number, tint) = match c.craft {
            Craft::Buggy => {
                let (kind, paint) = Self::car(sim);
                (kind, 1.0, paint)
            }
            Craft::Plane => (ActorKind::PlayerAirplane, 2.0, [0.03, 0.17, 0.52]),
            Craft::Ship => (ActorKind::PlayerShip, 3.0, [0.05, 0.22, 0.46]),
            Craft::Sub => (ActorKind::PlayerSub, 4.0, [0.96, 0.66, 0.08]),
            Craft::Space => (ActorKind::PlayerSpaceship, 5.0, [0.90, 0.36, 0.10]),
        };
        let pack = if c.craft == Craft::Buggy {
            let driven = sim.mode == FlightMode::Buggy;
            let (steer, roll) = if driven { ((sim.vehicle.steer_angle * 1.12).clamp(-0.68, 0.68), sim.vehicle.wheel_spin_rad) } else { (0.0, -c.spin * std::f64::consts::TAU) };
            pack_buggy_wheel_state(steer, roll) + 4096.0 * (c.door * 15.0).round() as f32
        } else {
            ((c.door * 100.0).round() + 128.0 * (c.legs * 100.0).round() + c.spin.rem_euclid(1.0).min(0.99)) as f32
        };
        let fold = if c.open < 1.0 { number * 10.0 + c.open.clamp(0.0, 0.999) as f32 } else { 0.0 };
        push_actor_instance_full(&mut self.actor_scratch[kind as usize], c.pos.sub(sim.origin), 1.0, c.fwd, c.glow as f32, c.up, fold, tint, pack);
    }

    /// Collect the 16 closest active 3D streetlamp / intersection / neon sign light sources around `cam_abs`
    /// into a `std140` `CityLightUBO` buffer (`16 * vec4 posRad + 16 * vec4 colInt + vec4 meta = 132 floats`).
    /// Zero work when daytime (`night_strength <= 0.005`).
    pub fn collect_nearest_city_lights(
        &self,
        cam_abs: DVec3,
        origin: DVec3,
        night_strength: f32,
        beam: Option<(DVec3, DVec3)>,
        out_ubo: &mut [f32; 132],
    ) {
        if night_strength <= 0.005 {
            out_ubo[128] = 0.0;
            out_ubo[129] = 0.0;
            out_ubo[130] = 0.0;
            out_ubo[131] = 0.0;
            return;
        }
        let max_light_d = if self.mobile { 125.0 } else { 185.0 };
        let max_light_d2 = max_light_d * max_light_d;
        // `(d2, rel_pos3, kind_pack)`
        let mut cands: Vec<(f64, [f32; 3], f32)> = Vec::with_capacity(64);
        for cell in self.cache.values() {
            if cell.data.prop_lights.is_empty() {
                continue;
            }
            if cell.dist(cam_abs) > 1250.0 {
                continue;
            }
            let cell_rel = cell.center.sub(origin);
            let cam_rel = cam_abs.sub(origin);
            for l in &cell.data.prop_lights {
                let lx = cell_rel.x + l[0] as f64;
                let ly = cell_rel.y + l[1] as f64;
                let lz = cell_rel.z + l[2] as f64;
                let dx = lx - cam_rel.x;
                let dy = ly - cam_rel.y;
                let dz = lz - cam_rel.z;
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 <= max_light_d2 {
                    cands.push((d2, [lx as f32, ly as f32, lz as f32], l[3]));
                }
            }
        }
        // The light over a front door falls on the steps and whoever stands there
        let real = crate::town_shaders::real();
        if real {
            for h in self.hero_buildings.active.iter().filter_map(|(k, _)| self.hero_buildings.meshes.get(k)) {
                let up = h.job.abs.normalize();
                let door = DVec3::new(h.door[0] as f64, h.door[1] as f64, h.door[2] as f64);
                let out = door.sub(up.scale(door.dot(up)));
                if out.len_sq() < 1.0 {
                    continue;
                }
                let p = h.job.abs.add(door).add(up.scale(2.5)).add(out.normalize().scale(1.3));
                let d2 = p.sub(cam_abs).len_sq();
                if d2 < 90.0 * 90.0 {
                    cands.push((d2, p.sub(origin).to_f32(), -1.0));
                }
            }
        }
        cands.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        // Lamps and signs have places of their own, or a row of lamps would put out all the neon.
        // Each group fades towards its first light left out, so none of them pops.
        let places = match (self.mobile, real) {
            (true, false) => [4, 6, 0],
            (true, true) => [3, 5, 2],
            (false, false) => [7, if beam.is_some() { 7 } else { 9 }, 0],
            (false, true) => [6, if beam.is_some() { 5 } else { 7 }, 3],
        };
        let mut taken = [0usize; 3];
        let mut reach = [max_light_d, max_light_d, 90.0];
        let group = |kind: f32| if kind < -0.5 { 2 } else { (kind > 2.5) as usize };
        cands.retain(|c| {
            let g = group(c.2);
            taken[g] += 1;
            if taken[g] == places[g] + 1 {
                reach[g] = c.0.sqrt();
            }
            taken[g] <= places[g]
        });
        let count = cands.len();
        let neon_cols: [[f32; 3]; 6] = [
            [1.00, 0.30, 0.24],
            [0.16, 0.72, 1.00],
            [1.00, 0.78, 0.20],
            [0.20, 0.92, 0.58],
            [0.98, 0.34, 0.74],
            [1.00, 0.92, 0.76],
        ];
        for i in 0..count {
            let (d2, pos, kind) = cands[i];
            let ki = kind.round() as i32;
            let (radius, col, intensity) = match ki {
                -1 => (15.0f32, [1.00f32, 0.76, 0.48], 1.5f32), // over a door
                0 => (34.0f32, [1.00f32, 0.62, 0.26], 1.7f32), // warm sodium residential streetlamp
                1 => (44.0f32, [1.00f32, 0.74, 0.42], 1.8f32), // crisp warm-white arterial / boulevard LED lamp
                2 => (28.0f32, [0.96f32, 0.80, 0.58], 1.1f32), // intersection overhead ambient wash
                n => {
                    let nc = neon_cols[((n - 3).rem_euclid(6)) as usize];
                    // Light off a sign is paler than the sign
                    if real { (24.0, nc.map(|c| c * 0.62 + 0.30), 2.3) } else { (24.0f32, nc, 3.6f32) } // colorful commercial neon sign wash
                }
            };
            // Lamps crowded round a junction share their light
            let crowd = if ki > 2 || ki < 0 {
                0.0
            } else {
                let near = |q: &[f32; 3]| (0..3).map(|k| (q[k] - pos[k]).powi(2)).sum::<f32>();
                cands.iter().filter(|c| c.2 < 2.5 && c.2 > -0.5).map(|c| (1.0 - near(&c.1) / 900.0).max(0.0)).sum::<f32>() - 1.0
            };
            let intensity = intensity / (1.0 + 0.9 * crowd);
            // Smooth edge fadeout near `max_light_d` so distant lights never pop as camera moves!
            let d = d2.sqrt() as f32;
            let far = reach[group(kind)] as f32;
            let edge_fade = 1.0 - ((d - far * 0.7) / (far * 0.3)).clamp(0.0, 1.0);
            let p_off = i * 4;
            out_ubo[p_off] = pos[0];
            out_ubo[p_off + 1] = pos[1];
            out_ubo[p_off + 2] = pos[2];
            out_ubo[p_off + 3] = radius;
            let c_off = 64 + i * 4;
            out_ubo[c_off] = col[0];
            out_ubo[c_off + 1] = col[1];
            out_ubo[c_off + 2] = col[2];
            out_ubo[c_off + 3] = intensity * night_strength * edge_fade;
        }
        out_ubo[128] = count as f32;
        out_ubo[129] = night_strength;
        // The headlights of the player's car take the last two places: where they are, and where they shine
        out_ubo[130] = 0.0;
        if let Some((at, to)) = beam {
            out_ubo[130] = 1.0;
            out_ubo[56..59].copy_from_slice(&at.to_f32());
            out_ubo[60..63].copy_from_slice(&to.normalize().to_f32());
        }
        out_ubo[131] = 0.0;
    }

    /// Resolve horizontal collisions against ALL static world objects (buildings, viaduct guardrails,
    /// railway tracks, train stations, forest/park trees, landmarks, piers, catenary poles & street props)
    /// PLUS live moving traffic (sedans, buses, cargo trucks & multi-car trains)!
    pub fn resolve_earth_obstacles(
        &self,
        pos_abs: DVec3,
        car_alt_m: f64,
        car_radius: f64,
        on_bridge: bool,
    ) -> Option<(DVec3, DVec3)> {
        let mut total_push = DVec3::ZERO;
        let mut total_nrm = DVec3::ZERO;
        let mut hit = false;
        let at_hand = self.at_hand(pos_abs);
        for (center, high, collider) in &at_hand.cells {
            if towards(*center, *high, pos_abs).len() > 1450.0 {
                continue;
            }
            if let Some((p, n)) = collider.resolve_obstacles(pos_abs, car_alt_m, car_radius, false) {
                total_push = total_push.add(p);
                total_nrm = total_nrm.add(n);
                hit = true;
            }
        }
        if on_bridge {
            let near = at_hand.cells.iter().filter(|c| towards(c.0, c.1, pos_abs).len() <= 1450.0).map(|c| &c.2);
            if let Some((p, n)) = guardrail_push(near, pos_abs, car_alt_m, car_radius) {
                total_push = total_push.add(p);
                total_nrm = total_nrm.add(n);
                hit = true;
            }
        }

        // Dynamic live traffic & moving multi-car train collisions (Sedan, Bus, Truck, TrainCar, FreightCar)!
        if self.has_actors_origin {
            let up = pos_abs.normalize();
            let car_rel = pos_abs.sub(self.actors_origin);
            let kind_half_dims: [(usize, f64, f64); 6] = [
                (ActorKind::Sedan as usize, 1.05, 2.25),
                (ActorKind::Bus as usize, 1.30, 4.70),
                (ActorKind::Truck as usize, 1.30, 4.15),
                (ActorKind::TrainCar as usize, 1.55, 5.45),
                (ActorKind::FreightCar as usize, 1.55, 5.45),
                (ActorKind::Pedestrian as usize, 0.22, 0.16),
            ];
            for &(k_idx, hw, hd) in &kind_half_dims {
                let people = k_idx == ActorKind::Pedestrian as usize;
                // People jump aside for cars; only somebody on foot can bump into them
                if people && !(0.2..0.6).contains(&car_radius) {
                    continue;
                }
                let buf = &self.actor_scratch[k_idx];
                let n = buf.len() / ACTOR_INSTANCE_STRIDE;
                for i in 0..n {
                    if people && self.player_ped == Some(i) {
                        continue;
                    }
                    let o = i * ACTOR_INSTANCE_STRIDE;
                    let a_rel = DVec3::new(buf[o] as f64, buf[o + 1] as f64, buf[o + 2] as f64);
                    let diff = car_rel.sub(a_rel);
                    let max_r = hd + car_radius + 1.0;
                    if diff.len_sq() > max_r * max_r {
                        continue;
                    }
                    let dy = diff.dot(up);
                    if dy < -2.4 || dy > 3.8 {
                        continue;
                    }
                    let a_fwd = DVec3::new(buf[o + 4] as f64, buf[o + 5] as f64, buf[o + 6] as f64).normalize();
                    let a_right = a_fwd.cross(up).normalize();
                    let lx = diff.dot(a_right);
                    let lz = diff.dot(a_fwd);
                    let cx = lx.clamp(-hw, hw);
                    let cz = lz.clamp(-hd, hd);
                    let rx = lx - cx;
                    let rz = lz - cz;
                    let d2 = rx * rx + rz * rz;
                    if d2 < car_radius * car_radius {
                        let (px_l, pz_l) = if d2 > 1e-6 {
                            let d = d2.sqrt();
                            let pen = car_radius - d;
                            (rx / d * pen, rz / d * pen)
                        } else {
                            (if lx >= 0.0 { hw - lx + car_radius } else { -(lx + hw + car_radius) }, 0.0)
                        };
                        let wp = a_right.scale(px_l).add(a_fwd.scale(pz_l));
                        let wlen = wp.len();
                        if wlen > 1e-6 {
                            total_push = total_push.add(wp);
                            total_nrm = total_nrm.add(wp.scale(1.0 / wlen));
                            hit = true;
                        }
                    }
                }
            }
        }

        if hit {
            let nl = total_nrm.len();
            let nrm = if nl > 1e-6 { total_nrm.scale(1.0 / nl) } else { DVec3::ZERO };
            Some((total_push, nrm))
        } else {
            None
        }
    }

    /// Map visible Earth tiles (levels 11..16) to canonical `SCATTER_LEVEL = 13` cells,
    /// prioritize forward-frustum cells, build smoothly within a tiny per-frame budget, and apply
    /// continuous distance-based density thinning (100% near -> 50% mid -> 25% far canopy clusters!)
    /// so distant mountain forests reach 15–19 km with ZERO extra GPU load!
    pub fn prepare_frame(
        &mut self,
        gl: &GL,
        draw_list: &[(TileKey, f64)],
        cam_abs: DVec3,
        origin: DVec3,
        cam_fwd: DVec3,
        quality: u8,
        allow_new_builds: bool,
        jobs: &mut JobQueue,
    ) -> usize {
        self.frame += 1;
        let ease = if self.mobile && quality == 0 { ease() } else { 0 };
        let max_dist = Self::max_scatter_dist(self.mobile, quality);
        let (fade_in, fade_out) = Self::near_lod_dist(self.mobile, quality);
        let close_out = self.close_lod_dist(quality).1;
        // Overlap margin (> 22m repack stride, 1.7 times for small trees) ensures EVERY tree in [fade_in, fade_out]
        // is already packed in BOTH near 3D & far impostor buffers before entering the crossfade band!
        let near_max2 = ((fade_out as f64) + 40.0).powi(2);
        let far_min2 = ((fade_in as f64) - 40.0).max(0.0).powi(2);
        let far_max2 = (max_dist + 400.0).powi(2);

        let max_near_each = if self.mobile { [1400, 900, 500][ease] } else if quality == 0 { 2000 } else { 3400 };
        let max_impostors = if self.mobile {
            if quality == 0 { [9000, 7500, 5000][ease] } else { 13_000 }
        } else if quality == 0 {
            18_000
        } else if quality == 1 {
            30_000
        } else {
            36_000
        };
        // Megacity cells hold ~4x more towers: pull the voxel tier in so the near budget is never exhausted
        let (b_in, b_out) = if self.city[0] > 0.05 {
            match (self.mobile, quality) {
                (true, 0) => [(210.0, 280.0), (170.0, 225.0), (125.0, 170.0)][ease],
                (true, _) => (210.0, 280.0),
                (false, 0) => (270.0, 350.0),
                (false, 1) => (360.0, 460.0),
                _ => (700.0, 860.0),
            }
        } else {
            Self::near_bldg_lod_dist(self.mobile, quality)
        };
        self.bldg_lod = (b_in, b_out);
        let b_near_max2 = ((b_out as f64) + 95.0).powi(2);
        let b_far_min2 = ((b_in as f64) - 95.0).max(0.0).powi(2);
        let max_near_bldgs = if self.mobile { [800, 600, 380][ease] } else if quality == 0 { 1800 } else { 3600 };
        let (crown_reach, max_far_shapes) = if self.mobile { ([3200.0, 2600.0, 1800.0][ease], [700usize, 550, 350][ease]) } else { (6500.0, 3000usize) };
        let max_far_bldgs = if self.mobile { 2600 } else if quality == 0 { 7000 } else { 14_000 };

        let mut seen: HashSet<TileKey> = HashSet::with_capacity_and_hasher(128, Default::default());
        let mut cells: Vec<(TileKey, f64)> = Vec::with_capacity(128);
        let cell_reach = max_dist + 1400.0;
        let n_cells_l13 = (1u32 << SCATTER_LEVEL) as f64;
        let step_l13 = 2.0 / n_cells_l13;

        let mut push_cell = |ck: TileKey| {
            if !seen.insert(ck) {
                return;
            }
            let u = -1.0 + (ck.ix as f64 + 0.5) * step_l13;
            let v = -1.0 + (ck.iy as f64 + 0.5) * step_l13;
            let approx_pos = cube_to_sphere_dir(ck.face, u, v).scale(R_EARTH);
            // Whatever height a cell has that is not built yet
            let to_c = self.cache.get(&ck).map_or_else(|| towards(approx_pos, [0.0, 2800.0], cam_abs), |c| c.towards(cam_abs));
            let d = to_c.len();
            if d > cell_reach {
                return;
            }
            // Distance-adaptive forward-frustum culling (accounts for L13 cell half-diagonal ~1150m + wide FOV!)
            // Eliminates off-screen left/right/rear far cells so 100% of impostor budget fills the mountains ahead!
            if d > 1600.0 {
                let cos_a = to_c.dot(cam_fwd) / d;
                let min_cos = 0.56 - (1250.0 / d).min(0.56);
                if cos_a < min_cos {
                    return;
                }
            }
            cells.push((ck, d));
        };

        for &(key, dist_surf) in draw_list {
            if dist_surf > max_dist + 4500.0 || key.level < SCATTER_LEVEL - 2 {
                continue;
            }
            if key.level >= SCATTER_LEVEL {
                let shift = key.level - SCATTER_LEVEL;
                push_cell(TileKey {
                    face: key.face,
                    level: SCATTER_LEVEL,
                    ix: key.ix >> shift,
                    iy: key.iy >> shift,
                });
            } else if key.level == SCATTER_LEVEL - 1 {
                for dy in 0..2u32 {
                    for dx in 0..2u32 {
                        push_cell(TileKey {
                            face: key.face,
                            level: SCATTER_LEVEL,
                            ix: key.ix * 2 + dx,
                            iy: key.iy * 2 + dy,
                        });
                    }
                }
            } else {
                // Level 11 distant ridge tiles -> expand into forward-visible L13 forest cells!
                for dy in 0..4u32 {
                    for dx in 0..4u32 {
                        push_cell(TileKey {
                            face: key.face,
                            level: SCATTER_LEVEL,
                            ix: key.ix * 4 + dx,
                            iy: key.iy * 4 + dy,
                        });
                    }
                }
            }
        }

        cells.sort_unstable_by(|a, b| a.1.total_cmp(&b.1));

        let f = self.frame;
        let mut built_this_frame = std::mem::take(&mut self.arrived);
        // Strictly cap to 1 scatter cell build per frame so frame pacing stays silky-smooth!
        let build_cap = if !allow_new_builds { 0 } else { 1 };
        let t_build0 = js_sys::Date::now();

        for &(ck, _) in &cells {
            if !self.cache.contains_key(&ck) {
                if jobs.is_async() {
                    jobs.request(JobKind::Cell, ck, 0);
                    continue;
                }
                if built_this_frame >= build_cap || (built_this_frame > 0 && (js_sys::Date::now() - t_build0) > 1.5) {
                    continue;
                }
                self.changes += 1;
                self.cache.insert(ck, CachedCell::new(build_cell(ck, self.mobile), f));
                built_this_frame += 1;
            }
            if let Some(cell) = self.cache.get_mut(&ck) {
                cell.last_used = f;
            }
        }

        let origin_changed = origin.dist(self.last_pack_origin) > 1e-3;
        let moved = cam_abs.dist(self.last_pack_cam) > 22.0;
        let turned = cam_fwd.dot(self.last_pack_fwd) < 0.945;
        // One mesh per frame; the repack that shows them waits for a batch
        self.hero_pending |= self.hero_buildings.build_queued(gl, f, jobs);
        let need_repack = !self.has_packed
            || built_this_frame > 0
            || self.hero_pending
            || self.tree_repack
            || origin_changed
            || moved
            || turned
            || cells.len() != self.last_cell_count
            || (self.total_tree_count() == 0 && self.total_building_count() == 0 && !cells.is_empty());

        if need_repack {
            self.hero_pending = false;
            self.trees.iter_mut().chain(&mut self.close_trees).for_each(|t| t.begin_frame());
            self.impostors.begin_frame();
            self.hero_buildings.active.clear();
            self.hero_buildings.queue.clear();
            self.hero_buildings.built_since_pack = 0;
            for b in &mut self.buildings {
                b.begin_frame();
            }
            self.far_buildings.begin_frame();
            self.far_shapes.iter_mut().for_each(|b| b.begin_frame());
            let mut near_bldg_total = 0usize;

            let cam_rel = cam_abs.sub(origin);
            let cx = cam_rel.x as f32;
            let cy = cam_rel.y as f32;
            let cz = cam_rel.z as f32;

            // Pre-select buildings within `(h_out + 38m)` for progressive, silky IGN-crossfaded Hero promotion!
            // Extra 38m margin (> 22m repack stride) ensures EVERY approaching building is already cached
            // BEFORE entering `[h_in, h_out]`, eliminating ALL sudden pops while driving fast!
            let (h_in, h_out) = Self::hero_lod_dist(self.mobile, quality);
            let hero_capture_d = (h_out as f64) + 38.0;
            let hero_capture_d2 = hero_capture_d * hero_capture_d;
            let hero_skip_voxel_d2 = ((h_in as f64) - 32.0).max(0.0).powi(2);
            let max_heroes = if self.mobile { [12usize, 9, 6][ease] } else if quality == 0 { 18usize } else { 28usize };
            // `(priority_score, d2, ck, arch, inst_idx, rel_pos3, bldg_abs, width, height, rot_y, seed, style_zone)`
            let mut hero_cands: Vec<(f64, f64, TileKey, u8, u32, [f32; 3], DVec3, f64, f64, f64, f32, f32)> = Vec::new();
            for &(ck, _) in &cells {
                if let Some(cell) = self.cache.get(&ck) {
                    if cell.data.building_count == 0 || cell.dist(cam_abs) > 1350.0 {
                        continue;
                    }
                    let rel = cell.center.sub(origin).to_f32();
                    for a in 0..NUM_ENTERABLE_ARCHETYPES {
                        let src = &cell.data.voxel_buildings[a];
                        let cnt = src.len() / INSTANCE_STRIDE_FLOATS;
                        for i in 0..cnt {
                            let b = i * INSTANCE_STRIDE_FLOATS;
                            let rx = src[b] + rel[0];
                            let ry = src[b + 1] + rel[1];
                            let rz = src[b + 2] + rel[2];
                            let dx = (rx - cx) as f64;
                            let dy = (ry - cy) as f64;
                            let dz = (rz - cz) as f64;
                            let d2 = dx * dx + dy * dy + dz * dz;
                            if d2 <= hero_capture_d2 {
                                let d = d2.sqrt().max(1.0);
                                let fwd_cos = (dx * cam_fwd.x + dy * cam_fwd.y + dz * cam_fwd.z) / d;
                                // Prioritize buildings ahead of the camera so buildings we drive toward ALWAYS crossfade!
                                let prio = if d < 65.0 || fwd_cos > 0.1 { d } else { d * 1.45 };
                                let bldg_abs = cell.center.add(DVec3::new(src[b] as f64, src[b + 1] as f64, src[b + 2] as f64));
                                hero_cands.push((
                                    prio, d2, ck, a as u8, i as u32, [rx, ry, rz], bldg_abs,
                                    src[b + 3] as f64, src[b + 4] as f64, src[b + 5] as f64,
                                    src[b + 6], src[b + 7],
                                ));
                            }
                        }
                    }
                }
            }
            hero_cands.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            hero_cands.truncate(max_heroes);
            let mut promoted_heroes: HashSet<(TileKey, u8, u32)> = HashSet::with_capacity_and_hasher(hero_cands.len(), Default::default());
            // Missing meshes are queued nearest first and built one per frame; their voxel tier stands in meanwhile
            let mut build_now = if self.has_packed || jobs.is_async() { 0 } else { 10 };
            for &(_, _, ck, a, i, rpos, abs, width, height, rot_y, seed, style_zone) in &hero_cands {
                let key = (ck, a, i);
                if !self.hero_buildings.meshes.contains_key(&key) {
                    let job = HeroJob { key, abs, width, height, rot_y: rot_y as f64, seed, style_zone };
                    if build_now == 0 {
                        self.hero_buildings.queue.push_back(job);
                        continue;
                    }
                    build_now -= 1;
                    self.hero_buildings.build(gl, &job, f);
                }
                if let Some(h) = self.hero_buildings.meshes.get_mut(&key) {
                    h.last_used = f;
                    promoted_heroes.insert(key);
                    self.hero_buildings.active.push((key, rpos));
                }
            }
            if self.hero_buildings.meshes.len() > 128 {
                self.hero_buildings.evict(gl, f.saturating_sub(65));
            }

            // Same thinning table as `treeReach` in the shader, plus what the camera may move before the next repack
            let reach = max_dist * self.tree_reach as f64;
            let tier_cut2 = [0.30, 0.50, 0.70, 1.0].map(|f| (reach * f + 60.0).powi(2));
            let mut wanted = 0usize;
            self.impostor_shadow_count = 0;

            for &(ck, _) in &cells {
                if let Some(cell) = self.cache.get(&ck) {
                    let cell_dist = cell.dist(cam_abs);
                    if cell_dist > max_dist + 1300.0 {
                        continue;
                    }
                    let rel = cell.center.sub(origin).to_f32();

                    if cell.data.tree_count > 0 {
                        let src = &cell.data.trees;
                        let count = cell.data.tree_count;
                        let cell_far_only = cell_dist > (fade_out as f64) + 1050.0;
                        let cell_tier3_only = cell_dist > (reach * 0.70 + 1200.0);
                        for i in 0..count {
                            let b = i * INSTANCE_STRIDE_FLOATS;
                            if cell_tier3_only {
                                let tier = (src[b + 6] * 17.31 + 0.13).fract();
                                if tier < 0.88 {
                                    continue;
                                }
                            }
                            let tx = src[b] + rel[0] - cx;
                            let ty = src[b + 1] + rel[1] - cy;
                            let tz = src[b + 2] + rel[2] - cz;
                            let d2 = (tx as f64) * (tx as f64) + (ty as f64) * (ty as f64) + (tz as f64) * (tz as f64);
                            if d2 > far_max2 {
                                continue;
                            }
                            // As in `tree_vs`
                            let lod2 = d2 * ((12.0 / src[b + 4]).clamp(1.0, 1.7) as f64).powi(2);
                            if !cell_far_only && lod2 <= near_max2 {
                                // As in `tree_vs`
                                let i = shape_index(src[b + 7]) * VARIANTS + (((src[b + 6] * 5.3).fract() * VARIANTS as f32) as usize).min(VARIANTS - 1);
                                self.trees[i].push_one(src, b, rel, max_near_each);
                                // The camera moves up to 22 m before the next repack
                                if close_out > 0.0 && (d2.sqrt() as f32 - 24.0) * (12.0 / src[b + 4]).clamp(1.0, 1.7) < close_out {
                                    self.close_trees[i].push_one(src, b, rel, 400);
                                }
                            }
                            if cell_far_only || lod2 >= far_min2 {
                                let tier = (src[b + 6] * 17.31 + 0.13).fract();
                                let class = (tier >= 0.50) as usize + (tier >= 0.75) as usize + (tier >= 0.88) as usize;
                                if d2 <= tier_cut2[class] {
                                    wanted += 1;
                                    self.impostors.push_one(src, b, rel, max_impostors);
                                }
                            }
                        }
                        // Cells come nearest first, and beyond this no tree throws a shadow (`WOODS_END`)
                        if cell_dist < 3_600.0 {
                            self.impostor_shadow_count = self.impostors.inst_count;
                        }
                    }

                    if cell.data.building_count > 0 && cell_dist < 9500.0 {
                        // Fast far-only city bypass: dump entire far cell directly into 1-draw-call 10-tri skyline batch!
                        if cell_dist > (b_out as f64) + 1150.0 {
                            for (a, src) in cell.data.voxel_buildings.iter().enumerate().filter(|(_, s)| !s.is_empty()) {
                                if a < FIRST_MONUMENT {
                                    self.far_buildings.push_tile(src, rel, max_far_bldgs);
                                } else if a < FIRST_CROWN || cell_dist < crown_reach {
                                    self.far_shapes[a - FIRST_MONUMENT].push_tile(src, rel, max_far_shapes);
                                }
                            }
                        } else {
                            for a in 0..NUM_VOXEL_ARCHETYPES {
                                let src = &cell.data.voxel_buildings[a];
                                let cnt = src.len() / INSTANCE_STRIDE_FLOATS;
                                for i in 0..cnt {
                                    let b = i * INSTANCE_STRIDE_FLOATS;
                                    let bx = src[b] + rel[0] - cx;
                                    let by = src[b + 1] + rel[1] - cy;
                                    let bz = src[b + 2] + rel[2] - cz;
                                    let d2 = (bx as f64) * (bx as f64) + (by as f64) * (by as f64) + (bz as f64) * (bz as f64);
                                    // Behind the camera (beyond shadow-caster range) nothing can become visible before the next repack
                                    if d2 > 420.0 * 420.0 {
                                        let along = (bx as f64) * cam_fwd.x + (by as f64) * cam_fwd.y + (bz as f64) * cam_fwd.z;
                                        if along < 0.28 * d2.sqrt() {
                                            continue;
                                        }
                                    }
                                    let is_promoted = !promoted_heroes.is_empty() && promoted_heroes.contains(&(ck, a as u8, i as u32));
                                    if is_promoted {
                                        // Below `h_in - 32m` it's 100% Hero -> skip Tier-1 completely; inside overlap band, crossfade!
                                        if d2 >= hero_skip_voxel_d2 && near_bldg_total < max_near_bldgs {
                                            self.buildings[a].push_one_hero_fading(src, b, rel, max_near_bldgs);
                                            near_bldg_total += 1;
                                        }
                                        continue;
                                    }
                                    if a >= FIRST_CROWN {
                                        // Roofs come on top of the budget: a house must not lose its own
                                        if d2 <= b_near_max2 {
                                            self.buildings[a].push_one(src, b, rel, max_near_bldgs);
                                        }
                                        if d2 >= b_far_min2 && cell_dist < crown_reach {
                                            self.far_shapes[a - FIRST_MONUMENT].push_one(src, b, rel, max_far_shapes);
                                        }
                                        continue;
                                    }
                                    if d2 <= b_near_max2 && near_bldg_total < max_near_bldgs {
                                        self.buildings[a].push_one(src, b, rel, max_near_bldgs);
                                        near_bldg_total += 1;
                                    }
                                    if d2 >= b_far_min2 {
                                        if a < FIRST_MONUMENT {
                                            self.far_buildings.push_one(src, b, rel, max_far_bldgs);
                                        } else {
                                            self.far_shapes[a - FIRST_MONUMENT].push_one(src, b, rel, max_far_shapes);
                                        }
                                    }
                                }
                            }
                        }
                    }

                }
            }

            // Over budget, thin the whole forest a little instead of leaving its farthest cells bare
            self.tree_repack = wanted > max_impostors && self.tree_reach > 0.3;
            if self.tree_repack {
                self.tree_reach *= ((max_impostors as f32 / wanted as f32).sqrt() * 0.98).max(0.6);
            } else if wanted < max_impostors * 4 / 5 {
                self.tree_reach = (self.tree_reach * 1.05).min(1.0);
            }

            self.trees.iter_mut().chain(&mut self.close_trees).for_each(|t| {
                t.sort_from([cx, cy, cz]);
                t.upload(gl);
            });
            self.impostors.upload(gl);
            for b in &self.buildings {
                b.upload(gl);
            }
            self.far_buildings.upload(gl);
            self.far_shapes.iter().for_each(|b| b.upload(gl));
            self.packs = self.packs.wrapping_add(1).max(1);
            self.last_pack_cam = cam_abs;
            self.last_pack_fwd = cam_fwd;
            self.last_pack_origin = origin;
            self.last_cell_count = cells.len();
            self.has_packed = true;
        }

        let cache_cap = if self.mobile { 180 } else { 360 };
        if self.cache.len() > cache_cap {
            let cutoff = f.saturating_sub(90);
            self.changes += 1;
            self.cache.retain(|_, v| {
                let keep = v.last_used >= cutoff;
                if !keep {
                    v.gpu.iter().flatten().flatten().for_each(|m| m.dispose(gl));
                }
                keep
            });
        }

        // Static layers: refresh the visible set and upload newly seen cells (at most two per frame)
        self.visible_cells.clear();
        let mut uploads = 0;
        let mut city = 0.0f64;
        for &(ck, _) in &cells {
            let Some(cell) = self.cache.get_mut(&ck) else { continue };
            let d = cell.dist(cam_abs);
            if cell.is_city {
                let c = 1.0 - ((d - 900.0) / 4200.0).clamp(0.0, 1.0);
                if c > city {
                    city = c;
                }
            }
            if cell.gpu.is_none() {
                if uploads >= 2 {
                    continue;
                }
                uploads += 1;
                let m = cell.meshes.take().unwrap_or_default();
                cell.gpu = Some([
                    StaticMesh::upload(gl, &m[0], MeshLayout::Road),
                    StaticMesh::upload(gl, &m[1], MeshLayout::Prop),
                    StaticMesh::upload(gl, &m[2], MeshLayout::Prop),
                    StaticMesh::upload(gl, &m[3], MeshLayout::Prop),
                ]);
            }
            self.visible_cells.push((ck, cell.center.sub(origin).to_f32(), d));
        }
        self.city[0] += (city as f32 - self.city[0]) * 0.06;

        built_this_frame
    }

    /// Accept a cell built on a worker.
    /// Have the cells of a town built that is about to come into view. Returns how many of the nearer ones are missing.
    pub fn prefetch(&mut self, o: &Outlook, hub: &CityHubInfo, jobs: &mut JobQueue) -> usize {
        const STEP: f64 = 420.0;
        let up = o.place.normalize();
        let fwd = hub.dir.sub(up).normalize();
        let right = fwd.cross(up).normalize();
        let full = (hub.radius * 1.75 + 1700.0).min(if self.mobile { 3600.0 } else { 5200.0 });
        let mut cells: Vec<(f64, TileKey)> = Vec::new();
        let n = (full / STEP) as i32;
        for i in -1..=n {
            for j in -n..=n {
                let (f, r) = (i as f64 * STEP, j as f64 * STEP);
                let d = f.hypot(r);
                // As wide as the screen will show
                if d > full || (d > 1300.0 && f < 0.52 * d) {
                    continue;
                }
                let k = sphere_dir_to_tile_key(up.add(fwd.scale(f / R_EARTH)).add(right.scale(r / R_EARTH)).normalize(), SCATTER_LEVEL);
                match cells.iter_mut().find(|c| c.1 == k) {
                    Some(c) => c.0 = c.0.min(d),
                    None => cells.push((d, k)),
                }
            }
        }
        cells.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let mut missing = 0;
        for (_, k) in cells {
            match self.cache.get_mut(&k) {
                Some(c) => c.last_used = self.frame,
                None => {
                    missing += 1;
                    jobs.request_ahead(JobKind::Cell, k, 0);
                }
            }
        }
        missing
    }

    pub fn insert_cell(&mut self, key: TileKey, b: CellBuild) {
        if !self.cache.contains_key(&key) {
            self.changes += 1;
                self.cache.insert(key, CachedCell::new(b, self.frame));
            self.arrived += 1;
        }
    }

    pub fn bldg_lod(&self) -> (f32, f32) {
        self.bldg_lod
    }

    /// Pick the street furniture for this frame; `scale` shortens how far it is shown.
    pub fn gather_items(&mut self, gl: &GL, cam: [f32; 3], scale: f32, view: &ViewCull) {
        let cells = self.visible_cells.iter().take_while(|c| c.2 < 1600.0).filter_map(|(k, rel, _)| {
            let d = &self.cache.get(k)?.data;
            Some((*rel, d.items.as_slice(), d.item_blocks.as_slice()))
        });
        self.items.gather(gl, cam, scale, view, cells);
    }

    /// Draw one static layer, block by block with a `view` (camera passes) or whole cells without (shadow
    /// passes). `max_dist` is where the layer has fully faded out; returns the draw-call count.
    pub fn draw_cells(&self, gl: &GL, layer: CellLayer, u_offset: Option<&WebGlUniformLocation>, max_dist: f64, view: Option<&ViewCull>) -> usize {
        // Half diagonal of a cell, plus room for tall landmarks
        let cell_reach = max_dist + if view.is_some() { 1000.0 } else { 0.0 };
        let mut calls = 0;
        for (ck, rel, d) in &self.visible_cells {
            if *d > cell_reach {
                break;
            }
            let mesh = self.cache.get(ck).and_then(|c| c.gpu.as_ref()).and_then(|g| g[layer as usize].as_ref());
            if let Some(m) = mesh {
                gl.uniform3f(u_offset, rel[0], rel[1], rel[2]);
                if let Some(v) = view {
                    calls += m.draw_visible(gl, *rel, v, max_dist as f32);
                    continue;
                }
                gl.bind_vertex_array(Some(&m.vao));
                gl.draw_elements_with_i32(GL::TRIANGLES, m.index_count, GL::UNSIGNED_INT, 0);
                calls += 1;
            }
        }
        calls
    }

    /// The same into a shadow map: only the blocks that can throw a shadow into it.
    pub fn draw_casters(&self, gl: &GL, layer: CellLayer, u_offset: Option<&WebGlUniformLocation>, max_dist: f64, map: &crate::gpu_structures::ShadowBox) -> usize {
        let (mid, right, up, half) = (map.mid.to_f32(), map.right.to_f32(), map.up.to_f32(), map.half as f32);
        let mut calls = 0;
        for (ck, rel, d) in &self.visible_cells {
            if *d > max_dist {
                break;
            }
            let mesh = self.cache.get(ck).and_then(|c| c.gpu.as_ref()).and_then(|g| g[layer as usize].as_ref());
            if let Some(m) = mesh {
                gl.uniform3f(u_offset, rel[0], rel[1], rel[2]);
                calls += m.draw_where(gl, |c, r| {
                    let p: [f32; 3] = std::array::from_fn(|k| c[k] + rel[k] - mid[k]);
                    let off = |a: &[f32; 3]| (p[0] * a[0] + p[1] * a[1] + p[2] * a[2]).abs();
                    off(&right).max(off(&up)) < half + r
                });
            }
        }
        calls
    }
}
