//! Batched GPU Instanced Renderer for Multi-Species 2-Tier LOD Forests & 3D Procedural Cities.
//! - Near/Mid (< 880m desktop / < 580m mobile): Detailed branching Conifers (1 drawcall) + Broadleafs (1 drawcall)
//! - Far (740m .. 10.5 km): Ultra-light 4-triangle Crossed Impostors (1 drawcall, up to 14,000 forest trees!)
//! - Anchored to canonical `SCATTER_LEVEL = 13` cells with 1-cell/frame build budget & dirty-checked VBO uploads!

use std::collections::{HashMap, HashSet};
use seamoon_core::citizen_sim::{CitizenWorldSim, SimCellRef};
use seamoon_core::flight::{FlightMode, FlightSim};
use seamoon_core::hero_building::{build_hero_building_mesh, HeroBuildingMesh, HERO_VERTEX_STRIDE};
use seamoon_core::living_city::{
    build_all_actor_meshes, pack_buggy_wheel_state, populate_cell_trains,
    populate_cell_wildlife_and_boats, push_actor_instance, push_actor_instance_full,
    push_actor_instance_morph, ActorKind, ACTOR_INSTANCE_STRIDE, ACTOR_VERTEX_STRIDE,
    NUM_ACTOR_KINDS,
};
use seamoon_core::math::DVec3;
use seamoon_core::road_net::{SurfaceHit, ROAD_VERTEX_STRIDE};
use seamoon_core::street_props::PROP_VERTEX_STRIDE;
use seamoon_core::scatter::{
    build_broadleaf_unit_mesh, build_conifer_unit_mesh, build_tile_scatter,
    build_tree_impostor_mesh, TileScatter, INSTANCE_STRIDE_FLOATS, SCATTER_LEVEL,
    TREE_VERTEX_STRIDE,
};
use seamoon_core::tiles::{cube_to_sphere_dir, sphere_dir_to_tile_key, TileKey};
use seamoon_core::terrain::{terrain_height, R_EARTH};
use seamoon_core::voxel_city::{
    build_all_voxel_archetypes, build_far_building_unit_mesh, NUM_VOXEL_ARCHETYPES,
    VOXEL_VERTEX_STRIDE,
};
use web_sys::{WebGl2RenderingContext as GL, WebGlBuffer, WebGlVertexArrayObject};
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
    /// `is_tree = true`: 9-float stride (`pos3 + norm3 + uvPart3` at `loc 0, 1, 2`)
    /// `is_tree = false`: 8-float voxel building stride (`pos3 + norm3 + matAo2` at `loc 0, 1, 2`)
    fn new(gl: &GL, verts: &[f32], indices: &[u16], is_tree: bool, init_cap: usize) -> Result<Self, String> {
        let vao = gl.create_vertex_array().ok_or("inst vao failed")?;
        let vbo = gl.create_buffer().ok_or("inst vbo failed")?;
        let ibo = gl.create_buffer().ok_or("inst ibo failed")?;
        let inst_vbo = gl.create_buffer().ok_or("inst instance vbo failed")?;

        gl.bind_vertex_array(Some(&vao));
        upload_f32_buffer(gl, GL::ARRAY_BUFFER, &vbo, verts, GL::STATIC_DRAW);
        upload_u16_buffer(gl, GL::ELEMENT_ARRAY_BUFFER, &ibo, indices, GL::STATIC_DRAW);

        let v_stride = ((if is_tree { TREE_VERTEX_STRIDE } else { VOXEL_VERTEX_STRIDE }) * 4) as i32;
        gl.enable_vertex_attrib_array(0);
        gl.vertex_attrib_pointer_with_i32(0, 3, GL::FLOAT, false, v_stride, 0);
        gl.enable_vertex_attrib_array(1);
        gl.vertex_attrib_pointer_with_i32(1, 3, GL::FLOAT, false, v_stride, 12);
        gl.enable_vertex_attrib_array(2);
        gl.vertex_attrib_pointer_with_i32(2, if is_tree { 3 } else { 2 }, GL::FLOAT, false, v_stride, 24);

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

    pub fn upload(&self, gl: &GL) {
        if self.inst_count > 0 {
            upload_f32_buffer(gl, GL::ARRAY_BUFFER, &self.inst_vbo, &self.scratch, GL::DYNAMIC_DRAW);
        }
    }
}

/// Single-Draw-Call Batched 3D Road, Expressway, Arched River Bridge & Concrete Pier Mesh!
pub struct BatchedRoadMesh {
    pub vao: WebGlVertexArrayObject,
    vbo: WebGlBuffer,
    ibo: WebGlBuffer,
    pub index_count: i32,
    verts: Vec<f32>,
    indices: Vec<u32>,
}

impl BatchedRoadMesh {
    fn new(gl: &GL) -> Result<Self, String> {
        let vao = gl.create_vertex_array().ok_or("road vao failed")?;
        let vbo = gl.create_buffer().ok_or("road vbo failed")?;
        let ibo = gl.create_buffer().ok_or("road ibo failed")?;
        gl.bind_vertex_array(Some(&vao));
        gl.bind_buffer(GL::ARRAY_BUFFER, Some(&vbo));
        let stride = (ROAD_VERTEX_STRIDE * 4) as i32;
        gl.enable_vertex_attrib_array(0);
        gl.vertex_attrib_pointer_with_i32(0, 3, GL::FLOAT, false, stride, 0);
        gl.enable_vertex_attrib_array(1);
        gl.vertex_attrib_pointer_with_i32(1, 3, GL::FLOAT, false, stride, 12);
        gl.enable_vertex_attrib_array(2);
        gl.vertex_attrib_pointer_with_i32(2, 3, GL::FLOAT, false, stride, 24);
        gl.bind_buffer(GL::ELEMENT_ARRAY_BUFFER, Some(&ibo));
        gl.bind_vertex_array(None);
        Ok(Self {
            vao,
            vbo,
            ibo,
            index_count: 0,
            verts: Vec::with_capacity(64_000 * ROAD_VERTEX_STRIDE),
            indices: Vec::with_capacity(96_000),
        })
    }

    pub fn begin_frame(&mut self) {
        self.verts.clear();
        self.indices.clear();
        self.index_count = 0;
    }

    pub fn push_cell(&mut self, src_v: &[f32], src_i: &[u32], rel: [f32; 3], max_verts: usize) {
        if src_i.is_empty() {
            return;
        }
        let add_v = src_v.len() / ROAD_VERTEX_STRIDE;
        let base_v = self.verts.len() / ROAD_VERTEX_STRIDE;
        if base_v + add_v > max_verts {
            return;
        }
        self.verts.reserve(src_v.len());
        for i in 0..add_v {
            let b = i * ROAD_VERTEX_STRIDE;
            self.verts.push(src_v[b] + rel[0]);
            self.verts.push(src_v[b + 1] + rel[1]);
            self.verts.push(src_v[b + 2] + rel[2]);
            self.verts.extend_from_slice(&src_v[b + 3..b + ROAD_VERTEX_STRIDE]);
        }
        let bv = base_v as u32;
        self.indices.reserve(src_i.len());
        for &ix in src_i {
            self.indices.push(ix + bv);
        }
        self.index_count = self.indices.len() as i32;
    }

    pub fn upload(&self, gl: &GL) {
        if self.index_count > 0 {
            upload_f32_buffer(gl, GL::ARRAY_BUFFER, &self.vbo, &self.verts, GL::DYNAMIC_DRAW);
            upload_u32_buffer(gl, GL::ELEMENT_ARRAY_BUFFER, &self.ibo, &self.indices, GL::DYNAMIC_DRAW);
        }
    }
}

/// Instanced 3D Voxel Actor Mesh (Cars, Buses, Trucks, Trains, Pedestrians, Player Buggy & Airplane).
pub struct BatchedActorMesh {
    pub vao: WebGlVertexArrayObject,
    _vbo: WebGlBuffer,
    _ibo: WebGlBuffer,
    inst_vbo: WebGlBuffer,
    pub index_count: i32,
    pub inst_count: i32,
    pub scratch: Vec<f32>,
}

impl BatchedActorMesh {
    fn new(gl: &GL, verts: &[f32], indices: &[u16], init_cap: usize) -> Result<Self, String> {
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
            index_count: indices.len() as i32,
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

/// Single-Draw-Call Batched 3D Streetscape Props Mesh (Traffic Lights, Streetlamps, Neon Signs, Guardrails, Benches)!
pub struct BatchedPropMesh {
    pub vao: WebGlVertexArrayObject,
    vbo: WebGlBuffer,
    ibo: WebGlBuffer,
    pub index_count: i32,
    verts: Vec<f32>,
    indices: Vec<u32>,
}

impl BatchedPropMesh {
    fn new(gl: &GL) -> Result<Self, String> {
        let vao = gl.create_vertex_array().ok_or("prop vao failed")?;
        let vbo = gl.create_buffer().ok_or("prop vbo failed")?;
        let ibo = gl.create_buffer().ok_or("prop ibo failed")?;
        gl.bind_vertex_array(Some(&vao));
        gl.bind_buffer(GL::ARRAY_BUFFER, Some(&vbo));
        let stride = (PROP_VERTEX_STRIDE * 4) as i32;
        gl.enable_vertex_attrib_array(0);
        gl.vertex_attrib_pointer_with_i32(0, 3, GL::FLOAT, false, stride, 0);
        gl.enable_vertex_attrib_array(1);
        gl.vertex_attrib_pointer_with_i32(1, 3, GL::FLOAT, false, stride, 12);
        gl.enable_vertex_attrib_array(2);
        gl.vertex_attrib_pointer_with_i32(2, 4, GL::FLOAT, false, stride, 24);
        gl.bind_buffer(GL::ELEMENT_ARRAY_BUFFER, Some(&ibo));
        gl.bind_vertex_array(None);
        Ok(Self {
            vao,
            vbo,
            ibo,
            index_count: 0,
            verts: Vec::with_capacity(28_000 * PROP_VERTEX_STRIDE),
            indices: Vec::with_capacity(42_000),
        })
    }

    pub fn begin_frame(&mut self) {
        self.verts.clear();
        self.indices.clear();
        self.index_count = 0;
    }

    pub fn push_cell(&mut self, src_v: &[f32], src_i: &[u32], rel: [f32; 3], max_verts: usize) {
        if src_i.is_empty() {
            return;
        }
        let add_v = src_v.len() / PROP_VERTEX_STRIDE;
        let base_v = self.verts.len() / PROP_VERTEX_STRIDE;
        if base_v + add_v > max_verts {
            return;
        }
        self.verts.reserve(src_v.len());
        for i in 0..add_v {
            let b = i * PROP_VERTEX_STRIDE;
            self.verts.push(src_v[b] + rel[0]);
            self.verts.push(src_v[b + 1] + rel[1]);
            self.verts.push(src_v[b + 2] + rel[2]);
            self.verts.extend_from_slice(&src_v[b + 3..b + PROP_VERTEX_STRIDE]);
        }
        let bv = base_v as u32;
        self.indices.reserve(src_i.len());
        for &ix in src_i {
            self.indices.push(ix + bv);
        }
        self.index_count = self.indices.len() as i32;
    }

    pub fn upload(&self, gl: &GL) {
        if self.index_count > 0 {
            upload_f32_buffer(gl, GL::ARRAY_BUFFER, &self.vbo, &self.verts, GL::DYNAMIC_DRAW);
            upload_u32_buffer(gl, GL::ELEMENT_ARRAY_BUFFER, &self.ibo, &self.indices, GL::DYNAMIC_DRAW);
        }
    }
}

/// Single-Draw-Call Batched Tier-0 High-Detail Enterable Hero Buildings (Opaque + Translucent Glass)!
pub struct BatchedHeroMesh {
    pub opaque_vao: WebGlVertexArrayObject,
    opaque_vbo: WebGlBuffer,
    opaque_ibo: WebGlBuffer,
    pub opaque_index_count: i32,
    opaque_verts: Vec<f32>,
    opaque_indices: Vec<u32>,

    pub glass_vao: WebGlVertexArrayObject,
    glass_vbo: WebGlBuffer,
    glass_ibo: WebGlBuffer,
    pub glass_index_count: i32,
    glass_verts: Vec<f32>,
    glass_indices: Vec<u32>,

    pub hero_count: i32,
}

impl BatchedHeroMesh {
    fn setup_vao(gl: &GL, vbo: &WebGlBuffer, ibo: &WebGlBuffer) -> Result<WebGlVertexArrayObject, String> {
        let vao = gl.create_vertex_array().ok_or("hero vao failed")?;
        gl.bind_vertex_array(Some(&vao));
        gl.bind_buffer(GL::ARRAY_BUFFER, Some(vbo));
        let stride = (HERO_VERTEX_STRIDE * 4) as i32;
        gl.enable_vertex_attrib_array(0);
        gl.vertex_attrib_pointer_with_i32(0, 3, GL::FLOAT, false, stride, 0);
        gl.enable_vertex_attrib_array(1);
        gl.vertex_attrib_pointer_with_i32(1, 3, GL::FLOAT, false, stride, 12);
        gl.enable_vertex_attrib_array(2);
        gl.vertex_attrib_pointer_with_i32(2, 2, GL::FLOAT, false, stride, 24);
        gl.enable_vertex_attrib_array(3);
        gl.vertex_attrib_pointer_with_i32(3, 3, GL::FLOAT, false, stride, 32);
        gl.enable_vertex_attrib_array(4);
        gl.vertex_attrib_pointer_with_i32(4, 3, GL::FLOAT, false, stride, 44);
        gl.enable_vertex_attrib_array(5);
        gl.vertex_attrib_pointer_with_i32(5, 3, GL::FLOAT, false, stride, 56);
        gl.bind_buffer(GL::ELEMENT_ARRAY_BUFFER, Some(ibo));
        gl.bind_vertex_array(None);
        Ok(vao)
    }

    fn new(gl: &GL) -> Result<Self, String> {
        let opaque_vbo = gl.create_buffer().ok_or("hero opaque vbo failed")?;
        let opaque_ibo = gl.create_buffer().ok_or("hero opaque ibo failed")?;
        let opaque_vao = Self::setup_vao(gl, &opaque_vbo, &opaque_ibo)?;
        let glass_vbo = gl.create_buffer().ok_or("hero glass vbo failed")?;
        let glass_ibo = gl.create_buffer().ok_or("hero glass ibo failed")?;
        let glass_vao = Self::setup_vao(gl, &glass_vbo, &glass_ibo)?;
        Ok(Self {
            opaque_vao,
            opaque_vbo,
            opaque_ibo,
            opaque_index_count: 0,
            opaque_verts: Vec::with_capacity(48_000 * HERO_VERTEX_STRIDE),
            opaque_indices: Vec::with_capacity(72_000),
            glass_vao,
            glass_vbo,
            glass_ibo,
            glass_index_count: 0,
            glass_verts: Vec::with_capacity(4_800 * HERO_VERTEX_STRIDE),
            glass_indices: Vec::with_capacity(7_200),
            hero_count: 0,
        })
    }

    pub fn begin_frame(&mut self) {
        self.opaque_verts.clear();
        self.opaque_indices.clear();
        self.opaque_index_count = 0;
        self.glass_verts.clear();
        self.glass_indices.clear();
        self.glass_index_count = 0;
        self.hero_count = 0;
    }

    pub fn push_hero(&mut self, mesh: &HeroBuildingMesh, rel: [f32; 3]) {
        if !mesh.opaque_indices.is_empty() {
            let add_v = mesh.opaque_verts.len() / HERO_VERTEX_STRIDE;
            let base_v = (self.opaque_verts.len() / HERO_VERTEX_STRIDE) as u32;
            self.opaque_verts.reserve(mesh.opaque_verts.len());
            for i in 0..add_v {
                let b = i * HERO_VERTEX_STRIDE;
                self.opaque_verts.push(mesh.opaque_verts[b] + rel[0]);
                self.opaque_verts.push(mesh.opaque_verts[b + 1] + rel[1]);
                self.opaque_verts.push(mesh.opaque_verts[b + 2] + rel[2]);
                self.opaque_verts.extend_from_slice(&mesh.opaque_verts[b + 3..b + 11]);
                // Exact building-base center (`loc 4`) matching Tier-1 `iPosScaleXZ.xyz` bit-for-bit!
                self.opaque_verts.push(rel[0]);
                self.opaque_verts.push(rel[1]);
                self.opaque_verts.push(rel[2]);
                self.opaque_verts.extend_from_slice(&mesh.opaque_verts[b + 14..b + HERO_VERTEX_STRIDE]);
            }
            self.opaque_indices.reserve(mesh.opaque_indices.len());
            for &ix in &mesh.opaque_indices {
                self.opaque_indices.push(ix + base_v);
            }
            self.opaque_index_count = self.opaque_indices.len() as i32;
        }
        if !mesh.glass_indices.is_empty() {
            let add_v = mesh.glass_verts.len() / HERO_VERTEX_STRIDE;
            let base_v = (self.glass_verts.len() / HERO_VERTEX_STRIDE) as u32;
            self.glass_verts.reserve(mesh.glass_verts.len());
            for i in 0..add_v {
                let b = i * HERO_VERTEX_STRIDE;
                self.glass_verts.push(mesh.glass_verts[b] + rel[0]);
                self.glass_verts.push(mesh.glass_verts[b + 1] + rel[1]);
                self.glass_verts.push(mesh.glass_verts[b + 2] + rel[2]);
                self.glass_verts.extend_from_slice(&mesh.glass_verts[b + 3..b + 11]);
                self.glass_verts.push(rel[0]);
                self.glass_verts.push(rel[1]);
                self.glass_verts.push(rel[2]);
                self.glass_verts.extend_from_slice(&mesh.glass_verts[b + 14..b + HERO_VERTEX_STRIDE]);
            }
            self.glass_indices.reserve(mesh.glass_indices.len());
            for &ix in &mesh.glass_indices {
                self.glass_indices.push(ix + base_v);
            }
            self.glass_index_count = self.glass_indices.len() as i32;
        }
        self.hero_count += 1;
    }

    pub fn upload(&self, gl: &GL) {
        if self.opaque_index_count > 0 {
            upload_f32_buffer(gl, GL::ARRAY_BUFFER, &self.opaque_vbo, &self.opaque_verts, GL::DYNAMIC_DRAW);
            upload_u32_buffer(gl, GL::ELEMENT_ARRAY_BUFFER, &self.opaque_ibo, &self.opaque_indices, GL::DYNAMIC_DRAW);
        }
        if self.glass_index_count > 0 {
            upload_f32_buffer(gl, GL::ARRAY_BUFFER, &self.glass_vbo, &self.glass_verts, GL::DYNAMIC_DRAW);
            upload_u32_buffer(gl, GL::ELEMENT_ARRAY_BUFFER, &self.glass_ibo, &self.glass_indices, GL::DYNAMIC_DRAW);
        }
    }
}

struct CachedHero {
    mesh: HeroBuildingMesh,
    last_used: u64,
}

struct CachedCell {
    center: DVec3,
    data: TileScatter,
    last_used: u64,
}

pub struct GpuScatterSystem {
    pub conifers: BatchedInstMesh,
    pub broadleafs: BatchedInstMesh,
    pub impostors: BatchedInstMesh,
    /// Tier-0 High-Detail Enterable Hero Buildings (< 148m desktop / < 95m mobile, 1 opaque + 1 glass draw call!)
    pub hero_buildings: BatchedHeroMesh,
    /// 12 distinct procedural voxel architecture archetype batches (Near/Mid < 1.8 km, greedy-meshed!)
    pub buildings: Vec<BatchedInstMesh>,
    /// Ultra-light 10-triangle Far City Skyline LOD batch (1 single draw call for 1.5..9.5 km!)
    pub far_buildings: BatchedInstMesh,
    /// Single-draw-call batched 3D organic streets, inter-city expressways, river bridges & concrete piers!
    pub roads: BatchedRoadMesh,
    /// Single-draw-call batched 3D streetscape props (traffic lights, streetlamps, signs, guardrails, benches)!
    pub props: BatchedPropMesh,
    /// Single-draw-call batched long-range 3D Landmarks, Coastal Ports, Ships, Smokestacks, Stadiums & Towers!
    pub landmarks: BatchedPropMesh,
    /// 12 instanced living-city, wildlife, Boids & 3rd-person player voxel actor meshes!
    pub actors: Vec<BatchedActorMesh>,
    actor_scratch: [Vec<f32>; NUM_ACTOR_KINDS],
    /// Stateful autonomous citizen, goal-driven vehicle, parking lot, boarding & train-commuter simulator!
    citizen_sim: CitizenWorldSim,
    actors_origin: DVec3,
    has_actors_origin: bool,
    cache: HashMap<TileKey, CachedCell>,
    hero_cache: HashMap<(TileKey, u8, u32), CachedHero>,
    mobile: bool,
    frame: u64,
    last_pack_cam: DVec3,
    last_pack_fwd: DVec3,
    last_pack_origin: DVec3,
    last_cell_count: usize,
    has_packed: bool,
    hero_pending: bool,
}

impl GpuScatterSystem {
    pub fn new(gl: &GL, mobile: bool) -> Result<Self, String> {
        let (cv, ci) = build_conifer_unit_mesh();
        let (lv, li) = build_broadleaf_unit_mesh();
        let (iv, ii) = build_tree_impostor_mesh();
        let voxel_meshes = build_all_voxel_archetypes();
        let mut buildings = Vec::with_capacity(NUM_VOXEL_ARCHETYPES);
        for (bv, bi) in &voxel_meshes {
            buildings.push(BatchedInstMesh::new(gl, bv, bi, false, 384)?);
        }
        let (fbv, fbi) = build_far_building_unit_mesh();
        let far_buildings = BatchedInstMesh::new(gl, &fbv, &fbi, false, 4096)?;
        let hero_buildings = BatchedHeroMesh::new(gl)?;
        let roads = BatchedRoadMesh::new(gl)?;
        let props = BatchedPropMesh::new(gl)?;
        let landmarks = BatchedPropMesh::new(gl)?;
        let actor_meshes = build_all_actor_meshes();
        let mut actors = Vec::with_capacity(NUM_ACTOR_KINDS);
        for (av, ai) in &actor_meshes {
            actors.push(BatchedActorMesh::new(gl, av, ai, 384)?);
        }
        Ok(Self {
            conifers: BatchedInstMesh::new(gl, &cv, &ci, true, 2400)?,
            broadleafs: BatchedInstMesh::new(gl, &lv, &li, true, 2400)?,
            impostors: BatchedInstMesh::new(gl, &iv, &ii, true, 18000)?,
            hero_buildings,
            buildings,
            far_buildings,
            roads,
            props,
            landmarks,
            actors,
            actor_scratch: std::array::from_fn(|_| Vec::with_capacity(384 * ACTOR_INSTANCE_STRIDE)),
            citizen_sim: CitizenWorldSim::new(),
            actors_origin: DVec3::ZERO,
            has_actors_origin: false,
            cache: HashMap::with_capacity(320),
            hero_cache: HashMap::with_capacity(48),
            mobile,
            frame: 0,
            last_pack_cam: DVec3::ZERO,
            last_pack_fwd: DVec3::new(0.0, 0.0, -1.0),
            last_pack_origin: DVec3::ZERO,
            last_cell_count: 0,
            has_packed: false,
            hero_pending: false,
        })
    }

    /// Distance band `(fade_full_hero_m, fade_start_hero_m)` for silky complementary IGN crossfade
    /// between Tier-1 Voxel Buildings and Tier-0 Enterable Hero Buildings!
    pub fn hero_lod_dist(mobile: bool, quality: u8) -> (f32, f32) {
        match (mobile, quality) {
            (true, 0) => (78.0, 108.0),
            (true, _) => (90.0, 122.0),
            (false, 0) => (125.0, 162.0),
            (false, 1) => (145.0, 185.0),
            (false, _) => (158.0, 200.0),
        }
    }

    pub fn max_scatter_dist(mobile: bool, quality: u8) -> f64 {
        match (mobile, quality) {
            (true, 0) => 7_500.0,
            (true, 1) => 10_500.0,
            (true, _) => 13_500.0,
            (false, 0) => 11_000.0,
            (false, 1) => 15_500.0,
            (false, _) => 19_000.0,
        }
    }

    /// Distance at which detailed 3D branching trees crossfade into ultra-light 4-tri impostors.
    pub fn near_lod_dist(mobile: bool, quality: u8) -> (f32, f32) {
        match (mobile, quality) {
            (true, 0) => (420.0, 520.0),
            (true, _) => (520.0, 640.0),
            (false, 0) => (640.0, 760.0),
            (false, 1) => (780.0, 920.0),
            (false, _) => (940.0, 1100.0),
        }
    }

    /// Distance at which detailed 12-archetype voxel buildings crossfade into ultra-light 10-tri skyline boxes!
    pub fn near_bldg_lod_dist(mobile: bool, quality: u8) -> (f32, f32) {
        match (mobile, quality) {
            (true, 0) => (750.0, 950.0),
            (true, _) => (950.0, 1180.0),
            (false, 0) => (1200.0, 1450.0),
            (false, 1) => (1500.0, 1800.0),
            (false, _) => (1850.0, 2200.0),
        }
    }

    pub fn clear_frame(&mut self) {
        self.conifers.begin_frame();
        self.broadleafs.begin_frame();
        self.impostors.begin_frame();
        self.hero_buildings.begin_frame();
        for b in &mut self.buildings {
            b.begin_frame();
        }
        self.far_buildings.begin_frame();
        self.roads.begin_frame();
        self.props.begin_frame();
        self.landmarks.begin_frame();
        self.has_packed = false;
    }

    pub fn total_tree_count(&self) -> i32 {
        self.conifers.inst_count + self.broadleafs.inst_count + self.impostors.inst_count
    }

    pub fn near_building_count(&self) -> i32 {
        self.buildings.iter().map(|b| b.inst_count).sum()
    }

    pub fn total_building_count(&self) -> i32 {
        self.hero_buildings.hero_count + self.near_building_count() + self.far_buildings.inst_count
    }

    /// Ensure the canonical L13 scatter/road cell under `pos_abs` (plus any adjacent cell within 140m)
    /// is built in cache so Buggy viaduct/road collision works immediately even on frame 0 after teleport!
    pub fn ensure_local_collider_cells(&mut self, pos_abs: DVec3) {
        let dir = pos_abs.normalize();
        let ck = sphere_dir_to_tile_key(dir, SCATTER_LEVEL);
        let f = self.frame;
        let max_i = (1u32 << SCATTER_LEVEL) - 1;
        // Build center cell immediately if missing, plus up to 1 nearby neighbor crossing the border
        let mut keys = Vec::with_capacity(5);
        keys.push(ck);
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
                let (center, data) = build_tile_scatter(k, self.mobile);
                self.cache.insert(k, CachedCell { center, data, last_used: f });
            } else if let Some(cell) = self.cache.get_mut(&k) {
                cell.last_used = f;
            }
        }
    }

    /// Query exact 3D drivable Earth surface height (terrain + asphalt roads + arched viaduct bridges!)
    /// at `pos_abs`, using `ref_alt_m` (vehicle's current altitude above sea level) to cleanly distinguish
    /// driving ON TOP of a viaduct vs driving UNDERNEATH a viaduct!
    pub fn query_earth_surface(&self, pos_abs: DVec3, ref_alt_m: f64) -> SurfaceHit {
        let dir = pos_abs.normalize();
        let ground_raw = terrain_height(dir.x, dir.y, dir.z, 5.45);
        let ground_h = ground_raw.max(0.0);

        let mut best_deck: Option<(f64, bool, f64)> = None;
        let mut best_ceil: Option<f64> = None;

        // Check nearby cached L13 road/viaduct colliders (typically 1-4 cells within 1450m -> <2 us!)
        for cell in self.cache.values() {
            if cell.data.collider.is_empty() {
                continue;
            }
            if cell.center.dist(pos_abs) > 1450.0 {
                continue;
            }
            let (deck_opt, ceil_opt) = cell.data.collider.query_road_deck(pos_abs, ref_alt_m);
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

    /// Update live moving voxel traffic (cars, buses, cargo trucks, articulated 4-car trains, walking pedestrians)
    /// AND the 3rd-person Voxel Player Buggy / Voxel Player Airplane every frame (<0.25 ms CPU)!
    pub fn prepare_actors(&mut self, gl: &GL, sim: &FlightSim, earth_alt_km: f32) {
        for b in &mut self.actor_scratch {
            b.clear();
        }
        self.actors_origin = sim.origin;
        self.has_actors_origin = true;
        if !sim.on_moon && earth_alt_km < 2.4 {
            let craft_abs = if sim.mode == FlightMode::Buggy && sim.vehicle.pos_abs.len_sq() > 1.0 {
                sim.vehicle.pos_abs
            } else if sim.mode == FlightMode::Cruise && sim.aero.pos_abs.len_sq() > 1.0 {
                sim.aero.pos_abs
            } else {
                sim.cam_abs
            };
            let mut seen_routes: HashSet<u64> = HashSet::with_capacity(16);

            // Sort cached cells closest-to-camera FIRST so nearby cities, parking lots, wildlife & boats
            // ALWAYS take priority over distant cells!
            let mut sorted_cells: Vec<(f64, TileKey, &CachedCell)> = self
                .cache
                .iter()
                .filter_map(|(&k, c)| {
                    let d = c.center.dist(sim.cam_abs);
                    if d <= 2_400.0 {
                        Some((d, k, c))
                    } else {
                        None
                    }
                })
                .collect();
            sorted_cells.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

            // 1. Stateful Autonomous Citizens, Goal-Driven Cars (Board -> Drive -> Park -> Alight),
            //    Pedestrian Collision Avoidance & Synchronized Railway Station Commuters!
            let cell_refs: Vec<SimCellRef<'_>> = sorted_cells
                .iter()
                .map(|&(_, k, c)| SimCellRef {
                    key: k,
                    center: c.center,
                    collider: &c.data.collider,
                    rail_tracks: &c.data.rail_tracks,
                })
                .collect();
            self.citizen_sim.sync_cells(&cell_refs, sim.cam_abs, self.mobile);
            self.citizen_sim.step(sim.sim_time, craft_abs);
            self.citizen_sim.emit_visible_actors(
                sim.cam_abs,
                sim.origin,
                self.mobile,
                &mut self.actor_scratch,
            );

            for &(d_cell, _, cell) in &sorted_cells {
                // 2. Synchronized 3-Car Commuter & Freight Trains gliding Station-to-Station!
                if !cell.data.rail_tracks.is_empty() && d_cell <= 2_400.0 {
                    populate_cell_trains(
                        cell.center,
                        cell.data.collider.east,
                        cell.data.collider.north,
                        &cell.data.rail_tracks,
                        sim.cam_abs,
                        sim.origin,
                        sim.sim_time,
                        self.mobile,
                        &mut seen_routes,
                        &mut self.actor_scratch,
                    );
                }
                // 3. Forest/Meadow Deer herds, Open Plains Wild Horse herds & Offshore Ocean Sailboats!
                if d_cell <= 1_800.0 {
                    populate_cell_wildlife_and_boats(
                        cell.center,
                        cell.data.collider.east,
                        cell.data.collider.north,
                        &cell.data.collider,
                        sim.cam_abs,
                        craft_abs,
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
        // Third-Person Voxel Player Craft (Buggy <-> Airplane with smooth 3D mechanical morph!)
        if sim.third_person && (sim.mode == FlightMode::Buggy || sim.mode == FlightMode::Cruise) {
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
                        &mut self.actor_scratch[ActorKind::PlayerBuggy as usize],
                        buggy_pos.sub(sim.origin),
                        1.0,
                        fwd,
                        brake_glow,
                        up,
                        morph_pack,
                        [0.92, 0.18, 0.16], // vibrant rally crimson-red!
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
                        [0.14, 0.48, 0.96], // sleek cobalt-blue & white sport jet!
                    );
                }
            }
        }
        for i in 0..NUM_ACTOR_KINDS {
            self.actors[i].scratch.clear();
            self.actors[i].scratch.extend_from_slice(&self.actor_scratch[i]);
            self.actors[i].upload(gl);
        }
    }

    /// Collect the 16 closest active 3D streetlamp / intersection / neon sign light sources around `cam_abs`
    /// into a `std140` `CityLightUBO` buffer (`16 * vec4 posRad + 16 * vec4 colInt + vec4 meta = 132 floats`).
    /// Zero work when daytime (`night_strength <= 0.005`).
    pub fn collect_nearest_city_lights(
        &self,
        cam_abs: DVec3,
        origin: DVec3,
        night_strength: f32,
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
            if cell.center.dist(cam_abs) > 1250.0 {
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
        cands.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let max_cnt = if self.mobile { 10 } else { 16 };
        let count = cands.len().min(max_cnt);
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
                0 => (34.0f32, [1.00f32, 0.70, 0.32], 5.2f32), // warm sodium residential streetlamp
                1 => (44.0f32, [1.00f32, 0.85, 0.58], 6.8f32), // crisp warm-white arterial / boulevard LED lamp
                2 => (28.0f32, [0.96f32, 0.88, 0.70], 3.0f32), // intersection overhead ambient wash
                n => {
                    let nc = neon_cols[((n - 3).rem_euclid(6)) as usize];
                    (24.0f32, nc, 3.6f32) // colorful commercial neon sign wash
                }
            };
            // Smooth edge fadeout near `max_light_d` so distant lights never pop as camera moves!
            let d = d2.sqrt() as f32;
            let edge_fade = 1.0 - ((d - (max_light_d as f32) * 0.78) / ((max_light_d as f32) * 0.22)).clamp(0.0, 1.0);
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
        out_ubo[130] = 0.0;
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
        for cell in self.cache.values() {
            if cell.data.collider.is_empty() {
                continue;
            }
            if cell.center.dist(pos_abs) > 1450.0 {
                continue;
            }
            if let Some((p, n)) = cell.data.collider.resolve_obstacles(pos_abs, car_alt_m, car_radius, on_bridge) {
                total_push = total_push.add(p);
                total_nrm = total_nrm.add(n);
                hit = true;
            }
        }

        // Dynamic live traffic & moving multi-car train collisions (Sedan, Bus, Truck, TrainCar, FreightCar)!
        if self.has_actors_origin {
            let up = pos_abs.normalize();
            let car_rel = pos_abs.sub(self.actors_origin);
            let kind_half_dims: [(usize, f64, f64); 5] = [
                (ActorKind::Sedan as usize, 1.05, 2.25),
                (ActorKind::Bus as usize, 1.30, 4.70),
                (ActorKind::Truck as usize, 1.30, 4.15),
                (ActorKind::TrainCar as usize, 1.55, 5.45),
                (ActorKind::FreightCar as usize, 1.55, 5.45),
            ];
            for &(k_idx, hw, hd) in &kind_half_dims {
                let buf = &self.actor_scratch[k_idx];
                let n = buf.len() / ACTOR_INSTANCE_STRIDE;
                for i in 0..n {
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
    ) -> usize {
        self.frame += 1;
        let max_dist = Self::max_scatter_dist(self.mobile, quality);
        let (fade_in, fade_out) = Self::near_lod_dist(self.mobile, quality);
        // Generous 85m overlap margin (> 32m repack stride) ensures EVERY tree in [fade_in, fade_out]
        // is already packed in BOTH near 3D & far impostor buffers before entering the crossfade band!
        let near_max2 = ((fade_out as f64) + 85.0).powi(2);
        let far_min2 = ((fade_in as f64) - 85.0).max(0.0).powi(2);
        let far_max2 = (max_dist + 400.0).powi(2);

        let max_near_each = if self.mobile { 1400 } else if quality == 0 { 2000 } else { 3400 };
        let max_impostors = if self.mobile {
            if quality == 0 { 7000 } else { 9500 }
        } else if quality == 0 {
            12000
        } else if quality == 1 {
            18000
        } else {
            22000
        };
        let (b_in, b_out) = Self::near_bldg_lod_dist(self.mobile, quality);
        let b_near_max2 = ((b_out as f64) + 95.0).powi(2);
        let b_far_min2 = ((b_in as f64) - 95.0).max(0.0).powi(2);
        let max_near_bldgs = if self.mobile { 800 } else if quality == 0 { 1600 } else { 2600 };
        let max_far_bldgs = if self.mobile { 2600 } else if quality == 0 { 4800 } else { 7500 };

        let mut seen: HashSet<TileKey> = HashSet::with_capacity(128);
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
            let to_c = approx_pos.sub(cam_abs);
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
        let mut built_this_frame = 0usize;
        // Strictly cap to 1 scatter cell build per frame so frame pacing stays silky-smooth!
        let build_cap = if !allow_new_builds { 0 } else { 1 };
        let t_build0 = js_sys::Date::now();

        for &(ck, _) in &cells {
            if !self.cache.contains_key(&ck) {
                if built_this_frame >= build_cap || (built_this_frame > 0 && (js_sys::Date::now() - t_build0) > 1.5) {
                    continue;
                }
                let (center, data) = build_tile_scatter(ck, self.mobile);
                self.cache.insert(ck, CachedCell { center, data, last_used: f });
                built_this_frame += 1;
            }
            if let Some(cell) = self.cache.get_mut(&ck) {
                cell.last_used = f;
            }
        }

        let origin_changed = origin.dist(self.last_pack_origin) > 1e-3;
        let moved = cam_abs.dist(self.last_pack_cam) > 22.0;
        let turned = cam_fwd.dot(self.last_pack_fwd) < 0.945;
        let need_repack = !self.has_packed
            || built_this_frame > 0
            || self.hero_pending
            || origin_changed
            || moved
            || turned
            || cells.len() != self.last_cell_count
            || (self.total_tree_count() == 0 && self.total_building_count() == 0 && !cells.is_empty());

        if need_repack {
            self.hero_pending = false;
            self.conifers.begin_frame();
            self.broadleafs.begin_frame();
            self.impostors.begin_frame();
            self.hero_buildings.begin_frame();
            for b in &mut self.buildings {
                b.begin_frame();
            }
            self.far_buildings.begin_frame();
            self.roads.begin_frame();
            self.props.begin_frame();
            self.landmarks.begin_frame();
            let max_road_verts: usize = if self.mobile { 65_000 } else { 150_000 };
            let max_prop_verts: usize = if self.mobile { 18_000 } else { 52_000 };
            let max_lm_verts: usize = if self.mobile { 45_000 } else { 140_000 };
            let prop_cell_max_d: f64 = if self.mobile { 1150.0 } else { 1350.0 };
            let lm_cell_max_d: f64 = if self.mobile { 9_500.0 } else { 14_200.0 };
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
            let max_heroes = if self.mobile { 12usize } else if quality == 0 { 18usize } else { 28usize };
            // `(priority_score, d2, ck, arch, inst_idx, rel_pos3, bldg_abs, width, height, rot_y, seed, style_zone)`
            let mut hero_cands: Vec<(f64, f64, TileKey, u8, u32, [f32; 3], DVec3, f64, f64, f64, f32, f32)> = Vec::new();
            for &(ck, _) in &cells {
                if let Some(cell) = self.cache.get(&ck) {
                    if cell.data.building_count == 0 || cell.center.dist(cam_abs) > 1350.0 {
                        continue;
                    }
                    let rel = cell.center.sub(origin).to_f32();
                    for a in 0..NUM_VOXEL_ARCHETYPES {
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
            let mut promoted_heroes: HashSet<(TileKey, u8, u32)> = HashSet::with_capacity(hero_cands.len());
            // Progressive build budget (max 2 new hero meshes/frame -> 0 stutter even at 100 km/h in Buggy mode!)
            let mut new_heroes_built = 0usize;
            let max_new_heroes_per_frame = if !self.has_packed { 10 } else { 2 };
            for &(_, _, ck, a, i, rpos, bldg_abs, bw, bh, rot_y, seed, sz) in &hero_cands {
                let hkey = (ck, a, i);
                if !self.hero_cache.contains_key(&hkey) {
                    if new_heroes_built >= max_new_heroes_per_frame {
                        self.hero_pending = true;
                        continue; // Keep solid Tier-1 Voxel until next frame builds it!
                    }
                    let mesh = build_hero_building_mesh(bldg_abs, bw, bh, rot_y, seed, sz, a);
                    self.hero_cache.insert(hkey, CachedHero { mesh, last_used: f });
                    new_heroes_built += 1;
                }
                if let Some(entry) = self.hero_cache.get_mut(&hkey) {
                    entry.last_used = f;
                    promoted_heroes.insert(hkey);
                    self.hero_buildings.push_hero(&entry.mesh, rpos);
                }
            }
            if self.hero_cache.len() > 128 {
                let cutoff = f.saturating_sub(65);
                self.hero_cache.retain(|_, v| v.last_used >= cutoff);
            }

            // Exact per-tree 4-tier distance thinning (100% -> 50% -> 25% -> 12%, matches `tree_vs` 1:1!)
            // Never wastes budget on shader-culled trees or off-screen flanks -> reaches 15.5-19 km BELOW cap!
            let tier1_cut2 = (max_dist * 0.23 + 120.0).powi(2);
            let tier2_cut2 = (max_dist * 0.45 + 120.0).powi(2);
            let tier3_cut2 = (max_dist * 0.69 + 120.0).powi(2);

            for &(ck, _) in &cells {
                if let Some(cell) = self.cache.get(&ck) {
                    let cell_dist = cell.center.dist(cam_abs);
                    if cell_dist > max_dist + 1300.0 {
                        continue;
                    }
                    let rel = cell.center.sub(origin).to_f32();

                    if cell.data.tree_count > 0 {
                        let src = &cell.data.trees;
                        let count = cell.data.tree_count;
                        let cell_far_only = cell_dist > (fade_out as f64) + 1050.0;
                        let cell_tier3_only = cell_dist > (max_dist * 0.69 + 1200.0);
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
                            if !cell_far_only && d2 <= near_max2 {
                                if src[b + 7] > 0.5 {
                                    self.conifers.push_one(src, b, rel, max_near_each);
                                } else {
                                    self.broadleafs.push_one(src, b, rel, max_near_each);
                                }
                            }
                            if cell_far_only || d2 >= far_min2 {
                                if (self.impostors.inst_count as usize) < max_impostors {
                                    let keep = if d2 <= tier1_cut2 {
                                        true
                                    } else {
                                        let tier = (src[b + 6] * 17.31 + 0.13).fract();
                                        if tier >= 0.88 {
                                            true
                                        } else if tier >= 0.75 {
                                            d2 <= tier3_cut2
                                        } else if tier >= 0.50 {
                                            d2 <= tier2_cut2
                                        } else {
                                            false
                                        }
                                    };
                                    if keep {
                                        self.impostors.push_one(src, b, rel, max_impostors);
                                    }
                                }
                            }
                        }
                    }

                    if cell.data.building_count > 0 && cell_dist < 9500.0 {
                        // Fast far-only city bypass: dump entire far cell directly into 1-draw-call 10-tri skyline batch!
                        if cell_dist > (b_out as f64) + 1150.0 {
                            for a in 0..NUM_VOXEL_ARCHETYPES {
                                if !cell.data.voxel_buildings[a].is_empty() {
                                    self.far_buildings.push_tile(&cell.data.voxel_buildings[a], rel, max_far_bldgs);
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
                                    let is_promoted = !promoted_heroes.is_empty() && promoted_heroes.contains(&(ck, a as u8, i as u32));
                                    if is_promoted {
                                        // Below `h_in - 32m` it's 100% Hero -> skip Tier-1 completely; inside overlap band, crossfade!
                                        if d2 >= hero_skip_voxel_d2 && near_bldg_total < max_near_bldgs {
                                            self.buildings[a].push_one_hero_fading(src, b, rel, max_near_bldgs);
                                            near_bldg_total += 1;
                                        }
                                        continue;
                                    }
                                    if d2 <= b_near_max2 && near_bldg_total < max_near_bldgs {
                                        self.buildings[a].push_one(src, b, rel, max_near_bldgs);
                                        near_bldg_total += 1;
                                    }
                                    if d2 >= b_far_min2 {
                                        self.far_buildings.push_one(src, b, rel, max_far_bldgs);
                                    }
                                }
                            }
                        }
                    }

                    if !cell.data.road_indices.is_empty() && cell_dist < 9500.0 {
                        self.roads.push_cell(&cell.data.road_verts, &cell.data.road_indices, rel, max_road_verts);
                    }
                    if !cell.data.prop_indices.is_empty() && cell_dist < prop_cell_max_d {
                        self.props.push_cell(&cell.data.prop_verts, &cell.data.prop_indices, rel, max_prop_verts);
                    }
                    if !cell.data.landmark_indices.is_empty() && cell_dist < lm_cell_max_d {
                        self.landmarks.push_cell(&cell.data.landmark_verts, &cell.data.landmark_indices, rel, max_lm_verts);
                    }
                }
            }

            self.conifers.upload(gl);
            self.broadleafs.upload(gl);
            self.impostors.upload(gl);
            self.hero_buildings.upload(gl);
            for b in &self.buildings {
                b.upload(gl);
            }
            self.far_buildings.upload(gl);
            self.roads.upload(gl);
            self.props.upload(gl);
            self.landmarks.upload(gl);
            self.last_pack_cam = cam_abs;
            self.last_pack_fwd = cam_fwd;
            self.last_pack_origin = origin;
            self.last_cell_count = cells.len();
            self.has_packed = true;
        }

        let cache_cap = if self.mobile { 180 } else { 360 };
        if self.cache.len() > cache_cap {
            let cutoff = f.saturating_sub(90);
            self.cache.retain(|_, v| v.last_used >= cutoff);
        }

        built_this_frame
    }
}
