//! Batched GPU Instanced Renderer for Forest Trees & 3D Procedural Cities.
//! Packs ALL visible nearby instances into 2 flat buffers -> literally 2 draw calls total!

use std::collections::HashMap;
use seamoon_core::math::DVec3;
use seamoon_core::scatter::{
    build_building_unit_mesh, build_tile_scatter, build_tree_unit_mesh, TileScatter,
    INSTANCE_STRIDE_FLOATS,
};
use seamoon_core::tiles::TileKey;
use web_sys::{WebGl2RenderingContext as GL, WebGlBuffer, WebGlVertexArrayObject};
use crate::gl_utils::{upload_f32_buffer, upload_u16_buffer};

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
    fn new(gl: &GL, verts: &[f32], indices: &[u16]) -> Result<Self, String> {
        let vao = gl.create_vertex_array().ok_or("inst vao failed")?;
        let vbo = gl.create_buffer().ok_or("inst vbo failed")?;
        let ibo = gl.create_buffer().ok_or("inst ibo failed")?;
        let inst_vbo = gl.create_buffer().ok_or("inst instance vbo failed")?;

        gl.bind_vertex_array(Some(&vao));
        upload_f32_buffer(gl, GL::ARRAY_BUFFER, &vbo, verts, GL::STATIC_DRAW);
        upload_u16_buffer(gl, GL::ELEMENT_ARRAY_BUFFER, &ibo, indices, GL::STATIC_DRAW);

        // Per-vertex attributes (stride 7 floats = 28 bytes):
        // loc 0: aPos (vec3), loc 1: aNormal (vec3), loc 2: aPart (float)
        let v_stride = 7 * 4;
        gl.enable_vertex_attrib_array(0);
        gl.vertex_attrib_pointer_with_i32(0, 3, GL::FLOAT, false, v_stride, 0);
        gl.enable_vertex_attrib_array(1);
        gl.vertex_attrib_pointer_with_i32(1, 3, GL::FLOAT, false, v_stride, 12);
        gl.enable_vertex_attrib_array(2);
        gl.vertex_attrib_pointer_with_i32(2, 1, GL::FLOAT, false, v_stride, 24);

        // Per-instance attributes (stride 8 floats = 32 bytes):
        // loc 3: iPosScaleXZ (vec4: relX, relY, relZ, scaleXZ)
        // loc 4: iScaleYRotSeedKind (vec4: scaleY, rotY, seed, kind)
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
            scratch: Vec::with_capacity(4096 * INSTANCE_STRIDE_FLOATS),
        })
    }

    pub fn begin_frame(&mut self) {
        self.scratch.clear();
        self.inst_count = 0;
    }

    pub fn push_tile(&mut self, src: &[f32], tile_rel: [f32; 3], max_instances: usize) {
        let count = src.len() / INSTANCE_STRIDE_FLOATS;
        for i in 0..count {
            if (self.inst_count as usize) >= max_instances {
                break;
            }
            let b = i * INSTANCE_STRIDE_FLOATS;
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
    }

    pub fn upload(&self, gl: &GL) {
        if self.inst_count > 0 {
            upload_f32_buffer(gl, GL::ARRAY_BUFFER, &self.inst_vbo, &self.scratch, GL::DYNAMIC_DRAW);
        }
    }
}

pub struct GpuScatterSystem {
    pub trees: BatchedInstMesh,
    pub buildings: BatchedInstMesh,
    cache: HashMap<TileKey, TileScatter>,
    mobile: bool,
}

impl GpuScatterSystem {
    pub fn new(gl: &GL, mobile: bool) -> Result<Self, String> {
        let (tv, ti) = build_tree_unit_mesh();
        let (bv, bi) = build_building_unit_mesh();
        Ok(Self {
            trees: BatchedInstMesh::new(gl, &tv, &ti)?,
            buildings: BatchedInstMesh::new(gl, &bv, &bi)?,
            cache: HashMap::with_capacity(128),
            mobile,
        })
    }

    pub fn evict(&mut self, keys: &[TileKey]) {
        for k in keys {
            self.cache.remove(k);
        }
    }

    /// Build scatter lazily for up to 3 newly visible close tiles per frame & pack all visible instances!
    pub fn prepare_frame(
        &mut self,
        gl: &GL,
        draw_list: &[(TileKey, f64)],
        tile_centers: &HashMap<TileKey, DVec3>,
        origin: DVec3,
        quality: u8,
    ) {
        self.trees.begin_frame();
        self.buildings.begin_frame();

        let max_dist = match (self.mobile, quality) {
            (true, 0) => 5_500.0,
            (true, 1) => 8_500.0,
            (true, _) => 12_000.0,
            (false, 0) => 9_000.0,
            (false, 1) => 14_000.0,
            (false, _) => 20_000.0,
        };
        let max_trees = if self.mobile { 1200 } else { 3500 };
        let max_bldgs = if self.mobile { 900 } else { 2800 };

        let mut built_this_frame = 0usize;

        for &(key, dist_surf) in draw_list {
            if key.level < 11 || dist_surf > max_dist {
                continue;
            }
            let Some(&center) = tile_centers.get(&key) else {
                continue;
            };
            if !self.cache.contains_key(&key) {
                if built_this_frame >= 4 {
                    continue;
                }
                let sc = build_tile_scatter(key, center, self.mobile);
                self.cache.insert(key, sc);
                built_this_frame += 1;
            }
            if let Some(sc) = self.cache.get(&key) {
                let rel = center.sub(origin).to_f32();
                if sc.tree_count > 0 {
                    self.trees.push_tile(&sc.trees, rel, max_trees);
                }
                if sc.building_count > 0 {
                    self.buildings.push_tile(&sc.buildings, rel, max_bldgs);
                }
            }
        }

        self.trees.upload(gl);
        self.buildings.upload(gl);
    }
}
