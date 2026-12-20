//! Batched GPU Instanced Renderer for Forest Trees & 3D Procedural Cities.
//! Anchored to canonical `SCATTER_LEVEL = 13` cells so trees & buildings NEVER pop, jump,
//! or vanish when terrain LOD refines across levels 12..16!

use std::collections::{HashMap, HashSet};
use seamoon_core::math::DVec3;
use seamoon_core::scatter::{
    build_building_unit_mesh, build_tile_scatter, build_tree_unit_mesh, TileScatter,
    INSTANCE_STRIDE_FLOATS, SCATTER_LEVEL,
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

        let v_stride = 7 * 4;
        gl.enable_vertex_attrib_array(0);
        gl.vertex_attrib_pointer_with_i32(0, 3, GL::FLOAT, false, v_stride, 0);
        gl.enable_vertex_attrib_array(1);
        gl.vertex_attrib_pointer_with_i32(1, 3, GL::FLOAT, false, v_stride, 12);
        gl.enable_vertex_attrib_array(2);
        gl.vertex_attrib_pointer_with_i32(2, 1, GL::FLOAT, false, v_stride, 24);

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
            scratch: Vec::with_capacity(6144 * INSTANCE_STRIDE_FLOATS),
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

struct CachedCell {
    center: DVec3,
    data: TileScatter,
    last_used: u64,
}

pub struct GpuScatterSystem {
    pub trees: BatchedInstMesh,
    pub buildings: BatchedInstMesh,
    cache: HashMap<TileKey, CachedCell>,
    mobile: bool,
    frame: u64,
    last_pack_cam: DVec3,
    last_pack_origin: DVec3,
    last_cell_count: usize,
    has_packed: bool,
}

impl GpuScatterSystem {
    pub fn new(gl: &GL, mobile: bool) -> Result<Self, String> {
        let (tv, ti) = build_tree_unit_mesh();
        let (bv, bi) = build_building_unit_mesh();
        Ok(Self {
            trees: BatchedInstMesh::new(gl, &tv, &ti)?,
            buildings: BatchedInstMesh::new(gl, &bv, &bi)?,
            cache: HashMap::with_capacity(192),
            mobile,
            frame: 0,
            last_pack_cam: DVec3::ZERO,
            last_pack_origin: DVec3::ZERO,
            last_cell_count: 0,
            has_packed: false,
        })
    }

    pub fn max_scatter_dist(mobile: bool, quality: u8) -> f64 {
        match (mobile, quality) {
            (true, 0) => 5_200.0,
            (true, 1) => 7_500.0,
            (true, _) => 10_500.0,
            (false, 0) => 7_000.0,
            (false, 1) => 10_500.0,
            (false, _) => 14_000.0,
        }
    }

    /// Map visible Earth tiles (any level 12..16!) to deduplicated canonical `SCATTER_LEVEL = 13` cells,
    /// build lazily within frame budget (`build_cap`), and pack into 2 flat GPU instance buffers!
    pub fn prepare_frame(
        &mut self,
        gl: &GL,
        draw_list: &[(TileKey, f64)],
        cam_abs: DVec3,
        origin: DVec3,
        quality: u8,
        allow_new_builds: bool,
    ) -> usize {
        self.frame += 1;
        let max_dist = Self::max_scatter_dist(self.mobile, quality);
        let max_trees = if self.mobile { 3200 } else { 6400 };
        let max_bldgs = if self.mobile { 2400 } else { 5200 };

        // Deduplicate canonical SCATTER_LEVEL (13) cells covering all visible nearby terrain tiles!
        let mut seen: HashSet<TileKey> = HashSet::with_capacity(64);
        let mut cells: Vec<(TileKey, f64)> = Vec::with_capacity(64);

        for &(key, dist_surf) in draw_list {
            if dist_surf > max_dist + 1400.0 || key.level < SCATTER_LEVEL - 1 {
                continue;
            }
            if key.level >= SCATTER_LEVEL {
                let shift = key.level - SCATTER_LEVEL;
                let ck = TileKey {
                    face: key.face,
                    level: SCATTER_LEVEL,
                    ix: key.ix >> shift,
                    iy: key.iy >> shift,
                };
                if seen.insert(ck) {
                    cells.push((ck, dist_surf));
                }
            } else {
                // key.level == SCATTER_LEVEL - 1 (level 12): expand to its 4 canonical L13 children
                for dy in 0..2u32 {
                    for dx in 0..2u32 {
                        let ck = TileKey {
                            face: key.face,
                            level: SCATTER_LEVEL,
                            ix: key.ix * 2 + dx,
                            iy: key.iy * 2 + dy,
                        };
                        if seen.insert(ck) {
                            cells.push((ck, dist_surf));
                        }
                    }
                }
            }
        }

        // Nearest canonical cells first
        cells.sort_unstable_by(|a, b| a.1.total_cmp(&b.1));

        let f = self.frame;
        let mut built_this_frame = 0usize;
        // Build at most 1 L13 cell/frame -> ZERO multi-cell 25ms freeze spikes when distant forests appear!
        let build_cap = if !allow_new_builds { 0 } else { 1 };

        for &(ck, _) in &cells {
            if !self.cache.contains_key(&ck) {
                if built_this_frame >= build_cap {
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

        // Only repack & re-upload GPU instance VBOs when new cells arrived, origin rebased, or camera moved > 35m!
        let origin_changed = origin.dist(self.last_pack_origin) > 1e-3;
        let moved = cam_abs.dist(self.last_pack_cam) > 35.0;
        let need_repack = !self.has_packed
            || built_this_frame > 0
            || origin_changed
            || moved
            || cells.len() != self.last_cell_count
            || (self.trees.inst_count == 0 && self.buildings.inst_count == 0 && !cells.is_empty());

        if need_repack {
            self.trees.begin_frame();
            self.buildings.begin_frame();
            for &(ck, _) in &cells {
                if let Some(cell) = self.cache.get(&ck) {
                    if cell.center.dist(cam_abs) > max_dist + 1300.0 {
                        continue;
                    }
                    let rel = cell.center.sub(origin).to_f32();
                    if cell.data.tree_count > 0 {
                        self.trees.push_tile(&cell.data.trees, rel, max_trees);
                    }
                    if cell.data.building_count > 0 {
                        self.buildings.push_tile(&cell.data.buildings, rel, max_bldgs);
                    }
                }
            }
            self.trees.upload(gl);
            self.buildings.upload(gl);
            self.last_pack_cam = cam_abs;
            self.last_pack_origin = origin;
            self.last_cell_count = cells.len();
            self.has_packed = true;
        }

        // Gentle LRU eviction only when cache exceeds 240 canonical L13 cells (~350 km^2!)
        if self.cache.len() > 240 {
            let cutoff = f.saturating_sub(60);
            self.cache.retain(|_, v| v.last_used >= cutoff);
        }

        built_this_frame
    }
}
