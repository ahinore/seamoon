//! Batched GPU Instanced Renderer for Multi-Species 2-Tier LOD Forests & 3D Procedural Cities.
//! - Near/Mid (< 880m desktop / < 580m mobile): Detailed branching Conifers (1 drawcall) + Broadleafs (1 drawcall)
//! - Far (740m .. 10.5 km): Ultra-light 4-triangle Crossed Impostors (1 drawcall, up to 14,000 forest trees!)
//! - Anchored to canonical `SCATTER_LEVEL = 13` cells with 1-cell/frame build budget & dirty-checked VBO uploads!

use std::collections::{HashMap, HashSet};
use seamoon_core::math::DVec3;
use seamoon_core::scatter::{
    build_broadleaf_unit_mesh, build_building_unit_mesh, build_conifer_unit_mesh,
    build_tile_scatter, build_tree_impostor_mesh, TileScatter, INSTANCE_STRIDE_FLOATS,
    SCATTER_LEVEL, TREE_VERTEX_STRIDE,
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
    /// `is_tree = true`: 9-float stride (`pos3 + norm3 + uvPart3` at `loc 0, 1, 2`)
    /// `is_tree = false`: 7-float stride (`pos3 + norm3 + part1` at `loc 0, 1, 2`)
    fn new(gl: &GL, verts: &[f32], indices: &[u16], is_tree: bool, init_cap: usize) -> Result<Self, String> {
        let vao = gl.create_vertex_array().ok_or("inst vao failed")?;
        let vbo = gl.create_buffer().ok_or("inst vbo failed")?;
        let ibo = gl.create_buffer().ok_or("inst ibo failed")?;
        let inst_vbo = gl.create_buffer().ok_or("inst instance vbo failed")?;

        gl.bind_vertex_array(Some(&vao));
        upload_f32_buffer(gl, GL::ARRAY_BUFFER, &vbo, verts, GL::STATIC_DRAW);
        upload_u16_buffer(gl, GL::ELEMENT_ARRAY_BUFFER, &ibo, indices, GL::STATIC_DRAW);

        let v_stride = ((if is_tree { TREE_VERTEX_STRIDE } else { 7 }) * 4) as i32;
        gl.enable_vertex_attrib_array(0);
        gl.vertex_attrib_pointer_with_i32(0, 3, GL::FLOAT, false, v_stride, 0);
        gl.enable_vertex_attrib_array(1);
        gl.vertex_attrib_pointer_with_i32(1, 3, GL::FLOAT, false, v_stride, 12);
        gl.enable_vertex_attrib_array(2);
        gl.vertex_attrib_pointer_with_i32(2, if is_tree { 3 } else { 1 }, GL::FLOAT, false, v_stride, 24);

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

struct CachedCell {
    center: DVec3,
    data: TileScatter,
    last_used: u64,
}

pub struct GpuScatterSystem {
    pub conifers: BatchedInstMesh,
    pub broadleafs: BatchedInstMesh,
    pub impostors: BatchedInstMesh,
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
        let (cv, ci) = build_conifer_unit_mesh();
        let (lv, li) = build_broadleaf_unit_mesh();
        let (iv, ii) = build_tree_impostor_mesh();
        let (bv, bi) = build_building_unit_mesh();
        Ok(Self {
            conifers: BatchedInstMesh::new(gl, &cv, &ci, true, 2400)?,
            broadleafs: BatchedInstMesh::new(gl, &lv, &li, true, 2400)?,
            impostors: BatchedInstMesh::new(gl, &iv, &ii, true, 12000)?,
            buildings: BatchedInstMesh::new(gl, &bv, &bi, false, 4096)?,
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
            (true, _) => 10_000.0,
            (false, 0) => 7_000.0,
            (false, 1) => 10_500.0,
            (false, _) => 14_000.0,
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

    pub fn clear_frame(&mut self) {
        self.conifers.begin_frame();
        self.broadleafs.begin_frame();
        self.impostors.begin_frame();
        self.buildings.begin_frame();
        self.has_packed = false;
    }

    pub fn total_tree_count(&self) -> i32 {
        self.conifers.inst_count + self.broadleafs.inst_count + self.impostors.inst_count
    }

    /// Map visible Earth tiles (levels 12..16) to canonical `SCATTER_LEVEL = 13` cells,
    /// build lazily at <= 1 cell/frame (ZERO stutter!), and partition trees cleanly into
    /// Near Detailed (Conifer + Broadleaf) and Far Ultra-Light Impostors!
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
        let (fade_in, fade_out) = Self::near_lod_dist(self.mobile, quality);
        // Generous 85m overlap margin (> 32m repack stride) ensures EVERY tree in [fade_in, fade_out]
        // is already packed in BOTH near 3D & far impostor buffers before entering the crossfade band!
        let near_max2 = ((fade_out as f64) + 85.0).powi(2);
        let far_min2 = ((fade_in as f64) - 85.0).max(0.0).powi(2);
        let far_max2 = (max_dist + 400.0).powi(2);

        let max_near_each = if self.mobile { 1400 } else if quality == 0 { 2000 } else { 3400 };
        let max_impostors = if self.mobile { 6500 } else if quality == 0 { 9000 } else { 14500 };
        let max_bldgs = if self.mobile { 2400 } else { 5200 };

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

        cells.sort_unstable_by(|a, b| a.1.total_cmp(&b.1));

        let f = self.frame;
        let mut built_this_frame = 0usize;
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

        let origin_changed = origin.dist(self.last_pack_origin) > 1e-3;
        let moved = cam_abs.dist(self.last_pack_cam) > 32.0;
        let need_repack = !self.has_packed
            || built_this_frame > 0
            || origin_changed
            || moved
            || cells.len() != self.last_cell_count
            || (self.total_tree_count() == 0 && self.buildings.inst_count == 0 && !cells.is_empty());

        if need_repack {
            self.conifers.begin_frame();
            self.broadleafs.begin_frame();
            self.impostors.begin_frame();
            self.buildings.begin_frame();

            let cam_rel = cam_abs.sub(origin);
            let cx = cam_rel.x as f32;
            let cy = cam_rel.y as f32;
            let cz = cam_rel.z as f32;

            for &(ck, _) in &cells {
                if let Some(cell) = self.cache.get(&ck) {
                    let cell_dist = cell.center.dist(cam_abs);
                    if cell_dist > max_dist + 1300.0 {
                        continue;
                    }
                    let rel = cell.center.sub(origin).to_f32();

                    if cell.data.tree_count > 0 {
                        let src = &cell.data.trees;
                        // Fast cell-level classification when entire cell is far (> fade_out + 1000m)!
                        if cell_dist > (fade_out as f64) + 1050.0 {
                            self.impostors.push_tile(src, rel, max_impostors);
                        } else {
                            let count = cell.data.tree_count;
                            for i in 0..count {
                                let b = i * INSTANCE_STRIDE_FLOATS;
                                let tx = src[b] + rel[0] - cx;
                                let ty = src[b + 1] + rel[1] - cy;
                                let tz = src[b + 2] + rel[2] - cz;
                                let d2 = (tx as f64) * (tx as f64) + (ty as f64) * (ty as f64) + (tz as f64) * (tz as f64);
                                if d2 > far_max2 {
                                    continue;
                                }
                                if d2 <= near_max2 {
                                    if src[b + 7] > 0.5 {
                                        self.conifers.push_one(src, b, rel, max_near_each);
                                    } else {
                                        self.broadleafs.push_one(src, b, rel, max_near_each);
                                    }
                                }
                                if d2 >= far_min2 {
                                    self.impostors.push_one(src, b, rel, max_impostors);
                                }
                            }
                        }
                    }

                    if cell.data.building_count > 0 {
                        self.buildings.push_tile(&cell.data.buildings, rel, max_bldgs);
                    }
                }
            }

            self.conifers.upload(gl);
            self.broadleafs.upload(gl);
            self.impostors.upload(gl);
            self.buildings.upload(gl);
            self.last_pack_cam = cam_abs;
            self.last_pack_origin = origin;
            self.last_cell_count = cells.len();
            self.has_packed = true;
        }

        if self.cache.len() > 240 {
            let cutoff = f.saturating_sub(60);
            self.cache.retain(|_, v| v.last_used >= cutoff);
        }

        built_this_frame
    }
}
