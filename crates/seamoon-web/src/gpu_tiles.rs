//! Zero-copy WASM -> WebGL2 Tile GPU Cache.
//! Each tile owns 1 single interleaved VBO + 1 VAO sharing 1 static u16 IBO!

use std::collections::HashMap;
use seamoon_core::math::DVec3;
use seamoon_core::tiles::{
    build_body_tile, build_sea_tile, build_shared_indices, BodyKind, TileKey,
    SEA_STRIDE_FLOATS, TERRAIN_STRIDE_FLOATS,
};
use web_sys::{WebGl2RenderingContext as GL, WebGlBuffer, WebGlVertexArrayObject};
use crate::gl_utils::{upload_f32_buffer, upload_u16_buffer};

pub struct GpuTile {
    pub vao: WebGlVertexArrayObject,
    pub vbo: WebGlBuffer,
    pub center: DVec3,
    pub drawable: bool,
}

pub struct GpuTileLayer {
    pub kind: BodyKind,
    pub res: usize,
    pub ibo: WebGlBuffer,
    pub index_count: i32,
    pub tiles: HashMap<TileKey, GpuTile>,
}

impl GpuTileLayer {
    pub fn new(gl: &GL, kind: BodyKind, res: usize) -> Result<Self, String> {
        let ibo = gl.create_buffer().ok_or("create_buffer IBO failed")?;
        let indices = build_shared_indices(res);
        upload_u16_buffer(gl, GL::ELEMENT_ARRAY_BUFFER, &ibo, &indices, GL::STATIC_DRAW);
        Ok(Self {
            kind,
            res,
            ibo,
            index_count: indices.len() as i32,
            tiles: HashMap::with_capacity(256),
        })
    }

    pub fn build_and_upload(&mut self, gl: &GL, key: TileKey) -> Result<(), String> {
        if self.tiles.contains_key(&key) {
            return Ok(());
        }
        let built = match self.kind {
            BodyKind::Sea => build_sea_tile(key, self.res),
            k => build_body_tile(key, self.res, k),
        };

        let vao = gl.create_vertex_array().ok_or("create_vertex_array tile failed")?;
        let vbo = gl.create_buffer().ok_or("create_buffer tile VBO failed")?;

        let drawable = match self.kind {
            BodyKind::Sea => built.has_sea && !built.vertices.is_empty(),
            _ => !built.vertices.is_empty(),
        };

        if drawable {
            gl.bind_vertex_array(Some(&vao));
            upload_f32_buffer(gl, GL::ARRAY_BUFFER, &vbo, &built.vertices, GL::STATIC_DRAW);
            gl.bind_buffer(GL::ELEMENT_ARRAY_BUFFER, Some(&self.ibo));

            match self.kind {
                BodyKind::Sea => {
                    let stride = (SEA_STRIDE_FLOATS * 4) as i32;
                    // loc 0: aPos (vec3)
                    gl.enable_vertex_attrib_array(0);
                    gl.vertex_attrib_pointer_with_i32(0, 3, GL::FLOAT, false, stride, 0);
                    // loc 1: aNormal (vec3)
                    gl.enable_vertex_attrib_array(1);
                    gl.vertex_attrib_pointer_with_i32(1, 3, GL::FLOAT, false, stride, 12);
                    // loc 2: aDepth (float)
                    gl.enable_vertex_attrib_array(2);
                    gl.vertex_attrib_pointer_with_i32(2, 1, GL::FLOAT, false, stride, 24);
                }
                _ => {
                    let stride = (TERRAIN_STRIDE_FLOATS * 4) as i32;
                    // loc 0: aPos (vec3)
                    gl.enable_vertex_attrib_array(0);
                    gl.vertex_attrib_pointer_with_i32(0, 3, GL::FLOAT, false, stride, 0);
                    // loc 1: aNormal (vec3)
                    gl.enable_vertex_attrib_array(1);
                    gl.vertex_attrib_pointer_with_i32(1, 3, GL::FLOAT, false, stride, 12);
                    // loc 2: aColor (vec3)
                    gl.enable_vertex_attrib_array(2);
                    gl.vertex_attrib_pointer_with_i32(2, 3, GL::FLOAT, false, stride, 24);
                    // loc 3: aBiome (vec4)
                    gl.enable_vertex_attrib_array(3);
                    gl.vertex_attrib_pointer_with_i32(3, 4, GL::FLOAT, false, stride, 36);
                    // loc 4: aFeature (vec4)
                    gl.enable_vertex_attrib_array(4);
                    gl.vertex_attrib_pointer_with_i32(4, 4, GL::FLOAT, false, stride, 52);
                    // loc 5: aMorphPos (vec4: dPos.xyz, dElev)
                    gl.enable_vertex_attrib_array(5);
                    gl.vertex_attrib_pointer_with_i32(5, 4, GL::FLOAT, false, stride, 68);
                    // loc 6: aMorphNorm (vec3)
                    gl.enable_vertex_attrib_array(6);
                    gl.vertex_attrib_pointer_with_i32(6, 3, GL::FLOAT, false, stride, 84);
                    // loc 7: aMorphCol (vec3)
                    gl.enable_vertex_attrib_array(7);
                    gl.vertex_attrib_pointer_with_i32(7, 3, GL::FLOAT, false, stride, 96);
                }
            }
            gl.bind_vertex_array(None);
        }

        self.tiles.insert(
            key,
            GpuTile {
                vao,
                vbo,
                center: built.center,
                drawable,
            },
        );
        Ok(())
    }

    pub fn evict(&mut self, gl: &GL, keys: &[TileKey]) {
        for k in keys {
            if let Some(t) = self.tiles.remove(k) {
                gl.delete_buffer(Some(&t.vbo));
                gl.delete_vertex_array(Some(&t.vao));
            }
        }
    }

    #[allow(dead_code)]
    pub fn clear(&mut self, gl: &GL) {
        for (_, t) in self.tiles.drain() {
            gl.delete_buffer(Some(&t.vbo));
            gl.delete_vertex_array(Some(&t.vao));
        }
    }
}
