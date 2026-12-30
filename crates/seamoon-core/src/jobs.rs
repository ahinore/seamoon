//! World-building jobs that can run on a Web Worker: terrain tiles and L13 scatter cells.
//!
//! Results cross the thread boundary as raw bytes. Both sides are the *same* WASM binary, so plain-old-data
//! arrays are copied verbatim with their in-memory layout; this is not a storage format.

use crate::math::DVec3;
use crate::rail_net::RailTrackPath;
use crate::road_net::CellRoadCollider;
use crate::scatter::{build_tile_scatter, TileScatter};
use crate::settlement::settlement;
use crate::street_props::PROP_VERTEX_STRIDE;
use crate::town_sheet::TownSheet;
use crate::road_bed::{RoadBed, FINE_M};
use crate::tiles::{build_body_tile, build_sea_tile, BodyKind, BuiltTileData, TileKey};

/// Index range of one ~200 m block of a mesh with its cell-relative bounding sphere.
#[derive(Clone, Copy, Debug)]
pub struct MeshChunk {
    pub first: i32,
    pub count: i32,
    pub center: [f32; 3],
    pub radius: f32,
}

/// GPU-ready mesh: 24-byte vertices (f32x3 position, snorm8x4 normal, 8 bytes of attributes).
#[derive(Default)]
pub struct PackedMesh {
    pub verts: Vec<f32>,
    pub indices: Vec<u32>,
    pub chunks: Vec<MeshChunk>,
}

/// Everything the renderer and physics need for one scatter cell.
pub struct CellBuild {
    pub center: DVec3,
    /// Its mesh vectors are empty: they live in `meshes`.
    pub data: TileScatter,
    /// Roads, props, landmarks, neon.
    pub meshes: [PackedMesh; 4],
    pub is_city: bool,
}

/// IEEE half-float bits (flushes denormals, clamps overflow).
fn half(x: f32) -> u32 {
    let b = x.to_bits();
    let sign = (b >> 16) & 0x8000;
    let e = ((b >> 23) & 0xff) as i32 - 112;
    match e {
        i32::MIN..=0 => sign,
        1..=30 => sign | ((e as u32) << 10) | ((b >> 13) & 0x3ff),
        _ => sign | 0x7bff,
    }
}

/// Reorder triangles so that each ~200 m block is one contiguous index range with a bounding sphere.
fn chunk_triangles(verts: &[f32], stride: usize, indices: &mut Vec<u32>) -> Vec<MeshChunk> {
    const BLOCK: f32 = 200.0;
    let pos = |i: u32| &verts[i as usize * stride..i as usize * stride + 3];
    let mut tris: Vec<([i16; 3], [u32; 3])> = indices
        .chunks_exact(3)
        .map(|t| {
            let p = pos(t[0]);
            ([0, 1, 2].map(|k| (p[k] / BLOCK).floor() as i16), [t[0], t[1], t[2]])
        })
        .collect();
    // Stable, so neighbouring triangles keep their vertex-cache locality
    tris.sort_by_key(|t| t.0);
    indices.clear();
    let mut out = Vec::new();
    for group in tris.chunk_by(|a, b| a.0 == b.0) {
        let first = indices.len() as i32;
        let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
        for i in group.iter().flat_map(|t| t.1) {
            indices.push(i);
            for (k, &v) in pos(i).iter().enumerate() {
                lo[k] = lo[k].min(v);
                hi[k] = hi[k].max(v);
            }
        }
        let center = [0, 1, 2].map(|k| (lo[k] + hi[k]) * 0.5);
        let radius = (0..3).map(|k| (hi[k] - center[k]).powi(2)).sum::<f32>().sqrt();
        out.push(MeshChunk { first, count: indices.len() as i32 - first, center, radius });
    }
    out
}

/// Compress float vertices. `stride` 10 packs attributes as four halves; the 9-float road layout keeps its
/// kilometre-long v coordinate in full precision.
pub fn pack_mesh(verts: Vec<f32>, mut indices: Vec<u32>, stride: usize) -> PackedMesh {
    let chunks = chunk_triangles(&verts, stride, &mut indices);
    let mut packed: Vec<f32> = Vec::with_capacity(verts.len() / stride * 6);
    for v in verts.chunks_exact(stride) {
        let n = |x: f32| ((x.clamp(-1.0, 1.0) * 127.0).round() as i8) as u8;
        let h2 = |a: f32, b: f32| f32::from_bits(half(a) | (half(b) << 16));
        packed.extend_from_slice(&[v[0], v[1], v[2], f32::from_bits(u32::from_le_bytes([n(v[3]), n(v[4]), n(v[5]), 0]))]);
        if stride == PROP_VERTEX_STRIDE {
            packed.extend_from_slice(&[h2(v[6], v[7]), h2(v[8], v[9])]);
        } else {
            packed.extend_from_slice(&[h2(v[6], v[8]), v[7]]);
        }
    }
    PackedMesh { verts: packed, indices, chunks }
}

pub fn build_tile(kind: BodyKind, key: TileKey, res: usize) -> BuiltTileData {
    match kind {
        BodyKind::Sea => build_sea_tile(key, res),
        k => build_body_tile(key, res, k),
    }
}

pub fn build_cell(key: TileKey, mobile: bool) -> CellBuild {
    let (center, mut data) = build_tile_scatter(key, mobile);
    let is_city = !data.neon_lots.lots.is_empty();
    let (nv, ni) = data.build_neon(center, mobile);
    let take = std::mem::take::<Vec<f32>>;
    let take_i = std::mem::take::<Vec<u32>>;
    let meshes = [
        pack_mesh(take(&mut data.road_verts), take_i(&mut data.road_indices), crate::road_net::ROAD_VERTEX_STRIDE),
        pack_mesh(take(&mut data.prop_verts), take_i(&mut data.prop_indices), PROP_VERTEX_STRIDE),
        pack_mesh(take(&mut data.landmark_verts), take_i(&mut data.landmark_indices), PROP_VERTEX_STRIDE),
        pack_mesh(nv, ni, PROP_VERTEX_STRIDE),
    ];
    CellBuild { center, data, meshes, is_city }
}

#[derive(Default)]
struct Writer(Vec<u8>);

impl Writer {
    fn slice<T: Copy>(&mut self, v: &[T]) {
        let bytes = std::mem::size_of_val(v);
        self.0.extend_from_slice(&(v.len() as u32).to_le_bytes());
        let at = self.0.len();
        self.0.reserve(bytes);
        // SAFETY: `bytes` were just reserved past `at`, and `v` is valid for that many bytes. Copying through
        // raw pointers (rather than a `&[u8]` view) leaves padding bytes alone.
        unsafe {
            std::ptr::copy_nonoverlapping(v.as_ptr().cast::<u8>(), self.0.as_mut_ptr().add(at), bytes);
            self.0.set_len(at + bytes);
        }
    }
    fn one<T: Copy>(&mut self, v: T) {
        self.slice(&[v]);
    }
}

struct Reader<'a>(&'a [u8]);

impl Reader<'_> {
    /// # Safety
    /// The next field must have been written by `Writer::slice::<T>` in this same binary.
    unsafe fn vec<T: Copy>(&mut self) -> Vec<T> {
        let (n, rest) = self.0.split_at(4);
        let n = u32::from_le_bytes(n.try_into().unwrap()) as usize;
        let (data, rest) = rest.split_at(n * std::mem::size_of::<T>());
        self.0 = rest;
        let mut out = Vec::<T>::with_capacity(n);
        std::ptr::copy_nonoverlapping(data.as_ptr(), out.as_mut_ptr().cast::<u8>(), data.len());
        out.set_len(n);
        out
    }
    /// # Safety
    /// As for [`Reader::vec`], with `Writer::one::<T>`.
    unsafe fn one<T: Copy>(&mut self) -> T {
        self.vec::<T>()[0]
    }
}

pub fn encode_tile(t: &BuiltTileData) -> Vec<u8> {
    let mut w = Writer::default();
    w.one((t.center, t.bound_radius, t.has_sea));
    w.slice(&t.vertices);
    w.0
}

/// # Safety
/// `bytes` must come from [`encode_tile`] in this same binary.
pub unsafe fn decode_tile(bytes: &[u8]) -> BuiltTileData {
    let mut r = Reader(bytes);
    let (center, bound_radius, has_sea) = r.one();
    BuiltTileData { center, bound_radius, has_sea, vertices: r.vec() }
}

pub fn encode_hero(m: &crate::hero_building::HeroBuildingMesh) -> Vec<u8> {
    let mut w = Writer::default();
    w.one((m.leaves, m.furniture, m.door, m.slide));
    w.slice(&m.opaque_verts);
    w.slice(&m.opaque_indices);
    w.slice(&m.glass_verts);
    w.slice(&m.glass_indices);
    w.0
}

/// # Safety
/// `bytes` must come from [`encode_hero`] in this same binary.
pub unsafe fn decode_hero(bytes: &[u8]) -> crate::hero_building::HeroBuildingMesh {
    let mut r = Reader(bytes);
    let (leaves, furniture, door, slide) = r.one();
    crate::hero_building::HeroBuildingMesh { leaves, furniture, door, slide, opaque_verts: r.vec(), opaque_indices: r.vec(), glass_verts: r.vec(), glass_indices: r.vec() }
}

pub fn encode_ruin(r: Option<crate::ruins::Ruin>) -> Vec<u8> {
    let mut w = Writer::default();
    w.one(r);
    w.0
}

/// # Safety
/// `bytes` must come from [`encode_ruin`] in this same binary.
pub unsafe fn decode_ruin(bytes: &[u8]) -> Option<crate::ruins::Ruin> {
    Reader(bytes).one()
}

pub fn encode_survey(s: &[crate::settlement::Survey]) -> Vec<u8> {
    let mut w = Writer::default();
    w.slice(s);
    w.0
}

/// # Safety
/// `bytes` must come from [`encode_survey`] in this same binary.
pub unsafe fn decode_survey(bytes: &[u8]) -> Vec<crate::settlement::Survey> {
    Reader(bytes).vec()
}

pub fn encode_cell(b: &CellBuild) -> Vec<u8> {
    let mut w = Writer::default();
    let (d, c) = (&b.data, &b.data.collider);
    w.one((b.center, b.is_city, d.tree_count, d.building_count));
    w.slice(&d.trees);
    d.voxel_buildings.iter().for_each(|v| w.slice(v));
    w.slice(&d.prop_lights);
    w.slice(&d.items);
    w.slice(&d.item_blocks);
    w.one(d.rail_tracks.len());
    for t in &d.rail_tracks {
        w.one((t.route_id, t.total_len, t.stop_start_m, t.stop_end_m, t.is_freight, t.run));
        w.slice(&t.pts);
    }
    w.one([c.center, c.east, c.north, c.up]);
    w.slice(&c.segments);
    w.slice(&c.junction_pads);
    w.slice(&c.lot_pads);
    w.slice(&c.buildings);
    w.slice(&c.cylinders);
    w.slice(&c.oriented_boxes);
    w.slice(&c.rail_barriers);
    w.slice(&c.bed.segs);
    w.slice(&c.bed.pads);
    w.slice(&c.bed.quays);
    for m in &b.meshes {
        w.slice(&m.verts);
        w.slice(&m.indices);
        w.slice(&m.chunks);
    }
    w.0
}

/// # Safety
/// `bytes` must come from [`encode_cell`] in this same binary.
pub unsafe fn decode_cell(bytes: &[u8]) -> CellBuild {
    let mut r = Reader(bytes);
    let (center, is_city, tree_count, building_count) = r.one();
    let mut data = TileScatter { tree_count, building_count, trees: r.vec(), ..Default::default() };
    for v in &mut data.voxel_buildings {
        *v = r.vec();
    }
    data.prop_lights = r.vec();
    data.items = r.vec();
    data.item_blocks = r.vec();
    for _ in 0..r.one::<usize>() {
        let (route_id, total_len, stop_start_m, stop_end_m, is_freight, run) = r.one();
        data.rail_tracks.push(RailTrackPath { route_id, total_len, stop_start_m, stop_end_m, is_freight, run, pts: r.vec() });
    }
    let [c, east, north, up] = r.one::<[DVec3; 4]>();
    data.collider = CellRoadCollider {
        center: c,
        east,
        north,
        up,
        segments: r.vec(),
        junction_pads: r.vec(),
        lot_pads: r.vec(),
        buildings: r.vec(),
        cylinders: r.vec(),
        oriented_boxes: r.vec(),
        rail_barriers: r.vec(),
        bed: RoadBed::of(r.vec(), r.vec(), r.vec(), FINE_M),
    };

    let mut meshes: [PackedMesh; 4] = Default::default();
    for m in &mut meshes {
        *m = PackedMesh { verts: r.vec(), indices: r.vec(), chunks: r.vec() };
    }
    debug_assert!(r.0.is_empty());
    CellBuild { center, data, meshes, is_city }
}

/// The sheet of the settlement whose L11 tile is `key`, if there is one.
pub fn build_town(key: TileKey) -> Option<TownSheet> {
    settlement((key.face, key.ix as i32, key.iy as i32)).map(|h| TownSheet::draw(&h))
}

pub fn encode_town(t: &TownSheet) -> Vec<u8> {
    let mut w = Writer::default();
    w.one((t.id, t.extent));
    w.slice(&t.nodes);
    w.slice(&t.arms);
    w.slice(&t.links);
    w.slice(&t.pts);
    w.slice(&t.lots);
    w.slice(&t.vias);
    w.slice(&t.yards);
    w.slice(&t.lawns);
    w.slice(&t.bays);
    w.slice(&t.stations);
    w.slice(&t.sites);
    w.slice(&t.lines);
    w.slice(&t.sky_pts);
    w.slice(&t.sky);
    w.slice(&t.picture);
    w.0
}

/// # Safety
/// `bytes` must come from [`encode_town`] in this same binary.
pub unsafe fn decode_town(bytes: &[u8]) -> TownSheet {
    let mut r = Reader(bytes);
    let (id, extent) = r.one();
    TownSheet {
        id,
        extent,
        nodes: r.vec(),
        arms: r.vec(),
        links: r.vec(),
        pts: r.vec(),
        lots: r.vec(),
        vias: r.vec(),
        yards: r.vec(),
        lawns: r.vec(),
        bays: r.vec(),
        stations: r.vec(),
        sites: r.vec(),
        lines: r.vec(),
        sky_pts: r.vec(),
        sky: r.vec(),
        picture: r.vec(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn town_sheet_survives_the_worker_round_trip() {
        let hub = crate::settlement::city_near(30.7, -109.9);
        let a = build_town(TileKey { face: hub.id.0, level: 11, ix: hub.id.1 as u32, iy: hub.id.2 as u32 }).unwrap();
        // SAFETY: encoded just now by the same binary
        let b = unsafe { decode_town(&encode_town(&a)) };
        assert!(a.id == hub.id && a.lots.len() > 200 && !a.lines.is_empty());
        assert_eq!(format!("{a:?}"), format!("{b:?}"));
    }

    #[test]
    fn city_cell_survives_the_worker_round_trip() {
        // The centre of this one is dominated by an expressway interchange; it must still be built up
        let key = crate::settlement::city_cell_near(44.2108, -120.416);
        let a = build_cell(key, false);
        // SAFETY: encoded just now by the same binary
        let b = unsafe { decode_cell(&encode_cell(&a)) };
        assert!(a.is_city && b.is_city && a.center == b.center);
        assert_eq!(a.data.voxel_buildings, b.data.voxel_buildings);
        assert_eq!(a.data.prop_lights, b.data.prop_lights);
        assert!(a.data.items == b.data.items && a.data.items.len() > 8 * 1000 && a.data.item_blocks.len() == b.data.item_blocks.len());
        assert_eq!(a.data.rail_tracks.len(), b.data.rail_tracks.len());
        let (c, d) = (&a.data.collider, &b.data.collider);
        assert_eq!(c.segments.len(), d.segments.len());
        assert!(c.segments.iter().zip(&d.segments).all(|(p, q)| p.kind == q.kind && p.is_bridge == q.is_bridge && p.h1 == q.h1));
        for (m, n) in a.meshes.iter().zip(&b.meshes) {
            assert_eq!(m.indices, n.indices);
            // Chunks cover every index exactly once
            assert_eq!(m.chunks.iter().map(|c| c.count as usize).sum::<usize>(), m.indices.len());
            assert!(m.chunks.windows(2).all(|w| w[0].first + w[0].count == w[1].first));
            assert!(m.verts.iter().zip(&n.verts).all(|(x, y)| x.to_bits() == y.to_bits()));
        }

        let t = build_tile(BodyKind::Earth, key, 9);
        // SAFETY: as above
        let u = unsafe { decode_tile(&encode_tile(&t)) };
        assert!(t.vertices == u.vertices && t.bound_radius == u.bound_radius && t.has_sea == u.has_sea);
    }
}
