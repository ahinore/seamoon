//! Building blocks for meshes of things along the street, and the lettered signs on posts.

use crate::math::DVec3;
use crate::noise::hash3a;
use crate::road_net::{
    tangent_to_dir, CellRoadNetwork, CellTerrainCache,
    CylinderCollider, RoadKind,
};
use crate::terrain::{terrain_height, R_EARTH};
use crate::voxel_city::UrbanZone;

/// Interleaved street prop vertex stride: `pos3 + norm3 + color3 + emissiveFlag1 = 10` floats (40 bytes).
/// `emissiveFlag`:
/// - `0.0`: Matte / painted / metallic PBR prop
/// - `1.0`: Self-illuminated streetlamp bulb or commercial illuminated sign (brightens at dusk/night)
/// - `2.0 / 3.0 / 4.0`: Phase-0 (N-S) Traffic Light Red / Yellow / Green lens (GPU-animated!)
/// - `5.0 / 6.0 / 7.0`: Phase-1 (E-W) Traffic Light Red / Yellow / Green lens (GPU-animated!)
pub const PROP_VERTEX_STRIDE: usize = 10;

struct PropBuilder<'a> {
    verts: &'a mut Vec<f32>,
    indices: &'a mut Vec<u32>,
    origin: DVec3,
    right: DVec3,
    up: DVec3,
    fwd: DVec3,
}

impl<'a> PropBuilder<'a> {
    #[inline]
    fn pt(&self, x: f64, y: f64, z: f64) -> DVec3 {
        self.origin
            .add(self.right.scale(x))
            .add(self.up.scale(y))
            .add(self.fwd.scale(z))
    }

    /// Lettering on the quad `p`: lower left, lower right, upper right, upper left.
    fn push_text(&mut self, p: [DVec3; 4], n: DVec3, id: f32, look: f32) {
        let base = (self.verts.len() / PROP_VERTEX_STRIDE) as u32;
        for (p, (u, v)) in p.iter().zip([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]) {
            self.verts.extend_from_slice(&[p.x as f32, p.y as f32, p.z as f32, n.x as f32, n.y as f32, n.z as f32, u, v, id, look]);
        }
        self.indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    #[inline]
    fn push_quad(
        &mut self,
        p0: DVec3,
        p1: DVec3,
        p2: DVec3,
        p3: DVec3,
        nrm: DVec3,
        col: [f32; 3],
        emis: f32,
    ) {
        let base = (self.verts.len() / PROP_VERTEX_STRIDE) as u32;
        let e1 = p1.sub(p0);
        let e2 = p2.sub(p0);
        let ccw = e1.cross(e2).dot(nrm) >= 0.0;
        for p in [p0, p1, p2, p3] {
            self.verts.extend_from_slice(&[
                p.x as f32,
                p.y as f32,
                p.z as f32,
                nrm.x as f32,
                nrm.y as f32,
                nrm.z as f32,
                col[0],
                col[1],
                col[2],
                emis,
            ]);
        }
        if ccw {
            self.indices
                .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        } else {
            self.indices
                .extend_from_slice(&[base, base + 2, base + 1, base, base + 3, base + 2]);
        }
    }

    /// Emit a watertight 6-face oriented 3D box `[x0..x1, y0..y1, z0..z1]` in local `(right, up, fwd)` coordinates.
    #[allow(clippy::too_many_arguments)]
    fn add_box(
        &mut self,
        x0: f64,
        x1: f64,
        y0: f64,
        y1: f64,
        z0: f64,
        z1: f64,
        col: [f32; 3],
        emis: f32,
    ) {
        let p000 = self.pt(x0, y0, z0);
        let p100 = self.pt(x1, y0, z0);
        let p110 = self.pt(x1, y1, z0);
        let p010 = self.pt(x0, y1, z0);
        let p001 = self.pt(x0, y0, z1);
        let p101 = self.pt(x1, y0, z1);
        let p111 = self.pt(x1, y1, z1);
        let p011 = self.pt(x0, y1, z1);

        let r = self.right;
        let u = self.up;
        let f = self.fwd;

        self.push_quad(p001, p101, p111, p011, f, col, emis);
        self.push_quad(p100, p000, p010, p110, f.scale(-1.0), col, emis);
        self.push_quad(p101, p100, p110, p111, r, col, emis);
        self.push_quad(p000, p001, p011, p010, r.scale(-1.0), col, emis);
        self.push_quad(p011, p111, p110, p010, u, col, emis);
        self.push_quad(p000, p100, p101, p001, u.scale(-1.0), col, emis);
    }
}

/// Construct a local grounded `(origin, right, up, fwd)` frame on the sidewalk at `(x, z)`.
/// `fx, fz` is the horizontal forward direction in `(east, north)` meters.
#[allow(clippy::too_many_arguments)]
fn make_prop_frame(
    cell_dir: DVec3,
    cell_center: DVec3,
    east: DVec3,
    north: DVec3,
    cache: &CellTerrainCache,
    x: f64,
    z: f64,
    fx: f64,
    fz: f64,
) -> Option<(DVec3, DVec3, DVec3, DVec3, f64)> {
    let d = tangent_to_dir(cell_dir, east, north, x, z);
    let gh = terrain_height(d.x, d.y, d.z, 5.45);
    if gh < 21.0 || gh > 920.0 {
        return None;
    }
    let gs = cache.sample(x, z);
    let deck_h = gh + (gs.slope * 4.8).min(0.85) + 0.135;
    let origin = d.scale(R_EARTH + deck_h).sub(cell_center);
    let up = d;
    let fwd_raw = east.scale(fx).add(north.scale(fz));
    let fwd_proj = fwd_raw.sub(up.scale(fwd_raw.dot(up)));
    let fl = fwd_proj.len();
    let fwd = if fl > 1e-5 { fwd_proj.scale(1.0 / fl) } else { east };
    let right = fwd.cross(up).normalize();
    Some((origin, right, up, fwd, deck_h))
}

/// 1. Cantilevered 3D Traffic Light (`信号機`) facing incoming traffic (`+fwd`), boom extending `-right` over the road!
fn emit_commercial_sign(b: &mut PropBuilder<'_>, variant: usize, s: &crate::signs::Sign) {
    let frame = [0.18, 0.20, 0.24];
    let (id, look) = s.code(false);
    let faces = |b: &mut PropBuilder<'_>, x: f64, y: f64, w: f64, z: f64| {
        let h = w * s.chars();
        for f in [1.0, -1.0] {
            let corner = |u: f64, v: f64| b.pt(x + (u - 0.5) * w * f, y + v * h, z * f);
            let p = [corner(0.0, 0.0), corner(1.0, 0.0), corner(1.0, 1.0), corner(0.0, 1.0)];
            b.push_text(p, b.fwd.scale(f), id, look);
        }
    };
    if variant == 0 {
        b.add_box(-0.10, 0.10, -0.55, 5.20, -0.10, 0.10, frame, 0.0);
        let w = (2.7 / s.chars()).min(0.80);
        let h = w * s.chars();
        for y in [5.02 - h, 4.95] {
            b.add_box(-0.55, 0.08, y, y + 0.10, -0.06, 0.06, frame, 0.0);
        }
        b.add_box(-0.58 - w * 0.5, -0.50 + w * 0.5, 5.0 - h, 5.10, -0.10, 0.10, frame, 0.0);
        faces(b, -0.54, 5.05 - h, w, 0.12);
    } else {
        b.add_box(-0.40, 0.40, -0.40, 0.14, -0.24, 0.24, frame, 0.0);
        let w = (1.6 / s.chars()).min(0.70);
        let h = w * s.chars();
        b.add_box(-w * 0.5 - 0.05, w * 0.5 + 0.05, 0.10, 0.30 + h, -0.09, 0.09, frame, 0.0);
        faces(b, 0.0, 0.22, w, 0.11);
    }
}

/// 3b. Glowing Japanese Sidewalk Vending Machine (`自動販売機`) facing `-right` toward the street!
/// Crisp white/red/blue cabinet + recessed pickup bin + bright cool-white beverage showcase (`emis = 14.0`).
/// Land use at a point of the cell, `None` outside towns.
pub(crate) fn prop_zone(cache: &CellTerrainCache, d: DVec3) -> Option<UrbanZone> {
    let (zone, ring, _) = cache.town(d);
    (ring < 1.1).then(|| zone.to_urban_zone().unwrap_or(UrbanZone::Residential))
}

/// Lettered signs on posts along the shopping streets (everything else on the pavement is in `furniture`).
/// Vertices are relative to `cell_center`; lights are `[x, y, z, glow]`.
#[allow(clippy::type_complexity)]
pub fn build_cell_street_props(
    road_net: &CellRoadNetwork, cache: &CellTerrainCache, cell_dir: DVec3, cell_center: DVec3, seed_base: i32, mobile: bool,
) -> (Vec<f32>, Vec<u32>, Vec<[f32; 4]>, Vec<CylinderCollider>) {
    use crate::interior::Facility::*;
    let (mut verts, mut indices, mut lights, mut colliders) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let max_verts = if mobile { 2_200 } else { 6_500 };
    let (east, north) = (road_net.east, road_net.north);
    let streets = || road_net.lot_edges.iter().enumerate().filter(|(_, e)| !e.is_bridge && !matches!(e.kind, RoadKind::Highway | RoadKind::Alley) && e.len() > 24.0);
    // One sign per street first, so that no quarter goes without
    for round in 0..3 {
        for (si, seg) in streets() {
            if verts.len() / PROP_VERTEX_STRIDE >= max_verts {
                return (verts, indices, lights, colliders);
            }
            let len = seg.len();
            let h = |k: i32| hash3a(si as i32, round, k, seed_base);
            let s = len * ((round as f64 + 0.35 + 0.3 * h(1)) / 3.0);
            let side = if (si as i32 + round) & 1 == 0 { 1.0 } else { -1.0 };
            let off = seg.half_w + 0.35;
            let (mx, mz, dx, dz) = road_net.on_stretch(si, s / len);
            let (x, z) = (mx + dz * side * off, mz - dx * side * off);
            if road_net.junction_pads.iter().any(|p| (x - p[0]).hypot(z - p[1]) < p[2] + 3.5)
                || !matches!(prop_zone(cache, tangent_to_dir(cell_dir, east, north, x, z)), Some(UrbanZone::CommercialCore | UrbanZone::CommercialStrip))
            {
                continue;
            }
            let Some((origin, right, up, fwd, _)) = make_prop_frame(cell_dir, cell_center, east, north, cache, x, z, dx * side, dz * side) else { continue };
            let mut b = PropBuilder { verts: &mut verts, indices: &mut indices, origin, right, up, fwd };
            let variant = (h(2) > 0.6) as usize;
            let of = [Restaurant, Cafe, Bar, Clinic, Books, Salon, Grocery, Hotel, Restaurant, School, Arcade, Boutique][(h(3) * 12.0) as usize % 12];
            let d = tangent_to_dir(cell_dir, east, north, x, z);
            let town = cache.plans.iter().map(|p| &p.hub).max_by(|a, b| a.dir.dot(d).total_cmp(&b.dir.dot(d)));
            let culture = town.map_or(0, |h| h.culture() as u8);
            let sign = crate::signs::Sign::new(of, crate::signs::Place::Blade, culture, false, [h(4), h(5), h(6)]);
            let l = if variant == 0 { b.pt(-0.55, 3.75, 0.0) } else { b.pt(0.0, 1.15, 0.0) };
            lights.push([l.x as f32, l.y as f32, l.z as f32, sign.glow()]);
            emit_commercial_sign(&mut b, variant, &sign);
            let g = cache.sample(x, z).h;
            colliders.push(CylinderCollider { x: x as f32, z: z as f32, radius: 0.45, base_h: (g - 1.5) as f32, top_h: (g + 4.5) as f32 });
        }
    }
    (verts, indices, lights, colliders)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::road_net::build_cell_road_network;
    use crate::tiles::cube_to_sphere_dir;

    #[test]
    fn test_street_props_generation_and_bounds() {
        let ck = crate::settlement::city_cell_near(44.365, -120.595);
        let scale = 2.0 / ((1u64 << 13) as f64);
        let u0 = -1.0 + (ck.ix as f64) * scale;
        let v0 = -1.0 + (ck.iy as f64) * scale;
        let cd = cube_to_sphere_dir(ck.face, u0 + scale * 0.5, v0 + scale * 0.5);
        let cc = cd.scale(R_EARTH);

        let (rnet, cache) = build_cell_road_network(ck, cd, cc);
        let (verts, indices, lights, colliders) = build_cell_street_props(&rnet, &cache, cd, cc, 42, false);
        let v_cnt = (verts.len() / PROP_VERTEX_STRIDE) as u32;
        assert!(v_cnt > 200, "expected signs in urban cell, got {v_cnt} verts");
        assert!(!lights.is_empty(), "expected 3D streetlamp/neon light emitters in urban cell");
        assert!(!colliders.is_empty(), "expected street prop colliders in urban cell");
        assert_eq!(verts.len() % PROP_VERTEX_STRIDE, 0);
        assert_eq!(indices.len() % 3, 0);
        assert!(indices.iter().all(|&i| i < v_cnt), "prop index out of bounds");
        assert!(verts.iter().all(|v| v.is_finite()), "prop vertex NaN/Inf");
    }
}
