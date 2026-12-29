//! CubeSphere tile geometry builder producing compact interleaved vertex buffers
//! + shared static 16-bit index buffers (zero JS allocations, single VBO per tile!).

use crate::settlement::Urbanity;
use crate::math::DVec3;
use crate::moon::{moon_color, moon_height, MOON_MAX_ELEV, R_MOON};
use crate::terrain::{bare_color, terrain_features, terrain_height, terrain_moisture, river_mouth, MAX_ELEV, R_EARTH};

#[derive(Clone, Copy, Debug)]
pub struct CubeFace {
    pub axis: [f64; 3],
    pub u: [f64; 3],
    pub v: [f64; 3],
}

pub const FACES: [CubeFace; 6] = [
    CubeFace { axis: [1.0, 0.0, 0.0], u: [0.0, 0.0, -1.0], v: [0.0, 1.0, 0.0] },
    CubeFace { axis: [-1.0, 0.0, 0.0], u: [0.0, 0.0, 1.0], v: [0.0, 1.0, 0.0] },
    CubeFace { axis: [0.0, 1.0, 0.0], u: [1.0, 0.0, 0.0], v: [0.0, 0.0, -1.0] },
    CubeFace { axis: [0.0, -1.0, 0.0], u: [1.0, 0.0, 0.0], v: [0.0, 0.0, 1.0] },
    CubeFace { axis: [0.0, 0.0, 1.0], u: [1.0, 0.0, 0.0], v: [0.0, 1.0, 0.0] },
    CubeFace { axis: [0.0, 0.0, -1.0], u: [-1.0, 0.0, 0.0], v: [0.0, 1.0, 0.0] },
];

#[inline(always)]
pub fn cube_to_sphere_dir(face: u8, u: f64, v: f64) -> DVec3 {
    let f = &FACES[face as usize];
    let s = (u * std::f64::consts::FRAC_PI_4).tan();
    let t = (v * std::f64::consts::FRAC_PI_4).tan();
    DVec3::new(
        f.axis[0] + f.u[0] * s + f.v[0] * t,
        f.axis[1] + f.u[1] * s + f.v[1] * t,
        f.axis[2] + f.u[2] * s + f.v[2] * t,
    ).normalize()
}

/// Exact inverse of `cube_to_sphere_dir`: face, and place on it from -1 to 1.
pub fn face_spot(dir: DVec3) -> (u8, f64, f64) {
    let (ax, ay, az) = (dir.x.abs(), dir.y.abs(), dir.z.abs());
    let face: u8 = if ax >= ay && ax >= az {
        if dir.x >= 0.0 { 0 } else { 1 }
    } else if ay >= ax && ay >= az {
        if dir.y >= 0.0 { 2 } else { 3 }
    } else if dir.z >= 0.0 {
        4
    } else {
        5
    };
    let f = &FACES[face as usize];
    let dot = |a: [f64; 3]| dir.x * a[0] + dir.y * a[1] + dir.z * a[2];
    let denom = dot(f.axis).max(1e-9);
    let on = |a: [f64; 3]| ((dot(a) / denom).atan() / std::f64::consts::FRAC_PI_4).clamp(-1.0, 1.0);
    (face, on(f.u), on(f.v))
}

/// Maps a unit sphere direction to its CubeSphere `TileKey` at `level`.
#[inline]
pub fn sphere_dir_to_tile_key(dir: DVec3, level: u8) -> TileKey {
    let (face, u, v) = face_spot(dir);
    let n = 1u32 << level;
    let max_i = (n - 1) as f64;
    let ix = (((u + 1.0) * 0.5) * (n as f64)).floor().clamp(0.0, max_i) as u32;
    let iy = (((v + 1.0) * 0.5) * (n as f64)).floor().clamp(0.0, max_i) as u32;
    TileKey { face, level, ix, iy }
}

/// Terrain / Moon interleaved vertex stride:
/// - loc 0: aPos (vec3)       offset 0
/// - loc 1: aNormal (vec3)    offset 3
/// - loc 2: aColor (vec3)     offset 6
/// - loc 3: aBiome (vec4)     offset 9  (elev_m, slope, moisture, lat_rad)
/// - loc 4: aFeature (vec4)   offset 13 (river, canyon, urban, forest)
/// - loc 5: aMorphPos (vec4)  offset 17 (parentPos - childPos, parentElev - childElev for seamless zero-pop LOD morph!)
/// - loc 6: aMorphNorm (vec3) offset 21 (parentNorm - childNorm)
/// - loc 7: aMorphCol (vec3)  offset 24 (parentCol - childCol)
/// - loc 8: aGround (vec4)   offset 27 (`biome::ground` on land, `biome::seabed` under water)
/// - loc 9: aFlow (4 signed bytes) offset 31 (way of the water / `FLOW_MAX`, rapids 0..1)
pub const TERRAIN_STRIDE_FLOATS: usize = 32;

/// Fastest water (m/s) a corner can carry.
pub const FLOW_MAX: f64 = 6.35;

/// Sea interleaved vertex stride:
/// - loc 0: aPos (vec3)     offset 0
/// - loc 1: aNormal (vec3)  offset 3
/// - loc 2: aDepth (vec2)   offset 6  (depth_m, river water at a mouth 0..1)
pub const SEA_STRIDE_FLOATS: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BodyKind {
    Earth,
    Sea,
    Moon,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TileKey {
    pub face: u8,
    pub level: u8,
    pub ix: u32,
    pub iy: u32,
}

impl TileKey {
    /// Where its middle lies on the globe.
    pub fn middle(self) -> DVec3 {
        let at = |i: u32| -1.0 + (i as f64 + 0.5) * 2.0 / (1u32 << self.level) as f64;
        cube_to_sphere_dir(self.face, at(self.ix), at(self.iy))
    }
}

pub struct BuiltTileData {
    pub center: DVec3,
    pub bound_radius: f64,
    pub vertices: Vec<f32>,
    pub has_sea: bool,
}

/// Shared static 16-bit index buffer for a `(res + 2) x (res + 2)` skirted grid.
/// `res <= 64` => `nu <= 66` => `nu*nu = 4356 < 65535`, fitting cleanly in `u16`!
pub fn build_shared_indices(res: usize) -> Vec<u16> {
    let nu = res + 2;
    let mut idx = Vec::with_capacity((nu - 1) * (nu - 1) * 6);
    for j in 0..(nu - 1) {
        for i in 0..(nu - 1) {
            let a = (j * nu + i) as u16;
            let b = a + 1;
            let c = a + nu as u16;
            let d = c + 1;
            idx.push(a); idx.push(d); idx.push(c);
            idx.push(a); idx.push(b); idx.push(d);
        }
    }
    idx
}

#[inline]
fn orbital_seabed_sink(kind: BodyKind, h: f64, spacing: f64, radius: f64) -> f64 {
    if kind == BodyKind::Earth && h < 0.0 && spacing > 8000.0 {
        let w = crate::math::smoothstep(8000.0, 28000.0, spacing);
        ((spacing * spacing / (2.5 * radius)).max(2200.0)) * w
    } else {
        0.0
    }
}

/// Finest tiles of the Earth, and how many corners they have along a side. `renderer` tells what it draws.
pub const FINEST: u8 = 16;
static CORNERS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(29);
pub fn set_corners(res: usize) {
    CORNERS.store(res, std::sync::atomic::Ordering::Relaxed);
}

/// The ground as it is drawn close by: flat between the corners of the mesh, which cuts the tops of sharp ridges off by up
/// to a metre. What stands on the ground has to stand on this.
pub fn drawn_height(d: DVec3) -> f64 {
    if crate::rivers::unseen() {
        return terrain_height(d.x, d.y, d.z, crate::road_bed::FINE_M);
    }
    corners_around(d).iter().map(|&(c, w)| natural_corner(c) * w).sum()
}

/// Height of a corner before roads and rails shape it.
fn natural_corner(c: u64) -> f64 {
    thread_local! {
        static KNOWN: std::cell::RefCell<std::collections::HashMap<u64, f64>> = Default::default();
    }
    KNOWN.with_borrow_mut(|known| {
        if known.len() > 30_000 {
            known.clear();
        }
        *known.entry(c).or_insert_with(|| {
            let p = corner_dir(c);
            terrain_height(p.x, p.y, p.z, crate::road_bed::FINE_M)
        })
    })
}

fn corners_along() -> u64 {
    (1u64 << FINEST) * (CORNERS.load(std::sync::atomic::Ordering::Relaxed) as u64 - 1)
}

fn corner_dir(c: u64) -> DVec3 {
    let at = |i: u64| -1.0 + 2.0 * (i & 0x3fff_ffff) as f64 / corners_along() as f64;
    cube_to_sphere_dir((c >> 60) as u8, at(c >> 30), at(c))
}

/// The corners of the triangle of the finest mesh that a point lies in, and the share of each.
fn corners_around(d: DVec3) -> [(u64, f64); 3] {
    let (face, u, v) = face_spot(d);
    let n = corners_along();
    let at = |u: f64| {
        let q = (u + 1.0) * 0.5 * n as f64;
        let i = q.floor().clamp(0.0, n as f64 - 1.0);
        (i as u64, q - i)
    };
    let ((i, a), (j, b)) = (at(u), at(v));
    let c = |i: u64, j: u64| (face as u64) << 60 | i << 30 | j;
    // The two triangles of `build_shared_indices`
    if a > b {
        [(c(i, j), 1.0 - a), (c(i + 1, j), a - b), (c(i + 1, j + 1), b)]
    } else {
        [(c(i, j), 1.0 - b), (c(i, j + 1), b - a), (c(i + 1, j + 1), a)]
    }
}

/// The ground as it is drawn where roads and rails shape it: they move the corners of the mesh, and it is flat between
/// them. Remembers the corners, so one of these belongs to one `RoadBed`.
#[derive(Default)]
pub struct ShapedGround(std::cell::RefCell<std::collections::HashMap<u64, f32>>);

impl ShapedGround {
    /// `grade` tells how high the roads want a point to be, from its natural height.
    pub fn height(&self, d: DVec3, grade: impl Fn(DVec3, f64) -> f64) -> f64 {
        if crate::rivers::unseen() {
            return grade(d, terrain_height(d.x, d.y, d.z, crate::road_bed::FINE_M));
        }
        let mut known = self.0.borrow_mut();
        if known.len() > 60_000 {
            known.clear();
        }
        corners_around(d).iter().map(|&(c, w)| *known.entry(c).or_insert_with(|| grade(corner_dir(c), natural_corner(c)) as f32) as f64 * w).sum()
    }
}

/// Metres between the corners of an Earth tile's mesh.
pub fn mesh_spacing(key: TileKey, res: usize) -> f64 {
    let scale = 2.0 / (1u64 << key.level) as f64;
    let (u, v) = (-1.0 + key.ix as f64 * scale, -1.0 + key.iy as f64 * scale);
    cube_to_sphere_dir(key.face, u, v).dist(cube_to_sphere_dir(key.face, u + scale, v)) * R_EARTH / (res - 1) as f64
}

/// Build an Earth or Moon tile into a single interleaved vertex buffer.
pub fn build_body_tile(key: TileKey, res: usize, kind: BodyKind) -> BuiltTileData {
    let radius = match kind {
        BodyKind::Moon => R_MOON,
        _ => R_EARTH,
    };
    let max_elev = match kind {
        BodyKind::Moon => MOON_MAX_ELEV,
        _ => MAX_ELEV,
    };

    let n = res;
    let nu = n + 2;
    let scale = 2.0 / ((1u64 << key.level) as f64);
    let u0 = -1.0 + (key.ix as f64) * scale;
    let v0 = -1.0 + (key.iy as f64) * scale;
    let u1 = u0 + scale;

    let center_dir = cube_to_sphere_dir(key.face, u0 + scale * 0.5, v0 + scale * 0.5);
    let center = center_dir.scale(radius);

    let pa = cube_to_sphere_dir(key.face, u0, v0);
    let pb = cube_to_sphere_dir(key.face, u1, v0);
    let edge = pa.dist(pb) * radius;
    let spacing = edge / ((n - 1) as f64);
    let one_level = (edge * edge) / (2.0 * ((n - 1) as f64) * ((n - 1) as f64) * radius);
    let skirt_depth = one_level * 20.0 + max_elev.min((spacing * 14.0).max(120.0));

    let urbanity = Urbanity::of_tile(key, center_dir, if kind == BodyKind::Moon { f64::MAX } else { spacing });
    let bed = if kind == BodyKind::Earth && spacing * 0.9 < crate::road_bed::COARSEST_M {
        crate::road_bed::RoadBed::near(center_dir, edge * 0.75, spacing * 2.0)
    } else {
        Default::default()
    };
    let (bed_e, bed_n) = crate::settlement::hub_frame(center_dir);
    // Natural ground, shaped by the roads and railways crossing it
    let earth_height = |d: DVec3, spacing: f64| {
        let raw = terrain_height(d.x, d.y, d.z, spacing);
        if bed.is_empty() || spacing > crate::road_bed::COARSEST_M {
            return raw;
        }
        let (x, z) = crate::city_plan::dir_to_tangent(center_dir, bed_e, bed_n, d);
        bed.grade(x, z, raw, spacing).0
    };
    let n_lat = n + 2;
    let mut h_lat = vec![0.0f64; n_lat * n_lat];
    let mut dir_lat = vec![DVec3::ZERO; n_lat * n_lat];

    for jj_i in 0..n_lat {
        let jj = jj_i as isize - 1;
        let v = v0 + (scale * jj as f64) / ((n - 1) as f64);
        for ii_i in 0..n_lat {
            let ii = ii_i as isize - 1;
            let u = u0 + (scale * ii as f64) / ((n - 1) as f64);
            let d = cube_to_sphere_dir(key.face, u, v);
            let k = jj_i * n_lat + ii_i;
            h_lat[k] = match kind {
                BodyKind::Moon => moon_height(d.x, d.y, d.z, spacing),
                _ => earth_height(d, spacing),
            };
            dir_lat[k] = d;
        }
    }

    // Build exact parent-level coarse grid (spacing * 2.0) so every child vertex stores exact
    // parent-triangle (position, normal, color) morph deltas -> 100% INVISIBLE LOD swap at morph = 0!
    let has_parent = key.level > 0 && (n % 2 == 1);
    let pn = (n - 1) / 2 + 1;
    let mut par_pos: Vec<DVec3> = Vec::new();
    let mut par_h: Vec<f64> = Vec::new();
    let mut par_nrm: Vec<DVec3> = Vec::new();
    let mut par_col: Vec<[f32; 3]> = Vec::new();

    if has_parent {
        let p_spacing = spacing * 2.0;
        let p_lat = pn + 2;
        let mut ph_lat = vec![0.0f64; p_lat * p_lat];
        let mut pd_lat = vec![DVec3::ZERO; p_lat * p_lat];
        for pj_i in 0..p_lat {
            let pj = pj_i as isize - 1;
            let v = v0 + (scale * (2 * pj) as f64) / ((n - 1) as f64);
            for pi_i in 0..p_lat {
                let pi = pi_i as isize - 1;
                let u = u0 + (scale * (2 * pi) as f64) / ((n - 1) as f64);
                let d = cube_to_sphere_dir(key.face, u, v);
                let pk = pj_i * p_lat + pi_i;
                ph_lat[pk] = match kind {
                    BodyKind::Moon => moon_height(d.x, d.y, d.z, p_spacing),
                    _ => earth_height(d, p_spacing),
                };
                pd_lat[pk] = d;
            }
        }
        par_pos.reserve(pn * pn);
        par_h.reserve(pn * pn);
        par_nrm.reserve(pn * pn);
        par_col.reserve(pn * pn);
        for pj in 0..pn {
            let lj = pj + 1;
            for pi in 0..pn {
                let li = pi + 1;
                let pk = lj * p_lat + li;
                let d = pd_lat[pk];
                let h = ph_lat[pk];
                let r = radius + h - orbital_seabed_sink(kind, h, p_spacing, radius);
                let p0 = d.scale(r);
                par_pos.push(p0.sub(center));
                par_h.push(h);

                let k_r = lj * p_lat + (li + 1);
                let k_l = lj * p_lat + (li - 1);
                let k_u = (lj + 1) * p_lat + li;
                let k_d = (lj - 1) * p_lat + li;
                let p_r = pd_lat[k_r].scale(radius + ph_lat[k_r]);
                let p_l = pd_lat[k_l].scale(radius + ph_lat[k_l]);
                let p_u = pd_lat[k_u].scale(radius + ph_lat[k_u]);
                let p_d = pd_lat[k_d].scale(radius + ph_lat[k_d]);
                let mut n_vec = p_r.sub(p_l).cross(p_u.sub(p_d)).normalize();
                if n_vec.dot(p0) < 0.0 {
                    n_vec = n_vec.neg();
                }
                par_nrm.push(n_vec);

                let dr = (ph_lat[k_r] - h).abs();
                let dl = (h - ph_lat[k_l]).abs();
                let du = (ph_lat[k_u] - h).abs();
                let dd = (h - ph_lat[k_d]).abs();
                let p_slope = dr.max(dl).max(du).max(dd) / p_spacing;
                let pc = match kind {
                    BodyKind::Moon => moon_color(d.x, d.y, d.z, h, p_slope),
                    _ => {
                        let m = terrain_moisture(d.x, d.y, d.z);
                        bare_color(d.x, d.y, d.z, h, p_slope, m)
                    }
                };
                par_col.push(pc);
            }
        }
    }

    let mut vertices = Vec::with_capacity(nu * nu * TERRAIN_STRIDE_FLOATS);
    let mut max_r2 = 0.0f64;

    for j in 0..nu {
        for i in 0..nu {
            let skirt = i == 0 || j == 0 || i == nu - 1 || j == nu - 1;
            let ii = i.saturating_sub(1).min(n - 1);
            let jj = j.saturating_sub(1).min(n - 1);
            let li = ii + 1;
            let lj = jj + 1;
            let k = lj * n_lat + li;
            let d = dir_lat[k];
            let h = h_lat[k];

            // Strictly vertical skirt (`s_dir = d`, 0% inward tilt!) so skirt normals never tilt downward
            // and get backface-culled into 1-pixel black space cracks along Moon/Earth tile boundaries!
            let s_dir = d;

            let r = if skirt {
                radius + h - skirt_depth
            } else {
                radius + h - orbital_seabed_sink(kind, h, spacing, radius)
            };
            let px = s_dir.x * r - center.x;
            let py = s_dir.y * r - center.y;
            let pz = s_dir.z * r - center.z;
            let r2 = px * px + py * py + pz * pz;
            if r2 > max_r2 {
                max_r2 = r2;
            }

            let nrm = if skirt {
                d
            } else {
                let k_r = lj * n_lat + (li + 1);
                let k_l = lj * n_lat + (li - 1);
                let k_u = (lj + 1) * n_lat + li;
                let k_d = (lj - 1) * n_lat + li;
                let p0 = d.scale(radius + h);
                let p_r = dir_lat[k_r].scale(radius + h_lat[k_r]);
                let p_l = dir_lat[k_l].scale(radius + h_lat[k_l]);
                let p_u = dir_lat[k_u].scale(radius + h_lat[k_u]);
                let p_d = dir_lat[k_d].scale(radius + h_lat[k_d]);
                let mut n_vec = p_r.sub(p_l).cross(p_u.sub(p_d)).normalize();
                if n_vec.dot(p0) < 0.0 {
                    n_vec = n_vec.neg();
                }
                n_vec
            };

            let slope = if skirt {
                0.0
            } else {
                let dr = (h_lat[lj * n_lat + (li + 1)] - h).abs();
                let dl = (h - h_lat[lj * n_lat + (li - 1)]).abs();
                let du = (h_lat[(lj + 1) * n_lat + li] - h).abs();
                let dd = (h - h_lat[(lj - 1) * n_lat + li]).abs();
                dr.max(dl).max(du).max(dd) / spacing
            };

            let (col, moist, ft, cover) = match kind {
                BodyKind::Moon => {
                    // Store exact Moon-centered unit direction in aFeature.xyz for seamless orbital-to-surface crater shading!
                    (moon_color(d.x, d.y, d.z, h, slope), 0.0, [d.x as f32, d.y as f32, d.z as f32, 1.0], [0.0f32; 4])
                }
                _ => {
                    let m = terrain_moisture(d.x, d.y, d.z);
                    let c = bare_color(d.x, d.y, d.z, h, slope, m);
                    // Smoothly fade fine terrain features (river/canyon/forest) over spacing,
                    // while keeping unified 2D planetary city map (`aFeature.z`) continuous across ALL levels L0..L16
                    // for high-altitude aerial city visibility & NASA Black-Marble orbital night lights!
                    let feat_w = (1.0 - crate::math::smoothstep(1400.0, 4200.0, spacing)) as f32;
                    let mut cover = [0.0f32; 4];
                    let f = if !skirt && h > 0.5 {
                        if feat_w > 0.005 {
                            let tf = terrain_features(d.x, d.y, d.z, h, slope, m);
                            cover = tf.ground.map(|v| v as f32 * feat_w);
                            [
                                tf.river.max(crate::rivers::water_seen(d, spacing)) as f32 * feat_w,
                                // Below zero: gravel of a river
                                (tf.canyon - crate::rivers::gravel(d)) as f32 * feat_w,
                                urbanity.at(d, h, slope, m) as f32,
                                tf.forest as f32 * feat_w,
                            ]
                        } else {
                            [0.0f32, 0.0, urbanity.at(d, h, slope, m) as f32, 0.0]
                        }
                    } else if !skirt && feat_w > 0.005 {
                        cover = crate::biome::seabed(d, h).map(|v| v as f32 * feat_w);
                        [river_mouth(d.x, d.y, d.z, h) as f32 * feat_w, 0.0, 0.0, 0.0]
                    } else {
                        [0.0f32; 4]
                    };
                    (c, m, f, cover)
                }
            };

            // Compute exact parent-surface delta (using the exact `a -> d` diagonal of `build_shared_indices`)
            let (m_pos, m_nrm, m_col) = if has_parent {
                let pi = ii / 2;
                let pj = jj / 2;
                let odd_i = (ii & 1) != 0;
                let odd_j = (jj & 1) != 0;
                let (pp, ph_v, pn_v, pc) = match (odd_i, odd_j) {
                    (false, false) => {
                        let q = pj * pn + pi;
                        (par_pos[q], par_h[q], par_nrm[q], par_col[q])
                    }
                    (true, false) => {
                        let q0 = pj * pn + pi;
                        let q1 = pj * pn + (pi + 1).min(pn - 1);
                        (
                            par_pos[q0].add(par_pos[q1]).scale(0.5),
                            (par_h[q0] + par_h[q1]) * 0.5,
                            par_nrm[q0].add(par_nrm[q1]).normalize(),
                            [
                                (par_col[q0][0] + par_col[q1][0]) * 0.5,
                                (par_col[q0][1] + par_col[q1][1]) * 0.5,
                                (par_col[q0][2] + par_col[q1][2]) * 0.5,
                            ],
                        )
                    }
                    (false, true) => {
                        let q0 = pj * pn + pi;
                        let q1 = (pj + 1).min(pn - 1) * pn + pi;
                        (
                            par_pos[q0].add(par_pos[q1]).scale(0.5),
                            (par_h[q0] + par_h[q1]) * 0.5,
                            par_nrm[q0].add(par_nrm[q1]).normalize(),
                            [
                                (par_col[q0][0] + par_col[q1][0]) * 0.5,
                                (par_col[q0][1] + par_col[q1][1]) * 0.5,
                                (par_col[q0][2] + par_col[q1][2]) * 0.5,
                            ],
                        )
                    }
                    (true, true) => {
                        // Diagonal `a -> d` = (pi, pj) to (pi + 1, pj + 1) matching `build_shared_indices`!
                        let q0 = pj * pn + pi;
                        let q1 = (pj + 1).min(pn - 1) * pn + (pi + 1).min(pn - 1);
                        (
                            par_pos[q0].add(par_pos[q1]).scale(0.5),
                            (par_h[q0] + par_h[q1]) * 0.5,
                            par_nrm[q0].add(par_nrm[q1]).normalize(),
                            [
                                (par_col[q0][0] + par_col[q1][0]) * 0.5,
                                (par_col[q0][1] + par_col[q1][1]) * 0.5,
                                (par_col[q0][2] + par_col[q1][2]) * 0.5,
                            ],
                        )
                    }
                };
                // Keep skirts glued to the morphing rim position (zero cracks along tile edges!)
                let rim_pos = if skirt {
                    let rim_r = radius + h - orbital_seabed_sink(kind, h, spacing, radius);
                    d.scale(rim_r).sub(center)
                } else {
                    DVec3::new(px, py, pz)
                };
                let dp = pp.sub(rim_pos);
                let dh = (ph_v - h) as f32;
                let dn = if skirt { DVec3::ZERO } else { pn_v.sub(nrm) };
                let dc = [pc[0] - col[0], pc[1] - col[1], pc[2] - col[2]];
                ([dp.x as f32, dp.y as f32, dp.z as f32, dh], [dn.x as f32, dn.y as f32, dn.z as f32], dc)
            } else {
                ([0.0f32; 4], [0.0f32; 3], [0.0f32; 3])
            };

            let lat_rad = d.y.clamp(-1.0, 1.0).asin() as f32;
            vertices.push(px as f32);
            vertices.push(py as f32);
            vertices.push(pz as f32);
            vertices.push(nrm.x as f32);
            vertices.push(nrm.y as f32);
            vertices.push(nrm.z as f32);
            vertices.push(col[0]);
            vertices.push(col[1]);
            vertices.push(col[2]);
            vertices.push((if skirt { h.min(120.0) } else { h }) as f32);
            vertices.push(if skirt { 1.0 } else { slope as f32 });
            vertices.push(moist as f32);
            vertices.push(lat_rad);
            vertices.push(ft[0]);
            vertices.push(ft[1]);
            vertices.push(ft[2]);
            vertices.push(ft[3]);
            vertices.push(m_pos[0]);
            vertices.push(m_pos[1]);
            vertices.push(m_pos[2]);
            vertices.push(m_pos[3]);
            vertices.push(m_nrm[0]);
            vertices.push(m_nrm[1]);
            vertices.push(m_nrm[2]);
            vertices.push(m_col[0]);
            vertices.push(m_col[1]);
            vertices.push(m_col[2]);
            vertices.extend_from_slice(&cover);
            let (way, white) = if kind == BodyKind::Earth && !skirt && spacing < 1400.0 && h > -30.0 { crate::rivers::flow(d) } else { (DVec3::ZERO, 0.0) };
            // Below zero where the water stands still and is clear of silt
            let white = if way != DVec3::ZERO && crate::basin::still(d) { -1.0 } else { white };
            // The last byte stays small, or the four together could be no number at all
            let b = |v: f64| (v / FLOW_MAX * 127.0).round().clamp(-127.0, 127.0) as i8 as u8;
            vertices.push(f32::from_bits(u32::from_le_bytes([b(way.x), b(way.y), b(way.z), (white * 63.0) as i8 as u8])));
        }
    }

    BuiltTileData {
        center,
        bound_radius: max_r2.sqrt(),
        vertices,
        has_sea: false,
    }
}

/// Build an Earth spherical ocean tile (skips all-land tiles completely!).
pub fn build_sea_tile(key: TileKey, res: usize) -> BuiltTileData {
    let radius = R_EARTH;
    let n = res;
    let nu = n + 2;
    let scale = 2.0 / ((1u64 << key.level) as f64);
    let u0 = -1.0 + (key.ix as f64) * scale;
    let v0 = -1.0 + (key.iy as f64) * scale;
    let u1 = u0 + scale;

    let center_dir = cube_to_sphere_dir(key.face, u0 + scale * 0.5, v0 + scale * 0.5);
    let center = center_dir.scale(radius);

    let pa = cube_to_sphere_dir(key.face, u0, v0);
    let pb = cube_to_sphere_dir(key.face, u1, v0);
    let edge = pa.dist(pb) * radius;
    let spacing = edge / ((n - 1) as f64);
    let one_level = (edge * edge) / (2.0 * ((n - 1) as f64) * ((n - 1) as f64) * radius);
    let skirt_depth = one_level * 20.0 + 18.0;

    let mut h_grid = vec![0.0f64; n * n];
    let mut d_grid = vec![DVec3::ZERO; n * n];
    let mut min_h = f64::INFINITY;

    for j in 0..n {
        let v = v0 + (scale * j as f64) / ((n - 1) as f64);
        for i in 0..n {
            let u = u0 + (scale * i as f64) / ((n - 1) as f64);
            let d = cube_to_sphere_dir(key.face, u, v);
            let h = terrain_height(d.x, d.y, d.z, spacing);
            if h < min_h {
                min_h = h;
            }
            h_grid[j * n + i] = h;
            d_grid[j * n + i] = d;
        }
    }

    // Entire tile is well inland -> don't even upload or draw a sea mesh!
    if min_h > (4.0 + spacing * 0.25).min(40.0) {
        return BuiltTileData {
            center,
            bound_radius: edge * 0.8,
            vertices: Vec::new(),
            has_sea: false,
        };
    }

    let river_w = 1.0 - crate::math::smoothstep(1400.0, 4200.0, spacing);
    let mut vertices = Vec::with_capacity(nu * nu * SEA_STRIDE_FLOATS);
    let mut max_r2 = 0.0f64;

    for j in 0..nu {
        for i in 0..nu {
            let skirt = i == 0 || j == 0 || i == nu - 1 || j == nu - 1;
            let ii = i.saturating_sub(1).min(n - 1);
            let jj = j.saturating_sub(1).min(n - 1);
            let idx = jj * n + ii;
            let d = d_grid[idx];
            // Signed: negative over land, so swash can run up the beach and thin out to a foam edge
            let depth = (-h_grid[idx]).max(-8.0);
            let r = if skirt { radius - skirt_depth } else { radius };
            let px = d.x * r - center.x;
            let py = d.y * r - center.y;
            let pz = d.z * r - center.z;
            let r2 = px * px + py * py + pz * pz;
            if r2 > max_r2 {
                max_r2 = r2;
            }
            vertices.push(px as f32);
            vertices.push(py as f32);
            vertices.push(pz as f32);
            vertices.push(d.x as f32);
            vertices.push(d.y as f32);
            vertices.push(d.z as f32);
            vertices.push(depth as f32);
            vertices.push(if river_w > 0.005 { (river_mouth(d.x, d.y, d.z, h_grid[idx]) * river_w) as f32 } else { 0.0 });
        }
    }

    BuiltTileData {
        center,
        bound_radius: max_r2.sqrt(),
        vertices,
        has_sea: true,
    }
}

/// Build a coarse global fallback sphere for the Moon (always guarantees a silhouette even at 384,400 km!).
pub fn build_moon_fallback_mesh(res_per_face: usize, inset: f64) -> (Vec<f32>, Vec<u16>) {
    let r_base = R_MOON;
    let res = res_per_face;
    let vpf = (res + 1) * (res + 1);
    let total = vpf * 6;
    let mut vertices = Vec::with_capacity(total * TERRAIN_STRIDE_FLOATS);
    let mut indices = Vec::with_capacity(res * res * 6 * 6);

    for f in 0..6u8 {
        let base = (f as usize * vpf) as u16;
        for j in 0..=res {
            let sv = -1.0 + (2.0 * j as f64) / (res as f64);
            for i in 0..=res {
                let su = -1.0 + (2.0 * i as f64) / (res as f64);
                let d = cube_to_sphere_dir(f, su, sv);
                let h = moon_height(d.x, d.y, d.z, 0.0);
                let r = r_base + h - inset;
                let col = moon_color(d.x, d.y, d.z, h, 0.0);
                let lat_rad = d.y.clamp(-1.0, 1.0).asin() as f32;
                vertices.push((d.x * r) as f32);
                vertices.push((d.y * r) as f32);
                vertices.push((d.z * r) as f32);
                vertices.push(d.x as f32);
                vertices.push(d.y as f32);
                vertices.push(d.z as f32);
                vertices.push(col[0]);
                vertices.push(col[1]);
                vertices.push(col[2]);
                vertices.push(h as f32);
                vertices.push(0.0);
                vertices.push(0.0);
                vertices.push(lat_rad);
                vertices.push(d.x as f32);
                vertices.push(d.y as f32);
                vertices.push(d.z as f32);
                vertices.push(1.0);
                // Zero morph deltas on global fallback sphere (4 + 3 + 3 floats), no ground cover and no water
                vertices.extend_from_slice(&[0.0f32; 15]);
            }
        }
        for j in 0..res {
            for i in 0..res {
                let a = base + (j * (res + 1) + i) as u16;
                let b = a + 1;
                let c = a + (res + 1) as u16;
                let d = c + 1;
                indices.push(a); indices.push(d); indices.push(c);
                indices.push(a); indices.push(b); indices.push(d);
            }
        }
    }
    (vertices, indices)
}
