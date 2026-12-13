//! CubeSphere tile geometry builder producing compact interleaved vertex buffers
//! + shared static 16-bit index buffers (zero JS allocations, single VBO per tile!).

use crate::math::DVec3;
use crate::moon::{moon_color, moon_height, MOON_MAX_ELEV, R_MOON};
use crate::terrain::{terrain_color, terrain_features, terrain_height, terrain_moisture, MAX_ELEV, R_EARTH};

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

/// Terrain / Moon interleaved vertex stride:
/// - loc 0: aPos (vec3)     offset 0
/// - loc 1: aNormal (vec3)  offset 3
/// - loc 2: aColor (vec3)   offset 6
/// - loc 3: aBiome (vec4)   offset 9  (elev_m, slope, moisture, lat_rad)
/// - loc 4: aFeature (vec4) offset 13 (river, canyon, urban, forest)
pub const TERRAIN_STRIDE_FLOATS: usize = 17;

/// Sea interleaved vertex stride:
/// - loc 0: aPos (vec3)     offset 0
/// - loc 1: aNormal (vec3)  offset 3
/// - loc 2: aDepth (float)  offset 6
pub const SEA_STRIDE_FLOATS: usize = 7;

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
                _ => terrain_height(d.x, d.y, d.z, spacing),
            };
            dir_lat[k] = d;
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

            let s_dir = if skirt {
                DVec3::new(
                    d.x - (d.x - center_dir.x) * 0.06,
                    d.y - (d.y - center_dir.y) * 0.06,
                    d.z - (d.z - center_dir.z) * 0.06,
                ).normalize()
            } else {
                d
            };

            let r = if skirt {
                radius + h - skirt_depth
            } else if kind == BodyKind::Earth && h < 0.0 && spacing > 4000.0 {
                // Sink coarse orbital seabed well below sea-mesh chord sagitta so seabed NEVER pokes through ocean!
                radius + h - (spacing * spacing / (2.5 * radius)).max(3500.0)
            } else {
                radius + h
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

            let (col, moist, ft) = match kind {
                BodyKind::Moon => {
                    // Store exact Moon-centered unit direction in aFeature.xyz for seamless orbital-to-surface crater shading!
                    (moon_color(d.x, d.y, d.z, h, slope), 0.0, [d.x as f32, d.y as f32, d.z as f32, 1.0])
                }
                _ => {
                    let m = terrain_moisture(d.x, d.y, d.z);
                    let c = terrain_color(d.x, d.y, d.z, h, slope, m);
                    // Coarse orbital tiles (spacing > 4 km) skip fine river/forest feature noise -> 4x faster builds!
                    let f = if !skirt && h > 0.5 && spacing < 4500.0 {
                        let tf = terrain_features(d.x, d.y, d.z, h, slope, m);
                        [tf.river as f32, tf.canyon as f32, tf.urban as f32, tf.forest as f32]
                    } else {
                        [0.0f32; 4]
                    };
                    (c, m, f)
                }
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
    if min_h > 40.0 {
        return BuiltTileData {
            center,
            bound_radius: edge * 0.8,
            vertices: Vec::new(),
            has_sea: false,
        };
    }

    let mut vertices = Vec::with_capacity(nu * nu * SEA_STRIDE_FLOATS);
    let mut max_r2 = 0.0f64;

    for j in 0..nu {
        for i in 0..nu {
            let skirt = i == 0 || j == 0 || i == nu - 1 || j == nu - 1;
            let ii = i.saturating_sub(1).min(n - 1);
            let jj = j.saturating_sub(1).min(n - 1);
            let idx = jj * n + ii;
            let d = d_grid[idx];
            let depth = (-h_grid[idx]).max(0.0);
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
