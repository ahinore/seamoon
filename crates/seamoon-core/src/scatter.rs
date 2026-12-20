//! Procedural Batched Scatter Generator (Forest-only 3D Trees & 3D Procedural Cities)
//! + 2D Surface Topographic / Nearest-City Map Sampler in pure Rust.

use crate::math::DVec3;
use crate::noise::hash3a;
use crate::terrain::{terrain_features, terrain_height, terrain_moisture, R_EARTH};
use crate::tiles::{cube_to_sphere_dir, TileKey};

/// Per-instance GPU payload: 8 floats (32 bytes)
/// [local_x, local_y, local_z, scale_xz, scale_y, rot_y, seed, kind]
pub const INSTANCE_STRIDE_FLOATS: usize = 8;

#[derive(Default)]
pub struct TileScatter {
    pub trees: Vec<f32>,
    pub buildings: Vec<f32>,
    pub tree_count: usize,
    pub building_count: usize,
}

/// Canonical CubeSphere level for world-locked tree & building scatter (~1.22 km cells).
/// Anchoring scatter to a single fixed level guarantees trees NEVER pop, jump, or vanish
/// as the terrain QuadTree refines across levels 12 -> 13 -> 14 -> 15 -> 16!
pub const SCATTER_LEVEL: u8 = 13;

/// Generate forest-only 3D trees and 3D procedural city towers for a canonical `SCATTER_LEVEL` cell.
/// Positions are stored relative to `cell_center` (double-precision subtraction -> zero float32 jitter!).
pub fn build_tile_scatter(key: TileKey, mobile: bool) -> (DVec3, TileScatter) {
    let mut out = TileScatter::default();
    let scale = 2.0 / ((1u64 << key.level) as f64);
    let u0 = -1.0 + (key.ix as f64) * scale;
    let v0 = -1.0 + (key.iy as f64) * scale;

    let cd = cube_to_sphere_dir(key.face, u0 + scale * 0.5, v0 + scale * 0.5);
    let cell_center = cd.scale(R_EARTH);

    // Quick center check to skip deep ocean / high snow-only peaks immediately
    let ch = terrain_height(cd.x, cd.y, cd.z, 0.0);
    if ch < -180.0 || ch > 3200.0 {
        return (cell_center, out);
    }

    let grid_n: usize = if mobile { 12 } else { 16 };
    let cell_u = scale / (grid_n as f64);
    let seed_base = ((key.face as i32) * 73856093) ^ ((key.level as i32) * 19349663)
        ^ ((key.ix as i32).wrapping_mul(83492791)) ^ ((key.iy as i32).wrapping_mul(297121507));

    for gy in 0..grid_n {
        for gx in 0..grid_n {
            let jx = hash3a(gx as i32, gy as i32, key.level as i32, seed_base + 11);
            let jy = hash3a(gx as i32, gy as i32, key.level as i32, seed_base + 23);
            let u = u0 + (gx as f64 + 0.15 + 0.70 * jx) * cell_u;
            let v = v0 + (gy as f64 + 0.15 + 0.70 * jy) * cell_u;
            let d = cube_to_sphere_dir(key.face, u, v);
            let h = terrain_height(d.x, d.y, d.z, 0.0);
            if h < 3.0 || h > 2900.0 {
                continue;
            }

            // Finite-difference slope estimate (~25 m step)
            let eps = 25.0 / R_EARTH;
            let t1 = if d.y.abs() < 0.9 { DVec3::Y.cross(d).normalize() } else { DVec3::X.cross(d).normalize() };
            let t2 = d.cross(t1).normalize();
            let d1 = d.add(t1.scale(eps)).normalize();
            let d2 = d.add(t2.scale(eps)).normalize();
            let h1 = terrain_height(d1.x, d1.y, d1.z, 0.0);
            let h2 = terrain_height(d2.x, d2.y, d2.z, 0.0);
            let slope = (h1 - h).abs().max((h2 - h).abs()) / 25.0;

            let m = terrain_moisture(d.x, d.y, d.z);
            let feat = terrain_features(d.x, d.y, d.z, h, slope, m);

            let h_pick = hash3a(gx as i32, gy as i32, key.level as i32, seed_base + 37);
            let h_sz = hash3a(gx as i32, gy as i32, key.level as i32, seed_base + 53);
            let rot = hash3a(gx as i32, gy as i32, key.level as i32, seed_base + 71) * std::f64::consts::TAU;

            let world_p = d.scale(R_EARTH + h);
            let rel = world_p.sub(cell_center);

            // 1. Procedural 3D City Buildings (street-grid blocks with open avenues + dramatic skyline!)
            if feat.urban > 0.14 && slope < 0.24 {
                let sub_n: usize = if mobile { 1 } else { 2 };
                for sy in 0..sub_n {
                    for sx in 0..sub_n {
                        // Carve clean orthogonal avenues & cross-streets every 3rd block so sunlit roads stay visible!
                        if sub_n == 2 && ((gx % 3 == 0 && sx == 0) || (gy % 3 == 0 && sy == 0)) {
                            continue;
                        }
                        let sub_seed = seed_base + 101 * (sx as i32) + 211 * (sy as i32);
                        let hp = hash3a(gx as i32, gy as i32, key.level as i32, sub_seed + 37);
                        let density_gate = (0.30 + feat.urban * 0.65).min(0.88);
                        if hp > density_gate {
                            continue;
                        }
                        let sjx = hash3a(gx as i32, gy as i32, key.level as i32, sub_seed + 13);
                        let sjy = hash3a(gx as i32, gy as i32, key.level as i32, sub_seed + 29);
                        let su = u0 + (gx as f64 + (sx as f64 + 0.22 + 0.56 * sjx) / (sub_n as f64)) * cell_u;
                        let sv = v0 + (gy as f64 + (sy as f64 + 0.22 + 0.56 * sjy) / (sub_n as f64)) * cell_u;
                        let sd = cube_to_sphere_dir(key.face, su, sv);
                        let sh = terrain_height(sd.x, sd.y, sd.z, 0.0);
                        if sh < 3.0 || sh > 520.0 {
                            continue;
                        }
                        let s_sz = hash3a(gx as i32, gy as i32, key.level as i32, sub_seed + 53);
                        let s_var = hash3a(gx as i32, gy as i32, key.level as i32, sub_seed + 79);
                        let is_landmark = feat.urban > 0.62 && s_var > 0.86;
                        let is_core = is_landmark || feat.urban > 0.52 || (feat.urban > 0.34 && s_var > 0.62);
                        let width = if is_landmark {
                            22.0 + 14.0 * s_sz
                        } else if is_core {
                            14.0 + 16.0 * s_sz
                        } else {
                            10.0 + 13.0 * s_sz
                        };
                        let height = if is_landmark {
                            135.0 + 115.0 * s_sz
                        } else if is_core {
                            32.0 + 95.0 * ((feat.urban - 0.30) / 0.70).clamp(0.0, 1.0) * (0.25 + 0.75 * s_var * s_var)
                        } else {
                            9.0 + 24.0 * feat.urban * (0.40 + 0.60 * s_var)
                        };
                        let q_rot = ((s_var * 4.0).floor() as f64) * std::f64::consts::FRAC_PI_2
                            + if is_core { 0.0 } else { (sjx - 0.5) * 0.14 };
                        let swp = sd.scale(R_EARTH + sh);
                        let srel = swp.sub(cell_center);
                        out.buildings.extend_from_slice(&[
                            srel.x as f32, srel.y as f32, srel.z as f32,
                            width as f32, height as f32, q_rot as f32,
                            s_sz as f32, if is_core { 1.0 } else { 0.0 },
                        ]);
                        out.building_count += 1;
                    }
                }
                continue;
            }

            // 2. Strict Forest-Only 3D Trees (NEVER in open meadows, deserts, or cities!)
            if feat.forest > 0.22 && feat.urban < 0.14 && h_pick < feat.forest * 0.95 {
                let lat = d.y.abs();
                let is_conifer = lat > 0.48 || h > 680.0;
                let trunk_h = 11.0 + 18.0 * h_sz;
                let crown_w = if is_conifer { trunk_h * 0.46 } else { trunk_h * 0.68 };
                out.trees.extend_from_slice(&[
                    rel.x as f32, rel.y as f32, rel.z as f32,
                    crown_w as f32, trunk_h as f32, rot as f32,
                    h_sz as f32, if is_conifer { 1.0 } else { 0.0 },
                ]);
                out.tree_count += 1;
            }
        }
    }

    (cell_center, out)
}

/// Build organic multi-tiered procedural woodland tree mesh (interleaved pos3 + norm3 + colorPart1).
/// `colorPart`: 0.0 = furrowed bark trunk, 0.55..1.0 = inner shaded boughs -> outer sunlit foliage tips!
pub fn build_tree_unit_mesh() -> (Vec<f32>, Vec<u16>) {
    let mut v: Vec<f32> = Vec::new();
    let mut idx: Vec<u16> = Vec::new();

    let push_v = |v: &mut Vec<f32>, x: f32, y: f32, z: f32, nx: f32, ny: f32, nz: f32, part: f32| -> u16 {
        let id = (v.len() / 7) as u16;
        v.extend_from_slice(&[x, y, z, nx, ny, nz, part]);
        id
    };

    // Tapered organic trunk with root flare (6-sided, 2 segments, y=-0.10..0.68)
    let t_segs = 6usize;
    let trunk_rings = [(-0.10f32, 0.135f32), (0.24, 0.082), (0.68, 0.032)];
    for r_idx in 0..(trunk_rings.len() - 1) {
        let (y0, r0) = trunk_rings[r_idx];
        let (y1, r1) = trunk_rings[r_idx + 1];
        let base = (v.len() / 7) as u16;
        for i in 0..t_segs {
            let a = (i as f32) * std::f32::consts::TAU / (t_segs as f32);
            let (sa, ca) = a.sin_cos();
            push_v(&mut v, ca * r0, y0, sa * r0, ca, 0.08, sa, 0.0);
            push_v(&mut v, ca * r1, y1, sa * r1, ca, 0.08, sa, 0.0);
        }
        for i in 0..t_segs {
            let n = (i + 1) % t_segs;
            let a = base + (i * 2) as u16;
            let b = base + (i * 2 + 1) as u16;
            let c = base + (n * 2) as u16;
            let d = base + (n * 2 + 1) as u16;
            idx.extend_from_slice(&[a, c, b, b, c, d]);
        }
    }

    // 5 staggered, organically jagged drooping bough whorls (breaks up geometric cone silhouette!)
    // (y_outer_droop, y_top_apex, outer_rad, twist_rad, droop_amount)
    let tiers = [
        (0.21f32, 0.46f32, 0.56f32, 0.15f32, 0.055f32),
        (0.35,    0.61,    0.50,    0.82,    0.048),
        (0.50,    0.75,    0.42,    1.54,    0.040),
        (0.65,    0.89,    0.32,    2.21,    0.032),
        (0.80,    1.05,    0.20,    2.95,    0.022),
    ];
    let n_ring = 12usize; // alternating outer bough tips & tucked inner notches -> rich jagged silhouette!
    for (ti, &(yb, yt, rad, twist, droop)) in tiers.iter().enumerate() {
        let apex = push_v(&mut v, 0.0, yt, 0.0, 0.0, 1.0, 0.0, 1.0);
        let under = push_v(&mut v, 0.0, yb + 0.06, 0.0, 0.0, -0.85, 0.0, 0.58);
        let ring = (v.len() / 7) as u16;
        for i in 0..n_ring {
            let a = (i as f32) * std::f32::consts::TAU / (n_ring as f32) + twist;
            let (sa, ca) = a.sin_cos();
            let is_tip = (i & 1) == 0;
            // Deterministic per-branch organic asymmetry
            let asym = 0.88 + 0.24 * (((i * 7 + ti * 13) as f32) * 1.37).sin().abs();
            let r = if is_tip { rad * asym } else { rad * 0.62 * asym };
            let y = if is_tip { yb - droop * asym } else { yb + 0.045 };
            let part = if is_tip { 1.0 } else { 0.72 };
            let ny = if is_tip { 0.42 } else { 0.62 };
            let nx = ca * 0.88;
            let nz = sa * 0.88;
            let nlen = (nx * nx + ny * ny + nz * nz).sqrt();
            push_v(&mut v, ca * r, y, sa * r, nx / nlen, ny / nlen, nz / nlen, part);
        }
        for i in 0..n_ring {
            let n = (i + 1) % n_ring;
            // Upper sunlit bough canopy + shaded underside canopy
            idx.extend_from_slice(&[ring + i as u16, ring + n as u16, apex]);
            idx.extend_from_slice(&[ring + n as u16, ring + i as u16, under]);
        }
    }
    (v, idx)
}

/// Build unit 3D architectural building mesh (main tower + rooftop mechanical penthouse, y=-0.22..1.08, xz in [-0.5, 0.5]).
/// Strictly CCW outward-facing winding in right-handed (east, up, south) space!
/// `part`: 0.0 = facade walls (procedural lit windows!), 1.0 = roof slab, 2.0 = rooftop mechanical penthouse.
pub fn build_building_unit_mesh() -> (Vec<f32>, Vec<u16>) {
    let mut v: Vec<f32> = Vec::new();
    let mut idx: Vec<u16> = Vec::new();

    let mut add_quad = |p0: [f32; 3], p1: [f32; 3], p2: [f32; 3], p3: [f32; 3], n: [f32; 3], part: f32| {
        let base = (v.len() / 7) as u16;
        for p in [p0, p1, p2, p3] {
            v.extend_from_slice(&[p[0], p[1], p[2], n[0], n[1], n[2], part]);
        }
        idx.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    };

    let y0 = -0.22; // sink foundation cleanly into slopes so zero floating corners!
    let y1 = 1.0;
    let s = 0.5;
    // Main tower: 4 CCW outward-facing facade walls + roof
    add_quad([-s, y0,  s], [ s, y0,  s], [ s, y1,  s], [-s, y1,  s], [ 0.0, 0.0,  1.0], 0.0);
    add_quad([ s, y0, -s], [-s, y0, -s], [-s, y1, -s], [ s, y1, -s], [ 0.0, 0.0, -1.0], 0.0);
    add_quad([ s, y0,  s], [ s, y0, -s], [ s, y1, -s], [ s, y1,  s], [ 1.0, 0.0,  0.0], 0.0);
    add_quad([-s, y0, -s], [-s, y0,  s], [-s, y1,  s], [-s, y1, -s], [-1.0, 0.0,  0.0], 0.0);
    add_quad([-s, y1,  s], [ s, y1,  s], [ s, y1, -s], [-s, y1, -s], [ 0.0, 1.0,  0.0], 1.0);

    // Rooftop mechanical penthouse / architectural crown (inset 0.28, height +0.08)
    let ps = 0.26;
    let py1 = 1.08;
    add_quad([-ps, y1,  ps], [ ps, y1,  ps], [ ps, py1,  ps], [-ps, py1,  ps], [ 0.0, 0.0,  1.0], 2.0);
    add_quad([ ps, y1, -ps], [-ps, y1, -ps], [-ps, py1, -ps], [ ps, py1, -ps], [ 0.0, 0.0, -1.0], 2.0);
    add_quad([ ps, y1,  ps], [ ps, y1, -ps], [ ps, py1, -ps], [ ps, py1,  ps], [ 1.0, 0.0,  0.0], 2.0);
    add_quad([-ps, y1, -ps], [-ps, y1,  ps], [-ps, py1,  ps], [-ps, py1, -ps], [-1.0, 0.0,  0.0], 2.0);
    add_quad([-ps, py1,  ps], [ ps, py1,  ps], [ ps, py1, -ps], [-ps, py1, -ps], [ 0.0, 1.0,  0.0], 1.0);

    (v, idx)
}

/// Fast lightweight 2D surface topographic map sampler around `cam_abs` (for thin TS 2D NavMap overlay).
/// Uses fast coarse elevation + direct urban/forest masks (~10x faster than full per-pixel river/canyon eval!).
pub fn sample_surface_map_rgba(cam_abs: DVec3, radius_m: f64, grid: usize) -> (Vec<u8>, f32, f32, f32) {
    use crate::math::smoothstep;
    use crate::noise::grad_fbm3;
    use crate::terrain::SEED;

    let up = cam_abs.normalize();
    let ref_a = if up.y.abs() < 0.96 { DVec3::Y } else { DVec3::X };
    let east = ref_a.cross(up).normalize();
    let north = up.cross(east).normalize();

    let mut rgba = vec![0u8; grid * grid * 4];
    let mut best_city_dist = f64::INFINITY;
    let mut best_dx = 0.0f64;
    let mut best_dz = 0.0f64;
    let map_spacing = (radius_m * 2.0) / (grid.max(1) as f64);

    for py in 0..grid {
        let ny = 1.0 - 2.0 * (py as f64 + 0.5) / (grid as f64);
        for px in 0..grid {
            let nx = 2.0 * (px as f64 + 0.5) / (grid as f64) - 1.0;
            let dx_m = nx * radius_m;
            let dz_m = ny * radius_m;
            let d = up.scale(R_EARTH).add(east.scale(dx_m)).add(north.scale(dz_m)).normalize();
            let h = terrain_height(d.x, d.y, d.z, map_spacing);

            let (r, g, b): (f32, f32, f32) = if h <= 0.0 {
                let t = ((-h) / 2000.0).clamp(0.0, 1.0) as f32;
                (0.06 * (1.0 - t) + 0.02 * t, 0.24 * (1.0 - t) + 0.09 * t, 0.44 * (1.0 - t) + 0.22 * t)
            } else {
                let m = terrain_moisture(d.x, d.y, d.z);
                let lat_norm = d.y.clamp(-1.0, 1.0).asin().abs() / (std::f64::consts::PI * 0.5);
                // Exact urban pocket check matching `terrain_features` + `build_tile_scatter` (incl. slope check!)
                let mut is_city = false;
                if h >= 3.0 && h < 480.0 && lat_norm < 0.70 && m > -0.40 {
                    let reg = grad_fbm3(d.x * 22.0, d.y * 22.0, d.z * 22.0, SEED + 911, 3, 0.0, 0.0);
                    let blob = grad_fbm3(d.x * 175.0, d.y * 175.0, d.z * 175.0, SEED + 929, 3, 0.0, 0.0);
                    let coast_b = 0.24 * (1.0 - smoothstep(6.0, 95.0, h));
                    let raw_m = reg * 0.45 + blob * 0.55 + coast_b;
                    if raw_m > 0.26 {
                        let d_e = up.scale(R_EARTH).add(east.scale(dx_m + 35.0)).add(north.scale(dz_m)).normalize();
                        let d_n = up.scale(R_EARTH).add(east.scale(dx_m)).add(north.scale(dz_m + 35.0)).normalize();
                        let h_e = terrain_height(d_e.x, d_e.y, d_e.z, map_spacing);
                        let h_n = terrain_height(d_n.x, d_n.y, d_n.z, map_spacing);
                        let sl = (h_e - h).abs().max((h_n - h).abs()) / 35.0;
                        let hab_lat = 1.0 - smoothstep(0.56, 0.72, lat_norm);
                        let hab_sl = 1.0 - smoothstep(0.08, 0.20, sl);
                        let hab_el = smoothstep(3.0, 8.0, h) * (1.0 - smoothstep(260.0, 520.0, h));
                        let urb = smoothstep(0.18, 0.52, raw_m) * hab_lat * hab_sl * hab_el;
                        if urb > 0.16 && sl < 0.20 {
                            is_city = true;
                            let dist = (dx_m * dx_m + dz_m * dz_m).sqrt();
                            if dist < best_city_dist {
                                best_city_dist = dist;
                                best_dx = dx_m;
                                best_dz = dz_m;
                            }
                        }
                    }
                }
                if is_city {
                    (0.95, 0.72, 0.24)
                } else if h > 2200.0 {
                    (0.86, 0.88, 0.92)
                } else if m > 0.04 && h < 1400.0 {
                    (0.14, 0.38, 0.16)
                } else {
                    let t = (h / 1800.0).clamp(0.0, 1.0) as f32;
                    (0.30 + 0.40 * t, 0.48 + 0.14 * t, 0.22 + 0.16 * t)
                }
            };

            let off = (py * grid + px) * 4;
            rgba[off] = (r.clamp(0.0, 1.0) * 255.0) as u8;
            rgba[off + 1] = (g.clamp(0.0, 1.0) * 255.0) as u8;
            rgba[off + 2] = (b.clamp(0.0, 1.0) * 255.0) as u8;
            rgba[off + 3] = 255;
        }
    }

    if best_city_dist.is_finite() {
        (rgba, (best_dx * 0.001) as f32, (best_dz * 0.001) as f32, (best_city_dist * 0.001) as f32)
    } else {
        (rgba, 0.0, 0.0, -1.0)
    }
}
