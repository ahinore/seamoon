//! Procedural Voxel Architecture Generator & Regional Urban Style System.
//!
//! Builds 12 diverse, face-culled 3D voxel building archetypes with baked per-vertex voxel
//! ambient occlusion (contact shadows under eaves, balconies, setbacks & window recesses!)
//! spanning 4 real-world urban planning zones:
//! - Commercial Core (CBD): stepped setback skyscrapers, podium glass towers, corner arcades
//! - Commercial Strip: street-front shophouses/machiya with awnings, civic market halls
//! - Residential: pitched-roof family homes, courtyard villas, walk-up apartments, regional homes
//! - Industrial: sawtooth-roof factories with smokestacks, logistics warehouses, silo plants
//!
//! Styled dynamically across 6 regional architectural traditions determined by latitude,
//! longitude, elevation, and climate moisture.

/// Interleaved voxel vertex stride: `pos3 + norm3 + matId1 + voxelAo1 = 8` floats (32 bytes).
pub const VOXEL_VERTEX_STRIDE: usize = 8;

/// Total number of distinct procedural voxel building archetypes.
pub const NUM_VOXEL_ARCHETYPES: usize = 32;
/// Archetypes `0..12` have a walk-in hero mesh of their own; `12..16` are cyberpunk megastructures.
/// `16..24` are the monuments of the eight cultures, `24..32` the roofs they put on other buildings (see `regional`).
pub const FIRST_MONUMENT: usize = 16;
pub const FIRST_CROWN: usize = 24;
/// From here on to the crowns only the ground floor is hollow: the tower of voxels stands on top of it.
pub const FIRST_TOWER: usize = 12;
pub const NUM_ENTERABLE_ARCHETYPES: usize = FIRST_CROWN;

/// Voxel material IDs (stored as `0.0..6.0` in vertex attribute `aMatAo.x`).
#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum VoxelMat {
    Empty = 0,
    Foundation = 1, // encoded as 0.0
    WallPrimary = 2, // encoded as 1.0
    WallAccent = 3,  // encoded as 2.0
    Window = 4,      // encoded as 3.0
    Roof = 5,        // encoded as 4.0
    Trim = 6,        // encoded as 5.0 (awnings, signage, shutters, eaves)
    MetalStack = 7,  // encoded as 6.0 (smokestacks, silos, spires, HVAC)
}

impl VoxelMat {
    #[inline]
    fn shader_id(self) -> f32 {
        match self {
            VoxelMat::Empty => -1.0,
            VoxelMat::Foundation => 0.0,
            VoxelMat::WallPrimary => 1.0,
            VoxelMat::WallAccent => 2.0,
            VoxelMat::Window => 3.0,
            VoxelMat::Roof => 4.0,
            VoxelMat::Trim => 5.0,
            VoxelMat::MetalStack => 6.0,
        }
    }
}

/// Functional urban planning zones.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UrbanZone {
    CommercialCore = 0,  // CBD high-rises & landmarks
    CommercialStrip = 1, // Arterial shopping streets, shophouses, civic markets
    Residential = 2,     // Houses, villas, apartments & neighborhood parks
    Industrial = 3,      // Factories, warehouses, silos on outer edge / river transport
}

/// 6 Regional architectural themes parameterized by `(lat_deg, lon_deg, elev_m, moisture)`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegionStyle {
    AlpineHighland = 0, // Steep timber/plaster chalets, slate/snow-dusted roofs (elev > 280m)
    Nordic = 1,         // Falu red / ochre / coastal-blue timber walls, steep dark roofs (|lat| > 52)
    AridOasis = 2,      // Sandstone / ochre adobe, flat terraced roofs, courtyards (dry mid/low lat)
    EastAsian = 3,      // White plaster, dark cedar beams, blue-grey kawara eaves (lon 95..155, lat 15..50)
    Mediterranean = 4,  // Cream/pastel stucco, vivid terracotta roofs, colonnades (|lat| < 36)
    TemperateMetro = 5, // Classic red brick, limestone, modern glass & steel (default mid-latitudes)
    CyberNeon = 6,      // Dark steel, neon and stacked megastructures (every City & Metropolis)
}

/// Classify regional architectural style from geographic coordinates, elevation, and moisture.
pub fn classify_region_style(lat_deg: f64, lon_deg: f64, elev_m: f64, moisture: f64) -> RegionStyle {
    let abs_lat = lat_deg.abs();
    if elev_m > 340.0 {
        RegionStyle::AlpineHighland
    } else if abs_lat > 52.0 {
        RegionStyle::Nordic
    } else if moisture < -0.10 && abs_lat < 42.0 {
        RegionStyle::AridOasis
    } else if (65.0..=165.0).contains(&lon_deg) && (16.0..=52.0).contains(&abs_lat) {
        RegionStyle::EastAsian
    } else if abs_lat < 36.0 {
        RegionStyle::Mediterranean
    } else {
        RegionStyle::TemperateMetro
    }
}

/// Choose a diverse voxel building archetype + natural dimensions `(width_m, height_m)`
/// based on UrbanZone, RegionStyle, local urban intensity, and per-lot randoms.
pub fn pick_voxel_building(
    zone: UrbanZone,
    style: RegionStyle,
    urban: f64,
    r_type: f64,
    r_size: f64,
) -> (usize, f64, f64) {
    match zone {
        UrbanZone::CommercialCore => {
            // Dense CBD skyline: stepped stone skyscrapers, sleek glass curtain-wall towers, department arcades & landmarks!
            let u_norm = ((urban - 0.32) / 0.58).clamp(0.0, 1.0);
            if r_type < 0.30 {
                // 0: Stepped Setback Classic Skyscraper (signature downtown peaks)
                let w = 20.0 + 11.0 * r_size;
                let h = 44.0 + 88.0 * (0.28 + 0.72 * u_norm) * (0.48 + 0.52 * r_size * r_size);
                (0, w, h)
            } else if r_type < 0.64 {
                // 1: Sleek Glass Curtain-Wall Office Tower
                let w = 21.0 + 11.0 * r_size;
                let h = 36.0 + 74.0 * (0.28 + 0.72 * u_norm) * (0.48 + 0.52 * r_size);
                (1, w, h)
            } else if r_type < 0.88 {
                // 2: Mid-Rise Department Store / Commercial Office Block
                let w = 20.0 + 9.0 * r_size;
                let h = 22.0 + 22.0 * r_size;
                (2, w, h)
            } else {
                // 4: Civic / Market Hall Landmark
                let w = 23.0 + 8.0 * r_size;
                let h = 18.0 + 10.0 * r_size;
                (4, w, h)
            }
        }
        UrbanZone::CommercialStrip => {
            if r_type < 0.14 {
                // 1: Boutique Mid-Rise Glass Office
                let w = 17.0 + 7.0 * r_size;
                let h = 20.0 + 16.0 * r_size;
                (1, w, h)
            } else if r_type < 0.44 {
                // 2: Mid-Rise Department Store / Commercial Arcade
                let w = 18.0 + 8.0 * r_size;
                let h = 16.0 + 16.0 * r_size;
                (2, w, h)
            } else if r_type < 0.82 {
                // 3: High-Street Shophouse / Café / Retail Storefront
                let w = 14.0 + 6.5 * r_size;
                let h = 10.5 + 8.5 * r_size;
                (3, w, h)
            } else {
                // 4: Civic / Market Hall Pavilion
                let w = 21.0 + 9.0 * r_size;
                let h = 14.5 + 9.5 * r_size;
                (4, w, h)
            }
        }
        UrbanZone::Residential => {
            // Regional architectural weighting for residential neighborhoods!
            match style {
                RegionStyle::EastAsian | RegionStyle::AlpineHighland => {
                    if r_type < 0.38 {
                        // 8: Regional Layered-Eave Home / Alpine Chalet
                        (8, 13.0 + 6.0 * r_size, 10.5 + 6.5 * r_size)
                    } else if r_type < 0.66 {
                        // 5: Pitched-Roof Family House
                        (5, 11.5 + 5.5 * r_size, 9.0 + 5.0 * r_size)
                    } else if r_type < 0.84 {
                        // 6: Courtyard Residence
                        (6, 14.0 + 6.0 * r_size, 8.5 + 4.5 * r_size)
                    } else {
                        // 7: Low-Rise Apartment
                        (7, 16.0 + 7.0 * r_size, 15.0 + 11.0 * r_size)
                    }
                }
                RegionStyle::AridOasis | RegionStyle::Mediterranean => {
                    if r_type < 0.44 {
                        // 6: Courtyard Villa
                        (6, 14.0 + 6.5 * r_size, 8.5 + 4.5 * r_size)
                    } else if r_type < 0.70 {
                        // 8: Terraced Regional House
                        (8, 13.0 + 6.0 * r_size, 10.0 + 6.0 * r_size)
                    } else if r_type < 0.88 {
                        // 7: Walk-up Apartment
                        (7, 16.0 + 6.5 * r_size, 14.0 + 10.0 * r_size)
                    } else {
                        // 5: Gabled House
                        (5, 11.5 + 5.0 * r_size, 9.0 + 4.5 * r_size)
                    }
                }
                RegionStyle::Nordic | RegionStyle::TemperateMetro | RegionStyle::CyberNeon => {
                    if r_type < 0.44 {
                        // 5: Classic Pitched-Roof Family House
                        (5, 11.5 + 5.5 * r_size, 9.0 + 5.0 * r_size)
                    } else if r_type < 0.68 {
                        // 7: Low-Rise Apartment Block
                        (7, 16.5 + 7.5 * r_size, 15.0 + 12.0 * r_size)
                    } else if r_type < 0.86 {
                        // 6: Courtyard Villa
                        (6, 13.5 + 6.0 * r_size, 8.5 + 4.5 * r_size)
                    } else {
                        // 8: Regional Gabled Home
                        (8, 13.0 + 6.0 * r_size, 11.0 + 6.0 * r_size)
                    }
                }
            }
        }
        UrbanZone::Industrial => {
            if r_type < 0.42 {
                // 9: Sawtooth-Roof Factory + Smokestack
                (9, 26.0 + 12.0 * r_size, 17.0 + 10.0 * r_size)
            } else if r_type < 0.78 {
                // 10: Wide Logistics Warehouse
                (10, 28.0 + 14.0 * r_size, 11.0 + 6.5 * r_size)
            } else {
                        // 11: Twin Silo & Industrial Plant
                (11, 22.0 + 10.0 * r_size, 20.0 + 14.0 * r_size)
            }
        }
    }
}

/// Cyberpunk massing: `(archetype, width_m, height_m)`. Heights are deliberately heavy-tailed so a few
/// supertalls punch out of a dense mid-rise carpet instead of forming a flat-topped skyline.
pub fn pick_cyber_building(zone: UrbanZone, inner: bool, metropolis: bool, urban: f64, r_type: f64, r_size: f64) -> (usize, f64, f64) {
    let u = ((urban - 0.30) / 0.60).clamp(0.0, 1.0);
    let tier = if metropolis { 1.0 } else { 0.72 } * (0.70 + 0.30 * u);
    let tail = r_size * r_size * r_size;
    match zone {
        UrbanZone::CommercialCore => match r_type {
            t if t < 0.17 => (12, 25.0 + 9.0 * r_size, (130.0 + 190.0 * tail) * tier),
            t if t < 0.30 => (0, 20.0 + 9.0 * r_size, (80.0 + 120.0 * tail) * tier),
            t if t < 0.52 => (1, 18.0 + 9.0 * r_size, (62.0 + 130.0 * tail) * tier),
            t if t < 0.62 => (14, 27.0 + 8.0 * r_size, (95.0 + 95.0 * tail) * tier),
            t if t < 0.84 => (13, 15.0 + 8.0 * r_size, (44.0 + 46.0 * r_size) * tier),
            t if t < 0.92 => (15, 30.0 + 9.0 * r_size, (58.0 + 46.0 * r_size) * tier),
            _ => (2, 18.0 + 8.0 * r_size, 24.0 + 22.0 * r_size),
        },
        UrbanZone::CommercialStrip => match r_type {
            t if t < 0.46 => (13, 13.0 + 7.0 * r_size, (30.0 + 40.0 * r_size) * tier),
            t if t < 0.62 => (1, 16.0 + 7.0 * r_size, (38.0 + 62.0 * tail) * tier),
            t if t < 0.80 => (3, 12.0 + 5.0 * r_size, 11.0 + 9.0 * r_size),
            t if t < 0.94 => (2, 16.0 + 7.0 * r_size, 18.0 + 18.0 * r_size),
            _ => (15, 26.0 + 8.0 * r_size, (44.0 + 26.0 * r_size) * tier),
        },
        UrbanZone::Residential => match r_type {
            t if t < 0.55 => (13, 12.0 + 7.0 * r_size, (if inner { 26.0 } else { 17.0 } + 24.0 * r_size) * tier),
            t if t < 0.82 => (7, 15.0 + 7.0 * r_size, 15.0 + if inner { 22.0 } else { 11.0 } * r_size),
            _ => (3, 11.5 + 4.5 * r_size, 10.0 + 6.0 * r_size),
        },
        UrbanZone::Industrial => pick_voxel_building(zone, RegionStyle::CyberNeon, urban, r_type, r_size),
    }
}

/// Compact 3D integer voxel grid with face-culling mesher & baked vertex ambient occlusion.
struct VoxelGrid {
    nx: usize,
    ny: usize,
    nz: usize,
    cells: Vec<VoxelMat>,
}

impl VoxelGrid {
    fn new(nx: usize, ny: usize, nz: usize) -> Self {
        Self {
            nx,
            ny,
            nz,
            cells: vec![VoxelMat::Empty; nx * ny * nz],
        }
    }

    #[inline]
    fn idx(&self, x: usize, y: usize, z: usize) -> usize {
        (y * self.nz + z) * self.nx + x
    }

    #[inline]
    fn get(&self, x: i32, y: i32, z: i32) -> VoxelMat {
        if x < 0 || y < 0 || z < 0
            || (x as usize) >= self.nx
            || (y as usize) >= self.ny
            || (z as usize) >= self.nz
        {
            VoxelMat::Empty
        } else {
            self.cells[self.idx(x as usize, y as usize, z as usize)]
        }
    }

    #[inline]
    fn is_solid(&self, x: i32, y: i32, z: i32) -> bool {
        self.get(x, y, z) != VoxelMat::Empty
    }

    #[inline]
    fn set(&mut self, x: usize, y: usize, z: usize, m: VoxelMat) {
        if x < self.nx && y < self.ny && z < self.nz {
            let i = self.idx(x, y, z);
            self.cells[i] = m;
        }
    }

    fn fill(&mut self, x0: usize, y0: usize, z0: usize, x1: usize, y1: usize, z1: usize, m: VoxelMat) {
        let xe = x1.min(self.nx);
        let ye = y1.min(self.ny);
        let ze = z1.min(self.nz);
        for y in y0..ye {
            for z in z0..ze {
                for x in x0..xe {
                    self.set(x, y, z, m);
                }
            }
        }
    }

    /// Fill a hollow-interior building box with primary walls, corner accents, and window bays!
    #[allow(clippy::too_many_arguments)]
    fn fill_story_box(
        &mut self,
        x0: usize,
        y0: usize,
        z0: usize,
        x1: usize,
        y1: usize,
        z1: usize,
        wall: VoxelMat,
        accent: VoxelMat,
        win_stride_x: usize,
        win_stride_y: usize,
        win_y_off: usize,
    ) {
        self.fill(x0, y0, z0, x1, y1, z1, wall);
        for y in y0..y1 {
            let is_win_y = win_stride_y > 0 && y >= y0 + win_y_off && ((y - y0 - win_y_off) % win_stride_y == 0);
            for z in z0..z1 {
                for x in x0..x1 {
                    let on_x = x == x0 || x + 1 == x1;
                    let on_z = z == z0 || z + 1 == z1;
                    if on_x && on_z {
                        self.set(x, y, z, accent);
                    } else if is_win_y && (on_x || on_z) {
                        let along = if on_z { x - x0 } else { z - z0 };
                        let span = if on_z { x1 - x0 } else { z1 - z0 };
                        if along > 0 && along + 1 < span && (along % win_stride_x != 0) {
                            self.set(x, y, z, VoxelMat::Window);
                        }
                    }
                }
            }
        }
    }

    /// Convert voxel grid into a 2D-greedy-merged, face-culled, CCW outward-wound mesh with baked corner voxel AO!
    /// Cuts triangle count ~3x while preserving 100% pixel-identical silhouettes and corner AO gradients!
    fn to_mesh(&self, base_y: usize) -> (Vec<f32>, Vec<u16>) {
        let mut verts: Vec<f32> = Vec::with_capacity(450 * VOXEL_VERTEX_STRIDE);
        let mut idx: Vec<u16> = Vec::with_capacity(680);

        let dims = [self.nx, self.ny, self.nz];
        let inv_xz = 1.0 / (self.nx.max(self.nz) as f32);
        let cx = (self.nx as f32) * 0.5;
        let cz = (self.nz as f32) * 0.5;
        let above_h = (self.ny.saturating_sub(base_y).max(1)) as f32;

        let map_pos = |vx: f32, vy: f32, vz: f32| -> [f32; 3] {
            let px = (vx - cx) * inv_xz;
            let pz = (vz - cz) * inv_xz;
            let py = if vy >= (base_y as f32) {
                (vy - (base_y as f32)) / above_h
            } else {
                ((vy - (base_y as f32)) / (base_y.max(1) as f32)) * 0.22
            };
            [px, py, pz]
        };

        let ao_lut = [1.00f32, 0.80, 0.62, 0.44];

        // 6 face planes parameterized by (normal_axis, sign, u_axis, v_axis, flip_winding)
        // Ensures exact outward CCW winding on every merged rectangle!
        let planes: [(usize, i32, usize, usize, bool); 6] = [
            (0,  1, 2, 1, true),  // +X: u=Z, v=Y
            (0, -1, 2, 1, false), // -X: u=Z, v=Y
            (1,  1, 0, 2, true),  // +Y: u=X, v=Z
            (1, -1, 0, 2, false), // -Y: u=X, v=Z
            (2,  1, 0, 1, false), // +Z: u=X, v=Y
            (2, -1, 0, 1, true),  // -Z: u=X, v=Y
        ];

        for &(axis, sign, ua, va, flip) in &planes {
            let nd = dims[axis];
            let nu = dims[ua];
            let nv = dims[va];
            let mut n_vec = [0i32; 3];
            n_vec[axis] = sign;
            let nf = [n_vec[0] as f32, n_vec[1] as f32, n_vec[2] as f32];
            let mut u_dir = [0i32; 3];
            u_dir[ua] = 1;
            let mut v_dir = [0i32; 3];
            v_dir[va] = 1;

            // (mat, [ao_00, ao_10, ao_11, ao_01], is_foundation_band)
            let mut mask: Vec<Option<(VoxelMat, [u8; 4], bool)>> = vec![None; nu * nv];

            for d in 0..nd {
                if axis == 1 && sign == -1 && d == 0 {
                    continue; // skip underground bottom cap
                }
                for m in mask.iter_mut() {
                    *m = None;
                }
                for v in 0..nv {
                    for u in 0..nu {
                        let mut p = [0usize; 3];
                        p[axis] = d;
                        p[ua] = u;
                        p[va] = v;
                        let mat = self.cells[self.idx(p[0], p[1], p[2])];
                        if mat == VoxelMat::Empty {
                            continue;
                        }
                        let fx = (p[0] as i32) + n_vec[0];
                        let fy = (p[1] as i32) + n_vec[1];
                        let fz = (p[2] as i32) + n_vec[2];
                        if self.is_solid(fx, fy, fz) {
                            continue;
                        }
                        let mut occ = [0u8; 4];
                        let corner_signs: [(i32, i32); 4] = [(-1, -1), (1, -1), (1, 1), (-1, 1)];
                        for (ci, &(su, sv)) in corner_signs.iter().enumerate() {
                            let s1 = self.is_solid(fx + u_dir[0] * su, fy + u_dir[1] * su, fz + u_dir[2] * su);
                            let s2 = self.is_solid(fx + v_dir[0] * sv, fy + v_dir[1] * sv, fz + v_dir[2] * sv);
                            let dg = self.is_solid(
                                fx + u_dir[0] * su + v_dir[0] * sv,
                                fy + u_dir[1] * su + v_dir[1] * sv,
                                fz + u_dir[2] * su + v_dir[2] * sv,
                            );
                            occ[ci] = if s1 && s2 { 3 } else { (s1 as u8) + (s2 as u8) + (dg as u8) };
                        }
                        let is_found = p[1] < base_y;
                        mask[v * nu + u] = Some((mat, occ, is_found));
                    }
                }

                // 2D Greedy rectangle merge for uniform-AO coplanar faces (preserves corner AO gradients 100%!)
                for v in 0..nv {
                    let mut u = 0usize;
                    while u < nu {
                        let Some(key) = mask[v * nu + u] else {
                            u += 1;
                            continue;
                        };
                        let (mat, occ, _) = key;
                        let uniform_ao = occ[0] == occ[1] && occ[1] == occ[2] && occ[2] == occ[3];
                        let mut w = 1usize;
                        let mut h = 1usize;
                        if uniform_ao {
                            while u + w < nu && mask[v * nu + (u + w)] == Some(key) {
                                w += 1;
                            }
                            'grow_h: while v + h < nv {
                                for du in 0..w {
                                    if mask[(v + h) * nu + (u + du)] != Some(key) {
                                        break 'grow_h;
                                    }
                                }
                                h += 1;
                            }
                        }
                        for dv in 0..h {
                            for du in 0..w {
                                mask[(v + dv) * nu + (u + du)] = None;
                            }
                        }

                        let plane_d = (d as f32) + if sign > 0 { 1.0 } else { 0.0 };
                        let u0 = u as f32;
                        let u1 = (u + w) as f32;
                        let v0 = v as f32;
                        let v1 = (v + h) as f32;
                        let uv_pts: [(f32, f32, usize); 4] = if !flip {
                            [(u0, v0, 0), (u1, v0, 1), (u1, v1, 2), (u0, v1, 3)]
                        } else {
                            [(u1, v0, 1), (u0, v0, 0), (u0, v1, 3), (u1, v1, 2)]
                        };
                        let base = (verts.len() / VOXEL_VERTEX_STRIDE) as u16;
                        let mat_f = mat.shader_id();
                        let mut aos = [1.0f32; 4];
                        for (ci, &(uu, vv, oi)) in uv_pts.iter().enumerate() {
                            let mut cp = [0.0f32; 3];
                            cp[axis] = plane_d;
                            cp[ua] = uu;
                            cp[va] = vv;
                            let p = map_pos(cp[0], cp[1], cp[2]);
                            let ao = ao_lut[occ[oi] as usize];
                            aos[ci] = ao;
                            verts.extend_from_slice(&[p[0], p[1], p[2], nf[0], nf[1], nf[2], mat_f, ao]);
                        }
                        if aos[0] + aos[2] > aos[1] + aos[3] {
                            idx.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
                        } else {
                            idx.extend_from_slice(&[base + 1, base + 2, base + 3, base + 1, base + 3, base]);
                        }

                        u += w;
                    }
                }
            }
        }

        (verts, idx)
    }
}

/// Ultra-lightweight 10-triangle (5-quad) Far City Skyline LOD Box (`VOXEL_VERTEX_STRIDE = 8`).
/// Drawn in 1 single instanced draw call for distant city buildings (> 1.5 km) -> ~35x fewer triangles!
pub fn build_far_building_unit_mesh() -> (Vec<f32>, Vec<u16>) {
    let mut v: Vec<f32> = Vec::with_capacity(20 * VOXEL_VERTEX_STRIDE);
    let mut idx: Vec<u16> = Vec::with_capacity(30);
    let mut add_quad = |p0: [f32; 3], p1: [f32; 3], p2: [f32; 3], p3: [f32; 3], n: [f32; 3], mat: f32, ao_bot: f32, ao_top: f32| {
        let base = (v.len() / VOXEL_VERTEX_STRIDE) as u16;
        for (p, ao) in [(p0, ao_bot), (p1, ao_bot), (p2, ao_top), (p3, ao_top)] {
            v.extend_from_slice(&[p[0], p[1], p[2], n[0], n[1], n[2], mat, ao]);
        }
        idx.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    };
    let s = 0.44f32;
    let y0 = -0.18f32;
    let y1 = 0.94f32;
    // 4 CCW outward wall faces (`WallPrimary = 1.0`) + roof cap (`Roof = 4.0`)
    add_quad([-s, y0,  s], [ s, y0,  s], [ s, y1,  s], [-s, y1,  s], [ 0.0, 0.0,  1.0], 1.0, 0.68, 1.0);
    add_quad([ s, y0, -s], [-s, y0, -s], [-s, y1, -s], [ s, y1, -s], [ 0.0, 0.0, -1.0], 1.0, 0.68, 1.0);
    add_quad([ s, y0,  s], [ s, y0, -s], [ s, y1, -s], [ s, y1,  s], [ 1.0, 0.0,  0.0], 1.0, 0.68, 1.0);
    add_quad([-s, y0, -s], [-s, y0,  s], [-s, y1,  s], [-s, y1, -s], [-1.0, 0.0,  0.0], 1.0, 0.68, 1.0);
    add_quad([-s, y1,  s], [ s, y1,  s], [ s, y1, -s], [-s, y1, -s], [ 0.0, 1.0,  0.0], 4.0, 1.00, 1.0);
    (v, idx)
}

/// Build all 12 diverse procedural voxel building archetype meshes.
pub fn build_all_voxel_archetypes() -> Vec<(Vec<f32>, Vec<u16>)> {
    (0..NUM_VOXEL_ARCHETYPES).map(build_voxel_archetype).collect()
}

/// Seat of the sloped roof of an archetype in widths and heights of the building, and how many of those are a metre.
fn roof_seat(arch: usize) -> Option<(crate::roofs::Seat, f64)> {
    let (eave, wall, y0, m) = match arch {
        3 => ([0.5, 0.5], [0.4, 0.4], 0.625, 1.0 / 16.0),
        5 => ([0.5, 0.5], [0.4, 0.4], 0.5, 1.0 / 14.0),
        8 => ([0.5, 0.5], [0.333, 0.333], 0.6, 1.0 / 14.0),
        9 => ([0.5, 0.36], [0.5, 0.36], 5.0 / 11.0, 1.0 / 32.0),
        10 => ([0.505, 0.365], [0.5, 0.357], 4.0 / 6.0, 1.0 / 32.0),
        11 => ([0.5, 0.417], [0.5, 0.417], 9.0 / 13.0, 1.0 / 32.0),
        _ => return None,
    };
    Some((crate::roofs::Seat { eave, wall, y0: y0 - 0.004, y1: 1.0 }, m))
}

pub fn build_voxel_archetype(archetype: usize) -> (Vec<f32>, Vec<u16>) {
    let (mut v, mut i) = build_blocks(archetype);
    if let Some((seat, metre)) = roof_seat(archetype).filter(|_| crate::roofs::sloped()) {
        for f in crate::roofs::roof(archetype, &seat, metre).into_iter().flat_map(|r| r.0) {
            let base = (v.len() / VOXEL_VERTEX_STRIDE) as u16;
            for (p, n) in f.p.iter().zip(f.n) {
                v.extend([p[0], p[1], p[2], n[0], n[1], n[2], f.mat.floor() as f64, 0.96].map(|x| x as f32));
            }
            i.extend(f.order().map(|k| base + k as u16));
        }
    }
    (v, i)
}

fn build_blocks(archetype: usize) -> (Vec<f32>, Vec<u16>) {
    // The roofs of `roofs` take the place of the steps
    let steps = !crate::roofs::sloped();
    match archetype {
        // 0: Stepped Art-Deco / Modern Setback Skyscraper (CBD)
        0 => {
            let mut g = VoxelGrid::new(12, 24, 12);
            // Foundation plinth (y=0..2)
            g.fill(0, 0, 0, 12, 2, 12, VoxelMat::Foundation);
            // Grand colonnaded lobby base (y=2..5)
            g.fill(0, 2, 0, 12, 5, 12, VoxelMat::WallAccent);
            g.fill(1, 2, 0, 11, 4, 12, VoxelMat::Window);
            g.fill(0, 2, 1, 12, 4, 11, VoxelMat::Window);
            for x in [0, 3, 6, 8, 11] {
                g.fill(x, 2, 0, x + 1, 5, 1, VoxelMat::WallAccent);
                g.fill(x, 2, 11, x + 1, 5, 12, VoxelMat::WallAccent);
            }
            // Lower shaft (y=5..13) with recessed corner setbacks, decorative cornice & exterior utility stacks
            g.fill_story_box(1, 5, 1, 11, 13, 11, VoxelMat::WallPrimary, VoxelMat::WallAccent, 2, 2, 1);
            g.fill(1, 12, 1, 11, 13, 11, VoxelMat::Trim);
            g.fill(1, 13, 1, 11, 14, 11, VoxelMat::Roof);
            // Mid setback tier (y=13..19) + vertical mechanical spine
            g.fill_story_box(2, 13, 2, 10, 19, 10, VoxelMat::WallPrimary, VoxelMat::WallAccent, 2, 2, 1);
            g.fill(2, 18, 2, 10, 19, 10, VoxelMat::Trim);
            g.fill(2, 19, 2, 10, 20, 10, VoxelMat::Roof);
            // Upper crown & mechanical penthouse + twin HVAC + steel spire (y=19..24)
            g.fill_story_box(4, 19, 4, 8, 22, 8, VoxelMat::WallAccent, VoxelMat::Trim, 2, 2, 1);
            g.set(3, 20, 3, VoxelMat::MetalStack);
            g.set(8, 20, 8, VoxelMat::MetalStack);
            g.fill(5, 22, 5, 7, 24, 7, VoxelMat::MetalStack);
            g.to_mesh(2)
        }

        // 1: Podium + Sleek Glass Curtain-Wall Tower (CBD)
        1 => {
            let mut g = VoxelGrid::new(12, 23, 12);
            g.fill(0, 0, 0, 12, 2, 12, VoxelMat::Foundation);
            // Wide commercial podium with recessed street arcade (y=2..6)
            g.fill_story_box(0, 2, 0, 12, 6, 12, VoxelMat::WallPrimary, VoxelMat::WallAccent, 2, 2, 1);
            g.fill(0, 5, 0, 12, 6, 12, VoxelMat::Trim);
            g.fill(1, 6, 1, 11, 7, 11, VoxelMat::Roof);
            // Centered sleek glass curtain-wall shaft (y=6..21, matches Hero arch 1 1:1!)
            g.fill_story_box(2, 6, 2, 10, 21, 10, VoxelMat::Window, VoxelMat::WallAccent, 2, 1, 0);
            // Structural vertical mullions & floor spandrel bands
            for y in [9, 13, 17, 20] {
                g.fill(2, y, 2, 10, y + 1, 10, VoxelMat::WallAccent);
            }
            // Rooftop crown & HVAC
            g.fill(2, 21, 2, 10, 22, 10, VoxelMat::Roof);
            g.fill(4, 21, 4, 8, 23, 8, VoxelMat::MetalStack);
            g.to_mesh(2)
        }

        // 2: Mid-Rise Commercial Corner / Department Store (CBD / Commercial Strip)
        2 => {
            let mut g = VoxelGrid::new(12, 13, 12);
            g.fill(0, 0, 0, 12, 2, 12, VoxelMat::Foundation);
            // Ground-floor shopfront + projecting awning canopy
            g.fill_story_box(1, 2, 1, 11, 5, 11, VoxelMat::WallAccent, VoxelMat::WallPrimary, 2, 2, 1);
            g.fill(0, 4, 0, 12, 5, 1, VoxelMat::Trim);
            g.fill(0, 4, 11, 12, 5, 12, VoxelMat::Trim);
            g.fill(0, 4, 0, 1, 5, 12, VoxelMat::Trim);
            // Upper commercial floors + projecting Kowloon/Hong-Kong vertical neon signboards (`Trim`) & AC units!
            g.fill_story_box(1, 5, 1, 11, 11, 11, VoxelMat::WallPrimary, VoxelMat::WallAccent, 2, 2, 1);
            g.fill(0, 6, 9, 1, 10, 10, VoxelMat::Trim); // vertical hanging side signboard
            g.fill(11, 7, 2, 12, 10, 3, VoxelMat::Trim);
            g.set(11, 6, 7, VoxelMat::MetalStack); // exterior AC box
            g.set(11, 8, 7, VoxelMat::MetalStack);
            // Parapet cornice + rooftop HVAC, water tank & signage billboard
            g.fill(1, 11, 1, 11, 12, 11, VoxelMat::Roof);
            for x in 1..11 {
                g.set(x, 11, 1, VoxelMat::WallAccent);
                g.set(x, 11, 10, VoxelMat::WallAccent);
            }
            g.fill(3, 12, 2, 9, 13, 3, VoxelMat::Trim);
            g.fill(7, 12, 7, 10, 13, 10, VoxelMat::MetalStack);
            g.fill(2, 12, 7, 4, 13, 9, VoxelMat::MetalStack);
            g.to_mesh(2)
        }

        // 3: Shophouse / Machiya / Townhouse with Street Canopy & Pitched Roof (Commercial Strip)
        3 => {
            let mut g = VoxelGrid::new(10, 10, 10);
            g.fill(0, 0, 0, 10, 2, 10, VoxelMat::Foundation);
            // Ground-floor storefront with glazed display + projecting awning + vertical shop sign on +Z front!
            g.fill_story_box(1, 2, 1, 9, 5, 9, VoxelMat::WallAccent, VoxelMat::WallPrimary, 2, 2, 1);
            g.fill(1, 4, 9, 9, 5, 10, VoxelMat::Trim);
            // Upper residential floor + overhanging balcony cage & vertical sign + side AC unit
            g.fill_story_box(1, 5, 1, 9, 7, 9, VoxelMat::WallPrimary, VoxelMat::WallAccent, 2, 2, 0);
            g.fill(8, 5, 9, 9, 7, 10, VoxelMat::Trim);
            g.set(9, 5, 4, VoxelMat::MetalStack);
            // Stepped pitched roof with generous overhanging eaves
            if steps {
                g.fill(0, 7, 0, 10, 8, 10, VoxelMat::Roof);
                g.fill(1, 8, 1, 9, 9, 9, VoxelMat::Roof);
                g.fill(2, 9, 2, 8, 10, 8, VoxelMat::Roof);
                g.fill(7, 8, 6, 8, 10, 7, VoxelMat::WallAccent); // chimney
            }
            g.to_mesh(2)
        }

        // 4: Civic / Market Hall Pavilion with Clock Tower (Commercial Strip / Town Square)
        4 => {
            let mut g = VoxelGrid::new(14, 13, 12);
            g.fill(0, 0, 0, 14, 2, 12, VoxelMat::Foundation);
            // Broad colonnaded hall
            g.fill_story_box(1, 2, 1, 13, 6, 11, VoxelMat::WallPrimary, VoxelMat::WallAccent, 2, 2, 1);
            // Overhanging gallery eave
            g.fill(0, 6, 0, 14, 7, 12, VoxelMat::Roof);
            // Raised clerestory nave
            g.fill_story_box(3, 7, 3, 11, 9, 9, VoxelMat::Window, VoxelMat::WallAccent, 2, 2, 0);
            g.fill(2, 9, 2, 12, 10, 10, VoxelMat::Roof);
            // Central voxel bell/clock tower
            g.fill(5, 9, 4, 9, 12, 8, VoxelMat::WallAccent);
            g.set(6, 10, 4, VoxelMat::Trim);
            g.set(7, 10, 4, VoxelMat::Trim);
            g.fill(6, 12, 5, 8, 13, 7, VoxelMat::Roof);
            g.to_mesh(2)
        }

        // 5: Classic Pitched-Roof Family House with Front (+Z) Porch & Chimney (Residential)
        5 => {
            let mut g = VoxelGrid::new(10, 10, 10);
            g.fill(1, 0, 1, 9, 2, 9, VoxelMat::Foundation);
            // Centered main house body (`1..9 x 1..9` = 80%x80%, matches Hero arch 5 1:1!)
            g.fill_story_box(1, 2, 1, 9, 6, 9, VoxelMat::WallPrimary, VoxelMat::WallAccent, 2, 2, 1);
            // Front (+Z) porch overhang & entry posts
            g.fill(3, 4, 9, 7, 5, 10, VoxelMat::Trim);
            g.fill(3, 2, 9, 4, 4, 10, VoxelMat::WallAccent);
            g.fill(6, 2, 9, 7, 4, 10, VoxelMat::WallAccent);
            // Gabled pitched voxel roof (ridge along X, centered over `0..10`)
            for step in 0..4usize {
                let z0 = step;
                let z1 = 10 - step;
                if z0 < z1 && steps {
                    g.fill(0, 6 + step, z0, 10, 7 + step, z1, VoxelMat::Roof);
                }
            }
            // Brick chimney poking through rear-right roof
            if steps {
                g.fill(7, 6, 3, 8, 10, 4, VoxelMat::WallAccent);
            }
            g.to_mesh(2)
        }

        // 6: Courtyard Villa / Mediterranean & Arid Residence (Residential)
        6 => {
            let mut g = VoxelGrid::new(12, 9, 12);
            g.fill(1, 0, 1, 11, 2, 11, VoxelMat::Foundation);
            // Main 2-story villa body (`1..11 x 1..11` = 83.3%x83.3%, matches Hero arch 6 1:1!)
            g.fill_story_box(1, 2, 1, 11, 6, 11, VoxelMat::WallPrimary, VoxelMat::WallAccent, 2, 2, 1);
            // Second-story stepped terrace room on back-right corner
            g.fill_story_box(6, 6, 1, 11, 8, 6, VoxelMat::WallPrimary, VoxelMat::WallAccent, 2, 2, 0);
            // Warm terracotta / flat parapet roofs
            g.fill(1, 6, 1, 11, 7, 11, VoxelMat::Roof);
            g.fill(6, 8, 1, 11, 9, 6, VoxelMat::Roof);
            g.to_mesh(2)
        }

        // 7: Low-Rise Residential Apartment Block with Front (+Z) Balconies (Residential)
        7 => {
            let mut g = VoxelGrid::new(12, 14, 10);
            g.fill(0, 0, 1, 12, 2, 9, VoxelMat::Foundation);
            g.fill_story_box(0, 2, 1, 12, 12, 9, VoxelMat::WallPrimary, VoxelMat::WallAccent, 2, 2, 1);
            // Projecting voxel balcony slabs & trim railings along front (+Z) facade (`z=9..10`!)
            for y in [4, 7, 10] {
                g.fill(1, y, 9, 5, y + 1, 10, VoxelMat::Trim);
                g.fill(7, y, 9, 11, y + 1, 10, VoxelMat::Trim);
            }
            // Central glazed stairwell core
            g.fill(5, 2, 8, 7, 13, 9, VoxelMat::Window);
            // Parapet roof + central stairwell penthouse
            g.fill(0, 12, 1, 12, 13, 9, VoxelMat::Roof);
            g.fill(4, 12, 3, 8, 14, 7, VoxelMat::WallAccent);
            g.to_mesh(2)
        }

        // 8: Expressive Regional Home (East Asian Layered Eaves / Alpine Chalet)
        8 => {
            let mut g = VoxelGrid::new(12, 12, 12);
            g.fill(1, 0, 1, 11, 2, 11, VoxelMat::Foundation);
            // Ground + upper walls (`1..11` = 83% -> matches Hero arch 8 80% cleanly!)
            g.fill_story_box(1, 2, 1, 11, 5, 11, VoxelMat::WallPrimary, VoxelMat::WallAccent, 2, 2, 1);
            g.fill(0, 5, 0, 12, 6, 12, VoxelMat::Roof);
            g.fill_story_box(2, 6, 2, 10, 8, 10, VoxelMat::WallPrimary, VoxelMat::WallAccent, 2, 2, 0);
            // Prominent upper pitched roof with flared eaves (`y=8..12` = 60%..100%)
            if steps {
                g.fill(0, 8, 0, 12, 9, 12, VoxelMat::Roof);
                g.fill(1, 9, 1, 11, 10, 11, VoxelMat::Roof);
                g.fill(2, 10, 2, 10, 11, 10, VoxelMat::Roof);
                g.fill(4, 11, 3, 8, 12, 9, VoxelMat::Roof);
            }
            g.to_mesh(2)
        }

        // 9: Sawtooth-Roof Industrial Factory + Tall Smokestack (Industrial)
        9 => {
            let mut g = VoxelGrid::new(14, 13, 12);
            g.fill(0, 0, 1, 14, 2, 11, VoxelMat::Foundation);
            // Main factory hall (`0..14 x 1..11`, matches Hero arch 9 1:1!)
            g.fill_story_box(0, 2, 1, 14, 7, 11, VoxelMat::WallPrimary, VoxelMat::WallAccent, 3, 2, 2);
            // Loading dock canopy on front (+Z)
            g.fill(4, 4, 11, 10, 5, 12, VoxelMat::Trim);
            // 3 iconic angled sawtooth skylight roof bays!
            for bay in (0..3usize).filter(|_| steps) {
                let x0 = bay * 4 + 1;
                g.fill(x0, 7, 1, x0 + 4, 8, 11, VoxelMat::Roof);
                g.fill(x0, 8, 1, x0 + 3, 9, 11, VoxelMat::Roof);
                g.fill(x0, 9, 1, x0 + 2, 10, 11, VoxelMat::Roof);
                g.fill(x0, 7, 2, x0 + 1, 10, 10, VoxelMat::Window);
            }
            // Tall industrial smokestack on rear-right corner (matches Hero arch 9!)
            if steps {
                g.fill(11, 2, 2, 13, 12, 4, VoxelMat::MetalStack);
                g.fill(11, 12, 2, 13, 13, 4, VoxelMat::Trim);
            }
            g.to_mesh(2)
        }

        // 10: Broad Logistics Warehouse with Clerestory & Front (+Z) Loading Bays (Industrial)
        10 => {
            let mut g = VoxelGrid::new(14, 8, 12);
            g.fill(0, 0, 1, 14, 2, 11, VoxelMat::Foundation);
            g.fill(0, 2, 1, 14, 6, 11, VoxelMat::WallPrimary);
            for x in [0, 3, 6, 10, 13] {
                g.fill(x, 2, 1, x + 1, 6, 11, VoxelMat::WallAccent);
            }
            g.fill(1, 5, 1, 13, 6, 2, VoxelMat::Window);
            g.fill(1, 5, 10, 13, 6, 11, VoxelMat::Window);
            // Freight bay canopy on front (+Z)
            g.fill(3, 4, 11, 11, 5, 12, VoxelMat::Trim);
            // Gently gabled low metal roof + exhaust vents
            if steps {
                g.fill(0, 6, 1, 14, 7, 11, VoxelMat::Roof);
                g.fill(1, 7, 3, 13, 8, 9, VoxelMat::Roof);
                g.fill(4, 7, 5, 5, 8, 7, VoxelMat::MetalStack);
                g.fill(9, 7, 5, 10, 8, 7, VoxelMat::MetalStack);
            }
            g.to_mesh(2)
        }

        // 12: Megatower: blast-wall podium, cantilevered decks, split crown
        12 => {
            let mut g = VoxelGrid::new(14, 42, 14);
            g.fill(0, 0, 0, 14, 2, 14, VoxelMat::Foundation);
            g.fill_story_box(0, 2, 0, 14, 7, 14, VoxelMat::WallPrimary, VoxelMat::WallAccent, 3, 2, 1);
            g.fill(0, 7, 0, 14, 8, 14, VoxelMat::Roof);
            g.fill_story_box(2, 7, 2, 12, 28, 12, VoxelMat::WallPrimary, VoxelMat::WallAccent, 5, 2, 1);
            // Offset cantilevers: each hangs over a different street
            g.fill_story_box(1, 13, 4, 13, 16, 10, VoxelMat::WallAccent, VoxelMat::Trim, 2, 2, 1);
            g.fill_story_box(4, 20, 1, 10, 23, 13, VoxelMat::WallAccent, VoxelMat::Trim, 2, 2, 1);
            g.fill(1, 28, 1, 13, 29, 13, VoxelMat::Trim);
            // Split crown with a visible slot between the halves
            g.fill_story_box(2, 29, 2, 6, 40, 12, VoxelMat::WallPrimary, VoxelMat::WallAccent, 2, 2, 1);
            g.fill_story_box(8, 29, 2, 12, 36, 12, VoxelMat::WallPrimary, VoxelMat::WallAccent, 2, 2, 1);
            g.fill(6, 33, 5, 8, 34, 9, VoxelMat::MetalStack);
            g.fill(3, 40, 5, 5, 42, 8, VoxelMat::MetalStack);
            g.to_mesh(2)
        }

        // 13: Stacked tenement: cell-block modules shoved in and out of plane, Kowloon style
        13 => {
            let mut g = VoxelGrid::new(12, 22, 12);
            g.fill(0, 0, 0, 12, 2, 12, VoxelMat::Foundation);
            g.fill_story_box(1, 2, 1, 11, 20, 11, VoxelMat::WallPrimary, VoxelMat::WallAccent, 3, 2, 1);
            let mods: [(usize, usize, usize, usize, usize); 10] = [
                (2, 4, 0, 3, 2), (7, 5, 0, 3, 3), (4, 10, 0, 4, 2), (1, 14, 0, 3, 2), (8, 13, 0, 3, 4),
                (2, 6, 1, 4, 2), (7, 9, 1, 3, 3), (3, 13, 1, 3, 3), (8, 16, 1, 2, 2), (5, 3, 1, 2, 2),
            ];
            for &(u, y, face, w, h) in &mods {
                let m = if (u + y) % 3 == 0 { VoxelMat::Trim } else { VoxelMat::WallAccent };
                let near = if face == 0 { 0 } else { 11 };
                g.fill(u, y, near, u + w, y + h, near + 1, m);
                g.fill(near, y, 11 - u - w.min(11 - u), near + 1, y + h, 11 - u, m);
            }
            g.fill(1, 20, 1, 11, 21, 11, VoxelMat::Roof);
            g.fill(2, 20, 2, 5, 22, 5, VoxelMat::WallAccent);
            g.fill(7, 20, 6, 10, 22, 9, VoxelMat::MetalStack);
            g.to_mesh(2)
        }

        // 14: Unequal twin towers tied together by three enclosed bridges
        14 => {
            let mut g = VoxelGrid::new(14, 32, 14);
            g.fill(0, 0, 0, 14, 2, 14, VoxelMat::Foundation);
            g.fill_story_box(0, 2, 2, 14, 5, 12, VoxelMat::WallAccent, VoxelMat::Trim, 3, 2, 1);
            g.fill_story_box(0, 5, 3, 5, 30, 11, VoxelMat::WallPrimary, VoxelMat::WallAccent, 4, 2, 1);
            g.fill_story_box(9, 5, 3, 14, 24, 11, VoxelMat::WallPrimary, VoxelMat::WallAccent, 4, 2, 1);
            for y in [10, 16, 21] {
                g.fill(5, y, 5, 9, y + 2, 9, VoxelMat::Window);
                g.fill(5, y, 5, 9, y + 1, 9, VoxelMat::Trim);
            }
            g.fill(1, 30, 5, 4, 32, 8, VoxelMat::MetalStack);
            g.fill(10, 24, 5, 13, 26, 9, VoxelMat::MetalStack);
            g.to_mesh(2)
        }

        // 15: Terraced arcology: stepped decks spiralling around a core
        15 => {
            let mut g = VoxelGrid::new(16, 22, 16);
            g.fill(0, 0, 0, 16, 2, 16, VoxelMat::Foundation);
            g.fill_story_box(0, 2, 0, 16, 7, 16, VoxelMat::WallPrimary, VoxelMat::WallAccent, 4, 2, 1);
            let tiers = [(0, 7, 3, 13, 11, 16), (3, 11, 3, 16, 14, 14), (3, 14, 1, 13, 17, 12), (5, 17, 4, 11, 20, 10)];
            for &(x0, y0, z0, x1, y1, z1) in &tiers {
                g.fill_story_box(x0, y0, z0, x1, y1, z1, VoxelMat::WallPrimary, VoxelMat::WallAccent, 4, 2, 1);
                g.fill(x0, y1 - 1, z0, x1, y1, z1, VoxelMat::Trim);
            }
            g.fill(7, 20, 6, 9, 22, 8, VoxelMat::MetalStack);
            g.to_mesh(2)
        }

        FIRST_MONUMENT..FIRST_CROWN => crate::regional::build_monument(crate::regional::CULTURES[archetype - FIRST_MONUMENT]),
        FIRST_CROWN..NUM_VOXEL_ARCHETYPES => crate::regional::build_crown(crate::regional::CULTURES[archetype - FIRST_CROWN]),

        // 11: Twin Industrial Silos & Processing Control Plant (Industrial)
        _ => {
            let mut g = VoxelGrid::new(12, 15, 12);
            g.fill(0, 0, 1, 12, 2, 11, VoxelMat::Foundation);
            // Main processing plant base (`0..12 x 1..11`, matches Hero arch 11 1:1!)
            g.fill_story_box(0, 2, 1, 12, 10, 11, VoxelMat::WallPrimary, VoxelMat::WallAccent, 2, 2, 1);
            g.fill(0, 10, 1, 12, 11, 11, VoxelMat::Roof);
            // Twin silos rising cleanly from rear half (`z=2..6`) matching Hero arch 11!
            for &cx in [3usize, 9usize].iter().filter(|_| steps) {
                g.fill(cx - 2, 10, 2, cx + 1, 14, 6, VoxelMat::MetalStack);
                g.fill(cx - 2, 14, 2, cx + 1, 15, 6, VoxelMat::Roof);
            }
            if steps {
                g.fill(3, 13, 3, 9, 14, 5, VoxelMat::Trim);
            }
            g.to_mesh(2)
        }
    }
}
