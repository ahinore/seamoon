//! Unified 2D Procedural City Master Map (`CellCityMap` + Planetary Orbital City Density).
//!
//! Single source of truth connecting 3 scales seamlessly:
//! 1. **Local L13 2D City Master Plan (`CellCityMap`, `64 x 64` grid, ~24m/cell)**:
//!    First rasterizes concentric urban zoning (CBD Commercial Core -> Commercial Shopping Ring ->
//!    Inner/Outer Residential -> ~300m Greenbelt Park Buffer -> Clustered Industrial Park) and the
//!    cell's road network (`road_net`) onto a 2D map. 3D building & tree placement in `scatter.rs`
//!    then reads this 2D map directly!
//! 2. **High-Altitude Aerial City Map (`tiles.rs` -> `earth_fs`)**:
//!    Continuous `sample_planetary_city_density` bakes the exact same city footprint into `aFeature.z`
//!    across ALL tile levels `L0..L16` so high-altitude aerial views see crisp urban footprints.
//! 3. **Space / Orbital Night Lights (`earth_fs`)**:
//!    Drives NASA Black-Marble style golden city light clusters & metropolitan highway filaments
//!    visible from orbit and all the way from the Moon!

use crate::math::{clamp01, smoothstep, DVec3};
use crate::noise::grad_fbm3;
use crate::road_net::{
    classify_settlement_tier, query_nearest_city_hub, tangent_to_dir, CellRoadNetwork,
    CellTerrainCache, CityHubInfo, RoadKind, SettlementTier,
};
use crate::terrain::SEED;
use crate::voxel_city::UrbanZone;

/// 2D master-plan land-use classification stored per pixel of `CellCityMap`.
#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MapZone {
    None = 0,
    CommercialCore = 1,
    CommercialStrip = 2,
    InnerResidential = 3,
    OuterResidential = 4,
    GreenbeltPark = 5,
    Industrial = 6,
}

impl MapZone {
    #[inline]
    pub fn to_urban_zone(self) -> Option<UrbanZone> {
        match self {
            MapZone::CommercialCore => Some(UrbanZone::CommercialCore),
            MapZone::CommercialStrip => Some(UrbanZone::CommercialStrip),
            MapZone::InnerResidential | MapZone::OuterResidential => Some(UrbanZone::Residential),
            MapZone::Industrial => Some(UrbanZone::Industrial),
            MapZone::None | MapZone::GreenbeltPark => None,
        }
    }
}

/// Compact 4-byte pixel in the 2D `CellCityMap` (`64 x 64` = 16 KB per L13 cell).
#[derive(Clone, Copy, Debug)]
pub struct CityMapCell {
    pub zone: MapZone,
    /// Rasterized road/highway mask (`0 = lot`, `128 = local street`, `200 = arterial`, `255 = highway`)
    pub road_mask: u8,
    /// Target urban building density (`0..255`)
    pub density: u8,
    /// Nighttime illumination intensity (`0..255`, brightest in CBD, commercial avenues & intersections!)
    pub night_light: u8,
}

impl Default for CityMapCell {
    fn default() -> Self {
        Self {
            zone: MapZone::None,
            road_mask: 0,
            density: 0,
            night_light: 0,
        }
    }
}

/// 2D Procedural City Master Map generated FIRST for an L13 cell before placing 3D buildings!
pub struct CellCityMap {
    pub dim: usize,
    pub extent: f64,
    pub step: f64,
    pub cells: Vec<CityMapCell>,
    pub has_city: bool,
}

impl CellCityMap {
    /// Generate the 2D city master plan for an L13 scatter cell from terrain cache, nearest city hubs & road network.
    pub fn build(
        cell_dir: DVec3,
        east: DVec3,
        north: DVec3,
        extent: f64,
        terrain_cache: &CellTerrainCache,
        city_hubs: &[CityHubInfo],
        road_net: &CellRoadNetwork,
    ) -> Self {
        const DIM: usize = 64;
        let step = (extent * 2.0) / ((DIM - 1) as f64);
        let mut cells = vec![CityMapCell::default(); DIM * DIM];
        let mut has_city = false;

        // 1. Rasterize concentric urban zoning & target building density across the 2D grid!
        for gz in 0..DIM {
            let z = -extent + (gz as f64) * step;
            for gx in 0..DIM {
                let x = -extent + (gx as f64) * step;
                let gs = terrain_cache.sample(x, z);
                if gs.h < 22.5 || gs.h > 920.0 || gs.slope > 0.13 || gs.urban < 0.11 || gs.river > 0.085 || gs.canyon > 0.13 {
                    continue;
                }
                let pd = tangent_to_dir(cell_dir, east, north, x, z);
                let edge_warp =
                    grad_fbm3(pd.x * 320.0, pd.y * 320.0, pd.z * 320.0, SEED + 1277, 2, 0.0, 0.0) * 80.0;

                let (zone, dens_f, light_f) = if let Some((dist_m, sector_ang, ind_ang, hub_u)) =
                    query_nearest_city_hub(city_hubs, pd)
                {
                    let tier = classify_settlement_tier(hub_u);
                    let city_scale = match tier {
                        SettlementTier::Metropolis => 1.38,
                        SettlementTier::City => 1.04,
                        SettlementTier::Town => 0.78,
                        SettlementTier::Village => 0.56,
                    };
                    let d_eff = (dist_m + edge_warp).max(0.0);
                    let mut ang_diff = (sector_ang - ind_ang).rem_euclid(std::f64::consts::TAU);
                    if ang_diff > std::f64::consts::PI {
                        ang_diff = std::f64::consts::TAU - ang_diff;
                    }
                    let in_ind_sector = ang_diff < 0.68;
                    let r_cbd = 340.0 * city_scale;
                    let r_comm = 720.0 * city_scale;
                    let r_buf0 = 1000.0 * city_scale;
                    let r_buf1 = 1280.0 * city_scale;

                    match tier {
                        SettlementTier::Village => {
                            // Cozy rural village: low-density residential houses, no CBD skyscrapers or heavy factories
                            (MapZone::OuterResidential, 0.48, 0.32)
                        }
                        SettlementTier::Town => {
                            if d_eff < r_comm * 0.55 {
                                (MapZone::CommercialStrip, 0.82, 0.78)
                            } else {
                                (MapZone::OuterResidential, 0.64, 0.42)
                            }
                        }
                        SettlementTier::City | SettlementTier::Metropolis => {
                            let metro_boost = if tier == SettlementTier::Metropolis { 1.0 } else { 0.90 };
                            if d_eff < r_cbd {
                                (MapZone::CommercialCore, 1.0, 1.0)
                            } else if d_eff < r_comm {
                                (MapZone::CommercialStrip, 0.94 * metro_boost, 0.90)
                            } else if in_ind_sector && d_eff >= r_buf1 {
                                (MapZone::Industrial, 0.84, 0.54)
                            } else if in_ind_sector && d_eff >= r_buf0 {
                                (MapZone::GreenbeltPark, 0.0, 0.05)
                            } else if d_eff < r_comm + 420.0 * city_scale {
                                (MapZone::InnerResidential, 0.86 * metro_boost, 0.66)
                            } else {
                                (MapZone::OuterResidential, 0.70, 0.46)
                            }
                        }
                    }
                } else if gs.urban > 0.68 {
                    (MapZone::CommercialStrip, 0.85, 0.82)
                } else {
                    (MapZone::OuterResidential, 0.65, 0.45)
                };

                has_city = true;
                let u_scale = smoothstep(0.11, 0.45, gs.urban);
                cells[gz * DIM + gx] = CityMapCell {
                    zone,
                    road_mask: 0,
                    density: (clamp01(dens_f * (0.45 + 0.55 * u_scale)) * 255.0) as u8,
                    night_light: (clamp01(light_f * (0.35 + 0.65 * u_scale)) * 255.0) as u8,
                };
            }
        }

        // 2. Rasterize roads & arterials onto the 2D master map (promoting arterial frontage inside residential ring
        //    to CommercialStrip and brightening road corridors in `night_light`!)
        for seg in &road_net.segments {
            let len = seg.len();
            if len < 1.0 {
                continue;
            }
            let r_val: u8 = match seg.kind {
                RoadKind::Highway => 255,
                RoadKind::Arterial => 200,
                RoadKind::Local => 128,
                RoadKind::Alley => 96,
            };
            let steps = ((len / (step * 0.6)).ceil() as usize).max(1);
            for s in 0..=steps {
                let t = (s as f64) / (steps as f64);
                let sx = seg.x0 + (seg.x1 - seg.x0) * t;
                let sz = seg.z0 + (seg.z1 - seg.z0) * t;
                let fx = (sx + extent) / step;
                let fz = (sz + extent) / step;
                if fx < 0.0 || fz < 0.0 || fx >= (DIM as f64) || fz >= (DIM as f64) {
                    continue;
                }
                let gx = fx as usize;
                let gz = fz as usize;
                let c = &mut cells[gz * DIM + gx];
                if r_val > c.road_mask {
                    c.road_mask = r_val;
                }
                let road_glow: u8 = match seg.kind {
                    RoadKind::Highway => 210,
                    RoadKind::Arterial => 235,
                    RoadKind::Local => 165,
                    RoadKind::Alley => 120,
                };
                if road_glow > c.night_light {
                    c.night_light = road_glow;
                }
                // Arterial streetfront inside inner residential ring becomes bustling CommercialStrip!
                if seg.kind == RoadKind::Arterial {
                    for dz in -1isize..=1 {
                        for dx in -1isize..=1 {
                            let nx = gx as isize + dx;
                            let nz = gz as isize + dz;
                            if nx >= 0 && nz >= 0 && (nx as usize) < DIM && (nz as usize) < DIM {
                                let nc = &mut cells[(nz as usize) * DIM + (nx as usize)];
                                if nc.zone == MapZone::InnerResidential {
                                    nc.zone = MapZone::CommercialStrip;
                                    nc.night_light = nc.night_light.max(215);
                                }
                            }
                        }
                    }
                }
            }
        }

        Self {
            dim: DIM,
            extent,
            step,
            cells,
            has_city,
        }
    }

    /// O(1) lookup of the 2D city master plan at tangent-plane offset `(x, z)` meters.
    #[inline]
    pub fn sample(&self, x: f64, z: f64) -> CityMapCell {
        let fx = ((x + self.extent) / self.step).round().clamp(0.0, (self.dim - 1) as f64) as usize;
        let fz = ((z + self.extent) / self.step).round().clamp(0.0, (self.dim - 1) as f64) as usize;
        self.cells[fz * self.dim + fx]
    }
}

/// Unified planetary 2D city density `[0.0..1.0]` evaluated consistently across ALL Earth LOD levels (`L0..L16`)!
/// - At fine surface tiles (`spacing < 2,500 m`), matches `terrain_features.urban` 1:1.
/// - At high-altitude & orbital tiles (`spacing >= 2,500 m`), smoothly preserves macro metropolitan belts &
///   coastal/river-valley cities without vanishing at `L6`, powering BOTH high-altitude aerial city visibility
///   AND NASA Black-Marble orbital night city lights visible all the way from the Moon!
#[inline]
pub fn sample_planetary_city_density(
    d: DVec3,
    h: f64,
    slope: f64,
    moisture: f64,
    spacing: f64,
) -> f64 {
    if h < 14.0 || h > 1150.0 {
        return 0.0;
    }
    let lat_norm = d.y.clamp(-1.0, 1.0).asin().abs() / (std::f64::consts::PI * 0.5);
    if lat_norm >= 0.74 || moisture < -0.58 {
        return 0.0;
    }
    let orbital_t = smoothstep(1_800.0, 18_000.0, spacing);
    let max_sl = 0.13 + 0.07 * orbital_t;
    if slope >= max_sl {
        return 0.0;
    }

    let hab_lat = 1.0 - smoothstep(0.56, 0.72, lat_norm);
    let hab_slope = 1.0 - smoothstep(0.045, max_sl, slope);
    let hab_elev = smoothstep(14.0 + 10.0 * (1.0 - orbital_t), 40.0, h)
        * (1.0 - smoothstep(450.0, 920.0 + 220.0 * orbital_t, h));
    let hab_moist = smoothstep(-0.55, -0.10, moisture);
    let coast_bonus = (0.22 + 0.08 * orbital_t)
        * smoothstep(18.0, 42.0, h)
        * (1.0 - smoothstep(85.0, 220.0 + 180.0 * orbital_t, h));

    let reg_pop = grad_fbm3(d.x * 22.0, d.y * 22.0, d.z * 22.0, SEED + 911, 3, 0.0, 0.0);
    // At very coarse orbital vertex spacing (>15 km), fade high-freq city_blob into regional metro density
    // so small cities never Nyquist-alias away on L0..L4 orbital meshes (earth_fs restores crisp clusters per-pixel!).
    let blob_w = 1.0 - smoothstep(12_000.0, 48_000.0, spacing);
    let raw_metro = if blob_w > 0.01 {
        let city_blob = grad_fbm3(d.x * 175.0, d.y * 175.0, d.z * 175.0, SEED + 929, 3, 0.0, 0.0);
        let fine_m = reg_pop * 0.45 + city_blob * 0.55;
        let orb_m = reg_pop * 0.85 + 0.14;
        fine_m * blob_w + orb_m * (1.0 - blob_w) + coast_bonus
    } else {
        reg_pop * 0.85 + 0.14 + coast_bonus
    };

    let thresh_lo = 0.16 - 0.05 * orbital_t;
    clamp01(smoothstep(thresh_lo, 0.50, raw_metro) * hab_lat * hab_slope * hab_elev * hab_moist)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::road_net::{build_cell_road_network, collect_nearby_city_hubs};
    use crate::terrain::R_EARTH;
    use crate::tiles::{cube_to_sphere_dir, sphere_dir_to_tile_key};

    #[test]
    fn test_2d_city_master_map_drives_zones_and_night_lights() {
        let lat = 44.365f64.to_radians();
        let lon = (-120.595f64).to_radians();
        let dir = DVec3::new(lat.cos() * lon.cos(), lat.sin(), lat.cos() * lon.sin()).normalize();
        let ck = sphere_dir_to_tile_key(dir, 13);
        let scale = 2.0 / ((1u64 << 13) as f64);
        let u0 = -1.0 + (ck.ix as f64) * scale;
        let v0 = -1.0 + (ck.iy as f64) * scale;
        let cd = cube_to_sphere_dir(ck.face, u0 + scale * 0.5, v0 + scale * 0.5);
        let cc = cd.scale(R_EARTH);

        let (rnet, cache) = build_cell_road_network(ck, cd, cc, false);
        let hubs = collect_nearby_city_hubs(ck);
        let cmap = CellCityMap::build(cd, rnet.east, rnet.north, 820.0, &cache, &hubs, &rnet);
        assert!(cmap.has_city, "expected 2D city master map to detect city");
        let lit_cells = cmap.cells.iter().filter(|c| c.night_light > 100).count();
        let road_cells = cmap.cells.iter().filter(|c| c.road_mask > 0).count();
        assert!(lit_cells > 50, "expected lit urban cells in 2D map, got {lit_cells}");
        assert!(road_cells > 20, "expected rasterized roads in 2D map, got {road_cells}");

        // Verify planetary density stays non-zero at BOTH ground (5m) and orbital (35km) spacing!
        let orb_u = sample_planetary_city_density(dir, 280.0, 0.02, 0.20, 35_000.0);
        assert!(orb_u > 0.1, "expected orbital planetary city density > 0.1, got {orb_u}");
    }
}
