//! High-speed CubeSphere QuadTree LOD selector with frustum/horizon culling,
//! parent fallback (zero holes), front-to-back Early-Z sorting, and bounded LRU cache.

use std::collections::HashMap;
use crate::math::DVec3;
use crate::tiles::{cube_to_sphere_dir, TileKey};

#[derive(Clone, Debug)]
pub struct LodConfig {
    pub radius: f64,
    pub max_elev: f64,
    pub res: usize,
    pub tau_px: f64,
    pub cap_px: f64,
    pub max_level: u8,
    pub cache_limit: usize,
    pub build_budget_per_frame: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct FrustumPlane {
    pub n: DVec3,
    pub d: f64,
}

/// Extract 6 inward-facing frustum planes from camera basis + FOV/aspect (world-relative to body center).
pub fn build_frustum_planes(
    cam_body: DVec3,
    right: DVec3,
    up: DVec3,
    fwd: DVec3,
    fov_y: f64,
    aspect: f64,
) -> [FrustumPlane; 5] {
    let tan_v = (fov_y * 0.5).tan() * 1.12; // 12% margin to prevent popping during fast turns
    let tan_h = tan_v * aspect.max(0.2);

    let make = |n: DVec3| {
        let nn = n.normalize();
        FrustumPlane { n: nn, d: -nn.dot(cam_body) }
    };

    [
        // Near plane (in front of camera)
        make(fwd),
        // Left
        make(fwd.scale(tan_h).add(right)),
        // Right
        make(fwd.scale(tan_h).sub(right)),
        // Bottom
        make(fwd.scale(tan_v).add(up)),
        // Top
        make(fwd.scale(tan_v).sub(up)),
    ]
}

#[inline]
fn sphere_in_frustum(planes: &[FrustumPlane; 5], center: DVec3, radius: f64) -> bool {
    for p in planes {
        if p.n.dot(center) + p.d < -radius {
            return false;
        }
    }
    true
}

pub struct LodFramePlan {
    /// Tiles ready in cache to draw this frame, sorted front-to-back for Early-Z.
    pub draw_list: Vec<(TileKey, f64)>,
    /// Tiles missing from cache that should be built this frame, prioritized nearest first.
    pub build_queue: Vec<(TileKey, f64)>,
    /// Keys evicted from LRU cache this frame (so renderer can free their GPU VBO/VAO).
    pub evicted: Vec<TileKey>,
    pub max_drawn_level: u8,
}

pub struct QuadTreeLod {
    pub cfg: LodConfig,
    /// Map of resident tile keys -> last used frame counter.
    resident: HashMap<TileKey, u64>,
    frame: u64,
}

impl QuadTreeLod {
    pub fn new(cfg: LodConfig) -> Self {
        Self {
            resident: HashMap::with_capacity(cfg.cache_limit + 64),
            cfg,
            frame: 0,
        }
    }

    pub fn mark_resident(&mut self, key: TileKey) {
        self.resident.insert(key, self.frame);
    }

    pub fn is_resident(&self, key: &TileKey) -> bool {
        self.resident.contains_key(key)
    }

    pub fn resident_count(&self) -> usize {
        self.resident.len()
    }

    pub fn clear(&mut self) -> Vec<TileKey> {
        let keys: Vec<TileKey> = self.resident.keys().copied().collect();
        self.resident.clear();
        keys
    }

    /// Evaluate the quadtree for the current camera (in body-centered coordinates).
    pub fn update(
        &mut self,
        cam_body: DVec3,
        right: DVec3,
        up: DVec3,
        fwd: DVec3,
        fov_y: f64,
        aspect: f64,
        viewport_h: f64,
    ) -> LodFramePlan {
        self.frame += 1;
        let planes = build_frustum_planes(cam_body, right, up, fwd, fov_y, aspect);
        let cam_r = cam_body.len();
        let cam_dir = cam_body.normalize();
        // Horizon angle cosine + margin for mountains
        let r_max = self.cfg.radius + self.cfg.max_elev;
        let horizon_cos = if cam_r > r_max {
            (r_max / cam_r).min(1.0)
        } else {
            -0.35
        };

        let proj_scale = viewport_h / (2.0 * (fov_y * 0.5).tan());

        let mut draw_list: Vec<(TileKey, f64)> = Vec::with_capacity(256);
        let mut build_candidates: Vec<(TileKey, f64)> = Vec::with_capacity(64);
        let mut max_drawn_level: u8 = 0;

        for face in 0..6u8 {
            let root = TileKey { face, level: 0, ix: 0, iy: 0 };
            self.visit(
                root,
                cam_body,
                cam_dir,
                horizon_cos,
                &planes,
                proj_scale,
                &mut draw_list,
                &mut build_candidates,
                &mut max_drawn_level,
            );
        }

        // Sort draw list front-to-back (ascending distance) for Apple TBDR / desktop Early-Z!
        draw_list.sort_unstable_by(|a, b| a.1.total_cmp(&b.1));

        // Sort build candidates by screen-space priority (largest projected tile on screen first!)
        // so tiles right under/in front of the camera refine to maxLvl immediately even while flying fast!
        build_candidates.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        build_candidates.truncate(self.cfg.build_budget_per_frame);

        // Mark drawn tiles as touched this frame
        let f = self.frame;
        for (k, _) in &draw_list {
            if let Some(slot) = self.resident.get_mut(k) {
                *slot = f;
            }
        }

        // LRU eviction when over cache limit (never evict level 0 or tiles drawn this frame)
        let mut evicted = Vec::new();
        if self.resident.len() > self.cfg.cache_limit {
            let mut lru: Vec<(TileKey, u64)> = self
                .resident
                .iter()
                .filter(|(k, &used)| k.level > 0 && used < f)
                .map(|(&k, &used)| (k, used))
                .collect();
            lru.sort_unstable_by_key(|&(_, used)| used);
            let excess = self.resident.len().saturating_sub(self.cfg.cache_limit);
            for (k, _) in lru.into_iter().take(excess) {
                self.resident.remove(&k);
                evicted.push(k);
            }
        }

        LodFramePlan {
            draw_list,
            build_queue: build_candidates,
            evicted,
            max_drawn_level,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn visit(
        &self,
        key: TileKey,
        cam_body: DVec3,
        cam_dir: DVec3,
        horizon_cos: f64,
        planes: &[FrustumPlane; 5],
        proj_scale: f64,
        draw_list: &mut Vec<(TileKey, f64)>,
        build_candidates: &mut Vec<(TileKey, f64)>,
        max_drawn_level: &mut u8,
    ) {
        let scale = 2.0 / ((1u64 << key.level) as f64);
        let u0 = -1.0 + (key.ix as f64) * scale;
        let v0 = -1.0 + (key.iy as f64) * scale;
        let center_dir = cube_to_sphere_dir(key.face, u0 + scale * 0.5, v0 + scale * 0.5);
        let tile_center = center_dir.scale(self.cfg.radius);

        // Conservative angular / chord radius of this tile
        let chord_edge = (std::f64::consts::FRAC_PI_2 * self.cfg.radius) / ((1u64 << key.level) as f64);
        let bound_r = chord_edge * 0.85 + self.cfg.max_elev;

        // Backside horizon culling (keep level 0..1 safe for orbit silhouette)
        if key.level >= 2 {
            let ang_pad = (bound_r / self.cfg.radius).min(1.0);
            if center_dir.dot(cam_dir) < horizon_cos - ang_pad - 0.12 {
                return;
            }
        }

        // Frustum culling
        if !sphere_in_frustum(planes, tile_center, bound_r) {
            return;
        }

        let dist_center = cam_body.dist(tile_center);
        let dist_surf = (dist_center - bound_r * 0.65).max(1.0);

        // Screen-space projected tile span and geometric chord sagitta error
        let tile_px = (chord_edge / dist_surf) * proj_scale;
        let spacing = chord_edge / ((self.cfg.res.saturating_sub(1)).max(1) as f64);
        let geom_err = (spacing * spacing) / (8.0 * self.cfg.radius) + spacing * 0.06;
        let err_px = (geom_err / dist_surf) * proj_scale;

        let want_split = key.level < self.cfg.max_level
            && (tile_px > self.cfg.cap_px || err_px > self.cfg.tau_px);

        if want_split {
            let c0 = TileKey { face: key.face, level: key.level + 1, ix: key.ix * 2, iy: key.iy * 2 };
            let c1 = TileKey { face: key.face, level: key.level + 1, ix: key.ix * 2 + 1, iy: key.iy * 2 };
            let c2 = TileKey { face: key.face, level: key.level + 1, ix: key.ix * 2, iy: key.iy * 2 + 1 };
            let c3 = TileKey { face: key.face, level: key.level + 1, ix: key.ix * 2 + 1, iy: key.iy * 2 + 1 };

            let all_children_ready = self.resident.contains_key(&c0)
                && self.resident.contains_key(&c1)
                && self.resident.contains_key(&c2)
                && self.resident.contains_key(&c3);

            if all_children_ready {
                for c in [c0, c1, c2, c3] {
                    self.visit(
                        c, cam_body, cam_dir, horizon_cos, planes, proj_scale,
                        draw_list, build_candidates, max_drawn_level,
                    );
                }
                return;
            } else {
                // Request missing children while drawing this parent tile seamlessly (zero holes!)
                for c in [c0, c1, c2, c3] {
                    if !self.resident.contains_key(&c) {
                        build_candidates.push((c, tile_px));
                    }
                }
            }
        }

        if self.resident.contains_key(&key) {
            draw_list.push((key, dist_surf));
            if key.level > *max_drawn_level {
                *max_drawn_level = key.level;
            }
        } else {
            build_candidates.push((key, tile_px * 4.0));
        }
    }
}
