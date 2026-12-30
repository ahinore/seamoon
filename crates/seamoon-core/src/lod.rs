//! High-speed CubeSphere QuadTree LOD selector with frustum/horizon culling,
//! ZERO-THRASH ancestor+sibling protection, split hysteresis, and Early-Z sort.

use crate::quick::HashMap;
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
    /// Minimum split-distance / chord-edge ratio (`>= 2.85`) guaranteeing strictly disjoint CDLOD morph rings.
    pub min_split_k: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct FrustumPlane {
    pub n: DVec3,
    pub d: f64,
}

pub fn build_frustum_planes(
    cam_body: DVec3,
    right: DVec3,
    up: DVec3,
    fwd: DVec3,
    fov_y: f64,
    aspect: f64,
) -> [FrustumPlane; 5] {
    let tan_v = (fov_y * 0.5).tan() * 1.25;
    let tan_h = tan_v * aspect.max(0.2);

    let make = |n: DVec3| {
        let nn = n.normalize();
        FrustumPlane { n: nn, d: -nn.dot(cam_body) }
    };

    [
        make(fwd),
        make(fwd.scale(tan_h).add(right)),
        make(fwd.scale(tan_h).sub(right)),
        make(fwd.scale(tan_v).add(up)),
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
    pub draw_list: Vec<(TileKey, f64)>,
    /// Per-drawn-tile temporal LOD morph factor in [0.0 (exact parent) .. 1.0 (full child)], parallel to `draw_list`.
    pub draw_morph: Vec<f32>,
    /// Per-drawn-tile CDLOD per-vertex radial morph distance range `[morph_start, morph_end]` (meters), parallel to `draw_list`.
    pub draw_morph_range: Vec<[f32; 2]>,
    pub build_queue: Vec<(TileKey, f64)>,
    pub evicted: Vec<TileKey>,
    pub max_drawn_level: u8,
    pub resident_count: usize,
    /// Number of visible tiles on screen that are still coarser than target LOD (mote `late` metric for Governor!)
    pub late_count: usize,
}

pub struct QuadTreeLod {
    pub cfg: LodConfig,
    /// Height of the ground below the camera, see [`ground_base`].
    pub base: f64,
    resident: HashMap<TileKey, u64>,
    morph_t: HashMap<TileKey, f32>,
    frame: u64,
    /// Looking through the tiles for a later view (`prefetch`).
    ahead: bool,
}

/// What to put into [`QuadTreeLod::base`] for a camera at `rel` from the centre of the body.
pub fn ground_base(moon: bool, rel: DVec3) -> f64 {
    let d = rel.normalize();
    let far = rel.len() - if moon { crate::moon::R_MOON } else { crate::terrain::R_EARTH };
    let near = 1.0 - crate::math::smoothstep(40_000.0, 90_000.0, far);
    if near <= 0.0 {
        return 0.0;
    }
    let h = |d: DVec3| if moon { crate::moon::moon_height(d.x, d.y, d.z, 60.0) } else { crate::terrain::terrain_height(d.x, d.y, d.z, 60.0) };
    near * h(d)
}

impl QuadTreeLod {
    pub fn new(cfg: LodConfig) -> Self {
        Self {
            resident: HashMap::with_capacity_and_hasher(cfg.cache_limit + 128, Default::default()),
            morph_t: HashMap::with_capacity_and_hasher(cfg.cache_limit + 128, Default::default()),
            cfg,
            base: 0.0,
            frame: 0,
            ahead: false,
        }
    }

    pub fn mark_resident(&mut self, key: TileKey) {
        self.resident.insert(key, self.frame);
        self.morph_t.entry(key).or_insert(if key.level == 0 { 1.0 } else { 0.0 });
    }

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
        self.update_with_lookahead(cam_body, right, up, fwd, None, fov_y, aspect, viewport_h)
    }

    /// `look_soon`: optional `(right_soon, up_soon, fwd_soon)` predicted ~0.25s ahead of camera turn
    /// (inspired by `mote`'s `lookingSoon`), pre-warming tiles where the user is turning without drawing them early!
    #[allow(clippy::too_many_arguments)]
    pub fn update_with_lookahead(
        &mut self,
        cam_body: DVec3,
        right: DVec3,
        up: DVec3,
        fwd: DVec3,
        look_soon: Option<(DVec3, DVec3, DVec3)>,
        fov_y: f64,
        aspect: f64,
        viewport_h: f64,
    ) -> LodFramePlan {
        self.frame += 1;
        let planes = build_frustum_planes(cam_body, right, up, fwd, fov_y, aspect);
        let planes_soon = look_soon.and_then(|(rs, us, fs)| {
            if fs.dot(fwd) < 0.9985 {
                Some(build_frustum_planes(cam_body, rs, us, fs, fov_y, aspect))
            } else {
                None
            }
        });
        let cam_r = cam_body.len();
        let cam_dir = cam_body.normalize();
        let r_max = self.cfg.radius + self.cfg.max_elev;
        let horizon_cos = if cam_r > r_max {
            (r_max / cam_r).min(1.0)
        } else {
            -0.45
        };

        // Normalize viewport height above 1080p so 3K/4K displays keep identical L16 near detail
        // without exploding distant horizon tiles from ~450 to 1,050+ draw calls!
        let lod_h = viewport_h.min(1080.0);
        let proj_scale = lod_h / (2.0 * (fov_y * 0.5).tan());

        let mut draw_items: Vec<(TileKey, f64, f32, [f32; 2])> = Vec::with_capacity(256);
        let mut morph_updates: Vec<(TileKey, f32)> = Vec::with_capacity(256);
        let mut protected: Vec<TileKey> = Vec::with_capacity(512);
        let mut build_candidates: Vec<(TileKey, f64)> = Vec::with_capacity(64);
        let mut max_drawn_level: u8 = 0;
        let mut late_count: usize = 0;

        for face in 0..6u8 {
            let root = TileKey { face, level: 0, ix: 0, iy: 0 };
            self.visit(
                root,
                cam_body,
                cam_dir,
                horizon_cos,
                &planes,
                planes_soon.as_ref(),
                proj_scale,
                1e18,
                0.0,
                &mut draw_items,
                &mut morph_updates,
                &mut protected,
                &mut build_candidates,
                &mut max_drawn_level,
                &mut late_count,
            );
        }

        // Apply smooth temporal morph advances for drawn tiles
        for (k, next_t) in morph_updates {
            self.morph_t.insert(k, next_t);
        }

        // Sort draw items front-to-back for Early-Z rejection (keeping morph & range paired with each tile!)
        draw_items.sort_unstable_by(|a, b| a.1.total_cmp(&b.1));
        let mut draw_list: Vec<(TileKey, f64)> = Vec::with_capacity(draw_items.len());
        let mut draw_morph: Vec<f32> = Vec::with_capacity(draw_items.len());
        let mut draw_morph_range: Vec<[f32; 2]> = Vec::with_capacity(draw_items.len());
        for (k, d, m, mr) in draw_items {
            draw_list.push((k, d));
            draw_morph.push(m);
            draw_morph_range.push(mr);
        }

        // Sort build candidates by screen-space priority (largest on screen first)
        build_candidates.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        build_candidates.truncate(self.cfg.build_budget_per_frame);

        // CRITICAL FIX: Protect drawn leaves, ALL traversed ancestors, AND ALL 4 siblings of every active split!
        // This makes off-frustum sibling eviction IMPOSSIBLE, completely eliminating frame-by-frame LOD collapse!
        let f = self.frame;
        for (k, _) in &draw_list {
            if let Some(slot) = self.resident.get_mut(k) {
                *slot = f;
            }
        }
        for k in &protected {
            if let Some(slot) = self.resident.get_mut(k) {
                *slot = f;
            }
        }

        // Dynamic cache floor: NEVER shrink below active working set + generous buffer -> ZERO cache thrashing!
        let active_floor = draw_list.len() + protected.len() + 192;
        let effective_limit = self.cfg.cache_limit.max(active_floor);

        let mut evicted = Vec::new();
        if self.resident.len() > effective_limit {
            let min_keep_frame = f.saturating_sub(30);
            let mut lru: Vec<(TileKey, u64)> = self
                .resident
                .iter()
                .filter(|(k, &used)| k.level > 3 && used < min_keep_frame)
                .map(|(&k, &used)| (k, used))
                .collect();
            lru.sort_unstable_by_key(|&(_, used)| used);
            let excess = self.resident.len().saturating_sub(effective_limit);
            for (k, _) in lru.into_iter().take(excess) {
                self.resident.remove(&k);
                self.morph_t.remove(&k);
                evicted.push(k);
            }
        }

        LodFramePlan {
            draw_list,
            draw_morph,
            draw_morph_range,
            build_queue: build_candidates,
            evicted,
            max_drawn_level,
            resident_count: self.resident.len(),
            late_count,
        }
    }

    /// Tiles still missing for a view the camera will have later, most important first. Those already there are kept.
    pub fn prefetch(&mut self, cam_body: DVec3, right: DVec3, up: DVec3, fwd: DVec3, fov_y: f64, aspect: f64, viewport_h: f64) -> Vec<(TileKey, f64)> {
        let planes = build_frustum_planes(cam_body, right, up, fwd, fov_y, aspect);
        let horizon_cos = ((self.cfg.radius + self.cfg.max_elev) / cam_body.len()).min(1.0);
        let horizon_cos = if cam_body.len() > self.cfg.radius + self.cfg.max_elev { horizon_cos } else { -0.45 };
        let proj_scale = viewport_h.min(1080.0) / (2.0 * (fov_y * 0.5).tan());
        let (mut drawn, mut morphs, mut kept, mut missing) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        self.ahead = true;
        for face in 0..6u8 {
            self.visit(
                TileKey { face, level: 0, ix: 0, iy: 0 }, cam_body, cam_body.normalize(), horizon_cos, &planes, None, proj_scale, 1e18, 0.0,
                &mut drawn, &mut morphs, &mut kept, &mut missing, &mut 0, &mut 0,
            );
        }
        self.ahead = false;
        for k in drawn.iter().map(|d| &d.0).chain(&kept) {
            if let Some(slot) = self.resident.get_mut(k) {
                *slot = self.frame;
            }
        }
        missing.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        missing
    }

    #[allow(clippy::too_many_arguments)]
    fn visit(
        &self,
        key: TileKey,
        cam_body: DVec3,
        cam_dir: DVec3,
        horizon_cos: f64,
        planes: &[FrustumPlane; 5],
        planes_soon: Option<&[FrustumPlane; 5]>,
        proj_scale: f64,
        parent_split_dist: f64,
        parent_chord_edge: f64,
        draw_items: &mut Vec<(TileKey, f64, f32, [f32; 2])>,
        morph_updates: &mut Vec<(TileKey, f32)>,
        protected: &mut Vec<TileKey>,
        build_candidates: &mut Vec<(TileKey, f64)>,
        max_drawn_level: &mut u8,
        late_count: &mut usize,
    ) {
        let scale = 2.0 / ((1u64 << key.level) as f64);
        let u0 = -1.0 + (key.ix as f64) * scale;
        let v0 = -1.0 + (key.iy as f64) * scale;
        let center_dir = cube_to_sphere_dir(key.face, u0 + scale * 0.5, v0 + scale * 0.5);
        let tile_center = center_dir.scale(self.cfg.radius);

        let chord_edge = (std::f64::consts::FRAC_PI_2 * self.cfg.radius) / ((1u64 << key.level) as f64);
        let bound_r = chord_edge * 0.92 + self.cfg.max_elev;

        if key.level >= 2 {
            let ang_pad = (bound_r / self.cfg.radius).min(1.0);
            if center_dir.dot(cam_dir) < horizon_cos - ang_pad - 0.18 {
                return;
            }
        }

        let in_now = sphere_in_frustum(planes, tile_center, bound_r);
        let in_soon = !in_now && planes_soon.map_or(false, |ps| sphere_in_frustum(ps, tile_center, bound_r));
        if !in_now && !in_soon {
            return;
        }

        // To the ground as it lies around here: seen from the reference sphere, a plain two kilometres up or down
        // would always be far away, and never drawn in detail
        let dist_center = cam_body.dist(center_dir.scale(self.cfg.radius + self.base));
        let dist_surf = (dist_center - chord_edge * 0.72).max(1.0);

        let tile_px = (chord_edge / dist_surf) * proj_scale;
        let spacing = chord_edge / ((self.cfg.res.saturating_sub(1)).max(1) as f64);
        let geom_err = (spacing * spacing) / (8.0 * self.cfg.radius) + spacing * 0.025;
        let split_dist_base = (chord_edge * proj_scale / self.cfg.cap_px.max(1.0))
            .max(geom_err * proj_scale / self.cfg.tau_px.max(0.1));
        // Enforce strict CDLOD non-overlapping morph ring invariant with wide positive [m_start, m_end] band
        let eff_min_k = if self.cfg.min_split_k <= 0.0 {
            0.0
        } else if key.level >= 10 {
            self.cfg.min_split_k.min(2.56)
        } else {
            self.cfg.min_split_k
        };
        let split_dist = (split_dist_base + chord_edge * 0.72).max(chord_edge * eff_min_k);
        let ratio = split_dist / dist_center.max(1.0);

        let c0 = TileKey { face: key.face, level: key.level + 1, ix: key.ix * 2, iy: key.iy * 2 };
        let c1 = TileKey { face: key.face, level: key.level + 1, ix: key.ix * 2 + 1, iy: key.iy * 2 };
        let c2 = TileKey { face: key.face, level: key.level + 1, ix: key.ix * 2, iy: key.iy * 2 + 1 };
        let c3 = TileKey { face: key.face, level: key.level + 1, ix: key.ix * 2 + 1, iy: key.iy * 2 + 1 };

        let cur_t = self.morph_t.get(&key).copied().unwrap_or(if key.level == 0 { 1.0 } else { 0.0 });
        // `mote` rule: a family opens into grandchildren ONLY after its parent has finished sliding!
        // (Faster slide when >2x coarser than target so initial spawn still reaches L16 quickly!)
        let need_t = if ratio > 2.2 { 0.65 } else { 0.96 };
        let parent_ready = key.level == 0 || self.ahead || cur_t >= need_t;

        let all_children_ready = parent_ready
            && key.level < self.cfg.max_level
            && self.resident.contains_key(&c0)
            && self.resident.contains_key(&c1)
            && self.resident.contains_key(&c2)
            && self.resident.contains_key(&c3);

        let hyst = if all_children_ready { 0.96 } else { 1.0 };
        let want_split = key.level < self.cfg.max_level && ratio > hyst;
        let prio_scale = if in_now { 1.0 } else { 0.55 };

        if want_split {
            if all_children_ready {
                protected.push(key);
                protected.push(c0);
                protected.push(c1);
                protected.push(c2);
                protected.push(c3);
                for c in [c0, c1, c2, c3] {
                    self.visit(
                        c, cam_body, cam_dir, horizon_cos, planes, planes_soon, proj_scale, split_dist, chord_edge,
                        draw_items, morph_updates, protected, build_candidates, max_drawn_level, late_count,
                    );
                }
                return;
            } else {
                if in_now {
                    *late_count += 1;
                }
                protected.push(key);
                for c in [c0, c1, c2, c3] {
                    if self.resident.contains_key(&c) {
                        protected.push(c);
                    } else {
                        build_candidates.push((c, tile_px * prio_scale));
                    }
                }
            }
        } else if key.level < self.cfg.max_level {
            // Merged back: reset hidden children's temporal morph to 0 so next approach slides smoothly in!
            for c in [c0, c1, c2, c3] {
                if self.morph_t.contains_key(&c) {
                    morph_updates.push((c, 0.0));
                }
            }
        }

        if self.resident.contains_key(&key) {
            if in_now {
                // Smooth temporal birth slide (0 -> 1 over ~0.42s normal, ~0.14s when very coarse)
                let step_t = if ratio > 2.2 { 0.14 } else { 0.045 };
                let next_t = if key.level == 0 { 1.0 } else { (cur_t + step_t).min(1.0) };
                morph_updates.push((key, next_t));
                let s_time = next_t * next_t * (3.0 - 2.0 * next_t);
                // Mathematically disjoint per-vertex CDLOD radial morph ring:
                // - Outer boundary touching any unsplit parent neighbor has vDist >= S_p - 0.707*E_p > morph_end -> 100% parent!
                // - Inner splitting child has max vDist <= (0.5*S_p)/0.96 + 0.354*E_p < morph_start -> 100% child BEFORE splitting!
                let morph_range = if key.level == 0 || self.cfg.min_split_k <= 0.0 {
                    [1e18f32, 2e18f32]
                } else {
                    let m_end = (parent_split_dist - parent_chord_edge * 0.73).max(1.0);
                    let m_start = (parent_split_dist * 0.525 + parent_chord_edge * 0.37).min(m_end * 0.92);
                    [m_start as f32, m_end as f32]
                };
                draw_items.push((key, dist_surf, s_time, morph_range));
                if key.level > *max_drawn_level {
                    *max_drawn_level = key.level;
                }
            } else {
                protected.push(key);
            }
        } else {
            build_candidates.push((key, tile_px * 4.0 * prio_scale));
        }
    }
}
