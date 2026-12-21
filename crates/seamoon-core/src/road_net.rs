//! Procedural Organic Road-Growth Simulator, Inter-City Expressways & 3D River Viaduct Bridges.
//!
//! Architecture ("Roads First, Parcels Second"):
//! 1. **Macro City Hub Graph (L10 regions)**: Deterministically discovers nearby urban centers
//!    within ~3–18 km and connects neighboring cities with gently curving 4-lane Expressways.
//! 2. **Organic City Street Growth**: Inside each urban L13 cell, simulates organic street
//!    expansion from local growth hubs along terrain contours with irregular branching angles
//!    (72°–108° & historic forks), varying block lengths, T-junctions, cul-de-sacs & loops —
//!    completely replacing rigid checkerboards!
//! 3. **Automatic River & Valley Viaduct Bridges**: Whenever an expressway or arterial crosses
//!    a river (`river > 0.08`) or valley hollow, automatically elevates the roadway into a smooth
//!    3D concrete girder viaduct with safety parapets, approach ramps, and riverbed piers!
//! 4. **Zero-Overlap Clearance API**: Exposes exact 2D segment clearance (`min_dist_to_roads`)
//!    so `scatter.rs` places voxel buildings and park trees strictly inside non-road parcels
//!    aligned parallel to their bordering curved street!

use crate::math::DVec3;
use crate::noise::{grad_fbm3, hash3a};
use crate::terrain::{terrain_features, terrain_height, terrain_moisture, R_EARTH, SEED};
use crate::tiles::{cube_to_sphere_dir, TileKey};

/// Road vertex stride: `pos3 + norm3 + u_across1 + v_along1 + kind1 = 9` floats (36 bytes).
/// `kind`:
/// - `0.0`: Local collector street (2-lane grey asphalt + curbs)
/// - `1.0`: Major urban arterial boulevard (dark asphalt + dashed yellow divider + sidewalks)
/// - `2.0`: Inter-city 4-lane Expressway / Highway (wide dark asphalt + double yellow + white shoulders)
/// - `3.0`: Concrete bridge pier / girder underside / embankment skirt / safety parapet
/// - `4.0`: Intersection crosswalk zone
pub const ROAD_VERTEX_STRIDE: usize = 9;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum RoadKind {
    Local = 0,
    Arterial = 1,
    Highway = 2,
}

impl RoadKind {
    #[inline]
    pub fn half_width(self) -> f64 {
        match self {
            RoadKind::Local => 4.2,
            RoadKind::Arterial => 6.8,
            RoadKind::Highway => 9.5,
        }
    }

    #[inline]
    pub fn shader_id(self) -> f32 {
        match self {
            RoadKind::Local => 0.0,
            RoadKind::Arterial => 1.0,
            RoadKind::Highway => 2.0,
        }
    }
}

/// A 2D-tangent-plane road segment relative to `cell_center` `(east, north)` meters.
#[derive(Clone, Copy)]
pub struct RoadSegment {
    pub x0: f64,
    pub z0: f64,
    pub x1: f64,
    pub z1: f64,
    pub half_w: f64,
    pub kind: RoadKind,
    pub is_bridge: bool,
}

impl RoadSegment {
    #[inline]
    pub fn len(&self) -> f64 {
        (self.x1 - self.x0).hypot(self.z1 - self.z0)
    }

    #[inline]
    pub fn dist_to_point(&self, px: f64, pz: f64) -> f64 {
        let vx = self.x1 - self.x0;
        let vz = self.z1 - self.z0;
        let l2 = vx * vx + vz * vz;
        if l2 < 1e-6 {
            return (px - self.x0).hypot(pz - self.z0);
        }
        let t = (((px - self.x0) * vx + (pz - self.z0) * vz) / l2).clamp(0.0, 1.0);
        let cx = self.x0 + vx * t;
        let cz = self.z0 + vz * t;
        (px - cx).hypot(pz - cz)
    }
}

pub struct CellRoadNetwork {
    /// Fine terrain-draped sub-segments (~15m) for exact 2D collision clearance!
    pub segments: Vec<RoadSegment>,
    /// Macro street block edges (45..95m) used by `scatter.rs` for road-fronting parcel placement!
    pub lot_edges: Vec<RoadSegment>,
    pub verts: Vec<f32>,
    pub indices: Vec<u32>,
    pub east: DVec3,
    pub north: DVec3,
    pub up: DVec3,
}

impl CellRoadNetwork {
    pub fn empty(up: DVec3) -> Self {
        let ref_a = if up.y.abs() < 0.92 { DVec3::Y } else { DVec3::X };
        let east = ref_a.cross(up).normalize();
        let north = up.cross(east).normalize();
        Self {
            segments: Vec::new(),
            lot_edges: Vec::new(),
            verts: Vec::new(),
            indices: Vec::new(),
            east,
            north,
            up,
        }
    }

    /// Returns `true` if a circular footprint `(px, pz, radius)` is strictly clear of EVERY road & highway!
    pub fn is_clear_of_roads(&self, px: f64, pz: f64, radius: f64, margin: f64) -> bool {
        for seg in &self.segments {
            let min_clear = seg.half_w + radius + margin + if seg.is_bridge { 4.0 } else { 0.0 };
            if seg.dist_to_point(px, pz) < min_clear {
                return false;
            }
        }
        true
    }
}

/// Convert local tangent `(x, z)` meters around `cell_dir` onto exact unit sphere direction.
#[inline]
fn tangent_to_dir(cell_dir: DVec3, east: DVec3, north: DVec3, x: f64, z: f64) -> DVec3 {
    cell_dir
        .scale(R_EARTH)
        .add(east.scale(x))
        .add(north.scale(z))
        .normalize()
}

/// Sample fast terrain height & slope at `(x, z)` in cell tangent space.
#[inline]
fn sample_ground(cell_dir: DVec3, east: DVec3, north: DVec3, x: f64, z: f64) -> (DVec3, f64, f64, f64, f64, f64) {
    let d = tangent_to_dir(cell_dir, east, north, x, z);
    let h = terrain_height(d.x, d.y, d.z, 5.45);
    let de = tangent_to_dir(cell_dir, east, north, x + 22.0, z);
    let dn = tangent_to_dir(cell_dir, east, north, x, z + 22.0);
    let he = terrain_height(de.x, de.y, de.z, 5.45);
    let hn = terrain_height(dn.x, dn.y, dn.z, 5.45);
    let slope = (he - h).abs().max((hn - h).abs()) / 22.0;
    let m = terrain_moisture(d.x, d.y, d.z);
    let f = terrain_features(d.x, d.y, d.z, h, slope, m);
    (d, h, slope, m, f.urban, f.river)
}

/// Find a deterministic urban hub inside a macro Level-11 tile (~6.2 km) if one exists.
/// Cached in a lightweight thread-local table so adjacent L13 cells reuse all 25 L11 hubs in O(1)!
fn find_l11_city_hub(face: u8, ix: i32, iy: i32) -> Option<(DVec3, f64)> {
    use std::cell::RefCell;
    use std::collections::HashMap;
    thread_local! {
        static HUB_CACHE: RefCell<HashMap<(u8, i32, i32), Option<(DVec3, f64)>>> =
            RefCell::new(HashMap::with_capacity(256));
    }

    let n = 1i32 << 11;
    if ix < 0 || iy < 0 || ix >= n || iy >= n {
        return None;
    }
    if let Some(hit) = HUB_CACHE.with(|c| c.borrow().get(&(face, ix, iy)).copied()) {
        return hit;
    }

    let scale = 2.0 / (n as f64);
    let u0 = -1.0 + (ix as f64) * scale;
    let v0 = -1.0 + (iy as f64) * scale;
    let mut best: Option<(DVec3, f64)> = None;
    // Fast 3x3 probe across the ~6.2 km macro tile
    for py in 0..3 {
        for px in 0..3 {
            let u = u0 + ((px as f64) + 0.5) * (scale / 3.0);
            let v = v0 + ((py as f64) + 0.5) * (scale / 3.0);
            let d = cube_to_sphere_dir(face, u, v);
            let h = terrain_height(d.x, d.y, d.z, 25.0);
            if h < 24.0 || h > 880.0 {
                continue;
            }
            let eps = 35.0 / R_EARTH;
            let t1 = if d.y.abs() < 0.9 { DVec3::Y.cross(d).normalize() } else { DVec3::X.cross(d).normalize() };
            let t2 = d.cross(t1).normalize();
            let d1 = d.add(t1.scale(eps)).normalize();
            let d2 = d.add(t2.scale(eps)).normalize();
            let h1 = terrain_height(d1.x, d1.y, d1.z, 25.0);
            let h2 = terrain_height(d2.x, d2.y, d2.z, 25.0);
            let slope = (h1 - h).abs().max((h2 - h).abs()) / 35.0;
            if slope > 0.13 {
                continue;
            }
            let m = terrain_moisture(d.x, d.y, d.z);
            let f = terrain_features(d.x, d.y, d.z, h, slope, m);
            if f.urban > 0.22 && best.map_or(true, |b| f.urban > b.1) {
                best = Some((d, f.urban));
            }
        }
    }
    HUB_CACHE.with(|c| {
        let mut map = c.borrow_mut();
        if map.len() > 2048 {
            map.clear();
        }
        map.insert((face, ix, iy), best);
    });
    best
}

/// Emit a 3D road/highway/bridge polyline (smoothly draped on terrain OR elevated into a
/// concrete viaduct bridge with piers & safety guardrails over rivers and valleys!).
#[allow(clippy::too_many_arguments)]
fn emit_road_polyline(
    net: &mut CellRoadNetwork,
    cell_center: DVec3,
    cell_dir: DVec3,
    pts: &[(f64, f64)],
    kind: RoadKind,
) {
    if pts.len() < 2 {
        return;
    }
    let hw = kind.half_width();
    let east = net.east;
    let north = net.north;
    let up = net.up;

    // 1. Resample polyline cleanly into ~16m sub-samples with exact terrain heights & river flags
    struct Sample {
        x: f64,
        z: f64,
        d: DVec3,
        ground_h: f64,
        deck_h: f64,
        river: f64,
        is_bridge: bool,
        s_along: f64,
    }
    let mut samples: Vec<Sample> = Vec::with_capacity(pts.len() * 4);
    let mut s_acc = 0.0f64;
    let sub_len = if kind == RoadKind::Highway { 20.0 } else { 15.0 };

    for i in 0..(pts.len() - 1) {
        let (x0, z0) = pts[i];
        let (x1, z1) = pts[i + 1];
        let seg_l = (x1 - x0).hypot(z1 - z0);
        if seg_l < 1.0 {
            continue;
        }
        let steps = ((seg_l / sub_len).ceil() as usize).max(1);
        let start_k = if i == 0 { 0 } else { 1 };
        let rx = -(z1 - z0) / seg_l;
        let rz = (x1 - x0) / seg_l;
        for k in start_k..=steps {
            let t = (k as f64) / (steps as f64);
            let x = x0 + (x1 - x0) * t;
            let z = z0 + (z1 - z0) * t;
            if let Some(prev) = samples.last() {
                s_acc += (x - prev.x).hypot(z - prev.z);
            }
            let d = tangent_to_dir(cell_dir, east, north, x, z);
            let gh_c = terrain_height(d.x, d.y, d.z, 5.45);
            // Sample BOTH uphill & downhill road edges across +/-hw so road decks NEVER clip into side-slopes!
            let dl = tangent_to_dir(cell_dir, east, north, x - rx * hw, z - rz * hw);
            let dr = tangent_to_dir(cell_dir, east, north, x + rx * hw, z + rz * hw);
            let gh_edge = gh_c
                .max(terrain_height(dl.x, dl.y, dl.z, 5.45))
                .max(terrain_height(dr.x, dr.y, dr.z, 5.45));
            let m = terrain_moisture(d.x, d.y, d.z);
            let f = terrain_features(d.x, d.y, d.z, gh_c.max(2.0), 0.04, m);
            let wet = f.river > 0.07 || gh_c < 4.5;
            samples.push(Sample {
                x,
                z,
                d,
                ground_h: gh_edge,
                deck_h: gh_edge + 0.55,
                river: f.river,
                is_bridge: wet,
                s_along: s_acc,
            });
        }
    }
    if samples.len() < 2 {
        return;
    }

    // Record macro non-bridge urban block edges (45..95m) for parcel-first building placement!
    if kind != RoadKind::Highway {
        for i in 0..(pts.len() - 1) {
            let (x0, z0) = pts[i];
            let (x1, z1) = pts[i + 1];
            if (x1 - x0).hypot(z1 - z0) >= 18.0 {
                // Check if midpoint is wet/bridge
                let dm = tangent_to_dir(cell_dir, east, north, 0.5 * (x0 + x1), 0.5 * (z0 + z1));
                let hm = terrain_height(dm.x, dm.y, dm.z, 5.45);
                let mm = terrain_moisture(dm.x, dm.y, dm.z);
                let fm = terrain_features(dm.x, dm.y, dm.z, hm.max(2.0), 0.04, mm);
                let br = fm.river > 0.07 || hm < 18.0;
                net.lot_edges.push(RoadSegment {
                    x0,
                    z0,
                    x1,
                    z1,
                    half_w: hw,
                    kind,
                    is_bridge: br,
                });
            }
        }
    }

    // 2. Detect contiguous river/valley spans and elevate them into smooth arched viaduct bridges!
    // Also bridge sharp narrow hollows where ground dips > 5m below neighbors on highways/arterials!
    if kind != RoadKind::Local && samples.len() >= 4 {
        let n = samples.len();
        // Mark narrow dips as bridge spans too
        let orig_h: Vec<f64> = samples.iter().map(|s| s.ground_h).collect();
        for i in 1..(n - 1) {
            let i0 = i.saturating_sub(3);
            let i1 = (i + 3).min(n - 1);
            let avg_bank = 0.5 * (orig_h[i0] + orig_h[i1]);
            if avg_bank - orig_h[i] > 5.5 || samples[i].river > 0.07 || samples[i].ground_h < 4.5 {
                samples[i].is_bridge = true;
            }
        }
        // Expand bridge spans into smooth approach ramps (+2 samples on each side)
        let mut i = 0;
        while i < n {
            if !samples[i].is_bridge {
                i += 1;
                continue;
            }
            let mut j = i;
            while j < n && samples[j].is_bridge {
                j += 1;
            }
            let a = i.saturating_sub(2);
            let b = (j + 1).min(n - 1);
            let h_a = samples[a].ground_h.max(8.0) + 0.24;
            let h_b = samples[b].ground_h.max(8.0) + 0.24;
            let span_len = (samples[b].s_along - samples[a].s_along).max(1.0);
            let clearance = if kind == RoadKind::Highway { 12.0 } else { 8.5 };
            let arch_h = (span_len * 0.032).clamp(2.5, clearance);
            for k in a..=b {
                let u = ((samples[k].s_along - samples[a].s_along) / span_len).clamp(0.0, 1.0);
                let lin = h_a + (h_b - h_a) * u;
                // Smooth sin^2 arch lift so approach ramps meet ground tangentially!
                let s = (u * std::f64::consts::PI).sin();
                let deck = (lin + arch_h * s * s).max(samples[k].ground_h.max(0.0) + if samples[k].is_bridge { 6.5 } else { 0.24 });
                samples[k].deck_h = deck;
                if deck - samples[k].ground_h > 1.8 {
                    samples[k].is_bridge = true;
                }
            }
            i = j;
        }
    } else {
        // Gentle 3-tap vertical smoothing on ground streets so road ribbons sit cleanly above L16 side-slopes!
        let orig: Vec<f64> = samples.iter().map(|s| s.ground_h).collect();
        for i in 1..(samples.len() - 1) {
            let sm = 0.25 * orig[i - 1] + 0.50 * orig[i] + 0.25 * orig[i + 1];
            samples[i].deck_h = sm.max(orig[i]) + 0.55;
        }
    }

    // Record road segments for zero-overlap building parcel placement!
    for i in 0..(samples.len() - 1) {
        net.segments.push(RoadSegment {
            x0: samples[i].x,
            z0: samples[i].z,
            x1: samples[i + 1].x,
            z1: samples[i + 1].z,
            half_w: hw,
            kind,
            is_bridge: samples[i].is_bridge || samples[i + 1].is_bridge,
        });
    }

    // 3. Emit 3D Road Deck + Side Curbs / Skirts (or Bridge Box Girder + Guardrails + Piers!)
    let push_quad = |verts: &mut Vec<f32>,
                     indices: &mut Vec<u32>,
                     p0: DVec3,
                     p1: DVec3,
                     p2: DVec3,
                     p3: DVec3,
                     n: DVec3,
                     uv0: [f32; 2],
                     uv1: [f32; 2],
                     uv2: [f32; 2],
                     uv3: [f32; 2],
                     k_id: f32| {
        let base = (verts.len() / ROAD_VERTEX_STRIDE) as u32;
        let nf = [n.x as f32, n.y as f32, n.z as f32];
        for (p, uv) in [(p0, uv0), (p1, uv1), (p2, uv2), (p3, uv3)] {
            verts.extend_from_slice(&[
                p.x as f32, p.y as f32, p.z as f32,
                nf[0], nf[1], nf[2],
                uv[0], uv[1], k_id,
            ]);
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    };

    let k_road = kind.shader_id();
    let k_concrete = 3.0f32;
    let mut next_pier_s = 18.0f64;

    for i in 0..(samples.len() - 1) {
        let s0 = &samples[i];
        let s1 = &samples[i + 1];
        let dx = s1.x - s0.x;
        let dz = s1.z - s0.z;
        let len = dx.hypot(dz);
        if len < 0.5 {
            continue;
        }
        let dir = east.scale(dx / len).add(north.scale(dz / len)).normalize();
        let right = dir.cross(up).normalize();

        let c0 = s0.d.scale(R_EARTH + s0.deck_h).sub(cell_center);
        let c1 = s1.d.scale(R_EARTH + s1.deck_h).sub(cell_center);
        let l0 = c0.sub(right.scale(hw));
        let r0 = c0.add(right.scale(hw));
        let l1 = c1.sub(right.scale(hw));
        let r1 = c1.add(right.scale(hw));

        // Top roadway deck (CCW outward facing +up: l0 -> r0 -> r1 -> l1? Check: (r0-l0) x (r1-l0) = right x dir = -up!
        // Since right = dir x up, dir x right = -up, right x dir = +up! Wait: right = dir x up => right x dir = (dir x up) x dir = +up!
        // Let's verify: east=(1,0,0), north=(0,0,-1), up=(0,1,0). If dir=north=(0,0,-1), right = north x up = (1,0,0) = east.
        // Then (r0 - l0) = +east, (r1 - l0) = +east + north. east x north = (1,0,0) x (0,0,-1) = (0, +1, 0) = +up!! EXACT CCW!)
        let v0 = s0.s_along as f32;
        let v1 = s1.s_along as f32;
        push_quad(
            &mut net.verts, &mut net.indices,
            l0, r0, r1, l1,
            up,
            [-1.0, v0], [1.0, v0], [1.0, v1], [-1.0, v1],
            k_road,
        );

        let is_br = s0.is_bridge || s1.is_bridge;
        if is_br {
            // Elevated Viaduct Bridge: raised concrete guardrails (+1.1m) + thick box girder sides (-1.5m) + underside!
            let rail_h = 1.15;
            let deck_thick = 1.45;
            let l0_top = l0.add(up.scale(rail_h));
            let l1_top = l1.add(up.scale(rail_h));
            let r0_top = r0.add(up.scale(rail_h));
            let r1_top = r1.add(up.scale(rail_h));
            let l0_bot = l0.sub(up.scale(deck_thick));
            let l1_bot = l1.sub(up.scale(deck_thick));
            let r0_bot = r0.sub(up.scale(deck_thick));
            let r1_bot = r1.sub(up.scale(deck_thick));

            // Left outer parapet + girder face (normal = -right)
            push_quad(&mut net.verts, &mut net.indices, l1_bot, l0_bot, l0_top, l1_top, right.scale(-1.0), [0.0, v1], [0.0, v0], [1.0, v0], [1.0, v1], k_concrete);
            // Left inner guardrail face (normal = +right)
            push_quad(&mut net.verts, &mut net.indices, l0, l1, l1_top, l0_top, right, [0.0, v0], [0.0, v1], [1.0, v1], [1.0, v0], k_concrete);
            // Right outer parapet + girder face (normal = +right)
            push_quad(&mut net.verts, &mut net.indices, r0_bot, r1_bot, r1_top, r0_top, right, [0.0, v0], [0.0, v1], [1.0, v1], [1.0, v0], k_concrete);
            // Right inner guardrail face (normal = -right)
            push_quad(&mut net.verts, &mut net.indices, r1, r0, r0_top, r1_top, right.scale(-1.0), [0.0, v1], [0.0, v0], [1.0, v0], [1.0, v1], k_concrete);
            // Box girder underside (normal = -up)
            push_quad(&mut net.verts, &mut net.indices, r0_bot, l0_bot, l1_bot, r1_bot, up.scale(-1.0), [0.0, v0], [1.0, v0], [1.0, v1], [0.0, v1], k_concrete);

            // Concrete bridge piers every ~34m dropping cleanly into riverbed / valley floor!
            if s1.s_along >= next_pier_s && (s1.deck_h - s1.ground_h) > 2.4 {
                next_pier_s = s1.s_along + 34.0;
                let pier_w = if kind == RoadKind::Highway { 1.4 } else { 1.05 };
                let pier_drop = (s1.deck_h - s1.ground_h).max(3.0) + 4.0;
                let offsets: &[f64] = if kind == RoadKind::Highway { &[-hw * 0.52, hw * 0.52] } else { &[0.0] };
                for &poff in offsets {
                    let pc_top = c1.add(right.scale(poff)).sub(up.scale(deck_thick * 0.8));
                    let pc_bot = pc_top.sub(up.scale(pier_drop));
                    let p_fl_t = pc_top.sub(right.scale(pier_w)).add(dir.scale(pier_w));
                    let p_fr_t = pc_top.add(right.scale(pier_w)).add(dir.scale(pier_w));
                    let p_bl_t = pc_top.sub(right.scale(pier_w)).sub(dir.scale(pier_w));
                    let p_br_t = pc_top.add(right.scale(pier_w)).sub(dir.scale(pier_w));
                    let p_fl_b = pc_bot.sub(right.scale(pier_w)).add(dir.scale(pier_w));
                    let p_fr_b = pc_bot.add(right.scale(pier_w)).add(dir.scale(pier_w));
                    let p_bl_b = pc_bot.sub(right.scale(pier_w)).sub(dir.scale(pier_w));
                    let p_br_b = pc_bot.add(right.scale(pier_w)).sub(dir.scale(pier_w));
                    // 4 vertical pier faces (strictly CCW outward!)
                    push_quad(&mut net.verts, &mut net.indices, p_fr_b, p_fl_b, p_fl_t, p_fr_t, dir, [0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], k_concrete);
                    push_quad(&mut net.verts, &mut net.indices, p_bl_b, p_br_b, p_br_t, p_bl_t, dir.scale(-1.0), [0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], k_concrete);
                    push_quad(&mut net.verts, &mut net.indices, p_br_b, p_fr_b, p_fr_t, p_br_t, right, [0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], k_concrete);
                    push_quad(&mut net.verts, &mut net.indices, p_fl_b, p_bl_b, p_bl_t, p_fl_t, right.scale(-1.0), [0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], k_concrete);
                }
            }
        } else {
            // Ground road curb & embankment skirt (-2.4m into terrain -> ZERO floating edges on side-slopes!)
            let drop = 2.4;
            let l0_b = l0.sub(up.scale(drop));
            let l1_b = l1.sub(up.scale(drop));
            let r0_b = r0.sub(up.scale(drop));
            let r1_b = r1.sub(up.scale(drop));
            push_quad(&mut net.verts, &mut net.indices, l1_b, l0_b, l0, l1, right.scale(-1.0), [0.0, v1], [0.0, v0], [1.0, v0], [1.0, v1], k_concrete);
            push_quad(&mut net.verts, &mut net.indices, r0_b, r1_b, r1, r0, right, [0.0, v0], [0.0, v1], [1.0, v1], [1.0, v0], k_concrete);
        }
    }
}

/// Generate the complete Road-First network for a canonical L13 cell:
/// 1. Inter-city curved 4-lane Expressways connecting nearby L11 city hubs (2.2–18.5 km, with river bridges!)
/// 2. Organic simulated urban road growth (curving arterials, irregular collector streets, T-junctions & cul-de-sacs!)
pub fn build_cell_road_network(key: TileKey, cell_dir: DVec3, cell_center: DVec3, mobile: bool) -> CellRoadNetwork {
    let mut net = CellRoadNetwork::empty(cell_dir);
    let east = net.east;
    let north = net.north;

    let half_cell_m = (std::f64::consts::FRAC_PI_2 * R_EARTH / ((1u64 << key.level) as f64)) * 0.56;

    // ------------------------------------------------------------------
    // 1. Inter-City 4-Lane Expressways (L11 macro city hub graph, ~6.2 km grid, +/-2 = 31 km!)
    // ------------------------------------------------------------------
    let shift = key.level.saturating_sub(11);
    let mx = (key.ix >> shift) as i32;
    let my = (key.iy >> shift) as i32;
    let mut hubs: Vec<(DVec3, f64, i32, i32)> = Vec::with_capacity(25);
    for dy in -2..=2 {
        for dx in -2..=2 {
            if let Some((hd, u)) = find_l11_city_hub(key.face, mx + dx, my + dy) {
                hubs.push((hd, u, mx + dx, my + dy));
            }
        }
    }

    // Connect nearby hubs (2.2 km .. 18.5 km) with smooth terrain-weaving curved expressways!
    if hubs.len() >= 2 {
        for i in 0..hubs.len() {
            // Find up to 2 nearest neighbors for hub `i` (deterministic undirected edge i < j)
            let mut nbrs: Vec<(usize, f64)> = Vec::new();
            for j in 0..hubs.len() {
                if i == j {
                    continue;
                }
                let dist_m = hubs[i].0.dist(hubs[j].0) * R_EARTH;
                if dist_m > 2_200.0 && dist_m < 18_500.0 {
                    nbrs.push((j, dist_m));
                }
            }
            nbrs.sort_unstable_by(|a, b| a.1.total_cmp(&b.1));
            for &(j, dist_m) in nbrs.iter().take(2) {
                if j < i {
                    continue;
                }
                let p0_rel = hubs[i].0.scale(R_EARTH).sub(cell_center);
                let p1_rel = hubs[j].0.scale(R_EARTH).sub(cell_center);
                let a = (p0_rel.dot(east), p0_rel.dot(north));
                let b = (p1_rel.dot(east), p1_rel.dot(north));

                // Quick bounding-box reject if highway spline doesn't come near this L13 cell!
                let bow = dist_m * 0.16;
                let min_x = a.0.min(b.0) - bow - half_cell_m - 120.0;
                let max_x = a.0.max(b.0) + bow + half_cell_m + 120.0;
                let min_z = a.1.min(b.1) - bow - half_cell_m - 120.0;
                let max_z = a.1.max(b.1) + bow + half_cell_m + 120.0;
                if 0.0 < min_x || 0.0 > max_x || 0.0 < min_z || 0.0 > max_z {
                    continue;
                }

                // Organic quadratic Bezier highway curving smoothly around hills
                let edge_seed = hubs[i].2 * 73856093 ^ hubs[i].3 * 19349663 ^ hubs[j].2 * 83492791 ^ hubs[j].3 * 297121507;
                let bend_sgn = (hash3a(hubs[i].2, hubs[j].3, 1, edge_seed) - 0.5) * 2.0;
                let dx = b.0 - a.0;
                let dz = b.1 - a.1;
                let len = dx.hypot(dz).max(1.0);
                let px = -dz / len;
                let pz = dx / len;
                let ctrl = (
                    0.5 * (a.0 + b.0) + px * (dist_m * 0.13 * bend_sgn),
                    0.5 * (a.1 + b.1) + pz * (dist_m * 0.13 * bend_sgn),
                );

                // Clip spline points to current L13 cell (+/- half_cell_m + 90m overlap!)
                let n_steps = ((dist_m / 65.0).ceil() as usize).clamp(16, 260);
                let clip = half_cell_m + 90.0;
                let mut run: Vec<(f64, f64)> = Vec::new();
                for s in 0..=n_steps {
                    let t = (s as f64) / (n_steps as f64);
                    let omt = 1.0 - t;
                    let x = omt * omt * a.0 + 2.0 * omt * t * ctrl.0 + t * t * b.0;
                    let z = omt * omt * a.1 + 2.0 * omt * t * ctrl.1 + t * t * b.1;
                    if x.abs() <= clip && z.abs() <= clip {
                        run.push((x, z));
                    } else if run.len() >= 2 {
                        emit_road_polyline(&mut net, cell_center, cell_dir, &run, RoadKind::Highway);
                        run.clear();
                    } else {
                        run.clear();
                    }
                }
                if run.len() >= 2 {
                    emit_road_polyline(&mut net, cell_center, cell_dir, &run, RoadKind::Highway);
                }
            }
        }
    }

    // ------------------------------------------------------------------
    // 2. Organic Urban Road Growth Simulation (Curved Arterials + Irregular Streets!)
    // ------------------------------------------------------------------
    // Check if this L13 cell has buildable urban land (3x3 quick probe)
    let mut seeds: Vec<(f64, f64, f64)> = Vec::new();
    let probe_step = half_cell_m * 0.62;
    for py in -1..=1 {
        for px in -1..=1 {
            let x = (px as f64) * probe_step;
            let z = (py as f64) * probe_step;
            let (_, h, slope, _, urban, river) = sample_ground(cell_dir, east, north, x, z);
            if urban > 0.14 && h >= 24.0 && h < 900.0 && slope < 0.125 && river < 0.08 {
                seeds.push((x, z, urban));
            }
        }
    }
    if seeds.is_empty() {
        return net;
    }
    // Sort highest-urban growth hubs first (city grows organically outward from downtown!)
    seeds.sort_unstable_by(|a, b| b.2.total_cmp(&a.2));

    let cell_seed = ((key.face as i32) * 73856093) ^ ((key.ix as i32).wrapping_mul(83492791)) ^ ((key.iy as i32).wrapping_mul(297121507));

    #[derive(Clone, Copy)]
    struct GrowthRay {
        x: f64,
        z: f64,
        ang: f64,
        kind: RoadKind,
        depth: u8,
        steps_left: u8,
    }

    let mut nodes: Vec<(f64, f64)> = Vec::new();
    let mut queue: std::collections::VecDeque<GrowthRay> = std::collections::VecDeque::with_capacity(140);

    // Seed primary arterial spokes from up to 5 urban centers across the cell using BFS for rich organic street webs!
    let max_seeds = if mobile { 3 } else { 5 };
    for (si, &(sx, sz, _)) in seeds.iter().take(max_seeds).enumerate() {
        let base_ang = grad_fbm3(
            cell_dir.x * 160.0,
            cell_dir.y * 160.0,
            cell_dir.z * 160.0,
            SEED + 2111,
            2,
            0.0,
            0.0,
        ) * std::f64::consts::PI
            + (si as f64) * 0.55;
        nodes.push((sx, sz));
        let spoke_n = if si < 2 { 4 } else { 3 };
        for k in 0..spoke_n {
            let jitter = (hash3a(si as i32, k as i32, 3, cell_seed) - 0.5) * 0.36;
            let ang = base_ang + (k as f64) * (std::f64::consts::TAU / (spoke_n as f64)) + jitter;
            queue.push_back(GrowthRay {
                x: sx,
                z: sz,
                ang,
                kind: if si < 2 { RoadKind::Arterial } else { RoadKind::Local },
                depth: 0,
                steps_left: if mobile { 7 } else { 9 },
            });
        }
    }

    let max_polylines = if mobile { 54 } else { 110 };
    let mut emitted_lines = 0usize;
    let bound = half_cell_m * 0.96;
    let mut ray_id = 0i32;

    while let Some(mut ray) = queue.pop_front() {
        if emitted_lines >= max_polylines || ray.steps_left == 0 {
            continue;
        }
        ray_id += 1;
        let mut poly: Vec<(f64, f64)> = Vec::with_capacity(12);
        poly.push((ray.x, ray.z));

        for step_i in 0..ray.steps_left {
            let r1 = hash3a(ray_id, step_i as i32, 11, cell_seed);
            let r2 = hash3a(ray_id, step_i as i32, 23, cell_seed);
            let step_len = match ray.kind {
                RoadKind::Arterial => 62.0 + 34.0 * r1,
                _ => 46.0 + 30.0 * r1,
            };

            // Organic terrain-contour curvature + smooth Perlin street flow (NEVER rigid grid!)
            let d_cur = tangent_to_dir(cell_dir, east, north, ray.x, ray.z);
            let flow = grad_fbm3(d_cur.x * 650.0, d_cur.y * 650.0, d_cur.z * 650.0, SEED + 2237, 2, 0.0, 0.0);
            let curve = flow * 0.28 + (r2 - 0.5) * 0.22;
            let mut next_ang = ray.ang + curve;
            let mut nx = ray.x + next_ang.cos() * step_len;
            let mut nz = ray.z + next_ang.sin() * step_len;

            if nx.abs() > bound || nz.abs() > bound {
                break;
            }

            // Probe target ground; if steep or river, try gentle contour bend or build an arterial river bridge!
            let (_, nh, nslope, _, nurban, nriver) = sample_ground(cell_dir, east, north, nx, nz);
            let mut ok = nh >= 23.0 && nh < 900.0 && nslope < 0.135 && (nurban > 0.11 || ray.kind == RoadKind::Arterial);

            // Arterials can bridge across rivers cleanly to connect both riverbanks!
            if nriver > 0.08 && ray.kind == RoadKind::Arterial {
                // Probe 2 steps ahead for opposite buildable bank
                let bx = ray.x + next_ang.cos() * (step_len * 2.4);
                let bz = ray.z + next_ang.sin() * (step_len * 2.4);
                if bx.abs() <= bound && bz.abs() <= bound {
                    let (_, bh, bslope, _, burban, briver) = sample_ground(cell_dir, east, north, bx, bz);
                    if bh >= 23.0 && bslope < 0.14 && briver < 0.08 && burban > 0.08 {
                        poly.push((nx, nz));
                        poly.push((bx, bz));
                        ray.x = bx;
                        ray.z = bz;
                        nodes.push((bx, bz));
                        continue;
                    }
                }
                break;
            } else if nriver > 0.08 {
                ok = false;
            }

            if !ok {
                // Try steering ±28 deg along hillside contour before ending as a natural cul-de-sac
                let alt_ang = next_ang + if r1 > 0.5 { 0.48 } else { -0.48 };
                let ax = ray.x + alt_ang.cos() * step_len;
                let az = ray.z + alt_ang.sin() * step_len;
                if ax.abs() <= bound && az.abs() <= bound {
                    let (_, ah, aslope, _, aurban, ariver) = sample_ground(cell_dir, east, north, ax, az);
                    if ah >= 23.0 && ah < 900.0 && aslope < 0.13 && ariver < 0.08 && aurban > 0.10 {
                        next_ang = alt_ang;
                        nx = ax;
                        nz = az;
                        ok = true;
                    }
                }
            }
            if !ok {
                break;
            }

            // Snap to existing road intersection within 30m to form organic closed city blocks & T-junctions!
            let mut snapped = false;
            let snap_r = if ray.kind == RoadKind::Arterial { 34.0 } else { 28.0 };
            for &(ox, oz) in &nodes {
                let d_prev = (ox - ray.x).hypot(oz - ray.z);
                if d_prev > 22.0 && (ox - nx).hypot(oz - nz) < snap_r {
                    nx = ox;
                    nz = oz;
                    snapped = true;
                    break;
                }
            }

            // Prevent ultra-acute parallel overlap right on top of an existing road
            if !snapped {
                let mx_mid = 0.5 * (ray.x + nx);
                let mz_mid = 0.5 * (ray.z + nz);
                let mut too_close = false;
                for seg in &net.segments {
                    if seg.dist_to_point(mx_mid, mz_mid) < (seg.half_w + ray.kind.half_width() + 14.0) {
                        too_close = true;
                        break;
                    }
                }
                if too_close {
                    break;
                }
            }

            poly.push((nx, nz));
            ray.x = nx;
            ray.z = nz;
            ray.ang = next_ang;

            if snapped {
                break;
            }
            nodes.push((nx, nz));

            // Organic side-street branching (irregular angles 72°..108° or occasional 50° historic Y-fork!)
            if ray.depth < 2 && queue.len() < max_polylines {
                let branch_prob = if ray.kind == RoadKind::Arterial { 0.78 } else { 0.44 };
                if hash3a(ray_id, step_i as i32, 37, cell_seed) < branch_prob {
                    let side = if hash3a(ray_id, step_i as i32, 53, cell_seed) > 0.5 { 1.0 } else { -1.0 };
                    let fork_r = hash3a(ray_id, step_i as i32, 71, cell_seed);
                    let turn = if fork_r > 0.82 {
                        // Historic diagonal Y-branch!
                        side * (0.78 + 0.30 * fork_r)
                    } else {
                        // Organic ~75..105 deg street branch
                        side * (1.30 + 0.52 * fork_r)
                    };
                    let child_kind = if ray.kind == RoadKind::Arterial && fork_r > 0.72 && ray.depth == 0 {
                        RoadKind::Arterial
                    } else {
                        RoadKind::Local
                    };
                    queue.push_back(GrowthRay {
                        x: nx,
                        z: nz,
                        ang: next_ang + turn,
                        kind: child_kind,
                        depth: ray.depth + 1,
                        steps_left: if child_kind == RoadKind::Arterial { 5 } else { 4 },
                    });
                }
            }
        }

        if poly.len() >= 2 {
            emit_road_polyline(&mut net, cell_center, cell_dir, &poly, ray.kind);
            emitted_lines += 1;
        }
    }

    net
}
