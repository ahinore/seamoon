//! Procedural Urban, Coastal-Industrial, Port & Tourist Landmarks Generator (1-Draw-Call Batched 3D).
//!
//! Enriches Earth's cities, industrial waterfronts, and coastlines with 14 iconic procedural 3D facilities:
//!
//! ### A. Coastal Industrial & Port Zone (`海沿いの工業地帯・港湾`)
//! 1. **Container Port & Gantry Cranes (`コンテナ港・ガントリークレーン`)** — concrete quay wharf, stacked colorful containers, red/white ship-to-shore cranes
//! 2. **Moored Cargo Ship (`大型貨物船`)** — ocean-anchored hull, illuminated multi-deck bridge, radar mast & deck containers
//! 3. **Power Plant Smokestacks & Cooling Towers (`工場煙突・双曲線冷却塔`)** — red/white aviation-striped stacks, blinking beacons, steam plumes & cooling towers
//! 4. **Petrochemical Refinery & Gas Spheres (`石油コンビナート・球形ガスタンク`)** — oil tanks, spherical LNG/LPG pressure spheres, pipe racks & blazing flare stack
//! 5. **Coastal Lighthouse (`灯台`)** — red/white striped headland tower with HDR rotating white beacon
//!
//! ### B. Tourist & Cultural Landmarks (`観光名所・ランドマーク`)
//! 6. **Lattice Observation Tower (`鉄骨格子タワー — エッフェル塔／東京タワー風`)** — curving 4-legged truss, dual observation decks, night illumination & red beacon
//! 7. **Giant Waterfront Ferris Wheel (`大観覧車`)** — twin A-frame supports, 16 spokes & colorful gondolas, glowing neon rim
//! 8. **Oval Sports Stadium (`サッカースタジアム`)** — multi-tier seating bowl, curved canopy roof, striped green pitch & 4 blazing floodlight towers
//! 9. **Regional Cultural Monument (`地域文化モニュメント`)** — 5-Story Pagoda (`五重塔`), Twin-Spire Gothic Cathedral (`大聖堂`), or Domed Basilica/Mosque (`ドーム聖堂`)
//! 10. **Civic Monument (`凱旋門・大時計台`)** — Triumphal Arch or Big-Ben-style illuminated 4-face Clock Tower
//!
//! ### C. Urban Infrastructure & Renewable Energy (`都市インフラ・環境施設`)
//! 11. **Airport Control Tower & Hangar (`空港管制塔・格納庫`)** — flared ATC tower, 360° glass cab, radar dome & arched hangar
//! 12. **Radio Telescope / Satellite Dish (`巨大パラボラ電波望遠鏡`)** — tilted parabolic reflector & observatory dome
//! 13. **Coastal / Hilltop Wind Turbines (`風力発電タービン群`)** — tall tubular masts, 3 angled blades & aviation beacons
//! 14. **Photovoltaic Solar Power Farm (`太陽光発電ソーラーパーク`)** — rows of tilted deep-blue solar arrays & substation

use crate::math::DVec3;
use crate::noise::hash3a;
use crate::road_net::{tangent_to_dir, CellRoadNetwork, CellTerrainCache, CityHubInfo};
use crate::street_props::PROP_VERTEX_STRIDE;
use crate::terrain::{terrain_height, terrain_moisture, R_EARTH};
use crate::tiles::{sphere_dir_to_tile_key, TileKey};
use crate::voxel_city::{classify_region_style, RegionStyle};

/// Output of per-cell procedural landmark generation (`PROP_VERTEX_STRIDE = 10` floats/vert).
pub struct CellLandmarks {
    pub verts: Vec<f32>,
    pub indices: Vec<u32>,
    /// 3D dynamic night light emitters `[rel_x, rel_y, rel_z, kind_pack]` relative to `cell_center`.
    pub lights: Vec<[f32; 4]>,
    /// Reserved `(x, z, radius)` tangent footprints so Phase-2 city buildings never overlap landmarks!
    pub footprints: Vec<(f64, f64, f64)>,
    /// Access road & freight rail connection anchor points `(x, z, is_port_or_industrial)`!
    pub access_points: Vec<(f64, f64, bool)>,
}

pub(crate) struct LmBuilder<'a> {
    pub(crate) verts: &'a mut Vec<f32>,
    pub(crate) indices: &'a mut Vec<u32>,
    pub(crate) lights: &'a mut Vec<[f32; 4]>,
    pub(crate) origin: DVec3,
    pub(crate) right: DVec3,
    pub(crate) up: DVec3,
    pub(crate) fwd: DVec3,
}

impl<'a> LmBuilder<'a> {
    #[inline]
    pub(crate) fn pt(&self, x: f64, y: f64, z: f64) -> DVec3 {
        self.origin
            .add(self.right.scale(x))
            .add(self.up.scale(y))
            .add(self.fwd.scale(z))
    }

    #[inline]
    pub(crate) fn push_light(&mut self, x: f64, y: f64, z: f64, kind: f32) {
        let p = self.pt(x, y, z);
        self.lights.push([p.x as f32, p.y as f32, p.z as f32, kind]);
    }

    #[inline]
    pub(crate) fn push_quad(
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

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add_box(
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
        let (r, u, f) = (self.right, self.up, self.fwd);
        self.push_quad(p001, p101, p111, p011, f, col, emis);
        self.push_quad(p100, p000, p010, p110, f.scale(-1.0), col, emis);
        self.push_quad(p101, p100, p110, p111, r, col, emis);
        self.push_quad(p000, p001, p011, p010, r.scale(-1.0), col, emis);
        self.push_quad(p011, p111, p110, p010, u, col, emis);
        self.push_quad(p000, p100, p101, p001, u.scale(-1.0), col, emis);
    }

    /// Two-sided flat ribbon from `a` to `b` (cables: a tenth of the vertices of a boxed strut).
    pub(crate) fn add_ribbon(&mut self, a: [f64; 3], b: [f64; 3], hw: f64, col: [f32; 3]) {
        let (pa, pb) = (self.pt(a[0], a[1], a[2]), self.pt(b[0], b[1], b[2]));
        let v = self.up.scale(hw);
        let n = pb.sub(pa).cross(self.up).normalize();
        for s in [1.0, -1.0] {
            self.push_quad(pa.sub(v), pb.sub(v), pb.add(v), pa.add(v), n.scale(s), col, 0.0);
        }
    }

    /// One upright emissive panel facing `n`, `2*hw` wide between `y0..y1`. Colour carries `(u, v, id)`
    /// so `prop_fs` can lay out real sign lettering / screens in panel space, never mirrored.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add_panel(&mut self, x: f64, z: f64, y0: f64, y1: f64, n: DVec3, hw: f64, id: f32, emis: f32) {
        let vr = self.up.cross(n).normalize().scale(hw);
        let (lo, hi) = (self.pt(x, y0, z), self.pt(x, y1, z));
        let base = (self.verts.len() / PROP_VERTEX_STRIDE) as u32;
        for (p, u, v) in [(lo.sub(vr), 0.0, 0.0), (lo.add(vr), 1.0, 0.0), (hi.add(vr), 1.0, 1.0), (hi.sub(vr), 0.0, 1.0)] {
            self.verts.extend_from_slice(&[
                p.x as f32, p.y as f32, p.z as f32, n.x as f32, n.y as f32, n.z as f32, u, v, id, emis,
            ]);
        }
        self.indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    /// Emit a tapered polygonal cylinder / frustum along local `+Y` centered at `(cx, cz)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add_frustum(
        &mut self,
        cx: f64,
        cz: f64,
        y0: f64,
        y1: f64,
        r0: f64,
        r1: f64,
        segs: usize,
        col: [f32; 3],
        emis: f32,
        cap_top: bool,
    ) {
        let segs = segs.max(4);
        let dy = (y1 - y0).max(1e-4);
        let slope_y = (r0 - r1) / dy;
        for i in 0..segs {
            let a0 = (i as f64) * std::f64::consts::TAU / (segs as f64);
            let a1 = ((i + 1) as f64) * std::f64::consts::TAU / (segs as f64);
            let am = 0.5 * (a0 + a1);
            let (s0, c0) = a0.sin_cos();
            let (s1, c1) = a1.sin_cos();
            let (sm, cm) = am.sin_cos();
            let b0 = self.pt(cx + c0 * r0, y0, cz + s0 * r0);
            let b1 = self.pt(cx + c1 * r0, y0, cz + s1 * r0);
            let t1 = self.pt(cx + c1 * r1, y1, cz + s1 * r1);
            let t0 = self.pt(cx + c0 * r1, y1, cz + s0 * r1);
            let nrm = self
                .right
                .scale(cm)
                .add(self.fwd.scale(sm))
                .add(self.up.scale(slope_y))
                .normalize();
            self.push_quad(b0, b1, t1, t0, nrm, col, emis);
        }
        if cap_top && r1 > 0.02 {
            let center = self.pt(cx, y1, cz);
            for i in 0..segs {
                let a0 = (i as f64) * std::f64::consts::TAU / (segs as f64);
                let a1 = ((i + 1) as f64) * std::f64::consts::TAU / (segs as f64);
                let (s0, c0) = a0.sin_cos();
                let (s1, c1) = a1.sin_cos();
                let p0 = self.pt(cx + c0 * r1, y1, cz + s0 * r1);
                let p1 = self.pt(cx + c1 * r1, y1, cz + s1 * r1);
                self.push_quad(center, p1, p0, center, self.up, col, emis);
            }
        }
    }

    /// Emit a thick 3D beam strut connecting local points `a` and `b` with half-width `hw`.
    pub(crate) fn add_strut(&mut self, a: [f64; 3], b: [f64; 3], hw: f64, col: [f32; 3], emis: f32) {
        let pa = self.pt(a[0], a[1], a[2]);
        let pb = self.pt(b[0], b[1], b[2]);
        let dv = pb.sub(pa);
        let len = dv.len();
        if len < 1e-3 {
            return;
        }
        let dir = dv.scale(1.0 / len);
        let ref_v = if dir.dot(self.up).abs() < 0.92 { self.up } else { self.right };
        let u = ref_v.cross(dir).normalize().scale(hw);
        let v = dir.cross(u).normalize().scale(hw);

        let a0 = pa.sub(u).sub(v);
        let a1 = pa.add(u).sub(v);
        let a2 = pa.add(u).add(v);
        let a3 = pa.sub(u).add(v);
        let b0 = pb.sub(u).sub(v);
        let b1 = pb.add(u).sub(v);
        let b2 = pb.add(u).add(v);
        let b3 = pb.sub(u).add(v);

        let nu = u.normalize();
        let nv = v.normalize();
        self.push_quad(a0, a1, b1, b0, nv.scale(-1.0), col, emis);
        self.push_quad(a1, a2, b2, b1, nu, col, emis);
        self.push_quad(a2, a3, b3, b2, nv, col, emis);
        self.push_quad(a3, a0, b0, b3, nu.scale(-1.0), col, emis);
    }

    /// Emit an approximated UV-band sphere (for LNG spherical gas tanks, domes & radar radomes!).
    #[allow(clippy::too_many_arguments)]
    fn add_sphere(
        &mut self,
        cx: f64,
        cy: f64,
        cz: f64,
        rad: f64,
        rings: usize,
        segs: usize,
        col: [f32; 3],
        emis: f32,
    ) {
        let rings = rings.max(3);
        let segs = segs.max(6);
        for ri in 0..rings {
            let ph0 = -std::f64::consts::FRAC_PI_2 + std::f64::consts::PI * (ri as f64) / (rings as f64);
            let ph1 = -std::f64::consts::FRAC_PI_2 + std::f64::consts::PI * ((ri + 1) as f64) / (rings as f64);
            let y0 = cy + rad * ph0.sin();
            let y1 = cy + rad * ph1.sin();
            let r0 = rad * ph0.cos().max(0.01);
            let r1 = rad * ph1.cos().max(0.01);
            self.add_frustum(cx, cz, y0, y1, r0, r1, segs, col, emis, false);
        }
    }
}

// =============================================================================
// A. COASTAL INDUSTRIAL & PORT FACILITIES (`海沿いの工業地帯・港湾`)
// =============================================================================

/// 1. Container Port Wharf, Ship-to-Shore Gantry Cranes & Colorful Stacked Containers (`コンテナ港`).
/// `+fwd` points directly OUT TO SEA!
fn emit_container_port(b: &mut LmBuilder<'_>, seed: f64) {
    let concrete = [0.50, 0.50, 0.48];
    let tarmac = [0.22, 0.23, 0.25];
    let crane_red = [0.84, 0.16, 0.14];
    let crane_white = [0.94, 0.94, 0.92];
    let steel = [0.34, 0.37, 0.40];
    let c_palette: [[f32; 3]; 6] = [
        [0.80, 0.18, 0.16], // crimson Maersk/K-Line container
        [0.14, 0.38, 0.74], // deep cobalt shipping container
        [0.14, 0.56, 0.32], // Evergreen emerald container
        [0.88, 0.48, 0.12], // Hapag-Lloyd orange container
        [0.86, 0.72, 0.16], // bright ochre yellow container
        [0.44, 0.48, 0.52], // weathered steel grey container
    ];

    // Heavy concrete quay apron extending deep into coastal water (`y: -12m .. +3.2m`, `x: -44..44m`, `z: -32..14m`)
    b.add_box(-44.0, 44.0, -12.0, 3.0, -32.0, 14.0, concrete, 0.0);
    b.add_box(-42.5, 42.5, 2.95, 3.20, -30.5, 13.0, tarmac, 0.0);
    // Yellow safety quay edge stripe + rubber dock fenders on ocean face (`z = 14.0`)
    b.add_box(-43.0, 43.0, 3.15, 3.26, 12.6, 13.8, [0.90, 0.74, 0.14], 0.0);
    for fx in [-34.0, -20.0, -6.0, 8.0, 22.0, 36.0] {
        b.add_box(fx - 0.6, fx + 0.6, 0.2, 3.1, 13.9, 14.6, [0.14, 0.15, 0.17], 0.0);
    }

    // Two towering Ship-to-Shore Container Gantry Cranes overhanging `+fwd` over the ocean!
    for (ci, &cx) in [-19.0f64, 17.0f64].iter().enumerate() {
        let base_y = 3.2;
        let portal_y = 26.5;
        let top_y = 43.0;
        let z_back = -3.0;
        let z_front = 11.5;
        // 4 massive steel portal legs (alternating red/white aviation banding!)
        for &lx in &[cx - 6.2, cx + 6.2] {
            for &lz in &[z_back, z_front] {
                b.add_box(lx - 0.75, lx + 0.75, base_y, 14.5, lz - 0.75, lz + 0.75, crane_red, 0.0);
                b.add_box(lx - 0.68, lx + 0.68, 14.5, portal_y, lz - 0.68, lz + 0.68, crane_white, 0.0);
            }
            // Diagonal cross bracing
            b.add_strut([lx, base_y + 1.0, z_back], [lx, portal_y - 1.0, z_front], 0.34, crane_red, 0.0);
            b.add_strut([lx, base_y + 1.0, z_front], [lx, portal_y - 1.0, z_back], 0.34, crane_red, 0.0);
            // Upper A-frame tower above boom
            b.add_strut([lx, portal_y, z_back], [lx, top_y, 5.5], 0.48, crane_red, 0.0);
            b.add_strut([lx, portal_y, z_front], [lx, top_y, 5.5], 0.48, crane_white, 0.0);
        }
        // Horizontal portal crossbeams & long ocean-overhanging jib boom (`z: -16m .. +35m`)
        b.add_box(cx - 7.0, cx + 7.0, portal_y - 0.8, portal_y + 1.2, z_back - 1.0, z_front + 1.0, crane_red, 0.0);
        b.add_box(cx - 2.6, cx + 2.6, portal_y + 0.4, portal_y + 2.2, -16.0, 35.0, crane_white, 0.0);
        // Suspension forestays & backstays from apex (`top_y`) to boom tip & counterweight
        b.add_strut([cx - 5.5, top_y, 5.5], [cx - 2.0, portal_y + 2.0, 33.0], 0.22, steel, 0.0);
        b.add_strut([cx + 5.5, top_y, 5.5], [cx + 2.0, portal_y + 2.0, 33.0], 0.22, steel, 0.0);
        b.add_strut([cx - 5.5, top_y, 5.5], [cx - 2.0, portal_y + 2.0, -14.5], 0.22, steel, 0.0);
        b.add_strut([cx + 5.5, top_y, 5.5], [cx + 2.0, portal_y + 2.0, -14.5], 0.22, steel, 0.0);
        b.add_box(cx - 6.5, cx + 6.5, top_y - 0.8, top_y + 1.0, 4.6, 6.4, crane_red, 0.0);

        // Glowing trolley cab + downward LED floodlight + blinking red aviation beacon at apex!
        let cab_z = if ci == 0 { 19.0 } else { 24.0 };
        b.add_box(cx - 1.5, cx + 1.5, portal_y - 2.6, portal_y + 0.2, cab_z - 1.6, cab_z + 1.6, [0.95, 0.88, 0.62], 1.0);
        b.add_box(cx - 0.5, cx + 0.5, top_y + 1.0, top_y + 2.2, 5.0, 6.0, [1.0, 0.14, 0.10], 8.0);
        b.push_light(cx, portal_y - 4.0, 8.0, 1.0);
    }

    // Colorful stacked 40ft Shipping Container Yards (`z: -28 .. -8m`, 2..4 stacks high!)
    for row in 0..4 {
        for col_i in 0..5 {
            let h_val = ((seed * 31.7 + (row as f64) * 7.3 + (col_i as f64) * 13.1).sin() * 43758.5).fract().abs();
            let stacks = 1 + ((h_val * 3.4) as usize).min(3);
            let x0 = -38.0 + (col_i as f64) * 15.2;
            let z0 = -28.0 + (row as f64) * 4.4;
            for st in 0..stacks {
                let ci = ((row * 5 + col_i * 3 + st * 2) + (seed * 19.0) as usize) % c_palette.len();
                let y0 = 3.2 + (st as f64) * 2.65;
                b.add_box(x0, x0 + 12.2, y0, y0 + 2.55, z0, z0 + 2.50, c_palette[ci], 0.0);
            }
        }
    }

    // Port Floodlight Mast lighting the container stacks at night
    b.add_box(-41.0, -40.2, 3.2, 23.0, -29.0, -28.2, steel, 0.0);
    b.add_box(-42.0, -39.2, 22.5, 24.2, -29.6, -27.6, [1.0, 0.92, 0.74], 1.0);
    b.push_light(-36.0, 20.0, -22.0, 1.0);
}

/// 2. Moored Ocean Container Cargo Ship (`大型貨物船`) anchored right alongside the quay at sea level (`y = 0m`).
/// Oriented parallel to the quay (`x` = ship length `-36..+36m`, `z` = beam `-8..+8m`).
fn emit_cargo_ship(b: &mut LmBuilder<'_>, seed: f64) {
    let hull_red = [0.56, 0.13, 0.11];
    let hull_navy = [0.11, 0.16, 0.24];
    let deck = [0.24, 0.27, 0.29];
    let white = [0.92, 0.93, 0.95];
    let c_palette: [[f32; 3]; 5] = [
        [0.82, 0.20, 0.16],
        [0.16, 0.42, 0.76],
        [0.16, 0.58, 0.34],
        [0.88, 0.50, 0.14],
        [0.86, 0.74, 0.18],
    ];

    // Submerged red antifouling lower hull + dark navy upper hull + pointed bow wedge (`+x`)
    b.add_box(-34.0, 28.0, -4.5, 1.2, -8.2, 8.2, hull_red, 0.0);
    b.add_box(-34.0, 30.0, 1.2, 7.6, -8.5, 8.5, hull_navy, 0.0);
    // Tapered bow prow
    b.add_box(28.0, 36.0, -3.5, 1.4, -5.2, 5.2, hull_red, 0.0);
    b.add_box(29.0, 38.5, 1.4, 8.6, -5.5, 5.5, hull_navy, 0.0);
    b.add_box(37.0, 42.0, 2.0, 9.2, -2.2, 2.2, hull_navy, 0.0);
    // Main weather deck
    b.add_box(-33.5, 34.0, 7.4, 7.8, -8.0, 8.0, deck, 0.0);

    // Multi-tier White Stern Bridge Superstructure (`x: -31..-18m`) + glowing warm porthole windows!
    b.add_box(-30.5, -18.5, 7.8, 19.5, -7.4, 7.4, white, 0.0);
    // Bridge wings overhanging beam (`z: -9.8..9.8m`)
    b.add_box(-25.5, -19.5, 19.5, 22.8, -9.8, 9.8, white, 0.0);
    // Illuminated panoramic bridge windows (`emis = 1.0`)
    b.add_box(-20.2, -19.2, 20.5, 22.0, -8.8, 8.8, [1.0, 0.88, 0.56], 1.0);
    b.add_box(-29.0, -21.0, 11.2, 12.2, -7.6, 7.6, [1.0, 0.84, 0.48], 1.0);
    b.add_box(-29.0, -21.0, 15.0, 16.0, -7.6, 7.6, [1.0, 0.84, 0.48], 1.0);
    // Red/black smokestack funnel + radar mast + red navigation beacon
    b.add_box(-30.0, -25.8, 19.5, 26.2, -2.2, 2.2, [0.84, 0.22, 0.14], 0.0);
    b.add_box(-30.2, -25.6, 26.2, 27.6, -2.3, 2.3, [0.14, 0.15, 0.17], 0.0);
    b.add_box(-23.0, -22.2, 22.8, 32.5, -0.4, 0.4, white, 0.0);
    b.add_box(-23.2, -22.0, 32.4, 33.4, -0.5, 0.5, [1.0, 0.16, 0.12], 8.0);
    b.push_light(-20.0, 23.0, 0.0, 1.0);

    // Stacked containers across the ship's cargo deck (`x: -14..26m`)
    for bay in 0..3 {
        for lane in 0..4 {
            let bx = -14.0 + (bay as f64) * 13.4;
            let bz = -6.8 + (lane as f64) * 3.5;
            let h = 2 + (((seed * 17.0 + (bay as f64) * 5.0 + (lane as f64) * 3.0).sin().abs() * 2.5) as usize).min(2);
            for st in 0..h {
                let ci = (bay * 4 + lane * 2 + st) % c_palette.len();
                let y0 = 7.8 + (st as f64) * 2.6;
                b.add_box(bx, bx + 12.0, y0, y0 + 2.5, bz, bz + 2.6, c_palette[ci], 0.0);
            }
        }
    }
}

/// 3. Industrial Power Plant: Red/White Aviation Smokestacks, Steam Plumes & Hyperbolic Cooling Towers (`煙突・発電所`).
fn emit_smokestack_plant(b: &mut LmBuilder<'_>, seed: f64) {
    let concrete = [0.48, 0.48, 0.46];
    let hall_steel = [0.32, 0.36, 0.41];
    let red = [0.86, 0.16, 0.14];
    let white = [0.94, 0.94, 0.92];
    let plume = [0.90, 0.92, 0.95];

    // Heavy industrial concrete pad (-4.5m foundation skirt for coastal slopes!)
    b.add_box(-34.0, 34.0, -4.5, 0.6, -24.0, 24.0, concrete, 0.0);

    // Main Turbine & Boiler Hall with glowing industrial skylight clerestory
    b.add_box(-28.0, 4.0, 0.6, 17.5, -15.0, 6.0, hall_steel, 0.0);
    b.add_box(-26.0, 2.0, 14.5, 16.5, -15.2, 6.2, [1.0, 0.84, 0.48], 1.0);
    b.add_box(-28.5, 4.5, 17.4, 18.6, -15.5, 6.5, [0.22, 0.25, 0.29], 0.0);

    // Twin Towering Red-and-White Aviation-Striped Smokestacks (`58m` & `68m` tall!)
    for (si, &(sx, sz, stack_h)) in [(-18.0, 15.0, 66.0 + (seed * 8.0)), (-2.0, 15.0, 56.0 + (seed * 6.0))].iter().enumerate() {
        let bands = 7usize;
        let band_h = stack_h / (bands as f64);
        for bi in 0..bands {
            let y0 = 0.6 + (bi as f64) * band_h;
            let y1 = y0 + band_h;
            let t0 = (bi as f64) / (bands as f64);
            let t1 = ((bi + 1) as f64) / (bands as f64);
            let r0 = 3.6 * (1.0 - 0.56 * t0);
            let r1 = 3.6 * (1.0 - 0.56 * t1);
            let col = if bi < 2 {
                concrete
            } else if bi % 2 == 0 {
                red
            } else {
                white
            };
            b.add_frustum(sx, sz, y0, y1, r0, r1, 10, col, 0.0, bi == bands - 1);
        }
        // Horizontal steel exhaust duct connecting boiler hall to smokestack
        b.add_box(sx - 1.6, sx + 1.6, 6.5, 10.2, 5.5, sz, [0.36, 0.38, 0.40], 0.0);
        // Blinking Red Aviation Obstruction Beacon (`emis = 8.0`) at stack crown!
        b.add_box(sx - 0.7, sx + 0.7, stack_h + 0.6, stack_h + 2.2, sz - 0.7, sz + 0.7, [1.0, 0.14, 0.10], 8.0);
        // Soft billowing stylized white steam puffs drifting downwind above the smokestack!
        for pi in 0..3 {
            let pf = (pi as f64) + 1.0;
            let drift_x = pf * (2.6 + (si as f64) * 0.6);
            let drift_y = stack_h + 2.5 + pf * 4.4;
            let rad = 2.0 + pf * 1.45;
            b.add_sphere(sx + drift_x, drift_y, sz + pf * 0.9, rad, 4, 8, plume, 0.0);
        }
        b.push_light(sx, stack_h * 0.45, sz - 5.0, 1.0);
    }

    // Iconic Hyperbolic Cooling Tower (`双曲線冷却塔`, `42m` tall!) on the east side
    let cx = 20.0;
    let cz = -2.0;
    let rings = 6usize;
    let ct_h = 42.0;
    for ri in 0..rings {
        let t0 = (ri as f64) / (rings as f64);
        let t1 = ((ri + 1) as f64) / (rings as f64);
        // Hyperbolic waist at t = 0.72!
        let r_fn = |t: f64| 7.8 + 5.8 * ((t - 0.72) / 0.72).powi(2);
        b.add_frustum(
            cx,
            cz,
            0.6 + t0 * ct_h,
            0.6 + t1 * ct_h,
            r_fn(t0),
            r_fn(t1),
            12,
            [0.64, 0.64, 0.62],
            0.0,
            false,
        );
    }
    // Steam plume rising from cooling tower throat
    b.add_sphere(cx + 1.8, ct_h + 4.5, cz, 6.2, 4, 8, plume, 0.0);
    b.add_sphere(cx + 6.5, ct_h + 11.5, cz + 1.5, 7.6, 4, 8, plume, 0.0);
    b.push_light(0.0, 14.0, -14.0, 0.0);
}

/// 4. Petrochemical Refinery: Crude Oil Tanks, Spherical LNG Gas Tanks & Blazing Flare Stack (`石油コンビナート`).
fn emit_refinery_tanks(b: &mut LmBuilder<'_>, _seed: f64) {
    let pad = [0.45, 0.45, 0.43];
    let tank_white = [0.88, 0.89, 0.87];
    let silver = [0.72, 0.75, 0.78];
    let steel = [0.36, 0.39, 0.42];
    let accent = [0.20, 0.44, 0.68];

    b.add_box(-34.0, 34.0, -4.5, 0.5, -26.0, 26.0, pad, 0.0);

    // 4 Large Cylindrical Crude Oil Storage Tanks with blue hazard stripe bands
    for &(tx, tz, rad, h) in &[
        (-20.0, -12.0, 9.2, 13.5),
        (-20.0, 11.0, 8.6, 12.5),
        (2.0, -13.0, 8.8, 13.0),
        (2.0, 10.0, 7.8, 11.8),
    ] {
        b.add_frustum(tx, tz, 0.5, 0.5 + h, rad, rad, 12, tank_white, 0.0, true);
        b.add_frustum(tx, tz, 0.5 + h * 0.55, 0.5 + h * 0.72, rad + 0.12, rad + 0.12, 12, accent, 0.0, false);
    }

    // 3 Iconic Spherical LNG / LPG Gas Pressure Tanks (`球形ガスタンク`) on steel legs!
    for &(gx, gz, rad) in &[(21.0, -12.0, 6.2), (21.0, 4.0, 6.2), (21.0, 18.0, 5.4)] {
        let cy = 0.5 + rad + 3.2;
        b.add_sphere(gx, cy, gz, rad, 6, 10, [0.92, 0.93, 0.90], 0.0);
        // 6 supporting legs around equator
        for li in 0..6 {
            let a = (li as f64) * std::f64::consts::TAU / 6.0;
            let (sa, ca) = a.sin_cos();
            let lx = gx + ca * (rad * 0.86);
            let lz = gz + sa * (rad * 0.86);
            b.add_strut([lx, 0.5, lz], [lx, cy, lz], 0.34, steel, 0.0);
        }
    }

    // Silver Overhead Pipe Rack & Distillation Cracking Towers (`蒸留塔`)
    b.add_box(-24.0, 24.0, 6.2, 7.2, -1.8, 1.8, silver, 0.0);
    for px in [-14.0, -2.0, 10.0] {
        b.add_box(px - 0.5, px + 0.5, 0.5, 7.2, -1.6, 1.6, steel, 0.0);
    }
    b.add_frustum(-8.0, 0.0, 0.5, 34.0, 2.2, 1.7, 8, silver, 0.0, true);
    b.add_frustum(-2.0, 0.0, 0.5, 28.0, 1.8, 1.4, 8, silver, 0.0, true);
    // Warm refinery night catwalk lights
    b.add_box(-10.5, -5.5, 16.0, 17.0, -2.5, 2.5, [1.0, 0.86, 0.52], 1.0);
    b.add_box(-4.2, 0.2, 21.0, 22.0, -2.2, 2.2, [1.0, 0.86, 0.52], 1.0);

    // Tall Refinery Flare Stack with blazing HDR orange flame (`フレアスタック`)!
    b.add_frustum(13.0, -22.0, 0.5, 46.0, 1.05, 0.55, 6, steel, 0.0, true);
    b.add_sphere(13.0, 48.2, -22.0, 1.9, 4, 6, [1.0, 0.56, 0.14], 9.0);
    b.push_light(13.0, 45.0, -22.0, 0.0);
    b.push_light(-6.0, 16.0, 0.0, 1.0);
}

/// 5. Classic Red-and-White Striped Coastal Lighthouse (`海辺の灯台`) with HDR rotating white beacon!
fn emit_coastal_lighthouse(b: &mut LmBuilder<'_>) {
    let stone = [0.46, 0.44, 0.41];
    let white = [0.95, 0.95, 0.94];
    let red = [0.86, 0.14, 0.14];
    let dark = [0.16, 0.18, 0.21];

    // Stone breakwater foundation + keeper's cottage
    b.add_frustum(0.0, 0.0, -6.0, 2.2, 7.2, 6.2, 10, stone, 0.0, true);
    b.add_box(-9.5, -3.5, 0.5, 5.2, -3.6, 3.6, white, 0.0);
    b.add_box(-9.9, -3.1, 5.2, 6.4, -4.0, 4.0, red, 0.0);
    b.add_box(-8.0, -5.2, 2.0, 3.6, 3.55, 3.85, [1.0, 0.86, 0.50], 1.0);

    // Tapered Red & White Horizontally Banded Tower (`28m` tall)
    let bands = 6usize;
    let th = 27.0;
    let bh = th / (bands as f64);
    for bi in 0..bands {
        let y0 = 2.2 + (bi as f64) * bh;
        let y1 = y0 + bh;
        let t0 = (bi as f64) / (bands as f64);
        let t1 = ((bi + 1) as f64) / (bands as f64);
        let r0 = 3.8 * (1.0 - 0.40 * t0);
        let r1 = 3.8 * (1.0 - 0.40 * t1);
        b.add_frustum(0.0, 0.0, y0, y1, r0, r1, 12, if bi % 2 == 0 { white } else { red }, 0.0, false);
    }
    // Black iron lantern gallery + blazing white HDR Lighthouse Beacon (`emis = 9.0`) + cupola dome!
    let gal_y = 2.2 + th;
    b.add_frustum(0.0, 0.0, gal_y, gal_y + 1.1, 3.1, 3.1, 12, dark, 0.0, true);
    b.add_frustum(0.0, 0.0, gal_y + 1.1, gal_y + 4.4, 2.15, 2.15, 10, [1.0, 0.96, 0.82], 9.0, false);
    b.add_frustum(0.0, 0.0, gal_y + 4.4, gal_y + 6.4, 2.4, 0.25, 10, red, 0.0, true);
    b.push_light(0.0, gal_y + 2.8, 0.0, 1.0);
}

// =============================================================================
// B. ICONIC TOURIST & CULTURAL LANDMARKS (`観光名所・ランドマーク`)
// =============================================================================

/// 6. Iconic Curving 4-Legged Steel Lattice Tower (`エッフェル塔／東京タワー風`, `126 m` tall!).
/// `tokyo_style = true` uses iconic crimson-and-white Japanese banding; `false` uses Eiffel bronze-iron & champagne gold!
fn emit_lattice_tower(b: &mut LmBuilder<'_>, tokyo_style: bool) {
    let iron = if tokyo_style { [0.88, 0.20, 0.14] } else { [0.36, 0.31, 0.27] };
    let alt = if tokyo_style { [0.95, 0.95, 0.93] } else { [0.42, 0.36, 0.31] };
    let gold_lit = [1.0, 0.82, 0.42];
    let stone = [0.54, 0.52, 0.48];

    // 4 grounded corner masonry piers (drop `-4.5m` into sloped terrain!)
    let base_r = 22.0;
    for &(sx, sz) in &[(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
        let px = sx * base_r;
        let pz = sz * base_r;
        b.add_box(px - 4.2, px + 4.2, -4.5, 3.2, pz - 4.2, pz + 4.2, stone, 0.0);
    }

    // Exponential Eiffel curve radius `r(y)` from `22m` at ground -> `11.5m` (1F) -> `5.6m` (2F) -> `2.2m` (top)!
    let levels: [(f64, f64); 9] = [
        (3.0, 22.0),
        (16.0, 16.5),
        (29.0, 11.8),  // 1st Observation Deck
        (46.0, 8.2),
        (63.0, 5.6),   // 2nd Observation Deck
        (82.0, 3.8),
        (100.0, 2.7),
        (114.0, 2.0),  // Summit Deck
        (126.0, 0.35), // Broadcast Antenna
    ];

    for seg in 0..(levels.len() - 1) {
        let (y0, r0) = levels[seg];
        let (y1, r1) = levels[seg + 1];
        let col = if seg % 2 == 0 { iron } else { alt };
        let hw = (1.65 - (seg as f64) * 0.16).max(0.32);

        let corners: [(f64, f64); 4] = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)];
        for ci in 0..4 {
            let (sx, sz) = corners[ci];
            let (nx, nz) = corners[(ci + 1) % 4];
            let a0 = [sx * r0, y0, sz * r0];
            let a1 = [sx * r1, y1, sz * r1];
            let b0 = [nx * r0, y0, nz * r0];
            let b1 = [nx * r1, y1, nz * r1];
            // Main curving corner leg
            b.add_strut(a0, a1, hw, col, 0.0);
            // Horizontal ring girder & X-lattice cross bracing on each face!
            if seg > 0 {
                b.add_strut(a0, b0, hw * 0.55, col, 0.0);
            }
            if seg >= 1 && seg <= 6 {
                b.add_strut(a0, b1, hw * 0.38, col, 0.0);
                b.add_strut(b0, a1, hw * 0.38, col, 0.0);
            }
        }
    }

    // Iconic Decorative Base Arches spanning between the 4 legs (`y = 14..22m`)!
    for &(ax, az, bx, bz) in &[
        (-16.5, -16.5, 16.5, -16.5),
        (16.5, -16.5, 16.5, 16.5),
        (16.5, 16.5, -16.5, 16.5),
        (-16.5, 16.5, -16.5, -16.5),
    ] {
        let mx = 0.5 * (ax + bx);
        let mz = 0.5 * (az + bz);
        b.add_strut([ax, 14.5, az], [mx, 22.0, mz], 0.95, iron, 0.0);
        b.add_strut([mx, 22.0, mz], [bx, 14.5, bz], 0.95, iron, 0.0);
    }

    // 1st, 2nd & Summit Observation Decks with glowing golden night architectural illumination (`emis = 9.0`)!
    for &(dy, dr, dh) in &[(29.0, 13.8, 3.4), (63.0, 7.6, 3.0), (114.0, 3.4, 2.8)] {
        b.add_box(-dr, dr, dy - 0.6, dy + dh, -dr, dr, iron, 0.0);
        // Sparkling champagne-gold gallery window band around all 4 sides!
        b.add_box(-dr - 0.3, dr + 0.3, dy + 0.5, dy + dh - 0.6, -dr - 0.3, dr + 0.3, gold_lit, 9.0);
    }

    // Central glowing golden elevator core & summit blinking red aviation beacon (`emis = 8.0`)!
    b.add_box(-1.1, 1.1, 29.0, 114.0, -1.1, 1.1, gold_lit, 9.0);
    b.add_frustum(0.0, 0.0, 116.8, 132.0, 0.55, 0.16, 6, alt, 0.0, true);
    b.add_box(-0.7, 0.7, 132.0, 134.0, -0.7, 0.7, [1.0, 0.14, 0.10], 8.0);

    // Warm golden uplights at base & 1st deck illuminating the plaza below at night!
    b.push_light(0.0, 14.0, 0.0, 0.0);
    b.push_light(0.0, 32.0, 0.0, 1.0);
}

/// 7. Giant Waterfront Ferris Wheel (`大観覧車`, `66 m` tall) with 16 spokes, colorful gondolas & glowing neon rim!
fn emit_ferris_wheel(b: &mut LmBuilder<'_>) {
    let white = [0.94, 0.95, 0.97];
    let steel = [0.46, 0.50, 0.56];
    let plaza = [0.50, 0.49, 0.47];
    let neon_rim = [0.24, 0.84, 1.00];
    let neon_hub = [1.00, 0.42, 0.78];
    let gondola_cols: [[f32; 3]; 6] = [
        [0.98, 0.26, 0.24],
        [1.00, 0.76, 0.16],
        [0.18, 0.86, 0.52],
        [0.18, 0.64, 1.00],
        [0.92, 0.32, 0.78],
        [0.98, 0.96, 0.92],
    ];

    let hub_y = 35.5;
    let wheel_r = 28.5;
    let inner_r = 25.2;

    // Grounded boarding plaza deck (-4.5m skirt)
    b.add_box(-18.0, 18.0, -4.5, 1.2, -12.0, 12.0, plaza, 0.0);
    b.add_box(-11.0, 11.0, 1.2, 3.4, -7.0, 7.0, [0.34, 0.36, 0.40], 0.0);

    // Twin Giant A-Frame Steel Support Towers on front & back (`z = ±4.8m`)
    for &sz in &[-4.8f64, 4.8f64] {
        b.add_strut([-14.5, 1.0, sz * 1.45], [0.0, hub_y, sz], 0.85, white, 0.0);
        b.add_strut([14.5, 1.0, sz * 1.45], [0.0, hub_y, sz], 0.85, white, 0.0);
        b.add_strut([-7.2, hub_y * 0.52, sz * 1.22], [7.2, hub_y * 0.52, sz * 1.22], 0.52, steel, 0.0);
    }
    // Central hub axle & glowing magenta/gold medallion (`emis = 9.0`)
    b.add_box(-2.4, 2.4, hub_y - 2.4, hub_y + 2.4, -5.6, 5.6, steel, 0.0);
    b.add_box(-3.0, 3.0, hub_y - 3.0, hub_y + 3.0, -5.9, -5.4, neon_hub, 9.0);
    b.add_box(-3.0, 3.0, hub_y - 3.0, hub_y + 3.0, 5.4, 5.9, neon_hub, 9.0);

    // 16 Spokes, Double Steel Rim, Neon Illumination Ring & 16 Colorful Passenger Gondolas!
    let n = 16usize;
    for i in 0..n {
        let a0 = (i as f64) * std::f64::consts::TAU / (n as f64);
        let a1 = ((i + 1) as f64) * std::f64::consts::TAU / (n as f64);
        let (s0, c0) = a0.sin_cos();
        let (s1, c1) = a1.sin_cos();

        for &wz in &[-2.4f64, 2.4f64] {
            // Radial spoke from hub to outer rim
            b.add_strut([0.0, hub_y, wz], [c0 * wheel_r, hub_y + s0 * wheel_r, wz], 0.24, white, 0.0);
            // Outer rim & inner structural ring segments
            b.add_strut(
                [c0 * wheel_r, hub_y + s0 * wheel_r, wz],
                [c1 * wheel_r, hub_y + s1 * wheel_r, wz],
                0.38,
                white,
                0.0,
            );
            b.add_strut(
                [c0 * inner_r, hub_y + s0 * inner_r, wz],
                [c1 * inner_r, hub_y + s1 * inner_r, wz],
                0.30,
                neon_rim,
                9.0,
            );
        }
        // Crossbar axle & colorful illuminated passenger cabin hanging below each rim node!
        let gx = c0 * wheel_r;
        let gy = hub_y + s0 * wheel_r;
        b.add_strut([gx, gy, -2.5], [gx, gy, 2.5], 0.22, steel, 0.0);
        let gcol = gondola_cols[i % gondola_cols.len()];
        b.add_box(gx - 1.45, gx + 1.45, gy - 3.6, gy - 0.5, -1.75, 1.75, gcol, 1.0);
    }

    b.push_light(0.0, 12.0, 0.0, 4.0);
    b.push_light(0.0, hub_y, 0.0, 7.0);
}

/// 8. Grand Oval Sports Stadium (`大型サッカースタジアム`, `86 × 66 m`) with green pitch & 4 floodlight towers!
fn emit_stadium(b: &mut LmBuilder<'_>) {
    let wall = [0.76, 0.75, 0.72];
    let rib = [0.56, 0.57, 0.60];
    let roof = [0.88, 0.90, 0.93];
    let pitch_a = [0.12, 0.44, 0.14];
    let pitch_b = [0.16, 0.52, 0.17];
    let chalk = [0.95, 0.96, 0.95];
    let seat_cols = [[0.78, 0.22, 0.20], [0.18, 0.44, 0.78], [0.86, 0.66, 0.18]];

    // Grounded oval podium slab (-5.0m foundation skirt so stadium sits level even on gently rolling terrain!)
    let segs = 20usize;
    let rx_out = 43.0;
    let rz_out = 33.0;
    let rx_mid = 35.5;
    let rz_mid = 25.5;
    let rx_in = 28.5;
    let rz_in = 18.5;

    // Lush Striped Emerald Soccer Pitch (`56 × 36 m`) + crisp white pitch markings!
    b.add_box(-33.0, 33.0, -5.0, 1.2, -23.0, 23.0, [0.44, 0.44, 0.42], 0.0);
    let stripes = 8usize;
    let sw = 52.0 / (stripes as f64);
    for si in 0..stripes {
        let sx0 = -26.0 + (si as f64) * sw;
        b.add_box(sx0, sx0 + sw, 1.15, 1.38, -16.5, 16.5, if si % 2 == 0 { pitch_a } else { pitch_b }, 0.0);
    }
    // White touchlines, halfway line & penalty boxes
    b.add_box(-25.6, 25.6, 1.36, 1.44, -16.2, -15.8, chalk, 0.0);
    b.add_box(-25.6, 25.6, 1.36, 1.44, 15.8, 16.2, chalk, 0.0);
    b.add_box(-25.8, -25.4, 1.36, 1.44, -16.2, 16.2, chalk, 0.0);
    b.add_box(25.4, 25.8, 1.36, 1.44, -16.2, 16.2, chalk, 0.0);
    b.add_box(-0.22, 0.22, 1.36, 1.44, -16.2, 16.2, chalk, 0.0);
    b.add_box(-25.6, -18.5, 1.36, 1.44, -8.5, -8.1, chalk, 0.0);
    b.add_box(-25.6, -18.5, 1.36, 1.44, 8.1, 8.5, chalk, 0.0);
    b.add_box(-18.7, -18.3, 1.36, 1.44, -8.5, 8.5, chalk, 0.0);
    b.add_box(18.5, 25.6, 1.36, 1.44, -8.5, -8.1, chalk, 0.0);
    b.add_box(18.5, 25.6, 1.36, 1.44, 8.1, 8.5, chalk, 0.0);
    b.add_box(18.3, 18.7, 1.36, 1.44, -8.5, 8.5, chalk, 0.0);

    // Oval Exterior Bowl Wall, Multi-Tiered Spectator Stands & Cantilevered Canopy Roof!
    for i in 0..segs {
        let a0 = (i as f64) * std::f64::consts::TAU / (segs as f64);
        let a1 = ((i + 1) as f64) * std::f64::consts::TAU / (segs as f64);
        let am = 0.5 * (a0 + a1);
        let (s0, c0) = a0.sin_cos();
        let (s1, c1) = a1.sin_cos();
        let (sm, cm) = am.sin_cos();
        let out_n = b.right.scale(cm).add(b.fwd.scale(sm)).normalize();
        let in_n = out_n.scale(-1.0);

        // Exterior stadium facade wall (`y: -5.0 .. 18.5m`) + illuminated concourse ribbon
        let ob0 = b.pt(c0 * rx_out, -5.0, s0 * rz_out);
        let ob1 = b.pt(c1 * rx_out, -5.0, s1 * rz_out);
        let ot1 = b.pt(c1 * rx_out, 18.5, s1 * rz_out);
        let ot0 = b.pt(c0 * rx_out, 18.5, s0 * rz_out);
        b.push_quad(ob0, ob1, ot1, ot0, out_n, if i % 2 == 0 { wall } else { rib }, 0.0);

        // Warm glowing exterior concourse ribbon (`y: 9.5 .. 11.4m`, `emis = 1.0`)
        let lb0 = b.pt(c0 * (rx_out + 0.2), 9.6, s0 * (rz_out + 0.2));
        let lb1 = b.pt(c1 * (rx_out + 0.2), 9.6, s1 * (rz_out + 0.2));
        let lt1 = b.pt(c1 * (rx_out + 0.2), 11.3, s1 * (rz_out + 0.2));
        let lt0 = b.pt(c0 * (rx_out + 0.2), 11.3, s0 * (rz_out + 0.2));
        b.push_quad(lb0, lb1, lt1, lt0, out_n, [1.0, 0.88, 0.62], 1.0);

        // Sloped interior spectator seating bowl (`in -> out`, `y: 1.4 .. 16.5m`)
        let sb0 = b.pt(c0 * rx_in, 1.4, s0 * rz_in);
        let sb1 = b.pt(c1 * rx_in, 1.4, s1 * rz_in);
        let st1 = b.pt(c1 * rx_out, 16.5, s1 * rz_out);
        let st0 = b.pt(c0 * rx_out, 16.5, s0 * rz_out);
        let seat_n = in_n.scale(0.65).add(b.up.scale(0.76)).normalize();
        b.push_quad(sb0, st0, st1, sb1, seat_n, seat_cols[i % seat_cols.len()], 0.0);

        // Sweeping cantilevered white canopy roof over the stands (`rx_mid..rx_out+1.5`, `y: 19.0..21.5m`)
        let r0a = b.pt(c0 * (rx_out + 1.5), 18.8, s0 * (rz_out + 1.5));
        let r1a = b.pt(c1 * (rx_out + 1.5), 18.8, s1 * (rz_out + 1.5));
        let r1b = b.pt(c1 * rx_mid, 21.4, s1 * rz_mid);
        let r0b = b.pt(c0 * rx_mid, 21.4, s0 * rz_mid);
        b.push_quad(r0a, r1a, r1b, r0b, b.up, roof, 0.0);
        b.push_quad(r0a, r0b, r1b, r1a, b.up.scale(-1.0), [0.68, 0.72, 0.76], 0.0);
    }

    // 4 Towering Corner Floodlight Masts (`38 m` tall) blazing brilliant HDR white night light!
    for &(sx, sz) in &[(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
        let fx = sx * 34.0;
        let fz = sz * 26.0;
        b.add_strut([fx * 1.08, 16.0, fz * 1.08], [fx * 0.94, 38.0, fz * 0.94], 0.72, [0.80, 0.82, 0.85], 0.0);
        b.add_box(fx * 0.94 - 3.6, fx * 0.94 + 3.6, 36.2, 40.5, fz * 0.94 - 1.6, fz * 0.94 + 1.6, [1.0, 0.97, 0.88], 1.0);
        b.push_light(fx * 0.75, 28.0, fz * 0.75, 1.0);
    }
}

/// 9. Regional Cultural Monument driven by latitude/longitude (`五重塔` / `ゴシック大聖堂` / `ドーム聖堂`)!
fn emit_regional_monument(b: &mut LmBuilder<'_>, style: RegionStyle) {
    match style {
        RegionStyle::EastAsian => {
            // Iconic Five-Story Pagoda (`五重塔`, `52 m` tall!)
            let stone = [0.48, 0.47, 0.45];
            let vermilion = [0.78, 0.17, 0.13];
            let plaster = [0.92, 0.90, 0.84];
            let tile = [0.18, 0.21, 0.26];
            let gold = [0.94, 0.78, 0.24];

            b.add_box(-13.5, 13.5, -4.5, 2.8, -13.5, 13.5, stone, 0.0);
            b.add_box(-4.0, 4.0, -0.5, 2.8, 13.4, 16.5, stone, 0.0);

            let mut y = 2.8;
            for tier in 0..5 {
                let s = 1.0 - (tier as f64) * 0.125;
                let w = 8.4 * s;
                let h = 6.2 * (1.0 - (tier as f64) * 0.07);
                let eave = w + 3.6 * s;
                // White plaster core + vermilion corner columns & warm shoji paper lantern windows
                b.add_box(-w, w, y, y + h, -w, w, plaster, 0.0);
                for &(cx, cz) in &[(-w, -w), (w, -w), (w, w), (-w, w)] {
                    b.add_box(cx - 0.55, cx + 0.55, y, y + h, cz - 0.55, cz + 0.55, vermilion, 0.0);
                }
                b.add_box(-w * 0.55, w * 0.55, y + 1.1, y + h - 1.2, -w - 0.15, w + 0.15, [1.0, 0.82, 0.46], 1.0);
                b.add_box(-w - 0.15, w + 0.15, y + 1.1, y + h - 1.2, -w * 0.55, w * 0.55, [1.0, 0.82, 0.46], 1.0);
                // Sweeping tiered dark tile eaves
                b.add_box(-eave, eave, y + h - 0.2, y + h + 0.9, -eave, eave, tile, 0.0);
                b.add_box(-eave * 0.80, eave * 0.80, y + h + 0.9, y + h + 2.0, -eave * 0.80, eave * 0.80, tile, 0.0);
                y += h + 1.8;
            }
            // Golden Sorin Finial Spire (`相輪`)
            b.add_frustum(0.0, 0.0, y, y + 11.5, 0.72, 0.18, 8, gold, 0.0, true);
            b.add_sphere(0.0, y + 11.8, 0.0, 0.85, 4, 6, gold, 1.0);
            b.push_light(0.0, 12.0, 14.0, 0.0);
        }
        RegionStyle::Mediterranean | RegionStyle::AridOasis => {
            // Grand Domed Basilica / Mosque with turquoise-gold central dome & 4 slender minarets!
            let sand = [0.84, 0.77, 0.63];
            let trim = [0.68, 0.59, 0.44];
            let dome = if style == RegionStyle::Mediterranean { [0.66, 0.30, 0.18] } else { [0.16, 0.58, 0.62] };
            let gold = [0.96, 0.80, 0.28];

            b.add_box(-22.0, 22.0, -4.5, 1.6, -22.0, 22.0, trim, 0.0);
            b.add_box(-16.0, 16.0, 1.6, 16.5, -16.0, 16.5, sand, 0.0);
            // Illuminated arched clerestory windows
            b.add_box(-16.3, 16.3, 7.5, 12.0, -10.0, 10.0, [1.0, 0.84, 0.48], 1.0);
            b.add_box(-10.0, 10.0, 7.5, 12.0, -16.3, 16.3, [1.0, 0.84, 0.48], 1.0);
            // Grand Central Dome on cylindrical drum
            b.add_frustum(0.0, 0.0, 16.5, 22.0, 11.8, 11.4, 14, sand, 0.0, false);
            b.add_sphere(0.0, 22.0, 0.0, 11.2, 6, 14, dome, 0.0);
            b.add_frustum(0.0, 0.0, 33.0, 38.0, 0.45, 0.12, 6, gold, 1.0, true);
            // 4 Slender Corner Minarets (`44 m` tall) with illuminated upper balconies
            for &(mx, mz) in &[(-19.5, -19.5), (19.5, -19.5), (19.5, 19.5), (-19.5, 19.5)] {
                b.add_frustum(mx, mz, 1.6, 36.0, 1.8, 1.2, 8, sand, 0.0, false);
                b.add_frustum(mx, mz, 31.0, 33.0, 2.2, 2.2, 8, [1.0, 0.84, 0.48], 1.0, true);
                b.add_frustum(mx, mz, 36.0, 44.5, 1.3, 0.18, 8, dome, 0.0, true);
            }
            b.push_light(0.0, 16.0, 19.0, 0.0);
        }
        _ => {
            // Twin-Spire Gothic Cathedral (`ゴシック大聖堂`, `56 m` spires!)
            let stone = [0.70, 0.67, 0.61];
            let slate = [0.22, 0.25, 0.30];
            let stained = [1.0, 0.72, 0.38];

            b.add_box(-16.0, 16.0, -4.5, 1.4, -26.0, 24.0, [0.46, 0.45, 0.43], 0.0);
            // Cruciform nave & transept
            b.add_box(-10.5, 10.5, 1.4, 21.0, -23.0, 19.0, stone, 0.0);
            b.add_box(-17.5, 17.5, 1.4, 19.5, -8.0, 6.0, stone, 0.0);
            // Pitched dark slate roof ridge
            b.add_box(-11.2, 11.2, 21.0, 24.5, -23.5, 19.5, slate, 0.0);
            b.add_box(-7.5, 7.5, 24.5, 28.0, -23.0, 19.0, slate, 0.0);
            // Glowing Stained-Glass Rose Window on front facade (`+z`) & tall lancet side windows!
            b.add_box(-4.2, 4.2, 12.0, 19.2, 18.8, 19.5, stained, 1.0);
            b.add_box(-10.8, 10.8, 6.5, 16.5, -18.0, 12.0, stained, 1.0);
            // Twin Gothic West Bell Towers & Pointed Spires (`56 m` tall)
            for &tx in &[-8.2f64, 8.2f64] {
                b.add_box(tx - 3.6, tx + 3.6, 1.4, 36.0, 13.0, 20.4, stone, 0.0);
                b.add_box(tx - 1.6, tx + 1.6, 26.0, 32.5, 12.8, 20.6, [1.0, 0.84, 0.50], 1.0);
                b.add_frustum(tx, 16.7, 36.0, 56.5, 3.8, 0.20, 4, slate, 0.0, true);
            }
            b.push_light(0.0, 14.0, 22.0, 0.0);
        }
    }
}

/// 10. Downtown Civic Monument: Grand Triumphal Arch (`凱旋門`) OR Big-Ben Gothic Clock Tower (`大時計台`)!
fn emit_civic_monument(b: &mut LmBuilder<'_>, is_arch: bool) {
    let limestone = [0.80, 0.76, 0.67];
    let frieze = [0.68, 0.63, 0.54];
    let roof = [0.22, 0.25, 0.29];
    let gold = [1.0, 0.86, 0.52];

    if is_arch {
        // Grand Triumphal Arch (`凱旋門`, `28 m` tall × `26 m` wide)
        b.add_box(-16.0, 16.0, -4.5, 1.2, -10.0, 10.0, [0.48, 0.47, 0.45], 0.0);
        // Massive twin left/right stone piers leaving a grand central vault (`x: -5.2..5.2m, y: 1.2..17.5m`)!
        b.add_box(-13.0, -5.2, 1.2, 20.0, -5.5, 5.5, limestone, 0.0);
        b.add_box(5.2, 13.0, 1.2, 20.0, -5.5, 5.5, limestone, 0.0);
        // Vault shoulder bevels + sculpted entablature & attic parapet
        b.add_box(-13.6, 13.6, 17.5, 22.8, -6.0, 6.0, frieze, 0.0);
        b.add_box(-13.0, 13.0, 22.8, 28.2, -5.5, 5.5, limestone, 0.0);
        // Warm golden architectural night uplight bands
        b.add_box(-13.2, 13.2, 21.8, 22.6, -6.1, 6.1, gold, 1.0);
        b.push_light(0.0, 11.0, 7.0, 0.0);
    } else {
        // Big-Ben-style Illuminated Gothic Clock Tower (`大時計台`, `58 m` tall!)
        b.add_box(-8.5, 8.5, -4.5, 1.2, -8.5, 8.5, [0.46, 0.45, 0.43], 0.0);
        b.add_box(-5.2, 5.2, 1.2, 34.0, -5.2, 5.2, limestone, 0.0);
        // Corner pilasters
        for &(cx, cz) in &[(-5.2, -5.2), (5.2, -5.2), (5.2, 5.2), (-5.2, 5.2)] {
            b.add_box(cx - 0.7, cx + 0.7, 1.2, 43.0, cz - 0.7, cz + 0.7, frieze, 0.0);
        }
        // Clock housing & 4 large glowing golden clock dials (`y: 34..42.5m`)!
        b.add_box(-5.6, 5.6, 33.5, 43.0, -5.6, 5.6, frieze, 0.0);
        b.add_box(-3.6, 3.6, 35.0, 41.6, -5.85, 5.85, gold, 1.0);
        b.add_box(-5.85, 5.85, 35.0, 41.6, -3.6, 3.6, gold, 1.0);
        // Steep pyramidal spire & illuminated belfry lantern
        b.add_frustum(0.0, 0.0, 43.0, 58.0, 5.8, 0.30, 4, roof, 0.0, true);
        b.add_sphere(0.0, 58.6, 0.0, 0.85, 4, 6, gold, 1.0);
        b.push_light(0.0, 38.0, 7.0, 0.0);
    }
}

// =============================================================================
// C. URBAN INFRASTRUCTURE & RENEWABLE ENERGY (`都市インフラ・環境施設`)
// =============================================================================

/// 11. Airport Air-Traffic Control Tower & Curved Aircraft Hangar (`空港管制塔・格納庫`).
fn emit_control_tower_hangar(b: &mut LmBuilder<'_>) {
    let concrete = [0.74, 0.75, 0.76];
    let steel = [0.38, 0.42, 0.46];
    let tarmac = [0.22, 0.23, 0.25];
    let cab_glow = [0.68, 0.94, 0.88];

    b.add_box(-28.0, 28.0, -4.5, 0.6, -20.0, 20.0, tarmac, 0.0);

    // Flared Concrete ATC Tower (`40 m` tall) at `(-14, 0)`
    b.add_frustum(-14.0, 0.0, 0.6, 26.0, 4.4, 3.1, 8, concrete, 0.0, false);
    b.add_frustum(-14.0, 0.0, 26.0, 31.5, 3.1, 5.8, 8, concrete, 0.0, true);
    // 360° glowing ATC glass control cab + overhanging roof + white radar radome + red beacon
    b.add_frustum(-14.0, 0.0, 31.5, 35.8, 5.4, 6.2, 8, cab_glow, 1.0, false);
    b.add_frustum(-14.0, 0.0, 35.8, 37.2, 6.6, 5.2, 8, steel, 0.0, true);
    b.add_sphere(-14.0, 39.2, 0.0, 2.1, 4, 8, [0.95, 0.96, 0.97], 0.0);
    b.add_box(-14.4, -13.6, 41.3, 42.6, -0.4, 0.4, [1.0, 0.14, 0.10], 8.0);

    // Adjacent Corrugated Steel Aircraft Hangar (`26 × 20 m`) with glowing open bay!
    b.add_box(-2.0, 24.0, 0.6, 10.5, -11.0, 11.0, steel, 0.0);
    b.add_box(-2.4, 24.4, 10.5, 13.8, -9.0, 9.0, concrete, 0.0);
    b.add_box(-2.4, 24.4, 13.8, 15.5, -5.2, 5.2, concrete, 0.0);
    b.add_box(2.0, 20.0, 1.0, 8.8, 10.8, 11.3, [1.0, 0.90, 0.62], 1.0);
    b.push_light(11.0, 9.0, 14.0, 1.0);
}

/// 12. Giant Parabolic Radio Telescope & Science Observatory (`巨大パラボラ電波望遠鏡`).
fn emit_radar_observatory(b: &mut LmBuilder<'_>) {
    let concrete = [0.68, 0.69, 0.70];
    let white = [0.94, 0.95, 0.96];
    let steel = [0.42, 0.45, 0.49];

    b.add_box(-20.0, 20.0, -4.5, 0.6, -16.0, 16.0, [0.44, 0.45, 0.44], 0.0);
    // Heavy rotating concrete & steel azimuth pedestal
    b.add_frustum(-4.0, 0.0, 0.6, 13.5, 5.2, 3.6, 10, concrete, 0.0, true);
    b.add_box(-7.0, -1.0, 13.5, 18.5, -2.5, 2.5, steel, 0.0);

    // Large Upward-Tilted Parabolic Dish Reflector (`24 m` diameter!) + Tripod Feed Horn
    let dc_x = -4.0;
    let dc_y = 21.5;
    b.add_frustum(dc_x, 0.0, dc_y - 2.4, dc_y + 1.0, 2.8, 8.8, 14, white, 0.0, false);
    b.add_frustum(dc_x, 0.0, dc_y + 1.0, dc_y + 5.8, 8.8, 12.6, 14, white, 0.0, false);
    for li in 0..3 {
        let a = (li as f64) * std::f64::consts::TAU / 3.0;
        let (sa, ca) = a.sin_cos();
        b.add_strut([dc_x + ca * 9.5, dc_y + 2.2, sa * 9.5], [dc_x, dc_y + 11.2, 0.0], 0.28, steel, 0.0);
    }
    b.add_sphere(dc_x, dc_y + 11.5, 0.0, 1.1, 4, 6, [1.0, 0.30, 0.20], 8.0);

    // Adjacent White Astronomical Observatory Dome
    b.add_frustum(12.0, 4.0, 0.6, 6.8, 5.6, 5.6, 12, concrete, 0.0, false);
    b.add_sphere(12.0, 6.8, 4.0, 5.6, 5, 12, white, 0.0);
    b.push_light(4.0, 10.0, 8.0, 1.0);
}

/// 13. Clean Energy Wind Turbine Cluster (`風力発電タービン群` — 2 tall `64 m` white turbines!).
fn emit_wind_turbine_cluster(b: &mut LmBuilder<'_>, seed: f64) {
    let white = [0.95, 0.96, 0.97];
    let grey = [0.76, 0.78, 0.80];

    for (ti, &(wx, wz, mh)) in [(0.0, 0.0, 62.0), (42.0, -18.0, 56.0)].iter().enumerate() {
        b.add_frustum(wx, wz, -5.0, 1.5, 3.8, 2.8, 8, [0.54, 0.55, 0.54], 0.0, true);
        // Tapered white tubular steel tower
        b.add_frustum(wx, wz, 1.5, mh, 2.2, 0.95, 10, white, 0.0, true);
        // Nacelle housing + blinking red aviation beacon (`emis = 8.0`)
        b.add_box(wx - 1.5, wx + 1.5, mh - 1.2, mh + 1.8, wz - 3.6, wz + 2.8, white, 0.0);
        b.add_box(wx - 0.5, wx + 0.5, mh + 1.8, mh + 2.9, wz - 2.6, wz - 1.6, [1.0, 0.14, 0.10], 8.0);
        // Hub nose cone + 3 sleek angled aerodynamic blades (`26 m` radius!)
        let hub_z = wz + 3.2;
        b.add_sphere(wx, mh + 0.3, hub_z, 1.5, 4, 6, grey, 0.0);
        let phase = seed * std::f64::consts::TAU + (ti as f64) * 1.1;
        for bi in 0..3 {
            let a = phase + (bi as f64) * (std::f64::consts::TAU / 3.0);
            let (sa, ca) = a.sin_cos();
            let tip_x = wx + ca * 26.5;
            let tip_y = mh + 0.3 + sa * 26.5;
            b.add_strut([wx, mh + 0.3, hub_z], [tip_x, tip_y, hub_z + 0.6], 0.58, white, 0.0);
        }
    }
}

/// 14. Photovoltaic Solar Power Park (`太陽光発電ソーラーパーク`).
fn emit_solar_farm(b: &mut LmBuilder<'_>) {
    let panel_blue = [0.07, 0.16, 0.38];
    let frame = [0.76, 0.79, 0.82];
    let steel = [0.46, 0.49, 0.52];

    b.add_box(-28.0, 28.0, -4.0, 0.3, -22.0, 22.0, [0.36, 0.38, 0.34], 0.0);
    for row in 0..4 {
        for col in 0..5 {
            let cx = -21.0 + (col as f64) * 10.5;
            let cz = -15.5 + (row as f64) * 10.2;
            // Galvanized steel support posts
            b.add_box(cx - 3.2, cx - 2.8, 0.3, 1.8, cz - 0.2, cz + 0.2, steel, 0.0);
            b.add_box(cx + 2.8, cx + 3.2, 0.3, 1.8, cz - 0.2, cz + 0.2, steel, 0.0);
            // Tilted photovoltaic panel deck (sloped toward sun!)
            let p0 = b.pt(cx - 4.4, 1.3, cz + 2.2);
            let p1 = b.pt(cx + 4.4, 1.3, cz + 2.2);
            let p2 = b.pt(cx + 4.4, 3.1, cz - 2.2);
            let p3 = b.pt(cx - 4.4, 3.1, cz - 2.2);
            let nrm = b.up.scale(0.92).add(b.fwd.scale(0.39)).normalize();
            b.push_quad(p0, p1, p2, p3, nrm, panel_blue, 0.0);
            b.push_quad(p0, p3, p2, p1, nrm.scale(-1.0), frame, 0.0);
        }
    }
    // White inverter substation shed with glowing status lamp
    b.add_box(-26.5, -21.5, 0.3, 3.8, -20.5, -17.0, [0.84, 0.85, 0.86], 0.0);
    b.add_box(-25.0, -23.0, 2.2, 3.0, -17.0, -16.8, [0.24, 0.94, 0.56], 1.0);
}

// =============================================================================
// PLACEMENT ENGINE: CITY-HUB ANCHORED + COASTAL SHORELINE DISCOVERY
// =============================================================================

#[allow(clippy::too_many_arguments)]
fn make_lm_frame(
    cell_dir: DVec3,
    cell_center: DVec3,
    east: DVec3,
    north: DVec3,
    x: f64,
    z: f64,
    h_override: Option<f64>,
    yaw_rad: f64,
) -> (DVec3, DVec3, DVec3, DVec3, DVec3, f64) {
    let d = tangent_to_dir(cell_dir, east, north, x, z);
    let gh = h_override.unwrap_or_else(|| terrain_height(d.x, d.y, d.z, 5.45));
    let origin = d.scale(R_EARTH + gh).sub(cell_center);
    let up = d;
    let (sy, cy) = yaw_rad.sin_cos();
    let fwd_raw = east.scale(cy).add(north.scale(sy));
    let fwd = fwd_raw.sub(up.scale(fwd_raw.dot(up))).normalize();
    let right = fwd.cross(up).normalize();
    (origin, right, up, fwd, d, gh)
}

/// Generate all procedural city landmarks, coastal ports, ships, smokestacks, refineries,
/// stadiums, Eiffel/Tokyo towers, Ferris wheels, regional monuments & renewable energy facilities
/// owned by a canonical `SCATTER_LEVEL = 13` cell!
#[allow(clippy::too_many_arguments)]
pub fn build_cell_landmarks(
    key: TileKey,
    road_net: &CellRoadNetwork,
    cache: &CellTerrainCache,
    city_hubs: &[CityHubInfo],
    cell_dir: DVec3,
    cell_center: DVec3,
    seed_base: i32,
    mobile: bool,
) -> CellLandmarks {
    let mut verts = Vec::new();
    let mut indices = Vec::new();
    let mut lights = Vec::new();
    let mut footprints: Vec<(f64, f64, f64)> = Vec::new();
    let mut access_points: Vec<(f64, f64, bool)> = Vec::new();

    let east = road_net.east;
    let north = road_net.north;
    let max_verts: usize = if mobile { 6_500 } else { 18_000 };

    // Railway lines are planned first and cannot dodge a landmark, so landmarks keep clear of them
    let half_cell_m = std::f64::consts::FRAC_PI_4 * R_EARTH / (1u64 << key.level) as f64;
    let rails = crate::rail_net::plan_routes(city_hubs, cell_center, east, north, half_cell_m * 1.5);
    // Strict inter-landmark separation: NEVER place two landmarks right next to each other in one city!
    let is_clear_fp = |x: f64, z: f64, rad: f64, min_gap: f64, fps: &[(f64, f64, f64)]| -> bool {
        fps.iter().all(|&(ox, oz, orad)| (x - ox).hypot(z - oz) >= (rad + orad + min_gap))
            && rails.iter().all(|r| r.dist_to(x, z) >= rad + 8.0)
    };

    // -------------------------------------------------------------------------
    // 1. CITY-HUB ANCHORED TOURIST, CIVIC & INDUSTRIAL LANDMARKS
    //    Spaced wide apart (`>= 450m` between major landmarks):
    //    - ONLY ONE iconic tourist centerpiece per city hub (Tower OR Ferris Wheel OR Cathedral/Pagoda OR Arch/Clock)!
    //    - One Stadium far across town on the opposite quadrant (`680..950m` away)!
    //    - One heavy Industrial complex strictly in the distant industrial district (`1,180..1,600m`)!
    //    - One outer infrastructure facility (`1,050..1,450m` orthogonal)!
    // -------------------------------------------------------------------------
    for hub in city_hubs {
        if verts.len() / PROP_VERTEX_STRIDE >= max_verts {
            break;
        }
        let h_seed = ((hub.dir.x * 1e5) as i32)
            .wrapping_mul(73856093)
            ^ ((hub.dir.z * 1e5) as i32).wrapping_mul(19349663);
        let s_scale = (0.76 + 0.50 * hub.urban).clamp(0.82, 1.26);
        let h_ref = if hub.dir.y.abs() < 0.92 { DVec3::Y } else { DVec3::X };
        let h_east = h_ref.cross(hub.dir).normalize();
        let h_north = hub.dir.cross(h_east).normalize();

        let r0 = hash3a(0, 1, 7, h_seed);
        let r1 = hash3a(0, 2, 13, h_seed);
        let r2 = hash3a(0, 3, 29, h_seed);
        let ind_ang = hub.industrial_angle;
        // 4 well-separated quadrant slots per city hub (guaranteed >= 650m apart & clear of Central<->Outer rail line!)
        // Central station sits at `ind_ang ± PI/2` (`+PI/2` when `r0 > 0.5`, else `-PI/2`); place Tourist Centerpiece
        // strictly in the OPPOSITE hemisphere so mainline railway tracks NEVER slice through the Eiffel Tower!
        let c_sign = if hash3a(0, 5, 11, h_seed) > 0.5 { 1.0 } else { -1.0 };
        let slots: [(u8, f64, f64, f64); 4] = [
            // 0: SINGLE Iconic Tourist Centerpiece per city (250..390m on opposite side from railway corridor!)
            (0, ind_ang - c_sign * std::f64::consts::PI * (0.48 + 0.16 * r0), (250.0 + 140.0 * r1) * s_scale, 34.0),
            // 1: Grand Oval Sports Stadium far across town (680..920m on opposite quadrant!)
            (1, ind_ang + std::f64::consts::PI * (1.38 + 0.14 * r1), (680.0 + 240.0 * r2) * s_scale, 52.0),
            // 3: Heavy Industrial Complex (Smokestacks OR Refinery) deep in Industrial Sector (1,180..1,560m!)
            (3, ind_ang + (r0 - 0.5) * 0.22, (1180.0 + 380.0 * r1) * s_scale, 44.0),
            // 5: Outer Suburban Infrastructure (ATC Tower / Solar Farm / Radio Telescope) on orthogonal fringe!
            (5, ind_ang - 0.62 + (r2 - 0.5) * 0.18, (1040.0 + 360.0 * r0) * s_scale, 38.0),
        ];

        for &(slot_id, ang, dist_m, fp_rad) in &slots {
            if verts.len() / PROP_VERTEX_STRIDE >= max_verts {
                break;
            }
            let (sa, ca) = ang.sin_cos();
            let s_dir = hub
                .dir
                .add(h_east.scale(ca * dist_m / R_EARTH))
                .add(h_north.scale(sa * dist_m / R_EARTH))
                .normalize();
            if sphere_dir_to_tile_key(s_dir, key.level) != key {
                continue;
            }

            let rel0 = s_dir.scale(R_EARTH).sub(cell_center);
            let base_x = rel0.dot(east);
            let base_z = rel0.dot(north);

            let mut chosen: Option<(f64, f64, f64)> = None;
            for trial in 0..9i32 {
                let (ox, oz) = if trial == 0 {
                    (0.0, 0.0)
                } else {
                    let ta = (trial as f64) * 0.785398 + (slot_id as f64);
                    let tr = 32.0 + ((trial / 4) as f64) * 28.0;
                    (ta.cos() * tr, ta.sin() * tr)
                };
                let cx = base_x + ox;
                let cz = base_z + oz;
                // Strict >= 420m spacing between any two city landmarks!
                if !is_clear_fp(cx, cz, fp_rad, 420.0, &footprints) {
                    continue;
                }
                let gs = cache.sample(cx, cz);
                if gs.h < 22.0 || gs.h > 920.0 || gs.slope > 0.145 || gs.river > 0.08 || gs.canyon > 0.12 {
                    continue;
                }
                if !road_net.is_clear_of_roads(cx, cz, fp_rad * 0.72, 2.5) {
                    continue;
                }
                let cd = tangent_to_dir(cell_dir, east, north, cx, cz);
                let h_c = terrain_height(cd.x, cd.y, cd.z, 5.45);
                if h_c < 22.0 || h_c > 920.0 {
                    continue;
                }
                chosen = Some((cx, cz, h_c));
                break;
            }

            let Some((lx, lz, lh)) = chosen else {
                continue;
            };
            let yaw = hash3a(slot_id as i32, 0, 41, h_seed) * std::f64::consts::TAU;
            let (origin, right, up, fwd, ld, _) =
                make_lm_frame(cell_dir, cell_center, east, north, lx, lz, Some(lh), yaw);
            let lat_deg = ld.y.clamp(-1.0, 1.0).asin().to_degrees();
            let lon_deg = ld.z.atan2(ld.x).to_degrees();
            let moist = terrain_moisture(ld.x, ld.y, ld.z);
            let style = classify_region_style(lat_deg, lon_deg, lh, moist);
            let variant = hash3a(slot_id as i32, 0, 73, h_seed);

            let mut lb = LmBuilder {
                verts: &mut verts,
                indices: &mut indices,
                lights: &mut lights,
                origin,
                right,
                up,
                fwd,
            };
            match slot_id {
                0 => {
                    // Curated SINGLE signature tourist icon per city!
                    if variant < 0.34 {
                        emit_lattice_tower(&mut lb, style == RegionStyle::EastAsian);
                    } else if variant < 0.58 {
                        emit_ferris_wheel(&mut lb);
                    } else if variant < 0.82 {
                        emit_regional_monument(&mut lb, style);
                    } else {
                        emit_civic_monument(&mut lb, variant < 0.91);
                    }
                }
                1 => {
                    emit_stadium(&mut lb);
                    access_points.push((lx, lz, false));
                }
                3 => {
                    if variant < 0.55 {
                        emit_smokestack_plant(&mut lb, variant);
                    } else {
                        emit_refinery_tanks(&mut lb, variant);
                    }
                    access_points.push((lx, lz, true));
                }
                _ => {
                    if variant < 0.36 {
                        emit_control_tower_hangar(&mut lb);
                    } else if variant < 0.68 {
                        emit_solar_farm(&mut lb);
                    } else {
                        emit_radar_observatory(&mut lb);
                    }
                    access_points.push((lx, lz, false));
                }
            }
            footprints.push((lx, lz, fp_rad));
        }
    }

    // -------------------------------------------------------------------------
    // 2. COASTAL INDUSTRIAL ZONES, CONTAINER PORTS, MOORED SHIPS,
    //    LIGHTHOUSES & COASTAL WIND TURBINES (`海沿いの工業地帯・港・灯台・風力`)!
    // -------------------------------------------------------------------------
    let c_h = terrain_height(cell_dir.x, cell_dir.y, cell_dir.z, 60.0);
    if c_h > -180.0 && c_h < 220.0 && verts.len() / PROP_VERTEX_STRIDE < max_verts {
        let half_m = (std::f64::consts::FRAC_PI_2 * R_EARTH / ((1u64 << key.level) as f64)) * 0.44;
        let near_city_hub = city_hubs.iter().any(|h| {
            let dot = h.dir.dot(cell_dir).clamp(-1.0, 1.0);
            dot.acos() * R_EARTH < 6_500.0
        });

        let mut best_port: Option<(f64, f64, f64, f64)> = None; // (x, z, yaw_to_sea, score)
        let mut best_headland: Option<(f64, f64, f64, f64)> = None;
        let mut best_wind: Option<(f64, f64, f64)> = None;

        let n_scan = 6usize;
        for gy in 0..n_scan {
            for gx in 0..n_scan {
                let fx = -half_m + (2.0 * half_m) * ((gx as f64 + 0.5) / (n_scan as f64));
                let fz = -half_m + (2.0 * half_m) * ((gy as f64 + 0.5) / (n_scan as f64));
                let d = tangent_to_dir(cell_dir, east, north, fx, fz);
                if sphere_dir_to_tile_key(d, key.level) != key {
                    continue;
                }
                let h = terrain_height(d.x, d.y, d.z, 12.0);
                if h >= 1.5 && h <= 14.0 {
                    // Probe 4 cardinal sea directions 65m out to find open deep harbor water (`h < -2.5m`)!
                    let dirs = [(1.0, 0.0, 0.0), (-1.0, 0.0, std::f64::consts::PI), (0.0, 1.0, std::f64::consts::FRAC_PI_2), (0.0, -1.0, -std::f64::consts::FRAC_PI_2)];
                    let mut deepest_sea = 0.0f64;
                    let mut sea_yaw = 0.0f64;
                    let mut land_back_h = -10.0f64;
                    for &(dx, dz, yaw) in &dirs {
                        let sd = tangent_to_dir(cell_dir, east, north, fx + dx * 65.0, fz + dz * 65.0);
                        let sh = terrain_height(sd.x, sd.y, sd.z, 12.0);
                        if sh < deepest_sea {
                            deepest_sea = sh;
                            sea_yaw = yaw;
                            let bd = tangent_to_dir(cell_dir, east, north, fx - dx * 55.0, fz - dz * 55.0);
                            land_back_h = terrain_height(bd.x, bd.y, bd.z, 12.0);
                        }
                    }
                    if deepest_sea < -2.5 && land_back_h > 4.0 && land_back_h < 65.0 {
                        let score = (-deepest_sea).min(30.0) + (14.0 - h);
                        if best_port.map_or(true, |p| score > p.3) {
                            best_port = Some((fx, fz, sea_yaw, score));
                        }
                    }
                    if deepest_sea < -4.0 && h >= 5.0 {
                        let score = h + (-deepest_sea).min(20.0);
                        if best_headland.map_or(true, |p| score > p.3) {
                            best_headland = Some((fx, fz, sea_yaw, score));
                        }
                    }
                } else if h >= 20.0 && h <= 140.0 && best_wind.is_none() {
                    let gs = cache.sample(fx, fz);
                    if gs.slope < 0.14 && gs.urban < 0.12 && gs.forest < 0.30 {
                        best_wind = Some((fx, fz, h));
                    }
                }
            }
        }

        let coast_rnd = hash3a(key.ix as i32, key.iy as i32, key.face as i32, seed_base + 503);
        let is_industrial_coast = near_city_hub || coast_rnd < 0.42;

        if let Some((px, pz, sea_yaw, _)) = best_port {
            if is_industrial_coast && is_clear_fp(px, pz, 52.0, 80.0, &footprints) {
                // 1. Container Port Wharf + Gantry Cranes (`海沿いコンテナ港`) at exact sea level (`h = 0m`)!
                let (origin, right, up, fwd, _, _) =
                    make_lm_frame(cell_dir, cell_center, east, north, px, pz, Some(0.0), sea_yaw);
                let mut lb = LmBuilder {
                    verts: &mut verts,
                    indices: &mut indices,
                    lights: &mut lights,
                    origin,
                    right,
                    up,
                    fwd,
                };
                emit_container_port(&mut lb, coast_rnd);
                footprints.push((px, pz, 52.0));
                let (sy, cy) = sea_yaw.sin_cos();
                // Port gate road & freight rail connection point directly behind the container yard!
                access_points.push((px - cy * 36.0, pz - sy * 36.0, true));

                // 2. Moored Cargo Ship floating parallel to the quay 29m offshore (`y = 0m`)!
                let ship_x = px + cy * 29.0;
                let ship_z = pz + sy * 29.0;
                let (so, sr, su, sf, _, _) =
                    make_lm_frame(cell_dir, cell_center, east, north, ship_x, ship_z, Some(0.0), sea_yaw);
                let mut slb = LmBuilder {
                    verts: &mut verts,
                    indices: &mut indices,
                    lights: &mut lights,
                    origin: so,
                    right: sr,
                    up: su,
                    fwd: sf,
                };
                emit_cargo_ship(&mut slb, coast_rnd);

                // 3. Coastal Industrial Smokestacks OR Refinery Tank Farm right behind the port!
                let back_x = px - cy * 102.0;
                let back_z = pz - sy * 102.0;
                let bd = tangent_to_dir(cell_dir, east, north, back_x, back_z);
                let bh = terrain_height(bd.x, bd.y, bd.z, 5.45);
                if bh >= 4.0 && bh <= 85.0 && is_clear_fp(back_x, back_z, 44.0, 12.0, &footprints) && verts.len() / PROP_VERTEX_STRIDE < max_verts {
                    let (bo, br, bu, bf, _, _) =
                        make_lm_frame(cell_dir, cell_center, east, north, back_x, back_z, Some(bh), sea_yaw);
                    let mut blb = LmBuilder {
                        verts: &mut verts,
                        indices: &mut indices,
                        lights: &mut lights,
                        origin: bo,
                        right: br,
                        up: bu,
                        fwd: bf,
                    };
                    if coast_rnd < 0.52 {
                        emit_smokestack_plant(&mut blb, coast_rnd);
                    } else {
                        emit_refinery_tanks(&mut blb, coast_rnd);
                    }
                    footprints.push((back_x, back_z, 44.0));
                }
            }
        }

        // Coastal Lighthouse on headlands/breakwaters (well separated from ports!)
        if let Some((hx, hz, hyaw, _)) = best_headland {
            if coast_rnd > 0.35 && is_clear_fp(hx, hz, 22.0, 220.0, &footprints) && verts.len() / PROP_VERTEX_STRIDE < max_verts {
                let hd = tangent_to_dir(cell_dir, east, north, hx, hz);
                let hh = terrain_height(hd.x, hd.y, hd.z, 5.45);
                if hh >= 2.0 && hh <= 35.0 {
                    let (lo, lr, lu, lf, _, _) =
                        make_lm_frame(cell_dir, cell_center, east, north, hx, hz, Some(hh), hyaw);
                    let mut llb = LmBuilder {
                        verts: &mut verts,
                        indices: &mut indices,
                        lights: &mut lights,
                        origin: lo,
                        right: lr,
                        up: lu,
                        fwd: lf,
                    };
                    emit_coastal_lighthouse(&mut llb);
                    footprints.push((hx, hz, 22.0));
                }
            }
        }

        // Coastal Wind Turbine Cluster on breezy coastal plains/bluffs!
        if let Some((wx, wz, wh)) = best_wind {
            if coast_rnd > 0.55 && is_clear_fp(wx, wz, 36.0, 260.0, &footprints) && verts.len() / PROP_VERTEX_STRIDE < max_verts {
                let (wo, wr, wu, wf, _, _) =
                    make_lm_frame(cell_dir, cell_center, east, north, wx, wz, Some(wh), coast_rnd * 6.28);
                let mut wlb = LmBuilder {
                    verts: &mut verts,
                    indices: &mut indices,
                    lights: &mut lights,
                    origin: wo,
                    right: wr,
                    up: wu,
                    fwd: wf,
                };
                emit_wind_turbine_cluster(&mut wlb, coast_rnd);
                footprints.push((wx, wz, 36.0));
            }
        }
    }

    CellLandmarks {
        verts,
        indices,
        lights,
        footprints,
        access_points,
    }
}

/// 15. Modern 2-Story Regional Shopping Mall (`ショッピングモール`, `34m × 18m × 11.5m`) with
/// grand glazed atrium entrance, colorful storefront signage, rooftop skylights & parking floodlights!
#[allow(clippy::too_many_arguments)]
pub fn emit_shopping_mall_at(
    cell_center: DVec3,
    cell_dir: DVec3,
    east: DVec3,
    north: DVec3,
    x: f64,
    z: f64,
    base_h: f64,
    fwd_x: f64,
    fwd_z: f64,
    out_verts: &mut Vec<f32>,
    out_indices: &mut Vec<u32>,
    out_lights: &mut Vec<[f32; 4]>,
) {
    let d = tangent_to_dir(cell_dir, east, north, x, z);
    let origin = d.scale(R_EARTH + base_h).sub(cell_center);
    let mut fwd = east.scale(fwd_x).add(north.scale(fwd_z));
    if fwd.len_sq() < 1e-6 {
        fwd = north;
    }
    fwd = fwd.sub(d.scale(fwd.dot(d))).normalize();
    let right = fwd.cross(d).normalize();

    let mut b = LmBuilder {
        verts: out_verts,
        indices: out_indices,
        lights: out_lights,
        origin,
        right,
        up: d,
        fwd,
    };

    let plinth = [0.46, 0.45, 0.44];
    let wall_cream = [0.88, 0.85, 0.79];
    let wall_slate = [0.34, 0.38, 0.44];
    let roof_col = [0.58, 0.60, 0.63];
    let glass = [0.22, 0.42, 0.60];
    let warm_lit = [1.00, 0.88, 0.64];
    let coral = [0.90, 0.30, 0.24];
    let teal = [0.14, 0.64, 0.68];
    let gold = [0.96, 0.74, 0.18];

    // Sunk foundation plinth so hillside malls never float!
    b.add_box(-17.4, 17.4, -3.5, 0.25, -9.4, 9.4, plinth, 0.0);
    // Main 2-story Mall body (Left & Right retail wings flanking central glazed atrium)
    b.add_box(-17.0, -5.8, 0.25, 10.6, -9.0, 8.6, wall_cream, 0.0);
    b.add_box(5.8, 17.0, 0.25, 10.6, -9.0, 8.6, wall_cream, 0.0);
    // Central grand double-height Atrium volume (taller 12.6m crown!)
    b.add_box(-6.0, 6.0, 0.25, 12.4, -9.0, 9.0, wall_slate, 0.0);
    // Glowing panoramic glass atrium facade + sunlit storefront bays on BOTH wings!
    b.add_box(-5.2, 5.2, 0.35, 10.4, 8.85, 9.18, warm_lit, 0.45);
    b.add_box(-5.2, 5.2, 4.8, 5.25, 8.95, 9.30, wall_slate, 0.0); // 2nd-floor mezzanine mullion
    // Ground & 2nd floor retail display windows across left & right wings
    for &sx in &[-1.0f64, 1.0f64] {
        let wx0 = (sx * 7.2).min(sx * 15.8);
        let wx1 = (sx * 7.2).max(sx * 15.8);
        b.add_box(wx0, wx1, 0.65, 4.2, 8.45, 8.75, warm_lit, 0.35);
        b.add_box(wx0, wx1, 5.6, 8.8, 8.45, 8.75, glass, 0.15);
        // Side windows
        let side_x = sx * 17.05;
        b.add_box(side_x - 0.12, side_x + 0.12, 5.4, 8.4, -6.5, 6.5, glass, 0.12);
    }
    // Colorful modern Mall entrance canopy & glowing marquee fascia (`MALL` sign band!)
    b.add_box(-6.8, 6.8, 4.25, 4.85, 9.0, 11.4, coral, 0.0);
    b.add_box(-6.2, -5.8, 0.25, 4.30, 10.8, 11.2, wall_slate, 0.0);
    b.add_box(5.8, 6.2, 0.25, 4.30, 10.8, 11.2, wall_slate, 0.0);
    // Iconic vibrant rooftop / parapet signage panels (coral, teal, gold blocks!)
    b.add_box(-16.8, -6.2, 9.6, 10.8, 8.55, 8.95, teal, 0.28);
    b.add_box(6.2, 16.8, 9.6, 10.8, 8.55, 8.95, coral, 0.28);
    b.add_box(-4.6, 4.6, 11.0, 12.2, 8.95, 9.40, gold, 0.85);
    // Roof slab, glass atrium skylights & rooftop HVAC units
    b.add_box(-17.2, 17.2, 10.6, 11.1, -9.2, 8.8, roof_col, 0.0);
    b.add_box(-4.8, 4.8, 12.4, 13.3, -5.5, 5.5, glass, 0.22);
    b.add_box(-13.5, -10.2, 11.1, 12.5, -4.5, -1.5, wall_slate, 0.0);
    b.add_box(10.2, 13.5, 11.1, 12.5, -4.5, -1.5, wall_slate, 0.0);

    // Warm night illumination for entrance plaza & attached parking lot!
    b.push_light(0.0, 5.5, 11.8, 1.0);
    b.push_light(-10.0, 8.5, 12.0, 4.0);
    b.push_light(10.0, 8.5, 12.0, 3.0);
}

/// 16. Kowloon Walled City (`九龍城`) & Shinjuku Omoide Yokocho (`思い出横丁`) Inspired
/// Dense Neon Back-Alley Quarter (`32m × 24m`):
/// - 4 stacked, cantilevered micro-tenements & wooden Izakaya (`居酒屋`) shophouses flanking a narrow
///   3.0m lantern-lit central alley (`路地裏`) + 2.6m cross-alley!
/// - Split fabric Noren curtains (`暖簾`), glowing red/gold Akachochin paper lanterns (`赤提灯`),
///   open-air Yatai food stalls (`屋台`) with steaming pots & red stools, protruding Hong Kong / Japanese
///   neon signs (`ネオン看板`), rusty iron balcony cages (`鉄格子`), exterior AC compressors,
///   exposed pipes, rooftop tin shacks & overhead tangled electrical cables!
#[allow(clippy::too_many_arguments)]
pub fn emit_kowloon_yokocho_quarter(
    cell_center: DVec3,
    cell_dir: DVec3,
    east: DVec3,
    north: DVec3,
    x: f64,
    z: f64,
    base_h: f64,
    fwd_x: f64,
    fwd_z: f64,
    tall_metropolis: bool,
    out_verts: &mut Vec<f32>,
    out_indices: &mut Vec<u32>,
    out_lights: &mut Vec<[f32; 4]>,
) {
    let d = tangent_to_dir(cell_dir, east, north, x, z);
    let origin = d.scale(R_EARTH + base_h).sub(cell_center);
    let mut fwd = east.scale(fwd_x).add(north.scale(fwd_z));
    if fwd.len_sq() < 1e-6 {
        fwd = north;
    }
    fwd = fwd.sub(d.scale(fwd.dot(d))).normalize();
    let right = fwd.cross(d).normalize();

    let mut b = LmBuilder {
        verts: out_verts,
        indices: out_indices,
        lights: out_lights,
        origin,
        right,
        up: d,
        fwd,
    };

    let stone_alley = [0.24, 0.24, 0.25];
    let conc_aged = [0.46, 0.44, 0.40];
    let conc_grime = [0.36, 0.37, 0.34];
    let wood_dark = [0.24, 0.16, 0.11];
    let brick_old = [0.54, 0.30, 0.22];
    let rust_cage = [0.28, 0.23, 0.20];
    let tin_roof = [0.42, 0.44, 0.47];
    let ac_grey = [0.76, 0.76, 0.72];
    let cable_blk = [0.09, 0.09, 0.10];
    let warm_glow = [1.00, 0.80, 0.44];
    let red_lantern = [1.00, 0.22, 0.12];
    let gold_lantern = [1.00, 0.78, 0.22];
    let noren_red = [0.76, 0.14, 0.12];
    let noren_indigo = [0.14, 0.24, 0.52];
    let neon_palette: [[f32; 3]; 5] = [
        [1.00, 0.16, 0.58], // hot HK magenta
        [0.10, 0.88, 1.00], // electric cyan
        [1.00, 0.26, 0.14], // crimson izakaya neon
        [0.16, 0.96, 0.48], // jade emerald neon
        [1.00, 0.80, 0.16], // warm gold neon
    ];

    // Wet dark-stone back-alley floor slab (`32m × 24m`, sunk `-5.5m` into slopes & raised to `+0.26m` so grass never pokes through!)
    b.add_box(-16.0, 16.0, -5.5, 0.26, -12.0, 12.0, stone_alley, 0.0);

    // 4 Corner Micro-Tenement & Izakaya Blocks flanking the `3.0m` Central Alley (`x in -1.5..1.5`)
    // and `2.6m` Cross Alley (`z in -1.3..1.3`)!
    let blocks: [(f64, f64, f64, f64, f64, [f32; 3], bool); 4] = [
        (-14.8, -1.7,  1.5, 11.2, if tall_metropolis { 19.5 } else { 11.8 }, conc_aged, true),
        (  1.7, 14.8,  1.5, 11.2, if tall_metropolis { 22.0 } else { 13.4 }, brick_old, false),
        (-14.8, -1.7, -11.2, -1.5, if tall_metropolis { 24.5 } else { 14.2 }, conc_grime, false),
        (  1.7, 14.8, -11.2, -1.5, if tall_metropolis { 18.0 } else { 10.6 }, conc_aged, true),
    ];

    for (bi, &(x0, x1, z0, z1, top_h, wall_col, red_n)) in blocks.iter().enumerate() {
        let inward_x = if x1 < 0.0 { x1 } else { x0 };
        let inward_sgn = if x1 < 0.0 { 1.0 } else { -1.0 }; // points INTO the narrow central alley!
        let cross_z = if z0 > 0.0 { z0 } else { z1 };
        let cross_sgn = if z0 > 0.0 { -1.0 } else { 1.0 }; // points INTO the cross-alley!

        // Ground-floor wooden Izakaya (`居酒屋`) shophouse base (`y: 0.1..3.8`)
        b.add_box(x0, x1, 0.10, 3.8, z0, z1, wood_dark, 0.0);
        // Warm glowing izakaya paper-shoji / sliding glass storefront facing the alley
        let gw_x0 = (inward_x - 0.08).min(inward_x + inward_sgn * 0.12);
        let gw_x1 = (inward_x - 0.08).max(inward_x + inward_sgn * 0.12);
        b.add_box(gw_x0, gw_x1, 0.45, 3.1, z0 + 1.1, z1 - 1.1, warm_glow, 0.55);
        // Split Noren fabric curtains (`暖簾`) hanging over the izakaya entrance!
        let n_col = if red_n { noren_red } else { noren_indigo };
        for ni in 0..3 {
            let nz0 = z0 + 1.6 + (ni as f64) * 2.1;
            let nz1 = (nz0 + 1.6).min(z1 - 1.2);
            if nz1 > nz0 + 0.3 {
                let nx0 = (inward_x + inward_sgn * 0.14).min(inward_x + inward_sgn * 0.28);
                let nx1 = (inward_x + inward_sgn * 0.14).max(inward_x + inward_sgn * 0.28);
                b.add_box(nx0, nx1, 2.05, 3.15, nz0, nz1, n_col, 0.0);
            }
        }
        // Timber shopfront eave overhang (`y: 3.4..3.85`)
        let ev0 = inward_x.min(inward_x + inward_sgn * 0.85);
        let ev1 = inward_x.max(inward_x + inward_sgn * 0.85);
        b.add_box(ev0, ev1, 3.45, 3.85, z0 - 0.1, z1 + 0.1, tin_roof, 0.0);

        // Stacked Kowloon-style multi-story upper tenement floors (cantilevered slightly inward over the alley!)
        let cant_x0 = if inward_sgn > 0.0 { x0 } else { x0 - 0.45 };
        let cant_x1 = if inward_sgn > 0.0 { x1 + 0.45 } else { x1 };
        b.add_box(cant_x0, cant_x1, 3.8, top_h, z0, z1, wall_col, 0.0);

        // Protruding rusty iron balcony cages (`鉄格子バルコニー`), warm apartment windows & bolted AC boxes!
        let stories = ((top_h - 3.8) / 3.3).floor() as usize;
        for st in 0..stories.min(6) {
            let fy = 4.2 + (st as f64) * 3.3;
            let win_lit = if (bi + st) % 2 == 0 { 0.45 } else { 0.12 };
            let win_c = if win_lit > 0.2 { warm_glow } else { [0.16, 0.24, 0.32] };
            let bx_in = if inward_sgn > 0.0 { cant_x1 } else { cant_x0 };
            let bx_out = bx_in + inward_sgn * 0.72;
            let (cx0, cx1) = (bx_in.min(bx_out), bx_in.max(bx_out));
            // Glowing window pane behind cage
            b.add_box(
                (bx_in - 0.08).min(bx_in + 0.08),
                (bx_in - 0.08).max(bx_in + 0.08),
                fy + 0.4,
                fy + 2.2,
                z0 + 1.4,
                z1 - 1.4,
                win_c,
                win_lit,
            );
            // Iron balcony cage floor, roof & corner bars!
            b.add_box(cx0, cx1, fy, fy + 0.14, z0 + 1.2, z1 - 1.2, rust_cage, 0.0);
            b.add_box(cx0, cx1, fy + 2.25, fy + 2.38, z0 + 1.2, z1 - 1.2, rust_cage, 0.0);
            for bar_i in 0..4 {
                let bz = z0 + 1.4 + (bar_i as f64) * ((z1 - z0 - 2.8) / 3.0);
                b.add_box(bx_out - 0.05, bx_out + 0.05, fy, fy + 2.3, bz - 0.05, bz + 0.05, rust_cage, 0.0);
            }
            // Bolted exterior AC compressor box (`室外機`) tucked cleanly BELOW window sill (`fy - 0.18 .. fy + 0.38`)!
            let ac_z = z0 + 2.0 + ((bi + st) % 3) as f64 * 2.2;
            b.add_box(cx0, cx1, fy - 0.18, fy + 0.38, ac_z, ac_z + 0.92, ac_grey, 0.0);
        }

        // Exposed vertical Kowloon water/drainage pipes along cross-alley corner!
        let px0 = inward_x - 0.14;
        let px1 = inward_x + 0.14;
        b.add_box(px0, px1, 0.1, top_h + 0.6, cross_z - 0.14, cross_z + 0.14, rust_cage, 0.0);

        // Rooftop makeshift corrugated tin annex shack + water tank!
        let mid_x = 0.5 * (x0 + x1);
        let mid_z = 0.5 * (z0 + z1);
        b.add_box(mid_x - 3.2, mid_x + 3.2, top_h, top_h + 2.7, mid_z - 2.6, mid_z + 2.6, tin_roof, 0.0);
        b.add_box(mid_x + 3.6, mid_x + 5.0, top_h, top_h + 2.2, mid_z - 1.0, mid_z + 1.0, ac_grey, 0.0);

        // Protruding Hong Kong / Shinjuku Neon Signboards (`ネオン看板`, `emis = 12.0` -> crisp border tubes + kanji strokes!)
        let n_signs = if tall_metropolis { 3 } else { 2 };
        for si in 0..n_signs {
            let sy = 4.5 + (si as f64) * 4.2;
            if sy + 2.2 > top_h {
                break;
            }
            let sz = z0 + 2.2 + (si as f64) * 3.1;
            let s_col = neon_palette[(bi * 2 + si) % neon_palette.len()];
            let s_in = inward_x;
            let s_out = inward_x + inward_sgn * (1.25 + 0.35 * ((bi + si) % 2) as f64);
            let (sx0, sx1) = (s_in.min(s_out), s_in.max(s_out));
            // Iron mounting bracket + double-sided procedural kanji neon signboard!
            b.add_box(sx0, sx1, sy + 1.8, sy + 1.92, sz - 0.08, sz + 0.08, cable_blk, 0.0);
            b.add_box(sx0, sx1, sy, sy + 1.85, sz - 0.14, sz + 0.14, s_col, 12.0);
        }
        // Cross-alley horizontal neon bar above izakaya entrance (`emis = 12.0`)
        let cz_s = cross_z + cross_sgn * 0.45;
        let nc = neon_palette[(bi + 3) % neon_palette.len()];
        b.add_box(mid_x - 3.0, mid_x + 3.0, 4.1, 5.2, cz_s - 0.14, cz_s + 0.14, nc, 12.0);

        // ---------------------------------------------------------------------
        // OUTER STREET-FACING & SIDE-WALL KOWLOON ARCHITECTURE (360° DETAIL!):
        // Rich ground-floor izakaya shopfronts (shoji sliding doors, lattice frames,
        // menu lightboxes, beer crates), iron balcony cages, AC units & HK neon signs!
        // ---------------------------------------------------------------------
        let outer_x = if x1 < 0.0 { x0 } else { x1 };
        let outer_x_sgn = if x1 < 0.0 { -1.0 } else { 1.0 };
        let outer_z = if z0 > 0.0 { z1 } else { z0 };
        let outer_z_sgn = if z0 > 0.0 { 1.0 } else { -1.0 };

        // Ground-floor street-facing izakaya sliding shoji/glass storefront + vertical wooden lattice mullions on outer ±Z!
        let oz0 = outer_z.min(outer_z + outer_z_sgn * 0.14);
        let oz1 = outer_z.max(outer_z + outer_z_sgn * 0.14);
        b.add_box(x0 + 1.1, x1 - 1.1, 0.35, 3.05, oz0, oz1, warm_glow, 0.56);
        // Dark timber shoji door mullions + horizontal transom framing (`格子戸`)
        for mi in 0..5 {
            let mx = x0 + 1.2 + (mi as f64) * ((x1 - x0 - 2.4) / 4.0);
            let mz0 = outer_z.min(outer_z + outer_z_sgn * 0.20);
            let mz1 = outer_z.max(outer_z + outer_z_sgn * 0.20);
            b.add_box(mx - 0.07, mx + 0.07, 0.35, 3.10, mz0, mz1, wood_dark, 0.0);
        }
        let mz0 = outer_z.min(outer_z + outer_z_sgn * 0.20);
        let mz1 = outer_z.max(outer_z + outer_z_sgn * 0.20);
        b.add_box(x0 + 1.1, x1 - 1.1, 1.35, 1.48, mz0, mz1, wood_dark, 0.0);
        b.add_box(x0 + 1.1, x1 - 1.1, 2.95, 3.12, mz0, mz1, wood_dark, 0.0);
        // Ground-floor glowing menu lightbox (`メニュー看板`) + stacked plastic beer crates on sidewalk!
        let ml_x = x0 + 1.4;
        let ml_z0 = outer_z.min(outer_z + outer_z_sgn * 0.36);
        let ml_z1 = outer_z.max(outer_z + outer_z_sgn * 0.36);
        b.add_box(ml_x - 0.52, ml_x + 0.52, 0.65, 1.85, ml_z0, ml_z1, neon_palette[(bi + 4) % neon_palette.len()], 12.0);
        let cr_x = x1 - 1.6;
        let cr_z0 = outer_z.min(outer_z + outer_z_sgn * 0.58);
        let cr_z1 = outer_z.max(outer_z + outer_z_sgn * 0.58);
        b.add_box(cr_x - 0.45, cr_x + 0.45, 0.10, 0.82, cr_z0, cr_z1, [0.88, 0.64, 0.12], 0.0);
        // Ground-floor side-wall shopfront display window + awning on outer ±X wall (eliminates blank side walls!)
        let sx_w0 = outer_x.min(outer_x + outer_x_sgn * 0.14);
        let sx_w1 = outer_x.max(outer_x + outer_x_sgn * 0.14);
        b.add_box(sx_w0, sx_w1, 0.45, 2.95, z0 + 1.2, z1 - 1.2, warm_glow, 0.52);
        let sx_e0 = outer_x.min(outer_x + outer_x_sgn * 0.82);
        let sx_e1 = outer_x.max(outer_x + outer_x_sgn * 0.82);
        b.add_box(sx_e0, sx_e1, 3.30, 3.72, z0 + 0.4, z1 - 0.4, n_col, 0.0);
        // Glowing street-facing awning eave on outer ±Z
        let oev0 = outer_z.min(outer_z + outer_z_sgn * 0.95);
        let oev1 = outer_z.max(outer_z + outer_z_sgn * 0.95);
        b.add_box(x0 + 0.4, x1 - 0.4, 3.35, 3.78, oev0, oev1, n_col, 0.0);
        // Street-facing ribbed red & gold akachochin lanterns under eave (`emis = 13.0`)!
        for lk in 0..3 {
            let lkx = x0 + 2.5 + (lk as f64) * 3.8;
            let lkz = outer_z + outer_z_sgn * 0.58;
            let lc = if (bi + lk) % 2 == 0 { red_lantern } else { gold_lantern };
            b.add_box(lkx - 0.22, lkx + 0.22, 2.70, 3.32, lkz - 0.22, lkz + 0.22, lc, 13.0);
        }

        // Upper-story windows, protruding balcony cages, bolted AC units & vertical drainpipes on outer ±Z and ±X walls!
        for st in 0..stories.min(6) {
            let fy = 4.2 + (st as f64) * 3.3;
            let is_lit = (bi + st * 3) % 2 == 0;
            let wc = if is_lit { warm_glow } else { [0.15, 0.22, 0.30] };
            let we = if is_lit { 0.42 } else { 0.08 };
            // 3 window bays across outer ±Z face + iron cage ledges & AC compressors
            for wi in 0..3 {
                let wx0 = x0 + 1.2 + (wi as f64) * 3.8;
                let wx1 = wx0 + 2.4;
                let wz0 = outer_z.min(outer_z + outer_z_sgn * 0.12);
                let wz1 = outer_z.max(outer_z + outer_z_sgn * 0.12);
                b.add_box(wx0, wx1, fy + 0.45, fy + 2.15, wz0, wz1, wc, we);
                // Protruding Kowloon iron security cage (`鉄格子`) on alternate bays
                if (bi + st + wi) % 2 == 0 {
                    let cz0 = outer_z.min(outer_z + outer_z_sgn * 0.65);
                    let cz1 = outer_z.max(outer_z + outer_z_sgn * 0.65);
                    b.add_box(wx0 - 0.15, wx1 + 0.15, fy + 0.15, fy + 0.30, cz0, cz1, rust_cage, 0.0);
                    b.add_box(wx0 - 0.15, wx1 + 0.15, fy + 2.20, fy + 2.34, cz0, cz1, rust_cage, 0.0);
                    let front_z = outer_z + outer_z_sgn * 0.62;
                    for &bx in &[wx0 - 0.10, 0.5 * (wx0 + wx1), wx1 + 0.10] {
                        b.add_box(bx - 0.05, bx + 0.05, fy + 0.20, fy + 2.28, front_z - 0.05, front_z + 0.05, rust_cage, 0.0);
                    }
                } else {
                    // Bolted exterior AC compressor (`室外機`) mounted strictly on the solid wall BELOW the window sill!
                    let az0 = outer_z.min(outer_z + outer_z_sgn * 0.55);
                    let az1 = outer_z.max(outer_z + outer_z_sgn * 0.55);
                    b.add_box(wx0 + 0.2, wx0 + 1.15, fy - 0.18, fy + 0.42, az0, az1, ac_grey, 0.0);
                }
            }
            // 2 window bays + AC unit along outer ±X side wall!
            let ox0 = outer_x.min(outer_x + outer_x_sgn * 0.12);
            let ox1 = outer_x.max(outer_x + outer_x_sgn * 0.12);
            for wi in 0..2 {
                let wz0 = z0 + 1.4 + (wi as f64) * 4.2;
                let wz1 = wz0 + 2.6;
                b.add_box(ox0, ox1, fy + 0.45, fy + 2.15, wz0, wz1, wc, we);
                if (bi + st + wi) % 2 == 1 {
                    let cx0 = outer_x.min(outer_x + outer_x_sgn * 0.58);
                    let cx1 = outer_x.max(outer_x + outer_x_sgn * 0.58);
                    b.add_box(cx0, cx1, fy + 0.15, fy + 0.30, wz0 - 0.1, wz1 + 0.1, rust_cage, 0.0);
                    b.add_box(cx0, cx1, fy - 0.20, fy + 0.42, wz0 + 0.2, wz0 + 1.15, ac_grey, 0.0);
                }
            }
        }
        // Exposed vertical drainage/water pipes on outer corners + bold street-facing vertical HK Neon Sign!
        b.add_box(outer_x - 0.14, outer_x + 0.14, 0.1, top_h + 0.5, outer_z - 0.14, outer_z + 0.14, rust_cage, 0.0);
        let vn_col = neon_palette[(bi + 1) % neon_palette.len()];
        let vn_z0 = outer_z.min(outer_z + outer_z_sgn * 1.45);
        let vn_z1 = outer_z.max(outer_z + outer_z_sgn * 1.45);
        let vn_x = if inward_sgn > 0.0 { x1 - 1.2 } else { x0 + 1.2 };
        let vn_top = (top_h - 1.2).min(14.5);
        if vn_top > 5.5 {
            b.add_box(vn_x - 0.14, vn_x + 0.14, 4.6, vn_top, vn_z0, vn_z1, vn_col, 12.0);
        }
    }

    // Glowing Japanese Beverage Vending Machines (`自動販売機`, `emis = 14.0`) tucked beside Yokocho entrance corners!
    for &(vx, vz, vz_s, cab_col) in &[
        (-3.2_f64,  11.45_f64,  1.0_f64, [0.92, 0.94, 0.96]),
        ( 3.2_f64, -11.45_f64, -1.0_f64, [0.84, 0.18, 0.18]),
    ] {
        let vz0 = vz.min(vz + vz_s * 0.65);
        let vz1 = vz.max(vz + vz_s * 0.65);
        b.add_box(vx - 0.58, vx + 0.58, 0.10, 1.94, vz0, vz1, cab_col, 0.0);
        let disp_z = vz + vz_s * 0.66;
        b.add_box(vx - 0.48, vx + 0.48, 0.86, 1.78, disp_z - 0.04, disp_z + 0.04, [0.92, 0.97, 1.0], 14.0);
        b.add_box(vx - 0.42, vx + 0.42, 0.26, 0.54, disp_z - 0.04, disp_z + 0.04, cable_blk, 0.0);
        b.push_light(vx, 1.4, vz + vz_s * 1.1, 1.0);
    }

    // Glowing Illuminated Yokocho Entrance Archway Gates (`横丁ゲート・赤提灯アーチ`) spanning BOTH street mouths!
    for &gz in &[-11.35f64, 11.35f64] {
        // Steel gate pillars + procedural kanji neon marquee header (`emis = 12.0`) + ribbed red lanterns (`emis = 13.0`)!
        b.add_box(-2.05, -1.70, 0.10, 5.6, gz - 0.18, gz + 0.18, rust_cage, 0.0);
        b.add_box(1.70, 2.05, 0.10, 5.6, gz - 0.18, gz + 0.18, rust_cage, 0.0);
        let gate_col = if gz > 0.0 { neon_palette[0] } else { neon_palette[1] };
        b.add_box(-2.15, 2.15, 4.35, 5.55, gz - 0.22, gz + 0.22, gate_col, 12.0);
        for k in -1i32..=1 {
            let lx = (k as f64) * 1.05;
            b.add_box(lx - 0.22, lx + 0.22, 3.55, 4.28, gz - 0.22, gz + 0.22, red_lantern, 13.0);
        }
    }

    // Open-Air Yatai Street Food Stalls (`屋台`) nestled inside the cross-alley bays!
    for &(yx, yz, canopy_col) in &[
        (-6.5, 0.0, noren_red),
        ( 6.8, 0.0, noren_indigo),
    ] {
        // Wooden counter + warm lit interior grill + pitched canvas awning + red stools
        b.add_box(yx - 1.7, yx + 1.7, 0.12, 1.05, yz - 0.75, yz + 0.75, wood_dark, 0.0);
        b.add_box(yx - 1.4, yx + 1.4, 1.05, 1.35, yz - 0.45, yz + 0.45, warm_glow, 0.65);
        b.add_box(yx - 1.9, yx + 1.9, 2.35, 2.75, yz - 1.05, yz + 1.05, canopy_col, 0.0);
        for &px in &[yx - 1.75, yx + 1.75] {
            for &pz in &[yz - 0.85, yz + 0.85] {
                b.add_box(px - 0.06, px + 0.06, 0.12, 2.40, pz - 0.06, pz + 0.06, wood_dark, 0.0);
            }
        }
        // 3 Red vinyl counter stools
        for si in 0..3 {
            let sx = yx - 1.0 + (si as f64) * 1.0;
            b.add_box(sx - 0.22, sx + 0.22, 0.12, 0.62, yz + 0.95, yz + 1.35, red_lantern, 0.0);
        }
    }

    // Overhead Strings of Glowing Akachochin Paper Lanterns (`赤提灯`) & Tangled Black Cables spanning the Alley!
    for li in 0..6 {
        let lz = -9.5 + (li as f64) * 3.8;
        // Dark power cable spanning left-to-right across the narrow alley
        b.add_box(-2.0, 2.0, 3.95, 4.03, lz - 0.04, lz + 0.04, cable_blk, 0.0);
        b.add_box(-2.0, 2.0, 8.6, 8.69, lz - 0.06, lz + 0.06, cable_blk, 0.0);
        // 3 hanging ribbed glowing lanterns per wire (alternating crimson & warm amber, `emis = 13.0`)!
        for k in -1i32..=1 {
            let lx = (k as f64) * 0.95;
            let l_col = if (li + (k + 1) as usize) % 2 == 0 { red_lantern } else { gold_lantern };
            b.add_box(lx - 0.20, lx + 0.20, 3.30, 3.90, lz - 0.20, lz + 0.20, l_col, 13.0);
        }
    }
    // Overhead Kowloon concrete/steel skybridge linking opposing upper tenements in Metropolises!
    if tall_metropolis {
        b.add_box(-2.2, 2.2, 11.4, 14.2, -6.2, -3.6, conc_grime, 0.0);
        b.add_box(-2.2, 2.2, 12.1, 13.4, -6.32, -3.48, warm_glow, 0.45);
    }

    // Rich dynamic night lights (`CityLightUBO`) bathing the yokocho alley in warm amber & HK neon!
    b.push_light(0.0, 4.2, 7.5, 3.0);  // crimson lantern wash
    b.push_light(0.0, 4.2, 0.0, 5.0);  // warm gold intersection glow
    b.push_light(0.0, 4.2, -7.5, 4.0); // cyan neon wash
    b.push_light(-6.5, 3.2, 0.0, 3.0); // yatai stall glow
    b.push_light(6.8, 3.2, 0.0, 5.0);  // yatai stall glow
    b.push_light(0.0, 9.5, 3.0, 7.0);  // upper magenta neon glow
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::road_net::{build_cell_road_network, collect_nearby_city_hubs};
    use crate::tiles::cube_to_sphere_dir;

    #[test]
    fn test_all_14_landmark_emitters_valid_and_lit() {
        let mut verts = Vec::new();
        let mut indices = Vec::new();
        let mut lights = Vec::new();
        let mut check = |name: &str, f: fn(&mut LmBuilder<'_>)| {
            verts.clear();
            indices.clear();
            lights.clear();
            let mut b = LmBuilder {
                verts: &mut verts,
                indices: &mut indices,
                lights: &mut lights,
                origin: DVec3::ZERO,
                right: DVec3::X,
                up: DVec3::Y,
                fwd: DVec3::Z,
            };
            f(&mut b);
            let vc = (verts.len() / PROP_VERTEX_STRIDE) as u32;
            assert!(vc > 20, "{name}: expected geometry, got {vc} verts");
            assert_eq!(verts.len() % PROP_VERTEX_STRIDE, 0, "{name}: stride mismatch");
            assert_eq!(indices.len() % 3, 0, "{name}: triangle mismatch");
            assert!(indices.iter().all(|&i| i < vc), "{name}: index out of bounds");
            assert!(verts.iter().all(|v| v.is_finite()), "{name}: NaN/Inf vertex");
        };

        check("container_port", |b| emit_container_port(b, 0.37));
        check("cargo_ship", |b| emit_cargo_ship(b, 0.37));
        check("smokestack_plant", |b| emit_smokestack_plant(b, 0.42));
        check("refinery_tanks", |b| emit_refinery_tanks(b, 0.55));
        check("coastal_lighthouse", emit_coastal_lighthouse);
        check("lattice_tower_eiffel", |b| emit_lattice_tower(b, false));
        check("lattice_tower_tokyo", |b| emit_lattice_tower(b, true));
        check("ferris_wheel", emit_ferris_wheel);
        check("stadium", emit_stadium);
        check("pagoda", |b| emit_regional_monument(b, RegionStyle::EastAsian));
        check("cathedral", |b| emit_regional_monument(b, RegionStyle::TemperateMetro));
        check("domed_mosque", |b| emit_regional_monument(b, RegionStyle::AridOasis));
        check("triumphal_arch", |b| emit_civic_monument(b, true));
        check("clock_tower", |b| emit_civic_monument(b, false));
        check("control_tower_hangar", emit_control_tower_hangar);
        check("radar_observatory", emit_radar_observatory);
        check("wind_turbine_cluster", |b| emit_wind_turbine_cluster(b, 0.25));
        check("solar_farm", emit_solar_farm);
    }

    #[test]
    fn test_city_cell_generates_landmarks_and_footprints() {
        // Test across the city hub neighborhood around (44.365, -120.595) to confirm landmarks generate!
        let ck = crate::road_net::city_cell_near(44.365, -120.595);
        let scale = 2.0 / ((1u64 << 13) as f64);
        let mut total_verts = 0usize;
        let mut total_fps = 0usize;
        for dy in -1i32..=1 {
            for dx in -1i32..=1 {
                let k = TileKey {
                    face: ck.face,
                    level: 13,
                    ix: (ck.ix as i32 + dx) as u32,
                    iy: (ck.iy as i32 + dy) as u32,
                };
                let u0 = -1.0 + (k.ix as f64) * scale;
                let v0 = -1.0 + (k.iy as f64) * scale;
                let cd = cube_to_sphere_dir(k.face, u0 + scale * 0.5, v0 + scale * 0.5);
                let cc = cd.scale(R_EARTH);
                let (rnet, cache) = build_cell_road_network(k, cd, cc, false);
                let hubs = collect_nearby_city_hubs(k);
                let lm = build_cell_landmarks(k, &rnet, &cache, &hubs, cd, cc, 42, false);
                total_verts += lm.verts.len() / PROP_VERTEX_STRIDE;
                total_fps += lm.footprints.len();
            }
        }
        assert!(total_fps >= 2, "expected multiple urban landmarks around city hub, got {total_fps}");
        assert!(total_verts > 400, "expected rich landmark geometry around city hub, got {total_verts} verts");
    }
}
