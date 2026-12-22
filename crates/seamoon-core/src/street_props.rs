//! Procedural Urban Streetscape Props Generator (1-Draw-Call Batched 3D City Details).
//!
//! Generates authentic street-level urban details anchored cleanly along roads & intersections:
//! 1. **Cantilevered 3D Traffic Lights (`信号機`)**: steel mast + overhang boom + dark visor box +
//!    live GPU-animated Red/Yellow/Green lenses (orthogonal N-S / E-W phases!) + pedestrian signal.
//! 2. **Urban Streetlamps (`街灯`)**: dark tapered poles + angled luminaire arms + glowing warm LEDs.
//! 3. **Colorful Commercial Signs & Vertical Neon Blade Signs (`看板・袖看板`)**: vibrant glowing
//!    storefront signs & café stands clustered along Commercial CBD & Shopping districts.
//! 4. **Blue & Green Road Directional Guide Signs (`青看板・高速標識`)**: twin-post arterial/highway signs.
//! 5. **Pedestrian Guardrails (`ガードレール`)**, **Stop Signs (`止まれ`)**, **Wooden Benches (`ベンチ`)**,
//!    and **Red Fire Hydrants (`消火栓`)**.

use crate::math::DVec3;
use crate::noise::hash3a;
use crate::road_net::{
    query_nearest_city_hub, tangent_to_dir, CellRoadNetwork, CellTerrainCache, CityHubInfo,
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
fn emit_traffic_light(b: &mut PropBuilder<'_>, phase_group: u8) {
    let steel = [0.62, 0.66, 0.70];
    let dark = [0.14, 0.16, 0.19];
    let ped_box = [0.22, 0.24, 0.27];

    // Base plinth + main galvanized steel mast (grounded -0.55m into sidewalk!)
    b.add_box(-0.19, 0.19, -0.55, 0.42, -0.19, 0.19, [0.42, 0.45, 0.48], 0.0);
    b.add_box(-0.11, 0.11, 0.35, 5.85, -0.11, 0.11, steel, 0.0);

    // Horizontal cantilever boom extending leftward over the approaching driving lane (`x: 0 -> -3.65m`)
    b.add_box(-3.65, 0.12, 5.25, 5.42, -0.09, 0.09, steel, 0.0);
    // Diagonal brace strut
    b.add_box(-1.55, -0.08, 4.92, 5.04, -0.06, 0.06, steel, 0.0);

    // Main horizontal 3-light signal housing box (`x: -3.25..-1.75m`, `y: 4.82..5.34m`)
    b.add_box(-3.28, -1.72, 4.80, 5.34, -0.22, 0.18, dark, 0.0);
    // Top sun-visor overhang hood (`+fwd` side)
    b.add_box(-3.30, -1.70, 5.28, 5.36, 0.16, 0.36, dark, 0.0);

    // 3 GPU-animated Traffic Light Lenses facing approaching traffic (`+fwd` at `z = 0.17..0.24`)!
    let (e_red, e_yel, e_grn) = if phase_group == 0 {
        (2.0f32, 3.0f32, 4.0f32)
    } else {
        (5.0f32, 6.0f32, 7.0f32)
    };
    // Green (left/inner), Yellow (center), Red (right/outer — Japanese horizontal signal layout!)
    b.add_box(-3.16, -2.80, 4.89, 5.25, 0.16, 0.24, [0.10, 0.98, 0.52], e_grn);
    b.add_box(-2.68, -2.32, 4.89, 5.25, 0.16, 0.24, [1.00, 0.80, 0.08], e_yel);
    b.add_box(-2.20, -1.84, 4.89, 5.25, 0.16, 0.24, [1.00, 0.14, 0.10], e_red);

    // Secondary pedestrian crossing signal mounted lower on the mast (`y: 2.45..3.25m`, facing `-right` across crosswalk!)
    b.add_box(-0.34, -0.06, 2.45, 3.25, -0.20, 0.20, ped_box, 0.0);
    // Pedestrian Red (top) & Green (bottom) lenses
    b.add_box(-0.38, -0.32, 2.90, 3.16, -0.12, 0.12, [1.00, 0.16, 0.12], e_red);
    b.add_box(-0.38, -0.32, 2.54, 2.80, -0.12, 0.12, [0.12, 0.96, 0.56], e_grn);
}

/// 2. Sleek Urban / Arterial / Highway Streetlamp (`街灯`) overhanging `-right` toward the roadway.
fn emit_streetlamp(b: &mut PropBuilder<'_>, height: f64, warm_tint: f32) {
    let pole = [0.22, 0.25, 0.29];
    let head = [0.30, 0.34, 0.38];
    let bulb = [1.0, 0.88 + 0.08 * warm_tint, 0.64 + 0.16 * warm_tint];

    // Base + vertical pole
    b.add_box(-0.15, 0.15, -0.55, 0.45, -0.15, 0.15, [0.30, 0.33, 0.36], 0.0);
    b.add_box(-0.08, 0.08, 0.38, height, -0.08, 0.08, pole, 0.0);
    // Outward luminaire arm (`-right` over the curb)
    let arm_len = if height > 7.2 { 2.15 } else { 1.55 };
    b.add_box(-arm_len, 0.06, height - 0.14, height + 0.02, -0.06, 0.06, pole, 0.0);
    // Metallic luminaire hood + glowing downward LED panel (`emis = 1.0`)
    b.add_box(-arm_len - 0.22, -arm_len + 0.52, height - 0.22, height - 0.04, -0.20, 0.20, head, 0.0);
    b.add_box(-arm_len - 0.16, -arm_len + 0.46, height - 0.30, height - 0.20, -0.15, 0.15, bulb, 1.0);
}

/// 3. Colorful Commercial Illuminated Signboard (`看板・袖看板`) — vertical neon blade sign OR sidewalk café stand!
fn emit_commercial_sign(b: &mut PropBuilder<'_>, variant: usize, color_idx: usize) {
    let frame = [0.18, 0.20, 0.24];
    let palettes: [[f32; 3]; 6] = [
        [0.98, 0.28, 0.24], // vibrant coral-red restaurant/izakaya sign
        [0.14, 0.68, 0.98], // crisp electric cyan-blue pharmacy/tech sign
        [1.00, 0.78, 0.18], // warm golden-amber bakery/ramen sign
        [0.18, 0.88, 0.56], // fresh emerald convenience store sign
        [0.96, 0.34, 0.72], // neon magenta arcade/boutique sign
        [0.98, 0.94, 0.84], // warm illuminated cream café sign
    ];
    let accent = palettes[color_idx % palettes.len()];
    let stripe = palettes[(color_idx + 2) % palettes.len()];

    if variant == 0 {
        // Tall Vertical Neon Blade Sign (`袖看板`) on dark sidewalk post
        b.add_box(-0.10, 0.10, -0.55, 5.20, -0.10, 0.10, frame, 0.0);
        // Horizontal mounting brackets
        b.add_box(-0.88, 0.08, 2.55, 2.66, -0.06, 0.06, frame, 0.0);
        b.add_box(-0.88, 0.08, 4.95, 5.06, -0.06, 0.06, frame, 0.0);
        // Dark metallic frame housing
        b.add_box(-0.96, -0.14, 2.40, 5.18, -0.11, 0.11, frame, 0.0);
        // Double-sided procedural kanji/tube neon signboard faces (`+fwd` & `-fwd`, `emis = 12.0`!)
        b.add_box(-0.90, -0.20, 2.48, 5.10, -0.14, 0.14, accent, 12.0);
        // Contrasting logo accent band in upper third
        b.add_box(-0.86, -0.24, 4.22, 4.66, -0.16, 0.16, stripe, 12.0);
        b.add_box(-0.84, -0.26, 2.75, 3.05, -0.16, 0.16, [0.98, 0.98, 0.96], 12.0);
    } else {
        // Street-Side Illuminated Storefront Totem / Café Stand Sign (`スタンド看板`)
        b.add_box(-0.46, 0.46, -0.40, 0.14, -0.24, 0.24, frame, 0.0);
        b.add_box(-0.44, -0.34, 0.10, 1.75, -0.12, 0.12, frame, 0.0);
        b.add_box(0.34, 0.44, 0.10, 1.75, -0.12, 0.12, frame, 0.0);
        b.add_box(-0.42, 0.42, 0.35, 1.72, -0.09, 0.09, frame, 0.0);
        // Illuminated poster face (`emis = 12.0`)
        b.add_box(-0.36, 0.36, 0.44, 1.62, -0.12, 0.12, accent, 12.0);
        b.add_box(-0.30, 0.30, 1.24, 1.50, -0.14, 0.14, [0.99, 0.97, 0.92], 12.0);
    }
}

/// 3b. Glowing Japanese Sidewalk Vending Machine (`自動販売機`) facing `-right` toward the street!
/// Crisp white/red/blue cabinet + recessed pickup bin + bright cool-white beverage showcase (`emis = 14.0`).
fn emit_vending_machine(b: &mut PropBuilder<'_>, variant: usize) {
    let cab = match variant % 3 {
        0 => [0.92, 0.94, 0.96], // classic crisp white drink machine
        1 => [0.84, 0.16, 0.18], // crimson cola vending machine
        _ => [0.16, 0.44, 0.84], // cobalt-blue coffee/tea vending machine
    };
    let dark = [0.14, 0.16, 0.19];
    // Grounded base plinth + cabinet body (`0.68m` deep × `1.16m` wide × `1.92m` tall)
    b.add_box(-0.34, 0.34, -0.45, 0.12, -0.58, 0.58, dark, 0.0);
    b.add_box(-0.34, 0.34, 0.10, 1.92, -0.58, 0.58, cab, 0.0);
    // Illuminated cool-white beverage showcase facing `-right` toward the sidewalk & road (`emis = 14.0`)!
    b.add_box(-0.38, -0.32, 0.88, 1.76, -0.48, 0.48, [0.92, 0.97, 1.00], 14.0);
    // Dark recessed drink dispenser chute + glowing selection/coin strip
    b.add_box(-0.37, -0.31, 0.26, 0.54, -0.42, 0.42, dark, 0.0);
    b.add_box(-0.37, -0.31, 0.64, 0.78, -0.44, 0.16, [0.22, 0.76, 1.00], 1.0);
}

/// 4. Blue Arterial (`青看板`) or Green Expressway (`緑看板`) Road Directional Guide Sign!
fn emit_directional_sign(b: &mut PropBuilder<'_>, is_highway: bool) {
    let steel = [0.64, 0.68, 0.72];
    let board_col = if is_highway {
        [0.06, 0.46, 0.24] // expressway green
    } else {
        [0.08, 0.32, 0.76] // Japanese national arterial blue (`青看板`)
    };
    let white = [0.94, 0.96, 0.98];

    // Twin galvanized steel posts
    b.add_box(-0.12, 0.12, -0.55, 4.85, -0.12, 0.12, steel, 0.0);
    // Horizontal gantry arm overhanging `-right` slightly toward road
    b.add_box(-2.95, 0.15, 4.10, 4.24, -0.08, 0.08, steel, 0.0);
    b.add_box(-2.95, 0.15, 3.25, 3.39, -0.08, 0.08, steel, 0.0);
    // Crisp white border backing + colored sign face facing approaching traffic (`+fwd`)
    b.add_box(-3.00, -0.28, 3.12, 4.44, -0.04, 0.10, white, 0.0);
    b.add_box(-2.92, -0.36, 3.20, 4.36, 0.08, 0.14, board_col, 0.0);
    // Crisp white route diagram & destination bars
    b.add_box(-2.55, -0.75, 3.92, 4.10, 0.13, 0.17, white, 0.0);
    b.add_box(-2.40, -1.10, 3.45, 3.60, 0.13, 0.17, white, 0.0);
    b.add_box(-1.72, -1.56, 3.28, 3.85, 0.13, 0.17, white, 0.0);
}

/// 5. Neighborhood Red Stop Sign (`止まれ`) on residential local intersections!
fn emit_stop_sign(b: &mut PropBuilder<'_>) {
    let steel = [0.66, 0.70, 0.74];
    let red = [0.88, 0.14, 0.14];
    let white = [0.96, 0.97, 0.98];
    b.add_box(-0.05, 0.05, -0.50, 2.75, -0.05, 0.05, steel, 0.0);
    // White-bordered red sign plate facing approaching traffic (`+fwd`)
    b.add_box(-0.42, 0.42, 2.08, 2.86, 0.02, 0.08, white, 0.0);
    b.add_box(-0.36, 0.36, 2.14, 2.80, 0.07, 0.11, red, 0.0);
    // Crisp horizontal white bar emblem
    b.add_box(-0.26, 0.26, 2.40, 2.54, 0.10, 0.13, white, 0.0);
}

/// 6. White/Silver Pedestrian Corner Guardrail (`ガードレール`) aligned along `+fwd` (`z: 0..len`).
fn emit_guardrail(b: &mut PropBuilder<'_>, len: f64) {
    let post_col = [0.76, 0.79, 0.82];
    let rail_col = [0.90, 0.92, 0.94];
    let n_posts = ((len / 1.8).round() as usize).clamp(2, 5);
    for i in 0..=n_posts {
        let z = (i as f64) * (len / (n_posts as f64));
        b.add_box(-0.045, 0.045, -0.40, 0.92, z - 0.045, z + 0.045, post_col, 0.0);
    }
    // Top & middle horizontal rails
    b.add_box(-0.06, 0.06, 0.78, 0.90, -0.04, len + 0.04, rail_col, 0.0);
    b.add_box(-0.05, 0.05, 0.42, 0.52, -0.04, len + 0.04, rail_col, 0.0);
}

/// 7. Wooden Sidewalk Park Bench (`ベンチ`) facing `-right` toward the street.
fn emit_bench(b: &mut PropBuilder<'_>) {
    let iron = [0.18, 0.20, 0.23];
    let wood = [0.58, 0.36, 0.19];
    // Cast-iron legs
    b.add_box(-0.30, 0.28, -0.35, 0.46, -0.82, -0.70, iron, 0.0);
    b.add_box(-0.30, 0.28, -0.35, 0.46, 0.70, 0.82, iron, 0.0);
    b.add_box(0.20, 0.30, 0.42, 0.92, -0.82, -0.70, iron, 0.0);
    b.add_box(0.20, 0.30, 0.42, 0.92, 0.70, 0.82, iron, 0.0);
    // Warm cedar seat & backrest slats
    b.add_box(-0.32, 0.24, 0.44, 0.52, -0.92, 0.92, wood, 0.0);
    b.add_box(0.16, 0.26, 0.62, 0.90, -0.92, 0.92, wood, 0.0);
}

/// 8. Red Fire Hydrant / Urban Pillar Postbox (`消火栓・郵便ポスト`) on sidewalk edge.
fn emit_hydrant_or_postbox(b: &mut PropBuilder<'_>, is_postbox: bool) {
    let red = [0.84, 0.14, 0.14];
    let dark = [0.22, 0.24, 0.27];
    if is_postbox {
        b.add_box(-0.14, 0.14, -0.35, 0.68, -0.14, 0.14, dark, 0.0);
        b.add_box(-0.24, 0.24, 0.66, 1.38, -0.22, 0.22, red, 0.0);
        b.add_box(-0.26, 0.26, 1.36, 1.44, -0.24, 0.24, red, 0.0);
    } else {
        b.add_box(-0.16, 0.16, -0.35, 0.12, -0.16, 0.16, dark, 0.0);
        b.add_box(-0.13, 0.13, 0.10, 0.78, -0.13, 0.13, red, 0.0);
        b.add_box(-0.18, 0.18, 0.48, 0.64, -0.09, 0.09, [0.92, 0.86, 0.32], 0.0);
        b.add_box(-0.10, 0.10, 0.76, 0.90, -0.10, 0.10, red, 0.0);
    }
}

/// Classify local urban zone cheaply from `city_hubs` for tailoring street props
/// (Commercial gets dense neon signs & guardrails; Residential gets stop signs & benches; Industrial gets tall lamps).
fn classify_prop_zone(
    cell_dir: DVec3,
    east: DVec3,
    north: DVec3,
    city_hubs: &[CityHubInfo],
    x: f64,
    z: f64,
) -> UrbanZone {
    let pd = tangent_to_dir(cell_dir, east, north, x, z);
    if let Some((dist_m, sector_ang, ind_ang, hub_u)) = query_nearest_city_hub(city_hubs, pd) {
        let s = (0.68 + 0.58 * hub_u).clamp(0.76, 1.26);
        let mut ang_diff = (sector_ang - ind_ang).rem_euclid(std::f64::consts::TAU);
        if ang_diff > std::f64::consts::PI {
            ang_diff = std::f64::consts::TAU - ang_diff;
        }
        if dist_m < 340.0 * s {
            UrbanZone::CommercialCore
        } else if dist_m < 720.0 * s {
            UrbanZone::CommercialStrip
        } else if ang_diff < 0.68 && dist_m >= 1260.0 * s {
            UrbanZone::Industrial
        } else {
            UrbanZone::Residential
        }
    } else {
        UrbanZone::Residential
    }
}

/// Generate all batched 3D streetscape props AND 3D dynamic night light emitters for a canonical L13 cell!
/// Output vertices are relative to `cell_center` (`PROP_VERTEX_STRIDE = 10` floats/vert).
/// Output `lights` holds `[rel_x, rel_y, rel_z, kind_pack]` relative to `cell_center`:
/// - `0.0`: Warm sodium residential streetlamp
/// - `1.0`: Crisp warm-white arterial / roundabout / industrial streetlamp
/// - `2.0`: Overhead intersection traffic-signal ambient glow
/// - `3.0..8.0`: Colorful commercial neon blade / storefront sign wash!
#[allow(clippy::too_many_arguments)]
pub fn build_cell_street_props(
    road_net: &CellRoadNetwork,
    cache: &CellTerrainCache,
    city_hubs: &[CityHubInfo],
    cell_dir: DVec3,
    cell_center: DVec3,
    seed_base: i32,
    mobile: bool,
) -> (Vec<f32>, Vec<u32>, Vec<[f32; 4]>, Vec<CylinderCollider>) {
    let mut verts = Vec::with_capacity(if mobile { 12_000 } else { 36_000 });
    let mut indices = Vec::with_capacity(if mobile { 18_000 } else { 54_000 });
    let mut lights: Vec<[f32; 4]> = Vec::with_capacity(if mobile { 64 } else { 192 });
    let mut colliders: Vec<CylinderCollider> = Vec::with_capacity(if mobile { 64 } else { 192 });
    let east = road_net.east;
    let north = road_net.north;
    let max_verts: usize = if mobile { 2_200 } else { 6_500 };

    // -------------------------------------------------------------------------
    // 1. INTERSECTION PROPS: Traffic Lights (`信号機`), Stop Signs (`止まれ`),
    //    Blue/Green Guide Signs (`青看板`), Corner Guardrails (`ガードレール`)!
    // -------------------------------------------------------------------------
    for (ji, arm) in road_net.prop_junctions.iter().enumerate() {
        if verts.len() / PROP_VERTEX_STRIDE >= max_verts {
            break;
        }
        // Right vector when looking OUTWARD along `(dx, dz)` is `(dz, -dx)` (= approaching driver's LEFT sidewalk,
        // matching Japanese left-hand traffic!). Placing masts at `+right` makes `-right` (`-x`) overhang the roadway!
        let app_rx = arm.dz;
        let app_rz = -arm.dx;
        let curb_off = arm.half_w - 0.55;
        let px = arm.sx + app_rx * curb_off + arm.dx * 0.65;
        let pz = arm.sz + app_rz * curb_off + arm.dz * 0.65;

        let zone = classify_prop_zone(cell_dir, east, north, city_hubs, px, pz);
        let Some((origin, right, up, fwd, _)) = make_prop_frame(
            cell_dir, cell_center, east, north, cache, px, pz, arm.dx, arm.dz,
        ) else {
            continue;
        };
        let mut pb = PropBuilder {
            verts: &mut verts,
            indices: &mut indices,
            origin,
            right,
            up,
            fwd,
        };
        let ph0 = cache.sample(px, pz).h;
        colliders.push(CylinderCollider {
            x: px as f32,
            z: pz as f32,
            radius: 0.42,
            base_h: (ph0 - 1.5) as f32,
            top_h: (ph0 + 7.5) as f32,
        });

        if arm.is_roundabout {
            // Roundabouts get tall boulevard/highway streetlamps + blue/green directional guide signs!
            let lamp_h = if arm.kind == RoadKind::Highway { 8.4 } else { 7.0 };
            let arm_len = if lamp_h > 7.2 { 2.15 } else { 1.55 };
            let lp = pb.pt(-arm_len + 0.15, lamp_h - 0.35, 0.0);
            lights.push([lp.x as f32, lp.y as f32, lp.z as f32, 1.0]);
            emit_streetlamp(&mut pb, lamp_h, 0.3);
            if arm.kind != RoadKind::Local {
                let gx = arm.sx + app_rx * (arm.half_w - 0.50) + arm.dx * 11.5;
                let gz = arm.sz + app_rz * (arm.half_w - 0.50) + arm.dz * 11.5;
                if let Some((go, gr, gu, gf, _)) = make_prop_frame(
                    cell_dir, cell_center, east, north, cache, gx, gz, arm.dx, arm.dz,
                ) {
                    let mut gpb = PropBuilder {
                        verts: &mut verts,
                        indices: &mut indices,
                        origin: go,
                        right: gr,
                        up: gu,
                        fwd: gf,
                    };
                    emit_directional_sign(&mut gpb, arm.kind == RoadKind::Highway);
                }
            }
            continue;
        }

        // Major intersections (`Arterial`, 5/6-way hubs, or Commercial districts) get full live Traffic Lights!
        let use_traffic_light = arm.kind == RoadKind::Arterial
            || arm.arm_count >= 5
            || matches!(zone, UrbanZone::CommercialCore | UrbanZone::CommercialStrip);

        if use_traffic_light {
            let lp = pb.pt(-2.5, 4.72, 0.28);
            lights.push([lp.x as f32, lp.y as f32, lp.z as f32, 2.0]);
            emit_traffic_light(&mut pb, arm.phase_group);

            // Corner pedestrian guardrail behind the signal along the sidewalk (`+dx, +dz`)
            if !mobile {
                let gx = arm.sx + app_rx * (arm.half_w - 0.30) + arm.dx * 2.2;
                let gz = arm.sz + app_rz * (arm.half_w - 0.30) + arm.dz * 2.2;
                if let Some((go, gr, gu, gf, _)) = make_prop_frame(
                    cell_dir, cell_center, east, north, cache, gx, gz, arm.dx, arm.dz,
                ) {
                    let mut gpb = PropBuilder {
                        verts: &mut verts,
                        indices: &mut indices,
                        origin: go,
                        right: gr,
                        up: gu,
                        fwd: gf,
                    };
                    emit_guardrail(&mut gpb, 5.2);
                }
            }

            // Blue Arterial Directional Guide Sign (`青看板`) ~8.5m before major arterial intersections (strictly outside junctions!)
            if arm.kind == RoadKind::Arterial && (ji % 2 == 0) {
                let dx_s = arm.sx + app_rx * (arm.half_w - 0.45) + arm.dx * 8.5;
                let dz_s = arm.sz + app_rz * (arm.half_w - 0.45) + arm.dz * 8.5;
                let clear_junc = !road_net
                    .junction_pads
                    .iter()
                    .any(|jp| (dx_s - jp[0]).hypot(dz_s - jp[1]) < jp[2] + 2.5);
                if clear_junc {
                    if let Some((go, gr, gu, gf, _)) = make_prop_frame(
                        cell_dir, cell_center, east, north, cache, dx_s, dz_s, arm.dx, arm.dz,
                    ) {
                        let mut gpb = PropBuilder {
                            verts: &mut verts,
                            indices: &mut indices,
                            origin: go,
                            right: gr,
                            up: gu,
                            fwd: gf,
                        };
                        emit_directional_sign(&mut gpb, false);
                    }
                }
            }
        } else {
            // Quiet residential local intersection -> crisp red Stop Sign (`止まれ`)!
            emit_stop_sign(&mut pb);
        }
    }

    // -------------------------------------------------------------------------
    // 2. ROADSIDE PROPS ALONG LOT EDGES: Streetlamps (`街灯`), Colorful Commercial
    //    Shop Signs (`看板・袖看板`), Benches (`ベンチ`), Fire Hydrants (`消火栓`)!
    // -------------------------------------------------------------------------
    for (si, seg) in road_net.lot_edges.iter().enumerate() {
        if verts.len() / PROP_VERTEX_STRIDE >= max_verts {
            break;
        }
        if seg.is_bridge || seg.kind == RoadKind::Highway || seg.kind == RoadKind::Alley {
            continue;
        }
        let seg_len = seg.len();
        if seg_len < 18.0 {
            continue;
        }
        let dx = (seg.x1 - seg.x0) / seg_len;
        let dz = (seg.z1 - seg.z0) / seg_len;
        // `right = fwd x up = (dz, -dx)`
        let rx = dz;
        let rz = -dx;

        let lamp_step = if mobile {
            58.0
        } else if seg.kind == RoadKind::Arterial {
            34.0
        } else {
            44.0
        };
        let mut s = 12.0;
        let mut step_i = 0i32;
        while s < seg_len - 10.0 && verts.len() / PROP_VERTEX_STRIDE < max_verts {
            step_i += 1;
            let p_seed = seed_base.wrapping_add((si as i32) * 997 + step_i * 131);
            let side = if (si + step_i as usize) % 2 == 0 { 1.0f64 } else { -1.0f64 };
            // Facing along road on `side` so `-right` ALWAYS overhangs TOWARD the road centerline!
            let (fx, fz) = if side > 0.0 { (dx, dz) } else { (-dx, -dz) };
            let curb_off = seg.half_w - 0.50;
            let px = seg.x0 + dx * s + rx * side * curb_off;
            let pz = seg.z0 + dz * s + rz * side * curb_off;

            // Keep clear of junction pads so lamps/signs never stand inside crosswalks!
            let in_junc = road_net
                .junction_pads
                .iter()
                .any(|jp| (px - jp[0]).hypot(pz - jp[1]) < jp[2] + 3.0);
            if !in_junc {
                let gs = cache.sample(px, pz);
                if gs.urban >= 0.12 && gs.river < 0.07 {
                    let zone = classify_prop_zone(cell_dir, east, north, city_hubs, px, pz);
                    if let Some((origin, right, up, fwd, _)) = make_prop_frame(
                        cell_dir, cell_center, east, north, cache, px, pz, fx, fz,
                    ) {
                        let warm = hash3a(si as i32, step_i, 3, p_seed) as f32;
                        let lamp_h = match (seg.kind, zone) {
                            (RoadKind::Arterial, _) | (_, UrbanZone::Industrial) => 7.6,
                            _ => 6.0,
                        };
                        let arm_len = if lamp_h > 7.2 { 2.15 } else { 1.55 };
                        let kind_pack = if seg.kind == RoadKind::Arterial
                            || matches!(zone, UrbanZone::CommercialCore | UrbanZone::CommercialStrip | UrbanZone::Industrial)
                        {
                            1.0f32
                        } else {
                            0.0f32
                        };
                        let mut pb = PropBuilder {
                            verts: &mut verts,
                            indices: &mut indices,
                            origin,
                            right,
                            up,
                            fwd,
                        };
                        let lp = pb.pt(-arm_len + 0.15, lamp_h - 0.35, 0.0);
                        lights.push([lp.x as f32, lp.y as f32, lp.z as f32, kind_pack]);
                        emit_streetlamp(&mut pb, lamp_h, warm);
                        colliders.push(CylinderCollider {
                            x: px as f32,
                            z: pz as f32,
                            radius: 0.36,
                            base_h: (gs.h - 1.5) as f32,
                            top_h: (gs.h + lamp_h) as f32,
                        });
                    }

                    // Commercial districts: colorful vertical neon blade signs & café stand signs on the OPPOSITE sidewalk!
                    if matches!(zone, UrbanZone::CommercialCore | UrbanZone::CommercialStrip) {
                        let o_side = -side;
                        let (ofx, ofz) = if o_side > 0.0 { (dx, dz) } else { (-dx, -dz) };
                        let sx = seg.x0 + dx * (s + 4.5) + rx * o_side * (seg.half_w + 0.35);
                        let sz = seg.z0 + dz * (s + 4.5) + rz * o_side * (seg.half_w + 0.35);
                        let o_in_junc = road_net
                            .junction_pads
                            .iter()
                            .any(|jp| (sx - jp[0]).hypot(sz - jp[1]) < jp[2] + 3.5);
                        if !o_in_junc {
                            if let Some((so, sr, su, sf, _)) = make_prop_frame(
                                cell_dir, cell_center, east, north, cache, sx, sz, ofx, ofz,
                            ) {
                                let r_var = hash3a(si as i32, step_i, 11, p_seed);
                                let c_idx = (hash3a(si as i32, step_i, 19, p_seed) * 12.0) as usize;
                                let mut spb = PropBuilder {
                                    verts: &mut verts,
                                    indices: &mut indices,
                                    origin: so,
                                    right: sr,
                                    up: su,
                                    fwd: sf,
                                };
                                if r_var < 0.24 {
                                    // Glowing Japanese Vending Machine (`自動販売機`) casting cool-white sidewalk glow!
                                    let lp = spb.pt(-0.65, 1.35, 0.0);
                                    lights.push([lp.x as f32, lp.y as f32, lp.z as f32, 1.0]);
                                    emit_vending_machine(&mut spb, c_idx);
                                } else {
                                    let var_i = if r_var < 0.72 { 0 } else { 1 };
                                    let lp = if var_i == 0 {
                                        spb.pt(-0.55, 3.75, 0.0)
                                    } else {
                                        spb.pt(0.0, 1.15, 0.0)
                                    };
                                    lights.push([lp.x as f32, lp.y as f32, lp.z as f32, 3.0 + (c_idx % 6) as f32]);
                                    emit_commercial_sign(&mut spb, var_i, c_idx);
                                }
                                colliders.push(CylinderCollider {
                                    x: sx as f32,
                                    z: sz as f32,
                                    radius: 0.45,
                                    base_h: (gs.h - 1.5) as f32,
                                    top_h: (gs.h + 4.5) as f32,
                                });
                            }
                        }
                    } else if !mobile && zone == UrbanZone::Residential {
                        // Residential & park sidewalks: wooden bench or red fire hydrant / postbox!
                        let r_furn = hash3a(si as i32, step_i, 23, p_seed);
                        if r_furn < 0.55 {
                            let o_side = -side;
                            let (ofx, ofz) = if o_side > 0.0 { (dx, dz) } else { (-dx, -dz) };
                            let fx_p = seg.x0 + dx * (s + 5.0) + rx * o_side * (seg.half_w - 0.10);
                            let fz_p = seg.z0 + dz * (s + 5.0) + rz * o_side * (seg.half_w - 0.10);
                            let o_in_junc = road_net
                                .junction_pads
                                .iter()
                                .any(|jp| (fx_p - jp[0]).hypot(fz_p - jp[1]) < jp[2] + 3.5);
                            if !o_in_junc {
                                if let Some((fo, fr, fu, ff, _)) = make_prop_frame(
                                    cell_dir, cell_center, east, north, cache, fx_p, fz_p, ofx, ofz,
                                ) {
                                    let mut fpb = PropBuilder {
                                        verts: &mut verts,
                                        indices: &mut indices,
                                        origin: fo,
                                        right: fr,
                                        up: fu,
                                        fwd: ff,
                                    };
                                    if r_furn < 0.22 {
                                        emit_bench(&mut fpb);
                                    } else if r_furn < 0.36 {
                                        // Neighborhood glowing Japanese Vending Machine (`自動販売機`)!
                                        let lp = fpb.pt(-0.65, 1.35, 0.0);
                                        lights.push([lp.x as f32, lp.y as f32, lp.z as f32, 1.0]);
                                        emit_vending_machine(&mut fpb, (si + step_i as usize) % 3);
                                    } else {
                                        emit_hydrant_or_postbox(&mut fpb, r_furn < 0.46);
                                    }
                                    colliders.push(CylinderCollider {
                                        x: fx_p as f32,
                                        z: fz_p as f32,
                                        radius: 0.48,
                                        base_h: (gs.h - 1.5) as f32,
                                        top_h: (gs.h + 1.5) as f32,
                                    });
                                }
                            }
                        }
                    }
                }
            }
            s += lamp_step;
        }
    }

    (verts, indices, lights, colliders)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::road_net::{build_cell_road_network, collect_nearby_city_hubs};
    use crate::tiles::{cube_to_sphere_dir, sphere_dir_to_tile_key};

    #[test]
    fn test_street_props_generation_and_bounds() {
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
        let (verts, indices, lights, colliders) = build_cell_street_props(&rnet, &cache, &hubs, cd, cc, 42, false);
        let v_cnt = (verts.len() / PROP_VERTEX_STRIDE) as u32;
        assert!(v_cnt > 200, "expected rich street props in urban cell, got {v_cnt} verts");
        assert!(!lights.is_empty(), "expected 3D streetlamp/neon light emitters in urban cell");
        assert!(!colliders.is_empty(), "expected street prop colliders in urban cell");
        assert_eq!(verts.len() % PROP_VERTEX_STRIDE, 0);
        assert_eq!(indices.len() % 3, 0);
        assert!(indices.iter().all(|&i| i < v_cnt), "prop index out of bounds");
        assert!(verts.iter().all(|v| v.is_finite()), "prop vertex NaN/Inf");
    }
}
