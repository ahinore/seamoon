//! Living City Voxel Actors: Multiple Voxel Cars, City Buses, Cargo Trucks, Multi-Car Voxel Trains,
//! Walking Voxel Pedestrians, plus 3rd-Person Player Voxel Buggy & Voxel Airplane!
//!
//! All actors share one ultra-clean GPU-instanced pipeline (`ACTOR_VERTEX_STRIDE = 10`,
//! `ACTOR_INSTANCE_STRIDE = 16` floats = 4 × `vec4`), enabling hundreds of live vehicles,
//! articulated trains & walking people in just 8 tiny instanced draw calls at <0.25 ms CPU!

use crate::math::DVec3;
use crate::noise::hash3a;
use crate::rail_net::RailTrackPath;
use crate::road_net::{tangent_to_dir, RoadKind, RoadSegment};
use crate::terrain::R_EARTH;

/// Vertex stride: `pos3 + norm3 + col3 + flag1 = 10` floats (40 bytes).
/// `flag`:
/// - ` 0.0`: Standard PBR voxel (tires, windows, bumpers, wings)
/// - `-1.0`: Paintable body panel (multiplied by per-instance `iTint.rgb`!)
/// - `-2.0`: Pedestrian left limb (animated stride in vertex shader!)
/// - `-3.0`: Pedestrian right limb (opposite phase stride in vertex shader!)
/// - ` 1.0`: Bright HDR headlights / cabin windows / aircraft nav & cockpit lights
/// - ` 2.0`: Bright HDR red taillights / brake lights (boosted by `iFwdPhase.w`!)
/// - ` 3.0`: Warm jet afterburner / engine exhaust glow
pub const ACTOR_VERTEX_STRIDE: usize = 10;

/// Instance stride: 16 floats (`4 × vec4`, 64 bytes):
/// - `[0..4]`: `pos.xyz` (origin-relative) + `scale`
/// - `[4..8]`: `fwd.xyz` (unit forward vector) + `phase_or_brake`
/// - `[8..12]`: `up.xyz` (unit local up vector) + `unused`
/// - `[12..16]`: `tint.rgb` (paint color) + `unused`
pub const ACTOR_INSTANCE_STRIDE: usize = 16;

pub const NUM_ACTOR_KINDS: usize = 8;

#[repr(usize)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ActorKind {
    Sedan = 0,
    Bus = 1,
    Truck = 2,
    TrainCar = 3,
    FreightCar = 4,
    Pedestrian = 5,
    PlayerBuggy = 6,
    PlayerAirplane = 7,
}

struct VoxelActorBuilder {
    verts: Vec<f32>,
    indices: Vec<u16>,
}

impl VoxelActorBuilder {
    fn new() -> Self {
        Self {
            verts: Vec::with_capacity(2048),
            indices: Vec::with_capacity(1024),
        }
    }

    #[inline]
    fn push_quad(&mut self, p: [[f32; 3]; 4], n: [f32; 3], col: [f32; 3], flag: f32) {
        let base = (self.verts.len() / ACTOR_VERTEX_STRIDE) as u16;
        for pt in p {
            self.verts.extend_from_slice(&[
                pt[0], pt[1], pt[2], n[0], n[1], n[2], col[0], col[1], col[2], flag,
            ]);
        }
        self.indices
            .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    /// Add an axis-aligned voxel box in local `(right = +X, up = +Y, forward = +Z)` meters!
    #[allow(clippy::too_many_arguments)]
    fn add_box(&mut self, x0: f32, x1: f32, y0: f32, y1: f32, z0: f32, z1: f32, col: [f32; 3], flag: f32) {
        // +Z (front)
        self.push_quad([[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], [0.0, 0.0, 1.0], col, flag);
        // -Z (back)
        self.push_quad([[x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0]], [0.0, 0.0, -1.0], col, flag);
        // +X (right)
        self.push_quad([[x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1]], [1.0, 0.0, 0.0], col, flag);
        // -X (left)
        self.push_quad([[x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0]], [-1.0, 0.0, 0.0], col, flag);
        // +Y (top)
        self.push_quad([[x0, y1, z1], [x1, y1, z1], [x1, y1, z0], [x0, y1, z0]], [0.0, 1.0, 0.0], col, flag);
        // -Y (bottom)
        self.push_quad([[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]], [0.0, -1.0, 0.0], col, flag);
    }

    fn finish(self) -> (Vec<f32>, Vec<u16>) {
        (self.verts, self.indices)
    }
}

/// 0. Voxel Passenger Sedan (`4.4 m` long × `1.85 m` wide × `1.5 m` tall).
fn build_voxel_sedan() -> (Vec<f32>, Vec<u16>) {
    let mut b = VoxelActorBuilder::new();
    let paint = [1.0, 1.0, 1.0];
    let glass = [0.16, 0.24, 0.34];
    let tire = [0.10, 0.11, 0.12];
    let rim = [0.76, 0.78, 0.80];
    let bumper = [0.22, 0.24, 0.27];
    let head = [1.0, 0.96, 0.82];
    let tail = [1.0, 0.14, 0.10];

    // Lower body chassis + front/rear bumpers
    b.add_box(-0.92, 0.92, 0.34, 0.94, -2.15, 2.15, paint, -1.0);
    b.add_box(-0.94, 0.94, 0.28, 0.46, 2.05, 2.24, bumper, 0.0);
    b.add_box(-0.94, 0.94, 0.28, 0.46, -2.24, -2.05, bumper, 0.0);
    // Upper passenger cabin greenhouse
    b.add_box(-0.78, 0.78, 0.94, 1.48, -1.15, 0.75, paint, -1.0);
    b.add_box(-0.80, 0.80, 0.98, 1.40, -1.02, 0.62, glass, 0.0);
    b.add_box(-0.70, 0.70, 0.98, 1.40, -1.18, 0.78, glass, 0.0);
    // Twin HDR Headlights (+Z) & Red Taillights (-Z)
    b.add_box(-0.78, -0.44, 0.56, 0.78, 2.12, 2.21, head, 1.0);
    b.add_box(0.44, 0.78, 0.56, 0.78, 2.12, 2.21, head, 1.0);
    b.add_box(-0.78, -0.44, 0.58, 0.78, -2.21, -2.12, tail, 2.0);
    b.add_box(0.44, 0.78, 0.58, 0.78, -2.21, -2.12, tail, 2.0);
    // 4 Voxel Wheels + silver hubcaps
    for &(wx, wz) in &[(-0.92, 1.32), (0.92, 1.32), (-0.92, -1.32), (0.92, -1.32)] {
        let x0 = if wx < 0.0 { wx - 0.14 } else { wx - 0.20 };
        let x1 = if wx < 0.0 { wx + 0.20 } else { wx + 0.14 };
        b.add_box(x0, x1, 0.0, 0.66, wz - 0.34, wz + 0.34, tire, 0.0);
        b.add_box(x0 - 0.02, x1 + 0.02, 0.18, 0.48, wz - 0.16, wz + 0.16, rim, 0.0);
    }
    b.finish()
}

/// 1. Voxel City Transit Bus (`9.4 m` long × `2.4 m` wide × `3.1 m` tall) with glowing cabin windows!
fn build_voxel_bus() -> (Vec<f32>, Vec<u16>) {
    let mut b = VoxelActorBuilder::new();
    let paint = [1.0, 1.0, 1.0];
    let cream = [0.92, 0.93, 0.90];
    let win_lit = [1.0, 0.90, 0.66];
    let tire = [0.10, 0.11, 0.12];

    // Lower painted skirt + upper cream body + roof AC pod
    b.add_box(-1.20, 1.20, 0.42, 1.42, -4.65, 4.65, paint, -1.0);
    b.add_box(-1.20, 1.20, 1.42, 2.95, -4.65, 4.65, cream, 0.0);
    b.add_box(-0.78, 0.78, 2.95, 3.22, -1.8, 1.8, [0.74, 0.76, 0.78], 0.0);
    // Panoramic illuminated side windows & front windshield + amber destination LED
    b.add_box(-1.23, 1.23, 1.54, 2.48, -4.15, 4.15, win_lit, 1.0);
    b.add_box(-1.05, 1.05, 1.40, 2.52, 4.62, 4.70, [0.22, 0.34, 0.46], 0.0);
    b.add_box(-0.75, 0.75, 2.56, 2.86, 4.64, 4.72, [1.0, 0.72, 0.18], 1.0);
    // Headlights & Taillights
    b.add_box(-1.02, -0.62, 0.62, 0.92, 4.64, 4.72, [1.0, 0.96, 0.82], 1.0);
    b.add_box(0.62, 1.02, 0.62, 0.92, 4.64, 4.72, [1.0, 0.96, 0.82], 1.0);
    b.add_box(-1.02, -0.66, 0.68, 1.05, -4.72, -4.64, [1.0, 0.14, 0.10], 2.0);
    b.add_box(0.66, 1.02, 0.68, 1.05, -4.72, -4.64, [1.0, 0.14, 0.10], 2.0);
    // 4 Heavy Bus Wheels
    for &(wx, wz) in &[(-1.18, 2.95), (1.18, 2.95), (-1.18, -2.85), (1.18, -2.85)] {
        b.add_box(wx - 0.18, wx + 0.18, 0.0, 0.88, wz - 0.44, wz + 0.44, tire, 0.0);
    }
    b.finish()
}

/// 2. Voxel Freight Cargo Truck (`8.2 m` long) — painted cab-over tractor + white/colored cargo box!
fn build_voxel_truck() -> (Vec<f32>, Vec<u16>) {
    let mut b = VoxelActorBuilder::new();
    let paint = [1.0, 1.0, 1.0];
    let box_col = [0.92, 0.93, 0.94];
    let chassis = [0.20, 0.22, 0.25];
    let tire = [0.10, 0.11, 0.12];

    // Chassis frame rails
    b.add_box(-0.98, 0.98, 0.45, 0.82, -4.05, 3.85, chassis, 0.0);
    // Cab-over tractor (+Z: `1.65..3.95m`)
    b.add_box(-1.16, 1.16, 0.80, 2.75, 1.65, 3.95, paint, -1.0);
    b.add_box(-1.05, 1.05, 1.65, 2.45, 3.88, 4.00, [0.18, 0.28, 0.38], 0.0);
    b.add_box(-1.18, 1.18, 1.68, 2.42, 2.25, 3.65, [0.18, 0.28, 0.38], 0.0);
    // Large Freight Container Box (`-4.05..1.45m`) with colored livery stripe
    b.add_box(-1.24, 1.24, 0.86, 3.35, -4.05, 1.45, box_col, 0.0);
    b.add_box(-1.26, 1.26, 1.85, 2.35, -4.02, 1.42, paint, -1.0);
    // Headlights & Taillights
    b.add_box(-1.02, -0.62, 0.92, 1.18, 3.92, 4.01, [1.0, 0.96, 0.82], 1.0);
    b.add_box(0.62, 1.02, 0.92, 1.18, 3.92, 4.01, [1.0, 0.96, 0.82], 1.0);
    b.add_box(-1.05, -0.65, 0.72, 0.98, -4.10, -4.02, [1.0, 0.14, 0.10], 2.0);
    b.add_box(0.65, 1.05, 0.72, 0.98, -4.10, -4.02, [1.0, 0.14, 0.10], 2.0);
    // 6 Heavy Truck Wheels (front axle + dual rear axles)
    for &(wx, wz) in &[(-1.14, 2.75), (1.14, 2.75), (-1.14, -1.85), (1.14, -1.85), (-1.14, -3.05), (1.14, -3.05)] {
        b.add_box(wx - 0.18, wx + 0.18, 0.0, 0.92, wz - 0.45, wz + 0.45, tire, 0.0);
    }
    b.finish()
}

/// 3. Voxel Commuter / Express Passenger Train Car (`11.0 m` long × `2.8 m` wide × `3.6 m` tall).
fn build_voxel_train_car() -> (Vec<f32>, Vec<u16>) {
    let mut b = VoxelActorBuilder::new();
    let body = [0.92, 0.94, 0.96];
    let paint = [1.0, 1.0, 1.0];
    let roof = [0.64, 0.68, 0.72];
    let bogie = [0.18, 0.20, 0.23];
    let win_lit = [1.0, 0.91, 0.68];

    // Underframe & twin rail bogies
    b.add_box(-1.18, 1.18, 0.18, 0.88, -5.1, 5.1, bogie, 0.0);
    // Sleek stainless/white carbody + vivid regional stripe + rooftop HVAC pods
    b.add_box(-1.38, 1.38, 0.88, 3.42, -5.35, 5.35, body, 0.0);
    b.add_box(-1.41, 1.41, 1.25, 1.72, -5.36, 5.36, paint, -1.0);
    b.add_box(-1.26, 1.26, 3.42, 3.68, -5.25, 5.25, roof, 0.0);
    b.add_box(-0.78, 0.78, 3.68, 3.92, -2.4, 2.4, [0.76, 0.78, 0.80], 0.0);
    // Warm glowing passenger windows along both flanks + front cab headlights!
    for wi in 0..4 {
        let wz = -3.9 + (wi as f32) * 2.6;
        b.add_box(-1.42, 1.42, 1.92, 2.86, wz - 0.92, wz + 0.92, win_lit, 1.0);
    }
    // Front cab window + twin warm headlights & red marker lights
    b.add_box(-1.05, 1.05, 1.92, 2.95, 5.32, 5.42, [0.16, 0.26, 0.36], 0.0);
    b.add_box(-1.05, -0.68, 1.22, 1.54, 5.34, 5.44, [1.0, 0.96, 0.82], 1.0);
    b.add_box(0.68, 1.05, 1.22, 1.54, 5.34, 5.44, [1.0, 0.96, 0.82], 1.0);
    b.add_box(-1.05, -0.74, 1.22, 1.52, -5.44, -5.34, [1.0, 0.14, 0.10], 2.0);
    b.add_box(0.74, 1.05, 1.22, 1.52, -5.44, -5.34, [1.0, 0.14, 0.10], 2.0);
    b.finish()
}

/// 4. Voxel Freight Container Railcar (`11.0 m` long) carrying colorful shipping containers to/from Ports!
fn build_voxel_freight_car() -> (Vec<f32>, Vec<u16>) {
    let mut b = VoxelActorBuilder::new();
    let bogie = [0.18, 0.20, 0.22];
    let deck = [0.34, 0.36, 0.38];
    let paint = [1.0, 1.0, 1.0];

    b.add_box(-1.22, 1.22, 0.18, 0.82, -5.2, 5.2, bogie, 0.0);
    b.add_box(-1.38, 1.38, 0.82, 1.12, -5.35, 5.35, deck, 0.0);
    // Twin corrugated painted shipping containers aboard the rail flatcar!
    b.add_box(-1.24, 1.24, 1.12, 3.65, -4.95, -0.20, paint, -1.0);
    b.add_box(-1.24, 1.24, 1.12, 3.65, 0.20, 4.95, [0.86, 0.48, 0.14], 0.0);
    b.finish()
}

/// 5. Articulated Walking Voxel Pedestrian (`1.72 m` tall) with shader-animated swinging limbs (`flag = -2 / -3`)!
fn build_voxel_pedestrian() -> (Vec<f32>, Vec<u16>) {
    let mut b = VoxelActorBuilder::new();
    let skin = [0.88, 0.72, 0.58];
    let hair = [0.18, 0.14, 0.11];
    let jacket = [1.0, 1.0, 1.0];
    let pants = [0.20, 0.24, 0.32];

    // Head & Hair (`y: 1.42..1.74m`)
    b.add_box(-0.14, 0.14, 1.42, 1.70, -0.14, 0.14, skin, 0.0);
    b.add_box(-0.15, 0.15, 1.62, 1.75, -0.15, 0.15, hair, 0.0);
    // Painted Torso Jacket (`y: 0.78..1.42m`)
    b.add_box(-0.22, 0.22, 0.78, 1.42, -0.13, 0.13, jacket, -1.0);
    // Left Arm (`flag = -3.0` opposite leg!) & Right Arm (`flag = -2.0`)
    b.add_box(-0.35, -0.22, 0.80, 1.38, -0.07, 0.07, jacket, -3.0);
    b.add_box(0.22, 0.35, 0.80, 1.38, -0.07, 0.07, jacket, -2.0);
    // Left Leg (`flag = -2.0`) & Right Leg (`flag = -3.0`)
    b.add_box(-0.19, -0.02, 0.0, 0.78, -0.09, 0.09, pants, -2.0);
    b.add_box(0.02, 0.19, 0.0, 0.78, -0.09, 0.09, pants, -3.0);
    b.finish()
}

/// 6. Player 3rd-Person Voxel Rally / Sports Buggy (`4.7 m` long × `2.16 m` wide) — wide stance, spoiler & lights!
fn build_voxel_player_buggy() -> (Vec<f32>, Vec<u16>) {
    let mut b = VoxelActorBuilder::new();
    let paint = [1.0, 1.0, 1.0];
    let carbon = [0.16, 0.18, 0.21];
    let glass = [0.14, 0.24, 0.36];
    let tire = [0.09, 0.10, 0.11];
    let rim = [0.88, 0.74, 0.22]; // rally gold rims!
    let head = [1.0, 0.96, 0.86];
    let tail = [1.0, 0.12, 0.08];

    // Wide sculpted rally body + front splitter & rear diffuser
    b.add_box(-1.02, 1.02, 0.36, 0.98, -2.25, 2.25, paint, -1.0);
    b.add_box(-1.08, 1.08, 0.26, 0.42, 2.10, 2.40, carbon, 0.0);
    b.add_box(-1.06, 1.06, 0.28, 0.46, -2.38, -2.12, carbon, 0.0);
    // Flared rally wheel arches
    for &wz in &[-1.38f32, 1.38f32] {
        b.add_box(-1.14, -0.96, 0.48, 0.98, wz - 0.48, wz + 0.48, carbon, 0.0);
        b.add_box(0.96, 1.14, 0.48, 0.98, wz - 0.48, wz + 0.48, carbon, 0.0);
    }
    // Hood air intake scoop + white twin racing stripes
    b.add_box(-0.34, 0.34, 0.98, 1.10, 0.85, 1.65, carbon, 0.0);
    b.add_box(-0.22, -0.06, 0.985, 1.01, -2.20, 2.20, [0.96, 0.97, 0.98], 0.0);
    b.add_box(0.06, 0.22, 0.985, 1.01, -2.20, 2.20, [0.96, 0.97, 0.98], 0.0);
    // Aerodynamic cabin + tinted wraparound cockpit windshield
    b.add_box(-0.82, 0.82, 0.98, 1.54, -1.18, 0.62, paint, -1.0);
    b.add_box(-0.85, 0.85, 1.04, 1.46, -1.04, 0.48, glass, 0.0);
    b.add_box(-0.74, 0.74, 1.04, 1.46, -1.21, 0.66, glass, 0.0);
    // Iconic Elevated GT Rear Wing Spoiler (`z = -2.18 .. -1.85m, y = 1.42 .. 1.52m`)!
    b.add_box(-0.78, -0.68, 0.98, 1.44, -2.10, -1.94, carbon, 0.0);
    b.add_box(0.68, 0.78, 0.98, 1.44, -2.10, -1.94, carbon, 0.0);
    b.add_box(-1.06, 1.06, 1.42, 1.54, -2.22, -1.84, carbon, 0.0);
    b.add_box(-1.10, -1.04, 1.34, 1.60, -2.26, -1.80, paint, -1.0);
    b.add_box(1.04, 1.10, 1.34, 1.60, -2.26, -1.80, paint, -1.0);
    // Twin HDR LED Headlights + Rally Fog Bar + Full-Width Red LED Brake Light Bar!
    b.add_box(-0.88, -0.46, 0.58, 0.82, 2.22, 2.32, head, 1.0);
    b.add_box(0.46, 0.88, 0.58, 0.82, 2.22, 2.32, head, 1.0);
    b.add_box(-0.42, 0.42, 0.44, 0.56, 2.26, 2.34, head, 1.0);
    b.add_box(-0.92, 0.92, 0.64, 0.84, -2.32, -2.22, tail, 2.0);
    // 4 Chunky Off-Road / Rally Tires with Gold Alloy Rims
    for &(wx, wz) in &[(-1.02, 1.38), (1.02, 1.38), (-1.02, -1.38), (1.02, -1.38)] {
        let x0 = if wx < 0.0 { wx - 0.20 } else { wx - 0.22 };
        let x1 = if wx < 0.0 { wx + 0.22 } else { wx + 0.20 };
        b.add_box(x0, x1, 0.0, 0.76, wz - 0.38, wz + 0.38, tire, 0.0);
        b.add_box(x0 - 0.02, x1 + 0.02, 0.20, 0.56, wz - 0.19, wz + 0.19, rim, 0.0);
    }
    b.finish()
}

/// 7. Player 3rd-Person Voxel Sport Jet Airplane (`11.6 m` long × `12.4 m` wingspan)
///    with swept wings, twin jet engines, glowing afterburners, cockpit canopy & red/green wingtip nav lights!
fn build_voxel_player_airplane() -> (Vec<f32>, Vec<u16>) {
    let mut b = VoxelActorBuilder::new();
    let white = [0.94, 0.96, 0.98];
    let accent = [1.0, 1.0, 1.0]; // painted stripe/tail accent (`flag = -1.0`)
    let dark = [0.20, 0.24, 0.30];
    let canopy = [0.22, 0.48, 0.68];
    let glow_eng = [1.0, 0.62, 0.20];

    // Sculpted stepped aerodynamic voxel fuselage (`z: -5.6 .. +5.8m`)
    b.add_box(-0.78, 0.78, -0.52, 0.68, -4.6, 3.2, white, 0.0);
    b.add_box(-0.56, 0.56, -0.38, 0.50, 3.2, 4.9, white, 0.0);
    b.add_box(-0.30, 0.30, -0.22, 0.26, 4.9, 5.8, accent, -1.0); // nose cone!
    b.add_box(-0.48, 0.48, -0.32, 0.46, -5.7, -4.6, white, 0.0);
    // Accent fuselage racing stripe
    b.add_box(-0.81, 0.81, -0.05, 0.18, -4.5, 3.2, accent, -1.0);
    // Bubble Glass Fighter/Sport Cockpit Canopy
    b.add_box(-0.56, 0.56, 0.62, 1.24, 0.3, 2.8, canopy, 0.0);
    b.add_box(-0.46, 0.46, 0.72, 1.14, 0.5, 2.6, [0.48, 0.82, 0.96], 1.0);

    // Swept Multi-Segment Main Wings (`wingspan = 12.4 m`, `x = -6.2 .. +6.2m`)!
    b.add_box(-2.4, 2.4, -0.18, 0.14, -1.2, 1.4, white, 0.0);
    b.add_box(-4.4, -2.4, -0.14, 0.14, -1.9, 0.5, white, 0.0);
    b.add_box(2.4, 4.4, -0.14, 0.14, -1.9, 0.5, white, 0.0);
    b.add_box(-6.1, -4.4, -0.10, 0.14, -2.5, -0.3, accent, -1.0);
    b.add_box(4.4, 6.1, -0.10, 0.14, -2.5, -0.3, accent, -1.0);
    // Upturned winglets + Port Red / Starboard Green Aviation Navigation Lights!
    b.add_box(-6.22, -6.02, 0.05, 0.92, -2.5, -1.1, accent, -1.0);
    b.add_box(6.02, 6.22, 0.05, 0.92, -2.5, -1.1, accent, -1.0);
    b.add_box(-6.34, -6.10, 0.62, 0.92, -1.5, -1.0, [1.0, 0.14, 0.10], 1.0); // Port RED
    b.add_box(6.10, 6.34, 0.62, 0.92, -1.5, -1.0, [0.12, 0.98, 0.44], 1.0);  // Starboard GREEN

    // Horizontal Tailplane Elevators & Tall Swept Vertical Tailfin!
    b.add_box(-2.6, 2.6, 0.05, 0.25, -5.5, -4.1, white, 0.0);
    b.add_box(-0.14, 0.14, 0.46, 2.35, -5.55, -3.65, accent, -1.0);
    b.add_box(-0.16, 0.16, 2.25, 2.52, -5.45, -4.85, [1.0, 0.96, 0.86], 1.0); // Tail strobe

    // Twin Under-Wing / Rear Jet Engine Nacelles + Glowing HDR Jet Exhaust (`flag = 3.0`)!
    for &ex in &[-1.65f32, 1.65f32] {
        b.add_box(ex - 0.36, ex + 0.36, -0.68, -0.12, -2.1, 0.4, dark, 0.0);
        b.add_box(ex - 0.26, ex + 0.26, -0.58, -0.22, -2.42, -2.06, glow_eng, 3.0);
    }
    b.finish()
}

/// Build all 8 voxel actor unit meshes once at startup.
pub fn build_all_actor_meshes() -> Vec<(Vec<f32>, Vec<u16>)> {
    vec![
        build_voxel_sedan(),
        build_voxel_bus(),
        build_voxel_truck(),
        build_voxel_train_car(),
        build_voxel_freight_car(),
        build_voxel_pedestrian(),
        build_voxel_player_buggy(),
        build_voxel_player_airplane(),
    ]
}

/// Push one 16-float actor instance into a per-kind instance buffer.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn push_actor_instance(
    out: &mut Vec<f32>,
    pos_rel: DVec3,
    scale: f32,
    fwd: DVec3,
    phase_or_brake: f32,
    up: DVec3,
    tint: [f32; 3],
) {
    out.extend_from_slice(&[
        pos_rel.x as f32, pos_rel.y as f32, pos_rel.z as f32, scale,
        fwd.x as f32, fwd.y as f32, fwd.z as f32, phase_or_brake,
        up.x as f32, up.y as f32, up.z as f32, 0.0,
        tint[0], tint[1], tint[2], 0.0,
    ]);
}

/// Evaluate exact 3D position & forward unit vector at distance `dist_m` along a `RailTrackPath`.
fn sample_rail_path(
    path: &RailTrackPath,
    dist_m: f64,
    cell_dir: DVec3,
    east: DVec3,
    north: DVec3,
) -> (DVec3, DVec3, DVec3) {
    let mut rem = dist_m.clamp(0.0, (path.total_len as f64).max(1.0));
    for w in path.pts.windows(2) {
        let dx = (w[1][0] - w[0][0]) as f64;
        let dz = (w[1][1] - w[0][1]) as f64;
        let dh = (w[1][2] - w[0][2]) as f64;
        let seg_l = (dx * dx + dz * dz + dh * dh).sqrt().max(1e-4);
        if rem <= seg_l {
            let t = (rem / seg_l).clamp(0.0, 1.0);
            let x = w[0][0] as f64 + dx * t;
            let z = w[0][1] as f64 + dz * t;
            let h = w[0][2] as f64 + dh * t;
            let d = tangent_to_dir(cell_dir, east, north, x, z);
            let pos = d.scale(R_EARTH + h + 0.16);
            let f_raw = east.scale(dx).add(north.scale(dz)).add(d.scale(dh));
            let fwd = f_raw.normalize();
            return (pos, fwd, d);
        }
        rem -= seg_l;
    }
    let last = *path.pts.last().unwrap();
    let d = tangent_to_dir(cell_dir, east, north, last[0] as f64, last[1] as f64);
    (d.scale(R_EARTH + last[2] as f64 + 0.16), east, d)
}

/// Populate live moving voxel cars, buses, cargo trucks, multi-car trains & walking pedestrians
/// for one cached L13 cell around `cam_abs` (analytical O(N) motion -> <0.25 ms total/frame!).
#[allow(clippy::too_many_arguments)]
pub fn populate_cell_living_actors(
    cell_center: DVec3,
    east: DVec3,
    north: DVec3,
    segments: &[RoadSegment],
    rail_tracks: &[RailTrackPath],
    cam_abs: DVec3,
    origin: DVec3,
    sim_time: f64,
    mobile: bool,
    out_buckets: &mut [Vec<f32>; NUM_ACTOR_KINDS],
) {
    let cell_dir = cell_center.normalize();
    let car_max_d = if mobile { 320.0 } else { 560.0 };
    let ped_max_d = if mobile { 120.0 } else { 220.0 };
    let train_max_d = if mobile { 950.0 } else { 1500.0 };
    let max_cars = if mobile { 48 } else { 140 };
    let max_peds = if mobile { 32 } else { 110 };

    let car_colors: [[f32; 3]; 8] = [
        [0.86, 0.20, 0.18], // crimson
        [0.18, 0.44, 0.84], // cobalt blue
        [0.92, 0.93, 0.94], // pearl white
        [0.64, 0.68, 0.72], // metallic silver
        [0.94, 0.76, 0.14], // taxi yellow
        [0.16, 0.56, 0.42], // forest emerald
        [0.24, 0.26, 0.30], // charcoal
        [0.88, 0.46, 0.14], // sunset orange
    ];
    let ped_colors: [[f32; 3]; 7] = [
        [0.84, 0.26, 0.24],
        [0.22, 0.48, 0.82],
        [0.24, 0.64, 0.38],
        [0.90, 0.74, 0.20],
        [0.88, 0.88, 0.90],
        [0.66, 0.32, 0.68],
        [0.28, 0.30, 0.34],
    ];

    // 1. Live Voxel Traffic (Sedans, Buses & Cargo Trucks) + Walking Voxel Pedestrians along Roads!
    let mut car_total = (out_buckets[ActorKind::Sedan as usize].len()
        + out_buckets[ActorKind::Bus as usize].len()
        + out_buckets[ActorKind::Truck as usize].len())
        / ACTOR_INSTANCE_STRIDE;
    let mut ped_total = out_buckets[ActorKind::Pedestrian as usize].len() / ACTOR_INSTANCE_STRIDE;

    for (si, seg) in segments.iter().enumerate() {
        let seg_len = seg.len();
        if seg_len < 16.0 {
            continue;
        }
        let mx = 0.5 * (seg.x0 + seg.x1);
        let mz = 0.5 * (seg.z0 + seg.z1);
        let md = tangent_to_dir(cell_dir, east, north, mx, mz);
        let m_abs = md.scale(R_EARTH + 0.5 * (seg.h0 + seg.h1));
        let dist_m = m_abs.dist(cam_abs);
        if dist_m > car_max_d {
            continue;
        }

        let dx = (seg.x1 - seg.x0) / seg_len;
        let dz = (seg.z1 - seg.z0) / seg_len;
        // Right vector when moving `(dx, dz)` is `(dz, -dx)` -> LEFT lane (Japan) is `-right = (-dz, dx)`!
        let rx = dz;
        let rz = -dx;
        let dh = seg.h1 - seg.h0;

        // 1a. Vehicles (1–3 vehicles per road segment depending on road class & length)
        if car_total < max_cars {
            let n_veh = match seg.kind {
                RoadKind::Highway => ((seg_len / 52.0).round() as usize).clamp(1, 3),
                RoadKind::Arterial => ((seg_len / 64.0).round() as usize).clamp(1, 2),
                RoadKind::Local => if seg_len > 36.0 && (si % 2 == 0) { 1 } else { 0 },
            };
            for vi in 0..n_veh {
                if car_total >= max_cars {
                    break;
                }
                let h0 = hash3a(si as i32, vi as i32, 11, 1337);
                let h1 = hash3a(si as i32, vi as i32, 29, 1337);
                let dir_sgn = if (si + vi) % 2 == 0 { 1.0f64 } else { -1.0f64 };
                let speed = match seg.kind {
                    RoadKind::Highway => 20.0 + 7.0 * h0,
                    RoadKind::Arterial => 11.5 + 4.5 * h0,
                    RoadKind::Local => 6.8 + 2.6 * h0,
                };
                // Smooth linear travel along segment (offset onto correct left lane!)
                let u_raw = (h1 + (sim_time * speed) / seg_len).fract();
                let t = if dir_sgn > 0.0 { u_raw } else { 1.0 - u_raw };
                let lane_off = -dir_sgn * (seg.half_w * if seg.kind == RoadKind::Highway { 0.44 } else { 0.34 });
                let vx = seg.x0 + (seg.x1 - seg.x0) * t + rx * lane_off;
                let vz = seg.z0 + (seg.z1 - seg.z0) * t + rz * lane_off;
                let vh = seg.h0 + dh * t + 0.08;
                let vd = tangent_to_dir(cell_dir, east, north, vx, vz);
                let v_abs = vd.scale(R_EARTH + vh);
                if v_abs.dist(cam_abs) > car_max_d {
                    continue;
                }
                let f_raw = east.scale(dx * dir_sgn).add(north.scale(dz * dir_sgn)).add(vd.scale((dh / seg_len) * dir_sgn));
                let fwd = f_raw.normalize();

                // Pick vehicle mix: Trucks on Highways/Arterials, Buses on Arterials, Sedans everywhere!
                let kind = if seg.kind == RoadKind::Highway && h0 > 0.58 {
                    ActorKind::Truck
                } else if seg.kind == RoadKind::Arterial && h0 > 0.76 {
                    ActorKind::Bus
                } else if seg.kind == RoadKind::Arterial && h0 > 0.56 {
                    ActorKind::Truck
                } else {
                    ActorKind::Sedan
                };
                let tint = car_colors[((si * 3 + vi * 5 + (h1 * 16.0) as usize)) % car_colors.len()];
                push_actor_instance(
                    &mut out_buckets[kind as usize],
                    v_abs.sub(origin),
                    1.0,
                    fwd,
                    0.0,
                    vd,
                    tint,
                );
                car_total += 1;
            }
        }

        // 1b. Walking Voxel Pedestrians strolling along urban sidewalks!
        if !seg.is_bridge && seg.kind != RoadKind::Highway && dist_m < ped_max_d && ped_total < max_peds {
            let n_peds = ((seg_len / 28.0).round() as usize).clamp(1, 3);
            for pi in 0..n_peds {
                if ped_total >= max_peds {
                    break;
                }
                let p0 = hash3a(si as i32, pi as i32, 47, 7919);
                let p1 = hash3a(si as i32, pi as i32, 83, 7919);
                let side = if (si + pi) % 2 == 0 { 1.0f64 } else { -1.0f64 };
                let speed = 1.15 + 0.45 * p0;
                // Ping-pong walk cleanly back and forth along the sidewalk!
                let cyc = ((p1 * 2.0) + (sim_time * speed) / seg_len).rem_euclid(2.0);
                let (t, dir_sgn) = if cyc <= 1.0 { (cyc, 1.0) } else { (2.0 - cyc, -1.0) };
                let sw_off = side * (seg.half_w - 0.72);
                let px = seg.x0 + (seg.x1 - seg.x0) * t + rx * sw_off;
                let pz = seg.z0 + (seg.z1 - seg.z0) * t + rz * sw_off;
                let ph = seg.h0 + dh * t + 0.14;
                let pd = tangent_to_dir(cell_dir, east, north, px, pz);
                let p_abs = pd.scale(R_EARTH + ph);
                if p_abs.dist(cam_abs) > ped_max_d {
                    continue;
                }
                let fwd = east.scale(dx * dir_sgn).add(north.scale(dz * dir_sgn)).normalize();
                let tint = ped_colors[(si + pi * 3 + (p0 * 14.0) as usize) % ped_colors.len()];
                push_actor_instance(
                    &mut out_buckets[ActorKind::Pedestrian as usize],
                    p_abs.sub(origin),
                    1.0,
                    fwd,
                    (p1 * 6.283) as f32,
                    pd,
                    tint,
                );
                ped_total += 1;
            }
        }
    }

    // 2. Articulated 4-Car Voxel Commuter/Express & Freight Trains gliding along Railway Tracks!
    for (ti, track) in rail_tracks.iter().enumerate() {
        if track.total_len < 65.0 || track.pts.len() < 2 {
            continue;
        }
        let mid = track.pts[track.pts.len() / 2];
        let md = tangent_to_dir(cell_dir, east, north, mid[0] as f64, mid[1] as f64);
        if md.scale(R_EARTH + mid[2] as f64).dist(cam_abs) > train_max_d {
            continue;
        }
        let speed = if track.is_freight { 14.0 } else { 24.0 };
        let phase = hash3a(ti as i32, 3, 19, 9973);
        let len_f = track.total_len as f64;
        // Ping-pong articulated 4-car consist along the track corridor!
        let span = (len_f - 48.0).max(10.0);
        let cyc = (phase * 2.0 + (sim_time * speed) / span).rem_euclid(2.0);
        let (head_d, dir_sgn) = if cyc <= 1.0 {
            (46.0 + cyc * span, 1.0)
        } else {
            (46.0 + (2.0 - cyc) * span, -1.0)
        };
        let train_tint = if track.is_freight {
            [0.82, 0.22, 0.16]
        } else if ti % 2 == 0 {
            [0.14, 0.52, 0.88] // Shinkansen / Express Blue stripe
        } else {
            [0.18, 0.72, 0.34] // Commuter Yamanote Emerald stripe
        };
        let car_count = if mobile { 3 } else { 4 };
        for ci in 0..car_count {
            let cd_m = head_d - dir_sgn * ((ci as f64) * 11.4);
            if cd_m < 0.0 || cd_m > len_f {
                continue;
            }
            let (pos, fwd_raw, up) = sample_rail_path(track, cd_m, cell_dir, east, north);
            let fwd = if dir_sgn > 0.0 { fwd_raw } else { fwd_raw.scale(-1.0) };
            // Lead car is always locomotive/cab; trailing cars on freight lines carry containers!
            let kind = if track.is_freight && ci > 0 {
                ActorKind::FreightCar
            } else {
                ActorKind::TrainCar
            };
            push_actor_instance(
                &mut out_buckets[kind as usize],
                pos.sub(origin),
                1.0,
                fwd,
                0.0,
                up,
                train_tint,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_all_8_voxel_actor_meshes_valid() {
        let meshes = build_all_actor_meshes();
        assert_eq!(meshes.len(), NUM_ACTOR_KINDS);
        for (i, (v, idx)) in meshes.iter().enumerate() {
            let vc = v.len() / ACTOR_VERTEX_STRIDE;
            assert!(vc >= 24, "actor {i}: expected voxel geometry, got {vc} verts");
            assert_eq!(v.len() % ACTOR_VERTEX_STRIDE, 0);
            assert_eq!(idx.len() % 3, 0);
            assert!(idx.iter().all(|&ix| (ix as usize) < vc), "actor {i}: index OOB");
            assert!(v.iter().all(|x| x.is_finite()), "actor {i}: NaN/Inf");
        }
    }
}
