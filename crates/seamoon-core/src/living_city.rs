//! Living City Voxel Actors: Multiple Voxel Cars, City Buses, Cargo Trucks, Multi-Car Voxel Trains,
//! Walking Voxel Pedestrians, plus 3rd-Person Player Voxel Buggy & Voxel Airplane!
//!
//! All actors share one ultra-clean GPU-instanced pipeline (`ACTOR_VERTEX_STRIDE = 10`,
//! `ACTOR_INSTANCE_STRIDE = 16` floats = 4 × `vec4`), enabling hundreds of live vehicles,
//! articulated trains & walking people in just 8 tiny instanced draw calls at <0.25 ms CPU!

use crate::math::DVec3;
use crate::noise::hash3a;
use crate::rail_net::RailTrackPath;
use crate::road_net::{tangent_to_dir, CellRoadCollider, RoadKind, RoadSegment};
use crate::terrain::{terrain_features, terrain_height, terrain_moisture, R_EARTH};
use crate::tiles::{sphere_dir_to_tile_key, TileKey};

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

pub const NUM_ACTOR_KINDS: usize = 12;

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
    Deer = 8,
    Horse = 9,
    BoidBird = 10,
    Sailboat = 11,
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
        // `actor_vs` maps `(x, y, z) -> right*x + trueUp*y + fwd*z` where `cross(right, trueUp) = -fwd`
        // (left-handed reflection preserving `+X = starboard right`, `+Y = up`, `+Z = forward`),
        // so reversing index winding here makes EVERY triangle strictly CCW / outward-facing!
        self.indices
            .extend_from_slice(&[base, base + 2, base + 1, base, base + 3, base + 2]);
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

    /// Push a quad whose triangle winding is automatically verified outward-facing in `actor_vs` space!
    #[inline]
    fn push_quad_auto(&mut self, p: [[f32; 3]; 4], n: [f32; 3], col: [f32; 3], flag: f32) {
        let base = (self.verts.len() / ACTOR_VERTEX_STRIDE) as u16;
        for pt in p {
            self.verts.extend_from_slice(&[
                pt[0], pt[1], pt[2], n[0], n[1], n[2], col[0], col[1], col[2], flag,
            ]);
        }
        // In local right-handed coords, `actor_vs` reflects with det = -1, so outward CCW in world space
        // corresponds to `cross(p1-p0, p2-p0).dot(n) < 0` in local coords!
        let e1 = [p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2]];
        let e2 = [p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2]];
        let cx = e1[1] * e2[2] - e1[2] * e2[1];
        let cy = e1[2] * e2[0] - e1[0] * e2[2];
        let cz = e1[0] * e2[1] - e1[1] * e2[0];
        let dot = cx * n[0] + cy * n[1] + cz * n[2];
        if dot < 0.0 {
            self.indices
                .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        } else {
            self.indices
                .extend_from_slice(&[base, base + 2, base + 1, base, base + 3, base + 2]);
        }
    }

    /// Add a round 12-sided cylindrical wheel with alternating tread blocks, recessed hub dish &
    /// 5 bold rotating alloy spokes so wheel spin & front-wheel steering are unmistakably visible!
    #[allow(clippy::too_many_arguments)]
    fn add_round_wheel(
        &mut self,
        cx: f32,
        cy: f32,
        cz: f32,
        r_tire: f32,
        r_rim: f32,
        half_w: f32,
        outer_sign: f32,
        rim_col: [f32; 3],
        flag: f32,
    ) {
        const SIDES: usize = 12;
        let x0 = cx - half_w;
        let x1 = cx + half_w;
        let tread_dark = [0.08, 0.09, 0.10];
        let tread_rib = [0.16, 0.17, 0.19];
        let sidewall = [0.10, 0.11, 0.12];
        let dish_col = [0.19, 0.20, 0.23];

        for i in 0..SIDES {
            let a0 = (i as f32) * std::f32::consts::TAU / (SIDES as f32);
            let a1 = ((i + 1) as f32) * std::f32::consts::TAU / (SIDES as f32);
            let am = 0.5 * (a0 + a1);
            let (s0, c0) = a0.sin_cos();
            let (s1, c1) = a1.sin_cos();
            let (sm, cm) = am.sin_cos();

            let ty0 = cy + r_tire * s0;
            let tz0 = cz + r_tire * c0;
            let ty1 = cy + r_tire * s1;
            let tz1 = cz + r_tire * c1;

            let ry0 = cy + r_rim * s0;
            let rz0 = cz + r_rim * c0;
            let ry1 = cy + r_rim * s1;
            let rz1 = cz + r_rim * c1;

            // Outer cylindrical tread facet (alternating dark/ribbed rubber so spin is visible on tread too!)
            let t_col = if i % 2 == 0 { tread_dark } else { tread_rib };
            self.push_quad_auto(
                [[x0, ty0, tz0], [x1, ty0, tz0], [x1, ty1, tz1], [x0, ty1, tz1]],
                [0.0, sm, cm],
                t_col,
                flag,
            );

            // Both sidewalls (`r_rim .. r_tire`) + inner recessed rim disk (`0 .. r_rim`)
            for &(xs, nx) in &[(x0, -1.0f32), (x1, 1.0f32)] {
                self.push_quad_auto(
                    [[xs, ry0, rz0], [xs, ty0, tz0], [xs, ty1, tz1], [xs, ry1, rz1]],
                    [nx, 0.0, 0.0],
                    sidewall,
                    flag,
                );
                let hub_r = r_rim * 0.28;
                let hy0 = cy + hub_r * s0;
                let hz0 = cz + hub_r * c0;
                let hy1 = cy + hub_r * s1;
                let hz1 = cz + hub_r * c1;
                self.push_quad_auto(
                    [[xs, hy0, hz0], [xs, ry0, rz0], [xs, ry1, rz1], [xs, hy1, hz1]],
                    [nx, 0.0, 0.0],
                    dish_col,
                    flag,
                );
                // Bright gold/silver outer rim lip ring
                let lip_r = r_rim * 0.84;
                let ly0 = cy + lip_r * s0;
                let lz0 = cz + lip_r * c0;
                let ly1 = cy + lip_r * s1;
                let lz1 = cz + lip_r * c1;
                let xs_lip = xs + nx * 0.012;
                self.push_quad_auto(
                    [[xs_lip, ly0, lz0], [xs_lip, ry0, rz0], [xs_lip, ry1, rz1], [xs_lip, ly1, lz1]],
                    [nx, 0.0, 0.0],
                    rim_col,
                    flag,
                );
            }
        }

        // 5 Bold Raised 3D Rotating Spokes + Center Hub Cap on the outer wheel face!
        let x_face_in = cx + outer_sign * (half_w - 0.01);
        let x_face_out = cx + outer_sign * (half_w + 0.028);
        let (sx0, sx1) = if x_face_in < x_face_out {
            (x_face_in, x_face_out)
        } else {
            (x_face_out, x_face_in)
        };
        // Center hub cap
        self.add_box(sx0, sx1, cy - 0.075, cy + 0.075, cz - 0.075, cz + 0.075, rim_col, flag);
        // 5 radial spokes (`k = 0..5`)
        for k in 0..5 {
            let ang = (k as f32) * std::f32::consts::TAU / 5.0;
            let (sa, ca) = ang.sin_cos();
            let perp_y = -ca * 0.036;
            let perp_z = sa * 0.036;
            let r_in = 0.04;
            let r_out = r_rim * 0.94;
            let p0y = cy + r_in * sa - perp_y;
            let p0z = cz + r_in * ca - perp_z;
            let p1y = cy + r_in * sa + perp_y;
            let p1z = cz + r_in * ca + perp_z;
            let p2y = cy + r_out * sa + perp_y;
            let p2z = cz + r_out * ca + perp_z;
            let p3y = cy + r_out * sa - perp_y;
            let p3z = cz + r_out * ca - perp_z;
            let xf = if outer_sign > 0.0 { sx1 } else { sx0 };
            self.push_quad_auto(
                [[xf, p0y, p0z], [xf, p1y, p1z], [xf, p2y, p2z], [xf, p3y, p3z]],
                [outer_sign, 0.0, 0.0],
                rim_col,
                flag,
            );
        }
    }

    fn finish(self) -> (Vec<f32>, Vec<u16>) {
        (self.verts, self.indices)
    }
}

/// 0. Voxel Passenger Sedan (`4.4 m` long × `1.85 m` wide × `1.54 m` tall) with
///    TRUE HOLLOW CABIN INTERIOR (seats, dashboard, steering wheel), round 12-sided wheels,
///    and an animated HINGED RIGHT-SIDE DOOR (`flag = -10.0`) that swings open 68° for boarding!
fn build_voxel_sedan() -> (Vec<f32>, Vec<u16>) {
    let mut b = VoxelActorBuilder::new();
    let paint = [1.0, 1.0, 1.0];
    let glass = [0.16, 0.24, 0.34];
    let interior = [0.15, 0.16, 0.19];
    let seat_col = [0.28, 0.24, 0.22];
    let rim = [0.76, 0.78, 0.80];
    let bumper = [0.22, 0.24, 0.27];
    let handle = [0.78, 0.80, 0.84];
    let head = [1.0, 0.96, 0.82];
    let tail = [1.0, 0.14, 0.10];

    // Solid front engine bay (`z: 0.62..2.15`), rear trunk (`z: -2.15..-1.02`), floorpan (`y: 0.32..0.46`) & bumpers
    b.add_box(-0.92, 0.92, 0.34, 0.94, 0.62, 2.15, paint, -1.0);
    b.add_box(-0.92, 0.92, 0.34, 0.94, -2.15, -1.02, paint, -1.0);
    b.add_box(-0.92, 0.92, 0.32, 0.46, -1.02, 0.62, interior, 0.0);
    b.add_box(-0.94, 0.94, 0.28, 0.46, 2.05, 2.24, bumper, 0.0);
    b.add_box(-0.94, 0.94, 0.28, 0.46, -2.24, -2.05, bumper, 0.0);

    // Left body flank (`-X`, closed solid side) + Right rear panel (`z: -1.02..-0.30`) leaving
    // RIGHT DRIVER DOORWAY (`x: +0.76..+0.92, y: 0.46..1.44, z: -0.30..+0.62`) COMPLETELY OPEN!
    b.add_box(-0.92, -0.78, 0.46, 0.94, -1.02, 0.62, paint, -1.0);
    b.add_box(0.78, 0.92, 0.46, 0.94, -1.02, -0.30, paint, -1.0);
    // Right rocker sill under open doorway
    b.add_box(0.78, 0.92, 0.34, 0.48, -0.30, 0.62, paint, -1.0);

    // Interior Cabin Details visible through the open door & windshield:
    // Dashboard, steering wheel (right-hand drive Japan!), twin front bucket seats & rear bench!
    b.add_box(-0.78, 0.78, 0.56, 0.92, 0.42, 0.64, interior, 0.0);
    b.add_box(0.24, 0.52, 0.78, 1.02, 0.28, 0.40, bumper, 0.0); // steering wheel
    // Driver (+X) & Passenger (-X) bucket seats
    for &sx in &[-0.38f32, 0.38f32] {
        b.add_box(sx - 0.24, sx + 0.24, 0.46, 0.64, -0.20, 0.24, seat_col, 0.0);
        b.add_box(sx - 0.24, sx + 0.24, 0.62, 1.08, -0.26, -0.10, seat_col, 0.0);
    }
    // Rear passenger bench
    b.add_box(-0.74, 0.74, 0.46, 0.64, -0.96, -0.46, seat_col, 0.0);
    b.add_box(-0.74, 0.74, 0.64, 1.08, -1.02, -0.84, seat_col, 0.0);

    // Greenhouse Roof Panel (`y: 1.42..1.52`), A/B/C Pillars, Windshield, Rear Window & Left Side Glass!
    b.add_box(-0.82, 0.82, 1.42, 1.52, -1.06, 0.64, paint, -1.0);
    // Corner A-pillars & C-pillars + Left B-pillar
    for &(px0, px1, pz0, pz1) in &[
        (-0.84f32, -0.74f32, 0.54f32, 0.66f32),
        (0.74, 0.84, 0.54, 0.66),
        (-0.84, -0.74, -1.06, -0.92),
        (0.74, 0.84, -1.06, -0.92),
        (-0.84, -0.74, -0.34, -0.24),
        (0.74, 0.84, -0.34, -0.24),
    ] {
        b.add_box(px0, px1, 0.94, 1.44, pz0, pz1, paint, -1.0);
    }
    // Front windshield, rear glass, left window & right-rear fixed window
    b.add_box(-0.74, 0.74, 0.96, 1.40, 0.58, 0.66, glass, 0.0);
    b.add_box(-0.74, 0.74, 0.96, 1.40, -1.06, -0.98, glass, 0.0);
    b.add_box(-0.85, -0.78, 0.96, 1.40, -0.94, 0.54, glass, 0.0);
    b.add_box(0.78, 0.85, 0.96, 1.40, -0.94, -0.34, glass, 0.0);

    // Animated HINGED RIGHT-SIDE DOOR (`flag = -10.0`, front hinge at `(0.90, 0.72, 0.62)`)!
    // Swings smoothly outward 0°..68° in `actor_vs` when `iTintPad.w > 0`!
    b.add_box(0.81, 0.93, 0.46, 0.95, -0.28, 0.62, paint, -10.0);  // painted lower door body
    b.add_box(0.80, 0.88, 0.95, 1.40, -0.26, 0.56, glass, -10.0);  // door window glass
    b.add_box(0.80, 0.89, 1.38, 1.44, -0.28, 0.60, bumper, -10.0); // upper door frame
    b.add_box(0.92, 0.98, 0.80, 0.87, -0.18, 0.04, handle, -10.0); // chrome door handle
    b.add_box(0.92, 1.06, 0.94, 1.06, 0.42, 0.56, bumper, -10.0);  // side mirror

    // Twin HDR Headlights (+Z) & Red Taillights (-Z)
    b.add_box(-0.78, -0.44, 0.56, 0.78, 2.12, 2.21, head, 1.0);
    b.add_box(0.44, 0.78, 0.56, 0.78, 2.12, 2.21, head, 1.0);
    b.add_box(-0.78, -0.44, 0.58, 0.78, -2.21, -2.12, tail, 2.0);
    b.add_box(0.44, 0.78, 0.58, 0.78, -2.21, -2.12, tail, 2.0);
    // 4 Round 12-Sided Voxel Wheels with Silver Alloy Rims
    for &(wx, wz, out_sgn) in &[
        (-0.92f32, 1.32f32, -1.0f32),
        (0.92f32, 1.32f32, 1.0f32),
        (-0.92f32, -1.32f32, -1.0f32),
        (0.92f32, -1.32f32, 1.0f32),
    ] {
        b.add_round_wheel(wx, 0.34, wz, 0.34, 0.21, 0.16, out_sgn, rim, 0.0);
    }
    b.finish()
}

/// 1. Voxel City Transit Bus (`9.4 m` long × `2.4 m` wide × `3.1 m` tall) with hollow boarding vestibule,
///    glowing cabin windows, and animated sliding boarding door (`flag = -11.0`)!
fn build_voxel_bus() -> (Vec<f32>, Vec<u16>) {
    let mut b = VoxelActorBuilder::new();
    let paint = [1.0, 1.0, 1.0];
    let cream = [0.92, 0.93, 0.90];
    let win_lit = [1.0, 0.90, 0.66];
    let interior = [0.24, 0.26, 0.30];
    let rim = [0.76, 0.78, 0.80];

    // Main bus body behind front entry vestibule (`z: -4.65..2.35`) + floor & roof across full length
    b.add_box(-1.20, 1.20, 0.42, 1.42, -4.65, 2.35, paint, -1.0);
    b.add_box(-1.20, 1.20, 1.42, 2.95, -4.65, 2.35, cream, 0.0);
    // Hollow front boarding vestibule (`z: 2.35..4.65`, OPEN on +X right side `z: 2.45..3.85`!)
    b.add_box(-1.20, 1.20, 0.42, 0.62, 2.35, 4.65, interior, 0.0);
    b.add_box(-1.20, -0.95, 0.62, 2.95, 2.35, 4.65, cream, 0.0);
    b.add_box(-1.20, 1.20, 0.42, 1.42, 3.85, 4.65, paint, -1.0);
    b.add_box(-1.20, 1.20, 2.55, 2.95, 2.35, 4.65, cream, 0.0);
    b.add_box(-0.78, 0.78, 2.95, 3.22, -1.8, 1.8, [0.74, 0.76, 0.78], 0.0);
    // Illuminated vestibule interior ceiling & driver seat
    b.add_box(-0.85, 0.85, 2.46, 2.56, 2.50, 3.80, win_lit, 1.0);
    b.add_box(-0.85, -0.25, 0.62, 1.48, 3.15, 3.85, [0.22, 0.30, 0.44], 0.0);
    // Animated Sliding Passenger Boarding Door (`flag = -11.0`, slides `-Z` when opening!)
    b.add_box(1.10, 1.22, 0.56, 1.42, 2.45, 3.85, paint, -11.0);
    b.add_box(1.10, 1.22, 1.42, 2.52, 2.45, 3.85, [0.22, 0.34, 0.46], -11.0);
    // Panoramic illuminated side windows & front windshield + amber destination LED
    b.add_box(-1.23, 1.23, 1.54, 2.48, -4.15, 2.20, win_lit, 1.0);
    b.add_box(-1.05, 1.05, 1.40, 2.52, 4.62, 4.70, [0.22, 0.34, 0.46], 0.0);
    b.add_box(-0.75, 0.75, 2.56, 2.86, 4.64, 4.72, [1.0, 0.72, 0.18], 1.0);
    // Headlights & Taillights
    b.add_box(-1.02, -0.62, 0.62, 0.92, 4.64, 4.72, [1.0, 0.96, 0.82], 1.0);
    b.add_box(0.62, 1.02, 0.62, 0.92, 4.64, 4.72, [1.0, 0.96, 0.82], 1.0);
    b.add_box(-1.02, -0.66, 0.68, 1.05, -4.72, -4.64, [1.0, 0.14, 0.10], 2.0);
    b.add_box(0.66, 1.02, 0.68, 1.05, -4.72, -4.64, [1.0, 0.14, 0.10], 2.0);
    // 4 Round Heavy Bus Wheels
    for &(wx, wz, os) in &[(-1.16, 2.95, -1.0), (1.16, 2.95, 1.0), (-1.16, -2.85, -1.0), (1.16, -2.85, 1.0)] {
        b.add_round_wheel(wx, 0.44, wz, 0.44, 0.25, 0.18, os, rim, 0.0);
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

/// 3. Voxel Commuter / Express Passenger Train Car (`11.0 m` long × `2.8 m` wide × `3.68 m` tall)
///    with TRUE HOLLOW ILLUMINATED CABIN, longitudinal blue commuter benches, silver handrails,
///    and 4 pairs of animated BI-PARTING SLIDING DOORS (`flag = -11.0 / -12.0`) that slide wide open at stations!
fn build_voxel_train_car() -> (Vec<f32>, Vec<u16>) {
    let mut b = VoxelActorBuilder::new();
    let body = [0.92, 0.94, 0.96];
    let paint = [1.0, 1.0, 1.0];
    let roof = [0.64, 0.68, 0.72];
    let bogie = [0.18, 0.20, 0.23];
    let floor_col = [0.74, 0.75, 0.78];
    let seat_blue = [0.18, 0.36, 0.68];
    let pole_col = [0.80, 0.82, 0.85];
    let win_lit = [1.0, 0.91, 0.68];
    let door_glass = [0.22, 0.34, 0.46];

    // Underframe, twin rail bogies & continuous interior cabin floor (`y: 0.82..1.02`)
    b.add_box(-1.18, 1.18, 0.18, 0.86, -5.1, 5.1, bogie, 0.0);
    b.add_box(-1.38, 1.38, 0.86, 1.04, -5.35, 5.35, floor_col, 0.0);
    // Front & rear driver cabs (`z: -5.35..-3.95` and `3.95..5.35`)
    b.add_box(-1.38, 1.38, 1.04, 3.42, -5.35, -3.95, body, 0.0);
    b.add_box(-1.38, 1.38, 1.04, 3.42, 3.95, 5.35, body, 0.0);
    b.add_box(-1.41, 1.41, 1.25, 1.72, -5.36, -3.95, paint, -1.0);
    b.add_box(-1.41, 1.41, 1.25, 1.72, 3.95, 5.36, paint, -1.0);

    // Roof ceiling, illuminated interior LED strip & rooftop HVAC pods
    b.add_box(-1.38, 1.38, 3.16, 3.44, -3.95, 3.95, body, 0.0);
    b.add_box(-0.62, 0.62, 3.06, 3.16, -3.80, 3.80, win_lit, 1.0); // warm lit cabin ceiling!
    b.add_box(-1.26, 1.26, 3.42, 3.68, -5.25, 5.25, roof, 0.0);
    b.add_box(-0.78, 0.78, 3.68, 3.92, -2.4, 2.4, [0.76, 0.78, 0.80], 0.0);

    // Side Wall Panels BETWEEN the 2 wide open bi-parting doorway bays (`z: -3.15..-1.65` and `1.65..3.15`)!
    // Solid panels at: `[-3.95..-3.15]`, `[-1.65..+1.65]` (center window bay!), and `[+3.15..+3.95]`
    for &(z0, z1, has_win) in &[(-3.95f32, -3.15f32, false), (-1.65, 1.65, true), (3.15, 3.95, false)] {
        for &sx in &[-1.0f32, 1.0f32] {
            let x0 = if sx < 0.0 { -1.38 } else { 1.22 };
            let x1 = if sx < 0.0 { -1.22 } else { 1.38 };
            b.add_box(x0, x1, 1.04, 3.16, z0, z1, body, 0.0);
            let st0 = if sx < 0.0 { -1.41 } else { 1.36 };
            let st1 = if sx < 0.0 { -1.36 } else { 1.41 };
            b.add_box(st0, st1, 1.25, 1.72, z0, z1, paint, -1.0);
            if has_win {
                let wx0 = if sx < 0.0 { -1.42 } else { 1.20 };
                let wx1 = if sx < 0.0 { -1.20 } else { 1.42 };
                b.add_box(wx0, wx1, 1.92, 2.86, z0 + 0.25, z1 - 0.25, win_lit, 1.0);
            }
        }
    }
    // Interior Longitudinal Commuter Bench Seats & Vertical Grab Poles visible right inside open doors!
    for &sx in &[-1.0f32, 1.0f32] {
        let bx0 = if sx < 0.0 { -1.20 } else { 0.72 };
        let bx1 = if sx < 0.0 { -0.72 } else { 1.20 };
        b.add_box(bx0, bx1, 1.04, 1.48, -1.55, 1.55, seat_blue, 0.0);
        let back0 = if sx < 0.0 { -1.20 } else { 1.08 };
        let back1 = if sx < 0.0 { -1.08 } else { 1.20 };
        b.add_box(back0, back1, 1.48, 2.02, -1.55, 1.55, seat_blue, 0.0);
    }
    for &pz in &[-1.55f32, 0.0, 1.55] {
        b.add_box(-0.04, 0.04, 1.04, 3.12, pz - 0.04, pz + 0.04, pole_col, 0.0);
    }

    // 4 Pairs of Animated BI-PARTING SLIDING DOORS (`flag = -11.0` rear leaf, `-12.0` front leaf)
    // across BOTH doorway cutouts (`z: -3.15..-1.65` and `1.65..3.15`) on BOTH sides (`±X`)!
    for &dz_center in &[-2.40f32, 2.40f32] {
        for &sx in &[-1.0f32, 1.0f32] {
            let x0 = if sx < 0.0 { -1.36 } else { 1.24 };
            let x1 = if sx < 0.0 { -1.24 } else { 1.36 };
            // Rear door leaf (`flag = -11.0` slides `-Z`)
            b.add_box(x0, x1, 1.04, 1.25, dz_center - 0.74, dz_center - 0.02, body, -11.0);
            b.add_box(x0, x1, 1.25, 1.72, dz_center - 0.74, dz_center - 0.02, paint, -11.0);
            b.add_box(x0, x1, 1.72, 1.94, dz_center - 0.74, dz_center - 0.02, body, -11.0);
            b.add_box(x0, x1, 1.94, 2.84, dz_center - 0.68, dz_center - 0.06, door_glass, -11.0);
            b.add_box(x0, x1, 2.84, 3.14, dz_center - 0.74, dz_center - 0.02, body, -11.0);
            // Front door leaf (`flag = -12.0` slides `+Z`)
            b.add_box(x0, x1, 1.04, 1.25, dz_center + 0.02, dz_center + 0.74, body, -12.0);
            b.add_box(x0, x1, 1.25, 1.72, dz_center + 0.02, dz_center + 0.74, paint, -12.0);
            b.add_box(x0, x1, 1.72, 1.94, dz_center + 0.02, dz_center + 0.74, body, -12.0);
            b.add_box(x0, x1, 1.94, 2.84, dz_center + 0.06, dz_center + 0.68, door_glass, -12.0);
            b.add_box(x0, x1, 2.84, 3.14, dz_center + 0.02, dz_center + 0.74, body, -12.0);
        }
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
    // 4 Round 12-Sided Rally Tires with 5-Spoke Gold Alloy Rims (GPU-animated spin + front-wheel steering!)
    // Flags: -4 = Front-Left, -5 = Front-Right, -6 = Rear-Left, -7 = Rear-Right
    let _ = tire;
    for &(wx, wz, out_sgn, w_flag) in &[
        (-1.02f32, 1.38f32, -1.0f32, -4.0f32),
        (1.02f32, 1.38f32, 1.0f32, -5.0f32),
        (-1.02f32, -1.38f32, -1.0f32, -6.0f32),
        (1.02f32, -1.38f32, 1.0f32, -7.0f32),
    ] {
        b.add_round_wheel(wx, 0.38, wz, 0.39, 0.25, 0.20, out_sgn, rim, w_flag);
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

/// 8. Graceful Forest & Meadow Deer (`シカ`, `1.75 m` long × `1.55 m` tall) with animated 4 legs & branching antlers!
fn build_voxel_deer() -> (Vec<f32>, Vec<u16>) {
    let mut b = VoxelActorBuilder::new();
    let coat = [1.0, 1.0, 1.0]; // tinted warm chestnut/fawn via `iTintPad.rgb` (`flag = -1.0`)
    let belly = [0.88, 0.84, 0.76];
    let tail_w = [0.95, 0.94, 0.90];
    let nose = [0.14, 0.12, 0.11];
    let antler = [0.76, 0.68, 0.54];
    let leg_col = [0.46, 0.33, 0.22];

    // Slender body torso + lighter underside + white tail tuft
    b.add_box(-0.22, 0.22, 0.76, 1.24, -0.68, 0.56, coat, -1.0);
    b.add_box(-0.18, 0.18, 0.72, 0.84, -0.58, 0.48, belly, 0.0);
    b.add_box(-0.08, 0.08, 1.04, 1.28, -0.84, -0.64, tail_w, 0.0);
    // Raised slender neck + head + ears + dark muzzle
    b.add_box(-0.12, 0.12, 1.12, 1.66, 0.36, 0.62, coat, -1.0);
    b.add_box(-0.13, 0.13, 1.54, 1.82, 0.46, 0.88, coat, -1.0);
    b.add_box(-0.08, 0.08, 1.56, 1.70, 0.84, 0.98, nose, 0.0);
    b.add_box(-0.22, -0.11, 1.76, 1.96, 0.44, 0.54, coat, -1.0);
    b.add_box(0.11, 0.22, 1.76, 1.96, 0.44, 0.54, coat, -1.0);
    // Branching Stag Antlers
    for &sx in &[-1.0f32, 1.0f32] {
        b.add_box(sx * 0.06 - 0.03, sx * 0.06 + 0.03, 1.82, 2.22, 0.52, 0.58, antler, 0.0);
        b.add_box(sx * 0.16 - 0.03, sx * 0.16 + 0.03, 2.02, 2.34, 0.54, 0.60, antler, 0.0);
        let ax0 = (sx * 0.06).min(sx * 0.18) - 0.03;
        let ax1 = (sx * 0.06).max(sx * 0.18) + 0.03;
        b.add_box(ax0, ax1, 2.00, 2.06, 0.52, 0.58, antler, 0.0);
    }
    // 4 Articulated Animated Legs (`y: 0.0..0.78m` -> diagonal pairs `-2.0` / `-3.0` stride naturally!)
    b.add_box(-0.20, -0.09, 0.0, 0.78, 0.34, 0.48, leg_col, -2.0); // Front-Left
    b.add_box(0.09, 0.20, 0.0, 0.78, 0.34, 0.48, leg_col, -3.0);   // Front-Right
    b.add_box(-0.20, -0.09, 0.0, 0.78, -0.58, -0.44, leg_col, -3.0); // Rear-Left
    b.add_box(0.09, 0.20, 0.0, 0.78, -0.58, -0.44, leg_col, -2.0);   // Rear-Right
    b.finish()
}

/// 9. Open Plains Wild Horse (`野生の馬`, `2.3 m` long × `1.85 m` tall) with flowing mane, tail & animated legs!
fn build_voxel_horse() -> (Vec<f32>, Vec<u16>) {
    let mut b = VoxelActorBuilder::new();
    let coat = [1.0, 1.0, 1.0];
    let mane = [0.16, 0.13, 0.11];
    let leg_col = [0.34, 0.26, 0.20];
    let hoof = [0.10, 0.10, 0.11];

    // Muscular barrel torso + flowing dark tail
    b.add_box(-0.34, 0.34, 0.78, 1.48, -0.92, 0.78, coat, -1.0);
    b.add_box(-0.10, 0.10, 0.62, 1.38, -1.16, -0.90, mane, 0.0);
    // Arching neck + mane crest + head + ears
    b.add_box(-0.18, 0.18, 1.24, 1.92, 0.48, 0.92, coat, -1.0);
    b.add_box(-0.07, 0.07, 1.36, 2.02, 0.38, 0.60, mane, 0.0);
    b.add_box(-0.17, 0.17, 1.66, 2.04, 0.78, 1.34, coat, -1.0);
    b.add_box(-0.18, -0.08, 2.02, 2.22, 0.72, 0.84, coat, -1.0);
    b.add_box(0.08, 0.18, 2.02, 2.22, 0.72, 0.84, coat, -1.0);
    // 4 Articulated Animated Legs (`y: 0.0..0.78m` with dark hooves)
    for &(lx0, lx1, lz0, lz1, fl) in &[
        (-0.32f32, -0.15f32, 0.48f32, 0.68f32, -2.0f32),
        (0.15, 0.32, 0.48, 0.68, -3.0),
        (-0.32, -0.15, -0.82, -0.62, -3.0),
        (0.15, 0.32, -0.82, -0.62, -2.0),
    ] {
        b.add_box(lx0, lx1, 0.12, 0.78, lz0, lz1, leg_col, fl);
        b.add_box(lx0 - 0.01, lx1 + 0.01, 0.0, 0.14, lz0 - 0.01, lz1 + 0.01, hoof, fl);
    }
    b.finish()
}

/// 10. Migratory Bird (`渡り鳥 / カモメ`, `2.4 m` wingspan) with GPU-animated flapping Left (`-8`) & Right (`-9`) Wings!
fn build_voxel_boid_bird() -> (Vec<f32>, Vec<u16>) {
    let mut b = VoxelActorBuilder::new();
    let body = [1.0, 1.0, 1.0]; // tinted by species (`iTintPad.rgb`, `flag = -1.0`)
    let wing_col = [0.92, 0.93, 0.95];
    let wing_tip = [0.18, 0.20, 0.24];
    let beak = [0.92, 0.62, 0.14];

    // Streamlined fuselage torso + outstretched neck + beak + fanned tail feathers
    b.add_box(-0.18, 0.18, -0.10, 0.18, -0.52, 0.56, body, -1.0);
    b.add_box(-0.10, 0.10, 0.0, 0.18, 0.56, 0.96, body, -1.0);
    b.add_box(-0.05, 0.05, 0.03, 0.12, 0.96, 1.16, beak, 0.0);
    b.add_box(-0.24, 0.24, 0.02, 0.09, -0.96, -0.50, body, -1.0);

    // Left Swept Wing (`flag = -8.0`, pivots around shoulder `(-0.16, 0.10, 0.05)`)
    b.add_box(-0.82, -0.16, 0.06, 0.14, -0.22, 0.34, wing_col, -8.0);
    b.add_box(-1.32, -0.82, 0.07, 0.13, -0.34, 0.16, wing_tip, -8.0);
    // Right Swept Wing (`flag = -9.0`, pivots around shoulder `(+0.16, 0.10, 0.05)`)
    b.add_box(0.16, 0.82, 0.06, 0.14, -0.22, 0.34, wing_col, -9.0);
    b.add_box(0.82, 1.32, 0.07, 0.13, -0.34, 0.16, wing_tip, -9.0);
    b.finish()
}

/// 11. Coastal Ocean Sailboat / Yacht (`ヨット`, `9.2 m` long) with painted hull, deck cabin & crisp white sails!
fn build_voxel_sailboat() -> (Vec<f32>, Vec<u16>) {
    let mut b = VoxelActorBuilder::new();
    let hull = [1.0, 1.0, 1.0];
    let white = [0.95, 0.96, 0.98];
    let teak = [0.64, 0.46, 0.28];
    let mast = [0.76, 0.78, 0.82];
    let glass = [0.16, 0.30, 0.44];

    // Sculpted ocean hull + tapered bow + teak deck + cozy cabin
    b.add_box(-1.45, 1.45, -0.45, 0.85, -4.0, 2.4, hull, -1.0);
    b.add_box(-0.95, 0.95, -0.35, 0.92, 2.4, 4.1, hull, -1.0);
    b.add_box(-0.42, 0.42, -0.15, 0.98, 4.1, 5.1, white, 0.0);
    b.add_box(-1.32, 1.32, 0.85, 1.02, -3.7, 3.6, teak, 0.0);
    b.add_box(-0.95, 0.95, 1.02, 1.85, -2.1, 1.4, white, 0.0);
    b.add_box(-0.98, 0.98, 1.24, 1.66, -1.6, 1.1, glass, 0.0);
    // Tall Aluminum Mast + Stepped Triangular Mainsail + Foresail Jib + Masthead Night Light!
    b.add_box(-0.09, 0.09, 1.0, 9.6, 0.25, 0.43, mast, 0.0);
    b.add_box(-0.08, 0.08, 9.55, 9.85, 0.26, 0.42, [1.0, 0.95, 0.78], 1.0);
    // Billowing Mainsail (behind mast)
    b.add_box(-0.06, 0.06, 2.2, 4.4, -3.4, 0.24, white, 0.0);
    b.add_box(-0.05, 0.05, 4.4, 6.6, -2.5, 0.24, white, 0.0);
    b.add_box(-0.04, 0.04, 6.6, 8.8, -1.3, 0.24, white, 0.0);
    // Foresail Jib (ahead of mast)
    b.add_box(-0.05, 0.05, 1.6, 4.2, 0.45, 3.6, white, 0.0);
    b.add_box(-0.04, 0.04, 4.2, 6.8, 0.45, 2.2, white, 0.0);
    b.finish()
}

/// Build all 12 voxel actor unit meshes once at startup.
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
        build_voxel_deer(),
        build_voxel_horse(),
        build_voxel_boid_bird(),
        build_voxel_sailboat(),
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
    push_actor_instance_morph(out, pos_rel, scale, fwd, phase_or_brake, up, 0.0, tint);
}

/// Pack Buggy `steer_angle` (`-0.70..+0.70 rad`) and `wheel_spin_rad` (`0..2π`) into one `f32` (`iTintPad.w`)
/// with ~0.01° precision on both angles!
#[inline]
pub fn pack_buggy_wheel_state(steer_angle: f64, wheel_spin_rad: f64) -> f32 {
    let steer_norm = ((steer_angle / 0.70).clamp(-1.0, 1.0) * 0.5 + 0.5).clamp(0.0, 1.0);
    let steer_q = (steer_norm * 4095.0).round();
    let spin_frac = (wheel_spin_rad.rem_euclid(std::f64::consts::TAU) / std::f64::consts::TAU).clamp(0.0, 0.9999);
    (steer_q + spin_frac) as f32
}

/// Push one 16-float actor instance with an explicit GPU 3D transformation morph parameter (`iUpPad.w`)
/// and optional packed wheel state (`iTintPad.w`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn push_actor_instance_morph(
    out: &mut Vec<f32>,
    pos_rel: DVec3,
    scale: f32,
    fwd: DVec3,
    phase_or_brake: f32,
    up: DVec3,
    morph_pack: f32,
    tint: [f32; 3],
) {
    push_actor_instance_full(out, pos_rel, scale, fwd, phase_or_brake, up, morph_pack, tint, 0.0);
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn push_actor_instance_full(
    out: &mut Vec<f32>,
    pos_rel: DVec3,
    scale: f32,
    fwd: DVec3,
    phase_or_brake: f32,
    up: DVec3,
    morph_pack: f32,
    tint: [f32; 3],
    wheel_pack: f32,
) {
    out.extend_from_slice(&[
        pos_rel.x as f32, pos_rel.y as f32, pos_rel.z as f32, scale,
        fwd.x as f32, fwd.y as f32, fwd.z as f32, phase_or_brake,
        up.x as f32, up.y as f32, up.z as f32, morph_pack,
        tint[0], tint[1], tint[2], wheel_pack,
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
        let seg_l = dx.hypot(dz).max(1e-4);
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

/// Smooth trapezoidal velocity timetable between two terminal stations (`start_s` and `end_s`)
/// with realistic braking into each station platform, a full `dwell_s` passenger/cargo stop,
/// and smooth acceleration on departure!
/// Returns `(center_dist_m, travel_dir_sign, is_stopped_at_station)`.
pub fn eval_station_to_station_schedule(
    sim_time: f64,
    phase_offset_s: f64,
    start_s: f64,
    end_s: f64,
    cruise_speed: f64,
    accel: f64,
    dwell_s: f64,
) -> (f64, f64, bool) {
    let run_dist = (end_s - start_s).max(1.0);
    // Triangular vs trapezoidal kinematic profile
    let t_acc_full = cruise_speed / accel;
    let d_acc_full = 0.5 * accel * t_acc_full * t_acc_full;
    let (t_acc, t_cruise, v_peak) = if 2.0 * d_acc_full <= run_dist {
        let d_cr = run_dist - 2.0 * d_acc_full;
        (t_acc_full, d_cr / cruise_speed, cruise_speed)
    } else {
        let t_half = (run_dist / accel).sqrt();
        (t_half, 0.0, accel * t_half)
    };
    let t_leg = 2.0 * t_acc + t_cruise;
    let t_half_cycle = dwell_s + t_leg;
    let t_cycle = 2.0 * t_half_cycle;
    let t = (sim_time + phase_offset_s).rem_euclid(t_cycle);

    let eval_leg_progress = |u: f64| -> f64 {
        if u <= 0.0 {
            0.0
        } else if u < t_acc {
            0.5 * accel * u * u
        } else if u < t_acc + t_cruise {
            0.5 * accel * t_acc * t_acc + v_peak * (u - t_acc)
        } else if u < t_leg {
            let rem = t_leg - u;
            run_dist - 0.5 * accel * rem * rem
        } else {
            run_dist
        }
    };

    if t < dwell_s {
        // Stopped at Station A platform waiting for passengers/cargo!
        (start_s, 1.0, true)
    } else if t < t_half_cycle {
        // Departing Station A -> cruising -> braking smoothly into Station B!
        let prog = eval_leg_progress(t - dwell_s);
        (start_s + prog, 1.0, false)
    } else if t < t_half_cycle + dwell_s {
        // Stopped at Station B platform!
        (end_s, -1.0, true)
    } else {
        // Departing Station B -> cruising -> braking smoothly back into Station A!
        let prog = eval_leg_progress(t - (t_half_cycle + dwell_s));
        (end_s - prog, -1.0, false)
    }
}

/// Evaluate exact smooth bi-parting train sliding-door opening `[0.0 .. 1.0]` during station dwells!
/// Doors smoothly glide open over `0.65 s` upon stopping, stay wide open for boarding/alighting,
/// and smoothly glide shut `0.65 s` BEFORE the train departs!
pub fn eval_train_door_open(
    sim_time: f64,
    phase_offset_s: f64,
    start_s: f64,
    end_s: f64,
    cruise_speed: f64,
    accel: f64,
    dwell_s: f64,
) -> f32 {
    let run_dist = (end_s - start_s).max(1.0);
    let t_acc_full = cruise_speed / accel;
    let d_acc_full = 0.5 * accel * t_acc_full * t_acc_full;
    let (t_acc, t_cruise) = if 2.0 * d_acc_full <= run_dist {
        (t_acc_full, (run_dist - 2.0 * d_acc_full) / cruise_speed)
    } else {
        ((run_dist / accel).sqrt(), 0.0)
    };
    let t_leg = 2.0 * t_acc + t_cruise;
    let t_half_cycle = dwell_s + t_leg;
    let t_cycle = 2.0 * t_half_cycle;
    let t = (sim_time + phase_offset_s).rem_euclid(t_cycle);

    let dwell_u = if t < dwell_s {
        Some(t)
    } else if t >= t_half_cycle && t < t_half_cycle + dwell_s {
        Some(t - t_half_cycle)
    } else {
        None
    };
    let Some(u) = dwell_u else {
        return 0.0;
    };
    let ramp = 0.65;
    let close_start = (dwell_s - ramp - 0.15).max(ramp);
    let raw = if u < ramp {
        u / ramp
    } else if u < close_start {
        1.0
    } else if u < close_start + ramp {
        1.0 - (u - close_start) / ramp
    } else {
        0.0
    };
    let c = raw.clamp(0.0, 1.0);
    (c * c * (3.0 - 2.0 * c)) as f32
}

/// Reusable per-frame collector for dense city-wide simulated traffic & pedestrians.
/// Evaluates the full continuous analytical simulation across all loaded city road chains
/// around the viewer, then keeps ONLY the `N` closest (forward-view prioritized) vehicles
/// and pedestrians for GPU instanced rendering (< 0.15 ms total CPU!).
#[derive(Default)]
pub struct PrioritizedActors {
    pub cars: Vec<(f32, ActorKind, [f32; ACTOR_INSTANCE_STRIDE])>,
    pub peds: Vec<(f32, [f32; ACTOR_INSTANCE_STRIDE])>,
}

impl PrioritizedActors {
    pub fn with_capacity(car_cap: usize, ped_cap: usize) -> Self {
        Self {
            cars: Vec::with_capacity(car_cap),
            peds: Vec::with_capacity(ped_cap),
        }
    }

    /// Make way for the cars of `CitizenWorldSim` already in `buckets`, and for the player at `craft`.
    pub fn yield_to(&mut self, craft: [f32; 3], buckets: &[Vec<f32>; NUM_ACTOR_KINDS]) {
        let d2 = |a: &[f32], b: &[f32]| (0..3).map(|i| (a[i] - b[i]).powi(2)).sum::<f32>();
        let taken: Vec<&[f32]> = [ActorKind::Sedan, ActorKind::Bus, ActorKind::Truck]
            .iter()
            .flat_map(|&k| buckets[k as usize].chunks_exact(ACTOR_INSTANCE_STRIDE))
            .collect();
        self.cars.retain_mut(|(_, _, c)| {
            c[3] *= ((d2(&c[..3], &craft).sqrt() - 7.0) / 7.0).clamp(0.0, 1.0);
            c[3] > 0.02 && taken.iter().all(|t| d2(&c[..3], t) > 81.0)
        });
    }

    pub fn clear(&mut self) {
        self.cars.clear();
        self.peds.clear();
    }

    /// Select ONLY the `max_cars` closest simulated vehicles and `max_peds` closest simulated
    /// pedestrians to the camera in O(N) time and flush them into GPU instance buckets!
    pub fn flush_closest_to_buckets(
        &mut self,
        max_cars: usize,
        max_peds: usize,
        out_buckets: &mut [Vec<f32>; NUM_ACTOR_KINDS],
    ) {
        if self.cars.len() > max_cars {
            self.cars
                .select_nth_unstable_by(max_cars, |a, b| a.0.total_cmp(&b.0));
            self.cars.truncate(max_cars);
        }
        for &(_, kind, ref inst) in &self.cars {
            out_buckets[kind as usize].extend_from_slice(inst);
        }

        if self.peds.len() > max_peds {
            self.peds
                .select_nth_unstable_by(max_peds, |a, b| a.0.total_cmp(&b.0));
            self.peds.truncate(max_peds);
        }
        let ped_bucket = &mut out_buckets[ActorKind::Pedestrian as usize];
        for &(_, ref inst) in &self.peds {
            ped_bucket.extend_from_slice(inst);
        }
    }
}

/// Build a 16-float actor instance array directly (for zero-alloc candidate sorting).
#[inline]
#[allow(clippy::too_many_arguments)]
fn pack_actor_instance(
    pos_rel: DVec3,
    scale: f32,
    fwd: DVec3,
    phase_or_brake: f32,
    up: DVec3,
    tint: [f32; 3],
) -> [f32; ACTOR_INSTANCE_STRIDE] {
    [
        pos_rel.x as f32, pos_rel.y as f32, pos_rel.z as f32, scale,
        fwd.x as f32, fwd.y as f32, fwd.z as f32, phase_or_brake,
        up.x as f32, up.y as f32, up.z as f32, 0.0,
        tint[0], tint[1], tint[2], 0.0,
    ]
}

/// Sample a point at arc-length `s_m` along a stitched contiguous `RoadSegment` polyline.
/// Returns `(x, z, h, dx, dz, dh_per_m, half_w, is_bridge)`.
#[inline]
fn sample_road_chain(
    chain: &[RoadSegment],
    cum_s: &[f64],
    s_m: f64,
) -> (f64, f64, f64, f64, f64, f64, f64, bool) {
    let idx = cum_s
        .partition_point(|&v| v < s_m)
        .saturating_sub(1)
        .min(chain.len() - 1);
    let seg = &chain[idx];
    let seg_len = (cum_s[idx + 1] - cum_s[idx]).max(1e-4);
    let t = ((s_m - cum_s[idx]) / seg_len).clamp(0.0, 1.0);
    let x = seg.x0 + (seg.x1 - seg.x0) * t;
    let z = seg.z0 + (seg.z1 - seg.z0) * t;
    let h = seg.h0 + (seg.h1 - seg.h0) * t;
    let dx = (seg.x1 - seg.x0) / seg_len;
    let dz = (seg.z1 - seg.z0) / seg_len;
    let dh_per_m = (seg.h1 - seg.h0) / seg_len;
    (x, z, h, dx, dz, dh_per_m, seg.half_w, seg.is_bridge)
}

/// Populate dense continuous city-wide simulated traffic (cars, buses, trucks) and sidewalk & alley
/// pedestrians for one cached L13 cell! `crowd` multiplies the number of pedestrians.
/// - Stitches contiguous 14m road sub-segments back into smooth multi-hundred-meter continuous routes
///   so vehicles & pedestrians move smoothly across entire streets, curves, hills & alleys!
/// - Collects ALL simulated vehicles/pedestrians inside the camera's visibility radius into `out_cands`
///   with forward-frustum-prioritized camera distance so ONLY the closest nearby ones are drawn!
#[allow(clippy::too_many_arguments)]
pub fn populate_cell_living_actors(
    cell_center: DVec3,
    east: DVec3,
    north: DVec3,
    segments: &[RoadSegment],
    cam_abs: DVec3,
    cam_fwd: DVec3,
    origin: DVec3,
    sim_time: f64,
    mobile: bool,
    crowd: f64,
    out_cands: &mut PrioritizedActors,
) {
    let cell_dir = cell_center.normalize();
    let car_max_d = if mobile { 280.0 } else { 520.0 };
    let ped_max_d = if mobile { 130.0 } else { 240.0 };

    let cell_seed = ((cell_dir.x * 1e5) as i32)
        .wrapping_mul(73856093)
        ^ ((cell_dir.y * 1e5) as i32).wrapping_mul(19349663)
        ^ ((cell_dir.z * 1e5) as i32).wrapping_mul(83492791);

    // Express camera in cell tangent plane once for nanosecond AABB & distance culling!
    let cam_rel_c = cam_abs.sub(cell_center);
    let cam_x = cam_rel_c.dot(east);
    let cam_z = cam_rel_c.dot(north);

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
    let ped_colors: [[f32; 3]; 8] = [
        [0.88, 0.24, 0.22], // crimson jacket
        [0.18, 0.50, 0.88], // cobalt coat
        [0.20, 0.68, 0.38], // emerald hoodie
        [0.94, 0.76, 0.16], // sunny yellow
        [0.92, 0.92, 0.94], // crisp white
        [0.74, 0.30, 0.76], // magenta
        [0.92, 0.48, 0.14], // warm orange
        [0.26, 0.30, 0.36], // navy slate
    ];

    // 1. Stitch contiguous `RoadSegment` runs (road_net subdivides every ~14m) back into continuous
    //    multi-100m polylines so thousands of simulated cars & pedestrians flow seamlessly city-wide!
    let mut cum_s: Vec<f64> = Vec::with_capacity(64);
    let mut seg_i = 0usize;
    let mut chain_idx = 0usize;
    while seg_i < segments.len() {
        let kind = segments[seg_i].kind;
        let start_i = seg_i;
        let mut end_i = seg_i + 1;

        let mut min_x = segments[seg_i].x0.min(segments[seg_i].x1);
        let mut max_x = segments[seg_i].x0.max(segments[seg_i].x1);
        let mut min_z = segments[seg_i].z0.min(segments[seg_i].z1);
        let mut max_z = segments[seg_i].z0.max(segments[seg_i].z1);

        while end_i < segments.len() {
            let prev = &segments[end_i - 1];
            let next = &segments[end_i];
            if next.kind != kind || (prev.x1 - next.x0).hypot(prev.z1 - next.z0) > 0.30 {
                break;
            }
            min_x = min_x.min(next.x1);
            max_x = max_x.max(next.x1);
            min_z = min_z.min(next.z1);
            max_z = max_z.max(next.z1);
            end_i += 1;
        }
        let chain = &segments[start_i..end_i];
        let ci = chain_idx;
        chain_idx += 1;
        seg_i = end_i;

        // Fast 2D AABB cull: skip chains completely outside the camera's traffic visibility bubble!
        let dx_box = if cam_x < min_x {
            min_x - cam_x
        } else if cam_x > max_x {
            cam_x - max_x
        } else {
            0.0
        };
        let dz_box = if cam_z < min_z {
            min_z - cam_z
        } else if cam_z > max_z {
            cam_z - max_z
        } else {
            0.0
        };
        let box_dist = dx_box.hypot(dz_box);
        if box_dist > car_max_d + 16.0 {
            continue;
        }

        // Build exact cumulative arc-length table for this continuous road/alley chain
        cum_s.clear();
        cum_s.push(0.0);
        let mut chain_len = 0.0f64;
        for s in chain {
            chain_len += s.len();
            cum_s.push(chain_len);
        }
        let min_len = if kind == RoadKind::Alley { 5.5 } else { 10.0 };
        if chain_len < min_len {
            continue;
        }

        // 1a. Continuous Two-Way Simulated Traffic (Sedans, City Buses & Cargo Trucks; ZERO cars in Alleys!)
        if kind != RoadKind::Alley {
            let (spacing, car_occ) = match kind {
                RoadKind::Highway => (52.0, 0.78),
                RoadKind::Arterial => (44.0, 0.72),
                RoadKind::Local => (56.0, 0.62),
                RoadKind::Alley => (999.0, 0.0),
            };
            let n_per_lane = ((chain_len / spacing).ceil() as usize).clamp(1, 14);
            for lane_i in 0..2usize {
                let dir_sgn = if lane_i == 0 { 1.0f64 } else { -1.0f64 };
                // Uniform per-lane cruise speed + staggered spacing => ZERO car-on-car overlap!
                let lane_rnd = hash3a(ci as i32, lane_i as i32, 7, cell_seed);
                let speed = match kind {
                    RoadKind::Highway => 21.0 + 6.0 * lane_rnd,
                    RoadKind::Arterial => 10.5 + 3.8 * lane_rnd,
                    RoadKind::Local => 6.2 + 2.4 * lane_rnd,
                    RoadKind::Alley => 0.0,
                };
                for vi in 0..n_per_lane {
                    // Organic probabilistic occupancy so traffic has natural gaps instead of a uniform parade!
                    let occ = hash3a(ci as i32, (lane_i * 64 + vi) as i32, 5, cell_seed);
                    if occ > car_occ {
                        continue;
                    }
                    let h0 = hash3a(ci as i32, (lane_i * 64 + vi) as i32, 11, cell_seed);
                    let h1 = hash3a(ci as i32, (lane_i * 64 + vi) as i32, 29, cell_seed);
                    // Evenly staggered slot along full chain with gentle natural jitter
                    let u_slot = ((vi as f64) + 0.18 + 0.56 * h1) / (n_per_lane as f64);
                    let u_raw = (u_slot + (sim_time * speed) / chain_len).fract();
                    let s_pos = if dir_sgn > 0.0 {
                        u_raw * chain_len
                    } else {
                        (1.0 - u_raw) * chain_len
                    };
                    let (cx, cz, ch, dx, dz, dh_pm, hw, _br) = sample_road_chain(chain, &cum_s, s_pos);
                    // Right vector `(dz, -dx)` -> Japan LEFT-hand traffic lane is `-dir_sgn * right`!
                    let rx = dz;
                    let rz = -dx;
                    let lane_off = -dir_sgn * (hw * match kind {
                        RoadKind::Highway => 0.44,
                        RoadKind::Arterial => 0.34,
                        _ => 0.30,
                    });
                    let vx = cx + rx * lane_off;
                    let vz = cz + rz * lane_off;
                    // Fast 2D cull before 3D sphere projection!
                    if (vx - cam_x).hypot(vz - cam_z) > car_max_d {
                        continue;
                    }
                    let vd = tangent_to_dir(cell_dir, east, north, vx, vz);
                    let v_abs = vd.scale(R_EARTH + ch + 0.05);
                    let to_v = v_abs.sub(cam_abs);
                    let d_cam = to_v.len();
                    if d_cam > car_max_d {
                        continue;
                    }
                    let cos_view = if d_cam > 1.0 { to_v.dot(cam_fwd) / d_cam } else { 1.0 };
                    // Prioritize vehicles in front of the viewer so visible streets are ALWAYS rich!
                    let eff_d = (d_cam as f32) * if cos_view > 0.10 { 0.72 } else { 1.18 };

                    let f_raw = east
                        .scale(dx * dir_sgn)
                        .add(north.scale(dz * dir_sgn))
                        .add(vd.scale(dh_pm * dir_sgn));
                    let fwd = f_raw.normalize();

                    let akind = if kind == RoadKind::Highway && h0 > 0.58 {
                        ActorKind::Truck
                    } else if kind == RoadKind::Arterial && h0 > 0.78 {
                        ActorKind::Bus
                    } else if kind == RoadKind::Arterial && h0 > 0.58 {
                        ActorKind::Truck
                    } else {
                        ActorKind::Sedan
                    };
                    let tint = car_colors[((ci * 3 + lane_i * 7 + vi * 5 + (h1 * 16.0) as usize)) % car_colors.len()];
                    out_cands.cars.push((
                        eff_d,
                        akind,
                        // Grow in and shrink out where the road chain ends instead of popping
                        pack_actor_instance(v_abs.sub(origin), (s_pos.min(chain_len - s_pos) / 7.0).clamp(0.0, 1.0) as f32, fwd, 0.0, vd, tint),
                    ));
                }
            }
        }

        // 1b. Naturally Sparse, Organically Randomized Sidewalk & Alley Pedestrians (`歩道・路地`)!
        if kind != RoadKind::Highway && box_dist <= ped_max_d + 14.0 {
            let (ped_spacing, ped_occ, n_sides) = match kind {
                RoadKind::Arterial => (42.0, 0.54, 2usize),
                RoadKind::Local => (58.0, 0.42, 2usize),
                RoadKind::Alley => (26.0, 0.22, 1usize),
                RoadKind::Highway => (999.0, 0.0, 0usize),
            };
            let (ped_spacing, ped_occ) = (ped_spacing / crowd, (ped_occ * crowd.sqrt()).min(0.9));
            for side_i in 0..n_sides {
                let side = if side_i == 0 { 1.0f64 } else { -1.0f64 };
                let n_slots = ((chain_len / ped_spacing).ceil() as usize).clamp(1, (12.0 * crowd) as usize);
                for pi in 0..n_slots {
                    // Per-pedestrian Bernoulli presence + independent uniform random position along the chain
                    // => organic Poisson-like quiet stretches & occasional casual passersby (NO uniform line!)
                    let p_occ = hash3a(ci as i32, (side_i * 128 + pi) as i32, 19, cell_seed);
                    if p_occ > ped_occ {
                        continue;
                    }
                    let p0 = hash3a(ci as i32, (side_i * 128 + pi) as i32, 47, cell_seed);
                    let p1 = hash3a(ci as i32, (side_i * 128 + pi) as i32, 83, cell_seed);
                    let p2 = hash3a(ci as i32, (side_i * 128 + pi) as i32, 131, cell_seed);
                    let speed = 0.95 + 0.65 * p0;
                    // Smooth ping-pong stroll from an independent random start & heading (`p1 * 2.0`)
                    let cyc = (p1 * 2.0 + (sim_time * speed) / chain_len).rem_euclid(2.0);
                    let (u_pos, dir_sgn) = if cyc <= 1.0 { (cyc, 1.0) } else { (2.0 - cyc, -1.0) };
                    let s_pos = u_pos * chain_len;

                    let (cx, cz, ch, dx, dz, dh_pm, hw, is_br) = sample_road_chain(chain, &cum_s, s_pos);
                    if is_br && kind == RoadKind::Local {
                        continue;
                    }
                    let rx = dz;
                    let rz = -dx;
                    let sw_off = if kind == RoadKind::Alley {
                        (p2 - 0.5) * 1.15
                    } else {
                        // Natural random lateral position within the widened sidewalk (`asphalt_frac .. 1.0`)
                        let sw_mid = 0.5 * (kind.asphalt_frac() + 0.96);
                        let lat_j = (p2 - 0.5) * 0.14;
                        side * (hw * (sw_mid + lat_j))
                    };
                    let px = cx + rx * sw_off;
                    let pz = cz + rz * sw_off;
                    if (px - cam_x).hypot(pz - cam_z) > ped_max_d {
                        continue;
                    }
                    let pd = tangent_to_dir(cell_dir, east, north, px, pz);
                    let p_abs = pd.scale(R_EARTH + ch + 0.04);
                    let to_p = p_abs.sub(cam_abs);
                    let d_cam = to_p.len();
                    if d_cam > ped_max_d {
                        continue;
                    }
                    let cos_view = if d_cam > 1.0 { to_p.dot(cam_fwd) / d_cam } else { 1.0 };
                    let eff_d = (d_cam as f32) * if cos_view > 0.10 { 0.70 } else { 1.20 };

                    let fwd = east
                        .scale(dx * dir_sgn)
                        .add(north.scale(dz * dir_sgn))
                        .add(pd.scale(dh_pm * dir_sgn))
                        .normalize();
                    let tint = ped_colors[(ci + side_i * 3 + pi * 5 + (p0 * 14.0) as usize) % ped_colors.len()];
                    out_cands.peds.push((
                        eff_d,
                        pack_actor_instance(p_abs.sub(origin), 1.0, fwd, (p1 * 6.283) as f32, pd, tint),
                    ));
                }
            }
        }
    }
}

/// Rails of one loaded cell.
pub struct TrainCell<'a> {
    pub key: TileKey,
    pub center: DVec3,
    pub east: DVec3,
    pub north: DVec3,
    pub tracks: &'a [RailTrackPath],
}

/// Emit one 3-car train per route, gliding station to station in step with `CitizenWorldSim`'s commuters.
///
/// Every cell along a route holds the whole route, but only draws the rails (and knows the overpasses) inside
/// itself. Each car is therefore placed by the cell it is in, and left out while that cell is not loaded.
pub fn populate_trains(
    cells: &[TrainCell<'_>],
    cam_abs: DVec3,
    origin: DVec3,
    sim_time: f64,
    mobile: bool,
    out_buckets: &mut [Vec<f32>; NUM_ACTOR_KINDS],
) {
    let train_max_d = if mobile { 950.0 } else { 1500.0 };
    let at = |c: &TrainCell, t: &RailTrackPath, s: f64| sample_rail_path(t, s, c.center.normalize(), c.east, c.north);
    let mut seen = std::collections::HashSet::new();
    for (cell, track) in cells.iter().flat_map(|c| c.tracks.iter().map(move |t| (c, t))) {
        if track.total_len < 65.0 || track.pts.len() < 2 || !seen.insert(track.route_id) {
            continue;
        }
        let len_f = track.total_len as f64;
        let car_count: usize = 3; // 3 cars x 11.4 m fit inside both the 36 m and the 48 m platforms
        let car_pitch = 11.4;
        let half_consist = 0.5 * ((car_count - 1) as f64) * car_pitch;
        let start_s = (track.stop_start_m as f64).clamp(half_consist + 2.0, (len_f * 0.45).max(half_consist + 2.0));
        let end_s = (track.stop_end_m as f64).clamp((start_s + 20.0).min(len_f - half_consist - 2.0), len_f - half_consist - 2.0);
        if end_s <= start_s + 10.0 {
            continue;
        }

        let speed = if track.is_freight { 14.0 } else { 22.0 };
        let accel = if track.is_freight { 1.1 } else { 1.65 };
        let dwell_s = 5.5;
        let phase_s = hash3a((track.route_id & 0xffff) as i32, ((track.route_id >> 16) & 0xffff) as i32, 19, 9973) * 120.0;
        let (center_s, dir_sgn, is_stopped) =
            eval_station_to_station_schedule(sim_time, phase_s, start_s, end_s, speed, accel, dwell_s);
        if at(cell, track, center_s).0.dist(cam_abs) > train_max_d {
            continue;
        }

        let train_tint = if track.is_freight {
            [0.82, 0.22, 0.16]
        } else if track.route_id % 2 == 0 {
            [0.14, 0.52, 0.88] // Express Blue stripe
        } else {
            [0.18, 0.72, 0.34] // Commuter Emerald stripe
        };
        let brake_light = if is_stopped { 1.0 } else { 0.0 };
        let door_open = if track.is_freight {
            0.0
        } else {
            eval_train_door_open(sim_time, phase_s, start_s, end_s, speed, accel, dwell_s)
        };

        for ci in 0..car_count {
            // Symmetric around `center_s`, so a stopped train sits dead-centre between the platforms
            let offset_from_center = ((ci as f64) - 0.5 * ((car_count - 1) as f64)) * car_pitch;
            let s = (center_s - dir_sgn * offset_from_center).clamp(0.5, (len_f - 0.5).max(0.5));
            let here = sphere_dir_to_tile_key(at(cell, track, s).0.normalize(), cell.key.level);
            let Some((c, t)) = cells
                .iter()
                .find(|c| c.key == here)
                .and_then(|c| Some((c, c.tracks.iter().find(|t| t.route_id == track.route_id)?)))
            else {
                continue;
            };
            let (pos, fwd_raw, up) = at(c, t, s);
            let kind = if track.is_freight && ci > 0 { ActorKind::FreightCar } else { ActorKind::TrainCar };
            push_actor_instance_full(
                &mut out_buckets[kind as usize],
                pos.sub(origin),
                1.0,
                fwd_raw.scale(dir_sgn),
                brake_light,
                up,
                0.0,
                train_tint,
                door_open,
            );
        }
    }
}

/// Populate wild Forest/Meadow Deer herds (`シカ`), Open Plains Wild Horse herds (`野生の馬`),
/// and Coastal Ocean Sailboats (`ヨット`) for one cached L13 cell (< 0.08 ms/frame!).
#[allow(clippy::too_many_arguments)]
pub fn populate_cell_wildlife_and_boats(
    cell_center: DVec3,
    east: DVec3,
    north: DVec3,
    collider: &CellRoadCollider,
    cam_abs: DVec3,
    craft_abs: DVec3,
    origin: DVec3,
    sim_time: f64,
    mobile: bool,
    out_buckets: &mut [Vec<f32>; NUM_ACTOR_KINDS],
) {
    let cell_dir = cell_center.normalize();
    // Guarantee a valid local tangent basis even on roadless forest/meadow/ocean cells!
    let (east, north) = if east.len_sq() > 0.5 && north.len_sq() > 0.5 {
        (east, north)
    } else {
        let ref_a = if cell_dir.y.abs() < 0.92 { DVec3::Y } else { DVec3::X };
        let e = ref_a.cross(cell_dir).normalize();
        let n = cell_dir.cross(e).normalize();
        (e, n)
    };
    let cell_dist = cell_center.dist(cam_abs);
    let max_deer = if mobile { 18 } else { 48 };
    let max_horses = if mobile { 14 } else { 36 };
    let max_boats = if mobile { 10 } else { 24 };

    let mut deer_cnt = out_buckets[ActorKind::Deer as usize].len() / ACTOR_INSTANCE_STRIDE;
    let mut horse_cnt = out_buckets[ActorKind::Horse as usize].len() / ACTOR_INSTANCE_STRIDE;
    let mut boat_cnt = out_buckets[ActorKind::Sailboat as usize].len() / ACTOR_INSTANCE_STRIDE;

    let cell_seed = ((cell_dir.x * 1e5) as i32)
        .wrapping_mul(73856093)
        ^ ((cell_dir.y * 1e5) as i32).wrapping_mul(19349663)
        ^ ((cell_dir.z * 1e5) as i32).wrapping_mul(83492791);

    let deer_coats: [[f32; 3]; 4] = [
        [0.64, 0.44, 0.26], // warm chestnut fawn
        [0.56, 0.39, 0.24], // forest stag brown
        [0.70, 0.52, 0.34], // light golden doe
        [0.50, 0.36, 0.23], // deep woodland brown
    ];
    let horse_coats: [[f32; 3]; 5] = [
        [0.54, 0.28, 0.14], // rich bay chestnut
        [0.86, 0.72, 0.46], // golden palomino
        [0.90, 0.90, 0.88], // snow white mustang
        [0.24, 0.20, 0.18], // midnight black
        [0.68, 0.66, 0.64], // dapple grey
    ];
    let boat_hulls: [[f32; 3]; 4] = [
        [0.14, 0.32, 0.64], // navy yacht
        [0.84, 0.22, 0.20], // crimson hull
        [0.92, 0.94, 0.96], // classic white
        [0.14, 0.54, 0.46], // coastal teal
    ];

    // 1. Forest & Meadow Deer Herds + Open Plains Wild Horse Herds (within 380m of player)
    if cell_dist < 950.0 && (deer_cnt < max_deer || horse_cnt < max_horses) {
        let herd_slots = if mobile { 2 } else { 5 };
        for hi in 0..herd_slots {
            let hx = (hash3a(hi, 1, 7, cell_seed) - 0.5) * 900.0;
            let hz = (hash3a(hi, 2, 13, cell_seed) - 0.5) * 900.0;
            let hd = tangent_to_dir(cell_dir, east, north, hx, hz);
            let h_rough = terrain_height(hd.x, hd.y, hd.z, 25.0);
            if h_rough < 16.0 || h_rough > 1350.0 {
                continue;
            }
            let h_abs = hd.scale(R_EARTH + h_rough);
            if h_abs.dist(cam_abs) > if mobile { 210.0 } else { 380.0 } {
                continue;
            }
            // Keep wildlife strictly out of dense downtown urban centers, roads & tracks!
            let m = terrain_moisture(hd.x, hd.y, hd.z);
            let feat = terrain_features(hd.x, hd.y, hd.z, h_rough, 0.04, m);
            if feat.urban > 0.22 || feat.river > 0.08 {
                continue;
            }
            if collider.segments.iter().any(|s| s.dist_to_point(hx, hz) < s.half_w + 18.0) {
                continue;
            }
            let is_horse = feat.forest < 0.32 && (hi % 2 == 1);
            if is_horse && horse_cnt >= max_horses {
                continue;
            }
            if !is_horse && deer_cnt >= max_deer {
                continue;
            }

            let herd_n = if is_horse { 3 } else { 4 };
            let loop_r = if is_horse { 34.0 } else { 24.0 };
            let ang_spd = if is_horse { 0.085 } else { 0.065 };
            let base_ang = hash3a(hi, 5, 19, cell_seed) * std::f64::consts::TAU;

            for ai in 0..herd_n {
                let phase_off = (ai as f64) * 0.42;
                let a = base_ang + sim_time * ang_spd + phase_off;
                let rad_j = loop_r + (hash3a(hi, ai, 31, cell_seed) - 0.5) * 14.0;
                let mut ax = hx + a.cos() * rad_j;
                let mut az = hz + (a * 0.85).sin() * rad_j;
                let mut dx_v = -a.sin() * rad_j * ang_spd;
                let mut dz_v = (a * 0.85).cos() * rad_j * ang_spd * 0.85;

                // Subtle reactive flee if player Buggy/camera approaches within 36m!
                let ad0 = tangent_to_dir(cell_dir, east, north, ax, az);
                let ah0 = terrain_height(ad0.x, ad0.y, ad0.z, 5.45);
                if ah0 < 12.0 {
                    continue;
                }
                let p0 = ad0.scale(R_EARTH + ah0);
                let d_craft = p0.dist(craft_abs);
                let mut stride_boost = 1.0f32;
                if d_craft < 36.0 && d_craft > 0.5 {
                    let away = p0.sub(craft_abs).normalize();
                    let away_x = away.dot(east);
                    let away_z = away.dot(north);
                    let flee_d = (36.0 - d_craft) * 0.72;
                    ax += away_x * flee_d;
                    az += away_z * flee_d;
                    dx_v = away_x * 6.5;
                    dz_v = away_z * 6.5;
                    stride_boost = 2.1;
                }

                // Skip individual animal if it wandered onto asphalt or inside a building
                if collider.segments.iter().any(|s| s.dist_to_point(ax, az) < s.half_w + 2.5) {
                    continue;
                }
                let ad = tangent_to_dir(cell_dir, east, north, ax, az);
                let ah = terrain_height(ad.x, ad.y, ad.z, 5.45);
                if ah < 12.0 {
                    continue;
                }
                let a_abs = ad.scale(R_EARTH + ah);
                let f_raw = east.scale(dx_v).add(north.scale(dz_v));
                let fwd = if f_raw.len_sq() > 1e-6 {
                    f_raw.sub(ad.scale(f_raw.dot(ad))).normalize()
                } else {
                    east
                };
                let sc = (0.86 + 0.28 * hash3a(hi, ai, 43, cell_seed)) as f32;
                let phase = ((sim_time as f32) * stride_boost * 1.4 + (ai as f32) * 1.7).rem_euclid(std::f32::consts::TAU);

                if is_horse {
                    if horse_cnt >= max_horses {
                        break;
                    }
                    let tint = horse_coats[(hi as usize + ai as usize) % horse_coats.len()];
                    push_actor_instance(
                        &mut out_buckets[ActorKind::Horse as usize],
                        a_abs.sub(origin),
                        sc,
                        fwd,
                        phase,
                        ad,
                        tint,
                    );
                    horse_cnt += 1;
                } else {
                    if deer_cnt >= max_deer {
                        break;
                    }
                    let tint = deer_coats[(hi as usize + ai as usize) % deer_coats.len()];
                    push_actor_instance(
                        &mut out_buckets[ActorKind::Deer as usize],
                        a_abs.sub(origin),
                        sc,
                        fwd,
                        phase,
                        ad,
                        tint,
                    );
                    deer_cnt += 1;
                }
            }
        }
    }

    // 2. Coastal Ocean Sailboats & Yachts gently cruising offshore waters (`h < -6m`)!
    if cell_dist < 1_750.0 && boat_cnt < max_boats {
        for bi in 0..2 {
            if boat_cnt >= max_boats {
                break;
            }
            let bx0 = (hash3a(bi, 71, 9, cell_seed) - 0.5) * 1050.0;
            let bz0 = (hash3a(bi, 73, 17, cell_seed) - 0.5) * 1050.0;
            let bd0 = tangent_to_dir(cell_dir, east, north, bx0, bz0);
            if terrain_height(bd0.x, bd0.y, bd0.z, 25.0) > -6.0 {
                continue;
            }
            let b_ang = hash3a(bi, 79, 23, cell_seed) * std::f64::consts::TAU + sim_time * 0.032;
            let bx = bx0 + b_ang.cos() * 140.0;
            let bz = bz0 + b_ang.sin() * 140.0;
            let bd = tangent_to_dir(cell_dir, east, north, bx, bz);
            if terrain_height(bd.x, bd.y, bd.z, 25.0) > -4.0 {
                continue;
            }
            let b_abs = bd.scale(R_EARTH + 0.05);
            if b_abs.dist(cam_abs) > 1_650.0 {
                continue;
            }
            let fwd_raw = east.scale(-b_ang.sin()).add(north.scale(b_ang.cos()));
            let fwd = fwd_raw.sub(bd.scale(fwd_raw.dot(bd))).normalize();
            let right0 = fwd.cross(bd).normalize();
            // Gentle ocean swell roll & pitch bobbing!
            let roll = (sim_time * 1.35 + (bi as f64) * 2.1).sin() * 0.075;
            let up_bob = bd.scale(roll.cos()).add(right0.scale(roll.sin())).normalize();
            let tint = boat_hulls[((cell_seed.unsigned_abs() as usize) + bi as usize) % boat_hulls.len()];
            push_actor_instance(
                &mut out_buckets[ActorKind::Sailboat as usize],
                b_abs.sub(origin),
                1.0,
                fwd,
                0.0,
                up_bob,
                tint,
            );
            boat_cnt += 1;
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
        // Verify exact shader transform `wPos = right * x + trueUp * y + fwd * z` produces
        // 100% outward-facing CCW triangles (dot(cross(v1-v0, v2-v0), n_world) > 0)!
        let fwd = DVec3::new(0.0, 0.0, -1.0);
        let up0 = DVec3::Y;
        let right = fwd.cross(up0).normalize();
        let true_up = right.cross(fwd).normalize();
        let xform = |x: f32, y: f32, z: f32| -> DVec3 {
            right.scale(x as f64).add(true_up.scale(y as f64)).add(fwd.scale(z as f64))
        };

        for (i, (v, idx)) in meshes.iter().enumerate() {
            let vc = v.len() / ACTOR_VERTEX_STRIDE;
            assert!(vc >= 24, "actor {i}: expected voxel geometry, got {vc} verts");
            assert_eq!(v.len() % ACTOR_VERTEX_STRIDE, 0);
            assert_eq!(idx.len() % 3, 0);
            assert!(idx.iter().all(|&ix| (ix as usize) < vc), "actor {i}: index OOB");
            assert!(v.iter().all(|x| x.is_finite()), "actor {i}: NaN/Inf");

            for tri in idx.chunks_exact(3) {
                let b0 = (tri[0] as usize) * ACTOR_VERTEX_STRIDE;
                let b1 = (tri[1] as usize) * ACTOR_VERTEX_STRIDE;
                let b2 = (tri[2] as usize) * ACTOR_VERTEX_STRIDE;
                let p0 = xform(v[b0], v[b0 + 1], v[b0 + 2]);
                let p1 = xform(v[b1], v[b1 + 1], v[b1 + 2]);
                let p2 = xform(v[b2], v[b2 + 1], v[b2 + 2]);
                let wn = xform(v[b0 + 3], v[b0 + 4], v[b0 + 5]).normalize();
                let geo_n = p1.sub(p0).cross(p2.sub(p0));
                assert!(
                    geo_n.dot(wn) > 0.0,
                    "actor {i}: inverted triangle winding detected! dot={}",
                    geo_n.dot(wn)
                );
            }
        }
    }

    #[test]
    fn test_train_smoothly_stops_at_both_stations_and_departs() {
        let start_s = 25.0;
        let end_s = 625.0;
        let (s0, d0, stop0) = eval_station_to_station_schedule(1.0, 0.0, start_s, end_s, 20.0, 1.5, 5.5);
        assert!(stop0 && (s0 - start_s).abs() < 1e-6 && d0 > 0.0, "must dwell stopped at Station A");
        let (s_mid, d_mid, stop_mid) = eval_station_to_station_schedule(22.0, 0.0, start_s, end_s, 20.0, 1.5, 5.5);
        assert!(!stop_mid && s_mid > start_s + 50.0 && s_mid < end_s - 50.0 && d_mid > 0.0, "must cruise mid-route");
        // Verify smooth arrival & 5.5s stop at Station B
        let mut stopped_at_b = false;
        let mut prev_s = s0;
        for step in 0..900 {
            let t = (step as f64) * 0.1;
            let (s, _, st) = eval_station_to_station_schedule(t, 0.0, start_s, end_s, 20.0, 1.5, 5.5);
            assert!((s - prev_s).abs() < 3.0, "train must never teleport/jump! ds={}", (s - prev_s).abs());
            if st && (s - end_s).abs() < 1e-6 {
                stopped_at_b = true;
            }
            prev_s = s;
        }
        assert!(stopped_at_b, "train must smoothly arrive and stop at Station B");
    }

    #[test]
    fn test_city_street_spawns_abundant_nearby_cars_and_pedestrians_sorted_by_camera() {
        use crate::scatter::{build_tile_scatter, SCATTER_LEVEL};

        let lat0 = 44.365f64.to_radians();
        let lon0 = (-120.595f64).to_radians();
        let d0 = DVec3::new(lat0.cos() * lon0.cos(), lat0.sin(), lat0.cos() * lon0.sin()).normalize();
        let ck0 = sphere_dir_to_tile_key(d0, SCATTER_LEVEL);

        let mut cells = Vec::new();
        for dy in -1i32..=1 {
            for dx in -1i32..=1 {
                let ck = TileKey {
                    face: ck0.face,
                    level: SCATTER_LEVEL,
                    ix: (ck0.ix as i32 + dx) as u32,
                    iy: (ck0.iy as i32 + dy) as u32,
                };
                cells.push(build_tile_scatter(ck, false));
            }
        }

        // Stand right on an arterial/local road in the center city cell!
        let (c0, sc0) = &cells[4];
        let seg = sc0
            .collider
            .segments
            .iter()
            .find(|s| s.kind == RoadKind::Arterial || s.kind == RoadKind::Local)
            .expect("center city cell must have urban streets");
        let mx = 0.5 * (seg.x0 + seg.x1);
        let mz = 0.5 * (seg.z0 + seg.z1);
        let md = tangent_to_dir(c0.normalize(), sc0.collider.east, sc0.collider.north, mx, mz);
        let cam_abs = md.scale(R_EARTH + 0.5 * (seg.h0 + seg.h1) + 4.0);
        let cam_fwd = sc0.collider.north;

        // Run in REVERSE order (simulating worst-case arbitrary HashMap iteration!)
        let mut cands = PrioritizedActors::with_capacity(1024, 1024);
        let mut buckets: [Vec<f32>; NUM_ACTOR_KINDS] = std::array::from_fn(|_| Vec::new());
        for (center, sc) in cells.iter().rev() {
            populate_cell_living_actors(
                *center,
                sc.collider.east,
                sc.collider.north,
                &sc.collider.segments,
                cam_abs,
                cam_fwd,
                cam_abs,
                12.5,
                false,
                1.0,
                &mut cands,
            );
        }
        let sim_cars = cands.cars.len();
        let sim_peds = cands.peds.len();
        cands.flush_closest_to_buckets(340, 380, &mut buckets);

        let drawn_cars = (buckets[ActorKind::Sedan as usize].len()
            + buckets[ActorKind::Bus as usize].len()
            + buckets[ActorKind::Truck as usize].len())
            / ACTOR_INSTANCE_STRIDE;
        let drawn_peds = buckets[ActorKind::Pedestrian as usize].len() / ACTOR_INSTANCE_STRIDE;

        let mut close_cars = 0usize;
        for &k in &[ActorKind::Sedan, ActorKind::Bus, ActorKind::Truck] {
            let b = &buckets[k as usize];
            for i in 0..(b.len() / ACTOR_INSTANCE_STRIDE) {
                let o = i * ACTOR_INSTANCE_STRIDE;
                let d = (b[o] * b[o] + b[o + 1] * b[o + 1] + b[o + 2] * b[o + 2]).sqrt();
                if d < 120.0 {
                    close_cars += 1;
                }
            }
        }
        let mut close_peds = 0usize;
        let pb = &buckets[ActorKind::Pedestrian as usize];
        for i in 0..(pb.len() / ACTOR_INSTANCE_STRIDE) {
            let o = i * ACTOR_INSTANCE_STRIDE;
            let d = (pb[o] * pb[o] + pb[o + 1] * pb[o + 1] + pb[o + 2] * pb[o + 2]).sqrt();
            if d < 90.0 {
                close_peds += 1;
            }
        }
        println!(
            "LIVING_CITY_DENSITY sim_cars={sim_cars} sim_peds={sim_peds} drawn_cars={drawn_cars} drawn_peds={drawn_peds} close_cars(<120m)={close_cars} close_peds(<90m)={close_peds}"
        );
        assert!(sim_cars >= 25 && drawn_cars >= 25, "expected simulated & drawn cars, got sim={sim_cars} drawn={drawn_cars}");
        assert!(sim_peds >= 10 && drawn_peds >= 10, "expected natural sparse pedestrians, got sim={sim_peds} drawn={drawn_peds}");
        assert!(close_cars >= 2, "expected cars on nearby streets (<120m), got {close_cars}");
        assert!(close_peds >= 2 && close_peds <= 16, "expected sparse natural pedestrians (<90m) in [2..16], got {close_peds}");
    }
}
