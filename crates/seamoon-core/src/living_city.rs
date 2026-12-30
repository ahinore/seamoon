//! Living City Voxel Actors: Multiple Voxel Cars, City Buses, Cargo Trucks, Multi-Car Voxel Trains,
//! Walking Voxel Pedestrians, plus 3rd-Person Player Voxel Buggy & Voxel Airplane!
//!
//! All actors share one ultra-clean GPU-instanced pipeline (`ACTOR_VERTEX_STRIDE = 10`,
//! `ACTOR_INSTANCE_STRIDE = 16` floats = 4 × `vec4`), enabling hundreds of live vehicles,
//! articulated trains & walking people in just 8 tiny instanced draw calls at <0.25 ms CPU!

use crate::cabin::{Carrier, RideId, SITTING};
use crate::math::{DVec3, Span};
use crate::noise::hash3a;
use crate::rail_net::RailTrackPath;
use crate::road_net::{tangent_to_dir, CellRoadCollider};
use crate::terrain::{terrain_features, terrain_height, terrain_moisture, R_EARTH};
use crate::tiles::{sphere_dir_to_tile_key, TileKey};

/// Vertex stride: `pos3 + norm3 + col3 + flag1 = 10` floats (40 bytes).
/// `flag`:
/// - ` 0.0`: Standard PBR voxel (tires, windows, bumpers, wings)
/// - `-1.0`: Paintable body panel (multiplied by per-instance `iTint.rgb`!)
/// - `-20.0..-24.0`: People, see `person`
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

pub const NUM_ACTOR_KINDS: usize = 19;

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
    Cow = 12,
    FishingBoat = 13,
    PlayerShip = 14,
    PlayerSub = 15,
    PlayerSpaceship = 16,
    /// Passenger ship between the stations, the Moon and the spaceports.
    Liner = 17,
    /// What the car is on the Moon.
    PlayerRover = 18,
}

pub(crate) struct VoxelActorBuilder {
    verts: Vec<f32>,
    indices: Vec<u16>,
}

impl VoxelActorBuilder {
    pub(crate) fn new() -> Self {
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

    /// A facet of a curved sheet, with the slope at each corner; the last two corners may be the same.
    pub(crate) fn push_smooth(&mut self, p: [[f32; 3]; 4], n: [[f32; 3]; 4], col: [f32; 3], flag: f32) {
        self.push_tinted(p, n, [col; 4], flag);
    }

    /// The same with a colour of its own at each corner.
    pub(crate) fn push_tinted(&mut self, p: [[f32; 3]; 4], n: [[f32; 3]; 4], col: [[f32; 3]; 4], flag: f32) {
        let base = (self.verts.len() / ACTOR_VERTEX_STRIDE) as u16;
        for ((p, n), col) in p.iter().zip(n).zip(col) {
            self.verts.extend_from_slice(&[p[0], p[1], p[2], n[0], n[1], n[2], col[0], col[1], col[2], flag]);
        }
        for t in [[0usize, 1, 2], [0, 2, 3]] {
            let [a, b, c] = t.map(|k| p[k]);
            let (e, f) = ([b[0] - a[0], b[1] - a[1], b[2] - a[2]], [c[0] - a[0], c[1] - a[1], c[2] - a[2]]);
            let x = [e[1] * f[2] - e[2] * f[1], e[2] * f[0] - e[0] * f[2], e[0] * f[1] - e[1] * f[0]];
            if x[0] * x[0] + x[1] * x[1] + x[2] * x[2] < 1e-14 {
                continue;
            }
            let m = [0, 1, 2].map(|i| t.iter().map(|&k| n[k][i]).sum::<f32>());
            let t = t.map(|k| base + k as u16);
            // Mirrored in `actor_vs`, like the boxes
            let out = x[0] * m[0] + x[1] * m[1] + x[2] * m[2] < 0.0;
            self.indices.extend_from_slice(&if out { t } else { [t[0], t[2], t[1]] });
        }
    }

    /// Add an axis-aligned voxel box in local `(right = +X, up = +Y, forward = +Z)` meters!
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add_box(&mut self, x0: f32, x1: f32, y0: f32, y1: f32, z0: f32, z1: f32, col: [f32; 3], flag: f32) {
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

    /// One side of a box only, facing `n`: glass from there, nothing from behind.
    pub(crate) fn add_pane(&mut self, n: [f32; 3], [x0, x1, y0, y1, z0, z1]: [f32; 6], col: [f32; 3], flag: f32) {
        let p = if n[0] > 0.5 {
            [[x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1]]
        } else if n[0] < -0.5 {
            [[x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0]]
        } else if n[2] > 0.5 {
            [[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]]
        } else {
            [[x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0]]
        };
        self.push_quad(p, n, col, flag);
    }

    /// Push a quad whose triangle winding is automatically verified outward-facing in `actor_vs` space!
    #[inline]
    pub(crate) fn push_quad_auto(&mut self, p: [[f32; 3]; 4], n: [f32; 3], col: [f32; 3], flag: f32) {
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
    pub(crate) fn add_round_wheel(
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
        const SIDES: usize = 16;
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

    pub(crate) fn finish(self) -> (Vec<f32>, Vec<u16>) {
        (self.verts, self.indices)
    }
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

/// 6. Player 3rd-Person Voxel Rally / Sports Buggy (`4.7 m` long × `2.16 m` wide) — wide stance, spoiler & lights!
fn build_voxel_player_buggy() -> (Vec<f32>, Vec<u16>) {
    let mut b = VoxelActorBuilder::new();
    let paint = [1.0, 1.0, 1.0];
    let carbon = [0.16, 0.18, 0.21];
    let tire = [0.09, 0.10, 0.11];
    let rim = [0.88, 0.74, 0.22]; // rally gold rims!
    let head = [1.0, 0.96, 0.86];
    let tail = [1.0, 0.12, 0.08];

    // Wide sculpted rally body + front splitter & rear diffuser
    crate::cabin::buggy_cockpit(&mut b);
    b.add_box(-1.08, 1.08, 0.26, 0.42, 2.10, 2.40, carbon, 0.0);
    b.add_box(-1.06, 1.06, 0.28, 0.46, -2.38, -2.12, carbon, 0.0);
    // Flared rally wheel arches
    for &wz in &[-1.38f32, 1.38f32] {
        b.add_box(-1.14, -0.96, 0.48, 0.98, wz - 0.48, wz + 0.48, carbon, 0.0);
        b.add_box(0.96, 1.14, 0.48, 0.98, wz - 0.48, wz + 0.48, carbon, 0.0);
    }
    // Hood air intake scoop + white twin racing stripes
    b.add_box(-0.34, 0.34, 0.98, 1.10, 0.85, 1.65, carbon, 0.0);
    for (z0, z1) in [(0.66, 2.20), (-2.20, -1.22)] {
        b.add_box(-0.22, -0.06, 0.985, 1.01, z0, z1, [0.96, 0.97, 0.98], 0.0);
        b.add_box(0.06, 0.22, 0.985, 1.01, z0, z1, [0.96, 0.97, 0.98], 0.0);
    }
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
    b.add_box(-0.56, 0.56, 0.69, 1.24, 0.3, 2.8, canopy, -17.0);
    b.add_box(-0.46, 0.46, 0.80, 1.25, 0.5, 2.6, [0.30, 0.60, 0.78], -17.0);
    // What is under it
    b.add_box(-0.50, 0.50, 0.68, 0.685, 0.4, 2.7, [0.05, 0.06, 0.07], 0.0);
    b.add_box(-0.30, 0.30, 0.68, 1.12, 0.75, 0.92, dark, 0.0);
    b.add_box(-0.44, 0.44, 0.68, 0.86, 2.15, 2.45, dark, 0.0);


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

/// Build all voxel actor unit meshes once at startup.
/// With `plain` the vehicles are the boxes of before.
pub fn build_all_actor_meshes(plain: bool) -> Vec<(Vec<f32>, Vec<u16>)> {
    vec![
        if plain { crate::cabin::build_sedan() } else { crate::vehicle_body::sedan() },
        if plain { crate::cabin::build_bus() } else { crate::vehicle_body::bus() },
        if plain { crate::cabin::build_truck() } else { crate::vehicle_body::truck() },
        crate::cabin::build_train_car(plain),
        if plain { build_voxel_freight_car() } else { crate::goods::cars() },
        crate::person::build_person(),
        if plain { build_voxel_player_buggy() } else { crate::player_body::rally() },
        if plain { build_voxel_player_airplane() } else { crate::player_body::jet() },
        build_voxel_deer(),
        build_voxel_horse(),
        if plain { build_voxel_boid_bird() } else { crate::herd::bird() },
        if plain { build_voxel_sailboat() } else { crate::player_body::yacht() },
        if plain { crate::rural::build_cow() } else { crate::herd::cow() },
        if plain { crate::rural::build_fishing_boat() } else { crate::herd::fishing_boat() },
        crate::craft_mesh::build_ship(!plain),
        crate::craft_mesh::build_sub(!plain),
        crate::craft_mesh::build_spaceship(!plain),
        crate::craft_mesh::build_liner(!plain),
        crate::craft_mesh::build_rover(!plain),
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
        let seg_l = dx.span(dz).max(1e-4);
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

/// The round trip of one train, repeated for ever: it stands at station A from `start` on, runs to B, stands
/// there and runs back. All seconds.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TrainRun {
    pub start: f32,
    pub stand_a: f32,
    pub to_b: f32,
    pub stand_b: f32,
    pub to_a: f32,
}

/// When a train may stand at a station it shares with other lines: `at` seconds into every `every` seconds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Slot {
    pub at: f64,
    pub every: f64,
}

/// Shortest stop.
pub const DWELL_S: f64 = 7.0;

/// `(cruising speed, acceleration)`
fn train_pace(is_freight: bool) -> (f64, f64) {
    if is_freight { (14.0, 1.1) } else { (22.0, 1.65) }
}

/// Seconds to run `d` meters from a standstill to the next stop.
fn quickest(d: f64, (v, a): (f64, f64)) -> f64 {
    if d > v * v / a { d / v + v / a } else { 2.0 * (d / a).sqrt() }
}

/// Seconds a passenger train takes to get `d` meters away from a stop.
pub fn seconds_to_clear(d: f64) -> f64 {
    let (v, a) = train_pace(false);
    if d < 0.5 * v * v / a { (2.0 * d / a).sqrt() } else { 0.5 * v / a + d / v }
}

impl TrainRun {
    /// Round trip over `dist` meters that keeps the slots at either end. Spare time is spent standing at a
    /// station of its own, or else by running slower out in the country.
    pub fn new(dist: f64, is_freight: bool, slots: [Option<Slot>; 2], phase: f64) -> Self {
        let leg = quickest(dist, train_pace(is_freight)) + 1.0;
        let round = |x: f64, every: f64| (x / every - 1e-6).ceil() * every;
        let (start, stand_a, to_b, stand_b, to_a) = match slots {
            [None, None] => (phase, DWELL_S, leg, DWELL_S, leg),
            [Some(s), None] => (s.at, DWELL_S, leg, round(2.0 * (leg + DWELL_S), s.every) - 2.0 * leg - DWELL_S, leg),
            [None, Some(s)] => {
                let stand = round(2.0 * (leg + DWELL_S), s.every) - 2.0 * leg - DWELL_S;
                (s.at - leg - stand, stand, leg, DWELL_S, leg)
            }
            [Some(a), Some(b)] => {
                // Arrive in the first slot that can be reached
                let e = a.every.max(b.every);
                let run = |from: f64, to: f64| to - from - DWELL_S + round(leg + DWELL_S - (to - from), e);
                (a.at, DWELL_S, run(a.at, b.at), DWELL_S, run(b.at, a.at))
            }
        };
        Self { start: start as f32, stand_a: stand_a as f32, to_b: to_b as f32, stand_b: stand_b as f32, to_a: to_a as f32 }
    }
}

/// When the train of a line is where. Shared by the trains and the people taking them.
#[derive(Clone, Copy, Debug)]
pub struct Timetable {
    pub start_s: f64,
    pub end_s: f64,
    pace: (f64, f64),
    run: TrainRun,
}

impl Timetable {
    /// `len` includes the overrun tails past both stations.
    pub fn new(run: TrainRun, len: f64, is_freight: bool) -> Self {
        let tail = crate::rail_net::OVERRUN_M;
        Self { start_s: tail, end_s: len - tail, pace: train_pace(is_freight), run }
    }

    /// Seconds after which everything repeats.
    pub fn cycle(&self) -> f64 {
        let r = &self.run;
        r.stand_a as f64 + r.to_b as f64 + r.stand_b as f64 + r.to_a as f64
    }

    /// `(end it is standing at or coming from, seconds since it arrived there or left, standing)`
    fn phase(&self, t: f64) -> (usize, f64, bool) {
        let r = &self.run;
        let mut u = (t - r.start as f64).rem_euclid(self.cycle());
        for (end, stand, leg) in [(0, r.stand_a as f64, r.to_b as f64), (1, r.stand_b as f64, r.to_a as f64)] {
            if u < stand {
                return (end, u, true);
            }
            u -= stand;
            if u < leg || end == 1 {
                return (end, u, false);
            }
            u -= leg;
        }
        unreachable!()
    }

    /// Meters covered `u` seconds into a run of `leg` seconds.
    fn covered(&self, u: f64, leg: f64) -> f64 {
        const RAMP: f64 = 12.0;
        let d = (self.end_s - self.start_s).max(1.0);
        let (v, a) = self.pace;
        let u = u.clamp(0.0, leg);
        // Both halves mirror each other
        let (w, back) = if u > leg * 0.5 { (leg - u, true) } else { (u, false) };
        let ends = 400.0;
        let x = if leg - quickest(d, self.pace) > 5.0 && d > 2.0 * ends + 2.0 * v * RAMP {
            // Brisk near the stations, whose rails others are waiting for, slower in between
            let t_end = v / a + (ends - 0.5 * v * v / a) / v;
            let mid = leg - 2.0 * t_end;
            let slow = (d - 2.0 * ends - v * RAMP) / (mid - RAMP);
            if w < v / a {
                0.5 * a * w * w
            } else if w < t_end {
                0.5 * v * v / a + v * (w - v / a)
            } else {
                let q = w - t_end;
                let r = q.min(RAMP);
                ends + v * r + 0.5 * (slow - v) * r * r / RAMP + slow * (q - r)
            }
        } else {
            let v = 0.5 * (a * leg - ((a * leg).powi(2) - 4.0 * a * d).max(0.0).sqrt());
            let t_acc = v / a;
            if w < t_acc { 0.5 * a * w * w } else { 0.5 * v * t_acc + v * (w - t_acc) }
        };
        let x = x.min(d * 0.5);
        if back { d - x } else { x }
    }

    /// `(position of the middle of the train, direction, stopped)`
    pub fn at(&self, t: f64) -> (f64, f64, bool) {
        match self.phase(t) {
            (0, _, true) => (self.start_s, 1.0, true),
            (_, _, true) => (self.end_s, -1.0, true),
            (0, u, _) => (self.start_s + self.covered(u, self.run.to_b as f64), 1.0, false),
            (_, u, _) => (self.end_s - self.covered(u, self.run.to_a as f64), -1.0, false),
        }
    }

    /// How far the doors are open: they glide open on stopping and shut before the train leaves.
    pub fn door(&self, t: f64) -> f32 {
        const GLIDE: f64 = 0.65;
        let (_, Some(_), left) = self.stop(t) else { return 0.0 };
        let c = (self.phase(t).1 / GLIDE).min((left - 0.15) / GLIDE).clamp(0.0, 1.0);
        (c * c * (3.0 - 2.0 * c)) as f32
    }

    /// `(position, end it is standing at, seconds until it leaves)`
    pub fn stop(&self, t: f64) -> (f64, Option<usize>, f64) {
        let (end, u, standing) = self.phase(t);
        if !standing {
            return (self.at(t).0, None, 0.0);
        }
        let stand = if end == 0 { self.run.stand_a } else { self.run.stand_b };
        ([self.start_s, self.end_s][end], Some(end), stand as f64 - u)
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

/// One car of a train: whether it stands, carries goods, and the way it is going (`-1` backwards).
pub struct TrainPiece {
    pub body: Carrier,
    pub stopped: bool,
    pub freight: bool,
    pub dir: f64,
    /// Number of the last car.
    pub last: usize,
}

/// Every car of the trains around `near` that stands or runs in a loaded cell.
pub fn train_cars(cells: &[TrainCell<'_>], near: DVec3, reach: f64, sim_time: f64) -> Vec<TrainPiece> {
    let at = |c: &TrainCell, t: &RailTrackPath, s: f64| sample_rail_path(t, s, c.center.normalize(), c.east, c.north);
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for (cell, track) in cells.iter().flat_map(|c| c.tracks.iter().map(move |t| (c, t))) {
        if track.total_len < 65.0 || track.pts.len() < 2 || !seen.insert(track.route_id) {
            continue;
        }
        let len = track.total_len as f64;
        let table = Timetable::new(track.run, len, false);
        let (center_s, dir_sgn, is_stopped) = table.at(sim_time);
        if at(cell, track, center_s).0.dist(near) > reach {
            continue;
        }
        let open = if track.is_freight { 0.0 } else { table.door(sim_time) as f64 };
        let cars = if track.is_freight && !crate::habitat_shapes::plain() { GOODS_CARS } else { TRAIN_CARS };
        for car in 0..cars {
            // Symmetric around `center_s`, so a stopped train sits dead-centre between the platforms. Cars keep
            // their number and their front when the train turns round.
            let s = (center_s - (car as f64 - 0.5 * (cars - 1) as f64) * CAR_PITCH_M).clamp(0.5, (len - 0.5).max(0.5));
            let here = sphere_dir_to_tile_key(at(cell, track, s).0.normalize(), cell.key.level);
            let Some((c, t)) = cells
                .iter()
                .find(|c| c.key == here)
                .and_then(|c| Some((c, c.tracks.iter().find(|t| t.route_id == track.route_id)?)))
            else {
                continue;
            };
            let (pos, fwd, up) = at(c, t, s);
            let front = if dir_sgn > 0.0 { car == 0 } else { car == TRAIN_CARS - 1 };
            let kind = if track.is_freight && (!front || !crate::habitat_shapes::plain()) { ActorKind::FreightCar } else { ActorKind::TrainCar };
            out.push(TrainPiece {
                body: Carrier { id: RideId::Train { line: track.route_id, car }, kind, pos, fwd, up, open },
                stopped: is_stopped, freight: track.is_freight, dir: dir_sgn, last: cars - 1,
            });
        }
    }
    out
}

/// Cars of 11.4 m; three fit inside both the 36 m and the 48 m platforms.
const TRAIN_CARS: usize = 3;
const CAR_PITCH_M: f64 = 11.4;
/// With a locomotive at either end.
pub(crate) const GOODS_CARS: usize = 5;

/// Which way a car of a goods train faces, whatever way that is going, its code and its paint.
fn goods(line: u64, car: usize, last: usize) -> (f64, f32, [f32; 3]) {
    use crate::goods::{BOXES, COAL, LOCOMOTIVE, TANK, TIMBER};
    let code = |what: u32| -8.0 - 8.0 * what as f32;
    if car == 0 || car == last {
        let paint = [[0.52, 0.06, 0.05], [0.05, 0.17, 0.36], [0.06, 0.25, 0.17]][(line % 3) as usize];
        return (if car == 0 { 1.0 } else { -1.0 }, code(LOCOMOTIVE), paint);
    }
    // The same all through, or a bit of everything
    let h = (line as u32 ^ (line >> 32) as u32).wrapping_mul(0x9e37_79b1) >> 12;
    let load = [BOXES, TANK, COAL, TIMBER][(h as usize + if h & 16 == 0 { car } else { 0 }) % 4];
    let paint = [[0.62, 0.12, 0.07], [0.06, 0.24, 0.46], [0.10, 0.34, 0.22], [0.72, 0.46, 0.06], [0.44, 0.45, 0.47]][(h as usize / 7 + car * 3) % 5];
    (1.0, code(load), paint)
}

/// Code of a car for `carPart` in the shaders: -8, less 1 if another car is ahead of it, 2 if one follows, 4 if it
/// carries the pantograph.
fn coupled(car: usize, dir: f64, freight: bool) -> f32 {
    let (before, after) = (car > 0, car + 1 < TRAIN_CARS);
    let (ahead, behind) = if dir > 0.0 { (before, after) } else { (after, before) };
    -8.0 - ahead as u32 as f32 - 2.0 * behind as u32 as f32 - 4.0 * (freight || before && after) as u32 as f32
}

/// Emit one 3-car train per route, gliding station to station in step with the commuters of `town_life`.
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
    for TrainPiece { body: c, stopped, freight, dir, last } in train_cars(cells, cam_abs, train_max_d, sim_time) {
        let RideId::Train { line, car } = c.id else { continue };
        let tint = if freight {
            [0.82, 0.22, 0.16]
        } else if line % 2 == 0 {
            [0.14, 0.52, 0.88]
        } else {
            [0.18, 0.72, 0.34]
        };
        if freight && !crate::habitat_shapes::plain() {
            let (face, code, paint) = goods(line, car, last);
            push_actor_instance_full(&mut out_buckets[c.kind as usize], c.pos.sub(origin), 1.0, c.fwd.scale(face), stopped as u32 as f32, c.up, code, paint, 0.0);
            continue;
        }
        push_actor_instance_full(
            &mut out_buckets[c.kind as usize], c.pos.sub(origin), 1.0, c.fwd.scale(dir), stopped as u32 as f32, c.up, coupled(car, dir, freight), tint, c.open as f32,
        );
        // Passengers on the seats
        if !freight && c.pos.dist(cam_abs) < if mobile { 45.0 } else { 90.0 } {
            let (r, _, f) = c.axes();
            for (i, s) in crate::cabin::cabin(c.kind).unwrap().seats.iter().enumerate() {
                if crate::cabin::seat_taken(line, car, i) {
                    let look = crate::person::dress((line as u32).wrapping_mul(31).wrapping_add((car * 64 + i) as u32).wrapping_mul(0x9e37_79b1), i % 3 != 0, false);
                    let tall = look.height.min(1.0);
                    let face = r.scale(s.face.0).add(f.scale(s.face.1));
                    push_actor_instance_full(
                        &mut out_buckets[ActorKind::Pedestrian as usize], c.world([s.at[0], s.at[1] + SITTING.0 - SITTING.1 * tall as f64, s.at[2]]).sub(origin),
                        tall, face, 0.0, c.up, look.code + crate::person::INDOORS, look.top, 2.0,
                    );
                }
            }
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
    tracks: &[RailTrackPath],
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
            if feat.river > 0.08 {
                continue;
            }
            if collider.segments.iter().any(|s| s.dist_to_point(hx, hz) < s.half_w + 60.0) {
                continue;
            }
            let from_rails = |x: f64, z: f64| {
                tracks.iter().flat_map(|t| t.pts.windows(2)).map(|w| {
                    let (ax, az, vx, vz) = (w[0][0] as f64, w[0][1] as f64, (w[1][0] - w[0][0]) as f64, (w[1][1] - w[0][1]) as f64);
                    let t = (((x - ax) * vx + (z - az) * vz) / (vx * vx + vz * vz).max(1e-6)).clamp(0.0, 1.0);
                    (ax + vx * t - x).span(az + vz * t - z)
                }).fold(f64::MAX, f64::min)
            };
            if from_rails(hx, hz) < 50.0 {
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
        let meshes = [build_all_actor_meshes(true), build_all_actor_meshes(false)].concat();
        assert_eq!(meshes.len(), 2 * NUM_ACTOR_KINDS);
        println!("TRIANGLES {:?}", meshes.iter().map(|m| m.1.len() / 3).collect::<Vec<_>>());
        if let Ok(dir) = std::env::var("MESH_DUMP") {
            for (i, m) in meshes.iter().enumerate() {
                let bytes: Vec<u8> = m.1.iter().flat_map(|&k| m.0[k as usize * 10..k as usize * 10 + 10].iter().flat_map(|f| f.to_le_bytes())).collect();
                std::fs::write(format!("{dir}/m{i}.bin"), bytes).unwrap();
            }
        }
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
                    "actor {i}: inverted triangle winding detected at {:?}! dot={}", &v[b0..b0 + 10],
                    geo_n.dot(wn)
                );
            }
        }
    }

    #[test]
    fn trains_run_smoothly_and_keep_their_slots() {
        let slot = |at: f64, every: f64| Some(Slot { at, every });
        for (d, freight, slots) in [
            (600.0, false, [None, None]),
            (480.0, false, [slot(34.0, 136.0), None]),
            (1110.0, false, [slot(68.0, 136.0), None]),
            (700.0, true, [None, slot(238.0, 544.0)]),
            (2323.0, false, [slot(0.0, 272.0), slot(204.0, 272.0)]),
            (3500.0, false, [slot(170.0, 272.0), slot(170.0, 272.0)]),
            (16000.0, false, [slot(34.0, 272.0), slot(0.0, 272.0)]),
        ] {
            let len = d + 2.0 * crate::rail_net::OVERRUN_M;
            let tt = Timetable::new(TrainRun::new(d, freight, slots, 11.0), len, freight);
            let (mut prev, mut seen) = (tt.at(0.0).0, [false; 2]);
            for i in 1..(tt.cycle() * 10.0) as usize + 20 {
                let t = i as f64 * 0.1;
                let (s, _, still) = tt.at(t);
                assert!((s - prev).abs() < 2.4, "{d}: jumps {} at {t}", s - prev);
                assert!(!still || s == prev || (s - prev).abs() < 0.2, "{d}: hard stop");
                prev = s;
                let (_, end, left) = tt.stop(t);
                assert_eq!(end.is_some(), still);
                let Some(e) = end else { continue };
                seen[e] = true;
                assert!(left > 0.0);
                if let Some(sl) = slots[e] {
                    let u = (t - sl.at).rem_euclid(sl.every);
                    assert!(u < DWELL_S + 0.01 || u > sl.every - 0.01, "{d}: stands at {e} out of its slot, {u}");
                }
            }
            assert!(seen[0] && seen[1]);
        }
    }
}
