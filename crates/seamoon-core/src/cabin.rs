//! Vehicles with an inside: their meshes, where one can walk and sit in them, and the player riding along.
//!
//! Coordinates: `x` to the right, `y` up from the road or rail, `z` ahead. Window panes only face outwards, so
//! they are glass from the street and open to the eyes of whoever is inside.

use crate::living_city::{ActorKind, VoxelActorBuilder};
use crate::math::DVec3;
use crate::noise::hash3a;
use crate::town_life::TownId;
use crate::walker::WalkInput;
use std::sync::OnceLock;

type Mesh = (Vec<f32>, Vec<u16>);
type Col = [f32; 3];

pub(crate) const PAINT: Col = [1.0, 1.0, 1.0];
pub(crate) const GLASS: Col = [0.16, 0.24, 0.34];
pub(crate) const DARK: Col = [0.15, 0.16, 0.19];
pub(crate) const STEEL: Col = [0.80, 0.82, 0.85];
pub(crate) const HEAD: Col = [1.0, 0.96, 0.82];
pub(crate) const TAIL: Col = [1.0, 0.14, 0.10];
pub(crate) const WARM: Col = [1.0, 0.91, 0.68];
const SCREEN: Col = [0.35, 0.80, 1.0];

/// Dashboard with lit instruments, a wheel in front of the driver at `dx`, and what stands between the seats.
pub(crate) fn dashboard(b: &mut VoxelActorBuilder, hw: f32, dx: f32, y: f32, z: f32) {
    b.add_box(-hw, hw, y - 0.34, y - 0.04, z - 0.16, z + 0.08, DARK, 0.0);
    b.add_box(-hw, hw, y - 0.06, y, z - 0.10, z + 0.10, [0.22, 0.23, 0.26], 0.0);
    // Instruments behind the wheel, a map in the middle, vents
    b.add_box(dx - 0.17, dx + 0.17, y, y + 0.09, z - 0.06, z + 0.04, DARK, 0.0);
    b.add_box(dx - 0.14, dx - 0.02, y + 0.015, y + 0.075, z - 0.068, z - 0.058, [0.95, 0.55, 0.25], 1.0);
    b.add_box(dx + 0.02, dx + 0.14, y + 0.015, y + 0.075, z - 0.068, z - 0.058, SCREEN, 1.0);
    b.add_box(-0.13, 0.13, y - 0.20, y + 0.02, z - 0.20, z - 0.14, DARK, 0.0);
    b.add_box(-0.11, 0.11, y - 0.17, y, z - 0.21, z - 0.20, [0.20, 0.52, 0.40], 1.0);
    b.add_box(-0.05, 0.03, y - 0.15, y - 0.02, z - 0.214, z - 0.208, [0.95, 0.92, 0.70], 1.0);
    for x in [-hw + 0.06, hw - 0.22] {
        b.add_box(x, x + 0.16, y - 0.13, y - 0.07, z - 0.17, z - 0.16, STEEL, 0.0);
    }
    // Steering wheel: rim, spokes, column
    let (wy, wz, r) = (y - 0.02, z - 0.27, 0.17);
    let round = |i: usize, j: usize| {
        let ((s, c), (t, u)) = ((i as f32 * std::f32::consts::TAU / 24.0).sin_cos(), (j as f32 * std::f32::consts::TAU / 7.0).sin_cos());
        let n = [c * u, s * u, t];
        ([dx + c * (r + 0.017 * u), wy + s * (r + 0.017 * u), wz + 0.017 * t], n)
    };
    for (i, j) in (0..24).flat_map(|i| (0..7).map(move |j| (i, j))) {
        let q = [round(i, j), round(i + 1, j), round(i + 1, j + 1), round(i, j + 1)];
        b.push_smooth(q.map(|q| q.0), q.map(|q| q.1), [0.09, 0.09, 0.10], 0.0);
    }
    b.add_box(dx - r, dx + r, wy - 0.02, wy + 0.02, wz - 0.01, wz + 0.01, [0.13, 0.13, 0.15], 0.0);
    b.add_box(dx - 0.05, dx + 0.05, wy - 0.05, wy + 0.05, wz - 0.02, z - 0.12, [0.13, 0.13, 0.15], 0.0);
}

pub(crate) fn bucket_seat(b: &mut VoxelActorBuilder, x: f32, y: f32, z: f32, col: Col) {
    let trim = [col[0] * 0.6, col[1] * 0.6, col[2] * 0.6];
    b.add_box(x - 0.24, x + 0.24, y - 0.16, y, z - 0.24, z + 0.24, col, 0.0);
    b.add_box(x - 0.27, x - 0.21, y - 0.10, y + 0.06, z - 0.22, z + 0.20, trim, 0.0);
    b.add_box(x + 0.21, x + 0.27, y - 0.10, y + 0.06, z - 0.22, z + 0.20, trim, 0.0);
    b.add_box(x - 0.23, x + 0.23, y, y + 0.50, z - 0.34, z - 0.22, col, 0.0);
    b.add_box(x - 0.12, x + 0.12, y + 0.53, y + 0.70, z - 0.34, z - 0.25, col, 0.0);
    b.add_box(x - 0.03, x + 0.03, y + 0.48, y + 0.55, z - 0.30, z - 0.28, STEEL, 0.0);
}

pub(crate) fn build_sedan() -> Mesh {
    let mut b = VoxelActorBuilder::new();
    let trim = [0.30, 0.29, 0.28];
    let seat = [0.36, 0.29, 0.24];
    let rim = [0.76, 0.78, 0.80];
    let bumper = [0.22, 0.24, 0.27];

    // Engine bay, boot, floor and bumpers
    b.add_box(-0.92, 0.92, 0.34, 0.94, 0.62, 2.15, PAINT, -1.0);
    b.add_box(-0.92, 0.92, 0.34, 0.94, -2.15, -1.02, PAINT, -1.0);
    b.add_box(-0.92, 0.92, 0.28, 0.42, -1.02, 0.62, DARK, 0.0);
    b.add_box(-0.94, 0.94, 0.28, 0.46, 2.05, 2.24, bumper, 0.0);
    b.add_box(-0.94, 0.94, 0.28, 0.46, -2.24, -2.05, bumper, 0.0);
    // Flanks; the driver's door on the right is a hinged part of its own
    b.add_box(-0.92, -0.80, 0.42, 0.94, -1.02, 0.62, PAINT, -1.0);
    b.add_box(0.80, 0.92, 0.42, 0.94, -1.02, -0.30, PAINT, -1.0);
    b.add_box(0.78, 0.92, 0.34, 0.48, -0.30, 0.62, PAINT, -1.0);
    // Door trims with armrest and handle
    b.add_box(-0.80, -0.77, 0.44, 0.93, -1.00, 0.60, trim, 0.0);
    b.add_box(-0.77, -0.70, 0.70, 0.75, -0.30, 0.30, DARK, 0.0);
    b.add_box(-0.77, -0.75, 0.82, 0.85, 0.12, 0.28, STEEL, 0.0);
    b.add_box(0.77, 0.80, 0.44, 0.93, -1.00, -0.32, trim, 0.0);

    dashboard(&mut b, 0.78, 0.36, 0.95, 0.52);
    b.add_box(-0.09, 0.09, 0.42, 0.62, -0.42, 0.40, DARK, 0.0);
    b.add_box(-0.03, 0.03, 0.62, 0.74, 0.12, 0.18, STEEL, 0.0);
    b.add_box(-0.06, 0.06, 0.62, 0.70, -0.36, -0.10, trim, 0.0);
    for x in [-0.38, 0.38] {
        bucket_seat(&mut b, x, 0.60, -0.08, seat);
        // Sun visors
        b.add_box(x - 0.18, x + 0.18, 1.36, 1.41, 0.34, 0.54, trim, 0.0);
    }
    b.add_box(-0.74, 0.74, 0.42, 0.60, -0.98, -0.54, seat, 0.0);
    b.add_box(-0.74, 0.74, 0.60, 1.06, -1.04, -0.92, seat, 0.0);
    // Mirror and cabin light
    b.add_box(-0.12, 0.12, 1.30, 1.36, 0.46, 0.49, DARK, 0.0);
    b.add_box(-0.10, 0.10, 1.405, 1.42, -0.12, 0.04, WARM, 1.0);

    // Roof, pillars and glass
    b.add_box(-0.82, 0.82, 1.42, 1.52, -1.06, 0.64, PAINT, -1.0);
    for (x0, x1, z0, z1) in [
        (-0.84, -0.77, 0.56, 0.66), (0.77, 0.84, 0.56, 0.66), (-0.84, -0.74, -1.06, -0.92),
        (0.74, 0.84, -1.06, -0.92), (-0.84, -0.77, -0.38, -0.30), (0.77, 0.84, -0.38, -0.30),
    ] {
        b.add_box(x0, x1, 0.94, 1.44, z0, z1, PAINT, -1.0);
    }
    b.add_pane([0.0, 0.0, 1.0], [-0.77, 0.77, 0.94, 1.42, 0.66, 0.66], GLASS, 0.0);
    b.add_pane([0.0, 0.0, -1.0], [-0.74, 0.74, 0.94, 1.42, -1.06, -1.06], GLASS, 0.0);
    b.add_pane([-1.0, 0.0, 0.0], [-0.83, -0.83, 0.94, 1.42, -0.92, 0.56], GLASS, 0.0);
    b.add_pane([1.0, 0.0, 0.0], [0.83, 0.83, 0.94, 1.42, -0.92, -0.38], GLASS, 0.0);

    // Hinged driver's door (`flag = -10`)
    b.add_box(0.81, 0.93, 0.46, 0.95, -0.28, 0.62, PAINT, -10.0);
    b.add_box(0.78, 0.81, 0.48, 0.93, -0.26, 0.58, trim, -10.0);
    b.add_box(0.71, 0.78, 0.70, 0.75, -0.20, 0.24, DARK, -10.0);
    b.add_pane([1.0, 0.0, 0.0], [0.86, 0.86, 0.95, 1.38, -0.28, 0.58], GLASS, -10.0);
    b.add_box(0.80, 0.89, 1.38, 1.44, -0.28, 0.60, bumper, -10.0);
    b.add_box(0.92, 0.98, 0.80, 0.87, -0.18, 0.04, [0.78, 0.80, 0.84], -10.0);
    b.add_box(0.92, 1.06, 0.94, 1.06, 0.42, 0.56, bumper, -10.0);
    b.add_box(-1.06, -0.90, 0.94, 1.06, 0.42, 0.56, bumper, 0.0);

    for x in [-0.78, 0.44] {
        b.add_box(x, x + 0.34, 0.56, 0.78, 2.12, 2.21, HEAD, 1.0);
        b.add_box(x, x + 0.34, 0.58, 0.78, -2.21, -2.12, TAIL, 2.0);
    }
    for (wx, wz, out) in [(-0.92, 1.32, -1.0), (0.92, 1.32, 1.0), (-0.92, -1.32, -1.0), (0.92, -1.32, 1.0)] {
        b.add_round_wheel(wx, 0.34, wz, 0.34, 0.21, 0.16, out, rim, 0.0);
    }
    b.finish()
}

const BUS_FLOOR: f32 = 0.62;
/// Rows of double seats in a bus, front edge of the backrest.
const BUS_ROWS: [f32; 6] = [-3.85, -2.90, -1.95, -1.00, -0.05, 0.90];

/// Is there a seat by the window in the row at `z`, or a wheel below?
fn by_the_window(z: f32) -> bool {
    (-2.0..0.5).contains(&z)
}

pub(crate) fn build_bus() -> Mesh {
    let mut b = VoxelActorBuilder::new();
    let cream = [0.92, 0.93, 0.90];
    let lining = [0.80, 0.80, 0.76];
    let floor = [0.38, 0.40, 0.43];
    let (z0, z1) = (-4.65, 4.65);

    b.add_box(-1.20, 1.20, 0.42, 0.60, z0, z1, DARK, 0.0);
    b.add_box(-1.10, 1.10, 0.60, BUS_FLOOR, z0 + 0.1, z1 - 0.1, floor, 0.0);
    b.add_box(-0.30, 0.30, BUS_FLOOR, BUS_FLOOR + 0.008, z0 + 0.5, 2.3, [0.52, 0.54, 0.56], 0.0);
    b.add_box(-1.20, 1.20, 2.62, 2.95, z0, z1, cream, 0.0);
    b.add_box(-0.78, 0.78, 2.95, 3.22, -1.8, 1.8, [0.74, 0.76, 0.78], 0.0);
    // Sides: painted below, windows, cream above. The door is ahead on the right.
    let sides: [(f32, &[(f32, f32)]); 2] = [(-1.0, &[(z0, z1)]), (1.0, &[(z0, 2.45), (3.85, z1)])];
    for (m, runs) in sides {
        let x = |a: f32, b: f32| if m < 0.0 { (-b, -a) } else { (a, b) };
        let (o0, o1) = x(1.12, 1.20);
        let (i0, i1) = x(1.09, 1.12);
        for &(a, c) in runs {
            b.add_box(o0, o1, 0.42, 1.42, a, c, PAINT, -1.0);
            b.add_box(o0, o1, 1.42, 1.52, a, c, cream, 0.0);
            b.add_box(i0, i1, BUS_FLOOR, 1.52, a, c, lining, 0.0);
            b.add_box(o0, o1, 2.48, 2.62, a, c, cream, 0.0);
            let n = ((c - a) / 1.55).round().max(1.0);
            for k in 0..=n as usize {
                let z = a + (c - a - 0.10) * k as f32 / n;
                b.add_box(o0, o1, 1.52, 2.48, z, z + 0.10, cream, 0.0);
            }
            b.add_pane([m, 0.0, 0.0], [m * 1.205, m * 1.205, 1.52, 2.48, a, c], WARM, 1.0);
        }
    }
    b.add_box(1.12, 1.20, 2.52, 2.62, 2.45, 3.85, cream, 0.0);
    // Sliding door
    b.add_box(1.10, 1.18, 0.56, 1.10, 2.45, 3.85, PAINT, -11.0);
    for z in [2.45, 3.11, 3.77] {
        b.add_box(1.10, 1.18, 1.10, 2.52, z, z + 0.08, DARK, -11.0);
    }
    b.add_pane([1.0, 0.0, 0.0], [1.17, 1.17, 1.10, 2.52, 2.45, 3.85], [0.22, 0.34, 0.46], -11.0);
    // Front and back
    b.add_box(-1.20, 1.20, 0.42, 1.36, 4.55, z1, PAINT, -1.0);
    b.add_box(-1.20, 1.20, 2.50, 2.95, 4.55, z1, cream, 0.0);
    for x in [-1.20, 1.08] {
        b.add_box(x, x + 0.12, 1.36, 2.52, 4.53, z1, cream, 0.0);
    }
    b.add_pane([0.0, 0.0, 1.0], [-1.08, 1.08, 1.36, 2.50, z1, z1], [0.22, 0.34, 0.46], 0.0);
    b.add_box(-0.75, 0.75, 2.58, 2.88, 4.64, 4.72, [1.0, 0.72, 0.18], 1.0);
    b.add_box(-1.20, 1.20, 0.42, 1.52, z0, z0 + 0.10, PAINT, -1.0);
    b.add_box(-1.20, 1.20, 2.40, 2.95, z0, z0 + 0.10, cream, 0.0);
    for x in [-1.20, 0.98] {
        b.add_box(x, x + 0.22, 1.52, 2.40, z0, z0 + 0.10, cream, 0.0);
    }
    b.add_pane([0.0, 0.0, -1.0], [-0.98, 0.98, 1.52, 2.40, z0, z0], GLASS, 0.0);

    bus_inside(&mut b, true);
    for x in [-1.02, -0.62] {
        b.add_box(x, x + 0.40, 0.62, 0.92, 4.64, 4.72, HEAD, 1.0);
        b.add_box(x, x + 0.36, 0.68, 1.05, -4.72, -4.64, TAIL, 2.0);
        b.add_box(-x - 0.40, -x, 0.62, 0.92, 4.64, 4.72, HEAD, 1.0);
        b.add_box(-x - 0.36, -x, 0.68, 1.05, -4.72, -4.64, TAIL, 2.0);
    }
    for (wx, wz, os) in [(-1.16, 2.95, -1.0), (1.16, 2.95, 1.0), (-1.16, -2.85, -1.0), (1.16, -2.85, 1.0)] {
        b.add_round_wheel(wx, 0.44, wz, 0.44, 0.25, 0.18, os, [0.76, 0.78, 0.80], 0.0);
    }
    b.finish()
}

/// What stands in a bus: the driver's place, seats, rails and lamps.
pub(crate) fn bus_inside(b: &mut VoxelActorBuilder, plain: bool) {
    let lining = [0.80, 0.80, 0.76];
    // Driver's place on the left, behind a low wall
    b.add_box(-1.08, -0.10, BUS_FLOOR, 1.25, 4.05, 4.50, DARK, 0.0);
    b.add_box(-1.08, 1.08, BUS_FLOOR, 1.18, 4.36, 4.55, DARK, 0.0);
    dashboard(b, 1.05, -0.62, 1.36, 4.30);
    bucket_seat(b, -0.62, 1.10, 3.48, [0.22, 0.30, 0.44]);
    b.add_box(-0.80, -0.44, BUS_FLOOR, 0.94, 3.30, 3.66, DARK, 0.0);
    b.add_box(-1.08, -0.20, BUS_FLOOR, 1.75, 2.88, 2.93, lining, 0.0);
    // Fare box, next stop
    b.add_box(0.0, 0.24, BUS_FLOOR, 1.55, 3.92, 4.18, [0.72, 0.74, 0.77], 0.0);
    b.add_box(0.03, 0.21, 1.40, 1.53, 3.905, 3.92, SCREEN, 1.0);
    b.add_box(-0.52, 0.52, 2.34, 2.60, 3.98, 4.04, [0.05, 0.05, 0.07], 0.0);
    b.add_box(-0.42, 0.30, 2.42, 2.52, 3.97, 3.98, [1.0, 0.66, 0.18], 1.0);
    // Seats in pairs either side of the aisle, with grips
    let cloth = [0.20, 0.36, 0.56];
    for (r, &z) in BUS_ROWS.iter().enumerate() {
        for m in [-1.0f32, 1.0] {
            if !plain {
                for x in [0.52f32, 0.90].into_iter().filter(|x| *x < 0.8 || by_the_window(z)) {
                    crate::vehicle_body::bus_seat(b, m * x, BUS_FLOOR, z, cloth);
                }
                let gx = m * 0.345;
                b.add_box(gx - 0.014, gx + 0.014, BUS_FLOOR, if r % 2 == 0 { 2.62 } else { 1.70 }, z - 0.07, z - 0.042, [0.95, 0.70, 0.16], 0.0);
                b.add_box(gx.min(m * 0.42), gx.max(m * 0.42), 1.655, 1.683, z - 0.07, z - 0.042, [0.95, 0.70, 0.16], 0.0);
                continue;
            }
            let (x0, x1) = if m < 0.0 { (-1.08, -0.34) } else { (0.34, 1.08) };
            b.add_box(x0 + 0.05, x1 - 0.05, BUS_FLOOR, 0.90, z + 0.08, z + 0.40, DARK, 0.0);
            b.add_box(x0, x1, 0.90, 1.06, z, z + 0.48, cloth, 0.0);
            b.add_box(x0, x1, 1.06, 1.66, z - 0.10, z, cloth, 0.0);
            b.add_box(x0, x1, 1.66, 1.72, z - 0.11, z + 0.01, [0.92, 0.90, 0.84], 0.0);
            let gx = m * 0.36;
            b.add_box(gx - 0.02, gx + 0.02, 1.72, 1.80, z - 0.07, z - 0.03, [0.95, 0.70, 0.16], 0.0);
            if r % 2 == 0 {
                b.add_box(gx - 0.018, gx + 0.018, 1.72, 2.62, z - 0.07, z - 0.034, [0.95, 0.70, 0.16], 0.0);
            }
        }
    }
    if plain {
        b.add_box(-1.08, 1.08, BUS_FLOOR, 1.10, -4.55, -4.02, cloth, 0.0);
        b.add_box(-1.08, 1.08, 1.10, 1.70, -4.55, -4.42, cloth, 0.0);
    } else {
        b.add_box(-1.08, 1.08, BUS_FLOOR, 0.92, -4.55, -4.10, [0.42, 0.43, 0.45], 0.0);
        for k in -2..=2 {
            crate::vehicle_body::bus_seat(b, 0.42 * k as f32, BUS_FLOOR, -4.48, cloth);
        }
    }
    // Rails to hold on to, buttons and lights
    for x in [-0.42, 0.42] {
        b.add_box(x - 0.015, x + 0.015, 2.36, 2.39, -4.2, 2.3, STEEL, 0.0);
        let mut z = -3.6;
        while z < 2.2 {
            b.add_box(x - 0.012, x + 0.012, 2.12, 2.36, z, z + 0.025, [0.88, 0.88, 0.86], 0.0);
            b.add_box(x - 0.05, x + 0.05, 2.02, 2.12, z, z + 0.025, [0.95, 0.94, 0.90], 0.0);
            z += 0.72;
        }
        b.add_box(x * 1.9 - 0.10, x * 1.9 + 0.10, 2.58, 2.62, -4.2, 3.6, WARM, 1.0);
    }
}

pub(crate) fn build_truck() -> Mesh {
    let mut b = VoxelActorBuilder::new();
    let chassis = [0.20, 0.22, 0.25];
    let tire = [0.10, 0.11, 0.12];
    b.add_box(-0.98, 0.98, 0.45, 0.82, -4.05, 3.85, chassis, 0.0);
    // Cab with room for two
    b.add_box(-1.16, 1.16, 0.80, 1.22, 1.65, 3.95, PAINT, -1.0);
    b.add_box(-1.16, 1.16, 1.22, 1.66, 3.72, 3.95, PAINT, -1.0);
    b.add_box(-1.16, 1.16, 1.22, 2.62, 1.65, 1.78, PAINT, -1.0);
    b.add_box(-1.16, 1.16, 2.60, 2.75, 1.65, 3.95, PAINT, -1.0);
    for m in [-1.0f32, 1.0] {
        let x = |a: f32, b: f32| if m < 0.0 { (-b, -a) } else { (a, b) };
        let (p, q) = x(1.05, 1.16);
        b.add_box(p, q, 1.22, 1.68, 1.65, 3.95, PAINT, -1.0);
        for (z0, z1) in [(1.65, 2.25), (3.76, 3.95)] {
            b.add_box(p, q, 1.68, 2.62, z0, z1, PAINT, -1.0);
        }
        b.add_box(p, q, 2.42, 2.62, 2.25, 3.76, PAINT, -1.0);
        b.add_pane([m, 0.0, 0.0], [m * 1.17, m * 1.17, 1.68, 2.42, 2.25, 3.76], GLASS, 0.0);
        let (p, q) = x(1.16, 1.40);
        b.add_box(p, q, 1.75, 2.30, 3.80, 3.90, chassis, 0.0);
        bucket_seat(&mut b, m * 0.52, 1.62, 2.55, [0.30, 0.32, 0.36]);
        b.add_box(m * 0.52 - 0.2, m * 0.52 + 0.2, 1.22, 1.46, 2.36, 2.74, DARK, 0.0);
        b.add_box(m * 0.62 - 0.30, m * 0.62 + 0.30, 1.42, 1.62, -4.10, -4.02, chassis, 0.0);
    }
    b.add_pane([0.0, 0.0, 1.0], [-1.05, 1.05, 1.66, 2.60, 3.96, 3.96], GLASS, 0.0);
    dashboard(&mut b, 1.04, 0.52, 1.86, 3.60);
    b.add_box(-0.16, 0.16, 1.22, 1.60, 2.30, 3.30, DARK, 0.0);
    b.add_box(-0.12, 0.12, 2.57, 2.60, 2.7, 2.9, WARM, 1.0);
    // Box
    b.add_box(-1.24, 1.24, 0.86, 3.35, -4.05, 1.45, [0.92, 0.93, 0.94], 0.0);
    b.add_box(-1.26, 1.26, 1.85, 2.35, -4.02, 1.42, PAINT, -1.0);
    for x in [-1.02, 0.62] {
        b.add_box(x, x + 0.40, 0.92, 1.18, 3.92, 4.01, HEAD, 1.0);
        b.add_box(x, x + 0.40, 0.72, 0.98, -4.10, -4.02, TAIL, 2.0);
    }
    for (wx, wz) in [(-1.14, 2.75), (1.14, 2.75), (-1.14, -1.85), (1.14, -1.85), (-1.14, -3.05), (1.14, -3.05)] {
        b.add_box(wx - 0.18, wx + 0.18, 0.0, 0.92, wz - 0.45, wz + 0.45, tire, 0.0);
    }
    b.finish()
}

const TRAIN_FLOOR: f32 = 1.04;
/// Half length of the passenger room of a train car, and its doors.
const TRAIN_ROOM: f32 = 4.35;
const TRAIN_DOOR: f32 = 2.40;

pub(crate) fn build_train_car(plain: bool) -> Mesh {
    let mut b = VoxelActorBuilder::new();
    let body = [0.92, 0.94, 0.96];
    let lining = [0.86, 0.85, 0.81];
    let cloth = [0.18, 0.36, 0.68];
    let bogie = [0.18, 0.20, 0.23];
    let r = TRAIN_ROOM;

    if plain {
        b.add_box(-1.18, 1.18, 0.18, 0.86, -5.1, 5.1, bogie, 0.0);
        b.add_box(-1.38, 1.38, 0.86, 1.03, -5.35, 5.35, bogie, 0.0);
    } else {
        crate::vehicle_body::train_gear(&mut b, r);
        crate::vehicle_body::train_ends(&mut b, r, body);
    }
    b.add_box(-1.38, 1.38, 1.03, TRAIN_FLOOR, -r, r, [0.62, 0.63, 0.65], 0.0);
    b.add_box(-0.42, 0.42, TRAIN_FLOOR, TRAIN_FLOOR + 0.008, -r, r, [0.50, 0.53, 0.58], 0.0);
    for z in [-TRAIN_DOOR, TRAIN_DOOR] {
        for x in [-1.34, 1.10] {
            b.add_box(x, x + 0.24, TRAIN_FLOOR, TRAIN_FLOOR + 0.012, z - 0.72, z + 0.72, [0.95, 0.78, 0.16], 0.0);
        }
    }
    // Driver's cabs at both ends
    for m in [-1.0f32, 1.0] {
        let z = |a: f32, b: f32| if m < 0.0 { (-b, -a) } else { (a, b) };
        if plain {
            let (p, q) = z(r, 5.35);
            b.add_box(-1.38, 1.38, 1.03, 3.42, p, q, body, 0.0);
            let (p, q) = z(r, 5.36);
            b.add_box(-1.41, 1.41, 1.25, 1.72, p, q, PAINT, -1.0);
        }
        // Towards the passengers: a door, a dark window, a map of the line and an extinguisher
        let (p, q) = z(r - 0.03, r);
        b.add_box(-1.22, 1.22, TRAIN_FLOOR, 3.16, p, q, lining, 0.0);
        let (p, q) = z(r - 0.05, r - 0.03);
        b.add_box(-0.36, 0.36, TRAIN_FLOOR + 0.02, 2.95, p, q, [0.70, 0.72, 0.75], 0.0);
        // The same seen from either end, so that nothing moves when the train turns round
        let x = |a: f32, b: f32| if m < 0.0 { (-b, -a) } else { (a, b) };
        let (u, v) = x(-1.08, -0.50);
        b.add_box(u, v, 1.95, 2.75, p, q, [0.86, 0.92, 0.95], 0.6);
        let (p, q) = z(r - 0.06, r - 0.05);
        b.add_box(-0.24, 0.24, 1.95, 2.72, p, q, [0.10, 0.14, 0.19], 0.0);
        let (u, v) = x(-1.02, -0.56);
        b.add_box(u, v, 2.40, 2.44, p, q, [0.16, 0.45, 0.88], 0.0);
        let (u, v) = x(-0.92, -0.88);
        b.add_box(u, v, 2.12, 2.62, p, q, [0.88, 0.30, 0.22], 0.0);
        let (u, v) = x(0.26, 0.30);
        b.add_box(u, v, 1.98, 2.10, p, q, STEEL, 0.0);
        let (p, q) = z(r - 0.20, r - 0.05);
        let (u, v) = x(0.62, 0.78);
        b.add_box(u, v, 1.20, 1.66, p, q, [0.84, 0.12, 0.10], 0.0);
    }
    // Ceiling with lights, fans and hanging posters; roof
    b.add_box(-1.38, 1.38, 3.16, 3.44, -r, r, body, 0.0);
    for x in [-0.62, 0.38] {
        b.add_box(x, x + 0.24, 3.10, 3.16, -r + 0.25, r - 0.25, WARM, 1.0);
    }
    for z in [-3.4, 0.0, 3.4] {
        b.add_box(-0.26, 0.26, 3.08, 3.16, z - 0.26, z + 0.26, [0.72, 0.74, 0.77], 0.0);
    }
    for (z, col) in [(-1.2f32, [0.95, 0.72, 0.30]), (1.2, [0.95, 0.72, 0.30]), (-2.4, [0.42, 0.70, 0.88]), (2.4, [0.42, 0.70, 0.88])] {
        b.add_box(-0.30, 0.30, 2.72, 3.10, z - 0.01, z + 0.01, col, 0.0);
    }
    if plain {
        b.add_box(-1.26, 1.26, 3.42, 3.68, -5.25, 5.25, [0.64, 0.68, 0.72], 0.0);
        b.add_box(-0.78, 0.78, 3.68, 3.92, -2.4, 2.4, [0.76, 0.78, 0.80], 0.0);
    }

    for m in [-1.0f32, 1.0] {
        let x = |a: f32, b: f32| if m < 0.0 { (-b, -a) } else { (a, b) };
        let (o0, o1) = x(1.28, 1.38);
        let (s0, s1) = x(1.36, 1.41);
        let (i0, i1) = x(1.22, 1.28);
        for (z0, z1) in [(-r, -3.15), (-1.65, 1.65), (3.15, r)] {
            b.add_box(o0, o1, 1.03, 1.90, z0, z1, body, 0.0);
            b.add_box(s0, s1, 1.25, 1.72, z0, z1, PAINT, -1.0);
            b.add_box(i0, i1, TRAIN_FLOOR, 1.90, z0, z1, lining, 0.0);
            b.add_box(o0, o1, 2.78, 3.16, z0, z1, body, 0.0);
            b.add_box(i0, i1, 2.78, 3.16, z0, z1, lining, 0.0);
            let mid = z1 - z0 > 2.0;
            for z in if mid { vec![z0, -0.05, z1 - 0.10] } else { vec![z0, z1 - 0.10] } {
                b.add_box(i0.min(o0), i1.max(o1), 1.90, 2.78, z, z + 0.10, body, 0.0);
            }
            b.add_pane([m, 0.0, 0.0], [m * 1.385, m * 1.385, 1.90, 2.78, z0, z1], WARM, if plain { 1.0 } else { crate::vehicle_body::SEATS_TRAIN });
            if !plain {
                // Rubber round the panes
                for (y0, y1) in [(1.86, 1.92), (2.76, 2.82)] {
                    b.add_box(o0.min(m * 1.392), o1.max(m * 1.392), y0, y1, z0, z1, [0.05, 0.05, 0.06], 0.0);
                }
            }
            // Bench, backrest, partition towards the door, rack and posters above
            let (p, q) = x(0.74, 1.22);
            b.add_box(p, q, 1.32, 1.48, z0 + 0.06, z1 - 0.06, cloth, 0.0);
            let (p, q) = x(0.84, 1.22);
            b.add_box(p, q, TRAIN_FLOOR, 1.32, z0 + 0.10, z1 - 0.10, [0.55, 0.57, 0.60], 0.0);
            let (p, q) = x(1.12, 1.22);
            b.add_box(p, q, 1.52, 1.90, z0 + 0.06, z1 - 0.06, cloth, 0.0);
            for z in [z0, z1 - 0.05] {
                if z.abs() < r - 0.1 {
                    let (p, q) = x(0.74, 1.22);
                    b.add_box(p, q, 1.20, 1.98, z, z + 0.05, [0.80, 0.80, 0.76], 0.0);
                    let (p, q) = x(0.72, 0.76);
                    b.add_box(p, q, TRAIN_FLOOR, 3.16, z, z + 0.04, STEEL, 0.0);
                }
            }
            let (p, q) = x(0.90, 1.22);
            for k in 0..4 {
                let u = p + (q - p - 0.03) * k as f32 / 3.0;
                b.add_box(u, u + 0.03, 2.80, 2.83, z0 + 0.05, z1 - 0.05, STEEL, 0.0);
            }
            let n = if mid { 4 } else { 1 };
            let (p, q) = x(1.205, 1.22);
            for k in 0..n {
                let w = (z1 - z0 - 0.16) / n as f32;
                let col = [[0.90, 0.36, 0.30], [0.30, 0.62, 0.80], [0.95, 0.80, 0.36], [0.46, 0.70, 0.44]][(if m > 0.0 { k } else { n - 1 - k }) % 4];
                b.add_box(p, q, 2.88, 3.12, z0 + 0.08 + w * k as f32, z0 + 0.04 + w * (k + 1) as f32, col, 0.0);
            }
            // Straps
            let (p, q) = x(0.58, 0.61);
            b.add_box(p, q, 2.86, 2.89, z0, z1, STEEL, 0.0);
            let mut z = z0 + 0.22;
            while z < z1 - 0.1 {
                b.add_box(p, q, 2.62, 2.86, z, z + 0.02, [0.86, 0.86, 0.84], 0.0);
                b.add_box(p.min(q) - 0.045, p.max(q) + 0.045, 2.52, 2.62, z, z + 0.02, [0.96, 0.95, 0.92], 0.0);
                z += 0.37;
            }
        }
        // Doorways: lintel with a display, two sliding leaves (`flag = -11` and `-12`)
        for dz in [-TRAIN_DOOR, TRAIN_DOOR] {
            let (p, q) = x(1.22, 1.38);
            b.add_box(p, q, 3.08, 3.16, dz - 0.75, dz + 0.75, body, 0.0);
            let (p, q) = x(1.12, 1.22);
            b.add_box(p, q, 2.98, 3.16, dz - 0.75, dz + 0.75, [0.12, 0.13, 0.16], 0.0);
            let (p, q) = x(1.11, 1.12);
            b.add_box(p, q, 3.03, 3.11, dz - 0.55, dz + 0.35, [1.0, 0.62, 0.16], 1.0);
            let (d0, d1) = x(1.28, 1.35);
            for (z0, z1, flag) in [(dz - 0.75, dz - 0.01, -11.0), (dz + 0.01, dz + 0.75, -12.0)] {
                b.add_box(d0, d1, TRAIN_FLOOR, 1.25, z0, z1, body, flag);
                b.add_box(d0, d1, 1.25, 1.72, z0, z1, PAINT, flag);
                b.add_box(d0, d1, 1.72, 1.92, z0, z1, body, flag);
                b.add_box(d0, d1, 2.84, 3.08, z0, z1, body, flag);
                for z in [z0, z1 - 0.09] {
                    b.add_box(d0, d1, 1.92, 2.84, z, z + 0.09, body, flag);
                }
                b.add_pane([m, 0.0, 0.0], [m * 1.34, m * 1.34, 1.92, 2.84, z0, z1], [0.22, 0.34, 0.46], if plain { flag } else { flag - 0.3 });
            }
        }
    }
    for z in [-3.2f32, -1.6, 1.6, 3.2] {
        b.add_box(-0.02, 0.02, TRAIN_FLOOR, 3.10, z - 0.02, z + 0.02, STEEL, 0.0);
    }

    if !plain {
        let mut m = b.finish();
        crate::vehicle_body::light_inside(&mut m, 1.285, TRAIN_FLOOR - 0.01, 3.165, r);
        return m;
    }
    // Faces of the cabs
    b.add_box(-1.05, 1.05, 1.92, 2.95, 5.32, 5.42, [0.16, 0.26, 0.36], 0.0);
    for x in [-1.05, 0.68] {
        b.add_box(x, x + 0.37, 1.22, 1.54, 5.34, 5.44, HEAD, 1.0);
        b.add_box(x, x + 0.34, 1.22, 1.52, -5.44, -5.34, TAIL, 2.0);
    }
    b.finish()
}

/// The room inside the player's buggy, whose body is built around it.
pub(crate) fn buggy_cockpit(b: &mut VoxelActorBuilder) {
    let seat = [0.62, 0.12, 0.11];
    let carbon = [0.16, 0.18, 0.21];
    b.add_box(-1.02, 1.02, 0.36, 0.98, 0.62, 2.25, PAINT, -1.0);
    b.add_box(-1.02, 1.02, 0.36, 0.98, -2.25, -1.18, PAINT, -1.0);
    b.add_box(-1.02, 1.02, 0.36, 0.48, -1.18, 0.62, carbon, 0.0);
    for x in [-1.02, 0.84] {
        // The right one opens
        b.add_box(x, x + 0.18, 0.48, 0.98, -1.18, 0.62, PAINT, if x > 0.0 { -16.0 } else { -1.0 });
    }
    b.add_box(-0.84, 0.84, 1.48, 1.56, -1.20, 0.64, PAINT, -1.0);
    for x in [-0.85, 0.77] {
        for (z0, z1) in [(0.54, 0.64), (-0.44, -0.36), (-1.20, -1.10)] {
            b.add_box(x, x + 0.08, 0.98, 1.50, z0, z1, carbon, 0.0);
        }
    }
    let glass = [0.14, 0.24, 0.36];
    b.add_pane([0.0, 0.0, 1.0], [-0.84, 0.84, 0.98, 1.48, 0.65, 0.65], glass, 0.0);
    b.add_pane([0.0, 0.0, -1.0], [-0.84, 0.84, 0.98, 1.48, -1.21, -1.21], glass, 0.0);
    b.add_pane([-1.0, 0.0, 0.0], [-0.86, -0.86, 0.98, 1.48, -1.18, 0.62], glass, 0.0);
    b.add_pane([1.0, 0.0, 0.0], [0.86, 0.86, 0.98, 1.48, -1.18, 0.62], glass, -16.0);
    dashboard(b, 0.82, 0.38, 0.98, 0.50);
    for x in [-0.38, 0.38] {
        bucket_seat(b, x, 0.64, -0.10, seat);
        // Four-point belts
        for s in [-0.13, 0.09] {
            b.add_box(x + s, x + s + 0.05, 0.66, 1.12, -0.22, -0.205, [0.12, 0.34, 0.72], 0.0);
        }
    }
    b.add_box(-0.09, 0.09, 0.48, 0.64, -0.50, 0.40, carbon, 0.0);
    b.add_box(-0.03, 0.03, 0.64, 0.80, 0.08, 0.14, STEEL, 0.0);
    b.add_box(-0.05, 0.05, 0.80, 0.86, 0.06, 0.16, [0.88, 0.74, 0.22], 0.0);
    // Roll cage
    for x in [-0.76, 0.70] {
        b.add_box(x, x + 0.06, 0.48, 1.48, -0.66, -0.60, STEEL, 0.0);
        b.add_box(x, x + 0.06, 1.42, 1.48, -1.10, 0.54, STEEL, 0.0);
    }
    b.add_box(-0.76, 0.76, 1.42, 1.48, -0.66, -0.60, STEEL, 0.0);
    b.add_box(-0.12, 0.12, 1.34, 1.40, 0.46, 0.49, DARK, 0.0);
}

/// Eyes of whoever drives the buggy.
pub const BUGGY_EYE: [f64; 3] = [0.38, 1.27, -0.14];

/// Height above the floor of the hips of somebody sitting, and above the soles of somebody of size 1 standing.
pub const SITTING: (f64, f64) = (0.53, 0.78);

/// A seat: where one sits (`x`, height of the feet, `z`), which way it faces, and the height of the eyes.
#[derive(Clone, Copy, Debug)]
pub struct Seat {
    pub at: [f64; 3],
    pub face: (f64, f64),
    pub eye: f64,
}

/// Inside of a vehicle.
pub struct Cabin {
    pub floor: f64,
    ceil: f64,
    half_x: f64,
    z: (f64, f64),
    /// Furniture: `x0, x1, z0, z1` and height above the floor.
    blocks: Vec<[f64; 5]>,
    /// `(side, z, half width)` of the ways out.
    doors: Vec<(f64, f64, f64)>,
    /// With empty ones first where nobody is in the way.
    pub seats: Vec<Seat>,
    /// Room to walk about.
    pub roomy: bool,
}

pub fn cabin(kind: ActorKind) -> Option<&'static Cabin> {
    static ALL: OnceLock<[Cabin; 4]> = OnceLock::new();
    let all = ALL.get_or_init(|| {
        let seat = |x: f64, y: f64, z: f64, face: (f64, f64), eye: f64| Seat { at: [x, y, z], face, eye };
        let small = |s: Seat| Cabin { floor: 0.42, ceil: 1.4, half_x: 0.7, z: (-0.9, 0.4), blocks: vec![], doors: vec![], seats: vec![s], roomy: false };
        let mut bus = Cabin {
            floor: BUS_FLOOR as f64, ceil: 2.62, half_x: 1.09, z: (-4.5, 4.35),
            blocks: vec![[-1.1, -0.2, 2.88, 4.6, 1.2], [-0.02, 0.26, 3.90, 4.6, 0.9], [-1.1, 1.1, -4.6, -4.02, 0.5]],
            doors: vec![(1.0, 3.15, 0.60)], seats: vec![], roomy: true,
        };
        for &z in BUS_ROWS.iter().rev() {
            for x in [-0.90f64, 0.90, -0.52, 0.52].into_iter().filter(|x| x.abs() < 0.8 || by_the_window(z)) {
                bus.seats.push(seat(x, BUS_FLOOR as f64, z as f64 + 0.20, (0.0, 1.0), 1.72));
            }
            bus.blocks.push([-1.1, -0.33, z as f64 - 0.11, z as f64 + 0.48, 0.45]);
            bus.blocks.push([0.33, 1.1, z as f64 - 0.11, z as f64 + 0.48, 0.45]);
        }
        let d = TRAIN_DOOR as f64;
        let mut train = Cabin {
            floor: TRAIN_FLOOR as f64, ceil: 3.08, half_x: 1.22, z: (-TRAIN_ROOM as f64 + 0.05, TRAIN_ROOM as f64 - 0.05),
            blocks: vec![], doors: vec![(-1.0, d, 0.62), (1.0, d, 0.62), (-1.0, -d, 0.62), (1.0, -d, 0.62)], seats: vec![], roomy: true,
        };
        for m in [-1.0, 1.0] {
            for (z0, z1) in [(-4.35, -3.15), (-1.65, 1.65), (3.15, 4.35)] {
                let (a, b) = if m < 0.0 { (-1.3, -0.74) } else { (0.74, 1.3) };
                train.blocks.push([a, b, z0, z1, 0.45]);
                let n = ((z1 - z0) / 0.55f64).floor();
                for k in 0..n as usize {
                    train.seats.push(seat(m * 0.92, TRAIN_FLOOR as f64, z0 + (z1 - z0) * (k as f64 + 0.5) / n, (-m, 0.0), 2.16));
                }
            }
        }
        [small(seat(-0.38, 0.30, -0.10, (0.0, 1.0), 1.19)), bus, small(seat(-0.52, 1.22, 2.90, (0.0, 1.0), 2.24)), train]
    });
    match kind {
        ActorKind::Sedan => Some(&all[0]),
        ActorKind::Bus => Some(&all[1]),
        ActorKind::Truck => Some(&all[2]),
        ActorKind::TrainCar => Some(&all[3]),
        _ => None,
    }
}

/// Stands for the car in `seat_taken` in a bus, with who drives it as the line.
pub const BUS_CAR: usize = 97;

/// Is somebody else sitting on this seat of a train? The same people all day.
pub fn seat_taken(line: u64, car: usize, seat: usize) -> bool {
    hash3a(seat as i32, car as i32, 71, (line & 0x7fff_ffff) as i32) < 0.36
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RideId {
    Train { line: u64, car: usize },
    /// The vehicle of an inhabitant.
    Car { town: TownId, person: u32 },
}

/// A vehicle the player can get into, right now.
#[derive(Clone, Copy, Debug)]
pub struct Carrier {
    pub id: RideId,
    pub kind: ActorKind,
    pub pos: DVec3,
    pub fwd: DVec3,
    pub up: DVec3,
    /// How far the doors are open.
    pub open: f64,
}

impl Carrier {
    /// Right, true up and ahead.
    pub fn axes(&self) -> (DVec3, DVec3, DVec3) {
        let f = self.fwd.normalize();
        let r = f.cross(self.up).normalize();
        (r, r.cross(f).normalize(), f)
    }

    pub fn local(&self, p: DVec3) -> [f64; 3] {
        let (r, u, f) = self.axes();
        let d = p.sub(self.pos);
        [d.dot(r), d.dot(u), d.dot(f)]
    }

    pub fn world(&self, p: [f64; 3]) -> DVec3 {
        let (r, u, f) = self.axes();
        self.pos.add(r.scale(p[0])).add(u.scale(p[1])).add(f.scale(p[2]))
    }

    /// Distance from the body of the vehicle, on the level.
    pub fn gap(&self, p: DVec3) -> f64 {
        let l = self.local(p);
        let (hw, hd) = match self.kind {
            ActorKind::Bus => (1.2, 4.7),
            ActorKind::Truck => (1.2, 4.1),
            ActorKind::TrainCar => (1.4, 5.4),
            _ => (0.92, 2.2),
        };
        if (l[1] - 0.3).abs() > 2.0 {
            return f64::MAX;
        }
        (l[0].abs() - hw).max(0.0).hypot((l[2].abs() - hd).max(0.0))
    }
}

/// The player aboard.
#[derive(Clone, Copy, Debug)]
pub struct Ride {
    pub id: RideId,
    pub kind: ActorKind,
    /// `x`, height above the floor and `z`.
    pub at: [f64; 3],
    vy: f64,
    vel: (f64, f64),
    /// Where the eyes look, clockwise from ahead.
    pub yaw: f64,
    pub pitch: f64,
    pub face: f64,
    pub seat: Option<usize>,
    jump_held: bool,
    /// Its doors.
    open: f64,
    /// Where the vehicle was, for its speed.
    pub last: DVec3,
    pub speed: f64,
}

const BODY: f64 = 0.22;
/// Beyond this one has stepped off.
const OUT_X: f64 = 1.98;

fn heading(a: f64) -> (f64, f64) {
    (a.sin(), a.cos())
}

impl Ride {
    fn new(c: &Carrier, at: [f64; 3], yaw: f64, pitch: f64, seat: Option<usize>) -> Ride {
        Ride { id: c.id, kind: c.kind, at, vy: 0.0, vel: (0.0, 0.0), yaw, pitch, face: yaw, seat, jump_held: true, open: c.open, last: c.pos, speed: 0.0 }
    }

    /// Through an open door, for somebody who walks towards it. `wish` is the way they want to go.
    pub fn step_in(c: &Carrier, feet: DVec3, wish: DVec3, look: DVec3, pitch: f64) -> Option<Ride> {
        let room = cabin(c.kind)?;
        if c.open < 0.6 || c.kind == ActorKind::Bus {
            return None;
        }
        let (r, _, f) = c.axes();
        let l = c.local(feet);
        let door = room.doors.iter().any(|d| l[0] * d.0 > 1.2 && l[0] * d.0 < OUT_X - 0.02 && (l[2] - d.1).abs() < d.2 && wish.dot(r) * -d.0 > 0.25);
        if !door || (l[1] - room.floor).abs() > 0.9 {
            return None;
        }
        Some(Self::new(c, [l[0], (l[1] - room.floor).max(0.0), l[2]], look.dot(r).atan2(look.dot(f)), pitch, None))
    }

    /// The open door of a train closest to somebody on a platform, with its distance.
    pub fn door_near(c: &Carrier, feet: DVec3) -> Option<(f64, (f64, f64))> {
        let room = cabin(c.kind)?;
        let l = c.local(feet);
        if c.kind != ActorKind::TrainCar || c.open < 0.6 || !(0.4..2.4).contains(&l[1]) {
            return None;
        }
        room.doors
            .iter()
            .filter(|d| d.0 * l[0] > 1.2)
            .map(|d| ((d.0 * 1.38 - l[0]).hypot(d.1 - l[2]), (d.0, d.1)))
            .min_by(|a, b| a.0.total_cmp(&b.0))
    }

    /// Into the train through that door, by the button.
    pub fn board(c: &Carrier, door: (f64, f64), pitch: f64) -> Ride {
        Self::new(c, [door.0 * 0.95, 0.0, door.1], -std::f64::consts::FRAC_PI_2 * door.0, pitch, None)
    }

    /// Into a car or a bus, by the button.
    pub fn climb_in(c: &Carrier, pitch: f64) -> Option<Ride> {
        let room = cabin(c.kind)?;
        if room.roomy {
            let d = room.doors[0];
            return Some(Self::new(c, [d.0 * 0.72, 0.0, d.1], -std::f64::consts::FRAC_PI_2 * d.0, pitch, None));
        }
        let s = room.seats[0];
        Some(Self::new(c, [s.at[0], s.at[1] - room.floor, s.at[2]], 0.0, -0.04, Some(0)))
    }

    /// Where to stand next to the vehicle after getting out.
    pub fn exit(&self, c: &Carrier) -> DVec3 {
        let room = cabin(self.kind).unwrap();
        if self.kind == ActorKind::TrainCar {
            // By the button straight out onto the platform
            let x = if self.at[0].abs() < room.half_x { 2.05f64.copysign(self.at[0]) } else { self.at[0] };
            return c.world([x, room.floor + self.at[1] + 0.3, self.at[2]]);
        }
        let (x, z) = room.doors.first().map_or((-1.75, self.at[2]), |d| (d.0 * 1.95, d.1));
        c.world([x, 0.3, z])
    }

    fn free_seat(&self) -> Option<usize> {
        let room = cabin(self.kind)?;
        let free = |i: &usize| match self.id {
            RideId::Train { line, car } => !seat_taken(line, car, *i),
            RideId::Car { person, .. } if self.kind == ActorKind::Bus => !seat_taken(person as u64, BUS_CAR, *i),
            _ => true,
        };
        let far = |i: usize| (room.seats[i].at[0] - self.at[0]).hypot(room.seats[i].at[2] - self.at[2]);
        (0..room.seats.len()).filter(free).filter(|&i| far(i) < 1.25).min_by(|&a, &b| far(a).total_cmp(&far(b)))
    }

    fn at_door(&self) -> bool {
        cabin(self.kind).is_some_and(|r| r.doors.iter().any(|d| self.at[0] * d.0 > 0.35 && (self.at[2] - d.1).abs() < d.2 + 0.15))
    }

    /// What the button does: `(label, get out)`.
    pub fn action(&self) -> Option<(&'static str, bool)> {
        let room = cabin(self.kind)?;
        if !room.roomy {
            Some(("降りる", true))
        } else if self.seat.is_some() {
            Some(("立つ", false))
        } else if (self.kind == ActorKind::Bus || self.open > 0.6) && self.at_door() {
            Some(("降りる", true))
        } else {
            self.free_seat().map(|_| ("座る", false))
        }
    }

    pub fn toggle_seat(&mut self) {
        let room = cabin(self.kind).unwrap();
        if let Some(i) = self.seat.take() {
            // Up and into the aisle
            let s = room.seats[i];
            self.at = if s.face.0 != 0.0 { [s.at[0] + s.face.0 * 0.48, 0.0, s.at[2]] } else { [0.0, 0.0, s.at[2]] };
        } else if let Some(i) = self.free_seat() {
            let s = room.seats[i];
            self.seat = Some(i);
            self.at = [s.at[0], s.at[1] - room.floor, s.at[2]];
            self.yaw = s.face.0.atan2(s.face.1);
            self.face = self.yaw;
            self.pitch = -0.05;
            self.vel = (0.0, 0.0);
        }
    }

    /// One frame aboard; true once the player has stepped off.
    pub fn step(&mut self, dt: f64, inp: &WalkInput, open: f64) -> bool {
        let room = cabin(self.kind).unwrap();
        self.open = open;
        self.yaw += inp.look_dx + inp.turn * 2.0 * dt;
        self.pitch = (self.pitch - inp.look_dy).clamp(-1.35, 1.25);
        if self.seat.is_some() {
            return false;
        }
        let (h, r) = (heading(self.yaw), heading(self.yaw + std::f64::consts::FRAC_PI_2));
        let (wx, wz) = (h.0 * inp.forward + r.0 * inp.strafe, h.1 * inp.forward + r.1 * inp.strafe);
        let l = wx.hypot(wz).max(1.0);
        let pace = if inp.run { 3.4 } else { 1.7 };
        let k = 1.0 - (-11.0 * dt).exp();
        self.vel.0 += (wx / l * pace - self.vel.0) * k;
        self.vel.1 += (wz / l * pace - self.vel.1) * k;
        if self.vel.0.hypot(self.vel.1) > 0.25 {
            let to = self.vel.0.atan2(self.vel.1);
            let d = (to - self.face + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU) - std::f64::consts::PI;
            self.face += d * (1.0 - (-12.0 * dt).exp());
        }
        let (mut x, mut z) = (self.at[0] + self.vel.0 * dt, self.at[2] + self.vel.1 * dt);

        for b in &room.blocks {
            if self.at[1] > b[4] - 0.05 {
                continue;
            }
            let (cx, cz) = (x.clamp(b[0], b[1]), z.clamp(b[2], b[3]));
            let (dx, dz) = (x - cx, z - cz);
            let d = dx.hypot(dz);
            if d >= BODY {
                continue;
            }
            if d > 1e-6 {
                (x, z) = (cx + dx / d * BODY, cz + dz / d * BODY);
            } else {
                // Inside: out by the nearest side that leads into the room
                let ways = [(b[1] + BODY - x, 1.0, 0.0), (x - b[0] + BODY, -1.0, 0.0), (b[3] + BODY - z, 0.0, 1.0), (z - b[2] + BODY, 0.0, -1.0)];
                let ok = |w: &&(f64, f64, f64)| (x + w.0 * w.1).abs() < room.half_x && z + w.0 * w.2 > room.z.0 && z + w.0 * w.2 < room.z.1;
                if let Some(w) = ways.iter().filter(ok).min_by(|a, b| a.0.total_cmp(&b.0)) {
                    (x, z) = (x + w.0 * w.1, z + w.0 * w.2);
                }
            }
        }
        z = z.clamp(room.z.0 + BODY, room.z.1 - BODY);
        let wall = room.half_x - BODY;
        if x.abs() > wall {
            let way = room.doors.iter().find(|d| x * d.0 > 0.0 && (self.at[2] - d.1).abs() < d.2);
            match way.filter(|_| open > 0.5 && self.kind == ActorKind::TrainCar) {
                Some(d) => z = z.clamp(d.1 - d.2 + 0.02, d.1 + d.2 - 0.02),
                // Doors closing on somebody in between push them back in
                None => x = x.clamp(-wall, wall),
            }
        }
        self.at[0] = x;
        self.at[2] = z;

        let head = room.ceil - room.floor - 1.75;
        // Things low enough to jump on
        let under = room.blocks.iter().filter(|b| x > b[0] && x < b[1] && z > b[2] && z < b[3] && self.at[1] > b[4] - 0.06).map(|b| b[4]).fold(0.0, f64::max);
        if inp.jump && !self.jump_held && self.at[1] <= under + 0.01 {
            self.vy = 3.2;
        }
        self.jump_held = inp.jump;
        self.vy -= 9.81 * dt;
        self.at[1] += self.vy * dt;
        if self.at[1] >= head.max(under) && self.vy > 0.0 {
            self.at[1] = head.max(under);
            self.vy = 0.0;
        }
        if self.at[1] <= under {
            self.at[1] = under;
            self.vy = 0.0;
        }
        x.abs() > OUT_X
    }

    pub fn walking(&self) -> f64 {
        if self.seat.is_some() { 0.0 } else { self.vel.0.hypot(self.vel.1) }
    }

    /// `(eye, view direction, up, distance of the camera behind the head)`.
    pub fn camera(&self, c: &Carrier, third_person: bool, zoom: f64) -> (DVec3, DVec3, DVec3, f64) {
        let room = cabin(self.kind).unwrap();
        let (r, u, f) = c.axes();
        let h = heading(self.yaw);
        let (sp, cp) = self.pitch.sin_cos();
        let v = [h.0 * cp, sp, h.1 * cp];
        let view = r.scale(v[0]).add(u.scale(v[1])).add(f.scale(v[2]));
        if third_person && !room.roomy {
            // From behind the car
            let up = c.up;
            let view = view.sub(up.scale(0.12)).normalize();
            let back = 7.0 * zoom;
            let eye = c.pos.add(up.scale(2.0)).sub(view.scale(back));
            let low = c.pos.dot(up) + 0.7 - eye.dot(up);
            return (eye.add(up.scale(low.max(0.0))), view, up, back);
        }
        let eye = match self.seat {
            Some(i) => [self.at[0], room.seats[i].eye, self.at[2]],
            None => [self.at[0], room.floor + self.at[1] + 1.60, self.at[2]],
        };
        if !third_person {
            return (c.world(eye), view, u, 0.0);
        }
        // As far back as the walls allow
        let mut back: f64 = 2.6;
        // Along the aisle, clear of racks and straps
        let lane = if self.kind == ActorKind::Bus { 0.36 } else { 0.42 };
        let side = if eye[0].abs() < lane { lane } else { eye[0].abs().max(0.7) + 0.02 };
        for (k, lo, hi) in [(0, -side, side), (1, room.floor + 0.2, room.ceil - 0.2), (2, room.z.0 + 0.12, room.z.1 - 0.12)] {
            if v[k] > 1e-4 {
                back = back.min((eye[k] - lo) / v[k]);
            } else if v[k] < -1e-4 {
                back = back.min((eye[k] - hi) / v[k]);
            }
        }
        let back = back.max(0.0);
        (c.world([eye[0] - v[0] * back, eye[1] - v[1] * back, eye[2] - v[2] * back]), view, u, back)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::terrain::R_EARTH;

    fn car(kind: ActorKind, open: f64) -> Carrier {
        Carrier { id: RideId::Train { line: 7, car: 1 }, kind, pos: DVec3::Y.scale(R_EARTH + 100.0), fwd: DVec3::X, up: DVec3::Y, open }
    }

    #[test]
    fn walks_onto_a_train_and_off_on_the_other_side() {
        let c = car(ActorKind::TrainCar, 1.0);
        let (r, _, _) = c.axes();
        let feet = c.world([1.9, 1.2, 2.4]);
        let go = WalkInput { forward: 1.0, ..Default::default() };
        let inward = r.scale(-1.0);
        assert!(Ride::step_in(&car(ActorKind::TrainCar, 0.0), feet, inward, inward, 0.0).is_none(), "doors are shut");
        assert!(Ride::step_in(&c, feet, r, r, 0.0).is_none(), "walking away");
        let mut ride = Ride::step_in(&c, feet, inward, inward, 0.0).unwrap();
        assert!(c.world([ride.at[0], cabin(c.kind).unwrap().floor + ride.at[1], ride.at[2]]).dist(feet) < 1e-3, "no jump on the way in");
        // With the doors shut the far wall holds
        for _ in 0..240 {
            assert!(!ride.step(1.0 / 60.0, &go, 0.0));
        }
        assert!((-1.05..-0.9).contains(&ride.at[0]) && ride.at[1] == 0.0, "{:?}", ride.at);
        // The button leads through the same doors
        let (d, door) = Ride::door_near(&c, feet).unwrap();
        assert!(d < 0.6 && Ride::door_near(&car(ActorKind::TrainCar, 0.0), feet).is_none());
        let mut by_button = Ride::board(&c, door, 0.0);
        by_button.step(1.0 / 60.0, &WalkInput::default(), 1.0);
        assert_eq!(by_button.action(), Some(("降りる", true)));
        assert!(c.local(by_button.exit(&c))[0] > 1.9);
        // The camera stays in the car
        for yaw in 0..12 {
            ride.yaw = yaw as f64 * 0.52;
            let p = c.local(ride.camera(&c, true, 1.0).0);
            assert!(p[0].abs() < 1.22 && p[2].abs() < 4.35 && (1.1..3.1).contains(&p[1]), "{p:?}");
        }
        ride.yaw = -std::f64::consts::FRAC_PI_2;
        let off = (0..240).any(|_| ride.step(1.0 / 60.0, &go, 1.0));
        assert!(off && c.local(ride.exit(&c))[0] < -1.9);
    }

    #[test]
    fn nobody_gets_stuck_or_leaves_through_a_wall() {
        for kind in [ActorKind::Bus, ActorKind::TrainCar] {
            let c = car(kind, 0.0);
            let room = cabin(kind).unwrap();
            let mut ride = if kind == ActorKind::Bus { Ride::climb_in(&c, 0.0).unwrap() } else { Ride::new(&c, [0.0; 3], 0.0, 0.0, None) };
            let mut reach = (0.0f64, 0.0f64);
            for k in 0..9000 {
                let i = WalkInput { forward: 1.0, turn: hash3a(k / 40, 3, 5, 9) * 2.0 - 1.0, run: k % 700 < 300, jump: k % 200 == 0, ..Default::default() };
                ride.step(1.0 / 60.0, &i, 0.0);
                reach = (reach.0.min(ride.at[2]), reach.1.max(ride.at[2]));
                assert!(ride.at[0].abs() < room.half_x && ride.at[2] > room.z.0 && ride.at[2] < room.z.1 && ride.at[1] >= 0.0, "{kind:?} {:?}", ride.at);
                if k % 997 == 0 {
                    if let Some((_, false)) = ride.action() {
                        ride.toggle_seat();
                        assert!(ride.seat.is_some());
                        ride.toggle_seat();
                    }
                }
            }
            assert!(reach.0 < room.z.0 + 1.2 && reach.1 > room.z.1 - 1.8, "{kind:?} walked {reach:?}");
        }
    }
}
