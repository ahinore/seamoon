//! Railway stations people can walk through: a hall with ticket gates between the plaza and the platforms, stairs
//! up to a footbridge over the track. Coordinates: `x` to the right of the track, `z` along it, `y` above the
//! origin, which lies `LIFT_M` above the natural ground at the middle.

use crate::signs::Board;

/// Origin of the station above the ground.
pub const LIFT_M: f64 = 0.35;
/// Floor of the hall and the platforms.
pub const FLOOR_Y: f64 = 1.25;
/// Where people wait for the train, to either side of the track.
pub const WAIT_X: f64 = 3.6;
/// The plaza lies to the left.
pub const PLAZA_X: f64 = -23.5;

const STEP_UP: f64 = 0.2;
const STEP_DEEP: f64 = 0.36;
const FRONT_STEPS: usize = 18;
const BRIDGE_Y: f64 = 5.5;
const BRIDGE_STEPS: usize = 20;
/// Inner edge of the stairs to the bridge.
const STAIR_X: f64 = 5.05;

#[derive(Clone, Copy, Debug)]
pub struct Part {
    /// `x0, x1, y0, y1, z0, z1`
    pub b: [f64; 6],
    pub col: [f32; 3],
    pub glow: f32,
}

/// Lettering on a wall across `x`.
#[derive(Clone, Copy, Debug)]
pub struct Label {
    pub x: f64,
    /// Which way it faces.
    pub to: f64,
    /// Middle and height of the letters.
    pub y: f64,
    pub z: f64,
    pub size: f64,
    pub text: Board,
}

#[derive(Default)]
pub struct StationShape {
    pub labels: Vec<Label>,
    pub parts: Vec<Part>,
    /// What nobody can walk through; their tops can be stood on.
    pub solids: Vec<[f64; 6]>,
    pub lamps: Vec<[f64; 3]>,
    /// Which parts `halt` draws in its own way.
    pub shell: Vec<bool>,
    dressed: bool,
}

impl StationShape {
    fn see(&mut self, b: [f64; 6], col: [f32; 3], glow: f32) {
        self.parts.push(Part { b, col, glow });
        self.shell.push(self.dressed);
    }

    fn solid(&mut self, b: [f64; 6], col: [f32; 3]) {
        self.see(b, col, 0.0);
        self.solids.push(b);
    }
}

/// Half length of the platforms, wall towards the plaza, half length of the hall and its ceiling.
pub(crate) fn size(is_central: bool) -> (f64, f64, f64, f64) {
    if is_central { (24.0, -16.5, 14.0, 6.4) } else { (18.0, -13.5, 9.0, 5.4) }
}

/// Height of floor or stairs on the way in from the plaza at `x`, straight through the doors. Outside, the
/// ground may be higher.
pub fn way_in(is_central: bool, x: f64) -> f64 {
    let front = size(is_central).1;
    if x >= front { FLOOR_Y } else { FLOOR_Y - STEP_UP * ((front - x) / STEP_DEEP).ceil() }
}

pub fn station_shape(is_central: bool) -> StationShape {
    let mut s = StationShape::default();
    let (half_l, x0, bz, ceil) = size(is_central);
    let x1 = -6.43;
    let concrete = [0.64, 0.64, 0.62];
    let steel = [0.34, 0.38, 0.44];
    let yellow = [0.94, 0.78, 0.14];
    let warm = [1.0, 0.90, 0.68];
    let blue = [0.10, 0.42, 0.84];
    let wall = if is_central { [0.78, 0.80, 0.82] } else { [0.80, 0.78, 0.74] };
    let canopy = if is_central { [0.84, 0.88, 0.92] } else { [0.56, 0.62, 0.68] };
    let wood = [0.52, 0.36, 0.22];

    s.dressed = true;
    // Platforms with canopies, open where the stairs come up
    for m in [-1.0f64, 1.0] {
        let x = |a: f64, b: f64| if m < 0.0 { (-b, -a) } else { (a, b) };
        let put = |a: f64, b: f64, y0: f64, y1: f64, z0: f64, z1: f64| {
            let (p, q) = x(a, b);
            [p, q, y0, y1, z0, z1]
        };
        s.solid(put(1.62, 6.43, -3.5, FLOOR_Y, -half_l, half_l), concrete);
        s.see(put(1.75, 2.15, FLOOR_Y - 0.01, FLOOR_Y + 0.05, -half_l + 0.4, half_l - 0.4), yellow, 0.0);
        for z in [-half_l * 0.72, -half_l * 0.26, half_l * 0.72] {
            s.solid(put(4.22, 4.58, FLOOR_Y, 5.2, z - 0.18, z + 0.18), steel);
        }
        s.see(put(1.9, 6.6, 5.2, 5.6, -half_l + 1.0, -2.0), canopy, 0.0);
        s.see(put(1.9, 4.9, 5.2, 5.6, 3.4, 10.4), canopy, 0.0);
        s.see(put(1.9, 6.6, 5.2, 5.6, 10.4, half_l - 1.0), canopy, 0.0);
        s.see(put(4.05, 4.75, 5.0, 5.2, -half_l + 3.0, -2.6), warm, 1.0);
        s.see(put(4.05, 4.75, 5.0, 5.2, 4.0, half_l - 3.0), warm, 1.0);
        // Name board, hanging
        s.dressed = false;
        let nz = -half_l * 0.5;
        s.see(put(4.26, 4.54, 3.7, 4.5, nz - 2.0, nz + 2.0), blue, 1.0);
        s.see(put(4.22, 4.58, 3.92, 4.26, nz - 1.5, nz + 1.5), [0.98, 0.98, 0.96], 1.0);
        for to in [-1.0, 1.0] {
            let text = if m < 0.0 { Board::PlatformOne } else { Board::PlatformTwo };
            s.labels.push(Label { x: m * 4.4 + to * 0.19, to, y: 4.09, z: nz, size: 0.34, text });
        }
        for z in [nz - 1.7, nz + 1.7] {
            s.see(put(4.37, 4.43, 4.5, 5.2, z - 0.03, z + 0.03), steel, 0.0);
        }
        s.dressed = true;
        // Benches, and drinks
        for z in [-half_l * 0.60, half_l * 0.80] {
            s.solid(put(5.55, 6.05, FLOOR_Y + 0.36, FLOOR_Y + 0.46, z - 1.1, z + 1.1), wood);
            s.see(put(5.98, 6.08, FLOOR_Y + 0.46, FLOOR_Y + 0.92, z - 1.1, z + 1.1), wood, 0.0);
            for l in [-0.9, 0.9] {
                s.see(put(5.62, 5.98, FLOOR_Y, FLOOR_Y + 0.36, z + l - 0.05, z + l + 0.05), steel, 0.0);
            }
        }
        for (k, col) in [[0.86, 0.14, 0.12], [0.14, 0.34, 0.80]].into_iter().enumerate() {
            // Past the bench, clear of the way to the stairs
            let z = half_l * 0.80 + 1.75 + k as f64 * 1.1;
            s.solid(put(5.6, 6.35, FLOOR_Y, FLOOR_Y + 1.85, z - 0.5, z + 0.5), col);
            s.see(put(5.56, 5.62, FLOOR_Y + 0.85, FLOOR_Y + 1.65, z - 0.4, z + 0.4), [0.92, 0.97, 1.0], 1.0);
        }
        // Stairs up to the bridge
        let (rise, deep) = ((BRIDGE_Y - FLOOR_Y) / BRIDGE_STEPS as f64, 6.6 / BRIDGE_STEPS as f64);
        for k in 0..BRIDGE_STEPS {
            let top = FLOOR_Y + rise * (k + 1) as f64;
            let z = 10.0 - deep * k as f64;
            s.dressed = false;
            s.solid(put(STAIR_X, 6.40, FLOOR_Y, top, z - deep, z), if k % 2 == 0 { concrete } else { [0.58, 0.58, 0.57] });
            s.dressed = true;
            if k % 4 == 0 {
                s.see(put(STAIR_X - 0.02, STAIR_X + 0.04, top, top + 0.95, z - 0.05, z + 0.01), steel, 0.0);
            }
            s.see(put(STAIR_X - 0.03, STAIR_X + 0.05, top + 0.88, top + 0.96, z - deep, z), steel, 0.0);
        }
    }

    // Bridge over the track
    let (z0, z1) = (-1.2, 3.4);
    s.solid([-6.6, 6.6, BRIDGE_Y - 0.3, BRIDGE_Y, z0, z1], concrete);
    s.solid([-6.8, 6.8, 8.2, 8.5, z0 - 0.2, z1 + 0.2], steel);
    s.see([-6.0, 6.0, 8.08, 8.2, 0.6, 1.4], warm, 1.0);
    let rail = |s: &mut StationShape, b: [f64; 6]| {
        // Parapet, window band, posts
        s.solids.push([b[0], b[1], BRIDGE_Y, 8.2, b[4], b[5]]);
        s.see([b[0], b[1], BRIDGE_Y, 6.55, b[4], b[5]], [0.76, 0.78, 0.80], 0.0);
        s.see([b[0], b[1], 7.75, 8.2, b[4], b[5]], [0.76, 0.78, 0.80], 0.0);
        let along_x = b[1] - b[0] > b[5] - b[4];
        let l = if along_x { b[1] - b[0] } else { b[5] - b[4] };
        let n = (l / 1.9).round().max(1.0);
        for k in 0..=n as usize {
            let u = (l - 0.14) * k as f64 / n;
            let p = if along_x { [b[0] + u, b[0] + u + 0.14, 6.55, 7.75, b[4], b[5]] } else { [b[0], b[1], 6.55, 7.75, b[4] + u, b[4] + u + 0.14] };
            s.see(p, steel, 0.0);
        }
    };
    rail(&mut s, [-6.6, 6.6, 0.0, 0.0, z0, z0 + 0.15]);
    rail(&mut s, [-STAIR_X, STAIR_X, 0.0, 0.0, z1 - 0.15, z1]);
    rail(&mut s, [-6.6, -6.45, 0.0, 0.0, z0, z1]);
    rail(&mut s, [6.45, 6.6, 0.0, 0.0, z0, z1]);

    // Hall: floor, ceiling and the storey above it
    let roof = if is_central { 11.2 } else { 6.8 };
    s.solid([x0, x1, -3.5, FLOOR_Y, -bz, bz], concrete);
    s.see([x0 + 0.3, x1 - 0.3, FLOOR_Y, FLOOR_Y + 0.012, -bz + 0.3, bz - 0.3], [0.80, 0.77, 0.70], 0.0);
    s.see([x0 - 0.2, x1, FLOOR_Y, FLOOR_Y + 0.02, -0.16, 0.16], yellow, 0.0);
    s.solid([x0, x1, ceil, roof, -bz, bz], wall);
    s.see([x0 - 0.7, x1 + 0.4, roof, roof + if is_central { 1.4 } else { 0.7 }, -bz - 0.7, bz + 0.7], if is_central { steel } else { blue }, 0.0);
    if is_central {
        s.see([x0 - 0.12, x0, ceil + 0.7, roof - 0.9, -bz + 2.0, bz - 2.0], [0.76, 0.90, 0.98], 1.0);
        // Tall windows towards the tracks as well, and round the ends
        let bays = ((bz * 2.0 - 3.0) / 4.0).floor();
        for k in 0..bays as i32 {
            let z = (k as f64 + 0.5 - bays * 0.5) * 4.0;
            s.see([x1, x1 + 0.05, ceil + 0.9, roof - 1.1, z - 1.3, z + 1.3], [0.42, 0.56, 0.66], 0.0);
            s.see([x1, x1 + 0.10, ceil + 0.9, roof - 1.1, z - 0.06, z + 0.06], steel, 0.0);
        }
        for (z0, z1) in [(-bz - 0.05, -bz), (bz, bz + 0.05)] {
            s.see([x0 + 1.4, x1 - 1.4, ceil + 0.9, roof - 1.1, z0, z1], [0.42, 0.56, 0.66], 0.0);
        }
        s.see([x0 - 0.7, x0 + 0.1, 12.6, 14.6, -6.5, 6.5], blue, 1.0);
        s.see([x0 - 1.0, x0 - 0.3, 12.8, 14.4, -2.6, 2.6], [1.0, 0.94, 0.72], 1.0);
        s.labels.push(Label { x: x0 - 1.02, to: -1.0, y: 13.6, z: 0.0, size: 1.5, text: Board::Central });
    }
    s.dressed = false;
    s.see([x0 - 0.22, x0, FLOOR_Y + 3.2, FLOOR_Y + 4.0, -1.6, 1.6], blue, 0.0);
    s.labels.push(Label { x: x0 - 0.24, to: -1.0, y: FLOOR_Y + 3.6, z: 0.0, size: 0.66, text: Board::Entrance });
    s.see([x0 + 0.3, x0 + 0.42, FLOOR_Y + 3.15, FLOOR_Y + 3.65, -0.8, 0.8], blue, 0.0);
    s.labels.push(Label { x: x0 + 0.44, to: 1.0, y: FLOOR_Y + 3.4, z: 0.0, size: 0.42, text: Board::Exit });
    // Lights in rows
    let mut z = -bz + 2.2;
    while z < bz - 1.0 {
        s.see([x0 + 1.4, x1 - 1.4, ceil - 0.1, ceil, z - 0.18, z + 0.18], warm, 1.0);
        z += 3.2;
    }
    s.dressed = true;
    // Long walls, open in the middle and with windows to look through
    for (a, b, door) in [(x0, x0 + 0.3, 2.6), (x1 - 0.3, x1, 2.2)] {
        let top = FLOOR_Y + 3.1;
        s.see([a, b, top, ceil, -bz, bz], wall, 0.0);
        for m in [-1.0f64, 1.0] {
            let z = |p: f64, q: f64| if m < 0.0 { (-q, -p) } else { (p, q) };
            let (p, q) = z(door, bz);
            s.solids.push([a, b, FLOOR_Y, ceil, p, q]);
            s.see([a, b, FLOOR_Y, FLOOR_Y + 0.85, p, q], wall, 0.0);
            let n = ((bz - door) / 2.6).round().max(1.0);
            for k in 0..=n as usize {
                let c = door + (bz - door - 0.36) * k as f64 / n;
                let (p, q) = z(c, c + 0.36);
                s.see([a - 0.03, b + 0.03, FLOOR_Y, top, p, q], wall, 0.0);
            }
        }
    }
    for m in [-1.0f64, 1.0] {
        let (p, q) = if m < 0.0 { (-bz, -bz + 0.3) } else { (bz - 0.3, bz) };
        s.dressed = true;
        s.solid([x0, x1, FLOOR_Y, ceil, p, q], wall);
        s.dressed = false;
        // Posters, ticket machines, a bench and a plant along the ends
        let f = |d0: f64, d1: f64| if m < 0.0 { (-bz + d0, -bz + d1) } else { (bz - d1, bz - d0) };
        for (k, col) in [[0.96, 0.62, 0.30], [0.34, 0.72, 0.86], [0.86, 0.36, 0.52]].into_iter().enumerate() {
            let x = x0 + 1.2 + k as f64 * 1.5;
            let (p, q) = f(0.3, 0.36);
            s.see([x, x + 1.0, FLOOR_Y + 1.9, FLOOR_Y + 3.3, p, q], col, 0.6);
            let (p, q) = f(0.3, 0.95);
            s.solid([x, x + 1.0, FLOOR_Y, FLOOR_Y + 1.6, p, q], if m < 0.0 { [0.30, 0.34, 0.40] } else { wood });
            let (p, q) = f(0.95, 1.0);
            s.see([x + 0.15, x + 0.85, FLOOR_Y + 0.95, FLOOR_Y + 1.45, p, q], if m < 0.0 { [0.45, 0.85, 1.0] } else { [0.95, 0.92, 0.80] }, 1.0);
        }
        let (p, q) = f(1.6, 3.4);
        s.solid([x1 - 1.1, x1 - 0.6, FLOOR_Y + 0.34, FLOOR_Y + 0.44, p, q], wood);
        s.see([x1 - 1.0, x1 - 0.7, FLOOR_Y, FLOOR_Y + 0.34, p + 0.2, q - 0.2], steel, 0.0);
        let (p, q) = f(0.5, 1.1);
        s.solid([x1 - 1.1, x1 - 0.5, FLOOR_Y, FLOOR_Y + 0.5, p, q], [0.86, 0.85, 0.82]);
        s.see([x1 - 1.25, x1 - 0.35, FLOOR_Y + 0.5, FLOOR_Y + 1.5, p - 0.12, q + 0.12], [0.20, 0.46, 0.20], 0.0);
    }
    // Ticket gates across the hall, with fences to the walls
    let gx = x1 - 2.6;
    for k in -2..=2 {
        // The lane in the middle is where the townspeople walk
        let z = if k == 0 { continue } else { (k as f64 - 0.5 * (k as f64).signum()) * 1.7 };
        s.solid([gx - 0.75, gx + 0.75, FLOOR_Y, FLOOR_Y + 1.0, z - 0.13, z + 0.13], [0.72, 0.74, 0.77]);
        s.see([gx - 0.6, gx - 0.2, FLOOR_Y + 1.0, FLOOR_Y + 1.03, z - 0.09, z + 0.09], [0.25, 0.75, 1.0], 1.0);
        s.see([gx - 0.77, gx - 0.75, FLOOR_Y + 0.55, FLOOR_Y + 0.75, z - 0.08, z + 0.08], [0.25, 0.95, 0.45], 1.0);
    }
    for m in [-1.0f64, 1.0] {
        let (p, q) = if m < 0.0 { (-bz + 0.3, -2.55) } else { (2.55, bz - 0.3) };
        s.solids.push([gx - 0.05, gx + 0.05, FLOOR_Y, FLOOR_Y + 1.05, p, q]);
        s.see([gx - 0.04, gx + 0.04, FLOOR_Y + 0.98, FLOOR_Y + 1.05, p, q], steel, 0.0);
        s.see([gx - 0.02, gx + 0.02, FLOOR_Y + 0.12, FLOOR_Y + 0.92, p, q], [0.62, 0.74, 0.80], 0.0);
    }
    // Departures
    s.see([gx - 0.12, gx + 0.12, FLOOR_Y + 2.65, FLOOR_Y + 3.65, -2.3, 2.3], [0.05, 0.06, 0.09], 0.0);
    for (k, col) in [[1.0, 0.70, 0.18], [0.40, 1.0, 0.55], [1.0, 0.70, 0.18]].into_iter().enumerate() {
        let y = FLOOR_Y + 3.36 - k as f64 * 0.28;
        for (z, w) in [(-1.9, 0.8), (-0.8, 1.5), (1.2, 0.7)] {
            s.see([gx - 0.14, gx + 0.14, y, y + 0.14, z, z + w], col, 1.0);
        }
    }
    for z in [-2.0, 2.0] {
        s.see([gx - 0.03, gx + 0.03, FLOOR_Y + 3.65, ceil, z - 0.03, z + 0.03], steel, 0.0);
    }

    // Steps down to the plaza; what is not needed stays underground
    for k in 0..FRONT_STEPS {
        let (x, top) = (x0 - STEP_DEEP * k as f64, FLOOR_Y - STEP_UP * (k + 1) as f64);
        s.solid([x - STEP_DEEP, x, top - 1.6, top, -3.4, 3.4], if k % 2 == 0 { concrete } else { [0.58, 0.58, 0.57] });
    }
    s.lamps = vec![[0.0, 4.8, -half_l * 0.5], [0.5 * (x0 + x1), ceil - 0.6, 0.0], [x0 - 1.5, 4.0, 0.0]];
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    /// From the plaza to both platforms without ever facing more than a step.
    #[test]
    fn a_way_leads_from_the_plaza_to_both_platforms() {
        for central in [false, true] {
            let s = station_shape(central);
            // Highest thing to stand on within reach, and nothing in the way of the body
            let walk = |way: &[(f64, f64)], mut y: f64| {
                for w in way.windows(2) {
                    for i in 0..=200 {
                        let u = i as f64 / 200.0;
                        let (x, z) = (w[0].0 + (w[1].0 - w[0].0) * u, w[0].1 + (w[1].1 - w[0].1) * u);
                        let over = |b: &&[f64; 6], r: f64| x >= b[0] - r && x <= b[1] + r && z >= b[4] - r && z <= b[5] + r;
                        y = s.solids.iter().filter(|b| over(b, 0.0) && b[3] < y + 0.5).map(|b| b[3]).fold(-LIFT_M, f64::max);
                        let hit = s.solids.iter().find(|b| over(b, 0.3) && b[3] > y + 0.55 && b[2] < y + 1.75);
                        assert!(hit.is_none(), "central={central}: {hit:?} in the way at {x:.1}, {z:.1}, floor {y:.2}");
                    }
                }
                y
            };
            let near = walk(&[(PLAZA_X + 1.0, 0.0), (-5.0, 0.0), (-3.6, 0.0), (-3.6, 11.0), (-5.75, 11.0), (-5.75, 1.0)], -LIFT_M);
            assert!((near - BRIDGE_Y).abs() < 1e-6, "on the bridge at {near}");
            let far = walk(&[(-5.75, 1.0), (5.75, 1.0), (5.75, 11.0), (3.6, 11.0), (3.6, -10.0)], near);
            assert!((far - FLOOR_Y).abs() < 1e-6, "across at {far}");
            assert!(way_in(central, -10.0) == FLOOR_Y && way_in(central, size(central).1 - 0.1) == FLOOR_Y - STEP_UP);
        }
    }
}
