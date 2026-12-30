//! Small things that make a street look lived in: lamps, vending machines, benches, poles and wires, hedges and
//! flower beds, playgrounds, and the machinery on flat roofs.
//!
//! Every kind is one small mesh, placed many times. A cell only keeps positions (32 bytes each), sorted into
//! blocks, so the renderer can pick what is near and in view, and draw each kind with a single call.

use crate::math::DVec3;
use crate::neon_city::NeonLot;
use crate::noise::hash3a;
use crate::road_net::{tangent_to_dir, CellRoadNetwork, CylinderCollider, RoadKind, RoadSegment};
use crate::terrain::R_EARTH;
use crate::quick::HashMap;

macro_rules! items {
    ($($name:ident $reach:literal $radius:literal $height:literal),* $(,)?) => {
        #[repr(u8)]
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum Item { $($name),* }
        impl Item {
            pub const ALL: &'static [Item] = &[$(Item::$name),*];
            /// From how far it can be made out, how much room it takes, how tall it is (m).
            const FACTS: &'static [(f32, f32, f32)] = &[$(($reach, $radius, $height)),*];
        }
    };
}

items! {
    TallLamp 420.0 0.3 7.6, StreetLamp 380.0 0.3 6.0, ParkLamp 260.0 0.3 3.4,
    SignalA 420.0 0.3 5.8, SignalB 420.0 0.3 5.8, StopSign 220.0 0.3 2.8, GuideBlue 420.0 0.3 4.8, GuideGreen 420.0 0.3 4.8,
    Guardrail 200.0 0.3 0.9, Vending 200.0 0.65 1.9, Bench 170.0 0.9 0.9, Hydrant 120.0 0.25 0.9, Postbox 150.0 0.3 1.4,
    Bins 130.0 0.55 1.1, Bicycle 130.0 0.75 1.0, Planter 170.0 0.65 1.0, BusStop 300.0 1.9 2.6, Kiosk 260.0 1.3 2.7,
    CafeSet 190.0 1.1 2.4, Crates 150.0 0.8 1.2, Dumpster 170.0 1.0 1.4, Cone 120.0 0.25 0.7,
    Pole 420.0 0.25 8.6, Wires 260.0 0.0 0.0,
    Hedge 220.0 0.35 1.1, Fence 170.0 0.1 0.95, GardenWall 200.0 0.15 0.9, Shrub 170.0 0.55 0.9, Flowers 130.0 0.6 0.4,
    Mailbox 110.0 0.2 1.2, Aircon 130.0 0.5 0.9, Shed 230.0 1.3 2.2,
    Fountain 260.0 2.1 1.6, Swing 220.0 1.6 2.3, Slide 220.0 1.6 2.0, Gazebo 300.0 1.9 3.2, Clock 240.0 0.25 3.6,
    RoofUnit 420.0 1.4 1.6, WaterTank 600.0 1.5 3.4, Vent 300.0 0.5 1.4, Aerial 420.0 0.3 4.5, Solar 420.0 1.3 0.9, StairHut 600.0 1.9 2.7,
    // Of the big cities: bays one long (stretched to fit), the column of a deck, the mast on a tower
    DeckPost 380.0 0.35 6.2, DeckRail 260.0 0.05 1.1, DeckRibs 200.0 1.6 0.0, BridgeBay 420.0 1.8 3.2, Mast 1400.0 0.9 20.0,
    // Of the railway: four sleepers with their fastenings, the wires from one mast to the next
    TrackBay 240.0 1.3 0.2, Catenary 260.0 0.0 0.0, CatenaryLow 260.0 0.0 0.0,
    // Kerbstone along an edge, stop for the wheels in a bay
    Edging 150.0 0.09 0.14, WheelStop 110.0 0.09 0.13,
}

impl Item {
    pub fn reach(self) -> f32 {
        Self::FACTS[self as usize].0
    }
    pub fn radius(self) -> f64 {
        Self::FACTS[self as usize].1 as f64
    }
    pub fn height(self) -> f64 {
        Self::FACTS[self as usize].2 as f64
    }
}

/// Instance: position from the cell centre, size; forward vector (its length stretches the item), kind and tint.
pub const ITEM_STRIDE: usize = 8;
const TINTS: f32 = 32768.0;

pub fn kind_of(code: f32) -> usize {
    (code / TINTS) as usize
}

/// Items of one square of a cell.
#[derive(Clone, Copy, Debug)]
pub struct ItemBlock {
    pub first: u32,
    pub count: u32,
    pub center: [f32; 3],
    pub radius: f32,
    /// Of the item in it that is seen from furthest away.
    pub reach: f32,
}

type Rgb = [f32; 3];
/// Painted in the colour of the instance, this bright.
const fn tint(k: f32) -> Rgb {
    [-k, 0.0, 0.0]
}
const DARK: Rgb = [0.14, 0.15, 0.17];
const STEEL: Rgb = [0.60, 0.63, 0.66];
const POLE: Rgb = [0.22, 0.25, 0.29];
const CONCRETE: Rgb = [0.52, 0.51, 0.48];
const GALV: Rgb = [0.36, 0.38, 0.41];
const GIRDER: Rgb = [0.13, 0.14, 0.17];
const WHITE: Rgb = [0.90, 0.91, 0.90];
const WOOD: Rgb = [0.50, 0.31, 0.16];
const LEAF: Rgb = [0.13, 0.27, 0.07];
const LEAF_LIGHT: Rgb = [0.20, 0.36, 0.10];
const SOIL: Rgb = [0.17, 0.11, 0.07];

/// Unit meshes of all kinds, in one buffer: `pos3 + norm3 + color3 + emission` with x right, y up, z ahead.
#[derive(Default)]
pub struct ItemMeshes {
    pub verts: Vec<f32>,
    pub indices: Vec<u16>,
    /// First index and number of indices of each kind.
    pub parts: Vec<(i32, i32)>,
}

impl ItemMeshes {
    #[inline(never)]
    fn quad(&mut self, p: [[f32; 3]; 4], n: [f32; 3], c: Rgb, e: f32) {
        let base = (self.verts.len() / 10) as u16;
        for q in p {
            self.verts.extend_from_slice(&[q[0], q[1], q[2], n[0], n[1], n[2], c[0], c[1], c[2], e]);
        }
        let d = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        let (a, b) = (d(p[1], p[0]), d(p[2], p[0]));
        let x = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
        // x right, y up, z ahead is a left-handed frame
        let i = if x[0] * n[0] + x[1] * n[1] + x[2] * n[2] <= 0.0 { [0, 1, 2, 0, 2, 3] } else { [0, 2, 1, 0, 3, 2] };
        self.indices.extend(i.map(|k| base + k));
    }

    /// Box from corner to corner; what stands in the ground needs no underside.
    #[inline(never)]
    fn cube(&mut self, a: [f32; 3], b: [f32; 3], c: Rgb, e: f32) {
        let ([x0, y0, z0], [x1, y1, z1]) = (a, b);
        self.quad([[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], [0.0, 0.0, 1.0], c, e);
        self.quad([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0]], [0.0, 0.0, -1.0], c, e);
        self.quad([[x1, y0, z0], [x1, y0, z1], [x1, y1, z1], [x1, y1, z0]], [1.0, 0.0, 0.0], c, e);
        self.quad([[x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0]], [-1.0, 0.0, 0.0], c, e);
        self.quad([[x0, y1, z0], [x1, y1, z0], [x1, y1, z1], [x0, y1, z1]], [0.0, 1.0, 0.0], c, e);
        if y0 > 0.3 {
            self.quad([[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]], [0.0, -1.0, 0.0], c, e);
        }
    }

    /// Upright box around a point.
    #[inline(never)]
    fn post(&mut self, x: f32, z: f32, half: f32, y0: f32, y1: f32, c: Rgb) {
        self.cube([x - half, y0, z - half], [x + half, y1, z + half], c, 0.0);
    }

    /// Round body with `n` sides: radius `r0` at the foot, `r1` at the top.
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn round(&mut self, x: f32, z: f32, r0: f32, r1: f32, y0: f32, y1: f32, n: usize, c: Rgb, e: f32) {
        let at = |i: usize, r: f32| {
            let a = (i as f32 + 0.5) / n as f32 * std::f32::consts::TAU;
            [x + a.cos() * r, z + a.sin() * r]
        };
        let slope = (r0 - r1) / (y1 - y0).max(0.01);
        let l = (1.0 + slope * slope).sqrt();
        for i in 0..n {
            let (a, b, d, f) = (at(i, r0), at(i + 1, r0), at(i + 1, r1), at(i, r1));
            let m = (i as f32 + 1.0) / n as f32 * std::f32::consts::TAU;
            self.quad([[a[0], y0, a[1]], [b[0], y0, b[1]], [d[0], y1, d[1]], [f[0], y1, f[1]]], [m.cos() / l, slope / l, m.sin() / l], c, e);
        }
        if r1 > 0.02 {
            for i in (0..n - 2).step_by(2) {
                let q = [0, i + 1, i + 2, (i + 3).min(n)].map(|k| at(k, r1)).map(|p| [p[0], y1, p[1]]);
                self.quad(q, [0.0, 1.0, 0.0], c, e);
            }
        }
    }

    /// Straight bar between two points, `w` thick.
    #[inline(never)]
    fn bar(&mut self, p: [f32; 3], q: [f32; 3], w: f32, c: Rgb) {
        let d = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
        // Two directions across it, good enough for bars that are not vertical along both
        let (a, b): ([f32; 3], [f32; 3]) =
            if d[1].abs() > d[0].abs().max(d[2].abs()) { ([w, 0.0, 0.0], [0.0, 0.0, w]) } else if d[0].abs() > d[2].abs() { ([0.0, w, 0.0], [0.0, 0.0, w]) } else { ([w, 0.0, 0.0], [0.0, w, 0.0]) };
        for (u, v) in [(a, b), (b, a)] {
            for s in [-1.0f32, 1.0] {
                let k = |o: [f32; 3], t: f32| [0, 1, 2].map(|i| o[i] + (u[i] * s + v[i] * t) * 0.5);
                let l = w.max(1e-4);
                self.quad([k(p, -1.0), k(p, 1.0), k(q, 1.0), k(q, -1.0)], u.map(|x| x / l * s), c, 0.0);
            }
        }
    }

    fn bush(&mut self, x: f32, z: f32, r: f32, y: f32, h: f32) {
        self.round(x, z, r * 0.72, r, y, y + h * 0.45, 6, LEAF, 0.0);
        self.round(x, z, r, r * 0.45, y + h * 0.45, y + h, 6, LEAF_LIGHT, 0.0);
    }

    fn lamp(&mut self, h: f32) {
        let arm = if h > 7.2 { 2.15 } else { 1.55 };
        self.post(0.0, 0.0, 0.15, -0.55, 0.45, [0.30, 0.33, 0.36]);
        self.round(0.0, 0.0, 0.10, 0.065, 0.4, h, 6, POLE, 0.0);
        self.cube([-arm, h - 0.14, -0.05], [0.06, h + 0.02, 0.05], POLE, 0.0);
        self.cube([-arm - 0.22, h - 0.22, -0.20], [-arm + 0.52, h - 0.04, 0.20], [0.30, 0.34, 0.38], 0.0);
        self.cube([-arm - 0.16, h - 0.30, -0.15], [-arm + 0.46, h - 0.20, 0.15], [1.0, 0.92, 0.72], 1.0);
    }

    fn signal(&mut self, phase: f32) {
        self.post(0.0, 0.0, 0.19, -0.55, 0.42, [0.42, 0.45, 0.48]);
        self.round(0.0, 0.0, 0.12, 0.09, 0.35, 5.85, 6, STEEL, 0.0);
        self.cube([-3.65, 5.25, -0.09], [0.12, 5.42, 0.09], STEEL, 0.0);
        self.cube([-1.55, 4.92, -0.06], [-0.08, 5.04, 0.06], STEEL, 0.0);
        self.cube([-3.28, 4.80, -0.22], [-1.72, 5.34, 0.18], DARK, 0.0);
        let (red, yellow, green) = ([1.0, 0.14, 0.10], [1.0, 0.80, 0.08], [0.10, 0.98, 0.52]);
        for (x, c, e) in [(-2.98, green, 4.0), (-2.50, yellow, 3.0), (-2.02, red, 2.0)] {
            self.cube([x - 0.18, 4.89, 0.16], [x + 0.18, 5.25, 0.24], c, e + phase);
            self.cube([x - 0.21, 5.24, 0.16], [x + 0.21, 5.29, 0.40], DARK, 0.0);
        }
        self.cube([-0.34, 2.45, -0.20], [-0.06, 3.25, 0.20], [0.22, 0.24, 0.27], 0.0);
        self.cube([-0.38, 2.90, -0.12], [-0.32, 3.16, 0.12], red, 2.0 + phase);
        self.cube([-0.38, 2.54, -0.12], [-0.32, 2.80, 0.12], green, 4.0 + phase);
    }

    fn guide(&mut self, board: Rgb) {
        self.post(0.0, 0.0, 0.11, -0.55, 4.85, STEEL);
        for y in [3.32, 4.17] {
            self.cube([-2.95, y - 0.07, -0.08], [0.15, y + 0.07, 0.04], STEEL, 0.0);
        }
        self.cube([-3.00, 3.12, -0.04], [-0.28, 4.44, 0.10], WHITE, 0.0);
        self.cube([-2.94, 3.18, 0.05], [-0.34, 4.38, 0.12], board, 0.0);
        // Route diagram and names
        self.cube([-1.70, 3.28, 0.10], [-1.56, 4.00, 0.135], WHITE, 0.0);
        self.cube([-2.45, 3.62, 0.10], [-0.85, 3.74, 0.135], WHITE, 0.0);
        for (x0, x1, y) in [(-2.75, -2.05, 4.08), (-1.95, -1.25, 4.14), (-1.05, -0.50, 4.08)] {
            self.cube([x0, y, 0.10], [x1, y + 0.16, 0.13], WHITE, 0.0);
        }
    }

    fn build(&mut self, it: Item) {
        use Item::*;
        match it {
            TallLamp => self.lamp(7.6),
            StreetLamp => self.lamp(6.0),
            ParkLamp => {
                self.round(0.0, 0.0, 0.16, 0.11, -0.4, 0.45, 6, DARK, 0.0);
                self.round(0.0, 0.0, 0.055, 0.045, 0.45, 2.9, 6, DARK, 0.0);
                self.round(0.0, 0.0, 0.13, 0.21, 2.9, 3.3, 6, [1.0, 0.90, 0.68], 1.0);
                self.round(0.0, 0.0, 0.26, 0.04, 3.3, 3.52, 6, DARK, 0.0);
            }
            SignalA => self.signal(0.0),
            SignalB => self.signal(3.0),
            StopSign => {
                let red = [0.80, 0.10, 0.10];
                self.post(0.0, 0.0, 0.045, -0.5, 2.75, STEEL);
                self.cube([-0.44, 2.06, 0.03], [0.44, 2.88, 0.07], WHITE, 0.0);
                self.cube([-0.38, 2.12, 0.05], [0.38, 2.82, 0.09], red, 0.0);
                self.cube([-0.26, 2.42, 0.07], [0.26, 2.52, 0.105], WHITE, 0.0);
            }
            GuideBlue => self.guide([0.06, 0.22, 0.60]),
            GuideGreen => self.guide([0.05, 0.36, 0.18]),
            Guardrail => {
                for z in [0.0, 0.98] {
                    self.post(0.0, z, 0.045, -0.4, 0.92, [0.72, 0.75, 0.78]);
                }
                for (y0, y1) in [(0.42, 0.52), (0.78, 0.90)] {
                    self.cube([-0.055, y0, 0.0], [0.055, y1, 1.0], WHITE, 0.0);
                }
            }
            Vending => {
                self.cube([-0.34, -0.45, -0.56], [0.34, 0.12, 0.56], DARK, 0.0);
                self.cube([-0.34, 0.10, -0.58], [0.34, 1.92, 0.58], tint(1.0), 0.0);
                self.cube([-0.38, 0.88, -0.48], [-0.33, 1.76, 0.48], [0.92, 0.97, 1.0], 14.0);
                self.cube([-0.37, 0.26, -0.42], [-0.33, 0.54, 0.42], DARK, 0.0);
                self.cube([-0.37, 0.64, -0.44], [-0.33, 0.78, 0.16], [0.22, 0.76, 1.0], 1.0);
            }
            Bench => {
                for z in [-0.76, 0.76] {
                    self.cube([-0.30, -0.35, z - 0.05], [0.28, 0.46, z + 0.05], DARK, 0.0);
                    self.cube([0.20, 0.42, z - 0.05], [0.28, 0.92, z + 0.05], DARK, 0.0);
                }
                for x in [-0.30, -0.10, 0.10] {
                    self.cube([x, 0.45, -0.92], [x + 0.16, 0.51, 0.92], WOOD, 0.0);
                }
                for y in [0.60, 0.77] {
                    self.cube([0.16, y, -0.92], [0.22, y + 0.12, 0.92], WOOD, 0.0);
                }
            }
            Hydrant => {
                let red = [0.72, 0.09, 0.07];
                self.round(0.0, 0.0, 0.19, 0.17, -0.35, 0.12, 6, DARK, 0.0);
                self.round(0.0, 0.0, 0.13, 0.13, 0.1, 0.72, 6, red, 0.0);
                self.round(0.0, 0.0, 0.16, 0.05, 0.72, 0.92, 6, red, 0.0);
                self.cube([-0.22, 0.46, -0.07], [0.22, 0.62, 0.07], [0.85, 0.72, 0.20], 0.0);
            }
            Postbox => {
                let red = [0.76, 0.08, 0.06];
                self.round(0.0, 0.0, 0.15, 0.15, -0.35, 0.55, 6, DARK, 0.0);
                self.round(0.0, 0.0, 0.25, 0.25, 0.5, 1.32, 8, red, 0.0);
                self.round(0.0, 0.0, 0.29, 0.12, 1.32, 1.46, 8, red, 0.0);
                self.cube([-0.27, 1.04, -0.13], [-0.22, 1.10, 0.13], DARK, 0.0);
            }
            Bins => {
                for (z, c) in [(-0.34, [0.16, 0.34, 0.20]), (0.34, [0.16, 0.26, 0.42])] {
                    self.cube([-0.26, -0.3, z - 0.29], [0.26, 0.92, z + 0.29], c, 0.0);
                    self.cube([-0.29, 0.92, z - 0.31], [0.29, 1.02, z + 0.31], DARK, 0.0);
                    self.cube([-0.28, 0.66, z - 0.16], [-0.25, 0.80, z + 0.16], DARK, 0.0);
                }
            }
            Bicycle => {
                for z in [-0.52, 0.52] {
                    // Tyre as a ring of eight pieces
                    let p = |i: i32| {
                        let a = i as f32 * std::f32::consts::FRAC_PI_4;
                        [0.0, 0.33 + a.sin() * 0.31, z + a.cos() * 0.31]
                    };
                    (0..8).for_each(|i| self.bar(p(i), p(i + 1), 0.05, DARK));
                }
                let f = tint(0.9);
                self.bar([0.0, 0.33, -0.52], [0.0, 0.80, -0.18], 0.045, f);
                self.bar([0.0, 0.30, -0.05], [0.0, 0.88, -0.20], 0.045, f);
                self.bar([0.0, 0.30, -0.05], [0.0, 0.78, 0.36], 0.045, f);
                self.bar([0.0, 0.78, -0.18], [0.0, 0.80, 0.36], 0.045, f);
                self.bar([0.0, 0.33, 0.52], [0.0, 0.98, 0.36], 0.045, STEEL);
                self.cube([-0.27, 0.95, 0.30], [0.27, 1.0, 0.36], DARK, 0.0);
                self.cube([-0.08, 0.88, -0.36], [0.08, 0.94, -0.10], DARK, 0.0);
                self.cube([-0.15, 0.72, 0.44], [0.15, 0.94, 0.72], STEEL, 0.0);
            }
            Planter => {
                self.cube([-0.36, -0.35, -0.72], [0.36, 0.44, 0.72], CONCRETE, 0.0);
                self.cube([-0.41, 0.40, -0.77], [0.41, 0.50, 0.77], [0.60, 0.59, 0.56], 0.0);
                self.bush(0.0, -0.36, 0.34, 0.48, 0.56);
                self.bush(0.03, 0.30, 0.36, 0.48, 0.44);
                for (x, z) in [(-0.24, 0.02), (0.22, -0.02), (-0.26, 0.62), (0.24, 0.62), (-0.24, -0.62)] {
                    self.cube([x - 0.08, 0.48, z - 0.08], [x + 0.08, 0.66, z + 0.08], tint(1.0), 0.0);
                }
            }
            BusStop => {
                // Open towards the street
                self.cube([-0.80, -0.4, -1.9], [0.80, 0.06, 1.9], CONCRETE, 0.0);
                for (x, z) in [(0.70, -1.8), (0.70, 1.8), (-0.62, -1.8), (-0.62, 1.8)] {
                    self.post(x, z, 0.05, 0.0, 2.45, DARK);
                }
                self.cube([-0.95, 2.45, -2.0], [0.85, 2.58, 2.0], [0.20, 0.24, 0.30], 0.0);
                self.cube([-0.60, 2.40, -1.2], [0.40, 2.45, 1.2], [1.0, 0.95, 0.84], 0.5);
                self.cube([0.68, 0.35, -1.75], [0.72, 2.2, 0.55], [0.55, 0.72, 0.80], 0.0);
                self.cube([0.62, 0.35, 0.70], [0.74, 2.25, 1.72], tint(1.0), 0.45);
                self.cube([0.22, 0.42, -1.6], [0.62, 0.50, 0.5], WOOD, 0.0);
                for z in [-1.4, 0.3] {
                    self.post(0.42, z, 0.05, 0.0, 0.42, DARK);
                }
                self.post(-0.72, 2.35, 0.04, -0.4, 2.7, STEEL);
                self.round(-0.72, 2.35, 0.30, 0.30, 2.35, 2.42, 8, tint(1.0), 0.0);
                self.cube([-0.94, 1.3, 2.32], [-0.50, 2.0, 2.38], WHITE, 0.0);
            }
            Kiosk => {
                self.cube([-0.95, -0.4, -1.15], [0.95, 0.95, 1.15], tint(0.8), 0.0);
                self.cube([-0.80, 0.95, -1.05], [0.95, 2.35, 1.05], [0.95, 0.82, 0.56], 0.4);
                for (x, z) in [(-0.9, -1.1), (-0.9, 1.1), (0.9, -1.1), (0.9, 1.1)] {
                    self.post(x, z, 0.06, 0.9, 2.4, DARK);
                }
                self.cube([-1.10, 0.92, -1.2], [-0.70, 1.0, 1.2], WOOD, 0.0);
                for i in 0..4 {
                    let z = -0.95 + i as f32 * 0.5;
                    self.cube([-1.05, 1.0, z], [-0.78, 1.16, z + 0.36], [[0.8, 0.2, 0.15], [0.9, 0.7, 0.2], [0.25, 0.5, 0.75], [0.85, 0.85, 0.8]][i], 0.0);
                }
                self.cube([-1.55, 2.38, -1.4], [1.1, 2.56, 1.4], tint(1.0), 0.0);
            }
            CafeSet => {
                self.round(0.0, 0.0, 0.30, 0.28, -0.3, 0.06, 6, DARK, 0.0);
                self.round(0.0, 0.0, 0.03, 0.03, 0.0, 2.35, 4, WHITE, 0.0);
                self.round(0.0, 0.0, 0.42, 0.42, 0.70, 0.75, 8, WHITE, 0.0);
                self.round(0.0, 0.0, 1.25, 0.05, 2.0, 2.45, 8, tint(1.0), 0.0);
                self.round(0.0, 0.0, 1.24, 1.25, 1.90, 2.0, 8, tint(0.75), 0.0);
                for z in [-0.80, 0.80f32] {
                    self.cube([-0.20, 0.42, z - 0.20], [0.20, 0.47, z + 0.20], WOOD, 0.0);
                    let b = z + 0.18 * z.signum();
                    self.cube([-0.20, 0.45, b - 0.03], [0.20, 0.88, b + 0.03], WOOD, 0.0);
                    for x in [-0.16, 0.16] {
                        self.post(x, z, 0.02, -0.1, 0.42, DARK);
                    }
                }
            }
            Crates => {
                self.cube([-0.45, -0.3, -0.70], [0.35, 0.55, 0.05], [0.55, 0.38, 0.21], 0.0);
                self.cube([-0.35, 0.55, -0.60], [0.25, 1.05, -0.05], [0.62, 0.46, 0.28], 0.0);
                self.cube([-0.40, -0.3, 0.14], [0.30, 0.42, 0.78], tint(0.8), 0.0);
                self.cube([-0.38, 0.42, 0.18], [0.24, 0.72, 0.70], [0.60, 0.44, 0.27], 0.0);
            }
            Dumpster => {
                self.cube([-0.62, 0.12, -0.95], [0.62, 1.12, 0.95], tint(0.7), 0.0);
                self.cube([-0.68, 1.10, -1.0], [0.68, 1.24, -0.02], DARK, 0.0);
                self.cube([-0.68, 1.10, 0.02], [0.68, 1.24, 1.0], DARK, 0.0);
                for (x, z) in [(-0.5, -0.8), (0.5, -0.8), (-0.5, 0.8), (0.5, 0.8)] {
                    self.post(x, z, 0.07, -0.3, 0.14, DARK);
                }
            }
            Cone => {
                let o = [0.95, 0.30, 0.05];
                self.cube([-0.20, -0.2, -0.20], [0.20, 0.05, 0.20], DARK, 0.0);
                self.round(0.0, 0.0, 0.15, 0.10, 0.05, 0.32, 6, o, 0.0);
                self.round(0.0, 0.0, 0.10, 0.07, 0.32, 0.48, 6, WHITE, 0.0);
                self.round(0.0, 0.0, 0.07, 0.03, 0.48, 0.70, 6, o, 0.0);
            }
            Pole => {
                self.round(0.0, 0.0, 0.17, 0.11, -0.6, 8.6, 6, [0.46, 0.45, 0.42], 0.0);
                for y in [7.45, 8.15] {
                    self.cube([-0.95, y, -0.05], [0.95, y + 0.10, 0.05], [0.34, 0.33, 0.32], 0.0);
                    for x in [-0.85, 0.0, 0.85] {
                        self.round(x, 0.0, 0.05, 0.035, y + 0.1, y + 0.26, 4, WHITE, 0.0);
                    }
                }
                self.round(0.42, 0.0, 0.25, 0.25, 5.9, 6.9, 8, [0.56, 0.58, 0.60], 0.0);
                self.cube([0.0, 6.2, -0.04], [0.30, 6.3, 0.04], DARK, 0.0);
                // Warning stripes for drivers
                self.round(0.0, 0.0, 0.185, 0.18, 0.6, 1.0, 6, [0.85, 0.65, 0.08], 0.0);
                self.round(0.0, 0.0, 0.18, 0.178, 1.0, 1.2, 6, DARK, 0.0);
            }
            Wires => {
                // From one pole to the next, sagging between them
                for (x, y, sag) in [(-0.85, 8.40, 0.55), (0.0, 8.40, 0.62), (0.85, 8.40, 0.55), (-0.5, 7.70, 0.85), (0.2, 6.65, 0.95)] {
                    let at = |i: i32| {
                        let t = i as f32 / 5.0;
                        [x, y - sag * 4.0 * t * (1.0 - t), t]
                    };
                    for i in 0..5 {
                        let (p, q, w) = (at(i), at(i + 1), 0.022);
                        for s in [1.0f32, -1.0] {
                            self.quad([[p[0], p[1] - w, p[2]], [q[0], q[1] - w, q[2]], [q[0], q[1] + w, q[2]], [p[0], p[1] + w, p[2]]], [s, 0.0, 0.0], [0.05, 0.05, 0.06], 0.0);
                        }
                    }
                }
            }
            Hedge => {
                self.cube([-0.30, -0.4, -0.02], [0.30, 0.80, 1.02], LEAF, 0.0);
                self.cube([-0.24, 0.78, 0.0], [0.24, 1.02, 1.0], LEAF_LIGHT, 0.0);
            }
            Fence => {
                for z in 0..8 {
                    let z = z as f32 * 0.125 + 0.03;
                    self.quad([[-0.02, -0.3, z], [-0.02, -0.3, z + 0.066], [-0.02, 0.92, z + 0.066], [-0.02, 0.92, z]], [-1.0, 0.0, 0.0], tint(1.0), 0.0);
                    self.quad([[0.01, -0.3, z], [0.01, -0.3, z + 0.066], [0.01, 0.92, z + 0.066], [0.01, 0.92, z]], [1.0, 0.0, 0.0], tint(1.0), 0.0);
                }
                for y in [0.24, 0.68] {
                    self.cube([-0.05, y, 0.0], [-0.02, y + 0.08, 1.0], tint(0.8), 0.0);
                }
            }
            GardenWall => {
                self.cube([-0.10, -0.5, 0.0], [0.10, 0.78, 1.0], tint(0.9), 0.0);
                self.cube([-0.15, 0.78, 0.0], [0.15, 0.88, 1.0], CONCRETE, 0.0);
            }
            Shrub => {
                self.bush(0.0, 0.0, 0.50, -0.1, 0.95);
                self.bush(0.32, 0.30, 0.30, -0.1, 0.60);
            }
            Flowers => {
                self.cube([-0.45, -0.3, -0.75], [0.45, 0.12, 0.75], [0.48, 0.44, 0.40], 0.0);
                self.cube([-0.38, 0.0, -0.68], [0.38, 0.15, 0.68], SOIL, 0.0);
                for i in 0..9 {
                    let (x, z) = ((i % 3) as f32 * 0.25 - 0.25, (i / 3) as f32 * 0.44 - 0.44 + (i % 2) as f32 * 0.08);
                    self.cube([x - 0.09, 0.12, z - 0.10], [x + 0.09, 0.26, z + 0.10], LEAF, 0.0);
                    self.cube([x - 0.07, 0.26, z - 0.07], [x + 0.07, 0.38, z + 0.07], if i % 4 == 1 { [0.95, 0.85, 0.35] } else { tint(1.0) }, 0.0);
                }
            }
            Mailbox => {
                self.post(0.0, 0.0, 0.045, -0.4, 0.95, WOOD);
                self.cube([-0.24, 0.92, -0.12], [0.24, 1.18, 0.12], tint(1.0), 0.0);
                self.cube([-0.26, 1.0, -0.10], [-0.23, 1.04, 0.10], DARK, 0.0);
            }
            Aircon => {
                self.cube([-0.17, -0.3, -0.42], [0.17, 0.08, 0.42], CONCRETE, 0.0);
                self.cube([-0.18, 0.08, -0.44], [0.18, 0.82, 0.44], [0.78, 0.78, 0.75], 0.0);
                for x in [-0.185, 0.185] {
                    self.cube([x - 0.012, 0.16, -0.36], [x + 0.012, 0.74, 0.16], [0.30, 0.31, 0.32], 0.0);
                    self.cube([x - 0.02, 0.41, -0.33], [x + 0.02, 0.49, 0.13], [0.55, 0.56, 0.56], 0.0);
                }
            }
            Shed => {
                self.cube([-0.95, -0.4, -1.2], [0.95, 1.85, 1.2], tint(0.8), 0.0);
                self.cube([-1.05, 1.85, -1.3], [1.05, 2.02, 1.3], DARK, 0.0);
                self.cube([-0.99, 0.05, -0.75], [-0.94, 1.7, 0.75], [0.42, 0.42, 0.42], 0.0);
            }
            Fountain => {
                let stone = [0.58, 0.56, 0.52];
                let water = [0.12, 0.36, 0.44];
                self.round(0.0, 0.0, 2.05, 2.05, -0.5, 0.45, 12, stone, 0.0);
                self.round(0.0, 0.0, 1.78, 1.78, 0.40, 0.47, 12, water, 0.0);
                self.round(0.0, 0.0, 0.26, 0.18, 0.4, 1.15, 8, stone, 0.0);
                self.round(0.0, 0.0, 0.30, 0.82, 1.10, 1.32, 10, stone, 0.0);
                self.round(0.0, 0.0, 0.72, 0.72, 1.30, 1.34, 10, water, 0.0);
                self.round(0.0, 0.0, 0.05, 0.12, 1.3, 1.95, 6, [0.72, 0.84, 0.90], 0.0);
                for i in 0..6 {
                    let a = i as f32 * std::f32::consts::TAU / 6.0;
                    let (s, c) = a.sin_cos();
                    self.bar([c * 0.80, 1.30, s * 0.80], [c * 1.05, 0.46, s * 1.05], 0.07, [0.72, 0.84, 0.90]);
                }
            }
            Swing => {
                let f = tint(1.0);
                for z in [-1.5, 1.5] {
                    self.bar([-0.75, -0.3, z], [0.0, 2.25, z], 0.09, f);
                    self.bar([0.75, -0.3, z], [0.0, 2.25, z], 0.09, f);
                }
                self.cube([-0.05, 2.2, -1.55], [0.05, 2.3, 1.55], f, 0.0);
                for (z, lean) in [(-0.7, 0.25), (0.7, -0.1)] {
                    for o in [-0.22, 0.22] {
                        self.bar([0.0, 2.2, z + o], [lean, 0.50, z + o], 0.025, STEEL);
                    }
                    self.cube([lean - 0.12, 0.45, z - 0.26], [lean + 0.12, 0.50, z + 0.26], WOOD, 0.0);
                }
            }
            Slide => {
                let (f, y) = (tint(1.0), [0.92, 0.72, 0.12]);
                for (x, z) in [(-0.4, -1.4), (0.4, -1.4), (-0.4, -0.6), (0.4, -0.6)] {
                    self.post(x, z, 0.05, -0.3, 2.2, f);
                }
                self.cube([-0.45, 1.35, -1.45], [0.45, 1.45, -0.55], y, 0.0);
                self.cube([-0.55, 2.15, -1.55], [0.55, 2.28, -0.45], y, 0.0);
                for i in 0..4 {
                    let h = 0.3 + i as f32 * 0.32;
                    self.cube([-0.35, h, -1.95 + i as f32 * 0.14], [0.35, h + 0.05, -1.80 + i as f32 * 0.14], STEEL, 0.0);
                }
                // The chute, seen from above and from the sides
                self.quad([[-0.30, 1.42, -0.58], [0.30, 1.42, -0.58], [0.30, 0.22, 1.45], [-0.30, 0.22, 1.45]], [0.0, 0.86, 0.51], STEEL, 0.0);
                self.quad([[-0.30, 1.38, -0.58], [0.30, 1.38, -0.58], [0.30, 0.18, 1.45], [-0.30, 0.18, 1.45]], [0.0, -0.86, -0.51], f, 0.0);
                for x in [-0.32, 0.32] {
                    self.bar([x, 1.52, -0.58], [x, 0.32, 1.45], 0.10, f);
                }
            }
            Gazebo => {
                self.round(0.0, 0.0, 1.9, 1.9, -0.5, 0.18, 8, CONCRETE, 0.0);
                for i in 0..8 {
                    let a = (i as f32 + 0.5) * std::f32::consts::FRAC_PI_4;
                    self.post(a.cos() * 1.6, a.sin() * 1.6, 0.06, 0.1, 2.35, WOOD);
                }
                self.round(0.0, 0.0, 2.1, 2.1, 2.32, 2.46, 8, WOOD, 0.0);
                self.round(0.0, 0.0, 2.2, 0.15, 2.46, 3.35, 8, tint(1.0), 0.0);
                self.round(0.0, 0.0, 0.42, 0.42, 0.78, 0.84, 8, WOOD, 0.0);
                self.round(0.0, 0.0, 0.08, 0.08, 0.1, 0.8, 4, DARK, 0.0);
            }
            Clock => {
                self.round(0.0, 0.0, 0.18, 0.12, -0.4, 0.5, 6, DARK, 0.0);
                self.round(0.0, 0.0, 0.06, 0.05, 0.5, 3.0, 6, DARK, 0.0);
                self.cube([-0.12, 2.95, -0.32], [0.12, 3.59, 0.32], DARK, 0.0);
                for s in [-1.0f32, 1.0] {
                    let x = s * 0.125;
                    self.cube([x - 0.01, 3.0, -0.27], [x + 0.01, 3.54, 0.27], [0.95, 0.94, 0.88], 0.4);
                    self.cube([x - 0.02, 3.26, -0.015], [x + 0.02, 3.48, 0.015], DARK, 0.0);
                    self.cube([x - 0.02, 3.25, 0.0], [x + 0.02, 3.28, 0.15], DARK, 0.0);
                }
            }
            RoofUnit => {
                self.cube([-0.95, 0.0, -1.3], [0.95, 0.25, 1.3], DARK, 0.0);
                self.cube([-0.90, 0.25, -1.25], [0.90, 1.45, 1.25], [0.66, 0.67, 0.66], 0.0);
                for z in [-0.62, 0.62] {
                    self.round(0.0, z, 0.52, 0.52, 1.45, 1.60, 8, [0.34, 0.35, 0.36], 0.0);
                    self.round(0.0, z, 0.40, 0.40, 1.60, 1.61, 8, DARK, 0.0);
                    self.cube([-0.93, 0.4, z - 0.45], [-0.89, 1.3, z + 0.45], [0.36, 0.37, 0.38], 0.0);
                }
            }
            WaterTank => {
                for (x, z) in [(-0.8, -0.8), (0.8, -0.8), (-0.8, 0.8), (0.8, 0.8)] {
                    self.post(x, z, 0.08, 0.0, 1.0, STEEL);
                }
                self.cube([-1.0, 0.95, -1.0], [1.0, 1.05, 1.0], STEEL, 0.0);
                self.round(0.0, 0.0, 1.1, 1.1, 1.05, 2.9, 10, tint(1.0), 0.0);
                self.round(0.0, 0.0, 1.15, 0.12, 2.9, 3.4, 10, tint(0.8), 0.0);
                self.cube([1.08, 0.0, -0.18], [1.14, 3.0, 0.18], DARK, 0.0);
            }
            Vent => {
                self.round(0.0, 0.0, 0.20, 0.20, 0.0, 1.0, 6, STEEL, 0.0);
                self.round(0.0, 0.0, 0.36, 0.10, 1.05, 1.38, 6, STEEL, 0.0);
                self.cube([0.35, 0.0, -0.3], [0.85, 0.55, 0.3], [0.55, 0.56, 0.56], 0.0);
            }
            Aerial => {
                self.round(0.0, 0.0, 0.05, 0.03, 0.0, 4.5, 4, STEEL, 0.0);
                for (y, w) in [(4.2, 0.5), (3.9, 0.65), (3.6, 0.8), (3.0, 0.45)] {
                    self.cube([-w, y, -0.015], [w, y + 0.03, 0.015], STEEL, 0.0);
                }
                self.cube([-0.015, 3.6, -0.5], [0.015, 3.64, 0.5], STEEL, 0.0);
            }
            Solar => {
                let n = [0.0, 0.88, 0.47];
                for z in [-1.0, 0.45] {
                    self.quad([[-1.2, 0.85, z], [1.2, 0.85, z], [1.2, 0.25, z + 1.1], [-1.2, 0.25, z + 1.1]], n, [0.04, 0.09, 0.22], 0.0);
                    self.quad([[-1.2, 0.81, z], [1.2, 0.81, z], [1.2, 0.21, z + 1.1], [-1.2, 0.21, z + 1.1]], n.map(|x| -x), STEEL, 0.0);
                    for x in [-0.4, 0.4] {
                        self.quad([[x - 0.02, 0.86, z], [x + 0.02, 0.86, z], [x + 0.02, 0.26, z + 1.1], [x - 0.02, 0.26, z + 1.1]], n, STEEL, 0.0);
                    }
                    for x in [-1.1, 1.1] {
                        self.post(x, z + 0.05, 0.03, 0.0, 0.82, STEEL);
                    }
                }
            }
            StairHut => {
                self.cube([-1.4, 0.0, -1.6], [1.4, 2.5, 1.6], [0.56, 0.55, 0.52], 0.0);
                self.cube([-1.55, 2.5, -1.75], [1.55, 2.68, 1.75], CONCRETE, 0.0);
                self.cube([-0.45, 0.0, 1.58], [0.45, 2.0, 1.64], [0.24, 0.32, 0.36], 0.0);
                self.cube([-0.18, 2.12, 1.60], [0.18, 2.28, 1.70], [1.0, 0.90, 0.70], 1.0);
            }
            DeckPost => {
                self.round(0.0, 0.0, 0.34, 0.31, -2.0, 0.22, 8, CONCRETE, 0.0);
                self.round(0.0, 0.0, 0.155, 0.155, 0.22, 5.8, 8, GIRDER, 0.0);
                self.round(0.0, 0.0, 0.15, 0.50, 5.0, 5.78, 4, GIRDER, 0.0);
                self.cube([-0.5, 5.76, -0.5], [0.5, 5.84, 0.5], GIRDER, 0.0);
            }
            Edging => self.cube([-0.075, -0.10, 0.0], [0.075, 0.13, 1.0], tint(1.0), 0.0),
            WheelStop => self.cube([-0.085, 0.0, 0.0], [0.085, 0.12, 1.0], tint(1.0), 0.0),
            TrackBay => {
                for k in 0..4 {
                    let z = (k as f32 + 0.5) * 0.25;
                    self.cube([-1.28, 0.05, z - 0.05], [1.28, 0.205, z + 0.05], tint(1.0), 0.0);
                    for x in [-0.75, 0.75] {
                        self.cube([x - 0.17, 0.2, z - 0.032], [x + 0.17, 0.222, z + 0.032], [0.12, 0.085, 0.065], 0.0);
                    }
                }
            }
            Catenary | CatenaryLow => {
                let y = |t: f32| if it == CatenaryLow { 5.08 } else { 6.03 - 0.72 * 4.0 * t * (1.0 - t) };
                for (w, line) in [(0.012, (0..=8).map(|i| [0.0, y(i as f32 / 8.0), i as f32 / 8.0]).collect::<Vec<_>>()), (0.012, vec![[0.0, 4.90, 0.0], [0.0, 4.90, 1.0]])] {
                    for p in line.windows(2) {
                        let (p, q) = (p[0], p[1]);
                        for s in [1.0f32, -1.0] {
                            self.quad([[p[0], p[1] - w, p[2]], [q[0], q[1] - w, q[2]], [q[0], q[1] + w, q[2]], [p[0], p[1] + w, p[2]]], [s, 0.0, 0.0], [0.09, 0.07, 0.06], 0.0);
                        }
                    }
                }
            }
            DeckRail => {
                self.bar([0.0, 1.08, 0.0], [0.0, 1.08, 1.0], 0.06, GALV);
                for y in [0.30, 0.55, 0.80] {
                    self.bar([0.0, y, 0.0], [0.0, y, 1.0], 0.022, GALV);
                }
                for z in [0.0, 0.5] {
                    self.cube([-0.028, 0.0, z], [0.028, 1.08, z + 0.014], GALV, 0.0);
                }
            }
            DeckRibs => {
                for x in [-1.25, 1.15] {
                    self.cube([x - 0.05, -0.80, 0.0], [x + 0.05, -0.44, 1.0], GIRDER, 0.0);
                    self.quad([[x - 0.12, -0.81, 0.0], [x + 0.12, -0.81, 0.0], [x + 0.12, -0.81, 1.0], [x - 0.12, -0.81, 1.0]], [0.0, -1.0, 0.0], GIRDER, 0.0);
                }
                for z in [0.0, 0.5] {
                    self.cube([-1.6, -0.62, z], [1.52, -0.45, z + 0.03], GIRDER, 0.0);
                    self.quad([[-1.6, -0.62, z], [1.52, -0.62, z], [1.52, -0.62, z + 0.03], [-1.6, -0.62, z + 0.03]], [0.0, -1.0, 0.0], GIRDER, 0.0);
                }
            }
            BridgeBay => {
                for x in [-1.72f32, 1.72] {
                    self.cube([x - 0.07, 0.5, 0.0], [x + 0.07, 3.15, 0.05], GALV, 0.0);
                    self.bar([x, 0.6, 0.02], [x, 3.05, 0.5], 0.07, GIRDER);
                    self.bar([x, 3.05, 0.5], [x, 0.6, 1.0], 0.07, GIRDER);
                    self.bar([x, 1.8, 0.0], [x, 1.8, 1.0], 0.05, GALV);
                }
                self.cube([-1.75, -0.16, 0.0], [1.75, 0.01, 0.06], GIRDER, 0.0);
                self.quad([[-1.75, -0.16, 0.0], [1.75, -0.16, 0.0], [1.75, -0.16, 0.06], [-1.75, -0.16, 0.06]], [0.0, -1.0, 0.0], GIRDER, 0.0);
                self.bar([0.7, -0.20, 0.0], [0.7, -0.20, 1.0], 0.18, GALV);
            }
            Mast => {
                let w = |y: f32| 0.75 - 0.5 * y / 12.6;
                for i in 0..6 {
                    let (a, b) = (i as f32 * 2.1, (i + 1) as f32 * 2.1);
                    for (x, z) in [(1.0f32, 1.0f32), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)] {
                        self.bar([x * w(a), a, z * w(a)], [x * w(b), b, z * w(b)], 0.11, GALV);
                        self.bar([x * w(a), a, z * w(a)], [-z * w(b), b, x * w(b)], 0.06, GALV);
                    }
                }
                self.round(0.0, 0.0, 0.11, 0.09, 12.0, 20.0, 5, GALV, 0.0);
                for (y, x) in [(14.4, 0.55), (15.8, 0.75), (17.2, 0.9)] {
                    self.bar([-x, y, 0.0], [x, y, 0.0], 0.06, GALV);
                    for e in [-x, x] {
                        self.cube([e - 0.03, y - 0.5, -0.03], [e + 0.03, y + 0.7, 0.03], GALV, 0.0);
                    }
                }
            }
        }
    }

    pub fn all() -> Self {
        let mut m = Self::default();
        for &it in Item::ALL {
            let first = m.indices.len() as i32;
            m.build(it);
            m.parts.push((first, m.indices.len() as i32 - first));
        }
        m
    }
}

/// A building with what is needed to dress it.
#[derive(Clone, Copy, Debug)]
pub struct Site {
    pub lot: NeonLot,
    pub neon: bool,
    /// Half width of the walls, distance from the middle to the front and to the foot of the steps.
    pub hull: [f64; 3],
    /// Height and half width of a flat roof one could stand on.
    pub deck: Option<(f64, f64)>,
}

/// A park: middle, direction to the street, and whether it lies in a big city.
pub type ParkSite = [f64; 4];

#[derive(Default)]
pub struct Furnishing {
    pub items: Vec<f32>,
    pub blocks: Vec<ItemBlock>,
    pub lights: Vec<[f32; 4]>,
    pub colliders: Vec<CylinderCollider>,
    /// Saplings along streets and in gardens: `x, z, height of the ground, tree height`.
    pub trees: Vec<[f64; 4]>,
}

/// Something in the way: a circle or a turned box.
#[derive(Clone, Copy)]
struct Hindrance {
    x: f64,
    z: f64,
    ax: [f64; 2],
    half: [f64; 2],
    r: f64,
}

impl Hindrance {
    fn gap(&self, x: f64, z: f64) -> f64 {
        let (dx, dz) = (x - self.x, z - self.z);
        let u = ((dx * self.ax[0] + dz * self.ax[1]).abs() - self.half[0]).max(0.0);
        let v = ((dx * self.ax[1] - dz * self.ax[0]).abs() - self.half[1]).max(0.0);
        u.hypot(v) - self.r
    }
}

struct Furnisher<'a> {
    out: Furnishing,
    raw: Vec<(Item, [f32; ITEM_STRIDE])>,
    dir: DVec3,
    center: DVec3,
    east: DVec3,
    north: DVec3,
    /// Height of the ground and distance to the nearest kerb.
    ground: &'a dyn Fn(f64, f64) -> (f64, f64),
    segs: Vec<RoadSegment>,
    seg_grid: HashMap<(i32, i32), Vec<u32>>,
    pads: &'a [[f64; 4]],
    taken: HashMap<(i32, i32), Vec<Hindrance>>,
    off_rails: &'a dyn Fn(f64, f64, f64) -> bool,
}

const SQUARE: f64 = 24.0;

fn square(x: f64, z: f64) -> (i32, i32) {
    ((x / SQUARE).floor() as i32, (z / SQUARE).floor() as i32)
}

impl<'a> Furnisher<'a> {
    fn block(&mut self, h: Hindrance) {
        let r = h.half[0].hypot(h.half[1]) + h.r;
        let ((i0, j0), (i1, j1)) = (square(h.x - r, h.z - r), square(h.x + r, h.z + r));
        for i in i0..=i1 {
            for j in j0..=j1 {
                self.taken.entry((i, j)).or_default().push(h);
            }
        }
    }

    fn block_circle(&mut self, x: f64, z: f64, r: f64) {
        self.block(Hindrance { x, z, ax: [1.0, 0.0], half: [0.0; 2], r });
    }

    /// Nothing else within `r`? Things may touch the edge of a neighbouring square, so those are asked, too.
    fn free(&self, x: f64, z: f64, r: f64) -> bool {
        let ((i0, j0), (i1, j1)) = (square(x - r, z - r), square(x + r, z + r));
        (i0..=i1).all(|i| (j0..=j1).all(|j| self.taken.get(&(i, j)).is_none_or(|v| v.iter().all(|h| h.gap(x, z) > r)))) && (self.off_rails)(x, z, r)
    }

    fn in_junction(&self, x: f64, z: f64, margin: f64) -> bool {
        self.pads.iter().any(|p| (x - p[0]).hypot(z - p[1]) < p[2] + margin)
    }

    /// Height of the street or path under a point and how far outside of it the point lies.
    fn street(&self, x: f64, z: f64) -> Option<(f64, f64)> {
        self.seg_grid.get(&square(x, z))?.iter().map(|&i| &self.segs[i as usize]).filter(|s| !s.is_bridge).fold(None, |best: Option<(f64, f64)>, s| {
            let (dx, dz) = (s.x1 - s.x0, s.z1 - s.z0);
            let t = (((x - s.x0) * dx + (z - s.z0) * dz) / (dx * dx + dz * dz).max(1e-6)).clamp(0.0, 1.0);
            let d = (x - s.x0 - dx * t).hypot(z - s.z0 - dz * t) - s.half_w;
            if best.is_none_or(|b| d < b.1) { Some((s.h0 + (s.h1 - s.h0) * t, d)) } else { best }
        })
    }

    /// Is this where cars drive? The outer third of a street is pavement.
    fn in_traffic(&self, x: f64, z: f64) -> bool {
        self.seg_grid.get(&square(x, z)).is_some_and(|v| v.iter().map(|&i| &self.segs[i as usize]).any(|s| {
            !s.is_bridge && s.kind != RoadKind::Alley && s.dist_to_point(x, z) < s.half_w * (s.kind.asphalt_frac() + 0.04)
        }))
    }

    /// Where something put down here stands.
    fn footing(&self, x: f64, z: f64) -> f64 {
        match self.street(x, z) {
            Some((h, d)) if d < 0.25 => h,
            _ => (self.ground)(x, z).0,
        }
    }

    /// Put an item down. `f` is the direction of its z axis in (east, north); its x axis points to the right of it.
    #[allow(clippy::too_many_arguments)]
    fn place(&mut self, it: Item, x: f64, z: f64, h: f64, f: (f64, f64), stretch: f64, rise: f64, size: f64, tint: [f64; 3]) -> DVec3 {
        let up = tangent_to_dir(self.dir, self.east, self.north, x, z);
        let p = up.scale(R_EARTH + h).sub(self.center);
        let v = self.east.scale(f.0).add(self.north.scale(f.1));
        let v = v.sub(up.scale(v.dot(up))).normalize().scale(stretch).add(up.scale(rise));
        self.raw.push(placed(it, p, size, v, tint));
        p
    }

    fn put(&mut self, it: Item, x: f64, z: f64, f: (f64, f64), size: f64, tint: [f64; 3]) -> DVec3 {
        let h = self.footing(x, z);
        self.place(it, x, z, h, f, size, 0.0, size, tint)
    }

    /// Put it down if there is room, and keep the place.
    fn try_put(&mut self, it: Item, x: f64, z: f64, f: (f64, f64), tint: [f64; 3]) -> bool {
        let r = it.radius();
        if !self.free(x, z, r) {
            return false;
        }
        self.put(it, x, z, f, 1.0, tint);
        self.block_circle(x, z, r + 0.15);
        self.solid(it, x, z);
        true
    }

    fn solid(&mut self, it: Item, x: f64, z: f64) {
        let h = self.footing(x, z);
        self.out.colliders.push(CylinderCollider {
            x: x as f32, z: z as f32, radius: (it.radius() * 0.85).max(0.3) as f32, base_h: (h - 1.5) as f32, top_h: (h + it.height()) as f32,
        });
    }

    fn light(&mut self, p: DVec3, x: f64, z: f64, side: (f64, f64), out: f64, up: f64, kind: f32) {
        let u = tangent_to_dir(self.dir, self.east, self.north, x, z);
        let l = p.add(u.scale(up)).add(self.east.scale(side.0 * out)).add(self.north.scale(side.1 * out));
        self.out.lights.push([l.x as f32, l.y as f32, l.z as f32, kind]);
    }

    /// Row of metre pieces (hedge, fence, wall) from `a` to `b`, broken where something is in the way.
    fn row(&mut self, it: Item, a: (f64, f64), b: (f64, f64), tint: [f64; 3]) {
        let len = (b.0 - a.0).hypot(b.1 - a.1);
        let n = (len / if it == Item::Fence { 2.2 } else { 3.4 }).round().max(1.0);
        let (step, f) = (len / n, ((b.0 - a.0) / len, (b.1 - a.1) / len));
        for i in 0..n as i32 {
            let at = |s: f64| (a.0 + f.0 * step * s, a.1 + f.1 * step * s);
            let (p, q, m) = (at(i as f64), at(i as f64 + 1.0), at(i as f64 + 0.5));
            let clear = [p, m, q].iter().all(|c| self.free(c.0, c.1, 0.25) && (self.ground)(c.0, c.1).1 > 0.5 && self.street(c.0, c.1).is_none_or(|s| s.1 > 0.4));
            let (h0, h1) = ((self.ground)(p.0, p.1).0, (self.ground)(q.0, q.1).0);
            if clear && (h1 - h0).abs() < 0.9 {
                self.place(it, p.0, p.1, h0, f, step, h1 - h0, 1.0, tint);
                self.out.colliders.push(CylinderCollider { x: m.0 as f32, z: m.1 as f32, radius: (step * 0.36) as f32, base_h: (h0 - 1.5) as f32, top_h: (h0 + it.height()) as f32 });
            }
        }
    }
}

const PAINT: [[f64; 3]; 10] = [
    [0.86, 0.88, 0.88], [0.74, 0.12, 0.12], [0.12, 0.32, 0.66], [0.90, 0.62, 0.12], [0.16, 0.44, 0.30],
    [0.82, 0.42, 0.54], [0.24, 0.26, 0.30], [0.48, 0.30, 0.62], [0.14, 0.52, 0.60], [0.92, 0.84, 0.62],
];
const PETALS: [[f64; 3]; 6] = [[0.90, 0.30, 0.42], [0.95, 0.72, 0.16], [0.62, 0.36, 0.82], [0.94, 0.94, 0.90], [0.92, 0.42, 0.16], [0.36, 0.46, 0.90]];
const MASONRY: [[f64; 3]; 4] = [[0.66, 0.64, 0.60], [0.56, 0.36, 0.28], [0.74, 0.70, 0.60], [0.48, 0.47, 0.46]];

/// Town around the cell, as far as street furniture is concerned: `(zone 0..3, big city)`, `None` in the open country.
pub type ZoneAt<'a> = &'a dyn Fn(f64, f64) -> Option<(u8, bool)>;

/// Everything small in one cell. `solids` are circles kept free (car parks, stations, landmarks), `trees` the trunks
/// of parks, `decked` tells which kerbs have a pedestrian deck above, `off_rails` keeps the tracks clear.
#[allow(clippy::too_many_arguments)]
pub fn furnish(
    net: &CellRoadNetwork, dir: DVec3, center: DVec3, seed: i32, mobile: bool, ground: &dyn Fn(f64, f64) -> (f64, f64), zone_at: ZoneAt,
    sites: &[Site], parks: &[ParkSite], solids: &[(f64, f64, f64)], trees: &[(f64, f64)], decked: &dyn Fn(usize) -> bool,
    off_rails: &dyn Fn(f64, f64, f64) -> bool,
) -> Furnishing {
    let mut w = Furnisher {
        out: Furnishing::default(), raw: Vec::new(), dir, center, east: net.east, north: net.north, ground,
        segs: net.segments.iter().chain(&net.beyond).copied().collect(), seg_grid: HashMap::default(), pads: &net.junction_pads, taken: HashMap::default(), off_rails,
    };
    for (i, s) in net.segments.iter().chain(&net.beyond).enumerate() {
        let r = s.half_w + 3.0;
        let ((i0, j0), (i1, j1)) = (square(s.x0.min(s.x1) - r, s.z0.min(s.z1) - r), square(s.x0.max(s.x1) + r, s.z0.max(s.z1) + r));
        for a in i0..=i1 {
            for b in j0..=j1 {
                w.seg_grid.entry((a, b)).or_default().push(i as u32);
            }
        }
        // Paths to the doors stay open
        if s.kind == RoadKind::Alley {
            let l = s.len().max(0.01);
            w.block(Hindrance { x: (s.x0 + s.x1) * 0.5, z: (s.z0 + s.z1) * 0.5, ax: [(s.x1 - s.x0) / l, (s.z1 - s.z0) / l], half: [l * 0.5, s.half_w], r: 0.0 });
        }
    }
    for s in sites {
        let (ax, az) = s.lot.axes();
        let [hw, front, foot] = s.hull;
        w.block(Hindrance { x: s.lot.x, z: s.lot.z, ax, half: [hw + 0.1, front + 0.1], r: 0.0 });
        // The steps, and room to walk out of them to the pavement
        let mid = (front + foot + 3.0) * 0.5;
        w.block(Hindrance { x: s.lot.x + az[0] * mid, z: s.lot.z + az[1] * mid, ax, half: [3.0f64.min(hw), (foot + 3.0 - front) * 0.5], r: 0.0 });
    }
    solids.iter().for_each(|s| w.block_circle(s.0, s.1, s.2));
    trees.iter().for_each(|t| w.block_circle(t.0, t.1, 0.7));

    junctions(&mut w, net, mobile);
    if !crate::room_shapes::is_plain() {
        net.islands.iter().for_each(|i| island(&mut w, i, seed, mobile));
    }
    for (i, e) in net.lot_edges.iter().enumerate() {
        if !e.is_bridge && !matches!(e.kind, RoadKind::Highway | RoadKind::Alley) && e.len() > 16.0 {
            street(&mut w, net, e, i as i32, seed, mobile, zone_at, decked(i));
        }
    }
    parks.iter().enumerate().for_each(|(i, p)| park(&mut w, *p, i as i32, seed, mobile));
    for (i, s) in sites.iter().enumerate() {
        let r = |k: i32| hash3a(i as i32, k, 53, seed);
        if let Some((y, half)) = s.deck {
            roof(&mut w, s, y, half, mobile, &r);
        }
        if !mobile {
            around(&mut w, s, &r);
        }
    }
    if !mobile {
        vacant(&mut w, seed, zone_at);
    }
    w.finish()
}

/// What grows and stands in the middle of a roundabout.
fn island(w: &mut Furnisher, i: &crate::road_net::Island, seed: i32, mobile: bool) {
    let r = |k: i32| hash3a((i.x * 2.0) as i32, (i.z * 2.0) as i32, k, seed);
    let spot = |d: f64, turn: f64| {
        let (s, c) = (turn * std::f64::consts::TAU).sin_cos();
        (i.x + c * d, i.z + s * d, (-s, c))
    };
    let put = |w: &mut Furnisher, it: Item, d: f64, turn: f64, size: f64, tint: [f64; 3]| {
        let (x, z, f) = spot(d, turn);
        if (w.off_rails)(x, z, 1.0) && i.height(x, z) > 21.0 {
            w.place(it, x, z, i.height(x, z), f, size, 0.0, size, tint);
        }
    };
    // Flowers in one or two colours, round and round
    let (one, two) = (PETALS[(r(1) * 6.0) as usize % 6], PETALS[(r(2) * 6.0) as usize % 6]);
    let ring = |w: &mut Furnisher, it: Item, d: f64, gap: f64, size: f64| {
        let n = ((d * std::f64::consts::TAU / gap) as i32).max(3);
        for k in 0..n {
            put(w, it, d, (k as f64 + 0.3 * r(20 + k)) / n as f64, size * (0.88 + 0.24 * r(60 + k)), if k % 2 == 0 { one } else { two });
        }
    };
    let solid = |w: &mut Furnisher, x: f64, z: f64, radius: f64, tall: f64| {
        let h = i.height(x, z);
        w.out.colliders.push(CylinderCollider { x: x as f32, z: z as f32, radius: radius as f32, base_h: (h - 1.5) as f32, top_h: (h + tall) as f32 });
    };
    match i.plan {
        0 => {
            put(w, Item::Fountain, 0.0, r(3), 1.2, PAINT[0]);
            solid(w, i.x, i.z, 2.3, 1.6);
            if !mobile {
                ring(w, Item::Flowers, i.r - 2.4, 1.15, 1.0);
            }
        }
        1 => {
            put(w, Item::Clock, 0.0, r(3), 1.25, PAINT[6]);
            solid(w, i.x, i.z, 1.2, 1.2);
            ring(w, Item::Shrub, 1.35, 1.5, 1.15);
            ring(w, Item::Flowers, 2.6, if mobile { 2.2 } else { 1.05 }, 1.0);
        }
        _ => {
            let n = 3 + (r(3) * 3.0) as i32;
            for k in 0..n {
                let (x, z, _) = spot(i.r * (0.36 + 0.22 * r(30 + k)), (k as f64 + 0.5 * r(40 + k)) / n as f64);
                if (w.off_rails)(x, z, 2.5) && i.height(x, z) > 21.0 {
                    w.out.trees.push([x, z, i.height(x, z), 5.0 + 3.0 * r(50 + k)]);
                }
                if !mobile {
                    let t = (k as f64 + 0.55) / n as f64;
                    for q in 0..5 {
                        let it = if q % 2 == 0 { Item::Shrub } else { Item::Flowers };
                        put(w, it, i.r * 0.60 + 0.9 * (q % 2) as f64, t + (q - 2) as f64 * 1.1 / (i.r * 3.8), 1.0 + 0.4 * r(70 + k * 5 + q), one);
                    }
                }
            }
        }
    }
}

/// Trees, bushes and odds and ends on the ground nobody uses.
fn vacant(w: &mut Furnisher, seed: i32, zone_at: ZoneAt) {
    const STEP: f64 = 13.0;
    // Only near streets
    let mut spots: Vec<(i32, i32)> = Vec::new();
    for s in w.segs.iter().filter(|s| s.kind != RoadKind::Highway) {
        let (x, z) = ((s.x0 + s.x1) * 0.5 / STEP, (s.z0 + s.z1) * 0.5 / STEP);
        for i in -4..=4 {
            for j in -4..=4 {
                spots.push((x.floor() as i32 + i, z.floor() as i32 + j));
            }
        }
    }
    spots.sort_unstable();
    spots.dedup();
    for (i, j) in spots {
        let r = |k: i32| hash3a(i, j, k, seed ^ 0x2f1b);
        let (x, z) = ((i as f64 + 0.1 + 0.8 * r(0)) * STEP, (j as f64 + 0.1 + 0.8 * r(1)) * STEP);
        if r(2) > 0.62 || !w.free(x, z, 1.7) || w.in_junction(x, z, 3.0) || w.street(x, z).is_some_and(|s| s.1 < 2.0) {
            continue;
        }
        let Some((zone, neon)) = zone_at(x, z) else { continue };
        let (h, kerb) = (w.ground)(x, z);
        if kerb < 2.0 || h < 21.5 {
            continue;
        }
        let (s, c) = (r(3) * std::f64::consts::TAU).sin_cos();
        let f = (c, s);
        let (petals, paint) = (PETALS[(r(4) * 6.0) as usize % 6], PAINT[(r(4) * 10.0) as usize % 10]);
        let q = r(5);
        if q < if zone == 3 { 0.15 } else if neon { 0.30 } else { 0.42 } {
            if w.free(x, z, 2.6) {
                w.out.trees.push([x, z, h, if neon { 5.4 } else { 6.0 } + 3.6 * r(6)]);
                w.block_circle(x, z, 0.7);
            }
            continue;
        }
        if zone == 3 || neon && q > 0.78 {
            w.try_put([Item::Crates, Item::Dumpster, Item::Crates, Item::Cone, Item::Bins][(r(7) * 5.0) as usize % 5], x, z, f, paint);
            continue;
        }
        // Bushes grow in groups
        for k in 0..2 + (r(8) * 3.0) as i32 {
            let (s, c) = (k as f64 * 2.1 + r(9)).sin_cos();
            let (x, z) = (x + c * 1.25, z + s * 1.25);
            let it = if (k + (r(10) * 3.0) as i32) % 3 == 0 { Item::Flowers } else { Item::Shrub };
            if w.free(x, z, 0.5) && w.street(x, z).is_none_or(|s| s.1 > 0.8) {
                // Beds lie along the slope
                let rise = |a: f64, b: f64| (w.ground)(x + a, z + b).0 - (w.ground)(x - a, z - b).0;
                let (gx, gz) = (rise(0.6, 0.0), rise(0.0, 0.6));
                let steep = gx.hypot(gz);
                let f = if it == Item::Flowers && steep > 0.05 { (-gz / steep, gx / steep) } else { f };
                w.put(it, x, z, f, 0.8 + 0.5 * r(11 + k), petals);
            }
        }
        w.block_circle(x, z, 1.9);
        w.solid(Item::Shrub, x, z);
    }
}

fn junctions(w: &mut Furnisher, net: &CellRoadNetwork, mobile: bool) {
    let white = PAINT[0];
    for (i, arm) in net.prop_junctions.iter().enumerate() {
        // Left kerb of the drivers coming in
        let side = (arm.dz, -arm.dx);
        let f = (arm.dx, arm.dz);
        let at = |off: f64, along: f64| (arm.sx + side.0 * off + arm.dx * along, arm.sz + side.1 * off + arm.dz * along);
        let (x, z) = at(arm.half_w - 0.55, 0.65);
        if (w.ground)(x, z).0 < 21.0 {
            continue;
        }
        w.block_circle(x, z, 0.4);
        w.solid(Item::StopSign, x, z);
        let inward = (-side.0, -side.1);
        if arm.is_roundabout {
            let tall = arm.kind == RoadKind::Highway;
            let p = w.put(if tall { Item::TallLamp } else { Item::StreetLamp }, x, z, f, 1.0, white);
            w.light(p, x, z, inward, if tall { 2.0 } else { 1.4 }, if tall { 7.2 } else { 5.6 }, 1.0);
            if arm.kind != RoadKind::Local {
                let (gx, gz) = at(arm.half_w - 0.5, 11.5);
                w.put(if tall { Item::GuideGreen } else { Item::GuideBlue }, gx, gz, f, 1.0, white);
                w.block_circle(gx, gz, 0.4);
            }
        } else if let Some(phase) = arm.signal {
            let p = w.put(if phase == 0 { Item::SignalA } else { Item::SignalB }, x, z, f, 1.0, white);
            w.light(p, x, z, inward, 2.5, 4.7, 2.0);
            if !mobile {
                for k in 0..3 {
                    let s = 2.2 + k as f64 * 1.8;
                    let (a, b) = (at(arm.half_w - 0.30, s), at(arm.half_w - 0.30, s + 1.8));
                    let (h0, h1) = (w.footing(a.0, a.1), w.footing(b.0, b.1));
                    w.place(Item::Guardrail, a.0, a.1, h0, f, 1.8, (h1 - h0).clamp(-0.6, 0.6), 1.0, white);
                    for m in [0.3, 1.1] {
                        let c = at(arm.half_w - 0.30, s + m);
                        w.out.colliders.push(CylinderCollider { x: c.0 as f32, z: c.1 as f32, radius: 0.12, base_h: (h0 - 1.5) as f32, top_h: (h0 + 1.0) as f32 });
                    }
                    let c = at(arm.half_w - 0.30, s + 0.9);
                    w.block_circle(c.0, c.1, 0.9);
                }
            }
            let (gx, gz) = at(arm.half_w - 0.45, 8.8);
            if arm.kind == RoadKind::Arterial && i % 2 == 0 && !w.in_junction(gx, gz, 2.0) {
                w.put(Item::GuideBlue, gx, gz, f, 1.0, white);
                w.block_circle(gx, gz, 0.4);
            }
        } else {
            w.put(Item::StopSign, x, z, f, 1.0, white);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn street(w: &mut Furnisher, net: &CellRoadNetwork, e: &RoadSegment, i: i32, seed: i32, mobile: bool, zone_at: ZoneAt, decked: bool) {
    let len = e.len();
    let (dx, dz) = ((e.x1 - e.x0) / len, (e.z1 - e.z0) / len);
    let main = e.kind == RoadKind::Arterial;
    // Point `s` along the street, `off` outside of its middle on one side, and the way things face there
    // (their left, -x, is the street)
    let at = |side: f64, s: f64, off: f64| {
        let (x, z, dx, dz) = net.on_stretch(i as usize, s / len);
        (x + dz * side * off, z - dx * side * off)
    };
    let facing = |side: f64, s: f64| {
        let (_, _, dx, dz) = net.on_stretch(i as usize, s / len);
        (dx * side, dz * side)
    };
    let Some((_, neon)) = zone_at((e.x0 + e.x1) * 0.5, (e.z0 + e.z1) * 0.5) else { return };
    let white = PAINT[0];

    // Poles carry the wires along one side of the quiet streets of small towns
    let wired = !neon && !main && hash3a(i / 3, 5, 71, seed) < 0.75;
    let pole_side = if hash3a((e.x0 * dz - e.z0 * dx) as i32 / 40, 7, 71, seed) < 0.5 { 1.0 } else { -1.0 };
    if wired {
        let n = (len / 27.0).round().max(1.0);
        let spots: Vec<_> = (0..=n as i32).map(|k| {
            let s = 1.0 + (len - 2.0) * k as f64 / n;
            (k, s, at(pole_side, s, e.half_w - 0.12))
        }).collect();
        let mut last: Option<(f64, f64, f64)> = None;
        for (k, s, (x, z)) in spots {
            let end = k == n as i32;
            // The next stretch puts up the pole at its own start
            let h = w.footing(x, z);
            if (!end || w.in_junction(x, z, 9.0)) && !w.in_traffic(x, z) {
                w.place(Item::Pole, x, z, h, facing(pole_side, s), 1.0, 0.0, 1.0, white);
                w.block_circle(x, z, 0.35);
                w.solid(Item::Pole, x, z);
            }
            if let Some((ax, az, ah)) = last {
                let l = (x - ax).hypot(z - az);
                w.place(Item::Wires, ax, az, ah, ((x - ax) / l, (z - az) / l), l, h - ah, 1.0, white);
            }
            last = Some((x, z, h));
        }
    }

    // Bus stops, where there is room behind the pavement
    if main && hash3a(i, 31, 71, seed) < 0.4 {
        for (side, part) in [(1.0, 0.3), (-1.0, 0.7), (1.0, 0.6), (-1.0, 0.4)] {
            let (x, z) = at(side, len * part, e.half_w + 1.0);
            if zone_at(x, z).is_some_and(|q| q.0 != 3) && w.free(x, z, 1.9) && !w.in_junction(x, z, 3.0) && w.street(x, z).is_none_or(|q| q.1 > 0.5) {
                let (h, r) = (w.footing(at(side, len * part, e.half_w - 0.2).0, at(side, len * part, e.half_w - 0.2).1), hash3a(i, 32, 71, seed));
                w.place(Item::BusStop, x, z, h, facing(side, len * part), 1.0, 0.0, 1.0, PAINT[1 + (r * 8.0) as usize % 8]);
                w.solid(Item::Bench, x, z);
                w.block_circle(x, z, 2.2);
                break;
            }
        }
    }

    // Lamps, taking turns
    let gap = if mobile { 52.0 } else if main { 30.0 } else { 38.0 };
    let n = (len / gap * 2.0).round().max(1.0) as i32;
    for k in 0..n {
        let s = len * (k as f64 + 0.5) / n as f64;
        let side = if (i + k) & 1 == 0 { 1.0 } else { -1.0 };
        if k & 1 == 1 && !main {
            continue;
        }
        let (x, z) = at(side, s, e.half_w - 0.35);
        let Some((zone, _)) = zone_at(x, z) else { continue };
        if w.in_junction(x, z, 2.0) || !w.free(x, z, 0.3) || w.in_traffic(x, z) {
            continue;
        }
        let tall = main || zone == 3;
        let it = if tall { Item::TallLamp } else { Item::StreetLamp };
        let f = facing(side, s);
        let p = w.put(it, x, z, f, 1.0, white);
        w.light(p, x, z, (-f.1, f.0), if tall { 2.0 } else { 1.4 }, if tall { 7.25 } else { 5.65 }, (main || zone != 2) as i32 as f32);
        w.solid(it, x, z);
        w.block_circle(x, z, 0.4);
    }

    // Trees along the wide streets
    if main && !decked && !mobile {
        for side in [1.0, -1.0] {
            let n = (len / 13.0) as i32;
            for k in 0..n {
                let (x, z) = at(side, len * (k as f64 + 0.5) / n as f64 + 1.5, e.half_w - 0.15);
                if zone_at(x, z).is_some_and(|q| q.0 != 3) && w.free(x, z, 1.5) && !w.in_junction(x, z, 4.0) && !w.in_traffic(x, z) {
                    let v = hash3a(i, k, 81 + side as i32, seed);
                    let h = w.footing(x, z);
                    w.out.trees.push([x, z, h, 5.6 + 1.6 * v]);
                    w.block_circle(x, z, 0.5);
                }
            }
        }
    }

    // What stands about
    let step = if mobile { 11.0 } else { 4.6 };
    for side in [1.0, -1.0] {
        for k in 0..((len - 4.0) / step) as i32 {
            let r = |n: i32| hash3a(i, k * 2 + (side > 0.0) as i32, n, seed ^ 0x5bd1);
            let s = 3.0 + (k as f64 + 0.6 * r(1)) * step;
            let (mx, mz) = at(side, s, e.half_w);
            let Some((zone, _)) = zone_at(mx, mz) else { continue };
            use Item::*;
            let odds: &[(Item, f64)] = match zone {
                0 => &[(Planter, 0.17), (Vending, 0.07), (Bicycle, 0.13), (Bins, 0.06), (Bench, 0.07), (CafeSet, 0.05), (Postbox, 0.015), (Kiosk, 0.02), (Clock, 0.012)],
                1 => &[(Planter, 0.13), (Vending, 0.08), (Bicycle, 0.16), (Bins, 0.06), (CafeSet, 0.10), (Crates, 0.05), (Bench, 0.05), (Postbox, 0.02), (Kiosk, 0.02)],
                2 => &[(Vending, 0.035), (Planter, 0.05), (Bicycle, 0.05), (Bench, 0.04), (Bins, 0.04), (Hydrant, 0.03), (Postbox, 0.015)],
                _ => &[(Crates, 0.08), (Cone, 0.07), (Dumpster, 0.05), (Vending, 0.03), (Bicycle, 0.03)],
            };
            let mut pick = r(2);
            let Some(it) = odds.iter().find(|o| { pick -= o.1; pick < 0.0 }).map(|o| o.0) else { continue };
            // Just outside of the pavement; narrow things may stand on its edge
            let depth = match it {
                Vending | Bench | Planter | Hydrant | Postbox | Bins | Clock | Cone => 0.36,
                Kiosk | CafeSet => 1.1,
                _ => 0.5,
            };
            let spot = [depth + 0.1, -0.12].into_iter().map(|o| at(side, s, e.half_w + o)).enumerate().find(|(n, p)| {
                (*n == 0 || depth < 0.4) && w.free(p.0, p.1, it.radius()) && !w.in_junction(p.0, p.1, 1.5) && (w.footing(p.0, p.1) - w.footing(mx, mz)).abs() < 0.35
            });
            let Some((_, (x, z))) = spot else { continue };
            // Not on the asphalt of a side street
            if w.in_traffic(x, z) || w.street(x, z).is_some_and(|q| q.1 < -0.6) {
                continue;
            }
            let paint = PAINT[(r(3) * 10.0) as usize % 10];
            let paint = match it {
                Vending => PAINT[[0, 0, 1, 2][(r(3) * 4.0) as usize % 4]],
                Planter => PETALS[(r(3) * 6.0) as usize % 6],
                _ => paint,
            };
            if it == Bicycle {
                // A few of them side by side
                let g = facing(side, s);
                for b in 0..1 + (r(4) * 4.0) as i32 {
                    let (x, z) = at(side, s + b as f64 * 0.62, e.half_w + depth + 0.25);
                    if w.free(x, z, 0.28) && w.street(x, z).is_none_or(|q| q.1 > -0.4) {
                        w.put(it, x, z, (g.1, -g.0), 1.0, PAINT[(r(5 + b) * 10.0) as usize % 10]);
                        w.block_circle(x, z, 0.28);
                    }
                }
                continue;
            }
            let f = facing(side, s);
            w.put(it, x, z, f, 1.0, paint);
            if it == Vending {
                let h = w.footing(x, z);
                let p = tangent_to_dir(w.dir, w.east, w.north, x, z).scale(R_EARTH + h).sub(w.center);
                w.light(p, x, z, (-f.1, f.0), 0.65, 1.35, 8.0);
            }
            w.solid(it, x, z);
            w.block_circle(x, z, it.radius() + 0.25);
        }
    }
}

/// A square with a path, seats, light and something to look at or to play with. The front half is left to strollers.
fn park(w: &mut Furnisher, p: ParkSite, i: i32, seed: i32, mobile: bool) {
    let [cx, cz, fx, fz] = p;
    let r = |k: i32| hash3a(i, k, 61, seed ^ (cx * 3.0) as i32);
    let at = |a: f64, f: f64| (cx + fz * a + fx * f, cz - fx * a + fz * f);
    let f = (fx, fz);
    let fits = |w: &Furnisher, x: f64, z: f64, rad: f64| w.free(x, z, rad) && (w.ground)(x, z).1 > rad + 0.3 && w.street(x, z).is_none_or(|s| s.1 > rad);

    let paint = PAINT[1 + (r(1) * 8.0) as usize];
    let pieces: &[(Item, f64, f64)] = match (r(0) * 4.0) as i32 {
        0 => &[(Item::Fountain, 0.0, -4.4)],
        1 => &[(Item::Gazebo, 0.0, -4.6)],
        2 => &[(Item::Swing, -2.6, -4.8), (Item::Slide, 2.6, -4.6)],
        _ => &[(Item::Clock, 0.0, -3.2), (Item::Flowers, -1.1, -4.4), (Item::Flowers, 1.1, -4.4)],
    };
    for (n, &(it, a, d)) in pieces.iter().enumerate() {
        let (x, z) = at(a, d);
        if fits(w, x, z, it.radius()) {
            w.try_put(it, x, z, f, if it == Item::Flowers { PETALS[(r(2 + n as i32) * 6.0) as usize % 6] } else { paint });
        }
    }
    for (side, d) in [(-1.0, -1.5), (1.0, -1.5), (-1.0, 3.5), (1.0, 3.5)] {
        let (x, z) = at(side * 6.2, d);
        if fits(w, x, z, 0.9) {
            // Looking at the middle
            w.try_put(Item::Bench, x, z, (fx * side, fz * side), PAINT[0]);
        }
    }
    for side in [-1.0, 1.0] {
        let (x, z) = at(side * 1.7, 5.4 * side);
        if fits(w, x, z, 0.3) && w.try_put(Item::ParkLamp, x, z, f, PAINT[0]) {
            let h = w.footing(x, z);
            let p = tangent_to_dir(w.dir, w.east, w.north, x, z).scale(R_EARTH + h).sub(w.center);
            w.light(p, x, z, f, 0.0, 3.1, 0.0);
        }
    }
    if mobile {
        return;
    }
    for k in 0..6 {
        let (x, z) = at((r(20 + k) - 0.5) * 15.0, -1.0 - 6.5 * r(30 + k));
        let it = if k & 1 == 0 { Item::Shrub } else { Item::Flowers };
        if fits(w, x, z, 0.8) {
            w.try_put(it, x, z, (fz, -fx), PETALS[(r(40 + k) * 6.0) as usize % 6]);
        }
    }
    let q = 8.3;
    for (a, b) in [((-q, -q), (q, -q)), ((-q, -q), (-q, 6.0)), ((q, -q), (q, 6.0))] {
        w.row(Item::Hedge, at(a.0, a.1), at(b.0, b.1), PAINT[0]);
    }
}

/// Machinery on a flat roof: `y` above the floor of the building, `half` the half width of the roof.
fn roof(w: &mut Furnisher, s: &Site, y: f64, half: f64, mobile: bool, r: &dyn Fn(i32) -> f64) {
    use Item::*;
    let (ax, az) = s.lot.axes();
    let h = s.lot.base_h + y;
    let room = half - 1.9;
    if room < 1.0 {
        return;
    }
    // Quarters of the roof, one thing in each
    let first = if r(1) < 0.5 { StairHut } else { WaterTank };
    let rest = [RoofUnit, Vent, Solar, Aerial, RoofUnit, Solar, Vent];
    let n = if mobile { 2 } else if half > 9.0 { 8 } else { 4 };
    for k in 0..n {
        let it = if k == 0 { first } else { rest[(r(10 + k) * 7.0) as usize % 7] };
        let ring = if k < 4 { 0.72 } else { 0.24 };
        let (u, v) = ([-1.0, 1.0, 1.0, -1.0][k as usize % 4] * room * ring, [-1.0, -1.0, 1.0, 1.0][k as usize % 4] * room * ring);
        let (u, v) = (u + (r(20 + k) - 0.5) * 0.8, v + (r(30 + k) - 0.5) * 0.8);
        let f = if r(40 + k) < 0.5 { (az[0], az[1]) } else { (ax[0], ax[1]) };
        w.place(it, s.lot.x + ax[0] * u + az[0] * v, s.lot.z + ax[1] * u + az[1] * v, h, f, 1.0, 0.0, 1.0, PAINT[[0, 9, 8, 6][(r(50 + k) * 4.0) as usize % 4]]);
    }
}

/// Gardens of the houses, and what piles up along the walls of the other buildings.
fn around(w: &mut Furnisher, s: &Site, r: &dyn Fn(i32) -> f64) {
    use Item::*;
    let (ax, az) = s.lot.axes();
    let [hw, front, foot] = s.hull;
    let at = |u: f64, v: f64| (s.lot.x + ax[0] * u + az[0] * v, s.lot.z + ax[1] * u + az[1] * v);
    let (right, ahead) = ((ax[0], ax[1]), (az[0], az[1]));
    let left = (-ax[0], -ax[1]);
    let outside = |w: &Furnisher, x: f64, z: f64, rad: f64| (w.ground)(x, z).1 > rad + 0.2 && w.street(x, z).is_none_or(|q| q.1 > rad + 0.1);
    let set = |w: &mut Furnisher, it: Item, u: f64, v: f64, f: (f64, f64), c: [f64; 3]| {
        let (x, z) = at(u, v);
        // Not where the ground falls away from the wall
        if outside(w, x, z, it.radius()) && (w.footing(x, z) - s.lot.base_h).abs() < 1.6 {
            w.try_put(it, x, z, f, c);
        }
    };
    let house = matches!(s.lot.arch, 5 | 6 | 8) || s.lot.zone == 2 && !s.neon && s.lot.height < 14.0;
    if house {
        let (u, v) = (hw + 2.4, front + 1.7);
        let kind = [Hedge, Fence, GardenWall, Hedge, Fence][(r(1) * 5.0) as usize % 5];
        let c = match kind {
            GardenWall => MASONRY[(r(2) * 4.0) as usize % 4],
            _ => [[0.88, 0.88, 0.84], [0.50, 0.33, 0.19], [0.36, 0.24, 0.15]][(r(2) * 3.0) as usize % 3],
        };
        if r(3) < 0.85 {
            let front = [((-u, v), (-hw * 0.3 - 1.8, v)), ((hw * 0.3 + 1.8, v), (u, v))];
            // The detached house brings a fence of its own along the front
            let n = if s.lot.arch == 5 { 0 } else { 2 };
            for &(a, b) in [((-u, -v), (u, -v)), ((-u, -v), (-u, v)), ((u, -v), (u, v))].iter().chain(&front[..n]) {
                w.row(kind, at(a.0, a.1), at(b.0, b.1), c);
            }
        }
        let side = if r(4) < 0.5 { -1.0 } else { 1.0 };
        set(w, Mailbox, side * 3.4, foot + 0.6, right, PAINT[(r(5) * 10.0) as usize % 10]);
        for k in 0..4 {
            let u = (hw * 0.55 + 0.9 * (k / 2) as f64) * if k & 1 == 0 { -1.0 } else { 1.0 };
            let it = if r(10 + k) < 0.5 { Flowers } else { Shrub };
            set(w, it, u, front + 0.85, right, PETALS[(r(15 + k) * 6.0) as usize % 6]);
        }
        set(w, Aircon, -side * (hw + 0.45), front * 0.3, if side < 0.0 { left } else { right }, PAINT[0]);
        if r(6) < 0.35 {
            set(w, Shed, side * (hw + 0.6), -front - 2.0, ahead, PAINT[[0, 4, 8, 9][(r(7) * 4.0) as usize % 4]]);
        }
        if r(8) < 0.5 {
            set(w, Bicycle, side * (hw + 0.55), front * 0.5, ahead, PAINT[(r(9) * 10.0) as usize % 10]);
        }
        let (x, z) = at(-side * (hw + 1.0), -front - 1.2);
        if r(19) < 0.45 && outside(w, x, z, 1.0) && w.free(x, z, 1.2) {
            let h = (w.ground)(x, z).0;
            w.out.trees.push([x, z, h, 4.4 + 2.2 * r(18)]);
            w.block_circle(x, z, 0.6);
        }
        return;
    }
    // Service side of shops, offices and works
    let trade = s.lot.zone;
    for k in 0..6 {
        let side = if k & 1 == 0 { -1.0 } else { 1.0 };
        let v = front * (0.75 - 0.55 * (k / 2) as f64 + 0.2 * (r(20 + k) - 0.5));
        let q = r(30 + k);
        let it = if q < 0.36 { Aircon } else if q < 0.48 { Bins } else if q < 0.62 { Crates } else if q < 0.70 { Dumpster } else if q < 0.78 && trade != 3 { Bicycle } else if trade == 2 && q < 0.95 { Shrub } else { continue };
        let f = match it {
            Bicycle => ahead,
            // Backs to the wall
            _ if side < 0.0 => ahead,
            _ => (-ahead.0, -ahead.1),
        };
        set(w, it, side * (hw + it.radius().min(0.7) + 0.15), v, f, PAINT[(r(40 + k) * 10.0) as usize % 10]);
    }
}

impl Furnisher<'_> {
    fn finish(self) -> Furnishing {
        let mut out = self.out;
        sort_blocks(self.raw, &mut out.items, &mut out.blocks);
        out
    }
}

/// An item and its instance.
pub type Placed = (Item, [f32; ITEM_STRIDE]);

/// Instance at `p` from the cell centre; `v` is the direction of its z axis, as long as it is stretched.
pub fn placed(it: Item, p: DVec3, size: f64, v: DVec3, tint: [f64; 3]) -> Placed {
    let q = |c: f64| (c.clamp(0.0, 1.0) * 31.0).round() as f32;
    let code = it as u8 as f32 * TINTS + q(tint[0]) * 1024.0 + q(tint[1]) * 32.0 + q(tint[2]);
    (it, [p.x as f32, p.y as f32, p.z as f32, size as f32, v.x as f32, v.y as f32, v.z as f32, code])
}

/// Sort into blocks, behind those already there. Things seen from far away have blocks of their own.
pub fn sort_blocks(mut raw: Vec<Placed>, items: &mut Vec<f32>, blocks: &mut Vec<ItemBlock>) {
    const BLOCK: f32 = 90.0;
    let key = |i: &Placed| (i.0.reach() > 1000.0, [0, 1, 2].map(|k| (i.1[k] / BLOCK).floor() as i16));
    raw.sort_by_key(|i| key(i));
    items.reserve(raw.len() * ITEM_STRIDE);
    for g in raw.chunk_by(|a, b| key(a) == key(b)) {
        let first = (items.len() / ITEM_STRIDE) as u32;
        let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
        let mut reach = 0.0f32;
        for (it, p) in g {
            items.extend_from_slice(p);
            reach = reach.max(it.reach());
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        // Spans of wire reach out of their block
        let more = if g.iter().any(|(it, _)| matches!(it, Item::Catenary | Item::CatenaryLow)) { 46.0 } else { 9.0 };
        let radius = (0..3).map(|k| (hi[k] - lo[k]).powi(2)).sum::<f32>().sqrt() * 0.5 + if reach > 1000.0 { 34.0 } else { more };
        blocks.push(ItemBlock { first, count: g.len() as u32, center: [0, 1, 2].map(|k| (lo[k] + hi[k]) * 0.5), radius, reach });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Bushes and flower beds stand on the ground as it is drawn, also where a road is cut into a slope.
    #[test]
    fn bushes_stand_on_the_drawn_ground() {
        use crate::tiles::{build_body_tile, face_spot, sphere_dir_to_tile_key, BodyKind, FINEST, TERRAIN_STRIDE_FLOATS};
        const N: usize = 29;
        let mut off: Vec<(f64, Item, f64, f64)> = Vec::new();
        for (lat, lon) in [(54.153057f64, 0.963561f64), (44.365, -120.595), (30.7, -109.9)] {
            let (la, lo) = (lat.to_radians(), lon.to_radians());
            let key = sphere_dir_to_tile_key(DVec3::new(la.cos() * lo.cos(), la.sin(), la.cos() * lo.sin()), crate::scatter::SCATTER_LEVEL);
            let s = crate::scatter::build_tile_scatter(key, false).1;
            let mut tiles = HashMap::default();
            for p in s.items.chunks(ITEM_STRIDE) {
                let code = (p[7] / TINTS) as u8;
                let Some(it) = [Item::Shrub, Item::Flowers].into_iter().find(|i| *i as u8 == code) else { continue };
                let q = s.collider.center.add(DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64));
                let d = q.normalize();
                let k = sphere_dir_to_tile_key(d, FINEST);
                let t = tiles.entry(k).or_insert_with(|| build_body_tile(k, N, BodyKind::Earth));
                let (_, u, v) = face_spot(d);
                let at = |u: f64, i: u32| { let q = ((u + 1.0) * 0.5 * (1u64 << FINEST) as f64 - i as f64) * (N - 1) as f64; ((q.floor() as usize).min(N - 2), q - q.floor()) };
                let ((i, a), (j, b)) = (at(u, k.ix), at(v, k.iy));
                let h = |i: usize, j: usize| {
                    let k = ((j + 1) * (N + 2) + i + 1) * TERRAIN_STRIDE_FLOATS;
                    t.center.add(DVec3::new(t.vertices[k] as f64, t.vertices[k + 1] as f64, t.vertices[k + 2] as f64)).len()
                };
                let g = if a > b { h(i, j) * (1.0 - a) + h(i + 1, j) * (a - b) + h(i + 1, j + 1) * b } else { h(i, j) * (1.0 - b) + h(i, j + 1) * (b - a) + h(i + 1, j + 1) * a };
                off.push((q.len() - g, it, d.y.asin().to_degrees(), d.z.atan2(d.x).to_degrees()));
            }
        }
        off.sort_by(|a, b| b.0.total_cmp(&a.0));
        let n = off.len();
        println!("BUSHES {n}: {:?}", [0.0, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.95].map(|q| off[(q * n as f64) as usize].0));
        // A few stand on islands and in gardens a step higher
        let wrong = off.iter().filter(|o| o.0.abs() > 0.05).count();
        assert!(n > 1000 && wrong * 16 < n, "{wrong} of {n}");
    }

    /// Lamps, trees, poles and whatever else stands along the streets keep off the lanes, also where these bend.
    #[test]
    fn nothing_stands_in_the_traffic() {
        for (lat, lon) in [(30.7f64, -109.9f64), (44.365, -120.595), (35.0, 139.0), (0.0, -150.0)] {
            let mid = crate::settlement::city_cell_near(lat, lon);
            let (mut lanes, mut things) = (Vec::new(), Vec::new());
            let mut home: Option<(DVec3, DVec3, DVec3)> = None;
            for (dx, dy) in (-4i32..=4).flat_map(|x| (-4i32..=4).map(move |y| (x, y))) {
                let k = crate::tiles::TileKey { ix: (mid.ix as i32 + dx) as u32, iy: (mid.iy as i32 + dy) as u32, ..mid };
                let c = crate::scatter::build_tile_scatter(k, false).1.collider;
                let d = c.center.normalize();
                let (o, e, n) = *home.get_or_insert((d, c.east, c.north));
                let at = |x: f64, z: f64| crate::city_plan::dir_to_tangent(o, e, n, tangent_to_dir(d, c.east, c.north, x, z));
                for s in c.segments.iter().filter(|s| !s.is_bridge && s.kind != RoadKind::Alley) {
                    let ((x0, z0), (x1, z1)) = (at(s.x0, s.z0), at(s.x1, s.z1));
                    lanes.push(RoadSegment { x0, z0, x1, z1, ..*s });
                }
                for q in &c.cylinders {
                    let (x, z) = at(q.x as f64, q.z as f64);
                    things.push((x, z, q.base_h as f64, q.top_h as f64, q.radius));
                }
            }
            let mut grid: HashMap<(i32, i32), Vec<usize>> = HashMap::default();
            for (i, s) in lanes.iter().enumerate() {
                let r = s.half_w;
                let ((i0, j0), (i1, j1)) = (square(s.x0.min(s.x1) - r, s.z0.min(s.z1) - r), square(s.x0.max(s.x1) + r, s.z0.max(s.z1) + r));
                for c in (i0..=i1).flat_map(|a| (j0..=j1).map(move |b| (a, b))) {
                    grid.entry(c).or_default().push(i);
                }
            }
            let mut bad = Vec::new();
            for t in &things {
                for s in grid.get(&square(t.0, t.1)).into_iter().flatten().map(|&i| &lanes[i]) {
                    let d = s.dist_to_point(t.0, t.1);
                    let h = (s.h0 + s.h1) * 0.5;
                    if d < s.half_w * s.kind.asphalt_frac() - 0.1 && t.2 < h + 2.5 && t.3 > h + 0.4 {
                        bad.push((t.4, t.3 - t.2, s.kind, d, t.0 as i32, t.1 as i32));
                        break;
                    }
                }
            }
            // Towers stand at the end of their own road
            bad.retain(|b| b.0 < 20.0);
            println!("IN TRAFFIC {} of {} things at {lat} {lon}: {:?}", bad.len(), things.len(), &bad[..bad.len().min(14)]);
            assert!(bad.len() * 100_000 <= things.len());
        }
    }

    #[test]
    fn every_item_has_a_small_sound_mesh() {
        let m = ItemMeshes::all();
        assert_eq!(m.parts.len(), Item::ALL.len());
        assert!(m.verts.len() / 10 < u16::MAX as usize);
        assert!(m.verts.iter().all(|v| v.is_finite()));
        for (it, &(first, n)) in Item::ALL.iter().zip(&m.parts) {
            assert!(n > 0 && n <= 1500, "{it:?}: {n} indices");
            for t in m.indices[first as usize..(first + n) as usize].chunks_exact(3) {
                let p = |i: usize, o: usize| [0, 1, 2].map(|k| m.verts[t[i] as usize * 10 + o + k] as f64);
                let (a, b, c, nr) = (p(0, 0), p(1, 0), p(2, 0), p(0, 3));
                let v = |a: [f64; 3]| DVec3::new(a[0], a[1], a[2]);
                let x = v(b).sub(v(a)).cross(v(c).sub(v(a)));
                assert!((v(nr).len() - 1.0).abs() < 0.03, "{it:?}: normal {nr:?}");
                assert!(x.dot(v(nr)) <= 1e-5, "{it:?}: face looks inwards");
                assert!(a[1] <= it.height() + 1.0 || matches!(it, Item::Wires | Item::Catenary | Item::CatenaryLow), "{it:?} is taller than it says");
            }
        }
        // The code keeps kind and tint apart
        for &it in Item::ALL {
            assert_eq!(kind_of(it as u8 as f32 * TINTS + 32767.0), it as usize);
        }
    }
}
