//! What is inside a walk-in building: furniture for the trade that is carried on there, and the places where people
//! work, shop, eat or rest between it. The mesh, the collisions and the people all ask for the same plan.
//!
//! Building coordinates: `x` along the front, `z` towards the street, `y` up from the base. A lane along `x = 0`
//! from the door to the back stays free; every place is reached from it across a gap between two rows.

use crate::hero_building::EnterableSpec;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Facility {
    Office,
    Bank,
    Grocery,
    Boutique,
    Restaurant,
    Market,
    Home,
    Lobby,
    Factory,
    Warehouse,
}

/// What somebody does at a place.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Act {
    Type,
    Meet,
    Eat,
    Rest,
    Sleep,
    Browse,
    Pay,
    Serve,
    Cook,
    Operate,
    /// Off to the storeys above, or into the back rooms.
    Lift,
}

impl Act {
    pub fn seated(self) -> bool {
        matches!(self, Act::Type | Act::Meet | Act::Eat | Act::Rest)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Spot {
    pub p: [f64; 3],
    pub face: (f64, f64),
    /// The gap that leads from here to the lane.
    pub gap: f64,
    pub act: Act,
    pub staff: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct Brick {
    pub a: [f64; 3],
    pub b: [f64; 3],
    pub mat: f32,
}

/// Something solid, from `y0` to `y1`.
#[derive(Clone, Copy, Debug)]
pub struct Block {
    pub x0: f64,
    pub z0: f64,
    pub x1: f64,
    pub z1: f64,
    pub y0: f64,
    pub y1: f64,
}

impl Block {
    fn hits(&self, o: &Block, pad: f64) -> bool {
        self.x0 < o.x1 + pad && o.x0 < self.x1 + pad && self.z0 < o.z1 + pad && o.z0 < self.z1 + pad && self.y0 < o.y1 && o.y0 < self.y1
    }
}

pub struct Interior {
    pub facility: Facility,
    pub bricks: Vec<Brick>,
    pub blocks: Vec<Block>,
    pub spots: Vec<Spot>,
    /// Heights of the floors people stand on.
    floors: [f64; 2],
    door_z: f64,
    half_w: f64,
    /// Middle of the stairs, their foot and their head.
    stairs: Option<(f64, f64, f64)>,
}

// Materials of the building shader
const OAK: f32 = 9.0;
const MARBLE: f32 = 8.0;
const PLASTER: f32 = 7.0;
const LAMP: f32 = 10.0;
const FABRIC: f32 = 11.0;
const GOODS: f32 = 12.0;
const SCREEN: f32 = 13.0;
const WHITE: f32 = 14.0;
const CLOTHES: f32 = 15.0;
const FRUIT: f32 = 16.0;
const LINEN: f32 = 17.0;
const HAZARD: f32 = 18.0;
const CARDBOARD: f32 = 19.0;
const RUG: f32 = 20.0;
const BLACK: f32 = 21.0;
const LEAF: f32 = 22.0;
const STEEL: f32 = 23.0;
const BOOKS: f32 = 24.0;

/// Half the width of the lane kept free.
const LANE: f64 = 0.85;
const MAX_BRICKS: usize = 560;

pub fn facility(zone: u8, arch: u8, seed: f32) -> Facility {
    let p = (seed as f64 * 71.31).fract();
    match arch {
        9 | 11 => Facility::Factory,
        10 => Facility::Warehouse,
        2 | 4 => Facility::Market,
        3 => if p < 0.36 { Facility::Grocery } else if p < 0.56 { Facility::Boutique } else { Facility::Restaurant },
        5 | 6 | 8 => Facility::Home,
        7 => Facility::Lobby,
        _ if zone == 1 => Facility::Market,
        _ if zone == 2 => Facility::Lobby,
        _ => if p < 0.72 { Facility::Office } else { Facility::Bank },
    }
}

impl Facility {
    /// Hours at which strangers are about: `(open, close)`.
    pub fn hours(self) -> Option<(f64, f64)> {
        match self {
            Facility::Office => Some((7.6, 19.5)),
            Facility::Bank => Some((8.2, 18.0)),
            Facility::Grocery => Some((5.0, 24.0)),
            Facility::Boutique => Some((9.0, 21.0)),
            Facility::Restaurant => Some((6.5, 23.4)),
            Facility::Market => Some((6.5, 21.5)),
            Facility::Factory | Facility::Warehouse => Some((6.0, 21.0)),
            Facility::Home | Facility::Lobby => None,
        }
    }
}

/// A piece of furniture's own coordinates: `u` to the side, `v` towards whoever uses it.
#[derive(Clone, Copy)]
struct Frame {
    x: f64,
    z: f64,
    y: f64,
    /// Which way its front looks: 0 street, 1 `+x`, 2 back, 3 `-x`.
    q: u8,
}

impl Frame {
    fn at(&self, u: f64, v: f64) -> (f64, f64) {
        match self.q {
            0 => (self.x + u, self.z + v),
            1 => (self.x + v, self.z - u),
            2 => (self.x - u, self.z - v),
            _ => (self.x - v, self.z + u),
        }
    }

    fn front(&self) -> (f64, f64) {
        [(0.0, 1.0), (1.0, 0.0), (0.0, -1.0), (-1.0, 0.0)][self.q as usize]
    }
}

struct Planner {
    out: Interior,
    /// Free rectangle of each floor.
    area: [Option<Block>; 2],
    keep: Vec<Block>,
}

impl Planner {
    /// Room for `u0..u1`, `v0..v1` of this piece? Then it is taken.
    fn claim(&mut self, f: &Frame, u: (f64, f64), v: (f64, f64), h: f64) -> bool {
        let (a, b) = (f.at(u.0, v.0), f.at(u.1, v.1));
        let r = Block { x0: a.0.min(b.0), z0: a.1.min(b.1), x1: a.0.max(b.0), z1: a.1.max(b.1), y0: f.y, y1: f.y + h };
        let floor = (f.y > self.out.floors[0] + 1.0) as usize;
        let Some(area) = self.area[floor] else { return false };
        let inside = r.x0 >= area.x0 - 1e-6 && r.x1 <= area.x1 + 1e-6 && r.z0 >= area.z0 - 1e-6 && r.z1 <= area.z1 + 1e-6;
        if !inside || r.x0 < LANE && r.x1 > -LANE || self.out.bricks.len() > MAX_BRICKS
            || self.keep.iter().any(|k| k.hits(&r, 0.0)) || self.out.blocks.iter().any(|k| k.hits(&r, 0.02)) {
            return false;
        }
        // Not on somebody's place, nor across their way
        for i in 0..self.out.spots.len() {
            if self.out.approach(i).windows(2).any(|w| crosses(&r, w[0], w[1], 0.22)) {
                return false;
            }
        }
        self.out.blocks.push(r);
        true
    }

    fn brick(&mut self, f: &Frame, u: (f64, f64), y: (f64, f64), v: (f64, f64), mat: f32) {
        let (a, b) = (f.at(u.0, v.0), f.at(u.1, v.1));
        self.out.bricks.push(Brick {
            a: [a.0.min(b.0), f.y + y.0, a.1.min(b.1)],
            b: [a.0.max(b.0), f.y + y.1, a.1.max(b.1)],
            mat,
        });
    }

    /// A place at `(u, v)`, looking at the piece (`to = -1`) or away from it, reached through the gap at `gap_v`.
    fn spot(&mut self, f: &Frame, u: f64, v: f64, look: (f64, f64), gap: (f64, f64), act: Act, staff: bool) {
        let (x, z) = f.at(u, v);
        let (_, gz) = f.at(gap.0, gap.1);
        let o = Frame { x: 0.0, z: 0.0, ..*f };
        self.out.spots.push(Spot { p: [x, f.y, z], face: o.at(look.0, look.1), gap: gz, act, staff });
        // Nobody climbs over the furniture
        let n = self.out.spots.len() - 1;
        let way = self.out.approach(n);
        let floor = (f.y > self.out.floors[0] + 1.0) as usize;
        let inside = self.area[floor].is_some_and(|a| way.iter().all(|p| p[0] > a.x0 + 0.15 && p[0] < a.x1 - 0.15 && p[2] > a.z0 + 0.15 && p[2] < a.z1 - 0.15));
        let blocked = way.windows(2).any(|w| self.out.blocks.iter().chain(&self.keep[..self.keep.len().min(4)]).any(|b| crosses(b, w[0], w[1], 0.2)));
        if !inside || blocked {
            self.out.spots.pop();
        }
    }

    fn chair(&mut self, f: &Frame, u: f64, v: f64, back: (f64, f64), mat: f32) {
        self.brick(f, (u - 0.22, u + 0.22), (0.40, 0.47), (v - 0.22, v + 0.22), mat);
        let (bu, bv) = (u + back.0 * 0.22, v + back.1 * 0.22);
        let (hu, hv) = (0.03 + 0.19 * back.1.abs(), 0.03 + 0.19 * back.0.abs());
        self.brick(f, (bu - hu, bu + hu), (0.47, 0.92), (bv - hv, bv + hv), mat);
        self.brick(f, (u - 0.04, u + 0.04), (0.0, 0.40), (v - 0.04, v + 0.04), BLACK);
    }

    fn desk(&mut self, f: Frame) -> bool {
        if !self.claim(&f, (-0.75, 0.75), (-0.38, 0.38), 1.2) {
            return false;
        }
        self.brick(&f, (-0.75, 0.75), (0.70, 0.75), (-0.38, 0.38), OAK);
        self.brick(&f, (-0.73, -0.67), (0.0, 0.70), (-0.34, 0.34), STEEL);
        self.brick(&f, (0.38, 0.73), (0.0, 0.70), (-0.34, 0.34), WHITE);
        self.brick(&f, (-0.75, 0.75), (0.75, 1.12), (-0.38, -0.34), FABRIC);
        self.brick(&f, (-0.31, 0.31), (0.86, 1.22), (-0.22, -0.18), BLACK);
        self.brick(&f, (-0.29, 0.29), (0.88, 1.20), (-0.18, -0.175), SCREEN);
        self.brick(&f, (-0.05, 0.05), (0.75, 0.86), (-0.22, -0.16), BLACK);
        self.brick(&f, (-0.22, 0.22), (0.75, 0.77), (0.08, 0.24), WHITE);
        self.brick(&f, (0.45, 0.66), (0.75, 0.80), (-0.10, 0.18), BOOKS);
        self.chair(&f, 0.0, 0.70, (0.0, 1.0), BLACK);
        self.spot(&f, 0.0, 0.66, (0.0, -1.0), (0.0, 1.32), Act::Type, true);
        true
    }

    fn meeting(&mut self, f: Frame) {
        if !self.claim(&f, (-1.3, 1.3), (-0.5, 0.5), 0.8) {
            return;
        }
        self.brick(&f, (-1.3, 1.3), (0.70, 0.75), (-0.5, 0.5), OAK);
        self.brick(&f, (-0.9, 0.9), (0.0, 0.70), (-0.08, 0.08), STEEL);
        self.brick(&f, (-0.3, 0.0), (0.75, 0.77), (-0.2, 0.1), BOOKS);
        for u in [-0.85, 0.0, 0.85] {
            for s in [-1.0, 1.0] {
                self.chair(&f, u, 0.80 * s, (0.0, s), FABRIC);
                self.spot(&f, u, 0.76 * s, (0.0, -s), (u, 1.35 * s), Act::Meet, false);
            }
        }
    }

    /// Shelves full of goods, open to the front.
    fn shelf(&mut self, f: Frame, w: f64, h: f64, goods: f32, staff: bool) -> bool {
        let hw = w * 0.5;
        if !self.claim(&f, (-hw, hw), (-0.24, 0.24), h) {
            return false;
        }
        self.brick(&f, (-hw, hw), (0.0, h), (-0.24, -0.20), WHITE);
        for u in [-hw, hw - 0.04] {
            self.brick(&f, (u, u + 0.04), (0.0, h), (-0.20, 0.22), WHITE);
        }
        let n = (h / 0.42) as usize;
        for i in 0..n {
            let y = 0.10 + (h - 0.12) * i as f64 / n as f64;
            self.brick(&f, (-hw + 0.04, hw - 0.04), (y - 0.03, y), (-0.20, 0.24), WHITE);
            self.brick(&f, (-hw + 0.08, hw - 0.08), (y, y + 0.27), (-0.18, 0.17 - 0.03 * (i % 2) as f64), goods);
        }
        self.patrons(&f, hw, 0.68, Act::Browse, staff);
        true
    }

    /// Places side by side in front of something wide.
    fn patrons(&mut self, f: &Frame, hw: f64, v: f64, act: Act, staff: bool) {
        let n = ((hw * 2.0) / 1.25).round().max(1.0) as usize;
        for i in 0..n {
            let u = hw * (2.0 * (i as f64 + 0.5) / n as f64 - 1.0);
            self.spot(f, u, v, (0.0, -1.0), (u, v), act, staff);
        }
    }

    /// Shelves back to back between two gaps.
    fn gondola(&mut self, x: f64, z: f64, y: f64, w: f64, goods: f32) {
        if self.shelf(Frame { x, z: z + 0.25, y, q: 0 }, w, 1.55, goods, false) {
            self.shelf(Frame { x, z: z - 0.26, y, q: 2 }, w, 1.55, goods, false);
        }
    }

    /// Tills with somebody behind. `gap_u`: at which end the staff get out.
    fn counter(&mut self, f: Frame, w: f64, gap_u: f64, tills: usize) -> bool {
        let hw = w * 0.5;
        if !self.claim(&f, (-hw, hw), (-0.32, 0.32), 1.2) {
            return false;
        }
        self.brick(&f, (-hw, hw), (0.0, 0.94), (-0.28, 0.28), OAK);
        self.brick(&f, (-hw, hw), (0.94, 1.00), (-0.32, 0.32), MARBLE);
        for i in 0..tills {
            let u = hw * (2.0 * (i as f64 + 0.5) / tills as f64 - 1.0);
            self.brick(&f, (u - 0.20, u + 0.20), (1.0, 1.07), (-0.22, 0.10), BLACK);
            self.brick(&f, (u - 0.17, u + 0.17), (1.07, 1.32), (-0.04, 0.0), BLACK);
            self.brick(&f, (u - 0.15, u + 0.15), (1.09, 1.30), (-0.045, -0.04), SCREEN);
            self.brick(&f, (u + 0.30, u + 0.46), (1.0, 1.18), (0.0, 0.16), GOODS);
            self.spot(&f, u, -0.68, (0.0, 1.0), (gap_u, -0.68), Act::Serve, true);
            self.spot(&f, u, 0.74, (0.0, -1.0), (u, 0.74), Act::Pay, false);
        }
        true
    }

    fn dining(&mut self, f: Frame, big: bool) -> bool {
        let w = if big { 0.85 } else { 0.42 };
        if !self.claim(&f, (-w, w), (-0.42, 0.42), 0.8) {
            return false;
        }
        self.brick(&f, (-w, w), (0.70, 0.75), (-0.42, 0.42), OAK);
        self.brick(&f, (-0.05, 0.05), (0.0, 0.70), (-0.05, 0.05), BLACK);
        let n = if big { 2 } else { 1 };
        for i in 0..n {
            let u = if big { -0.42 + 0.84 * i as f64 } else { 0.0 };
            for s in [-1.0, 1.0] {
                self.brick(&f, (u - 0.12, u + 0.12), (0.75, 0.775), (0.24 * s - 0.11, 0.24 * s + 0.11), WHITE);
                self.brick(&f, (u - 0.07, u + 0.07), (0.775, 0.81), (0.24 * s - 0.07, 0.24 * s + 0.07), FRUIT);
                self.chair(&f, u, 0.74 * s, (0.0, s), FABRIC);
                self.spot(&f, u, 0.70 * s, (0.0, -s), (u, 1.28 * s), Act::Eat, false);
            }
        }
        true
    }

    fn kitchen(&mut self, f: Frame, w: f64, staff: bool) -> bool {
        let hw = w * 0.5;
        if !self.claim(&f, (-hw, hw), (-0.32, 0.32), 2.0) {
            return false;
        }
        self.brick(&f, (-hw, hw - 0.72), (0.0, 0.88), (-0.32, 0.28), WHITE);
        self.brick(&f, (-hw, hw - 0.72), (0.88, 0.93), (-0.32, 0.32), MARBLE);
        self.brick(&f, (hw - 0.70, hw), (0.0, 1.90), (-0.32, 0.32), STEEL);
        self.brick(&f, (hw - 0.68, hw - 0.64), (0.8, 1.3), (0.32, 0.35), BLACK);
        // Hob with a pot, hood, wall cupboards
        self.brick(&f, (-hw + 0.3, -hw + 0.95), (0.93, 0.95), (-0.24, 0.24), BLACK);
        self.brick(&f, (-hw + 0.40, -hw + 0.66), (0.95, 1.12), (-0.14, 0.12), STEEL);
        self.brick(&f, (-hw + 0.25, -hw + 1.0), (1.75, 1.95), (-0.32, 0.10), STEEL);
        if w > 2.4 {
            self.brick(&f, (-hw + 1.1, hw - 0.76), (1.45, 2.05), (-0.32, 0.02), OAK);
        }
        self.patrons(&f, hw - 0.36, 0.66, Act::Cook, staff);
        true
    }

    fn sofa(&mut self, f: Frame, w: f64) -> bool {
        let hw = w * 0.5;
        if !self.claim(&f, (-hw, hw), (-0.42, 0.10), 0.85) {
            return false;
        }
        self.brick(&f, (-hw, hw), (0.10, 0.42), (-0.40, 0.42), FABRIC);
        self.brick(&f, (-hw, hw), (0.42, 0.86), (-0.42, -0.20), FABRIC);
        for u in [-hw, hw - 0.16] {
            self.brick(&f, (u, u + 0.16), (0.10, 0.60), (-0.40, 0.42), FABRIC);
        }
        let n = ((w - 0.3) / 0.75) as usize;
        for i in 0..n {
            let u = (hw - 0.16) * (2.0 * (i as f64 + 0.5) / n as f64 - 1.0);
            self.brick(&f, (u - 0.18, u + 0.18), (0.44, 0.76), (-0.20, -0.10), CLOTHES);
            self.spot(&f, u, 0.12, (0.0, 1.0), (u, 0.66), Act::Rest, false);
        }
        true
    }

    fn low_table(&mut self, f: Frame) {
        if self.claim(&f, (-0.5, 0.5), (-0.28, 0.28), 0.45) {
            self.brick(&f, (-0.5, 0.5), (0.34, 0.40), (-0.28, 0.28), OAK);
            self.brick(&f, (-0.42, 0.42), (0.0, 0.34), (-0.20, 0.20), BLACK);
            self.brick(&f, (-0.2, 0.1), (0.40, 0.43), (-0.12, 0.10), BOOKS);
        }
    }

    fn television(&mut self, f: Frame) {
        if self.claim(&f, (-0.85, 0.85), (-0.22, 0.22), 1.5) {
            self.brick(&f, (-0.85, 0.85), (0.0, 0.45), (-0.22, 0.20), OAK);
            self.brick(&f, (-0.66, 0.66), (0.58, 1.36), (-0.08, -0.03), BLACK);
            self.brick(&f, (-0.63, 0.63), (0.61, 1.33), (-0.03, -0.02), SCREEN);
            self.brick(&f, (-0.1, 0.1), (0.45, 0.58), (-0.08, -0.03), BLACK);
        }
    }

    /// The head end is at the back, along `-v`.
    fn bed(&mut self, f: Frame, w: f64) -> bool {
        let hw = w * 0.5;
        if !self.claim(&f, (-hw, hw), (-1.05, 1.05), 0.6) {
            return false;
        }
        self.brick(&f, (-hw, hw), (0.0, 0.32), (-1.05, 1.05), OAK);
        self.brick(&f, (-hw, hw), (0.32, 1.0), (-1.05, -0.98), OAK);
        self.brick(&f, (-hw + 0.03, hw - 0.03), (0.32, 0.50), (-0.98, 1.02), LINEN);
        self.brick(&f, (-hw + 0.01, hw - 0.01), (0.34, 0.53), (0.10, 1.04), CLOTHES);
        for i in 0..if w > 1.2 { 2 } else { 1 } {
            let u = if w > 1.2 { -0.36 + 0.72 * i as f64 } else { 0.0 };
            self.brick(&f, (u - 0.26, u + 0.26), (0.50, 0.60), (-0.94, -0.58), LINEN);
            // They lie on it, so its own block does not count
            let block = self.out.blocks.pop();
            self.spot(&f, u, 0.80, (0.0, 1.0), (u, 1.38), Act::Sleep, false);
            self.out.blocks.extend(block);
        }
        true
    }

    fn rack(&mut self, f: Frame) {
        if self.claim(&f, (-0.8, 0.8), (-0.25, 0.25), 1.5) {
            for u in [-0.78, 0.74] {
                self.brick(&f, (u, u + 0.04), (0.0, 1.45), (-0.03, 0.03), STEEL);
            }
            self.brick(&f, (-0.78, 0.78), (1.42, 1.46), (-0.02, 0.02), STEEL);
            self.brick(&f, (-0.70, 0.70), (0.52, 1.38), (-0.20, 0.20), CLOTHES);
            self.patrons(&f, 0.8, 0.72, Act::Browse, false);
        }
    }

    fn stand(&mut self, f: Frame) {
        if self.claim(&f, (-0.95, 0.95), (-0.45, 0.45), 1.0) {
            self.brick(&f, (-0.95, 0.95), (0.0, 0.62), (-0.45, 0.45), OAK);
            self.brick(&f, (-0.90, 0.90), (0.62, 0.74), (0.02, 0.42), FRUIT);
            self.brick(&f, (-0.95, 0.95), (0.62, 0.82), (-0.45, 0.0), OAK);
            self.brick(&f, (-0.90, 0.90), (0.82, 0.94), (-0.42, -0.03), FRUIT);
            self.patrons(&f, 0.95, 0.86, Act::Browse, false);
        }
    }

    fn machine(&mut self, f: Frame) -> bool {
        if !self.claim(&f, (-1.2, 1.2), (-0.7, 0.7), 2.1) {
            return false;
        }
        self.brick(&f, (-1.2, 1.2), (0.0, 0.85), (-0.7, 0.7), STEEL);
        self.brick(&f, (-1.2, 1.2), (0.85, 0.95), (-0.72, 0.72), HAZARD);
        self.brick(&f, (-1.1, 0.35), (0.95, 2.05), (-0.65, 0.35), WHITE);
        self.brick(&f, (-0.95, 0.2), (1.12, 1.80), (0.35, 0.36), SCREEN);
        self.brick(&f, (0.55, 0.95), (0.95, 1.65), (-0.2, 0.2), STEEL);
        self.brick(&f, (0.60, 0.90), (1.30, 1.60), (0.2, 0.21), SCREEN);
        self.brick(&f, (0.70, 0.80), (1.65, 2.05), (-0.05, 0.05), LAMP);
        self.spot(&f, 0.55, 1.08, (0.0, -1.0), (0.55, 1.15), Act::Operate, true);
        self.spot(&f, -0.6, 1.08, (0.0, -1.0), (-0.6, 1.15), Act::Operate, true);
        true
    }

    fn bench(&mut self, f: Frame) {
        if self.claim(&f, (-1.0, 1.0), (-0.40, 0.40), 1.0) {
            self.brick(&f, (-1.0, 1.0), (0.82, 0.90), (-0.40, 0.40), OAK);
            for u in [-0.95, 0.87] {
                self.brick(&f, (u, u + 0.08), (0.0, 0.82), (-0.36, 0.36), STEEL);
            }
            self.brick(&f, (-0.7, -0.2), (0.90, 1.18), (-0.25, 0.12), CARDBOARD);
            self.brick(&f, (0.2, 0.7), (0.90, 1.00), (-0.20, 0.10), HAZARD);
            self.patrons(&f, 1.0, 0.76, Act::Operate, true);
        }
    }

    fn pallets(&mut self, f: Frame, w: f64, h: f64) -> bool {
        let hw = w * 0.5;
        if !self.claim(&f, (-hw, hw), (-0.5, 0.5), h) {
            return false;
        }
        let bays = (w / 1.5).round().max(1.0) as usize;
        for i in 0..=bays {
            let u = -hw + (w - 0.08) * i as f64 / bays as f64;
            self.brick(&f, (u, u + 0.08), (0.0, h), (-0.48, 0.48), HAZARD);
        }
        let n = (h / 1.05) as usize;
        for k in 0..n {
            let y = 0.12 + k as f64 * 1.05;
            self.brick(&f, (-hw, hw), (y - 0.10, y), (-0.48, 0.48), STEEL);
            for i in 0..bays {
                let u = -hw + w * (i as f64 + 0.5) / bays as f64;
                let t = ((i * 7 + k * 5) % 4) as f64 * 0.09;
                self.brick(&f, (u - 0.56, u + 0.56), (y, y + 0.55 + t), (-0.40, 0.40 - t * 0.4), CARDBOARD);
            }
        }
        self.patrons(&f, hw, 0.95, Act::Browse, true);
        true
    }

    fn pot(&mut self, x: f64, z: f64, y: f64) {
        let f = Frame { x, z, y, q: 0 };
        if self.claim(&f, (-0.25, 0.25), (-0.25, 0.25), 1.4) {
            self.brick(&f, (-0.20, 0.20), (0.0, 0.42), (-0.20, 0.20), CARDBOARD);
            self.brick(&f, (-0.03, 0.03), (0.42, 0.80), (-0.03, 0.03), OAK);
            self.brick(&f, (-0.25, 0.25), (0.70, 1.15), (-0.25, 0.25), LEAF);
            self.brick(&f, (-0.17, 0.17), (1.15, 1.42), (-0.17, 0.17), LEAF);
        }
    }

    /// `n` pieces `w` wide side by side, on both sides of the lane, nearest to it first.
    fn row(&mut self, floor: usize, w: f64, most: usize, mut put: impl FnMut(&mut Self, f64)) {
        let Some(a) = self.area[floor] else { return };
        for (from, to, s) in [(-LANE - 0.05, a.x0, -1.0), (LANE + 0.05, a.x1, 1.0)] {
            let n = (((to - from) * s / w + 1e-6) as usize).min(most);
            for i in 0..n {
                put(self, from + s * w * (i as f64 + 0.5));
            }
        }
    }

    fn rows(&mut self, floor: usize, front: f64, back: f64, pitch: f64, mut put: impl FnMut(&mut Self, usize, f64)) {
        let (mut z, mut i) = (front, 0);
        while z >= back && i < 9 && floor < 2 {
            put(self, i, z);
            z -= pitch;
            i += 1;
        }
    }
}

/// Does the way from `p` to `q`, along one axis, come within `pad` of the block?
fn crosses(b: &Block, p: [f64; 3], q: [f64; 3], pad: f64) -> bool {
    p[1].max(q[1]) + 0.3 > b.y0 && p[1].min(q[1]) + 0.1 < b.y1
        && p[0].min(q[0]) < b.x1 + pad && p[0].max(q[0]) > b.x0 - pad
        && p[2].min(q[2]) < b.z1 + pad && p[2].max(q[2]) > b.z0 - pad
}

impl Interior {
    pub fn plan(spec: &EnterableSpec, zone: u8, arch: u8, seed: f32) -> Interior {
        let what = facility(zone, arch, seed);
        let y0 = spec.floor_y;
        let y1 = spec.mezz_y + 0.28;
        let (x0, x1) = (-spec.half_w + spec.wall_t + 0.04, spec.half_w - spec.wall_t - 0.04);
        let (zb, zf) = (-spec.half_d + spec.wall_t + 0.04, spec.half_d - spec.wall_t - 0.04);
        let top = if spec.has_mezzanine { spec.mezz_y } else { spec.interior_top };
        // Large buildings keep their back rooms to themselves
        let home = what == Facility::Home;
        let (wx, wz) = if home { (x0.max(-5.0), zb.max(-5.2)) } else { (x0.max(-12.5), zb.max(-10.5)) };
        let far = x1;
        let x1 = if home && !spec.has_mezzanine { x1.min(5.0) } else { x1 };
        let mut p = Planner {
            out: Interior {
                facility: what, bricks: Vec::with_capacity(400), blocks: Vec::new(), spots: Vec::new(), floors: [y0, y1], door_z: spec.half_d + 0.9, half_w: spec.half_w,
                stairs: spec.has_mezzanine.then_some(((spec.stair_x0 + spec.stair_x1) * 0.5, spec.stair_z0 + 0.55, spec.stair_z1 - 0.6)),
            },
            area: [None; 2],
            keep: Vec::new(),
        };
        let block = |x0: f64, z0: f64, x1: f64, z1: f64, y0: f64, y1: f64| Block { x0, z0, x1, z1, y0, y1 };
        if spec.has_mezzanine {
            // The stairs themselves come first: ways may not lead through them either
            p.keep.push(block(spec.stair_x0 - 0.12, spec.stair_z1 - 0.05, x1 + 0.1, spec.stair_z0 + 0.05, y0, y1 + 1.0));
            // Columns under the edge of the gallery
            let span = spec.stair_x0 - (-spec.half_w + spec.wall_t);
            let cx = -spec.half_w + spec.wall_t + if span > 5.0 { span * 0.45 } else { 0.0 };
            p.keep.push(block(cx - 0.3, -0.54, cx + 0.3, 0.06, y0, top));
            p.keep.push(block(spec.stair_x0 - 0.24, -0.46, spec.stair_x0 + 0.24, 0.02, y0, top));
            p.keep.push(block(0.0, 0.0, 0.0, 0.0, -9.0, -9.0));
            p.keep.push(block(0.0, spec.stair_z0, x1, spec.stair_z0 + 1.1, y0, top));
            p.keep.push(block(0.0, spec.stair_z1 - 1.1, x1, spec.stair_z1, y1, y1 + 2.0));
            p.area[1] = Some(block(x0, wz + 0.1, x1, -0.14, y1, y1 + 2.4));
        }
        p.area[0] = Some(block(wx + 0.1, wz + 0.1, x1, zf, y0, top));
        for (a, b) in [((x0 - 0.05, zb - 0.05), (far + 0.05, wz)), ((x0 - 0.05, wz), (wx, zf + 0.05)), ((x1, wz), (far + 0.05, zf + 0.05))] {
            if b.0 - a.0 > 0.3 && b.1 - a.1 > 0.3 {
                p.out.blocks.push(block(a.0, a.1, b.0, b.1, y0, top));
                let (sx, sz) = if b.1 == wz { ((a.0, b.0), (wz - 0.12, wz)) } else if a.0 == x1 { ((x1, x1 + 0.12), (a.1, b.1)) } else { ((wx - 0.12, wx), (a.1, b.1)) };
                p.out.bricks.push(Brick { a: [sx.0, y0, sz.0], b: [sx.1, top, sz.1], mat: PLASTER });
                if spec.has_mezzanine && b.1 == wz {
                    p.out.blocks.push(block(a.0, a.1, b.0, b.1, y1, spec.interior_top));
                    p.out.bricks.push(Brick { a: [sx.0, y1, sz.0], b: [sx.1, spec.interior_top, sz.1], mat: PLASTER });
                }
            }
        }
        // To the storeys above and the back rooms
        let lift = Frame { x: 0.0, z: wz, y: y0, q: 0 };
        let metal = !matches!(what, Facility::Home | Facility::Restaurant | Facility::Grocery | Facility::Boutique);
        p.brick(&lift, (-0.66, 0.66), (0.0, 2.25), (0.0, 0.05), if metal { BLACK } else { WHITE });
        p.brick(&lift, (-0.56, if metal { -0.01 } else { 0.56 }), (0.0, 2.15), (0.05, 0.08), if metal { STEEL } else { OAK });
        if metal {
            p.brick(&lift, (0.01, 0.56), (0.0, 2.15), (0.05, 0.08), STEEL);
            p.brick(&lift, (-0.2, 0.2), (2.3, 2.44), (0.0, 0.06), SCREEN);
        }
        p.out.spots.push(Spot { p: [0.0, y0, wz + 0.42], face: (0.0, -1.0), gap: wz + 0.42, act: Act::Lift, staff: false });

        let left = wx + 0.1;
        let room_l = -LANE - left;
        let back = wz + 0.1;
        let up = spec.has_mezzanine;
        let front = zf - 0.55;
        let q = |x: f64, z: f64, q: u8| Frame { x, z, y: y0, q };
        match what {
            Facility::Office | Facility::Bank => {
                let w = (room_l - 0.3).min(if what == Facility::Bank { 5.4 } else { 2.8 });
                let cz = front - if what == Facility::Bank { 3.6 } else { 1.9 };
                p.counter(q(-LANE - 0.1 - w * 0.5, cz, 0), w, w * 0.5 + 0.4, ((w / 1.7) as usize).max(1));
                p.sofa(q(left + 0.45, front - 0.6, 1), 1.9);
                p.sofa(q(x1 - 0.45, front - 0.6, 3), 1.9);
                p.pot(left + 0.3, zf - 0.3, y0);
                p.pot(x1 - 0.3, zf - 0.3, y0);
                if room_l > 4.2 && what == Facility::Office {
                    p.meeting(q(left + 1.5, back + 1.4, 0));
                }
                p.rows(0, cz - 1.9, back + 0.4, 2.15, |p, _, z| p.row(0, 1.62, 4, |p, x| { p.desk(q(x, z, 0)); }));
            }
            Facility::Grocery | Facility::Boutique => {
                let w = (front - back - 2.0).min(3.4);
                // Along the left wall, staff behind it
                p.counter(q(left + 1.45, zf - 0.5 - w * 0.5, 1), w, w * 0.5 + 0.35, 2);
                let goods = if what == Facility::Grocery { GOODS } else { CLOTHES };
                p.rows(0, front - 1.3, back + 2.0, if what == Facility::Grocery { 2.5 } else { 2.0 }, |p, _, z| {
                    if what == Facility::Grocery {
                        for w in [3.8, 2.6, 1.5] {
                            p.row(0, w, 2, |p, x| p.gondola(x, z, y0, w - 0.1, GOODS));
                        }
                    } else {
                        p.row(0, 1.7, 3, |p, x| p.rack(q(x, z, 0)));
                    }
                });
                p.row(0, 1.5, 6, |p, x| { p.shelf(q(x, back + 0.26, 0), 1.46, 2.1, goods, false); });
                p.rows(0, front, back + 1.0, 1.55, |p, _, z| { p.shelf(q(x1 - 0.26, z, 3), 1.5, 2.1, goods, false); });
                p.pot(left + 0.3, back + 0.3, y0);
            }
            Facility::Restaurant => {
                let w = (room_l - 0.1).min(5.0);
                p.kitchen(q(left + w * 0.5, back + 0.34, 0), w, true);
                p.counter(q(left + w * 0.5, back + 2.35, 0), w, w * 0.5 + 0.3, 1);
                p.rows(0, front - 0.6, back + 0.9, 2.65, |p, _, z| p.row(0, 1.35, 5, |p, x| { p.dining(q(x, z, 0), false); }));
                p.pot(left + 0.3, zf - 0.3, y0);
                p.pot(x1 - 0.3, zf - 0.3, y0);
            }
            Facility::Market => {
                let w = (room_l - 0.3).min(4.6);
                p.counter(q(-LANE - 0.1 - w * 0.5, front - 1.7, 0), w, w * 0.5 + 0.4, 2);
                p.rows(0, front - 0.4, back + 0.6, 2.45, |p, i, z| {
                    if i % 2 == 0 {
                        p.row(0, 2.1, 4, |p, x| p.stand(q(x, z, 0)));
                    } else {
                        p.row(0, 3.0, 2, |p, x| p.gondola(x, z, y0, 2.8, if x > 0.0 { CLOTHES } else { GOODS }));
                    }
                });
            }
            Facility::Home => {
                let w = (room_l - 0.05).min(3.4);
                p.kitchen(q(left + w * 0.5, back + 0.34, 0), w, false);
                p.sofa(q(left + 0.45, front - 0.75, 1), 1.9);
                p.dining(q(-LANE - 0.95, back + 2.55, 0), true);
                if room_l > 2.9 {
                    p.low_table(Frame { x: left + 1.75, z: front - 0.75, y: y0, q: 1 });
                }
                p.television(q(x1 - 0.26, front - 0.2, 3));
                if !up {
                    p.bed(q(x1 - 0.75, back + 1.1, 0), 1.45);
                    p.shelf(q(x1 - 0.26, back + 3.4, 3), 1.2, 1.9, BOOKS, false);
                }
                p.pot(left + 0.3, zf - 0.3, y0);
            }
            Facility::Lobby => {
                let w = (room_l - 0.3).min(2.4);
                p.counter(q(-LANE - 0.1 - w * 0.5, back + 1.7, 0), w, w * 0.5 + 0.4, 1);
                p.sofa(q(left + 0.45, front - 0.6, 1), 2.4);
                p.sofa(q(x1 - 0.45, front - 0.6, 3), 1.9);
                p.shelf(q(x1 - 0.26, back + 1.6, 3), 2.4, 1.6, WHITE, false);
                p.pot(left + 0.3, zf - 0.3, y0);
                p.pot(left + 0.3, 0.9, y0);
                p.pot(-LANE - 0.4, back + 0.3, y0);
            }
            Facility::Factory => {
                p.rows(0, front - 0.7, back + 0.75, 3.1, |p, i, z| p.row(0, 2.7, 4, |p, x| {
                    if (i + (x.abs() / 2.7) as usize) % 3 == 2 { p.bench(q(x, z, 0)) } else { p.machine(q(x, z, 0)); }
                }));
                p.rows(0, front, back + 1.0, 2.2, |p, _, z| p.bench(q(x1 - 0.45, z, 3)));
            }
            Facility::Warehouse => {
                let h = (top - y0 - 0.5).min(3.4);
                p.rows(0, front - 0.4, back + 0.55, 3.0, |p, i, z| {
                    if i == 0 {
                        p.row(0, 2.3, 2, |p, x| p.bench(q(x, z, 0)));
                    } else {
                        for w in [6.2, 4.7, 3.2, 1.7] {
                            p.row(0, w, 2, |p, x| { p.pallets(q(x, z, 0), w - 0.2, h); });
                        }
                    }
                });
            }
        }
        if up {
            let u = |x: f64, z: f64, q: u8| Frame { x, z, y: y1, q };
            let xl = x0;
            match what {
                Facility::Home => {
                    p.bed(u(xl + 0.8, back + 1.1, 0), 1.45);
                    p.bed(u(xl + 2.35, back + 1.1, 0), 0.95);
                    p.bed(u(x1 - 0.8, back + 1.1, 0), 1.45);
                    p.desk(u(-LANE - 0.85, -0.6 - 1.1, 0));
                    p.shelf(u(xl + 0.26, -1.0, 1), 1.3, 1.9, BOOKS, false);
                }
                Facility::Restaurant => p.rows(1, -1.6, back + 0.9, 2.65, |p, _, z| p.row(1, 1.35, 5, |p, x| { p.dining(u(x, z, 0), false); })),
                Facility::Boutique => p.rows(1, -1.4, back + 0.4, 2.0, |p, _, z| p.row(1, 1.7, 4, |p, x| p.rack(u(x, z, 0)))),
                Facility::Grocery | Facility::Market => p.rows(1, -1.5, back + 0.6, 2.5, |p, i, z| {
                    if i % 2 == 0 {
                        p.row(1, 3.0, 2, |p, x| p.gondola(x, z, y1, 2.8, if what == Facility::Market { CLOTHES } else { GOODS }));
                    } else {
                        p.row(1, 1.35, 5, |p, x| { p.dining(u(x, z, 0), false); });
                    }
                }),
                Facility::Lobby => {
                    p.sofa(u(xl + 0.45, -1.9, 1), 2.4);
                    p.shelf(u(-LANE - 0.9, back + 0.26, 0), 1.6, 2.0, BOOKS, false);
                    p.dining(u(-LANE - 1.0, -1.7, 0), true);
                }
                _ => {
                    p.rows(1, -1.75, back + 0.4, 2.15, |p, _, z| p.row(1, 1.62, 4, |p, x| { p.desk(u(x, z, 0)); }));
                    p.shelf(u(xl + 0.26, back + 0.9, 1), 1.4, 2.0, BOOKS, true);
                }
            }
        }
        p.out
    }

    /// From the lane to a place.
    pub fn approach(&self, spot: usize) -> [[f64; 3]; 3] {
        let s = &self.spots[spot];
        [[0.0, s.p[1], s.gap], [s.p[0], s.p[1], s.gap], s.p]
    }

    /// Half the inner width and depth.
    pub fn half(&self) -> (f64, f64) {
        (self.half_w, self.door_z - 0.9)
    }

    fn upstairs(&self, y: f64) -> bool {
        y > (self.floors[0] + self.floors[1]) * 0.5
    }

    /// Along the lane, and over the stairs, between two points on it.
    fn lane(&self, from: [f64; 3], to: [f64; 3], path: &mut Vec<[f64; 3]>) {
        if let (true, Some((x, foot, head))) = (self.upstairs(from[1]) != self.upstairs(to[1]), self.stairs) {
            let mut way = [[from[0], self.floors[0], foot], [x, self.floors[0], foot], [x, self.floors[0], foot - 0.55], [x, self.floors[1], head + 0.6], [x, self.floors[1], head], [from[0], self.floors[1], head]];
            if self.upstairs(from[1]) {
                way.reverse();
            }
            path.extend(way);
        }
        path.push(to);
    }

    /// Where people come in, `aside` of the middle.
    pub fn door(&self, aside: f64) -> [f64; 3] {
        [aside, self.floors[0], self.door_z]
    }

    /// The way from somewhere along `walked`, the last point of which is reached, to a place or out of the door.
    pub fn way(&self, at: [f64; 3], walked: &[[f64; 3]], to: Option<usize>, aside: f64) -> Vec<[f64; 3]> {
        let mut path = vec![at];
        // Back to the lane first
        let mut here = at;
        for p in walked.iter().rev() {
            if here[0].abs() < 0.6 && self.on_floor(here[1]) {
                break;
            }
            path.push(*p);
            here = *p;
        }
        match to {
            Some(s) => {
                let mut a = self.approach(s);
                a[0][0] = aside;
                self.lane(here, a[0], &mut path);
                path.extend(&a[1..]);
            }
            None => {
                let d = self.door(aside);
                self.lane(here, d, &mut path);
            }
        }
        path.dedup_by(|a, b| (a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs() < 0.02);
        path
    }

    fn on_floor(&self, y: f64) -> bool {
        self.floors.iter().any(|f| (y - f).abs() < 0.05)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whatever the size of the building: furnished, staffed, and nobody walks through the furniture.
    #[test]
    fn rooms_are_furnished_and_passable() {
        let mut seen: Vec<(Facility, usize, usize, usize)> = Vec::new();
        for (arch, zone) in [(0u8, 0u8), (1, 0), (2, 1), (3, 1), (4, 1), (5, 2), (6, 2), (7, 2), (8, 2), (9, 3), (10, 3), (11, 3)] {
            for i in 0..40 {
                let width = 10.5 + (i % 10) as f64 * 3.1;
                let height = 8.0 + (i / 10) as f64 * 7.0;
                let spec = EnterableSpec::from_dims(width, height, zone, arch);
                let r = Interior::plan(&spec, zone, arch, (i as f32 * 0.317).fract());
                let what = format!("{:?} {width:.1} x {height:.1}", r.facility);
                assert!(r.bricks.len() > 14 && r.bricks.len() < 760, "{what}: {} bricks", r.bricks.len());
                assert!(r.spots.len() >= 4, "{what}: {} places", r.spots.len());
                assert!(r.facility.hours().is_none() || r.spots.iter().any(|s| s.staff), "{what}: no staff");
                for b in &r.bricks {
                    assert!(b.a[0] >= -spec.half_w && b.b[0] <= spec.half_w && b.a[2] >= -spec.half_d && b.b[2] <= spec.half_d, "{what}: through the wall");
                }
                for s in 0..r.spots.len() {
                    let out = r.way(r.spots[s].p, &r.approach(s), None, 0.3);
                    let back = r.way(r.door(0.3), &[], Some(s), 0.3);
                    assert_eq!(*back.last().unwrap(), r.spots[s].p);
                    for path in [out, back] {
                        for w in path.windows(2) {
                            // Beds and sofas are got onto
                            let own = matches!(r.spots[s].act, Act::Sleep | Act::Rest) && (w[0] == r.spots[s].p || w[1] == r.spots[s].p);
                            let hit = r.blocks.iter().find(|b| crosses(b, w[0], w[1], 0.05));
                            assert!(own || hit.is_none(), "{what}: {:?} through {hit:?} on {w:?}", r.spots[s]);
                        }
                    }
                }
                let staff = r.spots.iter().filter(|s| s.staff).count();
                match seen.iter_mut().find(|q| q.0 == r.facility) {
                    Some(q) => (q.1, q.2, q.3) = (q.1 + 1, q.2 + staff, q.3 + r.spots.len() - staff),
                    None => seen.push((r.facility, 1, staff, r.spots.len() - staff)),
                }
            }
        }
        for (f, n, staff, others) in &seen {
            println!("ROOM {f:?}: {n} plans, {:.1} places for staff, {:.1} for others", *staff as f64 / *n as f64, *others as f64 / *n as f64);
        }
        assert_eq!(seen.len(), 10);
    }
}
