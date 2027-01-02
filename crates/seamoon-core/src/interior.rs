//! What is inside a walk-in building: furniture for the trade that is carried on there, and the places where people
//! work, shop, eat or rest between it. The mesh, the collisions and the people all ask for the same plan.
//!
//! Building coordinates: `x` along the front, `z` towards the street, `y` up from the base. A lane along `x = 0`
//! from the door to the back stays free; every place is reached from it across a gap between two rows.

use crate::room_things::{code, Thing};
use crate::hero_building::{EnterableSpec, Tower};
use std::cell::RefCell;
use std::collections::VecDeque;
use std::rc::Rc;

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
    Cafe,
    Books,
    Salon,
    Bar,
    Arcade,
    Gym,
    Clinic,
    School,
    Hotel,
    Gallery,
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
    /// On a treadmill.
    Run,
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
    /// Inside the lift, or the back rooms: where people are out of sight.
    pub back: [f64; 3],
    pub floor_mat: f32,
    /// Middle of the stairs, their foot and their head.
    stairs: Option<(f64, f64, f64)>,
}

// Materials of the building shader
const OAK: f32 = 9.0;
const MARBLE: f32 = 8.0;
const PLASTER: f32 = 7.0;
const LAMP: f32 = 31.0;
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
const ART: f32 = 25.0;
const CARPET: f32 = 26.0;
const MIRROR: f32 = 27.0;
const GLOW: f32 = 28.0;
/// Laid according to the seed: timber, tiles or carpet.
const FLOOR: f32 = 29.0;
const GAME: f32 = 30.0;

/// Half the width of the lane kept free.
const LANE: f64 = 0.85;
const MAX_BRICKS: usize = 900;

/// Colour and material of a brick in the shader of the space stations, which knows less of them.
pub fn paint(m: f32, n: usize) -> ([f32; 3], f32) {
    use crate::structures::mat;
    let pick = |l: &[[f32; 3]]| l[n * 7 % l.len()];
    const CLOTH: [[f32; 3]; 5] = [[0.20, 0.32, 0.46], [0.46, 0.18, 0.16], [0.24, 0.38, 0.26], [0.52, 0.42, 0.28], [0.30, 0.28, 0.34]];
    match m as i32 {
        7 => ([0.78, 0.75, 0.69], mat::ROOM),
        8 => ([0.70, 0.69, 0.66], mat::ROOM),
        9 | 29 => ([0.42, 0.28, 0.17], mat::ROOM),
        11 | 26 | 20 => (pick(&CLOTH), mat::ROOM),
        12 | 15 | 16 | 24 => ([0.6, 0.6, 0.6], mat::GOODS),
        13 | 30 => ([0.22, 0.62, 0.95], mat::GLOW),
        14 | 17 => ([0.86, 0.85, 0.82], mat::ROOM),
        18 => ([0.88, 0.66, 0.10], mat::ROOM),
        19 => ([0.55, 0.40, 0.25], mat::ROOM),
        21 => ([0.05, 0.05, 0.06], mat::ROOM),
        22 => ([0.08, 0.32, 0.11], mat::ROOM),
        25 => (pick(&[[0.70, 0.30, 0.18], [0.16, 0.36, 0.62], [0.80, 0.64, 0.24], [0.18, 0.46, 0.40]]), mat::ROOM),
        27 => ([0.60, 0.68, 0.72], mat::ROOM),
        28 | 31 => ([1.0, 0.82, 0.58], mat::GLOW),
        32..=34 => {
            const C: [[f32; 3]; 12] = crate::room_things::COLOURS;
            const F: [[f32; 3]; 8] = crate::room_things::SKINS;
            let k = ((m.fract() - 0.01) / 0.035 + 0.5) as usize;
            (if m as i32 == 34 { F[k % 8] } else { C[k % 12] }, mat::ROOM)
        }
        _ => ([0.50, 0.52, 0.55], mat::ROOM),
    }
}

fn roll(seed: f32, k: usize, salt: f64) -> f64 {
    ((seed as f64 * 71.31 + k as f64 * 7.137 + salt).sin() * 4375.85).rem_euclid(1.0)
}

/// Something out of a list of `(share, what)`.
fn draw(p: f64, of: &[(f64, Facility)]) -> Facility {
    let mut q = p * of.iter().map(|f| f.0).sum::<f64>();
    for f in of {
        q -= f.0;
        if q < 0.0 {
            return f.1;
        }
    }
    of[0].1
}

pub fn facility(zone: u8, arch: u8, seed: f32) -> Facility {
    use Facility::*;
    let p = (seed as f64 * 71.31).fract();
    match arch {
        9 | 11 => Factory,
        10 => Warehouse,
        2 => draw(p, &[(0.50, Market), (0.18, Arcade), (0.16, Books), (0.16, Gym)]),
        4 => draw(p, &[(0.42, Market), (0.24, Gallery), (0.20, School), (0.14, Clinic)]),
        3 => draw(p, &[(0.18, Grocery), (0.13, Boutique), (0.22, Restaurant), (0.16, Cafe), (0.10, Books), (0.08, Salon), (0.08, Bar), (0.05, Arcade)]),
        5 | 6 | 8 => Home,
        7 => Lobby,
        12.. => match zone {
            2 => Lobby,
            3 => draw(p, &[(0.6, Factory), (0.4, Warehouse)]),
            _ => draw(p, &[(0.36, Office), (0.16, Hotel), (0.10, Bank), (0.12, Market), (0.12, Arcade), (0.08, Restaurant), (0.06, Gallery)]),
        },
        _ if zone == 1 => draw(p, &[(0.55, Market), (0.25, Cafe), (0.20, Arcade)]),
        _ if zone == 2 => Lobby,
        _ => draw(p, &[(0.50, Office), (0.16, Bank), (0.14, Hotel), (0.10, Gallery), (0.10, Clinic)]),
    }
}

/// Who has storey `k` (from 1) above the gallery.
pub fn tenant(zone: u8, arch: u8, seed: f32, k: usize) -> Facility {
    tenant_over(facility(zone, arch, seed), seed, k)
}

/// The same, given the trade on the ground floor.
pub fn tenant_over(below: Facility, seed: f32, k: usize) -> Facility {
    use Facility::*;
    // Two storeys often go together
    let p = roll(seed, k / 2, 1.7);
    match below {
        Lobby => Home,
        Hotel => if k == 1 { Restaurant } else { Hotel },
        Bank => draw(p, &[(0.8, Office), (0.2, Bank)]),
        Office => draw(p, &[(0.62, Office), (0.08, Clinic), (0.08, School), (0.07, Gym), (0.09, Cafe), (0.06, Gallery)]),
        Clinic => draw(p, &[(0.7, Clinic), (0.3, Office)]),
        School => School,
        Gallery => draw(p, &[(0.5, Gallery), (0.5, Office)]),
        _ => draw(p, &[(0.14, Restaurant), (0.10, Cafe), (0.10, Boutique), (0.10, Books), (0.11, Salon), (0.12, Bar), (0.10, Arcade), (0.08, Gym), (0.08, Clinic), (0.07, School), (0.10, Office)]),
    }
}

impl Facility {
    /// Hours at which customers and staff are about: `(open, close)`.
    pub fn hours(self) -> Option<(f64, f64)> {
        match self {
            Facility::Office => Some((7.6, 19.5)),
            Facility::Bank | Facility::Clinic => Some((8.2, 18.0)),
            Facility::School => Some((8.0, 20.0)),
            Facility::Grocery => Some((5.0, 24.0)),
            Facility::Boutique | Facility::Salon => Some((9.0, 21.0)),
            Facility::Books | Facility::Gallery => Some((9.0, 20.5)),
            Facility::Restaurant => Some((6.5, 23.4)),
            Facility::Cafe => Some((6.0, 22.0)),
            Facility::Bar => Some((11.0, 24.0)),
            Facility::Arcade => Some((9.0, 24.0)),
            Facility::Gym => Some((6.0, 23.5)),
            Facility::Market => Some((6.5, 21.5)),
            Facility::Hotel => Some((0.0, 24.0)),
            Facility::Factory | Facility::Warehouse => Some((6.0, 21.0)),
            Facility::Home | Facility::Lobby => None,
        }
    }

    /// Share of the places that are taken at `hour`.
    pub fn bustle(self, staff: bool, hour: f64) -> f64 {
        let meal = (11.0..14.0).contains(&hour) || (17.5..21.0).contains(&hour);
        match (self, staff) {
            (Facility::Office | Facility::Bank, true) => 0.6,
            (Facility::Office | Facility::Bank, false) => 0.45,
            (Facility::Factory, true) => 0.45,
            (Facility::Warehouse, true) => 0.16,
            (_, true) => 1.0,
            (Facility::Restaurant, _) => if meal { 0.55 } else { 0.28 },
            (Facility::Cafe, _) => 0.42,
            (Facility::Bar, _) => if hour > 17.0 { 0.65 } else { 0.25 },
            (Facility::School, _) => 0.7,
            (Facility::Salon | Facility::Gym | Facility::Arcade | Facility::Clinic, _) => 0.5,
            (Facility::Hotel, _) => 0.3,
            (Facility::Boutique | Facility::Market | Facility::Books | Facility::Gallery, _) => 0.2,
            _ => 0.14,
        }
    }

    /// Name of the trade, for the directory in the lift.
    pub fn label(self) -> &'static str {
        match self {
            Facility::Office => "オフィス",
            Facility::Bank => "銀行",
            Facility::Grocery => "食料品店",
            Facility::Boutique => "洋服店",
            Facility::Restaurant => "レストラン",
            Facility::Market => "市場",
            Facility::Home => "住まい",
            Facility::Lobby => "玄関ホール",
            Facility::Factory => "工場",
            Facility::Warehouse => "倉庫",
            Facility::Cafe => "カフェ",
            Facility::Books => "本屋",
            Facility::Salon => "美容室",
            Facility::Bar => "酒場",
            Facility::Arcade => "ゲームセンター",
            Facility::Gym => "ジム",
            Facility::Clinic => "診療所",
            Facility::School => "学校",
            Facility::Hotel => "ホテル",
            Facility::Gallery => "展示室",
        }
    }
}

/// Where the back wall of the rooms people see stands; what is behind it stays private.
pub fn back_wall(spec: &EnterableSpec, home: bool) -> f64 {
    (-spec.half_d + spec.wall_t + 0.04).max(if home { -5.2 } else { -10.5 })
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
}

struct Planner {
    out: Interior,
    /// Free rectangle of each floor.
    area: [Option<Block>; 2],
    keep: Vec<Block>,
}

/// The space to furnish.
struct Fit {
    left: f64,
    right: f64,
    back: f64,
    front: f64,
    y: f64,
    top: f64,
    /// Index of the floor.
    fl: usize,
    /// Nothing but a wall on the left.
    open_left: bool,
    /// Windows in the walls on the left and on the right, along `z`.
    panes: [Vec<(f64, f64)>; 2],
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
        let (bu, bv) = (u + back.0 * 0.22, v + back.1 * 0.22);
        let (hu, hv) = (0.028 + 0.18 * back.1.abs(), 0.028 + 0.18 * back.0.abs());
        if mat == BLACK {
            // On castors, with a gap under the back
            self.brick(f, (u - 0.23, u + 0.23), (0.41, 0.48), (v - 0.23, v + 0.23), FABRIC);
            self.brick(f, (bu - hu, bu + hu), (0.58, 1.00), (bv - hv, bv + hv), FABRIC);
            let (su, sv) = (0.02 + 0.02 * back.1.abs(), 0.02 + 0.02 * back.0.abs());
            self.brick(f, (bu - su, bu + su), (0.44, 0.60), (bv - sv, bv + sv), BLACK);
            self.brick(f, (u - 0.03, u + 0.03), (0.06, 0.41), (v - 0.03, v + 0.03), STEEL);
            self.brick(f, (u - 0.26, u + 0.26), (0.03, 0.07), (v - 0.02, v + 0.02), BLACK);
            self.brick(f, (u - 0.02, u + 0.02), (0.03, 0.07), (v - 0.26, v + 0.26), BLACK);
            return;
        }
        self.brick(f, (u - 0.22, u + 0.22), (0.42, 0.47), (v - 0.22, v + 0.22), mat);
        self.brick(f, (bu - hu, bu + hu), (0.66, 0.90), (bv - hv, bv + hv), mat);
        for (a, b) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
            // The legs at the back go on to hold it
            let top = if a * back.0 + b * back.1 > 0.5 { 0.88 } else { 0.42 };
            let (x, z) = (u + 0.19 * a, v + 0.19 * b);
            self.brick(f, (x - 0.017, x + 0.017), (0.0, top), (z - 0.017, z + 0.017), if mat == OAK { STEEL } else { OAK });
        }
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
        self.brick(&f, (-0.22, 0.22), (0.75, 0.77), (0.08, 0.22), BLACK);
        self.brick(&f, (0.28, 0.34), (0.75, 0.78), (0.11, 0.20), BLACK);
        self.brick(&f, (-0.52, -0.44), (0.75, 0.85), (-0.06, 0.02), WHITE);
        self.brick(&f, (-0.62, -0.41), (0.75, 0.754), (0.06, 0.34), WHITE);
        self.brick(&f, (0.40, 0.71), (0.46, 0.468), (0.34, 0.352), STEEL);
        self.brick(&f, (0.40, 0.71), (0.22, 0.228), (0.34, 0.352), STEEL);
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
        if big {
            for (u, v) in [(-w + 0.07, -0.34), (w - 0.07, -0.34), (-w + 0.07, 0.34), (w - 0.07, 0.34)] {
                self.brick(&f, (u - 0.03, u + 0.03), (0.0, 0.70), (v - 0.03, v + 0.03), OAK);
            }
        } else {
            self.brick(&f, (-0.03, 0.03), (0.03, 0.70), (-0.03, 0.03), STEEL);
            self.brick(&f, (-0.22, 0.22), (0.0, 0.03), (-0.22, 0.22), BLACK);
        }
        self.brick(&f, (-0.03, 0.03), (0.75, 0.84), (-0.03, 0.03), GOODS);
        let n = if big { 2 } else { 1 };
        for i in 0..n {
            let u = if big { -0.42 + 0.84 * i as f64 } else { 0.0 };
            for s in [-1.0, 1.0] {
                self.brick(&f, (u - 0.12, u + 0.12), (0.75, 0.775), (0.24 * s - 0.11, 0.24 * s + 0.11), WHITE);
                self.brick(&f, (u - 0.07, u + 0.07), (0.775, 0.81), (0.24 * s - 0.07, 0.24 * s + 0.07), FRUIT);
                self.brick(&f, (u + 0.16 * s - 0.03, u + 0.16 * s + 0.03), (0.75, 0.86), (0.16 * s - 0.03, 0.16 * s + 0.03), WHITE);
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
        self.brick(&f, (-hw, hw - 0.72), (0.08, 0.88), (-0.32, 0.26), WHITE);
        self.brick(&f, (-hw, hw - 0.72), (0.0, 0.08), (-0.32, 0.22), BLACK);
        let doors = ((w - 0.72) / 0.55).round().max(1.0) as usize;
        for i in 0..doors {
            let (a, d) = (-hw + (w - 0.72) * i as f64 / doors as f64, (w - 0.72) / doors as f64);
            self.brick(&f, (a + 0.006, a + d - 0.006), (0.10, 0.70), (0.26, 0.28), WHITE);
            self.brick(&f, (a + 0.006, a + d - 0.006), (0.712, 0.86), (0.26, 0.28), WHITE);
            self.brick(&f, (a + d * 0.3, a + d * 0.7), (0.65, 0.665), (0.28, 0.30), STEEL);
        }
        // Sink and tap
        let su = hw - 1.05;
        self.brick(&f, (su - 0.22, su + 0.22), (0.93, 0.936), (-0.18, 0.18), STEEL);
        self.brick(&f, (su - 0.015, su + 0.015), (0.93, 1.20), (-0.25, -0.22), STEEL);
        self.brick(&f, (su - 0.015, su + 0.015), (1.17, 1.20), (-0.25, -0.02), STEEL);
        self.brick(&f, (hw - 0.70, hw), (1.28, 1.29), (0.318, 0.322), BLACK);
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
        self.brick(&f, (-hw + 0.02, hw - 0.02), (0.10, 0.28), (-0.40, 0.40), FABRIC);
        self.brick(&f, (-hw, hw), (0.12, 0.74), (-0.42, -0.27), FABRIC);
        for u in [-hw, hw - 0.16] {
            self.brick(&f, (u, u + 0.16), (0.10, 0.60), (-0.40, 0.42), FABRIC);
            for v in [-0.36, 0.33] {
                self.brick(&f, (u + 0.06, u + 0.10), (0.0, 0.10), (v, v + 0.04), BLACK);
            }
        }
        let n = ((w - 0.3) / 0.75) as usize;
        for i in 0..n {
            let u = (hw - 0.16) * (2.0 * (i as f64 + 0.5) / n as f64 - 1.0);
            let half = (hw - 0.16) / n as f64 - 0.004;
            self.brick(&f, (u - half, u + half), (0.27, 0.43), (-0.27, 0.41), FABRIC);
            self.brick(&f, (u - half, u + half), (0.42, 0.86), (-0.32, -0.14), FABRIC);
            if i % 2 == 0 {
                self.brick(&f, (u - 0.18, u + 0.18), (0.43, 0.75), (-0.15, -0.03), CLOTHES);
            }
            self.spot(&f, u, 0.12, (0.0, 1.0), (u, 0.66), Act::Rest, false);
        }
        true
    }

    /// Beside a sofa: a lamp on a foot.
    fn lamp(&mut self, f: Frame) {
        if self.claim(&f, (-0.17, 0.17), (-0.17, 0.17), 1.7) {
            self.brick(&f, (-0.14, 0.14), (0.0, 0.03), (-0.14, 0.14), BLACK);
            self.brick(&f, (-0.012, 0.012), (0.03, 1.32), (-0.012, 0.012), BLACK);
            self.brick(&f, (-0.17, 0.17), (1.30, 1.55), (-0.17, 0.17), LAMP);
        }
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
            self.brick(&f, (-0.63, 0.63), (0.61, 1.33), (-0.03, -0.02), if crate::room_shapes::is_plain() { SCREEN } else { code(Thing::Television, f.q) });
            self.brick(&f, (-0.1, 0.1), (0.45, 0.58), (-0.08, -0.03), BLACK);
        }
    }

    /// The head end is at the back, along `-v`.
    fn bed(&mut self, f: Frame, w: f64) -> bool {
        let hw = w * 0.5;
        if !self.claim(&f, (-hw, hw), (-1.05, 1.05), 0.6) {
            return false;
        }
        let plain = crate::room_shapes::is_plain();
        if plain {
            self.brick(&f, (-hw, hw), (0.0, 0.32), (-1.05, 1.05), OAK);
            self.brick(&f, (-hw, hw), (0.32, 1.0), (-1.05, -0.98), OAK);
            self.brick(&f, (-hw + 0.03, hw - 0.03), (0.32, 0.50), (-0.98, 1.02), LINEN);
            self.brick(&f, (-hw + 0.01, hw - 0.01), (0.34, 0.53), (0.10, 1.04), CLOTHES);
        } else {
            self.brick(&f, (-hw, hw), (0.0, 1.0), (-1.05, 1.05), code(Thing::Bed, f.q));
        }
        for i in 0..if w > 1.2 { 2 } else { 1 } {
            let u = if w > 1.2 { -0.36 + 0.72 * i as f64 } else { 0.0 };
            if plain {
                self.brick(&f, (u - 0.26, u + 0.26), (0.50, 0.60), (-0.94, -0.58), LINEN);
            }
            // They lie on it, so its own block does not count
            let block = self.out.blocks.pop();
            self.spot(&f, u, 0.80, (0.0, 1.0), (u, 1.38), Act::Sleep, false);
            self.out.blocks.extend(block);
        }
        true
    }

    /// Beside a bed: a drawer and a small lamp.
    fn nightstand(&mut self, f: Frame) {
        if !crate::room_shapes::is_plain() && self.claim(&f, (-0.22, 0.22), (-0.20, 0.20), 1.0) {
            self.brick(&f, (-0.20, 0.20), (0.12, 0.48), (-0.18, 0.16), OAK);
            self.brick(&f, (-0.22, 0.22), (0.48, 0.51), (-0.20, 0.20), OAK);
            self.brick(&f, (-0.185, 0.185), (0.31, 0.46), (0.16, 0.175), OAK);
            self.brick(&f, (-0.06, 0.06), (0.38, 0.395), (0.175, 0.195), STEEL);
            for u in [-0.19, 0.16] {
                for v in [-0.17, 0.13] {
                    self.brick(&f, (u, u + 0.03), (0.0, 0.12), (v, v + 0.03), OAK);
                }
            }
            self.brick(&f, (-0.06, 0.06), (0.51, 0.53), (-0.10, 0.02), BLACK);
            self.brick(&f, (-0.01, 0.01), (0.53, 0.78), (-0.05, -0.03), BLACK);
            self.brick(&f, (-0.12, 0.12), (0.74, 0.92), (-0.16, 0.08), LAMP);
        }
    }

    fn wardrobe(&mut self, f: Frame) {
        if !crate::room_shapes::is_plain() && self.claim(&f, (-0.62, 0.62), (-0.29, 0.31), 2.1) {
            self.brick(&f, (-0.60, 0.60), (0.0, 0.08), (-0.26, 0.24), BLACK);
            self.brick(&f, (-0.62, 0.62), (0.08, 2.05), (-0.29, 0.26), OAK);
            self.brick(&f, (-0.64, 0.64), (2.05, 2.09), (-0.29, 0.30), OAK);
            for (a, b, h) in [(-0.60, -0.004, -0.05), (0.004, 0.60, 0.05)] {
                self.brick(&f, (a, b), (0.11, 2.03), (0.26, 0.283), OAK);
                self.brick(&f, (h - 0.008, h + 0.008), (0.95, 1.22), (0.283, 0.305), STEEL);
            }
        }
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
            if crate::room_shapes::is_plain() {
                self.brick(&f, (-0.95, 0.95), (0.0, 0.62), (-0.45, 0.45), OAK);
                self.brick(&f, (-0.90, 0.90), (0.62, 0.74), (0.02, 0.42), FRUIT);
                self.brick(&f, (-0.95, 0.95), (0.62, 0.82), (-0.45, 0.0), OAK);
                self.brick(&f, (-0.90, 0.90), (0.82, 0.94), (-0.42, -0.03), FRUIT);
            } else {
                self.brick(&f, (-0.95, 0.95), (0.0, 1.05), (-0.45, 0.45), code(Thing::Fruit, f.q));
            }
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

    /// Two benches with a table between them; people slide in from the ends.
    fn booth(&mut self, f: Frame) -> bool {
        if !self.claim(&f, (-0.62, 0.62), (-1.06, 1.06), 1.1) {
            return false;
        }
        self.brick(&f, (-0.62, 0.62), (0.70, 0.75), (-0.36, 0.36), OAK);
        self.brick(&f, (-0.05, 0.05), (0.0, 0.70), (-0.05, 0.05), BLACK);
        for s in [-1.0, 1.0] {
            let v = |a: f64, b: f64| ((s * a).min(s * b), (s * a).max(s * b));
            self.brick(&f, (-0.62, 0.62), (0.08, 0.44), v(0.50, 0.94), FABRIC);
            self.brick(&f, (-0.62, 0.62), (0.44, 1.12), v(0.94, 1.06), FABRIC);
            for u in [-0.30, 0.30] {
                self.brick(&f, (u - 0.11, u + 0.11), (0.75, 0.775), v(0.10, 0.30), WHITE);
                self.brick(&f, (u - 0.06, u + 0.06), (0.775, 0.82), v(0.14, 0.26), FRUIT);
            }
            let block = self.out.blocks.pop();
            for u in [-0.30f64, 0.30] {
                self.spot(&f, u, 0.72 * s, (0.0, -s), (1.0 * u.signum(), 0.72 * s), Act::Eat, false);
            }
            self.out.blocks.extend(block);
        }
        true
    }

    fn stool(&mut self, f: &Frame, u: f64, v: f64) {
        self.brick(f, (u - 0.17, u + 0.17), (0.42, 0.50), (v - 0.17, v + 0.17), FABRIC);
        self.brick(f, (u - 0.03, u + 0.03), (0.0, 0.42), (v - 0.03, v + 0.03), STEEL);
    }

    /// Bar with stools in front and bottles behind.
    fn bar(&mut self, f: Frame, w: f64, gap_u: f64) -> bool {
        let hw = w * 0.5;
        if !self.claim(&f, (-hw, hw), (-0.30, 0.30), 1.1) {
            return false;
        }
        self.brick(&f, (-hw, hw), (0.0, 0.86), (-0.26, 0.20), OAK);
        self.brick(&f, (-hw, hw), (0.86, 0.92), (-0.30, 0.30), MARBLE);
        self.brick(&f, (-hw, hw), (0.10, 0.16), (0.20, 0.23), GLOW);
        let n = (w / 0.75) as usize;
        for i in 0..n {
            let u = hw * (2.0 * (i as f64 + 0.5) / n as f64 - 1.0);
            self.stool(&f, u, 0.62);
            self.brick(&f, (u - 0.04, u + 0.04), (0.92, 1.04), (0.02, 0.10), GOODS);
            self.spot(&f, u, 0.60, (0.0, -1.0), (u, 1.05), Act::Eat, false);
        }
        self.brick(&f, (hw - 0.5, hw - 0.15), (0.92, 1.25), (-0.24, 0.02), STEEL);
        for u in [-hw * 0.5, hw * 0.5] {
            self.spot(&f, u, -0.66, (0.0, 1.0), (gap_u, -0.66), Act::Serve, true);
        }
        self.spot(&f, gap_u.signum() * (hw - 0.25), 0.72, (0.0, -1.0), (gap_u.signum() * (hw - 0.25), 0.95), Act::Pay, false);
        true
    }

    /// Mirror and chair, with room for somebody behind it.
    fn barber(&mut self, f: Frame) -> bool {
        if !self.claim(&f, (-0.62, 0.62), (-0.24, 0.24), 2.1) {
            return false;
        }
        self.brick(&f, (-0.60, 0.60), (0.72, 0.78), (-0.20, 0.20), MARBLE);
        self.brick(&f, (-0.52, 0.52), (0.95, 1.95), (-0.24, -0.20), MIRROR);
        self.brick(&f, (-0.56, 0.56), (1.95, 2.02), (-0.24, -0.14), LAMP);
        self.brick(&f, (-0.45, -0.10), (0.78, 0.98), (-0.14, 0.02), GOODS);
        self.brick(&f, (-0.27, 0.27), (0.36, 0.48), (0.62, 1.12), BLACK);
        self.brick(&f, (-0.25, 0.25), (0.48, 1.05), (1.06, 1.14), BLACK);
        self.brick(&f, (-0.06, 0.06), (0.0, 0.36), (0.80, 0.92), STEEL);
        self.spot(&f, 0.0, 0.84, (0.0, -1.0), (0.0, 1.55), Act::Rest, false);
        self.spot(&f, 0.10, 1.42, (0.0, -1.0), (0.10, 1.55), Act::Operate, true);
        true
    }

    /// A game cabinet with its stool.
    fn cabinet(&mut self, f: Frame) -> bool {
        if !self.claim(&f, (-0.38, 0.38), (-0.36, 0.36), 1.8) {
            return false;
        }
        if crate::room_shapes::is_plain() {
            self.brick(&f, (-0.38, 0.38), (0.0, 1.78), (-0.36, -0.05), BLACK);
            self.brick(&f, (-0.38, 0.38), (0.0, 0.86), (-0.05, 0.30), BLACK);
            self.brick(&f, (-0.32, 0.32), (0.95, 1.45), (-0.05, -0.04), GAME);
            self.brick(&f, (-0.38, 0.38), (1.50, 1.74), (-0.05, -0.02), GLOW);
            self.brick(&f, (-0.12, -0.08), (0.86, 0.98), (0.10, 0.14), HAZARD);
        } else {
            self.brick(&f, (-0.38, 0.38), (0.0, 1.80), (-0.36, 0.36), code(Thing::Cabinet, f.q));
        }
        self.stool(&f, 0.0, 0.66);
        self.spot(&f, 0.0, 0.62, (0.0, -1.0), (0.0, 1.05), Act::Type, false);
        true
    }

    /// A glass case with prizes.
    fn claw(&mut self, f: Frame) {
        if self.claim(&f, (-0.45, 0.45), (-0.45, 0.45), 1.95) {
            if !crate::room_shapes::is_plain() {
                self.brick(&f, (-0.45, 0.45), (0.0, 1.95), (-0.45, 0.45), code(Thing::Crane, f.q));
                self.spot(&f, 0.0, 0.85, (0.0, -1.0), (0.0, 0.95), Act::Operate, false);
                return;
            }
            self.brick(&f, (-0.45, 0.45), (0.0, 0.80), (-0.45, 0.45), GLOW);
            self.brick(&f, (-0.40, 0.40), (0.80, 1.15), (-0.40, 0.40), CLOTHES);
            for (u, v) in [(-0.45, -0.45), (0.41, -0.45), (-0.45, 0.41), (0.41, 0.41)] {
                self.brick(&f, (u, u + 0.04), (0.80, 1.80), (v, v + 0.04), WHITE);
            }
            self.brick(&f, (-0.45, 0.45), (1.80, 1.95), (-0.45, 0.45), GLOW);
            self.brick(&f, (-0.02, 0.02), (1.35, 1.80), (-0.02, 0.02), STEEL);
            self.spot(&f, 0.0, 0.85, (0.0, -1.0), (0.0, 0.95), Act::Operate, false);
        }
    }

    fn treadmill(&mut self, f: Frame) {
        if self.claim(&f, (-0.42, 0.42), (-0.85, 0.80), 0.14) {
            self.brick(&f, (-0.40, 0.40), (0.0, 0.14), (-0.85, 0.80), BLACK);
            for u in [-0.40, 0.35] {
                self.brick(&f, (u, u + 0.05), (0.14, 1.20), (-0.80, -0.72), STEEL);
                self.brick(&f, (u, u + 0.05), (0.92, 0.97), (-0.72, -0.15), STEEL);
            }
            self.brick(&f, (-0.34, 0.34), (1.12, 1.42), (-0.80, -0.75), BLACK);
            self.brick(&f, (-0.30, 0.30), (1.15, 1.38), (-0.75, -0.745), SCREEN);
            let block = self.out.blocks.pop();
            self.spot(&f, 0.0, 0.05, (0.0, -1.0), (0.0, 1.15), Act::Run, false);
            self.out.blocks.extend(block);
        }
    }

    fn weights(&mut self, f: Frame) {
        if self.claim(&f, (-0.8, 0.8), (-0.26, 0.26), 1.1) {
            for (y, n) in [(0.28, 5), (0.72, 6)] {
                self.brick(&f, (-0.8, 0.8), (y - 0.06, y), (-0.26, 0.20), STEEL);
                for i in 0..n {
                    let u = -0.8 + 1.6 * (i as f64 + 0.5) / n as f64;
                    self.brick(&f, (u - 0.09, u + 0.09), (y, y + 0.18), (-0.20, 0.16), if i % 2 == 0 { BLACK } else { GLOW });
                }
            }
            self.patrons(&f, 0.8, 0.70, Act::Operate, false);
        }
    }

    /// Couch behind a curtain, and the doctor's stool.
    fn couch(&mut self, f: Frame) -> bool {
        if !self.claim(&f, (-0.42, 0.42), (-1.0, 1.0), 0.6) {
            return false;
        }
        if crate::room_shapes::is_plain() {
            self.brick(&f, (-0.40, 0.40), (0.38, 0.50), (-0.98, 0.98), LINEN);
            self.brick(&f, (-0.36, 0.36), (0.0, 0.38), (-0.85, 0.85), WHITE);
            self.brick(&f, (-0.26, 0.26), (0.50, 0.60), (-0.94, -0.58), LINEN);
            self.brick(&f, (-0.72, -0.69), (0.35, 2.05), (-1.0, 0.95), LINEN);
        } else {
            self.brick(&f, (-0.40, 0.40), (0.0, 0.60), (-0.98, 0.98), code(Thing::Couch, f.q));
            self.brick(&f, (-0.72, -0.69), (0.0, 2.06), (-0.97, 0.97), code(Thing::Screen, f.q));
        }
        let block = self.out.blocks.pop();
        self.spot(&f, 0.0, 0.80, (0.0, 1.0), (0.0, 1.38), Act::Sleep, false);
        self.out.blocks.extend(block);
        self.spot(&f, 0.72, 0.1, (-1.0, 0.0), (0.72, 1.38), Act::Operate, true);
        true
    }

    /// Small desk of a pupil, who looks towards `-v`.
    fn pupil(&mut self, f: Frame) -> bool {
        if !self.claim(&f, (-0.34, 0.34), (-0.24, 0.24), 0.75) {
            return false;
        }
        self.brick(&f, (-0.34, 0.34), (0.66, 0.70), (-0.24, 0.24), OAK);
        for u in [-0.32, 0.29] {
            self.brick(&f, (u, u + 0.03), (0.0, 0.66), (-0.20, 0.20), STEEL);
        }
        self.brick(&f, (-0.18, 0.08), (0.70, 0.725), (-0.12, 0.10), BOOKS);
        self.chair(&f, 0.0, 0.55, (0.0, 1.0), OAK);
        self.spot(&f, 0.0, 0.50, (0.0, -1.0), (0.0, 0.95), Act::Meet, false);
        true
    }

    /// Writing on the wall behind somebody who explains it.
    fn board(&mut self, f: Frame, w: f64) {
        self.brick(&f, (-w * 0.5, w * 0.5), (0.85, 2.05), (0.0, 0.04), LEAF);
        self.brick(&f, (-w * 0.5 - 0.05, w * 0.5 + 0.05), (0.80, 0.85), (0.0, 0.10), OAK);
        self.spot(&f, 0.0, 0.55, (0.0, 1.0), (0.0, 0.55), Act::Serve, true);
        self.spot(&f, w * 0.35, 0.55, (0.0, 1.0), (w * 0.35, 0.55), Act::Serve, true);
    }

    /// Something precious on a plinth.
    fn exhibit(&mut self, f: Frame, kind: usize) {
        if self.claim(&f, (-0.40, 0.40), (-0.40, 0.40), 1.9) {
            self.brick(&f, (-0.36, 0.36), (0.0, 0.85), (-0.36, 0.36), WHITE);
            match kind % 4 {
                _ if !crate::room_shapes::is_plain() => self.brick(&f, (-0.3, 0.3), (0.85, 1.75), (-0.3, 0.3), code(Thing::Sculpture, f.q)),
                0 => {
                    self.brick(&f, (-0.10, 0.10), (0.85, 1.35), (-0.10, 0.10), STEEL);
                    self.brick(&f, (-0.24, 0.24), (1.20, 1.60), (-0.12, 0.12), STEEL);
                    self.brick(&f, (-0.10, 0.10), (1.60, 1.86), (-0.10, 0.10), STEEL);
                }
                1 => {
                    self.brick(&f, (-0.16, 0.16), (0.85, 1.20), (-0.16, 0.16), FABRIC);
                    self.brick(&f, (-0.24, 0.24), (1.00, 1.45), (-0.24, 0.24), FABRIC);
                    self.brick(&f, (-0.12, 0.12), (1.45, 1.62), (-0.12, 0.12), FABRIC);
                }
                2 => {
                    self.brick(&f, (-0.28, 0.0), (0.85, 1.25), (-0.20, 0.08), GLOW);
                    self.brick(&f, (-0.06, 0.24), (1.15, 1.60), (-0.10, 0.20), MARBLE);
                }
                _ => {
                    self.brick(&f, (-0.26, 0.26), (0.90, 1.02), (-0.18, 0.18), HAZARD);
                    self.brick(&f, (-0.06, 0.06), (1.02, 1.75), (-0.06, 0.06), WHITE);
                    self.brick(&f, (-0.20, 0.20), (1.45, 1.52), (-0.03, 0.03), STEEL);
                }
            }
            self.spot(&f, 0.0, 0.85, (0.0, -1.0), (0.0, 0.95), Act::Browse, false);
            self.spot(&f, 0.85, 0.0, (-1.0, 0.0), (0.85, 0.95), Act::Browse, false);
        }
    }

    /// Folded clothes on a low table.
    fn heap(&mut self, f: Frame) {
        if self.claim(&f, (-0.75, 0.75), (-0.42, 0.42), 0.95) {
            self.brick(&f, (-0.75, 0.75), (0.66, 0.72), (-0.42, 0.42), OAK);
            self.brick(&f, (-0.70, 0.70), (0.0, 0.66), (-0.05, 0.05), WHITE);
            for i in 0..4 {
                let u = -0.54 + 0.36 * i as f64;
                self.brick(&f, (u - 0.14, u + 0.14), (0.72, 0.80 + 0.05 * (i % 3) as f64), (-0.32, 0.30), CLOTHES);
            }
            self.patrons(&f, 0.75, 0.82, Act::Browse, false);
        }
    }

    /// Carpet under whatever stands there.
    fn rug(&mut self, f: Frame, w: f64, d: f64) {
        self.brick(&f, (-w * 0.5, w * 0.5), (0.0, 0.012), (-d * 0.5, d * 0.5), CARPET);
    }

    fn picture(&mut self, f: &Frame, u: (f64, f64), y: (f64, f64), v: (f64, f64)) {
        let set = match self.what() {
            Facility::Gallery => 2,
            Facility::Home | Facility::Hotel | Facility::Lobby | Facility::Restaurant | Facility::Cafe | Facility::Clinic | Facility::Bank | Facility::Office => 0,
            _ => 1,
        };
        self.brick(f, u, y, v, if crate::room_shapes::is_plain() { ART } else { crate::room_things::art(set, f.q) });
    }

    /// Pictures and mirrors on the walls between the windows, where nothing tall stands before them.
    fn hang(&mut self, r: &Fit, style: usize) {
        for side in 0..2 {
            if side == 0 && !r.open_left || side == 1 && (style % 3 == 1 || r.right > 80.0) {
                continue;
            }
            // Middle and width of the places there are
            let mut at: Vec<(f64, f64)> = Vec::new();
            if r.panes[side].is_empty() {
                at.extend((0..((r.front - r.back) / 2.6) as usize).map(|i| (r.back + 1.4 + 2.6 * i as f64, 2.0)));
            } else {
                at.extend(r.panes[side].windows(2).map(|w| ((w[0].1 + w[1].0) * 0.5, w[1].0 - w[0].1 - 0.75)));
            }
            for (i, (z, room)) in at.into_iter().enumerate() {
                let (w, h) = [(0.5, 0.35), (0.35, 0.5), (0.8, 0.5)][(i + style) % 3];
                let k = (room * 0.5 / w).min(1.0);
                let (w, h) = (w * k, h * k);
                if w < 0.2 || z - w < r.back + 0.1 || z + w > r.front - 0.1 {
                    continue;
                }
                let f = if side == 0 { Frame { x: r.left - 0.1, z, y: r.y, q: 1 } } else { Frame { x: r.right, z, y: r.y, q: 3 } };
                let place = Block { x0: f.x - 0.06, x1: f.x + 0.06, z0: z - w, z1: z + w, y0: r.y + 1.65 - h, y1: r.y + 1.65 + h };
                let floor = self.out.floors[0];
                if self.keep.iter().chain(&self.out.blocks).any(|b| b.y1 > floor && b.hits(&place, 0.0) && b.x1 - b.x0 < 8.0 && b.z1 - b.z0 < 8.0) {
                    continue;
                }
                if side == 1 && style % 5 == 4 {
                    self.brick(&f, (-w - 0.03, w + 0.03), (1.62 - h, 1.68 + h), (-0.04, 0.012), OAK);
                    self.brick(&f, (-w, w), (1.65 - h, 1.65 + h), (0.0, 0.016), MIRROR);
                } else {
                    self.picture(&f, (-w, w), (1.65 - h, 1.65 + h), (-0.04, 0.03));
                }
            }
        }
    }

    /// Pictures along the side walls, lamps over the middle, plants: every place looks a little different.
    fn decorate(&mut self, r: &Fit, style: usize) {
        let quiet = matches!(self.what(), Facility::Factory | Facility::Warehouse);
        if quiet {
            return;
        }
        let n = if crate::room_shapes::is_plain() { ((r.front - r.back) / 2.6) as usize } else { 0 };
        if n == 0 {
            self.hang(r, style);
        }
        for i in 0..n {
            let z = r.back + 1.4 + 2.6 * i as f64;
            let (w, h) = [(0.5, 0.35), (0.35, 0.5), (0.8, 0.5)][(i + style) % 3];
            if style % 3 != 1 && r.right < 80.0 {
                self.brick(&Frame { x: r.right, z, y: r.y, q: 3 }, (-w, w), (1.65 - h, 1.65 + h), (0.0, 0.03), if style % 5 == 4 { MIRROR } else { ART });
            }
            if r.open_left {
                self.brick(&Frame { x: r.left - 0.1, z, y: r.y, q: 1 }, (-w, w), (1.65 - h, 1.65 + h), (0.0, 0.03), ART);
            }
        }
        // Over the lane
        let top = r.top - r.y;
        let m = ((r.front - r.back) / 2.2) as usize;
        for i in 0..m {
            let z = r.back + 1.2 + 2.2 * i as f64;
            let f = Frame { x: 0.0, z, y: r.y, q: 0 };
            match style % 4 {
                0 if top > 2.9 => {
                    for u in [-1.4, 1.4] {
                        self.brick(&f, (u - 0.012, u + 0.012), (2.45, top), (-0.012, 0.012), BLACK);
                        self.brick(&f, (u - 0.17, u + 0.17), (2.25, 2.45), (-0.17, 0.17), LAMP);
                    }
                }
                1 => self.brick(&f, (-0.05, 0.05), (top - 0.10, top - 0.04), (-0.9, 0.9), LAMP),
                2 => {
                    self.brick(&f, (-3.2, 3.2), (top - 0.22, top - 0.02), (-0.09, 0.09), OAK);
                }
                _ => {}
            }
        }
        if style % 2 == 0 {
            self.brick(&Frame { x: 0.0, z: (r.front + r.back) * 0.5, y: r.y, q: 0 }, (-0.62, 0.62), (0.0, 0.012), ((r.back - r.front) * 0.5 + 0.9, (r.front - r.back) * 0.5 - 0.3), CARPET);
        }
    }

    /// Furnish a floor. `v` picks between the layouts of each trade.
    fn fit_out(&mut self, r: &Fit, v: usize) {
        let what = self.what();
        let (fl, y, left, right, back, zf) = (r.fl, r.y, r.left, r.right, r.back, r.front);
        let front = zf - 0.55;
        let room_l = -LANE - left;
        let q = move |x: f64, z: f64, q: u8| Frame { x, z, y, q };
        let home_bed = fl == 0 && self.area[1].is_none();
        match what {
            Facility::Office | Facility::Bank => {
                let w = (room_l - 0.3).min(if what == Facility::Bank { 5.4 } else { 2.8 });
                let cz = front - if what == Facility::Bank { 3.6 } else { 1.9 };
                if w > 1.6 {
                    self.counter(q(-LANE - 0.1 - w * 0.5, cz, 0), w, w * 0.5 + 0.4, ((w / 1.7) as usize).max(1));
                }
                if v % 2 == 0 {
                    self.sofa(q(left + 0.45, front - 0.6, 1), 1.9);
                    self.sofa(q(right - 0.45, front - 0.6, 3), 1.9);
                } else {
                    self.dining(q(right - 1.2, front - 0.9, 0), true);
                    self.sofa(q(left + 0.45, front - 0.6, 1), 1.9);
                }
                self.pot(left + 0.3, zf - 0.3, y);
                self.pot(right - 0.3, zf - 0.3, y);
                let z0 = cz - 1.9;
                match v % 4 {
                    // Rows, with a meeting table at the back
                    0 => {
                        if room_l > 4.2 {
                            self.meeting(q(left + 1.5, back + 1.4, 0));
                        }
                        self.rows(fl, z0, back + 0.4, 2.15, |p, _, z| p.row(fl, 1.62, 6, |p, x| { p.desk(q(x, z, 0)); }));
                    }
                    // Teams face to face
                    1 => self.rows(fl, z0, back + 1.4, 4.3, |p, _, z| {
                        p.row(fl, 1.56, 7, |p, x| {
                            if p.desk(q(x, z, 0)) {
                                p.desk(q(x, z - 0.80, 2));
                            }
                        });
                    }),
                    // Meeting rooms on one side, desks on the other
                    2 => self.rows(fl, z0, back + 0.6, 3.3, |p, i, z| {
                        p.meeting(q(LANE + 1.6, z, 0));
                        if i % 2 == 1 {
                            p.meeting(q(LANE + 5.0, z, 0));
                        }
                        for k in 0..4 {
                            p.desk(q(-LANE - 0.9 - 1.62 * k as f64, z, 0));
                        }
                    }),
                    // Along the walls, with a lounge in the middle
                    _ => {
                        self.rows(fl, z0, back + 0.8, 1.65, |p, _, z| {
                            p.desk(q(right - 0.42, z, 3));
                            p.desk(q(left + 0.42, z, 1));
                        });
                        self.rows(fl, z0 - 0.4, back + 1.0, 3.6, |p, i, z| {
                            if i % 2 == 0 { p.row(fl, 2.4, 2, |p, x| { p.dining(q(x, z, 0), true); }) } else { p.row(fl, 1.62, 3, |p, x| { p.desk(q(x, z, 0)); }) }
                        });
                    }
                }
                self.shelf(q(right - 0.26, back + 0.9, 3), 1.4, 2.0, BOOKS, true);
            }
            Facility::Grocery | Facility::Boutique => {
                let w = (front - back - 2.0).min(3.4);
                // Along the left wall, staff behind it
                self.counter(q(left + 1.45, zf - 0.5 - w * 0.5, 1), w, w * 0.5 + 0.35, 2);
                let goods = if what == Facility::Grocery { GOODS } else { CLOTHES };
                self.rows(fl, front - 1.3, back + 2.0, if what == Facility::Grocery { 2.5 } else { 2.0 }, |p, i, z| {
                    if what == Facility::Grocery {
                        if v % 2 == 1 && i == 0 {
                            p.row(fl, 2.1, 3, |p, x| p.stand(q(x, z, 0)));
                        } else {
                            for w in [3.8, 2.6, 1.5] {
                                p.row(fl, w, 2, |p, x| p.gondola(x, z, y, w - 0.1, GOODS));
                            }
                        }
                    } else if (i + v) % 3 == 1 {
                        p.row(fl, 1.7, 3, |p, x| p.heap(q(x, z, 0)));
                    } else {
                        p.row(fl, 1.7, 3, |p, x| p.rack(q(x, z, 0)));
                    }
                });
                self.row(fl, 1.5, 6, |p, x| { p.shelf(q(x, back + 0.26, 0), 1.46, 2.1, goods, false); });
                self.rows(fl, front, back + 1.0, 1.55, |p, i, z| {
                    if what == Facility::Boutique && i % 3 == 1 {
                        p.brick(&q(right, z, 3), (-0.45, 0.45), (0.2, 2.05), (0.0, 0.04), MIRROR);
                    } else {
                        p.shelf(q(right - 0.26, z, 3), 1.5, 2.1, goods, false);
                    }
                });
                self.pot(left + 0.3, back + 0.3, y);
            }
            Facility::Books => {
                let w = (front - back - 2.0).min(2.6);
                self.counter(q(left + 1.45, zf - 0.5 - w * 0.5, 1), w, w * 0.5 + 0.35, 1);
                let reading = v % 2;
                self.rows(fl, front - 1.3, back + 1.9, 2.3, |p, i, z| {
                    if i % 3 == 2 * reading {
                        p.row(fl, 2.2, 3, |p, x| { p.dining(q(x, z, 0), true); });
                    } else {
                        for w in [3.8, 2.6, 1.5] {
                            p.row(fl, w, 2, |p, x| p.gondola(x, z, y, w - 0.1, BOOKS));
                        }
                    }
                });
                self.row(fl, 1.5, 7, |p, x| { p.shelf(q(x, back + 0.26, 0), 1.46, 2.3, BOOKS, false); });
                self.rows(fl, front, back + 1.0, 1.55, |p, _, z| { p.shelf(q(right - 0.26, z, 3), 1.5, 2.3, BOOKS, false); });
                self.sofa(q(right - 0.45, front - 0.5, 3), 1.6);
            }
            Facility::Restaurant | Facility::Cafe => {
                let cafe = what == Facility::Cafe;
                let w = (room_l - 0.1).min(if cafe { 3.6 } else { 5.0 });
                let left_side = self.kitchen(q(left + w * 0.5, back + 0.34, 0), w, true);
                if left_side {
                    self.counter(q(left + w * 0.5, back + 2.35, 0), w, w * 0.5 + 0.3, 1);
                } else {
                    // Behind the stairs there is no room for it
                    let w = (right - LANE - 0.5).min(4.4);
                    self.kitchen(q(right - w * 0.5, back + 0.34, 0), w, true);
                    self.counter(q(right - w * 0.5, back + 2.35, 0), w, -w * 0.5 - 0.3, 1);
                }
                if left_side && v % 3 == 1 {
                    let bw = (right - LANE - 0.5).min(4.6);
                    if bw > 2.0 {
                        self.bar(q(right - bw * 0.5, back + 1.4, 0), bw, -bw * 0.5 - 0.3);
                    }
                }
                if cafe && v % 2 == 0 {
                    self.sofa(q(right - 0.45, front - 0.8, 3), 2.4);
                    self.sofa(q(left + 0.45, front - 0.8, 1), 2.4);
                    self.low_table(q(right - 1.75, front - 0.8, 3));
                }
                self.rows(fl, front - 0.8, back + 0.9, 2.75, |p, i, z| match (v + if cafe { i } else { 0 }) % 3 {
                    0 => p.row(fl, 1.35, 6, |p, x| { p.dining(q(x, z, 0), false); }),
                    1 => p.row(fl, 2.25, 4, |p, x| { p.booth(q(x, z, 1)); }),
                    _ => p.row(fl, 2.2, 4, |p, x| { p.dining(q(x, z, 0), true); }),
                });
                self.pot(left + 0.3, zf - 0.3, y);
                self.pot(right - 0.3, zf - 0.3, y);
            }
            Facility::Bar => {
                let w = (front - back - 2.2).min(6.0).min(room_l * 3.0);
                // Along the right wall with the bottles behind it
                self.shelf(q(right - 0.26, back + 1.2 + w * 0.5, 3), w, 2.1, GOODS, true);
                if !self.bar(q(right - 1.75, back + 1.2 + w * 0.5, 3), w, w * 0.5 + 0.35) {
                    let w = (room_l - 0.5).min(4.0);
                    self.bar(q(left + w * 0.5, back + 1.4, 0), w, w * 0.5 + 0.35);
                }
                self.rows(fl, front - 0.8, back + 1.0, 2.75, |p, i, z| {
                    if (i + v) % 2 == 0 { p.row(fl, 2.25, 3, |p, x| { p.booth(q(x, z, 1)); }) } else { p.row(fl, 1.35, 5, |p, x| { p.dining(q(x, z, 0), false); }) }
                });
                self.brick(&q(left - 0.08, (front + back) * 0.5 + 1.4, 1), (-1.4, 1.4), (1.9, 2.0), (0.0, 0.05), GLOW);
                self.cabinet(q(left + 0.45, zf - 0.6, 1));
            }
            Facility::Salon => {
                self.counter(q(-LANE - 1.2, front - 1.3, 0), 1.8, -1.35, 1);
                self.sofa(q(right - 0.45, front - 0.7, 3), 1.9);
                self.shelf(q(left + 0.26, front - 0.9, 1), 1.4, 1.8, GOODS, false);
                self.rows(fl, front - 3.0, back + 0.9, 1.75, |p, _, z| {
                    p.barber(q(right - 0.26, z, 3));
                    p.barber(q(left + 0.26, z, 1));
                });
                self.pot(right - 0.3, zf - 0.3, y);
            }
            Facility::Arcade => {
                self.counter(q(-LANE - 1.2, front - 1.0, 0), 1.8, -1.35, 1);
                self.rows(fl, front - 0.8, back + 1.0, 2.0, |p, i, z| {
                    if (i + v) % 3 == 2 {
                        p.row(fl, 1.3, 7, |p, x| p.claw(q(x, z, 0)));
                    } else {
                        p.row(fl, 0.92, 10, |p, x| { p.cabinet(q(x, z, if (i + v) % 2 == 0 { 0 } else { 2 })); });
                    }
                });
                self.rows(fl, front, back + 0.6, 0.95, |p, _, z| { p.cabinet(q(right - 0.40, z, 3)); });
            }
            Facility::Gym => {
                self.counter(q(-LANE - 1.2, front - 1.0, 0), 1.8, -1.35, 1);
                self.rows(fl, front - 1.2, back + 1.0, 2.7, |p, i, z| {
                    if (i + v) % 2 == 0 { p.row(fl, 1.15, 8, |p, x| p.treadmill(q(x, z, 2))) } else { p.row(fl, 2.0, 5, |p, x| p.weights(q(x, z, 0))) }
                });
                self.brick(&q(right, (front + back) * 0.5, 3), ((back - front) * 0.35, (front - back) * 0.35), (0.3, 2.1), (0.0, 0.03), MIRROR);
                self.shelf(q(right - 0.26, back + 0.9, 3), 1.4, 1.5, LINEN, true);
            }
            Facility::Clinic => {
                let w = (room_l - 0.3).min(2.6);
                self.counter(q(-LANE - 0.1 - w * 0.5, front - 1.7, 0), w, w * 0.5 + 0.35, 1);
                self.sofa(q(right - 0.45, front - 0.8, 3), 2.4);
                self.sofa(q(left + 0.45, front - 0.6, 1), 1.9);
                self.rows(fl, front - 4.4, back + 1.15, 3.0, |p, i, z| {
                    if (i + v) % 3 == 1 { p.row(fl, 1.62, 3, |p, x| { p.desk(q(x, z, 0)); }) } else { p.row(fl, 2.1, 4, |p, x| { p.couch(q(x, z, 0)); }) }
                });
                self.shelf(q(right - 0.26, back + 0.9, 3), 1.4, 2.0, GOODS, true);
                self.pot(right - 0.3, zf - 0.3, y);
            }
            Facility::School => {
                // The class looks at the wall at the back, or at the one on the right
                let w = (right - LANE - 0.4).min(4.2);
                self.board(q(LANE + 0.2 + w * 0.5, back - 0.08, 0), w);
                if room_l > 3.0 {
                    self.board(q(-LANE - 0.2 - 1.6, back - 0.08, 0), 3.0);
                }
                self.rows(fl, front - 0.8, back + 1.8, 1.65, |p, _, z| p.row(fl, if v % 2 == 0 { 0.95 } else { 1.25 }, 8, |p, x| { p.pupil(q(x, z, 0)); }));
                self.shelf(q(left + 0.26, front - 1.0, 1), 1.8, 1.2, BOOKS, false);
                self.pot(right - 0.3, zf - 0.3, y);
            }
            Facility::Hotel if fl == 0 && self.out.stairs.is_none() => {
                // Rooms side by side, a partition between them
                self.rows(fl, front - 1.2, back + 1.2, 4.2, |p, i, z| {
                    for (s, wall, face) in [(-1.0, left, 1u8), (1.0, right, 3u8)] {
                        let x = wall - s * 1.1;
                        let wide = if (i + v) % 2 == 0 { 1.45 } else { 0.95 };
                        p.bed(q(x, z, face), wide);
                        for side in [-1.0, 1.0] {
                            p.nightstand(q(wall - s * 0.26, z + side * (wide * 0.5 + 0.27), face));
                        }
                        p.television(q(s * (LANE + 0.35), z - 1.3, if s < 0.0 { 3 } else { 1 }));
                        p.desk(q(wall - s * 0.42, z + 1.6, face));
                        p.wardrobe(q(wall - s * 1.9, z - 1.78, 0));
                        let (x0, x1) = (wall.min(s * (LANE + 0.35)), wall.max(s * (LANE + 0.35)));
                        let f = q((x0 + x1) * 0.5, z - 2.15, 0);
                        let hw = (x1 - x0) * 0.5;
                        if p.claim(&f, (-hw, hw), (-0.05, 0.05), 2.6) {
                            p.brick(&f, (-hw, hw), (0.0, r.top - y), (-0.05, 0.05), PLASTER);
                        }
                    }
                });
            }
            Facility::Hotel | Facility::Lobby => {
                let hotel = what == Facility::Hotel;
                let w = (room_l - 0.3).min(if hotel { 4.4 } else { 2.4 });
                self.counter(q(-LANE - 0.1 - w * 0.5, back + 1.7, 0), w, w * 0.5 + 0.4, if hotel { 2 } else { 1 });
                self.sofa(q(left + 0.45, front - 0.6, 1), 2.4);
                self.sofa(q(right - 0.45, front - 0.6, 3), 1.9);
                if hotel || v % 2 == 1 {
                    self.low_table(q(left + 1.75, front - 0.6, 1));
                    self.rows(fl, front - 3.0, back + 3.4, 2.6, |p, _, z| p.row(fl, 2.2, 2, |p, x| { if x < 0.0 { p.sofa(q(x, z, 0), 1.9); } else { p.dining(q(x, z, 0), true); } }));
                }
                if !hotel {
                    self.shelf(q(right - 0.26, back + 1.6, 3), 2.4, 1.6, WHITE, false);
                }
                self.pot(left + 0.3, zf - 0.3, y);
                self.pot(left + 0.3, 0.9, y);
                self.pot(-LANE - 0.4, back + 0.3, y);
            }
            Facility::Gallery => {
                self.counter(q(-LANE - 1.2, front - 0.8, 0), 1.8, -1.35, 1);
                self.rows(fl, front - 1.4, back + 0.8, 2.9, |p, i, z| {
                    if (i + v) % 3 == 2 {
                        p.row(fl, 3.2, 3, |p, x| {
                            let f = q(x, z, 0);
                            if p.claim(&f, (-1.3, 1.3), (-0.09, 0.09), 2.4) {
                                p.brick(&f, (-1.3, 1.3), (0.0, 2.4), (-0.08, 0.08), WHITE);
                                p.picture(&f, (-0.9, 0.9), (1.0, 2.0), (0.07, 0.11));
                                p.picture(&Frame { q: 2, ..f }, (-0.9, 0.9), (1.0, 2.0), (0.07, 0.11));
                                p.patrons(&f, 1.3, 1.0, Act::Browse, false);
                            }
                        });
                    } else {
                        p.row(fl, 2.4, 4, |p, x| p.exhibit(q(x, z, 0), i + (x.abs() * 1.7) as usize + v));
                    }
                });
            }
            Facility::Market => {
                let w = (room_l - 0.3).min(4.6);
                self.counter(q(-LANE - 0.1 - w * 0.5, front - 1.7, 0), w, w * 0.5 + 0.4, 2);
                self.rows(fl, front - 0.4, back + 0.6, 2.45, |p, i, z| match (i + v) % 3 {
                    0 => p.row(fl, 2.1, 4, |p, x| p.stand(q(x, z, 0))),
                    1 => p.row(fl, 3.0, 2, |p, x| p.gondola(x, z, y, 2.8, if x > 0.0 { CLOTHES } else { GOODS })),
                    _ => p.row(fl, 1.7, 4, |p, x| if v % 2 == 0 { p.heap(q(x, z, 0)) } else { p.stand(q(x, z, 0)) }),
                });
            }
            Facility::Home => {
                let w = (room_l - 0.05).min(3.4);
                match v % 3 {
                    0 => {
                        self.kitchen(q(left + w * 0.5, back + 0.34, 0), w, false);
                        self.sofa(q(left + 0.45, front - 0.75, 1), 1.9);
                        self.dining(q(-LANE - 0.95, back + 2.55, 0), true);
                        if room_l > 2.9 {
                            self.low_table(q(left + 1.75, front - 0.75, 1));
                        }
                        self.television(q(right - 0.26, front - 0.2, 3));
                    }
                    1 => {
                        // Kitchen along the side, sofa with its back to the window
                        let w = (front - back - 2.4).clamp(2.2, 3.4);
                        self.kitchen(q(left + 0.34, back + w * 0.5 + 0.2, 1), w, false);
                        self.sofa(q(LANE + 1.3, front, 2), 1.9);
                        self.television(q(LANE + 1.3, front - 3.2, 0));
                        if !crate::room_shapes::is_plain() {
                            self.low_table(q(LANE + 1.3, front - 1.55, 0));
                            self.lamp(q(LANE + 2.55, front - 0.25, 0));
                            self.shelf(q(right - 0.26, front - 2.0, 3), 1.6, 1.9, BOOKS, false);
                            self.sofa(q(right - 0.5, front - 4.4, 3), 1.1);
                            self.pot(right - 0.35, front - 5.6, y);
                        }
                        self.dining(q(left + 2.0, front - 1.0, 0), true);
                        self.dining(q(-LANE - 0.95, front - 1.0, 0), true);
                    }
                    _ => {
                        // Study and hobby room with a small kitchen
                        self.kitchen(q(right - 0.34, back + 1.4, 3), 2.3, false);
                        self.kitchen(q(left + 1.2, back + 0.34, 0), 2.3, false);
                        self.desk(q(left + 0.42, front - 0.6, 1));
                        self.shelf(q(left + 0.26, front - 2.3, 1), 1.6, 2.1, BOOKS, false);
                        self.booth(q(-LANE - 1.2, back + 3.4, 1));
                        self.sofa(q(right - 0.45, front - 0.8, 3), 1.9);
                        self.low_table(q(right - 1.7, front - 0.8, 3));
                    }
                }
                if home_bed {
                    self.bed(q(right - 0.75, back + 1.1, 0), 1.45);
                    self.nightstand(q(right - 1.75, back + 0.26, 0));
                    self.shelf(q(right - 0.26, back + 3.4, 3), 1.2, 1.9, BOOKS, false);
                    if right > 7.0 {
                        // A flat takes the whole floor
                        self.bed(q(right - 2.9, back + 1.1, 0), 0.95);
                        self.desk(q(right - 4.6, back + 0.6, 0));
                        self.dining(q(right - 2.2, front - 1.2, 0), true);
                    }
                }
                self.pot(left + 0.3, zf - 0.3, y);
            }
            Facility::Factory => {
                self.rows(fl, front - 0.7, back + 0.75, 3.1, |p, i, z| p.row(fl, 2.7, 4, |p, x| {
                    if (i + v + (x.abs() / 2.7) as usize) % 3 == 2 { p.bench(q(x, z, 0)) } else { p.machine(q(x, z, 0)); }
                }));
                self.rows(fl, front, back + 1.0, 2.2, |p, _, z| p.bench(q(right - 0.45, z, 3)));
            }
            Facility::Warehouse => {
                let h = (r.top - y - 0.5).min(3.4);
                self.rows(fl, front - 0.4, back + 0.55, 3.0, |p, i, z| {
                    if i == 0 {
                        p.row(fl, 2.3, 2, |p, x| p.bench(q(x, z, 0)));
                    } else {
                        for w in [6.2, 4.7, 3.2, 1.7] {
                            p.row(fl, w, 2, |p, x| { p.pallets(q(x, z, 0), w - 0.2, h); });
                        }
                    }
                });
            }
        }
    }

    /// Fit out a floor; wherever something is sold, somebody has to be there.
    fn furnish(&mut self, r: &Fit, v: usize) {
        let mark = |s: &Self| (s.out.bricks.len(), s.out.blocks.len(), s.out.spots.len());
        let clean = |s: &mut Self, m: (usize, usize, usize)| {
            s.out.bricks.truncate(m.0);
            s.out.blocks.truncate(m.1);
            s.out.spots.truncate(m.2);
        };
        let staffed = |s: &Self| s.what().hours().is_none() || s.out.spots.iter().any(|s| s.staff);
        let empty = mark(self);
        self.fit_out(r, v);
        if staffed(self) {
            return;
        }
        // The counter first, then what still fits round it
        clean(self, empty);
        'place: for w in [1.8, 1.3, 1.0] {
            let mut z = r.front - 1.0;
            while z > r.back + 0.5 {
                for s in [1.0, -1.0] {
                    for (q, u) in [(0u8, -s), (2, s)] {
                        let f = Frame { x: s * (LANE + 0.45 + w * 0.5), z, y: r.y, q };
                        self.counter(f, w, u * (w * 0.5 + 0.35), 1);
                        if staffed(self) {
                            break 'place;
                        }
                        clean(self, empty);
                    }
                }
                z -= 0.25;
            }
        }
        self.fit_out(r, v);
    }

    /// Doors to the storeys above and the back rooms, open on a dark lobby.
    fn lift_doors(&mut self, z: f64, y: f64, metal: bool) {
        let f = Frame { x: 0.0, z, y, q: 0 };
        self.brick(&f, (-0.60, 0.60), (0.0, 2.15), (0.0, 0.015), BLACK);
        let m = if metal { STEEL } else { OAK };
        if metal {
            for (a, b) in [(-0.60, -0.004), (0.004, 0.60)] {
                self.brick(&f, (a, b), (0.01, 2.14), (0.0, 0.03), STEEL);
            }
        } else {
            self.brick(&f, (-0.595, 0.595), (0.01, 2.14), (0.0, 0.03), OAK);
            for y in [(0.18, 0.92), (1.08, 1.98)] {
                self.brick(&f, (-0.42, 0.42), y, (0.0, 0.042), OAK);
            }
            self.brick(&f, (0.47, 0.51), (0.94, 1.06), (0.03, 0.075), STEEL);
        }
        for u in [-0.72, 0.60] {
            self.brick(&f, (u, u + 0.12), (0.0, 2.27), (0.0, 0.08), m);
        }
        self.brick(&f, (-0.72, 0.72), (2.15, 2.27), (0.0, 0.08), m);
        if metal {
            self.brick(&f, (-0.2, 0.2), (2.32, 2.46), (0.0, 0.06), SCREEN);
            self.brick(&f, (0.80, 0.90), (1.05, 1.25), (0.0, 0.04), SCREEN);
        }
    }

    fn what(&self) -> Facility {
        self.out.facility
    }

    fn pot(&mut self, x: f64, z: f64, y: f64) {
        let f = Frame { x, z, y, q: 0 };
        if self.claim(&f, (-0.25, 0.25), (-0.25, 0.25), 1.4) {
            self.brick(&f, (-0.20, 0.20), (0.0, 0.42), (-0.20, 0.20), WHITE);
            self.brick(&f, (-0.17, 0.17), (0.415, 0.425), (-0.17, 0.17), BLACK);
            self.brick(&f, (-0.25, 0.25), (0.40, 1.52), (-0.25, 0.25), LEAF);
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

type PlanKey = (u64, u64, u8, u8, u32, usize);

/// The plan of storey `k` (0: the ground floor and its gallery) of a building, kept while somebody is in it.
pub fn cached(spec: &EnterableSpec, height: f64, zone: u8, arch: u8, seed: f32, k: usize) -> Rc<Interior> {
    thread_local!(static KEPT: RefCell<VecDeque<(PlanKey, Rc<Interior>)>> = const { RefCell::new(VecDeque::new()) });
    let key = (spec.half_w.to_bits(), height.to_bits(), zone, arch, seed.to_bits(), k);
    KEPT.with_borrow_mut(|l| {
        if let Some(q) = l.iter().find(|q| q.0 == key) {
            return q.1.clone();
        }
        let plan = match Tower::of(spec, height, zone, arch) {
            Some(t) if k > 0 => Interior::storey(&t, k, zone, arch, seed),
            _ => Interior::plan(spec, height, zone, arch, seed),
        };
        let plan = Rc::new(plan);
        l.push_back((key, plan.clone()));
        if l.len() > 6 {
            l.pop_front();
        }
        plan
    })
}

/// Does the way from `p` to `q`, along one axis, come within `pad` of the block?
fn crosses(b: &Block, p: [f64; 3], q: [f64; 3], pad: f64) -> bool {
    p[1].max(q[1]) + 0.3 > b.y0 && p[1].min(q[1]) + 0.1 < b.y1
        && p[0].min(q[0]) < b.x1 + pad && p[0].max(q[0]) > b.x0 - pad
        && p[2].min(q[2]) < b.z1 + pad && p[2].max(q[2]) > b.z0 - pad
}

impl Interior {
    pub fn plan(spec: &EnterableSpec, height: f64, zone: u8, arch: u8, seed: f32) -> Interior {
        Self::fitted(facility(zone, arch, seed), Tower::of(spec, height, zone, arch), spec, seed)
    }

    /// The ground floor and its gallery, for a trade chosen elsewhere.
    pub fn fitted(what: Facility, tower: Option<Tower>, spec: &EnterableSpec, seed: f32) -> Interior {
        let y0 = spec.floor_y;
        let y1 = spec.mezz_y + 0.28;
        let (x0, x1) = (-spec.half_w + spec.wall_t + 0.04, spec.half_w - spec.wall_t - 0.04);
        let (zb, zf) = (back_wall(spec, false).min(-spec.half_d + spec.wall_t + 0.04), spec.half_d - spec.wall_t - 0.04);
        let top = if spec.has_mezzanine { spec.mezz_y } else { spec.interior_top };
        // Large buildings keep their back rooms to themselves
        let home = what == Facility::Home;
        let (wx, wz) = if home { (x0.max(-5.0), back_wall(spec, true)) } else { (x0.max(-12.5), back_wall(spec, false)) };
        let far = x1;
        let x1 = if home && !spec.has_mezzanine { x1.min(5.0) } else { x1 };
        let mut p = Planner {
            out: Interior {
                facility: what, bricks: Vec::with_capacity(400), blocks: Vec::new(), spots: Vec::new(), floors: [y0, y1], door_z: spec.half_d + 0.9, half_w: spec.half_w, back: [0.0, y0, wz - 0.3],
                floor_mat: match what { Facility::Factory | Facility::Warehouse => RUG, Facility::Home => OAK, Facility::Bank | Facility::Lobby | Facility::Market | Facility::Grocery => MARBLE, _ => FLOOR },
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
        if let Some(t) = &tower {
            // The stairs that go on from the gallery
            p.keep.push(block(t.x0 - 0.12, t.back - 0.1, t.x1 + 0.12, t.front, y1, y1 + 3.0));
            p.keep.push(block(t.x0 - 0.12, t.front - 0.01, 0.0, t.front + 1.0, y1, y1 + 2.0));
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
        p.lift_doors(wz, y0, !matches!(what, Facility::Home | Facility::Restaurant | Facility::Grocery | Facility::Boutique | Facility::Cafe));
        p.out.spots.push(Spot { p: [0.0, y0, wz + 0.42], face: (0.0, -1.0), gap: wz + 0.42, act: Act::Lift, staff: false });
        let style = (roll(seed, 0, 5.3) * 60.0) as usize;
        let panes = |outer: bool| if outer { crate::hero_building::window_spans(-spec.half_d + spec.wall_t, spec.half_d - spec.wall_t, spec.bays().1) } else { Vec::new() };
        let ground = Fit { left: wx + 0.1, right: x1, back: wz + 0.1, front: zf, y: y0, top, fl: 0, open_left: true, panes: [panes(wx == x0), panes(x1 == far)] };
        p.furnish(&ground, style);
        p.decorate(&ground, style / 3);
        if spec.has_mezzanine {
            if tower.is_some() {
                p.lift_doors(wz, y1, true);
            }
            let (back, xl) = (wz + 0.1, x0);
            let u = |x: f64, z: f64, q: u8| Frame { x, z, y: y1, q };
            match what {
                Facility::Home => {
                    p.bed(u(xl + 0.8, back + 1.1, 0), 1.45);
                    p.bed(u(xl + 2.35, back + 1.1, 0), 0.95);
                    p.bed(u(x1 - 0.8, back + 1.1, 0), 1.45);
                    p.desk(u(-LANE - 0.85, -0.6 - 1.1, 0));
                    p.shelf(u(xl + 0.26, -1.0, 1), 1.3, 1.9, BOOKS, false);
                }
                Facility::Market => p.rows(1, -1.5, back + 0.6, 2.5, |p, i, z| {
                    if i % 2 == 0 {
                        p.row(1, 3.0, 2, |p, x| p.gondola(x, z, y1, 2.8, CLOTHES));
                    } else {
                        p.row(1, 1.35, 5, |p, x| { p.dining(u(x, z, 0), false); });
                    }
                }),
                Facility::Lobby | Facility::Hotel => {
                    p.sofa(u(xl + 0.45, -1.9, 1), 2.4);
                    p.shelf(u(-LANE - 0.9, back + 0.26, 0), 1.6, 2.0, BOOKS, false);
                    p.dining(u(-LANE - 1.0, -1.7, 0), true);
                    p.dining(u(LANE + 1.2, -1.7, 0), true);
                }
                Facility::Office | Facility::Bank | Facility::Factory | Facility::Warehouse => {
                    p.rows(1, -1.75, back + 0.4, 2.15, |p, _, z| p.row(1, 1.62, 4, |p, x| { p.desk(u(x, z, 0)); }));
                    p.shelf(u(xl + 0.26, back + 0.9, 1), 1.4, 2.0, BOOKS, true);
                }
                // More of the same
                _ => p.fit_out(&Fit { left: xl, right: x1, back, front: -0.14, y: y1, top: spec.interior_top, fl: 1, open_left: true, panes: Default::default() }, style + 1),
            }
        }
        p.out
    }

    /// Storey `k` (from 1) of a building with a staircase. The lane leads from the lift to the front windows.
    pub fn storey(t: &Tower, k: usize, zone: u8, arch: u8, seed: f32) -> Interior {
        let what = tenant(zone, arch, seed, k);
        let s = &t.storeys[k - 1];
        let (wx, x1, zf) = ((-s.hw).max(-12.5), s.hw.min(12.5), s.hd - 0.04);
        let wz = t.back;
        let block = |x0: f64, z0: f64, x1: f64, z1: f64, y0: f64, y1: f64| Block { x0, z0, x1, z1, y0, y1 };
        let mut p = Planner {
            out: Interior {
                facility: what, bricks: Vec::with_capacity(400), blocks: Vec::new(), spots: Vec::new(), floors: [s.y; 2], door_z: s.hd + 0.9, half_w: s.hw,
                back: [0.0, s.y, wz - 0.3], floor_mat: if what == Facility::Home { OAK } else { FLOOR }, stairs: None,
            },
            area: [Some(block(wx + 0.1, wz + 0.1, x1 - 0.1, zf, s.y, s.top)), None],
            keep: vec![
                block(t.x0 - 0.12, t.back - 0.1, t.x1 + 0.12, t.front, s.y, s.top),
                block(t.x0 - 0.12, t.front - 0.01, 0.0, t.front + 1.0, s.y, s.y + 2.0),
            ],
        };
        for (a, b) in [((-s.hw, -s.hd), (s.hw, wz)), ((-s.hw, wz), (wx, zf)), ((x1, wz), (s.hw, zf))] {
            if b.0 - a.0 > 0.3 && b.1 - a.1 > 0.1 {
                p.out.blocks.push(block(a.0, a.1, b.0, b.1, s.y, s.top));
                let (sx, sz) = if b.1 == wz { ((a.0, b.0), (wz - 0.12, wz)) } else if a.0 == x1 { ((x1, x1 + 0.12), (a.1, b.1)) } else { ((wx - 0.12, wx), (a.1, b.1)) };
                p.out.bricks.push(Brick { a: [sx.0, s.y, sz.0], b: [sx.1, s.top, sz.1], mat: PLASTER });
            }
        }
        p.lift_doors(wz, s.y, true);
        p.out.spots.push(Spot { p: [0.0, s.y, wz + 0.42], face: (0.0, -1.0), gap: wz + 0.42, act: Act::Lift, staff: false });
        let style = (roll(seed, k, 5.3) * 60.0) as usize;
        let fit = Fit { left: wx + 0.1, right: x1 - 0.1, back: wz + 0.1, front: zf, y: s.y, top: s.top, fl: 0, open_left: false, panes: if crate::room_shapes::is_plain() { Default::default() } else { [s.panes(1, wx == -s.hw), s.panes(1, x1 == s.hw)] } };
        p.furnish(&fit, style);
        // Pictures only where there is no window behind them
        let bare = fit.panes[1].is_empty() && x1 == s.hw;
        p.decorate(&Fit { right: if bare { 90.0 } else { x1 }, ..fit }, style / 3);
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
                let r = Interior::plan(&spec, height, zone, arch, (i as f32 * 0.317).fract());
                let what = format!("{:?} {width:.1} x {height:.1}", r.facility);
                assert!(r.bricks.len() > 14 && r.bricks.len() < 1300, "{what}: {} bricks", r.bricks.len());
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
                            let own = matches!(r.spots[s].act, Act::Sleep | Act::Rest | Act::Eat | Act::Run) && (w[0] == r.spots[s].p || w[1] == r.spots[s].p);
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
        assert!(seen.len() >= 18, "{}", seen.len());
    }

    /// Every storey of a tall building is furnished; the stairs lead from floor to floor without a gap.
    #[test]
    fn storeys_are_furnished_and_reached() {
        let (mut n, mut kinds, mut steepest) = (0, Vec::new(), 0.0f64);
        for (arch, zone) in [(0u8, 0u8), (1, 0), (2, 1), (3, 1), (4, 1), (7, 2)] {
            for i in 0..24 {
                let (width, height, seed) = (15.0 + (i % 6) as f64 * 4.0, 20.0 + (i / 6) as f64 * 17.0, (i as f32 * 0.317).fract());
                let spec = EnterableSpec::from_dims(width, height, zone, arch);
                let Some(t) = Tower::of(&spec, height, zone, arch) else { continue };
                n += 1;
                for k in 1..=t.storeys.len() {
                    let s = t.storeys[k - 1];
                    let r = Interior::storey(&t, k, zone, arch, seed);
                    let what = format!("{:?} arch {arch} {width:.0} x {height:.0} storey {k}", r.facility);
                    if !kinds.contains(&r.facility) {
                        kinds.push(r.facility);
                    }
                    assert!(s.top - s.y > 2.3 && s.head > s.sill + 0.8, "{what}: {s:?}");
                    assert!(r.spots.len() >= 4, "{what}: {} places", r.spots.len());
                    assert!(r.facility.hours().is_none() || r.facility == Facility::Hotel || r.spots.iter().any(|s| s.staff), "{what}: no staff");
                    for b in &r.bricks {
                        assert!(b.a[0] >= -s.hw - 0.13 && b.b[0] <= s.hw + 0.13 && b.a[2] >= -s.hd - 0.13 && b.b[2] <= s.hd + 0.01, "{what}: through the wall {b:?}");
                    }
                    for i in 0..r.spots.len() {
                        for w in r.way(r.back, &[], Some(i), 0.3).windows(2).skip(1) {
                            let own = matches!(r.spots[i].act, Act::Sleep | Act::Rest | Act::Eat | Act::Run) && w[1] == r.spots[i].p;
                            let hit = r.blocks.iter().find(|b| crosses(b, w[0], w[1], 0.05));
                            assert!(own || hit.is_none(), "{what}: {:?} through {hit:?}", r.spots[i]);
                        }
                    }
                }
                // Walk up from the gallery to the top, round and round
                let m = (t.x0 + t.x1) * 0.5;
                let (r, l) = ((m + t.x1) * 0.5, (m + t.x0) * 0.5);
                let mut y = t.base;
                for k in 0..t.storeys.len() {
                    for (a, b) in [((r, t.front + 0.3), (r, t.back + 0.5)), ((r, t.back + 0.5), (l, t.back + 0.5)), ((l, t.back + 0.5), (l, t.front + 0.3)), ((l, t.front + 0.3), (r, t.front + 0.3))] {
                        for j in 0..=60 {
                            let f = j as f64 / 60.0;
                            let (foot, head) = t.footing(a.0 + (b.0 - a.0) * f, y, a.1 + (b.1 - a.1) * f);
                            steepest = steepest.max((foot - y).abs());
                            assert!(head > foot + 1.85, "arch {arch}: only {:.2} m above the stairs", head - foot);
                            y = foot;
                        }
                    }
                    assert!((y - t.floor(k + 1)).abs() < 1e-6, "arch {arch} storey {k}: at {y:.2}, not {:.2}", t.floor(k + 1));
                }
            }
        }
        println!("STOREYS {n} towers, {kinds:?}, highest step {steepest:.2} m");
        assert!(n > 80 && kinds.len() >= 14 && steepest < 0.25);
    }
}
