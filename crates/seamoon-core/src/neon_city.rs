//! Cyberpunk megacity layer: footprint packing + facade-mounted megastructures.
//!
//! `scatter.rs` places the towers; this module (1) provides the oriented-box overlap test that lets
//! towers stand wall-to-wall (bounding circles waste ~half of every block) and (2) hangs the vertical
//! detail on them: storey-high blade signs, animated billboards, rooftop sign frames, pipework,
//! and multi-level skybridges between neighbouring towers.

use crate::hero_building::archetype_envelope;
use crate::landmarks::LmBuilder;
use crate::math::DVec3;
use crate::noise::hash3a;
use crate::road_net::tangent_to_dir;
use crate::hero_building::{canopy_height, EnterableSpec};
use crate::interior::{facility, tenant_over, Facility};
use crate::signs::{Form, Place, Sign};
use crate::terrain::R_EARTH;
use crate::voxel_city::FIRST_TOWER;
use crate::furniture::{placed, Item, Placed};
use crate::works::tube;

/// One placed tower in cell-tangent coordinates (`x` = east, `z` = north, metres).
#[derive(Clone, Copy, Debug)]
pub struct NeonLot {
    pub x: f64,
    pub z: f64,
    pub width: f64,
    pub height: f64,
    pub rot: f64,
    pub base_h: f64,
    pub arch: u8,
    /// Carries the roof of its culture, so there is no room for a sign up there.
    pub roofed: bool,
    /// Together with `arch` they decide on the trade.
    pub zone: u8,
    pub seed: f32,
    /// How far the pavement in front lies below its floor.
    pub drop: f64,
}

impl NeonLot {
    /// Local `+x` / `+z` axes in `(east, north)`; matches the instance frame in `voxel_bldg_vs`.
    #[inline]
    pub fn axes(&self) -> ([f64; 2], [f64; 2]) {
        let (s, c) = self.rot.sin_cos();
        ([c, -s], [-s, -c])
    }

    pub fn corners(&self, grow: f64) -> [(f64, f64); 4] {
        let h = self.width * 0.5 + grow;
        let (ax, az) = self.axes();
        [(-h, -h), (h, -h), (h, h), (-h, h)]
            .map(|(u, v)| (self.x + ax[0] * u + az[0] * v, self.z + ax[1] * u + az[1] * v))
    }

    /// Separating-axis test between two square footprints kept `pad` metres apart.
    pub fn overlaps(&self, o: &NeonLot, pad: f64) -> bool {
        let (dx, dz) = (o.x - self.x, o.z - self.z);
        let (ha, hb) = (self.width * 0.5, o.width * 0.5);
        let reach = (ha + hb) * std::f64::consts::SQRT_2 + pad;
        if dx * dx + dz * dz > reach * reach {
            return false;
        }
        let (a0, a1) = self.axes();
        let (b0, b1) = o.axes();
        [a0, a1, b0, b1].iter().all(|ax| {
            let ext = |h: f64, p: [f64; 2], q: [f64; 2]| {
                h * ((p[0] * ax[0] + p[1] * ax[1]).abs() + (q[0] * ax[0] + q[1] * ax[1]).abs())
            };
            (dx * ax[0] + dz * ax[1]).abs() < ext(ha, a0, a1) + ext(hb, b0, b1) + pad
        })
    }

    /// Share of the way from its middle to `(dx, dz)` away that lies inside, `y` above its floor; nothing where its walls
    /// are not known to be flat.
    fn way_out(&self, y: f64, dx: f64, dz: f64) -> Option<f64> {
        let (hx, hz) = match facade_band(self.arch) {
            Some((hx, hz, low, _)) if y > low * self.height => (hx, hz),
            Some(_) => (0.5, 0.5),
            None if self.arch < 12 => (0.5, 0.5),
            None => return None,
        };
        let (ax, az) = self.axes();
        let (u, v) = ((dx * ax[0] + dz * ax[1]).abs(), (dx * az[0] + dz * az[1]).abs());
        Some((hx * self.width / u.max(1e-6)).min(hz * self.width / v.max(1e-6)))
    }

    /// Does the square footprint come within `r` metres of a point?
    pub fn hits_circle(&self, x: f64, z: f64, r: f64) -> bool {
        let (ax, az) = self.axes();
        let (dx, dz) = (x - self.x, z - self.z);
        let h = self.width * 0.5;
        let u = ((dx * ax[0] + dz * ax[1]).abs() - h).max(0.0);
        let v = ((dx * az[0] + dz * az[1]).abs() - h).max(0.0);
        u * u + v * v < r * r
    }
}

/// Raised pavement along one street chord: end points `[x, z, street height]`, offset of the deck
/// centreline from the street axis, and whether a footbridge crosses at mid-block.
#[derive(Clone, Copy, Debug)]
pub struct WalkDeck {
    pub a: [f64; 3],
    pub b: [f64; 3],
    pub off: f64,
    pub crossing: bool,
}

const WALK_H: f64 = 6.6;

impl NeonLot {
    /// Is a post at `(x, z)` in the building, or in the way of those who go in and out? A lot without height is a car
    /// park, and open along its whole front.
    pub fn hinders(&self, x: f64, z: f64, room: f64) -> bool {
        let (dx, dz) = (x - self.x, z - self.z);
        if dx.hypot(dz) > self.width * 0.75 + 14.0 {
            return false;
        }
        let (r, f) = self.axes();
        let (lx, lz) = ((dx * r[0] + dz * r[1]).abs(), dx * f[0] + dz * f[1]);
        let half = self.width * 0.5 + room;
        let door = if self.height == 0.0 { half } else { 4.3 + room };
        lx < half && lz.abs() < half || lx < door && lz > 0.0 && lz < half + 9.0
    }
}

impl WalkDeck {
    /// Columns at the outer edge of the pavement, where nobody walks. `free` says whether one may stand somewhere.
    pub fn columns(&self, free: impl Fn(f64, f64) -> bool, out: &mut Vec<[f64; 3]>) {
        let (dx, dz) = (self.b[0] - self.a[0], self.b[1] - self.a[1]);
        let len = dx.hypot(dz);
        let (dx, dz) = (dx / len, dz / len);
        let n = (len / 15.0).ceil() as i32;
        for side in [-1.0, 1.0] {
            for k in 0..=n {
                let s = 2.9 + (len - 5.8) * k as f64 / n as f64;
                let spot = [0.0, 1.8, -1.8, 3.6, -3.6, 5.4, -5.4].iter().flat_map(|a| [0.62, 0.95, 1.3].map(|o| (s + a, self.off + o))).find_map(|(s, o)| {
                    let (x, z) = (self.a[0] + dx * s - dz * o * side, self.a[1] + dz * s + dx * o * side);
                    ((2.7..=len - 2.7).contains(&s) && free(x, z)).then_some([x, z, self.a[2] + (self.b[2] - self.a[2]) * s / len + WALK_H - 0.4])
                });
                out.extend(spot);
            }
        }
    }
}

/// Uniform bucket grid over placed towers, so packing ~1000 of them per cell stays linear.
#[derive(Default)]
pub struct LotGrid {
    pub lots: Vec<NeonLot>,
    /// Buildings of the smaller towns: they get their signs, but no megastructures.
    pub plain: Vec<NeonLot>,
    pub walks: Vec<WalkDeck>,
    /// What they stand on: `(x, z, top)`.
    pub posts: Vec<[f64; 3]>,
    /// Culture of the city, which has its favourite colours.
    pub culture: u8,
    buckets: crate::quick::HashMap<(i32, i32), Vec<u32>>,
}

impl LotGrid {
    /// At least the widest tower's diagonal, so overlap queries only need the 3x3 neighbourhood.
    const CELL: f64 = 56.0;

    fn key(x: f64, z: f64) -> (i32, i32) {
        ((x / Self::CELL).floor() as i32, (z / Self::CELL).floor() as i32)
    }

    pub fn push(&mut self, lot: NeonLot) {
        self.buckets.entry(Self::key(lot.x, lot.z)).or_default().push(self.lots.len() as u32);
        self.lots.push(lot);
    }

    /// Towers whose centres lie within `reach` metres (conservatively: whole buckets).
    pub fn near(&self, x: f64, z: f64, reach: f64) -> impl Iterator<Item = (usize, &NeonLot)> + '_ {
        let (cx, cz) = Self::key(x, z);
        let r = (reach / Self::CELL).ceil() as i32;
        (-r..=r)
            .flat_map(move |dz| (-r..=r).map(move |dx| (cx + dx, cz + dz)))
            .filter_map(|k| self.buckets.get(&k))
            .flatten()
            .map(|&i| (i as usize, &self.lots[i as usize]))
    }
}

/// Flat facade band usable for mounting: `(half_x, half_z, y0, y1)` as fractions of width / height.
/// Matches the shaft voxels of each archetype so nothing floats or sinks into a setback.
fn facade_band(arch: u8) -> Option<(f64, f64, f64, f64)> {
    match arch {
        0 => Some((0.417, 0.417, 0.16, 0.47)),
        1 => Some((0.333, 0.333, 0.24, 0.86)),
        2 => Some((0.417, 0.417, 0.30, 0.76)),
        3 => Some((0.400, 0.400, 0.32, 0.60)),
        7 => Some((0.500, 0.333, 0.20, 0.80)),
        12 => Some((0.357, 0.357, 0.22, 0.60)),
        13 => Some((0.417, 0.417, 0.10, 0.84)),
        15 => Some((0.500, 0.500, 0.08, 0.26)),
        // Monuments with a plain shaft
        19 => Some((0.460, 0.460, 0.05, 0.28)),
        21 => Some((0.476, 0.476, 0.05, 0.32)),
        _ => None,
    }
}

const NEON: [[f32; 3]; 6] = [
    [1.00, 0.08, 0.52], // hot magenta
    [0.05, 0.78, 1.00], // electric cyan
    [0.52, 0.16, 1.00], // ultraviolet
    [1.00, 0.46, 0.07], // sodium amber
    [0.12, 1.00, 0.58], // acid jade
    [1.00, 0.12, 0.12], // signal red
];

/// Emission ids understood by `prop_fs`.
/// Two colours dominate in every culture, the others are accents.
const NEON_TASTE: [[usize; 10]; 8] = [
    [0, 5, 0, 1, 5, 3, 0, 1, 4, 5],
    [3, 1, 3, 1, 3, 1, 2, 3, 4, 3],
    [4, 3, 4, 3, 5, 4, 3, 0, 4, 1],
    [1, 2, 1, 2, 1, 2, 1, 0, 2, 5],
    [3, 0, 3, 0, 5, 3, 0, 2, 3, 0],
    [0, 1, 0, 1, 2, 3, 0, 1, 4, 5],
    [3, 5, 3, 5, 3, 4, 5, 3, 0, 4],
    [4, 1, 4, 1, 1, 4, 2, 4, 1, 0],
];
const EMIS_TUBE: f32 = 9.0;
const EMIS_BEACON: f32 = 8.0;
#[derive(Default)]
pub struct NeonMesh {
    pub verts: Vec<f32>,
    pub indices: Vec<u32>,
    pub lights: Vec<[f32; 4]>,
    /// Railings, girders, columns, masts and the like, of which there is one shape for all.
    pub items: Vec<Placed>,
    pub bridges: usize,
}

/// Text on a wall: centre `(x, z)`, lower edge `y`, height `h` of the letters. Vertical words need `h` as their width.
pub(crate) fn letter(m: &mut LmBuilder, s: &Sign, horizontal: bool, x: f64, z: f64, y: f64, h: f64, n: DVec3) {
    let (id, look) = s.code(horizontal);
    let (hw, tall) = if horizontal { (h * s.chars() * 0.5, h) } else { (h * 0.5, h * s.chars()) };
    m.add_panel(x, z, y, y + tall, n, hw, id, look);
}

/// What hangs at the ground floor of a building one can walk into, named after its trade.
fn shop_signs(m: &mut LmBuilder, lot: &NeonLot, culture: u8, neon: bool, lean: bool, rnd: &dyn Fn(i32) -> f64) {
    let spec = EnterableSpec::from_dims(lot.width, lot.height, lot.zone, lot.arch);
    let of = facility(lot.zone, lot.arch, lot.seed);
    if of == Facility::Home {
        return;
    }
    let sign = |p: Place, k: i32| Sign::new(of, p, culture, neon, [rnd(200 + k), rnd(210 + k), rnd(220 + k)]);
    let (hw, hd, canopy) = (spec.half_w, spec.half_d, canopy_height(&spec));
    let (right, fwd) = (m.right, m.fwd);
    let dark = [0.10, 0.10, 0.12];
    let shop = matches!(lot.arch, 2..=4);
    let gf_top = spec.floor_y + spec.gf_h;
    let s = sign(Place::Fascia, 0);
    if shop {
        // On the board above the awning
        let (y0, y1) = (canopy + 0.42, (canopy + 1.21).min(gf_top + 0.31));
        let h = (y1 - y0).min(((hw * 0.72).clamp(3.2, 8.5) - 0.1) * 2.0 / s.chars());
        letter(m, &s, true, 0.0, hd + 0.30, (y0 + y1 - h) * 0.5, h, fwd);
        if spec.half_w > 6.5 {
            let c = sign(Place::Mark, 1);
            for x in [-1.0, 1.0] {
                let x = x * ((hw * 0.72).clamp(3.2, 8.5) - 0.5);
                if x.abs() > h * s.chars() * 0.5 + h * 0.6 {
                    letter(m, &c, true, x, hd + 0.30, (y0 + y1 - h) * 0.5, h, fwd);
                }
            }
        }
    } else {
        let y = canopy + if lot.zone == 3 { 0.62 } else { 0.46 };
        let h = (spec.body_top - 0.15 - y).min(if lot.zone == 3 { 1.3 } else { 0.8 }).min(hw * 1.5 / s.chars());
        if h < 0.45 || rnd(237) < 0.6 {
            // Standing on the edge of the canopy, where the roof is low or simply to be seen from below
            let half = spec.door_half_w + if lot.zone == 3 { 1.1 } else { 0.8 };
            let h = (half * 2.0 / s.chars()).min(if lot.zone == 3 { 1.1 } else { 0.8 });
            let (w, y, z) = (h * s.chars() * 0.5, canopy + 0.44, hd + 1.8);
            m.add_box(-w - 0.05, w + 0.05, y - 0.05, y + h + 0.05, z - 0.08, z, dark, 0.0);
            for x in [-w * 0.7, w * 0.7].into_iter().filter(|_| !lean) {
                m.add_box(x - 0.04, x + 0.04, canopy + 0.3, y, z - 0.07, z - 0.01, dark, 0.0);
            }
            letter(m, &s, true, 0.0, z + 0.03, y, h, fwd);
        } else {
            letter(m, &s, true, 0.0, hd + 0.14, y, h, fwd);
        }
    }
    if s.shines() && (neon || shop) {
        m.push_light(0.0, canopy + 0.6, hd + 1.4, s.glow());
    }
    // Cloth in the doorway
    if matches!(of, Facility::Restaurant | Facility::Bar | Facility::Cafe | Facility::Hotel) && shop && rnd(230) < if culture == 0 { 0.75 } else { 0.3 } {
        let c = sign(Place::Door, 2);
        let h = (spec.door_half_w * 1.5 / c.chars()).min(0.72);
        for (z, n) in [(0.03, fwd), (-0.03, fwd.neg())] {
            letter(m, &c, true, 0.0, hd - 0.2 + z, spec.floor_y + spec.door_h - h, h, n);
        }
    }
    // Sticking out over the pavement: words where the wall is high enough, else a single character
    if matches!(of, Facility::Lobby | Facility::Factory | Facility::Warehouse) || !shop && rnd(231) > 0.5 {
        return;
    }
    let side = if rnd(232) < 0.5 { -1.0 } else { 1.0 };
    let low = canopy + 0.5;
    // The walls of a tower may step back above its ground floor
    let wall = if lot.arch as usize >= FIRST_TOWER { spec.interior_top + 0.9 } else { spec.body_top - 0.3 };
    let high = wall.min(if neon { 8.4 } else { 14.0 });
    let c = sign(Place::Blade, 3);
    let w = (0.62 + 0.4 * rnd(233)).min((high - low) / c.chars());
    let (c, w) = if w < 0.5 || rnd(234) < 0.25 { (sign(Place::Mark, 4), (0.8 + 0.3 * rnd(235)).min(high - low)) } else { (c, w) };
    if w < 0.4 {
        return;
    }
    let tall = w * c.chars();
    let (x, z, y) = (side * (hw - 0.4), hd + 0.12 + w * 0.5, low + (high - low - tall) * rnd(236) * 0.5);
    if c.form != Form::Disc {
        m.add_box(x - 0.09, x + 0.09, y - 0.04, y + tall + 0.04, z - w * 0.5 - 0.04, z + w * 0.5 + 0.04, dark, 0.0);
    }
    for f in [0.2, 0.8].into_iter().filter(|_| !lean) {
        m.add_box(x - 0.03, x + 0.03, y + tall * f - 0.03, y + tall * f + 0.03, hd - 0.05, z, dark, 0.0);
    }
    for s in [-1.0, 1.0] {
        letter(m, &c, false, x + s * 0.11, z, y, w, right.scale(s));
    }
    if c.shines() {
        m.push_light(x, y + 0.6, z + w, c.glow());
    }
}

/// Build all facade megastructures for one L13 cell. `max_verts` bounds memory on phones.
pub fn build_neon_megastructures(
    grid: &LotGrid,
    cell_dir: DVec3,
    cell_center: DVec3,
    east: DVec3,
    north: DVec3,
    seed: i32,
    max_verts: usize,
) -> NeonMesh {
    let mut out = NeonMesh::default();
    let lots = &grid.lots;
    let stride = crate::street_props::PROP_VERTEX_STRIDE;
    let steel = [0.10, 0.11, 0.14];
    let rust = [0.21, 0.14, 0.11];

    let frame = |x: f64, z: f64, h: f64, f: [f64; 2]| {
        let up = tangent_to_dir(cell_dir, east, north, x, z);
        let fwd = east.scale(f[0]).add(north.scale(f[1]));
        let fwd = fwd.sub(up.scale(fwd.dot(up))).normalize();
        (up.scale(R_EARTH + h).sub(cell_center), fwd.cross(up).normalize(), up, fwd)
    };

    // 0. What tells people where they are comes first: every building gets its shop sign or its way in.
    let lean = max_verts < 60_000;
    let fine = !lean && !crate::room_shapes::is_plain();
    let galv = [0.36, 0.38, 0.41];
    let grey = [0.5; 3];
    for (neon, set, salt) in [(true, lots, 31), (false, &grid.plain, 37)] {
        for (i, lot) in set.iter().enumerate() {
            if out.verts.len() / stride + 300 > max_verts {
                break;
            }
            let rnd = |k: i32| hash3a(i as i32, k, salt, seed);
            let (_, az) = lot.axes();
            let (o, right, up, fwd) = frame(lot.x, lot.z, lot.base_h, az);
            let mut m = LmBuilder { verts: &mut out.verts, indices: &mut out.indices, lights: &mut out.lights, origin: o, right, up, fwd };
            shop_signs(&mut m, lot, grid.culture, neon, lean, &rnd);
        }
    }
    // The rest shares what is left: a third for the decks, a third for the bridges, then the towers
    let left = max_verts.saturating_sub(out.verts.len() / stride);
    let (deck_verts, bridge_verts) = (max_verts - left * 2 / 3, max_verts - left / 3);

    // 1. Pedestrian decks: slab, lit edge, parapet and columns, following the street gradient.
    for (i, w) in grid.walks.iter().enumerate() {
        if out.verts.len() / stride + 700 > deck_verts {
            break;
        }
        let (dx, dz) = (w.b[0] - w.a[0], w.b[1] - w.a[1]);
        let len = dx.hypot(dz);
        let mid_h = (w.a[2] + w.b[2]) * 0.5;
        let (o, right, up, fwd) = frame((w.a[0] + w.b[0]) * 0.5, (w.a[1] + w.b[1]) * 0.5, mid_h, [dx / len, dz / len]);
        let mut m = LmBuilder { verts: &mut out.verts, indices: &mut out.indices, lights: &mut out.lights, origin: o, right, up, fwd };
        let (half, grade) = (len * 0.5 - 2.5, (w.b[2] - w.a[2]) / len);
        let col = NEON[i % 2];
        for side in [-1.0, 1.0] {
            let quad = |m: &mut LmBuilder, a: [f64; 2], b: [f64; 2], n: DVec3, c: [f32; 3], e: f32| {
                let p = |q: [f64; 2], z: f64| m.pt(side * (w.off + q[0]), WALK_H + q[1] + grade * z, z);
                let (p0, p1, p2, p3) = (p(a, -half), p(b, -half), p(b, half), p(a, half));
                m.push_quad(p0, p1, p2, p3, n, c, e);
            };
            let out_n = right.scale(side);
            quad(&mut m, [-1.7, 0.0], [1.6, 0.0], up, [0.20, 0.21, 0.24], 0.0);
            quad(&mut m, [-1.7, -0.45], [1.6, -0.45], up.neg(), [0.10, 0.11, 0.13], 0.0);
            let sheet_top = if fine { 0.14 } else { 1.0 };
            quad(&mut m, [-1.7, -0.45], [-1.7, sheet_top], out_n.neg(), steel, 0.0);
            quad(&mut m, [-1.66, 0.0], [-1.66, sheet_top], out_n, steel, 0.0);
            if fine {
                quad(&mut m, [-1.7, 0.14], [-1.66, 0.14], up, steel, 0.0);
                // In bays of about four metres; open where the crossing leads off
                let mut bays = |it: Item, q: f64, y: f64, z0: f64, z1: f64| {
                    let n = ((z1 - z0) / 4.0).ceil().max(1.0);
                    for k in 0..n as i32 {
                        // Their x axis points away from the street
                        let (a, b) = (z0 + (z1 - z0) * k as f64 / n, z0 + (z1 - z0) * (k + 1) as f64 / n);
                        let (a, b) = if side > 0.0 { (a, b) } else { (b, a) };
                        let at = |z: f64| m.pt(side * (w.off + q), WALK_H + y + grade * z, z);
                        out.items.push(placed(it, at(a), 1.0, at(b).sub(at(a)), grey));
                    }
                };
                if w.crossing {
                    bays(Item::DeckRail, -1.68, 0.12, -half, -1.55);
                    bays(Item::DeckRail, -1.68, 0.12, 1.55, half);
                } else {
                    bays(Item::DeckRail, -1.68, 0.12, -half, half);
                }
                bays(Item::DeckRibs, 0.0, 0.0, -half, half);
            }
            quad(&mut m, [-1.74, -0.32], [-1.74, -0.12], out_n.neg(), col, EMIS_TUBE);
            quad(&mut m, [1.6, -0.45], [1.6, 0.0], out_n, steel, 0.0);
        }
        if w.crossing {
            m.add_box(-w.off, w.off, WALK_H - 0.45, WALK_H - 0.02, -1.5, 1.5, [0.18, 0.19, 0.22], 0.0);
            for z in [-1.5, 1.5] {
                if fine {
                    let x = w.off - 1.68;
                    let n = (x * 0.5).ceil();
                    for k in 0..n as i32 {
                        let at = |k: f64| m.pt(-x + 2.0 * x * k / n, WALK_H, z);
                        out.items.push(placed(Item::DeckRail, at(k as f64), 1.0, at(k as f64 + 1.0).sub(at(k as f64)), grey));
                    }
                    m.add_strut([-x, WALK_H - 0.62, z * 0.72], [x, WALK_H - 0.62, z * 0.72], 0.17, steel, 0.0);
                } else {
                    m.add_box(-w.off + 1.6, w.off - 1.6, WALK_H, WALK_H + 1.0, z - 0.05, z + 0.05, steel, 0.0);
                }
                m.add_box(-w.off + 1.6, w.off - 1.6, WALK_H - 0.34, WALK_H - 0.14, z - 0.09, z + 0.09, NEON[1 - i % 2], EMIS_TUBE);
            }
            m.push_light(0.0, WALK_H - 1.2, 0.0, 3.0 + if i % 2 == 0 { 1.0 } else { 4.0 });
        }
    }

    for p in &grid.posts {
        if out.verts.len() / stride + 24 > deck_verts {
            break;
        }
        let (o, right, up, fwd) = frame(p[0], p[1], p[2], [0.0, 1.0]);
        let mut m = LmBuilder { verts: &mut out.verts, indices: &mut out.indices, lights: &mut out.lights, origin: o, right, up, fwd };
        if fine {
            // The top of an old column lies 0.4 m below the deck, its foot on the pavement
            out.items.push(placed(Item::DeckPost, m.pt(0.0, 0.4 - WALK_H, 0.0), 1.0, fwd, grey));
        } else {
            m.add_box(-0.2, 0.2, -8.5, 0.0, -0.2, 0.2, steel, 0.0);
        }
    }

    // 2. Skybridges.
    for i in 0..lots.len() {
        let a = &lots[i];
        if a.height < 34.0 || facade_band(a.arch).is_none() {
            continue;
        }
        let mut links = 0;
        for (j, b) in grid.near(a.x, a.z, 74.0).filter(|&(j, _)| j > i) {
            if links >= 2 || out.verts.len() / stride + 600 > bridge_verts {
                break;
            }
            if b.height < 34.0 || facade_band(b.arch).is_none() {
                continue;
            }
            let (dx, dz) = (b.x - a.x, b.z - a.z);
            let d = dx.hypot(dz);
            let gap = d - (a.width + b.width) * 0.42;
            if !(4.0..34.0).contains(&gap) {
                continue;
            }
            let r = hash3a(i as i32, j as i32, 7, seed);
            if r > 0.42 {
                continue;
            }
            // A bridge may only cross open air: reject if a third tower stands in the corridor.
            let blocked = grid.near(a.x + dx * 0.5, a.z + dz * 0.5, 74.0).any(|(k, c)| {
                if k == i || k == j {
                    return false;
                }
                let t = (((c.x - a.x) * dx + (c.z - a.z) * dz) / (d * d)).clamp(0.0, 1.0);
                (a.x + dx * t - c.x).hypot(a.z + dz * t - c.z) < c.width * 0.72 + 2.5
            });
            if blocked {
                continue;
            }
            // It ends at the walls, and meets those of rooms one can enter squarely
            let reach = |l: &NeonLot| {
                let (ax, az) = l.axes();
                let (u, v) = (((dx * ax[0] + dz * ax[1]) / d).abs(), ((dx * az[0] + dz * az[1]) / d).abs());
                let f = facade_band(l.arch).unwrap();
                let solid = l.arch as usize >= FIRST_TOWER;
                (l.width * (f.0 / u.max(1e-6)).min(f.1 / v.max(1e-6)) - if solid { 1.5 } else { 0.05 }, solid || u.min(v) < 0.2)
            };
            let (ra, rb) = (reach(a), reach(b));
            if !(ra.1 && rb.1) {
                continue;
            }
            let low_top = |l: &NeonLot| l.base_h + l.height * facade_band(l.arch).map_or(0.0, |f| f.3);
            let lo = a.base_h.max(b.base_h) + 13.0;
            let hi = low_top(a).min(low_top(b)) - 5.0;
            if hi <= lo {
                continue;
            }
            let (o, right, up, fwd) = frame(a.x + dx * 0.5, a.z + dz * 0.5, 0.0, [dx / d, dz / d]);
            let mut m = LmBuilder { verts: &mut out.verts, indices: &mut out.indices, lights: &mut out.lights, origin: o, right, up, fwd };
            let levels = 1 + ((hi - lo) / 26.0).min(2.0) as usize;
            let (z0, z1) = (ra.0 - d * 0.5, d * 0.5 - rb.0);
            for l in 0..levels {
                let y = lo + (hi - lo) * ((l as f64 + 0.15 + 0.5 * r) / levels as f64);
                let col = NEON[(i + j + l) % NEON.len()];
                m.add_box(-1.9, 1.9, y, y + 0.55, z0, z1, steel, 0.0);
                m.add_box(-1.75, 1.75, y + 3.1, y + 3.4, z0, z1, steel, 0.0);
                m.add_box(-1.6, 1.6, y + 0.9, y + 2.7, z0, z1, [0.15, 0.24, 0.36], 0.45);
                m.add_box(-2.0, -1.86, y + 0.12, y + 0.34, z0, z1, col, EMIS_TUBE);
                m.add_box(1.86, 2.0, y + 0.12, y + 0.34, z0, z1, col, EMIS_TUBE);
                if fine {
                    let n = ((z1 - z0) / 2.6).ceil().max(1.0);
                    for k in 0..n as i32 {
                        let at = |k: f64| m.pt(0.0, y, z0 + (z1 - z0) * k / n);
                        out.items.push(placed(Item::BridgeBay, at(k as f64), 1.0, at(k as f64 + 1.0).sub(at(k as f64)), grey));
                    }
                    // Collars where it meets the walls
                    for (a, b) in [(z0, z0 + 0.35), (z1 - 0.35, z1)] {
                        m.add_box(-2.15, 2.15, y - 0.25, y + 3.65, a, b, [0.17, 0.18, 0.21], 0.0);
                    }
                }
                if l == 0 && y - lo < 22.0 {
                    m.push_light(0.0, y - 1.0, (z0 + z1) * 0.5, 3.0 + ((i + j) % 6) as f32);
                }
            }
            links += 1;
            out.bridges += 1;
        }
    }

    // 3. Per-tower dressing: signs up the tower first, then clutter with whatever budget is left.
    // The tallest are seen from furthest away.
    let mut by_height: Vec<usize> = (0..lots.len()).collect();
    by_height.sort_by(|&a, &b| lots[b].height.total_cmp(&lots[a].height));
    for (pass, i) in (0..2).flat_map(|p| by_height.iter().map(move |&i| (p, i))) {
        let lot = &lots[i];
        // The most one tower can take
        if out.verts.len() / stride + 1500 > max_verts {
            break;
        }
        let rnd = |k: i32| hash3a(i as i32, k, 31, seed);
        let (_, az) = lot.axes();
        let (o, right, up, fwd) = frame(lot.x, lot.z, lot.base_h, az);
        let mut m = LmBuilder { verts: &mut out.verts, indices: &mut out.indices, lights: &mut out.lights, origin: o, right, up, fwd };
        let Some((fx, fz, f0, f1)) = facade_band(lot.arch) else { continue };
        let (hx, hz) = (lot.width * fx, lot.width * fz);
        let of = facility(lot.zone, lot.arch, lot.seed);
        // Every storey has its own tenant, and each of them a sign
        let sign = |p: Place, k: i32, storey: usize| {
            let who = if storey == 0 { of } else { tenant_over(of, lot.seed, storey) };
            Sign::new(who, p, grid.culture, true, [rnd(k + 300), rnd(k + 320), rnd(k + 340)])
        };
        let homes = of == Facility::Lobby;
        let (y0, y1) = ((lot.height * f0).max(8.5), lot.height * f1);
        let span = y1 - y0;
        let pick = |v: f64| NEON_TASTE[grid.culture as usize % 8][(v * 10.0) as usize % 10];
        let pal2 = pick(rnd(2));

        if pass == 1 {
            for k in 0..2 {
                let px = hx * (rnd(40 + k) * 1.7 - 0.85);
                // Not through the rooms, which may reach further back than the shaft
                let foot = EnterableSpec::from_dims(lot.width, lot.height, lot.zone, lot.arch).interior_top + 0.3;
                if fine && y1 > foot + 4.0 {
                    for (dx, r, c) in [(-0.13, 0.13, rust), (0.14, 0.09, galv)] {
                        tube(&mut m, [px + dx, foot, -hz - 0.2], [px + dx, y1, -hz - 0.2], r, 7, c, 0.0);
                    }
                } else if !fine {
                    m.add_box(px - 0.18, px + 0.18, 0.0, y1, -hz - 0.42, -hz, rust, 0.0);
                }
            }
            if fine {
                // Air conditioners, face outwards, one above the other
                for k in 0..if span > 5.0 { 4 } else { 0 } {
                    let s = if k % 2 == 0 { 1.0 } else { -1.0 };
                    let zc = hz * (rnd(60 + k) * 1.5 - 0.75);
                    let storeys = 1 + (rnd(64 + k) * 4.0).min(span / 3.4 - 1.0) as i32;
                    let y = y0 + (span - 3.4 * storeys as f64).max(0.0) * rnd(50 + k);
                    for j in 0..storeys {
                        out.items.push(placed(Item::Aircon, m.pt(s * (hx + 0.32), y + 3.4 * j as f64, zc), 1.15, fwd.scale(-1.15 * s), [0.82, 0.83, 0.82]));
                    }
                }
                continue;
            }
            for k in 0..3 {
                let ay = y0 + span * rnd(50 + k);
                let zc = hz * (rnd(60 + k) * 1.5 - 0.75);
                let (x0, x1) = if k % 2 == 0 { (hx, hx + 0.9) } else { (-hx - 0.9, -hx) };
                m.add_box(x0, x1, ay, ay + 0.95, zc - 0.7, zc + 0.7, [0.40, 0.42, 0.43], 0.0);
            }
            continue;
        }

        // Storey-high blade signs projecting over the street from the front corners. Length follows the
        // lettering, so characters stay square whatever the tower height.
        if span > 4.0 {
            for (side, k) in [(-1.0, 3), (1.0, 4), (-1.0, 5), (1.0, 6)] {
                if rnd(k + 100) > if homes { 0.16 } else { 0.74 } {
                    continue;
                }
                let s = sign(Place::Blade, k, 1 + (rnd(k + 30) * 9.0) as usize);
                let chars = s.chars();
                let w = (1.5 + 1.9 * rnd(k + 10) * (span / 40.0).min(1.0)).min(span * 0.92 / chars);
                let len = w * chars * 1.04;
                // Bias towards street level, where people actually read them
                let b = y0 + (span - len) * rnd(k + 20).powi(2) * 0.85;
                let x = side * if k >= 5 { hx * 0.32 } else { hx - 0.4 };
                let zc = hz + 0.35 + w * 0.5;
                if matches!(s.form, Form::Letters | Form::Board | Form::Plate) {
                    m.add_box(x - 0.13, x + 0.13, b, b + len, hz, zc + w * 0.5, steel, 0.0);
                }
                m.add_box(x - 0.13, x + 0.13, b + len, b + len + 0.16, hz, zc + w * 0.5 + 0.08, steel, 0.0);
                for side in [-1.0, 1.0] {
                    letter(&mut m, &s, false, x + side * 0.17, zc, b, len / chars, right.scale(side));
                }
                if b < 26.0 && s.shines() {
                    m.push_light(x, b + 1.0, zc + w * 0.5 + 1.0, s.glow());
                }
            }
        }
        // Garden terraces ringing the shaft part-way up
        if lot.height > 44.0 && span > 14.0 {
            for k in 0..if lot.height > 95.0 { 3 } else { 1 } {
                if rnd(80 + k) > 0.6 {
                    continue;
                }
                let y = y0 + span * (0.25 + 0.27 * k as f64 + 0.2 * rnd(84 + k));
                let (tx, tz) = (hx + 2.0 + 1.4 * rnd(88 + k), hz + 2.0 + 1.4 * rnd(88 + k));
                // A ring: there may be rooms inside
                for (a, b, c, d) in [(-tx, tx, hz - 0.1, tz), (-tx, tx, -tz, 0.1 - hz), (-tx, 0.1 - hx, -hz, hz), (hx - 0.1, tx, -hz, hz)] {
                    m.add_box(a, b, y, y + 0.55, c, d, [0.15, 0.16, 0.19], 0.0);
                }
                for z in [-tz, tz] {
                    m.add_box(-tx - 0.06, tx + 0.06, y + 0.16, y + 0.36, z - 0.06, z + 0.06, NEON[pal2], EMIS_TUBE);
                }
                for x in [-tx, tx] {
                    m.add_box(x - 0.06, x + 0.06, y + 0.16, y + 0.36, -tz, tz, NEON[pal2], EMIS_TUBE);
                }
                for (sx, sz) in [(-1.0, 1.0), (1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)] {
                    let (cx, cz) = (sx * (tx - 1.0), sz * (tz - 1.0));
                    if fine {
                        m.add_box(cx - 0.85, cx + 0.85, y + 0.5, y + 1.0, cz - 0.85, cz + 0.85, [0.34, 0.33, 0.31], 0.0);
                        for (dx, dz, size) in [(-0.3, -0.2, 1.7), (0.3, 0.25, 1.3)] {
                            out.items.push(placed(Item::Shrub, m.pt(cx + dx, y + 0.95, cz + dz), size, fwd.scale(size), [0.9, 0.5, 0.5]));
                        }
                    } else {
                        m.add_box(cx - 0.8, cx + 0.8, y + 0.5, y + 1.7 + rnd(92 + k), cz - 0.8, cz + 0.8, [0.05, 0.17, 0.07], 0.0);
                    }
                }
                if fine {
                    let (a, b) = (tx - 0.12, tz - 0.12);
                    for (p, q) in [((-a, -b), (a, -b)), ((a, -b), (a, b)), ((a, b), (-a, b)), ((-a, b), (-a, -b))] {
                        let n = ((q.0 - p.0).hypot(q.1 - p.1) / 4.0f64).ceil();
                        let at = |k: f64| m.pt(p.0 + (q.0 - p.0) * k / n, y + 0.55, p.1 + (q.1 - p.1) * k / n);
                        for k in 0..n as i32 {
                            out.items.push(placed(Item::DeckRail, at(k as f64), 1.0, at(k as f64 + 1.0).sub(at(k as f64)), grey));
                        }
                    }
                }
            }
        }
        // Animated billboard screens on the front and one flank
        if span > 10.0 && !homes && rnd(6) < 0.58 {
            let bw = hx * (0.55 + 0.35 * rnd(7));
            let bh = (bw * (1.0 + 1.3 * rnd(8))).min(span * 0.8);
            let b = y0 + (span - bh) * (0.25 + 0.6 * rnd(9));
            let (id, look) = sign(Place::Screen, 8, 0).code(true);
            m.add_box(-bw - 0.3, bw + 0.3, b - 0.3, b + bh + 0.3, hz - 0.1, hz + 0.45, steel, 0.0);
            m.add_panel(0.0, hz + 0.5, b, b + bh, fwd, bw, id, look);
            if rnd(12) < 0.55 {
                let s = if rnd(13) < 0.5 { -1.0 } else { 1.0 };
                let (id, look) = sign(Place::Screen, 9, 2).code(true);
                if fine {
                    // Cabinet behind the screen
                    let x = [s * (hx - 0.1), s * (hx + 0.31)];
                    m.add_box(x[0].min(x[1]), x[0].max(x[1]), b - 0.25, b + bh + 0.25, -hz * 0.6 - 0.25, hz * 0.6 + 0.25, steel, 0.0);
                }
                m.add_panel(s * (hx + 0.35), 0.0, b, b + bh, right.scale(s), hz * 0.6, id, look);
            }
        }
        // Sagging service cables to the nearest tower across the gap
        if let Some(o) = grid.near(lot.x, lot.z, 74.0).filter(|&(j, _)| j > i).map(|(_, o)| o).find(|o| (10.0..46.0).contains(&((o.x - lot.x).hypot(o.z - lot.z) - 0.4 * (o.width + lot.width)))) {
            let (rx, rz) = ((o.x - lot.x), (o.z - lot.z));
            let (ax, _) = lot.axes();
            // `right` = fwd x up points along -local x in the east/north frame
            let to = [-(rx * ax[0] + rz * ax[1]), rx * az[0] + rz * az[1]];
            if rnd(70) < 0.55 {
                let ha = 8.0 + 9.0 * rnd(71);
                let up_b = 8.0 + 9.0 * rnd(71) + 5.0 * (rnd(72) - 0.5);
                let hb = up_b + (o.base_h - lot.base_h);
                // From wall to wall: there are rooms inside
                if let (Some(a), Some(b)) = (lot.way_out(ha, rx, rz), o.way_out(up_b, -rx, -rz)) {
                    let gap = (1.0 - a - b) * rx.hypot(rz);
                    let at = |t: f64| {
                        let u = a + (1.0 - a - b) * t;
                        [to[0] * u, ha + (hb - ha) * t - 0.17 * gap * t * (1.0 - t), to[1] * u]
                    };
                    let free = gap > 3.0 && (1..12).all(|s| {
                        let (t, y) = (s as f64 / 12.0, lot.base_h + at(s as f64 / 12.0)[1]);
                        let u = a + (1.0 - a - b) * t;
                        let (x, z) = (lot.x + rx * u, lot.z + rz * u);
                        grid.near(x, z, 40.0).all(|(k, l)| k == i || (l.x, l.z) == (o.x, o.z) || l.base_h + l.height < y || !l.hits_circle(x, z, 0.5))
                    });
                    for s in 0..if free { 6 } else { 0 } {
                        m.add_ribbon(at(s as f64 / 6.0), at((s + 1) as f64 / 6.0), 0.05, [0.02, 0.02, 0.025]);
                    }
                }
            }
        }
        // Rooftop: sign frame on mid-rises, mast + beacon on towers
        let top = lot.height * archetype_envelope(lot.arch).2;
        if lot.height > 90.0 {
            let mast = 9.0 + lot.height * 0.09;
            if fine {
                let size = (mast + lot.height * 0.03) / 20.0;
                out.items.push(placed(Item::Mast, m.pt(0.0, lot.height * 0.97, 0.0), size, fwd.scale(size), grey));
            } else {
                m.add_box(-0.22, 0.22, lot.height * 0.97, lot.height + mast, -0.22, 0.22, steel, 0.0);
            }
            m.add_box(-0.5, 0.5, lot.height + mast, lot.height + mast + 1.0, -0.5, 0.5, [1.0, 0.08, 0.05], EMIS_BEACON);
        } else if !lot.roofed && matches!(lot.arch, 2 | 3 | 7 | 13) && rnd(14) < 0.5 {
            let sh = 2.6 + 2.8 * rnd(15);
            let sw = hx * 0.8;
            for x in [-sw, 0.0, sw] {
                m.add_box(x - 0.12, x + 0.12, top - 0.6, top + sh + 1.2, hz - 1.0, hz - 0.76, steel, 0.0);
            }
            let s = sign(Place::Roof, 11, 0);
            let sh = sh.min(sw * 2.4 / s.chars());
            let tw = sh * s.chars() * 0.5;
            if s.form != Form::Letters {
                m.add_box(-tw - 0.2, tw + 0.2, top + 1.0, top + 1.4 + sh, hz - 0.74, hz - 0.5, steel, 0.0);
            }
            if fine {
                // Held up from behind: beams, braces down to the roof
                let (z, foot) = (hz - 0.88, 0.45 * (sh + 1.2));
                for y in [top + 1.3, top + 1.2 + sh * 0.5, top + 1.1 + sh] {
                    m.add_strut([-sw, y, z], [sw, y, z], 0.05, steel, 0.0);
                }
                for x in [-sw, 0.0, sw] {
                    m.add_strut([x, top + sh + 0.7, z], [x, top + 0.02, z - foot], 0.05, steel, 0.0);
                    m.add_strut([x, top + 0.45 * sh + 0.6, z], [x, top + 0.02, z - foot], 0.035, steel, 0.0);
                    m.add_box(x - 0.25, x + 0.25, top, top + 0.12, z - foot - 0.25, z - foot + 0.25, [0.42, 0.41, 0.39], 0.0);
                }
            }
            letter(&mut m, &s, true, 0.0, hz - 0.44, top + 1.2, sh, fwd);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lot(x: f64, z: f64, width: f64, rot: f64) -> NeonLot {
        NeonLot { x, z, width, height: 80.0, rot, base_h: 40.0, arch: 13, roofed: false, zone: 0, seed: (x * 0.013 + z * 0.0071).fract() as f32, drop: 0.0 }
    }

    #[test]
    fn cables_begin_and_end_at_the_walls() {
        let mut a = lot(0.0, 0.0, 20.0, 0.0);
        a.arch = 5;
        assert!((a.way_out(10.0, 40.0, 0.0).unwrap() * 40.0 - 10.0).abs() < 1e-9);
        // Out at the corner when it stands askew
        a.rot = std::f64::consts::FRAC_PI_4;
        assert!((a.way_out(10.0, 40.0, 0.0).unwrap() * 40.0 - 10.0 * std::f64::consts::SQRT_2).abs() < 1e-6);
    }

    #[test]
    fn test_footprint_overlap_packs_wall_to_wall_but_never_intersects() {
        let a = lot(0.0, 0.0, 20.0, 0.0);
        assert!(!a.overlaps(&lot(21.0, 0.0, 20.0, 0.0), 0.8)); // 1 m alley is legal...
        assert!(a.overlaps(&lot(20.5, 0.0, 20.0, 0.0), 0.8)); // ...0.5 m is not
        assert!(a.overlaps(&lot(21.0, 0.0, 20.0, 0.785), 0.8)); // rotated corner pokes in
        assert!(a.hits_circle(12.0, 0.0, 2.5) && !a.hits_circle(12.0, 12.0, 2.5));
    }

    #[test]
    fn test_megastructures_bridge_neighbours_and_respect_budget() {
        let mut lots = LotGrid::default();
        (0..36).for_each(|i| lots.push(lot((i % 6) as f64 * 34.0, (i / 6) as f64 * 34.0, 20.0, 0.0)));
        let e = DVec3::new(1.0, 0.0, 0.0);
        let n = DVec3::new(0.0, 0.0, -1.0);
        let m = build_neon_megastructures(&lots, DVec3::Y, DVec3::Y.scale(R_EARTH), e, n, 5, 9_000);
        assert!(m.bridges >= 3, "only {} skybridges", m.bridges);
        assert!(m.verts.len() / crate::street_props::PROP_VERTEX_STRIDE <= 9_000);
        assert!(m.verts.iter().all(|v| v.is_finite()) && !m.lights.is_empty());
    }
}
