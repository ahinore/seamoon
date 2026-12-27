//! What feet and tyres press into snow and sand: where it happened is remembered, and drawn into two square maps around
//! the walker, a fine one for what lies before his feet and a coarse one for the way he came. The ground is shaded by them.

use crate::flight::{FlightMode, FlightSim};
use crate::math::{smoothstep, DVec3};
use crate::terrain::R_EARTH;
use std::collections::VecDeque;

pub const SIZE: usize = 1024;
/// Metres to a cell of each map, and how far one goes before it is laid out anew.
pub const CELL_M: [f64; 2] = [0.02, 0.16];
const LEASH_M: [f64; 2] = [4.0, 30.0];
/// Remembered: some two kilometres on foot.
const KEPT: usize = 3000;
/// The byte for untouched ground: what is lower is thrown up around the print, what is higher is pressed in.
pub const LEVEL: u8 = 64;
const TYRE_STEP_M: f64 = 0.20;

#[derive(Clone, Copy)]
struct Print {
    at: DVec3,
    dir: DVec3,
    /// Left foot -1, right foot 1, tyre 0.
    side: f64,
}

pub struct Map {
    pub cells: Vec<u8>,
    pub mid: DVec3,
    pub east: DVec3,
    pub north: DVec3,
    /// Lines that have changed since they were last taken, from and up to.
    pub fresh: Option<(usize, usize)>,
    cell_m: f64,
}

impl Map {
    fn new(cell_m: f64) -> Self {
        Self { cells: vec![LEVEL; SIZE * SIZE], mid: DVec3::ZERO, east: DVec3::X, north: DVec3::Z, fresh: Some((0, SIZE)), cell_m }
    }

    fn lay(&mut self, mid: DVec3, prints: &VecDeque<Print>) {
        self.mid = mid;
        (self.east, self.north) = crate::settlement::hub_frame(mid.normalize());
        self.cells.fill(LEVEL);
        for p in prints {
            self.press(p);
        }
        self.fresh = Some((0, SIZE));
    }

    fn press(&mut self, p: &Print) {
        let (off, half) = (p.at.sub(self.mid), SIZE as f64 / 2.0);
        let (x, z) = (off.dot(self.east), off.dot(self.north));
        let reach = 0.26 + self.cell_m;
        if x.abs().max(z.abs()) + reach > half * self.cell_m - 2.0 * self.cell_m {
            return;
        }
        let (dx, dz) = (p.dir.dot(self.east), p.dir.dot(self.north));
        let to = |v: f64| (v / self.cell_m + half).floor() as usize;
        let fine = if self.cell_m > 0.1 { 6 } else { 2 };
        for j in to(z - reach)..=to(z + reach) {
            for i in to(x - reach)..=to(x + reach) {
                let mut sum = 0.0;
                for k in 0..fine * fine {
                    let at = |c: usize, s: usize| (c as f64 - half + (s as f64 + 0.5) / fine as f64) * self.cell_m;
                    let (a, b) = (at(i, k % fine) - x, at(j, k / fine) - z);
                    sum += shape(a * dx + b * dz, a * dz - b * dx, p.side);
                }
                let v = sum / (fine * fine) as f64;
                let c = &mut self.cells[j * SIZE + i];
                let was = (*c as f64 - LEVEL as f64) / 191.0;
                let now = if v > 0.0 { was.max(v) } else if was <= 0.0 { was.min(v) } else { was };
                *c = (LEVEL as f64 + now * 191.0).round().clamp(0.0, 255.0) as u8;
            }
        }
        let (a, b) = self.fresh.unwrap_or((SIZE, 0));
        self.fresh = Some((a.min(to(z - reach)), b.max(to(z + reach) + 1)));
    }
}

/// How far one sinks in at a place (m): the snow of `terrain::snow_line` bears nobody.
pub fn sinks(d: DVec3, h: f64) -> f64 {
    let line = crate::terrain::snow_line(d.y, h, crate::terrain::terrain_moisture(d.x, d.y, d.z));
    0.075 * smoothstep(line + 60.0, line + 320.0, h).max(smoothstep(0.08, 0.03, crate::biome::warmth(d.y, h)))
}

/// How deep the ground is pressed in, `along` and `across` the way one goes (m): 1 at the bottom, below 0 where it is thrown up.
fn shape(along: f64, across: f64, side: f64) -> f64 {
    let (edge, deep);
    if side == 0.0 {
        // A stretch of a rut, with the lugs of the tyre
        edge = across.abs() - 0.11;
        if along.abs() > TYRE_STEP_M * 0.75 {
            return 0.0;
        }
        deep = 0.80 + 0.10 * (across.abs() * 90.0).sin();
    } else {
        // The sole of a boot: heel, waist and ball, which leans to the inside
        let u = along / 0.155;
        let wide = 0.036 + 0.016 * smoothstep(-0.25, 0.45, u) + 0.006 * smoothstep(-0.3, -0.7, u);
        let bent = across + side * 0.012 * smoothstep(-0.2, 0.8, u);
        let end = (along.abs() - 0.155 + wide).max(0.0);
        edge = (bent * bent + end * end).sqrt() - wide;
        deep = 0.86 - 0.16 * smoothstep(0.35, 0.0, (u + 0.18).abs()) + 0.10 * (along * 180.0).sin().signum();
    }
    let rim = (edge - 0.034) / 0.024;
    let sunk = deep * smoothstep(0.016, -0.014, edge);
    if sunk > 0.0 { sunk } else { -0.24 * (-rim * rim).exp() }
}

pub struct Treads {
    prints: VecDeque<Print>,
    pub maps: [Map; 2],
    half: i64,
    grounded: bool,
    rolled: Option<DVec3>,
}

impl Default for Treads {
    fn default() -> Self {
        Self { prints: VecDeque::new(), maps: CELL_M.map(Map::new), half: 0, grounded: true, rolled: None }
    }
}

impl Treads {
    pub fn any(&self) -> bool {
        !self.prints.is_empty()
    }

    fn add(&mut self, p: Print) {
        if self.prints.len() == KEPT {
            self.prints.pop_front();
        }
        self.prints.push_back(p);
        for m in &mut self.maps {
            m.press(&p);
        }
    }

    /// Follow what the player does. Prints are left wherever he goes; the ground shows them where it is soft.
    pub fn follow(&mut self, sim: &FlightSim) {
        if sim.on_moon {
            return;
        }
        let w = &sim.walker;
        let on_foot = sim.mode == FlightMode::Walk && sim.ride.is_none() && sim.boarding().is_none();
        if on_foot {
            let up = w.pos_abs.normalize();
            let right = w.face.cross(up);
            let half = ((w.stride / std::f64::consts::PI + 0.5).floor()) as i64 & 1;
            let landed = w.grounded && !self.grounded;
            if w.grounded && !w.swimming && !w.on_bridge {
                for side in [-1.0, 1.0] {
                    if landed || half != self.half && w.vel.len() > 0.25 && (side > 0.0) == (half == 1) {
                        let ahead = if landed { 0.0 } else { 0.16 };
                        self.add(Print { at: w.pos_abs.add(right.scale(side * 0.105)).add(w.face.scale(ahead)), dir: w.face.add(right.scale(side * 0.10)).normalize(), side });
                    }
                }
            }
            self.half = half;
            self.grounded = w.grounded;
        }
        let car = &sim.vehicle;
        if sim.mode == FlightMode::Buggy && car.grounded && !car.on_road && !car.on_bridge {
            let at = car.pos_abs;
            let last = *self.rolled.get_or_insert(at);
            let (way, gone) = (at.sub(last), at.dist(last));
            if gone > TYRE_STEP_M {
                let right = car.fwd.cross(at.normalize());
                // After a leap or a journey there is nothing in between
                let n = if gone < 12.0 { (gone / TYRE_STEP_M) as usize } else { 0 };
                for k in 1..=n {
                    for side in [-0.82, 0.82] {
                        self.add(Print { at: last.add(way.scale(k as f64 * TYRE_STEP_M / gone)).add(right.scale(side)), dir: way.normalize(), side: 0.0 });
                    }
                }
                self.rolled = Some(if n > 0 { last.add(way.scale(n as f64 * TYRE_STEP_M / gone)) } else { at });
            }
        } else {
            self.rolled = None;
        }
        if self.prints.is_empty() {
            return;
        }
        let here = if on_foot { w.pos_abs } else { sim.cam_abs };
        for k in 0..2 {
            if self.maps[k].mid.dist(here) > LEASH_M[k] && here.len() < R_EARTH + 12_000.0 {
                self.maps[k].lay(here, &self.prints);
            }
        }
    }

    /// For the shader: across each map 0..1, twice.
    pub fn axes(&self, origin: DVec3) -> [f32; 16] {
        let mut out = [0.0; 16];
        for (k, m) in self.maps.iter().enumerate() {
            let wide = SIZE as f64 * m.cell_m;
            for (j, a) in [m.east, m.north].into_iter().enumerate() {
                let v = a.scale(1.0 / wide);
                out[k * 8 + j * 4..][..4].copy_from_slice(&[v.x as f32, v.y as f32, v.z as f32, (origin.sub(m.mid).dot(v) + 0.5) as f32]);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_print_is_deep_with_a_rim_and_stays_where_it_is() {
        let at = DVec3::new(0.3, 0.8, 0.52).normalize().scale(R_EARTH + 1500.0);
        let (e, n) = crate::settlement::hub_frame(at.normalize());
        let prints = VecDeque::from([Print { at, dir: n, side: 1.0 }]);
        for cell in CELL_M {
            let mut m = Map::new(cell);
            for off in [0.0, 3.0] {
                m.lay(at.add(e.scale(off)), &prints);
                let c = |x: f64, z: f64| m.cells[((z / cell) + 512.0) as usize * SIZE + ((x - off) / cell + 512.0) as usize];
                assert!(c(0.0, 0.08) > LEVEL + if cell < 0.1 { 120 } else { 20 }, "ball {}", c(0.0, 0.08));
                assert_eq!(c(1.0, 0.0), LEVEL);
                assert!(cell > 0.1 || c(0.09, 0.0) < LEVEL, "no rim: {}", c(0.09, 0.0));
            }
        }
    }
}
