//! The people inside the walk-in buildings around the player: who is at which desk, shelf or table, and the ways
//! between them. Residents of the town come in through the door and go on here; strangers fill the other places.

use crate::interior::{Act, Facility, Interior};
use crate::person::{dress, Look};

const NOBODY: u32 = u32::MAX;

pub struct Folk {
    /// Resident of the town, or `u32::MAX` for strangers.
    pub id: u32,
    pub dress: Look,
    staff: bool,
    pub p: [f64; 3],
    pub dir: (f64, f64),
    pub scale: f64,
    /// The way being walked, up to and including where they are.
    path: Vec<[f64; 3]>,
    i: usize,
    spot: usize,
    /// When they have had enough of the present place.
    until: f64,
    visits: u32,
    leaving: bool,
    /// Step aside for somebody else.
    pub aside: (f64, f64),
}

impl Folk {
    pub fn walking(&self) -> bool {
        self.i + 1 < self.path.len()
    }
}

pub struct Room {
    pub lot: u32,
    pub plan: Interior,
    pub folk: Vec<Folk>,
    taken: Vec<bool>,
    rng: u32,
    /// When strangers next come or go.
    next: f64,
    most: usize,
}

impl Room {
    pub fn new(lot: u32, plan: Interior, most: usize) -> Room {
        let taken = vec![false; plan.spots.len()];
        Room { lot, plan, folk: Vec::new(), taken, rng: lot.wrapping_mul(0x9e37_79b9) | 1, next: 0.0, most }
    }

    fn rnd(&mut self) -> f64 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 17;
        self.rng ^= self.rng << 5;
        self.rng as f64 / u32::MAX as f64
    }

    /// Somewhere free for one of the staff, or for a visitor on their `visits`th stop.
    fn choose(&mut self, staff: bool, visits: u32, night: bool) -> Option<usize> {
        let home = matches!(self.plan.facility, Facility::Home);
        let free = |r: &Room, f: &dyn Fn(Act, bool) -> bool| -> Vec<usize> {
            (0..r.taken.len()).filter(|&i| !r.taken[i] && r.plan.spots[i].act != Act::Lift && f(r.plan.spots[i].act, r.plan.spots[i].staff)).collect()
        };
        let mut l = Vec::new();
        if home {
            l = free(self, &|a, _| (a == Act::Sleep) == night);
        } else if staff {
            // Somebody has to be at the till
            l = free(self, &|a, s| s && matches!(a, Act::Serve | Act::Cook));
            if l.is_empty() || self.rnd() < 0.2 {
                l.extend(free(self, &|_, s| s));
            }
        } else if visits % 4 == 3 {
            l = free(self, &|a, _| a == Act::Pay);
        }
        if l.is_empty() && !(staff && !home) {
            l = free(self, &|a, s| !s && a != Act::Pay && a != Act::Sleep);
        }
        if l.is_empty() {
            return None;
        }
        let k = (self.rnd() * l.len() as f64) as usize;
        Some(l[k.min(l.len() - 1)])
    }

    fn dwell(&mut self, a: Act) -> f64 {
        let r = self.rnd();
        match a {
            Act::Type | Act::Serve | Act::Sleep => 90.0 + 160.0 * r,
            Act::Eat | Act::Rest | Act::Meet => 50.0 + 90.0 * r,
            Act::Cook | Act::Operate => 25.0 + 40.0 * r,
            Act::Browse => 5.0 + 9.0 * r,
            Act::Pay => 6.0 + 4.0 * r,
            Act::Lift => 0.0,
        }
    }

    fn open(&self, hour: f64) -> bool {
        self.plan.facility.hours().is_some_and(|(a, b)| hour >= a && hour < b)
    }

    /// Everybody who has been here for a while, when the player comes near.
    pub fn fill(&mut self, residents: impl Iterator<Item = (u32, Look, bool)>, hour: f64, t: f64) {
        let night = !(6.3..22.5).contains(&hour);
        for (id, dress, staff) in residents {
            if self.folk.len() >= self.most {
                break;
            }
            self.settle(id, dress, staff, night, t);
        }
        if self.open(hour) {
            for staff in [true, false] {
                for _ in 0..self.wanted(staff, hour).min(self.most.saturating_sub(self.folk.len())) {
                    let look = self.stranger(staff);
                    self.settle(NOBODY, look, staff, night, t);
                }
            }
        }
        self.next = t + 4.0;
    }

    fn settle(&mut self, id: u32, dress: Look, staff: bool, night: bool, t: f64) {
        let v = (self.rnd() * 5.0) as u32;
        let Some(s) = self.choose(staff, v, night) else { return };
        self.taken[s] = true;
        let path = self.plan.approach(s).to_vec();
        let q = self.plan.spots[s];
        let until = t + self.dwell(q.act) * self.rnd();
        let dress = if staff && id != NOBODY { self.uniform(dress) } else { dress };
        self.folk.push(Folk { id, dress, staff, p: q.p, dir: q.face, scale: 1.0, i: path.len() - 1, path, spot: s, until, visits: v, leaving: false, aside: (0.0, 0.0) });
    }

    /// How many strangers to have around.
    fn wanted(&self, staff: bool, hour: f64) -> usize {
        let places = self.plan.spots.iter().filter(|s| s.staff == staff && !matches!(s.act, Act::Lift | Act::Pay)).count() as f64;
        let share = match (self.plan.facility, staff) {
            (Facility::Office | Facility::Bank, true) => 0.6,
            (Facility::Office | Facility::Bank, false) => 0.45,
            (Facility::Factory, true) => 0.45,
            (Facility::Warehouse, true) => 0.16,
            (_, true) => 1.0,
            (Facility::Restaurant, _) => if (11.0..14.0).contains(&hour) || (17.5..21.0).contains(&hour) { 0.55 } else { 0.28 },
            (Facility::Boutique | Facility::Market, _) => 0.17,
            _ => 0.14,
        };
        (places * share).ceil() as usize
    }

    fn stranger(&mut self, staff: bool) -> Look {
        let seed = (self.rnd() * 4e9) as u32;
        let office = matches!(self.plan.facility, Facility::Office | Facility::Bank);
        let mut l = dress(seed, staff && office, !staff && !office && seed % 9 == 0);
        if staff {
            l = self.uniform(l);
        }
        l
    }

    /// The staff can be told from the customers.
    fn uniform(&self, l: Look) -> Look {
        let bits = l.code as u32;
        let plain = bits & !(0b11 << 14) & !(0b11 << 16);
        let (top, code) = match self.plan.facility {
            Facility::Grocery => ([0.10, 0.44, 0.30], plain),
            Facility::Market => ([0.16, 0.30, 0.62], plain | 1 << 14),
            Facility::Restaurant => ([0.90, 0.89, 0.86], plain | 1 << 14),
            Facility::Boutique => ([0.09, 0.09, 0.11], plain),
            Facility::Factory => ([0.24, 0.34, 0.48], plain & !(0b11 << 12) | 1 << 14),
            Facility::Warehouse => ([0.92, 0.46, 0.08], plain & !(0b11 << 12) | 1 << 14),
            _ => (l.top, plain),
        };
        Look { top, code: code as f32, height: l.height }
    }

    fn aside(folk: u32, inward: bool) -> f64 {
        // Keep to one side of the lane
        (0.30 + (folk % 5) as f64 * 0.04) * if inward { 1.0 } else { -1.0 }
    }

    /// Somebody comes in. `upstairs`: only passes through to a flat or a back room.
    pub fn enter(&mut self, id: u32, dress: Look, staff: bool, upstairs: bool, hour: f64) {
        let night = !(6.3..22.5).contains(&hour);
        let spot = if upstairs || self.folk.len() >= self.most + 8 { None } else { self.choose(staff, 0, night) };
        let s = spot.or_else(|| self.plan.spots.iter().position(|s| s.act == Act::Lift)).unwrap();
        self.taken[s] = true;
        let aside = Self::aside(self.rng, true);
        let at = self.plan.door(if id == NOBODY { aside } else { 0.0 });
        let path = self.plan.way(at, &[], Some(s), aside);
        let dress = if staff && id != NOBODY { self.uniform(dress) } else { dress };
        self.folk.push(Folk { id, dress, staff, p: at, dir: (0.0, -1.0), scale: if id == NOBODY { 0.05 } else { 1.0 }, path, i: 0, spot: s, until: 0.0, visits: 0, leaving: false, aside: (0.0, 0.0) });
    }

    /// Resident `id` goes out: their way to the door, from the back rooms if they are not to be seen.
    pub fn way_out(&self, id: u32) -> Vec<[f64; 3]> {
        match self.folk.iter().find(|f| f.id == id) {
            Some(f) => self.plan.way(f.p, &f.path[..=f.i], None, Self::aside(id, false)),
            None => {
                let s = self.plan.spots.iter().position(|s| s.act == Act::Lift).unwrap();
                self.plan.way(self.plan.spots[s].p, &self.plan.approach(s), None, Self::aside(id, false))
            }
        }
    }

    /// They are on their way out.
    pub fn leave(&mut self, id: u32) {
        if let Some(k) = self.folk.iter().position(|f| f.id == id) {
            let f = self.folk.swap_remove(k);
            self.taken[f.spot] = false;
        }
    }

    /// Whoever is walking keeps clear of the others and of the player (`x, y, z`).
    fn make_way(&mut self, dt: f64, player: Option<[f64; 3]>) {
        let at: Vec<([f64; 3], bool)> = self.folk.iter().map(|f| (f.p, f.walking())).collect();
        for (i, f) in self.folk.iter_mut().enumerate() {
            let mut want = (0.0, 0.0);
            if f.walking() {
                let others = at.iter().enumerate().filter(|(j, _)| *j != i).map(|(_, q)| (q.0, 0.56, if q.1 { 0.5 } else { 0.8 }));
                for (q, reach, share) in others.chain(player.map(|p| (p, 0.78, 1.0))) {
                    let (x, z) = (f.p[0] - q[0], f.p[2] - q[2]);
                    let d = x.hypot(z);
                    if d < reach && (q[1] - f.p[1]).abs() < 1.2 {
                        // To the side they are on already, else to the right
                        let r = (-f.dir.1, f.dir.0);
                        let s = if x * r.0 + z * r.1 < -0.02 { -1.0 } else { 1.0 };
                        let k = (reach * reach - (x * f.dir.0 + z * f.dir.1).powi(2)).max(0.0).sqrt() - (x * r.0 + z * r.1).abs();
                        want.0 += r.0 * s * k.max(0.0) * share;
                        want.1 += r.1 * s * k.max(0.0) * share;
                    }
                }
            }
            let l = f64::hypot(want.0, want.1).max(0.45) / 0.45;
            let a = (dt * 5.0).min(1.0);
            f.aside.0 += (want.0 / l - f.aside.0) * a;
            f.aside.1 += (want.1 / l - f.aside.1) * a;
        }
    }

    pub fn step(&mut self, dt: f64, t: f64, hour: f64, player: Option<[f64; 3]>) {
        self.make_way(dt, player);
        let night = !(6.3..22.5).contains(&hour);
        let open = self.open(hour);
        if t > self.next {
            self.next = t + 3.0 + 6.0 * self.rnd();
            for staff in [true, false] {
                let here = self.folk.iter().filter(|f| f.id == NOBODY && f.staff == staff && !f.leaving).count();
                let want = if open { self.wanted(staff, hour) } else { 0 };
                if here < want && self.folk.len() < self.most {
                    let look = self.stranger(staff);
                    self.enter(NOBODY, look, staff, false, hour);
                    break;
                }
                if !open {
                    // Closing time: one after the other
                    if let Some(f) = self.folk.iter_mut().find(|f| f.id == NOBODY && !f.leaving) {
                        f.until = t;
                        f.visits = 99;
                        break;
                    }
                }
            }
        }
        let mut k = 0;
        while k < self.folk.len() {
            let mut go = dt * (1.05 + 0.1 * (k % 4) as f64);
            let f = &mut self.folk[k];
            while go > 0.0 && f.walking() {
                let q = f.path[f.i + 1];
                let d = [q[0] - f.p[0], q[1] - f.p[1], q[2] - f.p[2]];
                let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                let flat = d[0].hypot(d[2]);
                if flat > 0.02 {
                    let a = (dt * 8.0).min(1.0);
                    let (x, z) = (f.dir.0 + (d[0] / flat - f.dir.0) * a, f.dir.1 + (d[2] / flat - f.dir.1) * a);
                    let n = x.hypot(z).max(1e-3);
                    f.dir = (x / n, z / n);
                }
                if l > go {
                    f.p = [f.p[0] + d[0] / l * go, f.p[1] + d[1] / l * go, f.p[2] + d[2] / l * go];
                    go = 0.0;
                } else {
                    f.p = q;
                    f.i += 1;
                    go -= l;
                }
            }
            if f.walking() {
                // Strangers appear in the doorway and are gone beyond it
                let left = if f.leaving && f.i + 2 == f.path.len() { (f.p[2] - f.path[f.i + 1][2]).abs() } else { 9.0 };
                f.scale = (f.scale + dt * 2.5).min(1.0).min((left / 0.7).max(0.05));
                k += 1;
                continue;
            }
            let act = self.plan.spots[f.spot].act;
            if f.leaving || act == Act::Lift {
                if !f.leaving {
                    self.taken[f.spot] = false;
                }
                self.folk.swap_remove(k);
                continue;
            }
            f.scale = 1.0;
            let face = self.plan.spots[f.spot].face;
            let a = (dt * 6.0).min(1.0);
            let (x, z) = (f.dir.0 + (face.0 - f.dir.0) * a, f.dir.1 + (face.1 - f.dir.1) * a);
            let n = x.hypot(z);
            f.dir = if n > 0.05 { (x / n, z / n) } else { (face.1, -face.0) };
            if f.until == 0.0 {
                let (visits, staff) = (f.visits, f.staff);
                let d = self.dwell(act) * if staff && visits % 2 == 1 { 0.4 } else { 1.0 };
                self.folk[k].until = t + d;
            } else if t > f.until {
                self.next_stop(k, night);
            }
            k += 1;
        }
    }

    fn next_stop(&mut self, k: usize, night: bool) {
        let f = &self.folk[k];
        let (id, staff, visits, spot, p) = (f.id, f.staff, f.visits + 1, f.spot, f.p);
        let act = self.plan.spots[spot].act;
        let done = visits > 90 || id == NOBODY && !staff && (act == Act::Pay || matches!(act, Act::Eat | Act::Meet | Act::Rest) || visits > 7);
        // At the desk most of the time, now and then to the shelves or a colleague
        let errand = staff && visits % 2 == 1 && !matches!(act, Act::Serve) && self.rnd() < 0.5;
        let to = if done {
            None
        } else if staff && visits % 2 == 1 && !errand {
            let d = self.dwell(act);
            self.folk[k].until += d;
            return;
        } else {
            let hall = matches!(self.plan.facility, Facility::Factory | Facility::Warehouse);
            match self.choose(staff && (hall || !errand), visits, night) {
                Some(s) => Some(s),
                None => {
                    self.folk[k].until += 20.0;
                    return;
                }
            }
        };
        let aside = Self::aside(k as u32, to.is_some_and(|s| self.plan.spots[s].gap < p[2]));
        let path = self.plan.way(p, &self.folk[k].path[..=self.folk[k].i], to, aside);
        self.taken[spot] = false;
        if let Some(s) = to {
            self.taken[s] = true;
        }
        let f = &mut self.folk[k];
        (f.path, f.i, f.until, f.visits, f.leaving) = (path, 0, 0.0, visits, to.is_none());
        f.spot = to.unwrap_or(spot);
    }

    pub fn act(&self, f: &Folk) -> Act {
        self.plan.spots[f.spot].act
    }

    /// Places and people agree with one another.
    #[cfg(test)]
    pub fn check(&self) {
        for (s, &t) in self.taken.iter().enumerate() {
            let n = self.folk.iter().filter(|f| f.spot == s && !f.leaving).count();
            assert!(self.plan.spots[s].act == Act::Lift || n == t as usize, "{n} people at place {s}, taken: {t}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hero_building::EnterableSpec;

    /// A day in each kind of building: people come, do what one does there, and are gone when it closes.
    #[test]
    fn a_day_indoors() {
        for (arch, zone, seed) in [(1u8, 0u8, 0.1f32), (0, 0, 0.0125), (3, 1, 0.001), (3, 1, 0.006), (3, 1, 0.012), (4, 1, 0.3), (9, 3, 0.3), (10, 3, 0.3)] {
            let (w, h) = (20.0, 24.0);
            let plan = Interior::plan(&EnterableSpec::from_dims(w, h, zone, arch), zone, arch, seed);
            let what = plan.facility;
            let mut r = Room::new(7, plan, 26);
            r.fill(std::iter::empty(), 11.0, 0.0);
            assert!(!r.folk.is_empty(), "{what:?} is empty at eleven");
            r.enter(5, dress(5, false, false), false, false, 11.0);
            let (mut acts, mut walked, mut t) = (Vec::new(), 0, 0.0);
            while t < 900.0 {
                t += 0.1;
                r.step(0.1, t, 11.0, None);
                r.check();
                for f in &r.folk {
                    if f.walking() {
                        walked += 1;
                    } else if !acts.contains(&r.act(f)) {
                        acts.push(r.act(f));
                    }
                }
            }
            println!("DAY {what:?}: {} people, {acts:?}, walking {:.0} %", r.folk.len(), walked as f64 / 90.0 / r.folk.len() as f64);
            assert!(acts.len() > 1 || matches!(what, Facility::Warehouse), "{what:?}: only {acts:?}");
            assert!(walked > 0);
            let out = r.way_out(5);
            r.leave(5);
            assert!(out.len() > 1 && out.last().unwrap()[2] > r.plan.door(0.0)[2] - 1e-6);
            while t < 1700.0 {
                t += 0.1;
                r.step(0.1, t, 2.0, None);
            }
            assert!(r.folk.is_empty(), "{what:?}: {} people after closing time", r.folk.len());
        }
    }
}
