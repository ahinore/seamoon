//! The people inside the walk-in buildings around the player: who is at which desk, shelf or table, and the ways
//! between them. All of them are residents of the town: they come in from the street and go back to it.

use crate::interior::{Act, Facility, Interior};
use crate::person::Look;

pub struct Folk {
    /// Resident of the town.
    pub id: u32,
    pub dress: Look,
    staff: bool,
    pub p: [f64; 3],
    pub dir: (f64, f64),
    /// The way being walked, up to and including where they are.
    path: Vec<[f64; 3]>,
    i: usize,
    spot: usize,
    /// When they have had enough of the present place.
    until: f64,
    visits: u32,
    /// Off to the back rooms or the storeys above, to be seen no more.
    away: bool,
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
    /// 0 for the ground floor and its gallery, else as in `Tower::storeys`, from 1.
    pub storey: usize,
    pub plan: Interior,
    pub folk: Vec<Folk>,
    taken: Vec<bool>,
    rng: u32,
    /// When somebody next comes in from the street.
    next: f64,
    most: usize,
    /// Customers who have what they came for.
    pub ready: Vec<u32>,
}

impl Room {
    pub fn new(lot: u32, storey: usize, plan: Interior, most: usize) -> Room {
        let taken = vec![false; plan.spots.len()];
        Room { lot, storey, plan, folk: Vec::new(), taken, rng: (lot + storey as u32 * 7919).wrapping_mul(0x9e37_79b9) | 1, next: 0.0, most, ready: Vec::new() }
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
        let clinic = self.plan.facility == Facility::Clinic;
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
            l = free(self, &|a, s| !s && a != Act::Pay && (a != Act::Sleep || clinic));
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
            Act::Run => 35.0 + 60.0 * r,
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
    }

    fn settle(&mut self, id: u32, dress: Look, staff: bool, night: bool, t: f64) {
        let v = (self.rnd() * 5.0) as u32;
        let Some(s) = self.choose(staff, v, night) else { return };
        self.taken[s] = true;
        let path = self.plan.approach(s).to_vec();
        let q = self.plan.spots[s];
        let until = t + self.dwell(q.act) * self.rnd();
        self.folk.push(Folk { id, dress, staff, p: q.p, dir: q.face, i: path.len() - 1, path, spot: s, until, visits: v, away: false, aside: (0.0, 0.0) });
    }

    /// How many people the place needs at this hour to look as busy as it should.
    fn wanted(&self, staff: bool, hour: f64) -> usize {
        if !self.open(hour) {
            return 0;
        }
        let places = self.plan.spots.iter().filter(|s| s.staff == staff && !matches!(s.act, Act::Lift | Act::Pay)).count() as f64;
        (places * self.plan.facility.bustle(staff, hour)).ceil() as usize
    }

    /// How many are missing, `(staff, customers)`.
    pub fn missing(&self, hour: f64) -> (usize, usize) {
        let room = self.most.saturating_sub(self.folk.len());
        let short = |staff: bool| self.wanted(staff, hour).saturating_sub(self.folk.iter().filter(|f| f.staff == staff && !f.away).count());
        // Not a place full of staff only
        let staff = self.folk.iter().filter(|f| f.staff && !f.away).count();
        let s = short(true).min((self.most * 11 / 20).saturating_sub(staff)).min(room);
        (s, short(false).min(room - s))
    }

    /// Should somebody set out for this place now? `staff`, if so. `coming`: how many are on their way already.
    pub fn calls(&mut self, coming: usize, hour: f64, t: f64) -> Option<bool> {
        if t < self.next {
            return None;
        }
        let (s, c) = self.missing(hour);
        self.next = t + 2.0 + 4.0 * self.rnd();
        // People take a while to get here and do not stay for long, so more have to be under way than are missing
        let steady = self.wanted(false, hour);
        if s > 0 && self.rnd() < 0.5 { Some(true) } else if (c > 0 || steady > 0) && coming < 2 + steady * 2 { Some(false) } else { None }
    }

    /// Is `id` still busy with what they came for?
    pub fn busy(&self, id: u32, hour: f64) -> bool {
        self.plan.facility.hours().is_some() && self.open(hour) && !self.ready.contains(&id) && self.folk.iter().any(|f| f.id == id && !f.staff && !f.away)
    }

    /// Whoever could not get away stays a little longer.
    pub fn stay(&mut self, id: u32, t: f64) {
        self.ready.retain(|&q| q != id);
        if let Some(f) = self.folk.iter_mut().find(|f| f.id == id) {
            f.until = t + 15.0;
        }
    }

    fn aside(folk: u32, inward: bool) -> f64 {
        // Keep to one side of the lane
        (0.30 + (folk % 5) as f64 * 0.04) * if inward { 1.0 } else { -1.0 }
    }

    /// Somebody comes in and is at `at` already, `aside` of their way. `upstairs`: only passes through to a flat or
    /// a back room.
    #[allow(clippy::too_many_arguments)]
    pub fn enter(&mut self, id: u32, dress: Look, staff: bool, upstairs: bool, hour: f64, at: [f64; 3], aside: (f64, f64), dir: (f64, f64)) {
        let night = !(6.3..22.5).contains(&hour);
        let spot = if upstairs || self.folk.len() >= self.most + 8 { None } else { self.choose(staff, 0, night) };
        let s = spot.unwrap_or_else(|| self.lift());
        self.taken[s] = true;
        let mut path = self.plan.way(at, &[], Some(s), Self::aside(id, true));
        if spot.is_none() {
            path.push(self.plan.back);
        }
        self.folk.push(Folk { id, dress, staff, p: at, dir, path, i: 0, spot: s, until: 0.0, visits: 0, away: spot.is_none(), aside });
    }

    fn lift(&self) -> usize {
        self.plan.spots.iter().position(|s| s.act == Act::Lift).unwrap()
    }

    /// Resident `id` goes out: their way to the door, from the back rooms if they are not to be seen, and where
    /// they look and stand beside it.
    pub fn way_out(&self, id: u32) -> (Vec<[f64; 3]>, (f64, f64), (f64, f64)) {
        match self.folk.iter().find(|f| f.id == id) {
            Some(f) => (self.plan.way(f.p, &f.path[..=f.i], None, Self::aside(id, false)), f.dir, f.aside),
            None => {
                let s = self.lift();
                let mut path = vec![self.plan.back];
                path.extend(self.plan.way(self.plan.spots[s].p, &self.plan.approach(s), None, Self::aside(id, false)));
                (path, (0.0, 1.0), (0.0, 0.0))
            }
        }
    }

    /// Somebody steps out of the lift.
    pub fn emerge(&mut self, id: u32, dress: Look, staff: bool, hour: f64) {
        let from = self.plan.back;
        self.enter(id, dress, staff, false, hour, from, (0.0, 0.0), (0.0, 1.0));
    }

    /// Send somebody to the lift. False if they are not here at all.
    pub fn to_lift(&mut self, id: u32) -> bool {
        let Some(k) = self.folk.iter().position(|f| f.id == id) else { return false };
        if !self.folk[k].away {
            let s = self.lift();
            let f = &self.folk[k];
            let mut path = self.plan.way(f.p, &f.path[..=f.i], Some(s), Self::aside(id, true));
            path.push(self.plan.back);
            self.taken[f.spot] = false;
            let f = &mut self.folk[k];
            (f.path, f.i, f.spot, f.away) = (path, 0, s, true);
        }
        true
    }

    /// They are on their way out.
    pub fn leave(&mut self, id: u32) {
        self.ready.retain(|&q| q != id);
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
        let open = self.open(hour) || self.plan.facility.hours().is_none();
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
                k += 1;
                continue;
            }
            let act = self.plan.spots[f.spot].act;
            if f.away {
                self.taken[f.spot] = false;
                self.folk.swap_remove(k);
                continue;
            }
            if !open && !f.staff && !self.ready.contains(&f.id) {
                // Closing time
                self.ready.push(f.id);
            }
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
        let shop = self.plan.facility.hours().is_some();
        if shop && !staff && (act == Act::Pay || matches!(act, Act::Eat | Act::Meet | Act::Rest | Act::Sleep | Act::Run) || visits > 7) {
            if !self.ready.contains(&id) {
                self.ready.push(id);
            }
            return;
        }
        // At the desk most of the time, now and then to the shelves or a colleague
        let errand = staff && visits % 2 == 1 && !matches!(act, Act::Serve) && self.rnd() < 0.5;
        let to = if staff && visits % 2 == 1 && !errand {
            let d = self.dwell(act);
            self.folk[k].until += d;
            return;
        } else {
            let hall = matches!(self.plan.facility, Facility::Factory | Facility::Warehouse);
            match self.choose(staff && (hall || !errand), visits, night) {
                Some(s) => s,
                None => {
                    self.folk[k].until += 20.0;
                    return;
                }
            }
        };
        let aside = Self::aside(k as u32, self.plan.spots[to].gap < p[2]);
        let path = self.plan.way(p, &self.folk[k].path[..=self.folk[k].i], Some(to), aside);
        self.taken[spot] = false;
        self.taken[to] = true;
        let f = &mut self.folk[k];
        (f.path, f.i, f.until, f.visits, f.spot) = (path, 0, 0.0, visits, to);
    }

    pub fn act(&self, f: &Folk) -> Act {
        self.plan.spots[f.spot].act
    }

    /// Places and people agree with one another.
    #[cfg(test)]
    pub fn check(&self) {
        for (s, &t) in self.taken.iter().enumerate() {
            let n = self.folk.iter().filter(|f| f.spot == s && !f.away).count();
            assert!(self.plan.spots[s].act == Act::Lift || n == t as usize, "{n} people at place {s}, taken: {t}");
        }
    }
}

/// The staff can be told from the customers.
pub fn uniform(at: Facility, l: Look) -> Look {
    let bits = l.code as u32;
    let plain = bits & !(0b11 << 14) & !(0b11 << 16);
    let (top, code) = match at {
        Facility::Grocery => ([0.10, 0.44, 0.30], plain),
        Facility::Market => ([0.16, 0.30, 0.62], plain | 1 << 14),
        Facility::Restaurant => ([0.90, 0.89, 0.86], plain | 1 << 14),
        Facility::Cafe => ([0.16, 0.28, 0.20], plain | 1 << 14),
        Facility::Bar | Facility::Boutique => ([0.09, 0.09, 0.11], plain),
        Facility::Books => ([0.42, 0.18, 0.16], plain | 1 << 14),
        Facility::Salon => ([0.10, 0.10, 0.12], plain | 1 << 14),
        Facility::Arcade => ([0.86, 0.20, 0.26], plain),
        Facility::Gym => ([0.90, 0.42, 0.08], plain),
        Facility::Clinic => ([0.92, 0.94, 0.95], plain),
        Facility::Hotel => ([0.34, 0.09, 0.13], plain),
        Facility::Factory => ([0.24, 0.34, 0.48], plain & !(0b11 << 12) | 1 << 14),
        Facility::Warehouse => ([0.92, 0.46, 0.08], plain & !(0b11 << 12) | 1 << 14),
        _ => (l.top, bits),
    };
    Look { top, code: code as f32, height: l.height }
}

#[cfg(test)]
mod tests {

    use super::*;
    use crate::hero_building::EnterableSpec;
    use crate::person::dress;

    /// A day in each kind of building: people come, do what one does there, and want to go when they are done or
    /// the place closes.
    #[test]
    fn a_day_indoors() {
        let mut seen: Vec<Facility> = Vec::new();
        for (arch, zone, i) in [(1u8, 0u8), (0, 0), (3, 1), (2, 1), (4, 1), (9, 3), (10, 3)].into_iter().flat_map(|(a, z)| (0..40).map(move |i| (a, z, i))) {
            let (w, h, seed) = (20.0, 24.0, i as f32 * 0.0249 + 0.003);
            let what = crate::interior::facility(zone, arch, seed);
            if seen.contains(&what) || what.hours().is_none() {
                continue;
            }
            seen.push(what);
            let plan = Interior::plan(&EnterableSpec::from_dims(w, h, zone, arch), h, zone, arch, seed);
            let mut r = Room::new(7, 0, plan, 26);
            let mut id = 0;
            let mut someone = || {
                id += 1;
                (id, dress(id * 7919, false, false))
            };
            let noon = 12.0;
            let (s, c) = r.missing(noon);
            assert!(s > 0 && c + s > 1 || what == Facility::Warehouse, "{what:?} needs {s} staff and {c} customers");
            let first: Vec<_> = (0..s + c).map(|k| { let q = someone(); (q.0, q.1, k < s) }).collect();
            r.fill(first.into_iter(), noon, 0.0);
            assert!(!r.folk.is_empty(), "{what:?} is empty at noon");
            let (mut acts, mut walked, mut t, mut left) = (Vec::new(), 0, 0.0, 0);
            let door = r.plan.door(0.0);
            while t < 900.0 {
                t += 0.1;
                if let Some(staff) = r.calls(0, noon, t) {
                    let q = someone();
                    r.enter(q.0, q.1, staff, false, noon, door, (0.0, 0.0), (0.0, -1.0));
                }
                r.step(0.1, t, noon, None);
                r.check();
                for id in std::mem::take(&mut r.ready) {
                    let out = r.way_out(id).0;
                    assert!(out.len() > 1 && out.last().unwrap()[2] > door[2] - 1e-6);
                    r.leave(id);
                    left += 1;
                }
                for f in &r.folk {
                    if f.walking() {
                        walked += 1;
                    } else if !acts.contains(&r.act(f)) {
                        acts.push(r.act(f));
                    }
                }
            }
            println!("DAY {what:?}: {} people, {left} came and went, {acts:?}, walking {:.0} %", r.folk.len(), walked as f64 / 90.0 / r.folk.len() as f64);
            assert!(acts.len() > 1 || what == Facility::Warehouse, "{what:?}: only {acts:?}");
            assert!(walked > 0 && (left > 2 || matches!(what, Facility::Warehouse | Facility::Factory)), "{what:?}: {left} left");
            let customers = r.folk.iter().filter(|f| !f.staff && !f.away).count();
            for _ in 0..600 {
                t += 0.1;
                r.step(0.1, t, 3.0, None);
            }
            assert!(r.ready.len() >= customers.min(1), "{what:?} does not close");
        }
        assert!(seen.len() >= 16, "only {seen:?}");
    }

}
