//! What the player knows of the ruins: those on record, those come upon, and what lies behind a gate.

use std::collections::VecDeque;
use seamoon_core::quick::HashSet;
use std::rc::Rc;

use seamoon_core::flight::{FlightMode, FlightSim};
use seamoon_core::math::DVec3;
use seamoon_core::moon::R_MOON;
use seamoon_core::ruins::{self, Beyond, Relic, Ruin, RuinId};
use seamoon_core::terrain::R_EARTH;

use crate::gpu_structures::GpuStructures;

/// How far around a place to look for the list, on the Earth and on the Moon.
const REACH_M: [f64; 2] = [110_000.0, 70_000.0];
/// Time to spend on it in one go.
const SLICE_MS: f64 = 5.0;
/// How near one must come to a ruin to have found it, beyond its own size.
const NEAR_M: f64 = 60.0;

#[derive(Default)]
pub struct Finds {
    pub known: Vec<Rc<Ruin>>,
    listed: HashSet<RuinId>,
    /// Cells still to look at.
    queue: VecDeque<RuinId>,
    queued: HashSet<RuinId>,
    /// Around which places the cells are in the queue already.
    bases: Vec<(bool, DVec3)>,
    pub news: Option<Rc<Ruin>>,
    heading: Option<RuinId>,
    gate: Option<Beyond>,
}

impl Finds {
    fn list(&mut self, r: &Rc<Ruin>) {
        if self.listed.insert(r.id) {
            self.known.push(r.clone());
        }
    }

    /// Those found on earlier visits come first.
    pub fn recall(&mut self, ids: &[RuinId]) {
        for id in ids {
            if self.queued.insert(*id) {
                self.queue.push_front(*id);
            }
        }
    }

    /// Called every frame.
    pub fn watch(&mut self, sim: &FlightSim, s: &mut GpuStructures) {
        for (r, _) in &s.near {
            self.list(r);
        }
        if matches!(sim.mode, FlightMode::Hop | FlightMode::Voyage) {
            self.heading = sim.expected_ruin();
            return;
        }
        let there = self.heading.take().filter(|_| sim.arrived).and_then(ruins::get);
        let here = there.or_else(|| s.near.iter().find(|(r, d)| *d < r.s.radius * 1.3 + NEAR_M && !s.found.contains(&r.id)).map(|e| e.0.clone()));
        if let Some(r) = here {
            self.list(&r);
            if s.found.insert(r.id) {
                self.news = Some(r);
            }
        }
        // Find out where a gate leads before anybody steps through
        if let Some((r, _)) = s.near.iter().find(|(r, d)| r.relic == Relic::Gate && *d < 1_500.0) {
            if self.gate.as_ref().is_none_or(|g| g.from != r.id) {
                self.gate = Some(Beyond::new(r.id));
            }
            self.gate.as_mut().unwrap().step(1);
        }
    }

    /// The gate the player stands in, on foot.
    pub fn gate(&self, sim: &FlightSim, s: &GpuStructures) -> Option<&Beyond> {
        if sim.mode != FlightMode::Walk || sim.boarding().is_some() {
            return None;
        }
        let g = self.gate.as_ref()?;
        let (r, _) = s.near.iter().find(|r| r.0.id == g.from)?;
        let p = r.s.to_local(sim.walker.pos_abs.sub(r.center_abs(sim.moon_center)));
        (p.x.hypot(p.z) < 0.45 * r.s.flat + 8.0).then_some(g)
    }

    fn enqueue(&mut self, moon: bool, d: DVec3) {
        let big = if moon { R_MOON } else { R_EARTH };
        let reach = REACH_M[moon as usize];
        if self.bases.iter().any(|b| b.0 == moon && b.1.dist(d) * big < reach * 0.4) {
            return;
        }
        self.bases.push((moon, d));
        for id in ruins::cells_around(moon, d, reach) {
            if self.queued.insert(id) {
                self.queue.push_back(id);
            }
        }
    }

    pub fn explore(&mut self, sim: &FlightSim) {
        let here = sim.cam_over().normalize();
        self.enqueue(sim.on_moon, here);
        // And around one place of the other world
        if self.bases.iter().all(|b| b.0 == sim.on_moon) {
            let base = if sim.on_moon {
                // Where the first flight begins
                let (lat, lon) = (44.3622f64.to_radians(), (-120.5789f64).to_radians());
                DVec3::new(lat.cos() * lon.cos(), lat.sin(), lat.cos() * lon.sin())
            } else {
                seamoon_core::moon_city::moon_sites()[0].dir
            };
            self.enqueue(!sim.on_moon, base);
        }
        let t0 = js_sys::Date::now();
        while ruins::may_look() && js_sys::Date::now() - t0 < SLICE_MS {
            let Some(&id) = self.queue.front() else { return };
            let Some(r) = ruins::find(id, 1) else { continue };
            self.queue.pop_front();
            if let Some(r) = r {
                self.list(&r);
            }
        }
    }

    pub fn nearest_new(&mut self, sim: &FlightSim, found: &HashSet<RuinId>) -> Option<RuinId> {
        let find = |f: &Self| {
            let far = |r: &Rc<Ruin>| r.center_abs(sim.moon_center).dist(sim.cam_abs);
            f.known.iter().filter(|r| !found.contains(&r.id)).min_by(|a, b| far(a).total_cmp(&far(b))).map(|r| r.id)
        };
        for _ in 0..40 {
            if let Some(id) = find(self) {
                return Some(id);
            }
            self.explore(sim);
        }
        None
    }
}
