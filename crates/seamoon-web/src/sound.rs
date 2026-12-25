//! What there is to hear around the player, for the page to turn into sound (`web/sound`).

use seamoon_core::cabin::RideId;
use seamoon_core::flight::{FlightMode, FlightSim};
use seamoon_core::living_city::ActorKind;
use seamoon_core::math::DVec3;
use seamoon_core::seaside::sites_of;
use seamoon_core::structures::{all_structures, StructureKind};
use seamoon_core::terrain::{terrain_height, R_EARTH};

use crate::renderer::WebGlRenderer;

const FAR: f32 = 1e9;
/// Numbers before the lists, as in `web/sound/state.ts`.
const HEAD: usize = 60;
/// Rings around the player on which the sea is looked for.
const RINGS: [f64; 5] = [12.0, 35.0, 80.0, 170.0, 340.0];

/// What does not change from one moment to the next.
#[derive(Default)]
pub struct Ears {
    at: DVec3,
    known: bool,
    /// Way to the nearest sea and its share of the country around.
    sea: (f64, DVec3, f64),
    /// Trains a moment ago, for their speed.
    trains: Vec<(RideId, DVec3)>,
    time: f64,
}

impl Ears {
    /// Distance to the nearest shore, the way there, and how much of the surroundings is sea.
    fn shore(&mut self, p: DVec3, agl: f64) -> (f64, DVec3, f64) {
        if self.known && self.at.dist(p) < 6.0 + agl * 0.06 {
            return self.sea;
        }
        (self.at, self.known) = (p, true);
        let up = p.normalize();
        let (e, n) = seamoon_core::settlement::hub_frame(up);
        let wet = |d: DVec3| terrain_height(d.x, d.y, d.z, 20.0) < 0.0;
        let mut best = (1e9, DVec3::ZERO);
        let (mut sum, mut to) = (0.0, DVec3::ZERO);
        let here = wet(up);
        for (i, r) in RINGS.iter().enumerate() {
            for k in 0..8 {
                let a = (k as f64 + 0.5 * (i % 2) as f64) * std::f64::consts::FRAC_PI_4;
                let way = e.scale(a.cos()).add(n.scale(a.sin()));
                let w = wet(up.add(way.scale(r / R_EARTH)).normalize());
                if w {
                    sum += 1.0;
                    to = to.add(way.scale(1.0 / r));
                }
                // From the water the shore is what can be heard
                if w != here && *r < best.0 {
                    best = (*r, way);
                }
            }
        }
        let to = if here || to.len() < 1e-6 { DVec3::ZERO } else { to.normalize() };
        self.sea = (best.0, to, sum / (RINGS.len() * 8) as f64);
        self.sea
    }

    /// `HEAD` numbers, then cars `[id, distance, pan, speed, kind]`, trains `[id, distance, pan, speed, doors]` and
    /// animals `[kind, distance, pan]`, each list led by its length. Pan is -1 left to 1 right.
    pub fn listen(&mut self, sim: &FlightSim, r: &WebGlRenderer) -> Vec<f32> {
        let me = sim.player_pos();
        let right = sim.cam_right();
        let pan = |p: DVec3| {
            let d = p.sub(me);
            (d.dot(right) / d.len().max(3.0)) as f32
        };
        let heard = |p: DVec3| (p.dist(me) as f32, pan(p));
        let mut o = vec![0.0f32; HEAD];
        let earth = !sim.on_moon && sim.altitude_m < 30_000.0;
        let up = sim.local_up();
        o[0] = sim.mode as u8 as f32;
        o[1] = sim.on_moon as u8 as f32;
        o[2] = sim.cur_speed_mps as f32;
        o[3] = sim.altitude_m as f32;
        o[4] = sim.agl_m as f32;
        o[5] = sim.sun_dir().dot(up) as f32;
        o[6] = -1.0;
        for i in [13, 21, 23, 59] {
            o[i] = -1.0;
        }
        for i in [18, 20, 28, 52, 55, 58] {
            o[i] = FAR;
        }
        let (mut cars, mut trains, mut beasts) = (Vec::new(), Vec::new(), Vec::new());
        if earth {
            let n = &r.nature;
            if let Some(b) = n.biome() {
                o[6] = b as u8 as f32;
            }
            for k in 0..4 {
                o[7 + k] = n.strength()[k] as f32;
            }
            o[11] = n.sky[2];
            if let Some((d, p)) = r.spray().iter().map(|p| heard(*p)).min_by(|a, b| a.0.total_cmp(&b.0)) {
                (o[18], o[19]) = (d, p);
            }
            if let Some(v) = n.volcano() {
                o[20] = (v.dist(up) * R_EARTH) as f32;
            }
            if sim.agl_m < 1_500.0 {
                let (d, way, share) = self.shore(me, sim.agl_m);
                o[15] = d as f32;
                o[16] = way.dot(right) as f32;
                o[53] = share as f32;
                o[17] = n.fresh_water() as f32;
            }
        }
        // Towns
        let lives = &r.towns.lives;
        if let Some(t) = lives.here(sim.cam_abs).filter(|_| earth) {
            let d = t.hub.dir.dist(up) * R_EARTH;
            o[21] = t.hub.tier as u8 as f32;
            o[22] = (1.0 - d / t.hub.radius.max(1.0)) as f32;
            o[23] = t.hub.culture() as u8 as f32;
            o[24] = t.day_hour() as f32;
            let (e, no) = (t.hub.east, t.hub.north);
            if let Some((d, k, p)) = sites_of(&t.hub)
                .iter()
                .map(|s| {
                    let p = seamoon_core::road_net::tangent_to_dir(t.hub.dir, e, no, s.x, s.z).scale(me.len());
                    (p.dist(me) as f32, s.kind as u8 as f32, pan(p))
                })
                .min_by(|a, b| a.0.total_cmp(&b.0))
            {
                (o[58], o[59], o[57]) = (d, k, p);
            }
        }
        if earth && sim.agl_m < 400.0 {
            let (folk, traffic, list) = lives.heard(me);
            (o[25], o[26]) = (folk as f32, traffic as f32);
            for (id, p, v, kind) in list {
                let (d, p) = heard(p);
                cars.extend([id as f32, d, p, v as f32, kind as u8 as f32]);
            }
            if let Some((what, folk)) = lives.room_at(me) {
                (o[13], o[14]) = (what as u8 as f32, folk as f32);
            }
            // Trains, and the bells of the level crossings they come near to
            let dt = sim.sim_time - self.time;
            let now = r.trains_near(me, 700.0, sim.sim_time);
            let mut ends: Vec<(u64, f32, f32, f32, f32)> = Vec::new();
            for c in &now {
                let RideId::Train { line, .. } = c.id else { continue };
                let v = self.trains.iter().find(|t| t.0 == c.id && dt > 1e-3).map_or(0.0, |t| (t.1.dist(c.pos) / dt).min(60.0)) as f32;
                let (d, p) = heard(c.pos);
                match ends.iter_mut().find(|e| e.0 == line) {
                    Some(e) if e.1 <= d => {}
                    Some(e) => *e = (line, d, p, v, c.open as f32),
                    None => ends.push((line, d, p, v, c.open as f32)),
                }
            }
            ends.sort_by(|a, b| a.1.total_cmp(&b.1));
            for e in ends.iter().take(2) {
                trains.extend([(e.0 % 65_536) as f32, e.1, e.2, e.3, e.4]);
            }
            if let Some(x) = r.level_crossings(me).into_iter().min_by(|a, b| a.dist(me).total_cmp(&b.dist(me))) {
                let (d, p) = heard(x);
                (o[52], o[12]) = (d, p);
                o[54] = now.iter().any(|c| c.pos.dist(x) < 150.0) as u8 as f32;
            }
            self.trains = now.iter().map(|c| (c.id, c.pos)).collect();
            if let Some((p, open)) = r.door_near(me) {
                let (d, p) = heard(p);
                (o[55], o[56], o[51]) = (d, p, open);
            }
            for (b, p) in r.wild.heard(me) {
                let (d, p) = heard(p);
                beasts.extend([b as u8 as f32, d, p]);
            }
        } else {
            self.trains.clear();
        }
        self.time = sim.sim_time;
        // Stations and cities on the Moon
        let (i, c, d) = sim.nearest_structure();
        let s = &all_structures()[i];
        o[28] = (d - s.radius) as f32;
        o[29] = match s.kind { StructureKind::Terminal => 0.0, StructureKind::Station => 1.0, StructureKind::MoonCity | StructureKind::Ruin => 2.0, StructureKind::Spaceport => 3.0 };
        o[30] = pan(c);
        // On foot
        let w = &sim.walker;
        if sim.mode == FlightMode::Walk {
            o[31] = w.vel.len() as f32;
            o[32] = w.grounded as u8 as f32;
            o[33] = w.swimming as u8 as f32;
            o[34] = if o[28] < 0.0 { 3.0 } else if o[13] >= 0.0 { 2.0 } else if !sim.on_moon && r.query_earth_foothold(w.pos_abs, w.alt).is_road { 1.0 } else { 0.0 };
            o[35] = w.stride as f32;
            o[27] = match sim.ride.map(|r| (r.kind, r.speed)) {
                None => 0.0,
                Some((ActorKind::TrainCar, _)) => 3.0,
                Some((ActorKind::Bus | ActorKind::Truck, _)) => 2.0,
                Some(_) => 1.0,
            };
            if let Some(r) = sim.ride {
                o[31] = r.speed as f32;
            }
        }
        // The vehicle
        match sim.mode {
            FlightMode::Buggy => {
                let v = &sim.vehicle;
                let slip = (v.drift_deg.abs() as f32 / 25.0).max(v.wheel_slip.abs() as f32).min(1.0);
                for (k, x) in [v.throttle as f32, v.rpm as f32, v.gear as f32, slip, v.grounded as u8 as f32, v.turbo as u8 as f32, (v.on_road || v.on_bridge) as u8 as f32, v.susp_vel as f32].into_iter().enumerate() {
                    o[36 + k] = x;
                }
            }
            FlightMode::Cruise => {
                let a = &sim.aero;
                o[36] = a.throttle as f32;
                o[40] = a.on_ground as u8 as f32;
                o[41] = a.afterburner as u8 as f32;
                o[50] = a.is_stalling as u8 as f32;
                o[2] = a.airspeed_mps as f32;
            }
            FlightMode::Ship | FlightMode::Sub | FlightMode::Space => {
                let h = &sim.hull;
                o[36] = if sim.mode == FlightMode::Space { h.lever as f32 } else { h.speed_mps as f32 / 16.0 };
                o[40] = h.grounded as u8 as f32;
                o[41] = h.boost as u8 as f32;
                o[45] = h.legs as f32;
                o[48] = h.above as f32;
                o[49] = h.afloat as u8 as f32;
            }
            _ => {}
        }
        o[46] = sim.changing_shape() as u8 as f32;
        o[47] = sim.parked.iter().filter(|p| p.on_moon == sim.on_moon && p.pos(sim.moon_center).dist(me) < 30.0).map(|p| p.door as f32).fold(0.0, f32::max);
        o[44] = sim.boarding().is_some() as u8 as f32;
        for (list, n) in [(cars, 5), (trains, 5), (beasts, 3)] {
            o.push((list.len() / n) as f32);
            o.extend(list);
        }
        o
    }
}
