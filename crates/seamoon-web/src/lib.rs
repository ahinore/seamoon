//! Seamoon WASM Entrypoint (Rust + Raw WebGL2, ZERO Three.js!).

mod atmosphere;
mod dust;
mod falls;
mod gpu_river;
mod gpu_stars;
mod gpu_tread;
mod finds;
mod gl_utils;
mod gpu_items;
mod gpu_scatter;
mod gpu_splats;
mod gpu_sea;
mod gpu_space;
mod gpu_structures;
mod gpu_tiles;
mod cloud_shaders;
mod gpu_clouds;
mod gpu_trees;
mod gpu_wild;
mod gpu_people;
mod gpu_creatures;
mod creature_shaders;
mod critter_shaders;
mod figure_shaders;
mod grass;
mod grass_far;
mod materials;
mod nature;
mod jobs;
mod renderer;
mod shaders;
mod shadows;
mod sound;
mod splat_models;
mod town_shaders;
mod towns;
mod tree_impostors;

use seamoon_core::bodies::bodies;
use seamoon_core::satellites::{num_named, satellites};
use seamoon_core::cabin::{Carrier, Ride};
use seamoon_core::living_city::ActorKind;
use seamoon_core::flight::{FlightMode, FlightSim, InputState};
use seamoon_core::math::DVec3;
use seamoon_core::moon::R_MOON;
use seamoon_core::road_net::SurfaceHit;
use seamoon_core::settlement::{discover_radar_towns_within, nearest_city, settlement_by_number, Atlas, CityHubInfo};
use seamoon_core::scatter::{sample_moon_map_rgba, SurfaceMap};
use seamoon_core::hop::Goal;
use seamoon_core::sights::{REALMS, SIGHTS};
use seamoon_core::structures::{all_structures, StructureKind};
use seamoon_core::terrain::{terrain_height, R_EARTH};
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;
use web_sys::{HtmlCanvasElement, WebGl2RenderingContext as GL};

use crate::renderer::{RenderStats, WebGlRenderer};
use crate::finds::Finds;

#[wasm_bindgen]
pub struct SeamoonEngine {
    sim: FlightSim,
    renderer: WebGlRenderer,
    input: InputState,
    last_stats: RenderStats,
    last_sim_ms: f32,
    last_rest_ms: f32,
    fps_ema: f32,
    /// Settlements on the radar, in the order of the last `radar_towns`.
    radar: Vec<CityHubInfo>,
    /// The small map being painted.
    map: Option<SurfaceMap>,
    last_structure: usize,
    /// City centres already toured with `goto_next_city`, oldest first.
    visited_cities: Vec<DVec3>,
    /// Known towns of the globe, once the list has been opened.
    atlas: Option<Atlas>,
    ears: sound::Ears,
    /// Ruins known so far, and those the player has been to.
    finds: Finds,
    /// Frames left to find a ruin the player wants to fly to.
    ruin_wanted: u16,
}

/// Up here nobody needs to know yet what is on the ground.
const NEAR_GROUND_M: f64 = 900.0;
/// How close a car must be to get in.
const REACH_M: f64 = 1.6;
const TRAIN_REACH_M: f64 = 3.5;

/// Towns with the plain walls of before, for engines made from now on.
#[wasm_bindgen]
pub fn plain_towns() {
    town_shaders::keep_old();
    seamoon_core::roofs::keep_stepped();
    seamoon_core::room_shapes::set_plain(true);
}

#[wasm_bindgen]
impl SeamoonEngine {
    #[wasm_bindgen(constructor)]
    pub fn new(canvas: HtmlCanvasElement, mobile: bool, force_forward_z: bool) -> Result<SeamoonEngine, JsValue> {
        // Surface the real panic message instead of an opaque "unreachable"
        std::panic::set_hook(Box::new(|info| web_sys::console::error_1(&info.to_string().into())));
        let opts = js_sys::Object::new();
        let _ = js_sys::Reflect::set(&opts, &"antialias".into(), &JsValue::FALSE);
        let _ = js_sys::Reflect::set(&opts, &"alpha".into(), &JsValue::FALSE);
        let _ = js_sys::Reflect::set(&opts, &"depth".into(), &JsValue::FALSE);
        let _ = js_sys::Reflect::set(&opts, &"stencil".into(), &JsValue::FALSE);
        let _ = js_sys::Reflect::set(&opts, &"powerPreference".into(), &"high-performance".into());

        let gl = canvas
            .get_context_with_context_options("webgl2", &opts)?
            .ok_or_else(|| JsValue::from_str("WebGL2 is not supported on this device/browser"))?
            // Not checked: `web/gpu/gl.ts` may have put its own in place, which answers the same calls with WebGPU
            .unchecked_into::<GL>();

        let w = canvas.width().max(1) as i32;
        let h = canvas.height().max(1) as i32;
        let renderer = WebGlRenderer::new(gl, w, h, mobile, force_forward_z)
            .map_err(|e| JsValue::from_str(&e))?;

        let mut sim = FlightSim::new();
        sim.sea.simple = renderer.sea.waves.is_none();
        sim.aspect = w as f64 / h as f64;
        let last_stats = RenderStats {
            goal_ready: true,
            earth_tiles: 0,
            earth_tris: 0,
            earth_max_lvl: 0,
            earth_resident: 0,
            earth_evicted: 0,
            sea_tiles: 0,
            sea_tris: 0,
            moon_tiles: 0,
            tree_inst: 0,
            bldg_inst: 0,
            draw_calls: 0,
            reversed_z: renderer.reversed_z,
            r11f_hdr: renderer.caps.r11f_renderable,
            build_ms: 0.0,
            atmo_ms: 0.0,
            accept_ms: 0.0,
            earth_lod_ms: 0.0,
            sea_lod_ms: 0.0,
            moon_lod_ms: 0.0,
            scatter_ms: 0.0,
            draw_ms: 0.0,
            earth_built: 0,
            sea_built: 0,
            moon_built: 0,
            scatter_built: 0,
        };

        Ok(SeamoonEngine {
            sim,
            renderer,
            input: InputState::default(),
            last_stats,
            last_sim_ms: 0.0,
            last_rest_ms: 0.0,
            fps_ema: 60.0,
            radar: Vec::new(),
            map: None,
            last_structure: all_structures().len() - 1,
            visited_cities: Vec::new(),
            atlas: None,
            ears: sound::Ears::default(),
            finds: Finds::default(),
            ruin_wanted: 0,
        })
    }

    pub fn resize(&mut self, width: i32, height: i32) -> Result<(), JsValue> {
        self.sim.aspect = width as f64 / height.max(1) as f64;
        self.renderer.resize(width, height).map_err(|e| JsValue::from_str(&e))
    }

    /// Workers are up (or gone): build terrain and cities off the main thread, or fall back to doing it here.
    pub fn set_async_builds(&mut self, on: bool, builders: usize) {
        self.renderer.jobs.set_async(on, builders);
    }

    /// Jobs to post to the workers, flattened as `[kind, face, level, ix, iy, res]*`.
    pub fn take_jobs(&mut self) -> Vec<u32> {
        self.renderer.jobs.take_outbox()
    }

    pub fn deliver_job(&mut self, job: &[u32], bytes: Vec<u8>) {
        self.renderer.jobs.deliver(job, bytes);
    }

    pub fn set_move_input(
        &mut self,
        forward: f64,
        strafe: f64,
        vertical: f64,
        roll: f64,
        boost: bool,
        handbrake: bool,
    ) {
        self.input.forward = forward;
        self.input.strafe = strafe;
        self.input.vertical = vertical;
        self.input.roll_in = roll;
        self.input.boost = boost;
        self.input.handbrake = handbrake;
    }

    pub fn toggle_auto_level(&mut self) -> bool {
        self.sim.auto_level = !self.sim.auto_level;
        self.sim.auto_level
    }

    pub fn auto_level_enabled(&self) -> bool {
        self.sim.auto_level
    }

    pub fn auto_level_active(&self) -> bool {
        self.sim.is_auto_level_active()
    }

    pub fn add_look(&mut self, dx: f64, dy: f64) {
        self.input.look_dx += dx;
        self.input.look_dy += dy;
    }

    pub fn adjust_speed_mult(&mut self, factor: f64) {
        self.sim.speed_mult = (self.sim.speed_mult * factor).clamp(0.1, 100.0);
    }

    pub fn set_sun_elev(&mut self, deg: f64) {
        self.sim.set_local_sun_elev(deg);
    }

    /// 0 morning, 1 noon, 2 evening, 3 night.
    pub fn set_day_part(&mut self, i: usize) {
        let (azimuth, elev) = [(120.0, 14.0), (165.0, 56.0), (265.0, 7.5), (300.0, -14.0)][i % 4];
        self.sim.sun_azimuth_deg = azimuth;
        self.set_sun_elev(elev);
        self.renderer.towns.lives.towns.clear();
    }

    pub fn cycle_sun_time(&mut self) {
        self.sim.cycle_sun_time();
        // A new hour for the towns as well
        self.renderer.towns.lives.towns.clear();
    }

    /// Go over to another mode: get in or out of a vehicle, call one, change its shape, or let go of everything.
    pub fn go(&mut self, mode: u8) {
        self.ruin_wanted = 0;
        use FlightMode::*;
        let Some(want) = [Free, Walk, Buggy, Cruise, Ship, Sub, Space].into_iter().find(|m| *m as u8 == mode) else { return };
        self.near_player(|sim, r| {
            let mc = sim.moon_center;
            sim.request(want, &|p, alt| Self::ground(r, p, alt, want == Walk, mc), &|p, alt, rad, br| Self::blocked(r, p, alt, rad, br));
        });
    }

    /// Run `f` with the country around the player at hand; on the Moon it is made up as one goes.
    fn near_player(&mut self, f: impl Fn(&mut FlightSim, Option<&WebGlRenderer>)) {
        if self.sim.on_moon {
            return f(&mut self.sim, None);
        }
        self.renderer.ensure_local_collider_cells(self.sim.player_pos(), DVec3::ZERO, self.sim.agl_m < NEAR_GROUND_M);
        f(&mut self.sim, Some(&self.renderer));
    }

    fn ground(r: Option<&WebGlRenderer>, p: DVec3, alt: f64, on_foot: bool, moon_center: DVec3) -> SurfaceHit {
        match r {
            Some(r) if on_foot => r.query_earth_foothold(p, alt),
            Some(r) => r.query_earth_surface(p, alt),
            None => FlightSim::default_surface_hit(p, true, moon_center),
        }
    }

    fn blocked(r: Option<&WebGlRenderer>, p: DVec3, alt: f64, rad: f64, on_bridge: bool) -> Option<(DVec3, DVec3)> {
        let r = r?;
        r.resolve_earth_obstacles(p, alt, rad, on_bridge).or_else(|| r.wild.push_out(p, rad))
    }

    /// Something the player should know now, or nothing.
    pub fn notice(&self) -> String {
        self.sim.notice().into()
    }

    /// Is the player just getting in or out?
    pub fn boarding(&self) -> bool {
        self.sim.boarding().is_some()
    }

    pub fn toggle_third_person(&mut self) -> bool {
        self.sim.toggle_third_person()
    }

    pub fn third_person(&self) -> bool {
        self.sim.third_person
    }

    /// How far behind the craft the camera follows; 1 is the usual distance for the shape of the screen.
    pub fn cam_zoom(&self) -> f64 {
        self.sim.cam_zoom
    }

    pub fn set_cam_zoom(&mut self, k: f64) {
        if k.is_finite() {
            self.sim.cam_zoom = k.clamp(0.55, 5.0);
        }
    }

    pub fn toggle_voyage(&mut self) -> bool {
        self.sim.toggle_mode(FlightMode::Voyage);
        self.sim.mode == FlightMode::Voyage
    }

    pub fn toggle_clouds(&mut self) -> bool {
        self.renderer.clouds_enabled = !self.renderer.clouds_enabled;
        self.renderer.clouds_enabled
    }

    pub fn cycle_quality(&mut self) -> u8 {
        let next = (self.renderer.quality + 1) % 3;
        self.renderer.set_quality(next);
        next
    }

    pub fn set_quality(&mut self, q: u8) {
        self.renderer.set_quality(q);
    }

    /// How much a phone leaves out at the fast setting: 0 nothing more, 1 as it starts, 2 where that is still slow.
    pub fn set_ease(&mut self, n: u8) {
        self.renderer.set_ease(n);
    }

    /// The sea as it was before the waves were worked out from the wind, to compare and for weak cards.
    pub fn simple_sea(&mut self) -> Result<(), JsValue> {
        self.sim.sea.simple = true;
        self.renderer.simple_sea().map_err(|e| JsValue::from_str(&e))
    }

    /// Rivers, falls and beaches without the water worked out around the eye, to compare and for weak cards.
    pub fn simple_rivers(&mut self) { self.renderer.simple_rivers(); }
    /// The scattered stars of old instead of the Milky Way.
    pub fn simple_stars(&mut self) { self.renderer.stars.off = true; }

    /// Trees as they were before they grew, to compare.
    pub fn without_splats(&mut self) { self.renderer.without_splats(); }
    pub fn simple_trees(&mut self) -> Result<(), JsValue> { self.renderer.simple_trees().map_err(|e| JsValue::from_str(&e)) }

    /// Clouds made of noise, as they were before air was simulated.
    pub fn simple_clouds(&mut self) -> Result<(), JsValue> { self.renderer.simple_clouds().map_err(|e| JsValue::from_str(&e)) }

    /// Light in clouds by the quick sum instead of the network.
    pub fn near_grass(&mut self) { self.renderer.no_far_grass = true; }
    pub fn plain_clouds(&mut self) { self.renderer.plain_clouds = true; }

    /// People made of boxes, as they were before they had bodies.
    pub fn simple_people(&mut self) { self.renderer.scatter.people = None; }

    /// Animals of tubes and balls, as they were before they had bones.
    pub fn simple_beasts(&mut self) { self.renderer.wild.creatures = None; }

    /// Plants and rocks of few corners also from close by.
    pub fn simple_plants(&mut self) { self.renderer.wild.plain = true; }

    /// Line up people, or animals `beasts..beasts + n`, `dist` metres ahead to judge the models by. `pose` as in `personPose`,
    /// 7 for one of each; `turn` 0 to see them from the front, 1 from the side, 2 from behind; `lift` metres above the ground.
    pub fn parade(&mut self, people: u32, beasts: i32, n: u32, dist: f64, seed: u32, pose: f32, turn: f64, lift: Option<f64>) {
        let (up, f) = (self.sim.local_up(), self.sim.cam_fwd());
        let ahead = f.sub(up.scale(f.dot(up))).normalize();
        let beasts = if beasts < 0 { 0..0 } else { beasts as usize..beasts as usize + n as usize };
        self.renderer.scatter.parade = Some(crate::gpu_scatter::Parade { middle: self.sim.cam_abs.add(ahead.scale(dist)), up, ahead, people, beasts, seed, pose, turn, lift: lift.unwrap_or(0.0) });
    }

    /// Stand inside the `k`-th building of those one can enter, counted from the nearest, on storey `floor`: to judge the rooms by.
    pub fn visit(&mut self, k: usize, floor: usize) -> String {
        let Some((p, look, what)) = self.renderer.scatter.hero_buildings.room(self.sim.cam_abs, k, floor) else { return String::new() };
        let renderer = &self.renderer;
        self.sim.appear_at(p, look, &|p, alt| renderer.query_earth_foothold(p, alt));
        what
    }

    /// Kind, latitude, longitude and height above the sea of the nearest of each kind of animal, and its size, to look them up.
    pub fn herds(&self) -> Vec<f64> {
        self.renderer.wild.nearest(self.sim.cam_abs).iter().flat_map(|(k, p, size)| {
            let d = p.normalize();
            [*k as u8 as f64, d.y.asin().to_degrees(), d.z.atan2(d.x).to_degrees(), p.len() - R_EARTH, *size]
        }).collect()
    }

    pub fn on_moon(&self) -> bool {
        self.sim.on_moon
    }

    pub fn mode_id(&self) -> u8 {
        self.sim.mode as u8
    }

    pub fn clouds_enabled(&self) -> bool {
        self.renderer.clouds_enabled
    }

    pub fn teleport_earth(&mut self, lat_deg: f64, lon_deg: f64, alt_m: f64, hdg_deg: f64, pitch_deg: f64) {
        self.sim.teleport_earth(lat_deg, lon_deg, alt_m, hdg_deg, pitch_deg);
    }

    pub fn teleport_moon(&mut self, lat_deg: f64, lon_deg: f64, agl_m: f64, hdg_deg: f64, pitch_deg: f64) {
        self.sim.teleport_moon(lat_deg, lon_deg, agl_m, hdg_deg, pitch_deg);
    }

    pub fn spawn_moon(&mut self) {
        self.sim.spawn_moon_looking_at_earth();
    }

    /// Fly to the next station (`moon_city = false`) or lunar city.
    pub fn fly_to_next_structure(&mut self, moon_city: bool) {
        let list = all_structures();
        let here = self.last_structure;
        let next = (1..=list.len())
            .map(|k| (here + k) % list.len())
            .find(|&i| !list[i].afloat() == moon_city && list[i].region() != 4)
            .unwrap_or(0);
        self.fly_to_place(next);
    }

    /// Rise and fly to a city on the Moon or a station, by its number.
    pub fn fly_to_place(&mut self, i: usize) -> bool {
        let n = all_structures().len();
        if i >= n {
            let body = i - n < bodies().len() + num_named();
            if body {
                self.sim.travel(Goal::Body(i - n));
            }
            return body;
        }
        self.last_structure = i;
        self.sim.travel(Goal::Site(i));
        true
    }

    /// Cities on the Moon, stations, and after them the asteroids and comets: `[number, region, population, distance_km]*`,
    /// region 0 being the Moon itself, 5 the belt, 6 the comets and 7 the satellites.
    pub fn places(&self) -> Vec<f64> {
        let list = all_structures().iter().enumerate();
        let small = bodies().iter().enumerate().map(|(i, b)| [(all_structures().len() + i) as f64, 5.0 + b.is_comet() as u8 as f64, 0.0, b.pos.dist(self.sim.cam_abs) * 1e-3]);
        let after = all_structures().len() + bodies().len();
        let made = satellites()[..num_named()].iter().enumerate().map(|(i, s)| [(after + i) as f64, 7.0, 0.0, s.center.dist(self.sim.cam_abs) * 1e-3]);
        list.flat_map(|(i, s)| [i as f64, s.region() as f64, s.population() as f64, s.center_abs(self.sim.moon_center).dist(self.sim.cam_abs) * 1e-3]).chain(small.flatten()).chain(made.flatten()).collect()
    }

    /// Natural wonders: `[number, realm, distance_km]*`.
    pub fn sights(&self) -> Vec<f64> {
        SIGHTS.iter().enumerate().flat_map(|(i, s)| [i as f64, s.realm as f64, s.dir().scale(R_EARTH + terrain_height(s.dir().x, s.dir().y, s.dir().z, 0.0) + s.high).dist(self.sim.cam_abs) * 1e-3]).collect()
    }

    /// `name|kind|realm` of one of them.
    pub fn sight_name(&self, i: usize) -> String {
        SIGHTS.get(i).map_or(String::new(), |s| format!("{}|{}|{}", s.name, s.what, REALMS[s.realm]))
    }

    pub fn fly_to_sight(&mut self, i: usize) -> bool {
        if i < SIGHTS.len() {
            self.sim.travel(Goal::Sight(i));
        }
        i < SIGHTS.len()
    }

    /// Look for more ruins, those on record first. Costs a few milliseconds.
    pub fn explore_ruins(&mut self) {
        self.finds.explore(&self.sim);
    }

    /// Ruins known: `[number, on the Moon, found, distance_km]*`.
    pub fn ruins(&self) -> Vec<f64> {
        let (mc, found) = (self.sim.moon_center, &self.renderer.structures.found);
        self.finds.known.iter().enumerate().flat_map(|(i, r)| [i as f64, r.id.moon as u8 as f64, found.contains(&r.id) as u8 as f64, r.center_abs(mc).dist(self.sim.cam_abs) * 1e-3]).collect()
    }

    /// `name|kind|story` of one of them.
    pub fn ruin_name(&self, i: usize) -> String {
        self.finds.known.get(i).map_or(String::new(), |r| {
            format!("{}|{}{}|{}", r.name(), if r.sunken { "海に沈んだ" } else { "" }, r.relic.label(), r.relic.about())
        })
    }

    pub fn fly_to_ruin(&mut self, i: usize) -> bool {
        let Some(id) = self.finds.known.get(i).map(|r| r.id) else { return false };
        self.sim.travel(Goal::Ruin(id));
        true
    }

    /// To the nearest one not found yet, as soon as one is known.
    pub fn fly_to_next_ruin(&mut self) -> bool {
        self.ruin_wanted = 900;
        self.seek_ruin()
    }

    fn seek_ruin(&mut self) -> bool {
        let Some(id) = self.finds.nearest_new(&self.sim, &self.renderer.structures.found) else { return false };
        self.ruin_wanted = 0;
        self.sim.travel(Goal::Ruin(id));
        true
    }

    /// `name|story` of a ruin the player has just come to, once.
    pub fn take_find(&mut self) -> String {
        self.finds.news.take().map_or(String::new(), |r| format!("{}|{}", r.name(), r.relic.about()))
    }

    /// What to keep for the next visit, and to give back then.
    pub fn found_ruins(&self) -> String {
        let mut v: Vec<String> = self.renderer.structures.found.iter().map(|r| r.to_string()).collect();
        v.sort();
        v.join(" ")
    }

    pub fn restore_ruins(&mut self, s: &str) {
        let ids: Vec<_> = s.split(' ').filter_map(|v| v.parse().ok()).collect();
        self.finds.recall(&ids);
        self.renderer.structures.found.extend(ids);
    }

    pub fn found_count(&self) -> usize {
        self.renderer.structures.found.len()
    }

    /// The nearest ruin nobody has been to, as `nearest_structure_marker`.
    pub fn ruin_marker(&self, aspect: f64) -> Vec<f64> {
        let s = &self.renderer.structures;
        let next = s.near.iter().find(|r| !s.found.contains(&r.0.id));
        let Some((r, d)) = next.filter(|_| !matches!(self.sim.mode, FlightMode::Hop | FlightMode::Voyage)) else { return vec![0.0; 4] };
        let top = r.center_abs(self.sim.moon_center).add(r.s.up.scale(r.s.flat * 0.5));
        let [x, y, z] = self.on_screen(top, aspect);
        let dived = !self.sim.on_moon && self.sim.altitude_m < -1.0 && !r.sunken;
        let vis = z > 0.0 && !dived && x.abs() < 0.97 && y.abs() < 0.95;
        vec![x * 0.5 + 0.5, 0.5 - y * 0.5, *d, vis as u8 as f64]
    }

    /// Ruins on the map: `[number, dx_km, dz_km, found]*`.
    pub fn map_ruins(&self, radius_m: f64) -> Vec<f64> {
        let rel = self.sim.cam_over();
        let up = rel.normalize();
        let east = if up.y.abs() < 0.96 { DVec3::Y } else { DVec3::X }.cross(up).normalize();
        let north = up.cross(east);
        let big = if self.sim.on_moon { R_MOON } else { R_EARTH };
        let found = &self.renderer.structures.found;
        self.finds.known.iter().enumerate()
            .filter(|(_, r)| r.id.moon == self.sim.on_moon && r.s.up.dist(up) * big < radius_m)
            .flat_map(|(i, r)| [i as f64, r.s.up.dot(east) * big * 1e-3, r.s.up.dot(north) * big * 1e-3, found.contains(&r.id) as u8 as f64])
            .collect()
    }

    pub fn weather(&self) -> u8 {
        self.renderer.nature.wish as u8
    }

    /// `name|type` of a place.
    pub fn place_name(&self, i: usize) -> String {
        let small = || i.checked_sub(all_structures().len()).map_or(String::new(), |k| {
            bodies().get(k).map(|b| format!("{}|{}", b.name, b.what)).or_else(|| satellites()[..num_named()].get(k - bodies().len()).map(|s| format!("{}|{}", s.name, s.kind.label()))).unwrap_or_default()
        });
        all_structures().get(i).map_or_else(small, |s| format!("{}|{}", s.label(), s.form.label()))
    }

    /// Jump to the `n`-th station or city.
    pub fn goto_nth_structure(&mut self, n: usize, moon_city: bool) -> String {
        let ids: Vec<usize> = (0..all_structures().len())
            .filter(|&i| !all_structures()[i].afloat() == moon_city && all_structures()[i].region() != 4)
            .collect();
        self.goto_structure(ids[n % ids.len()])
    }

    /// Jump to the closest neon city on Earth not toured yet. False if there is none.
    pub fn goto_next_city(&mut self) -> bool {
        let here = self.sim.cam_abs.normalize();
        let mut skip = self.visited_cities.clone();
        skip.push(here);
        let Some(c) = nearest_city(here, &skip).map(|h| h.dir) else { return false };
        self.visited_cities.push(c);
        if self.visited_cities.len() > 64 {
            self.visited_cities.remove(0);
        }
        self.sim.goto_city(c);
        true
    }

    /// Look for more cities around the globe. Returns the share of it that is known, 1 when done.
    pub fn explore_atlas(&mut self, budget: u32) -> f64 {
        let from = self.sim.cam_abs.normalize();
        let a = self.atlas.get_or_insert_with(|| Atlas::new(from));
        if a.explore(budget) { a.progress().min(0.999) } else { 1.0 }
    }

    /// Towns to fly to, nearest first: `[number, tier, population, distance_km]*`.
    pub fn atlas_towns(&mut self) -> Vec<f64> {
        let from = self.sim.cam_abs;
        let list = self.atlas.get_or_insert_with(|| Atlas::new(from.normalize())).list(from);
        list.iter().flat_map(|(h, d)| [h.number() as f64, h.tier as u8 as f64, h.population as f64, d * 1e-3]).collect()
    }

    pub fn town_name_of(&self, number: u32) -> String {
        settlement_by_number(number).map_or(String::new(), |h| h.name())
    }

    /// Rise into the sky and come down at a town.
    pub fn fly_to_town(&mut self, number: u32) -> bool {
        let Some(h) = settlement_by_number(number) else { return false };
        self.sim.travel(Goal::Town(h));
        true
    }

    /// The same to the closest city not toured yet.
    pub fn fly_to_next_city(&mut self) -> bool {
        let here = self.sim.cam_abs.normalize();
        let mut skip = self.visited_cities.clone();
        skip.push(here);
        let Some(h) = nearest_city(here, &skip) else { return false };
        self.visited_cities.push(h.dir);
        if self.visited_cities.len() > 64 {
            self.visited_cities.remove(0);
        }
        self.sim.travel(Goal::Town(h));
        true
    }

    /// Where the automatic flight is, or nothing.
    pub fn travel_label(&self) -> String {
        self.sim.hop_label().unwrap_or_else(|| self.sim.voyage_stage_label().into())
    }

    /// Did the last automatic flight reach its end?
    pub fn travel_arrived(&self) -> bool {
        self.sim.arrived
    }

    /// Weather asked for: 0 as it comes, 1 clear, 2 rain, 3 snow, 4 sandstorm, 5 mist.
    /// For tests: clouds neither drift nor change.
    pub fn hold_clouds(&mut self, on: bool) {
        self.renderer.hold_clouds(on);
    }

    pub fn set_weather(&mut self, k: u8) {
        use crate::nature::Wish::*;
        self.renderer.nature.wish = [Auto, Clear, Rain, Snow, Sand, Mist][k.min(5) as usize];
    }

    /// Notes on the country around, for tests.
    pub fn nature_label(&self) -> String {
        format!("{}; {}", self.renderer.nature.label(), self.renderer.wild.around())
    }

    pub fn stop_travel(&mut self) {
        if matches!(self.sim.mode, FlightMode::Hop | FlightMode::Voyage) {
            self.sim.set_mode(FlightMode::Free);
        }
    }

    fn goto_structure(&mut self, i: usize) -> String {
        self.last_structure = i;
        self.sim.goto_structure(i);
        all_structures()[i].label()
    }

    /// Name of the closest station or city.
    pub fn nearest_structure_label(&self) -> String {
        all_structures()[self.sim.nearest_structure().0].label()
    }

    /// Where a point of the world is on the screen, -1..1, and how far ahead.
    fn on_screen(&self, p: DVec3, aspect: f64) -> [f64; 3] {
        let rel = p.sub(self.sim.cam_abs);
        let z = rel.dot(self.sim.cam_fwd());
        let th = (crate::renderer::FOV_Y * 0.5).tan();
        [rel.dot(self.sim.cam_right()) / (z * th * aspect), rel.dot(self.sim.cam_up()) / (z * th), z]
    }

    /// Where to draw its marker: `[x, y, distance_m, visible]`, x / y in 0..1 of the screen.
    pub fn nearest_structure_marker(&self, aspect: f64) -> Vec<f64> {
        let (_, c, d) = self.sim.nearest_structure();
        let rel = c.sub(self.sim.cam_abs);
        let [x, y, z] = self.on_screen(c, aspect);
        // Hidden behind the globe we are orbiting?
        let blocked = [(DVec3::ZERO, R_EARTH), (self.sim.moon_center, R_MOON)].iter().any(|&(b, r)| {
            let to = b.sub(self.sim.cam_abs);
            let t = to.dot(rel) / d;
            t > 0.0 && t < d && to.sub(rel.scale(t / d)).len() < r
        });
        let dived = !self.sim.on_moon && self.sim.altitude_m < -1.0;
        let vis = z > 0.0 && !dived && x.abs() < 0.97 && y.abs() < 0.95 && !blocked;
        vec![x * 0.5 + 0.5, 0.5 - y * 0.5, d, vis as u8 as f64]
    }

    pub fn step_and_render(&mut self, dt_sec: f64) -> Result<(), JsValue> {
        let inst_fps = if dt_sec > 1e-4 { (1.0 / dt_sec).min(240.0) as f32 } else { 60.0 };
        self.fps_ema = self.fps_ema * 0.90 + inst_fps * 0.10;

        // Looking for ruins means getting to know the towns around: little by little, a phone every fifth frame
        {
            use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
            static FRAMES: AtomicU32 = AtomicU32::new(0);
            let n = FRAMES.fetch_add(1, Relaxed);
            seamoon_core::ruins::allow_steps(if !self.renderer.mobile { 6 } else { u32::from(n % 5 == 0) });
        }

        if self.ruin_wanted > 0 {
            self.ruin_wanted -= 1;
            self.seek_ruin();
        }

        let t_sim = js_sys::Date::now();
        if self.sim.mode.followed() && !self.sim.on_moon {
            let probe_pos = self.sim.player_pos();
            let on_foot = self.sim.mode == FlightMode::Walk;
            let need = if self.sim.mode == FlightMode::Buggy { true } else { self.sim.mode != FlightMode::Cruise && self.sim.agl_m < NEAR_GROUND_M };
            // Where the car will be in six seconds
            let way = self.sim.motion().filter(|_| self.sim.mode == FlightMode::Buggy).map_or(DVec3::ZERO, |m| m.1.scale(6.0));
            self.renderer.ensure_local_collider_cells(probe_pos, way, need);
            let on_bridge = self.sim.mode == FlightMode::Buggy && self.sim.vehicle.on_bridge;
            let renderer = &self.renderer;
            self.sim.step_with_surface(
                dt_sec,
                &self.input,
                &|p, alt| if on_foot { renderer.query_earth_foothold(p, alt) } else { renderer.query_earth_drive(p, alt, on_bridge) },
                &|p, alt, rad, on_br| renderer.resolve_earth_obstacles(p, alt, rad, on_br).or_else(|| renderer.wild.push_out(p, rad)),
            );
        } else if matches!(self.sim.mode, FlightMode::Walk | FlightMode::Buggy) {
            let mc = self.sim.moon_center;
            let (life, wild) = (&self.renderer.structures.life, &self.renderer.wild);
            self.sim.step_with_surface(
                dt_sec,
                &self.input,
                &|p, _| FlightSim::default_surface_hit(p, true, mc),
                &|p, _, rad, _| if (0.2..0.6).contains(&rad) { life.push_out(p, mc, rad) } else { None }.or_else(|| wild.push_out(p.sub(mc), rad)),
            );
        } else {
            self.sim.gale = self.renderer.nature.gale();
            self.sim.step(dt_sec, &self.input);
        }
        self.ride(dt_sec);
        self.input.look_dx = 0.0;
        self.input.look_dy = 0.0;
        self.last_sim_ms = (js_sys::Date::now() - t_sim) as f32;

        self.last_stats = self.renderer.render(&self.sim).map_err(|e| JsValue::from_str(&e))?;
        let t_rest = js_sys::Date::now();
        self.sim.set_hop_ready(self.last_stats.goal_ready);
        self.finds.watch(&self.sim, &mut self.renderer.structures);
        self.last_rest_ms = (js_sys::Date::now() - t_rest) as f32;
        Ok(())
    }

    /// Move with the vehicle the player is on, or get on a train through its open doors.
    fn ride(&mut self, dt: f64) {
        if self.sim.mode != FlightMode::Walk || self.sim.on_moon || self.sim.boarding().is_some() {
            self.sim.ride = None;
            return;
        }
        if let Some(r) = self.sim.ride {
            let c = self.renderer.carrier(&self.sim, r.id);
            let aboard = c.as_ref().is_some_and(|c| self.sim.ride_along(dt, &self.input, c));
            if !aboard {
                let renderer = &self.renderer;
                self.sim.get_off(c.as_ref(), &|p, alt| renderer.query_earth_foothold(p, alt));
            }
            return;
        }
        if self.sim.agl_m > 60.0 {
            return;
        }
        let wish = self.sim.walk_wish(&self.input);
        let (feet, look, pitch) = (self.sim.walker.pos_abs, self.sim.walker.heading, self.sim.walker.pitch);
        for c in self.renderer.trains_near(feet, 60.0, self.sim.sim_time) {
            if let Some(r) = Ride::step_in(&c, feet, wish, look, pitch) {
                self.sim.get_on(r, &c);
                return;
            }
            // Its sides are solid
            let l = c.local(feet);
            let side = 1.41 + seamoon_core::walker::BODY_R;
            if l[0].abs() < side && l[2].abs() < 5.7 && (-1.0..3.4).contains(&l[1]) {
                self.sim.walker.pos_abs = c.world([side.copysign(l[0]), l[1], l[2]]);
                return;
            }
        }
    }

    /// The nearest open door of a train within a few steps.
    fn train_door(&self) -> Option<(Carrier, (f64, f64))> {
        if self.sim.agl_m > 60.0 {
            return None;
        }
        let feet = self.sim.walker.pos_abs;
        let cars = self.renderer.trains_near(feet, 60.0, self.sim.sim_time);
        cars.into_iter()
            .filter_map(|c| Ride::door_near(&c, feet).map(|d| (d.0, c, d.1)))
            .filter(|d| d.0 < TRAIN_REACH_M)
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map(|d| (d.1, d.2))
    }

    /// What the ride button would do now, or nothing.
    pub fn ride_label(&self) -> String {
        if let Some(k) = self.sim.craft_near() {
            return format!("{}に乗る", k.title(self.sim.on_moon));
        }
        if self.sim.boarding().is_some() || self.sim.mode != FlightMode::Walk {
            return String::new();
        }
        let life = &self.renderer.structures.life;
        if let Some((site, b)) = life.ramp_near(self.sim.walker.pos_abs, self.sim.moon_center) {
            return format!("{}行きの船に乗る", all_structures()[seamoon_core::space_life::destination(site, b)].label());
        }
        if self.sim.ride.is_none() && life.lift_near(self.sim.walker.pos_abs, self.sim.moon_center).is_some() {
            return "エレベーターに乗る".into();
        }
        if let Some(g) = self.finds.gate(&self.sim, &self.renderer.structures) {
            return match (g.done, g.to) {
                (_, Some(_)) => "門をくぐる".into(),
                (false, None) => "門が共鳴しています…".into(),
                _ => "門は眠っています".into(),
            };
        }
        if self.sim.on_moon {
            return String::new();
        }
        if let Some(r) = &self.sim.ride {
            return r.action().map_or(String::new(), |a| a.0.into());
        }
        if self.train_door().is_some() {
            return "電車に乗る".into();
        }
        if self.renderer.towns.lives.lift_near(self.sim.walker.pos_abs).is_some() {
            return "エレベーターに乗る".into();
        }
        match self.renderer.towns.lives.vehicle_near(self.sim.walker.pos_abs, REACH_M).map(|c| c.kind) {
            Some(ActorKind::Bus) => "バスに乗る".into(),
            Some(ActorKind::Truck) => "トラックに乗る".into(),
            Some(_) => "車に乗る".into(),
            None => String::new(),
        }
    }

    /// The floors the lift in front of the player goes to, one per line, that of the player marked with `*`.
    pub fn lift_floors(&self) -> String {
        if self.sim.mode != FlightMode::Walk || self.sim.ride.is_some() || self.sim.craft_near().is_some() || self.boarding() {
            return String::new();
        }
        if let Some(f) = self.renderer.structures.life.lift_floors(self.sim.walker.pos_abs, self.sim.moon_center) {
            return f.join("\n");
        }
        if self.sim.on_moon {
            return String::new();
        }
        self.renderer.towns.lives.lift_near(self.sim.walker.pos_abs).map_or(String::new(), |l| l.floors.join("\n"))
    }

    pub fn lift_to(&mut self, floor: usize) {
        let (on_moon, mc) = (self.sim.on_moon, self.sim.moon_center);
        if let Some((p, look)) = self.renderer.structures.life.lift_exit(self.sim.walker.pos_abs, mc, floor) {
            return self.sim.appear_at(p, look, &|p, _| FlightSim::default_surface_hit(p, on_moon, mc));
        }
        let Some((p, look)) = self.renderer.towns.lives.lift_near(self.sim.walker.pos_abs).and_then(|l| self.renderer.towns.lives.lift_exit(&l, floor)) else { return };
        let renderer = &self.renderer;
        self.sim.appear_at(p, look, &|p, alt| renderer.query_earth_foothold(p, alt));
    }

    pub fn ride_button(&mut self) {
        if let Some(k) = self.sim.craft_near() {
            return self.sim.board(k);
        }
        if self.sim.boarding().is_some() || self.sim.mode != FlightMode::Walk {
            return;
        }
        if let Some((site, b)) = self.renderer.structures.life.ramp_near(self.sim.walker.pos_abs, self.sim.moon_center) {
            let goal = seamoon_core::space_life::destination(site, b);
            self.last_structure = goal;
            return self.sim.board_liner(goal, b);
        }
        if let Some(g) = self.finds.gate(&self.sim, &self.renderer.structures) {
            if let Some(to) = g.to {
                self.sim.travel(Goal::Ruin(to));
            }
            return;
        }
        if self.sim.on_moon {
            return;
        }
        if let Some(r) = self.sim.ride {
            match r.action() {
                Some((_, true)) => {
                    let c = self.renderer.carrier(&self.sim, r.id);
                    let renderer = &self.renderer;
                    self.sim.get_off(c.as_ref(), &|p, alt| renderer.query_earth_foothold(p, alt));
                }
                Some(_) => self.sim.ride.as_mut().unwrap().toggle_seat(),
                None => {}
            }
        } else if let Some((c, door)) = self.train_door() {
            self.sim.get_on(Ride::board(&c, door, self.sim.walker.pitch), &c);
        } else if self.renderer.towns.lives.lift_near(self.sim.walker.pos_abs).is_some() {
            // The page asks for the floor
        } else if let Some(c) = self.renderer.towns.lives.vehicle_near(self.sim.walker.pos_abs, REACH_M) {
            if let Some(r) = Ride::climb_in(&c, self.sim.walker.pitch) {
                self.sim.get_on(r, &c);
            }
        }
    }

    /// What there is to hear, as `web/sound/state.ts` reads it. A few times a second is enough.
    pub fn listen(&mut self) -> Vec<f32> {
        self.ears.listen(&self.sim, &self.renderer)
    }

    /// `[stride, landing speed]` of the walker, for every frame.
    pub fn gait(&self) -> Vec<f32> {
        let (w, h) = (&self.sim.walker, &self.sim.hull);
        vec![w.stride as f32, w.vel_up as f32, w.grounded as u8 as f32, h.splash as f32]
    }

    /// Compact per-frame profile numbers for local-only profiler:
    /// [simMs, atmoMs, earthLodMs, seaLodMs, moonLodMs, scatterMs, drawMs,
    ///  earthBuilt, seaBuilt, moonBuilt, scatterBuilt,
    ///  earthTiles, seaTiles, drawCalls, altM, modeId, acceptMs, finds and riding ms, latDeg, lonDeg]
    pub fn profile_frame(&self) -> Vec<f32> {
        let s = &self.last_stats;
        vec![
            self.last_sim_ms,
            s.atmo_ms,
            s.earth_lod_ms,
            s.sea_lod_ms,
            s.moon_lod_ms,
            s.scatter_ms,
            s.draw_ms,
            s.earth_built as f32,
            s.sea_built as f32,
            s.moon_built as f32,
            s.scatter_built as f32,
            s.earth_tiles as f32,
            s.sea_tiles as f32,
            s.draw_calls as f32,
            self.sim.altitude_m as f32,
            (self.sim.mode as u8) as f32,
            s.accept_ms,
            self.last_rest_ms,
            self.sim.cam_over().normalize().y.clamp(-1.0, 1.0).asin().to_degrees() as f32,
            self.sim.cam_over().z.atan2(self.sim.cam_over().x).to_degrees() as f32,
        ]
    }

    /// A `grid x grid` RGBA map of the surface, or nothing while it is not done: ask for the same again next frame.
    pub fn sample_surface_map(&mut self, radius_m: f64, grid: usize) -> Vec<u8> {
        if self.sim.on_moon {
            return sample_moon_map_rgba(self.sim.cam_over(), radius_m, grid);
        }
        if self.map.as_ref().is_none_or(|m| m.radius_m != radius_m || m.grid != grid) {
            self.map = Some(SurfaceMap::new(self.sim.cam_abs, radius_m, grid, &self.radar));
        }
        let room = if self.renderer.mobile { 3.0 } else { 6.0 };
        let (t0, map) = (js_sys::Date::now(), self.map.as_mut().unwrap());
        loop {
            if let Some(px) = map.step() {
                self.map = None;
                return px;
            }
            if js_sys::Date::now() - t0 >= room {
                return Vec::new();
            }
        }
    }

    /// Up to 14 settlements around the player, cities first, each by distance:
    /// `[number, dx_km, dz_km, dist_km, tier (0 village .. 3 metropolis), population, radius_km]*`.
    pub fn radar_towns(&mut self, radius_m: f64) -> Vec<f64> {
        if self.sim.on_moon {
            self.radar.clear();
            return Vec::new();
        }
        let towns = {
            let (budget, looks) = if self.renderer.mobile { (1, 16) } else { (6, u32::MAX) };
            discover_radar_towns_within(self.sim.cam_abs, radius_m, 14, budget, looks)
        };
        self.radar = towns.iter().map(|t| t.hub).collect();
        towns
            .iter()
            .flat_map(|t| [t.hub.number() as f64, t.dx_km as f64, t.dz_km as f64, t.dist_km as f64, t.hub.tier as u8 as f64, t.hub.population as f64, t.hub.radius * 1e-3])
            .collect()
    }

    /// Name of the `i`-th settlement of the last `radar_towns`.
    pub fn town_name(&self, i: usize) -> String {
        self.radar.get(i).map_or(String::new(), |h| h.name())
    }

    pub fn town_tier_label(&self, i: usize) -> String {
        self.radar.get(i).map_or("", |h| h.tier_label()).into()
    }

    /// Town maps on hand (`Towns::charts`), and the 512 x 512 RGBA picture of one of them, first row south.
    pub fn town_charts(&self) -> Vec<f64> {
        self.renderer.towns.charts(self.sim.cam_abs)
    }

    pub fn town_picture(&self, number: u32) -> Vec<u8> {
        self.renderer.towns.picture(number)
    }

    /// Life in the town around the player: `[town number, hour, simulated people, walking, driving, on trains,
    /// at home, at work]`, or nothing out in the country.
    pub fn town_life(&self) -> Vec<f64> {
        let Some(t) = self.renderer.towns.lives.here(self.sim.cam_abs) else { return Vec::new() };
        let c = t.census();
        let n = |v: usize| v as f64;
        vec![t.hub.number() as f64, t.day_hour(), n(c.residents), n(c.walking), n(c.driving), n(c.on_train), n(c.at_home), n(c.at_work)]
    }

    /// Compact navigation state for the 2D Surface / Space Map overlay:
    /// [latDeg, lonDeg, hdgDeg, altM, onMoon(0/1), moonX_Mm, moonZ_Mm, camX_Mm, camZ_Mm]
    pub fn nav_state(&self) -> Vec<f32> {
        let dir = self.sim.cam_over().normalize();
        let lat = dir.y.clamp(-1.0, 1.0).asin().to_degrees();
        let lon = dir.z.atan2(dir.x).to_degrees();

        let up = self.sim.local_up();
        let ref_a = if up.y.abs() < 0.96 { DVec3::Y } else { DVec3::X };
        let east = ref_a.cross(up).normalize();
        let north = up.cross(east).normalize();
        let fwd = self.sim.cam_fwd();
        let hdg = fwd.dot(east).atan2(fwd.dot(north)).to_degrees().rem_euclid(360.0);

        vec![
            lat as f32,
            lon as f32,
            hdg as f32,
            self.sim.altitude_m as f32,
            if self.sim.on_moon { 1.0 } else { 0.0 },
            (self.sim.moon_center.x * 1e-6) as f32,
            (self.sim.moon_center.z * 1e-6) as f32,
            (self.sim.cam_abs.x * 1e-6) as f32,
            (self.sim.cam_abs.z * 1e-6) as f32,
        ]
    }

    pub fn hud_summary(&self) -> String {
        let body = if self.sim.on_moon { "月面から" } else { "高度" };
        let alt = self.sim.altitude_m;
        let alt_str = if alt.abs() >= 1_000_000.0 {
            format!("{:.0} km", alt * 1e-3)
        } else if alt.abs() >= 10_000.0 {
            format!("{:.1} km", alt * 1e-3)
        } else {
            format!("{:.1} m", alt)
        };
        let spd_str = if self.sim.cur_speed_mps >= 1000.0 {
            format!("{:.1} km/s", self.sim.cur_speed_mps * 1e-3)
        } else {
            format!("{:.0} km/h", self.sim.cur_speed_mps * 3.6)
        };
        if self.sim.mode == FlightMode::Buggy {
            let v = &self.sim.vehicle;
            let surf = v.surface_label(self.sim.on_moon);
            let drift_tag = if v.is_drifting {
                format!(" | DRIFT {:.0}°", v.drift_deg)
            } else if v.handbrake {
                " | E-BRAKE".to_string()
            } else if v.brake > 0.1 {
                " | BRAKE".to_string()
            } else {
                String::new()
            };
            if self.sim.on_moon {
                let turbo = if v.turbo { " [ターボ]" } else { "" };
                return format!("月面探査車 {:.0} km/h ・ {surf}{turbo} ・ {:.0}fps", v.speed_mps * 3.6, self.fps_ema);
            }
            return format!(
                "車 {:.0} km/h ・ {}速 {:.0}rpm ・ {surf} ・ {:.0}fps{drift_tag}",
                v.speed_mps * 3.6,
                v.gear_label(),
                v.rpm,
                self.fps_ema,
            );
        }
        if self.sim.mode == FlightMode::Cruise {
            let a = &self.sim.aero;
            let gnd_tag = if a.on_ground { " [滑走]" } else { "" };
            let ab_tag = if a.afterburner { " [AB]" } else { "" };
            let stall_tag = if a.is_stalling { " [STALL!]" } else { "" };
            return format!(
                "飛行機 {:.0} km/h ・ 高度 {alt_str} ・ 推力 {:.0}%{ab_tag} ・ 昇降 {:+.1} m/s ・ {:.0}fps{gnd_tag}{stall_tag}",
                a.airspeed_mps * 3.6,
                a.throttle * 100.0,
                a.vertical_speed_mps,
                self.fps_ema,
            );
        }
        let h = &self.sim.hull;
        let hull = |name: &str, more: String| format!("{name} {} ・ {more} ・ {:.0}fps", spd_str.trim(), self.fps_ema);
        match self.sim.mode {
            FlightMode::Ship => return hull("船", format!("水深 {:.0} m{}", h.above.max(0.0), if h.boost { " [ターボ]" } else { "" })),
            FlightMode::Sub => return hull("潜水艦", format!("深さ {:.0} m ・ 海底まで {:.0} m", (-h.alt).max(0.0), h.above.max(0.0))),
            FlightMode::Space => {
                let state = if h.grounded { " [着陸中]" } else if h.boost { " [ブースト]" } else { "" };
                return hull("宇宙船", format!("{body} {alt_str} ・ 推力 {:.0}%{state}", h.lever * 100.0));
            }
            _ => {}
        }
        let mode_tag = match self.sim.mode {

            FlightMode::Free => "",
            FlightMode::Cruise => "CRUISE",
            FlightMode::Buggy => "BUGGY",
            FlightMode::Walk => match self.sim.ride.map(|r| r.kind) {
                Some(ActorKind::TrainCar) => "電車に乗車中",
                Some(ActorKind::Bus) => "バスに乗車中",
                Some(_) => "車に乗車中",
                None => "徒歩",
            },
            FlightMode::Voyage | FlightMode::Hop => "自動飛行",
            FlightMode::Ship | FlightMode::Sub | FlightMode::Space => "",
        };
        format!(
            "{}{body} {alt_str} ・ {spd_str} ・ {:.0}fps",
            if mode_tag.is_empty() { String::new() } else { format!("{mode_tag} ・ ") },
            self.fps_ema
        )
    }

    pub fn hud_details(&self) -> String {
        let s = &self.last_stats;
        let moon_dist_mm = (self.sim.cam_abs.dist(self.sim.moon_center) - R_MOON) * 1e-6;
        let body = if self.sim.on_moon { "moon" } else { "earth" };
        let qname = match self.renderer.quality {
            0 => "Fast",
            1 => "Balanced",
            _ => "High",
        };
        let buggy_line = if self.sim.mode == FlightMode::Buggy {
            let v = &self.sim.vehicle;
            let bars = (((v.rpm - 950.0) / 6500.0).clamp(0.0, 1.0) * 10.0).round() as usize;
            let rev_bar = format!("{}{}", "█".repeat(bars), "░".repeat(10 - bars));
            let state_tag = if !v.grounded {
                " [AIRBORNE]"
            } else if v.is_drifting {
                " [DRIFT!]"
            } else if v.handbrake {
                " [HANDBRAKE]"
            } else if v.brake > 0.1 {
                " [BRAKE]"
            } else if v.turbo {
                " [TURBO]"
            } else {
                ""
            };
            let cam_tag = if self.sim.third_person { "3人称(F)" } else { "1人称(F)" };
            let tf_tag = if self.sim.is_transforming() { " [TRANSFORM]" } else { "" };
            format!(
                "\nBUGGY {:.0} km/h | Gear {} | [{rev_bar}] {:.0} rpm | {} | slip {:.0}° | {cam_tag}{tf_tag}{state_tag}",
                v.speed_mps * 3.6,
                v.gear_label(),
                v.rpm,
                v.surface_label(self.sim.on_moon),
                v.drift_deg,
            )
        } else if self.sim.mode == FlightMode::Cruise {
            let a = &self.sim.aero;
            let cam_tag = if self.sim.third_person { "3人称(F)" } else { "1人称(F)" };
            let tf_tag = if self.sim.is_transforming() { " [TRANSFORM]" } else { "" };
            let gnd_tag = if a.on_ground { " [滑走/離陸準備]" } else { "" };
            let ab_tag = if a.afterburner { " [AFTERBURNER]" } else { "" };
            let stall_tag = if a.is_stalling { " [STALL!]" } else { "" };
            format!(
                "\nAERO {:.0} km/h ({:.0} kt) | THR {:.0}%{ab_tag} | AoA {:.1}° | Bank {:.0}° | V/S {:+.1} m/s | {:.1}G | {cam_tag}{tf_tag}{gnd_tag}{stall_tag}",
                a.airspeed_mps * 3.6,
                a.airspeed_mps * 1.94384,
                a.throttle * 100.0,
                a.aoa_deg,
                a.bank_deg,
                a.vertical_speed_mps,
                a.g_load,
            )
        } else {
            String::new()
        };
        format!(
            "fps {:.0} (Rust+WASM+WebGL2)\n\
             alt {:.1} m ({body}) agl {:.1} m | speed {:.1} m/s\n\
             moon dist {:.2} Mm | tiles {}\n\
             revz {} | hdr {} | level {}(L)\n\
             earth tiles {} ({:.1}k tris, maxLvl {}, res {}, evict {})\n\
             sea tiles {} ({:.1}k tris) | trees {} bldgs {}\n\
             drawcalls {} | tileBuild {:.2} ms | quality {qname}(V){buggy_line}",
            self.fps_ema,
            self.sim.altitude_m,
            self.sim.agl_m,
            self.sim.cur_speed_mps,
            moon_dist_mm,
            s.moon_tiles,
            if s.reversed_z { "ON" } else { "off(FwdZ)" },
            if s.r11f_hdr { "R11F_G11F_B10F(32b)" } else { "RGBA16F(64b)" },
            if !self.sim.auto_level { "OFF(6DOF)" } else if self.sim.is_auto_level_active() { "ON" } else { "auto-OFF(space)" },
            s.earth_tiles,
            (s.earth_tris as f32) * 0.001,
            s.earth_max_lvl,
            s.earth_resident,
            s.earth_evicted,
            s.sea_tiles,
            (s.sea_tris as f32) * 0.001,
            s.tree_inst,
            s.bldg_inst,
            s.draw_calls,
            s.build_ms,
        )
    }
}

/// Worker entry point: run one job from [`SeamoonEngine::take_jobs`].
#[wasm_bindgen]
pub fn run_job(job: &[u32], mobile: bool) -> Vec<u8> {
    jobs::run(job, mobile)
}
