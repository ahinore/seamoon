//! Wild plants, rocks and animals on the GPU: one mesh for all kinds, one instanced draw call per kind.

use seamoon_core::quick::HashMap;

use seamoon_core::fauna::Fauna;
use seamoon_core::flight::{FlightMode, FlightSim};
use seamoon_core::math::DVec3;
use seamoon_core::splat_things::THINGS;
use seamoon_core::moon::R_MOON;
use seamoon_core::ruins::on_moon_if_known;
use seamoon_core::terrain::R_EARTH;
use seamoon_core::tiles::TileKey;
use seamoon_core::wild::{cells_around, cells_on, moon_patch, Laying, reach, tint, Land, NO_TINT, Patch, LARGE, MOON_LARGE, MOON_SMALL, SMALL, WILD_STRIDE};
use seamoon_core::wild_mesh::{beasts, flora, Flora, Shapes};
use web_sys::{WebGl2RenderingContext as GL, WebGlBuffer, WebGlUniformLocation, WebGlVertexArrayObject};

use crate::gl_utils::{upload_f32_buffer, upload_u32_buffer};
use crate::gpu_scatter::{GpuScatterSystem, ViewCull};
use crate::towns::Towns;

/// What is closer casts shadows (m).
const SHADOW_M: f32 = 70.0;

/// Distance up to which something of this size is drawn in its fine shape (m).
fn close_up(size: f32) -> f32 {
    24.0 + 16.0 * size
}

/// Kinds of plants that have models of splats.
pub const SHRUBS: usize = 8;
pub const SPLATTED: [Flora; SHRUBS + THINGS.len()] = {
    let mut all = [Flora::Bush; SHRUBS + THINGS.len()];
    let shrubs = [Flora::Bush, Flora::Fern, Flora::Banana, Flora::GoldGrass, Flora::BeachGrass, Flora::Reed, Flora::Cattail, Flora::Flowers];
    let mut k = 0;
    while k < all.len() {
        all[k] = if k < SHRUBS { shrubs[k] } else { THINGS[k - SHRUBS] };
        k += 1;
    }
    all
};

/// How much farther than `SHADOW_M` splats stand for things, in their sizes: large ones must not change before the eye.
fn lasting(k: Flora) -> f32 {
    match k {
        // As far as they are drawn at all: two kinds of the same tuft side by side look wrong
        Flora::Bush | Flora::Fern | Flora::Banana | Flora::GoldGrass | Flora::BeachGrass | Flora::Reed | Flora::Cattail | Flora::Flowers => 1000.0,
        Flora::Boulder | Flora::MoonRock | Flora::MoonSlab | Flora::MoonRubble => 40.0,
        Flora::Bommie | Flora::SeaRock | Flora::SeaStack | Flora::Skerry => 14.0,
        Flora::Kelp => 4.0,
        Flora::Shingle => 26.0,
        _ => 1.0,
    }
}

struct Net {
    vao: WebGlVertexArrayObject,
    _buffers: [WebGlBuffer; 2],
    parts: Vec<(i32, i32)>,
}

impl Net {
    fn new(gl: &GL, m: Shapes) -> Result<Self, String> {
        let vao = gl.create_vertex_array().ok_or("wild vao")?;
        let (vbo, ibo) = (gl.create_buffer().ok_or("wild vbo")?, gl.create_buffer().ok_or("wild ibo")?);
        gl.bind_vertex_array(Some(&vao));
        upload_f32_buffer(gl, GL::ARRAY_BUFFER, &vbo, &m.verts, GL::STATIC_DRAW);
        upload_u32_buffer(gl, GL::ELEMENT_ARRAY_BUFFER, &ibo, &m.indices, GL::STATIC_DRAW);
        for (loc, n, at) in [(0, 3, 0), (1, 3, 12), (2, 4, 24)] {
            gl.enable_vertex_attrib_array(loc);
            gl.vertex_attrib_pointer_with_i32(loc, n, GL::FLOAT, false, 40, at);
        }
        for loc in 3..6 {
            gl.enable_vertex_attrib_array(loc);
            gl.vertex_attrib_divisor(loc, 1);
        }
        gl.bind_vertex_array(None);
        Ok(Self { vao, _buffers: [vbo, ibo], parts: m.parts })
    }
}

pub struct WildLayer {
    net: Net,
    /// The shapes for what is close by, once there is any.
    detail: Option<Net>,
    inst: WebGlBuffer,
    /// First instance, number that are close by, number that cast shadows, number in all.
    runs: Vec<[i32; 4]>,
    all: Vec<f32>,
    pub count: usize,
}

impl WildLayer {
    fn new(gl: &GL, m: Shapes) -> Result<Self, String> {
        let net = Net::new(gl, m)?;
        Ok(Self { runs: vec![[0; 4]; net.parts.len()], net, detail: None, inst: gl.create_buffer().ok_or("wild instances")?, all: Vec::new(), count: 0 })
    }

    /// `near`, whose first `close` numbers are close by, and `far` hold the instances of every kind.
    fn upload<'a>(&mut self, gl: &GL, lists: impl Iterator<Item = (&'a [f32], &'a [f32], usize)>) {
        self.all.clear();
        for ((near, far, close), run) in lists.zip(&mut self.runs) {
            let first = self.all.len() / WILD_STRIDE;
            self.all.extend_from_slice(near);
            self.all.extend_from_slice(far);
            *run = [first as i32, (close / WILD_STRIDE) as i32, (near.len() / WILD_STRIDE) as i32, ((near.len() + far.len()) / WILD_STRIDE) as i32];
        }
        self.count = self.all.len() / WILD_STRIDE;
        if self.count > 0 {
            upload_f32_buffer(gl, GL::ARRAY_BUFFER, &self.inst, &self.all, GL::DYNAMIC_DRAW);
        }
    }

    /// `splats`: whether they stand for the near ones of the kinds in `SPLATTED`.
    pub fn draw(&self, gl: &GL, shadow: bool, splats: Option<[bool; SPLATTED.len()]>) -> usize {
        if self.count == 0 {
            return 0;
        }
        gl.bind_buffer(GL::ARRAY_BUFFER, Some(&self.inst));
        let mut calls = 0;
        for (net, close) in [(Some(&self.net), false), (self.detail.as_ref(), true)] {
            let Some(net) = net else { continue };
            gl.bind_vertex_array(Some(&net.vao));
            for (k, (run, (first, n))) in self.runs.iter().zip(&net.parts).enumerate() {
                let skip = if splats.is_some_and(|w| SPLATTED.iter().zip(w).any(|(s, on)| on && *s as usize == k)) { run[2] } else { 0 };
                let part = if self.detail.is_some() { run[1] } else { 0 };
                let (from, to) = if close { (skip, part) } else { (skip.max(part), if shadow { run[2] } else { run[3] }) };
                if to <= from {
                    continue;
                }
                let at = (run[0] + from) * WILD_STRIDE as i32 * 4;
                for k in 0..3 {
                    gl.vertex_attrib_pointer_with_i32(3 + k, 4, GL::FLOAT, false, WILD_STRIDE as i32 * 4, at + k as i32 * 16);
                }
                gl.draw_elements_instanced_with_i32(GL::TRIANGLES, *n, GL::UNSIGNED_INT, first * 4, to - from);
                calls += 1;
            }
        }
        calls
    }
}

struct Ground<'a> {
    towns: &'a Towns,
    scatter: &'a GpuScatterSystem,
}

impl Land for Ground<'_> {
    fn built(&self, d: DVec3) -> bool {
        self.towns.built(d) || self.towns.tended(d) || seamoon_core::ruins::covered_if_known(d)
    }
    fn shaped(&self, d: DVec3, raw: f64) -> (f64, f64) {
        self.scatter.ground_by_road(d, raw)
    }
}

pub struct Wild {
    /// Where the camera was a frame ago.
    was: DVec3,
    patches: HashMap<TileKey, (Patch, u64)>,
    /// The next one, a little of it in every frame, and the state of things it is made for.
    laying: Option<(Laying, u64)>,
    pub flora: WildLayer,
    pub beasts: WildLayer,
    /// Those with four legs, with bones and hair.
    pub creatures: Option<crate::gpu_creatures::Creatures>,
    fauna: Fauna,
    /// Close by, near enough for a shadow, and the rest.
    lists: Vec<[Vec<f32>; 3]>,
    /// Whether what is close by has a finer shape.
    detail: bool,
    /// Never use those shapes.
    pub plain: bool,
    /// Lengths of the first of `lists`, used while they are handed over.
    closest: Vec<usize>,
    split: Vec<[Vec<f32>; 2]>,
    seen: Option<(DVec3, DVec3, ViewCull)>,
    dirty: bool,
    /// Whether splats can stand for things near by.
    pub fine: bool,
    /// Share of the usual distances: less on phones and under water.
    pub reach: f32,
    /// Above the waves nothing that stays below them can be seen.
    dry: bool,
    /// Whether these are the rocks of the Moon.
    moon: bool,
    clock: f64,
    frame: u32,
    /// Those of `SPLATTED` that are near, and a number that grows when they change.
    pub near: [Vec<f32>; SPLATTED.len()],
    pub changes: u32,
    /// Nearest steaming vents and smokers: position, size, is it a smoker.
    pub vents: Vec<(DVec3, f64, bool)>,
    /// Nearest rocks that stand out of the sea: the middle at the level of the water, and radius there.
    pub surf: Vec<(DVec3, f64)>,
}

/// Metres down to which one sees through the water from above.
const CLEAR_M: f64 = 11.0;

/// Whether something this tall is all deeper than one sees.
fn sunk(origin: DVec3, p: [f32; 3], size: f32) -> bool {
    origin.add(DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64)).len() + (size as f64) < R_EARTH - CLEAR_M
}

impl Wild {
    pub fn new(gl: &GL, mobile: bool) -> Result<Self, String> {
        let creatures = Some(crate::gpu_creatures::Creatures::new(gl, mobile)?);
        let (f, b) = (WildLayer::new(gl, flora())?, WildLayer::new(gl, beasts())?);
        let empty = |n: usize| (0..n).map(|_| [Vec::new(), Vec::new()]).collect::<Vec<_>>();
        Ok(Self { was: DVec3::ZERO, patches: HashMap::default(), laying: None, lists: vec![Default::default(); f.net.parts.len()], detail: false, plain: false, closest: Vec::new(), split: empty(b.net.parts.len()), flora: f, beasts: b, creatures, fauna: Fauna::default(), seen: None, dirty: true, fine: false, reach: 1.0, dry: false, moon: false, clock: 0.0, frame: 0, near: std::array::from_fn(|_| Vec::new()), changes: 0, vents: Vec::new(), surf: Vec::new() })
    }

    pub fn set_detail(&mut self, on: bool) {
        let on = on && !self.plain;
        self.dirty |= on != self.detail;
        self.detail = on;
    }

    /// Plant what has come near and move the animals.
    #[allow(clippy::too_many_arguments)]
    pub fn update(&mut self, gl: &GL, sim: &FlightSim, view: &ViewCull, towns: &Towns, scatter: &GpuScatterSystem, scale: f64, calm: bool) {
        let land = Ground { towns, scatter };
        self.frame = self.frame.wrapping_add(1);
        let dt = (sim.sim_time - self.clock).clamp(0.0, 0.1);
        self.clock = sim.sim_time;
        let high = !sim.on_moon && sim.altitude_m > 12_000.0 || sim.agl_m > 3_000.0 && !(sim.altitude_m < 0.0 && !sim.on_moon);
        if high || self.moon != sim.on_moon {
            self.moon = sim.on_moon;
            if !self.patches.is_empty() || self.beasts.count > 0 {
                self.patches.clear();
                self.laying = None;
                self.flora.count = 0;
                self.near.iter_mut().for_each(Vec::clear);
                self.changes += 1;
                self.beasts.count = 0;
                self.vents.clear();
                self.fauna = Fauna::default();
                self.seen = None;
            }
            return;
        }
        if self.moon {
            self.update_moon(gl, sim, view, scale, calm);
            return;
        }
        let up = sim.cam_abs.normalize();
        // Over the open sea the floor is out of sight
        let clear = sim.altitude_m < 0.0 || sim.agl_m - sim.altitude_m < 25.0;
        let murk = if sim.altitude_m < -3.0 { 0.55 } else { 1.0 };
        if (self.reach - (scale * murk) as f32).abs() > 1e-3 {
            self.reach = (scale * murk) as f32;
            self.dirty = true;
        }
        if self.dry != (sim.altitude_m > 1.5) {
            self.dry = !self.dry;
            self.dirty = true;
        }
        let small = if sim.agl_m < 130.0 && clear { 150.0 * scale * murk } else { 0.0 };
        let mut want = cells_around(up, SMALL, small);
        let few = want.len();
        want.extend(cells_around(up, LARGE, 1_350.0 * scale * murk));
        let before = self.patches.len();
        self.patches.retain(|k, _| want.contains(k));
        self.dirty |= before != self.patches.len();
        // A few milliseconds a frame, so that nothing stutters; again when roads or houses have become known
        // From a fast plane on a phone nobody looks at the flowers, and there is a lot of new land
        let here = sim.cam_abs;
        let fast = scale < 0.7 && here.dist(std::mem::replace(&mut self.was, here)) > 0.8;
        if self.laying.as_ref().is_some_and(|(l, _)| !want.contains(&l.out.key)) {
            self.laying = None;
        }
        if self.laying.is_none() {
            let mark = |k: &TileKey| {
                (scatter.ground_known(k.middle()) as u64) << 32 | towns.revision as u64
            };
            // Closest first, tall ones in between
            let order = (0..want.len()).map(|i| if i % 2 == 0 { few + i / 2 } else { i / 2 }).filter(|i| *i < want.len()).chain(0..want.len());
            let next = order.map(|i| want[i]).find(|k| !self.patches.contains_key(k));
            let next = next.or_else(|| want.iter().cycle().skip(self.frame as usize % want.len().max(1)).take(6.min(want.len())).find(|k| self.patches[k].1 != mark(k)).copied());
            if let Some(k) = next {
                if seamoon_core::settlement::known_around(k.middle()) {
                    self.laying = Some((Laying::new(k), mark(&k)));
                }
            }
        }
        if if fast { self.frame % 2 == 0 } else { calm || self.frame % 3 == 0 } {
            if let Some((laying, _)) = &mut self.laying {
                let until = js_sys::Date::now() + if scale < 0.7 { 3.0 } else { 4.0 };
                let mut done = false;
                while !done && js_sys::Date::now() < until {
                    done = (0..4).any(|_| laying.step(&land));
                }
                if done {
                    self.patches.extend(self.laying.take().map(|(l, mark)| (l.out.key, (l.out, mark))));
                    self.dirty = true;
                }
            }
        }
        self.gather(gl, sim, view);

        // A mere view from the air frightens nobody. Of people and what they steer the animals are aware
        self.fauna.threat = match sim.mode {
            FlightMode::Free | FlightMode::Voyage | FlightMode::Hop => None,
            FlightMode::Walk => Some((sim.player_pos(), 0.6)),
            _ => Some((sim.player_pos(), 1.0)),
        };
        self.fauna.bodies = self.creatures.is_some();
        self.fauna.step(sim.cam_abs, sim.origin, sim.agl_m, dt, self.frame, scale, &land);
        if let Some(p) = scatter.parade.as_ref().filter(|p| !p.beasts.is_empty()) {
            let n = p.beasts.len() as u32;
            let kinds = self.fauna.lists.len();
            for (i, k) in p.beasts.clone().enumerate().filter(|(_, k)| *k < kinds) {
                let (at, f) = (p.at(i as u32, n, 3.4).sub(sim.origin).to_f32(), p.face(0).to_f32());
                let small = k >= seamoon_core::wild_mesh::Beast::Eagle as usize;
                // Animals have no use for the seed: it holds them up to the eye, in tenths of a metre
                let lift = if small { 1.2 } else { 0.0 } + p.seed.saturating_sub(1) as f32 * 0.1;
                let u = p.up.to_f32();
                let kind = seamoon_core::wild_mesh::Beast::ALL[k];
                let hip = self.creatures.as_ref().and_then(|_| if seamoon_core::creature::made(kind) { Some(seamoon_core::creature::facts(kind).hip) } else { seamoon_core::critter::traits(kind).hip });
                let afloat = self.creatures.is_some() && hip.is_none();
                let act = if afloat { 256.0 } else if hip.is_some() { (p.pose * 16.0).round() } else if p.pose == 0.0 { 1.0 } else { 0.0 };
                let beat = if let Some(hip) = hip { let v = p.pose as f64; (std::f64::consts::TAU * v / seamoon_core::creature::stride(v, hip as f64)) as f32 } else { 4.0 };
                self.fauna.lists[k].extend_from_slice(&[at[0] + u[0] * lift, at[1] + u[1] * lift, at[2] + u[2] * lift, if small { 2.0 } else { 1.0 }, f[0], f[1], f[2], tint(NO_TINT) + 32768.0 * act, u[0], u[1], u[2], sim.sim_time as f32 * beat + i as f32]);
                self.fauna.count += 1;
            }
        }
        if scatter.boned {
            use seamoon_core::living_city::{ActorKind, ACTOR_INSTANCE_STRIDE};
            use seamoon_core::wild_mesh::Beast;
            // They walk in rounds at these paces (m/s)
            static BEATS: std::sync::OnceLock<[f64; 2]> = std::sync::OnceLock::new();
            let paces = [(ActorKind::Deer, Beast::Deer, 1.56f64), (ActorKind::Horse, Beast::Horse, 2.9)];
            let beats = BEATS.get_or_init(|| paces.map(|(_, k, v)| std::f64::consts::TAU * v / seamoon_core::creature::stride(v, seamoon_core::creature::facts(k).hip as f64)));
            for ((from, kind, v), beat) in paces.into_iter().zip(beats) {
                for (n, i) in scatter.herd(from).chunks_exact(ACTOR_INSTANCE_STRIDE).enumerate() {
                    let hue = [1.0 + 0.10 * ((n * 7) % 5) as f64 - 0.2, 1.0 + 0.08 * ((n * 7) % 5) as f64 - 0.16, 1.0 + 0.06 * ((n * 7) % 5) as f64 - 0.12];
                    self.fauna.lists[kind as usize].extend_from_slice(&[i[0], i[1], i[2], i[3], i[4], i[5], i[6], tint(hue) + 32768.0 * (v as f32 * 16.0).round(), i[8], i[9], i[10], ((sim.sim_time * beat + n as f64 * 1.7) % std::f64::consts::TAU) as f32]);
                    self.fauna.count += 1;
                }
            }
        }
        if self.fauna.count > 0 || self.beasts.count > 0 {
            let cam = sim.cam_abs.sub(sim.origin).to_f32();
            for (list, [near, far]) in self.fauna.lists.iter().zip(&mut self.split) {
                near.clear();
                far.clear();
                for i in list.chunks_exact(WILD_STRIDE) {
                    let p = [i[0], i[1], i[2]];
                    if self.dry && sunk(sim.origin, p, i[3]) {
                        continue;
                    }
                    let d2 = (0..3).map(|k| (p[k] - cam[k]).powi(2)).sum::<f32>();
                    if d2 < (SHADOW_M + i[3]).powi(2) {
                        near.extend_from_slice(i);
                    } else if view.visible(p, i[3] * 4.0 + 2.0, f32::MAX) {
                        far.extend_from_slice(i);
                    }
                }
            }
            if let Some(c) = &mut self.creatures {
                c.take(gl, &mut self.split, cam);
            }
            self.beasts.upload(gl, self.split.iter().map(|[a, b]| (a.as_slice(), b.as_slice(), 0)));
        }
    }

    /// No plants, no beasts, no roads: rocks.
    fn update_moon(&mut self, gl: &GL, sim: &FlightSim, view: &ViewCull, scale: f64, calm: bool) {
        self.dirty |= self.reach != scale as f32;
        (self.reach, self.dry) = (scale as f32, false);
        let up = sim.cam_abs.sub(sim.moon_center).normalize();
        let mut want = cells_on(R_MOON, up, MOON_SMALL, if sim.agl_m < 130.0 { 150.0 * scale } else { 0.0 });
        let few = want.len();
        want.extend(cells_on(R_MOON, up, MOON_LARGE, 1_350.0 * scale));
        let before = self.patches.len();
        self.patches.retain(|k, _| want.contains(k));
        self.dirty |= before != self.patches.len();
        if calm || self.frame % 3 == 0 {
            // Laid again once it is known whether a ruin stands there
            let mark = |k: &TileKey| on_moon_if_known(k.middle()).is_some() as u64;
            let order = (0..want.len()).map(|i| if i % 2 == 0 { few + i / 2 } else { i / 2 }).filter(|i| *i < want.len()).chain(0..want.len());
            let next = order.map(|i| want[i]).find(|k| !self.patches.contains_key(k));
            let next = next.or_else(|| want.iter().cycle().skip(self.frame as usize % want.len().max(1)).take(6.min(want.len())).find(|k| self.patches[k].1 != mark(k)).copied());
            if let Some(k) = next {
                self.patches.insert(k, (moon_patch(k), mark(&k)));
                self.dirty = true;
            }
        }
        self.gather(gl, sim, view);
    }

    fn gather(&mut self, gl: &GL, sim: &FlightSim, view: &ViewCull) {
        // The Moon goes its way, and what lies on it must not tremble with the last digits of where that is
        let body = if self.moon { sim.moon_center } else { DVec3::ZERO };
        let still = |v: DVec3| if self.moon { DVec3::new((v.x * 512.0).round() / 512.0, (v.y * 512.0).round() / 512.0, (v.z * 512.0).round() / 512.0) } else { v };
        let (eye, origin) = (sim.cam_abs.sub(body), still(sim.origin.sub(body)));
        if let Some((cam, o, v)) = &self.seen {
            if !self.dirty && cam.dist(eye) < 1.5 && *o == origin && v.turned(view) < 0.04 {
                return;
            }
        }
        self.dirty = false;
        self.seen = Some((eye, origin, *view));
        self.lists.iter_mut().flatten().for_each(Vec::clear);
        self.surf.clear();
        self.vents.clear();
        let cam = eye.sub(origin).to_f32();
        for (p, _) in self.patches.values() {
            let rel = p.center.sub(origin).to_f32();
            let small = p.key.level >= MOON_SMALL;
            let r = if small { 75.0 } else { 520.0 };
            // From above the sea what floats on it counts, however deep the floor is
            let mid = if eye.len() > R_EARTH - 60.0 && !self.moon && p.center.len() < R_EARTH - 60.0 { p.center.normalize().scale(R_EARTH).sub(origin).to_f32() } else { rel };
            let d = (0..3).map(|k| (mid[k] - cam[k]).powi(2)).sum::<f32>().sqrt();
            if d > SHADOW_M + r && !view.visible(mid, r + 20.0, f32::MAX) {
                continue;
            }
            let wet = self.dry && p.center.len() < R_EARTH + r as f64;
            for (i, kind) in p.items.chunks_exact(WILD_STRIDE).zip(&p.kinds) {
                let q = [i[0] + rel[0], i[1] + rel[1], i[2] + rel[2]];
                let d2 = (0..3).map(|k| (q[k] - cam[k]).powi(2)).sum::<f32>();
                // Without splats the stones that the ground itself shows look better than a few corners
                if *kind == Flora::Shingle && !self.fine {
                    continue;
                }
                let far = reach(*kind, i[3]) * self.reach;
                if d2 > far * far {
                    continue;
                }
                if wet && sunk(sim.origin, q, i[3]) {
                    continue;
                }
                let near = d2 < (if self.detail { close_up(i[3]) } else { 0.0 }).max(SHADOW_M + i[3] * if self.fine { lasting(*kind) } else { 1.0 }).powi(2);
                if !near && !view.visible(q, i[3] * 1.6 + 3.0 + d2.sqrt() * 0.04, f32::MAX) {
                    continue;
                }
                if matches!(kind, Flora::Steam | Flora::Smoker) && d2 < 400.0 * 400.0 {
                    self.vents.push((p.center.add(DVec3::new(i[0] as f64, i[1] as f64, i[2] as f64)), i[3] as f64, *kind == Flora::Smoker));
                }
                if matches!(kind, Flora::SeaStack | Flora::Skerry) && d2 < 260.0 * 260.0 {
                    let at = p.center.add(DVec3::new(i[0] as f64, i[1] as f64, i[2] as f64));
                    let (size, deep) = (i[3] as f64, R_EARTH - at.len());
                    if *kind == Flora::SeaStack && size > deep || size * 0.80 > deep + 0.9 {
                        let wide = if *kind == Flora::Skerry { 0.62 } else { 0.26 };
                        self.surf.push((at.normalize().scale(R_EARTH + 0.1), size * wide * (1.0 - 0.5 * deep / size)));
                    }
                }
                let close = self.detail && d2 < close_up(i[3]).powi(2);
                let l = &mut self.lists[*kind as usize][if close { 0 } else { 2 - near as usize }];
                l.extend_from_slice(&q);
                l.extend_from_slice(&i[3..]);
            }
        }
        for (near, k) in self.near.iter_mut().zip(SPLATTED) {
            let [close, rest, _] = &self.lists[k as usize];
            if near.len() != close.len() + rest.len() || near[..close.len()] != close[..] || near[close.len()..] != rest[..] {
                near.clear();
                near.extend_from_slice(close);
                near.extend_from_slice(rest);
                self.changes += 1;
            }
        }
        self.vents.sort_by(|a, b| a.0.dist(eye).total_cmp(&b.0.dist(eye)));
        self.vents.truncate(6);
        self.surf.sort_by(|a, b| a.0.dist(eye).total_cmp(&b.0.dist(eye)));
        self.surf.truncate(10);
        if self.detail && self.flora.detail.is_none() && self.lists.iter().any(|l| !l[0].is_empty()) {
            self.flora.detail = Net::new(gl, seamoon_core::wild_fine::flora()).ok();
        }
        for [close, rest, _] in &mut self.lists {
            self.closest.push(close.len());
            close.append(rest);
        }
        let close = std::mem::take(&mut self.closest);
        self.flora.upload(gl, self.lists.iter().zip(&close).map(|([a, _, b], n)| (a.as_slice(), b.as_slice(), *n)));
        self.closest = close;
        self.closest.clear();
    }

    /// Push out of rocks and cacti: `(way, normal)` for a body of radius `r` whose feet are at `p` from the middle of the globe.
    pub fn push_out(&self, p: DVec3, r: f64) -> Option<(DVec3, DVec3)> {
        let up = p.normalize();
        for (patch, _) in self.patches.values() {
            if patch.solids.is_empty() || patch.center.dist(p) > 700.0 {
                continue;
            }
            for (c, w) in &patch.solids {
                let d = p.sub(patch.center.add(*c));
                let y = d.dot(up);
                let flat = d.sub(up.scale(y));
                let (l, need) = (flat.len(), w + r);
                if l < need && (-2.0..w * 1.6).contains(&y) {
                    let n = if l > 1e-6 { flat.scale(1.0 / l) } else { seamoon_core::settlement::hub_frame(up).0 };
                    return Some((n.scale(need - l), n));
                }
            }
        }
        None
    }

    /// Kinds of animals within earshot, and where the nearest of each is.
    pub fn heard(&self, p: DVec3) -> Vec<(seamoon_core::wild_mesh::Beast, DVec3)> {
        self.fauna.heard(p)
    }

    /// The nearest of every kind around, where it is and its size.
    pub fn nearest(&self, p: DVec3) -> Vec<(seamoon_core::wild_mesh::Beast, DVec3, f64)> {
        self.fauna.nearest(p, 32)
    }

    /// Asks for what is missing of the animals in sight.
    pub fn fetch(&mut self, gl: &GL, jobs: &mut crate::jobs::JobQueue, layers: u32) {
        if let Some(c) = &mut self.creatures {
            c.layers = layers;
            c.fetch(gl, jobs);
        }
    }

    pub fn around(&self) -> String {
        format!("{} plants, {} animals, {:?}", self.flora.count, self.fauna.count, self.fauna.residents())
    }
}
