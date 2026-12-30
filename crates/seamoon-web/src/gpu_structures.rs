//! GPU meshes for space stations and lunar cities (`seamoon_core::structures`), one draw call each, and for the
//! ruins (`seamoon_core::ruins`).

use seamoon_core::quick::HashSet;
use std::rc::Rc;

use seamoon_core::flight::{FlightMode, FlightSim};
use seamoon_core::math::DVec3;
use seamoon_core::moon::R_MOON;
use seamoon_core::ruins::{self, Ruin, RuinId};
use seamoon_core::satellites::{self, satellites};
use seamoon_core::space_life::SpaceLife;
use seamoon_core::street_props::PROP_VERTEX_STRIDE;
use seamoon_core::structures::{all_structures, Structure, StructureKind};
use seamoon_core::terrain::R_EARTH;
use web_sys::{WebGl2RenderingContext as GL, WebGlProgram, WebGlUniformLocation};

use crate::gpu_scatter::{MeshLayout, StaticMesh, ViewCull};
use seamoon_core::jobs::pack_mesh;

/// A kilometre-sized station is about a pixel across at this range.
const DRAW_DIST: f64 = 900_000.0;
const MAX_LOADED: usize = 3;
/// A spaceport is much smaller, and has air in front of it.
const PORT_DIST: f64 = 14_000.0;
/// Ruins are known this far around the player.
const RUIN_DIST: f64 = 14_000.0;
const MAX_RUINS: usize = 5;
/// How many times its size away a satellite is still seen.
const SATELLITE_RADII: f64 = 420.0;

struct RuinMesh {
    ruin: Rc<Ruin>,
    solid: StaticMesh,
    /// What drifts around its middle.
    drift: Option<StaticMesh>,
}

impl RuinMesh {
    fn dispose(&self, gl: &GL) {
        self.solid.dispose(gl);
        if let Some(d) = &self.drift {
            d.dispose(gl);
        }
    }
}

/// A structure in two meshes: what is made of large triangles, and the small ones, drawn near the eye only.
struct Large {
    walls: StaticMesh,
    detail: Option<StaticMesh>,
}

/// Longest edge of a triangle that counts as small, and how far these are drawn.
const SMALL_M: f32 = 1.8;
const DETAIL_DIST: f32 = 1_500.0;

/// Part of a map of shadows: its middle relative to the origin, its axes and half its width.
pub struct ShadowBox {
    pub mid: DVec3,
    pub right: DVec3,
    pub up: DVec3,
    pub half: f64,
    /// Leave out the small things.
    pub coarse: bool,
}

impl Large {
    fn new(gl: &GL, verts: Vec<f32>, indices: Vec<u32>) -> Option<Self> {
        const N: usize = PROP_VERTEX_STRIDE;
        let edge = |a: u32, b: u32| (0..3).map(|k| (verts[a as usize * N + k] - verts[b as usize * N + k]).powi(2)).sum::<f32>();
        let mut parts = [(Vec::new(), Vec::new()), (Vec::new(), Vec::new())];
        let mut known = vec![[u32::MAX; 2]; verts.len() / N];
        for t in indices.chunks_exact(3) {
            let small = (edge(t[0], t[1]).max(edge(t[1], t[2])).max(edge(t[2], t[0])) < SMALL_M * SMALL_M) as usize;
            let part: &mut (Vec<f32>, Vec<u32>) = &mut parts[small];
            for &i in t {
                let id = &mut known[i as usize][small];
                if *id == u32::MAX {
                    *id = (part.0.len() / N) as u32;
                    part.0.extend_from_slice(&verts[i as usize * N..(i as usize + 1) * N]);
                }
                part.1.push(*id);
            }
        }
        let [walls, detail] = parts.map(|(v, i)| if i.is_empty() { None } else { StaticMesh::upload(gl, &pack_mesh(v, i, N), MeshLayout::Prop) });
        Some(Self { walls: walls?, detail })
    }

    fn draw(&self, gl: &GL, at: [f32; 3], view: &ViewCull) -> usize {
        self.walls.draw_visible(gl, at, view, f32::MAX.sqrt()) + self.detail.as_ref().map_or(0, |d| d.draw_visible(gl, at, view, DETAIL_DIST))
    }

    fn draw_shadow(&self, gl: &GL, at: DVec3, b: &ShadowBox) -> usize {
        let o = at.sub(b.mid);
        let (x, y, right, up) = (o.dot(b.right) as f32, o.dot(b.up) as f32, b.right.to_f32(), b.up.to_f32());
        let inside = |c: [f32; 3], r: f32| {
            let along = |a: [f32; 3]| a[0] * c[0] + a[1] * c[1] + a[2] * c[2];
            (x + along(right)).abs() < b.half as f32 + r && (y + along(up)).abs() < b.half as f32 + r
        };
        self.walls.draw_where(gl, inside) + self.detail.as_ref().filter(|_| !b.coarse).map_or(0, |d| d.draw_where(gl, inside))
    }

    fn dispose(&self, gl: &GL) {
        self.walls.dispose(gl);
        if let Some(d) = &self.detail {
            d.dispose(gl);
        }
    }
}

fn reach(s: &Structure) -> f64 {
    if s.kind == StructureKind::Spaceport { PORT_DIST } else { DRAW_DIST }
}

pub struct GpuStructures {
    prog: WebGlProgram,
    u_offset: Option<WebGlUniformLocation>,
    u_axes: Option<WebGlUniformLocation>,
    u_struct: Option<WebGlUniformLocation>,
    u_neon: Option<WebGlUniformLocation>,
    u_air: Option<WebGlUniformLocation>,
    loaded: Vec<(usize, Large)>,
    /// Whoever is at home in the structure around the player.
    pub life: SpaceLife,
    /// Furniture of the houses close by.
    rooms: Vec<(usize, Option<StaticMesh>)>,
    furnished: (Option<usize>, u32),
    /// Satellites close by, with the attitude they were built in.
    satellites: Vec<(usize, u32, StaticMesh)>,
    ruins: Vec<RuinMesh>,
    /// Ruins around the player, the nearest first.
    pub near: Vec<(Rc<Ruin>, f64)>,
    /// Those the player has been to shine brighter.
    pub found: HashSet<RuinId>,
}

/// Fraction of the solar disc visible from `p` past a sphere at `c`.
fn sun_visibility(p: DVec3, sun: DVec3, c: DVec3, r: f64) -> f64 {
    let to = c.sub(p);
    let along = to.dot(sun);
    if along <= 0.0 {
        return 1.0;
    }
    let miss = to.sub(sun.scale(along)).len();
    ((miss - r) / (along * 0.0093).max(1.0) + 0.5).clamp(0.0, 1.0)
}

impl GpuStructures {
    pub fn new(gl: &GL, prog: WebGlProgram, mobile: bool) -> Self {
        seamoon_core::habitat_shapes::set_lean(mobile);
        let u = |n: &str| gl.get_uniform_location(&prog, n);
        let (u_offset, u_axes, u_struct, u_neon, u_air) = (u("uCellOffset"), u("uAxes"), u("uStruct"), u("uNeon"), u("uAir"));
        Self { prog, u_offset, u_axes, u_struct, u_neon, u_air, loaded: Vec::new(), life: SpaceLife::new(mobile), rooms: Vec::new(), furnished: (None, 0), satellites: Vec::new(), ruins: Vec::new(), near: Vec::new(), found: HashSet::default() }
    }

    /// Let the people around the player go about their business, and furnish the houses nearby.
    pub fn live(&mut self, gl: &GL, sim: &FlightSim) {
        let feet = (sim.mode == FlightMode::Walk && sim.boarding().is_none()).then_some(sim.walker.pos_abs);
        self.life.step(sim.structure_world(), sim.cam_abs, sim.cam_fwd(), sim.moon_center, sim.sim_time, feet);
        let now = (self.life.site, self.life.version);
        if now == self.furnished {
            return;
        }
        let all = self.furnished.0 != now.0;
        let life = &self.life;
        self.rooms.retain(|(h, m)| {
            let keep = !all && life.furnished().any(|r| r.0 == *h);
            if let (false, Some(m)) = (keep, m) {
                m.dispose(gl);
            }
            keep
        });
        if let Some(s) = life.structure() {
            for (h, house, room) in life.furnished() {
                if self.rooms.iter().all(|r| r.0 != h) {
                    let (v, i) = seamoon_core::habitat::furniture(s, house, &room.plan);
                    self.rooms.push((h, StaticMesh::upload(gl, &pack_mesh(v, i, PROP_VERTEX_STRIDE), MeshLayout::Prop)));
                }
            }
        }
        self.furnished = now;
    }

    /// Build at most one satellite, nearest first, and turn those there with the sun.
    fn update_satellites(&mut self, gl: &GL, sim: &FlightSim) {
        satellites::set_sun(sim.sun_dir());
        let all = satellites();
        let dist = |i: usize| all[i].center_abs(sim.moon_center).dist(sim.cam_abs);
        let seen = |i: usize| all[i].radius * SATELLITE_RADII;
        self.satellites.retain(|(i, _, m)| {
            let keep = dist(*i) < seen(*i) * 1.2;
            if !keep {
                m.dispose(gl);
            }
            keep
        });
        let now = satellites::attitude();
        let old = |i: usize| self.satellites.iter().position(|s| s.0 == i);
        let next = (0..all.len()).map(|i| (i, dist(i))).filter(|&(i, d)| d < seen(i) && old(i).is_none_or(|k| self.satellites[k].1 != now)).min_by(|a, b| a.1.total_cmp(&b.1));
        let Some((i, _)) = next else { return };
        let m = all[i].build();
        let Some(mesh) = StaticMesh::upload(gl, &pack_mesh(m.verts, m.indices, PROP_VERTEX_STRIDE), MeshLayout::Prop) else { return };
        if let Some(k) = old(i) {
            self.satellites.swap_remove(k).2.dispose(gl);
        }
        self.satellites.push((i, now, mesh));
    }

    fn draw_satellites(&self, gl: &GL, sim: &FlightSim, view: &ViewCull) -> usize {
        let sun = sim.sun_dir();
        let mut n = 0;
        for (i, _, m) in &self.satellites {
            let s = &satellites()[*i];
            let c = s.center_abs(sim.moon_center);
            let o = c.sub(sim.origin).to_f32();
            let body = if s.on_moon { sim.moon_center } else { DVec3::ZERO };
            let up = c.sub(body).normalize();
            let lit = sun_visibility(c, sun, DVec3::ZERO, R_EARTH) * sun_visibility(c, sun, sim.moon_center, R_MOON);
            let ratio = (if s.on_moon { R_MOON } else { R_EARTH }) / c.dist(body);
            let shine = 0.42 * ratio * ratio * up.dot(sun).max(0.0);
            let right = if up.y.abs() < 0.9 { DVec3::Y } else { DVec3::X }.cross(up).normalize();
            gl.uniform4f(self.u_air.as_ref(), 0.0, 0.0, 0.0, 0.0);
            gl.uniform3f(self.u_offset.as_ref(), o[0], o[1], o[2]);
            gl.uniform_matrix3fv_with_f32_array(self.u_axes.as_ref(), false, &[right.to_f32(), up.to_f32(), right.cross(up).to_f32()].concat());
            // No quay in it for lanterns to light
            gl.uniform4f(self.u_struct.as_ref(), 0.0, -1000.0, lit as f32, (1.0 - lit) as f32);
            gl.uniform4f(self.u_neon.as_ref(), 0.0, 0.0, 0.0, shine as f32);
            n += m.draw_visible(gl, o, view, f32::MAX.sqrt());
        }
        n
    }

    /// Look for ruins, and build at most one of them.
    fn update_ruins(&mut self, gl: &GL, sim: &FlightSim) {
        let rel = sim.cam_over();
        let low = rel.len() - if sim.on_moon { R_MOON } else { R_EARTH } < 2.0 * RUIN_DIST;
        let goal = sim.expected_ruin();
        self.near = if low { ruins::around(sim.on_moon, rel, RUIN_DIST, &mut u32::from(sim.mode != FlightMode::Hop)) } else { Vec::new() };
        self.ruins.retain(|m| {
            let keep = goal == Some(m.ruin.id) || m.ruin.id.moon == sim.on_moon && m.ruin.s.center.dist(rel) < RUIN_DIST * 1.2;
            if !keep {
                m.dispose(gl);
            }
            keep
        });
        let missing = |id: RuinId| self.ruins.iter().all(|m| m.ruin.id != id);
        let next = if let Some(g) = goal {
            ruins::get(g).filter(|r| missing(r.id)).map(|r| (r, 0.0))
        } else if sim.mode == FlightMode::Hop {
            None
        } else {
            self.near.iter().find(|r| missing(r.0.id)).cloned()
        };
        let Some((ruin, d)) = next else { return };
        if self.ruins.len() >= MAX_RUINS {
            let far = |m: &RuinMesh| if m.ruin.id.moon == ruin.id.moon { m.ruin.s.center.dist(rel) } else { f64::MAX };
            let k = (0..self.ruins.len()).max_by(|&a, &b| far(&self.ruins[a]).total_cmp(&far(&self.ruins[b]))).unwrap();
            if d > far(&self.ruins[k]) * 0.85 {
                return;
            }
            self.ruins.swap_remove(k).dispose(gl);
        }
        let g = ruin.build();
        let up = |v: Vec<f32>, i: Vec<u32>| StaticMesh::upload(gl, &pack_mesh(v, i, PROP_VERTEX_STRIDE), MeshLayout::Prop);
        let drift = if g.drift.1.is_empty() { None } else { up(g.drift.0, g.drift.1) };
        if let Some(solid) = up(g.verts, g.indices) {
            self.ruins.push(RuinMesh { ruin, solid, drift });
        }
    }

    fn draw_ruins(&self, gl: &GL, sim: &FlightSim) -> usize {
        use seamoon_core::math::smoothstep;
        let sun = sim.sun_dir();
        let mut n = 0;
        for m in &self.ruins {
            let s = &m.ruin.s;
            let c = m.ruin.center_abs(sim.moon_center);
            if c.dist(sim.cam_abs) > RUIN_DIST * 1.2 {
                continue;
            }
            let h = s.up.dot(sun);
            let (lit, night) = if s.on_moon {
                gl.uniform4f(self.u_air.as_ref(), 0.0, 0.0, 0.0, 0.0);
                (smoothstep(-0.03, 0.03, h), 1.0 - smoothstep(-0.02, 0.10, h))
            } else {
                let day = smoothstep(-0.06, 0.16, h);
                gl.uniform4f(self.u_air.as_ref(), (0.36 * day + 0.012) as f32, (0.42 * day + 0.016) as f32, (0.52 * day + 0.026) as f32, 0.0);
                (smoothstep(-0.01, 0.20, h), 1.0 - day)
            };
            let o = c.sub(sim.origin).to_f32();
            gl.uniform3f(self.u_offset.as_ref(), o[0], o[1], o[2]);
            gl.uniform_matrix3fv_with_f32_array(self.u_axes.as_ref(), false, &[s.right.to_f32(), s.up.to_f32(), s.fwd.to_f32()].concat());
            let known = self.found.contains(&m.ruin.id);
            gl.uniform4f(self.u_struct.as_ref(), 2.0, if known { 2.0 } else { 1.0 }, lit as f32, night as f32);
            gl.uniform4f(self.u_neon.as_ref(), s.neon[0], s.neon[1], s.neon[2], 0.0);
            m.solid.draw(gl);
            n += 1;
            if let Some(d) = &m.drift {
                d.draw(gl);
                n += 1;
            }
        }
        n
    }

    /// Shadows of the ruins alone.
    pub fn draw_ruin_shadows(&self, gl: &GL, sim: &FlightSim, u_offset: Option<&WebGlUniformLocation>) -> usize {
        let mut n = 0;
        for m in &self.ruins {
            let c = m.ruin.center_abs(sim.moon_center);
            if c.dist(sim.cam_abs) < 8_000.0 {
                let o = c.sub(sim.origin).to_f32();
                gl.uniform3f(u_offset, o[0], o[1], o[2]);
                m.solid.draw(gl);
                n += 1;
            }
        }
        n
    }

    pub fn has_ruins(&self) -> bool {
        !self.ruins.is_empty()
    }

    /// Build at most one newly approached mesh and drop those left behind.
    pub fn update(&mut self, gl: &GL, sim: &FlightSim) {
        self.update_ruins(gl, sim);
        self.update_satellites(gl, sim);
        let list = all_structures();
        let dist = |i: usize| list[i].center_abs(sim.moon_center).dist(sim.cam_abs);
        self.loaded.retain(|(i, m)| {
            let keep = dist(*i) < reach(&list[*i]) * 1.2 || sim.expected_structure() == Some(*i);
            if !keep {
                m.dispose(gl);
            }
            keep
        });
        // On an automatic flight its goal is built at the start, and nothing else while underway
        let goal = sim.expected_structure();
        let next = if let Some(g) = goal {
            Some((g, 0.0)).filter(|e| self.loaded.iter().all(|l| l.0 != e.0))
        } else if sim.mode == FlightMode::Hop {
            None
        } else {
            (0..list.len())
                .filter(|i| self.loaded.iter().all(|e| e.0 != *i))
                .map(|i| (i, dist(i)))
                .filter(|e| e.1 < reach(&list[e.0]))
                .min_by(|a, b| a.1.total_cmp(&b.1))
        };
        let Some((i, d)) = next else { return };
        if self.loaded.len() >= MAX_LOADED {
            // Swap out the farthest only for something clearly closer
            let (k, far) = self.loaded.iter().enumerate().map(|(k, e)| (k, dist(e.0))).max_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
            if d > far * 0.8 {
                return;
            }
            self.loaded.swap_remove(k).1.dispose(gl);
        }
        let g = list[i].build();
        if let Some(m) = Large::new(gl, g.verts, g.indices) {
            self.loaded.push((i, m));
        }
    }

    fn offset(i: usize, sim: &FlightSim) -> [f32; 3] {
        all_structures()[i].center_abs(sim.moon_center).sub(sim.origin).to_f32()
    }

    pub fn draw(&self, gl: &GL, sim: &FlightSim, view: &ViewCull) -> usize {
        if self.loaded.is_empty() && self.ruins.is_empty() && self.satellites.is_empty() {
            return 0;
        }
        gl.use_program(Some(&self.prog));
        let mut calls = self.draw_ruins(gl, sim) + self.draw_satellites(gl, sim, view);
        for (i, m) in &self.loaded {
            let s = &all_structures()[*i];
            let c = s.center_abs(sim.moon_center);
            if c.dist(sim.cam_abs) > reach(s) * 1.2 {
                continue;
            }
            let sun = sim.sun_dir();
            gl.uniform4f(self.u_air.as_ref(), 0.0, 0.0, 0.0, 0.0);
            let city = !s.afloat();
            let port = s.kind == StructureKind::Spaceport;
            let (lit, night) = if port {
                let day = seamoon_core::math::smoothstep(-0.06, 0.16, s.up.dot(sun));
                let air = [0.36 * day + 0.012, 0.42 * day + 0.016, 0.52 * day + 0.026];
                gl.uniform4f(self.u_air.as_ref(), air[0] as f32, air[1] as f32, air[2] as f32, 1.0);
                (seamoon_core::math::smoothstep(-0.01, 0.20, s.up.dot(sun)), 1.0 - day)
            } else if city {
                let h = s.up.dot(sun);
                (1.0, 1.0 - seamoon_core::math::smoothstep(-0.02, 0.14, h))
            } else {
                let v = sun_visibility(c, sun, DVec3::ZERO, R_EARTH) * sun_visibility(c, sun, sim.moon_center, R_MOON);
                (v, 1.0 - v)
            };
            // Sunlit globe below lights the undersides
            let body = if s.on_moon { sim.moon_center } else { DVec3::ZERO };
            let ratio = (if s.on_moon { R_MOON } else { R_EARTH }) / c.dist(body);
            let shine = if city { 0.0 } else { 0.42 * ratio * ratio * s.up.dot(sun).max(0.0) };
            let o = Self::offset(*i, sim);
            gl.uniform3f(self.u_offset.as_ref(), o[0], o[1], o[2]);
            let (r, u, f) = (s.right.to_f32(), s.up.to_f32(), s.fwd.to_f32());
            gl.uniform_matrix3fv_with_f32_array(self.u_axes.as_ref(), false, &[r, u, f].concat());
            gl.uniform4f(self.u_struct.as_ref(), city as u8 as f32, if port { 400.0 } else { (s.bay_half_len + s.flat) as f32 }, lit as f32, night as f32);
            gl.uniform4f(self.u_neon.as_ref(), s.neon[0], s.neon[1], s.neon[2], shine as f32);
            calls += m.draw(gl, o, view);
            if self.furnished.0 == Some(*i) {
                self.rooms.iter().filter_map(|r| r.1.as_ref()).for_each(|m| m.draw(gl));
            }
        }
        calls
    }

    /// Cast city shadows into the current cascade (`u_offset` belongs to the bound shadow program).
    pub fn draw_shadow(&self, gl: &GL, sim: &FlightSim, u_offset: Option<&WebGlUniformLocation>, area: &ShadowBox) -> usize {
        let mut n = self.draw_ruin_shadows(gl, sim, u_offset);
        for (i, m) in &self.loaded {
            let s = &all_structures()[*i];
            if !s.afloat() && s.center_abs(sim.moon_center).dist(sim.cam_abs) < 16_000.0 {
                let o = Self::offset(*i, sim);
                gl.uniform3f(u_offset, o[0], o[1], o[2]);
                n += m.draw_shadow(gl, s.center_abs(sim.moon_center).sub(sim.origin), area);
            }
        }
        n
    }
}
