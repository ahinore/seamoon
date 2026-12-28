//! The settlements around the player: their sheets, their painted maps on the GPU (the far view of a town) and
//! the simulated lives of their people.

use seamoon_core::city_plan::dir_to_tangent;
use seamoon_core::flight::FlightSim;
use seamoon_core::jobs::{build_town, decode_town};
use seamoon_core::math::DVec3;
use seamoon_core::settlement::{known_settlements, CityHubInfo};
use seamoon_core::terrain::R_EARTH;
use seamoon_core::tiles::TileKey;
use seamoon_core::town_life::TownLives;
use seamoon_core::town_sheet::{TownSheet, PICTURE};
use web_sys::{WebGl2RenderingContext as GL, WebGlProgram, WebGlTexture, WebGlUniformLocation};

use crate::jobs::{JobKind, JobQueue};

/// Layers of the map texture, as in `uTownPos` of the terrain shader.
pub const TOWNS: usize = 6;
/// Towns whose edge is farther away than this keep to the ground colours of the terrain tiles.
const PICTURE_REACH: f64 = 11_000.0;

struct Town {
    hub: CityHubInfo,
    /// Without its picture.
    sheet: TownSheet,
    picture: Vec<u8>,
    layer: usize,
    fade: f32,
}

pub struct Towns {
    texture: WebGlTexture,
    list: Vec<Town>,
    /// The last to go when there is no room.
    keep: Vec<CityHubInfo>,
    pub lives: TownLives,
    /// Counts arrivals of new sheets.
    pub revision: u32,
    mobile: bool,
}

fn key_of(h: &CityHubInfo) -> TileKey {
    TileKey { face: h.id.0, level: 11, ix: h.id.1 as u32, iy: h.id.2 as u32 }
}

/// Settlements close enough to `up` to see their map on the ground, nearest first.
fn near_ones(up: DVec3) -> Vec<CityHubInfo> {
    let edge = |h: &CityHubInfo| h.dir.dist(up) * R_EARTH - h.radius;
    let mut near = known_settlements(up, 3, 1);
    near.retain(|h| edge(h) < PICTURE_REACH);
    near.sort_by(|a, b| edge(a).total_cmp(&edge(b)));
    near.truncate(TOWNS);
    near
}

impl Towns {
    pub fn has(&self, hub: &CityHubInfo) -> bool {
        self.list.iter().any(|t| t.hub.id == hub.id)
    }

    pub fn new(gl: &GL, mobile: bool) -> Result<Self, String> {
        let texture = gl.create_texture().ok_or("create town map texture failed")?;
        gl.bind_texture(GL::TEXTURE_2D_ARRAY, Some(&texture));
        let levels = PICTURE.ilog2() as i32 + 1;
        gl.tex_storage_3d(GL::TEXTURE_2D_ARRAY, levels, GL::RGBA8, PICTURE as i32, PICTURE as i32, TOWNS as i32);
        for (k, v) in [
            (GL::TEXTURE_MIN_FILTER, GL::LINEAR_MIPMAP_LINEAR),
            (GL::TEXTURE_MAG_FILTER, GL::LINEAR),
            (GL::TEXTURE_WRAP_S, GL::CLAMP_TO_EDGE),
            (GL::TEXTURE_WRAP_T, GL::CLAMP_TO_EDGE),
        ] {
            gl.tex_parameteri(GL::TEXTURE_2D_ARRAY, k, v as i32);
        }
        gl.bind_texture(GL::TEXTURE_2D_ARRAY, None);
        Ok(Self {
            texture,
            list: Vec::new(),
            keep: Vec::new(),
            lives: TownLives::default(),
            revision: 0,
            mobile,
        })
    }

    /// Fetch the sheets of the nearest settlements and bring those within sight to life.
    pub fn update(&mut self, gl: &GL, sim: &FlightSim, alt_km: f64, jobs: &mut JobQueue) -> Result<(), String> {
        let goal = sim.outlook().and_then(|o| o.town.map(|h| (h, o.place.normalize())));
        if sim.on_moon || alt_km > 60.0 {
            self.lives.towns.clear();
            if let Some((h, up)) = goal.filter(|g| jobs.is_async() && !self.has(&g.0)) {
                self.keep = near_ones(up);
                jobs.request(JobKind::Town, key_of(&h), 0);
            }
            return Ok(());
        }
        let up = sim.cam_abs.normalize();
        let mut near = near_ones(up);
        if let Some((h, _)) = goal {
            // The goal comes first, the farthest of the others last
            near.retain(|n| n.id != h.id);
            near.truncate(TOWNS - 1);
            near.insert(0, h);
        }
        self.keep.clone_from(&near);
        if let Some(h) = near.iter().find(|h| !self.list.iter().any(|t| t.hub.id == h.id)) {
            if jobs.is_async() {
                jobs.request(JobKind::Town, key_of(h), 0);
            } else if let Some(sheet) = build_town(key_of(h)) {
                self.insert(gl, *h, sheet, up)?;
            }
        }
        for t in &mut self.list {
            t.fade = (t.fade + 0.02).min(1.0);
        }
        // One at a time: the first look at a big town takes a few milliseconds
        let new = self.list.iter().find(|t| alt_km < 4.0 && TownLives::in_reach(&t.hub, &t.sheet, sim.cam_abs) && !self.lives.has(t.hub.id));
        if let Some(t) = new {
            self.lives.add(t.hub, t.sheet.clone(), sim.sim_time, up.dot(sim.sun_dir()), self.mobile);
        }
        Ok(())
    }

    /// A worker has drawn the sheet of the settlement at `key`.
    ///
    /// # Safety
    /// `bytes` must come from `run_job` of this same binary.
    pub unsafe fn accept(&mut self, gl: &GL, key: TileKey, bytes: &[u8], cam_abs: DVec3) -> Result<(), String> {
        let sheet = decode_town(bytes);
        let id = (key.face, key.ix as i32, key.iy as i32);
        match seamoon_core::settlement::settlement(id) {
            Some(hub) if sheet.id == id => self.insert(gl, hub, sheet, cam_abs.normalize()),
            _ => Ok(()),
        }
    }

    fn insert(&mut self, gl: &GL, hub: CityHubInfo, mut sheet: TownSheet, up: DVec3) -> Result<(), String> {
        if self.list.iter().any(|t| t.hub.id == hub.id) {
            return Ok(());
        }
        if self.list.len() == TOWNS {
            let kept = |t: usize| self.keep.iter().any(|h| h.id == self.list[t].hub.id);
            let far = (0..TOWNS).max_by(|&a, &b| kept(b).cmp(&kept(a)).then(self.list[a].hub.dir.dist(up).total_cmp(&self.list[b].hub.dir.dist(up)))).unwrap();
            self.list.swap_remove(far);
        }
        let layer = (0..TOWNS).find(|l| self.list.iter().all(|t| t.layer != *l)).unwrap();
        let picture = std::mem::take(&mut sheet.picture);
        gl.active_texture(GL::TEXTURE13);
        gl.bind_texture(GL::TEXTURE_2D_ARRAY, Some(&self.texture));
        gl.pixel_storei(GL::UNPACK_ALIGNMENT, 4);
        gl.tex_sub_image_3d_with_opt_u8_array(
            GL::TEXTURE_2D_ARRAY, 0, 0, 0, layer as i32, PICTURE as i32, PICTURE as i32, 1, GL::RGBA, GL::UNSIGNED_BYTE, Some(&picture),
        )
        .map_err(|e| format!("town map upload failed: {e:?}"))?;
        gl.generate_mipmap(GL::TEXTURE_2D_ARRAY);
        self.list.push(Town { hub, sheet, picture, layer, fade: 0.0 });
        self.revision += 1;
        Ok(())
    }

    /// Hand the maps to the terrain shader, which must be in use.
    /// `at`: where a program for the ground wants `uTownPos`, `uTownEast` and `uTownNorth`.
    pub fn bind(&self, gl: &GL, at: &[Option<WebGlUniformLocation>; 3], origin: DVec3) {
        gl.active_texture(GL::TEXTURE13);
        gl.bind_texture(GL::TEXTURE_2D_ARRAY, Some(&self.texture));
        let (mut pos, mut east, mut north) = ([0.0f32; 4 * TOWNS], [0.0f32; 4 * TOWNS], [0.0f32; 4 * TOWNS]);
        for t in &self.list {
            let (k, h) = (t.layer * 4, &t.hub);
            let c = h.dir.scale(R_EARTH).sub(origin).to_f32();
            pos[k..k + 4].copy_from_slice(&[c[0], c[1], c[2], (0.5 / t.sheet.extent) as f32]);
            let (e, n) = (h.east.to_f32(), h.north.to_f32());
            east[k..k + 4].copy_from_slice(&[e[0], e[1], e[2], t.fade]);
            north[k..k + 4].copy_from_slice(&[n[0], n[1], n[2], 0.0]);
        }
        gl.uniform4fv_with_f32_array(at[0].as_ref(), &pos);
        gl.uniform4fv_with_f32_array(at[1].as_ref(), &east);
        gl.uniform4fv_with_f32_array(at[2].as_ref(), &north);
    }

    /// Is the spot built over? Parks and open country are not.
    pub fn built(&self, d: DVec3) -> bool {
        // A big city whose sheet is still on its way is no meadow
        let coming = |h: &CityHubInfo| h.is_neon() && h.dir.dist(d) * R_EARTH < h.radius && !self.has(h);
        self.keep.iter().any(coming) || self.list.iter().any(|t| {
            let e = t.sheet.extent;
            if t.hub.dir.dist(d) * R_EARTH > e * 1.45 {
                return false;
            }
            let (x, z) = dir_to_tangent(t.hub.dir, t.hub.east, t.hub.north, d);
            let at = |v: f64| ((v + e) / (2.0 * e) * PICTURE as f64) as usize;
            let (i, j) = (at(x), at(z));
            i < PICTURE && j < PICTURE && t.picture[(j * PICTURE + i) * 4 + 3] > 64
        })
    }

    /// Is this within a town, where the ground is paved between the houses?
    pub fn within(&self, d: DVec3) -> bool {
        let near = |h: &CityHubInfo| h.dir.dist(d) * R_EARTH < h.radius * 1.12;
        self.list.iter().any(|t| near(&t.hub)) || self.keep.iter().any(near)
    }

    /// Is this a green spot between houses, a park or a garden, that somebody mows?
    pub fn tended(&self, d: DVec3) -> bool {
        let Some(t) = self.list.iter().find(|t| t.hub.dir.dist(d) * R_EARTH < t.sheet.extent * 1.45) else { return false };
        let around = (0..12).filter(|i| {
            let (s, c) = (*i as f64 * std::f64::consts::TAU / 12.0).sin_cos();
            [35.0, 75.0, 120.0].iter().any(|r| self.built(d.add(t.hub.east.scale(c * r / R_EARTH)).add(t.hub.north.scale(s * r / R_EARTH)).normalize()))
        });
        around.count() >= 7
    }

    /// Maps on hand, one row of 8 numbers each: town number, half edge (km), then centre, east and north
    /// axis as `(east, north)` in the player's tangent plane (centre in km).
    pub fn charts(&self, cam_abs: DVec3) -> Vec<f64> {
        let up = cam_abs.normalize();
        // The frame of `discover_radar_towns`
        let east = if up.y.abs() < 0.96 { DVec3::Y } else { DVec3::X }.cross(up).normalize();
        let north = up.cross(east).normalize();
        let flat = |v: DVec3| [v.dot(east), v.dot(north)];
        let mut out = Vec::new();
        for t in &self.list {
            let (x, z) = dir_to_tangent(up, east, north, t.hub.dir);
            let (e, n) = (flat(t.hub.east), flat(t.hub.north));
            out.extend_from_slice(&[t.hub.number() as f64, t.sheet.extent * 1e-3, x * 1e-3, z * 1e-3, e[0], e[1], n[0], n[1]]);
        }
        out
    }

    pub fn picture(&self, number: u32) -> Vec<u8> {
        self.list.iter().find(|t| t.hub.number() == number).map_or(Vec::new(), |t| t.picture.clone())
    }
}
