//! Spaceports on the Earth: a departure hall, berths for the liners to the stations and the Moon, a rocket on its pad,
//! hangars and a control tower. They stand on quays of `seaside`, which ties them to the roads of a town.

use crate::city_plan::dir_to_tangent;
use crate::habitat::{Plot, Pose};
use crate::interior::Facility;
use crate::math::DVec3;
use crate::moon_city::rocket;
use crate::road_net::tangent_to_dir;
use crate::seaside::{sites_of, SeaKind, SeaSite, DECK_M, SPACEPORTS};
use crate::settlement::{settlement, CityHubInfo};
use crate::structures::{mat, parked_ship, Form, Structure, StructureGeo, StructureKind};
use crate::terrain::R_EARTH;
use std::f64::consts::PI;
use std::sync::OnceLock;

/// Half the depth of the quay; the structure has its origin in the middle of it.
const HALF: f64 = 78.0;
const SEED: i32 = 9600;

/// The towns that have one, with their quay.
pub fn ports() -> &'static [(CityHubInfo, SeaSite)] {
    static P: OnceLock<Vec<(CityHubInfo, SeaSite)>> = OnceLock::new();
    P.get_or_init(|| {
        let of = |id: &(u8, i32, i32)| {
            let hub = settlement(*id)?;
            let site = sites_of(&hub).into_iter().find(|s| s.kind == SeaKind::Space)?;
            Some((hub, site))
        };
        SPACEPORTS.iter().filter_map(of).collect()
    })
}

pub(crate) fn hub_of(s: &Structure) -> &'static CityHubInfo {
    &ports()[(s.seed - SEED) as usize / 8].0
}

pub(crate) fn structures() -> Vec<Structure> {
    let make = |(i, (hub, site)): (usize, &(CityHubInfo, SeaSite))| {
        let at = |f: f64| { let p = site.at(0.0, f); tangent_to_dir(hub.dir, hub.east, hub.north, p.0, p.1) };
        let up = at(HALF);
        let ahead = at(HALF + 60.0).sub(up);
        let fwd = ahead.sub(up.scale(ahead.dot(up))).normalize();
        Structure {
            kind: StructureKind::Spaceport,
            form: Form::Spaceport,
            on_moon: false,
            center: up.scale(R_EARTH + DECK_M),
            right: fwd.cross(up).normalize(),
            up,
            fwd,
            radius: 330.0,
            bay_half_len: 0.0,
            flat: 0.0,
            neon: [[0.10, 0.80, 1.0], [1.0, 0.50, 0.16], [0.30, 1.0, 0.60], [0.80, 0.40, 1.0]][i % 4],
            seed: SEED + 8 * i as i32 + hub.culture() as i32,
        }
    };
    ports().iter().enumerate().map(make).collect()
}

/// Is there a spaceport within `reach` metres of a town?
pub fn port_near(hub: &CityHubInfo, reach: f64) -> bool {
    ports().iter().any(|p| { let d = dir_to_tangent(hub.dir, hub.east, hub.north, p.0.dir); d.0.hypot(d.1) < reach })
}

const WHITE: [f32; 3] = [0.80, 0.81, 0.82];
const STEEL: [f32; 3] = [0.40, 0.43, 0.47];
const GLASS: [f32; 3] = [0.10, 0.18, 0.24];
const WARM: [f32; 3] = [1.0, 0.84, 0.58];

impl Structure {
    pub(crate) fn build_spaceport(&self, g: &mut StructureGeo) {
        let tongue = (self.seed % 8) as u8;
        g.add_solid(0.0, 0.0, 112.0, HALF, 0.0, -3.0, 0.05);
        // The apron, in slabs
        {
            let mut lights = Vec::new();
            let mut b = self.at(g, &mut lights, DVec3::ZERO, 0.0);
            let up = b.up;
            for i in 0..14 {
                for j in 0..8 {
                    let (x, z) = (-105.0 + 15.0 * i as f64, -39.0 + 14.5 * j as f64);
                    let q = [(x, z), (x, z + 14.4), (x + 14.9, z + 14.4), (x + 14.9, z)].map(|(x, z)| b.pt(x, 0.05, z));
                    let k = 0.94 + 0.10 * crate::noise::hash3a(i, j, 3, self.seed) as f32;
                    b.push_quad(q[0], q[1], q[2], q[3], up, [0.40 * k, 0.41 * k, 0.42 * k], mat::PAINT);
                }
            }
        }
        let at = |x: f64, z: f64| [x, 0.0, z];
        Plot::new(self, g, at(0.0, -24.0), 0.0).hall(tongue, false);
        // From the gate past the cars, along the forecourt
        g.venue.street(&[at(0.0, -40.0), at(0.0, -43.0), at(0.0, -66.0)], false);
        g.venue.street(&[at(-60.0, -43.0), at(-30.0, -43.0), at(0.0, -43.0), at(30.0, -43.0), at(60.0, -43.0)], false);
        for s in [-1.0, 1.0] {
            // Out to the other ships and the edge of the water
            let k = g.venue.join(at(s * 24.0, -27.0), 3.0);
            let ids = g.venue.street(&[at(s * 26.0, -20.0), at(s * 26.0, -4.0), at(s * 26.0, 6.0), at(s * 26.0, 68.0), at(0.0, 70.0)], false);
            if let Some(k) = k {
                g.venue.link(k, ids[0]);
            }
            g.venue.street(&[at(s * 26.0, 6.0), at(s * 46.0, 8.0), at(s * 88.0, 8.0)], false);
            g.venue.street(&[at(s * 26.0, 68.0), at(s * 60.0, 70.0), at(s * 100.0, 70.0)], false);
            g.venue.street(&[at(s * 26.0, -4.0), at(s * 14.0, -4.0), at(0.0, -4.0)], false);
            let mut lot = Plot::new(self, g, at(0.0, 22.0), 0.0);
            lot.berth(s * 46.0, 0.0);
            lot.berth(s * 88.0, 0.0);
            Plot::new(self, g, at(s * 13.0, 6.0), PI).house(7.0, 5.0, if s < 0.0 { Facility::Cafe } else { Facility::Grocery }, if s < 0.0 { 0.31 } else { 0.63 }, WHITE, mat::PAINT, tongue, false);
            let mut lot = Plot::new(self, g, at(s * 60.0, 74.5), 0.0);
            for i in 0..4 {
                let x = -30.0 + 20.0 * i as f64;
                if i % 2 == 0 {
                    lot.bench(x, 0.0, 4, 1.0, false);
                } else {
                    lot.perch(x, 1.4, (0.1, 1.0), Pose::Stand, false);
                    lot.perch(x + 0.8, 1.4, (-0.2, 1.0), Pose::Stand, false);
                }
            }
            lot.part((-50.0, 50.0), (1.0, 1.08), (2.7, 2.8), STEEL, mat::PAINT);
            for i in 0..=25 {
                let x = -50.0 + 4.0 * i as f64;
                lot.part((x - 0.04, x + 0.04), (0.0, 1.0), (2.7, 2.8), STEEL, mat::PAINT);
            }
            lot.solid((-50.0, 50.0), (0.0, 1.1), (2.65, 2.85));
            for (x, z) in [(66.0, -4.0), (66.0, 48.0), (108.0, 48.0)] {
                let mut m = Plot::new(self, g, at(s * x, z), 0.0);
                m.wall((-0.25, 0.25), (0.0, 18.0), (-0.25, 0.25), STEEL, mat::PAINT);
                m.part((-2.2, 2.2), (18.0, 19.0), (-0.5, 0.5), [1.0, 0.96, 0.86], mat::GLOW);
            }
        }
        self.launch_pad(g, 42.0);
        self.tower(g, 88.0, -28.0);
        self.hangar(g, -88.0, -26.0);
    }

    fn launch_pad(&self, g: &mut StructureGeo, z: f64) {
        let mut p = Plot::new(self, g, [0.0, 0.0, z], 0.0);
        p.build(|b| b.add_frustum(0.0, 0.0, 0.0, 2.2, 19.0, 17.0, 24, [0.50, 0.50, 0.49], mat::PAINT, true));
        p.solid((-13.0, 13.0), (0.0, 2.2), (-13.0, 13.0));
        for i in 0..12 {
            let a = i as f64 * PI / 6.0;
            let (x, z) = (15.5 * a.sin(), 15.5 * a.cos());
            p.part((x - 0.4, x + 0.4), (2.2, 2.5), (z - 0.4, z + 0.4), [1.0, 0.55, 0.14], mat::GLOW);
        }
        let (white, neon) = ([0.86, 0.87, 0.88], self.neon);
        p.p.y += 2.2;
        p.build(|b| rocket(b, 0.72, white, neon));
        p.solid((-4.3, 4.3), (0.0, 44.0), (-4.3, 4.3));
        // Service tower with its arms and a lift
        for (x, z) in [(9.0, -3.0), (15.0, -3.0), (9.0, 3.0), (15.0, 3.0)] {
            p.build(|b| b.add_strut([x, 0.0, z], [x, 47.0, z], 0.45, [0.74, 0.24, 0.13], mat::PAINT));
        }
        for i in 0..8 {
            let y = 5.8 * (i + 1) as f64;
            p.part((8.6, 15.4), (y - 0.3, y), (-3.4, 3.4), STEEL, mat::PAINT);
            p.build(|b| {
                b.add_strut([9.0, y - 5.8, 3.0], [15.0, y - 0.3, 3.0], 0.2, [0.74, 0.24, 0.13], mat::PAINT);
                b.add_strut([9.0, y - 5.8, -3.0], [15.0, y - 0.3, -3.0], 0.2, [0.74, 0.24, 0.13], mat::PAINT);
            });
            if i % 3 == 2 {
                p.part((3.4, 9.0), (y - 1.0, y - 0.3), (-0.8, 0.8), STEEL, mat::PAINT);
            }
            p.part((14.9, 15.5), (y, y + 0.35), (-0.2, 0.2), WARM, mat::GLOW);
        }
        p.part((11.2, 12.8), (47.0, 49.5), (-0.8, 0.8), [1.0, 0.08, 0.05], mat::BEACON);
        p.solid((8.6, 15.4), (0.0, 47.0), (-3.4, 3.4));
    }

    fn tower(&self, g: &mut StructureGeo, x: f64, z: f64) {
        let mut p = Plot::new(self, g, [x, 0.0, z], 0.0);
        p.build(|b| {
            b.add_frustum(0.0, 0.0, 0.0, 40.0, 4.6, 3.2, 16, WHITE, mat::PAINT, false);
            b.add_frustum(0.0, 0.0, 38.0, 42.0, 3.4, 7.4, 16, STEEL, mat::PAINT, false);
            b.add_frustum(0.0, 0.0, 42.0, 46.0, 7.4, 8.4, 16, GLASS, mat::HULL, false);
            b.add_frustum(0.0, 0.0, 46.0, 47.2, 9.0, 8.0, 16, WHITE, mat::PAINT, true);
            b.add_frustum(0.0, 0.0, 43.0, 43.3, 7.75, 7.8, 16, WARM, mat::GLOW, false);
            b.add_strut([0.0, 47.0, 0.0], [0.0, 60.0, 0.0], 0.25, STEEL, mat::PAINT);
            b.add_box(-0.4, 0.4, 60.0, 60.9, -0.4, 0.4, [1.0, 0.08, 0.05], mat::BEACON);
        });
        for i in 0..8 {
            let y = 4.0 + 4.2 * i as f64;
            p.part((-1.0, 1.0), (y, y + 1.6), (4.0 - 0.05 * y, 4.75 - 0.032 * y), GLASS, mat::PAINT);
        }
        p.solid((-3.8, 3.8), (0.0, 47.0), (-3.8, 3.8));
        p.wall((-13.0, 13.0), (0.0, 5.0), (-9.0, -4.8), WHITE, mat::PAINT);
        for i in 0..6 {
            let x = -11.2 + 4.1 * i as f64;
            p.part((x, x + 2.4), (1.2, 3.4), (-9.05, -9.0), GLASS, mat::PAINT);
        }
    }

    fn hangar(&self, g: &mut StructureGeo, x: f64, z: f64) {
        let mut p = Plot::new(self, g, [x, 0.0, z], 0.0);
        let (w, d, n) = (17.0, 17.0, 10);
        let arch = |i: i32| { let a = PI * i as f64 / n as f64; (w * a.cos(), 3.0 + 11.0 * a.sin()) };
        p.build(|b| {
            for i in 0..n {
                let ((x0, y0), (x1, y1)) = (arch(i), arch(i + 1));
                let v = [b.pt(x0, y0, -d), b.pt(x0, y0, d), b.pt(x1, y1, d), b.pt(x1, y1, -d)];
                let (nx, ny) = ((x0 + x1) * 0.5, (y0 + y1) * 0.5 - 3.0);
                let l = nx.hypot(ny);
                let out = b.right.scale(nx / l).add(b.up.scale(ny / l));
                b.push_quad(v[0], v[1], v[2], v[3], out, if i % 2 == 0 { WHITE } else { [0.64, 0.68, 0.72] }, mat::PAINT);
                b.push_quad(v[3], v[2], v[1], v[0], out.neg(), [0.52, 0.54, 0.56], mat::PAINT);
                // Back wall
                let (y, q) = (y0.min(y1), if x0 < x1 { (x0, x1) } else { (x1, x0) });
                b.add_box(q.0, q.1, 0.0, y, -d, -d + 0.3, [0.58, 0.60, 0.62], mat::PAINT);
                b.add_strut([x0, y0, d], [x1, y1, d], 0.5, STEEL, mat::PAINT);
            }
            parked_ship(b, 1.1, [0.82, 0.62, 0.24], [0.3, 0.8, 1.0], 0.4);
        });
        for s in [-1.0, 1.0] {
            let u = if s < 0.0 { (-w - 0.3, -w + 0.3) } else { (w - 0.3, w + 0.3) };
            p.wall(u, (0.0, 3.2), (-d, d), [0.60, 0.62, 0.64], mat::PAINT);
            p.solid(u, (3.2, 8.0), (-d, d));
            p.part((s * 7.0 - 0.3, s * 7.0 + 0.3), (12.0, 12.2), (-d + 3.0, d - 3.0), [0.94, 0.97, 1.0], mat::GLOW);
        }
        p.solid((-w, w), (0.0, 12.0), (-d, -d + 0.3));
        p.solid((-w, w), (13.5, 14.2), (-d, d));
        p.solid((-6.0, 6.0), (0.0, 4.0), (-9.0, 9.0));
    }
}
