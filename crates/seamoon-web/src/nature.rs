//! Weather and other passing things: rain, snow, sand, petals, leaves, fireflies, bubbles, smoke, steam, mist, aurora.

use seamoon_core::biome::{warmth, Biome, Site};
use seamoon_core::flight::FlightSim;
use seamoon_core::math::{smoothstep, DVec3};
use seamoon_core::terrain::R_EARTH;
use seamoon_core::wild::{live_volcano, site_at};
use web_sys::{WebGl2RenderingContext as GL, WebGlProgram, WebGlUniformLocation, WebGlVertexArrayObject};

use crate::gl_utils::link_program;
use crate::shaders::{nature_fs, nature_vs};

/// Kinds of particles around the camera, as in `nature_vs`.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Air { Rain = 1, Snow, Sand, Petals, Leaves, Fireflies, Plankton, Bubbles, Ash, Pollen, DeepGlow }

/// What the player asked for in the menu.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Wish { Auto, Clear, Rain, Snow, Sand, Mist }

pub struct Nature {
    prog: WebGlProgram,
    u_kind: Option<WebGlUniformLocation>,
    u_plume: Option<WebGlUniformLocation>,
    u_size: Option<WebGlUniformLocation>,
    u_sea: [Option<WebGlUniformLocation>; 2],
    site: Option<(DVec3, Site, Biome)>,
    clock: f64,
    pub wish: Wish,
    /// Water that the menu adds to the weather or takes from it, g/kg.
    wished: f64,
    /// Eased strengths: rain, snow, sand, mist.
    now: [f64; 4],
    fine: [f64; 6],
    /// Colour and density per km of the mist.
    pub mist: [f32; 4],
    /// Aurora, rainbow, lightning, height of the mist layer (km).
    pub sky: [f32; 4],
    volcano: Option<DVec3>,
}

impl Nature {
    pub fn new(gl: &GL) -> Result<Self, String> {
        let prog = link_program(gl, &nature_vs(), &nature_fs(), "nature")?;
        gl.use_program(Some(&prog));
        for (n, unit) in [("uSeaWay", crate::gpu_sea::WAY_UNIT), ("uSeaSlope", crate::gpu_sea::SLOPE_UNIT)] {
            gl.uniform1i(gl.get_uniform_location(&prog, n).as_ref(), unit);
        }
        Ok(Self {
            u_sea: ["uSeaPlane", "uSeaAt"].map(|n| gl.get_uniform_location(&prog, n)),
            u_kind: gl.get_uniform_location(&prog, "uKind"),
            u_plume: gl.get_uniform_location(&prog, "uPlume"),
            u_size: gl.get_uniform_location(&prog, "uViewSize"),
            prog,
            site: None,
            clock: 0.0,
            wish: Wish::Auto,
            wished: 0.0,
            now: [0.0; 4],
            fine: [0.0; 6],
            mist: [0.0; 4],
            sky: [0.0; 4],
            volcano: None,
        })
    }

    pub fn program(&self) -> &WebGlProgram {
        &self.prog
    }

    /// How hard it blows, 0..1.
    pub fn gale(&self) -> f64 {
        self.now[0].max(self.now[1]).max(self.now[2])
    }

    pub fn update(&mut self, sim: &FlightSim, sun_h: f64, under_roof: bool) {
        let dt = (sim.sim_time - self.clock).clamp(0.0, 0.5);
        self.clock = sim.sim_time;
        let wished = match self.wish { Wish::Rain | Wish::Snow => 0.70, Wish::Clear => -0.60, _ => 0.0 };
        self.wished += (wished - self.wished) * (dt * 0.6).min(1.0);
        if sim.on_moon || sim.altitude_m > 60_000.0 {
            self.mist[3] = 0.0;
            self.sky = [0.0; 4];
            (self.now, self.fine, self.volcano, self.site) = ([0.0; 4], [0.0; 6], None, None);
            return;
        }
        let d = sim.cam_abs.normalize();
        let stale = self.site.as_ref().map_or(true, |s| s.0.dist(d) * R_EARTH > 25.0);
        let first = self.site.is_none();
        if stale {
            let s = seamoon_core::settlement::roughly(|| site_at(d));
            let b = s.biome();
            self.site = Some((d, s, b));
            // Seen from afar, too
            self.volcano = live_volcano(d).map(|v| v.0);
        }
        let Some((_, s, b)) = self.site.as_ref() else { return };
        let (b, warm) = (*b, warmth(d.y, s.h.max(0.0)));
        let night = 1.0 - smoothstep(-0.12, 0.02, sun_h);
        let bad = seamoon_core::wind::storm(d, sim.sim_time);
        let dry = matches!(b, Biome::Dunes | Biome::Badlands | Biome::SaltPan | Biome::Savanna | Biome::Steppe);
        let cold = smoothstep(0.24, 0.16, warm);
        let (mut rain, mut snow, mut sand, mut fog) = (0.0, 0.0, 0.0, 0.0);
        match self.wish {
            Wish::Clear => {}
            Wish::Rain => rain = 1.0,
            Wish::Snow => snow = 1.0,
            Wish::Sand => sand = 1.0,
            Wish::Mist => fog = 1.0,
            Wish::Auto => {
                // Over the ice a little of it falls from thinner clouds, too
                snow = bad.max(if b == Biome::IceCap { 0.25 * smoothstep(0.46, 0.53, seamoon_core::wind::systems(d, sim.sim_time)) } else { 0.0 }) * cold;
                if matches!(b, Biome::Dunes | Biome::SaltPan) {
                    sand = bad;
                } else if !dry {
                    rain = bad * (1.0 - cold) * if b == Biome::Rainforest { 1.0 } else { 0.85 };
                }
                // Mist lies in the low sun
                let low = smoothstep(0.32, 0.02, sun_h);
                fog = match b {
                    Biome::Marsh | Biome::Mangrove => 0.30 + 0.45 * low,
                    Biome::Rainforest => 0.16 + 0.35 * low,
                    Biome::Bamboo | Biome::LakeShore | Biome::Taiga => 0.10 + 0.35 * low,
                    Biome::Blossom | Biome::Autumn | Biome::Woods | Biome::Meadow => 0.16 * low,
                    _ => 0.0,
                };
            }
        }
        let ease = if first { 1.0 } else { (dt * 0.6).min(1.0) };
        for (n, v) in self.now.iter_mut().zip([rain, snow, sand, fog]) {
            *n += (v - *n) * ease;
        }
        // Small things in the air
        let low = smoothstep(70.0, 30.0, sim.agl_m);
        let wet = sim.altitude_m < 0.0;
        let deep = smoothstep(-90.0, -220.0, sim.altitude_m);
        let ash = self.volcano.map_or(0.0, |v| smoothstep(6_000.0, 1_500.0, v.dist(d) * R_EARTH));
        let fine = [
            if b == Biome::Blossom { low } else { 0.0 },
            if b == Biome::Autumn { low } else { 0.0 },
            if matches!(b, Biome::Marsh | Biome::LakeShore | Biome::Meadow | Biome::Woods | Biome::Bamboo | Biome::Rainforest | Biome::Blossom) && warm > 0.35 { night * low } else { 0.0 },
            if matches!(b, Biome::Woods | Biome::Meadow | Biome::Rainforest | Biome::Bamboo | Biome::LakeShore) { low * (1.0 - night) * (1.0 - rain) } else { 0.0 },
            ash,
            deep,
        ];
        for (n, v) in self.fine.iter_mut().zip(fine) {
            *n += (v - *n) * ease;
        }
        let [rain, snow, sand, fog] = self.now;
        let day = smoothstep(-0.12, 0.2, sun_h) as f32;
        let mix = |a: [f64; 3], b: [f64; 3], t: f64| [0, 1, 2].map(|k| a[k] + (b[k] - a[k]) * t);
        // Water drops are grey, sand is ochre
        let c = mix([0.50, 0.55, 0.60], [0.62, 0.42, 0.22], sand / (sand + rain + snow + fog + 1e-6));
        // From high up it is only one patch of the land
        let density = (1.0 - smoothstep(6_000.0, 25_000.0, sim.altitude_m)) * (rain * 0.85 + snow * 1.6 + sand * 7.0 + fog * 2.4);
        self.mist = [c[0] as f32 * (0.010 + day), c[1] as f32 * (0.013 + day), c[2] as f32 * (0.020 + day), if wet { 0.0 } else { density as f32 }];
        let flash = {
            let k = (sim.sim_time * 0.13).floor();
            let r = |n: f64| ((k * 12.9898 + n * 78.233).sin() * 43758.5453).fract().abs();
            let t = (sim.sim_time * 0.13).fract() / 0.13 - r(1.0) * 6.0;
            if rain > 0.6 && r(2.0) < 0.5 && (0.0..0.5).contains(&t) { (-t * 9.0).exp() + 0.7 * (-(t - 0.18).abs() * 26.0).exp() } else { 0.0 }
        };
        let lat = d.y.abs().asin().to_degrees();
        self.sky = [
            (smoothstep(54.0, 64.0, lat) * night * (1.0 - 0.9 * (rain + snow).min(1.0))) as f32,
            (smoothstep(0.10, 0.45, rain) * smoothstep(0.02, 0.10, sun_h) * smoothstep(0.68, 0.45, sun_h) * (1.0 - smoothstep(0.75, 0.95, rain) * 0.4)) as f32,
            if under_roof { flash as f32 * 0.3 } else { flash as f32 },
            (0.05 + 0.6 * rain.max(snow) + 0.12 * sand) as f32,
        ];
    }

    pub fn biome(&self) -> Option<Biome> {
        self.site.as_ref().map(|s| s.2)
    }

    /// Water that the menu adds to the weather or takes from it, g/kg. The weather itself has its own place on the globe
    /// (`wind::systems`), wherever the eye is.
    pub fn damp(&self) -> f64 {
        self.wished
    }

    /// Rain, snow, sand and mist, 0..1.
    pub fn strength(&self) -> [f64; 4] {
        self.now
    }

    /// Direction from the middle of the Earth.
    pub fn volcano(&self) -> Option<DVec3> {
        self.volcano
    }

    /// How close a river or a lake is, 0..1.
    pub fn fresh_water(&self) -> f64 {
        self.site.as_ref().map_or(0.0, |s| s.1.river.max(if s.1.lake.is_some() { 0.45 } else { 0.0 }))
    }

    pub fn label(&self) -> String {
        format!("{:?} {:.2?} {:.2?} volcano {}", self.site.as_ref().map(|s| s.2), self.now, self.fine, self.volcano.is_some())
    }

    /// Everything see-through, back to front as far as that matters, over the finished picture (small moving things
    /// would not survive temporal smoothing). `vents` as in `Wild`.
    #[allow(clippy::too_many_arguments)]
    pub fn draw(&self, gl: &GL, size: (i32, i32), empty: &WebGlVertexArrayObject, sim: &FlightSim, vents: &[(DVec3, f64, bool)], surf: &[(DVec3, f64)], spray: &[DVec3], under_roof: bool, mobile: bool, waves: bool) -> usize {
        if sim.on_moon || sim.altitude_m > 30_000.0 {
            return 0;
        }
        let wet = sim.altitude_m < 0.0;
        let few = if mobile { 0.4 } else { 1.0 };
        gl.use_program(Some(&self.prog));
        gl.uniform2f(self.u_size.as_ref(), size.0 as f32, size.1 as f32);
        gl.bind_vertex_array(Some(empty));
        gl.enable(GL::BLEND);
        gl.blend_func(GL::ONE, GL::ONE_MINUS_SRC_ALPHA);
        let gale = self.now[0].max(self.now[1]);
        // Only over deep water, and not from far above it
        let blown = if waves && !wet && sim.altitude_m < 260.0 {
            let d = sim.cam_abs.normalize();
            let deep = -seamoon_core::terrain::terrain_height(d.x, d.y, d.z, 60.0);
            smoothstep(8.0, 40.0, deep) * smoothstep(13.0, 21.0, sim.sea.blows()) * smoothstep(260.0, 120.0, sim.altitude_m)
        } else {
            0.0
        };
        if blown > 0.02 {
            let (plane, at) = crate::gpu_sea::GpuSea::planes(sim);
            gl.uniform4fv_with_f32_array(self.u_sea[0].as_ref(), &plane);
            gl.uniform2fv_with_f32_array(self.u_sea[1].as_ref(), &at);
        }
        let mut calls = 0;
        let mut plume = |kind: i32, at: DVec3, size: f64, n: i32, k: f64| {
            let r = at.sub(sim.origin).to_f32();
            gl.uniform4f(self.u_kind.as_ref(), kind as f32, k as f32, n as f32, sim.agl_m as f32);
            gl.uniform4f(self.u_plume.as_ref(), r[0], r[1], r[2], size as f32);
            gl.draw_arrays_instanced(GL::TRIANGLES, 0, 6, n);
            calls += 1;
        };
        if let Some(v) = self.volcano.filter(|_| !wet) {
            let h = seamoon_core::terrain::terrain_height(v.x, v.y, v.z, 0.0);
            let at = v.scale(R_EARTH + h + 20.0);
            if at.dist(sim.cam_abs) < 60_000.0 {
                plume(20, at, 1.0, 90, 1.0);
                plume(23, at, 1.0, 120, 1.0);
            }
        }
        if !wet {
            for p in spray.iter().filter(|p| p.dist(sim.cam_abs) < 25_000.0) {
                plume(24, *p, 1.0, if mobile { 9 } else { 16 }, 1.0);
            }
        }
        if !wet && !mobile {
            for (p, wide) in surf.iter().rev() {
                plume(25, *p, *wide, if p.dist(sim.cam_abs) < 90.0 { 420 } else { 200 }, 1.0 + 0.7 * gale);
            }
        }
        if blown > 0.02 {
            plume(26, sim.origin, 1.0, if mobile { 6_000 } else { 40_000 }, blown);
        }
        for (p, size, smoker) in vents.iter().rev() {
            if *smoker {
                plume(22, p.add(p.normalize().scale(size * 0.97)), *size, 46, 1.0);
            } else {
                plume(21, *p, *size, 60, 1.0);
            }
        }
        if !under_roof && sim.agl_m < 3_500.0 {
            let mut around = |kind: Air, n: f64, k: f64| {
                if k > 0.02 {
                    plume(kind as i32, sim.origin, 0.0, (n * few * if n > 1000.0 { k } else { 1.0 }) as i32, k);
                }
            };
            if wet {
                around(Air::Plankton, 900.0, 1.0);
                around(Air::Bubbles, 70.0, 1.0 - self.fine[5]);
                around(Air::DeepGlow, 260.0, self.fine[5]);
            } else {
                around(Air::Pollen, 220.0, self.fine[3]);
                around(Air::Petals, 420.0, self.fine[0]);
                around(Air::Leaves, 130.0, self.fine[1]);
                around(Air::Ash, 700.0, self.fine[4]);
                around(Air::Fireflies, 240.0, self.fine[2]);
                around(Air::Sand, 1800.0, self.now[2]);
                around(Air::Snow, 7000.0, self.now[1]);
                around(Air::Rain, 6000.0, self.now[0]);
            }
        }
        gl.disable(GL::BLEND);
        calls
    }
}
