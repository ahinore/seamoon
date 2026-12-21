# SEAMOON

**Seamless flight & driving from Earth's city streets to the Moon — one continuous true-scale procedural world, powered by Rust + WebAssembly + Raw WebGL2.**

🚀 **[Play Live on GitHub Pages → https://ahinore.github.io/seamoon/](https://ahinore.github.io/seamoon/)**

![Seamoon — Earth-to-Moon automatic voyage (2.5x fast-forward)](docs/seamoon-demo.gif)

*[▶ Watch full-speed 720p video (0:40)](docs/seamoon-demo.mp4)*

[日本語版 README はこちら](README.ja.md)

Seamoon is a real-scale procedural Earth–Moon flight and driving simulator built with **Rust + WebAssembly + Raw WebGL2 (GLSL ES 3.00)**. Drive a physics-simulated buggy through illuminated procedural cities, enter multi-story 3D buildings, cross arched river viaducts and inter-city expressways, take off through volumetric cumulus and cirrus clouds, look back at 2D aerial cities and space-visible golden night lights across Earth's dark hemisphere, cross 384,400 km of cislunar space, and glide smoothly onto sunlit lunar craters with Earth rising dead-center above the horizon — with zero loading screens, zero scene switches, and zero external texture or model downloads.

---

## Highlights

- **True-Scale Continuous Coordinate Space.** Earth radius `6,371 km`, Moon radius `1,737 km`, real `384,400 km` inclined lunar orbit — rendered in a single double-precision floating-origin world (`f64` physics & LOD in Rust, camera-relative `f32` on GPU) with `EXT_clip_control` Reversed-Z (and automatic dynamic Forward-Z fallback for iOS Safari).
- **Ultra-Lightweight Rust + WASM + Raw WebGL2 Engine (~267 KB Total Transfer).** The entire procedural Earth/Moon/city/road/vehicle/LOD engine (`seamoon-core`), Raw WebGL2 renderer (`seamoon-web`), and thin TypeScript shell load in just **3 files (~`266.6 KB` gzipped / ~`774.8 KB` uncompressed)** with zero external textures, 3D models, or CDN dependencies.
- **Modern HDR WebGL2 Pipeline.** `R11F_G11F_B10F` 32-bit HDR FBO, 3-cascade body-anchored Cascaded Shadow Maps (rolling C0/C1/C2 texel-snapped on Earth and the orbiting Moon), continuous CDLOD vertex morphing with 0.25 s look-ahead and adaptive frame-time governor, Karis-weighted HDR Bloom, 8-phase Halton FSR2-style Temporal Anti-Aliasing (TAA), Filmic AgX tonemapping, and FSR RCAS sharpening.
- **Unified 2D-to-3D Procedural Cities, Road Networks & Night Illumination.**
  - **2D City Master Map (`city_map.rs`)**: Each L13 cell first rasterizes a `64×64` 2D urban master plan (concentric Commercial CBD → Commercial Strip → Inner/Suburban Residential → Greenbelt Park → Industrial Park + roads), driving 3D placement 1:1 while planetary 2D city density across `L0..L16` powers both **high-altitude 2D aerial city visibility** and **space-visible NASA Black-Marble night city lights** (visible all the way from the Moon).
  - **Organic Road Networks (`road_net.rs`)**: Procedural streets, inter-city 4-lane expressways, arched concrete river viaducts & piers, and seamless modular 3/4/5/6-way & roundabout intersection prefabs with crosswalks and curbs.
  - **3-Tier Seamless Procedural Architecture (`voxel_city.rs` + `hero_building.rs`)**: 12 architectural archetypes across 6 regional/climate styles seamlessly IGN-crossfading into **full-height enterable 3D Hero Buildings** with grounded slope-conforming stone entrance ramps/stairs, interior lobbies, staircases, furniture, and see-through glass.
  - **1-Draw-Call Streetscape & Real-Time Night Lighting (`street_props.rs` + `CityLightUBO`)**: Live GPU-animated orthogonal traffic lights, streetlamps, colorful commercial neon signs, blue/green directional road signs, stop signs, guardrails, benches, and hydrants; up to 16 nearest 3D streetlamp & neon light sources dynamically illuminate roads, sidewalks, walls, and terrain at dusk/night (zero cost in daylight).
- **Rich Procedural Nature, Atmosphere, Clouds & Oceans.** Hillaire 2020 multi-scattering atmosphere LUTs, 3-lobe Henyey–Greenstein + Monte-Carlo multi-scattering volumetric cumulus & high-altitude wind-streaked cirrus clouds, animated ocean waves with Beer–Lambert underwater optics, 2-tier multi-species branching forests (Conifers & Broadleafs + distant crossed impostors up to `19 km`) with PROSPECT backlit foliage transmission, and single-draw-call 3D wind-animated grass meadows.
- **Realistic Buggy Physics (`B`) & Apollo-Style Automatic Earth ⇄ Moon Voyage (`P`).**
  - **Buggy Mode**: Pacejka tire grip by surface (asphalt / grass / sand / snow), 5-speed automatic transmission, suspension pitch/roll, handbrake drifting (`Space`), turbo (`Shift`), and 3D collision for driving across arched river viaducts and entering buildings.
  - **Automatic Voyage**: 4-stage cinematic flight — coastal climb through clouds, full-globe showcase, sunlit Bézier cislunar transfer with pre-aligned horizon roll, and curved Apollo glideslope landing with half-lit Earth (or Moon) rising dead-center.
- **High-Detail Lunar Surface.** Multi-scale orbital craters visible from Earth seamlessly blend into 5-octave Moon-anchored dusty regolith grit (`64 m` → `0.25 m`), rock flecks, and 3-octave 4096 m-periodic 3D Voronoi micro-craters (`256 m` / `32 m` / `6.4 m`) shaded with Hapke / Lommel–Seeliger lunar reflectance.
- **Desktop & Mobile Touch Ready.** Free Flight (6-DOF in space, auto-leveling below `25 km`), Cruise aircraft mode (`C`), Buggy driving mode (`B`), an **altitude-adaptive wide-area 2D Surface Topographic & City Map** (`R:10 km` on the ground → `R:1,800 km` at `200 km` altitude) / Space Map (`M`), and a dual-thumb touch HUD for iPhone / Android.

### Runtime Download Size

Everything — planets, atmosphere, clouds, oceans, forests, wind-animated grass, 2D/3D procedural cities, road networks, enterable buildings, street props, dynamic night lights, and lunar craters — is generated procedurally at runtime from just **3 files**:

| File | Transfer Size (gzip) | Uncompressed |
|---|---:|---:|
| `index.html` (HTML + CSS) | `2.37 KB` | `7.11 KB` |
| `assets/index-*.js` (UI, input & 2D map) | `10.17 KB` | `29.48 KB` |
| `assets/seamoon_web_bg-*.wasm` (Rust procedural engine, physics, LOD, WebGL2 renderer & all GLSL shaders) | `254.02 KB` | `738.23 KB` |
| **Total (zero external textures/models/CDNs)** | **`~266.6 KB` (`0.26 MB`)** | **`~774.8 KB` (`0.76 MB`)** |

---

## Controls

### Desktop (Keyboard + Mouse)

| Input | Action |
|---|---|
| Click canvas | Capture / release pointer-lock mouse look (`Esc` to release) |
| `W` `A` `S` `D` / Arrow keys | Move / pitch & bank (Cruise) / throttle, brake-reverse & steer (Buggy) |
| `E` / `Q` | Ascend / descend along local up (Flight) |
| `Space` | Ascend (Flight) / **Handbrake drift** (Buggy) |
| `Z` / `X` | Roll left / right (6-DOF space camera) |
| `Shift` / Mouse wheel | Boost / Turbo (Buggy) / adjust speed multiplier |
| `P` | Toggle automatic **Earth ⇄ Moon Voyage** |
| `C` | Toggle **Cruise** flight mode |
| `B` | Toggle surface **Buggy** driving mode |
| `L` | Toggle horizon auto-leveling (auto-disables above `25 km` in space) |
| `T` / `[` `]` | Cycle time of day / adjust sun elevation |
| `V` | Cycle render quality (`Fast` / `Balanced` / `High`) |
| `M` | Toggle altitude-adaptive 2D Surface / Earth–Moon Space Map |
| `H` | Toggle detailed HUD telemetry |

### Mobile / Touch (iPhone / Android)

- **Left thumb virtual stick**: Move / steer
- **Right screen drag**: Smooth camera look
- **Bottom-right buttons**: `↑ 上昇` / `↓ 下降`, `⚡ 加速`, `x2 速度`
- **Top-right quick bar**: `月⇄地球` (Voyage), `クルーズ` (Cruise), `バギー` (Buggy), `雲` (Clouds toggle), `水平` (Auto-level), `時間` (Sun), `画質` (Quality), `地図` (2D Map), `詳細` (HUD)

---

## URL Parameters

| Parameter | Description |
|---|---|
| *(none)* | Spawn on sunlit Earth looking up toward the Moon |
| `?mode=voyage` | Start the Earth → Moon automatic voyage immediately |
| `?mode=cruise` | Start in Cruise flight mode |
| `?mode=buggy` | Start in Surface Buggy mode |
| `?moon=1` | Spawn directly on the sunlit lunar surface looking at half-lit Earth |
| `?lat=44.365&lon=-120.595&alt=350` | Teleport to specific Earth latitude/longitude/altitude (m), optional `&hdg=` & `&pitch=` (deg) |
| `?sunElev=-16` | Set initial solar elevation angle (degrees; negative for night cities) |
| `?touch=1` / `?touch=0` | Force mobile touch UI on / off |
| `?revz=0` | Force Forward-Z depth path (for testing iOS Safari fallback) |
| `?profile=0` | Disable local-only frame profiler telemetry |

---

## Architecture

| Path | Responsibility |
|---|---|
| `crates/seamoon-core/src/math.rs` | `f64`/`f32` vectors, quaternions, camera basis, Reversed-Z / Forward-Z projection |
| `crates/seamoon-core/src/noise.rs` | Deterministic 3D gradient/value FBM & ridged noise |
| `crates/seamoon-core/src/terrain.rs` | Earth elevation, biomes, canyons, slope-aware rivers, forests & urban zones |
| `crates/seamoon-core/src/moon.rs` & `moon_orbit.rs` | Lunar heightfield, multi-scale craters, regolith albedo & 5.14° inclined orbit |
| `crates/seamoon-core/src/tiles.rs` & `lod.rs` | Cube-sphere quadtree LOD (`L0..L16`), CDLOD morphing, vertical skirts, look-ahead & cache protection |
| `crates/seamoon-core/src/city_map.rs` | Unified `64×64` 2D City Master Map (zoning, roads, density, night lights) + planetary `L0..L16` city density |
| `crates/seamoon-core/src/road_net.rs` | Organic street networks, inter-city expressways, arched river viaducts, 3–6-way & roundabout prefabs, road/building colliders |
| `crates/seamoon-core/src/voxel_city.rs` | 6 regional architectural styles & 12 greedy-meshed procedural voxel building archetypes |
| `crates/seamoon-core/src/hero_building.rs` | Full-height enterable 3D Hero Buildings, interiors, glass & slope-grounded entrance ramps/stairs |
| `crates/seamoon-core/src/street_props.rs` | 1-draw-call streetscape props (live traffic lights, streetlamps, neon/guide signs, guardrails, benches) + 3D night light emitters |
| `crates/seamoon-core/src/scatter.rs` | Canonical L13-anchored forest groves, 2D-map-driven cities, roads, props & wide-area 2D surface map sampler |
| `crates/seamoon-core/src/vehicle.rs` | Pacejka tire & suspension Buggy physics, 5-speed transmission, handbrake drifting & viaduct collision |
| `crates/seamoon-core/src/flight.rs` | Free 6-DOF, Cruise, Buggy integration & 4-stage Apollo Bézier Earth ⇄ Moon Voyage |
| `crates/seamoon-web/src/shaders.rs` | All GLSL ES 3.00 shaders (Earth, Ocean, Moon, Sky, Clouds, Forests, Grass, Roads, Buildings, Props, City Lights, Bloom, TAA, AgX, RCAS) |
| `crates/seamoon-web/src/atmosphere.rs` | Hillaire 2020 Transmittance, Multi-Scattering & Sky-View LUT passes |
| `crates/seamoon-web/src/shadows.rs` | 3-cascade body-anchored Cascaded Shadow Map renderer & `ShadowUBO` |
| `crates/seamoon-web/src/gpu_tiles.rs` | Cube-sphere GPU tile VAO/VBO cache & eviction |
| `crates/seamoon-web/src/gpu_scatter.rs` | Multi-tier instanced forest/building/road/prop/hero batching & nearest-16 `CityLightUBO` collector |
| `crates/seamoon-web/src/grass.rs` | Single-draw-call 3D wind-animated instanced grass ring |
| `crates/seamoon-web/src/renderer.rs` | Raw WebGL2 `FrameUBO`/`ShadowUBO`/`CityLightUBO` HDR renderer, adaptive governor, Bloom, TAA & RCAS pipeline |
| `web/main.ts` & `web/navMap.ts` | Thin TypeScript shell, desktop/touch input, HUD & altitude-adaptive 2D Surface/Space Map |

---

## Local Development & Build

Prerequisites:
- **Rust** (`rustup target add wasm32-unknown-unknown`)
- **`wasm-bindgen-cli`** (`0.2.100`, matching `Cargo.lock`)
- **Node.js 20+**

```bash
git clone https://github.com/ahinore/seamoon.git
cd seamoon
npm install
npm run build:wasm
npm run dev
```

For a production build (`dist/`):

```bash
npm run build
npm run preview
```

Run Rust unit tests:

```bash
cargo test -p seamoon-core --release
```

---

## License

[MIT](LICENSE)
