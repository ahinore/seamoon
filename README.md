# SEAMOON

**Seamless flight from Earth's surface to the Moon — one continuous true-scale procedural world, powered by Rust + WebAssembly + Raw WebGL2.**

🚀 **[Play Live on GitHub Pages → https://ahinore.github.io/seamoon/](https://ahinore.github.io/seamoon/)**

![Seamoon — Earth-to-Moon automatic voyage (2.5x fast-forward)](docs/seamoon-demo.gif)

*[▶ Watch full-speed 720p video (0:40)](docs/seamoon-demo.mp4)*

[日本語版 README はこちら](README.ja.md)

Seamoon is a real-scale procedural Earth–Moon flight simulator built with **Rust + WebAssembly + Raw WebGL2 (GLSL ES 3.00)**. Take off from a sunlit Earth coastline with volumetric clouds, oceans, forests, rivers, canyons, and 3D cities, climb into orbit to view the whole planet, cross 384,400 km of cislunar space, and glide smoothly onto sunlit lunar craters with Earth rising dead-center above the horizon — with zero loading screens, zero scene switches, and zero texture downloads.

---

## Highlights

- **True-Scale Continuous Coordinate Space.** Earth radius `6,371 km`, Moon radius `1,737 km`, real `384,400 km` lunar orbit — rendered in a single double-precision floating-origin world (`f64` physics & LOD in Rust, camera-relative `f32` on GPU) with `EXT_clip_control` Reversed-Z (and automatic dynamic Forward-Z fallback for iOS Safari).
- **Ultra-Lightweight Rust + WASM + Raw WebGL2 Engine (~119 KB Total Transfer).** The entire terrain/moon/LOD/physics engine (`seamoon-core`), GLSL ES 3.00 renderer (`seamoon-web`), and TypeScript shell load in just **3 files (~`118.5 KB` gzipped / ~`342.5 KB` uncompressed)** with zero external textures, models, or CDN assets — driving a `R11F_G11F_B10F` 32-bit HDR pipeline with single-pass Filmic AgX tonemapping.
- **Apollo-Style Automatic Earth ⇄ Moon Voyage (`P`).** One button launches a continuous 4-stage cinematic flight:
  1. Coastal climb through volumetric cumulus clouds into the stratosphere
  2. Full-globe showcase of the departure world
  3. Sunlit curved Bézier cislunar transfer with smooth pre-aligned horizon roll
  4. Curved Apollo glideslope descent with level horizon so half-lit Earth (or Moon) with its bright half on top rises cleanly into dead-center on touchdown
- **Physically Based Atmosphere, Volumetric Clouds & Underwater Optics.** Hillaire 2020 multi-scattering atmosphere LUTs (Transmittance, Multi-Scatter, Sky-View), low-res Nyquist-filtered volumetric cumulus clouds, animated multi-octave ocean waves, and Beer–Lambert underwater optics with caustics and Snell's window when diving beneath the sea.
- **Procedural World & Batched GPU Instancing.** Continents, alpine ridges, canyons, slope-aware rivers, coastal plains, forests, and 3D procedural cities are generated deterministically from noise; trees and buildings render in 2 batched `drawElementsInstanced` calls anchored to canonical LOD cells.
- **High-Detail Lunar Surface.** Multi-scale orbital craters visible from Earth seamlessly blend into 5-octave Moon-anchored dusty regolith grit (`64 m` → `0.25 m`), rock flecks, and 3-octave 4096 m-periodic 3D Voronoi micro-craters (`256 m` / `32 m` / `6.4 m`) shaded with Hapke / Lommel–Seeliger lunar reflectance.
- **Desktop & Mobile Touch Ready.** Includes Free Flight (6-DOF in space, auto-leveling below `25 km`), Cruise aircraft mode (`C`), terrain-tilting Surface Buggy (`B`), a live 2D Topographic Surface / Space Map (`M`), and a dual-thumb mobile touch HUD for iPhone / Android.

### Runtime Download Size

Everything — planets, atmosphere, volumetric clouds, oceans, forests, cities, and lunar craters — is generated procedurally at runtime from just **3 files** (smaller than a single typical web photo):

| File | Transfer Size (gzip) | Uncompressed |
|---|---:|---:|
| `index.html` (HTML + CSS) | `2.4 KB` | `7.1 KB` |
| `assets/index-*.js` (UI, input & 2D map) | `8.8 KB` | `26.1 KB` |
| `assets/seamoon_web_bg-*.wasm` (Rust engine, physics, LOD & all GLSL shaders) | `107.3 KB` | `309.4 KB` |
| **Total (zero external textures/models/CDNs)** | **`~118.5 KB` (`0.12 MB`)** | **`~342.5 KB` (`0.33 MB`)** |

---

## Controls

### Desktop (Keyboard + Mouse)

| Input | Action |
|---|---|
| Click canvas | Capture / release pointer-lock mouse look (`Esc` to release) |
| `W` `A` `S` `D` / Arrow keys | Move / pitch & bank (Cruise) / drive & steer (Buggy) |
| `E` (`Space`) / `Q` | Ascend / descend along local up |
| `Z` / `X` | Roll left / right (6-DOF space camera) |
| `Shift` / Mouse wheel | Boost / adjust speed multiplier |
| `P` | Toggle automatic **Earth ⇄ Moon Voyage** |
| `C` | Toggle **Cruise** flight mode |
| `B` | Toggle surface **Buggy** driving mode |
| `L` | Toggle horizon auto-leveling (auto-disables above `25 km` in space) |
| `T` / `[` `]` | Cycle time of day / adjust sun elevation |
| `V` | Cycle render quality (`Low` / `Balanced` / `High`) |
| `M` | Toggle 2D Surface Topographic / Earth–Moon Space Map |
| `H` | Toggle detailed HUD telemetry |

### Mobile / Touch (iPhone / Android)

- **Left thumb virtual stick**: Move / steer
- **Right screen drag**: Smooth camera look
- **Bottom-right buttons**: `↑ 上昇` / `↓ 下降`, `⚡ 加速`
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
| `?lat=35.6&lon=139.7&alt=500` | Teleport to specific Earth latitude/longitude/altitude (m) |
| `?sunElev=15` | Set initial solar elevation angle (degrees) |
| `?touch=1` / `?touch=0` | Force mobile touch UI on / off |
| `?revz=0` | Force Forward-Z depth path (for testing iOS Safari fallback) |

---

## Architecture

| Path | Responsibility |
|---|---|
| `crates/seamoon-core/src/math.rs` | `f64`/`f32` vectors, quaternions, camera basis, Reversed-Z / Forward-Z projection |
| `crates/seamoon-core/src/noise.rs` | Deterministic 3D gradient/value FBM & ridged noise |
| `crates/seamoon-core/src/terrain.rs` | Earth elevation, biomes, canyons, slope-aware rivers, forests & urban zones |
| `crates/seamoon-core/src/moon.rs` & `moon_orbit.rs` | Lunar heightfield, multi-scale craters, regolith albedo & 5.14° inclined orbit |
| `crates/seamoon-core/src/tiles.rs` & `lod.rs` | Cube-sphere quadtree LOD (levels `0..16`), skirts, ancestor/sibling cache protection |
| `crates/seamoon-core/src/flight.rs` | Free 6-DOF, Cruise, Buggy & 4-stage Apollo Bézier Earth ⇄ Moon Voyage |
| `crates/seamoon-core/src/scatter.rs` | Canonical L13-anchored procedural forest trees & 3D city building instances |
| `crates/seamoon-web/src/shaders.rs` | All GLSL ES 3.00 shaders (Earth, Ocean, Moon, Sky, Clouds, Trees, Buildings, AgX) |
| `crates/seamoon-web/src/atmosphere.rs` | Hillaire 2020 Transmittance, Multi-Scattering & Sky-View LUT passes |
| `crates/seamoon-web/src/renderer.rs` | Raw WebGL2 `FrameUBO` HDR renderer, tile upload budgets & FBO pipeline |
| `web/main.ts` & `web/navMap.ts` | Thin TypeScript shell, desktop/touch input, HUD & 2D Surface/Space Map |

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

---

## License

[MIT](LICENSE)
