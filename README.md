# SEAMOON

**Walk, drive, dive and fly a true-scale Earth in your browser, and carry on all the way to the Moon.**

🚀 **[Play now → https://ahinore.github.io/seamoon/](https://ahinore.github.io/seamoon/)** (nothing to install, desktop and mobile, about 2683 KB to load)

✨ **[Play in high quality → https://ahinore.github.io/seamoon/?gpu=1&quality=high](https://ahinore.github.io/seamoon/?gpu=1&quality=high)** (what a PC gets without any parameters; leaves, grass and flowers close by are drawn with Gaussian splatting, trunks with solid elliptical splats, stones, driftwood and corals with splats that melt into each other; for browsers with WebGPU and a fast PC. Without WebGPU the ordinary renderer is used)

[![SEAMOON trailer (silent, sped up)](docs/seamoon-promo.webp)](https://ahinore.github.io/seamoon/seamoon-promo.mp4)

**[▶ Watch the trailer (1:12, 1080p, with music)](https://ahinore.github.io/seamoon/seamoon-promo.mp4)** · [Automatic voyage to the Moon (0:40)](docs/seamoon-demo.mp4) · [日本語版 README](README.ja.md)

From a street corner on Earth to a city on the Moon 384,400 km away, SEAMOON is one continuous world at real size, with no loading screens and no scene changes on the way. Towns, people, forests, seas and space stations are all made by the program as you go. There is not a single image or 3D model file in it.

| ![](docs/shot-city.jpg) | ![](docs/shot-night.jpg) | ![](docs/shot-desert.jpg) |
|:---:|:---:|:---:|
| Big cities full of residents | Neon after dark | Cities of other cultures |
| ![](docs/shot-canyon.jpg) | ![](docs/shot-falls.jpg) | ![](docs/shot-reef.jpg) |
| Great canyons | Falls, and the spaceship | Coral reefs |
| ![](docs/shot-terminal.jpg) | ![](docs/shot-hall.jpg) | ![](docs/shot-moon.jpg) |
| The orbital terminal | A harbour under glass | A Moon city and the Earth |
| ![](docs/shot-river.jpg) | ![](docs/shot-storm.jpg) | ![](docs/shot-snow.jpg) |
| A bank of river stones | A sea in storm | A snowy peak |

### What you can do

- **Walk** through towns, from metropolis to village, whose residents commute, shop and go home. Step into shops, offices and stations, and ride the buses and trains.
- **Ride** five vehicles: car, aircraft, ship, submarine and spaceship. Call one and it comes to you; on the move it changes into another.
- **Explore** 28 environments, from deserts and rainforest to glaciers, coral reefs and the deep sea, with 60 kinds of animals and 47 sights, great canyons and falls, drowned valleys and a great river of the jungle among them.
- **Go to space**: 52 stations, 26 cities on the Moon, 12 named satellites, an asteroid belt and comets. Pick any place from the list and fly there without a break, or board a passenger ship at a spaceport on Earth.
- **Search for ruins** of an unknown people on the Earth and on the Moon: pyramids, giant faces, gates and machines. On the Moon the car becomes a lunar rover.

### First steps

1. [Open the page](https://ahinore.github.io/seamoon/). You start in the air above the Earth. Move with `W` `A` `S` `D`, and click to look around.
2. Choose a town, a natural sight, a Moon city or a station under **行き先** (destinations, `J`) and you fly there.
3. The buttons at the top (`1`–`7`) switch between flying, walking, car, aircraft, ship, submarine and spaceship.
4. Everything else is in the **メニュー** (menu, `Tab`). The interface is in Japanese.

---

## In detail

- **True-Scale Continuous Coordinate Space.** Earth radius `6,371 km`, Moon radius `1,737 km`, real `384,400 km` inclined lunar orbit — rendered in a single double-precision floating-origin world (`f64` physics & LOD in Rust, camera-relative `f32` on GPU) with `EXT_clip_control` Reversed-Z (and automatic dynamic Forward-Z fallback for iOS Safari).
- **Ultra-Lightweight Rust + WASM + Raw WebGL2 Engine (~2683 KB Total Transfer).** The entire procedural Earth/Moon/city/road/vehicle/LOD engine (`seamoon-core`), Raw WebGL2 renderer (`seamoon-web`), and thin TypeScript shell load in just **8 files (~`2730 KB` gzipped / ~`8337 KB` uncompressed)** with zero external textures, 3D models, or CDN dependencies.
- **Modern HDR WebGL2 Pipeline.** `R11F_G11F_B10F` 32-bit HDR FBO, 3-cascade body-anchored Cascaded Shadow Maps and one more for far trees (rolling C0/C1/C2 texel-snapped on Earth and the orbiting Moon), continuous CDLOD vertex morphing with 0.25 s look-ahead and adaptive frame-time governor, Karis-weighted HDR Bloom, 8-phase Halton FSR2-style Temporal Anti-Aliasing (TAA), Filmic AgX tonemapping, and FSR RCAS sharpening.
- **Towns People Live In: Site → Name & Size → 2D Plan → Buildings → Residents.**
  - **Sites, sizes and names (`settlement.rs`)**: Every town's place follows from the terrain alone and gets a generated name. The more flat, wide and well-watered the land, the larger the town: metropolis, city, town or village, which sets its population, area and building count.
  - **2D town plan (`city_plan.rs`)**: Before anything is built, one map fitted to the terrain lays out the built-up area, the commercial, residential, industrial and park districts, streets, railways, stations and plots. Buildings go up until the population has homes and jobs, and the same map serves the distant view, the night lights and the surface map.
  - **Resident simulation (`town_life.rs`)**: Residents have a home and a workplace, commute on foot, by car or by train, and go home again. Cars keep to lanes, signals and safe gaps, give way to each other when turning, and park in marked bays. Clothes, hair and build differ from person to person, pedestrians step around each other, and some people travel to neighbouring towns. Up to 9,000 people are simulated at once and stand for the whole population; an hour lasts 150 real seconds.
  - **Cities of many shapes (`town_shape.rs`)**: Built-up areas stretch along rivers, follow the coast or branch into valleys, so no two outlines are alike. In places several of them join into one huge city.
  - **Regional building cultures (`regional.rs`)**: Eight cultures (Eastern, Desert, Stepped, Northern, Southern, Western, Savanna, Oceanic) differ in their towers and roofs, the colours of walls, roofs and neon, and the sound of city names.
  - **Life inside the buildings (`interior.rs` + `indoors.rs`)**: Twenty kinds of premises (offices, banks, groceries, clothes shops, restaurants, cafes, bookshops, salons, bars, arcades, gyms, clinics, schools, hotels, galleries, markets, homes, apartment lobbies, factories and warehouses), each with several layouts and finishes. Residents walk in from the street through sliding doors without a break, work at desks, browse the shelves and pay at the till, eat, cook or run machines, and walk back out to the street. Upper storeys have tenants of their own, reached by the stairs or the lift (`O`).
  - **Farming, ranching and fishing (`rural.rs`)**: Where the land suits it, towns are surrounded by paddies, fields, orchards, farmyards and ranches, with a fishing harbour on the coast, each with its own barns, silos or market hall, cows, boats and workers.
  - **Languages and scripts (`languages.rs` / `signs.rs`)**: Signs are in Japanese in the east and English in the west; the other six cultures write languages and scripts made up for this world. A trade is called the same all over a culture, and has a pictogram of its own.
  - **On the shore (`seaside.rs`)**: Coastal towns have a container port, a petrochemical complex, a beach resort or a marine park with a big wheel and an aquarium, with people at work or on holiday. Each is tied to its town by a road, and by a railway station where the land allows.
  - **Between towns**: Cities are linked to neighbouring towns by trunk road or railway.
  - **Organic Road Networks (`road_net.rs`)**: Streets from the town plan, inter-city 4-lane expressways, arched concrete river viaducts & piers, and seamless modular 3/4/5/6-way & roundabout intersection prefabs with crosswalks and curbs.
  - **3-Tier Seamless Procedural Architecture (`voxel_city.rs` + `hero_building.rs`)**: 12 architectural archetypes across 6 regional/climate styles seamlessly IGN-crossfading into **full-height enterable 3D Hero Buildings** with grounded slope-conforming stone entrance ramps/stairs, interior lobbies, staircases, furniture, and see-through glass.
  - **Street Furniture & Real-Time Night Lighting (`furniture.rs` + `gpu_items.rs` + `CityLightUBO`)**: About 40 kinds of objects placed to suit the land use: traffic lights, streetlamps, road signs, guardrails, utility poles with wires, bus stops, vending machines, postboxes, bicycles, planters, hedges, fences, sheds, air conditioners, water tanks and solar panels on roofs, playgrounds and gazebos in parks. Each kind has one mesh and takes one instanced draw call; up to 16 nearest 3D streetlamp & neon light sources dynamically illuminate roads, sidewalks, walls, and terrain at dusk/night (zero cost in daylight).
- **Cyberpunk Megacities (`neon_city.rs`).** Large city cores grow into dense tower districts with signs that match what each building is used for (neon tubes, light boxes, painted boards, cloth, bulb letters and more, `signs.rs`), giant screens, skybridges, sagging cables, back alleys and wet streets that mirror the neon. Each city is a compact ~2.5 km island whose skyline peaks at the centre and at three high-rise districts along the ring expressway, stacked in layers: drivable elevated expressways (`skyway.rs`: a ring plus two diameters crossing at different heights), raised pedestrian decks with footbridges, and garden terraces up the towers.
- **People, animals and buildings modelled in detail (`skin.rs` and others).** No photographs and no model files: every shape is computed, fine from close by and lighter farther off.
  - **People (`figure.rs`)**: Bodies built from bones and flesh, with faces, hair, clothes, hats and bags. Knees and elbows bend, and the lower foot stands on the ground.
  - **Animals (`creature.rs` / `critter.rs`)**: 60 kinds, each from the measures of its own skeleton, with hair, feathers, scales and markings.
  - **Towns (`town_shaders.rs` / `monuments.rs` / `works.rs` and others)**: Walls of brick, stone, plaster and tiles, windows with rooms behind them, a great building for each culture (pagoda, domed mosque, stepped pyramid, cathedral and more), stadiums, big wheels, power stations, railway stations, a lane of bars and shopping centres.
  - **Vehicles (`vehicle_body.rs` / `craft_mesh.rs` and others)**: Cars, buses and lorries with curved bodies; a ship, submarine and spaceship with portholes, seams and engine bells.
  - **Plants and rocks (`wild_fine.rs`)**: Close by, bushes have single leaves, cacti ribs and spines, and stone and bark a grain.
- **A Different Wild in Every Place (`biome.rs` / `wild.rs` / `fauna.rs` / `nature.rs`).** Warmth, moisture, height and landform decide between 28 environments, each with its own plants, animals, ground and weather. Mountains change with height, from woods to stunted trees, dwarf shrubs, flowering mats, bare stone and snow, and four parts of the world have plants and animals of their own (zebras and baobabs, cacti and bison, pandas and yaks, running birds).
  - **Environments**: dunes, red badlands, salt flats and oases; rainforest, savanna, meadow, steppe, woods, bamboo, cherry blossom, autumn colours and taiga; marsh, mangrove, lakes and beaches; alpine heights, volcanoes, glaciers, tundra and pack ice; coral reefs, sea grass, kelp forests, sandy floors, the abyss and hot vents.
  - **Living things**: 63 kinds of plants, rocks and corals, and 60 kinds of animals, from elephants and penguins to shoals of fish, humpback whales and the anglerfish of the deep. They walk, swim and fly in groups.
  - **Weather and sky**: rain, snow, sandstorms, mist, lightning, rainbows, aurora, petals, falling leaves, fireflies, and volcanoes with smoke and lava. It follows the environment, or your choice under Weather in the menu. The clouds seen from space are still there on the way down, and rain or snow falls where they are thick.
  - **Sights (`sights.rs`)**: 47 natural places in the list of destinations. At those in the sea the flight ends with a dive.
  - **Great canyons and falls (`wonders.rs`)**: Stepped canyons about 40 km long, and horseshoe falls 1 km wide and 95 m high, with a broad river above and a gorge below.
  - **Rocky mountains and snow (`crest.rs` / `tread.rs`)**: High mountains are cut by branching valleys, and their walls show beds and joints of rock. Snow lies according to height, latitude and slope. Feet leave prints and wheels leave ruts in snow and on beaches.
  - **Rivers down the valleys (`rivers.rs`)**: Rivers seek the low ground at the foot of the ridges and run from their springs to the sea, between banks of gravel with boulders and driftwood.
  - **Rugged coasts (`coasts.rs`)**: Rias, fjords and bays full of limestone islands, 36 in all.
  - **Jungles of the great rivers (`basin.rs`)**: Flat basins under a closed canopy, where a brown river about 1 km wide winds and has left old arms behind as crescent lakes.
- **Living Shorelines.** Offshore swell steepens in the shallows and breaks, with foam and swash wetting the beach.
- **Landable Space Stations & Moon Cities (`sky_harbour.rs` / `structures.rs` / `moon_city.rs`).** 52 procedural stations circle Earth, the Moon and the space between as harbours of a sea of stars: a runway between canals, moored boats and town houses under a glass roof. They come in twelve forms, among them a jellyfish, a nautilus, a lighthouse with its anchor, a junk under sail, a coral, a floating island, a water lily, a water wheel and a crescent moon. Follow the buoys in to land and take off again. The Moon has 26 cities of five kinds: crater, dome, shaft and mining cities and spaceports.
- **Artificial satellites (`satellites.rs`).** Eleven kinds, true to size: communication, Earth observation and navigation satellites, space telescopes, a modular station, a solar power plant, a fuel depot, a spent rocket and more. Twelve have a name and can be picked from the list under `J`. Their arrays follow the sun, and from the ground at night they cross the sky as points of light.
- **People and Passenger Ships in Space (`habitat.rs` / `space_life.rs` / `spaceport.rs`).** Moon cities and stations have shops, canteens, clinics, gyms and homes to walk into, and people who stroll, work, rest on benches and go in and out. Where there is no air they wear space suits. Sixteen spaceports stand on the coasts of Earth, and passenger ships come and go to a timetable between Earth, the Moon and the stations. Press `O` at the foot of a ramp to go along, and walk off at the port of arrival.
- **A Milky Way with Depth (`galaxy.rs` / `gpu_stars.rs`).** The arms, the bulge, red nebulae and dark dust are drawn from about 50,000 Gaussians (about 17,000 on phones and at low quality). The bright stars have their real places and colours.
- **Asteroid Belt, Comets & Shooting Stars (`bodies.rs` / `gpu_space.rs`).** A belt of asteroids circles outside the orbit of the Moon; inside it countless rocks slowly turn. Five asteroids with names and three comets with tails can be visited from the list. The comets also show in the night sky of Earth, along with a shooting star now and then. The real belt lies beyond Mars; here it is close enough to reach.
- **Rich Procedural Nature, Atmosphere, Clouds & Oceans.** Hillaire 2020 multi-scattering atmosphere LUTs, cumulus clouds grown by simulated convection and lit by a small neural network, high-altitude wind-streaked cirrus, animated ocean waves with Beer–Lambert underwater optics, 2-tier multi-species branching forests (Conifers & Broadleafs + distant quads textured at start-up with photographs of the same 3D trees, up to `19 km`) with PROSPECT backlit foliage transmission, and single-draw-call 3D wind-animated grass meadows.
- **Five vehicles that change into each other (`craft.rs` / `hull.rs`).** Car, aircraft, ship, submarine and spaceship, each with controls of its own; change from one into another on the move.
  - **Call and board**: Choose a vehicle on foot and it comes to you; you walk up and climb in by its door, ladder or ramp. Left behind, it stays where it is: walk up and press `O` to get back in.
  - **Ship and submarine**: They ride the swell and stop short of the shallows. The submarine dives down to just above the sea bed.
  - **Spaceship**: Takes off and lands vertically and flies on into space and to the Moon; the farther from the ground, the faster.
- **Realistic Buggy Physics (`B`) & Apollo-Style Automatic Earth ⇄ Moon Voyage (`P`).**
  - **Buggy Mode**: Pacejka tire grip by surface (asphalt / grass / sand / snow), 5-speed automatic transmission, suspension pitch/roll, handbrake drifting (`Space`), turbo (`Shift`), and 3D collision for driving across arched river viaducts and entering buildings.
  - **Automatic Voyage**: 4-stage cinematic flight — coastal climb through clouds, full-globe showcase, sunlit Bézier cislunar transfer with pre-aligned horizon roll, and curved Apollo glideslope landing with half-lit Earth (or Moon) rising dead-center.
- **High-Detail Lunar Surface.** Multi-scale orbital craters visible from Earth seamlessly blend into 5-octave Moon-anchored dusty regolith grit (`64 m` → `0.25 m`), rock flecks, and 3-octave 4096 m-periodic 3D Voronoi micro-craters (`256 m` / `32 m` / `6.4 m`) shaded with Hapke / Lommel–Seeliger lunar reflectance.
- **Rocks and Relief of the Moon (`moon.rs` / `wild.rs`).** Small craters a dozen metres wide and swells of the ground, with broken rock lying thick on the rims of young craters.
- **Lunar Rover (`vehicle.rs`).** On the Moon the car (`3`) is a six-wheeled rover with clawed wheels and thrusters that press it down against the weak gravity, so it climbs crater slopes and throws up dust without tumbling. The map shows the real lunar surface around you. It finds its own way around large rocks.
- **Ruins of an Unknown People (`ruins.rs` / `finds.rs`).** Fifteen kinds are scattered over the Earth and the Moon, each with a name of its own: step pyramids with a chamber inside, black pyramids, rocks shaped like faces, rows of stone heads, stone circles, black slabs, spiral towers, mazes, dead machines, giant hands, glowing ground drawings, floating stones, crystal forests, column temples, some of them under the sea, and gates.
  - **Finding them**: a `？` on screen and on the map points to those not yet visited, and `I` flies to the next. Get close to discover one; the list keeps what you have found, also after closing the page.
  - **Gates**: walk up to one and press `O` to step through to another gate, even from the Moon to the Earth.
- **Sound and Music, All Computed (`web/sound/`).** There is not a single recording. Wind, rain, surf, waterfalls and crickets, steps that follow the ground underfoot, level crossings and trains, a voice for each vehicle and the calls of animals are heard according to place and distance. They are muffled indoors and under water, and the outside falls silent in the vacuum of space and on the Moon. A quiet score is composed on the spot for the wild, towns, the sea, space and the Moon, by day or night and by the culture of the town, with long rests in between.
- **Desktop & Mobile Touch Ready.** Free Flight (6-DOF in space, auto-leveling below `25 km`), walking (`R`) and five vehicles (`1`–`7`), an **altitude-adaptive wide-area 2D Surface Topographic & City Map** (`R:10 km` on the ground → `R:1,800 km` at `200 km` altitude) / Space Map (`M`), and a dual-thumb touch HUD for iPhone / Android.

### Runtime Download Size

Everything — planets, atmosphere, clouds, oceans, forests, wind-animated grass, 2D/3D procedural cities, road networks, enterable buildings, street props, dynamic night lights, and lunar craters — is generated procedurally at runtime from just **about `2683 KB`** (the WebGPU version, the default on a PC, loads two more files):

| File | Transfer Size (gzip) | Uncompressed |
|---|---:|---:|
| `index.html` (HTML + CSS) | `4.71 KB` | `16.68 KB` |
| `assets/index-*.js` + `seamoon_web-*.js` (UI, input & 2D map) | `36.84 KB` | `107.12 KB` |
| `assets/worker-*.js` (background world building) | `6.08 KB` | `19.49 KB` |
| `assets/bankWorker-*.js` (synthesis of effects & instruments) | `9.37 KB` | `23.73 KB` |
| `assets/gl-*.js` + `splat-*.js` (loaded by the WebGPU version only) | `51.03 KB` | `159.29 KB` |
| `assets/seamoon_web_bg-*.wasm` (Rust procedural engine, physics, LOD, WebGL2 renderer & all GLSL shaders) | `2623.04 KB` | `8010.45 KB` |
| **Total (zero external textures/models/CDNs)** | **`~2730 KB` (`2.67 MB`)** | **`~8337 KB` (`8.14 MB`)** |

---

## Controls

### Desktop (Keyboard + Mouse)

| Input | Action |
|---|---|
| Click canvas | Capture / release pointer-lock mouse look (`Esc` to release) |
| `W` `A` `S` `D` / Arrow keys | Move / pitch & bank (Cruise) / throttle, brake-reverse & steer (Buggy) / ahead, astern & rudder (Ship, Submarine) / thrust & turn (Spaceship) |
| `E` / `Q` | Ascend / descend along local up (Flight, Spaceship) / surface and dive (Submarine) |
| `Space` | Ascend (Flight) / **Handbrake drift** (Buggy) / jump (Walk: clears ledges of about 1.6 m) / stop (Ship, Submarine, Spaceship) |
| `1`–`7` | The buttons at the top: fly, walk, car, aircraft, ship, submarine, spaceship. On foot this calls the vehicle; inside one it changes shape |
| `O` | On foot: get back into your own vehicle, or board, sit down in, or leave a car, bus, truck or train. In front of a lift: choose a floor. At the foot of a ramp: board the passenger ship. At a gate among the ruins: step through |
| `Z` / `X` | Roll left / right (6-DOF space camera) |
| `Shift` / Mouse wheel | Boost / Turbo (Buggy) / adjust speed multiplier |
| `Tab` | Open / close the **menu** (everything below is also a button there) |
| `J` | Open the **list of destinations** (towns on Earth, nature, ruins, Moon cities, space stations, spaceports on Earth, asteroids, comets); pick one to fly there without a break (7–15 seconds between towns, up to about 35 between worlds) |
| `R` | Toggle **Walk** mode (a vehicle stops and you get out) |
| `F` / `G` | Switch view (from behind / own eyes) / transform into the matching vehicle (car and aircraft, ship and submarine, and so on) |
| Mouse wheel / `,` / `.` in the view from behind | Change the camera distance (also in the menu; tall screens start a little farther away) |
| `P` | Toggle automatic **Earth ⇄ Moon Voyage** |
| `C` | Toggle **Cruise** flight mode |
| `B` | Toggle surface **Buggy** driving mode |
| `N` | Fly to the next **space station** |
| `K` | Fly to the next **Moon city** |
| `U` | Fly to the nearest **cyberpunk city** not visited yet |
| `I` | Fly to the nearest **ruin** not visited yet |
| `L` | Toggle horizon auto-leveling (auto-disables above `25 km` in space) |
| `T` / `[` `]` | Cycle time of day / adjust sun elevation |
| `V` | Cycle render quality (`Fast` / `Balanced` / `High`) |
| `Y` | Sound on / off (volumes of effects and music are under 音 in the menu) |
| `M` | Cycle the map: small → large with town names → off (Earth–Moon map in space) |
| `H` | Toggle detailed HUD telemetry |

### Mobile / Touch (iPhone / Android)

- **Left thumb virtual stick**: Move / steer
- **Right screen drag**: Smooth camera look
- **Pinch**: Change the camera distance in the view from behind
- **Bottom-right buttons**: follow the mode: `上昇` (up), `下降` (down), `加速` (boost), or `ジャンプ` (jump) and `走る` (run) on foot
- **Top buttons**: `メニュー` (menu with every function), `行き先` (list of towns, Moon cities and stations), and `空` / `歩く` / `車` / `飛行機` / `船` / `潜水艦` / `宇宙船` (fly, walk, car, aircraft, ship, submarine, spaceship)

---

## URL Parameters

| Parameter | Description |
|---|---|
| *(none)* | Spawn on sunlit Earth looking up toward the Moon |
| `?mode=voyage` | Start the Earth → Moon automatic voyage immediately |
| `?mode=cruise` | Start in Cruise flight mode |
| `?mode=buggy` | Start in Surface Buggy mode |
| `?mode=ship` / `?mode=sub` / `?mode=space` | Start in the ship, submarine or spaceship (for the first two give `lat` / `lon` near the sea) |
| `?mode=walk` | Start on foot (in the air you fall and land) |
| `?markers=1` | Start with markers over stations, lunar cities and ruins (hidden by default; also in the menu under 見え方 → 施設・遺跡のマーカー, which is remembered) |
| `?details=1` | Start with detailed numbers shown |
| `?quality=high` | Open with this picture quality (`low`, `standard` or `high`; by default `high` on a PC, lighter on phones and on PCs without WebGPU) |
| `?grass=near` | Draw grass close by only (to make high quality with `?gpu=1` lighter) |
| `?fps=30` / `?fps=60` | Start at an even 30 pictures a second / never go down to 30 (automatic on phones: where it is slow, distant detail goes first, then an even 30) |
| `?gpu=1` / `?gpu=0` | Render with WebGPU (default on a PC) / with WebGL2 (default on phones). With WebGPU, leaves, grass, flowers and seaweed close by become Gaussian splats (made from our own shapes, not trained), trunks solid elliptical ones, stones, driftwood and corals splats that melt into each other, except at `low`. `&splat=hard` gives all of them hard edges again. Can be combined, as in `?gpu=1&quality=high` |
| `?moon=1` | Spawn directly on the sunlit lunar surface looking at half-lit Earth |
| `?station=0` | Start in front of a space station (`0` is the orbital terminal; `0`–`51`; add `&mode=cruise` to fly the aircraft) |
| `?mooncity=0` | Start above a Moon city (`0`–`25`) |
| `?city=1` | Start off the edge of the nearest cyberpunk city (combines with `lat` / `lon`) |
| `?lat=44.365&lon=-120.595&alt=350` | Teleport to specific Earth latitude/longitude/altitude (m), optional `&hdg=` & `&pitch=` (deg) |
| `?wx=2` | Choose the weather (`0` automatic, `1` clear, `2` rain, `3` snow, `4` sandstorm, `5` mist) |
| `?sunElev=-16` | Set initial solar elevation angle (degrees; negative for night cities) |
| `?sea=old` / `?river=old` / `?tree=old` / `?cloud=old` / `?stars=old` | Turn off the new waves / the simulated water of rivers, falls and beaches / the grown trees / the clouds grown by convection / the Milky Way made of Gaussians, to compare looks and cost |
| `?people=old` / `?animals=old` / `?plants=old` / `?town=old` | Bring back the simpler people / animals / plants and rocks close by / buildings, town light and vehicles, to compare |
| `?cloud=sum` | Light clouds with the ordinary formula instead of the neural network |
| `?touch=1` / `?touch=0` | Force mobile touch UI on / off |
| `?revz=0` | Force Forward-Z depth path (for testing iOS Safari fallback) |
| `?profile=0` | Disable local-only frame profiler telemetry |

---

## Architecture

| Path | Responsibility |
|---|---|
| `crates/seamoon-core/src/math.rs` | `f64`/`f32` vectors, quaternions, camera basis, Reversed-Z / Forward-Z projection |
| `crates/seamoon-core/src/noise.rs` | Deterministic 3D gradient/value FBM & ridged noise |
| `crates/seamoon-core/src/biome.rs` / `trees.rs` | The 28 environments, and the trees of each |
| `crates/seamoon-core/src/wild_mesh.rs` | Shapes of 63 plants, rocks and corals and 60 animals |
| `crates/seamoon-core/src/wild.rs` / `fauna.rs` | Where plants and rocks stand / groups of animals and how they move |
| `crates/seamoon-core/src/sights.rs` | The 47 natural sights |
| `crates/seamoon-core/src/rivers.rs` / `crates/seamoon-web/src/gpu_river.rs` | Courses, currents and boulders of rivers / shallow water worked out around the camera, for rivers and beaches |
| `crates/seamoon-core/src/tree_growth.rs` / `sway.rs` / `crates/seamoon-web/src/gpu_trees.rs` | How trees grow / how they answer the wind / pictures of leaves and bark, and drawing trees |
| `crates/seamoon-core/src/splats.rs` / `splat.html` / `web/splat.ts` / `web/splat.wgsl` | Trial forest of splats: making them out of trees / the WebGPU page and its shaders (apart from the simulator) |
| `gpu_splats.rs` / `web/gpu/forest.ts` / `web/gpu/forest.wgsl` | The forest of splats with WebGPU: choosing trees, undergrowth and shrubs / handing them to the card / drawing them and the dappled light; leaves and grass fade as Gaussians, take pixels with the chance of their opacity and become translucent over a few frames (`?gpu=1&tree=mesh` goes back to triangles) |
| `web/gpu/gl.ts` / `web/gpu/translate.ts` | Rendering with WebGPU (default on a PC): the WebGL2 calls of the renderer carried out with WebGPU / a translator from GLSL to WGSL |
| `web/start.ts` | The bar shown while loading, and compiling shaders side by side (`?ahead=0` turns that off) |
| `crates/seamoon-core/src/convection.rs` / `crates/seamoon-web/src/gpu_clouds.rs` / `cloud_shaders.rs` | Convection of the air that clouds come from / drawing the clouds / their shaders |
| `crates/seamoon-core/examples/cloud_light.rs` / `src/cloud_net.rs` | Tool that finds the true light in clouds and teaches it to a small network / its weights |
| `crates/seamoon-core/src/wind.rs` / `crates/seamoon-web/src/gpu_sea.rs` | Strength and direction of the wind / the FFT on the GPU that adds up the waves |
| `crates/seamoon-core/src/crest.rs` | Ridges and branching valleys of high mountains |
| `crates/seamoon-core/src/tread.rs` / `crates/seamoon-web/src/gpu_tread.rs` | Memory of footprints and ruts in snow and sand / handing them to the ground shader |
| `crates/seamoon-core/src/galaxy.rs` / `crates/seamoon-web/src/gpu_stars.rs` | The Gaussians of the Milky Way / drawing the night sky |
| `crates/seamoon-core/src/wonders.rs` / `crates/seamoon-web/src/falls.rs` | Land of the great canyons and falls / the falling water |
| `crates/seamoon-core/src/coasts.rs` / `basin.rs` | Land of rias, fjords and island bays / of the jungles of the great rivers |
| `crates/seamoon-core/src/splat_things.rs` | Stones, driftwood, corals, sea plants and rocks of the Moon as splats (used with WebGPU) |
| `crates/seamoon-core/src/craft.rs` / `hull.rs` | Calling, boarding, leaving and changing vehicles / how ship, submarine and spaceship move |
| `crates/seamoon-core/src/craft_mesh.rs` / `waves.rs` | Shapes of ship, submarine, spaceship, liner and Moon rover / the swell they ride, the same as drawn |
| `crates/seamoon-core/src/skin.rs` / `figure.rs` | Surfaces from distance functions / bodies, faces, hair and clothes of people |
| `crates/seamoon-core/src/creature.rs` / `critter.rs` | Bodies of four-legged animals / of birds, sea life, reptiles and others |
| `crates/seamoon-web/src/figure_shaders.rs` / `creature_shaders.rs` / `critter_shaders.rs` | How people and animals move, and their skin, cloth, hair, feathers and scales |
| `crates/seamoon-core/src/wild_fine.rs` | Fine shapes of plants, rocks and corals close by |
| `crates/seamoon-web/src/gpu_wild.rs` / `grass_far.rs` / `nature.rs` | Drawing wildlife / distant grass / weather, aurora, rainbows, smoke and sea spray |
| `crates/seamoon-core/src/terrain.rs` | Earth elevation, biomes, canyons, slope-aware rivers, forests & urban zones |
| `crates/seamoon-core/src/moon.rs` & `moon_orbit.rs` | Lunar heightfield, multi-scale craters, regolith albedo & 5.14° inclined orbit |
| `crates/seamoon-core/src/tiles.rs` & `lod.rs` | Cube-sphere quadtree LOD (`L0..L16`), CDLOD morphing, vertical skirts, look-ahead & cache protection |
| `crates/seamoon-core/src/settlement.rs` | Town sites, sizes, populations & names |
| `crates/seamoon-core/src/city_plan.rs` | 2D town plan (zones, streets, railways, stations, plots) & its map picture |
| `crates/seamoon-core/src/town_shape.rs` | Outlines of built-up areas, and cities that join into one |
| `crates/seamoon-core/src/regional.rs` | Eight building cultures: towers, roofs and homes |
| `crates/seamoon-core/src/interior.rs` & `indoors.rs` | Furniture for each trade, and what people do inside |
| `crates/seamoon-core/src/town_sheet.rs` & `town_life.rs` | Streets, homes & workplaces for the simulation, and the commuting residents |
| `crates/seamoon-core/src/rail_net.rs` | Tracks, stations & trains following the town plans |
| `crates/seamoon-core/src/road_bed.rs` | Cuttings & embankments that keep the ground clear of roads and rails |
| `crates/seamoon-core/src/rural.rs` | Fields, orchards, ranches & harbours with their buildings, cows & boats |
| `crates/seamoon-core/src/seaside.rs` | Siting and building of ports, refineries, resorts & marine parks |
| `crates/seamoon-core/src/monuments.rs` / `works.rs` / `shore.rs` / `halt.rs` / `farm.rs` / `herd.rs` | Detailed monuments / large works / quays / stations / farms and fishing harbours / cows |
| `crates/seamoon-core/src/roofs.rs` / `alley.rs` / `mall.rs` / `room_shapes.rs` | Pitched roofs / lane of bars / shopping centre / shapes of furniture |
| `crates/seamoon-core/src/vehicle_body.rs` / `far_shape.rs` / `player_body.rs` | Bodies of cars, buses and lorries / lighter shapes for distant ones / the player's car and plane |
| `crates/seamoon-core/src/wheel.rs` | Wheels of cars, buses and lorries that roll and steer |
| `crates/seamoon-core/src/spire_shapes.rs` | Crater cities of the Moon: three towers for their middle, and the light masts |
| `crates/seamoon-core/src/mine_shapes.rs` | Mines of the Moon: smelter, headframe, silos, reactor, belts, excavator, launch rail |
| `crates/seamoon-web/src/town_shaders.rs` | Wall materials, rooms behind windows, roads and pavements, dirt and reflections |
| `crates/seamoon-core/src/languages.rs` | Languages, scripts and words of the cultures |
| `crates/seamoon-core/src/sky_harbour.rs` | Quays and shapes of the space stations |
| `crates/seamoon-core/src/person.rs` & `walker.rs` | Varied looks of residents; movement & collision on foot |
| `crates/seamoon-core/src/hop.rs` | Automatic flight between towns, Moon cities and stations (the goal is built on the way; the flight waits up high if need be) |
| `crates/seamoon-core/src/road_net.rs` | Organic street networks, inter-city expressways, arched river viaducts, 3–6-way & roundabout prefabs, road/building colliders |
| `crates/seamoon-core/src/voxel_city.rs` | 6 regional architectural styles & 12 greedy-meshed procedural voxel building archetypes |
| `crates/seamoon-core/src/neon_city.rs` | Megacity neon signs, giant screens, skybridges, pedestrian decks, sky terraces & cables |
| `crates/seamoon-core/src/signs.rs` | Wording, shape and colours of signs for each trade |
| `crates/seamoon-core/src/skyway.rs` | Drivable elevated expressways: a ring above two roads across town, slip roads, and ends that join street roundabouts |
| `crates/seamoon-core/src/station.rs` | Stations one can walk through, from the forecourt to the platform |
| `crates/seamoon-core/src/cabin.rs` | Interiors of cars, buses, trucks and trains, and riding in them |
| `crates/seamoon-core/src/jobs.rs` + `web/worker.ts` | Terrain tiles & city cells built on Web Workers (falls back to the main thread; `?workers=0` forces that) |
| `crates/seamoon-core/src/structures.rs` | Placement, geometry & collision for space stations and the orbital terminal |
| `crates/seamoon-core/src/moon_city.rs` | Placement & geometry of the five kinds of Moon city |
| `crates/seamoon-core/src/spaceport.rs` | Spaceports on Earth: departure hall, berths, rocket, hangars |
| `crates/seamoon-core/src/habitat.rs` | Shops, homes, benches and ways inside Moon cities, stations and spaceports |
| `crates/seamoon-core/src/space_life.rs` | The people who live there, and the timetable and boarding of the passenger ships |
| `crates/seamoon-core/src/bodies.rs` | Asteroid belt, asteroids, comets, shooting stars |
| `crates/seamoon-core/src/ruins.rs` / `crates/seamoon-web/src/finds.rs` | Placement and shapes of the ruins / discovering them, and the gates |
| `crates/seamoon-core/src/hero_building.rs` | Full-height enterable 3D Hero Buildings, interiors, glass & slope-grounded entrance ramps/stairs |
| `crates/seamoon-core/src/furniture.rs` | Shapes and placement of about 40 kinds of street furniture (streets, gardens, parks, roofs, vacant ground) + 3D night light emitters |
| `crates/seamoon-core/src/street_props.rs` | Lettered signs along the streets |
| `crates/seamoon-web/src/gpu_items.rs` | Instanced drawing and shadows of the furniture, kind by kind |
| `crates/seamoon-core/src/scatter.rs` | Canonical L13-anchored forest groves, 2D-map-driven cities, roads, props & wide-area 2D surface map sampler |
| `crates/seamoon-core/src/vehicle.rs` | Pacejka tire & suspension Buggy physics, the lunar rover, 5-speed transmission, handbrake drifting & viaduct collision |
| `crates/seamoon-core/src/aero.rs` / `boids.rs` | Forces of the air on the aircraft / flocks of birds on the move |
| `crates/seamoon-core/src/landmarks.rs` / `living_city.rs` | Large facilities such as ports and industry / shapes of cars, trains, people and the player's vehicles |
| `crates/seamoon-core/src/flight.rs` | Free 6-DOF, Cruise, Buggy integration & 4-stage Apollo Bézier Earth ⇄ Moon Voyage |
| `crates/seamoon-web/src/shaders.rs` | All GLSL ES 3.00 shaders (Earth, Ocean, Moon, Sky, Clouds, Forests, Grass, Roads, Buildings, Props, City Lights, Bloom, TAA, AgX, RCAS) |
| `crates/seamoon-web/src/atmosphere.rs` | Hillaire 2020 Transmittance, Multi-Scattering & Sky-View LUT passes |
| `crates/seamoon-web/src/shadows.rs` | 3-cascade body-anchored Cascaded Shadow Maps, one more for far trees, & `ShadowUBO` |
| `crates/seamoon-web/src/gpu_tiles.rs` | Cube-sphere GPU tile VAO/VBO cache & eviction |
| `docs/` | Trailer, and the pictures in this README |
| `crates/seamoon-web/src/gpu_scatter.rs` | Multi-tier instanced forest/building/road/prop/hero batching & nearest-16 `CityLightUBO` collector |
| `crates/seamoon-web/src/gpu_structures.rs` | GPU mesh management & drawing for stations and Moon cities |
| `crates/seamoon-web/src/gpu_space.rs` | Drawing of asteroids, comet tails, planets and shooting stars |
| `crates/seamoon-web/src/towns.rs` | Plan textures & resident simulations of nearby towns |
| `crates/seamoon-web/src/tree_impostors.rs` / `dust.rs` | Pictures taken of the trees for use far away / dust and smoke of the tyres |
| `crates/seamoon-web/src/grass.rs` | Single-draw-call 3D wind-animated instanced grass ring |
| `crates/seamoon-web/src/renderer.rs` | Raw WebGL2 `FrameUBO`/`ShadowUBO`/`CityLightUBO` HDR renderer, adaptive governor, Bloom, TAA & RCAS pipeline |
| `web/ui.ts` | Menu, mode buttons, list of destinations & travel banner |
| `web/sound/index.ts` / `state.ts` / `mixer.ts` | Start and volumes / surroundings as told by the engine / playback and reverberation |
| `web/sound/ambience.ts` / `music.ts` | Ambience, action and vehicle effects / music written as it plays |
| `web/sound/synth.ts` / `dsp.ts` / `notes.ts` / `bankWorker.ts` | Synthesis of all samples, on a Web Worker and on demand |
| `crates/seamoon-web/src/sound.rs` | What can be heard around the player: weather, water, cars, trains, animals |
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

## References and Where They Are Used

"What was consulted" says how much was actually read. The waves, running water and trees were written without copying source code from these. For older parts (atmosphere, post-processing) there is no record of what was consulted; the names listed are those found in code comments.

### Implemented

| Source | What was consulted | What was built | Where |
|---|---|---|---|
| [mote](https://github.com/3merillon/mote) (MIT) | README, design notes, some shaders, the running demo | Loading tiles ahead of a turn; fitting tile builds to the frame time | `lod.rs`, `flight.rs`, `renderer.rs` |
| JONSWAP spectrum, Hasselmann spreading | Commonly known formulas (no particular text recorded) | Height and direction of the waves from wind speed and fetch | `waves.rs` |
| Monahan & O'Muircheartaigh whitecap coverage | Commonly known formula (original paper not read) | Amount of whitecaps for the wind speed (raised about 1.3 times for looks) | `waves.rs`, `gpu_sea.rs` |
| [web-ocean](https://github.com/noniv/web-ocean), [GodotOceanWaves](https://github.com/sebbasim/GodotOceanWaves), [Arc Blanc](https://arxiv.org/abs/2503.03326) | Search summaries | Three tiles of different size summed by FFT, with foam where waves fold over | `gpu_sea.rs` |
| [Chentanez & Müller 2010](https://matthias-research.github.io/pages/publications/hfFluid.pdf) | Search summary (paper not read) | The idea of joining shallow water with particles: rivers and beaches use the shallow water equations, falls use particles | `gpu_river.rs`, `falls.rs` |
| [Yu et al. 2009](https://artis.inrialpes.fr/Publications/2009/YNBH09/) | Search summary (paper not read) | The idea of carrying ripples along a river's flow field | `rivers.rs`, `shaders.rs` |
| [Runions et al. 2007](https://algorithmicbotany.org/papers/colonization.egwnp2007.html) | Search summary (paper not read) | Branching by letting twigs grow towards points of light strewn over the crown | `tree_growth.rs` |
| Rune Skovbo Johansen's erosion filter | The idea only (no code used) | Mountain gullies that follow the slope and branch | `crest.rs` |
| Leonardo da Vinci's rule of branches | Commonly known rule (no particular text recorded) | Thickness of a limb from what grows on it | `tree_growth.rs` |
| [Habel et al. 2009](https://www.cg.tuwien.ac.at/research/publications/2009/Habel_09_PGT/) | Search summary (paper not read) | Response to wind worked out beforehand; trunk, limbs and twigs bent in that order | `sway.rs`, `shaders.rs` |
| Kaimal spectrum of turbulent wind | Commonly known formula (no particular text recorded) | Gusts that move the trees | `sway.rs` |
| [mote](https://github.com/3merillon/mote) (MIT) | README, design notes, some shaders, the running demo | The nearest splat wins by a 64-bit atomic; pages of 256; far away only a first part, drawn larger (the code is our own) | `splats.rs`, `web/splat.wgsl`, `web/gpu/forest.wgsl` |
| [StochasticSplats](https://arxiv.org/abs/2503.24366) | The idea only (paper not read) | Translucent splats without sorting: pixels are dropped by chance according to opacity and frames averaged (the code is our own) | `web/splat.wgsl`, `web/gpu/forest.wgsl` |
| Duff et al. 2017 (axes from a normal) | Commonly known formula (paper not read) | Fitting the way of a splat into four bytes | `splats.rs`, `web/splat.wgsl`, `web/gpu/forest.wgsl` |
| [Neural Shaders, Explained With Clouds](https://charlesgrassi.dev/blog/neural-volumetric-clouds/) (Charles Grassi) | Whole article | Only the light that reaches each point of a cloud comes from a small 13→16→16→3 network, taught by a path tracer. The choice of inputs, the code and the weights are our own | `cloud_light.rs`, `cloud_net.rs`, `cloud_shaders.rs` |
| [Stormscapes 2020](https://research.google/pubs/stormscapes-simulating-cloud-dynamics-in-the-now/) | Search summary (paper not read) | The idea of growing clouds from convection on a coarse grid | `convection.rs` |
| Wrenninge et al. 2013, approximate multiple scattering | Commonly known method (original paper not read) | Rounds of scattering added ever weaker and softer; used on phones and at "Fast" | `cloud_shaders.rs` |
| Boussinesq approximation, van Leer advection, SOR | Commonly known methods (no particular text recorded) | Flow of the air, transport of heat and water, pressure | `convection.rs` |
| [Hillaire 2020](https://sebh.github.io/publications/egsr2020.pdf), atmosphere | No record of the parts consulted | Transmittance, multiple scattering and sky-view tables; aerial perspective | `atmosphere.rs`, `shaders.rs` |
| [AMD FidelityFX FSR](https://github.com/GPUOpen-Effects/FidelityFX-FSR), FSR2 | No record of the parts consulted | RCAS-style sharpening; temporal anti-aliasing | `shaders.rs`, `renderer.rs` |
| Jimenez bloom, Karis weighting, AgX | No record of the parts consulted | Bloom and tone mapping | `shaders.rs` |
| Photographs on Wikimedia Commons ([Grimming 13](https://commons.wikimedia.org/wiki/File:Grimming_13.jpg), [Cairn on Piz Forbesch](https://commons.wikimedia.org/wiki/File:Cairn_on_Piz_Forbesch.jpg), [Screes](https://commons.wikimedia.org/wiki/Category:Screes), [Alpine tundras](https://commons.wikimedia.org/wiki/Category:Alpine_tundras)) | Looked at only; no image is included | Thin beds and joints of rock, ground of broken stone, colours of lichen, the height at which plants end | `shaders.rs`, `wild.rs` |
| [Markosian et al. 1999](https://cs.brown.edu/~jhughes/papers/Markosian-SAC-1999/paper.pdf) | Summary in search results (paper not read) | Idea of laying a net on a smooth surface round a skeleton, for bodies of people and animals (own code) | `skin.rs` |
| [Lengyel et al. 2001](https://www.hhoppe.com/fur.pdf) | Summary in search results (paper not read) | Idea of drawing hair as thin layers over the body | `creature_shaders.rs` |
| [Article on van Dongen 2008](https://80.lv/articles/interior-mapping-rendering-real-rooms-without-geometry) | Summary in search results (article not read) | Idea of computing the room behind a window without building it | `town_shaders.rs` |
| [Material Maker](https://github.com/RodZill4/material-maker) (MIT) | README and some nodes (weave, diagonal weave, scratches, uneven bricks) | The idea of building weaves, scratches and differences between plates as heights (own code) | `figure_shaders.rs`, `town_shaders.rs` |
| [MaterialX](https://github.com/AcademySoftwareFoundation/MaterialX) (Apache-2.0) | Three GLSL files: `mx_microfacet_specular`, `diffuse`, `sheen` | Gloss by roughness (GGX), powdery surfaces (Oren–Nayar), fuzz of cloth (Estevez & Kulla); formulas of the papers in own code | `materials.rs` |
| [Noisemaker](https://github.com/noisefactorllc/noisemaker) (MIT) | README and list of effects | Looked at for how small effects are layered; nothing was taken | — |
| [human-muscle-rig](https://github.com/robin38n/human-muscle-rig) (code MIT, model CC BY 4.0) | README and design records 08 and 09 | The idea of muscles swelling with the angle of a joint and shoulders moving as a chain (model not used, own code) | `figure_shaders.rs` |
| [gait-motion-lab](https://github.com/na-bey/gait-motion-lab) (MIT) | `engine/motion.py`, MECHANICS.md and others | Height of the hips from the angle of the knee, feet rolling from heel to toe, arms lagging, pelvis dropping and swaying (own code) | `figure_shaders.rs` |
| [Google GNM](https://github.com/google/GNM) (Apache-2.0) | README | The idea of mixing expressions from mouth, jaw, brows and eyes moved separately (model not used, own code) | `figure_shaders.rs` |
| `lightweightvk_ai` (origin and license not confirmed) | Code comments name `codeGrassFS`, `codeCloudCompute` and `codeBloomCompute` | Grass shader (marked as ported), approximation of multiple scattering in clouds, bloom, wind over meadows | `shaders.rs` |

The plan and measurements are in [docs/graphics-plan.md](docs/graphics-plan.md) and [docs/models-plan.md](docs/models-plan.md) (Japanese).

---

## License

[MIT](LICENSE)

---

## List of Reference URLs

How much of each was read, and what it was used for, is under [References and Where They Are Used](#references-and-where-they-are-used).

### Consulted for the implementation

- **Gaussian splatting**
  - mote: <https://github.com/3merillon/mote>
  - StochasticSplats: <https://arxiv.org/abs/2503.24366>
- **Waves**
  - web-ocean: <https://github.com/noniv/web-ocean>
  - GodotOceanWaves: <https://github.com/sebbasim/GodotOceanWaves>
  - Arc Blanc: <https://arxiv.org/abs/2503.03326>
- **Running water**
  - Chentanez & Müller 2010: <https://matthias-research.github.io/pages/publications/hfFluid.pdf>
  - Yu et al. 2009: <https://artis.inrialpes.fr/Publications/2009/YNBH09/>
- **Trees**
  - Runions et al. 2007: <https://algorithmicbotany.org/papers/colonization.egwnp2007.html>
  - Habel et al. 2009: <https://www.cg.tuwien.ac.at/research/publications/2009/Habel_09_PGT/>
- **Clouds**
  - Neural Shaders, Explained With Clouds: <https://charlesgrassi.dev/blog/neural-volumetric-clouds/>
  - Stormscapes 2020: <https://research.google/pubs/stormscapes-simulating-cloud-dynamics-in-the-now/>
- **People, animals and buildings**
  - Markosian et al. 1999: <https://cs.brown.edu/~jhughes/papers/Markosian-SAC-1999/paper.pdf>
  - Lengyel et al. 2001: <https://www.hhoppe.com/fur.pdf>
  - Interior mapping: <https://80.lv/articles/interior-mapping-rendering-real-rooms-without-geometry>
- **Rock faces and high mountains**
  - Grimming 13: <https://commons.wikimedia.org/wiki/File:Grimming_13.jpg>
  - Cairn on Piz Forbesch: <https://commons.wikimedia.org/wiki/File:Cairn_on_Piz_Forbesch.jpg>
  - Category:Screes: <https://commons.wikimedia.org/wiki/Category:Screes>
  - Category:Alpine tundras: <https://commons.wikimedia.org/wiki/Category:Alpine_tundras>
- **Atmosphere**
  - Hillaire 2020: <https://sebh.github.io/publications/egsr2020.pdf>
- **Post-processing**
  - AMD FidelityFX FSR: <https://github.com/GPUOpen-Effects/FidelityFX-FSR>
- **WebGPU support**
  - gpuweb Implementation Status: <https://github.com/gpuweb/gpuweb/wiki/Implementation-Status>

### Found while researching, not used

- **Gaussian splatting**
  - Mesh2Splat: <https://radiancefields.com/mesh2splat-instant-3d-mesh-conversion-to-3d-gaussian-splatting>
  - WebSplatter: <https://websplatter.github.io/>
  - Gaussian-Splat-Lite: <https://github.com/WilliamLiu-1997/Gaussian-Splat-Lite>
  - splatworld: <https://github.com/apoage/splatworld>
- **Running water**
  - Procedural Riverscapes 2019: <https://diglib.eg.org/handle/10.1111/cgf13814?show=full>
- **Clouds**
  - Nubis Cubed 2023: <https://advances.realtimerendering.com/s2023/Nubis%20Cubed%20(Advances%202023).pdf>
