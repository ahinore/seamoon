//! Stateful Multi-Agent Living City Simulation (`CitizenWorldSim`):
//!
//! Replaces mechanical ping-pong / periodic traffic loops with persistent autonomous agents:
//! 1. **Autonomous Citizens (`Citizen`)**:
//!    - Pick randomized purposeful destinations (Homes, Shops/Offices, Shopping Malls, Train Stations).
//!    - Route via A* over the unified city road, sidewalk, alley & parking-lot graph.
//!    - Perform real-time **Pedestrian-to-Pedestrian** & **Pedestrian-to-Vehicle** social-force
//!      steering and hard separation so people smoothly sidestep around each other and cars
//!      instead of clipping/passing through!
//! 2. **Goal-Directed Vehicles (`SimCar`) & Parking Lots**:
//!    - Vehicles are persistent physical cars parked in striped Mall, House, Office & Station bays.
//!    - **Driver-Required Gimmick**: Empty parked cars remain motionless until a citizen walks up
//!      to the driver's door, performs a visible boarding animation (`BoardingCar`), and sits inside.
//!    - Only once seated does the car pull out of its bay, follow an A* road route in the left lane
//!      (with car-following spacing, intersection slowing & pedestrian yielding), park cleanly in a
//!      vacant destination bay (e.g. Shopping Mall parking lot), and let the driver alight (`AlightingCar`)!
//! 3. **Railway Station Commuters**:
//!    - Commuters walk or drive to Train Stations, wait calmly on the platform (`WaitingForTrain`),
//!      board ONLY when the real synchronized 3-car train physically arrives & stops at their station,
//!      ride along the route to the destination station, and step out onto the destination platform!

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

use crate::living_city::{
    eval_station_to_station_schedule, eval_train_door_open, push_actor_instance_full, ActorKind,
    ACTOR_INSTANCE_STRIDE, NUM_ACTOR_KINDS,
};
use crate::math::DVec3;
use crate::noise::hash3a;
use crate::rail_net::RailTrackPath;
use crate::road_net::{tangent_to_dir, CellRoadCollider, PoiKind, RoadKind};
use crate::terrain::{terrain_height, R_EARTH};
use crate::tiles::TileKey;

/// Lightweight cell input reference passed each frame from the GPU scatter cache.
pub struct SimCellRef<'a> {
    pub key: TileKey,
    pub center: DVec3,
    pub collider: &'a CellRoadCollider,
    pub rail_tracks: &'a [RailTrackPath],
}

#[derive(Clone, Copy)]
struct GraphEdge {
    to: usize,
    len: f32,
    half_w: f32,
    kind: RoadKind,
    drivable: bool,
    walkable: bool,
    is_bridge: bool,
}

#[derive(Clone)]
struct GraphNode {
    x: f64,
    z: f64,
    h: f64,
    edges: Vec<GraphEdge>,
}

#[derive(Clone, Copy, Debug)]
struct SimPoi {
    x: f64,
    z: f64,
    h: f64,
    kind: PoiKind,
    walk_node: usize,
}

#[derive(Clone, Copy, Debug)]
struct SimBay {
    x: f64,
    z: f64,
    h: f64,
    fx: f64,
    fz: f64,
    entry_x: f64,
    entry_z: f64,
    walk_x: f64,
    walk_z: f64,
    kind: PoiKind,
    road_node: usize,
    walk_node: usize,
    occupant_car: Option<usize>,
    reserved_by_car: Option<usize>,
}

#[derive(Clone, Copy, Debug)]
struct SimRailStation {
    route_id: u64,
    is_end_b: bool,
    wait_x: f64,
    wait_z: f64,
    wait_h: f64,
    door_x: f64,
    door_z: f64,
    door_h: f64,
    face_x: f64,
    face_z: f64,
    walk_node: usize,
    partner_idx: Option<usize>,
    start_s: f64,
    end_s: f64,
    speed: f64,
    accel: f64,
    dwell_s: f64,
    phase_s: f64,
}

#[derive(Default)]
struct CityGraph {
    use_real_terrain: bool,
    anchor_center: DVec3,
    anchor_dir: DVec3,
    east: DVec3,
    north: DVec3,
    nodes: Vec<GraphNode>,
    pois: Vec<SimPoi>,
    bays: Vec<SimBay>,
    stations: Vec<SimRailStation>,
    /// Quick list of drivable road node indices for nearest-node snapping.
    drivable_nodes: Vec<usize>,
    /// Quick list of walkable node indices for nearest-node snapping.
    walkable_nodes: Vec<usize>,
}

impl CityGraph {
    fn to_local(&self, abs: DVec3) -> (f64, f64, f64) {
        let rel = abs.sub(self.anchor_center);
        let x = rel.dot(self.east);
        let z = rel.dot(self.north);
        let h = abs.len() - R_EARTH;
        (x, z, h)
    }

    fn to_abs(&self, x: f64, z: f64, h: f64) -> (DVec3, DVec3) {
        let d = tangent_to_dir(self.anchor_dir, self.east, self.north, x, z);
        (d.scale(R_EARTH + h), d)
    }

    fn nearest_node(&self, x: f64, z: f64, drivable_only: bool) -> Option<usize> {
        let pool = if drivable_only {
            &self.drivable_nodes
        } else {
            &self.walkable_nodes
        };
        let mut best: Option<(usize, f64)> = None;
        for &ni in pool {
            let n = &self.nodes[ni];
            let d2 = (n.x - x) * (n.x - x) + (n.z - z) * (n.z - z);
            if best.map_or(true, |b| d2 < b.1) {
                best = Some((ni, d2));
            }
        }
        best.map(|b| b.0)
    }

    /// Fast bounded A* shortest-path search over the city road/sidewalk/alley graph.
    fn find_path(&self, start: usize, goal: usize, drivable_only: bool) -> Option<Vec<usize>> {
        if start == goal {
            return Some(vec![start]);
        }
        if start >= self.nodes.len() || goal >= self.nodes.len() {
            return None;
        }
        #[derive(Copy, Clone)]
        struct State {
            f: f32,
            g: f32,
            node: usize,
        }
        impl PartialEq for State {
            fn eq(&self, other: &Self) -> bool {
                self.f == other.f && self.node == other.node
            }
        }
        impl Eq for State {}
        impl Ord for State {
            fn cmp(&self, other: &Self) -> Ordering {
                other.f.total_cmp(&self.f).then_with(|| self.node.cmp(&other.node))
            }
        }
        impl PartialOrd for State {
            fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
                Some(self.cmp(other))
            }
        }

        let gx = self.nodes[goal].x;
        let gz = self.nodes[goal].z;
        let mut open = BinaryHeap::with_capacity(64);
        let mut g_score: HashMap<usize, f32> = HashMap::with_capacity(96);
        let mut came_from: HashMap<usize, usize> = HashMap::with_capacity(96);

        let h0 = (self.nodes[start].x - gx).hypot(self.nodes[start].z - gz) as f32;
        g_score.insert(start, 0.0);
        open.push(State { f: h0, g: 0.0, node: start });

        let mut expansions = 0usize;
        while let Some(cur) = open.pop() {
            if cur.node == goal {
                let mut path = Vec::with_capacity(24);
                let mut u = goal;
                path.push(u);
                while let Some(&p) = came_from.get(&u) {
                    path.push(p);
                    u = p;
                    if path.len() > 160 {
                        break;
                    }
                }
                path.reverse();
                return Some(path);
            }
            expansions += 1;
            if expansions > 360 {
                break;
            }
            if let Some(&best_g) = g_score.get(&cur.node) {
                if cur.g > best_g + 0.01 {
                    continue;
                }
            }
            for e in &self.nodes[cur.node].edges {
                if drivable_only && !e.drivable {
                    continue;
                }
                if !drivable_only && !e.walkable {
                    continue;
                }
                let ng = cur.g + e.len;
                let better = g_score.get(&e.to).map_or(true, |&prev| ng < prev);
                if better {
                    g_score.insert(e.to, ng);
                    came_from.insert(e.to, cur.node);
                    let nn = &self.nodes[e.to];
                    let h = (nn.x - gx).hypot(nn.z - gz) as f32;
                    open.push(State { f: ng + h, g: ng, node: e.to });
                }
            }
        }
        None
    }

    /// Convert a node sequence into Japan left-hand lane waypoints `(x, z, h, is_bridge_f)` for a driving car!
    fn build_car_waypoints(&self, node_path: &[usize], start_bay: usize, dest_bay: usize) -> Vec<[f64; 4]> {
        let mut wps = Vec::with_capacity(node_path.len() + 6);
        let sb = &self.bays[start_bay];
        // Pull cleanly out of origin stall -> driveway entry -> road lane
        wps.push([sb.x + sb.fx * 3.4, sb.z + sb.fz * 3.4, sb.h, 0.0]);
        wps.push([sb.entry_x, sb.entry_z, self.nodes[sb.road_node].h + 0.05, 0.0]);

        for w in node_path.windows(2) {
            let a = &self.nodes[w[0]];
            let b = &self.nodes[w[1]];
            let dx = b.x - a.x;
            let dz = b.z - a.z;
            let l = dx.hypot(dz).max(1e-4);
            let ux = dx / l;
            let uz = dz / l;
            // Right vector is `(uz, -ux)` -> Japan LEFT lane is `-right = (-uz, ux)`!
            let edge_opt = a.edges.iter().find(|e| e.to == w[1]);
            let lane_w = edge_opt
                .map(|e| match e.kind {
                    RoadKind::Highway => (e.half_w as f64) * 0.44,
                    RoadKind::Arterial => (e.half_w as f64) * 0.34,
                    _ => (e.half_w as f64) * 0.30,
                })
                .unwrap_or(1.8);
            let br = if edge_opt.map_or(false, |e| e.is_bridge) { 1.0 } else { 0.0 };
            let ox = -uz * lane_w;
            let oz = ux * lane_w;
            if wps
                .last()
                .map_or(true, |p: &[f64; 4]| (p[0] - (a.x + ox)).hypot(p[1] - (a.z + oz)) > 2.2)
            {
                wps.push([a.x + ox, a.z + oz, a.h + 0.05, br]);
            }
            wps.push([b.x + ox, b.z + oz, b.h + 0.05, br]);
        }

        // Turn cleanly into destination driveway -> approach point -> final striped bay center!
        let db = &self.bays[dest_bay];
        wps.push([db.entry_x, db.entry_z, self.nodes[db.road_node].h + 0.05, 0.0]);
        wps.push([db.x + db.fx * 3.4, db.z + db.fz * 3.4, db.h, 0.0]);
        wps.push([db.x, db.z, db.h, 0.0]);
        wps
    }

    /// Convert a node sequence into sidewalk/alley walking waypoints `(x, z, h, is_bridge_f)` for a pedestrian!
    fn build_walk_waypoints(
        &self,
        node_path: &[usize],
        dest_x: f64,
        dest_z: f64,
        dest_h: f64,
        side_pref: f64,
    ) -> Vec<[f64; 4]> {
        let mut wps = Vec::with_capacity(node_path.len() + 3);
        for w in node_path.windows(2) {
            let a = &self.nodes[w[0]];
            let b = &self.nodes[w[1]];
            let dx = b.x - a.x;
            let dz = b.z - a.z;
            let l = dx.hypot(dz).max(1e-4);
            let ux = dx / l;
            let uz = dz / l;
            let edge_opt = a.edges.iter().find(|e| e.to == w[1]);
            let sw_off = edge_opt
                .map(|e| match e.kind {
                    RoadKind::Alley => side_pref * 0.35,
                    RoadKind::Arterial => side_pref * (e.half_w as f64) * 0.84,
                    RoadKind::Local => side_pref * (e.half_w as f64) * 0.79,
                    RoadKind::Highway => 0.0,
                })
                .unwrap_or(0.0);
            let br = if edge_opt.map_or(false, |e| e.is_bridge) { 1.0 } else { 0.0 };
            let rx = uz;
            let rz = -ux;
            let p1 = [b.x + rx * sw_off, b.z + rz * sw_off, b.h + 0.04, br];
            if wps
                .last()
                .map_or(true, |p: &[f64; 4]| (p[0] - p1[0]).hypot(p[1] - p1[1]) > 1.5)
            {
                wps.push(p1);
            }
        }
        wps.push([dest_x, dest_z, dest_h + 0.04, 0.0]);
        wps
    }

    /// Sample exact L16 terrain elevation at tangent `(x, z)` so NO pedestrian or car can EVER float in mid-air!
    #[inline]
    fn sample_ground_h(&self, x: f64, z: f64) -> f64 {
        if !self.use_real_terrain {
            return 100.0; // synthetic unit test flat world
        }
        let d = tangent_to_dir(self.anchor_dir, self.east, self.north, x, z);
        terrain_height(d.x, d.y, d.z, 5.45)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CarState {
    Parked { bay_idx: usize },
    BoardingWait { bay_idx: usize },
    Driving { dest_bay: usize, wp_idx: usize },
    AlightingWait { bay_idx: usize },
}

#[derive(Clone)]
pub struct SimCar {
    pub x: f64,
    pub z: f64,
    pub h: f64,
    pub fx: f64,
    pub fz: f64,
    pub speed: f64,
    pub max_speed: f64,
    pub braking: bool,
    /// Smooth animated door opening `[0.0 = closed .. 1.0 = wide open]` (swings 68° on Sedan, slides on Bus)!
    pub door_open: f32,
    pub kind: ActorKind,
    pub tint: [f32; 3],
    pub state: CarState,
    pub driver_id: Option<usize>,
    pub waypoints: Vec<[f64; 4]>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CitizenState {
    AtDestination { poi_idx: usize, dwell_rem_ms: u32 },
    WalkingToPoi { dest_poi: usize, wp_idx: usize },
    WalkingToCar { car_idx: usize, dest_bay: usize, dest_poi: usize, wp_idx: usize },
    BoardingCar { car_idx: usize, dest_bay: usize, dest_poi: usize, timer_ms: u32 },
    DrivingCar { car_idx: usize, dest_bay: usize, dest_poi: usize },
    AlightingCar { car_idx: usize, dest_poi: usize, timer_ms: u32 },
    WalkingToStation { station_idx: usize, wp_idx: usize },
    WaitingForTrain { station_idx: usize, wait_ms: u32 },
    BoardingTrain { station_idx: usize, dest_station: usize, timer_ms: u32 },
    RidingTrain { dest_station: usize },
    AlightingTrain { station_idx: usize, timer_ms: u32 },
}

#[derive(Clone)]
pub struct Citizen {
    pub x: f64,
    pub z: f64,
    pub h: f64,
    pub fx: f64,
    pub fz: f64,
    pub vx: f64,
    pub vz: f64,
    pub walk_speed: f64,
    pub side_pref: f64,
    pub phase: f32,
    pub tint: [f32; 3],
    pub state: CitizenState,
    pub waypoints: Vec<[f64; 4]>,
    pub standing_still: bool,
    /// Smooth seated / ducking-into-car pose `[0.0 = standing .. 1.0 = seated at steering wheel]`!
    pub sit_pose: f32,
}

/// Persistent stateful multi-agent simulator for Earth cities!
pub struct CitizenWorldSim {
    graph: CityGraph,
    pub cars: Vec<SimCar>,
    pub citizens: Vec<Citizen>,
    loaded_keys: Vec<TileKey>,
    /// Cells of the current neighbourhood that arrived after the graph was built, and for how many frames their
    /// number has not changed.
    late_cells: usize,
    late_frames: u32,
    rng_state: u64,
    last_sim_time: f64,
    has_time: bool,
}

impl Default for CitizenWorldSim {
    fn default() -> Self {
        Self::new()
    }
}

impl CitizenWorldSim {
    pub fn new() -> Self {
        Self {
            graph: CityGraph::default(),
            cars: Vec::new(),
            citizens: Vec::new(),
            loaded_keys: Vec::new(),
            late_cells: 0,
            late_frames: 0,
            rng_state: 0x5EED_C171_CAFE_BABEu64,
            last_sim_time: 0.0,
            has_time: false,
        }
    }

    #[inline]
    fn rand01(&mut self) -> f64 {
        // Fast deterministic SplitMix64 PRNG
        self.rng_state = self.rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    #[inline]
    fn rand_range(&mut self, n: usize) -> usize {
        if n <= 1 {
            0
        } else {
            ((self.rand01() * (n as f64)) as usize).min(n - 1)
        }
    }

    /// Synchronize the unified city navigation graph whenever the camera moves to new city cells.
    pub fn sync_cells(&mut self, cells: &[SimCellRef<'_>], cam_abs: DVec3, mobile: bool) {
        // Cell centres and the graph anchor lie at sea level. Compare there: with the altitude mixed in, the
        // whole population was dealt out anew every frame anywhere above 650 m.
        let cam_abs = cam_abs.normalize().scale(R_EARTH);
        let mut near_keys: Vec<TileKey> = cells
            .iter()
            .filter(|c| {
                c.center.dist(cam_abs) <= 1_150.0
                    && (!c.collider.segments.is_empty()
                        || !c.collider.parking_bays.is_empty()
                        || !c.rail_tracks.is_empty())
            })
            .map(|c| c.key)
            .collect();
        near_keys.sort_unstable_by_key(|k| (k.face, k.level, k.ix, k.iy));

        if near_keys.is_empty() {
            if !self.loaded_keys.is_empty() {
                self.loaded_keys.clear();
                self.cars.clear();
                self.citizens.clear();
                self.graph = CityGraph::default();
            }
            return;
        }

        // Only rebuild the city graph & re-seed agents if the active neighborhood changed meaningfully
        // (either camera moved > 650m from graph anchor, or we had no graph / significantly more cells arrived!)
        let anchor_moved = self.graph.anchor_center.len_sq() < 1.0
            || self.graph.anchor_center.dist(cam_abs) > 650.0;
        // Workers deliver cells one by one, usually after the first graph was built: count those that belong to
        // the current neighbourhood but are not in it, and rebuild once no more are coming in
        let late = cells
            .iter()
            .filter(|c| c.center.dist(self.graph.anchor_center) <= 1_150.0 && near_keys.contains(&c.key) && !self.loaded_keys.contains(&c.key))
            .count();
        self.late_frames = if late > 0 && late == self.late_cells { self.late_frames + 1 } else { 0 };
        self.late_cells = late;
        let grown = late > 0 && (self.cars.is_empty() && self.citizens.is_empty() || self.late_frames >= 45);
        if !anchor_moved && !self.loaded_keys.is_empty() && !grown {
            return;
        }
        self.late_cells = 0;
        self.late_frames = 0;

        self.loaded_keys = near_keys;
        self.rebuild_graph_and_seed(cells, cam_abs, mobile);
    }

    fn rebuild_graph_and_seed(&mut self, cells: &[SimCellRef<'_>], cam_abs: DVec3, mobile: bool) {
        let anchor_dir = cam_abs.normalize();
        let anchor_center = anchor_dir.scale(R_EARTH);
        let ref_a = if anchor_dir.y.abs() < 0.92 { DVec3::Y } else { DVec3::X };
        let east = ref_a.cross(anchor_dir).normalize();
        let north = anchor_dir.cross(east).normalize();

        let mut graph = CityGraph {
            use_real_terrain: true,
            anchor_center,
            anchor_dir,
            east,
            north,
            ..Default::default()
        };

        // Spatial quantization map (2.6m buckets) to weld intersections & cross-cell road links!
        let mut node_map: HashMap<(i32, i32), usize> = HashMap::with_capacity(2048);
        let get_or_add_node = |g: &mut CityGraph,
                               map: &mut HashMap<(i32, i32), usize>,
                               x: f64,
                               z: f64,
                               h: f64|
         -> usize {
            let key = ((x / 2.6).round() as i32, (z / 2.6).round() as i32);
            if let Some(&idx) = map.get(&key) {
                return idx;
            }
            let idx = g.nodes.len();
            g.nodes.push(GraphNode { x, z, h, edges: Vec::with_capacity(4) });
            map.insert(key, idx);
            idx
        };

        let mut seen_routes: HashMap<u64, usize> = HashMap::new();

        for cell in cells {
            let d_cell = cell.center.dist(cam_abs);
            if d_cell > 2_400.0 {
                continue;
            }
            let c_dir = cell.center.normalize();
            let c_east = cell.collider.east;
            let c_north = cell.collider.north;
            if c_east.len_sq() < 0.5 || c_north.len_sq() < 0.5 {
                continue;
            }

            let project_pt = |lx: f64, lz: f64, lh: f64| -> (f64, f64, f64) {
                let d = tangent_to_dir(c_dir, c_east, c_north, lx, lz);
                let abs = d.scale(R_EARTH + lh);
                let rel = abs.sub(anchor_center);
                (rel.dot(east), rel.dot(north), abs.len() - R_EARTH)
            };

            // 1. Ingest road & alley segments into the welded navigation graph (within 1,250m)
            if d_cell <= 1_250.0 {
            for seg in &cell.collider.segments {
                let (x0, z0, h0) = project_pt(seg.x0, seg.z0, seg.h0);
                let (x1, z1, h1) = project_pt(seg.x1, seg.z1, seg.h1);
                if x0.abs().max(z0.abs()) > 980.0 && x1.abs().max(z1.abs()) > 980.0 {
                    continue;
                }
                let n0 = get_or_add_node(&mut graph, &mut node_map, x0, z0, h0);
                let n1 = get_or_add_node(&mut graph, &mut node_map, x1, z1, h1);
                if n0 == n1 {
                    continue;
                }
                let len = (x1 - x0).hypot(z1 - z0) as f32;
                let drivable = seg.kind != RoadKind::Alley;
                let walkable = seg.kind != RoadKind::Highway && !(seg.is_bridge && seg.kind == RoadKind::Local);
                let hw = seg.half_w as f32;
                if !graph.nodes[n0].edges.iter().any(|e| e.to == n1) {
                    graph.nodes[n0].edges.push(GraphEdge {
                        to: n1,
                        len,
                        half_w: hw,
                        kind: seg.kind,
                        drivable,
                        walkable,
                        is_bridge: seg.is_bridge,
                    });
                }
                if !graph.nodes[n1].edges.iter().any(|e| e.to == n0) {
                    graph.nodes[n1].edges.push(GraphEdge {
                        to: n0,
                        len,
                        half_w: hw,
                        kind: seg.kind,
                        drivable,
                        walkable,
                        is_bridge: seg.is_bridge,
                    });
                }
            }

            // 2. Collect Parking Bays
            for bay in &cell.collider.parking_bays {
                let (bx, bz, bh) = project_pt(bay.x as f64, bay.z as f64, bay.h as f64);
                if bx.abs().max(bz.abs()) > 900.0 {
                    continue;
                }
                let (ex, ez, _) = project_pt(bay.entry_x as f64, bay.entry_z as f64, bay.h as f64);
                let (wx, wz, _) = project_pt(bay.walk_x as f64, bay.walk_z as f64, bay.h as f64);
                let f_world = c_east.scale(bay.fx as f64).add(c_north.scale(bay.fz as f64));
                let fx = f_world.dot(east);
                let fz = f_world.dot(north);
                let fl = fx.hypot(fz).max(1e-4);
                graph.bays.push(SimBay {
                    x: bx,
                    z: bz,
                    h: bh,
                    fx: fx / fl,
                    fz: fz / fl,
                    entry_x: ex,
                    entry_z: ez,
                    walk_x: wx,
                    walk_z: wz,
                    kind: bay.kind,
                    road_node: 0,
                    walk_node: 0,
                    occupant_car: None,
                    reserved_by_car: None,
                });
            }

            // 3. Collect Walkable POIs (Homes, Commercial Shops/Offices, Industrial, Shopping Malls, Stations)
            for poi in &cell.collider.pois {
                let (px, pz, ph) = project_pt(poi.x as f64, poi.z as f64, poi.h as f64);
                if px.abs().max(pz.abs()) > 900.0 {
                    continue;
                }
                graph.pois.push(SimPoi {
                    x: px,
                    z: pz,
                    h: ph,
                    kind: poi.kind,
                    walk_node: 0,
                });
            }
            } // end if d_cell <= 1_250.0

            // 4. Collect Passenger Railway Station Platforms up to 2,400m (exact match to visible stopping trains!)
            for track in cell.rail_tracks {
                if track.is_freight || track.total_len < 65.0 || track.pts.len() < 2 {
                    continue;
                }
                if seen_routes.contains_key(&track.route_id) {
                    continue;
                }
                let len_f = track.total_len as f64;
                let car_pitch = 11.4;
                let half_consist = car_pitch; // 3-car consist -> `(3-1)/2 * 11.4 = 11.4`
                let start_s = (track.stop_start_m as f64).clamp(half_consist + 2.0, (len_f * 0.45).max(half_consist + 2.0));
                let end_s = (track.stop_end_m as f64).clamp((start_s + 20.0).min(len_f - half_consist - 2.0), len_f - half_consist - 2.0);
                if end_s <= start_s + 10.0 {
                    continue;
                }
                let speed = 22.0;
                let accel = 1.65;
                let dwell_s = 5.5;
                let phase_s = hash3a(
                    (track.route_id & 0xffff) as i32,
                    ((track.route_id >> 16) & 0xffff) as i32,
                    19,
                    9973,
                ) * 120.0;

                let sample_track_local = |s_m: f64| -> (f64, f64, f64, f64, f64) {
                    let mut rem = s_m.clamp(0.0, len_f);
                    for w in track.pts.windows(2) {
                        let dx = (w[1][0] - w[0][0]) as f64;
                        let dz = (w[1][1] - w[0][1]) as f64;
                        let dh = (w[1][2] - w[0][2]) as f64;
                        let sl = dx.hypot(dz).max(1e-4);
                        if rem <= sl {
                            let t = (rem / sl).clamp(0.0, 1.0);
                            let lx = w[0][0] as f64 + dx * t;
                            let lz = w[0][1] as f64 + dz * t;
                            let lh = w[0][2] as f64 + dh * t;
                            let (px, pz, ph) = project_pt(lx, lz, lh);
                            let f_w = c_east.scale(dx).add(c_north.scale(dz));
                            let fx = f_w.dot(east);
                            let fz = f_w.dot(north);
                            let fl = fx.hypot(fz).max(1e-4);
                            return (px, pz, ph, fx / fl, fz / fl);
                        }
                        rem -= sl;
                    }
                    let last = *track.pts.last().unwrap();
                    let (px, pz, ph) = project_pt(last[0] as f64, last[1] as f64, last[2] as f64);
                    (px, pz, ph, 1.0, 0.0)
                };

                let (ax, az, ah, afx, afz) = sample_track_local(start_s);
                let (bx, bz, bh, bfx, bfz) = sample_track_local(end_s);
                // Right platform side sits ~3.8m beside track centerline (+0.85m platform height!)
                let arx = afz;
                let arz = -afx;
                let brx = bfz;
                let brz = -bfx;

                let idx_a = graph.stations.len();
                let idx_b = idx_a + 1;
                seen_routes.insert(track.route_id, idx_a);
                graph.stations.push(SimRailStation {
                    route_id: track.route_id,
                    is_end_b: false,
                    wait_x: ax + arx * 4.2,
                    wait_z: az + arz * 4.2,
                    wait_h: ah + 0.90,
                    door_x: ax + arx * 1.9,
                    door_z: az + arz * 1.9,
                    door_h: ah + 0.90,
                    face_x: -arx,
                    face_z: -arz,
                    walk_node: 0,
                    partner_idx: Some(idx_b),
                    start_s,
                    end_s,
                    speed,
                    accel,
                    dwell_s,
                    phase_s,
                });
                graph.stations.push(SimRailStation {
                    route_id: track.route_id,
                    is_end_b: true,
                    wait_x: bx + brx * 4.2,
                    wait_z: bz + brz * 4.2,
                    wait_h: bh + 0.90,
                    door_x: bx + brx * 1.9,
                    door_z: bz + brz * 1.9,
                    door_h: bh + 0.90,
                    face_x: -brx,
                    face_z: -brz,
                    walk_node: 0,
                    partner_idx: Some(idx_a),
                    start_s,
                    end_s,
                    speed,
                    accel,
                    dwell_s,
                    phase_s,
                });
            }
        }

        // Index drivable & walkable nodes
        for (i, n) in graph.nodes.iter().enumerate() {
            if n.edges.iter().any(|e| e.drivable) {
                graph.drivable_nodes.push(i);
            }
            if n.edges.iter().any(|e| e.walkable) {
                graph.walkable_nodes.push(i);
            }
        }
        if graph.nodes.is_empty() || graph.walkable_nodes.is_empty() {
            self.graph = graph;
            self.cars.clear();
            self.citizens.clear();
            return;
        }

        // Snap every ParkingBay, WorldPoi & RailStation to its nearest road / walk graph node!
        for i in 0..graph.bays.len() {
            let ex = graph.bays[i].entry_x;
            let ez = graph.bays[i].entry_z;
            let wx = graph.bays[i].walk_x;
            let wz = graph.bays[i].walk_z;
            graph.bays[i].road_node = graph.nearest_node(ex, ez, true).unwrap_or(0);
            graph.bays[i].walk_node = graph.nearest_node(wx, wz, false).unwrap_or(0);
        }
        for i in 0..graph.pois.len() {
            let px = graph.pois[i].x;
            let pz = graph.pois[i].z;
            graph.pois[i].walk_node = graph.nearest_node(px, pz, false).unwrap_or(0);
        }
        for i in 0..graph.stations.len() {
            let sx = graph.stations[i].wait_x;
            let sz = graph.stations[i].wait_z;
            graph.stations[i].walk_node = graph.nearest_node(sx, sz, false).unwrap_or(0);
        }

        self.graph = graph;
        self.seed_population(mobile);
    }

    /// Seed persistent owned cars inside striped Parking Bays & autonomous goal-driven citizens!
    fn seed_population(&mut self, mobile: bool) {
        self.cars.clear();
        self.citizens.clear();

        let n_bays = self.graph.bays.len();
        let n_pois = self.graph.pois.len();
        if n_pois == 0 && n_bays == 0 {
            return;
        }

        let car_colors: [[f32; 3]; 8] = [
            [0.86, 0.20, 0.18], // crimson
            [0.18, 0.44, 0.84], // cobalt blue
            [0.92, 0.93, 0.94], // pearl white
            [0.64, 0.68, 0.72], // metallic silver
            [0.94, 0.76, 0.14], // taxi yellow
            [0.16, 0.56, 0.42], // forest emerald
            [0.24, 0.26, 0.30], // charcoal
            [0.88, 0.46, 0.14], // sunset orange
        ];
        let ped_colors: [[f32; 3]; 8] = [
            [0.88, 0.24, 0.22],
            [0.18, 0.50, 0.88],
            [0.20, 0.68, 0.38],
            [0.94, 0.76, 0.16],
            [0.92, 0.92, 0.94],
            [0.74, 0.30, 0.76],
            [0.92, 0.48, 0.14],
            [0.28, 0.32, 0.38],
        ];

        // 1. Place persistent physical SimCars parked cleanly in ~55% of available parking bays
        //    (leaving ~45% of bays open so incoming drivers always find free stalls to park in!)
        let max_cars = if mobile { 28 } else { 72 };
        let target_cars = ((n_bays * 55) / 100).min(max_cars);
        let mut bay_order: Vec<usize> = (0..n_bays).collect();
        // Fisher-Yates shuffle
        for i in (1..bay_order.len()).rev() {
            let j = self.rand_range(i + 1);
            bay_order.swap(i, j);
        }
        for &bi in bay_order.iter().take(target_cars) {
            let bay = self.graph.bays[bi];
            let r_kind = self.rand01();
            let kind = if bay.kind == PoiKind::Industrial && r_kind < 0.40 {
                ActorKind::Truck
            } else if bay.kind == PoiKind::ShoppingMall && r_kind < 0.12 {
                ActorKind::Bus
            } else {
                ActorKind::Sedan
            };
            let tint = car_colors[self.rand_range(car_colors.len())];
            let max_spd = match kind {
                ActorKind::Bus => 9.8 + 1.8 * self.rand01(),
                ActorKind::Truck => 9.2 + 2.0 * self.rand01(),
                _ => 11.2 + 3.4 * self.rand01(),
            };
            let car_idx = self.cars.len();
            self.graph.bays[bi].occupant_car = Some(car_idx);
            self.cars.push(SimCar {
                x: bay.x,
                z: bay.z,
                h: bay.h,
                fx: bay.fx,
                fz: bay.fz,
                speed: 0.0,
                max_speed: max_spd,
                braking: false,
                door_open: 0.0,
                kind,
                tint,
                state: CarState::Parked { bay_idx: bi },
                driver_id: None,
                waypoints: Vec::new(),
            });
        }

        // 2. Spawn persistent Autonomous Citizens (sparse, organic & immediately purposeful!)
        let target_cits = if mobile { 36 } else { 96 };
        let n_cits = target_cits.min((n_pois * 2).max(n_bays).max(16));
        for ci in 0..n_cits {
            let tint = ped_colors[self.rand_range(ped_colors.len())];
            let walk_speed = 1.05 + 0.55 * self.rand01();
            let side_pref = if self.rand01() < 0.5 { 1.0 } else { -1.0 };
            let phase = (self.rand01() * std::f64::consts::TAU) as f32;

            // Seed a few dedicated railway commuters directly on/near passenger station platforms
            // so visiting ANY station shows passengers waiting, boarding, riding & alighting!
            if ci < self.graph.stations.len().min(6) {
                let st = self.graph.stations[ci];
                let jitter = (self.rand01() - 0.5) * 4.5;
                self.citizens.push(Citizen {
                    x: st.wait_x + st.face_z * jitter,
                    z: st.wait_z - st.face_x * jitter,
                    h: st.wait_h,
                    fx: st.face_x,
                    fz: st.face_z,
                    vx: 0.0,
                    vz: 0.0,
                    walk_speed,
                    side_pref,
                    phase,
                    tint,
                    state: CitizenState::WaitingForTrain {
                        station_idx: ci,
                        wait_ms: 0,
                    },
                    waypoints: Vec::new(),
                    standing_still: true,
                    sit_pose: 0.0,
                });
                continue;
            }

            let (sx, sz, sh, init_poi) = if n_pois > 0 {
                let pi = self.rand_range(n_pois);
                let p = self.graph.pois[pi];
                let gh = self.graph.sample_ground_h(p.x, p.z);
                (p.x, p.z, p.h.clamp(gh + 0.03, gh + 0.35), pi)
            } else {
                let bi = self.rand_range(n_bays);
                let b = self.graph.bays[bi];
                let gh = self.graph.sample_ground_h(b.walk_x, b.walk_z);
                (b.walk_x, b.walk_z, b.h.clamp(gh + 0.03, gh + 0.35), 0)
            };

            let cid = self.citizens.len();
            self.citizens.push(Citizen {
                x: sx,
                z: sz,
                h: sh + 0.04,
                fx: 1.0,
                fz: 0.0,
                vx: 0.0,
                vz: 0.0,
                walk_speed,
                side_pref,
                phase,
                tint,
                state: CitizenState::AtDestination {
                    poi_idx: init_poi,
                    dwell_rem_ms: 500,
                },
                waypoints: Vec::new(),
                standing_still: true,
                sit_pose: 0.0,
            });

            // Immediately dispatch ~80% of citizens onto purposeful trips (walking, boarding/driving cars,
            // or commuting via train stations!) so the city is naturally alive from frame 1!
            let roll = self.rand01();
            if roll < 0.82 {
                self.dispatch_next_trip(cid, init_poi, ci < target_cars / 2);
            } else {
                let dwell = (2000.0 + self.rand01() * 14000.0) as u32;
                self.citizens[cid].state = CitizenState::AtDestination {
                    poi_idx: init_poi,
                    dwell_rem_ms: dwell,
                };
            }
        }
    }

    /// Pick a purposeful next trip for citizen `cid` currently at `cur_poi`:
    /// - Train Commute (if passenger rail stations exist nearby), OR
    /// - Drive a Parked Car from a nearby Parking Bay -> Destination Parking Bay (e.g. Shopping Mall!), OR
    /// - Organic A* Walk along sidewalks & residential alleys!
    fn dispatch_next_trip(&mut self, cid: usize, cur_poi: usize, prefer_car: bool) {
        let cx = self.citizens[cid].x;
        let cz = self.citizens[cid].z;
        let side_pref = self.citizens[cid].side_pref;
        let start_walk = self.graph.nearest_node(cx, cz, false).unwrap_or(0);

        // 1. Railway Station Commute (~24% chance whenever passenger train stations exist within 340m!)
        if !self.graph.stations.is_empty() && !prefer_car && self.rand01() < 0.24 {
            let mut best_st: Option<(usize, f64)> = None;
            for (si, st) in self.graph.stations.iter().enumerate() {
                if st.partner_idx.is_none() {
                    continue;
                }
                let d = (st.wait_x - cx).hypot(st.wait_z - cz);
                if d < 340.0 && best_st.map_or(true, |b| d < b.1) {
                    best_st = Some((si, d));
                }
            }
            if let Some((st_idx, _)) = best_st {
                let st = self.graph.stations[st_idx];
                let wps = if let Some(path) = self.graph.find_path(start_walk, st.walk_node, false) {
                    self.graph.build_walk_waypoints(&path, st.wait_x, st.wait_z, st.wait_h, side_pref)
                } else {
                    vec![[st.wait_x, st.wait_z, st.wait_h, 0.0]]
                };
                self.citizens[cid].waypoints = wps;
                self.citizens[cid].state = CitizenState::WalkingToStation {
                    station_idx: st_idx,
                    wp_idx: 0,
                };
                self.citizens[cid].standing_still = false;
                return;
            }
        }

        // 2. Drive a Parked Car to a Destination Parking Bay (e.g. House -> Shopping Mall, Mall -> Office/Home)!
        if !self.cars.is_empty() && (prefer_car || self.rand01() < 0.56) {
            // Find the closest available Parked car with NO driver assigned yet!
            let mut best_car: Option<(usize, usize, f64)> = None;
            for (car_i, car) in self.cars.iter().enumerate() {
                if car.driver_id.is_some() {
                    continue;
                }
                if let CarState::Parked { bay_idx } = car.state {
                    let d = (car.x - cx).hypot(car.z - cz);
                    let max_walk_to_car = if prefer_car { 260.0 } else { 130.0 };
                    if d < max_walk_to_car && best_car.map_or(true, |b| d < b.2) {
                        best_car = Some((car_i, bay_idx, d));
                    }
                }
            }
            if let Some((car_i, orig_bay_idx, _)) = best_car {
                // Choose a vacant destination bay (preferring Shopping Malls & different POI kinds, 90..700m away!)
                let orig_bay = self.graph.bays[orig_bay_idx];
                let mut cand_bays: Vec<usize> = Vec::with_capacity(24);
                for (bi, b) in self.graph.bays.iter().enumerate() {
                    if bi == orig_bay_idx || b.occupant_car.is_some() || b.reserved_by_car.is_some() {
                        continue;
                    }
                    let d = (b.x - orig_bay.x).hypot(b.z - orig_bay.z);
                    if d >= 75.0 && d <= 750.0 {
                        // Weight Shopping Malls & Stations 3x higher so shoppers noticeably flock to Malls!
                        let w = if b.kind == PoiKind::ShoppingMall && orig_bay.kind != PoiKind::ShoppingMall {
                            3
                        } else if b.kind != orig_bay.kind {
                            2
                        } else {
                            1
                        };
                        for _ in 0..w {
                            cand_bays.push(bi);
                        }
                    }
                }
                if !cand_bays.is_empty() {
                    let dest_bay_idx = cand_bays[self.rand_range(cand_bays.len())];
                    let dest_road_node = self.graph.bays[dest_bay_idx].road_node;
                    if let Some(road_path) = self.graph.find_path(orig_bay.road_node, dest_road_node, true) {
                        // Reserve car + destination bay so nobody else claims them!
                        self.cars[car_i].driver_id = Some(cid);
                        self.cars[car_i].waypoints =
                            self.graph.build_car_waypoints(&road_path, orig_bay_idx, dest_bay_idx);
                        self.graph.bays[dest_bay_idx].reserved_by_car = Some(car_i);

                        // Walk from current location to the car's driver-side door!
                        let car = &self.cars[car_i];
                        let rx = car.fz;
                        let rz = -car.fx;
                        let door_x = car.x + rx * 1.25;
                        let door_z = car.z + rz * 1.25;
                        let wps = if let Some(wp) = self.graph.find_path(start_walk, orig_bay.walk_node, false) {
                            self.graph.build_walk_waypoints(&wp, door_x, door_z, car.h, side_pref)
                        } else {
                            vec![[door_x, door_z, car.h + 0.04, 0.0]]
                        };

                        // Pick associated destination POI near the destination parking bay
                        let db = self.graph.bays[dest_bay_idx];
                        let dest_poi = self.nearest_poi_to(db.walk_x, db.walk_z).unwrap_or(cur_poi);

                        self.citizens[cid].waypoints = wps;
                        self.citizens[cid].state = CitizenState::WalkingToCar {
                            car_idx: car_i,
                            dest_bay: dest_bay_idx,
                            dest_poi,
                            wp_idx: 0,
                        };
                        self.citizens[cid].standing_still = false;
                        return;
                    }
                }
            }
        }

        // 3. Purposeful Pedestrian Walk to a Random Nearby Destination (Home, Shop, Mall, Station)!
        if self.graph.pois.len() >= 2 {
            let mut cands: Vec<usize> = Vec::with_capacity(24);
            for (pi, p) in self.graph.pois.iter().enumerate() {
                if pi == cur_poi {
                    continue;
                }
                let d = (p.x - cx).hypot(p.z - cz);
                if d >= 24.0 && d <= 260.0 {
                    let w = if p.kind == PoiKind::ShoppingMall { 2 } else { 1 };
                    for _ in 0..w {
                        cands.push(pi);
                    }
                }
            }
            if !cands.is_empty() {
                let dest_poi = cands[self.rand_range(cands.len())];
                let dp = self.graph.pois[dest_poi];
                if let Some(path) = self.graph.find_path(start_walk, dp.walk_node, false) {
                    let wps = self
                        .graph
                        .build_walk_waypoints(&path, dp.x, dp.z, dp.h, side_pref);
                    self.citizens[cid].waypoints = wps;
                    self.citizens[cid].state = CitizenState::WalkingToPoi {
                        dest_poi,
                        wp_idx: 0,
                    };
                    self.citizens[cid].standing_still = false;
                    return;
                }
            }
        }

        // Fallback: relax briefly at current location before retrying
        self.citizens[cid].state = CitizenState::AtDestination {
            poi_idx: cur_poi,
            dwell_rem_ms: 4000,
        };
        self.citizens[cid].standing_still = true;
    }

    fn nearest_poi_to(&self, x: f64, z: f64) -> Option<usize> {
        let mut best: Option<(usize, f64)> = None;
        for (i, p) in self.graph.pois.iter().enumerate() {
            let d2 = (p.x - x) * (p.x - x) + (p.z - z) * (p.z - z);
            if best.map_or(true, |b| d2 < b.1) {
                best = Some((i, d2));
            }
        }
        best.map(|b| b.0)
    }

    /// Advance ALL autonomous citizens, parked/driving cars, collision avoidance & train commuters!
    pub fn step(&mut self, sim_time: f64, craft_abs: DVec3) {
        let dt = if !self.has_time {
            self.has_time = true;
            self.last_sim_time = sim_time;
            1.0 / 60.0
        } else {
            let raw = sim_time - self.last_sim_time;
            self.last_sim_time = sim_time;
            raw.clamp(0.0, 0.10)
        };
        if dt <= 1e-5 || self.graph.nodes.is_empty() {
            return;
        }
        let dt_ms = (dt * 1000.0).round() as u32;
        let (craft_x, craft_z, _) = self.graph.to_local(craft_abs);

        // Snapshot current pedestrian & car positions for symmetric collision avoidance!
        let ped_snap: Vec<(f64, f64, f64, f64, bool)> = self
            .citizens
            .iter()
            .map(|c| {
                let walking = matches!(
                    c.state,
                    CitizenState::WalkingToPoi { .. }
                        | CitizenState::WalkingToCar { .. }
                        | CitizenState::WalkingToStation { .. }
                );
                (c.x, c.z, c.vx, c.vz, walking)
            })
            .collect();
        let car_snap: Vec<(f64, f64, f64, f64, f64)> = self
            .cars
            .iter()
            .map(|c| (c.x, c.z, c.fx, c.fz, c.speed))
            .collect();

        // ---------------------------------------------------------------------
        // 1. STEP AUTONOMOUS CITIZENS (State Machine + Social-Force Avoidance!)
        // ---------------------------------------------------------------------
        let mut pending_dispatches: Vec<(usize, usize)> = Vec::new();
        for cid in 0..self.citizens.len() {
            let st = self.citizens[cid].state;
            match st {
                CitizenState::AtDestination { poi_idx, dwell_rem_ms } => {
                    self.citizens[cid].standing_still = true;
                    self.citizens[cid].vx = 0.0;
                    self.citizens[cid].vz = 0.0;
                    if dwell_rem_ms <= dt_ms {
                        pending_dispatches.push((cid, poi_idx));
                    } else {
                        self.citizens[cid].state = CitizenState::AtDestination {
                            poi_idx,
                            dwell_rem_ms: dwell_rem_ms - dt_ms,
                        };
                    }
                }
                CitizenState::WalkingToPoi { dest_poi, wp_idx } => {
                    let arrived = self.step_walking_citizen(cid, wp_idx, dt, &ped_snap, &car_snap, craft_x, craft_z);
                    if let Some(next_wp) = arrived {
                        self.citizens[cid].state = CitizenState::WalkingToPoi {
                            dest_poi,
                            wp_idx: next_wp,
                        };
                    } else {
                        let dwell = (4500.0 + self.rand01() * 11000.0) as u32;
                        self.citizens[cid].state = CitizenState::AtDestination {
                            poi_idx: dest_poi,
                            dwell_rem_ms: dwell,
                        };
                    }
                }
                CitizenState::WalkingToCar { car_idx, dest_bay, dest_poi, wp_idx } => {
                    let arrived = self.step_walking_citizen(cid, wp_idx, dt, &ped_snap, &car_snap, craft_x, craft_z);
                    if let Some(next_wp) = arrived {
                        self.citizens[cid].state = CitizenState::WalkingToCar {
                            car_idx,
                            dest_bay,
                            dest_poi,
                            wp_idx: next_wp,
                        };
                    } else {
                        // Reached the parked car's driver door -> begin visible Boarding animation!
                        if car_idx < self.cars.len() {
                            if let CarState::Parked { bay_idx } = self.cars[car_idx].state {
                                self.cars[car_idx].state = CarState::BoardingWait { bay_idx };
                                self.cars[car_idx].braking = true;
                            }
                            let c = &self.cars[car_idx];
                            let to_cx = c.x - self.citizens[cid].x;
                            let to_cz = c.z - self.citizens[cid].z;
                            let l = to_cx.hypot(to_cz).max(1e-4);
                            self.citizens[cid].fx = to_cx / l;
                            self.citizens[cid].fz = to_cz / l;
                        }
                        self.citizens[cid].standing_still = true;
                        self.citizens[cid].state = CitizenState::BoardingCar {
                            car_idx,
                            dest_bay,
                            dest_poi,
                            timer_ms: 0,
                        };
                    }
                }
                CitizenState::BoardingCar { car_idx, dest_bay, dest_poi, timer_ms } => {
                    // Detailed 3-stage 1.8s boarding sequence:
                    // Stage 1 (0..450ms):  Car door smoothly swings wide open (`0° -> 68°`) while driver waits beside door
                    // Stage 2 (450..1250ms): Driver steps through open doorway onto driver's seat, ducks & bends legs (`sit_pose: 0 -> 1`)
                    // Stage 3 (1250..1800ms): Seated driver pivots facing steering wheel while door smoothly swings shut (`68° -> 0°`)!
                    let next_t = timer_ms + dt_ms;
                    if car_idx < self.cars.len() {
                        let (cx, cz, ch, cfx, cfz) = {
                            let c = &self.cars[car_idx];
                            (c.x, c.z, c.h, c.fx, c.fz)
                        };
                        let rx = cfz;
                        let rz = -cfx;
                        let smooth = |v: f64| {
                            let c = v.clamp(0.0, 1.0);
                            c * c * (3.0 - 2.0 * c)
                        };
                        let (door_o, step_u, sit_u) = if next_t < 450 {
                            (smooth((next_t as f64) / 450.0), 0.0, 0.0)
                        } else if next_t < 1250 {
                            let u = smooth(((next_t - 450) as f64) / 800.0);
                            (1.0, u, u)
                        } else {
                            let u = smooth(((next_t - 1250) as f64) / 550.0);
                            (1.0 - u, 1.0, 1.0)
                        };
                        self.cars[car_idx].door_open = door_o as f32;
                        let lat = 1.32 * (1.0 - step_u) + 0.36 * step_u;
                        let fwd_off = -0.02 * step_u;
                        self.citizens[cid].x = cx + rx * lat + cfx * fwd_off;
                        self.citizens[cid].z = cz + rz * lat + cfz * fwd_off;
                        self.citizens[cid].h = ch + 0.04 - 0.34 * sit_u;
                        // Smoothly pivot from facing inward (`-rx, -rz`) to facing forward along windshield (`cfx, cfz`)!
                        let fx = (-rx) * (1.0 - step_u) + cfx * step_u;
                        let fz = (-rz) * (1.0 - step_u) + cfz * step_u;
                        let fl = fx.hypot(fz).max(1e-4);
                        self.citizens[cid].fx = fx / fl;
                        self.citizens[cid].fz = fz / fl;
                        self.citizens[cid].sit_pose = sit_u as f32;
                        self.citizens[cid].standing_still = step_u < 0.05 || step_u > 0.95;
                    }
                    if next_t >= 1800 {
                        // Door is now 100% closed & driver is seated inside -> release origin bay & start driving!
                        if car_idx < self.cars.len() {
                            if let CarState::BoardingWait { bay_idx } = self.cars[car_idx].state {
                                if bay_idx < self.graph.bays.len() {
                                    self.graph.bays[bay_idx].occupant_car = None;
                                }
                            }
                            self.cars[car_idx].door_open = 0.0;
                            self.cars[car_idx].state = CarState::Driving { dest_bay, wp_idx: 0 };
                            self.cars[car_idx].braking = false;
                        }
                        self.citizens[cid].sit_pose = 1.0;
                        self.citizens[cid].state = CitizenState::DrivingCar {
                            car_idx,
                            dest_bay,
                            dest_poi,
                        };
                    } else {
                        self.citizens[cid].state = CitizenState::BoardingCar {
                            car_idx,
                            dest_bay,
                            dest_poi,
                            timer_ms: next_t,
                        };
                    }
                }
                CitizenState::DrivingCar { car_idx, dest_bay: _, dest_poi } => {
                    if car_idx < self.cars.len() {
                        let car = &self.cars[car_idx];
                        let rx = car.fz;
                        let rz = -car.fx;
                        // Keep seated driver accurately positioned in the right-hand driver's seat!
                        self.citizens[cid].x = car.x + rx * 0.36;
                        self.citizens[cid].z = car.z + rz * 0.36;
                        self.citizens[cid].h = car.h - 0.30;
                        self.citizens[cid].fx = car.fx;
                        self.citizens[cid].fz = car.fz;
                        self.citizens[cid].sit_pose = 1.0;
                        self.citizens[cid].standing_still = true;
                        // Once the car has come to a complete stop inside its destination bay -> Alight!
                        if let CarState::AlightingWait { .. } = car.state {
                            self.citizens[cid].state = CitizenState::AlightingCar {
                                car_idx,
                                dest_poi,
                                timer_ms: 0,
                            };
                        }
                    }
                }
                CitizenState::AlightingCar { car_idx, dest_poi, timer_ms } => {
                    // Detailed 3-stage 1.8s alighting sequence:
                    // Stage 1 (0..450ms):  Door swings wide open (`0° -> 68°`)
                    // Stage 2 (450..1250ms): Driver pivots outward, rises from seat (`sit_pose: 1 -> 0`) & steps onto pavement
                    // Stage 3 (1250..1800ms): Door smoothly swings shut (`68° -> 0°`) before driver walks away!
                    let next_t = timer_ms + dt_ms;
                    if car_idx < self.cars.len() {
                        let (cx, cz, ch, cfx, cfz) = {
                            let c = &self.cars[car_idx];
                            (c.x, c.z, c.h, c.fx, c.fz)
                        };
                        let rx = cfz;
                        let rz = -cfx;
                        let smooth = |v: f64| {
                            let c = v.clamp(0.0, 1.0);
                            c * c * (3.0 - 2.0 * c)
                        };
                        let (door_o, step_u, sit_u) = if next_t < 450 {
                            (smooth((next_t as f64) / 450.0), 0.0, 1.0)
                        } else if next_t < 1250 {
                            let u = smooth(((next_t - 450) as f64) / 800.0);
                            (1.0, u, 1.0 - u)
                        } else {
                            let u = smooth(((next_t - 1250) as f64) / 550.0);
                            (1.0 - u, 1.0, 0.0)
                        };
                        self.cars[car_idx].door_open = door_o as f32;
                        let lat = 0.36 * (1.0 - step_u) + 1.38 * step_u;
                        self.citizens[cid].x = cx + rx * lat;
                        self.citizens[cid].z = cz + rz * lat;
                        self.citizens[cid].h = ch + 0.04 - 0.34 * sit_u;
                        let fx = cfx * (1.0 - step_u) + rx * step_u;
                        let fz = cfz * (1.0 - step_u) + rz * step_u;
                        let fl = fx.hypot(fz).max(1e-4);
                        self.citizens[cid].fx = fx / fl;
                        self.citizens[cid].fz = fz / fl;
                        self.citizens[cid].sit_pose = sit_u as f32;
                        self.citizens[cid].standing_still = step_u < 0.05 || step_u > 0.95;
                    }
                    if next_t >= 1800 {
                        // Door closed -> car returns cleanly to motionless Parked state with engine OFF!
                        if car_idx < self.cars.len() {
                            self.cars[car_idx].door_open = 0.0;
                            if let CarState::AlightingWait { bay_idx } = self.cars[car_idx].state {
                                self.cars[car_idx].state = CarState::Parked { bay_idx };
                                self.cars[car_idx].driver_id = None;
                                self.cars[car_idx].braking = false;
                                if bay_idx < self.graph.bays.len() {
                                    self.graph.bays[bay_idx].occupant_car = Some(car_idx);
                                    self.graph.bays[bay_idx].reserved_by_car = None;
                                }
                            }
                        }
                        self.citizens[cid].sit_pose = 0.0;
                        // Now walk from the parking bay straight into the Mall / Izakaya / Building / Station!
                        if dest_poi < self.graph.pois.len() {
                            let dp = self.graph.pois[dest_poi];
                            self.citizens[cid].waypoints = vec![[dp.x, dp.z, dp.h + 0.04, 0.0]];
                            self.citizens[cid].state = CitizenState::WalkingToPoi {
                                dest_poi,
                                wp_idx: 0,
                            };
                            self.citizens[cid].standing_still = false;
                        } else {
                            pending_dispatches.push((cid, 0));
                        }
                    } else {
                        self.citizens[cid].state = CitizenState::AlightingCar {
                            car_idx,
                            dest_poi,
                            timer_ms: next_t,
                        };
                    }
                }
                CitizenState::WalkingToStation { station_idx, wp_idx } => {
                    let arrived = self.step_walking_citizen(cid, wp_idx, dt, &ped_snap, &car_snap, craft_x, craft_z);
                    if let Some(next_wp) = arrived {
                        self.citizens[cid].state = CitizenState::WalkingToStation {
                            station_idx,
                            wp_idx: next_wp,
                        };
                    } else {
                        // Arrived on platform -> face the track calmly & wait for the real train!
                        if station_idx < self.graph.stations.len() {
                            let s = self.graph.stations[station_idx];
                            self.citizens[cid].fx = s.face_x;
                            self.citizens[cid].fz = s.face_z;
                            self.citizens[cid].h = s.wait_h;
                        }
                        self.citizens[cid].standing_still = true;
                        self.citizens[cid].vx = 0.0;
                        self.citizens[cid].vz = 0.0;
                        self.citizens[cid].state = CitizenState::WaitingForTrain {
                            station_idx,
                            wait_ms: 0,
                        };
                    }
                }
                CitizenState::WaitingForTrain { station_idx, wait_ms } => {
                    self.citizens[cid].standing_still = true;
                    if station_idx < self.graph.stations.len() {
                        let s = self.graph.stations[station_idx];
                        let (center_s, _, is_stopped) = eval_station_to_station_schedule(
                            sim_time, s.phase_s, s.start_s, s.end_s, s.speed, s.accel, s.dwell_s,
                        );
                        let door_open = eval_train_door_open(
                            sim_time, s.phase_s, s.start_s, s.end_s, s.speed, s.accel, s.dwell_s,
                        );
                        let target_s = if s.is_end_b { s.end_s } else { s.start_s };
                        // Board ONLY once the train has stopped AND its bi-parting sliding doors have slid open!
                        if is_stopped && door_open >= 0.72 && (center_s - target_s).abs() < 1.0 {
                            if let Some(dest_station) = s.partner_idx {
                                self.citizens[cid].state = CitizenState::BoardingTrain {
                                    station_idx,
                                    dest_station,
                                    timer_ms: 0,
                                };
                                self.citizens[cid].standing_still = false;
                                continue;
                            }
                        }
                        if wait_ms > 90_000 {
                            // Safety fallback if somehow unmatched
                            let p = self.nearest_poi_to(s.wait_x, s.wait_z).unwrap_or(0);
                            pending_dispatches.push((cid, p));
                        } else {
                            self.citizens[cid].state = CitizenState::WaitingForTrain {
                                station_idx,
                                wait_ms: wait_ms + dt_ms,
                            };
                        }
                    }
                }
                CitizenState::BoardingTrain { station_idx, dest_station, timer_ms } => {
                    let next_t = timer_ms + dt_ms;
                    if station_idx < self.graph.stations.len() {
                        let s = self.graph.stations[station_idx];
                        let u = ((next_t as f64) / 800.0).clamp(0.0, 1.0);
                        self.citizens[cid].x = s.wait_x * (1.0 - u) + s.door_x * u;
                        self.citizens[cid].z = s.wait_z * (1.0 - u) + s.door_z * u;
                        self.citizens[cid].h = s.wait_h;
                        self.citizens[cid].fx = s.face_x;
                        self.citizens[cid].fz = s.face_z;
                    }
                    if next_t >= 800 {
                        self.citizens[cid].state = CitizenState::RidingTrain { dest_station };
                    } else {
                        self.citizens[cid].state = CitizenState::BoardingTrain {
                            station_idx,
                            dest_station,
                            timer_ms: next_t,
                        };
                    }
                }
                CitizenState::RidingTrain { dest_station } => {
                    if dest_station < self.graph.stations.len() {
                        let ds = self.graph.stations[dest_station];
                        let (center_s, _, is_stopped) = eval_station_to_station_schedule(
                            sim_time, ds.phase_s, ds.start_s, ds.end_s, ds.speed, ds.accel, ds.dwell_s,
                        );
                        let door_open = eval_train_door_open(
                            sim_time, ds.phase_s, ds.start_s, ds.end_s, ds.speed, ds.accel, ds.dwell_s,
                        );
                        let target_s = if ds.is_end_b { ds.end_s } else { ds.start_s };
                        if is_stopped && door_open >= 0.72 && (center_s - target_s).abs() < 1.0 {
                            self.citizens[cid].x = ds.door_x;
                            self.citizens[cid].z = ds.door_z;
                            self.citizens[cid].h = ds.door_h;
                            self.citizens[cid].state = CitizenState::AlightingTrain {
                                station_idx: dest_station,
                                timer_ms: 0,
                            };
                        }
                    }
                }
                CitizenState::AlightingTrain { station_idx, timer_ms } => {
                    let next_t = timer_ms + dt_ms;
                    if station_idx < self.graph.stations.len() {
                        let s = self.graph.stations[station_idx];
                        let u = ((next_t as f64) / 800.0).clamp(0.0, 1.0);
                        self.citizens[cid].x = s.door_x * (1.0 - u) + s.wait_x * u;
                        self.citizens[cid].z = s.door_z * (1.0 - u) + s.wait_z * u;
                        self.citizens[cid].h = s.wait_h;
                        self.citizens[cid].fx = -s.face_x;
                        self.citizens[cid].fz = -s.face_z;
                        self.citizens[cid].standing_still = false;
                    }
                    if next_t >= 800 {
                        let cur_p = if station_idx < self.graph.stations.len() {
                            let s = self.graph.stations[station_idx];
                            self.nearest_poi_to(s.wait_x, s.wait_z).unwrap_or(0)
                        } else {
                            0
                        };
                        pending_dispatches.push((cid, cur_p));
                    } else {
                        self.citizens[cid].state = CitizenState::AlightingTrain {
                            station_idx,
                            timer_ms: next_t,
                        };
                    }
                }
            }
        }
        for (cid, poi) in pending_dispatches {
            self.dispatch_next_trip(cid, poi, false);
        }

        // ---------------------------------------------------------------------
        // 2. STEP GOAL-DRIVEN VEHICLES (ONLY move when a driver is seated inside!)
        // ---------------------------------------------------------------------
        for car_i in 0..self.cars.len() {
            let (dest_bay, wp_idx) = match self.cars[car_i].state {
                CarState::Driving { dest_bay, wp_idx } if self.cars[car_i].driver_id.is_some() => {
                    (dest_bay, wp_idx)
                }
                _ => {
                    self.cars[car_i].speed = 0.0;
                    continue;
                }
            };
            if wp_idx >= self.cars[car_i].waypoints.len() {
                // Arrived cleanly inside destination parking bay!
                if dest_bay < self.graph.bays.len() {
                    let db = self.graph.bays[dest_bay];
                    self.cars[car_i].x = db.x;
                    self.cars[car_i].z = db.z;
                    self.cars[car_i].h = db.h;
                    self.cars[car_i].fx = db.fx;
                    self.cars[car_i].fz = db.fz;
                }
                self.cars[car_i].speed = 0.0;
                self.cars[car_i].braking = true;
                self.cars[car_i].state = CarState::AlightingWait { bay_idx: dest_bay };
                continue;
            }

            let target = self.cars[car_i].waypoints[wp_idx];
            let dx = target[0] - self.cars[car_i].x;
            let dz = target[1] - self.cars[car_i].z;
            let dist = dx.hypot(dz);
            let is_final = wp_idx + 1 >= self.cars[car_i].waypoints.len();

            if dist < if is_final { 0.85 } else { 2.4 } {
                let next_wp = wp_idx + 1;
                if next_wp >= self.cars[car_i].waypoints.len() {
                    if dest_bay < self.graph.bays.len() {
                        let db = self.graph.bays[dest_bay];
                        self.cars[car_i].x = db.x;
                        self.cars[car_i].z = db.z;
                        self.cars[car_i].h = db.h;
                        self.cars[car_i].fx = db.fx;
                        self.cars[car_i].fz = db.fz;
                    }
                    self.cars[car_i].speed = 0.0;
                    self.cars[car_i].braking = true;
                    self.cars[car_i].state = CarState::AlightingWait { bay_idx: dest_bay };
                } else {
                    self.cars[car_i].state = CarState::Driving {
                        dest_bay,
                        wp_idx: next_wp,
                    };
                }
                continue;
            }

            let des_fx = dx / dist;
            let des_fz = dz / dist;
            // Smooth steering yaw rate (never snaps instantaneously!)
            let turn_k = (dt * 6.5).min(1.0);
            let nfx = self.cars[car_i].fx + (des_fx - self.cars[car_i].fx) * turn_k;
            let nfz = self.cars[car_i].fz + (des_fz - self.cars[car_i].fz) * turn_k;
            let nfl = nfx.hypot(nfz).max(1e-4);
            let fx = nfx / nfl;
            let fz = nfz / nfl;
            self.cars[car_i].fx = fx;
            self.cars[car_i].fz = fz;

            // Desired speed: slow down cleanly for sharp corners, parking maneuvers, cars ahead & pedestrians!
            let align = (fx * des_fx + fz * des_fz).clamp(0.0, 1.0);
            let mut target_spd = self.cars[car_i].max_speed * (0.35 + 0.65 * align * align);
            if wp_idx <= 1 || wp_idx + 2 >= self.cars[car_i].waypoints.len() {
                target_spd = target_spd.min(4.8); // slow & careful inside parking lots & driveways!
            }
            if is_final {
                target_spd = target_spd.min((dist * 1.4).max(1.2));
            }

            // Car-following headway check against other SimCars & Player Buggy!
            let cx = self.cars[car_i].x;
            let cz = self.cars[car_i].z;
            for (oj, &(ox, oz, ofx, ofz, ospd)) in car_snap.iter().enumerate() {
                if oj == car_i {
                    continue;
                }
                let rx = ox - cx;
                let rz = oz - cz;
                let along = rx * fx + rz * fz;
                let side = (rx * fz - rz * fx).abs();
                let same_dir = fx * ofx + fz * ofz > 0.25;
                if along > 0.5 && along < 14.0 && side < 2.3 && (same_dir || ospd < 0.5) {
                    if along < 6.8 {
                        target_spd = 0.0;
                    } else {
                        let frac = ((along - 6.8) / 7.2).clamp(0.0, 1.0);
                        target_spd = target_spd.min(ospd + frac * 6.0);
                    }
                }
            }
            // Yield for Player Buggy directly ahead!
            let b_rx = craft_x - cx;
            let b_rz = craft_z - cz;
            let b_along = b_rx * fx + b_rz * fz;
            let b_side = (b_rx * fz - b_rz * fx).abs();
            if b_along > 0.5 && b_along < 12.0 && b_side < 2.6 {
                target_spd = target_spd.min((b_along - 6.0).max(0.0) * 1.2);
            }
            // Yield for crossing pedestrians directly in front of the bumper!
            for &(px, pz, _, _, walking) in &ped_snap {
                if !walking {
                    continue;
                }
                let prx = px - cx;
                let prz = pz - cz;
                let palong = prx * fx + prz * fz;
                let pside = (prx * fz - prz * fx).abs();
                if palong > 0.5 && palong < 7.5 && pside < 1.65 {
                    target_spd = 0.0;
                    break;
                }
            }

            let cur_spd = self.cars[car_i].speed;
            if target_spd < cur_spd - 0.6 {
                self.cars[car_i].speed = (cur_spd - 6.8 * dt).max(target_spd);
                self.cars[car_i].braking = true;
            } else {
                self.cars[car_i].speed = (cur_spd + 3.4 * dt).min(target_spd);
                self.cars[car_i].braking = target_spd < 0.3;
            }

            let step_d = (self.cars[car_i].speed * dt).min(dist);
            self.cars[car_i].x += fx * step_d;
            self.cars[car_i].z += fz * step_d;
            let h_blend = (step_d / dist.max(0.1)).clamp(0.0, 1.0);
            let raw_h = self.cars[car_i].h * (1.0 - h_blend) + target[2] * h_blend;
            let on_bridge = target[3] > 0.5;
            if on_bridge {
                self.cars[car_i].h = raw_h;
            } else {
                let gh = self.graph.sample_ground_h(self.cars[car_i].x, self.cars[car_i].z);
                self.cars[car_i].h = raw_h.clamp(gh + 0.05, gh + 0.45);
            }
        }
    }

    /// Move a walking citizen toward `waypoints[wp_idx]` with smooth **social-force pedestrian
    /// collision avoidance** (sidestepping other people & cars so ZERO clipping/ghosting!).
    /// Returns `Some(next_wp_idx)` while still en route, or `None` upon reaching the final destination.
    #[allow(clippy::too_many_arguments)]
    fn step_walking_citizen(
        &mut self,
        cid: usize,
        wp_idx: usize,
        dt: f64,
        ped_snap: &[(f64, f64, f64, f64, bool)],
        car_snap: &[(f64, f64, f64, f64, f64)],
        craft_x: f64,
        craft_z: f64,
    ) -> Option<usize> {
        let n_wps = self.citizens[cid].waypoints.len();
        if wp_idx >= n_wps {
            return None;
        }
        let target = self.citizens[cid].waypoints[wp_idx];
        let x = self.citizens[cid].x;
        let z = self.citizens[cid].z;
        let dx = target[0] - x;
        let dz = target[1] - z;
        let dist = dx.hypot(dz);

        if dist < 0.85 {
            if wp_idx + 1 >= n_wps {
                return None;
            }
            return Some(wp_idx + 1);
        }

        let walk_spd = self.citizens[cid].walk_speed;
        let goal_x = dx / dist;
        let goal_z = dz / dist;
        let mut des_vx = goal_x * walk_spd;
        let mut des_vz = goal_z * walk_spd;

        // 1. Pedestrian-vs-Pedestrian Social Force & Smooth Right-Shoulder Sidestepping!
        let mut push_x = 0.0f64;
        let mut push_z = 0.0f64;
        for (oi, &(ox, oz, ovx, ovz, owalk)) in ped_snap.iter().enumerate() {
            if oi == cid || !owalk {
                continue;
            }
            let rx = x - ox;
            let rz = z - oz;
            let d = rx.hypot(rz);
            if d > 2.4 {
                continue;
            }
            let (nx, nz) = if d > 1e-4 {
                (rx / d, rz / d)
            } else {
                // Deterministic tie-breaker if exactly coincident
                let ang = (cid as f64) * 2.399;
                (ang.cos(), ang.sin())
            };
            // Predictive sidestep if approaching someone ahead in our path!
            let ahead = -rx * goal_x - rz * goal_z;
            if ahead > -0.15 && d < 2.3 {
                // Consistent pass-to-the-right tangent `(goal_z, -goal_x)` avoids symmetrical deadlocks!
                let right_x = goal_z;
                let right_z = -goal_x;
                let closing = ((des_vx - ovx) * (-nx) + (des_vz - ovz) * (-nz)).max(0.25);
                let sidestep = (1.0 - d / 2.3) * closing * 1.45;
                des_vx += right_x * sidestep;
                des_vz += right_z * sidestep;
            }
            // Soft personal-space repulsion (`d < 1.25m`)
            if d < 1.25 {
                let rep = (1.25 - d) * 3.4;
                des_vx += nx * rep;
                des_vz += nz * rep;
            }
            // Hard anti-overlap floor (`d < 0.70m`) -> guarantees ZERO passing-through!
            if d < 0.70 {
                let pen = (0.70 - d) * 0.55;
                push_x += nx * pen;
                push_z += nz * pen;
            }
        }

        // 2. Pedestrian-vs-Vehicle & Player Buggy Avoidance (sidestep & yield to moving cars!)
        let mut yield_stop = false;
        for &(cx, cz, cfx, cfz, cspd) in car_snap {
            let rx = x - cx;
            let rz = z - cz;
            let d = rx.hypot(rz);
            if d > 4.6 {
                continue;
            }
            if d < 2.2 && d > 1e-4 {
                let rep = (2.2 - d) * 3.8;
                des_vx += (rx / d) * rep;
                des_vz += (rz / d) * rep;
            }
            // If a moving car is heading straight toward us within 4.4m, step aside & pause!
            if cspd > 1.2 {
                let ahead_of_car = rx * cfx + rz * cfz;
                let side_of_car = rx * cfz - rz * cfx;
                if ahead_of_car > 0.5 && ahead_of_car < 4.4 && side_of_car.abs() < 1.9 {
                    let sgn = if side_of_car >= 0.0 { 1.0 } else { -1.0 };
                    des_vx = cfz * sgn * 1.4;
                    des_vz = -cfx * sgn * 1.4;
                    if side_of_car.abs() > 1.35 {
                        yield_stop = true;
                    }
                }
            }
        }
        // Also avoid Player Buggy!
        let brx = x - craft_x;
        let brz = z - craft_z;
        let bd = brx.hypot(brz);
        if bd < 3.6 && bd > 1e-4 {
            let rep = (3.6 - bd) * 3.2;
            des_vx += (brx / bd) * rep;
            des_vz += (brz / bd) * rep;
        }

        if yield_stop {
            self.citizens[cid].vx = 0.0;
            self.citizens[cid].vz = 0.0;
            self.citizens[cid].standing_still = true;
            return Some(wp_idx);
        }

        // Clamp total velocity to brisk natural walking speed
        let vlen = des_vx.hypot(des_vz);
        let max_v = walk_spd * 1.38;
        if vlen > max_v {
            des_vx *= max_v / vlen;
            des_vz *= max_v / vlen;
        }

        let smooth_k = (dt * 8.0).min(1.0);
        self.citizens[cid].vx += (des_vx - self.citizens[cid].vx) * smooth_k;
        self.citizens[cid].vz += (des_vz - self.citizens[cid].vz) * smooth_k;

        self.citizens[cid].x += self.citizens[cid].vx * dt + push_x;
        self.citizens[cid].z += self.citizens[cid].vz * dt + push_z;
        let h_blend = ((walk_spd * dt) / dist.max(0.25)).clamp(0.0, 1.0);
        let raw_h = self.citizens[cid].h * (1.0 - h_blend) + target[2] * h_blend;
        let on_bridge = target[3] > 0.5;
        if on_bridge {
            self.citizens[cid].h = raw_h;
        } else {
            // Strictly glue walking citizen's feet to real L16 terrain / sidewalk elevation (ZERO sky-walking!)
            let gh = self.graph.sample_ground_h(self.citizens[cid].x, self.citizens[cid].z);
            let on_last_leg_to_poi = wp_idx + 1 >= n_wps;
            let max_lift = if on_last_leg_to_poi { 0.20 } else { 0.38 };
            self.citizens[cid].h = raw_h.clamp(gh + 0.04, gh + max_lift);
        }

        let cur_spd = self.citizens[cid].vx.hypot(self.citizens[cid].vz);
        self.citizens[cid].standing_still = cur_spd < 0.18;
        if cur_spd > 0.18 {
            let tx = self.citizens[cid].vx / cur_spd;
            let tz = self.citizens[cid].vz / cur_spd;
            let fk = (dt * 7.5).min(1.0);
            let nfx = self.citizens[cid].fx + (tx - self.citizens[cid].fx) * fk;
            let nfz = self.citizens[cid].fz + (tz - self.citizens[cid].fz) * fk;
            let nfl = nfx.hypot(nfz).max(1e-4);
            self.citizens[cid].fx = nfx / nfl;
            self.citizens[cid].fz = nfz / nfl;
        }
        Some(wp_idx)
    }

    /// Emit ONLY the nearby visible cars & citizens into GPU instance buckets (camera-proximity filtered!).
    pub fn emit_visible_actors(
        &self,
        cam_abs: DVec3,
        origin: DVec3,
        mobile: bool,
        out_buckets: &mut [Vec<f32>; NUM_ACTOR_KINDS],
    ) {
        if self.graph.nodes.is_empty() {
            return;
        }
        let car_max_d = if mobile { 290.0 } else { 540.0 };
        let ped_max_d = if mobile { 145.0 } else { 250.0 };

        // 1. Render persistent Cars with live animated hinged/sliding doors (`car.door_open`)!
        for car in &self.cars {
            let (pos_abs, up) = self.graph.to_abs(car.x, car.z, car.h);
            if pos_abs.dist(cam_abs) > car_max_d {
                continue;
            }
            let fwd_raw = self.graph.east.scale(car.fx).add(self.graph.north.scale(car.fz));
            let fwd = fwd_raw.sub(up.scale(fwd_raw.dot(up))).normalize();
            let brake_glow = if car.braking { 1.0 } else { 0.0 };
            push_actor_instance_full(
                &mut out_buckets[car.kind as usize],
                pos_abs.sub(origin),
                1.0,
                fwd,
                brake_glow,
                up,
                0.0,
                car.tint,
                car.door_open,
            );
        }

        // 2. Render visible Citizens (walking, boarding/alighting cars, visibly SEATED inside driving cars,
        //    waiting calmly on platforms, and boarding/alighting through open sliding train doors!)
        for cit in &self.citizens {
            let scale = match cit.state {
                CitizenState::AtDestination { .. } | CitizenState::RidingTrain { .. } => continue,
                CitizenState::DrivingCar { .. } => 0.86, // visibly seated inside the hollow car cabin!
                CitizenState::BoardingCar { .. } | CitizenState::AlightingCar { .. } => {
                    1.0 - 0.14 * cit.sit_pose
                }
                CitizenState::BoardingTrain { timer_ms, .. } => {
                    let u = ((timer_ms as f32) / 800.0).clamp(0.0, 1.0);
                    1.0 - (u * 0.25)
                }
                CitizenState::AlightingTrain { timer_ms, .. } => {
                    let u = ((timer_ms as f32) / 800.0).clamp(0.0, 1.0);
                    0.75 + (u * 0.25)
                }
                _ => 1.0,
            };

            let (pos_abs, up) = self.graph.to_abs(cit.x, cit.z, cit.h);
            if pos_abs.dist(cam_abs) > ped_max_d {
                continue;
            }
            let fwd_raw = self.graph.east.scale(cit.fx).add(self.graph.north.scale(cit.fz));
            let fwd = if fwd_raw.len_sq() > 1e-6 {
                fwd_raw.sub(up.scale(fwd_raw.dot(up))).normalize()
            } else {
                self.graph.east
            };
            // Pack pose in `iTintPad.w`: `> 0.0` = seated/boarding crouch, `-1.0` = calm idle stand, `0.0` = walking!
            let pose_pack = if cit.sit_pose > 0.02 {
                cit.sit_pose
            } else if cit.standing_still {
                -1.0
            } else {
                0.0
            };
            push_actor_instance_full(
                &mut out_buckets[ActorKind::Pedestrian as usize],
                pos_abs.sub(origin),
                scale,
                fwd,
                cit.phase,
                up,
                0.0,
                cit.tint,
                pose_pack,
            );
        }
    }

    /// Diagnostic summary counts `(total_pois, mall_pois, total_bays, station_pois, total_cars, total_citizens)`.
    pub fn stats(&self) -> (usize, usize, usize, usize, usize, usize) {
        let malls = self.graph.pois.iter().filter(|p| p.kind == PoiKind::ShoppingMall).count();
        (
            self.graph.pois.len(),
            malls,
            self.graph.bays.len(),
            self.graph.stations.len(),
            self.cars.len(),
            self.citizens.len(),
        )
    }

    #[allow(dead_code)]
    fn _ensure_terrain_import() {
        let _ = terrain_height;
        let _ = ACTOR_INSTANCE_STRIDE;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scatter::{build_tile_scatter, SCATTER_LEVEL};
    use crate::tiles::sphere_dir_to_tile_key;

    #[test]
    fn test_pedestrians_sidestep_and_never_pass_through_each_other() {
        // Two pedestrians walking strictly head-on toward each other along X = -10..+10 at Z = 0!
        let mut sim = CitizenWorldSim::new();
        let up = DVec3::Y;
        sim.graph = CityGraph {
            anchor_center: up.scale(R_EARTH),
            anchor_dir: up,
            east: DVec3::X,
            north: DVec3::Z,
            nodes: vec![
                GraphNode { x: -12.0, z: 0.0, h: 100.0, edges: Vec::new() },
                GraphNode { x: 12.0, z: 0.0, h: 100.0, edges: Vec::new() },
            ],
            pois: vec![
                SimPoi { x: -12.0, z: 0.0, h: 100.0, kind: PoiKind::Home, walk_node: 0 },
                SimPoi { x: 12.0, z: 0.0, h: 100.0, kind: PoiKind::ShoppingMall, walk_node: 1 },
            ],
            ..Default::default()
        };
        sim.citizens.push(Citizen {
            x: -8.0,
            z: 0.0,
            h: 100.0,
            fx: 1.0,
            fz: 0.0,
            vx: 1.4,
            vz: 0.0,
            walk_speed: 1.4,
            side_pref: 1.0,
            phase: 0.0,
            tint: [1.0, 0.2, 0.2],
            state: CitizenState::WalkingToPoi { dest_poi: 1, wp_idx: 0 },
            waypoints: vec![[10.0, 0.0, 100.0, 0.0]],
            standing_still: false,
            sit_pose: 0.0,
        });
        sim.citizens.push(Citizen {
            x: 8.0,
            z: 0.0,
            h: 100.0,
            fx: -1.0,
            fz: 0.0,
            vx: -1.4,
            vz: 0.0,
            walk_speed: 1.4,
            side_pref: 1.0,
            phase: 1.0,
            tint: [0.2, 0.4, 1.0],
            state: CitizenState::WalkingToPoi { dest_poi: 0, wp_idx: 0 },
            waypoints: vec![[-10.0, 0.0, 100.0, 0.0]],
            standing_still: false,
            sit_pose: 0.0,
        });

        let far_craft = up.scale(R_EARTH + 100.0).add(DVec3::Z.scale(500.0));
        let mut min_dist = f64::INFINITY;
        let mut max_lat_offset = 0.0f64;
        for step in 0..720 {
            let t = (step as f64) * (1.0 / 60.0);
            sim.step(t, far_craft);
            let a = &sim.citizens[0];
            let b = &sim.citizens[1];
            let d = (a.x - b.x).hypot(a.z - b.z);
            min_dist = min_dist.min(d);
            max_lat_offset = max_lat_offset.max(a.z.abs()).max(b.z.abs());
        }
        assert!(
            min_dist >= 0.55,
            "pedestrians passed through each other! min_dist={min_dist:.3}m"
        );
        assert!(
            max_lat_offset >= 0.30,
            "pedestrians failed to sidestep laterally! max_lat={max_lat_offset:.3}m"
        );
        assert!(
            sim.citizens[0].x > 5.0 && sim.citizens[1].x < -5.0,
            "pedestrians deadlocked instead of passing cleanly! x0={:.2} x1={:.2}",
            sim.citizens[0].x, sim.citizens[1].x
        );
    }

    #[test]
    fn test_parked_car_waits_for_driver_boarding_drives_to_mall_parks_and_driver_alights() {
        // Synthetic House parking bay -> Road -> Shopping Mall parking bay!
        let mut sim = CitizenWorldSim::new();
        let up = DVec3::Y;
        let g = CityGraph {
            anchor_center: up.scale(R_EARTH),
            anchor_dir: up,
            east: DVec3::X,
            north: DVec3::Z,
            nodes: vec![
                GraphNode {
                    x: 0.0, z: 0.0, h: 100.0,
                    edges: vec![GraphEdge { to: 1, len: 60.0, half_w: 7.4, kind: RoadKind::Arterial, drivable: true, walkable: true, is_bridge: false }],
                },
                GraphNode {
                    x: 60.0, z: 0.0, h: 100.0,
                    edges: vec![GraphEdge { to: 0, len: 60.0, half_w: 7.4, kind: RoadKind::Arterial, drivable: true, walkable: true, is_bridge: false }],
                },
            ],
            pois: vec![
                SimPoi { x: 0.0, z: -14.0, h: 100.0, kind: PoiKind::Home, walk_node: 0 },
                SimPoi { x: 60.0, z: -18.0, h: 100.0, kind: PoiKind::ShoppingMall, walk_node: 1 },
            ],
            bays: vec![
                SimBay {
                    x: 0.0, z: -10.0, h: 100.0, fx: 0.0, fz: 1.0,
                    entry_x: 0.0, entry_z: -5.0, walk_x: 0.0, walk_z: -14.0,
                    kind: PoiKind::Home, road_node: 0, walk_node: 0,
                    occupant_car: Some(0), reserved_by_car: None,
                },
                SimBay {
                    x: 60.0, z: -10.0, h: 100.0, fx: 0.0, fz: 1.0,
                    entry_x: 60.0, entry_z: -5.0, walk_x: 60.0, walk_z: -18.0,
                    kind: PoiKind::ShoppingMall, road_node: 1, walk_node: 1,
                    occupant_car: None, reserved_by_car: Some(0),
                },
            ],
            drivable_nodes: vec![0, 1],
            walkable_nodes: vec![0, 1],
            ..Default::default()
        };
        let path = g.find_path(0, 1, true).expect("road path must exist");
        let car_wps = g.build_car_waypoints(&path, 0, 1);
        sim.graph = g;
        sim.cars.push(SimCar {
            x: 0.0, z: -10.0, h: 100.0, fx: 0.0, fz: 1.0,
            speed: 0.0, max_speed: 12.0, braking: false, door_open: 0.0,
            kind: ActorKind::Sedan, tint: [0.9, 0.2, 0.2],
            state: CarState::Parked { bay_idx: 0 },
            driver_id: Some(0),
            waypoints: car_wps,
        });
        sim.citizens.push(Citizen {
            x: 0.0, z: -15.0, h: 100.0, fx: 0.0, fz: 1.0,
            vx: 0.0, vz: 0.0, walk_speed: 1.5, side_pref: 1.0, phase: 0.0,
            tint: [0.2, 0.5, 0.9],
            state: CitizenState::WalkingToCar { car_idx: 0, dest_bay: 1, dest_poi: 1, wp_idx: 0 },
            waypoints: vec![[1.25, -10.0, 100.0, 0.0]],
            standing_still: false,
            sit_pose: 0.0,
        });

        let far_craft = up.scale(R_EARTH + 100.0).add(DVec3::Z.scale(500.0));
        let mut saw_door_open = false;
        let mut saw_boarding = false;
        let mut saw_driving = false;
        let mut saw_alighting = false;
        let mut reached_mall = false;
        let mut car_moved_before_seated = false;

        for step in 0..2200 {
            let t = (step as f64) * (1.0 / 60.0);
            sim.step(t, far_craft);
            if sim.cars[0].door_open > 0.85 {
                saw_door_open = true;
            }
            match sim.citizens[0].state {
                CitizenState::WalkingToCar { .. } | CitizenState::BoardingCar { .. } => {
                    if matches!(sim.citizens[0].state, CitizenState::BoardingCar { .. }) {
                        saw_boarding = true;
                    }
                    if sim.cars[0].speed > 0.01 {
                        car_moved_before_seated = true;
                    }
                }
                CitizenState::DrivingCar { .. } => {
                    assert!(sim.cars[0].door_open < 0.01, "door must be closed before driving!");
                    saw_driving = true;
                }
                CitizenState::AlightingCar { .. } => saw_alighting = true,
                CitizenState::WalkingToPoi { dest_poi: 1, .. }
                | CitizenState::AtDestination { poi_idx: 1, .. } if saw_alighting => {
                    reached_mall = true;
                    break;
                }
                _ => {}
            }
        }
        assert!(!car_moved_before_seated, "car MUST NOT move before driver finishes boarding!");
        assert!(saw_door_open, "car door must swing wide open during boarding/alighting!");
        assert!(saw_boarding, "driver must visibly board the parked car");
        assert!(saw_driving, "car must drive along road once driver is seated and door closed");
        assert!(saw_alighting, "driver must visibly alight once car parks at Shopping Mall");
        assert!(reached_mall, "driver must walk from Mall parking bay into Shopping Mall");
        assert!(
            matches!(sim.cars[0].state, CarState::Parked { bay_idx: 1 }),
            "car must finish cleanly Parked in Mall bay 1!"
        );
    }

    /// Cells arrive from the workers one at a time; the streets must end up as busy as if all came at once.
    #[test]
    fn late_cells_join_the_city() {
        for (lat, lon) in [(44.365, -120.595), (30.0434, -107.00781)] {
            let mid = crate::road_net::city_cell_near(lat, lon);
            let mut cells = Vec::new();
            for (dx, dy) in [(0i32, 0i32), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)] {
                let k = TileKey { ix: (mid.ix as i32 + dx) as u32, iy: (mid.iy as i32 + dy) as u32, ..mid };
                let (c, sc) = build_tile_scatter(k, false);
                cells.push((k, c, sc));
            }
            let refs: Vec<SimCellRef> = cells
                .iter()
                .map(|(k, c, sc)| SimCellRef { key: *k, center: *c, collider: &sc.collider, rail_tracks: &sc.rail_tracks })
                .collect();
            let cam = cells[0].1.normalize().scale(R_EARTH + 200.0);
            let (mut whole, mut late) = (CitizenWorldSim::new(), CitizenWorldSim::new());
            whole.sync_cells(&refs, cam, false);
            for i in 0..200 {
                late.sync_cells(&refs[..(1 + i / 12).min(9)], cam, false);
            }
            let near = |s: &CitizenWorldSim| {
                (
                    s.cars.iter().filter(|c| c.x.hypot(c.z) < 400.0).count(),
                    s.citizens.iter().filter(|c| c.x.hypot(c.z) < 250.0).count(),
                )
            };
            println!("CITY_LIFE ({lat}, {lon}) whole={:?} near={:?} late={:?}", whole.stats(), near(&whole), late.stats());
            let streets = |s: &CitizenWorldSim| (s.graph.pois.len(), s.graph.bays.len(), s.cars.len(), s.citizens.len());
            assert_eq!(streets(&whole), streets(&late));
            // Hovering high above the same spot must not reshuffle anybody
            let at = |s: &CitizenWorldSim| s.cars.iter().map(|c| (c.x, c.z)).collect::<Vec<_>>();
            let before = at(&whole);
            whole.sync_cells(&refs, cam.normalize().scale(R_EARTH + 1500.0), false);
            assert_eq!(before, at(&whole));
        }
    }

    #[test]
    fn test_real_city_generates_shopping_malls_parking_lots_and_train_commuters() {
        let lat0 = 44.365f64.to_radians();
        let lon0 = (-120.595f64).to_radians();
        let d0 = DVec3::new(lat0.cos() * lon0.cos(), lat0.sin(), lat0.cos() * lon0.sin()).normalize();
        let ck0 = sphere_dir_to_tile_key(d0, SCATTER_LEVEL);

        let mut built = Vec::new();
        for dy in -1i32..=1 {
            for dx in -1i32..=1 {
                let ck = TileKey {
                    face: ck0.face,
                    level: SCATTER_LEVEL,
                    ix: (ck0.ix as i32 + dx) as u32,
                    iy: (ck0.iy as i32 + dy) as u32,
                };
                let (center, sc) = build_tile_scatter(ck, false);
                built.push((ck, center, sc));
            }
        }

        let refs: Vec<SimCellRef<'_>> = built
            .iter()
            .map(|(k, c, sc)| SimCellRef {
                key: *k,
                center: *c,
                collider: &sc.collider,
                rail_tracks: &sc.rail_tracks,
            })
            .collect();
        let cam_abs = built[4].1.normalize().scale(R_EARTH + 320.0);

        let mut sim = CitizenWorldSim::new();
        sim.sync_cells(&refs, cam_abs, false);
        let (pois, malls, bays, stations, cars, cits) = sim.stats();
        println!(
            "CITIZEN_WORLD_STATS pois={pois} malls={malls} parking_bays={bays} rail_stations={stations} cars={cars} citizens={cits}"
        );
        assert!(malls >= 1, "expected >= 1 Shopping Mall in 3x3 city patch, got {malls}");
        assert!(bays >= 24, "expected >= 24 striped parking bays across malls/houses/offices, got {bays}");
        assert!(cars >= 10, "expected persistent owned cars in parking bays, got {cars}");
        assert!(cits >= 20, "expected autonomous goal-driven citizens, got {cits}");

        // Step 10 seconds -> verify zero NaN/Inf positions AND ZERO floating sky-walking citizens on sloped terrain!
        for step in 0..600 {
            sim.step((step as f64) * (1.0 / 60.0), cam_abs);
        }
        assert!(sim.cars.iter().all(|c| c.x.is_finite() && c.z.is_finite() && c.h.is_finite()));
        assert!(sim.citizens.iter().all(|c| c.x.is_finite() && c.z.is_finite() && c.h.is_finite()));
        for cit in &sim.citizens {
            if matches!(
                cit.state,
                CitizenState::WalkingToPoi { .. } | CitizenState::WalkingToCar { .. }
            ) {
                let gh = sim.graph.sample_ground_h(cit.x, cit.z);
                let clearance = cit.h - gh;
                assert!(
                    clearance >= -0.10 && clearance <= 0.50,
                    "floating/sunk walking citizen detected! clearance={clearance:.2}m (h={:.2}, gh={:.2})",
                    cit.h, gh
                );
            }
        }
    }

    #[test]
    fn test_train_commuter_waits_boards_when_train_stops_rides_and_alights_at_destination() {
        let mut sim = CitizenWorldSim::new();
        let up = DVec3::Y;
        sim.graph = CityGraph {
            anchor_center: up.scale(R_EARTH),
            anchor_dir: up,
            east: DVec3::X,
            north: DVec3::Z,
            nodes: vec![
                GraphNode { x: 0.0, z: 0.0, h: 100.0, edges: Vec::new() },
                GraphNode { x: 200.0, z: 0.0, h: 100.0, edges: Vec::new() },
            ],
            pois: vec![
                SimPoi { x: 0.0, z: 12.0, h: 100.0, kind: PoiKind::Home, walk_node: 0 },
                SimPoi { x: 200.0, z: 12.0, h: 100.0, kind: PoiKind::ShoppingMall, walk_node: 1 },
            ],
            stations: vec![
                SimRailStation {
                    route_id: 777, is_end_b: false,
                    wait_x: 0.0, wait_z: 4.0, wait_h: 101.0,
                    door_x: 0.0, door_z: 1.8, door_h: 101.0,
                    face_x: 0.0, face_z: -1.0, walk_node: 0, partner_idx: Some(1),
                    start_s: 20.0, end_s: 220.0, speed: 22.0, accel: 1.65, dwell_s: 5.5, phase_s: 0.0,
                },
                SimRailStation {
                    route_id: 777, is_end_b: true,
                    wait_x: 200.0, wait_z: 4.0, wait_h: 101.0,
                    door_x: 200.0, door_z: 1.8, door_h: 101.0,
                    face_x: 0.0, face_z: -1.0, walk_node: 1, partner_idx: Some(0),
                    start_s: 20.0, end_s: 220.0, speed: 22.0, accel: 1.65, dwell_s: 5.5, phase_s: 0.0,
                },
            ],
            walkable_nodes: vec![0, 1],
            ..Default::default()
        };
        sim.citizens.push(Citizen {
            x: 0.0, z: 4.0, h: 101.0, fx: 0.0, fz: -1.0, vx: 0.0, vz: 0.0,
            walk_speed: 1.4, side_pref: 1.0, phase: 0.0, tint: [0.9, 0.7, 0.2],
            state: CitizenState::WaitingForTrain { station_idx: 0, wait_ms: 0 },
            waypoints: Vec::new(),
            standing_still: true,
            sit_pose: 0.0,
        });

        let far_craft = up.scale(R_EARTH + 100.0).add(DVec3::Z.scale(500.0));
        let mut saw_boarding = false;
        let mut saw_riding = false;
        let mut saw_alighting_b = false;
        for step in 0..2400 {
            let t = 0.2 + (step as f64) * (1.0 / 60.0);
            sim.step(t, far_craft);
            match sim.citizens[0].state {
                CitizenState::BoardingTrain { station_idx: 0, dest_station: 1, .. } => saw_boarding = true,
                CitizenState::RidingTrain { dest_station: 1 } => saw_riding = true,
                CitizenState::AlightingTrain { station_idx: 1, .. } => {
                    saw_alighting_b = true;
                    break;
                }
                _ => {}
            }
        }
        assert!(saw_boarding, "commuter must board train when it stops at Station A");
        assert!(saw_riding, "commuter must ride train between Station A and Station B");
        assert!(saw_alighting_b, "commuter must alight onto Station B platform when train arrives!");
        assert!((sim.citizens[0].x - 200.0).abs() < 2.0, "commuter must arrive at Station B coordinates!");
    }
}
