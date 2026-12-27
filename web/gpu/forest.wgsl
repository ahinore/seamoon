enable atomic_vec2u_min_max;

// Trees and undergrowth near the eye as clouds of splats, for the simulator on WebGPU. Compute shaders put the nearest splat
// into every pixel by an atomic maximum over 64 bits (nearness above, number below), so nothing has to be sorted; what they
// found goes into a few textures, and `splat_light_fs` lights it like everything else in the scene. The idea is mote's
// (github.com/3merillon/mote); the code is our own. Rows count from the bottom, as in all of the renderer's pictures.

struct Frame {
  eye: vec4f,        // place, seconds
  right: vec4f,      // axis, middle of the picture x (with jitter)
  up: vec4f,         // axis, middle y
  ahead: vec4f,      // axis, focal length in pixels
  zenith: vec4f,     // away from the ground, wished size of a splat in pixels
  east: vec4f,       // the axis that trees are turned from, 1 if the frame before can hide something
  wind: vec4f,       // where it blows to, and m/s
  wasEye: vec4f,     // w: number of the frame from 1 on, for the lots that Gaussians draw; 0: plain ellipses
  wasRight: vec4f, wasUp: vec4f, wasAhead: vec4f,
  origin: vec4f,     // added to places, gives those that the wind counts from; places kept for all but undergrowth
  band: vec4f,       // trees leave between x and y, undergrowth between z and w (m)
  leafX: vec4f, leafY: vec4f, leafZ: vec4f, // the map of leaves seen from the sun: 0..1 across it twice, metres towards the sun
  size: vec4u,       // picture width and height, number of plants, of patches of undergrowth behind them
};
// Place and height; cos, sin, seed, width per height; axis it grows along, softness in the wind; then model, code of its
// colours, 1 if it flowers, and the share of its splats that grow
// (for shrubs and things: how far they are drawn, in metres). Things (`splat_things.rs`) have a tint of 15 bits as their code,
// then whether they are closed bodies, and whether their wood stands upright.
struct Plant { at: vec4f, turn: vec4f, grow: vec4f, model: u32, code: u32, bloom: u32, share: f32 };
const LOW = 45u;
const SHRUBS = 49u;
const THINGS = 57u;
struct Model { first: u32, count: u32, grain: f32, reach: f32 };
struct Item { plant: u32, first: u32, count: u32, scale: f32 };
struct Args { x: atomic<u32>, y: u32, z: u32, drawn: atomic<u32> };

const PAGE = 256u;
const LARGE = 200000u;
const LIMIT = 60000u;
// Most pixels of a splat that is drawn by a compute shader
const SPLIT = 400;
const SPLIT_THING = 2600;
const MAP = 1024;

@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var<storage, read> plants: array<Plant>;
@group(0) @binding(2) var<storage, read> models: array<Model>;
@group(0) @binding(3) var<storage, read> splats: array<vec4u>;
@group(0) @binding(4) var<storage, read> sway: array<vec4f>;

struct Splat { p: vec3f, n: vec3f, t: vec3f, long: f32, short: f32, shade: f32, open: f32, kind: u32, phase: f32, give: f32 };

fn unpackSplat(w: vec4u) -> Splat {
  var s: Splat;
  let a = unpack2x16snorm(w.x);
  s.p = vec3f(a, unpack2x16snorm(w.y).x) * 1.6;
  s.long = f32(w.y >> 16u) / 65535.0 * 0.1;
  let o = unpack4x8unorm(w.z);
  let q = o.xy * 2.0 - 1.0;
  var n = vec3f(q, 1.0 - abs(q.x) - abs(q.y));
  if (n.z < 0.0) { n = vec3f((1.0 - abs(q.yx)) * select(vec2f(-1.0), vec2f(1.0), q >= vec2f(0.0)), n.z); }
  s.n = normalize(n);
  let g = select(-1.0, 1.0, s.n.z >= 0.0);
  let c = -1.0 / (g + s.n.z);
  let d = s.n.x * s.n.y * c;
  let turn = o.z * 3.14159265;
  s.t = vec3f(1.0 + g * s.n.x * s.n.x * c, g * d, -g * s.n.x) * cos(turn) + vec3f(d, g + s.n.y * s.n.y * c, -s.n.y) * sin(turn);
  s.short = s.long * o.w;
  let v = unpack4x8unorm(w.w);
  s.shade = v.x;
  s.open = f32((w.w >> 8u) & 63u) / 63.0;
  s.kind = (w.w >> 14u) & 3u;
  s.phase = v.z;
  s.give = v.w * 1.5;
  return s;
}

fn swing(row: u32, at: f32) -> vec4f {
  let x = fract(at) * 1024.0;
  let i = u32(x);
  return mix(sway[row * 1024u + (i & 1023u)], sway[row * 1024u + ((i + 1u) & 1023u)], x - f32(i));
}

// What grows in the sea gives way to the swell, as in `wildMove`
fn flowed(p: Plant, s: Splat) -> vec3f {
  if (p.grow.w <= 0.0 || s.kind == 0u) { return vec3f(0.0); }
  let w = p.grow.w * pow(clamp(s.p.y, 0.0, 1.0), 1.3);
  let t = F.eye.w;
  let a = p.turn.z * 6.0 - s.p.y * 2.2;
  let x = w * (0.16 * sin(t * 0.80 + a) + 0.035 * sin(t * 1.9 + a * 2.3 + s.p.x * 5.0));
  let z = w * (0.11 * sin(t * 0.63 + a * 1.4) + 0.030 * sin(t * 1.6 + a * 2.9 + s.p.z * 5.0));
  return turned(p, vec3f(x, -(x * x + z * z) * 0.5, z)) * p.at.w;
}

// The same springs as `TREE_SWAY_GLSL`
fn swayed(p: Plant, s: Splat, scale: f32) -> vec3f {
  if (p.model >= THINGS) { return flowed(p, s); }
  let u = F.wind.w;
  let force = min(u * u / 64.0, 2.6);
  let high = p.at.w;
  let seed = p.turn.z;
  let h = max(s.p.y, 0.0);
  let up = F.zenith.xyz;
  let across = cross(F.wind.xyz, up);
  let soft = p.grow.w * high * 0.011 * force;
  let at = (F.eye.w - dot(p.at.xyz + F.origin.xyz, F.wind.xyz) / max(u, 3.0)) / 128.0 + seed * 0.011;
  let trunk = swing(0u, at);
  let b = soft * h * h;
  var d = F.wind.xyz * (b * (1.2 + 0.55 * trunk.x)) + across * (b * 0.35 * trunk.z);
  // Far away nobody sees twigs swing
  if (s.give > 0.0 && scale < 3.0) {
    let limb = swing(1u, at + s.phase * 0.37 + seed * 0.61);
    let twig = swing(2u, at + s.phase * 0.71 + s.give * 0.53 + seed * 0.23);
    d += (F.wind.xyz * (0.3 + 0.5 * limb.x) + across * (0.40 * limb.z) + up * (0.45 * limb.y)) * (soft * 0.85 * s.give);
    d += (up * twig.x + across * twig.z) * (f32(s.kind & 1u) * 0.5 * high * 0.0022 * sqrt(force));
  }
  return d - up * (dot(d, d) / (2.0 * max(h * high, 1.0)));
}

// From the axes of the model to those of the world
fn turned(p: Plant, v: vec3f) -> vec3f {
  let u = p.grow.xyz;
  let a = F.east.xyz * p.turn.x + cross(F.east.xyz, F.zenith.xyz) * p.turn.y;
  let x = normalize(a - u * dot(a, u));
  return x * v.x + u * v.y + cross(x, u) * v.z;
}

// ---- choosing what to draw

@group(1) @binding(0) var<storage, read_write> args: Args;
@group(1) @binding(1) var<storage, read_write> itemsOut: array<Item>;

@compute @workgroup_size(64)
fn cull(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= F.size.z + F.size.w) { return; }
  let me = select(id.x - F.size.z + u32(F.origin.w), id.x, id.x < F.size.z);
  let p = plants[me];
  let m = models[p.model];
  let low = p.model >= LOW;
  let wide = m.reach * p.at.w * max(p.turn.w, 1.0);
  let v = p.at.xyz + p.grow.xyz * (select(0.5, 0.05, low && p.model < THINGS) * p.at.w) - F.eye.xyz;
  let z = dot(v, F.ahead.xyz);
  let x = abs(dot(v, F.right.xyz));
  let y = abs(dot(v, F.up.xyz));
  let f = F.ahead.w;
  let half_ = vec2f(F.size.xy) * 0.5 / f;
  if (z < -wide || x > max(z, 0.0) * half_.x + wide * length(vec2f(1.0, half_.x)) || y > max(z, 0.0) * half_.y + wide * length(vec2f(1.0, half_.y))) { return; }
  if (stays(p) <= 0.0) { return; }
  let size = m.grain * p.at.w;
  let d = max(length(v) - wide * 0.7, 0.8);
  // Grass moves and hides itself: fewer and larger ones do
  let big = max(1.0, F.zenith.w * select(1.0, 1.5, p.model >= LOW && p.model < SHRUBS) * d / (size * f));
  let all = max(select(u32(f32(m.count) * p.share), m.count, p.model >= SHRUBS), 1u);
  let n = clamp(u32(ceil(f32(all) / (big * big))), min(all, max(40u, all / 190u)), all);
  let scale = min(sqrt(f32(all) / f32(n)), 14.0);
  let pages = (n + PAGE - 1u) / PAGE;
  let at = atomicAdd(&args.x, pages);
  atomicAdd(&args.drawn, n);
  for (var k = 0u; k < pages && at + k < LIMIT; k++) {
    itemsOut[at + k] = Item(me, m.first + k * PAGE, min(PAGE, n - k * PAGE), scale);
  }
}

// What throws shadows into the map of leaves; undergrowth throws none worth its price
@compute @workgroup_size(64)
fn cullSun(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= F.size.z) { return; }
  let p = plants[id.x];
  if (p.model >= LOW && p.model < SHRUBS) { return; }
  let m = models[p.model];
  let k = length(F.leafX.xyz) * f32(MAP);
  let wide = m.reach * p.at.w * max(p.turn.w, 1.0);
  let mid = p.at.xyz + p.grow.xyz * (0.5 * p.at.w);
  let at = vec2f(dot(mid, F.leafX.xyz) + F.leafX.w, dot(mid, F.leafY.xyz) + F.leafY.w) * f32(MAP);
  if (any(abs(at - f32(MAP) * 0.5) > vec2f(f32(MAP) * 0.5 + wide * k))) { return; }
  let big = max(1.0, 3.3 / (m.grain * p.at.w * k));
  let n = clamp(u32(ceil(f32(m.count) / (big * big))), min(m.count, 40u), m.count);
  let pages = (n + PAGE - 1u) / PAGE;
  let first = atomicAdd(&args.x, pages);
  for (var j = 0u; j < pages && first + j < LIMIT; j++) {
    itemsOut[first + j] = Item(id.x, m.first + j * PAGE, min(PAGE, n - j * PAGE), sqrt(f32(m.count) / f32(n)));
  }
}

@compute @workgroup_size(1)
fn cap() { atomicMin(&args.x, LIMIT); }

// ---- drawing

@group(1) @binding(0) var<storage, read> items: array<Item>;
@group(1) @binding(1) var<storage, read_write> pixels: array<atomic<vec2u>>;
// Numbers of splats so large that the card's own rasteriser draws them faster, and the draw call for them
struct Draw { corners: u32, count: atomic<u32>, a: u32, b: u32 };
@group(1) @binding(6) var<storage, read_write> largeDraw: Draw;
@group(1) @binding(7) var<storage, read_write> large: array<u32>;

// Share of the plant's pixels still drawn here; the photographs beyond take the others, as in `tree_vs`
fn stays(p: Plant) -> f32 {
  let d = distance(p.at.xyz, F.eye.xyz);
  // Shrubs grow out of the ground at the end of their reach, as in `wild_vs`
  if (p.model >= SHRUBS) { return 1.0 - smoothstep(p.share * 0.72, p.share * 0.97, d); }
  if (p.model >= LOW) { return 1.0 - smoothstep(F.band.z, F.band.w, d); }
  return 1.0 - smoothstep(F.band.x, F.band.y, d * clamp(12.0 / p.at.w, 1.0, 1.7));
}
fn dither(x: i32, y: i32) -> f32 { return fract(52.9829189 * fract(dot(vec2f(f32(x), f32(y)) + 0.5, vec2f(0.06711056, 0.00583715)))); }

// Ellipse of a splat in the picture: middle, the two half axes, and how nearness changes along them
struct Mark { ok: bool, c: vec2f, a: vec2f, b: vec2f, z: f32, za: f32, zb: f32 };

fn place(p: Plant, s: Splat, scale: f32) -> vec3f {
  return p.at.xyz + turned(p, s.p * vec3f(p.turn.w, 1.0, p.turn.w)) * p.at.w + swayed(p, s, scale);
}

// A few splats that stand for many must cover as much, but no thread may grow into a plank
fn axesOf(p: Plant, s: Splat, whole: f32) -> array<vec3f, 2> {
  let t = turned(p, s.t);
  let n = turned(p, s.n);
  // Many far ones overlap, so they need not cover quite as much
  let scale = whole * pow(whole, -0.05);
  let grow = min(scale, 1.0 + (scale - 1.0) * 0.86);
  let l = s.long * p.at.w * grow;
  let w = min(s.short * p.at.w * scale * scale / grow, l);
  return array<vec3f, 2>(t * l, cross(n, t) * w);
}

fn mark(q: vec3f, ax: array<vec3f, 2>) -> Mark {
  var m: Mark;
  let v = q - F.eye.xyz;
  let z = dot(v, F.ahead.xyz);
  if (z < 0.25) { return m; }
  let f = F.ahead.w / z;
  let x = vec2f(dot(v, F.right.xyz), dot(v, F.up.xyz)) * f;
  m.c = x + vec2f(F.right.w, F.up.w);
  let za = dot(ax[0], F.ahead.xyz);
  let zb = dot(ax[1], F.ahead.xyz);
  m.a = vec2f(dot(ax[0], F.right.xyz), dot(ax[0], F.up.xyz)) * f - x * (za / z);
  m.b = vec2f(dot(ax[1], F.right.xyz), dot(ax[1], F.up.xyz)) * f - x * (zb / z);
  m.z = 1.0 / z;
  m.za = -za / (z * z);
  m.zb = -zb / (z * z);
  m.ok = true;
  return m;
}

// Of the frame before, for every 4 x 4 pixels: how near the farthest splat in it was
@group(1) @binding(9) var<storage, read> backs: array<f32>;

// Lies all between `lo` and `hi`, no nearer than `z`, behind what the frame before has shown there?
fn hidden(q: vec3f, c: vec2f, lo: vec2f, hi: vec2f, z: f32) -> bool {
  if (F.east.w <= 0.0) { return false; }
  let v = q - F.wasEye.xyz;
  let deep = dot(v, F.wasAhead.xyz);
  if (deep < 0.3) { return false; }
  let move_ = vec2f(dot(v, F.wasRight.xyz), dot(v, F.wasUp.xyz)) / deep * F.wasAhead.w + vec2f(F.wasRight.w, F.wasUp.w) - c;
  let row = i32((F.size.x + 3u) / 4u);
  let a = vec2i(floor((lo + move_ - 1.0) / 4.0));
  let b = vec2i(floor((hi + move_ + 1.0) / 4.0));
  if (any(a < vec2i(0)) || b.x >= row || b.y >= i32((F.size.y + 3u) / 4u) || any(b - a > vec2i(5))) { return false; }
  var far = 1e9;
  for (var y = a.y; y <= b.y; y++) { for (var x = a.x; x <= b.x; x++) { far = min(far, backs[y * row + x]); } }
  // Leaves swing, so what is only just behind stays
  return 1.0 / z > 1.0 / max(far, 1e-6) + 0.25;
}

// How a leaf fills its ellipse, `u` along and `w` across: with a point, or for conifers as a twig with needles combed
// forwards. `comb`: 0 for a leaf, else how wide the needles are; where they are finer than pixels they are one.
fn inLeaf(u: f32, w: f32, comb: f32) -> bool {
  let a = abs(w);
  if (a > 1.05 * (1.0 - u * u) * (1.0 - 0.25 * u)) { return false; }
  return comb == 0.0 || comb >= 1.0 || a < 0.09 || fract((u - 0.34 * a) * 9.0 + select(0.0, 0.5, w > 0.0)) < comb * (1.15 - 0.5 * a);
}
fn combOf(p: Plant, m: Mark) -> f32 {
  return select(0.0, mix(1.0, 0.52, smoothstep(14.0, 44.0, length(m.a))), (p.model >= 3u && p.model < 6u) || (p.model >= 27u && p.model < 30u) || (p.model >= 33u && p.model < 36u));
}

// ---- Gaussians
// Leaves and grass thin out from their middle as exp(-d^2 / 2). Nothing is sorted: a splat takes a pixel with the chance of its
// opacity there, the nearest that does so wins, and the frames gathered give what blending in order would
// (after StochasticSplats, arXiv 2503.24366; the code is our own).

// Where a splat stands in a sequence that fills 0..1 evenly over the frames. There are sixteen paces, so that few neighbours keep step
// (those that do hide too much or too little of each other); none comes near a short cycle.
fn chanceOf(id: u32) -> f32 {
  var h = (id ^ (id >> 16u)) * 0x45d9f3bu;
  h = (h ^ (h >> 15u)) * 0x2c1b3c6du;
  h ^= h >> 13u;
  let pace = array<f32, 16>(0.732233, 0.577472, 0.378808, 0.215391, 0.552053, 0.591937, 0.584863, 0.297894, 0.433683, 0.632955, 0.690085, 0.774646, 0.355793, 0.390569, 0.790822, 0.558262);
  return fract(f32(h & 0xffffu) / 65536.0 + F.wasEye.w * pace[(h >> 16u) & 15u]);
}

const OPACITY = 0.98;
// Splats longer than a few pixels are four Gaussians on one spot: together they are dense in the middle and have a firmer edge.
// Sigma of such a one, in half axes of the splat, so that it covers as much as before; and as far as 2 in 100 are left of it
const SIGMA4 = 0.50;
const FAR4 = 5.3;
fn fourfold(g: f32) -> f32 { let k = (1.0 - g) * (1.0 - g); return 1.0 - k * k; }
// Close by a leaf is three groups of eight in a row, the last one slim: they give it a point. `u` along, `w` across, in half axes.
fn leafVeil(u: f32, w: f32) -> f32 {
  let a = vec3f(u + 0.46, u - 0.02, u - 0.55) / vec3f(0.21, 0.24, 0.18);
  let b = w / vec3f(0.31, 0.38, 0.17);
  let g = 1.0 - OPACITY * exp(-0.5 * (a * a + b * b));
  let k = g.x * g.y * g.z;
  let q = k * k * k * k;
  return 1.0 - q * q;
}

// Needles in a row, each a Gaussian across
fn needles(u: f32, w: f32, comb: f32) -> f32 {
  if (comb == 0.0 || comb >= 1.0) { return 1.0; }
  let a = abs(w);
  let wide = comb * (1.15 - 0.5 * a);
  let d = (fract((u - 0.34 * a) * 9.0 + select(0.0, 0.5, w > 0.0)) - 0.5) / (0.27 * wide);
  let rib = a / 0.055;
  return fourfold(max(exp(-0.5 * d * d), exp(-0.5 * rib * rib)));
}

// `veil`: 0 a plain ellipse, 1 a Gaussian that draws lots for every pixel, 3 four of them, 2 a leaf, 4 one of a solid thing.
// `lot`: the splat's place in its sequence, `far`: where it ends, of d^2 / 2.
// `melt`: how far apart in nearness splats of a solid thing still flow into each other, `edge`: seen from the side, 0..1.
struct Shape { m: Mark, inv: vec3f, det: f32, leaf: bool, dome: f32, comb: f32, stay: f32, lo: vec2i, hi: vec2i, veil: u32, lot: f32, dense: f32, far: f32, melt: f32, edge: f32 };

// Pixels of a row that an ellipse covers: thin slanted ones leave most of their box empty
fn rowOf(h: Shape, y: i32) -> vec2i {
  let v = f32(y) + 0.5 - h.m.c.y;
  let root = h.inv.z * h.inv.z * v * v - h.inv.x * (h.inv.y * v * v - h.far);
  if (root < 0.0) { return vec2i(1, 0); }
  let mid = h.m.c.x - h.inv.z * v / h.inv.x - 0.5;
  let half_ = sqrt(root) / h.inv.x;
  return vec2i(max(i32(ceil(mid - half_)), h.lo.x), min(i32(floor(mid + half_)), h.hi.x));
}
// Leaves, grass, petals, what has fallen and thin sea plants; wood, stone and coral stay solid
// Rock, wood and coral close by: every pixel is drawn, so that nothing shines through, but which of the splats that overlap
// there has it is drawn by lot, each as likely as its Gaussian weighs (the smallest of exponential numbers wins, and nearness
// does the comparing). Over the frames their colours and slopes flow into each other, and no rim is left to be seen.
const MELT = 1.5;
fn melts(p: Plant, s: Splat, m: Mark) -> bool {
  return F.wasEye.w > 0.0 && p.model >= THINGS && s.kind != 3u && dot(m.a, m.a) + dot(m.b, m.b) > 3.0;
}
fn setBack(r2: f32, lot: f32, edge: f32) -> f32 {
  return min(-log(max(lot, 1e-3)) * exp(min(1.7 * r2, 4.0)), 5.0) + 2.5 * edge;
}
// Beyond the ellipse the splat thins out: only what lies in front of something else shows it, as a soft outline
fn frays(r2: f32, lot: f32) -> bool { return r2 > 1.0 && fract(lot * 7.0 + 0.37) >= 1.0 - (sqrt(r2) - 1.0) / (MELT - 1.0); }

fn isSoft(p: Plant, s: Splat) -> bool { return F.wasEye.w > 0.0 && select(s.kind != 0u, s.kind == 3u, p.model >= THINGS); }

// The ellipse as a matrix, a third of a pixel fatter so that thin ones keep a trace
fn shapeOf(p: Plant, m: Mark, s: Splat, scale: f32, stay: f32, size: vec2i, id: u32, edge: f32) -> Shape {
  let xx = m.a.x * m.a.x + m.b.x * m.b.x + 0.11;
  let yy = m.a.y * m.a.y + m.b.y * m.b.y + 0.11;
  let xy = m.a.x * m.a.y + m.b.x * m.b.y;
  let det = m.a.x * m.b.y - m.a.y * m.b.x;
  let melt = abs(det) > 0.5 && melts(p, s, m);
  let wide = select(1.0, MELT, melt);
  let r = min(vec2f(sqrt(xx), sqrt(yy)) * wide, vec2f(400.0));
  // Close by a leaf has its pointed shape
  let leaf = s.kind == 1u && scale < 1.5 && abs(det) > 6.0 && p.model < THINGS;
  // Splats of stone and coral bulge, and where two meet their pixels mix: no scales
  let dome = select(0.0, m.z * m.z * s.short * p.at.w * scale, p.model >= THINGS && s.kind != 3u);
  return Shape(m, vec3f(yy, xx, -xy) / (xx * yy - xy * xy), det, leaf, dome, combOf(p, m), stay, max(vec2i(ceil(m.c - r - 0.5)), vec2i(0)), min(vec2i(floor(m.c + r - 0.5)), size - 1), select(0u, 4u, melt), select(0.0, chanceOf(id), melt), 1.0, wide * wide, dome * 0.40, edge);
}

fn softShape(p: Plant, m: Mark, s: Splat, scale: f32, stay: f32, size: vec2i, id: u32) -> Shape {
  let det = m.a.x * m.b.y - m.a.y * m.b.x;
  var h: Shape;
  h.m = m; h.stay = stay; h.comb = combOf(p, m); h.det = det; h.lot = chanceOf(id); h.lo = vec2i(1); h.hi = vec2i(0);
  h.leaf = s.kind == 1u && scale < 1.5 && abs(det) > 6.0 && p.model < THINGS;
  // The picture's own blur, a third of a pixel, is added to the Gaussian, which gets paler by as much
  let firm = max(dot(m.a, m.a), dot(m.b, m.b)) > 6.0;
  let sigma = select(0.70, SIGMA4, firm);
  let v = sigma * sigma;
  let xx = (m.a.x * m.a.x + m.b.x * m.b.x) * v + 0.10;
  let yy = (m.a.y * m.a.y + m.b.y * m.b.y) * v + 0.10;
  let xy = (m.a.x * m.a.y + m.b.x * m.b.y) * v;
  let full = xx * yy - xy * xy;
  h.dense = OPACITY * min(sqrt(max(det * det * v * v, 0.0) / full) + 0.25, 1.0);
  h.inv = vec3f(yy, xx, -xy) / (2.0 * full);
  h.veil = 1u;
  var far = select(4.0, FAR4, firm);                       // of d^2 / 2: beyond, less than 2 in 100 are left
  if (h.leaf) { h.veil = 2u; far = 0.72 / v; }
  else if (full < 0.8 * max(xx, yy) && max(xx, yy) < 80.0) {
    // Few pixels wide: one lot for the whole splat. It is an ellipse in every frame, and a Gaussian over many.
    let lot = select(h.lot, 1.0 - sqrt(sqrt(1.0 - h.lot)), firm);
    if (lot >= h.dense) { return h; }
    far = min(-log(lot / h.dense), far);
    h.inv /= max(far, 1e-3);
    h.veil = 0u;
  } else if (firm) { h.veil = 3u; }
  let r = min(sqrt(2.0 * far * vec2f(xx, yy)), vec2f(400.0));
  h.far = select(far, 1.0, h.veil == 0u);
  h.lo = max(vec2i(ceil(m.c - r - 0.5)), vec2i(0));
  h.hi = min(vec2i(floor(m.c + r - 0.5)), size - 1);
  return h;
}

fn dab(h: Shape, x: i32, y: i32, number: u32, wide: i32) {
  let m = h.m;
  let d = vec2f(f32(x), f32(y)) + 0.5 - m.c;
  let lot = fract(dither(x, y) + h.lot);
  if (h.veil == 1u || h.veil == 3u) {
    let g = h.dense * exp(-(d.x * d.x * h.inv.x + d.y * d.y * h.inv.y + 2.0 * d.x * d.y * h.inv.z));
    if (lot >= select(g, fourfold(g), h.veil == 3u)) { return; }
  }
  if (h.stay < 1.0 && dither(x, y) >= h.stay) { return; }
  var z = m.z;
  if (abs(h.det) > 0.5) {
    let u = (d.x * m.b.y - d.y * m.b.x) / h.det;
    let w = (m.a.x * d.y - m.a.y * d.x) / h.det;
    if (h.veil == 2u) { if (lot >= leafVeil(u, w) * needles(u, w, h.comb)) { return; } }
    else if (h.leaf && F.wasEye.w == 0.0 && !inLeaf(u, w, h.comb)) { return; }
    let most = select(1.0, 1.5, h.veil != 0u);
    z += clamp(u, -most, most) * m.za + clamp(w, -most, most) * m.zb;
    if (h.veil == 4u) {
      let r2 = u * u + w * w;
      if (frays(r2, lot)) { return; }
      z -= h.melt * setBack(r2, lot, h.edge);
    } else if (h.dome > 0.0) { z -= h.dome * (0.55 * (u * u + w * w) + 0.45 * fract(dither(x, y) + f32(number & 1023u) * 0.6180339)); }
  }
  atomicStoreMax(&pixels[y * wide + x], vec2u(number, bitcast<u32>(max(z, 1e-6))));
}

// The thinnest twigs, told by how slender they are, show close by only: drawn larger for many they would colour the crown
fn isTwig(s: Splat, scale: f32, i: u32) -> bool { return s.kind == 0u && s.long > 8.0 * s.short && scale > 1.02 + 0.5 * fract(f32(i) * 0.6180339); }

@compute @workgroup_size(256)
fn raster(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) i: u32) {
  let item = items[wid.x];
  if (i >= item.count) { return; }
  let p = plants[item.plant];
  let s = unpackSplat(splats[item.first + i]);
  if (p.model >= LOW && p.bloom == 0u && s.kind == 2u && s.shade > 0.5) { return; }
  let thing = p.model >= THINGS;
  if (p.model < LOW && isTwig(s, item.scale, i)) { return; }
  let ax = axesOf(p, s, item.scale);
  let q = place(p, s, item.scale);
  let m = mark(q, ax);
  let size = vec2i(F.size.xy);
  if (!m.ok) { return; }
  let away = dot(turned(p, s.n), normalize(q - F.eye.xyz));
  // The far side of a closed body
  if (thing && (p.code & 0x8000u) != 0u && away > select(0.15, 0.04, F.wasEye.w > 0.0)) { return; }
  var h: Shape;
  if (isSoft(p, s)) { h = softShape(p, m, s, item.scale, stays(p), size, item.first + i + item.plant * 7919u); } else { h = shapeOf(p, m, s, item.scale, stays(p), size, item.first + i + item.plant * 7919u, 1.0 - smoothstep(0.05, 0.35, abs(away))); }
  if (any(h.lo > h.hi)) { return; }
  let number = wid.x * PAGE + i + 1u;
  let span = h.hi - h.lo + 1;
  let near = max(m.z + abs(m.za) + abs(m.zb), 1e-6);
  if (hidden(q, m.c, vec2f(h.lo), vec2f(h.hi) + 1.0, near)) { return; }
  // One that has drawn its lot is an ellipse now, which `fill` would not know: it would draw again for every pixel
  let settled = h.veil == 0u && isSoft(p, s);
  if (!settled && span.x * span.y > select(SPLIT, SPLIT_THING, thing)) {
    let at = atomicAdd(&largeDraw.count, 1u);
    if (at < LARGE) { large[at] = number; }
    return;
  }
  for (var y = h.lo.y; y <= h.hi.y; y++) {
    let row = rowOf(h, y);
    for (var x = row.x; x <= row.y; x++) { dab(h, x, y, number, size.x); }
  }
}

@group(1) @binding(2) var<storage, read_write> map: array<atomic<u32>>;

@compute @workgroup_size(256)
fn rasterSun(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) i: u32) {
  let item = items[wid.x];
  if (i >= item.count) { return; }
  let p = plants[item.plant];
  let s = unpackSplat(splats[item.first + i]);
  let ax = axesOf(p, s, item.scale);
  let q = place(p, s, item.scale);
  let k = f32(MAP);
  let c = vec2f(dot(q, F.leafX.xyz) + F.leafX.w, dot(q, F.leafY.xyz) + F.leafY.w) * k;
  let a = vec2f(dot(ax[0], F.leafX.xyz), dot(ax[0], F.leafY.xyz)) * k;
  let b = vec2f(dot(ax[1], F.leafX.xyz), dot(ax[1], F.leafY.xyz)) * k;
  let xx = a.x * a.x + b.x * b.x + 0.20;
  let yy = a.y * a.y + b.y * b.y + 0.20;
  let xy = a.x * a.y + b.x * b.y;
  let inv = vec3f(yy, xx, -xy) / (xx * yy - xy * xy);
  let r = min(vec2f(sqrt(xx), sqrt(yy)), vec2f(24.0));
  let lo = max(vec2i(ceil(c - r - 0.5)), vec2i(0));
  let hi = min(vec2i(floor(c + r - 0.5)), vec2i(MAP - 1));
  let high = bitcast<u32>(max(dot(q, F.leafZ.xyz) + F.leafZ.w, 0.0));
  for (var y = lo.y; y <= hi.y; y++) { for (var x = lo.x; x <= hi.x; x++) {
    let d = vec2f(f32(x), f32(y)) + 0.5 - c;
    if (d.x * d.x * inv.x + d.y * d.y * inv.y + 2.0 * d.x * d.y * inv.z <= 1.0) { atomicMax(&map[y * MAP + x], high); }
  } }
}

@compute @workgroup_size(1)
fn capLarge() { atomicMin(&largeDraw.count, LARGE); }

@group(1) @binding(1) var<storage, read> largeOnes: array<u32>;

struct Corner { @builtin(position) at: vec4f, @location(0) uv: vec2f, @location(1) @interpolate(flat) number: u32, @location(2) @interpolate(flat) leaf: u32, @location(3) @interpolate(flat) comb: f32, @location(4) @interpolate(flat) veil: u32, @location(5) @interpolate(flat) lot: f32, @location(6) @interpolate(flat) melt: vec2f };
struct Filled { @location(0) number: u32, @builtin(frag_depth) deep: f32 };

const NEAR = 0.2;

@vertex
fn cornerOf(@builtin(vertex_index) v: u32, @builtin(instance_index) i: u32) -> Corner {
  let number = largeOnes[i];
  let item = items[(number - 1u) / PAGE];
  let p = plants[item.plant];
  let s = unpackSplat(splats[item.first + (number - 1u) % PAGE]);
  let q = place(p, s, item.scale);
  let m = mark(q, axesOf(p, s, item.scale));
  let melt = melts(p, s, m);
  var uv = vec2f(f32(v & 1u), f32(v >> 1u)) * 2.0 - 1.0;
  let leaf = s.kind == 1u && item.scale < 1.5 && p.model < THINGS;
  let soft = isSoft(p, s);
  // As far as 2 in 100 are left
  if (soft) { uv *= select(1.63, 1.2, leaf); } else if (melt) { uv *= MELT; }
  // Seen from the side it stays as wide as a pixel
  var b = m.b;
  let along = normalize(m.a + vec2f(1e-5, 0.0));
  let side = vec2f(-along.y, along.x);
  let wide = dot(b, side);
  if (abs(wide) < 0.6) { b += side * (select(-0.6, 0.6, wide >= 0.0) - wide); }
  let c = m.c + m.a * uv.x + b * uv.y;
  var o: Corner;
  o.at = vec4f(c.x / f32(F.size.x) * 2.0 - 1.0, 1.0 - c.y / f32(F.size.y) * 2.0, clamp((m.z + m.za * uv.x + m.zb * uv.y) * NEAR, 0.0, 1.0), 1.0);
  if (!m.ok) { o.at = vec4f(2.0, 2.0, 0.0, 1.0); }
  o.uv = uv;
  o.number = number;
  o.comb = combOf(p, m);
  o.leaf = u32(leaf);
  o.veil = select(select(0u, 4u, melt), select(1u, 2u, leaf), soft);
  o.melt = vec2f(m.z * m.z * s.short * p.at.w * item.scale * 0.40 * NEAR, 1.0 - smoothstep(0.05, 0.35, abs(dot(turned(p, s.n), normalize(q - F.eye.xyz)))));
  o.lot = chanceOf(item.first + (number - 1u) % PAGE + item.plant * 7919u);
  return o;
}

@fragment
fn fill(c: Corner) -> Filled {
  if (c.veil == 4u) {
    let r2 = dot(c.uv, c.uv);
    let lot = fract(dither(i32(c.at.x), i32(c.at.y)) + c.lot);
    if (r2 > MELT * MELT || frays(r2, lot)) { discard; }
    return Filled(c.number, max(c.at.z - c.melt.x * setBack(r2, lot, c.melt.y), 1e-7));
  }
  if (c.veil != 0u) {
    let a = select(fourfold(OPACITY * exp(-0.5 * dot(c.uv, c.uv) / (SIGMA4 * SIGMA4))), leafVeil(c.uv.x, c.uv.y) * needles(c.uv.x, c.uv.y, c.comb), c.veil == 2u);
    if (fract(dither(i32(c.at.x), i32(c.at.y)) + c.lot) >= a) { discard; }
    return Filled(c.number, c.at.z);
  }
  if (dot(c.uv, c.uv) > 1.0 || (c.leaf == 1u && !inLeaf(c.uv.x, c.uv.y, c.comb))) { discard; }
  return Filled(c.number, c.at.z);
}

// ---- what every pixel shows

@group(1) @binding(3) var<storage, read> seen: array<vec2u>;
@group(1) @binding(11) var largeSeen: texture_2d<u32>;
@group(1) @binding(12) var largeDepth: texture_depth_2d;
@group(1) @binding(10) var<storage, read_write> backsOut: array<f32>;

@compute @workgroup_size(8, 8)
fn coarse(@builtin(global_invocation_id) id: vec3u) {
  let w = (F.size.x + 3u) / 4u;
  if (id.x >= w || id.y >= (F.size.y + 3u) / 4u) { return; }
  var far = 1e9;
  for (var y = id.y * 4u; y < min(id.y * 4u + 4u, F.size.y); y++) { for (var x = id.x * 4u; x < min(id.x * 4u + 4u, F.size.x); x++) {
    far = min(far, max(bitcast<f32>(seen[y * F.size.x + x].y), textureLoad(largeDepth, vec2u(x, y), 0) / NEAR));
  } }
  backsOut[id.y * w + id.x] = far;
}

fn fold(v: vec3f) -> vec2f {
  let n = v / (abs(v.x) + abs(v.y) + abs(v.z));
  let q = select((1.0 - abs(n.yx)) * select(vec2f(-1.0), vec2f(1.0), n.xy >= vec2f(0.0)), n.xy, n.z >= 0.0);
  return q * 0.5 + 0.5;
}

@vertex
fn whole(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

// ---- what things are made of

fn lattice(i: vec3i) -> f32 {
  var h = (u32(i.x) * 0x8da6b343u) ^ (u32(i.y) * 0xd8163841u) ^ (u32(i.z) * 0xcb1ab31fu);
  h = (h ^ (h >> 15u)) * 0x2c1b3c6du;
  h = (h ^ (h >> 12u)) * 0x297a2d39u;
  return f32((h ^ (h >> 15u)) & 0xffffu) / 32767.5 - 1.0;
}
// Slope and height of smooth noise, -1..1
fn bumps(p: vec3f) -> vec4f {
  let i = vec3i(floor(p));
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  let d = 6.0 * f * (1.0 - f);
  let a = lattice(i); let b = lattice(i + vec3i(1, 0, 0)); let c = lattice(i + vec3i(0, 1, 0)); let e = lattice(i + vec3i(1, 1, 0));
  let g = lattice(i + vec3i(0, 0, 1)); let h = lattice(i + vec3i(1, 0, 1)); let k = lattice(i + vec3i(0, 1, 1)); let l = lattice(i + vec3i(1, 1, 1));
  let x0 = mix(vec4f(a, c, g, k), vec4f(b, e, h, l), u.x);
  let dx = vec4f(b - a, e - c, h - g, l - k);
  let y0 = mix(x0.xz, x0.yw, u.y);
  let d1 = mix(dx.xz, dx.yw, u.y);
  let dy = vec2f(x0.y - x0.x, x0.w - x0.z);
  return vec4f(d.x * mix(d1.x, d1.y, u.z), d.y * mix(dy.x, dy.y, u.z), d.z * (y0.y - y0.x), mix(y0.x, y0.y, u.z));
}

struct Made { colour: vec3f, n: vec3f, open: f32 };

// Grain finer than a splat. `q`: place in the thing in metres, `px`: metres that a pixel is wide there.
fn grained(made: u32, upright: bool, colour: vec3f, n: vec3f, q: vec3f, px: f32) -> Made {
  // Turns to the metre of the coarsest grain, how much finer each next one is, how steep, how much it colours
  var how = vec4f(5.0, 3.3, 0.42, 0.26);
  var stretch = vec3f(1.0);
  if (made == 2u) { how = vec4f(38.0, 2.9, 0.50, 0.24); }
  if (made == 3u) { how = vec4f(24.0, 3.1, 0.45, 0.34); stretch = select(vec3f(1.0, 1.0, 0.09), vec3f(1.0, 0.12, 1.0), upright); }
  if (made == 4u) { how = vec4f(45.0, 3.0, 0.14, 0.12); }
  if (made == 5u) { how = vec4f(26.0, 3.2, 0.75, 0.42); }
  var out = Made(colour, n, 1.0);
  var slope = vec3f(0.0);
  var tone = 0.0;
  var f = how.x;
  for (var k = 0; k < 4; k++) {
    let seen_ = 1.0 - smoothstep(0.16, 0.50, px * f);
    if (seen_ <= 0.0) { break; }
    let b = bumps(q * stretch * f + f32(k) * 17.3);
    slope += b.xyz * stretch * seen_;
    tone += b.w * seen_ * select(1.0, 0.75, k > 1);
    f *= how.y;
  }
  slope *= how.z * 0.5;
  out.n = normalize(n - (slope - n * dot(slope, n)));
  out.colour *= max(1.0 + how.w * tone, 0.25);
  out.open = clamp(1.0 + 0.22 * tone, 0.5, 1.0);
  return out;
}

struct Told {
  @location(0) surface: vec4f,  // shade, openness to the sky, code of colour and kind, seed
  @location(1) faces: vec4f,    // of the splat itself, and of the crown around it
  @location(2) more: vec4f,     // height in the plant, how far one splat stands for many, place on the picture of the bark
  // Below zero for things. Then the first are colour (its root) and openness; the splat's face, what it is made of and how
  // it lets light through, height; and nothing
  @location(3) nearness: f32,
};

@fragment
fn tell(@builtin(position) at: vec4f) -> Told {
  let id = vec2u(at.xy);
  var hit = seen[id.y * F.size.x + id.x];
  let deep = textureLoad(largeDepth, id, 0) / NEAR;
  if (deep > bitcast<f32>(hit.y)) { hit = vec2u(textureLoad(largeSeen, id, 0).x, bitcast<u32>(deep)); }
  if (hit.y == 0u) { discard; }
  var near = bitcast<f32>(hit.y);
  let item = items[(hit.x - 1u) / PAGE];
  let p = plants[item.plant];
  let s = unpackSplat(splats[item.first + (hit.x - 1u) % PAGE]);
  var n = turned(p, s.n);
  let x = (vec2f(id) + 0.5 - vec2f(F.right.w, F.up.w)) / F.ahead.w;
  let ray = F.ahead.xyz + F.right.xyz * x.x + F.up.xyz * x.y;
  if (dot(n, ray) > 0.0) { n = -n; }
  if (p.model >= THINGS) {
    let melt = F.wasEye.w > 0.0 && s.kind != 3u;
    if (melt) {
      // Where the ray meets the splat, without what the lot has taken off
      let q = place(p, s, item.scale);
      let down = dot(n, ray);
      let t = dot(q - F.eye.xyz, n) / min(down, -1e-4);
      if (down < -0.12 * length(ray) && abs(t * near - 1.0) < 0.08) { near = 1.0 / t; }
    }
    let point = F.eye.xyz + ray / near;
    let v = point - place(p, s, item.scale);
    let up = p.grow.xyz;
    let ax = turned(p, vec3f(1.0, 0.0, 0.0));
    let q = s.p * p.at.w + vec3f(dot(v, ax), dot(v, up), dot(v, cross(ax, up)));
    let made = u32(s.shade * 255.0 + 0.5);
    let w = u32(s.phase * 255.0 + 0.5) | (u32(s.give / 1.5 * 255.0 + 0.5) << 8u);
    let root = vec3f(f32(w & 31u) / 31.0, f32((w >> 5u) & 63u) / 63.0, f32((w >> 11u) & 31u) / 31.0);
    let tint = vec3f(f32(p.code & 31u), f32((p.code >> 5u) & 31u), f32((p.code >> 10u) & 31u)) / 15.5;
    // From the axes of the model and back, so that the grain stays with the thing
    let m = vec3f(dot(n, ax), dot(n, up), dot(n, cross(ax, up)));
    let g = grained(made, (p.code & 0x10000u) != 0u, root * root * tint, m, q + p.turn.z * 31.0, 1.0 / (near * F.ahead.w));
    var o: Told;
    o.surface = vec4f(sqrt(clamp(g.colour, vec3f(0.0), vec3f(1.0))), s.open * g.open);
    o.faces = vec4f(fold(turned(p, g.n)), f32(made | (s.kind << 4u)) / 255.0, clamp(s.p.y, 0.0, 1.0));
    o.more = vec4f(0.0);
    // The last bit tells Gaussians from what is solid, for the gathering of the frames
    o.nearness = -bitcast<f32>((bitcast<u32>(near) & 0xfffffffeu) | u32(s.kind == 3u || melt));
    return o;
  }
  let low = p.model >= LOW;
  let shade = s.shade;
  var open = s.open * (0.62 + 0.70 * s.shade);
  var crown = n;
  var bark = vec2f(0.0);
  if (s.kind == 0u) {
    // Where on the picture of the bark: around the limb it is told by the splat, along it measured from the foot of the tree.
    // Both go on within the splat, so that these do not look like scales
    let d = (F.eye.xyz + ray / near - place(p, s, item.scale)) / p.at.w;
    let steep = abs(s.t.y) > 0.6;
    var t = s.t;
    if (select(dot(t.xz, s.p.xz), t.y, steep) < 0.0) { t = -t; }
    bark = vec2f(s.shade - dot(d, turned(p, cross(s.n, t))) * 16.0, (select(length(s.p.xz), s.p.y, steep) + dot(d, turned(p, t))) * 16.0);
    open = 1.0;
  } else if (!low) {
    crown = normalize(turned(p, normalize(s.p - vec3f(0.0, 0.48, 0.0) + vec3f(0.0, 1e-3, 0.0)) + vec3f(0.0, 0.35, 0.0)) + n * 0.35);
  }
  var o: Told;
  // Wood tells which of the shapes it is of, leaves only whose leaves they are, and their tint
  let code = select((p.code & 63u) | (select(s.kind, 3u, low && s.kind == 1u) << 6u), select((p.code >> 8u) & 15u, p.code & 7u, low), s.kind == 0u);
  o.surface = vec4f(shade, min(open, 1.0), f32(code) / 255.0, p.turn.z);
  o.faces = vec4f(fold(n), fold(crown));
  o.more = vec4f(clamp(s.p.y * select(1.0, 3.6, low && p.model < SHRUBS), 0.0, 1.0), clamp((item.scale - 1.0) / 8.0, 0.0, 1.0), fract(bark));
  o.nearness = near;
  return o;
}
