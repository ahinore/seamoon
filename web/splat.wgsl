enable atomic_vec2u_min_max;

// Forest of splats, drawn by compute shaders. The nearest splat wins each pixel by an atomic maximum over 64 bits
// (nearness above, number below), so nothing has to be sorted. The idea is mote's (github.com/3merillon/mote); the code is our own.

struct Frame {
  eye: vec4f,        // place, seconds
  right: vec4f,      // axis, middle of the picture x (with jitter)
  up: vec4f,         // axis, middle y
  ahead: vec4f,      // axis, focal length in pixels
  sun: vec4f,        // way to the sun, texels per metre of the shadow map
  sunX: vec4f,       // axes of the shadow map, and the place of its middle on them
  sunY: vec4f,
  wind: vec4f,       // where it blows to, and m/s
  sunCol: vec4f,     // light of the sun, 0..1 how much history counts
  skyCol: vec4f,     // light of the sky, wished size of a splat in pixels
  wasEye: vec4f, wasRight: vec4f, wasUp: vec4f, wasAhead: vec4f,
  size: vec4u,       // picture width and height, number of plants, most pixels of a small splat
  screen: vec4u,     // width and height on the screen, number of the frame, 3 sigma of a Gaussian in radii of its splat (0: plain ellipses)
};
struct Plant { at: vec4f, turn: vec4f, kind: vec4u };   // place and height; cos, sin, seed, soft; model, colour
struct Model { first: u32, count: u32, grain: f32, reach: f32 };
struct Item { plant: u32, first: u32, count: u32, scale: f32 };
struct Args { x: atomic<u32>, y: u32, z: u32, drawn: atomic<u32> };

const PAGE = 256u;
const MAP = 1024;
const LARGE = 200000u;
const LIMIT = 60000u;

@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var<storage, read> plants: array<Plant>;
@group(0) @binding(2) var<storage, read> models: array<Model>;
@group(0) @binding(3) var<storage, read> splats: array<vec4u>;
@group(0) @binding(4) var<storage, read> sway: array<vec4f>;

override SHADOW = false;

fn hash(n: vec2f) -> f32 { return fract(sin(dot(n, vec2f(12.9898, 78.233))) * 43758.5453); }

// ---- what a splat is

struct Splat { p: vec3f, long: f32, n: vec3f, short: f32, t: vec3f, shade: f32, open: f32, kind: u32, phase: f32, give: f32 };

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

// The same springs as `TREE_SWAY_GLSL`
fn swayed(p: Plant, s: Splat, scale: f32) -> vec3f {
  let u = F.wind.w;
  let force = min(u * u / 64.0, 2.6);
  let high = p.at.w;
  let seed = p.turn.z;
  let h = max(s.p.y, 0.0);
  let up = vec3f(0.0, 1.0, 0.0);
  let across = cross(F.wind.xyz, up);
  let soft = p.turn.w * high * 0.011 * force;
  let at = (F.eye.w - dot(p.at.xyz, F.wind.xyz) / max(u, 3.0)) / 128.0 + seed * 0.011;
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

fn turned(p: Plant, v: vec3f) -> vec3f { return vec3f(v.x * p.turn.x - v.z * p.turn.y, v.y, v.x * p.turn.y + v.z * p.turn.x); }

// ---- choosing what to draw

@group(1) @binding(0) var<storage, read_write> args: Args;
@group(1) @binding(1) var<storage, read_write> itemsOut: array<Item>;

@compute @workgroup_size(64)
fn cull(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= F.size.z) { return; }
  if ((F.size.w == 1u && plants[id.x].kind.x >= 6u) || (F.size.w == 2u && plants[id.x].kind.x < 6u)) { return; }
  let p = plants[id.x];
  let m = models[p.kind.x];
  let wide = m.reach * p.at.w;
  let mid = p.at.xyz + vec3f(0.0, select(0.5, 0.05, p.kind.x >= 6u) * p.at.w, 0.0);
  let v = mid - F.eye.xyz;
  let size = m.grain * p.at.w;
  var big = 1.0;
  if (SHADOW) {
    // Meadows throw no shadow worth its price
    if (p.kind.x >= 6u) { return; }
    let q = vec2f(dot(mid, F.sunX.xyz) - F.sunX.w, dot(mid, F.sunY.xyz) - F.sunY.w) * F.sun.w;
    if (any(abs(q) > vec2f(f32(MAP) * 0.5 + wide * F.sun.w))) { return; }
    big = max(1.0, 2.6 / (size * F.sun.w));
  } else {
    let z = dot(v, F.ahead.xyz);
    let x = abs(dot(v, F.right.xyz));
    let y = abs(dot(v, F.up.xyz));
    let f = F.ahead.w;
    let half_ = vec2f(F.size.xy) * 0.5 / f;
    if (z < -wide || x > max(z, 0.0) * half_.x + wide * length(vec2f(1.0, half_.x)) || y > max(z, 0.0) * half_.y + wide * length(vec2f(1.0, half_.y))) { return; }
    let d = max(length(v) - wide * 0.7, 0.8);
    if (p.kind.x >= 6u && d > 60.0) { return; }
    big = max(1.0, F.skyCol.w * d / (size * f));
    if (p.kind.x >= 6u) { big = max(big, 1.0 + d / 14.0); }
  }
  let n = clamp(u32(ceil(f32(m.count) / (big * big))), min(m.count, 40u), m.count);
  let scale = min(sqrt(f32(m.count) / f32(n)), 14.0);
  let pages = (n + PAGE - 1u) / PAGE;
  let at = atomicAdd(&args.x, pages);
  atomicAdd(&args.drawn, n);
  for (var k = 0u; k < pages && at + k < LIMIT; k++) {
    itemsOut[at + k] = Item(id.x, m.first + k * PAGE, min(PAGE, n - k * PAGE), scale);
  }
}

@compute @workgroup_size(1)
fn cap() { atomicMin(&args.x, LIMIT); }

// ---- drawing

@group(1) @binding(0) var<storage, read> items: array<Item>;
@group(1) @binding(1) var<storage, read_write> pixels: array<atomic<vec2u>>;
@group(1) @binding(2) var<storage, read_write> map: array<atomic<u32>>;
// Numbers of splats so large that the card's own rasteriser draws them faster, and the draw call for them
struct Draw { corners: u32, count: atomic<u32>, a: u32, b: u32 };
@group(1) @binding(6) var<storage, read_write> largeDraw: Draw;
@group(1) @binding(7) var<storage, read_write> large: array<u32>;

// Ellipse of a splat in the picture: middle, the two half axes, and how nearness changes along them
struct Mark { ok: bool, c: vec2f, a: vec2f, b: vec2f, z: f32, za: f32, zb: f32 };

fn place(p: Plant, s: Splat, scale: f32) -> vec3f { return p.at.xyz + turned(p, s.p) * p.at.w + swayed(p, s, scale); }

// A few splats that stand for many must cover as much, but no thread may grow into a plank
fn axesOf(p: Plant, s: Splat, whole: f32) -> array<vec3f, 2> {
  let t = turned(p, s.t);
  let n = turned(p, s.n);
  // Many far ones overlap, so they need not cover quite as much
  let scale = whole * pow(whole, -0.10);
  let grow = min(scale, 1.0 + (scale - 1.0) * 0.86);
  let l = s.long * p.at.w * grow;
  let w = min(s.short * p.at.w * scale * scale / grow, l);
  return array<vec3f, 2>(t * l, cross(n, t) * w);
}

fn markEye(q: vec3f, ax: array<vec3f, 2>) -> Mark {
  var m: Mark;
  let v = q - F.eye.xyz;
  let z = dot(v, F.ahead.xyz);
  if (z < 0.25) { return m; }
  let f = F.ahead.w / z;
  let x = vec2f(dot(v, F.right.xyz), -dot(v, F.up.xyz)) * f;
  m.c = x + vec2f(F.right.w, F.up.w);
  let za = dot(ax[0], F.ahead.xyz);
  let zb = dot(ax[1], F.ahead.xyz);
  m.a = vec2f(dot(ax[0], F.right.xyz), -dot(ax[0], F.up.xyz)) * f - x * (za / z);
  m.b = vec2f(dot(ax[1], F.right.xyz), -dot(ax[1], F.up.xyz)) * f - x * (zb / z);
  m.z = 1.0 / z;
  m.za = -za / (z * z);
  m.zb = -zb / (z * z);
  m.ok = true;
  return m;
}

fn markSun(q: vec3f, ax: array<vec3f, 2>) -> Mark {
  var m: Mark;
  let k = F.sun.w;
  m.c = (vec2f(dot(q, F.sunX.xyz) - F.sunX.w, dot(q, F.sunY.xyz) - F.sunY.w)) * k + f32(MAP) * 0.5;
  m.a = vec2f(dot(ax[0], F.sunX.xyz), dot(ax[0], F.sunY.xyz)) * k;
  m.b = vec2f(dot(ax[1], F.sunX.xyz), dot(ax[1], F.sunY.xyz)) * k;
  m.z = dot(q, F.sun.xyz) + 1000.0;
  m.ok = true;
  return m;
}

// Of the frame before, for every 4 x 4 pixels: how near the farthest thing in it was
@group(1) @binding(9) var<storage, read> backs: array<f32>;

// Lies all between `lo` and `hi`, no nearer than `z`, behind what the frame before has shown there?
fn hidden(q: vec3f, c: vec2f, lo: vec2f, hi: vec2f, z: f32) -> bool {
  if (F.sunCol.w <= 0.0) { return false; }
  let v = q - F.wasEye.xyz;
  let deep = dot(v, F.wasAhead.xyz);
  if (deep < 0.3) { return false; }
  let move_ = vec2f(dot(v, F.wasRight.xyz), -dot(v, F.wasUp.xyz)) / deep * F.wasAhead.w + vec2f(F.wasRight.w, F.wasUp.w) - c;
  let row = i32((F.size.x + 3u) / 4u);
  let a = vec2i(floor((lo + move_ - 1.0) / 4.0));
  let b = vec2i(floor((hi + move_ + 1.0) / 4.0));
  if (any(a < vec2i(0)) || b.x >= row || b.y >= i32((F.size.y + 3u) / 4u) || any(b - a > vec2i(5))) { return false; }
  var far = 1e9;
  for (var y = a.y; y <= b.y; y++) { for (var x = a.x; x <= b.x; x++) { far = min(far, backs[y * row + x]); } }
  // Leaves swing, so what is only just behind stays
  return 1.0 / z > 1.0 / max(far, 1e-6) + 0.25;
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
  return fract(f32(h & 0xffffu) / 65536.0 + f32(F.screen.z & 1023u) * pace[(h >> 16u) & 15u]);
}
fn grid(p: vec2f) -> f32 { return fract(52.9829189 * fract(dot(p, vec2f(0.06711056, 0.00583715)))); }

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

// `veil`: 0 a plain ellipse, 1 a Gaussian that draws lots for every pixel, 2 a leaf of three. `lot`: the splat's place in its sequence.
struct Shape { m: Mark, inv: vec3f, det: f32, leaf: bool, lo: vec2i, hi: vec2i, veil: u32, lot: f32, dense: f32, far: f32 };

// Pixels of a row that an ellipse covers: thin slanted ones leave most of their box empty
fn rowOf(h: Shape, y: i32) -> vec2i {
  let v = f32(y) + 0.5 - h.m.c.y;
  let root = h.inv.z * h.inv.z * v * v - h.inv.x * (h.inv.y * v * v - h.far);
  if (root < 0.0) { return vec2i(1, 0); }
  let mid = h.m.c.x - h.inv.z * v / h.inv.x - 0.5;
  let half_ = sqrt(root) / h.inv.x;
  return vec2i(max(i32(ceil(mid - half_)), h.lo.x), min(i32(floor(mid + half_)), h.hi.x));
}
fn isSoft(s: Splat) -> bool { return !SHADOW && F.screen.w != 0u && s.kind != 0u; }

fn softShape(m: Mark, s: Splat, scale: f32, size: vec2i, id: u32) -> Shape {
  let k = bitcast<f32>(F.screen.w);
  let det = m.a.x * m.b.y - m.a.y * m.b.x;
  var h: Shape;
  h.m = m; h.det = det; h.lot = chanceOf(id); h.lo = vec2i(1); h.hi = vec2i(0);
  h.leaf = s.kind == 1u && scale < 1.5 && abs(det) > 6.0;
  // The picture's own blur, a third of a pixel, is added to the Gaussian, which gets paler by as much
  let firm = max(dot(m.a, m.a), dot(m.b, m.b)) > 6.0;
  let sigma = select(k / 3.0, SIGMA4, firm);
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

// The ellipse as a matrix, a third of a pixel fatter so that thin ones keep a trace
fn shapeOf(m: Mark, s: Splat, scale: f32, size: vec2i) -> Shape {
  let soft = select(0.11, 0.20, SHADOW);
  let xx = m.a.x * m.a.x + m.b.x * m.b.x + soft;
  let yy = m.a.y * m.a.y + m.b.y * m.b.y + soft;
  let xy = m.a.x * m.a.y + m.b.x * m.b.y;
  let r = min(vec2f(sqrt(xx), sqrt(yy)), vec2f(400.0));
  let det = m.a.x * m.b.y - m.a.y * m.b.x;
  // Close by a leaf has its pointed shape
  let leaf = !SHADOW && s.kind == 1u && scale < 1.5 && abs(det) > 6.0;
  return Shape(m, vec3f(yy, xx, -xy) / (xx * yy - xy * xy), det, leaf, max(vec2i(ceil(m.c - r - 0.5)), vec2i(0)), min(vec2i(floor(m.c + r - 0.5)), size - 1), 0u, 0.0, 1.0, 1.0);
}

fn dab(h: Shape, x: i32, y: i32, number: u32, wide: i32) {
  let m = h.m;
  let d = vec2f(f32(x), f32(y)) + 0.5 - m.c;
  if (h.veil == 1u || h.veil == 3u) {
    let e = d.x * d.x * h.inv.x + d.y * d.y * h.inv.y + 2.0 * d.x * d.y * h.inv.z;
    if (h.veil == 3u && fract(grid(vec2f(f32(x), f32(y))) + h.lot) >= fourfold(h.dense * exp(-e))) { return; }
    if (h.veil == 1u && fract(grid(vec2f(f32(x), f32(y))) + h.lot) >= h.dense * exp(-e)) { return; }
  }
  var z = m.z;
  if (abs(h.det) > 0.5) {
    let u = (d.x * m.b.y - d.y * m.b.x) / h.det;
    let w = (m.a.x * d.y - m.a.y * d.x) / h.det;
    if (h.veil == 2u) { if (fract(grid(vec2f(f32(x), f32(y))) + h.lot) >= leafVeil(u, w)) { return; } }
    else if (h.leaf && h.veil == 0u && F.screen.w == 0u && abs(w) > 1.05 * (1.0 - u * u) * (1.0 - 0.25 * u)) { return; }
    let most = select(1.0, 1.5, h.veil != 0u);
    z += clamp(u, -most, most) * m.za + clamp(w, -most, most) * m.zb;
  }
  atomicStoreMax(&pixels[y * wide + x], vec2u(number, bitcast<u32>(max(z, 1e-6))));
}

@compute @workgroup_size(256)
fn raster(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) i: u32) {
  let item = items[wid.x];
  if (i >= item.count) { return; }
  let p = plants[item.plant];
  let s = unpackSplat(splats[item.first + i]);
  let ax = axesOf(p, s, item.scale);
  let q = place(p, s, item.scale);
  var m: Mark;
  var size: vec2i;
  if (SHADOW) { m = markSun(q, ax); size = vec2i(MAP); } else { m = markEye(q, ax); size = vec2i(F.size.xy); }
  if (!m.ok) { return; }
  var h: Shape;
  if (isSoft(s)) { h = softShape(m, s, item.scale, size, item.first + i + item.plant * 7919u); } else { h = shapeOf(m, s, item.scale, size); }
  if (any(h.lo > h.hi)) { return; }
  let number = wid.x * PAGE + i + 1u;
  if (SHADOW) {
    for (var y = h.lo.y; y <= h.hi.y; y++) { for (var x = h.lo.x; x <= h.hi.x; x++) {
      let d = vec2f(f32(x), f32(y)) + 0.5 - m.c;
      if (d.x * d.x * h.inv.x + d.y * d.y * h.inv.y + 2.0 * d.x * d.y * h.inv.z <= 1.0) { atomicMax(&map[y * MAP + x], bitcast<u32>(m.z)); }
    } }
    return;
  }
  if (F.size.w == 3u) { return; }
  let span = h.hi - h.lo + 1;
  if (F.size.w == 4u && span.x * span.y > 100) { return; }
  if (F.size.w == 5u && span.x * span.y <= 100) { return; }
  let near = max(m.z + abs(m.za) + abs(m.zb), 1e-6);
  if (hidden(q, m.c, vec2f(h.lo), vec2f(h.hi) + 1.0, near)) { return; }
  // One that has drawn its lot is an ellipse now, which `fill` would not know: it would draw again for every pixel
  let settled = h.veil == 0u && isSoft(s);
  if (!settled && span.x * span.y > i32(F.size.w)) {
    let at = atomicAdd(&largeDraw.count, 1u);
    if (at < LARGE) { large[at] = number; }
    return;
  }
  for (var y = h.lo.y; y <= h.hi.y; y++) {
    let row = rowOf(h, y);
    for (var x = row.x; x <= row.y; x++) { dab(h, x, y, number, size.x); }
  }
}

@compute @workgroup_size(1)
fn capLarge() { atomicMin(&largeDraw.count, LARGE); }

@group(1) @binding(1) var<storage, read> largeOnes: array<u32>;

struct Corner { @builtin(position) at: vec4f, @location(0) uv: vec2f, @location(1) @interpolate(flat) number: u32, @location(2) @interpolate(flat) leaf: u32, @location(3) @interpolate(flat) veil: u32, @location(4) @interpolate(flat) lot: f32 };

const NEAR = 0.2;

@vertex
fn cornerOf(@builtin(vertex_index) v: u32, @builtin(instance_index) i: u32) -> Corner {
  let number = largeOnes[i];
  let item = items[(number - 1u) / PAGE];
  let p = plants[item.plant];
  let s = unpackSplat(splats[item.first + (number - 1u) % PAGE]);
  let m = markEye(place(p, s, item.scale), axesOf(p, s, item.scale));
  var uv = vec2f(f32(v & 1u), f32(v >> 1u)) * 2.0 - 1.0;
  let leaf = s.kind == 1u && item.scale < 1.5;
  let soft = isSoft(s);
  // As far as 2 in 100 are left: 2.83 sigma
  if (soft) { uv *= select(1.68, 1.2, leaf); }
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
  o.leaf = u32(leaf);
  o.veil = select(0u, select(1u, 2u, leaf), soft);
  o.lot = chanceOf(item.first + (number - 1u) % PAGE + item.plant * 7919u);
  return o;
}

@fragment
fn fill(c: Corner) -> @location(0) u32 {
  let u = c.uv.x;
  if (c.veil != 0u) {
    let a = select(fourfold(OPACITY * exp(-0.5 * dot(c.uv, c.uv) / (SIGMA4 * SIGMA4))), leafVeil(u, c.uv.y), c.veil == 2u);
    if (fract(grid(floor(c.at.xy)) + c.lot) >= a) { discard; }
    return c.number;
  }
  if (dot(c.uv, c.uv) > 1.0 || (c.leaf == 1u && abs(c.uv.y) > 1.05 * (1.0 - u * u) * (1.0 - 0.25 * u))) { discard; }
  return c.number;
}

// ---- light

@group(1) @binding(3) var<storage, read> seen: array<vec2u>;
@group(1) @binding(4) var<storage, read> shade: array<u32>;
@group(1) @binding(11) var largeSeen: texture_2d<u32>;
@group(1) @binding(12) var largeDepth: texture_depth_2d;
@group(1) @binding(5) var lit: texture_storage_2d<rgba16float, write>;

fn sky(d: vec3f) -> vec3f {
  let h = max(d.y, 0.0);
  let s = max(dot(d, F.sun.xyz), 0.0);
  let low = mix(F.skyCol.rgb * 1.25, F.sunCol.rgb * 0.22, 0.45 + 0.35 * pow(s, 4.0));
  let col = mix(low, F.skyCol.rgb * vec3f(0.52, 0.78, 1.12), 1.0 - exp(-h * 3.6));
  return col + F.sunCol.rgb * (pow(s, 90.0) * 0.12 + smoothstep(0.99985, 0.99995, s) * 14.0);
}

fn noise(p: vec2f) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash(i), hash(i + vec2f(1.0, 0.0)), u.x), mix(hash(i + vec2f(0.0, 1.0)), hash(i + 1.0), u.x), u.y);
}

// Light of the sun that arrives, a little of it through leaves
fn sunAt(q: vec3f, n: vec3f, px: vec2f) -> vec2f {
  let at = (vec2f(dot(q, F.sunX.xyz) - F.sunX.w, dot(q, F.sunY.xyz) - F.sunY.w)) * F.sun.w + f32(MAP) * 0.5;
  let edge = 1.0 - smoothstep(0.80, 0.98, max(abs(at.x / f32(MAP) - 0.5), abs(at.y / f32(MAP) - 0.5)) * 2.0);
  if (edge <= 0.0) { return vec2f(0.0, 0.0); }
  let here = dot(q, F.sun.xyz) + 1000.0;
  let a = hash(px + F.eye.w) * 6.283;
  var open = 0.0;
  for (var k = 0u; k < 6u; k++) {
    let r = sqrt((f32(k) + 0.5) / 6.0) * 1.6;
    let b = a + f32(k) * 2.4;
    let t = vec2i(at + vec2f(cos(b), sin(b)) * r);
    if (any(t < vec2i(0)) || any(t >= vec2i(MAP))) { open += 1.0; continue; }
    let over = bitcast<f32>(shade[t.y * MAP + t.x]) - here;
    // The splats of the map are coarse: what lies just above is the leaf's own sprig
    open += 1.0 - smoothstep(0.15, 0.60, over) * (1.0 - 0.10 * exp(-max(over, 0.0) * 0.6));
  }
  return vec2f(open / 6.0, edge);
}

fn barkOf(colour: u32, seed: f32, shade: f32, h: f32) -> vec3f {
  if (colour == 9u) { return mix(vec3f(0.17, 0.110, 0.078), vec3f(0.25, 0.165, 0.115), seed) * (0.30 + 1.0 * shade); }
  let dark = mix(vec3f(0.15, 0.105, 0.074), vec3f(0.27, 0.205, 0.150), seed) * (0.25 + 1.1 * shade);
  return mix(dark, vec3f(0.095, 0.150, 0.055), smoothstep(0.16, 0.0, h) * smoothstep(0.35, 0.75, shade) * 0.55);
}

fn leafOf(colour: u32, seed: f32, vary: f32) -> vec3f {
  var a = vec3f(0.082, 0.215, 0.048);
  var b = vec3f(0.195, 0.315, 0.072);
  if (colour == 9u) { a = vec3f(0.036, 0.118, 0.044); b = vec3f(0.088, 0.198, 0.062); }
  if (colour == 2u) { a = vec3f(0.46, 0.045, 0.022); b = vec3f(0.66, 0.17, 0.035); }
  if (colour == 3u) { a = vec3f(0.58, 0.32, 0.035); b = vec3f(0.74, 0.53, 0.07); }
  if (colour == 7u) { a = vec3f(0.170, 0.300, 0.055); b = vec3f(0.300, 0.420, 0.100); }
  return mix(a, b, clamp(seed + (vary - 0.5) * 0.5, 0.0, 1.0));
}

fn litterOf(v: f32) -> vec3f {
  return mix(mix(vec3f(0.20, 0.115, 0.055), vec3f(0.36, 0.20, 0.07), v), vec3f(0.13, 0.085, 0.055), smoothstep(0.6, 0.9, fract(v * 7.3)));
}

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

@compute @workgroup_size(8, 8)
fn light(@builtin(global_invocation_id) id: vec3u) {
  if (any(id.xy >= F.size.xy)) { return; }
  let px = vec2f(id.xy) + 0.5;
  let v = (px - vec2f(F.right.w, F.up.w)) / F.ahead.w;
  let ray = F.ahead.xyz + F.right.xyz * v.x - F.up.xyz * v.y;
  let dir = normalize(ray);
  var hit = seen[id.y * F.size.x + id.x];
  let deep = textureLoad(largeDepth, id.xy, 0) / NEAR;
  if (deep > bitcast<f32>(hit.y)) { hit = vec2u(textureLoad(largeSeen, id.xy, 0).x, bitcast<u32>(deep)); }
  var z = 1e9;
  if (hit.y != 0u) { z = 1.0 / bitcast<f32>(hit.y); }
  var col: vec3f;
  let ground = select(1e9, -F.eye.y / ray.y, ray.y < -1e-5);
  var albedo = vec3f(0.0);
  var n = vec3f(0.0, 1.0, 0.0);
  var open = 0.7;
  var through = 0.0;
  var gloss = 0.0;
  var guess = 1.0;
  if (min(z, ground) > 1200.0) {
    textureStore(lit, id.xy, vec4f(sky(dir), 0.0));
    return;
  }
  if (ground < z) {
    z = ground;
    let q = F.eye.xyz + ray * z;
    let near = 1.0 - smoothstep(20.0, 90.0, z);
    let patch_ = noise(q.xz * 0.13) * 0.6 + noise(q.xz * 0.61) * 0.4;
    albedo = mix(litterOf(noise(q.xz * 23.0)) * 0.72, vec3f(0.075, 0.125, 0.035), smoothstep(0.35, 0.62, patch_) * 0.75);
    albedo *= mix(1.0, 0.55 + 0.9 * noise(q.xz * 57.0), near);
    open = 0.62;
    guess = 0.42;
  } else {
    let item = items[(hit.x - 1u) / PAGE];
    let p = plants[item.plant];
    let s = unpackSplat(splats[item.first + (hit.x - 1u) % PAGE]);
    n = turned(p, s.n);
    let back = dot(n, dir) > 0.0;
    let low = s.p.y;
    if (s.kind == 0u) {
      if (back) { n = -n; }
      // Furrows run on across splats, so that these do not look like scales
      let q = F.eye.xyz + ray * z - p.at.xyz;
      let round = atan2(q.x, q.z) * 4.0;
      let rough = noise(vec2f(round * 2.0 + noise(q.xy * 3.0) * 1.5, q.y * 2.6)) * 0.65 + noise(vec2f(round * 7.0, q.y * 11.0)) * 0.35;
      albedo = barkOf(p.kind.y, p.turn.z, mix(0.55, rough * 1.15, 0.72 * (1.0 - smoothstep(12.0, 45.0, z))), low);
      open = s.open * (0.45 + 0.5 * low);
      gloss = 0.03;
    } else if (s.kind == 2u) {
      if (back) { n = -n; }
      albedo = litterOf(s.shade);
      open = s.open;
    } else {
      let grass = p.kind.x >= 6u;
      albedo = select(leafOf(p.kind.y, p.turn.z, s.shade), mix(vec3f(0.075, 0.135, 0.030), vec3f(0.215, 0.285, 0.070), clamp(s.shade * 0.7 + p.turn.z * 0.4, 0.0, 1.0)), grass);
      if (back) { n = -n; albedo = mix(vec3f(dot(albedo, vec3f(0.3, 0.6, 0.1))), albedo, 0.75) * 1.10; }
      albedo *= 0.62 + 0.62 * s.shade;
      // Far away one splat stands for a whole sprig, which has no single face
      n = normalize(mix(n, normalize(turned(p, s.p - vec3f(0.0, 0.5, 0.0)) + vec3f(0.0, 0.2, 0.0)), select(0.35 * smoothstep(1.0, 4.0, item.scale) + 0.15, 0.3, grass)));
      through = 0.75;
      open = clamp(s.open * select(0.40 + 0.62 * low, 1.0, grass), 0.12, 1.0);
      gloss = 0.16;
    }
    guess = clamp(0.25 + 0.75 * low + 0.45 * dot(n, F.sun.xyz), 0.12, 1.0);
  }
  let q = F.eye.xyz + ray * z;
  let shadow = sunAt(q + n * 0.03, n, px);
  let vis = mix(guess, shadow.x, shadow.y);
  let s = dot(n, F.sun.xyz);
  let up = 0.5 + 0.5 * n.y;
  let sunny = F.sunCol.rgb * vis;
  col = albedo * (sunny * max(s, 0.0) * 1.05 + F.skyCol.rgb * (mix(0.30, 1.0, up) * open));
  // Light that has passed a leaf is yellower
  col += albedo * vec3f(1.18, 1.12, 0.40) * sunny * through * (max(-s, 0.0) * 0.85 + 0.35 * pow(max(dot(dir, F.sun.xyz), 0.0), 4.0));
  // and what bounces off leaves and ground fills the shade
  col += albedo * F.sunCol.rgb * vec3f(0.075, 0.095, 0.035) * open;
  let h = normalize(F.sun.xyz - dir);
  col += sunny * gloss * pow(max(dot(n, h), 0.0), 22.0) * max(s, 0.0);
  let far = z * length(ray);
  let haze = 1.0 - exp(-far * 0.0022);
  col = mix(col, sky(normalize(vec3f(dir.x, max(dir.y, 0.02), dir.z))) * 0.92, haze);
  textureStore(lit, id.xy, vec4f(col, 1.0 / z));
}

// ---- gathering over frames

@group(1) @binding(0) var now: texture_2d<f32>;
@group(1) @binding(1) var old: texture_2d<f32>;
@group(1) @binding(2) var smp: sampler;
@group(1) @binding(3) var kept: texture_storage_2d<rgba16float, write>;

fn squash(c: vec3f) -> vec3f { return c / (1.0 + max(c.r, max(c.g, c.b))); }
fn widen(c: vec3f) -> vec3f { return c / max(1.0 - max(c.r, max(c.g, c.b)), 1e-3); }

@compute @workgroup_size(8, 8)
fn gather(@builtin(global_invocation_id) id: vec3u) {
  if (any(id.xy >= F.screen.xy)) { return; }
  // The scene is drawn smaller than the screen and a little shifted each time: every frame brings samples that lie elsewhere
  let top = vec2i(F.size.xy) - 1;
  let spot = (vec2f(id.xy) + 0.5) * vec2f(F.size.xy) / vec2f(F.screen.xy);
  let shift = vec2f(F.right.w, F.up.w) - vec2f(F.size.xy) * 0.5;
  let px = clamp(vec2i(floor(spot + shift)), vec2i(0), top);
  let away = vec2f(px) + 0.5 - shift - spot;
  let c = textureLoad(now, px, 0);
  var m1 = vec3f(0.0);
  var m2 = vec3f(0.0);
  var near = c.a;
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
    let s = textureLoad(now, clamp(px + vec2i(x, y), vec2i(0), top), 0);
    let k = squash(s.rgb);
    m1 += k; m2 += k * k;
    near = max(near, s.a);
  } }
  m1 /= 9.0;
  let dev = sqrt(max(m2 / 9.0 - m1 * m1, vec3f(0.0)));
  let v = (spot - vec2f(F.size.xy) * 0.5) / F.ahead.w;
  let ray = F.ahead.xyz + F.right.xyz * v.x - F.up.xyz * v.y;
  let q = F.eye.xyz + ray / max(near, 1e-5) - F.wasEye.xyz;
  let z = dot(q, F.wasAhead.xyz);
  let at = (vec2f(dot(q, F.wasRight.xyz), -dot(q, F.wasUp.xyz)) / z * F.wasAhead.w + vec2f(F.wasRight.w, F.wasUp.w)) / vec2f(F.size.xy);
  var out = squash(textureSampleLevel(now, smp, (spot + shift) / vec2f(F.size.xy), 0.0).rgb);
  if (F.sunCol.w > 0.0 && z > 0.0 && all(at > vec2f(0.0)) && all(at < vec2f(1.0))) {
    let h = clamp(squash(textureSampleLevel(old, smp, at, 0.0).rgb), m1 - dev * 1.35, m1 + dev * 1.35);
    out = mix(squash(c.rgb), h, 1.0 - (1.0 - F.sunCol.w) * (0.25 + 0.95 * exp(-dot(away, away) * 4.0)));
  }
  textureStore(kept, id.xy, vec4f(widen(out), 1.0));
}

// ---- onto the screen

@vertex
fn corner(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

@fragment
fn show(@builtin(position) at: vec4f) -> @location(0) vec4f {
  let p = vec2i(at.xy);
  var c = textureLoad(now, p, 0).rgb;
  let top = vec2i(F.screen.xy) - 1;
  let soft = (textureLoad(now, min(p + vec2i(1, 0), top), 0).rgb + textureLoad(now, max(p - vec2i(1, 0), vec2i(0)), 0).rgb
            + textureLoad(now, min(p + vec2i(0, 1), top), 0).rgb + textureLoad(now, max(p - vec2i(0, 1), vec2i(0)), 0).rgb) * 0.25;
  c = max(c + (c - soft) * 0.25, vec3f(0.0)) * 0.95;
  // Filmic curve (after Narkowicz)
  c = clamp((c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14), vec3f(0.0), vec3f(1.0));
  return vec4f(pow(c, vec3f(1.0 / 2.2)), 1.0);
}
