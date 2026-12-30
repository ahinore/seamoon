//! What towns are made of: brick, stone, plaster, boards, tiles and glass with rooms behind it.
//! `?town=old` leaves the plain walls of before.

use std::sync::atomic::{AtomicBool, Ordering};

static OLD: AtomicBool = AtomicBool::new(false);

/// Leave the plain walls. Takes effect on engines made from now on.
pub fn keep_old() {
    OLD.store(true, Ordering::Relaxed);
    seamoon_core::room_shapes::set_plain(true);
}

pub fn real() -> bool {
    !OLD.load(Ordering::Relaxed)
}

/// `new` unless the old look is asked for.
pub fn either<'a>(new: &'a str, old: &'a str) -> &'a str {
    if real() { new } else { old }
}

/// Patterns in metres on a surface. Needs nothing but itself.
pub const PATTERN_GLSL: &str = r#"
float tHash(vec2 p) {
  p = fract(p * vec2(0.1031, 0.1030) + 0.017);
  p += dot(p, p.yx + 33.33);
  return fract((p.x + p.y) * p.y * 7.31);
}

// Soft noise and its slopes
vec3 tNoise(vec2 p) {
  vec2 i = floor(p), f = p - i, u = f * f * (3.0 - 2.0 * f), d = 6.0 * f * (1.0 - f);
  float a = tHash(i), b = tHash(i + vec2(1.0, 0.0)), c = tHash(i + vec2(0.0, 1.0)), e = tHash(i + vec2(1.0, 1.0));
  float k = a - b - c + e;
  return vec3(a + (b - a) * u.x + (c - a) * u.y + k * u.x * u.y, d * vec2(b - a + k * u.y, c - a + k * u.x));
}

// Things laid in rows, `size` metres large with joints between them. Gives how much of the point is the thing
// rather than a joint, a number for it, how far one can still tell them apart, and in `slope` the rounding of its edges
vec4 laid(vec2 p, vec2 size, float joint, float bond, float round_, vec2 px, out vec2 slope) {
  vec2 q = p / size;
  float row = floor(q.y);
  q.x += bond * row + 0.37 * tHash(vec2(row, 3.0)) * step(0.01, bond);
  vec2 id = vec2(floor(q.x), row), f = fract(q), d = (0.5 - abs(f - 0.5)) * size, aa = px * 0.8 + 0.0004;
  vec2 c = smoothstep(vec2(joint * 0.5) - aa, vec2(joint * 0.5) + aa, d);
  float far = 1.0 - smoothstep(0.30, 0.95, max(px.x / size.x, px.y / size.y));
  slope = sign(f - 0.5) * (1.0 - smoothstep(vec2(joint * 0.4), vec2(joint * 0.5 + round_), d)) * far;
  float mean = clamp((size.x - joint) * (size.y - joint) / (size.x * size.y), 0.0, 1.0);
  return vec4(mix(mean, c.x * c.y, far), tHash(id + 7.0), far, tHash(id.yx + 31.0));
}

// What the sun does to a surface of some roughness
float gleam(vec3 N, vec3 V, vec3 L, float rough, float f0) {
  float nl = dot(N, L);
  if (nl <= 0.0) return 0.0;
  vec3 H = normalize(L + V);
  float a = max(rough * rough, 0.004), a2 = a * a, nh = max(dot(N, H), 0.0), nv = max(dot(N, V), 0.02), lh = max(dot(L, H), 0.0);
  float d = nh * nh * (a2 - 1.0) + 1.0, k = a * 0.5 + 0.02;
  float f = f0 + (1.0 - f0) * pow(1.0 - lh, 5.0);
  return min(a2 / (12.566 * d * d) * f / ((nl * (1.0 - k) + k) * (nv * (1.0 - k) + k)) * nl, 7.0);
}

// The sky and the houses across the street, as they show in glass and metal
vec3 aroundTown(vec3 R, vec3 up, vec3 L, vec3 sky, vec3 sun, float rough, float seed) {
  float e = dot(R, up), sunH = max(dot(up, L), 0.0);
  vec3 h = normalize(R - up * e + 1e-4), a = normalize(cross(up, vec3(0.31, 0.90, 0.29))), b = cross(up, a);
  float az = atan(dot(h, b), dot(h, a)) * 5.4 + seed * 9.0, id = floor(az), soft = 0.012 + rough * 0.8;
  float top = 0.10 + 0.34 * tHash(vec2(id, 5.0));
  top = mix(top, 0.27, smoothstep(0.0, 0.5, rough));
  vec3 clear = sky * mix(vec3(1.75, 1.66, 1.52), vec3(1.0, 1.06, 1.18), smoothstep(-0.05, 0.75, e));
  vec3 town = (sky * 0.42 + sun * sunH * 0.13 + sun * max(dot(h, -L), 0.0) * 0.10) * mix(vec3(0.86, 0.80, 0.74), vec3(0.62, 0.66, 0.70), tHash(vec2(id, 9.0)));
  float rows = smoothstep(0.25, 0.35, abs(fract(e * 17.0) - 0.5)) * (1.0 - smoothstep(0.0, 0.25, rough));
  town *= 1.0 - 0.35 * rows * step(0.0, e);
  town = mix(town, sky * 0.30 + sun * sunH * 0.10, smoothstep(0.02, -0.12, e));
  return mix(town, clear, smoothstep(top - soft, top + soft, e));
}
"#;

/// Rooms seen through a window without any being there: every ray goes on into a box behind the glass.
pub const ROOM_GLSL: &str = r#"
// `at`: place on the wall in rooms, `size`: one room in metres, `ray`: towards what is seen, x and y along the wall, z into it
vec3 roomBehind(vec2 at, vec3 size, vec3 ray, float seed, vec3 day, float night, float home, vec2 px, out vec3 lamp) {
  vec2 id = floor(at);
  float h1 = tHash(id + seed * 37.0), h2 = tHash(id.yx + seed * 53.0 + 3.0), h3_ = tHash(id + seed * 71.0 + 11.0), h4 = fract(h1 * 91.7 + h2 * 13.1);
  vec3 p = vec3(fract(at) * size.xy, 0.0), r = vec3(ray.xy, max(ray.z, 0.03));
  vec3 far = vec3(r.x > 0.0 ? size.x : 0.0, r.y > 0.0 ? size.y : 0.0, size.z);
  vec3 t3 = (far - p) / (abs(r) + 1e-4) * sign(r + 1e-6);
  t3 = abs(t3);
  float t = min(t3.x, min(t3.y, t3.z));
  vec3 q = p + r * t;
  float blur = max(px.x, px.y);
  vec3 paint = h1 < 0.45 ? vec3(0.74, 0.71, 0.65) : h1 < 0.62 ? vec3(0.62, 0.66, 0.60) : h1 < 0.78 ? vec3(0.70, 0.58, 0.46) : h1 < 0.90 ? vec3(0.50, 0.56, 0.63) : vec3(0.64, 0.42, 0.36);
  vec3 c;
  float shade = 1.0;
  if (t == t3.y) {
    if (r.y > 0.0) {
      vec2 g = abs(q.xz - vec2(size.x * 0.5, size.z * 0.42)) - (home > 0.5 ? vec2(0.22) : vec2(0.75, 0.20));
      c = mix(vec3(0.80), vec3(2.2), smoothstep(blur + 0.02, 0.0, max(g.x, g.y)));
    } else c = mix(vec3(0.34, 0.23, 0.15), vec3(0.28, 0.29, 0.31), step(home, 0.5)) * (0.85 + 0.25 * step(0.5, fract(q.x * 3.0)));
  } else {
    float wide = t == t3.z ? q.x : q.z, span = t == t3.z ? size.x : size.z;
    c = paint * (t == t3.z ? 1.0 : 0.86);
    if (t == t3.z) {
      // A door, a picture or a shelf on the wall at the back
      float dx = abs(wide - span * (0.25 + 0.5 * h2)), y = q.y;
      if (h3_ < 0.4) c = mix(c, vec3(0.32, 0.20, 0.12), step(dx, 0.46) * step(y, 2.05));
      else if (h3_ < 0.72) c = mix(c, 0.35 + 0.35 * cos(6.28 * (h4 + vec3(0.0, 0.2, 0.45))), step(dx, 0.55) * step(abs(y - 1.65), 0.36));
      else {
        float s = floor(y / 0.38);
        vec3 book = 0.30 + 0.24 * cos(6.28 * (tHash(vec2(floor(wide * 14.0), s)) + vec3(0.0, 0.3, 0.6)));
        c = mix(c, mix(vec3(0.24, 0.15, 0.09), book, step(0.12, fract(y / 0.38))), step(dx, 0.85) * step(y, 2.1));
      }
    }
    shade = 0.70 + 0.30 * smoothstep(0.0, 0.5, min(q.y, min(size.y - q.y, min(wide, span - wide))));
  }
  bool inn = home > 1.5 && home < 2.5, shop = home > 2.5;
  if (inn || shop) {
    vec3 oak = vec3(0.23, 0.135, 0.075) * (0.75 + 0.5 * h4);
    if (t == t3.y) c = r.y > 0.0 ? (inn ? oak * (0.8 + 0.4 * step(0.12, fract(q.x * 2.2))) : c) : inn ? oak * (0.7 + 0.5 * tHash(vec2(floor(q.x * 7.0), 3.0))) : vec3(0.42, 0.40, 0.37);
    else if (inn) c = q.y < 1.05 ? oak * (0.8 + 0.4 * step(0.08, fract((t == t3.z ? q.x : q.z) * 6.0))) : mix(vec3(0.52, 0.40, 0.25), vec3(0.40, 0.17, 0.12), step(0.7, h1)) * (0.9 + 0.1 * h3_);
    if (t == t3.z && q.y < 2.45 && q.y > (inn ? 1.05 : 0.15)) {
      // Shelves along the back: bottles, or whatever the shop sells
      float step_ = inn ? 0.36 : 0.42, s = floor(q.y / step_), y = fract(q.y / step_) * step_, w = inn ? 0.085 : 0.16 + 0.10 * tHash(vec2(s, h1)), n = floor(q.x / w), x = (fract(q.x / w) - 0.5) * w;
      float k = tHash(vec2(n, s + h1 * 50.0)), k2 = tHash(vec2(n + 9.0, s)), top_ = inn ? 0.19 + 0.09 * k2 : 0.14 + 0.18 * k2;
      float half_ = inn ? mix(w * 0.38, 0.012, smoothstep(top_ * 0.55, top_ * 0.75, y)) : w * 0.44;
      vec3 thing = inn ? (k < 0.4 ? vec3(0.05, 0.10, 0.05) : k < 0.65 ? vec3(0.22, 0.09, 0.03) : k < 0.85 ? vec3(0.42, 0.40, 0.33) : vec3(0.10, 0.13, 0.22)) : 0.34 + 0.26 * cos(6.28 * (k + vec3(0.0, 0.2, 0.45)));
      if (inn && y > top_ * 0.18 && y < top_ * 0.45) thing = mix(thing, vec3(0.62, 0.56, 0.44), 0.8);
      float there = step(abs(x), half_) * step(y, top_) * step(0.10, k2) * step(0.028, y);
      vec3 shelf = y < 0.028 ? oak * 1.5 : oak * 0.45;
      if (shop) shelf = y < 0.028 ? vec3(0.62) : paint * 0.6;
      c = mix(mix(shelf, thing, 0.35), mix(shelf, thing, there), 1.0 - smoothstep(0.03, 0.09, blur));
    }
    if (inn) {
      // Whoever stands behind the counter, the counter, and those who sit at it
      for (int k = 0; k < 3; k++) {
        float zk = k == 0 ? 1.35 : k == 1 ? 1.95 : 2.75, tk = zk / r.z;
        if (tk >= t) continue;
        vec3 f = p + r * tk;
        float cell = k == 2 ? size.x : 0.78, n = floor(f.x / cell), h = tHash(vec2(n + 3.0 * float(k), h1 * 61.0)), x = f.x - (n + (k == 2 ? 0.25 + 0.5 * h2 : 0.5)) * cell, y = f.y;
        vec3 fc = vec3(0.0);
        float m = 0.0;
        if (k == 1) {
          m = step(y, 1.06);
          fc = y > 1.0 ? oak * 2.1 : oak * (0.9 + 0.5 * step(0.07, fract(f.x * 4.0)));
          // Glasses and plates on it
          float gx = fract(f.x / 0.31) - 0.5, on_ = step(abs(gx), 0.10) * step(1.06, y) * step(y, 1.19) * step(0.45, tHash(vec2(floor(f.x / 0.31), 5.0)));
          if (on_ > 0.5) { fc = vec3(0.60, 0.52, 0.36); m = 1.0; }
        } else if (k == 2 || h > 0.42) {
          float up_ = k == 2 ? 1.60 : 1.34;
          vec2 b = vec2(x - 0.04 * (h - 0.5), y - up_);
          float head = step(length(b * vec2(1.15, 0.92)), 0.115), neck = step(abs(b.x), 0.05) * step(-0.17, b.y) * step(b.y, -0.08);
          float body = step(abs(b.x), 0.225 - 0.30 * pow(clamp(b.y + 0.40, 0.0, 0.3), 1.3)) * step(b.y, -0.14) * step(k == 2 ? 0.0 : 0.62, y);
          float stool = k == 0 ? max(step(abs(x), 0.17) * step(abs(y - 0.60), 0.03), step(abs(abs(x) - 0.11), 0.015) * step(y, 0.60)) : 0.0;
          m = max(max(head, neck), max(body, stool));
          vec3 skin = mix(vec3(0.30, 0.18, 0.12), vec3(0.62, 0.43, 0.32), fract(h * 37.0)), hair = mix(vec3(0.05, 0.04, 0.035), vec3(0.22, 0.13, 0.07), step(0.7, fract(h * 53.0)));
          // Those at the counter turn their backs
          fc = head > 0.5 ? (k == 2 && b.y < 0.045 ? skin : hair) : neck > 0.5 ? skin : body > 0.5 ? (k == 2 ? vec3(0.62, 0.60, 0.55) : (0.09 + 0.22 * fract(h * 71.0)) * (0.85 + 0.42 * cos(6.28 * (fract(h * 29.0) + vec3(0.0, 0.2, 0.45))))) : vec3(0.10, 0.07, 0.05);
        }
        if (m > 0.5) { c = fc; q = f; t = tk; shade = 1.0; break; }
      }
      // Lamps hang over the counter
      float tl = 1.7 / r.z;
      if (tl < t) {
        vec3 f = p + r * tl;
        vec2 b = vec2((fract(f.x / 1.1) - 0.5) * 1.1, f.y - 2.18);
        if (length(b) < 0.10) { c = vec3(3.4, 2.5, 1.4); q = f; t = tl; shade = 1.0; }
        else if (abs(b.x) < 0.007 && b.y > 0.0) { c = vec3(0.03); q = f; t = tl; }
      }
    }
  }
  // Furniture stands half way in: a table or desk with something on it, a plant, a lamp, now and then a person
  float zf = size.z * (0.30 + 0.25 * h4), tf = zf / r.z;
  if (tf < t && !inn) {
    vec3 f = p + r * tf;
    float x = f.x - size.x * (0.2 + 0.6 * h3_), y = f.y, k = 0.0;
    vec3 fc = mix(vec3(0.30, 0.19, 0.11), vec3(0.20, 0.21, 0.23), step(home, 0.5));
    k = max(k, step(abs(x), 0.80) * step(abs(y - 0.72), 0.035));
    k = max(k, step(abs(abs(x) - 0.74), 0.035) * step(y, 0.72));
    if (h2 < 0.5) { float m = step(abs(x - 0.1), 0.30) * step(abs(y - 1.02), 0.19); fc = mix(fc, vec3(0.03, 0.035, 0.045), m); k = max(k, m); }
    else {
      vec2 l = vec2(x + 0.35, y - 1.12);
      float m = step(abs(l.x), 0.17 - 0.35 * l.y) * step(abs(l.y), 0.13);
      fc = mix(fc, vec3(1.9, 1.6, 1.15), m); k = max(k, max(m, step(abs(l.x), 0.015) * step(abs(y - 0.88), 0.16)));
    }
    if (h1 > 0.55) {
      float px_ = f.x - size.x * fract(h3_ + 0.45), a = atan(y - 0.55, px_), rr = length(vec2(px_, y - 1.0)) + 0.10 * sin(a * 9.0);
      float m = step(rr, 0.42) * step(0.4, y); fc = mix(fc, vec3(0.07, 0.16, 0.05), m);
      float pot = step(abs(px_), 0.17) * step(y, 0.42); fc = mix(fc, vec3(0.42, 0.24, 0.16), pot); k = max(k, max(m, pot));
    }
    if (h4 > 0.72) {
      vec2 b = vec2(f.x - size.x * fract(h2 + 0.3), y);
      float m = max(step(length((b - vec2(0.0, 1.60)) * vec2(1.2, 1.0)), 0.13), step(abs(b.x), 0.21 - 0.05 * b.y) * step(b.y, 1.46));
      fc = mix(fc, b.y > 1.46 ? vec3(0.24, 0.16, 0.12) : 0.24 + 0.2 * cos(6.28 * (h1 + vec3(0.0, 0.33, 0.6))), m); k = max(k, m);
    }
    if (k > 0.5) { c = fc; q = f; shade = 1.0; }
  }
  float on = inn || shop ? 1.0 : step(home > 0.5 ? 0.42 : 0.30, h2);
  vec3 warm = inn ? vec3(1.0, 0.70, 0.38) : shop ? vec3(1.0, 0.90, 0.76) : home > 0.5 ? mix(vec3(1.0, 0.66, 0.32), vec3(1.0, 0.80, 0.56), h4) : mix(vec3(1.0, 0.92, 0.80), vec3(0.82, 0.92, 1.0), step(0.6, h4));
  float ld = length((q - vec3(size.x * 0.5, size.y - 0.15, size.z * 0.42)) * vec3(0.8, 0.8, 0.7));
  vec3 light = day * (0.10 + 0.75 * exp(-q.z * 0.55)) * shade;
  lamp = c * warm * on * (1.5 / (0.8 + ld * ld * 0.55)) * shade * mix(0.10, 1.0, night);
  // Curtains and blinds hang right behind the glass
  vec2 s = p.xy / size.xy;
  float drawn = home > 1.5 ? 0.0 : home > 0.5 ? 0.10 + 0.36 * h4 : 0.0, open_ = home > 1.5 ? 1.0 : smoothstep(drawn - 0.02, drawn + 0.02, min(s.x, 1.0 - s.x));
  vec3 cloth = mix(vec3(0.74, 0.71, 0.65), h3_ < 0.4 ? vec3(0.46, 0.40, 0.33) : h3_ < 0.7 ? vec3(0.38, 0.42, 0.40) : vec3(0.44, 0.30, 0.26), step(0.70, h4)) * (0.82 + 0.18 * sin(p.x * 46.0) * (1.0 - smoothstep(0.02, 0.07, px.x)));
  if (home < 0.5) {
    float down = h4 < 0.55 ? 0.0 : fract(h4 * 17.0) * 0.85;
    open_ = step(s.y, 1.0 - down);
    cloth = vec3(0.66, 0.67, 0.66) * (0.80 + 0.20 * mix(0.5, step(0.35, fract(p.y * 16.0)), 1.0 - smoothstep(0.02, 0.05, px.y)));
  }
  lamp = mix(cloth * warm * on * 0.55 * mix(0.06, 1.0, night), lamp, open_);
  return mix(cloth * day * 0.75, c * light, open_);
}
"#;

/// Goes into `building_fs` after the plain materials of walls have been worked out, and has its variables.
pub const WALL_GLSL: &str = r#"
  // Wood, plants and washing out in the open get no light from a ceiling
  if (matId >= 9 && matId <= 22 && fract(vMatAo.x) > 0.25 && fract(vMatAo.x) < 0.35 && matId != 12 && matId != 15) indoorBounce = 0.0;
  // Steps and plinths of the neon cities are of dark granite, not of coal
  if (style == 6 && matId == 0) albedo = albedo * 1.7 + vec3(0.035, 0.034, 0.032);
  bool painted = matId == 6 && vMatAo.x > 6.02 || matId == 5 && vMatAo.x > 5.02 && vMatAo.x < 5.10;
  if (painted && matId == 6) {
    // Railings: dark paint, or galvanised
    float k = fract(vSeed * 41.7);
    albedo = k < 0.55 ? vec3(0.030, 0.032, 0.034) : k < 0.75 ? vec3(0.035, 0.060, 0.048) : vec3(0.33, 0.34, 0.35);
    metalMask = 0.35;
    glossMask = 0.25;
  } else if (painted) {
    // Awning cloth in broad stripes, or plain
    float k = fract(vSeed * 23.9), s = step(0.5, fract(vLocal.x / 0.36));
    vec3 c = mix(vec3(dot(colTrim, vec3(0.33))), colTrim, 0.80) * 0.62;
    albedo = (k < 0.6 ? mix(c, vec3(0.62, 0.59, 0.52), s) : c) * (0.93 + 0.12 * tNoise(surfUv * 1.9).x);
  }
  float rough = 0.85, shine0 = 0.04;
  vec3 mirrored = vec3(0.0), behindGlass = vec3(0.0), wN = N;
  float isGlass = 0.0;
  bool outside = matId <= 6 && indoorBounce < 0.5 && !painted;
  if (outside) {
    vec2 uv = surfUv;
    float up_ = ln.y;
    if (matId == 4) {
      // Rows of tiles run level along the eaves, whichever way the roof looks
      vec3 g = normalize(cross(dFdx(vLocal), dFdy(vLocal)) + 1e-9);
      g *= g.y < 0.0 ? -1.0 : 1.0;
      float side = length(g.xz);
      up_ = g.y;
      if (side > 0.05 && g.y > 0.05) uv = vec2(dot(vLocal.xz, vec2(g.z, -g.x) / side), vLocal.y / side);
    }
    vec2 pv = max(fwidth(uv), vec2(1e-4));
    // Which way the pattern runs in the world
    vec3 wx = dFdx(vWorld), wy = dFdy(vWorld);
    vec2 ux = dFdx(uv), uy = dFdy(uv);
    float det = ux.x * uy.y - ux.y * uy.x;
    vec3 T = (wx * uy.y - wy * ux.y) * sign(det), B = (wy * ux.x - wx * uy.x) * sign(det);
    T = normalize(T - N * dot(T, N) + 1e-6); B = normalize(B - N * dot(B, N) + 1e-6);
    float pick = fract(vSeed * 47.3 + 0.21), y = vLocal.y;
    bool flat_ = absLn.y > 0.7;
    vec2 slope = vec2(0.0), wide = vec2(0.0);
    float bump = 0.0;
    vec3 base = matId == 0 ? colFound : matId == 1 ? colWall : matId == 2 ? colAcc : matId == 4 ? colRoof : matId == 5 ? colTrim : colMetal;
    // Paint and brick are never as strong as in a picture book
    base = mix(vec3(dot(base, vec3(0.30, 0.59, 0.11))), base, matId == 5 ? 0.80 : 0.74);
    if (matId == 4 && style != 6 && zone != 3) {
      // Slate and burnt clay among the roofs of the region
      float other = fract(vSeed * 13.7 + 0.37);
      if (other < 0.34) base = mix(vec3(0.150, 0.160, 0.175), base, 0.25);
      else if (other < 0.62) base = mix(culture == 0 || culture == 3 ? vec3(0.115, 0.120, 0.130) : vec3(0.330, 0.155, 0.095), base, 0.20);
    }
    vec3 big = tNoise(uv * 0.23 + vSeed * 31.0), mid = vec3(0.5, 0.0, 0.0), tiny = mid;
    float nearby = 1.0 - smoothstep(0.012, 0.05, max(pv.x, pv.y));
    // What is finer than a pixel is not worked out
    if (camDist < 260.0 && matId != 3) mid = tNoise(uv * 1.9 + vSeed * 17.0);
    if (nearby > 0.0 && matId != 3) tiny = tNoise(uv * 23.0);
    vec3 c = base * (0.88 + 0.16 * big.x + 0.08 * mid.x);

    if (matId == 0 || matId == 1 || matId == 2) {
      // 0 brick, 1 cut stone, 2 plaster, 3 concrete, 4 lapped boards, 5 upright boards, 6 small tiles, 7 earth, 8 metal sheets
      int kind;
      if (matId == 0) kind = culture == 6 || culture == 1 ? 1 : pick < 0.5 ? 1 : 3;
      else if (matId == 2) kind = style == 6 ? (pick < 0.5 ? 8 : 3) : culture == 3 || culture == 7 || culture == 0 ? 9 : 1;
      else if (zone == 3) kind = pick < 0.45 ? 8 : pick < 0.75 ? 0 : 3;
      else if (style == 6) kind = pick < 0.30 ? 6 : pick < 0.58 ? 3 : pick < 0.78 ? 1 : culture == 5 || culture == 3 ? 0 : 8;
      else if (culture == 0) kind = pick < 0.40 ? 2 : pick < 0.72 ? 6 : 3;
      else if (culture == 1) kind = pick < 0.55 ? 7 : pick < 0.80 ? 1 : 2;
      else if (culture == 2) kind = pick < 0.55 ? 1 : 2;
      else if (culture == 3) kind = pick < 0.40 ? 4 : pick < 0.72 ? 0 : 2;
      else if (culture == 4) kind = pick < 0.50 ? 2 : pick < 0.80 ? 0 : 1;
      else if (culture == 5) kind = pick < 0.52 ? 0 : pick < 0.80 ? 1 : 2;
      else if (culture == 6) kind = pick < 0.72 ? 7 : 2;
      else kind = pick < 0.55 ? 4 : pick < 0.80 ? 2 : 3;
      if (flat_ && kind != 3) kind = matId == 1 ? 3 : kind == 0 ? 1 : kind;
      if (kind == 0) {
        vec4 k = laid(uv, vec2(0.225, 0.075), 0.011, 0.5, 0.005, pv, slope);
        vec3 burnt = mix(base * vec3(0.66, 0.60, 0.62), base * vec3(1.30, 1.16, 1.02), k.y);
        burnt = mix(burnt, vec3(0.13, 0.10, 0.09), step(0.93, k.w) * 0.6);
        c = mix(vec3(0.46, 0.43, 0.38) * (0.8 + 0.3 * mid.x), mix(base, burnt, 0.35 + 0.65 * k.z) * (0.86 + 0.28 * tiny.x * nearby + 0.10 * big.x), k.x);
        bump = 0.75; rough = 0.88;
      } else if (kind == 1) {
        float row = floor(uv.y / 0.42);
        vec4 k = laid(uv, vec2(0.62 + 0.36 * tHash(vec2(row, vSeed * 9.0)), 0.42), 0.012, 0.43, 0.022, pv, slope);
        vec3 grain = nearby > 0.0 ? tNoise(uv * vec2(9.0, 13.0)) : vec3(0.5, 0.0, 0.0);
        c = base * mix(0.60, 0.80 + 0.30 * k.y * k.z + 0.16 * big.x + 0.14 * (grain.x - 0.5) + 0.12 * (tiny.x - 0.5) * nearby, k.x);
        slope += (grain.yz * 0.05 + tiny.yz * 0.05 * nearby) * (matId == 0 ? 2.2 : 1.0);
        bump = 0.62; rough = 0.82;
      } else if (kind == 2 || kind == 7) {
        float e = kind == 7 ? 1.0 : 0.0;
        vec3 lump = nearby > 0.0 ? tNoise(uv * mix(5.5, 2.6, e) + 3.7) : vec3(0.5, 0.0, 0.0);
        c = base * (0.86 + 0.18 * big.x + 0.10 * mid.x + mix(0.05, 0.12, e) * (tiny.x - 0.5) * nearby);
        slope = lump.yz * mix(0.03, 0.10, e) + tiny.yz * mix(0.05, 0.08, e) * nearby;
        // Cracks no wider than a hair, and patches where it came off
        float crack = nearby > 0.0 && big.x > 0.55 ? abs(tNoise(uv * 1.1 + 0.35 * mid.x + vSeed * 77.0).x - 0.5) : 1.0;
        c *= 1.0 - 0.40 * smoothstep(0.012 + pv.x * 0.6, 0.0, crack) * smoothstep(0.55, 0.75, big.x) * nearby;
        float off = matId == 1 && y < 6.0 && camDist < 120.0 ? smoothstep(0.86, 0.88, tNoise(uv * 0.75 + vSeed * 91.0).x + 0.22 * (mid.x - 0.4) + 0.10 * (tNoise(uv * 7.0).x - 0.5) - 0.03 * min(y, 6.0)) : 0.0;
        c = mix(c, mix(vec3(0.40, 0.29, 0.22), base * 0.72, e) * (0.7 + 0.5 * tiny.x), off * 0.75);
        bump = 1.0; rough = 0.93;
      } else if (kind == 3) {
        vec4 k = laid(uv, vec2(2.4, 1.2), 0.016, 0.0, 0.010, pv, slope);
        vec2 hole = abs(abs(fract(uv / vec2(2.4, 1.2)) - 0.5) * vec2(2.4, 1.2) - vec2(0.75, 0.30));
        vec3 grey = mix(vec3(dot(base, vec3(0.33))), base, 0.45);
        c = grey * mix(0.55, 0.82 + 0.14 * k.y + 0.22 * big.x + 0.12 * mid.x + 0.08 * (tiny.x - 0.5) * nearby, k.x);
        c *= 1.0 - 0.55 * smoothstep(0.024 + pv.x, 0.020 - pv.x, length(hole)) * nearby;
        slope = slope * 0.8 + tiny.yz * 0.03 * nearby; bump = 0.6; rough = 0.86;
      } else if (kind == 4 || kind == 5) {
        vec2 q = kind == 4 ? uv.yx : uv, pq = kind == 4 ? pv.yx : pv;
        float w = kind == 4 ? 0.155 : 0.140, id = floor(q.x / w), f = fract(q.x / w), far = 1.0 - smoothstep(0.3, 0.95, pq.x / w);
        float dark = kind == 4 ? smoothstep(0.86, 0.99, f) : 1.0 - smoothstep(0.0, 0.07 + pq.x / w, min(f, 1.0 - f));
        float grain = nearby > 0.0 ? tNoise(vec2(q.x * 90.0, q.y * 2.4 + id * 5.0)).x : 0.5, board = floor(q.y / 3.4 + tHash(vec2(id, 2.0)));
        c = base * (0.80 + 0.22 * tHash(vec2(id, board)) + 0.16 * big.x) * (1.0 - 0.14 * grain * nearby) * mix(0.90, 1.0 - 0.60 * dark, far);
        // Paint wears off where the rain gets at it
        float worn = smoothstep(0.62, 0.80, mid.x * 0.6 + grain * 0.4 + 0.18 * big.x);
        c = mix(c, vec3(0.36, 0.33, 0.29) * (0.7 + 0.5 * grain), worn * 0.45 * nearby);
        float s = (kind == 4 ? -0.30 : 0.0) * far + (kind == 5 ? sign(f - 0.5) * (1.0 - smoothstep(0.02, 0.10, min(f, 1.0 - f))) * far : 0.0);
        slope = kind == 4 ? vec2(0.0, s) : vec2(s, 0.0); bump = 0.9; rough = 0.72;
      } else if (kind == 9) {
        // Planed and painted wood or smooth stone
        float grain = tNoise(vec2(uv.x * 3.0, uv.y * 3.0) + tiny.x * 0.3).x;
        c = base * (0.84 + 0.14 * big.x + 0.10 * grain + 0.06 * (tiny.x - 0.5) * nearby);
        float worn = smoothstep(0.66, 0.82, mid.x * 0.55 + tiny.x * 0.35 + 0.12 * big.x) * nearby;
        c = mix(c, vec3(0.34, 0.31, 0.27), worn * 0.45);
        slope = tiny.yz * 0.03 * nearby; bump = 1.0; rough = 0.7;
      } else if (kind == 6) {
        vec4 k = laid(uv, vec2(0.105, 0.055), 0.006, 0.0, 0.003, pv, slope);
        c = mix(vec3(0.50, 0.49, 0.46), base * (0.84 + 0.26 * mix(0.5, k.y, k.z) + 0.10 * big.x), k.x);
        wide = (vec2(k.y, k.w) - 0.5) * 0.05 * k.z;
        bump = 0.6; rough = mix(0.8, 0.30, k.x);
      } else {
        vec4 k = zone == 3 ? vec4(1.0, 0.5, 1.0, 0.5) : laid(uv, vec2(1.25, 1.65), 0.014, 0.0, 0.012, pv, slope);
        if (zone == 3) {
          // Corrugated
          float f = fract(uv.x / 0.20) * 6.2832, far = 1.0 - smoothstep(0.3, 0.9, pv.x / 0.20);
          slope = vec2(cos(f) * 0.8 * far, 0.0);
          k.x = 1.0 - 0.35 * smoothstep(0.02 + pv.y, 0.0, abs(fract(uv.y / 2.7) - 0.5) * 2.7);
        }
        c = base * mix(0.45, 0.88 + 0.12 * k.y + 0.10 * big.x, k.x);
        float rust = zone == 3 ? smoothstep(0.62, 0.85, mid.x * 0.5 + tNoise(vec2(uv.x * 5.0, uv.y * 0.35)).x * 0.5) : 0.0;
        c = mix(c, vec3(0.26, 0.12, 0.055) * (0.7 + 0.5 * tiny.x), rust * 0.7);
        wide = (vec2(k.y, k.w) - 0.5) * 0.03 * k.z;
        bump = 0.8; rough = mix(0.42, 0.9, rust); shine0 = mix(0.30, 0.04, rust);
      }
    } else if (matId == 4) {
      if (up_ > (zone == 3 ? 0.9995 : 0.97)) {
        // Flat: gravel or felt in lengths, with the marks of puddles
        vec3 stone = tNoise(uv * 34.0);
        float seam = smoothstep(0.02 + pv.x, 0.0, abs(fract(uv.x) - 0.5) * 1.0 - 0.0);
        vec3 grey = mix(vec3(dot(base, vec3(0.33))), base, style == 6 || zone == 3 ? 0.35 : 0.65);
        c = grey * (0.72 + 0.35 * big.x + 0.20 * (stone.x - 0.5) * nearby) * (1.0 - 0.25 * seam * step(0.5, pick));
        float pool = smoothstep(0.60, 0.72, tNoise(uv * 0.32 + vSeed * 13.0).x);
        c *= 1.0 - 0.35 * pool; rough = mix(0.92, 0.55, pool);
        slope = stone.yz * 0.10 * nearby * (1.0 - pool); bump = 1.0;
      } else {
        // Sloped, or the edge of a slab: tiles, slates or sheets with standing seams
        vec2 q = uv;
        bool sheet = pick < 0.25 || zone == 3;
        vec2 size = sheet ? vec2(0.48, 40.0) : culture == 0 ? vec2(0.27, 0.24) : culture == 3 || culture == 5 ? vec2(0.26, 0.20) : vec2(0.22, 0.30);
        vec4 k = laid(q, size, sheet ? 0.03 : 0.010, sheet || culture == 0 ? 0.0 : 0.5, sheet ? 0.012 : 0.02, pv, slope);
        float f = fract(q.y / size.y);
        c = base * mix(0.45, 0.80 + 0.30 * mix(0.5, k.y, k.z) + 0.14 * big.x, k.x) * (sheet ? 1.0 : mix(0.9, 0.72 + 0.34 * smoothstep(1.0, 0.1, f), k.z));
        if (!sheet && culture != 3 && culture != 5) slope.x += cos(fract(q.x / size.x) * 6.2832) * 0.55 * k.z;
        if (!sheet) slope.y -= 0.22 * k.z;
        float moss = smoothstep(0.70, 0.86, big.x * 0.6 + mid.x * 0.5) * (culture == 1 || culture == 6 || style == 6 ? 0.0 : 1.0);
        c = mix(c, vec3(0.13, 0.15, 0.06), moss * 0.5);
        bump = 0.7; rough = sheet ? 0.45 : 0.66; shine0 = sheet ? 0.16 : 0.04;
      }
    } else if (matId == 5) {
      // Painted wood and metal, dulled by the weather
      c = base * (0.86 + 0.14 * big.x + 0.08 * mid.x);
      float worn = smoothstep(0.66, 0.80, mid.x * 0.55 + tiny.x * 0.35 + 0.12 * big.x) * nearby;
      c = mix(c, vec3(0.30, 0.27, 0.24), worn * 0.5);
      rough = 0.55;
    } else if (matId == 6) {
      vec2 q = fract(uv / vec2(0.9, 1.4)) - 0.5;
      float seam = max(smoothstep(0.012 + pv.x, 0.0, (0.5 - abs(q.x)) * 0.9), smoothstep(0.012 + pv.y, 0.0, (0.5 - abs(q.y)) * 1.4));
      float slat = step(0.0, sin(uv.y * 95.0)) * (1.0 - smoothstep(0.01, 0.03, pv.y)) * step(0.55, tHash(floor(uv / vec2(0.9, 1.4)) + vSeed * 7.0));
      c = base * (0.84 + 0.20 * big.x) * (1.0 - 0.45 * seam) * (1.0 - 0.45 * slat);
      float rust = smoothstep(0.70, 0.88, mid.x * 0.5 + tNoise(vec2(uv.x * 7.0, uv.y * 0.5)).x * 0.5);
      c = mix(c, vec3(0.24, 0.11, 0.05), rust * 0.6);
      rough = mix(0.40, 0.9, rust); shine0 = mix(0.34, 0.04, rust);
    }

    if (!flat_ && matId != 3 && camDist < 320.0) {
      // Rain washes soot down from every ledge, and throws mud at the foot of the wall
      float run = tNoise(vec2(uv.x * 2.6 + vSeed * 40.0, y * 0.10)).x * 0.6 + tNoise(vec2(uv.x * 9.0, y * 0.22)).x * 0.4;
      float storey = fract(y / 3.5);
      c *= 1.0 - 0.34 * smoothstep(0.52, 0.86, run) * (0.35 + 0.65 * storey) * (1.0 - smoothstep(180.0, 320.0, camDist));
      c = mix(c, c * 0.58 + vec3(0.030, 0.026, 0.020), 0.75 * smoothstep(0.75, 0.0, y - 0.25 * mid.x) * step(-0.5, y));
    } else if (up_ > 0.97) c = mix(c, vec3(0.24, 0.225, 0.20) * (0.7 + 0.5 * mid.x), 0.22 + 0.2 * big.x);

    // (nothing to be seen of the bumps from farther off)
    float close_ = 1.0 - smoothstep(60.0, 170.0, camDist);
    wN = normalize(N + ((T * slope.x + B * slope.y) * bump - (T * mid.y + B * mid.z) * 0.012) * close_ * (matId == 3 ? 0.0 : 1.0) + T * wide.x + B * wide.y);

    if (matId == 3) {
      isGlass = absLn.y < 0.6 ? 1.0 : 0.6;
      rough = 0.05;
      bool hero = uFarMode < -0.5 && vMatAo.x < 3.1;
      // Bays and storeys as they are built, if they are known
      float bay = abs(vBay.x), even = step(0.0, vBay.x);
      vec2 at = hero && bay > 0.5 ? vec2(uv.x / bay + 0.5 * (1.0 - even) + 64.0, max(vMatAo.y - 1.0, 0.0)) : vec2(uv.x / 3.2 + 64.0, y / 3.4);
      vec2 size = hero && bay > 0.5 ? vec2(bay, clamp(fwidth(y) / max(fwidth(vMatAo.y), 1e-6), 2.6, 5.0)) : vec2(3.2, 3.4);
      float home = zone == 2 || zone == 1 && fract(vSeed * 5.77) < 0.6 ? 1.0 : 0.0;
      float night = smoothstep(0.16, -0.06, sunH);
      // Panes stand a little askew, which breaks up what they mirror
      vec2 pane = floor(at * vec2(2.0, 1.0));
      wN = normalize(N + T * (tHash(pane + vSeed) - 0.5) * 0.030 + B * (tHash(pane.yx + 5.0) - 0.5) * 0.022 + (T * big.y + B * big.z) * 0.003);
      float bars = 0.0;
      if (!hero) {
        vec2 b = abs(fract(at * vec2(2.0, 1.0)) - 0.5) * size * vec2(0.5, 1.0);
        float edge = min(size.x * 0.25 - b.x, size.y * 0.5 - b.y);
        bars = (1.0 - smoothstep(0.05 - pv.x, 0.05 + pv.x, edge)) * (1.0 - smoothstep(0.25, 0.7, pv.x));
      }
      vec3 lamp = vec3(0.0), room = vec3(0.05, 0.06, 0.07) * vAmbSky;
      vec3 light = vAmbSky * 0.85 + vSunLit * max(dot(N, sunDir), 0.0) * 0.22;
      if (camDist < 150.0 && isGlass > 0.9) {
        vec3 ray = -V;
        room = roomBehind(at, vec3(size, 4.2 + 2.0 * fract(vSeed * 3.3)), vec3(dot(ray, T), dot(ray, B), -dot(ray, N)), vSeed, light, night, home, pv, lamp);
      }
      if (camDist > 95.0) {
        float h = tHash(floor(at) + vSeed * 37.0 + 0.5), f = smoothstep(95.0, 150.0, camDist);
        vec3 warm = home > 0.5 ? vec3(1.0, 0.72, 0.42) : vec3(1.0, 0.90, 0.76);
        lamp = mix(lamp, warm * step(0.45, h) * mix(0.03, 0.55, night), f);
        room = mix(room, light * vec3(0.16, 0.17, 0.18) * (0.6 + 0.8 * h), f);
      }
      behindGlass = room * vec3(0.80, 0.86, 0.84) + lamp * 1.25;
      behindGlass = mix(behindGlass, colAcc * 0.6 * (vAmbSky * 0.8 + vSunLit * max(dot(N, sunDir), 0.0) * 0.6), bars);
      isGlass *= 1.0 - bars;
      c = vec3(0.0);
      emissive = vec3(0.0);
    }
    albedo = max(c, vec3(0.0));
    metalMask = 0.0; glossMask = 0.0; glassMask = 0.0;
    vec3 R = reflect(-V, wN);
    float nv = max(dot(wN, V), 0.0), f0 = matId == 3 ? 0.085 : shine0;
    float F = f0 + (max(1.0 - rough, f0) - f0) * pow(1.0 - nv, 5.0);
    if (matId == 3 || F > 0.06 && camDist < 150.0) mirrored = aroundTown(R, up, sunDir, vAmbSky, vSunLit, rough, floor(vSeed * 8.0)) * F * mix(vec3(1.0), albedo * 2.2, step(0.1, shine0) * 0.7) * (matId == 3 ? 1.0 : 0.55);
  }
"#;

/// The light on it, in place of the plain one.
pub const LIGHT_GLSL: &str = r#"
  if (outside) {
    if (matId != 3) N = wN;
    ndl = max(dot(N, sunDir), 0.0);
    sunVis = matId == 3 ? mix(1.0, rawSunVis, smoothstep(0.06, 0.28, ndl)) : ndl > 0.0 ? mix(1.0, rawSunVis, smoothstep(0.02, 0.16, dot(normalize(vNormal), sunDir))) : 0.0;
    // Light off the street and the houses opposite, warm where the sun is on them
    float facing = 0.5 - 0.5 * dot(N, up);
    vec3 street = vSunLit * max(sunH, 0.0) * vec3(0.200, 0.178, 0.150) * (0.45 + 0.75 * facing) * (0.55 + 0.45 * exp(-max(vLocal.y, 0.0) / 28.0));
    float sky_ = 0.62 + 0.38 * dot(N, up);
    // Under ledges and in corners little of the sky is left
    float crease = voxelAo * voxelAo;
    vec3 amb = (vAmbSky * vec3(0.98, 0.94, 0.88) * sky_ + street) * crease * mix(0.80, 1.0, smoothstep(0.0, 2.5, vLocal.y));
    float hot = gleam(matId == 3 ? wN : N, V, sunDir, rough, matId == 3 ? 0.09 : shine0) * sunVis;
    vec3 wall = albedo * (vSunLit * ndl * sunVis + amb + cityDirect / max(albedo, vec3(0.02)) * step(0.001, dot(albedo, vec3(1.0)))) + streetGlow;
    col = mix(wall, behindGlass * (1.0 - 0.25 * pow(1.0 - max(dot(wN, V), 0.0), 3.0)), isGlass > 0.0 || matId == 3 ? 1.0 : 0.0)
        + mirrored * (matId == 3 ? 1.0 : crease) + vSunLit * hot * (matId == 3 ? isGlass : 1.0) + emissive + (matId == 3 ? cityDirect : vec3(0.0));
  }
"#;

/// Goes into `building_fs` last: things in rooms by the light of the lamps there, each as rough as its kind is.
pub const INDOORS_GLSL: &str = r#"
  if (!outside && indoorBounce > 0.5 && camDist < 90.0 && matId != 13 && matId != 27 && matId != 30 && matId != 31 && !(matId == 10 && absLn.y > 0.55)) {
    float pxI = camDist * 2.0 * uCamFwdFov.w / max(uProjParams.w, 1.0), hI = 0.0, rI = 0.80, fI = 0.035, fuzzI = 0.0;
    float told = vMatAo.x - float(matId);
    vec3 seenBy = vec3(1.0);
    if (matId == 7 || matId <= 2) {
      // Rolled paint
      hI = (0.0016 * tNoise(surfUv * 46.0).x + 0.0007 * tNoise(surfUv * 130.0).x) * seen(0.020, pxI) + 0.0060 * tNoise(surfUv * 1.7).x;
      rI = 0.72;
    } else if (matId == 8) {
      hI = 0.0016 * glossMask / 0.55 * seen(0.016, pxI);
      rI = 0.20 + 0.16 * tNoise(surfUv * 3.1).x;
      fI = 0.045;
    } else if (matId == 9) {
      vec2 gI = absLn.y > 0.55 ? surfUv.yx : surfUv;
      bool made = told > 0.02 || absLn.y < 0.55;
      float pore = tNoise(made ? vec2(gI.x * 260.0, gI.y * 9.0) : vec2(surfUv.x * 260.0, surfUv.y * 9.0)).x;
      hI = 0.00050 * pore * seen(0.006, pxI) + (made ? 0.0 : 0.0030 * glossMask / 0.28 * seen(0.03, pxI));
      rI = (made ? 0.36 : 0.44) + 0.16 * (1.0 - pore) + 0.14 * tNoise(surfUv * 2.3).x;
      fI = 0.042;
    } else if (matId == 11 || matId == 15 || matId == 26) {
      vec2 th = surfUv * (matId == 26 ? 620.0 : 420.0);
      hI = 0.0011 * sin(th.x) * sin(th.y) * seen(0.015, pxI) + 0.0100 * tNoise(surfUv * 5.5).x;
      rI = 0.95; fuzzI = matId == 26 ? 0.10 : 0.18;
    } else if (matId == 12 || matId == 14 || matId == 16 || matId == 17) {
      hI = 0.0004 * tNoise(surfUv * 60.0).x * seen(0.016, pxI);
      rI = matId == 14 ? 0.27 : matId == 17 && told > 0.02 ? 0.90 : 0.40;
      fI = 0.045;
    } else if (matId == 19) {
      hI = 0.0008 * sin(surfUv.x * 780.0) * seen(0.008, pxI) + 0.0040 * tNoise(surfUv * 6.0).x;
      rI = 0.88;
    } else if (matId == 20) {
      hI = 0.0010 * tNoise(surfUv * 70.0).x * seen(0.014, pxI);
      rI = 0.46 + 0.34 * tNoise(surfUv * 1.4).x;
    } else if (matId == 21) {
      // Dark laminate: panels with a gap between, fingerprints
      vec2 pI = surfUv / vec2(0.62, 0.80), eI = abs(fract(pI) - 0.5) * vec2(0.62, 0.80), dI = vec2(0.31, 0.40) - eI;
      float gap = min(dI.x, dI.y);
      hI = 0.0035 * smoothstep(0.002, 0.007, gap) * seen(0.02, pxI) + 0.00022 * tNoise(surfUv * 330.0).x * seen(0.004, pxI);
      albedo = (albedo * 0.85 + 0.012) * mix(1.0, mix(0.35, 1.0, smoothstep(0.002, 0.005 + pxI, gap)), seen(0.02, pxI)) * (0.92 + 0.16 * tHash(floor(pI)));
      rI = 0.30 + 0.22 * smoothstep(0.35, 0.75, tNoise(surfUv * 4.3).x);
      fI = 0.045;
    } else if (matId == 22) {
      hI = 0.0016 * tNoise(vLocal.xz * 60.0 + vLocal.y * 40.0).x;
      rI = 0.42; fI = 0.045;
    } else if (matId == 23 || matId == 18 || matId == 6) {
      // Brushed, and dull where hands have been
      hI = 0.00025 * tNoise(vec2(surfUv.x * 6.0, surfUv.y * 700.0)).x * seen(0.004, pxI);
      rI = 0.30 + 0.24 * tNoise(surfUv * vec2(1.7, 9.0)).x;
      if (matId != 18) { fI = 0.45; seenBy = vec3(0.92, 0.96, 1.0); albedo *= 0.55; }
    } else if (matId == 32) {
      rI = 0.24 + 0.16 * tNoise(surfUv * 5.0).x; fI = 0.045;
    } else if (matId == 33) {
      hI = 0.0012 * tNoise(vLocal.xz * 260.0 + vLocal.y * vec2(97.0, 171.0)).x * seen(0.010, pxI);
      rI = 0.95; fuzzI = 0.40;
    } else if (matId == 34) {
      rI = glossMask > 0.2 ? 0.34 : 0.75; fI = 0.045;
      hI = 0.0006 * tNoise((vLocal.xz + vLocal.yy) * 220.0).x * seen(0.006, pxI);
    } else if (matId == 28) {
      // Coloured plastic, lit from within only a little
      emissive *= 0.26;
      albedo = mix(vec3(dot(albedo, vec3(0.33))), albedo, 0.82) * 0.70;
      rI = 0.22; fI = 0.045;
      hI = 0.0005 * tNoise(surfUv * 34.0).x;
    } else if (matId == 29) {
      rI = glossMask > 0.2 ? 0.28 + 0.24 * tNoise(surfUv * 2.7).x : 0.95;
      hI = glossMask > 0.2 ? 0.0008 * tNoise(surfUv * 5.0).x : 0.0022 * tNoise(surfUv * 240.0).x * seen(0.008, pxI);
      fuzzI = glossMask > 0.2 ? 0.0 : 0.10;
    }
    vec3 nI = relief(N, vWorld, hI);
    float shineI, lampI = lampsOn(vWorld, up, nI, V, rI, fI, shineI), nvI = max(dot(nI, V), 0.0), eI = dot(nI, up);
    // Floor and walls throw some of it back, on the underside of things too
    vec3 fillI = LAMPLIGHT * (0.150 + 0.035 * eI) + vAmbSky * (0.62 + 0.20 * eI);
    vec3 onI = vSunLit * max(dot(nI, sunDir), 0.0) * sunVis + (fillI + LAMPLIGHT * lampI * 0.46) * mix(voxelAo, 1.0, 0.25);
    col = albedo * onI + cityDirect + emissive;
    float FI = skyGloss(nvI, rI, fI);
    col += (LAMPLIGHT * shineI * 0.42 + roomMirrored(vWorld, up, reflect(-V, nI), rI, vAmbSky) * FI * smoothstep(0.95, 0.45, rI)) * seenBy * voxelAo;
    col += albedo * fuzzI * LAMPLIGHT * 1.2 * pow(1.0 - nvI, 3.0);
    col += vSunLit * gleam(nI, V, sunDir, rI, fI) * sunVis;
  }
"#;

/// Asphalt, paving and paint for `road_fs`, in place of its plain colours. Has `dp`, `u`, `vM`, `kind`.
pub const ROAD_GLSL: &str = r#"
  float camD = distance(uCamPosAlt.xyz, vWorld), sleek = 0.60;
  vec3 rN = N, chipN = vec3(0.0);
  {
    vec3 up = uPlanetUpTime.xyz, e = normalize(cross(abs(up.y) < 0.92 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0), up)), s = cross(e, up);
    vec2 q = vec2(dot(dp, e), dot(dp, s));
    float near_ = 1.0 - smoothstep(9.0, 34.0, camD), mid_ = 1.0 - smoothstep(40.0, 140.0, camD);
    // Chips of stone in tar: some pale, some dark, worn smooth
    vec3 calm = vec3(0.5, 0.0, 0.0), chip = near_ > 0.0 ? tNoise(q * 62.0) : calm, chip2 = near_ > 0.0 ? tNoise(q * 131.0 + 9.0) : calm;
    vec3 wide = tNoise(q * 0.31), some = mid_ > 0.0 ? tNoise(q * 2.3 + 40.0) : calm;
    float stones = smoothstep(0.50, 0.78, chip.x) * 0.7 + smoothstep(0.66, 0.84, chip2.x) * 0.5;
    // From standing height every chip is one: its own colour, worn flat on top, tar between
    float pxR = camD * 2.0 * uCamFwdFov.w / max(uProjParams.w, 1.0) / max(dot(normalize(uCamPosAlt.xyz - vWorld), N), 0.25), each = uOriginModMobile.w > 0.5 ? 0.0 : 1.0 - smoothstep(0.0022, 0.0065, pxR);
    float tarred = 0.72 + 0.95 * stones * (0.5 + chip2.x);
    vec3 grey = vec3(tarred);
    if (each > 0.0) {
      vec2 g = q / 0.0125 + 0.35 * chip.yz * 0.2, i = floor(g), f = fract(g), way = vec2(0.0);
      float a = 9.0, b = 9.0, id = 0.0;
      for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
        vec2 o = vec2(float(x), float(y)), c = i + o, d = o + vec2(tHash(c), tHash(c.yx + 17.0)) - f;
        float l = dot(d, d);
        if (l < a) { b = a; a = l; way = d; id = tHash(c + 71.0); } else b = min(b, l);
      }
      float gap = sqrt(b) - sqrt(a), proud = smoothstep(0.04, 0.22, gap) * smoothstep(0.15, 0.45, id + 0.25 * some.x);
      vec3 rock = id > 0.93 ? vec3(2.5, 2.4, 2.25) : id > 0.75 ? vec3(1.75, 1.72, 1.66) : id > 0.62 ? vec3(1.50, 1.32, 1.18) : vec3(0.80, 0.82, 0.86) + 0.55 * id;
      grey = mix(grey, mix(vec3(0.42, 0.42, 0.43), rock, proud) * (0.80 + 0.28 * some.x), each);
      chipN = -(e * way.x + s * way.y) * smoothstep(0.26, 0.04, gap) * 0.75 * each;
      sleek = mix(sleek, proud > 0.5 ? 0.46 + 0.2 * fract(id * 9.0) : 0.62, each);
    }
    asphalt = vec3(0.118, 0.117, 0.115) * (0.78 + 0.30 * wide.x + 0.16 * some.x) * mix(vec3(1.0), grey, near_);
    concrete = vec3(0.415, 0.400, 0.372) * (0.82 + 0.20 * wide.x + 0.14 * some.x) * mix(1.0, 0.90 + 0.20 * chip.x, near_);
    // Old gum and drips
    vec2 g = q * 1.7, gi = floor(g), gf = fract(g) - 0.5 - 0.35 * (vec2(tHash(gi), tHash(gi.yx + 4.0)) - 0.5);
    concrete *= 1.0 - 0.30 * step(0.62, tHash(gi + 9.0)) * smoothstep(0.075, 0.055, length(gf)) * mid_;
    // Paint goes first where the wheels run and where the stones stand proud
    float worn = smoothstep(0.46, 0.78, some.x * 0.55 + wide.x * 0.35 + 0.30 * stones * near_);
    paintW = mix(paintW * vec3(0.80, 0.80, 0.77) * (0.86 + 0.16 * chip.x), asphalt * 1.5, worn * 0.72);
    paintY = mix(vec3(0.74, 0.50, 0.10) * (0.84 + 0.18 * chip.x), asphalt * 1.5, worn * 0.66);
    rN = normalize(N - (e * chip.y + s * chip.z) * 0.050 * near_ - (e * some.y + s * some.z) * 0.012 * mid_);
  }
"#;

/// Paving with joints one can see, once the plain road has been worked out.
pub const PAVING_GLSL: &str = r#"
  if (kind == 7) {
    // The middle of a roundabout: a kerb, a strip of setts one may drive over, a mown lawn and a bed
    float plan = floor(vM / 100.0 + 0.001), wide = vM - plan * 100.0, r = au * wide;
    vec3 up = uPlanetUpTime.xyz, e = normalize(cross(abs(up.y) < 0.92 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0), up)), s = cross(e, up);
    vec2 q = vec2(dot(dp, e), dot(dp, s)), pv = max(fwidth(vec2(dot(vWorld, e), dot(vWorld, s))), vec2(1e-4)), slope;
    float pxI = max(pv.x, pv.y), aa = pxI + 0.01, fine = 1.0 - smoothstep(0.008, 0.030, pxI), clump = 1.0 - smoothstep(0.03, 0.10, pxI);
    vec3 patchy = tNoise(q * 0.55), tuft = tNoise(q * 5.3 + 11.0);
    vec3 heap = clump > 0.0 ? tNoise(q * 19.0 + tuft.yz * 0.8) : vec3(0.5, 0.0, 0.0);
    float cut = fine > 0.0 ? tNoise(q * vec2(61.0, 47.0) + tuft.yz * 1.3).x * 0.6 + tNoise(q.yx * vec2(97.0, 83.0) + 5.0).x * 0.4 : 0.5;
    vec3 lawn = mix(vec3(0.074, 0.112, 0.034), vec3(0.128, 0.158, 0.058), clamp(tuft.x * 0.55 + patchy.x * 0.45, 0.0, 1.0));
    lawn = lawn * mix(1.0, 0.48 + 1.04 * smoothstep(0.15, 0.85, cut), fine) * mix(1.0, 0.68 + 0.64 * heap.x, clump) * (0.80 + 0.40 * tuft.x);
    vec3 soil = vec3(0.105, 0.072, 0.047) * (0.60 + 0.55 * heap.x + 0.35 * cut);
    vec4 k = laid(q, vec2(0.125, 0.115), 0.014, 0.5, 0.008, pv, slope);
    vec3 setts = mix(vec3(0.100, 0.096, 0.080), mix(vec3(0.225, 0.215, 0.205), vec3(0.300, 0.272, 0.240), k.y) * (0.85 + 0.3 * heap.x), k.x);
    float beds = plan < 0.5 ? smoothstep(wide - 3.1 - aa, wide - 3.1, r) * (1.0 - smoothstep(wide - 1.8, wide - 1.8 + aa, r)) : plan < 1.5 ? 1.0 - smoothstep(3.3, 3.3 + aa, r) : 0.0;
    vec3 c = mix(lawn, soil, beds);
    float paved = smoothstep(wide - 1.45 - aa, wide - 1.45, r);
    if (plan < 0.5) paved = max(paved, 1.0 - smoothstep(wide - 3.1, wide - 3.1 + aa, r));
    c = mix(c, setts, paved);
    c = mix(c, concrete, smoothstep(wide - 0.24 - aa, wide - 0.24, r));
    albedo = c;
    rough = 0.86;
    rN = normalize(rN + (e * slope.x + s * slope.y) * 0.4 * paved * fine);
  }
  bool corner = kind == 3 && dot(N, uPlanetUpTime.xyz) > 0.93;
  if (corner && camDist < 160.0) {
    // The rounded corners of pavements have no way of their own: slabs lie to the compass
    vec3 up = uPlanetUpTime.xyz, e = normalize(cross(abs(up.y) < 0.92 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0), up)), s = cross(e, up);
    vec2 q = vec2(dot(dp, e), dot(dp, s)), pv = max(fwidth(vec2(dot(vWorld, e), dot(vWorld, s))), vec2(1e-4)), slope;
    vec4 k = laid(q, vec2(0.30, 0.30), 0.007, 0.0, 0.006, pv, slope);
    albedo = mix(vec3(0.13, 0.12, 0.105), concrete * (0.88 + 0.24 * k.y), k.x);
    rN = normalize(rN + (e * slope.x + s * slope.y) * 0.35 * (1.0 - smoothstep(30.0, 90.0, camDist)));
  }
  // The relief of the chips belongs to bare asphalt, and shows through paint a little
  float bare = kind <= 2 || kind >= 4 && kind <= 6 || kind == 9 ? 1.0 : 0.0;
  if (kind == 1) bare *= 1.0 - smoothstep(0.66, 0.70, au);
  if (kind == 0) bare *= 1.0 - smoothstep(0.59, 0.63, au);
  float light_ = smoothstep(0.22, 0.42, dot(albedo, vec3(0.33)));
  rN = normalize(rN + chipN * bare * (1.0 - 0.6 * light_));
  rough = mix(rough + 0.12, sleek, bare * (1.0 - light_));
  vec3 flatN = normalize(cross(dFdx(vWorld), dFdy(vWorld)));
  if (abs(dot(flatN, uPlanetUpTime.xyz)) < 0.60 && camDist < 220.0) {
    // What holds the road up on a slope: courses of rough stone, darker and mossy towards the ground
    vec3 up = uPlanetUpTime.xyz, s = normalize(cross(up, flatN));
    // Measured along the nearer of two fixed directions: one that wavers would shake the joints this far from the middle
    vec3 e = normalize(cross(abs(up.y) < 0.92 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0), up)), o = cross(e, up);
    e = abs(dot(s, e)) > abs(dot(s, o)) ? e * sign(dot(s, e)) : o * sign(dot(s, o));
    vec2 q = vec2(dot(dp, e), dot(dp, up)), pv = max(fwidth(vec2(dot(vWorld, e), dot(vWorld, up))), vec2(1e-4)), slope;
    vec4 k = laid(q, vec2(0.62, 0.28), 0.016, 0.5, 0.030, pv, slope);
    float near_ = 1.0 - smoothstep(25.0, 80.0, camDist);
    vec3 lump = near_ > 0.0 ? tNoise(q * 7.0) : vec3(0.5, 0.0, 0.0), big = tNoise(q * 0.7);
    vec3 stone = mix(vec3(0.300, 0.285, 0.255), vec3(0.235, 0.225, 0.210), k.y) * (0.72 + 0.32 * lump.x + 0.22 * big.x);
    stone = mix(stone, vec3(0.115, 0.130, 0.060), 0.55 * smoothstep(0.56, 0.80, big.x * 0.7 + lump.x * 0.4) * (1.0 - 0.5 * k.x));
    albedo = mix(vec3(0.095, 0.088, 0.076), stone, k.x);
    rN = normalize(rN + (s * slope.x + up * slope.y) * 0.55 * near_ - (s * lump.y + up * lump.z) * 0.10 * near_);
  }
  if (kind <= 1 || kind == 8) {
    float hw = kind == 0 ? 4.9 : (kind == 1 ? 7.4 : 1.6), from = kind == 0 ? 0.665 : (kind == 1 ? 0.745 : 0.0), upto = kind == 8 ? 0.82 : 1.0;
    float on = smoothstep(from, from + 0.004, au) * (1.0 - smoothstep(upto - 0.004, upto, au));
    if (on > 0.0 && camDist < 160.0) {
      vec2 q = vec2(au * hw, vM), pv = max(fwidth(vec2(u * hw, vM)), vec2(1e-4)), slope;
      float how = floor(tHash(vec2(floor(vM / 60.0), hw)) * 3.0);
      vec4 k = laid(kind == 8 ? q : how == 0.0 ? q : how == 1.0 ? q.yx : q, kind == 8 ? vec2(0.20, 0.10) : how == 0.0 ? vec2(0.30, 0.30) : how == 1.0 ? vec2(0.20, 0.10) : vec2(0.45, 0.45), 0.007, how == 0.0 && kind != 8 ? 0.0 : 0.5, 0.006, how == 1.0 && kind != 8 ? pv.yx : pv, slope);
      if (how == 1.0 && kind != 8) slope = slope.yx;
      float tactile = kind == 1 ? smoothstep(0.785, 0.790, au) * (1.0 - smoothstep(0.845, 0.850, au)) : 0.0;
      vec3 tone = kind == 8 ? mix(vec3(0.36, 0.33, 0.29), vec3(0.42, 0.27, 0.21), step(0.5, k.y)) : how == 1.0 ? mix(vec3(0.40, 0.33, 0.28), vec3(0.34, 0.32, 0.30), k.y) : concrete * (0.88 + 0.24 * k.y);
      tone *= 0.86 + 0.14 * dot(concrete, vec3(1.0)) / 1.19;
      vec3 yellow = vec3(0.62, 0.45, 0.11) * (0.80 + 0.30 * dot(concrete, vec3(1.0)) / 1.19);
      // Rows of studs for the blind
      vec2 stud = fract(q / 0.06) - 0.5;
      float near_ = 1.0 - smoothstep(0.012, 0.03, pv.x + pv.y);
      yellow *= 1.0 + 0.25 * (smoothstep(0.34, 0.24, length(stud)) - 0.4) * near_;
      tone = mix(tone, yellow, tactile * 0.9);
      vec3 paved = mix(vec3(0.13, 0.12, 0.105), tone, k.x);
      // Grass in the joints now and then
      paved = mix(paved, vec3(0.10, 0.14, 0.05), (1.0 - k.x) * k.z * smoothstep(0.55, 0.75, tNoise(q * 0.8).x));
      albedo = mix(albedo, paved, on);
      vec3 wx = dFdx(vWorld), wy = dFdy(vWorld);
      vec2 a = dFdx(vec2(u * hw, vM)), b = dFdy(vec2(u * hw, vM));
      float det = sign(a.x * b.y - a.y * b.x);
      vec3 T = normalize((wx * b.y - wy * a.y) * det + 1e-6), B = normalize((wy * a.x - wx * b.x) * det + 1e-6);
      rN = normalize(rN + (T * slope.x * sign(u) + B * slope.y) * 0.35 * on * (1.0 - smoothstep(30.0, 90.0, camDist)));
    }
  }
  N = rN;
"#;

/// Goes into `structure_fs`: every plate of a hull has been rolled, cleaned and struck by dust in its own way.
pub const HULL_GLSL: &str = r#"
  float pxH = dist * 2.0 * uCamFwdFov.w / max(uProjParams.w, 1.0), hullH = 1.0 - smoothstep(0.10, 0.45, pxH), roughH = 0.62 - 0.42 * gloss, f0H = 0.05;
  if (plated && hullH > 0.0) {
    vec2 a2 = uv / vec2(5.5, 3.7), id = floor(a2);
    float own = h21(id + 33.0), smear = soft2(uv * vec2(0.55, 2.6) + own * 9.0), scour = soft2(uv * vec2(1.3, 23.0) + own * 5.0);
    // Coated plates, and some of bare metal
    float bare = step(0.72, h21(id + 57.0));
    roughH = mix(roughH, mix(0.42, 0.26, bare) + 0.26 * smear + 0.12 * scour, hullH);
    f0H = mix(f0H, bare > 0.5 ? 0.42 : 0.05, hullH);
    albedo *= mix(1.0, 0.72, bare * hullH);
    // Sheets are never quite flat between their frames
    float fineH = 1.0 - smoothstep(0.004, 0.018, pxH);
    N = relief(N, vWorld, (0.010 * soft2(uv * 0.9 + own * 3.0) + 0.0006 * scour * fineH) * hullH);
    ndl = max(dot(N, sunDir), 0.0);
    sun = ndl * seen;
    // Where dust has struck
    float pit = smoothstep(0.80, 0.86, soft2(uv * 7.0 + 3.0)) * fineH;
    albedo = mix(albedo, albedo * 0.45, pit * 0.7);
    roughH = mix(roughH, 0.85, pit);
  }
  float ndvH = max(dot(N, V), 0.03);
  vec3 halfH = normalize(sunDir + V), upH = uAxes[1], RH = reflect(-V, N);
  float specH = min(glossOf(ndl, ndvH, max(dot(N, halfH), 0.0), max(dot(sunDir, halfH), 0.0), max(roughH, 0.14), f0H), 6.0);
  // The globe or the ground below, and what is lit around
  vec3 seenH = shine * (0.5 + 1.6 * smoothstep(0.25 + roughH * 0.5, -0.25 - roughH * 0.5, dot(RH, upH))) + uNeon.rgb * 0.05 + vec3(0.02, 0.022, 0.028);
  if (city) seenH += vec3(0.44, 0.43, 0.41) * uStruct.z * max(dot(upH, sunDir), 0.0) * 0.30 * smoothstep(0.15, -0.35, dot(RH, upH));
  glow += seenH * skyGloss(ndvH, roughH, f0H) * mix(vec3(1.0), albedo * 2.0, step(0.2, f0H));
"#;

/// Goes into `road_fs`: tar is duller than the stones in it, and long views along a road catch the sky.
pub const ROAD_GLOSS_GLSL: &str = r#"
  float ndv = max(dot(N, V), 0.03);
  float spec = glossOf(ndl, ndv, max(dot(N, H), 0.0), max(dot(sunDir, H), 0.0), max(rough, 0.30), 0.040) * sunVis;
  vec3 col = albedo * (vSunLit * ndl * sunVis + vAmbSky/*BOUNCE*/) + vSunLit * spec + vAmbSky * skyGloss(ndv, max(rough, 0.45), 0.040) * 0.55;
"#;

/// Light off the houses and the road for things without materials of their own.
pub const BOUNCE_GLSL: &str = r#"
vec3 offTheStreet(vec3 N, vec3 up, vec3 L, vec3 sun) {
  return sun * max(dot(up, L), 0.0) * vec3(0.200, 0.178, 0.150) * (0.80 - 0.40 * dot(N, up));
}
"#;

/// Goes into `prop_fs` at the top: panes that know their room carry its measures instead of a colour.
pub const PANE_GLSL: &str = r#"
  float paneOf = 0.0;
  vec3 paneAt = baseCol;
  if (emisFlag > 0.58 && emisFlag < 0.78) {
    paneOf = floor((emisFlag - 0.58) / 0.04) + 1.0;
    baseCol = paneOf < 2.5 ? vec3(1.0, 0.86, 0.60) : vec3(0.16, 0.24, 0.32);
    emisFlag = paneOf < 2.5 ? 0.40 : 0.12;
    if (paneOf > 4.5) { baseCol = vec3(0.05); emisFlag = 0.0; }
  }
"#;

/// Goes into `prop_fs` before the light: weather on whatever has only a colour, and light off the street.
pub const PROP_GLSL: &str = r#"
  float pRough = 0.7, pShine = 0.04;
  vec3 pMirror = vec3(0.0), upP = uPlanetUpTime.xyz, face = N;
  float camP = distance(uCamPosAlt.xyz, vWorld);
  if (emisFlag < 0.5 && camP < 700.0) {
    vec3 dp = vWorld + uOriginModMobile.xyz, t = cross(upP, N);
    float side = length(t);
    vec3 e = normalize(cross(abs(upP.y) < 0.92 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0), upP));
    t = side > 0.35 ? t / side : e;
    vec3 b = normalize(cross(N, t));
    vec2 uv = vec2(dot(dp, t), dot(dp, b));
    float lum = dot(baseCol, vec3(0.30, 0.59, 0.11)), green = step(max(baseCol.r, baseCol.b) * 1.12, baseCol.g) * step(baseCol.b, baseCol.g * 0.5) * step(lum, 0.45);
    float fine = 1.0 - smoothstep(12.0, 45.0, camP);
    vec3 calm = vec3(0.5, 0.0, 0.0), big = tNoise(uv * 0.41), mid = camP < 160.0 ? tNoise(uv * 2.7) : calm, tiny = fine > 0.0 ? tNoise(uv * 31.0) : calm;
    if (green > 0.5) {
      // Hedges and lawns
      vec3 leaf = tNoise(uv * 19.0);
      albedo = mix(vec3(lum) * vec3(0.92, 1.12, 0.52), baseCol, 0.55) * (0.62 + 0.50 * leaf.x + 0.22 * mid.x);
      face = normalize(N - (t * leaf.y + b * leaf.z) * 0.22 * fine);
      pRough = 0.8;
    } else {
      albedo = mix(vec3(lum), baseCol, 0.86) * (0.84 + 0.14 * big.x + 0.10 * mid.x + 0.08 * (tiny.x - 0.5) * fine);
      float run = camP < 200.0 ? tNoise(vec2(uv.x * 6.0, uv.y * 0.35)).x * 0.6 + mid.x * 0.4 : 0.5;
      if (side > 0.6) albedo *= 1.0 - 0.22 * smoothstep(0.55, 0.85, run);
      else if (dot(N, upP) > 0.6) albedo = mix(albedo, vec3(0.22, 0.205, 0.18), 0.16 + 0.16 * big.x);
      vec2 pv = max(fwidth(vec2(dot(vWorld, t), dot(vWorld, b))), vec2(1e-4)), slope = vec2(0.0);
      if (emisFlag > 0.013 && emisFlag < 0.015) {
        // Trodden earth: clods, pebbles, damp hollows, straw
        vec3 lie = tNoise(uv * 0.23 + 5.0), clod = tNoise(uv * 7.0), grit = tNoise(uv * 19.0);
        vec2 cell = floor(uv * 9.0), o = fract(uv * 9.0) - 0.5 - 0.5 * (vec2(tHash(cell), tHash(cell + 3.0)) - 0.5);
        float size = 0.10 + 0.22 * tHash(cell + 6.0), stone = step(0.80, tHash(cell + 11.0)) * smoothstep(size, size * 0.75, length(o * vec2(1.0, 1.3))) * fine;
        float turn = 6.28 * tHash(cell + 17.0);
        vec2 l = vec2(o.x * cos(turn) + o.y * sin(turn), o.y * cos(turn) - o.x * sin(turn));
        float straw = step(0.72, tHash(cell + 29.0)) * step(abs(l.y), 0.035) * step(abs(l.x), 0.42) * fine * smoothstep(0.45, 0.6, lie.x);
        albedo *= (0.62 + 0.30 * lie.x + 0.22 * mid.x) * (1.0 + 0.40 * (clod.x - 0.5) * fine + 0.35 * (grit.x - 0.5) * fine);
        albedo = mix(albedo, vec3(0.30, 0.28, 0.25) * (0.7 + 0.6 * tHash(cell + 41.0)), stone);
        albedo = mix(albedo, vec3(0.52, 0.42, 0.20), straw * 0.8);
        slope = -(clod.yz * 0.35 + grit.yz * 0.25) + stone * o / size * 1.2;
        pRough = 0.85;
      } else if (emisFlag > 0.0123 && emisFlag < 0.013) {
        // Broken stone of a railway: each piece has its shade and its slant
        float near_ = 1.0 - smoothstep(14.0, 60.0, camP);
        vec3 lump = tNoise(uv * 5.0), shade = tNoise(uv * 13.0);
        albedo *= 0.72 + 0.30 * big.x + 0.55 * (shade.x - 0.5) * (1.0 - smoothstep(60.0, 200.0, camP));
        if (near_ > 0.0) {
          vec2 q = uv * 17.0, c0 = floor(q);
          float d1 = 9.0, d2 = 9.0;
          vec2 who = c0;
          for (int j = -1; j < 2; j++) {
            for (int i = -1; i < 2; i++) {
              vec2 c = c0 + vec2(float(i), float(j)), o = c + 0.15 + 0.7 * vec2(tHash(c), tHash(c + 19.0)) - q;
              float dd = dot(o, o);
              if (dd < d1) { d2 = d1; d1 = dd; who = c; } else if (dd < d2) { d2 = dd; }
            }
          }
          float gap = smoothstep(0.02, 0.22, sqrt(d2) - sqrt(d1));
          float h1 = tHash(who + 5.0), h2 = tHash(who + 23.0), h3 = tHash(who + 47.0);
          vec3 one = albedo * (0.62 + 0.95 * h1) * mix(vec3(1.06, 0.98, 0.88), vec3(0.93, 0.99, 1.06), h2);
          albedo = mix(albedo, mix(albedo * 0.22, one, gap), near_);
          slope = (vec2(h2, h3) - 0.5) * 2.4 * near_;
        }
        // Rust and oil in the middle and beside the rails
        albedo = mix(albedo, albedo * vec3(0.92, 0.72, 0.56), 0.5 * smoothstep(0.35, 0.75, lump.x));
        pRough = 0.8;
      } else if (emisFlag > 0.001 && emisFlag < 0.0123 && dot(N, upP) > 0.6) {
        // Paving of quays, along their own axes
        bool strolled = emisFlag > 0.007;
        float turn = (emisFlag - (strolled ? 0.008 : 0.002)) * 392.699, ct = cos(turn), st = sin(turn);
        vec2 r2 = vec2(dot(dp, e), dot(dp, cross(upP, e))), at = vec2(r2.x * ct + r2.y * st, r2.y * ct - r2.x * st);
        vec2 pq = max(fwidth(vec2(dot(vWorld, e) * ct + dot(vWorld, cross(upP, e)) * st, dot(vWorld, cross(upP, e)) * ct - dot(vWorld, e) * st)), vec2(1e-4)), s2 = vec2(0.0);
        vec3 worn = tNoise(at * 0.09 + 3.0), patch_ = tNoise(at * 0.7 + 11.0);
        if (strolled) {
          // Pavers in running bond between bands of darker stone
          vec4 k = laid(at, vec2(0.60, 0.30), 0.007, 0.5, 0.008, pq, s2);
          vec4 w = laid(at, vec2(6.0, 6.0), 0.62, 0.0, 0.01, pq, slope);
          vec4 k2 = laid(at, vec2(0.31, 0.31), 0.007, 0.0, 0.008, pq, slope);
          vec3 plain_ = albedo * (0.66 + 0.30 * k.y) * mix(vec3(1.0), vec3(1.05, 0.96, 0.87), k.w);
          plain_ = mix(plain_ * 0.45, plain_, k.x);
          vec3 band = albedo * vec3(0.50, 0.47, 0.45) * (0.85 + 0.3 * k2.y);
          band = mix(band * 0.5, band, k2.x);
          albedo = mix(band, plain_, w.x) * (0.84 + 0.24 * worn.x);
          slope = mix(slope, s2, w.x);
        } else {
          // Concrete cast in bays of five metres, with tar in the joints, stains and the tracks of tyres
          vec4 k = laid(at, vec2(5.0, 5.0), 0.035, 0.0, 0.02, pq, slope);
          float track = smoothstep(0.62, 0.86, tNoise(vec2(at.x * 1.9, at.y * 0.045)).x) * smoothstep(0.35, 0.65, worn.x);
          float across = smoothstep(0.68, 0.90, tNoise(vec2(at.x * 0.05 + 40.0, at.y * 1.7)).x) * smoothstep(0.65, 0.35, worn.x);
          vec2 cell = floor(at / 3.7), o = at - (cell + 0.25 + 0.5 * vec2(tHash(cell), tHash(cell + 9.0))) * 3.7;
          float oil = step(0.78, tHash(cell + 21.0)) * smoothstep(1.0, 0.15, length(o) / (0.28 + 0.75 * tHash(cell + 5.0)) + 0.8 * (patch_.x - 0.5));
          float vein = abs(tNoise(at * 0.33 + 0.35 * patch_.yz + 60.0).x - 0.5), crack = (1.0 - smoothstep(0.004, 0.011, vein)) * smoothstep(0.55, 0.70, worn.x) * fine;
          albedo *= (0.76 + 0.20 * k.y) * (0.74 + 0.32 * worn.x + 0.16 * patch_.x) * (1.0 - 0.30 * max(track, across));
          albedo = mix(albedo, albedo * vec3(0.34, 0.32, 0.31), 0.75 * oil);
          albedo = mix(vec3(0.050, 0.048, 0.046), albedo, k.x * (1.0 - 0.6 * crack));
          albedo *= 0.90 + 0.22 * (tiny.x - 0.5) * fine + 0.08;
        }
        t = e * ct + cross(upP, e) * st; b = cross(upP, t);
      }
      if (emisFlag > 0.015 && emisFlag < 0.044 && camP < 260.0) {
        // Built of something: bricks, blocks of stone, boards
        vec2 at = dot(b, upP) < 0.0 ? -uv : uv;
        bool brick = emisFlag < 0.025, block = emisFlag < 0.035;
        vec4 k = brick ? laid(at, vec2(0.225, 0.075), 0.010, 0.5, 0.006, pv, slope) : block ? laid(at, vec2(0.78, 0.36), 0.009, 0.5, 0.012, pv, slope) : laid(at, vec2(0.145, 40.0), 0.007, 0.0, 0.008, pv, slope);
        vec3 one = albedo * (brick ? 0.74 + 0.46 * k.y : block ? 0.88 + 0.22 * k.y : 0.80 + 0.36 * k.y);
        if (brick) one = mix(one, one * vec3(0.72, 0.68, 0.72), step(0.86, k.w));
        albedo = mix(brick ? mix(vec3(0.30, 0.28, 0.25), albedo, 0.35) : albedo * 0.50, one, k.x);
      }
      // Where paint has come off
      float chip = smoothstep(0.80, 0.84, mid.x * 0.6 + tiny.x * 0.25 + big.x * 0.25);
      float tinted = smoothstep(0.10, 0.35, max(baseCol.r, max(baseCol.g, baseCol.b)) - min(baseCol.r, min(baseCol.g, baseCol.b)));
      albedo = mix(albedo, mix(albedo * 0.80, vec3(0.20, 0.13, 0.09), 0.75 * tinted), chip * 0.55 * fine);
      face = normalize(N - (t * mid.y + b * mid.z) * 0.010 - (t * tiny.y + b * tiny.z) * 0.012 * fine + (t * slope.x + b * slope.y) * 0.45 * fine);
      // Rubbed smooth here, chalky there
      pRough = 0.34 + 0.34 * mid.x + 0.20 * (1.0 - tinted) * big.x;
    }
    if (emisFlag > 0.044 && emisFlag < 0.05 && dot(N, upP) > 0.6) {
      // Water over tiles: the net of light on the floor, ripples on top
      float time = uPlanetUpTime.w;
      vec3 w1 = tNoise(uv * 1.3 + time * vec2(0.35, 0.22)), w2 = tNoise(uv * 3.1 - time * vec2(0.30, 0.47));
      vec2 tilt = (w1.yz * 0.030 + w2.yz * 0.022) * (1.0 - smoothstep(20.0, 160.0, camP));
      vec3 sink = refract(-V, normalize(N - t * tilt.x - b * tilt.y), 0.75);
      vec2 floor_ = uv + vec2(dot(sink, t), dot(sink, b)) * 1.35 / max(-dot(sink, N), 0.3), s2 = vec2(0.0);
      vec2 pf = max(fwidth(vec2(dot(vWorld, t), dot(vWorld, b))), vec2(1e-4)) * 1.4;
      vec4 k = laid(floor_, vec2(0.24, 0.24), 0.012, 0.0, 0.004, pf, s2);
      float n1 = tNoise(floor_ * 1.9 + time * vec2(0.23, 0.31)).x, n2 = tNoise(floor_ * 2.3 - time * vec2(0.33, 0.19) + 7.0).x;
      float net = pow(1.0 - abs(n1 - n2), 9.0) * (1.0 - smoothstep(30.0, 120.0, camP));
      albedo = baseCol * (0.90 + 0.16 * k.y) * mix(0.80, 1.0, k.x) + baseCol * net * 0.75;
      face = normalize(N - t * tilt.x * 2.0 - b * tilt.y * 2.0);
      pRough = 0.05; pShine = 0.03;
    }
    // Panes: blue and flat in the plain look
    float pane = step(baseCol.r * 1.5, baseCol.b) * step(baseCol.g, baseCol.b) * step(lum, 0.42) * step(0.6, side);
    if (pane > 0.5) { albedo = vec3(0.030, 0.036, 0.040) + 0.10 * baseCol * tHash(floor(uv * vec2(0.6, 0.4))); pShine = 0.09; pRough = 0.06; face = normalize(N + t * (tHash(floor(uv * 0.7)) - 0.5) * 0.02); }
    vec3 R = reflect(-V, face);
    float F = pShine + (1.0 - pRough) * pow(1.0 - max(dot(face, V), 0.0), 5.0);
    if (camP < 220.0 && F > 0.05) pMirror = aroundTown(R, upP, sunDir, vAmbSky, vSunLit, pRough, 3.0) * F * smoothstep(0.05, 0.11, F) * (1.0 - smoothstep(150.0, 220.0, camP));
  }
"#;

/// The room of a bus or train seen through its windows from the street.
pub const SEATS_GLSL: &str = r#"
// `p` on the pane and `r` into the room, in metres of the vehicle; `low`: height of its floor
vec3 seatsBehind(vec3 p, vec3 r, float low, float seed, vec3 day, float night, out vec3 lamp) {
  float m = r.x < 0.0 ? 1.0 : -1.0, top_ = low + 1.98;
  float tx = (-m * 1.12 - p.x) / r.x, ty = ((r.y > 0.0 ? top_ : low) - p.y) / (abs(r.y) < 1e-4 ? 1e-4 : r.y), t = min(tx, ty);
  vec3 q = p + r * t, c;
  lamp = vec3(0.0);
  vec3 sky = vec3(0.0);
  if (t == ty) {
    c = r.y > 0.0 ? vec3(0.70) : vec3(0.30, 0.31, 0.33);
    if (r.y > 0.0) lamp = vec3(2.6, 2.3, 1.8) * smoothstep(0.12, 0.08, abs(abs(q.x) - 0.75));
  } else {
    float post = step(0.07, abs(fract(q.z / 1.45) - 0.5) * -1.45 + 0.725);
    c = vec3(0.62, 0.61, 0.57);
    // Out again on the other side
    sky = day * 0.55 * step(low + 0.92, q.y) * step(q.y, low + 1.84) * post;
  }
  float lit = 1.0 / (1.0 + 0.5 * abs(q.y - top_));
  for (int k = 0; k < 2; k++) {
    float x = (k == 0 ? 0.70 : -0.70) * m, s = (x - p.x) / r.x;
    if (s >= t || s < 0.0) continue;
    vec3 f = p + r * s;
    float row = f.z / 0.95 + 0.05, id = floor(row), z = fract(row) * 0.95, y = f.y - low;
    float h = tHash(vec2(id, float(k) + seed * 31.0));
    float seat = max(step(z, 0.11) * step(y, 1.06), step(z, 0.55) * step(0.28, y) * step(y, 0.44));
    vec2 b = vec2(z - 0.24, y);
    float head = step(length((b - vec2(0.02, 1.13)) * vec2(1.1, 0.9)), 0.105), body = step(abs(b.x), 0.15 - 0.10 * smoothstep(0.80, 0.99, y)) * step(0.44, y) * step(y, 0.99);
    if (h > 0.45 && head + body > 0.5) {
      c = head > 0.5 ? (y > 1.17 ? vec3(0.06, 0.045, 0.035) : mix(vec3(0.42, 0.26, 0.18), vec3(0.62, 0.43, 0.32), fract(h * 17.0))) : 0.20 + 0.16 * cos(6.28 * (fract(h * 29.0) + vec3(0.0, 0.3, 0.6)));
    } else if (seat > 0.5) c = vec3(0.09, 0.16, 0.26);
    else continue;
    sky = vec3(0.0); lamp = vec3(0.0); q = f;
    lit = 1.0 / (1.0 + 0.6 * abs(f.y - top_));
    break;
  }
  lamp = (lamp + c * vec3(1.0, 0.90, 0.74) * lit * 0.95) * mix(0.07, 1.0, night);
  return c * day * 0.22 * lit + sky;
}
"#;

/// Pictures on the walls inside, in `building_fs`: hills under a sky, quiet fields of colour, prints on white.
pub const PICTURE_GLSL: &str = r#"
      if (toldM > 0.01) {
        // One picture to a frame. Across: `g.x`, up: `g.y`; `p` has the true proportions
        float id = floor(vMatAo.y) - 1.0, var_ = floor(id / 30.0), kind = floor((id - var_ * 30.0) / 3.0), shape = id - var_ * 30.0 - kind * 3.0;
        float asp = shape < 0.5 ? 1.45 : shape < 1.5 ? 0.70 : 1.75, h = tHash(vec2(var_, kind + 3.0)), h2 = tHash(vec2(kind + 7.0, var_));
        vec2 g = vec2(fract(vMatAo.y), clamp((toldM - 0.02) / 0.40, 0.0, 1.0)), p = vec2((g.x - 0.5) * asp, g.y - 0.5);
        vec3 dab = tNoise(p * vec2(26.0, 34.0) + var_ * 9.0);
        vec3 warm_ = mix(vec3(0.55, 0.26, 0.10), vec3(0.62, 0.42, 0.14), h), cool = mix(vec3(0.07, 0.17, 0.24), vec3(0.09, 0.20, 0.15), h2);
        // Paper with a margin for prints and photographs
        bool print_ = kind > 2.5 && kind < 3.5 || kind > 5.5;
        vec2 rim = vec2(asp * 0.5, 0.5) - abs(p);
        float inside = print_ ? smoothstep(0.075, 0.078, min(rim.x, rim.y)) : 1.0;
        vec3 paper = vec3(0.70, 0.67, 0.60), c = paper;
        vec2 pc = vec2(p.x * 0.90 + p.y * 1.1, p.y * 2.3 - p.x * 0.38) + var_ * 5.0;
        float puff = 0.52 * tNoise(pc * 3.1).x + 0.30 * tNoise(pc.yx * 6.7 + 3.0).x + 0.18 * tNoise(pc * 14.3 + 8.0).x;
        if (kind < 0.5) {
          // Hills behind hills, a stream of light on the plain
          float hz = 0.12 + 0.10 * h;
          c = mix(mix(vec3(0.68, 0.56, 0.38), vec3(0.58, 0.44, 0.40), h2), vec3(0.24, 0.36, 0.50), smoothstep(hz - 0.05, 0.5, p.y));
          c = mix(c, vec3(0.72, 0.66, 0.56), 0.75 * smoothstep(0.48, 0.66, puff) * smoothstep(hz, hz + 0.15, p.y));
          for (float i = 0.0; i < 4.0; i += 1.0) {
            float ridge = hz - 0.13 * i + (0.20 - 0.03 * i) * (tNoise(vec2(p.x * (1.7 + i) + var_ * 7.0 + i * 13.0, i)).x - 0.35);
            vec3 land = mix(vec3(0.28, 0.36, 0.42), mix(vec3(0.10, 0.17, 0.06), vec3(0.32, 0.25, 0.08), h), i / 3.0) * (0.66 + 0.30 * dab.x + 0.45 * smoothstep(-0.12, 0.0, p.y - ridge));
            c = mix(c, land, smoothstep(-0.004, 0.004, ridge - p.y));
          }
          // Trees in front
          float crown = length((p - vec2((h - 0.5) * asp * 0.7, -0.20)) * vec2(1.25, 1.0)) - 0.15 - 0.05 * (tNoise(p * 14.0).x - 0.5);
          c = mix(c, vec3(0.12, 0.08, 0.05), step(abs(p.x - (h - 0.5) * asp * 0.7), 0.012) * step(p.y, -0.24) * step(-0.44, p.y));
          c = mix(c, mix(vec3(0.05, 0.10, 0.03), vec3(0.24, 0.28, 0.07), smoothstep(0.35, 0.7, dab.x + p.y + 0.15)), smoothstep(0.006, -0.006, crown));
        } else if (kind < 1.5) {
          // A sail on the sea
          float hz = -0.02 + 0.10 * h;
          c = mix(vec3(0.72, 0.60, 0.44), vec3(0.20, 0.36, 0.52), smoothstep(hz, 0.5, p.y));
          c = mix(c, vec3(0.74, 0.70, 0.64), 0.8 * smoothstep(0.47, 0.66, puff) * step(hz, p.y));
          float swell = tNoise(vec2(p.x * 9.0, (p.y - hz) * 46.0 / (0.25 + hz - min(p.y, hz)))).x;
          c = mix(c, mix(vec3(0.05, 0.20, 0.27), vec3(0.30, 0.46, 0.48), smoothstep(0.40, 0.85, swell)), step(p.y, hz));
          vec2 b = p - vec2((h2 - 0.5) * asp * 0.5, hz - 0.06);
          c = mix(c, vec3(0.13, 0.06, 0.03), step(abs(b.x), 0.10 + b.y * 0.6) * step(-0.025, b.y) * step(b.y, 0.012));
          c = mix(c, vec3(0.78, 0.74, 0.66), step(0.02, b.y) * step(b.x, -0.004) * step(-0.105 * (1.0 - (b.y - 0.02) / 0.24), b.x) * step(b.y, 0.26));
          c = mix(c, warm_, step(0.03, b.y) * step(0.004, b.x) * step(b.x, 0.080 * (1.0 - (b.y - 0.03) / 0.19)) * step(b.y, 0.22));
        } else if (kind < 2.5) {
          // Fields of colour between dark lines
          vec2 cut = vec2(asp * (h * 0.36 - 0.18), 0.08 + 0.22 * h2), cut2 = vec2(asp * 0.30, -0.26);
          vec3 c1 = h < 0.4 ? vec3(0.50, 0.07, 0.04) : h < 0.7 ? vec3(0.16, 0.24, 0.14) : vec3(0.06, 0.16, 0.24), c2 = h < 0.4 ? vec3(0.04, 0.09, 0.28) : h < 0.7 ? vec3(0.52, 0.30, 0.10) : vec3(0.58, 0.24, 0.16);
          c = mix(vec3(0.70, 0.67, 0.58), vec3(0.58, 0.50, 0.38), step(0.55, h2));
          c = p.x < cut.x && p.y > cut.y ? mix(c1, warm_, h2 * 0.5) : c;
          c = p.x > cut2.x && p.y < cut2.y ? mix(vec3(0.62, 0.42, 0.05), cool, h) : c;
          c = p.x < cut.x && p.y < cut2.y ? c2 : c;
          float line = min(min(abs(p.x - cut.x), abs(p.y - cut.y)), min(abs(p.x - cut2.x) + step(cut.y, p.y), abs(p.y - cut2.y)));
          c = mix(vec3(0.03), c, smoothstep(0.008, 0.011, line));
        } else if (kind < 3.5) {
          // A twig out of a herbal
          float bend = 0.10 * sin(p.y * 3.2 + h * 6.0), x = p.x - bend, t = (p.y + 0.36) / 0.70;
          float stem = step(abs(x), 0.0045) * step(0.0, t) * step(t, 1.0), n = 6.0 + floor(4.0 * h2), row = floor(t * n), lf = fract(t * n);
          float long_ = (0.16 + 0.08 * h) * (1.0 - 0.55 * row / n), u = abs(x) / long_, mid = 0.25 + 0.50 * u;
          float blade = step(u, 1.0) * step(0.0, t) * step(t, 1.0) * smoothstep(0.02, -0.02, abs(lf - mid) - 0.30 * sin(3.1416 * clamp(pow(u, 0.75), 0.0, 1.0)));
          vec3 leaf = mix(mix(vec3(0.10, 0.18, 0.07), vec3(0.26, 0.26, 0.09), h), vec3(0.38, 0.13, 0.07), step(0.72, h2)) * (0.75 + 0.5 * dab.x);
          leaf = mix(leaf, leaf * 1.7, step(abs(lf - mid), 0.025));
          c = mix(paper, leaf, max(blade, stem));
          c = mix(c, vec3(0.25), step(abs(p.y + 0.395), 0.004) * step(abs(p.x), 0.09) * step(0.3, tHash(floor(p.xx * 170.0))));
        } else if (kind < 4.5) {
          // Flowers in a jug on a table
          c = mix(mix(cool, warm_ * 0.6, h) * 0.8, mix(cool, warm_, h) * 1.3, tNoise(p * 2.6 + var_).x);
          c = mix(c, mix(vec3(0.42, 0.32, 0.20), vec3(0.60, 0.56, 0.48), h2) * (0.8 + 0.3 * dab.y + 0.3 * dab.x), step(p.y, -0.24));
          float belly = 0.085 + 0.030 * sin((p.y + 0.36) * 14.0);
          c = mix(c, mix(vec3(0.10, 0.20, 0.32), vec3(0.62, 0.58, 0.50), h) * (1.15 - 5.0 * abs(p.x + 0.03)), step(abs(p.x), belly) * step(-0.36, p.y) * step(p.y, -0.10));
          for (float i = 0.0; i < 11.0; i += 1.0) {
            float a = i * 2.4 + h * 6.0, r = 0.058 * sqrt(i + 0.6);
            vec2 f = p - vec2(cos(a) * r * 1.15, 0.10 + sin(a) * r);
            float w = atan(f.y, f.x), d = length(f), s = 0.050 + 0.022 * tHash(vec2(i, var_));
            c = mix(c, vec3(0.07, 0.14, 0.04) * (0.7 + dab.x), step(d, s * 1.35) * step(0.45, tNoise(f * 30.0 + i).x));
            vec3 petal = i < 4.0 ? vec3(0.70, 0.62, 0.52) : mix(vec3(0.62, 0.10, 0.09), vec3(0.70, 0.36, 0.08), tHash(vec2(i, h)));
            c = mix(c, petal * (0.55 + 0.6 * d / s) * (0.8 + 0.4 * dab.x), smoothstep(0.0, -0.004, d - s * (0.86 + 0.16 * cos(w * 6.0 + i))));
            c = mix(c, vec3(0.30, 0.16, 0.03), step(d, s * 0.24));
          }
        } else if (kind < 5.5) {
          // A poster: the sun behind towers, a name below
          vec3 ink = h < 0.35 ? vec3(0.04, 0.10, 0.20) : h < 0.7 ? vec3(0.20, 0.05, 0.10) : vec3(0.03, 0.15, 0.14), sky = h2 < 0.5 ? vec3(0.72, 0.42, 0.15) : vec3(0.20, 0.46, 0.50);
          c = mix(sky, sky * 0.45 + ink * 0.4, step(0.5, fract(atan(p.y + 0.06, p.x) * 3.8197)) * 0.45);
          c = mix(c, vec3(0.80, 0.70, 0.46), step(length(p - vec2(0.0, 0.08)), 0.21));
          for (float i = 0.0; i < 2.0; i += 1.0) {
            float n = floor(p.x * (9.0 + 4.0 * i) + 31.0 * i), top = -0.10 - 0.10 * i + 0.30 * tHash(vec2(n, var_ + i)) * (1.0 - 0.8 * abs(p.x) / asp);
            vec2 w = fract(vec2(p.x * (9.0 + 4.0 * i) * 4.0, p.y * 30.0));
            vec3 wall = mix(ink * 2.2 + sky * 0.15, ink, i);
            c = mix(c, mix(wall, vec3(0.80, 0.66, 0.34), step(0.4, w.x) * step(0.5, w.y) * step(0.72, tHash(floor(vec2(p.x * (9.0 + 4.0 * i) * 4.0, p.y * 30.0)) + i))), step(p.y, top));
          }
          c = mix(c, ink, step(p.y, -0.26));
          vec2 l = vec2((p.x / (asp * 0.40) + 1.0) * 0.5 * 7.0, (p.y + 0.385) / 0.075), k = fract(l);
          float s1 = tHash(vec2(floor(l.x), var_)), s2 = tHash(vec2(var_, floor(l.x) + 5.0));
          float glyph = max(step(abs(k.x - 0.24), 0.11), step(k.x, 0.82) * step(abs(l.y - (s1 < 0.5 ? 0.88 : 0.48)), 0.12));
          glyph = max(glyph, max(step(abs(k.x - 0.72), 0.11) * step(s2 < 0.6 ? 0.0 : 0.45, l.y), step(k.x, 0.82) * step(l.y, 0.24) * step(0.4, s2)));
          c = mix(c, vec3(0.78, 0.72, 0.58), glyph * step(0.0, l.x) * step(l.x, 7.0) * step(0.0, l.y) * step(l.y, 1.0));
          c = mix(c, vec3(0.60, 0.54, 0.42), step(abs(p.y + 0.435), 0.007) * step(abs(p.x), asp * 0.30) * step(0.35, tHash(floor(p.xx * 90.0))));
        } else if (kind < 6.5) {
          // Arches and discs, cut out of coloured paper
          c = paper;
          vec2 a = p - vec2(-0.10, -0.24);
          float r = length(vec2(a.x, max(a.y, 0.0)));
          float band = floor(r / 0.062);
          if (r < 0.31 && a.y > -0.12) c = band < 1.0 ? warm_ : band < 2.0 ? vec3(0.66, 0.48, 0.34) : band < 3.0 ? cool * 1.3 : band < 4.0 ? vec3(0.52, 0.16, 0.08) : vec3(0.60, 0.44, 0.14);
          c = mix(c, h < 0.5 ? vec3(0.58, 0.22, 0.09) : vec3(0.62, 0.42, 0.10), step(length(p - vec2(0.17, 0.24)), 0.105));
          c = mix(c, vec3(0.08), step(abs(length(p - vec2(-0.12, 0.23)) - 0.07), 0.003));
          c *= 0.93 + 0.10 * tNoise(p * 90.0).x;
        } else {
          // A photograph of mountains above a lake, without colour
          float lake = -0.16, y = p.y < lake ? 2.0 * lake - p.y : p.y, v = mix(0.62, 0.30, smoothstep(-0.1, 0.5, y));
          for (float i = 0.0; i < 3.0; i += 1.0) {
            float ridge = 0.22 - 0.13 * i + (0.34 - 0.08 * i) * (tNoise(vec2(p.x * (2.2 + i) + var_ * 5.0 + i * 9.0, 2.0)).x - 0.5) + 0.05 * tNoise(vec2(p.x * 17.0 + i, 5.0)).x;
            float rock = tNoise(vec2(p.x * 13.0 + y * 9.0, y * 26.0)).x, snow = smoothstep(0.42, 0.58, rock + (y - ridge) * 1.1 + 0.20 - 0.18 * i);
            v = mix(v, mix(0.22 - 0.075 * i, 0.70 - 0.22 * i, snow), smoothstep(-0.003, 0.003, ridge - y));
          }
          if (p.y < lake) v = v * 0.62 + 0.03 * sin(p.y * 420.0 + 6.0 * dab.x);
          c = vec3(1.0, 0.97, 0.92) * v;
        }
        if (!print_ && kind < 4.6) c *= 0.84 + 0.26 * tNoise(p * vec2(70.0, 110.0)).x + 0.08 * (dab.y);
        albedo = mix(paper, c, inside) * 0.88;
        glossMask = 0.3;
      } else {
      vec2 at = vec2(fract(q.x / 1.3), fract(vLocal.y / 1.1)), id = vec2(floor(q.x / 1.3), floor(vLocal.y / 3.0));
      float h = bHash(id + 2.1), k = bHash(id + 8.4), g = tNoise(q * 60.0).x;
      vec3 a = mix(vec3(0.42, 0.37, 0.30), 0.40 + 0.24 * cos(6.2832 * (h + vec3(0.0, 0.10, 0.26))), 0.7);
      vec3 b = mix(vec3(0.20, 0.23, 0.26), 0.30 + 0.20 * cos(6.2832 * (k + vec3(0.1, 0.24, 0.40))), 0.7);
      if (k < 0.45) {
        float far = 0.52 + 0.16 * (tNoise(vec2(at.x * 3.0 + h * 30.0, 1.0)).x - 0.5), low = 0.30 + 0.24 * (tNoise(vec2(at.x * 4.5 + h * 70.0, 7.0)).x - 0.5);
        vec3 sky = mix(vec3(0.62, 0.55, 0.45), vec3(0.34, 0.44, 0.54), smoothstep(far, 1.0, at.y));
        albedo = at.y > far ? sky : at.y > low ? mix(b, sky, 0.45) : a * 0.55;
      } else if (k < 0.75) {
        albedo = mix(a, b, smoothstep(0.02, 0.0, abs(at.y - 0.55) - 0.22 - 0.02 * g)) * (0.85 + 0.2 * tNoise(q * 7.0).x);
      } else {
        float leaf = length((at - vec2(0.5, 0.52)) * vec2(1.5, 1.0) + 0.10 * (tNoise(q * 6.0).yz - 0.5));
        albedo = mix(b * 0.8, vec3(0.72, 0.70, 0.64), smoothstep(0.24, 0.26, leaf));
      }
      albedo *= 0.92 + 0.10 * g;
      }
"#;

/// Goes into `earth_fs` where towns have lawns: mown grass, clover and worn patches.
pub const LAWN_GLSL: &str = r#"
      // Nobody lays slabs on a steep bank: grass, or bare earth where it is dry
      float tilt = vBiome.y - 0.215, rise = max(fwidth(vBiome.y) / max(pxM, 1e-4), 0.004), inB = tilt / rise;
      bank = uCity.x * mix(smoothstep(-0.02, 0.02, tilt), smoothstep(-pxM, pxM, inB), 1.0 - smoothstep(30.0, 90.0, dist));
      float stony = smoothstep(0.80, 0.90, urbanPlanetary) * (1.0 - bank), dryB = bank * smoothstep(-0.05, -0.25, moist);
      nearUCol = mix(nearUCol, mix(vec3(0.120, 0.150, 0.056), vec3(0.235, 0.195, 0.135), dryB) * (0.85 + 0.30 * n16.x), bank);
      if (dist < 140.0 && stony < 1.0) {
        float nearL = 1.0 - smoothstep(60.0, 140.0, dist), blade = 1.0 - smoothstep(0.008, 0.030, pxM), clump = 1.0 - smoothstep(0.03, 0.10, pxM);
        vec3 patchy = tNoise(surfXY * 0.55), tuft = tNoise(surfXY * 5.3 + 11.0);
        float cut = blade > 0.0 ? tNoise(surfXY * vec2(61.0, 47.0) + tuft.yz * 1.3).x * 0.6 + tNoise(surfXY.yx * vec2(97.0, 83.0) + 5.0).x * 0.4 : 0.5;
        vec3 fresh = mix(vec3(0.074, 0.112, 0.034), vec3(0.128, 0.158, 0.058), clamp(tuft.x * 0.55 + patchy.x * 0.45, 0.0, 1.0));
        fresh = mix(fresh, vec3(0.185, 0.165, 0.092), smoothstep(0.60, 0.90, patchy.x) * 0.45);
        vec3 heap = clump > 0.0 ? tNoise(surfXY * 19.0 + tuft.yz * 0.8) : vec3(0.5, 0.0, 0.0);
        fresh *= mix(1.0, 0.48 + 1.04 * smoothstep(0.15, 0.85, cut), blade) * mix(1.0, 0.68 + 0.64 * heap.x, clump) * (0.80 + 0.40 * tuft.x);
        // Clover, and stalks gone dry
        fresh = mix(fresh, fresh * vec3(0.72, 0.90, 0.80), smoothstep(0.52, 0.86, tNoise(surfXY * 1.7 + 71.0).x + 0.35 * (heap.x - 0.5)));
        fresh = mix(fresh, vec3(0.25, 0.225, 0.13), 0.45 * blade * smoothstep(0.74, 0.90, cut));
        fresh = mix(fresh, vec3(0.235, 0.195, 0.135) * (0.62 + 0.45 * heap.x + 0.30 * cut), dryB * (0.55 + 0.45 * smoothstep(0.35, 0.60, tuft.x)));
        nearUCol = mix(nearUCol, fresh, nearL * (1.0 - stony));
        // Kerb stones around it
        float rim = bank * (1.0 - smoothstep(0.17 - pxM, 0.17 + pxM, inB)) * (1.0 - smoothstep(30.0, 90.0, dist));
        nearUCol = mix(nearUCol, vec3(0.36, 0.35, 0.33) * (0.75 + 0.35 * heap.x) * (0.55 + 0.45 * smoothstep(0.0, 0.05, 0.17 - inB)), rim);
        lawnW = nearL * (1.0 - stony);
      }
"#;

/// Goes into `earth_fs`: what the squares and courts of a big city are laid with, a different stone in each part.
pub const SLABS_GLSL: &str = r#"
      if (dist < 260.0) {
        vec2 warp = tNoise(surfXY / 46.0).yz * 0.5, part = floor(surfXY / 46.0 + warp);
        float kindS = tHash(part), turned = step(0.5, tHash(part + 3.7)), nearS = 1.0 - smoothstep(140.0, 260.0, dist);
        vec2 qS = turned > 0.5 ? surfXY.yx : surfXY, slopeS;
        bool setts = kindS < 0.30, plates = kindS > 0.68;
        vec4 k = laid(qS, setts ? vec2(0.125, 0.115) : plates ? vec2(0.90, 0.90) : vec2(1.20, 0.60), setts ? 0.014 : 0.008, plates ? 0.0 : 0.5, 0.008, vec2(pxM), slopeS);
        vec3 grainS = pxM < 0.05 ? tNoise(surfXY * 33.0) : vec3(0.5, 0.0, 0.0), wornS = tNoise(surfXY * 0.42);
        vec3 toneS = setts ? mix(vec3(0.225, 0.215, 0.205), vec3(0.300, 0.272, 0.240), k.y)
          : plates ? mix(vec3(0.330, 0.315, 0.290), vec3(0.300, 0.290, 0.272), k.y)
          : mix(vec3(0.285, 0.278, 0.268), vec3(0.340, 0.318, 0.290), k.y);
        // A darker course every few metres
        vec2 course = abs(fract(qS / 7.2) - 0.5);
        if (!setts) toneS = mix(toneS, vec3(0.165, 0.160, 0.156), (1.0 - smoothstep(0.040, 0.043, min(course.x, course.y))) * k.z * 0.8);
        toneS *= (0.90 + 0.20 * grainS.x) * (0.80 + 0.34 * wornS.x);
        // Spots of old chewing gum, and dirt with a little moss in the joints
        float gum = pxM < 0.03 ? smoothstep(0.045, 0.030, length(fract(surfXY * 1.3) - 0.5 + 0.35 * (vec2(tHash(floor(surfXY * 1.3)), tHash(floor(surfXY * 1.3) + 5.0)) - 0.5)) / 1.3) * step(0.72, tHash(floor(surfXY * 1.3) + 9.0)) : 0.0;
        toneS *= 1.0 - 0.35 * gum;
        vec3 jointS = mix(vec3(0.115, 0.106, 0.094), vec3(0.090, 0.105, 0.052), 0.6 * smoothstep(0.55, 0.80, wornS.x));
        paving = mix(paving, mix(jointS, toneS, k.x), nearS);
      }
"#;

/// Goes into `building_fs` before the old patterns of the shelves: every packet, bottle, garment and book by itself.
pub const GOODS_GLSL: &str = r#"
    float toldM = vMatAo.x - float(matId);
    bool laidOut = side && toldM > 0.05 && (matId == 12 || matId == 15 || matId == 24);
    if (laidOut) {
      float sort = floor(toldM * 10.0 + 0.001), t = clamp((toldM * 10.0 - sort) / 0.92, 0.0, 1.0);
      float tall = sort < 1.5 ? 0.86 : sort < 2.5 ? 0.27 : 0.08, y = t * tall;
      float pxM = camDist * 2.0 * uCamFwdFov.w / max(uProjParams.w, 1.0), one = 1.0 - smoothstep(0.012, 0.040, pxM), aa = pxM * 0.7 + 0.0008;
      float row = floor(vLocal.y / 0.30);
      vec3 behind = vec3(0.045, 0.043, 0.040);
      if (matId == 12) {
        // A kind of product fills some forty centimetres
        float g = floor(q.x / 0.42), k = tHash(vec2(g, row)), k2 = tHash(vec2(g + 17.0, row));
        float kind = floor(tHash(vec2(g + 3.0, row + 9.0)) * 5.0);
        vec3 hue = 0.5 + 0.5 * cos(6.2832 * (k + vec3(0.0, 0.33, 0.67)));
        vec3 main_ = mix(vec3(dot(hue, vec3(0.33))), hue, 0.55) * (0.28 + 0.35 * k2);
        main_ = mix(main_, vec3(0.62, 0.59, 0.53), step(0.70, k2) * 0.85);
        vec3 second = mix(vec3(0.70, 0.68, 0.62), 1.0 - hue, 0.35) * 0.8;
        float w = kind < 0.5 ? 0.082 : kind < 1.5 ? 0.074 : kind < 2.5 ? 0.135 : kind < 3.5 ? 0.092 : 0.160;
        float h = kind < 0.5 ? 0.245 : kind < 1.5 ? 0.118 : kind < 2.5 ? 0.185 + 0.05 * k : kind < 3.5 ? 0.125 : 0.200;
        float item = floor(q.x / w), lx = (fract(q.x / w) - 0.5) * w, ly = kind > 0.5 && kind < 1.5 || kind > 2.5 && kind < 3.5 ? mod(y, h + 0.004) : y;
        float half_ = w * 0.47;
        if (kind < 0.5) half_ = mix(0.036, 0.013, smoothstep(0.135, 0.185, ly));
        if (kind > 3.5) half_ *= 1.0 - 0.10 * smoothstep(0.5, 1.0, ly / h);
        // Now and then one has been taken away
        float there = step(0.07, tHash(vec2(item, row + 31.0)));
        float in_ = (1.0 - smoothstep(half_ - aa, half_ + aa, abs(lx))) * (1.0 - smoothstep(h - aa, h + aa, ly)) * there;
        float nx = clamp(lx / max(half_, 0.001), -1.0, 1.0), round_ = sqrt(max(1.0 - nx * nx, 0.0));
        bool tube = kind < 1.5 || kind > 2.5 && kind < 3.5;
        float shade = tube ? 0.42 + 0.62 * round_ : 0.94 - 0.10 * nx;
        float band = step(0.30, ly / h) * step(ly / h, kind < 0.5 ? 0.52 : 0.72);
        vec3 c = mix(main_, second, band * 0.8);
        // Lines of print, and a mark in the middle of the label
        float print_ = step(0.45, fract(ly * 95.0)) * step(0.35, tHash(vec2(floor(lx * 160.0), floor(ly * 95.0) + item))) * band * (1.0 - smoothstep(0.002, 0.006, pxM));
        c = mix(c, main_ * 0.35, print_ * 0.7);
        c = mix(c, main_, (1.0 - smoothstep(0.010, 0.012, length(vec2(lx, ly - h * 0.60)))) * band);
        if (kind < 0.5) c = mix(c, second * 0.9, step(0.222, ly));
        if (kind > 0.5 && kind < 1.5) c = mix(c, vec3(0.45, 0.46, 0.47), step(0.92, ly / h) + step(ly / h, 0.06));
        c *= shade;
        c += (tube ? smoothstep(0.16, 0.02, abs(nx + 0.38)) : 0.25 * step(2.5, kind) * smoothstep(0.5, 0.0, abs(nx + 0.2 * sin(ly * 60.0)))) * 0.16;
        albedo = mix(mix(main_, second, 0.35) * 0.55, mix(behind, c, in_), one);
        glossMask = 0.22 * in_;
      } else if (matId == 15 && sort < 1.5) {
        // On hangers, seen from the side: every garment as long as it likes
        float id = floor(q.x / 0.048), h1 = tHash(vec2(id, 3.0)), h2 = tHash(vec2(floor(id / 3.0), 8.0));
        float hem = 0.30 * tHash(vec2(floor(id / 3.0), 21.0)) + 0.05 * h1;
        if (t < hem) discard;
        vec3 hue = 0.5 + 0.5 * cos(6.2832 * (h2 + vec3(0.05, 0.38, 0.70)));
        vec3 c = mix(vec3(dot(hue, vec3(0.33))), hue, 0.38) * (0.16 + 0.42 * tHash(vec2(floor(id / 3.0), 5.0)));
        float f = fract(q.x / 0.048), fold = sin(q.x * 210.0 + t * 5.0 + h1 * 9.0) * (1.0 - t);
        albedo = c * mix(0.62, mix(0.35, 1.0, smoothstep(0.0, 0.35, f) * smoothstep(1.0, 0.75, f)) * (0.95 + 0.14 * fold), one);
        albedo *= 0.75 + 0.35 * t;
      } else if (matId == 15) {
        // Folded, one on the other
        float pile = floor(q.x / 0.29), layer = floor(y / 0.030), k = tHash(vec2(pile, row));
        float many = 3.0 + floor(5.0 * tHash(vec2(pile, row + 4.0)));
        float lx = (fract(q.x / 0.29) - 0.5) * 0.29, ly = fract(y / 0.030);
        vec3 hue = 0.5 + 0.5 * cos(6.2832 * (k + 0.07 * layer + vec3(0.05, 0.38, 0.70)));
        vec3 c = mix(vec3(dot(hue, vec3(0.33))), hue, 0.24) * (0.16 + 0.55 * tHash(vec2(layer, pile)));
        float in_ = (1.0 - smoothstep(0.128 - aa, 0.128 + aa, abs(lx) + 0.006 * tHash(vec2(layer, pile + 3.0)))) * (sort > 2.5 ? 1.0 : 1.0 - step(many, layer));
        albedo = mix(c * 0.6, mix(behind, c * (0.45 + 0.75 * sin(3.1416 * ly)), in_), one);
      } else {
        // Books: of all thicknesses and heights, some leaning into the gap
        float slot = floor(q.x / 0.17), k = tHash(vec2(slot, row)), n = 4.0 + floor(3.0 * k);
        float id = floor(fract(q.x / 0.17) * n) + slot * 8.0, f = fract(fract(q.x / 0.17) * n), h1 = tHash(vec2(id, row + 2.0)), h2 = tHash(vec2(id, row + 13.0));
        float high = sort > 2.5 ? 1.0 : 0.62 + 0.34 * h1;
        vec3 hue = 0.5 + 0.5 * cos(6.2832 * (h2 + vec3(0.0, 0.22, 0.42)));
        vec3 c = mix(vec3(dot(hue, vec3(0.33))), hue, 0.42) * (0.14 + 0.42 * tHash(vec2(id, 40.0)));
        c = mix(c, vec3(0.60, 0.56, 0.47), step(0.78, h1));
        float v = t / high;
        c = mix(c, vec3(0.62, 0.52, 0.30), 0.7 * step(abs(v - 0.80), 0.012) + 0.7 * step(abs(v - 0.16), 0.012));
        c = mix(c, vec3(0.70, 0.66, 0.56), 0.6 * step(abs(v - 0.55), 0.13) * step(0.25, f) * step(f, 0.75) * step(0.4, fract(v * 40.0)) * one);
        c *= 0.50 + 0.55 * sin(3.1416 * f);
        float in_ = step(v, 1.0) * step(0.06, tHash(vec2(id, row + 60.0)));
        albedo = mix(c * 0.72, mix(behind, c, in_), one);
      }
    } else if (toldM > 0.05 && (matId == 12 || matId == 15 || matId == 24)) {
      // From above, between the shelves
      float k = tHash(vec2(floor(q.x / 0.29), floor(vLocal.y / 0.30)));
      albedo = mix(vec3(0.16, 0.15, 0.14), vec3(0.42, 0.40, 0.36), k) * (matId == 24 ? 0.6 : 1.0);
    } else if (matId == 12) {
      // A jar, a vase, a cup of pens
      float k = tHash(floor(vLocal.xz * 1.9) + 3.0);
      albedo = k < 0.35 ? vec3(0.52, 0.50, 0.46) : k < 0.6 ? vec3(0.10, 0.17, 0.20) : k < 0.8 ? vec3(0.32, 0.12, 0.08) : vec3(0.15, 0.22, 0.12);
      glossMask = 0.45;
    } else if (matId == 15 && toldM < 0.05) {
      // Cushions and covers: one cloth, plain, striped or checked
      vec2 at = side ? q : vec2(vLocal.x, vLocal.z);
      vec2 piece = floor(at / 1.7);
      float k = tHash(piece + floor(vSeed * 50.0)), kind = tHash(piece + 5.0);
      vec3 hue = 0.5 + 0.5 * cos(6.2832 * (k + vec3(0.05, 0.36, 0.66)));
      vec3 c = mix(vec3(dot(hue, vec3(0.33))), hue, 0.38) * 0.55 + 0.05;
      float s = kind < 0.35 ? 0.0 : kind < 0.7 ? step(0.62, fract(at.x * 9.0)) : 0.5 * (step(0.5, fract(at.x * 6.0)) + step(0.5, fract(at.y * 6.0)));
      albedo = mix(c, mix(c, vec3(0.72, 0.68, 0.60), 0.65), s * microFade) * (0.90 + 0.18 * tNoise(at * 9.0).x);
    } else if (matId == 16 && toldM > 0.02) {
      // What is on the plate
      vec2 dish = floor(vLocal.xz / 0.30);
      float k = tHash(dish + 11.0), n = tNoise(vLocal.xz * 55.0).x, m = tNoise(vLocal.xz * 21.0 + 7.0).x;
      vec3 a = k < 0.3 ? vec3(0.36, 0.19, 0.08) : k < 0.6 ? vec3(0.52, 0.40, 0.20) : vec3(0.42, 0.13, 0.06);
      vec3 b = k < 0.5 ? vec3(0.14, 0.24, 0.05) : vec3(0.58, 0.50, 0.34);
      albedo = mix(a, b, smoothstep(0.52, 0.62, m)) * (0.65 + 0.6 * n);
      glossMask = 0.25;
    } else if (matId == 17 && toldM > 0.02) {
      // A curtain in folds
      float fold = toldM > 0.15 ? 0.6 * (voxelAo - 0.9) : sin(q.x * 62.0 + 1.5 * sin(q.x * 13.0)), k = fract(vSeed * 15.7);
      if (toldM > 0.15) {
        // At the windows: linen, or heavier and darker
        float kc = fract(vSeed * 91.3);
        vec3 cc = kc < 0.30 ? vec3(0.60, 0.56, 0.48) : kc < 0.48 ? vec3(0.30, 0.36, 0.38) : kc < 0.64 ? vec3(0.38, 0.17, 0.11) : kc < 0.80 ? vec3(0.17, 0.25, 0.18) : vec3(0.50, 0.38, 0.22);
        if (toldM > 0.25) cc = kc < 0.5 ? vec3(0.62, 0.61, 0.57) : kc < 0.8 ? vec3(0.42, 0.45, 0.47) : vec3(0.56, 0.50, 0.40);
        albedo = cc * (0.94 + 0.12 * tNoise(vec2(q.x * 420.0, vLocal.y * 26.0)).x);
      } else
      albedo = (k < 0.4 ? vec3(0.42, 0.55, 0.50) : k < 0.7 ? vec3(0.44, 0.52, 0.60) : vec3(0.60, 0.55, 0.46)) * (0.82 + 0.20 * fold);
    } else if (matId == 26) {
      // A woven runner with a border
      vec2 c = vec2(vLocal.x, vLocal.z);
      float hue = fract(vSeed * 17.9), pxC = camDist * 2.0 * uCamFwdFov.w / max(uProjParams.w, 1.0), seen = 1.0 - smoothstep(0.01, 0.05, pxC);
      vec3 ground = hue < 0.3 ? vec3(0.200, 0.055, 0.048) : hue < 0.55 ? vec3(0.055, 0.085, 0.145) : hue < 0.8 ? vec3(0.190, 0.175, 0.150) : vec3(0.070, 0.115, 0.085);
      vec2 g = abs(fract(c / 0.24) - 0.5);
      float lozenge = smoothstep(0.02, 0.05, abs(g.x + g.y - 0.5)), eye = smoothstep(0.10, 0.13, max(g.x, g.y));
      float edge = smoothstep(0.50, 0.505, abs(c.x)) - smoothstep(0.55, 0.555, abs(c.x));
      albedo = mix(ground * 1.15, mix(ground * 2.1 + 0.04, ground, lozenge * eye), seen);
      albedo = mix(albedo, ground * 2.4 + 0.06, edge);
      albedo *= 0.86 + 0.28 * tNoise(c * 210.0).x * (1.0 - smoothstep(0.001, 0.004, pxC)) + 0.10 * tNoise(c * 1.7).x;
    } else if (matId == 32 || matId == 33) {
      // Coloured plastic, plush
      const vec3 C[12] = vec3[12](vec3(0.018, 0.018, 0.022), vec3(0.72, 0.70, 0.66), vec3(0.52, 0.030, 0.028), vec3(0.72, 0.20, 0.025), vec3(0.76, 0.50, 0.04), vec3(0.08, 0.34, 0.09),
                                  vec3(0.03, 0.34, 0.36), vec3(0.03, 0.14, 0.48), vec3(0.025, 0.045, 0.16), vec3(0.20, 0.06, 0.38), vec3(0.70, 0.18, 0.34), vec3(0.34, 0.19, 0.09));
      albedo = C[clamp(int((toldM - 0.01) / 0.035 + 0.5), 0, 11)];
      if (matId == 33) albedo = mix(albedo, vec3(dot(albedo, vec3(0.33))), 0.25) * (0.70 + 0.30 * tNoise(vLocal.xz * 95.0 + vLocal.y * vec2(31.0, 57.0)).x + 0.30 * tNoise(vLocal.yx * 110.0 + vLocal.z * vec2(43.0, 29.0)).x) + 0.02;
    } else if (matId == 34) {
      // Fruit: no two of a kind are quite alike
      const vec3 F[8] = vec3[8](vec3(0.42, 0.035, 0.025), vec3(0.78, 0.27, 0.02), vec3(0.27, 0.42, 0.06), vec3(0.80, 0.58, 0.05), vec3(0.10, 0.025, 0.10), vec3(0.60, 0.05, 0.02), vec3(0.36, 0.24, 0.12), vec3(0.16, 0.34, 0.07));
      int k = clamp(int((toldM - 0.01) / 0.035 + 0.5), 0, 7);
      vec3 wide = tNoise(vLocal.xz * 9.0 + vLocal.y * 7.0), fine = tNoise((vLocal.xz + vLocal.yy) * 160.0);
      albedo = F[k] * (0.72 + 0.56 * wide.x);
      if (k == 0) albedo = mix(albedo, vec3(0.50, 0.34, 0.06), 0.6 * smoothstep(0.52, 0.75, tNoise(vLocal.xz * 21.0 + 3.0).x));
      if (k == 6 || k == 7) albedo *= 0.55 + 0.9 * tNoise(vLocal.xz * 47.0 + vLocal.y * 60.0).x;
      albedo *= 0.88 + 0.24 * fine.x;
      glossMask = k == 6 || k == 7 ? 0.05 : 0.35;
    } else if (matId == 30 && toldM > 0.01) {
      // A game, or its name above it. Across: `g.x`, up: `g.y`
      float id = floor(vMatAo.y), tm = uPlanetUpTime.w;
      vec2 g = vec2(fract(vMatAo.y), clamp((toldM - 0.02) / 0.40, 0.0, 1.0));
      bool sign_ = id > 15.5;
      id = mod(id, 16.0);
      vec3 hue = 0.5 + 0.5 * cos(6.2832 * (id * 0.137 + vec3(0.0, 0.33, 0.67)));
      vec3 other = 0.5 + 0.5 * cos(6.2832 * (id * 0.137 + 0.45 + vec3(0.0, 0.33, 0.67)));
      albedo = vec3(0.02);
      if (sign_) {
        // Fat letters with an outline, over rays
        float n = 4.0 + floor(3.0 * tHash(vec2(id, 1.0))), a = atan(g.y - 0.5, (g.x - 0.5) * 3.5);
        vec3 back = mix(hue * 0.22, hue * 0.60, step(0.5, fract(a * 2.5)));
        vec2 l = vec2((g.x - 0.10) / 0.80 * n, (g.y - 0.18) / 0.64), c = fract(l);
        float h = tHash(vec2(floor(l.x), id + 3.0)), h2 = tHash(vec2(floor(l.x) + 9.0, id));
        float stem = step(abs(c.x - 0.24), 0.13), bar = step(abs(l.y - (h < 0.5 ? 0.90 : 0.50)), 0.12) * step(c.x, 0.86), foot = step(abs(l.y - 0.10), 0.12) * step(c.x, 0.86) * step(0.35, h2);
        float right = step(abs(c.x - 0.74), 0.12) * step(h2 < 0.5 ? 0.0 : 0.48, l.y);
        float ink = clamp(stem + bar + foot + right, 0.0, 1.0) * step(0.0, l.x) * step(l.x, n) * step(0.0, l.y) * step(l.y, 1.0);
        emissive = mix(back, vec3(1.0, 0.95, 0.80), ink) * 0.85;
      } else {
        float kind = mod(id, 3.0);
        vec3 e = vec3(0.0);
        if (kind < 0.5) {
          // Rows of invaders come down through the stars, a ship shoots back
          vec2 star = floor(vec2(g.x * 60.0, g.y * 46.0 + tm * 5.0));
          e += vec3(0.55) * step(0.988, tHash(star));
          vec2 f = vec2((g.x + 0.05 * sin(tm * 0.9)) * 9.0, (g.y - 0.42) * 12.0), c = floor(f), p = abs(fract(f) - 0.5);
          float body = step(p.x, 0.34) * step(p.y, 0.24) + step(abs(p.x - 0.24), 0.07) * step(p.y, 0.40);
          e += mix(hue, other, step(2.5, c.y)) * clamp(body, 0.0, 1.0) * step(0.0, c.y) * step(c.y, 4.5) * step(0.5, c.x) * step(c.x, 7.5) * step(0.22, tHash(c + floor(tm * 0.05)));
          float sx = 0.5 + 0.30 * sin(tm * 1.1);
          e += vec3(0.7, 0.95, 1.0) * step(abs(g.x - sx), 0.045 * smoothstep(0.17, 0.07, g.y)) * step(0.06, g.y);
          e += vec3(1.0, 0.9, 0.3) * step(abs(g.x - sx), 0.006) * step(0.16, g.y) * step(abs(fract(g.y * 2.2 - tm * 1.4) - 0.5), 0.10);
        } else if (kind < 1.5) {
          // A road to the horizon, hills and an evening sky
          float hz = 0.56, d = max(hz - g.y, 0.002);
          vec3 sky = mix(vec3(1.0, 0.42, 0.18), vec3(0.10, 0.10, 0.42), smoothstep(hz, 1.0, g.y));
          sky = mix(sky, vec3(1.0, 0.85, 0.40), step(length((g - vec2(0.62, hz + 0.10)) * vec2(1.35, 1.0)), 0.10));
          sky = mix(sky, hue * 0.22, step(g.y, hz + 0.05 + 0.05 * sin(g.x * 9.0 + id) + 0.025 * sin(g.x * 23.0)));
          float bend = 0.10 * sin(tm * 0.35 + id) * (1.0 - d / hz), x = (g.x - 0.5 - bend) / (0.06 + d * 1.5), far = 0.10 / d + tm * 1.6;
          vec3 land = mix(vec3(0.07, 0.30, 0.09), vec3(0.10, 0.40, 0.12), step(0.5, fract(far * 2.0)));
          land = mix(land, mix(vec3(0.8), vec3(0.75, 0.08, 0.06), step(0.5, fract(far * 4.0))), step(abs(x), 0.56));
          land = mix(land, vec3(0.16, 0.16, 0.18), step(abs(x), 0.50));
          land = mix(land, vec3(0.85), step(abs(x), 0.018) * step(0.5, fract(far * 2.0)));
          vec2 car = (g - vec2(0.5 + 0.12 * sin(tm * 0.8), 0.13)) / vec2(0.10, 0.065);
          land = mix(land, mix(other, vec3(0.05), step(0.2, car.y)), step(max(abs(car.x) + 0.25 * max(car.y, 0.0), abs(car.y)), 1.0));
          e = g.y > hz ? sky : land;
        } else {
          // Blocks fall into a well
          vec2 f = vec2((g.x - 0.18) / 0.40 * 8.0, g.y * 14.0), c = floor(f), p = fract(f);
          float in_ = step(0.0, f.x) * step(f.x, 8.0), h = tHash(c + floor(id) * 3.0), pile = 3.0 + floor(3.0 * tHash(vec2(c.x, id + floor(tm * 0.10))));
          float drop = 13.0 - floor(mod(tm * 2.0, 10.0)), at = 2.0 + floor(3.0 * tHash(vec2(floor(tm * 0.2), id)));
          float on = max(step(c.y, pile - 0.5) * step(0.12, h), step(abs(c.y - drop), 0.6) * step(abs(c.x - at - 1.0), 1.1) * (abs(c.y - drop) < 0.1 ? 1.0 : step(abs(c.x - at - 1.0), 0.1)));
          vec3 b = 0.5 + 0.5 * cos(6.2832 * (floor(h * 5.0) / 5.0 + vec3(0.0, 0.33, 0.67)));
          float bevel = 0.70 + 0.45 * step(p.x + 1.0 - p.y, 0.45) - 0.35 * step(0.85, max(p.x, 1.0 - p.y));
          e = mix(mix(hue, other, g.y) * 0.16, mix(vec3(0.015), b * bevel, on), in_);
          e += vec3(0.8) * step(0.66, g.x) * step(g.x, 0.90) * step(abs(fract(g.y * 7.0) - 0.5), 0.16) * step(0.45, tHash(floor(vec2(g.x * 34.0, g.y * 7.0)) + floor(tm * 0.5)));
        }
        // Glass bulging a little, darker at the edges
        vec2 r = abs(g - 0.5) * 2.0;
        emissive = e * (1.0 - 0.45 * pow(max(r.x, r.y), 6.0)) * 0.95;
      }
      glossMask = 0.4;
    } else if (matId == 13 && toldM > 0.01) {
      // What is on television: a landscape, somebody reading the news, a match
      float id = floor(vMatAo.y), tm = uPlanetUpTime.w, show = mod(id + floor(tm / 9.0), 3.0);
      vec2 g = vec2(fract(vMatAo.y), clamp((toldM - 0.02) / 0.40, 0.0, 1.0));
      vec3 e = vec3(0.0);
      if (show < 0.5) {
        float x = g.x * 1.8 + tm * 0.015 + id, ridge = 0.52 + 0.20 * tNoise(vec2(x * 1.6, id)).x + 0.05 * tNoise(vec2(x * 8.0, 3.0)).x, near_ = 0.28 + 0.16 * tNoise(vec2(x * 2.6 + tm * 0.02, 8.0)).x;
        e = mix(vec3(0.86, 0.80, 0.70), vec3(0.24, 0.46, 0.80), smoothstep(0.45, 1.0, g.y));
        e = mix(e, vec3(0.92), 0.7 * smoothstep(0.50, 0.75, tNoise(vec2(x * 2.0, g.y * 5.0)).x) * step(0.6, g.y));
        e = mix(e, mix(vec3(0.24, 0.30, 0.38), vec3(0.80), smoothstep(0.70, 0.76, g.y)), step(g.y, ridge + 0.06));
        e = mix(e, vec3(0.10, 0.26, 0.08) * (0.7 + 0.7 * tNoise(vec2(x * 30.0, g.y * 40.0)).x), step(g.y, near_));
        e = mix(e, vec3(0.16, 0.34, 0.46) * (0.8 + 0.5 * tNoise(vec2(x * 6.0, g.y * 60.0 + tm)).x), step(g.y, 0.17));
      } else if (show < 1.5) {
        e = mix(vec3(0.03, 0.10, 0.28), vec3(0.10, 0.30, 0.55), g.y) + vec3(0.10, 0.14, 0.20) * step(0.5, fract(g.x * 5.0 + g.y * 2.0));
        vec2 h = (g - vec2(0.36, 0.60 + 0.004 * sin(tm * 3.0))) * vec2(1.75, 1.0);
        e = mix(e, vec3(0.10, 0.11, 0.15), step(length((g - vec2(0.36, 0.20)) * vec2(1.0, 0.75)), 0.19));
        e = mix(e, vec3(0.75), step(abs(g.x - 0.36), 0.035 * smoothstep(0.24, 0.45, g.y)) * step(g.y, 0.46));
        e = mix(e, vec3(0.10, 0.06, 0.04), step(length(h * vec2(1.0, 0.85) - vec2(0.0, 0.02)), 0.135));
        e = mix(e, vec3(0.62, 0.40, 0.28), step(length(h * vec2(1.1, 0.85) + vec2(0.0, 0.025)), 0.110));
        e = mix(e, vec3(0.75, 0.80, 0.85), step(0.60, g.x) * step(g.x, 0.92) * step(0.42, g.y) * step(g.y, 0.82));
        e = mix(e, vec3(0.70, 0.08, 0.06), step(g.y, 0.20) * step(0.09, g.y));
        e = mix(e, vec3(0.92), step(abs(g.y - 0.145), 0.022) * step(0.05, g.x) * step(g.x, 0.75) * step(0.35, tHash(vec2(floor(g.x * 44.0), id + floor(tm / 9.0)))));
      } else {
        vec2 p = vec2((g.x - 0.5) / (0.55 + 0.45 * (1.0 - g.y)) + 0.10 * sin(tm * 0.3), g.y);
        e = mix(vec3(0.12, 0.36, 0.10), vec3(0.15, 0.43, 0.13), step(0.5, fract(p.x * 5.0)));
        e = mix(e, vec3(0.85), max(step(abs(p.x), 0.006), step(abs(length(vec2(p.x, (p.y - 0.38) * 1.3)) - 0.16), 0.006)));
        e = mix(e, vec3(0.10, 0.11, 0.16) + 0.5 * step(0.55, tHash(floor(g * vec2(90.0, 60.0)))) * vec3(0.7, 0.5, 0.45), step(0.80, g.y));
        for (int i = 0; i < 9; i++) {
          float k = float(i);
          vec2 c = vec2(0.12 + 0.76 * tHash(vec2(k, 2.0)) + 0.05 * sin(tm * (0.5 + 0.1 * k) + k), 0.12 + 0.55 * tHash(vec2(k, 7.0)) + 0.03 * sin(tm * 0.7 + k * 2.0));
          vec2 d = (g - c) / vec2(0.011, 0.040);
          e = mix(e, mod(k, 2.0) < 0.5 ? vec3(0.80, 0.10, 0.08) : vec3(0.88, 0.90, 0.95), step(length(d), 1.0));
        }
      }
      albedo = vec3(0.02);
      emissive = e * 0.80;
      glossMask = 0.4;
    } else if (matId == 22) {
      // Leaves with a pale rib
      float n = tNoise(vLocal.xz * 31.0 + vLocal.y * 17.0).x;
      albedo = mix(vec3(0.030, 0.095, 0.028), vec3(0.105, 0.215, 0.060), n * 0.8 + 0.2 * tNoise(vLocal.xy * 6.0).x);
      glossMask = 0.20;
    } else "#;

/// Goes into `building_fs`: polished slabs with fine joints, and the tops of counters in one piece.
pub const STONE_GLSL: &str = r#"
    {
      float pxS = camDist * 2.0 * uCamFwdFov.w / max(uProjParams.w, 1.0), kS = fract(vSeed * 19.3);
      vec2 tS = surfUv / 0.80, fS = abs(fract(tS) - 0.5) * 0.80;
      vec2 idS = floor(tS);
      float jointS = smoothstep(0.396 - pxS * 0.6, 0.3985, max(fS.x, fS.y)) * (1.0 - smoothstep(0.006, 0.03, pxS)) * step(0.55, ln.y) * step(vMatAo.x, 8.02);
      vec2 veinP = surfUv * 1.3 + idS * 3.7 * step(vMatAo.x, 8.02);
      vec3 bendS = tNoise(veinP * 1.7);
      float veinS = pow(1.0 - abs(2.0 * tNoise(veinP + bendS.yz * 0.35).x - 1.0), 9.0);
      vec3 baseS = kS < 0.35 ? vec3(0.56, 0.53, 0.48) : kS < 0.65 ? vec3(0.47, 0.46, 0.45) : kS < 0.85 ? vec3(0.50, 0.44, 0.36) : vec3(0.36, 0.37, 0.37);
      float speck = pxS < 0.006 ? tNoise(surfUv * 140.0).x : 0.5;
      albedo = baseS * (0.93 + 0.10 * tHash(idS + 2.0) * step(vMatAo.x, 8.02) + 0.10 * (bendS.x - 0.5) + 0.12 * (speck - 0.5)) * (1.0 - 0.16 * veinS);
      albedo = mix(albedo, baseS * 0.55, jointS);
      glossMask = 0.55 * (1.0 - jointS);
    }
"#;

/// Goes into `building_fs`: furniture is veneered or of wide boards, not of floor planks.
pub const WOOD_GLSL: &str = r#"
    if (vMatAo.x > 9.02 || absLn.y < 0.55) {
      // Along the longer way: level on tops, upright on doors and legs
      vec2 g = absLn.y > 0.55 ? surfUv.yx : surfUv;
      float board = floor(g.x / 0.62 + 0.31), near9 = 1.0 - smoothstep(6.0, 22.0, camDist);
      vec2 in9 = vec2(g.x * 9.0 + board * 3.7, g.y * 0.9 + board * 1.9);
      float wave9 = tNoise(in9).x, ring9 = 0.5 + 0.5 * sin((wave9 * 2.4 + g.x * 5.0) * 9.0), pore9 = tNoise(vec2(g.x * 260.0, g.y * 9.0)).x;
      vec3 tone9 = wt < 0.45 ? vec3(0.37, 0.235, 0.130) : wt < 0.65 ? vec3(0.185, 0.108, 0.066) : wt < 0.85 ? vec3(0.49, 0.365, 0.230) : vec3(0.330, 0.290, 0.245);
      albedo = tone9 * (0.92 + 0.10 * tHash(vec2(board, 4.0)));
      albedo *= mix(1.0, 0.86 + 0.20 * ring9, near9) * mix(1.0, 0.90 + 0.16 * pore9, 1.0 - smoothstep(1.5, 6.0, camDist));
      glossMask = 0.30;
    }
"#;

/// Goes into `building_fs`: upholstery, woven when seen from near.
pub const CLOTH_GLSL: &str = r#"
    float greyC = dot(albedo, vec3(0.33)), weaveC = 1.0 - smoothstep(1.5, 5.0, camDist);
    albedo = mix(vec3(greyC), albedo, 0.62) * (0.92 + 0.16 * tNoise(surfUv * 2.3).x);
    if (weaveC > 0.0) {
      vec2 th = surfUv * 420.0;
      albedo *= 1.0 + weaveC * 0.22 * (sin(th.x) * sin(th.y) + 0.6 * (tNoise(surfUv * 160.0).x - 0.5));
    }
"#;

/// Goes into `hero_glass_fs`: clear panes that mirror the street.
pub const GLASS_GLSL: &str = r#"
  vec3 upG = uPlanetUpTime.xyz;
  float F = 0.075 + 0.925 * pow(1.0 - ndv, 5.0);
  col = aroundTown(reflect(-V, N), upG, sunDir, vAmbSky, vSunLit, 0.04, floor(vSeed * 8.0)) * F + vSunLit * gleam(N, V, sunDir, 0.05, 0.08);
  float veil = clamp(F + 0.05, 0.0, 0.85);
  col = col / veil + vec3(0.010, 0.014, 0.013);
  alpha = veil * vLodFar.x;
"#;

/// Goes into `prop_fs` after the light: windows painted on whatever was built of boxes get rooms.
pub const SHOP_GLSL: &str = r#"
  if (paneOf > 4.5) {
    // Leaded glass: pictures in churches, small clear panes elsewhere
    vec2 q = paneAt.xy, w = max(fwidth(q), vec2(1e-4));
    float big_ = max(w.x, w.y), clear_ = step(0.5, paneAt.z);
    vec2 d = clear_ > 0.5 ? q / vec2(0.26, 0.34) : vec2(q.x + q.y, q.x - q.y) / 0.42;
    vec2 e = abs(fract(d) - 0.5);
    float h = tHash(floor(d) + paneAt.z * 91.0), lead = smoothstep(0.46 - big_ * 1.6, 0.47, max(e.x, e.y)) * (1.0 - smoothstep(0.08, 0.3, big_));
    float m = length(vec2(q.x * 1.05, (fract(q.y / 1.5) - 0.5) * 1.5)), k = fract(paneAt.z * 7.3);
    vec3 pic = m < 0.34 ? vec3(0.92, 0.62, 0.16) : m < 0.52 ? vec3(0.62, 0.05, 0.06) : m < 0.62 ? vec3(0.90, 0.84, 0.62) : mix(vec3(0.05, 0.13, 0.55), vec3(0.06, 0.36, 0.20), step(0.55, k));
    pic *= 0.55 + 0.9 * h;
    if (h > 0.90) pic = pic.zxy;
    vec3 glass = clear_ > 0.5 ? vec3(0.98, 0.72, 0.38) * (0.65 + 0.5 * h) : pic;
    glass *= 1.0 - 0.94 * lead;
    vec3 n2 = normalize(N + (vec3(h, fract(h * 7.0), fract(h * 13.0)) - 0.5) * 0.07);
    float F = 0.06 + 0.9 * pow(1.0 - max(dot(N, V), 0.0), 5.0);
    col = glass * (vAmbSky * 0.09 + vSunLit * ndl * sunVis * 0.05) + glass * night * 1.5 + aroundTown(reflect(-V, n2), upP, sunDir, vAmbSky, vSunLit, 0.12, 2.0) * F * (1.0 - lead) + lead * 0.03 * vAmbSky;
  }
  if (paneOf > 0.5 && paneOf < 4.5 && camP < 260.0) {
    vec3 t = normalize(cross(upP, N)), ray = -V, lamp, light = vAmbSky * 0.85 + vSunLit * ndl * 0.22;
    float kind = floor(paneAt.z / 8.0), wide = paneAt.z - kind * 8.0, tallR = paneOf < 2.5 ? 3.1 : 2.75;
    vec2 pv = max(fwidth(vec2(dot(vWorld, t), dot(vWorld, upP))), vec2(1e-4));
    float home = paneOf < 1.5 ? 2.0 : paneOf < 2.5 ? 3.0 : paneOf < 3.5 ? 1.0 : 0.0;
    vec3 room = roomBehind(vec2(clamp(paneAt.x, 0.001, 0.999) + kind * 7.0, clamp(paneAt.y / tallR, 0.001, 0.999) + floor(wide * 9.0)), vec3(wide, tallR, 4.4), vec3(dot(ray, t), dot(ray, upP), -dot(ray, N)), fract(kind * 0.37 + 0.11), light, night, home, pv, lamp);
    vec3 R = reflect(-V, N);
    float F = 0.075 + 0.9 * pow(1.0 - max(dot(N, V), 0.0), 5.0);
    col = room * vec3(0.84, 0.88, 0.86) + lamp * 1.15 + aroundTown(R, upP, sunDir, vAmbSky, vSunLit, 0.05, 2.0) * F + vSunLit * gleam(N, V, sunDir, 0.05, 0.09) * sunVis;
  }
  bool warmPane = paneOf < 0.5 && min(baseCol.r, min(baseCol.g, baseCol.b)) > 0.40 && baseCol.r > 0.95, bluePane = paneOf < 0.5 && baseCol.b > baseCol.r * 1.4 && dot(baseCol, vec3(0.30, 0.59, 0.11)) < 0.45;
  if (emisFlag > 0.05 && emisFlag < 0.8 && (warmPane || bluePane) && camP < 260.0 && abs(dot(N, upP)) < 0.4) {
    vec3 dp = vWorld + uOriginModMobile.xyz, t = normalize(cross(upP, N)), ray = -V;
    vec2 uv = vec2(dot(dp, t), dot(dp, upP)), pv = max(fwidth(vec2(dot(vWorld, t), dot(vWorld, upP))), vec2(1e-4)), size = vec2(3.4, 3.3);
    vec3 lamp, light = vAmbSky * 0.85 + vSunLit * ndl * 0.22;
    float seed = fract(baseCol.g * 5.0 + 0.3);
    vec3 room = roomBehind(uv / size + 64.0, vec3(size, 5.0), vec3(dot(ray, t), dot(ray, upP), -dot(ray, N)), seed, light, night, 0.0, pv, lamp);
    vec2 b = abs(fract(uv / vec2(1.7, 3.3)) - 0.5) * vec2(1.7, 3.3);
    float bars = smoothstep(0.05 + pv.x, 0.05 - pv.x, 0.85 - b.x) * (1.0 - smoothstep(0.25, 0.7, pv.x));
    if (warmPane) lamp = max(lamp, room * 0.4 + vec3(0.35, 0.28, 0.18) * mix(0.04, 1.0, night));
    vec3 paneN = normalize(N + t * (tHash(floor(uv / vec2(1.7, 3.3))) - 0.5) * 0.03);
    vec3 R = reflect(-V, paneN);
    float F = 0.085 + 0.9 * pow(1.0 - max(dot(paneN, V), 0.0), 5.0);
    vec3 seen = room * vec3(0.80, 0.86, 0.84) + lamp * 1.25 + aroundTown(R, upP, sunDir, vAmbSky, vSunLit, 0.05, 2.0) * F + vSunLit * gleam(paneN, V, sunDir, 0.05, 0.09) * sunVis;
    col = mix(seen, vec3(0.16, 0.15, 0.14) * (vSunLit * ndl * sunVis + vAmbSky) + cityDirect * 0.5, bars);
  }
"#;

/// Goes into `actor_fs`: lacquer, glass, rubber and the dirt of the road.
pub const PAINT_GLSL: &str = r#"
  vec3 upA = uPlanetUpTime.xyz, mirror = vec3(0.0);
  float hotA = 0.0, camA = distance(uCamPosAlt.xyz, vWorld);
  if (uCamPosAlt.w < 100.0) {
    float lum = dot(albedo, vec3(0.30, 0.59, 0.11));
    bool lacquer = flag < -0.5 && flag > -1.5 || flag < -9.5 && flag > -10.5 || abs(flag + 16.2) < 0.05;
    bool pane = (flag > -0.5 && flag < 0.5 || abs(flag + 11.3) < 0.05 || abs(flag + 12.3) < 0.05 || abs(flag + 16.4) < 0.05 || abs(flag + 17.4) < 0.05) && lum < 0.20 && albedo.b > albedo.r * 1.25;
    float rough = lacquer ? 0.10 : pane ? 0.04 : 0.5, f0 = lacquer || pane ? 0.055 : 0.03;
    vec2 onA = abs(vNormal.x) > 0.0 ? vec2(vLocal.z + vLocal.x * 0.31, vLocal.y) : vLocal.zy;
    float pxA = camA * 2.0 * uCamFwdFov.w / max(uProjParams.w, 1.0), softA = 1.0 - smoothstep(20.0, 45.0, camA);
    float dirtA = 0.0;
    if (!pane && camA < (uOriginModMobile.w > 0.5 ? 25.0 : 60.0)) {
      vec3 bigA = tNoise(onA * 1.3 + 3.0), fineA = tNoise(onA * 17.0);
      bool rubber = flag > 29.5 && lum < 0.12, steel = flag > 29.5 && lum >= 0.12 || !lacquer && flag < 0.5 && lum > 0.42 && max(albedo.r, max(albedo.g, albedo.b)) - min(albedo.r, min(albedo.g, albedo.b)) < 0.05;
      // Dust and spray off the road, thickest along the sills
      dirtA = smoothstep(0.95, 0.10, vLocal.y + 0.25 * (bigA.x - 0.5)) * (0.35 + 0.65 * bigA.x) * (0.55 + 0.45 * fineA.x) * softA;
      if (lacquer) {
        // Some colours have flakes of metal: bright head on, dark aslant
        float metal = step(0.5, fract(dot(floor(vColFlag.rgb * 40.0 + 0.5), vec3(0.37, 0.61, 0.23)))), nvA = max(dot(N, V), 0.0);
        albedo *= mix(1.0, 0.62 + 0.55 * nvA * nvA, metal);
        if (metal > 0.5) albedo *= 1.0 + 0.45 * (tHash(floor(onA * 900.0)) - 0.5) * (1.0 - smoothstep(0.0008, 0.0025, pxA));
        N = relief(N, vWorld, (0.0022 * bigA.x + 0.00012 * tNoise(onA * 210.0).x * seen(0.005, pxA)) * softA);
        rough = 0.09 + 0.38 * dirtA;
      } else if (rubber) {
        N = relief(N, vWorld, 0.0006 * tNoise(onA * 160.0).x * seen(0.006, pxA));
        albedo = albedo * 0.85 + 0.006 + dirtA * vec3(0.016, 0.014, 0.011);
        rough = 0.72; f0 = 0.035;
      } else if (steel) {
        rough = 0.30 + 0.22 * bigA.x + 0.25 * dirtA;
        f0 = flag > 29.5 ? 0.50 : 0.05;
        if (flag > 29.5) albedo *= 0.45;
        N = relief(N, vWorld, 0.0014 * bigA.x + 0.00030 * fineA.x);
      } else {
        // Moulded plastic with a grain
        rough = 0.50 + 0.16 * bigA.x;
        f0 = 0.040;
        N = relief(N, vWorld, 0.00040 * tNoise(onA * 230.0).x * seen(0.0045, pxA));
      }
      albedo = mix(albedo, vec3(0.155, 0.135, 0.108), dirtA * (rubber ? 0.06 : 0.34));
    }
    // Lamps along the ceiling of a bus or train
    if (abs(flag - 0.06) < 0.01) {
      pane = false;
      emissive += albedo * vec3(0.36, 0.315, 0.255) * (0.70 + 0.30 * dot(N, upA)) * mix(0.42, 1.0, night);
    }
    if (pane) albedo *= 0.35;
    if (flag > 1.28 && flag < 1.35) {
      vec3 glow, sunOn = vSunLit * (0.25 + 0.4 * max(sunDir.y, 0.0));
      vec3 seen = seatsBehind(vLocal, normalize(vLocal - vEye), flag > 1.315 ? 1.04 : 0.62, fract(vColFlag.r * 7.0), vAmbSky + sunOn * 0.6, night, glow);
      albedo = vec3(0.0);
      emissive = seen * 0.8 + glow;
      rough = 0.04; f0 = 0.055; pane = true;
    }
    vec3 R = reflect(-V, N);
    float F = f0 + (1.0 - rough) * (1.0 - f0) * pow(1.0 - max(dot(N, V), 0.0), 5.0);
    F = f0 + (max(1.0 - rough, f0) - f0) * pow(1.0 - max(dot(N, V), 0.0), 5.0);
    if (lacquer || pane || camA < 60.0) mirror = aroundTown(R, upA, sunDir, vAmbSky, vSunLit, rough, 1.0) * F;
    hotA = gleam(N, V, sunDir, lacquer ? max(rough, 0.16) : pane ? 0.08 : rough, f0);
  }
"#;
