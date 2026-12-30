//! People made by `seamoon_core::figure`: how they stand, walk and sit, and what skin, hair and cloth look like.

use crate::materials::{MATERIAL_GLSL, ROOM_LIGHT_GLSL};
use crate::shaders::{ATMO_COMMON_GLSL, CITY_LIGHT_COMMON_GLSL, FRAME_UBO_GLSL, NATURE_COMMON_GLSL, OVER_GROUND_GLSL, PERIODIC_NOISE_GLSL, SHADOW_COMMON_GLSL};

/// `code` as packed by `person::Style`, limbs as in `figure`.
const FIGURE_GLSL: &str = r#"
int figBits(float code, int at, int mask) { return (int(code + 0.5) >> at) & mask; }
bool figWears(float shown, float code) {
  if (shown < 0.5) return true;
  int s = int(shown + 0.5), f = s >> 5;
  bool suit = figBits(code, 22, 1) == 1;
  if (f == 5) return suit;
  // In a space suit: long sleeves and trousers, nothing on the head but the helmet
  if (suit) return (f == 2 || f == 6) && (s & 1) == 1;
  int v = f == 1 ? figBits(code, 6, 7) : f == 2 ? figBits(code, 12, 3) : f == 3 ? figBits(code, 14, 3) : f == 4 ? figBits(code, 16, 3) : figBits(code, 18, 1);
  return ((s >> v) & 1) == 1;
}
// Bags come off to sit down
bool figPutDown(float shown, float pose) { return shown > 127.5 && shown < 159.5 && (pose > 0.4 && pose < 4.5 || pose > 7.3); }
float figRand(float code, vec3 top, float k) { return fract(sin(mod(code, 6151.0) * 0.731 + dot(top, vec3(127.1, 311.7, 74.7)) + k * 19.19) * 43758.5453); }

// Turn the part below a joint about it, forwards for positive angles
vec2 bend(vec2 yz, vec2 joint, float a) {
  vec2 d = yz - joint;
  float c = cos(a), s = sin(a);
  return joint + vec2(d.x * c + d.y * s, d.y * c - d.x * s);
}
vec2 bendDir(vec2 d, float a) { float c = cos(a), s = sin(a); return vec2(d.x * c + d.y * s, d.y * c - d.x * s); }

float ramp(float a, float b, float x) { x = clamp((x - a) / (b - a), 0.0, 1.0); return x * x * (3.0 - 2.0 * x); }

// Where the ankle is, ahead of the hips and above the ground, and how the foot is pitched, at `at` of a walking stride
// that begins as the heel comes down: over the heel, flat, over the ball of the foot, over the toes, and through the air
vec3 tread(float at, float a) {
  const float STAND = 0.62;
  float f, x, lift = 0.0;
  if (at < STAND) {
    float s = at / STAND;
    f = 0.34 * pow(1.0 - min(s / 0.15, 1.0), 1.8) - 0.27 * ramp(0.42, 0.88, s) - 0.75 * ramp(0.72, 1.06, s);
    x = mix(0.305, -0.435, s);
  } else {
    float s = (at - STAND) / (1.0 - STAND), m = -0.74 * (1.0 - STAND) / STAND, s2 = s * s, s3 = s2 * s;
    f = -(0.966 + 0.10 * sin(3.1415927 * min(s / 0.3, 1.0))) * (1.0 - ramp(0.10, 0.70, s)) + 0.34 * ramp(0.55, 0.98, s);
    x = mix(-0.435, 0.305, 3.0 * s2 - 2.0 * s3) + m * (s3 - 2.0 * s2 + s) + m * (s3 - s2);
    lift = 0.060 * ramp(0.0, 0.30, s) * (1.0 - ramp(0.30, 0.66, s)) + 0.024 * ramp(0.2, 0.5, s) * (1.0 - ramp(0.86, 1.0, s));
  }
  f *= a;
  float c = cos(f), s = sin(f), over = f > 0.0 ? -0.055 : 0.135;
  return vec3(x * a + over - over * c - 0.085 * s, 0.085 * c - over * s + lift * a, f);
}
// How high the hips are when the leg to that ankle has its knee bent so far
float above(vec3 foot, float knee) {
  float l = 0.8318 * cos(knee * 0.5);
  return foot.y + sqrt(max(l * l - foot.x * foot.x, 0.01));
}
// Height of the hips. In a walk the leg that came down last carries them: its knee gives as the weight comes on,
// is nearly straight as the body passes over, and lets them down towards the next step
float hipsAt(float g, float a, float run) {
  float h = 0.0;
  if (run < 0.999) {
    float at = fract(g * 2.0), k = 0.12 + 0.18 * ramp(0.0, 0.24, at) - 0.20 * ramp(0.24, 0.70, at) + 0.10 * ramp(0.80, 1.0, at);
    h = mix(above(tread(at * 0.5, a), mix(0.10, k, min(a, 1.0))), above(tread(0.0, a), 0.12), ramp(0.70, 1.0, at));
  }
  // Running it is highest in the air
  return run > 0.001 ? mix(h, 0.915 - a * a * (0.036 + 0.022 * cos(12.566371 * (g - 0.20))), run) : h;
}
// Turns of hip, knee, ankle and toes. The foot goes its way over the ground, and the leg follows from that
vec4 stride(float g, float a, float run, float high) {
  float at = fract(g);
  vec3 q = tread(at, a);
  float toes = max(-q.z, 0.0) * (1.0 - ramp(0.62, 0.79, at));
  if (run > 0.001) {
    const float STAND = 0.42;
    float f, x, lift = 0.0;
    if (at < STAND) {
      float s = at / STAND;
      f = 0.22 * (1.0 - smoothstep(0.0, 0.22, s)) - 0.65 * smoothstep(0.58, 1.0, s);
      x = mix(0.32, -0.42, s);
    } else {
      float s = (at - STAND) / (1.0 - STAND), m = -0.74 * (1.0 - STAND) / STAND, s2 = s * s, s3 = s2 * s;
      f = mix(-0.65, 0.22, smoothstep(0.08, 0.80, s)) - 0.55 * sin(3.1415927 * s) * (1.0 - s);
      x = mix(-0.42, 0.32, 3.0 * s2 - 2.0 * s3) + m * (s3 - 2.0 * s2 + s) + m * (s3 - s2);
      lift = sin(3.1415927 * s) * (0.285 - 0.20 * s) * a;
    }
    f *= a;
    float c = cos(f), s = sin(f);
    vec3 r = vec3(x * a, max(0.085 * c + 0.055 * s, 0.085 * c - 0.135 * s) + lift, f);
    if (f < 0.0) r.x += 0.135 - 0.135 * c - 0.085 * s;
    q = mix(q, r, run);
    toes = mix(toes, max(-f, 0.0) * (1.0 - ramp(0.42, 0.55, at)), run);
  }
  vec2 d = vec2(q.x, high - q.y);
  float l = min(length(d), 0.8312), half_ = acos(clamp(l / 0.8318, 0.0, 1.0));
  vec4 r;
  r.x = atan(d.x, d.y) + half_ - 0.029;
  r.y = 2.0 * half_ - 0.1155;
  r.z = q.z - r.x + r.y;
  r.w = toes;
  return r;
}

// What a face does: smile, open mouth, raised brows, narrowed eyes. Those who stand or sit about talk now and then
vec4 figMien(float code, vec3 top, float pose, float phase, float time) {
  float a = figRand(code, top, 31.0), b = figRand(code, top, 32.0), t = time + phase * 9.0;
  float glad = 0.10 + 0.35 * a + 0.55 * smoothstep(0.35, 0.95, sin(t * (0.11 + 0.10 * b) + b * 6.3));
  bool still = pose < -0.5 && pose > -1.5 || pose > 0.5 && pose < 2.6 || pose > 8.5;
  float says = still ? step(0.35, a) * smoothstep(0.0, 0.25, sin(t * 0.33 + b * 6.3)) : 0.0;
  float jaw = says * (0.15 + 0.85 * smoothstep(-0.5, 0.9, sin(t * 12.1 + 2.1 * sin(t * 3.3)))) * (0.45 + 0.55 * sin(t * 4.7 + b * 5.0));
  float run = pose < -1.5 ? smoothstep(1.25, 1.9, (-pose - 2.0) / 0.46) : 0.0;
  jaw = max(max(jaw, 0.0), run * (0.45 + 0.20 * sin(t * 5.0)));
  float brow = says * smoothstep(0.2, 0.9, sin(t * 0.9 + a * 6.3)) + 0.25 * (b - 0.5) - 0.35 * run;
  return vec4(glad * (1.0 - 0.6 * run), jaw, brow, clamp(glad * 0.45 + run * 0.4, 0.0, 1.0));
}
float knob(vec2 d, vec2 r) { d /= r; return exp(-dot(d, d)); }

// `pose`: 0 walking, -1 standing, 0..1 sitting down, 2 hands in the lap, 3 typing, 4 eating, 5 hands at work,
// 6 taking things off a shelf, 7..8 sitting down at the wheel of a car, below -2 a stride of its own: reach -pose - 2 at `phase`
// `mien` as from `figMien`; `bent` comes back as how far the joint of this limb is bent.
vec3 figPose(vec3 p, inout vec3 n, float material, float limb, vec4 woman, vec4 stout, float code, vec3 top, float tall, float pose, float phase, float time, vec4 mien, out float bent) {
  vec3 rest = p, skin = n;
  bent = 0.0;
  float joint = woman.w, y0 = p.y;
  float w = float(figBits(code, 23, 1));
  float fat = (float(figBits(code, 19, 3)) - 1.0) * 0.42;
  bool suit = figBits(code, 22, 1) == 1;
  float child = smoothstep(0.86, 0.68, tall);
  p += woman.xyz * w * (1.0 - child * 0.6) + stout.xyz * fat * (1.0 - 0.4 * w);
  // A hat presses the hair down
  if (material > 0.5 && material < 1.5 && limb > 5.5 && figBits(code, 14, 3) > 0) {
    p.xz = mix(p.xz, vec2(0.0, -0.014), 0.13 * smoothstep(1.67, 1.71, p.y));
    p.y -= 0.03 * smoothstep(1.70, 1.77, p.y);
  }
  // Trousers stay below the shirt
  if (material > 2.5 && material < 3.5) p -= n * 0.012 * smoothstep(0.885, 0.925, p.y);
  if (limb > 5.5) {
    // Every face is a little different; children have large heads
    float a = figRand(code, top, 1.0) - 0.5, b = figRand(code, top, 2.0) - 0.5, c = figRand(code, top, 3.0) - 0.5, d = figRand(code, top, 4.0) - 0.5;
    float low = smoothstep(1.62, 1.54, p.y) * smoothstep(1.47, 1.53, p.y);
    float face = smoothstep(1.50, 1.54, p.y);
    if (material > 6.5 && material < 7.5 && p.z > 0.03) {
      float x = abs(p.x), side = p.x < 0.0 ? -1.0 : 1.0;
      float corner = mien.x * knob(vec2(x - 0.025, p.y - 1.5745), vec2(0.011, 0.012));
      p.y += 0.0048 * corner + 0.0030 * mien.z * knob(vec2(x - 0.030, p.y - 1.666), vec2(0.024, 0.011));
      p.x += 0.0034 * corner * side;
      p += n * 0.0036 * mien.x * knob(vec2(x - 0.043, p.y - 1.606), vec2(0.015, 0.014));
      // The chin goes down and back about the ear
      float chin = smoothstep(1.574, 1.560, rest.y) * smoothstep(1.500, 1.530, rest.y) * smoothstep(0.03, 0.07, rest.z);
      p.y -= 0.0105 * mien.y * chin;
      p.z -= 0.0035 * mien.y * chin;
    }
    p.x *= 1.0 + face * (0.09 * a + low * (0.16 * b + 0.05 - 0.10 * w));
    float nose = smoothstep(0.022, 0.0, abs(p.x)) * smoothstep(0.086, 0.104, p.z) * smoothstep(1.585, 1.605, p.y) * smoothstep(1.67, 1.63, p.y);
    p.z += nose * (0.008 * c - 0.004 * child) + low * 0.010 * d * smoothstep(0.04, 0.07, p.z);
    p.y += face * 0.07 * d * (p.y - 1.64);
    float big = 1.0 + 0.30 * child;
    p = mix(p, vec3(0.0, 1.50, -0.012) + (p - vec3(0.0, 1.50, -0.012)) * big, face);
  }
  if (suit && limb < 5.5) p += n * 0.020 * (limb > 0.5 && joint > 1.9 ? 0.5 : 1.0);

  // 7..8 getting in to drive a car, 9 beside or behind who drives, 10 at the wheel of a lorry
  bool car = pose > 6.9, wheel = car && (pose < 8.5 || pose > 9.5);
  int does = pose > 1.5 && !car ? int(pose + 0.5) : 0;
  bool feet = does == 0 || does > 4;
  float sit = does > 0 ? (feet ? 0.0 : 1.0) : clamp(car ? pose - 7.0 : pose, 0.0, 1.0);
  bool walks = pose > -0.5 && pose < 0.001 || pose < -1.5;
  float far = pose < -1.5 ? (-pose - 2.0) / 0.46 : walks ? 1.0 : 0.0;
  float run = smoothstep(1.25, 1.75, far);
  float g = (pose < -1.5 ? phase : time * 5.9 + phase) / 6.2831853;
  float idle = pose < -0.5 && pose > -1.5 ? 1.0 : 0.0;
  float t = time + phase * 9.0;
  // Everybody has a way of walking and of holding themselves; the old stoop
  float own = figRand(code, top, 33.0), grey = float(figBits(code, 3, 7) == 5 || figBits(code, 3, 7) == 6);
  float stoop = 0.35 * figRand(code, top, 34.0) + 0.75 * grey, arms = (0.65 + 0.65 * own) * (1.0 - 0.3 * grey);
  float reach = min(far, 1.35), high = walks ? hipsAt(g, reach, run) : 0.915, down = high - 0.915;
  vec4 legL = vec4(0.0), legR = vec4(0.0);
  if (walks && limb > 2.5 && limb < 5.5) {
    if (limb < 3.5 || limb > 4.5) legL = stride(g, reach, run, high);
    if (limb > 3.5) legR = stride(g + 0.5, reach, run, high);
  }
  // At rest the weight is on one leg, and the other knee gives a little
  if (idle > 0.5) {
    float side = sin(t * 0.21) > 0.0 ? 1.0 : -1.0;
    legL = vec4(0.10, 0.20, 0.10, 0.0) * max(-side, 0.0);
    legR = vec4(0.10, 0.20, 0.10, 0.0) * max(side, 0.0);
  }
  // In a car the feet are out ahead
  vec4 seated = car && pose < 9.5 ? vec4(1.75, 1.0, -0.30, 0.0) : vec4(1.5708, 1.5708, 0.0, 0.0);
  legL = mix(legL, seated, sit);
  legR = mix(legR, seated, sit);
  vec2 knees = vec2(0.500, 0.012), hips = vec2(0.915, 0.0);
  float yaw = 0.0, wave = cos(6.2831853 * (g + 0.07)) * min(far, 1.4);

  if (limb > 0.5 && limb < 2.5) {
    float s = limb < 1.5 ? -1.0 : 1.0;
    float swing = -s * wave;
    float late = s * cos(6.2831853 * (g - 0.02)) * min(far, 1.4);
    float shoulder = 0.02 + (-0.33 * arms * swing - 0.05 * min(far, 1.0)) * (1.0 + 0.6 * run);
    float elbow = 0.13 + 0.05 * own + max(0.16 * arms * late + 0.02, -0.10) + run * 1.25;
    float in_ = 0.10 + run * 0.35;
    shoulder = mix(shoulder, wheel ? 0.75 : 0.26, sit);
    elbow = mix(elbow, wheel ? 0.80 : 0.92, sit);
    in_ = mix(in_, car && !wheel ? 0.42 : 0.24, sit);
    if (does == 2) { shoulder = 0.30; elbow = 0.95; in_ = 0.42; }
    else if (does == 3) { shoulder = 0.42; elbow = 1.08 + 0.05 * sin(t * 13.0 + s * 1.7) * step(0.0, sin(t * 0.9)); in_ = 0.30; }
    else if (does == 4) {
      float bite = s > 0.0 ? smoothstep(0.2, 0.9, sin(t * 1.1)) : 0.0;
      shoulder = 0.45 + 0.35 * bite; elbow = 0.95 + 0.95 * bite; in_ = 0.35 + 0.25 * bite;
    } else if (does == 5) { shoulder = 0.42 + 0.10 * sin(t * 1.7 + s); elbow = 0.95 + 0.22 * sin(t * 2.6 + s * 1.3); in_ = 0.35; }
    else if (does == 6) {
      float take = s > 0.0 ? smoothstep(-0.3, 0.7, sin(t * 0.8)) : 0.0;
      shoulder = 0.15 + 1.35 * take; elbow = (s > 0.0 ? 0.25 : 1.2) + 0.05 * take; in_ = 0.25;
    }
    float upper = clamp(joint, 0.0, 1.0), lower = clamp(joint - 1.0, 0.0, 1.0);
    bent = elbow;
    // The muscles that bend the elbow swell, and the shoulder does as the arm goes up
    float work = min(elbow, 1.6);
    p += n * (0.0070 * work * knob(vec2(p.y - 1.250, p.z - 0.030), vec2(0.055, 0.045)) + 0.0040 * work * knob(vec2(p.y - 1.055, p.z - 0.010), vec2(0.050, 0.050)) + 0.0060 * clamp(shoulder, 0.0, 1.4) * knob(vec2(p.y - 1.350, 0.0), vec2(0.050, 1.0)));
    vec2 el = vec2(1.125, -0.024), sh = vec2(1.388, -0.014);
    p.yz = bend(p.yz, el, elbow * lower);
    n.yz = bendDir(n.yz, elbow * lower);
    // Forearms turn inwards
    float ex = s * (0.222 - 0.024 * w), c = cos(in_ * lower), q = sin(in_ * lower) * s;
    vec2 d = vec2(p.x - ex, p.z - el.y);
    p.xz = vec2(ex, el.y) + vec2(d.x * c - d.y * q, d.y * c + d.x * q);
    n.xz = vec2(n.x * c - n.z * q, n.z * c + n.x * q);
    p.yz = bend(p.yz, sh, shoulder * upper);
    n.yz = bendDir(n.yz, shoulder * upper);
    yaw = -0.12 * wave;
    y0 = 1.388;
  } else if (limb > 2.5 && limb < 4.5) {
    vec4 leg = limb < 3.5 ? legL : legR;
    vec3 a = leg.xyz * clamp(vec3(joint, joint - 1.0, joint - 2.0), 0.0, 1.0);
    bent = leg.y;
    // Toes stay on the ground as the heel comes up; the calf pushes, the thigh takes the weight
    if (leg.w > 0.001 && p.y < 0.12) {
      float t0 = min(leg.w, 1.0) * smoothstep(0.080, 0.128, p.z);
      p.yz = bend(p.yz, vec2(0.016, 0.106), t0);
      n.yz = bendDir(n.yz, t0);
    }
    p += skin * (0.0075 * min(leg.w * 1.6, 1.0) * knob(vec2(rest.y - 0.370, rest.z + 0.060), vec2(0.070, 0.050)) + 0.0055 * clamp(leg.y * 1.8, 0.0, 1.0) * (1.0 - sit) * knob(vec2(rest.y - 0.680, rest.z - 0.060), vec2(0.100, 0.060)));
    p.yz = bend(p.yz, vec2(0.085, -0.024), a.z);
    p.yz = bend(p.yz, knees, -a.y);
    p.yz = bend(p.yz, hips, a.x);
    n.yz = bendDir(n.yz, a.x - a.y + a.z);
    yaw = 0.07 * wave;
    y0 = 0.9;
  } else if (limb > 4.5 && limb < 5.5) {
    // A skirt is pushed by the leg in front and the leg behind
    float low = smoothstep(0.97, 0.62, p.y), ahead = smoothstep(-0.10, 0.10, p.z);
    float a = mix(min(legL.x, legR.x), max(legL.x, legR.x), ahead) * low * 0.92;
    p.z *= 1.0 - 0.52 * sit * low * step(p.z, 0.0);
    p.yz = bend(p.yz, hips, a);
    n.yz = bendDir(n.yz, a);
    yaw = 0.07 * wave;
  } else {
    float high = smoothstep(0.98, 1.34, p.y);
    yaw = mix(0.07, -0.12, high) * wave;
    p.z += 0.0030 * sin(t * 1.6) * smoothstep(1.05, 1.25, p.y) * smoothstep(1.45, 1.35, p.y) * step(0.0, p.z);
    if (limb > 5.5) {
      float look = smoothstep(1.43, 1.55, p.y);
      yaw = mix(yaw, (idle + 0.4 * step(0.5, float(does))) * 0.38 * sin(t * 0.31) * sin(t * 0.13 + 1.0), look);
      float nod = (does == 3 || does == 4 || does == 5 ? -0.30 : does == 6 ? 0.10 : 0.0) * look;
      p.yz = bend(p.yz, vec2(1.50, -0.02), nod);
      n.yz = bendDir(n.yz, nod);
    }
  }
  float c = cos(yaw), s = sin(yaw);
  p.xz = vec2(p.x * c + p.z * s, p.z * c - p.x * s);
  n.xz = vec2(n.x * c + n.z * s, n.z * c - n.x * s);
  if (walks) {
    // The weight goes over the foot that stands, and the hip on the other side sinks a little
    float w0 = min(far, 1.2) * (1.0 - 0.5 * run);
    float sinks = 0.060 * w0 * sin(6.2831853 * (g + 0.07)) * (1.0 + 0.5 * w);
    p.y -= sinks * p.x * (limb < 2.5 && limb > 0.5 ? -0.35 : limb > 5.5 ? 0.0 : mix(smoothstep(0.55, 0.90, rest.y), -0.35, smoothstep(0.98, 1.30, rest.y)));
    p.x -= (0.017 + 0.008 * own) * w0 * sin(6.2831853 * (g - 0.05)) * smoothstep(0.05, 0.90, limb > 0.5 && limb < 2.5 ? 1.0 : rest.y);
  }
  float tops = limb > 0.5 && limb < 2.5 ? 1.388 : rest.y;
  p.z += 0.055 * stoop * pow(clamp((tops - 1.02) / 0.5, 0.0, 1.2), 1.5) * (1.0 - 0.6 * sit);
  float lean = min(far, 1.0) * 0.030 + run * 0.13 + (does == 3 || does == 4 ? 0.06 : 0.0);
  p.z += max(y0 - 0.915, 0.0) * lean;
  p.x += idle * 0.012 * sin(t * 0.21) * smoothstep(0.0, 0.9, p.y);
  p.y += down - 0.135 * sit;
  return p;
}
"#;

const LAYOUT: &str = "layout(location = 0) in vec3 aPos;\n\
     layout(location = 1) in vec3 aNormal;\n\
     layout(location = 2) in vec4 aLook;\n\
     layout(location = 3) in vec4 iPosScale;\n\
     layout(location = 4) in vec4 iFwdPhase;\n\
     layout(location = 5) in vec4 iUpPad;\n\
     layout(location = 6) in vec4 iTintPad;\n\
     layout(location = 7) in vec4 aWoman;\n\
     layout(location = 8) in vec4 aStout;\n";

pub fn figure_vs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\n{LAYOUT}{FRAME_UBO_GLSL}\n\
         uniform sampler2D uTransmittanceLut;\nuniform sampler2D uMultiScatterLut;\n\
         out vec3 vWorld;\nout vec3 vNormal;\nout vec3 vRest;\nout float vOpen;\nout vec3 vSunLit;\nout vec3 vAmbSky;\nflat out vec4 vWho;\nflat out vec4 vWear;\nflat out vec4 vFace;\nflat out float vBent;\n\
         {ATMO_COMMON_GLSL}\n{PERIODIC_NOISE_GLSL}\n{NATURE_COMMON_GLSL}\n{FIGURE_GLSL}\n{OVER_GROUND_GLSL}\n{}",
        r#"
void main() {
  if (!figWears(aLook.y, iUpPad.w) || figPutDown(aLook.y, iTintPad.w)) {
    gl_Position = vec4(0.0, 0.0, -2.0, 1.0);
    return;
  }
  vec3 fwd = normalize(iFwdPhase.xyz);
  vec3 up0 = normalize(iUpPad.xyz);
  vec3 right = normalize(cross(fwd, up0));
  vec3 trueUp = normalize(cross(right, fwd));
  vec3 n = aNormal;
  vFace = figMien(iUpPad.w, iTintPad.rgb, iTintPad.w, iFwdPhase.w, uPlanetUpTime.w);
  vec3 p = figPose(aPos, n, aLook.z, aLook.w, aWoman, aStout, iUpPad.w, iTintPad.rgb, iPosScale.w, iTintPad.w, iFwdPhase.w, uPlanetUpTime.w, vFace, vBent);
  vec3 wPos = iPosScale.xyz + (right * p.x + trueUp * p.y + fwd * p.z) * iPosScale.w;
  vNormal = right * n.x + trueUp * n.y + fwd * n.z;
  vRest = aPos;
  vOpen = aLook.x;
  vWho = vec4(iTintPad.rgb, iUpPad.w);
  vWear = vec4(aLook.z, iPosScale.w, iFwdPhase.w, aLook.w);
  vWorld = wPos;

  // The light is the same for all of somebody
  vec3 up = uPlanetUpTime.xyz, sunDir = uSunDirInt.xyz;
  float camAltKm = uCamPosAlt.w;
  vec3 roKm = up * (ATMO_RE + max(camAltKm, 0.01)) + (iPosScale.xyz - uCamPosAlt.xyz) * 0.001;
  float rKm = length(roKm), sunH = dot(up, sunDir), dayAmt = smoothstep(-0.14, 0.14, sunH);
  vSunLit = sampleTransmittance(uTransmittanceLut, rKm, sunH) * uSunDirInt.w * 0.135 * evalCloudShadow(roKm, up, sunDir, uPlanetUpTime.w, uFlags.y, camAltKm);
  vAmbSky = max(sampleMultiScatter(uMultiScatterLut, rKm, sunH) * uSunDirInt.w * 0.52, vec3(0.003, 0.005, 0.012)) * (0.08 + 0.92 * dayAmt) + NIGHT_AMB * (1.0 - dayAmt);
  if (camAltKm > 120.0) {
    float space = smoothstep(120.0, 240.0, camAltKm), high = smoothstep(-0.05, 0.30, dot(up0, sunDir));
    vSunLit = mix(vSunLit, vec3(1.72, 1.69, 1.62), space);
    vAmbSky = mix(vAmbSky, vec3(0.045, 0.048, 0.058) + vec3(0.36, 0.355, 0.35) * high * (0.62 - 0.38 * dot(normalize(vNormal), up0)), space);
  }
  // In a lit room, brighter from above
  if (figBits(iUpPad.w, 21, 1) == 1) vAmbSky = vAmbSky * 0.40 + vec3(0.120, 0.104, 0.082);
  gl_Position = uViewProj * vec4(overCoarseGround(wPos), 1.0);
}
"#
    )
}

pub fn shadow_figure_vs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\n{LAYOUT}{FRAME_UBO_GLSL}\nuniform mat4 uLightVP;\n{FIGURE_GLSL}\n{}",
        r#"
void main() {
  if (!figWears(aLook.y, iUpPad.w) || figPutDown(aLook.y, iTintPad.w)) {
    gl_Position = vec4(0.0, 0.0, -2.0, 1.0);
    return;
  }
  vec3 fwd = normalize(iFwdPhase.xyz);
  vec3 right = normalize(cross(fwd, normalize(iUpPad.xyz)));
  vec3 trueUp = normalize(cross(right, fwd));
  vec3 n = aNormal;
  float bent;
  vec3 p = figPose(aPos, n, aLook.z, aLook.w, aWoman, aStout, iUpPad.w, iTintPad.rgb, iPosScale.w, iTintPad.w, iFwdPhase.w, uPlanetUpTime.w, vec4(0.0), bent);
  gl_Position = uLightVP * vec4(iPosScale.xyz + (right * p.x + trueUp * p.y + fwd * p.z) * iPosScale.w, 1.0);
}
"#
    )
}

pub fn figure_fs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\n{FRAME_UBO_GLSL}\n{SHADOW_COMMON_GLSL}\n{CITY_LIGHT_COMMON_GLSL}\n{MATERIAL_GLSL}\n{ROOM_LIGHT_GLSL}\n\
         in vec3 vWorld;\nin vec3 vNormal;\nin vec3 vRest;\nin float vOpen;\nin vec3 vSunLit;\nin vec3 vAmbSky;\nflat in vec4 vWho;\nflat in vec4 vWear;\nflat in vec4 vFace;\nflat in float vBent;\n\
         out vec4 fragColor;\n{}",
        r#"
int bits(int at, int mask) { return (int(vWho.w + 0.5) >> at) & mask; }
float rnd(float k) { return fract(sin(mod(vWho.w, 6151.0) * 0.731 + dot(vWho.rgb, vec3(127.1, 311.7, 74.7)) + k * 19.19) * 43758.5453); }
float h2(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
float n2(vec2 p) {
  vec2 i = floor(p), f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(h2(i), h2(i + vec2(1.0, 0.0)), f.x), mix(h2(i + vec2(0.0, 1.0)), h2(i + vec2(1.0, 1.0)), f.x), f.y);
}
// 1 inside, soft over a pixel
float in1(float d, float px) { return clamp(0.5 - d / px, 0.0, 1.0); }
float fine1(float px) { return 1.0 - smoothstep(0.0008, 0.0022, px); }

const vec3 SKINS[6] = vec3[6](vec3(0.76, 0.52, 0.40), vec3(0.68, 0.44, 0.31), vec3(0.54, 0.33, 0.215), vec3(0.37, 0.21, 0.13), vec3(0.215, 0.118, 0.073), vec3(0.120, 0.066, 0.043));
const vec3 HAIRS[8] = vec3[8](vec3(0.018, 0.015, 0.015), vec3(0.050, 0.030, 0.020), vec3(0.125, 0.068, 0.036), vec3(0.48, 0.32, 0.145), vec3(0.28, 0.085, 0.032), vec3(0.30, 0.295, 0.29), vec3(0.66, 0.65, 0.63), vec3(0.34, 0.095, 0.17));
const vec3 LEGS[8] = vec3[8](vec3(0.045, 0.060, 0.115), vec3(0.028, 0.028, 0.032), vec3(0.085, 0.145, 0.265), vec3(0.17, 0.175, 0.185), vec3(0.40, 0.31, 0.19), vec3(0.16, 0.098, 0.058), vec3(0.66, 0.64, 0.59), vec3(0.20, 0.045, 0.065));
const vec3 EXTRA[8] = vec3[8](vec3(0.19, 0.095, 0.045), vec3(0.050, 0.054, 0.062), vec3(0.38, 0.065, 0.06), vec3(0.060, 0.135, 0.29), vec3(0.52, 0.39, 0.22), vec3(0.060, 0.19, 0.115), vec3(0.60, 0.58, 0.53), vec3(0.62, 0.33, 0.050));
const vec3 IRIS[4] = vec3[4](vec3(0.055, 0.026, 0.012), vec3(0.13, 0.065, 0.025), vec3(0.10, 0.17, 0.24), vec3(0.11, 0.15, 0.075));

vec3 faceColour(vec3 p, vec3 skin, vec3 hair, float px, bool woman, bool child, out float wet) {
  float x = abs(p.x), fr = smoothstep(0.045, 0.075, p.z);
  wet = 0.0;
  vec3 red = skin * vec3(1.10, 0.74, 0.70);
  vec3 c = skin * (0.95 + 0.10 * n2(p.xy * 260.0 + p.z * 200.0));
  // Blood shows in cheeks, nose and ears
  float flush = fr * exp(-dot(vec2(x - 0.043, p.y - 1.612), vec2(x - 0.043, p.y - 1.612)) / 0.00045) * 0.6 + smoothstep(0.099, 0.112, p.z) * 0.5 + smoothstep(0.078, 0.088, x) * 0.7;
  c = mix(c, red, clamp(flush, 0.0, 1.0) * 0.55);
  // Hollows of the eyes
  c *= 1.0 - fr * 0.20 * exp(-dot(vec2(x - 0.030, (p.y - 1.650) * 1.4), vec2(x - 0.030, (p.y - 1.650) * 1.4)) / 0.00020);
  if (fr > 0.01) {
    // Lips
    float half_ = child ? 0.0185 : 0.0235, u = clamp(x / half_, 0.0, 1.0);
    float up = (0.0074 + 0.0012 * smoothstep(0.0, 0.25, u)) * (1.0 - u * u), dn = 0.0088 * (1.0 - u * u);
    half_ *= 1.0 + 0.10 * vFace.x - 0.10 * vFace.y;
    u = clamp(x / half_, 0.0, 1.0);
    up *= 1.0 - 0.18 * vFace.x;
    float gap = 0.0070 * vFace.y * (1.0 - u * u), line = 1.5745 - 0.0008 * u + 0.0022 * vFace.x * u * u, y = p.y - line;
    float lip = in1(max(y - up, -y - dn - gap), max(px, 0.0018));
    vec3 lipc = woman && rnd(7.0) < 0.6 ? mix(skin * vec3(0.95, 0.50, 0.48), vec3(0.42, 0.060, 0.075), 0.35 * rnd(8.0) + 0.15) : skin * vec3(0.92, 0.60, 0.56);
    c = mix(c, lipc, lip * 0.80 * fr);
    c *= 1.0 - 0.62 * in1(abs(y) - 0.0007, max(px, 0.0009)) * step(u, 0.995) * min(1.0, 0.0016 / px + 0.3);
    // Teeth and dark behind them
    if (gap > 0.0008) {
      float mouth = in1(max(y + 0.0004, -y - gap), max(px, 0.0008)) * step(u, 0.99);
      vec3 inner = mix(vec3(0.050, 0.014, 0.012), vec3(0.52, 0.49, 0.44) * (1.0 - 0.5 * u), in1(-y - 0.0034, max(px, 0.0008)) * step(u, 0.80));
      c = mix(c, inner, mouth);
      lip *= 1.0 - mouth;
    }
    wet = lip * 0.22;
    // Folds from the nose to the corners of the mouth, deeper in a smile and in the old
    float age = float(bits(3, 7) == 5 || bits(3, 7) == 6), fold = (p.y - 1.5760) / 0.026;
    float fx = x - mix(0.0325, 0.0175, clamp(fold, 0.0, 1.0));
    c *= 1.0 - (0.10 + 0.22 * vFace.x + 0.22 * age) * (child ? 0.4 : 1.0) * exp(-fx * fx / 0.0000045) * smoothstep(-0.15, 0.2, fold) * smoothstep(1.1, 0.7, fold);
    // Lines of the brow, and at the outer corners of the eyes
    float lines = (0.05 + 0.25 * age + 0.22 * max(vFace.z, 0.0)) * (child ? 0.0 : 1.0) * fine1(px);
    c *= 1.0 - lines * smoothstep(0.65, 1.0, sin(p.y * 900.0 + 2.0 * n2(vec2(p.x * 40.0, 3.0)))) * smoothstep(1.676, 1.682, p.y) * smoothstep(1.706, 1.698, p.y) * smoothstep(0.052, 0.035, x);
    vec2 crow = vec2(x - 0.049, p.y - 1.6455);
    c *= 1.0 - (0.30 * age + 0.22 * vFace.w) * (child ? 0.0 : 1.0) * fine1(px) * smoothstep(0.5, 1.0, sin(atan(crow.y, crow.x) * 11.0)) * step(0.0, crow.x) * smoothstep(0.014, 0.004, length(crow));
    // Nostrils
    c *= 1.0 - 0.75 * in1(length(vec2((x - 0.0078) * 0.8, p.y - 1.6005)) - 0.0026, max(px, 0.0012)) * smoothstep(0.090, 0.096, p.z);
    // Eyes
    float open = 1.0 - smoothstep(0.985, 0.995, sin(uPlanetUpTime.w * 0.9 + vWear.z * 7.0 + rnd(9.0) * 6.0)) ;
    float ew = child ? 0.0152 : 0.0146, ex = (x - 0.0325) / ew;
    float arch = max(1.0 - ex * ex, 0.0);
    float top = (0.0062 + (child || woman ? 0.0010 : 0.0)) * sqrt(arch) * mix(1.0, 0.8, step(ex, 0.0)) * (open * 1.05 - 0.05) * (1.0 - 0.22 * vFace.w + 0.14 * vFace.z) - 0.0010 * (1.0 - open), low = (0.0044 - 0.0014 * vFace.w) * arch;
    float ey = p.y - 1.6452 - 0.0007 * ex;
    float eye = in1(max(ey - top, -ey - low), max(px, 0.0006)) * step(abs(ex), 1.0) * smoothstep(0.055, 0.062, p.z);
    vec2 gaze = vec2(sin(uPlanetUpTime.w * 0.37 + vWear.z * 5.0), 0.3 * sin(uPlanetUpTime.w * 0.23)) * 0.0022;
    float ir = length(vec2(p.x - sign(p.x) * 0.0322 - gaze.x, ey - 0.0006 - gaze.y));
    vec3 iris = IRIS[bits(0, 7) > 1 ? 0 : int(rnd(10.0) * 3.99)];
    vec3 ball = mix(vec3(0.72, 0.69, 0.66), iris * (0.7 + 0.9 * smoothstep(0.002, 0.005, ir)), in1(ir - 0.0060, max(px, 0.0008)));
    ball = mix(ball, vec3(0.008), in1(ir - 0.0026, max(px, 0.0007)));
    ball *= 0.55 + 0.45 * smoothstep(0.0, 0.0035, top - ey);
    c = mix(c, ball, eye);
    wet = max(wet, eye * 2.5);
    // Lashes along the upper lid
    float lash = in1(abs(ey - top - 0.0004) - (woman ? 0.0011 : 0.0007), max(px, 0.0008)) * step(abs(ex), 1.06) * smoothstep(0.055, 0.062, p.z);
    c = mix(c, vec3(0.02, 0.014, 0.012), lash * (woman ? 0.92 : 0.70) * min(1.0, 0.0022 / px + 0.25));
    // Brows
    float bx = clamp((x - 0.0135) / 0.034, 0.0, 1.0);
    float by = p.y - (1.6632 + 0.0038 * sin(bx * 2.3) - 0.0024 * bx) - (rnd(11.0) - 0.5) * 0.003 - 0.0012 * vFace.z;
    float bw = (woman ? 0.0018 : 0.0029) * (1.15 - 0.75 * bx) * (0.8 + 0.5 * rnd(12.0));
    float hairs = 0.70 + 0.30 * n2(vec2(p.x * 1500.0 + p.y * 700.0, p.y * 260.0));
    float brow = in1(abs(by) - bw, max(px, 0.0013)) * step(0.0135, x) * step(x, 0.0475) * smoothstep(0.050, 0.060, p.z);
    c = mix(c, mix(hair, skin * 0.35, 0.25), brow * hairs * (child ? 0.55 : 0.86));
    // Beards and stubble
    if (!woman && !child) {
      float kind = rnd(13.0);
      float zone = smoothstep(1.603, 1.590, p.y + 0.55 * max(0.045 - x, 0.0) * 0.0 - 0.9 * max(x - 0.035, 0.0)) * smoothstep(1.505, 1.530, p.y) * (1.0 - lip);
      if (kind < 0.22) c = mix(c, hair * (0.8 + 0.5 * hairs), zone * 0.86 * smoothstep(0.25, 0.55, n2(p.xy * vec2(900.0, 420.0)) + zone * 0.5));
      else c = mix(c, mix(skin * vec3(0.72, 0.74, 0.80), hair, 0.12), zone * (kind < 0.55 ? 0.42 : 0.14));
    }
  }
  return c;
}

float ridge(vec2 q) { float a = 1.0 - abs(2.0 * n2(q) - 1.0); return a * a; }
// Folds of cloth (m): it hangs in long ones, is pulled from the armpits and the crotch, and bunches where a limb bends
float crease(vec3 p, int limb) {
  float x = abs(p.x), side = p.x < 0.0 ? 17.0 : 0.0;
  if (limb == 0 || limb > 4) {
    float a = atan(p.x, p.z), w = n2(vec2(a * 1.7, p.y * 6.0)) * 1.4;
    float hang = ridge(vec2(a * 3.4 + w, p.y * 3.0)) * 0.0110 * smoothstep(1.22, 0.95, p.y);
    float low = ridge(vec2(p.y * 34.0 + w * 2.0 + x * 9.0, a * 1.6 + 5.0)) * 0.0042 * exp(-pow((p.y - 0.960) / 0.050, 2.0));
    vec2 d = vec2(x - 0.165, p.y - 1.300);
    float pull = ridge(vec2(atan(d.y, d.x) * 2.2 + side + n2(d * 30.0) * 0.7, length(d) * 16.0)) * 0.0080 * exp(-dot(d, d) / 0.0080) * smoothstep(0.015, 0.075, length(d));
    return hang + low + pull + 0.0030 * n2(vec2(a * 5.0, p.y * 14.0));
  }
  if (limb < 3) {
    float a = atan(x - mix(0.236, 0.190, smoothstep(0.95, 1.30, p.y)), p.z), w = n2(vec2(a * 1.1 + side, p.y * 13.0)) * 1.6;
    float at = exp(-pow((p.y - 1.125) / 0.060, 2.0)) * (0.45 + 0.75 * min(vBent, 1.4)) + 0.75 * smoothstep(1.00, 0.91, p.y) + 0.12;
    float along = ridge(vec2(a * 1.5 + p.y * 9.0, p.y * 5.0 + side)) * 0.0050 * smoothstep(1.16, 1.32, p.y) * smoothstep(1.40, 1.35, p.y);
    return ridge(vec2(p.y * 38.0 + w + sin(a) * 0.9, a * 0.8 + side)) * 0.0068 * at + along;
  }
  float a = atan(x - 0.088, p.z), w = n2(vec2(a * 1.1 + side, p.y * 9.0)) * 1.8;
  float at = exp(-pow((p.y - 0.500) / 0.075, 2.0)) * (0.40 + 0.70 * min(vBent, 1.4)) + 0.95 * smoothstep(0.23, 0.10, p.y) + 0.10;
  float hip = ridge(vec2(p.y * 24.0 + x * 34.0, side + p.z * 3.0)) * 0.0060 * exp(-pow((p.y - 0.850) / 0.055, 2.0)) * smoothstep(0.0, 0.05, p.z);
  return ridge(vec2(p.y * 30.0 + w + sin(a) * 1.1, a * 0.8 + side)) * 0.0080 * at + hip;
}
// Yarn, by the thousandth of a metre. `q`: around and up in metres
float knitted(vec2 q, float w) {
  float u = fract(q.x / w) - 0.5, v = q.y / (w * 0.72) + abs(u) * 1.5;
  return (1.0 - 4.0 * u * u) * (0.55 + 0.45 * cos(6.2831853 * v));
}
float ribbed(vec2 q, float w) { return abs(sin(3.1415927 * q.x / w)); }
float woven(vec2 q, float w) {
  q /= w;
  vec2 i = floor(q), f = fract(q) - 0.5;
  bool over = mod(i.x + i.y, 2.0) < 0.5;
  f = over ? f : f.yx;
  return (1.0 - 3.2 * f.y * f.y) * (0.65 + 0.35 * cos(3.1415927 * f.x));
}
float twilled(vec2 q, float w) { return 0.5 + 0.5 * sin(6.2831853 * (q.x + q.y) / w) * (0.8 + 0.2 * sin(6.2831853 * q.y / w * 1.7)); }
// Leather: little fields with creases between them
float grained(vec2 q, float w) {
  q /= w;
  vec2 i = floor(q), f = fract(q);
  float a = 9.0, b = 9.0;
  for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
    vec2 o = vec2(float(x), float(y)), s = o + vec2(h2(i + o), h2(i + o + 37.0)) - f;
    float d = dot(s, s);
    if (d < a) { b = a; a = d; } else b = min(b, d);
  }
  return smoothstep(0.0, 0.35, sqrt(b) - sqrt(a));
}

void main() {
  vec3 N = normalize(vNormal), V = normalize(uCamPosAlt.xyz - vWorld), L = uSunDirInt.xyz, up = uPlanetUpTime.xyz;
  int m = int(vWear.x + 0.5), limb = int(vWear.w + 0.5);
  float dist = distance(uCamPosAlt.xyz, vWorld);
  float px = dist * 2.0 * uCamFwdFov.w / uProjParams.w / vWear.y;
  vec3 p = vRest;
  bool suit = bits(22, 1) == 1, woman = bits(23, 1) == 1, child = vWear.y < 0.80;
  vec3 skin = SKINS[min(bits(0, 7), 5)], hair = HAIRS[bits(3, 7)], bottom = LEGS[bits(9, 7)];
  vec3 top = vWho.rgb * vWho.rgb * 0.92 + vWho.rgb * 0.05;
  vec3 accent = EXTRA[(bits(9, 7) * 3 + bits(3, 7) + bits(0, 7)) & 7];
  vec3 c = skin;
  // Roughness, how much is thrown back head on, relief in metres, fuzz
  float rough = 0.55, f0 = 0.030, wet = 0.0, high = 0.0, fuzz = 0.0;
  bool flesh = false, strands = false;
  float fine = 1.0 - smoothstep(0.0012, 0.0040, px);

  // Around the limb and up, in metres of cloth
  float ax = limb == 0 || limb > 4 ? p.x : limb < 3 ? abs(p.x) - 0.222 : abs(p.x) - 0.088;
  vec2 q2 = vec2(atan(ax, p.z) * (limb == 0 ? 0.145 : limb == 5 ? 0.190 : limb < 3 ? 0.046 : 0.068), p.y);
  // Over the shoulders the cloth lies the other way, with a seam between
  float yoke = 1.372 + 0.10 * p.z;
  if (m == 2 && p.y > yoke) q2 = p.xz;
  if ((m == 2 || m == 3) && dist < 40.0) high = crease(p, limb) * (suit ? 1.3 : 1.0) * (1.0 - smoothstep(18.0, 40.0, dist));
  float rim = 0.0;
  if (m == 8 && limb == 6 && p.z > 0.02) {
    vec2 q = vec2(p.x / 0.118, (p.y - 1.642) / 0.092);
    float d = (pow(abs(q.x), 2.6) + pow(abs(q.y), 2.6) - 1.0) * 0.040;
    if (d < 0.0) m = 6;
    rim = in1(abs(d - 0.004) - 0.004, max(px, 0.0015));
  }
  if (suit && m != 6) {
    c = vec3(0.70, 0.71, 0.72);
    if (m == 5) c = mix(accent, vec3(0.80, 0.24, 0.02), 0.5);
    else if (m == 4) c = vec3(0.19, 0.20, 0.22);
    else if (m == 0 && limb < 3) c = vec3(0.30, 0.31, 0.34);
    // Rings where the parts of the suit join
    float ring = min(min(abs(p.y - 0.985), limb == 1 || limb == 2 ? abs(p.y - 0.915) : 1.0), limb == 3 || limb == 4 ? abs(p.y - 0.165) : 1.0);
    if (m == 2 || m == 3) c = mix(vec3(0.42, 0.44, 0.47), c, smoothstep(0.012, 0.012 + max(px, 0.002), ring));
    c *= 0.94 + 0.06 * n2(p.xy * 90.0);
    c = mix(c, vec3(0.16, 0.17, 0.19), rim);
    rough = 0.62;
    high += 0.00030 * woven(q2, 0.0032) * seen(0.0032, px);
  } else if (m == 7) {
    flesh = true;
    c = faceColour(p, skin, hair, px, woman, child, wet);
    // Roots of the hair
    float a = abs(atan(p.x, p.z + 0.004));
    float line = a < 0.85 ? mix(1.7120, 1.6930, smoothstep(0.45, 0.85, a)) : a < 1.15 ? mix(1.6930, 1.660, (a - 0.85) / 0.30) : a < 1.8 ? 1.665 : mix(1.668, 1.560, smoothstep(1.8, 2.9, a));
    float root = smoothstep(-0.010, 0.004, p.y - line + 0.010 * (n2(vec2(a * 160.0, p.y * 60.0)) - 0.5));
    c = mix(c, hair, root * (bits(6, 7) == 3 ? 0.55 : 0.95));
    // Oily on nose and brow, dry on the cheeks; pores
    float oily = smoothstep(0.030, 0.008, abs(p.x)) * smoothstep(1.595, 1.610, p.y);
    rough = mix(0.50, 0.37, oily) + 0.10 * (n2(p.xy * 300.0) - 0.5);
    high += (0.00022 * n2(p.xy * 640.0 + p.z * 410.0) + 0.00030 * n2(p.xy * 210.0 + 9.0)) * seen(0.0030, px) * (child ? 0.4 : 1.0) * (1.0 - root);
  } else if (m == 0) {
    flesh = true;
    c = skin * (0.94 + 0.12 * n2(p.xy * 130.0 + p.z * 90.0));
    // Veins and tan: hands and forearms are a little darker and uneven
    c *= 1.0 - 0.07 * n2(p.zy * vec2(26.0, 14.0));
    rough = 0.50;
    high += 0.00024 * n2(p.zy * 520.0 + p.x * 330.0) * seen(0.0030, px);
    if (limb < 3) {
      // Knuckles are redder, nails paler
      c = mix(c, skin * vec3(1.05, 0.76, 0.72), 0.45 * smoothstep(0.80, 0.76, p.y));
    }
    if (limb > 2 && p.y < 0.16 && !woman) { flesh = false; c = vec3(0.58); }
  } else if (m == 1) {
    strands = true;
    float a = atan(p.x, p.z + 0.02);
    float s = n2(vec2(a * 95.0 + p.y * 9.0, p.y * 11.0)) * 0.6 + n2(vec2(a * 260.0, p.y * 23.0)) * 0.4;
    c = hair * mix(1.0, 0.45 + 1.15 * s, 0.35 + 0.65 * fine);
    c = mix(c, vec3(0.42), 0.0);
  } else if (m == 2) {
    float front = smoothstep(0.02, 0.05, p.z), style = rnd(20.0), stuff = rnd(23.0);
    top = mix(vec3(dot(top, vec3(0.30, 0.59, 0.11))), top, 0.86);
    rough = 0.86; f0 = 0.035; fuzz = 0.10;
    c = top;
    bool office = false;
    for (int i = 0; i < 4; i++) {
      vec3 s = i == 0 ? vec3(0.10, 0.13, 0.24) : i == 1 ? vec3(0.07, 0.07, 0.09) : i == 2 ? vec3(0.30, 0.31, 0.34) : vec3(0.42, 0.33, 0.24);
      office = office || distance(s, vWho.rgb) < 0.004;
    }
    float x = abs(p.x), aa = max(px, 0.0012);
    if (office) {
      // Lapels over a white shirt, and a tie for some
      float open = (p.y - 1.130) * 0.235;
      float v = in1(x - open, aa) * front * step(1.130, p.y);
      float lap = in1(abs(x - open - 0.020) - 0.020, aa) * front * step(1.140, p.y);
      c *= 1.0 + 0.22 * lap - 0.55 * in1(abs(x - open - 0.041) - 0.0012, aa) * front * step(1.150, p.y);
      vec3 inner = vec3(0.74, 0.75, 0.77);
      if (!woman) inner = mix(inner, accent, in1(x - (0.012 + 0.018 * (1.44 - p.y)), aa));
      c = mix(c, inner, v);
      if (limb == 0) c *= 1.0 - 0.6 * in1(abs(p.x) - 0.0010, aa) * front * step(p.y, 1.130);
      c = mix(c, c * 0.3, in1(length(vec2(p.x - 0.012, abs(p.y - 1.075) - 0.035)) - 0.0075, aa) * front);
      high += 0.00016 * twilled(q2, 0.0026) * seen(0.0026, px);
      c *= 0.93 + 0.14 * n2(q2 * vec2(900.0, 160.0)) * fine;
      rough = 0.74;
    } else if (style < 0.20) {
      float w = 0.045;
      float s = clamp((abs(fract(p.y / w) - 0.5) * w - 0.011) / max(px, 0.001) + 0.5, 0.0, 1.0);
      c = mix(c, mix(vec3(0.74, 0.73, 0.70), top * 0.35, step(0.45, dot(top, vec3(0.33)))), mix(0.5, s, 1.0 - smoothstep(0.01, 0.03, px)));
      high += 0.00025 * ribbed(q2, 0.0024) * seen(0.0024, px);
    } else if (style < 0.42) {
      // Buttoned shirt with a pocket
      high += 0.00020 * woven(q2, 0.0024) * seen(0.0024, px);
      rough = 0.78; fuzz = 0.05;
      if (limb == 0) {
      c *= 1.0 - 0.30 * in1(abs(abs(p.x) - 0.016) - 0.0008, aa) * front * fine;
      float b = length(vec2(p.x, (fract(p.y / 0.085) - 0.5) * 0.085));
      c = mix(c, vec3(0.70), in1(b - 0.0052, aa) * front);
      vec2 q = abs(vec2(p.x + 0.080, p.y - 1.285)) - vec2(0.040, 0.045);
      c *= 1.0 - 0.35 * in1(abs(max(q.x, q.y)) - 0.0010, aa) * front * fine;
      }
    } else if (style < 0.66) {
      // Jacket: zip, seams at the pockets, darker cuffs
      if (limb == 0) {
        c = mix(c, vec3(0.30), in1(abs(p.x) - 0.0045, aa) * front * (0.6 + 0.4 * step(0.5, fract(p.y * 160.0))));
        float q = abs((p.y - 1.030) - (x - 0.10) * 0.9);
        c *= 1.0 - 0.45 * in1(q - 0.0018, aa) * front * step(0.070, x) * step(x, 0.130);
        c *= mix(0.62, 1.0, smoothstep(0.918, 0.921, p.y));
      } else c *= mix(0.62, 1.0, smoothstep(0.922, 0.925, p.y));
      bool cold = bits(18, 1) == 0;
      if (cold && stuff < 0.36) {
        // Quilted and stuffed with down
        float s = abs(sin(3.1415927 * (p.y - 0.02 * step(0.5, float(limb))) / 0.062));
        high = high * 0.45 + 0.0100 * pow(s, 0.55) + 0.0016 * ridge(vec2(q2.x * 60.0, p.y * 40.0)) * (1.0 - s);
        c *= 0.62 + 0.38 * smoothstep(0.0, 0.30, s);
        rough = 0.44; f0 = 0.040; fuzz = 0.0;
      } else if (cold && stuff < 0.58) {
        // Leather, rubbed bright on the folds
        c = mix(vec3(0.030, 0.022, 0.018), vec3(0.150, 0.066, 0.028), rnd(24.0)) * (0.75 + 0.5 * n2(p.xy * 30.0 + p.z * 21.0));
        high = high * 1.15 + 0.00034 * grained(q2, 0.0042) * seen(0.0042, px);
        rough = 0.40 + 0.14 * n2(q2 * 60.0); f0 = 0.045; fuzz = 0.0;
      } else {
        high += 0.00024 * twilled(q2, 0.0030) * seen(0.0030, px);
        rough = 0.70; fuzz = 0.04;
      }
    } else if (style < 0.80) {
      // Something printed on the chest
      high += 0.00016 * ribbed(q2, 0.0020) * seen(0.0020, px);
      if (limb == 0) {
      vec2 q = (p.xy - vec2(0.0, 1.255)) / 0.075;
      float shape = rnd(21.0) < 0.5 ? length(q) - 0.8 : max(abs(q.x) + abs(q.y) * 0.7 - 0.9, -(length(q) - 0.42));
      c = mix(c, mix(accent, vec3(0.80), step(0.5, rnd(22.0))), in1(shape, aa / 0.075) * front);
      }
    } else {
      // Knitted, with ribs at hem and cuffs
      float w = mix(0.0050, 0.0095, stuff), rib = max(smoothstep(0.952, 0.946, p.y), 1.0 - smoothstep(0.0, 0.004, 1.470 - 0.28 * (p.z + 0.02) - p.y - 0.004));
      float k = mix(knitted(q2, w), ribbed(q2, w * 1.3), rib);
      high += 0.16 * w * k * seen(w, px);
      c *= mix(1.0, 0.70 + 0.38 * k, seen(w, px));
      c *= 1.0 - 0.10 * rib;
      rough = 0.95; fuzz = 0.30;
    }
    // Seams where the sleeves are set in and along the sides, and what wear and washing leave
    float set = limb == 0 ? abs(x - 0.155 - 0.10 * (p.y - 1.30)) + 0.05 * step(p.y, 1.29) : 1.0;
    c *= 1.0 - 0.35 * in1(min(set, abs(p.y - yoke)) - 0.0010, aa) * fine;
    c *= 0.88 + 0.24 * n2(q2 * vec2(14.0, 9.0) + rnd(25.0) * 40.0);
  } else if (m == 3) {
    c = bottom;
    bool jeans = bits(9, 7) == 2;
    if (jeans) {
      // Worn where it rubs
      c *= 0.80 + 0.55 * n2(p.xy * 22.0 + p.z * 13.0) * (0.6 + 0.8 * exp(-pow((p.y - 0.60) / 0.16, 2.0)));
      high += 0.00030 * twilled(q2, 0.0030) * seen(0.0030, px);
      c = mix(c, vec3(0.42, 0.24, 0.09), 0.5 * fine * in1(abs(abs(abs(p.x) - 0.150) - 0.004) - 0.0006, max(px, 0.0008)));
      c *= mix(1.0, 0.80 + 0.4 * h2(floor(vec2((p.x + p.y) * 700.0, (p.x - p.y) * 260.0))), fine * 0.6);
    } else {
      c *= mix(1.0, 0.88 + 0.24 * h2(floor(p.xy * 800.0)), fine * 0.4);
      high += 0.00018 * twilled(q2, 0.0026) * seen(0.0026, px);
    }
    c *= 0.90 + 0.20 * n2(q2 * vec2(12.0, 7.0) + rnd(26.0) * 40.0);
    // Seams down the sides and the pockets
    if (limb > 2) c *= 1.0 - 0.30 * in1(abs(p.z + 0.006) - 0.0011, max(px, 0.0012)) * step(0.10, abs(p.x)) * fine;
    if (limb == 0) c *= 1.0 - 0.45 * in1(abs(p.y - 0.930 + (abs(p.x) - 0.11) * 0.9) - 0.0013, max(px, 0.0012)) * step(0.075, abs(p.x)) * smoothstep(0.0, 0.03, p.z);
    if (limb == 0) c *= 1.0 - 0.45 * in1(abs(p.x) - 0.0012, max(px, 0.001)) * smoothstep(0.03, 0.06, p.z);
    if (abs(p.y - 0.990) < 0.018 && bits(12, 3) == 0) c = mix(c, vec3(0.045, 0.030, 0.022), 0.9);
    rough = 0.84; f0 = 0.035; fuzz = 0.07;
  } else if (m == 4) {
    float kind = rnd(30.0);
    vec3 upper = kind < 0.45 ? vec3(0.035, 0.028, 0.025) : kind < 0.62 ? vec3(0.16, 0.080, 0.038) : kind < 0.85 ? vec3(0.66, 0.65, 0.63) : accent;
    bool sport = kind >= 0.62;
    c = p.y < 0.0245 ? (sport ? vec3(0.62, 0.61, 0.58) : vec3(0.022)) : upper;
    if (sport && p.z > 0.02 && p.z < 0.095 && p.y > 0.055) c = mix(c, vec3(0.72), step(0.5, fract(p.z * 75.0)) * 0.6);
    // Scuffed at toe and heel, creased over the ball of the foot
    c *= 0.80 + 0.40 * n2(p.xz * 60.0 + p.y * 45.0);
    rough = (sport ? 0.72 : 0.30) + 0.22 * n2(p.xz * 34.0 + p.y * 28.0);
    f0 = 0.045;
    if (p.y > 0.0245) high += sport ? 0.00040 * woven(p.xz + p.y * 0.7, 0.0036) * seen(0.0036, px) : 0.00026 * grained(p.xz + p.y * 0.7, 0.0034) * seen(0.0034, px) + 0.0016 * ridge(vec2(p.z * 130.0, p.x * 22.0)) * exp(-pow((p.z - 0.085) / 0.022, 2.0));
  } else if (m == 5) {
    c = accent * (0.90 + 0.20 * n2(p.xy * 60.0 + p.z * 40.0));
    vec2 b = abs(vNormal.y) > 0.8 ? p.xz : vec2(p.x + p.z, p.y);
    if (rnd(27.0) < 0.35) {
      high += 0.00034 * grained(b, 0.0045) * seen(0.0045, px);
      rough = 0.42 + 0.14 * n2(b * 50.0);
    } else {
      float k = woven(b, 0.0034);
      high += 0.00050 * k * seen(0.0034, px);
      c *= mix(1.0, 0.72 + 0.34 * k, seen(0.0034, px));
      rough = 0.80; fuzz = 0.06;
    }
    high += 0.0022 * ridge(b * vec2(16.0, 11.0));
    c *= 0.86 + 0.28 * n2(b * 13.0);
  } else if (m == 6) {
    c = vec3(0.045, 0.030, 0.012); rough = 0.08; f0 = 0.35;
  }

  if (m != 6 && m != 1 && dist < 40.0) N = relief(N, vWorld, high * vWear.y);
  float ndl = dot(N, L), ndv = max(dot(N, V), 0.0);
  float sunH = dot(up, L);
  float night = uCamPosAlt.w > 200.0 ? 0.35 : smoothstep(0.18, -0.06, sunH);
  float sun = dist < 900.0 && ndl > -0.3 ? sampleSunShadow(vWorld + (N * 0.03 + L * 0.05) * vWear.y, N, L) : 1.0;
  vec3 H = normalize(L + V);
  // Light wanders in flesh and comes out red beyond the edge of the shade
  vec3 lit = flesh ? clamp((vec3(ndl) + vec3(0.11, 0.075, 0.065)) / vec3(1.11, 1.075, 1.065), 0.0, 1.0) : vec3(max(ndl, 0.0));
  float shut = 0.35 + 0.65 * vOpen;
  // Light thrown back by the ground and the walls around
  vec3 bounce = vSunLit * vec3(0.105, 0.095, 0.078) * (0.62 - 0.38 * dot(N, up)) * (uCamPosAlt.w > 120.0 ? 0.0 : 1.0);
  vec3 amb = vAmbSky * (0.66 + 0.34 * dot(N, up)) + bounce;
  if (flesh) amb *= mix(vec3(1.0), vec3(1.10, 0.96, 0.92), 0.6);
  float ndh = max(dot(N, H), 0.0), ldh = max(dot(L, H), 0.0), nl = max(ndl, 0.0);
  if (!flesh && !strands) lit *= dullOf(nl, ndv, dot(L, V), rough);
  vec3 col = c * (vSunLit * lit * sun * mix(1.0, shut, 0.35) + amb * shut);
  if (strands) {
    vec3 T = normalize(-up - N * dot(-up, N));
    float th = dot(T, H), s1 = sqrt(max(1.0 - th * th, 0.0));
    float shift = (n2(vec2(atan(p.x, p.z) * 70.0, p.y * 6.0)) - 0.5) * 0.25;
    float th2 = dot(normalize(T + N * (0.12 + shift)), H), s2 = sqrt(max(1.0 - th2 * th2, 0.0));
    col += (vSunLit * sun * smoothstep(-0.1, 0.3, ndl) + vAmbSky * 0.25) * (vec3(0.045) * pow(s1, 90.0) + sqrt(c) * 0.10 * pow(s2, 28.0)) * shut;
  } else {
    rough = mix(clamp(rough, 0.05, 1.0), 0.16, clamp(wet, 0.0, 1.0));
    float spec = glossOf(nl, max(ndv, 0.02), ndh, ldh, rough, f0);
    // Skin has a second, sharper shine on top
    if (flesh) spec = mix(spec, glossOf(nl, max(ndv, 0.02), ndh, ldh, rough * 0.62, f0), 0.30);
    col += (vSunLit * spec * sun + vAmbSky * skyGloss(ndv, rough, f0) * (0.65 + 0.35 * dot(reflect(-V, N), up))) * shut;
    // Fuzz of cloth against the light
    if (fuzz > 0.0) col += mix(vec3(0.5), sqrt(c), 0.8) * fuzz * (vSunLit * fuzzOf(nl, max(ndv, 0.02), ndh, 0.42) * sun + vAmbSky * 0.9 * pow(1.0 - ndv, 3.0)) * shut;
  }
  if (bits(21, 1) == 1) {
    float shine, lamps = lampsOn(vWorld, up, N, V, clamp(rough, 0.25, 1.0), f0, shine);
    col += (c * lamps * 0.40 + (strands ? 0.0 : shine * 0.42)) * LAMPLIGHT * shut;
  }
  if (night > 0.005 && dist < 320.0) col += evalCityLights(vWorld, N, V, 0.55, c) * shut;
  if (m == 6) col += mix(vAmbSky, vSunLit, 0.12) * vec3(0.9, 0.66, 0.30) * (0.25 + 0.75 * pow(1.0 - ndv, 2.0)) * (0.5 + 0.5 * reflect(-V, N).y);
  fragColor = vec4(max(col, vec3(0.0)), 1.0);
}
"#
    )
}
