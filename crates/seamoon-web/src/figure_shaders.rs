//! People made by `seamoon_core::figure`: how they stand, walk and sit, and what skin, hair and cloth look like.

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

// Height of the hips over one stride `g`, which begins as the heel comes down: a gentle wave, highest as the
// body passes over the foot; when running it is highest in the air
float hipsAt(float g, float a, float run) {
  return 0.915 - a * a * mix(0.045 - 0.018 * cos(12.566371 * (g - 0.31)), 0.036 + 0.022 * cos(12.566371 * (g - 0.20)), run);
}
// Turns of hip, knee and ankle. The foot goes its way over the ground, and the leg follows from that
vec3 stride(float g, float far, float run) {
  float a = min(far, 1.35), at = fract(g), stand = mix(0.62, 0.42, run), front = 0.32 * a, back = 0.42 * a;
  float f, x, lift = 0.0;
  if (at < stand) {
    float s = at / stand;
    f = 0.22 * (1.0 - smoothstep(0.0, 0.22, s)) - 0.65 * smoothstep(0.58, 1.0, s);
    x = mix(front, -back, s);
  } else {
    float s = (at - stand) / (1.0 - stand), m = -(front + back) * (1.0 - stand) / stand, s2 = s * s, s3 = s2 * s;
    f = mix(-0.65, 0.22, smoothstep(0.08, 0.80, s)) - run * 0.55 * sin(3.1415927 * s) * (1.0 - s);
    x = mix(-back, front, 3.0 * s2 - 2.0 * s3) + m * (s3 - 2.0 * s2 + s) + m * (s3 - s2);
    lift = sin(3.1415927 * s) * (0.035 + 0.20 * run * (1.25 - s)) * a;
  }
  f *= a;
  float c = cos(f), s = sin(f);
  // On its heel, flat, or on its toes
  float y = max(0.085 * c + 0.055 * s, 0.085 * c - 0.165 * s) + lift;
  if (f < 0.0) x += 0.165 - 0.165 * c - 0.085 * s;
  vec2 d = vec2(x, hipsAt(g, a, run) - y);
  float l = min(length(d), 0.8300), half_ = acos(clamp(l / 0.8318, 0.0, 1.0)), way = atan(d.x, d.y);
  vec3 r;
  r.x = way + half_ - 0.029;
  r.y = 2.0 * half_ - 0.1155;
  r.z = f - r.x + r.y;
  return r;
}

// `pose`: 0 walking, -1 standing, 0..1 sitting down, 2 hands in the lap, 3 typing, 4 eating, 5 hands at work,
// 6 taking things off a shelf, 7..8 sitting down at the wheel of a car, below -2 a stride of its own: reach -pose - 2 at `phase`
vec3 figPose(vec3 p, inout vec3 n, float material, float limb, vec4 woman, vec4 stout, float code, vec3 top, float tall, float pose, float phase, float time) {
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
  vec3 legL = stride(g, far, run), legR = stride(g + 0.5, far, run);
  float down = walks ? hipsAt(g, min(far, 1.35), run) - 0.915 : 0.0;
  // At rest the weight is on one leg, and the other knee gives a little
  if (idle > 0.5) {
    float side = sin(t * 0.21) > 0.0 ? 1.0 : -1.0;
    legL = vec3(0.10, 0.20, 0.10) * max(-side, 0.0);
    legR = vec3(0.10, 0.20, 0.10) * max(side, 0.0);
  }
  // In a car the feet are out ahead
  vec3 seated = car && pose < 9.5 ? vec3(1.75, 1.0, -0.30) : vec3(1.5708, 1.5708, 0.0);
  legL = mix(legL, seated, sit);
  legR = mix(legR, seated, sit);
  vec2 knees = vec2(0.500, 0.012), hips = vec2(0.915, 0.0);
  float yaw = 0.0, wave = cos(6.2831853 * (g + 0.07)) * min(far, 1.4);

  if (limb > 0.5 && limb < 2.5) {
    float s = limb < 1.5 ? -1.0 : 1.0;
    float swing = -s * wave;
    float shoulder = 0.02 + (0.36 * -swing - 0.02) * (1.0 + 0.5 * run), elbow = 0.20 + min(far, 1.0) * (0.16 + 0.16 * max(-swing, 0.0)) + run * 1.15;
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
    vec3 a = (limb < 3.5 ? legL : legR) * clamp(vec3(joint, joint - 1.0, joint - 2.0), 0.0, 1.0);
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
  float lean = min(far, 1.0) * 0.035 + run * 0.13 + (does == 3 || does == 4 ? 0.06 : 0.0);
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
         out vec3 vWorld;\nout vec3 vNormal;\nout vec3 vRest;\nout float vOpen;\nout vec3 vSunLit;\nout vec3 vAmbSky;\nflat out vec4 vWho;\nflat out vec4 vWear;\n\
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
  vec3 p = figPose(aPos, n, aLook.z, aLook.w, aWoman, aStout, iUpPad.w, iTintPad.rgb, iPosScale.w, iTintPad.w, iFwdPhase.w, uPlanetUpTime.w);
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
  if (figBits(iUpPad.w, 21, 1) == 1) vAmbSky = vAmbSky * 0.45 + vec3(0.36, 0.315, 0.255) * (0.80 + 0.30 * dot(normalize(vNormal), up0));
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
  vec3 p = figPose(aPos, n, aLook.z, aLook.w, aWoman, aStout, iUpPad.w, iTintPad.rgb, iPosScale.w, iTintPad.w, iFwdPhase.w, uPlanetUpTime.w);
  gl_Position = uLightVP * vec4(iPosScale.xyz + (right * p.x + trueUp * p.y + fwd * p.z) * iPosScale.w, 1.0);
}
"#
    )
}

pub fn figure_fs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\n{FRAME_UBO_GLSL}\n{SHADOW_COMMON_GLSL}\n{CITY_LIGHT_COMMON_GLSL}\n\
         in vec3 vWorld;\nin vec3 vNormal;\nin vec3 vRest;\nin float vOpen;\nin vec3 vSunLit;\nin vec3 vAmbSky;\nflat in vec4 vWho;\nflat in vec4 vWear;\n\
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
    float line = 1.5745 - 0.0008 * u, y = p.y - line;
    float lip = in1(max(y - up, -y - dn), max(px, 0.0018));
    vec3 lipc = woman && rnd(7.0) < 0.6 ? mix(skin * vec3(0.95, 0.50, 0.48), vec3(0.42, 0.060, 0.075), 0.35 * rnd(8.0) + 0.15) : skin * vec3(0.92, 0.60, 0.56);
    c = mix(c, lipc, lip * 0.80 * fr);
    c *= 1.0 - 0.62 * in1(abs(y) - 0.0007, max(px, 0.0009)) * step(u, 0.995) * min(1.0, 0.0016 / px + 0.3);
    wet = lip * 0.22;
    // Nostrils
    c *= 1.0 - 0.75 * in1(length(vec2((x - 0.0078) * 0.8, p.y - 1.6005)) - 0.0026, max(px, 0.0012)) * smoothstep(0.090, 0.096, p.z);
    // Eyes
    float open = 1.0 - smoothstep(0.985, 0.995, sin(uPlanetUpTime.w * 0.9 + vWear.z * 7.0 + rnd(9.0) * 6.0)) ;
    float ew = child ? 0.0152 : 0.0146, ex = (x - 0.0325) / ew;
    float arch = max(1.0 - ex * ex, 0.0);
    float top = (0.0062 + (child || woman ? 0.0010 : 0.0)) * sqrt(arch) * mix(1.0, 0.8, step(ex, 0.0)) * (open * 1.05 - 0.05) - 0.0010 * (1.0 - open), low = 0.0044 * arch;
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
    float by = p.y - (1.6632 + 0.0038 * sin(bx * 2.3) - 0.0024 * bx) - (rnd(11.0) - 0.5) * 0.003;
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

// Creases of cloth: pulled across the body, bunched where it bends
float crease(vec3 p, int limb) {
  float bent = limb == 0 ? 0.35 + 0.65 * smoothstep(1.16, 0.98, p.y) : limb < 3 ? 0.45 + exp(-pow((p.y - 1.13) / 0.07, 2.0)) : 0.35 + 0.8 * exp(-pow((p.y - 0.50) / 0.09, 2.0)) + 0.9 * smoothstep(0.24, 0.10, p.y);
  float w = n2(vec2(p.x * 9.0 + p.z * 7.0, p.y * 5.0)) * 5.0;
  float a = n2(vec2(p.y * 26.0 + p.x * 16.0 + w, p.z * 9.0 + p.x * 5.0 + 3.0));
  float b = n2(vec2(p.y * 54.0 - p.x * 24.0 + w * 1.7, p.z * 17.0 - p.x * 9.0));
  return (abs(a - 0.5) * 2.0 * 0.0095 + b * 0.0035) * bent;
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
  float gloss = 0.10, sharp = 18.0, wet = 0.0, soft = 0.0, sheen = 0.0;
  bool flesh = false, strands = false;
  float fine = 1.0 - smoothstep(0.0012, 0.0040, px);

  if ((m == 2 || m == 3) && dist < 26.0) {
    float h = crease(p, limb) * (suit ? 1.4 : 1.0) * (1.0 - smoothstep(12.0, 26.0, dist));
    vec3 dx = dFdx(vWorld), dy = dFdy(vWorld);
    vec3 r1 = cross(dy, N), r2 = cross(N, dx);
    float det = dot(dx, r1);
    vec3 g = sign(det) * (dFdx(h) * r1 + dFdy(h) * r2);
    N = normalize(abs(det) * N - clamp(g, -0.9 * abs(det), 0.9 * abs(det)));
  }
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
    gloss = 0.14;
  } else if (m == 7) {
    flesh = true;
    c = faceColour(p, skin, hair, px, woman, child, wet);
    // Roots of the hair
    float a = abs(atan(p.x, p.z + 0.004));
    float line = a < 0.85 ? mix(1.7120, 1.6930, smoothstep(0.45, 0.85, a)) : a < 1.15 ? mix(1.6930, 1.660, (a - 0.85) / 0.30) : a < 1.8 ? 1.665 : mix(1.668, 1.560, smoothstep(1.8, 2.9, a));
    float root = smoothstep(-0.010, 0.004, p.y - line + 0.010 * (n2(vec2(a * 160.0, p.y * 60.0)) - 0.5));
    c = mix(c, hair, root * (bits(6, 7) == 3 ? 0.55 : 0.95));
  } else if (m == 0) {
    flesh = true;
    c = skin * (0.94 + 0.12 * n2(p.xy * 130.0 + p.z * 90.0));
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
    float front = smoothstep(0.02, 0.05, p.z), style = rnd(20.0);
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
      sheen = 0.05;
    } else if (style < 0.20) {
      float w = 0.045;
      float s = clamp((abs(fract(p.y / w) - 0.5) * w - 0.011) / max(px, 0.001) + 0.5, 0.0, 1.0);
      c = mix(c, mix(vec3(0.74, 0.73, 0.70), top * 0.35, step(0.45, dot(top, vec3(0.33)))), mix(0.5, s, 1.0 - smoothstep(0.01, 0.03, px)));
    } else if (style < 0.42 && limb == 0) {
      // Buttoned shirt with a pocket
      c *= 1.0 - 0.30 * in1(abs(abs(p.x) - 0.016) - 0.0008, aa) * front * fine;
      float b = length(vec2(p.x, (fract(p.y / 0.085) - 0.5) * 0.085));
      c = mix(c, vec3(0.70), in1(b - 0.0052, aa) * front);
      vec2 q = abs(vec2(p.x + 0.080, p.y - 1.285)) - vec2(0.040, 0.045);
      c *= 1.0 - 0.35 * in1(abs(max(q.x, q.y)) - 0.0010, aa) * front * fine;
    } else if (style < 0.66) {
      // Jacket: zip, seams at the pockets, darker cuffs
      if (limb == 0) {
        c = mix(c, vec3(0.30), in1(abs(p.x) - 0.0045, aa) * front * (0.6 + 0.4 * step(0.5, fract(p.y * 160.0))));
        float q = abs((p.y - 1.030) - (x - 0.10) * 0.9);
        c *= 1.0 - 0.45 * in1(q - 0.0018, aa) * front * step(0.070, x) * step(x, 0.130);
        c *= mix(0.62, 1.0, smoothstep(0.918, 0.921, p.y));
      } else c *= mix(0.62, 1.0, smoothstep(0.922, 0.925, p.y));
      sheen = 0.12;
    } else if (style < 0.80 && limb == 0) {
      // Something printed on the chest
      vec2 q = (p.xy - vec2(0.0, 1.255)) / 0.075;
      float shape = rnd(21.0) < 0.5 ? length(q) - 0.8 : max(abs(q.x) + abs(q.y) * 0.7 - 0.9, -(length(q) - 0.42));
      c = mix(c, mix(accent, vec3(0.80), step(0.5, rnd(22.0))), in1(shape, aa / 0.075) * front);
    }
    // Weave
    c *= mix(1.0, 0.86 + 0.28 * h2(floor(vec2(atan(p.x, p.z) * 0.13 * 900.0, p.y * 900.0))), fine * 0.5);
    gloss = 0.035 + sheen; sharp = 9.0; soft = 0.12;
  } else if (m == 3) {
    c = bottom;
    bool jeans = bits(9, 7) == 2;
    if (jeans) {
      // Worn where it rubs
      c *= 0.80 + 0.55 * n2(p.xy * 22.0 + p.z * 13.0) * (0.6 + 0.8 * exp(-pow((p.y - 0.60) / 0.16, 2.0)));
      c = mix(c, vec3(0.42, 0.24, 0.09), 0.5 * fine * in1(abs(abs(abs(p.x) - 0.150) - 0.004) - 0.0006, max(px, 0.0008)));
      c *= mix(1.0, 0.80 + 0.4 * h2(floor(vec2((p.x + p.y) * 700.0, (p.x - p.y) * 260.0))), fine * 0.6);
    } else c *= mix(1.0, 0.88 + 0.24 * h2(floor(p.xy * 800.0)), fine * 0.4);
    if (limb == 0) c *= 1.0 - 0.45 * in1(abs(p.x) - 0.0012, max(px, 0.001)) * smoothstep(0.03, 0.06, p.z);
    if (abs(p.y - 0.990) < 0.018 && bits(12, 3) == 0) c = mix(c, vec3(0.045, 0.030, 0.022), 0.9);
    gloss = 0.03; sharp = 8.0; soft = 0.10;
  } else if (m == 4) {
    float kind = rnd(30.0);
    vec3 upper = kind < 0.45 ? vec3(0.035, 0.028, 0.025) : kind < 0.62 ? vec3(0.16, 0.080, 0.038) : kind < 0.85 ? vec3(0.66, 0.65, 0.63) : accent;
    bool sport = kind >= 0.62;
    c = p.y < 0.0245 ? (sport ? vec3(0.62, 0.61, 0.58) : vec3(0.022)) : upper;
    if (sport && p.z > 0.02 && p.z < 0.095 && p.y > 0.055) c = mix(c, vec3(0.72), step(0.5, fract(p.z * 75.0)) * 0.6);
    gloss = sport ? 0.05 : 0.30; sharp = sport ? 12.0 : 40.0;
  } else if (m == 5) {
    c = accent * (0.90 + 0.20 * n2(p.xy * 60.0 + p.z * 40.0));
    c *= mix(1.0, 0.82 + 0.36 * h2(floor(vec2(p.x + p.z, p.y) * 520.0)), fine * 0.5);
    gloss = 0.07; sharp = 14.0; soft = 0.05;
  } else if (m == 6) {
    c = vec3(0.045, 0.030, 0.012); gloss = 1.2; sharp = 260.0;
  }

  float ndl = dot(N, L), ndv = max(dot(N, V), 0.0);
  float sunH = dot(up, L);
  float night = uCamPosAlt.w > 200.0 ? 0.35 : smoothstep(0.18, -0.06, sunH);
  float sun = dist < 900.0 && ndl > -0.3 ? sampleSunShadow(vWorld, N, L) : 1.0;
  vec3 H = normalize(L + V);
  // Light wanders in flesh and comes out red beyond the edge of the shade
  vec3 lit = flesh ? clamp((vec3(ndl) + vec3(0.11, 0.075, 0.065)) / vec3(1.11, 1.075, 1.065), 0.0, 1.0) : vec3(max(ndl, 0.0));
  float shut = 0.35 + 0.65 * vOpen;
  // Light thrown back by the ground and the walls around
  vec3 bounce = vSunLit * vec3(0.105, 0.095, 0.078) * (0.62 - 0.38 * dot(N, up)) * (uCamPosAlt.w > 120.0 ? 0.0 : 1.0);
  vec3 amb = vAmbSky * (0.66 + 0.34 * dot(N, up)) + bounce;
  if (flesh) amb *= mix(vec3(1.0), vec3(1.10, 0.96, 0.92), 0.6);
  vec3 col = c * (vSunLit * lit * sun * mix(1.0, shut, 0.35) + amb * shut);
  if (strands) {
    vec3 T = normalize(-up - N * dot(-up, N));
    float th = dot(T, H), s1 = sqrt(max(1.0 - th * th, 0.0));
    float shift = (n2(vec2(atan(p.x, p.z) * 70.0, p.y * 6.0)) - 0.5) * 0.25;
    float th2 = dot(normalize(T + N * (0.12 + shift)), H), s2 = sqrt(max(1.0 - th2 * th2, 0.0));
    col += (vSunLit * sun * smoothstep(-0.1, 0.3, ndl) + vAmbSky * 0.25) * (vec3(0.045) * pow(s1, 90.0) + sqrt(c) * 0.10 * pow(s2, 28.0)) * shut;
  } else {
    float f = 0.04 + 0.96 * pow(1.0 - ndv, 5.0);
    float spec = pow(max(dot(N, H), 0.0), mix(sharp, 120.0, clamp(wet, 0.0, 1.0))) * (gloss + wet * 0.55) * max(ndl, 0.0) * sun;
    col += vSunLit * spec + vAmbSky * f * (gloss * (flesh ? 0.8 : 1.6) + wet * 0.5) * shut;
    // Fuzz of cloth against the light
    col += c * vAmbSky * soft * 3.0 * pow(1.0 - ndv, 3.0) * shut;
  }
  if (night > 0.005 && dist < 320.0) col += evalCityLights(vWorld, N, V, 0.55, c) * shut;
  if (m == 6) col += mix(vAmbSky, vSunLit, 0.12) * vec3(0.9, 0.66, 0.30) * (0.25 + 0.75 * pow(1.0 - ndv, 2.0)) * (0.5 + 0.5 * reflect(-V, N).y);
  fragColor = vec4(max(col, vec3(0.0)), 1.0);
}
"#
    )
}
