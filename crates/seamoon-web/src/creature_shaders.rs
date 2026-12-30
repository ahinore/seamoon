//! Animals made by `seamoon_core::creature`: how they walk, trot, gallop and graze, and what their coats look like.

use crate::shaders::{ATMO_COMMON_GLSL, CITY_LIGHT_COMMON_GLSL, DEEP_GLSL, FRAME_UBO_GLSL, NATURE_COMMON_GLSL, PERIODIC_NOISE_GLSL, SHADOW_COMMON_GLSL};
use crate::materials::MATERIAL_GLSL;

/// Numbers, soft noise and cells in space.
pub const NOISE3_GLSL: &str = r#"
float h3(vec3 p) { p = fract(p * vec3(0.1031, 0.1130, 0.0973)); p += dot(p, p.yzx + 33.33); return fract((p.x + p.y) * p.z); }
float n3(vec3 p) {
  vec3 i = floor(p), f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(mix(h3(i), h3(i + vec3(1, 0, 0)), f.x), mix(h3(i + vec3(0, 1, 0)), h3(i + vec3(1, 1, 0)), f.x), f.y),
             mix(mix(h3(i + vec3(0, 0, 1)), h3(i + vec3(1, 0, 1)), f.x), mix(h3(i + vec3(0, 1, 1)), h3(i + vec3(1, 1, 1)), f.x), f.y), f.z);
}
// Distance to the borders of cells, and a number for each
vec2 cells(vec3 p) {
  vec3 i = floor(p), f = fract(p);
  float a = 9.0, b = 9.0, id = 0.0;
  for (int z = -1; z <= 1; z++) for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
    vec3 o = vec3(x, y, z), c = i + o;
    vec3 r = o + 0.15 + 0.7 * vec3(h3(c), h3(c + 17.0), h3(c + 41.0)) - f;
    float d = dot(r, r);
    if (d < a) { b = a; a = d; id = h3(c + 7.0); } else if (d < b) b = d;
  }
  return vec2(sqrt(b) - sqrt(a), id);
}

"#;

/// Places are `(ahead, up)`; `uF` is `creature::Facts`.
const MOVE_GLSL: &str = r#"
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec4 aLook;
layout(location = 3) in vec4 iPosSize;
layout(location = 4) in vec4 iFwdCode;
layout(location = 5) in vec4 iUpPhase;
layout(location = 6) in vec4 aCoat;
uniform vec4 uF[16];

vec2 spin(vec2 v, vec2 r) { return vec2(v.x * r.x - v.y * r.y, v.x * r.y + v.y * r.x); }
vec2 angle(float a) { return vec2(cos(a), sin(a)); }
vec2 between(vec2 a, vec2 b) { return normalize(vec2(dot(a, b), a.x * b.y - a.y * b.x)); }

vec3 creaturePose(vec3 p, inout vec3 n, float speed, float phase, float size, float t) {
  float hip = uF[7].x, gait = uF[7].y, limb = aLook.z, j = aLook.w;
  float seed = fract(iUpPhase.w * 0.0 + dot(floor(iPosSize.www * 977.0), vec3(0.137, 0.271, 0.419)));
  float fr = speed * speed / (9.8 * hip * size);
  float run = smoothstep(0.35, 0.80, fr), gal = smoothstep(1.8, 3.2, fr), go = smoothstep(0.0, 0.25, speed);
  if (gait == 1.0) { run = 1.0; gal = 1.0; }
  if (gait == 2.0) gal *= 0.0;
  float duty = mix(mix(0.66, 0.46, run), 0.30, gal);
  float reach = min(0.5 * duty * hip * max(2.3 * pow(fr, 0.3), 0.55), 0.42 * hip) * go;
  float turnOf = phase / 6.2831853;
  float feed = uF[6].x == 0.0 ? 0.0 : (1.0 - go) * smoothstep(-0.25, 0.35, sin(t * 0.21 + seed * 40.0));
  // The body dips over spread legs, swings in a gallop and leans down to feed
  float drop = -0.20 * reach * reach / hip + go * hip * (run * (1.0 - gal) * 0.022 * sin(phase * 2.0) + gal * (gait == 1.0 ? 0.22 : 0.045) * sin(phase + 0.9));
  float pitch = go * gal * (gait == 1.0 ? 0.22 : 0.075) * cos(phase + 0.3) - feed * uF[13].z;
  vec2 pr = angle(pitch), mid = mix(vec2(0.0, hip * 1.15), uF[0].zw, feed);
#define BODY(q) (mid + spin((q) - mid, pr) + vec2(0.0, drop))
  vec2 q = p.zy, m = n.zy;
  if (limb > 0.5 && limb < 4.5) {
    bool front = limb < 2.5;
    vec2 J[5];
    for (int i = 0; i < 5; i++) J[i] = front ? uF[i].xy : uF[i].zw;
    float off = front ? (limb < 1.5 ? mix(mix(0.25, 0.50, run), 0.50, gal) : mix(mix(0.75, 1.00, run), 0.62, gal)) : (limb < 3.5 ? 0.0 : mix(0.5, 0.12, gal));
    if (gait == 1.0) off = front ? 0.45 + 0.06 * (limb - 1.0) : 0.0;
    float ph = fract(turnOf + off);
    float x, lift = 0.0, curl = 0.0;
    if (ph < duty) {
      float s = ph / duty;
      x = reach * (1.0 - 2.0 * s);
      curl = -0.55 * smoothstep(0.72, 1.0, s) * go;
      lift = -curl * hip * 0.035;
    } else {
      float s = (ph - duty) / (1.0 - duty), a = sin(3.14159 * s);
      x = reach * (2.0 * s * s * (3.0 - 2.0 * s) - 1.0);
      lift = hip * mix(0.075, 0.20, max(run * 0.5, gal)) * a * go;
      curl = (-0.55 * (1.0 - smoothstep(0.0, 0.5, s)) - 0.95 * a) * go;
    }
    vec2 foot = J[3] + vec2(x, lift);
    float th = pitch + (front ? 0.50 : 0.55) * x / hip + (front ? 0.7 : 1.1) * lift / hip;
    vec2 r1 = angle(th), s0 = BODY(J[0]), e0 = s0 + spin(J[1] - J[0], r1);
    vec2 ek = J[2] - J[1], kf = J[3] - J[2], ef = J[3] - J[1];
    float a = length(ek), b = length(kf);
    vec2 way = foot - e0;
    float d = length(way), dm = clamp(d, abs(a - b) + 0.01, (a + b) * 0.9985);
    way /= d;
    foot = e0 + way * dm;
    float ca = clamp((a * a + dm * dm - b * b) / (2.0 * a * dm), -1.0, 1.0);
    float side = ef.x * ek.y - ef.y * ek.x >= 0.0 ? 1.0 : -1.0;
    vec2 k0 = e0 + a * (way * ca + vec2(-way.y, way.x) * side * sqrt(1.0 - ca * ca));
    vec2 r2 = between(ek, k0 - e0), r3 = between(kf, foot - k0), r4 = angle(curl);
    vec2 A[5], R[5], O[5];
    O[0] = mid; A[0] = mid + vec2(0.0, drop); R[0] = pr;
    O[1] = J[0]; A[1] = s0; R[1] = r1;
    O[2] = J[1]; A[2] = e0; R[2] = r2;
    O[3] = J[2]; A[3] = k0; R[3] = r3;
    O[4] = J[3]; A[4] = foot; R[4] = r4;
    int i = int(min(floor(j), 3.0));
    float w = clamp(j - float(i), 0.0, 1.0);
    vec2 q0 = A[i] + spin(q - O[i], R[i]), q1 = A[i + 1] + spin(q - O[i + 1], R[i + 1]);
    q = mix(q0, q1, w);
    m = mix(spin(m, R[i]), spin(m, R[i + 1]), w);
  } else {
    float sway = 0.0;
    vec2 pivot = vec2(0.0);
    if (limb > 6.5) {
      float g = 0.30 * sin(t * 0.7 + seed * 9.0) * j * j + 0.10 * go * sin(phase * 2.0) * j;
      q = uF[13].xy + spin(q - uF[13].xy, angle(g));
      m = spin(m, angle(g));
      p.x += 0.10 * hip * j * j * sin(t * 0.53 + seed * 5.0);
      j = 2.0;
      limb = 5.0;
    }
    if (limb > 5.5) {
      pivot = uF[6].zw;
      float up = (run * 0.55 + gal * 0.35) * smoothstep(0.0, 0.4, j);
      q = pivot + spin(q - pivot, angle(-up));
      m = spin(m, angle(-up));
      sway = (0.22 * sin(t * 1.7 + seed * 17.0 - j * 1.4) * (0.4 + 0.6 * sin(t * 0.31 + seed * 5.0)) + 0.10 * go * sin(phase)) * j;
    } else if (limb > 4.5) {
      float w = smoothstep(0.0, mix(0.9, 0.62, feed), j), h = clamp(j - 1.0, 0.0, 1.0);
      vec2 poll = uF[5].zw;
      pivot = uF[5].xy;
      float nod = 0.035 * go * sin(phase * 2.0 + 0.5) * (1.0 - gal) - 0.10 * gal * cos(phase);
      vec2 r = angle(-(feed * uF[6].y + nod - 0.10 * gal) * h);
      q = poll + spin(q - poll, r);
      m = spin(m, r);
      r = angle(-(feed * uF[6].x + nod + 0.08 * gal + 0.08 * run + 0.035 * sin(t * 0.37 + seed * 11.0) * (1.0 - go)) * w);
      q = pivot + spin(q - pivot, r);
      m = spin(m, r);
      sway = (1.0 - feed * 0.7) * (1.0 - run) * 0.42 * sin(t * 0.29 + seed * 21.0) * smoothstep(0.1, 0.8, sin(t * 0.13 + seed * 13.0)) * w * w + feed * 0.10 * sin(t * 0.6 + seed) * w;
    } else {
      p.x *= 1.0 + 0.012 * sin(t * (1.6 + 3.0 * run) + seed * 9.0);
    }
    if (sway != 0.0) {
      vec2 r = angle(sway), v = spin(vec2(p.x, q.x - pivot.x), r), nn = spin(vec2(n.x, m.x), r);
      p.x = v.x; q.x = pivot.x + v.y;
      n.x = nn.x; m.x = nn.y;
    }
    q = BODY(q);
    m = spin(m, pr);
  }
  n = normalize(vec3(n.x, m.y, m.x));
  return vec3(p.x, q.y, q.x);
}

vec3 creaturePlace(inout vec3 n, float shell) {
  float speed = floor(iFwdCode.w / 32768.0) / 16.0;
  vec3 p = creaturePose(aPos, n, speed, iUpPhase.w, iPosSize.w, uPlanetUpTime.w);
  // Hair stands off the skin and sinks under its weight
  p += n * aCoat.y * shell;
  p.y -= aCoat.y * shell * shell * 0.55;
  vec3 right = normalize(cross(iFwdCode.xyz, iUpPhase.xyz));
  vec3 up = cross(right, iFwdCode.xyz);
  n = right * n.x + up * n.y + iFwdCode.xyz * n.z;
  return iPosSize.xyz + (right * p.x + up * p.y + iFwdCode.xyz * p.z) * iPosSize.w;
}
"#;

pub fn creature_vs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\n{FRAME_UBO_GLSL}\n{MOVE_GLSL}\n{DEEP_GLSL}\n\
         uniform sampler2D uTransmittanceLut;\nuniform sampler2D uMultiScatterLut;\nuniform float uShell;\n\
         out vec3 vWorld;\nout vec3 vNormal;\nout vec3 vRest;\nout vec3 vRestN;\nout vec4 vCoat;\nout vec2 vLight;\nflat out vec2 vWhat;\nflat out vec3 vSunLit;\nflat out vec3 vAmbSky;\nflat out vec3 vHue;\n\
         {ATMO_COMMON_GLSL}\n{PERIODIC_NOISE_GLSL}\n{NATURE_COMMON_GLSL}\n{}",
        r#"
void main() {
  if (uShell > 0.0 && aCoat.y < 0.0006) {
    gl_Position = vec4(0.0, 0.0, -2.0, 1.0);
    return;
  }
  vec3 n = aNormal;
  vec3 wPos = creaturePlace(n, uShell);
  vWorld = wPos;
  vNormal = n;
  vRest = aPos;
  vRestN = aNormal;
  vCoat = aCoat;
  vLight = vec2(aLook.x, aLook.w);
  vWhat = aLook.yz;
  float k = mod(iFwdCode.w, 32768.0);
  vHue = vec3(mod(k, 32.0), floor(mod(k, 1024.0) / 32.0), floor(k / 1024.0)) / 15.5;
  // The light is the same for all of it
  vec3 up = uPlanetUpTime.xyz, sunDir = uSunDirInt.xyz;
  float camAltKm = uCamPosAlt.w;
  vec3 roKm = up * (ATMO_RE + max(camAltKm, 0.01)) + (iPosSize.xyz - uCamPosAlt.xyz) * 0.001;
  float rKm = max(length(roKm), ATMO_RE + 0.01), sunH = dot(up, sunDir), dayAmt = smoothstep(-0.14, 0.14, sunH);
  vec3 dim = seaDim(wPos);
  vSunLit = sampleTransmittance(uTransmittanceLut, rKm, sunH) * uSunDirInt.w * 0.135 * evalCloudShadow(roKm, up, sunDir, uPlanetUpTime.w, uFlags.y, camAltKm) * dim;
  vAmbSky = (max(sampleMultiScatter(uMultiScatterLut, rKm, sunH) * uSunDirInt.w * 0.50, vec3(0.003, 0.005, 0.011)) * (0.08 + 0.92 * dayAmt) + nightLight(up, dayAmt)) * dim;
  gl_Position = uViewProj * vec4(wPos, 1.0);
}
"#
    )
}

pub fn shadow_creature_vs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\n{FRAME_UBO_GLSL}\n{MOVE_GLSL}\nuniform mat4 uLightVP;\n{}",
        r#"
void main() {
  vec3 n = aNormal;
  gl_Position = uLightVP * vec4(creaturePlace(n, 0.0) - n * 0.007 * uF[7].w * iPosSize.w, 1.0);
}
"#
    )
}

pub fn creature_fs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\n{FRAME_UBO_GLSL}\n{SHADOW_COMMON_GLSL}\n{CITY_LIGHT_COMMON_GLSL}\n{DEEP_GLSL}\n\
         in vec3 vWorld;\nin vec3 vNormal;\nin vec3 vRest;\nin vec3 vRestN;\nin vec4 vCoat;\nin vec2 vLight;\nflat in vec2 vWhat;\nflat in vec3 vSunLit;\nflat in vec3 vAmbSky;\nflat in vec3 vHue;\n\
         uniform vec4 uF[16];\nuniform float uShell;\nuniform float uHairy;\nout vec4 fragColor;\n{NOISE3_GLSL}\n{MATERIAL_GLSL}\n{}",
        r#"
// Where a direction along the animal at rest points now
vec3 posed(vec3 rest) {
  vec3 rx = dFdx(vRest), ry = dFdy(vRest);
  float a = dot(rx, rx), b = dot(rx, ry), d = dot(ry, ry), e = dot(rest, rx), f = dot(rest, ry);
  return (dFdx(vWorld) * (d * e - b * f) + dFdy(vWorld) * (a * f - b * e)) / max(a * d - b * b, 1e-20);
}
float stripe(float f, float less) {
  float w = clamp(length(vec2(dFdx(f), dFdy(f))), 0.02, 1.0);
  return smoothstep(0.50 - w, 0.50 + w, abs(fract(f * 0.5) - 0.5) * 2.0 + 0.05 - less);
}

void main() {
  int mat = int(vWhat.x + 0.5), limb = int(vWhat.y + 0.5);
  float dist = distance(vWorld, uCamPosAlt.xyz), tall = uF[7].w, y = vRest.y / tall;
  float pattern = uF[7].z;
  bool leg = limb > 0 && limb < 5;
  if (leg && mat == 0 && pattern != 9.0 && vRest.y < (limb > 2 ? uF[4].w : uF[4].y)) mat = 2;
  vec3 p = vRest, rn = normalize(vRestN);
  float px = max(length(fwidth(p)), 1e-5);
  float hair = vCoat.y;

  // Which way the hair lies: back along the trunk, down the legs, along the neck from the head
  vec3 lie = leg ? vec3(0.0, -1.0, -0.12) : limb == 6 || mat == 6 ? vec3(0.0, -1.0, -0.2) : normalize(vec3(0.0, -0.45, -0.9));
  vec3 way = normalize(lie);
  lie = normalize(lie - rn * dot(lie, rn) + 1e-4);
  float near = uHairy * (1.0 - smoothstep(0.70, 1.0, dist / max(uHairy, 0.01)) ) / max(uHairy, 0.01);
  if (uShell > 0.0) {
    if (hair < 0.0006 || mat == 7) discard;
    float cell = clamp(hair * 0.075, 0.0011, 0.0034) * (mat == 6 ? 1.15 : 1.0);
    // Strands lean the way the hair lies, in locks
    float lock_ = n3(p * 0.55 / (cell * 7.0));
    vec3 root = p - (lie * (0.75 + 0.5 * lock_) + vec3(0.35 * (lock_ - 0.5))) * hair * uShell * 1.1;
    // Askew, so that no rows show
    vec3 q = mat3(0.36, 0.48, -0.80, -0.80, 0.60, 0.0, 0.48, 0.64, 0.60) * root / cell;
    float id = h3(floor(q)), long_ = 0.45 + 0.55 * h3(floor(q) + 9.0);
    float r = length(fract(q) - 0.5 - 0.36 * (vec3(id, h3(floor(q) + 3.0), h3(floor(q) + 5.0)) - 0.5));
    float blur = smoothstep(0.7, 2.2, px / cell);
    float thick = mix(0.62 * (1.0 - uShell / long_), 0.62 * (1.0 - uShell * 1.05), blur);
    float in_ = mix(step(r, thick) * step(uShell, long_), step(id, 1.0 - uShell * 1.02), blur);
    if (in_ * near < 0.5 && !(near > 0.02 && in_ > 0.5 && id < near)) discard;
  }

  vec3 N = normalize(vNormal), V = normalize(uCamPosAlt.xyz - vWorld), L = uSunDirInt.xyz, up = uPlanetUpTime.xyz;
  if (dot(N, V) < 0.0 && mat != 0) N = -N;
  float along = vCoat.x, head = clamp((along - (uF[10].w + uF[15].x)) / max(uF[11].w - uF[10].w, 1e-3), 0.0, 1.0);
  vec3 c = uF[8].rgb;
  // How rough it is, and how much of its gloss is left by what lies on it
  float soft = 1.0, rough = 0.6, clean = 1.0, lift_ = 0.0, tuft_ = 0.0;
  float mott = n3(p * 7.0 / tall), fine = 1.0 - smoothstep(0.004, 0.012, px);
  if (mat == 0 || mat == 6 || mat == 7) {
    float edge = (n3(p * 26.0 / tall) - 0.5) * 0.30;
    float below = smoothstep(uF[8].w + 0.22, uF[8].w - 0.22, rn.y + edge * 0.7);
    if (leg) below *= smoothstep(0.42, 0.62, y);
    if (limb == 0) below *= smoothstep(0.80, 0.66, y + edge * 0.2);
    if (limb == 6) below = 0.0;
    c = mix(c, uF[9].rgb, below);
    // Darker along the back
    c *= mix(1.0, 0.80, smoothstep(0.55, 0.98, rn.y) * step(3.5, abs(pattern - 3.0) + 3.0));
    if (leg) c = mix(c, uF[10].rgb, smoothstep(uF[9].w + 0.09 * tall, uF[9].w - 0.09 * tall, p.y + edge * 0.10 * tall));
    if (pattern == 1.0) {
      // Zebra: bands across trunk and neck that swing round over the haunch and lie level on the legs
      float k = 19.5 / tall, z = limb == 5 ? along : p.z;
      float wob = (n3(p * 5.5 / tall) - 0.5) * 1.5 + (n3(p * 15.0 / tall) - 0.5) * 0.35;
      vec2 d = vec2(z, p.y) - vec2(-0.10, 0.45) * tall;
      float f = d.x < 0.0 ? atan(d.x, max(d.y, 0.02 * tall)) * k * 0.36 * tall : d.x * k;
      if (limb == 5) f += head * 2.0 + head * abs(p.x) / tall * 60.0;
      float low = p.y * k * 1.5 + 1.0, legs = leg ? smoothstep(0.02, -0.02, y - (limb > 2 ? 0.50 : 0.56) + edge * 0.10) : 0.0;
      float under = 0.25 * smoothstep(-0.55, -0.95, rn.y) * (leg ? 0.0 : 1.0);
      float dark = mix(stripe(f + wob, under), stripe(low + wob * 0.6, 0.0), legs);
      c = mix(c, vec3(0.030, 0.026, 0.026), dark * (1.0 - smoothstep(0.72, 0.86, head)));
      if (mat == 6 && limb == 6) c = vec3(0.03);
    } else if (pattern == 2.0) {
      // Giraffe: brown fields with light seams, smaller towards head and feet
      float small_ = leg ? mix(16.0, 8.5, smoothstep(0.35, 0.62, y)) : mix(8.0, 19.0, head);
      vec2 g = cells(vec3(p.x, p.y * 0.85, p.z) * small_ / tall + (n3(p * 22.0 / tall) - 0.5) * 0.35);
      float field = smoothstep(0.05, 0.13, g.x - smoothstep(0.30, 0.55, head) * 0.25 - (leg ? smoothstep(0.45, 0.30, y) : 0.0));
      vec3 brown = uF[8].rgb * (0.72 + 0.65 * g.y) * (0.90 + 0.35 * smoothstep(0.4, 0.05, g.x));
      c = mix(uF[9].rgb, brown, field * (1.0 - smoothstep(-0.6, -0.9, rn.y)));
    } else if (pattern == 4.0 && !leg && limb == 0) {
      float line = smoothstep(uF[8].w - 0.04, uF[8].w + 0.06, rn.y + edge * 0.4) * smoothstep(uF[8].w + 0.44, uF[8].w + 0.32, rn.y + edge * 0.4);
      c = mix(c, vec3(0.085, 0.045, 0.026), line * smoothstep(uF[15].y - 0.1, uF[15].y + 0.15, p.z) * 0.92);
    } else if (pattern == 5.0) {
      // Wolves and foxes: grizzled saddle, pale cheeks and throat
      if (limb == 5) {
        float cheek = smoothstep(0.10, -0.35, rn.y + edge) * smoothstep(-0.02, 0.10, head + 0.1);
        c = mix(c, uF[9].rgb, cheek * 0.9);
        c = mix(c, uF[8].rgb * 0.75, smoothstep(0.45, 0.6, head) * smoothstep(0.1, 0.6, rn.y) * 0.6);
      }
      if (limb == 0 && uF[8].r < 0.35) c = mix(c, uF[8].rgb * 0.42, smoothstep(0.25, 0.75, rn.y + edge) * 0.65);
      if (mat == 0 && limb == 5 && vCoat.w == 0.0 && vCoat.z > 0.55) c *= mix(1.0, 0.18, step(0.35, uF[8].r));
    } else if (pattern == 6.0) c = mix(c, uF[12].rgb, smoothstep(0.35, 0.75, head) * 0.8);
    else if (pattern == 7.0) c = mix(c, uF[9].rgb, smoothstep(0.62, 0.80, head) * smoothstep(0.3, -0.3, rn.y) * 0.9);
    else if (pattern == 8.0 && limb == 5) c = mix(c, uF[11].rgb, smoothstep(0.40, 0.47, head + edge * 0.1 - 0.35 * smoothstep(0.10, 0.17, (p.y - uF[13].y) / tall)));
    if (pattern < 7.5) {
      float lips = smoothstep(0.80, 0.93, head + edge * 0.06) * (limb == 5 ? 1.0 : 0.0);
      if (pattern >= 5.0) lips = smoothstep(pattern == 7.0 ? 0.925 : 0.90, pattern == 7.0 ? 0.95 : 0.93, head) * (limb == 5 ? 1.0 : 0.0) * smoothstep(-0.025, 0.005, (p.y - uF[13].y) / tall - abs(p.x) / tall * 1.1 + 0.018);
      c = mix(c, uF[11].rgb, lips);
      rough = mix(rough, 0.36, lips);
      soft = 1.0 - lips * 0.8;
    }
    if (mat != 7) c = mix(c, uF[12].rgb, clamp(vCoat.z, 0.0, 1.0) * (mat == 6 ? 1.0 : limb == 5 && vLight.y > 1.9 ? 0.0 : 1.0));
    if (mat == 7) {
      float inner = smoothstep(0.15, 0.40, vCoat.z);
      c = mix(c, mix(c * 0.6, vec3(0.30, 0.19, 0.155), 0.50), inner);
      soft = 1.0 - 0.6 * inner;
    }
    // Tufts and single hairs, stretched along the lie of the coat
    vec3 s = p - way * dot(p, way) * 0.88;
    float g = clamp(hair * 0.09, 0.0010, 0.0035);
    float w1 = 1.0 - smoothstep(0.35, 1.0, px / (g * 3.0)), w2 = 1.0 - smoothstep(0.35, 1.0, px / (g * 11.0));
    float tuft = (n3(s / (g * 3.0)) - 0.5) * w1 * 0.75 + (n3(s / (g * 11.0) + 9.0) - 0.5) * w2 * 0.60;
    tuft_ = tuft;
    tuft *= mix(0.30, 1.0, smoothstep(0.007, 0.022, hair));
    if (pattern == 3.0) {
      // Bare hide: a net of wrinkles, dust in it
      vec2 k = cells(p * vec3(1.0, 1.7, 1.0) * 17.0);
      vec2 k2 = px < 0.012 ? cells(p * vec3(1.0, 1.5, 1.0) * 52.0) : vec2(0.3, 0.5);
      float crack = smoothstep(0.0, 0.10, k.x) * mix(1.0, 0.55 + 0.45 * smoothstep(0.0, 0.20, k2.x), 1.0 - smoothstep(0.004, 0.012, px));
      c *= (0.68 + 0.32 * crack) * (0.86 + 0.28 * mott);
      c = mix(c, vec3(0.34, 0.27, 0.20), 0.22 * smoothstep(0.45, 0.75, n3(p * 3.1 / tall + 5.0)));
      lift_ = crack * 0.0032 * seen(0.055, px) + (n3(p * 90.0) - 0.5) * 0.0016 * seen(0.011, px);
      soft = 0.0; rough = 0.78 - 0.08 * crack; clean = 0.10 + 0.32 * crack;
    } else {
      c *= 1.0 + tuft * soft;
      c *= 0.90 + 0.20 * mott;
      N = normalize(N + mat3(1.0) * (vNormal * 0.0 + normalize(cross(N, up) + 1e-3) * tuft * 0.55 * soft));
      clean = hair < 0.012 && mat == 0 ? 0.35 : 0.15;
    }
    c *= vHue * 0.62;
  } else if (mat == 1) {
    // Rings along a horn
    c = mix(vec3(0.26, 0.205, 0.145), vec3(0.42, 0.34, 0.24), n3(p * 60.0)) * vHue;
    if (vCoat.z > 0.5) c = mix(vec3(0.045, 0.036, 0.030), vec3(0.13, 0.10, 0.076), n3(p * 40.0));
    if (vCoat.z > 0.5 && vCoat.z < 1.5) c *= 0.90 + 0.40 * sin(vCoat.x * 100.0) * fine * smoothstep(0.95, 0.7, vCoat.x / max(tall, 0.1));
    else c *= 0.62 + 0.5 * n3(vec3(p.x * 90.0, p.y * 14.0, p.z * 90.0) / tall);
    soft = 0.0; rough = 0.40 + 0.18 * n3(p * 70.0);
  } else if (mat == 2) {
    c = pattern == 3.0 ? vec3(0.30, 0.26, 0.22) : vec3(0.050, 0.042, 0.037);
    c *= 0.75 + 0.5 * n3(vec3(p.x * 160.0, p.y * 40.0, p.z * 160.0));
    soft = 0.0; rough = 0.42 + 0.22 * n3(vec3(p.x * 160.0, p.y * 40.0, p.z * 160.0));
  } else if (mat == 3) {
    float ring = smoothstep(0.0, 0.25, abs(fract(vCoat.x / tall * 1.0 * 60.0 + n3(p * 9.0) * 1.2) - 0.5)) * 0.35 + 0.65;
    vec2 k = cells(p * 15.0);
    c = 0.62 * uF[8].rgb * (0.72 + 0.28 * (limb == 7 ? mix(1.0, ring, fine) : smoothstep(0.0, 0.12, k.x))) * (0.84 + 0.32 * mott);
    if (limb == 5) c = mix(c, vec3(0.27, 0.205, 0.18), 0.14 * vCoat.z * smoothstep(0.3, 0.8, n3(p * 6.0)));
    lift_ = (limb == 7 ? ring * fine : smoothstep(0.0, 0.12, k.x)) * 0.0010 * seen(0.03, px);
    soft = 0.0; rough = 0.55;
  } else if (mat == 5) {
    c = vec3(0.80, 0.75, 0.63) * (0.85 + 0.2 * n3(p * 30.0));
    soft = 0.0; rough = 0.24 + 0.12 * n3(p * 50.0);
  }
  if (mat == 4) {
    // The lids are painted on the eyeball
    vec3 e = vec3(abs(p.x), p.yz) - uF[14].xyz;
    vec3 d = e / uF[14].w;
    float front = clamp(vCoat.z, 0.0, 1.0);
    float blink = smoothstep(0.985, 0.995, sin(uPlanetUpTime.w * 0.7 + vHue.g * 50.0 + vHue.r * 31.0));
    vec2 q = vec2(d.z * sqrt(1.0 - front * front) - d.x * front + d.y * 0.15, d.y);
    float open = 0.62 * sqrt(max(1.0 - q.x * q.x * 0.95, 0.0)) * (1.0 - blink);
    float lid = smoothstep(open - 0.06, open + 0.06, abs(q.y - 0.02));
    vec3 iris = pattern >= 5.0 && pattern <= 7.0 && pattern != 6.0 ? vec3(0.42, 0.26, 0.06) : vec3(0.060, 0.030, 0.014);
    float r = length(q);
    c = mix(vec3(0.004), iris * (0.7 + 0.6 * r), smoothstep(0.26, 0.32, pattern >= 5.0 ? r : length(q * vec2(0.55, 1.4))));
    c = mix(c, vec3(0.012), smoothstep(0.66, 0.76, r));
    c = mix(c, mix(uF[8].rgb * vHue * 0.45, vec3(0.022, 0.018, 0.016), smoothstep(0.34, 0.10, abs(abs(q.y - 0.02) - open)) * 0.95), lid);
    soft = 0.0; rough = mix(0.10, 0.50, lid); clean = 1.0;
  }
  if (lift_ != 0.0) N = relief(N, vWorld, lift_);
  // Dust and mud on the feet
  if (limb < 5 && mat != 4 && mat != 5) {
    float mud = smoothstep(0.17, 0.02, y + (mott - 0.5) * 0.16) * (leg ? 0.42 : 0.0);
    c = mix(c, vec3(0.20, 0.155, 0.105), mud);
    rough = mix(rough, 0.85, mud); clean *= 1.0 - mud; soft *= 1.0 - 0.7 * mud;
  }

  bool furry = mat == 0 && pattern != 3.0 || mat == 6;
  float deep = 1.0;
  if (furry && near > 0.0) deep = mix(1.0, uShell > 0.0 ? 0.62 + 0.52 * uShell : 0.60, near * smoothstep(0.0006, 0.010, hair));
  float ndl = dot(N, L), ndv = max(dot(N, V), 0.0);
  float sunH = dot(up, L), sun = sunH > -0.02 && dist < 700.0 ? sampleSunShadow(vWorld, N, L) : 1.0;
  float wrap = furry ? 0.22 : 0.05;
  float lit = clamp((ndl + wrap) / (1.0 + wrap), 0.0, 1.0);
  float shut = 0.42 + 0.58 * vLight.x;
  vec3 H = normalize(L + V);
  vec3 bounce = vSunLit * vec3(0.100, 0.092, 0.070) * (0.60 - 0.40 * dot(N, up));
  vec3 amb = vAmbSky * (0.64 + 0.36 * dot(N, up)) + bounce;
  vec3 col = c * deep * (vSunLit * lit * sun * mix(1.0, shut, 0.30) + amb * shut);
  vec3 R = reflect(-V, N), sky = vAmbSky * (0.42 + 0.90 * smoothstep(-0.35, 0.75, dot(R, up)));
  if (furry) {
    // Hair is a glass thread: some light glances off it towards the tip, colourless; some goes through it and comes back towards
    // the root in its own colour. Both run in bands across the lie of the coat
    vec3 T = posed(way);
    T = normalize(T - N * dot(T, N) * 0.85 + 1e-4);
    vec3 T1 = normalize(T + N * (0.10 + tuft_ * 0.25)), T2 = normalize(T - N * (0.18 - tuft_ * 0.25));
    float h1 = dot(T1, H), h2 = dot(T2, H), sleek = hair < 0.012 ? 1.0 : 0.45;
    float s1 = pow(max(1.0 - h1 * h1, 0.0), mix(14.0, 46.0, sleek)), s2 = pow(max(1.0 - h2 * h2, 0.0), mix(5.0, 11.0, sleek));
    vec3 lightHair = (vSunLit * sun * smoothstep(-0.10, 0.35, ndl) + sky * 0.16) * soft * shut * sleek;
    col += lightHair * (0.030 * s1 + sqrt(max(c, vec3(0.0))) * c * 0.42 * s2);
    // A rim of light through the tips
    col += c * (vAmbSky * 1.2 + vSunLit * sun * 0.45 * max(dot(-V, L), 0.0)) * pow(1.0 - ndv, 3.0) * shut * smoothstep(0.004, 0.03, hair);
  }
  // The sun shines red through thin ears
  if (mat == 7 && pattern != 3.0) col += vec3(0.50, 0.19, 0.10) * vSunLit * sun * max(dot(-V, L), 0.0) * smoothstep(0.1, -0.5, ndl * sign(dot(N, V))) * 0.10;
  float f0 = 0.04;
  col += (vSunLit * sun * min(glossOf(max(ndl, 0.0), max(ndv, 0.02), max(dot(N, H), 0.0), max(dot(L, H), 0.0), rough, f0), 12.0)
        + sky * skyGloss(ndv, rough, f0) * shut * (mat == 4 ? 0.55 : 1.0)) * clean * (furry ? 1.0 - soft * 0.75 : 1.0);
  if (uFlags.z > 0.01) {
    col += c * vSunLit * caustics(vWorld + uOriginModMobile.xyz, uPlanetUpTime.w) * max(dot(N, up), 0.0) * exp(-uFlags.z / 16.0) * 1.1;
    col += c * diverLamp(vWorld, N);
  } else col *= seaThrough(-(uCamPosAlt.w * 1000.0 + dot(vWorld - uCamPosAlt.xyz, up)));
  float night = smoothstep(0.16, -0.06, sunH);
  if (night > 0.005 && dist < 200.0 && uFlags.z < 0.01) col += evalCityLights(vWorld, N, V, 0.6, c) * shut;
  fragColor = vec4(max(col, vec3(0.0)), 1.0);
}
"#
    )
}
