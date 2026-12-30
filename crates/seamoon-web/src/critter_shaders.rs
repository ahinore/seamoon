//! Animals made by `seamoon_core::critter`: wings, fins, creeping legs and arms, and feathers, scales and shells.

use crate::creature_shaders::NOISE3_GLSL;
use crate::materials::MATERIAL_GLSL;
use crate::shaders::{ATMO_COMMON_GLSL, CITY_LIGHT_COMMON_GLSL, DEEP_GLSL, FRAME_UBO_GLSL, NATURE_COMMON_GLSL, PERIODIC_NOISE_GLSL, SHADOW_COMMON_GLSL};

/// `uF` is `critter::Traits::rows`. Speeds of 16 m/s and more mean that it swims or flies.
const MOVE_GLSL: &str = r#"
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec4 aLook;
layout(location = 3) in vec4 iPosSize;
layout(location = 4) in vec4 iFwdCode;
layout(location = 5) in vec4 iUpPhase;
layout(location = 6) in vec4 aCoat;
layout(location = 7) in vec2 aTile;
uniform vec4 uF[20];

vec2 spin(vec2 v, vec2 r) { return vec2(v.x * r.x - v.y * r.y, v.x * r.y + v.y * r.x); }
vec2 angle(float a) { return vec2(cos(a), sin(a)); }
// Turned as much as it takes from a to b
vec3 turnTo(vec3 v, vec3 a, vec3 b) {
  vec3 c = cross(a, b), w = cross(c, v);
  return v + w + cross(c, w) / max(1.0 + dot(a, b), 0.05);
}

float cSeed, cGo, cSpeed, cPhase, cTime, cBeat, cHop;
bool cAfloat;

void bodyMove(inout vec3 p, inout vec3 n) {
  int mode = int(uF[0].x + 0.5);
  float t = cTime, ph = cPhase, k = uF[1].w;
  if (mode == 1 || (mode == 8 && cAfloat)) {
    if (mode == 8) k = 0.55;
    float back = clamp(0.5 - p.z, 0.0, 1.4), a = (0.010 + 0.085 * back * back) * k, w = ph + p.z * 5.0;
    p.x += a * sin(w);
    n.z -= (a * 5.0 * cos(w) - 0.17 * back * k * sin(w)) * n.x;
  } else if (mode == 2) {
    float back = clamp(0.5 - p.z, 0.0, 1.1), a = (0.008 + 0.075 * back * back) * k, w = ph + p.z * 3.6;
    p.y += a * sin(w);
    n.z -= (a * 3.6 * cos(w) - 0.15 * back * k * sin(w)) * n.y;
  } else if (mode == 3) {
    // The bell closes quickly and opens slowly
    float s = pow(0.5 + 0.5 * sin(ph + 0.6 * sin(ph)), 1.5), low = smoothstep(0.98, 0.50, p.y);
    p.xz *= 1.10 - 0.30 * s * low;
    p.y += 0.05 * s + 0.05 * s * low;
  } else if (mode == 4) {
    float tail = smoothstep(-0.30, -1.9, p.z), a = k * cGo * (0.22 + 1.5 * tail), w = ph + p.z * 1.9;
    float idle = 0.10 * tail * tail * sin(t * 0.55 + cSeed * 20.0) * (k > 0.0 ? 1.0 : 0.0);
    p.x += a * sin(w) + idle;
    n.z -= a * 1.9 * cos(w) * n.x;
    p.y += cGo * uF[0].y * 0.02 * sin(ph * 2.0);
    // Breath
    p.x *= 1.0 + 0.010 * sin(t * 1.3 + cSeed * 9.0) * smoothstep(0.8, 0.0, abs(p.z));
  } else if (mode == 5) {
    vec2 r = angle(cHop * 1.1);
    p.zy = vec2(0.0, 0.1) + spin(p.zy - vec2(0.0, 0.1), r);
    n.zy = spin(n.zy, r);
    p.y += cHop;
    // Throat and flanks beat while it sits
    p.xy *= 1.0 + 0.020 * (1.0 - cGo) * sin(t * 7.0 + cSeed * 9.0) * smoothstep(0.32, 0.18, p.y) * smoothstep(-0.1, 0.25, p.z);
  } else if (mode == 6) {
    p.y += cGo * uF[0].y * 0.014 * sin(ph * 2.0 + 0.6);
    vec2 r = angle(0.025 * cGo * sin(ph));
    p.xy = vec2(0.0, uF[0].y) + spin(p.xy - vec2(0.0, uF[0].y), r);
  } else if (mode == 7) {
    float a = 0.13 * cGo * sin(ph) + 0.012 * sin(t * 0.9 + cSeed * 30.0);
    p.xy = spin(p.xy, angle(a));
    n.xy = spin(n.xy, angle(a));
    vec2 r = angle(-0.06 * cGo);
    p.zy = spin(p.zy, r);
  } else if (mode == 8) {
    p.y += cGo * 0.10 * pow(max(sin(ph - p.z * 2.4), 0.0), 1.5) * smoothstep(-1.0, -0.1, p.z);
    p.y *= 1.0 + 0.018 * sin(t * 1.1 + cSeed * 9.0) * (1.0 - cGo);
  } else if (mode == 9) {
    p.y -= uF[16].x * 0.045 * cBeat;
  } else if (mode == 10) {
    p.y += cGo * 0.010 * sin(ph * 2.0);
  } else if (mode == 11) {
    vec2 r = angle(0.10 * sin(t * 0.8 + cSeed * 9.0));
    p.zy = vec2(0.0, 0.5) + spin(p.zy - vec2(0.0, 0.5), r);
  }
}

vec3 critterPose(vec3 p, inout vec3 n, float act, float phase, float size, float t) {
  int mode = int(uF[0].x + 0.5), limb = int(aLook.z + 0.5);
  float j = aLook.w, hip = uF[0].y;
  cAfloat = act >= 256.0;
  cSpeed = cAfloat ? 0.0 : act / 16.0;
  cGo = smoothstep(0.0, 0.18, cSpeed);
  cSeed = fract(dot(floor(iPosSize.www * 977.0), vec3(0.137, 0.271, 0.419)));
  cPhase = phase;
  cTime = t;
  cHop = mode == 5 ? cGo * 0.26 * max(sin(phase), 0.0) : 0.0;
  // Some glide between a few strokes
  float gate = mix(1.0, max(smoothstep(0.35, 0.75, sin(t * 0.37 + cSeed * 31.0)), 0.05), uF[16].z);
  cBeat = sin(phase) * gate;
  if (limb >= 10) {
    int pair = (limb - 10) / 2;
    float side = (limb & 1) == 1 ? 1.0 : -1.0;
    vec3 M = vec3(side, 1.0, 1.0);
    vec4 h = uF[2 + pair * 3], g = uF[4 + pair * 3];
    vec3 H = h.xyz * M, K = uF[3 + pair * 3].xyz * M, F = g.xyz * M;
    float ph = fract(phase / 6.2831853 + h.w + (side > 0.0 && mode != 5 ? 0.5 : 0.0)), duty = uF[1].x;
    float fr = cSpeed * cSpeed / (9.8 * hip * size);
    float reach = min(0.5 * duty * hip * max(2.3 * pow(max(fr, 1e-5), 0.3), 0.55), uF[1].y) * cGo;
    float x, lift = 0.0, curl = 0.0;
    if (ph < duty) {
      float s = ph / duty;
      x = reach * (1.0 - 2.0 * s);
      curl = -0.35 * smoothstep(0.75, 1.0, s) * cGo;
    } else {
      float s = (ph - duty) / (1.0 - duty), a = sin(3.14159 * s);
      x = reach * (2.0 * s * s * (3.0 - 2.0 * s) - 1.0);
      lift = uF[1].z * a * cGo * (1.0 + smoothstep(0.5, 3.0, fr));
      curl = (-0.35 * (1.0 - smoothstep(0.0, 0.5, s)) - 0.75 * a) * cGo;
    }
    vec3 f = F + (g.w > 0.5 ? vec3(x, lift, 0.0) : vec3(0.0, lift, x));
    if (mode == 5) f = F + vec3(0.0, cHop, -cHop * (pair == 1 ? 1.1 : 0.4));
    vec3 h0 = H, nn = vec3(0.0, 1.0, 0.0);
    bodyMove(h0, nn);
    vec3 hk = K - H, kf = F - K, hf = F - H;
    float a = length(hk), b = length(kf);
    vec3 way = f - h0;
    float d = length(way), dm = clamp(d, abs(a - b) + 0.002, (a + b) * 0.998);
    way /= max(d, 1e-4);
    f = h0 + way * dm;
    float ca = clamp((a * a + dm * dm - b * b) / (2.0 * a * dm), -1.0, 1.0);
    vec3 pole = hk - way * dot(hk, way);
    pole = normalize(pole + 1e-5);
    vec3 k0 = h0 + a * (way * ca + pole * sqrt(max(1.0 - ca * ca, 0.0)));
    vec3 u1 = hk / a, v1 = (k0 - h0) / a, u2 = kf / b, v2 = normalize(f - k0);
    vec3 q[4], m[4];
    q[0] = p; m[0] = n;
    bodyMove(q[0], m[0]);
    q[1] = h0 + turnTo(p - H, u1, v1); m[1] = turnTo(n, u1, v1);
    q[2] = k0 + turnTo(p - K, u2, v2); m[2] = turnTo(n, u2, v2);
    vec2 r = angle(curl);
    q[3] = p - F; m[3] = n;
    q[3].zy = spin(q[3].zy, r); m[3].zy = spin(n.zy, r);
    q[3] += f;
    int i = int(min(floor(j), 2.0));
    float w = clamp(j - float(i), 0.0, 1.0);
    n = normalize(mix(m[i], m[i + 1], w));
    return mix(q[i], q[i + 1], w);
  }
  if (limb == 1 && uF[14].x > 0.0) {
    float feed = cAfloat || uF[18].x == 0.0 ? 0.0 : (1.0 - cGo) * smoothstep(-0.15, 0.30, sin(t * 0.19 + cSeed * 40.0));
    float w = smoothstep(0.0, 1.0, j), h = clamp(j - 1.0, 0.0, 1.0);
    vec2 o = uF[14].yx, c = uF[14].wz;
    vec2 r = angle(-(uF[18].y * feed + 0.05 * feed * sin(t * 5.0)) * h);
    p.zy = c + spin(p.zy - c, r);
    n.zy = spin(n.zy, r);
    r = angle(-(uF[18].x * feed + 0.03 * sin(t * 0.43 + cSeed * 11.0)) * w);
    p.zy = o + spin(p.zy - o, r);
    n.zy = spin(n.zy, r);
    // The head stays behind and catches up with each step
    if (mode == 6) p.z += cGo * hip * 0.035 * sin(phase * 2.0) * w;
    float look = (1.0 - feed) * (mode == 9 ? 0.25 : 0.55) * (1.0 - 0.6 * cGo) * sin(t * 0.31 + cSeed * 21.0) * smoothstep(0.0, 0.7, sin(t * 0.17 + cSeed * 13.0)) * w;
    r = angle(look);
    vec2 v = spin(vec2(p.x, p.z - o.x), r);
    p.x = v.x; p.z = v.y + o.x;
    n.xz = spin(n.xz, r);
  } else if (limb == 2) {
    float e = p.x < 0.0 ? -1.0 : 1.0, mid = uF[15].w, A = gate;
    vec2 q = vec2(abs(p.x) - uF[15].x, p.y - uF[15].y), m = vec2(n.x * e, n.y);
    float in_ = smoothstep(-0.015, 0.03, q.x), out_ = smoothstep(mid * 0.55, mid * 1.45, q.x);
    float up = uF[16].y + uF[16].x * A * sin(phase), bend = uF[16].w * uF[16].x * A * 1.6 * sin(phase - 1.1);
    // The hand folds back a little on the way up
    float fold = 0.55 * uF[16].w * A * max(cos(phase), 0.0) * out_;
    vec2 xz = spin(vec2(q.x - mid, p.z - uF[15].z), angle(-fold));
    q.x = mid + xz.x;
    p.z = uF[15].z + xz.y;
    vec2 r = angle(bend * out_);
    q = vec2(mid, 0.0) + spin(q - vec2(mid, 0.0), r);
    m = spin(m, r);
    r = angle(up * in_);
    q = spin(q, r);
    m = spin(m, r);
    // The rear edge lags behind
    p.y = uF[15].y + q.y + (uF[15].z - p.z) * 0.35 * uF[16].x * A * cos(phase) * smoothstep(0.0, mid, q.x);
    p.x = e * (uF[15].x + q.x);
    n = vec3(m.x * e, m.y, n.z);
  } else if (limb == 3) {
    float a = 0.022 * j * sin(t * (cAfloat ? 4.0 : 1.4) + cSeed * 20.0 + aLook.x * 3.0);
    // Upright fins wave aside, paired ones up and down
    if (abs(p.x) < 0.012) p.x += a; else p.y += a;
    if (mode == 7) p.x += sign(p.x) * j * (0.030 + 0.050 * cGo + 0.03 * max(sin(t * 0.4 + cSeed * 17.0), 0.0));
  } else if (limb == 4) {
    float a = atan(p.x, p.z) * 1.5, w = t * uF[17].y * 2.2 - j * 5.0 + cSeed * 20.0 + a;
    float k = uF[17].x * j;
    p += vec3(k * sin(w), k * 0.45 * sin(w * 0.77 + a * 2.0), k * cos(w * 0.83 + 1.0));
    if (mode == 0) p.y = max(p.y, 0.015);
  }
  bodyMove(p, n);
  n = normalize(n);
  return p;
}

vec3 critterPlace(inout vec3 n) {
  vec3 p = critterPose(aPos, n, floor(iFwdCode.w / 32768.0), iUpPhase.w, iPosSize.w, uPlanetUpTime.w);
  vec3 right = normalize(cross(iFwdCode.xyz, iUpPhase.xyz));
  vec3 up = cross(right, iFwdCode.xyz);
  n = right * n.x + up * n.y + iFwdCode.xyz * n.z;
  return iPosSize.xyz + (right * p.x + up * p.y + iFwdCode.xyz * p.z) * iPosSize.w;
}
"#;

pub fn critter_vs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\n{FRAME_UBO_GLSL}\n{MOVE_GLSL}\n{DEEP_GLSL}\n\
         uniform sampler2D uTransmittanceLut;\nuniform sampler2D uMultiScatterLut;\n\
         out vec3 vWorld;\nout vec3 vNormal;\nout vec3 vRest;\nout vec3 vRestN;\nout vec4 vCoat;\nout vec2 vTile;\nout vec2 vLook;\nflat out vec2 vWhat;\nflat out vec3 vSunLit;\nflat out vec3 vAmbSky;\nflat out vec4 vHue;\n\
         {ATMO_COMMON_GLSL}\n{PERIODIC_NOISE_GLSL}\n{NATURE_COMMON_GLSL}\n{}",
        r#"
void main() {
  vec3 n = aNormal;
  vec3 wPos = critterPlace(n);
  vWorld = wPos;
  vNormal = n;
  vRest = aPos;
  vRestN = aNormal;
  vCoat = aCoat;
  vTile = aTile;
  vLook = aLook.xw;
  vWhat = aLook.yz;
  float k = mod(iFwdCode.w, 32768.0);
  vHue = vec4(vec3(mod(k, 32.0), floor(mod(k, 1024.0) / 32.0), floor(k / 1024.0)) / 15.5, cSeed);
  vec3 up = uPlanetUpTime.xyz, sunDir = uSunDirInt.xyz;
  float camAltKm = uCamPosAlt.w;
  vec3 roKm = up * (ATMO_RE + max(camAltKm, 0.01)) + (iPosSize.xyz - uCamPosAlt.xyz) * 0.001;
  float rKm = max(length(roKm), ATMO_RE + 0.01), sunH = dot(up, sunDir), dayAmt = smoothstep(-0.14, 0.14, sunH);
  vec3 dim = seaDim(iPosSize.xyz);
  vSunLit = sampleTransmittance(uTransmittanceLut, rKm, sunH) * uSunDirInt.w * 0.135 * evalCloudShadow(roKm, up, sunDir, uPlanetUpTime.w, uFlags.y, camAltKm) * dim;
  vAmbSky = (max(sampleMultiScatter(uMultiScatterLut, rKm, sunH) * uSunDirInt.w * 0.50, vec3(0.003, 0.005, 0.011)) * (0.08 + 0.92 * dayAmt) + nightLight(up, dayAmt)) * dim;
  gl_Position = uViewProj * vec4(wPos, 1.0);
}
"#
    )
}

pub fn shadow_critter_vs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\n{FRAME_UBO_GLSL}\n{MOVE_GLSL}\nuniform mat4 uLightVP;\n{}",
        r#"
void main() {
  vec3 n = aNormal;
  gl_Position = uLightVP * vec4(critterPlace(n), 1.0);
}
"#
    )
}

pub fn critter_fs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\n{FRAME_UBO_GLSL}\n{SHADOW_COMMON_GLSL}\n{CITY_LIGHT_COMMON_GLSL}\n{DEEP_GLSL}\n\
         in vec3 vWorld;\nin vec3 vNormal;\nin vec3 vRest;\nin vec3 vRestN;\nin vec4 vCoat;\nin vec2 vTile;\nin vec2 vLook;\nflat in vec2 vWhat;\nflat in vec3 vSunLit;\nflat in vec3 vAmbSky;\nflat in vec4 vHue;\n\
         uniform vec4 uF[20];\nout vec4 fragColor;\n{NOISE3_GLSL}\n{MATERIAL_GLSL}\n{}",
        r#"
// Feathers or scales that lie one over the other: shade at their edges, place in one, a number for each
vec4 lapped(vec2 uv) {
  float row = floor(uv.y), y = 1.0 - fract(uv.y);
  float ua = uv.x + 0.5 * mod(row + 1.0, 2.0), xa = fract(ua) - 0.5;
  float arc = 0.62 * sqrt(max(1.0 - 4.0 * xa * xa, 0.0));
  if (y < arc) return vec4(0.90 + 0.16 * smoothstep(0.24, 0.02, arc - y), xa, 1.0 + y, h3(vec3(floor(ua), row + 1.0, 3.0)));
  float uo = uv.x + 0.5 * mod(row, 2.0);
  return vec4(0.62 + 0.38 * smoothstep(0.0, 0.42, y - arc), fract(uo) - 0.5, y, h3(vec3(floor(uo), row, 3.0)));
}
// Two layers, askew to each other, so that no grid shows
float nz(vec3 p) {
  float a = n3(mat3(0.36, 0.48, -0.80, -0.80, 0.60, 0.0, 0.48, 0.64, 0.60) * p), b = n3(mat3(0.60, -0.64, 0.48, 0.0, 0.60, 0.80, -0.80, -0.48, 0.36) * p * 1.9 + 4.7);
  return clamp((a * 0.6 + b * 0.4 - 0.5) * 1.35 + 0.5, 0.0, 1.0);
}
float line_(float x, float w) { float f = max(fwidth(x), 1e-5); return smoothstep(w + f, max(w - f, 0.0), abs(x)); }
float edge(float x) { float f = max(fwidth(x), 1e-5); return smoothstep(-f, f, x); }

void main() {
  int mat = int(vWhat.x + 0.5), limb = int(vWhat.y + 0.5), pat = int(uF[0].w + 0.5);
  vec3 p = vRest, rn = normalize(vRestN);
  float dist = distance(vWorld, uCamPosAlt.xyz), px = max(length(fwidth(p)), 1e-5);
  vec3 N = normalize(vNormal), V = normalize(uCamPosAlt.xyz - vWorld), L = uSunDirInt.xyz, up = uPlanetUpTime.xyz;
  if (dot(N, V) < 0.0) N = -N;
  vec3 c = vCoat.rgb, tint = vHue.rgb;
  float w = vCoat.a, gloss = 0.06, wrap = 0.12, thin = 0.0, shine = 0.0, glow = 0.0, open = 1.0;
  vec2 uv = vTile;
  float fine = 1.0 - smoothstep(0.25, 0.8, max(length(dFdx(uv)), length(dFdy(uv))));
  vec3 T = normalize(cross(N, up) + 1e-3);
  bool under = uFlags.z > 0.01;

  if (mat == 0) {
    if (pat == 5 && limb < 2) {
      // King of the penguins
      float a = rn.z + (nz(p * 30.0) - 0.5) * 0.10, y = p.y;
      float dark = edge(0.16 + 0.35 * smoothstep(0.62, 0.72, y) - a);
      dark = max(dark, smoothstep(0.735, 0.755, y + 0.03 * (nz(p * 40.0) - 0.5)));
      vec2 e = vec2(p.z - 0.004, y - 0.792);
      float patch_ = edge(0.032 - length(e * vec2(1.0, 0.72))) * step(0.030, abs(p.x));
      c = mix(vec3(0.80, 0.79, 0.76), vec3(0.028, 0.032, 0.040), dark);
      c = mix(c, vec3(0.86, 0.60, 0.10), smoothstep(0.60, 0.71, y) * (1.0 - dark) * 0.85);
      c = mix(c, vec3(0.86, 0.50, 0.05), patch_);
    }
    if (w < 0.5) {
      if (limb == 2) uv = vec2(vTile.y, -abs(fract(vTile.x / 40.0 + 0.25) - 0.5) * 40.0);
      vec4 k = lapped(uv);
      float f = fine;
      c *= mix(1.0, k.x * (0.88 + 0.24 * k.w), f) * (1.0 + 0.16 * line_(k.y, 0.045) * f);
      N = normalize(N + T * (k.y * 0.30 * f));
    } else {
      // One long feather: a quill, and barbs that run out from it
      float a = abs(uv.x), b = uv.y * 46.0 - a * 7.0, s = 1.0 - smoothstep(0.2, 0.7, fwidth(b));
      c *= 1.0 + 0.13 * sin(b * 6.2832) * s;
      c = mix(c, c * 1.5 + 0.03, line_(uv.x, 0.05) * 0.6);
      c *= 1.0 - 0.28 * smoothstep(0.65, 1.0, a);
      thin = 0.25;
    }
    gloss = 0.07;
    c *= tint;
  } else if (mat == 1) {
    c *= 0.80 + 0.40 * nz(p * vec3(60.0, 22.0, 60.0));
    if (pat == 20) {
      float s = nz(p * 46.0), s2 = nz(p * 130.0);
      c *= 0.72 + 0.5 * s;
      c = mix(c, c * 1.8 + 0.03, smoothstep(0.62, 0.78, s2) * 0.6);
      N = normalize(N + (vec3(nz(p * 90.0), nz(p * 90.0 + 7.0), nz(p * 90.0 + 13.0)) - 0.5) * 0.35 * (1.0 - smoothstep(0.003, 0.012, px)));
    }
    c *= tint;
    gloss = 0.42;
  } else if (mat == 2) {
    float k = w > 0.5 ? 2.0 : 1.0;
    vec2 q = uv * k, g = abs(fract(q + vec2(0.5 * mod(floor(q.y), 2.0), 0.0)) - 0.5);
    float f = 1.0 - smoothstep(0.25, 0.8, max(length(dFdx(q)), length(dFdy(q)))), id = h3(vec3(floor(q + vec2(0.5 * mod(floor(q.y), 2.0), 0.0)), 5.0));
    float groove = smoothstep(0.50, 0.38, max(g.x, g.y)) * smoothstep(0.92, 0.72, g.x + g.y);
    if (pat == 18) {
      vec2 e = cells(p * 26.0);
      groove = smoothstep(0.03, 0.12, e.x);
      c = mix(vec3(0.50, 0.46, 0.30), c * (0.7 + 0.6 * e.y), groove);
      f *= 0.4;
    }
    c *= mix(1.0, (0.60 + 0.40 * groove) * (0.80 + 0.40 * id), f);
    if (pat == 17) {
      float b = sin(p.z * 17.0 + (nz(p * 9.0) - 0.5) * 4.0);
      c = mix(c, c * 0.38, smoothstep(0.25, 0.7, b) * smoothstep(-0.2, 0.4, rn.y));
      c = mix(c, vec3(0.66, 0.50, 0.24), smoothstep(0.70, 0.80, nz(p * vec3(34.0, 34.0, 26.0))) * 0.7 * smoothstep(-0.4, 0.2, rn.y));
    } else if (pat == 16) c = mix(c, vec3(0.05, 0.06, 0.03), 0.45 * smoothstep(0.45, 0.75, nz(p * 5.0)) * smoothstep(-0.5, 0.1, rn.y));
    c *= mix(0.85 + 0.3 * nz(p * 12.0), 1.0, 0.3) * tint;
    N = normalize(N + T * (g.x - 0.25) * 0.5 * f * (1.0 - groove));
    gloss = 0.13;
  } else if (mat == 3) {
    vec4 k = lapped(uv);
    float f = fine * (1.0 - w * step(1.5, 3.0 - w) * 1.0);
    f = fine * (1.0 - clamp(w, 0.0, 1.0));
    c *= mix(1.0, k.x * (0.84 + 0.32 * k.w), f);
    N = normalize(N + T * (k.y * 0.35 + (k.w - 0.5) * 0.18) * f);
    shine = 0.55; gloss = 0.35;
    if (pat == 1) {
      // Sardine: a row of dark dots along the flank
      float s = p.z * 19.0;
      c = mix(c, vec3(0.03, 0.05, 0.07), 0.75 * edge(0.012 - length(vec2((fract(s) - 0.5) / 19.0, p.y - 0.028))) * step(-0.25, p.z) * step(p.z, 0.24));
    } else if (pat == 7) {
      float s = nz(p * vec3(20.0, 62.0, 62.0));
      c = mix(c, vec3(0.05, 0.075, 0.035), smoothstep(0.27, 0.33, p.z) * 0.85);
      c = mix(c, vec3(0.03), smoothstep(0.74, 0.80, s) * smoothstep(0.0, 0.4, rn.y));
      shine = 0.18;
    } else if (pat == 8) {
      float b = edge(rn.y - 0.30 + 0.10 * sin(p.z * 30.0) * 0.4);
      c = mix(c, vec3(0.012, 0.030, 0.085), b);
      c = mix(c, vec3(0.05, 0.22, 0.42), 0.6 * smoothstep(0.10, 0.02, abs(rn.y - 0.34)));
    } else if (pat == 15) {
      c = mix(c, vec3(0.05, 0.06, 0.09), 0.7 * smoothstep(0.66, 0.74, nz(p * vec3(120.0, 90.0, 60.0))));
      shine = 0.8;
    }
  } else if (mat == 5) {
    float m1 = nz(p * 14.0), m2 = nz(p * 55.0);
    gloss = under ? 0.10 : 0.55;
    c *= 0.90 + 0.20 * m1;
    if (w > 0.0) {
      N = normalize(N + (vec3(m2, nz(p * 55.0 + 9.0), nz(p * 55.0 + 17.0)) - 0.5) * 0.35 * w * (1.0 - smoothstep(0.004, 0.02, px)));
      if (pat == 0) { c *= 0.75 + 0.5 * m2; gloss = 0.10; }
    } else if (w < 0.0) {
      // Pleats of the throat
      float g = abs(fract(uv.x * 0.80) - 0.5) * 2.0, f = 1.0 - smoothstep(0.3, 0.9, fwidth(uv.x));
      c *= mix(1.0, 0.45 + 0.60 * smoothstep(0.0, 0.35, g), -w * f);
    }
  } else if (mat == 6) {
    if (w > 0.5) {
      vec2 k = cells(p * vec3(1.0, 0.55, 1.0) * w + vec3(0.37, 0.0, 0.11));
      float seam = smoothstep(0.02, 0.09, k.x);
      float rings = 0.5 + 0.5 * sin(k.x * 60.0) * (1.0 - smoothstep(0.004, 0.02, px));
      vec3 lit = pat == 18 ? vec3(0.42, 0.26, 0.09) : vec3(0.46, 0.35, 0.15);
      float ray = nz(vec3(p.xz * 30.0, k.y * 20.0));
      c = mix(c, lit, pat == 18 ? smoothstep(0.35, 0.75, ray) * 0.75 : smoothstep(0.25, 0.75, k.x) * 0.8);
      c *= (0.35 + 0.65 * seam) * (0.86 + 0.18 * rings) * (0.8 + 0.4 * k.y);
      N = normalize(N + T * (seam - 1.0) * 0.4);
    } else {
      c *= 0.85 + 0.3 * nz(p * 20.0);
      c *= 0.7 + 0.3 * smoothstep(0.0, 0.010, min(abs(p.x), abs(fract(p.z * 6.0) - 0.5) / 6.0));
    }
    gloss = 0.30;
  } else if (mat == 7) {
    // Rays of a fin, veins of a wing
    float n_ = limb == 2 ? 9.0 : 22.0, a = abs(fract(vLook.x * n_) - 0.5) * 2.0, s = 1.0 - smoothstep(0.25, 0.9, fwidth(vLook.x * n_) * 2.0);
    if (limb == 2) c *= 1.0 - 0.75 * smoothstep(0.86, 0.96, a) * s;
    else c *= 1.0 + 0.45 * (a - 0.5) * s;
    thin = 0.55; gloss = 0.12;
  } else if (mat == 8) {
    glow = w;
    if (pat != 0 || true) c *= tint;
  } else if (mat == 9) {
    vec3 s = p - vec3(0.0, 0.0, 1.0) * p.z * 0.85;
    float k = 1.0 - smoothstep(0.002, 0.008, px);
    c *= 0.82 + 0.36 * nz(s * (uF[0].x > 7.5 && uF[0].x < 8.5 ? 210.0 : 420.0)) * k + 0.18 * (1.0 - k);
    if (pat == 6) {
      float a = nz(p * vec3(17.0, 17.0, 13.0)), b = nz(p * 31.0 + 5.0);
      c = mix(c, vec3(0.040, 0.034, 0.030), smoothstep(0.62, 0.70, a) * 0.85);
      c = mix(c, c * 1.7 + 0.03, smoothstep(0.66, 0.74, b) * 0.5);
      gloss = 0.30;
    } else wrap = 0.25;
    c *= tint;
  } else if (mat == 10) {
    // What is clear lets some of the light behind it through, more in the middle than at its edges
    float a = clamp(w + 0.55 * pow(1.0 - max(dot(N, V), 0.0), 2.0), 0.0, 1.0);
    if (limb == 2) {
      vec2 g = abs(fract(vec2(vLook.x * 7.0, vLook.y * 22.0)) - 0.5) * 2.0;
      float s = 1.0 - smoothstep(0.02, 0.10, px);
      a = max(a * 0.7, max(smoothstep(0.86, 0.94, g.x), smoothstep(0.90, 0.96, g.y)) * 0.85 * s);
      c = mix(c, vec3(0.05), step(0.6, a) * 0.8);
      gloss = 0.8;
    } else c *= tint;
    if (fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715)))) >= a) discard;
    thin = 0.8;
  }

  // Marks that run over body and fins alike
  if (mat != 4 && pat >= 1) {
    if (pat == 2) {
      float z = p.z + 0.018 * sin(p.y * 16.0), b = min(min(abs(z - 0.235) - 0.034, abs(z + 0.030 - 0.10 * smoothstep(0.10, 0.0, abs(p.y))) - 0.040), abs(z + 0.335) - 0.022);
      c = mix(c, vec3(0.016, 0.010, 0.010), edge(0.013 - b));
      c = mix(c, vec3(0.82, 0.82, 0.80), edge(-b));
      shine = 0.10;
    } else if (pat == 3) {
      float z = p.z + 0.02 * sin(p.y * 13.0), b = min(min(abs(z - 0.325) - 0.024, abs(z - 0.105) - 0.036), abs(z + 0.170) - 0.046);
      c = mix(c, vec3(0.020, 0.018, 0.024), edge(-b));
      shine *= 0.4;
    } else if (pat == 4) {
      // Many kinds of reef fish, by their number
      float s = vHue.w * 4.0;
      if (s < 1.0) c = mix(c, vec3(0.05, 0.05, 0.07), 0.9 * edge(sin(p.y * 74.0 + 0.4 * sin(p.z * 9.0)) - 0.35) * step(-0.36, p.z));
      else if (s < 2.0) c = mix(c, vec3(0.04, 0.04, 0.06), edge(0.040 - abs(p.z - 0.335 + 0.05 * p.y)) + edge(-0.20 - p.z + p.y * 0.4) * 0.9);
      else if (s < 3.0) c = mix(c, vec3(0.90, 0.86, 0.70), edge(sin(p.z * 40.0 + p.y * 14.0) - 0.45) * 0.85);
      else c = mix(c, vec3(0.05, 0.05, 0.09), smoothstep(0.02, 0.05, p.y - 0.25 * p.z - 0.02) * 0.92);
      c *= tint;
      shine *= 0.5;
    } else if (pat == 1 && mat == 5 && limb == 0) {
      // Orca
      float y = p.y, z = p.z, wob = 0.006 * sin(z * 60.0) * 0.3;
      float line = -0.045 - 0.030 * smoothstep(0.35, 0.10, z) - 0.030 * smoothstep(0.0, -0.10, z) + 0.052 * smoothstep(0.34, 0.44, z);
      float lobe = 1.0 - length(vec2((z + 0.175) / 0.120, (y + 0.030 + (z + 0.175) * 0.28) / 0.040));
      vec2 e = vec2(z - 0.335, y - 0.030 - (z - 0.335) * 0.18);
      float white = max(max(edge(line - y + wob) * step(-0.36, z), edge(lobe) * step(0.02, abs(p.x))), edge(1.0 - length(e / vec2(0.052, 0.0165))) * step(0.03, abs(p.x)));
      c = mix(vec3(0.010, 0.010, 0.012), vec3(0.76, 0.76, 0.74), white);
      c = mix(c, vec3(0.20, 0.20, 0.21), 0.8 * smoothstep(0.0, 0.25, 1.0 - length(vec2((z + 0.075) / 0.085, (y - 0.105) / 0.045))));
    } else if (pat == 9 && mat == 5) {
      float b = rn.y * 0.5 + p.y * 5.5 + 0.10 + (nz(p * 26.0) - 0.5) * 0.22;
      if (limb == 3) b = rn.y + 0.2 + step(abs(p.x), 0.03);
      if (c.r > 0.3) c = mix(c, uF[19].rgb * (0.88 + 0.24 * nz(p * 9.0)), edge(b));
    } else if (pat == 11 && mat == 5 && limb == 0 && p.z < 0.45) {
      float f = p.y * 9.0 + 0.4 * sin(p.z * 9.0 + 1.0);
      c = mix(c, vec3(0.30, 0.33, 0.36), 0.75 * smoothstep(-0.55, -0.15, f) * smoothstep(0.45, 0.05, f));
    } else if (pat == 12 && mat == 5) {
      c = mix(c, vec3(0.55), smoothstep(0.60, 0.72, nz(p * 11.0)) * smoothstep(0.1, -0.5, rn.y) * 0.7);
      c = mix(c, vec3(0.42, 0.41, 0.38), smoothstep(0.80, 0.86, nz(p * 48.0)) * 0.6);
    } else if (pat == 13 && mat == 5) {
      // Wrinkles and the scars of squid
      float s = nz(vec3(p.x * 30.0, p.y * 60.0, p.z * 9.0));
      c *= 0.78 + 0.44 * s;
      c = mix(c, vec3(0.34, 0.32, 0.31), smoothstep(0.80, 0.86, nz(vec3(p.x * 40.0, p.y * 42.0, p.z * 34.0))) * smoothstep(0.2, 0.4, p.z) * 0.7);
      c = mix(c, vec3(0.46, 0.44, 0.42), smoothstep(0.018, 0.0, abs(p.y + 0.045)) * smoothstep(0.24, 0.32, p.z) * 0.7);
    } else if (pat == 14 && rn.y < -0.2) {
      c = mix(c, vec3(0.05, 0.05, 0.06), smoothstep(0.74, 0.79, nz(p * 34.0)) * smoothstep(0.30, 0.16, abs(p.x)));
    } else if (pat == 19 && mat == 5) {
      float s = nz(p * vec3(11.0, 9.0, 11.0) + vHue.w * 30.0);
      c = mix(c, c * 0.22, smoothstep(0.60, 0.66, s) * smoothstep(-0.35, 0.1, rn.y));
      c = mix(c, vec3(0.34, 0.38, 0.09), smoothstep(0.012, 0.004, abs(abs(p.x) - 0.125 - 0.1 * (p.z - 0.2))) * step(0.12, p.y) * step(p.z, 0.22) * (limb == 0 ? 0.8 : 0.0));
      c *= tint;
      gloss = 0.7;
    } else if (pat == 21 && mat == 5) {
      // Colour that comes and goes in patches
      float s = nz(p * 6.0 + vec3(0.0, uPlanetUpTime.w * 0.10, vHue.w * 20.0)), d = nz(p * 85.0);
      c *= 0.62 + 0.76 * smoothstep(0.35, 0.65, s);
      c = mix(c, c * 0.45, smoothstep(0.55, 0.72, d) * 0.7);
      c = mix(c, c * 1.4 + 0.05, smoothstep(0.68, 0.8, nz(p * 24.0)) * 0.5);
      c *= tint;
    }
  }
  if (mat == 4) {
    float r = acos(clamp(vLook.x, -1.0, 1.0));
    c = mix(vec3(0.004), c * (0.65 + 0.7 * r), edge(r - 0.52));
    c = mix(c, vec3(0.012), edge(r - 0.95));
    gloss = 2.0; wrap = 0.0;
  }
  if (pat != 4 && pat != 19 && pat != 21 && (mat == 3 || mat == 5 || mat == 7) && uF[0].x != 9.0) c *= mix(vec3(1.0), tint, 1.0);
  if (uF[0].x == 9.0 && mat == 7) c *= mix(vec3(1.0), tint, smoothstep(0.05, 0.20, max(c.r, max(c.g, c.b))));

  float ndl = dot(N, L), ndv = max(dot(N, V), 0.0), sunH = dot(up, L);
  float sun = sunH > -0.02 && dist < 700.0 ? sampleSunShadow(vWorld, N, L) : 1.0;
  float lit = clamp((ndl + wrap) / (1.0 + wrap), 0.0, 1.0);
  // Light from behind comes through what is thin
  lit = mix(lit, max(lit, 0.75 * abs(ndl) + 0.15), thin);
  vec3 H = normalize(L + V);
  float shut = mat == 0 || mat == 4 || mat == 7 || mat == 10 ? 1.0 : 0.6 + 0.4 * vLook.x;
  c *= 0.86;
  vec3 bounce = vSunLit * vec3(0.100, 0.092, 0.070) * (0.60 - 0.40 * dot(N, up));
  vec3 amb = vAmbSky * (0.64 + 0.36 * dot(N, up)) + bounce;
  vec3 R = reflect(-V, N);
  vec3 sky = vAmbSky * (0.75 + 0.75 * smoothstep(-0.3, 0.9, dot(R, up)));
  vec3 col = c * (vSunLit * lit * sun + amb * shut) * (1.0 - 0.5 * shine);
  // Scales are thin plates: the colour of what they mirror turns with the angle
  if (shine > 0.0) sky *= 1.0 + 0.22 * cos(6.2832 * (vec3(0.0, 0.33, 0.67) + ndv * 1.3 + p.y * 2.0));
  col += c * shine * (sky * 1.5 + vSunLit * sun * (0.35 * pow(max(dot(R, L), 0.0), 6.0) + 0.12));
  // Horn, shell, scales, skin and feathers each by their own roughness; `gloss` only says how much there is of it
  float rough = 0.55;
  if (mat == 0) rough = 0.50;
  else if (mat == 1) rough = 0.42;
  else if (mat == 2) rough = 0.48;
  else if (mat == 3) rough = 0.28;
  else if (mat == 4) rough = 0.10;
  else if (mat == 5) rough = w > 0.0 && pat == 0 ? 0.62 : pat == 19 ? 0.20 : 0.24;
  else if (mat == 6) rough = 0.36 + 0.16 * nz(p * 40.0);
  else if (mat == 7) rough = 0.40;
  else if (mat == 9) rough = pat == 6 ? 0.34 : 0.62;
  else if (mat == 10) rough = 0.16;
  float ndh = max(dot(N, H), 0.0), pos_ = max(ndl, 0.0), have = clamp(gloss * 2.4, 0.0, 1.0) * (under ? 0.22 : 1.0);
  col += (vSunLit * sun * min(glossOf(pos_, max(ndv, 0.02), ndh, max(dot(L, H), 0.0), rough, 0.04), 12.0) + sky * skyGloss(ndv, rough, 0.04) * (mat == 4 ? 0.5 : 1.0)) * have;
  // The barbs of feathers catch the light at the edge
  if (mat == 0 && !under) col += (c * 0.8 + 0.02) * (vSunLit * sun * fuzzOf(pos_, max(ndv, 0.02), ndh, 0.55) * 0.55 + vAmbSky * 0.5 * pow(1.0 - ndv, 3.0));
  if (mat == 10 || (mat == 7 && under)) col += c * (vAmbSky * 0.6 + vSunLit * 0.25 * sun) * pow(1.0 - ndv, 2.0);
  if (under) {
    col += c * vSunLit * caustics(vWorld + uOriginModMobile.xyz, uPlanetUpTime.w) * max(dot(N, up), 0.0) * exp(-uFlags.z / 16.0) * 1.1;
    col += c * diverLamp(vWorld, N);
  } else col *= seaThrough(-(uCamPosAlt.w * 1000.0 + dot(vWorld - uCamPosAlt.xyz, up)));
  float night = smoothstep(0.16, -0.06, sunH);
  if (night > 0.005 && dist < 200.0 && !under) col += evalCityLights(vWorld, N, V, 0.6, c);
  col += c * glow * (0.85 + 0.25 * sin(uPlanetUpTime.w * 1.3 + vHue.w * 20.0));
  fragColor = vec4(max(col, vec3(0.0)), 1.0);
}
"#
    )
}
